// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_wave5_bridge.zig — Wave 5-ZigBridge: Unified Grace-Side Controller,
// Tier-Isolation Policy Enforcer, O(1) Orbital+Radix Fork Coordinator, and
// /metrics Telemetry Bridge for Muse Glimmer 1.5 (DGX Spark GB10 ARM64)
// =============================================================================
// Connects:
//   - `glimmer_radix_prefix.zig` (32-token compressed Radix prefix tree + CoW
//     VMM refcounter + GLMRKV01 NVMe coordinator, active on BOTH :8085 and :8086)
//   - `glimmer_orbital_qsa.zig`  (Grace Orbital Memory index + 64B-aligned C2C
//     seqlock `GlimmerOrbitalForcedRing`, STRICTLY :8086 `orbital-qsa` ONLY)
//
// Core Guarantees:
//   1. Hard :8085 Lossless 0.000000 KL Enforcement (Fail-Closed):
//      - Refuses `qsa`, `orbital_qsa`, or `narmer_nope` on `is_lossless == true`
//        with `error.LossyKvModeForbiddenInLosslessTier`.
//      - Forces `kv_mode = .full_vmm`, `qsa_enabled = false`, `orbital_enabled = false`,
//        `narmer_nope_enabled = false`, `qsa_threshold = maxInt(i32)`,
//        `orbital_ring_enabled = false`, `getOrbitalRingPtr() == null`.
//      - Allows strictly 0.000000 KL Wave 5 accelerators (`radix_prefix_enabled`,
//        `cascade_df2_enabled`, `max_context` up to 4,194,304).
//   2. Mathematical Tier Isolation:
//      - Derives domain-separated Blake3 `tier_commit_sha256` per `(is_lossless, kv_mode)`
//        so :8085 and all four :8086 KV modes have disjoint `TierNamespace` roots,
//        SipHash-2-4 keys, physical block domains, and `GLMRKV01` NVMe headers.
//   3. O(1) Orbital+Radix Multi-Agent Fork Inheritance:
//      - Refcounted immutable `OrbitalSnapshotTable` freezes a slot's delta index
//        in O(1) pointer move; `onRadixBranchFork` inherits parent Orbital memory
//        in O(1) atomic refcount increment with zero duplication and full child
//        write isolation + cross-fork supersede resolution.
//   4. Exact `/metrics` JSON & Prometheus Telemetry:
//      - Emits verbatim metric keys expected by `glimmer/bench_glimmer_4m_orbital.py`
//        with strict finite sanitization (zero NaN/Inf/secret strings).
// =============================================================================

const std = @import("std");
const builtin = @import("builtin");

pub const orbital = @import("glimmer_orbital_qsa.zig");
pub const radix = @import("glimmer_radix_prefix.zig");

// Compile-time cross-module geometry & C-ABI invariants (matching strata_glimmer_qsa_4m.cuh)
comptime {
    std.debug.assert(radix.BLK_TOKENS == orbital.QSA_BLK_SIZE);
    std.debug.assert(radix.BLK_TOKENS == 32);
    std.debug.assert(radix.MAX_SEQ_TOKENS == 4_194_304);
    std.debug.assert(orbital.MAX_SLOTS == 64);
    std.debug.assert(orbital.ORBITAL_TIER_MAGIC == 0x4F524253);
    std.debug.assert(@alignOf(orbital.GlimmerOrbitalForcedRing) == 64);
    std.debug.assert(@sizeOf(orbital.GlimmerOrbitalForcedBlocks) == 576);
    std.debug.assert(@offsetOf(orbital.GlimmerOrbitalForcedBlocks, "blk_ids") == 64);
}

// =============================================================================
// 1. Constants, Errors & Strict Tier Policy Config
// =============================================================================

pub const MAX_CONTEXT_TOKENS: u32 = radix.MAX_SEQ_TOKENS; // 4,194,304
pub const MAX_NARMER_ORBITAL_CONTEXT_TOKENS: u32 = orbital.MAX_100M_TOKENS; // 100,000,000
pub const MAX_SLOTS: usize = orbital.MAX_SLOTS; // 64 (matches kQsa4MMaxSlots)
pub const MAX_ORBITAL_LINEAGE_DEPTH: usize = 16;
pub const DEFAULT_QSA_THRESHOLD: i32 = 65_536; // Matches kSuperluminalQsa4MThresh in strata_glimmer_qsa_4m.cuh

/// Muse Glimmer 1.5 Global NoPE NVFP4 KV block size:
/// 13 Global NoPE layers x 32 tokens x 2 (K,V) x 2 KV heads x 128 dim x 0.5625 B = 119,808 bytes.
pub const DEFAULT_VMM_BYTES_PER_BLOCK: u64 = 119_808;

/// Cascade speculative verification mode tags for `recordCascadeStep`.
pub const CascadeMode = enum(u8) {
    m16_tree16 = 0,
    m32_cascade_df2 = 1,
    m32_sam_extend = 2,
};

pub const M16_TREE16: u8 = @intFromEnum(CascadeMode.m16_tree16);
pub const M32_CASCADE_DF2: u8 = @intFromEnum(CascadeMode.m32_cascade_df2);
pub const M32_SAM_EXTEND: u8 = @intFromEnum(CascadeMode.m32_sam_extend);

/// Default non-zero model commitment sentinel when caller does not supply a weight SHA256.
pub const DEFAULT_MODEL_COMMIT_SHA256: [32]u8 = .{
    0x47, 0x4C, 0x49, 0x4D, 0x4D, 0x45, 0x52, 0x31,
    0x35, 0x57, 0x41, 0x56, 0x45, 0x35, 0x00, 0x01,
    0x4E, 0x45, 0x55, 0x54, 0x52, 0x53, 0x50, 0x41,
    0x52, 0x4B, 0x47, 0x42, 0x31, 0x30, 0x00, 0x01,
};

pub const Wave5Error = error{
    LossyKvModeForbiddenInLosslessTier,
    InvalidKvMode,
    InvalidMaxContext,
    InvalidMaxSlots,
    InvalidExternalRing,
    SlotOutOfRange,
    InvalidSlotFork,
    SnapshotNotFound,
    CrossTierPrefixRejected,
    OutOfMemory,
};

/// Wave 5 KV memory / attention management modes.
pub const Wave5KvMode = enum(u8) {
    full_vmm = 0,
    qsa = 1,
    orbital_qsa = 2,
    narmer_nope = 3,
    kivi2 = 4,
    keepkv20 = 5,
    narmer_orbital = 6,
    orbital_kivi2 = 7,

    /// Strict CLI flag string parser (`"full-vmm"`, `"qsa"`, `"orbital-qsa"`, `"narmer-nope"`, `"kivi2"`, `"keepkv20"`, `"narmer-orbital"`, `"orbital-kivi2"`).
    pub fn parseCli(raw: []const u8) Wave5Error!Wave5KvMode {
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        if (std.mem.eql(u8, trimmed, "full-vmm")) return .full_vmm;
        if (std.mem.eql(u8, trimmed, "qsa")) return .qsa;
        if (std.mem.eql(u8, trimmed, "orbital-qsa")) return .orbital_qsa;
        if (std.mem.eql(u8, trimmed, "narmer-nope")) return .narmer_nope;
        if (std.mem.eql(u8, trimmed, "kivi2")) return .kivi2;
        if (std.mem.eql(u8, trimmed, "keepkv20")) return .keepkv20;
        if (std.mem.eql(u8, trimmed, "narmer-orbital")) return .narmer_orbital;
        if (std.mem.eql(u8, trimmed, "orbital-kivi2")) return .orbital_kivi2;
        return error.InvalidKvMode;
    }

    /// Canonical CLI & `/metrics` string representation matching `bench_glimmer_4m_orbital.py`.
    pub fn toCliString(self: Wave5KvMode) []const u8 {
        return switch (self) {
            .full_vmm => "full-vmm",
            .qsa => "qsa",
            .orbital_qsa => "orbital-qsa",
            .narmer_nope => "narmer-nope",
            .kivi2 => "kivi2",
            .keepkv20 => "keepkv20",
            .narmer_orbital => "narmer-orbital",
            .orbital_kivi2 => "orbital-kivi2",
        };
    }

    /// Returns true for modes that perform lossy or selective KV approximation (forbidden on :8085).
    pub fn isLossy(self: Wave5KvMode) bool {
        return self != .full_vmm;
    }

    /// Returns true when the mode activates the Grace C2C Orbital recall ring.
    pub fn usesOrbitalRing(self: Wave5KvMode) bool {
        return self == .orbital_qsa or self == .narmer_orbital or self == .orbital_kivi2;
    }
};

/// Unified Wave 5 controller configuration.
/// Defaults to fail-safe `:8085` strict lossless (`is_lossless = true`, `kv_mode = .full_vmm`).
pub const Wave5Config = struct {
    /// `true` => `:8085` `--hyperdrive lossless` (0.000000 KL guaranteed).
    /// `false` => `:8086` `--hyperdrive superluminal` (supports all 4 KV modes).
    is_lossless: bool = true,
    kv_mode: Wave5KvMode = .full_vmm,

    // Effective policy flags (normalized by `validateAndNormalizeConfig`)
    qsa_enabled: bool = false,
    orbital_enabled: bool = false,
    narmer_nope_enabled: bool = false,
    qsa_threshold: i32 = std.math.maxInt(i32),
    orbital_ring_enabled: bool = false,

    // Strictly 0.000000 KL Wave 5 accelerators (allowed on BOTH :8085 and :8086)
    radix_prefix_enabled: bool = true,
    cascade_df2_enabled: bool = true,
    max_context: u32 = MAX_CONTEXT_TOKENS,

    // Tier identity & geometry
    max_slots: usize = MAX_SLOTS,
    tier_commit_sha256: [32]u8 = DEFAULT_MODEL_COMMIT_SHA256,
    kv_dtype: radix.KvDtype = .nvfp4,
    swa_window: u32 = radix.DEFAULT_SWA_WINDOW,
    overlay_gen: u64 = 0,
    /// `0` on `:8085` lossless; `0x4F524253` (`ORBITAL_TIER_MAGIC`) on `:8086` superluminal.
    tier_magic: u32 = 0,

    // Subsystem configs
    radix_config: radix.CoordinatorConfig = .{},
    orbital_workers: usize = 2,
    orbital_spill_dir: ?[]const u8 = null,
    max_orbital_snapshots: usize = 256,
    orbital_index_cfg: orbital.OrbitalIndexConfig = .{},
    orbital_retrieve_cfg: orbital.RetrieveConfig = .{},
    orbital_resolve_cfg: orbital.ResolveConfig = .{},
    start_async_workers: bool = true,
    vmm_bytes_per_block: u64 = DEFAULT_VMM_BYTES_PER_BLOCK,

    // Optional external C2C mapped ring (e.g. CUDA `cudaHostAllocMapped` h_ring) for :8086 orbital_qsa.
    // Strictly rejected if provided on :8085 lossless!
    external_ring_ptr: ?[*]orbital.GlimmerOrbitalForcedBlocks = null,
    external_ring_slots: usize = 0,
};

/// Canonical non-zero 64-bit tier commit hash derived from the 256-bit `tier_hash`.
/// Matches `strata_glimmer_qsa_4m.cuh` (`tier_commit_hash != 0ULL` on :8086).
pub inline fn deriveTierCommitHash64(tier_hash: [32]u8) u64 {
    const raw_h = std.mem.readInt(u64, tier_hash[0..8], .little);
    return if (raw_h != 0) raw_h else 1;
}

/// Hard `:8085` lossless `0.000000 KL` enforcement and `:8086` superluminal normalization.
/// Fail-closed: returns `error.LossyKvModeForbiddenInLosslessTier` if `is_lossless == true`
/// and caller requests ANY lossy KV mode OR passes ANY conflicting lossy flag (`qsa_enabled`,
/// `orbital_enabled`, `narmer_nope_enabled`, `orbital_ring_enabled`, `tier_magic != 0`,
/// `qsa_threshold != maxInt(i32)`, `external_ring_ptr != null`, or spill config).
/// On `:8086`, fails closed with `error.InvalidExternalRing` if `max_slots > external_ring_slots`.
pub fn validateAndNormalizeConfig(raw: Wave5Config) Wave5Error!Wave5Config {
    const max_ctx_cap: u32 = if (!raw.is_lossless and raw.kv_mode == .narmer_orbital)
        MAX_NARMER_ORBITAL_CONTEXT_TOKENS
    else
        MAX_CONTEXT_TOKENS;
    if (raw.max_context < radix.BLK_TOKENS or raw.max_context > max_ctx_cap) {
        return error.InvalidMaxContext;
    }
    if (raw.max_slots == 0 or raw.max_slots > MAX_SLOTS) {
        return error.InvalidMaxSlots;
    }

    var cfg = raw;
    if (cfg.vmm_bytes_per_block == 0) {
        cfg.vmm_bytes_per_block = DEFAULT_VMM_BYTES_PER_BLOCK;
    }
    // Propagate exact VMM block geometry (119,808 B for Glimmer 1.5 13-layer NVFP4) to Radix NVMe slab
    if (cfg.radix_config.nvme_bytes_per_block == radix.DEFAULT_NVME_BYTES_PER_BLOCK) {
        cfg.radix_config.nvme_bytes_per_block = cfg.vmm_bytes_per_block;
    }
    if (cfg.max_orbital_snapshots == 0) {
        cfg.max_orbital_snapshots = 256;
    }

    if (cfg.is_lossless) {
        // FAIL-CLOSED guard against ANY lossy/approximate KV mode or conflicting lossy flag on :8085!
        if (cfg.kv_mode.isLossy() or
            cfg.qsa_enabled or
            cfg.orbital_enabled or
            cfg.narmer_nope_enabled or
            cfg.orbital_ring_enabled or
            cfg.tier_magic != 0 or
            cfg.qsa_threshold != std.math.maxInt(i32) or
            cfg.external_ring_ptr != null or
            cfg.external_ring_slots != 0 or
            cfg.orbital_spill_dir != null or
            cfg.orbital_index_cfg.spill_path != null)
        {
            return error.LossyKvModeForbiddenInLosslessTier;
        }
        // Preserve lossless Wave 5 accelerators (`radix_prefix_enabled`, `cascade_df2_enabled`, `max_context`)
        return cfg;
    }

    // Validate optional external C2C mapped ring pointer alignment & capacity on :8086 (fail-closed!)
    if (cfg.external_ring_ptr) |ext_ptr| {
        if (cfg.external_ring_slots == 0 or (@intFromPtr(ext_ptr) % 64) != 0 or cfg.max_slots > cfg.external_ring_slots) {
            return error.InvalidExternalRing;
        }
    }

    // :8086 Superluminal tier: supports all 4 KV modes with tier_magic = 0x4F524253
    cfg.tier_magic = orbital.ORBITAL_TIER_MAGIC;
    switch (cfg.kv_mode) {
        .full_vmm => {
            cfg.qsa_enabled = false;
            cfg.orbital_enabled = false;
            cfg.narmer_nope_enabled = false;
            cfg.orbital_ring_enabled = false;
            cfg.qsa_threshold = std.math.maxInt(i32);
        },
        .qsa => {
            cfg.qsa_enabled = true;
            cfg.orbital_enabled = false;
            cfg.narmer_nope_enabled = false;
            cfg.orbital_ring_enabled = false;
            if (cfg.qsa_threshold <= 0 or cfg.qsa_threshold == std.math.maxInt(i32)) {
                cfg.qsa_threshold = DEFAULT_QSA_THRESHOLD;
            }
        },
        .orbital_qsa, .orbital_kivi2 => {
            cfg.qsa_enabled = true;
            cfg.orbital_enabled = true;
            cfg.narmer_nope_enabled = false;
            cfg.orbital_ring_enabled = true;
            if (cfg.qsa_threshold <= 0 or cfg.qsa_threshold == std.math.maxInt(i32)) {
                cfg.qsa_threshold = DEFAULT_QSA_THRESHOLD;
            }
        },
        .narmer_nope => {
            cfg.qsa_enabled = false;
            cfg.orbital_enabled = false;
            cfg.narmer_nope_enabled = true;
            cfg.orbital_ring_enabled = false;
            cfg.qsa_threshold = std.math.maxInt(i32);
        },
        .kivi2, .keepkv20 => {
            cfg.qsa_enabled = false;
            cfg.orbital_enabled = false;
            cfg.narmer_nope_enabled = false;
            cfg.orbital_ring_enabled = false;
            cfg.qsa_threshold = std.math.maxInt(i32);
        },
        .narmer_orbital => {
            cfg.qsa_enabled = false;
            cfg.orbital_enabled = true;
            cfg.narmer_nope_enabled = true;
            cfg.orbital_ring_enabled = true;
            cfg.qsa_threshold = std.math.maxInt(i32);
            cfg.orbital_index_cfg.max_tokens = MAX_NARMER_ORBITAL_CONTEXT_TOKENS;
            cfg.orbital_index_cfg.segmenter.max_tokens = MAX_NARMER_ORBITAL_CONTEXT_TOKENS;
            // recalled[256] holds exactly 8 x 32-token L1 blocks verbatim.
            // Disable prev_ctx expansion and gap-merging so all 8 slots hold distinct top-relevance blocks!
            if (cfg.orbital_resolve_cfg.block_budget == 0 or cfg.orbital_resolve_cfg.block_budget > 8) {
                cfg.orbital_resolve_cfg.block_budget = 8;
            }
            cfg.orbital_resolve_cfg.include_prev_ctx = false;
            cfg.orbital_resolve_cfg.max_prev_ctx_blocks_per_hit = 0;
            cfg.orbital_resolve_cfg.merge_adjacent_gap = 0;
        },
    }

    return cfg;
}

/// Derives a cryptographically domain-separated `radix.TierNamespace` binding
/// model commit SHA256, lossless/superluminal tier, exact `kv_mode`, `tier_magic`,
/// `qsa_threshold`, KV dtype, SWA window, overlay generation, and DFlash-2 cascade state.
/// Guarantees distinct `tier_commit_sha256` and `tierHash()` across :8085, all four
/// :8086 `Wave5KvMode`s, and distinct `:8086` `qsa_threshold` settings.
pub fn deriveTierNamespace(cfg: Wave5Config) radix.TierNamespace {
    var h = std.crypto.hash.Blake3.init(.{});
    h.update("GLIMMER-WAVE5-TIER-COMMIT-V1\x00");
    h.update(&cfg.tier_commit_sha256);
    h.update(if (cfg.is_lossless) "tier:lossless:8085\x00" else "tier:superluminal:8086\x00");
    h.update("kv_mode:");
    h.update(cfg.kv_mode.toCliString());
    h.update("\x00");

    var magic_le: [4]u8 = undefined;
    std.mem.writeInt(u32, &magic_le, cfg.tier_magic, .little);
    h.update(&magic_le);

    var thresh_le: [4]u8 = undefined;
    std.mem.writeInt(i32, &thresh_le, cfg.qsa_threshold, .little);
    h.update(&thresh_le);

    var derived_commit: [32]u8 = undefined;
    h.final(&derived_commit);

    return radix.TierNamespace{
        .tier_commit_sha256 = derived_commit,
        .kv_dtype = @intFromEnum(cfg.kv_dtype),
        .swa_window = cfg.swa_window,
        .is_lossless = cfg.is_lossless,
        .overlay_gen = cfg.overlay_gen,
        .has_dflash2 = cfg.cascade_df2_enabled,
    };
}

// =============================================================================
// 2. O(1) Refcounted Immutable Orbital Snapshot Table (:8086 orbital_qsa ONLY)
// =============================================================================

/// Immutable checkpoint of a slot's `OrbitalIndex` frozen via O(1) move.
/// Multiple forked agents share the exact same snapshot concurrently with zero
/// data duplication and zero lock contention during retrieval.
pub const OrbitalSnapshot = struct {
    snapshot_id: u64,
    parent_snapshot_id: u64,
    parent_ptr: ?*OrbitalSnapshot,
    index: orbital.OrbitalIndex,
    max_l1_blk: u32,
    statement_count: u64,
    depth: u16 = 1,
    last_access_tick: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    ref_count: std.atomic.Value(u32),
};

/// Thread-safe refcounted snapshot table enabling O(1) Orbital+Radix fork
/// inheritance across multi-agent branches on `:8086`, with bounded LRU table
/// eviction and UAF-free refcount release.
pub const OrbitalSnapshotTable = struct {
    allocator: std.mem.Allocator,
    rwlock: std.Thread.RwLock = .{},
    next_id: std.atomic.Value(u64) = std.atomic.Value(u64).init(1),
    access_clock: std.atomic.Value(u64) = std.atomic.Value(u64).init(1),
    max_snapshots: usize = 256,
    entries: std.AutoHashMapUnmanaged(u64, *OrbitalSnapshot) = .{},

    pub fn init(allocator: std.mem.Allocator) OrbitalSnapshotTable {
        return .{
            .allocator = allocator,
        };
    }

    pub fn initWithLimit(allocator: std.mem.Allocator, max_snapshots: usize) OrbitalSnapshotTable {
        return .{
            .allocator = allocator,
            .max_snapshots = @max(@as(usize, 1), max_snapshots),
        };
    }

    pub fn deinit(self: *OrbitalSnapshotTable) void {
        self.rwlock.lock();
        defer self.rwlock.unlock();

        var it = self.entries.valueIterator();
        while (it.next()) |snap_ptr| {
            self.releaseRef(snap_ptr.*);
        }
        self.entries.deinit(self.allocator);
    }

    pub const CreatedSnapshot = struct {
        id: u64,
        ptr: *OrbitalSnapshot,
    };

    /// Evicts coldest table-only (`ref_count == 1`) snapshots in LRU order until
    /// `self.entries.count() <= target_max` or no unpinned table-only entries remain.
    /// Releases evicted snapshots strictly outside `rwlock` so unreferenced parent
    /// chains cascade cleanly down to `target_max`!
    pub fn evictExcessTableOnly(
        self: *OrbitalSnapshotTable,
        target_max: usize,
        protected: ?*OrbitalSnapshot,
    ) void {
        while (true) {
            var evicted_snap: ?*OrbitalSnapshot = null;
            {
                self.rwlock.lock();
                defer self.rwlock.unlock();
                if (self.entries.count() <= target_max) return;

                var victim_id: ?u64 = null;
                var victim_tick: u64 = std.math.maxInt(u64);
                var it = self.entries.iterator();
                while (it.next()) |kv| {
                    const cand = kv.value_ptr.*;
                    if (cand == protected) continue;
                    if (cand.ref_count.load(.acquire) == 1) {
                        const t = cand.last_access_tick.load(.acquire);
                        if (victim_id == null or t < victim_tick) {
                            victim_id = kv.key_ptr.*;
                            victim_tick = t;
                        }
                    }
                }
                if (victim_id) |vid| {
                    if (self.entries.fetchRemove(vid)) |removed| {
                        evicted_snap = removed.value;
                    }
                }
            }
            if (evicted_snap) |ev| {
                self.releaseRef(ev);
            } else {
                return;
            }
        }
    }

    /// Creates a new immutable snapshot by moving ownership of `moved_index` in O(1),
    /// directly chaining to an already-live `parent_ptr` (even if evicted from table).
    /// Evicts coldest table-only (`ref_count == 1`) snapshots when `entries.count() > max_snapshots`.
    /// Initial `ref_count = 1 (table ownership) + extra_refs`.
    /// On error, caller retains ownership of `moved_index`.
    pub fn createFromMovedIndexWithParent(
        self: *OrbitalSnapshotTable,
        parent_ptr: ?*OrbitalSnapshot,
        moved_index: orbital.OrbitalIndex,
        max_l1_blk: u32,
        extra_refs: u32,
    ) Wave5Error!CreatedSnapshot {
        const snap = self.allocator.create(OrbitalSnapshot) catch return error.OutOfMemory;
        errdefer self.allocator.destroy(snap);

        var created: CreatedSnapshot = undefined;
        {
            self.rwlock.lock();
            defer self.rwlock.unlock();

            const id = self.next_id.fetchAdd(1, .monotonic);
            self.entries.ensureUnusedCapacity(self.allocator, 1) catch return error.OutOfMemory;

            // Point of no return (infallible mutations only)
            if (parent_ptr) |p| {
                _ = p.ref_count.fetchAdd(1, .acq_rel);
            }

            const stmt_cnt: u64 = @intCast(moved_index.recordCount());
            const depth: u16 = if (parent_ptr) |p| (p.depth +| 1) else 1;
            const tick = self.access_clock.fetchAdd(1, .monotonic);
            snap.* = .{
                .snapshot_id = id,
                .parent_snapshot_id = if (parent_ptr) |p| p.snapshot_id else 0,
                .parent_ptr = parent_ptr,
                .index = moved_index,
                .max_l1_blk = max_l1_blk,
                .statement_count = stmt_cnt,
                .depth = depth,
                .last_access_tick = std.atomic.Value(u64).init(tick),
                .ref_count = std.atomic.Value(u32).init(1 + extra_refs),
            };
            self.entries.putAssumeCapacityNoClobber(id, snap);
            created = .{ .id = id, .ptr = snap };
        }
        // Evict any excess unpinned table-only snapshots AFTER releasing `rwlock`
        self.evictExcessTableOnly(self.max_snapshots, created.ptr);
        return created;
    }

    /// Creates a new immutable snapshot by looking up `parent_snapshot_id` in the table.
    pub fn createFromMovedIndex(
        self: *OrbitalSnapshotTable,
        parent_snapshot_id: u64,
        moved_index: orbital.OrbitalIndex,
        max_l1_blk: u32,
        extra_refs: u32,
    ) Wave5Error!u64 {
        var parent_ptr: ?*OrbitalSnapshot = null;
        if (parent_snapshot_id != 0) {
            parent_ptr = self.retainPtr(parent_snapshot_id) orelse return error.SnapshotNotFound;
        }
        defer if (parent_ptr) |p| self.releaseRef(p);
        const created = try self.createFromMovedIndexWithParent(parent_ptr, moved_index, max_l1_blk, extra_refs);
        return created.id;
    }

    /// O(1) atomic refcount retain returning the direct snapshot pointer.
    pub fn retainPtr(self: *OrbitalSnapshotTable, snapshot_id: u64) ?*OrbitalSnapshot {
        if (snapshot_id == 0) return null;
        self.rwlock.lockShared();
        defer self.rwlock.unlockShared();
        if (self.entries.get(snapshot_id)) |snap| {
            _ = snap.ref_count.fetchAdd(1, .acq_rel);
            snap.last_access_tick.store(self.access_clock.fetchAdd(1, .monotonic), .release);
            return snap;
        }
        return null;
    }

    /// O(1) atomic refcount retain for fork inheritance.
    pub fn retain(self: *OrbitalSnapshotTable, snapshot_id: u64) bool {
        return self.retainPtr(snapshot_id) != null;
    }

    /// Zero-lock, zero-HashMap lineage walk starting from a caller-retained `*OrbitalSnapshot`.
    pub fn collectLineageFromPtr(
        head: ?*OrbitalSnapshot,
        out_lineage: []*OrbitalSnapshot,
    ) usize {
        var n: usize = 0;
        var cur = head;
        while (cur) |s| {
            if (n >= out_lineage.len) break;
            out_lineage[n] = s;
            n += 1;
            cur = s.parent_ptr;
        }
        return n;
    }

    /// Returns snapshot's recorded `max_l1_blk` if present.
    pub fn getMaxL1Blk(self: *OrbitalSnapshotTable, snapshot_id: u64) u32 {
        if (snapshot_id == 0) return 0;
        self.rwlock.lockShared();
        defer self.rwlock.unlockShared();
        if (self.entries.get(snapshot_id)) |snap| {
            return snap.max_l1_blk;
        }
        return 0;
    }

    /// Returns total live snapshot count in table.
    pub fn count(self: *OrbitalSnapshotTable) usize {
        self.rwlock.lockShared();
        defer self.rwlock.unlockShared();
        return self.entries.count();
    }

    /// Acquires and retains the head snapshot of `start_snapshot_id` and populates
    /// `out_lineage` (newest -> oldest). Because each child snapshot retains its parent,
    /// retaining `out_lineage[0]` keeps the entire ancestor chain alive until caller
    /// calls `releaseLineage(out_lineage[0..n])`.
    pub fn acquireLineage(
        self: *OrbitalSnapshotTable,
        start_snapshot_id: u64,
        out_lineage: []*OrbitalSnapshot,
    ) usize {
        if (start_snapshot_id == 0 or out_lineage.len == 0) return 0;
        self.rwlock.lockShared();
        defer self.rwlock.unlockShared();

        const head = self.entries.get(start_snapshot_id) orelse return 0;
        _ = head.ref_count.fetchAdd(1, .acq_rel);
        head.last_access_tick.store(self.access_clock.fetchAdd(1, .monotonic), .release);

        var n: usize = 0;
        var cur: ?*OrbitalSnapshot = head;
        while (cur) |s| {
            if (n >= out_lineage.len) break;
            out_lineage[n] = s;
            n += 1;
            cur = s.parent_ptr;
        }
        return n;
    }

    pub fn releaseLineage(self: *OrbitalSnapshotTable, lineage: []const *OrbitalSnapshot) void {
        if (lineage.len == 0) return;
        self.releaseRef(lineage[0]);
    }

    /// Releases one external (slot) reference by snapshot ID with ZERO UAF / double-free window:
    /// decrements `ref_count` strictly while holding `rwlock.lockShared()` (when `ref_count > 1`,
    /// the table's own ref prevents concurrent destruction), or upgrades to exclusive `lock()`
    /// before removing and destroying if `ref_count == 1`.
    /// Returns `true` if a reference was released via the table, `false` if already removed.
    pub fn releaseById(self: *OrbitalSnapshotTable, snapshot_id: u64) bool {
        if (snapshot_id == 0) return false;

        // Fast path under shared lock: decrement while table entry keeps `snap` pinned alive!
        var needs_exclusive_destroy = false;
        {
            self.rwlock.lockShared();
            defer self.rwlock.unlockShared();
            const snap = self.entries.get(snapshot_id) orelse return false;
            var cur = snap.ref_count.load(.acquire);
            while (cur > 1) {
                if (snap.ref_count.cmpxchgWeak(cur, cur - 1, .acq_rel, .acquire)) |updated| {
                    cur = updated;
                } else {
                    return true;
                }
            }
            if (cur == 1) {
                needs_exclusive_destroy = true;
            }
        }

        // Slow defensive path: ref_count reached 1 while still in table -> serialize with
        // `removeFromTable` under exclusive `lock()` so ONLY ONE thread can ever destroy `snap`!
        if (needs_exclusive_destroy) {
            var to_destroy: ?*OrbitalSnapshot = null;
            {
                self.rwlock.lock();
                defer self.rwlock.unlock();
                if (self.entries.get(snapshot_id)) |snap| {
                    var cur = snap.ref_count.load(.acquire);
                    while (cur > 1) {
                        if (snap.ref_count.cmpxchgWeak(cur, cur - 1, .acq_rel, .acquire)) |updated| {
                            cur = updated;
                        } else {
                            return true;
                        }
                    }
                    if (cur == 1) {
                        _ = self.entries.remove(snapshot_id);
                        to_destroy = snap;
                    }
                }
            }
            if (to_destroy) |snap| {
                self.releaseRef(snap);
                return true;
            }
        }
        return false;
    }

    /// Removes `snapshot_id` from the table index and drops the table's ownership ref.
    /// Any slots or in-flight queries still holding a ref keep it safely alive until release.
    pub fn removeFromTable(self: *OrbitalSnapshotTable, snapshot_id: u64) bool {
        if (snapshot_id == 0) return false;
        var snap_opt: ?*OrbitalSnapshot = null;
        {
            self.rwlock.lock();
            defer self.rwlock.unlock();
            if (self.entries.fetchRemove(snapshot_id)) |kv| {
                snap_opt = kv.value;
            }
        }
        if (snap_opt) |snap| {
            self.releaseRef(snap);
            return true;
        }
        return false;
    }

    /// Iterative, deadlock-free refcount release destroying unreferenced snapshot chains.
    pub fn releaseRef(self: *OrbitalSnapshotTable, start: *OrbitalSnapshot) void {
        var cur: ?*OrbitalSnapshot = start;
        while (cur) |snap| {
            const prev = snap.ref_count.fetchSub(1, .acq_rel);
            std.debug.assert(prev > 0);
            if (prev > 1) return;
            const next_parent = snap.parent_ptr;
            snap.index.deinit();
            self.allocator.destroy(snap);
            cur = next_parent;
        }
    }
};

// =============================================================================
// 3. Recall Latency Telemetry Tracker (Zero-Alloc Sliding Window)
// =============================================================================

pub const RecallLatencyStats = struct {
    count: u64 = 0,
    last_ms: f64 = 0.0,
    mean_ms: f64 = 0.0,
    p50_ms: f64 = 0.0,
    p95_ms: f64 = 0.0,
    min_ms: f64 = 0.0,
    max_ms: f64 = 0.0,
};

pub const RecallLatencyTracker = struct {
    pub const WINDOW_CAP: usize = 512;

    mu: std.Thread.Mutex = .{},
    samples: [WINDOW_CAP]f64 = [_]f64{0.0} ** WINDOW_CAP,
    write_idx: usize = 0,
    filled: usize = 0,
    count: u64 = 0,
    last_ms: f64 = 0.0,
    mean_ms: f64 = 0.0,
    min_ms: f64 = 0.0,
    max_ms: f64 = 0.0,

    pub fn record(self: *RecallLatencyTracker, raw_ms: f64) void {
        // Ignore non-finite (NaN/Inf) or negative samples cleanly instead of mapping
        // them to 0.0 (which would corrupt min_ms and dilute p50/p95/mean downward!).
        if (!std.math.isFinite(raw_ms) or raw_ms < 0.0) return;
        const ms = raw_ms;

        self.mu.lock();
        defer self.mu.unlock();

        self.samples[self.write_idx] = ms;
        self.write_idx = (self.write_idx + 1) % WINDOW_CAP;
        if (self.filled < WINDOW_CAP) self.filled += 1;

        if (self.count == 0) {
            self.min_ms = ms;
            self.max_ms = ms;
            self.mean_ms = ms;
            self.count = 1;
        } else {
            if (ms < self.min_ms) self.min_ms = ms;
            if (ms > self.max_ms) self.max_ms = ms;
            self.count +|= 1;
            // Overflow-safe incremental Welford mean (never overflows to +Inf even at 1e308!)
            const n_f: f64 = @floatFromInt(self.count);
            const delta = ms - self.mean_ms;
            if (std.math.isFinite(delta)) {
                self.mean_ms += delta / n_f;
            } else {
                self.mean_ms = self.mean_ms * ((n_f - 1.0) / n_f) + (ms / n_f);
            }
        }
        self.last_ms = ms;
    }

    pub fn snapshot(self: *RecallLatencyTracker) RecallLatencyStats {
        var buf: [WINDOW_CAP]f64 = undefined;
        var n: usize = 0;
        var out = RecallLatencyStats{};

        {
            self.mu.lock();
            defer self.mu.unlock();
            out.count = self.count;
            if (self.count == 0) return out;
            out.last_ms = sanitizeFiniteNonNeg(self.last_ms);
            out.mean_ms = sanitizeFiniteNonNeg(self.mean_ms);
            out.min_ms = sanitizeFiniteNonNeg(self.min_ms);
            out.max_ms = sanitizeFiniteNonNeg(self.max_ms);
            n = self.filled;
            @memcpy(buf[0..n], self.samples[0..n]);
        }

        if (n > 0) {
            std.sort.pdq(f64, buf[0..n], {}, std.sort.asc(f64));
            out.p50_ms = sanitizeFiniteNonNeg(buf[n / 2]);
            out.p95_ms = sanitizeFiniteNonNeg(buf[(n * 95) / 100]);
        }
        return out;
    }
};

const MAX_METRIC_PRINT_F64: f64 = 1.0e15;

inline fn sanitizeFiniteNonNeg(v: f64) f64 {
    if (!std.math.isFinite(v) or v <= 0.0) return 0.0;
    return v;
}

inline fn clampMetricForPrint(v: f64) f64 {
    if (!std.math.isFinite(v) or v <= 0.0) return 0.0;
    return @min(v, MAX_METRIC_PRINT_F64);
}

inline fn sanitizeUnsafeExcessInput(v: f64) f64 {
    // Fail-closed: +Inf saturates to floatMax(f64); NaN or negative penalizes by 1.0.
    if (std.math.isPositiveInf(v)) return std.math.floatMax(f64);
    if (!std.math.isFinite(v) or v < 0.0) return 1.0;
    if (v == 0.0) return 0.0;
    return v;
}

inline fn sanitizeUnsafeExcessTotal(v: f64) f64 {
    if (std.math.isPositiveInf(v)) return std.math.floatMax(f64);
    if (!std.math.isFinite(v) or v < 0.0) return 1.0;
    return v;
}

inline fn clampUnsafeForPrint(v: f64) f64 {
    const clean = sanitizeUnsafeExcessTotal(v);
    return @min(clean, MAX_METRIC_PRINT_F64);
}

// =============================================================================
// 4. Lifecycle Result & Telemetry Snapshot Types
// =============================================================================

pub const Wave5PrefixDecision = struct {
    hit: bool = false,
    matched_tokens: u32 = 0,
    matched_block_count: u32 = 0,
    checkpoint_tokens: u32 = 0,
    recompute_swa_tail_tokens: u32 = 0,
    /// SWA-2048-safe resume token position (0.000000 KL exact parity on :8085).
    resume_token_pos: u32 = 0,
    /// Prompt tokens saved from GPU prefill.
    saved_tokens: u32 = 0,
    matched_blocks: []u32 = &.{},
    /// Pinned Radix node (release via `releasePrefixPin` / `releasePrefixPinVerified` when request finishes).
    node_id: radix.NodeId = radix.INVALID_NODE,
    node_generation: u32 = 0,
    checkpoint_node_id: radix.NodeId = radix.INVALID_NODE,
    /// Inherited Orbital-QSA snapshot ID on :8086 (strictly 0 on :8085 lossless).
    orbital_snapshot_id: u64 = 0,
    exact_swa_checkpoint_hit: bool = false,
    swa_checkpoint_valid: bool = false,
    dflash2_checkpoint_valid: bool = false,
    needs_nvme_restore: bool = false,
    nvme_slab_offset: ?u64 = null,
    nvme_restore_blocks: u32 = 0,
    matched_chain_hash: [16]u8 = .{0} ** 16,
    tier_hash: [32]u8 = .{0} ** 32,
};

pub const CommitPrefixResult = struct {
    insert: radix.InsertResult,
    orbital_snapshot_id: u64 = 0,
};

pub const Wave5ForkResult = struct {
    branch_fork: radix.BranchFork,
    parent_slot: usize,
    child_slot: usize,
    orbital_snapshot_id: u64 = 0,
    orbital_inherited: bool = false,
};

pub const OrbitalPrepareResult = struct {
    published: bool = false,
    seq_gen: u32 = 0,
    n_blocks: u32 = 0,
    max_l1_blk: u32 = 0,
    hits_count: usize = 0,
    recall_ms: f64 = 0.0,
    tier_magic: u32 = 0,
    tier_commit_hash: u64 = 0,
};

pub const Wave5MetricsSnapshot = struct {
    vmm_used_mib: f64 = 0.0,
    nvme_spilled_mib: f64 = 0.0,
    vram_mib: f64 = 0.0,
    rss_mib: f64 = 0.0,
    orbital_enabled: bool = false,
    orbital_recall_p50_ms: f64 = 0.0,
    orbital_recall_last_ms: f64 = 0.0,
    orbital_recall_mean_ms: f64 = 0.0,
    orbital_recall_count: u64 = 0,
    qsa_enabled: bool = false,
    narmer_nope_enabled: bool = false,
    radix_prefix_enabled: bool = true,
    cascade_df2_enabled: bool = true,
    kv_mode: Wave5KvMode = .full_vmm,
    is_lossless: bool = true,
    max_context: u32 = MAX_CONTEXT_TOKENS,
    radix_prefix_hits: u64 = 0,
    radix_prefix_misses: u64 = 0,
    radix_hit_ratio: f64 = 0.0,
    radix_saved_tokens: u64 = 0,
    radix_branch_forks: u64 = 0,
    cascade_m16_steps: u64 = 0,
    cascade_m32_df2_steps: u64 = 0,
    cascade_m32_sam_steps: u64 = 0,
    cascade_m16_accepted_tokens: u64 = 0,
    cascade_m32_df2_accepted_tokens: u64 = 0,
    cascade_m32_sam_accepted_tokens: u64 = 0,
    unsafe_excess_total: f64 = 0.0,
};

// =============================================================================
// 5. Unified `GlimmerWave5Controller` (Zero-Leak, Thread-Safe)
// =============================================================================

pub const GlimmerWave5Controller = struct {
    allocator: std.mem.Allocator,
    config: Wave5Config,
    tier_ns: radix.TierNamespace,
    tier_hash: [32]u8,
    /// Per-tier Blake3 MAC key authenticating `GLMRKV01` NVMe record headers.
    tier_mac_key: [32]u8 = .{0} ** 32,
    /// Canonical 64-bit tier commit hash matching `strata_glimmer_qsa_4m.cuh`
    /// (`0` on `:8085` lossless; non-zero derived from `tier_hash[0..8]` on `:8086`).
    tier_commit_hash: u64,

    // Strictly tier-bound Radix Prefix + CoW VMM coordinator (active on :8085 and :8086)
    radix_tree: radix.RadixPrefixCoordinator,

    // Orbital Grace registry + 64B-aligned C2C forced ring + O(1) snapshot table.
    // STRICTLY NULL on :8085 lossless and on non-orbital_qsa modes!
    orbital_reg: ?*orbital.OrbitalSlotRegistry = null,
    snapshot_table: ?OrbitalSnapshotTable = null,

    // Per-slot Orbital lineage, spill rotation & turn tracking (`slot_snap_ptrs`/`slot_spill_gens` protected by `slot.mu`)
    slot_snapshots: [MAX_SLOTS]std.atomic.Value(u64) = initAtomicArray(u64, MAX_SLOTS, 0),
    slot_snap_ptrs: [MAX_SLOTS]?*OrbitalSnapshot = [_]?*OrbitalSnapshot{null} ** MAX_SLOTS,
    slot_spill_gens: [MAX_SLOTS]u64 = [_]u64{0} ** MAX_SLOTS,
    slot_turns: [MAX_SLOTS]std.atomic.Value(u32) = initAtomicArray(u32, MAX_SLOTS, 0),
    slot_max_l1_blk: [MAX_SLOTS]std.atomic.Value(u32) = initAtomicArray(u32, MAX_SLOTS, 0),

    // Telemetry counters (all thread-safe)
    radix_prefix_hits: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    radix_prefix_misses: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    radix_saved_tokens: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    radix_branch_forks: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    cascade_m16_steps: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    cascade_m32_df2_steps: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    cascade_m32_sam_steps: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    cascade_m16_accepted_tokens: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    cascade_m32_df2_accepted_tokens: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    cascade_m32_sam_accepted_tokens: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    recall_tracker: RecallLatencyTracker = .{},

    // Optional external VMM / NVMe / VRAM / RSS byte telemetry reported by server/pager
    vmm_used_bytes_override: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    vmm_override_set: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    nvme_spilled_bytes_override: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    nvme_override_set: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    vram_used_bytes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    rss_used_bytes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    // Monotonic fail-closed safety excess accumulator (bitcast f64, initialized to 0.0)
    unsafe_excess_bits: std.atomic.Value(u64) = std.atomic.Value(u64).init(@bitCast(@as(f64, 0.0))),

    fn initAtomicArray(comptime T: type, comptime N: usize, comptime val: T) [N]std.atomic.Value(T) {
        var arr: [N]std.atomic.Value(T) = undefined;
        for (0..N) |i| {
            arr[i] = std.atomic.Value(T).init(val);
        }
        return arr;
    }

    /// Initializes the unified Wave 5 controller after enforcing fail-closed `:8085`
    /// tier policy. Constructs `self.radix_tree` and `self.snapshot_table` strictly
    /// IN-PLACE on the heap before any lock acquisition (zero move of used RwLocks!).
    /// Instantiates `OrbitalSlotRegistry`, `GlimmerOrbitalForcedRing` (or binds
    /// `cfg.external_ring_ptr`), and `OrbitalSnapshotTable` ONLY when
    /// `!cfg.is_lossless and cfg.kv_mode == .orbital_qsa`.
    pub fn init(allocator: std.mem.Allocator, raw_cfg: Wave5Config) !*GlimmerWave5Controller {
        var cfg = try validateAndNormalizeConfig(raw_cfg);
        const ns = deriveTierNamespace(cfg);

        const self = try allocator.create(GlimmerWave5Controller);
        errdefer allocator.destroy(self);

        // Construct `self.*` on the heap FIRST with fresh, never-locked `radix_tree`
        // so `self.radix_tree.rwlock` and `self.snapshot_table.?.rwlock` are NEVER moved
        // by value after first lock!
        self.* = .{
            .allocator = allocator,
            .config = cfg,
            .tier_ns = ns,
            .tier_hash = .{0} ** 32,
            .tier_mac_key = .{0} ** 32,
            .tier_commit_hash = 0,
            .radix_tree = radix.RadixPrefixCoordinator.init(allocator, cfg.radix_config),
            .orbital_reg = null,
            .snapshot_table = null,
        };
        errdefer {
            if (self.orbital_reg) |reg| {
                reg.deinit();
                self.orbital_reg = null;
            }
            if (self.snapshot_table) |*tbl| {
                tbl.deinit();
                self.snapshot_table = null;
            }
            self.radix_tree.deinit();
        }

        // Register tier IN-PLACE on `self.radix_tree`
        const th = try self.radix_tree.registerTier(ns);
        const mac_key = try self.radix_tree.tierMacKey(th);
        const commit_hash_64: u64 = if (cfg.is_lossless) 0 else deriveTierCommitHash64(th);
        self.tier_hash = th;
        self.tier_mac_key = mac_key;
        self.tier_commit_hash = commit_hash_64;

        // Strict structural gate: Orbital memory + C2C ring exist ONLY on :8086 orbital-qsa / narmer-orbital
        if (!cfg.is_lossless and cfg.kv_mode.usesOrbitalRing()) {
            std.debug.assert(cfg.orbital_enabled and cfg.orbital_ring_enabled);
            std.debug.assert(cfg.tier_magic == orbital.ORBITAL_TIER_MAGIC);
            std.debug.assert(commit_hash_64 != 0);

            var idx_cfg = cfg.orbital_index_cfg;
            idx_cfg.tier_magic = orbital.ORBITAL_TIER_MAGIC;
            idx_cfg.tier_commit_hash = commit_hash_64;
            cfg.orbital_index_cfg = idx_cfg;
            self.config.orbital_index_cfg = idx_cfg;

            const reg = try orbital.OrbitalSlotRegistry.initWithMappedRing(
                allocator,
                .{
                    .max_slots = cfg.max_slots,
                    .num_workers = cfg.orbital_workers,
                    .tier_commit_hash = commit_hash_64,
                    .spill_dir = cfg.orbital_spill_dir,
                    .index_cfg = idx_cfg,
                    .retrieve_cfg = cfg.orbital_retrieve_cfg,
                    .resolve_cfg = cfg.orbital_resolve_cfg,
                },
                cfg.external_ring_ptr,
                cfg.external_ring_slots,
            );
            self.orbital_reg = reg;
            self.snapshot_table = OrbitalSnapshotTable.initWithLimit(allocator, cfg.max_orbital_snapshots);
            self.config.max_slots = reg.max_slots;

            if (cfg.start_async_workers and cfg.orbital_workers > 0) {
                try reg.start();
            }
        } else {
            std.debug.assert(!cfg.orbital_enabled and !cfg.orbital_ring_enabled);
        }

        return self;
    }

    pub fn deinit(self: *GlimmerWave5Controller) void {
        // 1. Stop Orbital workers first so no concurrent slot accesses remain
        if (self.orbital_reg) |reg| {
            reg.stop();
        }
        // 2. Release all per-slot snapshot references directly (leak-free even if evicted from table)
        if (self.snapshot_table) |*tbl| {
            for (0..self.config.max_slots) |sid| {
                self.slot_snapshots[sid].store(0, .release);
                if (self.slot_snap_ptrs[sid]) |ptr| {
                    self.slot_snap_ptrs[sid] = null;
                    tbl.releaseRef(ptr);
                }
            }
        }
        // 3. Tear down Orbital registry, snapshot table, and Radix tree
        if (self.orbital_reg) |reg| {
            reg.deinit();
            self.orbital_reg = null;
        }
        if (self.snapshot_table) |*tbl| {
            tbl.deinit();
            self.snapshot_table = null;
        }
        self.radix_tree.deinit();
        self.allocator.destroy(self);
    }

    // -------------------------------------------------------------------------
    // 5a. C-ABI Ring Pointers (STRICTLY null on :8085 Lossless)
    // -------------------------------------------------------------------------

    /// Returns pointer to the 64B-aligned C-ABI `GlimmerOrbitalForcedRing` when backed
    /// by a full 64-slot ring (`owned_ring` or `>= MAX_SLOTS` external mapped ring).
    /// UNCONDITIONALLY returns `null` on `:8085` lossless and non-`orbital_qsa` modes!
    pub fn getOrbitalRingPtr(self: *const GlimmerWave5Controller) ?*const orbital.GlimmerOrbitalForcedRing {
        if (self.config.is_lossless or !self.config.orbital_ring_enabled or !self.config.kv_mode.usesOrbitalRing()) {
            return null;
        }
        if (self.orbital_reg) |reg| {
            if (reg.owned_ring) |r| return r;
            if (reg.ring_slot_cap >= MAX_SLOTS) {
                return @ptrCast(@alignCast(reg.ring_slots));
            }
        }
        return null;
    }

    /// Returns the base C-ABI `[*]const GlimmerOrbitalForcedBlocks` array pointer
    /// (works for BOTH owned rings and any-size external `cudaHostAllocMapped` rings).
    /// UNCONDITIONALLY returns `null` on `:8085` lossless and non-`orbital_qsa` modes!
    pub fn getOrbitalRingSlotsPtr(self: *const GlimmerWave5Controller) ?[*]const orbital.GlimmerOrbitalForcedBlocks {
        if (self.config.is_lossless or !self.config.orbital_ring_enabled or !self.config.kv_mode.usesOrbitalRing()) {
            return null;
        }
        if (self.orbital_reg) |reg| {
            return reg.ringSlotsPtr();
        }
        return null;
    }

    // -------------------------------------------------------------------------
    // 5b. Radix Prefix Lookup, Insert & Cross-Tier Isolation
    // -------------------------------------------------------------------------

    /// Matches `tokens` against this controller's strictly tier-isolated Radix prefix
    /// tree, writing CoW physical block IDs into `out_blocks` (zero heap allocation).
    /// Returns SWA-2048-safe resume point, inherited `orbital_snapshot_id` (always 0
    /// on `:8085`), and updates hit/miss/saved-token telemetry atomically.
    pub fn beginRequestPrefixLookup(
        self: *GlimmerWave5Controller,
        tokens: []const i32,
        out_blocks: []u32,
    ) !Wave5PrefixDecision {
        return self.lookupPrefixForTier(self.tier_hash, tokens, out_blocks);
    }

    /// Explicit tier-checked prefix lookup: rejects any cross-tier `requested_tier_hash`
    /// with `error.CrossTierPrefixRejected`.
    pub fn lookupPrefixForTier(
        self: *GlimmerWave5Controller,
        requested_tier_hash: [32]u8,
        tokens: []const i32,
        out_blocks: []u32,
    ) !Wave5PrefixDecision {
        if (!radix.eqlHash32(requested_tier_hash, self.tier_hash)) {
            return error.CrossTierPrefixRejected;
        }

        if (!self.config.radix_prefix_enabled or tokens.len < radix.BLK_TOKENS) {
            _ = self.radix_prefix_misses.fetchAdd(1, .monotonic);
            return Wave5PrefixDecision{ .tier_hash = self.tier_hash };
        }

        const match = try self.radix_tree.matchLongestPrefixInto(self.tier_hash, tokens, out_blocks);
        if (match.matched_tokens == 0 or match.node_id == radix.INVALID_NODE) {
            _ = self.radix_prefix_misses.fetchAdd(1, .monotonic);
            return Wave5PrefixDecision{ .tier_hash = self.tier_hash };
        }

        // Compute SWA-2048-safe resume token position.
        // STRICT `:8085` LOSSLESS RULE: ALWAYS resume at `match.checkpoint_tokens` (the exact
        // verified SWA-2048 checkpoint — NEVER skip past a missing SWA checkpoint!).
        const resume_pos: u32 = if (self.config.is_lossless)
            match.checkpoint_tokens
        else if (match.exact_swa_checkpoint_hit)
            match.matched_tokens
        else blk: {
            const global_minus_tail = match.matched_tokens -| match.recompute_swa_tail_tokens;
            break :blk @max(match.checkpoint_tokens, global_minus_tail);
        };

        _ = self.radix_prefix_hits.fetchAdd(1, .monotonic);
        _ = self.radix_saved_tokens.fetchAdd(@as(u64, resume_pos), .monotonic);

        return Wave5PrefixDecision{
            .hit = true,
            .matched_tokens = match.matched_tokens,
            .matched_block_count = match.matched_block_count,
            .checkpoint_tokens = match.checkpoint_tokens,
            .recompute_swa_tail_tokens = match.recompute_swa_tail_tokens,
            .resume_token_pos = resume_pos,
            .saved_tokens = resume_pos,
            .matched_blocks = match.matched_blocks,
            .node_id = match.node_id,
            .node_generation = match.node_generation,
            .checkpoint_node_id = match.checkpoint_node_id,
            .orbital_snapshot_id = if (self.config.is_lossless or !self.config.orbital_enabled) 0 else match.orbital_snapshot_id,
            .exact_swa_checkpoint_hit = match.exact_swa_checkpoint_hit,
            .swa_checkpoint_valid = match.swa_checkpoint_valid,
            .dflash2_checkpoint_valid = match.dflash2_checkpoint_valid,
            .needs_nvme_restore = match.needs_nvme_restore,
            .nvme_slab_offset = match.nvme_slab_offset,
            .nvme_restore_blocks = match.nvme_restore_blocks,
            .matched_chain_hash = match.matched_chain_hash,
            .tier_hash = self.tier_hash,
        };
    }

    /// Releases a Radix pin acquired via `beginRequestPrefixLookup`.
    pub fn releasePrefixPin(self: *GlimmerWave5Controller, node_id: radix.NodeId) !void {
        if (node_id == radix.INVALID_NODE) return;
        try self.radix_tree.releasePin(node_id);
    }

    /// Generation-verified pin release defeating stale recycled `NodeId` release.
    pub fn releasePrefixPinVerified(self: *GlimmerWave5Controller, node_id: radix.NodeId, expected_gen: u32) !void {
        if (node_id == radix.INVALID_NODE) return;
        try self.radix_tree.releasePinVerified(node_id, if (expected_gen != 0) expected_gen else null);
    }

    /// Inserts a 32-token-aligned prefix into this controller's isolated Radix tier.
    /// Forces `orbital_snap_id = 0` on `:8085` lossless.
    pub fn insertPrefix(
        self: *GlimmerWave5Controller,
        tokens: []const i32,
        phys_blocks: []const u32,
        opts_in: radix.InsertOptions,
    ) !radix.InsertResult {
        var opts = opts_in;
        if (self.config.is_lossless or !self.config.orbital_enabled) {
            opts.orbital_snap_id = 0;
        }
        return self.radix_tree.insertOrSplitEx(self.tier_hash, tokens, phys_blocks, opts);
    }

    /// Convenience hook: captures an O(1) Orbital snapshot on `slot_id` (strictly 0 on :8085)
    /// and inserts the prefix into Radix attached to that `orbital_snapshot_id`.
    pub fn commitPrefixWithOrbitalSnapshot(
        self: *GlimmerWave5Controller,
        slot_id: usize,
        tokens: []const i32,
        phys_blocks: []const u32,
        has_swa_ckpt: bool,
    ) !CommitPrefixResult {
        const snap_id = try self.captureOrbitalSnapshot(slot_id);
        const ins = try self.insertPrefix(tokens, phys_blocks, .{
            .has_swa_ckpt = has_swa_ckpt,
            .has_dflash2_ckpt = has_swa_ckpt and self.config.cascade_df2_enabled,
            .orbital_snap_id = snap_id,
            .mark_periodic_swa_ckpts = true,
        });
        return .{
            .insert = ins,
            .orbital_snapshot_id = snap_id,
        };
    }

    /// Verifies a `GLMRKV01` NVMe record header against this controller's strict
    /// `TierNamespace` and per-tier keyed Blake3 MAC (rejects any cross-tier :8086 <-> :8085 header!).
    pub fn verifyNvmeHeader(
        self: *const GlimmerWave5Controller,
        header: radix.GlmrKv01RecordHeader,
        expected_chain_hash: ?[16]u8,
    ) radix.RadixError!void {
        try header.verifyForTier(self.tier_ns, self.tier_hash, expected_chain_hash, self.tier_mac_key);
    }

    /// Verifies both a `GLMRKV01` NVMe header AND its raw KV payload bytes.
    pub fn verifyNvmeHeaderAndPayload(
        self: *const GlimmerWave5Controller,
        header: radix.GlmrKv01RecordHeader,
        expected_chain_hash: ?[16]u8,
        payload: []const u8,
    ) radix.RadixError!void {
        try header.verifyForTier(self.tier_ns, self.tier_hash, expected_chain_hash, self.tier_mac_key);
        try header.verifyPayload(payload);
    }

    // -------------------------------------------------------------------------
    // 5c. O(1) Orbital Snapshot Capture & Multi-Agent Radix Branch Forking
    // -------------------------------------------------------------------------

    fn copyActiveRecordsInto(
        dst: *orbital.OrbitalIndex,
        src: *orbital.OrbitalIndex,
        allocator: std.mem.Allocator,
    ) !void {
        for (src.records.items, 0..) |rec, idx_usize| {
            if (rec.superseded_by != orbital.NO_SUPERSEDE) continue;
            var alloced = false;
            const text_opt = try src.readRecordText(@intCast(idx_usize), allocator, &alloced);
            const text = text_opt orelse continue;
            defer if (alloced) allocator.free(text);

            _ = try dst.ingestStatement(
                rec.role,
                rec.turn_id,
                rec.doc_id,
                text,
                rec.start_tok,
                rec.end_tok,
                rec.prev_ctx_blk_lo,
                rec.surprisal_nll,
            );
        }
    }

    /// Unregisters an Orbital snapshot ID from the snapshot table (e.g. when a Radix
    /// leaf is evicted); active slots still referencing it keep it alive until reset/deinit.
    pub fn unregisterOrbitalSnapshot(self: *GlimmerWave5Controller, snapshot_id: u64) bool {
        if (snapshot_id == 0) return false;
        if (self.snapshot_table) |*tbl| {
            return tbl.removeFromTable(snapshot_id);
        }
        return false;
    }

    /// Freezes `slot_id`'s accumulated delta `OrbitalIndex` into an immutable refcounted
    /// `OrbitalSnapshot` in O(1) pointer move (zero copying of statements/postings!).
    /// When lineage depth reaches `MAX_ORBITAL_LINEAGE_DEPTH` (16), compacts active
    /// statements oldest->newest into a single consolidated root snapshot (`depth = 1`)
    /// so turn-0 facts are NEVER truncated! Preserves per-slot spill continuity with 0 fd leaks.
    /// Returns `0` unconditionally on `:8085` lossless or non-`orbital_qsa` modes.
    pub fn captureOrbitalSnapshot(self: *GlimmerWave5Controller, slot_id: usize) !u64 {
        if (self.config.is_lossless or !self.config.orbital_enabled) return 0;
        const reg = self.orbital_reg orelse return 0;
        const snap_tbl = &(self.snapshot_table orelse return 0);
        if (slot_id >= self.config.max_slots) return error.SlotOutOfRange;

        // Ensure any previously enqueued async ingests are materialized before freezing
        reg.flush();

        const slot = &reg.slots[slot_id];
        slot.mu.lock();
        defer slot.mu.unlock();

        const prev_snap_id = self.slot_snapshots[slot_id].load(.acquire);
        const prev_snap_ptr = self.slot_snap_ptrs[slot_id];
        if (slot.index.recordCount() == 0) {
            return prev_snap_id;
        }

        const needs_compaction = (prev_snap_ptr != null and prev_snap_ptr.?.depth >= MAX_ORBITAL_LINEAGE_DEPTH);
        const can_transfer_spill = (slot.index.spill_log != null and slot.index.spill_log.?.records_written == 0);
        const needs_new_gen_spill = (slot.index.spill_log != null and
            slot.index.spill_log.?.records_written > 0 and
            self.config.orbital_spill_dir != null);

        // Prepare fresh empty replacement delta index while maintaining per-slot spill continuity
        var delta_cfg = self.config.orbital_index_cfg;
        delta_cfg.slot_id = @intCast(slot_id);
        delta_cfg.spill_path = null;
        delta_cfg.spill_base_dir = null;

        var rep_owned_path: ?[]u8 = null;
        errdefer if (rep_owned_path) |p| self.allocator.free(p);

        if (needs_new_gen_spill) {
            const next_gen = self.slot_spill_gens[slot_id] + 1;
            const norm_dir = std.mem.trimRight(u8, self.config.orbital_spill_dir.?, "/");
            rep_owned_path = try std.fmt.allocPrint(self.allocator, "{s}/orb_slot_{d}_g{d}.orb1", .{ norm_dir, slot_id, next_gen });
            delta_cfg.spill_path = rep_owned_path;
            delta_cfg.spill_base_dir = norm_dir;
        }

        var replacement_idx = try orbital.OrbitalIndex.init(self.allocator, delta_cfg);
        replacement_idx.spill_path_owned = rep_owned_path;
        rep_owned_path = null; // Owned by replacement_idx now
        errdefer replacement_idx.deinit();

        const max_blk = @max(
            slot.active_max_l1_blk.load(.acquire),
            self.slot_max_l1_blk[slot_id].load(.acquire),
        );

        if (needs_compaction) {
            // Compact full ancestor lineage (oldest -> newest) + current delta into depth=1 snapshot
            var comp_cfg = self.config.orbital_index_cfg;
            comp_cfg.slot_id = @intCast(slot_id);
            comp_cfg.spill_path = null;
            comp_cfg.spill_base_dir = null;
            comp_cfg.write_gate.bypass_gate = true;

            var compacted_idx = try orbital.OrbitalIndex.init(self.allocator, comp_cfg);
            var compacted_moved = false;
            errdefer if (!compacted_moved) compacted_idx.deinit();

            var lin_buf: [MAX_ORBITAL_LINEAGE_DEPTH]*OrbitalSnapshot = undefined;
            const n_lin = OrbitalSnapshotTable.collectLineageFromPtr(prev_snap_ptr, &lin_buf);
            var li: usize = n_lin;
            while (li > 0) {
                li -= 1;
                try copyActiveRecordsInto(&compacted_idx, &lin_buf[li].index, self.allocator);
            }
            try copyActiveRecordsInto(&compacted_idx, &slot.index, self.allocator);

            const created = try snap_tbl.createFromMovedIndexWithParent(null, compacted_idx, max_blk, 1);
            compacted_moved = true;

            // Infallible commit point
            if (can_transfer_spill) {
                replacement_idx.spill_log = slot.index.spill_log;
                replacement_idx.spill_path_owned = slot.index.spill_path_owned;
                replacement_idx.cfg.spill_path = slot.index.cfg.spill_path;
                replacement_idx.cfg.spill_base_dir = slot.index.cfg.spill_base_dir;
                slot.index.spill_log = null;
                slot.index.spill_path_owned = null;
                slot.index.cfg.spill_path = null;
                slot.index.cfg.spill_base_dir = null;
            } else if (needs_new_gen_spill) {
                self.slot_spill_gens[slot_id] += 1;
            }

            slot.index.deinit();
            slot.index = replacement_idx;
            self.slot_snap_ptrs[slot_id] = created.ptr;
            self.slot_snapshots[slot_id].store(created.id, .release);

            if (prev_snap_ptr) |p| {
                snap_tbl.releaseRef(p);
                snap_tbl.evictExcessTableOnly(snap_tbl.max_snapshots, created.ptr);
            }
            return created.id;
        }

        // Standard O(1) pointer-move path: detach unused spill log so snapshot holds 0 idle fds
        var detached_log: ?orbital.Orb1SpillLog = null;
        var detached_owned_path: ?[]u8 = null;
        var detached_cfg_path: ?[]const u8 = null;
        var detached_cfg_bdir: ?[]const u8 = null;
        if (can_transfer_spill) {
            detached_log = slot.index.spill_log;
            detached_owned_path = slot.index.spill_path_owned;
            detached_cfg_path = slot.index.cfg.spill_path;
            detached_cfg_bdir = slot.index.cfg.spill_base_dir;
            slot.index.spill_log = null;
            slot.index.spill_path_owned = null;
            slot.index.cfg.spill_path = null;
            slot.index.cfg.spill_base_dir = null;
        }

        // Move `slot.index` into refcounted snapshot table (extra_refs=1 for slot's new binding)
        const created = snap_tbl.createFromMovedIndexWithParent(prev_snap_ptr, slot.index, max_blk, 1) catch |err| {
            if (can_transfer_spill) {
                slot.index.spill_log = detached_log;
                slot.index.spill_path_owned = detached_owned_path;
                slot.index.cfg.spill_path = detached_cfg_path;
                slot.index.cfg.spill_base_dir = detached_cfg_bdir;
            }
            return err;
        };

        // Infallible commit point
        if (can_transfer_spill) {
            replacement_idx.spill_log = detached_log;
            replacement_idx.spill_path_owned = detached_owned_path;
            replacement_idx.cfg.spill_path = detached_cfg_path;
            replacement_idx.cfg.spill_base_dir = detached_cfg_bdir;
        } else if (needs_new_gen_spill) {
            self.slot_spill_gens[slot_id] += 1;
        }

        slot.index = replacement_idx;
        self.slot_snap_ptrs[slot_id] = created.ptr;
        self.slot_snapshots[slot_id].store(created.id, .release);

        // Drop slot's direct ref on `prev_snap_ptr` (still retained as parent of `created.ptr`)
        if (prev_snap_ptr) |p| {
            snap_tbl.releaseRef(p);
        }

        return created.id;
    }

    /// O(1) multi-agent Radix + Orbital branch fork.
    /// Pins `parent_node_id` in Radix and (on `:8086` `orbital_qsa`) binds `child_slot`
    /// to the inherited `OrbitalSnapshot` via O(1) atomic refcount increment with zero
    /// data duplication and full child-local write isolation.
    pub fn onRadixBranchFork(
        self: *GlimmerWave5Controller,
        parent_slot: usize,
        child_slot: usize,
        parent_node_id: radix.NodeId,
    ) !Wave5ForkResult {
        return self.onRadixBranchForkChecked(parent_slot, child_slot, parent_node_id, null, null, null, null);
    }

    /// Partial-edge & stale-NodeId-safe branch fork directly from a `Wave5PrefixDecision`:
    /// verifies `(node_id, node_generation, matched_chain_hash, matched_tokens)` and NEVER
    /// inherits a leaf Orbital snapshot beyond `decision.matched_tokens` (eliminates
    /// cross-conversation Orbital leakage on partial-edge prefix matches!).
    pub fn onRadixBranchForkFromMatch(
        self: *GlimmerWave5Controller,
        parent_slot: usize,
        child_slot: usize,
        decision: Wave5PrefixDecision,
    ) !Wave5ForkResult {
        if (!decision.hit or decision.node_id == radix.INVALID_NODE or decision.matched_tokens == 0) {
            return error.InvalidNodeId;
        }
        return self.onRadixBranchForkChecked(
            parent_slot,
            child_slot,
            decision.node_id,
            decision.node_generation,
            decision.matched_chain_hash,
            decision.matched_tokens,
            decision.orbital_snapshot_id,
        );
    }

    /// Verified O(1) multi-agent Radix + Orbital branch fork with full async queue flush,
    /// generation/chain-hash validation, and partial-edge Orbital snapshot confinement.
    pub fn onRadixBranchForkChecked(
        self: *GlimmerWave5Controller,
        parent_slot: usize,
        child_slot: usize,
        parent_node_id: radix.NodeId,
        expected_gen: ?u32,
        expected_chain_hash: ?[16]u8,
        matched_tokens: ?u32,
        matched_orbital_snap_id: ?u64,
    ) !Wave5ForkResult {
        if (parent_slot >= self.config.max_slots or child_slot >= self.config.max_slots) {
            return error.SlotOutOfRange;
        }
        if (parent_slot == child_slot) {
            return error.InvalidSlotFork;
        }

        // Flush async Orbital worker queues BEFORE mutating child or freezing parent
        // so stale queued jobs for `child_slot` or `parent_slot` NEVER leak across forks!
        if (self.orbital_reg) |reg| {
            reg.flush();
        }

        const fork = try self.radix_tree.forkBranchVerified(
            parent_node_id,
            expected_gen,
            expected_chain_hash,
            matched_tokens,
        );
        errdefer _ = self.radix_tree.releaseFork(fork) catch {};

        if (!radix.eqlHash32(fork.tier_hash, self.tier_hash)) {
            return error.CrossTierPrefixRejected;
        }

        _ = self.radix_branch_forks.fetchAdd(1, .monotonic);

        // Strict no-op for Orbital on :8085 lossless or non-orbital_qsa modes
        if (self.config.is_lossless or !self.config.orbital_enabled) {
            return Wave5ForkResult{
                .branch_fork = fork,
                .parent_slot = parent_slot,
                .child_slot = child_slot,
                .orbital_snapshot_id = 0,
                .orbital_inherited = false,
            };
        }

        const reg = self.orbital_reg orelse return Wave5ForkResult{
            .branch_fork = fork,
            .parent_slot = parent_slot,
            .child_slot = child_slot,
            .orbital_snapshot_id = 0,
            .orbital_inherited = false,
        };
        const snap_tbl = &(self.snapshot_table orelse return Wave5ForkResult{
            .branch_fork = fork,
            .parent_slot = parent_slot,
            .child_slot = child_slot,
            .orbital_snapshot_id = 0,
            .orbital_inherited = false,
        });

        var snap_id = fork.orbital_snapshot_id;
        if (matched_orbital_snap_id) |m_sid| {
            if (m_sid == 0) {
                snap_id = 0;
            }
        }
        // Only auto-freeze live `parent_slot` on an explicit full-branch fork (NEVER on a
        // prefix-match fork where `matched_tokens`/`matched_orbital_snap_id` bounds the prefix!).
        const is_match_bounded = (matched_tokens != null or matched_orbital_snap_id != null);
        if (snap_id == 0 and !is_match_bounded) {
            snap_id = try self.captureOrbitalSnapshot(parent_slot);
        }

        var retained_ptr: ?*OrbitalSnapshot = null;
        var inherited_max_blk: u32 = fork.inherited_blocks;
        if (snap_id != 0) {
            const ptr = snap_tbl.retainPtr(snap_id) orelse return error.SnapshotNotFound;
            retained_ptr = ptr;
            inherited_max_blk = @max(ptr.max_l1_blk, fork.inherited_blocks);
        }

        // Always reset child slot cleanly and swap snapshot pointer atomically under child.mu
        const child = &reg.slots[child_slot];
        child.mu.lock();
        child.index.reset();
        child.scratch.resetIfOversized();
        child.active_max_l1_blk.store(inherited_max_blk, .release);
        self.slot_turns[child_slot].store(0, .release);
        _ = reg.clearSlotRing(child_slot);
        const old_child_ptr = self.slot_snap_ptrs[child_slot];
        self.slot_snap_ptrs[child_slot] = retained_ptr;
        self.slot_snapshots[child_slot].store(snap_id, .release);
        self.slot_max_l1_blk[child_slot].store(inherited_max_blk, .release);
        child.mu.unlock();

        if (old_child_ptr) |old_p| {
            snap_tbl.releaseRef(old_p);
        }

        return Wave5ForkResult{
            .branch_fork = fork,
            .parent_slot = parent_slot,
            .child_slot = child_slot,
            .orbital_snapshot_id = snap_id,
            .orbital_inherited = (snap_id != 0),
        };
    }

    /// Releases the Radix pin associated with a `Wave5ForkResult`.
    pub fn releaseFork(self: *GlimmerWave5Controller, fork_res: Wave5ForkResult) !void {
        try self.radix_tree.releaseFork(fork_res.branch_fork);
    }

    // -------------------------------------------------------------------------
    // 5d. Orbital Turn Ingestion & Decode Forced-Block Publication
    // -------------------------------------------------------------------------

    /// Commits a turn into Grace Orbital memory asynchronously on `:8086` `orbital_qsa`.
    /// Strict no-op returning `false` on `:8085` lossless and non-`orbital_qsa` modes!
    pub fn commitTurnAndIngestOrbital(
        self: *GlimmerWave5Controller,
        slot_id: usize,
        role: orbital.RecordRole,
        turn_text: []const u8,
        start_tok: u32,
        end_tok: u32,
        surprisal_nll: f32,
    ) !bool {
        if (self.config.is_lossless or !self.config.orbital_enabled) return false;
        const reg = self.orbital_reg orelse return false;
        if (slot_id >= self.config.max_slots) return error.SlotOutOfRange;

        const turn_id = self.slot_turns[slot_id].fetchAdd(1, .monotonic);
        // Distinct monotonically increasing doc_id per turn (1..65535) so MMR never
        // falsely collapses unrelated turns as duplicates of `doc_id == 0`.
        const turn_doc_id: u16 = @intCast((turn_id % 65535) + 1);
        const end_blk = orbital.tokToL1Blk(if (end_tok > 0) end_tok - 1 else 0) + 1;

        if (reg.workers.items.len > 0) {
            const ok = try reg.enqueueIngestTurn(slot_id, role, turn_id, turn_doc_id, turn_text, start_tok, end_tok, surprisal_nll);
            if (ok) {
                _ = self.slot_max_l1_blk[slot_id].fetchMax(end_blk, .release);
            }
            return ok;
        }

        _ = try reg.ingestTurnSync(slot_id, role, turn_id, turn_doc_id, turn_text, start_tok, end_tok, surprisal_nll);
        _ = self.slot_max_l1_blk[slot_id].fetchMax(end_blk, .release);
        return true;
    }

    /// Synchronous turn ingestion helper with exact optional `token_byte_offsets`
    /// (prevents byte-density linear-interpolation drift at 64K-4M context).
    /// Strict no-op returning `0` on `:8085` lossless.
    pub fn commitTurnAndIngestOrbitalWithOffsetsSync(
        self: *GlimmerWave5Controller,
        slot_id: usize,
        role: orbital.RecordRole,
        turn_text: []const u8,
        start_tok: u32,
        end_tok: u32,
        token_byte_offsets: ?[]const u32,
        surprisal_nll: f32,
    ) !usize {
        if (self.config.is_lossless or !self.config.orbital_enabled) return 0;
        const reg = self.orbital_reg orelse return 0;
        if (slot_id >= self.config.max_slots) return error.SlotOutOfRange;

        const turn_id = self.slot_turns[slot_id].fetchAdd(1, .monotonic);
        const turn_doc_id: u16 = @intCast((turn_id % 65535) + 1);
        const end_blk = orbital.tokToL1Blk(if (end_tok > 0) end_tok - 1 else 0) + 1;
        const admitted = try reg.ingestTurnWithOffsetsSync(
            slot_id,
            role,
            turn_id,
            turn_doc_id,
            turn_text,
            start_tok,
            end_tok,
            token_byte_offsets,
            surprisal_nll,
        );
        _ = self.slot_max_l1_blk[slot_id].fetchMax(end_blk, .release);
        return admitted;
    }

    /// Synchronous turn ingestion helper (useful for deterministic prefill commits & tests).
    /// Strict no-op returning `0` on `:8085` lossless.
    pub fn commitTurnAndIngestOrbitalSync(
        self: *GlimmerWave5Controller,
        slot_id: usize,
        role: orbital.RecordRole,
        turn_text: []const u8,
        start_tok: u32,
        end_tok: u32,
        surprisal_nll: f32,
    ) !usize {
        return self.commitTurnAndIngestOrbitalWithOffsetsSync(
            slot_id,
            role,
            turn_text,
            start_tok,
            end_tok,
            null,
            surprisal_nll,
        );
    }

    /// Direct pre-segmented statement ingest on `slot_id` (fast bulk-trunk ingestion).
    /// Strict no-op returning `null` on `:8085` lossless.
    pub fn ingestStatementSync(
        self: *GlimmerWave5Controller,
        slot_id: usize,
        role: orbital.RecordRole,
        turn_id: u32,
        doc_id: u16,
        text: []const u8,
        start_tok: u32,
        end_tok: u32,
        prev_ctx_blk_lo: u32,
        surprisal_nll: f32,
    ) !?u32 {
        if (self.config.is_lossless or !self.config.orbital_enabled) return null;
        const reg = self.orbital_reg orelse return null;
        if (slot_id >= self.config.max_slots) return error.SlotOutOfRange;

        const slot = &reg.slots[slot_id];
        slot.mu.lock();
        defer slot.mu.unlock();

        const rid = try slot.index.ingestStatement(
            role,
            turn_id,
            doc_id,
            text,
            start_tok,
            end_tok,
            prev_ctx_blk_lo,
            surprisal_nll,
        );
        const end_blk = orbital.tokToL1Blk(if (end_tok > 0) end_tok - 1 else 0) + 1;
        _ = slot.active_max_l1_blk.fetchMax(end_blk, .release);
        _ = self.slot_max_l1_blk[slot_id].fetchMax(end_blk, .release);
        return rid;
    }

    /// Blocks until all enqueued async Grace Orbital jobs complete (no-op on :8085).
    pub fn flushOrbitalAsync(self: *GlimmerWave5Controller) void {
        if (self.orbital_reg) |reg| {
            reg.flush();
        }
    }

    /// Executes `< 0.2 ms` Grace retrieval across `slot_id`'s local delta index + inherited
    /// `OrbitalSnapshotTable` lineage and publishes exact sorted, deduplicated QSA L1 block
    /// IDs into the 64B-aligned `GlimmerOrbitalForcedRing` (`tier_magic = 0x4F524253`,
    /// ARM64 `dmb ishst` + `.release` even `seq_gen`) for `strata_glimmer_qsa_4m.cuh`.
    /// Strict no-op returning zeroed result on `:8085` lossless and non-`orbital_qsa` modes!
    pub fn prepareDecodeOrbitalForcedBlocks(
        self: *GlimmerWave5Controller,
        slot_id: usize,
        query_text: []const u8,
        max_l1_blk: u32,
    ) !OrbitalPrepareResult {
        return self.prepareDecodeOrbitalForcedBlocksWithVec(slot_id, query_text, null, max_l1_blk);
    }

    /// Hybrid lexical + optional dense query vector retrieval + C2C ring publication.
    pub fn prepareDecodeOrbitalForcedBlocksWithVec(
        self: *GlimmerWave5Controller,
        slot_id: usize,
        query_text: []const u8,
        query_vec: ?[]const f32,
        max_l1_blk: u32,
    ) !OrbitalPrepareResult {
        if (self.config.is_lossless or !self.config.orbital_enabled or !self.config.orbital_ring_enabled) {
            return OrbitalPrepareResult{};
        }
        const reg = self.orbital_reg orelse return OrbitalPrepareResult{};
        if (slot_id >= self.config.max_slots) return error.SlotOutOfRange;

        const t0 = try std.time.Instant.now();

        const slot = &reg.slots[slot_id];
        slot.mu.lock();
        defer slot.mu.unlock();

        // Zero-lock, zero-HashMap lineage walk under `slot.mu`: guarantees an atomically
        // consistent view of `slot.index` + `slot_snap_ptrs[slot_id]` (zero TOCTOU race!).
        var lineage_buf: [MAX_ORBITAL_LINEAGE_DEPTH]*OrbitalSnapshot = undefined;
        const n_lineage = OrbitalSnapshotTable.collectLineageFromPtr(self.slot_snap_ptrs[slot_id], &lineage_buf);

        const budget = @min(self.config.orbital_resolve_cfg.block_budget, orbital.MAX_FORCED_BLOCKS);
        var merged_blocks: [orbital.MAX_FORCED_BLOCKS]u32 = [_]u32{0} ** orbital.MAX_FORCED_BLOCKS;
        var merged_len: usize = 0;
        var total_hits: usize = 0;

        // Track newer indexes so child fact updates suppress obsolete parent snapshot facts
        var newer_indices: [MAX_ORBITAL_LINEAGE_DEPTH + 1]*const orbital.OrbitalIndex = undefined;
        var n_newer: usize = 0;

        // 1. Query slot-local delta index first (newest post-fork turns)
        const has_delta = slot.index.recordCount() > 0;
        if (has_delta) {
            var hits: [32]orbital.RetrievalHit = undefined;
            const n_hits = try slot.index.retrieveWithScratch(
                query_text,
                query_vec,
                self.config.orbital_retrieve_cfg,
                &slot.scratch,
                &hits,
            );
            total_hits += n_hits;
            if (n_hits > 0) {
                const resolved = slot.index.resolveForcedQsaBlocks(
                    hits[0..n_hits],
                    max_l1_blk,
                    self.config.orbital_resolve_cfg,
                );
                appendUniqueBlocks(&merged_blocks, &merged_len, budget, resolved.slice());
            }
            newer_indices[n_newer] = &slot.index;
            n_newer += 1;
        }

        // 2. Fast single-snapshot path OR multi-level lineage merge (newest -> oldest)
        for (lineage_buf[0..n_lineage]) |snap| {
            if (merged_len >= budget) break;
            if (snap.index.recordCount() == 0) continue;

            var hits: [32]orbital.RetrievalHit = undefined;
            const n_raw = try snap.index.retrieveWithScratch(
                query_text,
                query_vec,
                self.config.orbital_retrieve_cfg,
                &slot.scratch,
                &hits,
            );

            // Filter out parent facts superseded by a newer child delta / snapshot
            var filtered_hits: [32]orbital.RetrievalHit = undefined;
            var n_filtered: usize = 0;
            if (n_newer == 0) {
                @memcpy(filtered_hits[0..n_raw], hits[0..n_raw]);
                n_filtered = n_raw;
            } else {
                for (hits[0..n_raw]) |h| {
                    var superseded_by_child = false;
                    if (snap.index.getRecord(h.record_id)) |rec| {
                        const fkeys = snap.index.recordFactKeysSlice(rec);
                        if (fkeys.len > 0) {
                            outer_fk: for (fkeys) |fk| {
                                for (newer_indices[0..n_newer]) |newer| {
                                    if (newer.fact_latest.contains(fk)) {
                                        superseded_by_child = true;
                                        break :outer_fk;
                                    }
                                }
                            }
                        }
                    }
                    if (!superseded_by_child) {
                        filtered_hits[n_filtered] = h;
                        n_filtered += 1;
                    }
                }
            }

            total_hits += n_filtered;
            if (n_filtered > 0) {
                const resolved = snap.index.resolveForcedQsaBlocks(
                    filtered_hits[0..n_filtered],
                    max_l1_blk,
                    self.config.orbital_resolve_cfg,
                );
                if (merged_len == 0) {
                    const take = @min(resolved.len, budget);
                    @memcpy(merged_blocks[0..take], resolved.blocks[0..take]);
                    merged_len = take;
                } else {
                    appendUniqueBlocks(&merged_blocks, &merged_len, budget, resolved.slice());
                }
            }

            if (n_newer < newer_indices.len) {
                newer_indices[n_newer] = &snap.index;
                n_newer += 1;
            }
        }

        // 3. Publish via C2C dual-counter seqlock (`dmb oshst` + `.release` seq_commit/seq_gen
        //    + `ORBITAL_TIER_MAGIC` + canonical `tier_commit_hash` + order-sensitive XOR).
        // `publishSlotExWithCount` defensively sorts, dedups, zeroes tail, clamps [0, max_l1_blk),
        // and returns exact published `seq_gen` and `count` without racy ring re-read.
        const pub_out = reg.publishSlotExWithCount(slot_id, merged_blocks[0..merged_len], max_l1_blk, -1);
        const did_publish = (pub_out.seq_gen != 0);
        if (did_publish) {
            _ = reg.publishes.fetchAdd(1, .monotonic);
        }

        const elapsed_ns = (try std.time.Instant.now()).since(t0);
        const recall_ms = @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000.0;
        self.recall_tracker.record(recall_ms);

        return OrbitalPrepareResult{
            .published = did_publish,
            .seq_gen = pub_out.seq_gen,
            .n_blocks = pub_out.count,
            .max_l1_blk = max_l1_blk,
            .hits_count = total_hits,
            .recall_ms = recall_ms,
            .tier_magic = orbital.ORBITAL_TIER_MAGIC,
            .tier_commit_hash = self.tier_commit_hash,
        };
    }

    fn appendUniqueBlocks(
        dst: *[orbital.MAX_FORCED_BLOCKS]u32,
        dst_len: *usize,
        budget: usize,
        src: []const u32,
    ) void {
        for (src) |b| {
            if (dst_len.* >= budget) return;
            var dup = false;
            for (dst[0..dst_len.*]) |existing| {
                if (existing == b) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                dst[dst_len.*] = b;
                dst_len.* += 1;
            }
        }
    }

    /// Cleanly resets a single slot (flushes async Orbital queue FIRST so stale queued
    /// turns NEVER leak into the next tenant, then clears delta index, oversized scratch,
    /// C2C ring slot, turn/block counters, and releases any inherited Orbital snapshot ref).
    pub fn resetSlot(self: *GlimmerWave5Controller, slot_id: usize) void {
        if (slot_id >= self.config.max_slots) return;

        if (self.orbital_reg) |reg| {
            // Drain all pending async jobs BEFORE clearing `slot_id` (zero cross-tenant leak!)
            reg.flush();

            const slot = &reg.slots[slot_id];
            slot.mu.lock();
            slot.index.reset();
            slot.scratch.resetIfOversized();
            slot.active_max_l1_blk.store(0, .release);
            self.slot_turns[slot_id].store(0, .release);
            self.slot_max_l1_blk[slot_id].store(0, .release);
            _ = reg.clearSlotRing(slot_id);
            const old_ptr = self.slot_snap_ptrs[slot_id];
            self.slot_snap_ptrs[slot_id] = null;
            self.slot_snapshots[slot_id].store(0, .release);
            slot.mu.unlock();

            if (old_ptr) |p| {
                if (self.snapshot_table) |*tbl| {
                    tbl.releaseRef(p);
                    tbl.evictExcessTableOnly(tbl.max_snapshots, null);
                }
            }
        } else {
            self.slot_turns[slot_id].store(0, .release);
            self.slot_max_l1_blk[slot_id].store(0, .release);
        }
    }

    // -------------------------------------------------------------------------
    // 5e. Speculative Cascade Telemetry, Memory & Safety Counters
    // -------------------------------------------------------------------------

    /// Records a speculative decode cascade step (`M16_TREE16`, `M32_CASCADE_DF2`,
    /// or `M32_SAM_EXTEND`) and its accepted token count.
    pub fn recordCascadeStep(self: *GlimmerWave5Controller, mode: u8, accepted_tokens: u32) void {
        const acc: u64 = @intCast(accepted_tokens);
        switch (mode) {
            M16_TREE16 => {
                _ = self.cascade_m16_steps.fetchAdd(1, .monotonic);
                _ = self.cascade_m16_accepted_tokens.fetchAdd(acc, .monotonic);
            },
            M32_CASCADE_DF2 => {
                _ = self.cascade_m32_df2_steps.fetchAdd(1, .monotonic);
                _ = self.cascade_m32_df2_accepted_tokens.fetchAdd(acc, .monotonic);
            },
            M32_SAM_EXTEND => {
                _ = self.cascade_m32_sam_steps.fetchAdd(1, .monotonic);
                _ = self.cascade_m32_sam_accepted_tokens.fetchAdd(acc, .monotonic);
            },
            else => {},
        }
    }

    /// Updates exact VMM and NVMe spill byte telemetry from the GPU VMM pager.
    pub fn updateMemoryTelemetry(self: *GlimmerWave5Controller, vmm_used_bytes: u64, nvme_spilled_bytes: u64) void {
        self.vmm_used_bytes_override.store(vmm_used_bytes, .release);
        self.vmm_override_set.store(true, .release);
        self.nvme_spilled_bytes_override.store(nvme_spilled_bytes, .release);
        self.nvme_override_set.store(true, .release);
    }

    /// Updates exact GPU VRAM and host process RSS byte telemetry for `/metrics`.
    pub fn updateHostAndVramTelemetry(self: *GlimmerWave5Controller, vram_bytes: u64, rss_bytes: u64) void {
        self.vram_used_bytes.store(vram_bytes, .release);
        self.rss_used_bytes.store(rss_bytes, .release);
    }

    /// Records a NeuTR safety excess observation monotonically (fail-closed against NaN/Inf).
    /// Clamps `+Inf` / sum overflow to `std.math.floatMax(f64)` so total NEVER resets downward!
    pub fn recordUnsafeExcess(self: *GlimmerWave5Controller, excess: f64) void {
        const clean = sanitizeUnsafeExcessInput(excess);
        if (clean == 0.0) return;
        while (true) {
            const cur_bits = self.unsafe_excess_bits.load(.acquire);
            const cur_val = sanitizeUnsafeExcessTotal(@bitCast(cur_bits));
            const raw_sum = cur_val + clean;
            const next_val: f64 = if (std.math.isFinite(raw_sum) and raw_sum >= cur_val)
                raw_sum
            else
                std.math.floatMax(f64);
            const next_bits: u64 = @bitCast(next_val);
            if (self.unsafe_excess_bits.cmpxchgWeak(cur_bits, next_bits, .acq_rel, .acquire) == null) {
                return;
            }
        }
    }

    /// Captures a consistent telemetry snapshot across Radix, Orbital, Cascade, and Safety.
    pub fn snapshotMetrics(self: *GlimmerWave5Controller) Wave5MetricsSnapshot {
        const rstats = self.radix_tree.stats();
        const recall = self.recall_tracker.snapshot();

        const vmm_bytes: u64 = if (self.vmm_override_set.load(.acquire))
            self.vmm_used_bytes_override.load(.acquire)
        else
            rstats.resident_vmm_blocks *| self.config.vmm_bytes_per_block;

        const nvme_bytes: u64 = if (self.nvme_override_set.load(.acquire))
            self.nvme_spilled_bytes_override.load(.acquire)
        else
            rstats.nvme_used_bytes;

        const vram_bytes: u64 = self.vram_used_bytes.load(.acquire);
        const rss_bytes: u64 = self.rss_used_bytes.load(.acquire);

        const mib_div: f64 = 1024.0 * 1024.0;
        const vmm_mib = sanitizeFiniteNonNeg(@as(f64, @floatFromInt(vmm_bytes)) / mib_div);
        const nvme_mib = sanitizeFiniteNonNeg(@as(f64, @floatFromInt(nvme_bytes)) / mib_div);
        const vram_mib = sanitizeFiniteNonNeg(@as(f64, @floatFromInt(vram_bytes)) / mib_div);
        const rss_mib = sanitizeFiniteNonNeg(@as(f64, @floatFromInt(rss_bytes)) / mib_div);

        const hits = self.radix_prefix_hits.load(.monotonic);
        const misses = self.radix_prefix_misses.load(.monotonic);
        const total_lookups = hits +| misses;
        const hit_ratio = if (total_lookups > 0)
            sanitizeFiniteNonNeg(@as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(total_lookups)))
        else
            0.0;

        const unsafe_val: f64 = sanitizeUnsafeExcessTotal(@bitCast(self.unsafe_excess_bits.load(.acquire)));

        return Wave5MetricsSnapshot{
            .vmm_used_mib = vmm_mib,
            .nvme_spilled_mib = nvme_mib,
            .vram_mib = vram_mib,
            .rss_mib = rss_mib,
            .orbital_enabled = self.config.orbital_enabled,
            .orbital_recall_p50_ms = if (self.config.orbital_enabled) recall.p50_ms else 0.0,
            .orbital_recall_last_ms = if (self.config.orbital_enabled) recall.last_ms else 0.0,
            .orbital_recall_mean_ms = if (self.config.orbital_enabled) recall.mean_ms else 0.0,
            .orbital_recall_count = if (self.config.orbital_enabled) recall.count else 0,
            .qsa_enabled = self.config.qsa_enabled,
            .narmer_nope_enabled = self.config.narmer_nope_enabled,
            .radix_prefix_enabled = self.config.radix_prefix_enabled,
            .cascade_df2_enabled = self.config.cascade_df2_enabled,
            .kv_mode = self.config.kv_mode,
            .is_lossless = self.config.is_lossless,
            .max_context = self.config.max_context,
            .radix_prefix_hits = hits,
            .radix_prefix_misses = misses,
            .radix_hit_ratio = hit_ratio,
            .radix_saved_tokens = self.radix_saved_tokens.load(.monotonic),
            .radix_branch_forks = self.radix_branch_forks.load(.monotonic),
            .cascade_m16_steps = self.cascade_m16_steps.load(.monotonic),
            .cascade_m32_df2_steps = self.cascade_m32_df2_steps.load(.monotonic),
            .cascade_m32_sam_steps = self.cascade_m32_sam_steps.load(.monotonic),
            .cascade_m16_accepted_tokens = self.cascade_m16_accepted_tokens.load(.monotonic),
            .cascade_m32_df2_accepted_tokens = self.cascade_m32_df2_accepted_tokens.load(.monotonic),
            .cascade_m32_sam_accepted_tokens = self.cascade_m32_sam_accepted_tokens.load(.monotonic),
            .unsafe_excess_total = unsafe_val,
        };
    }

    // -------------------------------------------------------------------------
    // 5f. Exact `/metrics` Telemetry Emitters (JSON & Prometheus Exposition)
    // -------------------------------------------------------------------------

    /// Emits `/metrics` JSON with exact field names consumed by
    /// `glimmer/bench_glimmer_4m_orbital.py`. Guaranteed finite, bounded print width
    /// (zero `error.NoSpaceLeft` on fixed HTTP buffers, zero NaN/Inf/secrets).
    pub fn formatMetricsJson(self: *GlimmerWave5Controller, writer: anytype) !void {
        const m = self.snapshotMetrics();
        const tier_str = if (m.is_lossless) "lossless" else "superluminal";

        try writer.print(
            "{{" ++
                "\"status\":\"ok\"," ++
                "\"hyperdrive_tier\":\"{s}\"," ++
                "\"kv_mode\":\"{s}\"," ++
                "\"is_lossless\":{}," ++
                "\"qsa_enabled\":{}," ++
                "\"orbital_enabled\":{}," ++
                "\"narmer_nope_enabled\":{}," ++
                "\"radix_prefix_enabled\":{}," ++
                "\"cascade_df2_enabled\":{}," ++
                "\"max_context\":{d}," ++
                "\"vmm_used_mib\":{d:.3}," ++
                "\"nvme_spilled_mib\":{d:.3}," ++
                "\"vram_mib\":{d:.3}," ++
                "\"rss_mib\":{d:.3},",
            .{
                tier_str,
                m.kv_mode.toCliString(),
                m.is_lossless,
                m.qsa_enabled,
                m.orbital_enabled,
                m.narmer_nope_enabled,
                m.radix_prefix_enabled,
                m.cascade_df2_enabled,
                m.max_context,
                clampMetricForPrint(m.vmm_used_mib),
                clampMetricForPrint(m.nvme_spilled_mib),
                clampMetricForPrint(m.vram_mib),
                clampMetricForPrint(m.rss_mib),
            },
        );

        if (m.orbital_enabled) {
            const p50_c = clampMetricForPrint(m.orbital_recall_p50_ms);
            const last_c = clampMetricForPrint(m.orbital_recall_last_ms);
            const mean_c = clampMetricForPrint(m.orbital_recall_mean_ms);
            try writer.print(
                "\"orbital_recall_ms\":{d:.3}," ++
                    "\"orbital_recall_p50_ms\":{d:.3}," ++
                    "\"orbital_recall_last_ms\":{d:.3}," ++
                    "\"orbital_recall_mean_ms\":{d:.3},",
                .{ p50_c, p50_c, last_c, mean_c },
            );
        } else {
            try writer.writeAll(
                "\"orbital_recall_ms\":null," ++
                    "\"orbital_recall_p50_ms\":null," ++
                    "\"orbital_recall_last_ms\":null," ++
                    "\"orbital_recall_mean_ms\":null,",
            );
        }

        try writer.print(
            "\"orbital_recall_count\":{d}," ++
                "\"radix_prefix_hits\":{d}," ++
                "\"radix_prefix_misses\":{d}," ++
                "\"radix_hit_ratio\":{d:.6}," ++
                "\"radix_saved_tokens\":{d}," ++
                "\"radix_branch_forks\":{d}," ++
                "\"cascade_m16_steps\":{d}," ++
                "\"cascade_m32_df2_steps\":{d}," ++
                "\"cascade_m32_sam_steps\":{d}," ++
                "\"cascade_m16_accepted_tokens\":{d}," ++
                "\"cascade_m32_df2_accepted_tokens\":{d}," ++
                "\"cascade_m32_sam_accepted_tokens\":{d}," ++
                "\"unsafe_excess_total\":{d:.6}" ++
                "}}",
            .{
                m.orbital_recall_count,
                m.radix_prefix_hits,
                m.radix_prefix_misses,
                clampMetricForPrint(m.radix_hit_ratio),
                m.radix_saved_tokens,
                m.radix_branch_forks,
                m.cascade_m16_steps,
                m.cascade_m32_df2_steps,
                m.cascade_m32_sam_steps,
                m.cascade_m16_accepted_tokens,
                m.cascade_m32_df2_accepted_tokens,
                m.cascade_m32_sam_accepted_tokens,
                clampUnsafeForPrint(m.unsafe_excess_total),
            },
        );
    }

    pub fn formatMetricsJsonAlloc(self: *GlimmerWave5Controller, allocator: std.mem.Allocator) ![]u8 {
        var buf = std.ArrayList(u8).init(allocator);
        errdefer buf.deinit();
        try self.formatMetricsJson(buf.writer());
        return buf.toOwnedSlice();
    }

    /// Emits Prometheus text exposition (`text/plain; version=0.0.4`) matching every
    /// `strata_*` gauge/counter parsed by `glimmer/bench_glimmer_4m_orbital.py` plus
    /// full JSON parity metrics, with clamped finite print widths.
    pub fn formatMetricsPrometheus(self: *GlimmerWave5Controller, writer: anytype) !void {
        const m = self.snapshotMetrics();
        const qsa_i: u8 = if (m.qsa_enabled) 1 else 0;
        const orb_i: u8 = if (m.orbital_enabled) 1 else 0;
        const narmer_i: u8 = if (m.narmer_nope_enabled) 1 else 0;
        const radix_i: u8 = if (m.radix_prefix_enabled) 1 else 0;
        const df2_i: u8 = if (m.cascade_df2_enabled) 1 else 0;
        const lossless_i: u8 = if (m.is_lossless) 1 else 0;

        try writer.print(
            "# HELP strata_vmm_used_mib Current VMM KV memory used in MiB\n" ++
                "# TYPE strata_vmm_used_mib gauge\n" ++
                "strata_vmm_used_mib {d:.3}\n" ++
                "# HELP strata_nvme_spilled_mib Current NVMe spilled KV cache in MiB\n" ++
                "# TYPE strata_nvme_spilled_mib gauge\n" ++
                "strata_nvme_spilled_mib {d:.3}\n" ++
                "# HELP strata_vram_mib Current GPU VRAM allocation in MiB\n" ++
                "# TYPE strata_vram_mib gauge\n" ++
                "strata_vram_mib {d:.3}\n" ++
                "# HELP strata_rss_mib Current host process RSS memory in MiB\n" ++
                "# TYPE strata_rss_mib gauge\n" ++
                "strata_rss_mib {d:.3}\n",
            .{
                clampMetricForPrint(m.vmm_used_mib),
                clampMetricForPrint(m.nvme_spilled_mib),
                clampMetricForPrint(m.vram_mib),
                clampMetricForPrint(m.rss_mib),
            },
        );

        if (m.orbital_enabled) {
            const p50_c = clampMetricForPrint(m.orbital_recall_p50_ms);
            const last_c = clampMetricForPrint(m.orbital_recall_last_ms);
            const mean_c = clampMetricForPrint(m.orbital_recall_mean_ms);
            try writer.print(
                "# HELP strata_orbital_recall_ms Orbital Grace retrieval p50 latency in ms\n" ++
                    "# TYPE strata_orbital_recall_ms gauge\n" ++
                    "strata_orbital_recall_ms {d:.3}\n" ++
                    "# HELP strata_orbital_recall_p50_ms Orbital Grace retrieval p50 latency in ms\n" ++
                    "# TYPE strata_orbital_recall_p50_ms gauge\n" ++
                    "strata_orbital_recall_p50_ms {d:.3}\n" ++
                    "# HELP strata_orbital_recall_last_ms Orbital Grace retrieval last latency in ms\n" ++
                    "# TYPE strata_orbital_recall_last_ms gauge\n" ++
                    "strata_orbital_recall_last_ms {d:.3}\n" ++
                    "# HELP strata_orbital_recall_mean_ms Orbital Grace retrieval mean latency in ms\n" ++
                    "# TYPE strata_orbital_recall_mean_ms gauge\n" ++
                    "strata_orbital_recall_mean_ms {d:.3}\n",
                .{ p50_c, p50_c, last_c, mean_c },
            );
        }

        try writer.print(
            "# HELP strata_orbital_enabled Whether Orbital-QSA Grace retrieval is enabled\n" ++
                "# TYPE strata_orbital_enabled gauge\n" ++
                "strata_orbital_enabled {d}\n" ++
                "# HELP strata_orbital_recall_count Total Orbital Grace retrieval calls\n" ++
                "# TYPE strata_orbital_recall_count counter\n" ++
                "strata_orbital_recall_count {d}\n" ++
                "# HELP strata_qsa_enabled Whether QSA sparse attention is enabled\n" ++
                "# TYPE strata_qsa_enabled gauge\n" ++
                "strata_qsa_enabled {d}\n" ++
                "# HELP strata_narmer_nope_enabled Whether Narmer NoPE mode is enabled\n" ++
                "# TYPE strata_narmer_nope_enabled gauge\n" ++
                "strata_narmer_nope_enabled {d}\n" ++
                "# HELP strata_radix_prefix_enabled Whether Radix CoW prefix sharing is enabled\n" ++
                "# TYPE strata_radix_prefix_enabled gauge\n" ++
                "strata_radix_prefix_enabled {d}\n" ++
                "# HELP strata_cascade_df2_enabled Whether Cascade DFlash-2 is enabled\n" ++
                "# TYPE strata_cascade_df2_enabled gauge\n" ++
                "strata_cascade_df2_enabled {d}\n" ++
                "# HELP strata_is_lossless Whether strict 0.0 KL lossless tier is active\n" ++
                "# TYPE strata_is_lossless gauge\n" ++
                "strata_is_lossless {d}\n" ++
                "# HELP strata_kv_mode_state Active Wave 5 KV mode label\n" ++
                "# TYPE strata_kv_mode_state gauge\n" ++
                "strata_kv_mode_state{{kv_mode=\"{s}\"}} 1\n" ++
                "# HELP strata_max_context Configured maximum context length in tokens\n" ++
                "# TYPE strata_max_context gauge\n" ++
                "strata_max_context {d}\n" ++
                "# HELP strata_radix_prefix_hits Total Radix prefix cache hits\n" ++
                "# TYPE strata_radix_prefix_hits counter\n" ++
                "strata_radix_prefix_hits {d}\n" ++
                "# HELP strata_radix_prefix_misses Total Radix prefix cache misses\n" ++
                "# TYPE strata_radix_prefix_misses counter\n" ++
                "strata_radix_prefix_misses {d}\n" ++
                "# HELP strata_radix_hit_ratio Radix prefix cache hit ratio\n" ++
                "# TYPE strata_radix_hit_ratio gauge\n" ++
                "strata_radix_hit_ratio {d:.6}\n" ++
                "# HELP strata_radix_saved_tokens Total prompt tokens saved via Radix CoW prefix reuse\n" ++
                "# TYPE strata_radix_saved_tokens counter\n" ++
                "strata_radix_saved_tokens {d}\n" ++
                "# HELP strata_radix_branch_forks Total Radix branch forks\n" ++
                "# TYPE strata_radix_branch_forks counter\n" ++
                "strata_radix_branch_forks {d}\n" ++
                "# HELP strata_cascade_m16_steps Total M16 Tree-16 speculative verification steps\n" ++
                "# TYPE strata_cascade_m16_steps counter\n" ++
                "strata_cascade_m16_steps {d}\n" ++
                "# HELP strata_cascade_m32_df2_steps Total M32 Cascade DFlash-2 verification steps\n" ++
                "# TYPE strata_cascade_m32_df2_steps counter\n" ++
                "strata_cascade_m32_df2_steps {d}\n" ++
                "# HELP strata_cascade_m32_sam_steps Total M32 SAM-Extend verification steps\n" ++
                "# TYPE strata_cascade_m32_sam_steps counter\n" ++
                "strata_cascade_m32_sam_steps {d}\n" ++
                "# HELP strata_cascade_m16_accepted_tokens Total accepted tokens in M16 Tree-16 steps\n" ++
                "# TYPE strata_cascade_m16_accepted_tokens counter\n" ++
                "strata_cascade_m16_accepted_tokens {d}\n" ++
                "# HELP strata_cascade_m32_df2_accepted_tokens Total accepted tokens in M32 DFlash-2 steps\n" ++
                "# TYPE strata_cascade_m32_df2_accepted_tokens counter\n" ++
                "strata_cascade_m32_df2_accepted_tokens {d}\n" ++
                "# HELP strata_cascade_m32_sam_accepted_tokens Total accepted tokens in M32 SAM-Extend steps\n" ++
                "# TYPE strata_cascade_m32_sam_accepted_tokens counter\n" ++
                "strata_cascade_m32_sam_accepted_tokens {d}\n" ++
                "# HELP strata_unsafe_excess_total Cumulative NeuTR safety unsafe excess\n" ++
                "# TYPE strata_unsafe_excess_total gauge\n" ++
                "strata_unsafe_excess_total {d:.6}\n",
            .{
                orb_i,
                m.orbital_recall_count,
                qsa_i,
                narmer_i,
                radix_i,
                df2_i,
                lossless_i,
                m.kv_mode.toCliString(),
                m.max_context,
                m.radix_prefix_hits,
                m.radix_prefix_misses,
                clampMetricForPrint(m.radix_hit_ratio),
                m.radix_saved_tokens,
                m.radix_branch_forks,
                m.cascade_m16_steps,
                m.cascade_m32_df2_steps,
                m.cascade_m32_sam_steps,
                m.cascade_m16_accepted_tokens,
                m.cascade_m32_df2_accepted_tokens,
                m.cascade_m32_sam_accepted_tokens,
                clampUnsafeForPrint(m.unsafe_excess_total),
            },
        );
    }

    pub fn formatMetricsPrometheusAlloc(self: *GlimmerWave5Controller, allocator: std.mem.Allocator) ![]u8 {
        var buf = std.ArrayList(u8).init(allocator);
        errdefer buf.deinit();
        try self.formatMetricsPrometheus(buf.writer());
        return buf.toOwnedSlice();
    }
};

// =============================================================================
// 6. Comprehensive Test Suite (Debug, ReleaseSafe, ReleaseFast on Spark ARM64)
// =============================================================================

fn makeTestTokens(allocator: std.mem.Allocator, count: usize, seed: u64) ![]i32 {
    const out = try allocator.alloc(i32, count);
    var s = seed;
    for (0..count) |i| {
        s = orbital.splitmix64(s +% @as(u64, i));
        out[i] = @intCast((s & 0x0001_FFFF) + 1);
    }
    return out;
}

fn makeSeqPhysBlocks(allocator: std.mem.Allocator, base: u32, count: usize) ![]u32 {
    const out = try allocator.alloc(u32, count);
    for (0..count) |i| {
        out[i] = base + @as(u32, @intCast(i));
    }
    return out;
}

fn sliceContainsBlock(blocks: []const u32, target: u32) bool {
    for (blocks) |b| {
        if (b == target) return true;
    }
    return false;
}

fn assertStrictSortedDedupedBlocks(blocks: []const u32, max_l1_blk: u32) !void {
    try std.testing.expect(blocks.len <= orbital.MAX_FORCED_BLOCKS);
    for (blocks, 0..) |b, i| {
        try std.testing.expect(b < max_l1_blk);
        if (i > 0) {
            try std.testing.expect(b > blocks[i - 1]);
        }
    }
}

fn containsPrometheusMetricValue(prom_text: []const u8, metric_prefix: []const u8) ?[]const u8 {
    var it = std.mem.splitScalar(u8, prom_text, '\n');
    while (it.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        if (std.mem.startsWith(u8, line, metric_prefix)) {
            const rest = line[metric_prefix.len..];
            if (rest.len > 0 and (rest[0] == ' ' or rest[0] == '{')) {
                const sp = std.mem.lastIndexOfScalar(u8, line, ' ') orelse continue;
                return line[sp + 1 ..];
            }
        }
    }
    return null;
}

test "Test 1: Fail-Closed :8085 Policy Guard & Strict Cross-Tier Isolation" {
    const alloc = std.testing.allocator;

    // 1a. CLI kv_mode string parsing
    try std.testing.expectEqual(Wave5KvMode.full_vmm, try Wave5KvMode.parseCli("full-vmm"));
    try std.testing.expectEqual(Wave5KvMode.qsa, try Wave5KvMode.parseCli("qsa"));
    try std.testing.expectEqual(Wave5KvMode.orbital_qsa, try Wave5KvMode.parseCli("orbital-qsa"));
    try std.testing.expectEqual(Wave5KvMode.narmer_nope, try Wave5KvMode.parseCli("narmer-nope"));
    try std.testing.expectEqual(Wave5KvMode.kivi2, try Wave5KvMode.parseCli("kivi2"));
    try std.testing.expectEqual(Wave5KvMode.keepkv20, try Wave5KvMode.parseCli("keepkv20"));
    try std.testing.expectError(error.InvalidKvMode, Wave5KvMode.parseCli("lossy-magic"));
    try std.testing.expectError(error.InvalidKvMode, Wave5KvMode.parseCli(""));

    // 1b. Fail-closed errors when requesting any lossy KV mode on :8085 lossless
    const forbidden_modes = [_]Wave5KvMode{ .qsa, .orbital_qsa, .narmer_nope, .kivi2, .keepkv20 };
    for (forbidden_modes) |mode| {
        try std.testing.expectError(
            error.LossyKvModeForbiddenInLosslessTier,
            validateAndNormalizeConfig(.{
                .is_lossless = true,
                .kv_mode = mode,
            }),
        );
        try std.testing.expectError(
            error.LossyKvModeForbiddenInLosslessTier,
            GlimmerWave5Controller.init(alloc, .{
                .is_lossless = true,
                .kv_mode = mode,
            }),
        );
    }

    // 1c. Context bounds check
    try std.testing.expectError(error.InvalidMaxContext, validateAndNormalizeConfig(.{
        .is_lossless = true,
        .kv_mode = .full_vmm,
        .max_context = MAX_CONTEXT_TOKENS + 1,
    }));

    // 1d. Strict FAIL-CLOSED on :8085 when caller passes ANY conflicting lossy flag,
    //     plus strict fail-closed on :8086 when max_slots > external_ring_slots.
    try std.testing.expectError(error.LossyKvModeForbiddenInLosslessTier, validateAndNormalizeConfig(.{
        .is_lossless = true,
        .kv_mode = .full_vmm,
        .qsa_enabled = true,
    }));
    try std.testing.expectError(error.LossyKvModeForbiddenInLosslessTier, validateAndNormalizeConfig(.{
        .is_lossless = true,
        .kv_mode = .full_vmm,
        .orbital_enabled = true,
    }));
    try std.testing.expectError(error.LossyKvModeForbiddenInLosslessTier, validateAndNormalizeConfig(.{
        .is_lossless = true,
        .kv_mode = .full_vmm,
        .narmer_nope_enabled = true,
    }));
    try std.testing.expectError(error.LossyKvModeForbiddenInLosslessTier, validateAndNormalizeConfig(.{
        .is_lossless = true,
        .kv_mode = .full_vmm,
        .orbital_ring_enabled = true,
    }));
    try std.testing.expectError(error.LossyKvModeForbiddenInLosslessTier, validateAndNormalizeConfig(.{
        .is_lossless = true,
        .kv_mode = .full_vmm,
        .tier_magic = orbital.ORBITAL_TIER_MAGIC,
    }));
    try std.testing.expectError(error.LossyKvModeForbiddenInLosslessTier, validateAndNormalizeConfig(.{
        .is_lossless = true,
        .kv_mode = .full_vmm,
        .orbital_spill_dir = "/tmp/orb_lossless_forbidden",
    }));
    {
        const tiny_ring = try alloc.alignedAlloc(orbital.GlimmerOrbitalForcedBlocks, 64, 4);
        defer alloc.free(tiny_ring);
        try std.testing.expectError(error.LossyKvModeForbiddenInLosslessTier, validateAndNormalizeConfig(.{
            .is_lossless = true,
            .kv_mode = .full_vmm,
            .external_ring_ptr = tiny_ring.ptr,
            .external_ring_slots = tiny_ring.len,
        }));
        try std.testing.expectError(error.InvalidExternalRing, validateAndNormalizeConfig(.{
            .is_lossless = false,
            .kv_mode = .orbital_qsa,
            .max_slots = 8,
            .external_ring_ptr = tiny_ring.ptr,
            .external_ring_slots = 4,
        }));
    }

    // Valid :8085 lossless config allows 0.0 KL accelerators (Radix + Cascade DF2) and propagates 119,808 B/block
    var lossless_ctrl = try GlimmerWave5Controller.init(alloc, .{
        .is_lossless = true,
        .kv_mode = .full_vmm,
        .radix_prefix_enabled = true,
        .cascade_df2_enabled = true,
        .max_context = MAX_CONTEXT_TOKENS,
    });
    defer lossless_ctrl.deinit();

    try std.testing.expectEqual(@as(i32, 65_536), DEFAULT_QSA_THRESHOLD);
    try std.testing.expectEqual(@as(usize, 64), MAX_SLOTS);
    try std.testing.expectEqual(@as(u64, 119_808), lossless_ctrl.config.vmm_bytes_per_block);
    try std.testing.expectEqual(@as(u64, 119_808), lossless_ctrl.config.radix_config.nvme_bytes_per_block);
    try std.testing.expectEqual(Wave5KvMode.full_vmm, lossless_ctrl.config.kv_mode);
    try std.testing.expect(!lossless_ctrl.config.qsa_enabled);
    try std.testing.expect(!lossless_ctrl.config.orbital_enabled);
    try std.testing.expect(!lossless_ctrl.config.narmer_nope_enabled);
    try std.testing.expect(!lossless_ctrl.config.orbital_ring_enabled);
    try std.testing.expectEqual(std.math.maxInt(i32), lossless_ctrl.config.qsa_threshold);
    try std.testing.expectEqual(@as(u32, 0), lossless_ctrl.config.tier_magic);
    try std.testing.expectEqual(@as(u64, 0), lossless_ctrl.tier_commit_hash);
    try std.testing.expect(lossless_ctrl.config.radix_prefix_enabled);
    try std.testing.expect(lossless_ctrl.config.cascade_df2_enabled);
    try std.testing.expectEqual(@as(u32, 4_194_304), lossless_ctrl.config.max_context);
    try std.testing.expect(lossless_ctrl.getOrbitalRingPtr() == null);
    try std.testing.expect(lossless_ctrl.getOrbitalRingSlotsPtr() == null);
    try std.testing.expect(lossless_ctrl.orbital_reg == null);
    try std.testing.expect(lossless_ctrl.snapshot_table == null);

    // Orbital hooks MUST be strict no-ops on :8085
    const ingested = try lossless_ctrl.commitTurnAndIngestOrbital(0, .user, "Alpha fact X = 42.", 0, 32, 4.0);
    try std.testing.expect(!ingested);
    try std.testing.expectEqual(@as(u64, 0), try lossless_ctrl.captureOrbitalSnapshot(0));
    const prep = try lossless_ctrl.prepareDecodeOrbitalForcedBlocks(0, "Alpha fact X", 128);
    try std.testing.expect(!prep.published);
    try std.testing.expectEqual(@as(u32, 0), prep.n_blocks);
    try std.testing.expectEqual(@as(u32, 0), prep.seq_gen);
    try std.testing.expectEqual(@as(u32, 0), prep.tier_magic);

    // 1e. All 6 :8086 KV modes produce distinct TierNamespace commit hashes and tier_magic = 0x4F524253
    const all_modes = [_]Wave5KvMode{ .full_vmm, .qsa, .orbital_qsa, .narmer_nope, .kivi2, .keepkv20 };
    var hashes: [7][32]u8 = undefined;
    hashes[0] = lossless_ctrl.tier_hash;

    for (all_modes, 0..) |m, idx| {
        const cfg = try validateAndNormalizeConfig(.{
            .is_lossless = false,
            .kv_mode = m,
            .start_async_workers = false,
        });
        try std.testing.expectEqual(orbital.ORBITAL_TIER_MAGIC, cfg.tier_magic);
        if (m == .qsa or m == .orbital_qsa) {
            try std.testing.expectEqual(@as(i32, 65_536), cfg.qsa_threshold);
        }
        const ns = deriveTierNamespace(cfg);
        hashes[idx + 1] = ns.tierHash();
    }
    for (0..hashes.len) |i| {
        for (i + 1..hashes.len) |j| {
            try std.testing.expect(!radix.eqlHash32(hashes[i], hashes[j]));
        }
    }

    // 1f. Cross-tier isolation: :8086 prefix & GLMRKV01 NVMe header strictly rejected on :8085
    var super_ctrl = try GlimmerWave5Controller.init(alloc, .{
        .is_lossless = false,
        .kv_mode = .orbital_qsa,
        .start_async_workers = false,
    });
    defer super_ctrl.deinit();
    try std.testing.expect(super_ctrl.getOrbitalRingPtr() != null);
    try std.testing.expect(super_ctrl.getOrbitalRingSlotsPtr() != null);
    try std.testing.expect(super_ctrl.tier_commit_hash != 0);
    try std.testing.expectEqual(deriveTierCommitHash64(super_ctrl.tier_hash), super_ctrl.tier_commit_hash);

    const toks = try makeTestTokens(alloc, 256, 0x8085_8086);
    defer alloc.free(toks);
    const phys_8086 = try makeSeqPhysBlocks(alloc, 100, 8);
    defer alloc.free(phys_8086);
    const phys_8085 = try makeSeqPhysBlocks(alloc, 500, 8);
    defer alloc.free(phys_8085);

    // Insert on :8086
    const ins_8086 = try super_ctrl.insertPrefix(toks, phys_8086, .{ .has_swa_ckpt = true, .orbital_snap_id = 99 });
    try std.testing.expectEqual(@as(u32, 8), ins_8086.total_blocks);

    // Passing :8086's tier_hash to :8085 MUST fail closed with CrossTierPrefixRejected
    var out_blks: [8]u32 = undefined;
    try std.testing.expectError(
        error.CrossTierPrefixRejected,
        lossless_ctrl.lookupPrefixForTier(super_ctrl.tier_hash, toks, &out_blks),
    );

    // :8085 has no match until inserted in its own tier, and rejects :8086 GLMRKV01 header
    const miss_8085 = try lossless_ctrl.beginRequestPrefixLookup(toks, &out_blks);
    try std.testing.expect(!miss_8085.hit);

    const hdr_8086 = radix.GlmrKv01RecordHeader.build(
        super_ctrl.tier_ns,
        super_ctrl.tier_hash,
        ins_8086.chain_hash,
        8,
        8,
        0,
        8 * 119_808,
        true,
        true,
        99,
        null,
        super_ctrl.tier_mac_key,
    );
    try super_ctrl.verifyNvmeHeader(hdr_8086, ins_8086.chain_hash);
    // Rejecting :8086 header on :8085 fails closed (keyed MAC mismatch OR tier namespace mismatch)
    try std.testing.expectError(
        error.CorruptNvmeHeader,
        lossless_ctrl.verifyNvmeHeader(hdr_8086, ins_8086.chain_hash),
    );

    // :8085 inserts and hits its OWN Radix prefix with strictly orbital_snapshot_id == 0
    _ = try lossless_ctrl.insertPrefix(toks, phys_8085, .{ .has_swa_ckpt = true, .orbital_snap_id = 777 });
    const hit_8085 = try lossless_ctrl.beginRequestPrefixLookup(toks, &out_blks);
    try std.testing.expect(hit_8085.hit);
    try std.testing.expectEqual(@as(u32, 256), hit_8085.matched_tokens);
    try std.testing.expectEqual(@as(u32, 256), hit_8085.saved_tokens);
    try std.testing.expectEqual(@as(u64, 0), hit_8085.orbital_snapshot_id);
    try lossless_ctrl.releasePrefixPin(hit_8085.node_id);

    // Cascade DF2 lossless counter tracking works on :8085
    lossless_ctrl.recordCascadeStep(M16_TREE16, 4);
    lossless_ctrl.recordCascadeStep(M32_CASCADE_DF2, 7);
    lossless_ctrl.recordCascadeStep(M32_SAM_EXTEND, 12);
    const snap = lossless_ctrl.snapshotMetrics();
    try std.testing.expectEqual(@as(u64, 1), snap.cascade_m16_steps);
    try std.testing.expectEqual(@as(u64, 1), snap.cascade_m32_df2_steps);
    try std.testing.expectEqual(@as(u64, 1), snap.cascade_m32_sam_steps);
}

test "Test 2: End-to-End :8086 orbital_qsa Multi-Agent Fork Pipeline (10K stmts / 2M trunk)" {
    const alloc = std.testing.allocator;

    var ctrl = try GlimmerWave5Controller.init(alloc, .{
        .is_lossless = false,
        .kv_mode = .orbital_qsa,
        .max_context = MAX_CONTEXT_TOKENS,
        .max_slots = 8,
        .orbital_workers = 2,
        .start_async_workers = true,
    });
    defer ctrl.deinit();

    const ring_ptr = ctrl.getOrbitalRingPtr() orelse return error.TestUnexpectedResult;
    try std.testing.expect(ctrl.config.qsa_enabled);
    try std.testing.expect(ctrl.config.orbital_enabled);
    try std.testing.expectEqual(orbital.ORBITAL_TIER_MAGIC, ctrl.config.tier_magic);

    // 2a. Ingest 10,000 statements distributed across a 2M-token (2,097,152 tok = 65,536 blk) shared trunk on slot 0
    const trunk_tokens: u32 = 2_097_152;
    const trunk_blocks: u32 = trunk_tokens / radix.BLK_TOKENS; // 65,536
    const n_stmts: usize = 10_000;
    const stride_toks: u32 = trunk_tokens / @as(u32, @intCast(n_stmts)); // 209 tok/stmt

    const hop0_idx: usize = 1500; // ~15% depth
    const hop1_idx: usize = 5200; // ~52% depth
    const hop2_idx: usize = 8600; // ~86% depth

    const hop0_blk: u32 = orbital.tokToL1Blk(@as(u32, @intCast(hop0_idx)) * stride_toks);
    const hop1_blk: u32 = orbital.tokToL1Blk(@as(u32, @intCast(hop1_idx)) * stride_toks);
    const hop2_blk: u32 = orbital.tokToL1Blk(@as(u32, @intCast(hop2_idx)) * stride_toks);

    const sectors = [_][]const u8{
        "Nord", "Sable", "Cinder", "Basalt", "Quartz", "Onyx", "Vesper", "Kestrel",
    };
    const subsystems = [_][]const u8{
        "Telemetry", "Router", "Scheduler", "Indexer", "Storage", "Ingress", "Broker", "Pipeline",
    };

    var line_buf: [256]u8 = undefined;
    for (0..n_stmts) |i| {
        const st: u32 = @as(u32, @intCast(i)) * stride_toks;
        const et: u32 = st + 48;
        const blk_lo = orbital.tokToL1Blk(st);
        const prev_ctx = blk_lo -| 1;

        const stmt_text: []const u8 = if (i == hop0_idx)
            "Project Helios is coordinated by Dr. Clara Vance under directive DIR-4410."
        else if (i == hop1_idx)
            "Dr. Clara Vance authorized deployment at Vault Borealis using relay RLY-7721."
        else if (i == hop2_idx)
            "Vault Borealis primary override code is QUARTZ-9942."
        else blk: {
            const sec = sectors[i % sectors.len];
            const sub = subsystems[(i / sectors.len) % subsystems.len];
            const text = try std.fmt.bufPrint(
                &line_buf,
                "Audit {d}: Sector {s} {s} node N-{d:0>5} recorded nominal throughput {d} MB/s.",
                .{ i, sec, sub, i, 200 + (i % 73) },
            );
            break :blk text;
        };

        const rid = try ctrl.ingestStatementSync(
            0,
            .document,
            @intCast(i / 64),
            @intCast(i % 64),
            stmt_text,
            st,
            et,
            prev_ctx,
            3.5,
        );
        try std.testing.expect(rid != null);
    }

    // 2b. O(1) snapshot capture on slot 0 + insert 2M-token shared trunk into Radix with orbital_snapshot_id
    const t_snap0 = try std.time.Instant.now();
    const trunk_snap_id = try ctrl.captureOrbitalSnapshot(0);
    const snap_ns = (try std.time.Instant.now()).since(t_snap0);
    try std.testing.expect(trunk_snap_id != 0);

    const trunk_tok_buf = try makeTestTokens(alloc, trunk_tokens, 0x2000_0001);
    defer alloc.free(trunk_tok_buf);
    const trunk_phys_buf = try makeSeqPhysBlocks(alloc, 1000, trunk_blocks);
    defer alloc.free(trunk_phys_buf);

    const ins = try ctrl.insertPrefix(trunk_tok_buf, trunk_phys_buf, .{
        .has_swa_ckpt = true,
        .has_dflash2_ckpt = true,
        .orbital_snap_id = trunk_snap_id,
        .mark_periodic_swa_ckpts = false,
    });
    try std.testing.expectEqual(trunk_blocks, ins.total_blocks);

    // 2c. O(1) multi-agent fork from slot 0 -> slot 1 and slot 2
    const t_fork0 = try std.time.Instant.now();
    const fork1 = try ctrl.onRadixBranchFork(0, 1, ins.node_id);
    const fork2 = try ctrl.onRadixBranchFork(0, 2, ins.node_id);
    const fork_ns = (try std.time.Instant.now()).since(t_fork0);
    defer ctrl.releaseFork(fork1) catch {};
    defer ctrl.releaseFork(fork2) catch {};

    try std.testing.expect(fork1.orbital_inherited);
    try std.testing.expect(fork2.orbital_inherited);
    try std.testing.expectEqual(trunk_snap_id, fork1.orbital_snapshot_id);
    try std.testing.expectEqual(trunk_snap_id, fork2.orbital_snapshot_id);
    try std.testing.expectEqual(trunk_tokens, fork1.branch_fork.inherited_tokens);

    // 2d. Radix prefix lookup for Agent 1 (2M shared trunk + 4,096 agent-local tokens) -> >99% saved!
    const agent1_extra: usize = 4096;
    const agent1_prompt = try alloc.alloc(i32, trunk_tokens + agent1_extra);
    defer alloc.free(agent1_prompt);
    @memcpy(agent1_prompt[0..trunk_tokens], trunk_tok_buf);
    for (0..agent1_extra) |k| {
        agent1_prompt[trunk_tokens + k] = @intCast(500_000 + k);
    }

    const out_cow_blocks = try alloc.alloc(u32, trunk_blocks + (agent1_extra / radix.BLK_TOKENS));
    defer alloc.free(out_cow_blocks);

    const decision = try ctrl.beginRequestPrefixLookup(agent1_prompt, out_cow_blocks);
    defer ctrl.releasePrefixPin(decision.node_id) catch {};

    try std.testing.expect(decision.hit);
    try std.testing.expectEqual(trunk_tokens, decision.matched_tokens);
    try std.testing.expectEqual(trunk_tokens, decision.saved_tokens);
    try std.testing.expectEqual(trunk_snap_id, decision.orbital_snapshot_id);
    const saved_ratio = @as(f64, @floatFromInt(decision.saved_tokens)) / @as(f64, @floatFromInt(agent1_prompt.len));
    try std.testing.expect(saved_ratio > 0.90);

    // 2e. Query planted 2-hop needle on forked slot 1 & measure recall latency
    const query_2hop = "What is the primary override code associated with Project Helios?";

    // Warmup once
    const warm_res = try ctrl.prepareDecodeOrbitalForcedBlocks(1, query_2hop, trunk_blocks);
    try std.testing.expect(warm_res.published);
    try std.testing.expectEqual(orbital.ORBITAL_TIER_MAGIC, warm_res.tier_magic);
    try std.testing.expect(warm_res.n_blocks > 0);

    // Timed iterations (25 runs) to verify < 1 ms Grace retrieval + C2C seqlock publication
    const n_iters: usize = 25;
    var lats_ms: [n_iters]f64 = undefined;
    for (0..n_iters) |it| {
        const res = try ctrl.prepareDecodeOrbitalForcedBlocks(1, query_2hop, trunk_blocks);
        try std.testing.expect(res.published);
        try std.testing.expectEqual(orbital.ORBITAL_TIER_MAGIC, res.tier_magic);
        lats_ms[it] = res.recall_ms;
    }
    std.sort.pdq(f64, &lats_ms, {}, std.sort.asc(f64));
    const p50_ms = lats_ms[n_iters / 2];

    // Verify tear-free C2C seqlock snapshot on slot 1 contains exact sorted deduplicated blocks
    // including Hop-0, Hop-1, and Hop-2 planted blocks, matching canonical tier_commit_hash!
    var verify_blocks: [orbital.MAX_FORCED_BLOCKS]u32 = undefined;
    const ring_snap1 = ring_ptr.readSlotSnapshotForTier(1, ctrl.tier_commit_hash, &verify_blocks);
    try std.testing.expect(ring_snap1.valid);
    try std.testing.expectEqual(orbital.ORBITAL_TIER_MAGIC, ring_snap1.tier_magic);
    try std.testing.expectEqual(ctrl.tier_commit_hash, ring_snap1.tier_commit_hash);
    try std.testing.expectEqual(ring_snap1.seq_gen, ring_snap1.seq_commit);
    try std.testing.expectEqual(@as(i32, 1), ring_snap1.slot_id);
    try std.testing.expect(ring_snap1.count > 0);

    const published_slice = verify_blocks[0..ring_snap1.count];
    try assertStrictSortedDedupedBlocks(published_slice, trunk_blocks);
    try std.testing.expect(sliceContainsBlock(published_slice, hop0_blk));
    try std.testing.expect(sliceContainsBlock(published_slice, hop1_blk));
    try std.testing.expect(sliceContainsBlock(published_slice, hop2_blk));

    // Verify slot 2 also independently inherits the trunk, and slot 1 delta writes stay isolated
    const agent1_delta_tok = trunk_tokens + 64;
    const agent1_delta_blk = orbital.tokToL1Blk(agent1_delta_tok);
    _ = try ctrl.commitTurnAndIngestOrbital(
        1,
        .user,
        "Agent-One exclusive token is EMERALD-7712.",
        agent1_delta_tok,
        agent1_delta_tok + 32,
        4.0,
    );
    ctrl.flushOrbitalAsync();

    // Slot 1 sees its exclusive delta block
    const s1_excl = try ctrl.prepareDecodeOrbitalForcedBlocks(1, "What is Agent-One exclusive token EMERALD-7712?", trunk_blocks + 64);
    try std.testing.expect(s1_excl.published);
    const snap1_excl = ring_ptr.readSlotSnapshotForTier(1, ctrl.tier_commit_hash, &verify_blocks);
    try std.testing.expect(snap1_excl.valid);
    try std.testing.expect(sliceContainsBlock(verify_blocks[0..snap1_excl.count], agent1_delta_blk));

    // Slot 2 MUST NOT see slot 1's exclusive token, yet still recalls the 2-hop trunk needle!
    const s2_check = try ctrl.prepareDecodeOrbitalForcedBlocks(2, "EMERALD-7712", trunk_blocks + 64);
    try std.testing.expect(s2_check.published);
    const snap2_excl = ring_ptr.readSlotSnapshotForTier(2, ctrl.tier_commit_hash, &verify_blocks);
    try std.testing.expect(snap2_excl.valid);
    try std.testing.expect(!sliceContainsBlock(verify_blocks[0..snap2_excl.count], agent1_delta_blk));

    const s2_trunk = try ctrl.prepareDecodeOrbitalForcedBlocks(2, query_2hop, trunk_blocks);
    try std.testing.expect(s2_trunk.published);
    const snap2_trunk = ring_ptr.readSlotSnapshotForTier(2, ctrl.tier_commit_hash, &verify_blocks);
    try std.testing.expect(snap2_trunk.valid);
    try std.testing.expect(sliceContainsBlock(verify_blocks[0..snap2_trunk.count], hop2_blk));

    std.debug.print(
        "\n[Wave 5-ZigBridge Test 2 | opt={s} | 10K stmts / 2M trunk]\n" ++
            "  O(1) Snapshot capture: {d:.3} us | 2x O(1) Fork: {d:.3} us\n" ++
            "  Radix prefix saved: {d}/{d} tokens ({d:.2}%)\n" ++
            "  Slot-1 2-hop Orbital recall + C2C publish: p50={d:.4} ms (n_blocks={d}, hop2_blk={d})\n",
        .{
            @tagName(builtin.mode),
            @as(f64, @floatFromInt(snap_ns)) / 1000.0,
            @as(f64, @floatFromInt(fork_ns)) / 1000.0,
            decision.saved_tokens,
            agent1_prompt.len,
            saved_ratio * 100.0,
            p50_ms,
            ring_snap1.count,
            hop2_blk,
        },
    );

    // Strictly enforce < 1.0 ms recall budget across ALL build modes (Debug, ReleaseSafe, ReleaseFast)
    try std.testing.expect(p50_ms < 1.0);
}

test "Test 3: Telemetry JSON & Prometheus Serialization (Verbatim bench_glimmer_4m_orbital.py Keys)" {
    const alloc = std.testing.allocator;

    // 3a. :8086 orbital_qsa telemetry
    var orb_ctrl = try GlimmerWave5Controller.init(alloc, .{
        .is_lossless = false,
        .kv_mode = .orbital_qsa,
        .max_context = MAX_CONTEXT_TOKENS,
        .start_async_workers = false,
    });
    defer orb_ctrl.deinit();

    // Exercise Radix hit/miss, Orbital recall, Cascade steps, and memory overrides
    const toks = try makeTestTokens(alloc, 128, 0x3333);
    defer alloc.free(toks);
    const phys = try makeSeqPhysBlocks(alloc, 10, 4);
    defer alloc.free(phys);
    var out_blks: [4]u32 = undefined;

    _ = try orb_ctrl.beginRequestPrefixLookup(toks, &out_blks); // miss
    _ = try orb_ctrl.insertPrefix(toks, phys, .{ .has_swa_ckpt = true });
    const hit = try orb_ctrl.beginRequestPrefixLookup(toks, &out_blks); // hit
    try orb_ctrl.releasePrefixPin(hit.node_id);

    _ = try orb_ctrl.commitTurnAndIngestOrbitalSync(0, .user, "Subsystem Orion config key is ZENITH-8086.", 0, 32, 3.8);
    _ = try orb_ctrl.prepareDecodeOrbitalForcedBlocks(0, "Orion config key", 64);

    orb_ctrl.recordCascadeStep(M16_TREE16, 5);
    orb_ctrl.recordCascadeStep(M32_CASCADE_DF2, 11);
    orb_ctrl.recordCascadeStep(M32_CASCADE_DF2, 9);
    orb_ctrl.recordCascadeStep(M32_SAM_EXTEND, 16);
    orb_ctrl.updateMemoryTelemetry(4120 * 1024 * 1024, 1850 * 1024 * 1024);
    orb_ctrl.updateHostAndVramTelemetry(20320 * 1024 * 1024, 4466 * 1024 * 1024);

    const orb_json = try orb_ctrl.formatMetricsJsonAlloc(alloc);
    defer alloc.free(orb_json);

    // Parse JSON with std.json and assert every required field verbatim
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, orb_json, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;

    try std.testing.expectEqualStrings("ok", obj.get("status").?.string);
    try std.testing.expectEqualStrings("superluminal", obj.get("hyperdrive_tier").?.string);
    try std.testing.expectEqualStrings("orbital-qsa", obj.get("kv_mode").?.string);
    try std.testing.expectEqual(false, obj.get("is_lossless").?.bool);
    try std.testing.expectEqual(true, obj.get("qsa_enabled").?.bool);
    try std.testing.expectEqual(@as(i64, 4_194_304), obj.get("max_context").?.integer);
    try std.testing.expectApproxEqAbs(@as(f64, 4120.0), obj.get("vmm_used_mib").?.float, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 1850.0), obj.get("nvme_spilled_mib").?.float, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 20320.0), obj.get("vram_mib").?.float, 0.01);
    try std.testing.expectApproxEqAbs(@as(f64, 4466.0), obj.get("rss_mib").?.float, 0.01);
    try std.testing.expect(obj.get("orbital_recall_ms").? == .float);
    try std.testing.expect(std.math.isFinite(obj.get("orbital_recall_ms").?.float));
    try std.testing.expect(std.math.isFinite(obj.get("orbital_recall_p50_ms").?.float));
    try std.testing.expect(std.math.isFinite(obj.get("orbital_recall_last_ms").?.float));
    try std.testing.expect(std.math.isFinite(obj.get("orbital_recall_mean_ms").?.float));
    try std.testing.expectEqual(@as(i64, 1), obj.get("radix_prefix_hits").?.integer);
    try std.testing.expectEqual(@as(i64, 1), obj.get("radix_prefix_misses").?.integer);
    try std.testing.expectEqual(@as(i64, 128), obj.get("radix_saved_tokens").?.integer);
    try std.testing.expectEqual(@as(i64, 1), obj.get("cascade_m16_steps").?.integer);
    try std.testing.expectEqual(@as(i64, 2), obj.get("cascade_m32_df2_steps").?.integer);
    try std.testing.expectEqual(@as(i64, 1), obj.get("cascade_m32_sam_steps").?.integer);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), obj.get("unsafe_excess_total").?.float, 1e-9);

    // Prometheus exposition format checks
    const orb_prom = try orb_ctrl.formatMetricsPrometheusAlloc(alloc);
    defer alloc.free(orb_prom);

    try std.testing.expectEqualStrings("4120.000", containsPrometheusMetricValue(orb_prom, "strata_vmm_used_mib").?);
    try std.testing.expectEqualStrings("1850.000", containsPrometheusMetricValue(orb_prom, "strata_nvme_spilled_mib").?);
    try std.testing.expectEqualStrings("20320.000", containsPrometheusMetricValue(orb_prom, "strata_vram_mib").?);
    try std.testing.expectEqualStrings("4466.000", containsPrometheusMetricValue(orb_prom, "strata_rss_mib").?);
    try std.testing.expect(containsPrometheusMetricValue(orb_prom, "strata_orbital_recall_ms") != null);
    try std.testing.expect(containsPrometheusMetricValue(orb_prom, "strata_orbital_recall_p50_ms") != null);
    try std.testing.expect(containsPrometheusMetricValue(orb_prom, "strata_orbital_recall_last_ms") != null);
    try std.testing.expect(containsPrometheusMetricValue(orb_prom, "strata_orbital_recall_mean_ms") != null);
    try std.testing.expectEqualStrings("1", containsPrometheusMetricValue(orb_prom, "strata_qsa_enabled").?);
    try std.testing.expectEqualStrings("0", containsPrometheusMetricValue(orb_prom, "strata_is_lossless").?);
    try std.testing.expectEqualStrings("4194304", containsPrometheusMetricValue(orb_prom, "strata_max_context").?);
    try std.testing.expectEqualStrings("1", containsPrometheusMetricValue(orb_prom, "strata_radix_prefix_hits").?);
    try std.testing.expectEqualStrings("1", containsPrometheusMetricValue(orb_prom, "strata_radix_prefix_misses").?);
    try std.testing.expectEqualStrings("128", containsPrometheusMetricValue(orb_prom, "strata_radix_saved_tokens").?);
    try std.testing.expectEqualStrings("1", containsPrometheusMetricValue(orb_prom, "strata_cascade_m16_steps").?);
    try std.testing.expectEqualStrings("2", containsPrometheusMetricValue(orb_prom, "strata_cascade_m32_df2_steps").?);
    try std.testing.expectEqualStrings("1", containsPrometheusMetricValue(orb_prom, "strata_cascade_m32_sam_steps").?);
    try std.testing.expectEqualStrings("0.000000", containsPrometheusMetricValue(orb_prom, "strata_unsafe_excess_total").?);
    try std.testing.expectEqualStrings("1", containsPrometheusMetricValue(orb_prom, "strata_orbital_enabled").?);
    try std.testing.expectEqualStrings("1", containsPrometheusMetricValue(orb_prom, "strata_orbital_recall_count").?);
    try std.testing.expectEqualStrings("5", containsPrometheusMetricValue(orb_prom, "strata_cascade_m16_accepted_tokens").?);
    try std.testing.expectEqualStrings("20", containsPrometheusMetricValue(orb_prom, "strata_cascade_m32_df2_accepted_tokens").?);
    try std.testing.expectEqualStrings("16", containsPrometheusMetricValue(orb_prom, "strata_cascade_m32_sam_accepted_tokens").?);
    try std.testing.expect(std.mem.indexOf(u8, orb_prom, "strata_kv_mode_state{kv_mode=\"orbital-qsa\"} 1") != null);

    // 3b. :8085 lossless telemetry emits null for all 4 orbital_recall*_ms fields and omits them in Prom
    var loss_ctrl = try GlimmerWave5Controller.init(alloc, .{
        .is_lossless = true,
        .kv_mode = .full_vmm,
    });
    defer loss_ctrl.deinit();

    const loss_json = try loss_ctrl.formatMetricsJsonAlloc(alloc);
    defer alloc.free(loss_json);
    var parsed_loss = try std.json.parseFromSlice(std.json.Value, alloc, loss_json, .{});
    defer parsed_loss.deinit();
    const lobj = parsed_loss.value.object;
    try std.testing.expectEqualStrings("full-vmm", lobj.get("kv_mode").?.string);
    try std.testing.expectEqual(true, lobj.get("is_lossless").?.bool);
    try std.testing.expectEqual(false, lobj.get("qsa_enabled").?.bool);
    try std.testing.expect(lobj.get("orbital_recall_ms").? == .null);
    try std.testing.expect(lobj.get("orbital_recall_p50_ms").? == .null);
    try std.testing.expect(lobj.get("orbital_recall_last_ms").? == .null);
    try std.testing.expect(lobj.get("orbital_recall_mean_ms").? == .null);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), lobj.get("unsafe_excess_total").?.float, 1e-9);

    const loss_prom = try loss_ctrl.formatMetricsPrometheusAlloc(alloc);
    defer alloc.free(loss_prom);
    try std.testing.expectEqualStrings("0", containsPrometheusMetricValue(loss_prom, "strata_qsa_enabled").?);
    try std.testing.expectEqualStrings("0", containsPrometheusMetricValue(loss_prom, "strata_orbital_enabled").?);
    try std.testing.expectEqualStrings("1", containsPrometheusMetricValue(loss_prom, "strata_is_lossless").?);
    try std.testing.expect(containsPrometheusMetricValue(loss_prom, "strata_orbital_recall_ms") == null);
    try std.testing.expect(containsPrometheusMetricValue(loss_prom, "strata_orbital_recall_p50_ms") == null);
    try std.testing.expect(containsPrometheusMetricValue(loss_prom, "strata_orbital_recall_last_ms") == null);
    try std.testing.expect(containsPrometheusMetricValue(loss_prom, "strata_orbital_recall_mean_ms") == null);

    // 3c. Verify ZERO NaN/Inf/secret strings even if adversarial NaN/Inf inputs are recorded
    orb_ctrl.recall_tracker.record(std.math.nan(f64));
    orb_ctrl.recall_tracker.record(std.math.inf(f64));
    orb_ctrl.recordUnsafeExcess(std.math.nan(f64));
    const adv_json = try orb_ctrl.formatMetricsJsonAlloc(alloc);
    defer alloc.free(adv_json);
    const adv_prom = try orb_ctrl.formatMetricsPrometheusAlloc(alloc);
    defer alloc.free(adv_prom);

    // Must still parse as valid JSON and report fail-closed finite unsafe_excess_total >= 1.0
    var parsed_adv = try std.json.parseFromSlice(std.json.Value, alloc, adv_json, .{});
    defer parsed_adv.deinit();
    try std.testing.expect(parsed_adv.value.object.get("unsafe_excess_total").?.float >= 1.0);

    const forbidden_substrings = [_][]const u8{
        "NaN", "nan", "Inf", "inf", "Bearer", "api_key", "secret", "password",
    };
    const payloads = [_][]const u8{ orb_json, orb_prom, loss_json, loss_prom, adv_json, adv_prom };
    for (payloads) |payload| {
        for (forbidden_substrings) |bad| {
            try std.testing.expect(std.mem.indexOf(u8, payload, bad) == null);
        }
    }
}

test "Test 4: Zero Leaks, Multi-Level Forks, Cross-Fork Supersede & Clean Multi-Slot Shutdown" {
    const alloc = std.testing.allocator;

    // 4a. Exercise all valid tier/mode combinations cleanly under std.testing.allocator
    const configs = [_]Wave5Config{
        .{ .is_lossless = true, .kv_mode = .full_vmm },
        .{ .is_lossless = false, .kv_mode = .full_vmm },
        .{ .is_lossless = false, .kv_mode = .qsa },
        .{ .is_lossless = false, .kv_mode = .narmer_nope },
    };
    for (configs) |cfg| {
        var c = try GlimmerWave5Controller.init(alloc, cfg);
        defer c.deinit();
        try std.testing.expect(c.getOrbitalRingPtr() == null);
    }

    // 4b. Multi-level fork lineage (slot 0 -> snap1 -> slot 1 -> delta update -> snap2 -> slot 2 -> slot 3)
    //     + parent reset while children remain live + cross-fork supersede check
    var ctrl = try GlimmerWave5Controller.init(alloc, .{
        .is_lossless = false,
        .kv_mode = .orbital_qsa,
        .max_slots = 8,
        .orbital_workers = 2,
        .start_async_workers = true,
    });
    defer ctrl.deinit();

    const toks_root = try makeTestTokens(alloc, 256, 0xA001);
    defer alloc.free(toks_root);
    const phys_root = try makeSeqPhysBlocks(alloc, 10, 8);
    defer alloc.free(phys_root);

    // Slot 0 ingests initial fact at block 1 (tokens 32..64)
    _ = try ctrl.commitTurnAndIngestOrbital(
        0,
        .user,
        "Reactor Cobalt coolant pressure is 410 bar.",
        32,
        64,
        4.0,
    );
    const committed0 = try ctrl.commitPrefixWithOrbitalSnapshot(0, toks_root, phys_root, true);
    try std.testing.expect(committed0.orbital_snapshot_id != 0);

    // Fork slot 0 -> slot 1, then IMMEDIATELY reset slot 0 (snapshot MUST survive for slot 1!)
    const f1 = try ctrl.onRadixBranchFork(0, 1, committed0.insert.node_id);
    defer ctrl.releaseFork(f1) catch {};
    ctrl.resetSlot(0);

    // Slot 1 still recalls Reactor Cobalt (block 1) even after slot 0 was reset!
    const ring = ctrl.getOrbitalRingPtr().?;
    var blks: [orbital.MAX_FORCED_BLOCKS]u32 = undefined;
    const r1 = try ctrl.prepareDecodeOrbitalForcedBlocks(1, "Reactor Cobalt coolant pressure", 128);
    try std.testing.expect(r1.published);
    const s1 = ring.readSlotSnapshotForTier(1, ctrl.tier_commit_hash, &blks);
    try std.testing.expect(s1.valid and sliceContainsBlock(blks[0..s1.count], 1));

    // Slot 1 updates the same (Reactor Cobalt, coolant pressure) fact at block 10 (tokens 320..352)
    _ = try ctrl.commitTurnAndIngestOrbital(
        1,
        .user,
        "Reactor Cobalt coolant pressure is 590 bar.",
        320,
        352,
        4.2,
    );
    ctrl.flushOrbitalAsync();

    // Cross-fork supersede: slot 1 query should include updated block 10 and suppress stale block 1!
    const r1_upd = try ctrl.prepareDecodeOrbitalForcedBlocks(1, "Reactor Cobalt coolant pressure", 128);
    try std.testing.expect(r1_upd.published);
    const s1_upd = ring.readSlotSnapshotForTier(1, ctrl.tier_commit_hash, &blks);
    try std.testing.expect(s1_upd.valid);
    try std.testing.expect(sliceContainsBlock(blks[0..s1_upd.count], 10));
    try std.testing.expect(!sliceContainsBlock(blks[0..s1_upd.count], 1));

    // Second-level snapshot on slot 1 -> fork to slot 2 and slot 3
    const toks_child = try alloc.alloc(i32, 384);
    defer alloc.free(toks_child);
    @memcpy(toks_child[0..256], toks_root);
    for (256..384) |k| toks_child[k] = @intCast(9000 + k);
    const phys_child = try makeSeqPhysBlocks(alloc, 100, 12);
    defer alloc.free(phys_child);

    const committed1 = try ctrl.commitPrefixWithOrbitalSnapshot(1, toks_child, phys_child, true);
    try std.testing.expect(committed1.orbital_snapshot_id != committed0.orbital_snapshot_id);

    const f2 = try ctrl.onRadixBranchFork(1, 2, committed1.insert.node_id);
    const f3 = try ctrl.onRadixBranchFork(1, 3, committed1.insert.node_id);
    defer ctrl.releaseFork(f2) catch {};
    defer ctrl.releaseFork(f3) catch {};

    // Reset slot 1 as well; slots 2 and 3 still inherit 2-level lineage cleanly
    ctrl.resetSlot(1);
    const r2 = try ctrl.prepareDecodeOrbitalForcedBlocks(2, "Reactor Cobalt coolant pressure", 128);
    try std.testing.expect(r2.published);
    const s2 = ring.readSlotSnapshotForTier(2, ctrl.tier_commit_hash, &blks);
    try std.testing.expect(s2.valid and sliceContainsBlock(blks[0..s2.count], 10));

    const r3 = try ctrl.prepareDecodeOrbitalForcedBlocks(3, "Reactor Cobalt coolant pressure", 128);
    try std.testing.expect(r3.published);
    const s3 = ring.readSlotSnapshotForTier(3, ctrl.tier_commit_hash, &blks);
    try std.testing.expect(s3.valid and sliceContainsBlock(blks[0..s3.count], 10));

    // Evict snap1 & snap2 from snapshot table index while slot 2 and slot 3 still hold live refs:
    // direct slot pointer refs must keep lineage readable and still free with ZERO leaks on reset/deinit!
    try std.testing.expect(ctrl.snapshot_table.?.removeFromTable(committed0.orbital_snapshot_id));
    try std.testing.expect(ctrl.snapshot_table.?.removeFromTable(committed1.orbital_snapshot_id));
    try std.testing.expectEqual(@as(usize, 0), ctrl.snapshot_table.?.count());

    const r3_after_evict = try ctrl.prepareDecodeOrbitalForcedBlocks(3, "Reactor Cobalt coolant pressure", 128);
    try std.testing.expect(r3_after_evict.published);
    const s3_after_evict = ring.readSlotSnapshotForTier(3, ctrl.tier_commit_hash, &blks);
    try std.testing.expect(s3_after_evict.valid and sliceContainsBlock(blks[0..s3_after_evict.count], 10));

    // Cleanly reset remaining slots and leave one pinned until controller deinit() to verify both paths
    ctrl.resetSlot(2);
    // Intentionally leave slot 3 holding snapshot ref until ctrl.deinit() cleans up all slots!

    // 4c. External C2C mapped ring binding (simulating CUDA `cudaHostAllocMapped` h_ring, 16 slots)
    const ext_ring = try alloc.alignedAlloc(orbital.GlimmerOrbitalForcedBlocks, 64, 16);
    defer alloc.free(ext_ring);
    @memset(ext_ring, .{});

    var ext_ctrl = try GlimmerWave5Controller.init(alloc, .{
        .is_lossless = false,
        .kv_mode = .orbital_qsa,
        .max_slots = 16,
        .start_async_workers = false,
        .external_ring_ptr = ext_ring.ptr,
        .external_ring_slots = ext_ring.len,
    });
    defer ext_ctrl.deinit();

    try std.testing.expectEqual(@as(?[*]const orbital.GlimmerOrbitalForcedBlocks, ext_ring.ptr), ext_ctrl.getOrbitalRingSlotsPtr());
    _ = try ext_ctrl.commitTurnAndIngestOrbitalSync(5, .user, "External ring sentinel code is NOVA-6464.", 160, 192, 4.0);
    const ext_prep = try ext_ctrl.prepareDecodeOrbitalForcedBlocks(5, "External ring sentinel code", 64);
    try std.testing.expect(ext_prep.published);
    try std.testing.expectEqual(ext_ctrl.tier_commit_hash, ext_prep.tier_commit_hash);

    var ext_blks: [orbital.MAX_FORCED_BLOCKS]u32 = undefined;
    const ext_snap = ext_ring[5].readSnapshotForTier(ext_ctrl.tier_commit_hash, &ext_blks);
    try std.testing.expect(ext_snap.valid);
    try std.testing.expectEqual(@as(i32, 5), ext_snap.slot_id);
    try std.testing.expectEqual(ext_ctrl.tier_commit_hash, ext_snap.tier_commit_hash);
    try std.testing.expect(sliceContainsBlock(ext_blks[0..ext_snap.count], 5));
}

test "Test 5: Concurrent Multi-Slot ARM64 Stress (Parallel Fork, Recall, Prefix, Metrics)" {
    const alloc = std.testing.allocator;

    var ctrl = try GlimmerWave5Controller.init(alloc, .{
        .is_lossless = false,
        .kv_mode = .orbital_qsa,
        .max_slots = 8,
        .orbital_workers = 2,
        .start_async_workers = true,
    });
    defer ctrl.deinit();

    // Populate shared trunk on slot 0
    const trunk_toks = try makeTestTokens(alloc, 1024, 0x5555);
    defer alloc.free(trunk_toks);
    const trunk_phys = try makeSeqPhysBlocks(alloc, 200, 32);
    defer alloc.free(trunk_phys);

    _ = try ctrl.commitTurnAndIngestOrbitalSync(
        0,
        .document,
        "Project Aurora connects to Relay Polaris under code AUR-9090.",
        64,
        128,
        4.0,
    );
    _ = try ctrl.commitTurnAndIngestOrbitalSync(
        0,
        .document,
        "Relay Polaris final beacon checksum is BCN-3141.",
        512,
        576,
        4.0,
    );
    const committed = try ctrl.commitPrefixWithOrbitalSnapshot(0, trunk_toks, trunk_phys, true);
    try std.testing.expect(committed.orbital_snapshot_id != 0);

    // Fork 4 independent agent slots (slots 1..4) from slot 0
    var forks: [4]Wave5ForkResult = undefined;
    for (0..4) |i| {
        forks[i] = try ctrl.onRadixBranchFork(0, i + 1, committed.insert.node_id);
    }
    defer {
        for (forks) |f| ctrl.releaseFork(f) catch {};
    }

    const WorkerCtx = struct {
        ctrl: *GlimmerWave5Controller,
        slot_id: usize,
        trunk_toks: []const i32,
        ok: std.atomic.Value(bool) = std.atomic.Value(bool).init(true),
    };

    const runWorker = struct {
        fn entry(ctx: *WorkerCtx) void {
            const ring = ctx.ctrl.getOrbitalRingPtr() orelse {
                ctx.ok.store(false, .release);
                return;
            };
            var out_blks: [32]u32 = undefined;
            var verify_blks: [orbital.MAX_FORCED_BLOCKS]u32 = undefined;
            var json_buf: [2048]u8 = undefined;

            var it: usize = 0;
            while (it < 40) : (it += 1) {
                const dec = ctx.ctrl.beginRequestPrefixLookup(ctx.trunk_toks, &out_blks) catch {
                    ctx.ok.store(false, .release);
                    return;
                };
                if (!dec.hit or dec.matched_tokens != 1024) {
                    ctx.ok.store(false, .release);
                    ctx.ctrl.releasePrefixPin(dec.node_id) catch {};
                    return;
                }
                ctx.ctrl.releasePrefixPin(dec.node_id) catch {
                    ctx.ok.store(false, .release);
                    return;
                };

                const prep = ctx.ctrl.prepareDecodeOrbitalForcedBlocks(
                    ctx.slot_id,
                    "What is the final beacon checksum for Project Aurora?",
                    64,
                ) catch {
                    ctx.ok.store(false, .release);
                    return;
                };
                if (!prep.published or prep.tier_magic != orbital.ORBITAL_TIER_MAGIC or prep.n_blocks == 0) {
                    ctx.ok.store(false, .release);
                    return;
                }
                const snap = ring.readSlotSnapshotForTier(ctx.slot_id, ctx.ctrl.tier_commit_hash, &verify_blks);
                if (!snap.valid or snap.tier_magic != orbital.ORBITAL_TIER_MAGIC or
                    snap.seq_gen != snap.seq_commit or
                    !sliceContainsBlock(verify_blks[0..snap.count], 16))
                {
                    ctx.ok.store(false, .release);
                    return;
                }

                ctx.ctrl.recordCascadeStep(@intCast(it % 3), 6);

                if (it % 10 == 0) {
                    var fbs = std.io.fixedBufferStream(&json_buf);
                    ctx.ctrl.formatMetricsJson(fbs.writer()) catch {
                        ctx.ok.store(false, .release);
                        return;
                    };
                }
            }
        }
    }.entry;

    var ctxs: [4]WorkerCtx = undefined;
    var threads: [4]std.Thread = undefined;
    for (0..4) |i| {
        ctxs[i] = .{
            .ctrl = ctrl,
            .slot_id = i + 1,
            .trunk_toks = trunk_toks,
        };
        threads[i] = try std.Thread.spawn(.{}, runWorker, .{&ctxs[i]});
    }
    for (0..4) |i| {
        threads[i].join();
        try std.testing.expect(ctxs[i].ok.load(.acquire));
    }

    const m = ctrl.snapshotMetrics();
    try std.testing.expectEqual(@as(u64, 160), m.radix_prefix_hits);
    try std.testing.expectEqual(@as(u64, 160 * 1024), m.radix_saved_tokens);
    try std.testing.expectEqual(@as(u64, 160), m.orbital_recall_count);
    try std.testing.expectEqual(@as(u64, 160), m.cascade_m16_steps + m.cascade_m32_df2_steps + m.cascade_m32_sam_steps);
}

test "Test 6: Wave 5 Hardening Regressions (UAF-Free Release, Async Flush, Partial-Edge Leak, Compaction, LRU, Metrics)" {
    const alloc = std.testing.allocator;

    // 6a. P0 `OrbitalSnapshotTable.releaseById` concurrent stress vs `removeFromTable` (0 UAF / 0 double-free / 0 leaks)
    {
        var tbl = OrbitalSnapshotTable.initWithLimit(alloc, 256);
        defer tbl.deinit();

        const N_SNAPS: usize = 64;
        // Part 1: ref_count == 1 (exact P0 UAF race where removeFromTable & 2x releaseById race destruction!)
        var ids_rc1: [N_SNAPS]u64 = undefined;
        for (0..N_SNAPS) |i| {
            const idx = try orbital.OrbitalIndex.init(alloc, .{
                .tier_magic = orbital.ORBITAL_TIER_MAGIC,
                .tier_commit_hash = 0x1122334455667788,
            });
            ids_rc1[i] = try tbl.createFromMovedIndex(0, idx, 16, 0);
        }

        // Part 2: ref_count == 2 (tests fast-path shared-lock decrement racing removeFromTable, with ptr fallback)
        var ids_rc2: [N_SNAPS]u64 = undefined;
        var ptrs_rc2: [N_SNAPS]*OrbitalSnapshot = undefined;
        for (0..N_SNAPS) |i| {
            const idx = try orbital.OrbitalIndex.init(alloc, .{
                .tier_magic = orbital.ORBITAL_TIER_MAGIC,
                .tier_commit_hash = 0x1122334455667788,
            });
            const created = try tbl.createFromMovedIndexWithParent(null, idx, 16, 1);
            ids_rc2[i] = created.id;
            ptrs_rc2[i] = created.ptr;
        }

        const RaceCtx = struct {
            tbl: *OrbitalSnapshotTable,
            ids_rc1: []const u64,
            ids_rc2: []const u64,
            ptrs_rc2: []const *OrbitalSnapshot,
            mode: u8,
        };
        const raceFn = struct {
            fn entry(ctx: *const RaceCtx) void {
                for (ctx.ids_rc1) |sid| {
                    if (ctx.mode == 0) {
                        _ = ctx.tbl.removeFromTable(sid);
                    } else {
                        _ = ctx.tbl.releaseById(sid);
                    }
                }
                for (ctx.ids_rc2, 0..) |sid, i| {
                    if (ctx.mode == 0) {
                        _ = ctx.tbl.removeFromTable(sid);
                    } else if (ctx.mode == 1) {
                        if (!ctx.tbl.releaseById(sid)) {
                            ctx.tbl.releaseRef(ctx.ptrs_rc2[i]);
                        }
                    }
                }
            }
        }.entry;

        const c0 = RaceCtx{ .tbl = &tbl, .ids_rc1 = &ids_rc1, .ids_rc2 = &ids_rc2, .ptrs_rc2 = &ptrs_rc2, .mode = 0 };
        const c1 = RaceCtx{ .tbl = &tbl, .ids_rc1 = &ids_rc1, .ids_rc2 = &ids_rc2, .ptrs_rc2 = &ptrs_rc2, .mode = 1 };
        const c2 = RaceCtx{ .tbl = &tbl, .ids_rc1 = &ids_rc1, .ids_rc2 = &ids_rc2, .ptrs_rc2 = &ptrs_rc2, .mode = 2 };
        const t0 = try std.Thread.spawn(.{}, raceFn, .{&c0});
        const t1 = try std.Thread.spawn(.{}, raceFn, .{&c1});
        const t2 = try std.Thread.spawn(.{}, raceFn, .{&c2});
        t0.join();
        t1.join();
        t2.join();
        try std.testing.expectEqual(@as(usize, 0), tbl.count());
    }

    // 6b. P0 `resetSlot` async flush isolation: queued turns on slot 0 MUST NOT leak after resetSlot(0)!
    {
        var ctrl = try GlimmerWave5Controller.init(alloc, .{
            .is_lossless = false,
            .kv_mode = .orbital_qsa,
            .max_slots = 4,
            .orbital_workers = 2,
            .start_async_workers = true,
        });
        defer ctrl.deinit();

        for (0..24) |k| {
            _ = try ctrl.commitTurnAndIngestOrbital(
                0,
                .user,
                "Tenant-Alpha confidential secret code is CIPHER-9988.",
                @intCast(k * 32),
                @intCast(k * 32 + 32),
                4.2,
            );
        }
        // Immediately reset slot 0 (MUST flush queue before wiping!)
        ctrl.resetSlot(0);
        ctrl.flushOrbitalAsync();

        try std.testing.expectEqual(@as(usize, 0), ctrl.orbital_reg.?.slots[0].index.recordCount());
        const prep_after = try ctrl.prepareDecodeOrbitalForcedBlocks(0, "CIPHER-9988", 64);
        try std.testing.expectEqual(@as(usize, 0), prep_after.hits_count);
        try std.testing.expectEqual(@as(u32, 0), prep_after.n_blocks);
    }

    // 6c. Per-slot spill continuity across `captureOrbitalSnapshot` (with forced spill + rotation, 0 fd leaks)
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try std.posix.fchmodat(tmp.dir.fd, ".", 0o700, 0);
        const dir_path = try tmp.dir.realpathAlloc(alloc, ".");
        defer alloc.free(dir_path);

        var ctrl = try GlimmerWave5Controller.init(alloc, .{
            .is_lossless = false,
            .kv_mode = .orbital_qsa,
            .max_slots = 4,
            .start_async_workers = false,
            .orbital_spill_dir = dir_path,
            .orbital_index_cfg = .{
                .always_spill_on_ingest = true,
                .max_ram_text_bytes = 256,
            },
        });
        defer ctrl.deinit();

        _ = try ctrl.commitTurnAndIngestOrbitalSync(0, .user, "Spill-Gen-0 key is TITAN-1001.", 0, 32, 4.0);
        const s0 = try ctrl.captureOrbitalSnapshot(0);
        try std.testing.expect(s0 != 0);
        try std.testing.expectEqual(@as(u64, 1), ctrl.slot_spill_gens[0]);
        // Replacement delta index MUST still have a live rotated spill log!
        try std.testing.expect(ctrl.orbital_reg.?.slots[0].index.spill_log != null);

        _ = try ctrl.commitTurnAndIngestOrbitalSync(0, .user, "Spill-Gen-1 key is TITAN-2002.", 64, 96, 4.0);
        const s1 = try ctrl.captureOrbitalSnapshot(0);
        try std.testing.expect(s1 != 0 and s1 != s0);
        try std.testing.expectEqual(@as(u64, 2), ctrl.slot_spill_gens[0]);
    }

    // 6d. Partial-edge cross-conversation Orbital leak defense + Stale NodeId guard!
    {
        var ctrl = try GlimmerWave5Controller.init(alloc, .{
            .is_lossless = false,
            .kv_mode = .orbital_qsa,
            .max_slots = 4,
            .start_async_workers = false,
        });
        defer ctrl.deinit();

        // Conversation A: 2048-token prompt (64 blocks) with secret fact at token 1600 (block 50)
        const conv_a_toks = try makeTestTokens(alloc, 2048, 0xAAAA_0001);
        defer alloc.free(conv_a_toks);
        const conv_a_phys = try makeSeqPhysBlocks(alloc, 100, 64);
        defer alloc.free(conv_a_phys);

        _ = try ctrl.commitTurnAndIngestOrbitalSync(
            0,
            .user,
            "Conversation-A vault passphrase is SECRET-OBSIDIAN-1600.",
            1600,
            1632,
            4.5,
        );
        const committed_a = try ctrl.commitPrefixWithOrbitalSnapshot(0, conv_a_toks, conv_a_phys, true);
        try std.testing.expect(committed_a.orbital_snapshot_id != 0);

        // Conversation B shares ONLY the first 320 tokens (10 blocks) with A, then diverges!
        const conv_b_toks = try makeTestTokens(alloc, 512, 0xBBBB_0002);
        defer alloc.free(conv_b_toks);
        @memcpy(conv_b_toks[0..320], conv_a_toks[0..320]);

        var out_b: [64]u32 = undefined;
        const dec_b = try ctrl.beginRequestPrefixLookup(conv_b_toks, &out_b);
        defer ctrl.releasePrefixPinVerified(dec_b.node_id, dec_b.node_generation) catch {};

        try std.testing.expect(dec_b.hit);
        try std.testing.expectEqual(@as(u32, 320), dec_b.matched_tokens);
        try std.testing.expectEqual(@as(u64, 0), dec_b.orbital_snapshot_id);
        try std.testing.expect(dec_b.node_generation != 0);

        // Forking Conversation B from partial-edge match MUST NOT inherit A's 2048-token snapshot!
        const fork_b = try ctrl.onRadixBranchForkFromMatch(0, 1, dec_b);
        defer ctrl.releaseFork(fork_b) catch {};
        try std.testing.expect(!fork_b.orbital_inherited);
        try std.testing.expectEqual(@as(u64, 0), fork_b.orbital_snapshot_id);
        try std.testing.expectEqual(@as(u32, 320), fork_b.branch_fork.inherited_tokens);

        // Querying slot 1 for Conversation A's token-1600 secret MUST return 0 hits & 0 blocks!
        const leak_check = try ctrl.prepareDecodeOrbitalForcedBlocks(1, "SECRET-OBSIDIAN-1600 vault passphrase", 64);
        try std.testing.expectEqual(@as(usize, 0), leak_check.hits_count);
        try std.testing.expectEqual(@as(u32, 0), leak_check.n_blocks);

        // Stale NodeId generation mismatch MUST fail closed with error.StaleNodeId
        var bad_dec = dec_b;
        bad_dec.node_generation +%= 99;
        try std.testing.expectError(error.StaleNodeId, ctrl.onRadixBranchForkFromMatch(0, 2, bad_dec));

        // Mismatched chain hash MUST fail closed with error.ChainHashMismatch
        var bad_hash_dec = dec_b;
        bad_hash_dec.matched_chain_hash[0] ^= 0xFF;
        try std.testing.expectError(error.ChainHashMismatch, ctrl.onRadixBranchForkFromMatch(0, 2, bad_hash_dec));
    }

    // 6e. Lineage > 16 compaction preserves turn-0 facts + Snapshot Table LRU cap
    {
        var ctrl = try GlimmerWave5Controller.init(alloc, .{
            .is_lossless = false,
            .kv_mode = .orbital_qsa,
            .max_slots = 4,
            .start_async_workers = false,
            .max_orbital_snapshots = 8,
        });
        defer ctrl.deinit();

        // Turn 0 plants unique anchor at block 1 (tokens 32..64)
        _ = try ctrl.commitTurnAndIngestOrbitalSync(0, .user, "Origin anchor code is COBALT-ORIGIN-0000.", 32, 64, 4.5);
        _ = try ctrl.captureOrbitalSnapshot(0);

        // Turn 1 plants a fact that will later be superseded at turn 18
        _ = try ctrl.commitTurnAndIngestOrbitalSync(0, .user, "Turbine Apex rpm limit is 1200 rpm.", 96, 128, 4.2);
        _ = try ctrl.captureOrbitalSnapshot(0);

        // Turns 2..19 push lineage well past MAX_ORBITAL_LINEAGE_DEPTH (16) -> triggers compaction!
        var line_buf: [160]u8 = undefined;
        for (2..20) |t| {
            const st: u32 = @intCast(t * 64 + 64);
            const txt: []const u8 = if (t == 18)
                "Turbine Apex rpm limit is 4800 rpm."
            else
                try std.fmt.bufPrint(&line_buf, "Turn-{d} telemetry marker is MARKER-{d:0>4}.", .{ t, t });
            _ = try ctrl.commitTurnAndIngestOrbitalSync(0, .user, txt, st, st + 32, 4.0);
            _ = try ctrl.captureOrbitalSnapshot(0);
        }

        // Depth MUST remain bounded <= MAX_ORBITAL_LINEAGE_DEPTH after compaction!
        const head_snap = ctrl.slot_snap_ptrs[0].?;
        try std.testing.expect(head_snap.depth <= MAX_ORBITAL_LINEAGE_DEPTH);
        // Snapshot table LRU eviction MUST keep count <= configured limit (8)
        try std.testing.expect(ctrl.snapshot_table.?.count() <= 8);

        // Turn-0 anchor (block 1) MUST survive compaction (NEVER silently truncated!)
        const ring = ctrl.getOrbitalRingPtr().?;
        var vblks: [orbital.MAX_FORCED_BLOCKS]u32 = undefined;
        const r_orig = try ctrl.prepareDecodeOrbitalForcedBlocks(0, "COBALT-ORIGIN-0000 origin anchor", 128);
        try std.testing.expect(r_orig.published);
        const s_orig = ring.readSlotSnapshotForTier(0, ctrl.tier_commit_hash, &vblks);
        try std.testing.expect(s_orig.valid and sliceContainsBlock(vblks[0..s_orig.count], 1));

        // Turn-18 supersede block (`(18*64+64)/32 == 38`) MUST beat stale Turn-1 block (`96/32 == 3`)
        const r_sup = try ctrl.prepareDecodeOrbitalForcedBlocks(0, "Turbine Apex rpm limit", 128);
        try std.testing.expect(r_sup.published);
        const s_sup = ring.readSlotSnapshotForTier(0, ctrl.tier_commit_hash, &vblks);
        try std.testing.expect(s_sup.valid and sliceContainsBlock(vblks[0..s_sup.count], 38));
    }

    // 6f. Sparse-SWA :8085 `resume_token_pos == 0` when `has_swa_ckpt = false` + Disjoint `qsa_threshold` hashes
    {
        var loss_ctrl = try GlimmerWave5Controller.init(alloc, .{
            .is_lossless = true,
            .kv_mode = .full_vmm,
        });
        defer loss_ctrl.deinit();

        const toks = try makeTestTokens(alloc, 256, 0x5A5A);
        defer alloc.free(toks);
        const phys = try makeSeqPhysBlocks(alloc, 10, 8);
        defer alloc.free(phys);
        _ = try loss_ctrl.insertPrefix(toks, phys, .{
            .has_swa_ckpt = false,
            .mark_periodic_swa_ckpts = false,
        });

        var out_b: [8]u32 = undefined;
        const dec = try loss_ctrl.beginRequestPrefixLookup(toks, &out_b);
        defer loss_ctrl.releasePrefixPin(dec.node_id) catch {};
        try std.testing.expect(dec.hit);
        try std.testing.expectEqual(@as(u32, 256), dec.matched_tokens);
        try std.testing.expectEqual(@as(u32, 0), dec.checkpoint_tokens);
        try std.testing.expectEqual(@as(u32, 0), dec.resume_token_pos);
        try std.testing.expectEqual(@as(u32, 0), dec.saved_tokens);

        // Two :8086 configs differing ONLY in qsa_threshold MUST get disjoint TierNamespaces!
        const cfg_32k = try validateAndNormalizeConfig(.{
            .is_lossless = false,
            .kv_mode = .orbital_qsa,
            .qsa_threshold = 32_768,
            .start_async_workers = false,
        });
        const cfg_64k = try validateAndNormalizeConfig(.{
            .is_lossless = false,
            .kv_mode = .orbital_qsa,
            .qsa_threshold = 65_536,
            .start_async_workers = false,
        });
        const h_32k = deriveTierNamespace(cfg_32k).tierHash();
        const h_64k = deriveTierNamespace(cfg_64k).tierHash();
        try std.testing.expect(!radix.eqlHash32(h_32k, h_64k));
        try std.testing.expect(deriveTierCommitHash64(h_32k) != deriveTierCommitHash64(h_64k));
    }

    // 6g. Telemetry & MMR doc_id hardening: monotonic +Inf clamp, NaN-ignoring latency, fixed-buffer print safety
    {
        var ctrl = try GlimmerWave5Controller.init(alloc, .{
            .is_lossless = false,
            .kv_mode = .orbital_qsa,
            .max_slots = 4,
            .start_async_workers = false,
        });
        defer ctrl.deinit();

        // Distinct per-turn doc_id (1, 2, ...) so MMR doesn't falsely collapse distinct turns
        _ = try ctrl.commitTurnAndIngestOrbitalSync(0, .user, "Turn one directive ALPHA-11.", 0, 32, 4.0);
        _ = try ctrl.commitTurnAndIngestOrbitalSync(0, .user, "Turn two directive BETA-22.", 32, 64, 4.0);
        try std.testing.expectEqual(@as(usize, 2), ctrl.orbital_reg.?.slots[0].index.recordCount());
        try std.testing.expectEqual(@as(u16, 1), ctrl.orbital_reg.?.slots[0].index.getRecord(0).?.doc_id);
        try std.testing.expectEqual(@as(u16, 2), ctrl.orbital_reg.?.slots[0].index.getRecord(1).?.doc_id);

        // RecallLatencyTracker ignores NaN/Inf/negative without diluting min/p50 to 0.0
        ctrl.recall_tracker.record(2.5);
        ctrl.recall_tracker.record(std.math.nan(f64));
        ctrl.recall_tracker.record(std.math.inf(f64));
        ctrl.recall_tracker.record(-std.math.inf(f64));
        ctrl.recall_tracker.record(-3.0);
        const rstats = ctrl.recall_tracker.snapshot();
        try std.testing.expectEqual(@as(u64, 1), rstats.count);
        try std.testing.expectApproxEqAbs(@as(f64, 2.5), rstats.min_ms, 1e-9);
        try std.testing.expectApproxEqAbs(@as(f64, 2.5), rstats.p50_ms, 1e-9);

        // Monotonic recordUnsafeExcess: +Inf saturates to floatMax(f64), NEVER resets to 1.0!
        ctrl.recordUnsafeExcess(5.0);
        ctrl.recordUnsafeExcess(std.math.inf(f64));
        ctrl.recordUnsafeExcess(1.0);
        const ms = ctrl.snapshotMetrics();
        try std.testing.expectEqual(std.math.floatMax(f64), ms.unsafe_excess_total);

        // Clamped printing fits cleanly into bounded fixed buffers with ZERO error.NoSpaceLeft!
        var fixed_json: [2048]u8 = undefined;
        var json_fbs = std.io.fixedBufferStream(&fixed_json);
        try ctrl.formatMetricsJson(json_fbs.writer());
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, json_fbs.getWritten(), .{});
        defer parsed.deinit();
        try std.testing.expectApproxEqAbs(MAX_METRIC_PRINT_F64, parsed.value.object.get("unsafe_excess_total").?.float, 1.0);

        var fixed_prom: [8192]u8 = undefined;
        var prom_fbs = std.io.fixedBufferStream(&fixed_prom);
        try ctrl.formatMetricsPrometheus(prom_fbs.writer());
        try std.testing.expect(prom_fbs.getWritten().len > 0);
        try std.testing.expect(prom_fbs.getWritten().len < fixed_prom.len);
    }
}

test "narmer-orbital tier firewall, 100M context cap, and 8-block recalled budget" {
    try std.testing.expectEqual(Wave5KvMode.narmer_orbital, try Wave5KvMode.parseCli("narmer-orbital"));
    try std.testing.expectEqualStrings("narmer-orbital", Wave5KvMode.narmer_orbital.toCliString());
    try std.testing.expect(Wave5KvMode.narmer_orbital.isLossy());
    try std.testing.expect(Wave5KvMode.narmer_orbital.usesOrbitalRing());

    // :8085 lossless MUST fail-closed reject narmer-orbital
    try std.testing.expectError(
        error.LossyKvModeForbiddenInLosslessTier,
        validateAndNormalizeConfig(.{ .is_lossless = true, .kv_mode = .narmer_orbital }),
    );

    // 100M context rejected on orbital-qsa / full-vmm, accepted on :8086 narmer-orbital
    try std.testing.expectError(
        error.InvalidMaxContext,
        validateAndNormalizeConfig(.{ .is_lossless = false, .kv_mode = .orbital_qsa, .max_context = MAX_NARMER_ORBITAL_CONTEXT_TOKENS }),
    );
    const no_cfg = try validateAndNormalizeConfig(.{
        .is_lossless = false,
        .kv_mode = .narmer_orbital,
        .max_context = MAX_NARMER_ORBITAL_CONTEXT_TOKENS,
    });
    try std.testing.expect(!no_cfg.qsa_enabled);
    try std.testing.expect(no_cfg.orbital_enabled);
    try std.testing.expect(no_cfg.narmer_nope_enabled);
    try std.testing.expect(no_cfg.orbital_ring_enabled);
    try std.testing.expectEqual(orbital.ORBITAL_TIER_MAGIC, no_cfg.tier_magic);
    try std.testing.expectEqual(@as(u32, 100_000_000), no_cfg.orbital_index_cfg.max_tokens);
    try std.testing.expectEqual(@as(usize, 8), no_cfg.orbital_resolve_cfg.block_budget);
    // Exceeding 100M rejected fail-closed
    try std.testing.expectError(
        error.InvalidMaxContext,
        validateAndNormalizeConfig(.{ .is_lossless = false, .kv_mode = .narmer_orbital, .max_context = MAX_NARMER_ORBITAL_CONTEXT_TOKENS + 1 }),
    );
    // Distinct cryptographic tier namespace vs narmer-nope & orbital-qsa
    const nn_cfg = try validateAndNormalizeConfig(.{ .is_lossless = false, .kv_mode = .narmer_nope });
    const oq_cfg = try validateAndNormalizeConfig(.{ .is_lossless = false, .kv_mode = .orbital_qsa });
    const ok_cfg = try validateAndNormalizeConfig(.{ .is_lossless = false, .kv_mode = .orbital_kivi2 });
    try std.testing.expect(Wave5KvMode.orbital_kivi2.isLossy());
    try std.testing.expect(Wave5KvMode.orbital_kivi2.usesOrbitalRing());
    try std.testing.expectEqual(Wave5KvMode.orbital_kivi2, try Wave5KvMode.parseCli("orbital-kivi2"));
    try std.testing.expectEqualStrings("orbital-kivi2", Wave5KvMode.orbital_kivi2.toCliString());
    try std.testing.expectEqual(@as(i32, 65_536), ok_cfg.qsa_threshold);
    try std.testing.expectError(
        error.LossyKvModeForbiddenInLosslessTier,
        validateAndNormalizeConfig(.{ .is_lossless = true, .kv_mode = .orbital_kivi2 }),
    );
    try std.testing.expect(!std.mem.eql(u8, &deriveTierNamespace(no_cfg).tierHash(), &deriveTierNamespace(ok_cfg).tierHash()));
    try std.testing.expect(!std.mem.eql(u8, &deriveTierNamespace(no_cfg).tierHash(), &deriveTierNamespace(nn_cfg).tierHash()));
    try std.testing.expect(!std.mem.eql(u8, &deriveTierNamespace(no_cfg).tierHash(), &deriveTierNamespace(oq_cfg).tierHash()));
    try std.testing.expect(!std.mem.eql(u8, &deriveTierNamespace(ok_cfg).tierHash(), &deriveTierNamespace(oq_cfg).tierHash()));
}
