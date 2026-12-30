// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_orbital_qsa.zig — Wave 5-OrbitalGrace: Grace 20-Core Coherent Orbital
// Memory + Exact KV Block-Pointer Retriever for 2M-4M Context on Muse Glimmer 1.5
// (DGX Spark GB10 NVLink-C2C, :8086 Superluminal / --kv-mode orbital-qsa ONLY;
// NEVER enabled on :8085 strict 0.0 KL lossless)
// =============================================================================
// Architecture:
//   Instead of re-prefilling retrieved text through all 52 layers on GPU
//   (60-990 ms stall) or collapsing KV into lossy centroids, Grace ARM64
//   maintains an Orbital Memory index mapping every admitted statement directly
//   to its exact [start_tok, end_tok] -> QSA L1 block span [blk_lo, blk_hi]
//   (blk_size = 32) resident in VMM / NVMe O_DIRECT NVFP4 KV.
//
//   On each turn, Grace executes hybrid retrieval in < 2 ms (0% GPU stall,
//   0 B GPU VRAM):
//     1. Streaming statement segmentation + NLL surprisal & factual write gate
//     2. Entity / code-identifier extraction + (entity, attr) supersede chains
//     3. O(1)-memory Space-Saving heavy-hitter sketch for BM25 IDF dampening
//     4. Contiguous chunked posting arena + 2-hop entity/supersede graph walk
//     5. Optional L2-normalized dense slab with @Vector(8, f32) 4-row unrolled
//        NEON SIMD dot-product + single/multi-query RRF + document-centered MMR
//     6. Exact QSA L1 block resolver (sorted, deduped, clamped to [0, max_l1_blk))
//     7. 64B-aligned C2C coherent seqlock handoff (`GlimmerOrbitalForcedBlocks`,
//        tier_magic = 0x4F524253 "ORBS") with ARM64 `dmb ishst` / release store
//     8. Bounded RAM text arena + append-only `ORB1` disk spill log with CRC32
//     9. Multi-threaded Grace per-slot registry (`OrbitalSlotRegistry`, <= 32)
// =============================================================================

const std = @import("std");
const builtin_mod = @import("builtin");
pub const mflash_io = @import("glimmer_mflash_io.zig");

extern "c" fn geteuid() std.posix.uid_t;

fn currentEuid() std.posix.uid_t {
    if (builtin_mod.os.tag == .linux) return std.os.linux.geteuid();
    return geteuid();
}

/// Optional external (e.g. CUDA C-ABI GlimmerNvmeKvPager) callbacks for cold 2 MiB
/// NVFP4 KV slab spill/recall when the hot GPU slab budget fills under `orbital-qsa`.
pub const KvSlabHooks = struct {
    ctx: ?*anyopaque = null,
    spill_slab: ?*const fn (ctx: ?*anyopaque, slot_id: i32, slab_idx: u32) callconv(.c) bool = null,
    load_slab: ?*const fn (ctx: ?*anyopaque, slot_id: i32, slab_idx: u32) callconv(.c) bool = null,
};

pub const KvSlabStats = struct {
    spills: u64 = 0,
    loads: u64 = 0,
    hot_hits: u64 = 0,
    crc_errors: u64 = 0,
    spill_failures: u64 = 0,
};

// =============================================================================
// 1. Architecture Constants & ARM64 / NVLink-C2C Memory Ordering Primitives
// =============================================================================

pub const QSA_BLK_SIZE: u32 = 32;
pub const MAX_4M_TOKENS: u32 = 4_194_304;
pub const MAX_4M_BLOCKS: u32 = MAX_4M_TOKENS / QSA_BLK_SIZE; // 131,072
pub const MAX_100M_TOKENS: u32 = 100_000_000;
pub const MAX_100M_BLOCKS: u32 = MAX_100M_TOKENS / QSA_BLK_SIZE; // 3,125,000 exact!
pub const MAX_FORCED_BLOCKS: usize = 128;
pub const MAX_SLOTS: usize = 64; // Matches kQsa4MMaxSlots = 64 in strata_glimmer_qsa_4m.cuh
pub const NO_SUPERSEDE: u32 = 0xFFFF_FFFF;

/// Strictly Superluminal (:8086 / --kv-mode orbital-qsa) tier magic ("ORBS").
/// GPU kernel MUST verify tier_magic == ORBITAL_TIER_MAGIC and refuse on :8085!
pub const ORBITAL_TIER_MAGIC: u32 = 0x4F524253;

/// Default non-zero 64-bit :8086 tier commit hash fallback for standalone tests.
/// Production Wave 5 controllers MUST supply the Blake3-derived canonical hash.
pub const DEFAULT_TIER_COMMIT_HASH: u64 = 0x4F52_4253_8086_0001;

/// Append-only ORB1 spill log magic bytes, 32-byte tier+slot-bound file header,
/// and 72-byte slot-bound frame header.
pub const ORB1_MAGIC_BYTES: [4]u8 = .{ 'O', 'R', 'B', '1' };
pub const ORB1_FRAME_MAGIC: u32 = 0x3142_524F; // "ORB1" LE
pub const ORB1_VERSION: u32 = 1;
pub const ORB1_FILE_HEADER_SIZE: usize = 32;
pub const ORB1_FRAME_HEADER_SIZE: usize = 72;
pub const MAX_SINGLE_RECORD_TEXT_BYTES: usize = 64 * 1024;
pub const DEFAULT_MAX_REPLAY_RECORDS: usize = 100_000;
pub const DEFAULT_MAX_REPLAY_BYTES: usize = 64 * 1024 * 1024;

pub const MAX_ENTITIES_PER_RECORD: usize = 16;
pub const MAX_FACT_KEYS_PER_RECORD: usize = 8;
pub const MAX_TERMS_PER_RECORD: usize = 192;
pub const MAX_QUERY_TERMS: usize = 192;
pub const MAX_QUERY_ENTITIES: usize = 64;
pub const MAX_SUPERSEDE_HOPS: usize = 256;
pub const MAX_SEQLOCK_WRITE_SPINS: usize = 100_000;

/// Module-level atomic barrier target for non-ARM64 hosts (NEVER stack-local!).
var non_arm64_fence_guard: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);

/// ARM64 Outer-Shareable store-store release barrier (`dmb oshst` on aarch64) so ALL
/// payload writes complete globally across NVLink-C2C BEFORE the release-published
/// even `seq_gen` becomes visible to Blackwell GPU `ld.acquire.sys`.
pub inline fn storeReleaseFence() void {
    if (comptime builtin_mod.cpu.arch == .aarch64 or builtin_mod.cpu.arch == .aarch64_be) {
        asm volatile ("dmb oshst" ::: "memory");
    } else {
        _ = non_arm64_fence_guard.rmw(.Xchg, 0, .seq_cst);
    }
}

/// ARM64 Outer-Shareable load-load/load-store acquire fence (`dmb oshld` on aarch64)
/// so seqlock payload loads NEVER reorder past the trailing `seq_gen` verification load
/// across NVLink-C2C against Blackwell GPU system-scope atomics.
pub inline fn acquireLoadFence() void {
    if (comptime builtin_mod.cpu.arch == .aarch64 or builtin_mod.cpu.arch == .aarch64_be) {
        asm volatile ("dmb oshld" ::: "memory");
    } else {
        _ = non_arm64_fence_guard.rmw(.Xchg, 0, .seq_cst);
    }
}

/// 6-cycle Cortex-X925 avalanche mixer matching `glimmer_grace_spec.zig`.
pub inline fn splitmix64(x_in: u64) u64 {
    var x = x_in +% 0x9E37_79B9_7F4A_7C15;
    x = (x ^ (x >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    x = (x ^ (x >> 27)) *% 0x94D0_49BB_1331_11EB;
    return x ^ (x >> 31);
}

pub inline fn hashBytesLower64(bytes: []const u8) u64 {
    var h: u64 = 0xcbf2_9ce4_8422_2325;
    for (bytes) |c| {
        const lc: u8 = if (c >= 'A' and c <= 'Z') c + 32 else c;
        h ^= @as(u64, lc);
        h *%= 0x0000_0100_0000_01b3;
    }
    const mixed = splitmix64(h);
    return if (mixed == 0) 1 else mixed;
}

/// Normalizes ASCII case and collapses runs of whitespace to a single space while hashing.
pub fn hashNormalizedPhrase64(bytes: []const u8) u64 {
    var h: u64 = 0xcbf2_9ce4_8422_2325;
    var in_ws = true;
    var any = false;
    for (bytes) |raw| {
        const is_ws = (raw == ' ' or raw == '\t' or raw == '\n' or raw == '\r');
        if (is_ws) {
            if (!in_ws) {
                in_ws = true;
            }
            continue;
        }
        if (in_ws and any) {
            h ^= @as(u64, ' ');
            h *%= 0x0000_0100_0000_01b3;
        }
        in_ws = false;
        any = true;
        const lc: u8 = if (raw >= 'A' and raw <= 'Z') raw + 32 else raw;
        h ^= @as(u64, lc);
        h *%= 0x0000_0100_0000_01b3;
    }
    if (!any) return 0;
    const mixed = splitmix64(h);
    return if (mixed == 0) 1 else mixed;
}

pub inline fn hashPair64(a: u64, b: u64) u64 {
    const mixed = splitmix64(a ^ (splitmix64(b) +% 0x9E37_79B9_7F4A_7C15));
    return if (mixed == 0) 1 else mixed;
}

pub inline fn tokToL1Blk(tok: u32) u32 {
    return tok / QSA_BLK_SIZE;
}

// =============================================================================
// 2. C2C Coherent Handoff Struct (`GlimmerOrbitalForcedBlocks`, 64B aligned)
//    Byte-for-byte wire compatible with `strata_glimmer_qsa_4m.cuh:246-366`
// =============================================================================

pub const ForcedBlocksSnapshot = struct {
    valid: bool = false,
    seq_gen: u32 = 0,
    seq_commit: u32 = 0,
    tier_magic: u32 = 0,
    count: u32 = 0,
    tier_commit_hash: u64 = 0,
    slot_id: i32 = 0,
    query_pos: i32 = -1,
    checksum_xor: u32 = 0,
    flags: u32 = 0,
    max_l1_blk_hint: u32 = 0,
};

pub inline fn rotl32(x: u32, r: u32) u32 {
    const s: u5 = @truncate(r);
    return std.math.rotl(u32, x, s);
}

/// Synchronized order-sensitive metadata seed covering `max_l1_blk_hint`, `reserved[0..5]`,
/// and non-symmetric `h_lo`/`h_hi` rotations (bit-for-bit match with `strata_glimmer_qsa_4m.cuh`).
pub inline fn computeOrbitalMetaXor(
    tier_magic: u32,
    tier_commit_hash: u64,
    slot_id: i32,
    count: u32,
    query_pos: i32,
    flags: u32,
    max_l1_blk_hint: u32,
    reserved: [5]u32,
) u32 {
    const h_lo: u32 = @truncate(tier_commit_hash);
    const h_hi: u32 = @truncate(tier_commit_hash >> 32);
    var ck: u32 = 0x9E37_79B9;
    ck ^= tier_magic;
    ck ^= rotl32(h_lo, 7) ^ rotl32(h_hi, 19);
    ck ^= rotl32(@as(u32, @bitCast(slot_id)), 11) ^ (count *% @as(u32, 0x85EB_CA6B));
    ck ^= rotl32(@as(u32, @bitCast(query_pos)), 17) ^ rotl32(flags, 23);
    ck ^= rotl32(max_l1_blk_hint, 29);
    for (reserved, 0..) |rv, k| {
        ck ^= rotl32(rv, @as(u32, @intCast(k * 5 + 3)));
    }
    return ck;
}

/// Synchronized non-linear, position-dependent block mix (bit-for-bit match with `strata_glimmer_qsa_4m.cuh`).
pub inline fn orbitalBlkMix(blk_id: u32, idx: u32) u32 {
    const mixed = (blk_id *% @as(u32, 0x27D4_EB2D)) +% ((idx +% 1) *% @as(u32, 0x1656_67B1));
    return rotl32(mixed, (idx *% 7 +% 5) & 31);
}

pub const PublishOutcome = struct {
    seq_gen: u32 = 0,
    count: u32 = 0,
};

/// 64-byte-aligned C/CUDA ABI compatible C2C coherent forced QSA L1 block list.
/// Exact byte-for-byte mirror of `glimmer_qsa4m::GlimmerOrbitalForcedBlocks`
/// (`strata_glimmer_qsa_4m.cuh:246-266`). Total size = 576 bytes (9 cache lines).
/// Write path uses dual-counter u32 CAS odd/even seqlock (`seq_gen` + `seq_commit`)
/// + ARM64 `dmb oshst` + `.release` stores so Blackwell GPU `ld.acquire.sys` NEVER
/// observes a torn block list.
pub const GlimmerOrbitalForcedBlocks = extern struct {
    // Cache line 0 (bytes 0..63): Lock-free seqlock + tier isolation + integrity
    seq_gen: u32 align(64) = 0, // [0]  Even non-zero = published; odd = CPU writer active (torn)
    seq_commit: u32 = 0, // [4]  Must equal seq_gen after payload read
    tier_magic: u32 = 0, // [8]  Must equal ORBITAL_TIER_MAGIC (0x4F524253, "ORBS")
    count: u32 = 0, // [12] Number of valid L1 block IDs in blk_ids[0..count-1] (0..128)
    tier_commit_hash: u64 = 0, // [16] 64-bit :8086 tier commit hash (non-zero, exact match)
    slot_id: i32 = 0, // [24] Target KV slot ID (must match active slot)
    query_pos: i32 = -1, // [28] Informational logical query pos (-1 = wildcard)
    checksum_xor: u32 = 0, // [32] Order-sensitive integrity checksum over meta + blk_ids
    flags: u32 = 0, // [36] Reserved flags (1 = active publish, 0 = clear)
    max_l1_blk_hint: u32 = 0, // [40] Optional n_l1_blks snapshot from Grace CPU
    reserved: [5]u32 = [_]u32{0} ** 5, // [44..63] Pad header to exact 64B cache line

    // Cache lines 1..8 (bytes 64..575): Up to 128 exact u32 L1 block IDs (512B)
    blk_ids: [MAX_FORCED_BLOCKS]u32 = [_]u32{0} ** MAX_FORCED_BLOCKS,

    const SeqlockTicket = struct { odd: u32, even: u32 };

    /// Exact synchronized order-sensitive checksum matching `strata_glimmer_qsa_4m.cuh`.
    pub fn computeChecksumXor(
        tier_magic: u32,
        tier_commit_hash: u64,
        slot_id: i32,
        query_pos: i32,
        flags: u32,
        max_l1_blk_hint: u32,
        reserved: [5]u32,
        blk_ids: []const u32,
    ) u32 {
        const cnt: u32 = @intCast(blk_ids.len);
        var ck = computeOrbitalMetaXor(
            tier_magic,
            tier_commit_hash,
            slot_id,
            cnt,
            query_pos,
            flags,
            max_l1_blk_hint,
            reserved,
        );
        for (blk_ids, 0..) |b, i| {
            ck ^= orbitalBlkMix(b, @intCast(i));
        }
        return ck;
    }

    /// Defensively sorts, deduplicates, clamps strictly to [0, max_l1_blk), and
    /// caps to <= MAX_FORCED_BLOCKS (128).
    pub fn sanitizeBlocks(
        in_blocks: []const u32,
        max_l1_blk: u32,
        out_blocks: *[MAX_FORCED_BLOCKS]u32,
    ) u32 {
        if (max_l1_blk == 0 or in_blocks.len == 0) return 0;

        var tmp: [MAX_FORCED_BLOCKS * 2]u32 = undefined;
        var cnt: usize = 0;

        // First gather in-bounds blocks. If caller passed > 256, preserve earliest
        // high-priority blocks while still enforcing strict invariants.
        for (in_blocks) |b| {
            if (b >= max_l1_blk) continue;
            if (cnt < tmp.len) {
                tmp[cnt] = b;
                cnt += 1;
            } else {
                // Deduplicate in-place to make room if possible
                std.sort.pdq(u32, tmp[0..cnt], {}, std.sort.asc(u32));
                cnt = dedupSorted(tmp[0..cnt]);
                if (cnt >= MAX_FORCED_BLOCKS) break;
                tmp[cnt] = b;
                cnt += 1;
            }
        }
        if (cnt == 0) return 0;

        std.sort.pdq(u32, tmp[0..cnt], {}, std.sort.asc(u32));
        const uniq = dedupSorted(tmp[0..cnt]);
        const final_n = @min(uniq, MAX_FORCED_BLOCKS);
        @memcpy(out_blocks[0..final_n], tmp[0..final_n]);
        return @intCast(final_n);
    }

    fn dedupSorted(slice: []u32) usize {
        if (slice.len <= 1) return slice.len;
        var w: usize = 1;
        for (slice[1..]) |v| {
            if (v != slice[w - 1]) {
                slice[w] = v;
                w += 1;
            }
        }
        return w;
    }

    fn tryAcquireSeqlockWrite(self: *GlimmerOrbitalForcedBlocks) ?SeqlockTicket {
        var cas_tries: usize = 0;
        while (cas_tries < 64) : (cas_tries += 1) {
            const prev = @atomicLoad(u32, &self.seq_gen, .acquire);
            if ((prev & 1) != 0) return null;
            var odd = prev +% 1;
            var even = prev +% 2;
            if (even == 0) {
                odd = 1;
                even = 2;
            }
            if (@cmpxchgWeak(u32, &self.seq_gen, prev, odd, .acq_rel, .acquire) == null) {
                return .{ .odd = odd, .even = even };
            }
        }
        return null;
    }

    /// Bounded seqlock writer acquire: never spins indefinitely if `seq_gen` is left odd
    /// by a crashed writer or external memory corruption.
    fn acquireSeqlockWrite(self: *GlimmerOrbitalForcedBlocks) ?SeqlockTicket {
        var spins: usize = 0;
        while (spins < MAX_SEQLOCK_WRITE_SPINS) : (spins += 1) {
            if (self.tryAcquireSeqlockWrite()) |t| return t;
            std.atomic.spinLoopHint();
        }
        return null;
    }

    /// Full wire-contract ARM64/NVLink-C2C dual-counter seqlock publish matching
    /// `glimmer_qsa4m::host_publish_orbital_forced`, returning both `seq_gen` and
    /// sanitized published `count` (returns `.{ .seq_gen = 0, .count = 0 }` fail-closed
    /// on invalid tier/slot/flags or stuck odd seqlock).
    pub fn publishExWithCount(
        self: *GlimmerOrbitalForcedBlocks,
        slot_id: i32,
        tier_commit_hash: u64,
        in_blocks: []const u32,
        max_l1_blk_hint: u32,
        query_pos: i32,
        flags: u32,
        tier_magic: u32,
    ) PublishOutcome {
        // Fail-closed parameter validation
        if (tier_magic != ORBITAL_TIER_MAGIC) return .{};
        if (tier_commit_hash == 0) return .{};
        if (slot_id < 0 or slot_id >= @as(i32, @intCast(MAX_SLOTS))) return .{};
        if (flags > 1) return .{};

        var clean: [MAX_FORCED_BLOCKS]u32 = [_]u32{0} ** MAX_FORCED_BLOCKS;
        const n = sanitizeBlocks(in_blocks, max_l1_blk_hint, &clean);
        if (n > 0 and flags != 1) return .{};

        const zero_resv = [_]u32{0} ** 5;
        const csum = computeChecksumXor(
            tier_magic,
            tier_commit_hash,
            slot_id,
            query_pos,
            flags,
            max_l1_blk_hint,
            zero_resv,
            clean[0..n],
        );

        // Step 1: Bounded CAS claim even -> odd seq_gen (.acq_rel + outer-shareable fence)
        const ticket = self.acquireSeqlockWrite() orelse return .{};
        storeReleaseFence();

        // Step 2: Atomic monotonic payload writes + full tail zeroing of blk_ids[n..128]
        @atomicStore(u32, &self.tier_magic, tier_magic, .monotonic);
        @atomicStore(u32, &self.count, n, .monotonic);
        @atomicStore(u64, &self.tier_commit_hash, tier_commit_hash, .monotonic);
        @atomicStore(i32, &self.slot_id, slot_id, .monotonic);
        @atomicStore(i32, &self.query_pos, query_pos, .monotonic);
        @atomicStore(u32, &self.flags, flags, .monotonic);
        @atomicStore(u32, &self.max_l1_blk_hint, max_l1_blk_hint, .monotonic);
        for (0..5) |r| {
            @atomicStore(u32, &self.reserved[r], 0, .monotonic);
        }
        for (0..n) |i| {
            @atomicStore(u32, &self.blk_ids[i], clean[i], .monotonic);
        }
        for (n..MAX_FORCED_BLOCKS) |i| {
            @atomicStore(u32, &self.blk_ids[i], 0, .monotonic);
        }
        @atomicStore(u32, &self.checksum_xor, csum, .monotonic);

        // Step 3: Explicit ARM64 `dmb oshst` + release store of seq_commit, then `dmb oshst` BEFORE seq_gen
        storeReleaseFence();
        @atomicStore(u32, &self.seq_commit, ticket.even, .release);
        storeReleaseFence();
        @atomicStore(u32, &self.seq_gen, ticket.even, .release);
        return .{ .seq_gen = ticket.even, .count = n };
    }

    pub fn publishEx(
        self: *GlimmerOrbitalForcedBlocks,
        slot_id: i32,
        tier_commit_hash: u64,
        in_blocks: []const u32,
        max_l1_blk_hint: u32,
        query_pos: i32,
        flags: u32,
        tier_magic: u32,
    ) u32 {
        return self.publishExWithCount(
            slot_id,
            tier_commit_hash,
            in_blocks,
            max_l1_blk_hint,
            query_pos,
            flags,
            tier_magic,
        ).seq_gen;
    }

    /// Standard Superluminal (:8086) publish helper (`query_pos = -1` wildcard, `flags = 1`).
    pub fn publish(
        self: *GlimmerOrbitalForcedBlocks,
        slot_id: i32,
        tier_commit_hash: u64,
        in_blocks: []const u32,
        max_l1_blk_hint: u32,
    ) u32 {
        return self.publishEx(slot_id, tier_commit_hash, in_blocks, max_l1_blk_hint, -1, 1, ORBITAL_TIER_MAGIC);
    }

    /// Seqlock-protected clear matching `glimmer_qsa4m::host_clear_orbital_forced`
    /// (`count = 0`, `query_pos = -1`, `max_l1_blk_hint = 0`, `flags = 0`).
    pub fn clear(self: *GlimmerOrbitalForcedBlocks, slot_id: i32, tier_commit_hash: u64) u32 {
        return self.publishEx(slot_id, tier_commit_hash, &.{}, 0, -1, 0, ORBITAL_TIER_MAGIC);
    }

    /// Lock-free tear-free reader mirroring GPU `ld.acquire.sys` + `dmb oshld` +
    /// dual-counter (`seq_commit == seq_gen`) + order-sensitive checksum verification.
    /// Fail-closed: `expected_tier_commit_hash` MUST be non-zero!
    pub fn readSnapshotForTier(
        self: *const GlimmerOrbitalForcedBlocks,
        expected_tier_commit_hash: u64,
        out_blocks: *[MAX_FORCED_BLOCKS]u32,
    ) ForcedBlocksSnapshot {
        if (expected_tier_commit_hash == 0) return .{};

        const s1 = @atomicLoad(u32, &self.seq_gen, .acquire);
        if (s1 == 0 or (s1 & 1) != 0) return .{};

        const magic = @atomicLoad(u32, &self.tier_magic, .monotonic);
        const cnt = @atomicLoad(u32, &self.count, .monotonic);
        const thash = @atomicLoad(u64, &self.tier_commit_hash, .monotonic);
        const sid = @atomicLoad(i32, &self.slot_id, .monotonic);
        const qpos = @atomicLoad(i32, &self.query_pos, .monotonic);
        const csum = @atomicLoad(u32, &self.checksum_xor, .monotonic);
        const flg = @atomicLoad(u32, &self.flags, .monotonic);
        const max_blk = @atomicLoad(u32, &self.max_l1_blk_hint, .monotonic);
        var resv: [5]u32 = undefined;
        for (0..5) |r| {
            resv[r] = @atomicLoad(u32, &self.reserved[r], .monotonic);
        }

        if (cnt > MAX_FORCED_BLOCKS) return .{};
        for (0..cnt) |i| {
            out_blocks[i] = @atomicLoad(u32, &self.blk_ids[i], .monotonic);
        }

        // Ensure all payload loads complete architecturally before trailing dual-counter check
        acquireLoadFence();
        const s_commit = @atomicLoad(u32, &self.seq_commit, .acquire);
        const s2 = @atomicLoad(u32, &self.seq_gen, .acquire);
        if (s_commit != s1 or s2 != s1) return .{};
        if (magic != ORBITAL_TIER_MAGIC) return .{};
        if (thash == 0 or thash != expected_tier_commit_hash) return .{};
        if (sid < 0 or sid >= @as(i32, @intCast(MAX_SLOTS))) return .{};
        if (flg > 1) return .{};
        if (cnt > 0 and flg != 1) return .{};
        if (cnt > 0 and max_blk == 0) return .{};
        for (resv) |rv| {
            if (rv != 0) return .{};
        }

        const expected_csum = computeChecksumXor(
            magic,
            thash,
            sid,
            qpos,
            flg,
            max_blk,
            resv,
            out_blocks[0..cnt],
        );
        if (expected_csum != csum) return .{};

        // Verify strict ascending sort + dedup + [0, max_l1_blk_hint) bounds invariant
        for (0..cnt) |i| {
            if (max_blk > 0 and out_blocks[i] >= max_blk) return .{};
            if (i > 0 and out_blocks[i] <= out_blocks[i - 1]) return .{};
        }

        return .{
            .valid = true,
            .seq_gen = s1,
            .seq_commit = s_commit,
            .tier_magic = magic,
            .count = cnt,
            .tier_commit_hash = thash,
            .slot_id = sid,
            .query_pos = qpos,
            .checksum_xor = csum,
            .flags = flg,
            .max_l1_blk_hint = max_blk,
        };
    }

    /// Untiered reads are fail-closed; callers MUST use `readSnapshotForTier(expected_hash, ...)`.
    pub fn readSnapshot(
        self: *const GlimmerOrbitalForcedBlocks,
        out_blocks: *[MAX_FORCED_BLOCKS]u32,
    ) ForcedBlocksSnapshot {
        return self.readSnapshotForTier(0, out_blocks);
    }
};

/// 64-slot C2C coherent forced-block ring (64 * 576 = 36,864 bytes, 64B aligned),
/// matching `kQsa4MMaxSlots = 64` in `strata_glimmer_qsa_4m.cuh`.
pub const GlimmerOrbitalForcedRing = extern struct {
    slots: [MAX_SLOTS]GlimmerOrbitalForcedBlocks align(64) = [_]GlimmerOrbitalForcedBlocks{.{}} ** MAX_SLOTS,

    pub fn publishSlotEx(
        self: *GlimmerOrbitalForcedRing,
        slot_id: usize,
        tier_commit_hash: u64,
        blocks: []const u32,
        max_l1_blk_hint: u32,
        query_pos: i32,
    ) u32 {
        if (slot_id >= MAX_SLOTS) return 0;
        return self.slots[slot_id].publishEx(
            @intCast(slot_id),
            tier_commit_hash,
            blocks,
            max_l1_blk_hint,
            query_pos,
            1,
            ORBITAL_TIER_MAGIC,
        );
    }

    pub fn publishSlot(
        self: *GlimmerOrbitalForcedRing,
        slot_id: usize,
        tier_commit_hash: u64,
        blocks: []const u32,
        max_l1_blk_hint: u32,
    ) u32 {
        return self.publishSlotEx(slot_id, tier_commit_hash, blocks, max_l1_blk_hint, -1);
    }

    pub fn clearSlot(self: *GlimmerOrbitalForcedRing, slot_id: usize, tier_commit_hash: u64) u32 {
        if (slot_id >= MAX_SLOTS) return 0;
        return self.slots[slot_id].clear(@intCast(slot_id), tier_commit_hash);
    }

    pub fn readSlotSnapshot(
        self: *const GlimmerOrbitalForcedRing,
        slot_id: usize,
        out_blocks: *[MAX_FORCED_BLOCKS]u32,
    ) ForcedBlocksSnapshot {
        if (slot_id >= MAX_SLOTS) return .{};
        return self.slots[slot_id].readSnapshot(out_blocks);
    }

    pub fn readSlotSnapshotForTier(
        self: *const GlimmerOrbitalForcedRing,
        slot_id: usize,
        expected_tier_commit_hash: u64,
        out_blocks: *[MAX_FORCED_BLOCKS]u32,
    ) ForcedBlocksSnapshot {
        if (slot_id >= MAX_SLOTS) return .{};
        const snap = self.slots[slot_id].readSnapshotForTier(expected_tier_commit_hash, out_blocks);
        if (!snap.valid or snap.slot_id != @as(i32, @intCast(slot_id))) return .{};
        return snap;
    }
};

// Compile-time C/CUDA ABI layout guarantees matching `strata_glimmer_qsa_4m.cuh:246-266`
comptime {
    std.debug.assert(@alignOf(GlimmerOrbitalForcedBlocks) == 64);
    std.debug.assert(@sizeOf(GlimmerOrbitalForcedBlocks) == 576);
    std.debug.assert(@sizeOf(GlimmerOrbitalForcedBlocks) % 64 == 0);
    std.debug.assert(@offsetOf(GlimmerOrbitalForcedBlocks, "seq_gen") == 0);
    std.debug.assert(@offsetOf(GlimmerOrbitalForcedBlocks, "seq_commit") == 4);
    std.debug.assert(@offsetOf(GlimmerOrbitalForcedBlocks, "tier_magic") == 8);
    std.debug.assert(@offsetOf(GlimmerOrbitalForcedBlocks, "count") == 12);
    std.debug.assert(@offsetOf(GlimmerOrbitalForcedBlocks, "tier_commit_hash") == 16);
    std.debug.assert(@offsetOf(GlimmerOrbitalForcedBlocks, "slot_id") == 24);
    std.debug.assert(@offsetOf(GlimmerOrbitalForcedBlocks, "query_pos") == 28);
    std.debug.assert(@offsetOf(GlimmerOrbitalForcedBlocks, "checksum_xor") == 32);
    std.debug.assert(@offsetOf(GlimmerOrbitalForcedBlocks, "flags") == 36);
    std.debug.assert(@offsetOf(GlimmerOrbitalForcedBlocks, "max_l1_blk_hint") == 40);
    std.debug.assert(@offsetOf(GlimmerOrbitalForcedBlocks, "reserved") == 44);
    std.debug.assert(@offsetOf(GlimmerOrbitalForcedBlocks, "blk_ids") == 64);
    std.debug.assert(@alignOf(GlimmerOrbitalForcedRing) == 64);
    std.debug.assert(@sizeOf(GlimmerOrbitalForcedRing) == MAX_SLOTS * 576);
}

// =============================================================================
// 3. Data Model (`RecordRole`, `OrbitalRecord`)
// =============================================================================

pub const RecordRole = enum(u8) {
    user = 0,
    assistant = 1,
    tool = 2,
    document = 3,
};

pub const RecordFlags = struct {
    pub const NONE: u8 = 0;
    pub const HAS_NUMERIC_OR_CODE: u8 = 1 << 0;
    pub const HAS_ASSIGNMENT: u8 = 1 << 1;
    pub const HAS_UPDATE_CUE: u8 = 1 << 2;
    pub const SPILLED_TO_DISK: u8 = 1 << 3;
    pub const HAS_FACT_KEY: u8 = 1 << 4;
    pub const PINNED: u8 = 1 << 5;
    pub const TOMBSTONED: u8 = 1 << 6;
    pub const OWNER_VERIFIED: u8 = 1 << 7;
};

pub const OrbitalRecord = struct {
    record_id: u32,
    role: RecordRole,
    flags: u8 = 0,
    doc_id: u16 = 0,
    turn_id: u32,
    start_tok: u32,
    end_tok: u32,
    blk_lo: u32,
    blk_hi: u32,
    prev_ctx_blk_lo: u32,
    surprisal_nll: f32,
    superseded_by: u32 = NO_SUPERSEDE,
    entity_hash_lo: u64 = 0,
    entity_hash_hi: u64 = 0,
    text_offset: u64 = 0,
    text_len: u32 = 0,
    term_count: u16 = 0,
    ent_len: u16 = 0,
    ent_pool_start: u32 = 0,
    fact_key_len: u8 = 0,
    fact_key_pool_start: u32 = 0,
    spill_file_offset: u64 = 0,
};

// =============================================================================
// 4. Streaming Statement Segmenter
// =============================================================================

pub const SegmentedSpan = struct {
    byte_start: usize,
    byte_end: usize,
    start_tok: u32,
    end_tok: u32,
    blk_lo: u32,
    blk_hi: u32,
    prev_ctx_blk_lo: u32,
};

pub const SegmenterConfig = struct {
    min_segment_bytes: usize = 6,
    max_segment_bytes: usize = 2048,
    prev_ctx_blocks: u32 = 1,
    /// Hard upper bound on `StreamingSegmenter.buf` to prevent O(N^2) CPU / memory DoS
    /// on unclosed code fences, unclosed JSON objects, or whitespace-free input.
    max_streaming_buf_bytes: usize = 64 * 1024,
    /// Logical context ceiling (4M default for orbital-qsa; 100M for narmer-orbital).
    max_tokens: u32 = MAX_4M_TOKENS,
};

fn isAbbreviationBeforeDot(text: []const u8, dot_idx: usize) bool {
    if (dot_idx == 0) return false;
    var start = dot_idx;
    while (start > 0 and std.ascii.isAlphabetic(text[start - 1])) : (start -= 1) {}
    const word = text[start..dot_idx];
    if (word.len == 0) return false;
    // Single initial letter like "J." or "e.g."
    if (word.len == 1) return true;
    const abbrevs = [_][]const u8{
        "dr",  "mr", "ms", "mrs", "prof", "sr",  "jr",  "st",   "vs",   "etc",
        "fig", "eq", "no", "vol", "rev",  "inc", "ltd", "corp", "dept", "approx",
    };
    var buf: [12]u8 = undefined;
    if (word.len > buf.len) return false;
    for (word, 0..) |c, i| buf[i] = std.ascii.toLower(c);
    const low = buf[0..word.len];
    for (abbrevs) |a| {
        if (std.mem.eql(u8, low, a)) return true;
    }
    return false;
}

fn byteToTok(
    byte_pos: usize,
    total_bytes: usize,
    turn_start_tok: u32,
    turn_end_tok: u32,
    token_byte_offsets: ?[]const u32,
    is_end: bool,
) u32 {
    if (turn_end_tok <= turn_start_tok) return turn_start_tok;
    if (token_byte_offsets) |offs| {
        if (offs.len > 0) {
            const target: u32 = @intCast(@min(byte_pos, std.math.maxInt(u32)));
            var lo: usize = 0;
            var hi: usize = offs.len;
            if (is_end) {
                // Lower bound: first token starting at or after exclusive end byte.
                while (lo < hi) {
                    const mid = lo + (hi - lo) / 2;
                    if (offs[mid] < target) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
            } else {
                // Upper bound minus 1: token containing start byte `target`.
                while (lo < hi) {
                    const mid = lo + (hi - lo) / 2;
                    if (offs[mid] <= target) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                if (lo > 0) lo -= 1;
            }
            const rel: u32 = @intCast(@min(lo, @as(usize, turn_end_tok - turn_start_tok)));
            return turn_start_tok + rel;
        }
    }
    if (total_bytes == 0) return turn_start_tok;
    const span_toks: u128 = @as(u128, turn_end_tok - turn_start_tok);
    const clamped_b: u128 = @min(@as(u128, byte_pos), @as(u128, total_bytes));
    const rel_u128 = (clamped_b * span_toks) / @as(u128, total_bytes);
    const rel: u32 = @intCast(@min(rel_u128, span_toks));
    return turn_start_tok + rel;
}

fn trimSpanBounds(text: []const u8, start_in: usize, end_in: usize) ?struct { s: usize, e: usize } {
    var s = start_in;
    var e = end_in;
    while (s < e and std.ascii.isWhitespace(text[s])) : (s += 1) {}
    while (e > s and std.ascii.isWhitespace(text[e - 1])) : (e -= 1) {}
    if (s >= e) return null;
    return .{ .s = s, .e = e };
}

fn isLineStartFence(text: []const u8, i: usize) bool {
    if (i + 2 >= text.len or text[i] != '`' or text[i + 1] != '`' or text[i + 2] != '`') return false;
    var j = i;
    while (j > 0) {
        j -= 1;
        const ch = text[j];
        if (ch == '\n' or ch == '\r') return true;
        if (ch != ' ' and ch != '\t') return false;
    }
    return true;
}

fn isBareClosingFence(text: []const u8, i: usize) bool {
    var j = i + 3;
    while (j < text.len) : (j += 1) {
        const ch = text[j];
        if (ch == '\n' or ch == '\r') return true;
        if (ch != ' ' and ch != '\t') return false;
    }
    return true;
}

fn isJsonObjectStart(text: []const u8, i: usize) bool {
    if (i >= text.len or text[i] != '{') return false;
    if (i > 0) {
        const prev = text[i - 1];
        const valid_prev = (prev == '\n' or prev == '\r' or prev == ' ' or prev == '\t' or
            prev == ',' or prev == ':' or prev == '[');
        if (!valid_prev) return false;
    }
    var j = i + 1;
    var steps: usize = 0;
    while (j < text.len and steps < 32) : ({
        j += 1;
        steps += 1;
    }) {
        const ch = text[j];
        if (ch == ' ' or ch == '\t' or ch == '\n' or ch == '\r') continue;
        return ch == '"';
    }
    return false;
}

/// Segments a turn or document on sentence, newline, line-start fenced code-block,
/// and top-level JSON object boundaries while tracking exact `[start_tok, end_tok]`
/// and preceding context QSA block spans.
pub fn segmentText(
    allocator: std.mem.Allocator,
    text: []const u8,
    turn_start_tok: u32,
    turn_end_tok: u32,
    token_byte_offsets: ?[]const u32,
    cfg: SegmenterConfig,
) !std.ArrayList(SegmentedSpan) {
    var out = std.ArrayList(SegmentedSpan).init(allocator);
    errdefer out.deinit();
    if (text.len == 0) return out;

    var seg_start: usize = 0;
    var i: usize = 0;
    var in_code_fence = false;
    var fence_auto_reset = false;
    var json_depth: i32 = 0;
    var in_json_string = false;
    var escape_next = false;
    var prev_blk_lo: u32 = tokToL1Blk(turn_start_tok);
    var have_prev = false;

    const emitSegment = struct {
        fn call(
            list: *std.ArrayList(SegmentedSpan),
            src: []const u8,
            raw_s: usize,
            raw_e: usize,
            t_start: u32,
            t_end: u32,
            tok_offs: ?[]const u32,
            scfg: SegmenterConfig,
            p_blk: *u32,
            has_p: *bool,
        ) !void {
            const trimmed = trimSpanBounds(src, raw_s, raw_e) orelse return;
            const st = byteToTok(trimmed.s, src.len, t_start, t_end, tok_offs, false);
            var et = byteToTok(trimmed.e, src.len, t_start, t_end, tok_offs, true);
            if (et <= st) et = @min(t_end, st +| 1);
            const blk_lo = tokToL1Blk(st);
            const last_tok = if (et > st) et - 1 else st;
            const blk_hi = @max(blk_lo, tokToL1Blk(last_tok));
            const turn_min_blk = tokToL1Blk(t_start);
            const ctx_lo: u32 = if (has_p.*)
                @max(turn_min_blk, @min(p_blk.*, blk_lo -| scfg.prev_ctx_blocks))
            else
                @max(turn_min_blk, blk_lo -| scfg.prev_ctx_blocks);

            try list.append(.{
                .byte_start = trimmed.s,
                .byte_end = trimmed.e,
                .start_tok = st,
                .end_tok = et,
                .blk_lo = blk_lo,
                .blk_hi = blk_hi,
                .prev_ctx_blk_lo = ctx_lo,
            });
            p_blk.* = blk_lo;
            has_p.* = true;
        }
    }.call;

    const fence_cap: usize = @max(cfg.max_segment_bytes, 64);
    const hard_seg_cap: usize = fence_cap *| 2;
    const json_cap: usize = @min(fence_cap, 1024);

    while (i < text.len) {
        const c = text[i];

        // Detect line-start markdown fenced code blocks (ignores mid-line comments/literals)
        if (json_depth == 0 and isLineStartFence(text, i)) {
            if (!in_code_fence) {
                if (fence_auto_reset and isBareClosingFence(text, i)) {
                    // Consume the orphaned closing fence of an earlier capped code block
                    // without opening a phantom fence over subsequent prose.
                    fence_auto_reset = false;
                    if (i > seg_start) {
                        try emitSegment(&out, text, seg_start, i, turn_start_tok, turn_end_tok, token_byte_offsets, cfg, &prev_blk_lo, &have_prev);
                    }
                    i += 3;
                    seg_start = i;
                    continue;
                }
                fence_auto_reset = false;
                if (i > seg_start) {
                    try emitSegment(&out, text, seg_start, i, turn_start_tok, turn_end_tok, token_byte_offsets, cfg, &prev_blk_lo, &have_prev);
                }
                seg_start = i;
                in_code_fence = true;
                i += 3;
                continue;
            } else {
                in_code_fence = false;
                fence_auto_reset = false;
                i += 3;
                try emitSegment(&out, text, seg_start, i, turn_start_tok, turn_end_tok, token_byte_offsets, cfg, &prev_blk_lo, &have_prev);
                seg_start = i;
                continue;
            }
        }

        if (in_code_fence) {
            if ((i - seg_start >= fence_cap and c == '\n') or (i - seg_start >= hard_seg_cap)) {
                const emit_end = if (c == '\n') i else i + 1;
                try emitSegment(&out, text, seg_start, emit_end, turn_start_tok, turn_end_tok, token_byte_offsets, cfg, &prev_blk_lo, &have_prev);
                seg_start = i + 1;
                // Auto-reset after hitting cap so an unclosed fence can NEVER swallow a 1M prompt.
                in_code_fence = false;
                fence_auto_reset = true;
            }
            i += 1;
            continue;
        }

        // Clear auto-reset once normal non-fence prose is encountered so a later real
        // bare opening fence (```) is not mistaken for an orphaned closing fence.
        if (fence_auto_reset and !std.ascii.isWhitespace(c)) {
            fence_auto_reset = false;
        }

        // JSON object boundary tracking (strictly `<= 1024 B` and only for real `{"...` objects)
        if (json_depth > 0) {
            if (i - seg_start >= json_cap) {
                try emitSegment(&out, text, seg_start, i, turn_start_tok, turn_end_tok, token_byte_offsets, cfg, &prev_blk_lo, &have_prev);
                json_depth = 0;
                in_json_string = false;
                escape_next = false;
                if (c == '\n') {
                    seg_start = i + 1;
                    i += 1;
                } else {
                    seg_start = i;
                }
                continue;
            }
            if (escape_next) {
                escape_next = false;
                i += 1;
                continue;
            }
            if (in_json_string) {
                if (c == '\\') {
                    escape_next = true;
                } else if (c == '"') {
                    in_json_string = false;
                }
                i += 1;
                continue;
            }
            if (c == '"') {
                in_json_string = true;
            } else if (c == '{') {
                json_depth += 1;
            } else if (c == '}') {
                json_depth -= 1;
                if (json_depth == 0) {
                    try emitSegment(&out, text, seg_start, i + 1, turn_start_tok, turn_end_tok, token_byte_offsets, cfg, &prev_blk_lo, &have_prev);
                    seg_start = i + 1;
                }
            }
            i += 1;
            continue;
        }

        if (c == '{' and isJsonObjectStart(text, i)) {
            if (i > seg_start) {
                try emitSegment(&out, text, seg_start, i, turn_start_tok, turn_end_tok, token_byte_offsets, cfg, &prev_blk_lo, &have_prev);
            }
            seg_start = i;
            json_depth = 1;
            in_json_string = false;
            escape_next = false;
            i += 1;
            continue;
        }

        // Newline boundary
        if (c == '\n') {
            if (i > seg_start) {
                try emitSegment(&out, text, seg_start, i, turn_start_tok, turn_end_tok, token_byte_offsets, cfg, &prev_blk_lo, &have_prev);
            }
            seg_start = i + 1;
            i += 1;
            continue;
        }

        // Sentence boundary (. ! ?) followed by whitespace or EOF
        if (c == '.' or c == '!' or c == '?') {
            const next_is_boundary = (i + 1 == text.len) or std.ascii.isWhitespace(text[i + 1]);
            const prev_is_digit = (i > 0 and std.ascii.isDigit(text[i - 1]));
            const next_is_digit = (i + 1 < text.len and std.ascii.isDigit(text[i + 1]));
            const is_decimal = (c == '.' and prev_is_digit and next_is_digit);
            const is_abbrev = (c == '.' and isAbbreviationBeforeDot(text, i));
            const seg_len = (i + 1) - seg_start;

            if (next_is_boundary and !is_decimal and !is_abbrev and seg_len >= cfg.min_segment_bytes) {
                try emitSegment(&out, text, seg_start, i + 1, turn_start_tok, turn_end_tok, token_byte_offsets, cfg, &prev_blk_lo, &have_prev);
                seg_start = i + 1;
                i += 1;
                continue;
            }
        }

        // Hard segment length cap on whitespace (or forced split at 2x cap on whitespace-free input)
        if ((i - seg_start >= cfg.max_segment_bytes and std.ascii.isWhitespace(c)) or
            (i - seg_start >= hard_seg_cap))
        {
            const emit_end = if (std.ascii.isWhitespace(c)) i else i + 1;
            try emitSegment(&out, text, seg_start, emit_end, turn_start_tok, turn_end_tok, token_byte_offsets, cfg, &prev_blk_lo, &have_prev);
            seg_start = i + 1;
        }

        i += 1;
    }

    if (seg_start < text.len) {
        try emitSegment(&out, text, seg_start, text.len, turn_start_tok, turn_end_tok, token_byte_offsets, cfg, &prev_blk_lo, &have_prev);
    }

    return out;
}

/// Stateful streaming segmenter for incremental token/chunk ingestion.
pub const StreamingSegmenter = struct {
    allocator: std.mem.Allocator,
    cfg: SegmenterConfig,
    buf: std.ArrayList(u8),
    buf_start_tok: u32 = 0,
    cursor_tok: u32 = 0,
    prev_ctx_blk_lo: u32 = 0,
    has_prev: bool = false,

    pub const EmittedStatement = struct {
        text: []u8,
        start_tok: u32,
        end_tok: u32,
        blk_lo: u32,
        blk_hi: u32,
        prev_ctx_blk_lo: u32,
    };

    pub fn init(allocator: std.mem.Allocator, cfg: SegmenterConfig, initial_tok: u32) StreamingSegmenter {
        return .{
            .allocator = allocator,
            .cfg = cfg,
            .buf = std.ArrayList(u8).init(allocator),
            .buf_start_tok = initial_tok,
            .cursor_tok = initial_tok,
            .prev_ctx_blk_lo = tokToL1Blk(initial_tok),
        };
    }

    pub fn deinit(self: *StreamingSegmenter) void {
        self.buf.deinit();
    }

    pub fn feedChunk(
        self: *StreamingSegmenter,
        chunk: []const u8,
        chunk_tok_count: u32,
        out: *std.ArrayList(EmittedStatement),
    ) !void {
        const cap_bytes = @max(self.cfg.max_streaming_buf_bytes, @max(self.cfg.max_segment_bytes, 256));
        const max_tok = if (self.cfg.max_tokens > 0) self.cfg.max_tokens else MAX_4M_TOKENS;
        if (chunk.len == 0) {
            self.cursor_tok = @min(max_tok, self.cursor_tok +| chunk_tok_count);
            return;
        }

        // Process oversized chunks in bounded slices so `self.buf` NEVER exceeds `cap_bytes`
        // (prevents O(N^2) CPU and unbounded memory DoS on unclosed fences/JSON/run-on input).
        var pos: usize = 0;
        var toks_left: u32 = chunk_tok_count;
        while (pos < chunk.len) {
            if (self.buf.items.len >= cap_bytes) {
                try self.flush(out);
            }
            const avail = cap_bytes - self.buf.items.len;
            const take = @min(avail, chunk.len - pos);
            const slice_toks: u32 = if (pos + take >= chunk.len)
                toks_left
            else
                @intCast(@min(
                    (@as(u128, toks_left) * @as(u128, take)) / @as(u128, chunk.len - pos),
                    @as(u128, toks_left),
                ));
            toks_left -= slice_toks;

            if (self.buf.items.len == 0) {
                self.buf_start_tok = self.cursor_tok;
            }
            try self.buf.appendSlice(chunk[pos .. pos + take]);
            self.cursor_tok = @min(max_tok, self.cursor_tok +| slice_toks);
            pos += take;

            // Only emit complete statements before the trailing unfinished fragment
            var spans = try segmentText(self.allocator, self.buf.items, self.buf_start_tok, self.cursor_tok, null, self.cfg);
            defer spans.deinit();

            if (spans.items.len <= 1) {
                if (self.buf.items.len >= cap_bytes) {
                    try self.flush(out);
                }
                continue;
            }
            const n_ready = spans.items.len - 1;
            var consumed_end: usize = 0;
            var next_start_tok: u32 = self.buf_start_tok;

            for (spans.items[0..n_ready]) |sp| {
                const copy = try self.allocator.dupe(u8, self.buf.items[sp.byte_start..sp.byte_end]);
                errdefer self.allocator.free(copy);
                const ctx_lo = if (self.has_prev) @min(self.prev_ctx_blk_lo, sp.blk_lo) else sp.prev_ctx_blk_lo;
                try out.append(.{
                    .text = copy,
                    .start_tok = sp.start_tok,
                    .end_tok = sp.end_tok,
                    .blk_lo = sp.blk_lo,
                    .blk_hi = sp.blk_hi,
                    .prev_ctx_blk_lo = ctx_lo,
                });
                self.prev_ctx_blk_lo = sp.blk_lo;
                self.has_prev = true;
                consumed_end = sp.byte_end;
                next_start_tok = sp.end_tok;
            }

            // Compact remaining tail bytes in buffer
            const rem = self.buf.items.len - consumed_end;
            if (rem > 0) {
                std.mem.copyForwards(u8, self.buf.items[0..rem], self.buf.items[consumed_end..]);
            }
            self.buf.shrinkRetainingCapacity(rem);
            self.buf_start_tok = next_start_tok;
        }
    }

    pub fn flush(self: *StreamingSegmenter, out: *std.ArrayList(EmittedStatement)) !void {
        if (self.buf.items.len == 0) return;
        var spans = try segmentText(self.allocator, self.buf.items, self.buf_start_tok, self.cursor_tok, null, self.cfg);
        defer spans.deinit();

        for (spans.items) |sp| {
            const copy = try self.allocator.dupe(u8, self.buf.items[sp.byte_start..sp.byte_end]);
            errdefer self.allocator.free(copy);
            const ctx_lo = if (self.has_prev) @min(self.prev_ctx_blk_lo, sp.blk_lo) else sp.prev_ctx_blk_lo;
            try out.append(.{
                .text = copy,
                .start_tok = sp.start_tok,
                .end_tok = sp.end_tok,
                .blk_lo = sp.blk_lo,
                .blk_hi = sp.blk_hi,
                .prev_ctx_blk_lo = ctx_lo,
            });
            self.prev_ctx_blk_lo = sp.blk_lo;
            self.has_prev = true;
        }
        self.buf.clearRetainingCapacity();
        self.buf_start_tok = self.cursor_tok;
    }
};

// =============================================================================
// 5. Entity / Identifier Extractor, Fact-Key Parser & NLL Factual Write Gate
// =============================================================================

pub const WriteGateConfig = struct {
    min_surprisal_nll: f32 = 2.5,
    min_char_len: usize = 8,
    always_admit_tool: bool = true,
    bypass_gate: bool = false,
    /// Clean-room intrinsic byte-entropy & bigram-innovation band-pass write gate.
    /// Regime 1 (< min_salience_bpb): low-entropy repetitive filler -> reject.
    /// Regime 2 ([min_salience_bpb, max_salience_bpb] + innovation): structured text in ANY language -> admit.
    /// Regime 3 (> max_salience_bpb or random base64/hex flood): anti-DoS shed -> reject.
    enable_intrinsic_salience: bool = true,
    min_salience_bpb: f32 = 3.1,
    max_salience_bpb: f32 = 5.5,
    min_salience_bigram_innovation: f32 = 0.30,
    min_salience_bytes: usize = 20,
};

pub const ExtractedFacts = struct {
    entity_hashes: [MAX_ENTITIES_PER_RECORD]u64 = [_]u64{0} ** MAX_ENTITIES_PER_RECORD,
    n_entities: usize = 0,
    fact_key_hashes: [MAX_FACT_KEYS_PER_RECORD]u64 = [_]u64{0} ** MAX_FACT_KEYS_PER_RECORD,
    n_fact_keys: usize = 0,
    flags: u8 = 0,

    pub fn addEntity(self: *ExtractedFacts, h: u64) void {
        if (h == 0 or self.n_entities >= MAX_ENTITIES_PER_RECORD) return;
        for (self.entity_hashes[0..self.n_entities]) |existing| {
            if (existing == h) return;
        }
        self.entity_hashes[self.n_entities] = h;
        self.n_entities += 1;
    }

    pub fn addFactKey(self: *ExtractedFacts, h: u64) void {
        if (h == 0 or self.n_fact_keys >= MAX_FACT_KEYS_PER_RECORD) return;
        for (self.fact_key_hashes[0..self.n_fact_keys]) |existing| {
            if (existing == h) return;
        }
        self.fact_key_hashes[self.n_fact_keys] = h;
        self.n_fact_keys += 1;
    }
};

fn isStopWordLower(low: []const u8) bool {
    const stops = [_][]const u8{
        "a",       "an",      "the",    "and",    "or",    "but",    "if",    "then",  "else",  "for",   "of",
        "in",      "on",      "at",     "to",     "from",  "by",     "with",  "as",    "is",    "are",   "was",
        "were",    "be",      "been",   "being",  "it",    "its",    "this",  "that",  "these", "those", "he",
        "she",     "they",    "we",     "you",    "i",     "me",     "my",    "our",   "your",  "his",   "her",
        "their",   "what",    "which",  "who",    "whom",  "where",  "when",  "why",   "how",   "do",    "does",
        "did",     "can",     "could",  "will",   "would", "should", "may",   "might", "must",  "have",  "has",
        "had",     "not",     "no",     "yes",    "so",    "than",   "too",   "very",  "just",  "now",   "here",
        "there",   "all",     "any",    "some",   "each",  "into",   "onto",  "upon",  "about", "over",  "under",
        "between", "through", "during", "before", "after", "above",  "below", "up",    "down",  "out",   "off",
        "again",   "further", "once",
    };
    for (stops) |s| {
        if (std.mem.eql(u8, low, s)) return true;
    }
    return false;
}

fn isSentenceStarterOrCueLower(low: []const u8) bool {
    const cues = [_][]const u8{
        "the",        "this",       "that",         "these",     "those",  "update",  "updated",  "note",
        "correction", "corrected",  "final",        "notice",    "alert",  "warning", "actually", "currently",
        "previously", "however",    "remember",     "please",    "here",   "there",   "when",     "where",
        "what",       "which",      "who",          "why",       "how",    "in",      "on",       "at",
        "for",        "from",       "with",         "by",        "to",     "after",   "before",   "during",
        "since",      "while",      "although",     "because",   "if",     "then",    "also",     "next",
        "first",      "second",     "third",        "new",       "old",    "initial", "latest",   "previous",
        "status",     "log",        "record",       "entry",     "report", "event",   "summary",  "info",
        "fact",       "system",     "user",         "assistant", "tool",   "sure",    "okay",     "ok",
        "thanks",     "thank",      "yes",          "no",        "hello",  "hi",      "sounds",   "great",
        "got",        "understood", "acknowledged",
    };
    for (cues) |c| {
        if (std.mem.eql(u8, low, c)) return true;
    }
    return false;
}

fn isTitleLower(low: []const u8) bool {
    const titles = [_][]const u8{ "dr", "mr", "ms", "mrs", "prof", "capt", "gen", "lt", "sgt" };
    for (titles) |t| {
        if (std.mem.eql(u8, low, t)) return true;
    }
    return false;
}

fn containsUpdateCueLower(text: []const u8) bool {
    // Fast case-insensitive scan for update/correction/refactor keywords
    const cues = [_][]const u8{
        "updated",      "changed",      "moved",       "relocated",    "replaced",     "actually",
        "correction",   "deprecated",   "superseded",  "instead of",   "migrated",     "is now",
        "set to",       "switched to",  "reassigned",  "final notice", "revised",      "override",
        "overrides",    "overridden",   "now leads",   "now uses",     "now set",      "now runs",
        "now active",   "effective ",   "refactored",  "patched",      "bumped",       "rotated",
        "amended",      "no longer",    "replaced by", "new value",    "latest value", "cutover",
        "change order", "reconfigured",
    };
    var low_buf: [512]u8 = undefined;
    const n = @min(text.len, low_buf.len);
    for (text[0..n], 0..) |c, i| low_buf[i] = std.ascii.toLower(c);
    const low = low_buf[0..n];
    for (cues) |cue| {
        if (std.mem.indexOf(u8, low, cue) != null) return true;
    }
    return false;
}

fn isFillerPhrase(text: []const u8) bool {
    const trimmed = std.mem.trim(u8, text, " \t\r\n.!?,;:");
    if (trimmed.len == 0) return true;
    var low_buf: [128]u8 = undefined;
    if (trimmed.len > low_buf.len) return false;
    for (trimmed, 0..) |c, i| low_buf[i] = std.ascii.toLower(c);
    const low = low_buf[0..trimmed.len];
    const fillers = [_][]const u8{
        "ok",          "okay",    "okay thanks",  "ok thanks",  "thanks",                         "thank you",
        "sounds good", "got it",  "sure",         "understood", "no problem",                     "you're welcome",
        "great",       "awesome", "cool",         "alright",    "fine",                           "sure thing",
        "will do",     "on it",   "let me check", "one moment", "sure let me check that for you", "hello",
        "hi",          "hey",     "bye",          "goodbye",    "acknowledged",                   "roger",
        "copy that",
    };
    for (fillers) |f| {
        if (std.mem.eql(u8, low, f)) return true;
    }
    return false;
}

fn stripDiscoursePrefix(text: []const u8) []const u8 {
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (std.mem.indexOfScalar(u8, trimmed, ':')) |colon| {
        if (colon > 0 and colon <= 24) {
            const prefix = std.mem.trim(u8, trimmed[0..colon], " \t");
            // Check if prefix consists purely of discourse cue words (e.g. "Update", "Final notice", "Correction")
            var all_cue = true;
            var it = std.mem.tokenizeAny(u8, prefix, " \t");
            var word_cnt: usize = 0;
            while (it.next()) |w| {
                word_cnt += 1;
                var lb: [24]u8 = undefined;
                if (w.len > lb.len) {
                    all_cue = false;
                    break;
                }
                for (w, 0..) |ch, idx| lb[idx] = std.ascii.toLower(ch);
                if (!isSentenceStarterOrCueLower(lb[0..w.len])) {
                    all_cue = false;
                    break;
                }
            }
            if (all_cue and word_cnt > 0 and colon + 1 < trimmed.len) {
                return std.mem.trimLeft(u8, trimmed[colon + 1 ..], " \t");
            }
        }
    }
    return trimmed;
}

const WordTok = struct {
    raw: []const u8,
    start: usize,
    end: usize,
};

fn isCodeOrSpecialToken(tok: []const u8) bool {
    if (tok.len < 2) return false;
    var has_digit = false;
    var has_upper = false;
    var has_lower = false;
    var has_underscore = false;
    var has_hyphen = false;
    var has_dot = false;
    var internal_upper = false;

    for (tok, 0..) |c, i| {
        if (std.ascii.isDigit(c)) has_digit = true;
        if (std.ascii.isUpper(c)) {
            has_upper = true;
            if (i > 0 and has_lower) internal_upper = true;
        }
        if (std.ascii.isLower(c)) has_lower = true;
        if (c == '_') has_underscore = true;
        if (c == '-') has_hyphen = true;
        if (c == '.') has_dot = true;
    }

    // 0x hex literal
    if (tok.len >= 3 and tok[0] == '0' and (tok[1] == 'x' or tok[1] == 'X')) return true;
    // snake_case / UPPER_SNAKE
    if (has_underscore and (has_lower or has_upper or has_digit)) return true;
    // camelCase / PascalCase with internal upper
    if (internal_upper) return true;
    // Dotted identifier like config.timeout_ms (not trailing sentence period)
    if (has_dot and !std.ascii.isDigit(tok[0]) and tok[tok.len - 1] != '.') return true;
    // Code/ID/CVE/UUID token with digits + letters/hyphens (e.g. VORTEX-8841, CVE-2025-68700, 550e8400-e29b)
    if (has_digit and (has_hyphen or has_upper or has_lower)) return true;
    // Pure numeric value (port, metric, year, count)
    if (has_digit and !has_lower and !has_upper) return true;
    return false;
}

fn trimPunct(tok: []const u8) []const u8 {
    return std.mem.trim(u8, tok, ".,;:!?()[]{}\"'`<>");
}

fn isPossessive(tok: []const u8) bool {
    return tok.len >= 3 and tok[tok.len - 2] == '\'' and (tok[tok.len - 1] == 's' or tok[tok.len - 1] == 'S');
}

fn stripPossessive(tok: []const u8) []const u8 {
    if (isPossessive(tok)) return tok[0 .. tok.len - 2];
    return tok;
}

/// Extracts normalized entities, code identifiers, hex/UUID/numeric codes, and
/// canonical `(entity, attribute)` fact keys for automatic supersede-chain linking.
pub fn extractFacts(text: []const u8) ExtractedFacts {
    var out = ExtractedFacts{};
    if (text.len == 0) return out;

    if (containsUpdateCueLower(text)) {
        out.flags |= RecordFlags.HAS_UPDATE_CUE;
    }

    const body = stripDiscoursePrefix(text);
    if (body.len == 0) return out;

    // 1. Tokenize whitespace- and '='-delimited spans for phrase & syntax parsing
    //    (ensures `KEY=VAL` assignments emit separate entity hashes for KEY and VAL
    //    so `query_entity_boost` fires on queries naming KEY; Pattern B still parses
    //    `body` directly via `findAssignmentSep`, keeping supersede keys intact).
    var words: [96]WordTok = undefined;
    var nw: usize = 0;
    {
        var i: usize = 0;
        while (i < body.len and nw < words.len) {
            while (i < body.len and (std.ascii.isWhitespace(body[i]) or body[i] == '=')) : (i += 1) {}
            if (i >= body.len) break;
            const s = i;
            while (i < body.len and !std.ascii.isWhitespace(body[i]) and body[i] != '=') : (i += 1) {}
            words[nw] = .{ .raw = body[s..i], .start = s, .end = i };
            nw += 1;
        }
    }

    // 2. Extract code identifiers, hex/UUID/numeric codes, and capitalized entity phrases
    var idx: usize = 0;
    var first_entity_hash: u64 = 0;
    var first_entity_end_word: usize = 0;

    while (idx < nw) {
        const cleaned_raw = trimPunct(words[idx].raw);
        if (cleaned_raw.len == 0) {
            idx += 1;
            continue;
        }
        const cleaned = stripPossessive(cleaned_raw);
        if (cleaned.len == 0) {
            idx += 1;
            continue;
        }

        // Check code / numeric / UUID / ID tokens
        if (isCodeOrSpecialToken(cleaned)) {
            out.flags |= RecordFlags.HAS_NUMERIC_OR_CODE;
            // Pure numbers don't make great graph bridge entities, but IDs/identifiers/hex/UUIDs do!
            var has_alpha = false;
            for (cleaned) |ch| {
                if (std.ascii.isAlphabetic(ch)) {
                    has_alpha = true;
                    break;
                }
            }
            if (has_alpha) {
                const eh = hashBytesLower64(cleaned);
                out.addEntity(eh);
                if (first_entity_hash == 0) {
                    first_entity_hash = eh;
                    first_entity_end_word = idx + 1;
                }
            }
            idx += 1;
            continue;
        }

        // Skip honorific titles ("Dr.", "Mr.", "Prof.") so "Dr. Evelyn Marsh" normalizes to "evelyn marsh"
        var low_buf: [48]u8 = undefined;
        if (cleaned.len <= low_buf.len) {
            for (cleaned, 0..) |c, k| low_buf[k] = std.ascii.toLower(c);
            if (isTitleLower(low_buf[0..cleaned.len])) {
                idx += 1;
                continue;
            }
        }

        // Check capitalized proper noun / multi-word named entity
        if (std.ascii.isUpper(cleaned[0]) and cleaned.len >= 2) {
            // See if a contiguous capitalized phrase starts here (e.g. "Project Starlight", "Vault Meridian")
            var end_w = idx + 1;
            const first_had_sentence_punct = (words[idx].raw.len > 0 and (words[idx].raw[words[idx].raw.len - 1] == '.' or
                words[idx].raw[words[idx].raw.len - 1] == ',' or
                words[idx].raw[words[idx].raw.len - 1] == ':' or
                words[idx].raw[words[idx].raw.len - 1] == ';'));

            if (!first_had_sentence_punct and !isPossessive(cleaned_raw)) {
                while (end_w < nw and end_w - idx < 4) {
                    const nxt_raw = trimPunct(words[end_w].raw);
                    const nxt = stripPossessive(nxt_raw);
                    if (nxt.len < 2 or !std.ascii.isUpper(nxt[0]) or isCodeOrSpecialToken(nxt)) break;
                    // Stop if the next word is a pure ALLCAPS code with digits (handled separately)
                    end_w += 1;
                    const nxt_tail = words[end_w - 1].raw[words[end_w - 1].raw.len - 1];
                    if (nxt_tail == '.' or nxt_tail == ',' or nxt_tail == ':' or nxt_tail == ';' or isPossessive(nxt_raw)) break;
                }
            }

            if (end_w > idx + 1) {
                // Multi-word capitalized entity: drop leading sentence-starter stopword if e.g. "The Project Orion"
                var phrase_start_w = idx;
                if (cleaned.len <= low_buf.len) {
                    for (cleaned, 0..) |c, k| low_buf[k] = std.ascii.toLower(c);
                    if (isStopWordLower(low_buf[0..cleaned.len]) or isSentenceStarterOrCueLower(low_buf[0..cleaned.len])) {
                        // Only drop if remaining phrase still has >= 1 word
                        if (phrase_start_w + 1 < end_w) {
                            phrase_start_w += 1;
                        }
                    }
                }
                // Build normalized phrase slice from body[start..end] stripping punctuation/possessive at ends
                var pbuf: [160]u8 = undefined;
                var plen: usize = 0;
                for (phrase_start_w..end_w) |wi| {
                    const wtok = stripPossessive(trimPunct(words[wi].raw));
                    if (wtok.len == 0) continue;
                    if (plen > 0 and plen < pbuf.len) {
                        pbuf[plen] = ' ';
                        plen += 1;
                    }
                    const copy_n = @min(wtok.len, pbuf.len - plen);
                    for (wtok[0..copy_n], 0..) |ch, k| {
                        pbuf[plen + k] = std.ascii.toLower(ch);
                    }
                    plen += copy_n;
                }
                if (plen >= 2) {
                    const eh = hashBytesLower64(pbuf[0..plen]);
                    out.addEntity(eh);
                    if (first_entity_hash == 0) {
                        first_entity_hash = eh;
                        first_entity_end_word = end_w;
                    }
                }
                idx = end_w;
                continue;
            } else {
                // Single capitalized word: skip if sentence-initial stopword/cue
                var skip = false;
                if (cleaned.len <= low_buf.len) {
                    for (cleaned, 0..) |c, k| low_buf[k] = std.ascii.toLower(c);
                    const low = low_buf[0..cleaned.len];
                    if (isStopWordLower(low) or (idx == 0 and isSentenceStarterOrCueLower(low))) {
                        skip = true;
                    }
                }
                if (!skip) {
                    const eh = hashBytesLower64(cleaned);
                    out.addEntity(eh);
                    if (first_entity_hash == 0) {
                        first_entity_hash = eh;
                        first_entity_end_word = idx + 1;
                    }
                }
            }
        }

        idx += 1;
    }

    // 3. Extract (entity, attribute) fact keys for Supersede Chain Linking
    extractFactKeysFromBody(body, words[0..nw], first_entity_hash, first_entity_end_word, &out);

    return out;
}

fn scanNextWordTok(body: []const u8, cursor: *usize) ?WordTok {
    var i = cursor.*;
    while (i < body.len and (std.ascii.isWhitespace(body[i]) or body[i] == '=')) : (i += 1) {}
    if (i >= body.len) {
        cursor.* = i;
        return null;
    }
    const s = i;
    while (i < body.len and !std.ascii.isWhitespace(body[i]) and body[i] != '=') : (i += 1) {}
    cursor.* = i;
    return .{ .raw = body[s..i], .start = s, .end = i };
}

fn addUniqueEntityHash(out_hashes: *[MAX_QUERY_ENTITIES]u64, n_out: *usize, h: u64) void {
    if (h == 0 or n_out.* >= MAX_QUERY_ENTITIES) return;
    for (out_hashes[0..n_out.*]) |existing| {
        if (existing == h) return;
    }
    out_hashes[n_out.*] = h;
    n_out.* += 1;
}

/// Extracts up to `MAX_QUERY_ENTITIES` (64) unique normalized entity hashes across the
/// full query text without per-record `words[96]` or `MAX_ENTITIES_PER_RECORD=16` truncation.
/// Uses the exact same code-identifier and capitalized-phrase rules as `extractFacts`.
pub fn extractQueryEntities(text: []const u8, out_hashes: *[MAX_QUERY_ENTITIES]u64) usize {
    if (text.len == 0) return 0;
    const body = stripDiscoursePrefix(text);
    if (body.len == 0) return 0;

    var win: [4]WordTok = undefined;
    var win_len: usize = 0;
    var scan_pos: usize = 0;
    var word_idx: usize = 0;
    var n_out: usize = 0;

    const refill = struct {
        fn call(src: []const u8, w: *[4]WordTok, wlen: *usize, pos: *usize) void {
            while (wlen.* < 4) {
                const tok = scanNextWordTok(src, pos) orelse break;
                w[wlen.*] = tok;
                wlen.* += 1;
            }
        }
    }.call;

    const shift = struct {
        fn call(w: *[4]WordTok, wlen: *usize, widx: *usize, count: usize) void {
            const c = @min(count, wlen.*);
            const rem = wlen.* - c;
            for (0..rem) |k| w[k] = w[k + c];
            wlen.* = rem;
            widx.* += c;
        }
    }.call;

    refill(body, &win, &win_len, &scan_pos);
    while (win_len > 0 and n_out < MAX_QUERY_ENTITIES and word_idx < 2048) {
        const cleaned_raw = trimPunct(win[0].raw);
        if (cleaned_raw.len == 0) {
            shift(&win, &win_len, &word_idx, 1);
            refill(body, &win, &win_len, &scan_pos);
            continue;
        }
        const cleaned = stripPossessive(cleaned_raw);
        if (cleaned.len == 0) {
            shift(&win, &win_len, &word_idx, 1);
            refill(body, &win, &win_len, &scan_pos);
            continue;
        }

        if (isCodeOrSpecialToken(cleaned)) {
            var has_alpha = false;
            for (cleaned) |ch| {
                if (std.ascii.isAlphabetic(ch)) {
                    has_alpha = true;
                    break;
                }
            }
            if (has_alpha) {
                addUniqueEntityHash(out_hashes, &n_out, hashBytesLower64(cleaned));
            }
            shift(&win, &win_len, &word_idx, 1);
            refill(body, &win, &win_len, &scan_pos);
            continue;
        }

        var low_buf: [48]u8 = undefined;
        if (cleaned.len <= low_buf.len) {
            for (cleaned, 0..) |c, k| low_buf[k] = std.ascii.toLower(c);
            if (isTitleLower(low_buf[0..cleaned.len])) {
                shift(&win, &win_len, &word_idx, 1);
                refill(body, &win, &win_len, &scan_pos);
                continue;
            }
        }

        if (std.ascii.isUpper(cleaned[0]) and cleaned.len >= 2) {
            var end_w: usize = 1;
            const first_had_sentence_punct = (win[0].raw.len > 0 and (win[0].raw[win[0].raw.len - 1] == '.' or
                win[0].raw[win[0].raw.len - 1] == ',' or
                win[0].raw[win[0].raw.len - 1] == ':' or
                win[0].raw[win[0].raw.len - 1] == ';'));

            if (!first_had_sentence_punct and !isPossessive(cleaned_raw)) {
                while (end_w < win_len) {
                    const nxt_raw = trimPunct(win[end_w].raw);
                    const nxt = stripPossessive(nxt_raw);
                    if (nxt.len < 2 or !std.ascii.isUpper(nxt[0]) or isCodeOrSpecialToken(nxt)) break;
                    end_w += 1;
                    const nxt_tail = win[end_w - 1].raw[win[end_w - 1].raw.len - 1];
                    if (nxt_tail == '.' or nxt_tail == ',' or nxt_tail == ':' or nxt_tail == ';' or isPossessive(nxt_raw)) break;
                }
            }

            if (end_w > 1) {
                var phrase_start_w: usize = 0;
                if (cleaned.len <= low_buf.len) {
                    for (cleaned, 0..) |c, k| low_buf[k] = std.ascii.toLower(c);
                    if (isStopWordLower(low_buf[0..cleaned.len]) or isSentenceStarterOrCueLower(low_buf[0..cleaned.len])) {
                        if (phrase_start_w + 1 < end_w) {
                            phrase_start_w += 1;
                        }
                    }
                }
                var pbuf: [160]u8 = undefined;
                var plen: usize = 0;
                for (phrase_start_w..end_w) |wi| {
                    const wtok = stripPossessive(trimPunct(win[wi].raw));
                    if (wtok.len == 0) continue;
                    if (plen > 0 and plen < pbuf.len) {
                        pbuf[plen] = ' ';
                        plen += 1;
                    }
                    const copy_n = @min(wtok.len, pbuf.len - plen);
                    for (wtok[0..copy_n], 0..) |ch, k| {
                        pbuf[plen + k] = std.ascii.toLower(ch);
                    }
                    plen += copy_n;
                }
                if (plen >= 2) {
                    addUniqueEntityHash(out_hashes, &n_out, hashBytesLower64(pbuf[0..plen]));
                }
                shift(&win, &win_len, &word_idx, end_w);
                refill(body, &win, &win_len, &scan_pos);
                continue;
            } else {
                var skip = false;
                if (cleaned.len <= low_buf.len) {
                    for (cleaned, 0..) |c, k| low_buf[k] = std.ascii.toLower(c);
                    const low = low_buf[0..cleaned.len];
                    if (isStopWordLower(low) or (word_idx == 0 and isSentenceStarterOrCueLower(low))) {
                        skip = true;
                    }
                }
                if (!skip) {
                    addUniqueEntityHash(out_hashes, &n_out, hashBytesLower64(cleaned));
                }
            }
        }

        shift(&win, &win_len, &word_idx, 1);
        refill(body, &win, &win_len, &scan_pos);
    }

    return n_out;
}

fn extractFactKeysFromBody(
    body: []const u8,
    words: []const WordTok,
    first_entity_hash: u64,
    first_entity_end_word: usize,
    out: *ExtractedFacts,
) void {
    // Pattern A: JSON object `"key": "val"` / `"key": 123`
    if (body.len >= 2 and body[0] == '{') {
        extractJsonFactKeys(body, out);
        return;
    }

    // Pattern B: Explicit assignment `lhs = rhs`, `lhs := rhs`, `lhs: rhs`
    if (findAssignmentSep(body)) |sep| {
        const is_bare_colon = (sep.len == 1 and body[sep.pos] == ':');
        const lhs = std.mem.trim(u8, body[0..sep.pos], " \t\"'");
        const rhs = std.mem.trim(u8, body[sep.pos + sep.len ..], " \t\r\n.");
        if (lhs.len >= 2 and lhs.len <= 80 and rhs.len >= 1) {
            if (std.mem.lastIndexOfScalar(u8, lhs, '.')) |dot| {
                // Dotted assignment: `config.timeout_ms = 4500`
                const ent = std.mem.trim(u8, lhs[0..dot], " \t");
                const attr = std.mem.trim(u8, lhs[dot + 1 ..], " \t");
                if (ent.len > 0 and attr.len > 0) {
                    out.flags |= RecordFlags.HAS_ASSIGNMENT;
                    const eh = hashNormalizedPhrase64(ent);
                    const ah = hashNormalizedPhrase64(attr);
                    out.addEntity(eh);
                    out.addFactKey(hashPair64(eh, ah));
                    return;
                }
            }
            // Check if lhs has multiple words like `Project Orion lead: Maya Lin`
            if (std.mem.lastIndexOfScalar(u8, lhs, ' ')) |sp| {
                const ent = std.mem.trim(u8, lhs[0..sp], " \t");
                const attr = std.mem.trim(u8, lhs[sp + 1 ..], " \t");
                if (ent.len >= 2 and attr.len >= 2) {
                    out.flags |= RecordFlags.HAS_ASSIGNMENT;
                    const eh = hashNormalizedPhrase64(ent);
                    const ah = hashNormalizedPhrase64(attr);
                    out.addEntity(eh);
                    out.addFactKey(hashPair64(eh, ah));
                    return;
                }
            }
            // Single-key assignment: `cluster_primary_port = 8086` or `KEY: val`.
            // Do NOT chain unrelated prose/citations like `Source : "Rupert Downes..."`
            // on bare `:` with a plain single English word lhs.
            if (!is_bare_colon or isCodeOrSpecialToken(lhs)) {
                out.flags |= RecordFlags.HAS_ASSIGNMENT;
                const kh = hashNormalizedPhrase64(lhs);
                const vh = hashBytesLower64("__val__");
                out.addEntity(kh);
                out.addFactKey(hashPair64(kh, vh));
                return;
            }
        }
    }

    // Pattern C: Natural-language `"The <attr> of <Entity> is/was/changed to/updated to/now <val>"`
    if (words.len >= 5) {
        var of_pos: ?usize = null;
        for (words[1..@min(words.len, 6)], 1..) |w, wi| {
            const cw = trimPunct(w.raw);
            if (std.ascii.eqlIgnoreCase(cw, "of")) {
                of_pos = wi;
                break;
            }
        }
        if (of_pos) |op| {
            if (op >= 1 and op + 2 < words.len) {
                const attr_tok = trimPunct(words[op - 1].raw);
                if (attr_tok.len >= 2) {
                    // Find entity between `of` and copula/update verb
                    var verb_w = op + 1;
                    while (verb_w < words.len and !isAttributeVerb(trimPunct(words[verb_w].raw))) : (verb_w += 1) {}
                    if (verb_w > op + 1 and verb_w < words.len) {
                        const ent_slice = body[words[op + 1].start..words[verb_w - 1].end];
                        const eh = hashNormalizedPhrase64(trimPunct(ent_slice));
                        const ah = hashBytesLower64(attr_tok);
                        if (eh != 0 and ah != 0) {
                            out.flags |= RecordFlags.HAS_ASSIGNMENT;
                            out.addEntity(eh);
                            out.addFactKey(hashPair64(eh, ah));
                            return;
                        }
                    }
                }
            }
        }
    }

    // Pattern D: `<Entity>['s] <attr> is/was/changed/updated/set/now <val>` OR
    // `<Entity> moved/relocated/lives/located/hosted/runs/deployed/assigned/owned ...`
    if (first_entity_hash != 0 and first_entity_end_word < words.len) {
        const rem = words[first_entity_end_word..];
        if (rem.len >= 2) {
            const w0 = trimPunct(rem[0].raw);
            const w1 = trimPunct(rem[1].raw);

            // Check canonical relation verb immediately after entity
            if (canonicalVerbAttr(w0)) |vattr| {
                out.flags |= RecordFlags.HAS_ASSIGNMENT;
                out.addFactKey(hashPair64(first_entity_hash, hashBytesLower64(vattr)));
                return;
            }

            // Check `<Entity> <attr> <copula/update_verb> ...` (e.g. "Vault Meridian passcode is now OBSIDIAN-9917")
            if (isAttributeVerb(w1)) {
                var lb: [48]u8 = undefined;
                if (w0.len >= 2 and w0.len <= lb.len) {
                    for (w0, 0..) |c, k| lb[k] = std.ascii.toLower(c);
                    if (!isStopWordLower(lb[0..w0.len])) {
                        out.flags |= RecordFlags.HAS_ASSIGNMENT;
                        out.addFactKey(hashPair64(first_entity_hash, hashBytesLower64(lb[0..w0.len])));
                        return;
                    }
                }
            }

            // Check 2-word attribute `<Entity> <attr1> <attr2> <copula/update_verb> ...`
            if (rem.len >= 3 and isAttributeVerb(trimPunct(rem[2].raw))) {
                const attr_span = body[rem[0].start..rem[1].end];
                const ah = hashNormalizedPhrase64(trimPunct(attr_span));
                if (ah != 0) {
                    out.flags |= RecordFlags.HAS_ASSIGNMENT;
                    out.addFactKey(hashPair64(first_entity_hash, ah));
                    return;
                }
            }
        }
    }
}

fn findAssignmentSep(body: []const u8) ?struct { pos: usize, len: usize } {
    // Check `:=` or `=` first (avoid `==`, `!=`, `<=`, `>=`)
    var i: usize = 0;
    while (i < body.len) : (i += 1) {
        if (body[i] == ':' and i + 1 < body.len and body[i + 1] == '=') {
            return .{ .pos = i, .len = 2 };
        }
        if (body[i] == '=') {
            const prev = if (i > 0) body[i - 1] else ' ';
            const next = if (i + 1 < body.len) body[i + 1] else ' ';
            if (prev != '=' and prev != '!' and prev != '<' and prev != '>' and next != '=') {
                return .{ .pos = i, .len = 1 };
            }
        }
    }
    // Check `:` key-value (avoid URLs like `https://`, timestamps `12:30`, and long log preambles)
    if (std.mem.indexOfScalar(u8, body, ':')) |cpos| {
        if (cpos > 0 and cpos <= 40 and cpos + 1 < body.len) {
            const next = body[cpos + 1];
            const prev = body[cpos - 1];
            if (next == ' ' and !std.ascii.isDigit(prev)) {
                var spaces: usize = 0;
                for (std.mem.trim(u8, body[0..cpos], " \t")) |ch| {
                    if (ch == ' ') spaces += 1;
                }
                if (spaces <= 2) {
                    return .{ .pos = cpos, .len = 1 };
                }
            }
        }
    }
    return null;
}

fn isAttributeVerb(w: []const u8) bool {
    const verbs = [_][]const u8{
        "is",      "was",      "are",      "were",  "changed", "updated", "set",  "became",
        "becomes", "replaced", "switched", "moved", "now",     "equals",  "uses",
    };
    for (verbs) |v| {
        if (std.ascii.eqlIgnoreCase(w, v)) return true;
    }
    return false;
}

fn canonicalVerbAttr(w: []const u8) ?[]const u8 {
    const loc_verbs = [_][]const u8{ "lives", "lived", "moved", "relocated", "located", "based", "stationed" };
    for (loc_verbs) |v| {
        if (std.ascii.eqlIgnoreCase(w, v)) return "location";
    }
    const host_verbs = [_][]const u8{ "hosted", "runs", "deploys", "deployed", "migrated" };
    for (host_verbs) |v| {
        if (std.ascii.eqlIgnoreCase(w, v)) return "host";
    }
    const owner_verbs = [_][]const u8{ "owned", "assigned", "maintained", "managed", "led", "leads" };
    for (owner_verbs) |v| {
        if (std.ascii.eqlIgnoreCase(w, v)) return "owner";
    }
    return null;
}

fn extractJsonFactKeys(body: []const u8, out: *ExtractedFacts) void {
    // Lightweight zero-alloc JSON key-value scanner for flat records like {"entity":"foo","port":8086}
    var primary_ent: u64 = 0;
    var keys: [8]u64 = undefined;
    var nk: usize = 0;

    var i: usize = 0;
    while (i < body.len) {
        if (body[i] != '"') {
            i += 1;
            continue;
        }
        const ks = i + 1;
        i += 1;
        while (i < body.len and body[i] != '"') : (i += 1) {
            if (body[i] == '\\' and i + 1 < body.len) i += 1;
        }
        if (i >= body.len) break;
        const key = body[ks..i];
        i += 1;
        while (i < body.len and std.ascii.isWhitespace(body[i])) : (i += 1) {}
        if (i >= body.len or body[i] != ':') continue;
        i += 1;
        while (i < body.len and std.ascii.isWhitespace(body[i])) : (i += 1) {}
        if (i >= body.len) break;

        var val_slice: []const u8 = "";
        if (body[i] == '"') {
            const vs = i + 1;
            i += 1;
            while (i < body.len and body[i] != '"') : (i += 1) {
                if (body[i] == '\\' and i + 1 < body.len) i += 1;
            }
            if (i < body.len) {
                val_slice = body[vs..i];
                i += 1;
            }
        } else {
            const vs = i;
            while (i < body.len and body[i] != ',' and body[i] != '}' and !std.ascii.isWhitespace(body[i])) : (i += 1) {}
            val_slice = body[vs..i];
        }

        if (key.len > 0 and val_slice.len > 0) {
            out.flags |= RecordFlags.HAS_ASSIGNMENT;
            if (std.ascii.eqlIgnoreCase(key, "id") or
                std.ascii.eqlIgnoreCase(key, "name") or
                std.ascii.eqlIgnoreCase(key, "entity") or
                std.ascii.eqlIgnoreCase(key, "service") or
                std.ascii.eqlIgnoreCase(key, "project"))
            {
                const eh = hashNormalizedPhrase64(val_slice);
                out.addEntity(eh);
                if (primary_ent == 0) primary_ent = eh;
            } else {
                const kh = hashNormalizedPhrase64(key);
                if (nk < keys.len) {
                    keys[nk] = kh;
                    nk += 1;
                }
                if (val_slice.len >= 2) {
                    const vh = hashNormalizedPhrase64(val_slice);
                    if (isCodeOrSpecialToken(val_slice)) {
                        out.flags |= RecordFlags.HAS_NUMERIC_OR_CODE;
                        out.addEntity(vh);
                    }
                }
            }
        }
    }

    if (primary_ent != 0) {
        for (keys[0..nk]) |kh| {
            out.addFactKey(hashPair64(primary_ent, kh));
        }
    } else if (nk > 0) {
        const vh = hashBytesLower64("__json__");
        for (keys[0..nk]) |kh| {
            out.addFactKey(hashPair64(kh, vh));
        }
    }
}

pub const IntrinsicSalienceRegime = enum(u8) {
    low_entropy_filler = 1,
    structured_salient = 2,
    random_noise_flood = 3,
};

pub const IntrinsicSalienceScore = struct {
    entropy_bpb: f32 = 0.0,
    bigram_innovation: f32 = 0.0,
    max_b64_run: usize = 0,
    max_hex_run: usize = 0,
    b64_char_ratio: f32 = 0.0,
    hex_char_ratio: f32 = 0.0,
    whitespace_ratio: f32 = 0.0,
    regime: IntrinsicSalienceRegime = .low_entropy_filler,
};

inline fn isBase64AlphabetByte(b: u8) bool {
    return (b >= 'A' and b <= 'Z') or
        (b >= 'a' and b <= 'z') or
        (b >= '0' and b <= '9') or
        b == '+' or b == '/' or b == '=' or b == '-' or b == '_';
}

inline fn isHexAlphabetByte(b: u8) bool {
    return (b >= '0' and b <= '9') or
        (b >= 'a' and b <= 'f') or
        (b >= 'A' and b <= 'F');
}

/// Clean-room, zero-regex, zero-allocation intrinsic salience scorer.
/// Computes exact Shannon byte entropy H1 (bits/byte), scale-invariant 256-byte
/// windowed byte-bigram innovation, and opaque base64/hex run structure to
/// classify inputs into Regime 1 (filler), Regime 2 (structured surprising text
/// in any language/SQL/code/prose), or Regime 3 (random noise / DoS flood).
pub fn computeIntrinsicSalienceBpb(text: []const u8) IntrinsicSalienceScore {
    return computeIntrinsicSalienceBpbWithConfig(text, .{});
}

pub fn computeIntrinsicSalienceBpbWithConfig(text: []const u8, cfg: WriteGateConfig) IntrinsicSalienceScore {
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0) return .{};

    var counts: [256]u32 = [_]u32{0} ** 256;
    var cur_b64: usize = 0;
    var max_b64: usize = 0;
    var cur_hex: usize = 0;
    var max_hex: usize = 0;
    var b64_chars: usize = 0;
    var hex_chars: usize = 0;
    var ws_chars: usize = 0;
    var non_ws_chars: usize = 0;

    for (trimmed) |b| {
        counts[b] += 1;
        if (b == ' ' or b == '\t' or b == '\r' or b == '\n') {
            ws_chars += 1;
            cur_b64 = 0;
            cur_hex = 0;
        } else {
            non_ws_chars += 1;
            if (isBase64AlphabetByte(b)) {
                b64_chars += 1;
                cur_b64 += 1;
                if (cur_b64 > max_b64) max_b64 = cur_b64;
            } else {
                cur_b64 = 0;
            }
            if (isHexAlphabetByte(b)) {
                hex_chars += 1;
                cur_hex += 1;
                if (cur_hex > max_hex) max_hex = cur_hex;
            } else {
                cur_hex = 0;
            }
        }
    }

    const n_f: f64 = @floatFromInt(trimmed.len);
    var h1: f64 = 0.0;
    for (counts) |c| {
        if (c > 0) {
            const p: f64 = @as(f64, @floatFromInt(c)) / n_f;
            h1 -= p * @log2(p);
        }
    }

    // Scale-invariant windowed bigram innovation (256-byte windows, 8192-bit stack bitset)
    // so long 1 KiB..1 MiB base64/noise floods maintain ~0.95+ innovation without saturation.
    var bigram_innov: f64 = 0.0;
    if (trimmed.len >= 2) {
        const WIN_BYTES: usize = 256;
        var seen_bits: [1024]u8 = undefined;
        var total_distinct: usize = 0;
        var total_pairs: usize = 0;
        var off: usize = 0;
        while (off + 1 < trimmed.len) : (off += WIN_BYTES) {
            const end = @min(trimmed.len, off + WIN_BYTES);
            const win = trimmed[off..end];
            if (win.len < 2) break;
            @memset(&seen_bits, 0);
            var i: usize = 1;
            while (i < win.len) : (i += 1) {
                const mix: u32 = ((@as(u32, win[i - 1]) *% 2654435761) ^ (@as(u32, win[i]) *% 40503)) >> 19;
                const bit_idx: usize = @intCast(mix & 8191);
                const byte_idx = bit_idx >> 3;
                const mask: u8 = @as(u8, 1) << @as(u3, @intCast(bit_idx & 7));
                if ((seen_bits[byte_idx] & mask) == 0) {
                    seen_bits[byte_idx] |= mask;
                    total_distinct += 1;
                }
                total_pairs += 1;
            }
        }
        if (total_pairs > 0) {
            bigram_innov = @as(f64, @floatFromInt(total_distinct)) / @as(f64, @floatFromInt(total_pairs));
        }
    }

    const non_ws_f: f64 = if (non_ws_chars > 0) @floatFromInt(non_ws_chars) else 1.0;
    const b64_ratio: f32 = @floatCast(@as(f64, @floatFromInt(b64_chars)) / non_ws_f);
    const hex_ratio: f32 = @floatCast(@as(f64, @floatFromInt(hex_chars)) / non_ws_f);
    const ws_ratio: f32 = @floatCast(@as(f64, @floatFromInt(ws_chars)) / n_f);
    const h1_f32: f32 = @floatCast(@max(0.0, h1));
    const innov_f32: f32 = @floatCast(bigram_innov);

    const is_high_entropy_flood = (h1_f32 > cfg.max_salience_bpb);
    const is_short_b64_flood = (trimmed.len >= 60 and max_b64 >= 60 and b64_ratio >= 0.95 and ws_ratio <= 0.05 and h1_f32 >= 5.0 and innov_f32 >= 0.85);
    const is_hex_flood = (trimmed.len >= 128 and max_hex >= 128 and hex_ratio >= 0.92 and h1_f32 >= 3.5);
    const is_long_opaque_b64_flood = (trimmed.len >= 128 and max_b64 >= 128 and b64_ratio >= 0.92 and ws_ratio <= 0.05 and h1_f32 >= 5.15 and innov_f32 >= 0.82);

    const regime: IntrinsicSalienceRegime = if (is_high_entropy_flood or is_short_b64_flood or is_hex_flood or is_long_opaque_b64_flood)
        .random_noise_flood
    else if (trimmed.len >= cfg.min_salience_bytes and
        h1_f32 >= cfg.min_salience_bpb and
        h1_f32 <= cfg.max_salience_bpb and
        innov_f32 >= cfg.min_salience_bigram_innovation)
        .structured_salient
    else
        .low_entropy_filler;

    return .{
        .entropy_bpb = h1_f32,
        .bigram_innovation = innov_f32,
        .max_b64_run = max_b64,
        .max_hex_run = max_hex,
        .b64_char_ratio = b64_ratio,
        .hex_char_ratio = hex_ratio,
        .whitespace_ratio = ws_ratio,
        .regime = regime,
    };
}

pub const WriteGateDecision = struct {
    admit: bool,
    reason_flags: u8,
};

/// NLL surprisal, intrinsic band-pass salience & factual write gate:
/// - Sheds Regime-3 random noise floods (high entropy > 5.5 bpb, random base64/hex runs) anti-DoS.
/// - Preserves explicit `.tool` structured needles with valid key=val assignments.
/// - Admits Regime-2 structured surprising statements in ANY language (French/German/SQL/code/prose)
///   as well as high GPU surprisal_nll and explicit factual/entity statements.
pub fn evaluateWriteGate(
    role: RecordRole,
    text: []const u8,
    surprisal_nll: f32,
    facts: *const ExtractedFacts,
    cfg: WriteGateConfig,
) WriteGateDecision {
    if (cfg.bypass_gate) return .{ .admit = true, .reason_flags = facts.flags };
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    const high_surprisal = std.math.isFinite(surprisal_nll) and surprisal_nll >= cfg.min_surprisal_nll;
    if (trimmed.len < cfg.min_char_len) {
        // Still allow very short high-surprisal or explicit assignment statements like "x = 42"
        // (NaN/Inf surprisal evaluates high_surprisal == false and cannot bypass min_char_len!).
        if ((facts.flags & RecordFlags.HAS_ASSIGNMENT) == 0 and !high_surprisal) {
            return .{ .admit = false, .reason_flags = 0 };
        }
    }

    const sal = if (cfg.enable_intrinsic_salience)
        computeIntrinsicSalienceBpbWithConfig(trimmed, cfg)
    else
        IntrinsicSalienceScore{};

    // Regime-3 anti-DoS band-pass ceiling: shed random base64/hex/high-entropy floods!
    // Explicit short structured `.tool` key=val needles (e.g. SHA-256 or short API tokens <128 chars) stay safe.
    if (cfg.enable_intrinsic_salience and sal.regime == .random_noise_flood) {
        const safe_structured_tool_kv = (role == .tool and
            (facts.flags & RecordFlags.HAS_ASSIGNMENT) != 0 and
            trimmed.len <= 256 and
            sal.max_b64_run < 128 and
            sal.max_hex_run < 128);
        if (!safe_structured_tool_kv) {
            return .{ .admit = false, .reason_flags = 0 };
        }
    }

    if (cfg.always_admit_tool and role == .tool and trimmed.len > 0) {
        return .{ .admit = true, .reason_flags = facts.flags };
    }

    // High surprisal NLL overrides filler filter (for non-Regime-3 inputs)
    if (high_surprisal) {
        return .{ .admit = true, .reason_flags = facts.flags };
    }

    // Skip obvious conversational filler
    if (isFillerPhrase(trimmed)) {
        return .{ .admit = false, .reason_flags = 0 };
    }

    // Admit if factual signal present: numeric/code, assignment, update cue, or named entities
    if (facts.flags != 0 or facts.n_entities > 0 or facts.n_fact_keys > 0) {
        return .{ .admit = true, .reason_flags = facts.flags };
    }

    // Regime-2 clean-room intrinsic salience band-pass: admit structured statements in ANY language
    // (French, German, CJK, SQL, code, prose) without English keywords or snake_case heuristics!
    if (cfg.enable_intrinsic_salience and sal.regime == .structured_salient) {
        return .{ .admit = true, .reason_flags = facts.flags };
    }

    return .{ .admit = false, .reason_flags = 0 };
}

// =============================================================================
// 6. Space-Saving Heavy-Hitter Frequency Sketch (Bounded O(1) Memory)
// =============================================================================

/// Metwally-Agrawal-El Abbadi Space-Saving sketch with fixed capacity K = 256
/// and an open-addressed 512-slot hash index over a 256-entry min-heap.
/// Strictly O(1) static memory (~10 KiB), O(log K) worst-case update (~15 ns),
/// O(1) query. Dampens corpus boilerplate tokens in BM25 IDF automatically!
pub const SpaceSavingSketch = struct {
    pub const K: usize = 256;
    pub const TABLE_CAP: usize = 512;
    pub const TABLE_MASK: usize = TABLE_CAP - 1;
    pub const EMPTY_SLOT: u16 = 0xFFFF;

    const Entry = struct {
        key: u64 = 0,
        count: u64 = 0,
        err: u64 = 0,
    };

    heap: [K]Entry = [_]Entry{.{}} ** K,
    // Open-addressed hash table storing 0..K-1 heap index (or EMPTY_SLOT).
    // Keys are stored in `tab_keys` to allow O(1) deletion/re-insertion with tombstone-free backshift.
    tab_keys: [TABLE_CAP]u64 = [_]u64{0} ** TABLE_CAP,
    tab_pos: [TABLE_CAP]u16 = [_]u16{EMPTY_SLOT} ** TABLE_CAP,
    size: usize = 0,
    total_tokens: u64 = 0,

    pub fn init() SpaceSavingSketch {
        return .{};
    }

    pub fn reset(self: *SpaceSavingSketch) void {
        self.size = 0;
        self.total_tokens = 0;
        @memset(&self.tab_keys, 0);
        @memset(&self.tab_pos, EMPTY_SLOT);
    }

    inline fn hashSlot(key: u64) usize {
        return @intCast(key & TABLE_MASK);
    }

    fn tableFind(self: *const SpaceSavingSketch, key: u64) ?u16 {
        var s = hashSlot(key);
        var probes: usize = 0;
        while (probes < TABLE_CAP) : (probes += 1) {
            const pos = self.tab_pos[s];
            if (pos == EMPTY_SLOT) return null;
            if (self.tab_keys[s] == key) return pos;
            s = (s + 1) & TABLE_MASK;
        }
        return null;
    }

    fn tableSetPos(self: *SpaceSavingSketch, key: u64, heap_pos: u16) void {
        var s = hashSlot(key);
        var probes: usize = 0;
        while (probes < TABLE_CAP) : (probes += 1) {
            if (self.tab_pos[s] == EMPTY_SLOT or self.tab_keys[s] == key) {
                self.tab_keys[s] = key;
                self.tab_pos[s] = heap_pos;
                return;
            }
            s = (s + 1) & TABLE_MASK;
        }
    }

    fn tableDelete(self: *SpaceSavingSketch, key: u64) void {
        var s = hashSlot(key);
        var probes: usize = 0;
        while (probes < TABLE_CAP) : (probes += 1) {
            if (self.tab_pos[s] == EMPTY_SLOT) return;
            if (self.tab_keys[s] == key) break;
            s = (s + 1) & TABLE_MASK;
        } else return;

        // Backward-shift deletion preserves linear probing invariants with zero tombstones
        var hole = s;
        var cur = (hole + 1) & TABLE_MASK;
        while (self.tab_pos[cur] != EMPTY_SLOT) {
            const ideal = hashSlot(self.tab_keys[cur]);
            const dist_cur = (cur -% ideal) & TABLE_MASK;
            const dist_hole = (cur -% hole) & TABLE_MASK;
            if (dist_cur >= dist_hole) {
                self.tab_keys[hole] = self.tab_keys[cur];
                self.tab_pos[hole] = self.tab_pos[cur];
                hole = cur;
            }
            cur = (cur + 1) & TABLE_MASK;
        }
        self.tab_keys[hole] = 0;
        self.tab_pos[hole] = EMPTY_SLOT;
    }

    fn swapHeap(self: *SpaceSavingSketch, a: usize, b: usize) void {
        const tmp = self.heap[a];
        self.heap[a] = self.heap[b];
        self.heap[b] = tmp;
        self.tableSetPos(self.heap[a].key, @intCast(a));
        self.tableSetPos(self.heap[b].key, @intCast(b));
    }

    fn siftUp(self: *SpaceSavingSketch, idx_in: usize) void {
        var idx = idx_in;
        while (idx > 0) {
            const parent = (idx - 1) >> 1;
            if (self.heap[idx].count < self.heap[parent].count) {
                self.swapHeap(idx, parent);
                idx = parent;
            } else break;
        }
    }

    fn siftDown(self: *SpaceSavingSketch, idx_in: usize) void {
        var idx = idx_in;
        while (true) {
            const left = (idx << 1) + 1;
            if (left >= self.size) break;
            const right = left + 1;
            var smallest = left;
            if (right < self.size and self.heap[right].count < self.heap[left].count) {
                smallest = right;
            }
            if (self.heap[smallest].count < self.heap[idx].count) {
                self.swapHeap(idx, smallest);
                idx = smallest;
            } else break;
        }
    }

    pub fn observe(self: *SpaceSavingSketch, term_hash: u64) void {
        if (term_hash == 0) return;
        self.total_tokens += 1;

        if (self.tableFind(term_hash)) |pos| {
            self.heap[pos].count += 1;
            self.siftDown(pos);
            return;
        }

        if (self.size < K) {
            const pos = self.size;
            self.size += 1;
            self.heap[pos] = .{ .key = term_hash, .count = 1, .err = 0 };
            self.tableSetPos(term_hash, @intCast(pos));
            self.siftUp(pos);
            return;
        }

        // Replace minimum-count entry at heap[0]
        const evicted_key = self.heap[0].key;
        const min_cnt = self.heap[0].count;
        self.tableDelete(evicted_key);
        self.heap[0] = .{
            .key = term_hash,
            .count = min_cnt + 1,
            .err = min_cnt,
        };
        self.tableSetPos(term_hash, 0);
        self.siftDown(0);
    }

    pub fn estimateCount(self: *const SpaceSavingSketch, term_hash: u64) u64 {
        if (self.tableFind(term_hash)) |pos| {
            return self.heap[pos].count;
        }
        return 0;
    }

    pub fn guaranteedCount(self: *const SpaceSavingSketch, term_hash: u64) u64 {
        if (self.tableFind(term_hash)) |pos| {
            const e = self.heap[pos];
            return e.count -| e.err;
        }
        return 0;
    }

    /// Returns a smooth multiplier in [min_dampen, 1.0] dampening boilerplate
    /// heavy hitters in BM25 IDF.
    pub fn idfDampenFactor(
        self: *const SpaceSavingSketch,
        term_hash: u64,
        threshold_ratio: f32,
        alpha: f32,
        min_dampen: f32,
    ) f32 {
        if (self.total_tokens < 64) return 1.0;
        if (!std.math.isFinite(threshold_ratio) or threshold_ratio <= 0.0) return 1.0;
        const safe_alpha: f32 = if (std.math.isFinite(alpha) and alpha > 0.0) alpha else 0.0;
        const safe_min: f32 = if (std.math.isFinite(min_dampen)) @max(0.0, @min(1.0, min_dampen)) else 0.0;
        const gcnt = self.guaranteedCount(term_hash);
        if (gcnt == 0) return 1.0;
        const ratio = @as(f32, @floatFromInt(gcnt)) / @as(f32, @floatFromInt(self.total_tokens));
        if (ratio <= threshold_ratio) return 1.0;
        const excess = (ratio / threshold_ratio) - 1.0;
        const raw = 1.0 / (1.0 + safe_alpha * excess);
        if (!std.math.isFinite(raw)) return safe_min;
        return @max(safe_min, @min(1.0, raw));
    }
};

// =============================================================================
// 7. Fast Tokenizer (Camel/Snake Split + Full Identifier Emission)
// =============================================================================

const TokenBag = struct {
    hashes: [MAX_TERMS_PER_RECORD]u64 = undefined,
    tfs: [MAX_TERMS_PER_RECORD]u16 = undefined,
    len: usize = 0,
    total_terms: u16 = 0,

    // Tiny open-addressed dedup table for O(1) term counting per statement
    tab_idx: [512]u16 = [_]u16{0xFFFF} ** 512,

    pub fn add(self: *TokenBag, h: u64) void {
        if (h == 0) return;
        self.total_terms +|= 1;
        var s: usize = @intCast(h & 511);
        var probes: usize = 0;
        while (probes < 512) : (probes += 1) {
            const idx = self.tab_idx[s];
            if (idx == 0xFFFF) {
                if (self.len >= MAX_TERMS_PER_RECORD) return;
                self.hashes[self.len] = h;
                self.tfs[self.len] = 1;
                self.tab_idx[s] = @intCast(self.len);
                self.len += 1;
                return;
            }
            if (self.hashes[idx] == h) {
                self.tfs[idx] +|= 1;
                return;
            }
            s = (s + 1) & 511;
        }
    }
};

fn tokenizeIntoBag(text: []const u8, bag: *TokenBag, sketch: ?*SpaceSavingSketch) void {
    var i: usize = 0;
    while (i < text.len) {
        while (i < text.len and !isTokenChar(text[i])) : (i += 1) {}
        if (i >= text.len) break;
        const start = i;
        while (i < text.len and isTokenChar(text[i])) : (i += 1) {}
        const tok = text[start..i];
        if (tok.len < 2) continue;

        // Filter tiny English stopwords
        var is_stop = false;
        if (tok.len <= 12) {
            var lb: [12]u8 = undefined;
            for (tok, 0..) |c, k| lb[k] = std.ascii.toLower(c);
            if (isStopWordLower(lb[0..tok.len])) is_stop = true;
        }
        if (is_stop) continue;

        const full_h = hashBytesLower64(tok);
        bag.add(full_h);
        if (sketch) |sk| sk.observe(full_h);

        // Emit sub-tokens for snake_case, hyphenated IDs, and camelCase
        var has_sub = false;
        for (tok, 0..) |c, k| {
            if (c == '_' or c == '-' or (k > 0 and std.ascii.isUpper(c) and std.ascii.isLower(tok[k - 1]))) {
                has_sub = true;
                break;
            }
        }
        if (has_sub) {
            var sub_s: usize = 0;
            var k: usize = 0;
            while (k <= tok.len) : (k += 1) {
                const is_sep = (k == tok.len) or (tok[k] == '_') or (tok[k] == '-');
                const is_camel = (k < tok.len and k > sub_s and std.ascii.isUpper(tok[k]) and std.ascii.isLower(tok[k - 1]));
                if (is_sep or is_camel) {
                    const sub = tok[sub_s..k];
                    if (sub.len >= 2 and sub.len < tok.len) {
                        const sh = hashBytesLower64(sub);
                        bag.add(sh);
                    }
                    sub_s = if (is_sep) k + 1 else k;
                }
            }
        }
    }
}

inline fn isTokenChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_' or c == '-';
}

// =============================================================================
// 8. Disk Spill & Bounded Memory (`Orb1SpillLog` & `TextArena`)
// =============================================================================

pub const Orb1Error = error{
    InvalidSpillPath,
    InsecureSpillDirOwner,
    InsecureSpillDirPermissions,
    InsecureSpillFileOwner,
    SpillFileLocked,
    SpillSizeLimitExceeded,
    InvalidOrb1Header,
    Orb1TierMismatch,
    CorruptOrb1Frame,
    RecordTextTooLarge,
    ReplayBudgetExceeded,
    SharedSpillPathForbidden,
    IndexCapacityExceeded,
    InvalidTierCommitHash,
};

pub const Orb1DecodedRecord = struct {
    record: OrbitalRecord,
    text: []u8,
};

/// Validates a spill path: non-empty, <= 4096 bytes, no NUL bytes, no backslash
/// traversal (`\` / `..\\`), no `/` `".."` or `"."` components, no trailing `/`,
/// and rejects sensitive system directories (`/etc`, `/proc`, `/sys`, `/dev`, etc.).
pub fn validateSpillPath(path: []const u8) Orb1Error!void {
    if (path.len == 0 or path.len > 4096) return error.InvalidSpillPath;
    if (std.mem.indexOfScalar(u8, path, 0) != null) return error.InvalidSpillPath;
    if (std.mem.indexOfScalar(u8, path, '\\') != null) return error.InvalidSpillPath;
    if (path[path.len - 1] == '/') return error.InvalidSpillPath;

    var it = std.mem.tokenizeScalar(u8, path, '/');
    var comp_count: usize = 0;
    var first_comp: []const u8 = "";
    while (it.next()) |comp| {
        if (std.mem.eql(u8, comp, "..") or std.mem.eql(u8, comp, ".")) {
            return error.InvalidSpillPath;
        }
        if (comp_count == 0) first_comp = comp;
        comp_count += 1;
    }
    if (comp_count == 0) return error.InvalidSpillPath;

    // Reject sensitive OS root directories when given an absolute path
    if (path[0] == '/') {
        const forbidden_roots = [_][]const u8{
            "etc", "proc", "sys", "dev", "bin", "sbin", "usr", "boot", "lib", "lib64",
        };
        for (forbidden_roots) |bad| {
            if (std.mem.eql(u8, first_comp, bad)) return error.InvalidSpillPath;
        }
    }
}

/// Validates a spill directory path (allows trailing `/` stripped before check).
pub fn validateSpillDir(dir_path: []const u8) Orb1Error!void {
    const trimmed = std.mem.trimRight(u8, dir_path, "/");
    if (trimmed.len == 0) return error.InvalidSpillPath;
    try validateSpillPath(trimmed);
}

/// Validates a single spill filename component (no `/`, no `\\`, not `.` or `..`, <= 255).
pub fn validateSpillFileName(file_name: []const u8) Orb1Error!void {
    if (file_name.len == 0 or file_name.len > 255) return error.InvalidSpillPath;
    if (std.mem.indexOfScalar(u8, file_name, 0) != null) return error.InvalidSpillPath;
    if (std.mem.indexOfScalar(u8, file_name, '/') != null) return error.InvalidSpillPath;
    if (std.mem.indexOfScalar(u8, file_name, '\\') != null) return error.InvalidSpillPath;
    if (std.mem.eql(u8, file_name, ".") or std.mem.eql(u8, file_name, "..")) {
        return error.InvalidSpillPath;
    }
}

/// Verifies that `path` is strictly confined under `base_dir` (lexical prefix after
/// strict traversal/backslash validation).
pub fn validatePathConfinedToDir(base_dir: []const u8, path: []const u8) Orb1Error!void {
    try validateSpillDir(base_dir);
    try validateSpillPath(path);
    const norm_base = std.mem.trimRight(u8, base_dir, "/");
    if (path.len <= norm_base.len + 1) return error.InvalidSpillPath;
    if (!std.mem.startsWith(u8, path, norm_base)) return error.InvalidSpillPath;
    if (path[norm_base.len] != '/') return error.InvalidSpillPath;
    const rel = path[norm_base.len + 1 ..];
    // Leaf must be a direct single filename inside `base_dir`
    try validateSpillFileName(rel);
}

/// Append-only `ORB1` record spill log with 32-byte tier+slot-bound file header
/// (`tier_magic == 0x4F524253`, non-zero `tier_commit_hash`, `slot_id`, IEEE CRC32),
/// `O_NOFOLLOW` + `0o600` owner-only permissions + exclusive `flock`, strict overflow-free
/// bounds validation, bounded replay, and crash-safe torn-EOF tail recovery.
pub const Orb1SpillLog = struct {
    file: std.fs.File,
    max_file_bytes: u64,
    write_pos: u64,
    tier_magic: u32,
    tier_commit_hash: u64,
    slot_id: u32 = 0,
    max_tokens: u32 = MAX_4M_TOKENS,
    records_written: u64 = 0,
    recovered_tail_truncation: bool = false,
    dir_path_buf: [4096]u8 = undefined,
    dir_path_len: usize = 0,
    file_name_buf: [256]u8 = undefined,
    file_name_len: usize = 0,

    fn setPaths(self: *Orb1SpillLog, norm_dir: []const u8, file_name: []const u8) void {
        @memcpy(self.dir_path_buf[0..norm_dir.len], norm_dir);
        self.dir_path_len = norm_dir.len;
        @memcpy(self.file_name_buf[0..file_name.len], file_name);
        self.file_name_len = file_name.len;
    }

    /// Opens or creates a tier+slot-bound `ORB1` spill log inside `base_dir_path` using
    /// `O_DIRECTORY | O_NOFOLLOW` + dir `fstat` (owner & 0o700) +
    /// `openat(..., O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0o600)` +
    /// `fstat(S_IFREG & owner)` + `fchmod(0o600)` + exclusive non-blocking `flock`.
    /// Header layout (32 bytes, little-endian):
    ///   [0..4]   "ORB1" magic
    ///   [4..8]   version (1)
    ///   [8..12]  tier_magic (0x4F524253)
    ///   [12..16] flags (0)
    ///   [16..24] tier_commit_hash (non-zero u64)
    ///   [24..28] slot_id (u32)
    ///   [28..32] CRC32(hdr[0..28])
    pub fn openOrCreateInDir(
        base_dir_path: []const u8,
        file_name: []const u8,
        max_file_bytes: u64,
        tier_magic: u32,
        tier_commit_hash: u64,
        slot_id: u32,
    ) !Orb1SpillLog {
        try validateSpillDir(base_dir_path);
        try validateSpillFileName(file_name);
        if (tier_magic != ORBITAL_TIER_MAGIC or tier_commit_hash == 0) {
            return error.Orb1TierMismatch;
        }
        if (max_file_bytes < ORB1_FILE_HEADER_SIZE + ORB1_FRAME_HEADER_SIZE) {
            return error.SpillSizeLimitExceeded;
        }

        const euid = currentEuid();
        const norm_dir = std.mem.trimRight(u8, base_dir_path, "/");
        const dir_fd = std.posix.open(
            norm_dir,
            .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true },
            0,
        ) catch |err| switch (err) {
            error.SymLinkLoop, error.NotDir => return error.InvalidSpillPath,
            else => return err,
        };
        defer std.posix.close(dir_fd);

        const dir_st = try std.posix.fstat(dir_fd);
        if (!std.posix.S.ISDIR(dir_st.mode)) return error.InvalidSpillPath;
        if (dir_st.uid != euid) return error.InsecureSpillDirOwner;
        if ((dir_st.mode & 0o077) != 0) return error.InsecureSpillDirPermissions;

        const fd = std.posix.openat(
            dir_fd,
            file_name,
            .{ .ACCMODE = .RDWR, .CREAT = true, .NOFOLLOW = true, .NONBLOCK = true, .CLOEXEC = true },
            0o600,
        ) catch |err| switch (err) {
            error.SymLinkLoop, error.IsDir, error.NotDir => return error.InvalidSpillPath,
            else => return err,
        };
        errdefer std.posix.close(fd);

        const st = try std.posix.fstat(fd);
        if (!std.posix.S.ISREG(st.mode)) {
            return error.InvalidSpillPath;
        }
        if (st.uid != euid) return error.InsecureSpillFileOwner;
        // Strictly enforce owner-only 0o600 permissions even if file pre-existed
        try std.posix.fchmod(fd, 0o600);

        // Acquire exclusive non-blocking advisory lock so two slots/processes can NEVER
        // corrupt or read each other's ORB1 spill file concurrently!
        std.posix.flock(fd, std.posix.LOCK.EX | std.posix.LOCK.NB) catch |err| switch (err) {
            error.WouldBlock => return error.SpillFileLocked,
            else => return err,
        };
        errdefer std.posix.flock(fd, std.posix.LOCK.UN) catch {};

        const file = std.fs.File{ .handle = fd };

        const end_pos = try file.getEndPos();
        if (end_pos == 0) {
            var hdr: [ORB1_FILE_HEADER_SIZE]u8 = undefined;
            @memcpy(hdr[0..4], &ORB1_MAGIC_BYTES);
            std.mem.writeInt(u32, hdr[4..8], ORB1_VERSION, .little);
            std.mem.writeInt(u32, hdr[8..12], tier_magic, .little);
            std.mem.writeInt(u32, hdr[12..16], 0, .little);
            std.mem.writeInt(u64, hdr[16..24], tier_commit_hash, .little);
            std.mem.writeInt(u32, hdr[24..28], slot_id, .little);
            const hcrc = std.hash.Crc32.hash(hdr[0..28]);
            std.mem.writeInt(u32, hdr[28..32], hcrc, .little);
            try file.seekTo(0);
            try file.writeAll(&hdr);
            var out = Orb1SpillLog{
                .file = file,
                .max_file_bytes = max_file_bytes,
                .write_pos = ORB1_FILE_HEADER_SIZE,
                .tier_magic = tier_magic,
                .tier_commit_hash = tier_commit_hash,
                .slot_id = slot_id,
            };
            out.setPaths(norm_dir, file_name);
            return out;
        }

        if (end_pos < ORB1_FILE_HEADER_SIZE or end_pos > max_file_bytes) {
            return error.InvalidOrb1Header;
        }
        var hdr: [ORB1_FILE_HEADER_SIZE]u8 = undefined;
        const nread = try file.preadAll(&hdr, 0);
        if (nread != ORB1_FILE_HEADER_SIZE) return error.InvalidOrb1Header;
        if (!std.mem.eql(u8, hdr[0..4], &ORB1_MAGIC_BYTES)) return error.InvalidOrb1Header;
        const ver = std.mem.readInt(u32, hdr[4..8], .little);
        if (ver != ORB1_VERSION) return error.InvalidOrb1Header;
        const stored_flags = std.mem.readInt(u32, hdr[12..16], .little);
        if (stored_flags != 0) return error.InvalidOrb1Header;
        const stored_crc = std.mem.readInt(u32, hdr[28..32], .little);
        if (stored_crc != std.hash.Crc32.hash(hdr[0..28])) return error.InvalidOrb1Header;

        const stored_magic = std.mem.readInt(u32, hdr[8..12], .little);
        const stored_hash = std.mem.readInt(u64, hdr[16..24], .little);
        const stored_slot_id = std.mem.readInt(u32, hdr[24..28], .little);
        if (stored_magic != ORBITAL_TIER_MAGIC or stored_magic != tier_magic or
            stored_hash == 0 or stored_hash != tier_commit_hash or
            stored_slot_id != slot_id)
        {
            return error.Orb1TierMismatch;
        }

        var out = Orb1SpillLog{
            .file = file,
            .max_file_bytes = max_file_bytes,
            .write_pos = end_pos,
            .tier_magic = stored_magic,
            .tier_commit_hash = stored_hash,
            .slot_id = stored_slot_id,
        };
        out.setPaths(norm_dir, file_name);
        return out;
    }

    /// Unlinks the backing `.orb1` file via `O_DIRECTORY | O_NOFOLLOW` + owner/0o700 check + `unlinkat`
    /// WHILE `self.file` still holds its exclusive `flock`. Idempotent.
    pub fn unlinkWhileLocked(self: *Orb1SpillLog) void {
        if (self.dir_path_len == 0 or self.file_name_len == 0) return;
        const dir_path = self.dir_path_buf[0..self.dir_path_len];
        const file_name = self.file_name_buf[0..self.file_name_len];
        defer self.file_name_len = 0;
        validateSpillDir(dir_path) catch return;
        validateSpillFileName(file_name) catch return;
        const euid = currentEuid();
        const dir_fd = std.posix.open(
            dir_path,
            .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true },
            0,
        ) catch return;
        defer std.posix.close(dir_fd);
        const st = std.posix.fstat(dir_fd) catch return;
        if (!std.posix.S.ISDIR(st.mode) or st.uid != euid or (st.mode & 0o077) != 0) return;
        std.posix.unlinkat(dir_fd, file_name, 0) catch {};
    }

    pub fn openOrCreateForSlot(
        path: []const u8,
        max_file_bytes: u64,
        tier_magic: u32,
        tier_commit_hash: u64,
        slot_id: u32,
    ) !Orb1SpillLog {
        try validateSpillPath(path);
        const dir_part = std.fs.path.dirname(path) orelse ".";
        const base_name = std.fs.path.basename(path);
        return openOrCreateInDir(dir_part, base_name, max_file_bytes, tier_magic, tier_commit_hash, slot_id);
    }

    pub fn openOrCreate(
        path: []const u8,
        max_file_bytes: u64,
        tier_magic: u32,
        tier_commit_hash: u64,
    ) !Orb1SpillLog {
        return openOrCreateForSlot(path, max_file_bytes, tier_magic, tier_commit_hash, 0);
    }

    pub fn close(self: *Orb1SpillLog) void {
        std.posix.flock(self.file.handle, std.posix.LOCK.UN) catch {};
        self.file.close();
    }

    fn validateDecodedBoundsForLimit(
        surprisal_nll: f32,
        start_tok: u32,
        end_tok: u32,
        blk_lo: u32,
        blk_hi: u32,
        prev_ctx_blk_lo: u32,
        max_tokens: u32,
    ) bool {
        const lim_tok = if (max_tokens > 0) max_tokens else MAX_4M_TOKENS;
        const lim_blk = lim_tok / QSA_BLK_SIZE;
        if (!std.math.isFinite(surprisal_nll)) return false;
        if (start_tok > end_tok or end_tok > lim_tok) return false;
        if (blk_lo != tokToL1Blk(start_tok)) return false;
        if (blk_lo > blk_hi or blk_hi > lim_blk) return false;
        if (prev_ctx_blk_lo > blk_lo) return false;
        return true;
    }

    pub fn appendRecord(self: *Orb1SpillLog, rec: *const OrbitalRecord, text: []const u8) !u64 {
        if (text.len > MAX_SINGLE_RECORD_TEXT_BYTES) return error.RecordTextTooLarge;
        const safe_surprisal: f32 = if (std.math.isFinite(rec.surprisal_nll)) rec.surprisal_nll else 0.0;
        if (!validateDecodedBoundsForLimit(
            safe_surprisal,
            rec.start_tok,
            rec.end_tok,
            rec.blk_lo,
            rec.blk_hi,
            rec.prev_ctx_blk_lo,
            self.max_tokens,
        )) {
            return error.CorruptOrb1Frame;
        }
        const frame_bytes: u64 = @as(u64, ORB1_FRAME_HEADER_SIZE) + @as(u64, text.len);
        // Subtraction check prevents u64 overflow near maxInt(u64)
        if (self.write_pos > self.max_file_bytes or (self.max_file_bytes - self.write_pos) < frame_bytes) {
            return error.SpillSizeLimitExceeded;
        }

        var hdr: [ORB1_FRAME_HEADER_SIZE]u8 = undefined;
        std.mem.writeInt(u32, hdr[0..4], ORB1_FRAME_MAGIC, .little);
        std.mem.writeInt(u32, hdr[4..8], rec.record_id, .little);
        std.mem.writeInt(u32, hdr[8..12], rec.turn_id, .little);
        std.mem.writeInt(u32, hdr[12..16], rec.start_tok, .little);
        std.mem.writeInt(u32, hdr[16..20], rec.end_tok, .little);
        std.mem.writeInt(u32, hdr[20..24], rec.blk_lo, .little);
        std.mem.writeInt(u32, hdr[24..28], rec.blk_hi, .little);
        std.mem.writeInt(u32, hdr[28..32], rec.prev_ctx_blk_lo, .little);
        hdr[32] = @intFromEnum(rec.role);
        hdr[33] = rec.flags;
        std.mem.writeInt(u16, hdr[34..36], rec.doc_id, .little);
        std.mem.writeInt(u32, hdr[36..40], @bitCast(safe_surprisal), .little);
        std.mem.writeInt(u64, hdr[40..48], rec.entity_hash_lo, .little);
        std.mem.writeInt(u64, hdr[48..56], rec.entity_hash_hi, .little);
        std.mem.writeInt(u32, hdr[56..60], self.slot_id, .little);
        std.mem.writeInt(u32, hdr[60..64], @intCast(text.len), .little);
        std.mem.writeInt(u32, hdr[64..68], 0, .little);

        var hasher = std.hash.Crc32.init();
        hasher.update(hdr[0..68]);
        hasher.update(text);
        std.mem.writeInt(u32, hdr[68..72], hasher.final(), .little);

        const offset = self.write_pos;
        try self.file.seekTo(offset);
        try self.file.writeAll(&hdr);
        if (text.len > 0) {
            try self.file.writeAll(text);
        }
        self.write_pos += frame_bytes;
        self.records_written += 1;
        return offset;
    }

    /// Overwrites on-disk payload text bytes for a forgotten record with zeroes immediately
    /// (GDPR hard-redaction; bounds-checked strictly inside `[ORB1_FILE_HEADER_SIZE, write_pos)`).
    pub fn redactPayloadAt(self: *Orb1SpillLog, offset: u64, text_len: u32) void {
        if (text_len == 0) return;
        if (offset < ORB1_FILE_HEADER_SIZE or offset > self.write_pos) return;
        const payload_off = offset + ORB1_FRAME_HEADER_SIZE;
        if (payload_off >= self.write_pos) return;
        const avail: u64 = self.write_pos - payload_off;
        var rem: usize = @intCast(@min(@as(u64, text_len), avail));
        var pos: u64 = payload_off;
        const zeros = [_]u8{0} ** 4096;
        while (rem > 0) {
            const chunk = @min(rem, zeros.len);
            self.file.pwriteAll(zeros[0..chunk], pos) catch break;
            pos += chunk;
            rem -= chunk;
        }
    }

    pub fn readRecordAt(self: *Orb1SpillLog, offset: u64, allocator: std.mem.Allocator) !Orb1DecodedRecord {
        return self.readRecordAtExpected(offset, null, allocator);
    }

    pub fn readRecordAtExpected(
        self: *Orb1SpillLog,
        offset: u64,
        expected_record_id: ?u32,
        allocator: std.mem.Allocator,
    ) !Orb1DecodedRecord {
        // Overflow-safe subtraction checks
        if (offset < ORB1_FILE_HEADER_SIZE or offset > self.write_pos or
            (self.write_pos - offset) < ORB1_FRAME_HEADER_SIZE)
        {
            return error.CorruptOrb1Frame;
        }
        var hdr: [ORB1_FRAME_HEADER_SIZE]u8 = undefined;
        const nread = try self.file.preadAll(&hdr, offset);
        if (nread != ORB1_FRAME_HEADER_SIZE) return error.CorruptOrb1Frame;

        const magic = std.mem.readInt(u32, hdr[0..4], .little);
        if (magic != ORB1_FRAME_MAGIC) return error.CorruptOrb1Frame;

        const frame_slot_id = std.mem.readInt(u32, hdr[56..60], .little);
        if (frame_slot_id != self.slot_id) return error.CorruptOrb1Frame;

        const text_len = std.mem.readInt(u32, hdr[60..64], .little);
        if (text_len > MAX_SINGLE_RECORD_TEXT_BYTES) return error.CorruptOrb1Frame;

        const reserved = std.mem.readInt(u32, hdr[64..68], .little);
        if (reserved != 0) return error.CorruptOrb1Frame;

        const frame_bytes: u64 = @as(u64, ORB1_FRAME_HEADER_SIZE) + @as(u64, text_len);
        if ((self.write_pos - offset) < frame_bytes) {
            return error.CorruptOrb1Frame;
        }

        const text_buf = try allocator.alloc(u8, text_len);
        errdefer allocator.free(text_buf);
        if (text_len > 0) {
            const tread = try self.file.preadAll(text_buf, offset + ORB1_FRAME_HEADER_SIZE);
            if (tread != text_len) return error.CorruptOrb1Frame;
        }

        var hasher = std.hash.Crc32.init();
        hasher.update(hdr[0..68]);
        hasher.update(text_buf);
        const stored_crc = std.mem.readInt(u32, hdr[68..72], .little);
        if (hasher.final() != stored_crc) return error.CorruptOrb1Frame;

        const role_u8 = hdr[32];
        if (role_u8 > @intFromEnum(RecordRole.document)) return error.CorruptOrb1Frame;

        const record_id = std.mem.readInt(u32, hdr[4..8], .little);
        if (expected_record_id) |erid| {
            if (record_id != erid) return error.CorruptOrb1Frame;
        }

        const start_tok = std.mem.readInt(u32, hdr[12..16], .little);
        const end_tok = std.mem.readInt(u32, hdr[16..20], .little);
        const blk_lo = std.mem.readInt(u32, hdr[20..24], .little);
        const blk_hi = std.mem.readInt(u32, hdr[24..28], .little);
        const prev_ctx_blk_lo = std.mem.readInt(u32, hdr[28..32], .little);
        const surprisal_nll: f32 = @bitCast(std.mem.readInt(u32, hdr[36..40], .little));
        if (!validateDecodedBoundsForLimit(surprisal_nll, start_tok, end_tok, blk_lo, blk_hi, prev_ctx_blk_lo, self.max_tokens)) {
            return error.CorruptOrb1Frame;
        }

        const rec = OrbitalRecord{
            .record_id = record_id,
            .role = @enumFromInt(role_u8),
            .flags = hdr[33],
            .doc_id = std.mem.readInt(u16, hdr[34..36], .little),
            .turn_id = std.mem.readInt(u32, hdr[8..12], .little),
            .start_tok = start_tok,
            .end_tok = end_tok,
            .blk_lo = blk_lo,
            .blk_hi = blk_hi,
            .prev_ctx_blk_lo = prev_ctx_blk_lo,
            .surprisal_nll = surprisal_nll,
            .superseded_by = NO_SUPERSEDE,
            .entity_hash_lo = std.mem.readInt(u64, hdr[40..48], .little),
            .entity_hash_hi = std.mem.readInt(u64, hdr[48..56], .little),
            .text_offset = offset,
            .text_len = text_len,
            .spill_file_offset = offset,
        };
        return .{ .record = rec, .text = text_buf };
    }

    /// Replays records up to strict `max_records` and `max_total_bytes` budgets.
    /// Crash-safe tail recovery: if the FINAL frame at EOF is truncated or torn,
    /// recovers all preceding intact records and rewinds `write_pos` to `pos`.
    /// Mid-file corruption ALWAYS fails closed with `error.CorruptOrb1Frame`!
    pub fn replayAllBounded(
        self: *Orb1SpillLog,
        allocator: std.mem.Allocator,
        out: *std.ArrayList(Orb1DecodedRecord),
        max_records: usize,
        max_total_bytes: usize,
    ) !void {
        var pos: u64 = ORB1_FILE_HEADER_SIZE;
        var replayed_recs: usize = 0;
        var replayed_bytes: usize = 0;

        while (pos < self.write_pos) {
            const rem = self.write_pos - pos;
            // Truncated trailing header at EOF: crash-safe recovery of preceding records
            if (rem < ORB1_FRAME_HEADER_SIZE) {
                self.write_pos = pos;
                self.recovered_tail_truncation = true;
                return;
            }

            // Peek header to distinguish a truncated/torn final EOF frame from mid-file corruption
            var peek_hdr: [ORB1_FRAME_HEADER_SIZE]u8 = undefined;
            const pn = try self.file.preadAll(&peek_hdr, pos);
            if (pn != ORB1_FRAME_HEADER_SIZE) {
                self.write_pos = pos;
                self.recovered_tail_truncation = true;
                return;
            }
            const peek_magic = std.mem.readInt(u32, peek_hdr[0..4], .little);
            const peek_tlen = std.mem.readInt(u32, peek_hdr[60..64], .little);
            const is_truncated_tail = (peek_magic == ORB1_FRAME_MAGIC and
                peek_tlen <= MAX_SINGLE_RECORD_TEXT_BYTES and
                rem < @as(u64, ORB1_FRAME_HEADER_SIZE) + @as(u64, peek_tlen));
            if (is_truncated_tail) {
                self.write_pos = pos;
                self.recovered_tail_truncation = true;
                return;
            }
            const is_exact_final_frame = (peek_magic == ORB1_FRAME_MAGIC and
                peek_tlen <= MAX_SINGLE_RECORD_TEXT_BYTES and
                rem == @as(u64, ORB1_FRAME_HEADER_SIZE) + @as(u64, peek_tlen));

            if (replayed_recs >= max_records) return error.ReplayBudgetExceeded;

            const decoded = self.readRecordAt(pos, allocator) catch |err| {
                if (err == error.CorruptOrb1Frame and is_exact_final_frame) {
                    // Torn final frame right at EOF: recover all preceding intact records
                    self.write_pos = pos;
                    self.recovered_tail_truncation = true;
                    return;
                }
                return err;
            };
            errdefer allocator.free(decoded.text);

            const rec_mem = @sizeOf(Orb1DecodedRecord) + decoded.text.len;
            if (replayed_bytes > max_total_bytes or (max_total_bytes - replayed_bytes) < rec_mem) {
                return error.ReplayBudgetExceeded;
            }
            const frame_bytes: u64 = @as(u64, ORB1_FRAME_HEADER_SIZE) + @as(u64, decoded.record.text_len);
            if (self.write_pos - pos < frame_bytes) return error.CorruptOrb1Frame;

            try out.append(decoded);
            replayed_recs += 1;
            replayed_bytes += rec_mem;
            pos += frame_bytes;
        }
    }

    pub fn replayAll(self: *Orb1SpillLog, allocator: std.mem.Allocator, out: *std.ArrayList(Orb1DecodedRecord)) !void {
        return self.replayAllBounded(allocator, out, DEFAULT_MAX_REPLAY_RECORDS, DEFAULT_MAX_REPLAY_BYTES);
    }
};

/// Bounded RAM text arena with clean front eviction and optional ORB1 spill persistence.
pub const TextArena = struct {
    allocator: std.mem.Allocator,
    buf: std.ArrayList(u8),
    max_ram_bytes: usize,
    base_offset: u64 = 0,
    total_evicted_bytes: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, max_ram_bytes: usize) TextArena {
        return .{
            .allocator = allocator,
            .buf = std.ArrayList(u8).init(allocator),
            .max_ram_bytes = @max(max_ram_bytes, 256),
        };
    }

    pub fn deinit(self: *TextArena) void {
        self.buf.deinit();
    }

    pub fn reset(self: *TextArena) void {
        if (self.buf.capacity > @min(self.max_ram_bytes, 64 * 1024)) {
            self.buf.clearAndFree();
        } else {
            self.buf.clearRetainingCapacity();
        }
        self.base_offset = 0;
        self.total_evicted_bytes = 0;
    }

    /// Appends text into bounded RAM arena; evicts oldest front bytes if needed
    /// so `buf.items.len <= max_ram_bytes` always holds. Returns logical offset.
    pub fn append(self: *TextArena, text: []const u8) !u64 {
        const logical_off = self.base_offset + @as(u64, self.buf.items.len);
        if (text.len == 0) return logical_off;

        if (text.len >= self.max_ram_bytes) {
            // Text alone exceeds RAM cap: evict entire RAM window and store tail/skip
            self.total_evicted_bytes += @as(u64, self.buf.items.len);
            self.base_offset += @as(u64, self.buf.items.len);
            self.buf.clearRetainingCapacity();
            // Advance logical offset past the uncached oversized record
            self.total_evicted_bytes += @as(u64, text.len);
            self.base_offset += @as(u64, text.len);
            return logical_off;
        }

        if (self.buf.items.len + text.len > self.max_ram_bytes) {
            // Evict at least enough bytes (plus 25% slack to amortize memmove)
            const overflow = (self.buf.items.len + text.len) - self.max_ram_bytes;
            const slack = self.max_ram_bytes / 4;
            const evict_n = @min(self.buf.items.len, @max(overflow, slack));
            const keep = self.buf.items.len - evict_n;
            if (keep > 0) {
                std.mem.copyForwards(u8, self.buf.items[0..keep], self.buf.items[evict_n..]);
            }
            self.buf.shrinkRetainingCapacity(keep);
            self.base_offset += @as(u64, evict_n);
            self.total_evicted_bytes += @as(u64, evict_n);
        }

        try self.buf.appendSlice(text);
        return logical_off;
    }

    pub fn getRamSlice(self: *const TextArena, logical_offset: u64, text_len: u32) ?[]const u8 {
        if (text_len == 0) return "";
        if (logical_offset < self.base_offset) return null;
        const rel = logical_offset - self.base_offset;
        const buf_len: u64 = @intCast(self.buf.items.len);
        // Overflow-safe subtraction check
        if (rel > buf_len or (buf_len - rel) < @as(u64, text_len)) return null;
        const s: usize = @intCast(rel);
        return self.buf.items[s .. s + @as(usize, text_len)];
    }

    pub fn ramBytesUsed(self: *const TextArena) usize {
        return self.buf.items.len;
    }

    /// Zero-overwrites resident RAM bytes for a hard-forgotten record.
    pub fn redactRange(self: *TextArena, logical_offset: u64, text_len: u32) void {
        if (text_len == 0) return;
        if (logical_offset < self.base_offset) return;
        const rel = logical_offset - self.base_offset;
        const buf_len: u64 = @intCast(self.buf.items.len);
        if (rel >= buf_len) return;
        const s: usize = @intCast(rel);
        const n: usize = @intCast(@min(@as(u64, text_len), buf_len - rel));
        @memset(self.buf.items[s .. s + n], 0);
    }
};

// =============================================================================
// 9. Flat Contiguous Dense Embedding Slab + @Vector(8, f32) 4-Row Unrolled SIMD
// =============================================================================

pub const DenseHit = struct {
    record_id: u32,
    row_idx: u32,
    score: f32,
};

pub fn l2Normalize(vec: []f32) void {
    const Vec8 = @Vector(8, f32);
    var acc: Vec8 = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= vec.len) : (i += 8) {
        const v: Vec8 = vec[i..][0..8].*;
        acc = @mulAdd(Vec8, v, v, acc);
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < vec.len) : (i += 1) {
        sum += vec[i] * vec[i];
    }
    if (!std.math.isFinite(sum) or sum <= 1e-12) return;
    const inv = 1.0 / @sqrt(sum);
    if (!std.math.isFinite(inv)) return;
    const inv_v: Vec8 = @splat(inv);
    i = 0;
    while (i + 8 <= vec.len) : (i += 8) {
        const v: Vec8 = vec[i..][0..8].*;
        vec[i..][0..8].* = v * inv_v;
    }
    while (i < vec.len) : (i += 1) {
        vec[i] *= inv;
    }
}

/// Single-row @Vector(8, f32) NEON SIMD dot-product.
pub fn dotProductSimd(a: []const f32, b: []const f32) f32 {
    const dim = @min(a.len, b.len);
    const Vec8 = @Vector(8, f32);
    var acc: Vec8 = @splat(0.0);
    var d: usize = 0;
    while (d + 8 <= dim) : (d += 8) {
        const av: Vec8 = a[d..][0..8].*;
        const bv: Vec8 = b[d..][0..8].*;
        acc = @mulAdd(Vec8, av, bv, acc);
    }
    var sum: f32 = @reduce(.Add, acc);
    while (d < dim) : (d += 1) {
        sum += a[d] * b[d];
    }
    return sum;
}

/// Flat contiguous L2-normalized embedding slab (`[count * dim]f32`).
/// Uses 4-row unrolled `@Vector(8, f32)` FMA scoring for maximal Cortex-X925
/// NEON throughput + bounded min-heap top-K selection (zero full-N sort!).
pub const DenseSlab = struct {
    data: []const f32,
    dim: usize,
    count: usize,
    record_ids: ?[]const u32 = null,

    pub fn initView(data: []const f32, dim: usize, record_ids: ?[]const u32) DenseSlab {
        const cnt = if (dim == 0) 0 else data.len / dim;
        const safe_cnt = if (record_ids) |ids| @min(cnt, ids.len) else cnt;
        return .{
            .data = data,
            .dim = dim,
            .count = safe_cnt,
            .record_ids = record_ids,
        };
    }

    pub inline fn rowSlice(self: *const DenseSlab, row_idx: usize) []const f32 {
        const base = row_idx * self.dim;
        return self.data[base .. base + self.dim];
    }

    pub inline fn recordIdForRow(self: *const DenseSlab, row_idx: usize) u32 {
        if (self.record_ids) |ids| return ids[row_idx];
        return @intCast(row_idx);
    }

    fn heapPushTopK(heap: []DenseHit, heap_len: *usize, cap: usize, cand: DenseHit) void {
        if (cap == 0) return;
        if (heap_len.* < cap) {
            var pos = heap_len.*;
            heap_len.* += 1;
            heap[pos] = cand;
            while (pos > 0) {
                const p = (pos - 1) >> 1;
                if (heap[pos].score < heap[p].score) {
                    const tmp = heap[pos];
                    heap[pos] = heap[p];
                    heap[p] = tmp;
                    pos = p;
                } else break;
            }
            return;
        }
        if (cand.score <= heap[0].score) return;
        heap[0] = cand;
        var pos: usize = 0;
        while (true) {
            const left = (pos << 1) + 1;
            if (left >= cap) break;
            const right = left + 1;
            var smallest = left;
            if (right < cap and heap[right].score < heap[left].score) smallest = right;
            if (heap[smallest].score < heap[pos].score) {
                const tmp = heap[pos];
                heap[pos] = heap[smallest];
                heap[smallest] = tmp;
                pos = smallest;
            } else break;
        }
    }

    /// 4-row unrolled `@Vector(8, f32)` dot-product top-K retrieval.
    /// Returns number of hits written into `out_hits`, sorted descending by score.
    pub fn scoreTopK(
        self: *const DenseSlab,
        query_vec: []const f32,
        out_hits: []DenseHit,
    ) usize {
        if (self.count == 0 or self.dim == 0 or query_vec.len < self.dim or out_hits.len == 0) {
            return 0;
        }

        const Vec8 = @Vector(8, f32);
        const dim = self.dim;
        const dim8 = dim & ~@as(usize, 7);
        const cap = out_hits.len;
        var heap_len: usize = 0;

        var r: usize = 0;
        while (r + 4 <= self.count) : (r += 4) {
            const base0 = r * dim;
            const base1 = base0 + dim;
            const base2 = base1 + dim;
            const base3 = base2 + dim;
            const row0 = self.data[base0 .. base0 + dim];
            const row1 = self.data[base1 .. base1 + dim];
            const row2 = self.data[base2 .. base2 + dim];
            const row3 = self.data[base3 .. base3 + dim];

            var acc0: Vec8 = @splat(0.0);
            var acc1: Vec8 = @splat(0.0);
            var acc2: Vec8 = @splat(0.0);
            var acc3: Vec8 = @splat(0.0);

            var d: usize = 0;
            while (d < dim8) : (d += 8) {
                const qv: Vec8 = query_vec[d..][0..8].*;
                acc0 = @mulAdd(Vec8, row0[d..][0..8].*, qv, acc0);
                acc1 = @mulAdd(Vec8, row1[d..][0..8].*, qv, acc1);
                acc2 = @mulAdd(Vec8, row2[d..][0..8].*, qv, acc2);
                acc3 = @mulAdd(Vec8, row3[d..][0..8].*, qv, acc3);
            }

            var s0: f32 = @reduce(.Add, acc0);
            var s1: f32 = @reduce(.Add, acc1);
            var s2: f32 = @reduce(.Add, acc2);
            var s3: f32 = @reduce(.Add, acc3);

            while (d < dim) : (d += 1) {
                const q = query_vec[d];
                s0 += row0[d] * q;
                s1 += row1[d] * q;
                s2 += row2[d] * q;
                s3 += row3[d] * q;
            }

            // Fast threshold reject before touching heap when full (ignore NaN/Inf!)
            if (std.math.isFinite(s0) and (heap_len < cap or s0 > out_hits[0].score)) {
                heapPushTopK(out_hits, &heap_len, cap, .{
                    .record_id = self.recordIdForRow(r),
                    .row_idx = @intCast(r),
                    .score = s0,
                });
            }
            if (std.math.isFinite(s1) and (heap_len < cap or s1 > out_hits[0].score)) {
                heapPushTopK(out_hits, &heap_len, cap, .{
                    .record_id = self.recordIdForRow(r + 1),
                    .row_idx = @intCast(r + 1),
                    .score = s1,
                });
            }
            if (std.math.isFinite(s2) and (heap_len < cap or s2 > out_hits[0].score)) {
                heapPushTopK(out_hits, &heap_len, cap, .{
                    .record_id = self.recordIdForRow(r + 2),
                    .row_idx = @intCast(r + 2),
                    .score = s2,
                });
            }
            if (std.math.isFinite(s3) and (heap_len < cap or s3 > out_hits[0].score)) {
                heapPushTopK(out_hits, &heap_len, cap, .{
                    .record_id = self.recordIdForRow(r + 3),
                    .row_idx = @intCast(r + 3),
                    .score = s3,
                });
            }
        }

        while (r < self.count) : (r += 1) {
            const s = dotProductSimd(self.rowSlice(r), query_vec[0..dim]);
            if (std.math.isFinite(s) and (heap_len < cap or s > out_hits[0].score)) {
                heapPushTopK(out_hits, &heap_len, cap, .{
                    .record_id = self.recordIdForRow(r),
                    .row_idx = @intCast(r),
                    .score = s,
                });
            }
        }

        // Sort final top-K descending by score (strict weak ordering even if NaN present!)
        std.sort.pdq(DenseHit, out_hits[0..heap_len], {}, struct {
            fn desc(_: void, a: DenseHit, b: DenseHit) bool {
                const a_nan = std.math.isNan(a.score);
                const b_nan = std.math.isNan(b.score);
                if (a_nan != b_nan) return !a_nan;
                if (!a_nan and a.score != b.score) return a.score > b.score;
                return a.record_id > b.record_id;
            }
        }.desc);

        return heap_len;
    }

    /// Temporally & tombstone-filtered 4-row unrolled `@Vector(8, f32)` dot-product top-K retrieval.
    /// Excludes tombstoned records AND any record with `records[rid].start_tok >= lim` strictly
    /// BEFORE heap selection so forgotten or future records can never displace valid vectors.
    pub fn scoreTopKAsOf(
        self: *const DenseSlab,
        query_vec: []const f32,
        records: []const OrbitalRecord,
        as_of_tokens: ?u64,
        out_hits: []DenseHit,
    ) usize {
        return self.scoreTopKAsOfAbs(query_vec, records, null, as_of_tokens, out_hits);
    }

    pub fn scoreTopKAsOfAbs(
        self: *const DenseSlab,
        query_vec: []const f32,
        records: []const OrbitalRecord,
        record_abs_end_tok: ?[]const u64,
        as_of_tokens: ?u64,
        out_hits: []DenseHit,
    ) usize {
        if (as_of_tokens == null and records.len == 0) return self.scoreTopK(query_vec, out_hits);
        if (self.count == 0 or self.dim == 0 or query_vec.len < self.dim or out_hits.len == 0) {
            return 0;
        }

        const Vec8 = @Vector(8, f32);
        const dim = self.dim;
        const dim8 = dim & ~@as(usize, 7);
        const cap = out_hits.len;
        var heap_len: usize = 0;

        var r: usize = 0;
        while (r + 4 <= self.count) : (r += 4) {
            const base0 = r * dim;
            const base1 = base0 + dim;
            const base2 = base1 + dim;
            const base3 = base2 + dim;
            const row0 = self.data[base0 .. base0 + dim];
            const row1 = self.data[base1 .. base1 + dim];
            const row2 = self.data[base2 .. base2 + dim];
            const row3 = self.data[base3 .. base3 + dim];

            var acc0: Vec8 = @splat(0.0);
            var acc1: Vec8 = @splat(0.0);
            var acc2: Vec8 = @splat(0.0);
            var acc3: Vec8 = @splat(0.0);

            var d: usize = 0;
            while (d < dim8) : (d += 8) {
                const qv: Vec8 = query_vec[d..][0..8].*;
                acc0 = @mulAdd(Vec8, row0[d..][0..8].*, qv, acc0);
                acc1 = @mulAdd(Vec8, row1[d..][0..8].*, qv, acc1);
                acc2 = @mulAdd(Vec8, row2[d..][0..8].*, qv, acc2);
                acc3 = @mulAdd(Vec8, row3[d..][0..8].*, qv, acc3);
            }

            var s0: f32 = @reduce(.Add, acc0);
            var s1: f32 = @reduce(.Add, acc1);
            var s2: f32 = @reduce(.Add, acc2);
            var s3: f32 = @reduce(.Add, acc3);

            while (d < dim) : (d += 1) {
                const q = query_vec[d];
                s0 += row0[d] * q;
                s1 += row1[d] * q;
                s2 += row2[d] * q;
                s3 += row3[d] * q;
            }

            const scores = [4]f32{ s0, s1, s2, s3 };
            inline for (0..4) |k| {
                const sc = scores[k];
                const rid = self.recordIdForRow(r + k);
                if (rid < records.len and
                    (records[rid].flags & RecordFlags.TOMBSTONED) == 0 and
                    (as_of_tokens == null or recordAbsStartPos(records, rid, record_abs_end_tok) < as_of_tokens.?) and
                    std.math.isFinite(sc) and (heap_len < cap or sc > out_hits[0].score))
                {
                    heapPushTopK(out_hits, &heap_len, cap, .{
                        .record_id = rid,
                        .row_idx = @intCast(r + k),
                        .score = sc,
                    });
                }
            }
        }

        while (r < self.count) : (r += 1) {
            const rid = self.recordIdForRow(r);
            if (rid >= records.len) continue;
            if ((records[rid].flags & RecordFlags.TOMBSTONED) != 0) continue;
            if (as_of_tokens) |lim| {
                if (recordAbsStartPos(records, rid, record_abs_end_tok) >= lim) continue;
            }
            const s = dotProductSimd(self.rowSlice(r), query_vec[0..dim]);
            if (std.math.isFinite(s) and (heap_len < cap or s > out_hits[0].score)) {
                heapPushTopK(out_hits, &heap_len, cap, .{
                    .record_id = rid,
                    .row_idx = @intCast(r),
                    .score = s,
                });
            }
        }

        std.sort.pdq(DenseHit, out_hits[0..heap_len], {}, struct {
            fn desc(_: void, a: DenseHit, b: DenseHit) bool {
                const a_nan = std.math.isNan(a.score);
                const b_nan = std.math.isNan(b.score);
                if (a_nan != b_nan) return !a_nan;
                if (!a_nan and a.score != b.score) return a.score > b.score;
                return a.record_id > b.record_id;
            }
        }.desc);

        return heap_len;
    }
};

// =============================================================================
// 10. Hybrid Retrieval Engine (`OrbitalIndex`, 2-Hop Graph, RRF, MMR, Resolver)
// =============================================================================

const POSTING_CHUNK_CAP: usize = 16;
const ENTITY_CHUNK_CAP: usize = 16;
const INVALID_CHUNK: u32 = 0xFFFF_FFFF;

const PostingEntry = struct {
    record_id: u32,
    tf: u16,
    pad: u16 = 0,
};

const PostingChunk = struct {
    entries: [POSTING_CHUNK_CAP]PostingEntry = undefined,
    next: u32 = INVALID_CHUNK,
    prev: u32 = INVALID_CHUNK,
    len: u16 = 0,
    pad: u16 = 0,
};

const TermHeader = struct {
    head_chunk: u32,
    tail_chunk: u32,
    df: u32,
};

const EntityChunk = struct {
    record_ids: [ENTITY_CHUNK_CAP]u32 = undefined,
    next: u32 = INVALID_CHUNK,
    len: u16 = 0,
    pad: u16 = 0,
};

const EntityHeader = struct {
    head_chunk: u32,
    tail_chunk: u32,
    df: u32,
};

pub const OrbitalIndexConfig = struct {
    write_gate: WriteGateConfig = .{},
    segmenter: SegmenterConfig = .{},
    max_ram_text_bytes: usize = 64 * 1024 * 1024,
    max_records: usize = 500_000,
    max_statement_bytes: usize = MAX_SINGLE_RECORD_TEXT_BYTES,
    spill_path: ?[]const u8 = null,
    /// Optional safe base directory confining `spill_path` (single-component leaf inside dir).
    spill_base_dir: ?[]const u8 = null,
    slot_id: u32 = 0,
    spill_max_bytes: u64 = 512 * 1024 * 1024,
    always_spill_on_ingest: bool = false,
    tier_magic: u32 = ORBITAL_TIER_MAGIC,
    tier_commit_hash: u64 = DEFAULT_TIER_COMMIT_HASH,
    /// Logical cold-index token ceiling (4M default for orbital-qsa; 100M for narmer-orbital).
    max_tokens: u32 = MAX_4M_TOKENS,
    /// Optional directory for aligned O_DIRECT 2 MiB NVFP4 KV slab spilling (orbital-qsa).
    kv_slab_dir: ?[]const u8 = null,
    /// Explicit disk cap in bytes for KV slab spill file (0 => 80% free space capped at 24 GiB).
    kv_slab_disk_cap_bytes: u64 = 0,
    /// Hot 2 MiB KV slab budget before cold victims spill to NVMe (0 => disabled).
    kv_slab_hot_budget: usize = 0,
    /// Bytes per 32-token L1 block (119,808 B for Glimmer 1.5 NVFP4 13L x 2H x 128D).
    kv_slab_bytes_per_l1_blk: usize = mflash_io.BYTES_PER_L1_BLK,
    /// Request O_DIRECT on Linux (cleanly falls back on tmpfs / EINVAL).
    kv_slab_try_o_direct: bool = true,
    /// Fail-closed statvfs free-space check before creating backing file.
    kv_slab_check_free_space: bool = true,
    /// Immediately unlink backing file after open (anonymous fd, zero crash leak).
    kv_slab_unlink_on_destroy: bool = true,
};

pub const RetrieveConfig = struct {
    top_k: usize = 32,
    bm25_k1: f32 = 1.2,
    bm25_b: f32 = 0.75,
    heavy_hitter_threshold_ratio: f32 = 0.008,
    heavy_hitter_alpha: f32 = 6.0,
    heavy_hitter_min_dampen: f32 = 0.08,
    max_postings_per_term: u32 = 4096,
    // 2-Hop Entity / Supersede graph parameters
    enable_graph_expansion: bool = true,
    graph_seed_k: usize = 12,
    graph_hop1_k: usize = 12,
    graph_max_entity_degree: u32 = 128,
    hop1_weight: f32 = 0.72,
    hop2_weight: f32 = 0.56,
    query_entity_boost: f32 = 3.5,
    // Supersede chain weighting
    superseded_penalty: f32 = 0.12,
    supersede_forward_boost: f32 = 1.15,
    // RRF parameters
    rrf_k: f32 = 60.0,
    rrf_bm25_weight: f32 = 1.0,
    rrf_dense_weight: f32 = 1.0,
    dense_candidate_k: usize = 64,
    dense_min_score: f32 = 0.15,
    bm25_candidate_k: usize = 64,
    // Document-centered MMR parameters
    enable_mmr: bool = true,
    mmr_lambda: f32 = 0.72,
    recall_mmr_min_gain: f32 = 0.0,
    // Optional strict 64-bit monotonic temporal cutoff applied BEFORE scoring, RRF, and MMR
    as_of_tokens: ?u64 = null,
    // Optional monotonic 64-bit per-record absolute end token table (required for wrapped >100M sessions)
    record_abs_end_tok: ?[]const u64 = null,
    // Optional record IDs to exclude before final candidate pool & MMR (for delta recall)
    exclude_record_ids: ?[]const u32 = null,
};

/// Computes the monotonic 64-bit start token position of `rid` when `abs_end_tok` is supplied,
/// falling back to `records[rid].start_tok` for legacy non-wrapped indices.
pub fn recordAbsStartPos(records: []const OrbitalRecord, rid: u32, abs_end_tok: ?[]const u64) u64 {
    const rec = &records[rid];
    if (abs_end_tok) |ae| {
        if (rid < ae.len) {
            const abs_e = ae[rid];
            if (abs_e > 0) {
                const tok_len: u64 = @max(@as(u64, 1), @as(u64, rec.end_tok -| rec.start_tok));
                return abs_e -| tok_len;
            }
        }
    }
    return @as(u64, rec.start_tok);
}

pub const RetrievalHit = struct {
    record_id: u32,
    score: f32,
    bm25_score: f32 = 0.0,
    dense_score: f32 = 0.0,
    blk_lo: u32,
    blk_hi: u32,
    prev_ctx_blk_lo: u32,
    superseded_by: u32,
    hop_depth: u8 = 0,
};

pub const ResolveConfig = struct {
    block_budget: usize = MAX_FORCED_BLOCKS,
    include_prev_ctx: bool = true,
    /// Hard cap on preceding context blocks expanded per hit so 1 long preceding
    /// statement can NEVER starve the 128-block QSA forced budget.
    max_prev_ctx_blocks_per_hit: u32 = 4,
    merge_adjacent_gap: u32 = 1,
    prefer_active_only: bool = true,
    follow_supersede: bool = true,
};

pub const ResolvedBlocks = struct {
    blocks: [MAX_FORCED_BLOCKS]u32 = [_]u32{0} ** MAX_FORCED_BLOCKS,
    len: usize = 0,

    pub fn slice(self: *const ResolvedBlocks) []const u32 {
        return self.blocks[0..self.len];
    }
};

/// Reusable zero-alloc-per-query scratchpad with O(1) generation-stamped score arrays.
pub const QueryScratch = struct {
    allocator: std.mem.Allocator,
    score_gen: std.ArrayList(u32),
    score_val: std.ArrayList(f32),
    score_hop: std.ArrayList(u8),
    touched: std.ArrayList(u32),
    cur_gen: u32 = 0,

    // Secondary accumulator for multi-query RRF fusion
    rrf_gen: std.ArrayList(u32),
    rrf_val: std.ArrayList(f32),
    rrf_bm25: std.ArrayList(f32),
    rrf_dense: std.ArrayList(f32),
    rrf_hop: std.ArrayList(u8),
    rrf_touched: std.ArrayList(u32),
    cur_rrf_gen: u32 = 0,

    pub fn init(allocator: std.mem.Allocator) QueryScratch {
        return .{
            .allocator = allocator,
            .score_gen = std.ArrayList(u32).init(allocator),
            .score_val = std.ArrayList(f32).init(allocator),
            .score_hop = std.ArrayList(u8).init(allocator),
            .touched = std.ArrayList(u32).init(allocator),
            .rrf_gen = std.ArrayList(u32).init(allocator),
            .rrf_val = std.ArrayList(f32).init(allocator),
            .rrf_bm25 = std.ArrayList(f32).init(allocator),
            .rrf_dense = std.ArrayList(f32).init(allocator),
            .rrf_hop = std.ArrayList(u8).init(allocator),
            .rrf_touched = std.ArrayList(u32).init(allocator),
        };
    }

    pub fn deinit(self: *QueryScratch) void {
        self.score_gen.deinit();
        self.score_val.deinit();
        self.score_hop.deinit();
        self.touched.deinit();
        self.rrf_gen.deinit();
        self.rrf_val.deinit();
        self.rrf_bm25.deinit();
        self.rrf_dense.deinit();
        self.rrf_hop.deinit();
        self.rrf_touched.deinit();
    }

    /// Releases oversized scratch capacity after adversarial/large requests so peak RAM isn't pinned.
    pub fn resetIfOversized(self: *QueryScratch) void {
        if (self.score_gen.capacity > 16384) {
            self.score_gen.clearAndFree();
            self.score_val.clearAndFree();
            self.score_hop.clearAndFree();
            self.touched.clearAndFree();
            self.rrf_gen.clearAndFree();
            self.rrf_val.clearAndFree();
            self.rrf_bm25.clearAndFree();
            self.rrf_dense.clearAndFree();
            self.rrf_hop.clearAndFree();
            self.rrf_touched.clearAndFree();
            self.cur_gen = 0;
            self.cur_rrf_gen = 0;
        } else {
            self.touched.clearRetainingCapacity();
            self.rrf_touched.clearRetainingCapacity();
        }
    }

    pub fn ensureCapacityFor(self: *QueryScratch, n_records: usize) !void {
        if (self.score_gen.items.len < n_records) {
            const old = self.score_gen.items.len;
            try self.score_gen.resize(n_records);
            try self.score_val.resize(n_records);
            try self.score_hop.resize(n_records);
            @memset(self.score_gen.items[old..], 0);
            @memset(self.score_val.items[old..], 0.0);
            @memset(self.score_hop.items[old..], 0);

            try self.rrf_gen.resize(n_records);
            try self.rrf_val.resize(n_records);
            try self.rrf_bm25.resize(n_records);
            try self.rrf_dense.resize(n_records);
            try self.rrf_hop.resize(n_records);
            @memset(self.rrf_gen.items[old..], 0);
            @memset(self.rrf_val.items[old..], 0.0);
            @memset(self.rrf_bm25.items[old..], 0.0);
            @memset(self.rrf_dense.items[old..], 0.0);
            @memset(self.rrf_hop.items[old..], 0);
        }
    }

    fn beginLexical(self: *QueryScratch) void {
        self.cur_gen +%= 1;
        if (self.cur_gen == 0) {
            @memset(self.score_gen.items, 0);
            self.cur_gen = 1;
        }
        self.touched.clearRetainingCapacity();
    }

    fn addLexicalScore(self: *QueryScratch, rec_id: u32, delta: f32, hop: u8) !void {
        const idx: usize = @intCast(rec_id);
        if (self.score_gen.items[idx] != self.cur_gen) {
            self.score_gen.items[idx] = self.cur_gen;
            self.score_val.items[idx] = delta;
            self.score_hop.items[idx] = hop;
            try self.touched.append(rec_id);
        } else {
            self.score_val.items[idx] += delta;
            if (hop < self.score_hop.items[idx]) {
                self.score_hop.items[idx] = hop;
            }
        }
    }

    /// Bounded forward-propagation update (max instead of sum) so a supersede chain
    /// of length N can NEVER inflate `latest_id`'s lexical score by N×.
    fn maxLexicalScore(self: *QueryScratch, rec_id: u32, score: f32, hop: u8) !void {
        const idx: usize = @intCast(rec_id);
        if (self.score_gen.items[idx] != self.cur_gen) {
            self.score_gen.items[idx] = self.cur_gen;
            self.score_val.items[idx] = score;
            self.score_hop.items[idx] = hop;
            try self.touched.append(rec_id);
        } else {
            if (score > self.score_val.items[idx]) {
                self.score_val.items[idx] = score;
            }
            if (hop < self.score_hop.items[idx]) {
                self.score_hop.items[idx] = hop;
            }
        }
    }

    fn beginRrf(self: *QueryScratch) void {
        self.cur_rrf_gen +%= 1;
        if (self.cur_rrf_gen == 0) {
            @memset(self.rrf_gen.items, 0);
            self.cur_rrf_gen = 1;
        }
        self.rrf_touched.clearRetainingCapacity();
    }

    fn addRrf(self: *QueryScratch, rec_id: u32, rrf_delta: f32, bm25_s: f32, dense_s: f32, hop: u8) !void {
        const idx: usize = @intCast(rec_id);
        if (self.rrf_gen.items[idx] != self.cur_rrf_gen) {
            self.rrf_gen.items[idx] = self.cur_rrf_gen;
            self.rrf_val.items[idx] = rrf_delta;
            self.rrf_bm25.items[idx] = bm25_s;
            self.rrf_dense.items[idx] = dense_s;
            self.rrf_hop.items[idx] = hop;
            try self.rrf_touched.append(rec_id);
        } else {
            self.rrf_val.items[idx] += rrf_delta;
            if (bm25_s > self.rrf_bm25.items[idx]) self.rrf_bm25.items[idx] = bm25_s;
            if (dense_s > self.rrf_dense.items[idx]) self.rrf_dense.items[idx] = dense_s;
            if (hop < self.rrf_hop.items[idx]) self.rrf_hop.items[idx] = hop;
        }
    }
};

const ScoredRec = struct {
    record_id: u32,
    score: f32,
    hop: u8,
};

fn descScoredRec(_: void, a: ScoredRec, b: ScoredRec) bool {
    const a_nan = std.math.isNan(a.score);
    const b_nan = std.math.isNan(b.score);
    if (a_nan != b_nan) return !a_nan;
    if (!a_nan and a.score != b.score) return a.score > b.score;
    return a.record_id > b.record_id;
}

/// Core Grace ARM64 Orbital Memory Index + Hybrid Block-Pointer Retriever.
pub const OrbitalIndex = struct {
    allocator: std.mem.Allocator,
    cfg: OrbitalIndexConfig,

    records: std.ArrayList(OrbitalRecord),
    text_arena: TextArena,
    spill_log: ?Orb1SpillLog = null,
    /// Optional heap-owned spill path string (used when per-slot/per-gen paths are generated dynamically).
    spill_path_owned: ?[]u8 = null,

    // Contiguous chunked inverted posting index
    term_map: std.AutoHashMap(u64, TermHeader),
    posting_chunks: std.ArrayList(PostingChunk),
    total_term_count: u64 = 0,

    // Contiguous chunked entity adjacency index + per-record entity & fact-key pools
    entity_map: std.AutoHashMap(u64, EntityHeader),
    entity_chunks: std.ArrayList(EntityChunk),
    record_entities_pool: std.ArrayList(u64),
    fact_keys_pool: std.ArrayList(u64),

    // Latest active record_id for each canonical (entity, attribute) fact key
    fact_latest: std.AutoHashMap(u64, u32),

    // Bounded O(1) Space-Saving heavy-hitter frequency sketch
    heavy_hitters: SpaceSavingSketch,

    // Optional attached L2-normalized dense embedding slab (non-owning view)
    dense_slab: ?DenseSlab = null,
    // Optional record_id -> dense row mapping when dense rows don't match 1:1
    rec_to_dense_row: ?std.AutoHashMap(u32, u32) = null,

    // Stats
    total_ingested_statements: u64 = 0,
    total_skipped_by_gate: u64 = 0,
    total_supersedes_linked: u64 = 0,

    // Cold 2 MiB NVFP4 KV slab spill/recall bridge (orbital-qsa :8086 ONLY)
    kv_slab_pager: ?*mflash_io.DirectSlabPager = null,
    kv_slab_hooks: ?KvSlabHooks = null,
    kv_hot_slabs: std.ArrayList(u32), // index 0 = oldest LRU, last = newest MRU
    kv_spilled_slabs: std.AutoHashMap(u32, void),
    kv_slab_stats: KvSlabStats = .{},

    pub fn init(allocator: std.mem.Allocator, cfg: OrbitalIndexConfig) !OrbitalIndex {
        if (cfg.tier_magic != ORBITAL_TIER_MAGIC or cfg.tier_commit_hash == 0) {
            return error.InvalidTierCommitHash;
        }
        var spill: ?Orb1SpillLog = null;
        if (cfg.spill_path) |p| {
            if (cfg.spill_base_dir) |bdir| {
                try validatePathConfinedToDir(bdir, p);
                const fname = std.fs.path.basename(p);
                var sp = try Orb1SpillLog.openOrCreateInDir(
                    bdir,
                    fname,
                    cfg.spill_max_bytes,
                    cfg.tier_magic,
                    cfg.tier_commit_hash,
                    cfg.slot_id,
                );
                sp.max_tokens = if (cfg.max_tokens > 0) cfg.max_tokens else MAX_4M_TOKENS;
                spill = sp;
            } else {
                var sp = try Orb1SpillLog.openOrCreateForSlot(
                    p,
                    cfg.spill_max_bytes,
                    cfg.tier_magic,
                    cfg.tier_commit_hash,
                    cfg.slot_id,
                );
                sp.max_tokens = if (cfg.max_tokens > 0) cfg.max_tokens else MAX_4M_TOKENS;
                spill = sp;
            }
        }
        errdefer if (spill) |*s| s.close();

        var kv_pager: ?*mflash_io.DirectSlabPager = null;
        if (cfg.kv_slab_dir) |sdir| {
            const default_cap: u64 = 24 * 1024 * 1024 * 1024;
            const disk_cap: u64 = if (cfg.kv_slab_disk_cap_bytes > 0)
                cfg.kv_slab_disk_cap_bytes
            else
                (mflash_io.resolveSafeDiskCapBytes(sdir, default_cap, mflash_io.SLAB_DISK_STRIDE) orelse
                    return error.InsufficientDiskSpace);
            const max_l1: u32 = if (cfg.max_tokens > MAX_4M_TOKENS)
                mflash_io.MAX_100M_L1_BLKS
            else
                mflash_io.MAX_4M_L1_BLKS;
            const p = try allocator.create(mflash_io.DirectSlabPager);
            errdefer allocator.destroy(p);
            p.* = try mflash_io.DirectSlabPager.init(allocator, .{
                .dir_path = sdir,
                .tier_magic = cfg.tier_magic,
                .tier_commit_hash = cfg.tier_commit_hash,
                .disk_cap_bytes = disk_cap,
                .max_hot_slabs = cfg.kv_slab_hot_budget,
                .bytes_per_l1_blk = if (cfg.kv_slab_bytes_per_l1_blk > 0) cfg.kv_slab_bytes_per_l1_blk else mflash_io.BYTES_PER_L1_BLK,
                .max_l1_blks = max_l1,
                .try_o_direct = cfg.kv_slab_try_o_direct,
                .unlink_on_destroy = cfg.kv_slab_unlink_on_destroy,
                .check_disk_free_space = cfg.kv_slab_check_free_space,
            });
            kv_pager = p;
        }
        errdefer if (kv_pager) |p| {
            p.deinit();
            allocator.destroy(p);
        };

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .records = std.ArrayList(OrbitalRecord).init(allocator),
            .text_arena = TextArena.init(allocator, cfg.max_ram_text_bytes),
            .spill_log = spill,
            .spill_path_owned = null,
            .term_map = std.AutoHashMap(u64, TermHeader).init(allocator),
            .posting_chunks = std.ArrayList(PostingChunk).init(allocator),
            .entity_map = std.AutoHashMap(u64, EntityHeader).init(allocator),
            .entity_chunks = std.ArrayList(EntityChunk).init(allocator),
            .record_entities_pool = std.ArrayList(u64).init(allocator),
            .fact_keys_pool = std.ArrayList(u64).init(allocator),
            .fact_latest = std.AutoHashMap(u64, u32).init(allocator),
            .heavy_hitters = SpaceSavingSketch.init(),
            .kv_slab_pager = kv_pager,
            .kv_hot_slabs = std.ArrayList(u32).init(allocator),
            .kv_spilled_slabs = std.AutoHashMap(u32, void).init(allocator),
        };
    }

    pub fn deinit(self: *OrbitalIndex) void {
        if (self.kv_slab_pager) |p| {
            p.evictSlot(@intCast(self.cfg.slot_id));
            p.deinit();
            self.allocator.destroy(p);
            self.kv_slab_pager = null;
        }
        self.kv_hot_slabs.deinit();
        self.kv_spilled_slabs.deinit();
        if (self.spill_log) |*s| s.close();
        if (self.spill_path_owned) |p| self.allocator.free(p);
        if (self.rec_to_dense_row) |*m| m.deinit();
        self.records.deinit();
        self.text_arena.deinit();
        self.term_map.deinit();
        self.posting_chunks.deinit();
        self.entity_map.deinit();
        self.entity_chunks.deinit();
        self.record_entities_pool.deinit();
        self.fact_keys_pool.deinit();
        self.fact_latest.deinit();
    }

    pub fn reset(self: *OrbitalIndex) void {
        const shrink_thresh: usize = 4096;
        if (self.records.capacity > shrink_thresh) {
            self.records.clearAndFree();
        } else {
            self.records.clearRetainingCapacity();
        }
        self.text_arena.reset();
        if (self.term_map.capacity() > shrink_thresh) {
            self.term_map.clearAndFree();
        } else {
            self.term_map.clearRetainingCapacity();
        }
        if (self.posting_chunks.capacity > shrink_thresh) {
            self.posting_chunks.clearAndFree();
        } else {
            self.posting_chunks.clearRetainingCapacity();
        }
        if (self.entity_map.capacity() > shrink_thresh) {
            self.entity_map.clearAndFree();
        } else {
            self.entity_map.clearRetainingCapacity();
        }
        if (self.entity_chunks.capacity > shrink_thresh) {
            self.entity_chunks.clearAndFree();
        } else {
            self.entity_chunks.clearRetainingCapacity();
        }
        if (self.record_entities_pool.capacity > shrink_thresh) {
            self.record_entities_pool.clearAndFree();
        } else {
            self.record_entities_pool.clearRetainingCapacity();
        }
        if (self.fact_keys_pool.capacity > shrink_thresh) {
            self.fact_keys_pool.clearAndFree();
        } else {
            self.fact_keys_pool.clearRetainingCapacity();
        }
        if (self.fact_latest.capacity() > shrink_thresh) {
            self.fact_latest.clearAndFree();
        } else {
            self.fact_latest.clearRetainingCapacity();
        }
        self.heavy_hitters.reset();
        self.total_term_count = 0;
        self.dense_slab = null;
        if (self.rec_to_dense_row) |*m| {
            m.deinit();
            self.rec_to_dense_row = null;
        }
        self.total_ingested_statements = 0;
        self.total_skipped_by_gate = 0;
        self.total_supersedes_linked = 0;
        self.kv_hot_slabs.clearRetainingCapacity();
        self.kv_spilled_slabs.clearRetainingCapacity();
        self.kv_slab_stats = .{};
        if (self.kv_slab_pager) |p| {
            p.evictSlot(@intCast(self.cfg.slot_id));
        }
    }

    /// Attaches external `spill_slab` / `load_slab` callbacks (e.g. CUDA GlimmerNvmeKvPager)
    /// and sets the hot 2 MiB GPU slab budget for `orbital-qsa` eviction/recall.
    pub fn attachKvSlabHooks(self: *OrbitalIndex, hooks: KvSlabHooks, hot_budget: usize) void {
        self.kv_slab_hooks = hooks;
        self.cfg.kv_slab_hot_budget = hot_budget;
    }

    pub fn l1BlkToKvSlab(self: *const OrbitalIndex, blk_id: u32) u32 {
        const blk_b: u64 = @intCast(if (self.cfg.kv_slab_bytes_per_l1_blk > 0) self.cfg.kv_slab_bytes_per_l1_blk else mflash_io.BYTES_PER_L1_BLK);
        const slab_b: u64 = @intCast(mflash_io.SLAB_BYTES);
        const prod: u64 = @as(u64, blk_id) *| blk_b;
        const s: u64 = prod / slab_b;
        return if (s > std.math.maxInt(u32)) std.math.maxInt(u32) else @intCast(s);
    }

    fn pickKvHotVictimIdx(self: *const OrbitalIndex) usize {
        // Protect Sink slab 0 whenever another non-sink hot slab exists.
        if (self.kv_hot_slabs.items.len > 1 and self.kv_hot_slabs.items[0] == 0) {
            return 1;
        }
        return 0;
    }

    fn removeKvHotSlab(self: *OrbitalIndex, slab_idx: u32) void {
        for (self.kv_hot_slabs.items, 0..) |s, i| {
            if (s == slab_idx) {
                _ = self.kv_hot_slabs.orderedRemove(i);
                return;
            }
        }
    }

    fn evictOneHotKvSlab(self: *OrbitalIndex) !void {
        if (self.kv_hot_slabs.items.len == 0) return;
        const vic_pos = self.pickKvHotVictimIdx();
        const vic_slab = self.kv_hot_slabs.items[vic_pos];
        const sid: i32 = @intCast(self.cfg.slot_id);

        if (self.kv_slab_hooks) |hooks| {
            if (hooks.spill_slab) |spill_fn| {
                if (!spill_fn(hooks.ctx, sid, vic_slab)) {
                    self.kv_slab_stats.spill_failures += 1;
                    return error.IoFailed;
                }
                self.kv_slab_stats.spills += 1;
                _ = self.kv_hot_slabs.orderedRemove(vic_pos);
                try self.kv_spilled_slabs.put(vic_slab, {});
                return;
            }
        }
        if (self.kv_slab_pager) |pager| {
            // When backed by DirectSlabPager with payload data resident in pager hot cache,
            // spillSlab is triggered via putHotSlab/loadSlab; if tracking-only metadata, record eviction.
            if (pager.isSpilled(sid, vic_slab)) {
                _ = self.kv_hot_slabs.orderedRemove(vic_pos);
                try self.kv_spilled_slabs.put(vic_slab, {});
                return;
            }
            // If DirectSlabPager holds this slab resident, spill it directly to O_DIRECT NVMe.
            if (pager.isResident(sid, vic_slab)) {
                const tmp = try self.allocator.alignedAlloc(u8, mflash_io.DIRECT_ALIGN, mflash_io.SLAB_BYTES);
                defer self.allocator.free(tmp);
                try pager.loadSlab(sid, vic_slab, tmp);
                try pager.spillSlab(sid, vic_slab, tmp);
                self.kv_slab_stats.spills += 1;
            }
            _ = self.kv_hot_slabs.orderedRemove(vic_pos);
            try self.kv_spilled_slabs.put(vic_slab, {});
            return;
        }
        _ = self.kv_hot_slabs.orderedRemove(vic_pos);
        try self.kv_spilled_slabs.put(vic_slab, {});
    }

    /// Marks `slab_idx` hot in GPU slab budget (optionally storing its 2 MiB NVFP4 payload
    /// in `kv_slab_pager`). When hot budget fills, spills the cold LRU victim (Sink-0 protected)
    /// via `kv_slab_pager.spillSlab` / `kv_slab_hooks.spill_slab`.
    pub fn recordKvSlabHot(self: *OrbitalIndex, slab_idx: u32, payload_opt: ?[]const u8) !void {
        const sid: i32 = @intCast(self.cfg.slot_id);
        if (payload_opt) |payload| {
            if (self.kv_slab_pager) |pager| {
                const before_spills = pager.stats().slabs_spilled;
                try pager.putHotSlab(sid, slab_idx, payload);
                const after_spills = pager.stats().slabs_spilled;
                if (after_spills > before_spills) {
                    self.kv_slab_stats.spills += (after_spills - before_spills);
                }
            }
        }

        // Check if already tracked hot.
        for (self.kv_hot_slabs.items, 0..) |s, i| {
            if (s == slab_idx) {
                _ = self.kv_hot_slabs.orderedRemove(i);
                try self.kv_hot_slabs.append(slab_idx);
                self.kv_slab_stats.hot_hits += 1;
                return;
            }
        }

        if (self.cfg.kv_slab_hot_budget > 0) {
            while (self.kv_hot_slabs.items.len >= self.cfg.kv_slab_hot_budget) {
                try self.evictOneHotKvSlab();
            }
        }
        _ = self.kv_spilled_slabs.remove(slab_idx);
        try self.kv_hot_slabs.append(slab_idx);
    }

    /// Explicitly spills one 2 MiB NVFP4 KV slab via `DirectSlabPager` / `KvSlabHooks`.
    pub fn spillKvSlab(self: *OrbitalIndex, slab_idx: u32, payload: []const u8) !void {
        const sid: i32 = @intCast(self.cfg.slot_id);
        if (self.kv_slab_pager) |pager| {
            try pager.spillSlab(sid, slab_idx, payload);
        }
        if (self.kv_slab_hooks) |hooks| {
            if (hooks.spill_slab) |spill_fn| {
                if (!spill_fn(hooks.ctx, sid, slab_idx)) {
                    self.kv_slab_stats.spill_failures += 1;
                    return error.IoFailed;
                }
            }
        }
        self.removeKvHotSlab(slab_idx);
        try self.kv_spilled_slabs.put(slab_idx, {});
        self.kv_slab_stats.spills += 1;
    }

    /// Loads (or prefetches when `out_buf_opt == null`) one cold 2 MiB NVFP4 KV slab
    /// with fail-closed CRC32C verification before marking it hot.
    pub fn loadKvSlab(self: *OrbitalIndex, slab_idx: u32, out_buf_opt: ?[]u8) !void {
        const sid: i32 = @intCast(self.cfg.slot_id);
        if (self.kv_slab_pager) |pager| {
            if (out_buf_opt) |out_buf| {
                pager.loadSlab(sid, slab_idx, out_buf) catch |err| {
                    if (err == error.CorruptCrc) self.kv_slab_stats.crc_errors += 1;
                    return err;
                };
            } else {
                pager.prefetchSlab(sid, slab_idx) catch |err| {
                    if (err == error.CorruptCrc) self.kv_slab_stats.crc_errors += 1;
                    return err;
                };
            }
        }
        if (self.kv_slab_hooks) |hooks| {
            if (hooks.load_slab) |load_fn| {
                if (!load_fn(hooks.ctx, sid, slab_idx)) {
                    return error.IoFailed;
                }
            }
        }
        if (self.cfg.kv_slab_hot_budget > 0) {
            while (self.kv_hot_slabs.items.len >= self.cfg.kv_slab_hot_budget) {
                if (self.kv_hot_slabs.items.len == 1 and self.kv_hot_slabs.items[0] == slab_idx) break;
                try self.evictOneHotKvSlab();
            }
        }
        self.removeKvHotSlab(slab_idx);
        _ = self.kv_spilled_slabs.remove(slab_idx);
        try self.kv_hot_slabs.append(slab_idx);
        self.kv_slab_stats.loads += 1;
    }

    /// Ensures all 2 MiB KV slabs backing the resolved L1 `blocks` are loaded hot
    /// via `load_slab` / `prefetchSlab`. Fails closed on CRC32C corruption.
    pub fn ensureBlocksResident(self: *OrbitalIndex, blocks: []const u32) !usize {
        if (blocks.len == 0) return 0;
        if (self.kv_slab_pager == null and self.kv_slab_hooks == null) return 0;
        const sid: i32 = @intCast(self.cfg.slot_id);
        var loaded_cnt: usize = 0;

        if (self.kv_slab_pager) |pager| {
            const needed = try pager.planPrefetchForSelBlks(
                self.allocator,
                blocks,
                sid,
                self.cfg.kv_slab_bytes_per_l1_blk,
            );
            defer self.allocator.free(needed);
            for (needed) |s_idx| {
                try self.loadKvSlab(s_idx, null);
                loaded_cnt += 1;
            }
            return loaded_cnt;
        }

        const blk_b: u64 = @intCast(if (self.cfg.kv_slab_bytes_per_l1_blk > 0) self.cfg.kv_slab_bytes_per_l1_blk else mflash_io.BYTES_PER_L1_BLK);
        const slab_b: u64 = @intCast(mflash_io.SLAB_BYTES);
        var seen = std.AutoHashMap(u32, void).init(self.allocator);
        defer seen.deinit();
        for (blocks) |b32| {
            const byte_beg: u64 = @as(u64, b32) *| blk_b;
            const byte_end: u64 = byte_beg +| blk_b -| 1;
            const s_beg: u64 = byte_beg / slab_b;
            const s_end_excl: u64 = (byte_end / slab_b) +| 1;
            var s: u64 = s_beg;
            while (s < s_end_excl and s <= std.math.maxInt(u32)) : (s += 1) {
                const s32: u32 = @intCast(s);
                if (seen.contains(s32)) continue;
                try seen.put(s32, {});
                if (self.kv_spilled_slabs.contains(s32)) {
                    try self.loadKvSlab(s32, null);
                    loaded_cnt += 1;
                }
            }
        }
        return loaded_cnt;
    }

    pub fn attachDenseSlab(self: *OrbitalIndex, slab: DenseSlab) !void {
        self.dense_slab = slab;
        if (self.rec_to_dense_row) |*m| {
            m.deinit();
            self.rec_to_dense_row = null;
        }
        if (slab.record_ids) |ids| {
            var map = std.AutoHashMap(u32, u32).init(self.allocator);
            errdefer map.deinit();
            try map.ensureTotalCapacity(@intCast(ids.len));
            for (ids, 0..) |rid, row_i| {
                try map.put(rid, @intCast(row_i));
            }
            self.rec_to_dense_row = map;
        }
    }

    pub fn recordCount(self: *const OrbitalIndex) usize {
        return self.records.items.len;
    }

    pub fn getRecord(self: *const OrbitalIndex, record_id: u32) ?*const OrbitalRecord {
        if (record_id >= self.records.items.len) return null;
        return &self.records.items[record_id];
    }

    /// Reads a record's text from RAM arena (fast path) or verifies/reads from ORB1 spill log.
    /// Caller owns returned slice ONLY if `allocated_out.* == true`.
    pub fn readRecordText(
        self: *OrbitalIndex,
        record_id: u32,
        allocator: std.mem.Allocator,
        allocated_out: *bool,
    ) !?[]const u8 {
        allocated_out.* = false;
        if (record_id >= self.records.items.len) return null;
        const rec = &self.records.items[record_id];
        if ((rec.flags & RecordFlags.TOMBSTONED) != 0) return null;
        if (self.text_arena.getRamSlice(rec.text_offset, rec.text_len)) |ram| {
            return ram;
        }
        if ((rec.flags & RecordFlags.SPILLED_TO_DISK) != 0) {
            if (self.spill_log) |*log| {
                const decoded = try log.readRecordAtExpected(rec.spill_file_offset, record_id, allocator);
                allocated_out.* = true;
                return decoded.text;
            }
        }
        return null;
    }

    pub inline fn isTombstoned(self: *const OrbitalIndex, record_id: u32) bool {
        if (record_id >= self.records.items.len) return true;
        return (self.records.items[record_id].flags & RecordFlags.TOMBSTONED) != 0;
    }

    pub inline fn isPinned(self: *const OrbitalIndex, record_id: u32) bool {
        if (record_id >= self.records.items.len) return false;
        const f = self.records.items[record_id].flags;
        return (f & RecordFlags.TOMBSTONED) == 0 and (f & RecordFlags.PINNED) != 0;
    }

    pub inline fn isOwnerVerified(self: *const OrbitalIndex, record_id: u32) bool {
        if (record_id >= self.records.items.len) return false;
        const f = self.records.items[record_id].flags;
        return (f & RecordFlags.TOMBSTONED) == 0 and (f & RecordFlags.OWNER_VERIFIED) != 0;
    }

    /// Sets or clears `PINNED` (and optionally `OWNER_VERIFIED` for PROV==0 consolidation) on a live record.
    pub fn pinRecord(self: *OrbitalIndex, record_id: u32, pinned: bool, owner_verified: bool) !void {
        if (record_id >= self.records.items.len) return error.RecordNotFound;
        const rec = &self.records.items[record_id];
        if ((rec.flags & RecordFlags.TOMBSTONED) != 0) return error.RecordTombstoned;
        if (pinned) {
            rec.flags |= RecordFlags.PINNED;
            if (owner_verified) rec.flags |= RecordFlags.OWNER_VERIFIED;
        } else {
            rec.flags &= ~RecordFlags.PINNED;
            if (!owner_verified) rec.flags &= ~RecordFlags.OWNER_VERIFIED;
        }
    }

    /// Hard-forgets a record (GDPR delete): marks TOMBSTONED, zeros RAM text arena bytes and
    /// on-disk ORB1 spill payload bytes, detaches from `fact_latest`, and renders the record
    /// completely invisible to lexical, graph, supersede, and dense retrieval.
    pub fn forgetRecord(self: *OrbitalIndex, record_id: u32) bool {
        if (record_id >= self.records.items.len) return false;
        const rec = &self.records.items[record_id];
        if ((rec.flags & RecordFlags.TOMBSTONED) != 0) return false;

        // Scrub `fact_latest` entries pointing to this forgotten record
        if ((rec.flags & RecordFlags.HAS_FACT_KEY) != 0 and rec.entity_hash_hi != 0) {
            if (self.fact_latest.get(rec.entity_hash_hi)) |cur_latest| {
                if (cur_latest == record_id) _ = self.fact_latest.remove(rec.entity_hash_hi);
            }
        }
        const fks = self.recordFactKeysSlice(rec);
        for (fks) |fk| {
            if (self.fact_latest.get(fk)) |cur_latest| {
                if (cur_latest == record_id) _ = self.fact_latest.remove(fk);
            }
        }

        // Zero RAM bytes & on-disk spill payload bytes immediately
        self.text_arena.redactRange(rec.text_offset, rec.text_len);
        if ((rec.flags & RecordFlags.SPILLED_TO_DISK) != 0 and rec.spill_file_offset > 0 and rec.text_len > 0) {
            if (self.spill_log) |*log| {
                log.redactPayloadAt(rec.spill_file_offset, rec.text_len);
            }
        }

        rec.flags |= RecordFlags.TOMBSTONED;
        rec.flags &= ~(RecordFlags.PINNED | RecordFlags.OWNER_VERIFIED | RecordFlags.SPILLED_TO_DISK);
        rec.text_len = 0;
        rec.spill_file_offset = 0;
        rec.term_count = 0;
        rec.ent_len = 0;
        rec.fact_key_len = 0;
        rec.superseded_by = NO_SUPERSEDE;
        return true;
    }

    /// Appends a zeroed `TOMBSTONED` slot preserving 1:1 `record_id == records.items.len`
    /// alignment across cold disk reload (never indexes text, postings, entities, or spill).
    pub fn appendTombstonedPlaceholder(self: *OrbitalIndex) !u32 {
        if (self.records.items.len >= self.cfg.max_records) return error.OutOfMemory;
        const rid: u32 = @intCast(self.records.items.len);
        try self.records.append(.{
            .record_id = rid,
            .role = .document,
            .flags = RecordFlags.TOMBSTONED,
            .doc_id = 0,
            .turn_id = 0,
            .start_tok = 0,
            .end_tok = 0,
            .blk_lo = 0,
            .blk_hi = 0,
            .prev_ctx_blk_lo = 0,
            .surprisal_nll = 0.0,
            .superseded_by = NO_SUPERSEDE,
        });
        return rid;
    }

    /// Explicitly marks `old_record_id` as superseded by `new_record_id` (`new_record_id > old_record_id`).
    /// Preserves temporal `as_of_tokens` semantics: queries strictly before `new_record.start_tok`
    /// still resolve `old_record_id`, while current queries forward-propagate to `new_record_id`.
    pub fn supersedeRecord(self: *OrbitalIndex, old_record_id: u32, new_record_id: u32) !void {
        if (old_record_id >= self.records.items.len or new_record_id >= self.records.items.len) {
            return error.RecordNotFound;
        }
        if (new_record_id <= old_record_id) return error.InvalidSupersedeOrder;
        if (self.isTombstoned(old_record_id) or self.isTombstoned(new_record_id)) {
            return error.RecordTombstoned;
        }
        const old_rec = &self.records.items[old_record_id];
        old_rec.superseded_by = new_record_id;
        // Propagate fact_latest mapping so O(1) supersede resolution tracks explicit edges too
        if ((old_rec.flags & RecordFlags.HAS_FACT_KEY) != 0 and old_rec.entity_hash_hi != 0) {
            try self.fact_latest.put(old_rec.entity_hash_hi, new_record_id);
        }
        const fks = self.recordFactKeysSlice(old_rec);
        for (fks) |fk| {
            try self.fact_latest.put(fk, new_record_id);
        }
    }

    fn appendTermPosting(self: *OrbitalIndex, term_hash: u64, record_id: u32, tf: u16) !void {
        // Reserve chunk storage BEFORE mutating `term_map` so OOM can NEVER leave an
        // uninitialized `TermHeader` (`head_chunk = 0xaaaaaaaa`) in `term_map`!
        try self.posting_chunks.ensureUnusedCapacity(1);
        const gop = try self.term_map.getOrPut(term_hash);
        if (!gop.found_existing) {
            const cidx: u32 = @intCast(self.posting_chunks.items.len);
            var chunk = PostingChunk{};
            chunk.entries[0] = .{ .record_id = record_id, .tf = tf };
            chunk.len = 1;
            self.posting_chunks.appendAssumeCapacity(chunk);
            gop.value_ptr.* = .{
                .head_chunk = cidx,
                .tail_chunk = cidx,
                .df = 1,
            };
            return;
        }

        const hdr = gop.value_ptr;
        hdr.df +|= 1;
        const tail = &self.posting_chunks.items[hdr.tail_chunk];
        if (tail.len < POSTING_CHUNK_CAP) {
            tail.entries[tail.len] = .{ .record_id = record_id, .tf = tf };
            tail.len += 1;
            return;
        }

        const prev_tail_idx = hdr.tail_chunk;
        const new_cidx: u32 = @intCast(self.posting_chunks.items.len);
        var new_chunk = PostingChunk{ .prev = prev_tail_idx };
        new_chunk.entries[0] = .{ .record_id = record_id, .tf = tf };
        new_chunk.len = 1;
        self.posting_chunks.appendAssumeCapacity(new_chunk);
        self.posting_chunks.items[prev_tail_idx].next = new_cidx;
        hdr.tail_chunk = new_cidx;
    }

    fn appendEntityPosting(self: *OrbitalIndex, ent_hash: u64, record_id: u32) !void {
        // Reserve chunk storage BEFORE mutating `entity_map` so OOM can NEVER leave an
        // uninitialized `EntityHeader` (`head_chunk = 0xaaaaaaaa`) in `entity_map`!
        try self.entity_chunks.ensureUnusedCapacity(1);
        const gop = try self.entity_map.getOrPut(ent_hash);
        if (!gop.found_existing) {
            const cidx: u32 = @intCast(self.entity_chunks.items.len);
            var chunk = EntityChunk{};
            chunk.record_ids[0] = record_id;
            chunk.len = 1;
            self.entity_chunks.appendAssumeCapacity(chunk);
            gop.value_ptr.* = .{
                .head_chunk = cidx,
                .tail_chunk = cidx,
                .df = 1,
            };
            return;
        }

        const hdr = gop.value_ptr;
        hdr.df +|= 1;
        const tail = &self.entity_chunks.items[hdr.tail_chunk];
        if (tail.len < ENTITY_CHUNK_CAP) {
            tail.record_ids[tail.len] = record_id;
            tail.len += 1;
            return;
        }

        const prev_tail_idx = hdr.tail_chunk;
        const new_cidx: u32 = @intCast(self.entity_chunks.items.len);
        var new_chunk = EntityChunk{};
        new_chunk.record_ids[0] = record_id;
        new_chunk.len = 1;
        self.entity_chunks.appendAssumeCapacity(new_chunk);
        self.entity_chunks.items[prev_tail_idx].next = new_cidx;
        hdr.tail_chunk = new_cidx;
    }

    /// Ingests a single pre-segmented statement with exact `[start_tok, end_tok]` and
    /// preceding context QSA block `prev_ctx_blk_lo`. Returns `record_id` if admitted
    /// by the NLL surprisal & factual write gate, or `null` if skipped as filler.
    pub fn ingestStatement(
        self: *OrbitalIndex,
        role: RecordRole,
        turn_id: u32,
        doc_id: u16,
        text: []const u8,
        start_tok: u32,
        end_tok: u32,
        prev_ctx_blk_lo: u32,
        surprisal_nll: f32,
    ) !?u32 {
        if (text.len > self.cfg.max_statement_bytes or text.len > MAX_SINGLE_RECORD_TEXT_BYTES) {
            return error.RecordTextTooLarge;
        }
        if (self.records.items.len >= self.cfg.max_records) {
            return error.IndexCapacityExceeded;
        }

        const facts = extractFacts(text);
        const gate = evaluateWriteGate(role, text, surprisal_nll, &facts, self.cfg.write_gate);
        if (!gate.admit) {
            self.total_skipped_by_gate += 1;
            return null;
        }

        const record_id: u32 = @intCast(self.records.items.len);
        const max_tok = if (self.cfg.max_tokens > 0) self.cfg.max_tokens else MAX_4M_TOKENS;
        const clamped_start = @min(start_tok, max_tok);
        const clamped_end = @max(clamped_start, @min(end_tok, max_tok));
        const blk_lo = tokToL1Blk(clamped_start);
        const last_tok = if (clamped_end > clamped_start) clamped_end - 1 else clamped_start;
        const blk_hi = @max(blk_lo, tokToL1Blk(last_tok));
        const safe_prev_ctx = @min(prev_ctx_blk_lo, blk_lo);
        const safe_surprisal: f32 = if (std.math.isFinite(surprisal_nll)) surprisal_nll else 0.0;

        // Tokenize BEFORE mutating any container (also pre-reserves below so OOM leaves 0 zombie state!)
        var bag = TokenBag{};
        tokenizeIntoBag(text, &bag, null);

        // Pre-reserve ALL index structures before mutating `records`, `text_arena`, or postings!
        try self.records.ensureUnusedCapacity(1);
        try self.record_entities_pool.ensureUnusedCapacity(facts.n_entities);
        try self.fact_keys_pool.ensureUnusedCapacity(facts.n_fact_keys);
        try self.term_map.ensureUnusedCapacity(@intCast(bag.len));
        try self.posting_chunks.ensureUnusedCapacity(bag.len);
        try self.entity_map.ensureUnusedCapacity(@intCast(facts.n_entities));
        try self.entity_chunks.ensureUnusedCapacity(facts.n_entities);
        try self.fact_latest.ensureUnusedCapacity(@intCast(facts.n_fact_keys));

        // Entity fingerprint lo/hi (mark HAS_FACT_KEY so entity_hash_hi is never conflated with non-fact entity!)
        var ent_lo: u64 = 0;
        var ent_hi: u64 = 0;
        var rec_flags = facts.flags;
        if (facts.n_entities > 0) ent_lo = facts.entity_hashes[0];
        if (facts.n_fact_keys > 0) {
            ent_hi = facts.fact_key_hashes[0];
            rec_flags |= RecordFlags.HAS_FACT_KEY;
        } else if (facts.n_entities > 1) {
            ent_hi = facts.entity_hashes[1];
        }

        // Store text in bounded RAM arena (+ optional ORB1 spill)
        const text_off = try self.text_arena.append(text);
        const ent_pool_start: u32 = @intCast(self.record_entities_pool.items.len);
        for (facts.entity_hashes[0..facts.n_entities]) |eh| {
            self.record_entities_pool.appendAssumeCapacity(eh);
        }
        const fk_pool_start: u32 = @intCast(self.fact_keys_pool.items.len);
        for (facts.fact_key_hashes[0..facts.n_fact_keys]) |fkh| {
            self.fact_keys_pool.appendAssumeCapacity(fkh);
        }

        // Update heavy-hitter frequency sketch now that allocation cannot fail
        for (0..bag.len) |ti| {
            var c: u16 = 0;
            while (c < bag.tfs[ti]) : (c += 1) {
                self.heavy_hitters.observe(bag.hashes[ti]);
            }
        }

        var rec = OrbitalRecord{
            .record_id = record_id,
            .role = role,
            .flags = rec_flags,
            .doc_id = doc_id,
            .turn_id = turn_id,
            .start_tok = clamped_start,
            .end_tok = clamped_end,
            .blk_lo = blk_lo,
            .blk_hi = blk_hi,
            .prev_ctx_blk_lo = safe_prev_ctx,
            .surprisal_nll = safe_surprisal,
            .superseded_by = NO_SUPERSEDE,
            .entity_hash_lo = ent_lo,
            .entity_hash_hi = ent_hi,
            .text_offset = text_off,
            .text_len = @intCast(@min(text.len, std.math.maxInt(u32))),
            .term_count = @max(bag.total_terms, 1),
            .ent_len = @intCast(facts.n_entities),
            .ent_pool_start = ent_pool_start,
            .fact_key_len = @intCast(facts.n_fact_keys),
            .fact_key_pool_start = fk_pool_start,
        };

        // Optional ORB1 disk persistence (overflow-safe 75% threshold check!)
        if (self.spill_log) |*log| {
            const threshold_75 = (self.text_arena.max_ram_bytes / 4) * 3;
            const need_spill = self.cfg.always_spill_on_ingest or
                (self.text_arena.getRamSlice(text_off, rec.text_len) == null) or
                (self.text_arena.ramBytesUsed() >= threshold_75);
            if (need_spill and text.len <= MAX_SINGLE_RECORD_TEXT_BYTES) {
                if (log.appendRecord(&rec, text)) |f_off| {
                    rec.flags |= RecordFlags.SPILLED_TO_DISK;
                    rec.spill_file_offset = f_off;
                } else |_| {
                    // Spill file full: stay gracefully bounded in RAM without crashing ingest
                }
            }
        }

        self.records.appendAssumeCapacity(rec);
        self.total_term_count += @as(u64, rec.term_count);
        self.total_ingested_statements += 1;

        // Index term postings (capacity pre-reserved above -> infallible)
        for (0..bag.len) |ti| {
            self.appendTermPosting(bag.hashes[ti], record_id, bag.tfs[ti]) catch unreachable;
        }

        // Index entity graph postings (capacity pre-reserved above -> infallible)
        for (facts.entity_hashes[0..facts.n_entities]) |eh| {
            self.appendEntityPosting(eh, record_id) catch unreachable;
        }

        // Link supersede chains for matching (entity, attribute) fact keys
        for (facts.fact_key_hashes[0..facts.n_fact_keys]) |fkh| {
            const gop = self.fact_latest.getOrPutAssumeCapacity(fkh);
            if (gop.found_existing) {
                const old_id = gop.value_ptr.*;
                if (old_id < record_id and self.records.items[old_id].superseded_by == NO_SUPERSEDE) {
                    self.records.items[old_id].superseded_by = record_id;
                    self.total_supersedes_linked += 1;
                }
            }
            gop.value_ptr.* = record_id;
        }

        // Notify cold KV slab residency tracker so hot GPU slab budget spills cold slabs via nvme_pager
        if (self.cfg.kv_slab_hot_budget > 0 and (self.kv_slab_hooks != null or self.kv_slab_pager != null)) {
            const s_lo = self.l1BlkToKvSlab(rec.blk_lo);
            const s_hi = self.l1BlkToKvSlab(rec.blk_hi);
            var s_cur: u32 = s_lo;
            while (s_cur <= s_hi) : (s_cur += 1) {
                self.recordKvSlabHot(s_cur, null) catch |err| {
                    // Fail-soft on ingest if backing disk is full or callback declined spill
                    if (err != error.SpillCapacityExceeded and err != error.IoFailed) {
                        self.kv_slab_stats.spill_failures += 1;
                    }
                };
                if (s_cur == std.math.maxInt(u32)) break;
            }
        }

        return record_id;
    }

    /// Segments a full turn or document and ingests all statements passing the write gate.
    /// Returns number of admitted statements.
    pub fn ingestTurn(
        self: *OrbitalIndex,
        role: RecordRole,
        turn_id: u32,
        doc_id: u16,
        text: []const u8,
        turn_start_tok: u32,
        turn_end_tok: u32,
        token_byte_offsets: ?[]const u32,
        surprisal_nll: f32,
    ) !usize {
        var spans = try segmentText(self.allocator, text, turn_start_tok, turn_end_tok, token_byte_offsets, self.cfg.segmenter);
        defer spans.deinit();

        var admitted: usize = 0;
        for (spans.items) |sp| {
            const seg = text[sp.byte_start..sp.byte_end];
            if (try self.ingestStatement(
                role,
                turn_id,
                doc_id,
                seg,
                sp.start_tok,
                sp.end_tok,
                sp.prev_ctx_blk_lo,
                surprisal_nll,
            )) |_| {
                admitted += 1;
            }
        }
        return admitted;
    }

    /// Follows a record's `superseded_by` chain forward to the latest active revision
    /// (O(1) via fact_latest when HAS_FACT_KEY is set + strict monotonic cycle-safe walk).
    pub fn followSupersedeToLatest(self: *const OrbitalIndex, record_id: u32) u32 {
        if (record_id >= self.records.items.len) return record_id;
        const first = &self.records.items[record_id];
        if (first.superseded_by == NO_SUPERSEDE) return record_id;

        // O(1) direct jump for arbitrarily long supersede chains on actual fact keys only
        if ((first.flags & RecordFlags.HAS_FACT_KEY) != 0 and first.entity_hash_hi != 0) {
            if (self.fact_latest.get(first.entity_hash_hi)) |latest_id| {
                if (latest_id > record_id and latest_id < self.records.items.len and
                    (self.records.items[latest_id].flags & RecordFlags.TOMBSTONED) == 0 and
                    self.records.items[latest_id].superseded_by == NO_SUPERSEDE)
                {
                    return latest_id;
                }
            }
        }

        var cur = record_id;
        var last_live = record_id;
        var hops: usize = 0;
        while (hops < MAX_SUPERSEDE_HOPS and cur < self.records.items.len) : (hops += 1) {
            const nxt = self.records.items[cur].superseded_by;
            // Strict forward monotonicity (`nxt > cur`) guarantees cycle immunity
            if (nxt == NO_SUPERSEDE or nxt >= self.records.items.len or nxt <= cur) break;
            cur = nxt;
            if ((self.records.items[cur].flags & RecordFlags.TOMBSTONED) == 0) last_live = cur;
        }
        return last_live;
    }

    /// Follows a record's `superseded_by` chain forward WITHOUT crossing `as_of_tokens`.
    pub fn followSupersedeUpTo(self: *const OrbitalIndex, record_id: u32, as_of_tokens: ?u64) u32 {
        return self.followSupersedeUpToAbs(record_id, as_of_tokens, null);
    }

    pub fn followSupersedeUpToAbs(
        self: *const OrbitalIndex,
        record_id: u32,
        as_of_tokens: ?u64,
        record_abs_end_tok: ?[]const u64,
    ) u32 {
        const lim = as_of_tokens orelse return self.followSupersedeToLatest(record_id);
        if (record_id >= self.records.items.len) return record_id;
        var cur = record_id;
        var last_live = record_id;
        var hops: usize = 0;
        while (hops < MAX_SUPERSEDE_HOPS and cur < self.records.items.len) : (hops += 1) {
            const nxt = self.records.items[cur].superseded_by;
            if (nxt == NO_SUPERSEDE or nxt >= self.records.items.len or nxt <= cur) break;
            if (recordAbsStartPos(self.records.items, nxt, record_abs_end_tok) >= lim) break;
            cur = nxt;
            if ((self.records.items[cur].flags & RecordFlags.TOMBSTONED) == 0) last_live = cur;
        }
        return last_live;
    }

    /// Returns true iff `record_id` has been superseded by a live revision strictly before
    /// `as_of_tokens` (or by any live revision when `as_of_tokens == null`).
    pub fn isSupersededAsOf(self: *const OrbitalIndex, record_id: u32, as_of_tokens: ?u64) bool {
        return self.isSupersededAsOfAbs(record_id, as_of_tokens, null);
    }

    pub fn isSupersededAsOfAbs(
        self: *const OrbitalIndex,
        record_id: u32,
        as_of_tokens: ?u64,
        record_abs_end_tok: ?[]const u64,
    ) bool {
        if (record_id >= self.records.items.len) return false;
        const nxt = self.records.items[record_id].superseded_by;
        if (nxt == NO_SUPERSEDE or nxt >= self.records.items.len) return false;
        if ((self.records.items[nxt].flags & RecordFlags.TOMBSTONED) != 0) return false;
        if (as_of_tokens) |lim| return recordAbsStartPos(self.records.items, nxt, record_abs_end_tok) < lim;
        return true;
    }

    pub fn recordFactKeysSlice(self: *const OrbitalIndex, rec: *const OrbitalRecord) []const u64 {
        if (rec.fact_key_len == 0) return &.{};
        const s: usize = @intCast(rec.fact_key_pool_start);
        const e: usize = s + @as(usize, rec.fact_key_len);
        if (e > self.fact_keys_pool.items.len) return &.{};
        return self.fact_keys_pool.items[s..e];
    }

    fn recordEntitiesSlice(self: *const OrbitalIndex, rec: *const OrbitalRecord) []const u64 {
        if (rec.ent_len == 0) return &.{};
        const s: usize = @intCast(rec.ent_pool_start);
        const e: usize = s + @as(usize, rec.ent_len);
        if (e > self.record_entities_pool.items.len) return &.{};
        return self.record_entities_pool.items[s..e];
    }

    /// Executes BM25 + Space-Saving IDF dampening + 2-Hop Entity/Supersede Graph Expansion
    /// for one lexical query, writing top candidates (sorted descending) into `out_cands`.
    fn scoreLexicalAndGraph(
        self: *const OrbitalIndex,
        query_text: []const u8,
        cfg: RetrieveConfig,
        scratch: *QueryScratch,
        out_cands: []ScoredRec,
    ) !usize {
        const n_recs = self.records.items.len;
        if (n_recs == 0 or query_text.len == 0 or out_cands.len == 0) return 0;

        try scratch.ensureCapacityFor(n_recs);
        scratch.beginLexical();

        const n_f: f32 = @floatFromInt(n_recs);
        const avgdl: f32 = @max(1.0, @as(f32, @floatFromInt(self.total_term_count)) / n_f);

        // 1. Tokenize query & look up term headers (sorted by ascending df for selectivity!)
        var qbag = TokenBag{};
        tokenizeIntoBag(query_text, &qbag, null);

        const QTerm = struct {
            hdr: TermHeader,
            idf: f32,
        };
        var qterms: [MAX_QUERY_TERMS]QTerm = undefined;
        var n_qt: usize = 0;
        var min_df: u32 = std.math.maxInt(u32);

        for (0..@min(qbag.len, MAX_QUERY_TERMS)) |i| {
            const th = qbag.hashes[i];
            if (self.term_map.get(th)) |hdr| {
                const df_f: f32 = @floatFromInt(hdr.df);
                const raw_idf = @log((n_f - df_f + 0.5) / (df_f + 0.5) + 1.0);
                const dampen = self.heavy_hitters.idfDampenFactor(
                    th,
                    cfg.heavy_hitter_threshold_ratio,
                    cfg.heavy_hitter_alpha,
                    cfg.heavy_hitter_min_dampen,
                );
                const idf = raw_idf * dampen;
                if (idf > 0.001) {
                    qterms[n_qt] = .{ .hdr = hdr, .idf = idf };
                    n_qt += 1;
                    if (hdr.df < min_df) min_df = hdr.df;
                }
            }
        }

        // Sort query terms rarest-first
        std.sort.pdq(QTerm, qterms[0..n_qt], {}, struct {
            fn asc(_: void, a: QTerm, b: QTerm) bool {
                return a.hdr.df < b.hdr.df;
            }
        }.asc);

        // 2. Hop 0: BM25 scoring over inverted postings
        const k1 = cfg.bm25_k1;
        const b = cfg.bm25_b;
        const have_selective = (min_df <= cfg.max_postings_per_term);
        const as_of_lim = cfg.as_of_tokens;

        for (qterms[0..n_qt]) |qt| {
            // Skip ultra-common boilerplate terms when selective terms exist (u64 avoids u32*4 overflow!)
            if (have_selective and qt.hdr.df > cfg.max_postings_per_term and @as(u64, qt.hdr.df) * 4 > @as(u64, n_recs)) {
                continue;
            }
            if (qt.hdr.df <= cfg.max_postings_per_term) {
                // Full scan of posting chunks
                var cidx = qt.hdr.head_chunk;
                while (cidx != INVALID_CHUNK) {
                    const ch = &self.posting_chunks.items[cidx];
                    for (ch.entries[0..ch.len]) |pe| {
                        const rec = &self.records.items[pe.record_id];
                        if ((rec.flags & RecordFlags.TOMBSTONED) != 0) continue;
                        if (as_of_lim) |lim| {
                            if (recordAbsStartPos(self.records.items, pe.record_id, cfg.record_abs_end_tok) >= lim) continue;
                        }
                        const dl: f32 = @floatFromInt(rec.term_count);
                        const tf_f: f32 = @floatFromInt(pe.tf);
                        const denom = tf_f + k1 * (1.0 - b + b * (dl / avgdl));
                        const score = qt.idf * (tf_f * (k1 + 1.0)) / denom;
                        try scratch.addLexicalScore(pe.record_id, score, 0);
                    }
                    cidx = ch.next;
                }
            } else {
                // Exact bounded reverse scan of most recent `max_postings_per_term` postings
                var scanned: u32 = 0;
                var cidx = qt.hdr.tail_chunk;
                while (cidx != INVALID_CHUNK and scanned < cfg.max_postings_per_term) {
                    const ch = &self.posting_chunks.items[cidx];
                    var ei: usize = ch.len;
                    while (ei > 0 and scanned < cfg.max_postings_per_term) {
                        ei -= 1;
                        const pe = ch.entries[ei];
                        const rec = &self.records.items[pe.record_id];
                        if ((rec.flags & RecordFlags.TOMBSTONED) != 0) continue;
                        if (as_of_lim) |lim| {
                            if (recordAbsStartPos(self.records.items, pe.record_id, cfg.record_abs_end_tok) >= lim) continue;
                        }
                        const dl: f32 = @floatFromInt(rec.term_count);
                        const tf_f: f32 = @floatFromInt(pe.tf);
                        const denom = tf_f + k1 * (1.0 - b + b * (dl / avgdl));
                        const score = qt.idf * (tf_f * (k1 + 1.0)) / denom;
                        try scratch.addLexicalScore(pe.record_id, score, 0);
                        scanned += 1;
                    }
                    cidx = ch.prev;
                }
            }
        }

        // 2b. Direct entity phrase boost across full query (up to MAX_QUERY_ENTITIES=64
        //     without per-record `words[96]` / `MAX_ENTITIES_PER_RECORD=16` truncation).
        var q_ents: [MAX_QUERY_ENTITIES]u64 = undefined;
        const n_q_ents = extractQueryEntities(query_text, &q_ents);
        for (q_ents[0..n_q_ents]) |eh| {
            if (self.entity_map.get(eh)) |ehdr| {
                if (ehdr.df <= cfg.graph_max_entity_degree) {
                    const ent_idf = @log((n_f + 1.0) / (@as(f32, @floatFromInt(ehdr.df)) + 0.5));
                    const boost = cfg.query_entity_boost * ent_idf / @sqrt(@as(f32, @floatFromInt(ehdr.df)));
                    var cidx = ehdr.head_chunk;
                    while (cidx != INVALID_CHUNK) {
                        const ch = &self.entity_chunks.items[cidx];
                        for (ch.record_ids[0..ch.len]) |rid| {
                            const rrec = &self.records.items[rid];
                            if ((rrec.flags & RecordFlags.TOMBSTONED) != 0) continue;
                            if (as_of_lim) |lim| {
                                if (recordAbsStartPos(self.records.items, rid, cfg.record_abs_end_tok) >= lim) continue;
                            }
                            try scratch.addLexicalScore(rid, boost, 0);
                        }
                        cidx = ch.next;
                    }
                }
            }
        }

        if (scratch.touched.items.len == 0) return 0;

        // 3. Gather Hop-0 top seeds for 2-Hop Entity Graph Expansion
        if (cfg.enable_graph_expansion) {
            var hop0_seeds: [32]ScoredRec = undefined;
            const max_seeds = @min(cfg.graph_seed_k, hop0_seeds.len);
            const n_seeds = selectTopFromTouched(scratch, hop0_seeds[0..max_seeds]);

            // Expand Hop 0 -> Hop 1 along shared entities (track `src_entity` to avoid Hop-2 echo!)
            const Hop1Entry = struct {
                rec: ScoredRec,
                src_entity: u64,
            };
            var hop1_frontier: [32]Hop1Entry = undefined;
            var n_hop1: usize = 0;
            const max_hop1 = @min(cfg.graph_hop1_k, hop1_frontier.len);

            for (hop0_seeds[0..n_seeds]) |seed| {
                // Follow supersede chain up to `as_of_tokens` so we expand from active truth only
                const active_seed = self.followSupersedeUpToAbs(seed.record_id, as_of_lim, cfg.record_abs_end_tok);
                const seed_rec = &self.records.items[active_seed];
                if ((seed_rec.flags & RecordFlags.TOMBSTONED) != 0) continue;
                if (as_of_lim) |lim| {
                    if (recordAbsStartPos(self.records.items, active_seed, cfg.record_abs_end_tok) >= lim) continue;
                }
                const ents = self.recordEntitiesSlice(seed_rec);
                for (ents) |eh| {
                    const ehdr = self.entity_map.get(eh) orelse continue;
                    if (ehdr.df <= 1 or ehdr.df > cfg.graph_max_entity_degree) continue;
                    const specificity: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(ehdr.df)));
                    const hop1_boost = seed.score * cfg.hop1_weight * specificity;

                    var cidx = ehdr.head_chunk;
                    while (cidx != INVALID_CHUNK) {
                        const ch = &self.entity_chunks.items[cidx];
                        for (ch.record_ids[0..ch.len]) |nb_raw| {
                            if ((self.records.items[nb_raw].flags & RecordFlags.TOMBSTONED) != 0) continue;
                            if (as_of_lim) |lim| {
                                if (recordAbsStartPos(self.records.items, nb_raw, cfg.record_abs_end_tok) >= lim) continue;
                            }
                            const nb = self.followSupersedeUpToAbs(nb_raw, as_of_lim, cfg.record_abs_end_tok);
                            if ((self.records.items[nb].flags & RecordFlags.TOMBSTONED) != 0) continue;
                            if (as_of_lim) |lim| {
                                if (recordAbsStartPos(self.records.items, nb, cfg.record_abs_end_tok) >= lim) continue;
                            }
                            if (nb == seed.record_id or nb == active_seed) continue;
                            try scratch.maxLexicalScore(nb, hop1_boost, 1);
                            // Insert or update accumulated frontier entry (max prevents K× clique echo!)
                            var updated = false;
                            for (hop1_frontier[0..n_hop1]) |*fe| {
                                if (fe.rec.record_id == nb) {
                                    fe.rec.score = @max(fe.rec.score, hop1_boost);
                                    updated = true;
                                    break;
                                }
                            }
                            if (!updated) {
                                if (n_hop1 < max_hop1) {
                                    hop1_frontier[n_hop1] = .{
                                        .rec = .{ .record_id = nb, .score = hop1_boost, .hop = 1 },
                                        .src_entity = eh,
                                    };
                                    n_hop1 += 1;
                                } else if (max_hop1 > 0) {
                                    var min_i: usize = 0;
                                    for (1..n_hop1) |fi| {
                                        if (hop1_frontier[fi].rec.score < hop1_frontier[min_i].rec.score) min_i = fi;
                                    }
                                    if (hop1_boost > hop1_frontier[min_i].rec.score) {
                                        hop1_frontier[min_i] = .{
                                            .rec = .{ .record_id = nb, .score = hop1_boost, .hop = 1 },
                                            .src_entity = eh,
                                        };
                                    }
                                }
                            }
                        }
                        cidx = ch.next;
                    }
                }
            }

            // Expand Hop 1 -> Hop 2 along shared entities (skip `h1.src_entity` to eliminate clique echo!)
            for (hop1_frontier[0..n_hop1]) |h1| {
                const h1_rec = &self.records.items[h1.rec.record_id];
                const ents = self.recordEntitiesSlice(h1_rec);
                for (ents) |eh| {
                    if (eh == h1.src_entity) continue;
                    const ehdr = self.entity_map.get(eh) orelse continue;
                    if (ehdr.df <= 1 or ehdr.df > cfg.graph_max_entity_degree) continue;
                    const specificity: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(ehdr.df)));
                    const hop2_boost = h1.rec.score * cfg.hop2_weight * specificity;

                    var cidx = ehdr.head_chunk;
                    while (cidx != INVALID_CHUNK) {
                        const ch = &self.entity_chunks.items[cidx];
                        for (ch.record_ids[0..ch.len]) |nb_raw| {
                            if ((self.records.items[nb_raw].flags & RecordFlags.TOMBSTONED) != 0) continue;
                            if (as_of_lim) |lim| {
                                if (recordAbsStartPos(self.records.items, nb_raw, cfg.record_abs_end_tok) >= lim) continue;
                            }
                            const nb = self.followSupersedeUpToAbs(nb_raw, as_of_lim, cfg.record_abs_end_tok);
                            if ((self.records.items[nb].flags & RecordFlags.TOMBSTONED) != 0) continue;
                            if (as_of_lim) |lim| {
                                if (recordAbsStartPos(self.records.items, nb, cfg.record_abs_end_tok) >= lim) continue;
                            }
                            if (nb == h1.rec.record_id) continue;
                            // Skip already-scored Hop-0 anchors so Hop-2 mass flows forward
                            if (scratch.score_gen.items[nb] == scratch.cur_gen and scratch.score_hop.items[nb] == 0) {
                                continue;
                            }
                            try scratch.maxLexicalScore(nb, hop2_boost, 2);
                        }
                        cidx = ch.next;
                    }
                }
            }
        }

        // 4. Supersede chain forward propagation & stale demotion (respects `as_of_tokens`!)
        // Snapshot current touched length since forward-propagating may append active records
        const initial_touched = scratch.touched.items.len;
        for (0..initial_touched) |ti| {
            const rid = scratch.touched.items[ti];
            if (self.isSupersededAsOfAbs(rid, as_of_lim, cfg.record_abs_end_tok)) {
                const stale_score = scratch.score_val.items[rid];
                const latest_id = self.followSupersedeUpToAbs(rid, as_of_lim, cfg.record_abs_end_tok);
                if (latest_id != rid) {
                    // Use max (not +=) so long supersede chains never inflate latest_id by N×.
                    try scratch.maxLexicalScore(latest_id, stale_score * cfg.supersede_forward_boost, scratch.score_hop.items[rid]);
                }
                scratch.score_val.items[rid] = stale_score * cfg.superseded_penalty;
            }
        }

        return selectTopFromTouched(scratch, out_cands);
    }

    fn selectTopFromTouched(scratch: *const QueryScratch, out: []ScoredRec) usize {
        const cap = out.len;
        if (cap == 0) return 0;
        var len: usize = 0;
        // `scratch.touched.items` contains strictly unique record_ids; use an O(1)-reject
        // min-heap so scanning thousands of touched docs runs in microseconds!
        for (scratch.touched.items) |rid| {
            const s = scratch.score_val.items[rid];
            if (!std.math.isFinite(s) or s <= 0.0) continue;
            if (len == cap and s <= out[0].score) continue;
            const cand = ScoredRec{
                .record_id = rid,
                .score = s,
                .hop = scratch.score_hop.items[rid],
            };
            if (len < cap) {
                var pos = len;
                len += 1;
                out[pos] = cand;
                while (pos > 0) {
                    const p = (pos - 1) >> 1;
                    if (out[pos].score < out[p].score) {
                        const tmp = out[pos];
                        out[pos] = out[p];
                        out[p] = tmp;
                        pos = p;
                    } else break;
                }
            } else {
                out[0] = cand;
                var pos: usize = 0;
                while (true) {
                    const left = (pos << 1) + 1;
                    if (left >= cap) break;
                    const right = left + 1;
                    var smallest = left;
                    if (right < cap and out[right].score < out[left].score) smallest = right;
                    if (out[smallest].score < out[pos].score) {
                        const tmp = out[pos];
                        out[pos] = out[smallest];
                        out[smallest] = tmp;
                        pos = smallest;
                    } else break;
                }
            }
        }
        std.sort.pdq(ScoredRec, out[0..len], {}, descScoredRec);
        return len;
    }

    fn insertTopSmall(buf: []ScoredRec, len: *usize, cand: ScoredRec) void {
        if (buf.len == 0) return;
        // Update existing entry if already present
        for (buf[0..len.*]) |*e| {
            if (e.record_id == cand.record_id) {
                if (cand.score > e.score) {
                    e.score = cand.score;
                    e.hop = @min(e.hop, cand.hop);
                }
                return;
            }
        }
        if (len.* < buf.len) {
            buf[len.*] = cand;
            len.* += 1;
            return;
        }
        // Find minimum in small fixed buffer (<= 64 elements)
        var min_i: usize = 0;
        for (1..len.*) |i| {
            if (buf[i].score < buf[min_i].score) min_i = i;
        }
        if (cand.score > buf[min_i].score) {
            buf[min_i] = cand;
        }
    }

    fn denseRowForRecord(self: *const OrbitalIndex, rec_id: u32) ?usize {
        const slab = self.dense_slab orelse return null;
        if (self.rec_to_dense_row) |m| {
            if (m.get(rec_id)) |row_u32| {
                const row: usize = @intCast(row_u32);
                if (row < slab.count) return row;
            }
            return null;
        }
        if (rec_id < slab.count) return @intCast(rec_id);
        return null;
    }

    /// Structural + dense similarity in [0, 1] for document-centered MMR.
    fn pairSimilarity(self: *const OrbitalIndex, a_id: u32, b_id: u32) f32 {
        var sim: f32 = 0.0;

        // 1. Dense cosine similarity if embeddings are attached
        if (self.dense_slab) |slab| {
            if (self.denseRowForRecord(a_id)) |ra| {
                if (self.denseRowForRecord(b_id)) |rb| {
                    const cos = dotProductSimd(slab.rowSlice(ra), slab.rowSlice(rb));
                    if (cos > sim) sim = @min(1.0, cos);
                }
            }
        }

        // 2. Document-centered block interval overlap/proximity + entity Jaccard overlap
        const ra = &self.records.items[a_id];
        const rb = &self.records.items[b_id];
        if (ra.doc_id == rb.doc_id) {
            const dist: u32 = if (ra.blk_lo <= rb.blk_hi and rb.blk_lo <= ra.blk_hi)
                0
            else if (ra.blk_lo > rb.blk_hi)
                ra.blk_lo - rb.blk_hi
            else
                rb.blk_lo - ra.blk_hi;
            if (dist == 0) {
                sim = @max(sim, 0.85);
            } else if (dist <= 2) {
                sim = @max(sim, 0.45);
            }
        }

        const ea = self.recordEntitiesSlice(ra);
        const eb = self.recordEntitiesSlice(rb);
        if (ea.len > 0 and eb.len > 0) {
            var inter: usize = 0;
            for (ea) |ha| {
                for (eb) |hb| {
                    if (ha == hb) {
                        inter += 1;
                        break;
                    }
                }
            }
            if (inter > 0) {
                const uni = ea.len + eb.len - inter;
                const jacc = @as(f32, @floatFromInt(inter)) / @as(f32, @floatFromInt(uni));
                // Only treat as near-duplicate when entity sets are nearly identical AND same doc
                if (ra.doc_id == rb.doc_id and jacc > 0.8) {
                    sim = @max(sim, jacc * 0.75);
                }
            }
        }

        return @max(0.0, @min(1.0, sim));
    }

    fn recordsShareFactKey(self: *const OrbitalIndex, a_id: u32, b_id: u32) bool {
        const ra = &self.records.items[a_id];
        const rb = &self.records.items[b_id];
        if ((ra.flags & RecordFlags.HAS_FACT_KEY) != 0 and
            (rb.flags & RecordFlags.HAS_FACT_KEY) != 0 and
            ra.entity_hash_hi != 0 and ra.entity_hash_hi == rb.entity_hash_hi)
        {
            return true;
        }
        const fa = self.recordFactKeysSlice(ra);
        const fb = self.recordFactKeysSlice(rb);
        if (fa.len == 0 or fb.len == 0) return false;
        for (fa) |ka| {
            if (ka == 0) continue;
            for (fb) |kb| {
                if (ka == kb) return true;
            }
        }
        return false;
    }

    /// True iff `a_id` and `b_id` share at least one selective entity (`df <= max_df`).
    fn sharesSelectiveEntity(self: *const OrbitalIndex, a_id: u32, b_id: u32, max_df: u32) bool {
        const ea = self.recordEntitiesSlice(&self.records.items[a_id]);
        const eb = self.recordEntitiesSlice(&self.records.items[b_id]);
        if (ea.len == 0 or eb.len == 0) return false;
        for (ea) |ha| {
            for (eb) |hb| {
                if (ha == hb) {
                    if (self.entity_map.get(ha)) |ehdr| {
                        if (ehdr.df <= max_df) return true;
                    } else {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    /// True iff `cand_id` and `sel_id` represent near-duplicate / updated versions of the same
    /// fact (shared explicit fact key, high cosine/block similarity >= 0.78, strong cross-turn
    /// entity overlap >= 2 shared entities with Jaccard >= 0.67, OR `cand_id` carries an explicit
    /// update cue and shares a selective subject entity `df <= 16` with `sel_id`).
    fn isNearDuplicateUpdate(self: *const OrbitalIndex, cand_id: u32, sel_id: u32) bool {
        if (self.recordsShareFactKey(cand_id, sel_id)) return true;
        if (self.pairSimilarity(cand_id, sel_id) >= 0.78) return true;
        const cand_rec = &self.records.items[cand_id];
        if ((cand_rec.flags & RecordFlags.HAS_UPDATE_CUE) != 0 and self.sharesSelectiveEntity(cand_id, sel_id, 16)) {
            return true;
        }
        const ea = self.recordEntitiesSlice(cand_rec);
        const eb = self.recordEntitiesSlice(&self.records.items[sel_id]);
        if (ea.len >= 2 and eb.len >= 2) {
            var inter: usize = 0;
            for (ea) |ha| {
                for (eb) |hb| {
                    if (ha == hb) {
                        inter += 1;
                        break;
                    }
                }
            }
            if (inter >= 2) {
                const uni = ea.len + eb.len - inter;
                const jacc = @as(f32, @floatFromInt(inter)) / @as(f32, @floatFromInt(uni));
                if (jacc >= 0.67) return true;
            }
        }
        return false;
    }

    /// Ensures MMR / top-K truncation NEVER retains an older near-duplicate while dropping a
    /// strictly newer competitive update from `pool`. Every entry in `pool` already passed
    /// `cfg.as_of_tokens`, so upgrading in-place preserves temporal integrity AND MMR diversity.
    fn upgradeSelectedToNewestNearDuplicates(
        self: *const OrbitalIndex,
        pool: []const RetrievalHit,
        used: []bool,
        out_hits: []RetrievalHit,
        record_abs_end_tok: ?[]const u64,
    ) void {
        for (out_hits) |*sel| {
            const sel_pos = recordAbsStartPos(self.records.items, sel.record_id, record_abs_end_tok);
            var best_ci: ?usize = null;
            var best_pos: u64 = sel_pos;
            var best_rid: u32 = sel.record_id;
            for (pool, 0..) |cand, ci| {
                if (used[ci]) continue;
                const cand_pos = recordAbsStartPos(self.records.items, cand.record_id, record_abs_end_tok);
                if (cand_pos <= sel_pos) continue;
                if (cand.score < sel.score * 0.45) continue;
                if (!self.isNearDuplicateUpdate(cand.record_id, sel.record_id)) continue;
                if (best_ci == null or cand_pos > best_pos or
                    (cand_pos == best_pos and cand.record_id > best_rid))
                {
                    best_ci = ci;
                    best_pos = cand_pos;
                    best_rid = cand.record_id;
                }
            }
            if (best_ci) |bi| {
                used[bi] = true;
                sel.* = pool[bi];
            }
        }
    }

    /// Multi-query hybrid retrieval (BM25 + 2-Hop Graph + SIMD Dense RRF + Document-Centered MMR).
    /// Supports both single query (len=1) and multi-query fusion.
    pub fn retrieveMultiWithScratch(
        self: *const OrbitalIndex,
        query_texts: []const []const u8,
        query_vecs: ?[]const []const f32,
        cfg: RetrieveConfig,
        scratch: *QueryScratch,
        out_hits: []RetrievalHit,
    ) !usize {
        const n_recs = self.records.items.len;
        if (n_recs == 0 or out_hits.len == 0) return 0;

        const n_q = @max(query_texts.len, if (query_vecs) |qv| qv.len else 0);
        if (n_q == 0) return 0;

        try scratch.ensureCapacityFor(n_recs);
        scratch.beginRrf();

        var lex_buf: [128]ScoredRec = undefined;
        const lex_cap = @min(cfg.bm25_candidate_k, lex_buf.len);
        var dense_buf: [128]DenseHit = undefined;
        const dense_cap = @min(cfg.dense_candidate_k, dense_buf.len);

        const have_dense = (self.dense_slab != null and query_vecs != null);

        for (0..n_q) |qi| {
            // Lexical + 2-hop graph leg
            if (qi < query_texts.len and query_texts[qi].len > 0) {
                const n_lex = try self.scoreLexicalAndGraph(query_texts[qi], cfg, scratch, lex_buf[0..lex_cap]);
                const single_lex_only = (!have_dense and n_q == 1);
                for (lex_buf[0..n_lex], 0..) |item, rank0| {
                    // Use pure RRF when fusing dense or multi-query; preserve sharp lexical+graph score magnitude when single-query lexical-only
                    const contrib = if (single_lex_only)
                        item.score
                    else
                        cfg.rrf_bm25_weight / (cfg.rrf_k + @as(f32, @floatFromInt(rank0 + 1)));
                    try scratch.addRrf(item.record_id, contrib, item.score, 0.0, item.hop);
                }
            }

            // SIMD Dense leg (strictly filtered by `cfg.as_of_tokens` before top-K!)
            if (self.dense_slab) |slab| {
                if (query_vecs) |qvs| {
                    if (qi < qvs.len and qvs[qi].len >= slab.dim) {
                        const n_d = slab.scoreTopKAsOfAbs(qvs[qi], self.records.items, cfg.record_abs_end_tok, cfg.as_of_tokens, dense_buf[0..dense_cap]);
                        for (dense_buf[0..n_d], 0..) |dh, rank0| {
                            if (dh.score < cfg.dense_min_score) break;
                            if (dh.record_id >= n_recs) continue;
                            const contrib = cfg.rrf_dense_weight / (cfg.rrf_k + @as(f32, @floatFromInt(rank0 + 1)));
                            // Forward-propagate superseded dense hits up to `as_of_tokens`!
                            // Do NOT pre-multiply `dh.record_id` by `superseded_penalty` here because
                            // the unified post-RRF penalty pass below applies it exactly once!
                            if (self.isSupersededAsOfAbs(dh.record_id, cfg.as_of_tokens, cfg.record_abs_end_tok)) {
                                const latest_id = self.followSupersedeUpToAbs(dh.record_id, cfg.as_of_tokens, cfg.record_abs_end_tok);
                                try scratch.addRrf(latest_id, contrib * cfg.supersede_forward_boost, 0.0, dh.score, 0);
                                try scratch.addRrf(dh.record_id, contrib, 0.0, dh.score, 0);
                            } else {
                                try scratch.addRrf(dh.record_id, contrib, 0.0, dh.score, 0);
                            }
                        }
                    }
                }
            }
        }

        if (scratch.rrf_touched.items.len == 0) return 0;

        // Gather top candidate pool (up to 96) for final ranking & MMR diversity
        var pool: [96]RetrievalHit = undefined;
        var pool_len: usize = 0;

        for (scratch.rrf_touched.items) |rid| {
            const rec = &self.records.items[rid];
            if ((rec.flags & RecordFlags.TOMBSTONED) != 0) continue;
            if (cfg.as_of_tokens) |lim| {
                if (recordAbsStartPos(self.records.items, rid, cfg.record_abs_end_tok) >= lim) continue;
            }
            if (cfg.exclude_record_ids) |excl| {
                var skip_ex = false;
                for (excl) |ex_id| {
                    if (ex_id == rid) {
                        skip_ex = true;
                        break;
                    }
                }
                if (skip_ex) continue;
            }
            var score = scratch.rrf_val.items[rid];
            // Apply superseded penalty exactly ONCE after RRF fusion (respecting `as_of_tokens`)
            if (self.isSupersededAsOfAbs(rid, cfg.as_of_tokens, cfg.record_abs_end_tok) and (have_dense or n_q > 1)) {
                score *= cfg.superseded_penalty;
            }
            if (!std.math.isFinite(score) or score <= 0.0) continue;

            const cand = RetrievalHit{
                .record_id = rid,
                .score = score,
                .bm25_score = scratch.rrf_bm25.items[rid],
                .dense_score = scratch.rrf_dense.items[rid],
                .blk_lo = rec.blk_lo,
                .blk_hi = rec.blk_hi,
                .prev_ctx_blk_lo = rec.prev_ctx_blk_lo,
                .superseded_by = rec.superseded_by,
                .hop_depth = scratch.rrf_hop.items[rid],
            };
            if (pool_len < pool.len) {
                pool[pool_len] = cand;
                pool_len += 1;
            } else {
                var min_i: usize = 0;
                for (1..pool_len) |i| {
                    if (pool[i].score < pool[min_i].score) min_i = i;
                }
                if (cand.score > pool[min_i].score) pool[min_i] = cand;
            }
        }

        if (pool_len == 0) return 0;

        // Recency-update promotion pass over `pool`: when a strictly newer candidate carries an
        // update/correction cue and shares a selective entity (`df <= 16`) or fact key with an
        // older candidate in `pool`, lift the newer update's score to >= 1.15x the older record
        // so varied-phrasing natural-language updates (e.g. v1 -> v2 -> v3) NEVER rank behind stale v1!
        for (0..pool_len) |i| {
            const ri = &self.records.items[pool[i].record_id];
            if ((ri.flags & RecordFlags.HAS_UPDATE_CUE) == 0) continue;
            const pos_i = recordAbsStartPos(self.records.items, pool[i].record_id, cfg.record_abs_end_tok);
            var best_old_score: f32 = 0.0;
            for (0..pool_len) |j| {
                if (i == j) continue;
                const pos_j = recordAbsStartPos(self.records.items, pool[j].record_id, cfg.record_abs_end_tok);
                if (pos_i <= pos_j) continue;
                if (self.recordsShareFactKey(pool[i].record_id, pool[j].record_id) or
                    self.sharesSelectiveEntity(pool[i].record_id, pool[j].record_id, 16))
                {
                    if (pool[j].score > best_old_score) best_old_score = pool[j].score;
                }
            }
            if (best_old_score > 0.0) {
                pool[i].score = @max(pool[i].score, best_old_score * 1.15);
            }
        }

        std.sort.pdq(RetrievalHit, pool[0..pool_len], {}, struct {
            fn desc(_: void, a: RetrievalHit, b: RetrievalHit) bool {
                const a_nan = std.math.isNan(a.score);
                const b_nan = std.math.isNan(b.score);
                if (a_nan != b_nan) return !a_nan;
                if (!a_nan and a.score != b.score) return a.score > b.score;
                return a.record_id > b.record_id;
            }
        }.desc);

        const target_k = @min(@min(cfg.top_k, out_hits.len), pool_len);
        var used = [_]bool{false} ** 96;
        if (!cfg.enable_mmr or target_k <= 1) {
            @memcpy(out_hits[0..target_k], pool[0..target_k]);
            for (0..target_k) |i| used[i] = true;
            self.upgradeSelectedToNewestNearDuplicates(pool[0..pool_len], used[0..pool_len], out_hits[0..target_k], cfg.record_abs_end_tok);
            return target_k;
        }

        // Document-Centered MMR selection with `recall_mmr_min_gain`
        const max_rel = @max(pool[0].score, 1e-6);
        out_hits[0] = pool[0];
        used[0] = true;
        var selected: usize = 1;

        while (selected < target_k) {
            var best_idx: ?usize = null;
            var best_mmr: f32 = -std.math.inf(f32);
            var best_gain: f32 = -std.math.inf(f32);

            for (0..pool_len) |ci| {
                if (used[ci]) continue;
                const rel_norm = pool[ci].score / max_rel;
                var max_sim: f32 = 0.0;
                for (0..selected) |si| {
                    const sim = self.pairSimilarity(pool[ci].record_id, out_hits[si].record_id);
                    if (sim > max_sim) max_sim = sim;
                }
                const gain = rel_norm * (1.0 - max_sim);
                const mmr = cfg.mmr_lambda * rel_norm - (1.0 - cfg.mmr_lambda) * max_sim;
                if (std.math.isFinite(mmr) and std.math.isFinite(gain) and gain >= cfg.recall_mmr_min_gain and mmr > best_mmr) {
                    best_mmr = mmr;
                    best_gain = gain;
                    best_idx = ci;
                }
            }

            if (best_idx) |bi| {
                if (best_gain < cfg.recall_mmr_min_gain) break;
                used[bi] = true;
                out_hits[selected] = pool[bi];
                selected += 1;
            } else {
                break;
            }
        }

        // Upgrade any selected older near-duplicate to its strictly newer unselected revision.
        self.upgradeSelectedToNewestNearDuplicates(pool[0..pool_len], used[0..pool_len], out_hits[0..selected], cfg.record_abs_end_tok);
        return selected;
    }

    /// Single-query convenience wrapper using a caller-owned reusable `QueryScratch`.
    pub fn retrieveWithScratch(
        self: *const OrbitalIndex,
        query_text: []const u8,
        query_vec: ?[]const f32,
        cfg: RetrieveConfig,
        scratch: *QueryScratch,
        out_hits: []RetrievalHit,
    ) !usize {
        const texts = [_][]const u8{query_text};
        if (query_vec) |qv| {
            const vecs = [_][]const f32{qv};
            return self.retrieveMultiWithScratch(&texts, &vecs, cfg, scratch, out_hits);
        }
        return self.retrieveMultiWithScratch(&texts, null, cfg, scratch, out_hits);
    }

    /// Single-query standalone convenience wrapper (allocates & frees temporary scratch).
    pub fn retrieve(
        self: *const OrbitalIndex,
        allocator: std.mem.Allocator,
        query_text: []const u8,
        query_vec: ?[]const f32,
        cfg: RetrieveConfig,
        out_hits: []RetrievalHit,
    ) !usize {
        var scratch = QueryScratch.init(allocator);
        defer scratch.deinit();
        return self.retrieveWithScratch(query_text, query_vec, cfg, &scratch, out_hits);
    }

    /// Maps top-ranked retrieval hits (preferring latest non-superseded revisions and
    /// including preceding context spans) to sorted, deduplicated QSA L1 block indices
    /// strictly clamped to `[0, max_l1_blk)` and `<= 128`, with optional budget-aware
    /// merging of adjacent blocks.
    pub fn resolveForcedQsaBlocks(
        self: *const OrbitalIndex,
        hits: []const RetrievalHit,
        max_l1_blk: u32,
        cfg: ResolveConfig,
    ) ResolvedBlocks {
        var res = ResolvedBlocks{};
        const budget = @min(cfg.block_budget, MAX_FORCED_BLOCKS);
        if (max_l1_blk == 0 or budget == 0 or hits.len == 0) return res;

        const addBlk = struct {
            fn call(r: *ResolvedBlocks, b: u32, max_b: u32, cap: usize) void {
                if (b >= max_b or r.len >= cap) return;
                for (r.blocks[0..r.len]) |existing| {
                    if (existing == b) return;
                }
                r.blocks[r.len] = b;
                r.len += 1;
            }
        }.call;

        // Pass 1: Active records first (following supersede chains if requested)
        for (hits) |h| {
            if (res.len >= budget) break;
            const target_id = if (cfg.follow_supersede and h.superseded_by != NO_SUPERSEDE)
                self.followSupersedeToLatest(h.record_id)
            else
                h.record_id;
            const rec = self.getRecord(target_id) orelse continue;
            if (cfg.prefer_active_only and rec.superseded_by != NO_SUPERSEDE) continue;

            // Core exact block span [blk_lo..=blk_hi] gets priority first
            if (rec.blk_lo < max_l1_blk) {
                const hi = @min(@max(rec.blk_lo, rec.blk_hi), max_l1_blk - 1);
                var b = rec.blk_lo;
                while (b <= hi and res.len < budget) : (b += 1) {
                    addBlk(&res, b, max_l1_blk, budget);
                }
            }
            // Preceding context span [prev_ctx_blk_lo..blk_lo) capped to <= max_prev_ctx_blocks_per_hit
            // so a single long preceding statement can NEVER starve the 128-block QSA forced budget!
            if (cfg.include_prev_ctx and cfg.max_prev_ctx_blocks_per_hit > 0 and rec.prev_ctx_blk_lo < rec.blk_lo and res.len < budget) {
                const ctx_floor = rec.blk_lo -| cfg.max_prev_ctx_blocks_per_hit;
                var b = @max(rec.prev_ctx_blk_lo, ctx_floor);
                while (b < rec.blk_lo and res.len < budget) : (b += 1) {
                    addBlk(&res, b, max_l1_blk, budget);
                }
            }
        }

        // Pass 2: Fall back to superseded hits if prefer_active_only is false or if Pass 1 yielded 0 blocks
        if ((!cfg.prefer_active_only or res.len == 0) and res.len < budget) {
            for (hits) |h| {
                if (res.len >= budget) break;
                const rec = self.getRecord(h.record_id) orelse continue;
                if (rec.superseded_by == NO_SUPERSEDE) continue;
                if (rec.blk_lo < max_l1_blk) {
                    const hi = @min(@max(rec.blk_lo, rec.blk_hi), max_l1_blk - 1);
                    var b = rec.blk_lo;
                    while (b <= hi and res.len < budget) : (b += 1) {
                        addBlk(&res, b, max_l1_blk, budget);
                    }
                }
            }
        }

        if (res.len == 0) return res;

        // Sort ascending
        std.sort.pdq(u32, res.blocks[0..res.len], {}, std.sort.asc(u32));

        // Optional budget-aware merging of adjacent blocks separated by <= merge_adjacent_gap
        if (cfg.merge_adjacent_gap > 0 and res.len >= 2 and res.len < budget) {
            const orig_len = res.len;
            var i: usize = 0;
            while (i + 1 < orig_len and res.len < budget) : (i += 1) {
                const a = res.blocks[i];
                const b = res.blocks[i + 1];
                if (b > a + 1) {
                    const gap = b - a - 1;
                    if (gap <= cfg.merge_adjacent_gap and res.len + @as(usize, gap) <= budget) {
                        var g: u32 = a + 1;
                        while (g < b and res.len < budget) : (g += 1) {
                            addBlk(&res, g, max_l1_blk, budget);
                        }
                    }
                }
            }
            std.sort.pdq(u32, res.blocks[0..res.len], {}, std.sort.asc(u32));
        }

        // Final dedup safety pass (guarantees strict ascending invariant)
        if (res.len > 1) {
            var w: usize = 1;
            for (res.blocks[1..res.len]) |v| {
                if (v != res.blocks[w - 1]) {
                    res.blocks[w] = v;
                    w += 1;
                }
            }
            res.len = w;
        }

        return res;
    }
};

// =============================================================================
// 11. Multi-Threaded Grace Pool Helper (`OrbitalSlotRegistry`, <= 32 slots)
// =============================================================================

pub const OrbitalRegistryConfig = struct {
    max_slots: usize = MAX_SLOTS,
    num_workers: usize = 2,
    /// Required non-zero :8086 canonical tier commit hash (0 fails closed with InvalidTierCommitHash!).
    tier_commit_hash: u64 = 0,
    /// Optional spill directory: derives isolated per-slot `<spill_dir>/orb_slot_<sid>.orb1` files.
    spill_dir: ?[]const u8 = null,
    index_cfg: OrbitalIndexConfig = .{},
    retrieve_cfg: RetrieveConfig = .{},
    resolve_cfg: ResolveConfig = .{},
};

const SlotEntry = struct {
    mu: std.Thread.Mutex = .{},
    index: OrbitalIndex,
    scratch: QueryScratch,
    active_max_l1_blk: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
};

const AsyncJobKind = enum(u8) {
    ingest_turn = 0,
    query_publish = 1,
    reset_slot = 2,
};

const AsyncJob = struct {
    kind: AsyncJobKind = .reset_slot,
    slot_id: u32 = 0,
    role: RecordRole = .user,
    turn_id: u32 = 0,
    doc_id: u16 = 0,
    start_tok: u32 = 0,
    end_tok: u32 = 0,
    max_l1_blk: u32 = 0,
    query_pos: i32 = -1,
    surprisal_nll: f32 = 0.0,
    text: ?[]u8 = null,
    query_vec: ?[]f32 = null,
};

const WorkerQueue = struct {
    mu: std.Thread.Mutex = .{},
    cond: std.Thread.Condition = .{},
    done_cond: std.Thread.Condition = .{},
    buf: [OrbitalSlotRegistry.QUEUE_CAP]AsyncJob = [_]AsyncJob{.{}} ** OrbitalSlotRegistry.QUEUE_CAP,
    head: usize = 0,
    tail: usize = 0,
    count: usize = 0,
    inflight: usize = 0,
};

/// Thread-safe per-slot Grace Orbital registry (`max_slots <= 64`) supporting
/// non-blocking async ingestion & retrieval while Blackwell GPU decodes, with
/// per-worker slot-sharded FIFO queues (strict per-slot supersede ordering!) and
/// direct binding to either an owned 64B-aligned ring or CUDA `cudaHostAllocMapped` ring.
pub const OrbitalSlotRegistry = struct {
    pub const QUEUE_CAP: usize = 256;
    pub const QUEUE_MASK: usize = QUEUE_CAP - 1;

    allocator: std.mem.Allocator,
    cfg: OrbitalRegistryConfig,
    max_slots: usize,
    tier_commit_hash: u64,
    slots: []SlotEntry,

    // C2C coherent ring storage: supports owned 64-slot ring OR external cudaHostAllocMapped array
    ring_slots: [*]GlimmerOrbitalForcedBlocks,
    ring_slot_cap: usize,
    owned_ring: ?*GlimmerOrbitalForcedRing = null,

    // Per-worker slot-sharded bounded FIFO queues (`worker_idx = slot_id % worker_queues.len`)
    worker_queues: []WorkerQueue,

    running: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    workers: std.ArrayList(std.Thread),

    // Telemetry
    jobs_enqueued: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    jobs_completed: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    jobs_dropped: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    publishes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    pub fn init(
        allocator: std.mem.Allocator,
        cfg: OrbitalRegistryConfig,
        external_ring: ?*GlimmerOrbitalForcedRing,
    ) !*OrbitalSlotRegistry {
        if (external_ring) |er| {
            return initWithMappedRing(allocator, cfg, @ptrCast(&er.slots[0]), MAX_SLOTS);
        }
        return initWithMappedRing(allocator, cfg, null, 0);
    }

    /// Initializes the registry bound either to an externally allocated C2C mapped ring
    /// (`external_ring_ptr[0..external_ring_slots]`, e.g. `cudaHostAllocMapped`) or to an
    /// owned 64B-aligned `GlimmerOrbitalForcedRing` when `external_ring_ptr == null`.
    /// Fail-closed: rejects `tier_commit_hash == 0`, `max_slots == 0` / `> MAX_SLOTS`,
    /// `max_slots > external_ring_slots`, and shared single-file `spill_path` across >1 slot!
    pub fn initWithMappedRing(
        allocator: std.mem.Allocator,
        cfg_in: OrbitalRegistryConfig,
        external_ring_ptr: ?[*]GlimmerOrbitalForcedBlocks,
        external_ring_slots: usize,
    ) !*OrbitalSlotRegistry {
        var cfg = cfg_in;
        // Fail-closed: NEVER substitute a hardcoded fallback hash when tier_commit_hash == 0!
        if (cfg.tier_commit_hash == 0) {
            return error.InvalidTierCommitHash;
        }
        if (cfg.max_slots == 0 or cfg.max_slots > MAX_SLOTS) {
            return error.InvalidExternalRing;
        }

        const eff_hash: u64 = cfg.tier_commit_hash;
        cfg.index_cfg.tier_magic = ORBITAL_TIER_MAGIC;
        cfg.index_cfg.tier_commit_hash = eff_hash;

        var ring_slots: [*]GlimmerOrbitalForcedBlocks = undefined;
        var ring_cap: usize = 0;
        var owned_ring: ?*GlimmerOrbitalForcedRing = null;

        if (external_ring_ptr) |ext_ptr| {
            if (external_ring_slots == 0 or (@intFromPtr(ext_ptr) % 64) != 0 or cfg.max_slots > external_ring_slots) {
                return error.InvalidExternalRing;
            }
            ring_slots = ext_ptr;
            ring_cap = @min(external_ring_slots, MAX_SLOTS);
        } else {
            const r = try allocator.create(GlimmerOrbitalForcedRing);
            r.* = .{};
            owned_ring = r;
            ring_slots = @ptrCast(&r.slots[0]);
            ring_cap = MAX_SLOTS;
        }
        errdefer if (owned_ring) |r| allocator.destroy(r);

        const ms = cfg.max_slots;
        // NEVER allow multiple slots to open the same single `spill_path`!
        if (cfg.spill_dir) |sdir| {
            try validateSpillDir(sdir);
        } else if (cfg.index_cfg.spill_path != null and ms > 1) {
            return error.SharedSpillPathForbidden;
        }

        const self = try allocator.create(OrbitalSlotRegistry);
        errdefer allocator.destroy(self);

        const n_queues = @min(@max(@as(usize, 1), cfg.num_workers), 8);
        const worker_queues = try allocator.alloc(WorkerQueue, n_queues);
        errdefer allocator.free(worker_queues);
        for (worker_queues) |*wq| wq.* = .{};

        const slots = try allocator.alloc(SlotEntry, ms);
        errdefer allocator.free(slots);

        var inited: usize = 0;
        errdefer {
            for (0..inited) |i| {
                slots[i].index.deinit();
                slots[i].scratch.deinit();
            }
        }
        for (0..ms) |i| {
            var slot_idx_cfg = cfg.index_cfg;
            slot_idx_cfg.slot_id = @intCast(i);
            var owned_path: ?[]u8 = null;
            errdefer if (owned_path) |p| allocator.free(p);

            if (cfg.spill_dir) |sdir| {
                const norm_dir = std.mem.trimRight(u8, sdir, "/");
                const p = try std.fmt.allocPrint(allocator, "{s}/orb_slot_{d}.orb1", .{ norm_dir, i });
                owned_path = p;
                slot_idx_cfg.spill_path = p;
                slot_idx_cfg.spill_base_dir = norm_dir;
            }

            var idx = try OrbitalIndex.init(allocator, slot_idx_cfg);
            idx.spill_path_owned = owned_path;
            owned_path = null; // Ownership transferred to `idx`
            slots[i] = .{
                .index = idx,
                .scratch = QueryScratch.init(allocator),
            };
            inited += 1;
        }

        self.* = .{
            .allocator = allocator,
            .cfg = cfg,
            .max_slots = ms,
            .tier_commit_hash = eff_hash,
            .slots = slots,
            .ring_slots = ring_slots,
            .ring_slot_cap = ring_cap,
            .owned_ring = owned_ring,
            .worker_queues = worker_queues,
            .workers = std.ArrayList(std.Thread).init(allocator),
        };
        return self;
    }

    pub fn deinit(self: *OrbitalSlotRegistry) void {
        self.stop();

        // Free any unconsumed heap buffers left across all sharded queues
        for (self.worker_queues) |*wq| {
            while (wq.count > 0) {
                const job = wq.buf[wq.head];
                self.freeJobPayloads(job);
                wq.head = (wq.head + 1) & QUEUE_MASK;
                wq.count -= 1;
            }
        }
        self.allocator.free(self.worker_queues);

        for (self.slots) |*s| {
            s.index.deinit();
            s.scratch.deinit();
        }
        self.allocator.free(self.slots);
        if (self.owned_ring) |r| self.allocator.destroy(r);
        self.workers.deinit();
        self.allocator.destroy(self);
    }

    pub fn ringSlotsPtr(self: *const OrbitalSlotRegistry) [*]const GlimmerOrbitalForcedBlocks {
        return self.ring_slots;
    }

    pub fn ringSlice(self: *OrbitalSlotRegistry) []GlimmerOrbitalForcedBlocks {
        return self.ring_slots[0..self.ring_slot_cap];
    }

    pub fn publishSlotExWithCount(
        self: *OrbitalSlotRegistry,
        slot_id: usize,
        blocks: []const u32,
        max_l1_blk_hint: u32,
        query_pos: i32,
    ) PublishOutcome {
        if (slot_id >= self.max_slots or slot_id >= self.ring_slot_cap) return .{};
        return self.ring_slots[slot_id].publishExWithCount(
            @intCast(slot_id),
            self.tier_commit_hash,
            blocks,
            max_l1_blk_hint,
            query_pos,
            1,
            ORBITAL_TIER_MAGIC,
        );
    }

    pub fn publishSlotEx(
        self: *OrbitalSlotRegistry,
        slot_id: usize,
        blocks: []const u32,
        max_l1_blk_hint: u32,
        query_pos: i32,
    ) u32 {
        return self.publishSlotExWithCount(slot_id, blocks, max_l1_blk_hint, query_pos).seq_gen;
    }

    pub fn clearSlotRing(self: *OrbitalSlotRegistry, slot_id: usize) u32 {
        if (slot_id >= self.max_slots or slot_id >= self.ring_slot_cap) return 0;
        return self.ring_slots[slot_id].clear(@intCast(slot_id), self.tier_commit_hash);
    }

    fn freeJobPayloads(self: *OrbitalSlotRegistry, job: AsyncJob) void {
        if (job.text) |t| self.allocator.free(t);
        if (job.query_vec) |qv| self.allocator.free(qv);
    }

    pub fn start(self: *OrbitalSlotRegistry) !void {
        if (self.workers.items.len > 0) return;
        const n_w = self.worker_queues.len;
        // Pre-allocate thread handle storage BEFORE spawning any thread (zero thread leak on OOM!)
        try self.workers.ensureUnusedCapacity(n_w);
        self.running.store(true, .release);
        errdefer self.stop();
        for (0..n_w) |w_idx| {
            const th = try std.Thread.spawn(.{}, workerLoopShard, .{ self, w_idx });
            self.workers.appendAssumeCapacity(th);
        }
    }

    pub fn stop(self: *OrbitalSlotRegistry) void {
        // Set `running = false` synchronized under every shard mutex so concurrent
        // `enqueueJob` calls are rejected cleanly and `stop()` ALWAYS terminates!
        for (self.worker_queues) |*wq| {
            wq.mu.lock();
            self.running.store(false, .release);
            wq.cond.broadcast();
            wq.mu.unlock();
        }
        if (self.workers.items.len == 0) return;

        for (self.workers.items) |th| {
            th.join();
        }
        self.workers.clearRetainingCapacity();
    }

    pub fn flush(self: *OrbitalSlotRegistry) void {
        // Deadlock-free when workers aren't running: drain any pending jobs inline in FIFO order!
        if (self.workers.items.len == 0) {
            for (self.worker_queues) |*wq| {
                while (true) {
                    var job: AsyncJob = undefined;
                    {
                        wq.mu.lock();
                        if (wq.count == 0) {
                            wq.mu.unlock();
                            break;
                        }
                        job = wq.buf[wq.head];
                        wq.head = (wq.head + 1) & QUEUE_MASK;
                        wq.count -= 1;
                        wq.mu.unlock();
                    }
                    self.processJob(job);
                    _ = self.jobs_completed.fetchAdd(1, .monotonic);
                }
            }
            return;
        }

        for (self.worker_queues) |*wq| {
            wq.mu.lock();
            defer wq.mu.unlock();
            while (wq.count > 0 or wq.inflight > 0) {
                wq.done_cond.wait(&wq.mu);
            }
        }
    }

    fn enqueueJob(self: *OrbitalSlotRegistry, job: AsyncJob) bool {
        const q_idx: usize = @as(usize, job.slot_id) % self.worker_queues.len;
        const wq = &self.worker_queues[q_idx];
        wq.mu.lock();
        defer wq.mu.unlock();
        if (!self.running.load(.acquire) or wq.count >= QUEUE_CAP) {
            self.freeJobPayloads(job);
            _ = self.jobs_dropped.fetchAdd(1, .monotonic);
            return false;
        }
        wq.buf[wq.tail] = job;
        wq.tail = (wq.tail + 1) & QUEUE_MASK;
        wq.count += 1;
        _ = self.jobs_enqueued.fetchAdd(1, .monotonic);
        wq.cond.signal();
        return true;
    }

    /// Enqueues async turn ingestion on the slot's dedicated FIFO Grace worker while GPU decodes.
    pub fn enqueueIngestTurn(
        self: *OrbitalSlotRegistry,
        slot_id: usize,
        role: RecordRole,
        turn_id: u32,
        doc_id: u16,
        text: []const u8,
        start_tok: u32,
        end_tok: u32,
        surprisal_nll: f32,
    ) !bool {
        if (slot_id >= self.max_slots) return false;
        if (!self.running.load(.acquire)) {
            _ = self.jobs_dropped.fetchAdd(1, .monotonic);
            return false;
        }
        const copy = try self.allocator.dupe(u8, text);
        return self.enqueueJob(.{
            .kind = .ingest_turn,
            .slot_id = @intCast(slot_id),
            .role = role,
            .turn_id = turn_id,
            .doc_id = doc_id,
            .start_tok = start_tok,
            .end_tok = end_tok,
            .surprisal_nll = surprisal_nll,
            .text = copy,
        });
    }

    /// Enqueues async retrieval + C2C seqlock publish for `slot_id`.
    pub fn enqueueQueryPublish(
        self: *OrbitalSlotRegistry,
        slot_id: usize,
        query_text: []const u8,
        query_vec: ?[]const f32,
        max_l1_blk: u32,
    ) !bool {
        if (slot_id >= self.max_slots) return false;
        if (!self.running.load(.acquire)) {
            _ = self.jobs_dropped.fetchAdd(1, .monotonic);
            return false;
        }
        const tcopy = try self.allocator.dupe(u8, query_text);
        errdefer self.allocator.free(tcopy);
        const vcopy: ?[]f32 = if (query_vec) |qv| try self.allocator.dupe(f32, qv) else null;
        return self.enqueueJob(.{
            .kind = .query_publish,
            .slot_id = @intCast(slot_id),
            .max_l1_blk = max_l1_blk,
            .text = tcopy,
            .query_vec = vcopy,
        });
    }

    /// Enqueues async slot reset + C2C clear.
    pub fn enqueueResetSlot(self: *OrbitalSlotRegistry, slot_id: usize) bool {
        if (slot_id >= self.max_slots) return false;
        return self.enqueueJob(.{
            .kind = .reset_slot,
            .slot_id = @intCast(slot_id),
        });
    }

    /// Synchronous thread-safe per-slot turn ingestion with exact optional token byte offsets.
    pub fn ingestTurnWithOffsetsSync(
        self: *OrbitalSlotRegistry,
        slot_id: usize,
        role: RecordRole,
        turn_id: u32,
        doc_id: u16,
        text: []const u8,
        start_tok: u32,
        end_tok: u32,
        token_byte_offsets: ?[]const u32,
        surprisal_nll: f32,
    ) !usize {
        if (slot_id >= self.max_slots) return 0;
        const slot = &self.slots[slot_id];
        slot.mu.lock();
        defer slot.mu.unlock();
        const admitted = try slot.index.ingestTurn(role, turn_id, doc_id, text, start_tok, end_tok, token_byte_offsets, surprisal_nll);
        const end_blk = tokToL1Blk(if (end_tok > 0) end_tok - 1 else 0) + 1;
        _ = slot.active_max_l1_blk.fetchMax(end_blk, .release);
        return admitted;
    }

    /// Synchronous thread-safe per-slot turn ingestion.
    pub fn ingestTurnSync(
        self: *OrbitalSlotRegistry,
        slot_id: usize,
        role: RecordRole,
        turn_id: u32,
        doc_id: u16,
        text: []const u8,
        start_tok: u32,
        end_tok: u32,
        surprisal_nll: f32,
    ) !usize {
        return self.ingestTurnWithOffsetsSync(slot_id, role, turn_id, doc_id, text, start_tok, end_tok, null, surprisal_nll);
    }

    /// Synchronous thread-safe per-slot retrieval + C2C seqlock publication.
    pub fn queryAndPublishSync(
        self: *OrbitalSlotRegistry,
        slot_id: usize,
        query_text: []const u8,
        query_vec: ?[]const f32,
        max_l1_blk: u32,
    ) !u32 {
        if (slot_id >= self.max_slots) return 0;
        const slot = &self.slots[slot_id];
        slot.mu.lock();
        defer slot.mu.unlock();

        var hits: [32]RetrievalHit = undefined;
        const n_hits = try slot.index.retrieveWithScratch(
            query_text,
            query_vec,
            self.cfg.retrieve_cfg,
            &slot.scratch,
            &hits,
        );
        const resolved = slot.index.resolveForcedQsaBlocks(hits[0..n_hits], max_l1_blk, self.cfg.resolve_cfg);
        const seq = self.publishSlotEx(slot_id, resolved.slice(), max_l1_blk, -1);
        if (seq != 0) _ = self.publishes.fetchAdd(1, .monotonic);
        return seq;
    }

    pub fn resetSlotSync(self: *OrbitalSlotRegistry, slot_id: usize) void {
        if (slot_id >= self.max_slots) return;
        const slot = &self.slots[slot_id];
        slot.mu.lock();
        defer slot.mu.unlock();
        slot.index.reset();
        slot.scratch.resetIfOversized();
        slot.active_max_l1_blk.store(0, .release);
        _ = self.clearSlotRing(slot_id);
    }

    pub fn readSlotSnapshot(
        self: *const OrbitalSlotRegistry,
        slot_id: usize,
        out_blocks: *[MAX_FORCED_BLOCKS]u32,
    ) ForcedBlocksSnapshot {
        if (slot_id >= self.max_slots or slot_id >= self.ring_slot_cap) return .{};
        const snap = self.ring_slots[slot_id].readSnapshotForTier(self.tier_commit_hash, out_blocks);
        if (!snap.valid or snap.slot_id != @as(i32, @intCast(slot_id))) return .{};
        return snap;
    }

    fn processJob(self: *OrbitalSlotRegistry, job: AsyncJob) void {
        defer self.freeJobPayloads(job);
        const sid: usize = @intCast(job.slot_id);
        switch (job.kind) {
            .ingest_turn => {
                if (job.text) |t| {
                    _ = self.ingestTurnSync(
                        sid,
                        job.role,
                        job.turn_id,
                        job.doc_id,
                        t,
                        job.start_tok,
                        job.end_tok,
                        job.surprisal_nll,
                    ) catch {};
                }
            },
            .query_publish => {
                if (job.text) |t| {
                    const qv: ?[]const f32 = if (job.query_vec) |v| v else null;
                    _ = self.queryAndPublishSync(sid, t, qv, job.max_l1_blk) catch {};
                }
            },
            .reset_slot => {
                self.resetSlotSync(sid);
            },
        }
    }

    fn workerLoopShard(self: *OrbitalSlotRegistry, w_idx: usize) void {
        const wq = &self.worker_queues[w_idx];
        while (true) {
            var job: AsyncJob = undefined;
            {
                wq.mu.lock();
                while (wq.count == 0 and self.running.load(.acquire)) {
                    wq.cond.wait(&wq.mu);
                }
                if (wq.count == 0 and !self.running.load(.acquire)) {
                    wq.mu.unlock();
                    return;
                }
                job = wq.buf[wq.head];
                wq.head = (wq.head + 1) & QUEUE_MASK;
                wq.count -= 1;
                wq.inflight += 1;
                wq.mu.unlock();
            }

            self.processJob(job);

            {
                wq.mu.lock();
                wq.inflight -= 1;
                _ = self.jobs_completed.fetchAdd(1, .monotonic);
                if (wq.count == 0 and wq.inflight == 0) {
                    wq.done_cond.broadcast();
                }
                wq.mu.unlock();
            }
        }
    }
};

// =============================================================================
// 12. Comprehensive Unit Tests & Spark Grace ARM64 Latency Benchmark
// =============================================================================

fn containsBlock(blocks: []const u32, target: u32) bool {
    for (blocks) |b| {
        if (b == target) return true;
    }
    return false;
}

fn containsBlockRange(blocks: []const u32, lo: u32, hi: u32) bool {
    var b = lo;
    while (b <= hi) : (b += 1) {
        if (!containsBlock(blocks, b)) return false;
    }
    return true;
}

fn assertStrictBlockInvariants(blocks: []const u32, max_l1_blk: u32) !void {
    try std.testing.expect(blocks.len <= MAX_FORCED_BLOCKS);
    for (blocks, 0..) |b, i| {
        try std.testing.expect(b < max_l1_blk);
        if (i > 0) {
            try std.testing.expect(b > blocks[i - 1]);
        }
    }
}

fn populateSynthetic4MCorpus(
    idx: *OrbitalIndex,
    num_statements: usize,
    toks_per_stmt: u32,
) !void {
    const sectors = [_][]const u8{
        "Alpha", "Beta",  "Gamma", "Delta", "Epsilon", "Zeta",   "Theta",  "Lambda",
        "Sigma", "Omega", "Nord",  "Sable", "Cinder",  "Basalt", "Quartz", "Onyx",
    };
    const subsystems = [_][]const u8{
        "Telemetry", "Router",   "Scheduler", "Indexer", "Storage", "Ingress",
        "Metrics",   "Archiver", "Monitor",   "Gateway", "Broker",  "Pipeline",
    };
    const statuses = [_][]const u8{
        "nominal", "healthy", "synced", "verified", "standby", "buffered",
    };

    var buf: [256]u8 = undefined;
    for (0..num_statements) |i| {
        const start_tok: u32 = @intCast(i * @as(usize, toks_per_stmt));
        const end_tok: u32 = start_tok + toks_per_stmt;
        const blk_lo = tokToL1Blk(start_tok);
        const prev_ctx = blk_lo -| 1;

        // Plant 3 distinct 2-hop NoLiMa chains spread across the 4,000,000 token span
        const stmt: []const u8 = switch (i) {
            8_000 => "Dr. Evelyn Marsh leads Project Starlight.",
            52_000 => "Project Starlight deploys inside Citadel Helios.",
            91_000 => "Citadel Helios stores authorization token VORTEX-8841.",

            15_000 => "Marcus Vance directs Division Borealis.",
            63_000 => "Division Borealis operates Reactor Zephyr.",
            96_000 => "Reactor Zephyr uses emergency code QUASAR-4419.",

            3_500 => "Clara Sterling authored Protocol Solitude.",
            47_000 => "Protocol Solitude binds to Gateway Hyperion.",
            84_000 => "Gateway Hyperion enforces cipher key NEBULA-7703.",

            else => blk: {
                const sec = sectors[i % sectors.len];
                const sub = subsystems[(i / 17) % subsystems.len];
                const st = statuses[(i / 31) % statuses.len];
                const code_num = 1000 + (i % 8999);
                break :blk try std.fmt.bufPrint(
                    &buf,
                    "telemetry log entry status {s}: Node-{s}-{d} subsystem {s} heartbeat code CHK-{d}.",
                    .{ st, sec, i % 997, sub, code_num },
                );
            },
        };

        const doc_id: u16 = @intCast((i / 64) % 65535);
        _ = try idx.ingestStatement(
            .document,
            @intCast(i / 8),
            doc_id,
            stmt,
            start_tok,
            end_tok,
            prev_ctx,
            3.2,
        );
    }
}

test "Test 1: NoLiMa 2-hop fact retrieval across 100,000 statements spanning 4,000,000 tokens (100% recall)" {
    const alloc = std.testing.allocator;
    var idx = try OrbitalIndex.init(alloc, .{
        .max_ram_text_bytes = 2 * 1024 * 1024, // bounded 2 MiB RAM window
        .write_gate = .{ .bypass_gate = false, .min_surprisal_nll = 2.5 },
    });
    defer idx.deinit();

    const num_stmts: usize = 100_000;
    const toks_per_stmt: u32 = 40;
    const max_toks: u32 = @intCast(num_stmts * toks_per_stmt); // 4,000,000 tokens!
    const max_l1_blk: u32 = max_toks / QSA_BLK_SIZE; // 125,000 QSA L1 blocks

    try populateSynthetic4MCorpus(&idx, num_stmts, toks_per_stmt);
    try std.testing.expectEqual(num_stmts, idx.recordCount());

    // Confirm Space-Saving sketch detected boilerplate heavy-hitters ("telemetry", "status", "entry")
    const hh_cnt = idx.heavy_hitters.guaranteedCount(hashBytesLower64("telemetry"));
    try std.testing.expect(hh_cnt > 50_000);
    const dampen = idx.heavy_hitters.idfDampenFactor(hashBytesLower64("telemetry"), 0.008, 6.0, 0.08);
    try std.testing.expect(dampen < 0.3);

    var scratch = QueryScratch.init(alloc);
    defer scratch.deinit();

    const ChainCheck = struct {
        query: []const u8,
        hop0_rec: u32,
        hop1_rec: u32,
        hop2_rec: u32,
    };
    const chains = [_]ChainCheck{
        .{
            .query = "What authorization token is associated with Dr. Evelyn Marsh?",
            .hop0_rec = 8_000,
            .hop1_rec = 52_000,
            .hop2_rec = 91_000,
        },
        .{
            .query = "What emergency code belongs to Marcus Vance?",
            .hop0_rec = 15_000,
            .hop1_rec = 63_000,
            .hop2_rec = 96_000,
        },
        .{
            .query = "What cipher key is enforced for Clara Sterling?",
            .hop0_rec = 3_500,
            .hop1_rec = 47_000,
            .hop2_rec = 84_000,
        },
    };

    var hits: [16]RetrievalHit = undefined;
    var recall_hits: usize = 0;
    const total_targets: usize = chains.len * 3;

    for (chains) |c| {
        const n = try idx.retrieveWithScratch(c.query, null, .{ .top_k = 16 }, &scratch, &hits);
        try std.testing.expect(n >= 3);

        const resolved = idx.resolveForcedQsaBlocks(hits[0..n], max_l1_blk, .{
            .block_budget = MAX_FORCED_BLOCKS,
            .include_prev_ctx = true,
            .merge_adjacent_gap = 1,
        });
        try assertStrictBlockInvariants(resolved.slice(), max_l1_blk);

        const r0 = idx.getRecord(c.hop0_rec).?;
        const r1 = idx.getRecord(c.hop1_rec).?;
        const r2 = idx.getRecord(c.hop2_rec).?;

        if (containsBlockRange(resolved.slice(), r0.blk_lo, r0.blk_hi)) recall_hits += 1;
        if (containsBlockRange(resolved.slice(), r1.blk_lo, r1.blk_hi)) recall_hits += 1;
        if (containsBlockRange(resolved.slice(), r2.blk_lo, r2.blk_hi)) recall_hits += 1;

        try std.testing.expect(containsBlockRange(resolved.slice(), r0.blk_lo, r0.blk_hi));
        try std.testing.expect(containsBlockRange(resolved.slice(), r1.blk_lo, r1.blk_hi));
        try std.testing.expect(containsBlockRange(resolved.slice(), r2.blk_lo, r2.blk_hi));
    }

    try std.testing.expectEqual(total_targets, recall_hits);
}

test "Test 2: Update / supersede chain across 2M tokens surfaces latest revision at rank 1" {
    const alloc = std.testing.allocator;
    var idx = try OrbitalIndex.init(alloc, .{
        .max_ram_text_bytes = 2 * 1024 * 1024,
    });
    defer idx.deinit();

    const num_stmts: usize = 50_000;
    const toks_per_stmt: u32 = 40;
    const max_l1_blk: u32 = (num_stmts * toks_per_stmt) / QSA_BLK_SIZE; // 62,500 blocks (2M tokens)

    var rev_ids: [4]u32 = undefined;
    var kv_ids: [4]u32 = undefined;
    var buf: [192]u8 = undefined;

    for (0..num_stmts) |i| {
        const start_tok: u32 = @intCast(i * @as(usize, toks_per_stmt));
        const end_tok: u32 = start_tok + toks_per_stmt;
        const blk_lo = tokToL1Blk(start_tok);
        const stmt: []const u8 = switch (i) {
            2_500 => "Vault Meridian passcode is AMBER-1001.",
            17_500 => "Update: Vault Meridian passcode changed to COBALT-2042.",
            33_750 => "Correction: Vault Meridian passcode updated to CRIMSON-3088.",
            48_000 => "Final notice: Vault Meridian passcode is now OBSIDIAN-9917.",

            3_000 => "cluster_primary_port = 8080",
            18_000 => "cluster_primary_port = 8081",
            34_250 => "cluster_primary_port = 8085",
            48_500 => "cluster_primary_port = 8086",

            else => try std.fmt.bufPrint(
                &buf,
                "audit log frame-{d}: service node-{d} checksum OK-0x{x}.",
                .{ i, i % 512, (i * 2654435761) & 0xFFFF },
            ),
        };

        const rid = (try idx.ingestStatement(
            .user,
            @intCast(i),
            @intCast(i % 4096),
            stmt,
            start_tok,
            end_tok,
            blk_lo -| 1,
            3.0,
        )).?;

        switch (i) {
            2_500 => rev_ids[0] = rid,
            17_500 => rev_ids[1] = rid,
            33_750 => rev_ids[2] = rid,
            48_000 => rev_ids[3] = rid,
            3_000 => kv_ids[0] = rid,
            18_000 => kv_ids[1] = rid,
            34_250 => kv_ids[2] = rid,
            48_500 => kv_ids[3] = rid,
            else => {},
        }
    }

    // Verify exact 3-update supersede chains for both natural-language and KV facts
    try std.testing.expectEqual(rev_ids[1], idx.getRecord(rev_ids[0]).?.superseded_by);
    try std.testing.expectEqual(rev_ids[2], idx.getRecord(rev_ids[1]).?.superseded_by);
    try std.testing.expectEqual(rev_ids[3], idx.getRecord(rev_ids[2]).?.superseded_by);
    try std.testing.expectEqual(NO_SUPERSEDE, idx.getRecord(rev_ids[3]).?.superseded_by);
    try std.testing.expectEqual(rev_ids[3], idx.followSupersedeToLatest(rev_ids[0]));

    try std.testing.expectEqual(kv_ids[1], idx.getRecord(kv_ids[0]).?.superseded_by);
    try std.testing.expectEqual(kv_ids[2], idx.getRecord(kv_ids[1]).?.superseded_by);
    try std.testing.expectEqual(kv_ids[3], idx.getRecord(kv_ids[2]).?.superseded_by);
    try std.testing.expectEqual(NO_SUPERSEDE, idx.getRecord(kv_ids[3]).?.superseded_by);

    var scratch = QueryScratch.init(alloc);
    defer scratch.deinit();
    var hits: [16]RetrievalHit = undefined;

    // Query 1: Standard fact query -> Rev 3 MUST be rank 1, superseded revisions demoted!
    const n1 = try idx.retrieveWithScratch("What is the Vault Meridian passcode?", null, .{ .top_k = 16 }, &scratch, &hits);
    try std.testing.expect(n1 >= 1);
    try std.testing.expectEqual(rev_ids[3], hits[0].record_id);
    for (hits[1..n1]) |h| {
        if (h.record_id == rev_ids[0] or h.record_id == rev_ids[1] or h.record_id == rev_ids[2]) {
            try std.testing.expect(h.score < hits[0].score * 0.5);
        }
    }

    // Query 2: Stale-cue query mentioning old Rev 0 code AMBER-1001 -> Rev 3 STILL surfaces at rank 1!
    const n2 = try idx.retrieveWithScratch("Vault Meridian passcode AMBER-1001", null, .{ .top_k = 16 }, &scratch, &hits);
    try std.testing.expect(n2 >= 1);
    try std.testing.expectEqual(rev_ids[3], hits[0].record_id);

    const resolved = idx.resolveForcedQsaBlocks(hits[0..n2], max_l1_blk, .{});
    try assertStrictBlockInvariants(resolved.slice(), max_l1_blk);
    const r_latest = idx.getRecord(rev_ids[3]).?;
    try std.testing.expect(containsBlockRange(resolved.slice(), r_latest.blk_lo, r_latest.blk_hi));
    // Superseded Rev 0 block should NOT displace active blocks when prefer_active_only = true
    // (note: follow_supersede maps any superseded hit directly to Rev 3!)
    const r_stale = idx.getRecord(rev_ids[0]).?;
    try std.testing.expect(!containsBlock(resolved.slice(), r_stale.blk_lo));

    // Query 3: Code KV assignment query -> KV 3 (8086) surfaces at rank 1!
    const n3 = try idx.retrieveWithScratch("What is cluster_primary_port?", null, .{ .top_k = 8 }, &scratch, &hits);
    try std.testing.expect(n3 >= 1);
    try std.testing.expectEqual(kv_ids[3], hits[0].record_id);
}

test "Test 3: Hybrid BM25 + SIMD Dense RRF + Document-Centered MMR (10,000 x 128d slab)" {
    const alloc = std.testing.allocator;
    const n_recs: usize = 10_000;
    const dim: usize = 128;

    var idx = try OrbitalIndex.init(alloc, .{
        .write_gate = .{ .bypass_gate = true },
        .max_ram_text_bytes = 2 * 1024 * 1024,
    });
    defer idx.deinit();

    const slab_data = try alloc.alloc(f32, n_recs * dim);
    defer alloc.free(slab_data);

    var prng = std.Random.DefaultPrng.init(0x5A17_09B5);
    const rng = prng.random();

    // Generate orthogonal semantic basis directions
    var dir_target: [dim]f32 = undefined;
    var dir_cluster: [dim]f32 = undefined;
    var dir_diverse: [dim]f32 = undefined;
    for (0..dim) |d| {
        dir_target[d] = if (d < 32) 1.0 else 0.0;
        dir_cluster[d] = if (d >= 32 and d < 64) 1.0 else 0.0;
        dir_diverse[d] = if (d >= 64 and d < 96) 1.0 else 0.0;
    }
    l2Normalize(&dir_target);
    l2Normalize(&dir_cluster);
    l2Normalize(&dir_diverse);

    const target_rec: usize = 7_321;
    const diverse_rec: usize = 4_112;
    const cluster_recs = [_]usize{ 2_000, 2_001, 2_002, 2_003 };

    var buf: [160]u8 = undefined;
    for (0..n_recs) |i| {
        const start_tok: u32 = @intCast(i * 40);
        const end_tok: u32 = start_tok + 40;
        const blk_lo = tokToL1Blk(start_tok);

        const row = slab_data[i * dim .. (i + 1) * dim];
        var doc_id: u16 = @intCast(i % 2048);

        const text: []const u8 = if (i == target_rec) blk: {
            // ZERO lexical keyword overlap with query "coolant emergency shutdown protocol"
            for (0..dim) |d| {
                row[d] = dir_target[d] * 0.96 + (rng.float(f32) - 0.5) * 0.02;
            }
            l2Normalize(row);
            doc_id = 5001;
            break :blk "thermal runaway mitigation engaged across liquid loop seven.";
        } else if (i == diverse_rec) blk: {
            for (0..dim) |d| {
                row[d] = dir_target[d] * 0.62 + dir_diverse[d] * 0.78;
            }
            l2Normalize(row);
            doc_id = 5002;
            break :blk "secondary pressure valve relief checklist for turbine bay.";
        } else if (i >= cluster_recs[0] and i <= cluster_recs[cluster_recs.len - 1]) blk: {
            // Near-duplicate cluster: high similarity to query AND ~0.999 similarity to each other!
            for (0..dim) |d| {
                row[d] = dir_target[d] * 0.68 + dir_cluster[d] * 0.73 + @as(f32, @floatFromInt(i - cluster_recs[0])) * 0.0005;
            }
            l2Normalize(row);
            doc_id = 5003;
            break :blk try std.fmt.bufPrint(&buf, "redundant pump sensor reading cycle {d}.", .{i});
        } else blk: {
            // Low-similarity background embeddings concentrated in trailing dimensions 96..128
            for (0..dim) |d| {
                row[d] = if (d >= 96) (rng.float(f32) - 0.5) * 2.0 else (rng.float(f32) - 0.5) * 0.08;
            }
            l2Normalize(row);
            break :blk try std.fmt.bufPrint(&buf, "routine archive entry {d} partition {d}.", .{ i, i % 97 });
        };

        _ = try idx.ingestStatement(.document, @intCast(i), doc_id, text, start_tok, end_tok, blk_lo -| 1, 3.0);
    }

    const slab = DenseSlab.initView(slab_data, dim, null);
    try idx.attachDenseSlab(slab);

    // Verify 4-row unrolled SIMD dot-product matches scalar f64 reference
    var qvec: [dim]f32 = undefined;
    @memcpy(&qvec, &dir_target);
    var top_dense: [8]DenseHit = undefined;
    const nd = slab.scoreTopK(&qvec, &top_dense);
    try std.testing.expectEqual(@as(usize, 8), nd);
    try std.testing.expectEqual(@as(u32, target_rec), top_dense[0].record_id);

    var scalar_ref: f64 = 0.0;
    const target_row = slab.rowSlice(target_rec);
    for (0..dim) |d| {
        scalar_ref += @as(f64, target_row[d]) * @as(f64, qvec[d]);
    }
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(scalar_ref)), top_dense[0].score, 1e-5);

    // Hybrid BM25 + SIMD Dense RRF + MMR retrieval with ZERO lexical keyword overlap!
    var scratch = QueryScratch.init(alloc);
    defer scratch.deinit();
    var hits: [8]RetrievalHit = undefined;

    const n_hits = try idx.retrieveWithScratch(
        "coolant emergency shutdown protocol",
        &qvec,
        .{
            .top_k = 4,
            .enable_mmr = true,
            .mmr_lambda = 0.55,
            .recall_mmr_min_gain = 0.05,
        },
        &scratch,
        &hits,
    );
    try std.testing.expect(n_hits >= 3);
    // Zero-keyword semantic needle MUST hit rank 1!
    try std.testing.expectEqual(@as(u32, target_rec), hits[0].record_id);

    // MMR diversity check: top-3 must include the diverse record (`diverse_rec`) rather than
    // filling slots 1, 2, 3 with all 3 near-duplicates from `cluster_recs`!
    var saw_diverse = false;
    var cluster_in_top3: usize = 0;
    for (hits[0..@min(n_hits, 3)]) |h| {
        if (h.record_id == diverse_rec) saw_diverse = true;
        if (h.record_id >= cluster_recs[0] and h.record_id <= cluster_recs[cluster_recs.len - 1]) {
            cluster_in_top3 += 1;
        }
    }
    try std.testing.expect(saw_diverse);
    try std.testing.expect(cluster_in_top3 <= 1);

    // Verify exact QSA L1 block pointer hits for target_rec
    const max_l1_blk: u32 = @intCast((n_recs * 40) / QSA_BLK_SIZE);
    const resolved = idx.resolveForcedQsaBlocks(hits[0..n_hits], max_l1_blk, .{});
    try assertStrictBlockInvariants(resolved.slice(), max_l1_blk);
    const trec = idx.getRecord(@intCast(target_rec)).?;
    try std.testing.expect(containsBlockRange(resolved.slice(), trec.blk_lo, trec.blk_hi));

    // Also exercise multi-query RRF (`retrieveMultiWithScratch`)
    const qtexts = [_][]const u8{ "coolant emergency shutdown protocol", "turbine pressure valve" };
    const qvecs = [_][]const f32{ &qvec, &dir_diverse };
    const n_multi = try idx.retrieveMultiWithScratch(&qtexts, &qvecs, .{ .top_k = 4 }, &scratch, &hits);
    try std.testing.expect(n_multi >= 2);
    var saw_t = false;
    var saw_d = false;
    for (hits[0..n_multi]) |h| {
        if (h.record_id == target_rec) saw_t = true;
        if (h.record_id == diverse_rec) saw_d = true;
    }
    try std.testing.expect(saw_t and saw_d);
}

test "Test 4: C2C Seqlock ABI (64B), sorted/deduped/clamped invariants, ORB1 spill+CRC32, segmenter, and multi-threaded Grace slot registry" {
    const alloc = std.testing.allocator;

    // 4a. ABI size, alignment, offsets, and tier magic (exact match with strata_glimmer_qsa_4m.cuh)
    try std.testing.expectEqual(@as(usize, 64), @alignOf(GlimmerOrbitalForcedBlocks));
    try std.testing.expectEqual(@as(usize, 576), @sizeOf(GlimmerOrbitalForcedBlocks));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(GlimmerOrbitalForcedBlocks, "seq_gen"));
    try std.testing.expectEqual(@as(usize, 4), @offsetOf(GlimmerOrbitalForcedBlocks, "seq_commit"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(GlimmerOrbitalForcedBlocks, "tier_magic"));
    try std.testing.expectEqual(@as(usize, 12), @offsetOf(GlimmerOrbitalForcedBlocks, "count"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(GlimmerOrbitalForcedBlocks, "tier_commit_hash"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(GlimmerOrbitalForcedBlocks, "slot_id"));
    try std.testing.expectEqual(@as(usize, 28), @offsetOf(GlimmerOrbitalForcedBlocks, "query_pos"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(GlimmerOrbitalForcedBlocks, "checksum_xor"));
    try std.testing.expectEqual(@as(usize, 36), @offsetOf(GlimmerOrbitalForcedBlocks, "flags"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(GlimmerOrbitalForcedBlocks, "max_l1_blk_hint"));
    try std.testing.expectEqual(@as(usize, 44), @offsetOf(GlimmerOrbitalForcedBlocks, "reserved"));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(GlimmerOrbitalForcedBlocks, "blk_ids"));
    try std.testing.expectEqual(@as(usize, 64), @alignOf(GlimmerOrbitalForcedRing));
    try std.testing.expectEqual(@as(usize, MAX_SLOTS * 576), @sizeOf(GlimmerOrbitalForcedRing));
    try std.testing.expectEqual(@as(usize, 64), MAX_SLOTS);

    // 4b. Unsorted / duplicated / out-of-bounds / >128 block sanitization & publish
    const test_hash: u64 = 0xCAFE_BABE_8086_0042;
    var fb = GlimmerOrbitalForcedBlocks{};
    var messy: [180]u32 = undefined;
    for (0..180) |i| {
        // Mix out-of-bounds (>= 500), duplicates, and reverse order
        messy[i] = if (i % 7 == 0) 999 else @intCast((200 - (i % 150)));
    }
    const seq1 = fb.publish(3, test_hash, &messy, 500);
    try std.testing.expect(seq1 == 2 and (seq1 & 1) == 0);

    var out_blks: [MAX_FORCED_BLOCKS]u32 = undefined;
    const snap1 = fb.readSnapshotForTier(test_hash, &out_blks);
    try std.testing.expect(snap1.valid);
    try std.testing.expectEqual(@as(u32, 2), snap1.seq_gen);
    try std.testing.expectEqual(@as(u32, 2), snap1.seq_commit);
    try std.testing.expectEqual(@as(i32, 3), snap1.slot_id);
    try std.testing.expectEqual(@as(i32, -1), snap1.query_pos);
    try std.testing.expectEqual(test_hash, snap1.tier_commit_hash);
    try std.testing.expectEqual(ORBITAL_TIER_MAGIC, snap1.tier_magic);
    try std.testing.expectEqual(@as(u32, 1), snap1.flags);
    try std.testing.expectEqual(@as(u32, MAX_FORCED_BLOCKS), snap1.count);
    try assertStrictBlockInvariants(out_blks[0..snap1.count], 500);

    // Wrong tier_commit_hash MUST fail closed
    try std.testing.expect(!fb.readSnapshotForTier(test_hash ^ 1, &out_blks).valid);

    // Clear resets to 0 blocks with monotonic even seq_gen/seq_commit and flags=0
    const seq2 = fb.clear(3, test_hash);
    try std.testing.expectEqual(@as(u32, 4), seq2);
    const snap2 = fb.readSnapshotForTier(test_hash, &out_blks);
    try std.testing.expect(snap2.valid);
    try std.testing.expectEqual(@as(u32, 4), snap2.seq_commit);
    try std.testing.expectEqual(@as(u32, 0), snap2.count);
    try std.testing.expectEqual(@as(u32, 0), snap2.flags);

    // 4c. Concurrent multi-threaded dual-counter seqlock tear-free torture test
    var shared_fb = GlimmerOrbitalForcedBlocks{};
    var stop_flag = std.atomic.Value(bool).init(false);
    var torn_count = std.atomic.Value(u64).init(0);
    var valid_reads = std.atomic.Value(u64).init(0);

    const ReaderCtx = struct {
        fb_ptr: *const GlimmerOrbitalForcedBlocks,
        expected_hash: u64,
        stop: *std.atomic.Value(bool),
        torn: *std.atomic.Value(u64),
        valid: *std.atomic.Value(u64),

        fn run(ctx: *@This()) void {
            var local: [MAX_FORCED_BLOCKS]u32 = undefined;
            while (!ctx.stop.load(.acquire)) {
                const s = ctx.fb_ptr.readSnapshotForTier(ctx.expected_hash, &local);
                if (!s.valid) continue;
                _ = ctx.valid.fetchAdd(1, .monotonic);
                if (s.seq_gen != s.seq_commit) {
                    _ = ctx.torn.fetchAdd(1, .monotonic);
                    continue;
                }
                if (s.count == 0) continue;
                // Writer alternates between all-even blocks (2,4,6..64) and all-odd blocks (101,103..163)
                const first_parity = local[0] & 1;
                for (local[1..s.count]) |b| {
                    if ((b & 1) != first_parity) {
                        _ = ctx.torn.fetchAdd(1, .monotonic);
                        break;
                    }
                }
            }
        }
    };
    var rctx = ReaderCtx{
        .fb_ptr = &shared_fb,
        .expected_hash = test_hash,
        .stop = &stop_flag,
        .torn = &torn_count,
        .valid = &valid_reads,
    };
    const rth = try std.Thread.spawn(.{}, ReaderCtx.run, .{&rctx});

    var pat_even: [32]u32 = undefined;
    var pat_odd: [32]u32 = undefined;
    for (0..32) |i| {
        pat_even[i] = @intCast((i + 1) * 2);
        pat_odd[i] = @intCast(101 + i * 2);
    }
    for (0..15_000) |iter| {
        if ((iter & 1) == 0) {
            _ = shared_fb.publish(7, test_hash, &pat_even, 1000);
        } else {
            _ = shared_fb.publish(7, test_hash, &pat_odd, 1000);
        }
    }
    stop_flag.store(true, .release);
    rth.join();
    try std.testing.expectEqual(@as(u64, 0), torn_count.load(.acquire));

    // 4d. Streaming Statement Segmenter + Write Gate
    const doc_text =
        \\Dr. Ada Lovelace set timeout_ms = 3.5 seconds.
        \\Okay, thanks!
        \\```zig
        \\const port: u16 = 8086;
        \\```
        \\{"service": "orbital_qsa", "port": 8086}
    ;
    var spans = try segmentText(alloc, doc_text, 640, 768, null, .{});
    defer spans.deinit();
    try std.testing.expect(spans.items.len >= 4);

    // Streaming chunked ingestion matches batch boundaries cleanly
    var sseg = StreamingSegmenter.init(alloc, .{}, 640);
    defer sseg.deinit();
    var emitted = std.ArrayList(StreamingSegmenter.EmittedStatement).init(alloc);
    defer {
        for (emitted.items) |em| alloc.free(em.text);
        emitted.deinit();
    }
    try sseg.feedChunk("Dr. Ada Lovelace set timeout_ms = 3.5 seconds.\nOkay, ", 32, &emitted);
    try sseg.feedChunk("thanks!\n{\"service\": \"orbital_qsa\", \"port\": 8086}", 32, &emitted);
    try sseg.flush(&emitted);
    try std.testing.expectEqual(@as(usize, 3), emitted.items.len);

    // Write gate skips conversational filler with low surprisal, admits factual/high-NLL
    const filler_facts = extractFacts("Okay, thanks!");
    try std.testing.expect(!evaluateWriteGate(.user, "Okay, thanks!", 0.4, &filler_facts, .{}).admit);
    try std.testing.expect(evaluateWriteGate(.user, "Okay, thanks!", 4.2, &filler_facts, .{}).admit);
    const kv_facts = extractFacts("timeout_ms = 3500");
    try std.testing.expect(evaluateWriteGate(.user, "timeout_ms = 3500", 0.5, &kv_facts, .{}).admit);

    // 4e. Bounded RAM eviction + ORB1 spill log + CRC32 corruption detection + path/size bounds
    try std.testing.expectError(error.InvalidSpillPath, validateSpillPath(""));
    try std.testing.expectError(error.InvalidSpillPath, validateSpillPath("/tmp/../etc/passwd"));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try std.posix.fchmodat(tmp.dir.fd, ".", 0o700, 0);
    const tmp_dir = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(tmp_dir);
    const spill_path = try std.fmt.allocPrint(alloc, "{s}/slot0.orb1", .{tmp_dir});
    defer alloc.free(spill_path);

    {
        var spill_idx = try OrbitalIndex.init(alloc, .{
            .max_ram_text_bytes = 512, // tiny 512B RAM cap forces eviction!
            .spill_path = spill_path,
            .spill_max_bytes = 64 * 1024,
            .always_spill_on_ingest = true,
            .write_gate = .{ .bypass_gate = true },
        });
        defer spill_idx.deinit();

        var sbuf: [128]u8 = undefined;
        for (0..32) |i| {
            const st = try std.fmt.bufPrint(&sbuf, "Spilled statement #{d}: node_id=NODE-{d} checksum=0x{x}.", .{ i, i, i * 1337 });
            _ = try spill_idx.ingestStatement(.document, @intCast(i), 0, st, @intCast(i * 32), @intCast((i + 1) * 32), @intCast(i), 3.0);
        }
        // RAM arena stayed strictly bounded <= 512 bytes despite > 1.8 KB ingested!
        try std.testing.expect(spill_idx.text_arena.ramBytesUsed() <= 512);
        try std.testing.expect(spill_idx.text_arena.total_evicted_bytes > 0);

        // Old record 0 was evicted from RAM, but transparent ORB1 CRC32 read recovers it byte-for-byte!
        var allocated = false;
        const rec0_txt = (try spill_idx.readRecordText(0, alloc, &allocated)).?;
        defer if (allocated) alloc.free(rec0_txt);
        try std.testing.expect(allocated);
        try std.testing.expectEqualStrings("Spilled statement #0: node_id=NODE-0 checksum=0x0.", rec0_txt);
    }

    // Reopen ORB1 log with wrong tier_magic or wrong tier_commit_hash MUST fail closed!
    try std.testing.expectError(
        error.Orb1TierMismatch,
        Orb1SpillLog.openOrCreate(spill_path, 64 * 1024, 0, DEFAULT_TIER_COMMIT_HASH),
    );
    try std.testing.expectError(
        error.Orb1TierMismatch,
        Orb1SpillLog.openOrCreate(spill_path, 64 * 1024, ORBITAL_TIER_MAGIC, DEFAULT_TIER_COMMIT_HASH ^ 0xFF),
    );
    try std.testing.expectError(
        error.Orb1TierMismatch,
        Orb1SpillLog.openOrCreate(spill_path, 64 * 1024, ORBITAL_TIER_MAGIC, 0),
    );

    // Reopen ORB1 log with exact matching tier binding and replay all 32 records, then flip 1 bit!
    {
        var log = try Orb1SpillLog.openOrCreate(spill_path, 64 * 1024, ORBITAL_TIER_MAGIC, DEFAULT_TIER_COMMIT_HASH);
        defer log.close();
        var replayed = std.ArrayList(Orb1DecodedRecord).init(alloc);
        defer {
            for (replayed.items) |d| alloc.free(d.text);
            replayed.deinit();
        }
        try log.replayAll(alloc, &replayed);
        try std.testing.expectEqual(@as(usize, 32), replayed.items.len);

        // Flip 1 byte in first frame payload and confirm CRC32 error
        var b1: [1]u8 = undefined;
        _ = try log.file.preadAll(&b1, ORB1_FILE_HEADER_SIZE + ORB1_FRAME_HEADER_SIZE);
        b1[0] ^= 0xFF;
        try log.file.seekTo(ORB1_FILE_HEADER_SIZE + ORB1_FRAME_HEADER_SIZE);
        try log.file.writeAll(&b1);
        try std.testing.expectError(error.CorruptOrb1Frame, log.readRecordAt(ORB1_FILE_HEADER_SIZE, alloc));
    }

    // Enforce max_file_bytes bound strictly
    const tiny_path = try std.fmt.allocPrint(alloc, "{s}/tiny.orb1", .{tmp_dir});
    defer alloc.free(tiny_path);
    {
        var tiny = try Orb1SpillLog.openOrCreate(tiny_path, 128, ORBITAL_TIER_MAGIC, DEFAULT_TIER_COMMIT_HASH);
        defer tiny.close();
        const dummy_rec = OrbitalRecord{
            .record_id = 0,
            .role = .user,
            .turn_id = 0,
            .start_tok = 0,
            .end_tok = 32,
            .blk_lo = 0,
            .blk_hi = 0,
            .prev_ctx_blk_lo = 0,
            .surprisal_nll = 3.0,
        };
        try std.testing.expectError(
            error.SpillSizeLimitExceeded,
            tiny.appendRecord(&dummy_rec, "This string easily exceeds the tiny 128-byte ORB1 file size limit!"),
        );
    }

    // 4f. Multi-threaded Grace OrbitalSlotRegistry (8 slots, 2 async workers, zero leaks!)
    const reg = try OrbitalSlotRegistry.init(alloc, .{
        .max_slots = 8,
        .num_workers = 2,
        .tier_commit_hash = test_hash,
    }, null);
    defer reg.deinit();
    try reg.start();

    for (0..8) |slot| {
        var tbuf: [160]u8 = undefined;
        const turn_txt = try std.fmt.bufPrint(
            &tbuf,
            "Slot-{d} anchor: Commander Vega-{d} guards Artifact-{d} at Vault-{d}.",
            .{ slot, slot, slot * 11, slot * 100 },
        );
        const st: u32 = @intCast(10_000 + slot * 512);
        try std.testing.expect(try reg.enqueueIngestTurn(slot, .document, 1, @intCast(slot), turn_txt, st, st + 64, 3.5));
    }
    reg.flush();

    for (0..8) |slot| {
        var qbuf: [96]u8 = undefined;
        const q = try std.fmt.bufPrint(&qbuf, "What does Commander Vega-{d} guard?", .{slot});
        try std.testing.expect(try reg.enqueueQueryPublish(slot, q, null, 2000));
    }
    reg.flush();

    for (0..8) |slot| {
        var sblks: [MAX_FORCED_BLOCKS]u32 = undefined;
        const s = reg.readSlotSnapshot(slot, &sblks);
        try std.testing.expect(s.valid);
        try std.testing.expectEqual(@as(i32, @intCast(slot)), s.slot_id);
        try std.testing.expectEqual(test_hash, s.tier_commit_hash);
        try std.testing.expect(s.count >= 1);
        const expected_blk: u32 = tokToL1Blk(@intCast(10_000 + slot * 512));
        try std.testing.expect(containsBlock(sblks[0..s.count], expected_blk));
        try assertStrictBlockInvariants(sblks[0..s.count], 2000);
    }

    // Async reset clears C2C forced blocks cleanly
    try std.testing.expect(reg.enqueueResetSlot(0));
    reg.flush();
    var clr_blks: [MAX_FORCED_BLOCKS]u32 = undefined;
    const clr_snap = reg.readSlotSnapshot(0, &clr_blks);
    try std.testing.expect(clr_snap.valid);
    try std.testing.expectEqual(@as(u32, 0), clr_snap.count);
}

test "Test 5: Grace ARM64 wall-clock latency benchmark on 100K statements (4M simulated tokens)" {
    const alloc = std.testing.allocator;
    var idx = try OrbitalIndex.init(alloc, .{
        .max_ram_text_bytes = 2 * 1024 * 1024,
    });
    defer idx.deinit();

    const num_stmts: usize = 100_000;
    const toks_per_stmt: u32 = 40;
    const max_l1_blk: u32 = (num_stmts * toks_per_stmt) / QSA_BLK_SIZE; // 125,000 blocks (4M tokens)

    const t_ing_start = try std.time.Instant.now();
    try populateSynthetic4MCorpus(&idx, num_stmts, toks_per_stmt);
    const ing_ns = (try std.time.Instant.now()).since(t_ing_start);

    var scratch = QueryScratch.init(alloc);
    defer scratch.deinit();
    var hits: [16]RetrievalHit = undefined;
    var ring = GlimmerOrbitalForcedRing{};

    const queries = [_][]const u8{
        "What authorization token is associated with Dr. Evelyn Marsh?",
        "What emergency code belongs to Marcus Vance?",
        "What cipher key is enforced for Clara Sterling?",
        "Where does Project Starlight deploy inside Citadel Helios?",
        "Which subsystem Node-Alpha-42 reported heartbeat code CHK-1234?",
    };

    // Warmup
    for (queries) |q| {
        const n = try idx.retrieveWithScratch(q, null, .{ .top_k = 16 }, &scratch, &hits);
        const res = idx.resolveForcedQsaBlocks(hits[0..n], max_l1_blk, .{});
        _ = ring.publishSlot(0, DEFAULT_TIER_COMMIT_HASH, res.slice(), max_l1_blk);
    }

    // Measure 100 full end-to-end retrievals (BM25 + 2-hop graph + MMR + block resolve + C2C seqlock publish)
    const n_iters: usize = 100;
    var latencies_ns: [n_iters]u64 = undefined;
    var total_ns: u64 = 0;

    for (0..n_iters) |it| {
        const q = queries[it % queries.len];
        const t0 = try std.time.Instant.now();
        const n = try idx.retrieveWithScratch(q, null, .{ .top_k = 16 }, &scratch, &hits);
        const res = idx.resolveForcedQsaBlocks(hits[0..n], max_l1_blk, .{});
        _ = ring.publishSlot(0, DEFAULT_TIER_COMMIT_HASH, res.slice(), max_l1_blk);
        const dt = (try std.time.Instant.now()).since(t0);
        latencies_ns[it] = dt;
        total_ns += dt;
    }

    std.sort.pdq(u64, &latencies_ns, {}, std.sort.asc(u64));
    const min_us = @as(f64, @floatFromInt(latencies_ns[0])) / 1000.0;
    const p50_us = @as(f64, @floatFromInt(latencies_ns[n_iters / 2])) / 1000.0;
    const mean_us = @as(f64, @floatFromInt(total_ns)) / @as(f64, @floatFromInt(n_iters)) / 1000.0;
    const p95_us = @as(f64, @floatFromInt(latencies_ns[(n_iters * 95) / 100])) / 1000.0;
    const max_us = @as(f64, @floatFromInt(latencies_ns[n_iters - 1])) / 1000.0;
    const ing_ms = @as(f64, @floatFromInt(ing_ns)) / 1_000_000.0;

    // Also benchmark Hybrid BM25 + SIMD Dense (10,000 x 128d) RRF + MMR end-to-end
    const dense_n: usize = 10_000;
    const dim: usize = 128;
    const slab_buf = try alloc.alloc(f32, dense_n * dim);
    defer alloc.free(slab_buf);
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    for (0..dense_n) |r| {
        const row = slab_buf[r * dim .. (r + 1) * dim];
        for (0..dim) |d| row[d] = rng.float(f32) - 0.5;
        l2Normalize(row);
    }
    var qvec: [dim]f32 = undefined;
    for (0..dim) |d| qvec[d] = rng.float(f32) - 0.5;
    l2Normalize(&qvec);
    try idx.attachDenseSlab(DenseSlab.initView(slab_buf, dim, null));

    const d_iters: usize = 50;
    var d_lat_ns: [d_iters]u64 = undefined;
    var d_total_ns: u64 = 0;
    for (0..d_iters) |it| {
        const q = queries[it % queries.len];
        const t0 = try std.time.Instant.now();
        const n = try idx.retrieveWithScratch(q, &qvec, .{ .top_k = 16 }, &scratch, &hits);
        const res = idx.resolveForcedQsaBlocks(hits[0..n], max_l1_blk, .{});
        _ = ring.publishSlot(1, DEFAULT_TIER_COMMIT_HASH, res.slice(), max_l1_blk);
        const dt = (try std.time.Instant.now()).since(t0);
        d_lat_ns[it] = dt;
        d_total_ns += dt;
    }

    // Verify published C2C snapshots from benchmark loops are valid & tear-free
    var verify_blks: [MAX_FORCED_BLOCKS]u32 = undefined;
    const snap0 = ring.readSlotSnapshotForTier(0, DEFAULT_TIER_COMMIT_HASH, &verify_blks);
    try std.testing.expect(snap0.valid and snap0.tier_magic == ORBITAL_TIER_MAGIC and snap0.count > 0);
    const snap1 = ring.readSlotSnapshotForTier(1, DEFAULT_TIER_COMMIT_HASH, &verify_blks);
    try std.testing.expect(snap1.valid and snap1.tier_magic == ORBITAL_TIER_MAGIC and snap1.count > 0);

    std.sort.pdq(u64, &d_lat_ns, {}, std.sort.asc(u64));
    const d_p50_us = @as(f64, @floatFromInt(d_lat_ns[d_iters / 2])) / 1000.0;
    const d_p95_us = @as(f64, @floatFromInt(d_lat_ns[(d_iters * 95) / 100])) / 1000.0;
    const d_mean_us = @as(f64, @floatFromInt(d_total_ns)) / @as(f64, @floatFromInt(d_iters)) / 1000.0;

    std.debug.print(
        "\n[Wave 5-OrbitalGrace Benchmark | opt={s} | 100K stmts / 4M toks]\n" ++
            "  Ingest 100K stmts: {d:.1} ms\n" ++
            "  Lexical + 2-Hop Graph + MMR + Resolve + C2C Publish (100K stmts): " ++
            "min={d:.1} us, p50={d:.1} us ({d:.3} ms), mean={d:.1} us, p95={d:.1} us ({d:.3} ms), max={d:.1} us\n" ++
            "  Hybrid BM25 + SIMD Dense (10K x 128d) RRF + MMR + C2C Publish:    " ++
            "p50={d:.1} us ({d:.3} ms), mean={d:.1} us, p95={d:.1} us ({d:.3} ms)\n",
        .{
            @tagName(builtin_mod.mode),
            ing_ms,
            min_us,
            p50_us,
            p50_us / 1000.0,
            mean_us,
            p95_us,
            p95_us / 1000.0,
            max_us,
            d_p50_us,
            d_p50_us / 1000.0,
            d_mean_us,
            d_p95_us,
            d_p95_us / 1000.0,
        },
    );

    // Strictly enforce < 2 ms budget in optimized builds on Spark Grace ARM64
    if (builtin_mod.mode != .Debug) {
        try std.testing.expect(p50_us < 2000.0);
        try std.testing.expect(p95_us < 2000.0);
        try std.testing.expect(d_p50_us < 2000.0);
        try std.testing.expect(d_p95_us < 2000.0);
    }
}

test "Test 6: Bit-Exact CUDA strata_glimmer_qsa_4m.cuh Wire Contract & Deterministic Golden Vector" {
    // Exact golden vector matching glimmer_qsa4m::host_publish_orbital_forced in strata_glimmer_qsa_4m.cuh
    const slot_id: i32 = 5;
    const tier_commit_hash: u64 = 0x1122_3344_5566_7788;
    const query_pos: i32 = 2_097_151;
    const max_l1_blk_hint: u32 = 131_072;
    const flags: u32 = 1;
    const golden_blks = [_]u32{ 7, 42, 1024, 65535, 131071 };

    var entry = GlimmerOrbitalForcedBlocks{};
    const seq = entry.publishEx(
        slot_id,
        tier_commit_hash,
        &golden_blks,
        max_l1_blk_hint,
        query_pos,
        flags,
        ORBITAL_TIER_MAGIC,
    );
    try std.testing.expectEqual(@as(u32, 2), seq);

    // Compute expected upgraded order-sensitive checksum_xor independently via spec formula
    const h_lo: u32 = 0x5566_7788;
    const h_hi: u32 = 0x1122_3344;
    var exp_ck: u32 = 0x9E37_79B9;
    exp_ck ^= ORBITAL_TIER_MAGIC;
    exp_ck ^= rotl32(h_lo, 7) ^ rotl32(h_hi, 19);
    exp_ck ^= rotl32(@as(u32, @bitCast(slot_id)), 11) ^ (@as(u32, 5) *% 0x85EB_CA6B);
    exp_ck ^= rotl32(@as(u32, @bitCast(query_pos)), 17) ^ rotl32(flags, 23);
    exp_ck ^= rotl32(max_l1_blk_hint, 29);
    for (golden_blks, 0..) |b, i| {
        const idx: u32 = @intCast(i);
        const mixed = (b *% 0x27D4_EB2D) +% ((idx +% 1) *% 0x1656_67B1);
        exp_ck ^= rotl32(mixed, (idx *% 7 +% 5) & 31);
    }
    // Canonical cross-language golden constant matching C++/CUDA Wave 5-HardenCUDA!
    try std.testing.expectEqual(@as(u32, 0xB148_5904), exp_ck);
    try std.testing.expectEqual(@as(u32, 0xB148_5904), entry.checksum_xor);

    // Inspect raw 576-byte wire image byte-by-byte at every exact offset
    const wire = std.mem.asBytes(&entry);
    try std.testing.expectEqual(@as(usize, 576), wire.len);
    try std.testing.expectEqual(@as(u32, 2), std.mem.readInt(u32, wire[0..4], .little));
    try std.testing.expectEqual(@as(u32, 2), std.mem.readInt(u32, wire[4..8], .little));
    try std.testing.expectEqual(ORBITAL_TIER_MAGIC, std.mem.readInt(u32, wire[8..12], .little));
    try std.testing.expectEqual(@as(u32, 5), std.mem.readInt(u32, wire[12..16], .little));
    try std.testing.expectEqual(tier_commit_hash, std.mem.readInt(u64, wire[16..24], .little));
    try std.testing.expectEqual(slot_id, std.mem.readInt(i32, wire[24..28], .little));
    try std.testing.expectEqual(query_pos, std.mem.readInt(i32, wire[28..32], .little));
    try std.testing.expectEqual(@as(u32, 0xB148_5904), std.mem.readInt(u32, wire[32..36], .little));
    try std.testing.expectEqual(flags, std.mem.readInt(u32, wire[36..40], .little));
    try std.testing.expectEqual(max_l1_blk_hint, std.mem.readInt(u32, wire[40..44], .little));
    for (wire[44..64]) |b| try std.testing.expectEqual(@as(u8, 0), b);
    for (golden_blks, 0..) |gb, i| {
        const off = 64 + i * 4;
        try std.testing.expectEqual(gb, std.mem.readInt(u32, wire[off..][0..4], .little));
    }
    for (wire[64 + golden_blks.len * 4 .. 576]) |b| try std.testing.expectEqual(@as(u8, 0), b);

    // Dual-counter seqlock & integrity fail-closed checks
    var out_blks: [MAX_FORCED_BLOCKS]u32 = undefined;
    const ok_snap = entry.readSnapshotForTier(tier_commit_hash, &out_blks);
    try std.testing.expect(ok_snap.valid);
    try std.testing.expectEqualSlices(u32, &golden_blks, out_blks[0..ok_snap.count]);

    // Untiered read (expected_tier_commit_hash == 0) MUST fail closed!
    try std.testing.expect(!entry.readSnapshot(&out_blks).valid);

    // Torn dual-counter mismatch (seq_commit != seq_gen) MUST be rejected
    var torn = entry;
    torn.seq_commit = 0;
    try std.testing.expect(!torn.readSnapshotForTier(tier_commit_hash, &out_blks).valid);

    // Checksum bit flip MUST be rejected
    var bad_ck = entry;
    bad_ck.checksum_xor ^= 1;
    try std.testing.expect(!bad_ck.readSnapshotForTier(tier_commit_hash, &out_blks).valid);

    // Swapping h_lo/h_hi of tier_commit_hash MUST change checksum_xor!
    const swapped_hash = ((tier_commit_hash & 0xFFFF_FFFF) << 32) | (tier_commit_hash >> 32);
    try std.testing.expect(
        GlimmerOrbitalForcedBlocks.computeChecksumXor(ORBITAL_TIER_MAGIC, swapped_hash, slot_id, query_pos, flags, max_l1_blk_hint, [_]u32{0} ** 5, &golden_blks) != entry.checksum_xor,
    );

    // Flipping max_l1_blk_hint to 0 MUST be caught by checksum + validation!
    var bad_hint = entry;
    bad_hint.max_l1_blk_hint = 0;
    try std.testing.expect(!bad_hint.readSnapshotForTier(tier_commit_hash, &out_blks).valid);

    // Non-zero reserved word MUST be caught even if checksum were recomputed!
    var bad_resv = entry;
    bad_resv.reserved[2] = 1;
    bad_resv.checksum_xor = GlimmerOrbitalForcedBlocks.computeChecksumXor(
        ORBITAL_TIER_MAGIC,
        tier_commit_hash,
        slot_id,
        query_pos,
        flags,
        max_l1_blk_hint,
        bad_resv.reserved,
        &golden_blks,
    );
    try std.testing.expect(!bad_resv.readSnapshotForTier(tier_commit_hash, &out_blks).valid);

    // Position swap in blk_ids MUST be caught by order-sensitive checksum_xor!
    var swapped = entry;
    swapped.blk_ids[0] = golden_blks[1];
    swapped.blk_ids[1] = golden_blks[0];
    try std.testing.expect(!swapped.readSnapshotForTier(tier_commit_hash, &out_blks).valid);
}

test "Test 7: Wave 5-HardenZig P0/P1 Regressions (Seqlock, ORB1 Security+TailRecovery, Sharded FIFO, NaN/Caps)" {
    const alloc = std.testing.allocator;
    const thash: u64 = 0xDEAD_BEEF_8086_7777;

    // 7a. Tail zeroing on shrinking publish, fail-closed publish validation, and bounded odd-seqlock spin!
    {
        var fb = GlimmerOrbitalForcedBlocks{};
        const big = [_]u32{ 10, 20, 30, 40, 50 };
        try std.testing.expectEqual(@as(u32, 2), fb.publish(1, thash, &big, 100));
        try std.testing.expectEqual(@as(u32, 50), fb.blk_ids[4]);

        // Shrink publish to 2 blocks -> blk_ids[2..128] MUST be zeroed!
        const small = [_]u32{ 5, 15 };
        try std.testing.expectEqual(@as(u32, 4), fb.publish(1, thash, &small, 100));
        for (fb.blk_ids[2..MAX_FORCED_BLOCKS]) |v| {
            try std.testing.expectEqual(@as(u32, 0), v);
        }

        // Fail-closed publish checks: wrong magic, zero hash, negative slot_id
        try std.testing.expectEqual(@as(u32, 0), fb.publishEx(1, thash, &small, 100, -1, 1, 0));
        try std.testing.expectEqual(@as(u32, 0), fb.publishEx(1, 0, &small, 100, -1, 1, ORBITAL_TIER_MAGIC));
        try std.testing.expectEqual(@as(u32, 0), fb.publishEx(-1, thash, &small, 100, -1, 1, ORBITAL_TIER_MAGIC));

        // Slot ID mismatch in GlimmerOrbitalForcedRing.readSlotSnapshotForTier MUST fail closed!
        var ring = GlimmerOrbitalForcedRing{};
        _ = ring.slots[2].publish(5, thash, &small, 100); // wrong slot_id = 5 inside ring slot 2
        var out_b: [MAX_FORCED_BLOCKS]u32 = undefined;
        try std.testing.expect(!ring.readSlotSnapshotForTier(2, thash, &out_b).valid);

        // Stuck odd seq_gen MUST NOT spin infinitely (bounded spin returns 0 cleanly!)
        var stuck = GlimmerOrbitalForcedBlocks{};
        stuck.seq_gen = 1;
        try std.testing.expectEqual(@as(u32, 0), stuck.publish(0, thash, &small, 100));
    }

    // 7b. OrbitalSlotRegistry: reject tier_commit_hash == 0, reject shared single-file spill_path,
    //     isolate per-slot spill_dir files, deadlock-free flush without workers, and 0/50 FIFO supersede order!
    {
        try std.testing.expectError(
            error.InvalidTierCommitHash,
            OrbitalSlotRegistry.init(alloc, .{ .max_slots = 4, .tier_commit_hash = 0 }, null),
        );

        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try std.posix.fchmodat(tmp.dir.fd, ".", 0o700, 0);
        const tmp_dir = try tmp.dir.realpathAlloc(alloc, ".");
        defer alloc.free(tmp_dir);
        const shared_file = try std.fmt.allocPrint(alloc, "{s}/shared.orb1", .{tmp_dir});
        defer alloc.free(shared_file);

        // Shared spill_path across 4 slots MUST fail closed!
        try std.testing.expectError(
            error.SharedSpillPathForbidden,
            OrbitalSlotRegistry.init(alloc, .{
                .max_slots = 4,
                .tier_commit_hash = thash,
                .index_cfg = .{ .spill_path = shared_file },
            }, null),
        );

        // Per-slot `spill_dir` creates distinct `orb_slot_<sid>.orb1` files with 0o600 permissions & flock!
        const reg_spill = try OrbitalSlotRegistry.init(alloc, .{
            .max_slots = 4,
            .num_workers = 4,
            .tier_commit_hash = thash,
            .spill_dir = tmp_dir,
            .index_cfg = .{
                .max_ram_text_bytes = 512,
                .always_spill_on_ingest = true,
                .write_gate = .{ .bypass_gate = true },
            },
        }, null);
        defer reg_spill.deinit();

        // Flush when workers NOT started MUST return immediately (no deadlock!)
        reg_spill.flush();

        // Opening slot 0's live spill file again MUST fail with SpillFileLocked (exclusive flock!)
        const slot0_file = try std.fmt.allocPrint(alloc, "{s}/orb_slot_0.orb1", .{tmp_dir});
        defer alloc.free(slot0_file);
        try std.testing.expectError(
            error.SpillFileLocked,
            Orb1SpillLog.openOrCreateForSlot(slot0_file, 64 * 1024, ORBITAL_TIER_MAGIC, thash, 0),
        );

        // Verify strict 0o600 file mode on slot 0 spill file
        const st0 = try std.posix.fstat(reg_spill.slots[0].index.spill_log.?.file.handle);
        try std.testing.expectEqual(@as(u32, 0o600), @as(u32, @intCast(st0.mode & 0o777)));

        // Start 4 workers and fire 50 rapid sequential supersede updates to slot 0 -> MUST have 0/50 inversions!
        try reg_spill.start();
        var sbuf: [128]u8 = undefined;
        for (0..50) |rev| {
            const txt = try std.fmt.bufPrint(&sbuf, "cluster_fifo_token = REV-{d:0>3}", .{rev});
            const st_tok: u32 = @intCast(rev * 32);
            try std.testing.expect(try reg_spill.enqueueIngestTurn(0, .user, @intCast(rev), @intCast(rev + 1), txt, st_tok, st_tok + 32, 4.0));
        }
        reg_spill.flush();

        const fk = hashPair64(hashNormalizedPhrase64("cluster_fifo_token"), hashBytesLower64("__val__"));
        const latest_rid = reg_spill.slots[0].index.fact_latest.get(fk).?;
        try std.testing.expectEqual(@as(u32, 49), latest_rid);
        for (0..49) |r| {
            try std.testing.expectEqual(@as(u32, @intCast(r + 1)), reg_spill.slots[0].index.records.items[r].superseded_by);
        }
        try std.testing.expectEqual(NO_SUPERSEDE, reg_spill.slots[0].index.records.items[49].superseded_by);

        // After stop(), enqueueJob MUST reject cleanly (no non-terminating stop!)
        reg_spill.stop();
        try std.testing.expect(!(try reg_spill.enqueueIngestTurn(0, .user, 99, 99, "cluster_fifo_token = REV-099", 2000, 2032, 4.0)));
    }

    // 7c. ORB1 Security: backslash traversal, /etc block, symlink O_NOFOLLOW, u64 overflow, torn-EOF recovery vs mid-file corrupt
    {
        try std.testing.expectError(error.InvalidSpillPath, validateSpillPath("..\\etc\\passwd"));
        try std.testing.expectError(error.InvalidSpillPath, validateSpillPath("/etc/shadow"));
        try std.testing.expectError(error.InvalidSpillPath, validateSpillPath("/tmp/dir/"));

        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try std.posix.fchmodat(tmp.dir.fd, ".", 0o700, 0);
        const tmp_dir = try tmp.dir.realpathAlloc(alloc, ".");
        defer alloc.free(tmp_dir);

        // Group/world-accessible spill dir MUST be rejected fail-closed!
        try tmp.dir.makeDir("loose_orb1_dir");
        try std.posix.fchmodat(tmp.dir.fd, "loose_orb1_dir", 0o755, 0);
        const loose_dir = try std.fmt.allocPrint(alloc, "{s}/loose_orb1_dir", .{tmp_dir});
        defer alloc.free(loose_dir);
        try std.testing.expectError(
            error.InsecureSpillDirPermissions,
            Orb1SpillLog.openOrCreateInDir(loose_dir, "blocked.orb1", 64 * 1024, ORBITAL_TIER_MAGIC, thash, 0),
        );
        try std.testing.expectError(error.FileNotFound, tmp.dir.access("loose_orb1_dir/blocked.orb1", .{}));

        // unlinkWhileLocked removes the file while exclusive flock is still held before close()!
        {
            var ul = try Orb1SpillLog.openOrCreateInDir(tmp_dir, "locked_rm.orb1", 64 * 1024, ORBITAL_TIER_MAGIC, thash, 0);
            try tmp.dir.access("locked_rm.orb1", .{});
            ul.unlinkWhileLocked();
            try std.testing.expectError(error.FileNotFound, tmp.dir.access("locked_rm.orb1", .{}));
            ul.close();
        }

        // Symlink O_NOFOLLOW rejection
        const real_target = try std.fmt.allocPrint(alloc, "{s}/real.orb1", .{tmp_dir});
        defer alloc.free(real_target);
        const sym_path = try std.fmt.allocPrint(alloc, "{s}/link.orb1", .{tmp_dir});
        defer alloc.free(sym_path);
        try std.posix.symlink(real_target, sym_path);
        try std.testing.expectError(
            error.InvalidSpillPath,
            Orb1SpillLog.openOrCreate(sym_path, 64 * 1024, ORBITAL_TIER_MAGIC, thash),
        );

        // Write 3 valid frames, then append a truncated partial frame at EOF -> replayAll recovers 3 intact records!
        const rec_path = try std.fmt.allocPrint(alloc, "{s}/recover.orb1", .{tmp_dir});
        defer alloc.free(rec_path);
        {
            var log = try Orb1SpillLog.openOrCreateForSlot(rec_path, 64 * 1024, ORBITAL_TIER_MAGIC, thash, 2);
            defer log.close();
            for (0..3) |i| {
                const r = OrbitalRecord{
                    .record_id = @intCast(i),
                    .role = .user,
                    .turn_id = @intCast(i),
                    .start_tok = @intCast(i * 32),
                    .end_tok = @intCast((i + 1) * 32),
                    .blk_lo = @intCast(i),
                    .blk_hi = @intCast(i),
                    .prev_ctx_blk_lo = @intCast(i),
                    .surprisal_nll = 3.0,
                };
                _ = try log.appendRecord(&r, "Valid record payload.");
            }
            // Checked u64 maxInt offset MUST return CorruptOrb1Frame (never panic/wrap!)
            try std.testing.expectError(error.CorruptOrb1Frame, log.readRecordAt(std.math.maxInt(u64) - 8, alloc));

            // Append 11 trailing garbage bytes simulating crash mid-frame write at EOF
            try log.file.seekTo(log.write_pos);
            try log.file.writeAll("PARTIAL_EOF");
        }

        // Reopen with wrong slot_id MUST fail closed!
        try std.testing.expectError(
            error.Orb1TierMismatch,
            Orb1SpillLog.openOrCreateForSlot(rec_path, 64 * 1024, ORBITAL_TIER_MAGIC, thash, 3),
        );

        // Reopen with matching slot_id -> replayAll recovers all 3 intact records cleanly!
        {
            var log = try Orb1SpillLog.openOrCreateForSlot(rec_path, 64 * 1024, ORBITAL_TIER_MAGIC, thash, 2);
            defer log.close();
            var replayed = std.ArrayList(Orb1DecodedRecord).init(alloc);
            defer {
                for (replayed.items) |d| alloc.free(d.text);
                replayed.deinit();
            }
            try log.replayAll(alloc, &replayed);
            try std.testing.expectEqual(@as(usize, 3), replayed.items.len);
            try std.testing.expect(log.recovered_tail_truncation);

            // Bounded replay cap check
            var capped = std.ArrayList(Orb1DecodedRecord).init(alloc);
            defer {
                for (capped.items) |d| alloc.free(d.text);
                capped.deinit();
            }
            try std.testing.expectError(error.ReplayBudgetExceeded, log.replayAllBounded(alloc, &capped, 2, 1024 * 1024));
        }
    }

    // 7d. StreamingSegmenter buffer cap, evaluateWriteGate NaN, idfDampenFactor <= 0, DenseSlab NaN sort, prev_ctx cap
    {
        // Unclosed code fence must stay bounded <= max_streaming_buf_bytes
        var sseg = StreamingSegmenter.init(alloc, .{ .max_segment_bytes = 64, .max_streaming_buf_bytes = 256 }, 0);
        defer sseg.deinit();
        var em = std.ArrayList(StreamingSegmenter.EmittedStatement).init(alloc);
        defer {
            for (em.items) |e| alloc.free(e.text);
            em.deinit();
        }
        const runon = "```python\n" ++ ("x" ** 1024);
        try sseg.feedChunk(runon, 256, &em);
        try std.testing.expect(sseg.buf.items.len <= 256);
        try std.testing.expect(em.items.len >= 1);

        // NaN surprisal MUST NOT bypass min_char_len in evaluateWriteGate
        const empty_facts = ExtractedFacts{};
        try std.testing.expect(!evaluateWriteGate(.user, "hi", std.math.nan(f32), &empty_facts, .{}).admit);

        // idfDampenFactor with threshold_ratio <= 0 MUST return 1.0 (no div-by-zero/NaN!)
        var sk = SpaceSavingSketch.init();
        for (0..100) |_| sk.observe(42);
        try std.testing.expectEqual(@as(f32, 1.0), sk.idfDampenFactor(42, 0.0, 6.0, 0.08));
        try std.testing.expectEqual(@as(f32, 1.0), sk.idfDampenFactor(42, -1.0, 6.0, 0.08));

        // DenseSlab with NaN rows MUST NOT UB during scoreTopK / sort
        var nan_data = [_]f32{ std.math.nan(f32), 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0 };
        const qv = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
        const slab = DenseSlab.initView(&nan_data, 4, null);
        var dhits: [4]DenseHit = undefined;
        const n_dh = slab.scoreTopK(&qv, &dhits);
        try std.testing.expectEqual(@as(usize, 1), n_dh);
        try std.testing.expectEqual(@as(u32, 1), dhits[0].record_id);

        // prev_ctx_blk_lo expansion capped to <= 4 blocks per hit so Hit #0 cannot starve budget!
        var idx = try OrbitalIndex.init(alloc, .{ .write_gate = .{ .bypass_gate = true } });
        defer idx.deinit();
        const r0 = (try idx.ingestStatement(.document, 0, 1, "Alpha sentinel A = 1", 3200, 3232, 0, 4.0)).?;
        const r1 = (try idx.ingestStatement(.document, 1, 2, "Beta sentinel B = 2", 6400, 6432, 6400, 4.0)).?;
        const fake_hits = [_]RetrievalHit{
            .{ .record_id = r0, .score = 10.0, .blk_lo = 100, .blk_hi = 100, .prev_ctx_blk_lo = 0, .superseded_by = NO_SUPERSEDE },
            .{ .record_id = r1, .score = 9.0, .blk_lo = 200, .blk_hi = 200, .prev_ctx_blk_lo = 200, .superseded_by = NO_SUPERSEDE },
        };
        const resolved = idx.resolveForcedQsaBlocks(&fake_hits, 500, .{ .block_budget = 8, .max_prev_ctx_blocks_per_hit = 4 });
        // Hit #0 expands at most 1 (core blk 100) + 4 (96..99) = 5 blocks, leaving room for Hit #1 (blk 200)!
        try std.testing.expect(containsBlock(resolved.slice(), 100));
        try std.testing.expect(containsBlock(resolved.slice(), 200));
        try std.testing.expect(!containsBlock(resolved.slice(), 0));
    }
}

test "narmer-orbital 100M cold index: >4M block IDs up to 3,125,000 exact" {
    const alloc = std.testing.allocator;
    try std.testing.expectEqual(@as(u32, 100_000_000), MAX_100M_TOKENS);
    try std.testing.expectEqual(@as(u32, 3_125_000), MAX_100M_BLOCKS);
    try std.testing.expectEqual(@as(u32, 0), MAX_100M_TOKENS % QSA_BLK_SIZE);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try std.posix.fchmodat(tmp.dir.fd, ".", 0o700, 0);
    const tmp_abs = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(tmp_abs);
    const spill_path = try std.fs.path.join(alloc, &.{ tmp_abs, "orb_100m.orb1" });
    defer alloc.free(spill_path);

    // 1. Default 4M cap still rejects >4M frames (preserves orbital-qsa behavior!)
    var spill_4m = try Orb1SpillLog.openOrCreateForSlot(
        spill_path,
        16 * 1024 * 1024,
        ORBITAL_TIER_MAGIC,
        DEFAULT_TIER_COMMIT_HASH,
        0,
    );
    const far_pos_50m: u32 = 50_000_000;
    const far_blk_50m: u32 = tokToL1Blk(far_pos_50m); // 1,562,500
    const far_pos_end: u32 = 99_999_968;
    const far_blk_end: u32 = tokToL1Blk(far_pos_end); // 3,124,999
    try std.testing.expectEqual(@as(u32, 1_562_500), far_blk_50m);
    try std.testing.expectEqual(@as(u32, 3_124_999), far_blk_end);

    const rec_50m = OrbitalRecord{
        .record_id = 0,
        .role = .document,
        .turn_id = 1,
        .start_tok = far_pos_50m,
        .end_tok = far_pos_50m + 32,
        .blk_lo = far_blk_50m,
        .blk_hi = far_blk_50m,
        .prev_ctx_blk_lo = far_blk_50m,
        .surprisal_nll = 5.0,
    };
    try std.testing.expectError(error.CorruptOrb1Frame, spill_4m.appendRecord(&rec_50m, "secret_50m = 42"));
    spill_4m.close();

    // 2. 100M OrbitalIndex + Orb1SpillLog accepts pos=50M and pos=99,999,968 cleanly
    var idx = try OrbitalIndex.init(alloc, .{
        .write_gate = .{ .bypass_gate = true },
        .max_tokens = MAX_100M_TOKENS,
        .spill_path = spill_path,
        .spill_base_dir = tmp_abs,
        .always_spill_on_ingest = true,
        .tier_commit_hash = DEFAULT_TIER_COMMIT_HASH,
    });
    defer idx.deinit();

    const r0 = (try idx.ingestStatement(.document, 0, 1, "vault_key_50m = ALPHA_50M", far_pos_50m, far_pos_50m + 32, far_pos_50m, 5.0)).?;
    const r1 = (try idx.ingestStatement(.document, 1, 2, "vault_key_99m = OMEGA_99M", far_pos_end, MAX_100M_TOKENS, far_pos_end, 5.0)).?;
    try std.testing.expectEqual(far_blk_50m, idx.getRecord(r0).?.blk_lo);
    try std.testing.expectEqual(far_blk_end, idx.getRecord(r1).?.blk_lo);

    // 3. Retrieval + block resolver + C2C ring handoff preserve exact >4M u32 block IDs!
    const hits = [_]RetrievalHit{
        .{ .record_id = r0, .score = 10.0, .blk_lo = far_blk_50m, .blk_hi = far_blk_50m, .prev_ctx_blk_lo = far_blk_50m, .superseded_by = NO_SUPERSEDE },
        .{ .record_id = r1, .score = 9.0, .blk_lo = far_blk_end, .blk_hi = far_blk_end, .prev_ctx_blk_lo = far_blk_end, .superseded_by = NO_SUPERSEDE },
    };
    const resolved = idx.resolveForcedQsaBlocks(&hits, MAX_100M_BLOCKS, .{ .block_budget = 8, .merge_adjacent_gap = 0 });
    try std.testing.expectEqual(@as(usize, 2), resolved.len);
    try std.testing.expectEqual(far_blk_50m, resolved.blocks[0]);
    try std.testing.expectEqual(far_blk_end, resolved.blocks[1]);
    try assertStrictBlockInvariants(resolved.slice(), MAX_100M_BLOCKS);

    var ring = GlimmerOrbitalForcedRing{};
    const seq = ring.publishSlot(0, DEFAULT_TIER_COMMIT_HASH, resolved.slice(), MAX_100M_BLOCKS);
    try std.testing.expect(seq > 0 and (seq & 1) == 0);
    var out_blks: [MAX_FORCED_BLOCKS]u32 = [_]u32{0} ** MAX_FORCED_BLOCKS;
    const snap = ring.readSlotSnapshotForTier(0, DEFAULT_TIER_COMMIT_HASH, &out_blks);
    try std.testing.expect(snap.valid);
    try std.testing.expectEqual(@as(u32, 2), snap.count);
    try std.testing.expectEqual(far_blk_50m, out_blks[0]);
    try std.testing.expectEqual(far_blk_end, out_blks[1]);

    // 4. Out-of-bounds blk_id == MAX_100M_BLOCKS (3,125,000) is strictly clamped out
    const oob_in = [_]u32{ far_blk_50m, MAX_100M_BLOCKS, far_blk_end };
    var clean_oob: [MAX_FORCED_BLOCKS]u32 = [_]u32{0} ** MAX_FORCED_BLOCKS;
    const clean_n = GlimmerOrbitalForcedBlocks.sanitizeBlocks(&oob_in, MAX_100M_BLOCKS, &clean_oob);
    try std.testing.expectEqual(@as(u32, 2), clean_n);
    try std.testing.expectEqual(far_blk_50m, clean_oob[0]);
    try std.testing.expectEqual(far_blk_end, clean_oob[1]);

    // 5. Replay 100M spill file cleanly
    var replayed = std.ArrayList(Orb1DecodedRecord).init(alloc);
    defer {
        for (replayed.items) |d| alloc.free(d.text);
        replayed.deinit();
    }
    try idx.spill_log.?.replayAll(alloc, &replayed);
    try std.testing.expectEqual(@as(usize, 2), replayed.items.len);
    try std.testing.expectEqual(far_blk_50m, replayed.items[0].record.blk_lo);
    try std.testing.expectEqual(far_blk_end, replayed.items[1].record.blk_lo);
}

test "orbital-qsa: 2MiB NVFP4 KV slab spill_slab/load_slab wiring, LRU eviction, CRC32C catch, and hook callbacks" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(dir);

    // 1. Real DirectSlabPager backing with hot budget = 2 slabs
    var idx = try OrbitalIndex.init(alloc, .{
        .tier_magic = ORBITAL_TIER_MAGIC,
        .tier_commit_hash = DEFAULT_TIER_COMMIT_HASH,
        .max_tokens = MAX_4M_TOKENS,
        .kv_slab_dir = dir,
        .kv_slab_disk_cap_bytes = 6 * mflash_io.SLAB_DISK_STRIDE,
        .kv_slab_hot_budget = 2,
    });
    defer idx.deinit();

    const s0 = try alloc.alignedAlloc(u8, mflash_io.DIRECT_ALIGN, mflash_io.SLAB_BYTES);
    defer alloc.free(s0);
    const s1 = try alloc.alignedAlloc(u8, mflash_io.DIRECT_ALIGN, mflash_io.SLAB_BYTES);
    defer alloc.free(s1);
    const s2 = try alloc.alignedAlloc(u8, mflash_io.DIRECT_ALIGN, mflash_io.SLAB_BYTES);
    defer alloc.free(s2);
    const rd = try alloc.alignedAlloc(u8, mflash_io.DIRECT_ALIGN, mflash_io.SLAB_BYTES);
    defer alloc.free(rd);

    for (s0, 0..) |*b, i| b.* = @truncate((i * 19) ^ 0xA1);
    for (s1, 0..) |*b, i| b.* = @truncate((i * 31) ^ 0xB2);
    for (s2, 0..) |*b, i| b.* = @truncate((i * 47) ^ 0xC3);

    // Fill 3 slabs with hot budget = 2 -> slab 1 spills automatically to NVMe (Sink-0 protected!)
    try idx.recordKvSlabHot(0, s0);
    try idx.recordKvSlabHot(1, s1);
    try idx.recordKvSlabHot(2, s2);
    try std.testing.expect(idx.kv_slab_stats.spills >= 1);
    try std.testing.expect(idx.kv_slab_pager.?.isResident(0, 0));
    try std.testing.expect(idx.kv_slab_pager.?.isSpilled(0, 1));
    try std.testing.expect(idx.kv_slab_pager.?.isResident(0, 2));

    // Cold block recall via ensureBlocksResident reloads slab 1 (L1 blk 18 is strictly inside slab 1!)
    const reloaded_n = try idx.ensureBlocksResident(&[_]u32{18});
    try std.testing.expectEqual(@as(usize, 1), reloaded_n);
    try std.testing.expect(idx.kv_slab_pager.?.isResident(0, 1));
    try idx.loadKvSlab(1, rd);
    try std.testing.expectEqualSlices(u8, s1, rd);

    // Slab 2 was spilled when slab 1 reloaded -> corrupt slab 2 on disk and confirm fail-closed CRC catch!
    try std.testing.expect(idx.kv_slab_pager.?.isSpilled(0, 2));
    const off2 = idx.kv_slab_pager.?.fileOffsetForSlab(0, 2).?;
    const fd = idx.kv_slab_pager.?.backingFd();
    const C = struct {
        extern "c" fn pread(fd: c_int, buf: *anyopaque, count: usize, offset: i64) isize;
        extern "c" fn pwrite(fd: c_int, buf: *const anyopaque, count: usize, offset: i64) isize;
    };
    var page_buf: [4096]u8 align(4096) = undefined;
    const corrupt_off = off2 + mflash_io.SLAB_HEADER_PAGE_BYTES;
    try std.testing.expectEqual(@as(isize, 4096), C.pread(fd, @ptrCast(&page_buf), 4096, corrupt_off));
    page_buf[42] ^= 0x04;
    try std.testing.expectEqual(@as(isize, 4096), C.pwrite(fd, @ptrCast(&page_buf), 4096, corrupt_off));
    @memset(rd, 0x33);
    try std.testing.expectError(error.CorruptCrc, idx.loadKvSlab(2, rd));
    try std.testing.expectEqual(@as(u8, 0x33), rd[0]);
    try std.testing.expectEqual(@as(u64, 1), idx.kv_slab_stats.crc_errors);

    // 2. External KvSlabHooks fire spill_slab/load_slab during ingestStatement + ensureBlocksResident
    const HookState = struct {
        spills: usize = 0,
        loads: usize = 0,
        last_spilled: u32 = 0,
        last_loaded: u32 = 0,
        fn spillCb(ctx: ?*anyopaque, _: i32, slab_idx: u32) callconv(.c) bool {
            const st: *@This() = @ptrCast(@alignCast(ctx.?));
            st.spills += 1;
            st.last_spilled = slab_idx;
            return true;
        }
        fn loadCb(ctx: ?*anyopaque, _: i32, slab_idx: u32) callconv(.c) bool {
            const st: *@This() = @ptrCast(@alignCast(ctx.?));
            st.loads += 1;
            st.last_loaded = slab_idx;
            return true;
        }
    };
    var hs = HookState{};
    var idx2 = try OrbitalIndex.init(alloc, .{
        .tier_magic = ORBITAL_TIER_MAGIC,
        .tier_commit_hash = DEFAULT_TIER_COMMIT_HASH,
        .max_tokens = MAX_4M_TOKENS,
        .kv_slab_hot_budget = 2,
    });
    defer idx2.deinit();
    idx2.attachKvSlabHooks(.{
        .ctx = @ptrCast(&hs),
        .spill_slab = HookState.spillCb,
        .load_slab = HookState.loadCb,
    }, 2);

    // Ingest statements in slabs 0 (tok 0), 1 (tok 600), and 2 (tok 1200) -> triggers spill_slab(1)!
    _ = try idx2.ingestStatement(.document, 0, 0, "Project Atlas key is ALPHA-101.", 0, 20, 0, 5.0);
    _ = try idx2.ingestStatement(.document, 1, 0, "Project Beacon key is BETA-202.", 600, 620, 600, 5.0);
    _ = try idx2.ingestStatement(.document, 2, 0, "Project Cipher key is GAMMA-303.", 1200, 1220, 1200, 5.0);
    try std.testing.expectEqual(@as(usize, 1), hs.spills);
    try std.testing.expectEqual(@as(u32, 1), hs.last_spilled);
    try std.testing.expect(idx2.kv_spilled_slabs.contains(1));

    // Recalling block in slab 1 (tok 600 / 32 = blk 18) triggers load_slab(1)!
    const n_rel = try idx2.ensureBlocksResident(&[_]u32{tokToL1Blk(600)});
    try std.testing.expectEqual(@as(usize, 1), n_rel);
    try std.testing.expectEqual(@as(usize, 1), hs.loads);
    try std.testing.expectEqual(@as(u32, 1), hs.last_loaded);
}

test "glimmer_orbital_qsa: exact token_byte_offsets prevent block drift under skewed byte density" {
    const alloc = std.testing.allocator;
    // Build a skewed prompt: 200 dense 16-byte tokens early ("AAAAAAAAAAAAAAAA"),
    // then a needle spanning 16 tokens starting at tok 200, then 200 sparse 1-byte tokens ("x").
    var text = std.ArrayList(u8).init(alloc);
    defer text.deinit();
    var offs = std.ArrayList(u32).init(alloc);
    defer offs.deinit();

    var i: usize = 0;
    while (i < 200) : (i += 1) {
        try offs.append(@intCast(text.items.len));
        if (i == 199) {
            try text.appendSlice("AAAAAAAAAAAAAAA\n");
        } else {
            try text.appendSlice("AAAAAAAAAAAAAAAA");
        }
    }
    const needle_tok_start: u32 = @intCast(offs.items.len); // 200 (blk 6)
    const needle_toks = [_][]const u8{
        "Proj", "ect ", "Ze", "phyr", " sec", "ret ", "tok", "en ",
        "is ",  "EX",   "AC", "T-77", "42",   "-OK",  ".",   "\n",
    };
    for (needle_toks) |nt| {
        try offs.append(@intCast(text.items.len));
        try text.appendSlice(nt);
    }
    const needle_tok_end: u32 = @intCast(offs.items.len); // 216 (blk 6)
    i = 0;
    while (i < 200) : (i += 1) {
        try offs.append(@intCast(text.items.len));
        try text.append('x');
    }
    const total_toks: u32 = @intCast(offs.items.len);
    const exact_blk_lo = tokToL1Blk(needle_tok_start);
    try std.testing.expectEqual(@as(u32, 6), exact_blk_lo);

    // 1. With exact offsets: 0-block drift!
    var segs_exact = try segmentText(alloc, text.items, 0, total_toks, offs.items, .{});
    defer segs_exact.deinit();
    var found_exact: ?SegmentedSpan = null;
    for (segs_exact.items) |sp| {
        if (std.mem.indexOf(u8, text.items[sp.byte_start..sp.byte_end], "EXACT-7742-OK") != null) {
            found_exact = sp;
            break;
        }
    }
    try std.testing.expect(found_exact != null);
    try std.testing.expectEqual(needle_tok_start, found_exact.?.start_tok);
    // `trimSpanBounds` trims the trailing `\n` token (tok 215), so exclusive end_tok is 215.
    try std.testing.expectEqual(needle_tok_end - 1, found_exact.?.end_tok);
    try std.testing.expectEqual(exact_blk_lo, found_exact.?.blk_lo);

    // 2. Without offsets (linear interp): drifts far off block 6 (proving root cause of 4.14M miss!).
    var segs_lin = try segmentText(alloc, text.items, 0, total_toks, null, .{});
    defer segs_lin.deinit();
    var found_lin: ?SegmentedSpan = null;
    for (segs_lin.items) |sp| {
        if (std.mem.indexOf(u8, text.items[sp.byte_start..sp.byte_end], "EXACT-7742-OK") != null) {
            found_lin = sp;
            break;
        }
    }
    try std.testing.expect(found_lin != null);
    try std.testing.expect(found_lin.?.blk_lo > exact_blk_lo + 2);
}

test "extractFacts splits KEY=VAL assignments so query_entity_boost hits both needles at top_k=16" {
    const alloc = std.testing.allocator;

    const facts = extractFacts("[LIVE_AUDIT_150K] LIVE_EARLY_KEY=QUASAR_4419");
    try std.testing.expect((facts.flags & RecordFlags.HAS_ASSIGNMENT) != 0);
    const h_early_key = hashBytesLower64("LIVE_EARLY_KEY");
    const h_early_val = hashBytesLower64("QUASAR_4419");
    var has_key = false;
    var has_val = false;
    for (facts.entity_hashes[0..facts.n_entities]) |eh| {
        if (eh == h_early_key) has_key = true;
        if (eh == h_early_val) has_val = true;
    }
    try std.testing.expect(has_key);
    try std.testing.expect(has_val);
    try std.testing.expect(facts.n_fact_keys >= 1);

    // TICKET-8842 and colon:num identifiers remain intact.
    const f_misc = extractFacts("Ref TICKET-8842 on endpoint spark:8091");
    const h_tkt = hashBytesLower64("TICKET-8842");
    var has_tkt = false;
    for (f_misc.entity_hashes[0..f_misc.n_entities]) |eh| {
        if (eh == h_tkt) has_tkt = true;
    }
    try std.testing.expect(has_tkt);

    // End-to-end: LIVE_EARLY_KEY=QUASAR_4419 and LIVE_MID_KEY=PULSAR_8832 outrank
    // 24 entity-linked distractor records sharing query words & ORB1 at top_k=16.
    var idx = try OrbitalIndex.init(alloc, .{});
    defer idx.deinit();

    const early_id = (try idx.ingestStatement(
        .user,
        1,
        1,
        "[LIVE_AUDIT_150K] LIVE_EARLY_KEY=QUASAR_4419",
        151_532,
        151_548,
        tokToL1Blk(151_532),
        0.0,
    )).?;
    for (0..12) |i| {
        var dbuf: [220]u8 = undefined;
        const dtxt = try std.fmt.bufPrint(
            &dbuf,
            "Audit note {d} from earlier conversation messages in ORB1 memory assigned runtime flag value exact name {d}.",
            .{ i, i + 100 },
        );
        const st: u32 = @intCast(200_000 + i * 2_000);
        _ = try idx.ingestStatement(.user, @intCast(2 + i), 1, dtxt, st, st + 20, tokToL1Blk(st), 0.0);
    }
    const mid_id = (try idx.ingestStatement(
        .user,
        14,
        1,
        "[LIVE_AUDIT_650K] LIVE_MID_KEY=PULSAR_8832",
        651_751,
        651_767,
        tokToL1Blk(651_751),
        0.0,
    )).?;
    for (0..12) |i| {
        var dbuf: [220]u8 = undefined;
        const dtxt = try std.fmt.bufPrint(
            &dbuf,
            "Conversation summary {d} about ORB1 memory earlier messages runtime flag values assigned lines {d}.",
            .{ i, i + 200 },
        );
        const st: u32 = @intCast(700_000 + i * 2_000);
        _ = try idx.ingestStatement(.user, @intCast(15 + i), 1, dtxt, st, st + 20, tokToL1Blk(st), 0.0);
    }

    var scratch = QueryScratch.init(alloc);
    defer scratch.deinit();
    var hits: [16]RetrievalHit = undefined;
    const q = "In the earlier conversation messages, two audit lines assigned values to LIVE_EARLY_KEY and LIVE_MID_KEY. Print the final runtime flag value resolved from ALIAS_NEBULA_9 in ORB1 memory, followed by the exact assigned value of LIVE_EARLY_KEY (not its variable name), followed by the exact assigned value of LIVE_MID_KEY (not its variable name), separated by +.";
    const n = try idx.retrieveWithScratch(q, null, .{ .top_k = 16 }, &scratch, &hits);
    try std.testing.expect(n >= 2);
    var early_rank: ?usize = null;
    var mid_rank: ?usize = null;
    for (hits[0..n], 0..) |h, ri| {
        if (h.record_id == early_id) early_rank = ri;
        if (h.record_id == mid_id) mid_rank = ri;
    }
    try std.testing.expect(early_rank != null and early_rank.? < 2);
    try std.testing.expect(mid_rank != null and mid_rank.? < 2);
}

test "Source : prose does not false-chain supersede & maxLexicalScore blocks N× forward-boost blowup" {
    const alloc = std.testing.allocator;

    // 1. Plain bare-colon prose citation does NOT emit a single-key __val__ fact key.
    const f_src = extractFacts("Source : \" Rupert Downes Memorial Lecture and Medal \" .");
    try std.testing.expectEqual(@as(usize, 0), f_src.n_fact_keys);
    try std.testing.expectEqual(@as(u8, 0), f_src.flags & RecordFlags.HAS_ASSIGNMENT);
    // Code/identifier bare-colon key still chains normally.
    const f_code = extractFacts("cluster_primary_port: 8086");
    try std.testing.expectEqual(@as(usize, 1), f_code.n_fact_keys);
    try std.testing.expect((f_code.flags & RecordFlags.HAS_ASSIGNMENT) != 0);

    // 2. 180 unrelated .document `Source : ...` records + `"fuel source"` in a multi-handle
    //    query must NOT drown `[HOP1] ALIAS_NEBULA_9 -> TICKET-8842` or trip bm25_cutoff.
    var idx = try OrbitalIndex.init(alloc, .{});
    defer idx.deinit();

    const hop1_id = (try idx.ingestStatement(
        .tool,
        1,
        1,
        "[HOP1] alias ALIAS_NEBULA_9 maps strictly to ticket TICKET-8842.",
        10_000,
        10_020,
        tokToL1Blk(10_000),
        5.0,
    )).?;
    var last_src_id: u32 = 0;
    for (0..180) |i| {
        var b: [160]u8 = undefined;
        const s = try std.fmt.bufPrint(&b, "Source : \" Rupert Downes Memorial Lecture {d} and Medal \" .", .{i});
        const st: u32 = @intCast(20_000 + i * 100);
        last_src_id = (try idx.ingestStatement(.document, @intCast(2 + i), @intCast(2 + i), s, st, st + 15, tokToL1Blk(st), 0.0)).?;
        try std.testing.expectEqual(NO_SUPERSEDE, idx.records.items[last_src_id].superseded_by);
    }
    // Verify none of the Source : records formed a supersede chain.
    try std.testing.expectEqual(@as(u64, 0), idx.total_supersedes_linked);

    const q =
        "Return a single JSON object with these exact keys and nothing else:\n" ++
        "- orb1_flag: final runtime flag resolved from ALIAS_NEBULA_9 in ORB1 memory\n" ++
        "- n50k: exact value of NEEDLE_50K_KEY\n" ++
        "- rotate_latest: ONLY the current active value of ROTATE_SECRET_KEY after overrides\n" ++
        "- power_incident: brief phrase stating what caused the backup power system to change fuel source overnight";

    var scratch = QueryScratch.init(alloc);
    defer scratch.deinit();
    var hits: [16]RetrievalHit = undefined;
    var n = try idx.retrieveWithScratch(q, null, .{ .top_k = 12 }, &scratch, &hits);
    try std.testing.expect(n >= 1);
    try std.testing.expectEqual(hop1_id, hits[0].record_id);

    // 3. Even if all 180 `Source :` records WERE manually supersede-chained onto `last_src_id`,
    //    `maxLexicalScore` prevents 180× score inflation so `ALIAS_NEBULA_9` still wins #1!
    for (1..180) |i| {
        idx.records.items[i].superseded_by = @intCast(i + 1);
    }
    n = try idx.retrieveWithScratch(q, null, .{ .top_k = 12 }, &scratch, &hits);
    try std.testing.expect(n >= 1);
    try std.testing.expectEqual(hop1_id, hits[0].record_id);
    // Check `bm25_cutoff = max * 0.35` keeps `hop1_id` at 100% of max.
    try std.testing.expect(hits[0].bm25_score > 0.0);
    if (n > 1) {
        try std.testing.expect(hits[0].bm25_score >= hits[1].bm25_score);
    }
}

test "segmentText: mid-line fences, unclosed fences, C extern-C braces, and LaTeX braces never swallow needles" {
    const alloc = std.testing.allocator;

    var doc = std.ArrayList(u8).init(alloc);
    defer doc.deinit();

    // 1. Mid-line odd triple-backticks in comments / literals must NOT open a code fence.
    try doc.appendSlice("// doc comment mentioning inline fence (` ``` `) once\n");
    try doc.appendSlice("const sample = \"```python\\n\";\n");
    for (0..45) |i| {
        try doc.writer().print("extern int cuda_dispatch_stub_{d}(void *ptr_{d}, size_t n_{d});\n", .{ i, i, i });
    }
    try doc.appendSlice("[LIVE_AUDIT] seg_fence_key=VAL_FENCE_101\n");

    // 2. Unclosed line-start markdown fence must auto-reset after max_segment_bytes.
    try doc.appendSlice("```c\n");
    for (0..60) |i| {
        try doc.writer().print("static inline int unclosed_fence_line_{d}(int a_{d}, int b_{d}) {{ return a_{d} + b_{d}; }}\n", .{ i, i, i, i, i });
    }
    try doc.appendSlice("[LIVE_AUDIT] seg_unclosed_key=VAL_UNCLOSED_202\n");

    // 3. C/CUDA unclosed `extern "C" {` and char literal `'{'` must NOT enter json_depth.
    try doc.appendSlice("extern \"C\" {\n");
    try doc.appendSlice("if (*p == '{') return 1;\n");
    for (0..45) |i| {
        try doc.writer().print("extern cudaError_t cudaLaunchEx_{d}(const void *fn_{d}, unsigned int flags_{d});\n", .{ i, i, i });
    }
    try doc.appendSlice("[LIVE_AUDIT] seg_cuda_key=VAL_CUDA_303\n");
    try doc.appendSlice("}\n");

    // 4. LaTeX / OpenWebMath braces must NOT enter json_depth.
    try doc.appendSlice("Let $f(x) = \\frac{x^2 + 1}{x - 1}$ and \\begin{align}\n");
    for (0..45) |i| {
        try doc.writer().print("x_{d} &= \\sum_{{k=1}}^{{{d}}} \\frac{{1}}{{k^2 + {d}}} \\\\\n", .{ i, i + 1, i });
    }
    try doc.appendSlice("[LIVE_AUDIT] seg_latex_key=VAL_LATEX_404\n");

    // 5. Real JSON object > 1024 B must cap cleanly at <= 1024 B and reset json_depth.
    try doc.appendSlice("{\"big_blob\": \"");
    try doc.appendNTimes('z', 1400);
    try doc.appendSlice("\"}\n");
    try doc.appendSlice("[LIVE_AUDIT] seg_json_key=VAL_JSON_505\n");

    // 6. Standard small JSON object still stays intact as a single segment.
    try doc.appendSlice("{\"service\": \"orbital_qsa\", \"port\": 8086}\n");

    var spans = try segmentText(alloc, doc.items, 0, 10_000, null, .{});
    defer spans.deinit();

    // Every [LIVE_AUDIT] needle must be isolated as its own tiny segment (<= 64 B),
    // and no JSON segment may exceed 1024 B.
    const expected_needles = [_][]const u8{
        "[LIVE_AUDIT] seg_fence_key=VAL_FENCE_101",
        "[LIVE_AUDIT] seg_unclosed_key=VAL_UNCLOSED_202",
        "[LIVE_AUDIT] seg_cuda_key=VAL_CUDA_303",
        "[LIVE_AUDIT] seg_latex_key=VAL_LATEX_404",
        "[LIVE_AUDIT] seg_json_key=VAL_JSON_505",
    };
    var seen_isolated = [_]bool{false} ** expected_needles.len;
    var saw_small_json = false;
    for (spans.items) |sp| {
        const seg = doc.items[sp.byte_start..sp.byte_end];
        if (std.mem.startsWith(u8, seg, "{\"big_blob\"")) {
            try std.testing.expect(seg.len <= 1024);
        }
        if (std.mem.eql(u8, seg, "{\"service\": \"orbital_qsa\", \"port\": 8086}")) {
            saw_small_json = true;
        }
        for (expected_needles, 0..) |nd, k| {
            if (std.mem.eql(u8, seg, nd)) {
                seen_isolated[k] = true;
            }
        }
    }
    try std.testing.expect(saw_small_json);
    for (seen_isolated) |ok| {
        try std.testing.expect(ok);
    }

    // End-to-end OrbitalIndex retrieval finds all 5 needles with 1-block spans!
    var idx = try OrbitalIndex.init(alloc, .{});
    defer idx.deinit();
    _ = try idx.ingestTurn(.user, 1, 1, doc.items, 0, 10_000, null, 0.0);

    var scratch = QueryScratch.init(alloc);
    defer scratch.deinit();
    var hits: [16]RetrievalHit = undefined;
    const q = "Return seg_fence_key, seg_unclosed_key, seg_cuda_key, seg_latex_key, seg_json_key";
    const nh = try idx.retrieveWithScratch(q, null, .{ .top_k = 16 }, &scratch, &hits);
    try std.testing.expect(nh >= 5);

    const expected_vals = [_][]const u8{
        "VAL_FENCE_101",
        "VAL_UNCLOSED_202",
        "VAL_CUDA_303",
        "VAL_LATEX_404",
        "VAL_JSON_505",
    };
    for (expected_vals) |val| {
        var found = false;
        for (hits[0..nh]) |h| {
            const rec = idx.getRecord(h.record_id).?;
            const txt = idx.text_arena.getRamSlice(rec.text_offset, rec.text_len) orelse "";
            if (std.mem.indexOf(u8, txt, val) != null) {
                found = true;
                try std.testing.expect(rec.blk_hi - rec.blk_lo <= 2);
                break;
            }
        }
        try std.testing.expect(found);
    }
}

test "extractQueryEntities: 20+ snake_case keys + tail supersede key past word 96 & entity 16 all receive entity boost" {
    const alloc = std.testing.allocator;
    const keys = [_][]const u8{
        "qent_key_01", "qent_key_02", "qent_key_03", "qent_key_04", "qent_key_05",
        "qent_key_06", "qent_key_07", "qent_key_08", "qent_key_09", "qent_key_10",
        "qent_key_11", "qent_key_12", "qent_key_13", "qent_key_14", "qent_key_15",
        "qent_key_16", "qent_key_17", "qent_key_18", "qent_key_19", "qent_key_20",
    };

    var q = std.ArrayList(u8).init(alloc);
    defer q.deinit();
    try q.appendSlice("Return ONLY one valid JSON object with these exact snake_case keys:\n");
    for (keys) |k| {
        try q.writer().print("- \"{s}\": exact assigned value of {s}\n", .{ k, k });
    }
    try q.appendSlice("- \"tail_policy_token\": LATEST active value of tail_policy_token after override\n");
    try q.appendSlice("- \"incident_cause\": why did the facility switch to backup power?\n");
    try q.appendSlice("- \"site_lead\": contact for Project Starlight\n");

    // 1. Direct extractQueryEntities verification: all 20 keys + tail_policy_token + "project starlight" extracted!
    var q_ents: [MAX_QUERY_ENTITIES]u64 = undefined;
    const n_ents = extractQueryEntities(q.items, &q_ents);
    try std.testing.expect(n_ents > MAX_ENTITIES_PER_RECORD);
    const tail_h = hashBytesLower64("tail_policy_token");
    const key20_h = hashBytesLower64("qent_key_20");
    const starlight_h = hashBytesLower64("project starlight");
    var got_tail = false;
    var got_key20 = false;
    var got_starlight = false;
    for (q_ents[0..n_ents]) |eh| {
        if (eh == tail_h) got_tail = true;
        if (eh == key20_h) got_key20 = true;
        if (eh == starlight_h) got_starlight = true;
    }
    try std.testing.expect(got_tail);
    try std.testing.expect(got_key20);
    try std.testing.expect(got_starlight);

    // 2. End-to-end OrbitalIndex retrieval over prose distractors sharing "tail", "policy", "token":
    //    all 20 keys + superseded latest tail_policy_token + paraphrase incident are retrieved in top 32.
    var idx = try OrbitalIndex.init(alloc, .{});
    defer idx.deinit();

    var tok: u32 = 32;
    for (0..80) |d| {
        var b: [192]u8 = undefined;
        const distractor = try std.fmt.bufPrint(
            &b,
            "Historical report #{d}: the municipal policy board published a tail token release note with exact value records.",
            .{d},
        );
        _ = try idx.ingestStatement(.document, @intCast(d + 1), 1, distractor, tok, tok + 24, tokToL1Blk(tok), 0.0);
        tok += 32;
    }
    for (keys, 0..) |k, i| {
        var b: [96]u8 = undefined;
        const ln = try std.fmt.bufPrint(&b, "[CONFIG_AUDIT] {s}=QVAL_{d:0>4}", .{ k, 1000 + i });
        _ = try idx.ingestStatement(.user, @intCast(100 + i), 1, ln, tok, tok + 16, tokToL1Blk(tok), 0.0);
        tok += 64;
    }
    _ = try idx.ingestStatement(.user, 200, 1, "[POLICY_LOG] tail_policy_token=OLD_TOK_111 (initial)", tok, tok + 16, tokToL1Blk(tok), 0.0);
    tok += 64;
    _ = try idx.ingestStatement(.user, 201, 1, "[INCIDENT_NOTE] Backup generator kicked in after the main breaker tripped due to flooding in bay four.", tok, tok + 24, tokToL1Blk(tok), 0.0);
    tok += 64;
    _ = try idx.ingestStatement(.user, 202, 1, "[POLICY_LOG] tail_policy_token=NEW_TOK_999 (overrides OLD_TOK_111; retired)", tok, tok + 16, tokToL1Blk(tok), 0.0);

    var scratch = QueryScratch.init(alloc);
    defer scratch.deinit();
    var hits: [32]RetrievalHit = undefined;
    const nh = try idx.retrieveWithScratch(q.items, null, .{ .top_k = 32 }, &scratch, &hits);

    var keys_hit: usize = 0;
    var sup_new_rank: ?usize = null;
    var sup_old_rank: ?usize = null;
    var para_hit = false;
    for (hits[0..nh], 0..) |h, hi| {
        const rec = idx.getRecord(h.record_id).?;
        const txt = idx.text_arena.getRamSlice(rec.text_offset, rec.text_len) orelse "";
        if (std.mem.indexOf(u8, txt, "QVAL_") != null) keys_hit += 1;
        if (std.mem.indexOf(u8, txt, "NEW_TOK_999") != null) sup_new_rank = hi;
        if (std.mem.indexOf(u8, txt, "OLD_TOK_111") != null and std.mem.indexOf(u8, txt, "NEW_TOK_999") == null) sup_old_rank = hi;
        if (std.mem.indexOf(u8, txt, "flooding in bay four") != null) para_hit = true;
    }
    try std.testing.expectEqual(@as(usize, 20), keys_hit);
    try std.testing.expect(sup_new_rank != null);
    if (sup_old_rank) |old_r| {
        try std.testing.expect(sup_new_rank.? < old_r);
    }
    try std.testing.expect(para_hit);
}

test "glimmer_orbital_qsa: intrinsic band-pass salience admits French/German/SQL/prose and sheds 100% random base64/hex noise floods" {
    const alloc = std.testing.allocator;

    // 1. Regime 2: Multilingual & structured statements with ZERO English keywords, ZERO capitalization, ZERO snake_case!
    const regime2_samples = [_][]const u8{
        "le réacteur nord utilise un refroidissement par eau lourde depuis mardi soir.",
        "die neue sicherheitsrichtlinie verlangt eine doppelte prüfung aller überweisungen.",
        "select balance from treasury where region = 'eu' and frozen = true;",
        "backup generator started after the main breaker tripped due to flooding in bay four.",
        "東京データセンターの非常用電源は午前三時に自動で切り替わりました。",
    };
    for (regime2_samples) |sample| {
        const sal = computeIntrinsicSalienceBpb(sample);
        try std.testing.expectEqual(IntrinsicSalienceRegime.structured_salient, sal.regime);
        try std.testing.expect(sal.entropy_bpb >= 3.1 and sal.entropy_bpb <= 5.5);
        const empty_facts = ExtractedFacts{};
        const dec = evaluateWriteGate(.user, sample, 0.0, &empty_facts, .{});
        try std.testing.expect(dec.admit);
    }

    // 2. Regime 1: Low-entropy repetitive spam & conversational filler remain rejected
    const empty_facts = ExtractedFacts{};
    try std.testing.expect(!evaluateWriteGate(.user, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", 0.0, &empty_facts, .{}).admit);
    try std.testing.expect(!evaluateWriteGate(.user, "ha ha ha ha ha ha ha ha ha ha ha ha ha ha ha", 0.0, &empty_facts, .{}).admit);
    try std.testing.expect(!evaluateWriteGate(.user, "Okay, thanks!", 0.0, &empty_facts, .{}).admit);

    // 3. Explicit .tool structured needles with valid key=val (incl. 64-char SHA-256) remain SAFE
    const sha_needle = "[ARCHIVE_AUDIT] commit_sha256=862afbf3c45ebf5b1a6ab45e5c012a66904e3ba519178e26862afbf3c45ebf5b status=verified";
    const sha_facts = extractFacts(sha_needle);
    try std.testing.expect(evaluateWriteGate(.tool, sha_needle, 0.0, &sha_facts, .{}).admit);
    const json_needle = "{\"tool\":\"deploy_canary\",\"release_policy_token\":\"OPAL_9047\",\"retries\":3}";
    const json_facts = extractFacts(json_needle);
    try std.testing.expect(evaluateWriteGate(.tool, json_needle, 0.0, &json_facts, .{}).admit);

    // 4. Regime 3: 100% shedding of random base64 noise floods (64B, 128B, 256B, 1024B, wrapped PEM)
    //    AND random hex floods (256B, 1024B) — even on .tool or high surprisal_nll!
    var prng = std.Random.DefaultPrng.init(0x20261225_000371E2);
    const rng = prng.random();
    const b64_lens = [_]usize{ 48, 96, 192, 768 };
    for (b64_lens) |raw_len| {
        const raw = try alloc.alloc(u8, raw_len);
        defer alloc.free(raw);
        rng.bytes(raw);
        const enc_len = std.base64.standard.Encoder.calcSize(raw_len);
        const b64 = try alloc.alloc(u8, enc_len);
        defer alloc.free(b64);
        _ = std.base64.standard.Encoder.encode(b64, raw);

        const sal = computeIntrinsicSalienceBpb(b64);
        try std.testing.expectEqual(IntrinsicSalienceRegime.random_noise_flood, sal.regime);
        const bf = extractFacts(b64);
        try std.testing.expect(!evaluateWriteGate(.user, b64, 0.0, &bf, .{}).admit);
        try std.testing.expect(!evaluateWriteGate(.tool, b64, 8.0, &bf, .{}).admit);
    }

    // Random hex flood (256B & 1024B)
    for ([_]usize{ 128, 512 }) |raw_len| {
        const raw = try alloc.alloc(u8, raw_len);
        defer alloc.free(raw);
        rng.bytes(raw);
        const hex = try alloc.alloc(u8, raw_len * 2);
        defer alloc.free(hex);
        const hex_alpha = "0123456789abcdef";
        for (raw, 0..) |b, i| {
            hex[i * 2] = hex_alpha[b >> 4];
            hex[i * 2 + 1] = hex_alpha[b & 0xF];
        }
        const sal = computeIntrinsicSalienceBpb(hex);
        try std.testing.expectEqual(IntrinsicSalienceRegime.random_noise_flood, sal.regime);
        const hf = extractFacts(hex);
        try std.testing.expect(!evaluateWriteGate(.user, hex, 0.0, &hf, .{}).admit);
        try std.testing.expect(!evaluateWriteGate(.tool, hex, 5.0, &hf, .{}).admit);
    }

    // 5. End-to-end DoS immunity: 256 KiB continuous random base64 noise flood through OrbitalIndex.ingestTurn
    //    must admit 0 records (100% shed) while a planted French fact in the same index is retrieved!
    var idx = try OrbitalIndex.init(alloc, .{});
    defer idx.deinit();

    const flood_raw = try alloc.alloc(u8, 192 * 1024);
    defer alloc.free(flood_raw);
    rng.bytes(flood_raw);
    const flood_b64 = try alloc.alloc(u8, std.base64.standard.Encoder.calcSize(flood_raw.len));
    defer alloc.free(flood_b64);
    _ = std.base64.standard.Encoder.encode(flood_b64, flood_raw);

    const flood_admitted = try idx.ingestTurn(.user, 1, 1, flood_b64, 0, 65536, null, 0.0);
    try std.testing.expectEqual(@as(usize, 0), flood_admitted);
    try std.testing.expectEqual(@as(usize, 0), idx.recordCount());
    try std.testing.expect(idx.total_skipped_by_gate >= 60);

    // Wrapped 76-char PEM/base64 noise flood lines MUST also be 100% shed
    var wrapped = std.ArrayList(u8).init(alloc);
    defer wrapped.deinit();
    var woff: usize = 0;
    while (woff + 76 <= 760) : (woff += 76) {
        try wrapped.appendSlice(flood_b64[woff .. woff + 76]);
        try wrapped.append('\n');
    }
    const wrapped_admitted = try idx.ingestTurn(.user, 2, 1, wrapped.items, 65536, 65590, null, 0.0);
    try std.testing.expectEqual(@as(usize, 0), wrapped_admitted);
    try std.testing.expectEqual(@as(usize, 0), idx.recordCount());

    const fr_admitted = try idx.ingestTurn(
        .user,
        3,
        1,
        "le réacteur nord utilise un refroidissement par eau lourde depuis mardi soir.",
        65600,
        65620,
        null,
        0.0,
    );
    const de_admitted = try idx.ingestTurn(
        .user,
        4,
        1,
        "die neue sicherheitsrichtlinie verlangt eine doppelte prüfung aller überweisungen.",
        65640,
        65660,
        null,
        0.0,
    );
    const sql_admitted = try idx.ingestTurn(
        .user,
        5,
        1,
        "select balance from treasury where region = 'eu' and frozen = true;",
        65680,
        65700,
        null,
        0.0,
    );
    try std.testing.expectEqual(@as(usize, 1), fr_admitted);
    try std.testing.expectEqual(@as(usize, 1), de_admitted);
    try std.testing.expectEqual(@as(usize, 1), sql_admitted);
    var scratch = QueryScratch.init(alloc);
    defer scratch.deinit();
    var hits: [8]RetrievalHit = undefined;
    try std.testing.expect((try idx.retrieveWithScratch("refroidissement eau lourde", null, .{ .top_k = 4 }, &scratch, &hits)) >= 1);
    try std.testing.expect((try idx.retrieveWithScratch("sicherheitsrichtlinie überweisungen", null, .{ .top_k = 4 }, &scratch, &hits)) >= 1);
    try std.testing.expect((try idx.retrieveWithScratch("treasury frozen", null, .{ .top_k = 4 }, &scratch, &hits)) >= 1);
}

test "orbital_qsa: pre-ranking as_of filter and newest-update dominance in MMR" {
    const alloc = std.testing.allocator;
    const dim: usize = 16;

    var idx = try OrbitalIndex.init(alloc, .{
        .write_gate = .{ .bypass_gate = true },
        .max_tokens = MAX_100M_TOKENS,
    });
    defer idx.deinit();

    // Plant original fact at 10M, middle revision at 50M, latest revision at 85M (near-duplicate
    // embeddings where older v1 has slightly higher raw cosine to query than v3!).
    const r_v1 = (try idx.ingestStatement(
        .document,
        1,
        10,
        "In billing_retry.py the retry delay for payment gateway timeout is 250ms.",
        10_000_000,
        10_000_040,
        tokToL1Blk(10_000_000),
        8.0,
    )).?;
    const r_other = (try idx.ingestStatement(
        .document,
        2,
        20,
        "Unrelated cooling fan audit telemetry for rack nine.",
        30_000_000,
        30_000_040,
        tokToL1Blk(30_000_000),
        8.0,
    )).?;
    const r_v2 = (try idx.ingestStatement(
        .document,
        3,
        30,
        "Refactored billing_retry.py so retry delay for payment gateway timeout is 500ms.",
        50_000_000,
        50_000_040,
        tokToL1Blk(50_000_000),
        8.0,
    )).?;
    const r_v3 = (try idx.ingestStatement(
        .document,
        4,
        40,
        "Final patch in billing_retry.py sets retry delay for payment gateway timeout to 900ms.",
        85_000_000,
        85_000_040,
        tokToL1Blk(85_000_000),
        8.0,
    )).?;
    _ = r_other;

    var slab_data = [_]f32{0.0} ** (4 * dim);
    // Query vector points along dim 0
    var qvec = [_]f32{0.0} ** dim;
    qvec[0] = 1.0;
    // r_v1 (10M): cos = 0.99 to query
    slab_data[r_v1 * dim + 0] = 0.99;
    slab_data[r_v1 * dim + 1] = 0.14;
    l2Normalize(slab_data[r_v1 * dim .. (r_v1 + 1) * dim]);
    // r_other (30M): orthogonal along dim 8
    slab_data[1 * dim + 8] = 1.0;
    // r_v2 (50M): cos ~ 0.97 to query & ~ 0.99 to r_v1
    slab_data[r_v2 * dim + 0] = 0.97;
    slab_data[r_v2 * dim + 1] = 0.24;
    l2Normalize(slab_data[r_v2 * dim .. (r_v2 + 1) * dim]);
    // r_v3 (85M): cos ~ 0.95 to query & ~ 0.98 to r_v1 (slightly lower raw score than r_v1!)
    slab_data[r_v3 * dim + 0] = 0.95;
    slab_data[r_v3 * dim + 1] = 0.31;
    l2Normalize(slab_data[r_v3 * dim .. (r_v3 + 1) * dim]);

    const slab = DenseSlab.initView(&slab_data, dim, null);
    try idx.attachDenseSlab(slab);

    var scratch = QueryScratch.init(alloc);
    defer scratch.deinit();
    var hits: [8]RetrievalHit = undefined;

    // 1. Current mode (as_of=null) with tight top_k=1 AND MMR=true: newest r_v3 (85M) MUST dominate stale r_v1 (10M)!
    const n1 = try idx.retrieveWithScratch(
        "billing_retry.py payment gateway timeout retry delay",
        &qvec,
        .{ .top_k = 1, .enable_mmr = true, .recall_mmr_min_gain = 0.10 },
        &scratch,
        &hits,
    );
    try std.testing.expectEqual(@as(usize, 1), n1);
    try std.testing.expectEqual(r_v3, hits[0].record_id);

    // 2. Current mode with top_k=4 & strict MMR: r_v3 (85M) MUST be present (never dropped in favor of r_v1)!
    const n4 = try idx.retrieveWithScratch(
        "billing_retry.py payment gateway timeout retry delay",
        &qvec,
        .{ .top_k = 4, .enable_mmr = true, .recall_mmr_min_gain = 0.10 },
        &scratch,
        &hits,
    );
    try std.testing.expect(n4 >= 1);
    var saw_v3 = false;
    for (hits[0..n4]) |h| {
        if (h.record_id == r_v3) saw_v3 = true;
    }
    try std.testing.expect(saw_v3);

    // 3. Pre-ranking as_of=60M: r_v3 (85M) MUST be invisible to BOTH BM25 and DenseSlab; r_v2 (50M) wins!
    const n_asof = try idx.retrieveWithScratch(
        "billing_retry.py payment gateway timeout retry delay",
        &qvec,
        .{ .top_k = 1, .enable_mmr = true, .as_of_tokens = 60_000_000 },
        &scratch,
        &hits,
    );
    try std.testing.expectEqual(@as(usize, 1), n_asof);
    try std.testing.expectEqual(r_v2, hits[0].record_id);

    // 4. Pre-ranking as_of=20M: both r_v2 and r_v3 excluded; r_v1 (10M) wins!
    const n_asof_early = try idx.retrieveWithScratch(
        "billing_retry.py payment gateway timeout retry delay",
        &qvec,
        .{ .top_k = 4, .enable_mmr = true, .as_of_tokens = 20_000_000 },
        &scratch,
        &hits,
    );
    try std.testing.expectEqual(@as(usize, 1), n_asof_early);
    try std.testing.expectEqual(r_v1, hits[0].record_id);
}

test "orbital_qsa: 3-version and 5-version varied-phrasing updates + GDPR forget + explicit supersede" {
    const alloc = std.testing.allocator;
    var idx = try OrbitalIndex.init(alloc, .{
        .write_gate = .{ .bypass_gate = true },
        .max_tokens = MAX_100M_TOKENS,
    });
    defer idx.deinit();

    // 5-version natural-language update chain with completely varied phrasings (no KEY=VAL!)
    const v1 = (try idx.ingestStatement(.user, 1, 1, "Project Orion lead engineer is Maria Chen.", 100_000, 100_020, tokToL1Blk(100_000), 5.0)).?;
    const v2 = (try idx.ingestStatement(.user, 2, 2, "Revised staffing: David Park replaced Maria Chen on Project Orion.", 250_000, 250_020, tokToL1Blk(250_000), 5.0)).?;
    const v3 = (try idx.ingestStatement(.user, 3, 3, "Correction: Priya Nair is now leading Project Orion engineering.", 450_000, 450_020, tokToL1Blk(450_000), 5.0)).?;
    const v4 = (try idx.ingestStatement(.user, 4, 4, "Update: Kenji Sato switched to own Project Orion architecture.", 650_000, 650_020, tokToL1Blk(650_000), 5.0)).?;
    const v5 = (try idx.ingestStatement(.user, 5, 5, "Effective Q4: Elena Rossi now leads Project Orion.", 850_000, 850_020, tokToL1Blk(850_000), 5.0)).?;
    _ = v2;
    _ = v4;

    var scratch = QueryScratch.init(alloc);
    defer scratch.deinit();
    var hits: [8]RetrievalHit = undefined;

    // 1. Current latest-value recall with top_k=1 MUST pick v5 (Elena Rossi), never stale v1 (Maria Chen)!
    const n_latest = try idx.retrieveWithScratch("Who is the Project Orion lead engineer?", null, .{ .top_k = 1 }, &scratch, &hits);
    try std.testing.expectEqual(@as(usize, 1), n_latest);
    try std.testing.expectEqual(v5, hits[0].record_id);

    // 2. Historical as_of = 500_000 MUST pick v3 (Priya Nair) with 0 leaks of v4/v5!
    const n_mid = try idx.retrieveWithScratch("Who is the Project Orion lead engineer?", null, .{ .top_k = 1, .as_of_tokens = 500_000 }, &scratch, &hits);
    try std.testing.expectEqual(@as(usize, 1), n_mid);
    try std.testing.expectEqual(v3, hits[0].record_id);

    // 3. Explicit pin + GDPR forget hard-redacts RAM text & removes record from ALL queries!
    const sec_id = (try idx.ingestStatement(.user, 6, 6, "Private credential SSN-999-00-4321 for vault access.", 900_000, 900_020, tokToL1Blk(900_000), 8.0)).?;
    try idx.pinRecord(sec_id, true, true);
    try std.testing.expect(idx.isPinned(sec_id));
    try std.testing.expect(idx.isOwnerVerified(sec_id));
    try std.testing.expect(idx.forgetRecord(sec_id));
    try std.testing.expect(idx.isTombstoned(sec_id));
    try std.testing.expect(!idx.isPinned(sec_id));
    var allocated = false;
    try std.testing.expect((try idx.readRecordText(sec_id, alloc, &allocated)) == null);
    const n_sec = try idx.retrieveWithScratch("SSN-999-00-4321 vault access", null, .{ .top_k = 8 }, &scratch, &hits);
    for (hits[0..n_sec]) |h| try std.testing.expect(h.record_id != sec_id);

    // 4. Explicit supersedeRecord links v1 -> v5 cleanly
    try idx.supersedeRecord(v1, v5);
    try std.testing.expectEqual(v5, idx.followSupersedeToLatest(v1));
    try std.testing.expectEqual(v1, idx.followSupersedeUpTo(v1, 200_000));
}

test "orbital_qsa: 64-bit record_abs_end_tok recency boost and near-duplicate upgrade across 100M wrap seam" {
    const alloc = std.testing.allocator;
    var idx = try OrbitalIndex.init(alloc, .{
        .write_gate = .{ .bypass_gate = true },
        .max_tokens = MAX_100M_TOKENS,
    });
    defer idx.deinit();

    // Older record sits at 99_900_000 (high u32 start_tok); newer update wraps around 100M to
    // u32 start_tok = 200 while its true monotonic 64-bit abs_end_tok is 5_000_000_220 (> 5B).
    const r_old = (try idx.ingestStatement(
        .user,
        1,
        1,
        "Project Helios lead architect is Alice Vance.",
        99_900_000,
        99_900_020,
        tokToL1Blk(99_900_000),
        5.0,
    )).?;
    const r_new = (try idx.ingestStatement(
        .user,
        2,
        2,
        "Update: Marcus Reid now leads Project Helios architecture.",
        200,
        220,
        tokToL1Blk(200),
        5.0,
    )).?;

    const abs_ends = [_]u64{ 99_900_020, 5_000_000_220 };
    var scratch = QueryScratch.init(alloc);
    defer scratch.deinit();
    var hits: [4]RetrievalHit = undefined;

    // With record_abs_end_tok supplied, top_k=1 MUST rank the wrapped 5B update (r_new) above r_old!
    const n_latest = try idx.retrieveWithScratch(
        "Who is the Project Helios lead architect?",
        null,
        .{ .top_k = 1, .record_abs_end_tok = &abs_ends },
        &scratch,
        &hits,
    );
    try std.testing.expectEqual(@as(usize, 1), n_latest);
    try std.testing.expectEqual(r_new, hits[0].record_id);

    // And historical as_of_tokens = 100_000_000 MUST return r_old and never leak r_new!
    const n_hist = try idx.retrieveWithScratch(
        "Who is the Project Helios lead architect?",
        null,
        .{ .top_k = 4, .as_of_tokens = 100_000_000, .record_abs_end_tok = &abs_ends },
        &scratch,
        &hits,
    );
    try std.testing.expectEqual(@as(usize, 1), n_hist);
    try std.testing.expectEqual(r_old, hits[0].record_id);
}
