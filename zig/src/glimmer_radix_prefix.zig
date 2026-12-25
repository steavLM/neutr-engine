// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_radix_prefix.zig — Wave 5-RadixCoW: Block-Granular Radix Prefix Tree
// + Copy-on-Write VMM Page Refcounter + Tier-Isolated NVMe Cache Coordinator
// for Muse Glimmer 1.5 (DGX Spark GB10 / Grace ARM64)
// =============================================================================
// Accelerates BOTH :8085 (strict 0.000000 KL Lossless) and :8086 (2M-4M
// Superluminal / Orbital-QSA) with strict mathematical tier isolation:
//
//   1. Strict Tier-Scoped Namespace (`TierNamespace`):
//      Binds (tier_commit_sha256, kv_dtype, swa_window, is_lossless,
//      overlay_gen, has_dflash2) via Blake3 into (H_0, K_tier) and chains
//      every 32-token block via 128-bit SipHash-2-4:
//          H_i = SipHash128_2_4(K_tier, H_{i-1} || block_tokens_le[32])
//      Double defense-in-depth: separate per-tier radix root subtrees AND
//      cryptographically domain-separated block hashes + GLMRKV01 NVMe headers
//      + collision-free physical block tier ownership checks.
//
//   2. 32-Token Block-Aligned Compressed Radix Tree (`BLK_TOKENS = 32`):
//      Matches Glimmer 1.5 QSA_BLK_SIZE = 32 and NVFP4 KV block geometry,
//      supporting up to 4,194,304 tokens (131,072 blocks/sequence).
//      Path-compressed radix edges collapse linear N-block runs into a single
//      RadixNode (O(branching) nodes even for 4M-token sequences) while storing
//      per-block 128-bit rolling chain hashes for exact mid-edge splitting
//      without retaining raw token buffers.
//
//   3. Glimmer 1.5 SWA-2048 Exact Parity Invariant:
//      Glimmer 1.5 combines 39 SWA-2048 layers + 13 Global NoPE layers
//      (119,808 B/block NVFP4) + optional DFlash-2 speculative draft state.
//      Every prefix match reports:
//        - `matched_tokens`: exact longest Global KV prefix (32-tok aligned)
//        - `checkpoint_tokens`: nearest saved SWA-2048 checkpoint <= matched
//          (prompt-end or periodic stride, e.g. every 1024 tokens)
//        - `recompute_swa_tail_tokens`: 0 on exact SWA checkpoint hit, else
//          min(matched_tokens, swa_window)
//      Guarantees bit-identical 0.000000 KL SWA+Global+DFlash-2 restoration.
//
//   4. Copy-on-Write VMM Page Refcounter & O(depth) Multi-Agent Forking:
//      Path-cumulative atomic pin refcounts (`ref_count`, `direct_pins`) with
//      RwLock reader concurrency allow O(depth) pinning, releasing, and O(1)
//      multi-agent `forkBranch` (inheriting Global KV blocks and non-lossless
//      `orbital_snapshot_id`), plus `isPhysBlockShared` / `cowCloneBlock`.
//
//   5. Pinned-Safe Bottom-Up LRU Eviction & Tier-Isolated `GLMRKV01` NVMe:
//      Min-heap bottom-up leaf eviction NEVER evicts pinned (`ref_count > 0`)
//      branches, supports pure VMM free OR 4096B O_DIRECT-aligned tier-isolated
//      `GLMRKV01` NVMe demotion with verified cross-tier promotion guards.
// =============================================================================

const std = @import("std");
const builtin = @import("builtin");

// =============================================================================
// 1. Constants, Core Types, & Error Set
// =============================================================================

pub const BLK_TOKENS: u32 = 32;
pub const MAX_SEQ_TOKENS: u32 = 4_194_304;
pub const MAX_SEQ_BLOCKS: u32 = MAX_SEQ_TOKENS / BLK_TOKENS; // 131,072
pub const DEFAULT_SWA_WINDOW: u32 = 2048;
pub const DEFAULT_SWA_CKPT_STRIDE_BLOCKS: u32 = 32; // 1024 tokens
/// Muse Glimmer 1.5 Global NoPE NVFP4 KV block size:
/// 13 Global NoPE layers x 32 tokens x 2 (K,V) x 2 KV heads x 128 dim x 0.5625 B = 119,808 bytes.
pub const DEFAULT_NVME_BYTES_PER_BLOCK: u64 = 119_808;

pub const GLMRKV01_MAGIC: [8]u8 = .{ 'G', 'L', 'M', 'R', 'K', 'V', '0', '1' };
pub const GLMRKV01_VERSION: u32 = 1;
pub const GLMRKV01_HEADER_SIZE: usize = 144;
pub const NVME_ALIGN_BYTES: u64 = 4096;

pub const NodeId = u32;
pub const INVALID_NODE: NodeId = std.math.maxInt(u32);
pub const INVALID_PHYS_BLOCK: u32 = std.math.maxInt(u32);
pub const MAX_REGISTERED_TIERS: usize = 4096;

pub const KvDtype = enum(u8) {
    fp16 = 0,
    bf16 = 1,
    fp8 = 2,
    nvfp4 = 3,
};

pub const NodeResidency = enum(u8) {
    vmm_resident = 0,
    nvme_spilled = 1,
};

pub const BlockResidency = enum(u8) {
    freed = 0,
    vmm_resident = 1,
    nvme_spilled = 2,
};

pub const EvictionPolicy = enum(u8) {
    /// Permanently drop coldest unpinned leaves from the radix tree and free VMM blocks.
    free_only = 0,
    /// Demote eligible cold leaves (depth >= nvme_min_prefix_tokens, slab capacity available)
    /// to tier-isolated GLMRKV01 NVMe slabs; permanently free ineligible cold leaves.
    demote_to_nvme_if_eligible = 1,
    /// Demote all cold unpinned VMM leaves to NVMe while slab capacity remains; fall back to free.
    demote_all_cold = 2,
};

/// VMM/NVMe prefix residency policy (strictly alpha = 0, zero age multiplier).
/// Default `.freq_value_sink` protects frequently reused high-value shared prefixes
/// (`hit_count * log2(1 + n_tokens)`) over one-shot cold leaves; opt out via
/// `NEUTR_VMM_RESIDENCY_POLICY=lru` or `CoordinatorConfig.residency_policy = .pure_lru`.
pub const ResidencyPolicy = enum(u8) {
    pure_lru = 0,
    freq_value_sink = 1,
};

pub fn resolveResidencyPolicy(explicit: ?ResidencyPolicy) ResidencyPolicy {
    if (explicit) |p| return p;
    if (std.posix.getenv("NEUTR_VMM_RESIDENCY_POLICY")) |v| {
        if (std.ascii.eqlIgnoreCase(v, "lru") or
            std.ascii.eqlIgnoreCase(v, "pure_lru") or
            std.mem.eql(u8, v, "0"))
        {
            return .pure_lru;
        }
    }
    return .freq_value_sink;
}

pub const RadixError = error{
    TierNotRegistered,
    TierLimitExceeded,
    PrefixShorterThanBlock,
    SequenceExceedsMaxTokens,
    BlockCountMismatch,
    InvalidNodeId,
    StaleNodeId,
    NotPinned,
    CrossTierPhysicalBlockAlias,
    TierNamespaceMismatch,
    CorruptNvmeHeader,
    PayloadDigestMismatch,
    ChainHashMismatch,
    NodeNotNvmeSpilled,
    NodeStillPinned,
    BlockOffsetOutOfRange,
    OutputBufferTooSmall,
    NvmeSlabFull,
    IntegerOverflow,
    OutOfMemory,
};

// =============================================================================
// 2. Strict Tier-Scoped Namespace & Rolling 128-bit Block Chain Hash
// =============================================================================

pub const SipHash128_2_4 = std.crypto.auth.siphash.SipHash128(2, 4);

pub inline fn eqlHash16(a: [16]u8, b: [16]u8) bool {
    return @as(u128, @bitCast(a)) == @as(u128, @bitCast(b));
}

pub inline fn eqlHash32(a: [32]u8, b: [32]u8) bool {
    const a_lo: u128 = @bitCast(a[0..16].*);
    const b_lo: u128 = @bitCast(b[0..16].*);
    const a_hi: u128 = @bitCast(a[16..32].*);
    const b_hi: u128 = @bitCast(b[16..32].*);
    return a_lo == b_lo and a_hi == b_hi;
}

/// Cryptographic tier namespace binding model commitment, KV precision, SWA
/// window, lossless flag, overlay generation, and DFlash-2 state.
/// Any difference in any field produces an independent 256-bit `tierHash`,
/// independent root chain hash `H_0`, and independent SipHash-2-4 key `K_tier`.
pub const TierNamespace = struct {
    tier_commit_sha256: [32]u8,
    kv_dtype: u8,
    swa_window: u32 = DEFAULT_SWA_WINDOW,
    is_lossless: bool = true,
    overlay_gen: u64 = 0,
    has_dflash2: bool = true,

    pub fn tierHash(self: TierNamespace) [32]u8 {
        var h = std.crypto.hash.Blake3.init(.{});
        h.update("GLIMMER-RADIX-PREFIX-TIER-V1\x00");
        h.update(&self.tier_commit_sha256);

        var meta: [15]u8 = undefined;
        meta[0] = self.kv_dtype;
        std.mem.writeInt(u32, meta[1..5], self.swa_window, .little);
        meta[5] = if (self.is_lossless) 0x01 else 0x00;
        std.mem.writeInt(u64, meta[6..14], self.overlay_gen, .little);
        meta[14] = if (self.has_dflash2) 0x01 else 0x00;
        h.update(&meta);

        var out: [32]u8 = undefined;
        h.final(&out);
        return out;
    }

    /// Root 128-bit chain hash `H_0` derived from the tier namespace.
    pub fn rootChainHash(self: TierNamespace) [16]u8 {
        const th = self.tierHash();
        return th[0..16].*;
    }

    /// Tier-scoped 128-bit SipHash-2-4 key `K_tier` derived from the tier namespace.
    pub fn sipKey(self: TierNamespace) [16]u8 {
        const th = self.tierHash();
        return th[16..32].*;
    }

    pub fn eql(a: TierNamespace, b: TierNamespace) bool {
        return eqlHash32(a.tier_commit_sha256, b.tier_commit_sha256) and
            a.kv_dtype == b.kv_dtype and
            a.swa_window == b.swa_window and
            a.is_lossless == b.is_lossless and
            a.overlay_gen == b.overlay_gen and
            a.has_dflash2 == b.has_dflash2;
    }

    /// Computes rolling 128-bit block chain hash:
    ///   H_i = SipHash128_2_4(K_tier, H_{i-1} || block_tokens_le[32])
    pub inline fn hashBlockChain(
        self: TierNamespace,
        prev_hash: [16]u8,
        block_tokens: *const [BLK_TOKENS]i32,
    ) [16]u8 {
        return hashBlockChainKeyed(self.sipKey(), prev_hash, block_tokens);
    }
};

/// Fast keyed rolling 128-bit block chain hash:
///   H_i = SipHash128_2_4(sip_key, prev_hash || block_tokens_le[32])
pub inline fn hashBlockChainKeyed(
    sip_key: [16]u8,
    prev_hash: [16]u8,
    block_tokens: *const [BLK_TOKENS]i32,
) [16]u8 {
    var st = SipHash128_2_4.init(&sip_key);
    st.update(&prev_hash);
    if (comptime builtin.cpu.arch.endian() == .little) {
        st.update(std.mem.sliceAsBytes(block_tokens));
    } else {
        var le_buf: [BLK_TOKENS * 4]u8 = undefined;
        for (block_tokens, 0..) |tok, i| {
            std.mem.writeInt(i32, le_buf[i * 4 ..][0..4], tok, .little);
        }
        st.update(&le_buf);
    }
    var out: [16]u8 = undefined;
    st.final(&out);
    return out;
}

// =============================================================================
// 3. Tier-Isolated GLMRKV01 NVMe Cache Coordinator
// =============================================================================

pub const GlmrKv01Flags = struct {
    pub const IS_LOSSLESS: u32 = 1 << 0;
    pub const HAS_SWA_CKPT: u32 = 1 << 1;
    pub const HAS_DFLASH2_CKPT: u32 = 1 << 2;
    pub const HAS_PAYLOAD_DIGEST: u32 = 1 << 3;
    pub const ALL_VALID: u32 = IS_LOSSLESS | HAS_SWA_CKPT | HAS_DFLASH2_CKPT | HAS_PAYLOAD_DIGEST;
};

/// Derives a per-tier 32-byte Blake3 MAC key from a runtime/process secret key and `tier_hash`.
pub fn deriveTierMacKey(root_mac_key: [32]u8, tier_hash: [32]u8) [32]u8 {
    var h = std.crypto.hash.Blake3.init(.{ .key = root_mac_key });
    h.update("GLMRKV01-TIER-MAC-KEY-V1\x00");
    h.update(&tier_hash);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

/// Computes a domain-separated 128-bit Blake3 integrity digest over an NVMe KV tensor payload.
pub fn computeNvmePayloadDigest(payload: []const u8) [16]u8 {
    var h = std.crypto.hash.Blake3.init(.{});
    h.update("GLMRKV01-PAYLOAD-DIGEST-V1\x00");
    h.update(payload);
    var digest: [16]u8 = undefined;
    h.final(&digest);
    return digest;
}

/// Exact 144-byte wire header for tier-isolated NVMe KV prefix slabs (`GLMRKV01`).
/// Binds full `tier_hash`, `chain_hash`, KV geometry, optional 128-bit Blake3 payload
/// digest, and a keyed Blake3 MAC (`header_mac`) so neither forged NVMe writes nor
/// :8086 Superluminal NVMe records can ever be loaded into :8085 Lossless.
pub const GlmrKv01RecordHeader = struct {
    magic: [8]u8 = GLMRKV01_MAGIC,
    version: u32 = GLMRKV01_VERSION,
    flags: u32 = 0,
    tier_hash: [32]u8 = .{0} ** 32,
    chain_hash: [16]u8 = .{0} ** 16,
    kv_dtype: u8 = 0,
    reserved: [3]u8 = .{ 0, 0, 0 },
    swa_window: u32 = DEFAULT_SWA_WINDOW,
    block_count: u32 = 0,
    depth_blocks: u32 = 0,
    slab_offset: u64 = 0,
    payload_bytes: u64 = 0,
    orbital_snapshot_id: u64 = 0,
    payload_blake3_128: [16]u8 = .{0} ** 16,
    reserved2: [8]u8 = .{0} ** 8,
    header_mac: [16]u8 = .{0} ** 16,

    pub fn build(
        ns: TierNamespace,
        tier_hash: [32]u8,
        chain_hash: [16]u8,
        block_count: u32,
        depth_blocks: u32,
        slab_offset: u64,
        payload_bytes: u64,
        has_swa_ckpt: bool,
        has_dflash2_ckpt: bool,
        orbital_snapshot_id: u64,
        payload_digest_opt: ?[16]u8,
        mac_key: [32]u8,
    ) GlmrKv01RecordHeader {
        var flags: u32 = 0;
        if (ns.is_lossless) flags |= GlmrKv01Flags.IS_LOSSLESS;
        if (has_swa_ckpt) flags |= GlmrKv01Flags.HAS_SWA_CKPT;
        if (has_dflash2_ckpt) flags |= GlmrKv01Flags.HAS_DFLASH2_CKPT;
        if (payload_digest_opt != null) flags |= GlmrKv01Flags.HAS_PAYLOAD_DIGEST;

        var hdr = GlmrKv01RecordHeader{
            .magic = GLMRKV01_MAGIC,
            .version = GLMRKV01_VERSION,
            .flags = flags,
            .tier_hash = tier_hash,
            .chain_hash = chain_hash,
            .kv_dtype = ns.kv_dtype,
            .reserved = .{ 0, 0, 0 },
            .swa_window = ns.swa_window,
            .block_count = block_count,
            .depth_blocks = depth_blocks,
            .slab_offset = slab_offset,
            .payload_bytes = payload_bytes,
            .orbital_snapshot_id = if (ns.is_lossless) 0 else orbital_snapshot_id,
            .payload_blake3_128 = payload_digest_opt orelse .{0} ** 16,
            .reserved2 = .{0} ** 8,
            .header_mac = .{0} ** 16,
        };
        const raw = hdr.encodeUnauthenticated();
        hdr.header_mac = computeKeyedMac(&raw, mac_key);
        return hdr;
    }

    /// Binds a concrete KV tensor payload digest into this header and re-authenticates
    /// `header_mac` under `mac_key` before persisting to NVMe.
    pub fn sealWithPayload(self: *GlmrKv01RecordHeader, payload: []const u8, mac_key: [32]u8) RadixError!void {
        if (@as(u64, payload.len) != self.payload_bytes) return error.PayloadDigestMismatch;
        self.payload_blake3_128 = computeNvmePayloadDigest(payload);
        self.flags |= GlmrKv01Flags.HAS_PAYLOAD_DIGEST;
        const raw = self.encodeUnauthenticated();
        self.header_mac = computeKeyedMac(&raw, mac_key);
    }

    fn computeKeyedMac(body128: *const [128]u8, mac_key: [32]u8) [16]u8 {
        var h = std.crypto.hash.Blake3.init(.{ .key = mac_key });
        h.update("GLMRKV01-HDR-MAC-V2\x00");
        h.update(body128);
        var digest: [16]u8 = undefined;
        h.final(&digest);
        return digest;
    }

    fn encodeUnauthenticated(self: GlmrKv01RecordHeader) [128]u8 {
        var buf: [128]u8 = undefined;
        @memcpy(buf[0..8], &self.magic);
        std.mem.writeInt(u32, buf[8..12], self.version, .little);
        std.mem.writeInt(u32, buf[12..16], self.flags, .little);
        @memcpy(buf[16..48], &self.tier_hash);
        @memcpy(buf[48..64], &self.chain_hash);
        buf[64] = self.kv_dtype;
        @memcpy(buf[65..68], &self.reserved);
        std.mem.writeInt(u32, buf[68..72], self.swa_window, .little);
        std.mem.writeInt(u32, buf[72..76], self.block_count, .little);
        std.mem.writeInt(u32, buf[76..80], self.depth_blocks, .little);
        std.mem.writeInt(u64, buf[80..88], self.slab_offset, .little);
        std.mem.writeInt(u64, buf[88..96], self.payload_bytes, .little);
        std.mem.writeInt(u64, buf[96..104], self.orbital_snapshot_id, .little);
        @memcpy(buf[104..120], &self.payload_blake3_128);
        @memcpy(buf[120..128], &self.reserved2);
        return buf;
    }

    pub fn encode(self: GlmrKv01RecordHeader) [GLMRKV01_HEADER_SIZE]u8 {
        var out: [GLMRKV01_HEADER_SIZE]u8 = undefined;
        const body = self.encodeUnauthenticated();
        @memcpy(out[0..128], &body);
        @memcpy(out[128..144], &self.header_mac);
        return out;
    }

    pub fn validateFields(self: GlmrKv01RecordHeader) RadixError!void {
        if (!std.mem.eql(u8, &self.magic, &GLMRKV01_MAGIC)) return error.CorruptNvmeHeader;
        if (self.version != GLMRKV01_VERSION) return error.CorruptNvmeHeader;
        if ((self.flags & ~GlmrKv01Flags.ALL_VALID) != 0) return error.CorruptNvmeHeader;
        if (self.kv_dtype > @intFromEnum(KvDtype.nvfp4)) return error.CorruptNvmeHeader;
        for (self.reserved) |b| {
            if (b != 0) return error.CorruptNvmeHeader;
        }
        for (self.reserved2) |b| {
            if (b != 0) return error.CorruptNvmeHeader;
        }
        if (self.block_count == 0 or self.block_count > MAX_SEQ_BLOCKS) return error.CorruptNvmeHeader;
        if (self.depth_blocks < self.block_count or self.depth_blocks > MAX_SEQ_BLOCKS) return error.CorruptNvmeHeader;
        if ((self.slab_offset % NVME_ALIGN_BYTES) != 0) return error.CorruptNvmeHeader;
        if (self.payload_bytes == 0) return error.CorruptNvmeHeader;
        if ((self.flags & GlmrKv01Flags.IS_LOSSLESS) != 0 and self.orbital_snapshot_id != 0) {
            return error.CorruptNvmeHeader;
        }
        if ((self.flags & GlmrKv01Flags.HAS_PAYLOAD_DIGEST) == 0) {
            for (self.payload_blake3_128) |b| {
                if (b != 0) return error.CorruptNvmeHeader;
            }
        }
    }

    pub fn decode(raw: *const [GLMRKV01_HEADER_SIZE]u8, mac_key: [32]u8) RadixError!GlmrKv01RecordHeader {
        if (!std.mem.eql(u8, raw[0..8], &GLMRKV01_MAGIC)) return error.CorruptNvmeHeader;
        const ver = std.mem.readInt(u32, raw[8..12], .little);
        if (ver != GLMRKV01_VERSION) return error.CorruptNvmeHeader;

        const expected_mac = computeKeyedMac(raw[0..128], mac_key);
        if (!eqlHash16(expected_mac, raw[128..144].*)) return error.CorruptNvmeHeader;

        const hdr = GlmrKv01RecordHeader{
            .magic = raw[0..8].*,
            .version = ver,
            .flags = std.mem.readInt(u32, raw[12..16], .little),
            .tier_hash = raw[16..48].*,
            .chain_hash = raw[48..64].*,
            .kv_dtype = raw[64],
            .reserved = raw[65..68].*,
            .swa_window = std.mem.readInt(u32, raw[68..72], .little),
            .block_count = std.mem.readInt(u32, raw[72..76], .little),
            .depth_blocks = std.mem.readInt(u32, raw[76..80], .little),
            .slab_offset = std.mem.readInt(u64, raw[80..88], .little),
            .payload_bytes = std.mem.readInt(u64, raw[88..96], .little),
            .orbital_snapshot_id = std.mem.readInt(u64, raw[96..104], .little),
            .payload_blake3_128 = raw[104..120].*,
            .reserved2 = raw[120..128].*,
            .header_mac = raw[128..144].*,
        };
        try hdr.validateFields();
        return hdr;
    }

    pub fn verifyForTier(
        self: GlmrKv01RecordHeader,
        expected_ns: TierNamespace,
        expected_tier_hash: [32]u8,
        expected_chain_hash: ?[16]u8,
        mac_key: [32]u8,
    ) RadixError!void {
        try self.validateFields();

        const body = self.encodeUnauthenticated();
        if (!eqlHash16(computeKeyedMac(&body, mac_key), self.header_mac)) return error.CorruptNvmeHeader;

        if (!eqlHash32(self.tier_hash, expected_tier_hash)) return error.TierNamespaceMismatch;
        if (self.kv_dtype != expected_ns.kv_dtype) return error.TierNamespaceMismatch;
        if (self.swa_window != expected_ns.swa_window) return error.TierNamespaceMismatch;

        const hdr_lossless = (self.flags & GlmrKv01Flags.IS_LOSSLESS) != 0;
        if (hdr_lossless != expected_ns.is_lossless) return error.TierNamespaceMismatch;
        if (expected_ns.is_lossless and self.orbital_snapshot_id != 0) return error.TierNamespaceMismatch;

        if (expected_chain_hash) |ch| {
            if (!eqlHash16(self.chain_hash, ch)) return error.ChainHashMismatch;
        }
    }

    pub fn verifyPayload(self: GlmrKv01RecordHeader, payload: []const u8) RadixError!void {
        if (@as(u64, payload.len) != self.payload_bytes) return error.PayloadDigestMismatch;
        if ((self.flags & GlmrKv01Flags.HAS_PAYLOAD_DIGEST) != 0) {
            const actual = computeNvmePayloadDigest(payload);
            if (!eqlHash16(actual, self.payload_blake3_128)) return error.PayloadDigestMismatch;
        }
    }

    pub fn decodeAndVerify(
        raw: *const [GLMRKV01_HEADER_SIZE]u8,
        expected_ns: TierNamespace,
        expected_chain_hash: [16]u8,
        mac_key: [32]u8,
    ) RadixError!GlmrKv01RecordHeader {
        const hdr = try decode(raw, mac_key);
        try hdr.verifyForTier(expected_ns, expected_ns.tierHash(), expected_chain_hash, mac_key);
        return hdr;
    }
};

inline fn alignUp4096Checked(n: u64) RadixError!u64 {
    const added = std.math.add(u64, n, NVME_ALIGN_BYTES - 1) catch return error.IntegerOverflow;
    return added & ~(NVME_ALIGN_BYTES - 1);
}

/// Per-tier isolated NVMe O_DIRECT slab offset allocator with coalescing extent
/// reuse and reference counting (handles edges split while spilled to NVMe).
pub const TierNvmeSlab = struct {
    const FreeExtent = struct {
        offset: u64,
        bytes: u64,
    };
    const LiveExtent = struct {
        bytes: u64,
        refs: u32,
    };
    pub const AllocResult = struct {
        offset: u64,
        bytes: u64,
        payload_bytes: u64,
    };

    tier_slab_id: u64,
    max_bytes: u64,
    /// Exact payload byte size per 32-token KV block (e.g. 119,808 B for Glimmer 1.5 NVFP4).
    bytes_per_block: u64,
    next_offset: u64 = 0,
    used_bytes: u64 = 0,
    live_extents: std.AutoHashMapUnmanaged(u64, LiveExtent) = .{},
    free_extents: std.ArrayListUnmanaged(FreeExtent) = .{},

    pub fn init(tier_hash: [32]u8, max_bytes: u64, bytes_per_block: u64) TierNvmeSlab {
        const slab_id = std.mem.readInt(u64, tier_hash[0..8], .little);
        return .{
            .tier_slab_id = slab_id,
            .max_bytes = max_bytes & ~(NVME_ALIGN_BYTES - 1),
            .bytes_per_block = @max(@as(u64, 1), bytes_per_block),
        };
    }

    pub fn deinit(self: *TierNvmeSlab, allocator: std.mem.Allocator) void {
        self.live_extents.deinit(allocator);
        self.free_extents.deinit(allocator);
    }

    pub fn payloadBytesChecked(self: TierNvmeSlab, block_count: u32) RadixError!u64 {
        return std.math.mul(u64, @as(u64, block_count), self.bytes_per_block) catch error.IntegerOverflow;
    }

    pub fn recordBytesChecked(self: TierNvmeSlab, block_count: u32) RadixError!u64 {
        const payload = try self.payloadBytesChecked(block_count);
        const total = std.math.add(u64, @as(u64, GLMRKV01_HEADER_SIZE), payload) catch return error.IntegerOverflow;
        return alignUp4096Checked(total);
    }

    pub fn recordBytes(self: TierNvmeSlab, block_count: u32) u64 {
        return self.recordBytesChecked(block_count) catch 0;
    }

    pub fn canAllocate(self: TierNvmeSlab, block_count: u32) bool {
        if (self.max_bytes == 0 or block_count == 0) return false;
        const need = self.recordBytesChecked(block_count) catch return false;
        if (need == 0) return false;
        for (self.free_extents.items) |ext| {
            if (ext.bytes >= need) return true;
        }
        return self.next_offset <= self.max_bytes and (self.max_bytes - self.next_offset) >= need;
    }

    pub fn allocate(self: *TierNvmeSlab, allocator: std.mem.Allocator, block_count: u32) RadixError!AllocResult {
        if (block_count == 0 or self.max_bytes == 0) return error.NvmeSlabFull;
        const payload_bytes = try self.payloadBytesChecked(block_count);
        const need = try self.recordBytesChecked(block_count);
        if (need == 0) return error.NvmeSlabFull;

        // Pre-reserve BOTH live_extents AND free_extents (enough slots so every live extent
        // can later be returned to free_extents on release without OOM loss!) BEFORE mutating state.
        self.live_extents.ensureUnusedCapacity(allocator, 1) catch return error.OutOfMemory;
        const future_free_cap = std.math.add(usize, self.free_extents.items.len, self.live_extents.count() + 1) catch return error.OutOfMemory;
        self.free_extents.ensureTotalCapacity(allocator, future_free_cap) catch return error.OutOfMemory;

        // First-fit reuse of previously freed 4096B-aligned extents
        for (self.free_extents.items, 0..) |ext, i| {
            if (ext.bytes >= need) {
                const off = ext.offset;
                if (ext.bytes == need) {
                    _ = self.free_extents.orderedRemove(i);
                } else {
                    self.free_extents.items[i] = .{
                        .offset = ext.offset + need,
                        .bytes = ext.bytes - need,
                    };
                }
                self.live_extents.putAssumeCapacityNoClobber(off, .{ .bytes = need, .refs = 1 });
                self.used_bytes += need;
                return .{ .offset = off, .bytes = need, .payload_bytes = payload_bytes };
            }
        }

        if (self.next_offset > self.max_bytes or (self.max_bytes - self.next_offset) < need) {
            return error.NvmeSlabFull;
        }
        const off = self.next_offset;
        self.live_extents.putAssumeCapacityNoClobber(off, .{ .bytes = need, .refs = 1 });
        self.next_offset += need;
        self.used_bytes += need;
        return .{ .offset = off, .bytes = need, .payload_bytes = payload_bytes };
    }

    pub fn canAddRef(self: *const TierNvmeSlab, offset: u64) bool {
        if (self.live_extents.get(offset)) |ext| {
            return ext.refs < std.math.maxInt(u32);
        }
        return true;
    }

    pub fn addRef(self: *TierNvmeSlab, offset: u64) RadixError!void {
        if (self.live_extents.getPtr(offset)) |ext| {
            ext.refs = std.math.add(u32, ext.refs, 1) catch return error.IntegerOverflow;
        }
    }

    /// Decrements extent refcount; returns bytes reclaimed when refs reaches 0.
    /// Coalesces adjacent free extents and compacts trailing free space back into `next_offset`.
    pub fn release(self: *TierNvmeSlab, allocator: std.mem.Allocator, offset: u64) u64 {
        const ext_ptr = self.live_extents.getPtr(offset) orelse return 0;
        if (ext_ptr.refs > 1) {
            ext_ptr.refs -= 1;
            return 0;
        }
        const freed_bytes = ext_ptr.bytes;
        _ = self.live_extents.remove(offset);
        self.used_bytes -|= freed_bytes;

        var start = offset;
        var len = freed_bytes;

        // Keep `free_extents` sorted by offset and coalesce adjacent left/right neighbors.
        var insert_idx: usize = 0;
        while (insert_idx < self.free_extents.items.len and self.free_extents.items[insert_idx].offset < start) : (insert_idx += 1) {}

        var merged_left = false;
        if (insert_idx > 0) {
            const left = &self.free_extents.items[insert_idx - 1];
            if (left.offset + left.bytes == start) {
                left.bytes += len;
                start = left.offset;
                len = left.bytes;
                merged_left = true;
            }
        }

        if (insert_idx < self.free_extents.items.len) {
            const right = &self.free_extents.items[insert_idx];
            if (start + len == right.offset) {
                if (merged_left) {
                    self.free_extents.items[insert_idx - 1].bytes += right.bytes;
                    len = self.free_extents.items[insert_idx - 1].bytes;
                    _ = self.free_extents.orderedRemove(insert_idx);
                } else {
                    right.offset = start;
                    right.bytes += len;
                    len = right.bytes;
                    merged_left = true;
                }
            }
        }

        if (!merged_left) {
            if (self.free_extents.items.len < self.free_extents.capacity) {
                self.free_extents.insertAssumeCapacity(insert_idx, .{ .offset = start, .bytes = len });
            } else {
                self.free_extents.insert(allocator, insert_idx, .{ .offset = start, .bytes = len }) catch {};
            }
        }

        // Compact trailing free extent directly back into `next_offset`
        while (self.free_extents.items.len > 0) {
            const last = self.free_extents.items[self.free_extents.items.len - 1];
            if (last.offset + last.bytes == self.next_offset) {
                self.next_offset = last.offset;
                _ = self.free_extents.pop();
            } else {
                break;
            }
        }

        return freed_bytes;
    }
};

// =============================================================================
// 4. Copy-on-Write Physical VMM Block Refcounter
// =============================================================================

pub const PhysBlockEntry = struct {
    tree_refs: u32 = 0,
    tier_idx: u16 = 0,
    residency: BlockResidency = .freed,
    flags: u8 = 0,
};

comptime {
    std.debug.assert(@sizeOf(PhysBlockEntry) == 8);
}

/// Compact O(1) physical VMM page refcounter tracking tree ownership and
/// collision-free tier binding for every physical KV block ID.
/// Invariant: EVERY `phys_id < dense.items.len` lives EXCLUSIVELY in `dense`
/// (whenever `dense` grows, all `sparse` keys `< new_len` are migrated into `dense`
/// and deleted from `sparse`), making dense/sparse split-brain impossible.
pub const PhysBlockTracker = struct {
    const DENSE_HARD_LIMIT: u32 = 1 << 22; // 4,194,304 dense slots max (~32 MiB cap)
    const DENSE_STEP_MARGIN: u32 = 262_144;

    dense: std.ArrayListUnmanaged(PhysBlockEntry) = .{},
    sparse: std.AutoHashMapUnmanaged(u32, PhysBlockEntry) = .{},
    resident_block_count: u64 = 0,
    total_tree_refs: u64 = 0,

    pub fn deinit(self: *PhysBlockTracker, allocator: std.mem.Allocator) void {
        self.dense.deinit(allocator);
        self.sparse.deinit(allocator);
    }

    inline fn canUseDense(self: *const PhysBlockTracker, phys_id: u32) bool {
        if (phys_id >= DENSE_HARD_LIMIT) return false;
        const limit: usize = @max(self.dense.items.len + DENSE_STEP_MARGIN, @as(usize, DENSE_STEP_MARGIN));
        return @as(usize, phys_id) < limit;
    }

    /// Expands `dense` to `new_len` and atomically migrates ALL existing `sparse`
    /// entries with `phys_id < new_len` into `dense`, removing them from `sparse`.
    fn expandDense(self: *PhysBlockTracker, allocator: std.mem.Allocator, new_len: usize) RadixError!void {
        const old_len = self.dense.items.len;
        if (new_len <= old_len) return;
        self.dense.resize(allocator, new_len) catch return error.OutOfMemory;
        @memset(self.dense.items[old_len..new_len], .{});

        if (self.sparse.count() == 0) return;
        // Stack-batched migration: zero heap allocations, cannot fail with OOM,
        // and never mutates the hashmap while iterating.
        while (true) {
            var batch: [256]u32 = undefined;
            var n: usize = 0;
            var it = self.sparse.iterator();
            while (it.next()) |kv| {
                const pid = kv.key_ptr.*;
                if (@as(usize, pid) < new_len) {
                    self.dense.items[pid] = kv.value_ptr.*;
                    batch[n] = pid;
                    n += 1;
                    if (n == batch.len) break;
                }
            }
            if (n == 0) break;
            for (batch[0..n]) |pid| {
                _ = self.sparse.remove(pid);
            }
            if (n < batch.len) break;
        }
    }

    pub fn getEntry(self: *const PhysBlockTracker, phys_id: u32) ?PhysBlockEntry {
        if (phys_id < self.dense.items.len) {
            std.debug.assert(!self.sparse.contains(phys_id));
            const e = self.dense.items[phys_id];
            if (e.tree_refs > 0 or e.residency != .freed) return e;
            return null;
        }
        return self.sparse.get(phys_id);
    }

    pub fn treeRefs(self: *const PhysBlockTracker, phys_id: u32) u32 {
        if (self.getEntry(phys_id)) |e| return e.tree_refs;
        return 0;
    }

    /// Validates that adding a batch of physical blocks under `tier_idx` will
    /// NEVER alias a live block owned by a different tier or overflow `tree_refs`.
    pub fn validateTierBatch(self: *const PhysBlockTracker, phys_ids: []const u32, tier_idx: u16) RadixError!void {
        for (phys_ids) |pid| {
            if (pid == INVALID_PHYS_BLOCK) return error.BlockOffsetOutOfRange;
            if (self.getEntry(pid)) |e| {
                if (e.tree_refs > 0 and e.tier_idx != tier_idx) {
                    return error.CrossTierPhysicalBlockAlias;
                }
                if (e.tree_refs == std.math.maxInt(u32)) {
                    return error.IntegerOverflow;
                }
            }
        }
    }

    /// Pre-sizes dense AND sparse trackers so subsequent `addTreeRef` calls in
    /// the batch cannot fail partway with OOM (while avoiding over-allocation on 4M batches).
    pub fn prepareDenseForBatch(self: *PhysBlockTracker, allocator: std.mem.Allocator, phys_ids: []const u32) RadixError!void {
        var max_id: u32 = 0;
        var any_dense = false;
        var sparse_count: u32 = 0;
        var simulated_len: usize = self.dense.items.len;

        for (phys_ids) |pid| {
            const limit: usize = @max(simulated_len + DENSE_STEP_MARGIN, @as(usize, DENSE_STEP_MARGIN));
            if (pid < DENSE_HARD_LIMIT and @as(usize, pid) < limit) {
                if (!any_dense or pid > max_id) {
                    max_id = pid;
                    any_dense = true;
                }
                if (@as(usize, pid) + 1 > simulated_len) {
                    simulated_len = @as(usize, pid) + 1;
                }
            } else {
                sparse_count +|= 1;
            }
        }
        if (any_dense) {
            const needed = @as(usize, max_id) + 1;
            if (needed > self.dense.capacity) {
                self.dense.ensureTotalCapacityPrecise(allocator, needed) catch return error.OutOfMemory;
            }
        }
        if (sparse_count > 0) {
            self.sparse.ensureUnusedCapacity(allocator, sparse_count) catch return error.OutOfMemory;
        }
    }

    pub fn addTreeRef(self: *PhysBlockTracker, allocator: std.mem.Allocator, phys_id: u32, tier_idx: u16) RadixError!void {
        if (phys_id == INVALID_PHYS_BLOCK) return error.BlockOffsetOutOfRange;
        if (self.canUseDense(phys_id)) {
            if (phys_id >= self.dense.items.len) {
                const new_len = @as(usize, phys_id) + 1;
                try self.expandDense(allocator, new_len);
            }
            const e = &self.dense.items[phys_id];
            if (e.tree_refs > 0) {
                if (e.tier_idx != tier_idx) return error.CrossTierPhysicalBlockAlias;
                e.tree_refs = std.math.add(u32, e.tree_refs, 1) catch return error.IntegerOverflow;
            } else {
                e.* = .{
                    .tree_refs = 1,
                    .tier_idx = tier_idx,
                    .residency = .vmm_resident,
                    .flags = 0,
                };
                self.resident_block_count += 1;
            }
            self.total_tree_refs += 1;
            return;
        }

        const gop = self.sparse.getOrPut(allocator, phys_id) catch return error.OutOfMemory;
        if (gop.found_existing and gop.value_ptr.tree_refs > 0) {
            if (gop.value_ptr.tier_idx != tier_idx) return error.CrossTierPhysicalBlockAlias;
            gop.value_ptr.tree_refs = std.math.add(u32, gop.value_ptr.tree_refs, 1) catch return error.IntegerOverflow;
        } else {
            gop.value_ptr.* = .{
                .tree_refs = 1,
                .tier_idx = tier_idx,
                .residency = .vmm_resident,
                .flags = 0,
            };
            self.resident_block_count += 1;
        }
        self.total_tree_refs += 1;
    }

    /// Decrements `tree_refs` for `phys_id`. Returns `true` iff `tree_refs` hit 0
    /// (meaning the physical VMM block is now unreferenced and safe to free/reclaim).
    pub fn releaseTreeRef(self: *PhysBlockTracker, phys_id: u32) bool {
        if (phys_id < self.dense.items.len) {
            std.debug.assert(!self.sparse.contains(phys_id));
            const e = &self.dense.items[phys_id];
            if (e.tree_refs == 0) return false;
            e.tree_refs -= 1;
            self.total_tree_refs -|= 1;
            if (e.tree_refs == 0) {
                if (e.residency == .vmm_resident) {
                    self.resident_block_count -|= 1;
                }
                e.* = .{};
                return true;
            }
            return false;
        }

        if (self.sparse.getPtr(phys_id)) |e| {
            if (e.tree_refs == 0) return false;
            e.tree_refs -= 1;
            self.total_tree_refs -|= 1;
            if (e.tree_refs == 0) {
                if (e.residency == .vmm_resident) {
                    self.resident_block_count -|= 1;
                }
                _ = self.sparse.remove(phys_id);
                return true;
            }
        }
        return false;
    }

    pub fn heapBytes(self: *const PhysBlockTracker) usize {
        return self.dense.capacity * @sizeOf(PhysBlockEntry) +
            self.sparse.capacity() * (@sizeOf(u32) + @sizeOf(PhysBlockEntry) + 1);
    }
};

// =============================================================================
// 5. Compressed Radix Node & O(1) Cryptographic Child Table
// =============================================================================

/// HashMap context for 128-bit cryptographic block chain hashes.
/// Uses the first 64 bits directly as the table hash (already SipHash-2-4-128).
pub const Hash16Context = struct {
    pub fn hash(_: Hash16Context, key: [16]u8) u64 {
        return std.mem.readInt(u64, key[0..8], .little);
    }

    pub fn eql(_: Hash16Context, a: [16]u8, b: [16]u8) bool {
        return eqlHash16(a, b);
    }
};

pub const ChildMap = std.HashMapUnmanaged([16]u8, NodeId, Hash16Context, 80);

pub const RadixNode = struct {
    parent: NodeId = INVALID_NODE,
    tier_idx: u16 = 0,
    alive: bool = false,
    is_root: bool = false,
    residency: NodeResidency = .vmm_resident,
    swa_checkpoint_valid: bool = false,
    dflash2_checkpoint_valid: bool = false,

    /// Monotonic node-slot generation counter (bumped on every alloc/reuse to defeat stale NodeId aliasing).
    generation: u32 = 0,
    /// Cumulative 32-token blocks from tier root to the end of this node's edge.
    depth_blocks: u32 = 0,
    /// Number of direct children currently in `.vmm_resident` state.
    vmm_resident_children: u32 = 0,
    /// Block offset into `nvme_slab_offset` if this edge was split while spilled.
    nvme_block_offset: u32 = 0,

    /// Rolling 128-bit cryptographic chain hash at the end of this node's edge.
    chain_hash: [16]u8 = .{0} ** 16,
    /// Compressed radix edge: rolling 128-bit chain hash for each 32-tok block.
    block_hashes: [][16]u8 = &.{},
    /// CoW physical VMM/slot KV block IDs (empty while `.nvme_spilled`).
    phys_block_ids: []u32 = &.{},
    /// Optional intra-edge SWA-2048 checkpoint bitmap (bit i => SWA ckpt after block i).
    swa_ckpt_bits: []u64 = &.{},

    nvme_slab_offset: ?u64 = null,
    /// Exact original slab record metadata pinned at demotion (inherited across split-while-spilled)
    /// so `promoteFromNvme` NEVER skips chain_hash, block_count, depth_blocks, or orbital_snapshot_id checks!
    nvme_record_chain_hash: [16]u8 = .{0} ** 16,
    nvme_record_total_blocks: u32 = 0,
    nvme_record_depth_blocks: u32 = 0,
    nvme_record_orbital_snap_id: u64 = 0,
    /// O(1) Orbital-QSA fork inheritance token for :8086 (strictly 0 on :8085 lossless).
    orbital_snapshot_id: u64 = 0,

    /// Path-cumulative active pin count: `direct_pins + sum(child.ref_count)`.
    ref_count: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    /// Active pins directly handed out on this `NodeId`.
    direct_pins: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    /// Monotonic LRU access tick updated atomically on match/insert/fork.
    lru_tick: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    /// Reuse hit counter updated atomically on prefix match / fork (alpha = 0 frequency signal).
    hit_count: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    children: ChildMap = .{},

    pub inline fn edgeLen(self: *const RadixNode) u32 {
        return @intCast(self.block_hashes.len);
    }

    pub inline fn startDepthBlocks(self: *const RadixNode) u32 {
        return self.depth_blocks - self.edgeLen();
    }

    pub inline fn hasIntraEdgeSwaCkpt(self: *const RadixNode, edge_idx: u32) bool {
        if (self.swa_ckpt_bits.len == 0) return false;
        const word_idx = edge_idx >> 6;
        if (word_idx >= self.swa_ckpt_bits.len) return false;
        const bit_idx: u6 = @intCast(edge_idx & 63);
        return (self.swa_ckpt_bits[word_idx] & (@as(u64, 1) << bit_idx)) != 0;
    }

    pub inline fn hasSwaCheckpointAt(self: *const RadixNode, edge_idx: u32) bool {
        const len = self.edgeLen();
        if (len == 0 or edge_idx >= len) return false;
        if (edge_idx + 1 == len and self.swa_checkpoint_valid) return true;
        return self.hasIntraEdgeSwaCkpt(edge_idx);
    }

    fn freeOwnedMemory(self: *RadixNode, allocator: std.mem.Allocator) void {
        if (self.block_hashes.len > 0) allocator.free(self.block_hashes);
        if (self.phys_block_ids.len > 0) allocator.free(self.phys_block_ids);
        if (self.swa_ckpt_bits.len > 0) allocator.free(self.swa_ckpt_bits);
        self.children.deinit(allocator);
        self.block_hashes = &.{};
        self.phys_block_ids = &.{};
        self.swa_ckpt_bits = &.{};
        self.children = .{};
    }
};

fn buildPeriodicSwaBitmap(
    allocator: std.mem.Allocator,
    start_depth_blocks: u32,
    edge_len: u32,
    stride_blocks: u32,
) RadixError![]u64 {
    if (stride_blocks == 0 or edge_len <= 1) return &.{};
    // Check if any interior block index `i in [0 .. edge_len - 1)` has
    // `(start_depth_blocks + i + 1) % stride_blocks == 0`.
    const first_abs = start_depth_blocks + 1;
    const rem = first_abs % stride_blocks;
    const first_hit_abs = if (rem == 0) first_abs else first_abs + (stride_blocks - rem);
    const last_interior_abs = start_depth_blocks + edge_len - 1;
    if (first_hit_abs > last_interior_abs) return &.{};

    const words = (@as(usize, edge_len) + 63) / 64;
    const bits = allocator.alloc(u64, words) catch return error.OutOfMemory;
    @memset(bits, 0);

    var abs_blk = first_hit_abs;
    while (abs_blk <= last_interior_abs) : (abs_blk += stride_blocks) {
        const edge_idx = abs_blk - start_depth_blocks - 1;
        const w = edge_idx >> 6;
        const b: u6 = @intCast(edge_idx & 63);
        bits[w] |= (@as(u64, 1) << b);
    }
    return bits;
}

fn sliceSwaBitmap(
    allocator: std.mem.Allocator,
    src: []const u64,
    start_bit: u32,
    bit_count: u32,
) RadixError![]u64 {
    if (src.len == 0 or bit_count == 0) return &.{};
    // Fast scan to check if any bit is set in [start_bit .. start_bit + bit_count)
    var any_set = false;
    var i: u32 = 0;
    while (i < bit_count) : (i += 1) {
        const src_idx = start_bit + i;
        const sw = src_idx >> 6;
        if (sw < src.len) {
            const sb: u6 = @intCast(src_idx & 63);
            if ((src[sw] & (@as(u64, 1) << sb)) != 0) {
                any_set = true;
                break;
            }
        }
    }
    if (!any_set) return &.{};

    const words = (@as(usize, bit_count) + 63) / 64;
    const out = allocator.alloc(u64, words) catch return error.OutOfMemory;
    @memset(out, 0);

    i = 0;
    while (i < bit_count) : (i += 1) {
        const src_idx = start_bit + i;
        const sw = src_idx >> 6;
        if (sw < src.len) {
            const sb: u6 = @intCast(src_idx & 63);
            if ((src[sw] & (@as(u64, 1) << sb)) != 0) {
                const dw = i >> 6;
                const db: u6 = @intCast(i & 63);
                out[dw] |= (@as(u64, 1) << db);
            }
        }
    }
    return out;
}

// =============================================================================
// 6. Result Types & Coordinator Configuration
// =============================================================================

pub const CoordinatorConfig = struct {
    max_vmm_blocks: u32 = 0, // 0 => unlimited until explicit evictLruToBudget / enforceBlockBudget
    nvme_slab_bytes_per_tier: u64 = 4 * 1024 * 1024 * 1024, // 4 GiB per isolated tier slab
    /// Exact Glimmer 1.5 NVFP4 Global NoPE block size (13 layers = 119,808 B/block).
    nvme_bytes_per_block: u64 = DEFAULT_NVME_BYTES_PER_BLOCK,
    nvme_min_prefix_tokens: u32 = 4096, // matches glimmer_server prefix_cache_disk_min_tokens
    default_swa_ckpt_stride_blocks: u32 = DEFAULT_SWA_CKPT_STRIDE_BLOCKS, // 32 blocks = 1024 tokens
    /// Optional explicit 32-byte root MAC key for GLMRKV01 NVMe headers; when null,
    /// a cryptographically random per-process key is generated automatically.
    nvme_mac_key: ?[32]u8 = null,
    /// Prefix residency victim-selection policy (`null` resolves `NEUTR_VMM_RESIDENCY_POLICY`,
    /// defaulting to `.freq_value_sink`).
    residency_policy: ?ResidencyPolicy = null,
};

pub const InsertOptions = struct {
    has_swa_ckpt: bool = true,
    has_dflash2_ckpt: bool = true,
    orbital_snap_id: u64 = 0,
    mark_periodic_swa_ckpts: bool = false,
    swa_ckpt_stride_blocks: ?u32 = null,
};

pub const InsertResult = struct {
    node_id: NodeId,
    node_generation: u32 = 0,
    reused_prefix_blocks: u32,
    inserted_new_blocks: u32,
    did_split: bool,
    total_blocks: u32,
    chain_hash: [16]u8,
};

pub const PrefixMatch = struct {
    /// Exact longest 32-token-aligned Global KV prefix matched (`matched_block_count * 32`).
    matched_tokens: u32 = 0,
    matched_block_count: u32 = 0,
    /// Exact SWA-2048-safe resume point (nearest saved SWA checkpoint <= matched_tokens).
    checkpoint_tokens: u32 = 0,
    checkpoint_node_id: NodeId = INVALID_NODE,
    /// 0 on exact SWA checkpoint hit; otherwise min(matched_tokens, tier.swa_window).
    recompute_swa_tail_tokens: u32 = 0,
    /// CoW physical VMM block IDs for `[0 .. matched_block_count)`.
    /// Spilled NVMe segments contain `INVALID_PHYS_BLOCK` until promoted.
    matched_blocks: []u32 = &.{},
    owns_matched_blocks: bool = false,
    /// Pinned deepest matched `RadixNode` (pass to `releasePin` when done).
    node_id: NodeId = INVALID_NODE,
    node_generation: u32 = 0,
    needs_nvme_restore: bool = false,
    nvme_slab_offset: ?u64 = null,
    nvme_block_offset: u32 = 0,
    nvme_restore_blocks: u32 = 0,
    nvme_spilled_node_count: u32 = 0,
    exact_swa_checkpoint_hit: bool = false,
    swa_checkpoint_valid: bool = false,
    dflash2_checkpoint_valid: bool = false,
    /// Inherited Orbital-QSA snapshot ID for :8086 (strictly 0 on :8085 lossless).
    orbital_snapshot_id: u64 = 0,
    matched_chain_hash: [16]u8 = .{0} ** 16,

    pub fn checkpointBlocks(self: PrefixMatch) []const u32 {
        const n: usize = self.checkpoint_tokens / BLK_TOKENS;
        return self.matched_blocks[0..@min(n, self.matched_blocks.len)];
    }

    pub fn deinit(self: *PrefixMatch, allocator: std.mem.Allocator) void {
        if (self.owns_matched_blocks and self.matched_blocks.len > 0) {
            allocator.free(self.matched_blocks);
        }
        self.matched_blocks = &.{};
        self.owns_matched_blocks = false;
    }
};

pub const BranchFork = struct {
    fork_id: u64,
    parent_node_id: NodeId,
    parent_node_generation: u32 = 0,
    tier_hash: [32]u8,
    is_lossless: bool,
    inherited_blocks: u32,
    inherited_tokens: u32,
    checkpoint_tokens: u32,
    chain_hash: [16]u8,
    orbital_snapshot_id: u64,
    swa_checkpoint_valid: bool,
    dflash2_checkpoint_valid: bool,
    needs_nvme_restore: bool,
};

pub const DemoteCandidate = struct {
    node_id: NodeId,
    tier_hash: [32]u8,
    chain_hash: [16]u8,
    nvme_slab_offset: u64,
    nvme_record_bytes: u64,
    nvme_payload_bytes: u64 = 0,
    nvme_header: GlmrKv01RecordHeader,
    /// All physical VMM blocks belonging to this edge to persist to NVMe.
    /// WARNING: Some blocks may still have `tree_refs > 0` (shared CoW blocks in the same tier).
    /// After persisting `phys_block_ids` to NVMe, free ONLY `blocks_to_free.items`!
    phys_block_ids: []u32,
    /// Strict subset of `phys_block_ids` whose `tree_refs` actually hit 0 during demotion
    /// and are safe to reclaim back to the VMM allocator.
    blocks_to_free: std.ArrayListUnmanaged(u32) = .{},

    pub fn deinit(self: *DemoteCandidate, allocator: std.mem.Allocator) void {
        if (self.phys_block_ids.len > 0) {
            allocator.free(self.phys_block_ids);
        }
        self.phys_block_ids = &.{};
        self.blocks_to_free.deinit(allocator);
    }
};

pub const EvictionPlan = struct {
    /// Physical VMM block IDs whose refcount dropped to 0 and can be freed immediately.
    blocks_to_free: std.ArrayListUnmanaged(u32) = .{},
    /// Leaf nodes permanently dropped from the radix tree.
    evicted_nodes: std.ArrayListUnmanaged(NodeId) = .{},
    /// Cold VMM nodes demoted to tier-isolated GLMRKV01 NVMe slabs.
    nvme_demotions: std.ArrayListUnmanaged(DemoteCandidate) = .{},
    /// Total VMM blocks reclaimed (pure_freed_blocks + demoted_blocks).
    freed_vmm_blocks: u32 = 0,
    pure_freed_blocks: u32 = 0,
    demoted_blocks: u32 = 0,
    budget_satisfied: bool = true,

    pub fn deinit(self: *EvictionPlan, allocator: std.mem.Allocator) void {
        self.blocks_to_free.deinit(allocator);
        self.evicted_nodes.deinit(allocator);
        for (self.nvme_demotions.items) |*cand| {
            cand.deinit(allocator);
        }
        self.nvme_demotions.deinit(allocator);
    }
};

pub const NvmePurgePlan = struct {
    purged_nodes: std.ArrayListUnmanaged(NodeId) = .{},
    reclaimed_bytes: u64 = 0,
    reclaimed_blocks: u32 = 0,
    budget_satisfied: bool = true,

    pub fn deinit(self: *NvmePurgePlan, allocator: std.mem.Allocator) void {
        self.purged_nodes.deinit(allocator);
    }
};

pub const CowCloneResult = struct {
    old_phys_block_id: u32,
    new_phys_block_id: u32,
    was_shared: bool,
    old_block_freed: bool,
};

pub const CoordinatorStats = struct {
    registered_tiers: u32,
    live_nodes: u32,
    resident_vmm_blocks: u64,
    nvme_spilled_blocks: u64,
    nvme_used_bytes: u64,
    total_tree_refs: u64,
    active_pins: u64,
    match_hits: u64,
    match_misses: u64,
    edge_splits: u64,
    branch_forks: u64,
    evicted_leaves: u64,
    nvme_demotions: u64,
    nvme_promotions: u64,
    freq_protected_evictions: u64 = 0,
    structural_node_bytes: usize,
    edge_payload_bytes: usize,
    phys_tracker_bytes: usize,
};

// =============================================================================
// 7. Thread-Safe RadixPrefixCoordinator
// =============================================================================

const TierState = struct {
    ns: TierNamespace,
    tier_hash: [32]u8,
    root_chain_hash: [16]u8,
    sip_key: [16]u8,
    nvme_mac_key: [32]u8,
    root_node: NodeId,
    nvme_slab: TierNvmeSlab,
};

const EvictCandidate = struct {
    residency_score: f64,
    lru_tick: u64,
    node_id: NodeId,
};

fn evictCandidateOrder(_: void, a: EvictCandidate, b: EvictCandidate) std.math.Order {
    if (a.residency_score < b.residency_score) return .lt;
    if (a.residency_score > b.residency_score) return .gt;
    const t_ord = std.math.order(a.lru_tick, b.lru_tick);
    if (t_ord != .eq) return t_ord;
    return std.math.order(a.node_id, b.node_id);
}

fn nodeResidencyScore(policy: ResidencyPolicy, nd: *const RadixNode) f64 {
    if (policy == .pure_lru) return 0.0;
    const hits = nd.hit_count.load(.acquire);
    if (hits == 0) return 0.0;
    const n_tokens: u64 = @as(u64, nd.depth_blocks) * @as(u64, BLK_TOKENS);
    const tok_weight = std.math.log2(@as(f64, @floatFromInt(1 + n_tokens)));
    return @as(f64, @floatFromInt(hits)) * tok_weight;
}

pub const RadixPrefixCoordinator = struct {
    allocator: std.mem.Allocator,
    config: CoordinatorConfig,
    residency_policy: ResidencyPolicy = .freq_value_sink,
    nvme_root_mac_key: [32]u8,
    rwlock: std.Thread.RwLock = .{},

    tiers: std.ArrayListUnmanaged(TierState) = .{},
    tier_by_hash: std.AutoHashMapUnmanaged([32]u8, u16) = .{},

    nodes: std.ArrayListUnmanaged(RadixNode) = .{},
    free_node_ids: std.ArrayListUnmanaged(NodeId) = .{},
    live_node_count: u32 = 0,
    next_node_gen: u32 = 1,

    phys_tracker: PhysBlockTracker = .{},

    clock: std.atomic.Value(u64) = std.atomic.Value(u64).init(1),
    next_fork_id: std.atomic.Value(u64) = std.atomic.Value(u64).init(1),
    active_pins: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    match_hits: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    match_misses: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    branch_forks: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    edge_splits: u64 = 0,
    evicted_leaves: u64 = 0,
    nvme_demotions: u64 = 0,
    nvme_promotions: u64 = 0,
    nvme_spilled_blocks: u64 = 0,
    freq_protected_evictions: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, config: CoordinatorConfig) RadixPrefixCoordinator {
        var root_key: [32]u8 = undefined;
        if (config.nvme_mac_key) |k| {
            root_key = k;
        } else {
            std.crypto.random.bytes(&root_key);
        }
        // Guarantee non-zero MAC key even if caller passed all-zero
        var any_nz = false;
        for (root_key) |b| {
            if (b != 0) {
                any_nz = true;
                break;
            }
        }
        if (!any_nz) root_key[0] = 0xA5;
        return .{
            .allocator = allocator,
            .config = config,
            .residency_policy = resolveResidencyPolicy(config.residency_policy),
            .nvme_root_mac_key = root_key,
        };
    }

    /// Returns the per-tier 32-byte Blake3 MAC key used to authenticate `GLMRKV01`
    /// NVMe record headers for `tier_hash`.
    pub fn tierMacKey(self: *RadixPrefixCoordinator, tier_hash: [32]u8) RadixError![32]u8 {
        self.rwlock.lockShared();
        defer self.rwlock.unlockShared();
        const tier_idx = self.tier_by_hash.get(tier_hash) orelse return error.TierNotRegistered;
        return self.tiers.items[tier_idx].nvme_mac_key;
    }

    pub fn deinit(self: *RadixPrefixCoordinator) void {
        self.rwlock.lock();
        defer self.rwlock.unlock();

        for (self.nodes.items) |*nd| {
            if (nd.alive) {
                nd.freeOwnedMemory(self.allocator);
                nd.alive = false;
            }
        }
        self.nodes.deinit(self.allocator);
        self.free_node_ids.deinit(self.allocator);

        for (self.tiers.items) |*t| {
            t.nvme_slab.deinit(self.allocator);
        }
        self.tiers.deinit(self.allocator);
        self.tier_by_hash.deinit(self.allocator);

        self.phys_tracker.deinit(self.allocator);
    }

    inline fn nextTick(self: *RadixPrefixCoordinator) u64 {
        return self.clock.fetchAdd(1, .monotonic);
    }

    /// Registers a `TierNamespace` (idempotent) and allocates its isolated root
    /// subtree and isolated NVMe slab namespace. Returns the 256-bit `tier_hash`.
    pub fn registerTier(self: *RadixPrefixCoordinator, ns: TierNamespace) RadixError![32]u8 {
        const th = ns.tierHash();
        self.rwlock.lock();
        defer self.rwlock.unlock();

        if (self.tier_by_hash.get(th)) |existing_idx| {
            if (!self.tiers.items[existing_idx].ns.eql(ns)) {
                return error.TierNamespaceMismatch;
            }
            return th;
        }
        if (self.tiers.items.len >= MAX_REGISTERED_TIERS) {
            return error.TierLimitExceeded;
        }

        const tier_idx: u16 = @intCast(self.tiers.items.len);
        const root_chain = th[0..16].*;
        const sip_key = th[16..32].*;
        const tier_mac_key = deriveTierMacKey(self.nvme_root_mac_key, th);

        const root_id = try self.allocNodeLocked();
        errdefer self.recycleUnusedNodeLocked(root_id);

        const root = &self.nodes.items[root_id];
        const root_gen = root.generation;
        root.* = .{
            .parent = INVALID_NODE,
            .tier_idx = tier_idx,
            .alive = true,
            .is_root = true,
            .residency = .vmm_resident,
            .swa_checkpoint_valid = false,
            .dflash2_checkpoint_valid = false,
            .generation = root_gen,
            .depth_blocks = 0,
            .chain_hash = root_chain,
            .lru_tick = std.atomic.Value(u64).init(self.nextTick()),
        };

        self.tiers.append(self.allocator, .{
            .ns = ns,
            .tier_hash = th,
            .root_chain_hash = root_chain,
            .sip_key = sip_key,
            .nvme_mac_key = tier_mac_key,
            .root_node = root_id,
            .nvme_slab = TierNvmeSlab.init(
                th,
                self.config.nvme_slab_bytes_per_tier,
                self.config.nvme_bytes_per_block,
            ),
        }) catch return error.OutOfMemory;
        errdefer {
            var popped = self.tiers.pop().?;
            popped.nvme_slab.deinit(self.allocator);
        }

        self.tier_by_hash.put(self.allocator, th, tier_idx) catch return error.OutOfMemory;
        return th;
    }

    /// Looks up the longest 32-token-aligned prefix match under `tier_hash`,
    /// allocating `matched_blocks` with `self.allocator` (caller frees via `match.deinit(allocator)`).
    /// Thread-safe under shared RwLock (concurrent Grace ARM64 readers).
    pub fn matchLongestPrefix(
        self: *RadixPrefixCoordinator,
        tier_hash: [32]u8,
        tokens: []const i32,
    ) RadixError!PrefixMatch {
        return self.matchLongestPrefixInternal(tier_hash, tokens, null);
    }

    /// Zero-allocation hot path: writes matched CoW physical block IDs directly
    /// into caller-provided `out_blocks` (must have length >= tokens.len / 32).
    pub fn matchLongestPrefixInto(
        self: *RadixPrefixCoordinator,
        tier_hash: [32]u8,
        tokens: []const i32,
        out_blocks: []u32,
    ) RadixError!PrefixMatch {
        return self.matchLongestPrefixInternal(tier_hash, tokens, out_blocks);
    }

    fn matchLongestPrefixInternal(
        self: *RadixPrefixCoordinator,
        tier_hash: [32]u8,
        tokens: []const i32,
        out_blocks_opt: ?[]u32,
    ) RadixError!PrefixMatch {
        const num_query_blocks: u32 = @intCast(@min(tokens.len / BLK_TOKENS, MAX_SEQ_BLOCKS));
        if (num_query_blocks == 0) {
            _ = self.match_misses.fetchAdd(1, .monotonic);
            return PrefixMatch{};
        }

        self.rwlock.lockShared();
        defer self.rwlock.unlockShared();

        const tier_idx = self.tier_by_hash.get(tier_hash) orelse {
            _ = self.match_misses.fetchAdd(1, .monotonic);
            return PrefixMatch{};
        };
        const tier = &self.tiers.items[tier_idx];
        const root = &self.nodes.items[tier.root_node];

        var curr_id: NodeId = tier.root_node;
        var prev_hash: [16]u8 = root.chain_hash;
        var matched_blocks: u32 = 0;
        var last_node_id: NodeId = INVALID_NODE;
        var last_edge_matched: u32 = 0;

        var best_swa_ckpt_blocks: u32 = 0;
        var best_swa_ckpt_node: NodeId = INVALID_NODE;
        var best_dflash2_valid: bool = false;
        var best_orbital_snap_id: u64 = 0;

        var needs_nvme_restore: bool = false;
        var first_nvme_offset: ?u64 = null;
        var first_nvme_block_offset: u32 = 0;
        var nvme_restore_blocks: u32 = 0;
        var nvme_spilled_node_count: u32 = 0;

        while (matched_blocks < num_query_blocks) {
            const blk_ptr: *const [BLK_TOKENS]i32 = @ptrCast(tokens[@as(usize, matched_blocks) * BLK_TOKENS ..][0..BLK_TOKENS]);
            const h_first = hashBlockChainKeyed(tier.sip_key, prev_hash, blk_ptr);

            const curr = &self.nodes.items[curr_id];
            const child_id = curr.children.get(h_first) orelse break;
            const child = &self.nodes.items[child_id];
            std.debug.assert(child.alive and child.tier_idx == tier_idx);

            const edge_len = child.edgeLen();
            std.debug.assert(edge_len > 0);

            var edge_m: u32 = 1;
            prev_hash = h_first;

            if (edge_len > 1 and child.hasIntraEdgeSwaCkpt(0)) {
                best_swa_ckpt_blocks = matched_blocks + 1;
                best_swa_ckpt_node = child_id;
                best_dflash2_valid = false;
            }

            const max_edge_steps = @min(edge_len, num_query_blocks - matched_blocks);
            while (edge_m < max_edge_steps) : (edge_m += 1) {
                const step_blk_idx = matched_blocks + edge_m;
                const step_ptr: *const [BLK_TOKENS]i32 = @ptrCast(tokens[@as(usize, step_blk_idx) * BLK_TOKENS ..][0..BLK_TOKENS]);
                const h = hashBlockChainKeyed(tier.sip_key, prev_hash, step_ptr);
                if (!eqlHash16(h, child.block_hashes[edge_m])) break;
                prev_hash = h;

                if (edge_m + 1 < edge_len and child.hasIntraEdgeSwaCkpt(edge_m)) {
                    best_swa_ckpt_blocks = step_blk_idx + 1;
                    best_swa_ckpt_node = child_id;
                    best_dflash2_valid = false;
                }
            }

            matched_blocks += edge_m;
            last_node_id = child_id;
            last_edge_matched = edge_m;

            if (child.residency == .nvme_spilled) {
                needs_nvme_restore = true;
                if (first_nvme_offset == null) {
                    first_nvme_offset = child.nvme_slab_offset;
                    first_nvme_block_offset = child.nvme_block_offset;
                }
                nvme_restore_blocks += edge_m;
                nvme_spilled_node_count += 1;
            }

            if (edge_m == edge_len) {
                if (child.swa_checkpoint_valid) {
                    best_swa_ckpt_blocks = matched_blocks;
                    best_swa_ckpt_node = child_id;
                    best_dflash2_valid = child.dflash2_checkpoint_valid;
                }
                if (!tier.ns.is_lossless and child.orbital_snapshot_id != 0) {
                    best_orbital_snap_id = child.orbital_snapshot_id;
                }
                curr_id = child_id;
            } else {
                break;
            }
        }

        if (matched_blocks == 0 or last_node_id == INVALID_NODE) {
            _ = self.match_misses.fetchAdd(1, .monotonic);
            return PrefixMatch{};
        }

        // Prepare physical block output buffer BEFORE pinning so OOM / buffer errors
        // never leak a pin!
        var out_slice: []u32 = undefined;
        var owns_blocks = false;
        if (out_blocks_opt) |caller_buf| {
            if (caller_buf.len < matched_blocks) return error.OutputBufferTooSmall;
            out_slice = caller_buf[0..matched_blocks];
        } else {
            out_slice = self.allocator.alloc(u32, matched_blocks) catch return error.OutOfMemory;
            owns_blocks = true;
        }

        // Fill `out_slice` backward from `last_node_id` to root with zero heap allocs!
        var write_end: usize = matched_blocks;
        var cur = last_node_id;
        var cur_take: usize = last_edge_matched;
        while (cur != INVALID_NODE and write_end > 0) {
            const nd = &self.nodes.items[cur];
            if (nd.is_root) break;
            const start = write_end - cur_take;
            if (nd.residency == .vmm_resident) {
                @memcpy(out_slice[start..write_end], nd.phys_block_ids[0..cur_take]);
            } else {
                @memset(out_slice[start..write_end], INVALID_PHYS_BLOCK);
            }
            write_end = start;
            cur = nd.parent;
            if (cur != INVALID_NODE) {
                cur_take = self.nodes.items[cur].edgeLen();
            }
        }
        std.debug.assert(write_end == 0);

        // Atomically pin `last_node_id` and its entire ancestor path up to tier root.
        self.pinPathLocked(last_node_id);
        _ = self.match_hits.fetchAdd(1, .monotonic);

        const last_gen = self.nodes.items[last_node_id].generation;
        const matched_tokens = matched_blocks * BLK_TOKENS;
        const checkpoint_tokens = best_swa_ckpt_blocks * BLK_TOKENS;
        const exact_swa_hit = (checkpoint_tokens == matched_tokens);
        const recompute_swa_tail: u32 = if (exact_swa_hit)
            0
        else
            @min(matched_tokens, tier.ns.swa_window);

        return PrefixMatch{
            .matched_tokens = matched_tokens,
            .matched_block_count = matched_blocks,
            .checkpoint_tokens = checkpoint_tokens,
            .checkpoint_node_id = best_swa_ckpt_node,
            .recompute_swa_tail_tokens = recompute_swa_tail,
            .matched_blocks = out_slice,
            .owns_matched_blocks = owns_blocks,
            .node_id = last_node_id,
            .node_generation = last_gen,
            .needs_nvme_restore = needs_nvme_restore,
            .nvme_slab_offset = first_nvme_offset,
            .nvme_block_offset = first_nvme_block_offset,
            .nvme_restore_blocks = nvme_restore_blocks,
            .nvme_spilled_node_count = nvme_spilled_node_count,
            .exact_swa_checkpoint_hit = exact_swa_hit,
            .swa_checkpoint_valid = (checkpoint_tokens > 0),
            .dflash2_checkpoint_valid = best_dflash2_valid,
            .orbital_snapshot_id = if (tier.ns.is_lossless) 0 else best_orbital_snap_id,
            .matched_chain_hash = prev_hash,
        };
    }

    /// Standard convenience wrapper matching the core specification:
    /// inserts a 32-token-aligned sequence or splits an existing compressed edge
    /// cleanly without losing CoW refcounts.
    pub fn insertOrSplit(
        self: *RadixPrefixCoordinator,
        tier_hash: [32]u8,
        tokens: []const i32,
        phys_blocks: []const u32,
        has_swa_ckpt: bool,
        orbital_snap_id: u64,
    ) RadixError!NodeId {
        const res = try self.insertOrSplitEx(tier_hash, tokens, phys_blocks, .{
            .has_swa_ckpt = has_swa_ckpt,
            .has_dflash2_ckpt = has_swa_ckpt,
            .orbital_snap_id = orbital_snap_id,
            .mark_periodic_swa_ckpts = false,
        });
        return res.node_id;
    }

    /// Full-featured insert/split returning exact block reuse, split status, and
    /// supporting periodic intra-edge SWA-2048 checkpoints (e.g. every 1024 tokens).
    pub fn insertOrSplitEx(
        self: *RadixPrefixCoordinator,
        tier_hash: [32]u8,
        tokens: []const i32,
        phys_blocks: []const u32,
        opts: InsertOptions,
    ) RadixError!InsertResult {
        if (tokens.len > MAX_SEQ_TOKENS) return error.SequenceExceedsMaxTokens;
        const num_blocks_usize = tokens.len / BLK_TOKENS;
        if (num_blocks_usize == 0) return error.PrefixShorterThanBlock;
        if (num_blocks_usize > MAX_SEQ_BLOCKS) return error.SequenceExceedsMaxTokens;
        if (phys_blocks.len != num_blocks_usize) return error.BlockCountMismatch;
        const num_blocks: u32 = @intCast(num_blocks_usize);

        self.rwlock.lock();
        defer self.rwlock.unlock();

        const tier_idx = self.tier_by_hash.get(tier_hash) orelse return error.TierNotRegistered;
        const tier = &self.tiers.items[tier_idx];
        const eff_orbital_snap: u64 = if (tier.ns.is_lossless) 0 else opts.orbital_snap_id;
        const stride_blocks: u32 = if (opts.mark_periodic_swa_ckpts)
            (opts.swa_ckpt_stride_blocks orelse self.config.default_swa_ckpt_stride_blocks)
        else
            0;

        var curr_id: NodeId = tier.root_node;
        var prev_hash: [16]u8 = self.nodes.items[curr_id].chain_hash;
        var blk_pos: u32 = 0;
        var did_split = false;

        while (blk_pos < num_blocks) {
            const first_ptr: *const [BLK_TOKENS]i32 = @ptrCast(tokens[@as(usize, blk_pos) * BLK_TOKENS ..][0..BLK_TOKENS]);
            const h_first = hashBlockChainKeyed(tier.sip_key, prev_hash, first_ptr);

            const child_opt = self.nodes.items[curr_id].children.get(h_first);
            if (child_opt == null) {
                // Attach new compressed leaf for [blk_pos .. num_blocks)
                const new_blocks = phys_blocks[blk_pos..num_blocks];
                try self.phys_tracker.validateTierBatch(new_blocks, tier_idx);

                const leaf_id = try self.createLeafNodeLocked(
                    curr_id,
                    tier_idx,
                    tokens,
                    blk_pos,
                    num_blocks,
                    h_first,
                    new_blocks,
                    opts.has_swa_ckpt,
                    opts.has_dflash2_ckpt,
                    eff_orbital_snap,
                    stride_blocks,
                );
                const leaf_hash = self.nodes.items[leaf_id].chain_hash;
                const leaf_gen = self.nodes.items[leaf_id].generation;
                return InsertResult{
                    .node_id = leaf_id,
                    .node_generation = leaf_gen,
                    .reused_prefix_blocks = blk_pos,
                    .inserted_new_blocks = num_blocks - blk_pos,
                    .did_split = did_split,
                    .total_blocks = num_blocks,
                    .chain_hash = leaf_hash,
                };
            }

            const child_id = child_opt.?;
            const edge_len = self.nodes.items[child_id].edgeLen();
            var matched_in_edge: u32 = 1;
            var edge_hash = h_first;

            const max_steps = @min(edge_len, num_blocks - blk_pos);
            while (matched_in_edge < max_steps) : (matched_in_edge += 1) {
                const abs_blk = blk_pos + matched_in_edge;
                const step_ptr: *const [BLK_TOKENS]i32 = @ptrCast(tokens[@as(usize, abs_blk) * BLK_TOKENS ..][0..BLK_TOKENS]);
                const h = hashBlockChainKeyed(tier.sip_key, edge_hash, step_ptr);
                if (!eqlHash16(h, self.nodes.items[child_id].block_hashes[matched_in_edge])) break;
                edge_hash = h;
            }

            if (matched_in_edge == edge_len) {
                // Matched full edge
                blk_pos += edge_len;
                prev_hash = edge_hash;
                curr_id = child_id;
                self.nodes.items[child_id].lru_tick.store(self.nextTick(), .release);

                if (blk_pos == num_blocks) {
                    const nd = &self.nodes.items[child_id];
                    // Never overwrite checkpoint/orbital metadata on `.nvme_spilled` nodes
                    // (would desync in-memory metadata from the persisted GLMRKV01 record).
                    if (nd.residency == .vmm_resident) {
                        if (opts.has_swa_ckpt) nd.swa_checkpoint_valid = true;
                        if (opts.has_dflash2_ckpt) nd.dflash2_checkpoint_valid = true;
                        if (!tier.ns.is_lossless and eff_orbital_snap != 0) {
                            nd.orbital_snapshot_id = eff_orbital_snap;
                        }
                    }
                    return InsertResult{
                        .node_id = child_id,
                        .node_generation = nd.generation,
                        .reused_prefix_blocks = num_blocks,
                        .inserted_new_blocks = 0,
                        .did_split = did_split,
                        .total_blocks = num_blocks,
                        .chain_hash = nd.chain_hash,
                    };
                }
                continue;
            }

            // Mid-edge stop: validate & pre-allocate diverging leaf BEFORE mutating/splitting
            // the tree so CrossTierPhysicalBlockAlias or OutOfMemory leaves the tree untouched!
            const div_blk_pos = blk_pos + matched_in_edge;
            if (div_blk_pos == num_blocks) {
                const mid_id = try self.splitEdgeLocked(curr_id, child_id, matched_in_edge);
                const mid = &self.nodes.items[mid_id];
                if (mid.residency == .vmm_resident) {
                    if (opts.has_swa_ckpt) mid.swa_checkpoint_valid = true;
                    if (opts.has_dflash2_ckpt) mid.dflash2_checkpoint_valid = true;
                    if (!tier.ns.is_lossless and eff_orbital_snap != 0) {
                        mid.orbital_snapshot_id = eff_orbital_snap;
                    }
                }
                return InsertResult{
                    .node_id = mid_id,
                    .node_generation = mid.generation,
                    .reused_prefix_blocks = num_blocks,
                    .inserted_new_blocks = 0,
                    .did_split = true,
                    .total_blocks = num_blocks,
                    .chain_hash = mid.chain_hash,
                };
            }

            // Diverged mid-edge: validate tier batch and pre-build leaf buffers BEFORE splitting!
            const new_blocks = phys_blocks[div_blk_pos..num_blocks];
            try self.phys_tracker.validateTierBatch(new_blocks, tier_idx);
            const div_ptr: *const [BLK_TOKENS]i32 = @ptrCast(tokens[@as(usize, div_blk_pos) * BLK_TOKENS ..][0..BLK_TOKENS]);
            const div_first_hash = hashBlockChainKeyed(tier.sip_key, edge_hash, div_ptr);
            const mid_depth = self.nodes.items[curr_id].depth_blocks + matched_in_edge;

            var staged_leaf = try self.stageLeafDataLocked(
                tier_idx,
                mid_depth,
                tokens,
                div_blk_pos,
                num_blocks,
                div_first_hash,
                new_blocks,
                stride_blocks,
            );
            errdefer staged_leaf.deinit(self.allocator);

            // Ensure capacity for 2 new nodes (mid + leaf) AND physical block tracker BEFORE splitting
            try self.ensureNodeCapacityLocked(2);
            try self.phys_tracker.prepareDenseForBatch(self.allocator, new_blocks);

            const mid_id = try self.splitEdgeLocked(curr_id, child_id, matched_in_edge);
            did_split = true;

            // `mid_id` was created with `mid_children` capacity >= 2 (1 slot used for `child_id`,
            // 1 free slot for `leaf_id`), nodes & phys_tracker are pre-reserved -> infallible commit!
            const leaf_id = try self.commitStagedLeafLocked(
                mid_id,
                tier_idx,
                div_first_hash,
                new_blocks,
                &staged_leaf,
                opts.has_swa_ckpt,
                opts.has_dflash2_ckpt,
                eff_orbital_snap,
            );
            const leaf_hash = self.nodes.items[leaf_id].chain_hash;
            const leaf_gen = self.nodes.items[leaf_id].generation;
            return InsertResult{
                .node_id = leaf_id,
                .node_generation = leaf_gen,
                .reused_prefix_blocks = div_blk_pos,
                .inserted_new_blocks = num_blocks - div_blk_pos,
                .did_split = true,
                .total_blocks = num_blocks,
                .chain_hash = leaf_hash,
            };
        }

        unreachable;
    }

    /// Decrements the active pin count on `node_id` and its ancestor path up to
    /// the tier root. Uses CAS on `direct_pins` to prevent underflow even under
    /// concurrent double-release errors.
    pub fn releasePin(self: *RadixPrefixCoordinator, node_id: NodeId) RadixError!void {
        return self.releasePinVerified(node_id, null);
    }

    /// Generation-checked pin release: returns `error.StaleNodeId` if `node_id` was
    /// recycled into a different node since the pin was acquired.
    pub fn releasePinVerified(self: *RadixPrefixCoordinator, node_id: NodeId, expected_gen: ?u32) RadixError!void {
        self.rwlock.lockShared();
        defer self.rwlock.unlockShared();

        if (node_id == INVALID_NODE or node_id >= self.nodes.items.len) return error.InvalidNodeId;
        const target = &self.nodes.items[node_id];
        if (!target.alive or target.is_root) return error.InvalidNodeId;
        if (expected_gen) |eg| {
            if (eg != 0 and target.generation != eg) return error.StaleNodeId;
        }

        // Safe non-underflowing decrement of `direct_pins`
        var cur_direct = target.direct_pins.load(.acquire);
        while (true) {
            if (cur_direct == 0) return error.NotPinned;
            if (target.direct_pins.cmpxchgWeak(cur_direct, cur_direct - 1, .acq_rel, .acquire)) |updated| {
                cur_direct = updated;
            } else {
                break;
            }
        }

        var walk: NodeId = node_id;
        while (walk != INVALID_NODE) {
            const nd = &self.nodes.items[walk];
            const prev_ref = nd.ref_count.fetchSub(1, .acq_rel);
            std.debug.assert(prev_ref > 0);
            walk = nd.parent;
        }
        _ = self.active_pins.fetchSub(1, .acq_rel);
    }

    /// O(depth) refcounted multi-agent branch clone inheriting all ancestor
    /// Global KV blocks and (on non-lossless :8086 tiers) `orbital_snapshot_id`.
    /// Caller must eventually release via `releaseFork(fork)` or `releasePin(fork.parent_node_id)`.
    pub fn forkBranch(self: *RadixPrefixCoordinator, parent_node_id: NodeId) RadixError!BranchFork {
        return self.forkBranchVerified(parent_node_id, null, null, null);
    }

    /// Verified multi-agent branch fork defeating stale recycled `NodeId` aliasing AND
    /// cross-conversation Orbital snapshot leaks on partial-edge matches:
    /// - If `expected_gen` is non-null/non-zero, verifies `nd.generation == expected_gen`.
    /// - If `max_matched_tokens` is strictly less than `nd.depth_blocks * BLK_TOKENS`
    ///   (partial-edge match), NEVER inherits `nd.orbital_snapshot_id` (walks strictly
    ///   ancestors ending `<= max_matched_tokens`), clamps `checkpoint_tokens <= max_matched_tokens`,
    ///   and verifies `expected_chain_hash` against the exact mid-edge block hash!
    pub fn forkBranchVerified(
        self: *RadixPrefixCoordinator,
        parent_node_id: NodeId,
        expected_gen: ?u32,
        expected_chain_hash: ?[16]u8,
        max_matched_tokens: ?u32,
    ) RadixError!BranchFork {
        self.rwlock.lockShared();
        defer self.rwlock.unlockShared();

        if (parent_node_id == INVALID_NODE or parent_node_id >= self.nodes.items.len) {
            return error.InvalidNodeId;
        }
        const nd = &self.nodes.items[parent_node_id];
        if (!nd.alive or nd.is_root) return error.InvalidNodeId;
        if (expected_gen) |eg| {
            if (eg != 0 and nd.generation != eg) return error.StaleNodeId;
        }

        const tier = &self.tiers.items[nd.tier_idx];
        const full_blocks = nd.depth_blocks;
        const start_depth = nd.startDepthBlocks();

        var eff_blocks = full_blocks;
        var is_partial_edge = false;
        var eff_chain_hash = nd.chain_hash;

        if (max_matched_tokens) |mt| {
            const m_blks = mt / BLK_TOKENS;
            if (m_blks == 0 or m_blks > full_blocks or m_blks <= start_depth) {
                return error.BlockOffsetOutOfRange;
            }
            if (m_blks < full_blocks) {
                is_partial_edge = true;
                eff_blocks = m_blks;
                const edge_idx = m_blks - start_depth - 1;
                eff_chain_hash = nd.block_hashes[edge_idx];
            }
        }

        if (expected_chain_hash) |ech| {
            if (!eqlHash16(eff_chain_hash, ech)) return error.ChainHashMismatch;
        }

        // Resolve nearest SWA checkpoint (<= eff_blocks), Orbital snapshot ID (NEVER past
        // eff_blocks on partial-edge matches!), and NVMe status along ancestor path.
        var ckpt_blocks: u32 = 0;
        var ckpt_dflash2 = false;
        var inherited_orbital: u64 = 0;
        var needs_nvme = false;

        var walk: NodeId = parent_node_id;
        while (walk != INVALID_NODE) {
            const cur = &self.nodes.items[walk];
            if (cur.is_root) break;
            if (cur.residency == .nvme_spilled) needs_nvme = true;

            const is_partial_cur = (walk == parent_node_id and is_partial_edge);
            if (!is_partial_cur) {
                if (!tier.ns.is_lossless and inherited_orbital == 0 and cur.orbital_snapshot_id != 0) {
                    inherited_orbital = cur.orbital_snapshot_id;
                }
            }

            if (ckpt_blocks == 0) {
                if (!is_partial_cur and cur.swa_checkpoint_valid) {
                    ckpt_blocks = cur.depth_blocks;
                    ckpt_dflash2 = cur.dflash2_checkpoint_valid;
                } else if (cur.swa_ckpt_bits.len > 0) {
                    const max_idx_excl: u32 = if (is_partial_cur)
                        (eff_blocks - cur.startDepthBlocks())
                    else
                        cur.edgeLen();
                    var idx: u32 = max_idx_excl;
                    while (idx > 0) {
                        idx -= 1;
                        if (cur.hasIntraEdgeSwaCkpt(idx)) {
                            ckpt_blocks = cur.startDepthBlocks() + idx + 1;
                            ckpt_dflash2 = false;
                            break;
                        }
                    }
                }
            }
            walk = cur.parent;
        }

        self.pinPathLocked(parent_node_id);
        const fid = self.next_fork_id.fetchAdd(1, .monotonic);
        _ = self.branch_forks.fetchAdd(1, .monotonic);

        return BranchFork{
            .fork_id = fid,
            .parent_node_id = parent_node_id,
            .parent_node_generation = nd.generation,
            .tier_hash = tier.tier_hash,
            .is_lossless = tier.ns.is_lossless,
            .inherited_blocks = eff_blocks,
            .inherited_tokens = eff_blocks * BLK_TOKENS,
            .checkpoint_tokens = ckpt_blocks * BLK_TOKENS,
            .chain_hash = eff_chain_hash,
            .orbital_snapshot_id = if (tier.ns.is_lossless) 0 else inherited_orbital,
            .swa_checkpoint_valid = (ckpt_blocks > 0),
            .dflash2_checkpoint_valid = ckpt_dflash2,
            .needs_nvme_restore = needs_nvme,
        };
    }

    pub fn releaseFork(self: *RadixPrefixCoordinator, fork: BranchFork) RadixError!void {
        return self.releasePinVerified(fork.parent_node_id, if (fork.parent_node_generation != 0) fork.parent_node_generation else null);
    }

    /// Collects the ordered physical KV block IDs from tier root down to `node_id`
    /// into `out_blocks` (for populating a forked agent's VMM page table).
    pub fn collectNodePhysBlocks(
        self: *RadixPrefixCoordinator,
        node_id: NodeId,
        out_blocks: []u32,
    ) RadixError![]u32 {
        self.rwlock.lockShared();
        defer self.rwlock.unlockShared();

        if (node_id == INVALID_NODE or node_id >= self.nodes.items.len) return error.InvalidNodeId;
        const target = &self.nodes.items[node_id];
        if (!target.alive) return error.InvalidNodeId;

        const total: usize = target.depth_blocks;
        if (out_blocks.len < total) return error.OutputBufferTooSmall;
        if (total == 0) return out_blocks[0..0];

        var write_end: usize = total;
        var cur: NodeId = node_id;
        while (cur != INVALID_NODE and write_end > 0) {
            const nd = &self.nodes.items[cur];
            if (nd.is_root) break;
            const elen: usize = nd.edgeLen();
            const start = write_end - elen;
            if (nd.residency == .vmm_resident) {
                @memcpy(out_blocks[start..write_end], nd.phys_block_ids[0..elen]);
            } else {
                @memset(out_blocks[start..write_end], INVALID_PHYS_BLOCK);
            }
            write_end = start;
            cur = nd.parent;
        }
        std.debug.assert(write_end == 0);
        return out_blocks[0..total];
    }

    /// Returns `true` if the physical block at `block_offset_in_node` is shared
    /// (requires Copy-on-Write allocation before in-place mutation).
    pub fn isPhysBlockShared(
        self: *RadixPrefixCoordinator,
        node_id: NodeId,
        block_offset_in_node: u32,
    ) RadixError!bool {
        self.rwlock.lockShared();
        defer self.rwlock.unlockShared();

        if (node_id == INVALID_NODE or node_id >= self.nodes.items.len) return error.InvalidNodeId;
        const nd = &self.nodes.items[node_id];
        if (!nd.alive or nd.is_root or nd.residency != .vmm_resident) return error.InvalidNodeId;
        if (block_offset_in_node >= nd.phys_block_ids.len) return error.BlockOffsetOutOfRange;

        const pid = nd.phys_block_ids[block_offset_in_node];
        return nd.ref_count.load(.acquire) > 1 or
            nd.children.count() > 0 or
            self.phys_tracker.treeRefs(pid) > 1;
    }

    /// Performs a Copy-on-Write block replacement on `node_id` at `block_offset_in_node`,
    /// atomically swapping `old_phys_block_id -> new_phys_block_id` while updating
    /// `PhysBlockTracker` refcounts and preserving strict tier ownership.
    pub fn cowCloneBlock(
        self: *RadixPrefixCoordinator,
        node_id: NodeId,
        block_offset_in_node: u32,
        new_phys_block_id: u32,
    ) RadixError!CowCloneResult {
        self.rwlock.lock();
        defer self.rwlock.unlock();

        if (node_id == INVALID_NODE or node_id >= self.nodes.items.len) return error.InvalidNodeId;
        const nd = &self.nodes.items[node_id];
        if (!nd.alive or nd.is_root or nd.residency != .vmm_resident) return error.InvalidNodeId;
        if (block_offset_in_node >= nd.phys_block_ids.len) return error.BlockOffsetOutOfRange;

        const old_pid = nd.phys_block_ids[block_offset_in_node];
        const shared = nd.ref_count.load(.acquire) > 1 or
            nd.children.count() > 0 or
            self.phys_tracker.treeRefs(old_pid) > 1;

        if (!shared or new_phys_block_id == old_pid) {
            return CowCloneResult{
                .old_phys_block_id = old_pid,
                .new_phys_block_id = old_pid,
                .was_shared = shared,
                .old_block_freed = false,
            };
        }

        try self.phys_tracker.addTreeRef(self.allocator, new_phys_block_id, nd.tier_idx);
        nd.phys_block_ids[block_offset_in_node] = new_phys_block_id;
        const old_freed = self.phys_tracker.releaseTreeRef(old_pid);

        return CowCloneResult{
            .old_phys_block_id = old_pid,
            .new_phys_block_id = new_phys_block_id,
            .was_shared = true,
            .old_block_freed = old_freed,
        };
    }

    /// Bottom-up pinned-safe LRU eviction returning exact physical block IDs to
    /// free and/or `GLMRKV01` NVMe demotion candidates until `target_free_blocks`
    /// VMM blocks have been reclaimed (or no unpinned evictable leaves remain).
    pub fn evictLruToBudget(
        self: *RadixPrefixCoordinator,
        target_free_blocks: u32,
        policy: EvictionPolicy,
    ) RadixError!EvictionPlan {
        self.rwlock.lock();
        defer self.rwlock.unlock();
        return self.evictLruToBudgetLocked(target_free_blocks, policy);
    }

    fn evictLruToBudgetLocked(
        self: *RadixPrefixCoordinator,
        target_free_blocks: u32,
        policy: EvictionPolicy,
    ) RadixError!EvictionPlan {
        var plan = EvictionPlan{};
        errdefer plan.deinit(self.allocator);

        if (target_free_blocks == 0) {
            plan.budget_satisfied = true;
            return plan;
        }

        var pq = std.PriorityQueue(EvictCandidate, void, evictCandidateOrder).init(self.allocator, {});
        defer pq.deinit();

        // Seed min-heap with all currently evictable unpinned VMM leaves
        for (self.nodes.items, 0..) |*nd, idx| {
            const nid: NodeId = @intCast(idx);
            if (self.isVmmEvictableLocked(nd, policy)) {
                pq.add(.{
                    .residency_score = nodeResidencyScore(self.residency_policy, nd),
                    .lru_tick = nd.lru_tick.load(.acquire),
                    .node_id = nid,
                }) catch return error.OutOfMemory;
            }
        }

        while (plan.freed_vmm_blocks < target_free_blocks) {
            const cand = pq.removeOrNull() orelse break;
            const nid = cand.node_id;
            const nd = &self.nodes.items[nid];

            // Re-verify evictability invariants strictly
            if (!nd.alive or nd.is_root or nd.residency != .vmm_resident) continue;
            if (nd.ref_count.load(.acquire) != 0) continue;

            if (self.residency_policy == .freq_value_sink) {
                for (pq.items) |other| {
                    if (other.lru_tick < cand.lru_tick and other.residency_score > cand.residency_score) {
                        self.freq_protected_evictions += 1;
                        break;
                    }
                }
            }

            const should_demote = self.shouldDemoteToNvmeLocked(nd, policy);
            const parent_id = nd.parent;
            const tier = &self.tiers.items[nd.tier_idx];

            if (should_demote) {
                if (nd.vmm_resident_children != 0) continue;
                const elen = nd.edgeLen();
                const alloc_res = tier.nvme_slab.allocate(self.allocator, elen) catch |err| switch (err) {
                    error.NvmeSlabFull => {
                        // Fall back to permanent free if this is a true leaf
                        if (nd.children.count() == 0) {
                            try self.evictLeafPermanentlyLocked(nid, &plan);
                            try self.maybeEnqueueParentLocked(parent_id, policy, &pq);
                        }
                        continue;
                    },
                    else => return err,
                };
                errdefer _ = tier.nvme_slab.release(self.allocator, alloc_res.offset);

                const demoted_phys = self.allocator.dupe(u32, nd.phys_block_ids) catch return error.OutOfMemory;
                errdefer self.allocator.free(demoted_phys);

                var demoted_free: std.ArrayListUnmanaged(u32) = .{};
                errdefer demoted_free.deinit(self.allocator);
                demoted_free.ensureTotalCapacity(self.allocator, nd.phys_block_ids.len) catch return error.OutOfMemory;
                plan.nvme_demotions.ensureUnusedCapacity(self.allocator, 1) catch return error.OutOfMemory;

                // Authenticate GLMRKV01 header with per-tier keyed Blake3 MAC and exact payload_bytes
                // (NEVER the 4096B-rounded record size including header!).
                const hdr = GlmrKv01RecordHeader.build(
                    tier.ns,
                    tier.tier_hash,
                    nd.chain_hash,
                    elen,
                    nd.depth_blocks,
                    alloc_res.offset,
                    alloc_res.payload_bytes,
                    nd.swa_checkpoint_valid,
                    nd.dflash2_checkpoint_valid,
                    nd.orbital_snapshot_id,
                    null,
                    tier.nvme_mac_key,
                );

                // Release VMM physical block tree refs; collect ONLY blocks whose refcount
                // actually reached 0 into `blocks_to_free` so shared CoW blocks are NEVER freed early!
                var actually_freed: u32 = 0;
                for (nd.phys_block_ids) |pid| {
                    if (self.phys_tracker.releaseTreeRef(pid)) {
                        demoted_free.appendAssumeCapacity(pid);
                        actually_freed += 1;
                    }
                }

                plan.nvme_demotions.appendAssumeCapacity(.{
                    .node_id = nid,
                    .tier_hash = tier.tier_hash,
                    .chain_hash = nd.chain_hash,
                    .nvme_slab_offset = alloc_res.offset,
                    .nvme_record_bytes = alloc_res.bytes,
                    .nvme_payload_bytes = alloc_res.payload_bytes,
                    .nvme_header = hdr,
                    .phys_block_ids = demoted_phys,
                    .blocks_to_free = demoted_free,
                });

                self.allocator.free(nd.phys_block_ids);
                nd.phys_block_ids = &.{};
                nd.residency = .nvme_spilled;
                nd.nvme_slab_offset = alloc_res.offset;
                nd.nvme_block_offset = 0;
                nd.nvme_record_chain_hash = nd.chain_hash;
                nd.nvme_record_total_blocks = elen;
                nd.nvme_record_depth_blocks = nd.depth_blocks;
                nd.nvme_record_orbital_snap_id = if (tier.ns.is_lossless) 0 else nd.orbital_snapshot_id;

                if (parent_id != INVALID_NODE) {
                    const p = &self.nodes.items[parent_id];
                    std.debug.assert(p.vmm_resident_children > 0);
                    p.vmm_resident_children -= 1;
                }

                self.nvme_spilled_blocks += elen;
                self.nvme_demotions += 1;
                plan.demoted_blocks += actually_freed;
                plan.freed_vmm_blocks += actually_freed;

                try self.maybeEnqueueParentLocked(parent_id, policy, &pq);
            } else {
                // Permanent free requires a strict leaf (no children at all)
                if (nd.children.count() != 0) continue;
                try self.evictLeafPermanentlyLocked(nid, &plan);
                try self.maybeEnqueueParentLocked(parent_id, policy, &pq);
            }
        }

        plan.budget_satisfied = (plan.freed_vmm_blocks >= target_free_blocks);
        return plan;
    }

    /// Enforces a hard upper cap on resident VMM physical blocks across all tiers.
    /// Computes excess and executes eviction atomically under a SINGLE exclusive lock (zero TOCTOU).
    pub fn enforceBlockBudget(
        self: *RadixPrefixCoordinator,
        max_vmm_blocks: u32,
        policy: EvictionPolicy,
    ) RadixError!EvictionPlan {
        self.rwlock.lock();
        defer self.rwlock.unlock();

        const cur = self.phys_tracker.resident_block_count;
        if (cur <= max_vmm_blocks) {
            return EvictionPlan{ .budget_satisfied = true };
        }
        const excess: u32 = @intCast(@min(cur - max_vmm_blocks, std.math.maxInt(u32)));
        return self.evictLruToBudgetLocked(excess, policy);
    }

    /// Promotes an `.nvme_spilled` node back into `.vmm_resident` after its
    /// `GLMRKV01` slab payload has been loaded into `restored_phys_blocks`.
    /// Strictly verifies keyed Blake3 MAC, tier namespace, exact `chain_hash`,
    /// `block_count`, `depth_blocks`, `slab_offset`, `payload_bytes`, and `orbital_snapshot_id`.
    /// Fails closed if `header.flags` carries `HAS_PAYLOAD_DIGEST` (use `promoteFromNvmeWithPayload`).
    pub fn promoteFromNvme(
        self: *RadixPrefixCoordinator,
        node_id: NodeId,
        header: GlmrKv01RecordHeader,
        restored_phys_blocks: []const u32,
    ) RadixError!void {
        return self.promoteFromNvmeWithPayload(node_id, header, restored_phys_blocks, null);
    }

    /// Full payload-authenticated NVMe promotion: verifies both the keyed `GLMRKV01`
    /// header MAC AND the 128-bit Blake3 digest of `restored_payload` when present.
    pub fn promoteFromNvmeWithPayload(
        self: *RadixPrefixCoordinator,
        node_id: NodeId,
        header: GlmrKv01RecordHeader,
        restored_phys_blocks: []const u32,
        restored_payload: ?[]const u8,
    ) RadixError!void {
        self.rwlock.lock();
        defer self.rwlock.unlock();

        if (node_id == INVALID_NODE or node_id >= self.nodes.items.len) return error.InvalidNodeId;
        const nd = &self.nodes.items[node_id];
        if (!nd.alive or nd.is_root) return error.InvalidNodeId;
        if (nd.residency != .nvme_spilled) return error.NodeNotNvmeSpilled;

        const elen = nd.edgeLen();
        if (restored_phys_blocks.len != elen) return error.BlockCountMismatch;

        const tier = &self.tiers.items[nd.tier_idx];
        // ALWAYS verify `chain_hash` against the node's exact pinned slab record chain hash
        // (even for split-while-spilled prefix/suffix halves — NEVER skip chain_hash!).
        try header.verifyForTier(tier.ns, tier.tier_hash, nd.nvme_record_chain_hash, tier.nvme_mac_key);

        const slab_off = nd.nvme_slab_offset orelse return error.CorruptNvmeHeader;
        if ((slab_off % NVME_ALIGN_BYTES) != 0) return error.CorruptNvmeHeader;
        if (header.slab_offset != slab_off) return error.CorruptNvmeHeader;
        if (header.block_count != nd.nvme_record_total_blocks) return error.CorruptNvmeHeader;
        if (header.depth_blocks != nd.nvme_record_depth_blocks) return error.CorruptNvmeHeader;

        const slice_end = std.math.add(u32, nd.nvme_block_offset, elen) catch return error.CorruptNvmeHeader;
        if (slice_end > header.block_count) return error.CorruptNvmeHeader;

        const expected_payload_bytes = try tier.nvme_slab.payloadBytesChecked(header.block_count);
        if (header.payload_bytes != expected_payload_bytes) return error.CorruptNvmeHeader;

        const expected_orb_snap: u64 = if (tier.ns.is_lossless) 0 else nd.nvme_record_orbital_snap_id;
        if (header.orbital_snapshot_id != expected_orb_snap) return error.TierNamespaceMismatch;

        // Verify KV tensor payload integrity digest when present (fail closed if omitted!)
        if ((header.flags & GlmrKv01Flags.HAS_PAYLOAD_DIGEST) != 0) {
            const payload = restored_payload orelse return error.PayloadDigestMismatch;
            try header.verifyPayload(payload);
        } else if (restored_payload) |payload| {
            try header.verifyPayload(payload);
        }

        try self.phys_tracker.validateTierBatch(restored_phys_blocks, nd.tier_idx);
        try self.phys_tracker.prepareDenseForBatch(self.allocator, restored_phys_blocks);

        const phys_copy = self.allocator.dupe(u32, restored_phys_blocks) catch return error.OutOfMemory;
        errdefer self.allocator.free(phys_copy);

        var added: usize = 0;
        errdefer {
            for (restored_phys_blocks[0..added]) |pid| {
                _ = self.phys_tracker.releaseTreeRef(pid);
            }
        }
        for (restored_phys_blocks) |pid| {
            try self.phys_tracker.addTreeRef(self.allocator, pid, nd.tier_idx);
            added += 1;
        }

        _ = tier.nvme_slab.release(self.allocator, slab_off);
        nd.phys_block_ids = phys_copy;
        nd.residency = .vmm_resident;
        nd.nvme_slab_offset = null;
        nd.nvme_block_offset = 0;
        nd.nvme_record_chain_hash = .{0} ** 16;
        nd.nvme_record_total_blocks = 0;
        nd.nvme_record_depth_blocks = 0;
        nd.nvme_record_orbital_snap_id = 0;
        nd.lru_tick.store(self.nextTick(), .release);

        if (nd.parent != INVALID_NODE) {
            self.nodes.items[nd.parent].vmm_resident_children += 1;
        }

        self.nvme_spilled_blocks -|= elen;
        self.nvme_promotions += 1;
    }

    /// Bottom-up LRU purge of unpinned `.nvme_spilled` leaves to reclaim NVMe
    /// slab bytes without touching pinned nodes currently restoring from NVMe.
    pub fn evictNvmeToBudget(
        self: *RadixPrefixCoordinator,
        target_free_nvme_bytes: u64,
    ) RadixError!NvmePurgePlan {
        self.rwlock.lock();
        defer self.rwlock.unlock();

        var plan = NvmePurgePlan{};
        errdefer plan.deinit(self.allocator);

        if (target_free_nvme_bytes == 0) {
            plan.budget_satisfied = true;
            return plan;
        }

        var pq = std.PriorityQueue(EvictCandidate, void, evictCandidateOrder).init(self.allocator, {});
        defer pq.deinit();

        for (self.nodes.items, 0..) |*nd, idx| {
            if (nd.alive and !nd.is_root and nd.residency == .nvme_spilled and
                nd.children.count() == 0 and nd.ref_count.load(.acquire) == 0)
            {
                pq.add(.{
                    .residency_score = nodeResidencyScore(self.residency_policy, nd),
                    .lru_tick = nd.lru_tick.load(.acquire),
                    .node_id = @intCast(idx),
                }) catch return error.OutOfMemory;
            }
        }

        while (plan.reclaimed_bytes < target_free_nvme_bytes) {
            const cand = pq.removeOrNull() orelse break;
            const nid = cand.node_id;
            const nd = &self.nodes.items[nid];

            if (!nd.alive or nd.is_root or nd.residency != .nvme_spilled) continue;
            if (nd.children.count() != 0 or nd.ref_count.load(.acquire) != 0) continue;

            if (self.residency_policy == .freq_value_sink) {
                for (pq.items) |other| {
                    if (other.lru_tick < cand.lru_tick and other.residency_score > cand.residency_score) {
                        self.freq_protected_evictions += 1;
                        break;
                    }
                }
            }

            const parent_id = nd.parent;
            const elen = nd.edgeLen();
            const tier = &self.tiers.items[nd.tier_idx];
            const first_hash = nd.block_hashes[0];

            plan.purged_nodes.append(self.allocator, nid) catch return error.OutOfMemory;

            if (nd.nvme_slab_offset) |off| {
                const freed_bytes = tier.nvme_slab.release(self.allocator, off);
                plan.reclaimed_bytes += freed_bytes;
            }
            plan.reclaimed_blocks += elen;
            self.nvme_spilled_blocks -|= elen;

            if (parent_id != INVALID_NODE) {
                const p = &self.nodes.items[parent_id];
                const removed = p.children.remove(first_hash);
                std.debug.assert(removed);
            }

            nd.freeOwnedMemory(self.allocator);
            nd.alive = false;
            self.live_node_count -= 1;
            self.evicted_leaves += 1;
            self.free_node_ids.appendAssumeCapacity(nid);

            if (parent_id != INVALID_NODE) {
                const p = &self.nodes.items[parent_id];
                if (p.alive and !p.is_root and p.residency == .nvme_spilled and
                    p.children.count() == 0 and p.ref_count.load(.acquire) == 0)
                {
                    pq.add(.{
                        .residency_score = nodeResidencyScore(self.residency_policy, p),
                        .lru_tick = p.lru_tick.load(.acquire),
                        .node_id = parent_id,
                    }) catch return error.OutOfMemory;
                }
            }
        }

        plan.budget_satisfied = (plan.reclaimed_bytes >= target_free_nvme_bytes);
        return plan;
    }

    /// Inspects current refcount of `node_id` (for telemetry & testing).
    pub fn nodeRefCount(self: *RadixPrefixCoordinator, node_id: NodeId) RadixError!u32 {
        self.rwlock.lockShared();
        defer self.rwlock.unlockShared();
        if (node_id == INVALID_NODE or node_id >= self.nodes.items.len) return error.InvalidNodeId;
        const nd = &self.nodes.items[node_id];
        if (!nd.alive) return error.InvalidNodeId;
        return nd.ref_count.load(.acquire);
    }

    /// Inspects whether `node_id` is alive and its current residency.
    pub fn nodeResidency(self: *RadixPrefixCoordinator, node_id: NodeId) ?NodeResidency {
        self.rwlock.lockShared();
        defer self.rwlock.unlockShared();
        if (node_id == INVALID_NODE or node_id >= self.nodes.items.len) return null;
        const nd = &self.nodes.items[node_id];
        if (!nd.alive) return null;
        return nd.residency;
    }

    pub fn stats(self: *RadixPrefixCoordinator) CoordinatorStats {
        self.rwlock.lockShared();
        defer self.rwlock.unlockShared();

        var nvme_bytes: u64 = 0;
        for (self.tiers.items) |*t| {
            nvme_bytes += t.nvme_slab.used_bytes;
        }

        var struct_bytes: usize = self.nodes.capacity * @sizeOf(RadixNode) +
            self.free_node_ids.capacity * @sizeOf(NodeId) +
            self.tiers.capacity * @sizeOf(TierState);
        var payload_bytes: usize = 0;
        for (self.nodes.items) |*nd| {
            if (!nd.alive) continue;
            struct_bytes += nd.children.capacity() * (@sizeOf([16]u8) + @sizeOf(NodeId) + 1);
            payload_bytes += nd.block_hashes.len * @sizeOf([16]u8);
            payload_bytes += nd.phys_block_ids.len * @sizeOf(u32);
            payload_bytes += nd.swa_ckpt_bits.len * @sizeOf(u64);
        }

        return .{
            .registered_tiers = @intCast(self.tiers.items.len),
            .live_nodes = self.live_node_count,
            .resident_vmm_blocks = self.phys_tracker.resident_block_count,
            .nvme_spilled_blocks = self.nvme_spilled_blocks,
            .nvme_used_bytes = nvme_bytes,
            .total_tree_refs = self.phys_tracker.total_tree_refs,
            .active_pins = self.active_pins.load(.acquire),
            .match_hits = self.match_hits.load(.monotonic),
            .match_misses = self.match_misses.load(.monotonic),
            .edge_splits = self.edge_splits,
            .branch_forks = self.branch_forks.load(.monotonic),
            .evicted_leaves = self.evicted_leaves,
            .nvme_demotions = self.nvme_demotions,
            .nvme_promotions = self.nvme_promotions,
            .freq_protected_evictions = self.freq_protected_evictions,
            .structural_node_bytes = struct_bytes,
            .edge_payload_bytes = payload_bytes,
            .phys_tracker_bytes = self.phys_tracker.heapBytes(),
        };
    }

    // -------------------------------------------------------------------------
    // Internal Locked Helpers
    // -------------------------------------------------------------------------

    fn nextGenLocked(self: *RadixPrefixCoordinator) u32 {
        const g = self.next_node_gen;
        self.next_node_gen +%= 1;
        if (self.next_node_gen == 0) self.next_node_gen = 1;
        return g;
    }

    fn pinPathLocked(self: *RadixPrefixCoordinator, node_id: NodeId) void {
        const tick = self.nextTick();
        _ = self.nodes.items[node_id].direct_pins.fetchAdd(1, .acq_rel);
        var walk: NodeId = node_id;
        while (walk != INVALID_NODE) {
            const nd = &self.nodes.items[walk];
            _ = nd.ref_count.fetchAdd(1, .acq_rel);
            _ = nd.hit_count.fetchAdd(1, .monotonic);
            nd.lru_tick.store(tick, .release);
            walk = nd.parent;
        }
        _ = self.active_pins.fetchAdd(1, .acq_rel);
    }

    /// Pre-reserves capacity for `needed` additional nodes in both `nodes` and
    /// `free_node_ids` so subsequent `allocNodeLocked` and recycling never OOM.
    fn ensureNodeCapacityLocked(self: *RadixPrefixCoordinator, needed: usize) RadixError!void {
        if (self.free_node_ids.items.len >= needed) return;
        const extra = needed - self.free_node_ids.items.len;
        const target_nodes = std.math.add(usize, self.nodes.items.len, extra) catch return error.OutOfMemory;
        if (target_nodes >= INVALID_NODE) return error.OutOfMemory;
        self.nodes.ensureTotalCapacity(self.allocator, target_nodes) catch return error.OutOfMemory;
        self.free_node_ids.ensureTotalCapacity(self.allocator, target_nodes) catch return error.OutOfMemory;
    }

    fn allocNodeLocked(self: *RadixPrefixCoordinator) RadixError!NodeId {
        if (self.free_node_ids.items.len > 0) {
            const id = self.free_node_ids.pop().?;
            const gen = self.nextGenLocked();
            self.nodes.items[id] = .{ .generation = gen };
            self.live_node_count += 1;
            return id;
        }
        if (self.nodes.items.len >= INVALID_NODE) return error.OutOfMemory;
        const target = self.nodes.items.len + 1;
        // Pre-reserve `free_node_ids` to match `nodes.len` so recycling a dead node can NEVER fail on OOM!
        self.free_node_ids.ensureTotalCapacity(self.allocator, target) catch return error.OutOfMemory;
        self.nodes.ensureTotalCapacity(self.allocator, target) catch return error.OutOfMemory;
        const id: NodeId = @intCast(self.nodes.items.len);
        const gen = self.nextGenLocked();
        self.nodes.appendAssumeCapacity(.{ .generation = gen });
        self.live_node_count += 1;
        return id;
    }

    fn recycleUnusedNodeLocked(self: *RadixPrefixCoordinator, id: NodeId) void {
        self.nodes.items[id].alive = false;
        self.live_node_count -|= 1;
        self.free_node_ids.appendAssumeCapacity(id);
    }

    const StagedLeafData = struct {
        hashes: [][16]u8,
        phys_copy: []u32,
        swa_bits: []u64,
        rem: u32,

        fn deinit(self: *StagedLeafData, allocator: std.mem.Allocator) void {
            if (self.hashes.len > 0) allocator.free(self.hashes);
            if (self.phys_copy.len > 0) allocator.free(self.phys_copy);
            if (self.swa_bits.len > 0) allocator.free(self.swa_bits);
            self.hashes = &.{};
            self.phys_copy = &.{};
            self.swa_bits = &.{};
        }
    };

    fn stageLeafDataLocked(
        self: *RadixPrefixCoordinator,
        tier_idx: u16,
        parent_depth: u32,
        tokens: []const i32,
        start_blk: u32,
        end_blk: u32,
        first_block_hash: [16]u8,
        phys_blocks: []const u32,
        stride_blocks: u32,
    ) RadixError!StagedLeafData {
        const rem: u32 = end_blk - start_blk;
        std.debug.assert(rem > 0 and phys_blocks.len == rem);

        const hashes = self.allocator.alloc([16]u8, rem) catch return error.OutOfMemory;
        errdefer self.allocator.free(hashes);

        const sip_key = self.tiers.items[tier_idx].sip_key;
        hashes[0] = first_block_hash;
        var prev = first_block_hash;
        var i: u32 = 1;
        while (i < rem) : (i += 1) {
            const abs_blk = start_blk + i;
            const blk_ptr: *const [BLK_TOKENS]i32 = @ptrCast(tokens[@as(usize, abs_blk) * BLK_TOKENS ..][0..BLK_TOKENS]);
            prev = hashBlockChainKeyed(sip_key, prev, blk_ptr);
            hashes[i] = prev;
        }

        const phys_copy = self.allocator.dupe(u32, phys_blocks) catch return error.OutOfMemory;
        errdefer self.allocator.free(phys_copy);

        const swa_bits = try buildPeriodicSwaBitmap(self.allocator, parent_depth, rem, stride_blocks);
        return .{
            .hashes = hashes,
            .phys_copy = phys_copy,
            .swa_bits = swa_bits,
            .rem = rem,
        };
    }

    fn commitStagedLeafLocked(
        self: *RadixPrefixCoordinator,
        parent_id: NodeId,
        tier_idx: u16,
        first_block_hash: [16]u8,
        phys_blocks: []const u32,
        staged: *StagedLeafData,
        has_swa_ckpt: bool,
        has_dflash2_ckpt: bool,
        orbital_snap_id: u64,
    ) RadixError!NodeId {
        self.nodes.items[parent_id].children.ensureUnusedCapacity(self.allocator, 1) catch return error.OutOfMemory;
        try self.phys_tracker.prepareDenseForBatch(self.allocator, phys_blocks);

        const leaf_id = try self.allocNodeLocked();
        errdefer self.recycleUnusedNodeLocked(leaf_id);

        var added_phys: usize = 0;
        errdefer {
            for (phys_blocks[0..added_phys]) |pid| {
                _ = self.phys_tracker.releaseTreeRef(pid);
            }
        }
        for (phys_blocks) |pid| {
            try self.phys_tracker.addTreeRef(self.allocator, pid, tier_idx);
            added_phys += 1;
        }

        const parent_depth = self.nodes.items[parent_id].depth_blocks;
        const leaf = &self.nodes.items[leaf_id];
        const leaf_gen = leaf.generation;
        leaf.* = .{
            .parent = parent_id,
            .tier_idx = tier_idx,
            .alive = true,
            .is_root = false,
            .residency = .vmm_resident,
            .swa_checkpoint_valid = has_swa_ckpt,
            .dflash2_checkpoint_valid = has_dflash2_ckpt,
            .generation = leaf_gen,
            .depth_blocks = parent_depth + staged.rem,
            .vmm_resident_children = 0,
            .nvme_block_offset = 0,
            .chain_hash = staged.hashes[staged.rem - 1],
            .block_hashes = staged.hashes,
            .phys_block_ids = staged.phys_copy,
            .swa_ckpt_bits = staged.swa_bits,
            .nvme_slab_offset = null,
            .orbital_snapshot_id = orbital_snap_id,
            .ref_count = std.atomic.Value(u32).init(0),
            .direct_pins = std.atomic.Value(u32).init(0),
            .lru_tick = std.atomic.Value(u64).init(self.nextTick()),
            .children = .{},
        };
        // Ownership transferred to `leaf`
        staged.hashes = &.{};
        staged.phys_copy = &.{};
        staged.swa_bits = &.{};

        const parent = &self.nodes.items[parent_id];
        parent.children.putAssumeCapacityNoClobber(first_block_hash, leaf_id);
        parent.vmm_resident_children += 1;
        return leaf_id;
    }

    fn createLeafNodeLocked(
        self: *RadixPrefixCoordinator,
        parent_id: NodeId,
        tier_idx: u16,
        tokens: []const i32,
        start_blk: u32,
        end_blk: u32,
        first_block_hash: [16]u8,
        phys_blocks: []const u32,
        has_swa_ckpt: bool,
        has_dflash2_ckpt: bool,
        orbital_snap_id: u64,
        stride_blocks: u32,
    ) RadixError!NodeId {
        const parent_depth = self.nodes.items[parent_id].depth_blocks;
        var staged = try self.stageLeafDataLocked(
            tier_idx,
            parent_depth,
            tokens,
            start_blk,
            end_blk,
            first_block_hash,
            phys_blocks,
            stride_blocks,
        );
        errdefer staged.deinit(self.allocator);
        return self.commitStagedLeafLocked(
            parent_id,
            tier_idx,
            first_block_hash,
            phys_blocks,
            &staged,
            has_swa_ckpt,
            has_dflash2_ckpt,
            orbital_snap_id,
        );
    }

    /// Splits compressed edge `parent_id -> child_id` at `split_k` into:
    ///   `parent_id -> mid_id [0..split_k) -> child_id [split_k..old_len)`
    /// Preserves `child_id`'s identity, generation, existing active pins, children, and
    /// physical block refcounts without any stale `NodeId`s or refcount drift.
    fn splitEdgeLocked(
        self: *RadixPrefixCoordinator,
        parent_id: NodeId,
        child_id: NodeId,
        split_k: u32,
    ) RadixError!NodeId {
        // Snapshot child fields before `allocNodeLocked` (which may grow `self.nodes`).
        const child_orig = self.nodes.items[child_id];
        const parent_orig_depth = self.nodes.items[parent_id].depth_blocks;
        const parent_orig_orbital = self.nodes.items[parent_id].orbital_snapshot_id;
        const old_len = child_orig.edgeLen();
        std.debug.assert(split_k > 0 and split_k < old_len);

        // Pre-validate NVMe extent refcount overflow BEFORE allocating or mutating anything
        if (child_orig.residency == .nvme_spilled) {
            if (child_orig.nvme_slab_offset) |off| {
                if (!self.tiers.items[child_orig.tier_idx].nvme_slab.canAddRef(off)) {
                    return error.IntegerOverflow;
                }
            }
        }

        const mid_hashes = self.allocator.dupe([16]u8, child_orig.block_hashes[0..split_k]) catch return error.OutOfMemory;
        errdefer self.allocator.free(mid_hashes);

        const suf_hashes = self.allocator.dupe([16]u8, child_orig.block_hashes[split_k..old_len]) catch return error.OutOfMemory;
        errdefer self.allocator.free(suf_hashes);

        const mid_phys: []u32 = if (child_orig.residency == .vmm_resident)
            (self.allocator.dupe(u32, child_orig.phys_block_ids[0..split_k]) catch return error.OutOfMemory)
        else
            &.{};
        errdefer if (mid_phys.len > 0) self.allocator.free(mid_phys);

        const suf_phys: []u32 = if (child_orig.residency == .vmm_resident)
            (self.allocator.dupe(u32, child_orig.phys_block_ids[split_k..old_len]) catch return error.OutOfMemory)
        else
            &.{};
        errdefer if (suf_phys.len > 0) self.allocator.free(suf_phys);

        const mid_swa_valid = child_orig.hasIntraEdgeSwaCkpt(split_k - 1);
        const mid_swa_bits = try sliceSwaBitmap(self.allocator, child_orig.swa_ckpt_bits, 0, split_k);
        errdefer if (mid_swa_bits.len > 0) self.allocator.free(mid_swa_bits);

        const suf_swa_bits = try sliceSwaBitmap(self.allocator, child_orig.swa_ckpt_bits, split_k, old_len - split_k);
        errdefer if (suf_swa_bits.len > 0) self.allocator.free(suf_swa_bits);

        var mid_children: ChildMap = .{};
        errdefer mid_children.deinit(self.allocator);
        mid_children.ensureUnusedCapacity(self.allocator, 2) catch return error.OutOfMemory;

        const mid_id = try self.allocNodeLocked();

        // From here on, every mutation is infallible!
        const child = &self.nodes.items[child_id];
        const parent = &self.nodes.items[parent_id];
        const mid = &self.nodes.items[mid_id];
        const mid_gen = mid.generation;

        const child_refs = child.ref_count.load(.acquire);
        const child_tick = child.lru_tick.load(.acquire);
        const child_hits = child.hit_count.load(.acquire);

        mid_children.putAssumeCapacityNoClobber(suf_hashes[0], child_id);

        mid.* = .{
            .parent = parent_id,
            .tier_idx = child.tier_idx,
            .alive = true,
            .is_root = false,
            .residency = child.residency,
            .swa_checkpoint_valid = mid_swa_valid,
            .dflash2_checkpoint_valid = false,
            .generation = mid_gen,
            .depth_blocks = parent_orig_depth + split_k,
            .vmm_resident_children = if (child.residency == .vmm_resident) 1 else 0,
            .nvme_block_offset = child.nvme_block_offset,
            .chain_hash = mid_hashes[split_k - 1],
            .block_hashes = mid_hashes,
            .phys_block_ids = mid_phys,
            .swa_ckpt_bits = mid_swa_bits,
            .nvme_slab_offset = child.nvme_slab_offset,
            .nvme_record_chain_hash = child.nvme_record_chain_hash,
            .nvme_record_total_blocks = child.nvme_record_total_blocks,
            .nvme_record_depth_blocks = child.nvme_record_depth_blocks,
            .nvme_record_orbital_snap_id = child.nvme_record_orbital_snap_id,
            .orbital_snapshot_id = if (self.tiers.items[child.tier_idx].ns.is_lossless) 0 else parent_orig_orbital,
            .ref_count = std.atomic.Value(u32).init(child_refs),
            .direct_pins = std.atomic.Value(u32).init(0),
            .lru_tick = std.atomic.Value(u64).init(child_tick),
            .hit_count = std.atomic.Value(u64).init(child_hits),
            .children = mid_children,
        };

        // If split while spilled to NVMe, both halves share the NVMe extent until promoted/purged.
        if (child.residency == .nvme_spilled) {
            if (child.nvme_slab_offset) |off| {
                self.tiers.items[child.tier_idx].nvme_slab.addRef(off) catch unreachable;
            }
            child.nvme_block_offset += split_k;
        }

        // Free old child edge slices and replace with shortened suffix slices.
        self.allocator.free(child.block_hashes);
        if (child.phys_block_ids.len > 0) self.allocator.free(child.phys_block_ids);
        if (child.swa_ckpt_bits.len > 0) self.allocator.free(child.swa_ckpt_bits);

        child.block_hashes = suf_hashes;
        child.phys_block_ids = suf_phys;
        child.swa_ckpt_bits = suf_swa_bits;
        child.parent = mid_id;

        // Re-point parent's existing child entry from `child_id` to `mid_id`.
        const parent_slot = parent.children.getPtr(mid_hashes[0]).?;
        std.debug.assert(parent_slot.* == child_id);
        parent_slot.* = mid_id;

        self.edge_splits += 1;
        return mid_id;
    }

    fn shouldDemoteToNvmeLocked(self: *const RadixPrefixCoordinator, nd: *const RadixNode, policy: EvictionPolicy) bool {
        if (policy == .free_only) return false;
        const tier = &self.tiers.items[nd.tier_idx];
        const elen = nd.edgeLen();
        if (!tier.nvme_slab.canAllocate(elen)) return false;
        if (policy == .demote_all_cold) return true;
        // `.demote_to_nvme_if_eligible`: check prefix length threshold or SWA checkpoint value
        return (nd.depth_blocks * BLK_TOKENS >= self.config.nvme_min_prefix_tokens) or
            nd.swa_checkpoint_valid;
    }

    fn isVmmEvictableLocked(self: *const RadixPrefixCoordinator, nd: *const RadixNode, policy: EvictionPolicy) bool {
        if (!nd.alive or nd.is_root or nd.residency != .vmm_resident) return false;
        if (nd.ref_count.load(.acquire) != 0) return false;
        if (self.shouldDemoteToNvmeLocked(nd, policy)) {
            return nd.vmm_resident_children == 0;
        }
        return nd.children.count() == 0;
    }

    fn maybeEnqueueParentLocked(
        self: *const RadixPrefixCoordinator,
        parent_id: NodeId,
        policy: EvictionPolicy,
        pq: *std.PriorityQueue(EvictCandidate, void, evictCandidateOrder),
    ) RadixError!void {
        if (parent_id == INVALID_NODE) return;
        const p = &self.nodes.items[parent_id];
        if (self.isVmmEvictableLocked(p, policy)) {
            pq.add(.{
                .residency_score = nodeResidencyScore(self.residency_policy, p),
                .lru_tick = p.lru_tick.load(.acquire),
                .node_id = parent_id,
            }) catch return error.OutOfMemory;
        }
    }

    fn evictLeafPermanentlyLocked(
        self: *RadixPrefixCoordinator,
        nid: NodeId,
        plan: *EvictionPlan,
    ) RadixError!void {
        const nd = &self.nodes.items[nid];
        std.debug.assert(nd.alive and !nd.is_root and nd.children.count() == 0 and nd.ref_count.load(.acquire) == 0);

        // Pre-reserve plan lists so eviction cannot partially fail mid-mutation
        plan.evicted_nodes.ensureUnusedCapacity(self.allocator, 1) catch return error.OutOfMemory;
        plan.blocks_to_free.ensureUnusedCapacity(self.allocator, nd.phys_block_ids.len) catch return error.OutOfMemory;

        const parent_id = nd.parent;
        const first_hash = nd.block_hashes[0];

        var freed_here: u32 = 0;
        for (nd.phys_block_ids) |pid| {
            if (self.phys_tracker.releaseTreeRef(pid)) {
                plan.blocks_to_free.appendAssumeCapacity(pid);
                freed_here += 1;
            }
        }

        plan.evicted_nodes.appendAssumeCapacity(nid);
        plan.pure_freed_blocks += freed_here;
        plan.freed_vmm_blocks += freed_here;

        if (parent_id != INVALID_NODE) {
            const p = &self.nodes.items[parent_id];
            const removed = p.children.remove(first_hash);
            std.debug.assert(removed);
            std.debug.assert(p.vmm_resident_children > 0);
            p.vmm_resident_children -= 1;
        }

        nd.freeOwnedMemory(self.allocator);
        nd.alive = false;
        self.live_node_count -= 1;
        self.evicted_leaves += 1;
        self.free_node_ids.appendAssumeCapacity(nid);
    }
};

// =============================================================================
// 8. Test Helpers & Comprehensive Verification Suite
// =============================================================================

const CountingAllocator = struct {
    child: std.mem.Allocator,
    live_bytes: usize = 0,
    peak_bytes: usize = 0,
    alloc_count: usize = 0,

    pub fn allocator(self: *CountingAllocator) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = allocFn,
                .resize = resizeFn,
                .remap = remapFn,
                .free = freeFn,
            },
        };
    }

    fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        const res = self.child.rawAlloc(len, alignment, ret_addr) orelse return null;
        self.live_bytes += len;
        if (self.live_bytes > self.peak_bytes) self.peak_bytes = self.live_bytes;
        self.alloc_count += 1;
        return res;
    }

    fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        if (!self.child.rawResize(memory, alignment, new_len, ret_addr)) return false;
        if (new_len >= memory.len) {
            self.live_bytes += (new_len - memory.len);
            if (self.live_bytes > self.peak_bytes) self.peak_bytes = self.live_bytes;
        } else {
            self.live_bytes -= (memory.len - new_len);
        }
        return true;
    }

    fn remapFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        const res = self.child.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
        if (new_len >= memory.len) {
            self.live_bytes += (new_len - memory.len);
            if (self.live_bytes > self.peak_bytes) self.peak_bytes = self.live_bytes;
        } else {
            self.live_bytes -= (memory.len - new_len);
        }
        return res;
    }

    fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        self.live_bytes -= memory.len;
        self.child.rawFree(memory, alignment, ret_addr);
    }
};

fn makeDeterministicTokens(allocator: std.mem.Allocator, count: usize, seed: u64) ![]i32 {
    const toks = try allocator.alloc(i32, count);
    var x: u64 = seed ^ 0x9E37_79B9_7F4A_7C15;
    for (toks) |*t| {
        x +%= 0x9E37_79B9_7F4A_7C15;
        var z = x;
        z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
        z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
        z ^= (z >> 31);
        t.* = @intCast(z % 200_000);
    }
    return toks;
}

fn makeSeqPhysBlocks(allocator: std.mem.Allocator, start_id: u32, count: usize) ![]u32 {
    const blks = try allocator.alloc(u32, count);
    for (blks, 0..) |*b, i| {
        b.* = start_id + @as(u32, @intCast(i));
    }
    return blks;
}

fn commitDigest(tag: []const u8) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(tag);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

// =============================================================================
// Test 1: Strict :8085 vs :8086 Tier Isolation (64K Prompt + GLMRKV01 Guard)
// =============================================================================
test "Test 1: Strict :8085 vs :8086 Tier Isolation" {
    const allocator = std.testing.allocator;
    var coord = RadixPrefixCoordinator.init(allocator, .{});
    defer coord.deinit();

    const ns_8085 = TierNamespace{
        .tier_commit_sha256 = commitDigest("glimmer-1.5-port-8085-lossless-0.0KL"),
        .kv_dtype = @intFromEnum(KvDtype.fp16),
        .swa_window = 2048,
        .is_lossless = true,
    };
    const ns_8086 = TierNamespace{
        .tier_commit_sha256 = commitDigest("glimmer-1.5-port-8086-superluminal-orbital-qsa"),
        .kv_dtype = @intFromEnum(KvDtype.nvfp4),
        .swa_window = 2048,
        .is_lossless = false,
    };
    // Also verify single-bit domain isolation with identical commit SHA-256:
    const ns_same_commit_lossy = TierNamespace{
        .tier_commit_sha256 = ns_8085.tier_commit_sha256,
        .kv_dtype = ns_8085.kv_dtype,
        .swa_window = ns_8085.swa_window,
        .is_lossless = false,
    };
    const ns_same_commit_nvfp4 = TierNamespace{
        .tier_commit_sha256 = ns_8085.tier_commit_sha256,
        .kv_dtype = @intFromEnum(KvDtype.nvfp4),
        .swa_window = ns_8085.swa_window,
        .is_lossless = true,
    };
    const ns_same_commit_swa4096 = TierNamespace{
        .tier_commit_sha256 = ns_8085.tier_commit_sha256,
        .kv_dtype = ns_8085.kv_dtype,
        .swa_window = 4096,
        .is_lossless = true,
    };

    const th_8085 = try coord.registerTier(ns_8085);
    const th_8086 = try coord.registerTier(ns_8086);
    const th_lossy = try coord.registerTier(ns_same_commit_lossy);
    const th_nvfp4 = try coord.registerTier(ns_same_commit_nvfp4);
    const th_swa4096 = try coord.registerTier(ns_same_commit_swa4096);

    try std.testing.expect(!eqlHash32(th_8085, th_8086));
    try std.testing.expect(!eqlHash32(th_8085, th_lossy));
    try std.testing.expect(!eqlHash32(th_8085, th_nvfp4));
    try std.testing.expect(!eqlHash32(th_8085, th_swa4096));

    // Identical 64K (65,536 tokens = 2,048 blocks) prompt inserted ONLY under :8086
    const n_toks: usize = 65_536;
    const n_blks: usize = n_toks / BLK_TOKENS;
    const prompt = try makeDeterministicTokens(allocator, n_toks, 0x8086_CAFE);
    defer allocator.free(prompt);

    const phys_8086 = try makeSeqPhysBlocks(allocator, 100, n_blks);
    defer allocator.free(phys_8086);

    const orbital_snap: u64 = 0x0000_0000_00AB_CDEF;
    const node_8086 = try coord.insertOrSplit(th_8086, prompt, phys_8086, true, orbital_snap);
    try std.testing.expect(node_8086 != INVALID_NODE);

    // Block-0 rolling hashes MUST differ cryptographically between every namespace
    const blk0: *const [BLK_TOKENS]i32 = @ptrCast(prompt[0..BLK_TOKENS]);
    const h85 = ns_8085.hashBlockChain(ns_8085.rootChainHash(), blk0);
    const h86 = ns_8086.hashBlockChain(ns_8086.rootChainHash(), blk0);
    const h_lossy = ns_same_commit_lossy.hashBlockChain(ns_same_commit_lossy.rootChainHash(), blk0);
    const h_nvfp4 = ns_same_commit_nvfp4.hashBlockChain(ns_same_commit_nvfp4.rootChainHash(), blk0);
    const h_swa = ns_same_commit_swa4096.hashBlockChain(ns_same_commit_swa4096.rootChainHash(), blk0);
    try std.testing.expect(!eqlHash16(h85, h86));
    try std.testing.expect(!eqlHash16(h85, h_lossy));
    try std.testing.expect(!eqlHash16(h85, h_nvfp4));
    try std.testing.expect(!eqlHash16(h85, h_swa));

    // Lookup identical 64K prompt under :8085 Lossless -> MUST return strictly 0 matched tokens!
    var m85 = try coord.matchLongestPrefix(th_8085, prompt);
    defer m85.deinit(allocator);
    try std.testing.expectEqual(@as(u32, 0), m85.matched_tokens);
    try std.testing.expectEqual(@as(u32, 0), m85.checkpoint_tokens);
    try std.testing.expectEqual(INVALID_NODE, m85.node_id);
    try std.testing.expectEqual(@as(u64, 0), m85.orbital_snapshot_id);

    // Also 0 matched tokens under single-field variations
    for ([_][32]u8{ th_lossy, th_nvfp4, th_swa4096 }) |other_th| {
        var m_other = try coord.matchLongestPrefix(other_th, prompt);
        defer m_other.deinit(allocator);
        try std.testing.expectEqual(@as(u32, 0), m_other.matched_tokens);
        try std.testing.expectEqual(INVALID_NODE, m_other.node_id);
    }

    // Lookup under :8086 Superluminal -> full 65,536-token hit with exact Orbital snapshot
    var m86 = try coord.matchLongestPrefix(th_8086, prompt);
    defer m86.deinit(allocator);
    try std.testing.expectEqual(@as(u32, 65_536), m86.matched_tokens);
    try std.testing.expectEqual(@as(u32, 65_536), m86.checkpoint_tokens);
    try std.testing.expectEqual(@as(u32, 0), m86.recompute_swa_tail_tokens);
    try std.testing.expectEqual(orbital_snap, m86.orbital_snapshot_id);
    try std.testing.expectEqual(n_blks, m86.matched_blocks.len);
    try coord.releasePin(m86.node_id);

    // Cross-tier physical VMM block aliasing MUST be rejected!
    try std.testing.expectError(
        error.CrossTierPhysicalBlockAlias,
        coord.insertOrSplit(th_8085, prompt, phys_8086, true, 0),
    );

    // Insert under :8085 with clean physical blocks: orbital_snap_id MUST be forced to 0 on lossless
    const phys_8085 = try makeSeqPhysBlocks(allocator, 5000, n_blks);
    defer allocator.free(phys_8085);
    const node_8085 = try coord.insertOrSplit(th_8085, prompt, phys_8085, true, 0xDEAD_BEEF);
    try std.testing.expect(node_8085 != node_8086);

    var m85_hit = try coord.matchLongestPrefix(th_8085, prompt);
    defer m85_hit.deinit(allocator);
    try std.testing.expectEqual(@as(u32, 65_536), m85_hit.matched_tokens);
    try std.testing.expectEqual(@as(u64, 0), m85_hit.orbital_snapshot_id);
    try coord.releasePin(m85_hit.node_id);

    // Verify GLMRKV01 keyed wire header rejects cross-tier :8086 -> :8085 restore AND wrong-key forgery!
    const mac_key_8086 = try coord.tierMacKey(th_8086);
    const mac_key_8085 = try coord.tierMacKey(th_8085);
    const hdr_8086 = GlmrKv01RecordHeader.build(
        ns_8086,
        th_8086,
        m86.matched_chain_hash,
        @intCast(n_blks),
        @intCast(n_blks),
        4096,
        @as(u64, n_blks) * DEFAULT_NVME_BYTES_PER_BLOCK,
        true,
        true,
        orbital_snap,
        null,
        mac_key_8086,
    );
    const wire = hdr_8086.encode();
    _ = try GlmrKv01RecordHeader.decodeAndVerify(&wire, ns_8086, m86.matched_chain_hash, mac_key_8086);
    try std.testing.expectError(
        error.TierNamespaceMismatch,
        GlmrKv01RecordHeader.decodeAndVerify(&wire, ns_8085, m86.matched_chain_hash, mac_key_8086),
    );
    try std.testing.expectError(
        error.CorruptNvmeHeader,
        GlmrKv01RecordHeader.decodeAndVerify(&wire, ns_8085, m86.matched_chain_hash, mac_key_8085),
    );
}

// =============================================================================
// Test 2: Mid-Edge Radix Splitting + 16-Agent Fan-Out CoW Refcounting + SWA Snap
// =============================================================================
test "Test 2: Mid-Edge Radix Splitting + 16-Agent Fan-Out CoW Refcounting" {
    const allocator = std.testing.allocator;
    var coord = RadixPrefixCoordinator.init(allocator, .{});
    defer coord.deinit();

    const ns = TierNamespace{
        .tier_commit_sha256 = commitDigest("glimmer-1.5-agent-tier-8086"),
        .kv_dtype = @intFromEnum(KvDtype.nvfp4),
        .swa_window = 2048,
        .is_lossless = false,
    };
    const th = try coord.registerTier(ns);

    const BASE_TOKS: usize = 32_768; // 1,024 blocks
    const SUB_TOKS: usize = 8_192; // 256 blocks
    const LEAF_TOKS: usize = 4_096; // 128 blocks
    const TOTAL_TOKS: usize = BASE_TOKS + SUB_TOKS + LEAF_TOKS; // 45,056 tokens (1,408 blocks)

    const BASE_BLKS: usize = BASE_TOKS / BLK_TOKENS;
    const SUB_BLKS: usize = SUB_TOKS / BLK_TOKENS;
    const LEAF_BLKS: usize = LEAF_TOKS / BLK_TOKENS;
    const TOTAL_BLKS: usize = TOTAL_TOKS / BLK_TOKENS;

    const base_toks = try makeDeterministicTokens(allocator, BASE_TOKS, 0x1111);
    defer allocator.free(base_toks);

    var sub_toks: [4][]i32 = undefined;
    for (0..4) |s| {
        sub_toks[s] = try makeDeterministicTokens(allocator, SUB_TOKS, 0x2200 + s);
    }
    defer for (0..4) |s| allocator.free(sub_toks[s]);

    var leaf_toks: [16][]i32 = undefined;
    for (0..16) |a| {
        leaf_toks[a] = try makeDeterministicTokens(allocator, LEAF_TOKS, 0x3300 + a);
    }
    defer for (0..16) |a| allocator.free(leaf_toks[a]);

    var next_phys_id: u32 = 1;
    var agent_nodes: [16]NodeId = undefined;
    var agent_prompts: [16][]i32 = undefined;
    for (0..16) |a| {
        agent_prompts[a] = try allocator.alloc(i32, TOTAL_TOKS);
        const s = a / 4;
        @memcpy(agent_prompts[a][0..BASE_TOKS], base_toks);
        @memcpy(agent_prompts[a][BASE_TOKS .. BASE_TOKS + SUB_TOKS], sub_toks[s]);
        @memcpy(agent_prompts[a][BASE_TOKS + SUB_TOKS .. TOTAL_TOKS], leaf_toks[a]);
    }
    defer for (0..16) |a| allocator.free(agent_prompts[a]);

    // Insert Agent 0 as ONE full 44K compressed edge with periodic SWA checkpoints every 1024 tokens
    // so subsequent agents force mid-edge splits at 32K AND at 40K!
    const phys_buf = try allocator.alloc(u32, TOTAL_BLKS);
    defer allocator.free(phys_buf);

    for (0..16) |a| {
        // Match existing shared prefix first (realistic serving loop!)
        var pre_match = try coord.matchLongestPrefix(th, agent_prompts[a]);
        defer pre_match.deinit(allocator);

        const matched_b: usize = pre_match.matched_block_count;
        if (matched_b > 0) {
            @memcpy(phys_buf[0..matched_b], pre_match.matched_blocks);
            try coord.releasePin(pre_match.node_id);
        }
        // Allocate fresh VMM blocks ONLY for the non-cached suffix
        for (matched_b..TOTAL_BLKS) |idx| {
            phys_buf[idx] = next_phys_id;
            next_phys_id += 1;
        }

        const ins = try coord.insertOrSplitEx(th, agent_prompts[a], phys_buf, .{
            .has_swa_ckpt = true,
            .has_dflash2_ckpt = true,
            .orbital_snap_id = 0x7000 + a,
            .mark_periodic_swa_ckpts = true,
            .swa_ckpt_stride_blocks = 32, // every 1024 tokens
        });
        agent_nodes[a] = ins.node_id;

        if (a == 0) {
            try std.testing.expectEqual(@as(u32, 0), ins.reused_prefix_blocks);
            try std.testing.expectEqual(@as(u32, TOTAL_BLKS), ins.inserted_new_blocks);
            try std.testing.expect(!ins.did_split);
        } else if (a % 4 == 0) {
            // New sub-branch diverging at 32K
            try std.testing.expectEqual(@as(u32, BASE_BLKS), ins.reused_prefix_blocks);
            try std.testing.expectEqual(@as(u32, SUB_BLKS + LEAF_BLKS), ins.inserted_new_blocks);
            if (a == 4) try std.testing.expect(ins.did_split); // splits Agent 0's trunk at 32K!
        } else {
            // Sibling leaf diverging at 40K
            try std.testing.expectEqual(@as(u32, BASE_BLKS + SUB_BLKS), ins.reused_prefix_blocks);
            try std.testing.expectEqual(@as(u32, LEAF_BLKS), ins.inserted_new_blocks);
            if (a % 4 == 1) try std.testing.expect(ins.did_split); // splits sub-branch at 40K!
        }
    }

    // Verify exact CoW KV memory savings (>80%!)
    const expected_unique_blocks: u64 = BASE_BLKS + 4 * SUB_BLKS + 16 * LEAF_BLKS; // 4,096
    const naive_blocks: u64 = 16 * TOTAL_BLKS; // 22,528
    const st = coord.stats();
    try std.testing.expectEqual(expected_unique_blocks, st.resident_vmm_blocks);
    try std.testing.expectEqual(expected_unique_blocks, @as(u64, next_phys_id - 1));
    const saved_pct: f64 = 100.0 * (1.0 - @as(f64, @floatFromInt(st.resident_vmm_blocks)) / @as(f64, @floatFromInt(naive_blocks)));
    try std.testing.expect(saved_pct > 80.0);

    // Pin all 16 concurrent agents simultaneously via `matchLongestPrefix`
    var active_matches: [16]PrefixMatch = undefined;
    for (0..16) |a| {
        active_matches[a] = try coord.matchLongestPrefix(th, agent_prompts[a]);
        try std.testing.expectEqual(@as(u32, TOTAL_TOKS), active_matches[a].matched_tokens);
        try std.testing.expectEqual(@as(u32, TOTAL_TOKS), active_matches[a].checkpoint_tokens);
        try std.testing.expectEqual(@as(u32, 0), active_matches[a].recompute_swa_tail_tokens);
        try std.testing.expect(active_matches[a].exact_swa_checkpoint_hit);
        try std.testing.expectEqual(@as(u64, 0x7000 + a), active_matches[a].orbital_snapshot_id);
        try std.testing.expectEqual(agent_nodes[a], active_matches[a].node_id);
    }

    // Verify exact path-cumulative refcounts:
    //   each leaf == 1, each 8K sub-branch == 4, shared 32K trunk == 16, tier root == 16!
    const sub0_node = coord.nodes.items[agent_nodes[0]].parent;
    const trunk_node = coord.nodes.items[sub0_node].parent;
    const root_node = coord.nodes.items[trunk_node].parent;
    try std.testing.expectEqual(@as(u32, 16), try coord.nodeRefCount(root_node));
    try std.testing.expectEqual(@as(u32, 16), try coord.nodeRefCount(trunk_node));
    for (0..4) |s| {
        const sub_id = coord.nodes.items[agent_nodes[s * 4]].parent;
        try std.testing.expectEqual(@as(u32, 4), try coord.nodeRefCount(sub_id));
    }
    for (0..16) |a| {
        try std.testing.expectEqual(@as(u32, 1), try coord.nodeRefCount(agent_nodes[a]));
    }

    // Verify CoW sharing checks & cowCloneBlock
    try std.testing.expect(try coord.isPhysBlockShared(trunk_node, 0));
    try std.testing.expect(try coord.isPhysBlockShared(sub0_node, 0));
    try std.testing.expect(!(try coord.isPhysBlockShared(agent_nodes[0], 0)));

    // Fork a 17th agent off sub-branch 0 (O(1) CoW fork) -> sub0 becomes ref=5, trunk=17
    const fork = try coord.forkBranch(sub0_node);
    try std.testing.expectEqual(@as(u32, BASE_TOKS + SUB_TOKS), fork.inherited_tokens);
    try std.testing.expectEqual(@as(u32, 5), try coord.nodeRefCount(sub0_node));
    try std.testing.expectEqual(@as(u32, 17), try coord.nodeRefCount(trunk_node));

    // CoW clone a shared physical block on agent_nodes[0] after forking agent_nodes[0]
    const leaf_fork = try coord.forkBranch(agent_nodes[0]);
    try std.testing.expect(try coord.isPhysBlockShared(agent_nodes[0], 0));
    const cow_res = try coord.cowCloneBlock(agent_nodes[0], 0, 999_001);
    try std.testing.expect(cow_res.was_shared);
    try std.testing.expect(cow_res.old_block_freed);
    try std.testing.expectEqual(@as(u32, 999_001), cow_res.new_phys_block_id);
    try coord.releaseFork(leaf_fork);
    try coord.releaseFork(fork);

    // Mid-edge SWA-2048 checkpoint snap verification:
    // Probe with 20,000 tokens (625 blocks) matching base trunk, diverging at block 625.
    // Periodic checkpoints sit at multiples of 1,024 tokens -> nearest <= 20,000 is 19,456 (19 * 1024)!
    const probe_toks = try allocator.alloc(i32, 20_480);
    defer allocator.free(probe_toks);
    @memcpy(probe_toks[0..20_000], base_toks[0..20_000]);
    for (20_000..20_480) |i| probe_toks[i] = 199_999 - @as(i32, @intCast(i - 20_000));

    var mid_match = try coord.matchLongestPrefix(th, probe_toks);
    defer mid_match.deinit(allocator);
    try std.testing.expectEqual(@as(u32, 20_000), mid_match.matched_tokens);
    try std.testing.expectEqual(@as(u32, 19_456), mid_match.checkpoint_tokens);
    try std.testing.expectEqual(@as(u32, 2048), mid_match.recompute_swa_tail_tokens);
    try std.testing.expect(!mid_match.exact_swa_checkpoint_hit);
    try std.testing.expect(mid_match.swa_checkpoint_valid);
    try std.testing.expectEqual(@as(usize, 19_456 / BLK_TOKENS), mid_match.checkpointBlocks().len);
    try coord.releasePin(mid_match.node_id);

    // Exact 32K trunk split node probe -> exact SWA checkpoint hit (32,768 = 32 * 1024)
    var trunk_match = try coord.matchLongestPrefix(th, base_toks);
    defer trunk_match.deinit(allocator);
    try std.testing.expectEqual(@as(u32, BASE_TOKS), trunk_match.matched_tokens);
    try std.testing.expectEqual(@as(u32, BASE_TOKS), trunk_match.checkpoint_tokens);
    try std.testing.expectEqual(@as(u32, 0), trunk_match.recompute_swa_tail_tokens);
    try std.testing.expect(trunk_match.exact_swa_checkpoint_hit);
    try coord.releasePin(trunk_match.node_id);

    // Release all 16 active pins -> verify every ref_count drops cleanly to 0 and double-release fails
    for (0..16) |a| {
        try coord.releasePin(active_matches[a].node_id);
        active_matches[a].deinit(allocator);
    }
    try std.testing.expectEqual(@as(u32, 0), try coord.nodeRefCount(root_node));
    try std.testing.expectEqual(@as(u32, 0), try coord.nodeRefCount(trunk_node));
    try std.testing.expectEqual(@as(u64, 0), coord.stats().active_pins);
    try std.testing.expectError(error.NotPinned, coord.releasePin(agent_nodes[0]));
}

// =============================================================================
// Test 3: Pinned-Safe LRU Eviction + Bottom-Up Cascade + NVMe GLMRKV01 Demotion
// =============================================================================
test "Test 3: Pinned-Safe LRU Eviction + NVMe Demotion" {
    const allocator = std.testing.allocator;
    var coord = RadixPrefixCoordinator.init(allocator, .{
        .nvme_slab_bytes_per_tier = 128 * 1024 * 1024, // 128 MiB slab
        .nvme_bytes_per_block = 64 * 1024,
        .nvme_min_prefix_tokens = 2048,
    });
    defer coord.deinit();

    const ns = TierNamespace{
        .tier_commit_sha256 = commitDigest("glimmer-1.5-evict-test-8085"),
        .kv_dtype = @intFromEnum(KvDtype.fp16),
        .swa_window = 2048,
        .is_lossless = true,
    };
    const th = try coord.registerTier(ns);

    // Create shared trunk (2K = 64 blks) with 3 branches of 2K (64 blks each):
    //   Branch A (OLDEST, PINNED!)  - must NEVER be evicted
    //   Branch B (2nd oldest, unpinned) - evicts FIRST
    //   Branch C (newest, unpinned)     - evicts SECOND (then trunk becomes unpinned leaf!)
    const SEG_TOKS: usize = 2048;
    const SEG_BLKS: usize = SEG_TOKS / BLK_TOKENS; // 64
    const trunk_toks = try makeDeterministicTokens(allocator, SEG_TOKS, 0xAAA0);
    defer allocator.free(trunk_toks);

    var branches: [3][]i32 = undefined;
    for (0..3) |i| {
        branches[i] = try allocator.alloc(i32, SEG_TOKS * 2);
        @memcpy(branches[i][0..SEG_TOKS], trunk_toks);
        const suf = try makeDeterministicTokens(allocator, SEG_TOKS, 0xBBB0 + i);
        defer allocator.free(suf);
        @memcpy(branches[i][SEG_TOKS .. SEG_TOKS * 2], suf);
    }
    defer for (0..3) |i| allocator.free(branches[i]);

    const p0 = try makeSeqPhysBlocks(allocator, 10, SEG_BLKS * 2);
    defer allocator.free(p0);
    const node_a = try coord.insertOrSplit(th, branches[0], p0, true, 0);

    const p1 = try makeSeqPhysBlocks(allocator, 10 + SEG_BLKS * 2, SEG_BLKS * 2);
    defer allocator.free(p1);
    const node_b = try coord.insertOrSplit(th, branches[1], p1, true, 0);

    const p2 = try makeSeqPhysBlocks(allocator, 10 + SEG_BLKS * 4, SEG_BLKS * 2);
    defer allocator.free(p2);
    const node_c = try coord.insertOrSplit(th, branches[2], p2, true, 0);

    // Total resident VMM blocks: trunk(64) + A(64) + B(64) + C(64) = 256 blocks
    try std.testing.expectEqual(@as(u64, 256), coord.stats().resident_vmm_blocks);

    // Pin Branch A (oldest lru_tick) so it MUST be protected even under extreme pressure!
    var pin_a = try coord.matchLongestPrefix(th, branches[0]);
    defer pin_a.deinit(allocator);
    try std.testing.expectEqual(node_a, pin_a.node_id);

    // Touch C so B is strictly colder than C
    var touch_c = try coord.matchLongestPrefix(th, branches[2]);
    try coord.releasePin(touch_c.node_id);
    touch_c.deinit(allocator);

    // Phase 1: Pure LRU eviction requesting 64 blocks -> MUST evict B first (coldest unpinned leaf)
    var plan1 = try coord.evictLruToBudget(64, .free_only);
    defer plan1.deinit(allocator);
    try std.testing.expect(plan1.budget_satisfied);
    try std.testing.expectEqual(@as(u32, 64), plan1.freed_vmm_blocks);
    try std.testing.expectEqual(@as(usize, 64), plan1.blocks_to_free.items.len);
    try std.testing.expectEqual(@as(usize, 1), plan1.evicted_nodes.items.len);
    try std.testing.expectEqual(node_b, plan1.evicted_nodes.items[0]);
    try std.testing.expectEqual(@as(u64, 192), coord.stats().resident_vmm_blocks);
    try std.testing.expect(coord.nodeResidency(node_a) == .vmm_resident);
    try std.testing.expect(coord.nodeResidency(node_b) == null);

    // Phase 2: NVMe GLMRKV01 demotion under strict budget cap (cap = 128 blocks, excess = 64)
    // Branch A (64) + trunk (64) are PINNED -> ONLY Branch C (64) can be demoted to NVMe!
    var plan2 = try coord.enforceBlockBudget(128, .demote_to_nvme_if_eligible);
    defer plan2.deinit(allocator);
    try std.testing.expect(plan2.budget_satisfied);
    try std.testing.expectEqual(@as(u32, 64), plan2.demoted_blocks);
    try std.testing.expectEqual(@as(usize, 1), plan2.nvme_demotions.items.len);
    try std.testing.expectEqual(node_c, plan2.nvme_demotions.items[0].node_id);
    try std.testing.expectEqual(@as(u64, 128), coord.stats().resident_vmm_blocks);
    try std.testing.expectEqual(@as(u64, 64), coord.stats().nvme_spilled_blocks);
    try std.testing.expect(coord.nodeResidency(node_c) == .nvme_spilled);
    try std.testing.expect(plan2.nvme_demotions.items[0].nvme_slab_offset % NVME_ALIGN_BYTES == 0);

    // Matching demoted Branch C signals `needs_nvme_restore = true` and pins C against NVMe purge
    var match_c = try coord.matchLongestPrefix(th, branches[2]);
    defer match_c.deinit(allocator);
    try std.testing.expectEqual(@as(u32, SEG_TOKS * 2), match_c.matched_tokens);
    try std.testing.expect(match_c.needs_nvme_restore);
    try std.testing.expectEqual(@as(u32, SEG_BLKS), match_c.nvme_restore_blocks);
    try std.testing.expectEqual(plan2.nvme_demotions.items[0].nvme_slab_offset, match_c.nvme_slab_offset.?);

    // Attempting NVMe purge while C is pinned MUST NOT purge C!
    var purge_blocked = try coord.evictNvmeToBudget(1);
    defer purge_blocked.deinit(allocator);
    try std.testing.expect(!purge_blocked.budget_satisfied);
    try std.testing.expectEqual(@as(usize, 0), purge_blocked.purged_nodes.items.len);

    // Promote Branch C back from NVMe with verified keyed GLMRKV01 header
    const mac_key = try coord.tierMacKey(th);
    const wire_c = plan2.nvme_demotions.items[0].nvme_header.encode();
    const decoded_c = try GlmrKv01RecordHeader.decode(&wire_c, mac_key);
    try std.testing.expectEqual(@as(u64, SEG_BLKS) * 64 * 1024, decoded_c.payload_bytes);
    try std.testing.expectEqual(@as(usize, SEG_BLKS), plan2.nvme_demotions.items[0].blocks_to_free.items.len);
    // Tampered header MUST be rejected
    var bad_hdr = decoded_c;
    bad_hdr.swa_window = 4096;
    const restored_phys = try makeSeqPhysBlocks(allocator, 8000, SEG_BLKS);
    defer allocator.free(restored_phys);
    try std.testing.expectError(error.CorruptNvmeHeader, coord.promoteFromNvme(node_c, bad_hdr, restored_phys));

    // Valid header promotes C cleanly back to VMM-resident!
    try coord.promoteFromNvme(node_c, decoded_c, restored_phys);
    try std.testing.expect(coord.nodeResidency(node_c) == .vmm_resident);
    try std.testing.expectEqual(@as(u64, 0), coord.stats().nvme_spilled_blocks);
    try std.testing.expectEqual(@as(u64, 192), coord.stats().resident_vmm_blocks);
    try coord.releasePin(match_c.node_id);

    // Phase 3: Extreme pressure while Branch A is STILL pinned -> C evicts, but A + trunk survive!
    var plan3 = try coord.evictLruToBudget(256, .free_only);
    defer plan3.deinit(allocator);
    try std.testing.expect(!plan3.budget_satisfied); // Cannot evict pinned A + trunk!
    try std.testing.expectEqual(@as(u32, 64), plan3.freed_vmm_blocks);
    try std.testing.expectEqual(@as(u64, 128), coord.stats().resident_vmm_blocks);
    try std.testing.expect(coord.nodeResidency(node_a) == .vmm_resident);

    // Phase 4: Release Branch A -> bottom-up cascade evicts leaf A FIRST, then newly exposed trunk!
    try coord.releasePin(pin_a.node_id);
    var plan4 = try coord.evictLruToBudget(128, .free_only);
    defer plan4.deinit(allocator);
    try std.testing.expect(plan4.budget_satisfied);
    try std.testing.expectEqual(@as(u32, 128), plan4.freed_vmm_blocks);
    try std.testing.expectEqual(@as(usize, 2), plan4.evicted_nodes.items.len);
    try std.testing.expectEqual(node_a, plan4.evicted_nodes.items[0]); // Leaf evicted strictly BEFORE parent!
    try std.testing.expectEqual(@as(u64, 0), coord.stats().resident_vmm_blocks);
}

// =============================================================================
// Test 4: 4M-Token Linear Edge Compression + Spark ARM64 Latency Benchmark
// =============================================================================
test "Test 4: 4M-Token Linear Edge Compression + Latency Benchmark" {
    const base_alloc = std.testing.allocator;
    var counter = CountingAllocator{ .child = base_alloc };
    const counting_alloc = counter.allocator();

    // -------------------------------------------------------------------------
    // Part A: 4,194,304-Token (131,072-block) Single Compressed Linear Edge
    // -------------------------------------------------------------------------
    var coord_4m = RadixPrefixCoordinator.init(counting_alloc, .{});
    defer coord_4m.deinit();

    const ns_4m = TierNamespace{
        .tier_commit_sha256 = commitDigest("glimmer-1.5-4m-superluminal-bench"),
        .kv_dtype = @intFromEnum(KvDtype.nvfp4),
        .swa_window = 2048,
        .is_lossless = false,
    };
    const th_4m = try coord_4m.registerTier(ns_4m);

    const toks_4m = try makeDeterministicTokens(base_alloc, MAX_SEQ_TOKENS, 0x4000_0000);
    defer base_alloc.free(toks_4m);
    const phys_4m = try makeSeqPhysBlocks(base_alloc, 0, MAX_SEQ_BLOCKS);
    defer base_alloc.free(phys_4m);

    var timer = try std.time.Timer.start();
    const node_4m = try coord_4m.insertOrSplit(th_4m, toks_4m, phys_4m, true, 0x4444_8888);
    const insert_4m_ns = timer.read();

    // Strictly O(branching) nodes: 1 tier root + 1 compressed 4M edge = 2 nodes total!
    const st_4m = coord_4m.stats();
    try std.testing.expectEqual(@as(u32, 2), st_4m.live_nodes);
    try std.testing.expectEqual(@as(u64, MAX_SEQ_BLOCKS), st_4m.resident_vmm_blocks);

    const heap_4m_kb = @as(f64, @floatFromInt(counter.live_bytes)) / 1024.0;
    const struct_4m_kb = @as(f64, @floatFromInt(st_4m.structural_node_bytes)) / 1024.0;

    // Full 4M-token exact prefix match benchmark (zero-alloc path)
    const out_4m = try base_alloc.alloc(u32, MAX_SEQ_BLOCKS);
    defer base_alloc.free(out_4m);

    timer.reset();
    const match_4m = try coord_4m.matchLongestPrefixInto(th_4m, toks_4m, out_4m);
    const match_4m_ns = timer.read();

    try std.testing.expectEqual(MAX_SEQ_TOKENS, match_4m.matched_tokens);
    try std.testing.expectEqual(MAX_SEQ_TOKENS, match_4m.checkpoint_tokens);
    try std.testing.expectEqual(@as(u32, 0), match_4m.recompute_swa_tail_tokens);
    try std.testing.expectEqual(node_4m, match_4m.node_id);
    try std.testing.expectEqual(@as(u64, 0x4444_8888), match_4m.orbital_snapshot_id);
    try std.testing.expectEqual(@as(u32, 0), match_4m.matched_blocks[0]);
    try std.testing.expectEqual(MAX_SEQ_BLOCKS - 1, match_4m.matched_blocks[MAX_SEQ_BLOCKS - 1]);
    try coord_4m.releasePin(match_4m.node_id);

    // -------------------------------------------------------------------------
    // Part B: 1,000 Branching 64K-Token Lookups Latency Benchmark
    // -------------------------------------------------------------------------
    var counter_64k = CountingAllocator{ .child = base_alloc };
    var coord_64k = RadixPrefixCoordinator.init(counter_64k.allocator(), .{});
    defer coord_64k.deinit();

    const ns_64k = TierNamespace{
        .tier_commit_sha256 = commitDigest("glimmer-1.5-64k-branch-bench"),
        .kv_dtype = @intFromEnum(KvDtype.fp16),
        .swa_window = 2048,
        .is_lossless = true,
    };
    const th_64k = try coord_64k.registerTier(ns_64k);

    const N_BRANCHES: usize = 8;
    const SHARED_32K: usize = 32_768;
    const BRANCH_64K: usize = 65_536;
    const BLKS_64K: usize = BRANCH_64K / BLK_TOKENS; // 2,048

    const shared_32k = try makeDeterministicTokens(base_alloc, SHARED_32K, 0x6400);
    defer base_alloc.free(shared_32k);

    var queries: [N_BRANCHES][]i32 = undefined;
    var next_pid: u32 = 0;
    const tmp_phys = try base_alloc.alloc(u32, BLKS_64K);
    defer base_alloc.free(tmp_phys);

    for (0..N_BRANCHES) |b| {
        queries[b] = try base_alloc.alloc(i32, BRANCH_64K);
        @memcpy(queries[b][0..SHARED_32K], shared_32k);
        const suf = try makeDeterministicTokens(base_alloc, BRANCH_64K - SHARED_32K, 0x7000 + b);
        defer base_alloc.free(suf);
        @memcpy(queries[b][SHARED_32K..BRANCH_64K], suf);

        for (0..BLKS_64K) |i| {
            tmp_phys[i] = next_pid;
            next_pid += 1;
        }
        _ = try coord_64k.insertOrSplitEx(th_64k, queries[b], tmp_phys, .{
            .has_swa_ckpt = true,
            .has_dflash2_ckpt = true,
            .mark_periodic_swa_ckpts = true,
            .swa_ckpt_stride_blocks = 32,
        });
    }
    defer for (0..N_BRANCHES) |b| base_alloc.free(queries[b]);

    const out_64k = try base_alloc.alloc(u32, BLKS_64K);
    defer base_alloc.free(out_64k);

    const N_LOOKUPS: usize = 1000;
    var lat_ns: [N_LOOKUPS]u64 = undefined;

    // Warmup
    {
        const wm = try coord_64k.matchLongestPrefixInto(th_64k, queries[0], out_64k);
        try coord_64k.releasePin(wm.node_id);
    }

    var total_64k_ns: u64 = 0;
    for (0..N_LOOKUPS) |iter| {
        const q = queries[iter % N_BRANCHES];
        timer.reset();
        const m = try coord_64k.matchLongestPrefixInto(th_64k, q, out_64k);
        try coord_64k.releasePin(m.node_id);
        const elapsed = timer.read();
        lat_ns[iter] = elapsed;
        total_64k_ns += elapsed;
        try std.testing.expectEqual(@as(u32, BRANCH_64K), m.matched_tokens);
        try std.testing.expectEqual(@as(u32, BRANCH_64K), m.checkpoint_tokens);
    }

    std.mem.sort(u64, &lat_ns, {}, std.sort.asc(u64));
    const mean_64k_us = @as(f64, @floatFromInt(total_64k_ns)) / (@as(f64, @floatFromInt(N_LOOKUPS)) * 1000.0);
    const p50_64k_us = @as(f64, @floatFromInt(lat_ns[N_LOOKUPS / 2])) / 1000.0;
    const p99_64k_us = @as(f64, @floatFromInt(lat_ns[(N_LOOKUPS * 99) / 100])) / 1000.0;
    const insert_4m_us = @as(f64, @floatFromInt(insert_4m_ns)) / 1000.0;
    const match_4m_us = @as(f64, @floatFromInt(match_4m_ns)) / 1000.0;
    const heap_64k_kb = @as(f64, @floatFromInt(counter_64k.live_bytes)) / 1024.0;

    std.debug.print(
        "\n[BENCH glimmer_radix_prefix ({s})] 4M_nodes={d} 4M_struct_KB={d:.2} 4M_total_KB={d:.2} " ++
            "4M_insert_us={d:.1} 4M_match_us={d:.1} | 64K_8branch_KB={d:.2} " ++
            "64K_1000x_mean_us={d:.2} p50_us={d:.2} p99_us={d:.2}\n",
        .{
            @tagName(builtin.mode),
            st_4m.live_nodes,
            struct_4m_kb,
            heap_4m_kb,
            insert_4m_us,
            match_4m_us,
            heap_64k_kb,
            mean_64k_us,
            p50_64k_us,
            p99_64k_us,
        },
    );
}

// =============================================================================
// Test 5: Multi-Threaded Grace ARM64 Concurrency & Tier Isolation Stress Test
// =============================================================================
test "Test 5: Multi-Threaded Concurrency & Tier Isolation Stress" {
    const allocator = std.testing.allocator;
    var coord = RadixPrefixCoordinator.init(allocator, .{});
    defer coord.deinit();

    const ns85 = TierNamespace{
        .tier_commit_sha256 = commitDigest("mt-8085"),
        .kv_dtype = @intFromEnum(KvDtype.fp16),
        .swa_window = 2048,
        .is_lossless = true,
    };
    const ns86 = TierNamespace{
        .tier_commit_sha256 = commitDigest("mt-8086"),
        .kv_dtype = @intFromEnum(KvDtype.nvfp4),
        .swa_window = 2048,
        .is_lossless = false,
    };
    const th85 = try coord.registerTier(ns85);
    const th86 = try coord.registerTier(ns86);

    const PROMPT_TOKS: usize = 4096;
    const PROMPT_BLKS: usize = PROMPT_TOKS / BLK_TOKENS;
    const base = try makeDeterministicTokens(allocator, PROMPT_TOKS, 0xC0DE);
    defer allocator.free(base);

    const p85 = try makeSeqPhysBlocks(allocator, 1000, PROMPT_BLKS);
    defer allocator.free(p85);
    const p86 = try makeSeqPhysBlocks(allocator, 5000, PROMPT_BLKS);
    defer allocator.free(p86);

    const n85 = try coord.insertOrSplit(th85, base, p85, true, 0);
    const n86 = try coord.insertOrSplit(th86, base, p86, true, 0x9999);

    const WorkerCtx = struct {
        coord: *RadixPrefixCoordinator,
        th85: [32]u8,
        th86: [32]u8,
        base: []const i32,
        n85: NodeId,
        n86: NodeId,
        tid: usize,
        failed: std.atomic.Value(u32),
    };

    var ctxs: [8]WorkerCtx = undefined;
    var threads: [8]std.Thread = undefined;

    const workerFn = struct {
        fn run(ctx: *WorkerCtx) void {
            var scratch: [PROMPT_BLKS]u32 = undefined;
            for (0..250) |iter| {
                const use_86 = ((ctx.tid + iter) & 1) == 1;
                const th = if (use_86) ctx.th86 else ctx.th85;

                const m = ctx.coord.matchLongestPrefixInto(th, ctx.base, &scratch) catch {
                    _ = ctx.failed.fetchAdd(1, .monotonic);
                    return;
                };
                if (m.matched_tokens != PROMPT_TOKS) {
                    _ = ctx.failed.fetchAdd(1, .monotonic);
                    ctx.coord.releasePin(m.node_id) catch {};
                    return;
                }
                if (use_86) {
                    if (m.orbital_snapshot_id != 0x9999) {
                        _ = ctx.failed.fetchAdd(1, .monotonic);
                    }
                } else {
                    if (m.orbital_snapshot_id != 0) {
                        _ = ctx.failed.fetchAdd(1, .monotonic);
                    }
                }

                // Interleave O(1) branch forks under shared RwLock
                const target_n = if (use_86) ctx.n86 else ctx.n85;
                if (ctx.coord.forkBranch(target_n)) |f| {
                    if (use_86 and f.orbital_snapshot_id != 0x9999) {
                        _ = ctx.failed.fetchAdd(1, .monotonic);
                    }
                    if (!use_86 and f.orbital_snapshot_id != 0) {
                        _ = ctx.failed.fetchAdd(1, .monotonic);
                    }
                    ctx.coord.releaseFork(f) catch {
                        _ = ctx.failed.fetchAdd(1, .monotonic);
                    };
                } else |_| {
                    _ = ctx.failed.fetchAdd(1, .monotonic);
                }

                ctx.coord.releasePin(m.node_id) catch {
                    _ = ctx.failed.fetchAdd(1, .monotonic);
                    return;
                };

                // Periodic pinned-safe eviction attempts from writer threads
                if (ctx.tid == 0 and iter % 50 == 0) {
                    if (ctx.coord.evictLruToBudget(16, .free_only)) |ep| {
                        var plan = ep;
                        plan.deinit(ctx.coord.allocator);
                    } else |_| {
                        _ = ctx.failed.fetchAdd(1, .monotonic);
                    }
                }
            }
        }
    }.run;

    // Keep base nodes pinned during stress test so thread 0's eviction attempts
    // exercise pinned-safety concurrently with readers/forkers!
    const guard85 = try coord.forkBranch(n85);
    const guard86 = try coord.forkBranch(n86);

    for (0..8) |t| {
        ctxs[t] = .{
            .coord = &coord,
            .th85 = th85,
            .th86 = th86,
            .base = base,
            .n85 = n85,
            .n86 = n86,
            .tid = t,
            .failed = std.atomic.Value(u32).init(0),
        };
        threads[t] = try std.Thread.spawn(.{}, workerFn, .{&ctxs[t]});
    }
    for (0..8) |t| {
        threads[t].join();
        try std.testing.expectEqual(@as(u32, 0), ctxs[t].failed.load(.acquire));
    }

    try coord.releaseFork(guard85);
    try coord.releaseFork(guard86);

    try std.testing.expectEqual(@as(u64, 0), coord.stats().active_pins);
    try std.testing.expectEqual(@as(u32, 0), try coord.nodeRefCount(n85));
    try std.testing.expectEqual(@as(u32, 0), try coord.nodeRefCount(n86));
}

// =============================================================================
// Test 6: Active Mid-Edge Pin Across Splits + NVMe Split Refcount + Unaligned
// =============================================================================
test "Test 6: Active Mid-Edge Pin Across Double Split + Split-While-Spilled + Boundaries" {
    const allocator = std.testing.allocator;
    var coord = RadixPrefixCoordinator.init(allocator, .{
        .nvme_slab_bytes_per_tier = 64 * 1024 * 1024,
        .nvme_bytes_per_block = 64 * 1024,
        .nvme_min_prefix_tokens = 1024,
    });
    defer coord.deinit();

    const ns = TierNamespace{
        .tier_commit_sha256 = commitDigest("glimmer-1.5-edge-cases-8085"),
        .kv_dtype = @intFromEnum(KvDtype.fp16),
        .swa_window = 2048,
        .is_lossless = true,
    };
    const th = try coord.registerTier(ns);

    // Boundary checks: sub-block (<32 tokens) and unaligned token lengths
    const tiny = try makeDeterministicTokens(allocator, 31, 0x10);
    defer allocator.free(tiny);
    var m_tiny = try coord.matchLongestPrefix(th, tiny);
    defer m_tiny.deinit(allocator);
    try std.testing.expectEqual(@as(u32, 0), m_tiny.matched_tokens);
    try std.testing.expectError(error.PrefixShorterThanBlock, coord.insertOrSplit(th, tiny, &.{}, true, 0));

    // Insert 16K + 19 unaligned tokens -> indexes exact 512 full blocks (16,384 tokens)
    const FULL_BLKS: usize = 512;
    const base_unaligned = try makeDeterministicTokens(allocator, FULL_BLKS * BLK_TOKENS + 19, 0xA100);
    defer allocator.free(base_unaligned);
    const p_base = try makeSeqPhysBlocks(allocator, 0, FULL_BLKS);
    defer allocator.free(p_base);

    const node_e = try coord.insertOrSplitEx(th, base_unaligned, p_base, .{
        .has_swa_ckpt = true,
        .has_dflash2_ckpt = true,
        .mark_periodic_swa_ckpts = true,
        .swa_ckpt_stride_blocks = 32,
    });
    try std.testing.expectEqual(@as(u32, FULL_BLKS), node_e.total_blocks);

    // Agent 1 matches 8K (256 blocks) mid-edge of node_e and keeps it PINNED!
    const probe_8k = try allocator.alloc(i32, 256 * BLK_TOKENS + 11);
    defer allocator.free(probe_8k);
    @memcpy(probe_8k[0 .. 256 * BLK_TOKENS], base_unaligned[0 .. 256 * BLK_TOKENS]);
    for (256 * BLK_TOKENS..probe_8k.len) |i| probe_8k[i] = 77;

    var pin_mid = try coord.matchLongestPrefix(th, probe_8k);
    defer pin_mid.deinit(allocator);
    try std.testing.expectEqual(@as(u32, 256 * BLK_TOKENS), pin_mid.matched_tokens);
    try std.testing.expectEqual(@as(u32, 256 * BLK_TOKENS), pin_mid.checkpoint_tokens);
    try std.testing.expectEqual(node_e.node_id, pin_mid.node_id);

    // WHILE Agent 1 is pinned on node_e, force TWO splits: at 4K (128 blks) and at 8K (256 blks)!
    const div1 = try allocator.alloc(i32, 160 * BLK_TOKENS);
    defer allocator.free(div1);
    @memcpy(div1[0 .. 128 * BLK_TOKENS], base_unaligned[0 .. 128 * BLK_TOKENS]);
    const suf1 = try makeDeterministicTokens(allocator, 32 * BLK_TOKENS, 0xD1);
    defer allocator.free(suf1);
    @memcpy(div1[128 * BLK_TOKENS ..], suf1);
    const p_div1 = try makeSeqPhysBlocks(allocator, 1000, 160);
    defer allocator.free(p_div1);
    const ins1 = try coord.insertOrSplitEx(th, div1, p_div1, .{});
    try std.testing.expect(ins1.did_split);

    const div2 = try allocator.alloc(i32, 288 * BLK_TOKENS);
    defer allocator.free(div2);
    @memcpy(div2[0 .. 256 * BLK_TOKENS], base_unaligned[0 .. 256 * BLK_TOKENS]);
    const suf2 = try makeDeterministicTokens(allocator, 32 * BLK_TOKENS, 0xD2);
    defer allocator.free(suf2);
    @memcpy(div2[256 * BLK_TOKENS ..], suf2);
    const p_div2 = try makeSeqPhysBlocks(allocator, 2000, 288);
    defer allocator.free(p_div2);
    const ins2 = try coord.insertOrSplitEx(th, div2, p_div2, .{});
    try std.testing.expect(ins2.did_split);

    // Every ancestor of node_e MUST still have ref_count == 1 (protected from eviction!),
    // while unpinned leaves ins1 and ins2 CAN be evicted cleanly!
    const mid_8k = coord.nodes.items[node_e.node_id].parent;
    const mid_4k = coord.nodes.items[mid_8k].parent;
    try std.testing.expectEqual(@as(u32, 1), try coord.nodeRefCount(node_e.node_id));
    try std.testing.expectEqual(@as(u32, 1), try coord.nodeRefCount(mid_8k));
    try std.testing.expectEqual(@as(u32, 1), try coord.nodeRefCount(mid_4k));

    var ev = try coord.evictLruToBudget(64, .free_only);
    defer ev.deinit(allocator);
    try std.testing.expect(ev.budget_satisfied);
    try std.testing.expectEqual(@as(u32, 64), ev.freed_vmm_blocks); // ins1 (32) + ins2 (32)
    try std.testing.expect(coord.nodeResidency(node_e.node_id) == .vmm_resident);
    try std.testing.expect(coord.nodeResidency(mid_8k) == .vmm_resident);
    try std.testing.expect(coord.nodeResidency(mid_4k) == .vmm_resident);

    // Release Agent 1's pre-split pin -> entire split chain drops cleanly to 0!
    try coord.releasePin(pin_mid.node_id);
    try std.testing.expectEqual(@as(u32, 0), try coord.nodeRefCount(node_e.node_id));
    try std.testing.expectEqual(@as(u32, 0), try coord.nodeRefCount(mid_8k));
    try std.testing.expectEqual(@as(u32, 0), try coord.nodeRefCount(mid_4k));

    // Demote node_e (256 blocks: [8K..16K)) to NVMe, then split it mid-edge WHILE SPILLED!
    var dem = try coord.evictLruToBudget(256, .demote_to_nvme_if_eligible);
    defer dem.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), dem.nvme_demotions.items.len);
    try std.testing.expectEqual(node_e.node_id, dem.nvme_demotions.items[0].node_id);
    const spilled_hdr = dem.nvme_demotions.items[0].nvme_header;
    const nvme_used_before = coord.stats().nvme_used_bytes;
    try std.testing.expect(nvme_used_before > 0);

    // Split spilled node_e at 12K (128 blocks into node_e) by inserting a branch diverging at 12K
    const div3 = try allocator.alloc(i32, 416 * BLK_TOKENS);
    defer allocator.free(div3);
    @memcpy(div3[0 .. 384 * BLK_TOKENS], base_unaligned[0 .. 384 * BLK_TOKENS]);
    const suf3 = try makeDeterministicTokens(allocator, 32 * BLK_TOKENS, 0xD3);
    defer allocator.free(suf3);
    @memcpy(div3[384 * BLK_TOKENS ..], suf3);
    const p_div3 = try makeSeqPhysBlocks(allocator, 3000, 416);
    defer allocator.free(p_div3);
    const ins3 = try coord.insertOrSplitEx(th, div3, p_div3, .{});
    try std.testing.expect(ins3.did_split);

    const spilled_prefix = coord.nodes.items[node_e.node_id].parent;
    try std.testing.expect(coord.nodeResidency(spilled_prefix) == .nvme_spilled);
    try std.testing.expect(coord.nodeResidency(node_e.node_id) == .nvme_spilled);

    // Promote suffix half (node_e, 128 blks): extent still referenced by spilled_prefix (bytes still held!)
    const rest_suf = try makeSeqPhysBlocks(allocator, 4000, 128);
    defer allocator.free(rest_suf);
    try coord.promoteFromNvme(node_e.node_id, spilled_hdr, rest_suf);
    try std.testing.expectEqual(nvme_used_before, coord.stats().nvme_used_bytes);

    // Promote prefix half (spilled_prefix, 128 blks): extent refs hit 0 -> NVMe slab bytes reclaimed cleanly!
    const rest_pre = try makeSeqPhysBlocks(allocator, 4200, 128);
    defer allocator.free(rest_pre);
    try coord.promoteFromNvme(spilled_prefix, spilled_hdr, rest_pre);
    try std.testing.expectEqual(@as(u64, 0), coord.stats().nvme_used_bytes);
    try std.testing.expectEqual(@as(u64, 0), coord.stats().nvme_spilled_blocks);
}

// =============================================================================
// Test 7: Wave 5-HardenZig Security & Correctness Regression Suite (P0 & P1)
// =============================================================================
test "Test 7: PhysBlockTracker Split-Brain, CoW Demotion Separation, Atomic Split, GLMRKV01 MAC+Payload, Generation Guard" {
    const allocator = std.testing.allocator;

    // 7a. P0 Regression: PhysBlockTracker dense/sparse split-brain (:8086 -> :8085 alias)
    {
        var coord = RadixPrefixCoordinator.init(allocator, .{});
        defer coord.deinit();
        // Verify exact Glimmer 1.5 default geometry (13 Global NoPE layers = 119,808 B/block)
        try std.testing.expectEqual(@as(u64, 119_808), coord.config.nvme_bytes_per_block);

        const ns85 = TierNamespace{
            .tier_commit_sha256 = commitDigest("split-brain-8085"),
            .kv_dtype = @intFromEnum(KvDtype.fp16),
            .swa_window = 2048,
            .is_lossless = true,
        };
        const ns86 = TierNamespace{
            .tier_commit_sha256 = commitDigest("split-brain-8086"),
            .kv_dtype = @intFromEnum(KvDtype.nvfp4),
            .swa_window = 2048,
            .is_lossless = false,
        };
        const th85 = try coord.registerTier(ns85);
        const th86 = try coord.registerTier(ns86);

        // Step 1: Under :8086, insert phys_id = 300_000 while dense.len == 0 -> lands in `sparse`!
        const t_a = try makeDeterministicTokens(allocator, 32, 0x5B01);
        defer allocator.free(t_a);
        const p_sparse = [_]u32{300_000};
        _ = try coord.insertOrSplit(th86, t_a, &p_sparse, true, 11);
        try std.testing.expectEqual(@as(u32, 1), coord.phys_tracker.treeRefs(300_000));

        // Step 2: Pull dense.items.len past 37_857 under :8085, then expand dense past 300_001!
        const t_b = try makeDeterministicTokens(allocator, 32, 0x5B02);
        defer allocator.free(t_b);
        const p_pull = [_]u32{40_000};
        _ = try coord.insertOrSplit(th85, t_b, &p_pull, true, 0);

        const t_c = try makeDeterministicTokens(allocator, 32, 0x5B03);
        defer allocator.free(t_c);
        const p_expand = [_]u32{300_001};
        _ = try coord.insertOrSplit(th85, t_c, &p_expand, true, 0);
        try std.testing.expect(coord.phys_tracker.dense.items.len > 300_001);

        // Step 3: Attempting to insert phys_id = 300_000 under :8085 MUST be caught as CrossTierPhysicalBlockAlias!
        const t_d = try makeDeterministicTokens(allocator, 32, 0x5B04);
        defer allocator.free(t_d);
        try std.testing.expectError(
            error.CrossTierPhysicalBlockAlias,
            coord.insertOrSplit(th85, t_d, &p_sparse, true, 0),
        );
        try std.testing.expectEqual(@as(u32, 1), coord.phys_tracker.treeRefs(300_000));
        try std.testing.expectEqual(@as(u64, 3), coord.stats().resident_vmm_blocks);
    }

    // 7b. P1 Regression: Atomic insertOrSplitEx rollback on mid-edge CrossTierPhysicalBlockAlias
    {
        var coord = RadixPrefixCoordinator.init(allocator, .{});
        defer coord.deinit();
        const th85 = try coord.registerTier(.{
            .tier_commit_sha256 = commitDigest("atomic-8085"),
            .kv_dtype = @intFromEnum(KvDtype.fp16),
            .is_lossless = true,
        });
        const th86 = try coord.registerTier(.{
            .tier_commit_sha256 = commitDigest("atomic-8086"),
            .kv_dtype = @intFromEnum(KvDtype.nvfp4),
            .is_lossless = false,
        });

        const base = try makeDeterministicTokens(allocator, 128, 0xA701); // 4 blocks
        defer allocator.free(base);
        const p_base = [_]u32{ 10, 11, 12, 13 };
        _ = try coord.insertOrSplit(th85, base, &p_base, true, 0);

        // Reserve block 999 under :8086
        const other = try makeDeterministicTokens(allocator, 32, 0xA702);
        defer allocator.free(other);
        const p_86 = [_]u32{999};
        _ = try coord.insertOrSplit(th86, other, &p_86, true, 1);

        // Attempt diverging insert under :8085 sharing 2 blocks then colliding on block 999
        const div = try allocator.alloc(i32, 128);
        defer allocator.free(div);
        @memcpy(div[0..64], base[0..64]);
        for (64..128) |i| div[i] = @intCast(77_000 + i);
        const p_bad = [_]u32{ 10, 11, 999, 1000 };

        const splits_before = coord.stats().edge_splits;
        const nodes_before = coord.stats().live_nodes;
        try std.testing.expectError(
            error.CrossTierPhysicalBlockAlias,
            coord.insertOrSplit(th85, div, &p_bad, true, 0),
        );
        // Tree MUST remain completely unsplit!
        try std.testing.expectEqual(splits_before, coord.stats().edge_splits);
        try std.testing.expectEqual(nodes_before, coord.stats().live_nodes);
    }

    // 7c. P1 Regression: evictLruToBudget blocks_to_free separation for CoW shared blocks + Payload Digest + Coalescing
    {
        var coord = RadixPrefixCoordinator.init(allocator, .{
            .nvme_slab_bytes_per_tier = 16 * 1024 * 1024,
            .nvme_bytes_per_block = DEFAULT_NVME_BYTES_PER_BLOCK,
            .nvme_min_prefix_tokens = 64,
        });
        defer coord.deinit();
        const th = try coord.registerTier(.{
            .tier_commit_sha256 = commitDigest("cow-demote-8086"),
            .kv_dtype = @intFromEnum(KvDtype.nvfp4),
            .is_lossless = false,
        });
        const mac_key = try coord.tierMacKey(th);

        // Two distinct branches in the SAME tier sharing physical block ID 500 (CoW refcount = 2)
        const seq1 = try makeDeterministicTokens(allocator, 64, 0xC001); // 2 blocks
        defer allocator.free(seq1);
        const seq2 = try makeDeterministicTokens(allocator, 64, 0xC002); // 2 blocks
        defer allocator.free(seq2);
        const p1 = [_]u32{ 500, 501 };
        const p2 = [_]u32{ 500, 502 };
        const n1 = try coord.insertOrSplit(th, seq1, &p1, true, 0xAA01);
        const n2 = try coord.insertOrSplit(th, seq2, &p2, true, 0xAA02);
        // Pin n2 so ONLY n1 is demoted
        const f2 = try coord.forkBranch(n2);
        defer coord.releaseFork(f2) catch {};

        var plan = try coord.evictLruToBudget(1, .demote_all_cold);
        defer plan.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 1), plan.nvme_demotions.items.len);
        const cand = &plan.nvme_demotions.items[0];
        try std.testing.expectEqual(n1, cand.node_id);
        // `phys_block_ids` has both [500, 501] to persist to NVMe,
        // while `blocks_to_free` MUST ONLY contain [501] (NOT shared block 500!).
        try std.testing.expectEqualSlices(u32, &p1, cand.phys_block_ids);
        try std.testing.expectEqual(@as(usize, 1), cand.blocks_to_free.items.len);
        try std.testing.expectEqual(@as(u32, 501), cand.blocks_to_free.items[0]);
        try std.testing.expectEqual(@as(u64, 2 * DEFAULT_NVME_BYTES_PER_BLOCK), cand.nvme_header.payload_bytes);
        try std.testing.expect(cand.nvme_record_bytes > cand.nvme_header.payload_bytes);

        // Re-inserting on `.nvme_spilled` node n1 MUST NOT overwrite its orbital_snapshot_id!
        _ = try coord.insertOrSplit(th, seq1, &p1, false, 0xBBBB);
        try std.testing.expectEqual(@as(u64, 0xAA01), coord.nodes.items[n1].orbital_snapshot_id);

        // Seal header with KV payload digest and verify payload authentication on promoteFromNvmeWithPayload
        var sealed_hdr = cand.nvme_header;
        const payload = try allocator.alloc(u8, @intCast(sealed_hdr.payload_bytes));
        defer allocator.free(payload);
        @memset(payload, 0x5A);
        try sealed_hdr.sealWithPayload(payload, mac_key);

        const rest_p = [_]u32{ 600, 601 };
        // Calling promoteFromNvme (no payload) when HAS_PAYLOAD_DIGEST is set MUST fail closed!
        try std.testing.expectError(error.PayloadDigestMismatch, coord.promoteFromNvme(n1, sealed_hdr, &rest_p));

        // Flipping 1 byte in payload MUST fail with PayloadDigestMismatch!
        payload[123] ^= 1;
        try std.testing.expectError(
            error.PayloadDigestMismatch,
            coord.promoteFromNvmeWithPayload(n1, sealed_hdr, &rest_p, payload),
        );
        payload[123] ^= 1;

        // Valid payload succeeds and compacts slab cleanly back to 0!
        try coord.promoteFromNvmeWithPayload(n1, sealed_hdr, &rest_p, payload);
        try std.testing.expectEqual(@as(u64, 0), coord.stats().nvme_used_bytes);
        try std.testing.expectEqual(@as(u64, 0), coord.tiers.items[0].nvme_slab.next_offset);
        try std.testing.expectEqual(@as(usize, 0), coord.tiers.items[0].nvme_slab.free_extents.items.len);
    }

    // 7d. P1 Regression: Stale recycled NodeId generation guard & partial-edge fork zero-leak
    {
        var coord = RadixPrefixCoordinator.init(allocator, .{});
        defer coord.deinit();
        const th = try coord.registerTier(.{
            .tier_commit_sha256 = commitDigest("gen-partial-8086"),
            .kv_dtype = @intFromEnum(KvDtype.nvfp4),
            .is_lossless = false,
        });

        const seq_a = try makeDeterministicTokens(allocator, 2048, 0x9901); // 64 blocks
        defer allocator.free(seq_a);
        const p_a = try makeSeqPhysBlocks(allocator, 100, 64);
        defer allocator.free(p_a);
        const ins_a = try coord.insertOrSplitEx(th, seq_a, p_a, .{
            .has_swa_ckpt = true,
            .orbital_snap_id = 0xCAFE_1600,
        });

        // Partial-edge fork at 320 tokens (10 blocks) MUST NOT inherit ins_a's 2048-token orbital_snapshot_id!
        const partial_probe = try allocator.alloc(i32, 352);
        defer allocator.free(partial_probe);
        @memcpy(partial_probe[0..320], seq_a[0..320]);
        for (320..352) |i| partial_probe[i] = @intCast(88_000 + i);

        var m_partial = try coord.matchLongestPrefix(th, partial_probe);
        defer m_partial.deinit(allocator);
        try std.testing.expectEqual(@as(u32, 320), m_partial.matched_tokens);
        try std.testing.expectEqual(@as(u64, 0), m_partial.orbital_snapshot_id);

        const fork_partial = try coord.forkBranchVerified(
            m_partial.node_id,
            m_partial.node_generation,
            m_partial.matched_chain_hash,
            m_partial.matched_tokens,
        );
        try std.testing.expectEqual(@as(u32, 320), fork_partial.inherited_tokens);
        try std.testing.expectEqual(@as(u64, 0), fork_partial.orbital_snapshot_id);
        try coord.releaseFork(fork_partial);
        try coord.releasePinVerified(m_partial.node_id, m_partial.node_generation);

        // Evict ins_a and insert seq_b reusing the same NodeId -> old generation MUST fail with StaleNodeId!
        var ev = try coord.evictLruToBudget(64, .free_only);
        defer ev.deinit(allocator);
        const seq_b = try makeDeterministicTokens(allocator, 64, 0x9902);
        defer allocator.free(seq_b);
        const p_b = [_]u32{ 200, 201 };
        const ins_b = try coord.insertOrSplitEx(th, seq_b, &p_b, .{ .has_swa_ckpt = true });
        try std.testing.expectEqual(ins_a.node_id, ins_b.node_id);
        try std.testing.expect(ins_a.node_generation != ins_b.node_generation);
        try std.testing.expectError(
            error.StaleNodeId,
            coord.forkBranchVerified(ins_a.node_id, ins_a.node_generation, null, null),
        );
    }

    // 7e. P1 Regression: TierNvmeSlab adjacent free extent coalescing
    {
        var slab = TierNvmeSlab.init(commitDigest("coalesce-test"), 1024 * 1024, 4096);
        defer slab.deinit(allocator);
        const a = try slab.allocate(allocator, 1);
        const b = try slab.allocate(allocator, 1);
        const c = try slab.allocate(allocator, 1);
        // Free A, then C (compacts tail), then B (coalesces A+B and compacts tail -> next_offset == 0!)
        _ = slab.release(allocator, a.offset);
        _ = slab.release(allocator, c.offset);
        _ = slab.release(allocator, b.offset);
        try std.testing.expectEqual(@as(u64, 0), slab.used_bytes);
        try std.testing.expectEqual(@as(u64, 0), slab.next_offset);
        try std.testing.expectEqual(@as(usize, 0), slab.free_extents.items.len);
    }
}

// =============================================================================
// Test 8: :8085 Lossless Frequency + Token-Value Weighted Residency (alpha = 0)
// =============================================================================
test "Test 8: :8085 Frequency + Token-Value Weighted Residency protects reused prefixes over newer cold leaves" {
    const allocator = std.testing.allocator;

    const ns_8085 = TierNamespace{
        .tier_commit_sha256 = commitDigest("glimmer-1.5-residency-freq-8085"),
        .kv_dtype = @intFromEnum(KvDtype.nvfp4),
        .swa_window = 2048,
        .is_lossless = true,
    };

    const hot_toks = try makeDeterministicTokens(allocator, 2048, 0xA111); // 64 blks, shared system prefix
    defer allocator.free(hot_toks);
    const short_warm_toks = try makeDeterministicTokens(allocator, 256, 0xB222); // 8 blks, short prefix
    defer allocator.free(short_warm_toks);
    const cold_new_toks = try makeDeterministicTokens(allocator, 2048, 0xC333); // 64 blks, brand-new one-shot
    defer allocator.free(cold_new_toks);

    const p_hot = try makeSeqPhysBlocks(allocator, 1000, 64);
    defer allocator.free(p_hot);
    const p_short = try makeSeqPhysBlocks(allocator, 2000, 8);
    defer allocator.free(p_short);
    const p_cold = try makeSeqPhysBlocks(allocator, 3000, 64);
    defer allocator.free(p_cold);

    // 8a. Under default `.freq_value_sink`:
    //   - `hot` (2048 toks, hit 5x -> score ~ 55.0, OLDEST lru_tick)
    //   - `short_warm` (256 toks, hit 1x -> score ~ 8.0, MIDDLE lru_tick)
    //   - `cold_new` (2048 toks, hit 0x -> score = 0.0, NEWEST lru_tick)
    // Evicting 64 blocks MUST evict `cold_new` FIRST despite it having the newest lru_tick!
    {
        var coord = RadixPrefixCoordinator.init(allocator, .{ .residency_policy = .freq_value_sink });
        defer coord.deinit();
        const th = try coord.registerTier(ns_8085);

        const n_hot = try coord.insertOrSplit(th, hot_toks, p_hot, true, 0);
        for (0..5) |_| {
            var m = try coord.matchLongestPrefix(th, hot_toks);
            try coord.releasePin(m.node_id);
            m.deinit(allocator);
        }

        const n_short = try coord.insertOrSplit(th, short_warm_toks, p_short, true, 0);
        {
            var m = try coord.matchLongestPrefix(th, short_warm_toks);
            try coord.releasePin(m.node_id);
            m.deinit(allocator);
        }

        const n_cold = try coord.insertOrSplit(th, cold_new_toks, p_cold, true, 0);

        // Evict 64 blocks -> MUST pick `n_cold` (score 0.0) over older `n_hot` (55.0) and `n_short` (8.0)!
        var plan1 = try coord.evictLruToBudget(64, .free_only);
        defer plan1.deinit(allocator);
        try std.testing.expect(plan1.budget_satisfied);
        try std.testing.expectEqual(@as(usize, 1), plan1.evicted_nodes.items.len);
        try std.testing.expectEqual(n_cold, plan1.evicted_nodes.items[0]);
        try std.testing.expect(coord.nodeResidency(n_hot) == .vmm_resident);
        try std.testing.expect(coord.nodeResidency(n_short) == .vmm_resident);
        try std.testing.expect(coord.stats().freq_protected_evictions >= 1);

        // Evict 8 more blocks -> MUST pick `n_short` (score 8.0) over `n_hot` (score 55.0)!
        var plan2 = try coord.evictLruToBudget(8, .free_only);
        defer plan2.deinit(allocator);
        try std.testing.expect(plan2.budget_satisfied);
        try std.testing.expectEqual(n_short, plan2.evicted_nodes.items[0]);
        try std.testing.expect(coord.nodeResidency(n_hot) == .vmm_resident);
    }

    // 8b. Under explicit `.pure_lru` opt-out, oldest `n_hot` IS evicted first!
    {
        var coord_lru = RadixPrefixCoordinator.init(allocator, .{ .residency_policy = .pure_lru });
        defer coord_lru.deinit();
        const th = try coord_lru.registerTier(ns_8085);

        const n_hot = try coord_lru.insertOrSplit(th, hot_toks, p_hot, true, 0);
        for (0..5) |_| {
            var m = try coord_lru.matchLongestPrefix(th, hot_toks);
            try coord_lru.releasePin(m.node_id);
            m.deinit(allocator);
        }
        _ = try coord_lru.insertOrSplit(th, short_warm_toks, p_short, true, 0);
        const n_cold = try coord_lru.insertOrSplit(th, cold_new_toks, p_cold, true, 0);

        var plan_lru = try coord_lru.evictLruToBudget(64, .free_only);
        defer plan_lru.deinit(allocator);
        try std.testing.expectEqual(n_hot, plan_lru.evicted_nodes.items[0]);
        try std.testing.expect(coord_lru.nodeResidency(n_cold) == .vmm_resident);
    }
}
