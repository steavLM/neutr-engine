// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// disagg_handoff.zig — Disaggregated Prefill-Decode KV/GDN/QSA State Handoff
//                      (`POST /v1/internal/kv_export`,
//                       `POST /v1/internal/kv_import`,
//                       `GET  /v1/internal/kv_status`)
// =============================================================================
// Standalone Zig module implementing HTTP/1.1 wire handlers & streaming state
// serialization for Disaggregated Prefill-Decode between DGX Spark (CUDA SM121,
// 15K-25K tok/s prefill) and AMD Strix Halo (ROCm/HIP) over 10GbE LAN (~1.11 GiB/s)
// or private mesh.
//
// 100% Unified with Tier 5B (`nvme_prefix_cache.zig` + `strata_kv_checkpoint.cuh`):
//   * Exact `NTRPCK01` 4096-byte page-aligned binary header (CRC-64/XZ protected)
//   * Exact 256-bit BLAKE3 `ModelIdentity` fingerprint + `tokens_blake3` +
//     `payload_blake3` + `payload_xxh64` fail-closed integrity checks
//   * Exact `strata_kv_checkpoint.cuh` C-ABI contract:
//       - `strata_slot_prefix_state_bytes(handle, slot_id, kv_len)`
//       - `strata_slot_export_prefix_state(handle, slot_id, kv_len, out, cap)`
//       - `strata_slot_import_prefix_state(handle, slot_id, in, nbytes)`
//       - plus `strata_prefix_restore` / `strata_prefix_save` / `strata_prefix_free`
//   * Fail-closed `--admin-key-file` bearer authentication (403 if disabled, 401 if bad)
//   * Supports up to 4 GiB checkpoint streams (bypasses main.zig's 64 MiB JSON cap)
//
// Any blob exported via `POST /v1/internal/kv_export` is bit-for-bit identical to
// an `.ntrpck` NVMe checkpoint file produced by `nvme_prefix_cache.zig`!
// =============================================================================
const std = @import("std");
const nvme = @import("nvme_prefix_cache.zig");
const grammar_pda = @import("glimmer_grammar_pda.zig");

pub const MAGIC = nvme.MAGIC;
pub const FORMAT_VERSION = nvme.FORMAT_VERSION;
pub const HEADER_SIZE = nvme.HEADER_SIZE;
pub const PAGE_ALIGN = nvme.PAGE_ALIGN;
pub const PAYLOAD_MAGIC = [8]u8{ 'N', 'T', 'S', 'T', '0', '0', '0', '1' };
pub const DEFAULT_MAX_HANDOFF_BYTES: usize = 4 * 1024 * 1024 * 1024; // 4 GiB (>500K NVFP4 KV+GDN)

pub const PATH_KV_EXPORT = "/v1/internal/kv_export";
pub const PATH_KV_IMPORT = "/v1/internal/kv_import";
pub const PATH_KV_STATUS = "/v1/internal/kv_status";

pub const KvDtype = nvme.KvDtype;
pub const ModelIdentity = nvme.ModelIdentity;
pub const CheckpointHeader = nvme.CheckpointHeader;
pub const alignPage = nvme.alignPage;
pub const hashTokensBlake3 = nvme.hashTokensBlake3;
pub const hashPayloadDigests = nvme.hashPayloadDigests;

pub fn kvDtypeAsStr(dt: KvDtype) []const u8 {
    return switch (dt) {
        .fp32 => "fp32",
        .fp16 => "fp16",
        .fp8 => "fp8",
        .nvfp4 => "nvfp4",
    };
}

pub fn kvBytesPerHeadPerToken(dt: KvDtype, head_dim: usize) usize {
    return switch (dt) {
        // NVFP4 KV: K+V packed (hd/2 each) + E4M3 16-elem scales (hd/16 each) + FP32 tensor scale (4B each)
        .nvfp4 => head_dim + (head_dim / 8) + 8,
        // FP8 KV: K+V (hd each) + FP32 scale (4B each)
        .fp8 => head_dim * 2 + 8,
        // FP16 KV: K+V (2*hd each)
        .fp16 => head_dim * 4,
        // FP32 KV: K+V (4*hd each)
        .fp32 => head_dim * 8,
    };
}

pub const SizeEstimate = struct {
    fixed_bytes: u64,
    per_token_bytes: u64,
    tokens_padded_bytes: u64,
    total_bytes: u64,
};

/// Exact checkpoint byte estimate matching `strata_kv_checkpoint.cuh` + `NTRPCK01` framing.
pub fn estimateCheckpointBytes(id: *const ModelIdentity, kv_len: u32) SizeEstimate {
    const gdn_s_elem_bytes: u64 = if (id.kv_dtype == .fp32) 4 else 2; // BF16 on GPU, FP32 on CPU
    const gdn_s_bytes: u64 = @as(u64, id.n_gdn) *
        @as(u64, id.gdn_value_heads) *
        @as(u64, id.gdn_key_dim) *
        @as(u64, id.gdn_value_dim) * gdn_s_elem_bytes;
    const conv_dim: u64 = 2 * @as(u64, id.gdn_key_heads) * @as(u64, id.gdn_key_dim) +
        @as(u64, id.gdn_value_heads) * @as(u64, id.gdn_value_dim);
    const gdn_conv_bytes: u64 = @as(u64, id.n_gdn) * conv_dim *
        @as(u64, if (id.gdn_conv_kernel > 0) id.gdn_conv_kernel - 1 else 0) * 4;
    // PLE conv state: hc_count * hidden * (ple_conv_kernel-1=3) * ple_ngram_size * 4
    const ple_bytes: u64 = if (id.ple_layer_id >= 0 and id.ple_ngram_size > 0)
        @as(u64, id.hc_count) * @as(u64, id.hidden) * 3 * @as(u64, id.ple_ngram_size) * 4
    else
        0;
    const qsa_raw_bytes: u64 = if (id.has_qsa) @as(u64, id.n_full) * 4 * 128 * 2 else 0;
    const fixed_bytes: u64 = HEADER_SIZE + 192 + gdn_s_bytes + gdn_conv_bytes + ple_bytes + qsa_raw_bytes;

    const kv_layers: u64 = @as(u64, id.n_full) + @as(u64, if (id.has_mtp) 1 else 0);
    const kv_bpt: u64 = kv_layers * @as(u64, id.n_kv_heads) *
        @as(u64, kvBytesPerHeadPerToken(id.kv_dtype, id.head_dim));
    const qsa_bpt: u64 = if (id.has_qsa) @as(u64, id.n_full) * 64 else 0; // 128*u16 per 4-tok block = 64B/tok/layer
    const per_token_bytes: u64 = kv_bpt + qsa_bpt + 8; // +8B tok_hist + mtp_tok_hist inside NTST0001
    const tokens_padded_bytes: u64 = alignPage(@as(u64, kv_len) * 4);
    const total_bytes: u64 = fixed_bytes + tokens_padded_bytes + @as(u64, kv_len) * per_token_bytes;

    return .{
        .fixed_bytes = fixed_bytes,
        .per_token_bytes = per_token_bytes,
        .tokens_padded_bytes = tokens_padded_bytes,
        .total_bytes = total_bytes,
    };
}

// -----------------------------------------------------------------------------
// NTRPCK01 Wire Serialization / Verification (reusing nvme_prefix_cache.zig)
// -----------------------------------------------------------------------------

pub const WireError = error{
    HeaderTooShort,
    InvalidMagic,
    UnsupportedVersion,
    HeaderCrcMismatch,
    InvalidTokenLength,
    InvalidPayloadOffset,
    EmptyPayload,
    IncompatibleIdentity,
    ContextOverflow,
    PayloadSizeMismatch,
    TokensHashMismatch,
    PayloadHashMismatch,
    InvalidPayloadMagic,
    OutOfMemory,
};

pub const EnvelopeMeta = struct {
    yarn_tier: u16 = 1,
    loop_passes: u8 = 1,
    loop_cd_key: u16 = 0,
    vision_hash: [32]u8 = [_]u8{0} ** 32,
    has_vision: bool = false,
};

pub fn buildHeader(
    identity: *const ModelIdentity,
    fingerprint: *const [32]u8,
    tokens: []const i32,
    payload: []const u8,
    meta: EnvelopeMeta,
) CheckpointHeader {
    const tok_bytes: u64 = @as(u64, tokens.len) * 4;
    const payload_off: u64 = alignPage(@as(u64, HEADER_SIZE) + tok_bytes);
    const digests = hashPayloadDigests(payload);
    const now_ns: i64 = @intCast(std.time.nanoTimestamp());

    return .{
        .magic = MAGIC,
        .version = FORMAT_VERSION,
        .flags = identity.headerFlags(meta.has_vision),
        .model_fingerprint_hash = fingerprint.*,
        .kv_dtype = @intFromEnum(identity.kv_dtype),
        .has_qsa = @intFromBool(identity.has_qsa),
        .n_layers = identity.n_layers,
        .n_gdn = identity.n_gdn,
        .n_qsa = identity.n_qsa,
        .n_full = identity.n_full,
        .yarn_tier = meta.yarn_tier,
        .loop_passes = meta.loop_passes,
        .loop_cd_key = meta.loop_cd_key,
        .n_tokens = @intCast(tokens.len),
        .tokens_bytes = tok_bytes,
        .payload_offset = payload_off,
        .payload_bytes = @intCast(payload.len),
        .created_unix_ns = now_ns,
        .last_access_unix_ns = now_ns,
        .vision_hash = meta.vision_hash,
        .tokens_blake3 = hashTokensBlake3(tokens),
        .payload_blake3 = digests.blake3,
        .payload_xxh64 = digests.xxh64,
    };
}

pub fn totalEnvelopeBytes(n_tokens: usize, payload_len: usize) usize {
    const payload_off: usize = @intCast(alignPage(@as(u64, HEADER_SIZE) + @as(u64, n_tokens) * 4));
    return payload_off + payload_len;
}

/// Serializes an `NTRPCK01` checkpoint into a single contiguous buffer
/// (bit-for-bit identical to `.ntrpck` files written by `nvme_prefix_cache.zig`).
pub fn serializeEnvelope(
    allocator: std.mem.Allocator,
    identity: *const ModelIdentity,
    fingerprint: *const [32]u8,
    tokens: []const i32,
    payload: []const u8,
    meta: EnvelopeMeta,
) ![]u8 {
    const hdr = buildHeader(identity, fingerprint, tokens, payload, meta);
    const total: usize = @intCast(hdr.payload_offset + hdr.payload_bytes);
    const out = try allocator.alloc(u8, total);
    errdefer allocator.free(out);

    hdr.serialize(out[0..HEADER_SIZE]);
    var off: usize = HEADER_SIZE;
    for (tokens) |t| {
        std.mem.writeInt(i32, out[off..][0..4], t, .little);
        off += 4;
    }
    const payload_off: usize = @intCast(hdr.payload_offset);
    if (payload_off > off) {
        @memset(out[off..payload_off], 0);
    }
    if (payload.len > 0) {
        @memcpy(out[payload_off .. payload_off + payload.len], payload);
    }
    return out;
}

/// Streams an `NTRPCK01` checkpoint directly to `writer` without assembling an
/// extra copy of the multi-hundred-MiB state payload in host RAM.
pub fn writeEnvelopeStreaming(
    writer: anytype,
    identity: *const ModelIdentity,
    fingerprint: *const [32]u8,
    tokens: []const i32,
    payload: []const u8,
    meta: EnvelopeMeta,
) !CheckpointHeader {
    var hdr = buildHeader(identity, fingerprint, tokens, payload, meta);
    var hdr_buf: [HEADER_SIZE]u8 = undefined;
    hdr.serialize(&hdr_buf);
    hdr.header_crc64 = std.mem.readInt(u64, hdr_buf[232..240], .little);
    try writer.writeAll(&hdr_buf);

    var tbuf: [4096]u8 = undefined;
    var ti: usize = 0;
    while (ti < tokens.len) {
        var bpos: usize = 0;
        while (ti < tokens.len and bpos + 4 <= tbuf.len) : ({
            ti += 1;
            bpos += 4;
        }) {
            std.mem.writeInt(i32, tbuf[bpos..][0..4], tokens[ti], .little);
        }
        try writer.writeAll(tbuf[0..bpos]);
    }
    const tok_end: usize = HEADER_SIZE + tokens.len * 4;
    const payload_off: usize = @intCast(hdr.payload_offset);
    if (payload_off > tok_end) {
        const pad_len = payload_off - tok_end;
        @memset(tbuf[0..pad_len], 0);
        try writer.writeAll(tbuf[0..pad_len]);
    }
    if (payload.len > 0) {
        try writer.writeAll(payload);
    }
    return hdr;
}

pub const ParsedEnvelope = struct {
    header: CheckpointHeader,
    tokens: []i32,
    payload: []const u8, // borrowed slice into `raw`

    pub fn deinit(self: *ParsedEnvelope, allocator: std.mem.Allocator) void {
        allocator.free(self.tokens);
    }
};

/// Strictly validates an `NTRPCK01` wire buffer:
///   1. 4096B Header magic + version + CRC-64/XZ + page alignment
///   2. 256-bit `ModelIdentity` BLAKE3 fingerprint + kv_dtype + QSA + layer counts
///   3. `max_context` bounds
///   4. `tokens_blake3`, `payload_xxh64`, and `payload_blake3`
///   5. Optional `NTST0001` sub-header magic check
pub fn parseAndVerifyEnvelope(
    allocator: std.mem.Allocator,
    raw: []const u8,
    local_identity: *const ModelIdentity,
    local_fingerprint: *const [32]u8,
    max_context: u32,
    require_ntst_magic: bool,
) WireError!ParsedEnvelope {
    if (raw.len < HEADER_SIZE) return error.HeaderTooShort;
    const hdr = CheckpointHeader.deserializeAndVerify(raw[0..HEADER_SIZE]) catch |err| switch (err) {
        error.InvalidMagic => return error.InvalidMagic,
        error.UnsupportedVersion => return error.UnsupportedVersion,
        error.HeaderCrcMismatch => return error.HeaderCrcMismatch,
        error.InvalidTokenLength => return error.InvalidTokenLength,
        error.InvalidPayloadOffset => return error.InvalidPayloadOffset,
        error.EmptyPayload => return error.EmptyPayload,
    };

    if (!hdr.matchesIdentity(local_identity, local_fingerprint)) {
        return error.IncompatibleIdentity;
    }
    if (max_context > 0 and hdr.n_tokens > max_context) {
        return error.ContextOverflow;
    }
    const expected_total = hdr.payload_offset + hdr.payload_bytes;
    if (raw.len != expected_total) {
        return error.PayloadSizeMismatch;
    }

    const tok_bytes: usize = @intCast(hdr.tokens_bytes);
    const tok_slice = raw[HEADER_SIZE .. HEADER_SIZE + tok_bytes];
    const payload_off: usize = @intCast(hdr.payload_offset);
    const payload = raw[payload_off..];

    // Fast XXH64 reject before full BLAKE3-256 verification
    const xh = std.hash.XxHash64.hash(0x9E3779B97F4A7C15, payload);
    if (xh != hdr.payload_xxh64) return error.PayloadHashMismatch;

    var payload_b3: [32]u8 = undefined;
    std.crypto.hash.Blake3.hash(payload, &payload_b3, .{});
    if (!std.mem.eql(u8, &payload_b3, &hdr.payload_blake3)) return error.PayloadHashMismatch;

    const n_toks: usize = @intCast(hdr.n_tokens);
    const tokens = try allocator.alloc(i32, n_toks);
    errdefer allocator.free(tokens);
    for (0..n_toks) |i| {
        tokens[i] = std.mem.readInt(i32, tok_slice[i * 4 ..][0..4], .little);
    }
    const calc_tok_b3 = hashTokensBlake3(tokens);
    if (!std.mem.eql(u8, &calc_tok_b3, &hdr.tokens_blake3)) {
        allocator.free(tokens);
        return error.TokensHashMismatch;
    }

    if (require_ntst_magic) {
        if (payload.len < 8 or !std.mem.eql(u8, payload[0..8], &PAYLOAD_MAGIC)) {
            allocator.free(tokens);
            return error.InvalidPayloadMagic;
        }
    }

    return .{
        .header = hdr,
        .tokens = tokens,
        .payload = payload,
    };
}

// -----------------------------------------------------------------------------
// Exact C-ABI Contract (matching strata_kv_checkpoint.cuh + cabi.zig)
// -----------------------------------------------------------------------------

pub const PrefixHandoffCAbi = struct {
    /// Query exact serialized `NTST0001` byte size for slot `sid` (<0 = single-seq, >=0 = batch slot).
    strata_slot_prefix_state_bytes: ?*const fn (*anyopaque, i32, i32) callconv(.c) i64 = null,
    /// Export bit-exact `NTST0001` state blob from `sid` into `out_buf[0..cap]`. Returns bytes written or <0.
    strata_slot_export_prefix_state: ?*const fn (*anyopaque, i32, i32, [*]u8, i64) callconv(.c) i64 = null,
    /// Import bit-exact `NTST0001` state blob into `sid` (<0 = single-seq, >=0 = batch slot). Returns restored kv_len or <0.
    strata_slot_import_prefix_state: ?*const fn (*anyopaque, i32, [*]const u8, i64) callconv(.c) i32 = null,
    /// Existing core prefix snapshot C-ABI handles (used to bridge RAM PrefixCache <-> single-seq export/import).
    strata_prefix_restore: ?*const fn (*anyopaque, i32) callconv(.c) i32 = null,
    strata_prefix_save: ?*const fn (*anyopaque, i32) callconv(.c) i32 = null,
    strata_prefix_free: ?*const fn (*anyopaque, i32) callconv(.c) void = null,

    pub fn loadFromDynLib(lib: *std.DynLib) PrefixHandoffCAbi {
        return .{
            .strata_slot_prefix_state_bytes = lib.lookup(*const fn (*anyopaque, i32, i32) callconv(.c) i64, "strata_slot_prefix_state_bytes"),
            .strata_slot_export_prefix_state = lib.lookup(*const fn (*anyopaque, i32, i32, [*]u8, i64) callconv(.c) i64, "strata_slot_export_prefix_state"),
            .strata_slot_import_prefix_state = lib.lookup(*const fn (*anyopaque, i32, [*]const u8, i64) callconv(.c) i32, "strata_slot_import_prefix_state"),
            .strata_prefix_restore = lib.lookup(*const fn (*anyopaque, i32) callconv(.c) i32, "strata_prefix_restore"),
            .strata_prefix_save = lib.lookup(*const fn (*anyopaque, i32) callconv(.c) i32, "strata_prefix_save"),
            .strata_prefix_free = lib.lookup(*const fn (*anyopaque, i32) callconv(.c) void, "strata_prefix_free"),
        };
    }

    pub fn canExport(self: PrefixHandoffCAbi) bool {
        return self.strata_slot_prefix_state_bytes != null and self.strata_slot_export_prefix_state != null;
    }

    pub fn canImport(self: PrefixHandoffCAbi) bool {
        return self.strata_slot_import_prefix_state != null;
    }
};

// -----------------------------------------------------------------------------
// Engine Adapter & Thread-Safe Stats
// -----------------------------------------------------------------------------

pub const ExportSelection = struct {
    snap_id: i32 = 0, // >0: export specific RAM PrefixCache snapshot
    slot_id: i32 = -1, // >=0: export live GPU batch slot directly (or -1 for single-seq)
    kv_len: u32 = 0, // explicit kv_len when exporting live slot
    tokens: ?[]const i32 = null, // exact token sequence lookup in PrefixCache
    latest: bool = false, // pick latest matching PrefixCache snapshot
    expected_kv_len: u32 = 0, // optional preferred length filter
    min_kv_len: u32 = 0, // optional lower bound
};

pub const ResolvedSnapshot = struct {
    snap_id: i32 = 0, // >0 if resolved from PrefixCache (restore to single-seq -1 before export)
    slot_id: i32 = -1, // >=0 if exporting directly from a live batch slot
    kv_len: u32 = 0,
    meta: EnvelopeMeta = .{},
    tokens: []i32, // owned by caller's allocator

    pub fn deinit(self: *ResolvedSnapshot, allocator: std.mem.Allocator) void {
        allocator.free(self.tokens);
    }
};

pub const RegisterImportArgs = struct {
    snap_id: i32,
    tokens: []const i32,
    kv_len: u32,
    meta: EnvelopeMeta,
};

/// Decoupled engine adapter so `disagg_handoff.zig` stays standalone-testable
/// and wires cleanly into `NeuTRServingEngine` without touching `engine.zig`.
pub const HandoffEngineAdapter = struct {
    ctx: *anyopaque,
    eng_handle: *anyopaque,
    cabi: PrefixHandoffCAbi,
    identity: ModelIdentity,
    fingerprint: [32]u8,
    max_context: u32 = 4194304,
    max_handoff_bytes: usize = DEFAULT_MAX_HANDOFF_BYTES,
    require_ntst_magic: bool = true,

    /// Optional serialization lock callback (when exporting/importing through single-seq `-1`
    /// while a scheduler thread exists, acquire/release engine's GPU state lock).
    lockGpuFn: ?*const fn (ctx: *anyopaque) void = null,
    unlockGpuFn: ?*const fn (ctx: *anyopaque) void = null,

    /// Resolve a `PrefixCache` entry or live slot into `(snap_id/slot_id, kv_len, tokens, meta)`.
    resolveSnapshotFn: *const fn (
        ctx: *anyopaque,
        allocator: std.mem.Allocator,
        sel: ExportSelection,
    ) anyerror!?ResolvedSnapshot,

    /// Register imported `snap_id` + `tokens` into `PrefixCache` (or attach to target slot).
    registerImportedFn: *const fn (
        ctx: *anyopaque,
        args: RegisterImportArgs,
    ) anyerror!bool,
};

pub const HandoffStats = struct {
    mu: std.Thread.Mutex = .{},
    exports_ok: u64 = 0,
    exports_err: u64 = 0,
    imports_ok: u64 = 0,
    imports_err: u64 = 0,
    export_bytes_total: u64 = 0,
    import_bytes_total: u64 = 0,
    export_ns_total: u64 = 0,
    import_ns_total: u64 = 0,
    last_export_mib_s: f64 = 0.0,
    last_import_mib_s: f64 = 0.0,

    pub const Snapshot = struct {
        exports_ok: u64,
        exports_err: u64,
        imports_ok: u64,
        imports_err: u64,
        export_bytes_total: u64,
        import_bytes_total: u64,
        avg_export_mib_s: f64,
        avg_import_mib_s: f64,
        last_export_mib_s: f64,
        last_import_mib_s: f64,
    };

    pub fn recordExport(self: *HandoffStats, bytes: u64, elapsed_ns: u64) f64 {
        const mib_s = computeMiBs(bytes, elapsed_ns);
        self.mu.lock();
        defer self.mu.unlock();
        self.exports_ok += 1;
        self.export_bytes_total += bytes;
        self.export_ns_total += elapsed_ns;
        self.last_export_mib_s = mib_s;
        return mib_s;
    }

    pub fn recordExportErr(self: *HandoffStats) void {
        self.mu.lock();
        defer self.mu.unlock();
        self.exports_err += 1;
    }

    pub fn recordImport(self: *HandoffStats, bytes: u64, elapsed_ns: u64) f64 {
        const mib_s = computeMiBs(bytes, elapsed_ns);
        self.mu.lock();
        defer self.mu.unlock();
        self.imports_ok += 1;
        self.import_bytes_total += bytes;
        self.import_ns_total += elapsed_ns;
        self.last_import_mib_s = mib_s;
        return mib_s;
    }

    pub fn recordImportErr(self: *HandoffStats) void {
        self.mu.lock();
        defer self.mu.unlock();
        self.imports_err += 1;
    }

    pub fn snapshot(self: *HandoffStats) Snapshot {
        self.mu.lock();
        defer self.mu.unlock();
        return .{
            .exports_ok = self.exports_ok,
            .exports_err = self.exports_err,
            .imports_ok = self.imports_ok,
            .imports_err = self.imports_err,
            .export_bytes_total = self.export_bytes_total,
            .import_bytes_total = self.import_bytes_total,
            .avg_export_mib_s = computeMiBs(self.export_bytes_total, self.export_ns_total),
            .avg_import_mib_s = computeMiBs(self.import_bytes_total, self.import_ns_total),
            .last_export_mib_s = self.last_export_mib_s,
            .last_import_mib_s = self.last_import_mib_s,
        };
    }
};

fn computeMiBs(bytes: u64, elapsed_ns: u64) f64 {
    if (bytes == 0 or elapsed_ns == 0) return 0.0;
    const mib = @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0);
    const sec = @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000_000.0;
    return mib / sec;
}

// -----------------------------------------------------------------------------
// Constant-Time Fail-Closed Admin Auth (identical to main.zig verifyAdminAuth)
// -----------------------------------------------------------------------------

pub const AdminAuthResult = enum {
    ok,
    disabled,
    unauthorized,
};

fn ctEqual(a: []const u8, b: []const u8) bool {
    var diff: usize = a.len ^ b.len;
    const n = @min(a.len, b.len);
    for (0..n) |i| diff |= @as(usize, a[i] ^ b[i]);
    return diff == 0;
}

pub fn verifyAdminAuth(auth_header: ?[]const u8, admin_keys: []const []const u8) AdminAuthResult {
    if (admin_keys.len == 0) return .disabled;
    const hdr = auth_header orelse return .unauthorized;
    if (!std.mem.startsWith(u8, hdr, "Bearer ")) return .unauthorized;
    const token = std.mem.trim(u8, hdr[7..], " \t\r");
    if (token.len == 0) return .unauthorized;
    var ok = false;
    for (admin_keys) |k| {
        if (ctEqual(token, k)) ok = true;
    }
    return if (ok) .ok else .unauthorized;
}

// -----------------------------------------------------------------------------
// HTTP/1.1 Wire Handlers
// -----------------------------------------------------------------------------

pub fn isDisaggPath(path: []const u8) bool {
    return std.mem.eql(u8, path, PATH_KV_EXPORT) or
        std.mem.eql(u8, path, PATH_KV_IMPORT) or
        std.mem.eql(u8, path, PATH_KV_STATUS);
}

fn statusText(code: u16) []const u8 {
    return switch (code) {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        else => "Error",
    };
}

fn sendJson(writer: anytype, status: u16, body: []const u8, extra_headers: []const u8) !void {
    try writer.print(
        "HTTP/1.1 {d} {s}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {d}\r\nConnection: close\r\n{s}\r\n",
        .{ status, statusText(status), body.len, extra_headers },
    );
    try writer.writeAll(body);
}

fn sendErrorJson(allocator: std.mem.Allocator, writer: anytype, status: u16, msg: []const u8, err_type: []const u8) !void {
    var buf = std.ArrayList(u8).init(allocator);
    defer buf.deinit();
    const w = buf.writer();
    try w.writeAll("{\"error\":{\"message\":");
    try std.json.stringify(msg, .{}, w);
    try w.writeAll(",\"type\":");
    try std.json.stringify(err_type, .{}, w);
    try w.print(",\"code\":{d}", .{status});
    try w.writeAll("}}");
    try sendJson(writer, status, buf.items, "");
}

fn checkAdminOrReply(
    allocator: std.mem.Allocator,
    writer: anytype,
    auth_header: ?[]const u8,
    admin_keys: []const []const u8,
) bool {
    switch (verifyAdminAuth(auth_header, admin_keys)) {
        .ok => return true,
        .disabled => {
            sendErrorJson(
                allocator,
                writer,
                403,
                "Disaggregated KV handoff endpoints disabled: start server with --admin-key-file",
                "permission_error",
            ) catch {};
            return false;
        },
        .unauthorized => {
            sendErrorJson(
                allocator,
                writer,
                401,
                "Invalid or missing admin bearer API key",
                "authentication_error",
            ) catch {};
            return false;
        },
    }
}

fn readExactBody(
    allocator: std.mem.Allocator,
    reader: anytype,
    body_pref: []const u8,
    content_len: usize,
    max_bytes: usize,
) ![]u8 {
    if (content_len == 0) return error.EmptyBody;
    if (content_len > max_bytes) return error.BodyTooLarge;

    const buf = try allocator.alloc(u8, content_len);
    errdefer allocator.free(buf);

    const have = @min(body_pref.len, content_len);
    if (have > 0) @memcpy(buf[0..have], body_pref[0..have]);
    var off: usize = have;
    while (off < content_len) {
        const n = try reader.read(buf[off..content_len]);
        if (n == 0) return error.UnexpectedEof;
        off += n;
    }
    return buf;
}

pub const HttpReqInfo = struct {
    method: []const u8,
    path: []const u8,
    auth_header: ?[]const u8,
    content_len: usize,
    expect_continue: bool = false,
    body_pref: []const u8 = "",
    target_slot_id: i32 = -1, // optional X-Strata-Target-Slot header (-1 = single-seq -> PrefixCache)
};

/// Single-call router hook for `main.zig` (place BEFORE the 64 MiB JSON body limit!).
/// Returns `true` if the path matched a disaggregated handoff route.
pub fn tryHandleDisaggRoute(
    allocator: std.mem.Allocator,
    req: HttpReqInfo,
    reader: anytype,
    writer: anytype,
    admin_keys: []const []const u8,
    adapter: *const HandoffEngineAdapter,
    stats: *HandoffStats,
) bool {
    if (!isDisaggPath(req.path)) return false;

    if (std.mem.eql(u8, req.path, PATH_KV_STATUS)) {
        if (!std.mem.eql(u8, req.method, "GET")) {
            sendErrorJson(allocator, writer, 405, "Method not allowed (expected GET)", "invalid_request_error") catch {};
            return true;
        }
        handleKvStatus(allocator, req.auth_header, admin_keys, adapter, stats, writer);
        return true;
    }

    if (!std.mem.eql(u8, req.method, "POST")) {
        sendErrorJson(allocator, writer, 405, "Method not allowed (expected POST)", "invalid_request_error") catch {};
        return true;
    }

    if (std.mem.eql(u8, req.path, PATH_KV_EXPORT)) {
        handleKvExport(allocator, req, reader, writer, admin_keys, adapter, stats);
        return true;
    }
    if (std.mem.eql(u8, req.path, PATH_KV_IMPORT)) {
        handleKvImport(allocator, req, reader, writer, admin_keys, adapter, stats);
        return true;
    }
    return false;
}

/// `GET /v1/internal/kv_status` — admin-gated live disaggregated handoff capabilities & stats.
pub fn handleKvStatus(
    allocator: std.mem.Allocator,
    auth_header: ?[]const u8,
    admin_keys: []const []const u8,
    adapter: *const HandoffEngineAdapter,
    stats: *HandoffStats,
    writer: anytype,
) void {
    if (!checkAdminOrReply(allocator, writer, auth_header, admin_keys)) return;
    const s = stats.snapshot();
    const est_10k = estimateCheckpointBytes(&adapter.identity, 10_000);
    const est_100k = estimateCheckpointBytes(&adapter.identity, 100_000);
    const fp_hex = std.fmt.bytesToHex(adapter.fingerprint, .lower);

    var buf = std.ArrayList(u8).init(allocator);
    defer buf.deinit();
    const w = buf.writer();
    w.print(
        "{{\"status\":\"ok\",\"format\":\"NTRPCK01\",\"header_size\":{d},\"version\":{d}," ++
            "\"export_supported\":{s},\"import_supported\":{s}," ++
            "\"kv_dtype\":\"{s}\",\"model_fingerprint\":\"{s}\",\"max_context\":{d},\"max_handoff_bytes\":{d}," ++
            "\"geometry\":{{\"n_layers\":{d},\"n_gdn\":{d},\"n_full\":{d},\"n_qsa\":{d},\"n_kv_heads\":{d},\"head_dim\":{d}," ++
            "\"gdn_value_heads\":{d},\"gdn_key_dim\":{d},\"gdn_value_dim\":{d},\"has_mtp\":{s},\"has_qsa\":{s}}},",
        .{
            HEADER_SIZE,
            FORMAT_VERSION,
            if (adapter.cabi.canExport()) "true" else "false",
            if (adapter.cabi.canImport()) "true" else "false",
            kvDtypeAsStr(adapter.identity.kv_dtype),
            &fp_hex,
            adapter.max_context,
            adapter.max_handoff_bytes,
            adapter.identity.n_layers,
            adapter.identity.n_gdn,
            adapter.identity.n_full,
            adapter.identity.n_qsa,
            adapter.identity.n_kv_heads,
            adapter.identity.head_dim,
            adapter.identity.gdn_value_heads,
            adapter.identity.gdn_key_dim,
            adapter.identity.gdn_value_dim,
            if (adapter.identity.has_mtp) "true" else "false",
            if (adapter.identity.has_qsa) "true" else "false",
        },
    ) catch return;
    w.print(
        "\"est_mib\":{{\"fixed\":{d:.2},\"per_1k_tok\":{d:.2},\"ctx_10k\":{d:.2},\"ctx_100k\":{d:.2}}}," ++
            "\"stats\":{{\"exports_ok\":{d},\"exports_err\":{d},\"imports_ok\":{d},\"imports_err\":{d}," ++
            "\"export_bytes_total\":{d},\"import_bytes_total\":{d},\"avg_export_mib_s\":{d:.2},\"avg_import_mib_s\":{d:.2}," ++
            "\"last_export_mib_s\":{d:.2},\"last_import_mib_s\":{d:.2}}}}}",
        .{
            @as(f64, @floatFromInt(est_10k.fixed_bytes)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(est_10k.per_token_bytes * 1000)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(est_10k.total_bytes)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(est_100k.total_bytes)) / (1024.0 * 1024.0),
            s.exports_ok,
            s.exports_err,
            s.imports_ok,
            s.imports_err,
            s.export_bytes_total,
            s.import_bytes_total,
            s.avg_export_mib_s,
            s.avg_import_mib_s,
            s.last_export_mib_s,
            s.last_import_mib_s,
        },
    ) catch return;
    sendJson(writer, 200, buf.items, "") catch {};
}

/// `POST /v1/internal/kv_export`
/// Request body (JSON, max 16 MiB):
///   `{"snap_id": 7}` OR `{"slot_id": 0, "kv_len": 16384}` OR `{"tokens": [...]}` OR `{"latest": true, "expected_kv_len": 16384}`
/// Response: `200 OK`, `Content-Type: application/octet-stream`, raw 4096B-aligned `NTRPCK01` checkpoint blob.
pub fn handleKvExport(
    allocator: std.mem.Allocator,
    req: HttpReqInfo,
    reader: anytype,
    writer: anytype,
    admin_keys: []const []const u8,
    adapter: *const HandoffEngineAdapter,
    stats: *HandoffStats,
) void {
    if (!checkAdminOrReply(allocator, writer, req.auth_header, admin_keys)) return;

    if (!adapter.cabi.canExport()) {
        sendErrorJson(
            allocator,
            writer,
            501,
            "KV export unavailable: C-ABI symbols strata_slot_prefix_state_bytes/strata_slot_export_prefix_state not exported by loaded GPU library",
            "not_implemented_error",
        ) catch {};
        return;
    }

    if (req.expect_continue and req.body_pref.len < req.content_len) {
        writer.writeAll("HTTP/1.1 100 Continue\r\n\r\n") catch return;
    }

    const max_json_req: usize = 16 * 1024 * 1024;
    const body = readExactBody(allocator, reader, req.body_pref, req.content_len, max_json_req) catch |err| {
        stats.recordExportErr();
        const code: u16 = if (err == error.BodyTooLarge) 413 else 400;
        sendErrorJson(allocator, writer, code, "Invalid or oversized kv_export JSON request body", "invalid_request_error") catch {};
        return;
    };
    defer allocator.free(body);

    if (!grammar_pda.validateJsonNestingDepth(body, 64)) {
        stats.recordExportErr();
        sendErrorJson(allocator, writer, 400, "JSON nesting depth exceeds maximum allowed limit in kv_export", "invalid_request_error") catch {};
        return;
    }

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{}) catch {
        stats.recordExportErr();
        sendErrorJson(allocator, writer, 400, "Invalid JSON body in kv_export", "invalid_request_error") catch {};
        return;
    };
    defer parsed.deinit();

    if (parsed.value != .object) {
        stats.recordExportErr();
        sendErrorJson(allocator, writer, 400, "kv_export body must be a JSON object", "invalid_request_error") catch {};
        return;
    }
    const obj = parsed.value.object;

    var sel: ExportSelection = .{};
    var owned_req_toks: ?[]i32 = null;
    defer if (owned_req_toks) |t| allocator.free(t);

    if (obj.get("snap_id")) |v| {
        if (v == .integer and v.integer > 0) sel.snap_id = @intCast(v.integer);
    }
    if (obj.get("slot_id")) |v| {
        if (v == .integer and v.integer >= 0) sel.slot_id = @intCast(v.integer);
    }
    if (obj.get("kv_len")) |v| {
        if (v == .integer and v.integer > 0) sel.kv_len = @intCast(v.integer);
    }
    if (obj.get("latest")) |v| {
        if (v == .bool) sel.latest = v.bool;
    }
    if (obj.get("expected_kv_len")) |v| {
        if (v == .integer and v.integer > 0) sel.expected_kv_len = @intCast(v.integer);
    }
    if (obj.get("min_kv_len")) |v| {
        if (v == .integer and v.integer > 0) sel.min_kv_len = @intCast(v.integer);
    }
    if (obj.get("tokens")) |v| {
        if (v == .array and v.array.items.len > 0) {
            const toks = allocator.alloc(i32, v.array.items.len) catch {
                stats.recordExportErr();
                sendErrorJson(allocator, writer, 500, "Out of memory allocating token query", "server_error") catch {};
                return;
            };
            for (v.array.items, 0..) |el, idx| {
                if (el != .integer) {
                    allocator.free(toks);
                    stats.recordExportErr();
                    sendErrorJson(allocator, writer, 400, "tokens array must contain integers", "invalid_request_error") catch {};
                    return;
                }
                toks[idx] = @intCast(el.integer);
            }
            owned_req_toks = toks;
            sel.tokens = toks;
        }
    }

    if (sel.snap_id <= 0 and sel.slot_id < 0 and sel.tokens == null and !sel.latest) {
        stats.recordExportErr();
        sendErrorJson(allocator, writer, 400, "kv_export requires snap_id, slot_id, tokens, or latest=true", "invalid_request_error") catch {};
        return;
    }

    const t0 = std.time.nanoTimestamp();

    var resolved = (adapter.resolveSnapshotFn(adapter.ctx, allocator, sel) catch {
        stats.recordExportErr();
        sendErrorJson(allocator, writer, 500, "Failed to query prefix cache for kv_export", "server_error") catch {};
        return;
    }) orelse {
        stats.recordExportErr();
        sendErrorJson(allocator, writer, 404, "No matching prefix snapshot found for kv_export", "not_found_error") catch {};
        return;
    };
    defer resolved.deinit(allocator);

    if (resolved.tokens.len == 0 or resolved.kv_len == 0) {
        stats.recordExportErr();
        sendErrorJson(allocator, writer, 404, "Resolved prefix snapshot has empty tokens/kv_len", "not_found_error") catch {};
        return;
    }

    const bytes_fn = adapter.cabi.strata_slot_prefix_state_bytes.?;
    const export_fn = adapter.cabi.strata_slot_export_prefix_state.?;

    if (adapter.lockGpuFn) |lk| lk(adapter.ctx);
    var gpu_locked = (adapter.lockGpuFn != null);
    defer if (gpu_locked) {
        if (adapter.unlockGpuFn) |ul| ul(adapter.ctx);
    };

    var export_sid: i32 = resolved.slot_id;
    if (export_sid < 0 and resolved.snap_id > 0) {
        // Restore cached host-RAM PrefixSnapshot into single-seq (-1) before C-ABI export
        const restore_fn = adapter.cabi.strata_prefix_restore orelse {
            stats.recordExportErr();
            sendErrorJson(allocator, writer, 501, "strata_prefix_restore unavailable for snap_id export", "not_implemented_error") catch {};
            return;
        };
        if (restore_fn(adapter.eng_handle, resolved.snap_id) < 0) {
            stats.recordExportErr();
            sendErrorJson(allocator, writer, 404, "strata_prefix_restore failed for requested snap_id", "not_found_error") catch {};
            return;
        }
        export_sid = -1;
    }

    const raw_sz = bytes_fn(adapter.eng_handle, export_sid, @intCast(resolved.kv_len));
    if (raw_sz <= 0) {
        stats.recordExportErr();
        sendErrorJson(allocator, writer, 404, "strata_slot_prefix_state_bytes returned empty/error", "not_found_error") catch {};
        return;
    }
    const payload_cap: usize = @intCast(raw_sz);
    const est_wire = totalEnvelopeBytes(resolved.tokens.len, payload_cap);
    if (est_wire > adapter.max_handoff_bytes) {
        stats.recordExportErr();
        sendErrorJson(allocator, writer, 413, "Exported KV checkpoint exceeds max_handoff_bytes", "invalid_request_error") catch {};
        return;
    }

    const payload_buf = allocator.alloc(u8, payload_cap) catch {
        stats.recordExportErr();
        sendErrorJson(allocator, writer, 500, "Out of memory allocating export buffer", "server_error") catch {};
        return;
    };
    defer allocator.free(payload_buf);

    const written = export_fn(adapter.eng_handle, export_sid, @intCast(resolved.kv_len), payload_buf.ptr, @intCast(payload_cap));

    // Release GPU serialization lock BEFORE streaming bytes over the network!
    if (gpu_locked) {
        if (adapter.unlockGpuFn) |ul| ul(adapter.ctx);
        gpu_locked = false;
    }

    if (written <= 0 or @as(usize, @intCast(written)) > payload_cap) {
        stats.recordExportErr();
        sendErrorJson(allocator, writer, 500, "strata_slot_export_prefix_state failed", "server_error") catch {};
        return;
    }
    const actual_payload = payload_buf[0..@intCast(written)];
    const actual_wire_len = totalEnvelopeBytes(resolved.tokens.len, actual_payload.len);

    const t_prep_ns: u64 = @intCast(@max(@as(i128, 1), std.time.nanoTimestamp() - t0));
    const prep_ms: f64 = @as(f64, @floatFromInt(t_prep_ns)) / 1_000_000.0;

    writer.print(
        "HTTP/1.1 200 OK\r\n" ++
            "Content-Type: application/octet-stream\r\n" ++
            "Content-Length: {d}\r\n" ++
            "Connection: close\r\n" ++
            "X-Strata-Format: NTRPCK01\r\n" ++
            "X-Strata-Snap-Id: {d}\r\n" ++
            "X-Strata-Slot-Id: {d}\r\n" ++
            "X-Strata-Kv-Len: {d}\r\n" ++
            "X-Strata-Tok-Count: {d}\r\n" ++
            "X-Strata-Kv-Dtype: {s}\r\n" ++
            "X-Strata-Payload-Bytes: {d}\r\n" ++
            "X-Strata-Export-Prep-Ms: {d:.2}\r\n\r\n",
        .{
            actual_wire_len,
            resolved.snap_id,
            export_sid,
            resolved.kv_len,
            resolved.tokens.len,
            kvDtypeAsStr(adapter.identity.kv_dtype),
            actual_payload.len,
            prep_ms,
        },
    ) catch {
        stats.recordExportErr();
        return;
    };

    _ = writeEnvelopeStreaming(
        writer,
        &adapter.identity,
        &adapter.fingerprint,
        resolved.tokens,
        actual_payload,
        resolved.meta,
    ) catch {
        stats.recordExportErr();
        return;
    };

    const total_ns: u64 = @intCast(@max(@as(i128, 1), std.time.nanoTimestamp() - t0));
    _ = stats.recordExport(@intCast(actual_wire_len), total_ns);
}

/// `POST /v1/internal/kv_import`
/// Request body (`application/octet-stream`, up to `max_handoff_bytes`, default 4 GiB):
///   Raw 4096B-aligned `NTRPCK01` checkpoint blob produced by `POST /v1/internal/kv_export`
///   or `nvme_prefix_cache.zig`.
/// Response: `200 OK` JSON summary with restored `kv_len`, `snap_id`, and `cache_registered`.
pub fn handleKvImport(
    allocator: std.mem.Allocator,
    req: HttpReqInfo,
    reader: anytype,
    writer: anytype,
    admin_keys: []const []const u8,
    adapter: *const HandoffEngineAdapter,
    stats: *HandoffStats,
) void {
    if (!checkAdminOrReply(allocator, writer, req.auth_header, admin_keys)) return;

    if (!adapter.cabi.canImport()) {
        sendErrorJson(
            allocator,
            writer,
            501,
            "KV import unavailable: C-ABI symbol strata_slot_import_prefix_state not exported by loaded GPU library",
            "not_implemented_error",
        ) catch {};
        return;
    }

    if (req.content_len < HEADER_SIZE) {
        stats.recordImportErr();
        sendErrorJson(allocator, writer, 400, "kv_import body smaller than 4096-byte NTRPCK01 header", "invalid_request_error") catch {};
        return;
    }
    if (req.content_len > adapter.max_handoff_bytes) {
        stats.recordImportErr();
        sendErrorJson(allocator, writer, 413, "kv_import body exceeds max_handoff_bytes", "invalid_request_error") catch {};
        return;
    }

    if (req.expect_continue and req.body_pref.len < req.content_len) {
        writer.writeAll("HTTP/1.1 100 Continue\r\n\r\n") catch return;
    }

    const t0 = std.time.nanoTimestamp();

    const raw = readExactBody(allocator, reader, req.body_pref, req.content_len, adapter.max_handoff_bytes) catch |err| {
        stats.recordImportErr();
        const code: u16 = if (err == error.BodyTooLarge) 413 else 400;
        sendErrorJson(allocator, writer, code, "Incomplete or invalid kv_import binary stream", "invalid_request_error") catch {};
        return;
    };
    defer allocator.free(raw);

    var env = parseAndVerifyEnvelope(
        allocator,
        raw,
        &adapter.identity,
        &adapter.fingerprint,
        adapter.max_context,
        adapter.require_ntst_magic,
    ) catch |err| {
        stats.recordImportErr();
        switch (err) {
            error.IncompatibleIdentity => sendErrorJson(
                allocator,
                writer,
                409,
                "Incompatible model fingerprint, KV dtype, QSA, or layer geometry for NTRPCK01 import",
                "conflict_error",
            ) catch {},
            else => sendErrorJson(
                allocator,
                writer,
                400,
                "Invalid or corrupt NTRPCK01 checkpoint envelope (CRC-64/BLAKE3/XXH64/NTST0001 check failed)",
                "invalid_request_error",
            ) catch {},
        }
        return;
    };
    defer env.deinit(allocator);

    const import_fn = adapter.cabi.strata_slot_import_prefix_state.?;
    const target_sid = req.target_slot_id;

    if (adapter.lockGpuFn) |lk| lk(adapter.ctx);
    var gpu_locked = (adapter.lockGpuFn != null);
    defer if (gpu_locked) {
        if (adapter.unlockGpuFn) |ul| ul(adapter.ctx);
    };

    const restored_kv_len = import_fn(adapter.eng_handle, target_sid, env.payload.ptr, @intCast(env.payload.len));
    if (restored_kv_len <= 0) {
        stats.recordImportErr();
        sendErrorJson(allocator, writer, 500, "strata_slot_import_prefix_state rejected NTST0001 payload", "server_error") catch {};
        return;
    }

    var new_snap_id: i32 = 0;
    if (target_sid < 0) {
        if (adapter.cabi.strata_prefix_save) |save_fn| {
            new_snap_id = save_fn(adapter.eng_handle, restored_kv_len);
            if (new_snap_id <= 0) {
                stats.recordImportErr();
                sendErrorJson(allocator, writer, 500, "strata_prefix_save failed after kv_import", "server_error") catch {};
                return;
            }
        }
    }

    if (gpu_locked) {
        if (adapter.unlockGpuFn) |ul| ul(adapter.ctx);
        gpu_locked = false;
    }

    const cache_registered = adapter.registerImportedFn(adapter.ctx, .{
        .snap_id = new_snap_id,
        .tokens = env.tokens,
        .kv_len = @intCast(restored_kv_len),
        .meta = .{
            .yarn_tier = env.header.yarn_tier,
            .loop_passes = env.header.loop_passes,
            .loop_cd_key = env.header.loop_cd_key,
            .vision_hash = env.header.vision_hash,
            .has_vision = (env.header.flags & nvme.HEADER_FLAG_HAS_VISION) != 0,
        },
    }) catch {
        if (new_snap_id > 0) {
            if (adapter.cabi.strata_prefix_free) |free_fn| {
                free_fn(adapter.eng_handle, new_snap_id);
            }
        }
        stats.recordImportErr();
        sendErrorJson(allocator, writer, 500, "Failed to register imported snapshot into PrefixCache", "server_error") catch {};
        return;
    };

    const total_ns: u64 = @intCast(@max(@as(i128, 1), std.time.nanoTimestamp() - t0));
    const import_ms: f64 = @as(f64, @floatFromInt(total_ns)) / 1_000_000.0;
    const mib_s = stats.recordImport(@intCast(raw.len), total_ns);

    var resp = std.ArrayList(u8).init(allocator);
    defer resp.deinit();
    resp.writer().print(
        "{{\"status\":\"ok\",\"format\":\"NTRPCK01\",\"snap_id\":{d},\"slot_id\":{d},\"kv_len\":{d},\"tok_count\":{d}," ++
            "\"kv_dtype\":\"{s}\",\"payload_bytes\":{d},\"total_bytes\":{d}," ++
            "\"cache_registered\":{s},\"import_ms\":{d:.2},\"throughput_mib_s\":{d:.2}}}",
        .{
            new_snap_id,
            target_sid,
            restored_kv_len,
            env.tokens.len,
            kvDtypeAsStr(adapter.identity.kv_dtype),
            env.payload.len,
            raw.len,
            if (cache_registered) "true" else "false",
            import_ms,
            mib_s,
        },
    ) catch return;
    sendJson(writer, 200, resp.items, "") catch {};
}

// =============================================================================
// Unit & End-to-End Wire Round-Trip Tests (`zig test zig/src/disagg_handoff.zig`)
// =============================================================================

fn makeTestQwen4Identity(kv_dtype: KvDtype) ModelIdentity {
    return .{
        .n_layers = 40,
        .n_gdn = 30,
        .n_full = 10,
        .n_qsa = 10,
        .hidden = 2048,
        .vocab = 248320,
        .hc_count = 4,
        .hc_lowrank = 256,
        .n_heads = 16,
        .n_kv_heads = 2,
        .head_dim = 256,
        .rotary_dim = 64,
        .gdn_key_heads = 16,
        .gdn_value_heads = 32,
        .gdn_key_dim = 128,
        .gdn_value_dim = 128,
        .gdn_conv_kernel = 4,
        .n_experts = 256,
        .n_experts_used = 8,
        .moe_inter = 512,
        .shexp_inter = 512,
        .ple_layer_id = 0,
        .ple_ngram_size = 3,
        .ple_n_heads = 24,
        .ple_head_dim = 64,
        .has_mtp = true,
        .has_dflash2 = true,
        .has_qsa = true,
        .kv_dtype = kv_dtype,
        .is_neutr = true,
        .moe_mode_tag = 0,
        .model_salt = "qwen4-35b-a3b-neutr",
    };
}

const MockEngine = struct {
    allocator: std.mem.Allocator,
    next_id: i32 = 10,
    snaps: std.AutoHashMap(i32, []u8),
    toks_by_snap: std.AutoHashMap(i32, []i32),
    active_single_blob: ?[]u8 = null,
    active_single_kv_len: i32 = 0,
    latest_snap_id: i32 = 0,
    registered_count: usize = 0,
    last_registered_snap: i32 = 0,

    fn init(allocator: std.mem.Allocator) MockEngine {
        return .{
            .allocator = allocator,
            .snaps = std.AutoHashMap(i32, []u8).init(allocator),
            .toks_by_snap = std.AutoHashMap(i32, []i32).init(allocator),
        };
    }

    fn deinit(self: *MockEngine) void {
        if (self.active_single_blob) |b| self.allocator.free(b);
        var it1 = self.snaps.valueIterator();
        while (it1.next()) |v| self.allocator.free(v.*);
        self.snaps.deinit();
        var it2 = self.toks_by_snap.valueIterator();
        while (it2.next()) |v| self.allocator.free(v.*);
        self.toks_by_snap.deinit();
    }

    fn seed(self: *MockEngine, tokens: []const i32, payload: []const u8) !i32 {
        const id = self.next_id;
        self.next_id += 1;
        const p_dup = try self.allocator.dupe(u8, payload);
        errdefer self.allocator.free(p_dup);
        const t_dup = try self.allocator.dupe(i32, tokens);
        errdefer self.allocator.free(t_dup);
        try self.snaps.put(id, p_dup);
        try self.toks_by_snap.put(id, t_dup);
        self.latest_snap_id = id;
        return id;
    }

    fn cPrefixRestore(eng: *anyopaque, snap_id: i32) callconv(.c) i32 {
        const self: *MockEngine = @ptrCast(@alignCast(eng));
        const blob = self.snaps.get(snap_id) orelse return -1;
        const toks = self.toks_by_snap.get(snap_id) orelse return -1;
        if (self.active_single_blob) |old| self.allocator.free(old);
        self.active_single_blob = self.allocator.dupe(u8, blob) catch return -2;
        self.active_single_kv_len = @intCast(toks.len);
        return self.active_single_kv_len;
    }

    fn cPrefixSave(eng: *anyopaque, kv_len: i32) callconv(.c) i32 {
        const self: *MockEngine = @ptrCast(@alignCast(eng));
        const blob = self.active_single_blob orelse return -1;
        if (kv_len <= 0) return -2;
        const dup = self.allocator.dupe(u8, blob) catch return -3;
        const id = self.next_id;
        self.next_id += 1;
        self.snaps.put(id, dup) catch {
            self.allocator.free(dup);
            return -4;
        };
        return id;
    }

    fn cPrefixFree(eng: *anyopaque, snap_id: i32) callconv(.c) void {
        const self: *MockEngine = @ptrCast(@alignCast(eng));
        if (self.snaps.fetchRemove(snap_id)) |kv| {
            self.allocator.free(kv.value);
        }
    }

    fn cSlotStateBytes(eng: *anyopaque, _: i32, kv_len: i32) callconv(.c) i64 {
        const self: *MockEngine = @ptrCast(@alignCast(eng));
        const blob = self.active_single_blob orelse return -1;
        if (kv_len <= 0) return -2;
        return @intCast(blob.len);
    }

    fn cSlotExport(eng: *anyopaque, _: i32, kv_len: i32, out_buf: [*]u8, cap: i64) callconv(.c) i64 {
        const self: *MockEngine = @ptrCast(@alignCast(eng));
        const blob = self.active_single_blob orelse return -1;
        if (kv_len <= 0 or cap < @as(i64, @intCast(blob.len))) return -2;
        @memcpy(out_buf[0..blob.len], blob);
        return @intCast(blob.len);
    }

    fn cSlotImport(eng: *anyopaque, _: i32, in_buf: [*]const u8, nbytes: i64) callconv(.c) i32 {
        const self: *MockEngine = @ptrCast(@alignCast(eng));
        if (nbytes < 20) return -1;
        const slice = in_buf[0..@intCast(nbytes)];
        if (!std.mem.eql(u8, slice[0..8], &PAYLOAD_MAGIC)) return -2;
        const kv_len = std.mem.readInt(i32, slice[16..20], .little);
        if (kv_len <= 0) return -3;
        if (self.active_single_blob) |old| self.allocator.free(old);
        self.active_single_blob = self.allocator.dupe(u8, slice) catch return -4;
        self.active_single_kv_len = kv_len;
        return kv_len;
    }

    fn resolveSnap(ctx: *anyopaque, allocator: std.mem.Allocator, sel: ExportSelection) anyerror!?ResolvedSnapshot {
        const self: *MockEngine = @ptrCast(@alignCast(ctx));
        var chosen: i32 = 0;
        if (sel.snap_id > 0) {
            if (self.toks_by_snap.contains(sel.snap_id)) chosen = sel.snap_id;
        } else if (sel.tokens) |qtoks| {
            var it = self.toks_by_snap.iterator();
            while (it.next()) |e| {
                if (std.mem.eql(i32, e.value_ptr.*, qtoks)) {
                    chosen = e.key_ptr.*;
                    break;
                }
            }
        } else if (sel.latest) {
            chosen = self.latest_snap_id;
        }
        if (chosen <= 0) return null;
        const toks = self.toks_by_snap.get(chosen) orelse return null;
        if (sel.min_kv_len > 0 and toks.len < sel.min_kv_len) return null;
        return .{
            .snap_id = chosen,
            .slot_id = -1,
            .kv_len = @intCast(toks.len),
            .meta = .{ .yarn_tier = 1, .loop_passes = 1 },
            .tokens = try allocator.dupe(i32, toks),
        };
    }

    fn registerImport(ctx: *anyopaque, args: RegisterImportArgs) anyerror!bool {
        const self: *MockEngine = @ptrCast(@alignCast(ctx));
        const t_dup = try self.allocator.dupe(i32, args.tokens);
        try self.toks_by_snap.put(args.snap_id, t_dup);
        self.latest_snap_id = args.snap_id;
        self.registered_count += 1;
        self.last_registered_snap = args.snap_id;
        return true;
    }

    fn makeAdapter(self: *MockEngine, id: ModelIdentity) HandoffEngineAdapter {
        return .{
            .ctx = self,
            .eng_handle = self,
            .cabi = .{
                .strata_slot_prefix_state_bytes = cSlotStateBytes,
                .strata_slot_export_prefix_state = cSlotExport,
                .strata_slot_import_prefix_state = cSlotImport,
                .strata_prefix_restore = cPrefixRestore,
                .strata_prefix_save = cPrefixSave,
                .strata_prefix_free = cPrefixFree,
            },
            .identity = id,
            .fingerprint = id.fingerprintHash(),
            .resolveSnapshotFn = resolveSnap,
            .registerImportedFn = registerImport,
        };
    }
};

fn makeMockNtstPayload(allocator: std.mem.Allocator, kv_len: i32, total_len: usize) ![]u8 {
    const buf = try allocator.alloc(u8, total_len);
    for (buf, 0..) |*b, idx| b.* = @truncate((idx * 37 + 13) & 0xFF);
    @memcpy(buf[0..8], &PAYLOAD_MAGIC);
    std.mem.writeInt(u32, buf[8..12], 1, .little); // version
    std.mem.writeInt(u32, buf[12..16], 3, .little); // kv_dtype = nvfp4
    std.mem.writeInt(i32, buf[16..20], kv_len, .little);
    return buf;
}

test "NTRPCK01 4096B header round-trip matches nvme_prefix_cache.zig" {
    const alloc = std.testing.allocator;
    const id = makeTestQwen4Identity(.nvfp4);
    const fp = id.fingerprintHash();
    const toks = [_]i32{ 101, 202, 303, 404 };
    const payload = try makeMockNtstPayload(alloc, 4, 256);
    defer alloc.free(payload);

    const env = try serializeEnvelope(alloc, &id, &fp, &toks, payload, .{ .yarn_tier = 1, .loop_passes = 1 });
    defer alloc.free(env);

    // 4096B header + 4096B page-aligned tokens + 256B payload = 8448B
    try std.testing.expectEqual(@as(usize, 8448), env.len);
    try std.testing.expectEqualSlices(u8, "NTRPCK01", env[0..8]);

    var parsed = try parseAndVerifyEnvelope(alloc, env, &id, &fp, 4194304, true);
    defer parsed.deinit(alloc);
    try std.testing.expectEqual(@as(u64, 4), parsed.header.n_tokens);
    try std.testing.expectEqual(@as(u64, 8192), parsed.header.payload_offset);
    try std.testing.expectEqualSlices(i32, &toks, parsed.tokens);
    try std.testing.expectEqualSlices(u8, payload, parsed.payload);

    // Bit flip in header -> CRC-64/XZ mismatch
    var bad_hdr = try alloc.dupe(u8, env);
    defer alloc.free(bad_hdr);
    bad_hdr[60] ^= 0x01;
    try std.testing.expectError(error.HeaderCrcMismatch, parseAndVerifyEnvelope(alloc, bad_hdr, &id, &fp, 4194304, true));

    // Bit flip in payload -> XXH64/BLAKE3 mismatch
    var bad_pay = try alloc.dupe(u8, env);
    defer alloc.free(bad_pay);
    bad_pay[bad_pay.len - 1] ^= 0x40;
    try std.testing.expectError(error.PayloadHashMismatch, parseAndVerifyEnvelope(alloc, bad_pay, &id, &fp, 4194304, true));
}

test "Qwen4-35B-A3B NVFP4 KV + 30L GDN S + QSA checkpoint size estimates" {
    const id = makeTestQwen4Identity(.nvfp4);
    const e10k = estimateCheckpointBytes(&id, 10_000);
    const e100k = estimateCheckpointBytes(&id, 100_000);
    const e200k = estimateCheckpointBytes(&id, 200_000);

    const fixed_mib = @as(f64, @floatFromInt(e10k.fixed_bytes)) / (1024.0 * 1024.0);
    try std.testing.expect(fixed_mib > 33.0 and fixed_mib < 33.2);
    try std.testing.expectEqual(@as(u64, 7160), e10k.per_token_bytes);
    const m10 = @as(f64, @floatFromInt(e10k.total_bytes)) / (1024.0 * 1024.0);
    const m100 = @as(f64, @floatFromInt(e100k.total_bytes)) / (1024.0 * 1024.0);
    const m200 = @as(f64, @floatFromInt(e200k.total_bytes)) / (1024.0 * 1024.0);
    try std.testing.expect(m10 > 101.0 and m10 < 102.0);
    try std.testing.expect(m100 > 715.5 and m100 < 717.0);
    try std.testing.expect(m200 > 1398.5 and m200 < 1400.5);
}

test "Fail-closed admin auth & cross-box ModelIdentity mismatch rejection" {
    const keys = [_][]const u8{"example-test-admin-key"};
    try std.testing.expectEqual(AdminAuthResult.disabled, verifyAdminAuth("Bearer example-test-admin-key", &.{}));
    try std.testing.expectEqual(AdminAuthResult.unauthorized, verifyAdminAuth(null, &keys));
    try std.testing.expectEqual(AdminAuthResult.unauthorized, verifyAdminAuth("Bearer wrong-key", &keys));
    try std.testing.expectEqual(AdminAuthResult.ok, verifyAdminAuth("Bearer example-test-admin-key", &keys));
}

test "End-to-end HTTP wire round-trip: Spark kv_export -> NTRPCK01 -> Strix kv_import" {
    const alloc = std.testing.allocator;
    const id = makeTestQwen4Identity(.nvfp4);

    var spark = MockEngine.init(alloc);
    defer spark.deinit();
    var strix = MockEngine.init(alloc);
    defer strix.deinit();

    const prompt_toks = [_]i32{ 151644, 8948, 198, 2610, 525, 264, 10950, 17847 };
    const fake_state = try makeMockNtstPayload(alloc, @intCast(prompt_toks.len), 2048);
    defer alloc.free(fake_state);
    const snap_id = try spark.seed(&prompt_toks, fake_state);

    const spark_adapter = spark.makeAdapter(id);
    const strix_adapter = strix.makeAdapter(id);
    var spark_stats: HandoffStats = .{};
    var strix_stats: HandoffStats = .{};
    const admin_keys = [_][]const u8{"admin-handoff-token"};

    // 1. Export from Spark via HTTP POST /v1/internal/kv_export
    const req_json = try std.fmt.allocPrint(alloc, "{{\"snap_id\":{d}}}", .{snap_id});
    defer alloc.free(req_json);

    var req_stream = std.io.fixedBufferStream(req_json);
    var exp_resp = std.ArrayList(u8).init(alloc);
    defer exp_resp.deinit();

    const handled_exp = tryHandleDisaggRoute(
        alloc,
        .{
            .method = "POST",
            .path = PATH_KV_EXPORT,
            .auth_header = "Bearer admin-handoff-token",
            .content_len = req_json.len,
        },
        req_stream.reader(),
        exp_resp.writer(),
        &admin_keys,
        &spark_adapter,
        &spark_stats,
    );
    try std.testing.expect(handled_exp);
    try std.testing.expect(std.mem.startsWith(u8, exp_resp.items, "HTTP/1.1 200 OK\r\n"));
    try std.testing.expect(std.mem.indexOf(u8, exp_resp.items, "Content-Type: application/octet-stream\r\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, exp_resp.items, "X-Strata-Format: NTRPCK01\r\n") != null);

    const sep = std.mem.indexOf(u8, exp_resp.items, "\r\n\r\n") orelse return error.TestUnexpectedResult;
    const wire_blob = exp_resp.items[sep + 4 ..];
    try std.testing.expectEqual(totalEnvelopeBytes(prompt_toks.len, fake_state.len), wire_blob.len);

    // 2. Import exact wire_blob into Strix via HTTP POST /v1/internal/kv_import
    var imp_stream = std.io.fixedBufferStream(wire_blob);
    var imp_resp = std.ArrayList(u8).init(alloc);
    defer imp_resp.deinit();

    const handled_imp = tryHandleDisaggRoute(
        alloc,
        .{
            .method = "POST",
            .path = PATH_KV_IMPORT,
            .auth_header = "Bearer admin-handoff-token",
            .content_len = wire_blob.len,
        },
        imp_stream.reader(),
        imp_resp.writer(),
        &admin_keys,
        &strix_adapter,
        &strix_stats,
    );
    try std.testing.expect(handled_imp);
    try std.testing.expect(std.mem.startsWith(u8, imp_resp.items, "HTTP/1.1 200 OK\r\n"));
    try std.testing.expect(std.mem.indexOf(u8, imp_resp.items, "\"cache_registered\":true") != null);

    // 3. Verify bit-for-bit state + token identity on Strix
    try std.testing.expectEqual(@as(usize, 1), strix.registered_count);
    const imported_snap = strix.last_registered_snap;
    const imported_state = strix.snaps.get(imported_snap) orelse return error.TestUnexpectedResult;
    const imported_toks = strix.toks_by_snap.get(imported_snap) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualSlices(u8, fake_state, imported_state);
    try std.testing.expectEqualSlices(i32, &prompt_toks, imported_toks);

    // 4. Verify corrupt payload is rejected with HTTP 400
    const bad_blob = try alloc.dupe(u8, wire_blob);
    defer alloc.free(bad_blob);
    bad_blob[bad_blob.len - 1] ^= 0x80;
    var bad_stream = std.io.fixedBufferStream(bad_blob);
    var bad_resp = std.ArrayList(u8).init(alloc);
    defer bad_resp.deinit();
    _ = tryHandleDisaggRoute(
        alloc,
        .{
            .method = "POST",
            .path = PATH_KV_IMPORT,
            .auth_header = "Bearer admin-handoff-token",
            .content_len = bad_blob.len,
        },
        bad_stream.reader(),
        bad_resp.writer(),
        &admin_keys,
        &strix_adapter,
        &strix_stats,
    );
    try std.testing.expect(std.mem.startsWith(u8, bad_resp.items, "HTTP/1.1 400 Bad Request\r\n"));

    // 5. Verify GET /v1/internal/kv_status reports live stats
    var empty_stream = std.io.fixedBufferStream("");
    var status_resp = std.ArrayList(u8).init(alloc);
    defer status_resp.deinit();
    _ = tryHandleDisaggRoute(
        alloc,
        .{
            .method = "GET",
            .path = PATH_KV_STATUS,
            .auth_header = "Bearer admin-handoff-token",
            .content_len = 0,
        },
        empty_stream.reader(),
        status_resp.writer(),
        &admin_keys,
        &strix_adapter,
        &strix_stats,
    );
    try std.testing.expect(std.mem.startsWith(u8, status_resp.items, "HTTP/1.1 200 OK\r\n"));
    try std.testing.expect(std.mem.indexOf(u8, status_resp.items, "\"imports_ok\":1") != null);
    try std.testing.expect(std.mem.indexOf(u8, status_resp.items, "\"imports_err\":1") != null);
}

test "Graceful 501 Not Implemented when C-ABI symbols absent, and 403/401 auth gates" {
    const alloc = std.testing.allocator;
    const id = makeTestQwen4Identity(.nvfp4);
    var dummy = MockEngine.init(alloc);
    defer dummy.deinit();
    var adapter = dummy.makeAdapter(id);
    adapter.cabi.strata_slot_export_prefix_state = null;
    adapter.cabi.strata_slot_import_prefix_state = null;
    var stats: HandoffStats = .{};
    const admin_keys = [_][]const u8{"k1"};

    // Missing admin keys -> 403 Forbidden
    {
        var s = std.io.fixedBufferStream("{}");
        var out = std.ArrayList(u8).init(alloc);
        defer out.deinit();
        _ = tryHandleDisaggRoute(alloc, .{
            .method = "POST",
            .path = PATH_KV_EXPORT,
            .auth_header = "Bearer k1",
            .content_len = 2,
        }, s.reader(), out.writer(), &.{}, &adapter, &stats);
        try std.testing.expect(std.mem.startsWith(u8, out.items, "HTTP/1.1 403 Forbidden\r\n"));
    }

    // Wrong key -> 401 Unauthorized
    {
        var s = std.io.fixedBufferStream("{}");
        var out = std.ArrayList(u8).init(alloc);
        defer out.deinit();
        _ = tryHandleDisaggRoute(alloc, .{
            .method = "POST",
            .path = PATH_KV_IMPORT,
            .auth_header = "Bearer bad",
            .content_len = 2,
        }, s.reader(), out.writer(), &admin_keys, &adapter, &stats);
        try std.testing.expect(std.mem.startsWith(u8, out.items, "HTTP/1.1 401 Unauthorized\r\n"));
    }

    // Valid key, missing C-ABI symbol -> 501 Not Implemented
    {
        var s = std.io.fixedBufferStream("{\"latest\":true}");
        var out = std.ArrayList(u8).init(alloc);
        defer out.deinit();
        _ = tryHandleDisaggRoute(alloc, .{
            .method = "POST",
            .path = PATH_KV_EXPORT,
            .auth_header = "Bearer k1",
            .content_len = 15,
        }, s.reader(), out.writer(), &admin_keys, &adapter, &stats);
        try std.testing.expect(std.mem.startsWith(u8, out.items, "HTTP/1.1 501 Not Implemented\r\n"));
    }
}

test "HTTP 409 Conflict on dtype mismatch and 100-Continue support" {
    const alloc = std.testing.allocator;
    const spark_id = makeTestQwen4Identity(.nvfp4);
    const spark_fp = spark_id.fingerprintHash();
    const strix_fp16_id = makeTestQwen4Identity(.fp16);

    const toks = [_]i32{ 10, 20, 30, 40 };
    const payload = try makeMockNtstPayload(alloc, 4, 256);
    defer alloc.free(payload);
    const env = try serializeEnvelope(alloc, &spark_id, &spark_fp, &toks, payload, .{});
    defer alloc.free(env);

    var strix = MockEngine.init(alloc);
    defer strix.deinit();
    const adapter = strix.makeAdapter(strix_fp16_id);
    var stats: HandoffStats = .{};
    const keys = [_][]const u8{"admin-key"};

    var s = std.io.fixedBufferStream(env);
    var out = std.ArrayList(u8).init(alloc);
    defer out.deinit();
    _ = tryHandleDisaggRoute(alloc, .{
        .method = "POST",
        .path = PATH_KV_IMPORT,
        .auth_header = "Bearer admin-key",
        .content_len = env.len,
        .expect_continue = true,
    }, s.reader(), out.writer(), &keys, &adapter, &stats);
    try std.testing.expect(std.mem.startsWith(u8, out.items, "HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 409 Conflict\r\n"));
}

test "Cross-language Python<->Zig NTRPCK01 4096B CRC-64/XZ golden vector parity" {
    var hdr: CheckpointHeader = .{
        .magic = MAGIC,
        .version = FORMAT_VERSION,
        .flags = nvme.HEADER_FLAG_HAS_QSA | nvme.HEADER_FLAG_HAS_MTP,
        .model_fingerprint_hash = [_]u8{0xAB} ** 32,
        .kv_dtype = @intFromEnum(KvDtype.nvfp4),
        .has_qsa = 1,
        .n_layers = 40,
        .n_gdn = 30,
        .n_qsa = 10,
        .n_full = 10,
        .yarn_tier = 1,
        .loop_passes = 1,
        .loop_cd_key = 0,
        .n_tokens = 4,
        .tokens_bytes = 16,
        .payload_offset = 8192,
        .payload_bytes = 256,
        .created_unix_ns = 1700000000000000000,
        .last_access_unix_ns = 1700000000000000000,
        .vision_hash = [_]u8{0} ** 32,
        .tokens_blake3 = [_]u8{0x11} ** 32,
        .payload_blake3 = [_]u8{0x22} ** 32,
        .payload_xxh64 = 0x0102030405060708,
    };
    var raw: [HEADER_SIZE]u8 = undefined;
    hdr.serialize(&raw);
    const crc = std.mem.readInt(u64, raw[232..240], .little);
    const dec = try CheckpointHeader.deserializeAndVerify(&raw);
    try std.testing.expectEqual(crc, dec.header_crc64);
    // Exact bit-for-bit parity with Python tools/disagg_router.py build_ntrpck01_envelope()!
    try std.testing.expectEqual(@as(u64, 0x8d49622245267104), crc);
    // Verify CRC-64/XZ matches known standard check value on "123456789" -> 0x995DC9BBDF1939FA
    try std.testing.expectEqual(@as(u64, 0x995DC9BBDF1939FA), std.hash.crc.Crc64Xz.hash("123456789"));
}
