// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_orbital_dvec.zig — Multimodal ORB1 Phase 1: Modality-Tagged, NVMe-Spilled
// Dense Vector Slabs (`.ov1`) for persistent Orbital agent memory
// (opt-in :8086 Superluminal ONLY; strictly forbidden on :8085 lossless).
// =============================================================================
// Uses `glimmer_orbital_qsa.ORBITAL_TIER_MAGIC` ("ORBS"). NOT yet wired into `glimmer_orbital_sessions.zig`.
//
// One append-only file per `(session, modality, encoder space)`:
//     orb_sess_{id}.dvec_{modality}_{enc8}.ov1
//
// File layout (all little-endian):
//   [0..64)   Ov1FileHeader  (magic "OVEC", version=1, tier_magic=0x4F524253, slot_id,
//                             tier_commit_hash != 0, encoder_id_hash != 0, dim in 1..4096,
//                             modality, dtype, flags=0, reserved=0, header_crc32 over [0..60))
//   [64..)    fixed-stride records:
//               record_id u32 | start_tok u32 | flags u16 | pad u16 |
//               [scale f32 iff dtype == i8_scaled] | vec[dim] (f32 / f16 / i8) | rec_crc32 u32
//             rec_crc32 covers every preceding byte of the record.
//
// Guarantees:
//   - Bounded RSS: only the newest `hot_ram_bytes` (default 16 MiB) of encoded records stay in a
//     RAM ring; older records are streamed back with `pread` in bounded `cold_scan_bytes` chunks.
//   - Vectors are L2-normalized on write (cosine == dot); NaN/Inf/zero-norm are rejected.
//   - Crash safety: a short/torn trailing record is truncated on reopen (write_pos rounded down to
//     the stride) and up to `MAX_TAIL_REPAIR_RECORDS` trailing CRC-corrupt records are dropped.
//   - Fail-closed: lossless tier (`tier_magic != ORBS` or `tier_commit_hash == 0`) is refused, and
//     any dim / encoder_id_hash / modality / dtype / slot_id mismatch is `DenseSpaceMismatch`.
//   - Raw cosines are only ever compared WITHIN one encoder space; disjoint spaces are fused
//     exclusively via weighted Reciprocal Rank Fusion (`fuseRrf`, k_rrf = 60).
//
// Thread-safety: a `DvecSlab` is NOT internally synchronized; the owning session's mutex must
// serialize `append` / `search` / `readVector` (mirrors `OrbitalSession.mu`).
// =============================================================================

const std = @import("std");
const builtin = @import("builtin");
const orbital = @import("glimmer_orbital_qsa.zig");

extern "c" fn geteuid() std.posix.uid_t;

fn currentEuid() std.posix.uid_t {
    if (builtin.os.tag == .linux) return std.os.linux.geteuid();
    return geteuid();
}

pub const OV1_MAGIC: [4]u8 = .{ 'O', 'V', 'E', 'C' };
pub const OV1_VERSION: u32 = 1;
pub const OV1_HEADER_SIZE: usize = 64;
/// Strictly Superluminal (:8086) tier magic ("ORBS"), imported from `glimmer_orbital_qsa.ORBITAL_TIER_MAGIC`.
pub const ORBITAL_TIER_MAGIC: u32 = orbital.ORBITAL_TIER_MAGIC;
pub const MAX_DIM: u32 = 4096;
pub const DEFAULT_HOT_RAM_BYTES: usize = 16 * 1024 * 1024;
pub const DEFAULT_SPILL_MAX_BYTES: u64 = 2 * 1024 * 1024 * 1024;
pub const DEFAULT_COLD_SCAN_BYTES: usize = 256 * 1024;
pub const DEFAULT_MIN_SCORE: f32 = 0.35;
pub const DEFAULT_MARGIN: f32 = 0.08;
pub const DEFAULT_K_RRF: f32 = 60.0;
pub const MAX_TOP_K: usize = 256;
pub const MAX_TAIL_REPAIR_RECORDS: usize = 8;
pub const MAX_SESSION_ID_LEN: usize = 48;

const REC_FIXED_PREFIX: usize = 12; // record_id u32 + start_tok u32 + flags u16 + pad u16
const REC_CRC_SIZE: usize = 4;

pub const DvecError = error{
    LosslessTierForbidden,
    InvalidDenseDim,
    InvalidEncoderHash,
    InvalidVector,
    DenseSpaceMismatch,
    Ov1TierMismatch,
    InvalidOv1Header,
    CorruptRecord,
    SpillSizeLimitExceeded,
    RecordIndexOutOfRange,
    InvalidSessionId,
    InvalidFileName,
    InvalidSpillPath,
    InsecureSpillDirOwner,
    InsecureSpillDirPermissions,
    SlabFileLocked,
};

pub const Modality = enum(u8) {
    text = 0,
    vision = 1,
    audio = 2,
    jepa = 3,

    pub fn fromInt(v: u8) ?Modality {
        return switch (v) {
            0 => .text,
            1 => .vision,
            2 => .audio,
            3 => .jepa,
            else => null,
        };
    }

    pub fn label(self: Modality) []const u8 {
        return switch (self) {
            .text => "text",
            .vision => "vision",
            .audio => "audio",
            .jepa => "jepa",
        };
    }
};

pub const VecDtype = enum(u8) {
    f32 = 0,
    f16 = 1,
    i8_scaled = 2,

    pub fn fromInt(v: u8) ?VecDtype {
        return switch (v) {
            0 => .f32,
            1 => .f16,
            2 => .i8_scaled,
            else => null,
        };
    }

    pub fn elemBytes(self: VecDtype) usize {
        return switch (self) {
            .f32 => 4,
            .f16 => 2,
            .i8_scaled => 1,
        };
    }
};

/// Exact on-disk bytes of one record for `(dtype, dim)`.
pub fn recordStride(dtype: VecDtype, dim: u32) usize {
    const scale_bytes: usize = if (dtype == .i8_scaled) 4 else 0;
    return REC_FIXED_PREFIX + scale_bytes + @as(usize, dim) * dtype.elemBytes() + REC_CRC_SIZE;
}

// =============================================================================
// 1. 64-byte `.ov1` file header
// =============================================================================

pub const Ov1FileHeader = struct {
    version: u32 = OV1_VERSION,
    tier_magic: u32,
    slot_id: u32,
    tier_commit_hash: u64,
    encoder_id_hash: u64,
    dim: u32,
    modality: Modality,
    dtype: VecDtype,
    flags: u16 = 0,

    pub fn encode(self: Ov1FileHeader) [OV1_HEADER_SIZE]u8 {
        var b: [OV1_HEADER_SIZE]u8 = [_]u8{0} ** OV1_HEADER_SIZE;
        @memcpy(b[0..4], &OV1_MAGIC);
        std.mem.writeInt(u32, b[4..8], self.version, .little);
        std.mem.writeInt(u32, b[8..12], self.tier_magic, .little);
        std.mem.writeInt(u32, b[12..16], self.slot_id, .little);
        std.mem.writeInt(u64, b[16..24], self.tier_commit_hash, .little);
        std.mem.writeInt(u64, b[24..32], self.encoder_id_hash, .little);
        std.mem.writeInt(u32, b[32..36], self.dim, .little);
        b[36] = @intFromEnum(self.modality);
        b[37] = @intFromEnum(self.dtype);
        std.mem.writeInt(u16, b[38..40], self.flags, .little);
        // b[40..60] reserved (zero)
        std.mem.writeInt(u32, b[60..64], std.hash.Crc32.hash(b[0..60]), .little);
        return b;
    }

    /// Structural decode + CRC verification (does NOT check tier/space expectations).
    pub fn decode(b: *const [OV1_HEADER_SIZE]u8) DvecError!Ov1FileHeader {
        if (!std.mem.eql(u8, b[0..4], &OV1_MAGIC)) return error.InvalidOv1Header;
        if (std.mem.readInt(u32, b[60..64], .little) != std.hash.Crc32.hash(b[0..60])) return error.InvalidOv1Header;
        const ver = std.mem.readInt(u32, b[4..8], .little);
        if (ver != OV1_VERSION) return error.InvalidOv1Header;
        const flags = std.mem.readInt(u16, b[38..40], .little);
        if (flags != 0) return error.InvalidOv1Header;
        for (b[40..60]) |rb| {
            if (rb != 0) return error.InvalidOv1Header;
        }
        const dim = std.mem.readInt(u32, b[32..36], .little);
        if (dim == 0 or dim > MAX_DIM) return error.InvalidOv1Header;
        const modality = Modality.fromInt(b[36]) orelse return error.InvalidOv1Header;
        const dtype = VecDtype.fromInt(b[37]) orelse return error.InvalidOv1Header;
        return .{
            .version = ver,
            .tier_magic = std.mem.readInt(u32, b[8..12], .little),
            .slot_id = std.mem.readInt(u32, b[12..16], .little),
            .tier_commit_hash = std.mem.readInt(u64, b[16..24], .little),
            .encoder_id_hash = std.mem.readInt(u64, b[24..32], .little),
            .dim = dim,
            .modality = modality,
            .dtype = dtype,
            .flags = flags,
        };
    }
};

// =============================================================================
// 2. Config, hits & helpers
// =============================================================================

pub const SlabConfig = struct {
    tier_magic: u32 = ORBITAL_TIER_MAGIC,
    tier_commit_hash: u64,
    slot_id: u32 = 0,
    encoder_id_hash: u64,
    dim: u32,
    modality: Modality,
    dtype: VecDtype = .i8_scaled,
    /// Max bytes of encoded records kept resident in the RAM ring (>= 1 record always).
    hot_ram_bytes: usize = DEFAULT_HOT_RAM_BYTES,
    /// Hard cap on total `.ov1` file bytes (header + records); overflow-safe accounting.
    spill_max_bytes: u64 = DEFAULT_SPILL_MAX_BYTES,
    /// Bounded `pread` chunk buffer for streaming cold records during search (>= 1 record always).
    cold_scan_bytes: usize = DEFAULT_COLD_SCAN_BYTES,
};

/// Fail-closed tier + geometry validation (`:8085` lossless refused first).
pub fn validateConfig(cfg: SlabConfig) DvecError!void {
    if (cfg.tier_magic != ORBITAL_TIER_MAGIC or cfg.tier_commit_hash == 0) return error.LosslessTierForbidden;
    if (cfg.dim == 0 or cfg.dim > MAX_DIM) return error.InvalidDenseDim;
    if (cfg.encoder_id_hash == 0) return error.InvalidEncoderHash;
}

pub const RecordMeta = struct {
    record_id: u32,
    start_tok: u32,
    flags: u16,
};

pub const Hit = struct {
    record_id: u32,
    start_tok: u32,
    flags: u16 = 0,
    score: f32,
    rec_idx: u64 = 0,
    /// Index of the source slab (only meaningful for `searchSameSpace`).
    source: u16 = 0,
};

pub const SearchOptions = struct {
    top_k: usize = 16,
    min_score: f32 = DEFAULT_MIN_SCORE,
    margin: f32 = DEFAULT_MARGIN,
    /// Strict historical cutoff: only records with `start_tok < as_of_tokens` are eligible.
    as_of_tokens: ?u32 = null,
    /// When provided, MUST equal the slab's encoder space (never compare raw cosines across spaces).
    query_encoder_id_hash: ?u64 = null,
    query_modality: ?Modality = null,
};

pub fn validateSessionId(id: []const u8) bool {
    if (id.len == 0 or id.len > MAX_SESSION_ID_LEN) return false;
    for (id) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-')) return false;
    }
    return true;
}

fn validateFileName(name: []const u8) bool {
    if (name.len == 0 or name.len > 255) return false;
    if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return false;
    for (name) |c| {
        if (c == '/' or c == '\\' or c == 0) return false;
    }
    return true;
}

/// Formats `orb_sess_{id}.dvec_{modality}_{enc8}.ov1` (enc8 = low 32 bits of encoder hash, hex).
pub fn formatSlabFileName(buf: []u8, session_id: []const u8, modality: Modality, encoder_id_hash: u64) ![]const u8 {
    if (!validateSessionId(session_id)) return error.InvalidSessionId;
    const enc8: u32 = @truncate(encoder_id_hash);
    return std.fmt.bufPrint(buf, "orb_sess_{s}.dvec_{s}_{x:0>8}.ov1", .{ session_id, modality.label(), enc8 });
}

inline fn dotSimd(a: []const f32, b: []const f32) f32 {
    const V = @Vector(8, f32);
    var acc: V = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= a.len) : (i += 8) {
        const va: V = a[i..][0..8].*;
        const vb: V = b[i..][0..8].*;
        acc += va * vb;
    }
    var s: f32 = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) s += a[i] * b[i];
    return s;
}

/// Returns `1 / ||v||` or `error.InvalidVector` for NaN/Inf/zero-norm input.
fn invNormChecked(v: []const f32) DvecError!f32 {
    var n2: f64 = 0.0;
    for (v) |x| {
        if (!std.math.isFinite(x)) return error.InvalidVector;
        const xd: f64 = x;
        n2 += xd * xd;
    }
    if (!std.math.isFinite(n2) or !(n2 > 0.0)) return error.InvalidVector;
    const inv: f64 = 1.0 / @sqrt(n2);
    if (!std.math.isFinite(inv) or !(inv > 0.0)) return error.InvalidVector;
    return @floatCast(inv);
}

/// Sorted (desc score, asc record_id, asc rec_idx) bounded top-K insertion.
fn hitBetter(a: Hit, b: Hit) bool {
    if (a.score != b.score) return a.score > b.score;
    if (a.record_id != b.record_id) return a.record_id < b.record_id;
    return a.rec_idx < b.rec_idx;
}

fn topKInsert(buf: []Hit, count: *usize, cap: usize, h: Hit) void {
    if (cap == 0) return;
    if (count.* == cap and !hitBetter(h, buf[cap - 1])) return;
    var pos: usize = if (count.* < cap) count.* else cap - 1;
    if (count.* < cap) count.* += 1;
    while (pos > 0 and hitBetter(h, buf[pos - 1])) : (pos -= 1) {
        buf[pos] = buf[pos - 1];
    }
    buf[pos] = h;
}

/// Adaptive margin cutoff: returns 0 hits when the best score is below `min_score`, otherwise
/// keeps hits with `score >= max(min_score, best - margin)` (non-finite margin => no margin).
fn applyMarginCutoff(sorted: []const Hit, min_score: f32, margin: f32, out: []Hit) usize {
    if (sorted.len == 0 or out.len == 0) return 0;
    const best = sorted[0].score;
    if (!(best >= min_score)) return 0;
    const m: f32 = if (std.math.isFinite(margin)) @max(@as(f32, 0.0), margin) else std.math.inf(f32);
    const cutoff: f32 = @max(min_score, best - m);
    var n: usize = 0;
    for (sorted) |h| {
        if (n >= out.len) break;
        if (h.score < cutoff) break;
        out[n] = h;
        n += 1;
    }
    return n;
}

// =============================================================================
// 3. `DvecSlab`: append-only `.ov1` slab with bounded hot RAM ring + pread cold path
// =============================================================================

pub const DvecSlab = struct {
    allocator: std.mem.Allocator,
    file: std.fs.File,
    path: []u8,
    header: Ov1FileHeader,
    stride: usize,
    n_records: u64 = 0,
    write_pos: u64 = OV1_HEADER_SIZE,
    spill_max_bytes: u64,

    // Hot RAM ring of the newest `hot_count` encoded records: record indices [n - hot_count, n).
    hot_buf: []u8,
    hot_cap: usize,
    hot_head: usize = 0,
    hot_count: usize = 0,

    cold_buf: []u8,
    rec_scratch: []u8,
    vec_scratch: []f32,

    corrupt_skipped: u64 = 0,
    tail_bytes_truncated: u64 = 0,
    tail_records_repaired: usize = 0,

    /// Opens (or creates) `dir_path/file_name` with an exclusive non-blocking lock, validating
    /// tier + space against `cfg`, repairing a torn tail, and warming the hot RAM ring.
    ///
    /// File-open hardening mirrors `Orb1SpillLog.openOrCreateInDir`:
    /// `open(dir, O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)` -> `openat(O_RDWR | O_CREAT | O_NOFOLLOW |
    /// O_CLOEXEC, 0o600)` -> `fstat(S_IFREG)` -> `fchmod(0o600)` -> exclusive non-blocking `flock`.
    pub fn openOrCreate(
        allocator: std.mem.Allocator,
        dir_path: []const u8,
        file_name: []const u8,
        cfg: SlabConfig,
    ) !DvecSlab {
        try validateConfig(cfg);
        if (!validateFileName(file_name)) return error.InvalidFileName;
        if (dir_path.len == 0) return error.InvalidSpillPath;
        // Reject caps that cannot even hold the header BEFORE creating anything on disk.
        if (cfg.spill_max_bytes < OV1_HEADER_SIZE) return error.SpillSizeLimitExceeded;

        const path = try std.fs.path.join(allocator, &.{ dir_path, file_name });
        errdefer allocator.free(path);

        const file = try openHardened(dir_path, file_name);
        errdefer file.close();

        const want = Ov1FileHeader{
            .tier_magic = cfg.tier_magic,
            .slot_id = cfg.slot_id,
            .tier_commit_hash = cfg.tier_commit_hash,
            .encoder_id_hash = cfg.encoder_id_hash,
            .dim = cfg.dim,
            .modality = cfg.modality,
            .dtype = cfg.dtype,
        };
        const stride = recordStride(cfg.dtype, cfg.dim);

        var n_records: u64 = 0;
        var tail_bytes_truncated: u64 = 0;
        var tail_repaired: usize = 0;
        const end_pos = try file.getEndPos();
        if (end_pos == 0) {
            const hb = want.encode();
            try file.pwriteAll(&hb, 0);
        } else {
            if (end_pos < OV1_HEADER_SIZE) return error.InvalidOv1Header;
            var hb: [OV1_HEADER_SIZE]u8 = undefined;
            if ((try file.preadAll(&hb, 0)) != OV1_HEADER_SIZE) return error.InvalidOv1Header;
            const got = try Ov1FileHeader.decode(&hb);
            if (got.tier_magic != ORBITAL_TIER_MAGIC or got.tier_magic != want.tier_magic or
                got.tier_commit_hash == 0 or got.tier_commit_hash != want.tier_commit_hash)
            {
                return error.Ov1TierMismatch;
            }
            if (got.dim != want.dim or got.encoder_id_hash != want.encoder_id_hash or
                got.modality != want.modality or got.dtype != want.dtype or got.slot_id != want.slot_id)
            {
                return error.DenseSpaceMismatch;
            }
            const body: u64 = end_pos - OV1_HEADER_SIZE;
            n_records = body / stride;
            tail_bytes_truncated = body - n_records * stride;
        }

        const hot_cap: usize = @max(@as(usize, 1), cfg.hot_ram_bytes / stride);
        const hot_buf = try allocator.alloc(u8, hot_cap * stride);
        errdefer allocator.free(hot_buf);
        const cold_recs: usize = @max(@as(usize, 1), cfg.cold_scan_bytes / stride);
        const cold_buf = try allocator.alloc(u8, cold_recs * stride);
        errdefer allocator.free(cold_buf);
        const rec_scratch = try allocator.alloc(u8, stride);
        errdefer allocator.free(rec_scratch);
        const vec_scratch = try allocator.alloc(f32, cfg.dim);
        errdefer allocator.free(vec_scratch);

        // Drop up to MAX_TAIL_REPAIR_RECORDS trailing CRC-corrupt (torn) records.
        while (n_records > 0 and tail_repaired < MAX_TAIL_REPAIR_RECORDS) {
            const off: u64 = OV1_HEADER_SIZE + (n_records - 1) * stride;
            const nr = try file.preadAll(rec_scratch, off);
            if (nr == stride and recordCrcOk(rec_scratch)) break;
            n_records -= 1;
            tail_repaired += 1;
            tail_bytes_truncated += stride;
        }
        const valid_end: u64 = OV1_HEADER_SIZE + n_records * stride;
        if (end_pos != 0 and valid_end != end_pos) {
            try file.setEndPos(valid_end);
        }

        // Warm the hot ring with the newest records (contiguous on disk => single pread).
        const warm: usize = @intCast(@min(n_records, @as(u64, hot_cap)));
        if (warm > 0) {
            const first: u64 = n_records - warm;
            const nr = try file.preadAll(hot_buf[0 .. warm * stride], OV1_HEADER_SIZE + first * stride);
            if (nr != warm * stride) return error.InvalidOv1Header;
        }

        return .{
            .allocator = allocator,
            .file = file,
            .path = path,
            .header = want,
            .stride = stride,
            .n_records = n_records,
            .write_pos = valid_end,
            .spill_max_bytes = cfg.spill_max_bytes,
            .hot_buf = hot_buf,
            .hot_cap = hot_cap,
            .hot_head = 0,
            .hot_count = warm,
            .cold_buf = cold_buf,
            .rec_scratch = rec_scratch,
            .vec_scratch = vec_scratch,
            .tail_bytes_truncated = tail_bytes_truncated,
            .tail_records_repaired = tail_repaired,
        };
    }

    pub fn deinit(self: *DvecSlab) void {
        self.file.close(); // releases the flock
        self.allocator.free(self.vec_scratch);
        self.allocator.free(self.rec_scratch);
        self.allocator.free(self.cold_buf);
        self.allocator.free(self.hot_buf);
        self.allocator.free(self.path);
        self.* = undefined;
    }

    /// Unlinks the `.ov1` file via `O_DIRECTORY | O_NOFOLLOW` + owner/mode check + `unlinkat`
    /// WHILE still holding the exclusive flock, then closes the slab (session delete / server
    /// teardown) so no other opener can race in between.
    pub fn deinitAndUnlink(self: *DvecSlab) void {
        if (std.fs.path.dirname(self.path)) |dir_path| {
            const file_name = std.fs.path.basename(self.path);
            if (validateFileName(file_name)) {
                const trimmed = std.mem.trimRight(u8, dir_path, "/");
                const norm_dir: []const u8 = if (trimmed.len == 0) "/" else trimmed;
                if (std.posix.open(
                    norm_dir,
                    .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true },
                    0,
                )) |dir_fd| {
                    defer std.posix.close(dir_fd);
                    if (std.posix.fstat(dir_fd)) |st| {
                        if (std.posix.S.ISDIR(st.mode) and st.uid == currentEuid() and (st.mode & 0o077) == 0) {
                            std.posix.unlinkat(dir_fd, file_name, 0) catch {};
                        }
                    } else |_| {}
                } else |_| {}
            }
        }
        self.deinit();
    }

    pub fn count(self: *const DvecSlab) u64 {
        return self.n_records;
    }

    pub fn hotCapacity(self: *const DvecSlab) usize {
        return self.hot_cap;
    }

    /// Resident heap bytes owned by this slab (hot ring + bounded scan/scratch buffers).
    pub fn ramBytes(self: *const DvecSlab) usize {
        return self.hot_buf.len + self.cold_buf.len + self.rec_scratch.len + self.vec_scratch.len * @sizeOf(f32) + self.path.len;
    }

    pub fn fileBytes(self: *const DvecSlab) u64 {
        return self.write_pos;
    }

    fn hotSlice(self: *const DvecSlab, rec_idx: u64) ?[]const u8 {
        const first_hot: u64 = self.n_records - self.hot_count;
        if (rec_idx < first_hot or rec_idx >= self.n_records) return null;
        const rel: usize = @intCast(rec_idx - first_hot);
        const pos = (self.hot_head + rel) % self.hot_cap;
        return self.hot_buf[pos * self.stride .. (pos + 1) * self.stride];
    }

    fn pushHot(self: *DvecSlab, rec: []const u8) void {
        var pos: usize = undefined;
        if (self.hot_count < self.hot_cap) {
            pos = (self.hot_head + self.hot_count) % self.hot_cap;
            self.hot_count += 1;
        } else {
            pos = self.hot_head;
            self.hot_head = (self.hot_head + 1) % self.hot_cap;
        }
        @memcpy(self.hot_buf[pos * self.stride .. (pos + 1) * self.stride], rec);
    }

    /// Appends one vector (L2-normalized + quantized per `dtype`) and returns its record index.
    pub fn append(self: *DvecSlab, record_id: u32, start_tok: u32, flags: u16, vec: []const f32) !u64 {
        if (vec.len != self.header.dim) return error.DenseSpaceMismatch;
        const inv = try invNormChecked(vec);
        // Overflow-safe: subtraction form never wraps near maxInt(u64).
        if (self.write_pos > self.spill_max_bytes or (self.spill_max_bytes - self.write_pos) < self.stride) {
            return error.SpillSizeLimitExceeded;
        }
        encodeRecord(self.header, self.rec_scratch, record_id, start_tok, flags, vec, inv);
        self.file.pwriteAll(self.rec_scratch, self.write_pos) catch |err| {
            // Never leave a partial record behind.
            self.file.setEndPos(self.write_pos) catch {};
            return err;
        };
        self.pushHot(self.rec_scratch);
        const idx = self.n_records;
        self.n_records += 1;
        self.write_pos += self.stride;
        return idx;
    }

    /// Reads raw record bytes (hot ring or `pread` into `rec_scratch`). CRC NOT yet verified.
    fn recordBytes(self: *DvecSlab, rec_idx: u64) ![]const u8 {
        if (rec_idx >= self.n_records) return error.RecordIndexOutOfRange;
        if (self.hotSlice(rec_idx)) |s| return s;
        const nr = try self.file.preadAll(self.rec_scratch, OV1_HEADER_SIZE + rec_idx * self.stride);
        if (nr != self.stride) return error.CorruptRecord;
        return self.rec_scratch;
    }

    /// CRC-verified decode of record `rec_idx` into `out[0..dim]` (unit-norm, dequantized).
    pub fn readVector(self: *DvecSlab, rec_idx: u64, out: []f32) !RecordMeta {
        if (out.len < self.header.dim) return error.DenseSpaceMismatch;
        const bytes = try self.recordBytes(rec_idx);
        return decodeRecord(self.header, bytes, out[0..self.header.dim]);
    }

    fn scoreRecord(
        self: *DvecSlab,
        bytes: []const u8,
        rec_idx: u64,
        q: []const f32,
        as_of: ?u32,
        top: []Hit,
        top_n: *usize,
        cap: usize,
    ) void {
        if (!recordCrcOk(bytes)) {
            self.corrupt_skipped += 1;
            return;
        }
        const st = std.mem.readInt(u32, bytes[4..8], .little);
        if (as_of) |lim| {
            if (st >= lim) return;
        }
        const meta = decodeRecord(self.header, bytes, self.vec_scratch) catch {
            self.corrupt_skipped += 1;
            return;
        };
        const s = dotSimd(q, self.vec_scratch);
        if (!std.math.isFinite(s)) return;
        topKInsert(top, top_n, cap, .{
            .record_id = meta.record_id,
            .start_tok = meta.start_tok,
            .flags = meta.flags,
            .score = s,
            .rec_idx = rec_idx,
        });
    }

    fn checkQuerySpace(self: *const DvecSlab, query: []const f32, opts: SearchOptions) DvecError!void {
        if (query.len != self.header.dim) return error.DenseSpaceMismatch;
        if (opts.query_encoder_id_hash) |qh| {
            if (qh != self.header.encoder_id_hash) return error.DenseSpaceMismatch;
        }
        if (opts.query_modality) |qm| {
            if (qm != self.header.modality) return error.DenseSpaceMismatch;
        }
    }

    /// Exhaustive SIMD cosine top-K over ALL records (cold pread chunks, then hot ring) with
    /// strict `as_of_tokens` filtering; returns raw sorted top-K BEFORE margin cutoff.
    fn searchRaw(self: *DvecSlab, query: []const f32, opts: SearchOptions, top: []Hit) !usize {
        try self.checkQuerySpace(query, opts);
        const cap = @min(top.len, @min(opts.top_k, MAX_TOP_K));
        if (cap == 0 or self.n_records == 0) return 0;

        var qbuf: [MAX_DIM]f32 = undefined;
        const q = qbuf[0..self.header.dim];
        const qinv = try invNormChecked(query);
        for (query, 0..) |x, i| q[i] = x * qinv;

        var top_n: usize = 0;
        const first_hot: u64 = self.n_records - self.hot_count;
        const chunk_recs: u64 = self.cold_buf.len / self.stride;
        var idx: u64 = 0;
        while (idx < first_hot) {
            const take: u64 = @min(chunk_recs, first_hot - idx);
            const nbytes: usize = @intCast(take * self.stride);
            const nr = try self.file.preadAll(self.cold_buf[0..nbytes], OV1_HEADER_SIZE + idx * self.stride);
            const full: u64 = nr / self.stride;
            var j: u64 = 0;
            while (j < full) : (j += 1) {
                const off: usize = @intCast(j * self.stride);
                self.scoreRecord(self.cold_buf[off .. off + self.stride], idx + j, q, opts.as_of_tokens, top, &top_n, cap);
            }
            if (full < take) self.corrupt_skipped += take - full;
            idx += take;
        }
        var r: u64 = first_hot;
        while (r < self.n_records) : (r += 1) {
            const s = self.hotSlice(r).?;
            self.scoreRecord(s, r, q, opts.as_of_tokens, top, &top_n, cap);
        }
        return top_n;
    }

    /// Cosine search within THIS encoder space with adaptive margin cutoff
    /// (`min_score` default 0.35, `margin` default 0.08) and `as_of_tokens` filter.
    pub fn search(self: *DvecSlab, query: []const f32, opts: SearchOptions, out: []Hit) !usize {
        var top: [MAX_TOP_K]Hit = undefined;
        const n = try self.searchRaw(query, opts, &top);
        return applyMarginCutoff(top[0..n], opts.min_score, opts.margin, out);
    }
};

/// Hardened open (see `DvecSlab.openOrCreate`): never follows a symlinked directory or file,
/// requires the directory to be owned by the current euid with no group/other permissions
/// (matching `ensureSecureSpillDir`), only accepts regular files, forces owner-only `0o600`,
/// and takes an exclusive `flock`.
fn openHardened(dir_path: []const u8, file_name: []const u8) !std.fs.File {
    const trimmed = std.mem.trimRight(u8, dir_path, "/");
    const norm_dir: []const u8 = if (trimmed.len == 0) "/" else trimmed;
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
    if (dir_st.uid != currentEuid()) return error.InsecureSpillDirOwner;
    if ((dir_st.mode & 0o077) != 0) return error.InsecureSpillDirPermissions;

    const fd = std.posix.openat(
        dir_fd,
        file_name,
        .{ .ACCMODE = .RDWR, .CREAT = true, .NOFOLLOW = true, .CLOEXEC = true },
        0o600,
    ) catch |err| switch (err) {
        error.SymLinkLoop, error.IsDir, error.NotDir => return error.InvalidSpillPath,
        else => return err,
    };
    errdefer std.posix.close(fd);

    const st = try std.posix.fstat(fd);
    if (!std.posix.S.ISREG(st.mode)) return error.InvalidSpillPath;
    // Strictly enforce owner-only 0o600 even if the file pre-existed with a wider mode.
    try std.posix.fchmod(fd, 0o600);
    std.posix.flock(fd, std.posix.LOCK.EX | std.posix.LOCK.NB) catch |err| switch (err) {
        error.WouldBlock => return error.SlabFileLocked,
        else => return err,
    };
    return .{ .handle = fd };
}

fn recordCrcOk(bytes: []const u8) bool {
    if (bytes.len < REC_FIXED_PREFIX + REC_CRC_SIZE) return false;
    const body = bytes[0 .. bytes.len - REC_CRC_SIZE];
    const stored = std.mem.readInt(u32, bytes[bytes.len - REC_CRC_SIZE ..][0..4], .little);
    return stored == std.hash.Crc32.hash(body);
}

fn encodeRecord(
    hdr: Ov1FileHeader,
    buf: []u8,
    record_id: u32,
    start_tok: u32,
    flags: u16,
    vec: []const f32,
    inv_norm: f32,
) void {
    std.mem.writeInt(u32, buf[0..4], record_id, .little);
    std.mem.writeInt(u32, buf[4..8], start_tok, .little);
    std.mem.writeInt(u16, buf[8..10], flags, .little);
    std.mem.writeInt(u16, buf[10..12], 0, .little);
    var off: usize = REC_FIXED_PREFIX;
    switch (hdr.dtype) {
        .f32 => {
            for (vec) |x| {
                std.mem.writeInt(u32, buf[off..][0..4], @bitCast(x * inv_norm), .little);
                off += 4;
            }
        },
        .f16 => {
            for (vec) |x| {
                const h: f16 = @floatCast(x * inv_norm);
                std.mem.writeInt(u16, buf[off..][0..2], @bitCast(h), .little);
                off += 2;
            }
        },
        .i8_scaled => {
            var amax: f32 = 0.0;
            for (vec) |x| amax = @max(amax, @abs(x * inv_norm));
            // Unit-norm input => amax >= 1/sqrt(dim) > 0, so scale is finite and positive.
            const scale: f32 = amax / 127.0;
            std.mem.writeInt(u32, buf[off..][0..4], @bitCast(scale), .little);
            off += 4;
            for (vec) |x| {
                const qf = std.math.clamp(@round((x * inv_norm) / scale), -127.0, 127.0);
                const qi: i8 = @intFromFloat(qf);
                buf[off] = @bitCast(qi);
                off += 1;
            }
        },
    }
    std.debug.assert(off + REC_CRC_SIZE == buf.len);
    std.mem.writeInt(u32, buf[off..][0..4], std.hash.Crc32.hash(buf[0..off]), .little);
}

fn decodeRecord(hdr: Ov1FileHeader, bytes: []const u8, out: []f32) DvecError!RecordMeta {
    if (!recordCrcOk(bytes)) return error.CorruptRecord;
    const meta = RecordMeta{
        .record_id = std.mem.readInt(u32, bytes[0..4], .little),
        .start_tok = std.mem.readInt(u32, bytes[4..8], .little),
        .flags = std.mem.readInt(u16, bytes[8..10], .little),
    };
    var off: usize = REC_FIXED_PREFIX;
    switch (hdr.dtype) {
        .f32 => {
            for (out) |*o| {
                o.* = @bitCast(std.mem.readInt(u32, bytes[off..][0..4], .little));
                off += 4;
            }
        },
        .f16 => {
            for (out) |*o| {
                const h: f16 = @bitCast(std.mem.readInt(u16, bytes[off..][0..2], .little));
                o.* = @floatCast(h);
                off += 2;
            }
        },
        .i8_scaled => {
            const scale: f32 = @bitCast(std.mem.readInt(u32, bytes[off..][0..4], .little));
            if (!std.math.isFinite(scale) or !(scale > 0.0)) return error.CorruptRecord;
            off += 4;
            for (out) |*o| {
                const qi: i8 = @bitCast(bytes[off]);
                o.* = @as(f32, @floatFromInt(qi)) * scale;
                off += 1;
            }
        },
    }
    return meta;
}

// =============================================================================
// 4. Same-space multi-slab cosine merge & cross-space weighted RRF fusion
// =============================================================================

/// Merges raw cosine hits across several slabs that share ONE encoder space
/// (identical `encoder_id_hash`, `modality`, `dim`); fails closed otherwise.
pub fn searchSameSpace(
    slabs: []const *DvecSlab,
    query: []const f32,
    opts: SearchOptions,
    out: []Hit,
) !usize {
    if (slabs.len == 0) return 0;
    if (slabs.len > std.math.maxInt(u16)) return error.DenseSpaceMismatch;
    const h0 = slabs[0].header;
    for (slabs[1..]) |s| {
        if (s.header.encoder_id_hash != h0.encoder_id_hash or s.header.modality != h0.modality or s.header.dim != h0.dim) {
            return error.DenseSpaceMismatch;
        }
    }
    const cap = @min(opts.top_k, MAX_TOP_K);
    var merged: [MAX_TOP_K]Hit = undefined;
    var merged_n: usize = 0;
    var tmp: [MAX_TOP_K]Hit = undefined;
    for (slabs, 0..) |s, si| {
        const n = try s.searchRaw(query, opts, &tmp);
        for (tmp[0..n]) |h0_hit| {
            var h = h0_hit;
            h.source = @intCast(si);
            topKInsert(&merged, &merged_n, cap, h);
        }
    }
    return applyMarginCutoff(merged[0..merged_n], opts.min_score, opts.margin, out);
}

/// One ranked list from a single encoder space (or a lexical BM25 list tagged `.text`).
/// `hits` MUST be sorted best-first; only ranks (never raw scores) are consumed.
pub const RankedList = struct {
    modality: Modality,
    encoder_id_hash: u64,
    weight: f32 = 1.0,
    hits: []const Hit,
};

pub const FusedHit = struct {
    record_id: u32,
    score: f32,
    n_sources: u8,
    best_rank: u32,
    start_tok: u32,
};

fn fusedBetter(_: void, a: FusedHit, b: FusedHit) bool {
    if (a.score != b.score) return a.score > b.score;
    if (a.best_rank != b.best_rank) return a.best_rank < b.best_rank;
    return a.record_id < b.record_id;
}

/// Weighted Reciprocal Rank Fusion joined on `record_id`:
///     score(r) = sum_m w_m / (k_rrf + rank_m(r)),   rank 1-based, k_rrf default 60.
/// Lists with non-finite / non-positive weight are skipped; duplicate ids within one list count once.
pub fn fuseRrf(
    allocator: std.mem.Allocator,
    lists: []const RankedList,
    k_rrf_raw: f32,
    out: []FusedHit,
) !usize {
    const k_rrf: f32 = if (std.math.isFinite(k_rrf_raw) and k_rrf_raw > 0.0) k_rrf_raw else DEFAULT_K_RRF;
    var acc = std.ArrayList(FusedHit).init(allocator);
    defer acc.deinit();
    var pos = std.AutoHashMap(u32, usize).init(allocator);
    defer pos.deinit();
    var seen_in_list = std.AutoHashMap(u32, void).init(allocator);
    defer seen_in_list.deinit();

    for (lists) |lst| {
        if (!std.math.isFinite(lst.weight) or !(lst.weight > 0.0)) continue;
        seen_in_list.clearRetainingCapacity();
        var rank: u32 = 0;
        for (lst.hits) |h| {
            if (seen_in_list.contains(h.record_id)) continue;
            try seen_in_list.put(h.record_id, {});
            rank += 1;
            const contrib: f32 = lst.weight / (k_rrf + @as(f32, @floatFromInt(rank)));
            const gop = try pos.getOrPut(h.record_id);
            if (!gop.found_existing) {
                gop.value_ptr.* = acc.items.len;
                try acc.append(.{
                    .record_id = h.record_id,
                    .score = contrib,
                    .n_sources = 1,
                    .best_rank = rank,
                    .start_tok = h.start_tok,
                });
            } else {
                const e = &acc.items[gop.value_ptr.*];
                e.score += contrib;
                e.n_sources +|= 1;
                if (rank < e.best_rank) e.best_rank = rank;
            }
        }
    }
    std.sort.pdq(FusedHit, acc.items, {}, fusedBetter);
    const n = @min(out.len, acc.items.len);
    @memcpy(out[0..n], acc.items[0..n]);
    return n;
}

// =============================================================================
// 5. Tests
// =============================================================================

const testing = std.testing;
const TEST_HASH: u64 = 0x4F52_4253_8086_0001;
const ENC_A: u64 = 0xA11C_E000_0000_0001;
const ENC_B: u64 = 0xB0B0_0000_0000_0002;

fn tmpPath(tmp: *std.testing.TmpDir) ![]u8 {
    try std.posix.fchmodat(tmp.dir.fd, ".", 0o700, 0);
    return tmp.dir.realpathAlloc(testing.allocator, ".");
}

fn testCfg(dim: u32, dtype: VecDtype) SlabConfig {
    return .{
        .tier_commit_hash = TEST_HASH,
        .slot_id = 3,
        .encoder_id_hash = ENC_A,
        .dim = dim,
        .modality = .vision,
        .dtype = dtype,
    };
}

/// Deterministic pseudo-random vector (distinct per seed).
fn fillVec(out: []f32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed *% 0x9E37_79B9_7F4A_7C15 +% 1);
    const r = prng.random();
    for (out) |*o| o.* = r.float(f32) * 2.0 - 1.0;
}

fn cosine(a: []const f32, b: []const f32) f32 {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (a, b) |x, y| {
        dot += @as(f64, x) * y;
        na += @as(f64, x) * x;
        nb += @as(f64, y) * y;
    }
    return @floatCast(dot / (@sqrt(na) * @sqrt(nb)));
}

test "Ov1FileHeader: 64B LE round-trip, CRC + structural corruption rejected" {
    const h = Ov1FileHeader{
        .tier_magic = ORBITAL_TIER_MAGIC,
        .slot_id = 7,
        .tier_commit_hash = TEST_HASH,
        .encoder_id_hash = ENC_A,
        .dim = 1536,
        .modality = .jepa,
        .dtype = .f16,
    };
    const b = h.encode();
    try testing.expectEqual(@as(usize, 64), b.len);
    try testing.expectEqualSlices(u8, "OVEC", b[0..4]);
    try testing.expectEqual(orbital.ORBITAL_TIER_MAGIC, std.mem.readInt(u32, b[8..12], .little));
    const d = try Ov1FileHeader.decode(&b);
    try testing.expectEqual(h.dim, d.dim);
    try testing.expectEqual(h.encoder_id_hash, d.encoder_id_hash);
    try testing.expectEqual(h.modality, d.modality);
    try testing.expectEqual(h.dtype, d.dtype);
    try testing.expectEqual(h.slot_id, d.slot_id);

    var bad = b;
    bad[33] ^= 0x01; // dim byte flip -> CRC mismatch
    try testing.expectError(error.InvalidOv1Header, Ov1FileHeader.decode(&bad));
    var bad_mod = h;
    bad_mod.dim = 0;
    const bz = bad_mod.encode(); // valid CRC but dim == 0
    try testing.expectError(error.InvalidOv1Header, Ov1FileHeader.decode(&bz));
    var bad_res = b;
    bad_res[50] = 1;
    std.mem.writeInt(u32, bad_res[60..64], std.hash.Crc32.hash(bad_res[0..60]), .little);
    try testing.expectError(error.InvalidOv1Header, Ov1FileHeader.decode(&bad_res));
}

test "recordStride byte math (1536D: f32 6160 B, f16 3088 B, i8_scaled 1556 B)" {
    try testing.expectEqual(@as(usize, 12 + 1536 * 4 + 4), recordStride(.f32, 1536));
    try testing.expectEqual(@as(usize, 12 + 1536 * 2 + 4), recordStride(.f16, 1536));
    try testing.expectEqual(@as(usize, 12 + 4 + 1536 + 4), recordStride(.i8_scaled, 1536));
}

test "DvecSlab: all dtypes append, CRC readback, reopen persistence & exact-match search" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpPath(&tmp);
    defer testing.allocator.free(dir);

    const dims = [_]u32{ 37, 64 };
    const dtypes = [_]VecDtype{ .f32, .f16, .i8_scaled };
    const tols = [_]f32{ 1e-6, 1e-3, 2e-2 };
    for (dims) |dim| {
        for (dtypes, tols) |dt, tol| {
            var name_buf: [128]u8 = undefined;
            const name = try std.fmt.bufPrint(&name_buf, "t_{d}_{d}.ov1", .{ dim, @intFromEnum(dt) });
            var vecs: [6][64]f32 = undefined;
            {
                var slab = try DvecSlab.openOrCreate(testing.allocator, dir, name, testCfg(dim, dt));
                defer slab.deinit();
                for (0..6) |i| {
                    fillVec(vecs[i][0..dim], i + 100 * dim);
                    const idx = try slab.append(@intCast(1000 + i), @intCast(i * 32), @intCast(i), vecs[i][0..dim]);
                    try testing.expectEqual(@as(u64, i), idx);
                }
                try testing.expectEqual(@as(u64, OV1_HEADER_SIZE + 6 * recordStride(dt, dim)), slab.fileBytes());
            }
            var slab = try DvecSlab.openOrCreate(testing.allocator, dir, name, testCfg(dim, dt));
            defer slab.deinit();
            try testing.expectEqual(@as(u64, 6), slab.count());
            var out: [64]f32 = undefined;
            for (0..6) |i| {
                const meta = try slab.readVector(i, &out);
                try testing.expectEqual(@as(u32, @intCast(1000 + i)), meta.record_id);
                try testing.expectEqual(@as(u32, @intCast(i * 32)), meta.start_tok);
                try testing.expectEqual(@as(u16, @intCast(i)), meta.flags);
                try testing.expect(cosine(out[0..dim], vecs[i][0..dim]) >= 1.0 - tol);
            }
            var hits: [8]Hit = undefined;
            const n = try slab.search(vecs[4][0..dim], .{ .top_k = 4, .query_encoder_id_hash = ENC_A, .query_modality = .vision }, &hits);
            try testing.expect(n >= 1);
            try testing.expectEqual(@as(u32, 1004), hits[0].record_id);
            try testing.expect(hits[0].score >= 1.0 - tol);
        }
    }
}

test "DvecSlab: fail-closed tier + space guards, invalid vectors, invalid names" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpPath(&tmp);
    defer testing.allocator.free(dir);

    // :8085 lossless => refused before any file is touched.
    var lossless = testCfg(16, .f32);
    lossless.tier_commit_hash = 0;
    try testing.expectError(error.LosslessTierForbidden, DvecSlab.openOrCreate(testing.allocator, dir, "a.ov1", lossless));
    var no_magic = testCfg(16, .f32);
    no_magic.tier_magic = 0;
    try testing.expectError(error.LosslessTierForbidden, DvecSlab.openOrCreate(testing.allocator, dir, "a.ov1", no_magic));
    try testing.expectError(error.InvalidDenseDim, DvecSlab.openOrCreate(testing.allocator, dir, "a.ov1", testCfg(0, .f32)));
    try testing.expectError(error.InvalidDenseDim, DvecSlab.openOrCreate(testing.allocator, dir, "a.ov1", testCfg(MAX_DIM + 1, .f32)));
    var no_enc = testCfg(16, .f32);
    no_enc.encoder_id_hash = 0;
    try testing.expectError(error.InvalidEncoderHash, DvecSlab.openOrCreate(testing.allocator, dir, "a.ov1", no_enc));
    try testing.expectError(error.InvalidFileName, DvecSlab.openOrCreate(testing.allocator, dir, "../evil.ov1", testCfg(16, .f32)));
    try testing.expectError(error.InvalidFileName, DvecSlab.openOrCreate(testing.allocator, dir, "..", testCfg(16, .f32)));
    tmp.dir.access("a.ov1", .{}) catch |e| try testing.expectEqual(error.FileNotFound, e);

    {
        var slab = try DvecSlab.openOrCreate(testing.allocator, dir, "s.ov1", testCfg(16, .f16));
        defer slab.deinit();
        var v: [16]f32 = undefined;
        fillVec(&v, 1);
        _ = try slab.append(1, 0, 0, &v);
        try testing.expectError(error.DenseSpaceMismatch, slab.append(2, 0, 0, v[0..15]));
        var nan_v = v;
        nan_v[3] = std.math.nan(f32);
        try testing.expectError(error.InvalidVector, slab.append(2, 0, 0, &nan_v));
        var inf_v = v;
        inf_v[0] = std.math.inf(f32);
        try testing.expectError(error.InvalidVector, slab.append(2, 0, 0, &inf_v));
        const zero_v = [_]f32{0.0} ** 16;
        try testing.expectError(error.InvalidVector, slab.append(2, 0, 0, &zero_v));
        try testing.expectEqual(@as(u64, 1), slab.count());

        var hits: [4]Hit = undefined;
        try testing.expectError(error.DenseSpaceMismatch, slab.search(&v, .{ .query_encoder_id_hash = ENC_B }, &hits));
        try testing.expectError(error.DenseSpaceMismatch, slab.search(&v, .{ .query_modality = .text }, &hits));
        try testing.expectError(error.DenseSpaceMismatch, slab.search(v[0..8], .{}, &hits));
        try testing.expectError(error.InvalidVector, slab.search(&zero_v, .{}, &hits));
    }

    // Reopen with any space field changed => DenseSpaceMismatch; tier changed => Ov1TierMismatch.
    var c_dim = testCfg(17, .f16);
    c_dim.dim = 17;
    try testing.expectError(error.DenseSpaceMismatch, DvecSlab.openOrCreate(testing.allocator, dir, "s.ov1", c_dim));
    var c_enc = testCfg(16, .f16);
    c_enc.encoder_id_hash = ENC_B;
    try testing.expectError(error.DenseSpaceMismatch, DvecSlab.openOrCreate(testing.allocator, dir, "s.ov1", c_enc));
    var c_mod = testCfg(16, .f16);
    c_mod.modality = .audio;
    try testing.expectError(error.DenseSpaceMismatch, DvecSlab.openOrCreate(testing.allocator, dir, "s.ov1", c_mod));
    try testing.expectError(error.DenseSpaceMismatch, DvecSlab.openOrCreate(testing.allocator, dir, "s.ov1", testCfg(16, .i8_scaled)));
    var c_slot = testCfg(16, .f16);
    c_slot.slot_id = 9;
    try testing.expectError(error.DenseSpaceMismatch, DvecSlab.openOrCreate(testing.allocator, dir, "s.ov1", c_slot));
    var c_tier = testCfg(16, .f16);
    c_tier.tier_commit_hash = TEST_HASH + 1;
    try testing.expectError(error.Ov1TierMismatch, DvecSlab.openOrCreate(testing.allocator, dir, "s.ov1", c_tier));

    // Header CRC corruption on disk => InvalidOv1Header.
    {
        const f = try tmp.dir.openFile("s.ov1", .{ .mode = .read_write });
        defer f.close();
        var b: [1]u8 = undefined;
        _ = try f.preadAll(&b, 24);
        b[0] ^= 0xFF;
        try f.pwriteAll(&b, 24);
    }
    try testing.expectError(error.InvalidOv1Header, DvecSlab.openOrCreate(testing.allocator, dir, "s.ov1", testCfg(16, .f16)));
}

test "DvecSlab: mid-file CRC corruption detected on readback and skipped by search" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpPath(&tmp);
    defer testing.allocator.free(dir);
    const dim: u32 = 24;
    var cfg = testCfg(dim, .i8_scaled);
    const stride = recordStride(.i8_scaled, dim);
    cfg.hot_ram_bytes = 2 * stride; // records 0..2 are cold (pread path)
    var vecs: [5][24]f32 = undefined;
    {
        var slab = try DvecSlab.openOrCreate(testing.allocator, dir, "c.ov1", cfg);
        defer slab.deinit();
        for (0..5) |i| {
            fillVec(&vecs[i], 7 + i);
            _ = try slab.append(@intCast(i), @intCast(i), 0, &vecs[i]);
        }
    }
    {
        const f = try tmp.dir.openFile("c.ov1", .{ .mode = .read_write });
        defer f.close();
        const off: u64 = OV1_HEADER_SIZE + 1 * stride + 20;
        var b: [1]u8 = undefined;
        _ = try f.preadAll(&b, off);
        b[0] ^= 0x5A;
        try f.pwriteAll(&b, off);
    }
    var slab = try DvecSlab.openOrCreate(testing.allocator, dir, "c.ov1", cfg);
    defer slab.deinit();
    try testing.expectEqual(@as(u64, 5), slab.count());
    var out: [24]f32 = undefined;
    try testing.expectError(error.CorruptRecord, slab.readVector(1, &out));
    _ = try slab.readVector(0, &out);
    _ = try slab.readVector(4, &out);
    var hits: [8]Hit = undefined;
    const n = try slab.search(&vecs[1], .{ .top_k = 8, .min_score = -1.0, .margin = std.math.inf(f32) }, &hits);
    try testing.expectEqual(@as(usize, 4), n);
    for (hits[0..n]) |h| try testing.expect(h.record_id != 1);
    try testing.expectEqual(@as(u64, 1), slab.corrupt_skipped);
    try testing.expectError(error.RecordIndexOutOfRange, slab.readVector(5, &out));
}

test "DvecSlab: truncated short tail + torn CRC tail record recovered, appends resume" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpPath(&tmp);
    defer testing.allocator.free(dir);
    const dim: u32 = 20;
    const cfg = testCfg(dim, .f32);
    const stride = recordStride(.f32, dim);
    var v: [20]f32 = undefined;
    {
        var slab = try DvecSlab.openOrCreate(testing.allocator, dir, "t.ov1", cfg);
        defer slab.deinit();
        for (0..5) |i| {
            fillVec(&v, 40 + i);
            _ = try slab.append(@intCast(i), @intCast(i), 0, &v);
        }
    }
    // 1. Short trailing partial record (crash mid-write).
    {
        const f = try tmp.dir.openFile("t.ov1", .{ .mode = .read_write });
        defer f.close();
        const garbage = [_]u8{0xAB} ** 37;
        try f.pwriteAll(&garbage, OV1_HEADER_SIZE + 5 * stride);
    }
    {
        var slab = try DvecSlab.openOrCreate(testing.allocator, dir, "t.ov1", cfg);
        defer slab.deinit();
        try testing.expectEqual(@as(u64, 5), slab.count());
        try testing.expectEqual(@as(u64, 37), slab.tail_bytes_truncated);
        try testing.expectEqual(@as(u64, OV1_HEADER_SIZE + 5 * stride), try slab.file.getEndPos());
        fillVec(&v, 99);
        try testing.expectEqual(@as(u64, 5), try slab.append(5, 5, 0, &v));
    }
    // 2. Full-stride but CRC-torn trailing record => dropped.
    {
        const f = try tmp.dir.openFile("t.ov1", .{ .mode = .read_write });
        defer f.close();
        const off: u64 = OV1_HEADER_SIZE + 5 * stride + 16;
        var b: [1]u8 = undefined;
        _ = try f.preadAll(&b, off);
        b[0] ^= 0xFF;
        try f.pwriteAll(&b, off);
    }
    var slab = try DvecSlab.openOrCreate(testing.allocator, dir, "t.ov1", cfg);
    defer slab.deinit();
    try testing.expectEqual(@as(u64, 5), slab.count());
    try testing.expectEqual(@as(usize, 1), slab.tail_records_repaired);
    try testing.expectEqual(@as(u64, OV1_HEADER_SIZE + 5 * stride), try slab.file.getEndPos());
    var out: [20]f32 = undefined;
    for (0..5) |i| _ = try slab.readVector(i, &out);
}

test "DvecSlab: as_of_tokens strict historical cutoff + adaptive margin cutoff" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpPath(&tmp);
    defer testing.allocator.free(dir);
    var slab = try DvecSlab.openOrCreate(testing.allocator, dir, "a.ov1", testCfg(8, .f32));
    defer slab.deinit();

    const base = [_]f32{ 1, 0, 0, 0, 0, 0, 0, 0 };
    const near = [_]f32{ 0.95, 0.312, 0, 0, 0, 0, 0, 0 }; // cos ~= 0.950
    const mid = [_]f32{ 0.6, 0.8, 0, 0, 0, 0, 0, 0 }; // cos = 0.6
    const far = [_]f32{ 0, 0, 1, 0, 0, 0, 0, 0 }; // cos = 0
    _ = try slab.append(10, 100, 0, &base);
    _ = try slab.append(11, 200, 0, &near);
    _ = try slab.append(12, 300, 0, &mid);
    _ = try slab.append(13, 400, 0, &far);
    _ = try slab.append(14, 500, 0, &base); // future duplicate of `base`

    var hits: [8]Hit = undefined;
    // margin 0.08 keeps {14, 10, 11} (1.0, 1.0, 0.95), drops mid 0.6 & far 0.0.
    var n = try slab.search(&base, .{ .top_k = 8 }, &hits);
    try testing.expectEqual(@as(usize, 3), n);
    try testing.expectEqual(@as(u32, 10), hits[0].record_id); // tie => lower record_id first
    try testing.expectEqual(@as(u32, 14), hits[1].record_id);
    try testing.expectEqual(@as(u32, 11), hits[2].record_id);

    // as_of 250 => only records with start_tok < 250 (never leaks 14 @ 500).
    n = try slab.search(&base, .{ .top_k = 8, .as_of_tokens = 250 }, &hits);
    try testing.expectEqual(@as(usize, 2), n);
    try testing.expectEqual(@as(u32, 10), hits[0].record_id);
    try testing.expectEqual(@as(u32, 11), hits[1].record_id);
    n = try slab.search(&base, .{ .top_k = 8, .as_of_tokens = 100 }, &hits);
    try testing.expectEqual(@as(usize, 0), n);

    // Best score below min_score => 0 hits.
    const ortho = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 1 };
    n = try slab.search(&ortho, .{ .top_k = 8 }, &hits);
    try testing.expectEqual(@as(usize, 0), n);
    // Disabled margin => min_score floor only.
    n = try slab.search(&base, .{ .top_k = 8, .min_score = 0.5, .margin = std.math.inf(f32) }, &hits);
    try testing.expectEqual(@as(usize, 4), n);
}

test "DvecSlab: bounded hot RAM ring (16 MiB default) evicts to NVMe and reads back exactly" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpPath(&tmp);
    defer testing.allocator.free(dir);

    // Default 16 MiB window for ViT-G/14-class 1536D i8_scaled => 16 MiB / 1556 B = 10,782 records.
    {
        var big = try DvecSlab.openOrCreate(testing.allocator, dir, "big.ov1", testCfg(1536, .i8_scaled));
        defer big.deinitAndUnlink();
        try testing.expectEqual(@as(usize, (16 * 1024 * 1024) / 1556), big.hotCapacity());
        try testing.expect(big.hot_buf.len <= DEFAULT_HOT_RAM_BYTES);
        try testing.expect(big.ramBytes() <= DEFAULT_HOT_RAM_BYTES + DEFAULT_COLD_SCAN_BYTES + 8 * 1024);
    }
    tmp.dir.access("big.ov1", .{}) catch |e| try testing.expectEqual(error.FileNotFound, e);

    const dim: u32 = 32;
    var cfg = testCfg(dim, .f16);
    const stride = recordStride(.f16, dim);
    cfg.hot_ram_bytes = 3 * stride;
    cfg.cold_scan_bytes = 2 * stride + 1; // forces multi-chunk cold streaming
    var vecs: [10][32]f32 = undefined;
    {
        var slab = try DvecSlab.openOrCreate(testing.allocator, dir, "ring.ov1", cfg);
        defer slab.deinit();
        const ram0 = slab.ramBytes();
        for (0..10) |i| {
            fillVec(&vecs[i], 500 + i);
            _ = try slab.append(@intCast(i), @intCast(i * 10), 0, &vecs[i]);
            try testing.expectEqual(ram0, slab.ramBytes()); // RSS never grows with record count
        }
        try testing.expectEqual(@as(usize, 3), slab.hot_count);
        try testing.expectEqual(@as(usize, 3 * stride), slab.hot_buf.len);
        var out: [32]f32 = undefined;
        for (0..10) |i| {
            const meta = try slab.readVector(i, &out);
            try testing.expectEqual(@as(u32, @intCast(i)), meta.record_id);
            try testing.expect(cosine(&out, &vecs[i]) >= 0.999);
        }
        // Cold record (idx 2) and hot record (idx 8) are both found by search.
        var hits: [4]Hit = undefined;
        var n = try slab.search(&vecs[2], .{ .top_k = 4 }, &hits);
        try testing.expect(n >= 1);
        try testing.expectEqual(@as(u32, 2), hits[0].record_id);
        n = try slab.search(&vecs[8], .{ .top_k = 4 }, &hits);
        try testing.expect(n >= 1);
        try testing.expectEqual(@as(u32, 8), hits[0].record_id);
    }
    // Reopen warms the ring with the newest 3 records from disk.
    var slab = try DvecSlab.openOrCreate(testing.allocator, dir, "ring.ov1", cfg);
    defer slab.deinit();
    try testing.expectEqual(@as(usize, 3), slab.hot_count);
    try testing.expect(slab.hotSlice(7) != null);
    try testing.expect(slab.hotSlice(6) == null);
    var out: [32]f32 = undefined;
    for (0..10) |i| {
        _ = try slab.readVector(i, &out);
        try testing.expect(cosine(&out, &vecs[i]) >= 0.999);
    }
}

test "DvecSlab: overflow-safe spill_max_bytes accounting" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpPath(&tmp);
    defer testing.allocator.free(dir);
    const dim: u32 = 16;
    const stride = recordStride(.i8_scaled, dim);
    var cfg = testCfg(dim, .i8_scaled);
    cfg.spill_max_bytes = OV1_HEADER_SIZE + 2 * stride;
    var v: [16]f32 = undefined;
    fillVec(&v, 3);
    {
        var slab = try DvecSlab.openOrCreate(testing.allocator, dir, "cap.ov1", cfg);
        defer slab.deinit();
        _ = try slab.append(1, 0, 0, &v);
        _ = try slab.append(2, 1, 0, &v);
        try testing.expectError(error.SpillSizeLimitExceeded, slab.append(3, 2, 0, &v));
        try testing.expectEqual(@as(u64, 2), slab.count());
        try testing.expectEqual(@as(u64, OV1_HEADER_SIZE + 2 * stride), try slab.file.getEndPos());
    }
    // Reopen with a smaller cap than the existing file: reads OK, appends refused (no wrap).
    cfg.spill_max_bytes = OV1_HEADER_SIZE + stride;
    {
        var slab = try DvecSlab.openOrCreate(testing.allocator, dir, "cap.ov1", cfg);
        defer slab.deinit();
        try testing.expectEqual(@as(u64, 2), slab.count());
        try testing.expectError(error.SpillSizeLimitExceeded, slab.append(3, 2, 0, &v));
    }
    cfg.spill_max_bytes = std.math.maxInt(u64);
    var slab = try DvecSlab.openOrCreate(testing.allocator, dir, "cap.ov1", cfg);
    defer slab.deinit();
    _ = try slab.append(3, 2, 0, &v);
    try testing.expectEqual(@as(u64, 3), slab.count());
    // Create refuses a cap that cannot even hold the header, WITHOUT leaving a file behind.
    var tiny = testCfg(dim, .i8_scaled);
    tiny.spill_max_bytes = OV1_HEADER_SIZE - 1;
    try testing.expectError(error.SpillSizeLimitExceeded, DvecSlab.openOrCreate(testing.allocator, dir, "tiny.ov1", tiny));
    try testing.expectError(error.FileNotFound, tmp.dir.access("tiny.ov1", .{}));
}

test "DvecSlab: hardened open (0o600, no symlinked file/dir, regular files only, exclusive lock)" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpPath(&tmp);
    defer testing.allocator.free(dir);

    // Pre-existing world-readable file is tightened to owner-only 0o600.
    {
        const f = try tmp.dir.createFile("wide.ov1", .{ .mode = 0o644 });
        f.close();
        try std.posix.fchmodat(tmp.dir.fd, "wide.ov1", 0o644, 0);
    }
    {
        var slab = try DvecSlab.openOrCreate(testing.allocator, dir, "wide.ov1", testCfg(8, .f32));
        defer slab.deinit();
        const st = try std.posix.fstat(slab.file.handle);
        try testing.expectEqual(@as(u32, 0o600), @as(u32, @intCast(st.mode)) & 0o777);
        // Second opener on the same file is refused while the first holds the flock.
        try testing.expectError(error.SlabFileLocked, DvecSlab.openOrCreate(testing.allocator, dir, "wide.ov1", testCfg(8, .f32)));
    }
    {
        var slab = try DvecSlab.openOrCreate(testing.allocator, dir, "fresh.ov1", testCfg(8, .f32));
        defer slab.deinit();
        const st = try std.posix.fstat(slab.file.handle);
        try testing.expectEqual(@as(u32, 0o600), @as(u32, @intCast(st.mode)) & 0o777);
    }

    // Symlinked file target is rejected (and the target is never created/modified).
    try tmp.dir.symLink("victim.ov1", "link.ov1", .{});
    try testing.expectError(error.InvalidSpillPath, DvecSlab.openOrCreate(testing.allocator, dir, "link.ov1", testCfg(8, .f32)));
    try testing.expectError(error.FileNotFound, tmp.dir.access("victim.ov1", .{}));

    // Symlinked directory is rejected.
    try tmp.dir.makeDir("real_dir");
    try tmp.dir.symLink("real_dir", "dir_link", .{ .is_directory = true });
    const link_dir = try std.fs.path.join(testing.allocator, &.{ dir, "dir_link" });
    defer testing.allocator.free(link_dir);
    try testing.expectError(error.InvalidSpillPath, DvecSlab.openOrCreate(testing.allocator, link_dir, "x.ov1", testCfg(8, .f32)));
    try testing.expectError(error.FileNotFound, tmp.dir.access("real_dir/x.ov1", .{}));

    // Non-regular target (a directory named like a slab) is rejected.
    try tmp.dir.makeDir("adir.ov1");
    try testing.expectError(error.InvalidSpillPath, DvecSlab.openOrCreate(testing.allocator, dir, "adir.ov1", testCfg(8, .f32)));

    // Group/other-accessible spill directory is rejected fail-closed.
    try tmp.dir.makeDir("wide_dir");
    try std.posix.fchmodat(tmp.dir.fd, "wide_dir", 0o755, 0);
    const wide_dir = try std.fs.path.join(testing.allocator, &.{ dir, "wide_dir" });
    defer testing.allocator.free(wide_dir);
    try testing.expectError(error.InsecureSpillDirPermissions, DvecSlab.openOrCreate(testing.allocator, wide_dir, "x.ov1", testCfg(8, .f32)));
    try testing.expectError(error.FileNotFound, tmp.dir.access("wide_dir/x.ov1", .{}));
}

test "searchSameSpace merges raw cosines only within one encoder space" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpPath(&tmp);
    defer testing.allocator.free(dir);
    var a = try DvecSlab.openOrCreate(testing.allocator, dir, "a.ov1", testCfg(8, .f32));
    defer a.deinit();
    var cfg_b = testCfg(8, .f16);
    cfg_b.slot_id = 4;
    var b = try DvecSlab.openOrCreate(testing.allocator, dir, "b.ov1", cfg_b);
    defer b.deinit();
    var cfg_x = testCfg(8, .f32);
    cfg_x.encoder_id_hash = ENC_B;
    var x = try DvecSlab.openOrCreate(testing.allocator, dir, "x.ov1", cfg_x);
    defer x.deinit();

    const q = [_]f32{ 1, 0, 0, 0, 0, 0, 0, 0 };
    _ = try a.append(1, 0, 0, &[_]f32{ 0.9, 0.436, 0, 0, 0, 0, 0, 0 });
    _ = try b.append(2, 0, 0, &q);
    _ = try x.append(3, 0, 0, &q);

    var hits: [4]Hit = undefined;
    const n = try searchSameSpace(&.{ &a, &b }, &q, .{ .top_k = 4, .margin = 0.2 }, &hits);
    try testing.expectEqual(@as(usize, 2), n);
    try testing.expectEqual(@as(u32, 2), hits[0].record_id);
    try testing.expectEqual(@as(u16, 1), hits[0].source);
    try testing.expectEqual(@as(u32, 1), hits[1].record_id);
    try testing.expectEqual(@as(u16, 0), hits[1].source);
    try testing.expectError(error.DenseSpaceMismatch, searchSameSpace(&.{ &a, &x }, &q, .{}, &hits));
}

test "fuseRrf: weighted cross-space RRF (k=60) by rank only, dedup, skip bad weights" {
    const vision = [_]Hit{
        .{ .record_id = 7, .start_tok = 70, .score = 0.99 },
        .{ .record_id = 5, .start_tok = 50, .score = 0.98 },
        .{ .record_id = 7, .start_tok = 70, .score = 0.97 }, // duplicate => ignored
        .{ .record_id = 9, .start_tok = 90, .score = 0.10 },
    };
    const text_bm25 = [_]Hit{
        .{ .record_id = 5, .start_tok = 50, .score = 31.0 }, // raw BM25 scale never mixed
        .{ .record_id = 2, .start_tok = 20, .score = 12.0 },
    };
    const junk = [_]Hit{.{ .record_id = 1, .start_tok = 0, .score = 1.0 }};
    var out: [8]FusedHit = undefined;
    const n = try fuseRrf(testing.allocator, &.{
        .{ .modality = .vision, .encoder_id_hash = ENC_A, .weight = 1.0, .hits = &vision },
        .{ .modality = .text, .encoder_id_hash = ENC_B, .weight = 1.0, .hits = &text_bm25 },
        .{ .modality = .audio, .encoder_id_hash = 3, .weight = std.math.nan(f32), .hits = &junk },
        .{ .modality = .jepa, .encoder_id_hash = 4, .weight = 0.0, .hits = &junk },
    }, 60.0, &out);
    try testing.expectEqual(@as(usize, 4), n);
    // r5: 1/62 + 1/61 ; r7: 1/61 ; r2: 1/62 ; r9: 1/63
    try testing.expectEqual(@as(u32, 5), out[0].record_id);
    try testing.expectEqual(@as(u8, 2), out[0].n_sources);
    try testing.expectEqual(@as(u32, 1), out[0].best_rank);
    try testing.expectApproxEqAbs(@as(f32, 1.0 / 62.0 + 1.0 / 61.0), out[0].score, 1e-6);
    try testing.expectEqual(@as(u32, 7), out[1].record_id);
    try testing.expectEqual(@as(u32, 2), out[2].record_id);
    try testing.expectEqual(@as(u32, 9), out[3].record_id);
    try testing.expectApproxEqAbs(@as(f32, 1.0 / 63.0), out[3].score, 1e-6);
    for (out[0..n]) |f| try testing.expect(f.record_id != 1);

    // Weighting flips the order; invalid k_rrf falls back to 60.
    const n2 = try fuseRrf(testing.allocator, &.{
        .{ .modality = .vision, .encoder_id_hash = ENC_A, .weight = 0.1, .hits = &vision },
        .{ .modality = .text, .encoder_id_hash = ENC_B, .weight = 5.0, .hits = &text_bm25 },
    }, -1.0, &out);
    try testing.expectEqual(@as(usize, 4), n2);
    try testing.expectEqual(@as(u32, 5), out[0].record_id);
    try testing.expectEqual(@as(u32, 2), out[1].record_id);
    try testing.expectApproxEqAbs(@as(f32, 5.0 / 62.0), out[1].score, 1e-6);
}

test "formatSlabFileName + session id validation + deinitAndUnlink" {
    var buf: [160]u8 = undefined;
    const name = try formatSlabFileName(&buf, "proof_99m", .vision, 0x1234_5678_9ABC_DEF0);
    try testing.expectEqualStrings("orb_sess_proof_99m.dvec_vision_9abcdef0.ov1", name);
    try testing.expectError(error.InvalidSessionId, formatSlabFileName(&buf, "bad/id", .text, 1));
    try testing.expectError(error.InvalidSessionId, formatSlabFileName(&buf, "", .text, 1));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpPath(&tmp);
    defer testing.allocator.free(dir);
    var slab = try DvecSlab.openOrCreate(testing.allocator, dir, name, testCfg(8, .f32));
    _ = try slab.append(1, 0, 0, &[_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 });
    try tmp.dir.access(name, .{});
    slab.deinitAndUnlink();
    try testing.expectError(error.FileNotFound, tmp.dir.access(name, .{}));
}
