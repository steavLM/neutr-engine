// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_orbital_persist.zig — Phase 3 Feature #3: Restart-Safe mmap Disk
// Persistence & LRU Session Catalog for Engine-Native Episodic Memory
// (`ORB1` + `ORB2` + FP16 `dense.f16`).
// (:8086 Superluminal ONLY; strictly forbidden on :8085 lossless).
// =============================================================================
// On-disk per-tenant directory layout (0o700 dirs, O_NOFOLLOW | 0o600 files):
//   <persist_dir>/<owner_hash_hex16>/<sanitized_session_id>/
//     meta.bin       — Fixed-header LE binary metadata + ORB1/ORB2 sealed size
//                      & IEEE CRC32 + pinned_ids + trailing IEEE CRC32 (atomic
//                      temp+fsync+rename).
//     records.orb1   — Append-only CRC32-framed ORB1 record & mutation log
//                      (RECORD / TOMBSTONE / PIN / SUPERSEDE), kept intact on
//                      shutdown and verified fail-closed on startup reload.
//     media.orb2     — ORB2 multimodal blob/tensor sidecar (64 B "ORB2" header
//                      + 80 B framed records + per-frame CRC32, matching
//                      glimmer_orbital_orb2.zig), kept intact on shutdown and
//                      verified frame-by-frame fail-closed on startup reload.
//     dense.f16      — 64 B LE header ("ORBD", version=1, dim, count, crc32)
//                      + flat IEEE-754 FP16 [count * dim]f16 slab (mmap-able
//                      directly from NVMe with O(1) cold-boot load & 0 heap
//                      copy!), paired with `dense.ids` ([count]u32 LE record IDs
//                      with 16 B header+CRC32).
//
// Lifecycle & Security Guarantees:
//   - Normal shutdown (`flushAndKeepOnShutdown`) fsyncs and KEEPS `records.orb1`,
//     `media.orb2`, `dense.f16`, `dense.ids`, and `meta.bin` on disk.
//   - Startup reload (`scanCatalog` / `loadSessionFromDisk`) enforces strict
//     fail-closed checksum verification across `meta.bin`, `records.orb1`,
//     `media.orb2`, and `dense.f16`, plus strict `owner_hash` matching.
//   - Files are deleted ONLY on an explicit `deleteSessionDir` (triggered solely
//     by explicit `DELETE /v1/orbital/sessions/{id}`).
//   - Disk catalog supports up to MAX_PERSISTED_SESSIONS = 16,384 sessions at
//     0 B idle RAM and 0 B idle GPU VRAM; hot RAM LRU caps at <= 256 sessions.
// =============================================================================

const std = @import("std");
const builtin = @import("builtin");

extern "c" fn geteuid() std.posix.uid_t;

fn currentEuid() std.posix.uid_t {
    if (builtin.os.tag == .linux) return std.os.linux.geteuid();
    return geteuid();
}

// =============================================================================
// 1. Wire Constants, Flags, and Limits
// =============================================================================

pub const META_MAGIC: [4]u8 = .{ 'O', 'R', 'B', 'M' };
pub const META_VERSION: u32 = 1;
pub const META_VERSION_V2: u32 = 2;
pub const META_VERSION_V3: u32 = 3;
pub const REC_MAGIC: [4]u8 = .{ 'O', 'R', 'B', 'P' };
pub const REC_VERSION_V1: u8 = 1;
pub const REC_VERSION_V2: u8 = 2;
pub const REC_VERSION: u8 = REC_VERSION_V2;
pub const DENSE_MAGIC: [4]u8 = .{ 'O', 'R', 'B', 'D' };
pub const DENSE_VERSION: u32 = 1;
pub const DENSE_HEADER_SIZE: usize = 64;
pub const DENSE_IDS_MAGIC: [4]u8 = .{ 'O', 'R', 'B', 'I' };
pub const DENSE_IDS_HEADER_SIZE: usize = 16;

// Per-user configurable rolling circular ORB1 segment constants
pub const MIN_ROLLING_WINDOW_TOKENS: u64 = 1024;
pub const MAX_ROLLING_WINDOW_TOKENS: u64 = 100_000_000;
pub const DEFAULT_ROLLING_SEGMENT_TOKENS: u64 = 1_000_000;
pub const MIN_ROLLING_SEGMENT_TOKENS: u64 = 256;
pub const MAX_ROLLING_SEGMENT_TOKENS: u64 = 10_000_000;
pub const ROLLING_FLAG_LIVE_AUTO_INGEST: u32 = 1 << 0;
pub const RING_DIR_NAME: []const u8 = "ring";

// Exact ORB2 sidecar wire constants (mirroring glimmer_orbital_orb2.zig)
pub const ORB2_FILE_MAGIC: [4]u8 = .{ 'O', 'R', 'B', '2' };
pub const ORB2_FRAME_MAGIC: u32 = 0x3242_524F; // "ORB2" LE
pub const ORB2_VERSION: u32 = 1;
pub const ORB2_TIER_MAGIC: u32 = 0x4F52_4253; // "ORBS"
pub const ORB2_FILE_HEADER_SIZE: usize = 64;
pub const ORB2_FRAME_HEADER_SIZE: usize = 80;
pub const ORB2_REC_CRC_SIZE: usize = 4;
pub const ORB2_MAX_PAYLOAD_BYTES: u64 = 256 * 1024 * 1024;
pub const ORB2_PROV_UNTRUSTED_EXTERNAL: u8 = 2;
pub const ORB2_PROV_RECALLED_STALE_KV: u8 = 5;
pub const ORB2_FLAG_VIDEO: u8 = 1 << 0;

pub const MAX_SESSION_ID_LEN: usize = 64;
pub const MAX_PINNED_IDS: usize = 256;
pub const MAX_RECORD_TEXT_BYTES: usize = 64 * 1024;
pub const MAX_DENSE_DIM: u32 = 4096;
pub const NO_SUPERSEDE: u32 = 0xFFFF_FFFF;

pub const DEFAULT_MAX_HOT_RAM_SESSIONS: usize = 256;
pub const MAX_PERSISTED_SESSIONS: usize = 16_384;

pub const META_FILE_NAME: []const u8 = "meta.bin";
pub const RECORDS_FILE_NAME: []const u8 = "records.orb1";
pub const ERA_CHRONICLE_FILE_NAME: []const u8 = "era_chronicle.orb1";
pub const ORB2_FILE_NAME: []const u8 = "media.orb2";
pub const DENSE_FILE_NAME: []const u8 = "dense.f16";
pub const DENSE_IDS_FILE_NAME: []const u8 = "dense.ids";

const STREAM_BUF_BYTES: usize = 64 * 1024;

pub const RecordFlag = struct {
    pub const PINNED: u32 = 1 << 0;
    pub const TOMBSTONED: u32 = 1 << 1;
    pub const SUPERSEDED: u32 = 1 << 2;
    pub const ERA_CHRONICLE: u32 = 1 << 3;
};

pub const FrameKind = enum(u8) {
    record = 1,
    tombstone = 2,
    pin_flag = 3,
    supersede_edge = 4,
};

pub const PersistError = error{
    InvalidSessionId,
    InvalidPath,
    InsecurePermissions,
    InsecureOwner,
    NotRegularFile,
    CorruptMetaHeader,
    CorruptMetaCrc,
    CorruptRecordFrame,
    CorruptOrb1Crc,
    MissingOrb1File,
    CorruptOrb2Header,
    CorruptOrb2Frame,
    CorruptOrb2Crc,
    MissingOrb2File,
    CorruptDenseHeader,
    CorruptDenseCrc,
    DenseDimMismatch,
    InvalidDenseDim,
    InvalidVector,
    RecordTextTooLarge,
    TooManyPinnedIds,
    CatalogFull,
    SessionNotFound,
    MmapFailed,
};

// =============================================================================
// 2. Data Structures
// =============================================================================

pub const SessionMeta = struct {
    session_id_len: u16 = 0,
    session_id_buf: [MAX_SESSION_ID_LEN]u8 = [_]u8{0} ** MAX_SESSION_ID_LEN,
    owner_hash: [32]u8 = [_]u8{0} ** 32,
    total_tokens: u64 = 0,
    record_count: u32 = 0,
    last_access_ns: i128 = 0,
    orb1_bytes: u64 = 0,
    orb1_crc32: u32 = 0,
    orb2_bytes: u64 = 0,
    orb2_crc32: u32 = 0,
    orb2_frame_count: u32 = 0,
    orb2_tier_commit_hash: u64 = 0,
    // Per-user configurable rolling circular ORB1 window (encoded in meta.bin v2/v3)
    rolling_window_tokens: u64 = 0,
    rolling_segment_tokens: u64 = DEFAULT_ROLLING_SEGMENT_TOKENS,
    rolling_floor_tokens: u64 = 0,
    rolling_evicted_records: u64 = 0,
    rolling_segments_unlinked: u64 = 0,
    rolling_flags: u32 = 0,
    // Tier-3 Logarithmic Era Chronicle for 100M -> 1T+ scaling (encoded in meta.bin v3)
    era_chronicle_count: u64 = 0,
    era_compacted_tokens: u64 = 0,
    era_chronicle_bytes: u64 = 0,
    era_chronicle_crc32: u32 = 0,
    pinned_count: u16 = 0,
    pinned_ids: [MAX_PINNED_IDS]u32 = [_]u32{0} ** MAX_PINNED_IDS,

    pub fn init(session_id: []const u8, owner_hash: [32]u8) PersistError!SessionMeta {
        try validateSessionId(session_id);
        var m = SessionMeta{
            .owner_hash = owner_hash,
            .last_access_ns = std.time.nanoTimestamp(),
        };
        @memcpy(m.session_id_buf[0..session_id.len], session_id);
        m.session_id_len = @intCast(session_id.len);
        return m;
    }

    pub fn sessionId(self: *const SessionMeta) []const u8 {
        const n = @min(@as(usize, self.session_id_len), MAX_SESSION_ID_LEN);
        return self.session_id_buf[0..n];
    }

    pub fn addPinned(self: *SessionMeta, rec_id: u32) PersistError!void {
        for (self.pinned_ids[0..self.pinned_count]) |id| {
            if (id == rec_id) return;
        }
        if (self.pinned_count >= MAX_PINNED_IDS) return error.TooManyPinnedIds;
        self.pinned_ids[self.pinned_count] = rec_id;
        self.pinned_count += 1;
    }

    pub fn removePinned(self: *SessionMeta, rec_id: u32) void {
        var i: usize = 0;
        while (i < self.pinned_count) : (i += 1) {
            if (self.pinned_ids[i] == rec_id) {
                var j = i;
                while (j + 1 < self.pinned_count) : (j += 1) {
                    self.pinned_ids[j] = self.pinned_ids[j + 1];
                }
                self.pinned_count -= 1;
                self.pinned_ids[self.pinned_count] = 0;
                return;
            }
        }
    }

    pub fn pinnedSlice(self: *const SessionMeta) []const u32 {
        return self.pinned_ids[0..@min(@as(usize, self.pinned_count), MAX_PINNED_IDS)];
    }
};

pub const PersistedRecord = struct {
    rec_id: u32,
    role: u8,
    prov_level: u8,
    start_tok: u32,
    tok_len: u32,
    flags: u32 = 0,
    superseded_by: u32 = NO_SUPERSEDE,
    /// Exact monotonic u64 end-token upper bound (derived from segment index when replayed
    /// from `ring/seg_XXXXXXXX.orb1` so rolling sessions past 100M->1B+ lifetime tokens
    /// never suffer u32 wraparound on restart!).
    abs_end_tok: u64 = 0,
    text: []u8,
};

pub const Orb1VerifyResult = struct {
    file_bytes: u64 = 0,
    file_crc32: u32 = 0,
    frame_count: u32 = 0,
};

pub const Orb2VerifyResult = struct {
    file_bytes: u64 = 0,
    file_crc32: u32 = 0,
    frame_count: u32 = 0,
    slot_id: u32 = 0,
    tier_commit_hash: u64 = 0,
};

pub const DenseHeader = struct {
    magic: [4]u8 = DENSE_MAGIC,
    version: u32 = DENSE_VERSION,
    dim: u32 = 0,
    count: u32 = 0,
    payload_bytes: u64 = 0,
    payload_crc32: u32 = 0,
    header_crc32: u32 = 0,
};

/// Zero-copy read-only mmap view of `dense.f16` (IEEE-754 FP16 flat slab `[count * dim]f16`)
/// plus its matching `record_ids` slice (`[count]u32`). O(1) cold-boot load, 0 heap copy
/// of the vector matrix!
pub const MmapDenseSlab = struct {
    allocator: std.mem.Allocator,
    mapped: ?[]align(std.heap.page_size_min) u8 = null,
    dim: u32 = 0,
    count: u32 = 0,
    record_ids: []u32 = &.{},

    pub fn deinit(self: *MmapDenseSlab) void {
        if (self.mapped) |buf| {
            std.posix.munmap(buf);
            self.mapped = null;
        }
        if (self.record_ids.len > 0) {
            self.allocator.free(self.record_ids);
            self.record_ids = &.{};
        }
        self.dim = 0;
        self.count = 0;
    }

    pub fn isEmpty(self: *const MmapDenseSlab) bool {
        return self.count == 0 or self.dim == 0 or self.mapped == null;
    }

    /// Raw little-endian f16 slice for row `row_idx` (zero-copy direct from mmap!).
    pub fn rowBytes(self: *const MmapDenseSlab, row_idx: usize) ?[]const u8 {
        const m = self.mapped orelse return null;
        if (row_idx >= self.count or self.dim == 0) return null;
        const row_b: usize = @as(usize, self.dim) * 2;
        const off = DENSE_HEADER_SIZE + row_idx * row_b;
        if (off + row_b > m.len) return null;
        return m[off .. off + row_b];
    }

    /// Decodes row `row_idx` from IEEE FP16 directly into `out_f32[0..dim]`.
    pub fn readRowF32(self: *const MmapDenseSlab, row_idx: usize, out_f32: []f32) bool {
        const rb = self.rowBytes(row_idx) orelse return false;
        if (out_f32.len < self.dim) return false;
        const d: usize = @intCast(self.dim);
        for (0..d) |i| {
            const bits = std.mem.readInt(u16, rb[i * 2 ..][0..2], .little);
            const h: f16 = @bitCast(bits);
            out_f32[i] = @floatCast(h);
        }
        return true;
    }

    /// Computes cosine similarity (dot product of L2-normalized query_f32 against mmap FP16 row).
    pub fn dotRowF32(self: *const MmapDenseSlab, row_idx: usize, query_f32: []const f32) f32 {
        const rb = self.rowBytes(row_idx) orelse return -2.0;
        const d: usize = @intCast(self.dim);
        if (query_f32.len < d) return -2.0;
        var acc0: f32 = 0.0;
        var acc1: f32 = 0.0;
        var acc2: f32 = 0.0;
        var acc3: f32 = 0.0;
        var i: usize = 0;
        while (i + 4 <= d) : (i += 4) {
            const h0: f16 = @bitCast(std.mem.readInt(u16, rb[i * 2 ..][0..2], .little));
            const h1: f16 = @bitCast(std.mem.readInt(u16, rb[(i + 1) * 2 ..][0..2], .little));
            const h2: f16 = @bitCast(std.mem.readInt(u16, rb[(i + 2) * 2 ..][0..2], .little));
            const h3: f16 = @bitCast(std.mem.readInt(u16, rb[(i + 3) * 2 ..][0..2], .little));
            acc0 += @as(f32, @floatCast(h0)) * query_f32[i];
            acc1 += @as(f32, @floatCast(h1)) * query_f32[i + 1];
            acc2 += @as(f32, @floatCast(h2)) * query_f32[i + 2];
            acc3 += @as(f32, @floatCast(h3)) * query_f32[i + 3];
        }
        var sum = (acc0 + acc1) + (acc2 + acc3);
        while (i < d) : (i += 1) {
            const h: f16 = @bitCast(std.mem.readInt(u16, rb[i * 2 ..][0..2], .little));
            sum += @as(f32, @floatCast(h)) * query_f32[i];
        }
        return sum;
    }

    pub fn recordIdAt(self: *const MmapDenseSlab, row_idx: usize) ?u32 {
        if (row_idx >= self.count) return null;
        if (row_idx < self.record_ids.len) return self.record_ids[row_idx];
        return @intCast(row_idx);
    }
};

pub const LoadedSession = struct {
    allocator: std.mem.Allocator,
    meta: SessionMeta,
    records: std.ArrayList(PersistedRecord),
    dense: MmapDenseSlab,
    orb1_bytes: u64 = 0,
    orb1_crc32: u32 = 0,
    orb2_present: bool = false,
    orb2_bytes: u64 = 0,
    orb2_crc32: u32 = 0,
    orb2_frame_count: u32 = 0,
    orb2_tier_commit_hash: u64 = 0,

    pub fn deinit(self: *LoadedSession) void {
        for (self.records.items) |r| {
            self.allocator.free(r.text);
        }
        self.records.deinit();
        self.dense.deinit();
    }
};

pub const CatalogEntry = struct {
    owner_hex16: [16]u8,
    owner_hash: [32]u8,
    session_id: []u8,
    total_tokens: u64,
    record_count: u32,
    orb2_present: bool = false,
    orb2_frame_count: u32 = 0,
    last_access_ns: i128,
    hot: bool = false,
};

pub const ScanCatalogDetailedResult = struct {
    entries: std.ArrayList(CatalogEntry),
    rejected_corrupt: usize = 0,
    rejected_owner: usize = 0,

    pub fn deinit(self: *ScanCatalogDetailedResult, allocator: std.mem.Allocator) void {
        deinitCatalogList(allocator, &self.entries);
    }
};

// =============================================================================
// 3. Path Hygiene, Sanitization & Hardened File Primitives (O_NOFOLLOW | 0o600)
// =============================================================================

pub fn validateSessionId(id: []const u8) PersistError!void {
    if (id.len == 0 or id.len > MAX_SESSION_ID_LEN) return error.InvalidSessionId;
    for (id) |c| {
        const ok = std.ascii.isAlphanumeric(c) or c == '_' or c == '-';
        if (!ok) return error.InvalidSessionId;
    }
}

pub fn ownerHashHex16(owner_hash: [32]u8) [16]u8 {
    const hex_chars = "0123456789abcdef";
    var out: [16]u8 = undefined;
    for (0..8) |i| {
        out[i * 2] = hex_chars[owner_hash[i] >> 4];
        out[i * 2 + 1] = hex_chars[owner_hash[i] & 0x0F];
    }
    return out;
}

pub fn sessionDirPathAlloc(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    owner_hash: [32]u8,
    session_id: []const u8,
) ![]u8 {
    if (persist_dir.len == 0 or std.mem.indexOfScalar(u8, persist_dir, 0) != null) return error.InvalidPath;
    try validateSessionId(session_id);
    const hex16 = ownerHashHex16(owner_hash);
    return std.fs.path.join(allocator, &.{ persist_dir, &hex16, session_id });
}

pub fn ensureSessionDir(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    owner_hash: [32]u8,
    session_id: []const u8,
) ![]u8 {
    const sdir = try sessionDirPathAlloc(allocator, persist_dir, owner_hash, session_id);
    errdefer allocator.free(sdir);
    try ensurePrivateDir(persist_dir);
    const hex16 = ownerHashHex16(owner_hash);
    const odir = try std.fs.path.join(allocator, &.{ persist_dir, &hex16 });
    defer allocator.free(odir);
    try ensurePrivateDir(odir);
    try ensurePrivateDir(sdir);
    return sdir;
}

pub fn orb1FilePathAlloc(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    owner_hash: [32]u8,
    session_id: []const u8,
) ![]u8 {
    const sdir = try sessionDirPathAlloc(allocator, persist_dir, owner_hash, session_id);
    defer allocator.free(sdir);
    return std.fs.path.join(allocator, &.{ sdir, RECORDS_FILE_NAME });
}

pub fn orb2FilePathAlloc(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    owner_hash: [32]u8,
    session_id: []const u8,
) ![]u8 {
    const sdir = try sessionDirPathAlloc(allocator, persist_dir, owner_hash, session_id);
    defer allocator.free(sdir);
    return std.fs.path.join(allocator, &.{ sdir, ORB2_FILE_NAME });
}

fn ensurePrivateDir(path: []const u8) !void {
    std.fs.cwd().makePath(path) catch |err| switch (err) {
        error.PathAlreadyExists => {},
        else => return err,
    };
    const path_z = try std.posix.toPosixPath(path);
    const flags: std.posix.O = .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true };
    const fd = try std.posix.openZ(&path_z, flags, 0);
    defer std.posix.close(fd);
    const st = try std.posix.fstat(fd);
    if (st.uid != currentEuid()) return error.InsecureOwner;
    if ((st.mode & 0o077) != 0) {
        std.posix.fchmod(fd, 0o700) catch {};
    }
}

fn openHardenedFile(path: []const u8, rw: bool, create: bool, trunc: bool) !std.posix.fd_t {
    const path_z = try std.posix.toPosixPath(path);
    var flags: std.posix.O = .{
        .ACCMODE = if (rw) .RDWR else .RDONLY,
        .NOFOLLOW = true,
        .CLOEXEC = true,
        .CREAT = create,
        .TRUNC = trunc,
    };
    if (builtin.os.tag == .linux) {
        flags.NONBLOCK = true;
    }
    const fd = try std.posix.openZ(&path_z, flags, 0o600);
    errdefer std.posix.close(fd);

    const st = try std.posix.fstat(fd);
    const S_IFMT: std.posix.mode_t = 0o170000;
    const S_IFREG: std.posix.mode_t = 0o100000;
    if ((st.mode & S_IFMT) != S_IFREG) return error.NotRegularFile;
    if (st.uid != currentEuid()) return error.InsecureOwner;
    if ((st.mode & 0o077) != 0) {
        if (create) {
            std.posix.fchmod(fd, 0o600) catch return error.InsecurePermissions;
        } else {
            return error.InsecurePermissions;
        }
    }
    return fd;
}

fn writeAllFd(fd: std.posix.fd_t, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const n = try std.posix.write(fd, data[off..]);
        if (n == 0) return error.Unexpected;
        off += n;
    }
}

fn pwriteAllFd(fd: std.posix.fd_t, data: []const u8, file_off: u64) !void {
    var off: usize = 0;
    while (off < data.len) {
        const n = try std.posix.pwrite(fd, data[off..], file_off + off);
        if (n == 0) return error.Unexpected;
        off += n;
    }
}

fn preadExactFd(fd: std.posix.fd_t, dst: []u8, file_off: u64) !bool {
    var off: usize = 0;
    while (off < dst.len) {
        const n = try std.posix.pread(fd, dst[off..], file_off + off);
        if (n == 0) return false;
        off += n;
    }
    return true;
}

fn readAllFdAlloc(allocator: std.mem.Allocator, fd: std.posix.fd_t, max_bytes: usize) ![]u8 {
    const st = try std.posix.fstat(fd);
    if (st.size < 0) return error.Unexpected;
    const sz: usize = @intCast(st.size);
    if (sz > max_bytes) return error.RecordTextTooLarge;
    const buf = try allocator.alloc(u8, sz);
    errdefer allocator.free(buf);
    var off: usize = 0;
    while (off < sz) {
        const n = try std.posix.pread(fd, buf[off..], off);
        if (n == 0) break;
        off += n;
    }
    return buf[0..off];
}

fn fsyncFileIfExists(path: []const u8) !void {
    const fd = openHardenedFile(path, false, false, false) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer std.posix.close(fd);
    std.posix.fsync(fd) catch {};
}

// =============================================================================
// 4. `meta.bin` Encoding / Atomic Crash-Safe Save / Load
// =============================================================================
// Binary layout (LE):
//   [0..4)     magic "ORBM"
//   [4..8)     version = 1
//   [8..40)    owner_hash[32]
//   [40..48)   total_tokens u64
//   [48..52)   record_count u32
//   [52..54)   session_id_len u16
//   [54..56)   pinned_count u16
//   [56..72)   last_access_ns i128 (LE u128 bitcast)
//   [72..80)   orb1_bytes u64
//   [80..84)   orb1_crc32 u32
//   [84..88)   orb2_crc32 u32
//   [88..96)   orb2_bytes u64
//   [96..100)  orb2_frame_count u32
//   [100..104) reserved0 u32 = 0
//   [104..112) orb2_tier_commit_hash u64
//   [112..176) session_id_buf[64]
//   pinned_ids[pinned_count] (each u32 LE)
//   trailing header_crc32 u32 (IEEE CRC32 over all preceding bytes)

const META_FIXED_BYTES: usize = 176;
const META_FIXED_BYTES_V2: usize = 216;
const META_FIXED_BYTES_V3: usize = 256;

fn metaNeedsV3(meta: *const SessionMeta) bool {
    return meta.era_chronicle_count > 0 or
        meta.era_compacted_tokens > 0 or
        meta.era_chronicle_bytes > 0 or
        meta.rolling_segments_unlinked > std.math.maxInt(u32);
}

fn metaNeedsV2(meta: *const SessionMeta) bool {
    return meta.rolling_window_tokens > 0 or
        meta.rolling_floor_tokens > 0 or
        meta.rolling_evicted_records > 0 or
        meta.rolling_segments_unlinked > 0 or
        meta.rolling_flags != 0;
}

fn encodeMetaAlloc(allocator: std.mem.Allocator, meta: *const SessionMeta) ![]u8 {
    const use_v3 = metaNeedsV3(meta);
    const use_v2 = use_v3 or metaNeedsV2(meta);
    const fixed_len: usize = if (use_v3) META_FIXED_BYTES_V3 else if (use_v2) META_FIXED_BYTES_V2 else META_FIXED_BYTES;
    const ver_num: u32 = if (use_v3) META_VERSION_V3 else if (use_v2) META_VERSION_V2 else META_VERSION;
    const n_pin = @min(@as(usize, meta.pinned_count), MAX_PINNED_IDS);
    const body_len = fixed_len + n_pin * 4;
    const buf = try allocator.alloc(u8, body_len + 4);
    @memset(buf, 0);

    @memcpy(buf[0..4], &META_MAGIC);
    std.mem.writeInt(u32, buf[4..8], ver_num, .little);
    @memcpy(buf[8..40], &meta.owner_hash);
    std.mem.writeInt(u64, buf[40..48], meta.total_tokens, .little);
    std.mem.writeInt(u32, buf[48..52], meta.record_count, .little);
    std.mem.writeInt(u16, buf[52..54], @intCast(@min(@as(usize, meta.session_id_len), MAX_SESSION_ID_LEN)), .little);
    std.mem.writeInt(u16, buf[54..56], @intCast(n_pin), .little);
    std.mem.writeInt(u128, buf[56..72], @bitCast(meta.last_access_ns), .little);
    std.mem.writeInt(u64, buf[72..80], meta.orb1_bytes, .little);
    std.mem.writeInt(u32, buf[80..84], meta.orb1_crc32, .little);
    std.mem.writeInt(u32, buf[84..88], meta.orb2_crc32, .little);
    std.mem.writeInt(u64, buf[88..96], meta.orb2_bytes, .little);
    std.mem.writeInt(u32, buf[96..100], meta.orb2_frame_count, .little);
    std.mem.writeInt(u32, buf[100..104], 0, .little);
    std.mem.writeInt(u64, buf[104..112], meta.orb2_tier_commit_hash, .little);
    @memcpy(buf[112..176], &meta.session_id_buf);

    if (use_v2) {
        std.mem.writeInt(u64, buf[176..184], meta.rolling_window_tokens, .little);
        std.mem.writeInt(u64, buf[184..192], meta.rolling_segment_tokens, .little);
        std.mem.writeInt(u64, buf[192..200], meta.rolling_floor_tokens, .little);
        std.mem.writeInt(u64, buf[200..208], meta.rolling_evicted_records, .little);
        std.mem.writeInt(u32, buf[208..212], @intCast(@min(meta.rolling_segments_unlinked, std.math.maxInt(u32))), .little);
        std.mem.writeInt(u32, buf[212..216], meta.rolling_flags, .little);
    }
    if (use_v3) {
        std.mem.writeInt(u64, buf[216..224], meta.era_chronicle_count, .little);
        std.mem.writeInt(u64, buf[224..232], meta.era_compacted_tokens, .little);
        std.mem.writeInt(u64, buf[232..240], meta.rolling_segments_unlinked, .little);
        std.mem.writeInt(u64, buf[240..248], meta.era_chronicle_bytes, .little);
        std.mem.writeInt(u32, buf[248..252], meta.era_chronicle_crc32, .little);
        std.mem.writeInt(u32, buf[252..256], 0, .little);
    }

    var off: usize = fixed_len;
    for (0..n_pin) |pi| {
        std.mem.writeInt(u32, buf[off..][0..4], meta.pinned_ids[pi], .little);
        off += 4;
    }

    const crc = std.hash.Crc32.hash(buf[0..body_len]);
    std.mem.writeInt(u32, buf[body_len..][0..4], crc, .little);
    return buf;
}

fn decodeMeta(raw: []const u8) PersistError!SessionMeta {
    if (raw.len < META_FIXED_BYTES + 4) return error.CorruptMetaHeader;
    if (!std.mem.eql(u8, raw[0..4], &META_MAGIC)) return error.CorruptMetaHeader;
    const ver = std.mem.readInt(u32, raw[4..8], .little);
    if (ver != META_VERSION and ver != META_VERSION_V2 and ver != META_VERSION_V3) return error.CorruptMetaHeader;
    const fixed_len: usize = if (ver == META_VERSION_V3)
        META_FIXED_BYTES_V3
    else if (ver == META_VERSION_V2)
        META_FIXED_BYTES_V2
    else
        META_FIXED_BYTES;
    if (raw.len < fixed_len + 4) return error.CorruptMetaHeader;

    const stored_crc = std.mem.readInt(u32, raw[raw.len - 4 ..][0..4], .little);
    const calc_crc = std.hash.Crc32.hash(raw[0 .. raw.len - 4]);
    if (stored_crc != calc_crc) return error.CorruptMetaCrc;

    const sid_len = std.mem.readInt(u16, raw[52..54], .little);
    const n_pin = std.mem.readInt(u16, raw[54..56], .little);
    if (sid_len == 0 or sid_len > MAX_SESSION_ID_LEN) return error.InvalidSessionId;
    if (n_pin > MAX_PINNED_IDS) return error.TooManyPinnedIds;
    if (raw.len != fixed_len + @as(usize, n_pin) * 4 + 4) return error.CorruptMetaHeader;

    var m = SessionMeta{};
    @memcpy(&m.owner_hash, raw[8..40]);
    m.total_tokens = std.mem.readInt(u64, raw[40..48], .little);
    m.record_count = std.mem.readInt(u32, raw[48..52], .little);
    m.session_id_len = sid_len;
    m.pinned_count = n_pin;
    m.last_access_ns = @bitCast(std.mem.readInt(u128, raw[56..72], .little));
    m.orb1_bytes = std.mem.readInt(u64, raw[72..80], .little);
    m.orb1_crc32 = std.mem.readInt(u32, raw[80..84], .little);
    m.orb2_crc32 = std.mem.readInt(u32, raw[84..88], .little);
    m.orb2_bytes = std.mem.readInt(u64, raw[88..96], .little);
    m.orb2_frame_count = std.mem.readInt(u32, raw[96..100], .little);
    m.orb2_tier_commit_hash = std.mem.readInt(u64, raw[104..112], .little);
    @memcpy(&m.session_id_buf, raw[112..176]);
    try validateSessionId(m.sessionId());

    if (ver >= META_VERSION_V2) {
        m.rolling_window_tokens = std.mem.readInt(u64, raw[176..184], .little);
        const seg_toks = std.mem.readInt(u64, raw[184..192], .little);
        m.rolling_segment_tokens = if (seg_toks >= MIN_ROLLING_SEGMENT_TOKENS and seg_toks <= MAX_ROLLING_SEGMENT_TOKENS)
            seg_toks
        else
            DEFAULT_ROLLING_SEGMENT_TOKENS;
        m.rolling_floor_tokens = std.mem.readInt(u64, raw[192..200], .little);
        m.rolling_evicted_records = std.mem.readInt(u64, raw[200..208], .little);
        m.rolling_segments_unlinked = std.mem.readInt(u32, raw[208..212], .little);
        m.rolling_flags = std.mem.readInt(u32, raw[212..216], .little);
    }
    if (ver == META_VERSION_V3) {
        m.era_chronicle_count = std.mem.readInt(u64, raw[216..224], .little);
        m.era_compacted_tokens = std.mem.readInt(u64, raw[224..232], .little);
        m.rolling_segments_unlinked = std.mem.readInt(u64, raw[232..240], .little);
        m.era_chronicle_bytes = std.mem.readInt(u64, raw[240..248], .little);
        m.era_chronicle_crc32 = std.mem.readInt(u32, raw[248..252], .little);
    }

    var off: usize = fixed_len;
    for (0..n_pin) |pi| {
        m.pinned_ids[pi] = std.mem.readInt(u32, raw[off..][0..4], .little);
        off += 4;
    }
    return m;
}

/// Atomically persists `meta.bin` via `temp + fsync + rename` inside the per-tenant
/// session directory (`0o700` dirs, `O_NOFOLLOW | 0o600` files).
pub fn saveSessionMeta(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    meta: *const SessionMeta,
) !void {
    const sdir = try ensureSessionDir(allocator, persist_dir, meta.owner_hash, meta.sessionId());
    defer allocator.free(sdir);

    const encoded = try encodeMetaAlloc(allocator, meta);
    defer allocator.free(encoded);

    const final_path = try std.fs.path.join(allocator, &.{ sdir, META_FILE_NAME });
    defer allocator.free(final_path);
    const tmp_name = try std.fmt.allocPrint(allocator, "meta.bin.tmp.{d}", .{@as(u64, @truncate(@as(u128, @bitCast(std.time.nanoTimestamp()))))});
    defer allocator.free(tmp_name);
    const tmp_path = try std.fs.path.join(allocator, &.{ sdir, tmp_name });
    defer allocator.free(tmp_path);

    const fd = try openHardenedFile(tmp_path, true, true, true);
    errdefer {
        std.posix.close(fd);
        std.fs.cwd().deleteFile(tmp_path) catch {};
    }
    try writeAllFd(fd, encoded);
    try std.posix.fsync(fd);
    std.posix.close(fd);

    try std.fs.cwd().rename(tmp_path, final_path);

    // Best-effort directory fsync so rename is durable across power loss
    if (std.posix.toPosixPath(sdir)) |sdir_z| {
        if (std.posix.openZ(&sdir_z, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true }, 0)) |dfd| {
            defer std.posix.close(dfd);
            std.posix.fsync(dfd) catch {};
        } else |_| {}
    } else |_| {}
}

/// Loads `meta.bin` with strict fail-closed CRC32, `owner_hash`, and `session_id` checks.
pub fn loadSessionMeta(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    owner_hash: [32]u8,
    session_id: []const u8,
) !SessionMeta {
    const sdir = try sessionDirPathAlloc(allocator, persist_dir, owner_hash, session_id);
    defer allocator.free(sdir);
    const meta_path = try std.fs.path.join(allocator, &.{ sdir, META_FILE_NAME });
    defer allocator.free(meta_path);

    const fd = openHardenedFile(meta_path, false, false, false) catch |err| switch (err) {
        error.FileNotFound => return error.SessionNotFound,
        else => return err,
    };
    defer std.posix.close(fd);

    const raw = try readAllFdAlloc(allocator, fd, 1024 * 1024);
    defer allocator.free(raw);
    const m = try decodeMeta(raw);
    if (!std.mem.eql(u8, &m.owner_hash, &owner_hash)) return error.InsecureOwner;
    if (!std.mem.eql(u8, m.sessionId(), session_id)) return error.CorruptMetaHeader;
    return m;
}

// =============================================================================
// 5. `records.orb1` Append-Only Record & Mutation Frames (Strict Fail-Closed CRC32)
// =============================================================================
// Frame layout (36 B fixed header + text_len payload + 4 B trailing CRC32):
//   [0..4)    magic "ORBP"
//   [4]       version = 1
//   [5]       FrameKind (1=record, 2=tombstone, 3=pin_flag, 4=supersede_edge)
//   [6]       role u8
//   [7]       prov_level u8
//   [8..12)   rec_id u32
//   [12..16)  start_tok u32
//   [16..20)  tok_len u32
//   [20..24)  flags u32
//   [24..28)  superseded_by u32 (or target_id for supersede_edge)
//   [28..32)  text_len u32 (0 for mutation frames)
//   [32..36)  reserved u32 = 0
//   [36..44)  abs_end_tok u64 LE (REC_VERSION_V2 only; v1 ends header at byte 36)
//   [hdr..hdr+text_len)  text bytes
//   [hdr+text_len..hdr+text_len+4) frame_crc32 u32 over [0..hdr+text_len)

const REC_FRAME_HDR_BYTES_V1: usize = 36;
const REC_FRAME_HDR_BYTES_V2: usize = 44;
const REC_FRAME_HDR_BYTES: usize = REC_FRAME_HDR_BYTES_V2;

fn recFrameHeaderBytes(version: u8) ?usize {
    return switch (version) {
        REC_VERSION_V1 => REC_FRAME_HDR_BYTES_V1,
        REC_VERSION_V2 => REC_FRAME_HDR_BYTES_V2,
        else => null,
    };
}

fn appendRecordFrameToPath(
    allocator: std.mem.Allocator,
    rec_path: []const u8,
    kind: FrameKind,
    role: u8,
    prov_level: u8,
    rec_id: u32,
    start_tok: u32,
    tok_len: u32,
    flags: u32,
    superseded_by: u32,
    abs_end_tok: u64,
    text: []const u8,
) !void {
    if (text.len > MAX_RECORD_TEXT_BYTES) return error.RecordTextTooLarge;

    const total_len = REC_FRAME_HDR_BYTES_V2 + text.len + 4;
    const frame = try allocator.alloc(u8, total_len);
    defer allocator.free(frame);

    @memcpy(frame[0..4], &REC_MAGIC);
    frame[4] = REC_VERSION_V2;
    frame[5] = @intFromEnum(kind);
    frame[6] = role;
    frame[7] = prov_level;
    std.mem.writeInt(u32, frame[8..12], rec_id, .little);
    std.mem.writeInt(u32, frame[12..16], start_tok, .little);
    std.mem.writeInt(u32, frame[16..20], tok_len, .little);
    std.mem.writeInt(u32, frame[20..24], flags, .little);
    std.mem.writeInt(u32, frame[24..28], superseded_by, .little);
    std.mem.writeInt(u32, frame[28..32], @intCast(text.len), .little);
    std.mem.writeInt(u32, frame[32..36], 0, .little);
    std.mem.writeInt(u64, frame[36..44], abs_end_tok, .little);
    if (text.len > 0) @memcpy(frame[REC_FRAME_HDR_BYTES_V2 .. REC_FRAME_HDR_BYTES_V2 + text.len], text);

    const crc = std.hash.Crc32.hash(frame[0 .. REC_FRAME_HDR_BYTES_V2 + text.len]);
    std.mem.writeInt(u32, frame[REC_FRAME_HDR_BYTES_V2 + text.len ..][0..4], crc, .little);

    const fd = try openHardenedFile(rec_path, true, true, false);
    defer std.posix.close(fd);
    const st = try std.posix.fstat(fd);
    const end_off: u64 = @intCast(st.size);
    try pwriteAllFd(fd, frame, end_off);
}

fn appendRecordFrame(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    owner_hash: [32]u8,
    session_id: []const u8,
    kind: FrameKind,
    role: u8,
    prov_level: u8,
    rec_id: u32,
    start_tok: u32,
    tok_len: u32,
    flags: u32,
    superseded_by: u32,
    abs_end_tok: u64,
    text: []const u8,
) !void {
    const sdir = try ensureSessionDir(allocator, persist_dir, owner_hash, session_id);
    defer allocator.free(sdir);

    const rec_path = try std.fs.path.join(allocator, &.{ sdir, RECORDS_FILE_NAME });
    defer allocator.free(rec_path);

    try appendRecordFrameToPath(
        allocator,
        rec_path,
        kind,
        role,
        prov_level,
        rec_id,
        start_tok,
        tok_len,
        flags,
        superseded_by,
        abs_end_tok,
        text,
    );
}

pub fn ringSegmentFilenameAlloc(allocator: std.mem.Allocator, seg_idx: u64) ![]u8 {
    return std.fmt.allocPrint(allocator, "seg_{d:0>8}.orb1", .{seg_idx});
}

fn parseRingSegmentIndex(name: []const u8) ?u64 {
    if (!std.mem.startsWith(u8, name, "seg_") or !std.mem.endsWith(u8, name, ".orb1")) return null;
    const mid = name[4 .. name.len - 5];
    if (mid.len == 0 or mid.len > 20) return null;
    return std.fmt.parseInt(u64, mid, 10) catch null;
}

/// Appends one CRC32-framed ORB1 v2 record into `<sdir>/ring/seg_XXXXXXXX.orb1` for
/// per-user rolling circular ORB1 sessions (O(1) segment eviction via unlink).
pub fn appendRecordToRingSegmentEx(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    owner_hash: [32]u8,
    session_id: []const u8,
    seg_idx: u64,
    rec_id: u32,
    role: u8,
    start_tok: u32,
    tok_len: u32,
    flags: u32,
    superseded_by: u32,
    prov_level: u8,
    abs_end_tok: u64,
    text: []const u8,
) !void {
    const sdir = try ensureSessionDir(allocator, persist_dir, owner_hash, session_id);
    defer allocator.free(sdir);
    const rdir = try std.fs.path.join(allocator, &.{ sdir, RING_DIR_NAME });
    defer allocator.free(rdir);
    try ensurePrivateDir(rdir);

    const seg_name = try ringSegmentFilenameAlloc(allocator, seg_idx);
    defer allocator.free(seg_name);
    const seg_path = try std.fs.path.join(allocator, &.{ rdir, seg_name });
    defer allocator.free(seg_path);

    try appendRecordFrameToPath(
        allocator,
        seg_path,
        .record,
        role,
        prov_level,
        rec_id,
        start_tok,
        tok_len,
        flags,
        superseded_by,
        abs_end_tok,
        text,
    );
}

pub fn appendRecordToRingSegment(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    owner_hash: [32]u8,
    session_id: []const u8,
    seg_idx: u64,
    rec_id: u32,
    role: u8,
    start_tok: u32,
    tok_len: u32,
    flags: u32,
    superseded_by: u32,
    prov_level: u8,
    text: []const u8,
) !void {
    try appendRecordToRingSegmentEx(
        allocator,
        persist_dir,
        owner_hash,
        session_id,
        seg_idx,
        rec_id,
        role,
        start_tok,
        tok_len,
        flags,
        superseded_by,
        prov_level,
        0,
        text,
    );
}

/// O(1) circular eviction: unlinks an expired rolling segment `ring/seg_XXXXXXXX.orb1`
/// once the user's `rolling_floor_tokens` advances past its token span.
pub fn unlinkExpiredRingSegment(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    owner_hash: [32]u8,
    session_id: []const u8,
    seg_idx: u64,
) !bool {
    const sdir = try sessionDirPathAlloc(allocator, persist_dir, owner_hash, session_id);
    defer allocator.free(sdir);
    const seg_name = try ringSegmentFilenameAlloc(allocator, seg_idx);
    defer allocator.free(seg_name);
    const seg_path = try std.fs.path.join(allocator, &.{ sdir, RING_DIR_NAME, seg_name });
    defer allocator.free(seg_path);
    std.fs.cwd().deleteFile(seg_path) catch |err| switch (err) {
        error.FileNotFound => return false,
        else => return err,
    };
    return true;
}

/// O(active_segments) circular eviction for massive era jumps (100M -> 1B -> 1T):
/// scans ONLY existing `ring/seg_*.orb1` files on disk and unlinks every segment whose
/// upper token bound `(seg_idx + 1) * seg_tokens <= floor_tokens`, never issuing O(1T) syscalls!
pub fn unlinkExpiredRingSegmentsUpTo(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    owner_hash: [32]u8,
    session_id: []const u8,
    floor_tokens: u64,
    seg_tokens: u64,
) !u64 {
    if (floor_tokens == 0) return 0;
    const eff_seg = @max(seg_tokens, MIN_ROLLING_SEGMENT_TOKENS);
    const sdir = try sessionDirPathAlloc(allocator, persist_dir, owner_hash, session_id);
    defer allocator.free(sdir);
    var segs = try listSortedRingSegmentsAlloc(allocator, sdir);
    defer {
        for (segs.items) |it| allocator.free(it.name);
        segs.deinit();
    }
    var unlinked: u64 = 0;
    for (segs.items) |seg| {
        const seg_end = (seg.seg_idx +| 1) *| eff_seg;
        if (seg_end > floor_tokens) break;
        const sp = try std.fs.path.join(allocator, &.{ sdir, RING_DIR_NAME, seg.name });
        defer allocator.free(sp);
        std.fs.cwd().deleteFile(sp) catch |err| switch (err) {
            error.FileNotFound => continue,
            else => return err,
        };
        unlinked += 1;
    }
    return unlinked;
}

/// Appends one CRC32-framed ORB1 v2 Tier-3 Era Chronicle record into `<sdir>/era_chronicle.orb1`
/// (permanently exempt from circular ring eviction; survives 100M -> 1T+ across restarts!).
pub fn appendEraChronicleRecordEx(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    owner_hash: [32]u8,
    session_id: []const u8,
    rec_id: u32,
    role: u8,
    start_tok: u32,
    tok_len: u32,
    flags: u32,
    prov_level: u8,
    abs_end_tok: u64,
    text: []const u8,
) !void {
    const sdir = try ensureSessionDir(allocator, persist_dir, owner_hash, session_id);
    defer allocator.free(sdir);
    const era_path = try std.fs.path.join(allocator, &.{ sdir, ERA_CHRONICLE_FILE_NAME });
    defer allocator.free(era_path);
    try appendRecordFrameToPath(
        allocator,
        era_path,
        .record,
        role,
        prov_level,
        rec_id,
        start_tok,
        tok_len,
        flags | RecordFlag.ERA_CHRONICLE,
        NO_SUPERSEDE,
        abs_end_tok,
        text,
    );
}

pub fn appendEraChronicleRecord(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    owner_hash: [32]u8,
    session_id: []const u8,
    rec_id: u32,
    role: u8,
    start_tok: u32,
    tok_len: u32,
    flags: u32,
    prov_level: u8,
    text: []const u8,
) !void {
    try appendEraChronicleRecordEx(
        allocator,
        persist_dir,
        owner_hash,
        session_id,
        rec_id,
        role,
        start_tok,
        tok_len,
        flags,
        prov_level,
        0,
        text,
    );
}

const RingSegEntry = struct { seg_idx: u64, name: []u8 };

fn listSortedRingSegmentsAlloc(allocator: std.mem.Allocator, session_dir: []const u8) !std.ArrayList(RingSegEntry) {
    var list = std.ArrayList(RingSegEntry).init(allocator);
    errdefer {
        for (list.items) |it| allocator.free(it.name);
        list.deinit();
    }
    const rdir_path = try std.fs.path.join(allocator, &.{ session_dir, RING_DIR_NAME });
    defer allocator.free(rdir_path);

    var rdir = std.fs.cwd().openDir(rdir_path, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound => return list,
        else => return err,
    };
    defer rdir.close();

    var it = rdir.iterate();
    while (try it.next()) |ent| {
        if (ent.kind != .file) continue;
        if (parseRingSegmentIndex(ent.name)) |sidx| {
            try list.append(.{ .seg_idx = sidx, .name = try allocator.dupe(u8, ent.name) });
        }
    }
    std.sort.pdq(RingSegEntry, list.items, {}, struct {
        fn lt(_: void, a: RingSegEntry, b: RingSegEntry) bool {
            return a.seg_idx < b.seg_idx;
        }
    }.lt);
    return list;
}

/// Verifies (and optionally fsyncs) every live `ring/seg_*.orb1` segment fail-closed.
pub fn verifyRingSegmentsInSessionDir(allocator: std.mem.Allocator, session_dir: []const u8, do_fsync: bool) !usize {
    var segs = try listSortedRingSegmentsAlloc(allocator, session_dir);
    defer {
        for (segs.items) |it| allocator.free(it.name);
        segs.deinit();
    }
    for (segs.items) |seg| {
        const sp = try std.fs.path.join(allocator, &.{ session_dir, RING_DIR_NAME, seg.name });
        defer allocator.free(sp);
        if (do_fsync) try fsyncFileIfExists(sp);
        _ = try verifyOrb1File(sp, 0, 0);
    }
    return segs.items.len;
}

pub fn appendRecordEx(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    owner_hash: [32]u8,
    session_id: []const u8,
    rec_id: u32,
    role: u8,
    start_tok: u32,
    tok_len: u32,
    flags: u32,
    superseded_by: u32,
    prov_level: u8,
    abs_end_tok: u64,
    text: []const u8,
) !void {
    try appendRecordFrame(
        allocator,
        persist_dir,
        owner_hash,
        session_id,
        .record,
        role,
        prov_level,
        rec_id,
        start_tok,
        tok_len,
        flags,
        superseded_by,
        abs_end_tok,
        text,
    );
}

pub fn appendRecord(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    owner_hash: [32]u8,
    session_id: []const u8,
    rec_id: u32,
    role: u8,
    start_tok: u32,
    tok_len: u32,
    flags: u32,
    superseded_by: u32,
    prov_level: u8,
    text: []const u8,
) !void {
    try appendRecordEx(
        allocator,
        persist_dir,
        owner_hash,
        session_id,
        rec_id,
        role,
        start_tok,
        tok_len,
        flags,
        superseded_by,
        prov_level,
        0,
        text,
    );
}

/// Appends a crash-safe GDPR tombstone frame that redacts record `rec_id` on replay.
pub fn writeTombstone(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    owner_hash: [32]u8,
    session_id: []const u8,
    rec_id: u32,
) !void {
    try appendRecordFrame(
        allocator,
        persist_dir,
        owner_hash,
        session_id,
        .tombstone,
        0,
        0,
        rec_id,
        0,
        0,
        RecordFlag.TOMBSTONED,
        NO_SUPERSEDE,
        0,
        &.{},
    );
}

/// Appends a pin/unpin mutation frame for `rec_id`.
pub fn writePinFlag(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    owner_hash: [32]u8,
    session_id: []const u8,
    rec_id: u32,
    pinned: bool,
) !void {
    try appendRecordFrame(
        allocator,
        persist_dir,
        owner_hash,
        session_id,
        .pin_flag,
        0,
        0,
        rec_id,
        0,
        0,
        if (pinned) RecordFlag.PINNED else 0,
        NO_SUPERSEDE,
        0,
        &.{},
    );
}

/// Appends an explicit supersede edge (`old_rec_id` superseded by `new_rec_id`).
pub fn writeSupersedeEdge(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    owner_hash: [32]u8,
    session_id: []const u8,
    old_rec_id: u32,
    new_rec_id: u32,
) !void {
    try appendRecordFrame(
        allocator,
        persist_dir,
        owner_hash,
        session_id,
        .supersede_edge,
        0,
        0,
        old_rec_id,
        0,
        0,
        RecordFlag.SUPERSEDED,
        new_rec_id,
        0,
        &.{},
    );
}

fn isValidFrameKind(raw_kind: u8) bool {
    return raw_kind >= @intFromEnum(FrameKind.record) and raw_kind <= @intFromEnum(FrameKind.supersede_edge);
}

/// Strictly verifies every frame in `records.orb1` fail-closed (magic, version, kind,
/// bounds, per-frame CRC32, zero trailing garbage) AND verifies sealed prefix/file CRC32
/// when `expected_bytes > 0`. Uses streaming reads (0 heap allocation).
pub fn verifyOrb1File(
    rec_path: []const u8,
    expected_bytes: u64,
    expected_crc32: u32,
) !Orb1VerifyResult {
    const fd = openHardenedFile(rec_path, false, false, false) catch |err| switch (err) {
        error.FileNotFound => {
            if (expected_bytes > 0) return error.MissingOrb1File;
            return Orb1VerifyResult{};
        },
        else => return err,
    };
    defer std.posix.close(fd);

    const st = try std.posix.fstat(fd);
    if (st.size < 0) return error.CorruptRecordFrame;
    const file_len: u64 = @intCast(st.size);
    if (expected_bytes > 0 and file_len < expected_bytes) return error.CorruptOrb1Crc;

    var file_crc = std.hash.Crc32.init();
    var prefix_crc_checked = (expected_bytes == 0);
    var prefix_crc = std.hash.Crc32.init();
    var prefix_rem: u64 = expected_bytes;

    var chunk_buf: [STREAM_BUF_BYTES]u8 = undefined;
    var off: u64 = 0;
    var frame_count: u32 = 0;

    while (off < file_len) {
        if (file_len - off < REC_FRAME_HDR_BYTES_V1 + 4) return error.CorruptRecordFrame;
        var hdr_buf: [REC_FRAME_HDR_BYTES_V2]u8 = undefined;
        if (!try preadExactFd(fd, hdr_buf[0..REC_FRAME_HDR_BYTES_V1], off)) return error.CorruptRecordFrame;

        if (!std.mem.eql(u8, hdr_buf[0..4], &REC_MAGIC)) return error.CorruptRecordFrame;
        const hdr_bytes = recFrameHeaderBytes(hdr_buf[4]) orelse return error.CorruptRecordFrame;
        if (file_len - off < @as(u64, hdr_bytes) + 4) return error.CorruptRecordFrame;
        if (hdr_bytes > REC_FRAME_HDR_BYTES_V1) {
            if (!try preadExactFd(fd, hdr_buf[REC_FRAME_HDR_BYTES_V1..hdr_bytes], off + REC_FRAME_HDR_BYTES_V1)) {
                return error.CorruptRecordFrame;
            }
        }
        const hdr = hdr_buf[0..hdr_bytes];
        if (!isValidFrameKind(hdr[5])) return error.CorruptRecordFrame;
        const text_len: usize = @intCast(std.mem.readInt(u32, hdr[28..32], .little));
        if (text_len > MAX_RECORD_TEXT_BYTES) return error.CorruptRecordFrame;
        const frame_len: u64 = @as(u64, hdr_bytes) + @as(u64, text_len) + 4;
        if (file_len - off < frame_len) return error.CorruptRecordFrame;

        var frame_crc = std.hash.Crc32.init();
        frame_crc.update(hdr);
        file_crc.update(hdr);
        if (!prefix_crc_checked) {
            const take: usize = @intCast(@min(prefix_rem, @as(u64, hdr_bytes)));
            prefix_crc.update(hdr[0..take]);
            prefix_rem -= take;
            if (prefix_rem == 0) {
                if (prefix_crc.final() != expected_crc32) return error.CorruptOrb1Crc;
                prefix_crc_checked = true;
            }
        }

        var pay_rem: usize = text_len;
        var pay_off: u64 = off + @as(u64, hdr_bytes);
        while (pay_rem > 0) {
            const want = @min(pay_rem, chunk_buf.len);
            if (!try preadExactFd(fd, chunk_buf[0..want], pay_off)) return error.CorruptRecordFrame;
            frame_crc.update(chunk_buf[0..want]);
            file_crc.update(chunk_buf[0..want]);
            if (!prefix_crc_checked) {
                const take: usize = @intCast(@min(prefix_rem, @as(u64, want)));
                prefix_crc.update(chunk_buf[0..take]);
                prefix_rem -= take;
                if (prefix_rem == 0) {
                    if (prefix_crc.final() != expected_crc32) return error.CorruptOrb1Crc;
                    prefix_crc_checked = true;
                }
            }
            pay_off += want;
            pay_rem -= want;
        }

        var crc_bytes: [4]u8 = undefined;
        if (!try preadExactFd(fd, &crc_bytes, pay_off)) return error.CorruptRecordFrame;
        const stored_crc = std.mem.readInt(u32, &crc_bytes, .little);
        if (stored_crc != frame_crc.final()) return error.CorruptRecordFrame;

        file_crc.update(&crc_bytes);
        if (!prefix_crc_checked) {
            const take: usize = @intCast(@min(prefix_rem, @as(u64, 4)));
            prefix_crc.update(crc_bytes[0..take]);
            prefix_rem -= take;
            if (prefix_rem == 0) {
                if (prefix_crc.final() != expected_crc32) return error.CorruptOrb1Crc;
                prefix_crc_checked = true;
            }
        }

        off += frame_len;
        frame_count += 1;
    }

    if (!prefix_crc_checked) return error.CorruptOrb1Crc;
    return Orb1VerifyResult{
        .file_bytes = file_len,
        .file_crc32 = file_crc.final(),
        .frame_count = frame_count,
    };
}

// =============================================================================
// 6. `media.orb2` Fail-Closed Header & Per-Frame CRC32 Verification
// =============================================================================

/// Strictly verifies an `ORB2` sidecar file (`media.orb2`) fail-closed:
///   - Hardened open (`O_NOFOLLOW`, regular file, `uid == euid`, mode `& 0o077 == 0`).
///   - 64 B `ORB2` file header (`"ORB2"`, `version == 1`, `tier_magic == "ORBS"`,
///     `tier_commit_hash != 0`, `flags == 0`, `reserved == 0`, `header_crc32`).
///   - EVERY 80 B `ORB2` frame header (`frame_magic == "ORB2"`, valid `blob_id`,
///     `modality`, `payload_kind`, `prov_tag in {2, 5}`, `encoder_id_hash`,
///     `payload_bytes <= 256 MiB`, `frame_hdr_crc32`).
///   - Streaming `rec_crc32` over `frame_hdr[0..80) || payload` and exact EOF.
///   - Sealed prefix/file CRC32 check when `expected_bytes > 0`.
pub fn verifyOrb2File(
    orb2_path: []const u8,
    expected_tier_commit_hash: ?u64,
    expected_bytes: u64,
    expected_crc32: u32,
) !Orb2VerifyResult {
    const fd = openHardenedFile(orb2_path, false, false, false) catch |err| switch (err) {
        error.FileNotFound => {
            if (expected_bytes > 0) return error.MissingOrb2File;
            return Orb2VerifyResult{};
        },
        else => return err,
    };
    defer std.posix.close(fd);

    const st = try std.posix.fstat(fd);
    if (st.size < 0) return error.CorruptOrb2Header;
    const file_len: u64 = @intCast(st.size);
    if (file_len < ORB2_FILE_HEADER_SIZE) return error.CorruptOrb2Header;
    if (expected_bytes > 0 and file_len < expected_bytes) return error.CorruptOrb2Crc;

    var fhdr_raw: [ORB2_FILE_HEADER_SIZE]u8 = undefined;
    if (!try preadExactFd(fd, &fhdr_raw, 0)) return error.CorruptOrb2Header;

    if (!std.mem.eql(u8, fhdr_raw[0..4], &ORB2_FILE_MAGIC)) return error.CorruptOrb2Header;
    if (std.mem.readInt(u32, fhdr_raw[60..64], .little) != std.hash.Crc32.hash(fhdr_raw[0..60])) {
        return error.CorruptOrb2Header;
    }
    const ver = std.mem.readInt(u32, fhdr_raw[4..8], .little);
    const tier_magic = std.mem.readInt(u32, fhdr_raw[8..12], .little);
    const slot_id = std.mem.readInt(u32, fhdr_raw[12..16], .little);
    const tier_commit_hash = std.mem.readInt(u64, fhdr_raw[16..24], .little);
    const flags = std.mem.readInt(u32, fhdr_raw[24..28], .little);
    if (ver != ORB2_VERSION) return error.CorruptOrb2Header;
    if (tier_magic != ORB2_TIER_MAGIC) return error.CorruptOrb2Header;
    if (tier_commit_hash == 0) return error.CorruptOrb2Header;
    if (flags != 0) return error.CorruptOrb2Header;
    for (fhdr_raw[28..60]) |rb| {
        if (rb != 0) return error.CorruptOrb2Header;
    }
    if (expected_tier_commit_hash) |exp_tch| {
        if (exp_tch != 0 and tier_commit_hash != exp_tch) return error.CorruptOrb2Header;
    }

    var file_crc = std.hash.Crc32.init();
    file_crc.update(&fhdr_raw);

    var prefix_crc_checked = (expected_bytes == 0);
    var prefix_crc = std.hash.Crc32.init();
    var prefix_rem: u64 = expected_bytes;
    if (!prefix_crc_checked) {
        const take: usize = @intCast(@min(prefix_rem, @as(u64, ORB2_FILE_HEADER_SIZE)));
        prefix_crc.update(fhdr_raw[0..take]);
        prefix_rem -= take;
        if (prefix_rem == 0) {
            if (prefix_crc.final() != expected_crc32) return error.CorruptOrb2Crc;
            prefix_crc_checked = true;
        }
    }

    var chunk_buf: [STREAM_BUF_BYTES]u8 = undefined;
    var off: u64 = ORB2_FILE_HEADER_SIZE;
    var frame_count: u32 = 0;

    while (off < file_len) {
        if (file_len - off < ORB2_FRAME_HEADER_SIZE + ORB2_REC_CRC_SIZE) return error.CorruptOrb2Frame;
        var rhdr: [ORB2_FRAME_HEADER_SIZE]u8 = undefined;
        if (!try preadExactFd(fd, &rhdr, off)) return error.CorruptOrb2Frame;

        if (std.mem.readInt(u32, rhdr[0..4], .little) != ORB2_FRAME_MAGIC) return error.CorruptOrb2Frame;
        if (std.mem.readInt(u32, rhdr[76..80], .little) != std.hash.Crc32.hash(rhdr[0..76])) {
            return error.CorruptOrb2Frame;
        }
        const blob_id = std.mem.readInt(u64, rhdr[4..12], .little);
        if (blob_id == 0 or blob_id == std.math.maxInt(u64)) return error.CorruptOrb2Frame;
        const modality = rhdr[20];
        const payload_kind = rhdr[21];
        const prov_tag = rhdr[22];
        const rflags = rhdr[23];
        if (modality > 3) return error.CorruptOrb2Frame;
        if (payload_kind < 1 or payload_kind > 4) return error.CorruptOrb2Frame;
        if (prov_tag != ORB2_PROV_UNTRUSTED_EXTERNAL and prov_tag != ORB2_PROV_RECALLED_STALE_KV) {
            return error.CorruptOrb2Frame;
        }
        if ((rflags & ~ORB2_FLAG_VIDEO) != 0) return error.CorruptOrb2Frame;
        if (std.mem.readInt(u16, rhdr[38..40], .little) != 0) return error.CorruptOrb2Frame;
        if (std.mem.readInt(u32, rhdr[44..48], .little) != 0) return error.CorruptOrb2Frame;
        const enc_hash = std.mem.readInt(u64, rhdr[24..32], .little);
        if (payload_kind != 1 and enc_hash == 0) return error.CorruptOrb2Frame;

        const payload_bytes = std.mem.readInt(u64, rhdr[56..64], .little);
        if (payload_bytes > ORB2_MAX_PAYLOAD_BYTES) return error.CorruptOrb2Frame;
        const frame_total = @as(u64, ORB2_FRAME_HEADER_SIZE) + payload_bytes + @as(u64, ORB2_REC_CRC_SIZE);
        if (file_len - off < frame_total) return error.CorruptOrb2Frame;

        var rec_crc = std.hash.Crc32.init();
        rec_crc.update(&rhdr);
        file_crc.update(&rhdr);
        if (!prefix_crc_checked) {
            const take: usize = @intCast(@min(prefix_rem, @as(u64, ORB2_FRAME_HEADER_SIZE)));
            prefix_crc.update(rhdr[0..take]);
            prefix_rem -= take;
            if (prefix_rem == 0) {
                if (prefix_crc.final() != expected_crc32) return error.CorruptOrb2Crc;
                prefix_crc_checked = true;
            }
        }

        var pay_rem: u64 = payload_bytes;
        var pay_off: u64 = off + ORB2_FRAME_HEADER_SIZE;
        while (pay_rem > 0) {
            const want: usize = @intCast(@min(pay_rem, @as(u64, chunk_buf.len)));
            if (!try preadExactFd(fd, chunk_buf[0..want], pay_off)) return error.CorruptOrb2Frame;
            rec_crc.update(chunk_buf[0..want]);
            file_crc.update(chunk_buf[0..want]);
            if (!prefix_crc_checked) {
                const take: usize = @intCast(@min(prefix_rem, @as(u64, want)));
                prefix_crc.update(chunk_buf[0..take]);
                prefix_rem -= take;
                if (prefix_rem == 0) {
                    if (prefix_crc.final() != expected_crc32) return error.CorruptOrb2Crc;
                    prefix_crc_checked = true;
                }
            }
            pay_off += want;
            pay_rem -= want;
        }

        var rcrc_raw: [4]u8 = undefined;
        if (!try preadExactFd(fd, &rcrc_raw, pay_off)) return error.CorruptOrb2Frame;
        const stored_rcrc = std.mem.readInt(u32, &rcrc_raw, .little);
        if (stored_rcrc != rec_crc.final()) return error.CorruptOrb2Crc;

        file_crc.update(&rcrc_raw);
        if (!prefix_crc_checked) {
            const take: usize = @intCast(@min(prefix_rem, @as(u64, 4)));
            prefix_crc.update(rcrc_raw[0..take]);
            prefix_rem -= take;
            if (prefix_rem == 0) {
                if (prefix_crc.final() != expected_crc32) return error.CorruptOrb2Crc;
                prefix_crc_checked = true;
            }
        }

        off += frame_total;
        frame_count += 1;
    }

    if (!prefix_crc_checked) return error.CorruptOrb2Crc;
    return Orb2VerifyResult{
        .file_bytes = file_len,
        .file_crc32 = file_crc.final(),
        .frame_count = frame_count,
        .slot_id = slot_id,
        .tier_commit_hash = tier_commit_hash,
    };
}

// =============================================================================
// 7. `dense.f16` (64 B LE Header "ORBD" + Flat IEEE FP16 Slab, mmap-able)
//    & `dense.ids` (16 B Header "ORBI" + [count]u32 LE)
// =============================================================================
// `dense.f16` Header (64 B LE):
//   [0..4)    magic "ORBD"
//   [4..8)    version = 1
//   [8..12)   dim u32 (1..4096)
//   [12..16)  count u32
//   [16..24)  payload_bytes u64 (= count * dim * 2)
//   [24..28)  payload_crc32 u32 (IEEE CRC32 over [64..64+payload_bytes))
//   [28..60)  reserved[32] = 0
//   [60..64)  header_crc32 u32 (IEEE CRC32 over [0..60))

fn encodeDenseHeader(hdr: DenseHeader) [DENSE_HEADER_SIZE]u8 {
    var b: [DENSE_HEADER_SIZE]u8 = [_]u8{0} ** DENSE_HEADER_SIZE;
    @memcpy(b[0..4], &DENSE_MAGIC);
    std.mem.writeInt(u32, b[4..8], DENSE_VERSION, .little);
    std.mem.writeInt(u32, b[8..12], hdr.dim, .little);
    std.mem.writeInt(u32, b[12..16], hdr.count, .little);
    std.mem.writeInt(u64, b[16..24], hdr.payload_bytes, .little);
    std.mem.writeInt(u32, b[24..28], hdr.payload_crc32, .little);
    const hcrc = std.hash.Crc32.hash(b[0..60]);
    std.mem.writeInt(u32, b[60..64], hcrc, .little);
    return b;
}

fn decodeDenseHeader(b: *const [DENSE_HEADER_SIZE]u8) PersistError!DenseHeader {
    if (!std.mem.eql(u8, b[0..4], &DENSE_MAGIC)) return error.CorruptDenseHeader;
    if (std.mem.readInt(u32, b[4..8], .little) != DENSE_VERSION) return error.CorruptDenseHeader;
    const stored_hcrc = std.mem.readInt(u32, b[60..64], .little);
    const calc_hcrc = std.hash.Crc32.hash(b[0..60]);
    if (stored_hcrc != calc_hcrc) return error.CorruptDenseCrc;
    const dim = std.mem.readInt(u32, b[8..12], .little);
    const count = std.mem.readInt(u32, b[12..16], .little);
    const payload_bytes = std.mem.readInt(u64, b[16..24], .little);
    if (dim == 0 or dim > MAX_DENSE_DIM) return error.InvalidDenseDim;
    const expected_payload: u64 = @as(u64, count) * @as(u64, dim) * 2;
    if (payload_bytes != expected_payload) return error.CorruptDenseHeader;
    return .{
        .dim = dim,
        .count = count,
        .payload_bytes = payload_bytes,
        .payload_crc32 = std.mem.readInt(u32, b[24..28], .little),
        .header_crc32 = stored_hcrc,
    };
}

/// Streaming zero-RAM verification of `dense.f16` header + payload CRC32 (used by `scanCatalog`).
pub fn verifyDenseFile(dense_path: []const u8) !void {
    const dfd = openHardenedFile(dense_path, false, false, false) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer std.posix.close(dfd);

    const st = try std.posix.fstat(dfd);
    if (st.size == 0) return;
    if (st.size < DENSE_HEADER_SIZE) return error.CorruptDenseHeader;

    var raw_hdr: [DENSE_HEADER_SIZE]u8 = undefined;
    if (!try preadExactFd(dfd, &raw_hdr, 0)) return error.CorruptDenseHeader;
    const hdr = try decodeDenseHeader(&raw_hdr);
    const file_len: u64 = @intCast(st.size);
    const expected_total: u64 = @as(u64, DENSE_HEADER_SIZE) + hdr.payload_bytes;
    if (file_len != expected_total) return error.CorruptDenseHeader;

    var crc = std.hash.Crc32.init();
    var buf: [STREAM_BUF_BYTES]u8 = undefined;
    var rem: u64 = hdr.payload_bytes;
    var off: u64 = DENSE_HEADER_SIZE;
    while (rem > 0) {
        const want: usize = @intCast(@min(rem, @as(u64, buf.len)));
        if (!try preadExactFd(dfd, buf[0..want], off)) return error.CorruptDenseHeader;
        crc.update(buf[0..want]);
        off += want;
        rem -= want;
    }
    if (crc.final() != hdr.payload_crc32) return error.CorruptDenseCrc;
}

/// Appends one L2-normalized `f32` vector (converted to IEEE-754 FP16) into `dense.f16`
/// and records its `rec_id` in `dense.ids`, updating headers and IEEE CRC32 atomically.
pub fn appendDenseVecF16(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    owner_hash: [32]u8,
    session_id: []const u8,
    rec_id: u32,
    raw_vec: []const f32,
) !void {
    if (raw_vec.len == 0 or raw_vec.len > MAX_DENSE_DIM) return error.InvalidDenseDim;
    var norm_sq: f64 = 0.0;
    for (raw_vec) |v| {
        if (!std.math.isFinite(v)) return error.InvalidVector;
        norm_sq += @as(f64, v) * @as(f64, v);
    }
    if (!(norm_sq > 1e-18)) return error.InvalidVector;
    const inv_norm: f64 = 1.0 / @sqrt(norm_sq);

    const dim: u32 = @intCast(raw_vec.len);
    const row_bytes: usize = raw_vec.len * 2;
    const row_buf = try allocator.alloc(u8, row_bytes);
    defer allocator.free(row_buf);
    for (raw_vec, 0..) |v, i| {
        const scaled: f32 = @floatCast(@as(f64, v) * inv_norm);
        const h: f16 = @floatCast(scaled);
        std.mem.writeInt(u16, row_buf[i * 2 ..][0..2], @bitCast(h), .little);
    }

    const sdir = try ensureSessionDir(allocator, persist_dir, owner_hash, session_id);
    defer allocator.free(sdir);

    const dense_path = try std.fs.path.join(allocator, &.{ sdir, DENSE_FILE_NAME });
    defer allocator.free(dense_path);
    const ids_path = try std.fs.path.join(allocator, &.{ sdir, DENSE_IDS_FILE_NAME });
    defer allocator.free(ids_path);

    const dfd = try openHardenedFile(dense_path, true, true, false);
    defer std.posix.close(dfd);
    const st = try std.posix.fstat(dfd);

    var hdr = DenseHeader{ .dim = dim };
    if (st.size == 0) {
        hdr.count = 1;
        hdr.payload_bytes = @intCast(row_bytes);
        hdr.payload_crc32 = std.hash.Crc32.hash(row_buf);
        const hdr_bytes = encodeDenseHeader(hdr);
        try pwriteAllFd(dfd, &hdr_bytes, 0);
        try pwriteAllFd(dfd, row_buf, DENSE_HEADER_SIZE);
    } else {
        if (st.size < DENSE_HEADER_SIZE) return error.CorruptDenseHeader;
        var raw_hdr: [DENSE_HEADER_SIZE]u8 = undefined;
        const nr = try std.posix.pread(dfd, &raw_hdr, 0);
        if (nr != DENSE_HEADER_SIZE) return error.CorruptDenseHeader;
        hdr = try decodeDenseHeader(&raw_hdr);
        if (hdr.dim != dim) return error.DenseDimMismatch;
        const write_off: u64 = DENSE_HEADER_SIZE + hdr.payload_bytes;
        try pwriteAllFd(dfd, row_buf, write_off);
        hdr.count += 1;
        hdr.payload_bytes += @intCast(row_bytes);
        // O(row_bytes) incremental CRC32 update (IEEE CRC32 is linear over append).
        var crc_state = std.hash.Crc32{ .crc = ~hdr.payload_crc32 };
        crc_state.update(row_buf);
        hdr.payload_crc32 = crc_state.final();
        const hdr_bytes = encodeDenseHeader(hdr);
        try pwriteAllFd(dfd, &hdr_bytes, 0);
    }

    // Append matching `rec_id` to `dense.ids`
    const ifd = try openHardenedFile(ids_path, true, true, false);
    defer std.posix.close(ifd);
    const ist = try std.posix.fstat(ifd);
    var id_le: [4]u8 = undefined;
    std.mem.writeInt(u32, &id_le, rec_id, .little);
    var id_count: u32 = hdr.count;
    var ihdr: [DENSE_IDS_HEADER_SIZE]u8 = [_]u8{0} ** DENSE_IDS_HEADER_SIZE;
    @memcpy(ihdr[0..4], &DENSE_IDS_MAGIC);
    std.mem.writeInt(u32, ihdr[4..8], DENSE_VERSION, .little);
    std.mem.writeInt(u32, ihdr[8..12], id_count, .little);
    if (ist.size < DENSE_IDS_HEADER_SIZE) {
        try pwriteAllFd(ifd, &ihdr, 0);
        try pwriteAllFd(ifd, &id_le, DENSE_IDS_HEADER_SIZE);
        id_count = 1;
        std.mem.writeInt(u32, ihdr[8..12], id_count, .little);
    } else {
        const write_pos: u64 = DENSE_IDS_HEADER_SIZE + @as(u64, hdr.count - 1) * 4;
        try pwriteAllFd(ifd, &id_le, write_pos);
    }
    const hcrc = std.hash.Crc32.hash(ihdr[0..12]);
    std.mem.writeInt(u32, ihdr[12..16], hcrc, .little);
    try pwriteAllFd(ifd, &ihdr, 0);
}

/// Zero-copy `mmap` open of `dense.f16` (+ `dense.ids`), verifying header & payload CRC32.
pub fn openDenseSlabMmap(
    allocator: std.mem.Allocator,
    session_dir: []const u8,
) !MmapDenseSlab {
    const dense_path = try std.fs.path.join(allocator, &.{ session_dir, DENSE_FILE_NAME });
    defer allocator.free(dense_path);
    const dfd = openHardenedFile(dense_path, false, false, false) catch |err| switch (err) {
        error.FileNotFound => return MmapDenseSlab{ .allocator = allocator },
        else => return err,
    };
    defer std.posix.close(dfd);

    const st = try std.posix.fstat(dfd);
    if (st.size == 0) return MmapDenseSlab{ .allocator = allocator };
    if (st.size < DENSE_HEADER_SIZE) return error.CorruptDenseHeader;

    const file_len: usize = @intCast(st.size);
    const mapped = std.posix.mmap(
        null,
        file_len,
        std.posix.PROT.READ,
        .{ .TYPE = .SHARED },
        dfd,
        0,
    ) catch return error.MmapFailed;
    errdefer std.posix.munmap(mapped);

    const hdr = try decodeDenseHeader(mapped[0..DENSE_HEADER_SIZE]);
    const expected_total: usize = DENSE_HEADER_SIZE + @as(usize, @intCast(hdr.payload_bytes));
    if (file_len != expected_total) return error.CorruptDenseHeader;

    const calc_payload_crc = std.hash.Crc32.hash(mapped[DENSE_HEADER_SIZE..expected_total]);
    if (calc_payload_crc != hdr.payload_crc32) return error.CorruptDenseCrc;

    // Load optional `dense.ids`
    var rec_ids: []u32 = &.{};
    const ids_path = try std.fs.path.join(allocator, &.{ session_dir, DENSE_IDS_FILE_NAME });
    defer allocator.free(ids_path);
    if (openHardenedFile(ids_path, false, false, false)) |ifd| {
        defer std.posix.close(ifd);
        const raw_ids = readAllFdAlloc(allocator, ifd, 64 * 1024 * 1024) catch &.{};
        defer if (raw_ids.len > 0) allocator.free(raw_ids);
        if (raw_ids.len >= DENSE_IDS_HEADER_SIZE and
            std.mem.eql(u8, raw_ids[0..4], &DENSE_IDS_MAGIC) and
            std.mem.readInt(u32, raw_ids[12..16], .little) == std.hash.Crc32.hash(raw_ids[0..12]))
        {
            const n_ids: usize = @min(@as(usize, hdr.count), (raw_ids.len - DENSE_IDS_HEADER_SIZE) / 4);
            if (n_ids > 0) {
                const out = try allocator.alloc(u32, n_ids);
                for (0..n_ids) |i| {
                    out[i] = std.mem.readInt(u32, raw_ids[DENSE_IDS_HEADER_SIZE + i * 4 ..][0..4], .little);
                }
                rec_ids = out;
            }
        }
    } else |_| {}

    return MmapDenseSlab{
        .allocator = allocator,
        .mapped = mapped,
        .dim = hdr.dim,
        .count = hdr.count,
        .record_ids = rec_ids,
    };
}

// =============================================================================
// 8. Shutdown Flush (Keep ORB1 + ORB2), Fail-Closed Reload, Fork, Delete & Scan
// =============================================================================

/// Clean shutdown / cold-eviction flush: verifies & fsyncs `records.orb1`, `media.orb2`,
/// `dense.f16`, and `dense.ids`, records exact `orb1_bytes`/`orb1_crc32` and
/// `orb2_bytes`/`orb2_crc32`/`orb2_frame_count`/`orb2_tier_commit_hash` into `meta.bin`
/// atomically, and **KEEPS ALL ORB1 AND ORB2 FILES ON DISK** so they survive restarts!
pub fn flushAndKeepOnShutdown(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    meta: *SessionMeta,
) !void {
    const sdir = try ensureSessionDir(allocator, persist_dir, meta.owner_hash, meta.sessionId());
    defer allocator.free(sdir);

    const rec_path = try std.fs.path.join(allocator, &.{ sdir, RECORDS_FILE_NAME });
    defer allocator.free(rec_path);
    const era_path = try std.fs.path.join(allocator, &.{ sdir, ERA_CHRONICLE_FILE_NAME });
    defer allocator.free(era_path);
    const orb2_path = try std.fs.path.join(allocator, &.{ sdir, ORB2_FILE_NAME });
    defer allocator.free(orb2_path);
    const dense_path = try std.fs.path.join(allocator, &.{ sdir, DENSE_FILE_NAME });
    defer allocator.free(dense_path);
    const ids_path = try std.fs.path.join(allocator, &.{ sdir, DENSE_IDS_FILE_NAME });
    defer allocator.free(ids_path);

    // Verify and fsync ORB1 + Tier-3 Era Chronicle + any rolling circular ring segments
    try fsyncFileIfExists(rec_path);
    const orb1_res = try verifyOrb1File(rec_path, 0, 0);
    meta.orb1_bytes = orb1_res.file_bytes;
    meta.orb1_crc32 = orb1_res.file_crc32;
    try fsyncFileIfExists(era_path);
    const era_res = try verifyOrb1File(era_path, 0, 0);
    meta.era_chronicle_bytes = era_res.file_bytes;
    meta.era_chronicle_crc32 = era_res.file_crc32;
    _ = try verifyRingSegmentsInSessionDir(allocator, sdir, true);

    // Verify and fsync ORB2 (if present)
    try fsyncFileIfExists(orb2_path);
    const orb2_res = try verifyOrb2File(orb2_path, null, 0, 0);
    meta.orb2_bytes = orb2_res.file_bytes;
    meta.orb2_crc32 = orb2_res.file_crc32;
    meta.orb2_frame_count = orb2_res.frame_count;
    meta.orb2_tier_commit_hash = orb2_res.tier_commit_hash;

    // Verify and fsync dense.f16 + dense.ids (if present)
    try fsyncFileIfExists(dense_path);
    try verifyDenseFile(dense_path);
    try fsyncFileIfExists(ids_path);

    meta.last_access_ns = std.time.nanoTimestamp();
    try saveSessionMeta(allocator, persist_dir, meta);
}

fn parseEraSpanEnd(text: []const u8) ?u64 {
    if (!std.mem.startsWith(u8, text, "[TIER3_ERA_CHRONICLE ")) return null;
    const close_br = std.mem.indexOfScalar(u8, text, ']') orelse return null;
    const hdr = text[0..close_br];
    const dots = std.mem.indexOf(u8, hdr, "..") orelse return null;
    const end_slice = hdr[dots + 2 ..];
    var len: usize = 0;
    while (len < end_slice.len and std.ascii.isDigit(end_slice[len])) : (len += 1) {}
    if (len == 0) return null;
    return std.fmt.parseInt(u64, end_slice[0..len], 10) catch null;
}

fn replayOrb1FileInto(
    allocator: std.mem.Allocator,
    file_path: []const u8,
    seg_idx_opt: ?u64,
    seg_tokens: u64,
    is_era_file: bool,
    meta: *SessionMeta,
    records: *std.ArrayList(PersistedRecord),
    id_to_idx: *std.AutoHashMap(u32, usize),
) !void {
    const rfd = try openHardenedFile(file_path, false, false, false);
    defer std.posix.close(rfd);
    const raw = try readAllFdAlloc(allocator, rfd, 512 * 1024 * 1024);
    defer allocator.free(raw);

    var off: usize = 0;
    while (off < raw.len) {
        if (off + REC_FRAME_HDR_BYTES_V1 + 4 > raw.len) return error.CorruptRecordFrame;
        if (!std.mem.eql(u8, raw[off .. off + 4], &REC_MAGIC)) {
            return error.CorruptRecordFrame;
        }
        const hdr_bytes = recFrameHeaderBytes(raw[off + 4]) orelse return error.CorruptRecordFrame;
        if (off + hdr_bytes + 4 > raw.len) return error.CorruptRecordFrame;
        const text_len: usize = @intCast(std.mem.readInt(u32, raw[off + 28 ..][0..4], .little));
        if (text_len > MAX_RECORD_TEXT_BYTES) return error.CorruptRecordFrame;
        const frame_len = hdr_bytes + text_len + 4;
        if (off + frame_len > raw.len) return error.CorruptRecordFrame;
        const stored_crc = std.mem.readInt(u32, raw[off + hdr_bytes + text_len ..][0..4], .little);
        const calc_crc = std.hash.Crc32.hash(raw[off .. off + hdr_bytes + text_len]);
        if (stored_crc != calc_crc) return error.CorruptRecordFrame;

        const kind_raw = raw[off + 5];
        const role = raw[off + 6];
        const prov_level = raw[off + 7];
        const rec_id = std.mem.readInt(u32, raw[off + 8 ..][0..4], .little);
        const start_tok = std.mem.readInt(u32, raw[off + 12 ..][0..4], .little);
        const tok_len = std.mem.readInt(u32, raw[off + 16 ..][0..4], .little);
        const raw_flags = std.mem.readInt(u32, raw[off + 20 ..][0..4], .little);
        const flags: u32 = raw_flags | (if (is_era_file) RecordFlag.ERA_CHRONICLE else 0);
        const superseded_by = std.mem.readInt(u32, raw[off + 24 ..][0..4], .little);
        const frame_abs_end: u64 = if (hdr_bytes == REC_FRAME_HDR_BYTES_V2)
            std.mem.readInt(u64, raw[off + 36 ..][0..8], .little)
        else
            0;
        const text_slice = raw[off + hdr_bytes .. off + hdr_bytes + text_len];

        switch (kind_raw) {
            @intFromEnum(FrameKind.record) => {
                if (id_to_idx.get(rec_id)) |existing_idx| {
                    // Upsert if record was written to both a ring segment and records.orb1 (e.g. pinned)
                    if (records.items[existing_idx].text.len == 0 and text_slice.len > 0) {
                        allocator.free(records.items[existing_idx].text);
                        records.items[existing_idx].text = try allocator.dupe(u8, text_slice);
                    }
                    records.items[existing_idx].flags |= flags;
                    if (frame_abs_end > 0) {
                        records.items[existing_idx].abs_end_tok = frame_abs_end;
                    }
                    if ((flags & RecordFlag.PINNED) != 0) meta.addPinned(rec_id) catch {};
                } else {
                    const dup = try allocator.dupe(u8, text_slice);
                    errdefer allocator.free(dup);
                    const idx = records.items.len;
                    // Gate legacy v1 text-based span parsing strictly on trusted Era Chronicle flag/file
                    // so untrusted user/assistant/tool text can NEVER spoof `abs_end_tok`.
                    const is_trusted_era = is_era_file or ((flags & RecordFlag.ERA_CHRONICLE) != 0);
                    const eff_abs_end: u64 = if (frame_abs_end > 0)
                        frame_abs_end
                    else if (is_trusted_era)
                        (parseEraSpanEnd(text_slice) orelse (@as(u64, start_tok) + @as(u64, @max(tok_len, 1))))
                    else if (seg_idx_opt) |sidx| blk_seg: {
                        const seg_sz = @max(seg_tokens, MIN_ROLLING_SEGMENT_TOKENS);
                        const seg_lo = sidx *| seg_sz;
                        const seg_hi = (sidx +| 1) *| seg_sz;
                        if (meta.total_tokens > seg_lo and meta.total_tokens < seg_hi) {
                            break :blk_seg meta.total_tokens;
                        }
                        break :blk_seg seg_hi;
                    } else @as(u64, start_tok) + @as(u64, @max(tok_len, 1));
                    try records.append(.{
                        .rec_id = rec_id,
                        .role = role,
                        .prov_level = prov_level,
                        .start_tok = start_tok,
                        .tok_len = tok_len,
                        .flags = flags,
                        .superseded_by = superseded_by,
                        .abs_end_tok = eff_abs_end,
                        .text = dup,
                    });
                    try id_to_idx.put(rec_id, idx);
                    if ((flags & RecordFlag.PINNED) != 0) meta.addPinned(rec_id) catch {};
                }
            },
            @intFromEnum(FrameKind.tombstone) => {
                if (id_to_idx.get(rec_id)) |idx| {
                    records.items[idx].flags |= RecordFlag.TOMBSTONED;
                    records.items[idx].flags &= ~RecordFlag.PINNED;
                    @memset(records.items[idx].text, 0);
                    allocator.free(records.items[idx].text);
                    records.items[idx].text = try allocator.alloc(u8, 0);
                }
                meta.removePinned(rec_id);
            },
            @intFromEnum(FrameKind.pin_flag) => {
                const is_pin = (flags & RecordFlag.PINNED) != 0;
                if (id_to_idx.get(rec_id)) |idx| {
                    if (is_pin) {
                        records.items[idx].flags |= RecordFlag.PINNED;
                    } else {
                        records.items[idx].flags &= ~RecordFlag.PINNED;
                    }
                }
                if (is_pin) {
                    meta.addPinned(rec_id) catch {};
                } else {
                    meta.removePinned(rec_id);
                }
            },
            @intFromEnum(FrameKind.supersede_edge) => {
                if (id_to_idx.get(rec_id)) |idx| {
                    records.items[idx].flags |= RecordFlag.SUPERSEDED;
                    records.items[idx].superseded_by = superseded_by;
                }
            },
            else => return error.CorruptRecordFrame,
        }
        off += frame_len;
    }
}

/// Loads a persisted session from disk with strict fail-closed verification:
///   1. Verifies `meta.bin` CRC32, `owner_hash`, and `session_id`.
///   2. Verifies `records.orb1` AND any live `ring/seg_*.orb1` segments strictly
///      fail-closed (every frame CRC32 + sealed checksum) and replays tombstones/pins/supersedes.
///   3. Verifies `media.orb2` strictly fail-closed (64 B header + every 80 B frame
///      header + streaming `rec_crc32` + sealed prefix/file CRC32) when present or
///      expected by `meta.orb2_bytes > 0`.
///   4. Verifies `dense.f16` header + payload CRC32 and opens zero-copy `mmap`.
pub fn loadSessionFromDisk(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    owner_hash: [32]u8,
    session_id: []const u8,
) !LoadedSession {
    var meta = try loadSessionMeta(allocator, persist_dir, owner_hash, session_id);
    const sdir = try sessionDirPathAlloc(allocator, persist_dir, owner_hash, session_id);
    defer allocator.free(sdir);

    const rec_path = try std.fs.path.join(allocator, &.{ sdir, RECORDS_FILE_NAME });
    defer allocator.free(rec_path);
    const era_path = try std.fs.path.join(allocator, &.{ sdir, ERA_CHRONICLE_FILE_NAME });
    defer allocator.free(era_path);
    const orb2_path = try std.fs.path.join(allocator, &.{ sdir, ORB2_FILE_NAME });
    defer allocator.free(orb2_path);

    // 1. Strict fail-closed ORB1 + Tier-3 Era Chronicle + circular ring segment verification
    const orb1_ver = try verifyOrb1File(rec_path, meta.orb1_bytes, meta.orb1_crc32);
    const era_ver = try verifyOrb1File(era_path, meta.era_chronicle_bytes, meta.era_chronicle_crc32);
    _ = try verifyRingSegmentsInSessionDir(allocator, sdir, false);

    // 2. Strict fail-closed ORB2 verification (header + every frame + sealed checksum)
    const exp_tch: ?u64 = if (meta.orb2_tier_commit_hash != 0) meta.orb2_tier_commit_hash else null;
    const orb2_ver = try verifyOrb2File(orb2_path, exp_tch, meta.orb2_bytes, meta.orb2_crc32);
    if (meta.orb2_bytes > 0 and orb2_ver.file_bytes == meta.orb2_bytes and orb2_ver.frame_count != meta.orb2_frame_count) {
        return error.CorruptOrb2Crc;
    }

    // 3. Replay verified rolling ring segments FIRST (oldest -> newest), then `records.orb1`
    //    (which holds pinned records, tombstones, pin flags, and supersede edges so mutations win!).
    var records = std.ArrayList(PersistedRecord).init(allocator);
    errdefer {
        for (records.items) |r| allocator.free(r.text);
        records.deinit();
    }

    var id_to_idx = std.AutoHashMap(u32, usize).init(allocator);
    defer id_to_idx.deinit();

    var segs = try listSortedRingSegmentsAlloc(allocator, sdir);
    defer {
        for (segs.items) |it| allocator.free(it.name);
        segs.deinit();
    }
    for (segs.items) |seg| {
        const sp = try std.fs.path.join(allocator, &.{ sdir, RING_DIR_NAME, seg.name });
        defer allocator.free(sp);
        try replayOrb1FileInto(allocator, sp, seg.seg_idx, meta.rolling_segment_tokens, false, &meta, &records, &id_to_idx);
    }
    if (era_ver.file_bytes > 0) {
        try replayOrb1FileInto(allocator, era_path, null, meta.rolling_segment_tokens, true, &meta, &records, &id_to_idx);
    }
    if (orb1_ver.file_bytes > 0) {
        try replayOrb1FileInto(allocator, rec_path, null, meta.rolling_segment_tokens, false, &meta, &records, &id_to_idx);
    }

    // 4. Open verified zero-copy mmap dense.f16
    var dense = try openDenseSlabMmap(allocator, sdir);
    errdefer dense.deinit();

    return LoadedSession{
        .allocator = allocator,
        .meta = meta,
        .records = records,
        .dense = dense,
        .orb1_bytes = orb1_ver.file_bytes,
        .orb1_crc32 = orb1_ver.file_crc32,
        .orb2_present = (orb2_ver.file_bytes >= ORB2_FILE_HEADER_SIZE),
        .orb2_bytes = orb2_ver.file_bytes,
        .orb2_crc32 = orb2_ver.file_crc32,
        .orb2_frame_count = orb2_ver.frame_count,
        .orb2_tier_commit_hash = orb2_ver.tier_commit_hash,
    };
}

fn copyFileHardened(allocator: std.mem.Allocator, src: []const u8, dst: []const u8) !void {
    const sfd = openHardenedFile(src, false, false, false) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer std.posix.close(sfd);
    const dfd = try openHardenedFile(dst, true, true, true);
    defer std.posix.close(dfd);

    const buf = try allocator.alloc(u8, STREAM_BUF_BYTES);
    defer allocator.free(buf);
    var off: u64 = 0;
    while (true) {
        const n = try std.posix.pread(sfd, buf, off);
        if (n == 0) break;
        try pwriteAllFd(dfd, buf[0..n], off);
        off += @intCast(n);
    }
    try std.posix.fsync(dfd);
}

/// Forks (branches) a persisted session directory under the SAME `owner_hash` into
/// `dst_session_id`. Uses safe copies for mutable append logs (`records.orb1`,
/// `media.orb2`, `dense.f16`, `dense.ids`) and writes a fresh sealed `meta.bin`
/// bound to `dst_session_id` so subsequent appends/tombstones on the branch never
/// mutate the parent session!
pub fn forkSessionDir(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    owner_hash: [32]u8,
    src_session_id: []const u8,
    dst_session_id: []const u8,
) !void {
    try validateSessionId(src_session_id);
    try validateSessionId(dst_session_id);
    if (std.mem.eql(u8, src_session_id, dst_session_id)) return error.InvalidSessionId;

    var src_meta = try loadSessionMeta(allocator, persist_dir, owner_hash, src_session_id);
    const src_dir = try sessionDirPathAlloc(allocator, persist_dir, owner_hash, src_session_id);
    defer allocator.free(src_dir);
    const dst_dir = try ensureSessionDir(allocator, persist_dir, owner_hash, dst_session_id);
    defer allocator.free(dst_dir);

    const files = [_][]const u8{ RECORDS_FILE_NAME, ERA_CHRONICLE_FILE_NAME, ORB2_FILE_NAME, DENSE_FILE_NAME, DENSE_IDS_FILE_NAME };
    for (files) |fnm| {
        const sp = try std.fs.path.join(allocator, &.{ src_dir, fnm });
        defer allocator.free(sp);
        const dp = try std.fs.path.join(allocator, &.{ dst_dir, fnm });
        defer allocator.free(dp);
        try copyFileHardened(allocator, sp, dp);
    }

    // Copy any live circular ring segments into the forked session dir
    var src_segs = try listSortedRingSegmentsAlloc(allocator, src_dir);
    defer {
        for (src_segs.items) |it| allocator.free(it.name);
        src_segs.deinit();
    }
    if (src_segs.items.len > 0) {
        const dst_ring = try std.fs.path.join(allocator, &.{ dst_dir, RING_DIR_NAME });
        defer allocator.free(dst_ring);
        try ensurePrivateDir(dst_ring);
        for (src_segs.items) |seg| {
            const sp = try std.fs.path.join(allocator, &.{ src_dir, RING_DIR_NAME, seg.name });
            defer allocator.free(sp);
            const dp = try std.fs.path.join(allocator, &.{ dst_ring, seg.name });
            defer allocator.free(dp);
            try copyFileHardened(allocator, sp, dp);
        }
    }

    @memset(&src_meta.session_id_buf, 0);
    @memcpy(src_meta.session_id_buf[0..dst_session_id.len], dst_session_id);
    src_meta.session_id_len = @intCast(dst_session_id.len);
    try flushAndKeepOnShutdown(allocator, persist_dir, &src_meta);
}

/// EXPLICIT DELETE ONLY (`DELETE /v1/orbital/sessions/{id}`): verifies `owner_hash`
/// if `meta.bin` is readable, unlinks `records.orb1`, `media.orb2`, `dense.f16`,
/// `dense.ids`, `meta.bin`, and removes the session directory cleanly.
/// Never called on normal server shutdown or LRU cold eviction!
pub fn deleteSessionDir(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
    owner_hash: [32]u8,
    session_id: []const u8,
) !void {
    const sdir = try sessionDirPathAlloc(allocator, persist_dir, owner_hash, session_id);
    defer allocator.free(sdir);

    // If meta.bin is intact, verify owner_hash matches before deleting
    const mpath = try std.fs.path.join(allocator, &.{ sdir, META_FILE_NAME });
    defer allocator.free(mpath);
    if (openHardenedFile(mpath, false, false, false)) |mfd| {
        defer std.posix.close(mfd);
        if (readAllFdAlloc(allocator, mfd, 1024 * 1024)) |raw| {
            defer allocator.free(raw);
            if (decodeMeta(raw)) |m| {
                if (!std.mem.eql(u8, &m.owner_hash, &owner_hash)) return error.InsecureOwner;
            } else |_| {}
        } else |_| {}
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }

    // Remove any circular ring segment files inside `<sdir>/ring/`
    const rdir_path = try std.fs.path.join(allocator, &.{ sdir, RING_DIR_NAME });
    defer allocator.free(rdir_path);
    if (std.fs.cwd().openDir(rdir_path, .{ .iterate = true })) |rdir_val| {
        var rdir = rdir_val;
        defer rdir.close();
        var rit = rdir.iterate();
        while (try rit.next()) |rent| {
            if (rent.kind == .file or rent.kind == .sym_link) {
                rdir.deleteFile(rent.name) catch {};
            }
        }
    } else |_| {}
    std.fs.cwd().deleteDir(rdir_path) catch {};

    var dir = std.fs.cwd().openDir(sdir, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    {
        defer dir.close();
        var it = dir.iterate();
        while (try it.next()) |ent| {
            if (ent.kind == .file or ent.kind == .sym_link) {
                dir.deleteFile(ent.name) catch {};
            }
        }
    }
    std.fs.cwd().deleteDir(sdir) catch {};

    const hex16 = ownerHashHex16(owner_hash);
    const odir = try std.fs.path.join(allocator, &.{ persist_dir, &hex16 });
    defer allocator.free(odir);
    std.fs.cwd().deleteDir(odir) catch {};
}

/// Scans `<persist_dir>/<owner_hex16>/<session_id>/` on server startup with strict
/// fail-closed checksum & owner verification across `meta.bin`, `records.orb1`,
/// `media.orb2`, and `dense.f16`. Corrupted or wrong-owner sessions are rejected
/// cleanly (counted in `rejected_corrupt` / `rejected_owner`) without crashing.
/// Uses 0 B persistent record/dense RAM!
pub fn scanCatalogDetailed(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
) !ScanCatalogDetailedResult {
    var result = ScanCatalogDetailedResult{
        .entries = std.ArrayList(CatalogEntry).init(allocator),
    };
    errdefer result.deinit(allocator);

    var root = std.fs.cwd().openDir(persist_dir, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound => return result,
        else => return err,
    };
    defer root.close();

    var oit = root.iterate();
    while (try oit.next()) |oent| {
        if (oent.kind != .directory or oent.name.len != 16) continue;
        const odir_path = try std.fs.path.join(allocator, &.{ persist_dir, oent.name });
        defer allocator.free(odir_path);

        var odir = std.fs.cwd().openDir(odir_path, .{ .iterate = true }) catch continue;
        defer odir.close();

        var sit = odir.iterate();
        while (try sit.next()) |sent| {
            if (sent.kind != .directory) continue;
            if (result.entries.items.len >= MAX_PERSISTED_SESSIONS) return result;
            validateSessionId(sent.name) catch {
                result.rejected_corrupt += 1;
                continue;
            };

            const sdir = try std.fs.path.join(allocator, &.{ odir_path, sent.name });
            defer allocator.free(sdir);

            const mpath = try std.fs.path.join(allocator, &.{ sdir, META_FILE_NAME });
            defer allocator.free(mpath);
            const fd = openHardenedFile(mpath, false, false, false) catch {
                result.rejected_corrupt += 1;
                continue;
            };
            defer std.posix.close(fd);
            const raw = readAllFdAlloc(allocator, fd, 1024 * 1024) catch {
                result.rejected_corrupt += 1;
                continue;
            };
            defer allocator.free(raw);
            const meta = decodeMeta(raw) catch {
                result.rejected_corrupt += 1;
                continue;
            };
            const expect_hex = ownerHashHex16(meta.owner_hash);
            if (!std.mem.eql(u8, &expect_hex, oent.name)) {
                result.rejected_owner += 1;
                continue;
            }
            if (!std.mem.eql(u8, meta.sessionId(), sent.name)) {
                result.rejected_corrupt += 1;
                continue;
            }

            // Strict fail-closed ORB1 + Tier-3 Era Chronicle + circular ring segments verification
            const rpath = try std.fs.path.join(allocator, &.{ sdir, RECORDS_FILE_NAME });
            defer allocator.free(rpath);
            _ = verifyOrb1File(rpath, meta.orb1_bytes, meta.orb1_crc32) catch {
                result.rejected_corrupt += 1;
                continue;
            };
            const epath = try std.fs.path.join(allocator, &.{ sdir, ERA_CHRONICLE_FILE_NAME });
            defer allocator.free(epath);
            _ = verifyOrb1File(epath, meta.era_chronicle_bytes, meta.era_chronicle_crc32) catch {
                result.rejected_corrupt += 1;
                continue;
            };
            _ = verifyRingSegmentsInSessionDir(allocator, sdir, false) catch {
                result.rejected_corrupt += 1;
                continue;
            };

            // Strict fail-closed ORB2 verification
            const o2path = try std.fs.path.join(allocator, &.{ sdir, ORB2_FILE_NAME });
            defer allocator.free(o2path);
            const exp_tch: ?u64 = if (meta.orb2_tier_commit_hash != 0) meta.orb2_tier_commit_hash else null;
            const o2ver = verifyOrb2File(o2path, exp_tch, meta.orb2_bytes, meta.orb2_crc32) catch {
                result.rejected_corrupt += 1;
                continue;
            };
            if (meta.orb2_bytes > 0 and o2ver.file_bytes == meta.orb2_bytes and o2ver.frame_count != meta.orb2_frame_count) {
                result.rejected_corrupt += 1;
                continue;
            }

            // Strict fail-closed dense.f16 verification (zero mmap retained)
            const dpath = try std.fs.path.join(allocator, &.{ sdir, DENSE_FILE_NAME });
            defer allocator.free(dpath);
            verifyDenseFile(dpath) catch {
                result.rejected_corrupt += 1;
                continue;
            };

            var hex16: [16]u8 = undefined;
            @memcpy(&hex16, oent.name[0..16]);
            try result.entries.append(.{
                .owner_hex16 = hex16,
                .owner_hash = meta.owner_hash,
                .session_id = try allocator.dupe(u8, meta.sessionId()),
                .total_tokens = meta.total_tokens,
                .record_count = meta.record_count,
                .orb2_present = (o2ver.file_bytes >= ORB2_FILE_HEADER_SIZE),
                .orb2_frame_count = o2ver.frame_count,
                .last_access_ns = meta.last_access_ns,
                .hot = false,
            });
        }
    }
    return result;
}

pub fn scanCatalog(
    allocator: std.mem.Allocator,
    persist_dir: []const u8,
) !std.ArrayList(CatalogEntry) {
    const detailed = try scanCatalogDetailed(allocator, persist_dir);
    return detailed.entries;
}

pub fn deinitCatalogList(allocator: std.mem.Allocator, list: *std.ArrayList(CatalogEntry)) void {
    for (list.items) |e| allocator.free(e.session_id);
    list.deinit();
}

// =============================================================================
// 9. LRU Session Catalog Manager (<= 256 Hot RAM, <= 16,384 Persisted on Disk)
// =============================================================================

pub const EvictionVictim = struct {
    owner_hash: [32]u8,
    session_id: []u8,
};

pub const SessionLruCatalog = struct {
    allocator: std.mem.Allocator,
    max_hot_ram: usize,
    max_disk_sessions: usize,
    entries: std.StringHashMap(CatalogEntry),
    hot_count: usize = 0,
    evictions_total: u64 = 0,
    last_rejected_corrupt: usize = 0,
    last_rejected_owner: usize = 0,
    access_seq: i128 = 1,

    pub fn init(
        allocator: std.mem.Allocator,
        max_hot_ram: usize,
        max_disk_sessions: usize,
    ) SessionLruCatalog {
        return .{
            .allocator = allocator,
            .max_hot_ram = @max(@as(usize, 1), max_hot_ram),
            .max_disk_sessions = @min(@max(@as(usize, 1), max_disk_sessions), MAX_PERSISTED_SESSIONS),
            .entries = std.StringHashMap(CatalogEntry).init(allocator),
        };
    }

    /// Frees in-memory catalog bookkeeping ONLY — NEVER unlinks persisted ORB1/ORB2 files!
    pub fn deinit(self: *SessionLruCatalog) void {
        var it = self.entries.iterator();
        while (it.next()) |kv| {
            self.allocator.free(kv.key_ptr.*);
            self.allocator.free(kv.value_ptr.session_id);
        }
        self.entries.deinit();
    }

    fn makeKeyAlloc(allocator: std.mem.Allocator, owner_hash: [32]u8, session_id: []const u8) ![]u8 {
        const hex16 = ownerHashHex16(owner_hash);
        return std.fmt.allocPrint(allocator, "{s}/{s}", .{ &hex16, session_id });
    }

    pub fn populateFromDisk(self: *SessionLruCatalog, persist_dir: []const u8) !usize {
        var detailed = try scanCatalogDetailed(self.allocator, persist_dir);
        defer detailed.deinit(self.allocator);
        self.last_rejected_corrupt = detailed.rejected_corrupt;
        self.last_rejected_owner = detailed.rejected_owner;

        var loaded: usize = 0;
        for (detailed.entries.items) |ent| {
            if (self.entries.count() >= self.max_disk_sessions) break;
            const key = try makeKeyAlloc(self.allocator, ent.owner_hash, ent.session_id);
            errdefer self.allocator.free(key);
            if (self.entries.contains(key)) {
                self.allocator.free(key);
                continue;
            }
            const sid_dup = try self.allocator.dupe(u8, ent.session_id);
            errdefer self.allocator.free(sid_dup);
            var copy = ent;
            copy.session_id = sid_dup;
            copy.hot = false;
            try self.entries.put(key, copy);
            loaded += 1;
        }
        return loaded;
    }

    pub fn diskCount(self: *const SessionLruCatalog) usize {
        return self.entries.count();
    }

    pub fn hotCount(self: *const SessionLruCatalog) usize {
        return self.hot_count;
    }

    pub fn contains(self: *const SessionLruCatalog, owner_hash: [32]u8, session_id: []const u8) bool {
        var key_buf: [16 + 1 + MAX_SESSION_ID_LEN]u8 = undefined;
        if (session_id.len > MAX_SESSION_ID_LEN) return false;
        const hex16 = ownerHashHex16(owner_hash);
        @memcpy(key_buf[0..16], &hex16);
        key_buf[16] = '/';
        @memcpy(key_buf[17 .. 17 + session_id.len], session_id);
        if (self.entries.get(key_buf[0 .. 17 + session_id.len])) |e| {
            return std.mem.eql(u8, &e.owner_hash, &owner_hash);
        }
        return false;
    }

    pub fn isHot(self: *const SessionLruCatalog, owner_hash: [32]u8, session_id: []const u8) bool {
        var key_buf: [16 + 1 + MAX_SESSION_ID_LEN]u8 = undefined;
        if (session_id.len > MAX_SESSION_ID_LEN) return false;
        const hex16 = ownerHashHex16(owner_hash);
        @memcpy(key_buf[0..16], &hex16);
        key_buf[16] = '/';
        @memcpy(key_buf[17 .. 17 + session_id.len], session_id);
        if (self.entries.get(key_buf[0 .. 17 + session_id.len])) |e| {
            return std.mem.eql(u8, &e.owner_hash, &owner_hash) and e.hot;
        }
        return false;
    }

    /// Registers or promotes `(owner_hash, session_id)` into the hot RAM tier.
    /// If promoting would exceed `max_hot_ram` (default 256), evicts the least-recently-used
    /// hot session to cold disk (`hot = false`) and returns an owned `EvictionVictim` so the
    /// caller can flush/drop its RAM state cleanly (keeping ORB1/ORB2 on disk!).
    pub fn touchAndPromoteHot(
        self: *SessionLruCatalog,
        owner_hash: [32]u8,
        session_id: []const u8,
        total_tokens: u64,
        record_count: u32,
    ) !?EvictionVictim {
        try validateSessionId(session_id);
        self.access_seq += 1;
        const now_ts = self.access_seq;

        var key_buf: [16 + 1 + MAX_SESSION_ID_LEN]u8 = undefined;
        const hex16 = ownerHashHex16(owner_hash);
        @memcpy(key_buf[0..16], &hex16);
        key_buf[16] = '/';
        @memcpy(key_buf[17 .. 17 + session_id.len], session_id);
        const key_slice = key_buf[0 .. 17 + session_id.len];

        if (self.entries.getPtr(key_slice)) |existing| {
            if (!std.mem.eql(u8, &existing.owner_hash, &owner_hash)) return error.InsecureOwner;
            existing.last_access_ns = now_ts;
            existing.total_tokens = total_tokens;
            existing.record_count = record_count;
            if (existing.hot) return null;
            const victim = try self.evictOneHotIfFull(key_slice);
            existing.hot = true;
            self.hot_count += 1;
            return victim;
        }

        if (self.entries.count() >= self.max_disk_sessions) return error.CatalogFull;
        const victim = try self.evictOneHotIfFull(null);

        const owned_key = try self.allocator.dupe(u8, key_slice);
        errdefer self.allocator.free(owned_key);
        const owned_sid = try self.allocator.dupe(u8, session_id);
        errdefer self.allocator.free(owned_sid);

        try self.entries.put(owned_key, .{
            .owner_hex16 = hex16,
            .owner_hash = owner_hash,
            .session_id = owned_sid,
            .total_tokens = total_tokens,
            .record_count = record_count,
            .last_access_ns = now_ts,
            .hot = true,
        });
        self.hot_count += 1;
        return victim;
    }

    pub fn markCold(self: *SessionLruCatalog, owner_hash: [32]u8, session_id: []const u8) void {
        var key_buf: [16 + 1 + MAX_SESSION_ID_LEN]u8 = undefined;
        if (session_id.len > MAX_SESSION_ID_LEN) return;
        const hex16 = ownerHashHex16(owner_hash);
        @memcpy(key_buf[0..16], &hex16);
        key_buf[16] = '/';
        @memcpy(key_buf[17 .. 17 + session_id.len], session_id);
        if (self.entries.getPtr(key_buf[0 .. 17 + session_id.len])) |e| {
            if (std.mem.eql(u8, &e.owner_hash, &owner_hash) and e.hot) {
                e.hot = false;
                self.hot_count -= 1;
            }
        }
    }

    pub fn remove(self: *SessionLruCatalog, owner_hash: [32]u8, session_id: []const u8) void {
        var key_buf: [16 + 1 + MAX_SESSION_ID_LEN]u8 = undefined;
        if (session_id.len > MAX_SESSION_ID_LEN) return;
        const hex16 = ownerHashHex16(owner_hash);
        @memcpy(key_buf[0..16], &hex16);
        key_buf[16] = '/';
        @memcpy(key_buf[17 .. 17 + session_id.len], session_id);
        if (self.entries.get(key_buf[0 .. 17 + session_id.len])) |e| {
            if (!std.mem.eql(u8, &e.owner_hash, &owner_hash)) return;
        }
        if (self.entries.fetchRemove(key_buf[0 .. 17 + session_id.len])) |kv| {
            if (kv.value.hot) self.hot_count -= 1;
            self.allocator.free(kv.key);
            self.allocator.free(kv.value.session_id);
        }
    }

    fn evictOneHotIfFull(self: *SessionLruCatalog, exclude_key: ?[]const u8) !?EvictionVictim {
        if (self.hot_count < self.max_hot_ram) return null;
        var oldest_ptr: ?*CatalogEntry = null;
        var it = self.entries.iterator();
        while (it.next()) |kv| {
            if (!kv.value_ptr.hot) continue;
            if (exclude_key) |ex| {
                if (std.mem.eql(u8, kv.key_ptr.*, ex)) continue;
            }
            if (oldest_ptr == null or kv.value_ptr.last_access_ns < oldest_ptr.?.last_access_ns) {
                oldest_ptr = kv.value_ptr;
            }
        }
        const victim_ent = oldest_ptr orelse return null;
        victim_ent.hot = false;
        self.hot_count -= 1;
        self.evictions_total += 1;
        return EvictionVictim{
            .owner_hash = victim_ent.owner_hash,
            .session_id = try self.allocator.dupe(u8, victim_ent.session_id),
        };
    }
};

// =============================================================================
// 10. Unit Tests
// =============================================================================

fn testOwnerHash(tag: u8) [32]u8 {
    var h: [32]u8 = undefined;
    for (0..32) |i| h[i] = tag ^ @as(u8, @intCast((i * 37 + 13) & 0xFF));
    return h;
}

/// Helper for tests: writes a spec-compliant ORB2 sidecar file (matching glimmer_orbital_orb2.zig).
fn writeTestOrb2File(
    orb2_path: []const u8,
    slot_id: u32,
    tier_commit_hash: u64,
    payloads: []const []const u8,
) !void {
    const fd = try openHardenedFile(orb2_path, true, true, true);
    defer std.posix.close(fd);

    var fhdr: [ORB2_FILE_HEADER_SIZE]u8 = [_]u8{0} ** ORB2_FILE_HEADER_SIZE;
    @memcpy(fhdr[0..4], &ORB2_FILE_MAGIC);
    std.mem.writeInt(u32, fhdr[4..8], ORB2_VERSION, .little);
    std.mem.writeInt(u32, fhdr[8..12], ORB2_TIER_MAGIC, .little);
    std.mem.writeInt(u32, fhdr[12..16], slot_id, .little);
    std.mem.writeInt(u64, fhdr[16..24], tier_commit_hash, .little);
    std.mem.writeInt(u32, fhdr[24..28], 0, .little);
    std.mem.writeInt(u32, fhdr[60..64], std.hash.Crc32.hash(fhdr[0..60]), .little);
    try writeAllFd(fd, &fhdr);

    for (payloads, 0..) |pay, idx| {
        var rhdr: [ORB2_FRAME_HEADER_SIZE]u8 = [_]u8{0} ** ORB2_FRAME_HEADER_SIZE;
        std.mem.writeInt(u32, rhdr[0..4], ORB2_FRAME_MAGIC, .little);
        std.mem.writeInt(u64, rhdr[4..12], @intCast(idx + 1), .little);
        std.mem.writeInt(u32, rhdr[12..16], @intCast(idx), .little);
        std.mem.writeInt(u32, rhdr[16..20], @intCast(idx * 256), .little);
        rhdr[20] = 1; // vision
        rhdr[21] = 1; // media_compressed
        rhdr[22] = ORB2_PROV_UNTRUSTED_EXTERNAL;
        rhdr[23] = 0;
        std.mem.writeInt(u64, rhdr[24..32], 0x1122_3344_5566_7788, .little);
        std.mem.writeInt(u16, rhdr[32..34], 1, .little);
        std.mem.writeInt(u16, rhdr[34..36], 14, .little);
        std.mem.writeInt(u16, rhdr[36..38], 14, .little);
        std.mem.writeInt(u32, rhdr[40..44], 196, .little);
        std.mem.writeInt(u64, rhdr[56..64], @intCast(pay.len), .little);
        std.mem.writeInt(u64, rhdr[64..72], 1_700_000_000 + @as(u64, @intCast(idx)), .little);
        std.mem.writeInt(u32, rhdr[72..76], @intCast(idx), .little);
        std.mem.writeInt(u32, rhdr[76..80], std.hash.Crc32.hash(rhdr[0..76]), .little);

        var rcrc = std.hash.Crc32.init();
        rcrc.update(&rhdr);
        rcrc.update(pay);
        var crc_le: [4]u8 = undefined;
        std.mem.writeInt(u32, &crc_le, rcrc.final(), .little);

        try writeAllFd(fd, &rhdr);
        try writeAllFd(fd, pay);
        try writeAllFd(fd, &crc_le);
    }
    try std.posix.fsync(fd);
}

test "glimmer_orbital_persist: ORB1 + ORB2 + dense.f16 survive shutdown & reload with checksum and owner checks" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const pdir = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(pdir);

    const owner = testOwnerHash(0xA1);
    const sid = "sess_reload_orb12";

    var meta = try SessionMeta.init(sid, owner);
    meta.total_tokens = 123_456;
    meta.record_count = 3;
    try meta.addPinned(0);
    try saveSessionMeta(alloc, pdir, &meta);

    // Populate ORB1 records + tombstone/pin/supersede mutations
    try appendRecord(alloc, pdir, owner, sid, 0, 1, 0, 24, RecordFlag.PINNED, NO_SUPERSEDE, 0, "Pinned fact: cluster_key = ALPHA_1107");
    try appendRecord(alloc, pdir, owner, sid, 1, 2, 1000, 30, 0, NO_SUPERSEDE, 2, "Secret to forget: SECRET_9999");
    try appendRecord(alloc, pdir, owner, sid, 2, 1, 2000, 28, 0, NO_SUPERSEDE, 0, "Updated fact: cluster_key = BETA_2241");
    try writeTombstone(alloc, pdir, owner, sid, 1);
    try writePinFlag(alloc, pdir, owner, sid, 2, true);
    try writeSupersedeEdge(alloc, pdir, owner, sid, 0, 2);

    // Populate ORB2 multimodal sidecar (`media.orb2`) with 2 valid frames
    const orb2_path = try orb2FilePathAlloc(alloc, pdir, owner, sid);
    defer alloc.free(orb2_path);
    const orb2_payloads = [_][]const u8{
        "JPEG_FRAME_0_PAYLOAD_ALPHA",
        "JPEG_FRAME_1_PAYLOAD_BETA_99",
    };
    try writeTestOrb2File(orb2_path, 0, 0x9988_7766_5544_3322, &orb2_payloads);

    // Populate dense.f16 (3 x 384-d FP16 vectors)
    var v0: [384]f32 = [_]f32{0.0} ** 384;
    var v1: [384]f32 = [_]f32{0.0} ** 384;
    var v2: [384]f32 = [_]f32{0.0} ** 384;
    for (0..384) |i| {
        v0[i] = @sin(@as(f32, @floatFromInt(i + 1)) * 0.13);
        v1[i] = @cos(@as(f32, @floatFromInt(i + 1)) * 0.27);
        v2[i] = @sin(@as(f32, @floatFromInt(i + 1)) * 0.41) + 0.5 * @cos(@as(f32, @floatFromInt(i)) * 0.07);
    }
    try appendDenseVecF16(alloc, pdir, owner, sid, 0, &v0);
    try appendDenseVecF16(alloc, pdir, owner, sid, 1, &v1);
    try appendDenseVecF16(alloc, pdir, owner, sid, 2, &v2);

    // Normal shutdown flush: seals ORB1 + ORB2 CRC32s and KEEPS BOTH files on disk!
    try flushAndKeepOnShutdown(alloc, pdir, &meta);
    try std.testing.expect(meta.orb1_bytes > 0);
    try std.testing.expect(meta.orb1_crc32 != 0);
    try std.testing.expect(meta.orb2_bytes > ORB2_FILE_HEADER_SIZE);
    try std.testing.expectEqual(@as(u32, 2), meta.orb2_frame_count);

    // Cold restart scan + reload
    var scanned = try scanCatalogDetailed(alloc, pdir);
    defer scanned.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 1), scanned.entries.items.len);
    try std.testing.expectEqual(@as(usize, 0), scanned.rejected_corrupt);
    try std.testing.expectEqual(@as(usize, 0), scanned.rejected_owner);
    try std.testing.expect(scanned.entries.items[0].orb2_present);
    try std.testing.expectEqual(@as(u32, 2), scanned.entries.items[0].orb2_frame_count);

    var loaded = try loadSessionFromDisk(alloc, pdir, owner, sid);
    defer loaded.deinit();

    try std.testing.expectEqual(@as(u64, 123_456), loaded.meta.total_tokens);
    try std.testing.expect(loaded.orb2_present);
    try std.testing.expectEqual(@as(u32, 2), loaded.orb2_frame_count);
    try std.testing.expectEqual(meta.orb1_crc32, loaded.orb1_crc32);
    try std.testing.expectEqual(meta.orb2_crc32, loaded.orb2_crc32);
    try std.testing.expectEqual(@as(usize, 3), loaded.records.items.len);

    // Record 0: superseded by 2; Record 1: tombstoned & redacted; Record 2: pinned
    try std.testing.expect((loaded.records.items[0].flags & RecordFlag.SUPERSEDED) != 0);
    try std.testing.expectEqual(@as(u32, 2), loaded.records.items[0].superseded_by);
    try std.testing.expect((loaded.records.items[1].flags & RecordFlag.TOMBSTONED) != 0);
    try std.testing.expectEqual(@as(usize, 0), loaded.records.items[1].text.len);
    try std.testing.expect((loaded.records.items[2].flags & RecordFlag.PINNED) != 0);
    try std.testing.expectEqualStrings("Updated fact: cluster_key = BETA_2241", loaded.records.items[2].text);

    // Verify mmap FP16 dense slab accuracy vs exact normalized f32 (cosine >= 0.9995)
    try std.testing.expectEqual(@as(u32, 384), loaded.dense.dim);
    try std.testing.expectEqual(@as(u32, 3), loaded.dense.count);
    try std.testing.expectEqual(@as(?u32, 2), loaded.dense.recordIdAt(2));

    var q_norm: [384]f32 = undefined;
    var nsq: f64 = 0.0;
    for (v2) |x| nsq += @as(f64, x) * @as(f64, x);
    const inv = 1.0 / @sqrt(nsq);
    for (0..384) |i| q_norm[i] = @floatCast(@as(f64, v2[i]) * inv);

    const cos_self = loaded.dense.dotRowF32(2, &q_norm);
    const cos_other = loaded.dense.dotRowF32(0, &q_norm);
    try std.testing.expect(cos_self >= 0.9995);
    try std.testing.expect(cos_self > cos_other + 0.5);

    var dec: [384]f32 = undefined;
    try std.testing.expect(loaded.dense.readRowF32(2, &dec));
    var max_err: f32 = 0.0;
    for (0..384) |i| max_err = @max(max_err, @abs(dec[i] - q_norm[i]));
    try std.testing.expect(max_err < 1e-3);
}

test "glimmer_orbital_persist: fail-closed tamper detection on ORB1, ORB2, dense.f16, meta.bin & owner mismatch" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const pdir = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(pdir);

    const owner = testOwnerHash(0xC3);
    const wrong_owner = testOwnerHash(0xD4);
    const sid = "sess_tamper_chk";

    var meta = try SessionMeta.init(sid, owner);
    meta.record_count = 1;
    try saveSessionMeta(alloc, pdir, &meta);
    try appendRecord(alloc, pdir, owner, sid, 0, 1, 0, 20, 0, NO_SUPERSEDE, 0, "Verified ORB1 fact");
    const orb2_path = try orb2FilePathAlloc(alloc, pdir, owner, sid);
    defer alloc.free(orb2_path);
    const pay = [_][]const u8{"ORB2_MEDIA_BYTES_01"};
    try writeTestOrb2File(orb2_path, 0, 0xABCD_EF01_2345_6789, &pay);
    const vec = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
    try appendDenseVecF16(alloc, pdir, owner, sid, 0, &vec);
    try flushAndKeepOnShutdown(alloc, pdir, &meta);

    // 1. Wrong owner_hash MUST fail closed (SessionNotFound or InsecureOwner)
    try std.testing.expectError(error.SessionNotFound, loadSessionFromDisk(alloc, pdir, wrong_owner, sid));

    // Even if wrong_owner shares the same 16-hex prefix directory, full 32-byte owner_hash check MUST reject!
    var colliding_prefix_owner = owner;
    colliding_prefix_owner[31] ^= 0xFF;
    try std.testing.expectError(error.InsecureOwner, loadSessionFromDisk(alloc, pdir, colliding_prefix_owner, sid));

    const sdir = try sessionDirPathAlloc(alloc, pdir, owner, sid);
    defer alloc.free(sdir);

    // 2. Bit-flip 1 byte inside media.orb2 payload -> loadSessionFromDisk fails closed AND scanCatalog skips cleanly
    {
        const fd = try openHardenedFile(orb2_path, true, false, false);
        defer std.posix.close(fd);
        var b: [1]u8 = undefined;
        _ = try std.posix.pread(fd, &b, ORB2_FILE_HEADER_SIZE + ORB2_FRAME_HEADER_SIZE + 2);
        b[0] ^= 0x01;
        try pwriteAllFd(fd, &b, ORB2_FILE_HEADER_SIZE + ORB2_FRAME_HEADER_SIZE + 2);
    }
    try std.testing.expectError(error.CorruptOrb2Crc, loadSessionFromDisk(alloc, pdir, owner, sid));
    {
        var sc = try scanCatalogDetailed(alloc, pdir);
        defer sc.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 0), sc.entries.items.len);
        try std.testing.expectEqual(@as(usize, 1), sc.rejected_corrupt);
    }
    // Restore bit in media.orb2
    {
        const fd = try openHardenedFile(orb2_path, true, false, false);
        defer std.posix.close(fd);
        var b: [1]u8 = undefined;
        _ = try std.posix.pread(fd, &b, ORB2_FILE_HEADER_SIZE + ORB2_FRAME_HEADER_SIZE + 2);
        b[0] ^= 0x01;
        try pwriteAllFd(fd, &b, ORB2_FILE_HEADER_SIZE + ORB2_FRAME_HEADER_SIZE + 2);
    }

    // 3. Bit-flip 1 byte inside records.orb1 -> loadSessionFromDisk fails closed AND scanCatalog skips cleanly
    const rpath = try orb1FilePathAlloc(alloc, pdir, owner, sid);
    defer alloc.free(rpath);
    {
        const fd = try openHardenedFile(rpath, true, false, false);
        defer std.posix.close(fd);
        var b: [1]u8 = undefined;
        _ = try std.posix.pread(fd, &b, REC_FRAME_HDR_BYTES + 1);
        b[0] ^= 0x01;
        try pwriteAllFd(fd, &b, REC_FRAME_HDR_BYTES + 1);
    }
    try std.testing.expectError(error.CorruptRecordFrame, loadSessionFromDisk(alloc, pdir, owner, sid));
    {
        var sc = try scanCatalogDetailed(alloc, pdir);
        defer sc.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 0), sc.entries.items.len);
        try std.testing.expectEqual(@as(usize, 1), sc.rejected_corrupt);
    }
    // Restore bit in records.orb1
    {
        const fd = try openHardenedFile(rpath, true, false, false);
        defer std.posix.close(fd);
        var b: [1]u8 = undefined;
        _ = try std.posix.pread(fd, &b, REC_FRAME_HDR_BYTES + 1);
        b[0] ^= 0x01;
        try pwriteAllFd(fd, &b, REC_FRAME_HDR_BYTES + 1);
    }

    // 4. Bit-flip 1 byte inside dense.f16 -> fail closed on reload & scanCatalog
    const dpath = try std.fs.path.join(alloc, &.{ sdir, DENSE_FILE_NAME });
    defer alloc.free(dpath);
    {
        const fd = try openHardenedFile(dpath, true, false, false);
        defer std.posix.close(fd);
        var b: [1]u8 = undefined;
        _ = try std.posix.pread(fd, &b, DENSE_HEADER_SIZE + 1);
        b[0] ^= 0x01;
        try pwriteAllFd(fd, &b, DENSE_HEADER_SIZE + 1);
    }
    try std.testing.expectError(error.CorruptDenseCrc, loadSessionFromDisk(alloc, pdir, owner, sid));
    {
        var sc = try scanCatalogDetailed(alloc, pdir);
        defer sc.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 0), sc.entries.items.len);
        try std.testing.expectEqual(@as(usize, 1), sc.rejected_corrupt);
    }
    // Restore dense.f16 bit
    {
        const fd = try openHardenedFile(dpath, true, false, false);
        defer std.posix.close(fd);
        var b: [1]u8 = undefined;
        _ = try std.posix.pread(fd, &b, DENSE_HEADER_SIZE + 1);
        b[0] ^= 0x01;
        try pwriteAllFd(fd, &b, DENSE_HEADER_SIZE + 1);
    }

    // 5. Bit-flip 1 byte inside meta.bin -> fail closed on reload & scanCatalog
    const mpath = try std.fs.path.join(alloc, &.{ sdir, META_FILE_NAME });
    defer alloc.free(mpath);
    {
        const fd = try openHardenedFile(mpath, true, false, false);
        defer std.posix.close(fd);
        var b: [1]u8 = undefined;
        _ = try std.posix.pread(fd, &b, 42);
        b[0] ^= 0x01;
        try pwriteAllFd(fd, &b, 42);
    }
    try std.testing.expectError(error.CorruptMetaCrc, loadSessionFromDisk(alloc, pdir, owner, sid));
    {
        var sc = try scanCatalogDetailed(alloc, pdir);
        defer sc.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 0), sc.entries.items.len);
        try std.testing.expectEqual(@as(usize, 1), sc.rejected_corrupt);
    }

    // Reject path traversal session IDs fail-closed
    try std.testing.expectError(error.InvalidSessionId, validateSessionId("../escape"));
    try std.testing.expectError(error.InvalidSessionId, validateSessionId("a/b"));
}

test "glimmer_orbital_persist: branch isolation (ORB1 + ORB2), catalog scan, and explicit DELETE only" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const pdir = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(pdir);

    const owner = testOwnerHash(0xB2);
    var meta = try SessionMeta.init("parent_sess", owner);
    try saveSessionMeta(alloc, pdir, &meta);
    try appendRecord(alloc, pdir, owner, "parent_sess", 0, 1, 0, 12, 0, NO_SUPERSEDE, 0, "Shared base fact");
    const parent_o2 = try orb2FilePathAlloc(alloc, pdir, owner, "parent_sess");
    defer alloc.free(parent_o2);
    const pay = [_][]const u8{"PARENT_MEDIA_BLOB"};
    try writeTestOrb2File(parent_o2, 0, 0x1234_5678_9ABC_DEF0, &pay);
    const v = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    try appendDenseVecF16(alloc, pdir, owner, "parent_sess", 0, &v);
    try flushAndKeepOnShutdown(alloc, pdir, &meta);

    // Fork into child branch and mutate ONLY child
    try forkSessionDir(alloc, pdir, owner, "parent_sess", "child_branch");
    try appendRecord(alloc, pdir, owner, "child_branch", 1, 1, 100, 15, RecordFlag.PINNED, NO_SUPERSEDE, 0, "Branch-only override");
    try writeTombstone(alloc, pdir, owner, "child_branch", 0);

    var parent = try loadSessionFromDisk(alloc, pdir, owner, "parent_sess");
    defer parent.deinit();
    var child = try loadSessionFromDisk(alloc, pdir, owner, "child_branch");
    defer child.deinit();

    // Parent remains completely untouched (including ORB2)
    try std.testing.expectEqual(@as(usize, 1), parent.records.items.len);
    try std.testing.expect((parent.records.items[0].flags & RecordFlag.TOMBSTONED) == 0);
    try std.testing.expectEqualStrings("Shared base fact", parent.records.items[0].text);
    try std.testing.expect(parent.orb2_present);
    try std.testing.expectEqual(@as(u32, 1), parent.orb2_frame_count);

    // Child has tombstone on rec 0, branch-only rec 1, AND isolated ORB2 copy
    try std.testing.expectEqual(@as(usize, 2), child.records.items.len);
    try std.testing.expect((child.records.items[0].flags & RecordFlag.TOMBSTONED) != 0);
    try std.testing.expectEqualStrings("Branch-only override", child.records.items[1].text);
    try std.testing.expectEqual(@as(u32, 1), child.dense.count);
    try std.testing.expect(child.orb2_present);
    try std.testing.expectEqual(@as(u32, 1), child.orb2_frame_count);

    // Scan catalog recovers both sessions
    var cat = try scanCatalog(alloc, pdir);
    defer deinitCatalogList(alloc, &cat);
    try std.testing.expectEqual(@as(usize, 2), cat.items.len);

    // Explicit DELETE wipes BOTH ORB1 and ORB2 files + directories cleanly
    const child_o1 = try orb1FilePathAlloc(alloc, pdir, owner, "child_branch");
    defer alloc.free(child_o1);
    const child_o2 = try orb2FilePathAlloc(alloc, pdir, owner, "child_branch");
    defer alloc.free(child_o2);
    try deleteSessionDir(alloc, pdir, owner, "child_branch");
    try std.testing.expectError(error.FileNotFound, std.fs.cwd().access(child_o1, .{}));
    try std.testing.expectError(error.FileNotFound, std.fs.cwd().access(child_o2, .{}));

    try deleteSessionDir(alloc, pdir, owner, "parent_sess");
    var cat_after = try scanCatalog(alloc, pdir);
    defer deinitCatalogList(alloc, &cat_after);
    try std.testing.expectEqual(@as(usize, 0), cat_after.items.len);
}

test "glimmer_orbital_persist: LRU catalog handles 300 sessions (>256 hot cap) and restart recovery keeping ORB1+ORB2" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const pdir = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(pdir);

    var evict_count: usize = 0;
    {
        var lru = SessionLruCatalog.init(alloc, DEFAULT_MAX_HOT_RAM_SESSIONS, MAX_PERSISTED_SESSIONS);
        defer lru.deinit(); // Shutdown deinit MUST keep ORB1 + ORB2 files on disk!

        for (0..300) |i| {
            const owner = testOwnerHash(@intCast(i % 30));
            var sid_buf: [32]u8 = undefined;
            const sid = try std.fmt.bufPrint(&sid_buf, "lru_sess_{d:0>3}", .{i});
            var m = try SessionMeta.init(sid, owner);
            m.total_tokens = @intCast((i + 1) * 1000);
            m.record_count = 1;
            try saveSessionMeta(alloc, pdir, &m);
            try appendRecord(alloc, pdir, owner, sid, 0, 1, 0, 16, 0, NO_SUPERSEDE, 0, "persisted payload");
            if (i % 50 == 0) {
                const o2 = try orb2FilePathAlloc(alloc, pdir, owner, sid);
                defer alloc.free(o2);
                const p = [_][]const u8{"LRU_ORB2_BLOB"};
                try writeTestOrb2File(o2, 0, 0x5555_0000 + @as(u64, @intCast(i + 1)), &p);
            }
            try flushAndKeepOnShutdown(alloc, pdir, &m);

            if (try lru.touchAndPromoteHot(owner, sid, m.total_tokens, 1)) |victim| {
                alloc.free(victim.session_id);
                evict_count += 1;
            }
        }

        try std.testing.expectEqual(@as(usize, 300), lru.diskCount());
        try std.testing.expectEqual(@as(usize, 256), lru.hotCount());
        try std.testing.expectEqual(@as(usize, 44), evict_count);
        try std.testing.expectEqual(@as(u64, 44), lru.evictions_total);
        try std.testing.expect(!lru.isHot(testOwnerHash(0), "lru_sess_000"));
        try std.testing.expect(lru.isHot(testOwnerHash(299 % 30), "lru_sess_299"));
    }

    // Simulate server restart: fresh catalog populates all 300 sessions from disk at 0 hot RAM
    var restarted = SessionLruCatalog.init(alloc, DEFAULT_MAX_HOT_RAM_SESSIONS, MAX_PERSISTED_SESSIONS);
    defer restarted.deinit();
    const recovered = try restarted.populateFromDisk(pdir);
    try std.testing.expectEqual(@as(usize, 300), recovered);
    try std.testing.expectEqual(@as(usize, 0), restarted.hotCount());
    try std.testing.expectEqual(@as(usize, 0), restarted.last_rejected_corrupt);
    try std.testing.expect(restarted.contains(testOwnerHash(0), "lru_sess_000"));

    // Cold session 0 resumes seamlessly from disk with BOTH ORB1 and ORB2 intact!
    var s0 = try loadSessionFromDisk(alloc, pdir, testOwnerHash(0), "lru_sess_000");
    defer s0.deinit();
    try std.testing.expectEqual(@as(u64, 1000), s0.meta.total_tokens);
    try std.testing.expectEqualStrings("persisted payload", s0.records.items[0].text);
    try std.testing.expectEqual(@as(usize, 1), s0.records.items.len);
    try std.testing.expect(s0.orb2_present);
    try std.testing.expectEqual(@as(u32, 1), s0.orb2_frame_count);
}

test "per-user rolling circular ORB1: meta.bin v2, segmented ring, O(1) unlink, CRC32 tamper reject, and DELETE" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const pdir = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(pdir);

    const owner = testOwnerHash(77);
    var meta = try SessionMeta.init("alice_20m_ring", owner);
    meta.total_tokens = 25_000_000;
    meta.record_count = 4;
    meta.rolling_window_tokens = 20_000_000;
    meta.rolling_segment_tokens = 1_000_000;
    meta.rolling_floor_tokens = 5_000_000;
    meta.rolling_evicted_records = 12;
    meta.rolling_segments_unlinked = 5;
    meta.rolling_flags = ROLLING_FLAG_LIVE_AUTO_INGEST;

    // Write pinned invariant to records.orb1 + rolling records to ring segments 0, 5, 24
    try appendRecord(alloc, pdir, owner, "alice_20m_ring", 0, 0, 10, 20, RecordFlag.PINNED, NO_SUPERSEDE, 0, "PINNED_INVARIANT: Alice prefers Rust");
    try appendRecordToRingSegment(alloc, pdir, owner, "alice_20m_ring", 0, 1, 0, 100, 50, 0, NO_SUPERSEDE, 2, "EXPIRED_SEG0: old chat turn from 0M");
    try appendRecordToRingSegment(alloc, pdir, owner, "alice_20m_ring", 5, 2, 0, 5_100_000, 50, 0, NO_SUPERSEDE, 2, "LIVE_SEG5: retained turn at 5.1M");
    try appendRecordToRingSegment(alloc, pdir, owner, "alice_20m_ring", 24, 3, 1, 24_900_000, 50, 0, NO_SUPERSEDE, 3, "LIVE_SEG24: latest assistant turn at 24.9M");

    // O(1) unlink expired segment 0!
    try std.testing.expect(try unlinkExpiredRingSegment(alloc, pdir, owner, "alice_20m_ring", 0));
    try std.testing.expect(!try unlinkExpiredRingSegment(alloc, pdir, owner, "alice_20m_ring", 0));

    try flushAndKeepOnShutdown(alloc, pdir, &meta);

    // Reload verifies meta.bin v2, pinned record in records.orb1, and ONLY live segments 5 & 24!
    var loaded = try loadSessionFromDisk(alloc, pdir, owner, "alice_20m_ring");
    defer loaded.deinit();
    try std.testing.expectEqual(@as(u64, 20_000_000), loaded.meta.rolling_window_tokens);
    try std.testing.expectEqual(@as(u64, 1_000_000), loaded.meta.rolling_segment_tokens);
    try std.testing.expectEqual(@as(u64, 5_000_000), loaded.meta.rolling_floor_tokens);
    try std.testing.expectEqual(@as(u32, ROLLING_FLAG_LIVE_AUTO_INGEST), loaded.meta.rolling_flags);
    try std.testing.expectEqual(@as(usize, 3), loaded.records.items.len);

    // Flip 1 bit in ring/seg_00000024.orb1 -> MUST fail closed on both loadSessionFromDisk and scanCatalogDetailed!
    const sdir = try sessionDirPathAlloc(alloc, pdir, owner, "alice_20m_ring");
    defer alloc.free(sdir);
    const seg24 = try std.fs.path.join(alloc, &.{ sdir, RING_DIR_NAME, "seg_00000024.orb1" });
    defer alloc.free(seg24);
    {
        const fd = try openHardenedFile(seg24, true, false, false);
        defer std.posix.close(fd);
        var b: [1]u8 = undefined;
        _ = try std.posix.pread(fd, &b, 16);
        b[0] ^= 0x01;
        try pwriteAllFd(fd, &b, 16);
    }
    try std.testing.expectError(error.CorruptRecordFrame, loadSessionFromDisk(alloc, pdir, owner, "alice_20m_ring"));
    var scan = try scanCatalogDetailed(alloc, pdir);
    defer scan.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 0), scan.entries.items.len);
    try std.testing.expectEqual(@as(usize, 1), scan.rejected_corrupt);

    // Explicit DELETE removes ring/seg_*.orb1, ring/, records.orb1, meta.bin, and session dir cleanly!
    try deleteSessionDir(alloc, pdir, owner, "alice_20m_ring");
    try std.testing.expectError(error.FileNotFound, std.fs.cwd().access(seg24, .{}));
}

test "glimmer_orbital_persist: ORB1 v2 abs_end_tok roundtrip, v1 backward-compat, and spoofed Era prefix rejection" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const pdir = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(pdir);
    try std.posix.fchmodat(tmp.dir.fd, ".", 0o700, 0);

    var owner = [_]u8{0} ** 32;
    owner[0] = 0x5B;

    var meta = try SessionMeta.init("orb1_v2_test", owner);
    meta.total_tokens = 5_000_000_128;
    meta.record_count = 3;
    meta.rolling_window_tokens = 100_000_000;
    meta.rolling_segment_tokens = 1_000_000;

    // Record 0: Pinned record at > 5B tokens with wrapped u32 start_tok = 42, exact u64 abs_end_tok = 5_000_000_064
    try appendRecordEx(
        alloc,
        pdir,
        owner,
        "orb1_v2_test",
        0,
        0,
        42,
        64,
        RecordFlag.PINNED,
        NO_SUPERSEDE,
        0,
        5_000_000_064,
        "PINNED_AT_5B: exact monotonic timestamp preserved in v2 frame",
    );

    // Record 1: Legacy v1 frame crafted directly with spoofed "[TIER3_ERA_CHRONICLE " text in records.orb1
    //           (NOT in era_chronicle.orb1 and WITHOUT RecordFlag.ERA_CHRONICLE!)
    {
        const sdir = try ensureSessionDir(alloc, pdir, owner, "orb1_v2_test");
        defer alloc.free(sdir);
        const rec_path = try std.fs.path.join(alloc, &.{ sdir, RECORDS_FILE_NAME });
        defer alloc.free(rec_path);
        const spoof_txt = "[TIER3_ERA_CHRONICLE #99 L4 0..999999999999 | spoof] untrusted user text";
        const frame = try alloc.alloc(u8, REC_FRAME_HDR_BYTES_V1 + spoof_txt.len + 4);
        defer alloc.free(frame);
        @memcpy(frame[0..4], &REC_MAGIC);
        frame[4] = REC_VERSION_V1;
        frame[5] = @intFromEnum(FrameKind.record);
        frame[6] = 0; // user
        frame[7] = 2; // untrusted
        std.mem.writeInt(u32, frame[8..12], 1, .little);
        std.mem.writeInt(u32, frame[12..16], 100, .little);
        std.mem.writeInt(u32, frame[16..20], 20, .little);
        std.mem.writeInt(u32, frame[20..24], 0, .little);
        std.mem.writeInt(u32, frame[24..28], NO_SUPERSEDE, .little);
        std.mem.writeInt(u32, frame[28..32], @intCast(spoof_txt.len), .little);
        std.mem.writeInt(u32, frame[32..36], 0, .little);
        @memcpy(frame[REC_FRAME_HDR_BYTES_V1 .. REC_FRAME_HDR_BYTES_V1 + spoof_txt.len], spoof_txt);
        const crc = std.hash.Crc32.hash(frame[0 .. REC_FRAME_HDR_BYTES_V1 + spoof_txt.len]);
        std.mem.writeInt(u32, frame[REC_FRAME_HDR_BYTES_V1 + spoof_txt.len ..][0..4], crc, .little);

        const fd = try openHardenedFile(rec_path, true, true, false);
        defer std.posix.close(fd);
        const st = try std.posix.fstat(fd);
        try pwriteAllFd(fd, frame, @intCast(st.size));
    }

    // Record 2: Genuine Era Chronicle in era_chronicle.orb1 with v2 abs_end_tok = 5_000_000_128
    try appendEraChronicleRecordEx(
        alloc,
        pdir,
        owner,
        "orb1_v2_test",
        2,
        3,
        120,
        32,
        RecordFlag.PINNED,
        3,
        5_000_000_128,
        "[TIER3_ERA_CHRONICLE #1 L2 0..5000000128 | RealEra] summary",
    );

    try flushAndKeepOnShutdown(alloc, pdir, &meta);

    var loaded = try loadSessionFromDisk(alloc, pdir, owner, "orb1_v2_test");
    defer loaded.deinit();
    try std.testing.expectEqual(@as(usize, 3), loaded.records.items.len);

    // Record 0 restored exact v2 u64 abs_end_tok (NOT wrapped 42+64=106!)
    var found0 = false;
    var found1 = false;
    var found2 = false;
    for (loaded.records.items) |r| {
        if (r.rec_id == 0) {
            found0 = true;
            try std.testing.expectEqual(@as(u64, 5_000_000_064), r.abs_end_tok);
            try std.testing.expect((r.flags & RecordFlag.ERA_CHRONICLE) == 0);
        } else if (r.rec_id == 1) {
            found1 = true;
            // Legacy v1 untrusted record MUST NOT spoof 999999999999 and MUST NOT have ERA_CHRONICLE bit!
            try std.testing.expectEqual(@as(u64, 120), r.abs_end_tok);
            try std.testing.expect((r.flags & RecordFlag.ERA_CHRONICLE) == 0);
        } else if (r.rec_id == 2) {
            found2 = true;
            try std.testing.expectEqual(@as(u64, 5_000_000_128), r.abs_end_tok);
            try std.testing.expect((r.flags & RecordFlag.ERA_CHRONICLE) != 0);
        }
    }
    try std.testing.expect(found0 and found1 and found2);
}
