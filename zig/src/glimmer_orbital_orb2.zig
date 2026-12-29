// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_orbital_orb2.zig — Multimodal ORB2 Blob / Tensor Sidecar
// (opt-in :8086 Superluminal ONLY; strictly forbidden on :8085 lossless).
// =============================================================================
// Standalone module (std-only). Keeps `ORB1` text logs 100% untouched.
//
// File layout (all little-endian):
//   [0..64)   Orb2FileHeader:
//               magic "ORB2"[4] | version u32 (=1) | tier_magic u32 (0x4F524253 "ORBS") |
//               slot_id u32 | tier_commit_hash u64 (!=0) | flags u32 (=0) |
//               reserved[32] (=0) | header_crc32 u32 over [0..60)
//   [64..)    Append-only framed records:
//               Orb2FrameHeader (80 B):
//                 frame_magic u32 (0x3242524F "ORB2") | blob_id u64 | record_id u32 |
//                 start_tok u32 | modality u8 | payload_kind u8 | prov_tag u8 | flags u8 |
//                 encoder_id_hash u64 | grid_t u16 | grid_h u16 | grid_w u16 | reserved0 u16 |
//                 n_media_tokens u32 | reserved1 u32 | content_sha256_lo u64 |
//                 payload_bytes u64 (<= 256 MiB) | timestamp_ns u64 | source_turn_id u32 |
//                 frame_hdr_crc32 u32 over [0..76)
//               payload[payload_bytes]
//               rec_crc32 u32 (IEEE CRC32 over frame_hdr[0..80) || payload)
//
// Security & safety guarantees:
//   - Hardened open mirroring `Orb1SpillLog` / `DvecSlab`: `O_DIRECTORY|O_NOFOLLOW` ->
//     `openat(O_RDWR|O_CREAT|O_NOFOLLOW|O_CLOEXEC, 0o600)` -> `fstat(S_IFREG)` -> `fchmod(0o600)`
//     -> exclusive non-blocking `flock`; `deinitAndUnlink` unlinks while holding the lock.
//   - Fail-closed `:8085` lossless rejection (`tier_magic != ORBS` or `tier_commit_hash == 0`).
//   - Strict provenance enforcement: `prov_tag` MUST be `2` (`PROV_UNTRUSTED_EXTERNAL`) or
//     `5` (`PROV_RECALLED_STALE_KV`); `0` (trusted system) and invalid tags are rejected.
//   - Strict encoder-hash gate: raw cached tensors (`vit_bf16_proj`, `vit_fp16_hidden`,
//     `jepa_latent`) are hard-rejected with `error.StaleEncoderHash` on mismatch.
//   - Whole-frame budget enforcement: never truncates patch grids (`grid_{t,h,w}`).
//   - Crash recovery: short or CRC-corrupt trailing frame is truncated on reopen.
//
// Thread-safety: NOT internally synchronized; owning session mutex must serialize access.
// =============================================================================

const std = @import("std");
const builtin = @import("builtin");

extern "c" fn geteuid() std.posix.uid_t;

fn currentEuid() std.posix.uid_t {
    if (builtin.os.tag == .linux) return std.os.linux.geteuid();
    return geteuid();
}

pub const ORB2_MAGIC: [4]u8 = .{ 'O', 'R', 'B', '2' };
pub const ORB2_FRAME_MAGIC: u32 = 0x3242_524F; // "ORB2" LE
pub const ORB2_VERSION: u32 = 1;
pub const ORB2_FILE_HEADER_SIZE: usize = 64;
pub const ORB2_FRAME_HEADER_SIZE: usize = 80;
pub const ORB2_REC_CRC_SIZE: usize = 4;

/// Strictly Superluminal (:8086) tier magic ("ORBS"), matching `glimmer_orbital_qsa.ORBITAL_TIER_MAGIC`.
pub const ORBITAL_TIER_MAGIC: u32 = 0x4F524253;

pub const MAX_BLOB_BYTES: u64 = 256 * 1024 * 1024;
pub const DEFAULT_SPILL_MAX_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Default and hard per-request byte ceilings for `recallMediaHandles` / `/blobs/recall`.
pub const DEFAULT_RECALL_MAX_BYTES: u64 = 24 * 1024 * 1024;
pub const HARD_MAX_RECALL_BYTES: u64 = 32 * 1024 * 1024;
/// Upper bound on zero-token (`n_media_tokens == 0`, e.g. compressed-only) handles per recall.
pub const MAX_ZERO_TOKEN_HANDLES: usize = 16;
pub const MAX_SESSION_ID_LEN: usize = 48;
pub const NO_RECORD_ID: u32 = std.math.maxInt(u32);

/// Provenance tags permitted on ORB2 media records (NEUTRPRV v2; 0/system strictly forbidden).
pub const PROV_UNTRUSTED_EXTERNAL: u8 = 2;
pub const PROV_RECALLED_STALE_KV: u8 = 5;

pub const FLAG_VIDEO: u8 = 1 << 0;
const STREAM_CHUNK_BYTES: usize = 64 * 1024;

pub const Orb2Error = error{
    LosslessTierForbidden,
    InvalidFileName,
    InvalidSessionId,
    InvalidSpillPath,
    InsecureSpillDirOwner,
    InsecureSpillDirPermissions,
    InsecureSpillFileOwner,
    SpillFileLocked,
    InvalidOrb2Header,
    Orb2TierMismatch,
    SlotMismatch,
    InvalidProvTag,
    InvalidEncoderHash,
    InvalidBlobId,
    DuplicateBlobId,
    BlobNotFound,
    BlobTooLarge,
    SpillSizeLimitExceeded,
    CorruptRecord,
    StaleEncoderHash,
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
};

pub const PayloadKind = enum(u8) {
    media_compressed = 1,
    vit_bf16_proj = 2,
    vit_fp16_hidden = 3,
    jepa_latent = 4,

    pub fn fromInt(v: u8) ?PayloadKind {
        return switch (v) {
            1 => .media_compressed,
            2 => .vit_bf16_proj,
            3 => .vit_fp16_hidden,
            4 => .jepa_latent,
            else => null,
        };
    }

    pub fn isRawTensor(self: PayloadKind) bool {
        return self != .media_compressed;
    }
};

pub fn isValidProvTag(tag: u8) bool {
    return tag == PROV_UNTRUSTED_EXTERNAL or tag == PROV_RECALLED_STALE_KV;
}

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

pub fn formatOrb2FileName(buf: []u8, session_id: []const u8) Orb2Error![]const u8 {
    if (!validateSessionId(session_id)) return error.InvalidSessionId;
    return std.fmt.bufPrint(buf, "orb_sess_{s}.orb2", .{session_id}) catch error.InvalidFileName;
}

pub fn contentSha256Lo(payload: []const u8) u64 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &digest, .{});
    return std.mem.readInt(u64, digest[0..8], .little);
}

// =============================================================================
// 1. 64-byte File Header & 80-byte Frame Header
// =============================================================================

pub const Orb2FileHeader = struct {
    version: u32 = ORB2_VERSION,
    tier_magic: u32,
    slot_id: u32,
    tier_commit_hash: u64,
    flags: u32 = 0,

    pub fn encode(self: Orb2FileHeader) [ORB2_FILE_HEADER_SIZE]u8 {
        var b: [ORB2_FILE_HEADER_SIZE]u8 = [_]u8{0} ** ORB2_FILE_HEADER_SIZE;
        @memcpy(b[0..4], &ORB2_MAGIC);
        std.mem.writeInt(u32, b[4..8], self.version, .little);
        std.mem.writeInt(u32, b[8..12], self.tier_magic, .little);
        std.mem.writeInt(u32, b[12..16], self.slot_id, .little);
        std.mem.writeInt(u64, b[16..24], self.tier_commit_hash, .little);
        std.mem.writeInt(u32, b[24..28], self.flags, .little);
        std.mem.writeInt(u32, b[60..64], std.hash.Crc32.hash(b[0..60]), .little);
        return b;
    }

    pub fn decode(b: *const [ORB2_FILE_HEADER_SIZE]u8) Orb2Error!Orb2FileHeader {
        if (!std.mem.eql(u8, b[0..4], &ORB2_MAGIC)) return error.InvalidOrb2Header;
        if (std.mem.readInt(u32, b[60..64], .little) != std.hash.Crc32.hash(b[0..60])) return error.InvalidOrb2Header;
        const ver = std.mem.readInt(u32, b[4..8], .little);
        if (ver != ORB2_VERSION) return error.InvalidOrb2Header;
        const flags = std.mem.readInt(u32, b[24..28], .little);
        if (flags != 0) return error.InvalidOrb2Header;
        for (b[28..60]) |rb| {
            if (rb != 0) return error.InvalidOrb2Header;
        }
        return .{
            .version = ver,
            .tier_magic = std.mem.readInt(u32, b[8..12], .little),
            .slot_id = std.mem.readInt(u32, b[12..16], .little),
            .tier_commit_hash = std.mem.readInt(u64, b[16..24], .little),
            .flags = flags,
        };
    }
};

pub const BlobMeta = struct {
    blob_id: u64,
    record_id: u32,
    start_tok: u32,
    modality: Modality,
    payload_kind: PayloadKind,
    prov_tag: u8,
    flags: u8 = 0,
    encoder_id_hash: u64 = 0,
    grid_t: u16 = 1,
    grid_h: u16 = 0,
    grid_w: u16 = 0,
    n_media_tokens: u32 = 0,
    content_sha256_lo: u64 = 0,
    payload_bytes: u64 = 0,
    timestamp_ns: u64 = 0,
    source_turn_id: u32 = 0,

    pub fn isVideo(self: BlobMeta) bool {
        return (self.flags & FLAG_VIDEO) != 0;
    }

    pub fn encodeFrameHeader(self: BlobMeta) [ORB2_FRAME_HEADER_SIZE]u8 {
        var b: [ORB2_FRAME_HEADER_SIZE]u8 = [_]u8{0} ** ORB2_FRAME_HEADER_SIZE;
        std.mem.writeInt(u32, b[0..4], ORB2_FRAME_MAGIC, .little);
        std.mem.writeInt(u64, b[4..12], self.blob_id, .little);
        std.mem.writeInt(u32, b[12..16], self.record_id, .little);
        std.mem.writeInt(u32, b[16..20], self.start_tok, .little);
        b[20] = @intFromEnum(self.modality);
        b[21] = @intFromEnum(self.payload_kind);
        b[22] = self.prov_tag;
        b[23] = self.flags;
        std.mem.writeInt(u64, b[24..32], self.encoder_id_hash, .little);
        std.mem.writeInt(u16, b[32..34], self.grid_t, .little);
        std.mem.writeInt(u16, b[34..36], self.grid_h, .little);
        std.mem.writeInt(u16, b[36..38], self.grid_w, .little);
        // b[38..40] reserved0 = 0
        std.mem.writeInt(u32, b[40..44], self.n_media_tokens, .little);
        // b[44..48] reserved1 = 0
        std.mem.writeInt(u64, b[48..56], self.content_sha256_lo, .little);
        std.mem.writeInt(u64, b[56..64], self.payload_bytes, .little);
        std.mem.writeInt(u64, b[64..72], self.timestamp_ns, .little);
        std.mem.writeInt(u32, b[72..76], self.source_turn_id, .little);
        std.mem.writeInt(u32, b[76..80], std.hash.Crc32.hash(b[0..76]), .little);
        return b;
    }

    pub fn decodeFrameHeader(b: *const [ORB2_FRAME_HEADER_SIZE]u8) Orb2Error!BlobMeta {
        if (std.mem.readInt(u32, b[0..4], .little) != ORB2_FRAME_MAGIC) return error.CorruptRecord;
        if (std.mem.readInt(u32, b[76..80], .little) != std.hash.Crc32.hash(b[0..76])) return error.CorruptRecord;
        const bid = std.mem.readInt(u64, b[4..12], .little);
        if (bid == 0) return error.CorruptRecord;
        if (bid == std.math.maxInt(u64)) return error.InvalidBlobId;
        const modality = Modality.fromInt(b[20]) orelse return error.CorruptRecord;
        const kind = PayloadKind.fromInt(b[21]) orelse return error.CorruptRecord;
        const prov = b[22];
        if (!isValidProvTag(prov)) return error.InvalidProvTag;
        const flags = b[23];
        if ((flags & ~FLAG_VIDEO) != 0) return error.CorruptRecord;
        if (std.mem.readInt(u16, b[38..40], .little) != 0) return error.CorruptRecord;
        if (std.mem.readInt(u32, b[44..48], .little) != 0) return error.CorruptRecord;
        const pbytes = std.mem.readInt(u64, b[56..64], .little);
        if (pbytes > MAX_BLOB_BYTES) return error.BlobTooLarge;
        const enc_hash = std.mem.readInt(u64, b[24..32], .little);
        if (kind.isRawTensor() and enc_hash == 0) return error.InvalidEncoderHash;
        return .{
            .blob_id = bid,
            .record_id = std.mem.readInt(u32, b[12..16], .little),
            .start_tok = std.mem.readInt(u32, b[16..20], .little),
            .modality = modality,
            .payload_kind = kind,
            .prov_tag = prov,
            .flags = flags,
            .encoder_id_hash = enc_hash,
            .grid_t = std.mem.readInt(u16, b[32..34], .little),
            .grid_h = std.mem.readInt(u16, b[34..36], .little),
            .grid_w = std.mem.readInt(u16, b[36..38], .little),
            .n_media_tokens = std.mem.readInt(u32, b[40..44], .little),
            .content_sha256_lo = std.mem.readInt(u64, b[48..56], .little),
            .payload_bytes = pbytes,
            .timestamp_ns = std.mem.readInt(u64, b[64..72], .little),
            .source_turn_id = std.mem.readInt(u32, b[72..76], .little),
        };
    }

    pub fn eql(self: BlobMeta, other: BlobMeta) bool {
        return self.blob_id == other.blob_id and
            self.record_id == other.record_id and
            self.start_tok == other.start_tok and
            self.modality == other.modality and
            self.payload_kind == other.payload_kind and
            self.prov_tag == other.prov_tag and
            self.flags == other.flags and
            self.encoder_id_hash == other.encoder_id_hash and
            self.grid_t == other.grid_t and
            self.grid_h == other.grid_h and
            self.grid_w == other.grid_w and
            self.n_media_tokens == other.n_media_tokens and
            self.content_sha256_lo == other.content_sha256_lo and
            self.payload_bytes == other.payload_bytes and
            self.timestamp_ns == other.timestamp_ns and
            self.source_turn_id == other.source_turn_id;
    }
};

pub const AppendRequest = struct {
    blob_id: u64,
    record_id: u32,
    start_tok: u32,
    modality: Modality,
    payload_kind: PayloadKind,
    prov_tag: u8,
    flags: u8 = 0,
    encoder_id_hash: u64 = 0,
    grid_t: u16 = 1,
    grid_h: u16 = 0,
    grid_w: u16 = 0,
    n_media_tokens: u32 = 0,
    timestamp_ns: u64 = 0,
    source_turn_id: u32 = 0,
};

pub const Orb2Config = struct {
    tier_magic: u32 = ORBITAL_TIER_MAGIC,
    tier_commit_hash: u64,
    slot_id: u32 = 0,
    spill_max_bytes: u64 = DEFAULT_SPILL_MAX_BYTES,
};

const IndexEntry = struct {
    file_offset: u64,
    meta: BlobMeta,
};

pub const MediaResolution = enum(u8) {
    cached_tensor = 0,
    reencode_compressed = 1,
    fallback_compressed = 2,
    fallback_text_stub = 3,
};

pub const RecalledMediaHandle = struct {
    blob_id: u64,
    payload_blob_id: u64, // equals `blob_id`, or points to matching compressed fallback blob
    record_id: u32,
    start_tok: u32,
    modality: Modality,
    payload_kind: PayloadKind,
    resolution: MediaResolution,
    prov_tag: u8,
    is_video: bool,
    encoder_id_hash: u64,
    grid_t: u16,
    grid_h: u16,
    grid_w: u16,
    n_media_tokens: u32,
};

pub const RecallByteBudget = struct {
    max_total_bytes: u64 = DEFAULT_RECALL_MAX_BYTES,
    max_zero_token_handles: usize = MAX_ZERO_TOKEN_HANDLES,
};

pub const RecallHandlesResult = struct {
    handles: []RecalledMediaHandle,
    vision_tokens_used: u32 = 0,
    video_tokens_used: u32 = 0,
    bytes_used: u64 = 0,
    deduped: usize = 0,
    dropped_budget: usize = 0,
    stale_rejected: usize = 0,
    skipped_as_of: usize = 0,

    pub fn deinit(self: *RecallHandlesResult, allocator: std.mem.Allocator) void {
        allocator.free(self.handles);
        self.* = undefined;
    }
};

pub const ReadBlobResult = struct {
    meta: BlobMeta,
    payload: []u8,

    pub fn deinit(self: *ReadBlobResult, allocator: std.mem.Allocator) void {
        allocator.free(self.payload);
        self.* = undefined;
    }
};

// =============================================================================
// 2. Hardened file open (mirrors `Orb1SpillLog` / `DvecSlab`)
// =============================================================================

fn openHardened(dir_path: []const u8, file_name: []const u8) !std.fs.File {
    const euid = currentEuid();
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
    if (!std.posix.S.ISREG(st.mode)) return error.InvalidSpillPath;
    if (st.uid != euid) return error.InsecureSpillFileOwner;
    try std.posix.fchmod(fd, 0o600);
    std.posix.flock(fd, std.posix.LOCK.EX | std.posix.LOCK.NB) catch |err| switch (err) {
        error.WouldBlock => return error.SpillFileLocked,
        else => return err,
    };
    return .{ .handle = fd };
}

fn verifyFrameIntegrityOnDisk(
    file: std.fs.File,
    offset: u64,
    hdr_bytes: *const [ORB2_FRAME_HEADER_SIZE]u8,
    payload_bytes: u64,
    expected_sha256_lo: u64,
    chunk_buf: []u8,
) !bool {
    var crc_hasher = std.hash.Crc32.init();
    crc_hasher.update(hdr_bytes);
    var sha_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var rem: u64 = payload_bytes;
    var pos: u64 = offset + ORB2_FRAME_HEADER_SIZE;
    while (rem > 0) {
        const take: usize = @intCast(@min(rem, @as(u64, chunk_buf.len)));
        const nr = try file.preadAll(chunk_buf[0..take], pos);
        if (nr != take) return false;
        crc_hasher.update(chunk_buf[0..take]);
        sha_hasher.update(chunk_buf[0..take]);
        pos += take;
        rem -= take;
    }
    var crc_buf: [ORB2_REC_CRC_SIZE]u8 = undefined;
    const nr_crc = try file.preadAll(&crc_buf, pos);
    if (nr_crc != ORB2_REC_CRC_SIZE) return false;
    const stored = std.mem.readInt(u32, &crc_buf, .little);
    if (stored != crc_hasher.final()) return false;
    var digest: [32]u8 = undefined;
    sha_hasher.final(&digest);
    return std.mem.readInt(u64, digest[0..8], .little) == expected_sha256_lo;
}

// =============================================================================
// 3. `Orb2Sidecar`: append-only sidecar + in-RAM index + recall helpers
// =============================================================================

pub const Orb2Sidecar = struct {
    allocator: std.mem.Allocator,
    file: std.fs.File,
    path: []u8,
    header: Orb2FileHeader,
    write_pos: u64 = ORB2_FILE_HEADER_SIZE,
    spill_max_bytes: u64,
    index: std.AutoHashMap(u64, IndexEntry),
    /// Maps `record_id -> blob_id` for the most recent `.media_compressed` blob (for stale-tensor fallback).
    compressed_by_record: std.AutoHashMap(u32, u64),
    recovered_tail_bytes: u64 = 0,
    /// Largest `blob_id` present (0 when empty); used for server-assigned ids.
    max_blob_id: u64 = 0,

    pub fn openOrCreate(
        allocator: std.mem.Allocator,
        dir_path: []const u8,
        file_name: []const u8,
        cfg: Orb2Config,
    ) !Orb2Sidecar {
        if (cfg.tier_magic != ORBITAL_TIER_MAGIC or cfg.tier_commit_hash == 0) {
            return error.LosslessTierForbidden;
        }
        if (!validateFileName(file_name)) return error.InvalidFileName;
        if (dir_path.len == 0) return error.InvalidSpillPath;
        if (cfg.spill_max_bytes < ORB2_FILE_HEADER_SIZE) return error.SpillSizeLimitExceeded;

        const path = try std.fs.path.join(allocator, &.{ dir_path, file_name });
        errdefer allocator.free(path);

        const file = try openHardened(dir_path, file_name);
        errdefer file.close();

        const want = Orb2FileHeader{
            .tier_magic = cfg.tier_magic,
            .slot_id = cfg.slot_id,
            .tier_commit_hash = cfg.tier_commit_hash,
        };

        var index = std.AutoHashMap(u64, IndexEntry).init(allocator);
        errdefer index.deinit();
        var compressed_by_record = std.AutoHashMap(u32, u64).init(allocator);
        errdefer compressed_by_record.deinit();

        const end_pos = try file.getEndPos();
        var valid_pos: u64 = ORB2_FILE_HEADER_SIZE;
        var recovered_tail_bytes: u64 = 0;
        var max_bid: u64 = 0;

        if (end_pos == 0) {
            const hb = want.encode();
            try file.pwriteAll(&hb, 0);
        } else {
            if (end_pos < ORB2_FILE_HEADER_SIZE) return error.InvalidOrb2Header;
            if (end_pos > cfg.spill_max_bytes) return error.SpillSizeLimitExceeded;
            var hb: [ORB2_FILE_HEADER_SIZE]u8 = undefined;
            if ((try file.preadAll(&hb, 0)) != ORB2_FILE_HEADER_SIZE) return error.InvalidOrb2Header;
            const got = try Orb2FileHeader.decode(&hb);
            if (got.tier_magic != ORBITAL_TIER_MAGIC or got.tier_magic != want.tier_magic or
                got.tier_commit_hash == 0 or got.tier_commit_hash != want.tier_commit_hash)
            {
                return error.Orb2TierMismatch;
            }
            if (got.slot_id != want.slot_id) return error.SlotMismatch;

            // Scan frames strictly left-to-right:
            //   - Genuine truncated/torn final frame at EOF is truncated cleanly.
            //   - Mid-file corruption (bad header, bad CRC32/SHA-256 with trailing bytes,
            //     or duplicate blob_id) fails closed with `error.CorruptRecord` without
            //     silently truncating valid trailing frames.
            const chunk_buf = try allocator.alloc(u8, STREAM_CHUNK_BYTES);
            defer allocator.free(chunk_buf);
            const frame_overhead: u64 = ORB2_FRAME_HEADER_SIZE + ORB2_REC_CRC_SIZE;
            var pos: u64 = ORB2_FILE_HEADER_SIZE;
            while (pos < end_pos) {
                const avail: u64 = end_pos - pos;
                if (avail < frame_overhead) break; // Partial/short tail header at EOF
                var fhb: [ORB2_FRAME_HEADER_SIZE]u8 = undefined;
                if ((try file.preadAll(&fhb, pos)) != ORB2_FRAME_HEADER_SIZE) return error.CorruptRecord;
                const meta = BlobMeta.decodeFrameHeader(&fhb) catch return error.CorruptRecord;
                const total_frame_bytes = frame_overhead + meta.payload_bytes;
                if (avail < total_frame_bytes) break; // Truncated final frame payload at EOF
                const is_exact_final_frame = (avail == total_frame_bytes);
                const ok = try verifyFrameIntegrityOnDisk(
                    file,
                    pos,
                    &fhb,
                    meta.payload_bytes,
                    meta.content_sha256_lo,
                    chunk_buf,
                );
                if (!ok) {
                    if (is_exact_final_frame) break; // Torn final frame at EOF
                    return error.CorruptRecord; // Mid-file corruption: fail closed!
                }
                if (index.contains(meta.blob_id)) return error.CorruptRecord;
                try index.put(meta.blob_id, .{ .file_offset = pos, .meta = meta });
                if (meta.payload_kind == .media_compressed and meta.record_id != NO_RECORD_ID) {
                    try compressed_by_record.put(meta.record_id, meta.blob_id);
                }
                max_bid = @max(max_bid, meta.blob_id);
                pos += total_frame_bytes;
            }
            valid_pos = pos;
            if (valid_pos < end_pos) {
                recovered_tail_bytes = end_pos - valid_pos;
                try file.setEndPos(valid_pos);
            }
        }

        return .{
            .allocator = allocator,
            .file = file,
            .path = path,
            .header = want,
            .write_pos = valid_pos,
            .spill_max_bytes = cfg.spill_max_bytes,
            .index = index,
            .compressed_by_record = compressed_by_record,
            .recovered_tail_bytes = recovered_tail_bytes,
            .max_blob_id = max_bid,
        };
    }

    pub fn deinit(self: *Orb2Sidecar) void {
        self.compressed_by_record.deinit();
        self.index.deinit();
        self.file.close();
        self.allocator.free(self.path);
        self.* = undefined;
    }

    /// Unlinks the `.orb2` file via `O_DIRECTORY | O_NOFOLLOW` + owner/0o700 check + `unlinkat`
    /// WHILE still holding the exclusive flock, then closes.
    pub fn deinitAndUnlink(self: *Orb2Sidecar) void {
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

    pub fn count(self: *const Orb2Sidecar) usize {
        return self.index.count();
    }

    pub fn fileBytes(self: *const Orb2Sidecar) u64 {
        return self.write_pos;
    }

    pub fn getMeta(self: *const Orb2Sidecar, blob_id: u64) ?BlobMeta {
        return if (self.index.get(blob_id)) |e| e.meta else null;
    }

    /// Next unused server-assigned `blob_id` (strictly greater than every stored id).
    pub fn nextBlobId(self: *const Orb2Sidecar) u64 {
        return self.max_blob_id +| 1;
    }

    /// Appends one blob or raw tensor frame with strict provenance, cap, and CRC32 checks.
    pub fn append(self: *Orb2Sidecar, req: AppendRequest, payload: []const u8) !u64 {
        if (req.blob_id == 0) return error.CorruptRecord;
        if (req.blob_id == std.math.maxInt(u64)) return error.InvalidBlobId;
        if ((req.flags & ~FLAG_VIDEO) != 0) return error.CorruptRecord;
        if (!isValidProvTag(req.prov_tag)) return error.InvalidProvTag;
        if (req.payload_kind.isRawTensor() and req.encoder_id_hash == 0) return error.InvalidEncoderHash;
        if (self.index.contains(req.blob_id)) return error.DuplicateBlobId;
        const pbytes: u64 = @intCast(payload.len);
        if (pbytes > MAX_BLOB_BYTES) return error.BlobTooLarge;
        const frame_bytes: u64 = ORB2_FRAME_HEADER_SIZE + pbytes + ORB2_REC_CRC_SIZE;
        // Overflow-safe subtraction check.
        if (self.write_pos > self.spill_max_bytes or (self.spill_max_bytes - self.write_pos) < frame_bytes) {
            return error.SpillSizeLimitExceeded;
        }

        const meta = BlobMeta{
            .blob_id = req.blob_id,
            .record_id = req.record_id,
            .start_tok = req.start_tok,
            .modality = req.modality,
            .payload_kind = req.payload_kind,
            .prov_tag = req.prov_tag,
            .flags = req.flags,
            .encoder_id_hash = req.encoder_id_hash,
            .grid_t = req.grid_t,
            .grid_h = req.grid_h,
            .grid_w = req.grid_w,
            .n_media_tokens = req.n_media_tokens,
            .content_sha256_lo = contentSha256Lo(payload),
            .payload_bytes = pbytes,
            .timestamp_ns = req.timestamp_ns,
            .source_turn_id = req.source_turn_id,
        };

        const fhb = meta.encodeFrameHeader();
        var hasher = std.hash.Crc32.init();
        hasher.update(&fhb);
        hasher.update(payload);
        var crc_bytes: [ORB2_REC_CRC_SIZE]u8 = undefined;
        std.mem.writeInt(u32, &crc_bytes, hasher.final(), .little);

        try self.index.ensureUnusedCapacity(1);
        if (meta.payload_kind == .media_compressed and meta.record_id != NO_RECORD_ID) {
            try self.compressed_by_record.ensureUnusedCapacity(1);
        }

        const off = self.write_pos;
        errdefer self.file.setEndPos(off) catch {};
        try self.file.pwriteAll(&fhb, off);
        if (payload.len > 0) {
            try self.file.pwriteAll(payload, off + ORB2_FRAME_HEADER_SIZE);
        }
        try self.file.pwriteAll(&crc_bytes, off + ORB2_FRAME_HEADER_SIZE + pbytes);

        try self.index.put(meta.blob_id, .{ .file_offset = off, .meta = meta });
        errdefer _ = self.index.remove(meta.blob_id);
        if (meta.payload_kind == .media_compressed and meta.record_id != NO_RECORD_ID) {
            try self.compressed_by_record.put(meta.record_id, meta.blob_id);
        }
        self.max_blob_id = @max(self.max_blob_id, meta.blob_id);
        self.write_pos = off + frame_bytes;
        return off;
    }

    /// Reads and verifies header CRC, full indexed metadata equality, full frame CRC32, and SHA-256 low-64 of `blob_id`.
    pub fn readPayloadAlloc(self: *const Orb2Sidecar, allocator: std.mem.Allocator, blob_id: u64) !ReadBlobResult {
        const entry = self.index.get(blob_id) orelse return error.BlobNotFound;
        var fhb: [ORB2_FRAME_HEADER_SIZE]u8 = undefined;
        if ((try self.file.preadAll(&fhb, entry.file_offset)) != ORB2_FRAME_HEADER_SIZE) return error.CorruptRecord;
        const meta = try BlobMeta.decodeFrameHeader(&fhb);
        if (!meta.eql(entry.meta)) return error.CorruptRecord;

        const payload = try allocator.alloc(u8, @intCast(meta.payload_bytes));
        errdefer allocator.free(payload);
        if (payload.len > 0) {
            const nr = try self.file.preadAll(payload, entry.file_offset + ORB2_FRAME_HEADER_SIZE);
            if (nr != payload.len) return error.CorruptRecord;
        }
        var crc_buf: [ORB2_REC_CRC_SIZE]u8 = undefined;
        if ((try self.file.preadAll(&crc_buf, entry.file_offset + ORB2_FRAME_HEADER_SIZE + meta.payload_bytes)) != ORB2_REC_CRC_SIZE) {
            return error.CorruptRecord;
        }
        var hasher = std.hash.Crc32.init();
        hasher.update(&fhb);
        hasher.update(payload);
        if (std.mem.readInt(u32, &crc_buf, .little) != hasher.final()) return error.CorruptRecord;
        if (contentSha256Lo(payload) != meta.content_sha256_lo) return error.CorruptRecord;
        return .{ .meta = meta, .payload = payload };
    }

    /// Hard-gated tensor splice reader: rejects stale `encoder_id_hash` BEFORE reading/returning bytes.
    pub fn readTensorSpliceAlloc(
        self: *const Orb2Sidecar,
        allocator: std.mem.Allocator,
        blob_id: u64,
        active_vit_hash: u64,
    ) !ReadBlobResult {
        const entry = self.index.get(blob_id) orelse return error.BlobNotFound;
        if (entry.meta.payload_kind.isRawTensor()) {
            if (active_vit_hash == 0 or entry.meta.encoder_id_hash != active_vit_hash) {
                return error.StaleEncoderHash;
            }
        }
        return self.readPayloadAlloc(allocator, blob_id);
    }

    /// Resolves ranked candidate media blobs into provenance-preserving, encoder-checked,
    /// deduplicated, byte- and whole-frame-budgeted re-hydration handles.
    /// - Deduplicates repeated `requested_blob_ids` and repeated resolved `payload_blob_id`s.
    /// - Strictly skips records with `start_tok >= as_of_tokens`.
    /// - Hard-rejects stale raw tensors (`encoder_id_hash != active_vit_hash`): falls back
    ///   to a matching same-record `.media_compressed` blob if present (and within `as_of`),
    ///   else emits `.fallback_text_stub` (never splices stale tensor bytes).
    /// - Enforces overflow-safe total payload byte cap (`budget.max_total_bytes`), zero-token
    ///   handle cap (`budget.max_zero_token_handles`), and whole-frame token caps
    ///   (`max_vision_tokens` / `video_max_tokens`) — never truncates `grid_{t,h,w}`.
    /// Ring wrap modulus matching `OrbitalSession.ringStartTokLocked` (`MAX_100M_TOKENS - 2`).
    pub const ORB1_RING_MOD: u64 = 100_000_000 - 2;

    /// Computes monotonic 64-bit start position for an ORB2 blob linked to an ORB1 record
    /// (`m.record_id != NO_RECORD_ID`) when `record_abs_end_tok` is supplied, preventing
    /// wrapped `u32 m.start_tok` values (>100M) from leaking past historical `as_of_tokens`.
    pub fn blobAbsStartPos(m: BlobMeta, record_abs_end_tok: ?[]const u64) u64 {
        if (record_abs_end_tok) |ae| {
            if (m.record_id != NO_RECORD_ID and m.record_id < ae.len) {
                const abs_e = ae[m.record_id];
                if (abs_e > 0) {
                    if (abs_e < ORB1_RING_MOD and @as(u64, m.start_tok) < abs_e) {
                        return @as(u64, m.start_tok);
                    }
                    const end_mod = abs_e % ORB1_RING_MOD;
                    const start_mod = @as(u64, m.start_tok) % ORB1_RING_MOD;
                    const delta = (end_mod + ORB1_RING_MOD - start_mod) % ORB1_RING_MOD;
                    if (delta > 0 and delta <= 1_000_000 and delta <= abs_e) {
                        return abs_e - delta;
                    }
                    return abs_e -| @max(@as(u64, m.n_media_tokens), 1);
                }
            }
        }
        return @as(u64, m.start_tok);
    }

    pub fn recallMediaHandles(
        self: *const Orb2Sidecar,
        allocator: std.mem.Allocator,
        requested_blob_ids: []const u64,
        as_of_tokens: ?u64,
        active_vit_hash: u64,
        max_vision_tokens: u32,
        video_max_tokens: u32,
    ) !RecallHandlesResult {
        return self.recallMediaHandlesWithBudget(
            allocator,
            requested_blob_ids,
            as_of_tokens,
            active_vit_hash,
            max_vision_tokens,
            video_max_tokens,
            .{},
            null,
        );
    }

    pub fn recallMediaHandlesWithBudget(
        self: *const Orb2Sidecar,
        allocator: std.mem.Allocator,
        requested_blob_ids: []const u64,
        as_of_tokens: ?u64,
        active_vit_hash: u64,
        max_vision_tokens: u32,
        video_max_tokens: u32,
        budget: RecallByteBudget,
        record_abs_end_tok: ?[]const u64,
    ) !RecallHandlesResult {
        var out = std.ArrayList(RecalledMediaHandle).init(allocator);
        errdefer out.deinit();

        var seen_req = std.AutoHashMap(u64, void).init(allocator);
        defer seen_req.deinit();
        var seen_payload = std.AutoHashMap(u64, void).init(allocator);
        defer seen_payload.deinit();

        var vis_used: u32 = 0;
        var vid_used: u32 = 0;
        var bytes_used: u64 = 0;
        var zero_tok_used: usize = 0;
        var deduped: usize = 0;
        var dropped_budget: usize = 0;
        var stale_rejected: usize = 0;
        var skipped_as_of: usize = 0;

        for (requested_blob_ids) |bid| {
            if (seen_req.contains(bid)) {
                deduped += 1;
                continue;
            }
            try seen_req.put(bid, {});

            const entry = self.index.get(bid) orelse continue;
            const m = entry.meta;
            if (as_of_tokens) |lim| {
                if (blobAbsStartPos(m, record_abs_end_tok) >= lim) {
                    skipped_as_of += 1;
                    continue;
                }
            }

            var resolution: MediaResolution = undefined;
            var payload_bid: u64 = bid;
            var eff_kind: PayloadKind = m.payload_kind;
            var eff_tokens: u32 = m.n_media_tokens;
            var eff_bytes: u64 = m.payload_bytes;
            var eff_prov: u8 = m.prov_tag;
            var eff_is_video: bool = m.isVideo();
            var eff_grid_t: u16 = m.grid_t;
            var eff_grid_h: u16 = m.grid_h;
            var eff_grid_w: u16 = m.grid_w;

            if (m.payload_kind == .media_compressed) {
                resolution = .reencode_compressed;
            } else if (active_vit_hash != 0 and m.encoder_id_hash == active_vit_hash) {
                resolution = .cached_tensor;
            } else {
                stale_rejected += 1;
                var fb_ok = false;
                if (m.record_id != NO_RECORD_ID) {
                    if (self.compressed_by_record.get(m.record_id)) |cbid| {
                        if (self.index.get(cbid)) |ce| {
                            const in_as_of = if (as_of_tokens) |lim| blobAbsStartPos(ce.meta, record_abs_end_tok) < lim else true;
                            if (in_as_of and ce.meta.modality == m.modality and ce.meta.isVideo() == m.isVideo()) {
                                resolution = .fallback_compressed;
                                payload_bid = cbid;
                                eff_kind = .media_compressed;
                                eff_tokens = ce.meta.n_media_tokens;
                                eff_bytes = ce.meta.payload_bytes;
                                eff_prov = ce.meta.prov_tag;
                                eff_is_video = ce.meta.isVideo();
                                eff_grid_t = ce.meta.grid_t;
                                eff_grid_h = ce.meta.grid_h;
                                eff_grid_w = ce.meta.grid_w;
                                fb_ok = true;
                            }
                        }
                    }
                }
                if (!fb_ok) {
                    try out.append(.{
                        .blob_id = bid,
                        .payload_blob_id = 0,
                        .record_id = m.record_id,
                        .start_tok = m.start_tok,
                        .modality = m.modality,
                        .payload_kind = m.payload_kind,
                        .resolution = .fallback_text_stub,
                        .prov_tag = eff_prov,
                        .is_video = m.isVideo(),
                        .encoder_id_hash = m.encoder_id_hash,
                        .grid_t = m.grid_t,
                        .grid_h = m.grid_h,
                        .grid_w = m.grid_w,
                        .n_media_tokens = 0,
                    });
                    continue;
                }
            }

            if (payload_bid != 0 and seen_payload.contains(payload_bid)) {
                deduped += 1;
                continue;
            }
            if (bytes_used +| eff_bytes > budget.max_total_bytes) {
                dropped_budget += 1;
                continue;
            }
            if (eff_tokens == 0 and zero_tok_used >= budget.max_zero_token_handles) {
                dropped_budget += 1;
                continue;
            }

            if (eff_is_video) {
                if (@as(u64, vid_used) +| @as(u64, eff_tokens) > @as(u64, video_max_tokens)) {
                    dropped_budget += 1;
                    continue;
                }
                vid_used += eff_tokens;
            } else {
                if (@as(u64, vis_used) +| @as(u64, eff_tokens) > @as(u64, max_vision_tokens)) {
                    dropped_budget += 1;
                    continue;
                }
                vis_used += eff_tokens;
            }

            if (payload_bid != 0) try seen_payload.put(payload_bid, {});
            bytes_used +|= eff_bytes;
            if (eff_tokens == 0) zero_tok_used += 1;

            try out.append(.{
                .blob_id = bid,
                .payload_blob_id = payload_bid,
                .record_id = m.record_id,
                .start_tok = m.start_tok,
                .modality = m.modality,
                .payload_kind = eff_kind,
                .resolution = resolution,
                .prov_tag = eff_prov,
                .is_video = eff_is_video,
                .encoder_id_hash = m.encoder_id_hash,
                .grid_t = eff_grid_t,
                .grid_h = eff_grid_h,
                .grid_w = eff_grid_w,
                .n_media_tokens = eff_tokens,
            });
        }

        return .{
            .handles = try out.toOwnedSlice(),
            .vision_tokens_used = vis_used,
            .video_tokens_used = vid_used,
            .bytes_used = bytes_used,
            .deduped = deduped,
            .dropped_budget = dropped_budget,
            .stale_rejected = stale_rejected,
            .skipped_as_of = skipped_as_of,
        };
    }
};

// =============================================================================
// 4. Unit tests
// =============================================================================

const testing = std.testing;
const TEST_TIER_HASH: u64 = 0x4F52_4253_8086_0001;
const VIT_HASH_V1: u64 = 0x1111_2222_3333_4444;
const VIT_HASH_V2: u64 = 0xAAAA_BBBB_CCCC_DDDD;

fn tmpDirPath(tmp: *std.testing.TmpDir) ![]u8 {
    try std.posix.fchmodat(tmp.dir.fd, ".", 0o700, 0);
    return tmp.dir.realpathAlloc(testing.allocator, ".");
}

fn testCfg(slot_id: u32) Orb2Config {
    return .{
        .tier_magic = ORBITAL_TIER_MAGIC,
        .tier_commit_hash = TEST_TIER_HASH,
        .slot_id = slot_id,
    };
}

test "ORB2: header round-trip, ORBS magic, CRC & structural checks" {
    const h = Orb2FileHeader{ .tier_magic = ORBITAL_TIER_MAGIC, .slot_id = 5, .tier_commit_hash = TEST_TIER_HASH };
    const b = h.encode();
    try testing.expectEqual(@as(usize, 64), b.len);
    try testing.expectEqualSlices(u8, "ORB2", b[0..4]);
    try testing.expectEqual(@as(u32, 0x4F524253), std.mem.readInt(u32, b[8..12], .little));
    const d = try Orb2FileHeader.decode(&b);
    try testing.expectEqual(h.slot_id, d.slot_id);
    try testing.expectEqual(h.tier_commit_hash, d.tier_commit_hash);

    var bad = b;
    bad[10] ^= 0x01;
    try testing.expectError(error.InvalidOrb2Header, Orb2FileHeader.decode(&bad));
    var bad_res = b;
    bad_res[40] = 7;
    std.mem.writeInt(u32, bad_res[60..64], std.hash.Crc32.hash(bad_res[0..60]), .little);
    try testing.expectError(error.InvalidOrb2Header, Orb2FileHeader.decode(&bad_res));
}

test "ORB2: all payload kinds round-trip + reopen persistence" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpDirPath(&tmp);
    defer testing.allocator.free(dir);

    var fname_buf: [128]u8 = undefined;
    const fname = try formatOrb2FileName(&fname_buf, "mm_session_1");
    try testing.expectEqualStrings("orb_sess_mm_session_1.orb2", fname);
    try testing.expectError(error.InvalidSessionId, formatOrb2FileName(&fname_buf, "bad/id"));

    const p1 = "JPEG_BYTES_0123456789";
    const p2 = "BF16_VIS_PROJ_TENSOR_BYTES";
    const p3 = "FP16_VIT_HIDDEN_BYTES";
    const p4 = "JEPA_LATENT_STEPS_BYTES";
    {
        var sc = try Orb2Sidecar.openOrCreate(testing.allocator, dir, fname, testCfg(2));
        defer sc.deinit();
        _ = try sc.append(.{ .blob_id = 10, .record_id = 1, .start_tok = 100, .modality = .vision, .payload_kind = .media_compressed, .prov_tag = PROV_UNTRUSTED_EXTERNAL, .grid_t = 1, .grid_h = 16, .grid_w = 16, .n_media_tokens = 256, .timestamp_ns = 1234, .source_turn_id = 1 }, p1);
        _ = try sc.append(.{ .blob_id = 11, .record_id = 1, .start_tok = 100, .modality = .vision, .payload_kind = .vit_bf16_proj, .prov_tag = PROV_RECALLED_STALE_KV, .encoder_id_hash = VIT_HASH_V1, .grid_t = 1, .grid_h = 16, .grid_w = 16, .n_media_tokens = 256 }, p2);
        _ = try sc.append(.{ .blob_id = 12, .record_id = 2, .start_tok = 500, .modality = .vision, .payload_kind = .vit_fp16_hidden, .prov_tag = PROV_RECALLED_STALE_KV, .flags = FLAG_VIDEO, .encoder_id_hash = VIT_HASH_V1, .grid_t = 4, .grid_h = 8, .grid_w = 8, .n_media_tokens = 256 }, p3);
        _ = try sc.append(.{ .blob_id = 13, .record_id = 3, .start_tok = 900, .modality = .jepa, .payload_kind = .jepa_latent, .prov_tag = PROV_RECALLED_STALE_KV, .encoder_id_hash = VIT_HASH_V2, .n_media_tokens = 32 }, p4);
        try testing.expectError(error.DuplicateBlobId, sc.append(.{ .blob_id = 10, .record_id = 4, .start_tok = 950, .modality = .vision, .payload_kind = .media_compressed, .prov_tag = PROV_UNTRUSTED_EXTERNAL }, p1));
    }

    var sc = try Orb2Sidecar.openOrCreate(testing.allocator, dir, fname, testCfg(2));
    defer sc.deinit();
    try testing.expectEqual(@as(usize, 4), sc.count());
    const expected = [_]struct { id: u64, bytes: []const u8, kind: PayloadKind, prov: u8 }{
        .{ .id = 10, .bytes = p1, .kind = .media_compressed, .prov = PROV_UNTRUSTED_EXTERNAL },
        .{ .id = 11, .bytes = p2, .kind = .vit_bf16_proj, .prov = PROV_RECALLED_STALE_KV },
        .{ .id = 12, .bytes = p3, .kind = .vit_fp16_hidden, .prov = PROV_RECALLED_STALE_KV },
        .{ .id = 13, .bytes = p4, .kind = .jepa_latent, .prov = PROV_RECALLED_STALE_KV },
    };
    for (expected) |ex| {
        var r = try sc.readPayloadAlloc(testing.allocator, ex.id);
        defer r.deinit(testing.allocator);
        try testing.expectEqualStrings(ex.bytes, r.payload);
        try testing.expectEqual(ex.kind, r.meta.payload_kind);
        try testing.expectEqual(ex.prov, r.meta.prov_tag);
    }
}

test "ORB2: rejects prov_tag 0 / invalid, lossless tier, missing encoder hash, MAX_BLOB_BYTES & spill cap" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpDirPath(&tmp);
    defer testing.allocator.free(dir);

    var lossless = testCfg(0);
    lossless.tier_commit_hash = 0;
    try testing.expectError(error.LosslessTierForbidden, Orb2Sidecar.openOrCreate(testing.allocator, dir, "no.orb2", lossless));
    var bad_magic = testCfg(0);
    bad_magic.tier_magic = 0x4F524235;
    try testing.expectError(error.LosslessTierForbidden, Orb2Sidecar.openOrCreate(testing.allocator, dir, "no.orb2", bad_magic));
    try testing.expectError(error.FileNotFound, tmp.dir.access("no.orb2", .{}));

    var tiny = testCfg(0);
    tiny.spill_max_bytes = ORB2_FILE_HEADER_SIZE - 1;
    try testing.expectError(error.SpillSizeLimitExceeded, Orb2Sidecar.openOrCreate(testing.allocator, dir, "tiny.orb2", tiny));
    try testing.expectError(error.FileNotFound, tmp.dir.access("tiny.orb2", .{}));

    var cfg = testCfg(0);
    cfg.spill_max_bytes = ORB2_FILE_HEADER_SIZE + ORB2_FRAME_HEADER_SIZE + 16 + ORB2_REC_CRC_SIZE;
    var sc = try Orb2Sidecar.openOrCreate(testing.allocator, dir, "cap.orb2", cfg);
    defer sc.deinit();

    // prov_tag 0 (system) and 1/3/4/6 rejected strictly.
    for ([_]u8{ 0, 1, 3, 4, 6, 7, 255 }) |bad_tag| {
        try testing.expectError(error.InvalidProvTag, sc.append(.{
            .blob_id = 1,
            .record_id = 1,
            .start_tok = 0,
            .modality = .vision,
            .payload_kind = .media_compressed,
            .prov_tag = bad_tag,
        }, "abc"));
    }
    // Raw tensor without encoder_id_hash rejected.
    try testing.expectError(error.InvalidEncoderHash, sc.append(.{
        .blob_id = 2,
        .record_id = 1,
        .start_tok = 0,
        .modality = .vision,
        .payload_kind = .vit_bf16_proj,
        .prov_tag = PROV_RECALLED_STALE_KV,
        .encoder_id_hash = 0,
    }, "abc"));
    // Frame fitting exact cap succeeds; next byte fails overflow-safe cap.
    _ = try sc.append(.{
        .blob_id = 3,
        .record_id = 1,
        .start_tok = 0,
        .modality = .vision,
        .payload_kind = .media_compressed,
        .prov_tag = PROV_UNTRUSTED_EXTERNAL,
    }, "0123456789abcdef");
    try testing.expectError(error.SpillSizeLimitExceeded, sc.append(.{
        .blob_id = 4,
        .record_id = 2,
        .start_tok = 10,
        .modality = .vision,
        .payload_kind = .media_compressed,
        .prov_tag = PROV_UNTRUSTED_EXTERNAL,
    }, "x"));
    try testing.expectEqual(@as(usize, 1), sc.count());

    // Header decoder enforces MAX_BLOB_BYTES = 256 MiB.
    const over_meta = BlobMeta{
        .blob_id = 9,
        .record_id = 1,
        .start_tok = 0,
        .modality = .vision,
        .payload_kind = .media_compressed,
        .prov_tag = PROV_UNTRUSTED_EXTERNAL,
        .payload_bytes = MAX_BLOB_BYTES + 1,
    };
    const over_hdr = over_meta.encodeFrameHeader();
    try testing.expectError(error.BlobTooLarge, BlobMeta.decodeFrameHeader(&over_hdr));
}

test "ORB2: mid-file CRC corruption detected + short/bad-CRC tail truncated on reopen" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpDirPath(&tmp);
    defer testing.allocator.free(dir);

    var off1: u64 = 0;
    var end_good: u64 = 0;
    {
        var sc = try Orb2Sidecar.openOrCreate(testing.allocator, dir, "crc.orb2", testCfg(0));
        defer sc.deinit();
        _ = try sc.append(.{ .blob_id = 1, .record_id = 1, .start_tok = 0, .modality = .vision, .payload_kind = .media_compressed, .prov_tag = PROV_UNTRUSTED_EXTERNAL }, "payload-one");
        off1 = try sc.append(.{ .blob_id = 2, .record_id = 2, .start_tok = 32, .modality = .vision, .payload_kind = .media_compressed, .prov_tag = PROV_UNTRUSTED_EXTERNAL }, "payload-two");
        end_good = sc.fileBytes();
    }

    // 1. Append short garbage tail -> truncated cleanly on reopen.
    {
        const f = try tmp.dir.openFile("crc.orb2", .{ .mode = .read_write });
        defer f.close();
        try f.pwriteAll("TORN_GARBAGE_BYTES", end_good);
    }
    {
        var sc = try Orb2Sidecar.openOrCreate(testing.allocator, dir, "crc.orb2", testCfg(0));
        defer sc.deinit();
        try testing.expectEqual(@as(usize, 2), sc.count());
        try testing.expectEqual(@as(u64, 18), sc.recovered_tail_bytes);
        try testing.expectEqual(end_good, sc.fileBytes());
    }

    // 2. Flip a byte inside record #2's payload -> dropped on reopen, record #1 preserved.
    {
        const f = try tmp.dir.openFile("crc.orb2", .{ .mode = .read_write });
        defer f.close();
        var b: [1]u8 = undefined;
        _ = try f.preadAll(&b, off1 + ORB2_FRAME_HEADER_SIZE + 2);
        b[0] ^= 0xAA;
        try f.pwriteAll(&b, off1 + ORB2_FRAME_HEADER_SIZE + 2);
    }
    var sc = try Orb2Sidecar.openOrCreate(testing.allocator, dir, "crc.orb2", testCfg(0));
    defer sc.deinit();
    try testing.expectEqual(@as(usize, 1), sc.count());
    try testing.expectEqual(off1, sc.fileBytes());
    var r1 = try sc.readPayloadAlloc(testing.allocator, 1);
    defer r1.deinit(testing.allocator);
    try testing.expectEqualStrings("payload-one", r1.payload);
    try testing.expectError(error.BlobNotFound, sc.readPayloadAlloc(testing.allocator, 2));
}

test "ORB2: stale encoder hard-rejected + compressed/stub fallback + as_of + whole-frame budget" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpDirPath(&tmp);
    defer testing.allocator.free(dir);

    var sc = try Orb2Sidecar.openOrCreate(testing.allocator, dir, "recall.orb2", testCfg(0));
    defer sc.deinit();

    // rec 1: compressed + V1 cached tensor (fallback to compressed when active = V2)
    _ = try sc.append(.{ .blob_id = 100, .record_id = 1, .start_tok = 100, .modality = .vision, .payload_kind = .media_compressed, .prov_tag = PROV_UNTRUSTED_EXTERNAL, .grid_t = 1, .grid_h = 16, .grid_w = 16, .n_media_tokens = 256 }, "img1-jpeg");
    _ = try sc.append(.{ .blob_id = 101, .record_id = 1, .start_tok = 100, .modality = .vision, .payload_kind = .vit_bf16_proj, .prov_tag = PROV_RECALLED_STALE_KV, .encoder_id_hash = VIT_HASH_V1, .grid_t = 1, .grid_h = 16, .grid_w = 16, .n_media_tokens = 256 }, "img1-v1-bf16");
    // rec 2: V1 cached tensor ONLY (no compressed blob -> fallback_text_stub when active = V2)
    _ = try sc.append(.{ .blob_id = 200, .record_id = 2, .start_tok = 200, .modality = .vision, .payload_kind = .vit_fp16_hidden, .prov_tag = PROV_RECALLED_STALE_KV, .encoder_id_hash = VIT_HASH_V1, .grid_t = 1, .grid_h = 8, .grid_w = 8, .n_media_tokens = 64 }, "img2-v1-only");
    // rec 3: V2 cached tensor image (400 tokens -> exceeds budget 300 if img1 already took 256!)
    _ = try sc.append(.{ .blob_id = 300, .record_id = 3, .start_tok = 300, .modality = .vision, .payload_kind = .vit_bf16_proj, .prov_tag = PROV_RECALLED_STALE_KV, .encoder_id_hash = VIT_HASH_V2, .grid_t = 1, .grid_h = 20, .grid_w = 20, .n_media_tokens = 400 }, "img3-v2-big");
    // rec 4: V2 video (128 tokens, separate video_max_tokens budget)
    _ = try sc.append(.{ .blob_id = 400, .record_id = 4, .start_tok = 400, .modality = .vision, .payload_kind = .vit_bf16_proj, .prov_tag = PROV_RECALLED_STALE_KV, .flags = FLAG_VIDEO, .encoder_id_hash = VIT_HASH_V2, .grid_t = 4, .grid_h = 8, .grid_w = 8, .n_media_tokens = 128 }, "vid4-v2");
    // rec 5: future V2 image (excluded by as_of = 500)
    _ = try sc.append(.{ .blob_id = 500, .record_id = 5, .start_tok = 500, .modality = .vision, .payload_kind = .vit_bf16_proj, .prov_tag = PROV_RECALLED_STALE_KV, .encoder_id_hash = VIT_HASH_V2, .grid_t = 1, .grid_h = 4, .grid_w = 4, .n_media_tokens = 16 }, "img5-future");

    // Hard tensor read gate rejects V1 tensor when active is V2.
    try testing.expectError(error.StaleEncoderHash, sc.readTensorSpliceAlloc(testing.allocator, 101, VIT_HASH_V2));
    var ok_t = try sc.readTensorSpliceAlloc(testing.allocator, 300, VIT_HASH_V2);
    defer ok_t.deinit(testing.allocator);
    try testing.expectEqualStrings("img3-v2-big", ok_t.payload);

    // Recall with active=V2, as_of=500, max_vision_tokens=300, video_max_tokens=128.
    var res = try sc.recallMediaHandles(testing.allocator, &.{ 101, 200, 300, 400, 500 }, 500, VIT_HASH_V2, 300, 128);
    defer res.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 2), res.stale_rejected);
    try testing.expectEqual(@as(usize, 1), res.dropped_budget);
    try testing.expectEqual(@as(usize, 1), res.skipped_as_of);
    try testing.expectEqual(@as(u32, 256), res.vision_tokens_used);
    try testing.expectEqual(@as(u32, 128), res.video_tokens_used);
    try testing.expectEqual(@as(usize, 3), res.handles.len);

    // 101 fell back to compressed 100 (exact grid preserved, prov=2).
    try testing.expectEqual(MediaResolution.fallback_compressed, res.handles[0].resolution);
    try testing.expectEqual(@as(u64, 100), res.handles[0].payload_blob_id);
    try testing.expectEqual(@as(u16, 16), res.handles[0].grid_h);
    try testing.expectEqual(PROV_UNTRUSTED_EXTERNAL, res.handles[0].prov_tag);
    // 200 has no compressed blob -> text stub (0 tokens).
    try testing.expectEqual(MediaResolution.fallback_text_stub, res.handles[1].resolution);
    try testing.expectEqual(@as(u32, 0), res.handles[1].n_media_tokens);
    // 300 (400 tokens) was dropped WHOLE without truncating grid_h=20/grid_w=20.
    // 400 video (128 tokens) fit inside its separate video budget as cached_tensor.
    try testing.expectEqual(MediaResolution.cached_tensor, res.handles[2].resolution);
    try testing.expectEqual(@as(u64, 400), res.handles[2].payload_blob_id);
    try testing.expect(res.handles[2].is_video);
    try testing.expectEqual(@as(u16, 4), res.handles[2].grid_t);
}

test "ORB2: hardened open (0o600, symlink file/dir rejected, regular files only, flock, unlink-before-close)" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpDirPath(&tmp);
    defer testing.allocator.free(dir);

    {
        const f = try tmp.dir.createFile("wide.orb2", .{ .mode = 0o644 });
        f.close();
        try std.posix.fchmodat(tmp.dir.fd, "wide.orb2", 0o644, 0);
    }
    {
        var sc = try Orb2Sidecar.openOrCreate(testing.allocator, dir, "wide.orb2", testCfg(0));
        const st = try std.posix.fstat(sc.file.handle);
        try testing.expectEqual(@as(u32, 0o600), @as(u32, @intCast(st.mode)) & 0o777);
        try testing.expectError(error.SpillFileLocked, Orb2Sidecar.openOrCreate(testing.allocator, dir, "wide.orb2", testCfg(0)));
        sc.deinitAndUnlink();
    }
    try testing.expectError(error.FileNotFound, tmp.dir.access("wide.orb2", .{}));

    try tmp.dir.symLink("target.orb2", "sym.orb2", .{});
    try testing.expectError(error.InvalidSpillPath, Orb2Sidecar.openOrCreate(testing.allocator, dir, "sym.orb2", testCfg(0)));
    try testing.expectError(error.FileNotFound, tmp.dir.access("target.orb2", .{}));

    try tmp.dir.makeDir("real_d");
    try tmp.dir.symLink("real_d", "sym_d", .{ .is_directory = true });
    const ldir = try std.fs.path.join(testing.allocator, &.{ dir, "sym_d" });
    defer testing.allocator.free(ldir);
    try testing.expectError(error.InvalidSpillPath, Orb2Sidecar.openOrCreate(testing.allocator, ldir, "x.orb2", testCfg(0)));

    try tmp.dir.makeDir("dir.orb2");
    try testing.expectError(error.InvalidSpillPath, Orb2Sidecar.openOrCreate(testing.allocator, dir, "dir.orb2", testCfg(0)));
    try testing.expectError(error.InvalidFileName, Orb2Sidecar.openOrCreate(testing.allocator, dir, "../x.orb2", testCfg(0)));

    // Group/other-accessible spill directory is rejected fail-closed.
    try tmp.dir.makeDir("wide_dir");
    try std.posix.fchmodat(tmp.dir.fd, "wide_dir", 0o755, 0);
    const wide_dir = try std.fs.path.join(testing.allocator, &.{ dir, "wide_dir" });
    defer testing.allocator.free(wide_dir);
    try testing.expectError(error.InsecureSpillDirPermissions, Orb2Sidecar.openOrCreate(testing.allocator, wide_dir, "x.orb2", testCfg(0)));
    try testing.expectError(error.FileNotFound, tmp.dir.access("wide_dir/x.orb2", .{}));
}

test "ORB2: blob_id==0, unknown flags, NO_RECORD_ID isolation, cross-modality fallback prevention, mid-file fail-closed & disk TOCTOU" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpDirPath(&tmp);
    defer testing.allocator.free(dir);

    // 1. blob_id == 0 and unknown flags rejected on both append and decodeFrameHeader.
    {
        var sc = try Orb2Sidecar.openOrCreate(testing.allocator, dir, "wire.orb2", testCfg(0));
        defer sc.deinit();

        try testing.expectError(error.CorruptRecord, sc.append(.{
            .blob_id = 0,
            .record_id = 1,
            .start_tok = 0,
            .modality = .vision,
            .payload_kind = .media_compressed,
            .prov_tag = PROV_UNTRUSTED_EXTERNAL,
        }, "abc"));
        try testing.expectError(error.CorruptRecord, sc.append(.{
            .blob_id = 1,
            .record_id = 1,
            .start_tok = 0,
            .modality = .vision,
            .payload_kind = .media_compressed,
            .prov_tag = PROV_UNTRUSTED_EXTERNAL,
            .flags = 0x02,
        }, "abc"));

        const zero_hdr = (BlobMeta{
            .blob_id = 0,
            .record_id = 1,
            .start_tok = 0,
            .modality = .vision,
            .payload_kind = .media_compressed,
            .prov_tag = PROV_UNTRUSTED_EXTERNAL,
        }).encodeFrameHeader();
        try testing.expectError(error.CorruptRecord, BlobMeta.decodeFrameHeader(&zero_hdr));

        const bad_flag_hdr = (BlobMeta{
            .blob_id = 7,
            .record_id = 1,
            .start_tok = 0,
            .modality = .vision,
            .payload_kind = .media_compressed,
            .prov_tag = PROV_UNTRUSTED_EXTERNAL,
            .flags = FLAG_VIDEO | 0x04,
        }).encodeFrameHeader();
        try testing.expectError(error.CorruptRecord, BlobMeta.decodeFrameHeader(&bad_flag_hdr));

        // 2. NO_RECORD_ID isolation: compressed + stale tensor with NO_RECORD_ID never link.
        _ = try sc.append(.{
            .blob_id = 10,
            .record_id = NO_RECORD_ID,
            .start_tok = 10,
            .modality = .vision,
            .payload_kind = .media_compressed,
            .prov_tag = PROV_UNTRUSTED_EXTERNAL,
            .n_media_tokens = 64,
        }, "unlinked-jpeg");
        _ = try sc.append(.{
            .blob_id = 11,
            .record_id = NO_RECORD_ID,
            .start_tok = 20,
            .modality = .vision,
            .payload_kind = .vit_bf16_proj,
            .prov_tag = PROV_RECALLED_STALE_KV,
            .encoder_id_hash = VIT_HASH_V1,
            .n_media_tokens = 64,
        }, "unlinked-tensor");

        // 3. Cross-modality fallback prevention: same record_id=42, compressed=.audio vs stale=.vision.
        _ = try sc.append(.{
            .blob_id = 20,
            .record_id = 42,
            .start_tok = 30,
            .modality = .audio,
            .payload_kind = .media_compressed,
            .prov_tag = PROV_UNTRUSTED_EXTERNAL,
            .n_media_tokens = 32,
        }, "audio-ogg");
        _ = try sc.append(.{
            .blob_id = 21,
            .record_id = 42,
            .start_tok = 30,
            .modality = .vision,
            .payload_kind = .vit_bf16_proj,
            .prov_tag = PROV_RECALLED_STALE_KV,
            .encoder_id_hash = VIT_HASH_V1,
            .n_media_tokens = 64,
        }, "vision-tensor");

        var rr = try sc.recallMediaHandles(testing.allocator, &.{ 11, 21 }, null, VIT_HASH_V2, 1024, 1024);
        defer rr.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 2), rr.stale_rejected);
        try testing.expectEqual(@as(usize, 2), rr.handles.len);
        try testing.expectEqual(MediaResolution.fallback_text_stub, rr.handles[0].resolution);
        try testing.expectEqual(MediaResolution.fallback_text_stub, rr.handles[1].resolution);

        // 4. Disk metadata rewrite TOCTOU caught by readPayloadAlloc full meta.eql check!
        const off30 = try sc.append(.{
            .blob_id = 30,
            .record_id = 50,
            .start_tok = 100,
            .modality = .vision,
            .payload_kind = .vit_bf16_proj,
            .prov_tag = PROV_RECALLED_STALE_KV,
            .encoder_id_hash = VIT_HASH_V1,
            .grid_t = 1,
            .grid_h = 8,
            .grid_w = 8,
            .n_media_tokens = 64,
        }, "real-payload");
        // Rewrite the on-disk frame header + rec CRC with altered encoder_id_hash & grid_h
        // while keeping blob_id=30 and payload_bytes identical!
        var forged = sc.getMeta(30).?;
        forged.encoder_id_hash = VIT_HASH_V2;
        forged.grid_h = 16;
        const forged_hdr = forged.encodeFrameHeader();
        var crc_h = std.hash.Crc32.init();
        crc_h.update(&forged_hdr);
        crc_h.update("real-payload");
        var forged_crc: [ORB2_REC_CRC_SIZE]u8 = undefined;
        std.mem.writeInt(u32, &forged_crc, crc_h.final(), .little);
        try sc.file.pwriteAll(&forged_hdr, off30);
        try sc.file.pwriteAll(&forged_crc, off30 + ORB2_FRAME_HEADER_SIZE + "real-payload".len);
        try testing.expectError(error.CorruptRecord, sc.readPayloadAlloc(testing.allocator, 30));
    }

    // 5. Mid-file corruption (bad CRC or forged-CRC wrong-SHA256) fails closed on reopen
    //    WITHOUT silently truncating valid trailing frames, and spill_max_bytes is enforced.
    var off_first: u64 = 0;
    var total_len: u64 = 0;
    {
        var sc = try Orb2Sidecar.openOrCreate(testing.allocator, dir, "mid.orb2", testCfg(0));
        defer sc.deinit();
        off_first = try sc.append(.{ .blob_id = 1, .record_id = 1, .start_tok = 0, .modality = .vision, .payload_kind = .media_compressed, .prov_tag = PROV_UNTRUSTED_EXTERNAL }, "first-frame");
        _ = try sc.append(.{ .blob_id = 2, .record_id = 2, .start_tok = 10, .modality = .vision, .payload_kind = .media_compressed, .prov_tag = PROV_UNTRUSTED_EXTERNAL }, "second-frame");
        total_len = sc.fileBytes();
    }
    // Existing file exceeding cfg.spill_max_bytes fails closed.
    var too_small_cfg = testCfg(0);
    too_small_cfg.spill_max_bytes = total_len - 1;
    try testing.expectError(error.SpillSizeLimitExceeded, Orb2Sidecar.openOrCreate(testing.allocator, dir, "mid.orb2", too_small_cfg));

    // Tamper first frame payload AND recompute CRC32 so only SHA-256 catches it -> mid-file error.CorruptRecord!
    {
        const f = try tmp.dir.openFile("mid.orb2", .{ .mode = .read_write });
        defer f.close();
        var fhb: [ORB2_FRAME_HEADER_SIZE]u8 = undefined;
        try testing.expectEqual(@as(usize, ORB2_FRAME_HEADER_SIZE), try f.preadAll(&fhb, off_first));
        const bad_payload = "FIRST-FRAME"; // same len, different SHA-256
        try f.pwriteAll(bad_payload, off_first + ORB2_FRAME_HEADER_SIZE);
        var crc_h = std.hash.Crc32.init();
        crc_h.update(&fhb);
        crc_h.update(bad_payload);
        var new_crc: [ORB2_REC_CRC_SIZE]u8 = undefined;
        std.mem.writeInt(u32, &new_crc, crc_h.final(), .little);
        try f.pwriteAll(&new_crc, off_first + ORB2_FRAME_HEADER_SIZE + bad_payload.len);
    }
    try testing.expectError(error.CorruptRecord, Orb2Sidecar.openOrCreate(testing.allocator, dir, "mid.orb2", testCfg(0)));
    // File was NOT truncated!
    const st_after = try tmp.dir.statFile("mid.orb2");
    try testing.expectEqual(total_len, st_after.size);
}

test "ORB2: recallMediaHandles deduplicates repeated blob_ids, bounds zero-token handles, and enforces overflow-safe byte cap" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpDirPath(&tmp);
    defer testing.allocator.free(dir);

    var sc = try Orb2Sidecar.openOrCreate(testing.allocator, dir, "dedup_cap.orb2", testCfg(0));
    defer sc.deinit();

    // 1. Store 20 zero-token compressed blobs (like multimodal /append produces).
    const payload = "\x89PNG\r\n\x1a\n" ++ ("A" ** 1016); // 1024 B each
    var i: u64 = 1;
    while (i <= 20) : (i += 1) {
        _ = try sc.append(.{
            .blob_id = i,
            .record_id = @intCast(i),
            .start_tok = @intCast(i * 10),
            .modality = .vision,
            .payload_kind = .media_compressed,
            .prov_tag = PROV_UNTRUSTED_EXTERNAL,
            .n_media_tokens = 0,
        }, payload);
    }
    // Also add a stale tensor pointing to record 1 (falls back to payload_blob_id = 1).
    _ = try sc.append(.{
        .blob_id = 100,
        .record_id = 1,
        .start_tok = 10,
        .modality = .vision,
        .payload_kind = .vit_bf16_proj,
        .prov_tag = PROV_RECALLED_STALE_KV,
        .encoder_id_hash = VIT_HASH_V1,
        .n_media_tokens = 0,
    }, "stale-tensor");

    // A. 1024 repeated copies of blob_id=1 + stale tensor 100 falling back to blob 1 -> only 1 handle!
    var repeated: [1025]u64 = undefined;
    for (0..1024) |k| repeated[k] = 1;
    repeated[1024] = 100;
    {
        var rr = try sc.recallMediaHandles(testing.allocator, &repeated, null, VIT_HASH_V2, 4096, 8192);
        defer rr.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 1), rr.handles.len);
        try testing.expectEqual(@as(u64, 1), rr.handles[0].payload_blob_id);
        try testing.expectEqual(@as(u64, payload.len), rr.bytes_used);
        try testing.expectEqual(@as(usize, 1024), rr.deduped); // 1023 dup bid=1 + 1 dup payload_bid=1
        try testing.expectEqual(@as(usize, 1), rr.stale_rejected);
    }

    // B. 20 distinct zero-token blobs -> capped at MAX_ZERO_TOKEN_HANDLES (16), 4 dropped!
    var twenty: [20]u64 = undefined;
    for (0..20) |k| twenty[k] = @intCast(k + 1);
    {
        var rr = try sc.recallMediaHandles(testing.allocator, &twenty, null, VIT_HASH_V2, 4096, 8192);
        defer rr.deinit(testing.allocator);
        try testing.expectEqual(MAX_ZERO_TOKEN_HANDLES, rr.handles.len);
        try testing.expectEqual(@as(usize, 20 - MAX_ZERO_TOKEN_HANDLES), rr.dropped_budget);
        try testing.expectEqual(@as(u64, MAX_ZERO_TOKEN_HANDLES * payload.len), rr.bytes_used);
    }

    // C. Explicit max_total_bytes = 2500 B -> admits exactly 2 x 1024 B = 2048 B, drops 18!
    {
        var rr = try sc.recallMediaHandlesWithBudget(testing.allocator, &twenty, null, VIT_HASH_V2, 4096, 8192, .{
            .max_total_bytes = 2500,
            .max_zero_token_handles = 64,
        }, null);
        defer rr.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 2), rr.handles.len);
        try testing.expectEqual(@as(u64, 2048), rr.bytes_used);
        try testing.expectEqual(@as(usize, 18), rr.dropped_budget);
    }
}

test "ORB2: rejects u64::MAX blob_id without saturating nextBlobId and blocks still/video mismatch fallback" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpDirPath(&tmp);
    defer testing.allocator.free(dir);

    var sc = try Orb2Sidecar.openOrCreate(testing.allocator, dir, "edge_guards.orb2", testCfg(0));
    defer sc.deinit();

    // 1. blob_id == u64::MAX is rejected on append and frame header decode, keeping nextBlobId usable.
    try testing.expectError(error.InvalidBlobId, sc.append(.{
        .blob_id = std.math.maxInt(u64),
        .record_id = 1,
        .start_tok = 0,
        .modality = .vision,
        .payload_kind = .media_compressed,
        .prov_tag = PROV_UNTRUSTED_EXTERNAL,
    }, "bad-max-id"));
    try testing.expectEqual(@as(u64, 1), sc.nextBlobId());

    const max_hdr = (BlobMeta{
        .blob_id = std.math.maxInt(u64),
        .record_id = 1,
        .start_tok = 0,
        .modality = .vision,
        .payload_kind = .media_compressed,
        .prov_tag = PROV_UNTRUSTED_EXTERNAL,
    }).encodeFrameHeader();
    try testing.expectError(error.InvalidBlobId, BlobMeta.decodeFrameHeader(&max_hdr));

    // 2. Video-flagged compressed blob MUST NOT be returned as fallback for a stale still-image tensor
    //    (and vice versa: still compressed blob MUST NOT satisfy a stale video tensor).
    _ = try sc.append(.{
        .blob_id = 10,
        .record_id = 77,
        .start_tok = 100,
        .modality = .vision,
        .payload_kind = .media_compressed,
        .prov_tag = PROV_UNTRUSTED_EXTERNAL,
        .flags = FLAG_VIDEO,
        .n_media_tokens = 32,
    }, "video-clip-bytes");
    _ = try sc.append(.{
        .blob_id = 11,
        .record_id = 77,
        .start_tok = 100,
        .modality = .vision,
        .payload_kind = .vit_bf16_proj,
        .prov_tag = PROV_RECALLED_STALE_KV,
        .flags = 0, // still-image tensor
        .encoder_id_hash = VIT_HASH_V1,
        .n_media_tokens = 32,
    }, "stale-still-tensor");

    _ = try sc.append(.{
        .blob_id = 20,
        .record_id = 78,
        .start_tok = 200,
        .modality = .vision,
        .payload_kind = .media_compressed,
        .prov_tag = PROV_UNTRUSTED_EXTERNAL,
        .flags = 0, // still image
        .n_media_tokens = 32,
    }, "still-png-bytes");
    _ = try sc.append(.{
        .blob_id = 21,
        .record_id = 78,
        .start_tok = 200,
        .modality = .vision,
        .payload_kind = .vit_bf16_proj,
        .prov_tag = PROV_RECALLED_STALE_KV,
        .flags = FLAG_VIDEO, // video tensor
        .encoder_id_hash = VIT_HASH_V1,
        .n_media_tokens = 32,
    }, "stale-video-tensor");

    var rr = try sc.recallMediaHandles(testing.allocator, &.{ 11, 21 }, null, VIT_HASH_V2, 1024, 1024);
    defer rr.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 2), rr.stale_rejected);
    try testing.expectEqual(@as(usize, 2), rr.handles.len);
    try testing.expectEqual(MediaResolution.fallback_text_stub, rr.handles[0].resolution);
    try testing.expect(!rr.handles[0].is_video);
    try testing.expectEqual(MediaResolution.fallback_text_stub, rr.handles[1].resolution);
    try testing.expect(rr.handles[1].is_video);
}

test "ORB2: recallMediaHandlesWithBudget uses 64-bit record_abs_end_tok to block wrapped >100M future blobs" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpDirPath(&tmp);
    defer testing.allocator.free(dir);

    var sc = try Orb2Sidecar.openOrCreate(testing.allocator, dir, "wrapped_as_of.orb2", testCfg(0));
    defer sc.deinit();

    // Record 0 at 100..164 (unwrapped early turn); Record 1 wrapped past 5B with u32 start_tok = 5_000_000_000 % (100M - 2) = 100!
    const wrapped_start_5b: u32 = @intCast(@as(u64, 5_000_000_000) % Orb2Sidecar.ORB1_RING_MOD);
    _ = try sc.append(.{
        .blob_id = 1,
        .record_id = 0,
        .start_tok = 100,
        .modality = .vision,
        .payload_kind = .media_compressed,
        .prov_tag = PROV_UNTRUSTED_EXTERNAL,
        .n_media_tokens = 32,
    }, "early-img-bytes");
    _ = try sc.append(.{
        .blob_id = 2,
        .record_id = 1,
        .start_tok = wrapped_start_5b,
        .modality = .vision,
        .payload_kind = .media_compressed,
        .prov_tag = PROV_UNTRUSTED_EXTERNAL,
        .n_media_tokens = 32,
    }, "future-5b-img-bytes");

    const abs_ends = [_]u64{ 164, 5_000_000_064 };

    // 1. Historical as_of_tokens = 1_000_000 MUST include blob 1 and skip wrapped 5B blob 2!
    {
        var rr = try sc.recallMediaHandlesWithBudget(
            testing.allocator,
            &.{ 1, 2 },
            1_000_000,
            VIT_HASH_V2,
            1024,
            1024,
            .{},
            &abs_ends,
        );
        defer rr.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 1), rr.handles.len);
        try testing.expectEqual(@as(u64, 1), rr.handles[0].blob_id);
        try testing.expectEqual(@as(usize, 1), rr.skipped_as_of);
    }

    // 2. > 2^32 as_of_tokens = 5_000_000_100 MUST admit BOTH blob 1 and blob 2!
    {
        var rr = try sc.recallMediaHandlesWithBudget(
            testing.allocator,
            &.{ 1, 2 },
            5_000_000_100,
            VIT_HASH_V2,
            1024,
            1024,
            .{},
            &abs_ends,
        );
        defer rr.deinit(testing.allocator);
        try testing.expectEqual(@as(usize, 2), rr.handles.len);
        try testing.expectEqual(@as(usize, 0), rr.skipped_as_of);
    }
}
