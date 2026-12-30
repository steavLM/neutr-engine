// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// NeuTR-Strata Tier 5B: NVMe Persistent Prefix-Cache Checkpoints (`NTRPCK01`)
// =============================================================================
// Eliminates 64s-256s cold prefills on 200K-450K sessions across Spark restarts
// and RAM prefix-cache evictions by persisting bit-exact (0.0 KL) KV + GDN S +
// Conv1d + PLE + QSA blk_k/L2 prefix checkpoints to NVMe (~1.4 GiB @ 200K NVFP4
// -> ~0.25s sequential restore on GB10 NVMe!).
//
// Binary Layout (`NTRPCK01`):
//   [0 .. 4096)                          4096-byte aligned Header (CRC-64/XZ protected)
//   [4096 .. payload_offset)             Token IDs array (i32 LE) + zero pad to 4096B
//   [payload_offset .. payload_offset+N) Raw bit-exact GPU/CPU state payload
//                                        (BLAKE3-256 + XXH64 verified)
//
// Crash Safety & Zero-Corruption Guarantees:
//   * Strict 256-bit model+quant+kv_dtype+QSA+mode fingerprint check on scan & load
//   * Atomic writes: write `.tmp` -> `fsync()` -> atomic `rename()`
//   * Async background writer thread on Grace CPU with bounded queue (never stalls decode!)
//   * LRU disk quota eviction (`--prefix-cache-disk-gb`)
//   * Minimum prompt threshold (`--prefix-cache-disk-min-tokens`, default 4096)
//   * Supports exact match AND longest stored prefix <= prompt.len (or strict < prompt.len)
// =============================================================================
const std = @import("std");
const builtin = @import("builtin");
const cabi = @import("cabi.zig");
const vision = @import("vision.zig");
const http_common = @import("server_http_common.zig");

extern "c" fn geteuid() std.posix.uid_t;

const LinuxFadvise = struct {
    extern "c" fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int;
    const POSIX_FADV_DONTNEED: c_int = 4;
};

fn currentEuid() std.posix.uid_t {
    if (builtin.os.tag == .linux) return std.os.linux.geteuid();
    return geteuid();
}

fn validateCacheDirPath(dir_path: []const u8) ![]const u8 {
    const norm_dir = std.mem.trimRight(u8, dir_path, "/");
    if (norm_dir.len == 0) return error.InvalidCacheDir;
    for (norm_dir) |c| {
        if (c <= 0x1F or c == 0x7F or c == '\\') return error.InvalidCacheDir;
    }
    var segs = std.mem.splitScalar(u8, norm_dir, '/');
    while (segs.next()) |seg| {
        if (std.mem.eql(u8, seg, "..")) return error.InvalidCacheDir;
    }
    return norm_dir;
}

/// Opens (and optionally creates with `0o700`) a cache directory using `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`,
/// verifying `S_ISDIR`, `st.uid == geteuid()`, and non-group/world-writable permissions (`(mode & 0o022) == 0`).
pub fn openSecureCacheDir(dir_path: []const u8, create_if_missing: bool) !std.posix.fd_t {
    const norm_dir = try validateCacheDirPath(dir_path);

    if (create_if_missing) {
        std.posix.mkdir(norm_dir, 0o700) catch |err| switch (err) {
            error.PathAlreadyExists => {},
            error.FileNotFound => {
                if (std.fs.path.dirname(norm_dir)) |parent| {
                    try std.fs.cwd().makePath(parent);
                }
                std.posix.mkdir(norm_dir, 0o700) catch |mk_err| switch (mk_err) {
                    error.PathAlreadyExists => {},
                    else => return mk_err,
                };
            },
            else => return err,
        };
    }

    var dir_flags: std.posix.O = .{
        .ACCMODE = .RDONLY,
        .DIRECTORY = true,
    };
    if (@hasField(std.posix.O, "NOFOLLOW")) dir_flags.NOFOLLOW = true;
    if (@hasField(std.posix.O, "CLOEXEC")) dir_flags.CLOEXEC = true;

    const dir_fd = std.posix.open(norm_dir, dir_flags, 0) catch |err| switch (err) {
        error.SymLinkLoop, error.NotDir => return error.InvalidCacheDir,
        else => return err,
    };
    errdefer std.posix.close(dir_fd);

    const st = try std.posix.fstat(dir_fd);
    if (!std.posix.S.ISDIR(st.mode)) return error.InvalidCacheDir;
    if (st.uid != currentEuid()) return error.InsecureCacheDirOwner;
    if ((st.mode & 0o022) != 0) return error.InsecureCacheDirPermissions;
    return dir_fd;
}

fn openRegularFileInDir(dir_fd: std.posix.fd_t, file_name: []const u8) !std.fs.File {
    var flags: std.posix.O = .{
        .ACCMODE = .RDONLY,
        .NONBLOCK = true,
    };
    if (@hasField(std.posix.O, "NOFOLLOW")) flags.NOFOLLOW = true;
    if (@hasField(std.posix.O, "CLOEXEC")) flags.CLOEXEC = true;

    const fd = std.posix.openat(dir_fd, file_name, flags, 0) catch |err| switch (err) {
        error.SymLinkLoop => return error.InvalidCacheFile,
        else => return err,
    };
    errdefer std.posix.close(fd);

    const st = try std.posix.fstat(fd);
    if (!std.posix.S.ISREG(st.mode)) return error.InvalidCacheFile;
    if (st.uid != currentEuid()) return error.InsecureCacheFileOwner;
    return std.fs.File{ .handle = fd };
}

pub const DirectReadMode = enum(u8) {
    o_direct = 0,
    fadvise_dontneed = 1,
    f_nocache = 2,
    buffered_fallback = 3,
};

const DIRECT_STRIPE_BYTES: usize = 4 * 1024 * 1024;
const MAX_DIRECT_PAYLOAD_BYTES: u64 = 64 * 1024 * 1024 * 1024; // 64 GiB upper sanity cap when max_bytes == 0

const DirectOpenedFile = struct {
    file: std.fs.File,
    mode: DirectReadMode,
};

/// Opens a regular `.ntrpck` file inside a verified directory using `O_DIRECT` when
/// available and requested, falling back cleanly to `POSIX_FADV_DONTNEED` (Linux) or
/// `F_NOCACHE` (macOS) so unified-RAM page cache double-buffering is prevented.
fn openRegularFileDirectOrFallback(
    dir_fd: std.posix.fd_t,
    file_name: []const u8,
    prefer_o_direct: bool,
) !DirectOpenedFile {
    if (prefer_o_direct and @hasField(std.posix.O, "DIRECT")) {
        var flags: std.posix.O = .{
            .ACCMODE = .RDONLY,
            .NONBLOCK = true,
            .DIRECT = true,
        };
        if (@hasField(std.posix.O, "NOFOLLOW")) flags.NOFOLLOW = true;
        if (@hasField(std.posix.O, "CLOEXEC")) flags.CLOEXEC = true;

        if (std.posix.openat(dir_fd, file_name, flags, 0)) |fd| {
            errdefer std.posix.close(fd);
            const st = try std.posix.fstat(fd);
            if (!std.posix.S.ISREG(st.mode)) return error.InvalidCacheFile;
            if (st.uid != currentEuid()) return error.InsecureCacheFileOwner;
            return .{
                .file = std.fs.File{ .handle = fd },
                .mode = .o_direct,
            };
        } else |err| switch (err) {
            error.SymLinkLoop => return error.InvalidCacheFile,
            error.FileNotFound, error.AccessDenied => return err,
            // Filesystems without O_DIRECT (e.g. tmpfs/FUSE) return EINVAL/NotSupported; fall back cleanly.
            else => {},
        }
    }

    var file = try openRegularFileInDir(dir_fd, file_name);
    errdefer file.close();

    if (comptime builtin.os.tag == .macos) {
        if (@hasDecl(std.posix.F, "NOCACHE")) {
            _ = std.posix.fcntl(file.handle, std.posix.F.NOCACHE, 1) catch {
                return .{ .file = file, .mode = .buffered_fallback };
            };
            return .{ .file = file, .mode = .f_nocache };
        }
        return .{ .file = file, .mode = .buffered_fallback };
    } else if (comptime builtin.os.tag == .linux) {
        return .{ .file = file, .mode = .fadvise_dontneed };
    } else {
        return .{ .file = file, .mode = .buffered_fallback };
    }
}

fn adviseDontNeed(fd: std.posix.fd_t, offset: u64, len: u64) void {
    if (comptime builtin.os.tag == .linux) {
        _ = LinuxFadvise.posix_fadvise(
            fd,
            @intCast(@min(offset, @as(u64, std.math.maxInt(i64)))),
            @intCast(@min(len, @as(u64, std.math.maxInt(i64)))),
            LinuxFadvise.POSIX_FADV_DONTNEED,
        );
    }
}

/// Reads `[offset .. offset + exact_len)` into a `PAGE_ALIGN`-aligned buffer using
/// `O_DIRECT` (page-aligned read length) or striped `pread` + `POSIX_FADV_DONTNEED` /
/// `F_NOCACHE`. If `O_DIRECT` `pread` fails at runtime (e.g. backing FS restriction),
/// seamlessly reopens without `O_DIRECT` and uses `POSIX_FADV_DONTNEED`.
pub fn readRangeDirectNoDoubleBuffer(
    allocator: std.mem.Allocator,
    dir_fd: std.posix.fd_t,
    file_name: []const u8,
    offset: u64,
    exact_len: usize,
    prefer_o_direct: bool,
) !struct { buf: []align(PAGE_ALIGN) u8, mode: DirectReadMode } {
    if (exact_len == 0) return error.EmptyPayload;
    if ((offset % PAGE_ALIGN) != 0) return error.InvalidPayloadOffset;

    var opened = try openRegularFileDirectOrFallback(dir_fd, file_name, prefer_o_direct);
    defer opened.file.close();

    const aligned_len: usize = @intCast(alignPage(@intCast(exact_len)));
    const read_buf = try allocator.alignedAlloc(u8, PAGE_ALIGN, aligned_len);
    var owns_read_buf = true;
    errdefer if (owns_read_buf) allocator.free(read_buf);

    var cur_off: u64 = offset;
    var done: usize = 0;

    while (done < exact_len) {
        const rem_aligned = aligned_len - done;
        const want_chunk = @min(rem_aligned, DIRECT_STRIPE_BYTES);
        const dst = read_buf[done .. done + want_chunk];

        const n_got = std.posix.pread(opened.file.handle, dst, cur_off) catch |err| blk_retry: {
            if (opened.mode == .o_direct) {
                opened.file.close();
                opened = try openRegularFileDirectOrFallback(dir_fd, file_name, false);
                break :blk_retry try std.posix.pread(opened.file.handle, dst, cur_off);
            }
            return err;
        };
        if (n_got == 0) return error.TruncatedPayload;
        if (opened.mode == .fadvise_dontneed) {
            adviseDontNeed(opened.file.handle, cur_off, @intCast(n_got));
        }
        done += n_got;
        cur_off += @intCast(n_got);
    }

    if (opened.mode == .fadvise_dontneed) {
        adviseDontNeed(opened.file.handle, 0, 0);
    }

    if (exact_len == aligned_len) {
        owns_read_buf = false;
        return .{ .buf = read_buf, .mode = opened.mode };
    }

    const exact_buf = try allocator.alignedAlloc(u8, PAGE_ALIGN, exact_len);
    @memcpy(exact_buf, read_buf[0..exact_len]);
    allocator.free(read_buf);
    owns_read_buf = false;
    return .{ .buf = exact_buf, .mode = opened.mode };
}

pub const MAGIC: [8]u8 = "NTRPCK01".*;
pub const FORMAT_VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 4096;
pub const PAGE_ALIGN: usize = 4096;
pub const MAX_PENDING_WRITES: usize = 2;
pub const FILE_EXT: []const u8 = ".ntrpck";

pub const KvDtype = enum(u32) {
    fp32 = 0,
    fp16 = 1,
    fp8 = 2,
    nvfp4 = 3,

    pub fn parse(s: []const u8) KvDtype {
        if (std.ascii.eqlIgnoreCase(s, "nvfp4") or std.ascii.eqlIgnoreCase(s, "fp4")) return .nvfp4;
        if (std.ascii.eqlIgnoreCase(s, "fp8")) return .fp8;
        if (std.ascii.eqlIgnoreCase(s, "fp16")) return .fp16;
        return .fp32;
    }

    pub fn fromScaleInfo(kv_is_fp16: i32, fallback: []const u8) KvDtype {
        return switch (kv_is_fp16) {
            3 => .nvfp4,
            2 => .fp8,
            1 => .fp16,
            else => parse(fallback),
        };
    }
};

pub const HEADER_FLAG_HAS_QSA: u32 = 1 << 0;
pub const HEADER_FLAG_HAS_MTP: u32 = 1 << 1;
pub const HEADER_FLAG_HAS_DFLASH2: u32 = 1 << 2;
pub const HEADER_FLAG_HAS_VISION: u32 = 1 << 3;
pub const HEADER_FLAG_COMPRESSED_NTLK: u32 = 1 << 4;

pub const NTLK_MAGIC: [4]u8 = "NTLK".*;

pub fn isNtlkPayload(payload: []const u8) bool {
    return payload.len >= NTLK_MAGIC.len and std.mem.eql(u8, payload[0..NTLK_MAGIC.len], &NTLK_MAGIC);
}

pub const ModelIdentity = struct {
    n_layers: u32 = 0,
    n_gdn: u32 = 0,
    n_full: u32 = 0,
    n_qsa: u32 = 0,
    hidden: u32 = 0,
    vocab: u32 = 0,
    hc_count: u32 = 0,
    hc_lowrank: u32 = 0,
    n_heads: u32 = 0,
    n_kv_heads: u32 = 0,
    head_dim: u32 = 0,
    rotary_dim: u32 = 0,
    rope_theta_bits: u32 = 0,
    rms_eps_bits: u32 = 0,
    gdn_key_heads: u32 = 0,
    gdn_value_heads: u32 = 0,
    gdn_key_dim: u32 = 0,
    gdn_value_dim: u32 = 0,
    gdn_conv_kernel: u32 = 0,
    n_experts: u32 = 0,
    n_experts_used: u32 = 0,
    moe_inter: u32 = 0,
    shexp_inter: u32 = 0,
    ple_layer_id: i32 = -1,
    ple_ngram_size: u32 = 0,
    ple_n_heads: u32 = 0,
    ple_head_dim: u32 = 0,
    ple_table_nbytes: i64 = 0,
    tok_embd_qtype: i32 = 0,
    lm_head_qtype: i32 = 0,
    lm_head_nbytes: i64 = 0,
    has_mtp: bool = false,
    has_dflash2: bool = false,
    has_qsa: bool = false,
    kv_dtype: KvDtype = .fp16,
    is_neutr: bool = true,
    moe_mode_tag: u8 = 0, // 0=nvfp4, 1=q3_32, 2=q3_32_pruned, 3=w3_qad
    model_salt: []const u8 = "",

    pub fn fromConfig(
        cfg: cabi.Qwen38Config,
        kv_dtype: KvDtype,
        has_qsa: bool,
        has_dflash2: bool,
        moe_mode_tag: u8,
        model_salt: []const u8,
    ) ModelIdentity {
        const n_full_u: u32 = @intCast(@max(@as(i32, 0), cfg.n_full));
        return .{
            .n_layers = @intCast(@max(@as(i32, 0), cfg.n_layers)),
            .n_gdn = @intCast(@max(@as(i32, 0), cfg.n_linear)),
            .n_full = n_full_u,
            .n_qsa = if (has_qsa) n_full_u else 0,
            .hidden = @intCast(@max(@as(i32, 0), cfg.hidden)),
            .vocab = @intCast(@max(@as(i32, 0), cfg.vocab)),
            .hc_count = @intCast(@max(@as(i32, 0), cfg.hc_count)),
            .hc_lowrank = @intCast(@max(@as(i32, 0), cfg.hc_lowrank)),
            .n_heads = @intCast(@max(@as(i32, 0), cfg.n_heads)),
            .n_kv_heads = @intCast(@max(@as(i32, 0), cfg.n_kv_heads)),
            .head_dim = @intCast(@max(@as(i32, 0), cfg.head_dim)),
            .rotary_dim = @intCast(@max(@as(i32, 0), cfg.rotary_dim)),
            .rope_theta_bits = @bitCast(cfg.rope_theta),
            .rms_eps_bits = @bitCast(cfg.rms_eps),
            .gdn_key_heads = @intCast(@max(@as(i32, 0), cfg.gdn_key_heads)),
            .gdn_value_heads = @intCast(@max(@as(i32, 0), cfg.gdn_value_heads)),
            .gdn_key_dim = @intCast(@max(@as(i32, 0), cfg.gdn_key_dim)),
            .gdn_value_dim = @intCast(@max(@as(i32, 0), cfg.gdn_value_dim)),
            .gdn_conv_kernel = @intCast(@max(@as(i32, 0), cfg.gdn_conv_kernel)),
            .n_experts = @intCast(@max(@as(i32, 0), cfg.n_experts)),
            .n_experts_used = @intCast(@max(@as(i32, 0), cfg.n_experts_used)),
            .moe_inter = @intCast(@max(@as(i32, 0), cfg.moe_inter)),
            .shexp_inter = @intCast(@max(@as(i32, 0), cfg.shexp_inter)),
            .ple_layer_id = cfg.ple_layer_id,
            .ple_ngram_size = @intCast(@max(@as(i32, 0), cfg.ple_ngram_size)),
            .ple_n_heads = @intCast(@max(@as(i32, 0), cfg.ple_n_heads)),
            .ple_head_dim = @intCast(@max(@as(i32, 0), cfg.ple_head_dim)),
            .ple_table_nbytes = cfg.ple_table.nbytes,
            .tok_embd_qtype = cfg.tok_embd.qtype,
            .lm_head_qtype = cfg.lm_head.qtype,
            .lm_head_nbytes = cfg.lm_head.nbytes,
            .has_mtp = cfg.has_mtp != 0,
            .has_dflash2 = has_dflash2,
            .has_qsa = has_qsa,
            .kv_dtype = kv_dtype,
            .is_neutr = cfg.is_neutr != 0,
            .moe_mode_tag = moe_mode_tag,
            .model_salt = model_salt,
        };
    }

    pub fn fingerprintHash(self: *const ModelIdentity) [32]u8 {
        var h = std.crypto.hash.Blake3.init(.{});
        h.update("NTRPCK01-MODEL-FINGERPRINT-V1");
        const writeU32 = struct {
            fn f(hasher: *std.crypto.hash.Blake3, v: u32) void {
                var b: [4]u8 = undefined;
                std.mem.writeInt(u32, &b, v, .little);
                hasher.update(&b);
            }
        }.f;
        const writeI64 = struct {
            fn f(hasher: *std.crypto.hash.Blake3, v: i64) void {
                var b: [8]u8 = undefined;
                std.mem.writeInt(i64, &b, v, .little);
                hasher.update(&b);
            }
        }.f;
        writeU32(&h, self.n_layers);
        writeU32(&h, self.n_gdn);
        writeU32(&h, self.n_full);
        writeU32(&h, self.n_qsa);
        writeU32(&h, self.hidden);
        writeU32(&h, self.vocab);
        writeU32(&h, self.hc_count);
        writeU32(&h, self.hc_lowrank);
        writeU32(&h, self.n_heads);
        writeU32(&h, self.n_kv_heads);
        writeU32(&h, self.head_dim);
        writeU32(&h, self.rotary_dim);
        writeU32(&h, self.rope_theta_bits);
        writeU32(&h, self.rms_eps_bits);
        writeU32(&h, self.gdn_key_heads);
        writeU32(&h, self.gdn_value_heads);
        writeU32(&h, self.gdn_key_dim);
        writeU32(&h, self.gdn_value_dim);
        writeU32(&h, self.gdn_conv_kernel);
        writeU32(&h, self.n_experts);
        writeU32(&h, self.n_experts_used);
        writeU32(&h, self.moe_inter);
        writeU32(&h, self.shexp_inter);
        writeU32(&h, @bitCast(self.ple_layer_id));
        writeU32(&h, self.ple_ngram_size);
        writeU32(&h, self.ple_n_heads);
        writeU32(&h, self.ple_head_dim);
        writeI64(&h, self.ple_table_nbytes);
        writeU32(&h, @bitCast(self.tok_embd_qtype));
        writeU32(&h, @bitCast(self.lm_head_qtype));
        writeI64(&h, self.lm_head_nbytes);
        writeU32(&h, @intFromBool(self.has_mtp));
        writeU32(&h, @intFromBool(self.has_dflash2));
        writeU32(&h, @intFromBool(self.has_qsa));
        writeU32(&h, @intFromEnum(self.kv_dtype));
        writeU32(&h, @intFromBool(self.is_neutr));
        writeU32(&h, @as(u32, self.moe_mode_tag));
        writeI64(&h, @intCast(self.model_salt.len));
        if (self.model_salt.len > 0) h.update(self.model_salt);
        var out: [32]u8 = undefined;
        h.final(&out);
        return out;
    }

    pub fn headerFlags(self: *const ModelIdentity, has_vision: bool) u32 {
        var f: u32 = 0;
        if (self.has_qsa) f |= HEADER_FLAG_HAS_QSA;
        if (self.has_mtp) f |= HEADER_FLAG_HAS_MTP;
        if (self.has_dflash2) f |= HEADER_FLAG_HAS_DFLASH2;
        if (has_vision) f |= HEADER_FLAG_HAS_VISION;
        return f;
    }
};

// Fixed 4096-byte on-disk header (explicit little-endian serialization for 100% portability).
pub const CheckpointHeader = struct {
    magic: [8]u8 = MAGIC,
    version: u32 = FORMAT_VERSION,
    flags: u32 = 0,
    model_fingerprint_hash: [32]u8 = [_]u8{0} ** 32,
    kv_dtype: u32 = @intFromEnum(KvDtype.fp16),
    has_qsa: u32 = 0,
    n_layers: u32 = 0,
    n_gdn: u32 = 0,
    n_qsa: u32 = 0,
    n_full: u32 = 0,
    yarn_tier: u16 = 1,
    loop_passes: u8 = 1,
    reserved0: u8 = 0,
    loop_cd_key: u16 = 0,
    reserved1: u16 = 0,
    n_tokens: u64 = 0,
    tokens_bytes: u64 = 0,
    payload_offset: u64 = HEADER_SIZE,
    payload_bytes: u64 = 0,
    created_unix_ns: i64 = 0,
    last_access_unix_ns: i64 = 0,
    vision_hash: [32]u8 = [_]u8{0} ** 32,
    tokens_blake3: [32]u8 = [_]u8{0} ** 32,
    payload_blake3: [32]u8 = [_]u8{0} ** 32,
    payload_xxh64: u64 = 0,
    header_crc64: u64 = 0,

    const CRC_FIELD_OFFSET: usize = 232;

    pub fn computeCrc64(raw: *const [HEADER_SIZE]u8) u64 {
        var crc = std.hash.crc.Crc64Xz.init();
        crc.update(raw[0..CRC_FIELD_OFFSET]);
        crc.update(raw[CRC_FIELD_OFFSET + 8 .. HEADER_SIZE]);
        return crc.final();
    }

    pub fn serialize(self: *const CheckpointHeader, out: *[HEADER_SIZE]u8) void {
        @memset(out, 0);
        @memcpy(out[0..8], &self.magic);
        std.mem.writeInt(u32, out[8..12], self.version, .little);
        std.mem.writeInt(u32, out[12..16], self.flags, .little);
        @memcpy(out[16..48], &self.model_fingerprint_hash);
        std.mem.writeInt(u32, out[48..52], self.kv_dtype, .little);
        std.mem.writeInt(u32, out[52..56], self.has_qsa, .little);
        std.mem.writeInt(u32, out[56..60], self.n_layers, .little);
        std.mem.writeInt(u32, out[60..64], self.n_gdn, .little);
        std.mem.writeInt(u32, out[64..68], self.n_qsa, .little);
        std.mem.writeInt(u32, out[68..72], self.n_full, .little);
        std.mem.writeInt(u16, out[72..74], self.yarn_tier, .little);
        out[74] = self.loop_passes;
        out[75] = self.reserved0;
        std.mem.writeInt(u16, out[76..78], self.loop_cd_key, .little);
        std.mem.writeInt(u16, out[78..80], self.reserved1, .little);
        std.mem.writeInt(u64, out[80..88], self.n_tokens, .little);
        std.mem.writeInt(u64, out[88..96], self.tokens_bytes, .little);
        std.mem.writeInt(u64, out[96..104], self.payload_offset, .little);
        std.mem.writeInt(u64, out[104..112], self.payload_bytes, .little);
        std.mem.writeInt(i64, out[112..120], self.created_unix_ns, .little);
        std.mem.writeInt(i64, out[120..128], self.last_access_unix_ns, .little);
        @memcpy(out[128..160], &self.vision_hash);
        @memcpy(out[160..192], &self.tokens_blake3);
        @memcpy(out[192..224], &self.payload_blake3);
        std.mem.writeInt(u64, out[224..232], self.payload_xxh64, .little);
        const crc = computeCrc64(out);
        std.mem.writeInt(u64, out[CRC_FIELD_OFFSET .. CRC_FIELD_OFFSET + 8], crc, .little);
    }

    pub fn deserializeAndVerify(raw: *const [HEADER_SIZE]u8) !CheckpointHeader {
        if (!std.mem.eql(u8, raw[0..8], &MAGIC)) return error.InvalidMagic;
        const ver = std.mem.readInt(u32, raw[8..12], .little);
        if (ver != FORMAT_VERSION) return error.UnsupportedVersion;
        const stored_crc = std.mem.readInt(u64, raw[CRC_FIELD_OFFSET .. CRC_FIELD_OFFSET + 8], .little);
        const calc_crc = computeCrc64(raw);
        if (stored_crc != calc_crc) return error.HeaderCrcMismatch;

        var hdr: CheckpointHeader = .{};
        @memcpy(&hdr.magic, raw[0..8]);
        hdr.version = ver;
        hdr.flags = std.mem.readInt(u32, raw[12..16], .little);
        @memcpy(&hdr.model_fingerprint_hash, raw[16..48]);
        hdr.kv_dtype = std.mem.readInt(u32, raw[48..52], .little);
        hdr.has_qsa = std.mem.readInt(u32, raw[52..56], .little);
        hdr.n_layers = std.mem.readInt(u32, raw[56..60], .little);
        hdr.n_gdn = std.mem.readInt(u32, raw[60..64], .little);
        hdr.n_qsa = std.mem.readInt(u32, raw[64..68], .little);
        hdr.n_full = std.mem.readInt(u32, raw[68..72], .little);
        hdr.yarn_tier = std.mem.readInt(u16, raw[72..74], .little);
        hdr.loop_passes = raw[74];
        hdr.reserved0 = raw[75];
        hdr.loop_cd_key = std.mem.readInt(u16, raw[76..78], .little);
        hdr.reserved1 = std.mem.readInt(u16, raw[78..80], .little);
        hdr.n_tokens = std.mem.readInt(u64, raw[80..88], .little);
        hdr.tokens_bytes = std.mem.readInt(u64, raw[88..96], .little);
        hdr.payload_offset = std.mem.readInt(u64, raw[96..104], .little);
        hdr.payload_bytes = std.mem.readInt(u64, raw[104..112], .little);
        hdr.created_unix_ns = std.mem.readInt(i64, raw[112..120], .little);
        hdr.last_access_unix_ns = std.mem.readInt(i64, raw[120..128], .little);
        @memcpy(&hdr.vision_hash, raw[128..160]);
        @memcpy(&hdr.tokens_blake3, raw[160..192]);
        @memcpy(&hdr.payload_blake3, raw[192..224]);
        hdr.payload_xxh64 = std.mem.readInt(u64, raw[224..232], .little);
        hdr.header_crc64 = stored_crc;

        if (hdr.n_tokens == 0 or hdr.tokens_bytes != hdr.n_tokens * 4) return error.InvalidTokenLength;
        const min_payload_off = alignPage(HEADER_SIZE + hdr.tokens_bytes);
        if (hdr.payload_offset != min_payload_off or (hdr.payload_offset % PAGE_ALIGN) != 0) return error.InvalidPayloadOffset;
        if (hdr.payload_bytes == 0) return error.EmptyPayload;
        return hdr;
    }

    pub fn matchesIdentity(self: *const CheckpointHeader, id: *const ModelIdentity, expected_fp: *const [32]u8) bool {
        if (!std.mem.eql(u8, &self.model_fingerprint_hash, expected_fp)) return false;
        if (self.kv_dtype != @intFromEnum(id.kv_dtype)) return false;
        if (self.has_qsa != @intFromBool(id.has_qsa)) return false;
        if (self.n_layers != id.n_layers) return false;
        if (self.n_gdn != id.n_gdn) return false;
        if (self.n_qsa != id.n_qsa) return false;
        if (self.n_full != id.n_full) return false;
        return true;
    }
};

pub fn alignPage(v: u64) u64 {
    return (v + PAGE_ALIGN - 1) & ~@as(u64, PAGE_ALIGN - 1);
}

pub fn hashTokensBlake3(tokens: []const i32) [32]u8 {
    var h = std.crypto.hash.Blake3.init(.{});
    var le: [4]u8 = undefined;
    for (tokens) |t| {
        std.mem.writeInt(i32, &le, t, .little);
        h.update(&le);
    }
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

pub fn hashTokensXxh64(tokens: []const i32) u64 {
    return std.hash.XxHash64.hash(0x9E3779B97F4A7C15, std.mem.sliceAsBytes(tokens));
}

pub fn hashPayloadDigests(payload: []const u8) struct { blake3: [32]u8, xxh64: u64 } {
    var b3: [32]u8 = undefined;
    std.crypto.hash.Blake3.hash(payload, &b3, .{});
    const xh = std.hash.XxHash64.hash(0x9E3779B97F4A7C15, payload);
    return .{ .blake3 = b3, .xxh64 = xh };
}

pub const DiskResidencyPolicy = enum(u8) {
    pure_lru = 0,
    freq_value = 1,
};

pub fn resolveDiskResidencyPolicy(explicit: ?DiskResidencyPolicy) DiskResidencyPolicy {
    if (explicit) |p| return p;
    if (std.posix.getenv("NEUTR_VMM_RESIDENCY_POLICY")) |v| {
        if (std.ascii.eqlIgnoreCase(v, "lru") or
            std.ascii.eqlIgnoreCase(v, "pure_lru") or
            std.mem.eql(u8, v, "0"))
        {
            return .pure_lru;
        }
    }
    return .freq_value;
}

pub const DiskCacheStats = struct {
    enabled: bool = false,
    dir: []const u8 = "",
    entries: usize = 0,
    disk_bytes: u64 = 0,
    disk_mb: f64 = 0.0,
    max_gb: f64 = 0.0,
    hits: u64 = 0,
    saves: u64 = 0,
    bytes_saved: u64 = 0,
    bytes_loaded: u64 = 0,
    last_restore_ms: f64 = 0.0,
    pending_writes: usize = 0,
    corrupt_rejects: u64 = 0,
    fingerprint_rejects: u64 = 0,
    score_guided_evictions: u64 = 0,
};

pub const DiskHit = struct {
    n_tokens: usize,
    payload: []align(PAGE_ALIGN) u8,
    restore_ms: f64,
    header_flags: u32 = 0,

    pub fn isCompressedNtlk(self: DiskHit) bool {
        return (self.header_flags & HEADER_FLAG_COMPRESSED_NTLK) != 0;
    }

    pub fn deinit(self: *DiskHit, allocator: std.mem.Allocator) void {
        if (self.payload.len > 0) {
            allocator.free(self.payload);
            self.payload = &.{};
        }
    }
};

const DiskEntry = struct {
    file_name: []u8,
    tokens: []i32,
    last_tok: i32,
    mid_tok: i32,
    exact_tok_xxh64: u64,
    tokens_blake3: [32]u8,
    vision_hash: [32]u8,
    header_flags: u32 = 0,
    yarn_tier: u16,
    loop_passes: u8,
    loop_cd_key: u16,
    file_bytes: u64,
    payload_offset: u64,
    payload_bytes: u64,
    payload_blake3: [32]u8,
    payload_xxh64: u64,
    last_access_ns: i64,
    hit_count: u64 = 0,
};

const PendingSave = struct {
    tokens: []i32,
    payload: []align(PAGE_ALIGN) u8,
    yarn_tier: u16,
    loop_passes: u8,
    loop_cd_key: u16,
    vision_hash: [32]u8,
    has_vision: bool,
    identity: ModelIdentity,
    fingerprint: [32]u8,
    salt_copy: []u8,
};

pub const NvmePrefixCacheConfig = struct {
    dir_path: []const u8,
    max_disk_gb: f64 = 24.0,
    min_tokens: usize = 4096,
    spawn_writer_thread: bool = true,
    residency_policy: ?DiskResidencyPolicy = null,
};

pub const NvmePrefixCache = struct {
    allocator: std.mem.Allocator,
    dir_path: []u8,
    max_bytes: u64,
    min_tokens: usize,
    residency_policy: DiskResidencyPolicy = .freq_value,

    mu: std.Thread.Mutex = .{},
    identity: ModelIdentity,
    identity_salt_buf: []u8,
    fingerprint: [32]u8,
    entries: std.ArrayList(DiskEntry),
    total_disk_bytes: u64 = 0,
    access_clock: i64 = 1,
    tmp_seq: u64 = 1,

    // Metrics
    hits: u64 = 0,
    saves: u64 = 0,
    bytes_saved: u64 = 0,
    bytes_loaded: u64 = 0,
    last_restore_ms: f64 = 0.0,
    corrupt_rejects: u64 = 0,
    fingerprint_rejects: u64 = 0,
    score_guided_evictions: u64 = 0,

    // Background Grace CPU writer queue (bounded so decode never stalls or OOMs)
    q_mu: std.Thread.Mutex = .{},
    q_cond: std.Thread.Condition = .{},
    q_done_cond: std.Thread.Condition = .{},
    q_stop: bool = false,
    q_in_flight: bool = false,
    q_items: [MAX_PENDING_WRITES]?PendingSave = [_]?PendingSave{null} ** MAX_PENDING_WRITES,
    q_head: usize = 0,
    q_count: usize = 0,
    writer_thread: ?std.Thread = null,

    pub fn init(
        allocator: std.mem.Allocator,
        cfg: NvmePrefixCacheConfig,
        identity_in: ModelIdentity,
    ) !*NvmePrefixCache {
        if (cfg.dir_path.len == 0) return error.EmptyCacheDir;
        {
            const init_dir_fd = try openSecureCacheDir(cfg.dir_path, true);
            std.posix.close(init_dir_fd);
        }

        const self = try allocator.create(NvmePrefixCache);
        errdefer allocator.destroy(self);

        const dir_copy = try allocator.dupe(u8, cfg.dir_path);
        errdefer allocator.free(dir_copy);

        const salt_copy = try allocator.dupe(u8, identity_in.model_salt);
        errdefer allocator.free(salt_copy);

        var id = identity_in;
        id.model_salt = salt_copy;
        const fp = id.fingerprintHash();

        const max_gb_clamped = @max(0.0, cfg.max_disk_gb);
        const max_bytes: u64 = @intFromFloat(@round(max_gb_clamped * 1024.0 * 1024.0 * 1024.0));

        self.* = .{
            .allocator = allocator,
            .dir_path = dir_copy,
            .max_bytes = max_bytes,
            .min_tokens = @max(@as(usize, 1), cfg.min_tokens),
            .residency_policy = resolveDiskResidencyPolicy(cfg.residency_policy),
            .identity = id,
            .identity_salt_buf = salt_copy,
            .fingerprint = fp,
            .entries = std.ArrayList(DiskEntry).init(allocator),
        };
        errdefer self.entries.deinit();

        try self.scanDirectoryLocked();

        if (cfg.spawn_writer_thread) {
            self.writer_thread = try std.Thread.spawn(.{}, writerLoop, .{self});
        }
        return self;
    }

    pub fn deinit(self: *NvmePrefixCache) void {
        if (self.writer_thread) |th| {
            {
                self.q_mu.lock();
                self.q_stop = true;
                self.q_cond.broadcast();
                self.q_mu.unlock();
            }
            th.join();
            self.writer_thread = null;
        }
        // Drain any remaining items if writer wasn't spawned
        self.q_mu.lock();
        while (self.q_count > 0) {
            if (self.q_items[self.q_head]) |item| {
                self.freePendingSave(item);
                self.q_items[self.q_head] = null;
            }
            self.q_head = (self.q_head + 1) % MAX_PENDING_WRITES;
            self.q_count -= 1;
        }
        self.q_mu.unlock();

        self.mu.lock();
        self.clearEntriesLocked();
        self.entries.deinit();
        self.mu.unlock();

        self.allocator.free(self.identity_salt_buf);
        self.allocator.free(self.dir_path);
        self.allocator.destroy(self);
    }

    fn freePendingSave(self: *NvmePrefixCache, item: PendingSave) void {
        self.allocator.free(item.tokens);
        self.allocator.free(item.payload);
        self.allocator.free(item.salt_copy);
    }

    fn clearEntriesLocked(self: *NvmePrefixCache) void {
        for (self.entries.items) |e| {
            self.allocator.free(e.file_name);
            self.allocator.free(e.tokens);
        }
        self.entries.clearRetainingCapacity();
        self.total_disk_bytes = 0;
    }

    fn nextClockLocked(self: *NvmePrefixCache) i64 {
        const now_ns: i64 = @truncate(std.time.nanoTimestamp());
        if (now_ns > self.access_clock) {
            self.access_clock = now_ns;
        } else {
            self.access_clock += 1;
        }
        return self.access_clock;
    }

    /// Update active model identity (e.g. after MoE precision hotswap NVFP4 <-> Q3_32).
    /// Flushes in-flight writes first, then re-indexes only checkpoints matching the new fingerprint!
    pub fn updateIdentity(self: *NvmePrefixCache, new_id_in: ModelIdentity) !void {
        self.flushPending();
        const salt_copy = try self.allocator.dupe(u8, new_id_in.model_salt);
        errdefer self.allocator.free(salt_copy);

        self.mu.lock();
        defer self.mu.unlock();
        self.allocator.free(self.identity_salt_buf);
        self.identity_salt_buf = salt_copy;
        self.identity = new_id_in;
        self.identity.model_salt = salt_copy;
        self.fingerprint = self.identity.fingerprintHash();
        self.clearEntriesLocked();
        try self.scanDirectoryLocked();
    }

    /// Wait until all queued async writes have completed and hit disk.
    pub fn flushPending(self: *NvmePrefixCache) void {
        self.q_mu.lock();
        defer self.q_mu.unlock();
        while (self.q_count > 0 or self.q_in_flight) {
            self.q_done_cond.wait(&self.q_mu);
        }
    }

    fn scanDirectoryLocked(self: *NvmePrefixCache) !void {
        const dir_fd = try openSecureCacheDir(self.dir_path, false);
        var dir = std.fs.Dir{ .fd = dir_fd };
        defer dir.close();

        var it = dir.iterate();
        while (try it.next()) |entry| {
            if (entry.kind != .file and entry.kind != .unknown) continue;
            // Clean up any orphaned `.tmp` files from an earlier hard crash
            if (std.mem.endsWith(u8, entry.name, ".tmp")) {
                dir.deleteFile(entry.name) catch {};
                continue;
            }
            if (!std.mem.endsWith(u8, entry.name, FILE_EXT)) continue;

            var file = openRegularFileInDir(dir_fd, entry.name) catch continue;
            defer file.close();
            const st = file.stat() catch continue;
            if (st.size < HEADER_SIZE) {
                self.corrupt_rejects += 1;
                continue;
            }

            var hdr_raw: [HEADER_SIZE]u8 = undefined;
            const n_hdr = file.readAll(&hdr_raw) catch continue;
            if (n_hdr != HEADER_SIZE) {
                self.corrupt_rejects += 1;
                continue;
            }

            const hdr = CheckpointHeader.deserializeAndVerify(&hdr_raw) catch {
                self.corrupt_rejects += 1;
                continue;
            };
            if (!hdr.matchesIdentity(&self.identity, &self.fingerprint)) {
                self.fingerprint_rejects += 1;
                continue;
            }
            const expected_size = hdr.payload_offset + hdr.payload_bytes;
            if (st.size < expected_size) {
                self.corrupt_rejects += 1;
                continue;
            }
            // Cap token array sanity (<= 16M tokens)
            if (hdr.n_tokens > 16 * 1024 * 1024) {
                self.corrupt_rejects += 1;
                continue;
            }

            const n_tok: usize = @intCast(hdr.n_tokens);
            const tok_buf = self.allocator.alloc(i32, n_tok) catch continue;
            var keep_toks = false;
            defer if (!keep_toks) self.allocator.free(tok_buf);

            const tok_bytes = self.allocator.alloc(u8, n_tok * 4) catch continue;
            defer self.allocator.free(tok_bytes);

            const n_tb = file.readAll(tok_bytes) catch continue;
            if (n_tb != tok_bytes.len) {
                self.corrupt_rejects += 1;
                continue;
            }
            for (0..n_tok) |k| {
                tok_buf[k] = std.mem.readInt(i32, tok_bytes[k * 4 ..][0..4], .little);
            }
            const calc_tb3 = hashTokensBlake3(tok_buf);
            if (!std.mem.eql(u8, &calc_tb3, &hdr.tokens_blake3)) {
                self.corrupt_rejects += 1;
                continue;
            }

            const name_dup = self.allocator.dupe(u8, entry.name) catch continue;
            var keep_name = false;
            defer if (!keep_name) self.allocator.free(name_dup);

            const acc_ts: i64 = if (hdr.last_access_unix_ns > 0) hdr.last_access_unix_ns else @truncate(st.mtime);
            if (acc_ts > self.access_clock) self.access_clock = acc_ts;

            self.entries.append(.{
                .file_name = name_dup,
                .tokens = tok_buf,
                .last_tok = tok_buf[tok_buf.len - 1],
                .mid_tok = tok_buf[tok_buf.len >> 1],
                .exact_tok_xxh64 = hashTokensXxh64(tok_buf),
                .tokens_blake3 = hdr.tokens_blake3,
                .vision_hash = hdr.vision_hash,
                .header_flags = hdr.flags,
                .yarn_tier = hdr.yarn_tier,
                .loop_passes = hdr.loop_passes,
                .loop_cd_key = hdr.loop_cd_key,
                .file_bytes = st.size,
                .payload_offset = hdr.payload_offset,
                .payload_bytes = hdr.payload_bytes,
                .payload_blake3 = hdr.payload_blake3,
                .payload_xxh64 = hdr.payload_xxh64,
                .last_access_ns = acc_ts,
            }) catch continue;
            keep_toks = true;
            keep_name = true;
            self.total_disk_bytes += st.size;
        }

        self.evictLruLocked(null);
    }

    fn diskEntryScore(e: DiskEntry) f64 {
        if (e.hit_count == 0) return 0.0;
        const tok_w = std.math.log2(@as(f64, @floatFromInt(1 + e.tokens.len)));
        return @as(f64, @floatFromInt(e.hit_count)) * tok_w;
    }

    fn evictLruLocked(self: *NvmePrefixCache, protect_name: ?[]const u8) void {
        if (self.max_bytes == 0) return;
        const dir_fd = openSecureCacheDir(self.dir_path, false) catch return;
        var dir = std.fs.Dir{ .fd = dir_fd };
        defer dir.close();

        while (self.total_disk_bytes > self.max_bytes and self.entries.items.len > 0) {
            var lru_idx: ?usize = null;
            var oldest_ts: i64 = std.math.maxInt(i64);
            var best_idx: ?usize = null;
            var best_score: f64 = std.math.inf(f64);
            var best_ts: i64 = std.math.maxInt(i64);

            for (self.entries.items, 0..) |e, idx| {
                if (protect_name) |pn| {
                    if (std.mem.eql(u8, e.file_name, pn)) continue;
                }
                if (e.last_access_ns < oldest_ts) {
                    oldest_ts = e.last_access_ns;
                    lru_idx = idx;
                }
                if (self.residency_policy == .freq_value) {
                    const sc = diskEntryScore(e);
                    if (best_idx == null or sc < best_score or (sc == best_score and e.last_access_ns < best_ts)) {
                        best_score = sc;
                        best_ts = e.last_access_ns;
                        best_idx = idx;
                    }
                }
            }
            const victim_idx = if (self.residency_policy == .freq_value) best_idx else lru_idx;
            const vi = victim_idx orelse break;
            if (self.residency_policy == .freq_value and lru_idx != null and vi != lru_idx.?) {
                self.score_guided_evictions += 1;
            }
            const old = self.entries.orderedRemove(vi);
            dir.deleteFile(old.file_name) catch {};
            self.total_disk_bytes -|= old.file_bytes;
            self.allocator.free(old.file_name);
            self.allocator.free(old.tokens);
        }
    }

    pub fn hasKeyVis(
        self: *NvmePrefixCache,
        tokens: []const i32,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        vis_spans: []const vision.ImageSpanHash,
    ) bool {
        if (tokens.len == 0) return false;
        const vh = vision.computeVisionPrefixHash(vis_spans, tokens.len) orelse return false;
        const last_tok = tokens[tokens.len - 1];
        const mid_tok = tokens[tokens.len >> 1];
        var query_xxh64: ?u64 = null;
        self.mu.lock();
        defer self.mu.unlock();
        for (self.entries.items) |e| {
            if (e.yarn_tier != yarn_tier or
                e.loop_passes != loop_passes or
                e.loop_cd_key != loop_cd_key or
                e.tokens.len != tokens.len or
                e.last_tok != last_tok or
                e.mid_tok != mid_tok) continue;
            if (!std.mem.eql(u8, &e.vision_hash, &vh)) continue;
            if (query_xxh64 == null) query_xxh64 = hashTokensXxh64(tokens);
            if (e.exact_tok_xxh64 != query_xxh64.?) continue;
            if (std.mem.eql(i32, e.tokens, tokens)) return true;
        }
        return false;
    }

    pub fn hasStrictPrefixVis(
        self: *NvmePrefixCache,
        tokens: []const i32,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        vis_spans: []const vision.ImageSpanHash,
    ) bool {
        if (tokens.len < 2) return false;
        self.mu.lock();
        defer self.mu.unlock();
        for (self.entries.items) |e| {
            if (e.yarn_tier != yarn_tier or e.loop_passes != loop_passes or e.loop_cd_key != loop_cd_key) continue;
            const klen = e.tokens.len;
            if (klen == 0 or klen >= tokens.len) continue;
            if (tokens[klen - 1] != e.last_tok or tokens[klen >> 1] != e.mid_tok) continue;
            const vh = vision.computeVisionPrefixHash(vis_spans, klen) orelse continue;
            if (!std.mem.eql(u8, &e.vision_hash, &vh)) continue;
            if (std.mem.eql(i32, tokens[0..klen], e.tokens)) return true;
        }
        return false;
    }

    /// Find & load the longest stored prefix matching `tokens`.
    /// When `allow_exact == true`, matches `klen <= tokens.len` (exact OR longest prefix).
    /// When `allow_exact == false`, matches `klen < tokens.len` (leaves >=1 tail token to prefill logits).
    /// Strictly verifies header CRC64, model fingerprint, KV dtype, QSA, tokens BLAKE3, and payload BLAKE3+XXH64!
    pub fn findAndLoadLongestPrefixVis(
        self: *NvmePrefixCache,
        tokens: []const i32,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        vis_spans: []const vision.ImageSpanHash,
        allow_exact: bool,
        min_len_gt: usize,
    ) ?DiskHit {
        if (tokens.len == 0 or (!allow_exact and tokens.len < 2)) return null;

        const t0 = std.time.nanoTimestamp();
        var query_xxh64: ?u64 = null;

        // Loop in case a matched file turns out corrupted on disk (auto-evicts corrupt entry & retries next best!)
        while (true) {
            var cand_name: ?[]u8 = null;
            var cand_n_tok: usize = 0;
            var cand_expected_tb3: [32]u8 = undefined;
            var cand_expected_vh: [32]u8 = undefined;
            var id_snap: ModelIdentity = undefined;
            var fp_snap: [32]u8 = undefined;

            {
                self.mu.lock();
                defer self.mu.unlock();

                var best_idx: ?usize = null;
                var best_len: usize = min_len_gt;
                for (self.entries.items, 0..) |e, idx| {
                    if (e.yarn_tier != yarn_tier or e.loop_passes != loop_passes or e.loop_cd_key != loop_cd_key) continue;
                    const klen = e.tokens.len;
                    if (allow_exact) {
                        if (klen > tokens.len) continue;
                    } else {
                        if (klen >= tokens.len) continue;
                    }
                    if (klen == 0 or klen <= best_len) continue;
                    if (tokens[klen - 1] != e.last_tok or tokens[klen >> 1] != e.mid_tok) continue;
                    const vh = vision.computeVisionPrefixHash(vis_spans, klen) orelse continue;
                    if (!std.mem.eql(u8, &e.vision_hash, &vh)) continue;
                    if (klen == tokens.len) {
                        if (query_xxh64 == null) query_xxh64 = hashTokensXxh64(tokens);
                        if (e.exact_tok_xxh64 != query_xxh64.?) continue;
                    }
                    if (std.mem.eql(i32, tokens[0..klen], e.tokens)) {
                        best_idx = idx;
                        best_len = klen;
                    }
                }
                const bi = best_idx orelse return null;
                self.entries.items[bi].last_access_ns = self.nextClockLocked();
                self.entries.items[bi].hit_count +%= 1;
                cand_name = self.allocator.dupe(u8, self.entries.items[bi].file_name) catch return null;
                cand_n_tok = self.entries.items[bi].tokens.len;
                cand_expected_tb3 = self.entries.items[bi].tokens_blake3;
                cand_expected_vh = self.entries.items[bi].vision_hash;
                id_snap = self.identity;
                fp_snap = self.fingerprint;
            }

            const fname = cand_name.?;
            defer self.allocator.free(fname);

            if (self.readAndVerifyFile(fname, &id_snap, &fp_snap, cand_n_tok, &cand_expected_tb3, &cand_expected_vh, yarn_tier, loop_passes, loop_cd_key)) |verified| {
                const elapsed_ms = @as(f64, @floatFromInt(std.time.nanoTimestamp() - t0)) / 1_000_000.0;
                self.mu.lock();
                self.hits += 1;
                self.bytes_loaded += verified.payload.len;
                self.last_restore_ms = elapsed_ms;
                self.mu.unlock();
                return .{
                    .n_tokens = cand_n_tok,
                    .payload = verified.payload,
                    .restore_ms = elapsed_ms,
                    .header_flags = verified.header_flags,
                };
            } else |err| {
                // Corrupt or mismatched file: purge from catalog & retry next-best prefix!
                self.mu.lock();
                if (err == error.FingerprintMismatch) {
                    self.fingerprint_rejects += 1;
                } else {
                    self.corrupt_rejects += 1;
                }
                for (self.entries.items, 0..) |e, idx| {
                    if (std.mem.eql(u8, e.file_name, fname)) {
                        const bad = self.entries.orderedRemove(idx);
                        self.total_disk_bytes -|= bad.file_bytes;
                        self.allocator.free(bad.file_name);
                        self.allocator.free(bad.tokens);
                        break;
                    }
                }
                self.mu.unlock();
            }
        }
    }

    pub fn findAndLoadLongestPrefix(
        self: *NvmePrefixCache,
        tokens: []const i32,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        allow_exact: bool,
    ) ?DiskHit {
        return self.findAndLoadLongestPrefixVis(tokens, yarn_tier, loop_passes, loop_cd_key, &.{}, allow_exact, 0);
    }

    const VerifiedPayload = struct {
        payload: []align(PAGE_ALIGN) u8,
        header_flags: u32,
    };

    fn readAndVerifyFile(
        self: *NvmePrefixCache,
        file_name: []const u8,
        id: *const ModelIdentity,
        expected_fp: *const [32]u8,
        expected_n_tokens: usize,
        expected_tb3: *const [32]u8,
        expected_vh: *const [32]u8,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
    ) !VerifiedPayload {
        const dir_fd = try openSecureCacheDir(self.dir_path, false);
        defer std.posix.close(dir_fd);
        var file = try openRegularFileInDir(dir_fd, file_name);
        defer file.close();

        var hdr_raw: [HEADER_SIZE]u8 = undefined;
        if ((try file.readAll(&hdr_raw)) != HEADER_SIZE) return error.TruncatedHeader;

        const hdr = try CheckpointHeader.deserializeAndVerify(&hdr_raw);
        if (!hdr.matchesIdentity(id, expected_fp)) return error.FingerprintMismatch;
        if (hdr.n_tokens != expected_n_tokens) return error.TokenCountMismatch;
        if (hdr.yarn_tier != yarn_tier or hdr.loop_passes != loop_passes or hdr.loop_cd_key != loop_cd_key) return error.MetadataMismatch;
        if (!std.mem.eql(u8, &hdr.tokens_blake3, expected_tb3)) return error.TokensDigestMismatch;
        if (!std.mem.eql(u8, &hdr.vision_hash, expected_vh)) return error.VisionHashMismatch;

        const payload_len: usize = @intCast(hdr.payload_bytes);
        const payload_buf = try self.allocator.alignedAlloc(u8, PAGE_ALIGN, payload_len);
        errdefer self.allocator.free(payload_buf);

        try file.seekTo(hdr.payload_offset);
        const n_read = try file.readAll(payload_buf);
        if (n_read != payload_len) return error.TruncatedPayload;

        const digests = hashPayloadDigests(payload_buf);
        if (digests.xxh64 != hdr.payload_xxh64 or !std.mem.eql(u8, &digests.blake3, &hdr.payload_blake3)) {
            return error.PayloadChecksumMismatch;
        }
        if ((hdr.flags & HEADER_FLAG_COMPRESSED_NTLK) != 0 and !isNtlkPayload(payload_buf)) {
            return error.InvalidCompressedPayload;
        }
        return .{
            .payload = payload_buf,
            .header_flags = hdr.flags,
        };
    }

    pub const DirectVerifiedPayload = struct {
        payload: []align(PAGE_ALIGN) u8,
        header_flags: u32,
        read_mode: DirectReadMode,
    };

    /// Reads and cryptographically verifies an `.ntrpck` checkpoint using `O_DIRECT`
    /// (with `PAGE_ALIGN` buffers) or `POSIX_FADV_DONTNEED` / `F_NOCACHE` fallback to
    /// prevent unified-RAM page-cache double-buffering. Strictly fail-closed on header
    /// CRC-64, model fingerprint, tokens BLAKE3, payload BLAKE3-256 + XXH64, and NTLK magic.
    pub fn readAndVerifyFileDirect(
        self: *NvmePrefixCache,
        file_name: []const u8,
        id: *const ModelIdentity,
        expected_fp: *const [32]u8,
        expected_n_tokens: usize,
        expected_tb3: *const [32]u8,
        expected_vh: *const [32]u8,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        prefer_o_direct: bool,
    ) !DirectVerifiedPayload {
        const dir_fd = try openSecureCacheDir(self.dir_path, false);
        defer std.posix.close(dir_fd);

        // 0. Stat regular file BEFORE any payload allocation to bound untrusted header sizes
        const file_size: u64 = blk_st: {
            var sf = try openRegularFileInDir(dir_fd, file_name);
            defer sf.close();
            const st = try std.posix.fstat(sf.handle);
            if (st.size < HEADER_SIZE) return error.TruncatedHeader;
            break :blk_st @intCast(st.size);
        };

        // 1. Read 4096-byte page-aligned header using direct / no-double-buffer path
        const hdr_read = try readRangeDirectNoDoubleBuffer(
            self.allocator,
            dir_fd,
            file_name,
            0,
            HEADER_SIZE,
            prefer_o_direct,
        );
        defer self.allocator.free(hdr_read.buf);
        if (hdr_read.buf.len != HEADER_SIZE) return error.TruncatedHeader;

        const hdr = try CheckpointHeader.deserializeAndVerify(hdr_read.buf[0..HEADER_SIZE]);
        if (!hdr.matchesIdentity(id, expected_fp)) return error.FingerprintMismatch;
        if (hdr.n_tokens != expected_n_tokens) return error.TokenCountMismatch;
        if (hdr.yarn_tier != yarn_tier or hdr.loop_passes != loop_passes or hdr.loop_cd_key != loop_cd_key) return error.MetadataMismatch;
        if (!std.mem.eql(u8, &hdr.tokens_blake3, expected_tb3)) return error.TokensDigestMismatch;
        if (!std.mem.eql(u8, &hdr.vision_hash, expected_vh)) return error.VisionHashMismatch;

        // Fail closed before allocating if header payload bounds exceed quota or actual file size
        const max_bytes_cap: u64 = if (self.max_bytes > 0) self.max_bytes else MAX_DIRECT_PAYLOAD_BYTES;
        if (hdr.payload_bytes > max_bytes_cap) return error.PayloadTooLarge;
        const payload_end = std.math.add(u64, hdr.payload_offset, hdr.payload_bytes) catch return error.TruncatedPayload;
        if (payload_end > file_size) return error.TruncatedPayload;

        // 2. Read payload directly from `payload_offset` (guaranteed 4096B aligned)
        const payload_len: usize = @intCast(hdr.payload_bytes);
        const pay_read = try readRangeDirectNoDoubleBuffer(
            self.allocator,
            dir_fd,
            file_name,
            hdr.payload_offset,
            payload_len,
            prefer_o_direct,
        );
        errdefer self.allocator.free(pay_read.buf);

        const digests = hashPayloadDigests(pay_read.buf);
        if (digests.xxh64 != hdr.payload_xxh64 or !std.mem.eql(u8, &digests.blake3, &hdr.payload_blake3)) {
            return error.PayloadChecksumMismatch;
        }
        if ((hdr.flags & HEADER_FLAG_COMPRESSED_NTLK) != 0 and !isNtlkPayload(pay_read.buf)) {
            return error.InvalidCompressedPayload;
        }

        return .{
            .payload = pay_read.buf,
            .header_flags = hdr.flags,
            .read_mode = pay_read.mode,
        };
    }

    const CatalogMatch = struct {
        file_name: []u8,
        tokens: []i32,
        n_tokens: usize,
        tokens_blake3: [32]u8,
        vision_hash: [32]u8,
        header_flags: u32,
        payload_bytes: u64,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        identity: ModelIdentity,
        salt_copy: []u8,
        fingerprint: [32]u8,

        fn deinit(self: *CatalogMatch, allocator: std.mem.Allocator) void {
            allocator.free(self.file_name);
            allocator.free(self.tokens);
            allocator.free(self.salt_copy);
        }
    };

    /// Non-blocking metadata-only catalog lookup for the longest prefix matching `tokens`.
    /// Performs zero disk I/O so VoI prefetch gating can run directly on HTTP/scheduler threads.
    fn lookupLongestCatalogEntryVis(
        self: *NvmePrefixCache,
        tokens: []const i32,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        vis_spans: []const vision.ImageSpanHash,
        allow_exact: bool,
        min_len_gt: usize,
    ) ?CatalogMatch {
        if (tokens.len == 0 or (!allow_exact and tokens.len < 2)) return null;
        var query_xxh64: ?u64 = null;

        self.mu.lock();
        defer self.mu.unlock();

        var best_idx: ?usize = null;
        var best_len: usize = min_len_gt;
        for (self.entries.items, 0..) |e, idx| {
            if (e.yarn_tier != yarn_tier or e.loop_passes != loop_passes or e.loop_cd_key != loop_cd_key) continue;
            const klen = e.tokens.len;
            if (allow_exact) {
                if (klen > tokens.len) continue;
            } else {
                if (klen >= tokens.len) continue;
            }
            if (klen == 0 or klen <= best_len) continue;
            if (tokens[klen - 1] != e.last_tok or tokens[klen >> 1] != e.mid_tok) continue;
            const vh = vision.computeVisionPrefixHash(vis_spans, klen) orelse continue;
            if (!std.mem.eql(u8, &e.vision_hash, &vh)) continue;
            if (klen == tokens.len) {
                if (query_xxh64 == null) query_xxh64 = hashTokensXxh64(tokens);
                if (e.exact_tok_xxh64 != query_xxh64.?) continue;
            }
            if (std.mem.eql(i32, tokens[0..klen], e.tokens)) {
                best_idx = idx;
                best_len = klen;
            }
        }
        const bi = best_idx orelse return null;
        const ent = self.entries.items[bi];

        const fname = self.allocator.dupe(u8, ent.file_name) catch return null;
        const toks_copy = self.allocator.dupe(i32, ent.tokens) catch {
            self.allocator.free(fname);
            return null;
        };
        const salt_copy = self.allocator.dupe(u8, self.identity_salt_buf) catch {
            self.allocator.free(fname);
            self.allocator.free(toks_copy);
            return null;
        };
        var id_copy = self.identity;
        id_copy.model_salt = salt_copy;

        return .{
            .file_name = fname,
            .tokens = toks_copy,
            .n_tokens = ent.tokens.len,
            .tokens_blake3 = ent.tokens_blake3,
            .vision_hash = ent.vision_hash,
            .header_flags = ent.header_flags,
            .payload_bytes = ent.payload_bytes,
            .yarn_tier = yarn_tier,
            .loop_passes = loop_passes,
            .loop_cd_key = loop_cd_key,
            .identity = id_copy,
            .salt_copy = salt_copy,
            .fingerprint = self.fingerprint,
        };
    }

    /// Non-blocking metadata-only longest catalog prefix length query (zero disk I/O, zero alloc).
    /// Used before consuming staged prefetches so a shorter staged entry never shadows a longer
    /// on-disk `.ntrpck` checkpoint.
    pub fn longestCatalogPrefixLenVis(
        self: *NvmePrefixCache,
        tokens: []const i32,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        vis_spans: []const vision.ImageSpanHash,
        allow_exact: bool,
        min_len_gt: usize,
    ) usize {
        if (tokens.len == 0 or (!allow_exact and tokens.len < 2)) return 0;
        var query_xxh64: ?u64 = null;

        self.mu.lock();
        defer self.mu.unlock();

        var best_len: usize = min_len_gt;
        var found = false;
        for (self.entries.items) |e| {
            if (e.yarn_tier != yarn_tier or e.loop_passes != loop_passes or e.loop_cd_key != loop_cd_key) continue;
            const klen = e.tokens.len;
            if (allow_exact) {
                if (klen > tokens.len) continue;
            } else {
                if (klen >= tokens.len) continue;
            }
            if (klen == 0 or klen <= best_len) continue;
            if (tokens[klen - 1] != e.last_tok or tokens[klen >> 1] != e.mid_tok) continue;
            const vh = vision.computeVisionPrefixHash(vis_spans, klen) orelse continue;
            if (!std.mem.eql(u8, &e.vision_hash, &vh)) continue;
            if (klen == tokens.len) {
                if (query_xxh64 == null) query_xxh64 = hashTokensXxh64(tokens);
                if (e.exact_tok_xxh64 != query_xxh64.?) continue;
            }
            if (std.mem.eql(i32, tokens[0..klen], e.tokens)) {
                best_len = klen;
                found = true;
            }
        }
        return if (found) best_len else 0;
    }

    fn purgeCorruptEntryByName(self: *NvmePrefixCache, file_name: []const u8, is_fingerprint: bool) void {
        self.mu.lock();
        defer self.mu.unlock();
        if (is_fingerprint) {
            self.fingerprint_rejects += 1;
        } else {
            self.corrupt_rejects += 1;
        }
        for (self.entries.items, 0..) |e, idx| {
            if (std.mem.eql(u8, e.file_name, file_name)) {
                const bad = self.entries.orderedRemove(idx);
                self.total_disk_bytes -|= bad.file_bytes;
                self.allocator.free(bad.file_name);
                self.allocator.free(bad.tokens);
                break;
            }
        }
    }

    fn makeFileName(
        allocator: std.mem.Allocator,
        tokens_b3: *const [32]u8,
        vision_hash: *const [32]u8,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        n_tokens: usize,
    ) ![]u8 {
        var h = std.crypto.hash.Blake3.init(.{});
        h.update(tokens_b3);
        h.update(vision_hash);
        var meta: [5]u8 = undefined;
        std.mem.writeInt(u16, meta[0..2], yarn_tier, .little);
        meta[2] = loop_passes;
        std.mem.writeInt(u16, meta[3..5], loop_cd_key, .little);
        h.update(&meta);
        var key: [16]u8 = undefined;
        h.final(&key);
        const hex = std.fmt.bytesToHex(key[0..8], .lower);
        return std.fmt.allocPrint(allocator, "pck_{s}_{d}{s}", .{ hex, n_tokens, FILE_EXT });
    }

    fn writeCheckpointToDisk(
        self: *NvmePrefixCache,
        tokens: []const i32,
        payload: []const u8,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        vision_hash: [32]u8,
        has_vision: bool,
        id: *const ModelIdentity,
        fp: *const [32]u8,
    ) !bool {
        if (tokens.len < self.min_tokens or payload.len == 0) return false;

        const tok_bytes_u64: u64 = @as(u64, tokens.len) * 4;
        const payload_off: u64 = alignPage(HEADER_SIZE + tok_bytes_u64);
        const total_file_bytes: u64 = payload_off + @as(u64, payload.len);
        if (self.max_bytes > 0 and total_file_bytes > self.max_bytes) {
            return false; // Single checkpoint exceeds total disk quota
        }

        const tokens_b3 = hashTokensBlake3(tokens);
        const digests = hashPayloadDigests(payload);
        const now_ns: i64 = @truncate(std.time.nanoTimestamp());

        const final_name = try makeFileName(self.allocator, &tokens_b3, &vision_hash, yarn_tier, loop_passes, loop_cd_key, tokens.len);
        errdefer self.allocator.free(final_name);

        const seq = blk: {
            self.mu.lock();
            defer self.mu.unlock();
            const s = self.tmp_seq;
            self.tmp_seq += 1;
            break :blk s;
        };
        const tmp_name = try std.fmt.allocPrint(self.allocator, "{s}.{d}.tmp", .{ final_name, seq });
        defer self.allocator.free(tmp_name);

        var hdr_flags = id.headerFlags(has_vision);
        if (isNtlkPayload(payload)) {
            hdr_flags |= HEADER_FLAG_COMPRESSED_NTLK;
        }
        var hdr = CheckpointHeader{
            .magic = MAGIC,
            .version = FORMAT_VERSION,
            .flags = hdr_flags,
            .model_fingerprint_hash = fp.*,
            .kv_dtype = @intFromEnum(id.kv_dtype),
            .has_qsa = @intFromBool(id.has_qsa),
            .n_layers = id.n_layers,
            .n_gdn = id.n_gdn,
            .n_qsa = id.n_qsa,
            .n_full = id.n_full,
            .yarn_tier = yarn_tier,
            .loop_passes = loop_passes,
            .loop_cd_key = loop_cd_key,
            .n_tokens = tokens.len,
            .tokens_bytes = tok_bytes_u64,
            .payload_offset = payload_off,
            .payload_bytes = payload.len,
            .created_unix_ns = now_ns,
            .last_access_unix_ns = now_ns,
            .vision_hash = vision_hash,
            .tokens_blake3 = tokens_b3,
            .payload_blake3 = digests.blake3,
            .payload_xxh64 = digests.xxh64,
        };
        var hdr_raw: [HEADER_SIZE]u8 = undefined;
        hdr.serialize(&hdr_raw);

        // Prepare padded token block
        const tok_region_len: usize = @intCast(payload_off - HEADER_SIZE);
        const tok_region = try self.allocator.alignedAlloc(u8, PAGE_ALIGN, tok_region_len);
        defer self.allocator.free(tok_region);
        for (tokens, 0..) |t, k| {
            std.mem.writeInt(i32, tok_region[k * 4 ..][0..4], t, .little);
        }
        if (tok_region_len > tokens.len * 4) {
            @memset(tok_region[tokens.len * 4 ..], 0);
        }

        // Atomic write: open verified dir (O_NOFOLLOW/uid/mode) -> create .tmp with
        // O_CREAT|O_EXCL|O_NOFOLLOW 0o600 -> write header + tokens + payload -> fsync -> atomic renameat!
        const dir_fd = try openSecureCacheDir(self.dir_path, false);
        defer std.posix.close(dir_fd);
        {
            var tmp_flags: std.posix.O = .{
                .ACCMODE = .RDWR,
                .CREAT = true,
                .EXCL = true,
            };
            if (@hasField(std.posix.O, "NOFOLLOW")) tmp_flags.NOFOLLOW = true;
            if (@hasField(std.posix.O, "CLOEXEC")) tmp_flags.CLOEXEC = true;

            const tmp_fd = try std.posix.openat(dir_fd, tmp_name, tmp_flags, 0o600);
            var tmp_file = std.fs.File{ .handle = tmp_fd };
            errdefer {
                tmp_file.close();
                std.posix.unlinkat(dir_fd, tmp_name, 0) catch {};
            }
            try tmp_file.writeAll(&hdr_raw);
            try tmp_file.writeAll(tok_region);
            try tmp_file.writeAll(payload);
            try tmp_file.sync();
            tmp_file.close();
        }
        try std.posix.renameat(dir_fd, tmp_name, dir_fd, final_name);

        const toks_copy = try self.allocator.dupe(i32, tokens);
        errdefer self.allocator.free(toks_copy);

        self.mu.lock();
        defer self.mu.unlock();

        // Only register into live catalog if model fingerprint hasn't changed concurrently
        if (!std.mem.eql(u8, &self.fingerprint, fp)) {
            self.allocator.free(final_name);
            self.allocator.free(toks_copy);
            return false;
        }

        // Replace existing entry with same filename if overwritten
        for (self.entries.items, 0..) |e, idx| {
            if (std.mem.eql(u8, e.file_name, final_name)) {
                const old = self.entries.orderedRemove(idx);
                self.total_disk_bytes -|= old.file_bytes;
                self.allocator.free(old.file_name);
                self.allocator.free(old.tokens);
                break;
            }
        }

        const acc_ts = self.nextClockLocked();
        try self.entries.append(.{
            .file_name = final_name,
            .tokens = toks_copy,
            .last_tok = toks_copy[toks_copy.len - 1],
            .mid_tok = toks_copy[toks_copy.len >> 1],
            .exact_tok_xxh64 = hashTokensXxh64(toks_copy),
            .tokens_blake3 = tokens_b3,
            .vision_hash = vision_hash,
            .header_flags = hdr.flags,
            .yarn_tier = yarn_tier,
            .loop_passes = loop_passes,
            .loop_cd_key = loop_cd_key,
            .file_bytes = total_file_bytes,
            .payload_offset = payload_off,
            .payload_bytes = payload.len,
            .payload_blake3 = digests.blake3,
            .payload_xxh64 = digests.xxh64,
            .last_access_ns = acc_ts,
        });
        self.total_disk_bytes += total_file_bytes;
        self.saves += 1;
        self.bytes_saved += total_file_bytes;

        self.evictLruLocked(final_name);
        return true;
    }

    /// Synchronous atomic save (ideal for tests and flush paths).
    pub fn saveSyncVis(
        self: *NvmePrefixCache,
        tokens: []const i32,
        payload: []const u8,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        vis_spans: []const vision.ImageSpanHash,
    ) !bool {
        if (tokens.len < self.min_tokens or payload.len == 0) return false;
        const vh = vision.computeVisionPrefixHash(vis_spans, tokens.len) orelse return false;
        self.mu.lock();
        const id = self.identity;
        const fp = self.fingerprint;
        self.mu.unlock();
        return self.writeCheckpointToDisk(tokens, payload, yarn_tier, loop_passes, loop_cd_key, vh, vis_spans.len > 0, &id, &fp);
    }

    pub fn saveSync(
        self: *NvmePrefixCache,
        tokens: []const i32,
        payload: []const u8,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
    ) !bool {
        return self.saveSyncVis(tokens, payload, yarn_tier, loop_passes, loop_cd_key, &.{});
    }

    /// Check if background queue currently has room for another async checkpoint save.
    pub fn canEnqueueAsync(self: *NvmePrefixCache, n_tokens: usize, payload_bytes: u64) bool {
        if (n_tokens < self.min_tokens or payload_bytes == 0) return false;
        const total_est = alignPage(HEADER_SIZE + @as(u64, n_tokens) * 4) + payload_bytes;
        if (self.max_bytes > 0 and total_est > self.max_bytes) return false;
        self.q_mu.lock();
        defer self.q_mu.unlock();
        return !self.q_stop and self.q_count < MAX_PENDING_WRITES;
    }

    /// Non-blocking async save: takes ownership of page-aligned `owned_payload` on success (returns true).
    /// On false return (queue full, below threshold, or OOM), caller retains ownership of `owned_payload`!
    pub fn enqueueAsyncSaveOwnedVis(
        self: *NvmePrefixCache,
        tokens: []const i32,
        owned_payload: []align(PAGE_ALIGN) u8,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        vis_spans: []const vision.ImageSpanHash,
    ) bool {
        if (tokens.len < self.min_tokens or owned_payload.len == 0) return false;
        const total_est = alignPage(HEADER_SIZE + @as(u64, tokens.len) * 4) + @as(u64, owned_payload.len);
        if (self.max_bytes > 0 and total_est > self.max_bytes) return false;
        const vh = vision.computeVisionPrefixHash(vis_spans, tokens.len) orelse return false;

        // If background writer wasn't spawned, run inline and free buffer
        if (self.writer_thread == null) {
            self.mu.lock();
            const id = self.identity;
            const fp = self.fingerprint;
            self.mu.unlock();
            const ok = self.writeCheckpointToDisk(tokens, owned_payload, yarn_tier, loop_passes, loop_cd_key, vh, vis_spans.len > 0, &id, &fp) catch false;
            if (ok) self.allocator.free(owned_payload);
            return ok;
        }

        self.q_mu.lock();
        if (self.q_stop or self.q_count >= MAX_PENDING_WRITES) {
            self.q_mu.unlock();
            return false;
        }
        self.q_mu.unlock();

        const tok_copy = self.allocator.dupe(i32, tokens) catch return false;
        self.mu.lock();
        var id_copy = self.identity;
        const fp_copy = self.fingerprint;
        const salt_copy = self.allocator.dupe(u8, self.identity_salt_buf) catch {
            self.mu.unlock();
            self.allocator.free(tok_copy);
            return false;
        };
        self.mu.unlock();
        id_copy.model_salt = salt_copy;

        self.q_mu.lock();
        defer self.q_mu.unlock();
        if (self.q_stop or self.q_count >= MAX_PENDING_WRITES) {
            self.allocator.free(tok_copy);
            self.allocator.free(salt_copy);
            return false;
        }
        const tail = (self.q_head + self.q_count) % MAX_PENDING_WRITES;
        self.q_items[tail] = .{
            .tokens = tok_copy,
            .payload = owned_payload,
            .yarn_tier = yarn_tier,
            .loop_passes = loop_passes,
            .loop_cd_key = loop_cd_key,
            .vision_hash = vh,
            .has_vision = vis_spans.len > 0,
            .identity = id_copy,
            .fingerprint = fp_copy,
            .salt_copy = salt_copy,
        };
        self.q_count += 1;
        self.q_cond.signal();
        return true;
    }

    fn writerLoop(self: *NvmePrefixCache) void {
        while (true) {
            var job: ?PendingSave = null;
            {
                self.q_mu.lock();
                while (self.q_count == 0 and !self.q_stop) {
                    self.q_cond.wait(&self.q_mu);
                }
                if (self.q_count == 0 and self.q_stop) {
                    self.q_mu.unlock();
                    break;
                }
                job = self.q_items[self.q_head];
                self.q_items[self.q_head] = null;
                self.q_head = (self.q_head + 1) % MAX_PENDING_WRITES;
                self.q_count -= 1;
                self.q_in_flight = true;
                self.q_mu.unlock();
            }

            if (job) |item| {
                defer self.freePendingSave(item);
                _ = self.writeCheckpointToDisk(
                    item.tokens,
                    item.payload,
                    item.yarn_tier,
                    item.loop_passes,
                    item.loop_cd_key,
                    item.vision_hash,
                    item.has_vision,
                    &item.identity,
                    &item.fingerprint,
                ) catch |err| {
                    std.log.warn("[NVME-PREFIX-CACHE] Async checkpoint write failed: {s}", .{@errorName(err)});
                };
            }

            self.q_mu.lock();
            self.q_in_flight = false;
            if (self.q_count == 0) {
                self.q_done_cond.broadcast();
            }
            self.q_mu.unlock();
        }
    }

    pub fn stats(self: *NvmePrefixCache) DiskCacheStats {
        self.q_mu.lock();
        const pend = self.q_count + @as(usize, if (self.q_in_flight) 1 else 0);
        self.q_mu.unlock();

        self.mu.lock();
        defer self.mu.unlock();
        const mib_div: f64 = 1024.0 * 1024.0;
        const gib_div: f64 = 1024.0 * 1024.0 * 1024.0;
        return .{
            .enabled = true,
            .dir = self.dir_path,
            .entries = self.entries.items.len,
            .disk_bytes = self.total_disk_bytes,
            .disk_mb = @as(f64, @floatFromInt(self.total_disk_bytes)) / mib_div,
            .max_gb = @as(f64, @floatFromInt(self.max_bytes)) / gib_div,
            .hits = self.hits,
            .saves = self.saves,
            .bytes_saved = self.bytes_saved,
            .bytes_loaded = self.bytes_loaded,
            .last_restore_ms = self.last_restore_ms,
            .pending_writes = pend,
            .corrupt_rejects = self.corrupt_rejects,
            .fingerprint_rejects = self.fingerprint_rejects,
            .score_guided_evictions = self.score_guided_evictions,
        };
    }
};

// =============================================================================
// Hyper-Prefix: VoI-Gated Asynchronous Tool-Turn NVMe Prefetch Controller
// =============================================================================

pub const PrefetchTrigger = enum(u8) {
    tool_calls = 0,
    tool_use = 1,
    session_header = 2,
    normal_stop = 3,

    pub fn baseReturnProb(self: PrefetchTrigger) f64 {
        return switch (self) {
            .tool_calls, .tool_use => 0.90,
            .session_header => 0.95,
            .normal_stop => 0.15,
        };
    }
};

pub const HyperPrefixConfig = struct {
    /// Default OFF per repository default-OFF policy; opt-in via `NEUTR_HYPER_PREFIX_PREFETCH=1`.
    enabled: bool = false,
    /// Strict UMA/VMM headroom multiplier (`free_vmm >= 1.25 * raw_bytes`).
    min_vmm_headroom_ratio: f64 = 1.25,
    /// Estimated sequential NVMe bandwidth in bytes/sec (default ~5 GiB/s).
    nvme_bandwidth_bytes_per_sec: f64 = 5.0 * 1024.0 * 1024.0 * 1024.0,
    /// UMA memory-pressure penalty (seconds per byte of headroom deficit).
    uma_pressure_cost_sec_per_byte: f64 = 1.0e-9,
    /// Minimum return probability below which speculative I/O VoI becomes <= 0.
    min_return_prob: f64 = 0.35,
    /// Exponential decay time constant (seconds) for turn return probability.
    decay_tau_sec: f64 = 30.0,
    /// Conservative decompression expansion multiplier for NTLK payloads when raw size is unknown.
    ntlk_raw_expansion_factor: f64 = 2.0,
    /// Bounded pinned staged ring cap in bytes (default 1.5 GiB).
    max_staged_bytes: usize = 1536 * 1024 * 1024,
    max_staged_entries: usize = 8,
    max_queue_depth: usize = 8,
    prefer_o_direct: bool = true,
    spawn_worker_thread: bool = true,

    pub fn fromEnv() HyperPrefixConfig {
        return .{
            .enabled = http_common.envBool("NEUTR_HYPER_PREFIX_PREFETCH", false),
        };
    }
};

pub const VoIRejectReason = enum(u8) {
    none = 0,
    disabled = 1,
    empty_payload = 2,
    exceeds_ring_budget = 3,
    insufficient_vmm_headroom = 4,
    low_voi = 5,
};

pub const VoIInput = struct {
    trigger: PrefetchTrigger,
    elapsed_sec: f64 = 0.0,
    io_bytes: u64,
    raw_bytes: u64,
    free_vmm_bytes: u64,
    override_return_prob: ?f64 = null,
};

pub const VoIDecision = struct {
    should_prefetch: bool = false,
    voi_sec: f64 = 0.0,
    return_prob: f64 = 0.0,
    required_vmm_bytes: u64 = 0,
    has_vmm_headroom: bool = false,
    reject_reason: VoIRejectReason = .none,
};

/// Evaluates `VoI_prefetch > 0 && free_vmm >= 1.25 * raw_bytes` cleanly without blocking.
pub fn evaluatePrefetchVoI(cfg: HyperPrefixConfig, in: VoIInput) VoIDecision {
    if (!cfg.enabled) {
        return .{ .reject_reason = .disabled };
    }
    if (in.raw_bytes == 0 or in.io_bytes == 0) {
        return .{ .reject_reason = .empty_payload };
    }
    if (in.io_bytes > cfg.max_staged_bytes) {
        return .{ .reject_reason = .exceeds_ring_budget };
    }

    const ratio = if (std.math.isFinite(cfg.min_vmm_headroom_ratio) and cfg.min_vmm_headroom_ratio >= 1.0)
        cfg.min_vmm_headroom_ratio
    else
        1.25;
    const req_vmm_f = @ceil(@as(f64, @floatFromInt(in.raw_bytes)) * ratio);
    const req_vmm: u64 = if (req_vmm_f >= @as(f64, @floatFromInt(std.math.maxInt(u64))))
        std.math.maxInt(u64)
    else
        @intFromFloat(req_vmm_f);
    const has_headroom = (in.free_vmm_bytes >= req_vmm);

    const base_p = std.math.clamp(in.override_return_prob orelse in.trigger.baseReturnProb(), 0.0, 1.0);
    const dt = if (std.math.isFinite(in.elapsed_sec) and in.elapsed_sec > 0.0) in.elapsed_sec else 0.0;
    const tau = if (std.math.isFinite(cfg.decay_tau_sec) and cfg.decay_tau_sec > 0.0) cfg.decay_tau_sec else 30.0;
    const p_ret = base_p * @exp(-dt / tau);

    const bw = if (std.math.isFinite(cfg.nvme_bandwidth_bytes_per_sec) and cfg.nvme_bandwidth_bytes_per_sec > 0.0)
        cfg.nvme_bandwidth_bytes_per_sec
    else
        5.0 * 1024.0 * 1024.0 * 1024.0;
    const t_io = @as(f64, @floatFromInt(in.io_bytes)) / bw;
    const p_min = std.math.clamp(cfg.min_return_prob, 0.01, 0.99);
    const waste_weight = p_min / (1.0 - p_min);
    const deficit_bytes: f64 = if (in.free_vmm_bytes < req_vmm)
        @floatFromInt(req_vmm - in.free_vmm_bytes)
    else
        0.0;
    const uma_penalty = @max(0.0, cfg.uma_pressure_cost_sec_per_byte) * deficit_bytes;
    const voi = p_ret * t_io - (1.0 - p_ret) * waste_weight * t_io - uma_penalty;

    if (!has_headroom) {
        return .{
            .should_prefetch = false,
            .voi_sec = voi,
            .return_prob = p_ret,
            .required_vmm_bytes = req_vmm,
            .has_vmm_headroom = false,
            .reject_reason = .insufficient_vmm_headroom,
        };
    }
    if (!(voi > 0.0)) {
        return .{
            .should_prefetch = false,
            .voi_sec = voi,
            .return_prob = p_ret,
            .required_vmm_bytes = req_vmm,
            .has_vmm_headroom = true,
            .reject_reason = .low_voi,
        };
    }
    return .{
        .should_prefetch = true,
        .voi_sec = voi,
        .return_prob = p_ret,
        .required_vmm_bytes = req_vmm,
        .has_vmm_headroom = true,
        .reject_reason = .none,
    };
}

pub const PrefetchStats = struct {
    enabled: bool = false,
    scheduled: u64 = 0,
    completed: u64 = 0,
    staged_hits: u64 = 0,
    staged_entries: usize = 0,
    staged_bytes: usize = 0,
    blocked_vmm_headroom: u64 = 0,
    blocked_low_voi: u64 = 0,
    blocked_queue_full: u64 = 0,
    dedup_skips: u64 = 0,
    corrupt_rejects: u64 = 0,
    fingerprint_rejects: u64 = 0,
    o_direct_reads: u64 = 0,
    fadvise_dontneed_reads: u64 = 0,
    f_nocache_reads: u64 = 0,
    buffered_fallback_reads: u64 = 0,
};

pub const ScheduleOutcome = enum(u8) {
    enqueued = 0,
    not_found = 1,
    already_staged_or_queued = 2,
    blocked_vmm_headroom = 3,
    blocked_low_voi = 4,
    blocked_queue_full = 5,
    disabled = 6,
};

const StagedPrefetch = struct {
    tokens: []i32,
    last_tok: i32,
    mid_tok: i32,
    exact_tok_xxh64: u64,
    tokens_blake3: [32]u8,
    vision_hash: [32]u8,
    yarn_tier: u16,
    loop_passes: u8,
    loop_cd_key: u16,
    header_flags: u32,
    payload: []align(PAGE_ALIGN) u8,
    staged_clock: u64,
};

const PrefetchCompositeKey = struct {
    tokens_blake3: [32]u8 = [_]u8{0} ** 32,
    vision_hash: [32]u8 = [_]u8{0} ** 32,
    yarn_tier: u16 = 0,
    loop_passes: u8 = 0,
    loop_cd_key: u16 = 0,

    fn eql(a: PrefetchCompositeKey, b: PrefetchCompositeKey) bool {
        return a.yarn_tier == b.yarn_tier and
            a.loop_passes == b.loop_passes and
            a.loop_cd_key == b.loop_cd_key and
            std.mem.eql(u8, &a.tokens_blake3, &b.tokens_blake3) and
            std.mem.eql(u8, &a.vision_hash, &b.vision_hash);
    }
};

pub const HyperPrefixPrefetcher = struct {
    allocator: std.mem.Allocator,
    cache: *NvmePrefixCache,
    cfg: HyperPrefixConfig,

    // Staged verified payloads ring (bounded by `cfg.max_staged_bytes` & `cfg.max_staged_entries`)
    staged_mu: std.Thread.Mutex = .{},
    staged: std.ArrayList(StagedPrefetch),
    staged_bytes: usize = 0,
    staged_clock: u64 = 0,

    // Bounded non-blocking background prefetch queue
    q_mu: std.Thread.Mutex = .{},
    q_cond: std.Thread.Condition = .{},
    q_done_cond: std.Thread.Condition = .{},
    q_stop: bool = false,
    q_in_flight: bool = false,
    q_in_flight_key: PrefetchCompositeKey = .{},
    q_jobs: std.ArrayList(NvmePrefixCache.CatalogMatch),
    worker_thread: ?std.Thread = null,

    // Telemetry counters
    scheduled: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    completed: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    staged_hits: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    blocked_vmm_headroom: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    blocked_low_voi: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    blocked_queue_full: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    dedup_skips: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    corrupt_rejects: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    fingerprint_rejects: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    o_direct_reads: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    fadvise_dontneed_reads: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    f_nocache_reads: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    buffered_fallback_reads: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    pub fn init(
        allocator: std.mem.Allocator,
        cache: *NvmePrefixCache,
        cfg: HyperPrefixConfig,
    ) !*HyperPrefixPrefetcher {
        const self = try allocator.create(HyperPrefixPrefetcher);
        errdefer allocator.destroy(self);

        self.* = .{
            .allocator = allocator,
            .cache = cache,
            .cfg = cfg,
            .staged = std.ArrayList(StagedPrefetch).init(allocator),
            .q_jobs = std.ArrayList(NvmePrefixCache.CatalogMatch).init(allocator),
        };
        errdefer {
            self.staged.deinit();
            self.q_jobs.deinit();
        }

        if (cfg.spawn_worker_thread) {
            self.worker_thread = try std.Thread.spawn(.{}, workerLoop, .{self});
        }
        return self;
    }

    pub fn deinit(self: *HyperPrefixPrefetcher) void {
        if (self.worker_thread) |th| {
            {
                self.q_mu.lock();
                self.q_stop = true;
                self.q_cond.broadcast();
                self.q_mu.unlock();
            }
            th.join();
            self.worker_thread = null;
        }

        self.q_mu.lock();
        for (self.q_jobs.items) |*j| j.deinit(self.allocator);
        self.q_jobs.deinit();
        self.q_mu.unlock();

        self.staged_mu.lock();
        for (self.staged.items) |s| {
            self.allocator.free(s.tokens);
            self.allocator.free(s.payload);
        }
        self.staged.deinit();
        self.staged_bytes = 0;
        self.staged_mu.unlock();

        self.allocator.destroy(self);
    }

    pub fn flushPending(self: *HyperPrefixPrefetcher) void {
        if (self.worker_thread == null) {
            while (self.processOnePending()) {}
            return;
        }
        self.q_mu.lock();
        defer self.q_mu.unlock();
        while (self.q_jobs.items.len > 0 or self.q_in_flight) {
            self.q_done_cond.wait(&self.q_mu);
        }
    }

    /// Evaluates VoI and schedules a non-blocking background NVMe `.ntrpck` prefetch
    /// on `tool_calls` / `tool_use` turn completion or incoming session header.
    pub fn schedulePrefetchVis(
        self: *HyperPrefixPrefetcher,
        tokens: []const i32,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        vis_spans: []const vision.ImageSpanHash,
        trigger: PrefetchTrigger,
        elapsed_sec: f64,
        free_vmm_bytes: u64,
        raw_bytes_override: ?u64,
    ) ScheduleOutcome {
        if (!self.cfg.enabled) return .disabled;
        var match = self.cache.lookupLongestCatalogEntryVis(
            tokens,
            yarn_tier,
            loop_passes,
            loop_cd_key,
            vis_spans,
            true,
            0,
        ) orelse return .not_found;

        const is_ntlk = (match.header_flags & HEADER_FLAG_COMPRESSED_NTLK) != 0;
        const est_raw_bytes: u64 = raw_bytes_override orelse blk_raw: {
            if (is_ntlk) {
                const fac = if (std.math.isFinite(self.cfg.ntlk_raw_expansion_factor) and self.cfg.ntlk_raw_expansion_factor >= 1.0)
                    self.cfg.ntlk_raw_expansion_factor
                else
                    2.0;
                const est_f = @ceil(@as(f64, @floatFromInt(match.payload_bytes)) * fac);
                const max_u64_f: f64 = @floatFromInt(std.math.maxInt(u64));
                break :blk_raw if (!std.math.isFinite(est_f) or est_f >= max_u64_f)
                    std.math.maxInt(u64)
                else
                    @intFromFloat(est_f);
            }
            break :blk_raw match.payload_bytes;
        };

        const voi = evaluatePrefetchVoI(self.cfg, .{
            .trigger = trigger,
            .elapsed_sec = elapsed_sec,
            .io_bytes = match.payload_bytes,
            .raw_bytes = est_raw_bytes,
            .free_vmm_bytes = free_vmm_bytes,
        });
        if (!voi.should_prefetch) {
            match.deinit(self.allocator);
            switch (voi.reject_reason) {
                .insufficient_vmm_headroom => {
                    _ = self.blocked_vmm_headroom.fetchAdd(1, .monotonic);
                    return .blocked_vmm_headroom;
                },
                else => {
                    _ = self.blocked_low_voi.fetchAdd(1, .monotonic);
                    return .blocked_low_voi;
                },
            }
        }

        // Skip if already staged with identical token digest + tier
        {
            self.staged_mu.lock();
            defer self.staged_mu.unlock();
            for (self.staged.items) |s| {
                if (s.yarn_tier == yarn_tier and
                    s.loop_passes == loop_passes and
                    s.loop_cd_key == loop_cd_key and
                    std.mem.eql(u8, &s.tokens_blake3, &match.tokens_blake3) and
                    std.mem.eql(u8, &s.vision_hash, &match.vision_hash))
                {
                    match.deinit(self.allocator);
                    _ = self.dedup_skips.fetchAdd(1, .monotonic);
                    return .already_staged_or_queued;
                }
            }
        }

        // Enqueue non-blocking onto background worker using full composite cache key dedup
        const match_key = PrefetchCompositeKey{
            .tokens_blake3 = match.tokens_blake3,
            .vision_hash = match.vision_hash,
            .yarn_tier = yarn_tier,
            .loop_passes = loop_passes,
            .loop_cd_key = loop_cd_key,
        };
        {
            self.q_mu.lock();
            defer self.q_mu.unlock();
            if (self.q_stop) {
                match.deinit(self.allocator);
                return .disabled;
            }
            if (self.q_in_flight and self.q_in_flight_key.eql(match_key)) {
                match.deinit(self.allocator);
                _ = self.dedup_skips.fetchAdd(1, .monotonic);
                return .already_staged_or_queued;
            }
            for (self.q_jobs.items) |j| {
                const j_key = PrefetchCompositeKey{
                    .tokens_blake3 = j.tokens_blake3,
                    .vision_hash = j.vision_hash,
                    .yarn_tier = j.yarn_tier,
                    .loop_passes = j.loop_passes,
                    .loop_cd_key = j.loop_cd_key,
                };
                if (j_key.eql(match_key)) {
                    match.deinit(self.allocator);
                    _ = self.dedup_skips.fetchAdd(1, .monotonic);
                    return .already_staged_or_queued;
                }
            }
            if (self.q_jobs.items.len >= self.cfg.max_queue_depth) {
                match.deinit(self.allocator);
                _ = self.blocked_queue_full.fetchAdd(1, .monotonic);
                return .blocked_queue_full;
            }
            self.q_jobs.append(match) catch {
                match.deinit(self.allocator);
                _ = self.blocked_queue_full.fetchAdd(1, .monotonic);
                return .blocked_queue_full;
            };
            _ = self.scheduled.fetchAdd(1, .monotonic);
            self.q_cond.signal();
        }
        return .enqueued;
    }

    pub fn schedulePrefetch(
        self: *HyperPrefixPrefetcher,
        tokens: []const i32,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        trigger: PrefetchTrigger,
        elapsed_sec: f64,
        free_vmm_bytes: u64,
    ) ScheduleOutcome {
        return self.schedulePrefetchVis(tokens, yarn_tier, loop_passes, loop_cd_key, &.{}, trigger, elapsed_sec, free_vmm_bytes, null);
    }

    /// Pops the longest verified staged payload matching `tokens` (zero disk I/O).
    pub fn takeStagedLongestPrefixVis(
        self: *HyperPrefixPrefetcher,
        tokens: []const i32,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        vis_spans: []const vision.ImageSpanHash,
        allow_exact: bool,
        min_len_gt: usize,
    ) ?DiskHit {
        if (tokens.len == 0 or (!allow_exact and tokens.len < 2)) return null;
        var query_xxh64: ?u64 = null;

        self.staged_mu.lock();
        defer self.staged_mu.unlock();

        var best_idx: ?usize = null;
        var best_len: usize = min_len_gt;
        for (self.staged.items, 0..) |s, idx| {
            if (s.yarn_tier != yarn_tier or s.loop_passes != loop_passes or s.loop_cd_key != loop_cd_key) continue;
            const klen = s.tokens.len;
            if (allow_exact) {
                if (klen > tokens.len) continue;
            } else {
                if (klen >= tokens.len) continue;
            }
            if (klen == 0 or klen <= best_len) continue;
            if (tokens[klen - 1] != s.last_tok or tokens[klen >> 1] != s.mid_tok) continue;
            const vh = vision.computeVisionPrefixHash(vis_spans, klen) orelse continue;
            if (!std.mem.eql(u8, &s.vision_hash, &vh)) continue;
            if (klen == tokens.len) {
                if (query_xxh64 == null) query_xxh64 = hashTokensXxh64(tokens);
                if (s.exact_tok_xxh64 != query_xxh64.?) continue;
            }
            if (std.mem.eql(i32, tokens[0..klen], s.tokens)) {
                best_idx = idx;
                best_len = klen;
            }
        }
        const bi = best_idx orelse return null;
        const entry = self.staged.orderedRemove(bi);
        self.staged_bytes -|= entry.payload.len;
        const n_tok = entry.tokens.len;
        self.allocator.free(entry.tokens);
        _ = self.staged_hits.fetchAdd(1, .monotonic);
        return .{
            .n_tokens = n_tok,
            .payload = entry.payload,
            .restore_ms = 0.0,
            .header_flags = entry.header_flags,
        };
    }

    pub fn takeStagedLongestPrefix(
        self: *HyperPrefixPrefetcher,
        tokens: []const i32,
        yarn_tier: u16,
        loop_passes: u8,
        loop_cd_key: u16,
        allow_exact: bool,
    ) ?DiskHit {
        return self.takeStagedLongestPrefixVis(tokens, yarn_tier, loop_passes, loop_cd_key, &.{}, allow_exact, 0);
    }

    fn executeJob(self: *HyperPrefixPrefetcher, job: *NvmePrefixCache.CatalogMatch) void {
        const res = self.cache.readAndVerifyFileDirect(
            job.file_name,
            &job.identity,
            &job.fingerprint,
            job.n_tokens,
            &job.tokens_blake3,
            &job.vision_hash,
            job.yarn_tier,
            job.loop_passes,
            job.loop_cd_key,
            self.cfg.prefer_o_direct,
        ) catch |err| {
            const is_fp = (err == error.FingerprintMismatch);
            if (is_fp) {
                _ = self.fingerprint_rejects.fetchAdd(1, .monotonic);
            } else {
                _ = self.corrupt_rejects.fetchAdd(1, .monotonic);
            }
            self.cache.purgeCorruptEntryByName(job.file_name, is_fp);
            return;
        };

        switch (res.read_mode) {
            .o_direct => _ = self.o_direct_reads.fetchAdd(1, .monotonic),
            .fadvise_dontneed => _ = self.fadvise_dontneed_reads.fetchAdd(1, .monotonic),
            .f_nocache => _ = self.f_nocache_reads.fetchAdd(1, .monotonic),
            .buffered_fallback => _ = self.buffered_fallback_reads.fetchAdd(1, .monotonic),
        }

        const toks_copy = self.allocator.dupe(i32, job.tokens) catch {
            self.allocator.free(res.payload);
            return;
        };

        self.staged_mu.lock();
        defer self.staged_mu.unlock();

        // Evict oldest staged payloads until within bounded ring cap
        while ((self.staged.items.len >= self.cfg.max_staged_entries or
            self.staged_bytes + res.payload.len > self.cfg.max_staged_bytes) and
            self.staged.items.len > 0)
        {
            const old = self.staged.orderedRemove(0);
            self.staged_bytes -|= old.payload.len;
            self.allocator.free(old.tokens);
            self.allocator.free(old.payload);
        }

        if (res.payload.len > self.cfg.max_staged_bytes or self.cfg.max_staged_entries == 0) {
            self.allocator.free(toks_copy);
            self.allocator.free(res.payload);
            return;
        }

        self.staged_clock +%= 1;
        self.staged.append(.{
            .tokens = toks_copy,
            .last_tok = toks_copy[toks_copy.len - 1],
            .mid_tok = toks_copy[toks_copy.len >> 1],
            .exact_tok_xxh64 = hashTokensXxh64(toks_copy),
            .tokens_blake3 = job.tokens_blake3,
            .vision_hash = job.vision_hash,
            .yarn_tier = job.yarn_tier,
            .loop_passes = job.loop_passes,
            .loop_cd_key = job.loop_cd_key,
            .header_flags = res.header_flags,
            .payload = res.payload,
            .staged_clock = self.staged_clock,
        }) catch {
            self.allocator.free(toks_copy);
            self.allocator.free(res.payload);
            return;
        };
        self.staged_bytes += res.payload.len;
        _ = self.completed.fetchAdd(1, .monotonic);
    }

    pub fn processOnePending(self: *HyperPrefixPrefetcher) bool {
        var job_opt: ?NvmePrefixCache.CatalogMatch = null;
        {
            self.q_mu.lock();
            if (self.q_jobs.items.len > 0) {
                job_opt = self.q_jobs.orderedRemove(0);
                self.q_in_flight = true;
                self.q_in_flight_key = .{
                    .tokens_blake3 = job_opt.?.tokens_blake3,
                    .vision_hash = job_opt.?.vision_hash,
                    .yarn_tier = job_opt.?.yarn_tier,
                    .loop_passes = job_opt.?.loop_passes,
                    .loop_cd_key = job_opt.?.loop_cd_key,
                };
            }
            self.q_mu.unlock();
        }
        var job = job_opt orelse return false;
        defer job.deinit(self.allocator);
        self.executeJob(&job);
        {
            self.q_mu.lock();
            self.q_in_flight = false;
            self.q_in_flight_key = .{};
            if (self.q_jobs.items.len == 0) self.q_done_cond.broadcast();
            self.q_mu.unlock();
        }
        return true;
    }

    fn workerLoop(self: *HyperPrefixPrefetcher) void {
        while (true) {
            var job_opt: ?NvmePrefixCache.CatalogMatch = null;
            {
                self.q_mu.lock();
                while (self.q_jobs.items.len == 0 and !self.q_stop) {
                    self.q_cond.wait(&self.q_mu);
                }
                // Check q_stop BEFORE popping so deinit() never stalls draining queued NVMe reads
                if (self.q_stop) {
                    self.q_mu.unlock();
                    break;
                }
                if (self.q_jobs.items.len == 0) {
                    self.q_mu.unlock();
                    continue;
                }
                job_opt = self.q_jobs.orderedRemove(0);
                self.q_in_flight = true;
                self.q_in_flight_key = .{
                    .tokens_blake3 = job_opt.?.tokens_blake3,
                    .vision_hash = job_opt.?.vision_hash,
                    .yarn_tier = job_opt.?.yarn_tier,
                    .loop_passes = job_opt.?.loop_passes,
                    .loop_cd_key = job_opt.?.loop_cd_key,
                };
                self.q_mu.unlock();
            }

            if (job_opt) |*job| {
                defer job.deinit(self.allocator);
                self.executeJob(job);
            }

            self.q_mu.lock();
            self.q_in_flight = false;
            self.q_in_flight_key = .{};
            if (self.q_jobs.items.len == 0) {
                self.q_done_cond.broadcast();
            }
            self.q_mu.unlock();
        }
    }

    pub fn stats(self: *HyperPrefixPrefetcher) PrefetchStats {
        self.staged_mu.lock();
        const s_entries = self.staged.items.len;
        const s_bytes = self.staged_bytes;
        self.staged_mu.unlock();
        return .{
            .enabled = self.cfg.enabled,
            .scheduled = self.scheduled.load(.monotonic),
            .completed = self.completed.load(.monotonic),
            .staged_hits = self.staged_hits.load(.monotonic),
            .staged_entries = s_entries,
            .staged_bytes = s_bytes,
            .blocked_vmm_headroom = self.blocked_vmm_headroom.load(.monotonic),
            .blocked_low_voi = self.blocked_low_voi.load(.monotonic),
            .blocked_queue_full = self.blocked_queue_full.load(.monotonic),
            .dedup_skips = self.dedup_skips.load(.monotonic),
            .corrupt_rejects = self.corrupt_rejects.load(.monotonic),
            .fingerprint_rejects = self.fingerprint_rejects.load(.monotonic),
            .o_direct_reads = self.o_direct_reads.load(.monotonic),
            .fadvise_dontneed_reads = self.fadvise_dontneed_reads.load(.monotonic),
            .f_nocache_reads = self.f_nocache_reads.load(.monotonic),
            .buffered_fallback_reads = self.buffered_fallback_reads.load(.monotonic),
        };
    }
};

// =============================================================================
// Unit Tests
// =============================================================================

fn makeTestIdentity(kv_dtype: KvDtype, has_qsa: bool, moe_tag: u8) ModelIdentity {
    return .{
        .n_layers = 40,
        .n_gdn = 30,
        .n_full = 10,
        .n_qsa = if (has_qsa) 10 else 0,
        .hidden = 2048,
        .vocab = 248000,
        .hc_count = 4,
        .hc_lowrank = 128,
        .n_heads = 16,
        .n_kv_heads = 2,
        .head_dim = 256,
        .rotary_dim = 64,
        .rope_theta_bits = @bitCast(@as(f32, 10_000_000.0)),
        .rms_eps_bits = @bitCast(@as(f32, 1e-6)),
        .gdn_key_heads = 16,
        .gdn_value_heads = 32,
        .gdn_key_dim = 128,
        .gdn_value_dim = 128,
        .gdn_conv_kernel = 4,
        .n_experts = 512,
        .n_experts_used = 10,
        .moe_inter = 512,
        .shexp_inter = 1024,
        .ple_layer_id = 1,
        .ple_ngram_size = 4,
        .ple_n_heads = 24,
        .ple_head_dim = 64,
        .ple_table_nbytes = 12 * 1024 * 1024 * 1024,
        .tok_embd_qtype = 8,
        .lm_head_qtype = 50,
        .lm_head_nbytes = 512 * 1024 * 1024,
        .has_mtp = true,
        .has_dflash2 = true,
        .has_qsa = has_qsa,
        .kv_dtype = kv_dtype,
        .is_neutr = true,
        .moe_mode_tag = moe_tag,
        .model_salt = "qwen3.8-flash-next-unit-test",
    };
}

test "NTRPCK01 header serialization, CRC64 integrity, and corruption rejection" {
    const id = makeTestIdentity(.nvfp4, true, 0);
    const fp = id.fingerprintHash();
    const toks = [_]i32{ 10, 20, 30, 40, 50, 60, 70, 80 };
    const payload = "bit-exact-nvfp4-kv-gdn-qsa-payload";
    const digests = hashPayloadDigests(payload);

    const hdr = CheckpointHeader{
        .flags = id.headerFlags(false),
        .model_fingerprint_hash = fp,
        .kv_dtype = @intFromEnum(KvDtype.nvfp4),
        .has_qsa = 1,
        .n_layers = 40,
        .n_gdn = 30,
        .n_qsa = 10,
        .n_full = 10,
        .yarn_tier = 2,
        .loop_passes = 1,
        .loop_cd_key = 0,
        .n_tokens = toks.len,
        .tokens_bytes = toks.len * 4,
        .payload_offset = alignPage(HEADER_SIZE + toks.len * 4),
        .payload_bytes = payload.len,
        .created_unix_ns = 123456789,
        .last_access_unix_ns = 123456789,
        .tokens_blake3 = hashTokensBlake3(&toks),
        .payload_blake3 = digests.blake3,
        .payload_xxh64 = digests.xxh64,
    };

    var raw: [HEADER_SIZE]u8 = undefined;
    hdr.serialize(&raw);

    // Valid deserialize
    const parsed = try CheckpointHeader.deserializeAndVerify(&raw);
    try std.testing.expectEqual(@as(u32, FORMAT_VERSION), parsed.version);
    try std.testing.expectEqual(@as(u64, toks.len), parsed.n_tokens);
    try std.testing.expectEqual(@as(u64, payload.len), parsed.payload_bytes);
    try std.testing.expectEqual(@as(u16, 2), parsed.yarn_tier);
    try std.testing.expect(parsed.matchesIdentity(&id, &fp));

    // Flip 1 bit in reserved region -> CRC64 must reject!
    var bad_crc = raw;
    bad_crc[3000] ^= 0x01;
    try std.testing.expectError(error.HeaderCrcMismatch, CheckpointHeader.deserializeAndVerify(&bad_crc));

    // Flip 1 bit in magic -> InvalidMagic!
    var bad_magic = raw;
    bad_magic[0] ^= 0x01;
    try std.testing.expectError(error.InvalidMagic, CheckpointHeader.deserializeAndVerify(&bad_magic));

    // Different model fingerprint (QSA off or FP8 KV or Q3_32 quant) -> strictly rejected!
    const id_no_qsa = makeTestIdentity(.nvfp4, false, 0);
    const fp_no_qsa = id_no_qsa.fingerprintHash();
    try std.testing.expect(!parsed.matchesIdentity(&id_no_qsa, &fp_no_qsa));

    const id_fp8 = makeTestIdentity(.fp8, true, 0);
    const fp_fp8 = id_fp8.fingerprintHash();
    try std.testing.expect(!parsed.matchesIdentity(&id_fp8, &fp_fp8));

    const id_q3 = makeTestIdentity(.nvfp4, true, 1);
    const fp_q3 = id_q3.fingerprintHash();
    try std.testing.expect(!parsed.matchesIdentity(&id_q3, &fp_q3));
}

test "NvmePrefixCache longest-prefix lookup (10,000 prompt hits 8,192 cached), persistence, and fingerprint isolation" {
    const alloc = std.testing.allocator;
    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    const dir_path = try tmp_dir.dir.realpathAlloc(alloc, ".");
    defer alloc.free(dir_path);

    const id_nvfp4 = makeTestIdentity(.nvfp4, true, 0);
    var prompt: [10_000]i32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 1315423911 + 17) % 248000);

    var payload_8k: [16384]u8 = undefined;
    for (&payload_8k, 0..) |*b, i| b.* = @truncate((i *% 37) ^ 0xA5);

    // 1. Save 8,192-token checkpoint atomically
    {
        const cache = try NvmePrefixCache.init(alloc, .{
            .dir_path = dir_path,
            .max_disk_gb = 1.0,
            .min_tokens = 4096,
            .spawn_writer_thread = true,
        }, id_nvfp4);
        defer cache.deinit();

        // Below min_tokens threshold must NOT write!
        try std.testing.expect(!(try cache.saveSync(prompt[0..2048], &payload_8k, 1, 1, 0)));
        try std.testing.expectEqual(@as(usize, 0), cache.stats().entries);

        // Save 8,192-token prefix
        try std.testing.expect(try cache.saveSync(prompt[0..8192], &payload_8k, 1, 1, 0));
        try std.testing.expectEqual(@as(usize, 1), cache.stats().entries);

        // Lookup 10,000-token prompt -> exact longest prefix hit of 8,192 tokens!
        var hit = cache.findAndLoadLongestPrefix(&prompt, 1, 1, 0, false) orelse return error.ExpectedDiskHit;
        defer hit.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 8192), hit.n_tokens);
        try std.testing.expectEqualSlices(u8, &payload_8k, hit.payload);

        // Exact match with allow_exact=true on 8,192 tokens
        var exact = cache.findAndLoadLongestPrefix(prompt[0..8192], 1, 1, 0, true) orelse return error.ExpectedExactHit;
        defer exact.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 8192), exact.n_tokens);
        try std.testing.expectEqualSlices(u8, &payload_8k, exact.payload);
    }

    // 2. Restart cache on same directory -> survives restart and hits immediately!
    {
        const cache2 = try NvmePrefixCache.init(alloc, .{
            .dir_path = dir_path,
            .max_disk_gb = 1.0,
            .min_tokens = 4096,
            .spawn_writer_thread = false,
        }, id_nvfp4);
        defer cache2.deinit();

        try std.testing.expectEqual(@as(usize, 1), cache2.stats().entries);
        var hit = cache2.findAndLoadLongestPrefix(&prompt, 1, 1, 0, false) orelse return error.ExpectedRestartHit;
        defer hit.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 8192), hit.n_tokens);
        try std.testing.expectEqualSlices(u8, &payload_8k, hit.payload);
    }

    // 3. Reopen same directory with DIFFERENT KV dtype / QSA -> strictly rejects!
    {
        const id_fp8 = makeTestIdentity(.fp8, true, 0);
        const cache_wrong = try NvmePrefixCache.init(alloc, .{
            .dir_path = dir_path,
            .max_disk_gb = 1.0,
            .min_tokens = 4096,
            .spawn_writer_thread = false,
        }, id_fp8);
        defer cache_wrong.deinit();

        try std.testing.expectEqual(@as(usize, 0), cache_wrong.stats().entries);
        try std.testing.expectEqual(@as(u64, 1), cache_wrong.stats().fingerprint_rejects);
        try std.testing.expect(cache_wrong.findAndLoadLongestPrefix(&prompt, 1, 1, 0, false) == null);
    }
}

test "NvmePrefixCache payload corruption rejection and async background writer" {
    const alloc = std.testing.allocator;
    var tmp_dir = std.testing.tmpDir(.{ .iterate = true });
    defer tmp_dir.cleanup();
    const dir_path = try tmp_dir.dir.realpathAlloc(alloc, ".");
    defer alloc.free(dir_path);

    const id = makeTestIdentity(.nvfp4, true, 0);
    const cache = try NvmePrefixCache.init(alloc, .{
        .dir_path = dir_path,
        .max_disk_gb = 1.0,
        .min_tokens = 64,
        .spawn_writer_thread = true,
    }, id);
    defer cache.deinit();

    var toks: [128]i32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(1000 + i);

    const aligned_payload = try alloc.alignedAlloc(u8, PAGE_ALIGN, 8192);
    for (aligned_payload, 0..) |*b, i| b.* = @truncate(i ^ 0x5C);

    // Enqueue async write (transfers ownership of aligned_payload to background writer)
    try std.testing.expect(cache.enqueueAsyncSaveOwnedVis(&toks, aligned_payload, 1, 1, 0, &.{}));
    cache.flushPending();

    const st0 = cache.stats();
    try std.testing.expectEqual(@as(usize, 1), st0.entries);
    try std.testing.expectEqual(@as(u64, 1), st0.saves);

    // Corrupt 1 byte inside the on-disk payload!
    {
        var it = tmp_dir.dir.iterate();
        while (try it.next()) |e| {
            if (std.mem.endsWith(u8, e.name, FILE_EXT)) {
                var f = try tmp_dir.dir.openFile(e.name, .{ .mode = .read_write });
                defer f.close();
                const sz = (try f.stat()).size;
                try f.seekTo(sz - 17);
                var b: [1]u8 = undefined;
                _ = try f.readAll(&b);
                b[0] ^= 0x80;
                try f.seekTo(sz - 17);
                try f.writeAll(&b);
            }
        }
    }

    // Lookup must detect BLAKE3/XXH64 corruption, reject, and evict corrupt entry!
    try std.testing.expect(cache.findAndLoadLongestPrefix(&toks, 1, 1, 0, true) == null);
    const st1 = cache.stats();
    try std.testing.expectEqual(@as(u64, 1), st1.corrupt_rejects);
    try std.testing.expectEqual(@as(usize, 0), st1.entries);
}

test "NvmePrefixCache LRU disk quota eviction keeps MRU and deletes LRU on disk" {
    const alloc = std.testing.allocator;
    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    const dir_path = try tmp_dir.dir.realpathAlloc(alloc, ".");
    defer alloc.free(dir_path);

    const id = makeTestIdentity(.nvfp4, false, 0);
    // Each checkpoint: 4096 header + 4096 padded tokens + 24576 payload = 32768 B (32 KiB).
    // Set quota to ~80 KiB (fits 2 entries = 64 KiB, triggers LRU eviction on 3rd entry = 96 KiB).
    const max_gb: f64 = 80.0 / (1024.0 * 1024.0);
    const cache = try NvmePrefixCache.init(alloc, .{
        .dir_path = dir_path,
        .max_disk_gb = max_gb,
        .min_tokens = 64,
        .spawn_writer_thread = false,
    }, id);
    defer cache.deinit();

    var t0: [128]i32 = undefined;
    var t1: [128]i32 = undefined;
    var t2: [128]i32 = undefined;
    for (0..128) |i| {
        t0[i] = @intCast(100 + i);
        t1[i] = @intCast(2000 + i);
        t2[i] = @intCast(5000 + i);
    }
    var p0: [24576]u8 = [_]u8{0x11} ** 24576;
    var p1: [24576]u8 = [_]u8{0x22} ** 24576;
    var p2: [24576]u8 = [_]u8{0x33} ** 24576;

    try std.testing.expect(try cache.saveSync(&t0, &p0, 1, 1, 0));
    try std.testing.expect(try cache.saveSync(&t1, &p1, 1, 1, 0));
    try std.testing.expectEqual(@as(usize, 2), cache.stats().entries);

    // Touch t0 so t1 becomes the LRU victim!
    var hit0 = cache.findAndLoadLongestPrefix(&t0, 1, 1, 0, true) orelse return error.ExpectedHit0;
    hit0.deinit(alloc);

    // Insert t2 -> must evict t1 (LRU), preserving t0 (MRU) and t2 (newest)!
    try std.testing.expect(try cache.saveSync(&t2, &p2, 1, 1, 0));
    const st = cache.stats();
    try std.testing.expectEqual(@as(usize, 2), st.entries);
    try std.testing.expect(st.disk_bytes <= cache.max_bytes);

    // Verify t1 was evicted, t0 and t2 survive
    try std.testing.expect(cache.findAndLoadLongestPrefix(&t1, 1, 1, 0, true) == null);
    var check0 = cache.findAndLoadLongestPrefix(&t0, 1, 1, 0, true) orelse return error.ExpectedT0Alive;
    check0.deinit(alloc);
    var check2 = cache.findAndLoadLongestPrefix(&t2, 1, 1, 0, true) orelse return error.ExpectedT2Alive;
    check2.deinit(alloc);
}

test "NvmePrefixCache frequency + token-value residency protects hot reused prefix over newer one-shot cold prefix" {
    const alloc = std.testing.allocator;
    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    const dir_path = try tmp_dir.dir.realpathAlloc(alloc, ".");
    defer alloc.free(dir_path);

    const id = makeTestIdentity(.nvfp4, false, 0);
    // Each checkpoint: 4096 header + 4096 padded tokens + 24576 payload = 32 KiB.
    // Quota ~80 KiB holds 2 entries; inserting 3rd evicts 1 entry.
    const max_gb: f64 = 80.0 / (1024.0 * 1024.0);
    const cache = try NvmePrefixCache.init(alloc, .{
        .dir_path = dir_path,
        .max_disk_gb = max_gb,
        .min_tokens = 64,
        .spawn_writer_thread = false,
        .residency_policy = .freq_value,
    }, id);
    defer cache.deinit();

    var t_hot: [256]i32 = undefined;
    var t_cold_new: [128]i32 = undefined;
    var t_incoming: [128]i32 = undefined;
    for (0..256) |i| t_hot[i] = @intCast(1000 + i);
    for (0..128) |i| {
        t_cold_new[i] = @intCast(4000 + i);
        t_incoming[i] = @intCast(7000 + i);
    }
    var p_hot: [24576]u8 = [_]u8{0xAA} ** 24576;
    var p_cold: [24576]u8 = [_]u8{0xBB} ** 24576;
    var p_in: [24576]u8 = [_]u8{0xCC} ** 24576;

    // 1. Save t_hot first and hit it 4 times (high reuse score, OLDER timestamp than t_cold_new!)
    try std.testing.expect(try cache.saveSync(&t_hot, &p_hot, 1, 1, 0));
    for (0..4) |_| {
        var h = cache.findAndLoadLongestPrefix(&t_hot, 1, 1, 0, true) orelse return error.ExpectedHotHit;
        h.deinit(alloc);
    }

    // 2. Save newer one-shot t_cold_new (hit_count = 0, NEWER timestamp than t_hot)
    try std.testing.expect(try cache.saveSync(&t_cold_new, &p_cold, 1, 1, 0));
    try std.testing.expectEqual(@as(usize, 2), cache.stats().entries);

    // 3. Save t_incoming -> blind LRU would evict t_hot; freq_value MUST evict t_cold_new and preserve t_hot!
    try std.testing.expect(try cache.saveSync(&t_incoming, &p_in, 1, 1, 0));
    const st = cache.stats();
    try std.testing.expectEqual(@as(usize, 2), st.entries);
    try std.testing.expect(st.score_guided_evictions >= 1);
    try std.testing.expect(cache.findAndLoadLongestPrefix(&t_cold_new, 1, 1, 0, true) == null);

    // Bit-exact BLAKE3/XXH64 verification of surviving hot prefix
    var verify_hot = cache.findAndLoadLongestPrefix(&t_hot, 1, 1, 0, true) orelse return error.ExpectedHotSurvived;
    defer verify_hot.deinit(alloc);
    try std.testing.expectEqualSlices(u8, &p_hot, verify_hot.payload);
}

test "NvmePrefixCache enforces secure directory ownership/mode/O_NOFOLLOW and 0o600 temp files" {
    const alloc = std.testing.allocator;
    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    const base_abs = try tmp_dir.dir.realpathAlloc(alloc, ".");
    defer alloc.free(base_abs);

    const id = makeTestIdentity(.nvfp4, false, 0);

    // 1. Group/world-writable directory MUST be rejected
    const loose_dir = try std.fs.path.join(alloc, &.{ base_abs, "loose_cache" });
    defer alloc.free(loose_dir);
    try std.posix.mkdir(loose_dir, 0o775);
    {
        const fd = try std.posix.open(loose_dir, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true }, 0);
        defer std.posix.close(fd);
        try std.posix.fchmod(fd, 0o775);
    }
    try std.testing.expectError(error.InsecureCacheDirPermissions, NvmePrefixCache.init(alloc, .{
        .dir_path = loose_dir,
        .max_disk_gb = 1.0,
        .min_tokens = 16,
        .spawn_writer_thread = false,
    }, id));

    // 2. Symlink directory MUST be rejected via O_NOFOLLOW
    const target_dir = try std.fs.path.join(alloc, &.{ base_abs, "real_target" });
    defer alloc.free(target_dir);
    try std.posix.mkdir(target_dir, 0o700);
    const link_dir = try std.fs.path.join(alloc, &.{ base_abs, "link_cache" });
    defer alloc.free(link_dir);
    try tmp_dir.dir.symLink("real_target", "link_cache", .{});
    try std.testing.expectError(error.InvalidCacheDir, NvmePrefixCache.init(alloc, .{
        .dir_path = link_dir,
        .max_disk_gb = 1.0,
        .min_tokens = 16,
        .spawn_writer_thread = false,
    }, id));

    // 3. New cache dir is created 0o700 and saved checkpoint has 0o600 permissions
    const sec_dir = try std.fs.path.join(alloc, &.{ base_abs, "sub", "sec_cache" });
    defer alloc.free(sec_dir);
    const cache = try NvmePrefixCache.init(alloc, .{
        .dir_path = sec_dir,
        .max_disk_gb = 1.0,
        .min_tokens = 16,
        .spawn_writer_thread = false,
    }, id);
    defer cache.deinit();

    {
        const dfd = try std.posix.open(sec_dir, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true }, 0);
        defer std.posix.close(dfd);
        const dst = try std.posix.fstat(dfd);
        try std.testing.expectEqual(@as(@TypeOf(dst.mode), 0), dst.mode & 0o077);
    }

    var toks: [32]i32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast(500 + i);
    const pay = [_]u8{0x42} ** 4096;
    try std.testing.expect(try cache.saveSync(&toks, &pay, 1, 1, 0));

    var sdir = try std.fs.openDirAbsolute(sec_dir, .{ .iterate = true });
    defer sdir.close();
    var it = sdir.iterate();
    var found_pck = false;
    while (try it.next()) |entry| {
        if (std.mem.endsWith(u8, entry.name, FILE_EXT)) {
            const pfd = try std.posix.openat(sdir.fd, entry.name, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .CLOEXEC = true }, 0);
            defer std.posix.close(pfd);
            const pst = try std.posix.fstat(pfd);
            try std.testing.expectEqual(@as(@TypeOf(pst.mode), 0), pst.mode & 0o077);
            found_pck = true;
        }
    }
    try std.testing.expect(found_pck);
}

test "NvmePrefixCache auto-sets and preserves HEADER_FLAG_COMPRESSED_NTLK on NTLK payloads across restart" {
    const alloc = std.testing.allocator;
    var tmp_dir = std.testing.tmpDir(.{ .iterate = true });
    defer tmp_dir.cleanup();
    const dir_path = try tmp_dir.dir.realpathAlloc(alloc, ".");
    defer alloc.free(dir_path);

    try std.testing.expectEqual(@as(u32, 1 << 4), HEADER_FLAG_COMPRESSED_NTLK);
    try std.testing.expectEqual(@as(u32, 0), HEADER_FLAG_COMPRESSED_NTLK & (HEADER_FLAG_HAS_QSA | HEADER_FLAG_HAS_MTP | HEADER_FLAG_HAS_DFLASH2 | HEADER_FLAG_HAS_VISION));

    const id = makeTestIdentity(.nvfp4, true, 0);
    var ntlk_toks: [64]i32 = undefined;
    var raw_toks: [64]i32 = undefined;
    for (0..64) |i| {
        ntlk_toks[i] = @intCast(100 + i);
        raw_toks[i] = @intCast(500 + i);
    }

    var ntlk_payload: [4096]u8 = undefined;
    @memcpy(ntlk_payload[0..4], "NTLK");
    for (ntlk_payload[4..], 0..) |*b, i| b.* = @truncate((i *% 29) ^ 0x3C);

    var raw_payload: [4096]u8 = undefined;
    for (&raw_payload, 0..) |*b, i| b.* = @truncate((i *% 17) ^ 0x7E);
    raw_payload[0] = 'R';

    try std.testing.expect(isNtlkPayload(&ntlk_payload));
    try std.testing.expect(!isNtlkPayload(&raw_payload));
    try std.testing.expect(!isNtlkPayload("NTL"));

    // 1. Save both NTLK-compressed and raw payloads, verify flags on load
    {
        const cache = try NvmePrefixCache.init(alloc, .{
            .dir_path = dir_path,
            .max_disk_gb = 1.0,
            .min_tokens = 32,
            .spawn_writer_thread = false,
        }, id);
        defer cache.deinit();

        try std.testing.expect(try cache.saveSync(&ntlk_toks, &ntlk_payload, 1, 1, 0));
        try std.testing.expect(try cache.saveSync(&raw_toks, &raw_payload, 1, 1, 0));

        var hit_ntlk = cache.findAndLoadLongestPrefix(&ntlk_toks, 1, 1, 0, true) orelse return error.ExpectedNtlkHit;
        defer hit_ntlk.deinit(alloc);
        try std.testing.expect(hit_ntlk.isCompressedNtlk());
        try std.testing.expect((hit_ntlk.header_flags & HEADER_FLAG_COMPRESSED_NTLK) != 0);
        try std.testing.expect((hit_ntlk.header_flags & HEADER_FLAG_HAS_QSA) != 0);
        try std.testing.expectEqualSlices(u8, &ntlk_payload, hit_ntlk.payload);

        var hit_raw = cache.findAndLoadLongestPrefix(&raw_toks, 1, 1, 0, true) orelse return error.ExpectedRawHit;
        defer hit_raw.deinit(alloc);
        try std.testing.expect(!hit_raw.isCompressedNtlk());
        try std.testing.expectEqual(@as(u32, 0), hit_raw.header_flags & HEADER_FLAG_COMPRESSED_NTLK);
        try std.testing.expectEqualSlices(u8, &raw_payload, hit_raw.payload);
    }

    // 2. Inspect on-disk CheckpointHeader directly to confirm HEADER_FLAG_COMPRESSED_NTLK persisted in CRC64-verified header
    {
        var ntlk_headers_found: usize = 0;
        var raw_headers_found: usize = 0;
        var it = tmp_dir.dir.iterate();
        while (try it.next()) |e| {
            if (!std.mem.endsWith(u8, e.name, FILE_EXT)) continue;
            var f = try tmp_dir.dir.openFile(e.name, .{});
            defer f.close();
            var hdr_raw: [HEADER_SIZE]u8 = undefined;
            try std.testing.expectEqual(@as(usize, HEADER_SIZE), try f.readAll(&hdr_raw));
            const hdr = try CheckpointHeader.deserializeAndVerify(&hdr_raw);
            if ((hdr.flags & HEADER_FLAG_COMPRESSED_NTLK) != 0) {
                ntlk_headers_found += 1;
            } else {
                raw_headers_found += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 1), ntlk_headers_found);
        try std.testing.expectEqual(@as(usize, 1), raw_headers_found);
    }

    // 3. Reopen cache from disk -> HEADER_FLAG_COMPRESSED_NTLK and BLAKE3/XXH64 payload integrity survive restart
    {
        const cache2 = try NvmePrefixCache.init(alloc, .{
            .dir_path = dir_path,
            .max_disk_gb = 1.0,
            .min_tokens = 32,
            .spawn_writer_thread = false,
        }, id);
        defer cache2.deinit();

        var hit_ntlk2 = cache2.findAndLoadLongestPrefix(&ntlk_toks, 1, 1, 0, true) orelse return error.ExpectedNtlkRestartHit;
        defer hit_ntlk2.deinit(alloc);
        try std.testing.expect(hit_ntlk2.isCompressedNtlk());
        try std.testing.expectEqualSlices(u8, &ntlk_payload, hit_ntlk2.payload);

        var hit_raw2 = cache2.findAndLoadLongestPrefix(&raw_toks, 1, 1, 0, true) orelse return error.ExpectedRawRestartHit;
        defer hit_raw2.deinit(alloc);
        try std.testing.expect(!hit_raw2.isCompressedNtlk());
        try std.testing.expectEqualSlices(u8, &raw_payload, hit_raw2.payload);
    }
}

test "NvmePrefixCache DiskEntry fast-reject distinguishes last_tok, mid_tok, and exact_tok_xxh64 mismatches" {
    const alloc = std.testing.allocator;
    var tmp_dir = std.testing.tmpDir(.{});
    defer tmp_dir.cleanup();
    const dir_path = try tmp_dir.dir.realpathAlloc(alloc, ".");
    defer alloc.free(dir_path);

    const id = makeTestIdentity(.nvfp4, false, 0);
    const cache = try NvmePrefixCache.init(alloc, .{
        .dir_path = dir_path,
        .max_disk_gb = 1.0,
        .min_tokens = 32,
        .spawn_writer_thread = false,
    }, id);
    defer cache.deinit();

    var base: [64]i32 = undefined;
    for (&base, 0..) |*t, i| t.* = @intCast(1000 + i);
    const pay = [_]u8{0x5A} ** 4096;
    try std.testing.expect(try cache.saveSync(&base, &pay, 1, 1, 0));

    // Exact match hits
    try std.testing.expect(cache.hasKeyVis(&base, 1, 1, 0, &.{}));

    // Mismatch at last_tok rejected
    var diff_last = base;
    diff_last[63] += 1;
    try std.testing.expect(!cache.hasKeyVis(&diff_last, 1, 1, 0, &.{}));
    try std.testing.expect(cache.findAndLoadLongestPrefix(&diff_last, 1, 1, 0, true) == null);

    // Mismatch at mid_tok rejected
    var diff_mid = base;
    diff_mid[32] += 1;
    try std.testing.expect(!cache.hasKeyVis(&diff_mid, 1, 1, 0, &.{}));
    try std.testing.expect(cache.findAndLoadLongestPrefix(&diff_mid, 1, 1, 0, true) == null);

    // Same last_tok and mid_tok but different early token rejected via exact_tok_xxh64
    var diff_early = base;
    diff_early[1] += 1;
    try std.testing.expect(!cache.hasKeyVis(&diff_early, 1, 1, 0, &.{}));
    try std.testing.expect(cache.findAndLoadLongestPrefix(&diff_early, 1, 1, 0, true) == null);

    // Strict prefix hit works and mismatch on prefix tail rejects
    var ext_ok: [80]i32 = undefined;
    @memcpy(ext_ok[0..64], &base);
    for (64..80) |i| ext_ok[i] = @intCast(9000 + i);
    try std.testing.expect(cache.hasStrictPrefixVis(&ext_ok, 1, 1, 0, &.{}));
    var ext_hit = cache.findAndLoadLongestPrefix(&ext_ok, 1, 1, 0, false) orelse return error.ExpectedPrefixHit;
    defer ext_hit.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 64), ext_hit.n_tokens);

    var ext_bad = ext_ok;
    ext_bad[32] += 1;
    try std.testing.expect(!cache.hasStrictPrefixVis(&ext_bad, 1, 1, 0, &.{}));
    try std.testing.expect(cache.findAndLoadLongestPrefix(&ext_bad, 1, 1, 0, false) == null);
}

test "Hyper-Prefix: VoI gating blocks prefetch when VMM headroom < 1.25x or low return probability" {
    const cfg = HyperPrefixConfig{ .enabled = true };
    const raw: u64 = 100 * 1024 * 1024; // 100 MiB

    // 1. VMM headroom < 1.25x (124.9 MiB < 125 MiB) MUST block even on tool_calls (p_ret = 0.90)
    const d_tight = evaluatePrefetchVoI(cfg, .{
        .trigger = .tool_calls,
        .elapsed_sec = 0.5,
        .io_bytes = 50 * 1024 * 1024,
        .raw_bytes = raw,
        .free_vmm_bytes = 125 * 1024 * 1024 - 1,
    });
    try std.testing.expect(!d_tight.should_prefetch);
    try std.testing.expect(!d_tight.has_vmm_headroom);
    try std.testing.expectEqual(VoIRejectReason.insufficient_vmm_headroom, d_tight.reject_reason);

    // 2. Exact 1.25x headroom + tool_calls/tool_use/session_header -> VoI > 0, ALLOWS prefetch!
    for ([_]PrefetchTrigger{ .tool_calls, .tool_use, .session_header }) |trig| {
        const d_ok = evaluatePrefetchVoI(cfg, .{
            .trigger = trig,
            .elapsed_sec = 1.0,
            .io_bytes = 50 * 1024 * 1024,
            .raw_bytes = raw,
            .free_vmm_bytes = 125 * 1024 * 1024,
        });
        try std.testing.expect(d_ok.should_prefetch);
        try std.testing.expect(d_ok.has_vmm_headroom);
        try std.testing.expect(d_ok.voi_sec > 0.0);
        try std.testing.expectEqual(VoIRejectReason.none, d_ok.reject_reason);
    }

    // 3. Normal stop (p_ret = 0.15 < 0.35) or stale elapsed time (120s decay) -> VoI <= 0, BLOCKS!
    const d_norm = evaluatePrefetchVoI(cfg, .{
        .trigger = .normal_stop,
        .elapsed_sec = 0.0,
        .io_bytes = 50 * 1024 * 1024,
        .raw_bytes = raw,
        .free_vmm_bytes = 500 * 1024 * 1024,
    });
    try std.testing.expect(!d_norm.should_prefetch);
    try std.testing.expectEqual(VoIRejectReason.low_voi, d_norm.reject_reason);

    const d_stale = evaluatePrefetchVoI(cfg, .{
        .trigger = .tool_calls,
        .elapsed_sec = 120.0,
        .io_bytes = 50 * 1024 * 1024,
        .raw_bytes = raw,
        .free_vmm_bytes = 500 * 1024 * 1024,
    });
    try std.testing.expect(!d_stale.should_prefetch);
    try std.testing.expectEqual(VoIRejectReason.low_voi, d_stale.reject_reason);

    // 4. Default-OFF config blocks all prefetches cleanly
    const d_off = evaluatePrefetchVoI(.{}, .{
        .trigger = .tool_calls,
        .io_bytes = 4096,
        .raw_bytes = 4096,
        .free_vmm_bytes = 1024 * 1024 * 1024,
    });
    try std.testing.expect(!d_off.should_prefetch);
    try std.testing.expectEqual(VoIRejectReason.disabled, d_off.reject_reason);
}

test "Hyper-Prefix: async O_DIRECT/DONTNEED/F_NOCACHE prefetcher stages bit-exact NTRPCK01 and fails closed on CRC/BLAKE3 corruption" {
    const alloc = std.testing.allocator;
    var tmp_dir = std.testing.tmpDir(.{ .iterate = true });
    defer tmp_dir.cleanup();
    const dir_path = try tmp_dir.dir.realpathAlloc(alloc, ".");
    defer alloc.free(dir_path);

    const id = makeTestIdentity(.nvfp4, true, 0);
    const cache = try NvmePrefixCache.init(alloc, .{
        .dir_path = dir_path,
        .max_disk_gb = 1.0,
        .min_tokens = 32,
        .spawn_writer_thread = false,
    }, id);
    defer cache.deinit();

    var toks_a: [64]i32 = undefined;
    var toks_b: [64]i32 = undefined;
    for (0..64) |i| {
        toks_a[i] = @intCast(1000 + i);
        toks_b[i] = @intCast(5000 + i);
    }
    // Non-page-multiple payload length (5000 B) tests exact alignment handling on O_DIRECT / fallback!
    var pay_a: [5000]u8 = undefined;
    for (&pay_a, 0..) |*b, i| b.* = @truncate((i *% 53) ^ 0x6D);
    var pay_b: [8192]u8 = undefined;
    @memcpy(pay_b[0..4], "NTLK");
    for (pay_b[4..], 0..) |*b, i| b.* = @truncate((i *% 31) ^ 0x2B);

    try std.testing.expect(try cache.saveSync(&toks_a, &pay_a, 1, 1, 0));
    try std.testing.expect(try cache.saveSync(&toks_b, &pay_b, 1, 1, 0));

    const prefetcher = try HyperPrefixPrefetcher.init(alloc, cache, .{
        .enabled = true,
        .min_vmm_headroom_ratio = 1.25,
        .prefer_o_direct = true,
        .spawn_worker_thread = true,
    });
    defer prefetcher.deinit();

    // 1. Tight VMM headroom (< 1.25 * 5000 = 6250 B) MUST reject scheduling!
    try std.testing.expectEqual(
        ScheduleOutcome.blocked_vmm_headroom,
        prefetcher.schedulePrefetch(&toks_a, 1, 1, 0, .tool_calls, 0.2, 6249),
    );
    try std.testing.expectEqual(@as(u64, 1), prefetcher.stats().blocked_vmm_headroom);

    // 2. Sufficient VMM headroom (>= 1.25x) on tool_calls schedules async background read
    try std.testing.expectEqual(
        ScheduleOutcome.enqueued,
        prefetcher.schedulePrefetch(&toks_a, 1, 1, 0, .tool_calls, 0.2, 1024 * 1024),
    );
    // Duplicate schedule while queued/staged is deduplicated
    prefetcher.flushPending();
    try std.testing.expectEqual(
        ScheduleOutcome.already_staged_or_queued,
        prefetcher.schedulePrefetch(&toks_a, 1, 1, 0, .tool_use, 0.2, 1024 * 1024),
    );

    const st_after = prefetcher.stats();
    try std.testing.expectEqual(@as(u64, 1), st_after.completed);
    try std.testing.expectEqual(@as(usize, 1), st_after.staged_entries);
    try std.testing.expectEqual(@as(usize, pay_a.len), st_after.staged_bytes);
    // Confirm a clean no-double-buffer read path executed (O_DIRECT, fadvise DONTNEED, or macOS F_NOCACHE)
    try std.testing.expect(
        (st_after.o_direct_reads + st_after.fadvise_dontneed_reads + st_after.f_nocache_reads + st_after.buffered_fallback_reads) == 1,
    );

    // 3. Consume staged prefix (zero disk I/O) on extended prompt -> bit-exact payload + PAGE_ALIGN pointer!
    var extended: [80]i32 = undefined;
    @memcpy(extended[0..64], &toks_a);
    for (64..80) |i| extended[i] = @intCast(9000 + i);
    var staged_hit = prefetcher.takeStagedLongestPrefix(&extended, 1, 1, 0, false) orelse return error.ExpectedStagedHit;
    defer staged_hit.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 64), staged_hit.n_tokens);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(staged_hit.payload.ptr) % PAGE_ALIGN);
    try std.testing.expectEqualSlices(u8, &pay_a, staged_hit.payload);
    try std.testing.expectEqual(@as(u64, 1), prefetcher.stats().staged_hits);

    // 4. Corrupt payload of toks_b on disk -> prefetcher MUST fail closed on BLAKE3/XXH64 and NEVER stage!
    {
        const b_b3 = hashTokensBlake3(&toks_b);
        const zero_vh = [_]u8{0} ** 32;
        const b_name = try NvmePrefixCache.makeFileName(alloc, &b_b3, &zero_vh, 1, 1, 0, toks_b.len);
        defer alloc.free(b_name);
        var f = try tmp_dir.dir.openFile(b_name, .{ .mode = .read_write });
        defer f.close();
        const sz = (try f.stat()).size;
        try f.seekTo(sz - 19);
        var byte_buf: [1]u8 = undefined;
        _ = try f.readAll(&byte_buf);
        byte_buf[0] ^= 0xFF;
        try f.seekTo(sz - 19);
        try f.writeAll(&byte_buf);
    }

    try std.testing.expectEqual(
        ScheduleOutcome.enqueued,
        prefetcher.schedulePrefetch(&toks_b, 1, 1, 0, .session_header, 0.0, 1024 * 1024),
    );
    prefetcher.flushPending();
    try std.testing.expect(prefetcher.takeStagedLongestPrefix(&toks_b, 1, 1, 0, true) == null);
    try std.testing.expectEqual(@as(u64, 1), prefetcher.stats().corrupt_rejects);
    try std.testing.expectEqual(@as(usize, 0), prefetcher.stats().staged_entries);

    // 5. Corrupt header CRC-64 of toks_a on disk -> fail closed on HeaderCrcMismatch!
    {
        const a_b3 = hashTokensBlake3(&toks_a);
        const zero_vh = [_]u8{0} ** 32;
        const a_name = try NvmePrefixCache.makeFileName(alloc, &a_b3, &zero_vh, 1, 1, 0, toks_a.len);
        defer alloc.free(a_name);
        var f = try tmp_dir.dir.openFile(a_name, .{ .mode = .read_write });
        defer f.close();
        try f.seekTo(2048);
        var byte_buf: [1]u8 = undefined;
        _ = try f.readAll(&byte_buf);
        byte_buf[0] ^= 0x01;
        try f.seekTo(2048);
        try f.writeAll(&byte_buf);
    }
    try std.testing.expectEqual(
        ScheduleOutcome.enqueued,
        prefetcher.schedulePrefetch(&toks_a, 1, 1, 0, .tool_calls, 0.0, 1024 * 1024),
    );
    prefetcher.flushPending();
    try std.testing.expect(prefetcher.takeStagedLongestPrefix(&toks_a, 1, 1, 0, true) == null);
    try std.testing.expectEqual(@as(u64, 2), prefetcher.stats().corrupt_rejects);

    // 6. Composite key dedup (P2-4): identical tokens with distinct yarn_tier / loop_passes MUST both schedule!
    var toks_c: [64]i32 = undefined;
    for (&toks_c, 0..) |*t, i| t.* = @intCast(500 + i);
    var pay_c: [4096]u8 = undefined;
    for (&pay_c, 0..) |*b, i| b.* = @truncate((i *% 23) ^ 0x2D);
    try std.testing.expect(try cache.saveSync(&toks_c, &pay_c, 0, 1, 0));
    try std.testing.expect(try cache.saveSync(&toks_c, &pay_c, 1, 1, 0));

    // Pause background reads by spawning a non-worker prefetcher so both jobs sit in q_jobs simultaneously!
    const pf_q = try HyperPrefixPrefetcher.init(alloc, cache, .{
        .enabled = true,
        .spawn_worker_thread = false,
    });
    defer pf_q.deinit();
    try std.testing.expectEqual(
        ScheduleOutcome.enqueued,
        pf_q.schedulePrefetch(&toks_c, 0, 1, 0, .tool_calls, 0.0, 1024 * 1024),
    );
    // Exact duplicate composite key is deduped
    try std.testing.expectEqual(
        ScheduleOutcome.already_staged_or_queued,
        pf_q.schedulePrefetch(&toks_c, 0, 1, 0, .tool_calls, 0.0, 1024 * 1024),
    );
    // Different yarn_tier (1 vs 0) with identical tokens MUST NOT be deduped!
    try std.testing.expectEqual(
        ScheduleOutcome.enqueued,
        pf_q.schedulePrefetch(&toks_c, 1, 1, 0, .tool_calls, 0.0, 1024 * 1024),
    );

    // 7. P2-2: Header claiming payload_bytes > max_bytes_cap OR > actual fstat file size MUST fail closed BEFORE allocation!
    {
        const c_b3 = hashTokensBlake3(&toks_c);
        const zero_vh = [_]u8{0} ** 32;
        const c_name = try NvmePrefixCache.makeFileName(alloc, &c_b3, &zero_vh, 0, 1, 0, toks_c.len);
        defer alloc.free(c_name);

        var f = try tmp_dir.dir.openFile(c_name, .{ .mode = .read_write });
        defer f.close();
        var hdr_bytes: [HEADER_SIZE]u8 = undefined;
        _ = try f.preadAll(&hdr_bytes, 0);
        const orig_hdr = try CheckpointHeader.deserializeAndVerify(&hdr_bytes);
        const exp_fp = orig_hdr.model_fingerprint_hash;

        // (a) Claiming payload_bytes > max_bytes_cap (10 GiB > 1 GiB) -> PayloadTooLarge before alignedAlloc
        var bad_cap_hdr = orig_hdr;
        bad_cap_hdr.payload_bytes = 10 * 1024 * 1024 * 1024;
        bad_cap_hdr.serialize(&hdr_bytes);
        try f.pwriteAll(&hdr_bytes, 0);
        try std.testing.expectError(
            error.PayloadTooLarge,
            cache.readAndVerifyFileDirect(c_name, &id, &exp_fp, toks_c.len, &c_b3, &zero_vh, 0, 1, 0, true),
        );

        // (b) Claiming payload_bytes within max_bytes_cap (128 KiB) but larger than ~8 KiB file -> TruncatedPayload before alignedAlloc
        var bad_sz_hdr = orig_hdr;
        bad_sz_hdr.payload_bytes = 128 * 1024;
        bad_sz_hdr.serialize(&hdr_bytes);
        try f.pwriteAll(&hdr_bytes, 0);
        try std.testing.expectError(
            error.TruncatedPayload,
            cache.readAndVerifyFileDirect(c_name, &id, &exp_fp, toks_c.len, &c_b3, &zero_vh, 0, 1, 0, true),
        );
    }
}
