// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_mflash_io.zig -- Wave 11 (:8086 Superluminal ONLY) Aligned O_DIRECT
//                          4 KiB Sector Ring & 2 MiB NVMe KV Slab Pager
// =============================================================================
// Replaces the in-memory stub with real 4 KiB-aligned O_DIRECT pread/pwrite
// I/O (clean fallback to buffered pread/pwrite when filesystem rejects O_DIRECT,
// e.g. tmpfs; F_NOCACHE on Darwin), Castagnoli CRC32C header + payload checks
// byte-for-byte compatible with `GlimmerNvmeKvPager` (`strata_glimmer_qsa_4m.cuh`),
// explicit `disk_cap_bytes` + `statvfs` free-space safety checks, bounded LRU
// hot-slab cache with Sink-0 + active-tail protection, prefetch planning, and
// strict fail-closed `:8085` lossless firewall enforcement.
// =============================================================================

const std = @import("std");
const builtin = @import("builtin");
const cabi = @import("cabi.zig");
const hyperdrive = @import("hyperdrive.zig");

pub const PAGE_BYTES_4K: usize = 4096;
pub const DIRECT_ALIGN: usize = 4096;
pub const SLAB_BYTES: usize = 2 * 1024 * 1024; // 2 MiB VMM KV slab
pub const SLAB_HEADER_PAGE_BYTES: usize = 4096; // 4 KiB header page (64B header + pad)
pub const SLAB_DISK_STRIDE: usize = SLAB_HEADER_PAGE_BYTES + SLAB_BYTES; // 2,101,248 B

pub const NVME_SLAB_MAGIC: u32 = 0x4751_3453; // "GQ4S" (matches glimmer_qsa4m::kNvmeSlabMagic)
pub const TIER_MAGIC_ORBS: u32 = 0x4F52_4253; // "ORBS" (matches glimmer_qsa4m::kQsa4MTierMagic)
pub const TOKENS_PER_L1_BLK: u32 = 32;
pub const BYTES_PER_TOK_NVFP4: u64 = 3744; // 13L * 2H * 144 B/tok/head
pub const BYTES_PER_L1_BLK: usize = 119_808; // 32 * 3,744 B = 117 KiB/L1 block
pub const MAX_4M_L1_BLKS: u32 = 131_072;
pub const MAX_100M_L1_BLKS: u32 = 3_125_000;
pub const MAX_SLOTS_TRACK: usize = 64;

pub const IO_OP_READ_4K: u32 = 1 << 0;
pub const IO_OP_WRITE_4K: u32 = 1 << 1;

pub const IoBackendMode = enum(i32) {
    off = 0,
    io_uring = 1,
    gds_cufile = 2,
    odirect_fallback = 3,
    odirect = 4,
};

pub const ResidencyPolicy = enum(u8) {
    pure_lru = 0,
    sink_importance = 1,
};

pub const MFlashIoError = error{
    SuperluminalFlagOnLosslessServer,
    InvalidRingLayout,
    InvalidConfig,
    InvalidDirectory,
    InsufficientDiskSpace,
    SpillCapacityExceeded,
    NotSpilled,
    CorruptCrc,
    IoFailed,
    OutOfMemory,
};

pub const MFlashIoConfig = struct {
    hyperdrive_tier: hyperdrive.Tier = .lossless,
    deterministic: bool = false,
    no_graphs: bool = false,
    tier_commit_hash: u64 = 0,
    max_nvme_bytes: u64 = 4 * 1024 * 1024 * 1024,
    use_gds_if_avail: bool = false,
    try_o_direct: bool = true,
    unlink_on_destroy: bool = true,
};

/// 64B per-slab metadata header stored at byte 0 of the 4 KiB header page.
/// Exact byte-for-byte mirror of `glimmer_qsa4m::GlimmerNvmeSlabHeader`
/// (`engines/glimmer/strata_glimmer_qsa_4m.cuh`).
pub const SlabHeader = extern struct {
    magic: u32 = NVME_SLAB_MAGIC, // [0]
    tier_magic: u32 = 0, // [4]
    slot_id: i32 = 0, // [8]
    slab_idx: u32 = 0, // [12]
    tier_hash: u64 = 0, // [16]
    payload_bytes: u32 = @intCast(SLAB_BYTES), // [24]
    crc32c_val: u32 = 0, // [28]
    generation: u64 = 0, // [32]
    header_crc32c: u32 = 0, // [40] CRC32C over bytes [0..40)
    reserved: [5]u32 = [_]u32{0} ** 5, // [44..63]
};

comptime {
    std.debug.assert(@sizeOf(SlabHeader) == 64);
    std.debug.assert(@offsetOf(SlabHeader, "magic") == 0);
    std.debug.assert(@offsetOf(SlabHeader, "tier_magic") == 4);
    std.debug.assert(@offsetOf(SlabHeader, "slot_id") == 8);
    std.debug.assert(@offsetOf(SlabHeader, "slab_idx") == 12);
    std.debug.assert(@offsetOf(SlabHeader, "tier_hash") == 16);
    std.debug.assert(@offsetOf(SlabHeader, "payload_bytes") == 24);
    std.debug.assert(@offsetOf(SlabHeader, "crc32c_val") == 28);
    std.debug.assert(@offsetOf(SlabHeader, "generation") == 32);
    std.debug.assert(@offsetOf(SlabHeader, "header_crc32c") == 40);
    std.debug.assert(@offsetOf(SlabHeader, "reserved") == 44);
}

/// Strict fail-closed firewall predicate: MFlashKV async NVMe I/O is ONLY permitted
/// on `:8086` Superluminal (non-deterministic, CUDA graphs enabled, non-zero commit hash).
pub fn validateSuperluminalOnly(cfg: MFlashIoConfig) MFlashIoError!void {
    if (cfg.hyperdrive_tier != .superluminal or
        cfg.deterministic or
        cfg.no_graphs or
        cfg.tier_commit_hash == 0)
    {
        return error.SuperluminalFlagOnLosslessServer;
    }
}

/// Comptime-generated 256-entry Castagnoli CRC32C table (polynomial 0x82F63B78).
/// Bit-exact with `glimmer_qsa4m::nvme_detail::crc32c_compute`.
const crc32c_table: [256]u32 = blk: {
    @setEvalBranchQuota(10_000);
    var t: [256]u32 = undefined;
    for (0..256) |i| {
        var c: u32 = @intCast(i);
        for (0..8) |_| {
            c = if ((c & 1) != 0) 0x82F6_3B78 ^ (c >> 1) else (c >> 1);
        }
        t[i] = c;
    }
    break :blk t;
};

/// Castagnoli CRC32C (polynomial 0x82F63B78) for 4 KiB sector and 2 MiB slab integrity checks.
pub fn crc32c(data: []const u8) u32 {
    var crc: u32 = 0xFFFF_FFFF;
    for (data) |byte| {
        const idx: usize = @intCast((crc ^ @as(u32, byte)) & 0xFF);
        crc = crc32c_table[idx] ^ (crc >> 8);
    }
    return ~crc;
}

pub fn coldNvfp4RawBytes(n_tokens: u64) u64 {
    return n_tokens *| BYTES_PER_TOK_NVFP4;
}

pub fn coldNvfp4L1AlignedDiskBytes(n_tokens: u64) u64 {
    const blks_per_slab: u64 = @intCast(SLAB_BYTES / BYTES_PER_L1_BLK); // 17
    const l1_blks: u64 = (n_tokens +| (TOKENS_PER_L1_BLK - 1)) / TOKENS_PER_L1_BLK;
    const slabs: u64 = (l1_blks +| (blks_per_slab - 1)) / blks_per_slab;
    return slabs *| @as(u64, SLAB_DISK_STRIDE);
}

// =============================================================================
// Platform statvfs & Direct File I/O Helpers
// =============================================================================

const DarwinStatVfs = extern struct {
    f_bsize: c_ulong,
    f_frsize: c_ulong,
    f_blocks: u32,
    f_bfree: u32,
    f_bavail: u32,
    f_files: u32,
    f_ffree: u32,
    f_favail: u32,
    f_fsid: c_ulong,
    f_flag: c_ulong,
    f_namemax: c_ulong,
};

const LinuxStatVfs = extern struct {
    f_bsize: c_ulong,
    f_frsize: c_ulong,
    f_blocks: u64,
    f_bfree: u64,
    f_bavail: u64,
    f_files: u64,
    f_ffree: u64,
    f_favail: u64,
    f_fsid: c_ulong,
    f_flag: c_ulong,
    f_namemax: c_ulong,
    __f_spare: [6]c_int,
};

comptime {
    if (builtin.os.tag == .macos) {
        std.debug.assert(@sizeOf(DarwinStatVfs) == 64);
        std.debug.assert(@offsetOf(DarwinStatVfs, "f_bsize") == 0);
        std.debug.assert(@offsetOf(DarwinStatVfs, "f_frsize") == 8);
        std.debug.assert(@offsetOf(DarwinStatVfs, "f_bavail") == 24);
    } else if (builtin.os.tag == .linux and @sizeOf(c_ulong) == 8) {
        std.debug.assert(@sizeOf(LinuxStatVfs) == 112);
        std.debug.assert(@offsetOf(LinuxStatVfs, "f_bavail") == 32);
    }
}

extern "c" fn statvfs(path: [*:0]const u8, buf: *anyopaque) c_int;
extern "c" fn getpid() c_int;
extern "c" fn geteuid() std.posix.uid_t;
extern "c" fn pread(fd: c_int, buf: *anyopaque, count: usize, offset: i64) isize;
extern "c" fn pwrite(fd: c_int, buf: *const anyopaque, count: usize, offset: i64) isize;

fn currentEuid() std.posix.uid_t {
    if (builtin.os.tag == .linux) return std.os.linux.geteuid();
    return geteuid();
}

/// Validates and opens (creating with `0o700` if absent) a spill directory using
/// `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`, enforcing `S_ISDIR`, `st.uid == geteuid()`,
/// and non-group/world-writable permissions (`(st.mode & 0o022) == 0`).
pub fn openSecureSpillDir(dir_path: []const u8) MFlashIoError!std.posix.fd_t {
    if (dir_path.len == 0 or dir_path.len >= 4000) return error.InvalidDirectory;
    const norm_dir = std.mem.trimRight(u8, dir_path, "/");
    if (norm_dir.len == 0) return error.InvalidDirectory;
    for (norm_dir) |c| {
        if (c <= 0x1F or c == 0x7F or c == '\\') return error.InvalidDirectory;
    }
    var segs = std.mem.splitScalar(u8, norm_dir, '/');
    while (segs.next()) |seg| {
        if (std.mem.eql(u8, seg, "..")) return error.InvalidDirectory;
    }

    std.posix.mkdir(norm_dir, 0o700) catch |err| switch (err) {
        error.PathAlreadyExists => {},
        error.FileNotFound => {
            if (std.fs.path.dirname(norm_dir)) |parent| {
                std.fs.cwd().makePath(parent) catch return error.InvalidDirectory;
            }
            std.posix.mkdir(norm_dir, 0o700) catch |mk_err| switch (mk_err) {
                error.PathAlreadyExists => {},
                else => return error.InvalidDirectory,
            };
        },
        else => return error.InvalidDirectory,
    };

    var dir_flags: std.posix.O = .{
        .ACCMODE = .RDONLY,
        .DIRECTORY = true,
    };
    if (@hasField(std.posix.O, "NOFOLLOW")) dir_flags.NOFOLLOW = true;
    if (@hasField(std.posix.O, "CLOEXEC")) dir_flags.CLOEXEC = true;

    const dir_fd = std.posix.open(norm_dir, dir_flags, 0) catch return error.InvalidDirectory;
    errdefer std.posix.close(dir_fd);

    const st = std.posix.fstat(dir_fd) catch return error.InvalidDirectory;
    if (!std.posix.S.ISDIR(st.mode)) return error.InvalidDirectory;
    if (st.uid != currentEuid()) return error.InvalidDirectory;
    if ((st.mode & 0o022) != 0) return error.InvalidDirectory;
    return dir_fd;
}

const DARWIN_F_NOCACHE: c_int = 48;

var g_spill_nonce: std.atomic.Value(u64) = std.atomic.Value(u64).init(1);

/// Queries free bytes available to non-root callers on the filesystem hosting `dir_path`.
pub fn queryFreeSpaceBytes(dir_path: []const u8) ?u64 {
    if (dir_path.len == 0 or dir_path.len >= 4096) return null;
    var path_buf: [4096]u8 = undefined;
    @memcpy(path_buf[0..dir_path.len], dir_path);
    path_buf[dir_path.len] = 0;
    const path_z: [*:0]const u8 = @ptrCast(&path_buf);

    if (builtin.os.tag == .macos) {
        var vfs: DarwinStatVfs = std.mem.zeroes(DarwinStatVfs);
        if (statvfs(path_z, @ptrCast(&vfs)) != 0) return null;
        const bsize: u64 = @intCast(if (vfs.f_frsize != 0) vfs.f_frsize else vfs.f_bsize);
        if (bsize == 0) return null;
        return @as(u64, vfs.f_bavail) *| bsize;
    } else if (builtin.os.tag == .linux and @sizeOf(c_ulong) == 8) {
        var vfs: LinuxStatVfs = std.mem.zeroes(LinuxStatVfs);
        if (statvfs(path_z, @ptrCast(&vfs)) != 0) return null;
        const bsize: u64 = @intCast(if (vfs.f_frsize != 0) vfs.f_frsize else vfs.f_bsize);
        if (bsize == 0) return null;
        return vfs.f_bavail *| bsize;
    } else {
        return null;
    }
}

/// Computes a safe bounded disk cap (`80%` of free disk space, clamped to `default_cap`)
/// when no explicit cap is configured. Returns null if free space is below `min_floor`.
pub fn resolveSafeDiskCapBytes(dir_path: []const u8, default_cap: u64, min_floor: u64) ?u64 {
    const avail = queryFreeSpaceBytes(dir_path) orelse return default_cap;
    const safe_cap: u64 = (avail / 5) * 4;
    if (safe_cap < min_floor) return null;
    return @min(default_cap, safe_cap);
}

const OpenedSpillFile = struct {
    fd: std.posix.fd_t,
    path_buf: [4256]u8 = undefined,
    path_len: usize = 0,
    used_o_direct: bool = false,
    used_nocache: bool = false,
    unlinked: bool = false,

    fn pathSlice(self: *const OpenedSpillFile) []const u8 {
        return self.path_buf[0..self.path_len];
    }

    fn closeAndCleanup(self: *OpenedSpillFile, unlink_on_destroy: bool) void {
        if (self.fd >= 0) {
            std.posix.close(self.fd);
            self.fd = -1;
        }
        if (!self.unlinked and unlink_on_destroy and self.path_len > 0) {
            var z_buf: [4257]u8 = undefined;
            @memcpy(z_buf[0..self.path_len], self.path_buf[0..self.path_len]);
            z_buf[self.path_len] = 0;
            _ = std.c.unlink(@ptrCast(&z_buf));
            self.unlinked = true;
        }
    }
};

fn openDirectSpillFile(
    dir_path: []const u8,
    prefix: []const u8,
    try_o_direct: bool,
    unlink_on_destroy: bool,
) MFlashIoError!OpenedSpillFile {
    const dir_fd = try openSecureSpillDir(dir_path);
    defer std.posix.close(dir_fd);

    var out = OpenedSpillFile{ .fd = -1 };
    const nonce = g_spill_nonce.fetchAdd(1, .monotonic);
    const pid_val: i64 = @intCast(getpid());

    var name_buf: [256]u8 = undefined;
    const file_name_z = std.fmt.bufPrintZ(
        &name_buf,
        "{s}_{d}_{d}.slab",
        .{ prefix, pid_val, nonce },
    ) catch return error.InvalidDirectory;

    const full_path = std.fmt.bufPrintZ(
        &out.path_buf,
        "{s}/{s}",
        .{ std.mem.trimRight(u8, dir_path, "/"), file_name_z },
    ) catch return error.InvalidDirectory;
    out.path_len = full_path.len;

    var base_flags: std.posix.O = .{
        .ACCMODE = .RDWR,
        .CREAT = true,
        .EXCL = true,
    };
    if (@hasField(std.posix.O, "NOFOLLOW")) base_flags.NOFOLLOW = true;
    if (@hasField(std.posix.O, "CLOEXEC")) base_flags.CLOEXEC = true;

    if (try_o_direct and @hasField(std.posix.O, "DIRECT")) {
        var direct_flags = base_flags;
        direct_flags.DIRECT = true;
        if (std.posix.openatZ(dir_fd, file_name_z, direct_flags, 0o600)) |fd| {
            out.fd = fd;
            out.used_o_direct = true;
        } else |err| switch (err) {
            error.InvalidUtf8, error.NameTooLong, error.AccessDenied => return error.IoFailed,
            else => {
                // Clean fallback for tmpfs / filesystems that reject O_DIRECT at open().
                const fd = std.posix.openatZ(dir_fd, file_name_z, base_flags, 0o600) catch return error.IoFailed;
                out.fd = fd;
                out.used_o_direct = false;
            },
        }
    } else {
        const fd = std.posix.openatZ(dir_fd, file_name_z, base_flags, 0o600) catch return error.IoFailed;
        out.fd = fd;
        out.used_o_direct = false;
    }

    const fst = std.posix.fstat(out.fd) catch {
        std.posix.close(out.fd);
        out.fd = -1;
        return error.IoFailed;
    };
    if (!std.posix.S.ISREG(fst.mode)) {
        std.posix.close(out.fd);
        out.fd = -1;
        return error.IoFailed;
    }

    if (builtin.os.tag == .macos and try_o_direct) {
        if (std.c.fcntl(out.fd, DARWIN_F_NOCACHE, @as(c_int, 1)) == 0) {
            out.used_nocache = true;
        }
    }

    // Immediately unlink via unlinkat(dir_fd) -> anonymous open fd; zero plaintext KV survives SIGKILL.
    if (unlink_on_destroy) {
        if (std.posix.unlinkatZ(dir_fd, file_name_z, 0)) |_| {
            out.unlinked = true;
        } else |_| {}
    }

    return out;
}

fn pwriteFull(fd: std.posix.fd_t, buf: []const u8, off: i64, used_o_direct: bool) enum { ok, einval, err } {
    var done: usize = 0;
    while (done < buf.len) {
        const rc = pwrite(fd, @ptrCast(buf.ptr + done), buf.len - done, off + @as(i64, @intCast(done)));
        if (rc < 0) {
            const e = std.posix.errno(rc);
            if (e == .INTR) continue;
            if (e == .INVAL) return .einval;
            return .err;
        }
        if (rc == 0) return .err;
        const n: usize = @intCast(rc);
        if (used_o_direct and (n % DIRECT_ALIGN) != 0) return .einval;
        done += n;
    }
    return .ok;
}

fn pwriteWithDirectFallback(
    fd: std.posix.fd_t,
    buf: []const u8,
    off: i64,
    used_o_direct: *bool,
) bool {
    switch (pwriteFull(fd, buf, off, used_o_direct.*)) {
        .ok => return true,
        .err => return false,
        .einval => {
            if (used_o_direct.* and @hasField(std.posix.O, "DIRECT")) {
                const cur = std.c.fcntl(fd, std.posix.F.GETFL, @as(c_int, 0));
                if (cur >= 0) {
                    const direct_bit: c_int = @bitCast(std.posix.O{ .DIRECT = true });
                    if (std.c.fcntl(fd, std.posix.F.SETFL, cur & ~direct_bit) == 0) {
                        used_o_direct.* = false;
                        return pwriteFull(fd, buf, off, false) == .ok;
                    }
                }
            }
            return false;
        },
    }
}

fn preadFull(fd: std.posix.fd_t, buf: []u8, off: i64, used_o_direct: bool) bool {
    var done: usize = 0;
    while (done < buf.len) {
        const rc = pread(fd, @ptrCast(buf.ptr + done), buf.len - done, off + @as(i64, @intCast(done)));
        if (rc < 0) {
            const e = std.posix.errno(rc);
            if (e == .INTR) continue;
            return false;
        }
        if (rc == 0) return false; // Fail-closed on short read / EOF
        const n: usize = @intCast(rc);
        if (used_o_direct and (n % DIRECT_ALIGN) != 0) return false;
        done += n;
    }
    return true;
}

// =============================================================================
// 2 MiB Aligned O_DIRECT NVMe KV Slab Pager (mirrors GlimmerNvmeKvPager)
// =============================================================================

pub const SlabPagerConfig = struct {
    dir_path: []const u8,
    tier_magic: u32 = 0, // Fail-closed: must equal TIER_MAGIC_ORBS ("ORBS")
    tier_commit_hash: u64 = 0, // Fail-closed: must be non-zero
    disk_cap_bytes: u64 = 24 * 1024 * 1024 * 1024, // Explicit disk cap (24 GiB default)
    max_hot_slabs: usize = 256, // Bounded hot LRU cache (0 = write-through/no RAM cache)
    bytes_per_l1_blk: usize = BYTES_PER_L1_BLK,
    max_l1_blks: u32 = MAX_4M_L1_BLKS,
    try_o_direct: bool = true,
    unlink_on_destroy: bool = true,
    check_disk_free_space: bool = true,
    min_free_bytes: u64 = 0, // 0 => require disk_cap_bytes when check_disk_free_space=true
    residency_policy: ResidencyPolicy = .sink_importance,

    pub fn superluminal8086(
        dir_path: []const u8,
        commit_hash: u64,
        disk_cap_bytes: u64,
        max_hot_slabs: usize,
    ) SlabPagerConfig {
        return .{
            .dir_path = dir_path,
            .tier_magic = if (commit_hash != 0) TIER_MAGIC_ORBS else 0,
            .tier_commit_hash = commit_hash,
            .disk_cap_bytes = disk_cap_bytes,
            .max_hot_slabs = max_hot_slabs,
        };
    }
};

pub const SlabPagerStats = struct {
    slabs_spilled: u64 = 0,
    slabs_loaded: u64 = 0,
    slabs_prefetched: u64 = 0,
    hot_hits: u64 = 0,
    bytes_written: u64 = 0,
    bytes_read: u64 = 0,
    crc_errors: u64 = 0,
    io_errors: u64 = 0,
    disk_full_rejects: u64 = 0,
    sink_evictions_avoided: u64 = 0,
    used_o_direct: bool = false,
    used_nocache: bool = false,
    hot_slab_count: usize = 0,
    spilled_slab_count: usize = 0,
    max_disk_slots: u64 = 0,
};

fn packSlabKey(slot_id: i32, slab_idx: u32) u64 {
    const s_u: u64 = @as(u32, @bitCast(slot_id));
    return (s_u << 32) | @as(u64, slab_idx);
}

fn unpackSlabSlot(key: u64) i32 {
    return @bitCast(@as(u32, @truncate(key >> 32)));
}

fn unpackSlabIdx(key: u64) u32 {
    return @truncate(key & 0xFFFF_FFFF);
}

pub fn slabDiskOffset(dslot: u64) ?i64 {
    const max_off: u64 = @intCast(std.math.maxInt(i64));
    const stride: u64 = @intCast(SLAB_DISK_STRIDE);
    if (dslot > max_off / stride) return null;
    const off_u: u64 = dslot * stride;
    if (off_u > max_off - stride) return null;
    return @intCast(off_u);
}

const SlabMeta = struct {
    resident: bool = false,
    spilled: bool = false,
    dirty: bool = false,
    has_disk_slot: bool = false,
    disk_slot: u64 = 0,
    generation: u64 = 0,
    importance_score: f32 = 0.0,
    touch_tick: u64 = 0,
    data: ?[]align(DIRECT_ALIGN) u8 = null,
};

pub const DirectSlabPager = struct {
    allocator: std.mem.Allocator,
    cfg: SlabPagerConfig,
    file: OpenedSpillFile,
    bounce_buf: []align(DIRECT_ALIGN) u8,
    max_disk_slots: u64,
    next_disk_slot: u64 = 0,
    next_gen: u64 = 1,
    tick: u64 = 1,
    slabs: std.AutoHashMap(u64, SlabMeta),
    hot_order: std.ArrayList(u64), // index 0 = oldest LRU, last = newest MRU
    free_disk_slots: std.ArrayList(u64),
    stats_val: SlabPagerStats = .{},
    mu: std.Thread.Mutex = .{},

    pub fn init(allocator: std.mem.Allocator, cfg: SlabPagerConfig) MFlashIoError!DirectSlabPager {
        // Strict :8085 fail-closed gate: refuse without ORBS magic + non-zero commit hash.
        if (cfg.tier_magic != TIER_MAGIC_ORBS or cfg.tier_commit_hash == 0) {
            return error.SuperluminalFlagOnLosslessServer;
        }
        if (cfg.disk_cap_bytes < SLAB_DISK_STRIDE or cfg.dir_path.len == 0) {
            return error.InvalidConfig;
        }
        {
            const chk_fd = try openSecureSpillDir(cfg.dir_path);
            std.posix.close(chk_fd);
        }
        if (cfg.check_disk_free_space) {
            const req_free: u64 = if (cfg.min_free_bytes > 0) cfg.min_free_bytes else cfg.disk_cap_bytes;
            const avail = queryFreeSpaceBytes(cfg.dir_path) orelse return error.InsufficientDiskSpace;
            if (avail < req_free) return error.InsufficientDiskSpace;
        }
        const max_slots: u64 = cfg.disk_cap_bytes / @as(u64, SLAB_DISK_STRIDE);
        if (max_slots == 0) return error.InvalidConfig;

        const bounce = allocator.alignedAlloc(u8, DIRECT_ALIGN, SLAB_DISK_STRIDE) catch return error.OutOfMemory;
        errdefer allocator.free(bounce);
        @memset(bounce[0..SLAB_HEADER_PAGE_BYTES], 0);

        var file = try openDirectSpillFile(
            cfg.dir_path,
            "glimmer_qsa4m_nvme",
            cfg.try_o_direct,
            cfg.unlink_on_destroy,
        );
        errdefer file.closeAndCleanup(cfg.unlink_on_destroy);

        var norm_cfg = cfg;
        if (norm_cfg.bytes_per_l1_blk == 0) norm_cfg.bytes_per_l1_blk = BYTES_PER_L1_BLK;
        if (norm_cfg.max_l1_blks == 0) norm_cfg.max_l1_blks = MAX_4M_L1_BLKS;

        return .{
            .allocator = allocator,
            .cfg = norm_cfg,
            .file = file,
            .bounce_buf = bounce,
            .max_disk_slots = max_slots,
            .slabs = std.AutoHashMap(u64, SlabMeta).init(allocator),
            .hot_order = std.ArrayList(u64).init(allocator),
            .free_disk_slots = std.ArrayList(u64).init(allocator),
            .stats_val = .{
                .used_o_direct = file.used_o_direct,
                .used_nocache = file.used_nocache,
                .max_disk_slots = max_slots,
            },
        };
    }

    pub fn deinit(self: *DirectSlabPager) void {
        self.mu.lock();
        defer self.mu.unlock();
        var it = self.slabs.valueIterator();
        while (it.next()) |entry| {
            if (entry.data) |buf| {
                self.allocator.free(buf);
                entry.data = null;
            }
        }
        self.slabs.deinit();
        self.hot_order.deinit();
        self.free_disk_slots.deinit();
        self.file.closeAndCleanup(self.cfg.unlink_on_destroy);
        self.allocator.free(self.bounce_buf);
    }

    pub fn backingFd(self: *const DirectSlabPager) std.posix.fd_t {
        return self.file.fd;
    }

    pub fn usedODirect(self: *const DirectSlabPager) bool {
        return self.file.used_o_direct;
    }

    pub fn stats(self: *DirectSlabPager) SlabPagerStats {
        self.mu.lock();
        defer self.mu.unlock();
        var s = self.stats_val;
        s.used_o_direct = self.file.used_o_direct;
        s.used_nocache = self.file.used_nocache;
        s.hot_slab_count = self.hot_order.items.len;
        var sp: usize = 0;
        var it = self.slabs.valueIterator();
        while (it.next()) |e| {
            if (e.spilled) sp += 1;
        }
        s.spilled_slab_count = sp;
        s.max_disk_slots = self.max_disk_slots;
        return s;
    }

    pub fn isResident(self: *DirectSlabPager, slot_id: i32, slab_idx: u32) bool {
        if (slot_id < 0) return false;
        self.mu.lock();
        defer self.mu.unlock();
        const e = self.slabs.get(packSlabKey(slot_id, slab_idx)) orelse return false;
        return e.resident;
    }

    pub fn isSpilled(self: *DirectSlabPager, slot_id: i32, slab_idx: u32) bool {
        if (slot_id < 0) return false;
        self.mu.lock();
        defer self.mu.unlock();
        const e = self.slabs.get(packSlabKey(slot_id, slab_idx)) orelse return false;
        return e.spilled;
    }

    pub fn fileOffsetForSlab(self: *DirectSlabPager, slot_id: i32, slab_idx: u32) ?i64 {
        if (slot_id < 0) return null;
        self.mu.lock();
        defer self.mu.unlock();
        const e = self.slabs.get(packSlabKey(slot_id, slab_idx)) orelse return null;
        if (!e.has_disk_slot) return null;
        return slabDiskOffset(e.disk_slot);
    }

    pub fn recordSlabImportance(
        self: *DirectSlabPager,
        slot_id: i32,
        slab_idx: u32,
        score: f32,
        decay: f32,
    ) void {
        if (slot_id < 0) return;
        const safe_sc: f32 = if (std.math.isFinite(score) and score > 0.0) score else 0.0;
        const safe_d: f32 = if (std.math.isFinite(decay)) std.math.clamp(decay, 0.0, 1.0) else 0.875;
        self.mu.lock();
        defer self.mu.unlock();
        if (self.slabs.getPtr(packSlabKey(slot_id, slab_idx))) |e| {
            e.importance_score = safe_d * e.importance_score + safe_sc;
        }
    }

    fn allocDiskSlotLocked(self: *DirectSlabPager) MFlashIoError!u64 {
        if (self.free_disk_slots.pop()) |recycled| {
            return recycled;
        }
        if (self.next_disk_slot >= self.max_disk_slots) {
            self.stats_val.disk_full_rejects += 1;
            return error.SpillCapacityExceeded;
        }
        const slot = self.next_disk_slot;
        self.next_disk_slot += 1;
        return slot;
    }

    fn removeFromHotOrderLocked(self: *DirectSlabPager, key: u64) void {
        for (self.hot_order.items, 0..) |k, i| {
            if (k == key) {
                _ = self.hot_order.orderedRemove(i);
                return;
            }
        }
    }

    fn touchHotOrderLocked(self: *DirectSlabPager, key: u64) void {
        self.removeFromHotOrderLocked(key);
        self.hot_order.append(key) catch {};
    }

    fn writeSlabToDiskLocked(
        self: *DirectSlabPager,
        slot_id: i32,
        slab_idx: u32,
        payload: []const u8,
        evict_from_hot: bool,
    ) MFlashIoError!void {
        if (slot_id < 0 or payload.len != SLAB_BYTES) return error.InvalidConfig;
        const key = packSlabKey(slot_id, slab_idx);

        var dslot: u64 = 0;
        var allocated_new = false;
        if (self.slabs.getPtr(key)) |existing| {
            if (existing.has_disk_slot) {
                dslot = existing.disk_slot;
            } else {
                dslot = try self.allocDiskSlotLocked();
                allocated_new = true;
            }
        } else {
            dslot = try self.allocDiskSlotLocked();
            allocated_new = true;
        }

        const off = slabDiskOffset(dslot) orelse {
            if (allocated_new) self.free_disk_slots.append(dslot) catch {};
            self.stats_val.io_errors += 1;
            return error.IoFailed;
        };

        @memcpy(self.bounce_buf[SLAB_HEADER_PAGE_BYTES..SLAB_DISK_STRIDE], payload);
        const gen = self.next_gen;
        self.next_gen += 1;
        const payload_crc = crc32c(self.bounce_buf[SLAB_HEADER_PAGE_BYTES..SLAB_DISK_STRIDE]);

        var hdr = SlabHeader{
            .magic = NVME_SLAB_MAGIC,
            .tier_magic = self.cfg.tier_magic,
            .slot_id = slot_id,
            .slab_idx = slab_idx,
            .tier_hash = self.cfg.tier_commit_hash,
            .payload_bytes = @intCast(SLAB_BYTES),
            .crc32c_val = payload_crc,
            .generation = gen,
            .header_crc32c = 0,
        };
        const hdr_bytes = std.mem.asBytes(&hdr);
        hdr.header_crc32c = crc32c(hdr_bytes[0..@offsetOf(SlabHeader, "header_crc32c")]);

        @memset(self.bounce_buf[0..SLAB_HEADER_PAGE_BYTES], 0);
        @memcpy(self.bounce_buf[0..@sizeOf(SlabHeader)], std.mem.asBytes(&hdr));

        if (!pwriteWithDirectFallback(self.file.fd, self.bounce_buf, off, &self.file.used_o_direct)) {
            if (allocated_new) self.free_disk_slots.append(dslot) catch {};
            self.stats_val.io_errors += 1;
            return error.IoFailed;
        }

        const gop = self.slabs.getOrPut(key) catch {
            if (allocated_new) self.free_disk_slots.append(dslot) catch {};
            return error.OutOfMemory;
        };
        if (!gop.found_existing) {
            gop.value_ptr.* = .{};
        }
        gop.value_ptr.has_disk_slot = true;
        gop.value_ptr.disk_slot = dslot;
        gop.value_ptr.generation = gen;
        gop.value_ptr.spilled = true;
        gop.value_ptr.dirty = false;
        if (evict_from_hot) {
            if (gop.value_ptr.resident) {
                self.removeFromHotOrderLocked(key);
                gop.value_ptr.resident = false;
            }
            if (gop.value_ptr.data) |buf| {
                self.allocator.free(buf);
                gop.value_ptr.data = null;
            }
        }

        self.stats_val.slabs_spilled += 1;
        self.stats_val.bytes_written += SLAB_DISK_STRIDE;
        self.stats_val.used_o_direct = self.file.used_o_direct;
    }

    fn readVerifySlabLocked(
        self: *DirectSlabPager,
        slot_id: i32,
        slab_idx: u32,
        entry: *const SlabMeta,
    ) MFlashIoError!void {
        const off = slabDiskOffset(entry.disk_slot) orelse {
            self.stats_val.io_errors += 1;
            return error.IoFailed;
        };
        if (!preadFull(self.file.fd, self.bounce_buf, off, self.file.used_o_direct)) {
            self.stats_val.io_errors += 1;
            return error.IoFailed;
        }

        var hdr: SlabHeader = undefined;
        @memcpy(std.mem.asBytes(&hdr), self.bounce_buf[0..@sizeOf(SlabHeader)]);
        const hdr_bytes = std.mem.asBytes(&hdr);
        const calc_hcrc = crc32c(hdr_bytes[0..@offsetOf(SlabHeader, "header_crc32c")]);

        if (hdr.header_crc32c != calc_hcrc or
            hdr.magic != NVME_SLAB_MAGIC or
            hdr.tier_magic != TIER_MAGIC_ORBS or
            hdr.tier_hash != self.cfg.tier_commit_hash or
            hdr.tier_hash == 0 or
            hdr.slot_id != slot_id or
            hdr.slab_idx != slab_idx or
            hdr.payload_bytes != @as(u32, @intCast(SLAB_BYTES)) or
            hdr.generation != entry.generation)
        {
            self.stats_val.crc_errors += 1;
            return error.CorruptCrc;
        }

        const calc_pcrc = crc32c(self.bounce_buf[SLAB_HEADER_PAGE_BYTES..SLAB_DISK_STRIDE]);
        if (calc_pcrc != hdr.crc32c_val) {
            self.stats_val.crc_errors += 1;
            return error.CorruptCrc;
        }
        self.stats_val.bytes_read += SLAB_DISK_STRIDE;
    }

    fn pickEvictionVictimIdxLocked(self: *DirectSlabPager) ?usize {
        if (self.hot_order.items.len == 0) return null;
        if (self.cfg.residency_policy == .pure_lru) return 0;

        var max_slab_fast = [_]u32{0} ** MAX_SLOTS_TRACK;
        var has_slot_fast = [_]bool{false} ** MAX_SLOTS_TRACK;
        for (self.hot_order.items) |k| {
            const s = unpackSlabSlot(k);
            const idx = unpackSlabIdx(k);
            if (s >= 0 and @as(usize, @intCast(s)) < MAX_SLOTS_TRACK) {
                const su: usize = @intCast(s);
                if (!has_slot_fast[su] or idx > max_slab_fast[su]) {
                    max_slab_fast[su] = idx;
                    has_slot_fast[su] = true;
                }
            }
        }

        var best_mid: ?usize = null;
        var sc_mid: f32 = std.math.floatMax(f32);
        var best_tail: ?usize = null;
        var sc_tail: f32 = std.math.floatMax(f32);
        var best_sink: ?usize = null;
        var sc_sink: f32 = std.math.floatMax(f32);

        for (self.hot_order.items, 0..) |k, pos| {
            const s = unpackSlabSlot(k);
            const idx = unpackSlabIdx(k);
            const e = self.slabs.get(k) orelse continue;
            const is_sink = (idx == 0);
            var is_tail = false;
            if (s >= 0 and @as(usize, @intCast(s)) < MAX_SLOTS_TRACK) {
                const su: usize = @intCast(s);
                is_tail = has_slot_fast[su] and idx == max_slab_fast[su];
            }
            if (!is_sink and !is_tail) {
                if (best_mid == null or e.importance_score < sc_mid) {
                    best_mid = pos;
                    sc_mid = e.importance_score;
                }
            } else if (!is_sink) {
                if (best_tail == null or e.importance_score < sc_tail) {
                    best_tail = pos;
                    sc_tail = e.importance_score;
                }
            } else {
                if (best_sink == null or e.importance_score < sc_sink) {
                    best_sink = pos;
                    sc_sink = e.importance_score;
                }
            }
        }

        const chosen = best_mid orelse best_tail orelse best_sink orelse 0;
        if (unpackSlabIdx(self.hot_order.items[0]) == 0 and
            unpackSlabIdx(self.hot_order.items[chosen]) != 0)
        {
            self.stats_val.sink_evictions_avoided += 1;
        }
        return chosen;
    }

    fn evictOneHotLocked(self: *DirectSlabPager) MFlashIoError!void {
        const vic_pos = self.pickEvictionVictimIdxLocked() orelse return;
        const vic_key = self.hot_order.items[vic_pos];
        const vic_slot = unpackSlabSlot(vic_key);
        const vic_idx = unpackSlabIdx(vic_key);
        const entry = self.slabs.getPtr(vic_key) orelse {
            _ = self.hot_order.orderedRemove(vic_pos);
            return;
        };
        if (entry.dirty or !entry.spilled) {
            if (entry.data) |buf| {
                // Copy victim out of self.slabs pointer stability before writeSlabToDiskLocked may rehash.
                self.writeSlabToDiskLocked(vic_slot, vic_idx, buf, true) catch |err| return err;
                return;
            }
        }
        _ = self.hot_order.orderedRemove(vic_pos);
        entry.resident = false;
        if (entry.data) |buf| {
            self.allocator.free(buf);
            entry.data = null;
        }
    }

    /// Spills one 2 MiB NVFP4 KV slab directly to aligned O_DIRECT NVMe with CRC32C header + payload.
    pub fn spillSlab(
        self: *DirectSlabPager,
        slot_id: i32,
        slab_idx: u32,
        payload: []const u8,
    ) MFlashIoError!void {
        self.mu.lock();
        defer self.mu.unlock();
        try self.writeSlabToDiskLocked(slot_id, slab_idx, payload, true);
    }

    /// Stores a 2 MiB slab in the bounded LRU hot cache. When the hot slab budget fills,
    /// evicts the LRU / lowest-importance victim (Sink-0 protected) and spills it via `spillSlab`.
    pub fn putHotSlab(
        self: *DirectSlabPager,
        slot_id: i32,
        slab_idx: u32,
        payload: []const u8,
    ) MFlashIoError!void {
        if (slot_id < 0 or payload.len != SLAB_BYTES) return error.InvalidConfig;
        self.mu.lock();
        defer self.mu.unlock();

        if (self.cfg.max_hot_slabs == 0) {
            try self.writeSlabToDiskLocked(slot_id, slab_idx, payload, true);
            return;
        }

        const key = packSlabKey(slot_id, slab_idx);
        if (self.slabs.getPtr(key)) |existing| {
            if (existing.data == null) {
                existing.data = self.allocator.alignedAlloc(u8, DIRECT_ALIGN, SLAB_BYTES) catch return error.OutOfMemory;
            }
            @memcpy(existing.data.?, payload);
            existing.resident = true;
            existing.spilled = false;
            existing.dirty = true;
            existing.touch_tick = self.tick;
            self.tick += 1;
            self.touchHotOrderLocked(key);
            return;
        }

        while (self.hot_order.items.len >= self.cfg.max_hot_slabs) {
            try self.evictOneHotLocked();
        }

        const buf = self.allocator.alignedAlloc(u8, DIRECT_ALIGN, SLAB_BYTES) catch return error.OutOfMemory;
        errdefer self.allocator.free(buf);
        @memcpy(buf, payload);

        try self.hot_order.ensureUnusedCapacity(1);
        try self.slabs.put(key, .{
            .resident = true,
            .spilled = false,
            .dirty = true,
            .has_disk_slot = false,
            .touch_tick = self.tick,
            .data = buf,
        });
        self.tick += 1;
        self.hot_order.appendAssumeCapacity(key);
    }

    /// Loads one 2 MiB NVFP4 KV slab into `out_buf` (hot LRU hit first, else CRC32C-verified O_DIRECT pread).
    /// Fail-closed: NEVER writes corrupt bytes into `out_buf` on CRC/header mismatch!
    pub fn loadSlab(
        self: *DirectSlabPager,
        slot_id: i32,
        slab_idx: u32,
        out_buf: []u8,
    ) MFlashIoError!void {
        if (slot_id < 0 or out_buf.len != SLAB_BYTES) return error.InvalidConfig;
        self.mu.lock();
        defer self.mu.unlock();

        const key = packSlabKey(slot_id, slab_idx);
        const entry_opt = self.slabs.getPtr(key);
        if (entry_opt == null) return error.NotSpilled;

        if (entry_opt.?.resident) {
            if (entry_opt.?.data) |buf| {
                @memcpy(out_buf, buf);
                entry_opt.?.touch_tick = self.tick;
                self.tick += 1;
                self.touchHotOrderLocked(key);
                self.stats_val.hot_hits += 1;
                return;
            }
        }

        if (!entry_opt.?.spilled or !entry_opt.?.has_disk_slot) return error.NotSpilled;
        try self.readVerifySlabLocked(slot_id, slab_idx, entry_opt.?);
        @memcpy(out_buf, self.bounce_buf[SLAB_HEADER_PAGE_BYTES..SLAB_DISK_STRIDE]);
        self.stats_val.slabs_loaded += 1;

        // Promote verified slab into bounded hot LRU cache when hot budget > 0.
        // Copy from `out_buf` (NOT `self.bounce_buf`, which evictOneHotLocked() overwrites when spilling victim!).
        if (self.cfg.max_hot_slabs > 0) {
            const buf = self.allocator.alignedAlloc(u8, DIRECT_ALIGN, SLAB_BYTES) catch return;
            @memcpy(buf, out_buf);
            while (self.hot_order.items.len >= self.cfg.max_hot_slabs) {
                self.evictOneHotLocked() catch {
                    self.allocator.free(buf);
                    return;
                };
            }
            if (self.slabs.getPtr(key)) |e| {
                if (e.data) |old| self.allocator.free(old);
                e.data = buf;
                e.resident = true;
                e.spilled = false;
                e.dirty = false;
                e.touch_tick = self.tick;
                self.tick += 1;
                self.touchHotOrderLocked(key);
            } else {
                self.allocator.free(buf);
            }
        }
    }

    /// Prefetches a cold spilled slab into the bounded hot LRU cache (no-op if already hot).
    pub fn prefetchSlab(
        self: *DirectSlabPager,
        slot_id: i32,
        slab_idx: u32,
    ) MFlashIoError!void {
        if (slot_id < 0) return error.InvalidConfig;
        if (self.cfg.max_hot_slabs == 0) return;

        self.mu.lock();
        defer self.mu.unlock();
        const key = packSlabKey(slot_id, slab_idx);
        const entry = self.slabs.getPtr(key) orelse return error.NotSpilled;
        if (entry.resident and entry.data != null) {
            entry.touch_tick = self.tick;
            self.tick += 1;
            self.touchHotOrderLocked(key);
            self.stats_val.hot_hits += 1;
            return;
        }
        if (!entry.spilled or !entry.has_disk_slot) return error.NotSpilled;

        try self.readVerifySlabLocked(slot_id, slab_idx, entry);
        // Copy out of `self.bounce_buf` BEFORE `evictOneHotLocked()`, which reuses `self.bounce_buf` to spill the victim!
        const buf = self.allocator.alignedAlloc(u8, DIRECT_ALIGN, SLAB_BYTES) catch return error.OutOfMemory;
        errdefer self.allocator.free(buf);
        @memcpy(buf, self.bounce_buf[SLAB_HEADER_PAGE_BYTES..SLAB_DISK_STRIDE]);
        while (self.hot_order.items.len >= self.cfg.max_hot_slabs) {
            try self.evictOneHotLocked();
        }
        if (self.slabs.getPtr(key)) |e| {
            if (e.data) |old| self.allocator.free(old);
            e.data = buf;
            e.resident = true;
            e.spilled = false;
            e.dirty = false;
            e.touch_tick = self.tick;
            self.tick += 1;
            self.touchHotOrderLocked(key);
            self.stats_val.slabs_prefetched += 1;
        } else {
            self.allocator.free(buf);
        }
    }

    /// Overflow-safe mapping from L1 block IDs to sorted, deduplicated cold 2 MiB slab indices
    /// needing prefetch (`spilled && !resident`). Matches `GlimmerNvmeKvPager::plan_prefetch_for_sel_blks`.
    pub fn planPrefetchForSelBlks(
        self: *DirectSlabPager,
        allocator: std.mem.Allocator,
        sel_blks: []const u32,
        slot_id: i32,
        bytes_per_l1_blk_override: usize,
    ) ![]u32 {
        var needed = std.ArrayList(u32).init(allocator);
        errdefer needed.deinit();
        if (sel_blks.len == 0 or slot_id < 0) return needed.toOwnedSlice();

        self.mu.lock();
        defer self.mu.unlock();
        const blk_bytes: u64 = @intCast(if (bytes_per_l1_blk_override > 0) bytes_per_l1_blk_override else self.cfg.bytes_per_l1_blk);
        if (blk_bytes == 0) return needed.toOwnedSlice();
        const max_b_no_ovf: u64 = (std.math.maxInt(u64) - blk_bytes) / blk_bytes;
        const max_l1: u64 = @intCast(self.cfg.max_l1_blks);
        const slab_b: u64 = @intCast(SLAB_BYTES);

        for (sel_blks) |b32| {
            const b: u64 = @intCast(b32);
            if (b >= max_l1 or b > max_b_no_ovf) continue;
            const byte_beg: u64 = b * blk_bytes;
            const byte_end: u64 = byte_beg + blk_bytes - 1;
            const s_beg: u64 = byte_beg / slab_b;
            const s_end_excl: u64 = (byte_end / slab_b) + 1;
            if (s_beg > std.math.maxInt(u32)) continue;
            const s_cap: u64 = @min(s_end_excl, @as(u64, std.math.maxInt(u32)) + 1);
            var s: u64 = s_beg;
            while (s < s_cap) : (s += 1) {
                const s32: u32 = @intCast(s);
                if (self.slabs.get(packSlabKey(slot_id, s32))) |e| {
                    if (e.spilled and !e.resident) {
                        try needed.append(s32);
                    }
                }
            }
        }
        if (needed.items.len > 1) {
            std.sort.pdq(u32, needed.items, {}, std.sort.asc(u32));
            var w: usize = 1;
            for (needed.items[1..]) |v| {
                if (v != needed.items[w - 1]) {
                    needed.items[w] = v;
                    w += 1;
                }
            }
            needed.shrinkRetainingCapacity(w);
        }
        return needed.toOwnedSlice();
    }

    /// Releases all hot and on-disk tracking for `slot_id`, recycling its disk slots.
    pub fn evictSlot(self: *DirectSlabPager, slot_id: i32) void {
        if (slot_id < 0) return;
        self.mu.lock();
        defer self.mu.unlock();
        var to_remove = std.ArrayList(u64).init(self.allocator);
        defer to_remove.deinit();

        var it = self.slabs.iterator();
        while (it.next()) |kv| {
            if (unpackSlabSlot(kv.key_ptr.*) == slot_id) {
                to_remove.append(kv.key_ptr.*) catch {};
            }
        }
        for (to_remove.items) |k| {
            if (self.slabs.fetchRemove(k)) |removed| {
                if (removed.value.resident) self.removeFromHotOrderLocked(k);
                if (removed.value.data) |buf| self.allocator.free(buf);
                if (removed.value.has_disk_slot) {
                    self.free_disk_slots.append(removed.value.disk_slot) catch {};
                }
            }
        }
    }
};

// =============================================================================
// Wave 11 4 KiB Sector I/O Ring Bridge (Real Aligned O_DIRECT File Backing)
// =============================================================================

pub const MFlashIoBridge = struct {
    active: bool = false,
    backend_mode: IoBackendMode = .off,
    tier_commit_hash: u64 = 0,
    max_nvme_bytes: u64 = 0,
    try_o_direct: bool = true,
    unlink_on_destroy: bool = true,
    sq_entries: ?[*]cabi.GlimmerKvIoSqEntry = null,
    cq_entries: ?[*]cabi.GlimmerKvIoCqEntry = null,
    ring_cap: u32 = 0,
    // Optional real aligned O_DIRECT / fallback 4 KiB backing file state
    backing_alloc: ?std.mem.Allocator = null,
    backing_fd: std.posix.fd_t = -1,
    backing_path_buf: [4256]u8 = undefined,
    backing_path_len: usize = 0,
    backing_unlinked: bool = false,
    used_o_direct: bool = false,
    used_nocache: bool = false,
    bounce_page: ?[]align(DIRECT_ALIGN) u8 = null,
    sector_crcs: ?std.AutoHashMap(u64, u32) = null,
    reads_completed: u64 = 0,
    writes_completed: u64 = 0,
    crc_errors: u64 = 0,
    firewall_rejects: u64 = 0,
    io_errors: u64 = 0,

    pub fn init(
        cfg: MFlashIoConfig,
        sq_ptr: ?*anyopaque,
        cq_ptr: ?*anyopaque,
        ring_cap: i32,
    ) MFlashIoError!MFlashIoBridge {
        try validateSuperluminalOnly(cfg);
        if (sq_ptr == null or cq_ptr == null or ring_cap <= 0) {
            return error.InvalidRingLayout;
        }
        const sq_addr = @intFromPtr(sq_ptr.?);
        const cq_addr = @intFromPtr(cq_ptr.?);
        if ((sq_addr % @alignOf(cabi.GlimmerKvIoSqEntry)) != 0 or
            (cq_addr % @alignOf(cabi.GlimmerKvIoCqEntry)) != 0)
        {
            return error.InvalidRingLayout;
        }
        const cap_u: u32 = @intCast(ring_cap);
        if ((cap_u & (cap_u - 1)) != 0) {
            return error.InvalidRingLayout;
        }
        return .{
            .active = true,
            .backend_mode = .odirect_fallback,
            .tier_commit_hash = cfg.tier_commit_hash,
            .max_nvme_bytes = cfg.max_nvme_bytes,
            .try_o_direct = cfg.try_o_direct,
            .unlink_on_destroy = cfg.unlink_on_destroy,
            .sq_entries = @ptrCast(@alignCast(sq_ptr.?)),
            .cq_entries = @ptrCast(@alignCast(cq_ptr.?)),
            .ring_cap = cap_u,
        };
    }

    /// Attaches a real 4 KiB-aligned O_DIRECT (with clean tmpfs/buffered fallback)
    /// spill file bounded by `self.max_nvme_bytes` and checked against free disk space.
    pub fn openSpillBacking(
        self: *MFlashIoBridge,
        allocator: std.mem.Allocator,
        dir_path: []const u8,
        check_free_space: bool,
    ) MFlashIoError!void {
        if (!self.active or self.tier_commit_hash == 0) {
            return error.SuperluminalFlagOnLosslessServer;
        }
        if (self.max_nvme_bytes < PAGE_BYTES_4K) return error.InvalidConfig;
        {
            const chk_fd = try openSecureSpillDir(dir_path);
            std.posix.close(chk_fd);
        }
        if (check_free_space) {
            const avail = queryFreeSpaceBytes(dir_path) orelse return error.InsufficientDiskSpace;
            if (avail < self.max_nvme_bytes) return error.InsufficientDiskSpace;
        }
        self.closeSpillBacking();

        const bounce = allocator.alignedAlloc(u8, DIRECT_ALIGN, PAGE_BYTES_4K) catch return error.OutOfMemory;
        errdefer allocator.free(bounce);

        var file = try openDirectSpillFile(
            dir_path,
            "glimmer_mflash_4k",
            self.try_o_direct,
            self.unlink_on_destroy,
        );
        errdefer file.closeAndCleanup(self.unlink_on_destroy);

        self.backing_alloc = allocator;
        self.backing_fd = file.fd;
        @memcpy(self.backing_path_buf[0..file.path_len], file.path_buf[0..file.path_len]);
        self.backing_path_len = file.path_len;
        self.backing_unlinked = file.unlinked;
        self.used_o_direct = file.used_o_direct;
        self.used_nocache = file.used_nocache;
        self.backend_mode = if (file.used_o_direct) .odirect else .odirect_fallback;
        self.bounce_page = bounce;
        self.sector_crcs = std.AutoHashMap(u64, u32).init(allocator);
    }

    pub fn closeSpillBacking(self: *MFlashIoBridge) void {
        if (self.backing_fd >= 0) {
            var tmp = OpenedSpillFile{
                .fd = self.backing_fd,
                .path_len = self.backing_path_len,
                .unlinked = self.backing_unlinked,
            };
            if (self.backing_path_len > 0) {
                @memcpy(tmp.path_buf[0..self.backing_path_len], self.backing_path_buf[0..self.backing_path_len]);
            }
            tmp.closeAndCleanup(self.unlink_on_destroy);
            self.backing_fd = -1;
            self.backing_path_len = 0;
            self.backing_unlinked = true;
        }
        if (self.sector_crcs) |*m| {
            m.deinit();
            self.sector_crcs = null;
        }
        if (self.bounce_page) |bp| {
            if (self.backing_alloc) |alloc| alloc.free(bp);
            self.bounce_page = null;
        }
        self.backing_alloc = null;
        self.used_o_direct = false;
        self.used_nocache = false;
    }

    pub fn deinit(self: *MFlashIoBridge) void {
        self.closeSpillBacking();
        self.active = false;
        self.backend_mode = .off;
        self.sq_entries = null;
        self.cq_entries = null;
        self.ring_cap = 0;
    }

    /// Processes a single 4 KiB SQ entry against the real aligned O_DIRECT / fallback
    /// spill file with fail-closed tier firewall, bounds check, and CRC32C verification.
    pub fn processSqEntry(
        self: *MFlashIoBridge,
        sqe: cabi.GlimmerKvIoSqEntry,
        page_buf: *[PAGE_BYTES_4K]u8,
    ) cabi.GlimmerKvIoCqEntry {
        var cqe = cabi.GlimmerKvIoCqEntry{
            .page_key = sqe.page_key,
            .tier_commit_hash = sqe.tier_commit_hash,
            .frame_idx = sqe.frame_idx,
            .seq_id = sqe.seq_id,
            .status = cabi.GLIMMER_W8_OK,
            .actual_crc32c = 0,
            .io_latency_ns = 0,
        };
        if (!self.active or
            sqe.tier_magic != cabi.GLIMMER_W11_MFLASH_TIER_MAGIC or
            sqe.tier_commit_hash == 0 or
            sqe.tier_commit_hash != self.tier_commit_hash)
        {
            self.firewall_rejects += 1;
            cqe.status = cabi.GLIMMER_W8_ERR_SUPER_DENIED;
            return cqe;
        }
        if (self.backing_fd < 0 or self.bounce_page == null) {
            self.io_errors += 1;
            cqe.status = cabi.GLIMMER_W8_ERR_IO;
            return cqe;
        }

        const page_u64: u64 = @intCast(PAGE_BYTES_4K);
        const max_off_u64: u64 = @intCast(std.math.maxInt(i64));
        if (sqe.nvme_lba_4k > max_off_u64 / page_u64) {
            self.io_errors += 1;
            cqe.status = cabi.GLIMMER_W8_ERR_IO;
            return cqe;
        }
        const byte_off: u64 = sqe.nvme_lba_4k * page_u64;
        if (byte_off > self.max_nvme_bytes or (self.max_nvme_bytes - byte_off) < page_u64) {
            self.io_errors += 1;
            cqe.status = cabi.GLIMMER_W8_ERR_IO;
            return cqe;
        }
        const off_i64: i64 = @intCast(byte_off);
        const bounce = self.bounce_page.?;

        const t0 = std.time.nanoTimestamp();
        if ((sqe.op_flags & IO_OP_WRITE_4K) != 0) {
            @memcpy(bounce, page_buf);
            const wcrc = crc32c(bounce);
            if (!pwriteWithDirectFallback(self.backing_fd, bounce, off_i64, &self.used_o_direct)) {
                self.io_errors += 1;
                cqe.status = cabi.GLIMMER_W8_ERR_IO;
            } else {
                if (self.sector_crcs) |*m| {
                    m.put(sqe.nvme_lba_4k, wcrc) catch {};
                }
                cqe.actual_crc32c = wcrc;
                self.backend_mode = if (self.used_o_direct) .odirect else .odirect_fallback;
                self.writes_completed += 1;
            }
        } else if ((sqe.op_flags & IO_OP_READ_4K) != 0) {
            if (!preadFull(self.backing_fd, bounce, off_i64, self.used_o_direct)) {
                self.io_errors += 1;
                cqe.status = cabi.GLIMMER_W8_ERR_IO;
            } else {
                const actual = crc32c(bounce);
                cqe.actual_crc32c = actual;
                const recorded: ?u32 = if (self.sector_crcs) |*m| m.get(sqe.nvme_lba_4k) else null;
                const expected: u32 = if (sqe.expected_crc32c != 0) sqe.expected_crc32c else (recorded orelse 0);
                if (expected != 0 and actual != expected) {
                    self.crc_errors += 1;
                    cqe.status = cabi.GLIMMER_W8_ERR_CUDA;
                } else {
                    @memcpy(page_buf, bounce);
                    self.reads_completed += 1;
                }
            }
        } else {
            cqe.status = cabi.GLIMMER_W8_ERR_INVALID;
        }
        const t1 = std.time.nanoTimestamp();
        if (t1 > t0) cqe.io_latency_ns = @intCast(t1 - t0);
        return cqe;
    }

    /// Processes a single 4 KiB SQ entry against an optional raw backing buffer
    /// and returns the corresponding 64 B CQ completion entry with fail-closed firewall checks.
    pub fn processSqEntryAgainstBuffer(
        self: *MFlashIoBridge,
        sqe: cabi.GlimmerKvIoSqEntry,
        page_buf: *[PAGE_BYTES_4K]u8,
        spill_store: []u8,
    ) cabi.GlimmerKvIoCqEntry {
        var cqe = cabi.GlimmerKvIoCqEntry{
            .page_key = sqe.page_key,
            .tier_commit_hash = sqe.tier_commit_hash,
            .frame_idx = sqe.frame_idx,
            .seq_id = sqe.seq_id,
            .status = cabi.GLIMMER_W8_OK,
            .actual_crc32c = 0,
            .io_latency_ns = 0,
        };
        if (!self.active or
            sqe.tier_magic != cabi.GLIMMER_W11_MFLASH_TIER_MAGIC or
            sqe.tier_commit_hash == 0 or
            sqe.tier_commit_hash != self.tier_commit_hash)
        {
            self.firewall_rejects += 1;
            cqe.status = cabi.GLIMMER_W8_ERR_SUPER_DENIED;
            return cqe;
        }

        const byte_off: u64 = sqe.nvme_lba_4k *| @as(u64, PAGE_BYTES_4K);
        if (byte_off > self.max_nvme_bytes or
            (self.max_nvme_bytes - byte_off) < PAGE_BYTES_4K or
            byte_off + PAGE_BYTES_4K > spill_store.len)
        {
            cqe.status = cabi.GLIMMER_W8_ERR_IO;
            return cqe;
        }
        const off_u: usize = @intCast(byte_off);
        const sector = spill_store[off_u .. off_u + PAGE_BYTES_4K];

        if ((sqe.op_flags & IO_OP_WRITE_4K) != 0) {
            @memcpy(sector, page_buf);
            cqe.actual_crc32c = crc32c(page_buf);
            self.writes_completed += 1;
        } else if ((sqe.op_flags & IO_OP_READ_4K) != 0) {
            @memcpy(page_buf, sector);
            const actual = crc32c(page_buf);
            cqe.actual_crc32c = actual;
            if (sqe.expected_crc32c != 0 and actual != sqe.expected_crc32c) {
                self.crc_errors += 1;
                cqe.status = cabi.GLIMMER_W8_ERR_CUDA;
            } else {
                self.reads_completed += 1;
            }
        } else {
            cqe.status = cabi.GLIMMER_W8_ERR_INVALID;
        }
        return cqe;
    }
};

// =============================================================================
// Unit Tests
// =============================================================================

test "glimmer_mflash_io: hard :8085 lossless firewall rejects init and :8086 4KiB CRC32C roundtrip passes" {
    var sq_ring: [16]cabi.GlimmerKvIoSqEntry = [_]cabi.GlimmerKvIoSqEntry{.{}} ** 16;
    var cq_ring: [16]cabi.GlimmerKvIoCqEntry = [_]cabi.GlimmerKvIoCqEntry{.{}} ** 16;

    // 1. :8085 Lossless / deterministic / no_graphs / zero commit hash MUST fail closed
    try std.testing.expectError(error.SuperluminalFlagOnLosslessServer, MFlashIoBridge.init(.{
        .hyperdrive_tier = .lossless,
        .tier_commit_hash = 0x8086_CAFE_0001,
    }, @ptrCast(&sq_ring), @ptrCast(&cq_ring), 16));
    try std.testing.expectError(error.SuperluminalFlagOnLosslessServer, MFlashIoBridge.init(.{
        .hyperdrive_tier = .superluminal,
        .deterministic = true,
        .tier_commit_hash = 0x8086_CAFE_0001,
    }, @ptrCast(&sq_ring), @ptrCast(&cq_ring), 16));
    try std.testing.expectError(error.SuperluminalFlagOnLosslessServer, MFlashIoBridge.init(.{
        .hyperdrive_tier = .superluminal,
        .no_graphs = true,
        .tier_commit_hash = 0x8086_CAFE_0001,
    }, @ptrCast(&sq_ring), @ptrCast(&cq_ring), 16));
    try std.testing.expectError(error.SuperluminalFlagOnLosslessServer, MFlashIoBridge.init(.{
        .hyperdrive_tier = .superluminal,
        .tier_commit_hash = 0,
    }, @ptrCast(&sq_ring), @ptrCast(&cq_ring), 16));

    // 2. :8086 Superluminal initializes cleanly and executes 4 KiB write/read with CRC32C parity
    var bridge = try MFlashIoBridge.init(.{
        .hyperdrive_tier = .superluminal,
        .tier_commit_hash = 0x8086_CAFE_0001,
        .max_nvme_bytes = 4 * PAGE_BYTES_4K,
    }, @ptrCast(&sq_ring), @ptrCast(&cq_ring), 16);
    defer bridge.deinit();

    var store: [4 * PAGE_BYTES_4K]u8 = [_]u8{0} ** (4 * PAGE_BYTES_4K);
    var page_w: [PAGE_BYTES_4K]u8 = undefined;
    for (&page_w, 0..) |*b, idx| b.* = @truncate((idx * 37) ^ 0xA5);
    var page_r: [PAGE_BYTES_4K]u8 = [_]u8{0} ** PAGE_BYTES_4K;

    const sq_w = cabi.GlimmerKvIoSqEntry{
        .page_key = 0x0001_0000_0000_0000,
        .nvme_lba_4k = 2,
        .tier_commit_hash = 0x8086_CAFE_0001,
        .tier_magic = cabi.GLIMMER_W11_MFLASH_TIER_MAGIC,
        .frame_idx = 3,
        .op_flags = IO_OP_WRITE_4K,
        .seq_id = 1,
    };
    const cq_w = bridge.processSqEntryAgainstBuffer(sq_w, &page_w, &store);
    try std.testing.expectEqual(cabi.GLIMMER_W8_OK, cq_w.status);
    try std.testing.expectEqual(@as(u64, 1), bridge.writes_completed);

    const sq_r = cabi.GlimmerKvIoSqEntry{
        .page_key = 0x0001_0000_0000_0000,
        .nvme_lba_4k = 2,
        .tier_commit_hash = 0x8086_CAFE_0001,
        .tier_magic = cabi.GLIMMER_W11_MFLASH_TIER_MAGIC,
        .frame_idx = 3,
        .op_flags = IO_OP_READ_4K,
        .expected_crc32c = cq_w.actual_crc32c,
        .seq_id = 2,
    };
    const cq_r = bridge.processSqEntryAgainstBuffer(sq_r, &page_r, &store);
    try std.testing.expectEqual(cabi.GLIMMER_W8_OK, cq_r.status);
    try std.testing.expectEqualSlices(u8, &page_w, &page_r);

    // 3. Spoofed tier magic / hash rejected fail-closed with -2
    var sq_bad = sq_r;
    sq_bad.tier_magic = 0xDEAD_BEEF;
    const cq_bad = bridge.processSqEntryAgainstBuffer(sq_bad, &page_r, &store);
    try std.testing.expectEqual(cabi.GLIMMER_W8_ERR_SUPER_DENIED, cq_bad.status);
    try std.testing.expectEqual(@as(u64, 1), bridge.firewall_rejects);
}

test "glimmer_mflash_io: real aligned O_DIRECT/fallback 4KiB file roundtrip, bounds cap, and CRC32C corruption catch" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(dir);

    var sq_ring: [16]cabi.GlimmerKvIoSqEntry = [_]cabi.GlimmerKvIoSqEntry{.{}} ** 16;
    var cq_ring: [16]cabi.GlimmerKvIoCqEntry = [_]cabi.GlimmerKvIoCqEntry{.{}} ** 16;

    var bridge = try MFlashIoBridge.init(.{
        .hyperdrive_tier = .superluminal,
        .tier_commit_hash = 0x8086_CAFE_0042,
        .max_nvme_bytes = 4 * PAGE_BYTES_4K,
    }, @ptrCast(&sq_ring), @ptrCast(&cq_ring), 16);
    defer bridge.deinit();

    try bridge.openSpillBacking(alloc, dir, true);
    try std.testing.expect((@intFromPtr(bridge.bounce_page.?.ptr) % DIRECT_ALIGN) == 0);

    var page_w: [PAGE_BYTES_4K]u8 = undefined;
    for (&page_w, 0..) |*b, idx| b.* = @truncate((idx * 53) +% 17);
    var page_r: [PAGE_BYTES_4K]u8 = [_]u8{0xCC} ** PAGE_BYTES_4K;

    const sq_w = cabi.GlimmerKvIoSqEntry{
        .page_key = 0x0002_0000_0000_0000,
        .nvme_lba_4k = 1,
        .tier_commit_hash = 0x8086_CAFE_0042,
        .tier_magic = cabi.GLIMMER_W11_MFLASH_TIER_MAGIC,
        .frame_idx = 7,
        .op_flags = IO_OP_WRITE_4K,
        .seq_id = 10,
    };
    const cq_w = bridge.processSqEntry(sq_w, &page_w);
    try std.testing.expectEqual(cabi.GLIMMER_W8_OK, cq_w.status);
    try std.testing.expectEqual(crc32c(&page_w), cq_w.actual_crc32c);

    // Out-of-bounds LBA rejected by max_nvme_bytes cap
    var sq_oob = sq_w;
    sq_oob.nvme_lba_4k = 4;
    try std.testing.expectEqual(cabi.GLIMMER_W8_ERR_IO, bridge.processSqEntry(sq_oob, &page_w).status);

    // Readback using sidecar CRC32C table (expected_crc32c = 0)
    const sq_r = cabi.GlimmerKvIoSqEntry{
        .page_key = 0x0002_0000_0000_0000,
        .nvme_lba_4k = 1,
        .tier_commit_hash = 0x8086_CAFE_0042,
        .tier_magic = cabi.GLIMMER_W11_MFLASH_TIER_MAGIC,
        .frame_idx = 7,
        .op_flags = IO_OP_READ_4K,
        .expected_crc32c = 0,
        .seq_id = 11,
    };
    const cq_r = bridge.processSqEntry(sq_r, &page_r);
    try std.testing.expectEqual(cabi.GLIMMER_W8_OK, cq_r.status);
    try std.testing.expectEqualSlices(u8, &page_w, &page_r);

    // Flip 1 bit on disk using 4KiB-aligned I/O (Linux O_DIRECT requires aligned buf/len/off)
    var corrupt_page: [PAGE_BYTES_4K]u8 align(PAGE_BYTES_4K) = undefined;
    try std.testing.expectEqual(@as(isize, PAGE_BYTES_4K), pread(bridge.backing_fd, @ptrCast(&corrupt_page), PAGE_BYTES_4K, PAGE_BYTES_4K));
    corrupt_page[123] ^= 0x01;
    try std.testing.expectEqual(@as(isize, PAGE_BYTES_4K), pwrite(bridge.backing_fd, @ptrCast(&corrupt_page), PAGE_BYTES_4K, PAGE_BYTES_4K));
    @memset(&page_r, 0x5A);
    const cq_corrupt = bridge.processSqEntry(sq_r, &page_r);
    try std.testing.expectEqual(cabi.GLIMMER_W8_ERR_CUDA, cq_corrupt.status);
    try std.testing.expectEqual(@as(u64, 1), bridge.crc_errors);
    try std.testing.expectEqual(@as(u8, 0x5A), page_r[0]);
}

test "glimmer_mflash_io: DirectSlabPager 2MiB roundtrip, CRC32C catch, LRU spill/reload, sink protection, and disk cap" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(dir);

    // Exact 1M & 100M NVMe disk math check
    try std.testing.expectEqual(@as(u64, 3_925_868_544), coldNvfp4RawBytes(1_048_576));
    try std.testing.expectEqual(@as(u64, 4_051_206_144), coldNvfp4L1AlignedDiskBytes(1_048_576));
    try std.testing.expectEqual(@as(u64, 374_400_000_000), coldNvfp4RawBytes(100_000_000));
    try std.testing.expectEqual(@as(u64, 386_259_812_352), coldNvfp4L1AlignedDiskBytes(100_000_000));

    // Reject zero tier hash (:8085 lossless fail-closed)
    try std.testing.expectError(
        error.SuperluminalFlagOnLosslessServer,
        DirectSlabPager.init(alloc, SlabPagerConfig.superluminal8086(dir, 0, 4 * SLAB_DISK_STRIDE, 2)),
    );

    // Bound disk cap to 3 slabs, hot LRU budget to 2 slabs (tests both eviction and disk_cap_bytes!)
    var pager = try DirectSlabPager.init(
        alloc,
        SlabPagerConfig.superluminal8086(dir, 0x8086_54A8_0001, 3 * SLAB_DISK_STRIDE, 2),
    );
    defer pager.deinit();
    try std.testing.expect((@intFromPtr(pager.bounce_buf.ptr) % DIRECT_ALIGN) == 0);

    const slab0 = try alloc.alignedAlloc(u8, DIRECT_ALIGN, SLAB_BYTES);
    defer alloc.free(slab0);
    const slab1 = try alloc.alignedAlloc(u8, DIRECT_ALIGN, SLAB_BYTES);
    defer alloc.free(slab1);
    const slab2 = try alloc.alignedAlloc(u8, DIRECT_ALIGN, SLAB_BYTES);
    defer alloc.free(slab2);
    const slab3 = try alloc.alignedAlloc(u8, DIRECT_ALIGN, SLAB_BYTES);
    defer alloc.free(slab3);
    const out = try alloc.alignedAlloc(u8, DIRECT_ALIGN, SLAB_BYTES);
    defer alloc.free(out);

    for (slab0, 0..) |*b, i| b.* = @truncate((i * 13) ^ 0x11);
    for (slab1, 0..) |*b, i| b.* = @truncate((i * 29) ^ 0x22);
    for (slab2, 0..) |*b, i| b.* = @truncate((i * 41) ^ 0x33);
    for (slab3, 0..) |*b, i| b.* = @truncate((i * 61) ^ 0x44);

    // Insert slabs 0 (sink), 1 (tail -> middle once 2 inserted), 2 -> forces eviction of slab 1 (NOT sink 0!)
    try pager.putHotSlab(0, 0, slab0);
    try pager.putHotSlab(0, 1, slab1);
    try pager.putHotSlab(0, 2, slab2);

    try std.testing.expect(pager.isResident(0, 0)); // Sink-0 protected!
    try std.testing.expect(!pager.isResident(0, 1));
    try std.testing.expect(pager.isSpilled(0, 1));
    try std.testing.expect(pager.isResident(0, 2));
    try std.testing.expectEqual(@as(u64, 1), pager.stats().sink_evictions_avoided);

    // Overflow-safe prefetch planning for L1 block covering slab 1 (block 17 -> offset 2,036,736..2,156,544 -> slabs 0 & 1)
    const plan = try pager.planPrefetchForSelBlks(alloc, &[_]u32{ 17, 17, std.math.maxInt(u32) }, 0, 0);
    defer alloc.free(plan);
    try std.testing.expectEqualSlices(u32, &[_]u32{1}, plan);

    // Reload evicted slab 1 -> bit-exact parity! (evicts slab 2 to disk because hot cap = 2 and sink 0 protected)
    @memset(out, 0xEE);
    try pager.loadSlab(0, 1, out);
    try std.testing.expectEqualSlices(u8, slab1, out);
    try std.testing.expect(pager.isResident(0, 0));
    try std.testing.expect(pager.isResident(0, 1));
    try std.testing.expect(pager.isSpilled(0, 2));

    // Also spill slab 3 directly -> disk slots used: slab1 (slot0), slab2 (slot1), slab3 (slot2) = 3/3 full
    try pager.spillSlab(0, 3, slab3);
    // 4th distinct slab exceeds disk_cap_bytes (3 * SLAB_DISK_STRIDE) -> fail-closed SpillCapacityExceeded!
    try std.testing.expectError(error.SpillCapacityExceeded, pager.spillSlab(0, 4, slab0));
    try std.testing.expectEqual(@as(u64, 1), pager.stats().disk_full_rejects);

    // Corrupt 1 bit of slab 3 payload on disk using 4KiB-aligned I/O (Linux O_DIRECT) -> CorruptCrc!
    const off3 = pager.fileOffsetForSlab(0, 3).?;
    const corrupt_off = off3 + SLAB_HEADER_PAGE_BYTES;
    var flip_page: [PAGE_BYTES_4K]u8 align(PAGE_BYTES_4K) = undefined;
    try std.testing.expectEqual(@as(isize, PAGE_BYTES_4K), pread(pager.backingFd(), @ptrCast(&flip_page), PAGE_BYTES_4K, corrupt_off));
    flip_page[777] ^= 0x80;
    try std.testing.expectEqual(@as(isize, PAGE_BYTES_4K), pwrite(pager.backingFd(), @ptrCast(&flip_page), PAGE_BYTES_4K, corrupt_off));
    @memset(out, 0x77);
    try std.testing.expectError(error.CorruptCrc, pager.loadSlab(0, 3, out));
    try std.testing.expectEqual(@as(u8, 0x77), out[0]);
    try std.testing.expectEqual(@as(u64, 1), pager.stats().crc_errors);

    // evictSlot recycles disk slots so spilling slot 1 slab 0 now succeeds!
    pager.evictSlot(0);
    try pager.spillSlab(1, 0, slab0);
    @memset(out, 0);
    try pager.loadSlab(1, 0, out);
    try std.testing.expectEqualSlices(u8, slab0, out);
}

test "glimmer_mflash_io: enforces parent dir ownership/mode/O_NOFOLLOW and 0o600 slab creation" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base_abs = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(base_abs);

    // 1. Group/world-writable directory MUST be rejected
    const loose_dir = try std.fs.path.join(alloc, &.{ base_abs, "loose_slab" });
    defer alloc.free(loose_dir);
    try std.posix.mkdir(loose_dir, 0o775);
    {
        const fd = try std.posix.open(loose_dir, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true }, 0);
        defer std.posix.close(fd);
        try std.posix.fchmod(fd, 0o775);
    }
    try std.testing.expectError(
        error.InvalidDirectory,
        DirectSlabPager.init(alloc, SlabPagerConfig.superluminal8086(loose_dir, 0x8086_54A8_0099, 2 * SLAB_DISK_STRIDE, 1)),
    );

    // 2. Symlink directory MUST be rejected via O_NOFOLLOW
    const target_dir = try std.fs.path.join(alloc, &.{ base_abs, "real_slab" });
    defer alloc.free(target_dir);
    try std.posix.mkdir(target_dir, 0o700);
    const link_dir = try std.fs.path.join(alloc, &.{ base_abs, "link_slab" });
    defer alloc.free(link_dir);
    try tmp.dir.symLink("real_slab", "link_slab", .{});
    try std.testing.expectError(
        error.InvalidDirectory,
        DirectSlabPager.init(alloc, SlabPagerConfig.superluminal8086(link_dir, 0x8086_54A8_0099, 2 * SLAB_DISK_STRIDE, 1)),
    );

    // 3. Non-existent nested dir created 0o700 and slab file created 0o600
    const sec_dir = try std.fs.path.join(alloc, &.{ base_abs, "nested", "sec_slab" });
    defer alloc.free(sec_dir);
    var cfg = SlabPagerConfig.superluminal8086(sec_dir, 0x8086_54A8_0099, 2 * SLAB_DISK_STRIDE, 1);
    cfg.unlink_on_destroy = false;
    var pager = try DirectSlabPager.init(alloc, cfg);
    defer {
        const pslice = pager.file.pathSlice();
        var zbuf: [4257]u8 = undefined;
        @memcpy(zbuf[0..pslice.len], pslice);
        zbuf[pslice.len] = 0;
        pager.deinit();
        _ = std.c.unlink(@ptrCast(&zbuf));
    }

    {
        const dfd = try std.posix.open(sec_dir, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true }, 0);
        defer std.posix.close(dfd);
        const dst = try std.posix.fstat(dfd);
        try std.testing.expectEqual(@as(@TypeOf(dst.mode), 0), dst.mode & 0o077);
    }
    const fst = try std.posix.fstat(pager.backingFd());
    try std.testing.expect(std.posix.S.ISREG(fst.mode));
    try std.testing.expectEqual(@as(@TypeOf(fst.mode), 0), fst.mode & 0o077);
}
