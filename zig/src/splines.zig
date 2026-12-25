// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Native Zig frozen NeuTR spline packer (reads .npz ZIP + .npy float32 tables with full SHA-256 verification).
// Produces a deterministic SplinePack table bundle for certified piecewise-polynomial activations.
const std = @import("std");
const cabi = @import("cabi.zig");

const FrozenSpec = struct {
    filename: []const u8,
    sha256: [64]u8,
};

pub const FROZEN_FILES = [_]FrozenSpec{
    .{ .filename = "frozen_splines-003.npz", .sha256 = "f9232f8e10739b63a675bb3b8db58fae0c83f0c1ed9a2b2d2049cbb5a93ac525".* },
    .{ .filename = "frozen_splines-hybrid.npz", .sha256 = "6264770ac0cbecc373fc05508036a21769e3f63f0cba93b32dfdebf855c9fe24".* },
    .{ .filename = "frozen_splines-hybrid27.npz", .sha256 = "681095adf9b75a87ab81c3e5d0f32b2be85556fe2998974781d9c4f2ee374aee".* },
    .{ .filename = "frozen_splines-vision.npz", .sha256 = "4036dbe22a83af79e6f5b116691af571d628244b0b3048d9ed797c39f9cef3c3".* },
};

const RawTable = struct {
    kt: []f32,
    vt: []f32,
    lt: []f32,
    rt: []f32,

    fn deinit(self: *RawTable, allocator: std.mem.Allocator) void {
        allocator.free(self.kt);
        allocator.free(self.vt);
        allocator.free(self.lt);
        allocator.free(self.rt);
    }
};

pub const OwnedSplinePack = struct {
    allocator: std.mem.Allocator,
    data: []f32,
    offsets: [cabi.TBL_COUNT + 1]i64,
    guards: [cabi.TBL_COUNT * 4]f32,
    total_M: i64,

    pub fn deinit(self: *OwnedSplinePack) void {
        self.allocator.free(self.data);
    }

    pub fn asCAbi(self: *const OwnedSplinePack) cabi.SplinePack {
        return .{
            .data = self.data.ptr,
            .offsets = &self.offsets,
            .guards = &self.guards,
            .total_M = self.total_M,
        };
    }
};

pub fn expectedSha256(filename: []const u8) !*const [64]u8 {
    for (&FROZEN_FILES) |*f| {
        if (std.mem.eql(u8, f.filename, filename)) return &f.sha256;
    }
    return error.UnknownFrozenSplineFile;
}

pub fn verifyFrozenSplineBytes(filename: []const u8, raw: []const u8) !void {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(raw, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    const exp = try expectedSha256(filename);
    if (!std.mem.eql(u8, &hex, exp)) {
        return error.FrozenSplineShaMismatch;
    }
}

fn parseNpyF32(allocator: std.mem.Allocator, bytes: []const u8) ![]f32 {
    if (bytes.len < 10) return error.InvalidNpy;
    if (!std.mem.eql(u8, bytes[0..6], "\x93NUMPY")) return error.InvalidNpy;
    const major = bytes[6];
    var hdr_len: usize = 0;
    var hdr_start: usize = 0;
    if (major == 1) {
        hdr_len = std.mem.readInt(u16, bytes[8..10], .little);
        hdr_start = 10;
    } else if (major == 2 or major == 3) {
        if (bytes.len < 12) return error.InvalidNpy;
        hdr_len = std.mem.readInt(u32, bytes[8..12], .little);
        hdr_start = 12;
    } else {
        return error.UnsupportedNpyVersion;
    }
    const data_start = hdr_start + hdr_len;
    if (data_start > bytes.len) return error.InvalidNpy;
    const hdr = bytes[hdr_start..data_start];
    const payload = bytes[data_start..];

    if (std.mem.indexOf(u8, hdr, "'<f4'") != null or std.mem.indexOf(u8, hdr, "\"<f4\"") != null) {
        if (payload.len % 4 != 0) return error.InvalidNpy;
        const n = payload.len / 4;
        const out = try allocator.alloc(f32, n);
        for (0..n) |i| {
            const bits = std.mem.readInt(u32, payload[i * 4 ..][0..4], .little);
            out[i] = @bitCast(bits);
        }
        return out;
    } else if (std.mem.indexOf(u8, hdr, "'<f8'") != null or std.mem.indexOf(u8, hdr, "\"<f8\"") != null) {
        if (payload.len % 8 != 0) return error.InvalidNpy;
        const n = payload.len / 8;
        const out = try allocator.alloc(f32, n);
        for (0..n) |i| {
            const bits = std.mem.readInt(u64, payload[i * 8 ..][0..8], .little);
            const d: f64 = @bitCast(bits);
            out[i] = @floatCast(d);
        }
        return out;
    }
    return error.UnsupportedNpyDtype;
}

fn readZipEntry(allocator: std.mem.Allocator, zip_bytes: []const u8, target_name: []const u8) ![]u8 {
    var fbs = std.io.fixedBufferStream(zip_bytes);
    const ss = fbs.seekableStream();
    var iter = try std.zip.Iterator(@TypeOf(ss)).init(ss);
    var name_buf: [256]u8 = undefined;
    while (try iter.next()) |entry| {
        if (entry.filename_len > name_buf.len) continue;
        try fbs.seekTo(entry.header_zip_offset + @sizeOf(std.zip.CentralDirectoryFileHeader));
        const nread = try fbs.read(name_buf[0..entry.filename_len]);
        if (nread != entry.filename_len) return error.ZipReadError;
        if (!std.mem.eql(u8, name_buf[0..entry.filename_len], target_name)) continue;

        // Parse local file header to find payload offset
        try fbs.seekTo(entry.file_offset);
        const lfh = try fbs.reader().readStructEndian(std.zip.LocalFileHeader, .little);
        if (!std.mem.eql(u8, &lfh.signature, &std.zip.local_file_header_sig)) {
            return error.ZipBadLocalHeader;
        }
        const data_off = entry.file_offset + @sizeOf(std.zip.LocalFileHeader) + lfh.filename_len + lfh.extra_len;
        const comp_end = data_off + entry.compressed_size;
        if (comp_end > zip_bytes.len) return error.ZipOutOfBounds;
        const comp_slice = zip_bytes[data_off..comp_end];

        switch (entry.compression_method) {
            .store => {
                const out = try allocator.alloc(u8, @intCast(entry.uncompressed_size));
                @memcpy(out, comp_slice);
                return out;
            },
            .deflate => {
                var comp_fbs = std.io.fixedBufferStream(comp_slice);
                var decomp = std.compress.flate.decompressor(comp_fbs.reader());
                const out = try allocator.alloc(u8, @intCast(entry.uncompressed_size));
                errdefer allocator.free(out);
                const got = try decomp.reader().readAll(out);
                if (got != out.len) return error.ZipDecompressSizeMismatch;
                return out;
            },
            else => return error.UnsupportedZipCompression,
        }
    }
    return error.ZipEntryNotFound;
}

fn loadNpzTable(
    allocator: std.mem.Allocator,
    splines_dir: []const u8,
    npz_name: []const u8,
    table_name: []const u8,
) !RawTable {
    const full_path = try std.fs.path.join(allocator, &.{ splines_dir, npz_name });
    defer allocator.free(full_path);

    const file = try std.fs.openFileAbsolute(full_path, .{});
    defer file.close();
    const raw = try file.readToEndAlloc(allocator, 64 * 1024 * 1024);
    defer allocator.free(raw);

    // Fail-closed full 64-hex-char SHA-256 verification against certified spline digests
    verifyFrozenSplineBytes(npz_name, raw) catch |err| {
        if (err == error.FrozenSplineShaMismatch) {
            std.log.err("Frozen spline SHA-256 mismatch for {s}", .{npz_name});
        }
        return err;
    };

    const suffixes = [_][]const u8{ "__knots.npy", "__values.npy", "__left_inverse.npy", "__right_inverse.npy" };
    var arrs: [4][]f32 = undefined;
    var loaded: usize = 0;
    errdefer for (0..loaded) |i| allocator.free(arrs[i]);

    for (suffixes, 0..) |suf, idx| {
        const ename = try std.fmt.allocPrint(allocator, "{s}{s}", .{ table_name, suf });
        defer allocator.free(ename);
        const entry_bytes = try readZipEntry(allocator, raw, ename);
        defer allocator.free(entry_bytes);
        arrs[idx] = try parseNpyF32(allocator, entry_bytes);
        loaded += 1;
    }

    return .{
        .kt = arrs[0],
        .vt = arrs[1],
        .lt = arrs[2],
        .rt = arrs[3],
    };
}

fn dirHasCanonicalSpline(allocator: std.mem.Allocator, dir_path: []const u8) bool {
    const probe = std.fs.path.join(allocator, &.{ dir_path, "frozen_splines-hybrid27.npz" }) catch return false;
    defer allocator.free(probe);
    if (std.fs.path.isAbsolute(probe)) {
        std.fs.accessAbsolute(probe, .{}) catch return false;
    } else {
        std.fs.cwd().access(probe, .{}) catch return false;
    }
    return true;
}

pub fn findSplinesDirFromExeDir(
    allocator: std.mem.Allocator,
    explicit_dir: ?[]const u8,
    exe_dir_opt: ?[]const u8,
) ![]u8 {
    if (explicit_dir) |d| {
        if (d.len > 0) return std.fs.realpathAlloc(allocator, d);
    }

    // 1. Probe executable-relative paths BEFORE CWD (installed prefix + source tree layouts).
    if (exe_dir_opt) |exe_dir| {
        const exe_rels = [_][]const u8{
            "../share/neutr/splines",
            "splines",
            "../splines",
            "../../splines",
            "../../../splines",
            "../../../../splines",
            "..",
            "../..",
            "../../..",
            "../../../..",
        };
        for (exe_rels) |rel| {
            const dir_cand = std.fs.path.resolve(allocator, &.{ exe_dir, rel }) catch continue;
            if (dirHasCanonicalSpline(allocator, dir_cand)) {
                return dir_cand;
            }
            allocator.free(dir_cand);
        }
    }

    // 2. System-wide installed share locations.
    const sys_cands = [_][]const u8{
        "/usr/local/share/neutr/splines",
        "/usr/share/neutr/splines",
    };
    for (sys_cands) |cand| {
        if (dirHasCanonicalSpline(allocator, cand)) {
            return allocator.dupe(u8, cand);
        }
    }

    // 3. CWD-relative fallbacks (lowest priority).
    const rel_cands = [_][]const u8{
        "splines",
        "../splines",
        "../../splines",
        "../../../splines",
        ".",
        "..",
        "../..",
    };
    for (rel_cands) |cand| {
        if (dirHasCanonicalSpline(allocator, cand)) {
            return std.fs.cwd().realpathAlloc(allocator, cand);
        }
    }
    return error.SplinesDirNotFound;
}

pub fn findSplinesDir(allocator: std.mem.Allocator, explicit_dir: ?[]const u8) ![]u8 {
    const exe_dir_opt: ?[]u8 = std.fs.selfExeDirPathAlloc(allocator) catch null;
    defer if (exe_dir_opt) |ed| allocator.free(ed);
    return findSplinesDirFromExeDir(allocator, explicit_dir, exe_dir_opt);
}

pub fn packNeutrSplines(allocator: std.mem.Allocator, splines_dir: []const u8) !OwnedSplinePack {
    var rs_t = try loadNpzTable(allocator, splines_dir, "frozen_splines-hybrid27.npz", "rsqrt27");
    defer rs_t.deinit(allocator);
    var exp_t = try loadNpzTable(allocator, splines_dir, "frozen_splines-hybrid27.npz", "exp27");
    defer exp_t.deinit(allocator);
    var sig_t = try loadNpzTable(allocator, splines_dir, "frozen_splines-hybrid.npz", "sigmoid");
    defer sig_t.deinit(allocator);
    var sp_t = try loadNpzTable(allocator, splines_dir, "frozen_splines-hybrid.npz", "softplus_residual");
    defer sp_t.deinit(allocator);
    var rec_t = try loadNpzTable(allocator, splines_dir, "frozen_splines-003.npz", "reciprocal_softmax");
    defer rec_t.deinit(allocator);

    const lim: f32 = 1048576.0; // 2^20
    const inf: f32 = std.math.inf(f32);
    const rs_lo = rs_t.kt[0];
    const rs_hi = rs_t.kt[rs_t.kt.len - 1];
    const e_lo = exp_t.kt[0];
    const e_hi = exp_t.kt[exp_t.kt.len - 1];
    const sig_lo = sig_t.kt[0];
    const sig_hi = sig_t.kt[sig_t.kt.len - 1];
    const sp_u = sp_t.kt[sp_t.kt.len - 1];
    const rec_lo = rec_t.kt[0];
    const rec_hi = rec_t.kt[rec_t.kt.len - 1];

    const Spec = struct { tbl: *const RawTable, g: [4]f32 };
    const specs = [cabi.TBL_COUNT]Spec{
        .{ .tbl = &rs_t, .g = .{ rs_lo, rs_hi, -inf, inf } },
        .{ .tbl = &sig_t, .g = .{ -lim, lim, sig_lo, sig_hi } },
        .{ .tbl = &sig_t, .g = .{ -lim, lim, sig_lo, sig_hi } },
        .{ .tbl = &sp_t, .g = .{ -lim, lim, -sp_u, sp_u } },
        .{ .tbl = &exp_t, .g = .{ -lim, e_hi, e_lo, inf } },
        .{ .tbl = &exp_t, .g = .{ -lim, e_hi, e_lo, inf } },
        .{ .tbl = &rec_t, .g = .{ rec_lo, rec_hi, -inf, inf } },
    };

    var offsets: [cabi.TBL_COUNT + 1]i64 = undefined;
    var guards: [cabi.TBL_COUNT * 4]f32 = undefined;
    offsets[0] = 0;
    for (specs, 0..) |sp, i| {
        offsets[i + 1] = offsets[i] + @as(i64, @intCast(sp.tbl.kt.len));
        for (0..4) |k| guards[i * 4 + k] = sp.g[k];
    }

    const total_m: usize = @intCast(offsets[cabi.TBL_COUNT]);
    const data = try allocator.alloc(f32, 4 * total_m);
    var pos: usize = 0;
    for (specs) |sp| {
        const n = sp.tbl.kt.len;
        @memcpy(data[0 * total_m + pos ..][0..n], sp.tbl.kt);
        @memcpy(data[1 * total_m + pos ..][0..n], sp.tbl.vt);
        @memcpy(data[2 * total_m + pos ..][0..n], sp.tbl.lt);
        @memcpy(data[3 * total_m + pos ..][0..n], sp.tbl.rt);
        pos += n;
    }

    return .{
        .allocator = allocator,
        .data = data,
        .offsets = offsets,
        .guards = guards,
        .total_M = @intCast(total_m),
    };
}

test "packNeutrSplines loads and validates real frozen .npz files" {
    const allocator = std.testing.allocator;
    const sdir = try findSplinesDir(allocator, null);
    defer allocator.free(sdir);

    // Verify full 64-hex SHA-256 digests for all 4 certified spline tables on disk
    for (FROZEN_FILES) |spec| {
        const full_path = try std.fs.path.join(allocator, &.{ sdir, spec.filename });
        defer allocator.free(full_path);
        const file = try std.fs.openFileAbsolute(full_path, .{});
        defer file.close();
        const raw = try file.readToEndAlloc(allocator, 64 * 1024 * 1024);
        defer allocator.free(raw);
        try verifyFrozenSplineBytes(spec.filename, raw);
    }

    // Tampered payload fails full 64-char SHA-256 verification
    try std.testing.expectError(error.FrozenSplineShaMismatch, verifyFrozenSplineBytes("frozen_splines-hybrid27.npz", "tampered"));

    var pack = try packNeutrSplines(allocator, sdir);
    defer pack.deinit();
    try std.testing.expect(pack.total_M > 1000);
    try std.testing.expectEqual(@as(i64, 0), pack.offsets[0]);
    try std.testing.expectEqual(pack.total_M, pack.offsets[cabi.TBL_COUNT]);
}

test "findSplinesDirFromExeDir resolves installed <prefix>/bin -> <prefix>/share/neutr/splines before CWD" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.makePath("prefix/bin");
    try tmp.dir.makePath("prefix/share/neutr/splines");
    try tmp.dir.writeFile(.{
        .sub_path = "prefix/share/neutr/splines/frozen_splines-hybrid27.npz",
        .data = "PK\x03\x04",
    });

    const root = try tmp.dir.realpathAlloc(allocator, ".");
    defer allocator.free(root);
    const fake_bin = try std.fs.path.join(allocator, &.{ root, "prefix", "bin" });
    defer allocator.free(fake_bin);
    const expected_dir = try std.fs.path.join(allocator, &.{ root, "prefix", "share", "neutr", "splines" });
    defer allocator.free(expected_dir);

    const found = try findSplinesDirFromExeDir(allocator, null, fake_bin);
    defer allocator.free(found);
    try std.testing.expectEqualStrings(expected_dir, found);
}
