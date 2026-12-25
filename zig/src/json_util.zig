// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Pure JSON, C-string, float formatting, and request-priority utilities.
const std = @import("std");

pub const RequestPriority = enum(u8) {
    background = 0,
    interactive = 1,

    pub fn asStr(self: RequestPriority) []const u8 {
        return switch (self) {
            .background => "background",
            .interactive => "interactive",
        };
    }
};

pub fn parsePriorityStr(raw: ?[]const u8) error{InvalidPriority}!RequestPriority {
    const s = raw orelse return .interactive;
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (t.len == 0 or
        std.ascii.eqlIgnoreCase(t, "interactive") or
        std.ascii.eqlIgnoreCase(t, "high") or
        std.ascii.eqlIgnoreCase(t, "normal") or
        std.mem.eql(u8, t, "1"))
    {
        return .interactive;
    }
    if (std.ascii.eqlIgnoreCase(t, "background") or
        std.ascii.eqlIgnoreCase(t, "low") or
        std.ascii.eqlIgnoreCase(t, "batch") or
        std.mem.eql(u8, t, "0"))
    {
        return .background;
    }
    return error.InvalidPriority;
}

pub fn cStrSlice(buf: []const u8) []const u8 {
    const end = std.mem.indexOfScalar(u8, buf, 0) orelse buf.len;
    return buf[0..end];
}

pub fn writeCStr(dst: []u8, src: []const u8) void {
    if (dst.len == 0) return;
    @memset(dst, 0);
    const n = @min(src.len, dst.len - 1);
    if (n > 0) @memcpy(dst[0..n], src[0..n]);
    dst[n] = 0;
}

pub fn sanitizeFloat(v: f64) f64 {
    if (!std.math.isFinite(v) or v == 0.0) return 0.0;
    return v;
}

pub fn writeCompactFloat(w: anytype, val: f64) !void {
    const clean = sanitizeFloat(val);
    var buf: [64]u8 = undefined;
    const raw = std.fmt.bufPrint(&buf, "{d:.4}", .{clean}) catch {
        try w.writeAll("0.0");
        return;
    };
    if (std.mem.indexOfScalar(u8, raw, '.')) |dot_idx| {
        var end: usize = raw.len;
        const min_end = @min(raw.len, dot_idx + 2);
        while (end > min_end and raw[end - 1] == '0') {
            end -= 1;
        }
        try w.writeAll(raw[0..end]);
    } else {
        try w.writeAll(raw);
    }
}

fn constantTimeEql(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    var diff: u8 = 0;
    for (a, b) |x, y| diff |= (x ^ y);
    return diff == 0;
}

pub fn verifyAdminAuth(
    auth_header: ?[]const u8,
    x_admin_key: ?[]const u8,
    admin_keys: []const []const u8,
) bool {
    // Fail-closed: admin auth requires explicitly configured admin_keys (never falls back to
    // inference API keys) and requires an explicit `Bearer ` prefix on `Authorization`.
    if (admin_keys.len == 0) return false;
    var cand: ?[]const u8 = null;
    if (x_admin_key) |k| {
        const t = std.mem.trim(u8, k, " \t\r\n");
        if (t.len > 0) cand = t;
    }
    if (cand == null) {
        if (auth_header) |h| {
            const t = std.mem.trim(u8, h, " \t\r\n");
            if (t.len >= 7 and std.ascii.eqlIgnoreCase(t[0..7], "bearer ")) {
                const tok = std.mem.trim(u8, t[7..], " \t\r\n");
                if (tok.len > 0) cand = tok;
            }
        }
    }
    const token = cand orelse return false;
    var ok: u8 = 0;
    for (admin_keys) |k| {
        if (k.len > 0 and constantTimeEql(token, k)) ok |= 1;
    }
    return ok != 0;
}

test "verifyAdminAuth fails closed when admin_keys empty and requires Bearer prefix on Authorization" {
    const admin_keys = [_][]const u8{"admin-secret-key"};

    // Fail-closed when no admin keys configured
    try std.testing.expect(!verifyAdminAuth("Bearer admin-secret-key", null, &.{}));
    try std.testing.expect(!verifyAdminAuth(null, "admin-secret-key", &.{}));
    try std.testing.expect(!verifyAdminAuth(null, null, &.{}));

    // Bare Authorization header without `Bearer ` prefix MUST be rejected
    try std.testing.expect(!verifyAdminAuth("admin-secret-key", null, &admin_keys));
    try std.testing.expect(!verifyAdminAuth("Basic admin-secret-key", null, &admin_keys));
    try std.testing.expect(!verifyAdminAuth("Bearer ", null, &admin_keys));
    try std.testing.expect(!verifyAdminAuth("Bearer wrong-key", null, &admin_keys));
    try std.testing.expect(!verifyAdminAuth(null, null, &admin_keys));

    // Valid Bearer Authorization and X-Admin-Key accepted
    try std.testing.expect(verifyAdminAuth("Bearer admin-secret-key", null, &admin_keys));
    try std.testing.expect(verifyAdminAuth("bearer admin-secret-key", null, &admin_keys));
    try std.testing.expect(verifyAdminAuth(null, "admin-secret-key", &admin_keys));
    try std.testing.expect(!verifyAdminAuth(null, "wrong-key", &admin_keys));
}
