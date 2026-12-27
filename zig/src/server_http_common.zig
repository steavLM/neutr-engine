// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// server_http_common.zig -- Shared OpenAI HTTP, SSE, Auth, Health & CLI Layer
// =============================================================================
// Single source of truth for HTTP framing, constant-time bearer auth, OpenAI
// error envelopes, SSE framing, canonical `/health` JSON fields, and shared
// CLI flags across Qwen (`main.zig`) and Glimmer (`glimmer_server.zig`).
// =============================================================================

const std = @import("std");
const builtin = @import("builtin");

// -----------------------------------------------------------------------------
// Canonical Defaults & Limits
// -----------------------------------------------------------------------------

pub const DEFAULT_PREFILL_CHUNK: usize = 2048;
pub const DEFAULT_HOST: []const u8 = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 8080;
pub const DEFAULT_KV_MODE: []const u8 = "full-vmm";
pub const DEFAULT_MAX_QUEUE_DEPTH: usize = 256;
pub const DEFAULT_MAX_CONTEXT: i32 = 32768;
pub const DEFAULT_MAX_SLOTS: usize = 64;
pub const MAX_ALLOWED_CONTEXT: i32 = 4_194_304;
pub const MAX_ALLOWED_ORBITAL_CONTEXT: i32 = 100_000_000;
pub const MAX_ALLOWED_SLOTS: usize = 64;

pub const ENV_TRIM_CHARS: []const u8 = " \t\r\n\x0b\x0c";

// -----------------------------------------------------------------------------
// Canonical Environment Variable Helpers
// -----------------------------------------------------------------------------

pub fn trimEnvSlice(raw: ?[]const u8) ?[]const u8 {
    const s = raw orelse return null;
    const t = std.mem.trim(u8, s, ENV_TRIM_CHARS);
    return if (t.len == 0) null else t;
}

pub fn parseEnvBool(raw: ?[]const u8, fallback: bool) bool {
    const t = trimEnvSlice(raw) orelse return fallback;
    if (std.mem.eql(u8, t, "1") or
        std.ascii.eqlIgnoreCase(t, "true") or
        std.ascii.eqlIgnoreCase(t, "on") or
        std.ascii.eqlIgnoreCase(t, "yes"))
    {
        return true;
    }
    if (std.mem.eql(u8, t, "0") or
        std.ascii.eqlIgnoreCase(t, "false") or
        std.ascii.eqlIgnoreCase(t, "off") or
        std.ascii.eqlIgnoreCase(t, "no"))
    {
        return false;
    }
    return fallback;
}

pub fn parseEnvI32(raw: ?[]const u8, fallback: i32) i32 {
    const t = trimEnvSlice(raw) orelse return fallback;
    return std.fmt.parseInt(i32, t, 10) catch fallback;
}

pub fn parseEnvF32(raw: ?[]const u8, fallback: f32) f32 {
    const t = trimEnvSlice(raw) orelse return fallback;
    const v = std.fmt.parseFloat(f32, t) catch return fallback;
    return if (std.math.isFinite(v)) v else fallback;
}

pub fn isEnvFlagTruthy(raw: ?[]const u8) bool {
    const t = trimEnvSlice(raw) orelse return false;
    if (std.mem.eql(u8, t, "0") or
        std.ascii.eqlIgnoreCase(t, "false") or
        std.ascii.eqlIgnoreCase(t, "off") or
        std.ascii.eqlIgnoreCase(t, "no"))
    {
        return false;
    }
    return true;
}

/// Returns the trimmed non-empty value of environment variable `name`, or `null`
/// if unset, empty, or ASCII whitespace-only.
pub fn envStr(name: [:0]const u8) ?[]const u8 {
    const raw = std.posix.getenv(name) orelse return null;
    return trimEnvSlice(raw);
}

/// Parses a boolean env var (trimmed, case-insensitive):
/// `1/true/on/yes` -> `true`, `0/false/off/no` -> `false`, else `fallback`.
pub fn envBool(name: [:0]const u8, fallback: bool) bool {
    return parseEnvBool(envStr(name), fallback);
}

/// Parses a base-10 `i32` env var (trimmed); returns `fallback` on unset/empty/invalid/overflow.
pub fn envI32(name: [:0]const u8, fallback: i32) i32 {
    return parseEnvI32(envStr(name), fallback);
}

/// Parses a finite `f32` env var (trimmed); returns `fallback` on unset/empty/invalid/NaN/Inf.
pub fn envF32(name: [:0]const u8, fallback: f32) f32 {
    return parseEnvF32(envStr(name), fallback);
}

/// Returns `true` when env var `name` is set, non-blank after ASCII trimming, and not
/// `0`/`false`/`off`/`no` (case-insensitive).
pub fn envFlagTruthy(name: [:0]const u8) bool {
    return isEnvFlagTruthy(envStr(name));
}

pub const LEGACY_CUDA_LIB_WARNING: []const u8 =
    "deprecated flag '--cuda-lib' is a legacy alias; prefer '--lib-path'";

pub const CANONICAL_KV_MODES = [_][]const u8{
    "full-vmm",
    "qsa",
    "orbital-qsa",
    "narmer-nope",
    "kivi2",
    "keepkv20",
    "narmer-orbital",
    "orbital-kivi2",
};

pub const CANONICAL_FLAG_HELP: []const u8 =
    "Canonical Shared Server Flags:\n" ++
    "  --host <addr>               Bind address (default: 127.0.0.1)\n" ++
    "  --port <u16>                Listen port (default: 8080)\n" ++
    "  --lib-path <path>           Backend shared library path (.so/.dylib)\n" ++
    "  --cuda-lib <path>           [DEPRECATED alias for --lib-path]\n" ++
    "  --prefill-chunk <tokens>    Prefill chunk size in tokens (default: 2048)\n" ++
    "  --vmm-kv | --no-vmm-kv      Toggle VMM-backed paged KV cache\n" ++
    "  --kv-mode <mode>            auto|full-vmm|qsa|orbital-qsa|narmer-nope|kivi2|keepkv20|narmer-orbital|orbital-kivi2 (default: full-vmm)\n" ++
    "  --max-context <n|auto>      Maximum context tokens or 'auto' (default: 32768)\n" ++
    "  --max-slots <n>             Maximum concurrent batch slots, 1..64 (default: 64)\n" ++
    "  --max-queue-depth <n>       Maximum pending request queue depth (default: 256)\n";

pub fn writeCanonicalFlagsHelp(writer: anytype) !void {
    try writer.writeAll(CANONICAL_FLAG_HELP);
}

// -----------------------------------------------------------------------------
// Canonical CLI Flag Parsing
// -----------------------------------------------------------------------------

pub const FlagParseError = error{
    MissingArgumentValue,
    InvalidPort,
    InvalidPrefillChunk,
    InvalidKvMode,
    InvalidMaxContext,
    InvalidMaxSlots,
    InvalidQueueDepth,
};

pub const CommonFlags = struct {
    host: []const u8 = DEFAULT_HOST,
    port: u16 = DEFAULT_PORT,
    lib_path: []const u8 = "",
    lib_path_canonical_set: bool = false,
    used_legacy_cuda_lib_alias: bool = false,
    prefill_chunk: usize = DEFAULT_PREFILL_CHUNK,
    prefill_chunk_set: bool = false,
    vmm_kv: ?bool = null,
    kv_mode: []const u8 = DEFAULT_KV_MODE,
    kv_mode_auto: bool = false,
    max_context: i32 = DEFAULT_MAX_CONTEXT,
    max_context_auto: bool = false,
    max_slots: usize = DEFAULT_MAX_SLOTS,
    max_slots_set: bool = false,
    max_queue_depth: usize = DEFAULT_MAX_QUEUE_DEPTH,
};

pub const FlagParseResult = struct {
    consumed: bool,
    warning: ?[]const u8 = null,
};

pub fn isValidKvMode(raw: []const u8) bool {
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (std.ascii.eqlIgnoreCase(t, "auto")) return true;
    for (CANONICAL_KV_MODES) |mode| {
        if (std.mem.eql(u8, t, mode)) return true;
    }
    return false;
}

fn nextFlagVal(args: []const []const u8, idx: *usize) FlagParseError![]const u8 {
    if (idx.* + 1 >= args.len) return error.MissingArgumentValue;
    idx.* += 1;
    return args[idx.*];
}

/// Parses one canonical server flag at `args[idx.*]`, advancing `idx.*` when a
/// flag consumes a value argument. Returns `consumed = false` for unrecognized
/// flags so callers can dispatch backend-specific flags cleanly.
pub fn parseCommonFlag(
    args: []const []const u8,
    idx: *usize,
    out: *CommonFlags,
) FlagParseError!FlagParseResult {
    const a = args[idx.*];
    if (std.mem.eql(u8, a, "--host")) {
        out.host = try nextFlagVal(args, idx);
        return .{ .consumed = true };
    }
    if (std.mem.eql(u8, a, "--port")) {
        const raw = try nextFlagVal(args, idx);
        const port = std.fmt.parseInt(u16, raw, 10) catch return error.InvalidPort;
        if (port == 0) return error.InvalidPort;
        out.port = port;
        return .{ .consumed = true };
    }
    if (std.mem.eql(u8, a, "--lib-path")) {
        out.lib_path = try nextFlagVal(args, idx);
        out.lib_path_canonical_set = true;
        return .{ .consumed = true };
    }
    if (std.mem.eql(u8, a, "--cuda-lib")) {
        const val = try nextFlagVal(args, idx);
        out.used_legacy_cuda_lib_alias = true;
        if (!out.lib_path_canonical_set) {
            out.lib_path = val;
        }
        return .{ .consumed = true, .warning = LEGACY_CUDA_LIB_WARNING };
    }
    if (std.mem.eql(u8, a, "--prefill-chunk")) {
        const raw = try nextFlagVal(args, idx);
        const chunk = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidPrefillChunk;
        if (chunk == 0) return error.InvalidPrefillChunk;
        out.prefill_chunk = chunk;
        out.prefill_chunk_set = true;
        return .{ .consumed = true };
    }
    if (std.mem.eql(u8, a, "--vmm-kv")) {
        out.vmm_kv = true;
        return .{ .consumed = true };
    }
    if (std.mem.eql(u8, a, "--no-vmm-kv")) {
        out.vmm_kv = false;
        return .{ .consumed = true };
    }
    if (std.mem.eql(u8, a, "--kv-mode")) {
        const raw = std.mem.trim(u8, try nextFlagVal(args, idx), " \t\r\n");
        if (!isValidKvMode(raw)) return error.InvalidKvMode;
        if (std.ascii.eqlIgnoreCase(raw, "auto")) {
            out.kv_mode_auto = true;
        } else {
            out.kv_mode = raw;
            out.kv_mode_auto = false;
        }
        return .{ .consumed = true };
    }
    if (std.mem.eql(u8, a, "--max-context") or std.mem.eql(u8, a, "--max-ctx")) {
        const raw = std.mem.trim(u8, try nextFlagVal(args, idx), " \t\r\n");
        if (std.ascii.eqlIgnoreCase(raw, "auto")) {
            out.max_context_auto = true;
        } else {
            const mc = std.fmt.parseInt(i32, raw, 10) catch return error.InvalidMaxContext;
            if (mc <= 0 or mc > MAX_ALLOWED_ORBITAL_CONTEXT) return error.InvalidMaxContext;
            out.max_context = mc;
            out.max_context_auto = false;
        }
        return .{ .consumed = true };
    }
    if (std.mem.eql(u8, a, "--max-slots")) {
        const raw = try nextFlagVal(args, idx);
        const ms = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidMaxSlots;
        if (ms == 0 or ms > MAX_ALLOWED_SLOTS) return error.InvalidMaxSlots;
        out.max_slots = ms;
        out.max_slots_set = true;
        return .{ .consumed = true };
    }
    if (std.mem.eql(u8, a, "--max-queue-depth")) {
        const raw = try nextFlagVal(args, idx);
        const qd = std.fmt.parseInt(usize, raw, 10) catch return error.InvalidQueueDepth;
        if (qd == 0) return error.InvalidQueueDepth;
        out.max_queue_depth = qd;
        return .{ .consumed = true };
    }
    return .{ .consumed = false };
}

// -----------------------------------------------------------------------------
// Constant-Time Bearer Authentication
// -----------------------------------------------------------------------------

/// Compares two byte slices using `std.crypto.timing_safe.eql` in fixed 32-byte
/// blocks when lengths match so secret comparison avoids early-exit branches.
pub fn constantTimeEql(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    var mismatch: u8 = 0;
    var offset: usize = 0;
    while (offset + 32 <= a.len) : (offset += 32) {
        var ca: [32]u8 = undefined;
        var cb: [32]u8 = undefined;
        @memcpy(&ca, a[offset .. offset + 32]);
        @memcpy(&cb, b[offset .. offset + 32]);
        mismatch |= @intFromBool(!std.crypto.timing_safe.eql([32]u8, ca, cb));
    }
    if (offset < a.len) {
        var ta: [32]u8 = .{0} ** 32;
        var tb: [32]u8 = .{0} ** 32;
        const rem = a.len - offset;
        @memcpy(ta[0..rem], a[offset..]);
        @memcpy(tb[0..rem], b[offset..]);
        mismatch |= @intFromBool(!std.crypto.timing_safe.eql([32]u8, ta, tb));
    }
    return mismatch == 0;
}

/// Validates an HTTP `Authorization: Bearer <token>` header against a single
/// expected API key. Fails closed if `expected_key` is empty, the header is
/// missing, the `"Bearer "` prefix is absent, or the token is empty.
pub fn bearerAuthOk(auth_header: ?[]const u8, expected_key: []const u8) bool {
    if (expected_key.len == 0) return false;
    const hdr = auth_header orelse return false;
    const prefix = "Bearer ";
    if (!std.mem.startsWith(u8, hdr, prefix)) return false;
    const token = std.mem.trim(u8, hdr[prefix.len..], " \t\r");
    if (token.len == 0) return false;
    return constantTimeEql(token, expected_key);
}

/// Multi-key helper matching existing server semantics: if `valid_keys` is empty,
/// bearer auth is disabled (`true`); otherwise checks every non-empty key without
/// short-circuiting.
pub fn bearerAuthAnyOk(auth_header: ?[]const u8, valid_keys: []const []const u8) bool {
    if (valid_keys.len == 0) return true;
    var ok: u8 = 0;
    for (valid_keys) |k| {
        if (bearerAuthOk(auth_header, k)) ok |= 1;
    }
    return ok != 0;
}

// -----------------------------------------------------------------------------
// HTTP Parsing Helpers
// -----------------------------------------------------------------------------

pub const ContentLengthError = error{
    InvalidContentLength,
    ConflictingContentLength,
};

/// Scans raw HTTP header lines for `Content-Length` (case-insensitive).
/// Returns `null` if absent, errors on malformed values, whitespace before `:`,
/// or duplicate `Content-Length` headers (RFC 7230 §3.2.4 / §3.3.3).
pub fn parseContentLength(headers: []const u8) ContentLengthError!?usize {
    var result: ?usize = null;
    var lines = std.mem.splitScalar(u8, headers, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimRight(u8, raw_line, "\r");
        if (line.len == 0) continue;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const raw_name = line[0..colon];
        const trimmed_name = std.mem.trim(u8, raw_name, " \t");
        if (!std.ascii.eqlIgnoreCase(trimmed_name, "content-length")) continue;
        if (raw_name.len != trimmed_name.len) return error.InvalidContentLength;
        const val = std.mem.trim(u8, line[colon + 1 ..], " \t");
        if (val.len == 0) return error.InvalidContentLength;
        for (val) |c| {
            if (!std.ascii.isDigit(c)) return error.InvalidContentLength;
        }
        const parsed = std.fmt.parseInt(usize, val, 10) catch return error.InvalidContentLength;
        if (result != null) return error.ConflictingContentLength;
        result = parsed;
    }
    return result;
}

/// Case-insensitive lookup for a single HTTP header line inside raw headers.
/// Rejects whitespace before `:` (RFC 7230 §3.2.4) and returns the trimmed
/// value slice referencing `headers`, or `null` if absent.
pub fn findHeaderValue(headers: []const u8, target_name: []const u8) ?[]const u8 {
    var lines = std.mem.splitScalar(u8, headers, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimRight(u8, raw_line, "\r");
        if (line.len == 0) continue;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = line[0..colon];
        if (std.ascii.eqlIgnoreCase(name, target_name)) {
            return std.mem.trim(u8, line[colon + 1 ..], " \t");
        }
    }
    return null;
}

pub const ReadBodyError = error{
    BodyTooLarge,
    UnexpectedEof,
    OutOfMemory,
};

/// Reads an exact HTTP request body bounded by `max_bytes`, emitting
/// `HTTP/1.1 100 Continue` if requested and bytes remain after `body_pref`.
pub fn readBoundedBody(
    allocator: std.mem.Allocator,
    reader: anytype,
    writer: anytype,
    content_len: usize,
    expect_continue: bool,
    body_pref: []const u8,
    max_bytes: usize,
) ![]u8 {
    if (content_len > max_bytes) return error.BodyTooLarge;
    if (content_len == 0) return try allocator.alloc(u8, 0);
    if (expect_continue and body_pref.len < content_len) {
        try writer.writeAll("HTTP/1.1 100 Continue\r\n\r\n");
    }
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

/// Non-blocking check for client socket disconnect (HUP/ERR/RDHUP or FIN via MSG_PEEK).
pub fn isClientDisconnected(fd: std.posix.fd_t) bool {
    const rdhup_flag: i16 = if (@hasDecl(std.posix.POLL, "RDHUP")) std.posix.POLL.RDHUP else 0;
    var pfds = [_]std.posix.pollfd{.{
        .fd = fd,
        .events = std.posix.POLL.IN | std.posix.POLL.HUP | std.posix.POLL.ERR | rdhup_flag,
        .revents = 0,
    }};
    const ready = std.posix.poll(&pfds, 0) catch return true;
    if (ready <= 0) return false;
    const rev = pfds[0].revents;
    if ((rev & (std.posix.POLL.HUP | std.posix.POLL.ERR | std.posix.POLL.NVAL | rdhup_flag)) != 0) return true;
    if ((rev & std.posix.POLL.IN) != 0) {
        const msg_flags: u32 = comptime blk: {
            if (@typeInfo(std.posix.MSG) == .@"struct" and @hasDecl(std.posix.MSG, "PEEK") and @hasDecl(std.posix.MSG, "DONTWAIT")) {
                break :blk std.posix.MSG.PEEK | std.posix.MSG.DONTWAIT;
            } else if (builtin.os.tag == .macos) {
                break :blk 0x2 | 0x80; // Darwin MSG_PEEK | MSG_DONTWAIT
            } else {
                break :blk 0;
            }
        };
        if (msg_flags != 0) {
            var peek_buf: [1]u8 = undefined;
            const n = std.posix.recv(fd, &peek_buf, msg_flags) catch |err| switch (err) {
                error.WouldBlock => return false,
                else => return true,
            };
            if (n == 0) return true;
        }
    }
    return false;
}

fn containsAsciiTokenIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    var it = std.mem.splitScalar(u8, haystack, ',');
    while (it.next()) |part| {
        const trimmed = std.mem.trim(u8, part, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(trimmed, needle)) return true;
    }
    return false;
}

/// Evaluates HTTP persistent connection semantics: HTTP/1.1 defaults to keep-alive
/// unless `Connection: close`; HTTP/1.0 defaults to close unless `Connection: keep-alive`.
pub fn isKeepAlive(http_version: []const u8, connection_header: ?[]const u8) bool {
    const ver = std.mem.trim(u8, http_version, " \t\r\n");
    var keep = std.ascii.eqlIgnoreCase(ver, "HTTP/1.1");
    if (connection_header) |conn| {
        if (containsAsciiTokenIgnoreCase(conn, "close")) {
            keep = false;
        } else if (containsAsciiTokenIgnoreCase(conn, "keep-alive")) {
            keep = true;
        }
    }
    return keep;
}

pub fn statusText(code: u16) []const u8 {
    return switch (code) {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        413 => "Payload Too Large",
        422 => "Unprocessable Entity",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        529 => "Overloaded",
        else => if (code < 400) "OK" else "Error",
    };
}

// -----------------------------------------------------------------------------
// JSON, Error Envelope, SSE & Health Writers
// -----------------------------------------------------------------------------

pub fn writeJsonResponse(
    writer: anytype,
    status: u16,
    body: []const u8,
    keep_alive: bool,
    extra_headers: []const u8,
) !void {
    const conn = if (keep_alive) "keep-alive" else "close";
    try writer.print(
        "HTTP/1.1 {d} {s}\r\n" ++
            "Content-Type: application/json; charset=utf-8\r\n" ++
            "Content-Length: {d}\r\n" ++
            "Connection: {s}\r\n",
        .{ status, statusText(status), body.len, conn },
    );
    if (extra_headers.len > 0) {
        try writer.writeAll(extra_headers);
        if (!std.mem.endsWith(u8, extra_headers, "\r\n")) {
            try writer.writeAll("\r\n");
        }
    }
    try writer.writeAll("\r\n");
    try writer.writeAll(body);
}

/// Writes the canonical OpenAI error JSON envelope:
/// `{"error":{"message":...,"type":...,"code":...}}` with RFC 8259 escaping.
pub fn writeOpenAiErrorBody(
    writer: anytype,
    status: u16,
    message: []const u8,
    err_type: []const u8,
    code: ?[]const u8,
) !void {
    try writer.writeAll("{\"error\":{\"message\":");
    try std.json.stringify(message, .{}, writer);
    try writer.writeAll(",\"type\":");
    try std.json.stringify(err_type, .{}, writer);
    try writer.writeAll(",\"code\":");
    if (code) |c| {
        try std.json.stringify(c, .{}, writer);
    } else {
        try writer.print("{d}", .{status});
    }
    try writer.writeAll("}}");
}

pub fn writeErrorJson(
    allocator: std.mem.Allocator,
    writer: anytype,
    status: u16,
    message: []const u8,
    err_type: []const u8,
    code: ?[]const u8,
    keep_alive: bool,
) !void {
    var body = std.ArrayList(u8).init(allocator);
    defer body.deinit();
    try writeOpenAiErrorBody(body.writer(), status, message, err_type, code);
    try writeJsonResponse(writer, status, body.items, keep_alive, "");
}

pub fn writeSseHeaders(writer: anytype, extra_headers: []const u8) !void {
    const base_hdrs =
        "HTTP/1.1 200 OK\r\n" ++
        "Content-Type: text/event-stream; charset=utf-8\r\n" ++
        "Cache-Control: no-cache\r\n" ++
        "X-Accel-Buffering: no\r\n" ++
        "Connection: close\r\n";
    const need_crlf = (extra_headers.len > 0 and !std.mem.endsWith(u8, extra_headers, "\r\n"));
    const total_len = base_hdrs.len + extra_headers.len + (if (need_crlf) @as(usize, 2) else @as(usize, 0)) + 2;
    var stack_buf: [2048]u8 = undefined;
    if (total_len <= stack_buf.len) {
        var pos: usize = 0;
        @memcpy(stack_buf[pos .. pos + base_hdrs.len], base_hdrs);
        pos += base_hdrs.len;
        if (extra_headers.len > 0) {
            @memcpy(stack_buf[pos .. pos + extra_headers.len], extra_headers);
            pos += extra_headers.len;
            if (need_crlf) {
                @memcpy(stack_buf[pos .. pos + 2], "\r\n");
                pos += 2;
            }
        }
        @memcpy(stack_buf[pos .. pos + 2], "\r\n");
        pos += 2;
        try writer.writeAll(stack_buf[0..pos]);
        return;
    }
    var bw = std.io.bufferedWriter(writer);
    const bww = bw.writer();
    try bww.writeAll(base_hdrs);
    if (extra_headers.len > 0) {
        try bww.writeAll(extra_headers);
        if (need_crlf) try bww.writeAll("\r\n");
    }
    try bww.writeAll("\r\n");
    try bw.flush();
}

/// Appends a spec-compliant SSE `data:` frame into `out` without writing to the socket yet.
pub fn appendSseDataFrame(out: *std.ArrayList(u8), payload: []const u8) !void {
    if (payload.len == 0) {
        try out.appendSlice("data: \n\n");
        return;
    }
    if (std.mem.indexOfScalar(u8, payload, '\n') == null) {
        const line = std.mem.trimRight(u8, payload, "\r");
        try out.ensureUnusedCapacity(6 + line.len + 2);
        out.appendSliceAssumeCapacity("data: ");
        out.appendSliceAssumeCapacity(line);
        out.appendSliceAssumeCapacity("\n\n");
        return;
    }
    var it = std.mem.splitScalar(u8, payload, '\n');
    while (it.next()) |raw_line| {
        const line = std.mem.trimRight(u8, raw_line, "\r");
        try out.ensureUnusedCapacity(6 + line.len + 1);
        out.appendSliceAssumeCapacity("data: ");
        out.appendSliceAssumeCapacity(line);
        out.appendAssumeCapacity('\n');
    }
    try out.append('\n');
}

/// Formats and writes an SSE `data:` frame using a caller-owned reusable buffer in ONE `writeAll` call,
/// regardless of payload size (eliminates per-chunk allocations and multi-syscall TCP_NODELAY churn).
pub fn writeSseDataBuffered(writer: anytype, payload: []const u8, scratch: *std.ArrayList(u8)) !void {
    scratch.clearRetainingCapacity();
    try appendSseDataFrame(scratch, payload);
    try writer.writeAll(scratch.items);
}

/// Formats an SSE `data:` frame, prefixing every embedded line so payloads with
/// `\n` or `\r\n` remain spec-compliant Server-Sent Events.
/// Assembles the full frame into a single stack buffer and issues ONE `writer.writeAll(...)`
/// syscall instead of 4 separate unbuffered `TCP_NODELAY` writes.
pub fn writeSseData(writer: anytype, payload: []const u8) !void {
    if (payload.len == 0) {
        try writer.writeAll("data: \n\n");
        return;
    }
    var frame_buf: [8192]u8 = undefined;
    if (std.mem.indexOfScalar(u8, payload, '\n') == null) {
        const line = std.mem.trimRight(u8, payload, "\r");
        const total_len = 6 + line.len + 2;
        if (total_len <= frame_buf.len) {
            @memcpy(frame_buf[0..6], "data: ");
            @memcpy(frame_buf[6 .. 6 + line.len], line);
            frame_buf[6 + line.len] = '\n';
            frame_buf[7 + line.len] = '\n';
            try writer.writeAll(frame_buf[0..total_len]);
            return;
        }
        var bw = std.io.bufferedWriter(writer);
        const bww = bw.writer();
        try bww.writeAll("data: ");
        try bww.writeAll(line);
        try bww.writeAll("\n\n");
        try bw.flush();
        return;
    }
    var used: usize = 0;
    var it = std.mem.splitScalar(u8, payload, '\n');
    while (it.next()) |raw_line| {
        const line = std.mem.trimRight(u8, raw_line, "\r");
        const need = 6 + line.len + 1;
        if (need <= frame_buf.len) {
            if (used + need > frame_buf.len) {
                try writer.writeAll(frame_buf[0..used]);
                used = 0;
            }
            @memcpy(frame_buf[used .. used + 6], "data: ");
            used += 6;
            @memcpy(frame_buf[used .. used + line.len], line);
            used += line.len;
            frame_buf[used] = '\n';
            used += 1;
        } else {
            if (used > 0) {
                try writer.writeAll(frame_buf[0..used]);
                used = 0;
            }
            var bw = std.io.bufferedWriter(writer);
            const bww = bw.writer();
            try bww.writeAll("data: ");
            try bww.writeAll(line);
            try bww.writeByte('\n');
            try bw.flush();
        }
    }
    if (used + 1 > frame_buf.len) {
        try writer.writeAll(frame_buf[0..used]);
        used = 0;
    }
    frame_buf[used] = '\n';
    used += 1;
    try writer.writeAll(frame_buf[0..used]);
}

pub fn writeSseDone(writer: anytype) !void {
    try writer.writeAll("data: [DONE]\n\n");
}

pub fn writeSseEvent(writer: anytype, event_name: []const u8, payload: []const u8) !void {
    if (std.mem.indexOfScalar(u8, payload, '\n') == null) {
        const line = std.mem.trimRight(u8, payload, "\r");
        const total_len = 7 + event_name.len + 1 + 6 + line.len + 2;
        var frame_buf: [8192]u8 = undefined;
        if (total_len <= frame_buf.len) {
            var pos: usize = 0;
            @memcpy(frame_buf[pos .. pos + 7], "event: ");
            pos += 7;
            @memcpy(frame_buf[pos .. pos + event_name.len], event_name);
            pos += event_name.len;
            frame_buf[pos] = '\n';
            pos += 1;
            @memcpy(frame_buf[pos .. pos + 6], "data: ");
            pos += 6;
            @memcpy(frame_buf[pos .. pos + line.len], line);
            pos += line.len;
            frame_buf[pos] = '\n';
            frame_buf[pos + 1] = '\n';
            pos += 2;
            try writer.writeAll(frame_buf[0..pos]);
            return;
        }
    }
    var bw = std.io.bufferedWriter(writer);
    const bww = bw.writer();
    try bww.writeAll("event: ");
    try bww.writeAll(event_name);
    try bww.writeByte('\n');
    try writeSseData(bww, payload);
    try bw.flush();
}

pub fn writeSseComment(writer: anytype, comment: []const u8) !void {
    const total_len = 2 + comment.len + 2;
    var frame_buf: [512]u8 = undefined;
    if (total_len <= frame_buf.len) {
        @memcpy(frame_buf[0..2], ": ");
        @memcpy(frame_buf[2 .. 2 + comment.len], comment);
        frame_buf[2 + comment.len] = '\n';
        frame_buf[3 + comment.len] = '\n';
        try writer.writeAll(frame_buf[0..total_len]);
        return;
    }
    var bw = std.io.bufferedWriter(writer);
    const bww = bw.writer();
    try bww.writeAll(": ");
    try bww.writeAll(comment);
    try bww.writeAll("\n\n");
    try bw.flush();
}

pub const HealthFields = struct {
    status_ok: bool = true,
    engine: []const u8 = "neutr-strata-zig",
    model: []const u8,
    arch: ?[]const u8 = null,
    unsafe_excess_total: f64 = 0.0,
    kv_mode: []const u8 = DEFAULT_KV_MODE,
    vmm_kv: bool = false,
    max_context: i32 = DEFAULT_MAX_CONTEXT,
    prefill_chunk: usize = DEFAULT_PREFILL_CHUNK,
    max_slots: usize = DEFAULT_MAX_SLOTS,
    active_slots: usize = 0,
};

fn sanitizeHealthFloat(v: f64) f64 {
    if (!std.math.isFinite(v) or v == 0.0) return 0.0;
    return v;
}

/// Emits the canonical `/health` JSON schema with fail-closed status evaluation:
/// any non-finite or non-zero `unsafe_excess_total` forces `"status":"degraded"`.
pub fn writeHealthJson(writer: anytype, fields: HealthFields) !void {
    const excess_ok = std.math.isFinite(fields.unsafe_excess_total) and fields.unsafe_excess_total == 0.0;
    const status_str: []const u8 = if (fields.status_ok and excess_ok) "ok" else "degraded";
    const excess_json = sanitizeHealthFloat(fields.unsafe_excess_total);

    try writer.print("{{\"status\":\"{s}\",\"engine\":", .{status_str});
    try std.json.stringify(fields.engine, .{}, writer);
    if (fields.arch) |a| {
        try writer.writeAll(",\"arch\":");
        try std.json.stringify(a, .{}, writer);
    }
    try writer.writeAll(",\"model\":");
    try std.json.stringify(fields.model, .{}, writer);
    try writer.print(",\"unsafe_excess_total\":{d:.6},\"kv_mode\":", .{excess_json});
    try std.json.stringify(fields.kv_mode, .{}, writer);
    try writer.print(
        ",\"vmm_kv\":{s},\"max_context\":{d},\"prefill_chunk\":{d},\"max_slots\":{d},\"active_slots\":{d}}}",
        .{
            if (fields.vmm_kv) "true" else "false",
            fields.max_context,
            fields.prefill_chunk,
            fields.max_slots,
            fields.active_slots,
        },
    );
}

// -----------------------------------------------------------------------------
// Shared Exact-Prefix Contract, KV Codec Mode & Async Grammar Mode Helpers
// -----------------------------------------------------------------------------

pub const MAX_PARENT_PREFIX_ID_LEN: usize = 256;

pub const ExactPrefixReqOpts = struct {
    require_exact_prefix: bool = false,
    parent_prefix_id: ?[]const u8 = null,
    parent_prefix_hash: u64 = 0,
    require_exact_prefix_tokens: ?usize = null,

    pub fn isEnforced(self: ExactPrefixReqOpts) bool {
        return self.require_exact_prefix or self.require_exact_prefix_tokens != null;
    }
};

pub const PrefixMissInfo = struct {
    matched_tokens: usize = 0,
    required_tokens: usize = 0,
    prompt_tokens: usize = 0,
    parent_not_found: bool = false,
    exact_resume_unavailable: bool = false,
};

pub const ExactPrefixParseError = error{
    InvalidRequireExactPrefix,
    InvalidParentPrefixId,
    InvalidRequireExactPrefixTokens,
};

/// Canonical 64-bit hash for `prefix_id` / `parent_prefix_id` tags across Qwen
/// and Glimmer (`Wyhash` over trimmed UTF-8 bytes; returns `0` if blank and `1`
/// if raw hash is `0`, matching `admin_routes.hashPrefixId`).
pub fn hashPrefixTag(tag: []const u8) u64 {
    const t = std.mem.trim(u8, tag, " \t\r\n");
    if (t.len == 0) return 0;
    const h = std.hash.Wyhash.hash(0x517cc1b727220a95, t);
    return if (h == 0) 1 else h;
}

fn findExactPrefixField(
    root_obj: std.json.ObjectMap,
    extra_obj: ?std.json.ObjectMap,
    metadata_obj: ?std.json.ObjectMap,
    key: []const u8,
) ?std.json.Value {
    if (root_obj.get(key)) |v| {
        if (v != .null) return v;
    }
    if (extra_obj) |eo| {
        if (eo.get(key)) |v| {
            if (v != .null) return v;
        }
    }
    if (metadata_obj) |mo| {
        if (mo.get(key)) |v| {
            if (v != .null) return v;
        }
    }
    return null;
}

/// Parses exact-prefix request contract fields checking `root_obj`, then
/// `extra_obj`, then `metadata_obj`:
/// - `require_exact_prefix`: strict boolean
/// - `parent_prefix_id`: strict non-empty string (`len <= 256`), hashes via `hashPrefixTag`
/// - `require_exact_prefix_tokens`: strict integer `>= 1`, implies `require_exact_prefix = true`
pub fn parseExactPrefixOpts(
    root_obj: std.json.ObjectMap,
    extra_obj: ?std.json.ObjectMap,
    metadata_obj: ?std.json.ObjectMap,
) ExactPrefixParseError!ExactPrefixReqOpts {
    var out: ExactPrefixReqOpts = .{};

    if (findExactPrefixField(root_obj, extra_obj, metadata_obj, "require_exact_prefix")) |v| {
        if (v != .bool) return error.InvalidRequireExactPrefix;
        out.require_exact_prefix = v.bool;
    }

    if (findExactPrefixField(root_obj, extra_obj, metadata_obj, "parent_prefix_id")) |v| {
        if (v != .string) return error.InvalidParentPrefixId;
        if (v.string.len > MAX_PARENT_PREFIX_ID_LEN) return error.InvalidParentPrefixId;
        const trimmed = std.mem.trim(u8, v.string, " \t\r\n");
        if (trimmed.len == 0) return error.InvalidParentPrefixId;
        out.parent_prefix_id = trimmed;
        out.parent_prefix_hash = hashPrefixTag(trimmed);
    }

    if (findExactPrefixField(root_obj, extra_obj, metadata_obj, "require_exact_prefix_tokens")) |v| {
        if (v != .integer or v.integer < 1) return error.InvalidRequireExactPrefixTokens;
        out.require_exact_prefix_tokens = @intCast(v.integer);
        out.require_exact_prefix = true;
    }

    return out;
}

/// Formats a concise diagnostic message describing an exact-prefix contract miss.
pub fn formatPrefixMissMessage(buf: []u8, info: PrefixMissInfo) []const u8 {
    if (info.parent_not_found) {
        const msg = "Exact prefix cache miss: parent_prefix_id not found in prefix cache";
        return std.fmt.bufPrint(buf, "{s}", .{msg}) catch msg;
    }
    if (info.exact_resume_unavailable) {
        return std.fmt.bufPrint(
            buf,
            "Exact prefix cache miss: exact resume unavailable (matched {d} of {d} required tokens, prompt_tokens={d})",
            .{ info.matched_tokens, info.required_tokens, info.prompt_tokens },
        ) catch "Exact prefix cache miss: exact resume unavailable";
    }
    return std.fmt.bufPrint(
        buf,
        "Exact prefix cache miss: matched {d} of {d} required tokens (prompt_tokens={d})",
        .{ info.matched_tokens, info.required_tokens, info.prompt_tokens },
    ) catch "Exact prefix cache miss";
}

pub const KvCodecMode = enum(i32) {
    off = 0,
    cpu = 1,
    gpu = 2,

    pub fn asStr(self: KvCodecMode) []const u8 {
        return switch (self) {
            .off => "off",
            .cpu => "cpu",
            .gpu => "gpu",
        };
    }
};

pub fn parseKvCodecMode(raw: []const u8) ?KvCodecMode {
    const t = std.mem.trim(u8, raw, ENV_TRIM_CHARS);
    if (t.len == 0) return null;
    if (std.ascii.eqlIgnoreCase(t, "off") or
        std.mem.eql(u8, t, "0") or
        std.ascii.eqlIgnoreCase(t, "false"))
    {
        return .off;
    }
    if (std.ascii.eqlIgnoreCase(t, "cpu") or std.mem.eql(u8, t, "1")) {
        return .cpu;
    }
    if (std.ascii.eqlIgnoreCase(t, "gpu") or std.mem.eql(u8, t, "2")) {
        return .gpu;
    }
    return null;
}

pub const AsyncGrammarMode = enum(u8) {
    off = 0,
    auto = 1,
    on = 2,

    pub fn asStr(self: AsyncGrammarMode) []const u8 {
        return switch (self) {
            .off => "off",
            .auto => "auto",
            .on => "on",
        };
    }
};

pub fn parseAsyncGrammarMode(raw: []const u8) ?AsyncGrammarMode {
    const t = std.mem.trim(u8, raw, ENV_TRIM_CHARS);
    if (t.len == 0) return null;
    if (std.ascii.eqlIgnoreCase(t, "off") or
        std.mem.eql(u8, t, "0") or
        std.ascii.eqlIgnoreCase(t, "false"))
    {
        return .off;
    }
    if (std.ascii.eqlIgnoreCase(t, "auto")) {
        return .auto;
    }
    if (std.ascii.eqlIgnoreCase(t, "on") or
        std.mem.eql(u8, t, "1") or
        std.ascii.eqlIgnoreCase(t, "true"))
    {
        return .on;
    }
    return null;
}

// =============================================================================
// Unit Tests
// =============================================================================

test "canonical default constants" {
    try std.testing.expectEqual(@as(usize, 2048), DEFAULT_PREFILL_CHUNK);
    try std.testing.expectEqualStrings("127.0.0.1", DEFAULT_HOST);
    try std.testing.expectEqual(@as(u16, 8080), DEFAULT_PORT);
    try std.testing.expectEqualStrings("full-vmm", DEFAULT_KV_MODE);
    try std.testing.expectEqual(@as(usize, 256), DEFAULT_MAX_QUEUE_DEPTH);

    var help_buf = std.ArrayList(u8).init(std.testing.allocator);
    defer help_buf.deinit();
    try writeCanonicalFlagsHelp(help_buf.writer());
    try std.testing.expect(std.mem.indexOf(u8, help_buf.items, "--prefill-chunk") != null);
    try std.testing.expect(std.mem.indexOf(u8, help_buf.items, "--lib-path") != null);
    try std.testing.expect(std.mem.indexOf(u8, help_buf.items, "--cuda-lib") != null);
    try std.testing.expect(std.mem.indexOf(u8, help_buf.items, "--vmm-kv") != null);
    try std.testing.expect(std.mem.indexOf(u8, help_buf.items, "--kv-mode") != null);
}

test "bearerAuthOk constant-time verification and edge cases" {
    const key_short = "sk-test-123";
    const key_exact_32 = "0123456789abcdef0123456789abcdef";
    const key_long = "neutr-secret-key-spanning-multiple-32-byte-timing-safe-blocks-end";

    // Valid keys across short, 32-byte exact, and multi-block lengths
    try std.testing.expect(bearerAuthOk("Bearer sk-test-123", key_short));
    try std.testing.expect(bearerAuthOk("Bearer   sk-test-123 \t\r", key_short));
    try std.testing.expect(bearerAuthOk("Bearer " ++ key_exact_32, key_exact_32));
    try std.testing.expect(bearerAuthOk("Bearer " ++ key_long, key_long));

    // Wrong key (same length and different length, first byte and last byte)
    try std.testing.expect(!bearerAuthOk("Bearer sk-test-124", key_short));
    try std.testing.expect(!bearerAuthOk("Bearer Xk-test-123", key_short));
    try std.testing.expect(!bearerAuthOk("Bearer sk-test-12", key_short));
    try std.testing.expect(!bearerAuthOk("Bearer sk-test-1234", key_short));
    try std.testing.expect(!bearerAuthOk("Bearer neutr-secret-key-spanning-multiple-32-byte-timing-safe-blocks-enX", key_long));

    // Missing prefix / wrong scheme / null header
    try std.testing.expect(!bearerAuthOk(null, key_short));
    try std.testing.expect(!bearerAuthOk("sk-test-123", key_short));
    try std.testing.expect(!bearerAuthOk("Basic sk-test-123", key_short));
    try std.testing.expect(!bearerAuthOk("bearer sk-test-123", key_short));
    try std.testing.expect(!bearerAuthOk("Bearer ", key_short));
    try std.testing.expect(!bearerAuthOk("Bearer    ", key_short));

    // Empty expected key must fail closed
    try std.testing.expect(!bearerAuthOk("Bearer sk-test-123", ""));
    try std.testing.expect(!bearerAuthOk("Bearer ", ""));
    try std.testing.expect(!bearerAuthOk(null, ""));

    // Direct constantTimeEql coverage across block boundaries
    try std.testing.expect(constantTimeEql("", ""));
    try std.testing.expect(constantTimeEql(key_exact_32, key_exact_32));
    try std.testing.expect(!constantTimeEql(key_exact_32, "0123456789abcdef0123456789abcde0"));
    try std.testing.expect(!constantTimeEql("abc", "abcd"));

    // Multi-key helper
    try std.testing.expect(bearerAuthAnyOk(null, &.{}));
    try std.testing.expect(bearerAuthAnyOk("Bearer k2", &.{ "k1", "k2" }));
    try std.testing.expect(!bearerAuthAnyOk("Bearer k3", &.{ "k1", "k2" }));
    try std.testing.expect(!bearerAuthAnyOk("Bearer ", &.{""}));
}

test "parseContentLength handles casing, absence, duplicates, whitespace before colon, and malformed values" {
    try std.testing.expectEqual(@as(?usize, null), try parseContentLength("Host: localhost\r\nAccept: */*\r\n"));
    try std.testing.expectEqual(@as(?usize, 0), try parseContentLength("Content-Length: 0\r\n"));
    try std.testing.expectEqual(@as(?usize, 1234), try parseContentLength("Host: a\r\ncontent-length:   1234 \r\n"));

    try std.testing.expectError(error.InvalidContentLength, parseContentLength("Content-Length: \r\n"));
    try std.testing.expectError(error.InvalidContentLength, parseContentLength("Content-Length: -5\r\n"));
    try std.testing.expectError(error.InvalidContentLength, parseContentLength("Content-Length: +5\r\n"));
    try std.testing.expectError(error.InvalidContentLength, parseContentLength("Content-Length: 12abc\r\n"));
    try std.testing.expectError(error.InvalidContentLength, parseContentLength("Content-Length : 42\r\n"));
    try std.testing.expectError(error.InvalidContentLength, parseContentLength(" Content-Length: 42\r\n"));
    try std.testing.expectError(error.ConflictingContentLength, parseContentLength("Content-Length: 42\r\nContent-Length: 42\r\n"));
    try std.testing.expectError(error.ConflictingContentLength, parseContentLength("Content-Length: 10\r\nContent-Length: 20\r\n"));
    try std.testing.expectEqualStrings("Bad Gateway", statusText(502));
}

test "isKeepAlive follows HTTP/1.1 and HTTP/1.0 semantics" {
    try std.testing.expect(isKeepAlive("HTTP/1.1", null));
    try std.testing.expect(isKeepAlive("HTTP/1.1", "keep-alive"));
    try std.testing.expect(!isKeepAlive("HTTP/1.1", "close"));
    try std.testing.expect(!isKeepAlive("HTTP/1.1", "Upgrade, Close"));

    try std.testing.expect(!isKeepAlive("HTTP/1.0", null));
    try std.testing.expect(isKeepAlive("HTTP/1.0", "Keep-Alive"));
    try std.testing.expect(!isKeepAlive("HTTP/1.0", "close"));
}

test "writeJsonResponse and writeErrorJson escape quotes, backslashes, and control chars" {
    const alloc = std.testing.allocator;
    var out = std.ArrayList(u8).init(alloc);
    defer out.deinit();

    const nasty_msg = "bad \"quote\" \\ path\nline2\r\t\x00\x08\x1f";
    try writeErrorJson(alloc, out.writer(), 400, nasty_msg, "invalid_request_error", "bad_\"code\"\\\n", true);

    try std.testing.expect(std.mem.startsWith(u8, out.items, "HTTP/1.1 400 Bad Request\r\n"));
    try std.testing.expect(std.mem.indexOf(u8, out.items, "Connection: keep-alive\r\n") != null);

    const sep = std.mem.indexOf(u8, out.items, "\r\n\r\n") orelse return error.TestUnexpectedResult;
    const body = out.items[sep + 4 ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, body, .{});
    defer parsed.deinit();
    const err_obj = parsed.value.object.get("error").?.object;
    try std.testing.expectEqualStrings(nasty_msg, err_obj.get("message").?.string);
    try std.testing.expectEqualStrings("invalid_request_error", err_obj.get("type").?.string);
    try std.testing.expectEqualStrings("bad_\"code\"\\\n", err_obj.get("code").?.string);

    // Numeric code fallback when code == null
    var out2 = std.ArrayList(u8).init(alloc);
    defer out2.deinit();
    try writeErrorJson(alloc, out2.writer(), 401, "unauthorized", "authentication_error", null, false);
    const sep2 = std.mem.indexOf(u8, out2.items, "\r\n\r\n") orelse return error.TestUnexpectedResult;
    const p2 = try std.json.parseFromSlice(std.json.Value, alloc, out2.items[sep2 + 4 ..], .{});
    defer p2.deinit();
    try std.testing.expectEqual(@as(i64, 401), p2.value.object.get("error").?.object.get("code").?.integer);
    try std.testing.expect(std.mem.indexOf(u8, out2.items, "Connection: close\r\n") != null);

    // extra_headers without trailing CRLF is normalized safely
    var out3 = std.ArrayList(u8).init(alloc);
    defer out3.deinit();
    try writeJsonResponse(out3.writer(), 200, "{}", false, "X-Test: 1");
    try std.testing.expect(std.mem.indexOf(u8, out3.items, "X-Test: 1\r\n\r\n{}") != null);
}

test "SSE formatting handles headers, single-line, multi-line, empty, and DONE" {
    var buf = std.ArrayList(u8).init(std.testing.allocator);
    defer buf.deinit();
    const w = buf.writer();

    try writeSseHeaders(w, "X-NeuTR-Mode: lossless");
    try writeSseData(w, "{\"delta\":\"hi\"}");
    try writeSseData(w, "line1\r\nline2");
    try writeSseData(w, "");
    try writeSseDone(w);

    try std.testing.expect(std.mem.startsWith(u8, buf.items, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n"));
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "X-NeuTR-Mode: lossless\r\n\r\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "data: {\"delta\":\"hi\"}\n\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "data: line1\ndata: line2\n\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "data: \n\n") != null);
    try std.testing.expect(std.mem.endsWith(u8, buf.items, "data: [DONE]\n\n"));
}

test "writeHealthJson canonical schema and fail-closed unsafe_excess_total" {
    const alloc = std.testing.allocator;
    var buf = std.ArrayList(u8).init(alloc);
    defer buf.deinit();

    try writeHealthJson(buf.writer(), .{
        .status_ok = true,
        .model = "qwen3.8-flash-next-neutr",
        .arch = "qwen4_moe",
        .unsafe_excess_total = 0.0,
        .kv_mode = "full-vmm",
        .vmm_kv = true,
        .max_context = 65536,
        .prefill_chunk = DEFAULT_PREFILL_CHUNK,
        .max_slots = 8,
        .active_slots = 2,
    });

    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, buf.items, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try std.testing.expectEqualStrings("ok", obj.get("status").?.string);
    try std.testing.expectEqualStrings("qwen3.8-flash-next-neutr", obj.get("model").?.string);
    try std.testing.expectEqualStrings("qwen4_moe", obj.get("arch").?.string);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), obj.get("unsafe_excess_total").?.float, 1e-9);
    try std.testing.expectEqualStrings("full-vmm", obj.get("kv_mode").?.string);
    try std.testing.expect(obj.get("vmm_kv").?.bool);
    try std.testing.expectEqual(@as(i64, 65536), obj.get("max_context").?.integer);
    try std.testing.expectEqual(@as(i64, 2048), obj.get("prefill_chunk").?.integer);
    try std.testing.expectEqual(@as(i64, 8), obj.get("max_slots").?.integer);
    try std.testing.expectEqual(@as(i64, 2), obj.get("active_slots").?.integer);

    // Non-zero unsafe_excess_total degrades status
    buf.clearRetainingCapacity();
    try writeHealthJson(buf.writer(), .{
        .status_ok = true,
        .model = "test-model",
        .unsafe_excess_total = 0.25,
    });
    const p2 = try std.json.parseFromSlice(std.json.Value, alloc, buf.items, .{});
    defer p2.deinit();
    try std.testing.expectEqualStrings("degraded", p2.value.object.get("status").?.string);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), p2.value.object.get("unsafe_excess_total").?.float, 1e-9);

    // Non-finite unsafe_excess_total stays valid JSON (0.0) and degrades status
    buf.clearRetainingCapacity();
    try writeHealthJson(buf.writer(), .{
        .status_ok = true,
        .model = "test-model",
        .unsafe_excess_total = std.math.nan(f64),
    });
    const p3 = try std.json.parseFromSlice(std.json.Value, alloc, buf.items, .{});
    defer p3.deinit();
    try std.testing.expectEqualStrings("degraded", p3.value.object.get("status").?.string);
}

test "parseCommonFlag covers canonical flags, legacy --cuda-lib warning, and validation" {
    const argv = [_][]const u8{
        "--host",
        "0.0.0.0",
        "--port",
        "8085",
        "--cuda-lib",
        "/opt/legacy/libstrata_qwen4_cuda.so",
        "--prefill-chunk",
        "1024",
        "--vmm-kv",
        "--kv-mode",
        "full-vmm",
        "--max-context",
        "131072",
        "--max-slots",
        "16",
        "--unknown-flag",
    };

    var flags: CommonFlags = .{};
    var saw_cuda_lib_warning = false;
    var saw_unknown = false;
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const res = try parseCommonFlag(&argv, &i, &flags);
        if (res.warning) |w| {
            try std.testing.expectEqualStrings(LEGACY_CUDA_LIB_WARNING, w);
            saw_cuda_lib_warning = true;
        }
        if (!res.consumed) {
            saw_unknown = true;
        }
    }

    try std.testing.expect(saw_cuda_lib_warning);
    try std.testing.expect(saw_unknown);
    try std.testing.expect(flags.used_legacy_cuda_lib_alias);
    try std.testing.expectEqualStrings("0.0.0.0", flags.host);
    try std.testing.expectEqual(@as(u16, 8085), flags.port);
    try std.testing.expectEqualStrings("/opt/legacy/libstrata_qwen4_cuda.so", flags.lib_path);
    try std.testing.expectEqual(@as(usize, 1024), flags.prefill_chunk);
    try std.testing.expect(flags.prefill_chunk_set);
    try std.testing.expectEqual(@as(?bool, true), flags.vmm_kv);
    try std.testing.expectEqualStrings("full-vmm", flags.kv_mode);
    try std.testing.expect(!flags.kv_mode_auto);
    try std.testing.expectEqual(@as(i32, 131072), flags.max_context);
    try std.testing.expect(!flags.max_context_auto);
    try std.testing.expectEqual(@as(usize, 16), flags.max_slots);
    try std.testing.expect(flags.max_slots_set);

    // Canonical --lib-path overrides legacy --cuda-lib regardless of order
    const override_argv = [_][]const u8{
        "--lib-path",
        "/opt/new/libstrata_qwen38_cuda.so",
        "--cuda-lib",
        "/opt/old/libstrata_qwen4_cuda.so",
        "--no-vmm-kv",
        "--kv-mode",
        "auto",
        "--max-context",
        "auto",
    };
    var flags2: CommonFlags = .{};
    i = 0;
    while (i < override_argv.len) : (i += 1) {
        _ = try parseCommonFlag(&override_argv, &i, &flags2);
    }
    try std.testing.expectEqualStrings("/opt/new/libstrata_qwen38_cuda.so", flags2.lib_path);
    try std.testing.expect(flags2.used_legacy_cuda_lib_alias);
    try std.testing.expectEqual(@as(?bool, false), flags2.vmm_kv);
    try std.testing.expect(flags2.kv_mode_auto);
    try std.testing.expect(flags2.max_context_auto);

    // Invalid value checks
    var bad_flags: CommonFlags = .{};
    var bi: usize = 0;
    try std.testing.expectError(error.InvalidPort, parseCommonFlag(&.{ "--port", "0" }, &bi, &bad_flags));
    bi = 0;
    try std.testing.expectError(error.InvalidPrefillChunk, parseCommonFlag(&.{ "--prefill-chunk", "0" }, &bi, &bad_flags));
    bi = 0;
    try std.testing.expectError(error.InvalidKvMode, parseCommonFlag(&.{ "--kv-mode", "bogus" }, &bi, &bad_flags));
    bi = 0;
    try std.testing.expectError(error.InvalidMaxContext, parseCommonFlag(&.{ "--max-context", "0" }, &bi, &bad_flags));
    bi = 0;
    try std.testing.expectError(error.InvalidMaxSlots, parseCommonFlag(&.{ "--max-slots", "65" }, &bi, &bad_flags));
    bi = 0;
    try std.testing.expectError(error.MissingArgumentValue, parseCommonFlag(&.{"--lib-path"}, &bi, &bad_flags));
}

test "findHeaderValue, readBoundedBody, writeSseEvent, and writeSseComment" {
    const alloc = std.testing.allocator;
    const hdrs = "Host: localhost\r\nAuthorization:   Bearer abc  \r\nX-Api-Key: k123\r\nX-Bad : nope\r\n";
    try std.testing.expectEqualStrings("Bearer abc", findHeaderValue(hdrs, "authorization").?);
    try std.testing.expectEqualStrings("k123", findHeaderValue(hdrs, "X-API-KEY").?);
    try std.testing.expectEqual(@as(?[]const u8, null), findHeaderValue(hdrs, "x-bad"));
    try std.testing.expectEqual(@as(?[]const u8, null), findHeaderValue(hdrs, "x-missing"));

    var fbs = std.io.fixedBufferStream("world");
    var resp_buf = std.ArrayList(u8).init(alloc);
    defer resp_buf.deinit();
    const body = try readBoundedBody(alloc, fbs.reader(), resp_buf.writer(), 10, true, "hello", 64);
    defer alloc.free(body);
    try std.testing.expectEqualStrings("helloworld", body);
    try std.testing.expectEqualStrings("HTTP/1.1 100 Continue\r\n\r\n", resp_buf.items);

    try std.testing.expectError(error.BodyTooLarge, readBoundedBody(alloc, fbs.reader(), resp_buf.writer(), 65, false, "", 64));

    var sse = std.ArrayList(u8).init(alloc);
    defer sse.deinit();
    try writeSseComment(sse.writer(), "ping");
    try writeSseEvent(sse.writer(), "error", "{\"type\":\"error\"}");
    try std.testing.expectEqualStrings(": ping\n\nevent: error\ndata: {\"type\":\"error\"}\n\n", sse.items);
}

test "env helpers handle trimming, bool/int/float parsing, finiteness, and truthy flags" {
    // trimEnvSlice
    try std.testing.expectEqual(@as(?[]const u8, null), trimEnvSlice(null));
    try std.testing.expectEqual(@as(?[]const u8, null), trimEnvSlice(""));
    try std.testing.expectEqual(@as(?[]const u8, null), trimEnvSlice(" \t\r\n\x0b\x0c "));
    try std.testing.expectEqualStrings("hello world", trimEnvSlice("  hello world\t\n").?);

    // parseEnvBool
    inline for (.{ null, "", "   \t\n\r\x0b\x0c  ", "2", "-1", "maybe", "y", "n", "true1", "0x1" }) |raw| {
        try std.testing.expectEqual(false, parseEnvBool(raw, false));
        try std.testing.expectEqual(true, parseEnvBool(raw, true));
    }
    inline for (.{ "1", "true", "TRUE", "True", "on", "ON", "On", "yes", "YES", "Yes", "  true\t", "\n1\r", "\x0bYES\x0c" }) |raw| {
        try std.testing.expectEqual(true, parseEnvBool(raw, false));
        try std.testing.expectEqual(true, parseEnvBool(raw, true));
    }
    inline for (.{ "0", "false", "FALSE", "False", "off", "OFF", "Off", "no", "NO", "No", "  0\t", "\nfalse\r", "\x0bOff\x0c" }) |raw| {
        try std.testing.expectEqual(false, parseEnvBool(raw, true));
        try std.testing.expectEqual(false, parseEnvBool(raw, false));
    }

    // parseEnvI32
    try std.testing.expectEqual(@as(i32, 42), parseEnvI32(null, 42));
    try std.testing.expectEqual(@as(i32, 42), parseEnvI32("", 42));
    try std.testing.expectEqual(@as(i32, 42), parseEnvI32(" \t\n ", 42));
    try std.testing.expectEqual(@as(i32, 0), parseEnvI32("0", 7));
    try std.testing.expectEqual(@as(i32, -123), parseEnvI32("  -123\t\n", 7));
    try std.testing.expectEqual(@as(i32, 2147483647), parseEnvI32("2147483647", 7));
    try std.testing.expectEqual(@as(i32, -2147483648), parseEnvI32("-2147483648", 7));
    inline for (.{ "2147483648", "-2147483649", "12.5", "12abc", "abc", "0x10" }) |bad| {
        try std.testing.expectEqual(@as(i32, -9), parseEnvI32(bad, -9));
    }

    // parseEnvF32
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), parseEnvF32(null, 1.25), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), parseEnvF32("   ", 1.25), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -2.5), parseEnvF32("  -2.5\t\n", 1.25), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0015), parseEnvF32("1.5e-3", 1.25), 1e-6);
    inline for (.{ "nan", "NaN", "inf", "-inf", "infinity", "1e50", "-1e50", "abc", "1.2x" }) |bad| {
        try std.testing.expectApproxEqAbs(@as(f32, 3.75), parseEnvF32(bad, 3.75), 1e-6);
    }

    // isEnvFlagTruthy
    inline for (.{ null, "", "  \t\r\n", "0", "false", "FALSE", "off", "Off", "no", "NO", "  off\t" }) |raw| {
        try std.testing.expect(!isEnvFlagTruthy(raw));
    }
    inline for (.{ "1", "true", "on", "yes", "2", "fast", "  1\n" }) |raw| {
        try std.testing.expect(isEnvFlagTruthy(raw));
    }

    // Unset smoke checks on live env wrappers (works with and without linkLibC)
    const missing = "STRATA_TEST_DEFINITELY_UNSET_ENV_VAR_XYZ";
    try std.testing.expectEqual(@as(?[]const u8, null), envStr(missing));
    try std.testing.expectEqual(false, envBool(missing, false));
    try std.testing.expectEqual(true, envBool(missing, true));
    try std.testing.expectEqual(@as(i32, 99), envI32(missing, 99));
    try std.testing.expectApproxEqAbs(@as(f32, 4.5), envF32(missing, 4.5), 1e-6);
    try std.testing.expectEqual(false, envFlagTruthy(missing));
}

test "v16.0 writeSseData and writeSseDataBuffered emit single writeAll syscall per SSE frame" {
    const alloc = std.testing.allocator;
    const CountingWriter = struct {
        out: std.ArrayList(u8),
        write_calls: usize = 0,

        const Self = @This();
        const Writer = std.io.GenericWriter(*Self, std.mem.Allocator.Error, writeFn);

        fn writeFn(self: *Self, bytes: []const u8) std.mem.Allocator.Error!usize {
            self.write_calls += 1;
            try self.out.appendSlice(bytes);
            return bytes.len;
        }

        fn writer(self: *Self) Writer {
            return .{ .context = self };
        }
    };

    var cw = CountingWriter{ .out = std.ArrayList(u8).init(alloc) };
    defer cw.out.deinit();

    // 1. Single-line JSON payload -> exactly 1 writeAll call
    try writeSseData(cw.writer(), "{\"delta\":\"hello world\"}");
    try std.testing.expectEqual(@as(usize, 1), cw.write_calls);
    try std.testing.expectEqualStrings("data: {\"delta\":\"hello world\"}\n\n", cw.out.items);

    // 2. Multi-line CRLF payload -> still exactly 1 writeAll call
    cw.out.clearRetainingCapacity();
    cw.write_calls = 0;
    try writeSseData(cw.writer(), "line1\r\nline2\r\n");
    try std.testing.expectEqual(@as(usize, 1), cw.write_calls);
    try std.testing.expectEqualStrings("data: line1\ndata: line2\ndata: \n\n", cw.out.items);

    // 3. Headers, event, comment -> 1 writeAll call each
    cw.out.clearRetainingCapacity();
    cw.write_calls = 0;
    try writeSseHeaders(cw.writer(), "X-Test: 1");
    try std.testing.expectEqual(@as(usize, 1), cw.write_calls);
    try std.testing.expect(std.mem.endsWith(u8, cw.out.items, "X-Test: 1\r\n\r\n"));

    cw.out.clearRetainingCapacity();
    cw.write_calls = 0;
    try writeSseComment(cw.writer(), "ping");
    try std.testing.expectEqual(@as(usize, 1), cw.write_calls);
    try std.testing.expectEqualStrings(": ping\n\n", cw.out.items);

    cw.out.clearRetainingCapacity();
    cw.write_calls = 0;
    try writeSseEvent(cw.writer(), "ping", "{\"type\":\"ping\"}");
    try std.testing.expectEqual(@as(usize, 1), cw.write_calls);
    try std.testing.expectEqualStrings("event: ping\ndata: {\"type\":\"ping\"}\n\n", cw.out.items);

    // 4. Large > 8 KiB payload via writeSseDataBuffered -> still exactly 1 writeAll call!
    var scratch = std.ArrayList(u8).init(alloc);
    defer scratch.deinit();
    const big = try alloc.alloc(u8, 12000);
    defer alloc.free(big);
    @memset(big, 'x');
    cw.out.clearRetainingCapacity();
    cw.write_calls = 0;
    try writeSseDataBuffered(cw.writer(), big, &scratch);
    try std.testing.expectEqual(@as(usize, 1), cw.write_calls);
    try std.testing.expectEqual(@as(usize, 6 + big.len + 2), cw.out.items.len);
    try std.testing.expect(std.mem.startsWith(u8, cw.out.items, "data: xxxx"));
    try std.testing.expect(std.mem.endsWith(u8, cw.out.items, "xxxx\n\n"));
}

test "parseExactPrefixOpts handles top-level, extra_body, metadata precedence and strict validation" {
    const alloc = std.testing.allocator;

    // 1. Default empty object -> not enforced
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "{}", .{});
        defer p.deinit();
        const opts = try parseExactPrefixOpts(p.value.object, null, null);
        try std.testing.expect(!opts.require_exact_prefix);
        try std.testing.expect(!opts.isEnforced());
        try std.testing.expectEqual(@as(?[]const u8, null), opts.parent_prefix_id);
        try std.testing.expectEqual(@as(u64, 0), opts.parent_prefix_hash);
        try std.testing.expectEqual(@as(?usize, null), opts.require_exact_prefix_tokens);
    }

    // 2. Top-level overrides extra_obj and metadata_obj; require_exact_prefix_tokens implies require_exact_prefix
    {
        var root_p = try std.json.parseFromSlice(
            std.json.Value,
            alloc,
            "{\"parent_prefix_id\":\" root-parent \",\"require_exact_prefix\":null}",
            .{},
        );
        defer root_p.deinit();
        var extra_p = try std.json.parseFromSlice(
            std.json.Value,
            alloc,
            "{\"parent_prefix_id\":\"extra-parent\",\"require_exact_prefix_tokens\":2048}",
            .{},
        );
        defer extra_p.deinit();
        var meta_p = try std.json.parseFromSlice(
            std.json.Value,
            alloc,
            "{\"parent_prefix_id\":\"meta-parent\",\"require_exact_prefix\":false,\"require_exact_prefix_tokens\":512}",
            .{},
        );
        defer meta_p.deinit();

        const opts = try parseExactPrefixOpts(root_p.value.object, extra_p.value.object, meta_p.value.object);
        try std.testing.expect(opts.require_exact_prefix);
        try std.testing.expect(opts.isEnforced());
        try std.testing.expectEqualStrings("root-parent", opts.parent_prefix_id.?);
        try std.testing.expectEqual(hashPrefixTag("root-parent"), opts.parent_prefix_hash);
        try std.testing.expect(opts.parent_prefix_hash != 0);
        try std.testing.expectEqual(@as(?usize, 2048), opts.require_exact_prefix_tokens);
    }

    // 3. Fallback all the way to metadata_obj
    {
        var root_p = try std.json.parseFromSlice(std.json.Value, alloc, "{}", .{});
        defer root_p.deinit();
        var meta_p = try std.json.parseFromSlice(
            std.json.Value,
            alloc,
            "{\"require_exact_prefix\":true,\"parent_prefix_id\":\"sess-42\"}",
            .{},
        );
        defer meta_p.deinit();

        const opts = try parseExactPrefixOpts(root_p.value.object, null, meta_p.value.object);
        try std.testing.expect(opts.require_exact_prefix);
        try std.testing.expect(opts.isEnforced());
        try std.testing.expectEqualStrings("sess-42", opts.parent_prefix_id.?);
        try std.testing.expectEqual(hashPrefixTag(" sess-42 "), opts.parent_prefix_hash);
        try std.testing.expectEqual(@as(?usize, null), opts.require_exact_prefix_tokens);
    }

    // 4. hashPrefixTag invariants
    try std.testing.expectEqual(@as(u64, 0), hashPrefixTag(""));
    try std.testing.expectEqual(@as(u64, 0), hashPrefixTag("  \t\r\n "));
    try std.testing.expect(hashPrefixTag("sess-42") != 0);
    try std.testing.expectEqual(hashPrefixTag("sess-42"), hashPrefixTag(" sess-42 "));
    try std.testing.expect(hashPrefixTag("sess-42") != hashPrefixTag("sess-43"));

    // 5. Strict validation rejects invalid types and bounds
    inline for (.{
        "{\"require_exact_prefix\":\"true\"}",
        "{\"require_exact_prefix\":1}",
        "{\"require_exact_prefix\":[]}",
    }) |bad_req| {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, bad_req, .{});
        defer p.deinit();
        try std.testing.expectError(error.InvalidRequireExactPrefix, parseExactPrefixOpts(p.value.object, null, null));
    }

    inline for (.{
        "{\"parent_prefix_id\":\"\"}",
        "{\"parent_prefix_id\":\"   \\t\\n\"}",
        "{\"parent_prefix_id\":123}",
        "{\"parent_prefix_id\":true}",
    }) |bad_parent| {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, bad_parent, .{});
        defer p.deinit();
        try std.testing.expectError(error.InvalidParentPrefixId, parseExactPrefixOpts(p.value.object, null, null));
    }

    // Over-length parent_prefix_id (> 256 bytes) rejected
    {
        var long_json = std.ArrayList(u8).init(alloc);
        defer long_json.deinit();
        try long_json.appendSlice("{\"parent_prefix_id\":\"");
        try long_json.appendNTimes('a', MAX_PARENT_PREFIX_ID_LEN + 1);
        try long_json.appendSlice("\"}");
        var p = try std.json.parseFromSlice(std.json.Value, alloc, long_json.items, .{});
        defer p.deinit();
        try std.testing.expectError(error.InvalidParentPrefixId, parseExactPrefixOpts(p.value.object, null, null));
    }

    // Exact 256-byte parent_prefix_id accepted
    {
        var max_json = std.ArrayList(u8).init(alloc);
        defer max_json.deinit();
        try max_json.appendSlice("{\"parent_prefix_id\":\"");
        try max_json.appendNTimes('a', MAX_PARENT_PREFIX_ID_LEN);
        try max_json.appendSlice("\"}");
        var p = try std.json.parseFromSlice(std.json.Value, alloc, max_json.items, .{});
        defer p.deinit();
        const opts = try parseExactPrefixOpts(p.value.object, null, null);
        try std.testing.expectEqual(@as(usize, MAX_PARENT_PREFIX_ID_LEN), opts.parent_prefix_id.?.len);
        try std.testing.expect(opts.parent_prefix_hash != 0);
    }

    inline for (.{
        "{\"require_exact_prefix_tokens\":0}",
        "{\"require_exact_prefix_tokens\":-1}",
        "{\"require_exact_prefix_tokens\":12.5}",
        "{\"require_exact_prefix_tokens\":\"64\"}",
        "{\"require_exact_prefix_tokens\":true}",
    }) |bad_toks| {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, bad_toks, .{});
        defer p.deinit();
        try std.testing.expectError(error.InvalidRequireExactPrefixTokens, parseExactPrefixOpts(p.value.object, null, null));
    }
}

test "formatPrefixMissMessage formats token mismatch, missing parent, and unavailable resume" {
    var buf: [256]u8 = undefined;

    const m1 = formatPrefixMissMessage(&buf, .{
        .matched_tokens = 1024,
        .required_tokens = 4096,
        .prompt_tokens = 4200,
    });
    try std.testing.expectEqualStrings(
        "Exact prefix cache miss: matched 1024 of 4096 required tokens (prompt_tokens=4200)",
        m1,
    );

    const m2 = formatPrefixMissMessage(&buf, .{
        .parent_not_found = true,
        .prompt_tokens = 2048,
    });
    try std.testing.expectEqualStrings(
        "Exact prefix cache miss: parent_prefix_id not found in prefix cache",
        m2,
    );

    const m3 = formatPrefixMissMessage(&buf, .{
        .matched_tokens = 2048,
        .required_tokens = 2048,
        .prompt_tokens = 2048,
        .exact_resume_unavailable = true,
    });
    try std.testing.expectEqualStrings(
        "Exact prefix cache miss: exact resume unavailable (matched 2048 of 2048 required tokens, prompt_tokens=2048)",
        m3,
    );

    // Undersized buffer falls back safely without error
    var tiny: [8]u8 = undefined;
    try std.testing.expectEqualStrings("Exact prefix cache miss", formatPrefixMissMessage(&tiny, .{
        .matched_tokens = 1,
        .required_tokens = 2,
        .prompt_tokens = 3,
    }));
}

test "parseKvCodecMode and parseAsyncGrammarMode parse all canonical forms and reject invalid values" {
    inline for (.{ "off", "OFF", "0", "false", "False", "  off\t\n" }) |raw| {
        try std.testing.expectEqual(@as(?KvCodecMode, .off), parseKvCodecMode(raw));
    }
    inline for (.{ "cpu", "CPU", "1", "  cpu " }) |raw| {
        try std.testing.expectEqual(@as(?KvCodecMode, .cpu), parseKvCodecMode(raw));
    }
    inline for (.{ "gpu", "GPU", "2", "\tgpu\r\n" }) |raw| {
        try std.testing.expectEqual(@as(?KvCodecMode, .gpu), parseKvCodecMode(raw));
    }
    inline for (.{ "", "   ", "auto", "on", "true", "3", "-1", "lz4" }) |bad| {
        try std.testing.expectEqual(@as(?KvCodecMode, null), parseKvCodecMode(bad));
    }
    try std.testing.expectEqualStrings("off", KvCodecMode.off.asStr());
    try std.testing.expectEqualStrings("cpu", KvCodecMode.cpu.asStr());
    try std.testing.expectEqualStrings("gpu", KvCodecMode.gpu.asStr());

    inline for (.{ "off", "OFF", "0", "false", "FALSE", "  off\n" }) |raw| {
        try std.testing.expectEqual(@as(?AsyncGrammarMode, .off), parseAsyncGrammarMode(raw));
    }
    inline for (.{ "auto", "AUTO", "Auto", " auto " }) |raw| {
        try std.testing.expectEqual(@as(?AsyncGrammarMode, .auto), parseAsyncGrammarMode(raw));
    }
    inline for (.{ "on", "ON", "1", "true", "True", "\ton\r" }) |raw| {
        try std.testing.expectEqual(@as(?AsyncGrammarMode, .on), parseAsyncGrammarMode(raw));
    }
    inline for (.{ "", "   ", "cpu", "gpu", "2", "-1", "always" }) |bad| {
        try std.testing.expectEqual(@as(?AsyncGrammarMode, null), parseAsyncGrammarMode(bad));
    }
    try std.testing.expectEqualStrings("off", AsyncGrammarMode.off.asStr());
    try std.testing.expectEqualStrings("auto", AsyncGrammarMode.auto.asStr());
    try std.testing.expectEqualStrings("on", AsyncGrammarMode.on.asStr());
}
