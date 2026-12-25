// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// orbital_router_http.zig — HTTP Reverse-Proxy / Request Handler
//
// Wires `orbital_router.OrbitalRouter` into a runnable HTTP/1.1 reverse proxy
// and request handler with real TCP loopback upstreams. Enforces:
//   1. Hard :8085 lossless firewall -> HTTP 403 on `/v1/orbital/*` or any JSON
//      body containing `orbital_session_id` (top-level or `extra_body`).
//   2. Superluminal forwarding with `X-Neutr-Session-Epoch` and
//      `X-Neutr-Tier-Hash` headers injected upstream (and echoed on response).
//   3. Sticky owner routing + `X-Neutr-Fallback-Compressed: 1` when
//      `active_vit_hash` mismatches and `require_orb2_splice=false` (`409`
//      Conflict when `require_orb2_splice=true`).
//   4. `409 Conflict` on stale client epoch (`X-Neutr-Session-Epoch` or JSON
//      `orbital_session_epoch` < current lease epoch).
//   5. Automatic failover to a verified replica when the owner backend closes,
//      refuses connection, or returns `503 Service Unavailable` (with epoch
//      bump and retry against the promoted replica).
//
// Wired into `main.zig`'s comptime test suite (`zig build test`).
// =============================================================================

const std = @import("std");
const orbital_router = @import("orbital_router.zig");
const batch_affinity = @import("batch_affinity.zig");
const grammar_pda = @import("glimmer_grammar_pda.zig");
const http_common = @import("server_http_common.zig");
const json_util = @import("json_util.zig");

pub const MAX_HEADER_BYTES: usize = 64 * 1024;
pub const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
pub const DEFAULT_IO_TIMEOUT_SEC: i64 = 5;
pub const DEFAULT_MAX_HEADER_MS: i64 = 5_000;
pub const DEFAULT_MAX_BODY_MS: i64 = 30_000;
pub const DEFAULT_UNHEALTHY_COOLDOWN_MS: i64 = 5_000;
pub const MAX_FAILOVER_ATTEMPTS: usize = 4;

pub const BackendEndpoint = struct {
    worker_id: u32,
    address: std.net.Address,
};

pub const ParsedHeader = struct {
    name: []const u8,
    value: []const u8,
};

pub const HttpRequest = struct {
    method: []const u8,
    target: []const u8,
    path: []const u8,
    headers: []ParsedHeader,
    body: []const u8,
    raw_buf: []u8,

    pub fn deinit(self: *HttpRequest, allocator: std.mem.Allocator) void {
        allocator.free(self.headers);
        allocator.free(self.raw_buf);
    }

    pub fn getHeader(self: *const HttpRequest, name: []const u8) ?[]const u8 {
        for (self.headers) |h| {
            if (std.ascii.eqlIgnoreCase(h.name, name)) return h.value;
        }
        return null;
    }
};

pub const HttpResponse = struct {
    status: u16,
    reason: []const u8,
    headers: []ParsedHeader,
    body: []const u8,
    content_length_hdr: ?usize = null,
    raw_buf: []u8,

    pub fn deinit(self: *HttpResponse, allocator: std.mem.Allocator) void {
        allocator.free(self.headers);
        allocator.free(self.raw_buf);
    }

    pub fn getHeader(self: *const HttpResponse, name: []const u8) ?[]const u8 {
        for (self.headers) |h| {
            if (std.ascii.eqlIgnoreCase(h.name, name)) return h.value;
        }
        return null;
    }
};

pub const ProxyConfig = struct {
    tier: orbital_router.Tier,
    expected_tier_commit_hash: u64 = 0,
    io_timeout_sec: i64 = DEFAULT_IO_TIMEOUT_SEC,
    max_header_ms: i64 = DEFAULT_MAX_HEADER_MS,
    max_body_ms: i64 = DEFAULT_MAX_BODY_MS,
    unhealthy_cooldown_ms: i64 = DEFAULT_UNHEALTHY_COOLDOWN_MS,
    valid_keys: []const []const u8 = &.{},
    admin_keys: []const []const u8 = &.{},
};

pub const ExtractedMeta = struct {
    allocator: ?std.mem.Allocator = null,
    owned_canon_path: ?[]u8 = null,
    canon_path: []const u8 = "",
    is_orbital_path: bool = false,
    has_path_evasion: bool = false,
    has_orbital_session_field: bool = false,
    json_depth_exceeded: bool = false,
    session_id_mismatch: bool = false,
    invalid_epoch: bool = false,
    orbital_session_id: ?[]const u8 = null,
    active_vit_hash: u64 = 0,
    require_orb2_splice: bool = false,
    client_epoch: ?u64 = null,
    domain_sig: u64 = 0,
    team_hash: u64 = 0,
    parsed_json: ?std.json.Parsed(std.json.Value) = null,

    pub fn deinit(self: *ExtractedMeta) void {
        if (self.parsed_json) |*p| p.deinit();
        if (self.owned_canon_path) |p| {
            if (self.allocator) |a| a.free(p);
        }
    }
};

fn isHttpTokenChar(c: u8) bool {
    if (std.ascii.isAlphanumeric(c)) return true;
    return switch (c) {
        '!', '#', '$', '%', '&', '\'', '*', '+', '-', '.', '^', '_', '`', '|', '~' => true,
        else => false,
    };
}

fn isValidHttpToken(s: []const u8) bool {
    if (s.len == 0) return false;
    for (s) |c| {
        if (!isHttpTokenChar(c)) return false;
    }
    return true;
}

fn hasForbiddenControlChar(s: []const u8) bool {
    for (s) |c| {
        if (c == '\r' or c == '\n' or c == 0 or (c < 0x20 and c != '\t') or c == 0x7f) return true;
    }
    return false;
}

fn isValidOriginTarget(target: []const u8) bool {
    if (target.len == 0 or target[0] != '/') return false;
    for (target) |c| {
        if (c <= 0x20 or c == 0x7f) return false;
    }
    return true;
}

fn parseStrictContentLength(val: []const u8) ?usize {
    if (val.len == 0) return null;
    for (val) |c| {
        if (!std.ascii.isDigit(c)) return null;
    }
    return std.fmt.parseInt(usize, val, 10) catch null;
}

fn hexDigitVal(c: u8) ?u8 {
    if (c >= '0' and c <= '9') return c - '0';
    if (c >= 'a' and c <= 'f') return c - 'a' + 10;
    if (c >= 'A' and c <= 'F') return c - 'A' + 10;
    return null;
}

fn percentDecodeOnce(src: []const u8, out: []u8) ?[]const u8 {
    var i: usize = 0;
    var o: usize = 0;
    while (i < src.len) {
        if (o >= out.len) return null;
        if (src[i] == '%') {
            if (i + 2 >= src.len) return null;
            const hi = hexDigitVal(src[i + 1]) orelse return null;
            const lo = hexDigitVal(src[i + 2]) orelse return null;
            out[o] = (hi << 4) | lo;
            o += 1;
            i += 3;
        } else {
            out[o] = src[i];
            o += 1;
            i += 1;
        }
    }
    return out[0..o];
}

fn hasPathAnomalyRaw(path: []const u8) bool {
    if (std.mem.indexOf(u8, path, "//") != null) return true;
    if (std.mem.indexOf(u8, path, "/./") != null or std.mem.endsWith(u8, path, "/.")) return true;
    if (std.mem.indexOf(u8, path, "/../") != null or std.mem.endsWith(u8, path, "/..")) return true;
    if (std.mem.indexOfScalar(u8, path, ';') != null) return true;
    if (std.mem.indexOfScalar(u8, path, '\\') != null) return true;
    if (std.mem.indexOfScalar(u8, path, 0) != null) return true;
    if (std.ascii.indexOfIgnoreCase(path, "%2f") != null) return true;
    if (std.ascii.indexOfIgnoreCase(path, "%2e") != null) return true;
    if (std.ascii.indexOfIgnoreCase(path, "%5c") != null) return true;
    if (std.ascii.indexOfIgnoreCase(path, "%3b") != null) return true;
    if (std.ascii.indexOfIgnoreCase(path, "%00") != null) return true;
    return false;
}

fn isOrbitalPathDirect(path: []const u8) bool {
    const prefix = "/v1/orbital";
    if (path.len < prefix.len) return false;
    if (!std.ascii.eqlIgnoreCase(path[0..prefix.len], prefix)) return false;
    return path.len == prefix.len or path[prefix.len] == '/' or path[prefix.len] == ';';
}

fn inspectPathForFirewall(path: []const u8, canon_buf: *[4096]u8) struct { is_orbital: bool, has_evasion: bool, canon_path: []const u8, decoded: bool } {
    var is_orb = isOrbitalPathDirect(path);
    var has_ev = hasPathAnomalyRaw(path);
    if (std.mem.indexOfScalar(u8, path, '%') != null) {
        if (percentDecodeOnce(path, canon_buf)) |dec1| {
            if (isOrbitalPathDirect(dec1)) is_orb = true;
            if (hasPathAnomalyRaw(dec1)) has_ev = true;
            // Any remaining '%' after a single percent-decode pass is double/multi-encoding evasion.
            if (std.mem.indexOfScalar(u8, dec1, '%') != null) {
                has_ev = true;
                var dec2_buf: [4096]u8 = undefined;
                if (percentDecodeOnce(dec1, &dec2_buf)) |dec2| {
                    if (isOrbitalPathDirect(dec2)) is_orb = true;
                    if (hasPathAnomalyRaw(dec2)) has_ev = true;
                }
            }
            return .{ .is_orbital = is_orb, .has_evasion = has_ev, .canon_path = dec1, .decoded = true };
        } else {
            has_ev = true;
        }
    }
    return .{ .is_orbital = is_orb, .has_evasion = has_ev, .canon_path = path, .decoded = false };
}

fn setSocketTimeouts(fd: std.posix.socket_t, sec: i64) void {
    const tv = std.posix.timeval{
        .sec = @intCast(@max(sec, 1)),
        .usec = 0,
    };
    std.posix.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.RCVTIMEO, std.mem.asBytes(&tv)) catch {};
    std.posix.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.SNDTIMEO, std.mem.asBytes(&tv)) catch {};
}

fn parseStrictBase10U64(raw: []const u8) ?u64 {
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (t.len == 0) return null;
    for (t) |c| {
        if (!std.ascii.isDigit(c)) return null;
    }
    return std.fmt.parseInt(u64, t, 10) catch null;
}

fn parseU64Auto(raw: []const u8) ?u64 {
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (t.len == 0) return null;
    if (t.len > 2 and t[0] == '0' and (t[1] == 'x' or t[1] == 'X')) {
        return std.fmt.parseInt(u64, t[2..], 16) catch null;
    }
    return std.fmt.parseInt(u64, t, 10) catch (std.fmt.parseInt(u64, t, 16) catch null);
}

fn parseBoolAuto(raw: []const u8) ?bool {
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true")) return true;
    if (std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "false")) return false;
    return null;
}

fn parseJsonU64(v: std.json.Value) ?u64 {
    return switch (v) {
        .integer => |n| if (n >= 0) @intCast(n) else null,
        .string => |s| parseU64Auto(s),
        else => null,
    };
}

fn parseJsonStrictEpoch(v: std.json.Value) ?u64 {
    return switch (v) {
        .integer => |n| if (n >= 0) @intCast(n) else null,
        .string => |s| parseStrictBase10U64(s),
        else => null,
    };
}

fn parseJsonBool(v: std.json.Value) ?bool {
    return switch (v) {
        .bool => |b| b,
        .integer => |n| n != 0,
        .string => |s| parseBoolAuto(s),
        else => null,
    };
}

fn lookupJsonField(obj: std.json.ObjectMap, key: []const u8) ?std.json.Value {
    if (obj.get(key)) |v| return v;
    if (obj.get("extra_body")) |eb| {
        if (eb == .object) return eb.object.get(key);
    }
    return null;
}

fn extractSessionIdFromPath(path: []const u8) ?[]const u8 {
    const prefix = "/v1/orbital/sessions/";
    if (path.len <= prefix.len) return null;
    if (!std.ascii.eqlIgnoreCase(path[0..prefix.len], prefix)) return null;
    const rest = path[prefix.len..];
    if (rest.len == 0) return null;
    const end = std.mem.indexOfScalar(u8, rest, '/') orelse rest.len;
    return if (end > 0) rest[0..end] else null;
}

fn extractExactSessionDeleteId(path: []const u8) ?[]const u8 {
    const prefix = "/v1/orbital/sessions/";
    if (path.len <= prefix.len) return null;
    if (!std.ascii.eqlIgnoreCase(path[0..prefix.len], prefix)) return null;
    const rest = std.mem.trimRight(u8, path[prefix.len..], "/");
    if (rest.len == 0 or std.mem.indexOfScalar(u8, rest, '/') != null) return null;
    return rest;
}

/// Extracts routing metadata (path, headers, JSON body) without mutating the request.
pub fn extractRouteMeta(allocator: std.mem.Allocator, req: *const HttpRequest) ExtractedMeta {
    var meta = ExtractedMeta{ .allocator = allocator };
    var canon_buf: [4096]u8 = undefined;
    const path_info = inspectPathForFirewall(req.path, &canon_buf);
    meta.is_orbital_path = path_info.is_orbital;
    meta.has_path_evasion = path_info.has_evasion;
    if (path_info.decoded) {
        if (allocator.dupe(u8, path_info.canon_path)) |duped| {
            meta.owned_canon_path = duped;
            meta.canon_path = duped;
        } else |_| {
            meta.has_path_evasion = true;
            meta.canon_path = req.path;
        }
    } else {
        meta.canon_path = req.path;
    }

    const path_sid = extractSessionIdFromPath(meta.canon_path);
    if (path_sid) |sid| {
        meta.orbital_session_id = sid;
    }
    if (req.getHeader("x-neutr-session-id")) |sid| {
        const t = std.mem.trim(u8, sid, " \t\r\n");
        if (t.len > 0) {
            if (path_sid) |ps| {
                if (!std.mem.eql(u8, ps, t)) meta.session_id_mismatch = true;
            } else if (meta.orbital_session_id == null) {
                meta.orbital_session_id = t;
            }
        }
    }
    if (req.getHeader("x-neutr-session-epoch")) |ep_s| {
        if (parseStrictBase10U64(ep_s)) |ep| {
            meta.client_epoch = ep;
        } else {
            meta.invalid_epoch = true;
        }
    }
    if (req.getHeader("x-neutr-active-vit-hash")) |vh_s| {
        if (parseU64Auto(vh_s)) |v| meta.active_vit_hash = v;
    }
    if (req.getHeader("x-neutr-require-orb2-splice")) |rs_s| {
        if (parseBoolAuto(rs_s)) |b| meta.require_orb2_splice = b;
    }
    if (req.getHeader("x-strata-agent-team")) |tm| {
        const t = std.mem.trim(u8, tm, " \t\r\n");
        if (t.len > 0) meta.team_hash = batch_affinity.hashTeamName(t);
    }

    var trimmed_body = std.mem.trim(u8, req.body, " \t\r\n");
    while (std.mem.startsWith(u8, trimmed_body, "\xEF\xBB\xBF")) {
        trimmed_body = std.mem.trim(u8, trimmed_body[3..], " \t\r\n");
    }
    if (trimmed_body.len > 0) {
        var json_parsed_ok = false;
        if (!grammar_pda.validateJsonNestingDepth(trimmed_body, 64)) {
            meta.json_depth_exceeded = true;
        } else if (trimmed_body[0] == '{') {
            if (std.json.parseFromSlice(std.json.Value, allocator, trimmed_body, .{})) |parsed| {
                json_parsed_ok = true;
                meta.parsed_json = parsed;
                if (parsed.value == .object) {
                    const obj = parsed.value.object;
                    if (lookupJsonField(obj, "orb2_splice_blob_id") != null or
                        lookupJsonField(obj, "orb2_system_prefix_end") != null)
                    {
                        meta.has_orbital_session_field = true;
                    }
                    if (lookupJsonField(obj, "orbital_session_id")) |sv| {
                        meta.has_orbital_session_field = true;
                        if (sv == .string) {
                            if (path_sid) |ps| {
                                if (!std.mem.eql(u8, ps, sv.string)) {
                                    meta.session_id_mismatch = true;
                                }
                            } else if (meta.orbital_session_id) |hs| {
                                if (!std.mem.eql(u8, hs, sv.string)) {
                                    meta.session_id_mismatch = true;
                                }
                            }
                            if (!meta.session_id_mismatch) {
                                meta.orbital_session_id = sv.string;
                            }
                        } else if (path_sid != null) {
                            meta.session_id_mismatch = true;
                        }
                    } else if (meta.is_orbital_path) {
                        if (obj.get("session_id")) |sv| {
                            if (sv == .string and sv.string.len > 0) {
                                if (meta.orbital_session_id) |hs| {
                                    if (!std.mem.eql(u8, hs, sv.string)) {
                                        meta.session_id_mismatch = true;
                                    }
                                } else {
                                    meta.orbital_session_id = sv.string;
                                }
                            }
                        }
                    }
                    if (meta.active_vit_hash == 0) {
                        if (lookupJsonField(obj, "active_vit_hash")) |vv| {
                            if (parseJsonU64(vv)) |v| meta.active_vit_hash = v;
                        }
                    }
                    if (!meta.require_orb2_splice) {
                        if (lookupJsonField(obj, "require_orb2_splice")) |rv| {
                            if (parseJsonBool(rv)) |b| meta.require_orb2_splice = b;
                        }
                    }
                    if (meta.client_epoch == null and !meta.invalid_epoch) {
                        if (lookupJsonField(obj, "orbital_session_epoch") orelse lookupJsonField(obj, "client_epoch")) |ev| {
                            if (ev != .null) {
                                if (parseJsonStrictEpoch(ev)) |ep| {
                                    meta.client_epoch = ep;
                                } else {
                                    meta.invalid_epoch = true;
                                }
                            }
                        }
                    }
                    if (meta.team_hash == 0) {
                        if (lookupJsonField(obj, "agent_team")) |tv| {
                            if (tv == .string and tv.string.len > 0) meta.team_hash = batch_affinity.hashTeamName(tv.string);
                        }
                    }
                    if (obj.get("prompt")) |pv| {
                        if (pv == .string and pv.string.len > 0) meta.domain_sig = batch_affinity.fingerprintText(pv.string);
                    }
                }
            } else |_| {}
        }
        if (!json_parsed_ok) {
            // Defense in depth: whenever JSON parsing did not succeed (malformed JSON,
            // non-object JSON, BOM/prefix evasions, unicode escapes, or depth overflow),
            // fail closed on `:8085` if `orbital_session_id` or `\u` escapes appear.
            if (std.mem.indexOf(u8, req.body, "orbital_session_id") != null or
                std.mem.indexOf(u8, trimmed_body, "orbital_session_id") != null or
                std.mem.indexOf(u8, req.body, "orb2_splice_blob_id") != null or
                std.mem.indexOf(u8, trimmed_body, "orb2_splice_blob_id") != null or
                std.mem.indexOf(u8, req.body, "orb2_system_prefix_end") != null or
                std.mem.indexOf(u8, trimmed_body, "orb2_system_prefix_end") != null or
                std.mem.indexOf(u8, req.body, "\\u") != null or
                std.mem.indexOf(u8, trimmed_body, "\\u") != null)
            {
                meta.has_orbital_session_field = true;
            }
        }
    }
    return meta;
}

/// Reads one HTTP/1.1 request (headers + Content-Length body) from `reader`.
pub fn readHttpRequest(allocator: std.mem.Allocator, reader: anytype) !HttpRequest {
    return readHttpRequestWithDeadlines(allocator, reader, DEFAULT_MAX_HEADER_MS, DEFAULT_MAX_BODY_MS);
}

pub fn readHttpRequestWithDeadlines(
    allocator: std.mem.Allocator,
    reader: anytype,
    max_header_ms: i64,
    max_body_ms: i64,
) !HttpRequest {
    var buf = std.ArrayList(u8).init(allocator);
    errdefer buf.deinit();

    const hdr_start_ms = std.time.milliTimestamp();
    var hdr_end: ?usize = null;
    var tmp: [4096]u8 = undefined;
    while (hdr_end == null) {
        if (max_header_ms > 0 and (std.time.milliTimestamp() - hdr_start_ms) > max_header_ms) {
            return error.HeaderTimeout;
        }
        const n = try reader.read(&tmp);
        if (n == 0) return error.UnexpectedEof;
        try buf.appendSlice(tmp[0..n]);
        if (std.mem.indexOf(u8, buf.items, "\r\n\r\n")) |idx| {
            if (idx + 4 > MAX_HEADER_BYTES) return error.HeadersTooLarge;
            hdr_end = idx + 4;
            break;
        }
        if (buf.items.len > MAX_HEADER_BYTES) return error.HeadersTooLarge;
        if (max_header_ms > 0 and (std.time.milliTimestamp() - hdr_start_ms) > max_header_ms) {
            return error.HeaderTimeout;
        }
    }

    const head_len = hdr_end.?;
    const first_crlf = std.mem.indexOf(u8, buf.items[0..head_len], "\r\n") orelse return error.MalformedRequest;
    const req_line = buf.items[0..first_crlf];
    if (hasForbiddenControlChar(req_line)) return error.MalformedRequest;
    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method_s = parts.next() orelse return error.MalformedRequest;
    const target_s = parts.next() orelse return error.MalformedRequest;
    const version_s = parts.next() orelse return error.MalformedRequest;
    if (parts.next() != null) return error.MalformedRequest;
    if (!isValidHttpToken(method_s)) return error.MalformedRequest;
    if (!isValidOriginTarget(target_s)) return error.MalformedRequest;
    if (!std.mem.eql(u8, version_s, "HTTP/1.1") and !std.mem.eql(u8, version_s, "HTTP/1.0")) {
        return error.MalformedRequest;
    }
    const method_off = @intFromPtr(method_s.ptr) - @intFromPtr(buf.items.ptr);
    const target_off = @intFromPtr(target_s.ptr) - @intFromPtr(buf.items.ptr);

    var hdr_offsets = std.ArrayList(struct { n0: usize, n1: usize, v0: usize, v1: usize }).init(allocator);
    defer hdr_offsets.deinit();

    var content_len: usize = 0;
    var seen_cl = false;
    var seen_auth = false;
    var seen_admin_key = false;
    var seen_session_id = false;
    var seen_session_epoch = false;
    var pos: usize = first_crlf + 2;
    while (pos < head_len - 2) {
        const rel_end = std.mem.indexOf(u8, buf.items[pos .. head_len - 2], "\r\n") orelse (head_len - 2 - pos);
        const line = buf.items[pos .. pos + rel_end];
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse return error.MalformedRequest;
        // RFC 7230 §3.2.4: NO whitespace allowed between header field-name and colon.
        const name = line[0..colon];
        if (!isValidHttpToken(name)) return error.MalformedRequest;
        const raw_val = line[colon + 1 ..];
        if (hasForbiddenControlChar(raw_val)) return error.MalformedRequest;
        const val = std.mem.trim(u8, raw_val, " \t");
        if (std.ascii.eqlIgnoreCase(name, "transfer-encoding")) {
            return error.TransferEncodingNotSupported;
        }
        if (std.ascii.eqlIgnoreCase(name, "content-length")) {
            if (seen_cl) return error.DuplicateContentLength;
            seen_cl = true;
            content_len = parseStrictContentLength(val) orelse return error.MalformedRequest;
            if (content_len > MAX_BODY_BYTES) return error.BodyTooLarge;
        } else if (std.ascii.eqlIgnoreCase(name, "authorization")) {
            if (seen_auth) return error.DuplicateHeader;
            seen_auth = true;
        } else if (std.ascii.eqlIgnoreCase(name, "x-admin-key")) {
            if (seen_admin_key) return error.DuplicateHeader;
            seen_admin_key = true;
        } else if (std.ascii.eqlIgnoreCase(name, "x-neutr-session-id")) {
            if (seen_session_id) return error.DuplicateHeader;
            seen_session_id = true;
        } else if (std.ascii.eqlIgnoreCase(name, "x-neutr-session-epoch")) {
            if (seen_session_epoch) return error.DuplicateHeader;
            seen_session_epoch = true;
        }
        const base = @intFromPtr(buf.items.ptr);
        const n0 = @intFromPtr(name.ptr) - base;
        const v0 = if (val.len == 0) 0 else @intFromPtr(val.ptr) - base;
        try hdr_offsets.append(.{
            .n0 = n0,
            .n1 = n0 + name.len,
            .v0 = v0,
            .v1 = v0 + val.len,
        });
        pos += rel_end + 2;
    }

    const body_start_ms = std.time.milliTimestamp();
    const total_need = head_len + content_len;
    try buf.ensureTotalCapacity(head_len + @min(content_len, 65536));
    while (buf.items.len < total_need) {
        if (max_body_ms > 0 and (std.time.milliTimestamp() - body_start_ms) > max_body_ms) {
            return error.BodyTimeout;
        }
        const want = @min(tmp.len, total_need - buf.items.len);
        const n = try reader.read(tmp[0..want]);
        if (n == 0) return error.UnexpectedEof;
        try buf.appendSlice(tmp[0..n]);
        if (max_body_ms > 0 and (std.time.milliTimestamp() - body_start_ms) > max_body_ms) {
            return error.BodyTimeout;
        }
    }

    const owned = try buf.toOwnedSlice();
    errdefer allocator.free(owned);

    const headers = try allocator.alloc(ParsedHeader, hdr_offsets.items.len);
    for (hdr_offsets.items, 0..) |ho, i| {
        headers[i] = .{
            .name = owned[ho.n0..ho.n1],
            .value = owned[ho.v0..ho.v1],
        };
    }

    const target = owned[target_off .. target_off + target_s.len];
    const qpos = std.mem.indexOfScalar(u8, target, '?') orelse target.len;
    return .{
        .method = owned[method_off .. method_off + method_s.len],
        .target = target,
        .path = target[0..qpos],
        .headers = headers,
        .body = owned[head_len .. head_len + content_len],
        .raw_buf = owned,
    };
}

/// Reads one HTTP/1.1 response from `reader` (Content-Length or EOF-delimited).
pub fn readHttpResponse(allocator: std.mem.Allocator, reader: anytype) !HttpResponse {
    return readHttpResponseEx(allocator, reader, false, DEFAULT_MAX_HEADER_MS, DEFAULT_MAX_BODY_MS);
}

pub fn readHttpResponseEx(
    allocator: std.mem.Allocator,
    reader: anytype,
    is_head: bool,
    max_header_ms: i64,
    max_body_ms: i64,
) !HttpResponse {
    var buf = std.ArrayList(u8).init(allocator);
    errdefer buf.deinit();

    const hdr_start_ms = std.time.milliTimestamp();
    var hdr_end: ?usize = null;
    var tmp: [4096]u8 = undefined;
    while (hdr_end == null) {
        if (max_header_ms > 0 and (std.time.milliTimestamp() - hdr_start_ms) > max_header_ms) {
            return error.HeaderTimeout;
        }
        const n = try reader.read(&tmp);
        if (n == 0) return error.UnexpectedEof;
        try buf.appendSlice(tmp[0..n]);
        if (std.mem.indexOf(u8, buf.items, "\r\n\r\n")) |idx| {
            if (idx + 4 > MAX_HEADER_BYTES) return error.HeadersTooLarge;
            hdr_end = idx + 4;
            break;
        }
        if (buf.items.len > MAX_HEADER_BYTES) return error.HeadersTooLarge;
        if (max_header_ms > 0 and (std.time.milliTimestamp() - hdr_start_ms) > max_header_ms) {
            return error.HeaderTimeout;
        }
    }

    const head_len = hdr_end.?;
    const first_crlf = std.mem.indexOf(u8, buf.items[0..head_len], "\r\n") orelse return error.MalformedResponse;
    const status_line = buf.items[0..first_crlf];
    if (hasForbiddenControlChar(status_line)) return error.MalformedResponse;
    const sp1 = std.mem.indexOfScalar(u8, status_line, ' ') orelse return error.MalformedResponse;
    const ver = status_line[0..sp1];
    if (!std.mem.eql(u8, ver, "HTTP/1.1") and !std.mem.eql(u8, ver, "HTTP/1.0")) {
        return error.MalformedResponse;
    }
    const after_ver = status_line[sp1 + 1 ..];
    if (after_ver.len < 3) return error.MalformedResponse;
    if (!std.ascii.isDigit(after_ver[0]) or !std.ascii.isDigit(after_ver[1]) or !std.ascii.isDigit(after_ver[2])) {
        return error.MalformedResponse;
    }
    if (after_ver.len > 3 and after_ver[3] != ' ') return error.MalformedResponse;
    const status = std.fmt.parseInt(u16, after_ver[0..3], 10) catch return error.MalformedResponse;
    const reason_slice = if (after_ver.len > 4) std.mem.trimLeft(u8, after_ver[4..], " ") else "";
    if (hasForbiddenControlChar(reason_slice)) return error.MalformedResponse;
    const reason_len = reason_slice.len;
    const reason_off: usize = if (reason_len == 0) 0 else @intFromPtr(reason_slice.ptr) - @intFromPtr(buf.items.ptr);

    var hdr_offsets = std.ArrayList(struct { n0: usize, n1: usize, v0: usize, v1: usize }).init(allocator);
    defer hdr_offsets.deinit();

    var content_len_opt: ?usize = null;
    var seen_cl = false;
    var pos: usize = first_crlf + 2;
    while (pos < head_len - 2) {
        const rel_end = std.mem.indexOf(u8, buf.items[pos .. head_len - 2], "\r\n") orelse (head_len - 2 - pos);
        const line = buf.items[pos .. pos + rel_end];
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse return error.MalformedResponse;
        const name = line[0..colon];
        if (!isValidHttpToken(name)) return error.MalformedResponse;
        const raw_val = line[colon + 1 ..];
        if (hasForbiddenControlChar(raw_val)) return error.MalformedResponse;
        const val = std.mem.trim(u8, raw_val, " \t");
        if (std.ascii.eqlIgnoreCase(name, "transfer-encoding")) {
            return error.UnsupportedTransferEncoding;
        }
        if (std.ascii.eqlIgnoreCase(name, "content-length")) {
            if (seen_cl) return error.DuplicateContentLength;
            seen_cl = true;
            const parsed_cl = parseStrictContentLength(val) orelse return error.MalformedResponse;
            if (parsed_cl > MAX_BODY_BYTES) return error.BodyTooLarge;
            content_len_opt = parsed_cl;
        }
        const base = @intFromPtr(buf.items.ptr);
        const n0 = @intFromPtr(name.ptr) - base;
        const v0 = if (val.len == 0) 0 else @intFromPtr(val.ptr) - base;
        try hdr_offsets.append(.{
            .n0 = n0,
            .n1 = n0 + name.len,
            .v0 = v0,
            .v1 = v0 + val.len,
        });
        pos += rel_end + 2;
    }

    const no_body_response = is_head or (status < 200) or (status == 204) or (status == 304);
    const body_start_ms = std.time.milliTimestamp();
    if (!no_body_response) {
        if (content_len_opt) |cl| {
            const total_need = head_len + cl;
            try buf.ensureTotalCapacity(head_len + @min(cl, 65536));
            while (buf.items.len < total_need) {
                if (max_body_ms > 0 and (std.time.milliTimestamp() - body_start_ms) > max_body_ms) {
                    return error.BodyTimeout;
                }
                const want = @min(tmp.len, total_need - buf.items.len);
                const n = try reader.read(tmp[0..want]);
                if (n == 0) return error.UnexpectedEof;
                try buf.appendSlice(tmp[0..n]);
                if (max_body_ms > 0 and (std.time.milliTimestamp() - body_start_ms) > max_body_ms) {
                    return error.BodyTimeout;
                }
            }
        } else {
            if (buf.items.len - head_len > MAX_BODY_BYTES) return error.BodyTooLarge;
            while (true) {
                if (max_body_ms > 0 and (std.time.milliTimestamp() - body_start_ms) > max_body_ms) {
                    return error.BodyTimeout;
                }
                const n = try reader.read(&tmp);
                if (n == 0) break;
                if ((buf.items.len - head_len) + n > MAX_BODY_BYTES) return error.BodyTooLarge;
                try buf.appendSlice(tmp[0..n]);
                if (max_body_ms > 0 and (std.time.milliTimestamp() - body_start_ms) > max_body_ms) {
                    return error.BodyTimeout;
                }
            }
        }
    }

    const owned = try buf.toOwnedSlice();
    errdefer allocator.free(owned);

    const headers = try allocator.alloc(ParsedHeader, hdr_offsets.items.len);
    for (hdr_offsets.items, 0..) |ho, i| {
        headers[i] = .{
            .name = owned[ho.n0..ho.n1],
            .value = owned[ho.v0..ho.v1],
        };
    }

    const body_len: usize = if (no_body_response) 0 else (content_len_opt orelse (owned.len - head_len));
    const reason = if (reason_len == 0) "" else owned[reason_off .. reason_off + reason_len];
    return .{
        .status = status,
        .reason = reason,
        .headers = headers,
        .body = owned[head_len .. head_len + body_len],
        .content_length_hdr = content_len_opt,
        .raw_buf = owned,
    };
}

fn writeErrorResponseForMethod(
    allocator: std.mem.Allocator,
    writer: anytype,
    status: u16,
    code: []const u8,
    message: []const u8,
    is_head: bool,
) !void {
    var body = std.ArrayList(u8).init(allocator);
    defer body.deinit();
    const bw = body.writer();
    try bw.writeAll("{\"error\":{\"code\":");
    try std.json.stringify(code, .{}, bw);
    try bw.writeAll(",\"message\":");
    try std.json.stringify(message, .{}, bw);
    try bw.writeAll("}}");
    try writer.print(
        "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ status, http_common.statusText(status), body.items.len },
    );
    if (!is_head) {
        try writer.writeAll(body.items);
    }
}

fn writeErrorResponse(
    allocator: std.mem.Allocator,
    writer: anytype,
    status: u16,
    code: []const u8,
    message: []const u8,
) !void {
    return writeErrorResponseForMethod(allocator, writer, status, code, message, false);
}

fn isListedInConnectionHeaders(headers: []const ParsedHeader, target_name: []const u8) bool {
    for (headers) |h| {
        if (!std.ascii.eqlIgnoreCase(h.name, "connection")) continue;
        var it = std.mem.splitScalar(u8, h.value, ',');
        while (it.next()) |tok| {
            const name = std.mem.trim(u8, tok, " \t");
            if (name.len > 0 and std.ascii.eqlIgnoreCase(name, target_name)) return true;
        }
    }
    return false;
}

fn shouldStripForwardHeader(name: []const u8) bool {
    return std.ascii.eqlIgnoreCase(name, "host") or
        std.ascii.eqlIgnoreCase(name, "cookie") or
        std.ascii.eqlIgnoreCase(name, "connection") or
        std.ascii.eqlIgnoreCase(name, "keep-alive") or
        std.ascii.eqlIgnoreCase(name, "proxy-connection") or
        std.ascii.eqlIgnoreCase(name, "proxy-authenticate") or
        std.ascii.eqlIgnoreCase(name, "proxy-authorization") or
        std.ascii.eqlIgnoreCase(name, "te") or
        std.ascii.eqlIgnoreCase(name, "trailer") or
        std.ascii.eqlIgnoreCase(name, "transfer-encoding") or
        std.ascii.eqlIgnoreCase(name, "upgrade") or
        std.ascii.eqlIgnoreCase(name, "content-length") or
        std.ascii.eqlIgnoreCase(name, "x-neutr-session-epoch") or
        std.ascii.eqlIgnoreCase(name, "x-neutr-tier-hash") or
        std.ascii.eqlIgnoreCase(name, "x-neutr-fallback-compressed");
}

fn shouldStripResponseHeader(name: []const u8) bool {
    return std.ascii.eqlIgnoreCase(name, "connection") or
        std.ascii.eqlIgnoreCase(name, "keep-alive") or
        std.ascii.eqlIgnoreCase(name, "proxy-connection") or
        std.ascii.eqlIgnoreCase(name, "proxy-authenticate") or
        std.ascii.eqlIgnoreCase(name, "proxy-authorization") or
        std.ascii.eqlIgnoreCase(name, "te") or
        std.ascii.eqlIgnoreCase(name, "trailer") or
        std.ascii.eqlIgnoreCase(name, "transfer-encoding") or
        std.ascii.eqlIgnoreCase(name, "upgrade") or
        std.ascii.eqlIgnoreCase(name, "content-length") or
        std.ascii.eqlIgnoreCase(name, "x-neutr-routed-worker") or
        std.ascii.eqlIgnoreCase(name, "x-neutr-session-epoch") or
        std.ascii.eqlIgnoreCase(name, "x-neutr-tier-hash") or
        std.ascii.eqlIgnoreCase(name, "x-neutr-fallback-compressed");
}

pub const OrbitalHttpProxy = struct {
    allocator: std.mem.Allocator,
    mu: std.Thread.Mutex = .{},
    cfg: ProxyConfig,
    workers: []orbital_router.WorkerHealth,
    worker_cooldown_until_ms: []i64,
    worker_forced_unhealthy: []bool,
    endpoints: []const BackendEndpoint,
    router: orbital_router.OrbitalRouter,

    pub fn init(
        allocator: std.mem.Allocator,
        cfg: ProxyConfig,
        workers_in: []const orbital_router.WorkerHealth,
        endpoints: []const BackendEndpoint,
        router_cfg: orbital_router.RouterConfig,
    ) !OrbitalHttpProxy {
        const workers_copy = try allocator.dupe(orbital_router.WorkerHealth, workers_in);
        errdefer allocator.free(workers_copy);
        const cooldowns = try allocator.alloc(i64, workers_copy.len);
        errdefer allocator.free(cooldowns);
        @memset(cooldowns, 0);
        const forced = try allocator.alloc(bool, workers_copy.len);
        errdefer allocator.free(forced);
        for (workers_copy, 0..) |w, i| forced[i] = !w.healthy;
        return .{
            .allocator = allocator,
            .cfg = cfg,
            .workers = workers_copy,
            .worker_cooldown_until_ms = cooldowns,
            .worker_forced_unhealthy = forced,
            .endpoints = endpoints,
            .router = orbital_router.OrbitalRouter.init(allocator, workers_copy, router_cfg),
        };
    }

    pub fn deinit(self: *OrbitalHttpProxy) void {
        self.router.deinit();
        self.allocator.free(self.worker_forced_unhealthy);
        self.allocator.free(self.worker_cooldown_until_ms);
        self.allocator.free(self.workers);
    }

    pub fn markReplica(self: *OrbitalHttpProxy, session_id: []const u8, worker_id: u32) !void {
        self.mu.lock();
        defer self.mu.unlock();
        try self.router.markReplica(session_id, worker_id);
    }

    pub fn setWorkerHealthy(self: *OrbitalHttpProxy, worker_id: u32, healthy: bool) void {
        self.mu.lock();
        defer self.mu.unlock();
        for (self.workers, 0..) |*w, i| {
            if (w.worker_id == worker_id) {
                w.healthy = healthy;
                self.worker_forced_unhealthy[i] = !healthy;
                self.worker_cooldown_until_ms[i] = 0;
                break;
            }
        }
    }

    fn refreshWorkerCooldownsLocked(self: *OrbitalHttpProxy) void {
        const now_ms = std.time.milliTimestamp();
        for (self.workers, 0..) |*w, i| {
            if (self.worker_forced_unhealthy[i]) continue;
            if (self.worker_cooldown_until_ms[i] != 0 and now_ms >= self.worker_cooldown_until_ms[i]) {
                w.healthy = true;
                self.worker_cooldown_until_ms[i] = 0;
            }
        }
    }

    fn findEndpoint(self: *const OrbitalHttpProxy, worker_id: u32) ?std.net.Address {
        for (self.endpoints) |ep| {
            if (ep.worker_id == worker_id) return ep.address;
        }
        return null;
    }

    fn findWorkerTierHashLocked(self: *const OrbitalHttpProxy, worker_id: u32) u64 {
        for (self.workers) |w| {
            if (w.worker_id == worker_id) return w.tier_commit_hash;
        }
        return 0;
    }

    fn forwardOnce(
        self: *const OrbitalHttpProxy,
        req: *const HttpRequest,
        addr: std.net.Address,
        decision: orbital_router.RouteDecision,
        tier_hash: u64,
        is_head: bool,
    ) !HttpResponse {
        var stream = try std.net.tcpConnectToAddress(addr);
        defer stream.close();
        setSocketTimeouts(stream.handle, self.cfg.io_timeout_sec);

        var wire = std.ArrayList(u8).init(self.allocator);
        defer wire.deinit();
        const w = wire.writer();

        try w.print("{s} {s} HTTP/1.1\r\n", .{ req.method, req.target });
        try w.print("Host: {}\r\n", .{addr});
        for (req.headers) |h| {
            if (shouldStripForwardHeader(h.name) or isListedInConnectionHeaders(req.headers, h.name)) continue;
            try w.print("{s}: {s}\r\n", .{ h.name, h.value });
        }
        if (self.cfg.tier == .superluminal_8086) {
            try w.print("X-Neutr-Session-Epoch: {d}\r\n", .{decision.epoch});
            try w.print("X-Neutr-Tier-Hash: 0x{x:0>16}\r\n", .{tier_hash});
            if (decision.fallback_compressed) {
                try w.writeAll("X-Neutr-Fallback-Compressed: 1\r\n");
            }
        }
        try w.print("Content-Length: {d}\r\nConnection: close\r\n\r\n", .{req.body.len});
        try w.writeAll(req.body);

        try stream.writeAll(wire.items);
        return readHttpResponseEx(
            self.allocator,
            stream.reader(),
            is_head,
            self.cfg.max_header_ms,
            self.cfg.max_body_ms,
        );
    }

    fn writeProxiedResponse(
        self: *const OrbitalHttpProxy,
        writer: anytype,
        resp: *const HttpResponse,
        decision: orbital_router.RouteDecision,
        tier_hash: u64,
        is_head: bool,
    ) !void {
        const reason = if (resp.reason.len > 0) resp.reason else http_common.statusText(resp.status);
        try writer.print("HTTP/1.1 {d} {s}\r\n", .{ resp.status, reason });
        for (resp.headers) |h| {
            if (shouldStripResponseHeader(h.name) or isListedInConnectionHeaders(resp.headers, h.name)) continue;
            try writer.print("{s}: {s}\r\n", .{ h.name, h.value });
        }
        try writer.print("X-Neutr-Routed-Worker: {d}\r\n", .{decision.worker_id});
        if (self.cfg.tier == .superluminal_8086) {
            try writer.print("X-Neutr-Session-Epoch: {d}\r\n", .{decision.epoch});
            try writer.print("X-Neutr-Tier-Hash: 0x{x:0>16}\r\n", .{tier_hash});
            if (decision.fallback_compressed) {
                try writer.writeAll("X-Neutr-Fallback-Compressed: 1\r\n");
            }
        }
        if (is_head) {
            const cl_val = resp.content_length_hdr orelse resp.body.len;
            try writer.print("Content-Length: {d}\r\nConnection: close\r\n\r\n", .{cl_val});
            return;
        }
        if (resp.status < 200 or resp.status == 204 or resp.status == 304) {
            try writer.writeAll("Connection: close\r\n\r\n");
            return;
        }
        try writer.print("Content-Length: {d}\r\nConnection: close\r\n\r\n", .{resp.body.len});
        try writer.writeAll(resp.body);
    }

    fn isRequestAuthorized(self: *const OrbitalHttpProxy, req: *const HttpRequest) bool {
        if (self.cfg.valid_keys.len == 0 and self.cfg.admin_keys.len == 0) return true;
        const auth_hdr = req.getHeader("authorization");
        const x_admin_hdr = req.getHeader("x-admin-key");
        if (self.cfg.valid_keys.len > 0 and http_common.bearerAuthAnyOk(auth_hdr, self.cfg.valid_keys)) return true;
        if (self.cfg.admin_keys.len > 0 and json_util.verifyAdminAuth(auth_hdr, x_admin_hdr, self.cfg.admin_keys)) return true;
        return false;
    }

    fn rollbackNewLeaseIfNeeded(
        self: *OrbitalHttpProxy,
        sid_opt: ?[]const u8,
        lease_was_new: bool,
        expected_epoch: u64,
    ) void {
        if (!lease_was_new) return;
        const sid = sid_opt orelse return;
        self.mu.lock();
        defer self.mu.unlock();
        _ = self.router.rollbackNewLease(sid, expected_epoch);
    }

    /// Core HTTP request handler: enforces auth, firewall/epoch/encoder policies, routes via
    /// `OrbitalRouter`, forwards upstream, and fails over automatically on connect/EOF/503.
    pub fn handleRequest(self: *OrbitalHttpProxy, req: *const HttpRequest, client_writer: anytype) !void {
        const is_head = std.mem.eql(u8, req.method, "HEAD");

        if (!self.isRequestAuthorized(req)) {
            try writeErrorResponseForMethod(
                self.allocator,
                client_writer,
                401,
                "unauthorized",
                "Invalid or missing API key",
                is_head,
            );
            return;
        }

        var meta = extractRouteMeta(self.allocator, req);
        defer meta.deinit();

        if (meta.json_depth_exceeded) {
            try writeErrorResponseForMethod(
                self.allocator,
                client_writer,
                400,
                "json_depth_exceeded",
                "JSON nesting depth exceeds maximum allowed limit",
                is_head,
            );
            return;
        }

        // Policy 1: hard :8085 lossless firewall (before session-id validation or upstream contact).
        if (self.cfg.tier == .lossless_8085 and (meta.is_orbital_path or meta.has_path_evasion or meta.has_orbital_session_field or meta.orbital_session_id != null)) {
            try writeErrorResponseForMethod(
                self.allocator,
                client_writer,
                403,
                "orbital_forbidden_on_lossless",
                "Orbital routes, path evasions, and orbital_session_id are strictly forbidden on :8085 lossless",
                is_head,
            );
            return;
        }

        if (meta.has_path_evasion) {
            try writeErrorResponseForMethod(
                self.allocator,
                client_writer,
                400,
                "invalid_path",
                "Path traversal or normalization evasion is not allowed",
                is_head,
            );
            return;
        }

        if (meta.invalid_epoch) {
            try writeErrorResponseForMethod(
                self.allocator,
                client_writer,
                400,
                "invalid_epoch",
                "Session epoch must be a valid base-10 non-negative integer",
                is_head,
            );
            return;
        }

        if (meta.session_id_mismatch) {
            try writeErrorResponseForMethod(
                self.allocator,
                client_writer,
                400,
                "session_id_mismatch",
                "URL path, header, and body session_id values do not match",
                is_head,
            );
            return;
        }

        const route_req = orbital_router.RouteRequest{
            .tier = self.cfg.tier,
            .expected_tier_commit_hash = self.cfg.expected_tier_commit_hash,
            .is_orbital_path = meta.is_orbital_path,
            .orbital_session_id = meta.orbital_session_id,
            .active_vit_hash = meta.active_vit_hash,
            .require_orb2_splice = meta.require_orb2_splice,
            .domain_sig = meta.domain_sig,
            .team_hash = meta.team_hash,
            .client_epoch = meta.client_epoch,
        };

        self.mu.lock();
        self.refreshWorkerCooldownsLocked();
        var decision = self.router.route(route_req) catch |err| {
            self.mu.unlock();
            switch (err) {
                error.OrbitalForbiddenOnLossless => try writeErrorResponseForMethod(self.allocator, client_writer, 403, "orbital_forbidden_on_lossless", "Orbital forbidden on :8085 lossless", is_head),
                error.InvalidSessionId => try writeErrorResponseForMethod(self.allocator, client_writer, 400, "invalid_session_id", "Invalid orbital_session_id", is_head),
                error.StaleEpoch => try writeErrorResponseForMethod(self.allocator, client_writer, 409, "stale_epoch", "Client session epoch is stale; reload lease", is_head),
                error.StaleEncoderHash => try writeErrorResponseForMethod(self.allocator, client_writer, 409, "stale_encoder_hash", "No eligible worker matches required active_vit_hash for ORB2 splice", is_head),
                error.NoEligibleWorker, error.LeaseTableFull => try writeErrorResponseForMethod(self.allocator, client_writer, 503, "no_eligible_worker", "No eligible upstream worker available", is_head),
            }
            return;
        };
        var tier_hash = self.findWorkerTierHashLocked(decision.worker_id);
        var lease_was_new = decision.created_lease;
        var new_lease_epoch = decision.epoch;
        self.mu.unlock();

        // Try chosen worker; on connection failure, early close/EOF, timeout, or 503, fail over
        // using per-request skip tracking + temporary cooldown (never permanent blackholing).
        const max_attempts: usize = @min(self.workers.len, MAX_FAILOVER_ATTEMPTS);
        var tried_workers: [MAX_FAILOVER_ATTEMPTS]u32 = undefined;
        var n_tried: usize = 0;
        var attempt: usize = 0;
        var last_503_resp: ?HttpResponse = null;
        var last_503_decision: orbital_router.RouteDecision = decision;
        var last_503_tier_hash: u64 = tier_hash;
        defer if (last_503_resp) |*r| r.deinit(self.allocator);

        while (attempt < max_attempts) : (attempt += 1) {
            if (n_tried < MAX_FAILOVER_ATTEMPTS) {
                tried_workers[n_tried] = decision.worker_id;
                n_tried += 1;
            }
            const addr = self.findEndpoint(decision.worker_id) orelse {
                self.rollbackNewLeaseIfNeeded(meta.orbital_session_id, lease_was_new, new_lease_epoch);
                try writeErrorResponseForMethod(self.allocator, client_writer, 502, "missing_endpoint", "Routed worker has no configured upstream endpoint", is_head);
                return;
            };

            var apply_connect_cooldown = false;
            if (self.forwardOnce(req, addr, decision, tier_hash, is_head)) |resp_val| {
                var resp = resp_val;
                if (resp.status != 503) {
                    defer resp.deinit(self.allocator);
                    if (resp.status >= 400) {
                        self.rollbackNewLeaseIfNeeded(meta.orbital_session_id, lease_was_new, new_lease_epoch);
                    } else if (resp.status >= 200 and resp.status < 300 and std.mem.eql(u8, req.method, "DELETE")) {
                        if (extractExactSessionDeleteId(meta.canon_path)) |del_sid| {
                            self.mu.lock();
                            _ = self.router.removeLease(del_sid);
                            self.mu.unlock();
                        }
                    }
                    try self.writeProxiedResponse(client_writer, &resp, decision, tier_hash, is_head);
                    return;
                }
                // Upstream returned transient 503 -> stash response + routing metadata and fail over
                // WITHOUT permanently blackholing the worker.
                if (last_503_resp) |*old| old.deinit(self.allocator);
                last_503_resp = resp;
                last_503_decision = decision;
                last_503_tier_hash = tier_hash;
            } else |err| {
                switch (err) {
                    error.UnsupportedTransferEncoding,
                    error.DuplicateContentLength,
                    error.MalformedResponse,
                    error.HeadersTooLarge,
                    error.BodyTooLarge,
                    => {
                        self.rollbackNewLeaseIfNeeded(meta.orbital_session_id, lease_was_new, new_lease_epoch);
                        try writeErrorResponseForMethod(self.allocator, client_writer, 502, "bad_gateway", @errorName(err), is_head);
                        return;
                    },
                    error.WouldBlock, error.HeaderTimeout, error.BodyTimeout => {
                        // Read timeout: skip within this request's retry loop without marking unhealthy.
                    },
                    else => {
                        // Connect refused / closed / EOF -> apply bounded cooldown backoff (not permanent).
                        apply_connect_cooldown = true;
                    },
                }
            }

            // Pick failover target while skipping all workers already tried in this request.
            var failover_stale_encoder = false;
            const next_decision: ?orbital_router.RouteDecision = blk_sel: {
                self.mu.lock();
                defer self.mu.unlock();
                if (apply_connect_cooldown and self.cfg.unhealthy_cooldown_ms > 0) {
                    const until_ms = std.time.milliTimestamp() + self.cfg.unhealthy_cooldown_ms;
                    for (self.workers, 0..) |*w, wi| {
                        if (w.worker_id == decision.worker_id) {
                            w.healthy = false;
                            self.worker_cooldown_until_ms[wi] = until_ms;
                            break;
                        }
                    }
                }

                // Temporarily mask already-tried workers during failover selection so transient 503 /
                // timeout retries never pick the same worker twice AND never permanently clear `healthy`.
                var saved_healthy: [orbital_router.MAX_WORKERS]bool = undefined;
                const n_w = @min(self.workers.len, orbital_router.MAX_WORKERS);
                for (0..n_w) |wi| {
                    saved_healthy[wi] = self.workers[wi].healthy;
                    for (tried_workers[0..n_tried]) |tw| {
                        if (self.workers[wi].worker_id == tw) {
                            self.workers[wi].healthy = false;
                            break;
                        }
                    }
                }
                defer {
                    for (0..n_w) |wi| {
                        self.workers[wi].healthy = saved_healthy[wi];
                    }
                }

                const picked: ?orbital_router.RouteDecision = blk_fo: {
                    if (meta.orbital_session_id) |sid| {
                        if (lease_was_new) {
                            _ = self.router.rollbackNewLease(sid, new_lease_epoch);
                            const rd = self.router.route(route_req) catch |r_err| {
                                if (r_err == error.StaleEncoderHash) failover_stale_encoder = true;
                                break :blk_fo null;
                            };
                            lease_was_new = rd.created_lease;
                            new_lease_epoch = rd.epoch;
                            break :blk_fo rd;
                        }
                        const fo = self.router.failoverSession(
                            sid,
                            self.cfg.expected_tier_commit_hash,
                            meta.active_vit_hash,
                            meta.require_orb2_splice,
                        ) catch |fo_err| {
                            if (fo_err == error.StaleEncoderHash) failover_stale_encoder = true;
                            break :blk_fo null;
                        };
                        break :blk_fo fo;
                    }
                    break :blk_fo self.router.route(route_req) catch |r_err| {
                        if (r_err == error.StaleEncoderHash) failover_stale_encoder = true;
                        break :blk_fo null;
                    };
                };
                if (picked) |nd| {
                    tier_hash = self.findWorkerTierHashLocked(nd.worker_id);
                }
                break :blk_sel picked;
            };
            if (next_decision) |nd| {
                decision = nd;
                continue;
            }
            if (failover_stale_encoder) {
                self.rollbackNewLeaseIfNeeded(meta.orbital_session_id, lease_was_new, new_lease_epoch);
                try writeErrorResponseForMethod(
                    self.allocator,
                    client_writer,
                    409,
                    "stale_encoder_hash",
                    "No eligible replica matches required active_vit_hash for ORB2 splice",
                    is_head,
                );
                return;
            }
            break;
        }

        self.rollbackNewLeaseIfNeeded(meta.orbital_session_id, lease_was_new, new_lease_epoch);
        if (last_503_resp) |*r| {
            try self.writeProxiedResponse(client_writer, r, last_503_decision, last_503_tier_hash, is_head);
            return;
        }
        try writeErrorResponseForMethod(self.allocator, client_writer, 503, "upstream_unavailable", "Owner backend unavailable and failover failed", is_head);
    }

    pub fn handleConnection(self: *OrbitalHttpProxy, conn: std.net.Server.Connection) void {
        defer conn.stream.close();
        setSocketTimeouts(conn.stream.handle, self.cfg.io_timeout_sec);
        var req = readHttpRequestWithDeadlines(
            self.allocator,
            conn.stream.reader(),
            self.cfg.max_header_ms,
            self.cfg.max_body_ms,
        ) catch |err| {
            const status: u16 = switch (err) {
                error.TransferEncodingNotSupported => 501,
                error.HeaderTimeout, error.BodyTimeout => 408,
                error.BodyTooLarge, error.HeadersTooLarge, error.DuplicateContentLength, error.DuplicateHeader, error.MalformedRequest => 400,
                else => 400,
            };
            const code = switch (err) {
                error.TransferEncodingNotSupported => "transfer_encoding_not_supported",
                error.HeaderTimeout, error.BodyTimeout => "request_timeout",
                else => "bad_request",
            };
            writeErrorResponse(self.allocator, conn.stream.writer(), status, code, @errorName(err)) catch {};
            return;
        };
        defer req.deinit(self.allocator);
        self.handleRequest(&req, conn.stream.writer()) catch {};
    }
};

/// Single-threaded poll-driven TCP loopback server hosting an `OrbitalHttpProxy`.
pub const LoopbackProxyServer = struct {
    proxy: *OrbitalHttpProxy,
    listener: std.net.Server,
    stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    thread: ?std.Thread = null,

    pub fn start(proxy: *OrbitalHttpProxy) !*LoopbackProxyServer {
        const srv = try proxy.allocator.create(LoopbackProxyServer);
        errdefer proxy.allocator.destroy(srv);
        const addr = try std.net.Address.parseIp4("127.0.0.1", 0);
        const listener = try addr.listen(.{ .reuse_address = true });
        srv.* = .{
            .proxy = proxy,
            .listener = listener,
        };
        errdefer srv.listener.deinit();
        srv.thread = try std.Thread.spawn(.{}, serveLoop, .{srv});
        return srv;
    }

    pub fn address(self: *const LoopbackProxyServer) std.net.Address {
        return self.listener.listen_address;
    }

    fn serveLoop(self: *LoopbackProxyServer) void {
        while (!self.stop.load(.acquire)) {
            var pfds = [_]std.posix.pollfd{.{
                .fd = self.listener.stream.handle,
                .events = std.posix.POLL.IN,
                .revents = 0,
            }};
            const ready = std.posix.poll(&pfds, 25) catch continue;
            if (ready <= 0) continue;
            const conn = self.listener.accept() catch continue;
            self.proxy.handleConnection(conn);
        }
    }

    pub fn deinit(self: *LoopbackProxyServer) void {
        self.stop.store(true, .release);
        if (self.thread) |th| th.join();
        self.listener.deinit();
        const alloc = self.proxy.allocator;
        alloc.destroy(self);
    }
};

// =============================================================================
// End-to-End Loopback TCP Reverse-Proxy Tests (2 Real Mock HTTP Upstreams)
// =============================================================================

const MockBehavior = enum(u8) {
    ok = 0,
    return_503 = 1,
    close_immediately = 2,
    return_te_chunked = 3,
    return_dup_cl = 4,
    return_empty_reason = 5,
    return_404 = 6,
};

const MockUpstream = struct {
    allocator: std.mem.Allocator,
    worker_id: u32,
    listener: std.net.Server,
    stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    behavior: std.atomic.Value(u8) = std.atomic.Value(u8).init(@intFromEnum(MockBehavior.ok)),
    requests_seen: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    thread: ?std.Thread = null,

    fn start(allocator: std.mem.Allocator, worker_id: u32) !*MockUpstream {
        const m = try allocator.create(MockUpstream);
        errdefer allocator.destroy(m);
        const addr = try std.net.Address.parseIp4("127.0.0.1", 0);
        const listener = try addr.listen(.{ .reuse_address = true });
        m.* = .{
            .allocator = allocator,
            .worker_id = worker_id,
            .listener = listener,
        };
        m.thread = try std.Thread.spawn(.{}, loop, .{m});
        return m;
    }

    fn setBehavior(self: *MockUpstream, b: MockBehavior) void {
        self.behavior.store(@intFromEnum(b), .release);
    }

    fn loop(self: *MockUpstream) void {
        while (!self.stop.load(.acquire)) {
            var pfds = [_]std.posix.pollfd{.{
                .fd = self.listener.stream.handle,
                .events = std.posix.POLL.IN,
                .revents = 0,
            }};
            const ready = std.posix.poll(&pfds, 25) catch continue;
            if (ready <= 0) continue;
            const conn = self.listener.accept() catch continue;
            defer conn.stream.close();
            setSocketTimeouts(conn.stream.handle, 2);

            const mode: MockBehavior = @enumFromInt(self.behavior.load(.acquire));
            if (mode == .close_immediately) {
                _ = self.requests_seen.fetchAdd(1, .monotonic);
                continue;
            }
            var req = readHttpRequest(self.allocator, conn.stream.reader()) catch continue;
            defer req.deinit(self.allocator);
            _ = self.requests_seen.fetchAdd(1, .monotonic);

            if (mode == .return_503) {
                const body = "{\"error\":\"overloaded\"}";
                conn.stream.writer().print(
                    "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                    .{ body.len, body },
                ) catch {};
                continue;
            }
            if (mode == .return_te_chunked) {
                conn.stream.writer().writeAll(
                    "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n2\r\nok\r\n0\r\n\r\n",
                ) catch {};
                continue;
            }
            if (mode == .return_dup_cl) {
                conn.stream.writer().writeAll(
                    "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
                ) catch {};
                continue;
            }
            if (mode == .return_empty_reason) {
                conn.stream.writer().writeAll(
                    "HTTP/1.1 200\r\nContent-Type: application/json\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{\"ok\":true}",
                ) catch {};
                continue;
            }

            if (mode == .return_404) {
                const body = "{\"error\":\"not_found\"}";
                conn.stream.writer().print(
                    "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
                    .{body.len},
                ) catch {};
                if (!std.mem.eql(u8, req.method, "HEAD")) {
                    conn.stream.writer().writeAll(body) catch {};
                }
                continue;
            }

            // Echo worker_id + forwarded headers so tests verify exact upstream wire headers.
            var body = std.ArrayList(u8).init(self.allocator);
            defer body.deinit();
            const bw = body.writer();
            bw.print("{{\"worker_id\":{d},\"path\":", .{self.worker_id}) catch continue;
            std.json.stringify(req.path, .{}, bw) catch continue;
            bw.writeAll(",\"host\":") catch continue;
            std.json.stringify(req.getHeader("host") orelse "", .{}, bw) catch continue;
            bw.writeAll(",\"cookie\":") catch continue;
            std.json.stringify(req.getHeader("cookie") orelse "", .{}, bw) catch continue;
            bw.writeAll(",\"epoch\":") catch continue;
            std.json.stringify(req.getHeader("x-neutr-session-epoch") orelse "", .{}, bw) catch continue;
            bw.writeAll(",\"tier_hash\":") catch continue;
            std.json.stringify(req.getHeader("x-neutr-tier-hash") orelse "", .{}, bw) catch continue;
            bw.writeAll(",\"fallback_compressed\":") catch continue;
            std.json.stringify(req.getHeader("x-neutr-fallback-compressed") orelse "", .{}, bw) catch continue;
            bw.writeAll(",\"te\":") catch continue;
            std.json.stringify(req.getHeader("te") orelse "", .{}, bw) catch continue;
            bw.writeAll(",\"upgrade\":") catch continue;
            std.json.stringify(req.getHeader("upgrade") orelse "", .{}, bw) catch continue;
            bw.writeAll(",\"x_hop\":") catch continue;
            std.json.stringify(req.getHeader("x-hop-secret") orelse "", .{}, bw) catch continue;
            bw.writeByte('}') catch continue;

            conn.stream.writer().print(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
                .{body.items.len},
            ) catch {};
            if (!std.mem.eql(u8, req.method, "HEAD")) {
                conn.stream.writer().writeAll(body.items) catch {};
            }
        }
    }

    fn deinit(self: *MockUpstream) void {
        self.stop.store(true, .release);
        if (self.thread) |th| th.join();
        self.listener.deinit();
        const alloc = self.allocator;
        alloc.destroy(self);
    }
};

fn sendTestHttp(
    allocator: std.mem.Allocator,
    addr: std.net.Address,
    method: []const u8,
    path: []const u8,
    extra_headers: []const u8,
    body: []const u8,
) !HttpResponse {
    var stream = try std.net.tcpConnectToAddress(addr);
    defer stream.close();
    setSocketTimeouts(stream.handle, 5);

    var req = std.ArrayList(u8).init(allocator);
    defer req.deinit();
    const w = req.writer();
    try w.print("{s} {s} HTTP/1.1\r\nHost: 127.0.0.1\r\n", .{ method, path });
    if (extra_headers.len > 0) try w.writeAll(extra_headers);
    try w.print("Content-Length: {d}\r\nConnection: close\r\n\r\n", .{body.len});
    try w.writeAll(body);
    try stream.writeAll(req.items);
    return readHttpResponseEx(allocator, stream.reader(), std.mem.eql(u8, method, "HEAD"), DEFAULT_MAX_HEADER_MS, DEFAULT_MAX_BODY_MS);
}

test "orbital_router_http: :8085 lossless firewall returns 403 and allows stateless traffic" {
    const alloc = std.testing.allocator;
    const up0 = try MockUpstream.start(alloc, 0);
    defer up0.deinit();

    const workers = [_]orbital_router.WorkerHealth{
        .{ .worker_id = 0, .tier = .lossless_8085, .queue_depth_ms = 1.0 },
    };
    const endpoints = [_]BackendEndpoint{
        .{ .worker_id = 0, .address = up0.listener.listen_address },
    };
    var proxy = try OrbitalHttpProxy.init(alloc, .{ .tier = .lossless_8085 }, &workers, &endpoints, .{});
    defer proxy.deinit();
    const srv = try LoopbackProxyServer.start(&proxy);
    defer srv.deinit();

    // 1. /v1/orbital/* rejected with 403 before touching upstream
    {
        var r = try sendTestHttp(alloc, srv.address(), "POST", "/v1/orbital/sessions", "", "{\"session_id\":\"s1\"}");
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 403), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "orbital_forbidden_on_lossless") != null);
    }

    // 2. /v1/chat/completions with orbital_session_id / orb2_splice_blob_id / orb2_system_prefix_end (top-level and extra_body) -> 403
    for ([_][]const u8{
        "{\"orbital_session_id\":\"s1\",\"messages\":[]}",
        "{\"extra_body\":{\"orbital_session_id\":\"s1\"},\"messages\":[]}",
        "{\"orb2_splice_blob_id\":1,\"messages\":[]}",
        "{\"extra_body\":{\"orb2_splice_blob_id\":1},\"messages\":[]}",
        "{\"orb2_system_prefix_end\":16,\"messages\":[]}",
        "{\"extra_body\":{\"orb2_system_prefix_end\":16},\"messages\":[]}",
        "[{\"orb2_splice_blob_id\":1}]",
    }) |body| {
        var r = try sendTestHttp(alloc, srv.address(), "POST", "/v1/chat/completions", "", body);
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 403), r.status);
    }
    try std.testing.expectEqual(@as(u32, 0), up0.requests_seen.load(.acquire));

    // 3. Normal stateless :8085 chat request passes cleanly to lossless upstream
    {
        var r = try sendTestHttp(alloc, srv.address(), "POST", "/v1/chat/completions", "", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expectEqual(@as(u32, 1), up0.requests_seen.load(.acquire));
        try std.testing.expectEqualStrings("0", r.getHeader("x-neutr-routed-worker").?);
        try std.testing.expect(r.getHeader("x-neutr-session-epoch") == null);
    }
}

test "orbital_router_http: Superluminal headers, sticky owner, encoder fallback/409, stale epoch 409, and 503/close failover" {
    const alloc = std.testing.allocator;
    const tier_hash: u64 = 0x4F52425380860001;
    const vit_v1: u64 = 0x1111111122222222;
    const vit_v2: u64 = 0x9999999988888888;

    const up1 = try MockUpstream.start(alloc, 1);
    defer up1.deinit();
    const up2 = try MockUpstream.start(alloc, 2);
    defer up2.deinit();

    const workers = [_]orbital_router.WorkerHealth{
        .{
            .worker_id = 1,
            .tier = .superluminal_8086,
            .tier_magic = orbital_router.ORBITAL_TIER_MAGIC,
            .tier_commit_hash = tier_hash,
            .active_vit_hash = vit_v1,
            .queue_depth_ms = 5.0,
        },
        .{
            .worker_id = 2,
            .tier = .superluminal_8086,
            .tier_magic = orbital_router.ORBITAL_TIER_MAGIC,
            .tier_commit_hash = tier_hash,
            .active_vit_hash = vit_v2,
            .queue_depth_ms = 5.0,
        },
    };
    const endpoints = [_]BackendEndpoint{
        .{ .worker_id = 1, .address = up1.listener.listen_address },
        .{ .worker_id = 2, .address = up2.listener.listen_address },
    };

    var proxy = try OrbitalHttpProxy.init(
        alloc,
        .{ .tier = .superluminal_8086, .expected_tier_commit_hash = tier_hash },
        &workers,
        &endpoints,
        .{},
    );
    defer proxy.deinit();
    const srv = try LoopbackProxyServer.start(&proxy);
    defer srv.deinit();

    // 1. New session with active_vit_hash=vit_v2 routes to worker 2 and injects Epoch + Tier-Hash headers.
    {
        var r = try sendTestHttp(
            alloc,
            srv.address(),
            "POST",
            "/v1/chat/completions",
            "X-Neutr-Active-Vit-Hash: 0x9999999988888888\r\n",
            "{\"orbital_session_id\":\"sess_alpha\",\"messages\":[]}",
        );
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expectEqualStrings("2", r.getHeader("x-neutr-routed-worker").?);
        try std.testing.expectEqualStrings("1", r.getHeader("x-neutr-session-epoch").?);
        try std.testing.expectEqualStrings("0x4f52425380860001", r.getHeader("x-neutr-tier-hash").?);
        try std.testing.expect(r.getHeader("x-neutr-fallback-compressed") == null);
        // Verify upstream actually received the injected headers.
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"worker_id\":2") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"epoch\":\"1\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"tier_hash\":\"0x4f52425380860001\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"fallback_compressed\":\"\"") != null);
    }

    // 2. Sticky owner + encoder mismatch (vit_v1 on owner worker 2, no replica yet):
    //    - require_orb2_splice=false -> stays on worker 2 with X-Neutr-Fallback-Compressed: 1
    //    - require_orb2_splice=true  -> 409 Conflict
    {
        var r = try sendTestHttp(
            alloc,
            srv.address(),
            "POST",
            "/v1/chat/completions",
            "X-Neutr-Active-Vit-Hash: 0x1111111122222222\r\n",
            "{\"orbital_session_id\":\"sess_alpha\",\"require_orb2_splice\":false}",
        );
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expectEqualStrings("2", r.getHeader("x-neutr-routed-worker").?);
        try std.testing.expectEqualStrings("1", r.getHeader("x-neutr-fallback-compressed").?);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"fallback_compressed\":\"1\"") != null);
    }
    {
        var r = try sendTestHttp(
            alloc,
            srv.address(),
            "POST",
            "/v1/chat/completions",
            "X-Neutr-Active-Vit-Hash: 0x1111111122222222\r\n",
            "{\"orbital_session_id\":\"sess_alpha\",\"require_orb2_splice\":true}",
        );
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 409), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "stale_encoder_hash") != null);
    }

    // 3. Register worker 1 as WAL replica and fail owner worker 2 with 503 -> automatic failover to worker 1 (epoch=2)!
    try proxy.markReplica("sess_alpha", 1);
    up2.setBehavior(.return_503);
    {
        var r = try sendTestHttp(
            alloc,
            srv.address(),
            "POST",
            "/v1/orbital/sessions/sess_alpha/append",
            "X-Neutr-Session-Epoch: 1\r\n",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}",
        );
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expectEqualStrings("1", r.getHeader("x-neutr-routed-worker").?);
        try std.testing.expectEqualStrings("2", r.getHeader("x-neutr-session-epoch").?);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"worker_id\":1") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"epoch\":\"2\"") != null);
    }

    // 4. Stale client epoch (1 < current lease epoch 2) -> 409 Conflict!
    {
        var r = try sendTestHttp(
            alloc,
            srv.address(),
            "POST",
            "/v1/orbital/sessions/sess_alpha/append",
            "X-Neutr-Session-Epoch: 1\r\n",
            "{\"messages\":[]}",
        );
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 409), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "stale_epoch") != null);
    }

    // 5. Restore worker 2 healthy, then close worker 1 immediately -> automatic failover back to worker 2 (epoch=3)!
    up2.setBehavior(.ok);
    proxy.setWorkerHealthy(2, true);
    up1.setBehavior(.close_immediately);
    {
        var r = try sendTestHttp(
            alloc,
            srv.address(),
            "POST",
            "/v1/orbital/sessions/sess_alpha/append",
            "X-Neutr-Session-Epoch: 2\r\n",
            "{\"messages\":[]}",
        );
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expectEqualStrings("2", r.getHeader("x-neutr-routed-worker").?);
        try std.testing.expectEqualStrings("3", r.getHeader("x-neutr-session-epoch").?);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"worker_id\":2") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"epoch\":\"3\"") != null);
    }
}

fn sendRawTestBytes(allocator: std.mem.Allocator, addr: std.net.Address, raw: []const u8) !HttpResponse {
    var stream = try std.net.tcpConnectToAddress(addr);
    defer stream.close();
    setSocketTimeouts(stream.handle, 5);
    try stream.writeAll(raw);
    return readHttpResponse(allocator, stream.reader());
}

test "orbital_router_http: HTTP smuggling, empty reason phrase, depth>64, BOM/path firewall, hop-by-hop strip, and SID mismatch" {
    const alloc = std.testing.allocator;

    // 1. Direct parser unit checks (smuggling, CRLF/LF injection, empty reason phrase)
    {
        var fbs = std.io.fixedBufferStream("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n");
        try std.testing.expectError(error.TransferEncodingNotSupported, readHttpRequest(alloc, fbs.reader()));
    }
    {
        var fbs = std.io.fixedBufferStream("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\nhi");
        try std.testing.expectError(error.DuplicateContentLength, readHttpRequest(alloc, fbs.reader()));
    }
    {
        var fbs = std.io.fixedBufferStream("GET /health HTTP/1.1\r\nX-Foo: bar\nX-Injected: evil\r\n\r\n");
        try std.testing.expectError(error.MalformedRequest, readHttpRequest(alloc, fbs.reader()));
    }
    {
        var fbs = std.io.fixedBufferStream("GET /health HTTP/1.1\r\nHost : 127.0.0.1\r\n\r\n");
        try std.testing.expectError(error.MalformedRequest, readHttpRequest(alloc, fbs.reader()));
    }
    {
        var fbs = std.io.fixedBufferStream("GET http://evil.example/v1/orbital HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        try std.testing.expectError(error.MalformedRequest, readHttpRequest(alloc, fbs.reader()));
    }
    {
        var fbs = std.io.fixedBufferStream("HTTP/1.1 200\r\nContent-Length: 2\r\n\r\nok");
        var resp = try readHttpResponse(alloc, fbs.reader());
        defer resp.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 200), resp.status);
        try std.testing.expectEqualStrings("", resp.reason);
        try std.testing.expectEqualStrings("ok", resp.body);
    }
    {
        var fbs = std.io.fixedBufferStream("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n");
        try std.testing.expectError(error.UnsupportedTransferEncoding, readHttpResponse(alloc, fbs.reader()));
    }
    {
        var fbs = std.io.fixedBufferStream("HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\nok");
        try std.testing.expectError(error.DuplicateContentLength, readHttpResponse(alloc, fbs.reader()));
    }
    {
        var fbs = std.io.fixedBufferStream("HTTP/1.1 200 OK\r\nX-A: 1\nX-B: 2\r\nContent-Length: 0\r\n\r\n");
        try std.testing.expectError(error.MalformedResponse, readHttpResponse(alloc, fbs.reader()));
    }

    // 2. End-to-end :8085 lossless hardening (BOM, non-object JSON, path evasions, depth>64, TE/CL smuggling)
    const up0 = try MockUpstream.start(alloc, 0);
    defer up0.deinit();
    const workers85 = [_]orbital_router.WorkerHealth{
        .{ .worker_id = 0, .tier = .lossless_8085, .queue_depth_ms = 1.0 },
    };
    const endpoints85 = [_]BackendEndpoint{
        .{ .worker_id = 0, .address = up0.listener.listen_address },
    };
    var proxy85 = try OrbitalHttpProxy.init(alloc, .{ .tier = .lossless_8085 }, &workers85, &endpoints85, .{});
    defer proxy85.deinit();
    const srv85 = try LoopbackProxyServer.start(&proxy85);
    defer srv85.deinit();

    // Transfer-Encoding rejected (501), duplicate Content-Length rejected (400), bare LF rejected (400)
    {
        var r = try sendRawTestBytes(alloc, srv85.address(), "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n");
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 501), r.status);
    }
    {
        var r = try sendRawTestBytes(alloc, srv85.address(), "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}");
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 400), r.status);
    }
    {
        var r = try sendRawTestBytes(alloc, srv85.address(), "GET /health HTTP/1.1\r\nX-Foo: a\nX-Inject: b\r\nContent-Length: 0\r\n\r\n");
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 400), r.status);
    }

    // JSON nesting depth > 64 rejected with 400
    {
        const deep_body = ("{\"a\":" ** 65) ++ "1" ++ ("}" ** 65);
        var r = try sendTestHttp(alloc, srv85.address(), "POST", "/v1/chat/completions", "", deep_body);
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 400), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "json_depth_exceeded") != null);
    }

    // UTF-8 BOM + orbital_session_id and non-object JSON mentioning orbital_session_id -> 403 fail-closed
    {
        var r = try sendTestHttp(alloc, srv85.address(), "POST", "/v1/chat/completions", "", "\xEF\xBB\xBF{\"orbital_session_id\":\"s1\",\"messages\":[]}");
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 403), r.status);
    }
    {
        var r = try sendTestHttp(alloc, srv85.address(), "POST", "/v1/chat/completions", "", "[{\"orbital_session_id\":\"s1\"}]");
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 403), r.status);
    }

    // Path-traversal and normalization evasions on :8085 -> 403
    for ([_][]const u8{
        "//v1/orbital/sessions",
        "/v1/./orbital/sessions",
        "/v1/chat/../orbital/sessions",
        "/V1/ORBITAL/sessions",
        "/v1%2forbital/sessions",
        "/v1/%2e/orbital/sessions",
        "/v1/%6frbital/sessions",
    }) |evasive_path| {
        var r = try sendTestHttp(alloc, srv85.address(), "GET", evasive_path, "", "");
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 403), r.status);
    }
    try std.testing.expectEqual(@as(u32, 0), up0.requests_seen.load(.acquire));

    // Upstream response smuggling (TE & dup CL -> 502) and empty reason phrase (200)
    up0.setBehavior(.return_te_chunked);
    {
        var r = try sendTestHttp(alloc, srv85.address(), "POST", "/v1/chat/completions", "", "{\"messages\":[]}");
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 502), r.status);
    }
    up0.setBehavior(.return_dup_cl);
    {
        var r = try sendTestHttp(alloc, srv85.address(), "POST", "/v1/chat/completions", "", "{\"messages\":[]}");
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 502), r.status);
    }
    up0.setBehavior(.return_empty_reason);
    {
        var r = try sendTestHttp(alloc, srv85.address(), "POST", "/v1/chat/completions", "", "{\"messages\":[]}");
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expectEqualStrings("{\"ok\":true}", r.body);
    }

    // Hop-by-hop headers (TE, Upgrade, and Connection-listed header) are stripped before forwarding
    up0.setBehavior(.ok);
    {
        var r = try sendTestHttp(
            alloc,
            srv85.address(),
            "POST",
            "/v1/chat/completions",
            "TE: trailers\r\nUpgrade: h2c\r\nConnection: keep-alive, X-Hop-Secret\r\nX-Hop-Secret: leakme\r\n",
            "{\"messages\":[]}",
        );
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"te\":\"\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"upgrade\":\"\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"x_hop\":\"\"") != null);
    }

    // 3. :8086 path/body orbital_session_id mismatch -> 400
    const tier_hash: u64 = 0x4F52425380860001;
    const up1 = try MockUpstream.start(alloc, 1);
    defer up1.deinit();
    const workers86 = [_]orbital_router.WorkerHealth{
        .{
            .worker_id = 1,
            .tier = .superluminal_8086,
            .tier_magic = orbital_router.ORBITAL_TIER_MAGIC,
            .tier_commit_hash = tier_hash,
            .queue_depth_ms = 2.0,
        },
    };
    const endpoints86 = [_]BackendEndpoint{
        .{ .worker_id = 1, .address = up1.listener.listen_address },
    };
    var proxy86 = try OrbitalHttpProxy.init(
        alloc,
        .{ .tier = .superluminal_8086, .expected_tier_commit_hash = tier_hash },
        &workers86,
        &endpoints86,
        .{},
    );
    defer proxy86.deinit();
    const srv86 = try LoopbackProxyServer.start(&proxy86);
    defer srv86.deinit();

    {
        var r = try sendTestHttp(
            alloc,
            srv86.address(),
            "POST",
            "/v1/orbital/sessions/sess_path/append",
            "",
            "{\"orbital_session_id\":\"sess_body\",\"messages\":[]}",
        );
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 400), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "session_id_mismatch") != null);
        try std.testing.expectEqual(@as(u32, 0), up1.requests_seen.load(.acquire));
    }
}

test "orbital_router_http: HEAD pass-through, evasion hardening, invalid epoch, lease lifecycle, and auth" {
    const alloc = std.testing.allocator;
    const tier_hash: u64 = 0x4F52425380860001;

    // 1. :8085 triple-%2525, matrix ';', repeated BOM, and \u escape fallback -> 403
    const up85 = try MockUpstream.start(alloc, 0);
    defer up85.deinit();
    const w85 = [_]orbital_router.WorkerHealth{.{ .worker_id = 0, .tier = .lossless_8085 }};
    const ep85 = [_]BackendEndpoint{.{ .worker_id = 0, .address = up85.listener.listen_address }};
    var p85 = try OrbitalHttpProxy.init(alloc, .{ .tier = .lossless_8085 }, &w85, &ep85, .{});
    defer p85.deinit();
    const s85 = try LoopbackProxyServer.start(&p85);
    defer s85.deinit();

    for ([_][]const u8{
        "/v1/%25256frbital/sessions",
        "/v1/chat;param/completions",
        "/v1/orbital;x=1/sessions",
        "/v1/chat%3bfoo",
    }) |ev_path| {
        var r = try sendTestHttp(alloc, s85.address(), "GET", ev_path, "", "");
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 403), r.status);
    }
    {
        // Repeated UTF-8 BOM + orbital_session_id -> 403
        var r = try sendTestHttp(alloc, s85.address(), "POST", "/v1/chat/completions", "", "\xEF\xBB\xBF\xEF\xBB\xBF{\"orbital_session_id\":\"s1\"}");
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 403), r.status);
    }
    {
        // Malformed/non-object JSON with \u006f unicode escape -> 403 fail-closed
        var r = try sendTestHttp(alloc, s85.address(), "POST", "/v1/chat/completions", "", "[{\"\\u006frbital_session_id\":\"s1\"}]");
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 403), r.status);
    }
    try std.testing.expectEqual(@as(u32, 0), up85.requests_seen.load(.acquire));

    // 2. HEAD pass-through preserves upstream Content-Length, writes 0 body bytes, never blackholes worker,
    //    and overwrites Host + strips Cookie!
    {
        var r = try sendTestHttp(alloc, s85.address(), "HEAD", "/v1/models", "Cookie: sid=secret\r\n", "");
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expectEqual(@as(usize, 0), r.body.len);
        try std.testing.expect(r.content_length_hdr != null and r.content_length_hdr.? > 0);
        try std.testing.expect(p85.workers[0].healthy);
    }
    {
        var r = try sendTestHttp(alloc, s85.address(), "GET", "/v1/models", "Cookie: sid=secret\r\n", "");
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"cookie\":\"\"") != null);
        var expected_host_buf: [64]u8 = undefined;
        const expected_host = try std.fmt.bufPrint(&expected_host_buf, "\"host\":\"{}\"", .{up85.listener.listen_address});
        try std.testing.expect(std.mem.indexOf(u8, r.body, expected_host) != null);
    }

    // 3. :8086 auth enforcement, strict base-10 epoch validation, duplicate headers, session_id mismatch,
    //    encoded path pinning, lease rollback on 404, and lease removal on DELETE 200!
    const up1 = try MockUpstream.start(alloc, 1);
    defer up1.deinit();
    const w86 = [_]orbital_router.WorkerHealth{.{
        .worker_id = 1,
        .tier = .superluminal_8086,
        .tier_magic = orbital_router.ORBITAL_TIER_MAGIC,
        .tier_commit_hash = tier_hash,
        .queue_depth_ms = 2.0,
    }};
    const ep86 = [_]BackendEndpoint{.{ .worker_id = 1, .address = up1.listener.listen_address }};
    const valid_keys = [_][]const u8{"sk-proxy-user"};
    const admin_keys = [_][]const u8{"sk-proxy-admin"};
    var p86 = try OrbitalHttpProxy.init(
        alloc,
        .{
            .tier = .superluminal_8086,
            .expected_tier_commit_hash = tier_hash,
            .valid_keys = &valid_keys,
            .admin_keys = &admin_keys,
        },
        &w86,
        &ep86,
        .{},
    );
    defer p86.deinit();
    const s86 = try LoopbackProxyServer.start(&p86);
    defer s86.deinit();

    // Unauthorized -> 401
    {
        var r = try sendTestHttp(alloc, s86.address(), "GET", "/health", "", "");
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 401), r.status);
    }
    {
        var r = try sendTestHttp(alloc, s86.address(), "GET", "/health", "Authorization: Bearer wrong\r\n", "");
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 401), r.status);
    }
    // Valid Bearer and X-Admin-Key -> 200
    {
        var r = try sendTestHttp(alloc, s86.address(), "GET", "/health", "Authorization: Bearer sk-proxy-user\r\n", "");
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 200), r.status);
    }
    {
        var r = try sendTestHttp(alloc, s86.address(), "GET", "/health", "X-Admin-Key: sk-proxy-admin\r\n", "");
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 200), r.status);
    }

    // Invalid X-Neutr-Session-Epoch (hex / garbage) -> 400
    {
        var r = try sendTestHttp(
            alloc,
            s86.address(),
            "POST",
            "/v1/orbital/sessions/s_ep/append",
            "Authorization: Bearer sk-proxy-user\r\nX-Neutr-Session-Epoch: 0x10\r\n",
            "{}",
        );
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 400), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "invalid_epoch") != null);
    }
    // Duplicate Authorization header -> 400
    {
        var r = try sendTestHttp(
            alloc,
            s86.address(),
            "GET",
            "/health",
            "Authorization: Bearer sk-proxy-user\r\nAuthorization: Bearer sk-proxy-user\r\n",
            "",
        );
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 400), r.status);
    }
    // X-Neutr-Session-Id vs JSON session_id mismatch on POST /v1/orbital/sessions -> 400
    {
        var r = try sendTestHttp(
            alloc,
            s86.address(),
            "POST",
            "/v1/orbital/sessions",
            "Authorization: Bearer sk-proxy-user\r\nX-Neutr-Session-Id: sess_hdr\r\n",
            "{\"session_id\":\"sess_json\"}",
        );
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 400), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "session_id_mismatch") != null);
    }
    // Upstream 404 rolls back brand-new lease so ghost session never pollutes lease table
    up1.setBehavior(.return_404);
    {
        var r = try sendTestHttp(
            alloc,
            s86.address(),
            "POST",
            "/v1/orbital/sessions/ghost_sid/append",
            "Authorization: Bearer sk-proxy-user\r\n",
            "{}",
        );
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 404), r.status);
        try std.testing.expect(!p86.router.leases.contains("ghost_sid"));
    }
    // Single-percent-encoded path pins lease canonically, and DELETE 200 removes lease cleanly!
    up1.setBehavior(.ok);
    {
        var r = try sendTestHttp(
            alloc,
            s86.address(),
            "POST",
            "/v1/%6frbital/sessions/sess_pin/append",
            "Authorization: Bearer sk-proxy-user\r\n",
            "{}",
        );
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(p86.router.leases.contains("sess_pin"));
    }
    {
        var r = try sendTestHttp(
            alloc,
            s86.address(),
            "DELETE",
            "/v1/orbital/sessions/sess_pin",
            "Authorization: Bearer sk-proxy-user\r\n",
            "",
        );
        defer r.deinit(alloc);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(!p86.router.leases.contains("sess_pin"));
    }
}
