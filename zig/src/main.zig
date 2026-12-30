// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Native Zig OpenAI-Compatible HTTP/SSE Inference Server for NeuTR Strata Qwen3.8-Flash-Next.
// Thin orchestrator delegating HTTP/SSE/auth/CLI to `server_http_common.zig`, backend
// health/stats contract to `engine_vtable.zig` / `qwen_vtable.zig`, CLI/policy/resolution
// to `cli_config.zig`, and route handlers to `admin_routes.zig`, `openai_routes.zig`, and
// `anthropic_routes.zig`.
const std = @import("std");
const builtin = @import("builtin");

const http_common = @import("server_http_common.zig");
const engine_vtable = @import("engine_vtable.zig");
const qwen_vtable = @import("qwen_vtable.zig");
const server_ctx = @import("server_ctx.zig");
const cli_config = @import("cli_config.zig");
const admin_routes = @import("admin_routes.zig");
const openai_routes = @import("openai_routes.zig");
const anthropic_routes = @import("anthropic_routes.zig");
const orbital_routes = @import("orbital_routes.zig");
const orbital_sessions = @import("glimmer_orbital_sessions.zig");

const cabi = @import("cabi.zig");
const splines = @import("splines.zig");
const nvfp4 = @import("nvfp4_loader.zig");
const tok_mod = @import("tokenizer.zig");
const tool_gram = @import("tool_grammar.zig");
const vision_mod = @import("vision.zig");
const eng_mod = @import("engine.zig");
const anthropic = @import("anthropic.zig");
const nvme_pck = @import("nvme_prefix_cache.zig");
const grace_soc = @import("grace_soc.zig");
const grace_corpus = @import("grace_corpus_sam.zig");
const batch_affinity = @import("batch_affinity.zig");
const disagg = @import("disagg_handoff.zig");
const glimmer_srv = @import("glimmer_server.zig");
const glimmer_tpl = @import("glimmer_template.zig");
const glimmer_tok = @import("glimmer_tokenizer_compat.zig");
const glimmer_seg_cache = @import("glimmer_segment_cache.zig");
const glimmer_grace = @import("glimmer_grace_spec.zig");
const glimmer_orbital = @import("glimmer_orbital_qsa.zig");
const glimmer_radix = @import("glimmer_radix_prefix.zig");
const glimmer_wave5 = @import("glimmer_wave5_bridge.zig");
const glimmer_grammar_pda = @import("glimmer_grammar_pda.zig");
const glimmer_api_v2 = @import("glimmer_api_v2_wire.zig");
const glimmer_wave8 = @import("glimmer_wave8_bridge.zig");
const glimmer_chunked_sched = @import("glimmer_chunked_scheduler.zig");
const j3_somatic = @import("j3_somatic.zig");
const model_registry = @import("model_registry.zig");
const hyperdrive = @import("hyperdrive.zig");
const agent_feed = @import("agent_feed.zig");
const json_util = @import("json_util.zig");
const tool_shield = @import("tool_id_shield.zig");
const agent_pb = @import("agent_park_branch.zig");

// Force inclusion of unit tests across all modules on `zig build test`
comptime {
    _ = http_common;
    _ = engine_vtable;
    _ = qwen_vtable;
    _ = server_ctx;
    _ = cli_config;
    _ = admin_routes;
    _ = openai_routes;
    _ = anthropic_routes;
    _ = cabi;
    _ = splines;
    _ = nvfp4;
    _ = tok_mod;
    _ = tool_gram;
    _ = vision_mod;
    _ = eng_mod;
    _ = anthropic;
    _ = nvme_pck;
    _ = grace_soc;
    _ = grace_corpus;
    _ = batch_affinity;
    _ = disagg;
    _ = glimmer_srv;
    _ = glimmer_tpl;
    _ = glimmer_tok;
    _ = glimmer_seg_cache;
    _ = glimmer_grace;
    _ = glimmer_orbital;
    _ = @import("glimmer_orbital_lazy.zig");
    _ = orbital_sessions;
    _ = orbital_routes;
    _ = @import("glimmer_orbital_orb2.zig");
    _ = @import("glimmer_orbital_embedder.zig");
    _ = @import("glimmer_orbital_persist.zig");
    _ = @import("orbital_router.zig");
    _ = @import("orbital_router_http.zig");
    _ = @import("qwen_orbital_live.zig");
    _ = @import("glimmer_orbital_dvec.zig");
    _ = glimmer_radix;
    _ = glimmer_wave5;
    _ = glimmer_grammar_pda;
    _ = glimmer_api_v2;
    _ = glimmer_wave8;
    _ = @import("glimmer_mflash_io.zig");
    _ = glimmer_chunked_sched;
    _ = j3_somatic;
    _ = model_registry;
    _ = hyperdrive;
    _ = agent_feed;
    _ = json_util;
    _ = tool_shield;
    _ = agent_pb;
    _ = @import("grammar_request.zig");
    _ = @import("grammar_regex.zig");
    _ = @import("grammar_cfg.zig");
    _ = @import("grammar_json_schema.zig");
    _ = @import("grammar_mailbox_worker.zig");
}

// Re-export public API surface previously defined in `main.zig`
pub const verifyBearerAuth = server_ctx.verifyBearerAuth;
pub const AdminAuthResult = server_ctx.AdminAuthResult;
pub const verifyAdminAuth = server_ctx.verifyAdminAuth;
pub const loadFirstKeyLine = server_ctx.loadFirstKeyLine;
pub const parseBoolValue = server_ctx.parseBoolValue;
pub const parseHeaderTruthy = server_ctx.parseHeaderTruthy;
pub const RequestMetaHeaders = server_ctx.RequestMetaHeaders;
pub const ResolvedAgentMeta = server_ctx.ResolvedAgentMeta;
pub const resolveAgentRequestMeta = server_ctx.resolveAgentRequestMeta;
pub const PriorityError = server_ctx.PriorityError;
pub const resolveRequestPriority = server_ctx.resolveRequestPriority;
pub const SanitizedToolMessages = server_ctx.SanitizedToolMessages;
pub const sanitizeToolRoleMessages = server_ctx.sanitizeToolRoleMessages;
pub const ResolvedReasoning = server_ctx.ResolvedReasoning;
pub const normalizeReasoningEffortForStyle = server_ctx.normalizeReasoningEffortForStyle;
pub const normalizeReasoningEffort = server_ctx.normalizeReasoningEffort;
pub const resolveReasoningOptionsForStyle = server_ctx.resolveReasoningOptionsForStyle;
pub const resolveReasoningOptions = server_ctx.resolveReasoningOptions;

pub const writeSchedulerPriorityHealthField = admin_routes.writeSchedulerPriorityHealthField;
pub const writeGcpuOsHealthField = admin_routes.writeGcpuOsHealthField;
pub const writeFernDualBankHealthField = admin_routes.writeFernDualBankHealthField;

pub const Wave5CliError = cli_config.Wave5CliError;
pub const Wave5CliOptions = cli_config.Wave5CliOptions;
pub const validateWave5CliPolicy = cli_config.validateWave5CliPolicy;
pub const resolveAdaptiveBatchDraftK = cli_config.resolveAdaptiveBatchDraftK;
pub const GLIMMER_WEIGHTS_MIB = cli_config.GLIMMER_WEIGHTS_MIB;
pub const GLIMMER_RUNTIME_HEADROOM_MIB = cli_config.GLIMMER_RUNTIME_HEADROOM_MIB;
pub const GLIMMER_KV_NVFP4_BYTES_PER_TOK = cli_config.GLIMMER_KV_NVFP4_BYTES_PER_TOK;
pub const GLIMMER_KV_KIVI2_BYTES_PER_TOK = cli_config.GLIMMER_KV_KIVI2_BYTES_PER_TOK;
pub const GLIMMER_KV_KEEPKV20_BYTES_PER_TOK = cli_config.GLIMMER_KV_KEEPKV20_BYTES_PER_TOK;
pub const GLIMMER_MAX_POS_EMBED = cli_config.GLIMMER_MAX_POS_EMBED;
pub const AutoSizeResult = cli_config.AutoSizeResult;
pub const resolveEffectiveVmmKv = cli_config.resolveEffectiveVmmKv;
pub const resolveEffectiveMaxSlots = cli_config.resolveEffectiveMaxSlots;
pub const ParsedMaxContext = cli_config.ParsedMaxContext;
pub const ParsedKvMode = cli_config.ParsedKvMode;
pub const parseMaxContextArg = cli_config.parseMaxContextArg;
pub const parseKvModeArg = cli_config.parseKvModeArg;
pub const autoSizeForVramMiB = cli_config.autoSizeForVramMiB;
pub const detectDeviceVramMiB = cli_config.detectDeviceVramMiB;
pub const parseVideoMaxTokens = cli_config.parseVideoMaxTokens;
pub const resolveDefaultVideoMaxTokens = cli_config.resolveDefaultVideoMaxTokens;
pub const resolveDefaultVisionMode = cli_config.resolveDefaultVisionMode;
pub const detectGlimmerModelType = cli_config.detectGlimmerModelType;
pub const CliLaunchInputs = cli_config.CliLaunchInputs;
pub const ResolvedCliLaunch = cli_config.ResolvedCliLaunch;
pub const CliResolveError = cli_config.CliResolveError;
pub const validateLossyModelQuantPolicy = cli_config.validateLossyModelQuantPolicy;
pub const resolveCliLaunchConfig = cli_config.resolveCliLaunchConfig;

var g_shutdown_requested = std.atomic.Value(bool).init(false);

fn handleSignal(_: c_int) callconv(.c) void {
    g_shutdown_requested.store(true, .release);
}

fn installSignalHandlers() void {
    if (builtin.os.tag == .linux or builtin.os.tag == .macos) {
        const sa = std.posix.Sigaction{
            .handler = .{ .handler = handleSignal },
            .mask = std.posix.empty_sigset,
            .flags = 0,
        };
        std.posix.sigaction(std.posix.SIG.TERM, &sa, null);
        std.posix.sigaction(std.posix.SIG.INT, &sa, null);
        const sa_ign = std.posix.Sigaction{
            .handler = .{ .handler = std.posix.SIG.IGN },
            .mask = std.posix.empty_sigset,
            .flags = 0,
        };
        std.posix.sigaction(std.posix.SIG.PIPE, &sa_ign, null);
    }
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

fn trimGlibcHeap() void {
    if (comptime builtin.target.abi.isGnu()) {
        const c_malloc = struct {
            extern "c" fn malloc_trim(pad: usize) c_int;
        };
        _ = c_malloc.malloc_trim(0);
    }
}

// -----------------------------------------------------------------------------
// Auto-locate compiled libstrata_qwen38_cuda.so (or CPU .so/.dylib)
// -----------------------------------------------------------------------------

extern "c" fn geteuid() std.posix.uid_t;

fn currentEuid() std.posix.uid_t {
    if (builtin.os.tag == .linux) return std.os.linux.geteuid();
    return geteuid();
}

fn pickTrustedStrataLibInDir(
    allocator: std.mem.Allocator,
    cache_dir: []const u8,
    prefixes: []const []const u8,
    ext: []const u8,
) !?[]u8 {
    const euid = currentEuid();
    const dir_fd = std.posix.open(
        cache_dir,
        .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true },
        0,
    ) catch return null;
    var dir = std.fs.Dir{ .fd = dir_fd };
    defer dir.close();

    const dir_st = std.posix.fstat(dir_fd) catch return null;
    if (!std.posix.S.ISDIR(dir_st.mode)) return null;
    if (dir_st.uid != euid) return null;
    if ((dir_st.mode & 0o022) != 0) return null;

    var best_name: ?[]u8 = null;
    errdefer if (best_name) |old| allocator.free(old);
    var best_mtime: i128 = std.math.minInt(i128);
    var it = dir.iterate();
    while (try it.next()) |entry| {
        if (entry.kind != .file and entry.kind != .unknown) continue;
        var matched_prefix = false;
        for (prefixes) |prefix| {
            if (std.mem.startsWith(u8, entry.name, prefix)) {
                matched_prefix = true;
                break;
            }
        }
        if (!matched_prefix or !std.mem.endsWith(u8, entry.name, ext)) continue;

        const file_fd = std.posix.openat(
            dir_fd,
            entry.name,
            .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true, .CLOEXEC = true },
            0,
        ) catch continue;
        defer std.posix.close(file_fd);
        const st = std.posix.fstat(file_fd) catch continue;
        if (!std.posix.S.ISREG(st.mode)) continue;
        if (st.uid != euid) continue;
        if ((st.mode & 0o022) != 0) continue;

        const f = std.fs.File{ .handle = file_fd };
        const fst = f.stat() catch continue;
        if (fst.mtime > best_mtime) {
            best_mtime = fst.mtime;
            if (best_name) |old| allocator.free(old);
            best_name = try allocator.dupe(u8, entry.name);
        }
    }
    if (best_name) |bn| {
        defer allocator.free(bn);
        return try std.fs.path.join(allocator, &.{ cache_dir, bn });
    }
    return null;
}

fn findStrataLibrary(allocator: std.mem.Allocator, explicit_path: ?[]const u8, cpu_mode: bool) ![]u8 {
    if (explicit_path) |p| {
        if (p.len > 0) return try allocator.dupe(u8, p);
    }
    const ext = if (builtin.os.tag == .macos) ".dylib" else ".so";
    // Canonical primary library name is `libstrata_qwen38_cuda`; `libstrata_qwen4_*`
    // entries are retained strictly as backward-compatibility fallbacks.
    const cand_stems: []const []const u8 = if (cpu_mode)
        &.{"libstrata_qwen38_cpu"}
    else
        &.{ "libstrata_qwen38_cuda", "libstrata_qwen4_cuda", "libstrata_qwen38_hip", "libstrata_qwen4_hip" };

    // Check relative to executable and system install dirs only (never probe untrusted CWD for `.so` hijack).
    const exe_dir_opt: ?[]u8 = std.fs.selfExeDirPathAlloc(allocator) catch null;
    defer if (exe_dir_opt) |ed| allocator.free(ed);

    for (cand_stems) |stem| {
        const base_name = try std.fmt.allocPrint(allocator, "{s}{s}", .{ stem, ext });
        defer allocator.free(base_name);
        if (exe_dir_opt) |exe_dir| {
            const rels = [_][]const u8{
                ".",
                "../lib/neutr",
                "../engines/qwen",
                "../../engines/qwen",
                "../../../engines/qwen",
                "..",
                "../..",
                "../../..",
            };
            for (rels) |rel| {
                const p = std.fs.path.resolve(allocator, &.{ exe_dir, rel, base_name }) catch continue;
                if (cabi.isTrustedLibraryFile(p)) return p;
                allocator.free(p);
            }
        }
        for ([_][]const u8{ "/usr/local/lib/neutr", "/usr/lib/neutr" }) |sys_dir| {
            const p = std.fs.path.join(allocator, &.{ sys_dir, base_name }) catch continue;
            if (cabi.isTrustedLibraryFile(p)) return p;
            allocator.free(p);
        }
    }

    // Fallback: newest strictly verified .so in user-owned cache dir.
    // Prefer $XDG_RUNTIME_DIR/neutr_strata_cache, then $HOME/.cache/neutr_strata_cache,
    // and only then /tmp/neutr_strata_cache (all verified uid==euid, mode&0o022==0, O_NOFOLLOW, S_IFREG).
    const prefixes: []const []const u8 = if (cpu_mode)
        &.{"libstrata_qwen38_cpu_"}
    else
        &.{ "libstrata_qwen38_cuda_", "libstrata_qwen4_cuda_" };

    var cand_dirs = std.ArrayList([]u8).init(allocator);
    defer {
        for (cand_dirs.items) |d| allocator.free(d);
        cand_dirs.deinit();
    }
    if (http_common.envStr("XDG_RUNTIME_DIR")) |xdg| {
        if (xdg.len > 0 and xdg[0] == '/') {
            const p = try std.fs.path.join(allocator, &.{ xdg, "neutr_strata_cache" });
            try cand_dirs.append(p);
        }
    }
    if (http_common.envStr("HOME")) |home| {
        if (home.len > 0 and home[0] == '/') {
            const p = try std.fs.path.join(allocator, &.{ home, ".cache", "neutr_strata_cache" });
            try cand_dirs.append(p);
        }
    }
    try cand_dirs.append(try allocator.dupe(u8, "/tmp/neutr_strata_cache"));

    for (cand_dirs.items) |cache_dir| {
        if (try pickTrustedStrataLibInDir(allocator, cache_dir, prefixes, ext)) |found| {
            return found;
        }
    }
    return error.StrataLibNotFound;
}

// -----------------------------------------------------------------------------
// HTTP/1.1 + SSE Router (delegating parsing/framing/auth to server_http_common)
// -----------------------------------------------------------------------------

const QWEN_MAX_CONNS: usize = glimmer_srv.MAX_CONNS;
const QWEN_SOCKET_TIMEOUT_SEC: i64 = glimmer_srv.SOCKET_TIMEOUT_SEC;
var g_qwen_active_conns = std.atomic.Value(usize).init(0);

fn tryAcquireQwenConnSlot() bool {
    var cur = g_qwen_active_conns.load(.acquire);
    while (cur < QWEN_MAX_CONNS) {
        if (g_qwen_active_conns.cmpxchgWeak(cur, cur + 1, .acq_rel, .acquire)) |actual| {
            cur = actual;
        } else {
            return true;
        }
    }
    return false;
}

fn releaseQwenConnSlot() void {
    _ = g_qwen_active_conns.fetchSub(1, .acq_rel);
}

fn validateRawHttpHeaders(req_line: []const u8, raw_headers: []const u8) !void {
    for (req_line) |c| {
        if (c == '\r' or c == '\n' or c == 0) return error.MalformedHttpHeader;
    }
    if (raw_headers.len == 0) return;
    var seen_cl = false;
    var seen_auth = false;
    var seen_admin_key = false;
    var lines = std.mem.splitSequence(u8, raw_headers, "\r\n");
    while (lines.next()) |line| {
        if (line.len == 0) return error.MalformedHttpHeader;
        for (line) |c| {
            if (c == '\r' or c == '\n' or c == 0) return error.MalformedHttpHeader;
        }
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse return error.MalformedHttpHeader;
        const name = line[0..colon];
        if (name.len == 0) return error.MalformedHttpHeader;
        // RFC 7230 §3.2.4: reject whitespace or control chars in field-name (including before ':').
        for (name) |c| {
            if (c <= 0x20 or c >= 0x7f or c == ':') return error.MalformedHttpHeader;
        }
        if (std.ascii.eqlIgnoreCase(name, "content-length")) {
            if (seen_cl) return error.DuplicateHttpHeader;
            seen_cl = true;
        } else if (std.ascii.eqlIgnoreCase(name, "authorization")) {
            if (seen_auth) return error.DuplicateHttpHeader;
            seen_auth = true;
        } else if (std.ascii.eqlIgnoreCase(name, "x-admin-key")) {
            if (seen_admin_key) return error.DuplicateHttpHeader;
            seen_admin_key = true;
        }
    }
}

fn hasTransferEncodingHeader(raw_headers: []const u8) bool {
    return http_common.findHeaderValue(raw_headers, "transfer-encoding") != null;
}

fn handleConnection(ctx: *server_ctx.ServerCtx, conn: std.net.Server.Connection) void {
    defer {
        conn.stream.close();
        releaseQwenConnSlot();
    }
    const tv = std.posix.timeval{ .sec = QWEN_SOCKET_TIMEOUT_SEC, .usec = 0 };
    std.posix.setsockopt(conn.stream.handle, std.posix.SOL.SOCKET, std.posix.SO.RCVTIMEO, std.mem.asBytes(&tv)) catch {};
    std.posix.setsockopt(conn.stream.handle, std.posix.SOL.SOCKET, std.posix.SO.SNDTIMEO, std.mem.asBytes(&tv)) catch {};
    const allocator = ctx.allocator;

    var hdr_buf = std.ArrayList(u8).init(allocator);
    defer hdr_buf.deinit();
    var tmp: [4096]u8 = undefined;
    var header_end: ?usize = null;

    while (hdr_buf.items.len < 65536) {
        const n = conn.stream.read(&tmp) catch return;
        if (n == 0) return;
        hdr_buf.appendSlice(tmp[0..n]) catch return;
        if (std.mem.indexOf(u8, hdr_buf.items, "\r\n\r\n")) |idx| {
            header_end = idx;
            break;
        }
    }
    const hend = header_end orelse return;
    const hdr_text = hdr_buf.items[0..hend];
    const body_pref = hdr_buf.items[hend + 4 ..];

    const first_eol = std.mem.indexOf(u8, hdr_text, "\r\n") orelse hdr_text.len;
    const req_line = hdr_text[0..first_eol];
    const raw_headers = if (first_eol < hdr_text.len) hdr_text[first_eol + 2 ..] else "";

    var rl_it = std.mem.tokenizeScalar(u8, req_line, ' ');
    const method = rl_it.next() orelse return;
    const raw_target = rl_it.next() orelse return;

    const qmark = std.mem.indexOfScalar(u8, raw_target, '?') orelse raw_target.len;
    var path = raw_target[0..qmark];
    while (path.len > 1 and path[path.len - 1] == '/') path = path[0 .. path.len - 1];

    const writer = conn.stream.writer();
    validateRawHttpHeaders(req_line, raw_headers) catch {
        server_ctx.sendErrorJson(allocator, writer, 400, "Malformed or duplicate HTTP headers", "invalid_request_error") catch {};
        return;
    };
    if (hasTransferEncodingHeader(raw_headers)) {
        server_ctx.sendErrorJson(allocator, writer, 501, "Transfer-Encoding is not supported on this endpoint", "invalid_request_error") catch {};
        return;
    }
    const content_len: usize = (http_common.parseContentLength(raw_headers) catch {
        server_ctx.sendErrorJson(allocator, writer, 400, "Invalid or conflicting Content-Length header", "invalid_request_error") catch {};
        return;
    }) orelse 0;

    const auth_hdr = http_common.findHeaderValue(raw_headers, "authorization");
    const x_api_key_hdr = http_common.findHeaderValue(raw_headers, "x-api-key");
    const x_admin_key_hdr = http_common.findHeaderValue(raw_headers, "x-admin-key");
    const expect_continue = if (http_common.findHeaderValue(raw_headers, "expect")) |v|
        std.ascii.eqlIgnoreCase(v, "100-continue")
    else
        false;
    const req_hdrs = server_ctx.parseRequestMetaHeaders(raw_headers);

    if (ctx.disagg_adapter) |*adapter| {
        if (disagg.tryHandleDisaggRoute(
            allocator,
            .{
                .method = method,
                .path = path,
                .auth_header = auth_hdr,
                .content_len = content_len,
                .expect_continue = expect_continue,
                .body_pref = body_pref,
            },
            conn.stream.reader(),
            writer,
            ctx.admin_keys,
            adapter,
            &ctx.disagg_stats,
        )) return;
    }

    if (ctx.board) |b| {
        if (agent_feed.tryHandleBoardRoute(
            allocator,
            .{
                .method = method,
                .raw_target = raw_target,
                .path = path,
                .auth_header = auth_hdr,
                .content_len = content_len,
                .expect_continue = expect_continue,
                .body_pref = body_pref,
            },
            conn.stream.reader(),
            writer,
            ctx.valid_keys,
            b,
        )) return;
    }

    if (orbital_routes.tryHandleOrbitalSessionRoute(
        allocator,
        ctx,
        .{
            .method = method,
            .raw_target = raw_target,
            .path = path,
            .auth_header = auth_hdr,
            .x_admin_key = x_admin_key_hdr,
            .content_len = content_len,
            .expect_continue = expect_continue,
            .body_pref = body_pref,
        },
        conn.stream.reader(),
        writer,
    )) return;

    if (admin_routes.tryHandleGcpuOsRoute(
        allocator,
        ctx,
        conn,
        writer,
        method,
        path,
        auth_hdr,
        content_len,
        expect_continue,
        body_pref,
    )) return;

    if (admin_routes.tryHandlePrefillRoute(
        allocator,
        ctx,
        conn,
        writer,
        method,
        path,
        auth_hdr,
        x_admin_key_hdr,
        content_len,
        expect_continue,
        body_pref,
    )) return;

    if (std.mem.eql(u8, method, "GET")) {
        if (std.mem.eql(u8, path, "/health")) {
            const auth_required = (ctx.valid_keys.len > 0 or ctx.admin_keys.len > 0);
            const is_authed = !auth_required or
                (ctx.valid_keys.len > 0 and server_ctx.verifyBearerAuth(auth_hdr, ctx.valid_keys)) or
                (ctx.admin_keys.len > 0 and json_util.verifyAdminAuth(auth_hdr, x_admin_key_hdr, ctx.admin_keys));
            const h = admin_routes.formatHealthJsonEx(allocator, ctx, is_authed) catch return;
            defer allocator.free(h.json);
            server_ctx.sendJson(writer, if (h.ok) 200 else 503, h.json, "") catch {};
            return;
        }
        if (std.mem.eql(u8, path, "/metrics")) {
            const auth_required = (ctx.valid_keys.len > 0 or ctx.admin_keys.len > 0);
            const is_authed = !auth_required or
                (ctx.valid_keys.len > 0 and server_ctx.verifyBearerAuth(auth_hdr, ctx.valid_keys)) or
                (ctx.admin_keys.len > 0 and json_util.verifyAdminAuth(auth_hdr, x_admin_key_hdr, ctx.admin_keys));
            if (!is_authed) {
                server_ctx.sendErrorJson(allocator, writer, 401, "Invalid or missing bearer API key", "authentication_error") catch {};
                return;
            }
            const prom = admin_routes.formatMetricsPrometheus(allocator, ctx) catch return;
            defer allocator.free(prom);
            writer.print(
                "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
                .{prom.len},
            ) catch return;
            writer.writeAll(prom) catch {};
            return;
        }
        if (std.mem.eql(u8, path, "/v1/models")) {
            if (!server_ctx.verifyBearerAuth(auth_hdr, ctx.valid_keys)) {
                server_ctx.sendErrorJson(allocator, writer, 401, "Invalid or missing bearer API key", "authentication_error") catch {};
                return;
            }
            const mj = admin_routes.formatModelsJson(allocator, ctx) catch return;
            defer allocator.free(mj);
            server_ctx.sendJson(writer, 200, mj, "") catch {};
            return;
        }
        if (std.mem.eql(u8, path, "/v1/admin/moe_mode")) {
            admin_routes.handleGetAdminMoeMode(allocator, ctx, writer, auth_hdr);
            return;
        }
        if (std.mem.eql(u8, path, "/")) {
            admin_routes.handleGetRoot(allocator, ctx, writer);
            return;
        }
        server_ctx.sendErrorJson(allocator, writer, 404, "Unknown path", "not_found_error") catch {};
        return;
    }

    if (!std.mem.eql(u8, method, "POST")) {
        server_ctx.sendErrorJsonWithCodeMaybeHead(
            allocator,
            writer,
            405,
            "Method not allowed",
            "invalid_request_error",
            null,
            std.mem.eql(u8, method, "HEAD"),
        ) catch {};
        return;
    }

    const is_chat = std.mem.eql(u8, path, "/v1/chat/completions");
    const is_cmpl = std.mem.eql(u8, path, "/v1/completions");
    const is_tokenize = std.mem.eql(u8, path, "/v1/tokenize");
    const is_moe_admin = std.mem.eql(u8, path, "/v1/admin/moe_mode");
    const is_sleep = std.mem.eql(u8, path, "/v1/sleep");
    const is_wake_up = std.mem.eql(u8, path, "/v1/wake_up");
    const is_anth_msg = std.mem.eql(u8, path, "/v1/messages");
    const is_anth_cnt = std.mem.eql(u8, path, "/v1/messages/count_tokens");
    const is_anth = is_anth_msg or is_anth_cnt;
    if (!is_chat and !is_cmpl and !is_tokenize and !is_moe_admin and !is_sleep and !is_wake_up and !is_anth) {
        server_ctx.sendErrorJson(allocator, writer, 404, "Unknown path", "not_found_error") catch {};
        return;
    }
    if (is_sleep or is_wake_up) {
        switch (server_ctx.verifyAdminAuth(auth_hdr, ctx.admin_keys)) {
            .ok => {},
            .disabled => {
                server_ctx.sendErrorJson(allocator, writer, 403, "Admin endpoints disabled: start server with --admin-key-file", "permission_error") catch {};
                return;
            },
            .unauthorized => {
                server_ctx.sendErrorJson(allocator, writer, 401, "Invalid or missing admin bearer API key", "authentication_error") catch {};
                return;
            },
        }
        if (content_len > 64 * 1024) {
            server_ctx.sendErrorJson(allocator, writer, 400, "Request body too large", "invalid_request_error") catch {};
            return;
        }
        var opt_body: ?[]u8 = null;
        defer if (opt_body) |b| allocator.free(b);
        if (content_len > 0) {
            opt_body = http_common.readBoundedBody(
                allocator,
                conn.stream.reader(),
                writer,
                content_len,
                expect_continue,
                body_pref,
                64 * 1024,
            ) catch return;
        }
        if (is_sleep) {
            admin_routes.handleSleepPost(allocator, ctx, writer, raw_target, opt_body orelse "");
        } else {
            admin_routes.handleWakeUpPost(allocator, ctx, writer);
        }
        return;
    }
    if (is_moe_admin) {
        switch (server_ctx.verifyAdminAuth(auth_hdr, ctx.admin_keys)) {
            .ok => {},
            .disabled => {
                server_ctx.sendErrorJson(allocator, writer, 403, "Admin endpoints disabled: start server with --admin-key-file", "permission_error") catch {};
                return;
            },
            .unauthorized => {
                server_ctx.sendErrorJson(allocator, writer, 401, "Invalid or missing admin bearer API key", "authentication_error") catch {};
                return;
            },
        }
    } else if (is_tokenize) {
        if (!server_ctx.verifyBearerAuth(auth_hdr, ctx.valid_keys) and
            !json_util.verifyAdminAuth(auth_hdr, x_admin_key_hdr, ctx.admin_keys))
        {
            server_ctx.sendErrorJson(allocator, writer, 401, "Invalid or missing API or admin key", "authentication_error") catch {};
            return;
        }
    } else if (is_anth) {
        if (!anthropic.verifyAnthropicAuth(x_api_key_hdr, auth_hdr, ctx.valid_keys)) {
            server_ctx.sendAnthropicErrorJson(allocator, writer, 401, "Invalid or missing API key (expected x-api-key or Authorization: Bearer)", "authentication_error") catch {};
            return;
        }
    } else if (!server_ctx.verifyBearerAuth(auth_hdr, ctx.valid_keys) and
        !json_util.verifyAdminAuth(auth_hdr, x_admin_key_hdr, ctx.admin_keys))
    {
        server_ctx.sendErrorJson(allocator, writer, 401, "Invalid or missing bearer API key", "authentication_error") catch {};
        return;
    }
    if (content_len == 0 or content_len > 64 * 1024 * 1024) {
        if (is_anth) {
            server_ctx.sendAnthropicErrorJson(allocator, writer, 400, "Request body empty or too large", "invalid_request_error") catch {};
        } else {
            server_ctx.sendErrorJson(allocator, writer, 400, "Request body empty or too large", "invalid_request_error") catch {};
        }
        return;
    }

    const body_buf = http_common.readBoundedBody(
        allocator,
        conn.stream.reader(),
        writer,
        content_len,
        expect_continue,
        body_pref,
        64 * 1024 * 1024,
    ) catch return;
    defer allocator.free(body_buf);

    if (!glimmer_grammar_pda.validateJsonNestingDepth(body_buf, glimmer_api_v2.MAX_RESPONSES_JSON_DEPTH)) {
        if (is_anth) {
            server_ctx.sendAnthropicErrorJson(allocator, writer, 400, "JSON nesting depth exceeds maximum allowed limit", "invalid_request_error") catch {};
        } else {
            server_ctx.sendErrorJson(allocator, writer, 400, "JSON nesting depth exceeds maximum allowed limit", "invalid_request_error") catch {};
        }
        return;
    }

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body_buf, .{}) catch {
        if (is_anth) {
            server_ctx.sendAnthropicErrorJson(allocator, writer, 400, "Invalid JSON body", "invalid_request_error") catch {};
        } else {
            server_ctx.sendErrorJson(allocator, writer, 400, "Invalid JSON body", "invalid_request_error") catch {};
        }
        return;
    };
    defer parsed.deinit();

    if (parsed.value != .object) {
        if (is_anth) {
            server_ctx.sendAnthropicErrorJson(allocator, writer, 400, "JSON body must be an object", "invalid_request_error") catch {};
        } else {
            server_ctx.sendErrorJson(allocator, writer, 400, "JSON body must be an object", "invalid_request_error") catch {};
        }
        return;
    }
    const obj = parsed.value.object;

    if (is_anth_cnt) return anthropic_routes.handleCountTokens(allocator, ctx, writer, obj);
    if (is_anth_msg) return anthropic_routes.handleMessages(allocator, ctx, conn, writer, obj, req_hdrs);
    if (is_tokenize) return admin_routes.handleTokenize(allocator, ctx, writer, obj);
    if (is_moe_admin) return admin_routes.handlePostAdminMoeMode(allocator, ctx, writer, obj);
    openai_routes.handleOpenAiGeneration(allocator, ctx, conn, writer, obj, req_hdrs, auth_hdr, x_admin_key_hdr, is_chat);
}

// -----------------------------------------------------------------------------
// Entrypoint & Backend Orchestration
// -----------------------------------------------------------------------------

pub fn main() !void {
    const allocator = std.heap.c_allocator;

    const raw_args = try std.process.argsAlloc(allocator);
    defer std.process.argsFree(allocator, raw_args);
    const arg_slices = try allocator.alloc([]const u8, raw_args.len);
    defer allocator.free(arg_slices);
    for (raw_args, 0..) |a, idx| arg_slices[idx] = a;

    var opts = cli_config.CliOptions.initFromEnv(allocator);
    defer opts.deinit();

    const should_continue = cli_config.parseCliArgs(allocator, arg_slices, &opts) catch {
        std.process.exit(2);
    };
    if (!should_continue) return;

    const default_thinking_temp: ?f64 = cli_config.resolveDefaultThinkingTemperature(opts.explicit_thinking_temp, opts.phase_aware_sampling);
    if (default_thinking_temp) |dtt| {
        std.log.info("[ZIG-STRATA] Phase-aware thinking temperature active: default_thinking_temperature={d:.3} (phase_aware_preset={})", .{
            dtt,
            opts.phase_aware_sampling,
        });
    }

    if (opts.hyperdrive_tier.isLossy() and opts.common.port == 8085) {
        std.log.err(
            "FAIL-CLOSED LOSSLESS VIOLATION: --hyperdrive {s} is forbidden on port 8085 (use --port 8086 for lossy tiers)",
            .{opts.hyperdrive_tier.asStr()},
        );
        std.process.exit(2);
    }
    // Propagate explicit --hyperdrive lossless (or port 8085) into STRATA_HYPERDRIVE_PRESET
    // before engine load so CUDA loader firewalls force-disable any stale non-lossless env vars.
    if (!opts.hyperdrive_tier.isLossy() or opts.common.port == 8085) {
        _ = setenv("STRATA_HYPERDRIVE_PRESET", "lossless", 1);
    }

    var auto_max_slots: ?usize = null;
    if (opts.common.max_context_auto or opts.common.kv_mode_auto or !opts.common.max_slots_set) {
        const eff_tier_port: u16 = if (opts.hyperdrive_tier.isLossy()) 8086 else 8085;
        const vram_mib = cli_config.detectDeviceVramMiB(allocator);
        const sized = cli_config.autoSizeForVramMiB(vram_mib, eff_tier_port);
        if (vram_mib == 0 and (opts.common.max_context_auto or opts.common.kv_mode_auto)) {
            std.log.warn("[ZIG-STRATA] Auto-sizing could not detect GPU VRAM; using conservative defaults (max_context={d}, kv_mode={s})", .{
                sized.max_context,
                sized.kv_mode.toCliString(),
            });
        }
        if (opts.common.max_context_auto) opts.common.max_context = sized.max_context;
        if (opts.common.kv_mode_auto) opts.wave5_cli.kv_mode = sized.kv_mode;
        if (!opts.common.max_slots_set) auto_max_slots = sized.max_slots;
        if (opts.common.max_context_auto or opts.common.kv_mode_auto or auto_max_slots != null) {
            std.log.info("[ZIG-STRATA] Auto-sized for vram_mib={d} tier_port={d}: max_context={d} (auto={}), kv_mode={s} (auto={}), max_slots={d} (explicit={})", .{
                vram_mib,
                eff_tier_port,
                opts.common.max_context,
                opts.common.max_context_auto,
                opts.wave5_cli.kv_mode.toCliString(),
                opts.common.kv_mode_auto,
                cli_config.resolveEffectiveMaxSlots(opts.common.max_slots_set, opts.common.max_slots, glimmer_srv.MAX_SLOTS, auto_max_slots),
                opts.common.max_slots_set,
            });
        }
    }

    var wave5_policy_opts = opts.wave5_cli;
    wave5_policy_opts.port = opts.common.port;
    wave5_policy_opts.hyperdrive_lenient_eps = opts.hyperdrive_lenient_eps;
    cli_config.validateWave5CliPolicy(opts.hyperdrive_tier, wave5_policy_opts, opts.common.max_context) catch |err| {
        switch (err) {
            error.LossyTierOnLosslessPort => std.log.err(
                "FAIL-CLOSED LOSSLESS VIOLATION: --hyperdrive {s} is forbidden on port 8085 (use --port 8086 for lossy tiers)",
                .{opts.hyperdrive_tier.asStr()},
            ),
            error.HyperdriveEpsInLosslessTier => std.log.err(
                "FAIL-CLOSED LOSSLESS VIOLATION: --hyperdrive-eps is forbidden with --hyperdrive {s} (:8085 lossless tier; use --hyperdrive superluminal on :8086)",
                .{opts.hyperdrive_tier.asStr()},
            ),
            error.LossyKvModeInLosslessTier => std.log.err(
                "FAIL-CLOSED LOSSLESS VIOLATION: --kv-mode '{s}' is forbidden with --hyperdrive {s} (:8085 lossless tier requires --kv-mode full-vmm for 0.000000 KL guarantee; use --hyperdrive superluminal on :8086 for lossy KV modes)",
                .{ opts.wave5_cli.kv_mode.toCliString(), opts.hyperdrive_tier.asStr() },
            ),
            error.QsaThresholdInLosslessTier => std.log.err(
                "FAIL-CLOSED LOSSLESS VIOLATION: --qsa-threshold is forbidden with --hyperdrive {s} (:8085 lossless tier; use --hyperdrive superluminal on :8086)",
                .{opts.hyperdrive_tier.asStr()},
            ),
            error.InvalidMaxContext => std.log.err(
                "Invalid --max-context '{d}': expected integer in 1..{d}",
                .{ opts.common.max_context, if (opts.hyperdrive_tier.isLossy() and opts.wave5_cli.kv_mode == .narmer_orbital) glimmer_wave5.MAX_NARMER_ORBITAL_CONTEXT_TOKENS else glimmer_wave5.MAX_CONTEXT_TOKENS },
            ),
            error.InvalidQsaThreshold => std.log.err(
                "Invalid --qsa-threshold '{d}': expected integer in 1..{d}",
                .{ opts.wave5_cli.qsa_threshold, glimmer_wave5.MAX_CONTEXT_TOKENS },
            ),
            error.InvalidKvMode => std.log.err("Invalid --kv-mode: expected full-vmm, qsa, orbital-qsa, narmer-nope, kivi2, keepkv20, narmer-orbital, or orbital-kivi2", .{}),
        }
        std.process.exit(2);
    };

    if (!opts.hyperdrive_tier.isLossy() and (opts.orbital_lazy_prefill or opts.orbital_session_dir.len > 0 or opts.orbital_embed_model.len > 0 or opts.orbital_persist_dir.len > 0)) {
        std.log.err(
            "FAIL-CLOSED LOSSLESS VIOLATION: --orbital-lazy-prefill / --orbital-session-dir / --orbital-embed-model / --orbital-persist-dir is forbidden with --hyperdrive {s} (:8085 lossless tier; use --hyperdrive superluminal on :8086)",
            .{opts.hyperdrive_tier.asStr()},
        );
        std.process.exit(2);
    }

    const mflash_kv_enabled = glimmer_srv.resolveMFlashKvPolicy(
        opts.hyperdrive_tier,
        opts.deterministic_mode,
        !opts.use_cuda_graph,
        opts.mflash_kv_cli,
        http_common.envStr("GLIMMER_MFLASH_KV"),
    ) catch {
        std.log.err(
            "FAIL-CLOSED WAVE 11 LOSSLESS VIOLATION: --mflash-kv is strictly forbidden on :8085 lossless/deterministic/no-graphs tier (got --hyperdrive {s}, deterministic={}, no_graphs={}); use --hyperdrive superluminal on :8086",
            .{ opts.hyperdrive_tier.asStr(), opts.deterministic_mode, !opts.use_cuda_graph },
        );
        std.process.exit(2);
    };
    if (mflash_kv_enabled) {
        opts.wave8_cli.mflash_kv = true;
        opts.wave8_cli.mflash_async_io = true;
        opts.wave8_cli.mflash_lookahead = true;
    }
    if (opts.mflash_exl3_dir.len > 0) opts.wave8_cli.mflash_exl3 = true;
    if (opts.mflash_tq2_storage) opts.wave8_cli.mflash_tq2_storage = true;

    opts.wave8_cli.hyperdrive_tier = opts.hyperdrive_tier;
    opts.wave8_cli.deterministic = opts.deterministic_mode;
    opts.wave8_cli.no_graphs = !opts.use_cuda_graph;
    const resolved_w8_flags = glimmer_wave8.resolveWave8Flags(opts.wave8_cli) catch |err| {
        switch (err) {
            error.SuperluminalFlagOnLosslessServer => std.log.err(
                "FAIL-CLOSED WAVE 8 LOSSLESS VIOLATION: Superluminal Wave 8 flags require --hyperdrive superluminal with CUDA graphs enabled and non-deterministic mode (got --hyperdrive {s}, deterministic={}, no_graphs={})",
                .{ opts.hyperdrive_tier.asStr(), opts.deterministic_mode, !opts.use_cuda_graph },
            ),
            error.InvalidWave8Flags => std.log.err("Invalid --wave8-flags bitmask: unknown reserved bits set outside lossless/superluminal masks", .{}),
            else => std.log.err("Invalid Wave 8 configuration: {}", .{err}),
        }
        std.process.exit(2);
    };

    var launch_resolved = cli_config.resolveCliLaunchConfig(allocator, .{
        .model_dir = opts.model_dir,
        .hf_repo = opts.hf_repo_arg,
        .arch_arg = opts.arch_arg,
        .tokenizer_json = opts.tokenizer_json,
        .dflash2_dir = opts.dflash2_dir,
        .dflash_dir_arg = opts.dflash_dir_arg,
        .no_dflash = opts.no_dflash,
        .cpu_mode = opts.cpu_mode,
        .lib_path_arg = opts.common.lib_path,
        .cuda_lib_arg = opts.cuda_lib_arg,
        .splines_dir_arg = opts.splines_dir_arg,
        .served_model_name = opts.served_model_name,
        .served_model_name_explicit = opts.served_model_name_explicit,
        .allow_download = !opts.dry_run_resolve,
    }) catch |err| {
        switch (err) {
            error.MissingModelSpec => std.log.err("Missing required --model-dir or --hf-repo", .{}),
            error.ConflictingModelSpec => std.log.err("Conflicting arguments: specify EITHER --model-dir OR --hf-repo, not both", .{}),
            error.ModelPathNotFound => std.log.err("Model path does not exist: '{s}' (pass --hf-repo <org/repo> or hf://<org/repo> for HuggingFace downloads)", .{opts.model_dir}),
            error.InvalidHfRepoId => std.log.err("Invalid HuggingFace repo ID '{s}': expected '<org>/<repo>' (local paths are rejected on --hf-repo)", .{
                if (opts.hf_repo_arg.len > 0) opts.hf_repo_arg else opts.model_dir,
            }),
            error.HfDownloadDisabled => std.log.err("HuggingFace download disabled (STRATA_NO_DOWNLOAD=1) for '{s}'; download manually via `hf download` first", .{
                if (opts.hf_repo_arg.len > 0) opts.hf_repo_arg else opts.model_dir,
            }),
            error.HfDownloadFailed => std.log.err("Failed to download HuggingFace model '{s}'; verify `hf` CLI is installed and authenticated", .{
                if (opts.hf_repo_arg.len > 0) opts.hf_repo_arg else opts.model_dir,
            }),
            else => std.log.err("Failed to resolve model configuration: {}", .{err}),
        }
        std.process.exit(2);
    };
    defer launch_resolved.deinit();

    if (launch_resolved.assets) |a| {
        cli_config.validateLossyModelQuantPolicy(opts.hyperdrive_tier, opts.deterministic_mode, a.spec.is_lossy) catch {
            std.log.err(
                "FAIL-CLOSED LOSSLESS QUANT VIOLATION: model '{s}' uses lossy quantization (quant={s}, has_exl3_pack={}, is_lossy=true), which is forbidden on lossless/deterministic tier (--hyperdrive {s}, deterministic={}); use --hyperdrive superluminal on :8086",
                .{ launch_resolved.model_dir, a.spec.quant_method.asStr(), a.spec.has_exl3_pack, opts.hyperdrive_tier.asStr(), opts.deterministic_mode },
            );
            std.process.exit(2);
        };
    }

    opts.model_dir = launch_resolved.model_dir;
    opts.arch_arg = launch_resolved.arch_arg;
    opts.tokenizer_json = launch_resolved.tokenizer_json;
    if (opts.no_dflash) {
        opts.dflash_dir_arg = "";
        opts.dflash2_dir = "";
    } else if (opts.dflash_dir_arg.len == 0 and opts.dflash2_dir.len == 0 and launch_resolved.dflash_dir.len > 0) {
        opts.dflash_dir_arg = launch_resolved.dflash_dir;
    }
    opts.common.lib_path = launch_resolved.lib_path;
    opts.cuda_lib_arg = launch_resolved.cuda_lib_path;
    opts.splines_dir_arg = launch_resolved.splines_dir;
    opts.served_model_name = launch_resolved.served_model_name;

    const is_glimmer = std.ascii.eqlIgnoreCase(opts.arch_arg, "glimmer") or
        std.ascii.eqlIgnoreCase(opts.arch_arg, "muse_glimmer") or
        (std.ascii.eqlIgnoreCase(opts.arch_arg, "auto") and cli_config.detectGlimmerModelType(allocator, opts.model_dir));

    if (launch_resolved.registry_served_alias.len > 0) {
        const reg_al = launch_resolved.registry_served_alias;
        var dup = std.mem.eql(u8, reg_al, opts.served_model_name) or
            (is_glimmer and std.mem.eql(u8, reg_al, glimmer_srv.DEFAULT_MODEL_NAME));
        if (!dup) {
            for (opts.aliases.items) |ex| {
                if (std.mem.eql(u8, ex, reg_al)) {
                    dup = true;
                    break;
                }
            }
        }
        if (!dup) try opts.aliases.append(reg_al);
    }

    if (opts.dry_run_resolve) {
        const eff_served_dry: []const u8 = if (opts.served_model_name_explicit or launch_resolved.served_model_name_from_registry)
            opts.served_model_name
        else if (is_glimmer)
            glimmer_srv.DEFAULT_MODEL_NAME
        else
            opts.served_model_name;
        const eff_slots: usize = if (is_glimmer)
            cli_config.resolveEffectiveMaxSlots(opts.common.max_slots_set, opts.common.max_slots, glimmer_srv.MAX_SLOTS, auto_max_slots)
        else
            opts.common.max_slots;
        const raw_chunk: usize = if (opts.common.prefill_chunk_set) opts.common.prefill_chunk else 512;
        const eff_chunk: usize = if (is_glimmer and (resolved_w8_flags & cabi.GLIMMER_W8_FLAG_CHUNKED_BATCH_B64) != 0)
            @max(@as(usize, glimmer_chunked_sched.MIN_PREFILL_CHUNK), @min(raw_chunk, @as(usize, glimmer_chunked_sched.MAX_PREFILL_CHUNK)))
        else
            raw_chunk;
        try cli_config.writeDryRunResolveJson(std.io.getStdOut().writer(), &launch_resolved, eff_served_dry, resolved_w8_flags, eff_slots, eff_chunk);
        return;
    }

    if (!is_glimmer) {
        cli_config.validateQwenLosslessCliPolicy(
            opts.hyperdrive_tier,
            opts.common.port,
            opts.allow_request_hotswap,
            opts.q3_alias,
            opts.q3_pruned_alias,
        ) catch {
            std.log.err(
                "FAIL-CLOSED LOSSLESS VIOLATION: Qwen 3-bit MoE switch flags (--allow-request-hotswap / --q3-alias / --q3-pruned-alias) are forbidden on :8085 / --hyperdrive {s} (port={d}); use --hyperdrive superluminal on :8086",
                .{ opts.hyperdrive_tier.asStr(), opts.common.port },
            );
            std.process.exit(2);
        };
    }

    const chat_template_style: tok_mod.ChatTemplateStyle = if (std.ascii.eqlIgnoreCase(opts.chat_template_arg, "qwen4"))
        .qwen4
    else if (std.ascii.eqlIgnoreCase(opts.chat_template_arg, "qwen38"))
        .qwen38
    else if (std.ascii.eqlIgnoreCase(opts.chat_template_arg, "auto"))
        cli_config.detectChatTemplateStyle(allocator, opts.model_dir)
    else {
        std.log.err("Invalid --chat-template '{s}': expected auto, qwen4, or qwen38", .{opts.chat_template_arg});
        std.process.exit(2);
    };
    opts.default_reasoning_effort = if (chat_template_style == .qwen4) "high" else "xhigh";
    if (opts.raw_reasoning_effort) |raw_eff| {
        if (is_glimmer) {
            const gl_eff = glimmer_tpl.ReasoningEffort.parse(raw_eff) catch {
                std.log.err("Invalid --reasoning-effort '{s}': expected none, minimal, low, medium, high, xhigh, or max", .{raw_eff});
                std.process.exit(2);
            };
            opts.default_reasoning_effort = gl_eff.asStr();
            if (std.ascii.eqlIgnoreCase(raw_eff, "none") or
                std.ascii.eqlIgnoreCase(raw_eff, "off") or
                std.ascii.eqlIgnoreCase(raw_eff, "disabled"))
            {
                opts.enable_thinking = false;
            }
        } else {
            const norm = server_ctx.normalizeReasoningEffortForStyle(raw_eff, chat_template_style) catch {
                std.log.err("Invalid --reasoning-effort '{s}': expected none, low, medium, high, or xhigh", .{raw_eff});
                std.process.exit(2);
            };
            opts.default_reasoning_effort = norm.effort;
            if (!norm.enable) opts.enable_thinking = false;
        }
    }
    std.log.info("[ZIG-STRATA] Chat template: {s} (default_enable_thinking={}, default_reasoning_effort={s})", .{
        chat_template_style.asStr(),
        opts.enable_thinking,
        opts.default_reasoning_effort,
    });

    const file_valid_keys = try server_ctx.loadApiKeys(allocator, if (opts.api_key_file.len > 0) opts.api_key_file else null);
    defer {
        for (file_valid_keys) |k| allocator.free(k);
        allocator.free(file_valid_keys);
    }
    const file_admin_keys = try server_ctx.loadApiKeys(allocator, if (opts.admin_key_file.len > 0) opts.admin_key_file else null);
    defer {
        for (file_admin_keys) |k| allocator.free(k);
        allocator.free(file_admin_keys);
    }

    var merged_valid_keys = std.ArrayList([]const u8).init(allocator);
    defer merged_valid_keys.deinit();
    for (file_valid_keys) |k| try merged_valid_keys.append(k);
    for (opts.inline_api_keys.items) |k| try merged_valid_keys.append(k);

    var merged_admin_keys = std.ArrayList([]const u8).init(allocator);
    defer merged_admin_keys.deinit();
    for (file_admin_keys) |k| try merged_admin_keys.append(k);
    for (opts.inline_admin_keys.items) |k| try merged_admin_keys.append(k);

    if (is_glimmer) {
        const gl_photon_tail: i32 = if (opts.photon_tail_set) opts.photon_tail else 0;
        const gl_photon_requested = opts.photon_path.len > 0 or opts.photon_win_set or opts.photon_tail_set or opts.photon_commit_hash_set;
        if (gl_photon_requested) {
            glimmer_srv.validateWave12PhotonPolicy(.{
                .model_dir = opts.model_dir,
                .hyperdrive_tier = opts.hyperdrive_tier,
                .deterministic = opts.deterministic_mode,
                .no_graphs = !opts.use_cuda_graph,
                .tp_size = opts.glimmer_tp_size,
                .tp_devices = opts.glimmer_tp_devices.items,
                .photon_path = opts.photon_path,
                .photon_win = opts.photon_win,
                .photon_tail = gl_photon_tail,
                .photon_commit_hash = opts.photon_commit_hash,
                .photon_requested = gl_photon_requested,
            }) catch |err| {
                std.log.err(
                    "FAIL-CLOSED WAVE 12 PHOTON VIOLATION: --photon* is strictly forbidden outside single-GPU :8086 superluminal (got --hyperdrive {s}, deterministic={}, no_graphs={}, tp_size={d}, win={d}, tail={d}): {}",
                    .{ opts.hyperdrive_tier.asStr(), opts.deterministic_mode, !opts.use_cuda_graph, opts.glimmer_tp_size, opts.photon_win, gl_photon_tail, err },
                );
                std.process.exit(2);
            };
        }
        return runGlimmerBackend(allocator, &opts, auto_max_slots, merged_valid_keys.items, merged_admin_keys.items, mflash_kv_enabled);
    }

    try runQwenBackend(allocator, &opts, chat_template_style, default_thinking_temp, merged_valid_keys.items, merged_admin_keys.items);
}

fn runGlimmerBackend(
    allocator: std.mem.Allocator,
    opts: *const cli_config.CliOptions,
    auto_max_slots: ?usize,
    valid_keys: []const []const u8,
    admin_keys: []const []const u8,
    mflash_kv_enabled: bool,
) !void {
    installSignalHandlers();

    const gl_served = if (std.mem.eql(u8, opts.served_model_name, "qwen3.8-flash-next-neutr"))
        glimmer_srv.DEFAULT_MODEL_NAME
    else
        opts.served_model_name;
    const gl_lib = if (opts.cuda_lib_arg.len > 0) opts.cuda_lib_arg else opts.common.lib_path;
    const gl_dflash_dir = if (opts.dflash_dir_arg.len > 0) opts.dflash_dir_arg else opts.dflash2_dir;
    const gl_max_slots: i32 = @intCast(cli_config.resolveEffectiveMaxSlots(opts.common.max_slots_set, opts.common.max_slots, glimmer_srv.MAX_SLOTS, auto_max_slots));
    const gl_kv_bf16 = opts.kv_bf16_explicit or std.ascii.eqlIgnoreCase(opts.kv_dtype, "bf16");
    const gl_kv_fp8 = !opts.kv_fp4_explicit and !gl_kv_bf16 and (opts.gl_fp8_kv or std.ascii.eqlIgnoreCase(opts.kv_dtype, "fp8"));
    const gl_kv_fp4 = !gl_kv_bf16 and !gl_kv_fp8;

    var gl_enable_thinking = opts.enable_thinking_explicit orelse true;
    var gl_effort: glimmer_tpl.ReasoningEffort = if (gl_enable_thinking) .xhigh else .low;
    if (opts.raw_reasoning_effort) |raw_eff| {
        gl_effort = glimmer_tpl.ReasoningEffort.parse(raw_eff) catch .xhigh;
        if (std.ascii.eqlIgnoreCase(raw_eff, "none") or
            std.ascii.eqlIgnoreCase(raw_eff, "off") or
            std.ascii.eqlIgnoreCase(raw_eff, "disabled"))
        {
            if (opts.enable_thinking_explicit == null) gl_enable_thinking = false;
        }
    }
    const gl_use_neutr = opts.gl_neutr_explicit orelse (opts.mode == .neutr);
    const gl_dflash_k: i32 = if (opts.draft_k_explicit) |dk| @max(@as(i32, 1), @min(@as(i32, 15), dk)) else 15;
    const gl_batch_draft_k: i32 = if (opts.batch_draft_k_explicit) |bk| (if (bk <= 0) @as(i32, -1) else @min(@as(i32, 15), bk)) else 0;

    if (opts.lossless_kv_compression_set) {
        var kc_buf: [16]u8 = undefined;
        const kc_z = try std.fmt.bufPrintZ(&kc_buf, "{s}", .{opts.lossless_kv_compression.asStr()});
        _ = setenv("NEUTR_KV_CODEC", kc_z.ptr, 1);
    }
    if (opts.kv_codec_green_ctx_set) {
        _ = setenv("NEUTR_KV_CODEC_GREEN_CTX", if (opts.kv_codec_green_ctx) "1" else "0", 1);
    }
    if (opts.kv_codec_sms_set) {
        if (opts.kv_codec_sms) |sms| {
            var sms_buf: [16]u8 = undefined;
            const sms_z = try std.fmt.bufPrintZ(&sms_buf, "{d}", .{sms});
            _ = setenv("NEUTR_KV_CODEC_SMS", sms_z.ptr, 1);
        }
    }

    try glimmer_srv.run(allocator, .{
        .model_dir = opts.model_dir,
        .tokenizer_json = opts.tokenizer_json,
        .dflash_dir = gl_dflash_dir,
        .no_dflash = opts.no_dflash,
        .lib_path = gl_lib,
        .splines_dir = opts.splines_dir_arg,
        .served_model_name = gl_served,
        .aliases = opts.aliases.items,
        .host = opts.common.host,
        .port = opts.common.port,
        .valid_keys = valid_keys,
        .admin_keys = admin_keys,
        .max_context = opts.common.max_context,
        .max_slots = gl_max_slots,
        .tp_size = opts.glimmer_tp_size,
        .tp_devices = opts.glimmer_tp_devices.items,
        .default_max_tokens = opts.default_max_tokens,
        .default_enable_thinking = gl_enable_thinking,
        .default_reasoning_effort = gl_effort,
        .enable_somatic_telemetry = opts.enable_somatic_telemetry,
        .kv_global_fp4 = gl_kv_fp4,
        .kv_fp8_global = gl_kv_fp8,
        .kv_fp8_swa = opts.gl_fp8_swa_kv,
        .vmm_kv = cli_config.resolveEffectiveVmmKv(opts.common.vmm_kv, opts.wave5_cli.kv_mode),
        .no_vit = (opts.vision_mode == .off),
        .vision_mode = switch (opts.vision_mode) {
            .off => "off",
            .resident => "eager",
            .dynamic => "dynamic",
        },
        .vision_cache_mb = opts.vision_cache_mb,
        .no_sam = !opts.suffix_lookup,
        .no_graphs = !opts.use_cuda_graph,
        .deterministic = opts.deterministic_mode,
        .neutr_splines = gl_use_neutr,
        .neutr_strict = (opts.mode == .neutr),
        .hyperdrive_tier = opts.hyperdrive_tier,
        .hyperdrive_lenient_eps = opts.hyperdrive_lenient_eps,
        .kv_mode = if (opts.hyperdrive_tier.isLossy()) opts.wave5_cli.kv_mode else .full_vmm,
        .orbital_lazy_prefill = opts.hyperdrive_tier.isLossy() and opts.orbital_lazy_prefill,
        .orbital_lazy_thresh = opts.orbital_lazy_thresh,
        .orbital_lazy_tail = opts.orbital_lazy_tail,
        .orbital_lazy_budget = opts.orbital_lazy_budget,
        .orbital_session_dir = opts.orbital_session_dir,
        .orbital_embed_model = opts.orbital_embed_model,
        .orbital_persist_dir = opts.orbital_persist_dir,
        .cascade_df2 = opts.wave5_cli.cascade_df2,
        .cascade_df2_explicit = opts.wave5_cli.cascade_df2_explicit,
        .qsa_threshold = if (opts.hyperdrive_tier.isLossy()) opts.wave5_cli.qsa_threshold else std.math.maxInt(i32),
        .wave8_cfg = opts.wave8_cli,
        .mflash_kv = mflash_kv_enabled,
        .mflash_pool_pages_4k = opts.mflash_pool_pages_4k,
        .mflash_lookahead_weights = opts.mflash_lookahead_weights,
        .mflash_exl3_dir = opts.mflash_exl3_dir,
        .mflash_tq2_storage = opts.mflash_tq2_storage,
        .selective_kv = opts.selective_kv_cli,
        .selective_kv_kl_budget = opts.selective_kv_kl_budget,
        .selective_kv_block_size = opts.selective_kv_block_size,
        .selective_kv_top_p = opts.selective_kv_top_p,
        .selective_kv_eta_summary = opts.selective_kv_eta_summary,
        .photon_path = opts.photon_path,
        .photon_win = opts.photon_win,
        .photon_tail = if (opts.photon_tail_set) opts.photon_tail else 0,
        .photon_commit_hash = opts.photon_commit_hash,
        .photon_requested = opts.photon_path.len > 0 or opts.photon_win_set or opts.photon_tail_set or opts.photon_commit_hash_set,
        .dflash_k = gl_dflash_k,
        .batch_draft_k = gl_batch_draft_k,
        .devloop_rounds = opts.devloop_rounds,
        .stream_rounds = opts.stream_rounds,
        .max_queue_depth = opts.common.max_queue_depth,
        .prefill_chunk = if (opts.common.prefill_chunk_set) opts.common.prefill_chunk else 512,
        .prefill_chunk_auto = !opts.common.prefill_chunk_set,
        .reserve_interactive_slots = opts.reserve_interactive_slots,
        .spec_greedy_max_temp = if (opts.spec_greedy_max_temp_set) @as(f32, @floatCast(opts.spec_greedy_max_temp)) else 0.05,
        .prefix_cache_slots = opts.prefix_cache_slots,
        .prefix_cache_gpu_slots = opts.prefix_cache_gpu_slots,
        .prefix_cache_max_mb = if (opts.prefix_cache_max_mb > 0) opts.prefix_cache_max_mb else 2048,
        .prefix_cache_dir = opts.prefix_cache_dir,
        .prefix_cache_disk_gb = opts.prefix_cache_disk_gb,
        .prefix_cache_disk_min_tokens = opts.prefix_cache_disk_min_tokens,
        .prefix_checkpoint_prompt_end = opts.prefix_checkpoint_prompt_end,
        .prefix_checkpoint_turn_end = opts.prefix_checkpoint_turn_end,
        .segment_cache_mb = opts.segment_cache_mb,
        .vision_max_pixels = opts.vision_max_pixels,
        .vision_allow_file_uri = opts.vision_allow_file_uri,
        .video_max_tokens = opts.video_max_tokens,
        .grace_corpus_dir = opts.grace_corpus_dir,
        .grace_corpus_max_mb = opts.grace_corpus_max_mb,
        .grace_corpus_mmap = opts.grace_corpus_mmap,
        .sleep_on_idle_sec = opts.sleep_on_idle_sec,
        .sleep_level = opts.sleep_level,
        .lossless_kv_compression = opts.lossless_kv_compression,
        .lossless_kv_compression_set = opts.lossless_kv_compression_set,
        .kv_codec_sms = opts.kv_codec_sms,
        .kv_codec_green_ctx = opts.kv_codec_green_ctx,
        .kv_codec_green_ctx_set = opts.kv_codec_green_ctx_set,
        .async_grammar = opts.async_grammar,
        .async_grammar_set = opts.async_grammar_set,
        .shutdown_flag = &g_shutdown_requested,
    });
}

fn runQwenBackend(
    allocator: std.mem.Allocator,
    opts: *cli_config.CliOptions,
    chat_template_style: tok_mod.ChatTemplateStyle,
    default_thinking_temp: ?f64,
    valid_keys: []const []const u8,
    admin_keys: []const []const u8,
) !void {
    const tok_path = if (opts.tokenizer_json.len > 0)
        try allocator.dupe(u8, opts.tokenizer_json)
    else
        try std.fs.path.join(allocator, &.{ opts.model_dir, "tokenizer.json" });
    defer allocator.free(tok_path);

    const t_load0 = std.time.nanoTimestamp();
    std.log.info("[ZIG-STRATA] Loading native BPE tokenizer from {s}...", .{tok_path});
    var tokenizer = try tok_mod.Tokenizer.loadFromFile(allocator, tok_path);
    defer tokenizer.deinit();

    const sdir = try splines.findSplinesDir(allocator, if (opts.splines_dir_arg.len > 0) opts.splines_dir_arg else null);
    defer allocator.free(sdir);
    std.log.info("[ZIG-STRATA] Loading frozen NeuTR spline tables from {s}...", .{sdir});
    var spline_pack = try splines.packNeutrSplines(allocator, sdir);
    defer spline_pack.deinit();
    const c_splines = spline_pack.asCAbi();

    const lib_path = try findStrataLibrary(allocator, if (opts.common.lib_path.len > 0) opts.common.lib_path else null, opts.cpu_mode);
    defer allocator.free(lib_path);
    std.log.info("[ZIG-STRATA] Opening native engine library {s}...", .{lib_path});
    var lib = try cabi.StrataLib.open(lib_path);
    defer lib.close();

    const is_nvfp4_kv = std.mem.eql(u8, opts.kv_dtype, "nvfp4") or std.mem.eql(u8, opts.kv_dtype, "fp4") or opts.kv_fp4_explicit;
    const env_kv_nvfp4 = http_common.envFlagTruthy("STRATA_KV_NVFP4");
    if (!opts.tree_spec_explicit and (is_nvfp4_kv or env_kv_nvfp4) and !opts.kv_bf16_explicit and
        !std.mem.eql(u8, opts.kv_dtype, "fp16") and !std.mem.eql(u8, opts.kv_dtype, "fp8"))
    {
        opts.tree_spec = 2;
    }
    var manifest = try nvfp4.loadNvfp4CacheManifest(allocator, opts.model_dir, .{
        .is_neutr = (opts.mode == .neutr),
        .use_cuda = !opts.cpu_mode,
        .exec_mode = opts.exec_mode,
        .exec_mode_explicit = opts.exec_mode_explicit,
        .use_cuda_graph = opts.use_cuda_graph,
        .vram_budget_gib = opts.vram_budget_gib,
        .vram_budget_explicit = opts.vram_budget_explicit,
        .cache_policy = opts.cache_policy,
        .use_pinned_cold_arena = true,
        .max_context = opts.common.max_context,
        .enable_mtp = true,
        .use_q8x2 = 0,
        .suffix_lookup = opts.suffix_lookup,
        .mtp_draft_vocab = opts.mtp_draft_vocab,
        .tree_spec = opts.tree_spec,
        .cache_subdir = opts.cache_subdir,
    });
    defer manifest.deinit();

    var shard_ptrs = try allocator.alloc([*:0]const u8, manifest.shard_paths.len);
    defer allocator.free(shard_ptrs);
    for (manifest.shard_paths, 0..) |sp, idx| shard_ptrs[idx] = sp.ptr;

    if (std.mem.eql(u8, opts.ple_io, "nvme") or std.mem.eql(u8, opts.ple_io, "direct")) {
        _ = setenv("NEUTR_PLE_IO", "nvme", 1);
        var mb_buf: [32]u8 = undefined;
        const mb_z = try std.fmt.bufPrintZ(&mb_buf, "{d}", .{opts.ple_cache_mb});
        _ = setenv("NEUTR_PLE_CACHE_MB", mb_z.ptr, 1);
    }
    if (opts.enable_qsa) _ = setenv("NEUTR_QSA", "1", 1);
    if (opts.deterministic_mode) _ = setenv("STRATA_DETERMINISTIC", "1", 1);
    const resolved_kv_dtype: []const u8 = if (is_nvfp4_kv)
        "nvfp4"
    else if (std.mem.eql(u8, opts.kv_dtype, "fp8"))
        "fp8"
    else if (std.mem.eql(u8, opts.kv_dtype, "fp16"))
        "fp16"
    else if (opts.common.max_context > 131200)
        "fp8"
    else
        "fp16";
    if (is_nvfp4_kv) {
        _ = setenv("STRATA_KV_NVFP4", "1", 1);
        _ = setenv("STRATA_KV_FP8", "0", 1);
    } else if (std.mem.eql(u8, opts.kv_dtype, "fp8")) {
        _ = setenv("STRATA_KV_NVFP4", "0", 1);
        _ = setenv("STRATA_KV_FP8", "1", 1);
    } else if (std.mem.eql(u8, opts.kv_dtype, "fp16")) {
        _ = setenv("STRATA_KV_NVFP4", "0", 1);
        _ = setenv("STRATA_KV_FP8", "0", 1);
    }
    if (opts.batch_spec_min_p.len > 0) {
        var mp_buf: [32]u8 = undefined;
        const mp_z = try std.fmt.bufPrintZ(&mp_buf, "{s}", .{opts.batch_spec_min_p});
        _ = setenv("STRATA_BATCH_SPEC_MIN_P", mp_z.ptr, 1);
    }
    if (opts.dflash2_fc_override.len > 0) {
        const fc_z = try allocator.dupeZ(u8, opts.dflash2_fc_override);
        defer allocator.free(fc_z);
        _ = setenv("STRATA_DF2_FC_OVERRIDE", fc_z.ptr, 1);
    }
    if (opts.lossless_kv_compression_set) {
        var kc_buf: [16]u8 = undefined;
        const kc_z = try std.fmt.bufPrintZ(&kc_buf, "{s}", .{opts.lossless_kv_compression.asStr()});
        _ = setenv("NEUTR_KV_CODEC", kc_z.ptr, 1);
    }
    if (opts.kv_codec_green_ctx_set) {
        _ = setenv("NEUTR_KV_CODEC_GREEN_CTX", if (opts.kv_codec_green_ctx) "1" else "0", 1);
    }
    if (opts.kv_codec_sms_set) {
        if (opts.kv_codec_sms) |sms| {
            var sms_buf: [16]u8 = undefined;
            const sms_z = try std.fmt.bufPrintZ(&sms_buf, "{d}", .{sms});
            _ = setenv("NEUTR_KV_CODEC_SMS", sms_z.ptr, 1);
        }
    }

    const hd_preset = hyperdrive.forTier(opts.hyperdrive_tier);
    hyperdrive.applyEnvDefaults(hd_preset);
    const hd_effective = hyperdrive.resolveEffectiveConfig(hd_preset);
    opts.draft_k = hyperdrive.resolveDraftK(hd_effective, opts.draft_k_explicit, opts.draft_k);
    const adaptive_batch_draft_k = cli_config.resolveAdaptiveBatchDraftK(
        hd_effective.tier,
        opts.adaptive_batch_draft_k_cli,
        http_common.envStr("STRATA_ADAPTIVE_BATCH_K"),
    );
    if (hd_effective.tier.isLossy()) {
        std.log.info(
            "[ZIG-STRATA-HYPERDRIVE] Tier={s} ACTIVE | eps={d:.2} (pfloor={d:.2}, streak={d}, burst_p={d:.2}) | moe_tau={d:.2} min_k={d} prefill_k={d} union_cap={d}:{d} skip_layers={d} | shortlist={d} | fp4_prefill={} | draft_k={d}",
            .{
                hd_effective.tier.asStr(),
                hd_effective.spec_lenient_eps,
                hd_effective.spec_lenient_pfloor,
                hd_effective.spec_lenient_streak,
                hd_effective.trust_burst_p,
                hd_effective.moe_mass_tau,
                hd_effective.moe_min_k,
                hd_effective.moe_prefill_k,
                hd_effective.moe_union_cap_per_req,
                hd_effective.moe_union_cap_max,
                hd_effective.moe_skip_count,
                hd_effective.target_shortlist_v,
                hd_effective.use_fp4_act_prefill,
                opts.draft_k,
            },
        );
    }

    std.log.info(
        "[ZIG-STRATA] Creating Strata Qwen3.8 engine (layers={d}, mode={s}, max_ctx={d}, draft_k={d}, batch_draft_k={d}, draft_vocab={d}, tree_spec={d})...",
        .{ manifest.cfg.n_layers, opts.mode.asStr(), opts.common.max_context, opts.draft_k, opts.batch_draft_k, opts.mtp_draft_vocab, opts.tree_spec },
    );
    const eng_handle = lib.strata_create(
        &manifest.cfg,
        manifest.layers.ptr,
        &c_splines,
        @intCast(shard_ptrs.len),
        shard_ptrs.ptr,
        null,
        null,
    ) orelse {
        std.log.err("strata_create returned NULL", .{});
        std.process.exit(1);
    };
    defer lib.strata_destroy(eng_handle);

    const has_dflash2_loaded = loadOptionalDflash2(allocator, &lib, eng_handle, opts);
    try loadOptionalSidecars(allocator, &lib, eng_handle, opts);
    const eff_cd_omega = try loadOptionalLoopPack(allocator, &lib, eng_handle, opts);
    try loadOptionalPhoton(allocator, &lib, eng_handle, opts);
    const vis = try loadOptionalVision(allocator, &lib, eng_handle, opts);

    if (manifest.lm_head_w2_98k) |w2| {
        if (lib.strata_load_w2_draft_lm_head_file) |fn_w2| {
            if (w2.shard_idx >= 0 and @as(usize, @intCast(w2.shard_idx)) < manifest.shard_paths.len) {
                const sp = manifest.shard_paths[@intCast(w2.shard_idx)];
                const rc = fn_w2(eng_handle, sp.ptr, w2.file_offset, w2.rows, w2.cols, w2.nbytes);
                if (rc == 0) {
                    std.log.info("[ZIG-STRATA-V14] Loaded W2 {d}K draft LM head shortlist ({d:.1} MiB) from {s}", .{
                        @divTrunc(w2.rows, 1024),
                        @as(f64, @floatFromInt(w2.nbytes)) / (1024.0 * 1024.0),
                        sp,
                    });
                } else {
                    std.log.warn("[ZIG-STRATA-V14] strata_load_w2_draft_lm_head_file returned rc={d}; falling back to full LM head", .{rc});
                }
            }
        }
    }
    if (opts.moe_union_budget_set) {
        if (lib.strata_set_moe_union_budget) |fn_ub| {
            fn_ub(eng_handle, opts.moe_union_cap_per_req, opts.moe_union_cap_max, -1, -0.25);
            std.log.info("[ZIG-STRATA-V14] MoE union budget set to {d}:{d} (keep=4, beta=-0.25)", .{
                opts.moe_union_cap_per_req,
                opts.moe_union_cap_max,
            });
        }
    }
    if (opts.common.prefill_chunk_set and opts.common.prefill_chunk >= 16) {
        if (lib.strata_set_prefill_chunk) |fn_pc| {
            fn_pc(eng_handle, @intCast(opts.common.prefill_chunk));
        }
    }
    if (lib.strata_set_spec_verify_params) |fn_sv| {
        fn_sv(
            eng_handle,
            if (opts.spec_mode == .fast) 3 else 1,
            if (opts.spec_mode == .fast) 2.0 else 0.0,
            if (opts.spec_mode == .fast) 0.35 else 0.0,
            1,
        );
    }

    const load_s = @as(f64, @floatFromInt(std.time.nanoTimestamp() - t_load0)) / 1_000_000_000.0;
    std.log.info("[ZIG-STRATA] Model loaded in {d:.1}s; running warmup to capture CUDA graphs...", .{load_s});
    try runWarmupAndVerifyTelemetry(allocator, &tokenizer, &lib, eng_handle, opts);

    var served = std.ArrayList([]const u8).init(allocator);
    defer served.deinit();
    try served.append(opts.served_model_name);
    for (opts.aliases.items) |al| {
        if (al.len > 0 and !std.mem.eql(u8, al, opts.served_model_name)) try served.append(al);
    }
    for ([_][]const u8{ opts.q3_alias, opts.q3_pruned_alias, opts.nvfp4_alias }) |ea| {
        if (ea.len == 0) continue;
        var dup = false;
        for (served.items) |ex| {
            if (std.mem.eql(u8, ex, ea)) {
                dup = true;
                break;
            }
        }
        if (!dup) try served.append(ea);
    }

    const cooldown_ms: u64 = @intFromFloat(@round(opts.hotswap_cooldown_sec * 1000.0));
    const starve_ms: u64 = @intFromFloat(@round(opts.hotswap_max_wait_sec * 1000.0));
    const ple_io_is_ram = !(std.mem.eql(u8, opts.ple_io, "nvme") or std.mem.eql(u8, opts.ple_io, "direct"));
    const ple_shard_path: []const u8 = blk_plep: {
        const sidx = manifest.cfg.ple_table.shard_idx;
        if (sidx >= 0 and @as(usize, @intCast(sidx)) < manifest.shard_paths.len) {
            break :blk_plep manifest.shard_paths[@intCast(sidx)];
        }
        break :blk_plep "";
    };
    trimGlibcHeap();

    // Initialize Qwen Tier 2 Orbital C2C ring BEFORE NeuTRServingEngine.init so:
    //   1. `orbital_c2c_armed` & `orbital_tier_commit_hash` are set before `sched_thread` spawns (no data race), and
    //   2. LIFO `defer` order joins `sched_thread` in `engine.deinit()` BEFORE `qwen_orb_c2c.disable()` frees `h_ring`/`d_tel` (no UAF).
    const orb_req_max_slots: i32 = @intCast(@max(@as(usize, 1), @min(eng_mod.MAX_SLOTS, opts.common.max_slots)));
    var qwen_orb_c2c = orbital_routes.initQwenOrbitalC2cForEngine(
        &lib,
        eng_handle,
        opts.hyperdrive_tier.isLossy(),
        opts.hyperdrive_tier.isLossy() and opts.orbital_lazy_prefill,
        orb_req_max_slots,
        orbital_routes.deriveQwenTierCommitHash64(opts.hyperdrive_tier.asStr(), resolved_kv_dtype, @intCast(@max(opts.common.max_context, 0))),
    ) catch |err| {
        std.log.err("[ZIG-STRATA] Qwen Tier 2 Orbital C2C init rejected: {}", .{err});
        return err;
    };
    defer qwen_orb_c2c.disable(&lib, eng_handle);
    if (qwen_orb_c2c.armed) {
        std.log.info("[ZIG-STRATA] Qwen Tier 2 Orbital C2C ring armed (max_slots={d}, tier_hash=0x{x:0>16})", .{
            qwen_orb_c2c.max_slots,
            qwen_orb_c2c.tier_commit_hash,
        });
    }

    const engine = try eng_mod.NeuTRServingEngine.init(
        allocator,
        &lib,
        eng_handle,
        manifest.cfg,
        &tokenizer,
        .{
            .served_models = served.items,
            .mode = opts.mode,
            .draft_k = opts.draft_k,
            .batch_draft_k = @max(@as(i32, 0), @min(@as(i32, 8), opts.batch_draft_k)),
            .adaptive_batch_draft_k = adaptive_batch_draft_k,
            .spec_min_p = opts.spec_min_p,
            .spec_greedy_max_temp = opts.spec_greedy_max_temp,
            .default_thinking_temperature = default_thinking_temp,
            .default_max_tokens = opts.default_max_tokens,
            .default_enable_thinking = opts.enable_thinking,
            .default_reasoning_effort = opts.default_reasoning_effort,
            .max_slots = opts.common.max_slots,
            .prefill_chunk = opts.common.prefill_chunk,
            .prefix_cache_slots = opts.prefix_cache_slots,
            .prefix_cache_max_mb = opts.prefix_cache_max_mb,
            .prefix_cache_dir = opts.prefix_cache_dir,
            .prefix_cache_disk_gb = opts.prefix_cache_disk_gb,
            .prefix_cache_disk_min_tokens = opts.prefix_cache_disk_min_tokens,
            .model_fingerprint_salt = opts.model_dir,
            .kv_dtype_str = resolved_kv_dtype,
            .ple_io_ram = ple_io_is_ram,
            .ple_shard_path = ple_shard_path,
            .grace_corpus_dir = opts.grace_corpus_dir,
            .grace_corpus_max_mb = opts.grace_corpus_max_mb,
            .grace_corpus_mmap = opts.grace_corpus_mmap,
            .qsa_enabled = opts.enable_qsa,
            .fast_vmm_cap_mib = opts.fast_vmm_cap_mib,
            .fast_vmm_warm_mib = opts.fast_vmm_warm_mib,
            .fast_prefix_max_mb = opts.fast_prefix_max_mb,
            .allow_request_hotswap = opts.allow_request_hotswap,
            .hotswap_cooldown_ms = cooldown_ms,
            .hotswap_starve_ms = starve_ms,
            .spec_mode = opts.spec_mode,
            .adaptive_depth = opts.adaptive_depth,
            .think_guard_enabled = opts.think_guard_enabled,
            .has_dflash2 = has_dflash2_loaded,
            .has_vision = vis.loaded,
            .vision_mode = vis.mode,
            .vision_max_pixels = opts.vision_max_pixels,
            .video_max_tokens = opts.video_max_tokens,
            .vision_allow_file_uri = opts.vision_allow_file_uri,
            .default_loop_cd_omega = eff_cd_omega,
            .fern_dual_bank = opts.fern_dual_bank_cfg,
            .photon_mode = opts.photon_mode,
            .hyperdrive_cfg = hd_effective,
            .server_port = opts.common.port,
            .model_dir = opts.model_dir,
            .reserve_interactive_slots = opts.reserve_interactive_slots,
            .orbital_c2c_armed = qwen_orb_c2c.armed,
            .orbital_tier_commit_hash = qwen_orb_c2c.tier_commit_hash,
            .sleep_on_idle_sec = opts.sleep_on_idle_sec,
            .sleep_level = opts.sleep_level,
            .lossless_kv_compression = opts.lossless_kv_compression,
            .kv_codec_sms = opts.kv_codec_sms,
            .kv_codec_green_ctx = opts.kv_codec_green_ctx,
            .kv_codec_green_ctx_set = opts.kv_codec_green_ctx_set,
            .async_grammar = opts.async_grammar,
        },
    );
    defer engine.deinit();

    var vtable_adapter = qwen_vtable.QwenEngineAdapter.init(engine, chat_template_style.asStr(), false);
    const engine_handle = vtable_adapter.handle();

    const board_embed_key_opt = if (opts.board_embed_url.len > 0 and opts.board_embed_key_file.len > 0)
        server_ctx.loadFirstKeyLine(allocator, opts.board_embed_key_file)
    else
        null;
    defer if (board_embed_key_opt) |k| allocator.free(k);
    if (opts.board_embed_url.len > 0 and opts.board_embed_key_file.len > 0 and board_embed_key_opt == null) {
        std.log.warn("[ZIG-STRATA] Could not read bearer key from --board-embed-key-file '{s}'; proceeding without auth header", .{opts.board_embed_key_file});
    }
    const board = try agent_feed.AgentFeedBoard.init(allocator, .{
        .embed_url = opts.board_embed_url,
        .embed_api_key = board_embed_key_opt orelse "",
        .embed_model = opts.board_embed_model,
    });
    defer board.deinit();

    const orb_mgr: ?*orbital_sessions.SessionManager = if (opts.hyperdrive_tier.isLossy() and opts.orbital_lazy_prefill) blk_orb: {
        const sdir_owned: ?[]u8 = if (opts.orbital_session_dir.len > 0) null else try orbital_sessions.resolveDefaultSpillDir(allocator);
        defer if (sdir_owned) |d| allocator.free(d);
        const eff_sdir: []const u8 = if (sdir_owned) |d| d else opts.orbital_session_dir;
        if (opts.orbital_persist_dir.len > 0) {
            break :blk_orb try orbital_sessions.SessionManager.initWithPersistence(allocator, eff_sdir, opts.orbital_persist_dir, 0);
        }
        break :blk_orb try orbital_sessions.SessionManager.init(allocator, eff_sdir);
    } else null;
    defer if (orb_mgr) |sm| sm.deinit();
    var qwen_orb_embedder = @import("glimmer_orbital_embedder.zig").OrbitalEmbedder.initEmpty();
    defer qwen_orb_embedder.deinit();
    if (orb_mgr) |sm| {
        const emb_arg = std.mem.trim(u8, opts.orbital_embed_model, " \t\r\n");
        const emb_disabled = std.ascii.eqlIgnoreCase(emb_arg, "off") or std.ascii.eqlIgnoreCase(emb_arg, "none") or std.ascii.eqlIgnoreCase(emb_arg, "disabled");
        if (emb_arg.len > 0 and !emb_disabled) {
            if (try @import("glimmer_orbital_embedder.zig").autoDiscoverModelDir(allocator, emb_arg)) |edir| {
                defer allocator.free(edir);
                qwen_orb_embedder = try @import("glimmer_orbital_embedder.zig").OrbitalEmbedder.initFromDir(allocator, edir);
                sm.setEmbedder(&qwen_orb_embedder);
                std.log.info("[ZIG-STRATA] Orbital in-process BGE auto-embedder loaded (dim={d}, dir={s})", .{ qwen_orb_embedder.dim(), edir });
            }
        }
    }
    if (orb_mgr != null) {
        std.log.info("[ZIG-STRATA] Tier 1 ORB1 100M persistent sessions enabled on Qwen (:8086 {s}, tail={d}, budget={d})", .{
            opts.hyperdrive_tier.asStr(),
            opts.orbital_lazy_tail,
            opts.orbital_lazy_budget,
        });
    }
    if (opts.board_embed_url.len > 0) {
        std.log.info("[ZIG-STRATA] AgentBoard async embeddings enabled: url={s} | model={s} | auth={s}", .{
            opts.board_embed_url,
            opts.board_embed_model,
            if (board_embed_key_opt != null) "bearer-key-file" else "none",
        });
    }

    installSignalHandlers();

    const addr = try std.net.Address.parseIp(opts.common.host, opts.common.port);
    var listener = try addr.listen(.{ .reuse_address = true, .kernel_backlog = 128 });
    defer listener.deinit();

    var ctx = server_ctx.ServerCtx{
        .allocator = allocator,
        .engine = engine,
        .engine_handle = engine_handle,
        .valid_keys = valid_keys,
        .admin_keys = admin_keys,
        .allow_request_hotswap = engine.cfg.allow_request_hotswap,
        .req_counter = std.atomic.Value(u64).init(1),
        .ple_io = opts.ple_io,
        .qsa_enabled = opts.enable_qsa,
        .kv_dtype = resolved_kv_dtype,
        .has_dflash2 = has_dflash2_loaded,
        .has_vision = vis.loaded,
        .q3_alias = opts.q3_alias,
        .q3_pruned_alias = opts.q3_pruned_alias,
        .nvfp4_alias = opts.nvfp4_alias,
        .chat_template = chat_template_style,
        .disagg_adapter = engine.makeDisaggAdapter(),
        .board = board,
        .orbital_is_lossy_tier = opts.hyperdrive_tier.isLossy(),
        .orbital_lazy_prefill = opts.hyperdrive_tier.isLossy() and opts.orbital_lazy_prefill,
        .orbital_lazy_tail = opts.orbital_lazy_tail,
        .orbital_lazy_budget = opts.orbital_lazy_budget,
        .orbital_session_mgr = orb_mgr,
        .orbital_c2c = qwen_orb_c2c,
    };

    trimGlibcHeap();
    const mem = server_ctx.readProcMemInfo();
    std.log.info(
        "[ZIG-STRATA] Listening on http://{s}:{d} | slots={d} | prefix_cache={d} | draft_k={d} | batch_k={d} | adaptive_batch_k={} | admin_auth={s} | req_hotswap={s} | cooldown={d:.1}s | rss={d:.2} GiB | mem_avail={d:.2}/{d:.2} GiB | unsafe_excess=0.0",
        .{
            opts.common.host,
            opts.common.port,
            engine.max_slots,
            opts.prefix_cache_slots,
            opts.draft_k,
            opts.batch_draft_k,
            adaptive_batch_draft_k,
            if (admin_keys.len > 0) "enabled" else "disabled",
            if (engine.cfg.allow_request_hotswap) "enabled" else "disabled",
            opts.hotswap_cooldown_sec,
            mem.host_rss_gib,
            mem.mem_avail_gib,
            mem.mem_total_gib,
        },
    );

    while (!g_shutdown_requested.load(.acquire)) {
        var pfds = [_]std.posix.pollfd{.{
            .fd = listener.stream.handle,
            .events = std.posix.POLL.IN,
            .revents = 0,
        }};
        const ready = std.posix.poll(&pfds, 250) catch continue;
        if (ready <= 0) continue;
        const conn = listener.accept() catch continue;
        if (!tryAcquireQwenConnSlot()) {
            const tv_fast = std.posix.timeval{ .sec = 1, .usec = 0 };
            std.posix.setsockopt(conn.stream.handle, std.posix.SOL.SOCKET, std.posix.SO.SNDTIMEO, std.mem.asBytes(&tv_fast)) catch {};
            const body_503 = "{\"error\":{\"message\":\"Too many concurrent connections\",\"type\":\"server_error\"}}";
            var resp_buf: [256]u8 = undefined;
            const resp = std.fmt.bufPrint(
                &resp_buf,
                "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nRetry-After: 1\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                .{ body_503.len, body_503 },
            ) catch "";
            if (resp.len > 0) conn.stream.writeAll(resp) catch {};
            conn.stream.close();
            continue;
        }
        const th = std.Thread.spawn(.{}, handleConnection, .{ &ctx, conn }) catch {
            releaseQwenConnSlot();
            conn.stream.close();
            continue;
        };
        th.detach();
    }
    std.log.info("[ZIG-STRATA] Shutdown complete.", .{});
}

fn loadOptionalDflash2(allocator: std.mem.Allocator, lib: *cabi.StrataLib, eng_handle: *anyopaque, opts: *const cli_config.CliOptions) bool {
    if (opts.no_dflash) {
        std.log.info("[ZIG-STRATA] dflash=0 (--no-dflash)", .{});
        return false;
    }
    if (opts.dflash2_dir.len == 0) return false;
    if (lib.strata_load_dflash2) |fn_df2| {
        const df2_z = allocator.dupeZ(u8, opts.dflash2_dir) catch return false;
        defer allocator.free(df2_z);
        const rc = fn_df2(eng_handle, df2_z.ptr);
        if (rc == 0) {
            std.log.info("[ZIG-STRATA] DFlash2 parallel drafter loaded from {s}", .{opts.dflash2_dir});
            return true;
        }
        std.log.err("[ZIG-STRATA] strata_load_dflash2 failed (rc={d}) for {s}", .{ rc, opts.dflash2_dir });
        std.process.exit(1);
    }
    return false;
}

fn loadOptionalSidecars(allocator: std.mem.Allocator, lib: *cabi.StrataLib, eng_handle: *anyopaque, opts: *const cli_config.CliOptions) !void {
    if (opts.solospec_dir.len == 0) return;
    if (lib.strata_load_solospec_adapter) |fn_ss| {
        const ss_z = try allocator.dupeZ(u8, opts.solospec_dir);
        defer allocator.free(ss_z);
        const rc = fn_ss(eng_handle, ss_z.ptr);
        if (rc == 0) {
            std.log.info("[ZIG-STRATA] SoloSpec PEFT LoRA adapter loaded from {s}", .{opts.solospec_dir});
        } else {
            std.log.err("[ZIG-STRATA] strata_load_solospec_adapter failed (rc={d}) for {s}", .{ rc, opts.solospec_dir });
            std.process.exit(1);
        }
    } else {
        std.log.err("[ZIG-STRATA] --solospec-dir specified but library does not export strata_load_solospec_adapter", .{});
        std.process.exit(1);
    }
}

fn loadOptionalLoopPack(allocator: std.mem.Allocator, lib: *cabi.StrataLib, eng_handle: *anyopaque, opts: *const cli_config.CliOptions) !f32 {
    if (opts.loop_pack_dir.len == 0) return 0.0;
    if (lib.strata_load_loop_pack) |fn_lp| {
        const lp_z = try allocator.dupeZ(u8, opts.loop_pack_dir);
        defer allocator.free(lp_z);
        const rc = fn_lp(eng_handle, lp_z.ptr);
        if (rc == 0) {
            var eff_lp: i32 = 1;
            var eff_cd_omega: f32 = 0.0;
            if (lib.strata_set_default_loop_passes) |fn_dlp| eff_lp = fn_dlp(eng_handle, opts.default_loop_passes);
            if (lib.strata_set_default_loop_cd_omega) |fn_dcd| eff_cd_omega = fn_dcd(eng_handle, opts.default_loop_cd_omega);
            std.log.info("[ZIG-STRATA] Looped-core sidecar loaded from {s} (default_loop_passes={d}, default_cd_omega={d:.3})", .{ opts.loop_pack_dir, eff_lp, eff_cd_omega });
            return eff_cd_omega;
        }
        std.log.err("[ZIG-STRATA] strata_load_loop_pack failed (rc={d}) for {s}", .{ rc, opts.loop_pack_dir });
        std.process.exit(1);
    }
    std.log.err("[ZIG-STRATA] --loop-pack specified but library does not export strata_load_loop_pack", .{});
    std.process.exit(1);
}

fn loadOptionalPhoton(allocator: std.mem.Allocator, lib: *cabi.StrataLib, eng_handle: *anyopaque, opts: *cli_config.CliOptions) !void {
    if (!opts.photon_mode_set) {
        if (http_common.envStr("NEUTR_PHOTON_MODE")) |ev_pm| {
            opts.photon_mode = eng_mod.PhotonServerMode.parse(ev_pm) orelse {
                std.log.err("Invalid NEUTR_PHOTON_MODE '{s}': expected auto, on_demand, or always", .{ev_pm});
                std.process.exit(2);
            };
        }
    }
    if (opts.photon_c4_path.len == 0) {
        if (http_common.envStr("NEUTR_PHOTON_C4")) |ev_c4| {
            opts.photon_c4_path = ev_c4;
        }
    }
    if (!opts.photon_adaptive_r_c4_set) {
        if (http_common.envStr("NEUTR_PHOTON_ADAPTIVE_R_C4")) |ev_arc4| {
            const ar4 = std.fmt.parseFloat(f32, ev_arc4) catch {
                std.log.err("Invalid NEUTR_PHOTON_ADAPTIVE_R_C4 '{s}': expected finite number >= 0.0", .{ev_arc4});
                std.process.exit(2);
            };
            if (!std.math.isFinite(ar4) or ar4 < 0.0) {
                std.log.err("Invalid NEUTR_PHOTON_ADAPTIVE_R_C4 '{s}': expected finite number >= 0.0", .{ev_arc4});
                std.process.exit(2);
            }
            opts.photon_adaptive_r_c4 = ar4;
            opts.photon_adaptive_r_c4_set = true;
        }
    }

    if (opts.photon_path.len > 0) {
        if (lib.strata_load_photon_ex != null or lib.strata_load_photon != null) {
            const ph_z = try allocator.dupeZ(u8, opts.photon_path);
            defer allocator.free(ph_z);
            const rc = if (lib.strata_load_photon_ex) |fn_ph_ex|
                fn_ph_ex(eng_handle, ph_z.ptr, opts.photon_threshold, opts.photon_lazy_spans, opts.photon_front, opts.photon_tail, opts.photon_adaptive_r, opts.photon_decode_lazy)
            else
                lib.strata_load_photon.?(eng_handle, ph_z.ptr, opts.photon_threshold, opts.photon_lazy_spans);
            if (rc == 0) {
                std.log.info("[ZIG-STRATA] Opt-In Post-L2 PHOTON v5 loaded from {s} (mode={s}, threshold={d}, lazy_spans={d}, front={d}, tail={d}, adapt_r={d:.3}, decode_lazy={d})", .{
                    opts.photon_path,
                    opts.photon_mode.asStr(),
                    opts.photon_threshold,
                    opts.photon_lazy_spans,
                    opts.photon_front,
                    opts.photon_tail,
                    opts.photon_adaptive_r,
                    opts.photon_decode_lazy,
                });
            } else {
                std.log.err("[ZIG-STRATA] strata_load_photon failed (rc={d}) for {s}", .{ rc, opts.photon_path });
                std.process.exit(1);
            }
        } else {
            std.log.err("[ZIG-STRATA] --photon specified but library does not export strata_load_photon", .{});
            std.process.exit(1);
        }
    } else if (opts.photon_opts_set) {
        if (lib.strata_load_photon_ex) |fn_ph_ex| {
            _ = fn_ph_ex(eng_handle, null, opts.photon_threshold, opts.photon_lazy_spans, opts.photon_front, opts.photon_tail, opts.photon_adaptive_r, opts.photon_decode_lazy);
        } else if (lib.strata_load_photon) |fn_ph| {
            _ = fn_ph(eng_handle, null, opts.photon_threshold, opts.photon_lazy_spans);
        }
    }

    if (opts.photon_c4_path.len > 0) {
        if (lib.strata_load_photon_c4) |fn_c4| {
            const c4_z = try allocator.dupeZ(u8, opts.photon_c4_path);
            defer allocator.free(c4_z);
            const rc4 = fn_c4(eng_handle, c4_z.ptr, if (opts.photon_adaptive_r_c4_set) opts.photon_adaptive_r_c4 else 0.0);
            if (rc4 == 0) {
                std.log.info("[ZIG-STRATA] Secondary PHOTON C=4 adapter loaded from {s} (adapt_r_c4={d:.3})", .{
                    opts.photon_c4_path,
                    opts.photon_adaptive_r_c4,
                });
            } else {
                std.log.err("[ZIG-STRATA] strata_load_photon_c4 failed (rc={d}) for {s}", .{ rc4, opts.photon_c4_path });
                std.process.exit(1);
            }
        } else {
            std.log.err("[ZIG-STRATA] --photon-c4 specified but library does not export strata_load_photon_c4", .{});
            std.process.exit(1);
        }
    } else if (opts.photon_adaptive_r_c4_set) {
        if (lib.strata_load_photon_c4) |fn_c4| _ = fn_c4(eng_handle, null, opts.photon_adaptive_r_c4);
    }
}

fn loadOptionalVision(
    allocator: std.mem.Allocator,
    lib: *cabi.StrataLib,
    eng_handle: *anyopaque,
    opts: *const cli_config.CliOptions,
) !struct { loaded: bool, mode: eng_mod.VisionMode } {
    if (opts.vision_mode == .off) {
        std.log.info("[ZIG-STRATA] Vision disabled (--vision-mode off)", .{});
        return .{ .loaded = false, .mode = .off };
    }
    if (lib.strata_load_vision_ex == null and lib.strata_load_vision == null) {
        if (opts.vision_required) {
            std.log.err("[ZIG-STRATA] --vision specified but library does not export strata_load_vision", .{});
            std.process.exit(1);
        }
        return .{ .loaded = false, .mode = .off };
    }
    const vdir = if (opts.vision_dir_override.len > 0) opts.vision_dir_override else opts.model_dir;
    if (!opts.vision_required and !cli_config.detectDirHasVisionWeights(allocator, vdir)) {
        return .{ .loaded = false, .mode = .off };
    }
    const vdir_z = try allocator.dupeZ(u8, vdir);
    defer allocator.free(vdir_z);
    const want_dynamic: i32 = if (opts.vision_mode == .dynamic) 1 else 0;
    const rc: i32 = if (lib.strata_load_vision_ex) |fn_vis_ex|
        fn_vis_ex(eng_handle, vdir_z.ptr, want_dynamic)
    else blk: {
        _ = setenv("STRATA_VISION_DYNAMIC", if (want_dynamic != 0) "1" else "0", 1);
        break :blk lib.strata_load_vision.?(eng_handle, vdir_z.ptr);
    };
    if (rc == 0) {
        var vis_vram_b: i64 = 0;
        if (lib.strata_get_vision_info) |fn_vi| _ = fn_vi(eng_handle, null, null, null, null, &vis_vram_b);
        const eff_mode: eng_mod.VisionMode = if (lib.strata_get_vision_mode) |fn_vm|
            eng_mod.VisionMode.fromCMode(fn_vm(eng_handle))
        else if (lib.strata_load_vision_ex != null or vis_vram_b == 0)
            opts.vision_mode
        else
            .resident;
        std.log.info("[ZIG-STRATA] Vision FP32 ViT ready from {s} (mode={s}, idle_vram={d:.1} MiB, max_pixels={d}, video_max_tokens={d})", .{
            vdir,
            eff_mode.asStr(),
            @as(f64, @floatFromInt(vis_vram_b)) / (1024.0 * 1024.0),
            opts.vision_max_pixels,
            opts.video_max_tokens,
        });
        return .{ .loaded = true, .mode = eff_mode };
    }
    if (opts.vision_required) {
        std.log.err("[ZIG-STRATA] --vision specified but strata_load_vision failed (rc={d}) for {s}", .{ rc, vdir });
        std.process.exit(1);
    }
    std.log.warn("[ZIG-STRATA] Auto-load vision failed (rc={d}) for {s}; continuing text-only", .{ rc, vdir });
    return .{ .loaded = false, .mode = .off };
}

fn runWarmupAndVerifyTelemetry(
    allocator: std.mem.Allocator,
    tokenizer: *const tok_mod.Tokenizer,
    lib: *cabi.StrataLib,
    eng_handle: *anyopaque,
    opts: *const cli_config.CliOptions,
) !void {
    const warm_ids = try tokenizer.encode(allocator, "Hello");
    defer allocator.free(warm_ids);
    const w_in: []const i32 = if (warm_ids.len > 0) warm_ids else &[_]i32{1};
    const ft = lib.strata_prefill(eng_handle, w_in.ptr, @intCast(w_in.len), 0, null);
    var w_out: [8]i32 = undefined;
    _ = lib.strata_spec_decode_stream(
        eng_handle,
        ft,
        @intCast(w_in.len),
        6,
        opts.draft_k,
        opts.spec_min_p,
        null,
        0,
        null,
        null,
        &w_out,
    );
    var ex: [cabi.CH_COUNT]f32 = undefined;
    var tl: [cabi.CH_COUNT]f32 = undefined;
    lib.strata_get_telemetry(eng_handle, &ex, &tl);
    lib.strata_reset(eng_handle);
    var ex_sum: f64 = 0.0;
    for (ex) |v| ex_sum += @floatCast(v);
    if (opts.mode == .neutr and ex_sum != 0.0) {
        std.log.err("Warmup fail-closed NeuTR telemetry violation: unsafe_excess={d}", .{ex_sum});
        for (ex, 0..) |v, ci| {
            if (v != 0.0 or std.math.isNan(v) or tl[ci] != 0.0) {
                std.log.err("  warmup ch[{d}] {s}: excess={d} tail={d}", .{ ci, cabi.TELEMETRY_CHANNELS[ci], v, tl[ci] });
            }
        }
        std.process.exit(1);
    }
}

test "pickTrustedStrataLibInDir enforces owner, non-writable mode, regular file, and O_NOFOLLOW" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const base_path = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(base_path);
    const prefixes = [_][]const u8{"libstrata_qwen38_cuda_"};

    // Group/world-writable directory MUST be rejected.
    try std.posix.fchmodat(tmp.dir.fd, ".", 0o775, 0);
    try tmp.dir.writeFile(.{ .sub_path = "libstrata_qwen38_cuda_ok.so", .data = "ok" });
    try std.testing.expectEqual(@as(?[]u8, null), try pickTrustedStrataLibInDir(alloc, base_path, &prefixes, ".so"));

    // Owner-only directory (0o700) accepts non-writable regular file, skips writable file and symlink.
    try std.posix.fchmodat(tmp.dir.fd, ".", 0o700, 0);
    {
        const f_ok = try tmp.dir.openFile("libstrata_qwen38_cuda_ok.so", .{});
        defer f_ok.close();
        try std.posix.fchmod(f_ok.handle, 0o755);
    }
    try tmp.dir.writeFile(.{ .sub_path = "libstrata_qwen38_cuda_writable.so", .data = "bad" });
    {
        const f_bad = try tmp.dir.openFile("libstrata_qwen38_cuda_writable.so", .{});
        defer f_bad.close();
        try std.posix.fchmod(f_bad.handle, 0o666);
    }
    try tmp.dir.symLink("libstrata_qwen38_cuda_ok.so", "libstrata_qwen38_cuda_link.so", .{});

    const picked = (try pickTrustedStrataLibInDir(alloc, base_path, &prefixes, ".so")).?;
    defer alloc.free(picked);
    try std.testing.expect(std.mem.endsWith(u8, picked, "/libstrata_qwen38_cuda_ok.so"));

    // Only untrusted candidates left -> returns null (fail closed).
    try tmp.dir.deleteFile("libstrata_qwen38_cuda_ok.so");
    try std.testing.expectEqual(@as(?[]u8, null), try pickTrustedStrataLibInDir(alloc, base_path, &prefixes, ".so"));
}

test "Qwen HTTP parser validates headers and detects Transfer-Encoding for framing desync rejection" {
    try validateRawHttpHeaders("POST /v1/chat/completions HTTP/1.1", "Host: localhost\r\nContent-Length: 42\r\nAuthorization: Bearer abc");
    try std.testing.expectError(error.MalformedHttpHeader, validateRawHttpHeaders("GET /health HTTP/1.1", "Transfer-Encoding : "));
    try std.testing.expectError(error.MalformedHttpHeader, validateRawHttpHeaders("GET /health HTTP/1.1", "X-Foo: a\nX-Inject: b"));
    try std.testing.expectError(error.MalformedHttpHeader, validateRawHttpHeaders("GET /health\rHTTP/1.1", "Host: localhost"));
    try std.testing.expectError(error.DuplicateHttpHeader, validateRawHttpHeaders("POST /v1/chat/completions HTTP/1.1", "Content-Length: 2\r\nContent-Length: 2"));
    try std.testing.expectError(error.DuplicateHttpHeader, validateRawHttpHeaders("GET /v1/models HTTP/1.1", "Authorization: Bearer a\r\nAuthorization: Bearer b"));
    try std.testing.expectError(error.DuplicateHttpHeader, validateRawHttpHeaders("GET /v1/admin/moe_mode HTTP/1.1", "X-Admin-Key: a\r\nX-Admin-Key: b"));

    try std.testing.expect(hasTransferEncodingHeader("Host: localhost\r\nTransfer-Encoding: chunked"));
    try std.testing.expect(hasTransferEncodingHeader("Content-Length: 5\r\ntransfer-encoding: gzip"));
    try std.testing.expect(!hasTransferEncodingHeader("Host: localhost\r\nContent-Length: 42\r\nContent-Type: application/json"));
}

test "405 Method Not Allowed fallback suppresses response body for HEAD requests" {
    const alloc = std.testing.allocator;
    var buf = std.ArrayList(u8).init(alloc);
    defer buf.deinit();

    try server_ctx.sendErrorJsonWithCodeMaybeHead(
        alloc,
        buf.writer(),
        405,
        "Method not allowed",
        "invalid_request_error",
        null,
        true,
    );
    try std.testing.expect(std.mem.startsWith(u8, buf.items, "HTTP/1.1 405 "));
    const hdr_end = std.mem.indexOf(u8, buf.items, "\r\n\r\n") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(usize, 0), buf.items.len - (hdr_end + 4));
}
