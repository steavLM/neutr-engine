// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// anthropic_routes.zig -- Anthropic `/v1/messages` & `/count_tokens` Handlers
// =============================================================================
// Translates Anthropic Messages API requests onto NeuTR's native chat, vision,
// tool-shield, and streaming SSE pipeline using `server_http_common.zig`.
// =============================================================================

const std = @import("std");

const http_common = @import("server_http_common.zig");
const server_ctx = @import("server_ctx.zig");
const eng_mod = @import("engine.zig");
const tok_mod = @import("tokenizer.zig");
const tool_gram = @import("tool_grammar.zig");
const admin_routes = @import("admin_routes.zig");
const vision_mod = @import("vision.zig");
const anthropic = @import("anthropic.zig");
const tool_shield = @import("tool_id_shield.zig");
const orbital_sessions = @import("glimmer_orbital_sessions.zig");
const orbital_routes = @import("orbital_routes.zig");
const grammar_req = @import("grammar_request.zig");

const ServerCtx = server_ctx.ServerCtx;
const sendJson = server_ctx.sendJson;
const sendAnthropicErrorJson = server_ctx.sendAnthropicErrorJson;

fn exactPrefixParseErrMsg(err: http_common.ExactPrefixParseError) []const u8 {
    return switch (err) {
        error.InvalidRequireExactPrefix => "Invalid require_exact_prefix: expected boolean",
        error.InvalidParentPrefixId => "Invalid parent_prefix_id: expected non-empty string (<= 256 bytes)",
        error.InvalidRequireExactPrefixTokens => "Invalid require_exact_prefix_tokens: expected positive integer >= 1",
    };
}

fn submitErrorMessage(err: anyerror) []const u8 {
    return switch (err) {
        error.ExactPrefixTokensExceedPrompt => "require_exact_prefix_tokens exceeds prompt token count",
        error.ConflictingGrammarConstraints => "Conflicting output_config.format and tool grammar constraints",
        error.AsyncGrammarDisabled => "Structured output grammar is disabled (--async-grammar off)",
        else => server_ctx.visionErrorMessage(err),
    };
}

fn ownerHashFromMetaHeaders(req_hdrs: server_ctx.RequestMetaHeaders) [32]u8 {
    if (comptime @hasField(server_ctx.RequestMetaHeaders, "owner_hash")) {
        return req_hdrs.owner_hash;
    }
    if (comptime @hasField(server_ctx.RequestMetaHeaders, "orbital_owner_hash")) {
        return req_hdrs.orbital_owner_hash;
    }
    const x_api_key: ?[]const u8 = if (comptime @hasField(server_ctx.RequestMetaHeaders, "x_api_key"))
        req_hdrs.x_api_key
    else if (comptime @hasField(server_ctx.RequestMetaHeaders, "x_api_key_hdr"))
        req_hdrs.x_api_key_hdr
    else
        null;
    if (x_api_key) |raw| {
        const t = std.mem.trim(u8, raw, " \t\r\n");
        if (t.len > 0) return orbital_sessions.ownerHashFromKey(t);
    }
    const auth_hdr: ?[]const u8 = if (comptime @hasField(server_ctx.RequestMetaHeaders, "auth_header"))
        req_hdrs.auth_header
    else if (comptime @hasField(server_ctx.RequestMetaHeaders, "auth_hdr"))
        req_hdrs.auth_hdr
    else
        null;
    const x_admin_key: ?[]const u8 = if (comptime @hasField(server_ctx.RequestMetaHeaders, "x_admin_key"))
        req_hdrs.x_admin_key
    else if (comptime @hasField(server_ctx.RequestMetaHeaders, "x_admin_key_hdr"))
        req_hdrs.x_admin_key_hdr
    else
        null;
    return orbital_routes.ownerHashFromHeaders(auth_hdr, x_admin_key);
}

fn translateErrMsg(err: anthropic.TranslateError) []const u8 {
    return switch (err) {
        error.MissingMessages, error.InvalidMessages => "messages must be a non-empty list",
        error.InvalidSystem => "system must be a string or array of text blocks",
        error.ToolChoiceRequiresTools => "tool_choice='any' requires a non-empty tools list",
        error.UnknownToolChoiceFunction => "tool_choice specifies a tool not found in tools",
        error.InvalidToolChoice => "Invalid tool_choice object",
        error.InvalidThinkingConfig => "Invalid thinking config: expected type 'enabled', 'disabled', or 'adaptive'",
        error.InvalidPhotonMode => "Invalid photon mode: expected boolean or 'off', 'auto', 'fast', 'c4', 'c8'",
        error.OutOfMemory => "Out of memory",
    };
}

pub fn handleCountTokens(
    allocator: std.mem.Allocator,
    ctx: *ServerCtx,
    writer: anytype,
    obj: std.json.ObjectMap,
) void {
    if (orbital_routes.hasOrbitalSessionField(obj) and (!ctx.orbital_is_lossy_tier or ctx.orbital_session_mgr == null)) {
        sendAnthropicErrorJson(
            allocator,
            writer,
            403,
            "orbital_session_id requires --hyperdrive superluminal and --orbital-lazy-prefill (:8086 only; forbidden on :8085 lossless)",
            "permission_error",
        ) catch {};
        return;
    }

    var tr = anthropic.translateRequest(
        allocator,
        obj,
        ctx.engine.cfg.default_enable_thinking,
        ctx.engine.cfg.default_reasoning_effort,
        ctx.chat_template,
    ) catch |err| {
        sendAnthropicErrorJson(allocator, writer, 400, translateErrMsg(err), "invalid_request_error") catch {};
        return;
    };
    defer tr.deinit();

    const render_tools: ?[]const std.json.Value = tr.tools;
    var media = vision_mod.extractMediaFromMessages(allocator, tr.messages) catch {
        sendAnthropicErrorJson(allocator, writer, 400, "Failed to extract image/video blocks", "invalid_request_error") catch {};
        return;
    };
    defer media.deinit(allocator);

    var sanitized_cnt_msgs = server_ctx.sanitizeToolRoleMessages(allocator, ctx.engine.tokenizer, tr.messages) catch {
        sendAnthropicErrorJson(allocator, writer, 500, "Failed to sanitize tool messages", "api_error") catch {};
        return;
    };
    defer if (sanitized_cnt_msgs) |*sm| sm.deinit();
    const render_cnt_msgs = if (sanitized_cnt_msgs) |sm| sm.messages else tr.messages;

    const rendered = tok_mod.renderChat(
        allocator,
        ctx.chat_template,
        render_cnt_msgs,
        render_tools,
        tr.enable_thinking,
        tr.reasoning_effort,
        true,
        true,
    ) catch {
        sendAnthropicErrorJson(allocator, writer, 400, "Failed to render Anthropic messages", "invalid_request_error") catch {};
        return;
    };
    defer allocator.free(rendered);

    const toks = ctx.engine.tokenizer.encode(allocator, rendered) catch {
        sendAnthropicErrorJson(allocator, writer, 500, "Tokenization failed", "api_error") catch {};
        return;
    };
    defer allocator.free(toks);

    var total_tokens: usize = toks.len;
    if (media.items.len > 0) {
        const vcfg: vision_mod.PreprocessConfig = .{
            .max_pixels = ctx.engine.cfg.vision_max_pixels,
        };
        for (media.items) |mitem| {
            var img = vision_mod.preprocessMediaItem(
                allocator,
                mitem,
                vcfg,
                ctx.engine.cfg.video_max_tokens,
                ctx.engine.cfg.vision_allow_file_uri,
            ) catch |err| {
                sendAnthropicErrorJson(allocator, writer, 400, server_ctx.visionErrorMessage(err), "invalid_request_error") catch {};
                return;
            };
            defer img.deinit(allocator);
            const merged = img.grid.numMerged(2);
            if (merged > 1) total_tokens += (merged - 1);
        }
    }

    var buf: [64]u8 = undefined;
    const out = std.fmt.bufPrint(&buf, "{{\"input_tokens\":{d}}}", .{total_tokens}) catch return;
    sendJson(writer, 200, out, "") catch {};
}

pub fn handleMessages(
    allocator: std.mem.Allocator,
    ctx: *ServerCtx,
    conn: std.net.Server.Connection,
    writer: anytype,
    obj: std.json.ObjectMap,
    req_hdrs: server_ctx.RequestMetaHeaders,
) void {
    const req_model = if (obj.get("model")) |mv|
        (if (mv == .string and mv.string.len > 0) mv.string else ctx.engine.cfg.served_models[0])
    else
        ctx.engine.cfg.served_models[0];

    const desired_moe_mode = ctx.resolveDesiredMoeMode(req_model);
    if (desired_moe_mode) |want_mode| {
        eng_mod.validateMoeModeSwitchPolicy(ctx.engine.cfg.hyperdrive_cfg.tier, ctx.engine.cfg.server_port, want_mode) catch {
            sendAnthropicErrorJson(
                allocator,
                writer,
                403,
                "FAIL-CLOSED LOSSLESS VIOLATION: requesting 3-bit MoE precision is forbidden on :8085 / --hyperdrive lossless; use --hyperdrive superluminal on :8086",
                "invalid_request_error",
            ) catch {};
            return;
        };
        if (!ctx.allow_request_hotswap) {
            const active_mode = ctx.engine.currentMoeMode();
            if (want_mode != active_mode) {
                sendAnthropicErrorJson(allocator, writer, 409, "Requested MoE precision differs from active precision and per-request hotswap is disabled", "invalid_request_error") catch {};
                return;
            }
        }
    }

    const stream = server_ctx.jsonBool(obj, "stream", false);
    const max_tokens_i64 = server_ctx.jsonInt(obj, "max_tokens", @intCast(ctx.engine.cfg.default_max_tokens));
    if (max_tokens_i64 < 0) {
        sendAnthropicErrorJson(allocator, writer, 400, "max_tokens must be non-negative", "invalid_request_error") catch {};
        return;
    }
    var req_prefill_only = server_ctx.jsonBool(obj, "prefill_only", false);
    var req_ephemeral_prefix = server_ctx.jsonBool(obj, "ephemeral", false);
    var req_prefix_id: ?[]const u8 = server_ctx.jsonNonEmptyStr(obj, "prefix_id");
    const extra_obj: ?std.json.ObjectMap = if (obj.get("extra_body")) |eb|
        (if (eb == .object) eb.object else null)
    else
        null;
    const metadata_obj: ?std.json.ObjectMap = if (obj.get("metadata")) |mv_meta|
        (if (mv_meta == .object) mv_meta.object else null)
    else
        null;
    if (extra_obj) |ebo| {
        if (!req_prefill_only) req_prefill_only = server_ctx.jsonBool(ebo, "prefill_only", false);
        if (!req_ephemeral_prefix) req_ephemeral_prefix = server_ctx.jsonBool(ebo, "ephemeral", false);
        if (req_prefix_id == null) req_prefix_id = server_ctx.jsonNonEmptyStr(ebo, "prefix_id");
    }
    if (metadata_obj) |mo| {
        if (!req_prefill_only) req_prefill_only = server_ctx.jsonBool(mo, "prefill_only", false);
        if (!req_ephemeral_prefix) req_ephemeral_prefix = server_ctx.jsonBool(mo, "ephemeral", false);
        if (req_prefix_id == null) req_prefix_id = server_ctx.jsonNonEmptyStr(mo, "prefix_id");
    }
    const exact_prefix_opts = http_common.parseExactPrefixOpts(obj, extra_obj, metadata_obj) catch |err| {
        sendAnthropicErrorJson(allocator, writer, 400, exactPrefixParseErrMsg(err), "invalid_request_error") catch {};
        return;
    };
    var grammar_spec = grammar_req.parseAnthropicMessagesRequest(allocator, obj) catch |err| {
        const st: u16 = if (err == error.OutOfMemory) 500 else 400;
        const etype = if (st == 500) "api_error" else "invalid_request_error";
        sendAnthropicErrorJson(allocator, writer, st, grammar_req.errorMessage(err), etype) catch {};
        return;
    };
    defer grammar_spec.deinit(allocator);
    const prefill_only = req_prefill_only or (max_tokens_i64 == 0);
    const prefix_tag_hash = admin_routes.hashPrefixId(req_prefix_id);

    const temperature = server_ctx.jsonFloat(obj, "temperature", 0.0);
    const top_p = server_ctx.jsonFloat(obj, "top_p", 1.0);
    const top_k: i32 = @intCast(server_ctx.jsonInt(obj, "top_k", 0));
    const min_p = server_ctx.jsonFloat(obj, "min_p", 0.0);
    const rep_pen = server_ctx.jsonFloat(obj, "repetition_penalty", 1.0);
    const disable_spec = server_ctx.jsonBool(obj, "disable_spec", false);
    const seed: ?u64 = if (obj.get("seed")) |sv| (if (sv == .integer) @as(u64, @bitCast(sv.integer)) else null) else null;

    var req_loop_passes: u8 = 0;
    if (obj.get("loop_passes")) |lv| {
        if (lv == .integer and lv.integer >= 1 and lv.integer <= @as(i64, ctx.engine.max_loop_passes)) {
            req_loop_passes = @intCast(lv.integer);
        }
    }

    var stops_list = std.ArrayList([]const u8).init(allocator);
    defer stops_list.deinit();
    if (obj.get("stop_sequences")) |sv| {
        if (sv == .array) {
            for (sv.array.items) |it| {
                if (it == .string and it.string.len > 0) stops_list.append(it.string) catch return;
            }
        }
    }

    var tr = anthropic.translateRequest(
        allocator,
        obj,
        ctx.engine.cfg.default_enable_thinking,
        ctx.engine.cfg.default_reasoning_effort,
        ctx.chat_template,
    ) catch |err| {
        sendAnthropicErrorJson(allocator, writer, 400, translateErrMsg(err), "invalid_request_error") catch {};
        return;
    };
    defer tr.deinit();

    const owner_hash: [32]u8 = if (ctx.valid_keys.len > 0 or ctx.admin_keys.len > 0)
        ownerHashFromMetaHeaders(req_hdrs)
    else
        .{0} ** 32;
    var orb_rw = orbital_routes.maybeRewriteMessagesForOrbitalSessionEx(
        allocator,
        ctx.orbital_is_lossy_tier,
        ctx.orbital_session_mgr,
        ctx.orbital_lazy_tail,
        ctx.orbital_lazy_budget,
        @intCast(@max(ctx.engine.model_cfg.max_context, 0)),
        obj,
        tr.messages,
        owner_hash,
        .{
            .vision_enabled = ctx.engine.cfg.has_vision,
            .active_vit_hash = orbital_routes.deriveActiveVitHash("qwen", ctx.engine.cfg.model_dir),
        },
    ) catch |err| {
        switch (err) {
            error.OrbitalForbiddenOnLossless => sendAnthropicErrorJson(allocator, writer, 403, "orbital_session_id requires --hyperdrive superluminal and --orbital-lazy-prefill (:8086 only; forbidden on :8085 lossless)", "permission_error") catch {},
            error.OrbitalSessionNotFound => sendAnthropicErrorJson(allocator, writer, 404, "Orbital session not found", "not_found_error") catch {},
            else => sendAnthropicErrorJson(allocator, writer, 500, @errorName(err), "api_error") catch {},
        }
        return;
    };
    defer if (orb_rw) |*rw| rw.deinit();
    const eff_anth_msgs = if (orb_rw) |rw| rw.messages else tr.messages;

    const raw_allowed_tools: ?std.json.Value = obj.get("allowed_tools");
    const allowed_tools_owned: ?[]const []const u8 = tool_gram.parseAllowedTools(
        allocator,
        raw_allowed_tools,
        tr.tools,
        tr.tool_choice,
    ) catch |err| {
        const msg = switch (err) {
            error.InvalidAllowedTools => "Invalid allowed_tools: expected an array of non-empty tool name strings",
            error.UnknownAllowedTool => "allowed_tools contains a tool name not present in tools",
            error.AllowedToolsConflictWithNamedChoice => "allowed_tools conflicts with named tool_choice",
            error.RequiredToolChoiceWithEmptyAllowedTools => "allowed_tools cannot be empty when tool_choice is 'any'",
            error.OutOfMemory => "Out of memory",
        };
        sendAnthropicErrorJson(allocator, writer, if (err == error.OutOfMemory) 500 else 400, msg, if (err == error.OutOfMemory) "api_error" else "invalid_request_error") catch {};
        return;
    };
    defer if (allowed_tools_owned) |at| allocator.free(at);
    const allowed_tools_slice: ?[]const []const u8 = allowed_tools_owned;

    // Prefix-preserving: ALWAYS render full unfiltered `tr.tools` so token-0 KV prefix stays 100% reusable!
    const render_tools: ?[]const std.json.Value = tr.tools;
    const parse_tools_enabled = (tr.tools != null) and
        (tr.tool_choice != .none) and
        !(allowed_tools_slice != null and allowed_tools_slice.?.len == 0);
    const eff_tools: ?[]const std.json.Value = if (parse_tools_enabled) tr.tools else null;
    var media = vision_mod.extractMediaFromMessages(allocator, eff_anth_msgs) catch {
        sendAnthropicErrorJson(allocator, writer, 400, "Failed to extract image/video blocks from messages", "invalid_request_error") catch {};
        return;
    };
    defer media.deinit(allocator);

    var sanitized_anth_msgs = server_ctx.sanitizeUntrustedMessages(
        allocator,
        ctx.engine.tokenizer,
        eff_anth_msgs,
        if (orb_rw) |rw| rw.memory_index else null,
    ) catch {
        sendAnthropicErrorJson(allocator, writer, 500, "Failed to sanitize untrusted messages", "api_error") catch {};
        return;
    };
    defer if (sanitized_anth_msgs) |*sm| sm.deinit();
    if (sanitized_anth_msgs) |sm| ctx.engine.recordSpoofAttemptsBlocked(sm.neutralized_count);
    const render_anth_msgs = if (sanitized_anth_msgs) |sm| sm.messages else eff_anth_msgs;

    const rendered = tok_mod.renderChat(
        allocator,
        ctx.chat_template,
        render_anth_msgs,
        render_tools,
        tr.enable_thinking,
        tr.reasoning_effort,
        true,
        true,
    ) catch {
        sendAnthropicErrorJson(allocator, writer, 400, "Failed to render Anthropic messages", "invalid_request_error") catch {};
        return;
    };
    defer allocator.free(rendered);
    // Qwen Tier 2 (:8086 armed only): live-tail query from the final user turn (offsets computed in submit).
    const orb_query_owned: ?[]u8 = if (ctx.orbital_c2c.armed)
        (orbital_routes.extractQueryText(allocator, eff_anth_msgs) catch null)
    else
        null;
    defer if (orb_query_owned) |q| allocator.free(q);

    const agent_meta = server_ctx.resolveAgentRequestMeta(req_hdrs, obj, ctx.board);

    var anth_session_id: ?[]const u8 = server_ctx.jsonNonEmptyStr(obj, "session_id") orelse req_hdrs.session_id;
    var anth_park: bool = server_ctx.jsonBool(obj, "park", false);
    var anth_park_ttl_ms: u64 = 0;
    if (obj.get("park_ttl_ms")) |tv| {
        if (tv == .integer and tv.integer > 0) anth_park_ttl_ms = @intCast(tv.integer);
    }
    var anth_branch_group_id: ?[]const u8 = server_ctx.jsonNonEmptyStr(obj, "branch_group_id");
    var anth_branch_idx: usize = 0;
    if (obj.get("branch_idx")) |bv| {
        if (bv == .integer and bv.integer >= 0) anth_branch_idx = @intCast(bv.integer);
    }
    if (obj.get("metadata")) |mv_meta| {
        if (mv_meta == .object) {
            if (anth_session_id == null) anth_session_id = server_ctx.jsonNonEmptyStr(mv_meta.object, "session_id");
            if (!anth_park) anth_park = server_ctx.jsonBool(mv_meta.object, "park", false);
            if (anth_branch_group_id == null) anth_branch_group_id = server_ctx.jsonNonEmptyStr(mv_meta.object, "branch_group_id");
        }
    }

    const req = ctx.engine.submit(rendered, .{
        .max_tokens = @intCast(max_tokens_i64),
        .temperature = temperature,
        .top_p = top_p,
        .top_k = top_k,
        .min_p = min_p,
        .repetition_penalty = rep_pen,
        .seed = seed,
        .stops = stops_list.items,
        .desired_moe_mode = desired_moe_mode,
        .is_chat = true,
        .started_in_think = tr.enable_thinking,
        .thinking_disabled = !tr.enable_thinking,
        .loop_passes = req_loop_passes,
        .disable_spec = disable_spec,
        .photon_req_mode = tr.photon_req_mode,
        .tool_choice = tr.tool_choice,
        .tools_json = render_tools,
        .allowed_tools = allowed_tools_slice,
        .parallel_tool_calls = tr.parallel_tool_calls,
        .media_items = media.items,
        .force_prefix_save = agent_meta.force_prefix_save or prefill_only,
        .prefill_only = prefill_only,
        .ephemeral_prefix = req_ephemeral_prefix,
        .prefix_tag_hash = prefix_tag_hash,
        .exact_prefix_opts = exact_prefix_opts,
        .grammar_spec = grammar_spec,
        .team_hash = agent_meta.team_hash,
        .session_id = anth_session_id,
        .park = anth_park,
        .park_ttl_ms = anth_park_ttl_ms,
        .branch_group_id = anth_branch_group_id,
        .branch_idx = anth_branch_idx,
        .orbital_live_tail = if (ctx.orbital_c2c.armed) .{
            .query_text = orb_query_owned orelse "",
            .mem_text = if (orb_rw) |rw| rw.context_text else "",
            .mem_prov_spans = if (orb_rw) |rw| rw.prov_spans else &.{},
        } else null,
    }) catch |err| {
        sendAnthropicErrorJson(allocator, writer, 400, submitErrorMessage(err), "invalid_request_error") catch {};
        return;
    };
    defer {
        req.cancelled.store(true, .release);
        req.release();
    }

    var hex_buf: [24]u8 = undefined;
    const hex_id = ctx.nextHexId(&hex_buf);
    var msg_id_buf: [32]u8 = undefined;
    const msg_id = std.fmt.bufPrint(&msg_id_buf, "msg_{s}", .{hex_id}) catch "msg_0";
    const prompt_tok_count = req.prompt_tokens.len;

    if (!stream) {
        writeMessagesNonStreaming(allocator, ctx, conn, writer, req, msg_id, req_model, hex_id, eff_tools, allowed_tools_slice);
        return;
    }

    writeMessagesStreaming(allocator, ctx, conn, writer, req, msg_id, req_model, hex_id, prompt_tok_count, tr.enable_thinking, eff_tools, allowed_tools_slice);
}

fn writeMessagesNonStreaming(
    allocator: std.mem.Allocator,
    ctx: *ServerCtx,
    conn: std.net.Server.Connection,
    writer: anytype,
    req: *eng_mod.GenRequest,
    msg_id: []const u8,
    req_model: []const u8,
    hex_id: []const u8,
    eff_tools: ?[]const std.json.Value,
    allowed_tools_slice: ?[]const []const u8,
) void {
    var done_stats: ?eng_mod.DoneStats = null;
    defer if (done_stats) |*ds| ds.deinit(allocator);

    while (true) {
        const ev = req.event_q.popTimeout(500 * std.time.ns_per_ms) orelse {
            if (http_common.isClientDisconnected(conn.stream.handle)) return;
            continue;
        };
        switch (ev) {
            .admitted, .think_open, .think_close, .tool_call_open, .tool_call_close => {},
            .delta => |s| allocator.free(s),
            .prefix_miss => |miss| {
                var msg_buf: [256]u8 = undefined;
                const msg = http_common.formatPrefixMissMessage(&msg_buf, miss);
                sendAnthropicErrorJson(allocator, writer, 409, msg, "prefix_cache_miss") catch {};
                return;
            },
            .err => |msg| {
                defer allocator.free(msg);
                const err_code: u16 = if (std.mem.eql(u8, msg, "HotswapDisabled")) 409 else 500;
                const err_type = if (err_code == 409) "invalid_request_error" else "api_error";
                sendAnthropicErrorJson(allocator, writer, err_code, msg, err_type) catch {};
                return;
            },
            .done => |ds| {
                done_stats = ds;
                break;
            },
        }
    }
    const ds = done_stats.?;
    const use_token_id_shield = (ds.token_ids != null and ctx.engine.tool_ids.hasToolCallTokens());
    var pa = if (use_token_id_shield) blk_ash: {
        const sp = tool_shield.parseAssistantFromTokenIds(
            allocator,
            ctx.engine.tokenizer,
            ds.token_ids.?,
            ctx.engine.tool_ids,
            eff_tools != null,
            eff_tools,
            hex_id[0..12],
            ds.started_in_think,
        ) catch return;
        ctx.engine.recordSpoofAttemptsBlocked(sp.spoof_attempts_detected);
        break :blk_ash sp.parsed;
    } else tok_mod.parseAssistantOutputByToken(
        allocator,
        ds.full_text,
        eff_tools != null,
        eff_tools,
        hex_id[0..12],
        ds.started_in_think,
        ds.think_open_byte_pos,
        ds.think_close_byte_pos,
        allowed_tools_slice,
    ) catch return;
    defer pa.deinit();
    if (use_token_id_shield) {
        tok_mod.filterParsedAssistantAllowedTools(&pa, allowed_tools_slice);
    }

    const resp_json = anthropic.formatMessageResponse(
        allocator,
        msg_id,
        req_model,
        pa,
        ds.finish_reason,
        ds.prompt_tokens,
        ds.prefix_cached_tokens,
        ds.completion_tokens,
    ) catch return;
    defer allocator.free(resp_json);

    var hdr_extra_buf: [256]u8 = undefined;
    const hdr_extra = std.fmt.bufPrint(
        &hdr_extra_buf,
        "X-NeuTR-Mode: {s}\r\nX-NeuTR-MoE-Precision: {s}\r\nX-NeuTR-Unsafe-Excess: {d:.6}\r\n",
        .{ ctx.engine.cfg.mode.asStr(), ds.moe_mode.asStr(), ds.unsafe_excess_total },
    ) catch "";
    sendJson(writer, 200, resp_json, hdr_extra) catch {};
}

fn writeMessagesStreaming(
    allocator: std.mem.Allocator,
    ctx: *ServerCtx,
    conn: std.net.Server.Connection,
    writer: anytype,
    req: *eng_mod.GenRequest,
    msg_id: []const u8,
    req_model: []const u8,
    hex_id: []const u8,
    prompt_tok_count: usize,
    enable_thinking: bool,
    eff_tools: ?[]const std.json.Value,
    allowed_tools_slice: ?[]const []const u8,
) void {
    const tcp_nodelay: c_int = 1;
    std.posix.setsockopt(conn.stream.handle, std.posix.IPPROTO.TCP, std.posix.TCP.NODELAY, std.mem.asBytes(&tcp_nodelay)) catch {};

    var first_ev: eng_mod.StreamEvent = undefined;
    while (true) {
        if (req.event_q.popTimeout(500 * std.time.ns_per_ms)) |ev| {
            first_ev = ev;
            break;
        }
        if (http_common.isClientDisconnected(conn.stream.handle)) return;
    }
    if (first_ev == .prefix_miss) {
        var msg_buf: [256]u8 = undefined;
        const msg = http_common.formatPrefixMissMessage(&msg_buf, first_ev.prefix_miss);
        sendAnthropicErrorJson(allocator, writer, 409, msg, "prefix_cache_miss") catch {};
        return;
    }
    if (first_ev == .err) {
        defer allocator.free(first_ev.err);
        const err_code: u16 = if (std.mem.eql(u8, first_ev.err, "HotswapDisabled")) 409 else 500;
        const err_type = if (err_code == 409) "invalid_request_error" else "api_error";
        sendAnthropicErrorJson(allocator, writer, err_code, first_ev.err, err_type) catch {};
        return;
    }

    var hdr_extra_buf: [256]u8 = undefined;
    const hdr_extra = std.fmt.bufPrint(
        &hdr_extra_buf,
        "X-NeuTR-Mode: {s}\r\nX-NeuTR-MoE-Precision: {s}\r\n",
        .{ ctx.engine.cfg.mode.asStr(), req.served_moe_mode.asStr() },
    ) catch "";
    http_common.writeSseHeaders(writer, hdr_extra) catch {
        first_ev.deinit(allocator);
        return;
    };

    var sse_buf = std.ArrayList(u8).init(allocator);
    defer sse_buf.deinit();

    var emitter = anthropic.AnthropicStreamEmitter(@TypeOf(writer)){
        .w_out = writer,
        .buf = &sse_buf,
    };
    emitter.writeMessageStart(msg_id, req_model, prompt_tok_count, 0) catch {
        first_ev.deinit(allocator);
        return;
    };

    var stream_parser = tok_mod.StreamChatParser.initTokenIdShielded(
        allocator,
        enable_thinking,
        eff_tools != null,
        eff_tools,
        hex_id[0..12],
        ctx.engine.tool_ids.hasToolCallTokens(),
    );
    stream_parser.allowed_tools = allowed_tools_slice;
    defer stream_parser.deinit();

    var done_stats: ?eng_mod.DoneStats = null;
    defer if (done_stats) |*ds| ds.deinit(allocator);

    switch (first_ev) {
        .admitted => {},
        .delta => |txt| {
            defer allocator.free(txt);
            stream_parser.feed(txt, &emitter) catch return;
        },
        .think_open => stream_parser.onThinkOpen(),
        .think_close => stream_parser.onThinkClose(&emitter) catch return,
        .tool_call_open => stream_parser.onToolCallOpen(&emitter) catch return,
        .tool_call_close => stream_parser.onToolCallClose(&emitter) catch return,
        .done => |ds| done_stats = ds,
        .prefix_miss => unreachable,
        .err => unreachable,
    }

    var idle_ticks: u32 = 0;
    while (done_stats == null) {
        const ev = req.event_q.popTimeout(1000 * std.time.ns_per_ms) orelse {
            if (http_common.isClientDisconnected(conn.stream.handle)) return;
            idle_ticks += 1;
            if (idle_ticks >= 10) {
                idle_ticks = 0;
                http_common.writeSseEvent(writer, "ping", "{\"type\":\"ping\"}") catch return;
            }
            continue;
        };
        idle_ticks = 0;
        switch (ev) {
            .admitted => {},
            .delta => |txt| {
                defer allocator.free(txt);
                stream_parser.feed(txt, &emitter) catch return;
            },
            .think_open => stream_parser.onThinkOpen(),
            .think_close => stream_parser.onThinkClose(&emitter) catch return,
            .tool_call_open => stream_parser.onToolCallOpen(&emitter) catch return,
            .tool_call_close => stream_parser.onToolCallClose(&emitter) catch return,
            .done => |ds| {
                done_stats = ds;
                break;
            },
            .prefix_miss => |miss| {
                var msg_buf: [256]u8 = undefined;
                const msg = http_common.formatPrefixMissMessage(&msg_buf, miss);
                sse_buf.clearRetainingCapacity();
                const sw = sse_buf.writer();
                sw.writeAll("{\"type\":\"error\",\"error\":{\"type\":\"prefix_cache_miss\",\"message\":") catch return;
                std.json.stringify(msg, .{}, sw) catch return;
                sw.writeAll("}}") catch return;
                http_common.writeSseEvent(writer, "error", sse_buf.items) catch {};
                return;
            },
            .err => |msg| {
                defer allocator.free(msg);
                sse_buf.clearRetainingCapacity();
                const sw = sse_buf.writer();
                sw.writeAll("{\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":") catch return;
                std.json.stringify(msg, .{}, sw) catch return;
                sw.writeAll("}}") catch return;
                http_common.writeSseEvent(writer, "error", sse_buf.items) catch {};
                return;
            },
        }
    }

    stream_parser.finish(&emitter) catch return;
    ctx.engine.recordSpoofAttemptsBlocked(stream_parser.spoof_attempts_detected);
    const ds = done_stats.?;
    emitter.writeMessageEnd(ds.finish_reason, ds.prompt_tokens, ds.prefix_cached_tokens, ds.completion_tokens) catch {};
}

test "anthropic_routes: handleCountTokens rejects orbital_session_id on :8085 lossless with 403" {
    const alloc = std.testing.allocator;
    var fake_ctx: ServerCtx = undefined;
    fake_ctx.orbital_is_lossy_tier = false;
    fake_ctx.orbital_session_mgr = null;

    for ([_][]const u8{
        "{\"model\":\"test\",\"orbital_session_id\":\"s1\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        "{\"model\":\"test\",\"extra_body\":{\"orbital_session_id\":null},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
    }) |body| {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, body, .{});
        defer p.deinit();
        var out = std.ArrayList(u8).init(alloc);
        defer out.deinit();
        handleCountTokens(alloc, &fake_ctx, out.writer(), p.value.object);
        try std.testing.expect(std.mem.startsWith(u8, out.items, "HTTP/1.1 403"));
        try std.testing.expect(std.mem.indexOf(u8, out.items, "\"permission_error\"") != null);
    }
}

test "anthropic_routes: prefix_miss returns HTTP 409 prefix_cache_miss before SSE 200 headers and output_config.format parses" {
    const alloc = std.testing.allocator;
    const MockFree = struct {
        fn freeFn(_: *anyopaque, _: i32) callconv(.c) void {}
    };
    var dummy: u8 = 0;
    var lib: @import("cabi.zig").StrataLib = undefined;
    lib.strata_prefix_free = &MockFree.freeFn;

    var grace_suf = try @import("grace_soc.zig").GraceSlotSuffixPool.init(alloc, 2, false, 0);
    defer grace_suf.deinit();
    const grace_ple = try @import("grace_soc.zig").GracePlePrefetcher.init(alloc, .{}, null, "", -1, false);
    defer grace_ple.deinit();

    var eng = eng_mod.NeuTRServingEngine{
        .allocator = alloc,
        .lib = &lib,
        .eng_handle = @ptrCast(&dummy),
        .model_cfg = .{ .n_layers = 40, .vocab = 16, .use_cuda = 0, .use_cuda_graph = 0, .max_context = 4096 },
        .tokenizer = undefined,
        .cfg = .{ .served_models = &.{"qwen4"} },
        .created_ts = 0,
        .max_slots = 2,
        .prefix_cache = eng_mod.PrefixCache.init(alloc, &lib, @ptrCast(&dummy), 4, 2, 0, 100, 100),
        .grace_suffix = grace_suf,
        .grace_ple = grace_ple,
        .park_registry = @import("agent_park_branch.zig").AgentParkRegistry.init(alloc, .{}),
        .branch_mgr = @import("agent_park_branch.zig").BranchGroupManager.init(alloc),
        .session_last_snap = std.StringHashMap(i32).init(alloc),
        .waiting = std.ArrayList(*eng_mod.GenRequest).init(alloc),
        .waiting_flag = std.atomic.Value(bool).init(false),
        .stop_flag = std.atomic.Value(bool).init(false),
        .free_slots = std.ArrayList(i32).init(alloc),
        .vocab_grammar_idx = undefined,
        .host_grammar_scratch = &.{},
    };
    defer {
        eng.session_last_snap.deinit();
        eng.prefix_cache.deinit();
        eng.park_registry.deinit();
        eng.branch_mgr.deinit();
        eng.waiting.deinit();
        eng.free_slots.deinit();
    }

    var ctx = ServerCtx{
        .allocator = alloc,
        .engine = &eng,
        .valid_keys = &.{},
        .req_counter = std.atomic.Value(u64).init(1),
    };

    const sock = try std.posix.socket(std.posix.AF.INET, std.posix.SOCK.STREAM, 0);
    defer std.posix.close(sock);
    const conn = std.net.Server.Connection{
        .stream = .{ .handle = sock },
        .address = undefined,
    };

    // 1. Non-stream HTTP 409 with Anthropic error.type = prefix_cache_miss
    {
        const req = try alloc.create(eng_mod.GenRequest);
        req.* = .{
            .allocator = alloc,
            .ref_count = std.atomic.Value(u32).init(1),
            .prompt_tokens = try alloc.dupe(i32, &.{ 1, 2, 3 }),
            .n_gen = 8,
            .temperature = 0.0,
            .top_p = 1.0,
            .top_k = 0,
            .min_p = 0.0,
            .repetition_penalty = 1.0,
            .stops = try alloc.alloc([]u8, 0),
            .is_chat = true,
            .started_in_think = false,
            .in_thinking = false,
            .want_spec = false,
            .needs_sampling = false,
            .prng = std.Random.DefaultPrng.init(1),
            .event_q = eng_mod.EventQueue.init(alloc),
            .cancelled = std.atomic.Value(bool).init(false),
            .gen_ids = std.ArrayList(i32).init(alloc),
            .seen_tokens = std.AutoHashMap(i32, void).init(alloc),
            .pending_raw = std.ArrayList(u8).init(alloc),
            .decoded_text = std.ArrayList(u8).init(alloc),
            .emitted_text = std.ArrayList(u8).init(alloc),
        };
        defer req.release();
        req.event_q.push(.{ .prefix_miss = .{
            .matched_tokens = 1,
            .required_tokens = 3,
            .prompt_tokens = 3,
        } });

        var out = std.ArrayList(u8).init(alloc);
        defer out.deinit();
        writeMessagesNonStreaming(alloc, &ctx, conn, out.writer(), req, "msg_1", "qwen4", "0123456789ab", null, null);
        try std.testing.expect(std.mem.startsWith(u8, out.items, "HTTP/1.1 409 Conflict\r\n"));
        const sep = std.mem.indexOf(u8, out.items, "\r\n\r\n") orelse return error.TestUnexpectedResult;
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, out.items[sep + 4 ..], .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings("error", parsed.value.object.get("type").?.string);
        const err_obj = parsed.value.object.get("error").?.object;
        try std.testing.expectEqualStrings("prefix_cache_miss", err_obj.get("type").?.string);
    }

    // 2. Streaming HTTP 409 BEFORE SSE 200 headers
    {
        const req = try alloc.create(eng_mod.GenRequest);
        req.* = .{
            .allocator = alloc,
            .ref_count = std.atomic.Value(u32).init(1),
            .prompt_tokens = try alloc.dupe(i32, &.{ 1, 2, 3 }),
            .n_gen = 8,
            .temperature = 0.0,
            .top_p = 1.0,
            .top_k = 0,
            .min_p = 0.0,
            .repetition_penalty = 1.0,
            .stops = try alloc.alloc([]u8, 0),
            .is_chat = true,
            .started_in_think = false,
            .in_thinking = false,
            .want_spec = false,
            .needs_sampling = false,
            .prng = std.Random.DefaultPrng.init(1),
            .event_q = eng_mod.EventQueue.init(alloc),
            .cancelled = std.atomic.Value(bool).init(false),
            .gen_ids = std.ArrayList(i32).init(alloc),
            .seen_tokens = std.AutoHashMap(i32, void).init(alloc),
            .pending_raw = std.ArrayList(u8).init(alloc),
            .decoded_text = std.ArrayList(u8).init(alloc),
            .emitted_text = std.ArrayList(u8).init(alloc),
        };
        defer req.release();
        req.event_q.push(.{ .prefix_miss = .{
            .exact_resume_unavailable = true,
            .matched_tokens = 3,
            .required_tokens = 3,
            .prompt_tokens = 3,
        } });

        var out = std.ArrayList(u8).init(alloc);
        defer out.deinit();
        writeMessagesStreaming(alloc, &ctx, conn, out.writer(), req, "msg_2", "qwen4", "0123456789ab", 3, false, null, null);
        try std.testing.expect(std.mem.startsWith(u8, out.items, "HTTP/1.1 409 Conflict\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, out.items, "200 OK") == null);
        try std.testing.expect(std.mem.indexOf(u8, out.items, "text/event-stream") == null);
        const sep = std.mem.indexOf(u8, out.items, "\r\n\r\n") orelse return error.TestUnexpectedResult;
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, out.items[sep + 4 ..], .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings("prefix_cache_miss", parsed.value.object.get("error").?.object.get("type").?.string);
    }

    // 3. Invalid metadata require_exact_prefix and malformed output_config.format -> HTTP 400
    for ([_][]const u8{
        "{\"model\":\"qwen4\",\"max_tokens\":16,\"metadata\":{\"require_exact_prefix\":123},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        "{\"model\":\"qwen4\",\"max_tokens\":16,\"output_config\":{\"format\":{\"type\":\"bogus\"}},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
    }) |bad_body| {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, bad_body, .{});
        defer p.deinit();
        var out = std.ArrayList(u8).init(alloc);
        defer out.deinit();
        handleMessages(alloc, &ctx, conn, out.writer(), p.value.object, .{});
        try std.testing.expect(std.mem.startsWith(u8, out.items, "HTTP/1.1 400 Bad Request\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, out.items, "\"invalid_request_error\"") != null);
    }

    // 4. Valid Anthropic output_config.format variants parse cleanly
    {
        var p = try std.json.parseFromSlice(
            std.json.Value,
            alloc,
            "{\"output_config\":{\"format\":{\"type\":\"json_schema\",\"schema\":{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"}}}}}}",
            .{},
        );
        defer p.deinit();
        var spec = try grammar_req.parseAnthropicMessagesRequest(alloc, p.value.object);
        defer spec.deinit(alloc);
        try std.testing.expectEqual(std.meta.Tag(grammar_req.ParsedGrammarSpec).json_schema, std.meta.activeTag(spec));
    }
}
