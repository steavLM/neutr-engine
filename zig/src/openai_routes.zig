// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// openai_routes.zig -- OpenAI `/v1/chat/completions` & `/v1/completions`
// =============================================================================
// Handles request validation, prompt rendering, tool-role sanitization,
// streaming SSE (via `server_http_common.zig`), and non-streaming JSON output
// for OpenAI-compatible chat and text completion endpoints.
// =============================================================================

const std = @import("std");

const http_common = @import("server_http_common.zig");
const server_ctx = @import("server_ctx.zig");
const eng_mod = @import("engine.zig");
const tok_mod = @import("tokenizer.zig");
const tool_gram = @import("tool_grammar.zig");
const vision_mod = @import("vision.zig");
const agent_feed = @import("agent_feed.zig");
const tool_shield = @import("tool_id_shield.zig");
const orbital_routes = @import("orbital_routes.zig");
const admin_routes = @import("admin_routes.zig");
const grammar_req = @import("grammar_request.zig");

const ServerCtx = server_ctx.ServerCtx;
const sendJson = server_ctx.sendJson;
const sendErrorJson = server_ctx.sendErrorJson;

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
        error.ConflictingGrammarConstraints => "Conflicting response_format and tool grammar constraints",
        error.AsyncGrammarDisabled => "Structured output grammar is disabled (--async-grammar off)",
        else => server_ctx.visionErrorMessage(err),
    };
}

const StreamEmitter = struct {
    allocator: std.mem.Allocator,
    buf: *std.ArrayList(u8),
    chat: bool,
    header_prefix: []const u8,
    ctx_ptr: *anyopaque,
    writeFn: *const fn (ctx_ptr: *anyopaque, payload: []const u8) anyerror!void,

    fn writeHeader(self: *StreamEmitter) !std.ArrayList(u8).Writer {
        self.buf.clearRetainingCapacity();
        try self.buf.appendSlice(self.header_prefix);
        return self.buf.writer();
    }

    pub fn onContent(self: *StreamEmitter, txt: []const u8) !void {
        if (txt.len == 0) return;
        const sw = try self.writeHeader();
        if (self.chat) {
            try sw.writeAll(",\"choices\":[{\"index\":0,\"delta\":{\"content\":");
            try std.json.stringify(txt, .{}, sw);
            try sw.writeAll("},\"finish_reason\":null}]}");
        } else {
            try sw.writeAll(",\"choices\":[{\"index\":0,\"text\":");
            try std.json.stringify(txt, .{}, sw);
            try sw.writeAll(",\"finish_reason\":null}]}");
        }
        try self.writeFn(self.ctx_ptr, self.buf.items);
    }

    pub fn onReasoning(self: *StreamEmitter, txt: []const u8) !void {
        if (txt.len == 0) return;
        const sw = try self.writeHeader();
        try sw.writeAll(",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":");
        try std.json.stringify(txt, .{}, sw);
        try sw.writeAll("},\"finish_reason\":null}]}");
        try self.writeFn(self.ctx_ptr, self.buf.items);
    }

    pub fn onToolCallStart(self: *StreamEmitter, idx: usize, id: []const u8, name: []const u8) !void {
        const sw = try self.writeHeader();
        try sw.print(",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":", .{idx});
        try std.json.stringify(id, .{}, sw);
        try sw.writeAll(",\"type\":\"function\",\"function\":{\"name\":");
        try std.json.stringify(name, .{}, sw);
        try sw.writeAll(",\"arguments\":\"{\"}}]},\"finish_reason\":null}]}");
        try self.writeFn(self.ctx_ptr, self.buf.items);
    }

    pub fn onToolCallArgsDelta(self: *StreamEmitter, idx: usize, args_delta: []const u8) !void {
        if (args_delta.len == 0) return;
        const sw = try self.writeHeader();
        try sw.print(",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"function\":{{\"arguments\":", .{idx});
        try std.json.stringify(args_delta, .{}, sw);
        try sw.writeAll("}}]},\"finish_reason\":null}]}");
        try self.writeFn(self.ctx_ptr, self.buf.items);
    }

    pub fn onToolCall(self: *StreamEmitter, idx: usize, tc: tok_mod.ParsedToolCall) !void {
        const sw = try self.writeHeader();
        try sw.print(",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":", .{idx});
        try std.json.stringify(tc.id, .{}, sw);
        try sw.writeAll(",\"type\":\"function\",\"function\":{\"name\":");
        try std.json.stringify(tc.name, .{}, sw);
        try sw.writeAll(",\"arguments\":");
        try std.json.stringify(tc.arguments_json, .{}, sw);
        try sw.writeAll("}}]},\"finish_reason\":null}]}");
        try self.writeFn(self.ctx_ptr, self.buf.items);
    }
};

pub fn handleOpenAiGeneration(
    allocator: std.mem.Allocator,
    ctx: *ServerCtx,
    conn: std.net.Server.Connection,
    writer: anytype,
    obj: std.json.ObjectMap,
    req_hdrs: server_ctx.RequestMetaHeaders,
    auth_hdr: ?[]const u8,
    x_admin_key_hdr: ?[]const u8,
    is_chat: bool,
) void {
    const req_model = if (obj.get("model")) |mv|
        (if (mv == .string and mv.string.len > 0) mv.string else ctx.engine.cfg.served_models[0])
    else
        ctx.engine.cfg.served_models[0];

    const desired_moe_mode = ctx.resolveDesiredMoeMode(req_model);
    if (desired_moe_mode) |want_mode| {
        eng_mod.validateMoeModeSwitchPolicy(ctx.engine.cfg.hyperdrive_cfg.tier, ctx.engine.cfg.server_port, want_mode) catch {
            sendErrorJson(
                allocator,
                writer,
                403,
                "FAIL-CLOSED LOSSLESS VIOLATION: requesting 3-bit MoE precision is forbidden on :8085 / --hyperdrive lossless; use --hyperdrive superluminal on :8086",
                "lossless_policy_error",
            ) catch {};
            return;
        };
        if (!ctx.allow_request_hotswap) {
            const active_mode = ctx.engine.currentMoeMode();
            if (want_mode != active_mode) {
                var mbuf: [320]u8 = undefined;
                const msg = std.fmt.bufPrint(
                    &mbuf,
                    "Model '{s}' requires MoE precision '{s}', but active precision is '{s}' and per-request hotswap is disabled; switch via POST /v1/admin/moe_mode or start with --allow-request-hotswap",
                    .{ req_model, want_mode.asStr(), active_mode.asStr() },
                ) catch "Requested MoE precision differs from active precision and per-request hotswap is disabled";
                sendErrorJson(allocator, writer, 409, msg, "conflict_error") catch {};
                return;
            }
        }
    }

    const stream = server_ctx.jsonBool(obj, "stream", false);
    var include_usage = false;
    if (obj.get("stream_options")) |sov| {
        if (sov == .object) include_usage = server_ctx.jsonBool(sov.object, "include_usage", false);
    }

    var max_tokens_i64: i64 = @intCast(ctx.engine.cfg.default_max_tokens);
    if (obj.get("max_completion_tokens") != null and obj.get("max_completion_tokens").? != .null) {
        max_tokens_i64 = server_ctx.jsonInt(obj, "max_completion_tokens", max_tokens_i64);
    } else if (obj.get("max_tokens") != null and obj.get("max_tokens").? != .null) {
        max_tokens_i64 = server_ctx.jsonInt(obj, "max_tokens", max_tokens_i64);
    }
    if (max_tokens_i64 < 0) {
        sendErrorJson(allocator, writer, 400, "max_tokens must be non-negative", "invalid_request_error") catch {};
        return;
    }
    var req_prefill_only = server_ctx.jsonBool(obj, "prefill_only", false);
    var req_ephemeral_prefix = server_ctx.jsonBool(obj, "ephemeral", false);
    var req_prefix_id: ?[]const u8 = server_ctx.jsonNonEmptyStr(obj, "prefix_id");
    const extra_obj: ?std.json.ObjectMap = if (obj.get("extra_body")) |eb|
        (if (eb == .object) eb.object else null)
    else
        null;
    if (extra_obj) |ebo| {
        if (!req_prefill_only) req_prefill_only = server_ctx.jsonBool(ebo, "prefill_only", false);
        if (!req_ephemeral_prefix) req_ephemeral_prefix = server_ctx.jsonBool(ebo, "ephemeral", false);
        if (req_prefix_id == null) req_prefix_id = server_ctx.jsonNonEmptyStr(ebo, "prefix_id");
    }
    const exact_prefix_opts = http_common.parseExactPrefixOpts(obj, extra_obj, null) catch |err| {
        sendErrorJson(allocator, writer, 400, exactPrefixParseErrMsg(err), "invalid_request_error") catch {};
        return;
    };
    var grammar_spec = grammar_req.parseOpenAiChatRequest(allocator, obj) catch |err| {
        const st: u16 = if (err == error.OutOfMemory) 500 else 400;
        const etype = if (st == 500) "server_error" else "invalid_request_error";
        sendErrorJson(allocator, writer, st, grammar_req.errorMessage(err), etype) catch {};
        return;
    };
    defer grammar_spec.deinit(allocator);
    const prefill_only = req_prefill_only or (max_tokens_i64 == 0);
    const prefix_tag_hash = admin_routes.hashPrefixId(req_prefix_id);

    const temperature = server_ctx.jsonFloat(obj, "temperature", 0.0);
    var thinking_temperature: ?f64 = null;
    var thinking_cool_after: u32 = 0;
    var thinking_cool_floor: ?f64 = null;
    var think_converge: ?bool = null;
    {
        var tt_val: ?std.json.Value = obj.get("thinking_temperature") orelse obj.get("think_temperature");
        var ca_val: ?std.json.Value = obj.get("thinking_cool_after");
        var cf_val: ?std.json.Value = obj.get("thinking_cool_floor");
        var tc_val: ?std.json.Value = obj.get("think_converge");
        if (obj.get("extra_body")) |eb| {
            if (eb == .object) {
                const ebo = eb.object;
                if (tt_val == null or tt_val.? == .null) {
                    tt_val = ebo.get("thinking_temperature") orelse ebo.get("think_temperature");
                }
                if (ca_val == null or ca_val.? == .null) ca_val = ebo.get("thinking_cool_after");
                if (cf_val == null or cf_val.? == .null) cf_val = ebo.get("thinking_cool_floor");
                if (tc_val == null or tc_val.? == .null) tc_val = ebo.get("think_converge");
            }
        }
        if (tt_val) |tv| {
            if (tv == .float)
                thinking_temperature = tv.float
            else if (tv == .integer)
                thinking_temperature = @floatFromInt(tv.integer);
        }
        if (ca_val) |cv| {
            if (cv == .integer and cv.integer > 0) thinking_cool_after = @intCast(@min(cv.integer, @as(i64, 1000000)));
        }
        if (cf_val) |cv| {
            if (cv == .float)
                thinking_cool_floor = cv.float
            else if (cv == .integer)
                thinking_cool_floor = @floatFromInt(cv.integer);
        }
        if (tc_val) |cv| {
            if (cv == .bool) think_converge = cv.bool;
        }
    }

    const top_p = server_ctx.jsonFloat(obj, "top_p", 1.0);
    const top_k: i32 = @intCast(server_ctx.jsonInt(obj, "top_k", 0));
    const min_p = server_ctx.jsonFloat(obj, "min_p", 0.0);
    const rep_pen = server_ctx.jsonFloat(obj, "repetition_penalty", 1.0);
    const ignore_eos = server_ctx.jsonBool(obj, "ignore_eos", false);
    const return_token_ids = server_ctx.jsonBool(obj, "return_token_ids", false);
    const seed: ?u64 = if (obj.get("seed")) |sv| (if (sv == .integer) @as(u64, @bitCast(sv.integer)) else null) else null;

    var disable_spec = server_ctx.jsonBool(obj, "disable_spec", false);
    const req_photon_mode = eng_mod.parsePhotonFromJsonObj(obj) catch {
        sendErrorJson(allocator, writer, 400, "Invalid photon mode: expected boolean or 'off', 'auto', 'fast', 'c4', 'c8'", "invalid_request_error") catch {};
        return;
    };
    var req_loop_passes: u8 = 0;
    var req_loop_cd_omega: ?f32 = null;
    var req_ponder_on_fork: bool = server_ctx.jsonBool(obj, "ponder_on_fork", false);
    var req_ponder_tau: f32 = 1.40;
    var req_ponder_omega: f32 = 0.0;
    {
        var lp_val: ?std.json.Value = obj.get("loop_passes") orelse obj.get("num_passes");
        var cd_val: ?std.json.Value = obj.get("loop_cd_omega");
        var pt_val: ?std.json.Value = obj.get("ponder_tau");
        var po_val: ?std.json.Value = obj.get("ponder_omega");
        if (obj.get("extra_body")) |eb| {
            if (eb == .object) {
                if (lp_val == null or lp_val.? == .null) {
                    lp_val = eb.object.get("loop_passes") orelse eb.object.get("num_passes");
                }
                if (cd_val == null or cd_val.? == .null) cd_val = eb.object.get("loop_cd_omega");
                if (!req_ponder_on_fork) req_ponder_on_fork = server_ctx.jsonBool(eb.object, "ponder_on_fork", false);
                if (pt_val == null or pt_val.? == .null) pt_val = eb.object.get("ponder_tau");
                if (po_val == null or po_val.? == .null) po_val = eb.object.get("ponder_omega");
                if (!disable_spec) disable_spec = server_ctx.jsonBool(eb.object, "disable_spec", false);
            }
        }
        if (pt_val) |pv| {
            if (pv != .null) {
                const tf: ?f64 = switch (pv) {
                    .float => |fv| fv,
                    .integer => |iv| @floatFromInt(iv),
                    else => null,
                };
                if (tf == null or !std.math.isFinite(tf.?) or tf.? < 0.0 or tf.? > 10.0) {
                    sendErrorJson(allocator, writer, 400, "Invalid ponder_tau: expected number in [0.0, 10.0]", "invalid_request_error") catch {};
                    return;
                }
                req_ponder_tau = @floatCast(tf.?);
            }
        }
        if (po_val) |pv| {
            if (pv != .null) {
                const of: ?f64 = switch (pv) {
                    .float => |fv| fv,
                    .integer => |iv| @floatFromInt(iv),
                    else => null,
                };
                if (of == null or !std.math.isFinite(of.?) or of.? < 0.0 or of.? > 1.0) {
                    sendErrorJson(allocator, writer, 400, "Invalid ponder_omega: expected number in [0.0, 1.0]", "invalid_request_error") catch {};
                    return;
                }
                req_ponder_omega = @floatCast(of.?);
            }
        }
        if (lp_val) |lv| {
            if (lv != .null) {
                if (lv != .integer or lv.integer < 1 or lv.integer > @as(i64, ctx.engine.max_loop_passes)) {
                    var lbuf: [160]u8 = undefined;
                    const lmsg = std.fmt.bufPrint(
                        &lbuf,
                        "Invalid loop_passes: expected integer in 1..{d}",
                        .{ctx.engine.max_loop_passes},
                    ) catch "Invalid loop_passes";
                    sendErrorJson(allocator, writer, 400, lmsg, "invalid_request_error") catch {};
                    return;
                }
                req_loop_passes = @intCast(lv.integer);
            }
        }
        if (cd_val) |cv| {
            if (cv != .null) {
                const wf: ?f64 = switch (cv) {
                    .float => |fv| fv,
                    .integer => |iv| @floatFromInt(iv),
                    else => null,
                };
                if (wf == null or !std.math.isFinite(wf.?) or wf.? < 0.0 or wf.? > 1.0) {
                    sendErrorJson(allocator, writer, 400, "Invalid loop_cd_omega: expected number in [0.0, 1.0]", "invalid_request_error") catch {};
                    return;
                }
                req_loop_cd_omega = @floatCast(wf.?);
            }
        }
    }

    var req_accept_top_k: ?i32 = null;
    var req_accept_margin: ?f32 = null;
    var req_accept_soft: ?f32 = null;
    if (obj.get("spec_mode")) |smv| {
        if (smv == .string) {
            if (eng_mod.SpecMode.parse(smv.string)) |sm| {
                if (sm == .fast) {
                    req_accept_top_k = 3;
                    req_accept_margin = 2.0;
                    req_accept_soft = 0.35;
                } else {
                    req_accept_top_k = 1;
                    req_accept_margin = 0.0;
                    req_accept_soft = 0.0;
                }
            }
        }
    }
    if (obj.get("accept_top_k")) |v| {
        if (v == .integer) req_accept_top_k = @intCast(v.integer);
    }
    if (obj.get("accept_margin")) |v| {
        if (v == .float) req_accept_margin = @floatCast(v.float) else if (v == .integer) req_accept_margin = @floatFromInt(v.integer);
    }
    if (obj.get("accept_soft")) |v| {
        if (v == .float) req_accept_soft = @floatCast(v.float) else if (v == .integer) req_accept_soft = @floatFromInt(v.integer);
    }

    var stops_list = std.ArrayList([]const u8).init(allocator);
    defer stops_list.deinit();
    if (obj.get("stop")) |sv| {
        if (sv == .string and sv.string.len > 0) {
            stops_list.append(sv.string) catch return;
        } else if (sv == .array) {
            for (sv.array.items) |it| {
                if (it == .string and it.string.len > 0) stops_list.append(it.string) catch return;
            }
        }
    }

    var tools_slice: ?[]const std.json.Value = null;
    if (obj.get("tools")) |tv| {
        if (tv == .array and tv.array.items.len > 0) tools_slice = tv.array.items;
    }
    const tool_choice: tool_gram.ToolChoice = if (is_chat)
        tool_gram.parseToolChoice(obj.get("tool_choice"), tools_slice) catch |err| {
            const msg = switch (err) {
                error.ToolChoiceRequiresTools => "tool_choice='required' requires a non-empty tools list",
                error.UnknownToolChoiceFunction => "tool_choice specifies a function not found in tools",
                error.InvalidToolChoice => "Invalid tool_choice: expected 'none', 'auto', 'required', or {\"type\":\"function\",\"function\":{\"name\":\"...\"}}",
            };
            sendErrorJson(allocator, writer, 400, msg, "invalid_request_error") catch {};
            return;
        }
    else
        .none;
    const parallel_tool_calls = server_ctx.jsonBool(obj, "parallel_tool_calls", true);
    var raw_allowed_tools: ?std.json.Value = obj.get("allowed_tools");
    if (raw_allowed_tools == null) {
        if (obj.get("extra_body")) |eb| {
            if (eb == .object) raw_allowed_tools = eb.object.get("allowed_tools");
        }
    }
    const allowed_tools_owned: ?[]const []const u8 = if (is_chat)
        tool_gram.parseAllowedTools(allocator, raw_allowed_tools, tools_slice, tool_choice) catch |err| {
            const msg = switch (err) {
                error.InvalidAllowedTools => "Invalid allowed_tools: expected an array of non-empty tool name strings",
                error.UnknownAllowedTool => "allowed_tools contains a tool name not present in tools",
                error.AllowedToolsConflictWithNamedChoice => "allowed_tools conflicts with named tool_choice",
                error.RequiredToolChoiceWithEmptyAllowedTools => "allowed_tools cannot be empty when tool_choice is 'required'",
                error.OutOfMemory => "Out of memory",
            };
            sendErrorJson(allocator, writer, if (err == error.OutOfMemory) 500 else 400, msg, if (err == error.OutOfMemory) "server_error" else "invalid_request_error") catch {};
            return;
        }
    else
        null;
    defer if (allowed_tools_owned) |at| allocator.free(at);
    const allowed_tools_slice: ?[]const []const u8 = allowed_tools_owned;
    // Prefix-preserving: ALWAYS pass the full unfiltered `tools_slice` to `renderChat(...)`
    // so token-0 `system` + `tools` stay byte-identical across tool_choice / allowed_tools!
    const render_tools_slice: ?[]const std.json.Value = tools_slice;
    const parse_tools_enabled = (tools_slice != null) and
        (tool_choice != .none) and
        !(allowed_tools_slice != null and allowed_tools_slice.?.len == 0);
    const eff_tools_slice: ?[]const std.json.Value = if (parse_tools_enabled) tools_slice else null;

    const reasoning_opts = server_ctx.resolveReasoningOptionsForStyle(
        obj,
        ctx.engine.cfg.default_enable_thinking,
        ctx.engine.cfg.default_reasoning_effort,
        ctx.chat_template,
    ) catch {
        sendErrorJson(allocator, writer, 400, "Invalid reasoning_effort: expected none, low, medium, high, or xhigh", "invalid_request_error") catch {};
        return;
    };
    const enable_thinking = reasoning_opts.enable_thinking;
    const reasoning_effort = reasoning_opts.reasoning_effort;

    var owned_prompt: ?[]u8 = null;
    defer if (owned_prompt) |p| allocator.free(p);
    var prompt_text: []const u8 = "";
    var media: vision_mod.ExtractedMedia = .{};
    defer media.deinit(allocator);
    var board_cluster_sig: ?u64 = null;
    // Qwen Tier 2 (:8086 armed only): live-tail query + recalled ORB1 memory, owned past the chat block.
    var orb_query_owned: ?[]u8 = null;
    defer if (orb_query_owned) |q| allocator.free(q);
    var orb_mem_owned: ?[]u8 = null;
    defer if (orb_mem_owned) |m| allocator.free(m);
    var orb_spans_owned: ?[]orbital_routes.ProvByteSpan = null;
    defer if (orb_spans_owned) |s| allocator.free(s);
    // Orbital rewrite lives for the whole request: ORB2-recalled `image_url` data: parts are
    // owned by its arena and `media.items` borrow them until `engine.submit` decodes them.
    var orb_rw: ?orbital_routes.RewrittenMessages = null;
    defer if (orb_rw) |*rw| rw.deinit();

    if (is_chat) {
        const mv = obj.get("messages") orelse {
            sendErrorJson(allocator, writer, 400, "messages must be a non-empty list", "invalid_request_error") catch {};
            return;
        };
        if (mv != .array or mv.array.items.len == 0) {
            sendErrorJson(allocator, writer, 400, "messages must be a non-empty list", "invalid_request_error") catch {};
            return;
        }
        const owner_hash: [32]u8 = if (ctx.valid_keys.len > 0 or ctx.admin_keys.len > 0)
            orbital_routes.ownerHashFromHeaders(auth_hdr, x_admin_key_hdr)
        else
            .{0} ** 32;
        orb_rw = orbital_routes.maybeRewriteMessagesForOrbitalSessionEx(
            allocator,
            ctx.orbital_is_lossy_tier,
            ctx.orbital_session_mgr,
            ctx.orbital_lazy_tail,
            ctx.orbital_lazy_budget,
            @intCast(@max(ctx.engine.model_cfg.max_context, 0)),
            obj,
            mv.array.items,
            owner_hash,
            .{
                .vision_enabled = ctx.engine.cfg.has_vision,
                .active_vit_hash = orbital_routes.deriveActiveVitHash("qwen", ctx.engine.cfg.model_dir),
            },
        ) catch |err| {
            switch (err) {
                error.OrbitalForbiddenOnLossless => sendErrorJson(allocator, writer, 403, "orbital_session_id requires --hyperdrive superluminal and --orbital-lazy-prefill (:8086 only; forbidden on :8085 lossless)", "permission_error") catch {},
                error.OrbitalSessionNotFound => sendErrorJson(allocator, writer, 404, "Orbital session not found", "not_found_error") catch {},
                else => sendErrorJson(allocator, writer, 500, @errorName(err), "server_error") catch {},
            }
            return;
        };
        const eff_msgs = if (orb_rw) |rw| rw.messages else mv.array.items;

        media = vision_mod.extractMediaFromMessages(allocator, eff_msgs) catch {
            sendErrorJson(allocator, writer, 400, "Failed to extract image/video items from messages", "invalid_request_error") catch {};
            return;
        };
        var norm_msgs = vision_mod.normalizeMessagesForChatRender(allocator, eff_msgs, ctx.chat_template) catch {
            sendErrorJson(allocator, writer, 400, "Failed to normalize multimodal chat messages", "invalid_request_error") catch {};
            return;
        };
        defer if (norm_msgs) |*nm| nm.deinit();
        const raw_render_msgs = if (norm_msgs) |nm| nm.messages else eff_msgs;

        var sanitized_msgs = server_ctx.sanitizeUntrustedMessages(
            allocator,
            ctx.engine.tokenizer,
            raw_render_msgs,
            if (orb_rw) |rw| rw.memory_index else null,
        ) catch {
            sendErrorJson(allocator, writer, 500, "Failed to sanitize untrusted messages", "server_error") catch {};
            return;
        };
        defer if (sanitized_msgs) |*sm| sm.deinit();
        if (sanitized_msgs) |sm| ctx.engine.recordSpoofAttemptsBlocked(sm.neutralized_count);
        const render_msgs = if (sanitized_msgs) |sm| sm.messages else raw_render_msgs;

        var preserve_thinking = server_ctx.jsonBool(obj, "preserve_thinking", true);
        if (obj.get("chat_template_kwargs")) |ctv| {
            if (ctv == .object) preserve_thinking = server_ctx.jsonBool(ctv.object, "preserve_thinking", preserve_thinking);
        }
        owned_prompt = tok_mod.renderChat(
            allocator,
            ctx.chat_template,
            render_msgs,
            render_tools_slice,
            enable_thinking,
            reasoning_effort,
            true,
            preserve_thinking,
        ) catch {
            sendErrorJson(allocator, writer, 400, "Failed to render chat messages", "invalid_request_error") catch {};
            return;
        };
        prompt_text = owned_prompt.?;
        if (ctx.orbital_c2c.armed) {
            orb_query_owned = orbital_routes.extractQueryText(allocator, eff_msgs) catch null;
            if (orb_rw) |rw| {
                orb_mem_owned = allocator.dupe(u8, rw.context_text) catch null;
                orb_spans_owned = allocator.dupe(orbital_routes.ProvByteSpan, rw.prov_spans) catch null;
            }
        }

        var board_agent_id: ?[]const u8 = null;
        var board_max_tokens: usize = 0;
        if (obj.get("board_agent_id")) |bv| {
            if (bv == .string and bv.string.len > 0) board_agent_id = bv.string;
        }
        if (obj.get("board_max_tokens") orelse obj.get("board_feed_max_tokens")) |bmv| {
            if (bmv == .integer and bmv.integer > 0) board_max_tokens = @intCast(bmv.integer);
        }
        if (obj.get("extra_body")) |eb| {
            if (eb == .object) {
                if (board_agent_id == null) {
                    if (eb.object.get("board_agent_id")) |bv| {
                        if (bv == .string and bv.string.len > 0) board_agent_id = bv.string;
                    }
                }
                if (board_max_tokens == 0) {
                    if (eb.object.get("board_max_tokens") orelse eb.object.get("board_feed_max_tokens")) |bmv| {
                        if (bmv == .integer and bmv.integer > 0) board_max_tokens = @intCast(bmv.integer);
                    }
                }
            }
        }
        if (board_agent_id) |bid| {
            if (ctx.board) |b| {
                if (b.renderForYouInjection(allocator, bid, board_max_tokens)) |delta| {
                    defer allocator.free(delta);
                    if (agent_feed.spliceForYouIntoPrompt(allocator, prompt_text, delta)) |spliced| {
                        if (owned_prompt) |old_p| allocator.free(old_p);
                        owned_prompt = spliced;
                        prompt_text = spliced;
                    } else |_| {}
                    board_cluster_sig = b.getAgentClusterHash(bid);
                } else |_| {
                    board_cluster_sig = b.getAgentClusterHash(bid);
                }
            }
        }
    } else {
        if (orbital_routes.hasOrbitalSessionField(obj)) {
            if (!ctx.orbital_is_lossy_tier or ctx.orbital_session_mgr == null) {
                sendErrorJson(allocator, writer, 403, "orbital_session_id requires --hyperdrive superluminal and --orbital-lazy-prefill (:8086 only; forbidden on :8085 lossless)", "permission_error") catch {};
                return;
            }
            if (orbital_routes.findOrbitalSessionId(obj) != null) {
                sendErrorJson(allocator, writer, 400, "orbital_session_id is only supported on /v1/chat/completions and /v1/messages", "invalid_request_error") catch {};
                return;
            }
        }
        const pv = obj.get("prompt") orelse {
            sendErrorJson(allocator, writer, 400, "prompt must be a non-empty string", "invalid_request_error") catch {};
            return;
        };
        if (pv == .string) {
            prompt_text = pv.string;
        } else if (pv == .array and pv.array.items.len > 0 and pv.array.items[0] == .string) {
            prompt_text = pv.array.items[0].string;
        }
        if (prompt_text.len == 0) {
            sendErrorJson(allocator, writer, 400, "prompt must be a non-empty string", "invalid_request_error") catch {};
            return;
        }
    }

    const agent_meta = server_ctx.resolveAgentRequestMeta(req_hdrs, obj, ctx.board);
    const req_priority = server_ctx.resolveRequestPriority(req_hdrs, obj) catch {
        sendErrorJson(allocator, writer, 400, "Invalid priority: expected interactive or background", "invalid_request_error") catch {};
        return;
    };

    var req_session_id: ?[]const u8 = server_ctx.jsonNonEmptyStr(obj, "session_id") orelse req_hdrs.session_id;
    var req_park: bool = server_ctx.jsonBool(obj, "park", false);
    var req_park_ttl_ms: u64 = 0;
    if (obj.get("park_ttl_ms")) |tv| {
        if (tv == .integer and tv.integer > 0) req_park_ttl_ms = @intCast(tv.integer);
    }
    var req_branch_group_id: ?[]const u8 = server_ctx.jsonNonEmptyStr(obj, "branch_group_id");
    var req_branch_idx: usize = 0;
    if (obj.get("branch_idx")) |bv| {
        if (bv == .integer and bv.integer >= 0) req_branch_idx = @intCast(bv.integer);
    }
    if (obj.get("extra_body")) |eb| {
        if (eb == .object) {
            if (req_session_id == null) req_session_id = server_ctx.jsonNonEmptyStr(eb.object, "session_id");
            if (!req_park) req_park = server_ctx.jsonBool(eb.object, "park", false);
            if (req_park_ttl_ms == 0) {
                if (eb.object.get("park_ttl_ms")) |tv| {
                    if (tv == .integer and tv.integer > 0) req_park_ttl_ms = @intCast(tv.integer);
                }
            }
            if (req_branch_group_id == null) req_branch_group_id = server_ctx.jsonNonEmptyStr(eb.object, "branch_group_id");
            if (req_branch_idx == 0) {
                if (eb.object.get("branch_idx")) |bv| {
                    if (bv == .integer and bv.integer >= 0) req_branch_idx = @intCast(bv.integer);
                }
            }
        }
    }

    const req = ctx.engine.submit(prompt_text, .{
        .max_tokens = @intCast(max_tokens_i64),
        .temperature = temperature,
        .thinking_temperature = thinking_temperature,
        .thinking_cool_after = thinking_cool_after,
        .thinking_cool_floor = thinking_cool_floor,
        .think_converge = think_converge,
        .top_p = top_p,
        .top_k = top_k,
        .min_p = min_p,
        .repetition_penalty = rep_pen,
        .seed = seed,
        .stops = stops_list.items,
        .ignore_eos = ignore_eos,
        .desired_moe_mode = desired_moe_mode,
        .is_chat = is_chat,
        .started_in_think = is_chat and enable_thinking,
        .thinking_disabled = is_chat and !enable_thinking,
        .accept_top_k = req_accept_top_k,
        .accept_margin = req_accept_margin,
        .accept_soft = req_accept_soft,
        .return_token_ids = return_token_ids,
        .loop_passes = req_loop_passes,
        .loop_cd_omega = req_loop_cd_omega,
        .ponder_on_fork = req_ponder_on_fork,
        .ponder_tau = req_ponder_tau,
        .ponder_omega = req_ponder_omega,
        .disable_spec = disable_spec,
        .photon_req_mode = req_photon_mode,
        .tool_choice = tool_choice,
        .tools_json = render_tools_slice,
        .allowed_tools = allowed_tools_slice,
        .parallel_tool_calls = parallel_tool_calls,
        .media_items = media.items,
        .force_prefix_save = agent_meta.force_prefix_save or prefill_only,
        .prefill_only = prefill_only,
        .ephemeral_prefix = req_ephemeral_prefix,
        .prefix_tag_hash = prefix_tag_hash,
        .exact_prefix_opts = exact_prefix_opts,
        .grammar_spec = grammar_spec,
        .domain_sig_override = board_cluster_sig,
        .team_hash = agent_meta.team_hash,
        .session_id = req_session_id,
        .park = req_park,
        .park_ttl_ms = req_park_ttl_ms,
        .branch_group_id = req_branch_group_id,
        .branch_idx = req_branch_idx,
        .priority = @intFromEnum(req_priority),
        .orbital_live_tail = if (ctx.orbital_c2c.armed and is_chat) .{
            .query_text = orb_query_owned orelse "",
            .mem_text = orb_mem_owned orelse "",
            .mem_prov_spans = orb_spans_owned orelse &.{},
        } else null,
    }) catch |err| {
        sendErrorJson(allocator, writer, 400, submitErrorMessage(err), "invalid_request_error") catch {};
        return;
    };
    defer {
        req.cancelled.store(true, .release);
        req.release();
    }

    var hex_buf: [24]u8 = undefined;
    const hex_id = ctx.nextHexId(&hex_buf);
    var cmpl_id_buf: [40]u8 = undefined;
    const cid = std.fmt.bufPrint(&cmpl_id_buf, "{s}{s}", .{ if (is_chat) "chatcmpl-" else "cmpl-", hex_id }) catch "cmpl-0";
    const created = std.time.timestamp();

    if (!stream) {
        writeNonStreamingResponse(allocator, ctx, conn, writer, req, is_chat, cid, created, req_model, hex_id, eff_tools_slice, allowed_tools_slice, return_token_ids);
        return;
    }

    writeStreamingResponse(allocator, ctx, conn, writer, req, is_chat, cid, created, req_model, hex_id, enable_thinking, eff_tools_slice, allowed_tools_slice, include_usage);
}

pub fn writeUsageJson(w: anytype, ds: eng_mod.DoneStats) !void {
    try w.print(
        "{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{d}}}}}",
        .{
            ds.prompt_tokens,
            ds.completion_tokens,
            ds.prompt_tokens + ds.completion_tokens,
            ds.prefix_cached_tokens,
            ds.reasoning_tokens,
        },
    );
}

fn writeNonStreamingResponse(
    allocator: std.mem.Allocator,
    ctx: *ServerCtx,
    conn: std.net.Server.Connection,
    writer: anytype,
    req: *eng_mod.GenRequest,
    is_chat: bool,
    cid: []const u8,
    created: i64,
    req_model: []const u8,
    hex_id: []const u8,
    eff_tools_slice: ?[]const std.json.Value,
    allowed_tools_slice: ?[]const []const u8,
    return_token_ids: bool,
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
                server_ctx.sendErrorJsonWithCode(allocator, writer, 409, msg, "conflict_error", "prefix_cache_miss") catch {};
                return;
            },
            .err => |msg| {
                defer allocator.free(msg);
                const err_code: u16 = if (std.mem.eql(u8, msg, "HotswapDisabled")) 409 else 500;
                const err_type = if (err_code == 409) "conflict_error" else "server_error";
                sendErrorJson(allocator, writer, err_code, msg, err_type) catch {};
                return;
            },
            .done => |ds| {
                done_stats = ds;
                break;
            },
        }
    }
    const ds = done_stats.?;

    var resp = std.ArrayList(u8).init(allocator);
    defer resp.deinit();
    const w = resp.writer();

    if (is_chat) {
        const use_token_id_shield = (ds.token_ids != null and ctx.engine.tool_ids.hasToolCallTokens());
        var pa = if (use_token_id_shield) blk_sh: {
            const sp = tool_shield.parseAssistantFromTokenIds(
                allocator,
                ctx.engine.tokenizer,
                ds.token_ids.?,
                ctx.engine.tool_ids,
                eff_tools_slice != null,
                eff_tools_slice,
                hex_id[0..12],
                ds.started_in_think,
            ) catch return;
            ctx.engine.recordSpoofAttemptsBlocked(sp.spoof_attempts_detected);
            break :blk_sh sp.parsed;
        } else tok_mod.parseAssistantOutputByToken(
            allocator,
            ds.full_text,
            eff_tools_slice != null,
            eff_tools_slice,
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
        const fin = if (pa.tool_calls.len > 0) "tool_calls" else ds.finish_reason;

        w.writeAll("{\"id\":") catch return;
        std.json.stringify(cid, .{}, w) catch return;
        w.print(",\"object\":\"chat.completion\",\"created\":{d},\"model\":", .{created}) catch return;
        std.json.stringify(req_model, .{}, w) catch return;
        w.writeAll(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":") catch return;
        if (pa.tool_calls.len > 0 and pa.content.len == 0) {
            w.writeAll("null") catch return;
        } else {
            std.json.stringify(pa.content, .{}, w) catch return;
        }
        if (pa.reasoning) |rc| {
            w.writeAll(",\"reasoning_content\":") catch return;
            std.json.stringify(rc, .{}, w) catch return;
        }
        if (pa.tool_calls.len > 0) {
            w.writeAll(",\"tool_calls\":[") catch return;
            for (pa.tool_calls, 0..) |tc, ti| {
                if (ti > 0) w.writeByte(',') catch return;
                w.writeAll("{\"id\":") catch return;
                std.json.stringify(tc.id, .{}, w) catch return;
                w.writeAll(",\"type\":\"function\",\"function\":{\"name\":") catch return;
                std.json.stringify(tc.name, .{}, w) catch return;
                w.writeAll(",\"arguments\":") catch return;
                std.json.stringify(tc.arguments_json, .{}, w) catch return;
                w.writeAll("}}") catch return;
            }
            w.writeByte(']') catch return;
        }
        if (return_token_ids) {
            if (ds.token_ids) |tids| {
                w.writeAll("},\"token_ids\":[") catch return;
                for (tids, 0..) |tid, ti| {
                    if (ti > 0) w.writeByte(',') catch return;
                    w.print("{d}", .{tid}) catch return;
                }
                w.writeAll("]") catch return;
            } else {
                w.writeAll("}") catch return;
            }
        } else {
            w.writeAll("}") catch return;
        }
        w.print(",\"finish_reason\":\"{s}\"}}],\"usage\":", .{fin}) catch return;
        writeUsageJson(w, ds) catch return;
        w.print(",\"timings\":{{\"queue_wait_ms\":{d:.2},\"hotswap_ms\":{d:.2},\"prefill_ms\":{d:.2},\"decode_ms\":{d:.2},\"prefill_tok_s\":{d:.2},\"decode_tok_s\":{d:.2}," ++
            "\"prefix_cached_tokens\":{d},\"spec_used\":{s},\"batch_used\":{s},\"devloop_used\":{s}}}," ++
            "\"neutr\":{{\"mode\":\"{s}\",\"moe_precision\":\"{s}\",\"loop_passes\":{d},\"loop_cd_omega\":{d:.3},\"ponder_on_fork\":{s},\"photon_used\":{s},\"hotswap_ms\":{d:.2},\"queue_wait_ms\":{d:.2},\"unsafe_excess\":{d:.6}}}}}", .{
            ds.queue_wait_ms,
            ds.hotswap_ms,
            ds.prefill_ms,
            ds.decode_ms,
            ds.prefill_tok_s,
            ds.decode_tok_s,
            ds.prefix_cached_tokens,
            if (ds.spec_used) "true" else "false",
            if (ds.batch_used) "true" else "false",
            if (ds.devloop_used) "true" else "false",
            ctx.engine.cfg.mode.asStr(),
            ds.moe_mode.asStr(),
            ds.loop_passes,
            ds.loop_cd_omega,
            if (ds.ponder_on_fork) "true" else "false",
            if (ds.photon_used) "true" else "false",
            ds.hotswap_ms,
            ds.queue_wait_ms,
            ds.unsafe_excess_total,
        }) catch return;
    } else {
        w.writeAll("{\"id\":") catch return;
        std.json.stringify(cid, .{}, w) catch return;
        w.print(",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{created}) catch return;
        std.json.stringify(req_model, .{}, w) catch return;
        w.writeAll(",\"choices\":[{\"index\":0,\"text\":") catch return;
        std.json.stringify(ds.full_text, .{}, w) catch return;
        if (ds.token_ids) |tids| {
            w.writeAll(",\"token_ids\":[") catch return;
            for (tids, 0..) |tid, ti| {
                if (ti > 0) w.writeByte(',') catch return;
                w.print("{d}", .{tid}) catch return;
            }
            w.writeAll("]") catch return;
        }
        w.print(",\"finish_reason\":\"{s}\"}}],\"usage\":", .{ds.finish_reason}) catch return;
        writeUsageJson(w, ds) catch return;
        w.print(",\"timings\":{{\"queue_wait_ms\":{d:.2},\"hotswap_ms\":{d:.2},\"prefill_ms\":{d:.2},\"decode_ms\":{d:.2}}}," ++
            "\"neutr\":{{\"mode\":\"{s}\",\"moe_precision\":\"{s}\",\"loop_passes\":{d},\"loop_cd_omega\":{d:.3},\"ponder_on_fork\":{s},\"photon_used\":{s},\"hotswap_ms\":{d:.2},\"queue_wait_ms\":{d:.2},\"unsafe_excess\":{d:.6}}}}}", .{
            ds.queue_wait_ms,
            ds.hotswap_ms,
            ds.prefill_ms,
            ds.decode_ms,
            ctx.engine.cfg.mode.asStr(),
            ds.moe_mode.asStr(),
            ds.loop_passes,
            ds.loop_cd_omega,
            if (ds.ponder_on_fork) "true" else "false",
            if (ds.photon_used) "true" else "false",
            ds.hotswap_ms,
            ds.queue_wait_ms,
            ds.unsafe_excess_total,
        }) catch return;
    }

    var hdr_extra_buf: [256]u8 = undefined;
    const hdr_extra = std.fmt.bufPrint(
        &hdr_extra_buf,
        "X-NeuTR-Mode: {s}\r\nX-NeuTR-MoE-Precision: {s}\r\nX-NeuTR-Hotswap-Ms: {d:.2}\r\nX-NeuTR-Queue-Wait-Ms: {d:.2}\r\nX-NeuTR-Unsafe-Excess: {d:.6}\r\n",
        .{ ctx.engine.cfg.mode.asStr(), ds.moe_mode.asStr(), ds.hotswap_ms, ds.queue_wait_ms, ds.unsafe_excess_total },
    ) catch "";
    sendJson(writer, 200, resp.items, hdr_extra) catch {};
}

fn writeStreamingResponse(
    allocator: std.mem.Allocator,
    ctx: *ServerCtx,
    conn: std.net.Server.Connection,
    writer: anytype,
    req: *eng_mod.GenRequest,
    is_chat: bool,
    cid: []const u8,
    created: i64,
    req_model: []const u8,
    hex_id: []const u8,
    enable_thinking: bool,
    eff_tools_slice: ?[]const std.json.Value,
    allowed_tools_slice: ?[]const []const u8,
    include_usage: bool,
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
        server_ctx.sendErrorJsonWithCode(allocator, writer, 409, msg, "conflict_error", "prefix_cache_miss") catch {};
        return;
    }
    if (first_ev == .err) {
        defer allocator.free(first_ev.err);
        const err_code: u16 = if (std.mem.eql(u8, first_ev.err, "HotswapDisabled")) 409 else 500;
        const err_type = if (err_code == 409) "conflict_error" else "server_error";
        sendErrorJson(allocator, writer, err_code, first_ev.err, err_type) catch {};
        return;
    }

    var hdr_extra_buf: [256]u8 = undefined;
    const hdr_extra = std.fmt.bufPrint(
        &hdr_extra_buf,
        "X-NeuTR-Mode: {s}\r\nX-NeuTR-MoE-Precision: {s}\r\nX-NeuTR-Hotswap-Ms: {d:.2}\r\nX-NeuTR-Queue-Wait-Ms: {d:.2}\r\n",
        .{ ctx.engine.cfg.mode.asStr(), req.served_moe_mode.asStr(), req.hotswap_ms, req.queue_wait_ms },
    ) catch "";
    http_common.writeSseHeaders(writer, hdr_extra) catch {
        first_ev.deinit(allocator);
        return;
    };

    var sse_buf = std.ArrayList(u8).init(allocator);
    defer sse_buf.deinit();
    var sse_frame_buf = std.ArrayList(u8).init(allocator);
    defer sse_frame_buf.deinit();
    var header_prefix_buf = std.ArrayList(u8).init(allocator);
    defer header_prefix_buf.deinit();

    const obj_name = if (is_chat) "chat.completion.chunk" else "text_completion";
    {
        const pw = header_prefix_buf.writer();
        pw.writeAll("{\"id\":") catch {
            first_ev.deinit(allocator);
            return;
        };
        std.json.stringify(cid, .{}, pw) catch {
            first_ev.deinit(allocator);
            return;
        };
        pw.print(",\"object\":\"{s}\",\"created\":{d},\"model\":", .{ obj_name, created }) catch {
            first_ev.deinit(allocator);
            return;
        };
        std.json.stringify(req_model, .{}, pw) catch {
            first_ev.deinit(allocator);
            return;
        };
    }

    if (is_chat) {
        sse_buf.clearRetainingCapacity();
        sse_buf.appendSlice(header_prefix_buf.items) catch {
            first_ev.deinit(allocator);
            return;
        };
        sse_buf.appendSlice(",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}") catch {
            first_ev.deinit(allocator);
            return;
        };
        http_common.writeSseDataBuffered(writer, sse_buf.items, &sse_frame_buf) catch {
            first_ev.deinit(allocator);
            return;
        };
    }

    const WriterType = @TypeOf(writer);
    const SinkCtx = struct {
        w: WriterType,
        frame_buf: *std.ArrayList(u8),
    };
    const Sink = struct {
        fn writePayload(p: *anyopaque, payload: []const u8) anyerror!void {
            const sc: *SinkCtx = @ptrCast(@alignCast(p));
            try http_common.writeSseDataBuffered(sc.w, payload, sc.frame_buf);
        }
    };
    var sink_ctx = SinkCtx{ .w = writer, .frame_buf = &sse_frame_buf };
    var emitter = StreamEmitter{
        .allocator = allocator,
        .buf = &sse_buf,
        .chat = is_chat,
        .header_prefix = header_prefix_buf.items,
        .ctx_ptr = @ptrCast(&sink_ctx),
        .writeFn = Sink.writePayload,
    };
    var stream_parser = tok_mod.StreamChatParser.initTokenIdShielded(
        allocator,
        is_chat and enable_thinking,
        is_chat and (eff_tools_slice != null),
        eff_tools_slice,
        hex_id[0..12],
        is_chat and ctx.engine.tool_ids.hasToolCallTokens(),
    );
    stream_parser.allowed_tools = allowed_tools_slice;
    defer stream_parser.deinit();

    var done_stats: ?eng_mod.DoneStats = null;
    defer if (done_stats) |*ds| ds.deinit(allocator);

    switch (first_ev) {
        .admitted => {},
        .delta => |txt| {
            defer allocator.free(txt);
            if (is_chat) {
                stream_parser.feed(txt, &emitter) catch return;
            } else {
                emitter.onContent(txt) catch return;
            }
        },
        .think_open => {
            if (is_chat) stream_parser.onThinkOpen();
        },
        .think_close => {
            if (is_chat) stream_parser.onThinkClose(&emitter) catch return;
        },
        .tool_call_open => {
            if (is_chat) stream_parser.onToolCallOpen(&emitter) catch return;
        },
        .tool_call_close => {
            if (is_chat) stream_parser.onToolCallClose(&emitter) catch return;
        },
        .done => |ds| done_stats = ds,
        .prefix_miss => unreachable,
        .err => unreachable,
    }

    var idle_ticks: u32 = 0;
    while (done_stats == null) {
        const ev = req.event_q.popTimeout(1000 * std.time.ns_per_ms) orelse {
            if (http_common.isClientDisconnected(conn.stream.handle)) return;
            idle_ticks += 1;
            if (idle_ticks >= 4) {
                idle_ticks = 0;
                http_common.writeSseComment(writer, "ping") catch return;
            }
            continue;
        };
        idle_ticks = 0;
        switch (ev) {
            .admitted => {},
            .delta => |txt| {
                defer allocator.free(txt);
                if (is_chat) {
                    stream_parser.feed(txt, &emitter) catch return;
                } else {
                    emitter.onContent(txt) catch return;
                }
            },
            .think_open => {
                if (is_chat) stream_parser.onThinkOpen();
            },
            .think_close => {
                if (is_chat) stream_parser.onThinkClose(&emitter) catch return;
            },
            .tool_call_open => {
                if (is_chat) stream_parser.onToolCallOpen(&emitter) catch return;
            },
            .tool_call_close => {
                if (is_chat) stream_parser.onToolCallClose(&emitter) catch return;
            },
            .done => |ds| {
                done_stats = ds;
                break;
            },
            .prefix_miss => |miss| {
                var msg_buf: [256]u8 = undefined;
                const msg = http_common.formatPrefixMissMessage(&msg_buf, miss);
                sse_buf.clearRetainingCapacity();
                const sw = sse_buf.writer();
                sw.writeAll("{\"error\":{\"message\":") catch return;
                std.json.stringify(msg, .{}, sw) catch return;
                sw.writeAll(",\"type\":\"conflict_error\",\"code\":\"prefix_cache_miss\"}}") catch return;
                sse_frame_buf.clearRetainingCapacity();
                http_common.appendSseDataFrame(&sse_frame_buf, sse_buf.items) catch {};
                sse_frame_buf.appendSlice("data: [DONE]\n\n") catch {};
                writer.writeAll(sse_frame_buf.items) catch {};
                return;
            },
            .err => |msg| {
                defer allocator.free(msg);
                sse_buf.clearRetainingCapacity();
                const sw = sse_buf.writer();
                sw.writeAll("{\"error\":{\"message\":") catch return;
                std.json.stringify(msg, .{}, sw) catch return;
                sw.writeAll(",\"type\":\"server_error\"}}") catch return;
                sse_frame_buf.clearRetainingCapacity();
                http_common.appendSseDataFrame(&sse_frame_buf, sse_buf.items) catch {};
                sse_frame_buf.appendSlice("data: [DONE]\n\n") catch {};
                writer.writeAll(sse_frame_buf.items) catch {};
                return;
            },
        }
    }

    if (is_chat) {
        stream_parser.finish(&emitter) catch return;
        ctx.engine.recordSpoofAttemptsBlocked(stream_parser.spoof_attempts_detected);
    }

    const ds = done_stats.?;
    const final_finish = if (is_chat and stream_parser.tool_idx > 0) "tool_calls" else ds.finish_reason;
    sse_buf.clearRetainingCapacity();
    sse_buf.appendSlice(header_prefix_buf.items) catch return;
    const fw = sse_buf.writer();
    if (is_chat) {
        fw.print(",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}]}}", .{final_finish}) catch return;
    } else {
        fw.print(",\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"{s}\"}}]}}", .{final_finish}) catch return;
    }
    sse_frame_buf.clearRetainingCapacity();
    http_common.appendSseDataFrame(&sse_frame_buf, sse_buf.items) catch return;
    if (include_usage) {
        sse_buf.clearRetainingCapacity();
        sse_buf.appendSlice(header_prefix_buf.items) catch return;
        const uw = sse_buf.writer();
        uw.writeAll(",\"choices\":[],\"usage\":") catch return;
        writeUsageJson(uw, ds) catch return;
        uw.print(",\"neutr\":{{\"mode\":\"{s}\",\"moe_precision\":\"{s}\",\"loop_passes\":{d},\"loop_cd_omega\":{d:.3},\"ponder_on_fork\":{s},\"photon_used\":{s},\"hotswap_ms\":{d:.2},\"queue_wait_ms\":{d:.2},\"unsafe_excess\":{d:.6}}}}}", .{
            ctx.engine.cfg.mode.asStr(),
            ds.moe_mode.asStr(),
            ds.loop_passes,
            ds.loop_cd_omega,
            if (ds.ponder_on_fork) "true" else "false",
            if (ds.photon_used) "true" else "false",
            ds.hotswap_ms,
            ds.queue_wait_ms,
            ds.unsafe_excess_total,
        }) catch return;
        http_common.appendSseDataFrame(&sse_frame_buf, sse_buf.items) catch return;
    }
    sse_frame_buf.appendSlice("data: [DONE]\n\n") catch return;
    writer.writeAll(sse_frame_buf.items) catch {};
}

// =============================================================================
// Unit Tests
// =============================================================================

test "parseAssistantOutputEx handles truncated unclosed thinking" {
    const alloc = std.testing.allocator;
    var pa = try tok_mod.parseAssistantOutputEx(alloc, "Let me check step 1...", false, null, "abcdef012345", true, null);
    defer pa.deinit();
    try std.testing.expectEqualStrings("", pa.content);
    try std.testing.expectEqualStrings("Let me check step 1...", pa.reasoning.?);
}

test "OpenAI chat request photon field parsing (top-level and extra_body)" {
    const alloc = std.testing.allocator;
    const payloads = [_]struct { body: []const u8, want: eng_mod.PhotonReqMode }{
        .{ .body = "{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .want = .inherit },
        .{ .body = "{\"model\":\"qwen4\",\"photon\":true,\"messages\":[]}", .want = .auto },
        .{ .body = "{\"model\":\"qwen4\",\"photon\":false,\"messages\":[]}", .want = .off },
        .{ .body = "{\"model\":\"qwen4\",\"photon\":\"auto\",\"messages\":[]}", .want = .auto },
        .{ .body = "{\"model\":\"qwen4\",\"photon\":\"fast\",\"messages\":[]}", .want = .fast },
        .{ .body = "{\"model\":\"qwen4\",\"photon\":\"c8\",\"messages\":[]}", .want = .fast },
        .{ .body = "{\"model\":\"qwen4\",\"photon\":\"c4\",\"messages\":[]}", .want = .c4 },
        .{ .body = "{\"model\":\"qwen4\",\"extra_body\":{\"photon\":\"fast\"},\"messages\":[]}", .want = .fast },
        .{ .body = "{\"model\":\"qwen4\",\"extra_body\":{\"photon\":\"auto\"},\"messages\":[]}", .want = .auto },
        .{ .body = "{\"model\":\"qwen4\",\"extra_body\":{\"photon\":false},\"messages\":[]}", .want = .off },
    };
    for (payloads) |pl| {
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, pl.body, .{});
        defer parsed.deinit();
        try std.testing.expectEqual(pl.want, try eng_mod.parsePhotonFromJsonObj(parsed.value.object));
    }
    var bad = try std.json.parseFromSlice(std.json.Value, alloc, "{\"model\":\"qwen4\",\"photon\":\"c16\"}", .{});
    defer bad.deinit();
    try std.testing.expectError(error.InvalidPhotonMode, eng_mod.parsePhotonFromJsonObj(bad.value.object));
}

test "OpenAI usage JSON emits completion_tokens_details.reasoning_tokens" {
    const alloc = std.testing.allocator;
    const cases = [_]struct {
        prompt: usize,
        cached: usize,
        comp: usize,
        reasoning: usize,
    }{
        .{ .prompt = 120, .cached = 64, .comp = 480, .reasoning = 392 },
        .{ .prompt = 32, .cached = 0, .comp = 18, .reasoning = 0 },
    };
    for (cases) |tc| {
        var buf = std.ArrayList(u8).init(alloc);
        defer buf.deinit();
        const ds = eng_mod.DoneStats{
            .full_text = &.{},
            .finish_reason = "stop",
            .prompt_tokens = tc.prompt,
            .prefix_cached_tokens = tc.cached,
            .completion_tokens = tc.comp,
            .reasoning_tokens = tc.reasoning,
            .prefill_ms = 1.0,
            .decode_ms = 2.0,
            .prefill_tok_s = 100.0,
            .decode_tok_s = 200.0,
            .unsafe_excess_total = 0.0,
            .spec_used = true,
            .batch_used = false,
        };
        try writeUsageJson(buf.writer(), ds);
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, buf.items, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try std.testing.expectEqual(@as(i64, @intCast(tc.prompt)), obj.get("prompt_tokens").?.integer);
        try std.testing.expectEqual(@as(i64, @intCast(tc.comp)), obj.get("completion_tokens").?.integer);
        try std.testing.expectEqual(@as(i64, @intCast(tc.prompt + tc.comp)), obj.get("total_tokens").?.integer);
        const pdet = obj.get("prompt_tokens_details").?.object;
        try std.testing.expectEqual(@as(i64, @intCast(tc.cached)), pdet.get("cached_tokens").?.integer);
        const cdet = obj.get("completion_tokens_details").?.object;
        try std.testing.expectEqual(@as(i64, @intCast(tc.reasoning)), cdet.get("reasoning_tokens").?.integer);
    }
}

test "openai_routes: prefix_miss emits HTTP 409 conflict_error prefix_cache_miss before SSE 200 headers" {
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

    // 1. Non-streaming HTTP 409 conflict_error + code: prefix_cache_miss
    {
        const req = try alloc.create(eng_mod.GenRequest);
        req.* = .{
            .allocator = alloc,
            .ref_count = std.atomic.Value(u32).init(1),
            .prompt_tokens = try alloc.dupe(i32, &.{ 1, 2, 3, 4 }),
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
            .matched_tokens = 2,
            .required_tokens = 4,
            .prompt_tokens = 4,
        } });

        var out = std.ArrayList(u8).init(alloc);
        defer out.deinit();
        writeNonStreamingResponse(alloc, &ctx, conn, out.writer(), req, true, "chatcmpl-1", 1, "qwen4", "0123456789ab", null, null, false);
        try std.testing.expect(std.mem.startsWith(u8, out.items, "HTTP/1.1 409 Conflict\r\n"));
        const sep = std.mem.indexOf(u8, out.items, "\r\n\r\n") orelse return error.TestUnexpectedResult;
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, out.items[sep + 4 ..], .{});
        defer parsed.deinit();
        const err_obj = parsed.value.object.get("error").?.object;
        try std.testing.expectEqualStrings("conflict_error", err_obj.get("type").?.string);
        try std.testing.expectEqualStrings("prefix_cache_miss", err_obj.get("code").?.string);
    }

    // 2. Streaming HTTP 409 conflict_error BEFORE any HTTP/1.1 200 OK SSE headers
    {
        const req = try alloc.create(eng_mod.GenRequest);
        req.* = .{
            .allocator = alloc,
            .ref_count = std.atomic.Value(u32).init(1),
            .prompt_tokens = try alloc.dupe(i32, &.{ 1, 2, 3, 4 }),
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
            .parent_not_found = true,
            .prompt_tokens = 4,
        } });

        var out = std.ArrayList(u8).init(alloc);
        defer out.deinit();
        writeStreamingResponse(alloc, &ctx, conn, out.writer(), req, true, "chatcmpl-2", 1, "qwen4", "0123456789ab", false, null, null, false);
        try std.testing.expect(std.mem.startsWith(u8, out.items, "HTTP/1.1 409 Conflict\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, out.items, "200 OK") == null);
        try std.testing.expect(std.mem.indexOf(u8, out.items, "text/event-stream") == null);
        const sep = std.mem.indexOf(u8, out.items, "\r\n\r\n") orelse return error.TestUnexpectedResult;
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, out.items[sep + 4 ..], .{});
        defer parsed.deinit();
        const err_obj = parsed.value.object.get("error").?.object;
        try std.testing.expectEqualStrings("conflict_error", err_obj.get("type").?.string);
        try std.testing.expectEqualStrings("prefix_cache_miss", err_obj.get("code").?.string);
    }

    // 3. Invalid require_exact_prefix and malformed response_format return HTTP 400
    for ([_][]const u8{
        "{\"model\":\"qwen4\",\"require_exact_prefix\":\"true\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
        "{\"model\":\"qwen4\",\"response_format\":{\"type\":\"bogus\"},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
    }) |bad_body| {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, bad_body, .{});
        defer p.deinit();
        var out = std.ArrayList(u8).init(alloc);
        defer out.deinit();
        handleOpenAiGeneration(alloc, &ctx, conn, out.writer(), p.value.object, .{}, null, null, true);
        try std.testing.expect(std.mem.startsWith(u8, out.items, "HTTP/1.1 400 Bad Request\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, out.items, "\"invalid_request_error\"") != null);
    }
}

test "openai_routes: response_format json_object, json_schema, regex, and lark grammar parse cleanly" {
    const alloc = std.testing.allocator;
    const cases = [_]struct {
        body: []const u8,
        tag: std.meta.Tag(grammar_req.ParsedGrammarSpec),
    }{
        .{ .body = "{\"response_format\":{\"type\":\"json_object\"}}", .tag = .json_object },
        .{ .body = "{\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"out\",\"strict\":true,\"schema\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"integer\"}}}}}}", .tag = .json_schema },
        .{ .body = "{\"response_format\":{\"type\":\"regex\",\"regex\":\"^[a-z]+$\"}}", .tag = .regex },
        .{ .body = "{\"response_format\":{\"type\":\"grammar\",\"syntax\":\"lark\",\"grammar\":\"start: \\\"ok\\\"\"}}", .tag = .cfg_lark },
    };
    for (cases) |c| {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, c.body, .{});
        defer p.deinit();
        var spec = try grammar_req.parseOpenAiChatRequest(alloc, p.value.object);
        defer spec.deinit(alloc);
        try std.testing.expectEqual(c.tag, std.meta.activeTag(spec));
    }
}
