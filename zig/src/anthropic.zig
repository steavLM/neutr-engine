// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// anthropic.zig — Native Anthropic Messages API Translator & SSE Formatter
//                 (`POST /v1/messages` + `POST /v1/messages/count_tokens`)
// =============================================================================
// Translates Anthropic Messages API requests into NeuTR Strata's native chat
// rendering, vision, reasoning, and XML tool-grammar pipeline (100% lossless,
// 0.0 KL) so Claude Code and Anthropic SDKs can target `strata-openai-server`
// directly without any proxy layer.
const std = @import("std");
const tok_mod = @import("tokenizer.zig");
const tool_gram = @import("tool_grammar.zig");
const eng_mod = @import("engine.zig");

fn ctEqual(a: []const u8, b: []const u8) bool {
    var diff: usize = a.len ^ b.len;
    const n = @min(a.len, b.len);
    for (0..n) |i| diff |= @as(usize, a[i] ^ b[i]);
    return diff == 0;
}

/// Accepts either `x-api-key: <key>` or `Authorization: Bearer <key>`.
pub fn verifyAnthropicAuth(
    x_api_key: ?[]const u8,
    auth_header: ?[]const u8,
    valid_keys: []const []const u8,
) bool {
    if (valid_keys.len == 0) return true;
    if (x_api_key) |raw_key| {
        const key = std.mem.trim(u8, raw_key, " \t\r");
        if (key.len > 0) {
            var ok = false;
            for (valid_keys) |k| {
                if (ctEqual(key, k)) ok = true;
            }
            if (ok) return true;
        }
    }
    if (auth_header) |hdr| {
        if (std.mem.startsWith(u8, hdr, "Bearer ")) {
            const token = std.mem.trim(u8, hdr[7..], " \t\r");
            if (token.len > 0) {
                var ok = false;
                for (valid_keys) |k| {
                    if (ctEqual(token, k)) ok = true;
                }
                if (ok) return true;
            }
        }
    }
    return false;
}

pub fn formatErrorBody(
    allocator: std.mem.Allocator,
    msg: []const u8,
    err_type: []const u8,
) ![]u8 {
    var buf = std.ArrayList(u8).init(allocator);
    errdefer buf.deinit();
    const w = buf.writer();
    try w.writeAll("{\"type\":\"error\",\"error\":{\"type\":");
    try std.json.stringify(err_type, .{}, w);
    try w.writeAll(",\"message\":");
    try std.json.stringify(msg, .{}, w);
    try w.writeAll("}}");
    return buf.toOwnedSlice();
}

pub fn mapStopReason(finish_reason: []const u8, has_tool_calls: bool) []const u8 {
    // Check "length" BEFORE `has_tool_calls` so a tool call truncated mid-JSON by max_tokens
    // returns "max_tokens" rather than falsely returning executable "tool_use".
    if (std.mem.eql(u8, finish_reason, "length")) return "max_tokens";
    if (std.mem.eql(u8, finish_reason, "stop_sequence")) return "stop_sequence";
    if (has_tool_calls) return "tool_use";
    return "end_turn";
}

pub const TranslateError = error{
    MissingMessages,
    InvalidMessages,
    InvalidSystem,
    InvalidToolChoice,
    ToolChoiceRequiresTools,
    UnknownToolChoiceFunction,
    InvalidThinkingConfig,
    InvalidPhotonMode,
    OutOfMemory,
};

pub const TranslatedRequest = struct {
    arena: std.heap.ArenaAllocator,
    messages: []const std.json.Value,
    tools: ?[]const std.json.Value,
    tool_choice: tool_gram.ToolChoice,
    parallel_tool_calls: bool,
    enable_thinking: bool,
    reasoning_effort: []const u8,
    photon_req_mode: eng_mod.PhotonReqMode = .inherit,

    pub fn deinit(self: *TranslatedRequest) void {
        self.arena.deinit();
    }
};

fn extractTextBlocks(alloc: std.mem.Allocator, val: std.json.Value) ![]const u8 {
    switch (val) {
        .string => |s| return try alloc.dupe(u8, s),
        .array => |arr| {
            var out = std.ArrayList(u8).init(alloc);
            var count: usize = 0;
            for (arr.items) |blk| {
                if (blk != .object) continue;
                const bt = if (blk.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                if (std.mem.eql(u8, bt, "text")) {
                    if (blk.object.get("text")) |tx| {
                        if (tx == .string and tx.string.len > 0) {
                            if (count > 0) try out.append('\n');
                            try out.appendSlice(tx.string);
                            count += 1;
                        }
                    }
                }
            }
            return try out.toOwnedSlice();
        },
        else => return "",
    }
}

fn buildImageUrlValue(alloc: std.mem.Allocator, img_obj: std.json.ObjectMap) !?std.json.Value {
    const src_v = img_obj.get("source") orelse return null;
    if (src_v != .object) return null;
    const src = src_v.object;
    const stype = if (src.get("type")) |v| (if (v == .string) v.string else "") else "";

    var url_str: []const u8 = "";
    if (std.mem.eql(u8, stype, "base64")) {
        const data = if (src.get("data")) |v| (if (v == .string) v.string else "") else "";
        if (data.len == 0) return null;
        const media = if (src.get("media_type")) |v| (if (v == .string and v.string.len > 0) v.string else "image/png") else "image/png";
        url_str = try std.fmt.allocPrint(alloc, "data:{s};base64,{s}", .{ media, data });
    } else if (std.mem.eql(u8, stype, "url")) {
        const u = if (src.get("url")) |v| (if (v == .string) v.string else "") else "";
        if (u.len == 0) return null;
        url_str = try alloc.dupe(u8, u);
    } else {
        return null;
    }

    var iu_inner = std.json.ObjectMap.init(alloc);
    try iu_inner.put("url", .{ .string = url_str });
    var part = std.json.ObjectMap.init(alloc);
    try part.put("type", .{ .string = "image_url" });
    try part.put("image_url", .{ .object = iu_inner });
    return .{ .object = part };
}

fn translateAnthropicFrameElement(alloc: std.mem.Allocator, el: std.json.Value) !?[]const u8 {
    if (el == .string and el.string.len > 0) return try alloc.dupe(u8, el.string);
    if (el != .object) return null;
    const o = el.object;
    if (o.get("source")) |sv| {
        if (sv == .object) return translateAnthropicFrameElement(alloc, sv);
    }
    const stype = if (o.get("type")) |v| (if (v == .string) v.string else "") else "";
    if (std.mem.eql(u8, stype, "base64") or o.get("data") != null) {
        const data = if (o.get("data")) |v| (if (v == .string) v.string else "") else "";
        if (data.len == 0) return null;
        const media = if (o.get("media_type")) |v| (if (v == .string and v.string.len > 0) v.string else "image/png") else "image/png";
        return try std.fmt.allocPrint(alloc, "data:{s};base64,{s}", .{ media, data });
    }
    if (o.get("url")) |uv| {
        if (uv == .string and uv.string.len > 0) return try alloc.dupe(u8, uv.string);
    }
    if (o.get("image_url")) |iuv| {
        if (iuv == .string and iuv.string.len > 0) return try alloc.dupe(u8, iuv.string);
        if (iuv == .object) {
            if (iuv.object.get("url")) |uv| {
                if (uv == .string and uv.string.len > 0) return try alloc.dupe(u8, uv.string);
            }
        }
    }
    return null;
}

fn buildVideoPartValue(alloc: std.mem.Allocator, vid_obj: std.json.ObjectMap) !?std.json.Value {
    var part = std.json.ObjectMap.init(alloc);
    try part.put("type", .{ .string = "video" });

    // Preserve optional `fps` / `max_frames` from top-level block or nested `source`
    var fps_v = vid_obj.get("fps");
    var mf_v = vid_obj.get("max_frames");
    if (vid_obj.get("source")) |sv| {
        if (sv == .object) {
            if (fps_v == null) fps_v = sv.object.get("fps");
            if (mf_v == null) mf_v = sv.object.get("max_frames");
        }
    }
    if (fps_v) |fv| {
        if (fv == .float or fv == .integer) try part.put("fps", fv);
    }
    if (mf_v) |mv| {
        if (mv == .integer) try part.put("max_frames", mv);
    }

    // 1. Explicit `frames` array (top-level or inside `source`)
    var raw_frames_arr: ?[]const std.json.Value = null;
    if (vid_obj.get("frames")) |fv| {
        if (fv == .array and fv.array.items.len > 0) raw_frames_arr = fv.array.items;
    }
    if (raw_frames_arr == null) {
        if (vid_obj.get("source")) |sv| {
            if (sv == .object) {
                if (sv.object.get("frames")) |fv| {
                    if (fv == .array and fv.array.items.len > 0) raw_frames_arr = fv.array.items;
                }
            }
        }
    }
    if (raw_frames_arr) |fitems| {
        var out_arr = std.json.Array.init(alloc);
        for (fitems) |el| {
            if (try translateAnthropicFrameElement(alloc, el)) |u| {
                try out_arr.append(.{ .string = u });
            }
        }
        if (out_arr.items.len == 0) return null;
        try part.put("video", .{ .array = out_arr });
        return .{ .object = part };
    }

    // 2. Anthropic `source: { type: "base64"|"url", ... }`
    if (vid_obj.get("source")) |src_v| {
        if (src_v == .object) {
            const src = src_v.object;
            const stype = if (src.get("type")) |v| (if (v == .string) v.string else "") else "";
            if (std.mem.eql(u8, stype, "base64")) {
                const data = if (src.get("data")) |v| (if (v == .string) v.string else "") else "";
                if (data.len == 0) return null;
                const media = if (src.get("media_type")) |v| (if (v == .string and v.string.len > 0) v.string else "video/mp4") else "video/mp4";
                const url_str = try std.fmt.allocPrint(alloc, "data:{s};base64,{s}", .{ media, data });
                try part.put("video", .{ .string = url_str });
                return .{ .object = part };
            } else if (std.mem.eql(u8, stype, "url")) {
                const u = if (src.get("url")) |v| (if (v == .string) v.string else "") else "";
                if (u.len == 0) return null;
                try part.put("video", .{ .string = try alloc.dupe(u8, u) });
                return .{ .object = part };
            }
        }
    }

    // 3. Fallback: OpenAI-style `video` or `video_url` passed on an Anthropic `type: "video"` block
    if (vid_obj.get("video")) |vv| {
        if (vv == .string and vv.string.len > 0) {
            try part.put("video", .{ .string = try alloc.dupe(u8, vv.string) });
            return .{ .object = part };
        } else if (vv == .array and vv.array.items.len > 0) {
            var out_arr = std.json.Array.init(alloc);
            for (vv.array.items) |el| {
                if (try translateAnthropicFrameElement(alloc, el)) |u| {
                    try out_arr.append(.{ .string = u });
                }
            }
            if (out_arr.items.len == 0) return null;
            try part.put("video", .{ .array = out_arr });
            return .{ .object = part };
        }
    }
    if (vid_obj.get("video_url")) |vuv| {
        if (vuv == .string and vuv.string.len > 0) {
            try part.put("video", .{ .string = try alloc.dupe(u8, vuv.string) });
            return .{ .object = part };
        } else if (vuv == .object) {
            if (vuv.object.get("fps")) |fv| {
                if ((fv == .float or fv == .integer) and part.get("fps") == null) try part.put("fps", fv);
            }
            if (vuv.object.get("url")) |uv| {
                if (uv == .string and uv.string.len > 0) {
                    try part.put("video", .{ .string = try alloc.dupe(u8, uv.string) });
                    return .{ .object = part };
                }
            }
        }
    }
    return null;
}

fn buildToolResultContentValue(
    alloc: std.mem.Allocator,
    content_opt: ?std.json.Value,
    is_err: bool,
) !std.json.Value {
    const cv = content_opt orelse {
        return .{ .string = if (is_err) "[error]" else "" };
    };
    switch (cv) {
        .string => |s| {
            if (is_err) {
                if (s.len > 0) {
                    return .{ .string = try std.fmt.allocPrint(alloc, "[error] {s}", .{s}) };
                }
                return .{ .string = "[error]" };
            }
            return .{ .string = try alloc.dupe(u8, s) };
        },
        .array => |arr| {
            var parts = std.json.Array.init(alloc);
            var text_buf = std.ArrayList(u8).init(alloc);
            var has_media = false;
            var n_text: usize = 0;

            for (arr.items) |sub| {
                if (sub != .object) continue;
                const so = sub.object;
                const st = if (so.get("type")) |v| (if (v == .string) v.string else "") else "";
                if (std.mem.eql(u8, st, "text")) {
                    if (so.get("text")) |tx| {
                        if (tx == .string) {
                            if (tx.string.len > 0) {
                                if (n_text > 0) try text_buf.append('\n');
                                try text_buf.appendSlice(tx.string);
                                n_text += 1;
                            }
                            var tp = std.json.ObjectMap.init(alloc);
                            try tp.put("type", .{ .string = "text" });
                            try tp.put("text", .{ .string = try alloc.dupe(u8, tx.string) });
                            try parts.append(.{ .object = tp });
                        }
                    }
                } else if (std.mem.eql(u8, st, "image")) {
                    if (try buildImageUrlValue(alloc, so)) |img_part| {
                        has_media = true;
                        try parts.append(img_part);
                    }
                } else if (std.mem.eql(u8, st, "video")) {
                    if (try buildVideoPartValue(alloc, so)) |vid_part| {
                        has_media = true;
                        try parts.append(vid_part);
                    }
                }
            }

            if (has_media) {
                if (is_err) {
                    var err_part = std.json.ObjectMap.init(alloc);
                    try err_part.put("type", .{ .string = "text" });
                    try err_part.put("text", .{ .string = "[error] " });
                    try parts.insert(0, .{ .object = err_part });
                }
                return .{ .array = parts };
            }

            const body = try text_buf.toOwnedSlice();
            if (is_err) {
                if (body.len > 0) {
                    return .{ .string = try std.fmt.allocPrint(alloc, "[error] {s}", .{body}) };
                }
                return .{ .string = "[error]" };
            }
            return .{ .string = body };
        },
        else => return .{ .string = if (is_err) "[error]" else "" },
    }
}

fn translateTools(
    alloc: std.mem.Allocator,
    raw_tools: ?std.json.Value,
) !?[]const std.json.Value {
    const tv = raw_tools orelse return null;
    if (tv != .array or tv.array.items.len == 0) return null;

    var out = std.ArrayList(std.json.Value).init(alloc);
    for (tv.array.items) |item| {
        if (item != .object) continue;
        const tobj = item.object;
        // Already OpenAI-shaped? Preserve directly.
        if (tobj.get("function")) |fv| {
            if (fv == .object) {
                try out.append(item);
                continue;
            }
        }
        const name_v = tobj.get("name") orelse continue;
        if (name_v != .string or name_v.string.len == 0) continue;

        var fn_obj = std.json.ObjectMap.init(alloc);
        try fn_obj.put("name", .{ .string = try alloc.dupe(u8, name_v.string) });
        if (tobj.get("description")) |dv| {
            if (dv == .string) {
                try fn_obj.put("description", .{ .string = try alloc.dupe(u8, dv.string) });
            }
        }
        if (tobj.get("input_schema")) |sv| {
            if (sv == .object) {
                try fn_obj.put("parameters", sv);
            }
        } else if (tobj.get("parameters")) |pv| {
            if (pv == .object) {
                try fn_obj.put("parameters", pv);
            }
        } else {
            var def_schema = std.json.ObjectMap.init(alloc);
            try def_schema.put("type", .{ .string = "object" });
            try def_schema.put("properties", .{ .object = std.json.ObjectMap.init(alloc) });
            try fn_obj.put("parameters", .{ .object = def_schema });
        }

        var wrap = std.json.ObjectMap.init(alloc);
        try wrap.put("type", .{ .string = "function" });
        try wrap.put("function", .{ .object = fn_obj });
        try out.append(.{ .object = wrap });
    }
    if (out.items.len == 0) return null;
    return try out.toOwnedSlice();
}

fn findToolByName(tools: ?[]const std.json.Value, name: []const u8) bool {
    const ts = tools orelse return false;
    for (ts) |t| {
        if (t != .object) continue;
        if (t.object.get("function")) |fv| {
            if (fv == .object) {
                if (fv.object.get("name")) |nv| {
                    if (nv == .string and std.mem.eql(u8, nv.string, name)) return true;
                }
            }
        }
    }
    return false;
}

fn translateToolChoice(
    alloc: std.mem.Allocator,
    raw_tc: ?std.json.Value,
    tools: ?[]const std.json.Value,
) !struct { choice: tool_gram.ToolChoice, parallel: bool } {
    const tcv = raw_tc orelse return .{ .choice = .auto, .parallel = true };
    if (tcv == .null) return .{ .choice = .auto, .parallel = true };
    if (tcv == .string) {
        if (std.mem.eql(u8, tcv.string, "auto")) return .{ .choice = .auto, .parallel = true };
        if (std.mem.eql(u8, tcv.string, "none")) return .{ .choice = .none, .parallel = true };
        if (std.mem.eql(u8, tcv.string, "any") or std.mem.eql(u8, tcv.string, "required")) {
            if (tools == null or tools.?.len == 0) return error.ToolChoiceRequiresTools;
            return .{ .choice = .required, .parallel = true };
        }
        return error.InvalidToolChoice;
    }
    if (tcv != .object) return error.InvalidToolChoice;
    const obj = tcv.object;
    const disable_par = if (obj.get("disable_parallel_tool_use")) |dv| (if (dv == .bool) dv.bool else false) else false;
    const parallel = !disable_par;

    const ty_v = obj.get("type") orelse return error.InvalidToolChoice;
    if (ty_v != .string) return error.InvalidToolChoice;
    const ty = ty_v.string;
    if (std.mem.eql(u8, ty, "auto")) return .{ .choice = .auto, .parallel = parallel };
    if (std.mem.eql(u8, ty, "none")) return .{ .choice = .none, .parallel = parallel };
    if (std.mem.eql(u8, ty, "any")) {
        if (tools == null or tools.?.len == 0) return error.ToolChoiceRequiresTools;
        return .{ .choice = .required, .parallel = parallel };
    }
    if (std.mem.eql(u8, ty, "tool")) {
        const nv = obj.get("name") orelse return error.InvalidToolChoice;
        if (nv != .string or nv.string.len == 0) return error.InvalidToolChoice;
        if (!findToolByName(tools, nv.string)) return error.UnknownToolChoiceFunction;
        return .{ .choice = .{ .named = try alloc.dupe(u8, nv.string) }, .parallel = parallel };
    }
    return error.InvalidToolChoice;
}

fn resolveAnthropicThinking(
    obj: std.json.ObjectMap,
    default_enable: bool,
    default_effort: []const u8,
    style: tok_mod.ChatTemplateStyle,
) !struct { enable: bool, effort: []const u8 } {
    var enable = default_enable;
    var effort = default_effort;

    if (obj.get("thinking")) |tv| {
        if (tv == .object) {
            const to = tv.object;
            const ty = if (to.get("type")) |v| (if (v == .string) v.string else "") else "";
            if (std.mem.eql(u8, ty, "disabled")) {
                enable = false;
                effort = if (style == .qwen4) "off" else "xhigh";
            } else if (std.mem.eql(u8, ty, "enabled")) {
                enable = true;
                if (to.get("budget_tokens")) |bv| {
                    if (bv == .integer) {
                        if (bv.integer <= 2048) {
                            effort = "low";
                        } else if (bv.integer <= 8192) {
                            effort = if (style == .qwen4) "high" else "medium";
                        } else {
                            effort = if (style == .qwen4) "high" else "xhigh";
                        }
                    }
                }
            } else if (std.mem.eql(u8, ty, "adaptive")) {
                enable = true;
            } else if (ty.len > 0) {
                return error.InvalidThinkingConfig;
            }
        }
    }

    // Anthropic `output_config: { effort: "low"|"medium"|"high"|"max" }`
    if (obj.get("output_config")) |ocv| {
        if (ocv == .object) {
            if (ocv.object.get("effort")) |ev| {
                if (ev == .string and ev.string.len > 0) {
                    if (std.ascii.eqlIgnoreCase(ev.string, "low")) {
                        effort = "low";
                    } else if (std.ascii.eqlIgnoreCase(ev.string, "medium")) {
                        effort = if (style == .qwen4) "high" else "medium";
                    } else if (std.ascii.eqlIgnoreCase(ev.string, "high") or std.ascii.eqlIgnoreCase(ev.string, "max")) {
                        effort = if (style == .qwen4) "high" else "xhigh";
                    }
                }
            }
        }
    }

    // Optional NeuTR / Qwen overrides if explicitly provided on /v1/messages
    if (obj.get("enable_thinking")) |etv| {
        if (etv == .bool) enable = etv.bool;
    }
    if (obj.get("reasoning_effort")) |rev| {
        if (rev == .string and rev.string.len > 0) {
            if (std.ascii.eqlIgnoreCase(rev.string, "off") or std.ascii.eqlIgnoreCase(rev.string, "none")) {
                enable = false;
                effort = if (style == .qwen4) "off" else "xhigh";
            } else if (std.ascii.eqlIgnoreCase(rev.string, "low")) {
                enable = true;
                effort = "low";
            } else if (std.ascii.eqlIgnoreCase(rev.string, "medium")) {
                enable = true;
                effort = if (style == .qwen4) "high" else "medium";
            } else if (std.ascii.eqlIgnoreCase(rev.string, "high")) {
                enable = true;
                effort = if (style == .qwen4) "high" else "xhigh";
            } else if (std.ascii.eqlIgnoreCase(rev.string, "xhigh") or std.ascii.eqlIgnoreCase(rev.string, "max")) {
                enable = true;
                effort = "xhigh";
            }
        }
    }

    if (style == .qwen4) {
        if (!enable) {
            effort = "off";
        } else if (std.ascii.eqlIgnoreCase(effort, "off") or std.ascii.eqlIgnoreCase(effort, "none")) {
            effort = "high";
        }
    }

    return .{ .enable = enable, .effort = effort };
}

/// Translate an Anthropic `/v1/messages` JSON object into OpenAI-compatible
/// `messages` + `tools` + `tool_choice` + reasoning options backed by an owned arena.
pub fn translateRequest(
    base_allocator: std.mem.Allocator,
    obj: std.json.ObjectMap,
    default_enable_thinking: bool,
    default_reasoning_effort: []const u8,
    style: tok_mod.ChatTemplateStyle,
) TranslateError!TranslatedRequest {
    var arena = std.heap.ArenaAllocator.init(base_allocator);
    errdefer arena.deinit();
    const alloc = arena.allocator();

    const mv = obj.get("messages") orelse return error.MissingMessages;
    if (mv != .array or mv.array.items.len == 0) return error.InvalidMessages;

    const tools = try translateTools(alloc, obj.get("tools"));
    const tc_res = try translateToolChoice(alloc, obj.get("tool_choice"), tools);
    const think_res = try resolveAnthropicThinking(obj, default_enable_thinking, default_reasoning_effort, style);
    const photon_req_mode = try eng_mod.parsePhotonFromJsonObj(obj);

    var out_msgs = std.ArrayList(std.json.Value).init(alloc);

    // 1. Optional top-level `system` (string or array of text blocks)
    if (obj.get("system")) |sys_v| {
        if (sys_v != .null) {
            if (sys_v != .string and sys_v != .array) return error.InvalidSystem;
            const sys_txt = try extractTextBlocks(alloc, sys_v);
            if (sys_txt.len > 0) {
                var sm = std.json.ObjectMap.init(alloc);
                try sm.put("role", .{ .string = "system" });
                try sm.put("content", .{ .string = sys_txt });
                try out_msgs.append(.{ .object = sm });
            }
        }
    }

    // 2. Translate Anthropic messages array
    for (mv.array.items) |mval| {
        if (mval != .object) return error.InvalidMessages;
        const mobj = mval.object;
        const role_v = mobj.get("role") orelse return error.InvalidMessages;
        if (role_v != .string) return error.InvalidMessages;
        const role = role_v.string;
        const content_v = mobj.get("content") orelse return error.InvalidMessages;

        if (content_v == .string) {
            var om = std.json.ObjectMap.init(alloc);
            try om.put("role", .{ .string = try alloc.dupe(u8, role) });
            try om.put("content", .{ .string = try alloc.dupe(u8, content_v.string) });
            try out_msgs.append(.{ .object = om });
            continue;
        }
        if (content_v != .array) return error.InvalidMessages;

        if (std.mem.eql(u8, role, "assistant")) {
            var text_buf = std.ArrayList(u8).init(alloc);
            var think_buf = std.ArrayList(u8).init(alloc);
            var tc_arr = std.json.Array.init(alloc);
            var n_text: usize = 0;
            var n_think: usize = 0;

            for (content_v.array.items) |blk| {
                if (blk != .object) continue;
                const bo = blk.object;
                const bt = if (bo.get("type")) |v| (if (v == .string) v.string else "") else "";
                if (std.mem.eql(u8, bt, "text")) {
                    if (bo.get("text")) |tx| {
                        if (tx == .string and tx.string.len > 0) {
                            if (n_text > 0) try text_buf.append('\n');
                            try text_buf.appendSlice(tx.string);
                            n_text += 1;
                        }
                    }
                } else if (std.mem.eql(u8, bt, "thinking")) {
                    if (bo.get("thinking")) |tx| {
                        if (tx == .string and tx.string.len > 0) {
                            if (n_think > 0) try think_buf.append('\n');
                            try think_buf.appendSlice(tx.string);
                            n_think += 1;
                        }
                    }
                } else if (std.mem.eql(u8, bt, "tool_use")) {
                    const id_s = if (bo.get("id")) |v| (if (v == .string) v.string else "") else "";
                    const name_s = if (bo.get("name")) |v| (if (v == .string) v.string else "") else "";
                    if (name_s.len == 0) continue;

                    var args_buf = std.ArrayList(u8).init(alloc);
                    if (bo.get("input")) |inp| {
                        try std.json.stringify(inp, .{}, args_buf.writer());
                    } else {
                        try args_buf.appendSlice("{}");
                    }

                    var fn_o = std.json.ObjectMap.init(alloc);
                    try fn_o.put("name", .{ .string = try alloc.dupe(u8, name_s) });
                    try fn_o.put("arguments", .{ .string = try args_buf.toOwnedSlice() });

                    var tc_o = std.json.ObjectMap.init(alloc);
                    try tc_o.put("id", .{ .string = try alloc.dupe(u8, id_s) });
                    try tc_o.put("type", .{ .string = "function" });
                    try tc_o.put("function", .{ .object = fn_o });
                    try tc_arr.append(.{ .object = tc_o });
                }
            }

            var om = std.json.ObjectMap.init(alloc);
            try om.put("role", .{ .string = "assistant" });
            try om.put("content", .{ .string = try text_buf.toOwnedSlice() });
            if (think_buf.items.len > 0) {
                try om.put("reasoning_content", .{ .string = try think_buf.toOwnedSlice() });
            }
            if (tc_arr.items.len > 0) {
                try om.put("tool_calls", .{ .array = tc_arr });
            }
            try out_msgs.append(.{ .object = om });
        } else {
            // User turn: emit `tool_result` blocks as role="tool" messages first,
            // then any remaining text/image/video blocks as a role="user" message.
            var user_parts = std.json.Array.init(alloc);
            var user_text = std.ArrayList(u8).init(alloc);
            var has_media = false;
            var emitted_tool_results: usize = 0;
            var n_text: usize = 0;

            for (content_v.array.items) |blk| {
                if (blk != .object) continue;
                const bo = blk.object;
                const bt = if (bo.get("type")) |v| (if (v == .string) v.string else "") else "";
                if (std.mem.eql(u8, bt, "tool_result")) {
                    const tid = if (bo.get("tool_use_id")) |v| (if (v == .string) v.string else "") else "";
                    const is_err = if (bo.get("is_error")) |v| (if (v == .bool) v.bool else false) else false;
                    const final_content = try buildToolResultContentValue(alloc, bo.get("content"), is_err);

                    var tm = std.json.ObjectMap.init(alloc);
                    try tm.put("role", .{ .string = "tool" });
                    if (tid.len > 0) try tm.put("tool_call_id", .{ .string = try alloc.dupe(u8, tid) });
                    try tm.put("content", final_content);
                    try out_msgs.append(.{ .object = tm });
                    emitted_tool_results += 1;
                } else if (std.mem.eql(u8, bt, "text")) {
                    if (bo.get("text")) |tx| {
                        if (tx == .string) {
                            if (n_text > 0) try user_text.append('\n');
                            try user_text.appendSlice(tx.string);
                            n_text += 1;
                            var tp = std.json.ObjectMap.init(alloc);
                            try tp.put("type", .{ .string = "text" });
                            try tp.put("text", .{ .string = try alloc.dupe(u8, tx.string) });
                            try user_parts.append(.{ .object = tp });
                        }
                    }
                } else if (std.mem.eql(u8, bt, "image")) {
                    if (try buildImageUrlValue(alloc, bo)) |img_part| {
                        has_media = true;
                        try user_parts.append(img_part);
                    }
                } else if (std.mem.eql(u8, bt, "video")) {
                    if (try buildVideoPartValue(alloc, bo)) |vid_part| {
                        has_media = true;
                        try user_parts.append(vid_part);
                    }
                }
            }

            if (has_media) {
                var um = std.json.ObjectMap.init(alloc);
                try um.put("role", .{ .string = try alloc.dupe(u8, role) });
                try um.put("content", .{ .array = user_parts });
                try out_msgs.append(.{ .object = um });
            } else if (n_text > 0 or emitted_tool_results == 0) {
                var um = std.json.ObjectMap.init(alloc);
                try um.put("role", .{ .string = try alloc.dupe(u8, role) });
                try um.put("content", .{ .string = try user_text.toOwnedSlice() });
                try out_msgs.append(.{ .object = um });
            }
        }
    }

    return .{
        .arena = arena,
        .messages = try out_msgs.toOwnedSlice(),
        .tools = tools,
        .tool_choice = tc_res.choice,
        .parallel_tool_calls = tc_res.parallel,
        .enable_thinking = think_res.enable,
        .reasoning_effort = think_res.effort,
        .photon_req_mode = photon_req_mode,
    };
}

fn writeRawJsonObjectOrEmpty(allocator: std.mem.Allocator, w: anytype, raw_json: []const u8) !void {
    const trimmed = std.mem.trim(u8, raw_json, " \t\r\n");
    if (trimmed.len >= 2 and trimmed[0] == '{' and trimmed[trimmed.len - 1] == '}') {
        var check = std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{}) catch {
            try w.writeAll("{}");
            return;
        };
        defer check.deinit();
        if (check.value == .object) {
            try w.writeAll(trimmed);
            return;
        }
    }
    try w.writeAll("{}");
}

/// Format non-streaming Anthropic `Message` JSON response.
pub fn formatMessageResponse(
    allocator: std.mem.Allocator,
    msg_id: []const u8,
    req_model: []const u8,
    pa: tok_mod.ParsedAssistant,
    finish_reason: []const u8,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
) ![]u8 {
    var resp = std.ArrayList(u8).init(allocator);
    errdefer resp.deinit();
    const w = resp.writer();

    const stop_reason = mapStopReason(finish_reason, pa.tool_calls.len > 0);
    const uncached_in: usize = if (prompt_tokens >= cached_tokens) prompt_tokens - cached_tokens else 0;

    try w.writeAll("{\"id\":");
    try std.json.stringify(msg_id, .{}, w);
    try w.writeAll(",\"type\":\"message\",\"role\":\"assistant\",\"model\":");
    try std.json.stringify(req_model, .{}, w);
    try w.writeAll(",\"content\":[");

    var n_blocks: usize = 0;
    if (pa.reasoning) |rc| {
        if (rc.len > 0) {
            try w.writeAll("{\"type\":\"thinking\",\"thinking\":");
            try std.json.stringify(rc, .{}, w);
            try w.writeAll(",\"signature\":\"\"}");
            n_blocks += 1;
        }
    }
    if (pa.content.len > 0 or (n_blocks == 0 and pa.tool_calls.len == 0)) {
        if (n_blocks > 0) try w.writeByte(',');
        try w.writeAll("{\"type\":\"text\",\"text\":");
        try std.json.stringify(pa.content, .{}, w);
        try w.writeByte('}');
        n_blocks += 1;
    }
    for (pa.tool_calls) |tc| {
        if (n_blocks > 0) try w.writeByte(',');
        try w.writeAll("{\"type\":\"tool_use\",\"id\":");
        try std.json.stringify(tc.id, .{}, w);
        try w.writeAll(",\"name\":");
        try std.json.stringify(tc.name, .{}, w);
        try w.writeAll(",\"input\":");
        try writeRawJsonObjectOrEmpty(allocator, w, tc.arguments_json);
        try w.writeByte('}');
        n_blocks += 1;
    }

    try w.print(
        "],\"stop_reason\":\"{s}\",\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{d},\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":{d},\"output_tokens\":{d}}}}}",
        .{ stop_reason, uncached_in, cached_tokens, completion_tokens },
    );
    return resp.toOwnedSlice();
}

/// Anthropic SSE stream emitter compatible with `tok_mod.StreamChatParser`
/// (supports both atomic `onToolCall` and incremental `onToolCallStart`/`onToolCallArgsDelta`).
pub fn AnthropicStreamEmitter(comptime WriterType: type) type {
    return struct {
        pub const OpenKind = enum { none, thinking, text, tool_use_streaming };

        w_out: WriterType,
        buf: *std.ArrayList(u8),
        block_idx: usize = 0,
        open_kind: OpenKind = .none,
        has_tool_calls: bool = false,

        pub fn writeMessageStart(
            self: *@This(),
            msg_id: []const u8,
            req_model: []const u8,
            input_tokens: usize,
            cache_read_tokens: usize,
        ) !void {
            const uncached = if (input_tokens >= cache_read_tokens) input_tokens - cache_read_tokens else 0;
            self.buf.clearRetainingCapacity();
            const sw = self.buf.writer();
            try sw.writeAll("event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":");
            try std.json.stringify(msg_id, .{}, sw);
            try sw.writeAll(",\"type\":\"message\",\"role\":\"assistant\",\"model\":");
            try std.json.stringify(req_model, .{}, sw);
            try sw.print(
                ",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{d},\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":{d},\"output_tokens\":0}}}}}}\n\n",
                .{ uncached, cache_read_tokens },
            );
            try self.w_out.writeAll(self.buf.items);
        }

        pub fn closeOpenBlock(self: *@This()) !void {
            if (self.open_kind == .none) return;
            self.buf.clearRetainingCapacity();
            const sw = self.buf.writer();
            try sw.print("event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n", .{self.block_idx});
            try self.w_out.writeAll(self.buf.items);
            self.block_idx += 1;
            self.open_kind = .none;
        }

        pub fn onReasoning(self: *@This(), txt: []const u8) !void {
            if (txt.len == 0) return;
            if (self.open_kind != .thinking) {
                try self.closeOpenBlock();
                self.buf.clearRetainingCapacity();
                const sw = self.buf.writer();
                try sw.print(
                    "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}\n\n",
                    .{self.block_idx},
                );
                try self.w_out.writeAll(self.buf.items);
                self.open_kind = .thinking;
            }
            self.buf.clearRetainingCapacity();
            const sw = self.buf.writer();
            try sw.print(
                "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":",
                .{self.block_idx},
            );
            try std.json.stringify(txt, .{}, sw);
            try sw.writeAll("}}\n\n");
            try self.w_out.writeAll(self.buf.items);
        }

        pub fn onContent(self: *@This(), txt: []const u8) !void {
            if (txt.len == 0) return;
            if (self.open_kind != .text) {
                try self.closeOpenBlock();
                self.buf.clearRetainingCapacity();
                const sw = self.buf.writer();
                try sw.print(
                    "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n",
                    .{self.block_idx},
                );
                try self.w_out.writeAll(self.buf.items);
                self.open_kind = .text;
            }
            self.buf.clearRetainingCapacity();
            const sw = self.buf.writer();
            try sw.print(
                "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"text_delta\",\"text\":",
                .{self.block_idx},
            );
            try std.json.stringify(txt, .{}, sw);
            try sw.writeAll("}}\n\n");
            try self.w_out.writeAll(self.buf.items);
        }

        pub fn onToolCallStart(self: *@This(), _: usize, id: []const u8, name: []const u8) !void {
            try self.closeOpenBlock();
            self.has_tool_calls = true;
            self.buf.clearRetainingCapacity();
            const sw = self.buf.writer();
            try sw.print(
                "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"tool_use\",\"id\":",
                .{self.block_idx},
            );
            try std.json.stringify(id, .{}, sw);
            try sw.writeAll(",\"name\":");
            try std.json.stringify(name, .{}, sw);
            try sw.writeAll(",\"input\":{}}}\n\n");
            try sw.print(
                "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":\"{{\"}}}}\n\n",
                .{self.block_idx},
            );
            try self.w_out.writeAll(self.buf.items);
            self.open_kind = .tool_use_streaming;
        }

        pub fn onToolCallArgsDelta(self: *@This(), _: usize, args_delta: []const u8) !void {
            if (args_delta.len == 0 or self.open_kind != .tool_use_streaming) return;
            self.buf.clearRetainingCapacity();
            const sw = self.buf.writer();
            try sw.print(
                "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":",
                .{self.block_idx},
            );
            try std.json.stringify(args_delta, .{}, sw);
            try sw.writeAll("}}\n\n");
            try self.w_out.writeAll(self.buf.items);
        }

        pub fn onToolCall(self: *@This(), _: usize, tc: tok_mod.ParsedToolCall) !void {
            try self.closeOpenBlock();
            self.has_tool_calls = true;
            self.buf.clearRetainingCapacity();
            const sw = self.buf.writer();
            try sw.print(
                "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"tool_use\",\"id\":",
                .{self.block_idx},
            );
            try std.json.stringify(tc.id, .{}, sw);
            try sw.writeAll(",\"name\":");
            try std.json.stringify(tc.name, .{}, sw);
            try sw.writeAll(",\"input\":{}}}\n\n");
            if (tc.arguments_json.len > 0) {
                try sw.print(
                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":",
                    .{self.block_idx},
                );
                try std.json.stringify(tc.arguments_json, .{}, sw);
                try sw.writeAll("}}\n\n");
            }
            try sw.print(
                "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n",
                .{self.block_idx},
            );
            try self.w_out.writeAll(self.buf.items);
            self.block_idx += 1;
            self.open_kind = .none;
        }

        pub fn writeMessageEnd(
            self: *@This(),
            finish_reason: []const u8,
            prompt_tokens: usize,
            cache_read_tokens: usize,
            output_tokens: usize,
        ) !void {
            try self.closeOpenBlock();
            const stop_reason = mapStopReason(finish_reason, self.has_tool_calls);
            const uncached = if (prompt_tokens >= cache_read_tokens) prompt_tokens - cache_read_tokens else 0;
            self.buf.clearRetainingCapacity();
            const sw = self.buf.writer();
            try sw.print(
                "event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{s}\",\"stop_sequence\":null}},\"usage\":{{\"input_tokens\":{d},\"cache_read_input_tokens\":{d},\"output_tokens\":{d}}}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
                .{ stop_reason, uncached, cache_read_tokens, output_tokens },
            );
            try self.w_out.writeAll(self.buf.items);
        }
    };
}

// =============================================================================
// Unit Tests
// =============================================================================

test "anthropic auth accepts x-api-key and bearer" {
    const keys = [_][]const u8{ "sk-neutr-test-1", "sk-neutr-test-2" };
    try std.testing.expect(verifyAnthropicAuth("sk-neutr-test-1", null, &keys));
    try std.testing.expect(verifyAnthropicAuth(null, "Bearer sk-neutr-test-2", &keys));
    try std.testing.expect(!verifyAnthropicAuth("wrong", null, &keys));
    try std.testing.expect(!verifyAnthropicAuth(null, null, &keys));
    try std.testing.expect(verifyAnthropicAuth(null, null, &.{}));
}

test "anthropic translateRequest handles system blocks, tool_use/tool_result, vision, thinking, tool_choice" {
    const alloc = std.testing.allocator;
    const raw_json =
        \\{
        \\  "model": "qwen4-35b-a3b-neutr",
        \\  "max_tokens": 256,
        \\  "system": [{"type":"text","text":"You are helpful.","cache_control":{"type":"ephemeral"}}],
        \\  "thinking": {"type":"disabled"},
        \\  "tools": [{
        \\    "name": "get_weather",
        \\    "description": "Lookup weather",
        \\    "input_schema": {"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}
        \\  }],
        \\  "tool_choice": {"type":"tool","name":"get_weather","disable_parallel_tool_use":true},
        \\  "messages": [
        \\    {"role":"user","content":[
        \\      {"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},
        \\      {"type":"text","text":"What city?"}
        \\    ]},
        \\    {"role":"assistant","content":[
        \\      {"type":"thinking","thinking":"Check tool."},
        \\      {"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Tokyo"}}
        \\    ]},
        \\    {"role":"user","content":[
        \\      {"type":"tool_result","tool_use_id":"toolu_1","content":"22C sunny"},
        \\      {"type":"text","text":"Summarize."}
        \\    ]}
        \\  ]
        \\}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, raw_json, .{});
    defer parsed.deinit();

    var tr = try translateRequest(alloc, parsed.value.object, true, "high", .qwen4);
    defer tr.deinit();

    try std.testing.expect(!tr.enable_thinking);
    try std.testing.expectEqualStrings("off", tr.reasoning_effort);
    try std.testing.expect(!tr.parallel_tool_calls);
    try std.testing.expect(tr.tools != null);
    try std.testing.expectEqual(@as(usize, 1), tr.tools.?.len);
    switch (tr.tool_choice) {
        .named => |n| try std.testing.expectEqualStrings("get_weather", n),
        else => return error.TestUnexpectedResult,
    }
    // Expect: system + user(multimodal) + assistant(think+tool_use) + tool(tool_result) + user(Summarize.) = 5 msgs
    try std.testing.expectEqual(@as(usize, 5), tr.messages.len);
    try std.testing.expectEqualStrings("system", tr.messages[0].object.get("role").?.string);
    try std.testing.expectEqualStrings("user", tr.messages[1].object.get("role").?.string);
    try std.testing.expect(tr.messages[1].object.get("content").? == .array);
    const img_url = tr.messages[1].object.get("content").?.array.items[0].object.get("image_url").?.object.get("url").?.string;
    try std.testing.expectEqualStrings("data:image/png;base64,AAAA", img_url);
    try std.testing.expectEqualStrings("assistant", tr.messages[2].object.get("role").?.string);
    try std.testing.expectEqualStrings("Check tool.", tr.messages[2].object.get("reasoning_content").?.string);
    try std.testing.expectEqualStrings("tool", tr.messages[3].object.get("role").?.string);
    try std.testing.expectEqualStrings("toolu_1", tr.messages[3].object.get("tool_call_id").?.string);
    try std.testing.expectEqualStrings("22C sunny", tr.messages[3].object.get("content").?.string);
    try std.testing.expectEqualStrings("user", tr.messages[4].object.get("role").?.string);
    try std.testing.expectEqualStrings("Summarize.", tr.messages[4].object.get("content").?.string);
}

test "anthropic SSE emitter produces valid ordered block events" {
    const alloc = std.testing.allocator;
    var wire = std.ArrayList(u8).init(alloc);
    defer wire.deinit();
    var scratch = std.ArrayList(u8).init(alloc);
    defer scratch.deinit();

    var em = AnthropicStreamEmitter(@TypeOf(wire.writer())){
        .w_out = wire.writer(),
        .buf = &scratch,
    };
    try em.writeMessageStart("msg_test123", "qwen4-35b-a3b-neutr", 100, 40);
    try em.onReasoning("Thinking...");
    try em.onContent("Hello!");
    try em.onToolCall(0, .{
        .id = @constCast("call_1"),
        .name = @constCast("calc"),
        .arguments_json = @constCast("{\"x\":42}"),
    });
    try em.onToolCallStart(1, "call_2", "lookup");
    try em.onToolCallArgsDelta(1, "\"k\":\"v\"}");
    try em.writeMessageEnd("stop", 100, 40, 12);

    // Strictly JSON-parse EVERY single SSE `data:` line!
    var line_it = std.mem.splitScalar(u8, wire.items, '\n');
    var n_data: usize = 0;
    while (line_it.next()) |ln| {
        if (std.mem.startsWith(u8, ln, "data: ")) {
            var p = try std.json.parseFromSlice(std.json.Value, alloc, ln[6..], .{});
            p.deinit();
            n_data += 1;
        }
    }
    try std.testing.expect(n_data >= 10);
    try std.testing.expect(std.mem.indexOf(u8, wire.items, "event: message_start\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, wire.items, "\"thinking_delta\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, wire.items, "\"text_delta\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, wire.items, "\"input_json_delta\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, wire.items, "\"stop_reason\":\"tool_use\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, wire.items, "event: message_stop\n") != null);
    try std.testing.expectEqual(@as(usize, 4), em.block_idx);
}

test "anthropic formatMessageResponse renders thinking, text, parsed tool_use input object, and cache usage" {
    const alloc = std.testing.allocator;
    var tcs = [_]tok_mod.ParsedToolCall{.{
        .id = @constCast("toolu_abc"),
        .name = @constCast("get_weather"),
        .arguments_json = @constCast("{\"city\":\"Tokyo\"}"),
    }};
    const pa = tok_mod.ParsedAssistant{
        .allocator = alloc,
        .reasoning = @constCast("Checking forecast."),
        .content = @constCast("Sure, looking it up."),
        .tool_calls = &tcs,
    };
    const json_out = try formatMessageResponse(alloc, "msg_123", "qwen4-35b-a3b-neutr", pa, "stop", 500, 200, 42);
    defer alloc.free(json_out);

    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, json_out, .{});
    defer parsed.deinit();
    const o = parsed.value.object;
    try std.testing.expectEqualStrings("msg_123", o.get("id").?.string);
    try std.testing.expectEqualStrings("message", o.get("type").?.string);
    try std.testing.expectEqualStrings("tool_use", o.get("stop_reason").?.string);
    const content = o.get("content").?.array.items;
    try std.testing.expectEqual(@as(usize, 3), content.len);
    try std.testing.expectEqualStrings("thinking", content[0].object.get("type").?.string);
    try std.testing.expectEqualStrings("text", content[1].object.get("type").?.string);
    try std.testing.expectEqualStrings("tool_use", content[2].object.get("type").?.string);
    // Verify `input` is a real JSON object, not a string!
    try std.testing.expectEqualStrings("Tokyo", content[2].object.get("input").?.object.get("city").?.string);
    const usage = o.get("usage").?.object;
    try std.testing.expectEqual(@as(i64, 300), usage.get("input_tokens").?.integer);
    try std.testing.expectEqual(@as(i64, 200), usage.get("cache_read_input_tokens").?.integer);
    try std.testing.expectEqual(@as(i64, 42), usage.get("output_tokens").?.integer);
}

test "anthropic translateRequest parses per-request photon override modes" {
    const alloc = std.testing.allocator;
    const cases = [_]struct { body: []const u8, want: eng_mod.PhotonReqMode }{
        .{ .body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .want = .inherit },
        .{ .body = "{\"photon\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .want = .auto },
        .{ .body = "{\"photon\":false,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .want = .off },
        .{ .body = "{\"photon\":\"auto\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .want = .auto },
        .{ .body = "{\"photon\":\"fast\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .want = .fast },
        .{ .body = "{\"photon\":\"c8\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .want = .fast },
        .{ .body = "{\"photon\":\"c4\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .want = .c4 },
        .{ .body = "{\"extra_body\":{\"photon\":\"c4\"},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .want = .c4 },
    };
    for (cases) |c| {
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, c.body, .{});
        defer parsed.deinit();
        var tr = try translateRequest(alloc, parsed.value.object, true, "high", .qwen4);
        defer tr.deinit();
        try std.testing.expectEqual(c.want, tr.photon_req_mode);
    }
    // Invalid photon mode rejected cleanly
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, "{\"photon\":\"invalid\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .{});
        defer parsed.deinit();
        try std.testing.expectError(error.InvalidPhotonMode, translateRequest(alloc, parsed.value.object, true, "high", .qwen4));
    }
}

test "anthropic translateRequest translates video blocks (base64, url, frames) preserving mixed media order" {
    const alloc = std.testing.allocator;
    const vision_mod = @import("vision.zig");
    const raw_json =
        \\{
        \\  "model": "qwen4-35b-a3b-neutr",
        \\  "max_tokens": 128,
        \\  "messages": [
        \\    {"role":"user","content":[
        \\      {"type":"text","text":"Inspect:"},
        \\      {"type":"image","source":{"type":"base64","media_type":"image/png","data":"IMG0"}},
        \\      {"type":"video","fps":4.0,"source":{"type":"base64","media_type":"image/gif","data":"GIF1"}},
        \\      {"type":"video","source":{"type":"url","url":"https://example.com/clip.mp4"}},
        \\      {"type":"video","frames":[
        \\        "data:image/png;base64,FRM0",
        \\        {"type":"base64","media_type":"image/jpeg","data":"FRM1"}
        \\      ]},
        \\      {"type":"text","text":"Done."}
        \\    ]}
        \\  ]
        \\}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, raw_json, .{});
    defer parsed.deinit();

    var tr = try translateRequest(alloc, parsed.value.object, true, "high", .qwen4);
    defer tr.deinit();

    try std.testing.expectEqual(@as(usize, 1), tr.messages.len);
    var media = try vision_mod.extractMediaFromMessages(alloc, tr.messages);
    defer media.deinit(alloc);

    try std.testing.expectEqual(@as(usize, 4), media.items.len);
    try std.testing.expectEqual(vision_mod.MediaKind.image, media.items[0].kind);
    try std.testing.expectEqualStrings("data:image/png;base64,IMG0", media.items[0].url);

    try std.testing.expectEqual(vision_mod.MediaKind.video_url, media.items[1].kind);
    try std.testing.expectEqualStrings("data:image/gif;base64,GIF1", media.items[1].url);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), media.items[1].fps.?, 1e-6);

    try std.testing.expectEqual(vision_mod.MediaKind.video_url, media.items[2].kind);
    try std.testing.expectEqualStrings("https://example.com/clip.mp4", media.items[2].url);

    try std.testing.expectEqual(vision_mod.MediaKind.video_frames, media.items[3].kind);
    try std.testing.expectEqual(@as(usize, 2), media.items[3].frame_urls.len);
    try std.testing.expectEqualStrings("data:image/png;base64,FRM0", media.items[3].frame_urls[0]);
    try std.testing.expectEqualStrings("data:image/jpeg;base64,FRM1", media.items[3].frame_urls[1]);

    // Verify both Qwen4 and Qwen3.8 templates emit exact mixed placeholders for translated Anthropic messages
    for ([_]tok_mod.ChatTemplateStyle{ .qwen4, .qwen38 }) |style| {
        const rendered = try tok_mod.renderChat(alloc, style, tr.messages, null, false, "off", true, true);
        defer alloc.free(rendered);
        const want = "Inspect:<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|video_pad|><|vision_end|><|vision_start|><|video_pad|><|vision_end|><|vision_start|><|video_pad|><|vision_end|>Done.";
        try std.testing.expect(std.mem.indexOf(u8, rendered, want) != null);
    }
}

test "anthropic translateRequest preserves images inside tool_result arrays and handles empty is_error" {
    const alloc = std.testing.allocator;
    const vision_mod = @import("vision.zig");
    const glimmer_tpl = @import("glimmer_template.zig");

    const raw_json =
        \\{
        \\  "model": "muse-glimmer-1.5-30b-neutr",
        \\  "max_tokens": 128,
        \\  "messages": [
        \\    {"role":"user","content":"Take screenshot and check errors."},
        \\    {"role":"assistant","content":[
        \\      {"type":"tool_use","id":"toolu_img","name":"screenshot","input":{}},
        \\      {"type":"tool_use","id":"toolu_err_empty","name":"check_a","input":{}},
        \\      {"type":"tool_use","id":"toolu_err_img","name":"check_b","input":{}},
        \\      {"type":"tool_use","id":"toolu_text_arr","name":"check_c","input":{}}
        \\    ]},
        \\    {"role":"user","content":[
        \\      {"type":"tool_result","tool_use_id":"toolu_img","content":[
        \\        {"type":"text","text":"Captured:"},
        \\        {"type":"image","source":{"type":"base64","media_type":"image/png","data":"SHOT0"}},
        \\        {"type":"image","source":{"type":"url","url":"https://example.com/shot1.jpg"}}
        \\      ]},
        \\      {"type":"tool_result","tool_use_id":"toolu_err_empty","is_error":true,"content":""},
        \\      {"type":"tool_result","tool_use_id":"toolu_err_img","is_error":true,"content":[
        \\        {"type":"text","text":"Failed view:"},
        \\        {"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"ERRIMG"}}
        \\      ]},
        \\      {"type":"tool_result","tool_use_id":"toolu_text_arr","content":[
        \\        {"type":"text","text":"line 1"},
        \\        {"type":"text","text":"line 2"}
        \\      ]}
        \\    ]}
        \\  ]
        \\}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, raw_json, .{});
    defer parsed.deinit();

    var tr = try translateRequest(alloc, parsed.value.object, true, "high", .qwen4);
    defer tr.deinit();

    // user + assistant + 4 tool messages = 6 messages
    try std.testing.expectEqual(@as(usize, 6), tr.messages.len);

    // 1. Multimodal tool_result preserves structured content array with image_url blocks
    const m_img = tr.messages[2].object;
    try std.testing.expectEqualStrings("tool", m_img.get("role").?.string);
    try std.testing.expectEqualStrings("toolu_img", m_img.get("tool_call_id").?.string);
    const img_parts = m_img.get("content").?.array.items;
    try std.testing.expectEqual(@as(usize, 3), img_parts.len);
    try std.testing.expectEqualStrings("text", img_parts[0].object.get("type").?.string);
    try std.testing.expectEqualStrings("Captured:", img_parts[0].object.get("text").?.string);
    try std.testing.expectEqualStrings("image_url", img_parts[1].object.get("type").?.string);
    try std.testing.expectEqualStrings("data:image/png;base64,SHOT0", img_parts[1].object.get("image_url").?.object.get("url").?.string);
    try std.testing.expectEqualStrings("image_url", img_parts[2].object.get("type").?.string);
    try std.testing.expectEqualStrings("https://example.com/shot1.jpg", img_parts[2].object.get("image_url").?.object.get("url").?.string);

    // 2. is_error: true with empty body emits "[error]" instead of ""
    const m_err_empty = tr.messages[3].object;
    try std.testing.expectEqualStrings("[error]", m_err_empty.get("content").?.string);

    // 3. is_error: true with multimodal content prepends "[error] " text part and preserves image
    const m_err_img = tr.messages[4].object;
    const err_parts = m_err_img.get("content").?.array.items;
    try std.testing.expectEqual(@as(usize, 3), err_parts.len);
    try std.testing.expectEqualStrings("[error] ", err_parts[0].object.get("text").?.string);
    try std.testing.expectEqualStrings("Failed view:", err_parts[1].object.get("text").?.string);
    try std.testing.expectEqualStrings("data:image/jpeg;base64,ERRIMG", err_parts[2].object.get("image_url").?.object.get("url").?.string);

    // 4. Text-only array tool_result preserves backwards-compatible joined string
    const m_text_arr = tr.messages[5].object;
    try std.testing.expectEqualStrings("line 1\nline 2", m_text_arr.get("content").?.string);

    // 5. vision.extractMediaFromMessages extracts all 3 tool_result images in exact order
    var media = try vision_mod.extractMediaFromMessages(alloc, tr.messages);
    defer media.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 3), media.items.len);
    try std.testing.expectEqualStrings("data:image/png;base64,SHOT0", media.items[0].url);
    try std.testing.expectEqualStrings("https://example.com/shot1.jpg", media.items[1].url);
    try std.testing.expectEqualStrings("data:image/jpeg;base64,ERRIMG", media.items[2].url);

    // 6. Verify Qwen4, Qwen3.8, AND Glimmer templates render exact image placeholders inside tool outputs
    for ([_]tok_mod.ChatTemplateStyle{ .qwen4, .qwen38 }) |style| {
        const rendered = try tok_mod.renderChat(alloc, style, tr.messages, null, false, "off", true, true);
        defer alloc.free(rendered);
        try std.testing.expect(std.mem.indexOf(u8, rendered, "Captured:<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|image_pad|><|vision_end|>") != null);
        try std.testing.expect(std.mem.indexOf(u8, rendered, "[error] Failed view:<|vision_start|><|image_pad|><|vision_end|>") != null);
    }
    {
        const rendered = try glimmer_tpl.renderChatPrompt(alloc, tr.messages, .{});
        defer alloc.free(rendered);
        try std.testing.expect(std.mem.indexOf(u8, rendered, "<|start|>tool screenshot<|message|><tool_output name=\"screenshot\">\nCaptured:<|patch|><|patch|>\n</tool_output><|eot|>") != null);
        try std.testing.expect(std.mem.indexOf(u8, rendered, "<|start|>tool check_a<|message|><tool_output name=\"check_a\">\n[error]\n</tool_output><|eot|>") != null);
        try std.testing.expect(std.mem.indexOf(u8, rendered, "<|start|>tool check_b<|message|><tool_output name=\"check_b\">\n[error] Failed view:<|patch|>\n</tool_output><|eot|>") != null);
    }
}

test "anthropic mapStopReason prioritizes max_tokens over tool_use and supports stop_sequence" {
    try std.testing.expectEqualStrings("max_tokens", mapStopReason("length", true));
    try std.testing.expectEqualStrings("max_tokens", mapStopReason("length", false));
    try std.testing.expectEqualStrings("stop_sequence", mapStopReason("stop_sequence", false));
    try std.testing.expectEqualStrings("stop_sequence", mapStopReason("stop_sequence", true));
    try std.testing.expectEqualStrings("tool_use", mapStopReason("stop", true));
    try std.testing.expectEqualStrings("end_turn", mapStopReason("stop", false));

    // Verify formatMessageResponse never emits tool_use when truncated by max_tokens
    const alloc = std.testing.allocator;
    const id_buf = try alloc.dupe(u8, "call_trunc_0");
    defer alloc.free(id_buf);
    const name_buf = try alloc.dupe(u8, "bash");
    defer alloc.free(name_buf);
    const args_buf = try alloc.dupe(u8, "{\"cmd\":\"rm -rf /tmp/x");
    defer alloc.free(args_buf);
    var tcs = [_]tok_mod.ParsedToolCall{
        .{ .id = id_buf, .name = name_buf, .arguments_json = args_buf },
    };
    const content_buf = try alloc.dupe(u8, "");
    defer alloc.free(content_buf);
    const pa = tok_mod.ParsedAssistant{
        .allocator = alloc,
        .reasoning = null,
        .content = content_buf,
        .tool_calls = &tcs,
    };
    const body = try formatMessageResponse(alloc, "msg_trunc", "muse-glimmer-1.5-30b-neutr", pa, "length", 32, 0, 16);
    defer alloc.free(body);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"stop_reason\":\"max_tokens\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"stop_reason\":\"tool_use\"") == null);
}
