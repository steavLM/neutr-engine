// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_api_v2_wire.zig
//
// Wave 8 Competitive Gap #2B — Zero-Alloc / Low-Alloc OpenAI Wire Layer for
// Meta Muse Glimmer 1.5 closing remaining P1 API gaps vs vLLM / SGLang:
//   1. POST /v1/responses (OpenAI Responses API):
//        - `input` (string or structured message/content/function_call_output array)
//        - `instructions`, `previous_response_id` -> RadixCoW KV handle lookup
//        - `text.format` (`text` | `json_object` | `json_schema` -> WarpPDA compiler)
//        - `reasoning.effort` (`none`..`xhigh`) + `reasoning.summary`
//        - Non-streaming JSON + streaming SSE (`response.created`, `response.in_progress`,
//          `response.output_item.added/done`, `response.content_part.added/done`,
//          `response.output_text.delta/done`, `response.function_call_arguments.delta/done`,
//          `response.completed`)
//   2. GET /v1/models/{id} single-model metadata endpoint (200 JSON / 404 model_not_found)
//   3. `logprobs` + `top_logprobs` (0..20) OpenAI JSON serializer consuming Track Gap2A's
//      exact 168 B/token `GlimmerTopLogprobsResult` GPU output packet cleanly
//   4. `presence_penalty`, `frequency_penalty`, `logit_bias`, `parallel_tool_calls: false`
//      request parser, validator, Track Gap2A `GlimmerSlotPenaltyConfig` (32 B) exporter,
//      and stateful `ParallelToolCallGuard`
// =============================================================================

const std = @import("std");
const radix = @import("glimmer_radix_prefix.zig");
const pda_mod = @import("glimmer_grammar_pda.zig");
const grammar_req = @import("grammar_request.zig");
const tok_mod = @import("tokenizer.zig");

// =============================================================================
// 1. Track Gap2A C-ABI Parity (glimmer/strata_glimmer_penalties.cuh)
// =============================================================================

pub const VOCAB_SIZE: i32 = pda_mod.PDA_VOCAB_SIZE; // 202,048
pub const MAX_TOP_LOGPROBS: usize = 20;
pub const MAX_LOGIT_BIAS_GPU: usize = 64; // glimmer_penalties::kMaxLogitBias

/// Exact C-ABI match for glimmer_penalties::GlimmerTopLogprobsResult (168 B/token, align 8).
pub const GlimmerTopLogprobsResult = extern struct {
    chosen_token_id: i32 align(8), // offset 0,  4 B
    chosen_logprob: f32, //           offset 4,  4 B
    top_token_ids: [MAX_TOP_LOGPROBS]i32, // offset 8,  80 B
    top_logprobs: [MAX_TOP_LOGPROBS]f32, //  offset 88, 80 B
};

/// Exact C-ABI match for glimmer_penalties::GlimmerSlotPenaltyConfig (32 B, align 16).
pub const GlimmerSlotPenaltyConfig = extern struct {
    repeat_penalty: f32 align(16), // offset 0
    presence_penalty: f32, //         offset 4
    frequency_penalty: f32, //        offset 8
    n_hist_unique: i32, //            offset 12
    n_bias: i32, //                   offset 16
    hist_offset: i32, //              offset 20
    bias_offset: i32, //              offset 24
    max_hist_capacity: i32, //        offset 28
};

comptime {
    if (@sizeOf(GlimmerTopLogprobsResult) != 168) @compileError("GlimmerTopLogprobsResult must be 168 B");
    if (@alignOf(GlimmerTopLogprobsResult) != 8) @compileError("GlimmerTopLogprobsResult align must be 8");
    if (@offsetOf(GlimmerTopLogprobsResult, "chosen_token_id") != 0) @compileError("chosen_token_id offset mismatch");
    if (@offsetOf(GlimmerTopLogprobsResult, "chosen_logprob") != 4) @compileError("chosen_logprob offset mismatch");
    if (@offsetOf(GlimmerTopLogprobsResult, "top_token_ids") != 8) @compileError("top_token_ids offset mismatch");
    if (@offsetOf(GlimmerTopLogprobsResult, "top_logprobs") != 88) @compileError("top_logprobs offset mismatch");

    if (@sizeOf(GlimmerSlotPenaltyConfig) != 32) @compileError("GlimmerSlotPenaltyConfig must be 32 B");
    if (@alignOf(GlimmerSlotPenaltyConfig) != 16) @compileError("GlimmerSlotPenaltyConfig align must be 16");
    if (@offsetOf(GlimmerSlotPenaltyConfig, "repeat_penalty") != 0) @compileError("repeat_penalty offset mismatch");
    if (@offsetOf(GlimmerSlotPenaltyConfig, "presence_penalty") != 4) @compileError("presence_penalty offset mismatch");
    if (@offsetOf(GlimmerSlotPenaltyConfig, "frequency_penalty") != 8) @compileError("frequency_penalty offset mismatch");
    if (@offsetOf(GlimmerSlotPenaltyConfig, "n_hist_unique") != 12) @compileError("n_hist_unique offset mismatch");
    if (@offsetOf(GlimmerSlotPenaltyConfig, "n_bias") != 16) @compileError("n_bias offset mismatch");
    if (@offsetOf(GlimmerSlotPenaltyConfig, "hist_offset") != 20) @compileError("hist_offset offset mismatch");
    if (@offsetOf(GlimmerSlotPenaltyConfig, "bias_offset") != 24) @compileError("bias_offset offset mismatch");
    if (@offsetOf(GlimmerSlotPenaltyConfig, "max_hist_capacity") != 28) @compileError("max_hist_capacity offset mismatch");
}

pub inline fn makeNeutralPenaltyConfig(hist_offset: i32, bias_offset: i32, max_hist_cap: i32) GlimmerSlotPenaltyConfig {
    return .{
        .repeat_penalty = 1.0,
        .presence_penalty = 0.0,
        .frequency_penalty = 0.0,
        .n_hist_unique = 0,
        .n_bias = 0,
        .hist_offset = hist_offset,
        .bias_offset = bias_offset,
        .max_hist_capacity = max_hist_cap,
    };
}

pub inline fn isSlotPenaltyNeutral(cfg: GlimmerSlotPenaltyConfig) bool {
    return (cfg.repeat_penalty == 1.0) and
        (cfg.presence_penalty == 0.0) and
        (cfg.frequency_penalty == 0.0) and
        (cfg.n_bias <= 0);
}

// =============================================================================
// 2. Penalties, Logit Bias, Logprobs & Parallel Tool Calls Parser + Validator
// =============================================================================

pub const ApiSurface = enum {
    chat_completions,
    responses,
};

pub const WireError = error{
    InvalidJson,
    InvalidRequestObject,
    InvalidPresencePenalty,
    InvalidFrequencyPenalty,
    InvalidRepetitionPenalty,
    InvalidLogitBias,
    LogitBiasTooManyEntries,
    LogitBiasTokenOutOfRange,
    LogitBiasValueOutOfRange,
    InvalidParallelToolCalls,
    InvalidLogprobs,
    InvalidTopLogprobs,
    TopLogprobsRequiresLogprobs,
    InvalidReasoningEffort,
    InvalidTextFormat,
    InvalidInput,
    InvalidTools,
    InvalidToolChoice,
    InvalidPreviousResponseId,
    PreviousResponseNotFound,
    PreviousResponseModelMismatch,
    InvalidSamplingParam,
    InvalidTemperatureSchedule,
    OutOfMemory,
};

pub const MAX_RESPONSES_BODY_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_RESPONSES_JSON_DEPTH: usize = 64;

/// Zero-alloc fixed inline parsed sampling controls ready for GPU dispatch!
pub const SamplingControlsV2 = struct {
    repeat_penalty: f32 = 1.0,
    presence_penalty: f32 = 0.0,
    frequency_penalty: f32 = 0.0,
    logit_bias_tokens: [MAX_LOGIT_BIAS_GPU]i32 = .{0} ** MAX_LOGIT_BIAS_GPU,
    logit_bias_vals: [MAX_LOGIT_BIAS_GPU]f32 = .{0.0} ** MAX_LOGIT_BIAS_GPU,
    n_logit_bias: u8 = 0,
    parallel_tool_calls: bool = true,
    logprobs: bool = false,
    top_logprobs: u8 = 0,

    pub fn isPenaltyNeutral(self: *const SamplingControlsV2) bool {
        return self.repeat_penalty == 1.0 and
            self.presence_penalty == 0.0 and
            self.frequency_penalty == 0.0 and
            self.n_logit_bias == 0;
    }

    pub fn biasTokensSlice(self: *const SamplingControlsV2) []const i32 {
        return self.logit_bias_tokens[0..self.n_logit_bias];
    }

    pub fn biasValsSlice(self: *const SamplingControlsV2) []const f32 {
        return self.logit_bias_vals[0..self.n_logit_bias];
    }

    /// Exports directly into Track Gap2A's 32-byte GPU `GlimmerSlotPenaltyConfig`!
    pub fn toGpuSlotPenaltyConfig(
        self: *const SamplingControlsV2,
        n_hist_unique: i32,
        hist_offset: i32,
        bias_offset: i32,
        max_hist_capacity: i32,
    ) GlimmerSlotPenaltyConfig {
        return .{
            .repeat_penalty = self.repeat_penalty,
            .presence_penalty = self.presence_penalty,
            .frequency_penalty = self.frequency_penalty,
            .n_hist_unique = n_hist_unique,
            .n_bias = @intCast(self.n_logit_bias),
            .hist_offset = hist_offset,
            .bias_offset = bias_offset,
            .max_hist_capacity = max_hist_capacity,
        };
    }
};

fn jsonValToFiniteF32(v: std.json.Value) ?f32 {
    const f: f64 = switch (v) {
        .float => |x| x,
        .integer => |i| @floatFromInt(i),
        .number_string => |s| std.fmt.parseFloat(f64, s) catch return null,
        else => return null,
    };
    if (!std.math.isFinite(f)) return null;
    const f32_v: f32 = @floatCast(f);
    if (!std.math.isFinite(f32_v)) return null;
    return f32_v;
}

pub const TemperatureScheduleMode = enum(u8) {
    cosine,
    linear,
};

pub const TemperatureScheduleChannel = enum(u8) {
    all,
    thinking,
};

/// Optional in-stream per-token temperature annealing schedule (`cosine` or `linear`).
/// Zero-alloc fixed value type; omitted (`null`) incurs zero overhead.
pub const TemperatureSchedule = struct {
    start: f32,
    end: f32,
    tokens: u32,
    mode: TemperatureScheduleMode = .cosine,
    channel: TemperatureScheduleChannel = .thinking,
};

/// Strictly parses optional `"temperature_schedule"` JSON object:
/// `{ "start": f32, "end": f32, "tokens": u32, "mode": "cosine"|"linear", "channel": "all"|"thinking" }`.
/// Returns `null` when omitted or JSON `null`; fails closed (`error.InvalidTemperatureSchedule`)
/// on non-object, missing fields, non-finite values, negative temperatures, `tokens < 1`,
/// non-integer `tokens`, or unknown `mode` / `channel`.
pub fn parseTemperatureSchedule(obj: std.json.ObjectMap) WireError!?TemperatureSchedule {
    const raw = obj.get("temperature_schedule") orelse return null;
    if (raw == .null) return null;
    if (raw != .object) return error.InvalidTemperatureSchedule;
    const so = raw.object;

    const start_v = so.get("start") orelse return error.InvalidTemperatureSchedule;
    const start_raw = jsonValToFiniteF32(start_v) orelse return error.InvalidTemperatureSchedule;
    if (start_raw < 0.0) return error.InvalidTemperatureSchedule;
    const start: f32 = if (start_raw == 0.0) 0.0 else start_raw;

    const end_v = so.get("end") orelse return error.InvalidTemperatureSchedule;
    const end_raw = jsonValToFiniteF32(end_v) orelse return error.InvalidTemperatureSchedule;
    if (end_raw < 0.0) return error.InvalidTemperatureSchedule;
    const end: f32 = if (end_raw == 0.0) 0.0 else end_raw;

    const tok_v = so.get("tokens") orelse return error.InvalidTemperatureSchedule;
    if (tok_v != .integer or tok_v.integer < 1 or tok_v.integer > std.math.maxInt(u32)) {
        return error.InvalidTemperatureSchedule;
    }
    const tokens: u32 = @intCast(tok_v.integer);

    var mode: TemperatureScheduleMode = .cosine;
    if (so.get("mode")) |mv| {
        if (mv != .null) {
            if (mv != .string) return error.InvalidTemperatureSchedule;
            if (std.mem.eql(u8, mv.string, "cosine")) {
                mode = .cosine;
            } else if (std.mem.eql(u8, mv.string, "linear")) {
                mode = .linear;
            } else {
                return error.InvalidTemperatureSchedule;
            }
        }
    }

    var channel: TemperatureScheduleChannel = .thinking;
    if (so.get("channel")) |cv| {
        if (cv != .null) {
            if (cv != .string) return error.InvalidTemperatureSchedule;
            if (std.mem.eql(u8, cv.string, "all")) {
                channel = .all;
            } else if (std.mem.eql(u8, cv.string, "thinking")) {
                channel = .thinking;
            } else {
                return error.InvalidTemperatureSchedule;
            }
        }
    }

    return TemperatureSchedule{
        .start = start,
        .end = end,
        .tokens = tokens,
        .mode = mode,
        .channel = channel,
    };
}

/// Pure per-token temperature annealing evaluator:
/// - If `sched.channel == .thinking` and `!in_thinking_channel`, returns `sched.end`.
/// - If `step_idx == 0`, returns `sched.start`.
/// - If `step_idx >= sched.tokens` (or `sched.tokens == 0`), returns `sched.end`.
/// - Intermediate steps evaluate exact cosine
///   `end + 0.5 * (start - end) * (1 + cos(pi * step / tokens))`
///   or linear `start + (end - start) * (step / tokens)`.
pub fn evalTemperatureSchedule(
    sched: TemperatureSchedule,
    step_idx: u32,
    in_thinking_channel: bool,
) f32 {
    if (sched.channel == .thinking and !in_thinking_channel) {
        return sched.end;
    }
    if (sched.tokens == 0 or step_idx >= sched.tokens) {
        return sched.end;
    }
    if (step_idx == 0) {
        return sched.start;
    }
    const progress: f64 = @as(f64, @floatFromInt(step_idx)) / @as(f64, @floatFromInt(sched.tokens));
    const start64: f64 = @floatCast(sched.start);
    const end64: f64 = @floatCast(sched.end);
    const val64: f64 = switch (sched.mode) {
        .cosine => end64 + 0.5 * (start64 - end64) * (1.0 + @cos(std.math.pi * progress)),
        .linear => start64 + (end64 - start64) * progress,
    };
    return @floatCast(val64);
}

/// Zero-alloc parser & strict OpenAI validator for:
/// `presence_penalty`, `frequency_penalty`, `repetition_penalty`/`repeat_penalty`,
/// `logit_bias`, `parallel_tool_calls`, `logprobs`, and `top_logprobs` (0..20).
pub fn parseSamplingControlsV2(
    obj: std.json.ObjectMap,
    vocab_size: i32,
    surface: ApiSurface,
) WireError!SamplingControlsV2 {
    var out = SamplingControlsV2{};

    if (obj.get("presence_penalty")) |pv| {
        if (pv != .null) {
            const val = jsonValToFiniteF32(pv) orelse return error.InvalidPresencePenalty;
            if (val < -2.0 or val > 2.0) return error.InvalidPresencePenalty;
            out.presence_penalty = val;
        }
    }

    if (obj.get("frequency_penalty")) |fv| {
        if (fv != .null) {
            const val = jsonValToFiniteF32(fv) orelse return error.InvalidFrequencyPenalty;
            if (val < -2.0 or val > 2.0) return error.InvalidFrequencyPenalty;
            out.frequency_penalty = val;
        }
    }

    const rp_opt = obj.get("repetition_penalty") orelse obj.get("repeat_penalty");
    if (rp_opt) |rv| {
        if (rv != .null) {
            const val = jsonValToFiniteF32(rv) orelse return error.InvalidRepetitionPenalty;
            if (val <= 0.0 or val > 10.0) return error.InvalidRepetitionPenalty;
            out.repeat_penalty = val;
        }
    }

    if (obj.get("logit_bias")) |lbv| {
        if (lbv != .null) {
            if (lbv != .object) return error.InvalidLogitBias;
            var it = lbv.object.iterator();
            while (it.next()) |kv| {
                const key = kv.key_ptr.*;
                if (key.len == 0) return error.InvalidLogitBias;
                const tid = std.fmt.parseInt(i32, key, 10) catch return error.InvalidLogitBias;
                if (tid < 0 or tid >= vocab_size) return error.LogitBiasTokenOutOfRange;
                const bias = jsonValToFiniteF32(kv.value_ptr.*) orelse return error.InvalidLogitBias;
                if (bias < -100.0 or bias > 100.0) return error.LogitBiasValueOutOfRange;
                if (bias == 0.0) continue; // neutral bias is a strict no-op!
                if (out.n_logit_bias >= MAX_LOGIT_BIAS_GPU) return error.LogitBiasTooManyEntries;
                // Insertion-sort ascending by token_id for deterministic GPU layout & binary search!
                var ins: usize = out.n_logit_bias;
                while (ins > 0 and out.logit_bias_tokens[ins - 1] > tid) : (ins -= 1) {
                    out.logit_bias_tokens[ins] = out.logit_bias_tokens[ins - 1];
                    out.logit_bias_vals[ins] = out.logit_bias_vals[ins - 1];
                }
                if (ins > 0 and out.logit_bias_tokens[ins - 1] == tid) {
                    out.logit_bias_vals[ins - 1] = bias;
                } else {
                    out.logit_bias_tokens[ins] = tid;
                    out.logit_bias_vals[ins] = bias;
                    out.n_logit_bias += 1;
                }
            }
        }
    }

    if (obj.get("parallel_tool_calls")) |ptc| {
        if (ptc != .null) {
            if (ptc != .bool) return error.InvalidParallelToolCalls;
            out.parallel_tool_calls = ptc.bool;
        }
    }

    // Parse `include` on Responses API (e.g. ["message.output_text.logprobs"])
    var responses_include_logprobs = false;
    if (surface == .responses) {
        if (obj.get("include")) |inc| {
            if (inc == .array) {
                for (inc.array.items) |item| {
                    if (item == .string and std.mem.eql(u8, item.string, "message.output_text.logprobs")) {
                        responses_include_logprobs = true;
                        break;
                    }
                }
            }
        }
    }

    if (obj.get("logprobs")) |lpv| {
        if (lpv != .null) {
            if (lpv != .bool) return error.InvalidLogprobs;
            out.logprobs = lpv.bool;
        }
    } else if (responses_include_logprobs) {
        out.logprobs = true;
    }

    if (obj.get("top_logprobs")) |tlpv| {
        if (tlpv != .null) {
            if (tlpv != .integer) return error.InvalidTopLogprobs;
            if (tlpv.integer < 0 or tlpv.integer > @as(i64, MAX_TOP_LOGPROBS)) {
                return error.InvalidTopLogprobs;
            }
            out.top_logprobs = @intCast(tlpv.integer);
            if (surface == .chat_completions and !out.logprobs) {
                return error.TopLogprobsRequiresLogprobs;
            }
            if (surface == .responses and out.top_logprobs > 0) {
                out.logprobs = true;
            }
        }
    }

    return out;
}

/// Enforces `parallel_tool_calls: false` during streaming/post-parse tool emission.
pub const ParallelToolCallGuard = struct {
    allow_parallel: bool,
    emitted_count: u32 = 0,

    pub fn init(allow_parallel: bool) ParallelToolCallGuard {
        return .{ .allow_parallel = allow_parallel };
    }

    /// Returns true if another tool call is allowed to start; increments counter if allowed.
    pub fn tryBeginToolCall(self: *ParallelToolCallGuard) bool {
        if (!self.allow_parallel and self.emitted_count >= 1) return false;
        self.emitted_count += 1;
        return true;
    }

    /// Returns true once `parallel_tool_calls: false` has already completed one tool call
    /// and the engine should suppress additional `<atem:call>` / `<atem:invoke>` starts.
    pub fn shouldSuppressFurtherToolCalls(self: *const ParallelToolCallGuard) bool {
        return !self.allow_parallel and self.emitted_count >= 1;
    }
};

// =============================================================================
// 3. OpenAI `logprobs` + `top_logprobs` (0..20) Serializer (168 B/token Packet!)
// =============================================================================

/// Lightweight token-ID -> raw-bytes resolver working with VocabPreclassifier,
/// Tokenizer, or a plain slice array (ZERO heap allocation!).
pub const TokenBytesResolver = union(enum) {
    preclassifier: *const pda_mod.VocabPreclassifier,
    tokenizer: *const tok_mod.Tokenizer,
    slice_table: []const []const u8,

    pub fn resolve(self: TokenBytesResolver, token_id: i32) ?[]const u8 {
        if (token_id < 0) return null;
        const uid: usize = @intCast(token_id);
        switch (self) {
            .preclassifier => |pre| {
                if (uid >= pre.vocab_size) return null;
                return pre.decodedSlice(uid);
            },
            .tokenizer => |tok| {
                if (tok.predecoded_raw) |*pre| {
                    if (uid >= pre.lengths.len or pre.lengths[uid] == std.math.maxInt(u16)) return null;
                    return pre.slice(uid);
                }
                if (uid >= tok.id_to_piece.len) return null;
                return tok.id_to_piece[uid];
            },
            .slice_table => |tbl| {
                if (uid >= tbl.len) return null;
                return tbl[uid];
            },
        }
    }
};

inline fn sanitizeLogprob(lp: f32) f32 {
    if (!std.math.isFinite(lp)) {
        if (std.math.isNegativeInf(lp)) return -100.0;
        return 0.0;
    }
    return lp;
}

/// Writes JSON-escaped string contents for raw bytes, preserving all valid UTF-8
/// verbatim while escaping control chars/quotes/backslashes and replacing any
/// incomplete/invalid UTF-8 sequences with `\ufffd`.
fn writeJsonSafeInner(writer: anytype, raw: []const u8) !void {
    var i: usize = 0;
    while (i < raw.len) {
        const b = raw[i];
        if (b < 0x80) {
            switch (b) {
                '"' => try writer.writeAll("\\\""),
                '\\' => try writer.writeAll("\\\\"),
                0x08 => try writer.writeAll("\\b"),
                0x0C => try writer.writeAll("\\f"),
                '\n' => try writer.writeAll("\\n"),
                '\r' => try writer.writeAll("\\r"),
                '\t' => try writer.writeAll("\\t"),
                else => {
                    if (b < 0x20 or b == 0x7F) {
                        try writer.print("\\u{x:0>4}", .{b});
                    } else {
                        try writer.writeByte(b);
                    }
                },
            }
            i += 1;
            continue;
        }
        const seq_len = std.unicode.utf8ByteSequenceLength(b) catch {
            try writer.writeAll("\\ufffd");
            i += 1;
            continue;
        };
        if (i + seq_len <= raw.len and std.unicode.utf8ValidateSlice(raw[i .. i + seq_len])) {
            try writer.writeAll(raw[i .. i + seq_len]);
            i += seq_len;
        } else {
            try writer.writeAll("\\ufffd");
            i += 1;
        }
    }
}

/// Writes valid JSON string for raw token bytes, replacing any incomplete/invalid UTF-8
/// byte sequences with U+FFFD (`\ufffd`) while preserving exact raw bytes in `"bytes"`.
pub fn writeJsonSafeTokenString(writer: anytype, raw: []const u8) !void {
    try writer.writeByte('"');
    try writeJsonSafeInner(writer, raw);
    try writer.writeByte('"');
}

fn writeRawBytesArray(writer: anytype, raw_opt: ?[]const u8) !void {
    const raw = raw_opt orelse {
        try writer.writeAll("null");
        return;
    };
    try writer.writeByte('[');
    for (raw, 0..) |b, idx| {
        if (idx > 0) try writer.writeByte(',');
        try writer.print("{d}", .{b});
    }
    try writer.writeByte(']');
}

fn writeLogprobFloat(writer: anytype, lp: f32) !void {
    const s = sanitizeLogprob(lp);
    // Avoid emitting "-0.000000" for 0.0
    const clean: f64 = if (s == 0.0) 0.0 else @as(f64, s);
    try writer.print("{d:.6}", .{clean});
}

/// Serializes ONE 168-byte GPU `GlimmerTopLogprobsResult` entry into OpenAI JSON:
/// `{"token":"...","logprob":-0.123456,"bytes":[...],"top_logprobs":[...]}`.
pub fn writeSingleTokenLogprobJson(
    writer: anytype,
    pkt: *const GlimmerTopLogprobsResult,
    top_logprobs_k: u8,
    resolver: TokenBytesResolver,
) !void {
    const k: usize = @min(@as(usize, top_logprobs_k), MAX_TOP_LOGPROBS);
    const chosen_raw = resolver.resolve(pkt.chosen_token_id);

    try writer.writeAll("{\"token\":");
    try writeJsonSafeTokenString(writer, chosen_raw orelse "");
    try writer.writeAll(",\"logprob\":");
    try writeLogprobFloat(writer, pkt.chosen_logprob);
    try writer.writeAll(",\"bytes\":");
    try writeRawBytesArray(writer, chosen_raw);
    try writer.writeAll(",\"top_logprobs\":[");

    var emitted: usize = 0;
    for (0..k) |j| {
        const tid = pkt.top_token_ids[j];
        if (tid < 0) break;
        if (emitted > 0) try writer.writeByte(',');
        const top_raw = resolver.resolve(tid);
        try writer.writeAll("{\"token\":");
        try writeJsonSafeTokenString(writer, top_raw orelse "");
        try writer.writeAll(",\"logprob\":");
        try writeLogprobFloat(writer, pkt.top_logprobs[j]);
        try writer.writeAll(",\"bytes\":");
        try writeRawBytesArray(writer, top_raw);
        try writer.writeByte('}');
        emitted += 1;
    }
    try writer.writeAll("]}");
}

/// Serializes OpenAI Chat Completions `choices[0].logprobs`:
/// `{"content":[ ... ]}` consuming Track Gap2A's 168 B/token GPU packet slice!
pub fn writeChatCompletionLogprobsJson(
    writer: anytype,
    packets: []const GlimmerTopLogprobsResult,
    top_logprobs_k: u8,
    resolver: TokenBytesResolver,
) !void {
    try writer.writeAll("{\"content\":[");
    for (packets, 0..) |*pkt, idx| {
        if (idx > 0) try writer.writeByte(',');
        try writeSingleTokenLogprobJson(writer, pkt, top_logprobs_k, resolver);
    }
    try writer.writeAll("]}");
}

/// Serializes OpenAI Responses API `output[i].content[j].logprobs` array: `[ ... ]`.
pub fn writeResponsesOutputTextLogprobsJson(
    writer: anytype,
    packets: []const GlimmerTopLogprobsResult,
    top_logprobs_k: u8,
    resolver: TokenBytesResolver,
) !void {
    try writer.writeByte('[');
    for (packets, 0..) |*pkt, idx| {
        if (idx > 0) try writer.writeByte(',');
        try writeSingleTokenLogprobJson(writer, pkt, top_logprobs_k, resolver);
    }
    try writer.writeByte(']');
}

// =============================================================================
// 4. GET /v1/models/{id} Single-Model Metadata Endpoint
// =============================================================================

pub const ModelCapabilities = struct {
    max_model_len: u32 = 1_048_576,
    orbital_context_len: u32 = 4_194_304,
    vocab_size: u32 = @intCast(VOCAB_SIZE),
    quantization: []const u8 = "NVFP4",
    speculative_drafter: []const u8 = "DFlash-2",
    top_logprobs_max: u8 = MAX_TOP_LOGPROBS,
    supports_responses_api: bool = true,
    supports_structured_outputs: bool = true,
    supports_warp_pda_forced_splice: bool = true,
    supports_reasoning_effort: bool = true,
    supports_tool_calling: bool = true,
    supports_vision: bool = true,
    supports_radix_cow_prefix_cache: bool = true,
};

fn hexNibble(c: u8) ?u8 {
    if (c >= '0' and c <= '9') return c - '0';
    if (c >= 'a' and c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' and c <= 'F') return 10 + (c - 'A');
    return null;
}

/// Zero-alloc route matcher & percent-decoder for `GET /v1/models/{id}`.
/// Returns the decoded model ID slice backed by `decode_buf`, or `null` if path is not `/v1/models/{id}`.
pub fn parseSingleModelRoute(raw_target: []const u8, decode_buf: []u8) ?[]const u8 {
    const path = if (std.mem.indexOfScalar(u8, raw_target, '?')) |q| raw_target[0..q] else raw_target;
    const prefix = "/v1/models/";
    if (!std.mem.startsWith(u8, path, prefix)) return null;
    const raw_id = path[prefix.len..];
    if (raw_id.len == 0) return null;

    var out_len: usize = 0;
    var i: usize = 0;
    while (i < raw_id.len) {
        if (out_len >= decode_buf.len) return null;
        if (raw_id[i] == '%' and i + 2 < raw_id.len) {
            const hi = hexNibble(raw_id[i + 1]) orelse return null;
            const lo = hexNibble(raw_id[i + 2]) orelse return null;
            const byte: u8 = (hi << 4) | lo;
            if (byte == 0) return null;
            decode_buf[out_len] = byte;
            out_len += 1;
            i += 3;
        } else {
            decode_buf[out_len] = raw_id[i];
            out_len += 1;
            i += 1;
        }
    }
    const decoded = decode_buf[0..out_len];
    // Reject traversal attempts
    if (std.mem.indexOf(u8, decoded, "..") != null) return null;
    return decoded;
}

pub fn matchModelId(served_models: []const []const u8, requested_id: []const u8) ?[]const u8 {
    for (served_models) |m| {
        if (std.mem.eql(u8, m, requested_id)) return m;
    }
    for (served_models) |m| {
        if (std.ascii.eqlIgnoreCase(m, requested_id)) return m;
    }
    return null;
}

/// Formats `GET /v1/models/{id}` response JSON into `writer` and returns HTTP status code (200 or 404).
pub fn writeSingleModelHttpJson(
    writer: anytype,
    served_models: []const []const u8,
    requested_id: []const u8,
    created_ts: i64,
    caps: ModelCapabilities,
) !u16 {
    if (matchModelId(served_models, requested_id)) |matched| {
        const root_model = if (served_models.len > 0) served_models[0] else matched;
        try writer.writeAll("{\"id\":");
        try std.json.stringify(matched, .{}, writer);
        try writer.print(",\"object\":\"model\",\"created\":{d},\"owned_by\":\"neutr-strata\",\"root\":", .{created_ts});
        try std.json.stringify(root_model, .{}, writer);
        try writer.print(
            ",\"parent\":null,\"max_model_len\":{d},\"vocab_size\":{d},\"capabilities\":{{\"responses_api\":{},\"structured_outputs\":{},\"warp_pda_forced_splice\":{},\"reasoning_effort\":{},\"tool_calling\":{},\"vision\":{},\"radix_cow_prefix_cache\":{},\"top_logprobs_max\":{d},\"orbital_context_len\":{d},\"quantization\":",
            .{
                caps.max_model_len,
                caps.vocab_size,
                caps.supports_responses_api,
                caps.supports_structured_outputs,
                caps.supports_warp_pda_forced_splice,
                caps.supports_reasoning_effort,
                caps.supports_tool_calling,
                caps.supports_vision,
                caps.supports_radix_cow_prefix_cache,
                caps.top_logprobs_max,
                caps.orbital_context_len,
            },
        );
        try std.json.stringify(caps.quantization, .{}, writer);
        try writer.writeAll(",\"speculative_drafter\":");
        try std.json.stringify(caps.speculative_drafter, .{}, writer);
        try writer.writeAll("}}");
        return 200;
    }

    try writer.writeAll("{\"error\":{\"message\":\"The model '");
    if (std.unicode.utf8ValidateSlice(requested_id)) {
        try std.json.encodeJsonStringChars(requested_id, .{}, writer);
    } else {
        try writeJsonSafeInner(writer, requested_id);
    }
    try writer.writeAll("' does not exist\",\"type\":\"invalid_request_error\",\"param\":\"model\",\"code\":\"model_not_found\"}}");
    return 404;
}

// =============================================================================
// 5. POST /v1/responses — RadixCoW Handle Store, Request Parser & SSE Framing
// =============================================================================

pub const ReasoningEffortV2 = enum(u8) {
    none = 0,
    minimal = 1,
    low = 2,
    medium = 3,
    high = 4,
    xhigh = 5,

    pub fn asStr(self: ReasoningEffortV2) []const u8 {
        return switch (self) {
            .none => "none",
            .minimal => "minimal",
            .low => "low",
            .medium => "medium",
            .high => "high",
            .xhigh => "xhigh",
        };
    }

    pub fn parse(s: []const u8) WireError!ReasoningEffortV2 {
        if (std.ascii.eqlIgnoreCase(s, "none")) return .none;
        if (std.ascii.eqlIgnoreCase(s, "minimal")) return .minimal;
        if (std.ascii.eqlIgnoreCase(s, "low")) return .low;
        if (std.ascii.eqlIgnoreCase(s, "medium")) return .medium;
        if (std.ascii.eqlIgnoreCase(s, "high")) return .high;
        if (std.ascii.eqlIgnoreCase(s, "xhigh")) return .xhigh;
        return error.InvalidReasoningEffort;
    }

    pub fn enablesThinking(self: ReasoningEffortV2) bool {
        return self != .none;
    }
};

pub const TextFormatKind = enum(u8) {
    text = 0,
    json_object = 1,
    json_schema = 2,
    regex = 3,
    grammar = 4,
};

pub const TextFormatSpec = struct {
    kind: TextFormatKind = .text,
    name: ?[]const u8 = null,
    description: ?[]const u8 = null,
    strict: bool = true,
    /// Owned canonical JSON string of `schema` (for json_schema) or `{"type":"json_object"}`
    /// ready to pass directly into `glimmer_grammar_pda.compileJsonSchemaToWarpPda`!
    schema_json: ?[]u8 = null,

    pub fn deinit(self: *TextFormatSpec, allocator: std.mem.Allocator) void {
        if (self.schema_json) |sj| allocator.free(sj);
        self.schema_json = null;
    }
};

pub const InputMessageRole = enum(u8) {
    system,
    developer,
    user,
    assistant,
    tool,

    pub fn asStr(self: InputMessageRole) []const u8 {
        return switch (self) {
            .system => "system",
            .developer => "developer",
            .user => "user",
            .assistant => "assistant",
            .tool => "tool",
        };
    }
};

pub const ResponsesInputItemType = enum(u8) {
    message,
    function_call,
    function_call_output,
    reasoning,
};

pub const ResponsesInputItem = struct {
    role: InputMessageRole,
    item_type: ResponsesInputItemType = .message,
    text: []u8,
    call_id: ?[]u8 = null,
    name: ?[]u8 = null,

    pub fn deinit(self: *ResponsesInputItem, allocator: std.mem.Allocator) void {
        allocator.free(self.text);
        if (self.call_id) |cid| allocator.free(cid);
        if (self.name) |nm| allocator.free(nm);
    }
};

pub const ResponsesToolChoice = union(enum) {
    auto,
    none,
    required,
    named: []u8,

    pub fn deinit(self: *ResponsesToolChoice, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .named => |n| allocator.free(n),
            else => {},
        }
    }
};

/// Stored RadixCoW KV handle for `previous_response_id` O(1) prefix resume (ZERO re-prefill!).
pub const StoredResponseHandle = struct {
    response_id: []u8,
    model: []u8,
    radix_node_id: radix.NodeId,
    radix_prefix_hash: [16]u8,
    radix_tier_hash: [32]u8,
    input_tokens: u32,
    cached_tokens: u32,
    output_tokens: u32,
    total_tokens: u32,
    created_at: i64,
    last_used_tick: u64,
    instructions: ?[]u8,

    fn deinit(self: *StoredResponseHandle, allocator: std.mem.Allocator) void {
        allocator.free(self.response_id);
        allocator.free(self.model);
        if (self.instructions) |ins| allocator.free(ins);
    }
};

/// Caller-owned snapshot of a RadixCoW KV handle returned by `ResponseChainStore.lookup`.
/// Owns all slices so concurrent LRU eviction, re-record, or delete NEVER causes UAF!
pub const RadixResumeInfo = struct {
    previous_response_id: []u8,
    model: []u8,
    radix_node_id: radix.NodeId,
    radix_prefix_hash: [16]u8,
    radix_tier_hash: [32]u8,
    prior_total_tokens: u32,
    inherited_instructions: ?[]u8,

    pub fn deinit(self: *RadixResumeInfo, allocator: std.mem.Allocator) void {
        allocator.free(self.previous_response_id);
        allocator.free(self.model);
        if (self.inherited_instructions) |ins| allocator.free(ins);
    }
};

/// Thread-safe bounded LRU registry mapping `previous_response_id` -> exact RadixCoW KV handle!
pub const ResponseChainStore = struct {
    allocator: std.mem.Allocator,
    capacity: usize,
    mutex: std.Thread.Mutex = .{},
    map: std.StringHashMapUnmanaged(StoredResponseHandle),
    tick: u64 = 0,
    lookups: u64 = 0,
    hits: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, capacity: usize) ResponseChainStore {
        return .{
            .allocator = allocator,
            .capacity = @max(capacity, 1),
            .mutex = .{},
            .map = .{},
        };
    }

    pub fn deinit(self: *ResponseChainStore) void {
        self.mutex.lock();
        defer self.mutex.unlock();
        var it = self.map.valueIterator();
        while (it.next()) |h| {
            h.deinit(self.allocator);
        }
        self.map.deinit(self.allocator);
    }

    /// Generates an unguessable 128-bit cryptographically random response ID ("resp_" + 32 hex chars).
    pub fn generateResponseId(buf: []u8) []const u8 {
        if (buf.len < 37) return "resp_00000000000000000000000000000000";
        var raw: [16]u8 = undefined;
        std.crypto.random.bytes(&raw);
        const hex = std.fmt.bytesToHex(raw, .lower);
        @memcpy(buf[0..5], "resp_");
        @memcpy(buf[5..37], &hex);
        return buf[0..37];
    }

    pub fn record(
        self: *ResponseChainStore,
        response_id: []const u8,
        model: []const u8,
        radix_node_id: radix.NodeId,
        radix_prefix_hash: [16]u8,
        radix_tier_hash: [32]u8,
        input_tokens: u32,
        cached_tokens: u32,
        output_tokens: u32,
        created_at: i64,
        instructions: ?[]const u8,
    ) !void {
        self.mutex.lock();
        defer self.mutex.unlock();

        if (self.map.fetchRemove(response_id)) |old| {
            var h = old.value;
            h.deinit(self.allocator);
        }
        if (self.map.count() >= self.capacity) {
            var victim_key: ?[]const u8 = null;
            var oldest: u64 = std.math.maxInt(u64);
            var it = self.map.iterator();
            while (it.next()) |kv| {
                if (kv.value_ptr.last_used_tick < oldest) {
                    oldest = kv.value_ptr.last_used_tick;
                    victim_key = kv.key_ptr.*;
                }
            }
            if (victim_key) |vk| {
                if (self.map.fetchRemove(vk)) |removed| {
                    var h = removed.value;
                    h.deinit(self.allocator);
                }
            }
        }

        const id_copy = try self.allocator.dupe(u8, response_id);
        errdefer self.allocator.free(id_copy);
        const model_copy = try self.allocator.dupe(u8, model);
        errdefer self.allocator.free(model_copy);
        const ins_copy: ?[]u8 = if (instructions) |ins| try self.allocator.dupe(u8, ins) else null;
        errdefer if (ins_copy) |ic| self.allocator.free(ic);

        self.tick += 1;
        try self.map.put(self.allocator, id_copy, .{
            .response_id = id_copy,
            .model = model_copy,
            .radix_node_id = radix_node_id,
            .radix_prefix_hash = radix_prefix_hash,
            .radix_tier_hash = radix_tier_hash,
            .input_tokens = input_tokens,
            .cached_tokens = cached_tokens,
            .output_tokens = output_tokens,
            .total_tokens = input_tokens +| output_tokens,
            .created_at = created_at,
            .last_used_tick = self.tick,
            .instructions = ins_copy,
        });
    }

    /// Thread-safe lookup returning a caller-owned `RadixResumeInfo` copy (0 UAF across evictions/deletes!).
    pub fn lookup(self: *ResponseChainStore, out_allocator: std.mem.Allocator, prev_id: []const u8) std.mem.Allocator.Error!?RadixResumeInfo {
        self.mutex.lock();
        defer self.mutex.unlock();

        self.lookups += 1;
        if (self.map.getPtr(prev_id)) |h| {
            const id_copy = try out_allocator.dupe(u8, h.response_id);
            errdefer out_allocator.free(id_copy);
            const model_copy = try out_allocator.dupe(u8, h.model);
            errdefer out_allocator.free(model_copy);
            const ins_copy: ?[]u8 = if (h.instructions) |ins| try out_allocator.dupe(u8, ins) else null;
            errdefer if (ins_copy) |ic| out_allocator.free(ic);

            self.hits += 1;
            self.tick += 1;
            h.last_used_tick = self.tick;
            return .{
                .previous_response_id = id_copy,
                .model = model_copy,
                .radix_node_id = h.radix_node_id,
                .radix_prefix_hash = h.radix_prefix_hash,
                .radix_tier_hash = h.radix_tier_hash,
                .prior_total_tokens = h.total_tokens,
                .inherited_instructions = ins_copy,
            };
        }
        return null;
    }

    pub fn delete(self: *ResponseChainStore, response_id: []const u8) bool {
        self.mutex.lock();
        defer self.mutex.unlock();
        if (self.map.fetchRemove(response_id)) |removed| {
            var h = removed.value;
            h.deinit(self.allocator);
            return true;
        }
        return false;
    }
};

/// Fully parsed & validated `POST /v1/responses` request!
pub const ResponsesRequest = struct {
    allocator: std.mem.Allocator,
    model: ?[]u8 = null,
    instructions: ?[]u8 = null,
    previous_response_id: ?[]u8 = null,
    radix_resume: ?RadixResumeInfo = null,
    input_items: []ResponsesInputItem = &.{},
    text_format: TextFormatSpec = .{},
    parsed_grammar: grammar_req.ParsedGrammarSpec = .none,
    reasoning_effort: ReasoningEffortV2 = .medium,
    reasoning_summary: ?[]u8 = null,
    tools_json: ?[]u8 = null,
    tool_choice: ResponsesToolChoice = .auto,
    sampling: SamplingControlsV2 = .{},
    max_output_tokens: ?u32 = null,
    temperature: f32 = 1.0,
    temperature_schedule: ?TemperatureSchedule = null,
    top_p: f32 = 1.0,
    stream: bool = false,
    store: bool = true,
    return_token_ids: bool = false,
    seed: ?u64 = null,

    pub fn deinit(self: *ResponsesRequest) void {
        if (self.model) |m| self.allocator.free(m);
        if (self.instructions) |ins| self.allocator.free(ins);
        if (self.previous_response_id) |p| self.allocator.free(p);
        if (self.radix_resume) |*rr| rr.deinit(self.allocator);
        for (self.input_items) |*item| item.deinit(self.allocator);
        if (self.input_items.len > 0) self.allocator.free(self.input_items);
        self.text_format.deinit(self.allocator);
        self.parsed_grammar.deinit(self.allocator);
        if (self.reasoning_summary) |rs| self.allocator.free(rs);
        if (self.tools_json) |tj| self.allocator.free(tj);
        self.tool_choice.deinit(self.allocator);
    }
};

fn parseRoleStr(s: []const u8) InputMessageRole {
    if (std.ascii.eqlIgnoreCase(s, "system")) return .system;
    if (std.ascii.eqlIgnoreCase(s, "developer")) return .developer;
    if (std.ascii.eqlIgnoreCase(s, "assistant")) return .assistant;
    if (std.ascii.eqlIgnoreCase(s, "tool")) return .tool;
    return .user;
}

/// Parses and validates an OpenAI `POST /v1/responses` JSON request body.
/// If `chain_store` is provided and `previous_response_id` is set, performs O(1)
/// RadixCoW KV handle resolution (returning `error.PreviousResponseNotFound` on unknown ID).
pub fn parseResponsesRequest(
    allocator: std.mem.Allocator,
    body_json: []const u8,
    vocab_size: i32,
    chain_store: ?*ResponseChainStore,
) WireError!ResponsesRequest {
    return parseResponsesRequestEx(allocator, body_json, vocab_size, chain_store, &.{});
}

/// Variant accepting `served_models` aliases so chained `previous_response_id` requests
/// match across resolved aliases of the same served model (preventing false
/// `PreviousResponseModelMismatch` when Turn 1 omitted `model` or used an alias!).
pub fn parseResponsesRequestEx(
    allocator: std.mem.Allocator,
    body_json: []const u8,
    vocab_size: i32,
    chain_store: ?*ResponseChainStore,
    served_models: []const []const u8,
) WireError!ResponsesRequest {
    if (body_json.len == 0 or body_json.len > MAX_RESPONSES_BODY_BYTES) {
        return error.InvalidJson;
    }
    if (!pda_mod.validateJsonNestingDepth(body_json, MAX_RESPONSES_JSON_DEPTH)) {
        return error.InvalidJson;
    }
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, body_json, .{}) catch {
        return error.InvalidJson;
    };
    defer parsed.deinit();

    if (parsed.value != .object) return error.InvalidRequestObject;
    const obj = parsed.value.object;

    var req = ResponsesRequest{ .allocator = allocator };
    errdefer req.deinit();

    if (obj.get("model")) |mv| {
        if (mv == .string and mv.string.len > 0) {
            req.model = try allocator.dupe(u8, mv.string);
        }
    }


    if (obj.get("instructions")) |iv| {
        if (iv != .null) {
            if (iv != .string) return error.InvalidInput;
            req.instructions = try allocator.dupe(u8, iv.string);
        }
    }

    if (obj.get("previous_response_id")) |pv| {
        if (pv != .null) {
            if (pv != .string or pv.string.len == 0) return error.InvalidPreviousResponseId;
            req.previous_response_id = try allocator.dupe(u8, pv.string);
            if (chain_store) |store| {
                var handle = (try store.lookup(allocator, pv.string)) orelse return error.PreviousResponseNotFound;
                if (req.model) |want_model| {
                    const direct_match = std.ascii.eqlIgnoreCase(want_model, handle.model);
                    const alias_match = served_models.len > 0 and
                        matchModelId(served_models, want_model) != null and
                        matchModelId(served_models, handle.model) != null;
                    if (!direct_match and !alias_match) {
                        handle.deinit(allocator);
                        return error.PreviousResponseModelMismatch;
                    }
                }
                req.radix_resume = handle;
            }
        }
    }

    // Parse `input`: string OR array of message / function_call / function_call_output / reasoning items!
    const input_v = obj.get("input") orelse return error.InvalidInput;
    var items = std.ArrayListUnmanaged(ResponsesInputItem){};
    errdefer {
        for (items.items) |*it| it.deinit(allocator);
        items.deinit(allocator);
    }

    switch (input_v) {
        .string => |s| {
            const text_dup = try allocator.dupe(u8, s);
            errdefer allocator.free(text_dup);
            try items.append(allocator, .{
                .role = .user,
                .item_type = .message,
                .text = text_dup,
            });
        },
        .array => |arr| {
            for (arr.items) |elem| {
                if (elem == .string) {
                    const text_dup = try allocator.dupe(u8, elem.string);
                    errdefer allocator.free(text_dup);
                    try items.append(allocator, .{
                        .role = .user,
                        .item_type = .message,
                        .text = text_dup,
                    });
                    continue;
                }
                if (elem != .object) return error.InvalidInput;
                const eo = elem.object;
                if (eo.get("type")) |tv| {
                    if (tv != .string) return error.InvalidInput;
                    if (std.mem.eql(u8, tv.string, "function_call_output")) {
                        const call_id_v = eo.get("call_id") orelse return error.InvalidInput;
                        const out_v = eo.get("output") orelse return error.InvalidInput;
                        if (call_id_v != .string or out_v != .string) return error.InvalidInput;
                        const text_dup = try allocator.dupe(u8, out_v.string);
                        errdefer allocator.free(text_dup);
                        const call_id_dup = try allocator.dupe(u8, call_id_v.string);
                        errdefer allocator.free(call_id_dup);
                        try items.append(allocator, .{
                            .role = .tool,
                            .item_type = .function_call_output,
                            .text = text_dup,
                            .call_id = call_id_dup,
                        });
                        continue;
                    } else if (std.mem.eql(u8, tv.string, "function_call")) {
                        const name_v = eo.get("name") orelse return error.InvalidInput;
                        const args_v = eo.get("arguments") orelse return error.InvalidInput;
                        if (name_v != .string or name_v.string.len == 0 or args_v != .string) return error.InvalidInput;
                        const text_dup = try allocator.dupe(u8, args_v.string);
                        errdefer allocator.free(text_dup);
                        const name_dup = try allocator.dupe(u8, name_v.string);
                        errdefer allocator.free(name_dup);
                        const call_id_dup: ?[]u8 = if (eo.get("call_id")) |cv| blk: {
                            if (cv == .null) break :blk null;
                            if (cv != .string) return error.InvalidInput;
                            break :blk try allocator.dupe(u8, cv.string);
                        } else null;
                        errdefer if (call_id_dup) |c| allocator.free(c);
                        try items.append(allocator, .{
                            .role = .assistant,
                            .item_type = .function_call,
                            .text = text_dup,
                            .call_id = call_id_dup,
                            .name = name_dup,
                        });
                        continue;
                    } else if (std.mem.eql(u8, tv.string, "reasoning")) {
                        var joined = std.ArrayListUnmanaged(u8){};
                        errdefer joined.deinit(allocator);
                        if (eo.get("summary")) |sv| {
                            if (sv == .array) {
                                for (sv.array.items) |part| {
                                    if (part != .object) continue;
                                    if (part.object.get("text")) |pt| {
                                        if (pt == .string) {
                                            if (joined.items.len > 0) try joined.append(allocator, '\n');
                                            try joined.appendSlice(allocator, pt.string);
                                        }
                                    }
                                }
                            } else if (sv != .null) {
                                return error.InvalidInput;
                            }
                        }
                        const owned_r = try joined.toOwnedSlice(allocator);
                        errdefer allocator.free(owned_r);
                        try items.append(allocator, .{
                            .role = .assistant,
                            .item_type = .reasoning,
                            .text = owned_r,
                        });
                        continue;
                    }
                }
                const role = if (eo.get("role")) |rv|
                    (if (rv == .string) parseRoleStr(rv.string) else return error.InvalidInput)
                else
                    InputMessageRole.user;

                const content_v = eo.get("content") orelse return error.InvalidInput;
                switch (content_v) {
                    .string => |cs| {
                        const text_dup = try allocator.dupe(u8, cs);
                        errdefer allocator.free(text_dup);
                        try items.append(allocator, .{
                            .role = role,
                            .item_type = .message,
                            .text = text_dup,
                        });
                    },
                    .array => |parts| {
                        var joined = std.ArrayListUnmanaged(u8){};
                        errdefer joined.deinit(allocator);
                        for (parts.items) |part| {
                            if (part != .object) continue;
                            if (part.object.get("text")) |pt| {
                                if (pt == .string) {
                                    if (joined.items.len > 0) try joined.append(allocator, '\n');
                                    try joined.appendSlice(allocator, pt.string);
                                }
                            }
                        }
                        const owned_txt = try joined.toOwnedSlice(allocator);
                        errdefer allocator.free(owned_txt);
                        try items.append(allocator, .{
                            .role = role,
                            .item_type = .message,
                            .text = owned_txt,
                        });
                    },
                    else => return error.InvalidInput,
                }
            }
        },
        else => return error.InvalidInput,
    }
    req.input_items = try items.toOwnedSlice(allocator);

    // Parse `text.format` (`text` | `json_object` | `json_schema` | `regex` | `grammar`/`lark`/`ebnf`)
    // and optional `extra_body` / top-level `guided_*` constrained output specs via shared parser.
    req.parsed_grammar = grammar_req.parseOpenAiResponsesRequest(allocator, obj) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidTextFormat,
    };
    switch (req.parsed_grammar) {
        .none => {
            req.text_format.kind = .text;
        },
        .json_object => {
            req.text_format.kind = .json_object;
            req.text_format.schema_json = try allocator.dupe(u8, "{\"type\":\"json_object\"}");
        },
        .json_schema => |js| {
            req.text_format.kind = .json_schema;
            req.text_format.strict = js.strict;
            req.text_format.schema_json = try allocator.dupe(u8, js.schema_json);
        },
        .regex => {
            req.text_format.kind = .regex;
        },
        .cfg_lark, .cfg_gbnf => {
            req.text_format.kind = .grammar;
        },
    }

    // Parse `reasoning` (`effort` + optional `summary`)
    if (obj.get("reasoning")) |rv| {
        if (rv != .null) {
            if (rv != .object) return error.InvalidReasoningEffort;
            if (rv.object.get("effort")) |ev| {
                if (ev != .null) {
                    if (ev != .string) return error.InvalidReasoningEffort;
                    req.reasoning_effort = try ReasoningEffortV2.parse(ev.string);
                }
            }
            if (rv.object.get("summary")) |sv| {
                if (sv != .null) {
                    if (sv != .string) return error.InvalidReasoningEffort;
                    req.reasoning_summary = try allocator.dupe(u8, sv.string);
                }
            }
        }
    }

    // Parse `tools` + `tool_choice`
    if (obj.get("tools")) |tv| {
        if (tv != .null) {
            if (tv != .array) return error.InvalidTools;
            if (tv.array.items.len > 0) {
                var tb = std.ArrayListUnmanaged(u8){};
                errdefer tb.deinit(allocator);
                try std.json.stringify(tv, .{}, tb.writer(allocator));
                req.tools_json = try tb.toOwnedSlice(allocator);
            }
        }
    }
    if (obj.get("tool_choice")) |tcv| {
        if (tcv != .null) {
            switch (tcv) {
                .string => |s| {
                    if (std.mem.eql(u8, s, "auto")) {
                        req.tool_choice = .auto;
                    } else if (std.mem.eql(u8, s, "none")) {
                        req.tool_choice = .none;
                    } else if (std.mem.eql(u8, s, "required")) {
                        req.tool_choice = .required;
                    } else {
                        return error.InvalidToolChoice;
                    }
                },
                .object => |tco| {
                    const name_opt = tco.get("name") orelse blk: {
                        if (tco.get("function")) |fv| {
                            if (fv == .object) break :blk fv.object.get("name");
                        }
                        break :blk null;
                    };
                    const nv = name_opt orelse return error.InvalidToolChoice;
                    if (nv != .string or nv.string.len == 0) return error.InvalidToolChoice;
                    req.tool_choice = .{ .named = try allocator.dupe(u8, nv.string) };
                },
                else => return error.InvalidToolChoice,
            }
        }
    }
    switch (req.tool_choice) {
        .required, .named => {
            if (req.tools_json == null) return error.InvalidToolChoice;
        },
        .auto, .none => {},
    }

    // Parse penalties, logit_bias, parallel_tool_calls, logprobs, top_logprobs
    req.sampling = try parseSamplingControlsV2(obj, vocab_size, .responses);

    if (obj.get("max_output_tokens")) |mot| {
        if (mot != .null) {
            if (mot != .integer or mot.integer <= 0 or mot.integer > std.math.maxInt(u32)) return error.InvalidSamplingParam;
            req.max_output_tokens = @intCast(mot.integer);
        }
    }
    if (obj.get("temperature")) |temp| {
        if (temp != .null) {
            const val = jsonValToFiniteF32(temp) orelse return error.InvalidSamplingParam;
            if (val < 0.0 or val > 2.0) return error.InvalidSamplingParam;
            req.temperature = val;
        }
    }
    req.temperature_schedule = try parseTemperatureSchedule(obj);
    if (obj.get("top_p")) |tp| {
        if (tp != .null) {
            const val = jsonValToFiniteF32(tp) orelse return error.InvalidSamplingParam;
            if (val <= 0.0 or val > 1.0) return error.InvalidSamplingParam;
            req.top_p = val;
        }
    }
    if (obj.get("stream")) |st| {
        if (st != .null) {
            if (st != .bool) return error.InvalidSamplingParam;
            req.stream = st.bool;
        }
    }
    if (obj.get("store")) |sr| {
        if (sr != .null) {
            if (sr != .bool) return error.InvalidSamplingParam;
            req.store = sr.bool;
        }
    }
    if (obj.get("return_token_ids")) |rti| {
        if (rti != .null) {
            if (rti != .bool) return error.InvalidSamplingParam;
            req.return_token_ids = rti.bool;
        }
    }
    if (obj.get("seed")) |sd| {
        if (sd != .null) {
            if (sd != .integer or sd.integer < 0) return error.InvalidSamplingParam;
            req.seed = @intCast(sd.integer);
        }
    }

    return req;
}

pub const ResponsesFunctionCallOut = struct {
    item_id: []const u8,
    call_id: []const u8,
    name: []const u8,
    arguments: []const u8,
};

pub const ResponsesUsage = struct {
    input_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    output_tokens: u32 = 0,
    reasoning_tokens: u32 = 0,
};

pub const ResponsesObjectMeta = struct {
    response_id: []const u8,
    created_at: i64,
    model: []const u8,
    status: []const u8 = "completed",
    error_message: ?[]const u8 = null,
    incomplete_reason: ?[]const u8 = null,
    instructions: ?[]const u8 = null,
    previous_response_id: ?[]const u8 = null,
    max_output_tokens: ?u32 = null,
    temperature: f32 = 1.0,
    temperature_schedule: ?TemperatureSchedule = null,
    top_p: f32 = 1.0,
    parallel_tool_calls: bool = true,
    store: bool = true,
    reasoning_effort: ReasoningEffortV2 = .medium,
    text_format_kind: TextFormatKind = .text,
    reasoning_text: ?[]const u8 = null,
    message_item_id: []const u8 = "msg_0",
    output_text: ?[]const u8 = null,
    logprobs_packets: []const GlimmerTopLogprobsResult = &.{},
    top_logprobs_k: u8 = 0,
    resolver: ?TokenBytesResolver = null,
    prompt_token_ids: ?[]const i32 = null,
    output_token_ids: ?[]const i32 = null,
    output_token_logprobs: ?[]const ?f32 = null,
    function_calls: []const ResponsesFunctionCallOut = &.{},
    usage: ResponsesUsage = .{},
};

/// Serializes an OpenAI Responses API `object: "response"` JSON payload (for both
/// non-streaming `POST /v1/responses` AND `response.created` / `response.completed` SSE!).
pub fn writeResponsesJson(writer: anytype, m: ResponsesObjectMeta) !void {
    try writer.writeAll("{\"id\":");
    try std.json.stringify(m.response_id, .{}, writer);
    try writer.print(",\"object\":\"response\",\"created_at\":{d},\"status\":", .{m.created_at});
    try std.json.stringify(m.status, .{}, writer);
    try writer.writeAll(",\"error\":");
    if (m.error_message) |em| {
        try writer.writeAll("{\"code\":\"server_error\",\"message\":");
        try std.json.stringify(em, .{}, writer);
        try writer.writeByte('}');
    } else {
        try writer.writeAll("null");
    }
    try writer.writeAll(",\"incomplete_details\":");
    if (m.incomplete_reason) |ir| {
        try writer.writeAll("{\"reason\":");
        try std.json.stringify(ir, .{}, writer);
        try writer.writeByte('}');
    } else {
        try writer.writeAll("null");
    }
    try writer.writeAll(",\"instructions\":");
    if (m.instructions) |ins| {
        try std.json.stringify(ins, .{}, writer);
    } else {
        try writer.writeAll("null");
    }
    try writer.writeAll(",\"max_output_tokens\":");
    if (m.max_output_tokens) |mot| {
        try writer.print("{d}", .{mot});
    } else {
        try writer.writeAll("null");
    }
    try writer.writeAll(",\"model\":");
    try std.json.stringify(m.model, .{}, writer);

    // Output items array
    try writer.writeAll(",\"output\":[");
    var n_out: usize = 0;

    if (m.reasoning_text) |rt| {
        if (rt.len > 0) {
            try writer.writeAll("{\"type\":\"reasoning\",\"id\":\"rs_0\",\"summary\":[{\"type\":\"summary_text\",\"text\":");
            try std.json.stringify(rt, .{}, writer);
            try writer.writeAll("}]}");
            n_out += 1;
        }
    }

    if (m.output_text) |txt| {
        if (n_out > 0) try writer.writeByte(',');
        try writer.writeAll("{\"type\":\"message\",\"id\":");
        try std.json.stringify(m.message_item_id, .{}, writer);
        try writer.writeAll(",\"status\":");
        try std.json.stringify(m.status, .{}, writer);
        try writer.writeAll(",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":");
        try std.json.stringify(txt, .{}, writer);
        try writer.writeAll(",\"annotations\":[]");
        if (m.logprobs_packets.len > 0 and m.resolver != null) {
            try writer.writeAll(",\"logprobs\":");
            try writeResponsesOutputTextLogprobsJson(writer, m.logprobs_packets, m.top_logprobs_k, m.resolver.?);
        }
        try writer.writeAll("}]}");
        n_out += 1;
    }

    var guard = ParallelToolCallGuard.init(m.parallel_tool_calls);
    for (m.function_calls) |fc| {
        if (!guard.tryBeginToolCall()) break;
        if (n_out > 0) try writer.writeByte(',');
        try writer.writeAll("{\"type\":\"function_call\",\"id\":");
        try std.json.stringify(fc.item_id, .{}, writer);
        try writer.writeAll(",\"call_id\":");
        try std.json.stringify(fc.call_id, .{}, writer);
        try writer.writeAll(",\"name\":");
        try std.json.stringify(fc.name, .{}, writer);
        try writer.writeAll(",\"arguments\":");
        try std.json.stringify(fc.arguments, .{}, writer);
        try writer.writeAll(",\"status\":\"completed\"}");
        n_out += 1;
    }

    try writer.writeAll("],\"parallel_tool_calls\":");
    try writer.print("{}", .{m.parallel_tool_calls});
    try writer.writeAll(",\"previous_response_id\":");
    if (m.previous_response_id) |pid| {
        try std.json.stringify(pid, .{}, writer);
    } else {
        try writer.writeAll("null");
    }
    try writer.writeAll(",\"reasoning\":{\"effort\":");
    try std.json.stringify(m.reasoning_effort.asStr(), .{}, writer);
    try writer.writeAll(",\"summary\":null},\"store\":");
    try writer.print("{},\"temperature\":{d:.4},\"text\":{{\"format\":{{\"type\":", .{
        m.store,
        @as(f64, m.temperature),
    });
    const fmt_str: []const u8 = switch (m.text_format_kind) {
        .text => "text",
        .json_object => "json_object",
        .json_schema => "json_schema",
        .regex => "regex",
        .grammar => "grammar",
    };
    try std.json.stringify(fmt_str, .{}, writer);
    try writer.print("}}}},\"top_p\":{d:.4},\"usage\":{{\"input_tokens\":{d},\"input_tokens_details\":{{\"cached_tokens\":{d}}},\"output_tokens\":{d},\"output_tokens_details\":{{\"reasoning_tokens\":{d}}},\"total_tokens\":{d}}}", .{
        @as(f64, m.top_p),
        m.usage.input_tokens,
        m.usage.cached_tokens,
        m.usage.output_tokens,
        m.usage.reasoning_tokens,
        @as(u64, m.usage.input_tokens) + @as(u64, m.usage.output_tokens),
    });
    if (m.prompt_token_ids) |ptids| {
        try writer.writeAll(",\"prompt_token_ids\":[");
        for (ptids, 0..) |tid, i| {
            if (i > 0) try writer.writeByte(',');
            try writer.print("{d}", .{tid});
        }
        try writer.writeByte(']');
    }
    if (m.output_token_ids) |otids| {
        try writer.writeAll(",\"output_token_ids\":[");
        for (otids, 0..) |tid, i| {
            if (i > 0) try writer.writeByte(',');
            try writer.print("{d}", .{tid});
        }
        try writer.writeByte(']');
    }
    if (m.output_token_logprobs) |otlp| {
        try writer.writeAll(",\"logprobs\":[");
        for (otlp, 0..) |lp_opt, i| {
            if (i > 0) try writer.writeByte(',');
            if (lp_opt) |lp| {
                if (std.math.isFinite(lp)) {
                    try writer.print("{d:.6}", .{@as(f64, lp)});
                } else {
                    try writer.writeAll("null");
                }
            } else {
                try writer.writeAll("null");
            }
        }
        try writer.writeByte(']');
    }
    try writer.writeByte('}');
}

/// Zero-alloc OpenAI Responses API streaming SSE frame emitter with monotonic `sequence_number`.
pub fn ResponsesSseWriter(comptime WriterType: type) type {
    return struct {
        writer: WriterType,
        seq: u64 = 0,

        const Self = @This();

        pub fn init(writer: WriterType) Self {
            return .{ .writer = writer };
        }

        fn nextSeq(self: *Self) u64 {
            const s = self.seq;
            self.seq += 1;
            return s;
        }

        pub fn writeResponseCreated(self: *Self, meta: ResponsesObjectMeta) !void {
            var created_meta = meta;
            created_meta.status = "in_progress";
            created_meta.reasoning_text = null;
            created_meta.output_text = null;
            created_meta.function_calls = &.{};
            created_meta.usage = .{};
            try self.writer.writeAll("event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":");
            try self.writer.print("{d},\"response\":", .{self.nextSeq()});
            try writeResponsesJson(self.writer, created_meta);
            try self.writer.writeAll("}\n\n");
        }

        pub fn writeResponseInProgress(self: *Self, meta: ResponsesObjectMeta) !void {
            var ip_meta = meta;
            ip_meta.status = "in_progress";
            ip_meta.reasoning_text = null;
            ip_meta.output_text = null;
            ip_meta.function_calls = &.{};
            ip_meta.usage = .{};
            try self.writer.writeAll("event: response.in_progress\ndata: {\"type\":\"response.in_progress\",\"sequence_number\":");
            try self.writer.print("{d},\"response\":", .{self.nextSeq()});
            try writeResponsesJson(self.writer, ip_meta);
            try self.writer.writeAll("}\n\n");
        }

        pub fn writeOutputMessageItemAdded(self: *Self, output_index: usize, item_id: []const u8) !void {
            try self.writer.writeAll("event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"sequence_number\":");
            try self.writer.print("{d},\"output_index\":{d},\"item\":{{\"type\":\"message\",\"id\":", .{ self.nextSeq(), output_index });
            try std.json.stringify(item_id, .{}, self.writer);
            try self.writer.writeAll(",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}\n\n");
        }

        pub fn writeContentPartAdded(self: *Self, item_id: []const u8, output_index: usize, content_index: usize) !void {
            try self.writer.writeAll("event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"sequence_number\":");
            try self.writer.print("{d},\"item_id\":", .{self.nextSeq()});
            try std.json.stringify(item_id, .{}, self.writer);
            try self.writer.print(",\"output_index\":{d},\"content_index\":{d},\"part\":{{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}}}}\n\n", .{ output_index, content_index });
        }

        pub fn writeOutputTextDelta(
            self: *Self,
            item_id: []const u8,
            output_index: usize,
            content_index: usize,
            delta: []const u8,
            pkt_opt: ?*const GlimmerTopLogprobsResult,
            top_logprobs_k: u8,
            resolver_opt: ?TokenBytesResolver,
        ) !void {
            try self.writer.writeAll("event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"sequence_number\":");
            try self.writer.print("{d},\"item_id\":", .{self.nextSeq()});
            try std.json.stringify(item_id, .{}, self.writer);
            try self.writer.print(",\"output_index\":{d},\"content_index\":{d},\"delta\":", .{ output_index, content_index });
            try std.json.stringify(delta, .{}, self.writer);
            if (pkt_opt != null and resolver_opt != null) {
                try self.writer.writeAll(",\"logprobs\":[");
                try writeSingleTokenLogprobJson(self.writer, pkt_opt.?, top_logprobs_k, resolver_opt.?);
                try self.writer.writeByte(']');
            }
            try self.writer.writeAll("}\n\n");
        }

        pub fn writeOutputTextDone(self: *Self, item_id: []const u8, output_index: usize, content_index: usize, full_text: []const u8) !void {
            try self.writer.writeAll("event: response.output_text.done\ndata: {\"type\":\"response.output_text.done\",\"sequence_number\":");
            try self.writer.print("{d},\"item_id\":", .{self.nextSeq()});
            try std.json.stringify(item_id, .{}, self.writer);
            try self.writer.print(",\"output_index\":{d},\"content_index\":{d},\"text\":", .{ output_index, content_index });
            try std.json.stringify(full_text, .{}, self.writer);
            try self.writer.writeAll("}\n\n");
        }

        pub fn writeContentPartDone(self: *Self, item_id: []const u8, output_index: usize, content_index: usize, full_text: []const u8) !void {
            try self.writer.writeAll("event: response.content_part.done\ndata: {\"type\":\"response.content_part.done\",\"sequence_number\":");
            try self.writer.print("{d},\"item_id\":", .{self.nextSeq()});
            try std.json.stringify(item_id, .{}, self.writer);
            try self.writer.print(",\"output_index\":{d},\"content_index\":{d},\"part\":{{\"type\":\"output_text\",\"text\":", .{ output_index, content_index });
            try std.json.stringify(full_text, .{}, self.writer);
            try self.writer.writeAll(",\"annotations\":[]}}\n\n");
        }

        pub fn writeOutputMessageItemDone(self: *Self, output_index: usize, item_id: []const u8, full_text: []const u8) !void {
            try self.writer.writeAll("event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"sequence_number\":");
            try self.writer.print("{d},\"output_index\":{d},\"item\":{{\"type\":\"message\",\"id\":", .{ self.nextSeq(), output_index });
            try std.json.stringify(item_id, .{}, self.writer);
            try self.writer.writeAll(",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":");
            try std.json.stringify(full_text, .{}, self.writer);
            try self.writer.writeAll(",\"annotations\":[]}]}}\n\n");
        }

        pub fn writeOutputFunctionCallAdded(self: *Self, output_index: usize, item_id: []const u8, call_id: []const u8, name: []const u8) !void {
            try self.writer.writeAll("event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"sequence_number\":");
            try self.writer.print("{d},\"output_index\":{d},\"item\":{{\"type\":\"function_call\",\"id\":", .{ self.nextSeq(), output_index });
            try std.json.stringify(item_id, .{}, self.writer);
            try self.writer.writeAll(",\"call_id\":");
            try std.json.stringify(call_id, .{}, self.writer);
            try self.writer.writeAll(",\"name\":");
            try std.json.stringify(name, .{}, self.writer);
            try self.writer.writeAll(",\"arguments\":\"\",\"status\":\"in_progress\"}}\n\n");
        }

        pub fn writeFunctionCallArgumentsDelta(self: *Self, item_id: []const u8, output_index: usize, delta: []const u8) !void {
            try self.writer.writeAll("event: response.function_call_arguments.delta\ndata: {\"type\":\"response.function_call_arguments.delta\",\"sequence_number\":");
            try self.writer.print("{d},\"item_id\":", .{self.nextSeq()});
            try std.json.stringify(item_id, .{}, self.writer);
            try self.writer.print(",\"output_index\":{d},\"delta\":", .{output_index});
            try std.json.stringify(delta, .{}, self.writer);
            try self.writer.writeAll("}\n\n");
        }

        pub fn writeFunctionCallArgumentsDone(self: *Self, item_id: []const u8, output_index: usize, arguments: []const u8) !void {
            try self.writer.writeAll("event: response.function_call_arguments.done\ndata: {\"type\":\"response.function_call_arguments.done\",\"sequence_number\":");
            try self.writer.print("{d},\"item_id\":", .{self.nextSeq()});
            try std.json.stringify(item_id, .{}, self.writer);
            try self.writer.print(",\"output_index\":{d},\"arguments\":", .{output_index});
            try std.json.stringify(arguments, .{}, self.writer);
            try self.writer.writeAll("}\n\n");
        }

        pub fn writeOutputFunctionCallDone(self: *Self, output_index: usize, item_id: []const u8, call_id: []const u8, name: []const u8, arguments: []const u8) !void {
            try self.writer.writeAll("event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"sequence_number\":");
            try self.writer.print("{d},\"output_index\":{d},\"item\":{{\"type\":\"function_call\",\"id\":", .{ self.nextSeq(), output_index });
            try std.json.stringify(item_id, .{}, self.writer);
            try self.writer.writeAll(",\"call_id\":");
            try std.json.stringify(call_id, .{}, self.writer);
            try self.writer.writeAll(",\"name\":");
            try std.json.stringify(name, .{}, self.writer);
            try self.writer.writeAll(",\"arguments\":");
            try std.json.stringify(arguments, .{}, self.writer);
            try self.writer.writeAll(",\"status\":\"completed\"}}\n\n");
        }

        pub fn writeResponseCompleted(self: *Self, meta: ResponsesObjectMeta) !void {
            var done_meta = meta;
            done_meta.status = "completed";
            try self.writer.writeAll("event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":");
            try self.writer.print("{d},\"response\":", .{self.nextSeq()});
            try writeResponsesJson(self.writer, done_meta);
            try self.writer.writeAll("}\n\n");
        }

        pub fn writeResponseIncomplete(self: *Self, meta: ResponsesObjectMeta) !void {
            var inc_meta = meta;
            inc_meta.status = "incomplete";
            if (inc_meta.incomplete_reason == null) inc_meta.incomplete_reason = "max_output_tokens";
            try self.writer.writeAll("event: response.incomplete\ndata: {\"type\":\"response.incomplete\",\"sequence_number\":");
            try self.writer.print("{d},\"response\":", .{self.nextSeq()});
            try writeResponsesJson(self.writer, inc_meta);
            try self.writer.writeAll("}\n\n");
        }

        pub fn writeResponseFailed(self: *Self, meta: ResponsesObjectMeta, err_msg: []const u8) !void {
            var fail_meta = meta;
            fail_meta.status = "failed";
            fail_meta.error_message = err_msg;
            try self.writer.writeAll("event: response.failed\ndata: {\"type\":\"response.failed\",\"sequence_number\":");
            try self.writer.print("{d},\"response\":", .{self.nextSeq()});
            try writeResponsesJson(self.writer, fail_meta);
            try self.writer.writeAll("}\n\n");
        }
    };
}

// =============================================================================
// 6. Comprehensive CPU Unit Tests (Zero Leaks, JSON Round-Trip & ABI Parity!)
// =============================================================================

test "1. Exact C-ABI parity with Track Gap2A strata_glimmer_penalties.cuh (168 B & 32 B)" {
    try std.testing.expectEqual(@as(usize, 168), @sizeOf(GlimmerTopLogprobsResult));
    try std.testing.expectEqual(@as(usize, 8), @alignOf(GlimmerTopLogprobsResult));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(GlimmerTopLogprobsResult, "chosen_token_id"));
    try std.testing.expectEqual(@as(usize, 4), @offsetOf(GlimmerTopLogprobsResult, "chosen_logprob"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(GlimmerTopLogprobsResult, "top_token_ids"));
    try std.testing.expectEqual(@as(usize, 88), @offsetOf(GlimmerTopLogprobsResult, "top_logprobs"));

    try std.testing.expectEqual(@as(usize, 32), @sizeOf(GlimmerSlotPenaltyConfig));
    try std.testing.expectEqual(@as(usize, 16), @alignOf(GlimmerSlotPenaltyConfig));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(GlimmerSlotPenaltyConfig, "n_bias"));
    try std.testing.expectEqual(@as(usize, 28), @offsetOf(GlimmerSlotPenaltyConfig, "max_hist_capacity"));

    const neutral = makeNeutralPenaltyConfig(0, 0, 1024);
    try std.testing.expect(isSlotPenaltyNeutral(neutral));
}

test "2. GET /v1/models/{id} route matching, percent-decoding, 200 metadata & 404 errors" {
    const alloc = std.testing.allocator;
    const served = [_][]const u8{
        "Muse-Glimmer-1.5-30B-NVFP4",
        "meta-models/muse-glimmer-1.5",
    };

    var dec_buf: [256]u8 = undefined;
    try std.testing.expect(parseSingleModelRoute("/v1/models", &dec_buf) == null);
    try std.testing.expect(parseSingleModelRoute("/v1/models/", &dec_buf) == null);
    try std.testing.expect(parseSingleModelRoute("/v1/models/../etc/passwd", &dec_buf) == null);

    const id1 = parseSingleModelRoute("/v1/models/Muse-Glimmer-1.5-30B-NVFP4?verbose=1", &dec_buf).?;
    try std.testing.expectEqualStrings("Muse-Glimmer-1.5-30B-NVFP4", id1);

    const id2 = parseSingleModelRoute("/v1/models/meta-models%2Fmuse-glimmer-1.5", &dec_buf).?;
    try std.testing.expectEqualStrings("meta-models/muse-glimmer-1.5", id2);

    var out = std.ArrayListUnmanaged(u8){};
    defer out.deinit(alloc);

    const st200 = try writeSingleModelHttpJson(out.writer(alloc), &served, id2, 1766160000, .{});
    try std.testing.expectEqual(@as(u16, 200), st200);
    var p200 = try std.json.parseFromSlice(std.json.Value, alloc, out.items, .{});
    defer p200.deinit();
    try std.testing.expectEqualStrings("meta-models/muse-glimmer-1.5", p200.value.object.get("id").?.string);
    try std.testing.expectEqualStrings("model", p200.value.object.get("object").?.string);
    try std.testing.expectEqual(@as(i64, 202_048), p200.value.object.get("vocab_size").?.integer);
    try std.testing.expectEqual(@as(i64, 20), p200.value.object.get("capabilities").?.object.get("top_logprobs_max").?.integer);

    out.clearRetainingCapacity();
    const st404 = try writeSingleModelHttpJson(out.writer(alloc), &served, "nonexistent-model", 1766160000, .{});
    try std.testing.expectEqual(@as(u16, 404), st404);
    var p404 = try std.json.parseFromSlice(std.json.Value, alloc, out.items, .{});
    defer p404.deinit();
    try std.testing.expectEqualStrings("model_not_found", p404.value.object.get("error").?.object.get("code").?.string);
}

test "3. presence_penalty, frequency_penalty, logit_bias, top_logprobs & parallel_tool_calls validation" {
    const alloc = std.testing.allocator;

    // Valid full configuration
    const valid_json =
        \\{
        \\  "presence_penalty": 0.75,
        \\  "frequency_penalty": -0.5,
        \\  "repetition_penalty": 1.15,
        \\  "logit_bias": {"4200": -100, "12": 3.5, "999": 0},
        \\  "parallel_tool_calls": false,
        \\  "logprobs": true,
        \\  "top_logprobs": 20
        \\}
    ;
    var pv = try std.json.parseFromSlice(std.json.Value, alloc, valid_json, .{});
    defer pv.deinit();
    const sc = try parseSamplingControlsV2(pv.value.object, VOCAB_SIZE, .chat_completions);
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), sc.presence_penalty, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -0.5), sc.frequency_penalty, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.15), sc.repeat_penalty, 1e-6);
    try std.testing.expect(!sc.parallel_tool_calls);
    try std.testing.expect(sc.logprobs);
    try std.testing.expectEqual(@as(u8, 20), sc.top_logprobs);
    // Neutral bias (0) omitted; sorted ascending: 12 then 4200!
    try std.testing.expectEqual(@as(u8, 2), sc.n_logit_bias);
    try std.testing.expectEqual(@as(i32, 12), sc.biasTokensSlice()[0]);
    try std.testing.expectEqual(@as(i32, 4200), sc.biasTokensSlice()[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 3.5), sc.biasValsSlice()[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -100.0), sc.biasValsSlice()[1], 1e-6);

    const gpu_cfg = sc.toGpuSlotPenaltyConfig(128, 0, 0, 4096);
    try std.testing.expect(!isSlotPenaltyNeutral(gpu_cfg));
    try std.testing.expectEqual(@as(i32, 2), gpu_cfg.n_bias);

    // ParallelToolCallGuard strictly caps emission to 1 when parallel_tool_calls == false!
    var guard = ParallelToolCallGuard.init(sc.parallel_tool_calls);
    try std.testing.expect(guard.tryBeginToolCall());
    try std.testing.expect(guard.shouldSuppressFurtherToolCalls());
    try std.testing.expect(!guard.tryBeginToolCall());

    // Error-case validation checks
    const bad_cases = [_]struct { json: []const u8, err: WireError }{
        .{ .json = "{\"presence_penalty\": 2.5}", .err = error.InvalidPresencePenalty },
        .{ .json = "{\"frequency_penalty\": -2.1}", .err = error.InvalidFrequencyPenalty },
        .{ .json = "{\"logit_bias\": {\"202048\": 1.0}}", .err = error.LogitBiasTokenOutOfRange },
        .{ .json = "{\"logit_bias\": {\"10\": 100.5}}", .err = error.LogitBiasValueOutOfRange },
        .{ .json = "{\"logit_bias\": {\"abc\": 1.0}}", .err = error.InvalidLogitBias },
        .{ .json = "{\"top_logprobs\": 21, \"logprobs\": true}", .err = error.InvalidTopLogprobs },
        .{ .json = "{\"top_logprobs\": 5, \"logprobs\": false}", .err = error.TopLogprobsRequiresLogprobs },
        .{ .json = "{\"parallel_tool_calls\": \"no\"}", .err = error.InvalidParallelToolCalls },
    };
    for (bad_cases) |bc| {
        var bp = try std.json.parseFromSlice(std.json.Value, alloc, bc.json, .{});
        defer bp.deinit();
        try std.testing.expectError(bc.err, parseSamplingControlsV2(bp.value.object, VOCAB_SIZE, .chat_completions));
    }
}

test "4. OpenAI logprobs + top_logprobs (0..20) JSON serializer from 168 B/token GPU packets" {
    const alloc = std.testing.allocator;
    // Include ASCII, valid multi-byte UTF-8 ("café"), and an incomplete raw byte sequence (0xF0, 0x9F)!
    const raw_partial = [_]u8{ 0xF0, 0x9F };
    const vocab_slices = [_][]const u8{
        "Hello",
        "Hi",
        "caf\xC3\xA9",
        &raw_partial,
        "\"quote\"\n",
    };
    const resolver = TokenBytesResolver{ .slice_table = &vocab_slices };

    var pkt0 = std.mem.zeroes(GlimmerTopLogprobsResult);
    pkt0.chosen_token_id = 0;
    pkt0.chosen_logprob = -0.051293;
    @memset(&pkt0.top_token_ids, -1);
    pkt0.top_token_ids[0] = 0;
    pkt0.top_logprobs[0] = -0.051293;
    pkt0.top_token_ids[1] = 1;
    pkt0.top_logprobs[1] = -3.125000;
    pkt0.top_token_ids[2] = 2;
    pkt0.top_logprobs[2] = -4.500000;

    var pkt1 = std.mem.zeroes(GlimmerTopLogprobsResult);
    pkt1.chosen_token_id = 3; // raw partial UTF-8 bytes!
    pkt1.chosen_logprob = -1.250000;
    @memset(&pkt1.top_token_ids, -1);
    pkt1.top_token_ids[0] = 4; // JSON-escaped token
    pkt1.top_logprobs[0] = -0.250000;
    pkt1.top_token_ids[1] = 3;
    pkt1.top_logprobs[1] = -1.250000;

    const pkts = [_]GlimmerTopLogprobsResult{ pkt0, pkt1 };

    // Test top_logprobs = 3
    var buf = std.ArrayListUnmanaged(u8){};
    defer buf.deinit(alloc);
    try writeChatCompletionLogprobsJson(buf.writer(alloc), &pkts, 3, resolver);

    var p = try std.json.parseFromSlice(std.json.Value, alloc, buf.items, .{});
    defer p.deinit();
    const content = p.value.object.get("content").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), content.len);
    try std.testing.expectEqualStrings("Hello", content[0].object.get("token").?.string);
    try std.testing.expectEqual(@as(usize, 5), content[0].object.get("bytes").?.array.items.len);
    try std.testing.expectEqual(@as(usize, 3), content[0].object.get("top_logprobs").?.array.items.len);
    // Raw partial UTF-8 preserves exact raw bytes [240, 159] while emitting valid UTF-8 replacement chars!
    const bytes1 = content[1].object.get("bytes").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), bytes1.len);
    try std.testing.expectEqual(@as(i64, 0xF0), bytes1[0].integer);
    try std.testing.expectEqual(@as(i64, 0x9F), bytes1[1].integer);

    // Test top_logprobs = 0 -> empty top_logprobs array!
    buf.clearRetainingCapacity();
    try writeChatCompletionLogprobsJson(buf.writer(alloc), &pkts, 0, resolver);
    var p0 = try std.json.parseFromSlice(std.json.Value, alloc, buf.items, .{});
    defer p0.deinit();
    try std.testing.expectEqual(@as(usize, 0), p0.value.object.get("content").?.array.items[0].object.get("top_logprobs").?.array.items.len);
}

test "5. POST /v1/responses + previous_response_id RadixCoW resume + SSE stream + WarpPDA bridge" {
    const alloc = std.testing.allocator;

    // 5A. Record turn-1 response handle in ResponseChainStore (RadixCoW handle!)
    var store = ResponseChainStore.init(alloc, 4);
    defer store.deinit();

    var id_buf: [40]u8 = undefined;
    const resp1_id = ResponseChainStore.generateResponseId(&id_buf);
    try std.testing.expectEqual(@as(usize, 37), resp1_id.len);
    try std.testing.expect(std.mem.startsWith(u8, resp1_id, "resp_"));
    const pfx_hash = [16]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    const tier_hash = [_]u8{0xAA} ** 32;
    try store.record(
        resp1_id,
        "Muse-Glimmer-1.5-30B-NVFP4",
        42, // radix.NodeId
        pfx_hash,
        tier_hash,
        128,
        96,
        32,
        1766160000,
        "You are a concise compiler assistant.",
    );

    // 5B. Parse turn-2 POST /v1/responses referencing previous_response_id + json_schema + reasoning.effort + logprobs!
    var req_body = std.ArrayListUnmanaged(u8){};
    defer req_body.deinit(alloc);
    try req_body.writer(alloc).print(
        \\{{
        \\  "model": "Muse-Glimmer-1.5-30B-NVFP4",
        \\  "previous_response_id": "{s}",
        \\  "instructions": "Return strict JSON verdict.",
        \\  "input": [
        \\    {{"role": "user", "content": [{{"type": "input_text", "text": "Audit this patch"}}]}}
        \\  ],
        \\  "text": {{
        \\    "format": {{
        \\      "type": "json_schema",
        \\      "name": "audit_result",
        \\      "strict": true,
        \\      "schema": {{
        \\        "type": "object",
        \\        "required": ["ok", "score"],
        \\        "properties": {{
        \\          "ok": {{"type": "boolean"}},
        \\          "score": {{"type": "integer"}}
        \\        }}
        \\      }}
        \\    }}
        \\  }},
        \\  "reasoning": {{"effort": "high", "summary": "concise"}},
        \\  "parallel_tool_calls": false,
        \\  "presence_penalty": 0.25,
        \\  "frequency_penalty": 0.1,
        \\  "logit_bias": {{"100": -50}},
        \\  "include": ["message.output_text.logprobs"],
        \\  "top_logprobs": 2,
        \\  "max_output_tokens": 256,
        \\  "stream": true
        \\}}
    , .{resp1_id});

    var req = try parseResponsesRequest(alloc, req_body.items, VOCAB_SIZE, &store);
    defer req.deinit();

    try std.testing.expect(req.radix_resume != null);
    try std.testing.expectEqual(@as(radix.NodeId, 42), req.radix_resume.?.radix_node_id);
    try std.testing.expectEqualSlices(u8, &pfx_hash, &req.radix_resume.?.radix_prefix_hash);
    try std.testing.expectEqual(@as(u32, 160), req.radix_resume.?.prior_total_tokens);
    try std.testing.expectEqual(ReasoningEffortV2.high, req.reasoning_effort);
    try std.testing.expect(req.reasoning_effort.enablesThinking());
    try std.testing.expectEqual(TextFormatKind.json_schema, req.text_format.kind);
    try std.testing.expect(req.text_format.schema_json != null);
    try std.testing.expect(!req.sampling.parallel_tool_calls);
    try std.testing.expect(req.sampling.logprobs);
    try std.testing.expectEqual(@as(u8, 2), req.sampling.top_logprobs);

    // Unknown previous_response_id MUST fail cleanly with PreviousResponseNotFound!
    try std.testing.expectError(
        error.PreviousResponseNotFound,
        parseResponsesRequest(alloc, "{\"input\":\"hi\",\"previous_response_id\":\"resp_missing\"}", VOCAB_SIZE, &store),
    );

    // 5C. Stream full OpenAI Responses SSE sequence (output_text.delta + function_call_arguments.delta + completed)
    // and verify EVERY SSE `data:` frame is valid JSON with strictly monotonic `sequence_number`!
    const slices = [_][]const u8{ "{\"ok\":true,", "\"score\":99}" };
    const resolver = TokenBytesResolver{ .slice_table = &slices };
    var pkt = std.mem.zeroes(GlimmerTopLogprobsResult);
    pkt.chosen_token_id = 0;
    pkt.chosen_logprob = -0.01;
    @memset(&pkt.top_token_ids, -1);
    pkt.top_token_ids[0] = 0;
    pkt.top_logprobs[0] = -0.01;
    pkt.top_token_ids[1] = 1;
    pkt.top_logprobs[1] = -4.60;

    var sse_buf = std.ArrayListUnmanaged(u8){};
    defer sse_buf.deinit(alloc);
    var sse = ResponsesSseWriter(@TypeOf(sse_buf.writer(alloc))).init(sse_buf.writer(alloc));

    const fcs = [_]ResponsesFunctionCallOut{
        .{ .item_id = "fc_0", .call_id = "call_1", .name = "edit_file", .arguments = "{\"path\":\"a.zig\"}" },
        .{ .item_id = "fc_1", .call_id = "call_2", .name = "read_file", .arguments = "{\"path\":\"b.zig\"}" },
    };
    const meta = ResponsesObjectMeta{
        .response_id = "resp_00000002feedface",
        .created_at = 1766160005,
        .model = "Muse-Glimmer-1.5-30B-NVFP4",
        .instructions = req.instructions,
        .previous_response_id = req.previous_response_id,
        .max_output_tokens = req.max_output_tokens,
        .parallel_tool_calls = req.sampling.parallel_tool_calls,
        .reasoning_effort = req.reasoning_effort,
        .text_format_kind = req.text_format.kind,
        .reasoning_text = "Checked invariants cleanly.",
        .output_text = "{\"ok\":true,\"score\":99}",
        .logprobs_packets = &.{pkt},
        .top_logprobs_k = 2,
        .resolver = resolver,
        .function_calls = &fcs,
        .usage = .{ .input_tokens = 180, .cached_tokens = 160, .output_tokens = 24, .reasoning_tokens = 8 },
    };

    try sse.writeResponseCreated(meta);
    try sse.writeResponseInProgress(meta);
    try sse.writeOutputMessageItemAdded(0, "msg_0");
    try sse.writeContentPartAdded("msg_0", 0, 0);
    try sse.writeOutputTextDelta("msg_0", 0, 0, "{\"ok\":true,", &pkt, 2, resolver);
    try sse.writeOutputTextDelta("msg_0", 0, 0, "\"score\":99}", null, 0, null);
    try sse.writeOutputTextDone("msg_0", 0, 0, "{\"ok\":true,\"score\":99}");
    try sse.writeOutputFunctionCallAdded(1, "fc_0", "call_1", "edit_file");
    try sse.writeFunctionCallArgumentsDelta("fc_0", 1, "{\"path\":");
    try sse.writeFunctionCallArgumentsDelta("fc_0", 1, "\"a.zig\"}");
    try sse.writeFunctionCallArgumentsDone("fc_0", 1, "{\"path\":\"a.zig\"}");
    try sse.writeResponseCompleted(meta);

    // Parse & verify EVERY SSE frame in sse_buf!
    var frame_it = std.mem.splitSequence(u8, sse_buf.items, "\n\n");
    var expected_seq: i64 = 0;
    var saw_text_delta = false;
    var saw_fc_delta = false;
    var saw_completed = false;
    while (frame_it.next()) |frame| {
        if (frame.len == 0) continue;
        const data_pos = std.mem.indexOf(u8, frame, "data: ") orelse return error.TestUnexpectedResult;
        const json_slice = frame[data_pos + 6 ..];
        var fp = try std.json.parseFromSlice(std.json.Value, alloc, json_slice, .{});
        defer fp.deinit();
        const fo = fp.value.object;
        try std.testing.expectEqual(expected_seq, fo.get("sequence_number").?.integer);
        expected_seq += 1;
        const ev_type = fo.get("type").?.string;
        if (std.mem.eql(u8, ev_type, "response.output_text.delta")) saw_text_delta = true;
        if (std.mem.eql(u8, ev_type, "response.function_call_arguments.delta")) saw_fc_delta = true;
        if (std.mem.eql(u8, ev_type, "response.completed")) {
            saw_completed = true;
            const r_obj = fo.get("response").?.object;
            try std.testing.expectEqualStrings("completed", r_obj.get("status").?.string);
            // Because parallel_tool_calls == false, output MUST contain only 1 function_call (fc_0), NOT fc_1!
            var fc_count: usize = 0;
            for (r_obj.get("output").?.array.items) |oi| {
                if (std.mem.eql(u8, oi.object.get("type").?.string, "function_call")) fc_count += 1;
            }
            try std.testing.expectEqual(@as(usize, 1), fc_count);
            try std.testing.expectEqual(@as(i64, 160), r_obj.get("usage").?.object.get("input_tokens_details").?.object.get("cached_tokens").?.integer);
        }
    }
    try std.testing.expectEqual(@as(i64, 12), expected_seq);
    try std.testing.expect(saw_text_delta);
    try std.testing.expect(saw_fc_delta);
    try std.testing.expect(saw_completed);
}

test "6. End-to-end bridge: POST /v1/responses text.format json_schema -> WarpPDA + real 202K top_logprobs=20" {
    const alloc = std.testing.allocator;
    const real_tok_path = std.posix.getenv("NEUTR_GLIMMER_TOKENIZER") orelse return;

    var pre = try pda_mod.VocabPreclassifier.initFromTokenizerJson(alloc, real_tok_path);
    defer pre.deinit();

    const body =
        \\{
        \\  "model": "Muse-Glimmer-1.5-30B-NVFP4",
        \\  "input": "Classify sentiment",
        \\  "text": {
        \\    "format": {
        \\      "type": "json_schema",
        \\      "name": "sentiment",
        \\      "strict": true,
        \\      "schema": {
        \\        "type": "object",
        \\        "required": ["label", "confidence"],
        \\        "properties": {
        \\          "label": {"type": "string", "enum": ["positive", "negative"]},
        \\          "confidence": {"type": "number"}
        \\        }
        \\      }
        \\    }
        \\  },
        \\  "top_logprobs": 20,
        \\  "reasoning": {"effort": "low"}
        \\}
    ;

    var req = try parseResponsesRequest(alloc, body, VOCAB_SIZE, null);
    defer req.deinit();

    // Compile Responses `text.format` schema directly into WarpPdaTable!
    var compiled = try pda_mod.compileJsonSchemaToWarpPda(alloc, &pre, req.text_format.schema_json.?);
    defer compiled.deinit();

    const stoch = [_]i32{
        pre.findDecoded("positive").?,
        pre.findDecoded("0").?,
        pre.findDecoded(".").?,
        pre.findDecoded("9").?,
        pre.findDecoded("5").?,
        pre.findDecoded("}").?,
    };
    const sp = pda_mod.forcedSpliceCpu(compiled.table, compiled.token_trans_cls, compiled.initCursor(), &stoch, pda_mod.MAX_SPLICE_M);
    const decoded = try pre.decodeTokens(alloc, sp.tokens[0..@intCast(sp.total_m)]);
    defer alloc.free(decoded);
    try std.testing.expectEqualStrings("{\"label\":\"positive\",\"confidence\":0.95}", decoded);
    try std.testing.expectEqual(@as(i32, 1), sp.reached_accept);

    // Serialize a real 20-entry top_logprobs 168 B/token GPU packet using real 202,048-vocab token IDs!
    var pkt = std.mem.zeroes(GlimmerTopLogprobsResult);
    const pos_id = pre.findDecoded("positive").?;
    pkt.chosen_token_id = pos_id;
    pkt.chosen_logprob = -0.042;
    for (0..MAX_TOP_LOGPROBS) |k| {
        pkt.top_token_ids[k] = @intCast(1000 + k);
        pkt.top_logprobs[k] = -0.05 - 0.25 * @as(f32, @floatFromInt(k));
    }
    pkt.top_token_ids[0] = pos_id;
    pkt.top_logprobs[0] = -0.042;

    var lp_buf = std.ArrayListUnmanaged(u8){};
    defer lp_buf.deinit(alloc);
    try writeResponsesOutputTextLogprobsJson(
        lp_buf.writer(alloc),
        &.{pkt},
        req.sampling.top_logprobs,
        .{ .preclassifier = &pre },
    );
    var parsed_lp = try std.json.parseFromSlice(std.json.Value, alloc, lp_buf.items, .{});
    defer parsed_lp.deinit();
    const entry0 = parsed_lp.value.array.items[0].object;
    try std.testing.expectEqualStrings("positive", entry0.get("token").?.string);
    try std.testing.expectEqual(@as(usize, 20), entry0.get("top_logprobs").?.array.items.len);
}

test "7. Regression: max_output_tokens DoS, ChainStore UAF/model-check/CSPRNG, usage overflow, tool-loop input, SSE done & cache key stability" {
    const alloc = std.testing.allocator;

    // 7A. max_output_tokens > maxInt(u32) returns InvalidSamplingParam (no @intCast panic!)
    try std.testing.expectError(
        error.InvalidSamplingParam,
        parseResponsesRequest(alloc, "{\"input\":\"x\",\"max_output_tokens\":4294967296}", VOCAB_SIZE, null),
    );
    try std.testing.expectError(
        error.InvalidSamplingParam,
        parseResponsesRequest(alloc, "{\"input\":\"x\",\"max_output_tokens\":99999999999}", VOCAB_SIZE, null),
    );

    // 7B. ResponseChainStore owned RadixResumeInfo survives eviction + delete (0 UAF!) & enforces model match!
    {
        var store = ResponseChainStore.init(alloc, 1);
        defer store.deinit();

        var b1: [40]u8 = undefined;
        var b2: [40]u8 = undefined;
        const id1 = ResponseChainStore.generateResponseId(&b1);
        const id2 = ResponseChainStore.generateResponseId(&b2);
        try std.testing.expectEqual(@as(usize, 37), id1.len);
        try std.testing.expect(!std.mem.eql(u8, id1, id2));

        const pfx = [_]u8{1} ** 16;
        const tier = [_]u8{2} ** 32;
        try store.record(id1, "model-a", 10, pfx, tier, std.math.maxInt(u32), 0, 50, 1000, "secret prompt");

        // Model mismatch MUST fail cleanly!
        var bad_body = std.ArrayListUnmanaged(u8){};
        defer bad_body.deinit(alloc);
        try bad_body.writer(alloc).print("{{\"model\":\"model-b\",\"previous_response_id\":\"{s}\",\"input\":\"hi\"}}", .{id1});
        try std.testing.expectError(
            error.PreviousResponseModelMismatch,
            parseResponsesRequest(alloc, bad_body.items, VOCAB_SIZE, &store),
        );

        // Matching model succeeds and owns its slices even after eviction & deletion!
        var good_body = std.ArrayListUnmanaged(u8){};
        defer good_body.deinit(alloc);
        try good_body.writer(alloc).print("{{\"model\":\"model-a\",\"previous_response_id\":\"{s}\",\"input\":\"hi\"}}", .{id1});
        var req = try parseResponsesRequest(alloc, good_body.items, VOCAB_SIZE, &store);
        defer req.deinit();

        // Evict id1 via capacity=1 insert of id2 AND delete id2!
        try store.record(id2, "model-a", 11, pfx, tier, 10, 0, 5, 1001, "other");
        try std.testing.expect(store.delete(id2));

        // req.radix_resume MUST still be 100% valid (owned copies, no UAF!)
        try std.testing.expectEqualStrings(id1, req.radix_resume.?.previous_response_id);
        try std.testing.expectEqualStrings("secret prompt", req.radix_resume.?.inherited_instructions.?);
        try std.testing.expectEqual(std.math.maxInt(u32), req.radix_resume.?.prior_total_tokens);
    }

    // 7C. Usage overflow in writeResponsesJson does not panic!
    {
        var jbuf = std.ArrayListUnmanaged(u8){};
        defer jbuf.deinit(alloc);
        try writeResponsesJson(jbuf.writer(alloc), .{
            .response_id = "resp_overflow_test",
            .created_at = 1,
            .model = "m",
            .usage = .{ .input_tokens = std.math.maxInt(u32), .output_tokens = 10 },
        });
        var p = try std.json.parseFromSlice(std.json.Value, alloc, jbuf.items, .{});
        defer p.deinit();
        try std.testing.expectEqual(@as(i64, @as(i64, std.math.maxInt(u32)) + 10), p.value.object.get("usage").?.object.get("total_tokens").?.integer);
    }

    // 7D. Stateless tool-loop inputs (reasoning + function_call + function_call_output + message) accepted!
    {
        const tool_loop_body =
            \\{
            \\  "model": "Muse-Glimmer-1.5-30B-NVFP4",
            \\  "input": [
            \\    {"role": "user", "content": "Check a.zig"},
            \\    {"type": "reasoning", "id": "rs_0", "summary": [{"type": "summary_text", "text": "Need to read file"}]},
            \\    {"type": "function_call", "call_id": "call_1", "name": "read_file", "arguments": "{\"path\":\"a.zig\"}"},
            \\    {"type": "function_call_output", "call_id": "call_1", "output": "fn main() void {}"}
            \\  ]
            \\}
        ;
        var req = try parseResponsesRequest(alloc, tool_loop_body, VOCAB_SIZE, null);
        defer req.deinit();
        try std.testing.expectEqual(@as(usize, 4), req.input_items.len);
        try std.testing.expectEqual(ResponsesInputItemType.message, req.input_items[0].item_type);
        try std.testing.expectEqual(ResponsesInputItemType.reasoning, req.input_items[1].item_type);
        try std.testing.expectEqualStrings("Need to read file", req.input_items[1].text);
        try std.testing.expectEqual(ResponsesInputItemType.function_call, req.input_items[2].item_type);
        try std.testing.expectEqualStrings("read_file", req.input_items[2].name.?);
        try std.testing.expectEqualStrings("call_1", req.input_items[2].call_id.?);
        try std.testing.expectEqual(ResponsesInputItemType.function_call_output, req.input_items[3].item_type);
    }

    // 7E. SSE created/in_progress clear reasoning_text AND content_part.done / output_item.done are valid JSON!
    {
        var sse_buf = std.ArrayListUnmanaged(u8){};
        defer sse_buf.deinit(alloc);
        var sse = ResponsesSseWriter(@TypeOf(sse_buf.writer(alloc))).init(sse_buf.writer(alloc));
        const meta = ResponsesObjectMeta{
            .response_id = "resp_sse_done",
            .created_at = 1766160000,
            .model = "Muse-Glimmer-1.5-30B-NVFP4",
            .reasoning_text = "Should NOT leak in created/in_progress!",
            .output_text = "hello",
            .usage = .{ .input_tokens = 10, .output_tokens = 5 },
        };
        try sse.writeResponseCreated(meta);
        try sse.writeResponseInProgress(meta);
        try sse.writeOutputMessageItemAdded(0, "msg_0");
        try sse.writeContentPartAdded("msg_0", 0, 0);
        try sse.writeOutputTextDone("msg_0", 0, 0, "hello");
        try sse.writeContentPartDone("msg_0", 0, 0, "hello");
        try sse.writeOutputMessageItemDone(0, "msg_0", "hello");
        try sse.writeOutputFunctionCallAdded(1, "fc_0", "call_1", "ping");
        try sse.writeOutputFunctionCallDone(1, "fc_0", "call_1", "ping", "{}");
        try sse.writeResponseCompleted(meta);

        var frame_it = std.mem.splitSequence(u8, sse_buf.items, "\n\n");
        var saw_cp_done = false;
        var saw_msg_done = false;
        var saw_fc_done = false;
        var seq: i64 = 0;
        while (frame_it.next()) |frame| {
            if (frame.len == 0) continue;
            const dpos = std.mem.indexOf(u8, frame, "data: ").?;
            var fp = try std.json.parseFromSlice(std.json.Value, alloc, frame[dpos + 6 ..], .{});
            defer fp.deinit();
            const fo = fp.value.object;
            try std.testing.expectEqual(seq, fo.get("sequence_number").?.integer);
            seq += 1;
            const et = fo.get("type").?.string;
            if (std.mem.eql(u8, et, "response.created") or std.mem.eql(u8, et, "response.in_progress")) {
                // MUST NOT leak reasoning_text before generation!
                try std.testing.expectEqual(@as(usize, 0), fo.get("response").?.object.get("output").?.array.items.len);
            } else if (std.mem.eql(u8, et, "response.content_part.done")) {
                saw_cp_done = true;
            } else if (std.mem.eql(u8, et, "response.output_item.done")) {
                const itype = fo.get("item").?.object.get("type").?.string;
                if (std.mem.eql(u8, itype, "message")) saw_msg_done = true;
                if (std.mem.eql(u8, itype, "function_call")) saw_fc_done = true;
            }
        }
        try std.testing.expect(saw_cp_done and saw_msg_done and saw_fc_done);
    }

    // 7F. Stable json_schema cache key ignores `name` and `description` wrapper metadata!
    {
        const b_a =
            \\{"input":"hi","text":{"format":{"type":"json_schema","name":"schema_a","description":"first","schema":{"type":"object","required":["x"],"properties":{"x":{"type":"integer"}}}}}}
        ;
        const b_b =
            \\{"input":"hi","text":{"format":{"type":"json_schema","name":"schema_b","description":"second","schema":{"type":"object","required":["x"],"properties":{"x":{"type":"integer"}}}}}}
        ;
        var ra = try parseResponsesRequest(alloc, b_a, VOCAB_SIZE, null);
        defer ra.deinit();
        var rb = try parseResponsesRequest(alloc, b_b, VOCAB_SIZE, null);
        defer rb.deinit();
        try std.testing.expectEqualStrings(ra.text_format.schema_json.?, rb.text_format.schema_json.?);
    }

    // 7G. Deeply nested JSON DoS rejected + FailingAllocator OOM leaks 0 bytes!
    {
        var deep = std.ArrayListUnmanaged(u8){};
        defer deep.deinit(alloc);
        for (0..80) |_| try deep.append(alloc, '[');
        for (0..80) |_| try deep.append(alloc, ']');
        try std.testing.expectError(error.InvalidJson, parseResponsesRequest(alloc, deep.items, VOCAB_SIZE, null));

        const oom_body =
            \\{"model":"m","input":[{"type":"function_call_output","call_id":"c1","output":"ok"},{"role":"user","content":"hi"}]}
        ;
        var fidx: usize = 0;
        while (fidx < 40) : (fidx += 1) {
            var fa = std.testing.FailingAllocator.init(alloc, .{ .fail_index = fidx });
            if (parseResponsesRequest(fa.allocator(), oom_body, VOCAB_SIZE, null)) |*ok_r| {
                var r = ok_r.*;
                r.deinit();
                break;
            } else |_| {}
        }
    }
}

test "8. Regression: Multi-threaded ResponseChainStore concurrent record/lookup/delete stress (0 UAF, 0 leaks)" {
    const alloc = std.testing.allocator;
    var store = ResponseChainStore.init(alloc, 2);
    defer store.deinit();

    const ids = [_][]const u8{
        "resp_11111111111111111111111111111111",
        "resp_22222222222222222222222222222222",
        "resp_33333333333333333333333333333333",
        "resp_44444444444444444444444444444444",
    };

    const WorkerCtx = struct {
        store: *ResponseChainStore,
        alloc: std.mem.Allocator,
        ids: []const []const u8,
        tid: usize,
    };
    const workerFn = struct {
        fn run(ctx: WorkerCtx) void {
            const pfx = [_]u8{7} ** 16;
            const tier = [_]u8{9} ** 32;
            var i: usize = 0;
            while (i < 50) : (i += 1) {
                const id = ctx.ids[(ctx.tid + i) % ctx.ids.len];
                ctx.store.record(id, "Muse-Glimmer", @intCast(i), pfx, tier, 100, 50, 20, 1000, "inst") catch unreachable;
                if (ctx.store.lookup(ctx.alloc, id) catch unreachable) |*info_val| {
                    var info = info_val.*;
                    std.debug.assert(std.mem.eql(u8, info.previous_response_id, id));
                    std.debug.assert(std.mem.eql(u8, info.inherited_instructions.?, "inst"));
                    info.deinit(ctx.alloc);
                }
                if (i % 7 == 0) {
                    _ = ctx.store.delete(id);
                }
            }
        }
    }.run;

    var threads: [4]std.Thread = undefined;
    for (0..4) |t| {
        threads[t] = try std.Thread.spawn(.{}, workerFn, .{WorkerCtx{
            .store = &store,
            .alloc = alloc,
            .ids = &ids,
            .tid = t,
        }});
    }
    for (threads) |th| th.join();
    try std.testing.expect(store.map.count() <= 2);
}

test "9. Audit P1-5, P1-6, P2-3, P2-4: alias-aware previous_response_id, tool_choice requires tools, UTF-8 404 escaping & incomplete/failed SSE" {
    const alloc = std.testing.allocator;
    const served = [_][]const u8{
        "muse-glimmer-1.5-30b-neutr",
        "meta-models/muse-glimmer-1.5",
    };

    // P2-4: Non-ASCII UTF-8 model ID preserved and validly JSON-escaped in 404!
    {
        var out = std.ArrayListUnmanaged(u8){};
        defer out.deinit(alloc);
        const st = try writeSingleModelHttpJson(out.writer(alloc), &served, "модель-\"日本語\"", 1766160000, .{});
        try std.testing.expectEqual(@as(u16, 404), st);
        var p = try std.json.parseFromSlice(std.json.Value, alloc, out.items, .{});
        defer p.deinit();
        const msg = p.value.object.get("error").?.object.get("message").?.string;
        try std.testing.expect(std.mem.indexOf(u8, msg, "модель-\"日本語\"") != null);
    }

    // P1-5: Chained previous_response_id matches across served-model aliases, rejects unrelated models!
    {
        var store = ResponseChainStore.init(alloc, 4);
        defer store.deinit();
        try store.record("resp_alias_t1", "muse-glimmer-1.5-30b-neutr", 1, .{0} ** 16, .{0} ** 32, 10, 0, 5, 1000, "sys");

        var ok_req = try parseResponsesRequestEx(
            alloc,
            "{\"model\":\"meta-models/muse-glimmer-1.5\",\"previous_response_id\":\"resp_alias_t1\",\"input\":\"next\"}",
            VOCAB_SIZE,
            &store,
            &served,
        );
        defer ok_req.deinit();
        try std.testing.expect(ok_req.radix_resume != null);

        try std.testing.expectError(
            error.PreviousResponseModelMismatch,
            parseResponsesRequestEx(
                alloc,
                "{\"model\":\"completely-different-model\",\"previous_response_id\":\"resp_alias_t1\",\"input\":\"next\"}",
                VOCAB_SIZE,
                &store,
                &served,
            ),
        );
    }

    // P2-3: Forced tool_choice (`required` or named) rejected when `tools` is absent!
    try std.testing.expectError(
        error.InvalidToolChoice,
        parseResponsesRequest(alloc, "{\"input\":\"hi\",\"tool_choice\":\"required\"}", VOCAB_SIZE, null),
    );
    try std.testing.expectError(
        error.InvalidToolChoice,
        parseResponsesRequest(alloc, "{\"input\":\"hi\",\"tool_choice\":{\"type\":\"function\",\"name\":\"foo\"}}", VOCAB_SIZE, null),
    );

    // P1-6: incomplete_details + response.incomplete + response.failed SSE events
    {
        var out = std.ArrayListUnmanaged(u8){};
        defer out.deinit(alloc);
        var sse = ResponsesSseWriter(@TypeOf(out.writer(alloc))).init(out.writer(alloc));
        const meta = ResponsesObjectMeta{
            .response_id = "resp_inc",
            .created_at = 1766160000,
            .model = "muse-glimmer-1.5-30b-neutr",
            .output_text = "partial",
        };
        try sse.writeResponseIncomplete(meta);
        try sse.writeResponseFailed(meta, "Backend decode error");
        try std.testing.expect(std.mem.indexOf(u8, out.items, "event: response.incomplete\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, out.items, "\"incomplete_details\":{\"reason\":\"max_output_tokens\"}") != null);
        try std.testing.expect(std.mem.indexOf(u8, out.items, "event: response.failed\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, out.items, "\"message\":\"Backend decode error\"") != null);
    }
}

test "temperature_schedule: cosine/linear math, thinking channel switching, and strict parsing" {
    const alloc = std.testing.allocator;

    // 1. Cosine schedule with default channel=.thinking
    const cos_sched = TemperatureSchedule{
        .start = 1.15,
        .end = 0.15,
        .tokens = 128,
        .mode = .cosine,
        .channel = .thinking,
    };
    try std.testing.expectEqual(@as(f32, 1.15), evalTemperatureSchedule(cos_sched, 0, true));
    try std.testing.expectApproxEqAbs(@as(f32, 0.65), evalTemperatureSchedule(cos_sched, 64, true), 1e-6);
    const cos_q1: f32 = @floatCast(0.15 + 0.5 * (1.15 - 0.15) * (1.0 + @cos(std.math.pi * 0.25)));
    try std.testing.expectApproxEqAbs(cos_q1, evalTemperatureSchedule(cos_sched, 32, true), 1e-6);
    const cos_q3: f32 = @floatCast(0.15 + 0.5 * (1.15 - 0.15) * (1.0 + @cos(std.math.pi * 0.75)));
    try std.testing.expectApproxEqAbs(cos_q3, evalTemperatureSchedule(cos_sched, 96, true), 1e-6);
    try std.testing.expectEqual(@as(f32, 0.15), evalTemperatureSchedule(cos_sched, 128, true));
    try std.testing.expectEqual(@as(f32, 0.15), evalTemperatureSchedule(cos_sched, 512, true));

    // When channel=.thinking and outside thinking (e.g. to=user transition), always return `end`!
    try std.testing.expectEqual(@as(f32, 0.15), evalTemperatureSchedule(cos_sched, 0, false));
    try std.testing.expectEqual(@as(f32, 0.15), evalTemperatureSchedule(cos_sched, 32, false));
    try std.testing.expectEqual(@as(f32, 0.15), evalTemperatureSchedule(cos_sched, 64, false));

    // 2. Linear schedule with channel=.all
    const lin_sched = TemperatureSchedule{
        .start = 1.15,
        .end = 0.15,
        .tokens = 100,
        .mode = .linear,
        .channel = .all,
    };
    try std.testing.expectEqual(@as(f32, 1.15), evalTemperatureSchedule(lin_sched, 0, false));
    try std.testing.expectApproxEqAbs(@as(f32, 0.90), evalTemperatureSchedule(lin_sched, 25, false), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.65), evalTemperatureSchedule(lin_sched, 50, false), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.40), evalTemperatureSchedule(lin_sched, 75, true), 1e-6);
    try std.testing.expectEqual(@as(f32, 0.15), evalTemperatureSchedule(lin_sched, 100, true));
    try std.testing.expectEqual(@as(f32, 0.15), evalTemperatureSchedule(lin_sched, 250, false));

    // 3. Zero-end & warming schedules
    const zero_end = TemperatureSchedule{ .start = 0.8, .end = 0.0, .tokens = 4, .mode = .linear, .channel = .all };
    try std.testing.expectEqual(@as(f32, 0.8), evalTemperatureSchedule(zero_end, 0, false));
    try std.testing.expectApproxEqAbs(@as(f32, 0.4), evalTemperatureSchedule(zero_end, 2, false), 1e-6);
    try std.testing.expectEqual(@as(f32, 0.0), evalTemperatureSchedule(zero_end, 4, false));

    const warm_sched = TemperatureSchedule{ .start = 0.2, .end = 1.0, .tokens = 10, .mode = .cosine, .channel = .all };
    try std.testing.expectEqual(@as(f32, 0.2), evalTemperatureSchedule(warm_sched, 0, false));
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), evalTemperatureSchedule(warm_sched, 5, false), 1e-6);
    try std.testing.expectEqual(@as(f32, 1.0), evalTemperatureSchedule(warm_sched, 10, false));

    // 4. Omitted / null -> null (default OFF)
    {
        var p_omit = try std.json.parseFromSlice(std.json.Value, alloc, "{\"temperature\":0.7}", .{});
        defer p_omit.deinit();
        try std.testing.expect((try parseTemperatureSchedule(p_omit.value.object)) == null);

        var p_null = try std.json.parseFromSlice(std.json.Value, alloc, "{\"temperature_schedule\":null}", .{});
        defer p_null.deinit();
        try std.testing.expect((try parseTemperatureSchedule(p_null.value.object)) == null);
    }

    // 5. Defaults (mode=cosine, channel=thinking) & explicit values
    {
        var p_def = try std.json.parseFromSlice(
            std.json.Value,
            alloc,
            "{\"temperature_schedule\":{\"start\":1.15,\"end\":0.15,\"tokens\":128}}",
            .{},
        );
        defer p_def.deinit();
        const s = (try parseTemperatureSchedule(p_def.value.object)).?;
        try std.testing.expectEqual(@as(f32, 1.15), s.start);
        try std.testing.expectEqual(@as(f32, 0.15), s.end);
        try std.testing.expectEqual(@as(u32, 128), s.tokens);
        try std.testing.expectEqual(TemperatureScheduleMode.cosine, s.mode);
        try std.testing.expectEqual(TemperatureScheduleChannel.thinking, s.channel);

        var p_exp = try std.json.parseFromSlice(
            std.json.Value,
            alloc,
            "{\"temperature_schedule\":{\"start\":1,\"end\":0,\"tokens\":64,\"mode\":\"linear\",\"channel\":\"all\"}}",
            .{},
        );
        defer p_exp.deinit();
        const s2 = (try parseTemperatureSchedule(p_exp.value.object)).?;
        try std.testing.expectEqual(@as(f32, 1.0), s2.start);
        try std.testing.expectEqual(@as(f32, 0.0), s2.end);
        try std.testing.expectEqual(@as(u32, 64), s2.tokens);
        try std.testing.expectEqual(TemperatureScheduleMode.linear, s2.mode);
        try std.testing.expectEqual(TemperatureScheduleChannel.all, s2.channel);
    }

    // 6. Strict fail-closed invalid JSON rejections
    const bad_cases = [_][]const u8{
        "{\"temperature_schedule\":\"cosine\"}",
        "{\"temperature_schedule\":[]}",
        "{\"temperature_schedule\":{\"end\":0.15,\"tokens\":128}}",
        "{\"temperature_schedule\":{\"start\":1.15,\"tokens\":128}}",
        "{\"temperature_schedule\":{\"start\":1.15,\"end\":0.15}}",
        "{\"temperature_schedule\":{\"start\":-0.1,\"end\":0.15,\"tokens\":128}}",
        "{\"temperature_schedule\":{\"start\":1.15,\"end\":-0.01,\"tokens\":128}}",
        "{\"temperature_schedule\":{\"start\":\"NaN\",\"end\":0.15,\"tokens\":128}}",
        "{\"temperature_schedule\":{\"start\":1e400,\"end\":0.15,\"tokens\":128}}",
        "{\"temperature_schedule\":{\"start\":1.15,\"end\":1e40,\"tokens\":128}}",
        "{\"temperature_schedule\":{\"start\":1.15,\"end\":0.15,\"tokens\":0}}",
        "{\"temperature_schedule\":{\"start\":1.15,\"end\":0.15,\"tokens\":-4}}",
        "{\"temperature_schedule\":{\"start\":1.15,\"end\":0.15,\"tokens\":12.5}}",
        "{\"temperature_schedule\":{\"start\":1.15,\"end\":0.15,\"tokens\":\"128\"}}",
        "{\"temperature_schedule\":{\"start\":1.15,\"end\":0.15,\"tokens\":128,\"mode\":\"exp\"}}",
        "{\"temperature_schedule\":{\"start\":1.15,\"end\":0.15,\"tokens\":128,\"mode\":1}}",
        "{\"temperature_schedule\":{\"start\":1.15,\"end\":0.15,\"tokens\":128,\"channel\":\"user\"}}",
        "{\"temperature_schedule\":{\"start\":1.15,\"end\":0.15,\"tokens\":128,\"channel\":true}}",
    };
    for (bad_cases) |bad_json| {
        var p_bad = try std.json.parseFromSlice(std.json.Value, alloc, bad_json, .{});
        defer p_bad.deinit();
        try std.testing.expectError(error.InvalidTemperatureSchedule, parseTemperatureSchedule(p_bad.value.object));
    }

    // 7. Synthetic IEEE-754 NaN / +Inf / -Inf values inside parsed object map
    {
        const bad_floats = [_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) };
        for (bad_floats) |bf| {
            var inner = std.json.ObjectMap.init(alloc);
            defer inner.deinit();
            try inner.put("start", .{ .float = bf });
            try inner.put("end", .{ .float = 0.15 });
            try inner.put("tokens", .{ .integer = 128 });
            var outer = std.json.ObjectMap.init(alloc);
            defer outer.deinit();
            try outer.put("temperature_schedule", .{ .object = inner });
            try std.testing.expectError(error.InvalidTemperatureSchedule, parseTemperatureSchedule(outer));
        }
    }

    // 8. /v1/responses request parser integration (omitted, valid, and fail-closed)
    {
        var req_omit = try parseResponsesRequest(alloc, "{\"input\":\"hi\",\"temperature\":0.6}", VOCAB_SIZE, null);
        defer req_omit.deinit();
        try std.testing.expectEqual(@as(f32, 0.6), req_omit.temperature);
        try std.testing.expect(req_omit.temperature_schedule == null);

        var req_ok = try parseResponsesRequest(
            alloc,
            "{\"input\":\"hi\",\"temperature_schedule\":{\"start\":1.15,\"end\":0.15,\"tokens\":128}}",
            VOCAB_SIZE,
            null,
        );
        defer req_ok.deinit();
        const ts = req_ok.temperature_schedule.?;
        try std.testing.expectEqual(@as(f32, 1.15), ts.start);
        try std.testing.expectEqual(@as(f32, 0.15), ts.end);
        try std.testing.expectEqual(@as(u32, 128), ts.tokens);
        try std.testing.expectEqual(TemperatureScheduleMode.cosine, ts.mode);
        try std.testing.expectEqual(TemperatureScheduleChannel.thinking, ts.channel);

        try std.testing.expectError(
            error.InvalidTemperatureSchedule,
            parseResponsesRequest(
                alloc,
                "{\"input\":\"hi\",\"temperature_schedule\":{\"start\":1.15,\"end\":0.15,\"tokens\":0}}",
                VOCAB_SIZE,
                null,
            ),
        );
        try std.testing.expectError(
            error.InvalidTemperatureSchedule,
            parseResponsesRequest(
                alloc,
                "{\"input\":\"hi\",\"temperature_schedule\":{\"start\":-0.5,\"end\":0.15,\"tokens\":16}}",
                VOCAB_SIZE,
                null,
            ),
        );
    }
}

test "PR14: /v1/responses return_token_ids and token-level logprobs opt-in serialization" {
    const alloc = std.testing.allocator;

    // Default omitted -> false and JSON omits prompt_token_ids / output_token_ids / top-level logprobs
    {
        var req = try parseResponsesRequest(alloc, "{\"input\":\"hi\"}", VOCAB_SIZE, null);
        defer req.deinit();
        try std.testing.expect(!req.return_token_ids);

        var buf = std.ArrayList(u8).init(alloc);
        defer buf.deinit();
        try writeResponsesJson(buf.writer(), .{
            .response_id = "resp_test_default",
            .created_at = 1700000000,
            .model = "muse-glimmer-1.5-30b-neutr",
            .output_text = "ok",
            .usage = .{ .input_tokens = 2, .output_tokens = 1 },
        });
        try std.testing.expect(std.mem.indexOf(u8, buf.items, "prompt_token_ids") == null);
        try std.testing.expect(std.mem.indexOf(u8, buf.items, "output_token_ids") == null);
        try std.testing.expect(std.mem.indexOf(u8, buf.items, "\"logprobs\"") == null);
    }

    // return_token_ids: true + invalid type rejection
    {
        var req = try parseResponsesRequest(
            alloc,
            "{\"input\":\"hi\",\"return_token_ids\":true,\"logprobs\":true}",
            VOCAB_SIZE,
            null,
        );
        defer req.deinit();
        try std.testing.expect(req.return_token_ids);
        try std.testing.expect(req.sampling.logprobs);

        try std.testing.expectError(
            error.InvalidSamplingParam,
            parseResponsesRequest(alloc, "{\"input\":\"hi\",\"return_token_ids\":\"yes\"}", VOCAB_SIZE, null),
        );
    }

    // Opt-in serialization emits exact token IDs and honest null for missing/non-finite logprobs
    {
        const ptids = [_]i32{ 200000, 123, 456 };
        const otids = [_]i32{ 789, 1011, 1213 };
        const otlp = [_]?f32{ -0.125, null, std.math.nan(f32) };
        var buf = std.ArrayList(u8).init(alloc);
        defer buf.deinit();
        try writeResponsesJson(buf.writer(), .{
            .response_id = "resp_test_rlvr",
            .created_at = 1700000000,
            .model = "muse-glimmer-1.5-30b-neutr",
            .output_text = "ok",
            .prompt_token_ids = &ptids,
            .output_token_ids = &otids,
            .output_token_logprobs = &otlp,
            .usage = .{ .input_tokens = 3, .output_tokens = 3 },
        });
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, buf.items, .{});
        defer parsed.deinit();
        const o = parsed.value.object;
        try std.testing.expectEqual(@as(usize, 3), o.get("prompt_token_ids").?.array.items.len);
        try std.testing.expectEqual(@as(i64, 200000), o.get("prompt_token_ids").?.array.items[0].integer);
        try std.testing.expectEqual(@as(i64, 1213), o.get("output_token_ids").?.array.items[2].integer);
        const lp_arr = o.get("logprobs").?.array.items;
        try std.testing.expectEqual(@as(usize, 3), lp_arr.len);
        try std.testing.expectApproxEqAbs(@as(f64, -0.125), lp_arr[0].float, 1e-6);
        try std.testing.expect(lp_arr[1] == .null);
        try std.testing.expect(lp_arr[2] == .null);
    }
}

test "responses text.format and extra_body parse regex, lark, gbnf, and guided_choice constraints" {
    const alloc = std.testing.allocator;

    // 1. text.format regex
    {
        var req = try parseResponsesRequest(
            alloc,
            "{\"input\":\"hi\",\"text\":{\"format\":{\"type\":\"regex\",\"pattern\":\"^[A-Z]{3}-[0-9]{2}$\"}}}",
            VOCAB_SIZE,
            null,
        );
        defer req.deinit();
        try std.testing.expectEqual(TextFormatKind.regex, req.text_format.kind);
        try std.testing.expect(req.parsed_grammar == .regex);
        try std.testing.expectEqualStrings("^[A-Z]{3}-[0-9]{2}$", req.parsed_grammar.regex);
    }

    // 2. text.format lark grammar
    {
        var req = try parseResponsesRequest(
            alloc,
            "{\"input\":\"hi\",\"text\":{\"format\":{\"type\":\"grammar\",\"syntax\":\"lark\",\"grammar\":\"start: \\\"yes\\\" | \\\"no\\\"\"}}}",
            VOCAB_SIZE,
            null,
        );
        defer req.deinit();
        try std.testing.expectEqual(TextFormatKind.grammar, req.text_format.kind);
        try std.testing.expect(req.parsed_grammar == .cfg_lark);
    }

    // 3. text.format gbnf grammar
    {
        var req = try parseResponsesRequest(
            alloc,
            "{\"input\":\"hi\",\"text\":{\"format\":{\"type\":\"ebnf\",\"grammar\":\"root ::= \\\"ok\\\"\"}}}",
            VOCAB_SIZE,
            null,
        );
        defer req.deinit();
        try std.testing.expectEqual(TextFormatKind.grammar, req.text_format.kind);
        try std.testing.expect(req.parsed_grammar == .cfg_gbnf);
    }

    // 4. extra_body guided_choice -> regex
    {
        var req = try parseResponsesRequest(
            alloc,
            "{\"input\":\"hi\",\"extra_body\":{\"guided_choice\":[\"alpha\",\"beta\"]}}",
            VOCAB_SIZE,
            null,
        );
        defer req.deinit();
        try std.testing.expectEqual(TextFormatKind.regex, req.text_format.kind);
        try std.testing.expect(req.parsed_grammar == .regex);
        try std.testing.expectEqualStrings("^(?:alpha|beta)$", req.parsed_grammar.regex);
    }

    // 5. Conflicting text.format + guided_regex fails closed
    try std.testing.expectError(
        error.InvalidTextFormat,
        parseResponsesRequest(
            alloc,
            "{\"input\":\"hi\",\"text\":{\"format\":{\"type\":\"json_object\"}},\"extra_body\":{\"guided_regex\":\"[0-9]+\"}}",
            VOCAB_SIZE,
            null,
        ),
    );
}
