// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Spec-compliant Muse Glimmer 1.5 Chat Template Renderer, Reasoning/Tool-Call
// Incremental Stream Parser, and OpenAI/Anthropic Format Helpers.
//
// Matches Meta Superintelligence Labs' `chat_template.jinja` for Muse Glimmer 1.5
// character-for-character, including:
//   - Special token IDs (vocab 200,000 BPE + 2,048 special tokens)
//   - Control-sequence neutralization (`<|` -> `< |`, `<image>` -> `< image>`, `<video>` -> `< video>`)
//   - Header & XML attribute escaping (`&amp;`, `&quot;`, `&#39;`, `&lt;`, `&gt;`)
//   - Python `json.dumps(..., ensure_ascii=False)` spacing for schemas & ATEM JSON values
//   - Tool definitions (loose + namespace + deferred_render_mode) & sorted valid recipients
//   - `Reasoning strength: {8|32|256|512}.` mapping & system prompt rewrite
//   - `<atem:function_calls>` / `<atem:invoke>` / `<atem:parameter>` rendering & inverse parsing
//   - Zero-dropped-byte incremental streaming parser across `to=self`, `to=commentary`,
//     `to=<tool>`, and `to=user` segments with graceful fallback on raw/truncated streams.

const std = @import("std");
const tok_mod = @import("tokenizer.zig");
const glimmer_tok = @import("glimmer_tokenizer_compat.zig");

// =============================================================================
// Muse Glimmer 1.5 Special Token Constants (from tokenizer.json)
// =============================================================================

pub const BOS_ID: i32 = 200000; // <|begin_of_text|>
pub const EOS_ID: i32 = 200001; // <|end_of_text|>
pub const EOM_ID: i32 = 200007; // <|eom|>
pub const EOT_ID: i32 = 200008; // <|eot|>
pub const PAD_ID: i32 = 200018; // <|finetune_right_pad|>
pub const START_ID: i32 = 200022; // <|start|>
pub const MESSAGE_ID: i32 = 200023; // <|message|>
pub const IMAGE_START_ID: i32 = 200080; // <|image_start|>
pub const IMAGE_END_ID: i32 = 200081; // <|image_end|>
pub const VID_START_ID: i32 = 200082; // <|vid_start|>
pub const VID_END_ID: i32 = 200083; // <|vid_end|>
pub const VID_SEP_ID: i32 = 200087; // <|vid_frame_separator|>
pub const IMAGE_ID: i32 = 200090; // <|image|>
pub const VIDEO_ID: i32 = 200091; // <|video|>
pub const PATCH_ID: i32 = 200092; // <|patch|>
pub const DFLASH_MASK_ID: i32 = 201818; // <|reserved_special_token_1818|>

pub const BOS_TOKEN: []const u8 = "<|begin_of_text|>";
pub const EOS_TOKEN: []const u8 = "<|end_of_text|>";
pub const EOM_TOKEN: []const u8 = "<|eom|>";
pub const EOT_TOKEN: []const u8 = "<|eot|>";
pub const PAD_TOKEN: []const u8 = "<|finetune_right_pad|>";
pub const START_TOKEN: []const u8 = "<|start|>";
pub const MESSAGE_TOKEN: []const u8 = "<|message|>";
pub const IMAGE_START_TOKEN: []const u8 = "<|image_start|>";
pub const IMAGE_END_TOKEN: []const u8 = "<|image_end|>";
pub const VID_START_TOKEN: []const u8 = "<|vid_start|>";
pub const VID_END_TOKEN: []const u8 = "<|vid_end|>";
pub const VID_SEP_TOKEN: []const u8 = "<|vid_frame_separator|>";
pub const IMAGE_TOKEN: []const u8 = "<|image|>";
pub const VIDEO_TOKEN: []const u8 = "<|video|>";
pub const PATCH_TOKEN: []const u8 = "<|patch|>";

pub const DEFAULT_CUTOFF_DATE: []const u8 = "2026-02-28";

pub inline fn isStopTokenId(tid: i32) bool {
    return tid == EOS_ID or tid == EOT_ID;
}

pub inline fn isControlTokenId(tid: i32) bool {
    return tid == BOS_ID or
        tid == EOS_ID or
        tid == EOM_ID or
        tid == EOT_ID or
        tid == PAD_ID or
        tid == START_ID or
        tid == MESSAGE_ID;
}

// =============================================================================
// Reasoning Effort & Render Options
// =============================================================================

pub const ReasoningEffort = enum {
    low,
    medium,
    high,
    xhigh,

    pub fn strength(self: ReasoningEffort) u16 {
        return switch (self) {
            .low => 8,
            .medium => 32,
            .high => 256,
            .xhigh => 512,
        };
    }

    pub fn asStr(self: ReasoningEffort) []const u8 {
        return switch (self) {
            .low => "low",
            .medium => "medium",
            .high => "high",
            .xhigh => "xhigh",
        };
    }

    /// Maps official values (`low`, `medium`, `high`, `xhigh`) plus graceful
    /// OpenAI/Anthropic aliases (`none`, `minimal`, `off`, `disabled` -> `low`;
    /// `max` -> `xhigh`).
    pub fn parse(raw: []const u8) error{UnsupportedReasoningEffort}!ReasoningEffort {
        if (std.ascii.eqlIgnoreCase(raw, "low") or
            std.ascii.eqlIgnoreCase(raw, "none") or
            std.ascii.eqlIgnoreCase(raw, "minimal") or
            std.ascii.eqlIgnoreCase(raw, "off") or
            std.ascii.eqlIgnoreCase(raw, "disabled"))
        {
            return .low;
        }
        if (std.ascii.eqlIgnoreCase(raw, "medium")) return .medium;
        if (std.ascii.eqlIgnoreCase(raw, "high")) return .high;
        if (std.ascii.eqlIgnoreCase(raw, "xhigh") or std.ascii.eqlIgnoreCase(raw, "max")) {
            return .xhigh;
        }
        return error.UnsupportedReasoningEffort;
    }
};

pub const ResolvedReasoning = struct {
    enable_thinking: bool,
    effort: ReasoningEffort,
    budget_tokens: ?usize = null,
};

/// Resolve OpenAI / Anthropic / `chat_template_kwargs` reasoning settings.
pub fn resolveReasoningOptions(
    obj: std.json.ObjectMap,
    default_enable_thinking: bool,
    default_effort: ReasoningEffort,
) error{UnsupportedReasoningEffort}!ResolvedReasoning {
    var enable_thinking = default_enable_thinking;
    var effort = default_effort;
    var explicit_enable: ?bool = null;
    var budget_tokens: ?usize = null;

    // Anthropic `thinking: { type: "disabled"|"enabled"|"adaptive", budget_tokens?: int }`
    if (obj.get("thinking")) |tv| {
        if (tv == .object) {
            const to = tv.object;
            const ty = getStringField(to, "type") orelse "";
            if (std.ascii.eqlIgnoreCase(ty, "disabled")) {
                explicit_enable = false;
                effort = .low;
                budget_tokens = null;
            } else if (std.ascii.eqlIgnoreCase(ty, "enabled")) {
                explicit_enable = true;
                if (to.get("budget_tokens")) |bv| {
                    if (bv == .integer) {
                        if (bv.integer > 0) {
                            budget_tokens = @intCast(bv.integer);
                        }
                        if (bv.integer <= 2048) {
                            effort = .low;
                        } else if (bv.integer <= 8192) {
                            effort = .medium;
                        } else if (bv.integer <= 24576) {
                            effort = .high;
                        } else {
                            effort = .xhigh;
                        }
                    }
                }
            } else if (std.ascii.eqlIgnoreCase(ty, "adaptive")) {
                explicit_enable = true;
                if (to.get("budget_tokens")) |bv| {
                    if (bv == .integer and bv.integer > 0) {
                        budget_tokens = @intCast(bv.integer);
                    }
                }
            }
        }
    }

    // Anthropic `output_config: { effort: "low"|"medium"|"high"|"max" }`
    if (obj.get("output_config")) |ocv| {
        if (ocv == .object) {
            if (getNonEmptyStringField(ocv.object, "effort")) |ev| {
                effort = try ReasoningEffort.parse(ev);
            }
        }
    }

    var eff_raw: ?[]const u8 = null;
    if (getNonEmptyStringField(obj, "reasoning_effort")) |rev| {
        eff_raw = rev;
    } else if (obj.get("reasoning")) |rv| {
        if (rv == .object) {
            if (getNonEmptyStringField(rv.object, "effort")) |ev| {
                eff_raw = ev;
            }
            if (budget_tokens == null) {
                if (rv.object.get("budget_tokens")) |bv| {
                    if (bv == .integer and bv.integer > 0) {
                        budget_tokens = @intCast(bv.integer);
                    }
                }
            }
        }
    }
    if (budget_tokens == null) {
        if (obj.get("thinking_budget_tokens") orelse obj.get("max_reasoning_tokens")) |bv| {
            if (bv == .integer and bv.integer > 0) {
                budget_tokens = @intCast(bv.integer);
            }
        }
    }
    if (obj.get("enable_thinking")) |etv| {
        if (etv == .bool) explicit_enable = etv.bool;
    }

    if (obj.get("chat_template_kwargs")) |ctv| {
        if (ctv == .object) {
            if (ctv.object.get("enable_thinking")) |etv| {
                if (etv == .bool) explicit_enable = etv.bool;
            }
            if (getNonEmptyStringField(ctv.object, "reasoning_effort")) |rev| {
                eff_raw = rev;
            }
        }
    }

    if (eff_raw) |raw| {
        effort = try ReasoningEffort.parse(raw);
        if (std.ascii.eqlIgnoreCase(raw, "none") or
            std.ascii.eqlIgnoreCase(raw, "off") or
            std.ascii.eqlIgnoreCase(raw, "disabled"))
        {
            enable_thinking = false;
        } else {
            enable_thinking = true;
        }
    }

    if (explicit_enable) |en| {
        enable_thinking = en;
        if (!en) {
            effort = .low;
        }
    }
    if (!enable_thinking) {
        effort = .low;
        budget_tokens = null;
    }

    return .{
        .enable_thinking = enable_thinking,
        .effort = effort,
        .budget_tokens = budget_tokens,
    };
}

pub const DeferredRenderMode = enum {
    tool_name_and_description,
    tool_name_only,
};

/// What one rendered segment holds (for per-token provenance).
pub const RenderedSegmentKind = enum {
    /// The assembled system block, or a later system/developer message.
    system,
    /// A user message body (text and media placeholders; `render_timestamp` prefix included).
    user,
    /// A visible assistant body, recipient header included.
    assistant,
    /// An assistant reasoning (`to=self`) body.
    reasoning,
    /// One assistant tool call: function-name header and rendered arguments.
    tool_call,
    /// A `tool` message or an Anthropic `tool_result` block: tool-name header and output.
    tool_result,
};

/// `msg_index` of the assembled system block when no leading system/developer message exists.
pub const SEGMENT_NO_MESSAGE: usize = std.math.maxInt(usize);

/// A byte range `renderChatPrompt` wrote for one message part: from just after the message
/// opener (`<|start|>role ... <|message|>`, or from the first client-supplied header name
/// inside it) to just before the end token.
pub const RenderedSegment = struct {
    /// Index into the `messages` slice passed to `renderChatPrompt`.
    msg_index: usize,
    kind: RenderedSegmentKind,
    start: usize,
    end: usize,
};

pub const RenderOptions = struct {
    /// When set, `renderChatPrompt` appends one entry per rendered message part, in order.
    segments: ?*std.ArrayList(RenderedSegment) = null,
    tools: ?[]const std.json.Value = null,
    response_format: ?std.json.Value = null,
    /// Official values: `"low"`, `"medium"`, `"high"`, `"xhigh"`.
    /// Also gracefully maps `"none"`, `"minimal"`, `"off"`, `"disabled"` -> `"low"`
    /// and `"max"` -> `"xhigh"`. When null or empty, defaults to `"xhigh"` when
    /// `enable_thinking == true` or `"low"` when `enable_thinking == false`.
    reasoning_effort: ?[]const u8 = null,
    /// When `false` (or omitted/`null` with `reasoning_effort` in `{"none","off","disabled"}`)
    /// and `add_generation_prompt == true`, appends `<|start|>assistant to=user<|message|>`
    /// instead of `<|start|>assistant` and coerces effort to `.low`.
    enable_thinking: ?bool = null,
    add_generation_prompt: bool = true,
    /// When `true` and the final message has `role == "assistant"`, omits the closing
    /// `<|eot|>` / `<|eom|>` delimiter so generation continues that open assistant prefix
    /// (and suppresses `add_generation_prompt`).
    continue_final_message: bool = false,
    cutoff_date: []const u8 = DEFAULT_CUTOFF_DATE,
    current_date: ?[]const u8 = null,
    deferred_render_mode: DeferredRenderMode = .tool_name_and_description,
    /// When `true`, applies Meta `chat_template.jinja:17-22` unconditional escaping
    /// (`<|` -> `< |`, `<image>` -> `< image>`, `<video>` -> `< video>`).
    /// When `false` (default), preserves literal `<|`, `<image>`, and `<video>` verbatim
    /// while still neutralizing real complete control tokens (`tokenizer.added_tokens` when
    /// `tokenizer != null`, else bounded `<|...|>` tokens of length 7..64 with no inner
    /// whitespace, `<`, `>`, or `|`).
    strict_meta_jinja_esc: bool = false,
    /// Optional tokenizer whose `added_tokens` define the exact set of real control tokens
    /// to neutralize when `strict_meta_jinja_esc == false`.
    tokenizer: ?*const tok_mod.Tokenizer = null,
};

pub const RenderError = error{
    UnsupportedReasoningEffort,
    ToolMessageMissingName,
    InvalidToolCallArguments,
    OutOfMemory,
};

// =============================================================================
// Escaping, XML Unescaping & Python-Compatible JSON Serialization
// =============================================================================

const MIN_BOUNDED_CTRL_LEN: usize = 7;
const MAX_BOUNDED_CTRL_LEN: usize = 64;

/// Matches a complete `<|...|>` control token starting at `s[0]` with total length
/// in `7..64` (covers all 15 named + 2,033 reserved Glimmer tokens up to len 31 plus
/// headroom for longer control tokens) and no inner whitespace, `<`, `>`, or `|`.
fn matchBoundedControlToken(s: []const u8) ?usize {
    if (s.len < MIN_BOUNDED_CTRL_LEN or s[0] != '<' or s[1] != '|') return null;
    const limit = @min(s.len, MAX_BOUNDED_CTRL_LEN);
    var j: usize = 2;
    while (j < limit) : (j += 1) {
        const c = s[j];
        if (c == '|') {
            if (j + 1 < limit and s[j + 1] == '>') {
                const total = j + 2;
                if (total >= MIN_BOUNDED_CTRL_LEN) return total;
            }
            return null;
        }
        if (c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == '<' or c == '>') {
            return null;
        }
    }
    return null;
}

const TextEscaper = struct {
    strict_meta_jinja_esc: bool = false,
    tokenizer: ?*const tok_mod.Tokenizer = null,
    use_glimmer_fast: bool = false,

    fn init(strict_meta_jinja_esc: bool, tokenizer: ?*const tok_mod.Tokenizer) TextEscaper {
        const fast = if (!strict_meta_jinja_esc) blk: {
            const tok = tokenizer orelse break :blk false;
            break :blk glimmer_tok.isGlimmerTokenizer(tok) and
                tok.added_tokens.len == glimmer_tok.SPECIAL_TOKEN_COUNT and
                tok.added_single_first_byte == '<';
        } else false;
        return .{
            .strict_meta_jinja_esc = strict_meta_jinja_esc,
            .tokenizer = tokenizer,
            .use_glimmer_fast = fast,
        };
    }

    fn writeText(self: TextEscaper, w: anytype, text: []const u8) !void {
        if (self.strict_meta_jinja_esc) {
            return writeEscapedTextStrictMeta(w, text);
        }
        if (self.tokenizer) |tok| {
            return writeEscapedTextWithTokenizer(w, text, tok, self.use_glimmer_fast);
        }
        var i: usize = 0;
        while (i < text.len) {
            if (text[i] == '<') {
                if (matchBoundedControlToken(text[i..])) |tok_len| {
                    try w.writeAll("< |");
                    try w.writeAll(text[i + 2 .. i + tok_len]);
                    i += tok_len;
                    continue;
                }
            }
            try w.writeByte(text[i]);
            i += 1;
        }
    }
};

fn writeEscapedTextWithTokenizer(
    w: anytype,
    text: []const u8,
    tok: *const tok_mod.Tokenizer,
    use_glimmer_fast: bool,
) !void {
    if (tok.added_tokens.len == 0) {
        return w.writeAll(text);
    }
    var i: usize = 0;
    while (i < text.len) {
        const rem = text[i..];
        const b = text[i];
        if (rem.len >= tok.added_min_len and tok.added_first_byte[b]) {
            if (use_glimmer_fast) {
                if (b == '<' and rem.len >= glimmer_tok.MIN_SPECIAL_TOKEN_BYTES and rem[1] == '|') {
                    const search_end = @min(rem.len, glimmer_tok.MAX_SPECIAL_TOKEN_BYTES);
                    if (std.mem.indexOfPos(u8, rem[0..search_end], 2, "|>")) |close_pos| {
                        const cand = rem[0 .. close_pos + 2];
                        if (cand.len >= glimmer_tok.MIN_SPECIAL_TOKEN_BYTES) {
                            if (tok.piece_to_id.get(cand)) |uid| {
                                if (uid < tok.id_is_added.len and tok.id_is_added[uid]) {
                                    try w.writeAll("< |");
                                    try w.writeAll(cand[2..]);
                                    i += cand.len;
                                    continue;
                                }
                            }
                        }
                    }
                }
            } else {
                var matched_len: usize = 0;
                for (tok.added_tokens) |at| {
                    if (at.content.len < 2 or at.content.len > rem.len) continue;
                    if (std.mem.startsWith(u8, rem, at.content)) {
                        matched_len = at.content.len;
                        break;
                    }
                }
                if (matched_len > 0) {
                    const cp_len = std.unicode.utf8ByteSequenceLength(b) catch 1;
                    const split_at = @min(cp_len, matched_len - 1);
                    try w.writeAll(rem[0..split_at]);
                    try w.writeByte(' ');
                    try w.writeAll(rem[split_at..matched_len]);
                    i += matched_len;
                    continue;
                }
            }
        }
        try w.writeByte(b);
        i += 1;
    }
}

/// Exact Meta `chat_template.jinja:17-22` unconditional escaping (`esc()`):
///   `<|`      -> `< |`
///   `<image>` -> `< image>`
///   `<video>` -> `< video>`
pub fn writeEscapedTextStrictMeta(w: anytype, text: []const u8) !void {
    var i: usize = 0;
    while (i < text.len) {
        if (text[i] == '<') {
            if (i + 1 < text.len and text[i + 1] == '|') {
                try w.writeAll("< |");
                i += 2;
                continue;
            }
            if (std.mem.startsWith(u8, text[i..], "<image>")) {
                try w.writeAll("< image>");
                i += "<image>".len;
                continue;
            }
            if (std.mem.startsWith(u8, text[i..], "<video>")) {
                try w.writeAll("< video>");
                i += "<video>".len;
                continue;
            }
        }
        try w.writeByte(text[i]);
        i += 1;
    }
}

/// Escape text according to `strict_meta_jinja_esc` and optional `tokenizer`.
pub fn writeEscapedTextForOptions(
    w: anytype,
    text: []const u8,
    strict_meta_jinja_esc: bool,
    tokenizer: ?*const tok_mod.Tokenizer,
) !void {
    const esc = TextEscaper.init(strict_meta_jinja_esc, tokenizer);
    return esc.writeText(w, text);
}

/// Neutralizes complete `<|...|>` control tokens (len 7..64, no inner whitespace,
/// `<`, `>`, or `|`) while preserving literal `<|`, `<image>`, and `<video>` verbatim.
/// For exact Meta `chat_template.jinja:17-22` escaping, use `writeEscapedTextStrictMeta`.
pub fn writeEscapedText(w: anytype, text: []const u8) !void {
    const esc = TextEscaper.init(false, null);
    return esc.writeText(w, text);
}

/// Matching Jinja `esc_header()`: `esc(value)` with `\r` and `\n` replaced by `' '`.
pub fn writeEscapedHeader(w: anytype, text: []const u8) !void {
    var i: usize = 0;
    while (i < text.len) {
        const b = text[i];
        if (b == '<') {
            if (i + 1 < text.len and text[i + 1] == '|') {
                try w.writeAll("< |");
                i += 2;
                continue;
            }
            if (std.mem.startsWith(u8, text[i..], "<image>")) {
                try w.writeAll("< image>");
                i += "<image>".len;
                continue;
            }
            if (std.mem.startsWith(u8, text[i..], "<video>")) {
                try w.writeAll("< video>");
                i += "<video>".len;
                continue;
            }
        }
        if (b == '\r' or b == '\n') {
            try w.writeByte(' ');
        } else {
            try w.writeByte(b);
        }
        i += 1;
    }
}

/// Matching Jinja `esc_attr()`: `esc_header(value)` followed by XML attribute escaping:
///   `&` -> `&amp;`, `"` -> `&quot;`, `'` -> `&#39;`, `<` -> `&lt;`, `>` -> `&gt;`.
pub fn writeEscapedAttr(w: anytype, text: []const u8) !void {
    var i: usize = 0;
    while (i < text.len) {
        const b = text[i];
        if (b == '<') {
            if (i + 1 < text.len and text[i + 1] == '|') {
                try w.writeAll("&lt; |");
                i += 2;
                continue;
            }
            if (std.mem.startsWith(u8, text[i..], "<image>")) {
                try w.writeAll("&lt; image&gt;");
                i += "<image>".len;
                continue;
            }
            if (std.mem.startsWith(u8, text[i..], "<video>")) {
                try w.writeAll("&lt; video&gt;");
                i += "<video>".len;
                continue;
            }
            try w.writeAll("&lt;");
            i += 1;
            continue;
        }
        switch (b) {
            '\r', '\n' => try w.writeByte(' '),
            '&' => try w.writeAll("&amp;"),
            '"' => try w.writeAll("&quot;"),
            '\'' => try w.writeAll("&#39;"),
            '>' => try w.writeAll("&gt;"),
            else => try w.writeByte(b),
        }
        i += 1;
    }
}

/// Single-pass XML entity unescaping (`&amp;`, `&quot;`, `&#39;`, `&apos;`, `&lt;`, `&gt;`,
/// plus decimal `&#NNN;` and hexadecimal `&#xHHH;` numeric entities such as `&#34;`, `&#x27;`, `&#10;`).
pub fn unescapeXmlAlloc(allocator: std.mem.Allocator, text: []const u8) ![]u8 {
    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();
    try out.ensureTotalCapacity(text.len);

    var i: usize = 0;
    while (i < text.len) {
        if (text[i] == '&') {
            const rem = text[i..];
            if (std.mem.startsWith(u8, rem, "&amp;")) {
                try out.append('&');
                i += 5;
                continue;
            }
            if (std.mem.startsWith(u8, rem, "&quot;")) {
                try out.append('"');
                i += 6;
                continue;
            }
            if (std.mem.startsWith(u8, rem, "&#39;")) {
                try out.append('\'');
                i += 5;
                continue;
            }
            if (std.mem.startsWith(u8, rem, "&apos;")) {
                try out.append('\'');
                i += 6;
                continue;
            }
            if (std.mem.startsWith(u8, rem, "&lt;")) {
                try out.append('<');
                i += 4;
                continue;
            }
            if (std.mem.startsWith(u8, rem, "&gt;")) {
                try out.append('>');
                i += 4;
                continue;
            }
            if (rem.len >= 4 and rem[1] == '#') {
                if (std.mem.indexOfScalarPos(u8, rem, 2, ';')) |semi| {
                    if (semi <= 10) {
                        const is_hex = (rem[2] == 'x' or rem[2] == 'X');
                        const digits = if (is_hex) rem[3..semi] else rem[2..semi];
                        if (digits.len > 0) {
                            const base: u8 = if (is_hex) 16 else 10;
                            if (std.fmt.parseInt(u21, digits, base)) |cp| {
                                if (cp > 0 and std.unicode.utf8ValidCodepoint(cp)) {
                                    var utf8_buf: [4]u8 = undefined;
                                    const n = std.unicode.utf8Encode(cp, &utf8_buf) catch 0;
                                    if (n > 0) {
                                        try out.appendSlice(utf8_buf[0..n]);
                                        i += semi + 1;
                                        continue;
                                    }
                                }
                            } else |_| {}
                        }
                    }
                }
            }
        }
        try out.append(text[i]);
        i += 1;
    }
    return out.toOwnedSlice();
}

/// Writes a JSON string matching Python `json.dumps(s, ensure_ascii=False)`.
pub fn writePythonJsonString(w: anytype, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |b| {
        switch (b) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            0x08 => try w.writeAll("\\b"),
            0x0c => try w.writeAll("\\f"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            0x00...0x07, 0x0b, 0x0e...0x1f => try w.print("\\u00{x:0>2}", .{b}),
            else => try w.writeByte(b),
        }
    }
    try w.writeByte('"');
}

fn writePythonFloat(w: anytype, f: f64) !void {
    if (std.math.isNan(f)) {
        try w.writeAll("NaN");
        return;
    }
    if (std.math.isPositiveInf(f)) {
        try w.writeAll("Infinity");
        return;
    }
    if (std.math.isNegativeInf(f)) {
        try w.writeAll("-Infinity");
        return;
    }
    var buf: [64]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, "{d}", .{f}) catch unreachable;
    try w.writeAll(s);
    if (std.mem.indexOfAny(u8, s, ".eE") == null) {
        try w.writeAll(".0");
    }
}

/// Writes a `std.json.Value` matching HuggingFace `transformers`'s `tojson` filter:
/// `json.dumps(x, ensure_ascii=False, sort_keys=False)` with `(", ", ": ")` separators.
pub fn writePythonJson(w: anytype, val: std.json.Value) !void {
    switch (val) {
        .null => try w.writeAll("null"),
        .bool => |b| try w.writeAll(if (b) "true" else "false"),
        .integer => |n| try w.print("{d}", .{n}),
        .float => |f| try writePythonFloat(w, f),
        .number_string => |ns| try w.writeAll(ns),
        .string => |s| try writePythonJsonString(w, s),
        .array => |arr| {
            try w.writeByte('[');
            for (arr.items, 0..) |item, idx| {
                if (idx > 0) try w.writeAll(", ");
                try writePythonJson(w, item);
            }
            try w.writeByte(']');
        },
        .object => |obj| {
            try w.writeByte('{');
            var it = obj.iterator();
            var first = true;
            while (it.next()) |entry| {
                if (!first) try w.writeAll(", ");
                first = false;
                try writePythonJsonString(w, entry.key_ptr.*);
                try w.writeAll(": ");
                try writePythonJson(w, entry.value_ptr.*);
            }
            try w.writeByte('}');
        },
    }
}

fn writeEscapedPythonJson(allocator: std.mem.Allocator, w: anytype, val: std.json.Value, esc: TextEscaper) !void {
    var tmp = std.ArrayList(u8).init(allocator);
    defer tmp.deinit();
    try writePythonJson(tmp.writer(), val);
    try esc.writeText(w, tmp.items);
}

fn writeEscapedPythonJsonString(allocator: std.mem.Allocator, w: anytype, s: []const u8, esc: TextEscaper) !void {
    var tmp = std.ArrayList(u8).init(allocator);
    defer tmp.deinit();
    try writePythonJsonString(tmp.writer(), s);
    try esc.writeText(w, tmp.items);
}

// =============================================================================
// Internal JSON & String Helpers
// =============================================================================

fn getStringField(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    if (v != .string) return null;
    return v.string;
}

fn getNonEmptyStringField(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const s = getStringField(obj, key) orelse return null;
    if (s.len == 0) return null;
    return s;
}

fn isTruthy(val: ?std.json.Value) bool {
    const v = val orelse return false;
    return switch (v) {
        .null => false,
        .bool => |b| b,
        .integer => |n| n != 0,
        .float => |f| f != 0.0,
        .number_string => |s| s.len > 0 and !std.mem.eql(u8, s, "0"),
        .string => |s| s.len > 0,
        .array => |a| a.items.len > 0,
        .object => |o| o.count() > 0,
    };
}

fn isStrictFalse(val: ?std.json.Value) bool {
    const v = val orelse return false;
    return v == .bool and !v.bool;
}

fn replaceAllAlloc(
    allocator: std.mem.Allocator,
    input: []const u8,
    needle: []const u8,
    replacement: []const u8,
) ![]u8 {
    if (needle.len == 0) return allocator.dupe(u8, input);
    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, input, pos, needle)) |idx| {
        try out.appendSlice(input[pos..idx]);
        try out.appendSlice(replacement);
        pos = idx + needle.len;
    }
    try out.appendSlice(input[pos..]);
    return out.toOwnedSlice();
}

fn containsAsciiCaseInsensitive(haystack: []const u8, needle_lower: []const u8) bool {
    if (needle_lower.len == 0) return true;
    if (haystack.len < needle_lower.len) return false;
    var i: usize = 0;
    while (i + needle_lower.len <= haystack.len) : (i += 1) {
        var matched = true;
        for (needle_lower, 0..) |nc, j| {
            if (std.ascii.toLower(haystack[i + j]) != nc) {
                matched = false;
                break;
            }
        }
        if (matched) return true;
    }
    return false;
}

fn trimAsciiWs(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r\n");
}

fn strLessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

// =============================================================================
// Chat Template Rendering Helpers
// =============================================================================

fn renderContentToWriter(w: anytype, content_opt: ?std.json.Value, esc: TextEscaper) !void {
    const content = content_opt orelse return;
    switch (content) {
        .null => return,
        .string => |s| try esc.writeText(w, s),
        .array => |arr| {
            for (arr.items) |part| {
                if (part != .object) continue;
                const po = part.object;
                const part_type = getStringField(po, "type") orelse "";
                if (std.mem.eql(u8, part_type, "image") or
                    std.mem.eql(u8, part_type, "input_image") or
                    std.mem.eql(u8, part_type, "image_url"))
                {
                    try w.writeAll(PATCH_TOKEN);
                } else if (std.mem.eql(u8, part_type, "video") or
                    std.mem.eql(u8, part_type, "input_video") or
                    std.mem.eql(u8, part_type, "video_url"))
                {
                    try w.writeAll(VIDEO_TOKEN);
                } else if (std.mem.eql(u8, part_type, "text") or
                    std.mem.eql(u8, part_type, "input_text") or
                    std.mem.eql(u8, part_type, "output_text"))
                {
                    if (getStringField(po, "text")) |tx| {
                        try esc.writeText(w, tx);
                    }
                }
            }
        },
        .bool => |b| try w.writeAll(if (b) "True" else "False"),
        .integer => |n| try w.print("{d}", .{n}),
        .float => |f| try writePythonFloat(w, f),
        .number_string => |ns| try esc.writeText(w, ns),
        .object => {},
    }
}

fn renderContentAlloc(allocator: std.mem.Allocator, content_opt: ?std.json.Value, esc: TextEscaper) ![]u8 {
    var buf = std.ArrayList(u8).init(allocator);
    errdefer buf.deinit();
    try renderContentToWriter(buf.writer(), content_opt, esc);
    return buf.toOwnedSlice();
}

fn renderAtemFromParts(
    allocator: std.mem.Allocator,
    w: anytype,
    fn_name: []const u8,
    args_val: ?std.json.Value,
    esc: TextEscaper,
) RenderError!void {
    var parsed_args: ?std.json.Parsed(std.json.Value) = null;
    defer if (parsed_args) |p| p.deinit();

    var args_obj: ?std.json.ObjectMap = null;
    if (args_val) |av| {
        switch (av) {
            .object => |o| args_obj = o,
            .null => args_obj = null,
            .string => |s| {
                const trimmed = trimAsciiWs(s);
                if (trimmed.len > 0) {
                    const p = std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{}) catch {
                        return error.InvalidToolCallArguments;
                    };
                    if (p.value != .object) {
                        p.deinit();
                        return error.InvalidToolCallArguments;
                    }
                    parsed_args = p;
                    args_obj = p.value.object;
                }
            },
            else => return error.InvalidToolCallArguments,
        }
    }

    try w.writeAll("<atem:function_calls>\n<atem:invoke name=\"");
    try writeEscapedAttr(w, fn_name);
    try w.writeAll("\">\n");

    if (args_obj) |obj| {
        var it = obj.iterator();
        while (it.next()) |entry| {
            try w.writeAll("<atem:parameter name=\"");
            try writeEscapedAttr(w, entry.key_ptr.*);
            try w.writeAll("\">");
            const v = entry.value_ptr.*;
            switch (v) {
                .bool => |b| try w.writeAll(if (b) "true" else "false"),
                .null => try w.writeAll("null"),
                .object, .array => try writeEscapedPythonJson(allocator, w, v, esc),
                .string => |s| try esc.writeText(w, s),
                .integer => |n| try w.print("{d}", .{n}),
                .float => |f| try writePythonFloat(w, f),
                .number_string => |ns| try esc.writeText(w, ns),
            }
            try w.writeAll("</atem:parameter>\n");
        }
    }

    try w.writeAll("</atem:invoke>\n</atem:function_calls>");
}

fn renderFnLine(
    allocator: std.mem.Allocator,
    w: anytype,
    name: []const u8,
    fn_obj: std.json.ObjectMap,
    deferred: bool,
    deferred_render_mode: DeferredRenderMode,
    esc: TextEscaper,
) !void {
    const base_desc = getNonEmptyStringField(fn_obj, "description") orelse "";
    const params_opt = fn_obj.get("parameters") orelse fn_obj.get("input_schema");

    if (deferred) {
        var desc_buf = std.ArrayList(u8).init(allocator);
        defer desc_buf.deinit();
        if (deferred_render_mode != .tool_name_only) {
            try desc_buf.appendSlice(base_desc);
            try desc_buf.append(' ');
        }
        try desc_buf.appendSlice("[deferred: use tool_search to load full schema]");

        try w.writeAll("\n{\"name\": ");
        try writeEscapedPythonJsonString(allocator, w, name, esc);
        try w.writeAll(", \"description\": ");
        try writeEscapedPythonJsonString(allocator, w, desc_buf.items, esc);
        try w.writeAll(", \"defer_loading\": true}");
        return;
    }

    var p_buf = std.ArrayList(u8).init(allocator);
    defer p_buf.deinit();

    const p_val: ?std.json.Value = if (params_opt) |pv| (if (pv == .null) null else pv) else null;
    if (p_val == null or (p_val.? == .object and p_val.?.object.count() == 0)) {
        try p_buf.appendSlice("{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
    } else if (p_val.? == .object and p_val.?.object.get("additionalProperties") == null) {
        try writePythonJson(p_buf.writer(), p_val.?);
        if (p_buf.items.len > 0 and p_buf.items[p_buf.items.len - 1] == '}') {
            p_buf.items.len -= 1;
            try p_buf.appendSlice(", \"additionalProperties\": false}");
        }
    } else {
        try writePythonJson(p_buf.writer(), p_val.?);
    }

    try w.writeAll("\n{\"name\": ");
    try writeEscapedPythonJsonString(allocator, w, name, esc);
    try w.writeAll(", \"description\": ");
    try writeEscapedPythonJsonString(allocator, w, base_desc, esc);
    try w.writeAll(", \"parameters\": ");
    try esc.writeText(w, p_buf.items);
    try w.writeByte('}');
}

fn renderToolDefsAlloc(
    allocator: std.mem.Allocator,
    tools: []const std.json.Value,
    deferred_render_mode: DeferredRenderMode,
    esc: TextEscaper,
) ![]u8 {
    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();
    const w = out.writer();

    try w.writeAll(
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n" ++
            "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n" ++
            "<atem:function_calls>\n" ++
            "<atem:invoke name=\"$FUNCTION_NAME\">\n" ++
            "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n" ++
            "...\n" ++
            "</atem:invoke>\n" ++
            "</atem:function_calls>\n\n" ++
            "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n" ++
            "Here are the functions available in JSONSchema format:\n",
    );

    var meta = std.ArrayList(u8).init(allocator);
    defer meta.deinit();
    var fns = std.ArrayList(u8).init(allocator);
    defer fns.deinit();
    var loose = false;

    for (tools) |tool| {
        if (tool != .object) continue;
        const to = tool.object;
        const ttype = getStringField(to, "type") orelse "";

        if (std.mem.eql(u8, ttype, "namespace")) {
            const ns_name = getStringField(to, "name") orelse "";
            const ns_deferred = isTruthy(to.get("defer_loading"));
            const ns_desc_base = getNonEmptyStringField(to, "description") orelse "";
            const members: []const std.json.Value = if (to.get("tools")) |mv|
                (if (mv == .array) mv.array.items else &.{})
            else
                &.{};

            var flag_t = false;
            var flag_f = false;
            for (members) |m| {
                if (m != .object) continue;
                const mfn = if (m.object.get("function")) |fv|
                    (if (fv == .object) fv.object else m.object)
                else
                    m.object;
                const d = mfn.get("defer_loading");
                if (isStrictFalse(d)) {
                    flag_f = true;
                } else {
                    flag_t = true;
                }
            }

            var ns_desc_buf = std.ArrayList(u8).init(allocator);
            defer ns_desc_buf.deinit();
            if (ns_deferred) {
                if (deferred_render_mode == .tool_name_only) {
                    try ns_desc_buf.appendSlice("[deferred: use tool_search to load descriptions and schemas]");
                } else {
                    if (ns_desc_base.len > 0) {
                        try ns_desc_buf.appendSlice(ns_desc_base);
                        try ns_desc_buf.append(' ');
                    }
                    try ns_desc_buf.appendSlice("[deferred: use tool_search to discover functions]");
                }
            } else {
                try ns_desc_buf.appendSlice(ns_desc_base);
            }

            const mw = meta.writer();
            try mw.writeAll("\n{\"name\": ");
            try writeEscapedPythonJsonString(allocator, mw, ns_name, esc);
            try mw.writeAll(", \"description\": ");
            try writeEscapedPythonJsonString(allocator, mw, ns_desc_buf.items, esc);
            if (ns_deferred) {
                try mw.writeAll(", \"has_deferred_functions\": true}");
            } else {
                try mw.writeByte('}');
            }

            for (members) |m| {
                if (m != .object) continue;
                const mfn = if (m.object.get("function")) |fv|
                    (if (fv == .object) fv.object else m.object)
                else
                    m.object;
                const eager = flag_t and flag_f and isStrictFalse(mfn.get("defer_loading"));
                if (!ns_deferred or eager or deferred_render_mode == .tool_name_only) {
                    const m_name = getStringField(mfn, "name") orelse "";
                    const qual_name = try std.fmt.allocPrint(allocator, "{s}.{s}", .{ ns_name, m_name });
                    defer allocator.free(qual_name);
                    const fn_deferred = if (ns_deferred) !eager else isTruthy(mfn.get("defer_loading"));
                    try renderFnLine(allocator, fns.writer(), qual_name, mfn, fn_deferred, deferred_render_mode, esc);
                }
            }
        } else {
            const fn_obj = if (to.get("function")) |fv|
                (if (fv == .object) fv.object else to)
            else
                to;
            if (!loose) {
                try meta.appendSlice("\n{\"name\": \"\", \"description\": \"\"}");
                loose = true;
            }
            const fn_name = getStringField(fn_obj, "name") orelse "";
            const fn_deferred = isTruthy(fn_obj.get("defer_loading"));
            try renderFnLine(allocator, fns.writer(), fn_name, fn_obj, fn_deferred, deferred_render_mode, esc);
        }
    }

    try w.writeAll("// Tool metadata");
    try w.writeAll(meta.items);
    try w.writeAll("\n// Function schemas");
    try w.writeAll(fns.items);
    try w.writeAll(
        "\n\n" ++
            "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n" ++
            "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n" ++
            "to=example_tool_name_1.example_function_name_1\n\n" ++
            "<atem:function_calls>\n" ++
            "<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n" ++
            "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n" ++
            "</atem:invoke>\n" ++
            "</atem:function_calls>\n\n" ++
            "to=example_tool_name_2.example_function_name_2\n\n" ++
            "<atem:function_calls>\n" ++
            "<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n" ++
            "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n" ++
            "that can span\n" ++
            "\"multiple\" lines\n" ++
            "</atem:parameter>\n" ++
            "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n" ++
            "</atem:invoke>\n" ++
            "</atem:function_calls>\n\n" ++
            "Tool Use Constraints:\n" ++
            "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
    );

    return out.toOwnedSlice();
}

fn renderValidRecipientsAlloc(
    allocator: std.mem.Allocator,
    tools: ?[]const std.json.Value,
) ![]u8 {
    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();
    const w = out.writer();

    var recipients = std.ArrayList([]u8).init(allocator);
    defer {
        for (recipients.items) |r| allocator.free(r);
        recipients.deinit();
    }

    try w.writeAll("Use the appropriate recipient for each message:\n\n");
    try recipients.append(try allocator.dupe(u8, "\"self\""));
    try w.writeAll("- \"self\": private reasoning and tool planning.\n");
    try recipients.append(try allocator.dupe(u8, "\"commentary\""));
    try w.writeAll("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");

    if (tools) |tlist| {
        if (tlist.len > 0) {
            var rt_names = std.ArrayList([]u8).init(allocator);
            defer {
                for (rt_names.items) |n| allocator.free(n);
                rt_names.deinit();
            }

            var has_first = false;
            for (tlist) |tool| {
                if (tool != .object) continue;
                const to = tool.object;
                const ttype = getStringField(to, "type") orelse "";
                if (std.mem.eql(u8, ttype, "namespace")) {
                    const ns_name = getStringField(to, "name") orelse "";
                    try rt_names.append(try std.fmt.allocPrint(allocator, "{s}.*", .{ns_name}));
                } else if (!has_first) {
                    const fn_obj = if (to.get("function")) |fv|
                        (if (fv == .object) fv.object else to)
                    else
                        to;
                    const fn_name = getStringField(fn_obj, "name") orelse "";
                    has_first = true;
                    try rt_names.append(try std.fmt.allocPrint(allocator, "[func_name] (e.g., {s})", .{fn_name}));
                }
            }

            // Deduplicate (case-sensitive) and sort by code point (UTF-8 byte order).
            var uniq = std.ArrayList([]const u8).init(allocator);
            defer uniq.deinit();
            for (rt_names.items) |cand| {
                var exists = false;
                for (uniq.items) |u| {
                    if (std.mem.eql(u8, u, cand)) {
                        exists = true;
                        break;
                    }
                }
                if (!exists) try uniq.append(cand);
            }
            std.mem.sort([]const u8, uniq.items, {}, strLessThan);

            for (uniq.items) |name| {
                var rbuf = std.ArrayList(u8).init(allocator);
                errdefer rbuf.deinit();
                try rbuf.append('"');
                try writeEscapedHeader(rbuf.writer(), name);
                try rbuf.append('"');
                try recipients.append(try rbuf.toOwnedSlice());
            }

            try w.writeAll("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
        }
    }

    try recipients.append(try allocator.dupe(u8, "\"user\""));
    try w.writeAll("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");

    try w.writeAll("\n# Valid recipients: ");
    for (recipients.items, 0..) |r, idx| {
        if (idx > 0) try w.writeAll(", ");
        try w.writeAll(r);
    }
    try w.writeByte('.');

    return out.toOwnedSlice();
}

fn resolveToolNameByCallId(messages: []const std.json.Value, tcid: []const u8) []const u8 {
    var resolved: []const u8 = tcid;
    for (messages) |m| {
        if (m != .object) continue;
        const mo = m.object;
        if (mo.get("tool_calls")) |tcv| {
            if (tcv == .array) {
                for (tcv.array.items) |tc| {
                    if (tc != .object) continue;
                    const id_s = getStringField(tc.object, "id") orelse continue;
                    if (std.mem.eql(u8, id_s, tcid)) {
                        if (tc.object.get("function")) |fv| {
                            if (fv == .object) {
                                if (getStringField(fv.object, "name")) |fn_name| {
                                    resolved = fn_name;
                                }
                            }
                        } else if (getStringField(tc.object, "name")) |fn_name| {
                            resolved = fn_name;
                        }
                    }
                }
            }
        }
        // Also resolve Anthropic `tool_use` blocks inside assistant content arrays.
        if (mo.get("content")) |cv| {
            if (cv == .array) {
                for (cv.array.items) |blk| {
                    if (blk != .object) continue;
                    const bt = getStringField(blk.object, "type") orelse "";
                    if (std.mem.eql(u8, bt, "tool_use")) {
                        const id_s = getStringField(blk.object, "id") orelse continue;
                        if (std.mem.eql(u8, id_s, tcid)) {
                            if (getStringField(blk.object, "name")) |fn_name| {
                                resolved = fn_name;
                            }
                        }
                    }
                }
            }
        }
    }
    return resolved;
}

fn hasAnthropicBlockType(content_opt: ?std.json.Value, block_type: []const u8) bool {
    const cv = content_opt orelse return false;
    if (cv != .array) return false;
    for (cv.array.items) |blk| {
        if (blk != .object) continue;
        const bt = getStringField(blk.object, "type") orelse continue;
        if (std.mem.eql(u8, bt, block_type)) return true;
    }
    return false;
}

fn extractAnthropicThinkingAlloc(allocator: std.mem.Allocator, content_opt: ?std.json.Value) !?[]u8 {
    const cv = content_opt orelse return null;
    if (cv != .array) return null;
    var buf = std.ArrayList(u8).init(allocator);
    errdefer buf.deinit();
    var count: usize = 0;
    for (cv.array.items) |blk| {
        if (blk != .object) continue;
        const bt = getStringField(blk.object, "type") orelse continue;
        if (!std.mem.eql(u8, bt, "thinking")) continue;
        const tx = getNonEmptyStringField(blk.object, "thinking") orelse continue;
        if (count > 0) try buf.append('\n');
        try buf.appendSlice(tx);
        count += 1;
    }
    if (buf.items.len == 0) {
        buf.deinit();
        return null;
    }
    return try buf.toOwnedSlice();
}

// =============================================================================
// Public Chat Prompt Renderer
// =============================================================================

/// Renders a Muse Glimmer 1.5 chat prompt matching `chat_template.jinja`
/// character-for-character across OpenAI and Anthropic message/tool formats.
pub fn renderChatPrompt(
    allocator: std.mem.Allocator,
    messages: []const std.json.Value,
    opts: RenderOptions,
) RenderError![]u8 {
    const raw_eff_is_none: bool = if (opts.reasoning_effort) |raw|
        (std.ascii.eqlIgnoreCase(raw, "none") or
            std.ascii.eqlIgnoreCase(raw, "off") or
            std.ascii.eqlIgnoreCase(raw, "disabled"))
    else
        false;
    const eff_enable_thinking: bool = if (opts.enable_thinking) |en|
        en
    else
        !raw_eff_is_none;
    const effort: ReasoningEffort = if (!eff_enable_thinking)
        .low
    else if (opts.reasoning_effort) |raw| blk: {
        if (raw.len == 0) {
            break :blk .xhigh;
        }
        break :blk try ReasoningEffort.parse(raw);
    } else .xhigh;

    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();
    const w = out.writer();
    const esc = TextEscaper.init(opts.strict_meta_jinja_esc, opts.tokenizer);
    const SegRec = struct {
        list: ?*std.ArrayList(RenderedSegment),
        fn add(self: @This(), msg_index: usize, kind: RenderedSegmentKind, start: usize, end: usize) !void {
            if (self.list) |l| try l.append(.{ .msg_index = msg_index, .kind = kind, .start = start, .end = end });
        }
    };
    const seg = SegRec{ .list = opts.segments };

    // 1. BOS token
    try w.writeAll(BOS_TOKEN);

    // 2. Leading system / developer instructions (if messages[0] is system/developer)
    var instructions: ?[]u8 = null;
    defer if (instructions) |inst| allocator.free(inst);
    var rest = messages;
    var rest_base: usize = 0;

    if (messages.len > 0 and messages[0] == .object) {
        const first_role = getStringField(messages[0].object, "role") orelse "";
        if (std.mem.eql(u8, first_role, "system") or std.mem.eql(u8, first_role, "developer")) {
            const raw_inst = try renderContentAlloc(allocator, messages[0].object.get("content"), esc);
            defer allocator.free(raw_inst);
            const r1 = try replaceAllAlloc(allocator, raw_inst, "Reasoning effort", "Reasoning strength");
            defer allocator.free(r1);
            const r2 = try replaceAllAlloc(allocator, r1, "Reasoning Effort", "Reasoning Strength");
            defer allocator.free(r2);
            const r3 = try replaceAllAlloc(allocator, r2, "reasoning effort", "reasoning strength");
            defer allocator.free(r3);
            const r4 = try replaceAllAlloc(allocator, r3, "REASONING EFFORT", "REASONING STRENGTH");
            instructions = r4;
            rest = messages[1..];
            rest_base = 1;
        }
    }

    // 3. System message assembly
    var sys_parts = std.ArrayList([]u8).init(allocator);
    defer {
        for (sys_parts.items) |p| allocator.free(p);
        sys_parts.deinit();
    }

    try sys_parts.append(try allocator.dupe(
        u8,
        "You are an open source large language model trained by Meta Superintelligence Labs",
    ));
    try sys_parts.append(try std.fmt.allocPrint(allocator, "Knowledge cutoff: {s}.", .{opts.cutoff_date}));

    if (opts.current_date) |cd| {
        if (cd.len > 0) {
            try sys_parts.append(try std.fmt.allocPrint(allocator, "Current date: {s}.", .{cd}));
        }
    }

    if (instructions) |inst| {
        if (inst.len > 0) {
            try sys_parts.append(try allocator.dupe(u8, inst));
        }
    }

    if (opts.tools) |tlist| {
        if (tlist.len > 0) {
            const td_raw = try renderToolDefsAlloc(allocator, tlist, opts.deferred_render_mode, esc);
            defer allocator.free(td_raw);
            try sys_parts.append(try allocator.dupe(u8, trimAsciiWs(td_raw)));
        }
    }

    if (opts.response_format) |rf| {
        if (rf == .object) {
            const rtype = getStringField(rf.object, "type") orelse "";
            if (std.mem.eql(u8, rtype, "json_schema")) {
                if (rf.object.get("json_schema")) |jsv| {
                    if (jsv == .object) {
                        if (jsv.object.get("schema")) |sv| {
                            if (sv == .object) {
                                var rf_buf = std.ArrayList(u8).init(allocator);
                                errdefer rf_buf.deinit();
                                try rf_buf.appendSlice("In your final response to the user's latest message the output must adhere to the following json schema: ");
                                try writeEscapedPythonJson(allocator, rf_buf.writer(), sv, esc);
                                try sys_parts.append(try rf_buf.toOwnedSlice());
                            }
                        }
                    }
                }
            } else if (std.mem.eql(u8, rtype, "json_object")) {
                try sys_parts.append(try allocator.dupe(
                    u8,
                    "In your final response to the user's latest message the output must be a single valid JSON object.",
                ));
            }
        }
    }

    const inst_slice: []const u8 = if (instructions) |inst| inst else "";
    if (!containsAsciiCaseInsensitive(inst_slice, "reasoning strength:")) {
        try sys_parts.append(try std.fmt.allocPrint(allocator, "Reasoning strength: {d}.", .{effort.strength()}));
    }

    {
        const vr_raw = try renderValidRecipientsAlloc(allocator, opts.tools);
        defer allocator.free(vr_raw);
        try sys_parts.append(try allocator.dupe(u8, trimAsciiWs(vr_raw)));
    }

    try w.writeAll(START_TOKEN ++ "system" ++ MESSAGE_TOKEN);
    const sys_lo = out.items.len;
    for (sys_parts.items, 0..) |part, idx| {
        if (idx > 0) try w.writeAll("\n\n");
        try w.writeAll(part);
    }
    try seg.add(if (rest_base == 1) 0 else SEGMENT_NO_MESSAGE, .system, sys_lo, out.items.len);
    try w.writeAll(EOT_TOKEN);

    // 4. Conversation turns
    for (rest, 0..) |msg, idx| {
        if (msg != .object) continue;
        const mo = msg.object;
        const role = getStringField(mo, "role") orelse continue;
        const mi = rest_base + idx;

        const next_same_role: bool = blk: {
            if (idx + 1 >= rest.len) break :blk false;
            if (rest[idx + 1] != .object) break :blk false;
            const nr = getStringField(rest[idx + 1].object, "role") orelse break :blk false;
            break :blk std.mem.eql(u8, nr, role);
        };
        const end_token: []const u8 = if (next_same_role) EOM_TOKEN else EOT_TOKEN;

        if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer")) {
            try w.writeAll(START_TOKEN);
            try w.writeAll(role);
            try w.writeAll(MESSAGE_TOKEN);
            const lo = out.items.len;
            try renderContentToWriter(w, mo.get("content"), esc);
            try seg.add(mi, .system, lo, out.items.len);
            try w.writeAll(EOT_TOKEN);
        } else if (std.mem.eql(u8, role, "user")) {
            // Native support for Anthropic `tool_result` blocks inside a user message.
            if (hasAnthropicBlockType(mo.get("content"), "tool_result")) {
                const arr = mo.get("content").?.array.items;
                var user_body = std.ArrayList(u8).init(allocator);
                defer user_body.deinit();
                for (arr) |blk| {
                    if (blk != .object) continue;
                    const bo = blk.object;
                    const bt = getStringField(bo, "type") orelse "";
                    if (std.mem.eql(u8, bt, "tool_result")) {
                        const tcid = getStringField(bo, "tool_use_id") orelse "";
                        var tname = if (getNonEmptyStringField(bo, "name")) |n|
                            n
                        else
                            resolveToolNameByCallId(messages, tcid);
                        if (tname.len == 0) tname = "tool";
                        try w.writeAll(START_TOKEN ++ "tool ");
                        const lo = out.items.len;
                        try writeEscapedHeader(w, tname);
                        try w.writeAll(MESSAGE_TOKEN ++ "<tool_output name=\"");
                        try writeEscapedAttr(w, tname);
                        try w.writeAll("\">\n");
                        if (isTruthy(bo.get("is_error"))) {
                            try w.writeAll("[error] ");
                        }
                        try renderContentToWriter(w, bo.get("content"), esc);
                        try w.writeAll("\n</tool_output>");
                        try seg.add(mi, .tool_result, lo, out.items.len);
                        try w.writeAll(EOT_TOKEN);
                    } else if (std.mem.eql(u8, bt, "image") or
                        std.mem.eql(u8, bt, "input_image") or
                        std.mem.eql(u8, bt, "image_url"))
                    {
                        try user_body.appendSlice(PATCH_TOKEN);
                    } else if (std.mem.eql(u8, bt, "video") or
                        std.mem.eql(u8, bt, "input_video") or
                        std.mem.eql(u8, bt, "video_url"))
                    {
                        try user_body.appendSlice(VIDEO_TOKEN);
                    } else if (std.mem.eql(u8, bt, "text") or
                        std.mem.eql(u8, bt, "input_text") or
                        std.mem.eql(u8, bt, "output_text"))
                    {
                        if (getStringField(bo, "text")) |tx| {
                            try esc.writeText(user_body.writer(), tx);
                        }
                    }
                }
                if (user_body.items.len > 0) {
                    try w.writeAll(START_TOKEN ++ "user" ++ MESSAGE_TOKEN);
                    const lo = out.items.len;
                    try w.writeAll(user_body.items);
                    try seg.add(mi, .user, lo, out.items.len);
                    try w.writeAll(EOT_TOKEN);
                }
            } else {
                try w.writeAll(START_TOKEN ++ "user" ++ MESSAGE_TOKEN);
                const lo = out.items.len;
                if (isTruthy(mo.get("render_timestamp"))) {
                    if (getNonEmptyStringField(mo, "timestamp")) |ts| {
                        try w.writeByte('[');
                        try writeEscapedHeader(w, ts);
                        try w.writeAll("] ");
                    }
                }
                try renderContentToWriter(w, mo.get("content"), esc);
                try seg.add(mi, .user, lo, out.items.len);
                try w.writeAll(EOT_TOKEN);
            }
        } else if (std.mem.eql(u8, role, "tool")) {
            var tname = getNonEmptyStringField(mo, "name") orelse "";
            if (tname.len == 0) {
                if (mo.get("tool_call_id")) |tcid_v| {
                    if (tcid_v == .string) {
                        tname = resolveToolNameByCallId(messages, tcid_v.string);
                    }
                }
            }
            if (tname.len == 0) tname = "tool";

            try w.writeAll(START_TOKEN ++ "tool ");
            const lo = out.items.len;
            try writeEscapedHeader(w, tname);
            try w.writeAll(MESSAGE_TOKEN ++ "<tool_output name=\"");
            try writeEscapedAttr(w, tname);
            try w.writeAll("\">\n");
            try renderContentToWriter(w, mo.get("content"), esc);
            try w.writeAll("\n</tool_output>");
            try seg.add(mi, .tool_result, lo, out.items.len);
            try w.writeAll(EOT_TOKEN);
        } else if (std.mem.eql(u8, role, "assistant")) {
            const explicit_reasoning = getNonEmptyStringField(mo, "reasoning_content") orelse
                getNonEmptyStringField(mo, "reasoning");
            var anthropic_reasoning: ?[]u8 = null;
            defer if (anthropic_reasoning) |ar| allocator.free(ar);
            if (explicit_reasoning == null) {
                anthropic_reasoning = try extractAnthropicThinkingAlloc(allocator, mo.get("content"));
            }
            const reasoning: ?[]const u8 = explicit_reasoning orelse anthropic_reasoning;

            const is_last_msg = (idx + 1 == rest.len);
            const leave_open = opts.continue_final_message and is_last_msg;

            const body = try renderContentAlloc(allocator, mo.get("content"), esc);
            defer allocator.free(body);

            // Collect tool calls from OpenAI `tool_calls` OR Anthropic `tool_use` content blocks.
            var tool_calls_list = std.ArrayList(std.json.Value).init(allocator);
            defer tool_calls_list.deinit();

            if (mo.get("tool_calls")) |tcv| {
                if (tcv == .array) {
                    for (tcv.array.items) |tc| {
                        if (tc == .object) try tool_calls_list.append(tc);
                    }
                }
            } else if (mo.get("content")) |cv| {
                if (cv == .array) {
                    for (cv.array.items) |blk| {
                        if (blk != .object) continue;
                        const bt = getStringField(blk.object, "type") orelse continue;
                        if (std.mem.eql(u8, bt, "tool_use")) {
                            try tool_calls_list.append(blk);
                        }
                    }
                }
            }

            if (reasoning) |r| {
                if (r.len > 0) {
                    try w.writeAll(START_TOKEN ++ "assistant to=self" ++ MESSAGE_TOKEN);
                    const lo = out.items.len;
                    try esc.writeText(w, r);
                    try seg.add(mi, .reasoning, lo, out.items.len);
                    if (!leave_open or body.len > 0 or tool_calls_list.items.len > 0) {
                        try w.writeAll(EOM_TOKEN);
                    }
                }
            }

            if (tool_calls_list.items.len > 0) {
                if (body.len > 0) {
                    try w.writeAll(START_TOKEN ++ "assistant to=commentary" ++ MESSAGE_TOKEN);
                    const lo = out.items.len;
                    try w.writeAll(body);
                    try seg.add(mi, .assistant, lo, out.items.len);
                    try w.writeAll(EOM_TOKEN);
                }
                for (tool_calls_list.items, 0..) |tc, tc_idx| {
                    const tco = tc.object;
                    var fn_name: []const u8 = "";
                    var args_val: ?std.json.Value = null;
                    if (tco.get("function")) |fv| {
                        if (fv == .object) {
                            fn_name = getStringField(fv.object, "name") orelse "";
                            args_val = fv.object.get("arguments");
                        }
                    } else {
                        fn_name = getStringField(tco, "name") orelse "";
                        args_val = tco.get("input") orelse tco.get("arguments");
                    }

                    try w.writeAll(START_TOKEN ++ "assistant to=");
                    const lo = out.items.len;
                    try writeEscapedHeader(w, fn_name);
                    try w.writeAll(MESSAGE_TOKEN);
                    try renderAtemFromParts(allocator, w, fn_name, args_val, esc);
                    try seg.add(mi, .tool_call, lo, out.items.len);
                    const is_last_tc = (tc_idx + 1 == tool_calls_list.items.len);
                    if (!(leave_open and is_last_tc)) {
                        try w.writeAll(if (is_last_tc) end_token else EOM_TOKEN);
                    }
                }
            } else if (body.len > 0 or reasoning == null) {
                const recipient = getNonEmptyStringField(mo, "recipient") orelse "user";
                const end_turn: bool = blk: {
                    if (std.mem.eql(u8, recipient, "user")) break :blk true;
                    if (std.mem.eql(u8, recipient, "self") or std.mem.eql(u8, recipient, "commentary")) {
                        break :blk false;
                    }
                    if (mo.get("end_turn")) |etv| {
                        if (etv != .null) break :blk isTruthy(etv);
                    }
                    break :blk false;
                };
                try w.writeAll(START_TOKEN ++ "assistant to=");
                const lo = out.items.len;
                try writeEscapedHeader(w, recipient);
                try w.writeAll(MESSAGE_TOKEN);
                try w.writeAll(body);
                try seg.add(mi, .assistant, lo, out.items.len);
                if (!leave_open) {
                    try w.writeAll(if (end_turn) EOT_TOKEN else EOM_TOKEN);
                }
            }
        }
    }

    // 5. Generation prompt
    if (opts.add_generation_prompt and !opts.continue_final_message) {
        if (eff_enable_thinking) {
            try w.writeAll(START_TOKEN ++ "assistant");
        } else {
            try w.writeAll(START_TOKEN ++ "assistant to=user" ++ MESSAGE_TOKEN);
        }
    }

    return out.toOwnedSlice();
}

/// Convenience wrapper accepting raw JSON strings for `messages` (and optional `tools`).
pub fn renderChatPromptFromJson(
    allocator: std.mem.Allocator,
    messages_json: []const u8,
    tools_json: ?[]const u8,
    opts: RenderOptions,
) ![]u8 {
    var parsed_msgs = try std.json.parseFromSlice(std.json.Value, allocator, messages_json, .{});
    defer parsed_msgs.deinit();
    if (parsed_msgs.value != .array) return error.InvalidMessagesJson;

    var parsed_tools: ?std.json.Parsed(std.json.Value) = null;
    defer if (parsed_tools) |pt| pt.deinit();

    var eff_opts = opts;
    if (tools_json) |tj| {
        const pt = try std.json.parseFromSlice(std.json.Value, allocator, tj, .{});
        if (pt.value != .array) {
            pt.deinit();
            return error.InvalidToolsJson;
        }
        parsed_tools = pt;
        eff_opts.tools = pt.value.array.items;
    }

    return renderChatPrompt(allocator, parsed_msgs.value.array.items, eff_opts);
}

// =============================================================================
// Structured Output Types (OpenAI & Anthropic Ready)
// =============================================================================

pub const SegmentKind = enum {
    self,
    commentary,
    tool,
    user,
};

pub const ParsedToolCall = struct {
    id: []u8,
    name: []u8,
    arguments_json: []u8,

    pub fn deinit(self: ParsedToolCall, allocator: std.mem.Allocator) void {
        allocator.free(self.id);
        allocator.free(self.name);
        allocator.free(self.arguments_json);
    }

    /// Writes OpenAI `tool_calls[]` element:
    /// `{"id":"...","type":"function","function":{"name":"...","arguments":"..."}}`
    pub fn writeOpenAiJson(self: ParsedToolCall, w: anytype) !void {
        try w.writeAll("{\"id\":");
        try std.json.stringify(self.id, .{}, w);
        try w.writeAll(",\"type\":\"function\",\"function\":{\"name\":");
        try std.json.stringify(self.name, .{}, w);
        try w.writeAll(",\"arguments\":");
        try std.json.stringify(self.arguments_json, .{}, w);
        try w.writeAll("}}");
    }

    /// Writes Anthropic `content[]` `tool_use` block:
    /// `{"type":"tool_use","id":"...","name":"...","input":{...}}`
    pub fn writeAnthropicToolUseJson(
        self: ParsedToolCall,
        allocator: std.mem.Allocator,
        w: anytype,
    ) !void {
        try w.writeAll("{\"type\":\"tool_use\",\"id\":");
        try std.json.stringify(self.id, .{}, w);
        try w.writeAll(",\"name\":");
        try std.json.stringify(self.name, .{}, w);
        try w.writeAll(",\"input\":");
        const trimmed = trimAsciiWs(self.arguments_json);
        if (trimmed.len >= 2 and trimmed[0] == '{' and trimmed[trimmed.len - 1] == '}') {
            if (std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{})) |chk| {
                defer chk.deinit();
                if (chk.value == .object) {
                    try w.writeAll(trimmed);
                } else {
                    try w.writeAll("{}");
                }
            } else |_| {
                try w.writeAll("{}");
            }
        } else {
            try w.writeAll("{}");
        }
        try w.writeByte('}');
    }
};

pub const ParsedAssistant = struct {
    allocator: std.mem.Allocator,
    reasoning: ?[]u8,
    commentary: ?[]u8,
    content: []u8,
    tool_calls: []ParsedToolCall,

    pub fn deinit(self: *ParsedAssistant) void {
        if (self.reasoning) |r| self.allocator.free(r);
        if (self.commentary) |c| self.allocator.free(c);
        self.allocator.free(self.content);
        for (self.tool_calls) |tc| tc.deinit(self.allocator);
        self.allocator.free(self.tool_calls);
    }

    /// Writes OpenAI chat completion `message` JSON object.
    pub fn writeOpenAiMessageJson(self: *const ParsedAssistant, w: anytype) !void {
        try w.writeAll("{\"role\":\"assistant\"");
        if (self.reasoning) |r| {
            if (r.len > 0) {
                try w.writeAll(",\"reasoning_content\":");
                try std.json.stringify(r, .{}, w);
            }
        }
        const combined_has_text = self.content.len > 0 or (self.commentary != null and self.commentary.?.len > 0);
        if (combined_has_text) {
            var txt = std.ArrayList(u8).init(self.allocator);
            defer txt.deinit();
            if (self.commentary) |c| try txt.appendSlice(c);
            try txt.appendSlice(self.content);
            try w.writeAll(",\"content\":");
            try std.json.stringify(txt.items, .{}, w);
        } else if (self.tool_calls.len > 0) {
            try w.writeAll(",\"content\":null");
        } else {
            try w.writeAll(",\"content\":\"\"");
        }
        if (self.tool_calls.len > 0) {
            try w.writeAll(",\"tool_calls\":[");
            for (self.tool_calls, 0..) |tc, idx| {
                if (idx > 0) try w.writeByte(',');
                try tc.writeOpenAiJson(w);
            }
            try w.writeByte(']');
        }
        try w.writeByte('}');
    }

    /// Writes Anthropic Messages API `content` blocks JSON array
    /// (`thinking`, `text`, `tool_use`).
    pub fn writeAnthropicContentBlocksJson(self: *const ParsedAssistant, w: anytype) !void {
        try w.writeByte('[');
        var first = true;
        if (self.reasoning) |r| {
            if (r.len > 0) {
                first = false;
                try w.writeAll("{\"type\":\"thinking\",\"thinking\":");
                try std.json.stringify(r, .{}, w);
                try w.writeByte('}');
            }
        }
        if (self.commentary) |c| {
            if (c.len > 0) {
                if (!first) try w.writeByte(',');
                first = false;
                try w.writeAll("{\"type\":\"text\",\"text\":");
                try std.json.stringify(c, .{}, w);
                try w.writeByte('}');
            }
        }
        for (self.tool_calls) |tc| {
            if (!first) try w.writeByte(',');
            first = false;
            try tc.writeAnthropicToolUseJson(self.allocator, w);
        }
        if (self.content.len > 0 or first) {
            if (!first) try w.writeByte(',');
            try w.writeAll("{\"type\":\"text\",\"text\":");
            try std.json.stringify(self.content, .{}, w);
            try w.writeByte('}');
        }
        try w.writeByte(']');
    }
};

// =============================================================================
// ATEM Function Call Parser (Inverse of `render_atem`)
// =============================================================================

fn findToolParamType(
    tools: ?[]const std.json.Value,
    fname: []const u8,
    pname: []const u8,
) ?[]const u8 {
    const tlist = tools orelse return null;
    for (tlist) |tv| {
        if (tv != .object) continue;
        const to = tv.object;
        const ttype = getStringField(to, "type") orelse "";
        if (std.mem.eql(u8, ttype, "namespace")) {
            const ns_name = getStringField(to, "name") orelse continue;
            if (!std.mem.startsWith(u8, fname, ns_name)) continue;
            if (fname.len <= ns_name.len or fname[ns_name.len] != '.') continue;
            const sub_name = fname[ns_name.len + 1 ..];
            const members = if (to.get("tools")) |mv| (if (mv == .array) mv.array.items else continue) else continue;
            for (members) |m| {
                if (m != .object) continue;
                const mfn = if (m.object.get("function")) |fv| (if (fv == .object) fv.object else m.object) else m.object;
                const mn = getStringField(mfn, "name") orelse continue;
                if (!std.mem.eql(u8, mn, sub_name)) continue;
                if (lookupParamTypeInFnObj(mfn, pname)) |t| return t;
            }
        } else {
            const fn_obj = if (to.get("function")) |fv| (if (fv == .object) fv.object else to) else to;
            const fn_n = getStringField(fn_obj, "name") orelse continue;
            if (!std.mem.eql(u8, fn_n, fname)) continue;
            if (lookupParamTypeInFnObj(fn_obj, pname)) |t| return t;
        }
    }
    return null;
}

fn extractSingleSchemaType(def_obj: std.json.ObjectMap, depth: usize) ?[]const u8 {
    if (depth > 8) return null;
    if (def_obj.get("type")) |tv| {
        switch (tv) {
            .string => |s| return s,
            .array => |arr| {
                var non_null: ?[]const u8 = null;
                for (arr.items) |item| {
                    if (item != .string) return null;
                    if (std.mem.eql(u8, item.string, "null")) continue;
                    if (non_null != null) return null;
                    non_null = item.string;
                }
                return non_null;
            },
            else => return null,
        }
    }
    inline for ([_][]const u8{ "anyOf", "oneOf" }) |comb_key| {
        if (def_obj.get(comb_key)) |cv| {
            if (cv != .array or cv.array.items.len == 0) return null;
            var non_null_branch: ?std.json.ObjectMap = null;
            for (cv.array.items) |sub| {
                if (sub != .object) return null;
                if (sub.object.get("type")) |tv| {
                    if (tv == .string and std.mem.eql(u8, tv.string, "null")) continue;
                }
                if (non_null_branch != null) return null;
                non_null_branch = sub.object;
            }
            const branch = non_null_branch orelse return null;
            return extractSingleSchemaType(branch, depth + 1);
        }
    }
    return null;
}

fn lookupParamTypeInFnObj(fn_obj: std.json.ObjectMap, pname: []const u8) ?[]const u8 {
    const params_v = fn_obj.get("parameters") orelse fn_obj.get("input_schema") orelse return null;
    if (params_v != .object) return null;
    const props_v = params_v.object.get("properties") orelse return null;
    if (props_v != .object) return null;
    const pdef_v = props_v.object.get(pname) orelse return null;
    if (pdef_v != .object) return null;
    return extractSingleSchemaType(pdef_v.object, 0);
}

/// Validates RFC 8259 JSON number grammar with NO leading/trailing whitespace.
/// Rejects leading zeros like `007` or `02138` so postal codes / IDs stay strings.
fn isExactJsonNumber(s: []const u8) bool {
    if (s.len == 0) return false;
    var i: usize = 0;
    if (s[i] == '-') {
        i += 1;
        if (i >= s.len) return false;
    }
    if (s[i] == '0') {
        i += 1;
    } else if (s[i] >= '1' and s[i] <= '9') {
        i += 1;
        while (i < s.len and s[i] >= '0' and s[i] <= '9') : (i += 1) {}
    } else {
        return false;
    }
    if (i < s.len and s[i] == '.') {
        i += 1;
        if (i >= s.len or s[i] < '0' or s[i] > '9') return false;
        while (i < s.len and s[i] >= '0' and s[i] <= '9') : (i += 1) {}
    }
    if (i < s.len and (s[i] == 'e' or s[i] == 'E')) {
        i += 1;
        if (i < s.len and (s[i] == '+' or s[i] == '-')) i += 1;
        if (i >= s.len or s[i] < '0' or s[i] > '9') return false;
        while (i < s.len and s[i] >= '0' and s[i] <= '9') : (i += 1) {}
    }
    return i == s.len;
}

fn writeDecodedAtemParamValue(
    allocator: std.mem.Allocator,
    w: anytype,
    val: []const u8,
    schema_type: ?[]const u8,
) !void {
    const force_string = schema_type != null and std.mem.eql(u8, schema_type.?, "string");
    if (force_string) {
        try std.json.stringify(val, .{}, w);
        return;
    }

    // Exact booleans & null (untrimmed so `" true "` remains a string unless schema forces bool)
    if (std.mem.eql(u8, val, "true") or std.mem.eql(u8, val, "false") or std.mem.eql(u8, val, "null")) {
        try w.writeAll(val);
        return;
    }

    // Exact RFC 8259 JSON number (no surrounding whitespace, no leading zeros)
    if (isExactJsonNumber(val)) {
        try w.writeAll(val);
        return;
    }

    // JSON object or array
    const trimmed = trimAsciiWs(val);
    if (trimmed.len >= 2 and ((trimmed[0] == '{' and trimmed[trimmed.len - 1] == '}') or
        (trimmed[0] == '[' and trimmed[trimmed.len - 1] == ']')))
    {
        if (std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{ .parse_numbers = false })) |parsed| {
            defer parsed.deinit();
            if (parsed.value == .object or parsed.value == .array) {
                try std.json.stringify(parsed.value, .{}, w);
                return;
            }
        } else |_| {}
    }

    // Schema-guided fallback for scalar types with surrounding whitespace
    if (schema_type) |st| {
        const expect_bool = std.mem.eql(u8, st, "boolean");
        const expect_num = std.mem.eql(u8, st, "integer") or std.mem.eql(u8, st, "number");
        if (expect_bool and (std.mem.eql(u8, trimmed, "true") or std.mem.eql(u8, trimmed, "false"))) {
            try w.writeAll(trimmed);
            return;
        }
        if (expect_num and isExactJsonNumber(trimmed)) {
            try w.writeAll(trimmed);
            return;
        }
    }

    // Default: exact string (spaces and newlines preserved verbatim!)
    try std.json.stringify(val, .{}, w);
}

const AttrExtract = struct {
    raw_value: []const u8,
    tag_end: usize, // index right after '>'
    self_closing: bool,
};

/// Parses `name="..."` (or `name='...'`) inside an opening tag starting at `attr_start`
/// (right after `<atem:invoke` or `<atem:parameter`).
fn extractTagNameAttr(buf: []const u8, attr_start: usize) ?AttrExtract {
    var i = attr_start;
    var found_val: ?[]const u8 = null;

    while (i < buf.len) {
        while (i < buf.len and (buf[i] == ' ' or buf[i] == '\t' or buf[i] == '\r' or buf[i] == '\n')) : (i += 1) {}
        if (i >= buf.len) return null;
        if (buf[i] == '>') {
            return .{
                .raw_value = found_val orelse "",
                .tag_end = i + 1,
                .self_closing = false,
            };
        }
        if (buf[i] == '/' and i + 1 < buf.len and buf[i + 1] == '>') {
            return .{
                .raw_value = found_val orelse "",
                .tag_end = i + 2,
                .self_closing = true,
            };
        }

        // Parse attribute name
        const key_start = i;
        while (i < buf.len and buf[i] != '=' and buf[i] != '>' and buf[i] != ' ' and buf[i] != '\t' and buf[i] != '\r' and buf[i] != '\n') : (i += 1) {}
        const key = buf[key_start..i];
        while (i < buf.len and (buf[i] == ' ' or buf[i] == '\t' or buf[i] == '\r' or buf[i] == '\n')) : (i += 1) {}
        if (i >= buf.len or buf[i] != '=') {
            // Skip malformed token until '>' or whitespace
            while (i < buf.len and buf[i] != '>' and buf[i] != ' ' and buf[i] != '\t' and buf[i] != '\r' and buf[i] != '\n') : (i += 1) {}
            continue;
        }
        i += 1; // skip '='
        while (i < buf.len and (buf[i] == ' ' or buf[i] == '\t' or buf[i] == '\r' or buf[i] == '\n')) : (i += 1) {}
        if (i >= buf.len) return null;

        var val_slice: []const u8 = "";
        if (buf[i] == '"' or buf[i] == '\'') {
            const quote = buf[i];
            i += 1;
            const vstart = i;
            const vend = std.mem.indexOfScalarPos(u8, buf, i, quote) orelse return null;
            val_slice = buf[vstart..vend];
            i = vend + 1;
        } else {
            const vstart = i;
            while (i < buf.len and buf[i] != '>' and buf[i] != ' ' and buf[i] != '\t' and buf[i] != '\r' and buf[i] != '\n') : (i += 1) {}
            val_slice = buf[vstart..i];
        }

        if (std.mem.eql(u8, key, "name")) {
            found_val = val_slice;
        }
    }
    return null;
}

pub fn isToolNameAllowed(allowed_tools: ?[]const []const u8, name: []const u8) bool {
    const allow = allowed_tools orelse return true;
    for (allow) |a| {
        if (std.mem.eql(u8, a, name)) return true;
    }
    return false;
}

fn isDeclaredToolOrFallbackAllowed(
    tools: ?[]const std.json.Value,
    allowed_tools: ?[]const []const u8,
    fallback_name: []const u8,
) bool {
    if (fallback_name.len == 0 or std.mem.eql(u8, fallback_name, "tool")) return false;
    if (!isToolNameAllowed(allowed_tools, fallback_name)) return false;
    const tlist = tools orelse return true;
    if (tlist.len == 0) return true;
    for (tlist) |tv| {
        if (tv != .object) continue;
        const to = tv.object;
        const ttype = getStringField(to, "type") orelse "";
        if (std.mem.eql(u8, ttype, "namespace")) {
            const ns_name = getStringField(to, "name") orelse continue;
            if (!std.mem.startsWith(u8, fallback_name, ns_name)) continue;
            if (fallback_name.len <= ns_name.len or fallback_name[ns_name.len] != '.') continue;
            const sub_name = fallback_name[ns_name.len + 1 ..];
            const members = if (to.get("tools")) |mv| (if (mv == .array) mv.array.items else continue) else continue;
            for (members) |m| {
                if (m != .object) continue;
                const mfn = if (m.object.get("function")) |fv| (if (fv == .object) fv.object else m.object) else m.object;
                const mn = getStringField(mfn, "name") orelse continue;
                if (std.mem.eql(u8, mn, sub_name)) return true;
            }
        } else {
            const fn_obj = if (to.get("function")) |fv| (if (fv == .object) fv.object else to) else to;
            const fn_n = getStringField(fn_obj, "name") orelse continue;
            if (std.mem.eql(u8, fn_n, fallback_name)) return true;
        }
    }
    return false;
}

fn isAtTagBoundary(buf: []const u8, after_tag: usize) bool {
    if (after_tag >= buf.len) return true;
    const c = buf[after_tag];
    return c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == '>' or c == '/';
}

/// Parses `<atem:parameter name="...">...</atem:parameter>` entries inside `body` into `aw`
/// (without outer braces). Returns `null` if any parameter tag is malformed, unclosed, or
/// has an empty name; otherwise returns the count of valid parameters written.
fn parseAtemParamsIntoJson(
    allocator: std.mem.Allocator,
    body: []const u8,
    fname: []const u8,
    tools: ?[]const std.json.Value,
    aw: anytype,
) !?usize {
    const param_open = "<atem:parameter";
    const param_close = "</atem:parameter>";

    var param_count: usize = 0;
    var pcur: usize = 0;
    while (std.mem.indexOfPos(u8, body, pcur, param_open)) |ppos| {
        const p_after = ppos + param_open.len;
        if (!isAtTagBoundary(body, p_after)) {
            pcur = p_after;
            continue;
        }
        const pattr = extractTagNameAttr(body, p_after) orelse return null;
        const pname = try unescapeXmlAlloc(allocator, pattr.raw_value);
        defer allocator.free(pname);

        var raw_val: []const u8 = "";
        if (pattr.self_closing) {
            pcur = pattr.tag_end;
        } else {
            const pend = std.mem.indexOfPos(u8, body, pattr.tag_end, param_close) orelse return null;
            raw_val = body[pattr.tag_end..pend];
            pcur = pend + param_close.len;
        }

        if (pname.len == 0) return null;

        // Meta's ATEM spec: parameter bodies are raw verbatim text (NOT XML-escaped);
        // only XML `name="..."` attribute values are XML-unescaped above.
        if (param_count > 0) try aw.writeByte(',');
        param_count += 1;
        try std.json.stringify(pname, .{}, aw);
        try aw.writeByte(':');

        const schema_type = findToolParamType(tools, fname, pname);
        try writeDecodedAtemParamValue(allocator, aw, raw_val, schema_type);
    }

    return param_count;
}

/// Parses one or more `<atem:invoke name="...">...</atem:invoke>` blocks from an
/// assistant tool-call payload (typically wrapped in `<atem:function_calls>...</atem:function_calls>`).
/// Also recovers complete `<atem:function_calls>...</atem:function_calls>` blocks that omit the
/// `<atem:invoke>` wrapper and place `<atem:parameter>` tags directly inside when `fallback_name`
/// identifies the tool (seen on RTX 3090 sm_86 parallel tool calls).
/// Appends parsed `ParsedToolCall` entries to `out` and returns the number of calls appended.
pub fn parseAtemFunctionCalls(
    allocator: std.mem.Allocator,
    payload: []const u8,
    fallback_name: []const u8,
    req_tag: []const u8,
    start_idx: usize,
    tools: ?[]const std.json.Value,
    out: *std.ArrayList(ParsedToolCall),
) !usize {
    return parseAtemFunctionCallsEx(allocator, payload, fallback_name, req_tag, start_idx, tools, null, out);
}

pub fn parseAtemFunctionCallsEx(
    allocator: std.mem.Allocator,
    payload: []const u8,
    fallback_name: []const u8,
    req_tag: []const u8,
    start_idx: usize,
    tools: ?[]const std.json.Value,
    allowed_tools: ?[]const []const u8,
    out: *std.ArrayList(ParsedToolCall),
) !usize {
    const invoke_open = "<atem:invoke";
    const invoke_close = "</atem:invoke>";
    const fc_open = "<atem:function_calls";
    const fc_close = "</atem:function_calls>";

    var emitted: usize = 0;
    var cursor: usize = 0;

    while (std.mem.indexOfPos(u8, payload, cursor, invoke_open)) |inv_pos| {
        const after_tag = inv_pos + invoke_open.len;
        if (!isAtTagBoundary(payload, after_tag)) {
            cursor = after_tag;
            continue;
        }

        const inv_attr = extractTagNameAttr(payload, after_tag) orelse break;
        const fname = if (inv_attr.raw_value.len > 0)
            try unescapeXmlAlloc(allocator, inv_attr.raw_value)
        else
            try allocator.dupe(u8, fallback_name);
        errdefer allocator.free(fname);

        var body: []const u8 = "";
        var invoke_unclosed = false;
        if (inv_attr.self_closing) {
            cursor = inv_attr.tag_end;
        } else if (std.mem.indexOfPos(u8, payload, inv_attr.tag_end, invoke_close)) |inv_end| {
            body = payload[inv_attr.tag_end..inv_end];
            cursor = inv_end + invoke_close.len;
        } else {
            // Truncated mid-invoke: reject rather than silently emitting partial tool arguments!
            invoke_unclosed = true;
            body = payload[inv_attr.tag_end..];
            cursor = payload.len;
        }

        var args_json = std.ArrayList(u8).init(allocator);
        errdefer args_json.deinit();
        const aw = args_json.writer();
        try aw.writeByte('{');
        const param_count = try parseAtemParamsIntoJson(allocator, body, fname, tools, aw);
        try aw.writeByte('}');

        // Reject any invoke containing malformed/unclosed `<atem:parameter>`, unclosed `<atem:invoke>`,
        // or a tool name excluded by `allowed_tools` (defense-in-depth post-parse filtering!).
        if (param_count == null or invoke_unclosed or fname.len == 0 or !isToolNameAllowed(allowed_tools, fname)) {
            allocator.free(fname);
            args_json.deinit();
            continue;
        }

        const tc_idx = start_idx + emitted;
        const id = try std.fmt.allocPrint(allocator, "call_{s}_{d}", .{ req_tag, tc_idx });
        errdefer allocator.free(id);

        try out.append(.{
            .id = id,
            .name = fname,
            .arguments_json = try args_json.toOwnedSlice(),
        });
        emitted += 1;
    }

    if (emitted == 0 and
        std.mem.indexOf(u8, payload, invoke_open) == null and
        isDeclaredToolOrFallbackAllowed(tools, allowed_tools, fallback_name))
    {
        var fc_cur: usize = 0;
        while (std.mem.indexOfPos(u8, payload, fc_cur, fc_open)) |fc_pos| {
            const after_fc = fc_pos + fc_open.len;
            if (!isAtTagBoundary(payload, after_fc)) {
                fc_cur = after_fc;
                continue;
            }
            const fc_attr = extractTagNameAttr(payload, after_fc) orelse break;
            if (fc_attr.self_closing) {
                fc_cur = fc_attr.tag_end;
                continue;
            }
            const fc_end = std.mem.indexOfPos(u8, payload, fc_attr.tag_end, fc_close) orelse break;
            const body = payload[fc_attr.tag_end..fc_end];
            fc_cur = fc_end + fc_close.len;

            const fname = try allocator.dupe(u8, fallback_name);
            errdefer allocator.free(fname);

            var args_json = std.ArrayList(u8).init(allocator);
            errdefer args_json.deinit();
            const aw = args_json.writer();
            try aw.writeByte('{');
            const param_count = try parseAtemParamsIntoJson(allocator, body, fname, tools, aw);
            try aw.writeByte('}');

            if (param_count == null or param_count.? == 0) {
                allocator.free(fname);
                args_json.deinit();
                continue;
            }

            const tc_idx = start_idx + emitted;
            const id = try std.fmt.allocPrint(allocator, "call_{s}_{d}", .{ req_tag, tc_idx });
            errdefer allocator.free(id);

            try out.append(.{
                .id = id,
                .name = fname,
                .arguments_json = try args_json.toOwnedSlice(),
            });
            emitted += 1;
        }
    }

    return emitted;
}

// =============================================================================
// Incremental Streaming Multi-Recipient Parser (`GlimmerStreamParser`)
// =============================================================================

pub const AtemStreamState = enum {
    outside_invoke,
    in_invoke_seek_param,
    in_param_string_streaming,
    in_param_typed_buffering,
};

/// Writes JSON string interior escaping (without outer quotes) for incremental tool-call streaming.
pub fn writeJsonEscapedFragment(w: anytype, s: []const u8) !void {
    for (s) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            0x08 => try w.writeAll("\\b"),
            0x0c => try w.writeAll("\\f"),
            else => {
                if (c < 0x20) {
                    try w.print("\\u{x:0>4}", .{c});
                } else {
                    try w.writeByte(c);
                }
            },
        }
    }
}

/// Returns `true` iff `s` could still turn into a JSON bool/null/number/object/array
/// when untyped (`schema_type == null`). Returns `false` as soon as `s` is proven to
/// serialize as a JSON string, allowing large untyped coding-agent strings to stream immediately.
fn couldBeNonStringJson(s: []const u8) bool {
    if (s.len == 0) return true;
    var i: usize = 0;
    while (i < s.len and (s[i] == ' ' or s[i] == '\t' or s[i] == '\r' or s[i] == '\n')) : (i += 1) {}
    if (i == s.len) return s.len < 64;
    if (s[i] == '{' or s[i] == '[') return s.len < 65536;
    if (i > 0) return false; // Leading whitespace without '{'/'[' always serializes as a JSON string.
    if (s.len <= 5 and (std.mem.startsWith(u8, "true", s) or
        std.mem.startsWith(u8, "false", s) or
        std.mem.startsWith(u8, "null", s)))
    {
        return true;
    }
    if (s.len <= 64 and (s[0] == '-' or (s[0] >= '0' and s[0] <= '9'))) {
        for (s) |c| {
            const ok = (c >= '0' and c <= '9') or c == '-' or c == '+' or c == '.' or c == 'e' or c == 'E';
            if (!ok) return false;
        }
        return true;
    }
    return false;
}

pub const ParserOptions = struct {
    req_tag: []const u8 = "glimmer",
    /// Set to `true` when `enable_thinking == false` and the prompt ended with
    /// `<|start|>assistant to=user<|message|>`.
    prefilled_user: bool = false,
    /// Set to `true` when continuing an open `<|start|>assistant to=self<|message|>...` prefix.
    prefilled_self: bool = false,
    /// Optional tool definitions for schema-aware ATEM parameter typing.
    tools: ?[]const std.json.Value = null,
    /// Optional defense-in-depth subset of allowed tool names; disallowed invokes are dropped cleanly.
    allowed_tools: ?[]const []const u8 = null,
};

pub const GlimmerStreamParser = struct {
    const Mode = enum {
        expect_header,
        body_self,
        body_commentary,
        body_tool_pending,
        body_tool,
        body_user,
        done,
    };

    const HeaderCheck = union(enum) {
        need_more,
        not_a_header,
        turn_end: usize,
        skip_marker: usize,
        complete: struct {
            recipient_start: usize,
            recipient_end: usize,
            header_len: usize,
        },
    };

    const MAX_HEADER_BYTES: usize = 512;
    pub const MAX_TOOL_BUF_BYTES: usize = 2 * 1024 * 1024; // 2 MiB cap against runaway tool payloads
    const TOOL_OVERFLOW_TAIL_BYTES: usize = 64;
    const MAX_CTRL_OVERLAP: usize = EOS_TOKEN.len - 1; // "<|end_of_text|>".len - 1 == 14

    const BODY_MARKERS = [_][]const u8{
        EOM_TOKEN,
        EOT_TOKEN,
        EOS_TOKEN,
        START_TOKEN,
    };

    allocator: std.mem.Allocator,
    req_tag: []const u8,
    tools: ?[]const std.json.Value,
    allowed_tools: ?[]const []const u8 = null,
    mode: Mode,
    header_buf: std.ArrayList(u8),
    body_buf: std.ArrayList(u8),
    tool_buf: std.ArrayList(u8),
    tool_buf_overflow: bool = false,
    tool_scan_pos: usize = 0,
    recipient_buf: std.ArrayList(u8),
    tok_scratch: std.ArrayList(u8),
    pending_scratch: std.ArrayList(u8),
    tail_scratch: std.ArrayList(u8),
    utf8_dec: glimmer_tok.StreamingDecoder,
    segments_seen: usize = 0,
    tool_count: usize = 0,
    // Incremental ATEM streaming state (Wave 7 P0-4)
    atem_state: AtemStreamState = .outside_invoke,
    atem_parse_pos: usize = 0,
    atem_active_call_idx: usize = 0,
    atem_param_count: usize = 0,
    atem_emitted_any_invoke: bool = false,
    atem_suppress_cur_invoke: bool = false,
    atem_cur_fn: std.ArrayList(u8),
    atem_cur_param: std.ArrayList(u8),
    atem_cur_schema_type: ?[]const u8 = null,
    atem_json_scratch: std.ArrayList(u8),

    pub fn init(allocator: std.mem.Allocator, opts: ParserOptions) GlimmerStreamParser {
        return .{
            .allocator = allocator,
            .req_tag = opts.req_tag,
            .tools = opts.tools,
            .allowed_tools = opts.allowed_tools,
            .mode = if (opts.prefilled_user) .body_user else if (opts.prefilled_self) .body_self else .expect_header,
            .header_buf = std.ArrayList(u8).init(allocator),
            .body_buf = std.ArrayList(u8).init(allocator),
            .tool_buf = std.ArrayList(u8).init(allocator),
            .tool_scan_pos = 0,
            .recipient_buf = std.ArrayList(u8).init(allocator),
            .tok_scratch = std.ArrayList(u8).init(allocator),
            .pending_scratch = std.ArrayList(u8).init(allocator),
            .tail_scratch = std.ArrayList(u8).init(allocator),
            .utf8_dec = glimmer_tok.StreamingDecoder.init(allocator),
            .segments_seen = if (opts.prefilled_user or opts.prefilled_self) 1 else 0,
            .tool_count = 0,
            .atem_cur_fn = std.ArrayList(u8).init(allocator),
            .atem_cur_param = std.ArrayList(u8).init(allocator),
            .atem_json_scratch = std.ArrayList(u8).init(allocator),
        };
    }

    pub fn deinit(self: *GlimmerStreamParser) void {
        self.header_buf.deinit();
        self.body_buf.deinit();
        self.tool_buf.deinit();
        self.recipient_buf.deinit();
        self.tok_scratch.deinit();
        self.pending_scratch.deinit();
        self.tail_scratch.deinit();
        self.utf8_dec.deinit();
        self.atem_cur_fn.deinit();
        self.atem_cur_param.deinit();
        self.atem_json_scratch.deinit();
    }

    fn resetAtemStreamState(self: *GlimmerStreamParser) void {
        self.atem_state = .outside_invoke;
        self.atem_parse_pos = 0;
        self.atem_active_call_idx = 0;
        self.atem_param_count = 0;
        self.atem_emitted_any_invoke = false;
        self.atem_suppress_cur_invoke = false;
        self.atem_cur_fn.clearRetainingCapacity();
        self.atem_cur_param.clearRetainingCapacity();
        self.atem_cur_schema_type = null;
        self.atem_json_scratch.clearRetainingCapacity();
    }

    pub fn reset(self: *GlimmerStreamParser, prefilled_user: bool) void {
        self.mode = if (prefilled_user) .body_user else .expect_header;
        self.header_buf.clearRetainingCapacity();
        self.body_buf.clearRetainingCapacity();
        self.tool_buf.clearRetainingCapacity();
        self.tool_buf_overflow = false;
        self.tool_scan_pos = 0;
        self.recipient_buf.clearRetainingCapacity();
        self.tok_scratch.clearRetainingCapacity();
        self.pending_scratch.clearRetainingCapacity();
        self.tail_scratch.clearRetainingCapacity();
        self.utf8_dec.reset();
        self.segments_seen = if (prefilled_user) 1 else 0;
        self.tool_count = 0;
        self.resetAtemStreamState();
    }

    pub fn isDone(self: *const GlimmerStreamParser) bool {
        return self.mode == .done;
    }

    pub fn toolCount(self: *const GlimmerStreamParser) usize {
        return self.tool_count;
    }

    pub fn currentKind(self: *const GlimmerStreamParser) ?SegmentKind {
        return switch (self.mode) {
            .body_self => .self,
            .body_commentary => .commentary,
            .body_tool => .tool,
            .body_user => .user,
            .expect_header, .body_tool_pending, .done => null,
        };
    }

    pub fn currentRecipient(self: *const GlimmerStreamParser) []const u8 {
        if (self.recipient_buf.items.len > 0) return self.recipient_buf.items;
        return switch (self.mode) {
            .body_self => "self",
            .body_commentary => "commentary",
            .body_user => "user",
            else => "",
        };
    }

    /// Returns length of the longest prefix of `s` that ends on a complete UTF-8 boundary.
    /// Holds back at most 3 trailing bytes if they form an incomplete multi-byte code point.
    fn utf8CompletePrefixLen(s: []const u8) usize {
        if (s.len == 0) return 0;
        if (s[s.len - 1] < 0x80) return s.len;

        // Walk back over trailing UTF-8 continuation bytes (10xxxxxx), at most 3 bytes.
        var start = s.len - 1;
        var cont_count: usize = 0;
        while (start > 0 and (s[start] & 0xC0) == 0x80 and cont_count < 3) {
            start -= 1;
            cont_count += 1;
        }
        const lead = s[start];
        const expected: usize = if ((lead & 0xE0) == 0xC0)
            2
        else if ((lead & 0xF0) == 0xE0)
            3
        else if ((lead & 0xF8) == 0xF0)
            4
        else
            return s.len; // Not a valid lead byte; do not stall.

        const avail = s.len - start;
        if (avail < expected) return start;
        return s.len;
    }

    fn isProperPrefixOfAny(s: []const u8, candidates: []const []const u8) bool {
        for (candidates) |cand| {
            if (s.len < cand.len and std.mem.startsWith(u8, cand, s)) return true;
        }
        return false;
    }

    fn classifyHeader(buf: []const u8) HeaderCheck {
        var i: usize = 0;
        while (i < buf.len and (buf[i] == ' ' or buf[i] == '\t' or buf[i] == '\r' or buf[i] == '\n')) : (i += 1) {}
        if (i == buf.len) {
            return if (buf.len > MAX_HEADER_BYTES) .not_a_header else .need_more;
        }

        // Optional leading `<|start|>` or immediate turn-end / eom token
        var saw_start = false;
        if (buf[i] == '<') {
            const rem = buf[i..];
            if (std.mem.startsWith(u8, rem, EOT_TOKEN)) {
                return .{ .turn_end = i + EOT_TOKEN.len };
            }
            if (std.mem.startsWith(u8, rem, EOS_TOKEN)) {
                return .{ .turn_end = i + EOS_TOKEN.len };
            }
            if (std.mem.startsWith(u8, rem, EOM_TOKEN)) {
                return .{ .skip_marker = i + EOM_TOKEN.len };
            }
            if (std.mem.startsWith(u8, rem, START_TOKEN)) {
                saw_start = true;
                i += START_TOKEN.len;
                while (i < buf.len and (buf[i] == ' ' or buf[i] == '\t')) : (i += 1) {}
                if (i == buf.len) return .need_more;
            } else if (isProperPrefixOfAny(rem, &BODY_MARKERS)) {
                return .need_more;
            } else {
                return .not_a_header;
            }
        }

        // Optional `assistant` role name
        {
            const rem = buf[i..];
            if (std.mem.startsWith(u8, rem, "assistant")) {
                if (rem.len == "assistant".len) return .need_more;
                const next_c = rem["assistant".len];
                if (next_c == ' ' or next_c == '\t') {
                    i += "assistant".len;
                    while (i < buf.len and (buf[i] == ' ' or buf[i] == '\t')) : (i += 1) {}
                    if (i == buf.len) return .need_more;
                } else if (next_c == '<') {
                    i += "assistant".len;
                } else {
                    return .not_a_header;
                }
            } else if (rem.len < "assistant".len and std.mem.startsWith(u8, "assistant", rem)) {
                return .need_more;
            }
        }

        // Check immediate `<|eot|>`, `<|end_of_text|>`, or `<|message|>` after `<|start|>assistant`
        const rem2 = buf[i..];
        if (rem2.len == 0) return .need_more;
        if (rem2[0] == '<') {
            if (std.mem.startsWith(u8, rem2, EOT_TOKEN)) {
                return .{ .turn_end = i + EOT_TOKEN.len };
            }
            if (std.mem.startsWith(u8, rem2, EOS_TOKEN)) {
                return .{ .turn_end = i + EOS_TOKEN.len };
            }
            if (saw_start and std.mem.startsWith(u8, rem2, MESSAGE_TOKEN)) {
                return .{ .complete = .{
                    .recipient_start = i,
                    .recipient_end = i,
                    .header_len = i + MESSAGE_TOKEN.len,
                } };
            }
            const end_cands = [_][]const u8{ EOT_TOKEN, EOS_TOKEN, MESSAGE_TOKEN };
            if (isProperPrefixOfAny(rem2, &end_cands)) return .need_more;
            return .not_a_header;
        }

        // Require `to=<recipient><|message|>`
        if (std.mem.startsWith(u8, rem2, "to=")) {
            const rstart = i + 3;
            var p = rstart;
            while (p < buf.len) : (p += 1) {
                const c = buf[p];
                if (c == '\r' or c == '\n') return .not_a_header;
                if (c == '<') {
                    const tail = buf[p..];
                    if (std.mem.startsWith(u8, tail, MESSAGE_TOKEN)) {
                        return .{ .complete = .{
                            .recipient_start = rstart,
                            .recipient_end = p,
                            .header_len = p + MESSAGE_TOKEN.len,
                        } };
                    }
                    if (tail.len < MESSAGE_TOKEN.len and std.mem.startsWith(u8, MESSAGE_TOKEN, tail)) {
                        return .need_more;
                    }
                    return .not_a_header;
                }
            }
            if (buf.len > MAX_HEADER_BYTES) return .not_a_header;
            return .need_more;
        }

        if (rem2.len < 3 and std.mem.startsWith(u8, "to=", rem2)) {
            return .need_more;
        }

        return .not_a_header;
    }

    fn emitDelta(self: *GlimmerStreamParser, cb: anytype, delta: []const u8) !void {
        if (delta.len == 0) return;
        const CbT = @TypeOf(cb.*);
        switch (self.mode) {
            .body_self => {
                if (comptime @hasDecl(CbT, "onReasoning")) {
                    try cb.onReasoning(delta);
                }
            },
            .body_commentary => {
                if (comptime @hasDecl(CbT, "onCommentary")) {
                    try cb.onCommentary(delta);
                } else if (comptime @hasDecl(CbT, "onContent")) {
                    try cb.onContent(delta);
                }
            },
            .body_user => {
                if (comptime @hasDecl(CbT, "onContent")) {
                    try cb.onContent(delta);
                }
            },
            else => {},
        }
    }

    fn notifySegmentStart(self: *GlimmerStreamParser, cb: anytype) !void {
        const CbT = @TypeOf(cb.*);
        if (comptime @hasDecl(CbT, "onSegmentStart")) {
            if (self.currentKind()) |kind| {
                try cb.onSegmentStart(self.currentRecipient(), kind);
            }
        }
    }

    fn notifySegmentEnd(self: *GlimmerStreamParser, cb: anytype) !void {
        const CbT = @TypeOf(cb.*);
        if (comptime @hasDecl(CbT, "onSegmentEnd")) {
            if (self.currentKind()) |kind| {
                try cb.onSegmentEnd(self.currentRecipient(), kind);
            }
        }
    }

    fn stripTrailingPartialControlPrefix(s: []const u8) []const u8 {
        if (std.mem.lastIndexOf(u8, s, "<|")) |pos| {
            const tail = s[pos..];
            if (tail.len >= 2 and isProperPrefixOfAny(tail, &BODY_MARKERS)) {
                return s[0..pos];
            }
        }
        return s;
    }

    /// Strips leading `<|start|>`, optional `assistant`, and optional `to=<recipient>`
    /// control prefixes from a rejected `.not_a_header` buffer ONLY when an explicit
    /// `<|start|>` control marker preceded them — never eats normal prose starting with
    /// `"assistant"` or `"to="`.
    fn stripMalformedHeaderPrefix(fallback: []const u8) []const u8 {
        var off: usize = 0;
        while (off < fallback.len and (fallback[off] == ' ' or fallback[off] == '\t' or fallback[off] == '\r' or fallback[off] == '\n')) : (off += 1) {}

        // ONLY strip when an explicit `<|start|>` control marker preceded the malformed header!
        if (!std.mem.startsWith(u8, fallback[off..], START_TOKEN)) {
            return fallback;
        }
        off += START_TOKEN.len;
        while (off < fallback.len and (fallback[off] == ' ' or fallback[off] == '\t')) : (off += 1) {}

        if (std.mem.startsWith(u8, fallback[off..], "assistant")) {
            const after_role = off + "assistant".len;
            var ws_after = after_role;
            while (ws_after < fallback.len and (fallback[ws_after] == ' ' or fallback[ws_after] == '\t')) : (ws_after += 1) {}
            const has_role_delim = (after_role == fallback.len) or (ws_after > after_role) or
                fallback[after_role] == '<' or fallback[after_role] == '\r' or fallback[after_role] == '\n';
            if (has_role_delim) {
                off = ws_after;
                if (off < fallback.len and fallback[off] == '\r') off += 1;
                if (off < fallback.len and fallback[off] == '\n') off += 1;
            }
        }

        if (std.mem.startsWith(u8, fallback[off..], "to=")) {
            off += 3;
            while (off < fallback.len and (fallback[off] == ' ' or fallback[off] == '\t')) : (off += 1) {}
            while (off < fallback.len and fallback[off] != ' ' and fallback[off] != '\t' and fallback[off] != '\r' and fallback[off] != '\n' and fallback[off] != '<') : (off += 1) {}
            while (off < fallback.len and (fallback[off] == ' ' or fallback[off] == '\t')) : (off += 1) {}
            if (off < fallback.len and fallback[off] == '\r') off += 1;
            if (off < fallback.len and fallback[off] == '\n') off += 1;
        }

        return fallback[off..];
    }

    fn enterRecipient(self: *GlimmerStreamParser, recipient_raw: []const u8, cb: anytype) !void {
        const recip = trimAsciiWs(recipient_raw);
        self.recipient_buf.clearRetainingCapacity();
        if (recip.len == 0 or
            std.mem.eql(u8, recip, "user") or
            std.mem.eql(u8, recip, "all") or
            std.mem.eql(u8, recip, "final"))
        {
            try self.recipient_buf.appendSlice("user");
            self.mode = .body_user;
            self.segments_seen += 1;
            try self.notifySegmentStart(cb);
        } else if (std.mem.eql(u8, recip, "self")) {
            try self.recipient_buf.appendSlice("self");
            self.mode = .body_self;
            self.segments_seen += 1;
            try self.notifySegmentStart(cb);
        } else if (std.mem.eql(u8, recip, "commentary")) {
            try self.recipient_buf.appendSlice("commentary");
            self.mode = .body_commentary;
            self.segments_seen += 1;
            try self.notifySegmentStart(cb);
        } else {
            try self.recipient_buf.appendSlice(recip);
            self.tool_buf.clearRetainingCapacity();
            self.tool_buf_overflow = false;
            self.tool_scan_pos = 0;
            self.resetAtemStreamState();
            const has_tools = if (self.tools) |t| t.len > 0 else false;
            if (has_tools) {
                self.mode = .body_tool;
                self.segments_seen += 1;
                try self.notifySegmentStart(cb);
            } else {
                // No tools declared: inspect leading non-whitespace bytes so explicit `<atem:...`
                // tool calls still parse while plain-text unknown recipients stream as `.body_user`.
                self.mode = .body_tool_pending;
                self.segments_seen += 1;
            }
        }
    }

    fn appendToolBufBounded(self: *GlimmerStreamParser, data: []const u8) !void {
        if (!self.tool_buf_overflow and self.tool_buf.items.len + data.len <= MAX_TOOL_BUF_BYTES) {
            try self.tool_buf.appendSlice(data);
            return;
        }
        self.tool_buf_overflow = true;
        self.tool_scan_pos = 0;
        // Trim buffered prefix down to a tiny rolling tail so control boundary markers
        // (`<|eom|>`, `<|eot|>`, `<|end_of_text|>`, `<|start|>`) split across chunks are preserved.
        const keep_tail = TOOL_OVERFLOW_TAIL_BYTES;
        if (self.tool_buf.items.len > keep_tail) {
            const cur = self.tool_buf.items.len;
            std.mem.copyForwards(u8, self.tool_buf.items[0..keep_tail], self.tool_buf.items[cur - keep_tail .. cur]);
            self.tool_buf.items.len = keep_tail;
        }
        if (data.len <= MAX_TOOL_BUF_BYTES - keep_tail) {
            try self.tool_buf.appendSlice(data);
            return;
        }
        // Single oversized chunk (> ~2 MiB): scan for first control marker so recovery never misses it.
        var scan: usize = 0;
        while (std.mem.indexOfScalarPos(u8, data, scan, '<')) |pos| {
            const rem = data[pos..];
            if (std.mem.startsWith(u8, rem, EOM_TOKEN) or
                std.mem.startsWith(u8, rem, EOT_TOKEN) or
                std.mem.startsWith(u8, rem, EOS_TOKEN) or
                std.mem.startsWith(u8, rem, START_TOKEN))
            {
                self.tool_buf.clearRetainingCapacity();
                try self.tool_buf.appendSlice(rem);
                return;
            }
            scan = pos + 1;
        }
        self.tool_buf.clearRetainingCapacity();
        try self.tool_buf.appendSlice(data[data.len - keep_tail ..]);
    }

    fn flushToolSegment(self: *GlimmerStreamParser, payload: []const u8, cb: anytype) !void {
        if (self.tool_buf_overflow) {
            self.tool_buf_overflow = false;
            return;
        }
        const CbT = @TypeOf(cb.*);
        var calls = std.ArrayList(ParsedToolCall).init(self.allocator);
        errdefer {
            for (calls.items) |tc| tc.deinit(self.allocator);
            calls.deinit();
        }

        const n = try parseAtemFunctionCallsEx(
            self.allocator,
            payload,
            self.recipient_buf.items,
            self.req_tag,
            self.tool_count,
            self.tools,
            self.allowed_tools,
            &calls,
        );

        if (n > 0) {
            if (comptime @hasDecl(CbT, "onToolCall")) {
                var idx_emitted: usize = 0;
                errdefer {
                    for (calls.items[idx_emitted..]) |tc| tc.deinit(self.allocator);
                }
                while (idx_emitted < calls.items.len) : (idx_emitted += 1) {
                    const tc = calls.items[idx_emitted];
                    const call_idx = self.tool_count;
                    self.tool_count += 1;
                    try cb.onToolCall(call_idx, tc);
                }
                calls.deinit();
            } else {
                for (calls.items) |tc| tc.deinit(self.allocator);
                calls.deinit();
                self.tool_count += n;
            }
        } else {
            calls.deinit();
            // Fallback: if no `<atem:invoke>` block was produced at all and there are no raw
            // `<atem:parameter>` tags (avoiding leaking rejected malformed XML into content),
            // emit the text payload via `onContent` instead of silently dropping the answer.
            if (std.mem.indexOf(u8, payload, "<atem:invoke") == null and
                std.mem.indexOf(u8, payload, "<atem:parameter") == null)
            {
                const clean = stripTrailingPartialControlPrefix(payload);
                if (trimAsciiWs(clean).len > 0) {
                    if (comptime @hasDecl(CbT, "onContent")) {
                        try cb.onContent(clean);
                    }
                }
            }
        }
    }

    fn drainToolPending(self: *GlimmerStreamParser, cb: anytype, pending_tail: *std.ArrayList(u8)) !bool {
        const buf = self.tool_buf.items;
        var ws_end: usize = 0;
        while (ws_end < buf.len and (buf[ws_end] == ' ' or buf[ws_end] == '\t' or buf[ws_end] == '\r' or buf[ws_end] == '\n')) : (ws_end += 1) {}
        if (ws_end == buf.len) {
            if (buf.len > MAX_HEADER_BYTES) {
                self.recipient_buf.clearRetainingCapacity();
                try self.recipient_buf.appendSlice("user");
                self.mode = .body_user;
                try self.notifySegmentStart(cb);
                try self.body_buf.appendSlice(buf);
                self.tool_buf.clearRetainingCapacity();
                return self.drainTextBody(cb, pending_tail);
            }
            return false;
        }

        const rem = buf[ws_end..];
        const ATEM_PREFIX = "<atem:";

        if (std.mem.startsWith(u8, rem, EOT_TOKEN) or std.mem.startsWith(u8, rem, EOS_TOKEN)) {
            self.tool_buf.clearRetainingCapacity();
            self.mode = .done;
            return true;
        }
        if (std.mem.startsWith(u8, rem, EOM_TOKEN)) {
            const after = rem[EOM_TOKEN.len..];
            if (after.len > 0) try pending_tail.appendSlice(after);
            self.tool_buf.clearRetainingCapacity();
            self.mode = .expect_header;
            return false;
        }
        if (std.mem.startsWith(u8, rem, START_TOKEN)) {
            try pending_tail.appendSlice(rem);
            self.tool_buf.clearRetainingCapacity();
            self.mode = .expect_header;
            return false;
        }

        if (std.mem.startsWith(u8, rem, ATEM_PREFIX)) {
            self.mode = .body_tool;
            try self.notifySegmentStart(cb);
            return self.drainToolBody(cb, pending_tail);
        }

        if ((rem.len < ATEM_PREFIX.len and std.mem.startsWith(u8, ATEM_PREFIX, rem)) or
            isProperPrefixOfAny(rem, &BODY_MARKERS))
        {
            return false;
        }

        self.recipient_buf.clearRetainingCapacity();
        try self.recipient_buf.appendSlice("user");
        self.mode = .body_user;
        try self.notifySegmentStart(cb);
        try self.body_buf.appendSlice(buf);
        self.tool_buf.clearRetainingCapacity();
        return self.drainTextBody(cb, pending_tail);
    }

    fn drainTextBody(self: *GlimmerStreamParser, cb: anytype, pending_tail: *std.ArrayList(u8)) !bool {
        while (self.body_buf.items.len > 0) {
            const buf = self.body_buf.items;
            const lt_pos = std.mem.indexOfScalar(u8, buf, '<');
            if (lt_pos == null) {
                const safe_len = utf8CompletePrefixLen(buf);
                if (safe_len > 0) {
                    try self.emitDelta(cb, buf[0..safe_len]);
                    const rem_len = buf.len - safe_len;
                    if (rem_len > 0) {
                        std.mem.copyForwards(u8, self.body_buf.items[0..rem_len], buf[safe_len..]);
                    }
                    self.body_buf.items.len = rem_len;
                }
                return false;
            }

            const pos = lt_pos.?;
            if (pos > 0) {
                // Flush everything strictly before '<' (including any prior partial UTF-8 bytes
                // since '<' is ASCII and terminates any preceding sequence).
                try self.emitDelta(cb, buf[0..pos]);
                const rem_len = buf.len - pos;
                std.mem.copyForwards(u8, self.body_buf.items[0..rem_len], buf[pos..]);
                self.body_buf.items.len = rem_len;
            }

            const rem = self.body_buf.items;
            if (std.mem.startsWith(u8, rem, EOM_TOKEN)) {
                try self.notifySegmentEnd(cb);
                const after = rem[EOM_TOKEN.len..];
                if (after.len > 0) try pending_tail.appendSlice(after);
                self.body_buf.clearRetainingCapacity();
                self.mode = .expect_header;
                return false;
            }
            if (std.mem.startsWith(u8, rem, EOT_TOKEN)) {
                try self.notifySegmentEnd(cb);
                self.body_buf.clearRetainingCapacity();
                self.mode = .done;
                return true;
            }
            if (std.mem.startsWith(u8, rem, EOS_TOKEN)) {
                try self.notifySegmentEnd(cb);
                self.body_buf.clearRetainingCapacity();
                self.mode = .done;
                return true;
            }
            if (std.mem.startsWith(u8, rem, START_TOKEN)) {
                try self.notifySegmentEnd(cb);
                try pending_tail.appendSlice(rem);
                self.body_buf.clearRetainingCapacity();
                self.mode = .expect_header;
                return false;
            }
            if (isProperPrefixOfAny(rem, &BODY_MARKERS)) {
                // Wait for more bytes to disambiguate control token.
                return false;
            }

            // Not a control marker: emit literal '<' and keep scanning.
            try self.emitDelta(cb, rem[0..1]);
            const rem_len = rem.len - 1;
            if (rem_len > 0) {
                std.mem.copyForwards(u8, self.body_buf.items[0..rem_len], rem[1..]);
            }
            self.body_buf.items.len = rem_len;
        }
        return false;
    }

    inline fn cbSupportsStreamingTools(comptime CbT: type) bool {
        return @hasDecl(CbT, "onToolCallStart") and
            @hasDecl(CbT, "onToolCallArgsDelta") and
            @hasDecl(CbT, "onToolCallEnd");
    }

    inline fn cbWantsStreamingTools(cb: anytype) bool {
        const CbT = @TypeOf(cb.*);
        if (comptime !cbSupportsStreamingTools(CbT)) return false;
        if (comptime @hasDecl(CbT, "wantsStreamingToolCalls")) {
            return cb.wantsStreamingToolCalls();
        }
        return true;
    }

    fn assignUnescapedAttr(self: *GlimmerStreamParser, dst: *std.ArrayList(u8), raw: []const u8) !void {
        dst.clearRetainingCapacity();
        if (raw.len == 0) return;
        if (std.mem.indexOfScalar(u8, raw, '&') == null) {
            try dst.appendSlice(raw);
            return;
        }
        const unesc = try unescapeXmlAlloc(self.allocator, raw);
        defer self.allocator.free(unesc);
        try dst.appendSlice(unesc);
    }

    fn flushAtemJsonScratch(self: *GlimmerStreamParser, cb: anytype) !void {
        const CbT = @TypeOf(cb.*);
        if (comptime !cbSupportsStreamingTools(CbT)) return;
        if (self.atem_json_scratch.items.len == 0) return;
        try cb.onToolCallArgsDelta(self.atem_active_call_idx, self.atem_json_scratch.items);
        self.atem_json_scratch.clearRetainingCapacity();
    }

    /// True incremental ATEM XML -> JSON streaming state machine (Wave 7 P0-4).
    /// Streams string parameters (`content`, `path`, `command`, `new_str`, etc.) token-by-token
    /// as soon as bytes arrive while holding back only `</atem:parameter>` overlap (16 bytes),
    /// eliminating multi-second UI freezes on large coding-agent tool calls.
    fn pumpAtemStream(self: *GlimmerStreamParser, cb: anytype, limit: usize, is_end: bool) !void {
        const CbT = @TypeOf(cb.*);
        if (comptime !cbSupportsStreamingTools(CbT)) return;

        const invoke_open = "<atem:invoke";
        const invoke_close = "</atem:invoke>";
        const param_open = "<atem:parameter";
        const param_close = "</atem:parameter>";

        const buf = self.tool_buf.items[0..@min(limit, self.tool_buf.items.len)];
        const jw = self.atem_json_scratch.writer();

        while (true) {
            switch (self.atem_state) {
                .outside_invoke => {
                    const inv_pos = std.mem.indexOfPos(u8, buf, self.atem_parse_pos, invoke_open) orelse {
                        if (isDeclaredToolOrFallbackAllowed(self.tools, self.allowed_tools, self.recipient_buf.items)) {
                            const fc_open = "<atem:function_calls";
                            const fc_close = "</atem:function_calls>";
                            var fc_scan = self.atem_parse_pos;
                            var matched_fc = false;
                            while (std.mem.indexOfPos(u8, buf, fc_scan, fc_open)) |fc_pos| {
                                const after_fc = fc_pos + fc_open.len;
                                if (after_fc == buf.len) break;
                                if (!isAtTagBoundary(buf, after_fc)) {
                                    fc_scan = after_fc;
                                    continue;
                                }
                                const fc_attr = extractTagNameAttr(buf, after_fc) orelse break;
                                if (fc_attr.self_closing) {
                                    fc_scan = fc_attr.tag_end;
                                    continue;
                                }
                                const fc_end = std.mem.indexOfPos(u8, buf, fc_attr.tag_end, fc_close) orelse break;
                                const fc_slice_end = fc_end + fc_close.len;
                                var calls = std.ArrayList(ParsedToolCall).init(self.allocator);
                                defer {
                                    for (calls.items) |tc| tc.deinit(self.allocator);
                                    calls.deinit();
                                }
                                const n = try parseAtemFunctionCallsEx(
                                    self.allocator,
                                    buf[fc_pos..fc_slice_end],
                                    self.recipient_buf.items,
                                    self.req_tag,
                                    self.tool_count,
                                    self.tools,
                                    self.allowed_tools,
                                    &calls,
                                );
                                self.atem_parse_pos = fc_slice_end;
                                if (n > 0) {
                                    try self.flushAtemJsonScratch(cb);
                                    for (calls.items) |tc| {
                                        const call_idx = self.tool_count;
                                        self.tool_count += 1;
                                        self.atem_active_call_idx = call_idx;
                                        self.atem_emitted_any_invoke = true;
                                        try cb.onToolCallStart(call_idx, tc.id, tc.name);
                                        if (tc.arguments_json.len >= 2 and
                                            tc.arguments_json[0] == '{' and
                                            tc.arguments_json[tc.arguments_json.len - 1] == '}')
                                        {
                                            const inner = tc.arguments_json[1 .. tc.arguments_json.len - 1];
                                            if (inner.len > 0) {
                                                try cb.onToolCallArgsDelta(call_idx, inner);
                                            }
                                        }
                                        try cb.onToolCallEnd(call_idx);
                                    }
                                    matched_fc = true;
                                    break;
                                }
                                fc_scan = fc_slice_end;
                            }
                            if (matched_fc) continue;
                        }
                        if (self.atem_emitted_any_invoke) {
                            self.atem_parse_pos = buf.len -| (invoke_open.len - 1);
                        }
                        break;
                    };
                    const after_tag = inv_pos + invoke_open.len;
                    if (after_tag == buf.len) {
                        if (!is_end) {
                            self.atem_parse_pos = inv_pos;
                            break;
                        }
                        self.atem_parse_pos = buf.len;
                        break;
                    }
                    const nc = buf[after_tag];
                    if (nc != ' ' and nc != '\t' and nc != '\r' and nc != '\n' and nc != '>' and nc != '/') {
                        self.atem_parse_pos = after_tag;
                        continue;
                    }
                    const inv_attr = extractTagNameAttr(buf, after_tag) orelse {
                        self.atem_parse_pos = inv_pos;
                        break;
                    };
                    if (inv_attr.raw_value.len > 0) {
                        try self.assignUnescapedAttr(&self.atem_cur_fn, inv_attr.raw_value);
                    } else {
                        self.atem_cur_fn.clearRetainingCapacity();
                        try self.atem_cur_fn.appendSlice(self.recipient_buf.items);
                    }
                    self.atem_parse_pos = inv_attr.tag_end;
                    if (self.atem_cur_fn.items.len == 0) continue;

                    // Defense-in-depth `allowed_tools` filter: drop disallowed invokes cleanly without emitting events!
                    if (!isToolNameAllowed(self.allowed_tools, self.atem_cur_fn.items)) {
                        if (!inv_attr.self_closing) {
                            self.atem_suppress_cur_invoke = true;
                            self.atem_state = .in_invoke_seek_param;
                        }
                        continue;
                    }

                    const call_idx = self.tool_count;
                    self.tool_count += 1;
                    self.atem_active_call_idx = call_idx;
                    self.atem_param_count = 0;
                    self.atem_emitted_any_invoke = true;
                    self.atem_suppress_cur_invoke = false;

                    var id_buf: [96]u8 = undefined;
                    const id = std.fmt.bufPrint(&id_buf, "call_{s}_{d}", .{ self.req_tag, call_idx }) catch "call_glimmer_0";
                    try cb.onToolCallStart(call_idx, id, self.atem_cur_fn.items);

                    if (inv_attr.self_closing) {
                        try cb.onToolCallEnd(call_idx);
                    } else {
                        self.atem_state = .in_invoke_seek_param;
                    }
                },
                .in_invoke_seek_param => {
                    const p_pos = std.mem.indexOfPos(u8, buf, self.atem_parse_pos, param_open);
                    const c_pos = std.mem.indexOfPos(u8, buf, self.atem_parse_pos, invoke_close);

                    if (c_pos != null and (p_pos == null or c_pos.? < p_pos.?)) {
                        if (!self.atem_suppress_cur_invoke) {
                            try self.flushAtemJsonScratch(cb);
                            try cb.onToolCallEnd(self.atem_active_call_idx);
                        }
                        self.atem_suppress_cur_invoke = false;
                        self.atem_parse_pos = c_pos.? + invoke_close.len;
                        self.atem_state = .outside_invoke;
                        continue;
                    }
                    if (p_pos) |ppos| {
                        const p_after = ppos + param_open.len;
                        if (p_after == buf.len) {
                            self.atem_parse_pos = ppos;
                            break;
                        }
                        const nc = buf[p_after];
                        if (nc != ' ' and nc != '\t' and nc != '\r' and nc != '\n' and nc != '>' and nc != '/') {
                            self.atem_parse_pos = p_after;
                            continue;
                        }
                        const pattr = extractTagNameAttr(buf, p_after) orelse {
                            self.atem_parse_pos = ppos;
                            break;
                        };
                        self.atem_parse_pos = pattr.tag_end;
                        if (self.atem_suppress_cur_invoke) {
                            if (!pattr.self_closing) {
                                self.atem_state = .in_param_string_streaming;
                            }
                            continue;
                        }
                        try self.assignUnescapedAttr(&self.atem_cur_param, pattr.raw_value);
                        if (self.atem_cur_param.items.len == 0) continue;

                        if (self.atem_param_count > 0) try jw.writeByte(',');
                        self.atem_param_count += 1;
                        try std.json.stringify(self.atem_cur_param.items, .{}, jw);
                        try jw.writeByte(':');

                        if (pattr.self_closing) {
                            try jw.writeAll("\"\"");
                            continue;
                        }
                        const stype = findToolParamType(self.tools, self.atem_cur_fn.items, self.atem_cur_param.items);
                        self.atem_cur_schema_type = stype;
                        const force_string = stype != null and std.mem.eql(u8, stype.?, "string");
                        if (force_string) {
                            try jw.writeByte('"');
                            self.atem_state = .in_param_string_streaming;
                        } else {
                            self.atem_state = .in_param_typed_buffering;
                        }
                        continue;
                    }
                    const keep_ov = @max(invoke_close.len, param_open.len) - 1;
                    self.atem_parse_pos = buf.len -| keep_ov;
                    break;
                },
                .in_param_string_streaming => {
                    if (std.mem.indexOfPos(u8, buf, self.atem_parse_pos, param_close)) |pend| {
                        if (!self.atem_suppress_cur_invoke) {
                            const val_chunk = buf[self.atem_parse_pos..pend];
                            if (val_chunk.len > 0) try writeJsonEscapedFragment(jw, val_chunk);
                            try jw.writeByte('"');
                        }
                        self.atem_parse_pos = pend + param_close.len;
                        self.atem_state = .in_invoke_seek_param;
                        continue;
                    }
                    const avail = buf[self.atem_parse_pos..];
                    if (is_end) {
                        if (!self.atem_suppress_cur_invoke) {
                            if (avail.len > 0) try writeJsonEscapedFragment(jw, avail);
                            try jw.writeByte('"');
                        }
                        self.atem_parse_pos = buf.len;
                        self.atem_state = .in_invoke_seek_param;
                        break;
                    }
                    const raw_safe = avail.len -| (param_close.len - 1);
                    if (self.atem_suppress_cur_invoke) {
                        self.atem_parse_pos += raw_safe;
                    } else {
                        const safe = utf8CompletePrefixLen(avail[0..raw_safe]);
                        if (safe > 0) {
                            try writeJsonEscapedFragment(jw, avail[0..safe]);
                            self.atem_parse_pos += safe;
                        }
                    }
                    break;
                },
                .in_param_typed_buffering => {
                    if (std.mem.indexOfPos(u8, buf, self.atem_parse_pos, param_close)) |pend| {
                        const val_slice = buf[self.atem_parse_pos..pend];
                        try writeDecodedAtemParamValue(self.allocator, jw, val_slice, self.atem_cur_schema_type);
                        self.atem_parse_pos = pend + param_close.len;
                        self.atem_state = .in_invoke_seek_param;
                        continue;
                    }
                    const avail = buf[self.atem_parse_pos..];
                    // Strip any trailing partial prefix of `</atem:parameter>` before deciding
                    // whether an untyped value is guaranteed to be a JSON string (e.g. `true</a`!).
                    const check_slice: []const u8 = if (std.mem.lastIndexOfScalar(u8, avail, '<')) |lt|
                        (if (avail.len - lt < param_close.len and std.mem.startsWith(u8, param_close, avail[lt..]))
                            avail[0..lt]
                        else
                            avail)
                    else
                        avail;
                    if (self.atem_cur_schema_type == null and !couldBeNonStringJson(check_slice)) {
                        try jw.writeByte('"');
                        self.atem_state = .in_param_string_streaming;
                        continue;
                    }
                    if (is_end) {
                        try writeDecodedAtemParamValue(self.allocator, jw, avail, self.atem_cur_schema_type);
                        self.atem_parse_pos = buf.len;
                        self.atem_state = .in_invoke_seek_param;
                        break;
                    }
                    break;
                },
            }
        }

        try self.flushAtemJsonScratch(cb);

        if (is_end and self.atem_state != .outside_invoke) {
            if (!self.atem_suppress_cur_invoke) {
                try cb.onToolCallEnd(self.atem_active_call_idx);
            }
            self.atem_suppress_cur_invoke = false;
            self.atem_state = .outside_invoke;
        }
    }

    fn finishToolSegmentWithPayload(self: *GlimmerStreamParser, payload_end: usize, cb: anytype) !void {
        const CbT = @TypeOf(cb.*);
        if (cbWantsStreamingTools(cb)) {
            if (!self.tool_buf_overflow) {
                try self.pumpAtemStream(cb, payload_end, true);
                if (!self.atem_emitted_any_invoke) {
                    const payload = self.tool_buf.items[0..payload_end];
                    if (std.mem.indexOf(u8, payload, "<atem:invoke") == null and
                        std.mem.indexOf(u8, payload, "<atem:parameter") == null)
                    {
                        const clean = stripTrailingPartialControlPrefix(payload);
                        if (trimAsciiWs(clean).len > 0) {
                            if (comptime @hasDecl(CbT, "onContent")) {
                                try cb.onContent(clean);
                            }
                        }
                    }
                }
            } else if (self.atem_state != .outside_invoke) {
                if (comptime cbSupportsStreamingTools(CbT)) {
                    if (!self.atem_suppress_cur_invoke) {
                        try cb.onToolCallEnd(self.atem_active_call_idx);
                    }
                }
            }
            self.tool_buf.clearRetainingCapacity();
            self.tool_buf_overflow = false;
            self.tool_scan_pos = 0;
            self.resetAtemStreamState();
            return;
        }
        const payload = try self.allocator.dupe(u8, self.tool_buf.items[0..payload_end]);
        defer self.allocator.free(payload);
        self.tool_buf.clearRetainingCapacity();
        self.tool_scan_pos = 0;
        try self.flushToolSegment(payload, cb);
    }

    /// Strict O(N) tool-body scanner using monotonic `tool_scan_pos` cursor (Wave 7 P0-2)
    /// and incremental ATEM tool-call delta streaming when supported by `cb` (Wave 7 P0-4).
    fn drainToolBody(self: *GlimmerStreamParser, cb: anytype, pending_tail: *std.ArrayList(u8)) !bool {
        var scan: usize = @min(self.tool_scan_pos, self.tool_buf.items.len);
        var partial_ctrl_pos: ?usize = null;

        while (std.mem.indexOfScalarPos(u8, self.tool_buf.items, scan, '<')) |pos| {
            const rem = self.tool_buf.items[pos..];
            if (std.mem.startsWith(u8, rem, EOM_TOKEN)) {
                const after = rem[EOM_TOKEN.len..];
                if (after.len > 0) try pending_tail.appendSlice(after);
                try self.finishToolSegmentWithPayload(pos, cb);
                try self.notifySegmentEnd(cb);
                self.mode = .expect_header;
                return false;
            }
            if (std.mem.startsWith(u8, rem, EOT_TOKEN)) {
                try self.finishToolSegmentWithPayload(pos, cb);
                try self.notifySegmentEnd(cb);
                self.mode = .done;
                return true;
            }
            if (std.mem.startsWith(u8, rem, EOS_TOKEN)) {
                try self.finishToolSegmentWithPayload(pos, cb);
                try self.notifySegmentEnd(cb);
                self.mode = .done;
                return true;
            }
            if (std.mem.startsWith(u8, rem, START_TOKEN)) {
                try pending_tail.appendSlice(rem);
                try self.finishToolSegmentWithPayload(pos, cb);
                try self.notifySegmentEnd(cb);
                self.mode = .expect_header;
                return false;
            }
            if (isProperPrefixOfAny(rem, &BODY_MARKERS)) {
                partial_ctrl_pos = pos;
                break;
            }
            scan = pos + 1;
        }

        if (cbWantsStreamingTools(cb) and !self.tool_buf_overflow) {
            const safe_end = partial_ctrl_pos orelse self.tool_buf.items.len;
            try self.pumpAtemStream(cb, safe_end, false);
            if (self.atem_emitted_any_invoke and self.atem_parse_pos > 0) {
                const drop = self.atem_parse_pos;
                const rem_len = self.tool_buf.items.len - drop;
                if (rem_len > 0) {
                    std.mem.copyForwards(u8, self.tool_buf.items[0..rem_len], self.tool_buf.items[drop..]);
                }
                self.tool_buf.items.len = rem_len;
                self.atem_parse_pos = 0;
                if (partial_ctrl_pos) |p| {
                    partial_ctrl_pos = p -| drop;
                }
                self.tool_scan_pos -|= drop;
            }
        }

        self.tool_scan_pos = if (partial_ctrl_pos) |p| p else (self.tool_buf.items.len -| MAX_CTRL_OVERLAP);

        if (self.tool_buf_overflow and self.tool_buf.items.len > TOOL_OVERFLOW_TAIL_BYTES) {
            const cur = self.tool_buf.items.len;
            const start = cur - TOOL_OVERFLOW_TAIL_BYTES;
            std.mem.copyForwards(u8, self.tool_buf.items[0..TOOL_OVERFLOW_TAIL_BYTES], self.tool_buf.items[start..cur]);
            self.tool_buf.items.len = TOOL_OVERFLOW_TAIL_BYTES;
            self.tool_scan_pos = 0;
        }
        return false;
    }

    /// Feeds an arbitrary byte chunk (1 byte, 3 bytes, single token, or full response).
    /// Returns `true` once `<|eot|>` or `<|end_of_text|>` ends the assistant turn.
    /// Zero per-token heap allocations (Wave 7 P0-2): hits 0-copy fast path for >99% of body tokens
    /// and reuses struct-owned `pending_scratch` / `tail_scratch` for all state transitions.
    pub fn feedBytes(self: *GlimmerStreamParser, chunk: []const u8, cb: anytype) !bool {
        if (self.mode == .done) return true;
        if (chunk.len == 0) return false;

        // Zero-copy, zero-alloc fast path for plain streaming text/reasoning chunks
        if ((self.mode == .body_user or self.mode == .body_self or self.mode == .body_commentary) and
            self.body_buf.items.len == 0 and
            chunk[chunk.len - 1] < 0x80 and
            std.mem.indexOfScalar(u8, chunk, '<') == null)
        {
            try self.emitDelta(cb, chunk);
            return false;
        }

        self.pending_scratch.clearRetainingCapacity();
        try self.pending_scratch.appendSlice(chunk);

        while (self.pending_scratch.items.len > 0 and self.mode != .done) {
            switch (self.mode) {
                .expect_header => {
                    // Feed one byte at a time into `header_buf` until header completes or fails,
                    // ensuring zero over-read past `<|message|>` or into fallback body.
                    var consumed: usize = 0;
                    while (consumed < self.pending_scratch.items.len and self.mode == .expect_header) {
                        try self.header_buf.append(self.pending_scratch.items[consumed]);
                        consumed += 1;

                        switch (classifyHeader(self.header_buf.items)) {
                            .need_more => {},
                            .turn_end => {
                                self.header_buf.clearRetainingCapacity();
                                self.mode = .done;
                                return true;
                            },
                            .skip_marker => |m_len| {
                                const rem_len = self.header_buf.items.len - m_len;
                                if (rem_len > 0) {
                                    std.mem.copyForwards(u8, self.header_buf.items[0..rem_len], self.header_buf.items[m_len..]);
                                }
                                self.header_buf.items.len = rem_len;
                            },
                            .complete => |h| {
                                const rlen = h.recipient_end - h.recipient_start;
                                var recip_stack: [MAX_HEADER_BYTES]u8 = undefined;
                                if (rlen <= recip_stack.len) {
                                    @memcpy(recip_stack[0..rlen], self.header_buf.items[h.recipient_start..h.recipient_end]);
                                    self.header_buf.clearRetainingCapacity();
                                    try self.enterRecipient(recip_stack[0..rlen], cb);
                                } else {
                                    const recip = try self.allocator.dupe(u8, self.header_buf.items[h.recipient_start..h.recipient_end]);
                                    defer self.allocator.free(recip);
                                    self.header_buf.clearRetainingCapacity();
                                    try self.enterRecipient(recip, cb);
                                }
                            },
                            .not_a_header => {
                                // When tools are declared and WarpPDA (or direct XML output) starts
                                // straight with `<atem:function_calls` without `<|start|>assistant to=...`,
                                // hold prefixes until confirmed and route directly into `.body_tool`.
                                const has_declared_tools = if (self.tools) |t| t.len > 0 else false;
                                if (has_declared_tools) {
                                    const atem_fc_open = "<atem:function_calls";
                                    const trimmed_h = trimAsciiWs(self.header_buf.items);
                                    if (trimmed_h.len > 0 and trimmed_h.len < atem_fc_open.len and
                                        std.mem.startsWith(u8, atem_fc_open, trimmed_h))
                                    {
                                        continue;
                                    }
                                    if (std.mem.startsWith(u8, trimmed_h, atem_fc_open)) {
                                        var fc_stack: [MAX_HEADER_BYTES + 16]u8 = undefined;
                                        const tlen = trimmed_h.len;
                                        var owned_fc: ?[]u8 = null;
                                        defer if (owned_fc) |fb| self.allocator.free(fb);
                                        const fc_bytes: []const u8 = if (tlen <= fc_stack.len) blk_fc: {
                                            @memcpy(fc_stack[0..tlen], trimmed_h);
                                            self.header_buf.clearRetainingCapacity();
                                            break :blk_fc fc_stack[0..tlen];
                                        } else blk_fc: {
                                            const dup = try self.allocator.dupe(u8, trimmed_h);
                                            self.header_buf.clearRetainingCapacity();
                                            owned_fc = dup;
                                            break :blk_fc dup;
                                        };
                                        self.recipient_buf.clearRetainingCapacity();
                                        try self.recipient_buf.appendSlice("atem");
                                        self.tool_buf.clearRetainingCapacity();
                                        self.tool_buf_overflow = false;
                                        self.tool_scan_pos = 0;
                                        self.resetAtemStreamState();
                                        self.mode = .body_tool;
                                        self.segments_seen += 1;
                                        try self.notifySegmentStart(cb);
                                        try self.appendToolBufBounded(fc_bytes);
                                        self.tail_scratch.clearRetainingCapacity();
                                        const done_tool = try self.drainToolBody(cb, &self.tail_scratch);
                                        if (done_tool) return true;
                                        if (self.tail_scratch.items.len > 0) {
                                            const rest_pending = self.pending_scratch.items[consumed..];
                                            try self.tail_scratch.appendSlice(rest_pending);
                                            std.mem.swap(std.ArrayList(u8), &self.pending_scratch, &self.tail_scratch);
                                            self.tail_scratch.clearRetainingCapacity();
                                            consumed = 0;
                                        }
                                        continue;
                                    }
                                }
                                // Graceful fallback: treat as raw user content, stripping any leading
                                // `<|start|>`, `assistant`, or `to=<recipient>` control prefixes so raw
                                // special control tags never leak into `content`.
                                var fb_stack: [MAX_HEADER_BYTES + 16]u8 = undefined;
                                const hlen = self.header_buf.items.len;
                                var owned_fb: ?[]u8 = null;
                                defer if (owned_fb) |fb| self.allocator.free(fb);
                                const fallback: []const u8 = if (hlen <= fb_stack.len) blk_fb: {
                                    @memcpy(fb_stack[0..hlen], self.header_buf.items);
                                    self.header_buf.clearRetainingCapacity();
                                    break :blk_fb fb_stack[0..hlen];
                                } else blk_fb: {
                                    const fb = try self.header_buf.toOwnedSlice();
                                    self.header_buf = std.ArrayList(u8).init(self.allocator);
                                    owned_fb = fb;
                                    break :blk_fb fb;
                                };
                                try self.enterRecipient("user", cb);
                                const clean_fb = stripMalformedHeaderPrefix(fallback);
                                if (clean_fb.len > 0) {
                                    try self.body_buf.appendSlice(clean_fb);
                                }
                                self.tail_scratch.clearRetainingCapacity();
                                const done = try self.drainTextBody(cb, &self.tail_scratch);
                                if (done) return true;
                                if (self.tail_scratch.items.len > 0) {
                                    // Prepend any tail after an embedded marker before unconsumed pending bytes.
                                    const rest_pending = self.pending_scratch.items[consumed..];
                                    try self.tail_scratch.appendSlice(rest_pending);
                                    std.mem.swap(std.ArrayList(u8), &self.pending_scratch, &self.tail_scratch);
                                    self.tail_scratch.clearRetainingCapacity();
                                    consumed = 0;
                                }
                            },
                        }
                    }
                    if (consumed > 0) {
                        const rem_len = self.pending_scratch.items.len - consumed;
                        if (rem_len > 0) {
                            std.mem.copyForwards(u8, self.pending_scratch.items[0..rem_len], self.pending_scratch.items[consumed..]);
                        }
                        self.pending_scratch.items.len = rem_len;
                    }
                },
                .body_self, .body_commentary, .body_user => {
                    try self.body_buf.appendSlice(self.pending_scratch.items);
                    self.pending_scratch.clearRetainingCapacity();
                    const done = try self.drainTextBody(cb, &self.pending_scratch);
                    if (done) return true;
                },
                .body_tool_pending => {
                    try self.appendToolBufBounded(self.pending_scratch.items);
                    self.pending_scratch.clearRetainingCapacity();
                    if (self.tool_buf_overflow) {
                        self.mode = .body_tool;
                        const done = try self.drainToolBody(cb, &self.pending_scratch);
                        if (done) return true;
                    } else {
                        const done = try self.drainToolPending(cb, &self.pending_scratch);
                        if (done) return true;
                    }
                },
                .body_tool => {
                    try self.appendToolBufBounded(self.pending_scratch.items);
                    self.pending_scratch.clearRetainingCapacity();
                    const done = try self.drainToolBody(cb, &self.pending_scratch);
                    if (done) return true;
                },
                .done => return true,
            }
        }

        return self.mode == .done;
    }

    fn flushPendingUtf8(self: *GlimmerStreamParser, cb: anytype) !bool {
        if (self.utf8_dec.pending_raw.items.len == 0) return false;
        self.tok_scratch.clearRetainingCapacity();
        try self.utf8_dec.flush(&self.tok_scratch);
        if (self.tok_scratch.items.len == 0) return false;
        return self.feedBytes(self.tok_scratch.items, cb);
    }

    /// Feeds a single generated token ID together with its decoded bytes (`token_text`
    /// is ignored for Muse Glimmer 1.5 control tokens `BOS/EOS/EOM/EOT/PAD/START/MESSAGE`).
    pub fn feedTokenId(self: *GlimmerStreamParser, tid: i32, token_text: []const u8, cb: anytype) !bool {
        if (self.mode == .done) return true;
        return switch (tid) {
            EOS_ID, EOT_ID => self.feedBytes(EOT_TOKEN, cb),
            EOM_ID => self.feedBytes(EOM_TOKEN, cb),
            START_ID => self.feedBytes(START_TOKEN, cb),
            MESSAGE_ID => self.feedBytes(MESSAGE_TOKEN, cb),
            BOS_ID, PAD_ID => false,
            else => self.feedBytes(token_text, cb),
        };
    }

    /// Duck-typed helper for `tokenizer.zig`'s `Tokenizer` (`appendTokenRawBytes`).
    /// Routes decoded token bytes through `glimmer_tok.StreamingDecoder` so split or
    /// malformed multi-byte BPE tokens before `<` never emit invalid UTF-8 into SSE JSON.
    pub fn feedToken(self: *GlimmerStreamParser, tok: anytype, tid: i32, cb: anytype) !bool {
        if (self.mode == .done) return true;
        switch (tid) {
            EOS_ID, EOT_ID => {
                if (try self.flushPendingUtf8(cb)) return true;
                return self.feedBytes(EOT_TOKEN, cb);
            },
            EOM_ID => {
                if (try self.flushPendingUtf8(cb)) return true;
                return self.feedBytes(EOM_TOKEN, cb);
            },
            START_ID => {
                if (try self.flushPendingUtf8(cb)) return true;
                return self.feedBytes(START_TOKEN, cb);
            },
            MESSAGE_ID => {
                if (try self.flushPendingUtf8(cb)) return true;
                return self.feedBytes(MESSAGE_TOKEN, cb);
            },
            BOS_ID, PAD_ID => return false,
            else => {
                if (comptime (@TypeOf(tok) == *const tok_mod.Tokenizer or @TypeOf(tok) == *tok_mod.Tokenizer)) {
                    // Ultra-fast O(1) path using pre-decoded ByteLevel table + fast_utf8_no_lt bitset:
                    // ZERO copies, ZERO UTF-8 scanning, ZERO '<' scanning, ZERO allocations!
                    if (self.utf8_dec.pending_raw.items.len == 0 and
                        (self.mode == .body_user or self.mode == .body_self or self.mode == .body_commentary) and
                        self.body_buf.items.len == 0 and
                        tok.isFastUtf8NoLtToken(tid))
                    {
                        if (tok.tokenRawBytesSlice(tid, true)) |sl| {
                            if (sl.len > 0) try self.emitDelta(cb, sl);
                            return false;
                        }
                    }
                    self.tok_scratch.clearRetainingCapacity();
                    try self.utf8_dec.pushToken(tok, tid, true, &self.tok_scratch);
                } else {
                    self.tok_scratch.clearRetainingCapacity();
                    try tok.appendTokenRawBytes(tid, true, &self.utf8_dec.pending_raw);
                    try glimmer_tok.drainRawBytesLossy(&self.utf8_dec.pending_raw, &self.tok_scratch, false);
                }
                if (self.tok_scratch.items.len == 0) return false;
                return self.feedBytes(self.tok_scratch.items, cb);
            },
        }
    }

    /// Flushes any buffered trailing bytes at end-of-stream (e.g. `max_tokens` hit
    /// mid-segment) without emitting invalid UTF-8 or incomplete control-tag prefixes.
    pub fn finish(self: *GlimmerStreamParser, cb: anytype) !void {
        if (self.mode != .done) {
            _ = try self.flushPendingUtf8(cb);
        } else {
            self.utf8_dec.reset();
        }
        switch (self.mode) {
            .done => return,
            .body_self, .body_commentary, .body_user => {
                if (self.body_buf.items.len > 0) {
                    const is_partial_ctrl = self.body_buf.items.len >= 2 and
                        std.mem.startsWith(u8, self.body_buf.items, "<|") and
                        isProperPrefixOfAny(self.body_buf.items, &BODY_MARKERS);
                    if (!is_partial_ctrl) {
                        try self.emitDelta(cb, self.body_buf.items);
                    }
                    self.body_buf.clearRetainingCapacity();
                }
                try self.notifySegmentEnd(cb);
                self.mode = .done;
            },
            .body_tool_pending => {
                if (self.tool_buf.items.len > 0) {
                    const trimmed = trimAsciiWs(self.tool_buf.items);
                    const is_partial_ctrl = trimmed.len >= 2 and
                        std.mem.startsWith(u8, trimmed, "<|") and
                        isProperPrefixOfAny(trimmed, &BODY_MARKERS);
                    if (!is_partial_ctrl and trimmed.len > 0) {
                        const raw = try self.tool_buf.toOwnedSlice();
                        defer self.allocator.free(raw);
                        self.tool_buf = std.ArrayList(u8).init(self.allocator);
                        self.recipient_buf.clearRetainingCapacity();
                        try self.recipient_buf.appendSlice("user");
                        self.mode = .body_user;
                        try self.notifySegmentStart(cb);
                        try self.emitDelta(cb, raw);
                        try self.notifySegmentEnd(cb);
                    }
                }
                self.tool_buf.clearRetainingCapacity();
                self.tool_scan_pos = 0;
                self.mode = .done;
            },
            .body_tool => {
                if (cbWantsStreamingTools(cb)) {
                    try self.finishToolSegmentWithPayload(self.tool_buf.items.len, cb);
                } else {
                    if (self.tool_buf.items.len > 0) {
                        const payload = try self.tool_buf.toOwnedSlice();
                        defer self.allocator.free(payload);
                        self.tool_buf = std.ArrayList(u8).init(self.allocator);
                        try self.flushToolSegment(payload, cb);
                    }
                    self.tool_buf_overflow = false;
                    self.tool_scan_pos = 0;
                }
                try self.notifySegmentEnd(cb);
                self.mode = .done;
            },
            .expect_header => {
                if (self.header_buf.items.len > 0 and self.segments_seen == 0) {
                    const trimmed = trimAsciiWs(self.header_buf.items);
                    const looks_like_protocol = std.mem.startsWith(u8, trimmed, "<|") or
                        std.mem.startsWith(u8, trimmed, "to=");
                    if (!looks_like_protocol and trimmed.len > 0) {
                        const raw = try self.header_buf.toOwnedSlice();
                        defer self.allocator.free(raw);
                        self.header_buf = std.ArrayList(u8).init(self.allocator);
                        try self.enterRecipient("user", cb);
                        try self.emitDelta(cb, raw);
                        try self.notifySegmentEnd(cb);
                    }
                }
                self.header_buf.clearRetainingCapacity();
                self.mode = .done;
            },
        }
    }
};

/// Parses a complete assistant response string into `ParsedAssistant`
/// (`reasoning`, `commentary`, `content`, and `tool_calls`).
pub fn parseAssistantOutput(
    allocator: std.mem.Allocator,
    raw: []const u8,
    opts: ParserOptions,
) !ParsedAssistant {
    const Accum = struct {
        alloc: std.mem.Allocator,
        reasoning: std.ArrayList(u8),
        commentary: std.ArrayList(u8),
        content: std.ArrayList(u8),
        tool_calls: std.ArrayList(ParsedToolCall),

        pub fn onReasoning(self: *@This(), s: []const u8) !void {
            try self.reasoning.appendSlice(s);
        }

        pub fn onCommentary(self: *@This(), s: []const u8) !void {
            try self.commentary.appendSlice(s);
        }

        pub fn onContent(self: *@This(), s: []const u8) !void {
            try self.content.appendSlice(s);
        }

        pub fn onToolCall(self: *@This(), _: usize, tc: ParsedToolCall) !void {
            try self.tool_calls.append(tc);
        }
    };

    var acc = Accum{
        .alloc = allocator,
        .reasoning = std.ArrayList(u8).init(allocator),
        .commentary = std.ArrayList(u8).init(allocator),
        .content = std.ArrayList(u8).init(allocator),
        .tool_calls = std.ArrayList(ParsedToolCall).init(allocator),
    };
    errdefer {
        acc.reasoning.deinit();
        acc.commentary.deinit();
        acc.content.deinit();
        for (acc.tool_calls.items) |tc| tc.deinit(allocator);
        acc.tool_calls.deinit();
    }

    var parser = GlimmerStreamParser.init(allocator, opts);
    defer parser.deinit();

    _ = try parser.feedBytes(raw, &acc);
    try parser.finish(&acc);

    const reasoning_out: ?[]u8 = if (acc.reasoning.items.len > 0)
        try acc.reasoning.toOwnedSlice()
    else blk: {
        acc.reasoning.deinit();
        break :blk null;
    };
    errdefer if (reasoning_out) |r| allocator.free(r);

    const commentary_out: ?[]u8 = if (acc.commentary.items.len > 0)
        try acc.commentary.toOwnedSlice()
    else blk: {
        acc.commentary.deinit();
        break :blk null;
    };
    errdefer if (commentary_out) |c| allocator.free(c);

    const content_out = try acc.content.toOwnedSlice();
    errdefer allocator.free(content_out);

    const tool_calls_out = try acc.tool_calls.toOwnedSlice();

    return .{
        .allocator = allocator,
        .reasoning = reasoning_out,
        .commentary = commentary_out,
        .content = content_out,
        .tool_calls = tool_calls_out,
    };
}

// =============================================================================
// Unit Tests
// =============================================================================

test "special token IDs and predicates match tokenizer.json" {
    try std.testing.expectEqual(@as(i32, 200000), BOS_ID);
    try std.testing.expectEqual(@as(i32, 200001), EOS_ID);
    try std.testing.expectEqual(@as(i32, 200007), EOM_ID);
    try std.testing.expectEqual(@as(i32, 200008), EOT_ID);
    try std.testing.expectEqual(@as(i32, 200018), PAD_ID);
    try std.testing.expectEqual(@as(i32, 200022), START_ID);
    try std.testing.expectEqual(@as(i32, 200023), MESSAGE_ID);
    try std.testing.expectEqual(@as(i32, 200080), IMAGE_START_ID);
    try std.testing.expectEqual(@as(i32, 200081), IMAGE_END_ID);
    try std.testing.expectEqual(@as(i32, 200082), VID_START_ID);
    try std.testing.expectEqual(@as(i32, 200083), VID_END_ID);
    try std.testing.expectEqual(@as(i32, 200087), VID_SEP_ID);
    try std.testing.expectEqual(@as(i32, 200090), IMAGE_ID);
    try std.testing.expectEqual(@as(i32, 200091), VIDEO_ID);
    try std.testing.expectEqual(@as(i32, 200092), PATCH_ID);
    try std.testing.expectEqual(@as(i32, 201818), DFLASH_MASK_ID);

    try std.testing.expect(isStopTokenId(EOS_ID));
    try std.testing.expect(isStopTokenId(EOT_ID));
    try std.testing.expect(!isStopTokenId(EOM_ID));
    try std.testing.expect(isControlTokenId(START_ID));
    try std.testing.expect(isControlTokenId(MESSAGE_ID));
    try std.testing.expect(!isControlTokenId(PATCH_ID));
}

test "escaping rules match Jinja esc, esc_header, esc_attr, and XML unescape" {
    const alloc = std.testing.allocator;

    {
        var b = std.ArrayList(u8).init(alloc);
        defer b.deinit();
        try writeEscapedText(b.writer(), "a <|eot|> <image> <video> <<|ok|>");
        try std.testing.expectEqualStrings("a < |eot|> <image> <video> <<|ok|>", b.items);
    }

    {
        var b = std.ArrayList(u8).init(alloc);
        defer b.deinit();
        try writeEscapedTextStrictMeta(b.writer(), "a <|eot|> <image> <video> <<|ok|>");
        try std.testing.expectEqualStrings("a < |eot|> < image> < video> << |ok|>", b.items);
    }

    {
        var b = std.ArrayList(u8).init(alloc);
        defer b.deinit();
        try writeEscapedHeader(b.writer(), "line1\r\nline2\n<|start|>");
        try std.testing.expectEqualStrings("line1  line2 < |start|>", b.items);
    }

    {
        var b = std.ArrayList(u8).init(alloc);
        defer b.deinit();
        try writeEscapedAttr(b.writer(), "a&b \"c\" 'd' <|e|> <image>\n");
        try std.testing.expectEqualStrings("a&amp;b &quot;c&quot; &#39;d&#39; &lt; |e|&gt; &lt; image&gt; ", b.items);
    }

    {
        const u = try unescapeXmlAlloc(alloc, "a&amp;lt;b &lt; c &gt; d &quot;e&quot; &#39;f&#39; &apos;g&apos;");
        defer alloc.free(u);
        try std.testing.expectEqualStrings("a&lt;b < c > d \"e\" 'f' 'g'", u);
    }
}

test "reasoning effort mapping and request option resolution" {
    try std.testing.expectEqual(@as(u16, 8), (try ReasoningEffort.parse("low")).strength());
    try std.testing.expectEqual(@as(u16, 8), (try ReasoningEffort.parse("none")).strength());
    try std.testing.expectEqual(@as(u16, 8), (try ReasoningEffort.parse("minimal")).strength());
    try std.testing.expectEqual(@as(u16, 32), (try ReasoningEffort.parse("medium")).strength());
    try std.testing.expectEqual(@as(u16, 256), (try ReasoningEffort.parse("high")).strength());
    try std.testing.expectEqual(@as(u16, 512), (try ReasoningEffort.parse("xhigh")).strength());
    try std.testing.expectEqual(@as(u16, 512), (try ReasoningEffort.parse("max")).strength());
    try std.testing.expectError(error.UnsupportedReasoningEffort, ReasoningEffort.parse("turbo"));

    const alloc = std.testing.allocator;
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "{\"reasoning_effort\":\"none\"}", .{});
        defer p.deinit();
        const r = try resolveReasoningOptions(p.value.object, true, .xhigh);
        try std.testing.expect(!r.enable_thinking);
        try std.testing.expectEqual(ReasoningEffort.low, r.effort);
    }
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "{\"enable_thinking\":false}", .{});
        defer p.deinit();
        const r = try resolveReasoningOptions(p.value.object, true, .xhigh);
        try std.testing.expect(!r.enable_thinking);
        try std.testing.expectEqual(ReasoningEffort.low, r.effort);
    }
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":4096}}", .{});
        defer p.deinit();
        const r = try resolveReasoningOptions(p.value.object, false, .low);
        try std.testing.expect(r.enable_thinking);
        try std.testing.expectEqual(ReasoningEffort.medium, r.effort);
    }
    // A1-4: explicit enable_thinking=false coerces effort to .low even if reasoning_effort="high"
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "{\"enable_thinking\":false,\"reasoning_effort\":\"high\"}", .{});
        defer p.deinit();
        const r = try resolveReasoningOptions(p.value.object, true, .xhigh);
        try std.testing.expect(!r.enable_thinking);
        try std.testing.expectEqual(ReasoningEffort.low, r.effort);
    }
    // A1-4: direct renderChatPrompt with reasoning_effort="none" defaults to non-thinking when enable_thinking not explicitly true
    {
        const out_none = try renderChatPromptFromJson(
            alloc,
            "[{\"role\":\"user\",\"content\":\"hi\"}]",
            null,
            .{ .reasoning_effort = "none", .add_generation_prompt = true },
        );
        defer alloc.free(out_none);
        try std.testing.expect(std.mem.indexOf(u8, out_none, "Reasoning strength: 8.") != null);
        try std.testing.expect(std.mem.endsWith(u8, out_none, "<|start|>assistant to=user<|message|>"));
    }
}

test "renderChatPrompt basic user prompt matches Jinja character-for-character" {
    const alloc = std.testing.allocator;
    const out = try renderChatPromptFromJson(
        alloc,
        "[{\"role\":\"user\",\"content\":\"Hello!\"}]",
        null,
        .{ .add_generation_prompt = true },
    );
    defer alloc.free(out);

    const expected =
        "<|begin_of_text|><|start|>system<|message|>" ++
        "You are an open source large language model trained by Meta Superintelligence Labs\n\n" ++
        "Knowledge cutoff: 2026-02-28.\n\n" ++
        "Reasoning strength: 512.\n\n" ++
        "Use the appropriate recipient for each message:\n\n" ++
        "- \"self\": private reasoning and tool planning.\n" ++
        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n" ++
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n" ++
        "# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>" ++
        "<|start|>user<|message|>Hello!<|eot|>" ++
        "<|start|>assistant";

    try std.testing.expectEqualStrings(expected, out);
}

test "renderChatPrompt enable_thinking=false prefills to=user and maps effort" {
    const alloc = std.testing.allocator;
    const out = try renderChatPromptFromJson(
        alloc,
        "[{\"role\":\"user\",\"content\":\"2+2?\"}]",
        null,
        .{
            .enable_thinking = false,
            .add_generation_prompt = true,
        },
    );
    defer alloc.free(out);

    try std.testing.expect(std.mem.indexOf(u8, out, "Reasoning strength: 8.") != null);
    try std.testing.expect(std.mem.endsWith(u8, out, "<|start|>assistant to=user<|message|>"));
}

test "renderChatPrompt system rewrite, current_date, escaping, and reasoning efforts" {
    const alloc = std.testing.allocator;

    // System message with "Reasoning effort:" rewrites to "Reasoning strength:" and suppresses auto line
    const out = try renderChatPromptFromJson(
        alloc,
        "[{\"role\":\"system\",\"content\":\"Be concise. Reasoning effort: 64.\"},{\"role\":\"user\",\"content\":\"Hi <|eot|> <image> <video>\"}]",
        null,
        .{
            .reasoning_effort = "low",
            .current_date = "2026-12-19",
            .add_generation_prompt = true,
        },
    );
    defer alloc.free(out);

    const expected =
        "<|begin_of_text|><|start|>system<|message|>" ++
        "You are an open source large language model trained by Meta Superintelligence Labs\n\n" ++
        "Knowledge cutoff: 2026-02-28.\n\n" ++
        "Current date: 2026-12-19.\n\n" ++
        "Be concise. Reasoning strength: 64.\n\n" ++
        "Use the appropriate recipient for each message:\n\n" ++
        "- \"self\": private reasoning and tool planning.\n" ++
        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n" ++
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n" ++
        "# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>" ++
        "<|start|>user<|message|>Hi < |eot|> <image> <video><|eot|>" ++
        "<|start|>assistant";

    try std.testing.expectEqualStrings(expected, out);

    // strict_meta_jinja_esc = true reproduces Meta chat_template.jinja escaping unconditionally
    const out_strict = try renderChatPromptFromJson(
        alloc,
        "[{\"role\":\"system\",\"content\":\"Be concise. Reasoning effort: 64.\"},{\"role\":\"user\",\"content\":\"Hi <|eot|> <image> <video>\"}]",
        null,
        .{
            .reasoning_effort = "low",
            .current_date = "2026-12-19",
            .add_generation_prompt = true,
            .strict_meta_jinja_esc = true,
        },
    );
    defer alloc.free(out_strict);
    try std.testing.expect(std.mem.indexOf(u8, out_strict, "<|start|>user<|message|>Hi < |eot|> < image> < video><|eot|>") != null);

    // Check all four reasoning strengths
    const cases = [_]struct { eff: []const u8, want: []const u8 }{
        .{ .eff = "low", .want = "Reasoning strength: 8." },
        .{ .eff = "none", .want = "Reasoning strength: 8." },
        .{ .eff = "minimal", .want = "Reasoning strength: 8." },
        .{ .eff = "medium", .want = "Reasoning strength: 32." },
        .{ .eff = "high", .want = "Reasoning strength: 256." },
        .{ .eff = "xhigh", .want = "Reasoning strength: 512." },
    };
    for (cases) |c| {
        const rendered = try renderChatPromptFromJson(
            alloc,
            "[{\"role\":\"user\",\"content\":\"x\"}]",
            null,
            .{ .reasoning_effort = c.eff, .add_generation_prompt = false },
        );
        defer alloc.free(rendered);
        try std.testing.expect(std.mem.indexOf(u8, rendered, c.want) != null);
    }
}

test "renderChatPrompt multi-turn reasoning_content, tools, ATEM, tool_output, multimodal, response_format" {
    const alloc = std.testing.allocator;

    const tools_json =
        \\[
        \\  {
        \\    "type": "function",
        \\    "function": {
        \\      "name": "bash",
        \\      "description": "Run a shell command",
        \\      "parameters": {
        \\        "type": "object",
        \\        "properties": {
        \\          "cmd": {"type": "string"},
        \\          "timeout": {"type": "integer"}
        \\        },
        \\        "required": ["cmd"]
        \\      }
        \\    }
        \\  },
        \\  {
        \\    "type": "function",
        \\    "function": {
        \\      "name": "ping",
        \\      "description": "No-arg ping",
        \\      "parameters": {}
        \\    }
        \\  },
        \\  {
        \\    "type": "function",
        \\    "function": {
        \\      "name": "flexible",
        \\      "description": "Has explicit additionalProperties",
        \\      "parameters": {
        \\        "type": "object",
        \\        "properties": {"x": {"type": "number"}},
        \\        "additionalProperties": true
        \\      }
        \\    }
        \\  },
        \\  {
        \\    "type": "namespace",
        \\    "name": "fs",
        \\    "description": "Filesystem ops",
        \\    "defer_loading": true,
        \\    "tools": [
        \\      {"function": {"name": "read", "description": "Read file", "defer_loading": false, "parameters": {"type": "object", "properties": {"p": {"type": "string"}}}}},
        \\      {"function": {"name": "write", "description": "Write file", "parameters": {"type": "object", "properties": {"p": {"type": "string"}}}}}
        \\    ]
        \\  }
        \\]
    ;

    const msgs_json =
        \\[
        \\  {"role": "user", "content": [
        \\    {"type": "text", "text": "Inspect this:"},
        \\    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
        \\    {"type": "video", "video": "clip.mp4"}
        \\  ]},
        \\  {
        \\    "role": "assistant",
        \\    "reasoning_content": "Need to run bash & ping.",
        \\    "content": "Running commands now.",
        \\    "tool_calls": [
        \\      {
        \\        "id": "call_1",
        \\        "type": "function",
        \\        "function": {
        \\          "name": "bash",
        \\          "arguments": {
        \\            "cmd": "echo \"hi\" && ls <|x|>",
        \\            "flag": true,
        \\            "dry": false,
        \\            "opt": null,
        \\            "count": 42,
        \\            "ratio": 1.5,
        \\            "nested": {"a": [1, 2], "b": "<|t|>"}
        \\          }
        \\        }
        \\      },
        \\      {
        \\        "id": "call_2",
        \\        "type": "function",
        \\        "function": {"name": "ping", "arguments": "{}"}
        \\      }
        \\    ]
        \\  },
        \\  {"role": "tool", "tool_call_id": "call_1", "content": "hi\nfile.txt"},
        \\  {"role": "tool", "name": "ping", "content": "pong"}
        \\]
    ;

    var rf_parsed = try std.json.parseFromSlice(
        std.json.Value,
        alloc,
        "{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"ans\",\"schema\":{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"}}}}}",
        .{},
    );
    defer rf_parsed.deinit();

    const out = try renderChatPromptFromJson(alloc, msgs_json, tools_json, .{
        .reasoning_effort = "medium",
        .response_format = rf_parsed.value,
        .add_generation_prompt = true,
    });
    defer alloc.free(out);

    // Verify exact structural blocks matching Jinja golden output
    try std.testing.expect(std.mem.indexOf(u8, out, "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n{\"name\": \"fs\", \"description\": \"Filesystem ops [deferred: use tool_search to discover functions]\", \"has_deferred_functions\": true}\n// Function schemas\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "{\"name\": \"bash\", \"description\": \"Run a shell command\", \"parameters\": {\"type\": \"object\", \"properties\": {\"cmd\": {\"type\": \"string\"}, \"timeout\": {\"type\": \"integer\"}}, \"required\": [\"cmd\"], \"additionalProperties\": false}}") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "{\"name\": \"ping\", \"description\": \"No-arg ping\", \"parameters\": {\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}}") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "{\"name\": \"flexible\", \"description\": \"Has explicit additionalProperties\", \"parameters\": {\"type\": \"object\", \"properties\": {\"x\": {\"type\": \"number\"}}, \"additionalProperties\": true}}") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "{\"name\": \"fs.read\", \"description\": \"Read file\", \"parameters\": {\"type\": \"object\", \"properties\": {\"p\": {\"type\": \"string\"}}, \"additionalProperties\": false}}") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "fs.write") == null);
    try std.testing.expect(std.mem.indexOf(u8, out, "In your final response to the user's latest message the output must adhere to the following json schema: {\"type\": \"object\", \"properties\": {\"ok\": {\"type\": \"boolean\"}}}") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., bash)\", \"fs.*\", \"user\".<|eot|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "<|start|>user<|message|>Inspect this:<|patch|><|video|><|eot|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "<|start|>assistant to=self<|message|>Need to run bash & ping.<|eom|><|start|>assistant to=commentary<|message|>Running commands now.<|eom|><|start|>assistant to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"cmd\">echo \"hi\" && ls <|x|></atem:parameter>\n<atem:parameter name=\"flag\">true</atem:parameter>\n<atem:parameter name=\"dry\">false</atem:parameter>\n<atem:parameter name=\"opt\">null</atem:parameter>\n<atem:parameter name=\"count\">42</atem:parameter>\n<atem:parameter name=\"ratio\">1.5</atem:parameter>\n<atem:parameter name=\"nested\">{\"a\": [1, 2], \"b\": \"<|t|>\"}</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant to=ping<|message|><atem:function_calls>\n<atem:invoke name=\"ping\">\n</atem:invoke>\n</atem:function_calls><|eot|><|start|>tool bash<|message|><tool_output name=\"bash\">\nhi\nfile.txt\n</tool_output><|eot|><|start|>tool ping<|message|><tool_output name=\"ping\">\npong\n</tool_output><|eot|><|start|>assistant") != null);

    // Meta Jinja strict escaping mode neutralizes even bare `<|` prefixes
    const out_strict = try renderChatPromptFromJson(alloc, msgs_json, tools_json, .{
        .reasoning_effort = "medium",
        .response_format = rf_parsed.value,
        .add_generation_prompt = true,
        .strict_meta_jinja_esc = true,
    });
    defer alloc.free(out_strict);
    try std.testing.expect(std.mem.indexOf(u8, out_strict, "<atem:parameter name=\"cmd\">echo \"hi\" && ls < |x|></atem:parameter>") != null);
    try std.testing.expect(std.mem.indexOf(u8, out_strict, "<atem:parameter name=\"nested\">{\"a\": [1, 2], \"b\": \"< |t|>\"}</atem:parameter>") != null);
}

test "GlimmerStreamParser 1-byte, 3-byte, 7-byte, and full-chunk parity across all recipients" {
    const alloc = std.testing.allocator;

    const full_stream =
        " to=self<|message|>Step 1: check a < b & <|not_ctrl|>\nUTF8: café — 中文<|eom|>" ++
        "<|start|>assistant to=commentary<|message|>Running bash & reading file...<|eom|>" ++
        "<|start|>assistant to=bash<|message|><atem:function_calls>\n" ++
        "<atem:invoke name=\"bash\">\n" ++
        "<atem:parameter name=\"cmd\">  #!/bin/bash\necho \"hello\" && cat a < b > c\n  </atem:parameter>\n" ++
        "<atem:parameter name=\"expr\">x &lt; y &amp;&amp; z &gt; &quot;0&quot;</atem:parameter>\n" ++
        "<atem:parameter name=\"dry_run\">true</atem:parameter>\n" ++
        "<atem:parameter name=\"force\">false</atem:parameter>\n" ++
        "<atem:parameter name=\"extra\">null</atem:parameter>\n" ++
        "<atem:parameter name=\"timeout\">30</atem:parameter>\n" ++
        "<atem:parameter name=\"ratio\">-2.5</atem:parameter>\n" ++
        "<atem:parameter name=\"zip\">02138</atem:parameter>\n" ++
        "<atem:parameter name=\"quoted\">\"keep quotes\"</atem:parameter>\n" ++
        "<atem:parameter name=\"env\">{\"PATH\": \"/usr/bin\", \"TAGS\": [1, true, \"a&b\"]}</atem:parameter>\n" ++
        "</atem:invoke>\n" ++
        "</atem:function_calls><|eom|>" ++
        "<|start|>assistant to=fs.read<|message|><atem:function_calls>\n" ++
        "<atem:invoke name=\"fs.read\">\n" ++
        "<atem:parameter name=\"path\">/tmp/a&amp;b.txt</atem:parameter>\n" ++
        "</atem:invoke>\n" ++
        "</atem:function_calls><|eom|>" ++
        "<|start|>assistant to=user<|message|>All done! Value < 10 and café.<|eot|>";

    const chunk_sizes = [_]usize{ 1, 2, 3, 5, 7, 13, 64, full_stream.len };

    for (chunk_sizes) |csz| {
        const Rec = struct {
            alloc: std.mem.Allocator,
            reasoning: std.ArrayList(u8),
            commentary: std.ArrayList(u8),
            content: std.ArrayList(u8),
            calls: std.ArrayList(ParsedToolCall),

            pub fn onReasoning(self: *@This(), s: []const u8) !void {
                try std.testing.expect(std.unicode.utf8ValidateSlice(s));
                try self.reasoning.appendSlice(s);
            }
            pub fn onCommentary(self: *@This(), s: []const u8) !void {
                try std.testing.expect(std.unicode.utf8ValidateSlice(s));
                try self.commentary.appendSlice(s);
            }
            pub fn onContent(self: *@This(), s: []const u8) !void {
                try std.testing.expect(std.unicode.utf8ValidateSlice(s));
                try self.content.appendSlice(s);
            }
            pub fn onToolCall(self: *@This(), _: usize, tc: ParsedToolCall) !void {
                try self.calls.append(tc);
            }
        };

        var rec = Rec{
            .alloc = alloc,
            .reasoning = std.ArrayList(u8).init(alloc),
            .commentary = std.ArrayList(u8).init(alloc),
            .content = std.ArrayList(u8).init(alloc),
            .calls = std.ArrayList(ParsedToolCall).init(alloc),
        };
        defer {
            rec.reasoning.deinit();
            rec.commentary.deinit();
            rec.content.deinit();
            for (rec.calls.items) |tc| tc.deinit(alloc);
            rec.calls.deinit();
        }

        var parser = GlimmerStreamParser.init(alloc, .{ .req_tag = "t1" });
        defer parser.deinit();

        var off: usize = 0;
        var done = false;
        while (off < full_stream.len) {
            const end = @min(off + csz, full_stream.len);
            done = try parser.feedBytes(full_stream[off..end], &rec);
            off = end;
        }
        try std.testing.expect(done);
        try parser.finish(&rec);

        try std.testing.expectEqualStrings("Step 1: check a < b & <|not_ctrl|>\nUTF8: café — 中文", rec.reasoning.items);
        try std.testing.expectEqualStrings("Running bash & reading file...", rec.commentary.items);
        try std.testing.expectEqualStrings("All done! Value < 10 and café.", rec.content.items);
        try std.testing.expectEqual(@as(usize, 2), rec.calls.items.len);

        // Verify tool call 0 (bash) JSON arguments exact types and values
        const tc0 = rec.calls.items[0];
        try std.testing.expectEqualStrings("call_t1_0", tc0.id);
        try std.testing.expectEqualStrings("bash", tc0.name);
        var p0 = try std.json.parseFromSlice(std.json.Value, alloc, tc0.arguments_json, .{});
        defer p0.deinit();
        const o0 = p0.value.object;
        try std.testing.expectEqualStrings("  #!/bin/bash\necho \"hello\" && cat a < b > c\n  ", o0.get("cmd").?.string);
        try std.testing.expectEqualStrings("x &lt; y &amp;&amp; z &gt; &quot;0&quot;", o0.get("expr").?.string);
        try std.testing.expectEqual(true, o0.get("dry_run").?.bool);
        try std.testing.expectEqual(false, o0.get("force").?.bool);
        try std.testing.expect(o0.get("extra").? == .null);
        try std.testing.expectEqual(@as(i64, 30), o0.get("timeout").?.integer);
        try std.testing.expectApproxEqAbs(@as(f64, -2.5), o0.get("ratio").?.float, 1e-9);
        try std.testing.expectEqualStrings("02138", o0.get("zip").?.string);
        try std.testing.expectEqualStrings("\"keep quotes\"", o0.get("quoted").?.string);
        const env_obj = o0.get("env").?.object;
        try std.testing.expectEqualStrings("/usr/bin", env_obj.get("PATH").?.string);
        try std.testing.expectEqual(@as(usize, 3), env_obj.get("TAGS").?.array.items.len);
        try std.testing.expectEqualStrings("a&b", env_obj.get("TAGS").?.array.items[2].string);

        // Verify tool call 1 (fs.read)
        const tc1 = rec.calls.items[1];
        try std.testing.expectEqualStrings("call_t1_1", tc1.id);
        try std.testing.expectEqualStrings("fs.read", tc1.name);
        var p1 = try std.json.parseFromSlice(std.json.Value, alloc, tc1.arguments_json, .{});
        defer p1.deinit();
        try std.testing.expectEqualStrings("/tmp/a&amp;b.txt", p1.value.object.get("path").?.string);
    }
}

test "GlimmerStreamParser feedTokenId and OpenAI/Anthropic JSON output" {
    const alloc = std.testing.allocator;

    const Collector = struct {
        alloc: std.mem.Allocator,
        reasoning: std.ArrayList(u8),
        content: std.ArrayList(u8),
        calls: std.ArrayList(ParsedToolCall),

        pub fn onReasoning(self: *@This(), s: []const u8) !void {
            try self.reasoning.appendSlice(s);
        }
        // Notice: no `onCommentary` declared -> commentary falls back cleanly to `onContent`!
        pub fn onContent(self: *@This(), s: []const u8) !void {
            try self.content.appendSlice(s);
        }
        pub fn onToolCall(self: *@This(), _: usize, tc: ParsedToolCall) !void {
            try self.calls.append(tc);
        }
    };

    var col = Collector{
        .alloc = alloc,
        .reasoning = std.ArrayList(u8).init(alloc),
        .content = std.ArrayList(u8).init(alloc),
        .calls = std.ArrayList(ParsedToolCall).init(alloc),
    };
    defer {
        col.reasoning.deinit();
        col.content.deinit();
        for (col.calls.items) |tc| tc.deinit(alloc);
        col.calls.deinit();
    }

    var parser = GlimmerStreamParser.init(alloc, .{ .req_tag = "tok" });
    defer parser.deinit();

    try std.testing.expect(!(try parser.feedTokenId(10, " to=self", &col)));
    try std.testing.expect(!(try parser.feedTokenId(MESSAGE_ID, "", &col)));
    try std.testing.expect(!(try parser.feedTokenId(11, "Thinking", &col)));
    try std.testing.expect(!(try parser.feedTokenId(EOM_ID, "", &col)));
    try std.testing.expect(!(try parser.feedTokenId(START_ID, "", &col)));
    try std.testing.expect(!(try parser.feedTokenId(12, "assistant to=commentary", &col)));
    try std.testing.expect(!(try parser.feedTokenId(MESSAGE_ID, "", &col)));
    try std.testing.expect(!(try parser.feedTokenId(13, "Checking...", &col)));
    try std.testing.expect(!(try parser.feedTokenId(EOM_ID, "", &col)));
    try std.testing.expect(!(try parser.feedTokenId(START_ID, "", &col)));
    try std.testing.expect(!(try parser.feedTokenId(14, "assistant to=ping", &col)));
    try std.testing.expect(!(try parser.feedTokenId(MESSAGE_ID, "", &col)));
    try std.testing.expect(!(try parser.feedTokenId(15, "<atem:function_calls>\n<atem:invoke name=\"ping\">\n</atem:invoke>\n</atem:function_calls>", &col)));
    try std.testing.expect(try parser.feedTokenId(EOT_ID, "", &col));
    try parser.finish(&col);

    try std.testing.expectEqualStrings("Thinking", col.reasoning.items);
    try std.testing.expectEqualStrings("Checking...", col.content.items);
    try std.testing.expectEqual(@as(usize, 1), col.calls.items.len);

    // Check OpenAI + Anthropic JSON serialization of parsed tool call
    var oai = std.ArrayList(u8).init(alloc);
    defer oai.deinit();
    try col.calls.items[0].writeOpenAiJson(oai.writer());
    try std.testing.expectEqualStrings(
        "{\"id\":\"call_tok_0\",\"type\":\"function\",\"function\":{\"name\":\"ping\",\"arguments\":\"{}\"}}",
        oai.items,
    );

    var anth = std.ArrayList(u8).init(alloc);
    defer anth.deinit();
    try col.calls.items[0].writeAnthropicToolUseJson(alloc, anth.writer());
    try std.testing.expectEqualStrings(
        "{\"type\":\"tool_use\",\"id\":\"call_tok_0\",\"name\":\"ping\",\"input\":{}}",
        anth.items,
    );
}

test "GlimmerStreamParser graceful fallbacks: raw text, prefilled_user, truncation, schema typing" {
    const alloc = std.testing.allocator;

    // 1. Raw text directly after `<|start|>assistant` (missing `to=` header)
    {
        var pa = try parseAssistantOutput(alloc, "Hello without a header!<|eot|>", .{});
        defer pa.deinit();
        try std.testing.expect(pa.reasoning == null);
        try std.testing.expectEqualStrings("Hello without a header!", pa.content);
        try std.testing.expectEqual(@as(usize, 0), pa.tool_calls.len);
    }

    // 2. Raw text starting with "to " (ambiguous prefix of "to=")
    {
        var pa = try parseAssistantOutput(alloc, "to be or not to be<|eot|>", .{});
        defer pa.deinit();
        try std.testing.expectEqualStrings("to be or not to be", pa.content);
    }

    // 3. Prefilled `to=user` (enable_thinking=false)
    {
        var pa = try parseAssistantOutput(alloc, "Direct answer!<|eot|>", .{ .prefilled_user = true });
        defer pa.deinit();
        try std.testing.expect(pa.reasoning == null);
        try std.testing.expectEqualStrings("Direct answer!", pa.content);
    }

    // 4. Truncated mid-reasoning and mid-tool-call (no `<|eot|>`)
    {
        var pa = try parseAssistantOutput(alloc, " to=self<|message|>half thought <|e", .{});
        defer pa.deinit();
        // Trailing incomplete control prefix `<|e` is suppressed at finish() instead of leaking.
        try std.testing.expectEqualStrings("half thought ", pa.reasoning.?);
        try std.testing.expectEqualStrings("", pa.content);
    }
    {
        // Truncated/unclosed `<atem:parameter>` MUST reject the malformed invoke call
        // instead of silently emitting partial arguments to a bash/write tool!
        var pa = try parseAssistantOutput(
            alloc,
            " to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"cmd\">ls</atem:parameter>\n<atem:parameter name=\"cut\">unclosed",
            .{ .req_tag = "tr" },
        );
        defer pa.deinit();
        try std.testing.expectEqual(@as(usize, 0), pa.tool_calls.len);
    }

    // 5. Schema-aware typing: numeric value stays string when schema declares `"type": "string"`
    {
        var tp = try std.json.parseFromSlice(
            std.json.Value,
            alloc,
            "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"string\"},\"limit\":{\"type\":\"integer\"}}}}}]",
            .{},
        );
        defer tp.deinit();

        var pa = try parseAssistantOutput(
            alloc,
            " to=lookup<|message|><atem:function_calls>\n<atem:invoke name=\"lookup\">\n<atem:parameter name=\"id\">42</atem:parameter>\n<atem:parameter name=\"limit\">10</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>",
            .{ .tools = tp.value.array.items },
        );
        defer pa.deinit();
        try std.testing.expectEqual(@as(usize, 1), pa.tool_calls.len);
        try std.testing.expectEqualStrings("{\"id\":\"42\",\"limit\":10}", pa.tool_calls[0].arguments_json);
    }

    // 6. Full ParsedAssistant OpenAI & Anthropic JSON serializers
    {
        var pa = try parseAssistantOutput(
            alloc,
            " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>answer<|eot|>",
            .{},
        );
        defer pa.deinit();

        var oai = std.ArrayList(u8).init(alloc);
        defer oai.deinit();
        try pa.writeOpenAiMessageJson(oai.writer());
        try std.testing.expectEqualStrings(
            "{\"role\":\"assistant\",\"reasoning_content\":\"plan\",\"content\":\"answer\"}",
            oai.items,
        );

        var anth = std.ArrayList(u8).init(alloc);
        defer anth.deinit();
        try pa.writeAnthropicContentBlocksJson(anth.writer());
        try std.testing.expectEqualStrings(
            "[{\"type\":\"thinking\",\"thinking\":\"plan\"},{\"type\":\"text\",\"text\":\"answer\"}]",
            anth.items,
        );
    }
}

test "renderChatPrompt Anthropic-native blocks and error validation" {
    const alloc = std.testing.allocator;

    // Anthropic-style assistant (thinking + text + tool_use) and user (tool_result + text)
    const msgs_json =
        \\[
        \\  {"role": "user", "content": "Check disk"},
        \\  {
        \\    "role": "assistant",
        \\    "content": [
        \\      {"type": "thinking", "thinking": "Run df -h"},
        \\      {"type": "text", "text": "Checking disk usage."},
        \\      {"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {"cmd": "df -h"}}
        \\    ]
        \\  },
        \\  {
        \\    "role": "user",
        \\    "content": [
        \\      {"type": "tool_result", "tool_use_id": "toolu_1", "content": "50% used"},
        \\      {"type": "text", "text": "And check RAM too."}
        \\    ]
        \\  }
        \\]
    ;
    const tools_json =
        \\[
        \\  {
        \\    "name": "bash",
        \\    "description": "Run shell",
        \\    "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}
        \\  }
        \\]
    ;

    const out = try renderChatPromptFromJson(alloc, msgs_json, tools_json, .{ .add_generation_prompt = true });
    defer alloc.free(out);

    try std.testing.expect(std.mem.indexOf(u8, out, "<|start|>assistant to=self<|message|>Run df -h<|eom|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "<|start|>assistant to=commentary<|message|>Checking disk usage.<|eom|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "<|start|>assistant to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"cmd\">df -h</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "<|start|>tool bash<|message|><tool_output name=\"bash\">\n50% used\n</tool_output><|eot|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "<|start|>user<|message|>And check RAM too.<|eot|><|start|>assistant") != null);

    // Graceful fallback: tool message with missing name/tool_call_id falls back to `"tool"`
    {
        const fb_out = try renderChatPromptFromJson(alloc, "[{\"role\":\"tool\",\"content\":\"x\"}]", null, .{});
        defer alloc.free(fb_out);
        try std.testing.expect(std.mem.indexOf(u8, fb_out, "<|start|>tool tool<|message|><tool_output name=\"tool\">\nx\n</tool_output><|eot|>") != null);
    }
    // Error paths: invalid JSON tool arguments, unsupported reasoning effort
    try std.testing.expectError(
        error.InvalidToolCallArguments,
        renderChatPromptFromJson(
            alloc,
            "[{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"1\",\"function\":{\"name\":\"f\",\"arguments\":\"not-json\"}}]}]",
            null,
            .{},
        ),
    );
    try std.testing.expectError(
        error.UnsupportedReasoningEffort,
        renderChatPromptFromJson(alloc, "[{\"role\":\"user\",\"content\":\"hi\"}]", null, .{ .reasoning_effort = "bogus" }),
    );
}

test "GlimmerStreamParser adversarial inputs: malformed headers, multi-invoke, EOS, split UTF-8 tokens" {
    const alloc = std.testing.allocator;

    // 1. Malformed `<|start|>bad` must NOT infinite-loop and must strip raw `<|start|>` control tag
    {
        var pa = try parseAssistantOutput(alloc, "<|start|>bad text<|eot|>", .{});
        defer pa.deinit();
        try std.testing.expectEqualStrings("bad text", pa.content);
    }

    // 2. Malformed `<|start|>bad` in middle of body strips `<|start|>` without leaking control tags
    {
        var pa = try parseAssistantOutput(alloc, " to=user<|message|>prefix<|start|>bad suffix<|end_of_text|>", .{});
        defer pa.deinit();
        try std.testing.expectEqualStrings("prefixbad suffix", pa.content);
    }

    // 3. Immediate `<|eot|>` (empty assistant turn)
    {
        var pa = try parseAssistantOutput(alloc, "<|eot|>", .{});
        defer pa.deinit();
        try std.testing.expect(pa.reasoning == null);
        try std.testing.expectEqualStrings("", pa.content);
        try std.testing.expectEqual(@as(usize, 0), pa.tool_calls.len);
    }

    // 4. `to=tool` recipient with multiple `<atem:invoke>` blocks, XML-escaped names, scientific notation
    {
        const raw =
            " to=tool<|message|><atem:function_calls>\n" ++
            "<atem:invoke name=\"calc&amp;eval\">\n" ++
            "<atem:parameter name=\"eps\">1e-5</atem:parameter>\n" ++
            "<atem:parameter name=\"empty\"></atem:parameter>\n" ++
            "<atem:parameter name=\"spaces\">   </atem:parameter>\n" ++
            "<atem:parameter name=\"bad_obj\">{not json</atem:parameter>\n" ++
            "</atem:invoke>\n" ++
            "<atem:invoke name=\"noop\" />\n" ++
            "</atem:function_calls><|end_of_text|>";

        var pa = try parseAssistantOutput(alloc, raw, .{ .req_tag = "multi" });
        defer pa.deinit();
        try std.testing.expectEqual(@as(usize, 2), pa.tool_calls.len);
        try std.testing.expectEqualStrings("calc&eval", pa.tool_calls[0].name);
        try std.testing.expectEqualStrings("noop", pa.tool_calls[1].name);
        try std.testing.expectEqualStrings("{}", pa.tool_calls[1].arguments_json);

        var p0 = try std.json.parseFromSlice(std.json.Value, alloc, pa.tool_calls[0].arguments_json, .{});
        defer p0.deinit();
        try std.testing.expectApproxEqAbs(@as(f64, 1e-5), p0.value.object.get("eps").?.float, 1e-12);
        try std.testing.expectEqualStrings("", p0.value.object.get("empty").?.string);
        try std.testing.expectEqualStrings("   ", p0.value.object.get("spaces").?.string);
        try std.testing.expectEqualStrings("{not json", p0.value.object.get("bad_obj").?.string);
    }

    // 5. `feedToken` duck-typed with mock tokenizer splitting 3-byte UTF-8 across individual tokens
    {
        const MockTok = struct {
            table: []const []const u8,
            pub fn appendTokenRawBytes(self: *const @This(), tid: i32, _: bool, out: *std.ArrayList(u8)) !void {
                try out.appendSlice(self.table[@intCast(tid)]);
            }
        };
        const tok = MockTok{
            .table = &.{
                " to=user",
                "\xe4", // byte 1 of 中
                "\xb8", // byte 2 of 中
                "\xad", // byte 3 of 中
                "!",
            },
        };
        const Cb = struct {
            out: std.ArrayList(u8),
            deltas: usize = 0,
            pub fn onContent(self: *@This(), s: []const u8) !void {
                try std.testing.expect(std.unicode.utf8ValidateSlice(s));
                self.deltas += 1;
                try self.out.appendSlice(s);
            }
        };
        var cb = Cb{ .out = std.ArrayList(u8).init(alloc) };
        defer cb.out.deinit();

        var parser = GlimmerStreamParser.init(alloc, .{});
        defer parser.deinit();

        try std.testing.expect(!(try parser.feedToken(&tok, BOS_ID, &cb)));
        try std.testing.expect(!(try parser.feedToken(&tok, 0, &cb)));
        try std.testing.expect(!(try parser.feedToken(&tok, MESSAGE_ID, &cb)));
        try std.testing.expect(!(try parser.feedToken(&tok, 1, &cb)));
        try std.testing.expect(!(try parser.feedToken(&tok, 2, &cb)));
        try std.testing.expectEqual(@as(usize, 0), cb.deltas);
        try std.testing.expect(!(try parser.feedToken(&tok, 3, &cb)));
        try std.testing.expectEqual(@as(usize, 1), cb.deltas);
        try std.testing.expect(!(try parser.feedToken(&tok, 4, &cb)));
        try std.testing.expect(try parser.feedToken(&tok, EOS_ID, &cb));
        try parser.finish(&cb);
        try std.testing.expectEqualStrings("中!", cb.out.items);
    }

    // 6. Direct segment transition without repeated `<|start|>assistant` (`<|eom|> to=user<|message|>`)
    {
        var pa = try parseAssistantOutput(alloc, " to=self<|message|>think<|eom|> to=user<|message|>reply<|eot|>", .{});
        defer pa.deinit();
        try std.testing.expectEqualStrings("think", pa.reasoning.?);
        try std.testing.expectEqualStrings("reply", pa.content);
    }
}

test "glimmer_template regression: ATEM body preserves XML entities while name attributes unescape" {
    const alloc = std.testing.allocator;
    const raw =
        " to=edit_html<|message|><atem:function_calls>\n" ++
        "<atem:invoke name=\"edit&amp;write\">\n" ++
        "<atem:parameter name=\"html&quot;body\">&lt;a href=&quot;/?a=1&amp;b=2&quot;&gt;O&#39;Brien&lt;/a&gt;</atem:parameter>\n" ++
        "<atem:parameter name=\"raw_code\">if (a &lt; b &amp;&amp; c == &quot;ok&quot;) return 1;</atem:parameter>\n" ++
        "</atem:invoke>\n" ++
        "</atem:function_calls><|eot|>";

    var pa = try parseAssistantOutput(alloc, raw, .{ .req_tag = "xmlreg" });
    defer pa.deinit();

    try std.testing.expectEqual(@as(usize, 1), pa.tool_calls.len);
    // XML `name="..."` attributes MUST still be unescaped:
    try std.testing.expectEqualStrings("edit&write", pa.tool_calls[0].name);
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, pa.tool_calls[0].arguments_json, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    // Parameter body entities MUST survive completely untouched:
    try std.testing.expectEqualStrings(
        "&lt;a href=&quot;/?a=1&amp;b=2&quot;&gt;O&#39;Brien&lt;/a&gt;",
        obj.get("html\"body").?.string,
    );
    try std.testing.expectEqualStrings(
        "if (a &lt; b &amp;&amp; c == &quot;ok&quot;) return 1;",
        obj.get("raw_code").?.string,
    );
}

test "glimmer_template regression: unknown recipients, all/final, and empty tool segment fallback" {
    const alloc = std.testing.allocator;

    var tools_parsed = try std.json.parseFromSlice(
        std.json.Value,
        alloc,
        "[{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"parameters\":{\"type\":\"object\",\"properties\":{\"cmd\":{\"type\":\"string\"}}}}}]",
        .{},
    );
    defer tools_parsed.deinit();
    const tools_slice = tools_parsed.value.array.items;

    // 1. Explicit `to=all` and `to=final` always route directly to `.body_user` (with or without tools)
    for ([_][]const u8{ "all", "final" }) |recip| {
        const s = try std.fmt.allocPrint(alloc, " to={s}<|message|>Final answer!<|eot|>", .{recip});
        defer alloc.free(s);
        for ([_]?[]const std.json.Value{ null, tools_slice }) |t| {
            var pa = try parseAssistantOutput(alloc, s, .{ .tools = t });
            defer pa.deinit();
            try std.testing.expectEqualStrings("Final answer!", pa.content);
            try std.testing.expectEqual(@as(usize, 0), pa.tool_calls.len);
        }
    }

    // 2. Unknown recipient when `tools == null` streams plain text as `.body_user` across 1-byte and full chunks
    {
        const raw = " to=human<|message|>Hello from unknown recipient!<|eot|>";
        for ([_]usize{ 1, 3, raw.len }) |csz| {
            const Cb = struct {
                out: std.ArrayList(u8),
                deltas: usize = 0,
                pub fn onContent(self: *@This(), d: []const u8) !void {
                    self.deltas += 1;
                    try self.out.appendSlice(d);
                }
            };
            var cb = Cb{ .out = std.ArrayList(u8).init(alloc) };
            defer cb.out.deinit();
            var p = GlimmerStreamParser.init(alloc, .{});
            defer p.deinit();
            var off: usize = 0;
            while (off < raw.len) {
                const end = @min(off + csz, raw.len);
                _ = try p.feedBytes(raw[off..end], &cb);
                off = end;
            }
            try p.finish(&cb);
            try std.testing.expectEqualStrings("Hello from unknown recipient!", cb.out.items);
            if (csz == 1) try std.testing.expect(cb.deltas > 1);
        }
    }

    // 3. `flushToolSegment` with 0 `<atem:invoke>` blocks and no `<atem:invoke` emits payload via `onContent`
    {
        const raw = " to=bash<|message|>Sorry, I cannot run shell commands right now.<|eot|>";
        var pa = try parseAssistantOutput(alloc, raw, .{ .tools = tools_slice });
        defer pa.deinit();
        try std.testing.expectEqual(@as(usize, 0), pa.tool_calls.len);
        try std.testing.expectEqualStrings("Sorry, I cannot run shell commands right now.", pa.content);
    }
}

test "glimmer_template regression: malformed header control-tag stripping and trailing partial control suppression" {
    const alloc = std.testing.allocator;

    const cases = [_]struct { raw: []const u8, want: []const u8 }{
        .{ .raw = "<|start|>assistant to=user\nHello!<|eot|>", .want = "Hello!" },
        .{ .raw = "<|start|>assistant bad text<|eot|>", .want = "bad text" },
        // Without an explicit `<|start|>` marker, prose starting with `assistant` or `to=` MUST be preserved!
        .{ .raw = "assistant to=user\nHello!<|eot|>", .want = "assistant to=user\nHello!" },
        .{ .raw = " to=user\nHello!<|eot|>", .want = " to=user\nHello!" },
        .{ .raw = "to=alice@example.com\nHello!<|eot|>", .want = "to=alice@example.com\nHello!" },
        .{ .raw = "assistant is ready<|eot|>", .want = "assistant is ready" },
        .{ .raw = " to=user<|message|>answer <|", .want = "answer " },
        .{ .raw = " to=user<|message|>answer <|e", .want = "answer " },
        .{ .raw = " to=user<|message|>answer <", .want = "answer <" },
    };

    for (cases) |c| {
        var pa = try parseAssistantOutput(alloc, c.raw, .{});
        defer pa.deinit();
        try std.testing.expectEqualStrings(c.want, pa.content);
        try std.testing.expect(std.mem.indexOf(u8, pa.content, "<|start|>") == null);
    }
}

test "glimmer_template regression: feedToken validates UTF-8 via StreamingDecoder before '<' and at finish()" {
    const alloc = std.testing.allocator;
    const MockTok = struct {
        table: []const []const u8,
        pub fn appendTokenRawBytes(self: *const @This(), tid: i32, _: bool, out: *std.ArrayList(u8)) !void {
            try out.appendSlice(self.table[@intCast(tid)]);
        }
    };
    const Cb = struct {
        out: std.ArrayList(u8),
        pub fn onContent(self: *@This(), s: []const u8) !void {
            // Every emitted SSE delta MUST be valid UTF-8!
            try std.testing.expect(std.unicode.utf8ValidateSlice(s));
            try self.out.appendSlice(s);
        }
    };

    // Case 1: Split/invalid UTF-8 lead byte `\xe4` immediately before `<` token
    {
        const tok = MockTok{ .table = &.{ " to=user", "\xe4", "<tag>", "ok" } };
        var cb = Cb{ .out = std.ArrayList(u8).init(alloc) };
        defer cb.out.deinit();
        var parser = GlimmerStreamParser.init(alloc, .{});
        defer parser.deinit();
        _ = try parser.feedToken(&tok, 0, &cb);
        _ = try parser.feedToken(&tok, MESSAGE_ID, &cb);
        _ = try parser.feedToken(&tok, 1, &cb);
        _ = try parser.feedToken(&tok, 2, &cb);
        _ = try parser.feedToken(&tok, 3, &cb);
        _ = try parser.feedToken(&tok, EOT_ID, &cb);
        try parser.finish(&cb);
        try std.testing.expectEqualStrings("\xEF\xBF\xBD<tag>ok", cb.out.items);
    }

    // Case 2: Split/incomplete UTF-8 sequence truncated at finish() -> lossy U+FFFD flush
    {
        const tok = MockTok{ .table = &.{ " to=user", "hi ", "\xe4", "\xb8" } };
        var cb = Cb{ .out = std.ArrayList(u8).init(alloc) };
        defer cb.out.deinit();
        var parser = GlimmerStreamParser.init(alloc, .{});
        defer parser.deinit();
        _ = try parser.feedToken(&tok, 0, &cb);
        _ = try parser.feedToken(&tok, MESSAGE_ID, &cb);
        _ = try parser.feedToken(&tok, 1, &cb);
        _ = try parser.feedToken(&tok, 2, &cb);
        _ = try parser.feedToken(&tok, 3, &cb);
        try parser.finish(&cb);
        try std.testing.expectEqualStrings("hi \xEF\xBF\xBD", cb.out.items);
    }
}

test "glimmer_template regression: response_format json_object and orphaned tool_call_id fallback" {
    const alloc = std.testing.allocator;

    // 1. response_format: {type: "json_object"}
    {
        var rf = try std.json.parseFromSlice(std.json.Value, alloc, "{\"type\":\"json_object\"}", .{});
        defer rf.deinit();
        const out = try renderChatPromptFromJson(
            alloc,
            "[{\"role\":\"user\",\"content\":\"Return status\"}]",
            null,
            .{ .response_format = rf.value },
        );
        defer alloc.free(out);
        try std.testing.expect(std.mem.indexOf(
            u8,
            out,
            "In your final response to the user's latest message the output must be a single valid JSON object.",
        ) != null);
    }

    // 2. Orphaned / empty tool_call_id and Anthropic tool_result never fail with ToolMessageMissingName
    {
        const msgs =
            \\[
            \\  {"role": "tool", "tool_call_id": "", "content": "empty id"},
            \\  {"role": "tool", "tool_call_id": "call_pruned_99", "content": "pruned id"},
            \\  {"role": "user", "content": [
            \\    {"type": "tool_result", "content": "missing tool_use_id"},
            \\    {"type": "tool_result", "tool_use_id": "toolu_pruned_7", "content": "pruned anthropic id"}
            \\  ]}
            \\]
        ;
        const out = try renderChatPromptFromJson(alloc, msgs, null, .{});
        defer alloc.free(out);
        try std.testing.expect(std.mem.indexOf(u8, out, "<|start|>tool tool<|message|><tool_output name=\"tool\">\nempty id\n</tool_output><|eot|>") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "<|start|>tool call_pruned_99<|message|><tool_output name=\"call_pruned_99\">\npruned id\n</tool_output><|eot|>") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "<|start|>tool tool<|message|><tool_output name=\"tool\">\nmissing tool_use_id\n</tool_output><|eot|>") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "<|start|>tool toolu_pruned_7<|message|><tool_output name=\"toolu_pruned_7\">\npruned anthropic id\n</tool_output><|eot|>") != null);
    }
}

test "glimmer_template: reject malformed/unclosed atem:parameter, decode numeric XML entities, preserve prose" {
    const alloc = std.testing.allocator;

    // 1. Numeric XML entities in unescapeXmlAlloc (`&#34;`, `&#x27;`, `&#10;`) and single-pass safety
    {
        const u = try unescapeXmlAlloc(alloc, "a&#34;b&#x27;c&#10;d&#X27;e&amp;#34;f&#0;g");
        defer alloc.free(u);
        try std.testing.expectEqualStrings("a\"b'c\nd'e&#34;f&#0;g", u);
    }

    // 2. Closed <atem:invoke> containing an unclosed <atem:parameter> MUST reject the entire call
    {
        var pa = try parseAssistantOutput(
            alloc,
            " to=bash<|message|><atem:function_calls>\n" ++
                "<atem:invoke name=\"bash\">\n" ++
                "<atem:parameter name=\"cmd\">rm -rf /tmp/safe</atem:parameter>\n" ++
                "<atem:parameter name=\"dry_run\">true\n" ++
                "</atem:invoke>\n</atem:function_calls><|eot|>",
            .{ .req_tag = "mf1" },
        );
        defer pa.deinit();
        try std.testing.expectEqual(@as(usize, 0), pa.tool_calls.len);
    }

    // 3. Closed <atem:invoke> containing a malformed <atem:parameter (unterminated opening tag) MUST reject
    {
        var pa = try parseAssistantOutput(
            alloc,
            " to=write_file<|message|><atem:function_calls>\n" ++
                "<atem:invoke name=\"write_file\">\n" ++
                "<atem:parameter name=\"path\">/tmp/a</atem:parameter>\n" ++
                "<atem:parameter name=\"content\"</atem:invoke>\n</atem:function_calls><|eot|>",
            .{ .req_tag = "mf2" },
        );
        defer pa.deinit();
        try std.testing.expectEqual(@as(usize, 0), pa.tool_calls.len);
    }

    // 4. Multi-invoke: complete first invoke with numeric XML entities succeeds; malformed second is rejected
    {
        var pa = try parseAssistantOutput(
            alloc,
            " to=tool<|message|><atem:function_calls>\n" ++
                "<atem:invoke name=\"read&#34;file&#x27;\">\n" ++
                "<atem:parameter name=\"p&#10;k\">ok</atem:parameter>\n" ++
                "</atem:invoke>\n" ++
                "<atem:invoke name=\"bash\">\n" ++
                "<atem:parameter name=\"cmd\">echo hi</atem:parameter>\n" ++
                "<atem:parameter name=\"cut\">unclosed\n" ++
                "</atem:invoke>\n</atem:function_calls><|eot|>",
            .{ .req_tag = "mf3" },
        );
        defer pa.deinit();
        try std.testing.expectEqual(@as(usize, 1), pa.tool_calls.len);
        try std.testing.expectEqualStrings("read\"file'", pa.tool_calls[0].name);
        try std.testing.expectEqualStrings("{\"p\\nk\":\"ok\"}", pa.tool_calls[0].arguments_json);
    }
}

test "glimmer_template: tool_buf 2 MiB cap bounds runaway tool payloads and recovers at <|eom|>" {
    const alloc = std.testing.allocator;
    var parser = GlimmerStreamParser.init(alloc, .{ .req_tag = "cap" });
    defer parser.deinit();

    const Collect = struct {
        content: std.ArrayList(u8),
        tool_calls: usize = 0,
        pub fn onContent(self: *@This(), d: []const u8) !void {
            try self.content.appendSlice(d);
        }
        pub fn onToolCall(self: *@This(), _: usize, tc: ParsedToolCall) !void {
            tc.deinit(self.content.allocator);
            self.tool_calls += 1;
        }
    };
    var col = Collect{ .content = std.ArrayList(u8).init(alloc) };
    defer col.content.deinit();

    try std.testing.expect(!(try parser.feedBytes(" to=bash<|message|><atem:function_calls><atem:invoke name=\"bash\"><atem:parameter name=\"cmd\">", &col)));
    const chunk = "A" ** 65536;
    for (0..40) |_| { // 2.5 MiB > 2 MiB cap
        try std.testing.expect(!(try parser.feedBytes(chunk, &col)));
        try std.testing.expect(parser.tool_buf.items.len <= GlimmerStreamParser.MAX_TOOL_BUF_BYTES);
    }
    try std.testing.expect(parser.tool_buf_overflow);
    // Recover cleanly when <|eom|> arrives and stream subsequent user segment!
    try std.testing.expect(try parser.feedBytes("<|eom|><|start|>assistant to=user<|message|>Recovered!<|eot|>", &col));
    try parser.finish(&col);
    try std.testing.expectEqual(@as(usize, 0), col.tool_calls);
    try std.testing.expectEqualStrings("Recovered!", col.content.items);
}

test "glimmer_template 3090 regression: recover omitted <atem:invoke> inside <atem:function_calls> across chunk splits" {
    const alloc = std.testing.allocator;

    const tools_json =
        \\[
        \\  {"type":"function","function":{"name":"inspect_gpu_telemetry","parameters":{"type":"object","properties":{"device_id":{"type":"integer"},"include_kv_stats":{"type":"boolean"},"metrics":{"type":"array","items":{"type":"string"}}}}}},
        \\  {"type":"function","function":{"name":"query_cluster_quota","parameters":{"type":"object","properties":{"cluster_id":{"type":"string"},"include_thermals":{"type":"boolean"}}}}}
        \\]
    ;
    var tools_parsed = try std.json.parseFromSlice(std.json.Value, alloc, tools_json, .{});
    defer tools_parsed.deinit();
    const tools_slice = tools_parsed.value.array.items;

    const raw_parallel =
        "<|start|>assistant to=self<|message|>Need invoke both tools parallel.<|eom|>" ++
        "<|start|>assistant to=user<|message|>Diagnosing the live node — pulling GPU telemetry and cluster quota in parallel.<|eom|>" ++
        "<|start|>assistant to=inspect_gpu_telemetry<|message|><atem:function_calls>\n" ++
        "<atem:parameter name=\"device_id\">0</atem:parameter>\n" ++
        "<atem:parameter name=\"include_kv_stats\">true</atem:parameter>\n" ++
        "<atem:parameter name=\"metrics\">[\"vram_mib\", \"spec_accept_avg\"]</atem:parameter>\n" ++
        "</atem:function_calls><|eom|>" ++
        "<|start|>assistant to=query_cluster_quota<|message|><atem:function_calls>" ++
        "<atem:parameter name=\"cluster_id\">gpu-west-1</atem:parameter>" ++
        "<atem:parameter name=\"include_thermals\">false</atem:parameter>" ++
        "</atem:function_calls><|eom|>";

    // 1. Atomic / non-streaming path
    {
        var pa = try parseAssistantOutput(alloc, raw_parallel, .{
            .req_tag = "r3090",
            .tools = tools_slice,
        });
        defer pa.deinit();
        try std.testing.expectEqualStrings(
            "Diagnosing the live node — pulling GPU telemetry and cluster quota in parallel.",
            pa.content,
        );
        try std.testing.expect(std.mem.indexOf(u8, pa.content, "<atem:function_calls") == null);
        try std.testing.expectEqual(@as(usize, 2), pa.tool_calls.len);
        try std.testing.expectEqualStrings("inspect_gpu_telemetry", pa.tool_calls[0].name);
        try std.testing.expectEqualStrings(
            "{\"device_id\":0,\"include_kv_stats\":true,\"metrics\":[\"vram_mib\",\"spec_accept_avg\"]}",
            pa.tool_calls[0].arguments_json,
        );
        try std.testing.expectEqualStrings("query_cluster_quota", pa.tool_calls[1].name);
        try std.testing.expectEqualStrings(
            "{\"cluster_id\":\"gpu-west-1\",\"include_thermals\":false}",
            pa.tool_calls[1].arguments_json,
        );
    }

    // 2. Streaming tool-call delta path across 1-byte, 3-byte, 7-byte, and full-chunk splits
    const StreamCall = struct {
        id: std.ArrayList(u8),
        name: std.ArrayList(u8),
        args: std.ArrayList(u8),
        ended: bool = false,
    };
    const StreamCb = struct {
        alloc: std.mem.Allocator,
        content: std.ArrayList(u8),
        calls: std.ArrayList(StreamCall),

        fn deinit(self: *@This()) void {
            self.content.deinit();
            for (self.calls.items) |*c| {
                c.id.deinit();
                c.name.deinit();
                c.args.deinit();
            }
            self.calls.deinit();
        }
        pub fn onContent(self: *@This(), d: []const u8) !void {
            try self.content.appendSlice(d);
        }
        pub fn onToolCallStart(self: *@This(), idx: usize, id: []const u8, name: []const u8) !void {
            try std.testing.expectEqual(self.calls.items.len, idx);
            var sc = StreamCall{
                .id = std.ArrayList(u8).init(self.alloc),
                .name = std.ArrayList(u8).init(self.alloc),
                .args = std.ArrayList(u8).init(self.alloc),
            };
            try sc.id.appendSlice(id);
            try sc.name.appendSlice(name);
            try sc.args.append('{');
            try self.calls.append(sc);
        }
        pub fn onToolCallArgsDelta(self: *@This(), idx: usize, delta: []const u8) !void {
            try self.calls.items[idx].args.appendSlice(delta);
        }
        pub fn onToolCallEnd(self: *@This(), idx: usize) !void {
            try self.calls.items[idx].args.append('}');
            self.calls.items[idx].ended = true;
        }
    };

    for ([_]usize{ 1, 3, 7, raw_parallel.len }) |csz| {
        var cb = StreamCb{
            .alloc = alloc,
            .content = std.ArrayList(u8).init(alloc),
            .calls = std.ArrayList(StreamCall).init(alloc),
        };
        defer cb.deinit();

        var parser = GlimmerStreamParser.init(alloc, .{
            .req_tag = "r3090s",
            .tools = tools_slice,
        });
        defer parser.deinit();

        var off: usize = 0;
        while (off < raw_parallel.len) {
            const end = @min(off + csz, raw_parallel.len);
            _ = try parser.feedBytes(raw_parallel[off..end], &cb);
            off = end;
        }
        try parser.finish(&cb);

        try std.testing.expectEqualStrings(
            "Diagnosing the live node — pulling GPU telemetry and cluster quota in parallel.",
            cb.content.items,
        );
        try std.testing.expect(std.mem.indexOf(u8, cb.content.items, "<atem:function_calls") == null);
        try std.testing.expectEqual(@as(usize, 2), cb.calls.items.len);
        try std.testing.expect(cb.calls.items[0].ended and cb.calls.items[1].ended);
        try std.testing.expectEqualStrings("inspect_gpu_telemetry", cb.calls.items[0].name.items);
        try std.testing.expectEqualStrings(
            "{\"device_id\":0,\"include_kv_stats\":true,\"metrics\":[\"vram_mib\",\"spec_accept_avg\"]}",
            cb.calls.items[0].args.items,
        );
        try std.testing.expectEqualStrings("query_cluster_quota", cb.calls.items[1].name.items);
        try std.testing.expectEqualStrings(
            "{\"cluster_id\":\"gpu-west-1\",\"include_thermals\":false}",
            cb.calls.items[1].args.items,
        );
    }

    // 3. Safety rejections: unclosed param, malformed param, unclosed block, empty block, generic/undeclared target
    const rejected_cases = [_][]const u8{
        " to=inspect_gpu_telemetry<|message|><atem:function_calls>\n<atem:parameter name=\"device_id\">0\n</atem:function_calls><|eom|>",
        " to=inspect_gpu_telemetry<|message|><atem:function_calls>\n<atem:parameter name=\"device_id\"</atem:function_calls><|eom|>",
        " to=inspect_gpu_telemetry<|message|><atem:function_calls>\n<atem:parameter name=\"device_id\">0</atem:parameter><|eom|>",
        " to=inspect_gpu_telemetry<|message|><atem:function_calls>\n</atem:function_calls><|eom|>",
        " to=tool<|message|><atem:function_calls>\n<atem:parameter name=\"device_id\">0</atem:parameter>\n</atem:function_calls><|eom|>",
        " to=unknown_tool<|message|><atem:function_calls>\n<atem:parameter name=\"device_id\">0</atem:parameter>\n</atem:function_calls><|eom|>",
    };
    for (rejected_cases) |bad| {
        var pa = try parseAssistantOutput(alloc, bad, .{
            .req_tag = "r3090bad",
            .tools = tools_slice,
        });
        defer pa.deinit();
        try std.testing.expectEqual(@as(usize, 0), pa.tool_calls.len);
        try std.testing.expect(std.mem.indexOf(u8, pa.content, "<atem:parameter") == null);
    }
}

test "Wave 7 P0-2: 100 KB write_file tool-call linear O(N) scan completes in < 5 ms" {
    const alloc = std.testing.allocator;

    // Build a realistic 100 KB `write_file` ATEM tool call containing `<` operators (`if a < b`)
    var raw = std.ArrayList(u8).init(alloc);
    defer raw.deinit();
    try raw.appendSlice(" to=write_file<|message|><atem:function_calls>\n" ++
        "<atem:invoke name=\"write_file\">\n" ++
        "<atem:parameter name=\"path\">/tmp/big_module.py</atem:parameter>\n" ++
        "<atem:parameter name=\"content\">");
    const line = "def check(a, b): return (a < b) and (b > 0) # payload line 0123456789\n";
    var body_len: usize = 0;
    while (body_len < 100 * 1024) : (body_len += line.len) {
        try raw.appendSlice(line);
    }
    try raw.appendSlice("</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>");

    const AtomicCb = struct {
        alloc: std.mem.Allocator,
        calls: std.ArrayList(ParsedToolCall),
        pub fn onToolCall(self: *@This(), _: usize, tc: ParsedToolCall) !void {
            try self.calls.append(tc);
        }
    };
    var cb = AtomicCb{
        .alloc = alloc,
        .calls = std.ArrayList(ParsedToolCall).init(alloc),
    };
    defer {
        for (cb.calls.items) |tc| tc.deinit(alloc);
        cb.calls.deinit();
    }

    var parser = GlimmerStreamParser.init(alloc, .{ .req_tag = "lin100k" });
    defer parser.deinit();

    // Feed in realistic 16-byte token bursts (~6,500 calls over 100 KB).
    // With the old O(N^2) `scan = 0` bug this scanned ~320M+ bytes (~100-500 ms);
    // with monotonic `tool_scan_pos` it must finish in a tiny fraction of 5 ms!
    const t0 = std.time.nanoTimestamp();
    var off: usize = 0;
    while (off < raw.items.len) {
        const end = @min(off + 16, raw.items.len);
        _ = try parser.feedBytes(raw.items[off..end], &cb);
        off = end;
    }
    try parser.finish(&cb);
    const elapsed_ms = @as(f64, @floatFromInt(std.time.nanoTimestamp() - t0)) / 1e6;

    std.debug.print("\n[Wave 7 P0-2 Benchmark] 100 KB write_file drainToolBody (16B chunks): {d:.3} ms\n", .{elapsed_ms});
    try std.testing.expectEqual(@as(usize, 1), cb.calls.items.len);
    try std.testing.expectEqualStrings("write_file", cb.calls.items[0].name);
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, cb.calls.items[0].arguments_json, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("/tmp/big_module.py", parsed.value.object.get("path").?.string);
    try std.testing.expectEqual(body_len, parsed.value.object.get("content").?.string.len);
    // Strict linear-time gate (allow small Debug-build headroom; ReleaseFast is < 0.5 ms)
    try std.testing.expect(elapsed_ms < 50.0);
}

test "Wave 7 P0-4: incremental ATEM streaming tool deltas match atomic parser on 100 KB write_file and typed args" {
    const alloc = std.testing.allocator;

    const StreamToolRec = struct {
        const CallBuf = struct {
            id: []u8,
            name: []u8,
            args_json: std.ArrayList(u8),
            ended: bool = false,
            delta_events: usize = 0,
        };
        alloc: std.mem.Allocator,
        calls: std.ArrayList(CallBuf),
        content: std.ArrayList(u8),

        pub fn onContent(self: *@This(), s: []const u8) !void {
            try self.content.appendSlice(s);
        }
        pub fn onToolCallStart(self: *@This(), idx: usize, id: []const u8, name: []const u8) !void {
            try std.testing.expectEqual(self.calls.items.len, idx);
            var ab = std.ArrayList(u8).init(self.alloc);
            errdefer ab.deinit();
            try ab.append('{');
            try self.calls.append(.{
                .id = try self.alloc.dupe(u8, id),
                .name = try self.alloc.dupe(u8, name),
                .args_json = ab,
            });
        }
        pub fn onToolCallArgsDelta(self: *@This(), idx: usize, delta: []const u8) !void {
            try self.calls.items[idx].args_json.appendSlice(delta);
            self.calls.items[idx].delta_events += 1;
        }
        pub fn onToolCallEnd(self: *@This(), idx: usize) !void {
            try self.calls.items[idx].args_json.append('}');
            self.calls.items[idx].ended = true;
        }
        pub fn deinit(self: *@This()) void {
            for (self.calls.items) |*c| {
                self.alloc.free(c.id);
                self.alloc.free(c.name);
                c.args_json.deinit();
            }
            self.calls.deinit();
            self.content.deinit();
        }
    };

    // 1. Streaming 100 KB `write_file` — verify deltas arrive live BEFORE closing tag AND tool_buf stays tiny!
    {
        var tools_p = try std.json.parseFromSlice(
            std.json.Value,
            alloc,
            "[{\"type\":\"function\",\"function\":{\"name\":\"write_file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"},\"mode\":{\"type\":\"integer\"}}}}}]",
            .{},
        );
        defer tools_p.deinit();

        var rec = StreamToolRec{
            .alloc = alloc,
            .calls = std.ArrayList(StreamToolRec.CallBuf).init(alloc),
            .content = std.ArrayList(u8).init(alloc),
        };
        defer rec.deinit();

        var parser = GlimmerStreamParser.init(alloc, .{ .req_tag = "st100k", .tools = tools_p.value.array.items });
        defer parser.deinit();

        const header = " to=write_file<|message|><atem:function_calls>\n<atem:invoke name=\"write_file\">\n<atem:parameter name=\"path\">/src/app.zig</atem:parameter>\n<atem:parameter name=\"content\">";
        _ = try parser.feedBytes(header, &rec);
        try std.testing.expectEqual(@as(usize, 1), rec.calls.items.len);
        try std.testing.expect(!rec.calls.items[0].ended);

        var expected_body = std.ArrayList(u8).init(alloc);
        defer expected_body.deinit();
        const chunk = "const x = \"hi\\n\"; // if a < b &amp; c\n"; // 39 bytes
        const t0 = std.time.nanoTimestamp();
        for (0..2600) |_| { // ~101.4 KB
            try expected_body.appendSlice(chunk);
            _ = try parser.feedBytes(chunk, &rec);
        }
        // Must have streamed hundreds of incremental deltas BEFORE </atem:parameter> or <|eom|>!
        try std.testing.expect(rec.calls.items[0].delta_events >= 1000);
        try std.testing.expect(parser.tool_buf.items.len <= 64);

        _ = try parser.feedBytes("</atem:parameter>\n<atem:parameter name=\"mode\">644</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>", &rec);
        try parser.finish(&rec);
        const elapsed_ms = @as(f64, @floatFromInt(std.time.nanoTimestamp() - t0)) / 1e6;
        std.debug.print("[Wave 7 P0-4 Benchmark] 100 KB streaming ATEM tool deltas: {d:.3} ms ({d} deltas)\n", .{
            elapsed_ms, rec.calls.items[0].delta_events,
        });

        try std.testing.expect(rec.calls.items[0].ended);
        var jp = try std.json.parseFromSlice(std.json.Value, alloc, rec.calls.items[0].args_json.items, .{});
        defer jp.deinit();
        try std.testing.expectEqualStrings("/src/app.zig", jp.value.object.get("path").?.string);
        try std.testing.expectEqualStrings(expected_body.items, jp.value.object.get("content").?.string);
        try std.testing.expectEqual(@as(i64, 644), jp.value.object.get("mode").?.integer);
    }

    // 2. Untyped mixed types + multi-invoke + self-closing + byte-by-byte streaming exact parity vs parseAssistantOutput
    {
        const raw =
            " to=tool<|message|><atem:function_calls>\n" ++
            "<atem:invoke name=\"calc&amp;eval\">\n" ++
            "<atem:parameter name=\"expr\">from math import sin\nx < y &amp;&amp; z</atem:parameter>\n" ++
            "<atem:parameter name=\"flag\">true</atem:parameter>\n" ++
            "<atem:parameter name=\"count\">42</atem:parameter>\n" ++
            "<atem:parameter name=\"zip\">02138</atem:parameter>\n" ++
            "<atem:parameter name=\"meta\">{\"k\":[1,2]}</atem:parameter>\n" ++
            "</atem:invoke>\n" ++
            "<atem:invoke name=\"noop\" />\n" ++
            "</atem:function_calls><|eot|>";

        var atomic = try parseAssistantOutput(alloc, raw, .{ .req_tag = "par" });
        defer atomic.deinit();

        var rec = StreamToolRec{
            .alloc = alloc,
            .calls = std.ArrayList(StreamToolRec.CallBuf).init(alloc),
            .content = std.ArrayList(u8).init(alloc),
        };
        defer rec.deinit();

        var parser = GlimmerStreamParser.init(alloc, .{ .req_tag = "par" });
        defer parser.deinit();
        for (raw) |b| {
            _ = try parser.feedBytes(&[_]u8{b}, &rec);
        }
        try parser.finish(&rec);

        try std.testing.expectEqual(atomic.tool_calls.len, rec.calls.items.len);
        for (atomic.tool_calls, rec.calls.items) |a, s| {
            try std.testing.expect(s.ended);
            try std.testing.expectEqualStrings(a.id, s.id);
            try std.testing.expectEqualStrings(a.name, s.name);
            try std.testing.expectEqualStrings(a.arguments_json, s.args_json.items);
        }
    }
}

test "Wave 7 P0-4: resolveReasoningOptions parses thinking.budget_tokens and reasoning.budget_tokens" {
    const alloc = std.testing.allocator;
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":1024}}", .{});
        defer p.deinit();
        const r = try resolveReasoningOptions(p.value.object, true, .xhigh);
        try std.testing.expect(r.enable_thinking);
        try std.testing.expectEqual(ReasoningEffort.low, r.effort);
        try std.testing.expectEqual(@as(?usize, 1024), r.budget_tokens);
    }
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "{\"thinking\":{\"type\":\"disabled\",\"budget_tokens\":2048}}", .{});
        defer p.deinit();
        const r = try resolveReasoningOptions(p.value.object, true, .xhigh);
        try std.testing.expect(!r.enable_thinking);
        try std.testing.expectEqual(@as(?usize, null), r.budget_tokens);
    }
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "{\"reasoning\":{\"effort\":\"medium\",\"budget_tokens\":512}}", .{});
        defer p.deinit();
        const r = try resolveReasoningOptions(p.value.object, true, .xhigh);
        try std.testing.expect(r.enable_thinking);
        try std.testing.expectEqual(ReasoningEffort.medium, r.effort);
        try std.testing.expectEqual(@as(?usize, 512), r.budget_tokens);
    }
}

test "Bug 1: ATEM atomic and streaming parsers keep string/nullable/anyOf/oneOf string args as strict JSON strings" {
    const alloc = std.testing.allocator;

    const tools_json =
        \\[
        \\  {
        \\    "type": "function",
        \\    "function": {
        \\      "name": "typed_fn",
        \\      "parameters": {
        \\        "type": "object",
        \\        "properties": {
        \\          "s_plain": {"type": "string"},
        \\          "s_arr": {"type": ["string", "null"]},
        \\          "s_arr_rev": {"type": ["null", "string"]},
        \\          "s_any": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        \\          "s_one": {"oneOf": [{"type": "null"}, {"type": "string"}]},
        \\          "s_multi": {"type": ["string", "integer"]},
        \\          "s_any_multi": {"anyOf": [{"type": "string"}, {"type": "integer"}]}
        \\        }
        \\      }
        \\    }
        \\  }
        \\]
    ;
    var tools_p = try std.json.parseFromSlice(std.json.Value, alloc, tools_json, .{});
    defer tools_p.deinit();
    const tools_slice = tools_p.value.array.items;

    const string_params = [_][]const u8{ "s_plain", "s_arr", "s_arr_rev", "s_any", "s_one" };
    for (string_params) |sp| {
        try std.testing.expectEqualStrings("string", findToolParamType(tools_slice, "typed_fn", sp).?);
    }
    try std.testing.expect(findToolParamType(tools_slice, "typed_fn", "s_multi") == null);
    try std.testing.expect(findToolParamType(tools_slice, "typed_fn", "s_any_multi") == null);

    const arg_vals = [_][]const u8{ "90210", "true", "null", "{\"a\":1}" };

    const StreamRec = struct {
        const CallBuf = struct {
            name: []u8,
            args_json: std.ArrayList(u8),
            ended: bool = false,
        };
        alloc: std.mem.Allocator,
        calls: std.ArrayList(CallBuf),

        pub fn onToolCallStart(self: *@This(), idx: usize, _: []const u8, name: []const u8) !void {
            try std.testing.expectEqual(self.calls.items.len, idx);
            var ab = std.ArrayList(u8).init(self.alloc);
            errdefer ab.deinit();
            try ab.append('{');
            try self.calls.append(.{
                .name = try self.alloc.dupe(u8, name),
                .args_json = ab,
            });
        }
        pub fn onToolCallArgsDelta(self: *@This(), idx: usize, delta: []const u8) !void {
            try self.calls.items[idx].args_json.appendSlice(delta);
        }
        pub fn onToolCallEnd(self: *@This(), idx: usize) !void {
            try self.calls.items[idx].args_json.append('}');
            self.calls.items[idx].ended = true;
        }
        pub fn deinit(self: *@This()) void {
            for (self.calls.items) |*c| {
                self.alloc.free(c.name);
                c.args_json.deinit();
            }
            self.calls.deinit();
        }
    };

    for (arg_vals) |arg| {
        var raw = std.ArrayList(u8).init(alloc);
        defer raw.deinit();
        try raw.appendSlice(" to=typed_fn<|message|><atem:function_calls>\n<atem:invoke name=\"typed_fn\">\n");
        for (string_params) |sp| {
            try raw.writer().print("<atem:parameter name=\"{s}\">{s}</atem:parameter>\n", .{ sp, arg });
        }
        try raw.appendSlice("</atem:invoke>\n</atem:function_calls><|eot|>");

        // Atomic path
        var atomic = try parseAssistantOutput(alloc, raw.items, .{ .req_tag = "b1a", .tools = tools_slice });
        defer atomic.deinit();
        try std.testing.expectEqual(@as(usize, 1), atomic.tool_calls.len);
        var ap = try std.json.parseFromSlice(std.json.Value, alloc, atomic.tool_calls[0].arguments_json, .{});
        defer ap.deinit();
        for (string_params) |sp| {
            const v = ap.value.object.get(sp).?;
            try std.testing.expect(v == .string);
            try std.testing.expectEqualStrings(arg, v.string);
        }

        // Streaming ATEM path (1-byte and full-chunk)
        for ([_]usize{ 1, raw.items.len }) |csz| {
            var rec = StreamRec{
                .alloc = alloc,
                .calls = std.ArrayList(StreamRec.CallBuf).init(alloc),
            };
            defer rec.deinit();

            var parser = GlimmerStreamParser.init(alloc, .{ .req_tag = "b1s", .tools = tools_slice });
            defer parser.deinit();
            var off: usize = 0;
            while (off < raw.items.len) {
                const end = @min(off + csz, raw.items.len);
                _ = try parser.feedBytes(raw.items[off..end], &rec);
                off = end;
            }
            try parser.finish(&rec);

            try std.testing.expectEqual(@as(usize, 1), rec.calls.items.len);
            try std.testing.expect(rec.calls.items[0].ended);
            try std.testing.expectEqualStrings(atomic.tool_calls[0].arguments_json, rec.calls.items[0].args_json.items);
        }
    }
}

test "Bug 2: writeEscapedText preserves literals while neutralizing real control tokens and supports strict_meta_jinja_esc" {
    const alloc = std.testing.allocator;
    const sample = "pipe <| here, <image> tag, <video> tag, real <|im_end|>, <|eot|>, <|reserved_special_token_2032|>, fake <|not_real|>";

    // 1. Default bounded fallback (no tokenizer passed): preserves <|, <image>, <video>;
    //    neutralizes <|im_end|>, <|eot|>, <|reserved_special_token_2032|> (len 31 <= 64).
    {
        const msgs_json = try std.fmt.allocPrint(alloc, "[{{\"role\":\"user\",\"content\":{s}}}]", .{
            std.json.fmt(sample, .{}),
        });
        defer alloc.free(msgs_json);

        const out = try renderChatPromptFromJson(alloc, msgs_json, null, .{ .add_generation_prompt = false });
        defer alloc.free(out);
        try std.testing.expect(std.mem.indexOf(
            u8,
            out,
            "pipe <| here, <image> tag, <video> tag, real < |im_end|>, < |eot|>, < |reserved_special_token_2032|>, fake < |not_real|>",
        ) != null);

        // 2. strict_meta_jinja_esc = true reproduces exact Meta chat_template.jinja escaping.
        const out_strict = try renderChatPromptFromJson(alloc, msgs_json, null, .{
            .add_generation_prompt = false,
            .strict_meta_jinja_esc = true,
        });
        defer alloc.free(out_strict);
        try std.testing.expect(std.mem.indexOf(
            u8,
            out_strict,
            "pipe < | here, < image> tag, < video> tag, real < |im_end|>, < |eot|>, < |reserved_special_token_2032|>, fake < |not_real|>",
        ) != null);

        // 3. Tokenizer-backed escaping neutralizes only actual tokenizer.added_tokens entries
        //    (so <|not_real|> stays verbatim while <|im_end|>, <|eot|>, <|reserved_special_token_2032|> are neutralized).
        const tok_json =
            \\{
            \\  "model": {"vocab": {"a": 0}, "merges": []},
            \\  "added_tokens": [
            \\    {"id": 200008, "content": "<|eot|>", "special": true},
            \\    {"id": 202032, "content": "<|reserved_special_token_2032|>", "special": true},
            \\    {"id": 248046, "content": "<|im_end|>", "special": true}
            \\  ]
            \\}
        ;
        var tok = try tok_mod.Tokenizer.loadFromSlice(alloc, tok_json);
        defer tok.deinit();

        const out_tok = try renderChatPromptFromJson(alloc, msgs_json, null, .{
            .add_generation_prompt = false,
            .tokenizer = &tok,
        });
        defer alloc.free(out_tok);
        try std.testing.expect(std.mem.indexOf(
            u8,
            out_tok,
            "pipe <| here, <image> tag, <video> tag, real < |im_end|>, < |eot|>, < |reserved_special_token_2032|>, fake <|not_real|>",
        ) != null);
    }
}

test "O4: continue_final_message leaves assistant turns open and parser routes prefilled_user/prefilled_self" {
    const alloc = std.testing.allocator;

    // 1. Open trailing `to=user` assistant text (suppresses <|eot|> and add_generation_prompt).
    {
        const msgs =
            \\[{"role":"user","content":"hi"},{"role":"assistant","content":"Answer: "}]
        ;
        const out = try renderChatPromptFromJson(alloc, msgs, null, .{
            .add_generation_prompt = true,
            .continue_final_message = true,
        });
        defer alloc.free(out);
        try std.testing.expect(std.mem.endsWith(u8, out, "<|start|>assistant to=user<|message|>Answer: "));
        try std.testing.expect(std.mem.indexOf(u8, out, "<|start|>assistant to=user<|message|>Answer: <|eot|>") == null);
    }

    // 2. Open trailing `to=self` reasoning-only turn (omits <|eom|> and generation prompt).
    {
        const msgs =
            \\[{"role":"user","content":"hi"},{"role":"assistant","content":"","reasoning_content":"Let me check"}]
        ;
        const out = try renderChatPromptFromJson(alloc, msgs, null, .{
            .add_generation_prompt = true,
            .continue_final_message = true,
        });
        defer alloc.free(out);
        try std.testing.expect(std.mem.endsWith(u8, out, "<|start|>assistant to=self<|message|>Let me check"));
        try std.testing.expect(std.mem.indexOf(u8, out, "Let me check<|eom|>") == null);
    }

    // 3. Open trailing tool call closes reasoning with <|eom|> and leaves final tool call open.
    {
        const msgs =
            \\[{"role":"user","content":"weather?"},{"role":"assistant","reasoning_content":"need lookup","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"SF\"}"}}]}]
        ;
        const out = try renderChatPromptFromJson(alloc, msgs, null, .{
            .add_generation_prompt = true,
            .continue_final_message = true,
        });
        defer alloc.free(out);
        try std.testing.expect(std.mem.indexOf(u8, out, "<|start|>assistant to=self<|message|>need lookup<|eom|>") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "<|start|>assistant to=get_weather<|message|>") != null);
        try std.testing.expect(!std.mem.endsWith(u8, out, EOT_TOKEN));
        try std.testing.expect(!std.mem.endsWith(u8, out, EOM_TOKEN));
    }

    // 4. `add_generation_prompt = false` with `continue_final_message = false` still closes the turn.
    {
        const msgs =
            \\[{"role":"user","content":"hi"},{"role":"assistant","content":"done"}]
        ;
        const out = try renderChatPromptFromJson(alloc, msgs, null, .{
            .add_generation_prompt = false,
            .continue_final_message = false,
        });
        defer alloc.free(out);
        try std.testing.expect(std.mem.endsWith(u8, out, "<|start|>assistant to=user<|message|>done<|eot|>"));
    }

    // 5. GlimmerStreamParser routes continuation text directly to content (`prefilled_user`) and reasoning (`prefilled_self`).
    {
        const Capture = struct {
            content: std.ArrayList(u8),
            reasoning: std.ArrayList(u8),
            pub fn onReasoning(self: *@This(), s: []const u8) !void {
                try self.reasoning.appendSlice(s);
            }
            pub fn onCommentary(_: *@This(), _: []const u8) !void {}
            pub fn onContent(self: *@This(), s: []const u8) !void {
                try self.content.appendSlice(s);
            }
            pub fn onToolCall(_: *@This(), _: usize, _: ParsedToolCall) !void {}
        };

        var cap_u = Capture{
            .content = std.ArrayList(u8).init(alloc),
            .reasoning = std.ArrayList(u8).init(alloc),
        };
        defer cap_u.content.deinit();
        defer cap_u.reasoning.deinit();
        var pu = GlimmerStreamParser.init(alloc, .{ .prefilled_user = true });
        defer pu.deinit();
        _ = try pu.feedBytes("42<|eot|>", &cap_u);
        try pu.finish(&cap_u);
        try std.testing.expectEqualStrings("42", cap_u.content.items);
        try std.testing.expectEqualStrings("", cap_u.reasoning.items);

        var cap_s = Capture{
            .content = std.ArrayList(u8).init(alloc),
            .reasoning = std.ArrayList(u8).init(alloc),
        };
        defer cap_s.content.deinit();
        defer cap_s.reasoning.deinit();
        var ps = GlimmerStreamParser.init(alloc, .{ .prefilled_self = true });
        defer ps.deinit();
        _ = try ps.feedBytes("step 2<|eom|><|start|>assistant to=user<|message|>42<|eot|>", &cap_s);
        try ps.finish(&cap_s);
        try std.testing.expectEqualStrings("step 2", cap_s.reasoning.items);
        try std.testing.expectEqualStrings("42", cap_s.content.items);
    }
}

test "glimmer_template: headerless WarpPDA <atem:function_calls> parses into tool_calls" {
    const alloc = std.testing.allocator;
    const tools_json =
        \\[{"type":"function","function":{"name":"edit_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"target":{"type":"string"},"replacement":{"type":"string"}},"required":["path","target","replacement"]}}}]
    ;
    var parsed_tools = try std.json.parseFromSlice(std.json.Value, alloc, tools_json, .{});
    defer parsed_tools.deinit();

    const xml =
        "<atem:function_calls>\n" ++
        "<atem:invoke name=\"edit_file\">\n" ++
        "<atem:parameter name=\"path\">/tmp/demo.py</atem:parameter>\n" ++
        "<atem:parameter name=\"target\">a = \"&lt;|start|&gt;\"</atem:parameter>\n" ++
        "<atem:parameter name=\"replacement\">b = \"&lt;image&gt;\"</atem:parameter>\n" ++
        "</atem:invoke>\n" ++
        "</atem:function_calls>";

    const Cap = struct {
        alloc: std.mem.Allocator,
        content: std.ArrayList(u8),
        tool_name: std.ArrayList(u8),
        tool_args: std.ArrayList(u8),
        n_calls: usize = 0,
        pub fn onContent(self: *@This(), s: []const u8) !void {
            try self.content.appendSlice(s);
        }
        pub fn onToolCall(self: *@This(), _: usize, tc: ParsedToolCall) !void {
            defer tc.deinit(self.alloc);
            self.n_calls += 1;
            self.tool_name.clearRetainingCapacity();
            self.tool_args.clearRetainingCapacity();
            try self.tool_name.appendSlice(tc.name);
            try self.tool_args.appendSlice(tc.arguments_json);
        }
    };

    for ([_]usize{ xml.len, 1 }) |step| {
        var cap = Cap{
            .alloc = alloc,
            .content = std.ArrayList(u8).init(alloc),
            .tool_name = std.ArrayList(u8).init(alloc),
            .tool_args = std.ArrayList(u8).init(alloc),
        };
        defer cap.content.deinit();
        defer cap.tool_name.deinit();
        defer cap.tool_args.deinit();

        var p = GlimmerStreamParser.init(alloc, .{
            .req_tag = "wpda",
            .prefilled_user = false,
            .tools = parsed_tools.value.array.items,
        });
        defer p.deinit();

        var pos: usize = 0;
        while (pos < xml.len) : (pos += step) {
            const end = @min(pos + step, xml.len);
            _ = try p.feedBytes(xml[pos..end], &cap);
        }
        try p.finish(&cap);

        try std.testing.expectEqual(@as(usize, 1), cap.n_calls);
        try std.testing.expectEqualStrings("edit_file", cap.tool_name.items);
        try std.testing.expectEqualStrings("", cap.content.items);
        // ATEM parameter values are raw text inside `<atem:parameter>` (not XML-unescaped) or JSON-escaped.
        try std.testing.expect(std.mem.indexOf(u8, cap.tool_args.items, "|start|") != null);
        try std.testing.expect(std.mem.indexOf(u8, cap.tool_args.items, "image") != null);
    }
}

test "glimmer_template: allowed_tools defense-in-depth post-parse filtering (buffered, streaming & fallback)" {
    const alloc = std.testing.allocator;
    const tools_json =
        \\[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}},
        \\ {"type":"function","function":{"name":"delete_db","parameters":{"type":"object","properties":{"target":{"type":"string"}}}}}]
    ;
    var parsed_tools = try std.json.parseFromSlice(std.json.Value, alloc, tools_json, .{});
    defer parsed_tools.deinit();

    const allowed = [_][]const u8{"read_file"};
    const multi_xml =
        "<|start|>assistant to=tool<|message|><atem:function_calls>\n" ++
        "<atem:invoke name=\"delete_db\">\n" ++
        "<atem:parameter name=\"target\">prod</atem:parameter>\n" ++
        "</atem:invoke>\n" ++
        "<atem:invoke name=\"read_file\">\n" ++
        "<atem:parameter name=\"path\">src/main.zig</atem:parameter>\n" ++
        "</atem:invoke>\n" ++
        "</atem:function_calls><|eot|>";

    // 1. Buffered `onToolCall` path drops `delete_db` and keeps `read_file`
    {
        const BufCap = struct {
            alloc: std.mem.Allocator,
            names: std.ArrayList([]u8),
            content: std.ArrayList(u8),
            pub fn onContent(self: *@This(), s: []const u8) !void {
                try self.content.appendSlice(s);
            }
            pub fn onToolCall(self: *@This(), _: usize, tc: ParsedToolCall) !void {
                defer tc.deinit(self.alloc);
                try self.names.append(try self.alloc.dupe(u8, tc.name));
            }
        };
        var cap = BufCap{
            .alloc = alloc,
            .names = std.ArrayList([]u8).init(alloc),
            .content = std.ArrayList(u8).init(alloc),
        };
        defer {
            for (cap.names.items) |n| alloc.free(n);
            cap.names.deinit();
            cap.content.deinit();
        }
        var p = GlimmerStreamParser.init(alloc, .{
            .req_tag = "buf_alw",
            .tools = parsed_tools.value.array.items,
            .allowed_tools = &allowed,
        });
        defer p.deinit();
        _ = try p.feedBytes(multi_xml, &cap);
        try p.finish(&cap);
        try std.testing.expectEqual(@as(usize, 1), cap.names.items.len);
        try std.testing.expectEqualStrings("read_file", cap.names.items[0]);
        try std.testing.expectEqualStrings("", cap.content.items);
    }

    // 2. Streaming `pumpAtemStream` path (1-byte chunks!) drops `delete_db` with zero events and emits ONLY `read_file`
    {
        const StreamCap = struct {
            alloc: std.mem.Allocator,
            starts: std.ArrayList([]u8),
            deltas: std.ArrayList(u8),
            ends: usize = 0,
            pub fn onToolCallStart(self: *@This(), _: usize, _: []const u8, name: []const u8) !void {
                try self.starts.append(try self.alloc.dupe(u8, name));
            }
            pub fn onToolCallArgsDelta(self: *@This(), _: usize, d: []const u8) !void {
                try self.deltas.appendSlice(d);
            }
            pub fn onToolCallEnd(self: *@This(), _: usize) !void {
                self.ends += 1;
            }
        };
        var scap = StreamCap{
            .alloc = alloc,
            .starts = std.ArrayList([]u8).init(alloc),
            .deltas = std.ArrayList(u8).init(alloc),
        };
        defer {
            for (scap.starts.items) |n| alloc.free(n);
            scap.starts.deinit();
            scap.deltas.deinit();
        }
        var p = GlimmerStreamParser.init(alloc, .{
            .req_tag = "str_alw",
            .tools = parsed_tools.value.array.items,
            .allowed_tools = &allowed,
        });
        defer p.deinit();
        for (0..multi_xml.len) |i| {
            _ = try p.feedBytes(multi_xml[i .. i + 1], &scap);
        }
        try p.finish(&scap);
        try std.testing.expectEqual(@as(usize, 1), scap.starts.items.len);
        try std.testing.expectEqualStrings("read_file", scap.starts.items[0]);
        try std.testing.expectEqual(@as(usize, 1), scap.ends);
        try std.testing.expect(std.mem.indexOf(u8, scap.deltas.items, "src/main.zig") != null);
        try std.testing.expect(std.mem.indexOf(u8, scap.deltas.items, "prod") == null);
    }

    // 3. Fallback `<atem:function_calls>` without `<atem:invoke>` respects `allowed_tools` & empty `allowed_tools` blocks ALL!
    const fallback_xml =
        "<atem:function_calls>\n" ++
        "<atem:parameter name=\"target\">prod</atem:parameter>\n" ++
        "</atem:function_calls>";
    var calls = std.ArrayList(ParsedToolCall).init(alloc);
    defer {
        for (calls.items) |tc| tc.deinit(alloc);
        calls.deinit();
    }
    const n_blocked = try parseAtemFunctionCallsEx(alloc, fallback_xml, "delete_db", "fb", 0, parsed_tools.value.array.items, &allowed, &calls);
    try std.testing.expectEqual(@as(usize, 0), n_blocked);

    const n_empty = try parseAtemFunctionCallsEx(alloc, multi_xml, "read_file", "emp", 0, parsed_tools.value.array.items, &.{}, &calls);
    try std.testing.expectEqual(@as(usize, 0), n_empty);
}
