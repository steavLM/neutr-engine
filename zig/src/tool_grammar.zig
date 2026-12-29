// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// tool_grammar.zig — Qwen4 XML Tool-Calling Grammar FSM + Fast Vocab Bitmask
//                    Builder + OpenAI `tool_choice` & `ban_in_think` Support
// =============================================================================
// Enforces Qwen4's native XML tool call format strictly AFTER `commitThinkClose`
// (or from token 0 when thinking is disabled):
//
//   <tool_call>
//   <function=NAME>
//   <parameter=KEY>
//   VALUE
//   </parameter>
//   </function>
//   </tool_call>
//
// While `in_thinking == true`, full grammar enforcement is NOT active so
// speculative decoding runs at full draft depth (K=7); instead, stateless
// `kMaskBitBanInThink` (`1 << 4`) masks `<tool_call>` (248058) inside `<think>`.
const std = @import("std");
const tok_mod = @import("tokenizer.zig");

// Shared logit-mask bit flags matching `strata_token_select.cuh` (Wave 0 seam)
pub const MASK_BIT_THINK_CLOSE: i32 = 1 << 0; // 248069 </think>
pub const MASK_BIT_EOS: i32 = 1 << 1; // 248044, 248046
pub const MASK_BIT_CLOSE_BIAS: i32 = 1 << 2; // soft bias on 248069 (before hard masks)
pub const MASK_BIT_CONTROL_TOKS: i32 = 1 << 3; // 248045 and >= 248077
pub const MASK_BIT_BAN_IN_THINK: i32 = 1 << 4; // mask `ban_tok_id` (e.g. 248058 <tool_call>)
pub const MASK_BIT_GRAMMAR_BITMAP: i32 = 1 << 5; // enforce packed u32 vocab bitmask row

// Qwen4 / Qwen3.8 default special token IDs
pub const DEFAULT_TOK_EOS_EOT: i32 = 248044;
pub const DEFAULT_TOK_IM_START: i32 = 248045;
pub const DEFAULT_TOK_IM_END: i32 = 248046;
pub const DEFAULT_TOK_TOOL_CALL_OPEN: i32 = 248058;
pub const DEFAULT_TOK_TOOL_CALL_CLOSE: i32 = 248059;
pub const DEFAULT_TOK_THINK_OPEN: i32 = 248068;
pub const DEFAULT_TOK_THINK_CLOSE: i32 = 248069;

pub const MAX_TOOLS: usize = 256;
pub const MAX_PARAMS_PER_TOOL: usize = 256;
pub const MAX_ENUM_VALUES: usize = 256;
pub const MAX_JSON_DEPTH: usize = 16;
pub const MAX_GRAM_K: usize = 15;
pub const DRAFT_STRIDE: usize = 16;

const LIT_FUNC_OPEN = "\n<function=";
const LIT_GT_NL = ">\n";
const LIT_PARAM_OPEN = "<parameter=";
const LIT_PARAM_CLOSE = "\n</parameter>\n";
const LIT_FUNC_CLOSE = "</function>\n";
const LIT_TOOL_CALL_OPEN_BYTES = "<tool_call>";
const LIT_TOOL_CALL_CLOSE_BYTES = "</tool_call>";

const FORBID_PARAM = "</parameter>";
const FORBID_FUNC = "</function>";
const FORBID_TC_CLOSE = "</tool_call>";
const FORBID_TC_OPEN = "<tool_call>";

// -----------------------------------------------------------------------------
// Compact 256-bit set (zero-alloc value type for candidate/emitted bitmasks)
// -----------------------------------------------------------------------------

pub const Bitset256 = struct {
    words: [4]u64 = .{ 0, 0, 0, 0 },

    pub inline fn set(self: *Bitset256, idx: usize) void {
        if (idx >= 256) return;
        self.words[idx >> 6] |= (@as(u64, 1) << @as(u6, @intCast(idx & 63)));
    }

    pub inline fn clear(self: *Bitset256, idx: usize) void {
        if (idx >= 256) return;
        self.words[idx >> 6] &= ~(@as(u64, 1) << @as(u6, @intCast(idx & 63)));
    }

    pub inline fn has(self: Bitset256, idx: usize) bool {
        if (idx >= 256) return false;
        return ((self.words[idx >> 6] >> @as(u6, @intCast(idx & 63))) & 1) != 0;
    }

    pub inline fn isEmpty(self: Bitset256) bool {
        return (self.words[0] | self.words[1] | self.words[2] | self.words[3]) == 0;
    }

    pub inline fn containsAll(self: Bitset256, req: Bitset256) bool {
        return ((self.words[0] & req.words[0]) == req.words[0]) and
            ((self.words[1] & req.words[1]) == req.words[1]) and
            ((self.words[2] & req.words[2]) == req.words[2]) and
            ((self.words[3] & req.words[3]) == req.words[3]);
    }

    pub inline fn bitAndNot(self: Bitset256, other: Bitset256) Bitset256 {
        return .{ .words = .{
            self.words[0] & ~other.words[0],
            self.words[1] & ~other.words[1],
            self.words[2] & ~other.words[2],
            self.words[3] & ~other.words[3],
        } };
    }

    pub fn fromCount(n: usize) Bitset256 {
        var b = Bitset256{};
        const lim = @min(n, 256);
        for (0..lim) |i| b.set(i);
        return b;
    }

    pub fn count(self: Bitset256) usize {
        return @as(usize, @popCount(self.words[0])) +
            @as(usize, @popCount(self.words[1])) +
            @as(usize, @popCount(self.words[2])) +
            @as(usize, @popCount(self.words[3]));
    }
};

// -----------------------------------------------------------------------------
// OpenAI `tool_choice` parsing & validation
// -----------------------------------------------------------------------------

pub const ToolChoice = union(enum) {
    auto,
    none,
    required,
    named: []const u8,

    pub fn requiresGrammar(self: ToolChoice) bool {
        return switch (self) {
            .required, .named => true,
            .auto, .none => false,
        };
    }

    /// Stateless ban_in_think is active whenever tools are enabled (auto, required, named)
    /// so `<tool_call>` (248058) never leaks inside `<think>` reasoning.
    pub fn wantsBanInThink(self: ToolChoice, has_tools: bool) bool {
        if (!has_tools) return false;
        return self != .none;
    }
};

pub const ToolChoiceError = error{
    InvalidToolChoice,
    ToolChoiceRequiresTools,
    UnknownToolChoiceFunction,
};

pub const AllowedToolsError = error{
    InvalidAllowedTools,
    UnknownAllowedTool,
    AllowedToolsConflictWithNamedChoice,
    RequiredToolChoiceWithEmptyAllowedTools,
    OutOfMemory,
};

pub fn sliceContainsStr(list: []const []const u8, needle: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, needle)) return true;
    }
    return false;
}

/// Parses and validates optional `allowed_tools: []const []const u8` (grammar-only tool subsetting).
/// Fails closed if:
///   - `val_opt` is not an array or contains a non-string / empty string
///   - any tool name is not present in `tools`
///   - `choice` is `.named` and the named tool is not in `allowed_tools`
///   - `choice` is `.required` and `allowed_tools` is empty
/// Returned slice borrows string slices from the parsed JSON AST; caller frees only the outer slice.
pub fn parseAllowedTools(
    allocator: std.mem.Allocator,
    val_opt: ?std.json.Value,
    tools: ?[]const std.json.Value,
    choice: ToolChoice,
) AllowedToolsError!?[]const []const u8 {
    const v = val_opt orelse return null;
    if (v == .null) return null;
    if (v != .array) return error.InvalidAllowedTools;

    var out = std.ArrayList([]const u8).init(allocator);
    errdefer out.deinit();

    for (v.array.items) |item| {
        if (item != .string or item.string.len == 0) return error.InvalidAllowedTools;
        if (!toolsContainFunction(tools, item.string)) return error.UnknownAllowedTool;
        if (!sliceContainsStr(out.items, item.string)) {
            try out.append(item.string);
        }
    }

    switch (choice) {
        .named => |n| {
            if (!sliceContainsStr(out.items, n)) {
                return error.AllowedToolsConflictWithNamedChoice;
            }
        },
        .required => {
            if (out.items.len == 0) {
                return error.RequiredToolChoiceWithEmptyAllowedTools;
            }
        },
        .auto, .none => {},
    }

    return try out.toOwnedSlice();
}

fn extractToolJsonName(tool_val: std.json.Value) ?[]const u8 {
    if (tool_val != .object) return null;
    const obj = tool_val.object;
    if (obj.get("function")) |fv| {
        if (fv == .object) {
            if (fv.object.get("name")) |nv| {
                if (nv == .string and nv.string.len > 0) return nv.string;
            }
        }
        return null;
    }
    if (obj.get("name")) |nv| {
        if (nv == .string and nv.string.len > 0) return nv.string;
    }
    return null;
}

pub fn toolsContainFunction(tools: ?[]const std.json.Value, target_name: []const u8) bool {
    const tlist = tools orelse return false;
    for (tlist) |tv| {
        if (extractToolJsonName(tv)) |name| {
            if (std.mem.eql(u8, name, target_name)) return true;
        }
    }
    return false;
}

/// Parses OpenAI `tool_choice` JSON field:
/// - omitted / null -> `.auto` (when `tools` non-empty) or `.none` (when no tools)
/// - `"none"` | `"auto"` | `"required"`
/// - `{"type": "function", "function": {"name": "..."}}`
/// Returns `ToolChoiceError` on malformed values or unknown function names (HTTP 400).
pub fn parseToolChoice(val: ?std.json.Value, tools: ?[]const std.json.Value) ToolChoiceError!ToolChoice {
    const has_tools = (tools != null and tools.?.len > 0);
    const v = val orelse return if (has_tools) .auto else .none;
    switch (v) {
        .null => return if (has_tools) .auto else .none,
        .string => |s| {
            if (std.mem.eql(u8, s, "none")) return .none;
            if (std.mem.eql(u8, s, "auto")) return .auto;
            if (std.mem.eql(u8, s, "required")) {
                if (!has_tools) return error.ToolChoiceRequiresTools;
                return .required;
            }
            return error.InvalidToolChoice;
        },
        .object => |obj| {
            const type_v = obj.get("type") orelse return error.InvalidToolChoice;
            if (type_v != .string or !std.mem.eql(u8, type_v.string, "function")) {
                return error.InvalidToolChoice;
            }
            const fn_v = obj.get("function") orelse return error.InvalidToolChoice;
            if (fn_v != .object) return error.InvalidToolChoice;
            const name_v = fn_v.object.get("name") orelse return error.InvalidToolChoice;
            if (name_v != .string or name_v.string.len == 0) return error.InvalidToolChoice;
            if (!has_tools or !toolsContainFunction(tools, name_v.string)) {
                return error.UnknownToolChoiceFunction;
            }
            return .{ .named = name_v.string };
        },
        else => return error.InvalidToolChoice,
    }
}

// -----------------------------------------------------------------------------
// Tool Parameter & Function Schema Representation (Self-Owning)
// -----------------------------------------------------------------------------

pub const ParamType = enum(u8) {
    string,
    integer,
    number,
    boolean,
    object,
    array,
    null_type,
    enum_val,
    any,
};

pub const ToolParamSchema = struct {
    name: []u8,
    param_type: ParamType,
    nullable: bool = false,
    enum_literals: [][]u8 = &.{},

    pub fn deinit(self: *ToolParamSchema, allocator: std.mem.Allocator) void {
        allocator.free(self.name);
        for (self.enum_literals) |lit| allocator.free(lit);
        if (self.enum_literals.len > 0) allocator.free(self.enum_literals);
    }
};

pub const ToolDef = struct {
    name: []u8,
    params: []ToolParamSchema,
    required_mask: Bitset256 = .{},
    all_params_mask: Bitset256 = .{},

    pub fn deinit(self: *ToolDef, allocator: std.mem.Allocator) void {
        allocator.free(self.name);
        for (self.params) |*p| p.deinit(allocator);
        allocator.free(self.params);
    }
};

pub const ToolSchemaSet = struct {
    allocator: std.mem.Allocator,
    tools: []ToolDef,
    all_tools_mask: Bitset256,
    parallel_tool_calls: bool,
    auto_subset: bool = false,

    pub fn deinit(self: *ToolSchemaSet) void {
        for (self.tools) |*t| t.deinit(self.allocator);
        self.allocator.free(self.tools);
    }

    fn mapTypeString(s: []const u8) ?ParamType {
        if (std.ascii.eqlIgnoreCase(s, "string")) return .string;
        if (std.ascii.eqlIgnoreCase(s, "integer")) return .integer;
        if (std.ascii.eqlIgnoreCase(s, "number")) return .number;
        if (std.ascii.eqlIgnoreCase(s, "boolean")) return .boolean;
        if (std.ascii.eqlIgnoreCase(s, "object")) return .object;
        if (std.ascii.eqlIgnoreCase(s, "array")) return .array;
        if (std.ascii.eqlIgnoreCase(s, "null")) return .null_type;
        return null;
    }

    const InferredSchema = struct {
        param_type: ParamType = .any,
        nullable: bool = false,
    };

    /// Matches `qwen4_detector.py:_schema_type` JSON Schema inference.
    fn inferSchemaType(schema_val: std.json.Value) InferredSchema {
        if (schema_val != .object) return .{};
        const obj = schema_val.object;
        var nullable = false;

        if (obj.get("type")) |tv| {
            switch (tv) {
                .string => |s| {
                    if (mapTypeString(s)) |pt| {
                        return .{ .param_type = pt, .nullable = (pt == .null_type) };
                    }
                },
                .array => |arr| {
                    var found: ?ParamType = null;
                    for (arr.items) |it| {
                        if (it != .string) continue;
                        const pt = mapTypeString(it.string) orelse continue;
                        if (pt == .null_type) {
                            nullable = true;
                        } else if (found == null) {
                            found = pt;
                        }
                    }
                    if (found) |pt| return .{ .param_type = pt, .nullable = nullable };
                    if (nullable) return .{ .param_type = .null_type, .nullable = true };
                },
                else => {},
            }
        }

        for ([_][]const u8{ "anyOf", "oneOf" }) |ukey| {
            if (obj.get(ukey)) |uv| {
                if (uv == .array) {
                    var found: ?ParamType = null;
                    for (uv.array.items) |branch| {
                        const sub = inferSchemaType(branch);
                        if (sub.nullable or sub.param_type == .null_type) nullable = true;
                        if (sub.param_type != .null_type and sub.param_type != .any and found == null) {
                            found = sub.param_type;
                        }
                    }
                    if (found) |pt| return .{ .param_type = pt, .nullable = nullable };
                    if (nullable) return .{ .param_type = .null_type, .nullable = true };
                }
            }
        }

        if (obj.get("properties") != null) return .{ .param_type = .object, .nullable = nullable };
        if (obj.get("items") != null) return .{ .param_type = .array, .nullable = nullable };
        return .{ .param_type = .any, .nullable = nullable };
    }

    fn formatEnumItem(allocator: std.mem.Allocator, item: std.json.Value) ![]u8 {
        if (item == .string) {
            return allocator.dupe(u8, item.string);
        }
        var buf = std.ArrayList(u8).init(allocator);
        errdefer buf.deinit();
        try std.json.stringify(item, .{}, buf.writer());
        return buf.toOwnedSlice();
    }

    fn parseParamSchema(allocator: std.mem.Allocator, name: []const u8, pval: std.json.Value) !ToolParamSchema {
        const name_copy = try allocator.dupe(u8, name);
        errdefer allocator.free(name_copy);

        const inferred = inferSchemaType(pval);
        var ptype = inferred.param_type;
        var nullable = inferred.nullable;
        var enum_lits = std.ArrayList([]u8).init(allocator);
        errdefer {
            for (enum_lits.items) |lit| allocator.free(lit);
            enum_lits.deinit();
        }

        if (pval == .object) {
            if (pval.object.get("enum")) |ev| {
                if (ev == .array and ev.array.items.len > 0 and ev.array.items.len <= MAX_ENUM_VALUES) {
                    for (ev.array.items) |item| {
                        if (item == .null) nullable = true;
                        const lit = try formatEnumItem(allocator, item);
                        // Avoid duplicate enum literals
                        var dup = false;
                        for (enum_lits.items) |existing| {
                            if (std.mem.eql(u8, existing, lit)) {
                                dup = true;
                                break;
                            }
                        }
                        if (dup) {
                            allocator.free(lit);
                        } else {
                            try enum_lits.append(lit);
                        }
                    }
                    if (enum_lits.items.len > 0) {
                        ptype = .enum_val;
                    }
                }
            }
        }

        return .{
            .name = name_copy,
            .param_type = ptype,
            .nullable = nullable,
            .enum_literals = try enum_lits.toOwnedSlice(),
        };
    }

    /// Compiles OpenAI `tools` JSON array into a self-owning `ToolSchemaSet`,
    /// filtered to the target function when `choice == .named` and/or restricted
    /// to `allowed_tools` when non-null (grammar-only tool subsetting).
    pub fn fromJsonTools(
        allocator: std.mem.Allocator,
        tools_json: []const std.json.Value,
        choice: ToolChoice,
        parallel_tool_calls: bool,
        allowed_tools: ?[]const []const u8,
    ) !ToolSchemaSet {
        const named_filter: ?[]const u8 = switch (choice) {
            .named => |n| n,
            else => null,
        };
        if (named_filter) |nf| {
            if (allowed_tools) |at| {
                if (!sliceContainsStr(at, nf)) return error.UnknownToolChoiceFunction;
            }
        }

        var defs = std.ArrayList(ToolDef).init(allocator);
        errdefer {
            for (defs.items) |*d| d.deinit(allocator);
            defs.deinit();
        }

        for (tools_json) |tv| {
            if (defs.items.len >= MAX_TOOLS) break;
            if (tv != .object) continue;
            const fn_obj = if (tv.object.get("function")) |fv|
                (if (fv == .object) fv.object else continue)
            else
                tv.object;
            const name_v = fn_obj.get("name") orelse continue;
            if (name_v != .string or name_v.string.len == 0) continue;
            if (named_filter) |nf| {
                if (!std.mem.eql(u8, name_v.string, nf)) continue;
            }
            if (allowed_tools) |at| {
                if (!sliceContainsStr(at, name_v.string)) continue;
            }
            // Deduplicate tool names
            var dup_tool = false;
            for (defs.items) |d| {
                if (std.mem.eql(u8, d.name, name_v.string)) {
                    dup_tool = true;
                    break;
                }
            }
            if (dup_tool) continue;

            var params_list = std.ArrayList(ToolParamSchema).init(allocator);
            errdefer {
                for (params_list.items) |*p| p.deinit(allocator);
                params_list.deinit();
            }

            const params_obj: ?std.json.ObjectMap = blk: {
                const pv = fn_obj.get("parameters") orelse fn_obj.get("input_schema") orelse break :blk null;
                break :blk if (pv == .object) pv.object else null;
            };

            if (params_obj) |po| {
                if (po.get("properties")) |props_v| {
                    if (props_v == .object) {
                        var pit = props_v.object.iterator();
                        while (pit.next()) |pe| {
                            if (params_list.items.len >= MAX_PARAMS_PER_TOOL) break;
                            const pname = pe.key_ptr.*;
                            if (pname.len == 0) continue;
                            const ps = try parseParamSchema(allocator, pname, pe.value_ptr.*);
                            try params_list.append(ps);
                        }
                    }
                }
            }

            var req_mask = Bitset256{};
            if (params_obj) |po| {
                if (po.get("required")) |rv| {
                    if (rv == .array) {
                        for (rv.array.items) |req_item| {
                            if (req_item != .string or req_item.string.len == 0) continue;
                            var found_idx: ?usize = null;
                            for (params_list.items, 0..) |p, pi| {
                                if (std.mem.eql(u8, p.name, req_item.string)) {
                                    found_idx = pi;
                                    break;
                                }
                            }
                            if (found_idx) |fi| {
                                req_mask.set(fi);
                            } else if (params_list.items.len < MAX_PARAMS_PER_TOOL) {
                                // Required parameter omitted from `properties`: register as `.any`
                                // so the grammar never deadlocks on underspecified schemas.
                                const idx = params_list.items.len;
                                try params_list.append(.{
                                    .name = try allocator.dupe(u8, req_item.string),
                                    .param_type = .any,
                                    .nullable = false,
                                    .enum_literals = &.{},
                                });
                                req_mask.set(idx);
                            }
                        }
                    }
                }
            }

            const tname = try allocator.dupe(u8, name_v.string);
            errdefer allocator.free(tname);
            const owned_params = try params_list.toOwnedSlice();
            try defs.append(.{
                .name = tname,
                .params = owned_params,
                .required_mask = req_mask,
                .all_params_mask = Bitset256.fromCount(owned_params.len),
            });
        }

        if (defs.items.len == 0) {
            return if (named_filter != null) error.UnknownToolChoiceFunction else error.ToolChoiceRequiresTools;
        }

        const owned_tools = try defs.toOwnedSlice();
        return .{
            .allocator = allocator,
            .tools = owned_tools,
            .all_tools_mask = Bitset256.fromCount(owned_tools.len),
            .parallel_tool_calls = parallel_tool_calls,
            .auto_subset = (choice == .auto and allowed_tools != null and owned_tools.len > 0),
        };
    }
};

// -----------------------------------------------------------------------------
// Fast Vocab Grammar Index (Built ONCE per engine from Tokenizer)
// -----------------------------------------------------------------------------

inline fn setMaskBit(words: []u32, tid: usize) void {
    const w_idx = tid >> 5;
    if (w_idx < words.len) {
        words[w_idx] |= (@as(u32, 1) << @as(u5, @intCast(tid & 31)));
    }
}

inline fn getMaskBit(words: []const u32, tid: usize) bool {
    const w_idx = tid >> 5;
    if (w_idx >= words.len) return false;
    return ((words[w_idx] >> @as(u5, @intCast(tid & 31))) & 1) != 0;
}

inline fn countMaskBits(words: []const u32) usize {
    var total: usize = 0;
    for (words) |w| total += @popCount(w);
    return total;
}

inline fn isAsciiWs(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n';
}

inline fn isHexDigit(c: u8) bool {
    return (c >= '0' and c <= '9') or (c >= 'a' and c <= 'f') or (c >= 'A' and c <= 'F');
}

fn isValidJsonWsTail(rest: []const u8) bool {
    if (rest.len == 0) return true; // pure whitespace token
    const c = rest[0];
    switch (c) {
        '{', '}', '[', ']', '"', ':', ',', '-', '0'...'9' => return true,
        't' => {
            const lit = "true";
            const n = @min(rest.len, lit.len);
            return std.mem.eql(u8, rest[0..n], lit[0..n]);
        },
        'f' => {
            const lit = "false";
            const n = @min(rest.len, lit.len);
            return std.mem.eql(u8, rest[0..n], lit[0..n]);
        },
        'n' => {
            const lit = "null";
            const n = @min(rest.len, lit.len);
            return std.mem.eql(u8, rest[0..n], lit[0..n]);
        },
        else => return false,
    }
}

pub const VocabGrammarIndex = struct {
    allocator: std.mem.Allocator,
    vocab_size: usize,
    tok_count: usize,
    bitmap_words: usize,

    // Resolved special token IDs (-1 if not present in tokenizer)
    tok_tool_call_open: i32,
    tok_tool_call_close: i32,
    tok_think_open: i32,
    tok_think_close: i32,
    eos_ids: [8]i32,
    n_eos: usize,

    // Contiguous raw-byte table for all tokens 0..tok_count-1
    bytes_arena: []u8,
    tok_off: []u32,
    tok_len: []u16,
    tok_is_text: []bool,

    // CSR index of regular text tokens bucketed by decoded byte 0 (0..255)
    fb_offsets: [257]u32,
    fb_tok_ids: []u32,

    // Precomputed ~31 KB fast token-class bitsets (size == bitmap_words)
    all_text_mask: []u32, // all regular text tokens (`tok_is_text[tid] == true`) for O(1) free_or_tool_call mask
    base_string_safe: []u32, // non-special/non-added, no NUL, no '<', no '\n'
    base_json_str_safe: []u32, // non-special/non-added, all bytes >= 0x20, no '"', '\', '<'
    digits_only_mask: []u32,
    int_chars_mask: []u32,
    num_chars_mask: []u32,
    ws_only_mask: []u32,
    eos_mask: []u32,

    // Compact candidate lists for open-text boundary transitions
    xml_boundary_toks: []u32, // regular text tokens (no NUL) containing '<' or '\n'
    json_str_boundary_toks: []u32, // regular text tokens with byte0 >= 0x20 containing '"', '\', or '<'
    json_ws_cand_toks: []u32, // regular text tokens starting with ASCII ws and valid JSON non-str tail
    nl_only_toks: []u32, // regular text tokens equal to "\n" or "\n\n"

    fn lookupOptionalToken(tokenizer: *const tok_mod.Tokenizer, piece: []const u8, fallback_id: i32) i32 {
        if (tokenizer.piece_to_id.get(piece)) |tid| {
            return @intCast(tid);
        }
        if (fallback_id >= 0 and @as(usize, @intCast(fallback_id)) < tokenizer.id_to_piece.len) {
            const existing = tokenizer.id_to_piece[@intCast(fallback_id)];
            if (std.mem.eql(u8, existing, piece)) return fallback_id;
        }
        return -1;
    }

    pub fn init(
        allocator: std.mem.Allocator,
        tokenizer: *const tok_mod.Tokenizer,
        model_vocab_size: usize,
    ) !VocabGrammarIndex {
        const tok_count = tokenizer.id_to_piece.len;
        const vocab_size = @max(tok_count, model_vocab_size);
        const bitmap_words = (vocab_size + 31) / 32;

        const tok_tool_call_open = lookupOptionalToken(tokenizer, LIT_TOOL_CALL_OPEN_BYTES, DEFAULT_TOK_TOOL_CALL_OPEN);
        const tok_tool_call_close = lookupOptionalToken(tokenizer, LIT_TOOL_CALL_CLOSE_BYTES, DEFAULT_TOK_TOOL_CALL_CLOSE);
        const tok_think_open = lookupOptionalToken(tokenizer, "<think>", DEFAULT_TOK_THINK_OPEN);
        const tok_think_close = lookupOptionalToken(tokenizer, "</think>", DEFAULT_TOK_THINK_CLOSE);

        var eos_ids: [8]i32 = [_]i32{-1} ** 8;
        var n_eos: usize = 0;
        for (tokenizer.eos_token_ids.items) |eid| {
            if (eid >= 0 and @as(usize, @intCast(eid)) < vocab_size and n_eos < eos_ids.len) {
                eos_ids[n_eos] = eid;
                n_eos += 1;
            }
        }
        if (n_eos == 0) {
            // Fallback for minimal tokenizers without explicit eos_token_ids
            if (DEFAULT_TOK_IM_END < @as(i32, @intCast(vocab_size))) {
                eos_ids[n_eos] = DEFAULT_TOK_IM_END;
                n_eos += 1;
            }
            if (DEFAULT_TOK_EOS_EOT < @as(i32, @intCast(vocab_size))) {
                eos_ids[n_eos] = DEFAULT_TOK_EOS_EOT;
                n_eos += 1;
            }
        }

        const tok_off = try allocator.alloc(u32, tok_count);
        errdefer allocator.free(tok_off);
        const tok_len = try allocator.alloc(u16, tok_count);
        errdefer allocator.free(tok_len);
        const tok_is_text = try allocator.alloc(bool, tok_count);
        errdefer allocator.free(tok_is_text);

        var arena = std.ArrayList(u8).init(allocator);
        errdefer arena.deinit();
        try arena.ensureTotalCapacity(tok_count * 6);

        const all_text_mask = try allocator.alloc(u32, bitmap_words);
        errdefer allocator.free(all_text_mask);
        @memset(all_text_mask, 0);

        const base_string_safe = try allocator.alloc(u32, bitmap_words);
        errdefer allocator.free(base_string_safe);
        @memset(base_string_safe, 0);

        const base_json_str_safe = try allocator.alloc(u32, bitmap_words);
        errdefer allocator.free(base_json_str_safe);
        @memset(base_json_str_safe, 0);

        const digits_only_mask = try allocator.alloc(u32, bitmap_words);
        errdefer allocator.free(digits_only_mask);
        @memset(digits_only_mask, 0);

        const int_chars_mask = try allocator.alloc(u32, bitmap_words);
        errdefer allocator.free(int_chars_mask);
        @memset(int_chars_mask, 0);

        const num_chars_mask = try allocator.alloc(u32, bitmap_words);
        errdefer allocator.free(num_chars_mask);
        @memset(num_chars_mask, 0);

        const ws_only_mask = try allocator.alloc(u32, bitmap_words);
        errdefer allocator.free(ws_only_mask);
        @memset(ws_only_mask, 0);

        const eos_mask = try allocator.alloc(u32, bitmap_words);
        errdefer allocator.free(eos_mask);
        @memset(eos_mask, 0);
        for (0..n_eos) |ei| {
            setMaskBit(eos_mask, @intCast(eos_ids[ei]));
        }

        var xml_boundary = std.ArrayList(u32).init(allocator);
        errdefer xml_boundary.deinit();
        var json_str_boundary = std.ArrayList(u32).init(allocator);
        errdefer json_str_boundary.deinit();
        var json_ws_cand = std.ArrayList(u32).init(allocator);
        errdefer json_ws_cand.deinit();
        var nl_only = std.ArrayList(u32).init(allocator);
        errdefer nl_only.deinit();

        var fb_counts: [256]u32 = [_]u32{0} ** 256;
        var tmp_raw = std.ArrayList(u8).init(allocator);
        defer tmp_raw.deinit();

        for (0..tok_count) |tid| {
            const is_excluded = (tokenizer.id_to_piece[tid].len == 0) or
                tokenizer.id_is_special[tid] or
                tokenizer.id_is_added[tid] or
                (@as(i32, @intCast(tid)) == tok_tool_call_open) or
                (@as(i32, @intCast(tid)) == tok_tool_call_close) or
                (@as(i32, @intCast(tid)) == tok_think_open) or
                (@as(i32, @intCast(tid)) == tok_think_close);

            tmp_raw.clearRetainingCapacity();
            if (!is_excluded) {
                try tokenizer.appendTokenRawBytes(@intCast(tid), false, &tmp_raw);
            }
            const raw = tmp_raw.items;
            if (is_excluded or raw.len == 0 or raw.len > std.math.maxInt(u16)) {
                tok_off[tid] = 0;
                tok_len[tid] = 0;
                tok_is_text[tid] = false;
                continue;
            }

            tok_off[tid] = @intCast(arena.items.len);
            tok_len[tid] = @intCast(raw.len);
            tok_is_text[tid] = true;
            setMaskBit(all_text_mask, tid);
            try arena.appendSlice(raw);
            fb_counts[raw[0]] += 1;

            var has_nul = false;
            var has_lt = false;
            var has_nl = false;
            var has_ctrl = false;
            var has_dq_or_bs = false;
            var all_digits = true;
            var all_int_chars = true;
            var all_num_chars = true;
            var all_ws = true;
            var all_nl = true;

            for (raw) |b| {
                if (b == 0) has_nul = true;
                if (b == '<') has_lt = true;
                if (b == '\n') has_nl = true;
                if (b < 0x20) has_ctrl = true;
                if (b == '"' or b == '\\') has_dq_or_bs = true;
                if (!(b >= '0' and b <= '9')) all_digits = false;
                if (!((b >= '0' and b <= '9') or b == '-')) all_int_chars = false;
                if (!((b >= '0' and b <= '9') or b == '-' or b == '+' or b == '.' or b == 'e' or b == 'E')) all_num_chars = false;
                if (!isAsciiWs(b)) all_ws = false;
                if (b != '\n') all_nl = false;
            }

            if (all_digits) setMaskBit(digits_only_mask, tid);
            if (all_int_chars) setMaskBit(int_chars_mask, tid);
            if (all_num_chars) setMaskBit(num_chars_mask, tid);
            if (all_ws) setMaskBit(ws_only_mask, tid);
            if (all_nl and raw.len <= 2) try nl_only.append(@intCast(tid));

            if (!has_nul) {
                if (!has_lt and !has_nl) {
                    setMaskBit(base_string_safe, tid);
                } else {
                    try xml_boundary.append(@intCast(tid));
                }
            }

            if (!has_ctrl and !has_dq_or_bs and !has_lt) {
                setMaskBit(base_json_str_safe, tid);
            } else if (raw[0] >= 0x20 and (has_dq_or_bs or has_lt)) {
                try json_str_boundary.append(@intCast(tid));
            }

            if (isAsciiWs(raw[0])) {
                var p: usize = 0;
                while (p < raw.len and isAsciiWs(raw[p])) : (p += 1) {}
                if (isValidJsonWsTail(raw[p..])) {
                    try json_ws_cand.append(@intCast(tid));
                }
            }
        }

        // Build CSR first-byte bucket index
        var fb_offsets: [257]u32 = undefined;
        var sum: u32 = 0;
        for (0..256) |b| {
            fb_offsets[b] = sum;
            sum += fb_counts[b];
        }
        fb_offsets[256] = sum;

        const fb_tok_ids = try allocator.alloc(u32, sum);
        errdefer allocator.free(fb_tok_ids);
        var fb_cursor = fb_offsets;
        for (0..tok_count) |tid| {
            if (!tok_is_text[tid]) continue;
            const b0 = arena.items[tok_off[tid]];
            const dst = fb_cursor[b0];
            fb_tok_ids[dst] = @intCast(tid);
            fb_cursor[b0] = dst + 1;
        }

        return .{
            .allocator = allocator,
            .vocab_size = vocab_size,
            .tok_count = tok_count,
            .bitmap_words = bitmap_words,
            .tok_tool_call_open = tok_tool_call_open,
            .tok_tool_call_close = tok_tool_call_close,
            .tok_think_open = tok_think_open,
            .tok_think_close = tok_think_close,
            .eos_ids = eos_ids,
            .n_eos = n_eos,
            .bytes_arena = try arena.toOwnedSlice(),
            .tok_off = tok_off,
            .tok_len = tok_len,
            .tok_is_text = tok_is_text,
            .fb_offsets = fb_offsets,
            .fb_tok_ids = fb_tok_ids,
            .all_text_mask = all_text_mask,
            .base_string_safe = base_string_safe,
            .base_json_str_safe = base_json_str_safe,
            .digits_only_mask = digits_only_mask,
            .int_chars_mask = int_chars_mask,
            .num_chars_mask = num_chars_mask,
            .ws_only_mask = ws_only_mask,
            .eos_mask = eos_mask,
            .xml_boundary_toks = try xml_boundary.toOwnedSlice(),
            .json_str_boundary_toks = try json_str_boundary.toOwnedSlice(),
            .json_ws_cand_toks = try json_ws_cand.toOwnedSlice(),
            .nl_only_toks = try nl_only.toOwnedSlice(),
        };
    }

    pub fn deinit(self: *VocabGrammarIndex) void {
        self.allocator.free(self.bytes_arena);
        self.allocator.free(self.tok_off);
        self.allocator.free(self.tok_len);
        self.allocator.free(self.tok_is_text);
        self.allocator.free(self.fb_tok_ids);
        self.allocator.free(self.all_text_mask);
        self.allocator.free(self.base_string_safe);
        self.allocator.free(self.base_json_str_safe);
        self.allocator.free(self.digits_only_mask);
        self.allocator.free(self.int_chars_mask);
        self.allocator.free(self.num_chars_mask);
        self.allocator.free(self.ws_only_mask);
        self.allocator.free(self.eos_mask);
        self.allocator.free(self.xml_boundary_toks);
        self.allocator.free(self.json_str_boundary_toks);
        self.allocator.free(self.json_ws_cand_toks);
        self.allocator.free(self.nl_only_toks);
    }

    pub inline fn tokenBytes(self: *const VocabGrammarIndex, tid: usize) []const u8 {
        if (tid >= self.tok_count or !self.tok_is_text[tid]) return &.{};
        const off = self.tok_off[tid];
        const len = self.tok_len[tid];
        return self.bytes_arena[off .. off + len];
    }

    pub inline fn firstByteBucket(self: *const VocabGrammarIndex, b: u8) []const u32 {
        return self.fb_tok_ids[self.fb_offsets[b]..self.fb_offsets[@as(usize, b) + 1]];
    }

    pub fn isEosToken(self: *const VocabGrammarIndex, tid: i32) bool {
        for (0..self.n_eos) |i| {
            if (self.eos_ids[i] == tid) return true;
        }
        return false;
    }

    /// Computes exact vocab bitmask of all regular tokens whose decoded UTF-8 bytes
    /// are a non-empty prefix of at least one string in `targets`.
    /// Uses `first_byte_buckets` so it runs in <50us on a 248K vocabulary.
    pub fn fillLiteralPrefixMask(
        self: *const VocabGrammarIndex,
        targets: []const []const u8,
        out_words: []u32,
    ) usize {
        std.debug.assert(out_words.len >= self.bitmap_words);
        @memset(out_words[0..self.bitmap_words], 0);

        var first_bytes: [256]bool = [_]bool{false} ** 256;
        for (targets) |t| {
            if (t.len > 0) first_bytes[t[0]] = true;
        }
        var allowed: usize = 0;
        for (0..256) |bi| {
            if (!first_bytes[bi]) continue;
            for (self.firstByteBucket(@intCast(bi))) |tid| {
                const bytes = self.tokenBytes(tid);
                for (targets) |t| {
                    if (bytes.len <= t.len and std.mem.eql(u8, bytes, t[0..bytes.len])) {
                        setMaskBit(out_words, tid);
                        allowed += 1;
                        break;
                    }
                }
            }
        }
        return allowed;
    }
};

// -----------------------------------------------------------------------------
// Compiled XML + JSON-Schema Pushdown FSM (Zero-Alloc Value Type)
// -----------------------------------------------------------------------------

pub const JsonExpect = enum(u8) {
    start_obj,
    start_arr,
    val,
    obj_key_or_end,
    obj_key,
    obj_colon,
    arr_val_or_end,
    after_val,
    in_str,
    in_str_esc,
    in_str_u0,
    in_str_u1,
    in_str_u2,
    in_str_u3,
    in_num_sign,
    in_num_zero,
    in_num_int,
    in_num_dot,
    in_num_frac,
    in_num_exp,
    in_num_exp_sign,
    in_num_exp_dig,
    in_true_1,
    in_true_2,
    in_true_3,
    in_false_1,
    in_false_2,
    in_false_3,
    in_false_4,
    in_null_1,
    in_null_2,
    in_null_3,
    done,
};

pub const JsonState = struct {
    stack: [MAX_JSON_DEPTH]u8 = [_]u8{0} ** MAX_JSON_DEPTH, // 0 = obj, 1 = arr
    depth: u8 = 0,
    expect: JsonExpect = .start_obj,
    str_is_key: bool = false,
    str_forbid_param: u8 = 0,
    str_forbid_func: u8 = 0,
    str_forbid_tc: u8 = 0,
    str_forbid_tco: u8 = 0,
};

inline fn resetJsonStrForbids(js: *JsonState) void {
    js.str_forbid_param = 0;
    js.str_forbid_func = 0;
    js.str_forbid_tc = 0;
    js.str_forbid_tco = 0;
}

pub const FsmKind = enum(u8) {
    free_or_tool_call,
    expect_tool_call_open,
    func_open_lit,
    func_name,
    func_name_gt_nl,
    after_param,
    after_param_lt,
    param_open_lit,
    param_name,
    param_name_gt_nl,
    param_val,
    closing_param,
    func_close_lit,
    expect_tool_call_close,
    after_tool_call,
};

pub const FsmState = struct {
    kind: FsmKind = .expect_tool_call_open,
    leading_nl_rem: u8 = 0,
    lit_pos: u8 = 0,
    cur_tool_idx: u16 = 0,
    cur_param_idx: u16 = 0,
    match_len: u16 = 0,
    cand_mask: Bitset256 = .{},
    emitted_params: Bitset256 = .{},

    // Scalar / String parameter value state
    val_sub: u8 = 0,
    str_close_match: u8 = 0, // 0..LIT_PARAM_CLOSE.len-1 prefix of "\n</parameter>\n"
    forbid_param: u8 = 0, // 0..11 prefix of "</parameter>" (mid-line)
    forbid_func: u8 = 0, // 0..10 prefix of "</function>"
    forbid_tc: u8 = 0, // 0..11 prefix of "</tool_call>"
    forbid_tco: u8 = 0, // 0..10 prefix of "<tool_call>"

    // Object / Array JSON pushdown state
    json: JsonState = .{},
};

inline fn advanceForbid(pos: u8, ch: u8, comptime pat: []const u8) u8 {
    if (pos < pat.len and ch == pat[pos]) return pos + 1;
    if (ch == pat[0]) return 1;
    return 0;
}

fn enterParamVal(spec: *const ToolSchemaSet, st: *FsmState) void {
    const p = &spec.tools[st.cur_tool_idx].params[st.cur_param_idx];
    st.kind = .param_val;
    st.val_sub = 0;
    st.str_close_match = 0;
    st.forbid_param = 0;
    st.forbid_func = 0;
    st.forbid_tc = 0;
    st.forbid_tco = 0;
    st.match_len = 0;
    st.json = .{};

    switch (p.param_type) {
        .enum_val => {
            st.cand_mask = Bitset256.fromCount(p.enum_literals.len);
        },
        .object => {
            st.json.expect = .start_obj;
        },
        .array => {
            st.json.expect = .start_arr;
        },
        else => {},
    }
}

fn finishJsonValue(js: *JsonState) void {
    js.expect = if (js.depth == 0) .done else .after_val;
}

fn stepJsonByte(js: *JsonState, ch: u8, nullable: bool) bool {
    // Allow one immediate re-dispatch when a number terminates on delimiter/whitespace
    var loops: u8 = 0;
    while (loops < 2) : (loops += 1) {
        switch (js.expect) {
            .start_obj => {
                if (ch == '{') {
                    js.stack[0] = 0;
                    js.depth = 1;
                    js.expect = .obj_key_or_end;
                    return true;
                }
                if (nullable and ch == 'n') {
                    js.expect = .in_null_1;
                    return true;
                }
                return false;
            },
            .start_arr => {
                if (ch == '[') {
                    js.stack[0] = 1;
                    js.depth = 1;
                    js.expect = .arr_val_or_end;
                    return true;
                }
                if (nullable and ch == 'n') {
                    js.expect = .in_null_1;
                    return true;
                }
                return false;
            },
            .val => {
                if (isAsciiWs(ch)) return true;
                switch (ch) {
                    '{' => {
                        if (js.depth >= MAX_JSON_DEPTH) return false;
                        js.stack[js.depth] = 0;
                        js.depth += 1;
                        js.expect = .obj_key_or_end;
                        return true;
                    },
                    '[' => {
                        if (js.depth >= MAX_JSON_DEPTH) return false;
                        js.stack[js.depth] = 1;
                        js.depth += 1;
                        js.expect = .arr_val_or_end;
                        return true;
                    },
                    '"' => {
                        js.expect = .in_str;
                        js.str_is_key = false;
                        resetJsonStrForbids(js);
                        return true;
                    },
                    '-' => {
                        js.expect = .in_num_sign;
                        return true;
                    },
                    '0' => {
                        js.expect = .in_num_zero;
                        return true;
                    },
                    '1'...'9' => {
                        js.expect = .in_num_int;
                        return true;
                    },
                    't' => {
                        js.expect = .in_true_1;
                        return true;
                    },
                    'f' => {
                        js.expect = .in_false_1;
                        return true;
                    },
                    'n' => {
                        js.expect = .in_null_1;
                        return true;
                    },
                    else => return false,
                }
            },
            .arr_val_or_end => {
                if (isAsciiWs(ch)) return true;
                if (ch == ']') {
                    if (js.depth == 0 or js.stack[js.depth - 1] != 1) return false;
                    js.depth -= 1;
                    finishJsonValue(js);
                    return true;
                }
                js.expect = .val;
                continue;
            },
            .obj_key_or_end => {
                if (isAsciiWs(ch)) return true;
                if (ch == '}') {
                    if (js.depth == 0 or js.stack[js.depth - 1] != 0) return false;
                    js.depth -= 1;
                    finishJsonValue(js);
                    return true;
                }
                if (ch == '"') {
                    js.expect = .in_str;
                    js.str_is_key = true;
                    resetJsonStrForbids(js);
                    return true;
                }
                return false;
            },
            .obj_key => {
                if (isAsciiWs(ch)) return true;
                if (ch == '"') {
                    js.expect = .in_str;
                    js.str_is_key = true;
                    resetJsonStrForbids(js);
                    return true;
                }
                return false;
            },
            .obj_colon => {
                if (isAsciiWs(ch)) return true;
                if (ch == ':') {
                    js.expect = .val;
                    return true;
                }
                return false;
            },
            .after_val => {
                if (isAsciiWs(ch)) return true;
                if (js.depth == 0) return false;
                const in_arr = (js.stack[js.depth - 1] == 1);
                if (ch == ',') {
                    js.expect = if (in_arr) .val else .obj_key;
                    return true;
                }
                if ((in_arr and ch == ']') or (!in_arr and ch == '}')) {
                    js.depth -= 1;
                    finishJsonValue(js);
                    return true;
                }
                return false;
            },
            .in_str => {
                if (ch < 0x20) return false; // RFC 8259 forbids unescaped control chars in JSON strings
                if (ch == '"') {
                    resetJsonStrForbids(js);
                    if (js.str_is_key) {
                        js.expect = .obj_colon;
                    } else {
                        finishJsonValue(js);
                    }
                    return true;
                }
                if (ch == '\\') {
                    resetJsonStrForbids(js);
                    js.expect = .in_str_esc;
                    return true;
                }
                const nf = advanceForbid(js.str_forbid_param, ch, FORBID_PARAM);
                if (nf >= FORBID_PARAM.len) return false;
                js.str_forbid_param = nf;

                const nff = advanceForbid(js.str_forbid_func, ch, FORBID_FUNC);
                if (nff >= FORBID_FUNC.len) return false;
                js.str_forbid_func = nff;

                const nftc = advanceForbid(js.str_forbid_tc, ch, FORBID_TC_CLOSE);
                if (nftc >= FORBID_TC_CLOSE.len) return false;
                js.str_forbid_tc = nftc;

                const nftco = advanceForbid(js.str_forbid_tco, ch, FORBID_TC_OPEN);
                if (nftco >= FORBID_TC_OPEN.len) return false;
                js.str_forbid_tco = nftco;
                return true;
            },
            .in_str_esc => {
                switch (ch) {
                    '"', '\\', '/', 'b', 'f', 'n', 'r', 't' => {
                        js.expect = .in_str;
                        return true;
                    },
                    'u' => {
                        js.expect = .in_str_u0;
                        return true;
                    },
                    else => return false,
                }
            },
            .in_str_u0 => {
                if (!isHexDigit(ch)) return false;
                js.expect = .in_str_u1;
                return true;
            },
            .in_str_u1 => {
                if (!isHexDigit(ch)) return false;
                js.expect = .in_str_u2;
                return true;
            },
            .in_str_u2 => {
                if (!isHexDigit(ch)) return false;
                js.expect = .in_str_u3;
                return true;
            },
            .in_str_u3 => {
                if (!isHexDigit(ch)) return false;
                js.expect = .in_str;
                return true;
            },
            .in_num_sign => {
                if (ch == '0') {
                    js.expect = .in_num_zero;
                    return true;
                }
                if (ch >= '1' and ch <= '9') {
                    js.expect = .in_num_int;
                    return true;
                }
                return false;
            },
            .in_num_zero => {
                if (ch == '.') {
                    js.expect = .in_num_dot;
                    return true;
                }
                if (ch == 'e' or ch == 'E') {
                    js.expect = .in_num_exp;
                    return true;
                }
                js.expect = .after_val;
                continue;
            },
            .in_num_int => {
                if (ch >= '0' and ch <= '9') return true;
                if (ch == '.') {
                    js.expect = .in_num_dot;
                    return true;
                }
                if (ch == 'e' or ch == 'E') {
                    js.expect = .in_num_exp;
                    return true;
                }
                js.expect = .after_val;
                continue;
            },
            .in_num_dot => {
                if (ch >= '0' and ch <= '9') {
                    js.expect = .in_num_frac;
                    return true;
                }
                return false;
            },
            .in_num_frac => {
                if (ch >= '0' and ch <= '9') return true;
                if (ch == 'e' or ch == 'E') {
                    js.expect = .in_num_exp;
                    return true;
                }
                js.expect = .after_val;
                continue;
            },
            .in_num_exp => {
                if (ch == '+' or ch == '-') {
                    js.expect = .in_num_exp_sign;
                    return true;
                }
                if (ch >= '0' and ch <= '9') {
                    js.expect = .in_num_exp_dig;
                    return true;
                }
                return false;
            },
            .in_num_exp_sign => {
                if (ch >= '0' and ch <= '9') {
                    js.expect = .in_num_exp_dig;
                    return true;
                }
                return false;
            },
            .in_num_exp_dig => {
                if (ch >= '0' and ch <= '9') return true;
                js.expect = .after_val;
                continue;
            },
            .in_true_1 => {
                if (ch != 'r') return false;
                js.expect = .in_true_2;
                return true;
            },
            .in_true_2 => {
                if (ch != 'u') return false;
                js.expect = .in_true_3;
                return true;
            },
            .in_true_3 => {
                if (ch != 'e') return false;
                finishJsonValue(js);
                return true;
            },
            .in_false_1 => {
                if (ch != 'a') return false;
                js.expect = .in_false_2;
                return true;
            },
            .in_false_2 => {
                if (ch != 'l') return false;
                js.expect = .in_false_3;
                return true;
            },
            .in_false_3 => {
                if (ch != 's') return false;
                js.expect = .in_false_4;
                return true;
            },
            .in_false_4 => {
                if (ch != 'e') return false;
                finishJsonValue(js);
                return true;
            },
            .in_null_1 => {
                if (ch != 'u') return false;
                js.expect = .in_null_2;
                return true;
            },
            .in_null_2 => {
                if (ch != 'l') return false;
                js.expect = .in_null_3;
                return true;
            },
            .in_null_3 => {
                if (ch != 'l') return false;
                finishJsonValue(js);
                return true;
            },
            .done => return false,
        }
    }
    return false;
}

fn stepParamValByte(spec: *const ToolSchemaSet, st: *FsmState, ch: u8) bool {
    const p = &spec.tools[st.cur_tool_idx].params[st.cur_param_idx];
    switch (p.param_type) {
        .string, .any => {
            if (ch == 0) return false;
            // Once "\n</parameter>" (LIT_PARAM_CLOSE.len - 1 = 13 bytes) is matched, next byte MUST be '\n' to close cleanly!
            if (st.str_close_match == LIT_PARAM_CLOSE.len - 1) {
                if (ch != '\n') return false;
                st.kind = .after_param;
                st.str_close_match = 0;
                st.forbid_param = 0;
                st.forbid_func = 0;
                st.forbid_tc = 0;
                st.forbid_tco = 0;
                return true;
            }

            // Update closing-tag matcher "\n</parameter>\n"
            const prev_close = st.str_close_match;
            if (ch == LIT_PARAM_CLOSE[prev_close]) {
                st.str_close_match = prev_close + 1;
            } else if (ch == '\n') {
                st.str_close_match = 1;
            } else {
                st.str_close_match = 0;
            }

            // Update forbidden mid-line "</parameter>" matcher (only active when NOT preceded by '\n')
            if (prev_close == 1 and ch == '<') {
                st.forbid_param = 0;
            } else if (st.str_close_match >= 2) {
                st.forbid_param = 0;
            } else {
                const nfp = advanceForbid(st.forbid_param, ch, FORBID_PARAM);
                if (nfp >= FORBID_PARAM.len) return false;
                st.forbid_param = nfp;
            }

            // Forbid "</function>", "</tool_call>", "<tool_call>" anywhere inside string parameter
            const nff = advanceForbid(st.forbid_func, ch, FORBID_FUNC);
            if (nff >= FORBID_FUNC.len) return false;
            st.forbid_func = nff;

            const nftc = advanceForbid(st.forbid_tc, ch, FORBID_TC_CLOSE);
            if (nftc >= FORBID_TC_CLOSE.len) return false;
            st.forbid_tc = nftc;

            const nftco = advanceForbid(st.forbid_tco, ch, FORBID_TC_OPEN);
            if (nftco >= FORBID_TC_OPEN.len) return false;
            st.forbid_tco = nftco;

            return true;
        },
        .integer => {
            switch (st.val_sub) {
                0 => { // start
                    if (ch == '-') {
                        st.val_sub = 1;
                        return true;
                    }
                    if (ch == '0') {
                        st.val_sub = 2;
                        return true;
                    }
                    if (ch >= '1' and ch <= '9') {
                        st.val_sub = 3;
                        return true;
                    }
                    if (p.nullable and ch == 'n') {
                        st.val_sub = 10;
                        return true;
                    }
                    return false;
                },
                1 => { // after '-'
                    if (ch == '0') {
                        st.val_sub = 2;
                        return true;
                    }
                    if (ch >= '1' and ch <= '9') {
                        st.val_sub = 3;
                        return true;
                    }
                    return false;
                },
                2 => { // after leading '0' or "null"
                    if (ch == '\n') {
                        st.kind = .closing_param;
                        st.lit_pos = 1;
                        return true;
                    }
                    return false;
                },
                3 => { // [1-9][0-9]*
                    if (ch >= '0' and ch <= '9') return true;
                    if (ch == '\n') {
                        st.kind = .closing_param;
                        st.lit_pos = 1;
                        return true;
                    }
                    return false;
                },
                10 => {
                    if (ch != 'u') return false;
                    st.val_sub = 11;
                    return true;
                },
                11 => {
                    if (ch != 'l') return false;
                    st.val_sub = 12;
                    return true;
                },
                12 => {
                    if (ch != 'l') return false;
                    st.val_sub = 2;
                    return true;
                },
                else => return false,
            }
        },
        .number => {
            switch (st.val_sub) {
                0 => {
                    if (ch == '-') {
                        st.val_sub = 1;
                        return true;
                    }
                    if (ch == '0') {
                        st.val_sub = 2;
                        return true;
                    }
                    if (ch >= '1' and ch <= '9') {
                        st.val_sub = 3;
                        return true;
                    }
                    if (p.nullable and ch == 'n') {
                        st.val_sub = 10;
                        return true;
                    }
                    return false;
                },
                1 => {
                    if (ch == '0') {
                        st.val_sub = 2;
                        return true;
                    }
                    if (ch >= '1' and ch <= '9') {
                        st.val_sub = 3;
                        return true;
                    }
                    return false;
                },
                2 => { // after '0'
                    if (ch == '.') {
                        st.val_sub = 4;
                        return true;
                    }
                    if (ch == 'e' or ch == 'E') {
                        st.val_sub = 6;
                        return true;
                    }
                    if (ch == '\n') {
                        st.kind = .closing_param;
                        st.lit_pos = 1;
                        return true;
                    }
                    return false;
                },
                3 => { // int digits
                    if (ch >= '0' and ch <= '9') return true;
                    if (ch == '.') {
                        st.val_sub = 4;
                        return true;
                    }
                    if (ch == 'e' or ch == 'E') {
                        st.val_sub = 6;
                        return true;
                    }
                    if (ch == '\n') {
                        st.kind = .closing_param;
                        st.lit_pos = 1;
                        return true;
                    }
                    return false;
                },
                4 => { // after '.'
                    if (ch >= '0' and ch <= '9') {
                        st.val_sub = 5;
                        return true;
                    }
                    return false;
                },
                5 => { // frac digits
                    if (ch >= '0' and ch <= '9') return true;
                    if (ch == 'e' or ch == 'E') {
                        st.val_sub = 6;
                        return true;
                    }
                    if (ch == '\n') {
                        st.kind = .closing_param;
                        st.lit_pos = 1;
                        return true;
                    }
                    return false;
                },
                6 => { // after 'e'/'E'
                    if (ch == '+' or ch == '-') {
                        st.val_sub = 7;
                        return true;
                    }
                    if (ch >= '0' and ch <= '9') {
                        st.val_sub = 8;
                        return true;
                    }
                    return false;
                },
                7 => { // after exp sign
                    if (ch >= '0' and ch <= '9') {
                        st.val_sub = 8;
                        return true;
                    }
                    return false;
                },
                8 => { // exp digits
                    if (ch >= '0' and ch <= '9') return true;
                    if (ch == '\n') {
                        st.kind = .closing_param;
                        st.lit_pos = 1;
                        return true;
                    }
                    return false;
                },
                10 => {
                    if (ch != 'u') return false;
                    st.val_sub = 11;
                    return true;
                },
                11 => {
                    if (ch != 'l') return false;
                    st.val_sub = 12;
                    return true;
                },
                12 => {
                    if (ch != 'l') return false;
                    st.val_sub = 13;
                    return true;
                },
                13 => { // done null
                    if (ch == '\n') {
                        st.kind = .closing_param;
                        st.lit_pos = 1;
                        return true;
                    }
                    return false;
                },
                else => return false,
            }
        },
        .boolean => {
            switch (st.val_sub) {
                0 => {
                    if (ch == 't') {
                        st.val_sub = 1;
                        return true;
                    }
                    if (ch == 'f') {
                        st.val_sub = 5;
                        return true;
                    }
                    if (p.nullable and ch == 'n') {
                        st.val_sub = 10;
                        return true;
                    }
                    return false;
                },
                1 => {
                    if (ch != 'r') return false;
                    st.val_sub = 2;
                    return true;
                },
                2 => {
                    if (ch != 'u') return false;
                    st.val_sub = 3;
                    return true;
                },
                3 => {
                    if (ch != 'e') return false;
                    st.val_sub = 4;
                    return true;
                },
                5 => {
                    if (ch != 'a') return false;
                    st.val_sub = 6;
                    return true;
                },
                6 => {
                    if (ch != 'l') return false;
                    st.val_sub = 7;
                    return true;
                },
                7 => {
                    if (ch != 's') return false;
                    st.val_sub = 8;
                    return true;
                },
                8 => {
                    if (ch != 'e') return false;
                    st.val_sub = 4;
                    return true;
                },
                10 => {
                    if (ch != 'u') return false;
                    st.val_sub = 11;
                    return true;
                },
                11 => {
                    if (ch != 'l') return false;
                    st.val_sub = 12;
                    return true;
                },
                12 => {
                    if (ch != 'l') return false;
                    st.val_sub = 4;
                    return true;
                },
                4 => { // done bool/null
                    if (ch == '\n') {
                        st.kind = .closing_param;
                        st.lit_pos = 1;
                        return true;
                    }
                    return false;
                },
                else => return false,
            }
        },
        .null_type => {
            switch (st.val_sub) {
                0 => {
                    if (ch != 'n') return false;
                    st.val_sub = 1;
                    return true;
                },
                1 => {
                    if (ch != 'u') return false;
                    st.val_sub = 2;
                    return true;
                },
                2 => {
                    if (ch != 'l') return false;
                    st.val_sub = 3;
                    return true;
                },
                3 => {
                    if (ch != 'l') return false;
                    st.val_sub = 4;
                    return true;
                },
                4 => {
                    if (ch == '\n') {
                        st.kind = .closing_param;
                        st.lit_pos = 1;
                        return true;
                    }
                    return false;
                },
                else => return false,
            }
        },
        .enum_val => {
            // Check exact completion on '\n' first
            if (ch == '\n') {
                for (p.enum_literals, 0..) |lit, ei| {
                    if (!st.cand_mask.has(ei)) continue;
                    if (lit.len == st.match_len) {
                        st.kind = .closing_param;
                        st.lit_pos = 1;
                        return true;
                    }
                }
            }
            var next_mask = Bitset256{};
            for (p.enum_literals, 0..) |lit, ei| {
                if (!st.cand_mask.has(ei)) continue;
                if (st.match_len < lit.len and lit[st.match_len] == ch) {
                    next_mask.set(ei);
                }
            }
            if (next_mask.isEmpty()) return false;
            st.cand_mask = next_mask;
            st.match_len += 1;
            return true;
        },
        .object, .array => {
            if (st.json.expect == .done) {
                if (ch == '\n') {
                    st.kind = .closing_param;
                    st.lit_pos = 1;
                    return true;
                }
                return false;
            }
            return stepJsonByte(&st.json, ch, p.nullable);
        },
    }
}

pub fn stepByte(spec: *const ToolSchemaSet, st: *FsmState, ch: u8, has_special_tool_toks: bool) bool {
    switch (st.kind) {
        .free_or_tool_call => {
            if (!has_special_tool_toks) {
                if (ch == LIT_TOOL_CALL_OPEN_BYTES[st.lit_pos]) {
                    st.lit_pos += 1;
                    if (st.lit_pos == LIT_TOOL_CALL_OPEN_BYTES.len) {
                        st.kind = .func_open_lit;
                        st.lit_pos = 0;
                    }
                } else if (ch == LIT_TOOL_CALL_OPEN_BYTES[0]) {
                    st.lit_pos = 1;
                } else {
                    st.lit_pos = 0;
                }
            }
            return true;
        },
        .expect_tool_call_open => {
            if (st.leading_nl_rem > 0 and ch == '\n') {
                st.leading_nl_rem -= 1;
                return true;
            }
            if (!has_special_tool_toks) {
                if (ch == LIT_TOOL_CALL_OPEN_BYTES[st.lit_pos]) {
                    st.lit_pos += 1;
                    if (st.lit_pos == LIT_TOOL_CALL_OPEN_BYTES.len) {
                        st.kind = .func_open_lit;
                        st.lit_pos = 0;
                    }
                    return true;
                }
            }
            return false;
        },
        .func_open_lit => {
            if (ch != LIT_FUNC_OPEN[st.lit_pos]) return false;
            st.lit_pos += 1;
            if (st.lit_pos == LIT_FUNC_OPEN.len) {
                st.kind = .func_name;
                st.lit_pos = 0;
                st.cand_mask = spec.all_tools_mask;
                st.match_len = 0;
            }
            return true;
        },
        .func_name => {
            if (ch == '>') {
                for (spec.tools, 0..) |t, ti| {
                    if (!st.cand_mask.has(ti)) continue;
                    if (t.name.len == st.match_len) {
                        st.cur_tool_idx = @intCast(ti);
                        st.kind = .func_name_gt_nl;
                        st.lit_pos = 1; // '>' already consumed
                        return true;
                    }
                }
                return false;
            }
            var next_mask = Bitset256{};
            for (spec.tools, 0..) |t, ti| {
                if (!st.cand_mask.has(ti)) continue;
                if (st.match_len < t.name.len and t.name[st.match_len] == ch) {
                    next_mask.set(ti);
                }
            }
            if (next_mask.isEmpty()) return false;
            st.cand_mask = next_mask;
            st.match_len += 1;
            return true;
        },
        .func_name_gt_nl => {
            if (ch != LIT_GT_NL[st.lit_pos]) return false;
            st.lit_pos += 1;
            if (st.lit_pos == LIT_GT_NL.len) {
                st.kind = .after_param;
                st.lit_pos = 0;
                st.emitted_params = .{};
            }
            return true;
        },
        .after_param => {
            if (ch != '<') return false;
            st.kind = .after_param_lt;
            return true;
        },
        .after_param_lt => {
            const tool = &spec.tools[st.cur_tool_idx];
            const rem_params = tool.all_params_mask.bitAndNot(st.emitted_params);
            const can_end = st.emitted_params.containsAll(tool.required_mask);
            if (ch == 'p' and !rem_params.isEmpty()) {
                st.kind = .param_open_lit;
                st.lit_pos = 2; // "<p" consumed
                return true;
            }
            if (ch == '/' and can_end) {
                st.kind = .func_close_lit;
                st.lit_pos = 2; // "</" consumed
                return true;
            }
            return false;
        },
        .param_open_lit => {
            if (ch != LIT_PARAM_OPEN[st.lit_pos]) return false;
            st.lit_pos += 1;
            if (st.lit_pos == LIT_PARAM_OPEN.len) {
                const tool = &spec.tools[st.cur_tool_idx];
                st.kind = .param_name;
                st.lit_pos = 0;
                st.cand_mask = tool.all_params_mask.bitAndNot(st.emitted_params);
                st.match_len = 0;
            }
            return true;
        },
        .param_name => {
            const tool = &spec.tools[st.cur_tool_idx];
            if (ch == '>') {
                for (tool.params, 0..) |p, pi| {
                    if (!st.cand_mask.has(pi)) continue;
                    if (p.name.len == st.match_len) {
                        st.cur_param_idx = @intCast(pi);
                        st.emitted_params.set(pi);
                        st.kind = .param_name_gt_nl;
                        st.lit_pos = 1; // '>' already consumed
                        return true;
                    }
                }
                return false;
            }
            var next_mask = Bitset256{};
            for (tool.params, 0..) |p, pi| {
                if (!st.cand_mask.has(pi)) continue;
                if (st.match_len < p.name.len and p.name[st.match_len] == ch) {
                    next_mask.set(pi);
                }
            }
            if (next_mask.isEmpty()) return false;
            st.cand_mask = next_mask;
            st.match_len += 1;
            return true;
        },
        .param_name_gt_nl => {
            if (ch != LIT_GT_NL[st.lit_pos]) return false;
            st.lit_pos += 1;
            if (st.lit_pos == LIT_GT_NL.len) {
                st.lit_pos = 0;
                enterParamVal(spec, st);
            }
            return true;
        },
        .param_val => return stepParamValByte(spec, st, ch),
        .closing_param => {
            if (ch != LIT_PARAM_CLOSE[st.lit_pos]) return false;
            st.lit_pos += 1;
            if (st.lit_pos == LIT_PARAM_CLOSE.len) {
                st.kind = .after_param;
                st.lit_pos = 0;
            }
            return true;
        },
        .func_close_lit => {
            if (ch != LIT_FUNC_CLOSE[st.lit_pos]) return false;
            st.lit_pos += 1;
            if (st.lit_pos == LIT_FUNC_CLOSE.len) {
                st.kind = .expect_tool_call_close;
                st.lit_pos = 0;
            }
            return true;
        },
        .expect_tool_call_close => {
            if (!has_special_tool_toks) {
                if (ch == LIT_TOOL_CALL_CLOSE_BYTES[st.lit_pos]) {
                    st.lit_pos += 1;
                    if (st.lit_pos == LIT_TOOL_CALL_CLOSE_BYTES.len) {
                        st.kind = if (spec.auto_subset and spec.parallel_tool_calls) .free_or_tool_call else .after_tool_call;
                        st.lit_pos = 0;
                    }
                    return true;
                }
            }
            return false;
        },
        .after_tool_call => {
            if (!spec.parallel_tool_calls) return false;
            if (ch == '\n') {
                st.kind = .expect_tool_call_open;
                st.leading_nl_rem = 1; // allow up to 1 more '\n' (so "\n" or "\n\n" works)
                st.lit_pos = 0;
                return true;
            }
            if (!has_special_tool_toks and ch == LIT_TOOL_CALL_OPEN_BYTES[0]) {
                st.kind = .expect_tool_call_open;
                st.leading_nl_rem = 0;
                st.lit_pos = 1;
                return true;
            }
            return false;
        },
    }
}

pub fn stepBytes(
    spec: *const ToolSchemaSet,
    state: FsmState,
    bytes: []const u8,
    has_special_tool_toks: bool,
) ?FsmState {
    if (bytes.len == 0) return null;
    var cur = state;
    for (bytes) |ch| {
        if (!stepByte(spec, &cur, ch, has_special_tool_toks)) return null;
    }
    return cur;
}

pub const TokenStepResult = union(enum) {
    next: FsmState,
    finished,
    invalid,
};

pub fn stepToken(
    spec: *const ToolSchemaSet,
    idx: *const VocabGrammarIndex,
    state: FsmState,
    tok_id: i32,
) TokenStepResult {
    if (tok_id < 0 or @as(usize, @intCast(tok_id)) >= idx.vocab_size) return .invalid;
    const has_sp = (idx.tok_tool_call_open >= 0 and idx.tok_tool_call_close >= 0);

    // Handle special tokens explicitly
    if (state.kind == .free_or_tool_call) {
        if (idx.isEosToken(tok_id)) return .finished;
        if (has_sp and tok_id == idx.tok_tool_call_open) {
            var next = state;
            next.kind = .func_open_lit;
            next.leading_nl_rem = 0;
            next.lit_pos = 0;
            return .{ .next = next };
        }
        const uid: usize = @intCast(tok_id);
        if (uid >= idx.tok_count or !idx.tok_is_text[uid]) return .invalid;
        if (has_sp) return .{ .next = state };
        if (stepBytes(spec, state, idx.tokenBytes(uid), has_sp)) |ns| {
            return .{ .next = ns };
        }
        return .invalid;
    }
    if (state.kind == .expect_tool_call_open and has_sp and tok_id == idx.tok_tool_call_open) {
        var next = state;
        next.kind = .func_open_lit;
        next.leading_nl_rem = 0;
        next.lit_pos = 0;
        return .{ .next = next };
    }
    if (state.kind == .expect_tool_call_close and has_sp and tok_id == idx.tok_tool_call_close) {
        var next = state;
        next.kind = if (spec.auto_subset and spec.parallel_tool_calls) .free_or_tool_call else .after_tool_call;
        next.lit_pos = 0;
        return .{ .next = next };
    }
    if (state.kind == .after_tool_call) {
        if (idx.isEosToken(tok_id)) return .finished;
        if (spec.parallel_tool_calls and has_sp and tok_id == idx.tok_tool_call_open) {
            var next = state;
            next.kind = .func_open_lit;
            next.leading_nl_rem = 0;
            next.lit_pos = 0;
            return .{ .next = next };
        }
    }

    const uid: usize = @intCast(tok_id);
    if (uid >= idx.tok_count or !idx.tok_is_text[uid]) return .invalid;
    const bytes = idx.tokenBytes(uid);
    if (stepBytes(spec, state, bytes, has_sp)) |ns| {
        return .{ .next = ns };
    }
    return .invalid;
}

// -----------------------------------------------------------------------------
// Fast Vocab Bitmask Generation (< 50 us per step on 248K vocab)
// -----------------------------------------------------------------------------

fn evalCandidateSlice(
    spec: *const ToolSchemaSet,
    idx: *const VocabGrammarIndex,
    state: FsmState,
    cands: []const u32,
    has_sp: bool,
    out_words: []u32,
) void {
    for (cands) |tid| {
        if (stepBytes(spec, state, idx.tokenBytes(tid), has_sp) != null) {
            setMaskBit(out_words, tid);
        }
    }
}

fn evalFirstByteSet(
    spec: *const ToolSchemaSet,
    idx: *const VocabGrammarIndex,
    state: FsmState,
    fb_allowed: *const [256]bool,
    has_sp: bool,
    out_words: []u32,
) void {
    for (0..256) |bi| {
        if (!fb_allowed[bi]) continue;
        evalCandidateSlice(spec, idx, state, idx.firstByteBucket(@intCast(bi)), has_sp, out_words);
    }
}

fn fillJsonParamMask(
    spec: *const ToolSchemaSet,
    idx: *const VocabGrammarIndex,
    state: FsmState,
    nullable: bool,
    has_sp: bool,
    out_words: []u32,
) void {
    const js = state.json;
    if (js.expect == .in_str) {
        // Tier 3 fast path: 31 KB memcpy of base_json_str_safe + boundary tokens!
        @memcpy(out_words[0..idx.bitmap_words], idx.base_json_str_safe);
        // If partially matching any forbidden XML tool tag, tokens starting with the next byte
        // could complete it without containing '"', '\', or '<'!
        var recheck: [256]bool = [_]bool{false} ** 256;
        if (js.str_forbid_param > 0 and js.str_forbid_param < FORBID_PARAM.len) {
            recheck[FORBID_PARAM[js.str_forbid_param]] = true;
        }
        if (js.str_forbid_func > 0 and js.str_forbid_func < FORBID_FUNC.len) {
            recheck[FORBID_FUNC[js.str_forbid_func]] = true;
        }
        if (js.str_forbid_tc > 0 and js.str_forbid_tc < FORBID_TC_CLOSE.len) {
            recheck[FORBID_TC_CLOSE[js.str_forbid_tc]] = true;
        }
        if (js.str_forbid_tco > 0 and js.str_forbid_tco < FORBID_TC_OPEN.len) {
            recheck[FORBID_TC_OPEN[js.str_forbid_tco]] = true;
        }
        for (0..256) |bi| {
            if (!recheck[bi]) continue;
            for (idx.firstByteBucket(@intCast(bi))) |tid| {
                const w_idx = tid >> 5;
                const bit = @as(u32, 1) << @as(u5, @intCast(tid & 31));
                if (stepBytes(spec, state, idx.tokenBytes(tid), has_sp) != null) {
                    out_words[w_idx] |= bit;
                } else {
                    out_words[w_idx] &= ~bit;
                }
            }
        }
        evalCandidateSlice(spec, idx, state, idx.json_str_boundary_toks, has_sp, out_words);
        return;
    }

    @memset(out_words[0..idx.bitmap_words], 0);
    var fb: [256]bool = [_]bool{false} ** 256;
    var check_json_ws = false;

    switch (js.expect) {
        .start_obj => {
            fb['{'] = true;
            if (nullable) fb['n'] = true;
        },
        .start_arr => {
            fb['['] = true;
            if (nullable) fb['n'] = true;
        },
        .val => {
            fb['{'] = true;
            fb['['] = true;
            fb['"'] = true;
            fb['-'] = true;
            for ('0'..'9' + 1) |d| fb[d] = true;
            fb['t'] = true;
            fb['f'] = true;
            fb['n'] = true;
            check_json_ws = true;
        },
        .arr_val_or_end => {
            fb[']'] = true;
            fb['{'] = true;
            fb['['] = true;
            fb['"'] = true;
            fb['-'] = true;
            for ('0'..'9' + 1) |d| fb[d] = true;
            fb['t'] = true;
            fb['f'] = true;
            fb['n'] = true;
            check_json_ws = true;
        },
        .obj_key_or_end => {
            fb['}'] = true;
            fb['"'] = true;
            check_json_ws = true;
        },
        .obj_key => {
            fb['"'] = true;
            check_json_ws = true;
        },
        .obj_colon => {
            fb[':'] = true;
            check_json_ws = true;
        },
        .after_val => {
            fb[','] = true;
            if (js.depth > 0) {
                fb[if (js.stack[js.depth - 1] == 1) ']' else '}'] = true;
            }
            check_json_ws = true;
        },
        .in_str => unreachable,
        .in_str_esc => {
            for ([_]u8{ '"', '\\', '/', 'b', 'f', 'n', 'r', 't', 'u' }) |c| fb[c] = true;
        },
        .in_str_u0, .in_str_u1, .in_str_u2, .in_str_u3 => {
            for ('0'..'9' + 1) |c| fb[c] = true;
            for ('a'..'f' + 1) |c| fb[c] = true;
            for ('A'..'F' + 1) |c| fb[c] = true;
        },
        .in_num_sign, .in_num_dot, .in_num_exp_sign => {
            for ('0'..'9' + 1) |c| fb[c] = true;
        },
        .in_num_zero => {
            fb['.'] = true;
            fb['e'] = true;
            fb['E'] = true;
            fb[','] = true;
            if (js.depth > 0) fb[if (js.stack[js.depth - 1] == 1) ']' else '}'] = true;
            check_json_ws = true;
        },
        .in_num_int => {
            for ('0'..'9' + 1) |c| fb[c] = true;
            fb['.'] = true;
            fb['e'] = true;
            fb['E'] = true;
            fb[','] = true;
            if (js.depth > 0) fb[if (js.stack[js.depth - 1] == 1) ']' else '}'] = true;
            check_json_ws = true;
        },
        .in_num_frac => {
            for ('0'..'9' + 1) |c| fb[c] = true;
            fb['e'] = true;
            fb['E'] = true;
            fb[','] = true;
            if (js.depth > 0) fb[if (js.stack[js.depth - 1] == 1) ']' else '}'] = true;
            check_json_ws = true;
        },
        .in_num_exp => {
            fb['+'] = true;
            fb['-'] = true;
            for ('0'..'9' + 1) |c| fb[c] = true;
        },
        .in_num_exp_dig => {
            for ('0'..'9' + 1) |c| fb[c] = true;
            fb[','] = true;
            if (js.depth > 0) fb[if (js.stack[js.depth - 1] == 1) ']' else '}'] = true;
            check_json_ws = true;
        },
        .in_true_1 => fb['r'] = true,
        .in_true_2 => fb['u'] = true,
        .in_true_3 => fb['e'] = true,
        .in_false_1 => fb['a'] = true,
        .in_false_2 => fb['l'] = true,
        .in_false_3 => fb['s'] = true,
        .in_false_4 => fb['e'] = true,
        .in_null_1 => fb['u'] = true,
        .in_null_2 => fb['l'] = true,
        .in_null_3 => fb['l'] = true,
        .done => fb['\n'] = true,
    }

    evalFirstByteSet(spec, idx, state, &fb, has_sp, out_words);
    if (check_json_ws) {
        evalCandidateSlice(spec, idx, state, idx.json_ws_cand_toks, has_sp, out_words);
    }
}

pub fn fillStateBitmask(
    spec: *const ToolSchemaSet,
    idx: *const VocabGrammarIndex,
    state: FsmState,
    out_words: []u32,
) usize {
    std.debug.assert(out_words.len >= idx.bitmap_words);
    const words = out_words[0..idx.bitmap_words];
    const has_sp = (idx.tok_tool_call_open >= 0 and idx.tok_tool_call_close >= 0);

    switch (state.kind) {
        .free_or_tool_call => {
            @memcpy(words, idx.all_text_mask);
            for (0..idx.bitmap_words) |wi| {
                words[wi] |= idx.eos_mask[wi];
            }
            if (has_sp) {
                setMaskBit(words, @intCast(idx.tok_tool_call_open));
            }
        },
        .expect_tool_call_open => {
            @memset(words, 0);
            if (has_sp) {
                setMaskBit(words, @intCast(idx.tok_tool_call_open));
                if (state.leading_nl_rem > 0) {
                    evalCandidateSlice(spec, idx, state, idx.nl_only_toks, has_sp, words);
                }
            } else {
                var fb: [256]bool = [_]bool{false} ** 256;
                if (state.leading_nl_rem > 0) fb['\n'] = true;
                fb[LIT_TOOL_CALL_OPEN_BYTES[state.lit_pos]] = true;
                evalFirstByteSet(spec, idx, state, &fb, has_sp, words);
            }
        },
        .func_open_lit => {
            @memset(words, 0);
            evalCandidateSlice(spec, idx, state, idx.firstByteBucket(LIT_FUNC_OPEN[state.lit_pos]), has_sp, words);
        },
        .func_name => {
            @memset(words, 0);
            var fb: [256]bool = [_]bool{false} ** 256;
            for (spec.tools, 0..) |t, ti| {
                if (!state.cand_mask.has(ti)) continue;
                if (state.match_len == t.name.len) {
                    fb['>'] = true;
                } else if (state.match_len < t.name.len) {
                    fb[t.name[state.match_len]] = true;
                }
            }
            evalFirstByteSet(spec, idx, state, &fb, has_sp, words);
        },
        .func_name_gt_nl => {
            @memset(words, 0);
            evalCandidateSlice(spec, idx, state, idx.firstByteBucket(LIT_GT_NL[state.lit_pos]), has_sp, words);
        },
        .after_param => {
            @memset(words, 0);
            evalCandidateSlice(spec, idx, state, idx.firstByteBucket('<'), has_sp, words);
        },
        .after_param_lt => {
            @memset(words, 0);
            const tool = &spec.tools[state.cur_tool_idx];
            var fb: [256]bool = [_]bool{false} ** 256;
            if (!tool.all_params_mask.bitAndNot(state.emitted_params).isEmpty()) fb['p'] = true;
            if (state.emitted_params.containsAll(tool.required_mask)) fb['/'] = true;
            evalFirstByteSet(spec, idx, state, &fb, has_sp, words);
        },
        .param_open_lit => {
            @memset(words, 0);
            evalCandidateSlice(spec, idx, state, idx.firstByteBucket(LIT_PARAM_OPEN[state.lit_pos]), has_sp, words);
        },
        .param_name => {
            @memset(words, 0);
            const tool = &spec.tools[state.cur_tool_idx];
            var fb: [256]bool = [_]bool{false} ** 256;
            for (tool.params, 0..) |p, pi| {
                if (!state.cand_mask.has(pi)) continue;
                if (state.match_len == p.name.len) {
                    fb['>'] = true;
                } else if (state.match_len < p.name.len) {
                    fb[p.name[state.match_len]] = true;
                }
            }
            evalFirstByteSet(spec, idx, state, &fb, has_sp, words);
        },
        .param_name_gt_nl => {
            @memset(words, 0);
            evalCandidateSlice(spec, idx, state, idx.firstByteBucket(LIT_GT_NL[state.lit_pos]), has_sp, words);
        },
        .param_val => {
            const p = &spec.tools[state.cur_tool_idx].params[state.cur_param_idx];
            switch (p.param_type) {
                .string, .any => {
                    if (state.str_close_match == LIT_PARAM_CLOSE.len - 1) {
                        // Matched "\n</parameter>" — next token MUST start with '\n'
                        @memset(words, 0);
                        evalCandidateSlice(spec, idx, state, idx.firstByteBucket('\n'), has_sp, words);
                    } else {
                        // Tier 3 fast path: 31 KB memcpy of base_string_safe + boundary tokens!
                        @memcpy(words, idx.base_string_safe);
                        // Re-evaluate any first-byte buckets that could continue an active partial tag match
                        var recheck: [256]bool = [_]bool{false} ** 256;
                        if (state.str_close_match >= 2 and state.str_close_match < LIT_PARAM_CLOSE.len) {
                            recheck[LIT_PARAM_CLOSE[state.str_close_match]] = true;
                        }
                        if (state.forbid_param > 0 and state.forbid_param < FORBID_PARAM.len) {
                            recheck[FORBID_PARAM[state.forbid_param]] = true;
                        }
                        if (state.forbid_func > 0 and state.forbid_func < FORBID_FUNC.len) {
                            recheck[FORBID_FUNC[state.forbid_func]] = true;
                        }
                        if (state.forbid_tc > 0 and state.forbid_tc < FORBID_TC_CLOSE.len) {
                            recheck[FORBID_TC_CLOSE[state.forbid_tc]] = true;
                        }
                        if (state.forbid_tco > 0 and state.forbid_tco < FORBID_TC_OPEN.len) {
                            recheck[FORBID_TC_OPEN[state.forbid_tco]] = true;
                        }
                        for (0..256) |bi| {
                            if (!recheck[bi]) continue;
                            for (idx.firstByteBucket(@intCast(bi))) |tid| {
                                const w_idx = tid >> 5;
                                const bit = @as(u32, 1) << @as(u5, @intCast(tid & 31));
                                if (stepBytes(spec, state, idx.tokenBytes(tid), has_sp) != null) {
                                    words[w_idx] |= bit;
                                } else {
                                    words[w_idx] &= ~bit;
                                }
                            }
                        }
                        evalCandidateSlice(spec, idx, state, idx.xml_boundary_toks, has_sp, words);
                    }
                },
                .integer => {
                    @memset(words, 0);
                    var fb: [256]bool = [_]bool{false} ** 256;
                    switch (state.val_sub) {
                        0 => {
                            fb['-'] = true;
                            for ('0'..'9' + 1) |d| fb[d] = true;
                            if (p.nullable) fb['n'] = true;
                        },
                        1 => {
                            for ('0'..'9' + 1) |d| fb[d] = true;
                        },
                        2 => fb['\n'] = true,
                        3 => {
                            for ('0'..'9' + 1) |d| fb[d] = true;
                            fb['\n'] = true;
                        },
                        10 => fb['u'] = true,
                        11, 12 => fb['l'] = true,
                        else => {},
                    }
                    evalFirstByteSet(spec, idx, state, &fb, has_sp, words);
                },
                .number => {
                    @memset(words, 0);
                    var fb: [256]bool = [_]bool{false} ** 256;
                    switch (state.val_sub) {
                        0 => {
                            fb['-'] = true;
                            for ('0'..'9' + 1) |d| fb[d] = true;
                            if (p.nullable) fb['n'] = true;
                        },
                        1, 4, 7 => {
                            for ('0'..'9' + 1) |d| fb[d] = true;
                        },
                        2 => {
                            fb['.'] = true;
                            fb['e'] = true;
                            fb['E'] = true;
                            fb['\n'] = true;
                        },
                        3 => {
                            for ('0'..'9' + 1) |d| fb[d] = true;
                            fb['.'] = true;
                            fb['e'] = true;
                            fb['E'] = true;
                            fb['\n'] = true;
                        },
                        5 => {
                            for ('0'..'9' + 1) |d| fb[d] = true;
                            fb['e'] = true;
                            fb['E'] = true;
                            fb['\n'] = true;
                        },
                        6 => {
                            fb['+'] = true;
                            fb['-'] = true;
                            for ('0'..'9' + 1) |d| fb[d] = true;
                        },
                        8 => {
                            for ('0'..'9' + 1) |d| fb[d] = true;
                            fb['\n'] = true;
                        },
                        10 => fb['u'] = true,
                        11, 12 => fb['l'] = true,
                        13 => fb['\n'] = true,
                        else => {},
                    }
                    evalFirstByteSet(spec, idx, state, &fb, has_sp, words);
                },
                .boolean => {
                    @memset(words, 0);
                    var fb: [256]bool = [_]bool{false} ** 256;
                    switch (state.val_sub) {
                        0 => {
                            fb['t'] = true;
                            fb['f'] = true;
                            if (p.nullable) fb['n'] = true;
                        },
                        1 => fb['r'] = true,
                        2, 10 => fb['u'] = true,
                        3, 8 => fb['e'] = true,
                        4 => fb['\n'] = true,
                        5 => fb['a'] = true,
                        6, 11, 12 => fb['l'] = true,
                        7 => fb['s'] = true,
                        else => {},
                    }
                    evalFirstByteSet(spec, idx, state, &fb, has_sp, words);
                },
                .null_type => {
                    @memset(words, 0);
                    var fb: [256]bool = [_]bool{false} ** 256;
                    switch (state.val_sub) {
                        0 => fb['n'] = true,
                        1 => fb['u'] = true,
                        2, 3 => fb['l'] = true,
                        4 => fb['\n'] = true,
                        else => {},
                    }
                    evalFirstByteSet(spec, idx, state, &fb, has_sp, words);
                },
                .enum_val => {
                    @memset(words, 0);
                    var fb: [256]bool = [_]bool{false} ** 256;
                    for (p.enum_literals, 0..) |lit, ei| {
                        if (!state.cand_mask.has(ei)) continue;
                        if (state.match_len == lit.len) {
                            fb['\n'] = true;
                        } else if (state.match_len < lit.len) {
                            fb[lit[state.match_len]] = true;
                        }
                    }
                    evalFirstByteSet(spec, idx, state, &fb, has_sp, words);
                },
                .object, .array => {
                    fillJsonParamMask(spec, idx, state, p.nullable, has_sp, words);
                },
            }
        },
        .closing_param => {
            @memset(words, 0);
            evalCandidateSlice(spec, idx, state, idx.firstByteBucket(LIT_PARAM_CLOSE[state.lit_pos]), has_sp, words);
        },
        .func_close_lit => {
            @memset(words, 0);
            evalCandidateSlice(spec, idx, state, idx.firstByteBucket(LIT_FUNC_CLOSE[state.lit_pos]), has_sp, words);
        },
        .expect_tool_call_close => {
            @memset(words, 0);
            if (has_sp) {
                setMaskBit(words, @intCast(idx.tok_tool_call_close));
            } else {
                evalCandidateSlice(spec, idx, state, idx.firstByteBucket(LIT_TOOL_CALL_CLOSE_BYTES[state.lit_pos]), has_sp, words);
            }
        },
        .after_tool_call => {
            @memcpy(words, idx.eos_mask);
            if (spec.parallel_tool_calls) {
                if (has_sp) {
                    setMaskBit(words, @intCast(idx.tok_tool_call_open));
                    evalCandidateSlice(spec, idx, state, idx.nl_only_toks, has_sp, words);
                } else {
                    var fb: [256]bool = [_]bool{false} ** 256;
                    fb['\n'] = true;
                    fb[LIT_TOOL_CALL_OPEN_BYTES[0]] = true;
                    evalFirstByteSet(spec, idx, state, &fb, has_sp, words);
                }
            }
        },
    }

    return countMaskBits(words);
}

// -----------------------------------------------------------------------------
// Per-Request Tool Grammar Controller (Engine Seam)
// -----------------------------------------------------------------------------

pub const SlotMaskDecision = struct {
    extra_flags: i32 = 0,
    ban_tok_id: i32 = -1,
    needs_grammar_bitmap: bool = false,
    slot_max_k: i32 = 0, // 0 => full batch K, -1 => force dk=0 constrained 1-tok step
};

pub const ToolGrammarState = struct {
    spec: ToolSchemaSet,
    fsm: FsmState = .{},
    active: bool = false,
    finished: bool = false,
    deadlocked: bool = false,

    pub fn init(spec: ToolSchemaSet, start_active: bool) ToolGrammarState {
        const init_kind: FsmKind = if (spec.auto_subset) .free_or_tool_call else .expect_tool_call_open;
        return .{
            .spec = spec,
            .fsm = .{ .kind = init_kind, .leading_nl_rem = 0 },
            .active = start_active,
            .finished = false,
            .deadlocked = false,
        };
    }

    pub fn deinit(self: *ToolGrammarState) void {
        self.spec.deinit();
    }

    /// Activates XML grammar strictly upon `commitThinkClose` (never on raw `</think>`
    /// before `\n\n` lookahead resolves!). Pass `leading_nl_rem = 0` when `\n\n` was
    /// already consumed by lookahead, or `2` if ThinkGuard lookahead was disabled.
    pub fn activate(self: *ToolGrammarState, leading_nl_rem: u8) void {
        if (self.active or self.finished or self.deadlocked) return;
        self.fsm = .{
            .kind = if (self.spec.auto_subset) .free_or_tool_call else .expect_tool_call_open,
            .leading_nl_rem = if (self.spec.auto_subset) 0 else leading_nl_rem,
        };
        self.active = true;
    }

    pub inline fn isActive(self: *const ToolGrammarState) bool {
        return self.active and !self.finished and !self.deadlocked;
    }

    /// Fills `out_words[0..idx.bitmap_words]` with the exact allowed-token bitmap.
    /// Defensive deadlock safeguard: if 0 bits are allowed, logs a warning, disables
    /// grammar for this request, and returns 0 so the engine falls back cleanly to
    /// unconstrained decoding instead of producing NaN/garbage.
    pub fn fillBitmask(self: *ToolGrammarState, idx: *const VocabGrammarIndex, out_words: []u32) usize {
        if (!self.isActive()) return 0;
        const allowed = fillStateBitmask(&self.spec, idx, self.fsm, out_words);
        if (allowed == 0) {
            std.log.warn(
                "[TOOL-GRAMMAR] Deadlock safeguard triggered (0 allowed tokens in state={s}, tool={d}, param={d}); falling back to unconstrained",
                .{ @tagName(self.fsm.kind), self.fsm.cur_tool_idx, self.fsm.cur_param_idx },
            );
            self.deadlocked = true;
            self.active = false;
        }
        return allowed;
    }

    /// Advances the FSM on an emitted token. Returns true if valid (or inactive),
    /// false if an unexpected token triggered fallback to unconstrained.
    pub fn advanceToken(self: *ToolGrammarState, idx: *const VocabGrammarIndex, tok_id: i32) bool {
        if (!self.isActive()) return true;
        switch (stepToken(&self.spec, idx, self.fsm, tok_id)) {
            .next => |ns| {
                self.fsm = ns;
                return true;
            },
            .finished => {
                self.finished = true;
                self.active = false;
                return true;
            },
            .invalid => {
                std.log.warn(
                    "[TOOL-GRAMMAR] Unexpected token {d} in state={s}; falling back to unconstrained",
                    .{ tok_id, @tagName(self.fsm.kind) },
                );
                self.deadlocked = true;
                self.active = false;
                return false;
            },
        }
    }

    /// Applies `ban_in_think` and/or active grammar bitmap directly to host `logits[]`
    /// (used for prefill token 0 and CPU/repetition-penalty fallback paths).
    pub fn applyHostLogitsMask(
        self: *ToolGrammarState,
        idx: *const VocabGrammarIndex,
        logits: []f32,
        scratch_words: []u32,
    ) void {
        if (!self.isActive()) return;
        const allowed = self.fillBitmask(idx, scratch_words);
        if (allowed == 0) return;
        const v_len = logits.len;
        for (0..v_len) |vi| {
            if (!getMaskBit(scratch_words, vi)) {
                logits[vi] = -1.0e30;
            }
        }
    }
};

/// Pure policy helper computing per-slot `SlotSpecParams` extensions for a request:
/// - While `in_thinking == true`:
///     * NEVER activates full grammar bitmask (`needs_grammar_bitmap = false`).
///     * Sets `MASK_BIT_BAN_IN_THINK` (`1 << 4`) + `ban_tok_id = ban_in_think_tok` (248058).
///     * Keeps `slot_max_k = 0` (full K=7 speculative speed!), EXCEPT during the 1-token
///       `pending_think_close` lookahead when a grammar is pending (`has_pending_grammar`),
///       where `slot_max_k = -1` ensures the exact `\n\n` lookahead token commits before
///       any unconstrained output token can slip through!
/// - Once `!in_thinking` (strictly after `commitThinkClose`, or from token 0 when thinking
///   is disabled):
///     * If `grammar_active`: sets `MASK_BIT_GRAMMAR_BITMAP` (`1 << 5`), `needs_grammar_bitmap = true`,
///       and `slot_max_k = 0` when `has_draft_cb` (Option A1 post-draft FSM validation), else `-1`
///       (1-token constrained verify while unconstrained slots keep full K=7).
pub fn computeSlotToolMaskDecisionV2(
    in_thinking: bool,
    pending_think_close: bool,
    ban_in_think_tok: i32,
    ban_tool_call_always: bool,
    has_grammar: bool,
    grammar_active: bool,
    has_draft_cb: bool,
) SlotMaskDecision {
    if (in_thinking) {
        var d = SlotMaskDecision{};
        if (ban_in_think_tok >= 0) {
            d.extra_flags |= MASK_BIT_BAN_IN_THINK;
            d.ban_tok_id = ban_in_think_tok;
        }
        // Only drop to 1-token AR during the 1-2 token `</think>` -> `\n\n` lookahead
        // when a forced XML tool grammar is waiting to activate on `commitThinkClose`.
        if (pending_think_close and has_grammar) {
            d.slot_max_k = -1;
        }
        return d;
    }
    if (ban_tool_call_always and ban_in_think_tok >= 0) {
        return .{
            .extra_flags = MASK_BIT_BAN_IN_THINK,
            .ban_tok_id = ban_in_think_tok,
            .needs_grammar_bitmap = false,
            .slot_max_k = 0,
        };
    }
    if (grammar_active) {
        return .{
            .extra_flags = MASK_BIT_GRAMMAR_BITMAP,
            .ban_tok_id = -1,
            .needs_grammar_bitmap = true,
            .slot_max_k = if (has_draft_cb) 0 else -1,
        };
    }
    return .{};
}

pub fn computeSlotToolMaskDecisionEx(
    in_thinking: bool,
    pending_think_close: bool,
    ban_in_think_tok: i32,
    has_grammar: bool,
    grammar_active: bool,
    has_draft_cb: bool,
) SlotMaskDecision {
    return computeSlotToolMaskDecisionV2(
        in_thinking,
        pending_think_close,
        ban_in_think_tok,
        false,
        has_grammar,
        grammar_active,
        has_draft_cb,
    );
}

pub fn computeSlotToolMaskDecision(
    in_thinking: bool,
    pending_think_close: bool,
    ban_in_think_tok: i32,
    has_grammar: bool,
    grammar_active: bool,
) SlotMaskDecision {
    return computeSlotToolMaskDecisionEx(
        in_thinking,
        pending_think_close,
        ban_in_think_tok,
        has_grammar,
        grammar_active,
        false,
    );
}

/// Validates speculative draft token prefixes per slot against each slot's FSM
/// (using a value copy so `ToolGrammarState.fsm` is NEVER mutated) and writes
/// contiguous per-row allowed-token bitmasks into `out_host_bitmaps`.
///
/// For each slot `b` in `0..B-1`:
/// - Inactive (`in_gram_active[b] == 0`): sets `out_row_base[b] = -1`, preserves `in_out_slot_k[b]`.
/// - Active: emits row 0 for `g.fsm`, then walks `j = 0..kb-1` with `drafts[b * DRAFT_STRIDE + j]`:
///   * `.next(ns)`: fills row `j + 1`; if `allowed == 0` (deadlock guard), truncates `kb_eff = j`
///     (dropping `draft[j]` so rows `0..j` all stay valid) and stops.
///   * `.finished`: copies row `j` -> row `j + 1` (keeps EOS terminal row valid), sets `kb_eff = j + 1`, stops.
///   * `.invalid`: truncates `kb_eff = j` (rows `0..j` remain valid) and stops.
///
/// Returns total rows written across all active grammar slots, or `error.BufferTooSmall`.
pub fn validateAndFillDraftBitmasks(
    idx: *const VocabGrammarIndex,
    B: usize,
    opt_grammars: []const ?*const ToolGrammarState,
    drafts: []const i32,
    in_out_slot_k: []i32,
    in_gram_active: []const i32,
    out_row_base: []i32,
    out_host_bitmaps: []u32,
) error{BufferTooSmall}!usize {
    const words = idx.bitmap_words;
    if (words == 0) return error.BufferTooSmall;
    if (opt_grammars.len < B or in_out_slot_k.len < B or
        in_gram_active.len < B or out_row_base.len < B or
        B > drafts.len / DRAFT_STRIDE)
    {
        return error.BufferTooSmall;
    }
    const max_rows = out_host_bitmaps.len / words;
    var cursor: usize = 0;

    for (0..B) |b| {
        if (in_gram_active[b] == 0) {
            out_row_base[b] = -1;
            continue;
        }
        const g = opt_grammars[b] orelse {
            out_row_base[b] = -1;
            in_out_slot_k[b] = 0;
            continue;
        };
        if (!g.isActive()) {
            out_row_base[b] = -1;
            in_out_slot_k[b] = 0;
            continue;
        }
        if (cursor >= max_rows) return error.BufferTooSmall;

        const row0 = out_host_bitmaps[cursor * words .. (cursor + 1) * words];
        const allowed0 = fillStateBitmask(&g.spec, idx, g.fsm, row0);
        if (allowed0 == 0) {
            out_row_base[b] = -1;
            in_out_slot_k[b] = 0;
            continue;
        }

        const raw_kb: usize = @intCast(@max(@as(i32, 0), in_out_slot_k[b]));
        const rem_after_row0 = max_rows - cursor - 1;
        const kb_cap = @min(raw_kb, @min(MAX_GRAM_K, rem_after_row0));

        const slot_base = cursor;
        var sim_fsm = g.fsm; // value copy; never mutates g.fsm
        var kb_eff: usize = 0;

        for (0..kb_cap) |j| {
            const tok = drafts[b * DRAFT_STRIDE + j];
            switch (stepToken(&g.spec, idx, sim_fsm, tok)) {
                .next => |ns| {
                    const next_row = out_host_bitmaps[(slot_base + j + 1) * words .. (slot_base + j + 2) * words];
                    const allowed = fillStateBitmask(&g.spec, idx, ns, next_row);
                    if (allowed == 0) {
                        // Zero-allowed-bits deadlock guard: drop draft[j], keep rows 0..j valid.
                        kb_eff = j;
                        break;
                    }
                    sim_fsm = ns;
                    kb_eff = j + 1;
                },
                .finished => {
                    const prev_row = out_host_bitmaps[(slot_base + j) * words .. (slot_base + j + 1) * words];
                    const next_row = out_host_bitmaps[(slot_base + j + 1) * words .. (slot_base + j + 2) * words];
                    @memcpy(next_row, prev_row);
                    kb_eff = j + 1;
                    break;
                },
                .invalid => {
                    kb_eff = j;
                    break;
                },
            }
        }

        out_row_base[b] = @intCast(slot_base);
        in_out_slot_k[b] = @intCast(kb_eff);
        cursor += kb_eff + 1;
    }

    return cursor;
}

// =============================================================================
// Hyper-Grammar: XML Tool-Call Forced-Run Unroller & M<=64 Prefix Splice
// =============================================================================

pub const HYPER_GRAMMAR_DEFAULT_MAX_RUN: usize = 32;
pub const HYPER_GRAMMAR_MAX_M: usize = 64;

/// Extracts the single set token ID from a vocab bitmask when `allowed == 1`.
pub fn findUniqueMaskToken(words: []const u32, vocab_size: usize) ?i32 {
    var found: ?usize = null;
    for (words, 0..) |w, wi| {
        if (w == 0) continue;
        if ((w & (w - 1)) != 0) return null;
        if (found != null) return null;
        const tok_idx = (wi << 5) + @as(usize, @ctz(w));
        if (tok_idx >= vocab_size) return null;
        found = tok_idx;
    }
    const tid = found orelse return null;
    if (tid > std.math.maxInt(i32)) return null;
    return @intCast(tid);
}

/// Maximal deterministic forced-token run extracted from Qwen4 XML `ToolGrammarState`
/// (`allowed == 1` at every step; strictly `0.000000 KL` exact).
pub const XmlForcedRun = struct {
    tokens: [HYPER_GRAMMAR_MAX_M - 1]i32 = [_]i32{0} ** (HYPER_GRAMMAR_MAX_M - 1),
    len: usize = 0,
    end_fsm: FsmState = .{},
    is_terminal: bool = false,
    truncated_at_cap: bool = false,
    next_allowed: usize = 0,

    pub fn slice(self: *const XmlForcedRun) []const i32 {
        return self.tokens[0..self.len];
    }
};

/// Unrolls deterministic forced tokens (`allowed == 1`) from `start_fsm` without
/// mutating caller state. Stops immediately when `allowed != 1` (0-KL exact).
pub fn unrollForcedRunXml(
    spec: *const ToolSchemaSet,
    idx: *const VocabGrammarIndex,
    start_fsm: FsmState,
    max_run: usize,
    scratch_words: []u32,
) XmlForcedRun {
    var out = XmlForcedRun{ .end_fsm = start_fsm };
    if (idx.bitmap_words == 0 or scratch_words.len < idx.bitmap_words) return out;
    const cap = @min(max_run, HYPER_GRAMMAR_MAX_M - 1);
    const words = scratch_words[0..idx.bitmap_words];

    var sim = start_fsm;
    while (true) {
        const allowed = fillStateBitmask(spec, idx, sim, words);
        if (allowed != 1) {
            out.next_allowed = allowed;
            break;
        }
        if (out.len >= cap) {
            out.truncated_at_cap = true;
            out.next_allowed = 1;
            break;
        }
        const forced_tok = findUniqueMaskToken(words, idx.tok_count) orelse {
            out.next_allowed = allowed;
            break;
        };
        out.tokens[out.len] = forced_tok;
        out.len += 1;

        switch (stepToken(spec, idx, sim, forced_tok)) {
            .next => |ns| sim = ns,
            .finished => {
                out.is_terminal = true;
                out.next_allowed = 0;
                break;
            },
            .invalid => {
                out.next_allowed = 0;
                break;
            },
        }
    }

    out.end_fsm = sim;
    return out;
}

/// Planned `M <= 64` verify batch for Qwen4 XML tool calls carrying a deterministic
/// forced prefix with `lm_head` skip markers plus grammar-validated drafts.
pub const XmlForcedSpliceBatch = struct {
    verify_tokens: [HYPER_GRAMMAR_MAX_M]i32 = [_]i32{0} ** HYPER_GRAMMAR_MAX_M,
    skip_lm_head: [HYPER_GRAMMAR_MAX_M]bool = [_]bool{false} ** HYPER_GRAMMAR_MAX_M,
    is_forced_token: [HYPER_GRAMMAR_MAX_M]bool = [_]bool{false} ** HYPER_GRAMMAR_MAX_M,
    total_m: usize = 0,
    forced_len: usize = 0,
    draft_len: usize = 0,
    lm_head_start_row: usize = 0,
    lm_head_rows: usize = 0,
    is_terminal_forced: bool = false,
    post_forced_fsm: FsmState = .{},
    end_fsm: FsmState = .{},

    pub fn tokensSlice(self: *const XmlForcedSpliceBatch) []const i32 {
        return self.verify_tokens[0..self.total_m];
    }
};

/// Splices a maximal deterministic XML tool-call forced run `[v*_0 .. v*_{r-1}]`
/// between `anchor_tok` and validated speculative `drafts` (up to `M <= 64`),
/// marking rows `0 .. r-1` for `lm_head` skip.
pub fn spliceForcedRunPrefixXml(
    spec: *const ToolSchemaSet,
    idx: *const VocabGrammarIndex,
    anchor_tok: i32,
    start_fsm: FsmState,
    drafts: []const i32,
    max_run: usize,
    max_batch_m: usize,
    scratch_words: []u32,
) XmlForcedSpliceBatch {
    const m_cap = @min(@max(max_batch_m, 1), HYPER_GRAMMAR_MAX_M);
    const forced = unrollForcedRunXml(spec, idx, start_fsm, @min(max_run, m_cap - 1), scratch_words);

    var out = XmlForcedSpliceBatch{
        .is_terminal_forced = forced.is_terminal,
        .post_forced_fsm = forced.end_fsm,
        .end_fsm = forced.end_fsm,
    };
    out.verify_tokens[0] = anchor_tok;
    for (0..forced.len) |i| {
        out.verify_tokens[i + 1] = forced.tokens[i];
        out.is_forced_token[i + 1] = true;
        out.skip_lm_head[i] = true;
    }

    var total: usize = 1 + forced.len;
    var sim = forced.end_fsm;
    var draft_take: usize = 0;

    if (!forced.is_terminal) {
        for (drafts) |dtok| {
            if (total >= m_cap) break;
            switch (stepToken(spec, idx, sim, dtok)) {
                .next => |ns| {
                    out.verify_tokens[total] = dtok;
                    out.is_forced_token[total] = false;
                    out.skip_lm_head[total] = false;
                    sim = ns;
                    total += 1;
                    draft_take += 1;
                },
                .finished => {
                    out.verify_tokens[total] = dtok;
                    out.is_forced_token[total] = false;
                    out.skip_lm_head[total] = false;
                    total += 1;
                    draft_take += 1;
                    break;
                },
                .invalid => break,
            }
        }
    }

    out.total_m = total;
    out.forced_len = forced.len;
    out.draft_len = draft_take;
    out.lm_head_start_row = forced.len;
    out.lm_head_rows = total - forced.len;
    out.end_fsm = sim;
    return out;
}

// =============================================================================
// Comprehensive Unit Tests
// =============================================================================

fn buildSyntheticTestTokenizer(allocator: std.mem.Allocator) !tok_mod.Tokenizer {
    // Build a realistic ByteLevel BPE mini-tokenizer with:
    //  - All printable ASCII single-byte tokens + '\n', '\t', '\r', ' '
    //  - Realistic multi-byte BPE merged tokens crossing XML & JSON boundaries:
    //    ">\n", "</parameter>\n", "</function>\n", "<parameter=", "<function=",
    //    "\n<function=", "\n</parameter>\n", "\n\n", "get_", "_weather", "true\n",
    //    "42\n", "42\n</", "{\"", "\": ", "\",\n", "\"}\n", " \"", " true",
    //    ".\n", ")\n", "</", "<tool_call>fake", "</parameter>bad"
    //  - Exact Qwen4 special/added token IDs (248044, 248045, 248046, 248058, 248059, 248068, 248069)!
    var jbuf = std.ArrayList(u8).init(allocator);
    defer jbuf.deinit();
    const w = jbuf.writer();

    try w.writeAll("{\"model\":{\"vocab\":{");
    var first = true;
    var next_id: usize = 0;

    // Helper to write a ByteLevel-encoded vocab entry
    const writePiece = struct {
        fn put(writer: anytype, is_first: *bool, id: *usize, raw: []const u8) !void {
            if (!is_first.*) try writer.writeByte(',');
            is_first.* = false;
            var encoded = std.ArrayList(u8).init(std.testing.allocator);
            defer encoded.deinit();
            for (raw) |b| {
                // GPT-2 ByteLevel mapping for ASCII bytes:
                // 33..126 -> direct; 0..32 -> codepoint 256 + b (for 0..32: ' '=32 -> U+0120 'Ġ', '\n'=10 -> U+010A 'Ċ', '\t'=9 -> U+0109, '\r'=13 -> U+010D)
                const cp: u21 = if (b >= 33 and b <= 126) @intCast(b) else @as(u21, 256) + @as(u21, b);
                var ubuf: [4]u8 = undefined;
                const n = std.unicode.utf8Encode(cp, &ubuf) catch unreachable;
                try encoded.appendSlice(ubuf[0..n]);
            }
            try std.json.stringify(encoded.items, .{}, writer);
            try writer.print(":{d}", .{id.*});
            id.* += 1;
        }
    }.put;

    // 1. Single ASCII bytes: '\t', '\n', '\r', ' '..'~'
    try writePiece(w, &first, &next_id, "\t");
    try writePiece(w, &first, &next_id, "\n");
    try writePiece(w, &first, &next_id, "\r");
    for (32..127) |b| {
        const ch = [_]u8{@intCast(b)};
        try writePiece(w, &first, &next_id, &ch);
    }

    // 2. Multi-byte BPE merged tokens (including tricky boundary-spanning merges!)
    const merged = [_][]const u8{
        "\n\n",
        "\n<function=",
        "<function=",
        ">\n",
        ">\n<parameter=",
        ">\n</function>\n",
        "<parameter=",
        "\n</parameter>\n",
        "</parameter>\n",
        "</parameter>",
        "</function>\n",
        "</function>",
        "</",
        "<p",
        "get_",
        "get_weather",
        "search_docs",
        "no_args",
        "city",
        "limit",
        "score",
        "verbose",
        "unit",
        "celsius",
        "fahrenheit",
        "meta",
        "tags",
        "nothing",
        "Paris",
        "San Francisco",
        "hello",
        " world",
        ".\n",
        ")\n",
        "42",
        "42\n",
        "42\n</",
        "-3.14",
        "1.5e-2",
        "true",
        "false",
        "null",
        "true\n",
        " true",
        " false",
        " null",
        " \"",
        "{\"",
        "\":",
        "\": ",
        "\", ",
        "\",\n",
        "\"}\n",
        "}\n",
        "]\n",
        "  ",
        "\n  ",
        "\\n",
        "\\u00",
        "\\\"",
        "\"foo\"",
        "\"bar\"",
        "bar\"",
        ">bad",
        "\n</parameter>",
        "1e+5\n",
        "-0\n",
        "\"}\n\n",
        "parameter>\n",
        "function>\n",
        "bad</parameter>x",
        "bad</function>x",
        "bad</tool_call>x",
        "bad<tool_call>x",
        " the",
        " for",
        " not",
        "read",
        "read_file",
    };
    for (merged) |m| {
        try writePiece(w, &first, &next_id, m);
    }

    try w.writeAll("},\"merges\":[]},\"added_tokens\":[");
    try w.writeAll("{\"id\":248044,\"content\":\"<|endoftext|>\",\"special\":true},");
    try w.writeAll("{\"id\":248045,\"content\":\"<|im_start|>\",\"special\":true},");
    try w.writeAll("{\"id\":248046,\"content\":\"<|im_end|>\",\"special\":true},");
    try w.writeAll("{\"id\":248058,\"content\":\"<tool_call>\",\"special\":false},");
    try w.writeAll("{\"id\":248059,\"content\":\"</tool_call>\",\"special\":false},");
    try w.writeAll("{\"id\":248068,\"content\":\"<think>\",\"special\":false},");
    try w.writeAll("{\"id\":248069,\"content\":\"</think>\",\"special\":false}");
    try w.writeAll("]}");

    return tok_mod.Tokenizer.loadFromSlice(allocator, jbuf.items);
}

fn findTokenByRaw(idx: *const VocabGrammarIndex, target: []const u8) i32 {
    if (std.mem.eql(u8, target, "<tool_call>")) return idx.tok_tool_call_open;
    if (std.mem.eql(u8, target, "</tool_call>")) return idx.tok_tool_call_close;
    if (std.mem.eql(u8, target, "<|im_end|>")) return DEFAULT_TOK_IM_END;
    if (std.mem.eql(u8, target, "<|endoftext|>")) return DEFAULT_TOK_EOS_EOT;
    for (0..idx.tok_count) |tid| {
        if (!idx.tok_is_text[tid]) continue;
        if (std.mem.eql(u8, idx.tokenBytes(tid), target)) return @intCast(tid);
    }
    @panic("synthetic test token not found");
}

fn buildBruteForceOracleMask(
    spec: *const ToolSchemaSet,
    idx: *const VocabGrammarIndex,
    state: FsmState,
    out_words: []u32,
) usize {
    @memset(out_words[0..idx.bitmap_words], 0);
    var cnt: usize = 0;
    for (0..idx.vocab_size) |tid| {
        if (stepToken(spec, idx, state, @intCast(tid)) != .invalid) {
            setMaskBit(out_words, tid);
            cnt += 1;
        }
    }
    return cnt;
}

fn expectFastMaskMatchesOracle(
    grammar: *ToolGrammarState,
    idx: *const VocabGrammarIndex,
    fast_buf: []u32,
    oracle_buf: []u32,
) !usize {
    const fast_cnt = grammar.fillBitmask(idx, fast_buf);
    const oracle_cnt = buildBruteForceOracleMask(&grammar.spec, idx, grammar.fsm, oracle_buf);
    try std.testing.expectEqual(oracle_cnt, fast_cnt);
    try std.testing.expectEqualSlices(u32, oracle_buf[0..idx.bitmap_words], fast_buf[0..idx.bitmap_words]);
    return fast_cnt;
}

test "parseToolChoice handles none, auto, required, named, and rejects invalid/unknown" {
    const alloc = std.testing.allocator;
    const tools_json =
        \\[
        \\  {"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},
        \\  {"type":"function","function":{"name":"search_docs","parameters":{"type":"object","properties":{"query":{"type":"string"}}}}}
        \\]
    ;
    var pt = try std.json.parseFromSlice(std.json.Value, alloc, tools_json, .{});
    defer pt.deinit();
    const tools = pt.value.array.items;

    // Omitted -> auto with tools, none without tools
    try std.testing.expectEqual(ToolChoice.auto, try parseToolChoice(null, tools));
    try std.testing.expectEqual(ToolChoice.none, try parseToolChoice(null, null));

    // String modes
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "\"none\"", .{});
        defer p.deinit();
        try std.testing.expectEqual(ToolChoice.none, try parseToolChoice(p.value, tools));
    }
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "\"auto\"", .{});
        defer p.deinit();
        try std.testing.expectEqual(ToolChoice.auto, try parseToolChoice(p.value, tools));
    }
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "\"required\"", .{});
        defer p.deinit();
        try std.testing.expectEqual(ToolChoice.required, try parseToolChoice(p.value, tools));
        try std.testing.expectError(error.ToolChoiceRequiresTools, parseToolChoice(p.value, null));
    }
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "\"bogus\"", .{});
        defer p.deinit();
        try std.testing.expectError(error.InvalidToolChoice, parseToolChoice(p.value, tools));
    }

    // Named function (valid + unknown -> error)
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}", .{});
        defer p.deinit();
        const tc = try parseToolChoice(p.value, tools);
        switch (tc) {
            .named => |n| try std.testing.expectEqualStrings("get_weather", n),
            else => return error.UnexpectedToolChoice,
        }
        try std.testing.expect(tc.requiresGrammar());
        try std.testing.expect(tc.wantsBanInThink(true));
    }
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "{\"type\":\"function\",\"function\":{\"name\":\"nonexistent\"}}", .{});
        defer p.deinit();
        try std.testing.expectError(error.UnknownToolChoiceFunction, parseToolChoice(p.value, tools));
    }
    try std.testing.expect(!@as(ToolChoice, .none).wantsBanInThink(true));
    try std.testing.expect(@as(ToolChoice, .auto).wantsBanInThink(true));
    try std.testing.expect(!@as(ToolChoice, .auto).requiresGrammar());
    try std.testing.expect(@as(ToolChoice, .required).requiresGrammar());
}

test "ban_in_think active inside <think> and XML grammar activates strictly after commitThinkClose" {
    // 1. Inside <think>, before </think>: ban_in_think=248058, NO grammar bitmap, full K=7 (slot_max_k=0)
    const d1 = computeSlotToolMaskDecision(true, false, DEFAULT_TOK_TOOL_CALL_OPEN, true, false);
    try std.testing.expectEqual(MASK_BIT_BAN_IN_THINK, d1.extra_flags);
    try std.testing.expectEqual(DEFAULT_TOK_TOOL_CALL_OPEN, d1.ban_tok_id);
    try std.testing.expect(!d1.needs_grammar_bitmap);
    try std.testing.expectEqual(@as(i32, 0), d1.slot_max_k);

    // 2. Raw </think> seen (pending_think_close == true) BEFORE `\n\n` lookahead resolves:
    //    STILL in_thinking, NO grammar bitmap yet, drop to slot_max_k=-1 for the 1-tok lookahead!
    const d2 = computeSlotToolMaskDecision(true, true, DEFAULT_TOK_TOOL_CALL_OPEN, true, false);
    try std.testing.expectEqual(MASK_BIT_BAN_IN_THINK, d2.extra_flags);
    try std.testing.expect(!d2.needs_grammar_bitmap);
    try std.testing.expectEqual(@as(i32, -1), d2.slot_max_k);

    // 3. Strictly AFTER commitThinkClose fires (in_thinking=false, grammar_active=true):
    //    Grammar bitmap ON (bit 5), ban_in_think OFF, slot_max_k=-1 (1-tok constrained AR)!
    const d3 = computeSlotToolMaskDecision(false, false, DEFAULT_TOK_TOOL_CALL_OPEN, true, true);
    try std.testing.expectEqual(MASK_BIT_GRAMMAR_BITMAP, d3.extra_flags);
    try std.testing.expectEqual(@as(i32, -1), d3.ban_tok_id);
    try std.testing.expect(d3.needs_grammar_bitmap);
    try std.testing.expectEqual(@as(i32, -1), d3.slot_max_k);

    // 4. tool_choice == auto while thinking: ban_in_think active, slot_max_k stays 0 even on lookahead
    const d4 = computeSlotToolMaskDecision(true, true, DEFAULT_TOK_TOOL_CALL_OPEN, false, false);
    try std.testing.expectEqual(MASK_BIT_BAN_IN_THINK, d4.extra_flags);
    try std.testing.expectEqual(@as(i32, 0), d4.slot_max_k);

    // 5. Option A1: has_draft_cb=true unlocks slot_max_k=0 once grammar_active,
    //    while still forcing slot_max_k=-1 during pending_think_close lookahead!
    const d5 = computeSlotToolMaskDecisionEx(false, false, DEFAULT_TOK_TOOL_CALL_OPEN, true, true, true);
    try std.testing.expectEqual(MASK_BIT_GRAMMAR_BITMAP, d5.extra_flags);
    try std.testing.expectEqual(@as(i32, -1), d5.ban_tok_id);
    try std.testing.expect(d5.needs_grammar_bitmap);
    try std.testing.expectEqual(@as(i32, 0), d5.slot_max_k);

    const d6 = computeSlotToolMaskDecisionEx(true, true, DEFAULT_TOK_TOOL_CALL_OPEN, true, false, true);
    try std.testing.expectEqual(MASK_BIT_BAN_IN_THINK, d6.extra_flags);
    try std.testing.expect(!d6.needs_grammar_bitmap);
    try std.testing.expectEqual(@as(i32, -1), d6.slot_max_k);
}

test "Full XML Tool Grammar FSM + exact bit-for-bit oracle parity across all 7 schema types & BPE boundary merges" {
    const alloc = std.testing.allocator;
    var tok = try buildSyntheticTestTokenizer(alloc);
    defer tok.deinit();

    // Full Qwen4 vocab size 248,320 -> exact 7,760 bitmap words!
    var vidx = try VocabGrammarIndex.init(alloc, &tok, 248320);
    defer vidx.deinit();
    try std.testing.expectEqual(@as(usize, 248320), vidx.vocab_size);
    try std.testing.expectEqual(@as(usize, 7760), vidx.bitmap_words);
    try std.testing.expectEqual(@as(i32, 248058), vidx.tok_tool_call_open);
    try std.testing.expectEqual(@as(i32, 248059), vidx.tok_tool_call_close);

    const tools_json =
        \\[
        \\  {
        \\    "type": "function",
        \\    "function": {
        \\      "name": "get_weather",
        \\      "parameters": {
        \\        "type": "object",
        \\        "properties": {
        \\          "city": {"type": "string"},
        \\          "limit": {"type": "integer"},
        \\          "score": {"type": "number"},
        \\          "verbose": {"type": "boolean"},
        \\          "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        \\          "meta": {"type": "object"},
        \\          "tags": {"type": "array"},
        \\          "nothing": {"type": "null"}
        \\        },
        \\        "required": ["city", "limit", "unit"]
        \\      }
        \\    }
        \\  },
        \\  {
        \\    "type": "function",
        \\    "function": {
        \\      "name": "no_args",
        \\      "parameters": {"type": "object", "properties": {}}
        \\    }
        \\  }
        \\]
    ;
    var pt = try std.json.parseFromSlice(std.json.Value, alloc, tools_json, .{});
    defer pt.deinit();

    const spec = try ToolSchemaSet.fromJsonTools(alloc, pt.value.array.items, .required, true, null);
    var grammar = ToolGrammarState.init(spec, false);
    defer grammar.deinit();

    // Before commitThinkClose -> grammar MUST be inactive
    try std.testing.expect(!grammar.isActive());
    grammar.activate(0);
    try std.testing.expect(grammar.isActive());

    const fast_buf = try alloc.alloc(u32, vidx.bitmap_words);
    defer alloc.free(fast_buf);
    const oracle_buf = try alloc.alloc(u32, vidx.bitmap_words);
    defer alloc.free(oracle_buf);

    // Step through a FULL multi-param tool call covering ALL 7 JSON Schema types +
    // multi-byte BPE merged tokens (e.g. ">\n<parameter=", "42\n</", "true\n", "\"}\n", "]\n")
    // PLUS a second parallel tool call (`no_args`) and EOS!
    const token_seq = [_][]const u8{
        "<tool_call>",
        "\n<function=",
        "get_weather",
        ">\n<parameter=", // BPE merge across function close + next parameter open!
        "city",
        ">\n",
        "San Francisco",
        ".\n", // multiline string line 1
        "hello",
        "\n</parameter>\n",
        "<parameter=",
        "limit",
        ">\n",
        "42\n</", // BPE merge across int value + start of </parameter>
        "parameter>\n",
        "<parameter=",
        "score",
        ">\n",
        "-3.14",
        "\n",
        "</parameter>\n",
        "<parameter=",
        "verbose",
        ">\n",
        "true\n",
        "</parameter>\n",
        "<parameter=",
        "unit",
        ">\n",
        "celsius",
        "\n</parameter>\n",
        "<parameter=",
        "meta",
        ">\n",
        "{\"",
        "city",
        "\": ",
        "\"foo\"",
        "}\n",
        "</parameter>\n",
        "<parameter=",
        "tags",
        ">\n",
        "[",
        "42",
        ",",
        " true",
        ",",
        " null",
        ",",
        " \"",
        "bar\"",
        "]\n",
        "</parameter>\n",
        "<parameter=",
        "nothing",
        ">\n",
        "null",
        "\n</parameter>\n",
        "</function>\n",
        "</tool_call>",
        "\n", // parallel second tool call!
        "<tool_call>",
        "\n<function=",
        "no_args",
        ">\n</function>\n", // BPE merge directly into </function>\n for 0-arg tool!
        "</tool_call>",
        "<|im_end|>",
    };

    var emitted_text = std.ArrayList(u8).init(alloc);
    defer emitted_text.deinit();

    for (token_seq, 0..) |piece, step_i| {
        const tid = findTokenByRaw(&vidx, piece);
        const allowed = try expectFastMaskMatchesOracle(&grammar, &vidx, fast_buf, oracle_buf);
        try std.testing.expect(allowed > 0);
        // Selected token MUST be allowed in bitmask!
        try std.testing.expect(getMaskBit(fast_buf, @intCast(tid)));

        // Extra assertions at key structural checkpoints:
        if (step_i == 0) {
            // Very first token after commitThinkClose MUST be ONLY `<tool_call>` (248058)!
            try std.testing.expectEqual(@as(usize, 1), allowed);
            try std.testing.expect(!getMaskBit(fast_buf, DEFAULT_TOK_IM_END));
        }
        if (std.mem.eql(u8, piece, "San Francisco")) {
            // Inside string parameter: forbidden closing tags & special tokens MUST be masked!
            try std.testing.expect(!getMaskBit(fast_buf, @intCast(findTokenByRaw(&vidx, "bad</parameter>x"))));
            try std.testing.expect(!getMaskBit(fast_buf, @intCast(findTokenByRaw(&vidx, "bad</function>x"))));
            try std.testing.expect(!getMaskBit(fast_buf, @intCast(findTokenByRaw(&vidx, "bad</tool_call>x"))));
            try std.testing.expect(!getMaskBit(fast_buf, @intCast(findTokenByRaw(&vidx, "bad<tool_call>x"))));
            try std.testing.expect(!getMaskBit(fast_buf, DEFAULT_TOK_TOOL_CALL_OPEN));
            try std.testing.expect(!getMaskBit(fast_buf, DEFAULT_TOK_IM_END));
        }
        if (std.mem.eql(u8, piece, "limit")) {
            // Duplicate parameter `city` was already emitted -> must be rejected!
            try std.testing.expect(!getMaskBit(fast_buf, @intCast(findTokenByRaw(&vidx, "city"))));
        }
        if (std.mem.eql(u8, piece, "<parameter=") and step_i == 10) {
            // Required params `limit` and `unit` NOT yet emitted -> `</function>\n` MUST be blocked!
            try std.testing.expect(!getMaskBit(fast_buf, @intCast(findTokenByRaw(&vidx, "</function>\n"))));
        }

        try std.testing.expect(grammar.advanceToken(&vidx, tid));
        if (!vidx.isEosToken(tid)) {
            try emitted_text.appendSlice(piece);
        }
    }

    try std.testing.expect(grammar.finished);
    try std.testing.expect(!grammar.deadlocked);
    try std.testing.expect(!grammar.isActive());

    // Round-trip verification: emitted XML MUST parse cleanly with `tokenizer.parseAssistantOutputByToken`!
    var parsed = try tok_mod.parseAssistantOutputByToken(
        alloc,
        emitted_text.items,
        true,
        pt.value.array.items,
        "aabbccddeeff",
        false,
        null,
        null,
        null,
    );
    defer parsed.deinit();
    try std.testing.expectEqual(@as(usize, 2), parsed.tool_calls.len);
    try std.testing.expectEqualStrings("get_weather", parsed.tool_calls[0].name);
    try std.testing.expectEqualStrings("no_args", parsed.tool_calls[1].name);
    try std.testing.expectEqualStrings("{}", parsed.tool_calls[1].arguments_json);
    // Verify JSON arguments of get_weather are valid JSON!
    var args_parsed = try std.json.parseFromSlice(std.json.Value, alloc, parsed.tool_calls[0].arguments_json, .{});
    defer args_parsed.deinit();
    try std.testing.expectEqualStrings("San Francisco.\nhello", args_parsed.value.object.get("city").?.string);
    try std.testing.expectEqual(@as(i64, 42), args_parsed.value.object.get("limit").?.integer);
    try std.testing.expectEqual(true, args_parsed.value.object.get("verbose").?.bool);
    try std.testing.expectEqualStrings("celsius", args_parsed.value.object.get("unit").?.string);
    try std.testing.expect(args_parsed.value.object.get("meta").? == .object);
    try std.testing.expect(args_parsed.value.object.get("tags").? == .array);
}

test "Named tool_choice + prefix-overlapping tool names + parallel_tool_calls=false" {
    const alloc = std.testing.allocator;
    var tok = try buildSyntheticTestTokenizer(alloc);
    defer tok.deinit();
    var vidx = try VocabGrammarIndex.init(alloc, &tok, 248320);
    defer vidx.deinit();

    const tools_json =
        \\[
        \\  {"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},
        \\  {"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}
        \\]
    ;
    var pt = try std.json.parseFromSlice(std.json.Value, alloc, tools_json, .{});
    defer pt.deinit();

    const fast_buf = try alloc.alloc(u32, vidx.bitmap_words);
    defer alloc.free(fast_buf);
    const oracle_buf = try alloc.alloc(u32, vidx.bitmap_words);
    defer alloc.free(oracle_buf);

    // 1. Named choice "read_file" with parallel_tool_calls=false -> MUST NOT allow "read>\n" or second <tool_call>!
    {
        const spec = try ToolSchemaSet.fromJsonTools(alloc, pt.value.array.items, .{ .named = "read_file" }, false, null);
        var g = ToolGrammarState.init(spec, true);
        defer g.deinit();

        try std.testing.expect(g.advanceToken(&vidx, DEFAULT_TOK_TOOL_CALL_OPEN));
        try std.testing.expect(g.advanceToken(&vidx, findTokenByRaw(&vidx, "\n<function=")));
        _ = try expectFastMaskMatchesOracle(&g, &vidx, fast_buf, oracle_buf);
        // "read" is a valid prefix of "read_file", so "read" IS allowed...
        try std.testing.expect(getMaskBit(fast_buf, @intCast(findTokenByRaw(&vidx, "read"))));
        try std.testing.expect(g.advanceToken(&vidx, findTokenByRaw(&vidx, "read")));

        // ...but after "read", ">\n" MUST be blocked because only "read_file" is allowed!
        _ = try expectFastMaskMatchesOracle(&g, &vidx, fast_buf, oracle_buf);
        try std.testing.expect(!getMaskBit(fast_buf, @intCast(findTokenByRaw(&vidx, ">\n"))));
        try std.testing.expect(getMaskBit(fast_buf, @intCast(findTokenByRaw(&vidx, "_"))));

        for ([_][]const u8{ "_", "f", "i", "l", "e", ">\n", "<parameter=", "city", ">\n", "Paris", "\n</parameter>\n", "</function>\n", "</tool_call>" }) |piece| {
            _ = try expectFastMaskMatchesOracle(&g, &vidx, fast_buf, oracle_buf);
            try std.testing.expect(g.advanceToken(&vidx, findTokenByRaw(&vidx, piece)));
        }

        // After </tool_call> with parallel_tool_calls=false: ONLY EOS allowed (no <tool_call>, no \n)!
        const after_cnt = try expectFastMaskMatchesOracle(&g, &vidx, fast_buf, oracle_buf);
        try std.testing.expectEqual(@as(usize, 2), after_cnt); // 248044 + 248046
        try std.testing.expect(getMaskBit(fast_buf, DEFAULT_TOK_IM_END));
        try std.testing.expect(!getMaskBit(fast_buf, DEFAULT_TOK_TOOL_CALL_OPEN));
        try std.testing.expect(!getMaskBit(fast_buf, @intCast(findTokenByRaw(&vidx, "\n"))));
    }

    // 2. Required choice with BOTH "read" and "read_file": after "read", BOTH ">\n" AND "_" are allowed!
    {
        const spec = try ToolSchemaSet.fromJsonTools(alloc, pt.value.array.items, .required, true, null);
        var g = ToolGrammarState.init(spec, true);
        defer g.deinit();

        try std.testing.expect(g.advanceToken(&vidx, DEFAULT_TOK_TOOL_CALL_OPEN));
        try std.testing.expect(g.advanceToken(&vidx, findTokenByRaw(&vidx, "\n<function=")));
        try std.testing.expect(g.advanceToken(&vidx, findTokenByRaw(&vidx, "read")));
        _ = try expectFastMaskMatchesOracle(&g, &vidx, fast_buf, oracle_buf);
        try std.testing.expect(getMaskBit(fast_buf, @intCast(findTokenByRaw(&vidx, ">\n"))));
        try std.testing.expect(getMaskBit(fast_buf, @intCast(findTokenByRaw(&vidx, "_"))));
    }
}

test "fillLiteralPrefixMask and host logits masking enforce exact allowed token set" {
    const alloc = std.testing.allocator;
    var tok = try buildSyntheticTestTokenizer(alloc);
    defer tok.deinit();
    var vidx = try VocabGrammarIndex.init(alloc, &tok, 248320);
    defer vidx.deinit();

    const words = try alloc.alloc(u32, vidx.bitmap_words);
    defer alloc.free(words);

    const targets = [_][]const u8{ "\n<function=get_weather>\n", "\n<function=search_docs>\n" };
    const n = vidx.fillLiteralPrefixMask(&targets, words);
    try std.testing.expect(n >= 2);
    try std.testing.expect(getMaskBit(words, @intCast(findTokenByRaw(&vidx, "\n"))));
    try std.testing.expect(getMaskBit(words, @intCast(findTokenByRaw(&vidx, "\n<function="))));
    try std.testing.expect(!getMaskBit(words, @intCast(findTokenByRaw(&vidx, "Paris"))));

    // Verify applyHostLogitsMask masks disallowed logits to -1e30 while preserving allowed token
    const tools_json = "[{\"type\":\"function\",\"function\":{\"name\":\"no_args\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}]";
    var pt = try std.json.parseFromSlice(std.json.Value, alloc, tools_json, .{});
    defer pt.deinit();
    const spec = try ToolSchemaSet.fromJsonTools(alloc, pt.value.array.items, .required, false, null);
    var g = ToolGrammarState.init(spec, true);
    defer g.deinit();

    var logits = try alloc.alloc(f32, 248320);
    defer alloc.free(logits);
    @memset(logits, 5.0);
    logits[DEFAULT_TOK_TOOL_CALL_OPEN] = 1.25;
    g.applyHostLogitsMask(&vidx, logits, words);
    try std.testing.expectEqual(@as(f32, 1.25), logits[DEFAULT_TOK_TOOL_CALL_OPEN]);
    try std.testing.expect(logits[0] <= -1.0e29);
    try std.testing.expect(logits[DEFAULT_TOK_IM_END] <= -1.0e29);
}

test "Nullable schemas, empty string parameter, JSON escapes, and deadlock fallback safeguard" {
    const alloc = std.testing.allocator;
    var tok = try buildSyntheticTestTokenizer(alloc);
    defer tok.deinit();
    var vidx = try VocabGrammarIndex.init(alloc, &tok, 248320);
    defer vidx.deinit();

    const fast_buf = try alloc.alloc(u32, vidx.bitmap_words);
    defer alloc.free(fast_buf);
    const oracle_buf = try alloc.alloc(u32, vidx.bitmap_words);
    defer alloc.free(oracle_buf);

    const tools_json =
        \\[
        \\  {
        \\    "type": "function",
        \\    "function": {
        \\      "name": "get_weather",
        \\      "parameters": {
        \\        "type": "object",
        \\        "properties": {
        \\          "city": {"type": "string"},
        \\          "limit": {"type": ["integer", "null"]},
        \\          "meta": {"anyOf": [{"type": "object"}, {"type": "null"}]}
        \\        },
        \\        "required": ["city", "limit", "meta"]
        \\      }
        \\    }
        \\  }
        \\]
    ;
    var pt = try std.json.parseFromSlice(std.json.Value, alloc, tools_json, .{});
    defer pt.deinit();

    // 1. Empty string value + nullable integer=null + JSON object with \u0041 & \" escapes
    {
        const spec = try ToolSchemaSet.fromJsonTools(alloc, pt.value.array.items, .required, false, null);
        var g = ToolGrammarState.init(spec, true);
        defer g.deinit();

        const seq = [_][]const u8{
            "<tool_call>",
            "\n<function=",
            "get_weather",
            ">\n",
            "<parameter=",
            "city",
            ">\n",
            "\n</parameter>", // empty string closed across two tokens ("\n</parameter>" + "\n")!
            "\n",
            "<parameter=",
            "limit",
            ">\n",
            "null",
            "\n</parameter>\n",
            "<parameter=",
            "meta",
            ">\n",
            "{\"",
            "city",
            "\": ",
            "\"",
            "\\n",
            "\\\"",
            "\\u00",
            "4",
            "1",
            "\"}\n",
            "</parameter>\n",
            "</function>\n",
            "</tool_call>",
            "<|im_end|>",
        };
        for (seq) |piece| {
            const tid = findTokenByRaw(&vidx, piece);
            const cnt = try expectFastMaskMatchesOracle(&g, &vidx, fast_buf, oracle_buf);
            try std.testing.expect(cnt > 0);
            try std.testing.expect(getMaskBit(fast_buf, @intCast(tid)));
            try std.testing.expect(g.advanceToken(&vidx, tid));
        }
        try std.testing.expect(g.finished);
    }

    // 2. Defensive safeguard: unexpected token disables grammar cleanly instead of crashing
    {
        const spec = try ToolSchemaSet.fromJsonTools(alloc, pt.value.array.items, .required, false, null);
        var g = ToolGrammarState.init(spec, true);
        defer g.deinit();

        // Feed disallowed token "Paris" when expecting <tool_call>
        const ok = g.advanceToken(&vidx, findTokenByRaw(&vidx, "Paris"));
        try std.testing.expect(!ok);
        try std.testing.expect(g.deadlocked);
        try std.testing.expect(!g.isActive());
    }
}

test "validateAndFillDraftBitmasks handles .next, .invalid truncation, .finished EOS row copy, and multi-slot disjoint rows" {
    const alloc = std.testing.allocator;
    var tok = try buildSyntheticTestTokenizer(alloc);
    defer tok.deinit();
    var vidx = try VocabGrammarIndex.init(alloc, &tok, 248320);
    defer vidx.deinit();

    const words = vidx.bitmap_words;
    const tools_json =
        \\[
        \\  {
        \\    "type": "function",
        \\    "function": {
        \\      "name": "no_args",
        \\      "parameters": {"type": "object", "properties": {}}
        \\    }
        \\  }
        \\]
    ;
    var pt = try std.json.parseFromSlice(std.json.Value, alloc, tools_json, .{});
    defer pt.deinit();

    const host_bm = try alloc.alloc(u32, 3 * (MAX_GRAM_K + 1) * words);
    defer alloc.free(host_bm);
    const ref_row = try alloc.alloc(u32, words);
    defer alloc.free(ref_row);

    const t_open = DEFAULT_TOK_TOOL_CALL_OPEN;
    const t_fn = findTokenByRaw(&vidx, "\n<function=");
    const t_name = findTokenByRaw(&vidx, "no_args");
    const t_close_fn = findTokenByRaw(&vidx, ">\n</function>\n");
    const t_close_tc = DEFAULT_TOK_TOOL_CALL_CLOSE;
    const t_eos = DEFAULT_TOK_IM_END;
    const t_bad = findTokenByRaw(&vidx, "Paris");

    // Slot 0: valid prefix [t_open, t_fn, t_name] then INVALID [t_bad, t_close_fn]
    const spec0 = try ToolSchemaSet.fromJsonTools(alloc, pt.value.array.items, .required, false, null);
    var g0 = ToolGrammarState.init(spec0, true);
    defer g0.deinit();
    const g0_init_kind = g0.fsm.kind;

    // Slot 2: starts at after_tool_call (right before EOS) -> [t_eos, t_bad] tests .finished EOS row copy
    const spec2 = try ToolSchemaSet.fromJsonTools(alloc, pt.value.array.items, .required, false, null);
    var g2 = ToolGrammarState.init(spec2, true);
    defer g2.deinit();
    for ([_]i32{ t_open, t_fn, t_name, t_close_fn, t_close_tc }) |tid| {
        try std.testing.expect(g2.advanceToken(&vidx, tid));
    }
    try std.testing.expectEqual(@TypeOf(g2.fsm.kind).after_tool_call, g2.fsm.kind);

    var drafts = [_]i32{0} ** (3 * DRAFT_STRIDE);
    // Slot 0 drafts: 3 valid (.next), then 1 invalid (must truncate kb_eff = 3)
    drafts[0 * DRAFT_STRIDE + 0] = t_open;
    drafts[0 * DRAFT_STRIDE + 1] = t_fn;
    drafts[0 * DRAFT_STRIDE + 2] = t_name;
    drafts[0 * DRAFT_STRIDE + 3] = t_bad;
    drafts[0 * DRAFT_STRIDE + 4] = t_close_fn;
    // Slot 1 inactive: slot_k must remain untouched (6)
    drafts[1 * DRAFT_STRIDE + 0] = t_bad;
    // Slot 2 drafts: .finished EOS followed by junk token (must set kb_eff = 1 and copy row 0 -> row 1)
    drafts[2 * DRAFT_STRIDE + 0] = t_eos;
    drafts[2 * DRAFT_STRIDE + 1] = t_bad;

    const opt_g = [_]?*const ToolGrammarState{ &g0, null, &g2 };
    var slot_k = [_]i32{ 5, 6, 2 };
    const gram_active = [_]i32{ 1, 0, 1 };
    var row_base = [_]i32{ -99, -99, -99 };

    const n_rows = try validateAndFillDraftBitmasks(
        &vidx,
        3,
        &opt_g,
        &drafts,
        &slot_k,
        &gram_active,
        &row_base,
        host_bm,
    );

    // Slot 0: 3 valid drafts -> 4 rows (0..3)
    // Slot 1: inactive -> 0 rows, slot_k preserved at 6, row_base = -1
    // Slot 2: 1 finished EOS draft -> 2 rows (4..5)
    try std.testing.expectEqual(@as(usize, 6), n_rows);
    try std.testing.expectEqual(@as(i32, 0), row_base[0]);
    try std.testing.expectEqual(@as(i32, -1), row_base[1]);
    try std.testing.expectEqual(@as(i32, 4), row_base[2]);
    try std.testing.expectEqual(@as(i32, 3), slot_k[0]);
    try std.testing.expectEqual(@as(i32, 6), slot_k[1]);
    try std.testing.expectEqual(@as(i32, 1), slot_k[2]);

    // Original FSMs must NEVER be mutated by speculative validation
    try std.testing.expectEqual(g0_init_kind, g0.fsm.kind);
    try std.testing.expect(!g2.finished);
    try std.testing.expect(g2.isActive());

    // Verify Slot 0 rows 0..3 match exact step-by-step FSM masks
    var sim0 = g0.fsm;
    for (0..4) |r| {
        const expected_cnt = fillStateBitmask(&g0.spec, &vidx, sim0, ref_row);
        try std.testing.expect(expected_cnt > 0);
        try std.testing.expectEqualSlices(u32, ref_row, host_bm[r * words .. (r + 1) * words]);
        if (r < 3) {
            sim0 = stepToken(&g0.spec, &vidx, sim0, drafts[r]).next;
        }
    }

    // Verify Slot 2 rows 4 and 5: row 4 is after_tool_call (EOS only), row 5 is exact copy of row 4
    const eos_cnt = fillStateBitmask(&g2.spec, &vidx, g2.fsm, ref_row);
    try std.testing.expectEqual(@as(usize, 2), eos_cnt);
    try std.testing.expectEqualSlices(u32, ref_row, host_bm[4 * words .. 5 * words]);
    try std.testing.expectEqualSlices(u32, host_bm[4 * words .. 5 * words], host_bm[5 * words .. 6 * words]);

    // Also test draft[0] invalid -> kb_eff = 0, still emits valid row 0
    drafts[0 * DRAFT_STRIDE + 0] = t_bad;
    var slot_k_one = [_]i32{4};
    const active_one = [_]i32{1};
    var base_one = [_]i32{-1};
    const n_one = try validateAndFillDraftBitmasks(
        &vidx,
        1,
        opt_g[0..1],
        drafts[0..DRAFT_STRIDE],
        &slot_k_one,
        &active_one,
        &base_one,
        host_bm,
    );
    try std.testing.expectEqual(@as(usize, 1), n_one);
    try std.testing.expectEqual(@as(i32, 0), slot_k_one[0]);
    try std.testing.expectEqual(@as(i32, 0), base_one[0]);

    // Guard short slices in validateAndFillDraftBitmasks
    try std.testing.expectError(
        error.BufferTooSmall,
        validateAndFillDraftBitmasks(&vidx, 2, opt_g[0..1], &drafts, &slot_k, &gram_active, &row_base, host_bm),
    );
    try std.testing.expectError(
        error.BufferTooSmall,
        validateAndFillDraftBitmasks(&vidx, 2, &opt_g, drafts[0..DRAFT_STRIDE], &slot_k, &gram_active, &row_base, host_bm),
    );
}

test "stepJsonByte and fillJsonParamMask forbid XML tool tags inside JSON strings" {
    const alloc = std.testing.allocator;
    var tok = try buildSyntheticTestTokenizer(alloc);
    defer tok.deinit();
    var vidx = try VocabGrammarIndex.init(alloc, &tok, 248320);
    defer vidx.deinit();

    const forbidden_tags = [_][]const u8{
        "</parameter>",
        "</function>",
        "</tool_call>",
        "<tool_call>",
    };
    for (forbidden_tags) |tag| {
        var js = JsonState{ .expect = .start_obj };
        for ("{\"k\":\"x") |ch| {
            try std.testing.expect(stepJsonByte(&js, ch, false));
        }
        // Every prefix before the final '>' is allowed; the completing '>' MUST be rejected.
        for (tag[0 .. tag.len - 1]) |ch| {
            try std.testing.expect(stepJsonByte(&js, ch, false));
        }
        try std.testing.expect(!stepJsonByte(&js, tag[tag.len - 1], false));
    }

    // Verify fillJsonParamMask also clears the completing '>' token on partial match.
    const tools_json =
        \\[
        \\  {
        \\    "type": "function",
        \\    "function": {
        \\      "name": "obj_tool",
        \\      "parameters": {
        \\        "type": "object",
        \\        "properties": {
        \\          "cfg": {"type": "object", "properties": {"k": {"type": "string"}}}
        \\        },
        \\        "required": ["cfg"]
        \\      }
        \\    }
        \\  }
        \\]
    ;
    var pt = try std.json.parseFromSlice(std.json.Value, alloc, tools_json, .{});
    defer pt.deinit();
    var spec = try ToolSchemaSet.fromJsonTools(alloc, pt.value.array.items, .required, false, null);
    defer spec.deinit();

    const words = try alloc.alloc(u32, vidx.bitmap_words);
    defer alloc.free(words);
    const gt_tid: usize = @intCast(findTokenByRaw(&vidx, ">"));
    for (forbidden_tags) |tag| {
        var st = FsmState{ .kind = .param_val, .cur_tool_idx = 0, .cur_param_idx = 0 };
        st.json.expect = .start_obj;
        const prefix = "{\"k\":\"";
        st = stepBytes(&spec, st, prefix, true).?;
        st = stepBytes(&spec, st, tag[0 .. tag.len - 1], true).?;
        fillJsonParamMask(&spec, &vidx, st, false, true, words);
        const is_allowed = (words[gt_tid >> 5] & (@as(u32, 1) << @as(u5, @intCast(gt_tid & 31)))) != 0;
        try std.testing.expect(!is_allowed);
    }
}

test "allowed_tools validation, auto_subset free_or_tool_call FSM, lookahead truncation, and permanent ban" {
    const alloc = std.testing.allocator;
    var tok = try buildSyntheticTestTokenizer(alloc);
    defer tok.deinit();
    var vidx = try VocabGrammarIndex.init(alloc, &tok, 248320);
    defer vidx.deinit();

    const tools_json =
        \\[
        \\  {"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},
        \\  {"type":"function","function":{"name":"search_docs","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}},
        \\  {"type":"function","function":{"name":"no_args","parameters":{"type":"object","properties":{}}}}
        \\]
    ;
    var pt = try std.json.parseFromSlice(std.json.Value, alloc, tools_json, .{});
    defer pt.deinit();
    const tools = pt.value.array.items;

    // 1. parseAllowedTools fail-closed validation
    {
        try std.testing.expectEqual(@as(?[]const []const u8, null), try parseAllowedTools(alloc, null, tools, .auto));

        var p_ok = try std.json.parseFromSlice(std.json.Value, alloc, "[\"get_weather\",\"no_args\",\"get_weather\"]", .{});
        defer p_ok.deinit();
        const at = (try parseAllowedTools(alloc, p_ok.value, tools, .auto)).?;
        defer alloc.free(at);
        try std.testing.expectEqual(@as(usize, 2), at.len);
        try std.testing.expectEqualStrings("get_weather", at[0]);
        try std.testing.expectEqualStrings("no_args", at[1]);

        var p_empty = try std.json.parseFromSlice(std.json.Value, alloc, "[]", .{});
        defer p_empty.deinit();
        const at_empty = (try parseAllowedTools(alloc, p_empty.value, tools, .auto)).?;
        defer alloc.free(at_empty);
        try std.testing.expectEqual(@as(usize, 0), at_empty.len);
        try std.testing.expectError(error.RequiredToolChoiceWithEmptyAllowedTools, parseAllowedTools(alloc, p_empty.value, tools, .required));
        try std.testing.expectError(error.AllowedToolsConflictWithNamedChoice, parseAllowedTools(alloc, p_empty.value, tools, .{ .named = "get_weather" }));

        var p_conflict = try std.json.parseFromSlice(std.json.Value, alloc, "[\"no_args\"]", .{});
        defer p_conflict.deinit();
        try std.testing.expectError(error.AllowedToolsConflictWithNamedChoice, parseAllowedTools(alloc, p_conflict.value, tools, .{ .named = "get_weather" }));

        var p_unknown = try std.json.parseFromSlice(std.json.Value, alloc, "[\"does_not_exist\"]", .{});
        defer p_unknown.deinit();
        try std.testing.expectError(error.UnknownAllowedTool, parseAllowedTools(alloc, p_unknown.value, tools, .auto));

        var p_non_str = try std.json.parseFromSlice(std.json.Value, alloc, "[123]", .{});
        defer p_non_str.deinit();
        try std.testing.expectError(error.InvalidAllowedTools, parseAllowedTools(alloc, p_non_str.value, tools, .auto));

        var p_not_arr = try std.json.parseFromSlice(std.json.Value, alloc, "\"get_weather\"", .{});
        defer p_not_arr.deinit();
        try std.testing.expectError(error.InvalidAllowedTools, parseAllowedTools(alloc, p_not_arr.value, tools, .auto));
    }

    // 2. Permanent ban decision for empty allowed_tools / tool_choice=none (0 prompt mutation, full K=7!)
    {
        const d_ban = computeSlotToolMaskDecisionV2(false, false, DEFAULT_TOK_TOOL_CALL_OPEN, true, false, false, true);
        try std.testing.expectEqual(MASK_BIT_BAN_IN_THINK, d_ban.extra_flags);
        try std.testing.expectEqual(DEFAULT_TOK_TOOL_CALL_OPEN, d_ban.ban_tok_id);
        try std.testing.expect(!d_ban.needs_grammar_bitmap);
        try std.testing.expectEqual(@as(i32, 0), d_ban.slot_max_k);
    }

    // 3. auto_subset (`tool_choice = .auto`, `allowed_tools = ["no_args"]`):
    //    - Free prose unrestricted in `free_or_tool_call` (bit-for-bit oracle parity!)
    //    - Emitting `<tool_call>` transitions into restricted schema (blocks `get_weather` & `search_docs`, allows `no_args`)
    //    - `</tool_call>` returns to `free_or_tool_call` when `parallel_tool_calls = true`, or `.after_tool_call` when `false`
    const fast_buf = try alloc.alloc(u32, vidx.bitmap_words);
    defer alloc.free(fast_buf);
    const oracle_buf = try alloc.alloc(u32, vidx.bitmap_words);
    defer alloc.free(oracle_buf);
    const allowed_subset = [_][]const u8{"no_args"};

    {
        const spec = try ToolSchemaSet.fromJsonTools(alloc, tools, .auto, true, &allowed_subset);
        try std.testing.expect(spec.auto_subset);
        try std.testing.expectEqual(@as(usize, 1), spec.tools.len);
        var g = ToolGrammarState.init(spec, true);
        defer g.deinit();
        try std.testing.expectEqual(FsmKind.free_or_tool_call, g.fsm.kind);

        // Free prose before tool call: exact oracle parity, allows text + EOS + <tool_call>
        _ = try expectFastMaskMatchesOracle(&g, &vidx, fast_buf, oracle_buf);
        try std.testing.expect(getMaskBit(fast_buf, @intCast(findTokenByRaw(&vidx, "hello"))));
        try std.testing.expect(getMaskBit(fast_buf, DEFAULT_TOK_TOOL_CALL_OPEN));
        try std.testing.expect(getMaskBit(fast_buf, DEFAULT_TOK_IM_END));
        try std.testing.expect(g.advanceToken(&vidx, findTokenByRaw(&vidx, "hello")));
        try std.testing.expect(g.advanceToken(&vidx, findTokenByRaw(&vidx, " world")));
        try std.testing.expectEqual(FsmKind.free_or_tool_call, g.fsm.kind);

        // Transition into tool call -> restricted to ONLY "no_args"
        try std.testing.expect(g.advanceToken(&vidx, DEFAULT_TOK_TOOL_CALL_OPEN));
        try std.testing.expectEqual(FsmKind.func_open_lit, g.fsm.kind);
        try std.testing.expect(g.advanceToken(&vidx, findTokenByRaw(&vidx, "\n<function=")));
        _ = try expectFastMaskMatchesOracle(&g, &vidx, fast_buf, oracle_buf);
        try std.testing.expect(getMaskBit(fast_buf, @intCast(findTokenByRaw(&vidx, "no_args"))));
        try std.testing.expect(!getMaskBit(fast_buf, @intCast(findTokenByRaw(&vidx, "get_weather"))));
        try std.testing.expect(!getMaskBit(fast_buf, @intCast(findTokenByRaw(&vidx, "search_docs"))));

        try std.testing.expect(g.advanceToken(&vidx, findTokenByRaw(&vidx, "no_args")));
        try std.testing.expect(g.advanceToken(&vidx, findTokenByRaw(&vidx, ">\n</function>\n")));
        try std.testing.expect(g.advanceToken(&vidx, DEFAULT_TOK_TOOL_CALL_CLOSE));
        // parallel_tool_calls = true -> returns cleanly to free_or_tool_call!
        try std.testing.expectEqual(FsmKind.free_or_tool_call, g.fsm.kind);
        try std.testing.expect(g.advanceToken(&vidx, findTokenByRaw(&vidx, "hello")));
        try std.testing.expect(g.advanceToken(&vidx, DEFAULT_TOK_IM_END));
        try std.testing.expect(g.finished);
    }

    // 4. parallel_tool_calls = false in auto_subset -> after </tool_call>, only EOS is allowed
    {
        const spec = try ToolSchemaSet.fromJsonTools(alloc, tools, .auto, false, &allowed_subset);
        var g = ToolGrammarState.init(spec, true);
        defer g.deinit();
        for ([_]i32{
            DEFAULT_TOK_TOOL_CALL_OPEN,
            findTokenByRaw(&vidx, "\n<function="),
            findTokenByRaw(&vidx, "no_args"),
            findTokenByRaw(&vidx, ">\n</function>\n"),
            DEFAULT_TOK_TOOL_CALL_CLOSE,
        }) |tid| {
            try std.testing.expect(g.advanceToken(&vidx, tid));
        }
        try std.testing.expectEqual(FsmKind.after_tool_call, g.fsm.kind);
        const cnt = try expectFastMaskMatchesOracle(&g, &vidx, fast_buf, oracle_buf);
        try std.testing.expectEqual(@as(usize, 2), cnt);
        try std.testing.expect(!getMaskBit(fast_buf, DEFAULT_TOK_TOOL_CALL_OPEN));
    }

    // 5. Speculative batch grammar lookahead (`validateAndFillDraftBitmasks`) with `free_or_tool_call`:
    //    Drafts: ["hello", "<tool_call>", "\n<function=", "get_weather"(DISALLOWED!), "no_args"]
    //    Must accept first 3 drafts and truncate right before disallowed "get_weather"!
    {
        const spec = try ToolSchemaSet.fromJsonTools(alloc, tools, .auto, true, &allowed_subset);
        var g = ToolGrammarState.init(spec, true);
        defer g.deinit();

        const words = vidx.bitmap_words;
        const host_bm = try alloc.alloc(u32, (MAX_GRAM_K + 1) * words);
        defer alloc.free(host_bm);

        var drafts = [_]i32{0} ** DRAFT_STRIDE;
        drafts[0] = findTokenByRaw(&vidx, "hello");
        drafts[1] = DEFAULT_TOK_TOOL_CALL_OPEN;
        drafts[2] = findTokenByRaw(&vidx, "\n<function=");
        drafts[3] = findTokenByRaw(&vidx, "get_weather"); // disallowed!
        drafts[4] = findTokenByRaw(&vidx, ">\n");

        const opt_g = [_]?*const ToolGrammarState{&g};
        var slot_k = [_]i32{5};
        const active_arr = [_]i32{1};
        var row_base = [_]i32{-1};

        const n_rows = try validateAndFillDraftBitmasks(
            &vidx,
            1,
            &opt_g,
            &drafts,
            &slot_k,
            &active_arr,
            &row_base,
            host_bm,
        );
        try std.testing.expectEqual(@as(i32, 0), row_base[0]);
        try std.testing.expectEqual(@as(i32, 3), slot_k[0]); // truncated at disallowed tool!
        try std.testing.expectEqual(@as(usize, 4), n_rows);
        // Row 3 (at func_name) must allow "no_args" and block "get_weather"
        const row3 = host_bm[3 * words .. 4 * words];
        try std.testing.expect(getMaskBit(row3, @intCast(findTokenByRaw(&vidx, "no_args"))));
        try std.testing.expect(!getMaskBit(row3, @intCast(findTokenByRaw(&vidx, "get_weather"))));
    }
}

test "Hyper-Grammar XML tool calls: forced-run unroller, terminal suffix emit, interior splice, and 0-KL parity when allowed > 1" {
    const alloc = std.testing.allocator;
    var tok = try buildSyntheticTestTokenizer(alloc);
    defer tok.deinit();
    var vidx = try VocabGrammarIndex.init(alloc, &tok, tok.id_to_piece.len);
    defer vidx.deinit();

    const tools_json =
        \\[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, tools_json, .{});
    defer parsed.deinit();

    const spec = try ToolSchemaSet.fromJsonTools(alloc, parsed.value.array.items, .{ .named = "get_weather" }, false, null);
    var g = ToolGrammarState.init(spec, true);
    defer g.deinit();

    const scratch = try alloc.alloc(u32, vidx.bitmap_words);
    defer alloc.free(scratch);

    // 1. At `expect_tool_call_open` (leading_nl_rem == 0), ONLY `<tool_call>` (248058) is allowed!
    //    Next state `func_open_lit` has multiple BPE tokenizations ("\n", "\n<function=" -> allowed > 1),
    //    so unroller MUST extract exactly `[248058]` and halt cleanly at `allowed > 1` (0-KL exact!).
    const run0 = unrollForcedRunXml(&g.spec, &vidx, g.fsm, HYPER_GRAMMAR_DEFAULT_MAX_RUN, scratch);
    try std.testing.expectEqual(@as(usize, 1), run0.len);
    try std.testing.expectEqual(DEFAULT_TOK_TOOL_CALL_OPEN, run0.tokens[0]);
    try std.testing.expect(!run0.is_terminal);
    try std.testing.expect(run0.next_allowed > 1);
    try std.testing.expectEqual(FsmKind.func_open_lit, run0.end_fsm.kind);

    // 2. Interior splice from start state: splices forced `<tool_call>` + valid drafts `["\n<function=", "get_weather"]`
    //    and marks row 0 for lm_head skip!
    const t_fn_open = findTokenByRaw(&vidx, "\n<function=");
    const t_fn_name = findTokenByRaw(&vidx, "get_weather");
    const splice0 = spliceForcedRunPrefixXml(
        &g.spec,
        &vidx,
        DEFAULT_TOK_THINK_CLOSE,
        g.fsm,
        &[_]i32{ t_fn_open, t_fn_name },
        HYPER_GRAMMAR_DEFAULT_MAX_RUN,
        HYPER_GRAMMAR_MAX_M,
        scratch,
    );
    try std.testing.expectEqual(@as(usize, 1), splice0.forced_len);
    try std.testing.expectEqual(@as(usize, 2), splice0.draft_len);
    try std.testing.expectEqual(@as(usize, 4), splice0.total_m);
    try std.testing.expectEqual(@as(usize, 1), splice0.lm_head_start_row);
    try std.testing.expectEqual(@as(usize, 3), splice0.lm_head_rows);
    try std.testing.expect(splice0.skip_lm_head[0]);
    try std.testing.expect(!splice0.skip_lm_head[1]);
    try std.testing.expectEqualSlices(i32, &[_]i32{ DEFAULT_TOK_THINK_CLOSE, DEFAULT_TOK_TOOL_CALL_OPEN, t_fn_open, t_fn_name }, splice0.tokensSlice());

    // 3. At `func_open_lit` (`allowed > 1`), unroller MUST return len == 0 (strictly 0-KL!)
    const run_stoch = unrollForcedRunXml(&g.spec, &vidx, run0.end_fsm, HYPER_GRAMMAR_DEFAULT_MAX_RUN, scratch);
    try std.testing.expectEqual(@as(usize, 0), run_stoch.len);
    try std.testing.expect(run_stoch.next_allowed > 1);

    // 4. Advance to `expect_tool_call_close` (`</tool_call>` = 248059 is uniquely forced!):
    //    `after_tool_call` allows 2 EOS tokens (`<|endoftext|>` and `<|im_end|>`), so unroller
    //    extracts `[</tool_call>]` and stops cleanly at `next_allowed == 2` without guessing EOS!
    for ([_]i32{
        DEFAULT_TOK_TOOL_CALL_OPEN,
        t_fn_open,
        t_fn_name,
        findTokenByRaw(&vidx, ">\n<parameter="),
        findTokenByRaw(&vidx, "city"),
        findTokenByRaw(&vidx, ">\n"),
        findTokenByRaw(&vidx, "Paris"),
        findTokenByRaw(&vidx, "\n</parameter>\n"),
        findTokenByRaw(&vidx, "</function>\n"),
    }) |tid| {
        try std.testing.expect(g.advanceToken(&vidx, tid));
    }
    try std.testing.expectEqual(FsmKind.expect_tool_call_close, g.fsm.kind);
    const run_close = unrollForcedRunXml(&g.spec, &vidx, g.fsm, HYPER_GRAMMAR_DEFAULT_MAX_RUN, scratch);
    try std.testing.expectEqual(@as(usize, 1), run_close.len);
    try std.testing.expectEqual(DEFAULT_TOK_TOOL_CALL_CLOSE, run_close.tokens[0]);
    try std.testing.expectEqual(@as(usize, 2), run_close.next_allowed);

    // 5. With a single-EOS vocab (`eos_mask` having only `<|im_end|>`), closing `</tool_call>` + `<|im_end|>`
    //    unrolls all the way to `is_terminal == true` for 0-ms terminal suffix instant emit!
    var single_eos_vidx = vidx;
    const eos_copy = try alloc.dupe(u32, vidx.eos_mask);
    defer alloc.free(eos_copy);
    @memset(eos_copy, 0);
    setMaskBit(eos_copy, DEFAULT_TOK_IM_END);
    single_eos_vidx.eos_mask = eos_copy;

    const run_term = unrollForcedRunXml(&g.spec, &single_eos_vidx, g.fsm, HYPER_GRAMMAR_DEFAULT_MAX_RUN, scratch);
    try std.testing.expect(run_term.is_terminal);
    try std.testing.expectEqualSlices(i32, &[_]i32{ DEFAULT_TOK_TOOL_CALL_CLOSE, DEFAULT_TOK_IM_END }, run_term.slice());
    try std.testing.expectEqual(@as(usize, 0), run_term.next_allowed);
}

