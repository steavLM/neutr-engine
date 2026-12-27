// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// grammar_request.zig — Shared OpenAI + Anthropic + /v1/responses Constrained
//                       Output Request Parser
// =============================================================================
// Extracts structured-output constraints with zero prompt mutation across:
//   - OpenAI `/v1/chat/completions` (`response_format`, `extra_body` / top-level
//     `guided_json`, `guided_regex`, `guided_grammar`, `guided_choice`,
//     `structured_outputs`)
//   - OpenAI `/v1/responses` (`text.format`)
//   - Anthropic `/v1/messages` (`output_config.format`)
// Validates malformed or conflicting inputs strictly with HTTP 400 diagnostics.

const std = @import("std");

pub const MAX_SCHEMA_JSON_BYTES: usize = 256 * 1024;
pub const MAX_REGEX_BYTES: usize = 32 * 1024;
pub const MAX_GRAMMAR_BYTES: usize = 128 * 1024;
pub const MAX_CHOICE_ITEMS: usize = 256;
pub const MAX_JSON_NESTING_DEPTH: usize = 64;

pub const ParseError = error{
    InvalidResponseFormat,
    ConflictingGrammarConstraints,
    GrammarSpecTooLarge,
    InvalidGrammarSyntaxField,
    InvalidChoiceList,
    OutOfMemory,
};

pub fn errorMessage(err: ParseError) []const u8 {
    return switch (err) {
        error.InvalidResponseFormat => "Invalid response_format or structured output specification",
        error.ConflictingGrammarConstraints => "Conflicting constrained output specifications in request",
        error.GrammarSpecTooLarge => "Structured output schema, regex, or grammar exceeds size limit",
        error.InvalidGrammarSyntaxField => "Unsupported grammar syntax (expected 'lark', 'gbnf', or 'ebnf')",
        error.InvalidChoiceList => "Invalid guided_choice / structured_outputs.choice list",
        error.OutOfMemory => "Out of memory while parsing structured output specification",
    };
}

pub const JsonSchemaSpec = struct {
    schema_json: []u8,
    name: ?[]u8 = null,
    strict: bool = true,

    pub fn deinit(self: *JsonSchemaSpec, allocator: std.mem.Allocator) void {
        allocator.free(self.schema_json);
        if (self.name) |n| allocator.free(n);
    }
};

pub const ParsedGrammarSpec = union(enum) {
    none,
    json_object,
    json_schema: JsonSchemaSpec,
    regex: []u8,
    cfg_lark: []u8,
    cfg_gbnf: []u8,

    pub fn deinit(self: *ParsedGrammarSpec, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .none, .json_object => {},
            .json_schema => |*js| js.deinit(allocator),
            .regex => |s| allocator.free(s),
            .cfg_lark => |s| allocator.free(s),
            .cfg_gbnf => |s| allocator.free(s),
        }
        self.* = .none;
    }

    pub inline fn isConstrained(self: ParsedGrammarSpec) bool {
        return self != .none;
    }
};

pub const CfgSyntax = enum {
    lark,
    gbnf,
};

/// Detects whether a CFG grammar string uses GBNF/EBNF (`::=`) or Lark (`:`).
pub fn detectCfgSyntax(src: []const u8) CfgSyntax {
    var line_it = std.mem.splitScalar(u8, src, '\n');
    while (line_it.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#' or std.mem.startsWith(u8, line, "//")) continue;
        var in_dq = false;
        var in_sq = false;
        var i: usize = 0;
        while (i < line.len) : (i += 1) {
            const c = line[i];
            if (in_dq) {
                if (c == '\\' and i + 1 < line.len) {
                    i += 1;
                } else if (c == '"') {
                    in_dq = false;
                }
                continue;
            }
            if (in_sq) {
                if (c == '\\' and i + 1 < line.len) {
                    i += 1;
                } else if (c == '\'') {
                    in_sq = false;
                }
                continue;
            }
            if (c == '"') {
                in_dq = true;
            } else if (c == '\'') {
                in_sq = true;
            } else if (c == '#') {
                break;
            } else if (c == ':' and i + 2 < line.len and line[i + 1] == ':' and line[i + 2] == '=') {
                return .gbnf;
            }
        }
    }
    return .lark;
}

const BoundedWriter = struct {
    list: *std.ArrayListUnmanaged(u8),
    allocator: std.mem.Allocator,
    max_bytes: usize,

    const Error = error{ OutOfMemory, SpecTooLarge };

    fn writeFn(self: *BoundedWriter, bytes: []const u8) Error!usize {
        if (bytes.len > self.max_bytes -| self.list.items.len) return error.SpecTooLarge;
        try self.list.appendSlice(self.allocator, bytes);
        return bytes.len;
    }

    fn writer(self: *BoundedWriter) std.io.Writer(*BoundedWriter, Error, writeFn) {
        return .{ .context = self };
    }
};

fn validateJsonNesting(src: []const u8, max_depth: usize) bool {
    var depth: usize = 0;
    var in_str = false;
    var esc = false;
    for (src) |c| {
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        switch (c) {
            '"' => in_str = true,
            '{', '[' => {
                depth += 1;
                if (depth > max_depth) return false;
            },
            '}', ']' => {
                if (depth == 0) return false;
                depth -= 1;
            },
            else => {},
        }
    }
    return !in_str and depth == 0;
}

fn stringifyBoundedJsonObject(allocator: std.mem.Allocator, val: std.json.Value) ParseError![]u8 {
    if (val != .object) return error.InvalidResponseFormat;
    var buf = std.ArrayListUnmanaged(u8){};
    errdefer buf.deinit(allocator);
    var bw = BoundedWriter{
        .list = &buf,
        .allocator = allocator,
        .max_bytes = MAX_SCHEMA_JSON_BYTES,
    };
    std.json.stringify(val, .{}, bw.writer()) catch |err| switch (err) {
        error.SpecTooLarge => return error.GrammarSpecTooLarge,
        error.OutOfMemory => return error.OutOfMemory,
    };
    return try buf.toOwnedSlice(allocator);
}

fn parseGuidedJsonValue(allocator: std.mem.Allocator, val: std.json.Value) ParseError!ParsedGrammarSpec {
    switch (val) {
        .object => {
            const schema_json = try stringifyBoundedJsonObject(allocator, val);
            return .{ .json_schema = .{ .schema_json = schema_json, .name = null, .strict = true } };
        },
        .string => |s| {
            if (s.len == 0) return error.InvalidResponseFormat;
            if (s.len > MAX_SCHEMA_JSON_BYTES) return error.GrammarSpecTooLarge;
            if (!validateJsonNesting(s, MAX_JSON_NESTING_DEPTH)) return error.InvalidResponseFormat;
            var parsed = std.json.parseFromSlice(std.json.Value, allocator, s, .{}) catch {
                return error.InvalidResponseFormat;
            };
            defer parsed.deinit();
            if (parsed.value != .object) return error.InvalidResponseFormat;
            return .{ .json_schema = .{
                .schema_json = try allocator.dupe(u8, s),
                .name = null,
                .strict = true,
            } };
        },
        else => return error.InvalidResponseFormat,
    }
}

fn parseChoiceListToRegex(allocator: std.mem.Allocator, val: std.json.Value) ParseError!ParsedGrammarSpec {
    if (val != .array) return error.InvalidChoiceList;
    const items = val.array.items;
    if (items.len == 0 or items.len > MAX_CHOICE_ITEMS) return error.InvalidChoiceList;

    var out = std.ArrayListUnmanaged(u8){};
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "^(?:");
    for (items, 0..) |it, idx| {
        if (it != .string) return error.InvalidChoiceList;
        if (idx > 0) try out.append(allocator, '|');
        for (it.string) |b| {
            if (out.items.len + 8 > MAX_REGEX_BYTES) return error.GrammarSpecTooLarge;
            switch (b) {
                '\\', '.', '*', '+', '?', '(', ')', '[', ']', '{', '}', '|', '^', '$', '/' => {
                    try out.append(allocator, '\\');
                    try out.append(allocator, b);
                },
                '\n' => try out.appendSlice(allocator, "\\n"),
                '\r' => try out.appendSlice(allocator, "\\r"),
                '\t' => try out.appendSlice(allocator, "\\t"),
                else => {
                    if (b < 0x20 or b == 0x7F) {
                        try out.writer(allocator).print("\\x{x:0>2}", .{b});
                    } else {
                        try out.append(allocator, b);
                    }
                },
            }
        }
    }
    try out.appendSlice(allocator, ")$");
    if (out.items.len > MAX_REGEX_BYTES) return error.GrammarSpecTooLarge;
    return .{ .regex = try out.toOwnedSlice(allocator) };
}

fn parseSyntaxTag(v: std.json.Value) ParseError!CfgSyntax {
    if (v != .string) return error.InvalidGrammarSyntaxField;
    if (std.ascii.eqlIgnoreCase(v.string, "lark")) return .lark;
    if (std.ascii.eqlIgnoreCase(v.string, "gbnf") or std.ascii.eqlIgnoreCase(v.string, "ebnf")) return .gbnf;
    return error.InvalidGrammarSyntaxField;
}

fn buildCfgSpec(allocator: std.mem.Allocator, src: []const u8, explicit_syntax: ?CfgSyntax) ParseError!ParsedGrammarSpec {
    if (src.len == 0) return error.InvalidResponseFormat;
    if (src.len > MAX_GRAMMAR_BYTES) return error.GrammarSpecTooLarge;
    const syn = explicit_syntax orelse detectCfgSyntax(src);
    const owned = try allocator.dupe(u8, src);
    return switch (syn) {
        .lark => .{ .cfg_lark = owned },
        .gbnf => .{ .cfg_gbnf = owned },
    };
}

fn buildRegexSpec(allocator: std.mem.Allocator, pat: []const u8) ParseError!ParsedGrammarSpec {
    if (pat.len == 0) return error.InvalidResponseFormat;
    if (pat.len > MAX_REGEX_BYTES) return error.GrammarSpecTooLarge;
    return .{ .regex = try allocator.dupe(u8, pat) };
}

/// Parses a format object used by OpenAI `response_format`, `/v1/responses` `text.format`,
/// and Anthropic `/v1/messages` `output_config.format`.
pub fn parseResponseFormatValue(allocator: std.mem.Allocator, rf_val: std.json.Value) ParseError!ParsedGrammarSpec {
    if (rf_val == .null) return .none;
    if (rf_val != .object) return error.InvalidResponseFormat;
    const obj = rf_val.object;

    const type_v = obj.get("type") orelse return error.InvalidResponseFormat;
    if (type_v != .string) return error.InvalidResponseFormat;
    const ty = type_v.string;

    if (std.mem.eql(u8, ty, "text")) {
        return .none;
    }
    if (std.mem.eql(u8, ty, "json_object")) {
        return .json_object;
    }
    if (std.mem.eql(u8, ty, "json_schema")) {
        // Supports both Chat Completions `{type:"json_schema", json_schema:{name,strict,schema}}`
        // and Responses / Anthropic `{type:"json_schema", name?, strict?, schema:{...}}`.
        const holder: std.json.ObjectMap = if (obj.get("json_schema")) |jsv| blk: {
            if (jsv != .object) return error.InvalidResponseFormat;
            break :blk jsv.object;
        } else obj;

        const schema_v = holder.get("schema") orelse return error.InvalidResponseFormat;
        if (schema_v != .object) return error.InvalidResponseFormat;

        var strict: bool = true;
        if (holder.get("strict") orelse obj.get("strict")) |sv| {
            if (sv != .bool) return error.InvalidResponseFormat;
            strict = sv.bool;
        }

        var name_copy: ?[]u8 = null;
        errdefer if (name_copy) |n| allocator.free(n);
        if (holder.get("name") orelse obj.get("name")) |nv| {
            if (nv != .null) {
                if (nv != .string or nv.string.len == 0) return error.InvalidResponseFormat;
                name_copy = try allocator.dupe(u8, nv.string);
            }
        }

        const schema_json = try stringifyBoundedJsonObject(allocator, schema_v);
        return .{ .json_schema = .{
            .schema_json = schema_json,
            .name = name_copy,
            .strict = strict,
        } };
    }
    if (std.mem.eql(u8, ty, "regex")) {
        const pat_val = obj.get("regex") orelse obj.get("pattern") orelse return error.InvalidResponseFormat;
        const pat_str: []const u8 = switch (pat_val) {
            .string => |s| s,
            .object => |sub| blk: {
                const pv = sub.get("pattern") orelse sub.get("regex") orelse sub.get("value") orelse return error.InvalidResponseFormat;
                if (pv != .string) return error.InvalidResponseFormat;
                break :blk pv.string;
            },
            else => return error.InvalidResponseFormat,
        };
        return buildRegexSpec(allocator, pat_str);
    }
    if (std.mem.eql(u8, ty, "grammar") or std.mem.eql(u8, ty, "lark") or
        std.mem.eql(u8, ty, "ebnf") or std.mem.eql(u8, ty, "gbnf"))
    {
        var explicit_syntax: ?CfgSyntax = null;
        if (std.mem.eql(u8, ty, "lark")) {
            explicit_syntax = .lark;
        } else if (std.mem.eql(u8, ty, "ebnf") or std.mem.eql(u8, ty, "gbnf")) {
            explicit_syntax = .gbnf;
        }

        if (obj.get("syntax") orelse obj.get("grammar_syntax")) |sv| {
            if (sv != .null) {
                const parsed_syn = try parseSyntaxTag(sv);
                if (explicit_syntax != null and explicit_syntax.? != parsed_syn) {
                    return error.InvalidGrammarSyntaxField;
                }
                explicit_syntax = parsed_syn;
            }
        }

        const raw_v = obj.get("grammar") orelse obj.get("value") orelse obj.get("definition") orelse
            obj.get("lark") orelse obj.get("ebnf") orelse obj.get("gbnf") orelse
            return error.InvalidResponseFormat;

        const gram_str: []const u8 = switch (raw_v) {
            .string => |s| s,
            .object => |sub| blk: {
                if (sub.get("syntax") orelse sub.get("grammar_syntax")) |sv| {
                    if (sv != .null) {
                        const parsed_syn = try parseSyntaxTag(sv);
                        if (explicit_syntax != null and explicit_syntax.? != parsed_syn) {
                            return error.InvalidGrammarSyntaxField;
                        }
                        explicit_syntax = parsed_syn;
                    }
                }
                const gv = sub.get("grammar") orelse sub.get("value") orelse sub.get("definition") orelse return error.InvalidResponseFormat;
                if (gv != .string) return error.InvalidResponseFormat;
                break :blk gv.string;
            },
            else => return error.InvalidResponseFormat,
        };
        return buildCfgSpec(allocator, gram_str, explicit_syntax);
    }

    return error.InvalidResponseFormat;
}

fn assignUniqueSpec(
    allocator: std.mem.Allocator,
    dest: *ParsedGrammarSpec,
    incoming: ParsedGrammarSpec,
) ParseError!void {
    if (!incoming.isConstrained()) return;
    if (dest.isConstrained()) {
        var tmp = incoming;
        tmp.deinit(allocator);
        return error.ConflictingGrammarConstraints;
    }
    dest.* = incoming;
}

fn parseStructuredOutputsObj(allocator: std.mem.Allocator, so_val: std.json.Value) ParseError!ParsedGrammarSpec {
    if (so_val == .null) return .none;
    if (so_val != .object) return error.InvalidResponseFormat;
    const obj = so_val.object;

    var res: ParsedGrammarSpec = .none;
    errdefer res.deinit(allocator);

    var explicit_syntax: ?CfgSyntax = null;
    if (obj.get("syntax") orelse obj.get("grammar_syntax")) |sv| {
        if (sv != .null) explicit_syntax = try parseSyntaxTag(sv);
    }

    if (obj.get("json")) |jv| {
        if (jv != .null) {
            try assignUniqueSpec(allocator, &res, try parseGuidedJsonValue(allocator, jv));
        }
    }
    if (obj.get("json_object")) |jov| {
        if (jov != .null) {
            if (jov != .bool) return error.InvalidResponseFormat;
            if (jov.bool) try assignUniqueSpec(allocator, &res, .json_object);
        }
    }
    if (obj.get("regex")) |rv| {
        if (rv != .null) {
            if (rv != .string) return error.InvalidResponseFormat;
            try assignUniqueSpec(allocator, &res, try buildRegexSpec(allocator, rv.string));
        }
    }
    if (obj.get("grammar")) |gv| {
        if (gv != .null) {
            if (gv != .string) return error.InvalidResponseFormat;
            try assignUniqueSpec(allocator, &res, try buildCfgSpec(allocator, gv.string, explicit_syntax));
        }
    }
    if (obj.get("choice")) |cv| {
        if (cv != .null) {
            try assignUniqueSpec(allocator, &res, try parseChoiceListToRegex(allocator, cv));
        }
    }

    return res;
}

fn parseExtraGuidedFields(
    allocator: std.mem.Allocator,
    obj: std.json.ObjectMap,
    out: *ParsedGrammarSpec,
) ParseError!void {
    var explicit_syntax: ?CfgSyntax = null;
    if (obj.get("guided_grammar_syntax") orelse obj.get("grammar_syntax")) |sv| {
        if (sv != .null) explicit_syntax = try parseSyntaxTag(sv);
    }

    if (obj.get("guided_json")) |gj| {
        if (gj != .null) {
            try assignUniqueSpec(allocator, out, try parseGuidedJsonValue(allocator, gj));
        }
    }
    if (obj.get("guided_regex")) |gr| {
        if (gr != .null) {
            if (gr != .string) return error.InvalidResponseFormat;
            try assignUniqueSpec(allocator, out, try buildRegexSpec(allocator, gr.string));
        }
    }
    if (obj.get("guided_grammar")) |gg| {
        if (gg != .null) {
            if (gg != .string) return error.InvalidResponseFormat;
            try assignUniqueSpec(allocator, out, try buildCfgSpec(allocator, gg.string, explicit_syntax));
        }
    }
    if (obj.get("guided_choice")) |gc| {
        if (gc != .null) {
            try assignUniqueSpec(allocator, out, try parseChoiceListToRegex(allocator, gc));
        }
    }
    if (obj.get("structured_outputs")) |so| {
        if (so != .null) {
            try assignUniqueSpec(allocator, out, try parseStructuredOutputsObj(allocator, so));
        }
    }
}

/// Parses OpenAI `/v1/chat/completions` constrained output fields (`response_format`,
/// top-level `guided_*` / `structured_outputs`, and nested `extra_body`).
pub fn parseOpenAiChatRequest(allocator: std.mem.Allocator, root_obj: std.json.ObjectMap) ParseError!ParsedGrammarSpec {
    var res: ParsedGrammarSpec = .none;
    errdefer res.deinit(allocator);

    if (root_obj.get("response_format")) |rf| {
        try assignUniqueSpec(allocator, &res, try parseResponseFormatValue(allocator, rf));
    }

    try parseExtraGuidedFields(allocator, root_obj, &res);

    if (root_obj.get("extra_body")) |eb| {
        if (eb != .null) {
            if (eb != .object) return error.InvalidResponseFormat;
            if (eb.object.get("response_format")) |rf| {
                try assignUniqueSpec(allocator, &res, try parseResponseFormatValue(allocator, rf));
            }
            try parseExtraGuidedFields(allocator, eb.object, &res);
        }
    }

    return res;
}

/// Parses OpenAI `/v1/responses` constrained output fields (`text.format` + optional `extra_body`).
pub fn parseOpenAiResponsesRequest(allocator: std.mem.Allocator, root_obj: std.json.ObjectMap) ParseError!ParsedGrammarSpec {
    var res: ParsedGrammarSpec = .none;
    errdefer res.deinit(allocator);

    if (root_obj.get("text")) |tv| {
        if (tv != .null) {
            if (tv != .object) return error.InvalidResponseFormat;
            if (tv.object.get("format")) |fv| {
                try assignUniqueSpec(allocator, &res, try parseResponseFormatValue(allocator, fv));
            }
        }
    }

    try parseExtraGuidedFields(allocator, root_obj, &res);

    if (root_obj.get("extra_body")) |eb| {
        if (eb != .null) {
            if (eb != .object) return error.InvalidResponseFormat;
            try parseExtraGuidedFields(allocator, eb.object, &res);
        }
    }

    return res;
}

/// Parses Anthropic `/v1/messages` constrained output fields (`output_config.format`).
pub fn parseAnthropicMessagesRequest(allocator: std.mem.Allocator, root_obj: std.json.ObjectMap) ParseError!ParsedGrammarSpec {
    var res: ParsedGrammarSpec = .none;
    errdefer res.deinit(allocator);

    if (root_obj.get("output_config")) |ocv| {
        if (ocv != .null) {
            if (ocv != .object) return error.InvalidResponseFormat;
            if (ocv.object.get("format")) |fv| {
                try assignUniqueSpec(allocator, &res, try parseResponseFormatValue(allocator, fv));
            }
        }
    }

    return res;
}

// =============================================================================
// Unit Tests
// =============================================================================

test "grammar_request: OpenAI /v1/chat/completions response_format variants" {
    const alloc = std.testing.allocator;

    // 1. text -> .none
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc,
            \\{"model":"m","response_format":{"type":"text"}}
        , .{});
        defer p.deinit();
        var spec = try parseOpenAiChatRequest(alloc, p.value.object);
        defer spec.deinit(alloc);
        try std.testing.expectEqual(ParsedGrammarSpec.none, spec);
    }

    // 2. json_object -> .json_object
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc,
            \\{"response_format":{"type":"json_object"}}
        , .{});
        defer p.deinit();
        var spec = try parseOpenAiChatRequest(alloc, p.value.object);
        defer spec.deinit(alloc);
        try std.testing.expectEqual(ParsedGrammarSpec.json_object, spec);
    }

    // 3. json_schema with name + strict
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc,
            \\{"response_format":{"type":"json_schema","json_schema":{"name":"user","strict":true,"schema":{"type":"object","properties":{"id":{"type":"integer"}}}}}}
        , .{});
        defer p.deinit();
        var spec = try parseOpenAiChatRequest(alloc, p.value.object);
        defer spec.deinit(alloc);
        try std.testing.expect(spec == .json_schema);
        try std.testing.expect(spec.json_schema.strict);
        try std.testing.expectEqualStrings("user", spec.json_schema.name.?);
        try std.testing.expect(std.mem.indexOf(u8, spec.json_schema.schema_json, "\"integer\"") != null);
    }

    // 4. regex
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc,
            \\{"response_format":{"type":"regex","pattern":"^[0-9]{4}$"}}
        , .{});
        defer p.deinit();
        var spec = try parseOpenAiChatRequest(alloc, p.value.object);
        defer spec.deinit(alloc);
        try std.testing.expect(spec == .regex);
        try std.testing.expectEqualStrings("^[0-9]{4}$", spec.regex);
    }

    // 5. grammar (auto-detect Lark vs GBNF + explicit syntax)
    {
        var p1 = try std.json.parseFromSlice(std.json.Value, alloc,
            \\{"response_format":{"type":"grammar","grammar":"root ::= \"ok\""}}
        , .{});
        defer p1.deinit();
        var s1 = try parseOpenAiChatRequest(alloc, p1.value.object);
        defer s1.deinit(alloc);
        try std.testing.expect(s1 == .cfg_gbnf);

        var p2 = try std.json.parseFromSlice(std.json.Value, alloc,
            \\{"response_format":{"type":"lark","value":"start: \"ok\""}}
        , .{});
        defer p2.deinit();
        var s2 = try parseOpenAiChatRequest(alloc, p2.value.object);
        defer s2.deinit(alloc);
        try std.testing.expect(s2 == .cfg_lark);

        var p3 = try std.json.parseFromSlice(std.json.Value, alloc,
            \\{"response_format":{"type":"grammar","syntax":"ebnf","value":"root ::= [0-9]+"}}
        , .{});
        defer p3.deinit();
        var s3 = try parseOpenAiChatRequest(alloc, p3.value.object);
        defer s3.deinit(alloc);
        try std.testing.expect(s3 == .cfg_gbnf);
    }
}

test "grammar_request: OpenAI extra_body guided_* and structured_outputs" {
    const alloc = std.testing.allocator;

    // guided_json (as object and as string)
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc,
            \\{"extra_body":{"guided_json":{"type":"object","properties":{"x":{"type":"number"}}}}}
        , .{});
        defer p.deinit();
        var spec = try parseOpenAiChatRequest(alloc, p.value.object);
        defer spec.deinit(alloc);
        try std.testing.expect(spec == .json_schema);
    }

    // structured_outputs.choice -> escaped regex
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc,
            \\{"structured_outputs":{"choice":["yes","no","a+b?"]}}
        , .{});
        defer p.deinit();
        var spec = try parseOpenAiChatRequest(alloc, p.value.object);
        defer spec.deinit(alloc);
        try std.testing.expect(spec == .regex);
        try std.testing.expectEqualStrings("^(?:yes|no|a\\+b\\?)$", spec.regex);
    }

    // Conflicting constraints rejected strictly
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc,
            \\{"response_format":{"type":"json_object"},"guided_regex":"[0-9]+"}
        , .{});
        defer p.deinit();
        try std.testing.expectError(error.ConflictingGrammarConstraints, parseOpenAiChatRequest(alloc, p.value.object));
    }
}

test "grammar_request: /v1/responses text.format and Anthropic /v1/messages output_config.format" {
    const alloc = std.testing.allocator;

    // /v1/responses text.format json_schema (flat schema field)
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc,
            \\{"model":"m","input":"hi","text":{"format":{"type":"json_schema","name":"resp","strict":true,"schema":{"type":"object"}}}}
        , .{});
        defer p.deinit();
        var spec = try parseOpenAiResponsesRequest(alloc, p.value.object);
        defer spec.deinit(alloc);
        try std.testing.expect(spec == .json_schema);
        try std.testing.expectEqualStrings("resp", spec.json_schema.name.?);
    }

    // Anthropic output_config with effort only (no format) -> .none
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc,
            \\{"model":"m","output_config":{"effort":"high"}}
        , .{});
        defer p.deinit();
        var spec = try parseAnthropicMessagesRequest(alloc, p.value.object);
        defer spec.deinit(alloc);
        try std.testing.expectEqual(ParsedGrammarSpec.none, spec);
    }

    // Anthropic output_config.format json_schema
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc,
            \\{"model":"m","output_config":{"effort":"medium","format":{"type":"json_schema","schema":{"type":"object","properties":{"ok":{"type":"boolean"}}}}}}
        , .{});
        defer p.deinit();
        var spec = try parseAnthropicMessagesRequest(alloc, p.value.object);
        defer spec.deinit(alloc);
        try std.testing.expect(spec == .json_schema);
    }

    // Malformed specs fail closed with clean diagnostics
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc,
            \\{"response_format":{"type":"unknown_mode"}}
        , .{});
        defer p.deinit();
        try std.testing.expectError(error.InvalidResponseFormat, parseOpenAiChatRequest(alloc, p.value.object));
        try std.testing.expect(errorMessage(error.InvalidResponseFormat).len > 0);
    }
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc,
            \\{"response_format":{"type":"grammar","syntax":"peg","grammar":"a <- b"}}
        , .{});
        defer p.deinit();
        try std.testing.expectError(error.InvalidGrammarSyntaxField, parseOpenAiChatRequest(alloc, p.value.object));
    }
}
