// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// grammar_json_schema.zig — Pure-Zig Full JSON-Schema -> CFG+Regex Compiler
// =============================================================================
// Lowers JSON Schema (draft-07 / draft-2020-12) directly into
// `grammar_cfg.CompiledGrammar`:
//   - `type` (scalar + type arrays)
//   - `properties`, `required`, `additionalProperties`, `patternProperties`
//   - `anyOf`, `oneOf`, `allOf` (with deep constraint merging & distribution)
//   - `const`, `enum`
//   - `pattern` (exact regex inside JSON string values), `minLength`, `maxLength`
//   - `items`, `prefixItems`, `minItems`, `maxItems`
//   - `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` (exact bounds)
//   - `$ref`, `$defs`, `definitions` (recursive CFG nonterminals, depth <= 32)
//   - `compileJsonObject()` helper for `response_format: {"type": "json_object"}`

const std = @import("std");
const rx_mod = @import("grammar_regex.zig");
const cfg_mod = @import("grammar_cfg.zig");

pub const CompiledGrammar = cfg_mod.CompiledGrammar;
pub const GrammarBuilder = cfg_mod.GrammarBuilder;
pub const Symbol = cfg_mod.Symbol;

pub const MAX_SCHEMA_DEPTH: usize = 32;
pub const MAX_SCHEMA_WORK: usize = 4096;
pub const MAX_SCHEMA_JSON_BYTES: usize = 256 * 1024;
pub const MAX_JSON_NESTING_DEPTH: usize = 64;
pub const MAX_LENGTH_BOUND: u32 = 256;
pub const MAX_ITEMS_BOUND: u32 = 256;

pub const SchemaError = error{
    InvalidJson,
    InvalidSchema,
    SchemaTooLarge,
    SchemaDepthExceeded,
    CyclicSchemaRef,
    UnsupportedRef,
    UnsatisfiableSchema,
    SchemaComplexityExceeded,
} || cfg_mod.CfgError;

const JSON_WS_REGEX = "[ \\t\\r\\n]+";
const JSON_STR_CHAR = "(?:[^\"\\\\\\x00-\\x1f]|\\\\(?:[\"\\\\/bfnrt]|u[0-9a-fA-F]{4}))";
const JSON_STRING_REGEX = "\"" ++ JSON_STR_CHAR ++ "*\"";
const JSON_INT_REGEX = "-?(?:0|[1-9][0-9]*)";
const JSON_NUM_REGEX = "-?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?";

// =============================================================================
// 1. Bounded JSON Nesting Pre-Validator (AGENTS.md DoS Guard)
// =============================================================================

pub fn validateJsonNestingDepth(src: []const u8, max_depth: usize) bool {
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

// =============================================================================
// 2. Exact Numeric Range -> Regex Compilers (Integer & Decimal Number)
// =============================================================================

fn appendDigitClass(allocator: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), lo: u8, hi: u8) !void {
    if (lo == hi) {
        try out.append(allocator, lo);
    } else {
        try out.append(allocator, '[');
        try out.append(allocator, lo);
        try out.append(allocator, '-');
        try out.append(allocator, hi);
        try out.append(allocator, ']');
    }
}

fn appendRepeatDigits(allocator: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), count: usize) !void {
    if (count == 0) return;
    if (count == 1) {
        try out.appendSlice(allocator, "[0-9]");
    } else {
        try out.writer(allocator).print("[0-9]{{{d}}}", .{count});
    }
}

/// Appends regex matching all fixed-length decimal strings of length `s.len` that are `>= s`.
fn appendGeSameLen(allocator: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), s: []const u8) !void {
    // Trim trailing '0's since any digit >= '0' is unconstrained
    var last_nz = s.len;
    while (last_nz > 0 and s[last_nz - 1] == '0') : (last_nz -= 1) {}
    if (last_nz == 0) {
        try appendRepeatDigits(allocator, out, s.len);
        return;
    }

    var alts = std.ArrayListUnmanaged([]u8){};
    defer {
        for (alts.items) |a| allocator.free(a);
        alts.deinit(allocator);
    }

    // Exact match up to last_nz followed by any digits
    {
        var buf = std.ArrayListUnmanaged(u8){};
        errdefer buf.deinit(allocator);
        try buf.appendSlice(allocator, s[0 .. last_nz - 1]);
        try appendDigitClass(allocator, &buf, s[last_nz - 1], '9');
        try appendRepeatDigits(allocator, &buf, s.len - last_nz);
        try alts.append(allocator, try buf.toOwnedSlice(allocator));
    }

    var i: usize = last_nz - 1;
    while (i > 0) {
        i -= 1;
        if (s[i] < '9') {
            var buf = std.ArrayListUnmanaged(u8){};
            errdefer buf.deinit(allocator);
            try buf.appendSlice(allocator, s[0..i]);
            try appendDigitClass(allocator, &buf, s[i] + 1, '9');
            try appendRepeatDigits(allocator, &buf, s.len - 1 - i);
            try alts.append(allocator, try buf.toOwnedSlice(allocator));
        }
    }

    if (alts.items.len == 1) {
        try out.appendSlice(allocator, alts.items[0]);
    } else {
        try out.appendSlice(allocator, "(?:");
        for (alts.items, 0..) |a, idx| {
            if (idx > 0) try out.append(allocator, '|');
            try out.appendSlice(allocator, a);
        }
        try out.append(allocator, ')');
    }
}

/// Appends regex matching all fixed-length decimal strings of length `s.len` that are `<= s`.
fn appendLeSameLen(allocator: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), s: []const u8) !void {
    // Trim trailing '9's since any digit <= '9' is unconstrained
    var last_n9 = s.len;
    while (last_n9 > 0 and s[last_n9 - 1] == '9') : (last_n9 -= 1) {}
    if (last_n9 == 0) {
        try appendRepeatDigits(allocator, out, s.len);
        return;
    }

    var alts = std.ArrayListUnmanaged([]u8){};
    defer {
        for (alts.items) |a| allocator.free(a);
        alts.deinit(allocator);
    }

    {
        var buf = std.ArrayListUnmanaged(u8){};
        errdefer buf.deinit(allocator);
        try buf.appendSlice(allocator, s[0 .. last_n9 - 1]);
        try appendDigitClass(allocator, &buf, '0', s[last_n9 - 1]);
        try appendRepeatDigits(allocator, &buf, s.len - last_n9);
        try alts.append(allocator, try buf.toOwnedSlice(allocator));
    }

    var i: usize = last_n9 - 1;
    while (i > 0) {
        i -= 1;
        if (s[i] > '0') {
            var buf = std.ArrayListUnmanaged(u8){};
            errdefer buf.deinit(allocator);
            try buf.appendSlice(allocator, s[0..i]);
            try appendDigitClass(allocator, &buf, '0', s[i] - 1);
            try appendRepeatDigits(allocator, &buf, s.len - 1 - i);
            try alts.append(allocator, try buf.toOwnedSlice(allocator));
        }
    }

    if (alts.items.len == 1) {
        try out.appendSlice(allocator, alts.items[0]);
    } else {
        try out.appendSlice(allocator, "(?:");
        for (alts.items, 0..) |a, idx| {
            if (idx > 0) try out.append(allocator, '|');
            try out.appendSlice(allocator, a);
        }
        try out.append(allocator, ')');
    }
}

/// Appends regex matching fixed-length decimal strings `x` with `a <= x <= b` (`a.len == b.len`).
fn appendSameLenBetween(
    allocator: std.mem.Allocator,
    out: *std.ArrayListUnmanaged(u8),
    a: []const u8,
    b: []const u8,
) !void {
    std.debug.assert(a.len == b.len);
    const n = a.len;
    var p: usize = 0;
    while (p < n and a[p] == b[p]) : (p += 1) {}
    if (p == n) {
        try out.appendSlice(allocator, a);
        return;
    }
    if (p + 1 == n) {
        try out.appendSlice(allocator, a[0..p]);
        try appendDigitClass(allocator, out, a[p], b[p]);
        return;
    }

    const rem = n - p - 1;
    var lo_all_zero = true;
    for (a[p + 1 ..]) |c| {
        if (c != '0') {
            lo_all_zero = false;
            break;
        }
    }
    var hi_all_nine = true;
    for (b[p + 1 ..]) |c| {
        if (c != '9') {
            hi_all_nine = false;
            break;
        }
    }

    if (lo_all_zero and hi_all_nine) {
        try out.appendSlice(allocator, a[0..p]);
        try appendDigitClass(allocator, out, a[p], b[p]);
        try appendRepeatDigits(allocator, out, rem);
        return;
    }

    var alts = std.ArrayListUnmanaged([]u8){};
    defer {
        for (alts.items) |it| allocator.free(it);
        alts.deinit(allocator);
    }

    var mid_lo: u8 = a[p];
    var mid_hi: u8 = b[p];

    if (!lo_all_zero) {
        var buf = std.ArrayListUnmanaged(u8){};
        errdefer buf.deinit(allocator);
        try buf.appendSlice(allocator, a[0 .. p + 1]);
        try appendGeSameLen(allocator, &buf, a[p + 1 ..]);
        try alts.append(allocator, try buf.toOwnedSlice(allocator));
        mid_lo = a[p] + 1;
    }

    if (!hi_all_nine) {
        mid_hi = b[p] - 1;
    }

    if (mid_lo <= mid_hi) {
        var buf = std.ArrayListUnmanaged(u8){};
        errdefer buf.deinit(allocator);
        try buf.appendSlice(allocator, a[0..p]);
        try appendDigitClass(allocator, &buf, mid_lo, mid_hi);
        try appendRepeatDigits(allocator, &buf, rem);
        try alts.append(allocator, try buf.toOwnedSlice(allocator));
    }

    if (!hi_all_nine) {
        var buf = std.ArrayListUnmanaged(u8){};
        errdefer buf.deinit(allocator);
        try buf.appendSlice(allocator, b[0 .. p + 1]);
        try appendLeSameLen(allocator, &buf, b[p + 1 ..]);
        try alts.append(allocator, try buf.toOwnedSlice(allocator));
    }

    if (alts.items.len == 1) {
        try out.appendSlice(allocator, alts.items[0]);
    } else {
        try out.appendSlice(allocator, "(?:");
        for (alts.items, 0..) |it, idx| {
            if (idx > 0) try out.append(allocator, '|');
            try out.appendSlice(allocator, it);
        }
        try out.append(allocator, ')');
    }
}

/// Appends exact regex matching positive integers `n` with `1 <= lo <= n <= hi`.
fn appendPositiveIntRange(allocator: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), lo: u64, hi: u64) !void {
    std.debug.assert(lo >= 1 and lo <= hi);
    var lo_buf: [24]u8 = undefined;
    var hi_buf: [24]u8 = undefined;
    const sa = std.fmt.bufPrint(&lo_buf, "{d}", .{lo}) catch unreachable;
    const sb = std.fmt.bufPrint(&hi_buf, "{d}", .{hi}) catch unreachable;

    if (sa.len == sb.len) {
        try appendSameLenBetween(allocator, out, sa, sb);
        return;
    }

    var nines = [_]u8{'9'} ** 24;
    var pow10 = [_]u8{'0'} ** 24;
    pow10[0] = '1';

    try out.appendSlice(allocator, "(?:");
    try appendSameLenBetween(allocator, out, sa, nines[0..sa.len]);
    var len = sa.len + 1;
    while (len < sb.len) : (len += 1) {
        try out.append(allocator, '|');
        try out.appendSlice(allocator, "[1-9]");
        try appendRepeatDigits(allocator, out, len - 1);
    }
    try out.append(allocator, '|');
    try appendSameLenBetween(allocator, out, pow10[0..sb.len], sb);
    try out.append(allocator, ')');
}

/// Appends exact regex matching positive integers `n >= lo` (`lo >= 1`).
fn appendPositiveIntGe(allocator: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), lo: u64) !void {
    std.debug.assert(lo >= 1);
    if (lo == 1) {
        try out.appendSlice(allocator, "[1-9][0-9]*");
        return;
    }
    var lo_buf: [24]u8 = undefined;
    const sa = std.fmt.bufPrint(&lo_buf, "{d}", .{lo}) catch unreachable;
    var nines = [_]u8{'9'} ** 24;

    try out.appendSlice(allocator, "(?:");
    try appendSameLenBetween(allocator, out, sa, nines[0..sa.len]);
    try out.append(allocator, '|');
    try out.writer(allocator).print("[1-9][0-9]{{{d},}}", .{sa.len});
    try out.append(allocator, ')');
}

fn absI64ToU64(v: i64) u64 {
    if (v >= 0) return @intCast(v);
    if (v == std.math.minInt(i64)) return @as(u64, @intCast(std.math.maxInt(i64))) + 1;
    return @intCast(-v);
}

/// Builds an exact JSON integer regex for `min_opt <= x <= max_opt`.
fn buildIntRangeRegex(allocator: std.mem.Allocator, min_opt: ?i64, max_opt: ?i64) SchemaError![]u8 {
    if (min_opt == null and max_opt == null) {
        return try allocator.dupe(u8, JSON_INT_REGEX);
    }
    if (min_opt != null and max_opt != null and min_opt.? > max_opt.?) {
        return error.UnsatisfiableSchema;
    }

    var alts = std.ArrayListUnmanaged([]u8){};
    defer {
        for (alts.items) |a| allocator.free(a);
        alts.deinit(allocator);
    }

    // 1. Negative part: x <= -1
    const neg_hi_ok = (max_opt == null or max_opt.? >= std.math.minInt(i64)) and (min_opt == null or min_opt.? < 0);
    if (neg_hi_ok) {
        const neg_max: i64 = if (max_opt) |mx| @min(mx, -1) else -1;
        if (min_opt == null or min_opt.? <= neg_max) {
            var buf = std.ArrayListUnmanaged(u8){};
            errdefer buf.deinit(allocator);
            try buf.append(allocator, '-');
            if (min_opt) |mn| {
                const abs_lo = absI64ToU64(neg_max);
                const abs_hi = absI64ToU64(mn);
                try appendPositiveIntRange(allocator, &buf, abs_lo, abs_hi);
            } else {
                const abs_lo = absI64ToU64(neg_max);
                try appendPositiveIntGe(allocator, &buf, abs_lo);
            }
            try alts.append(allocator, try buf.toOwnedSlice(allocator));
        }
    }

    // 2. Zero: x == 0
    if ((min_opt == null or min_opt.? <= 0) and (max_opt == null or max_opt.? >= 0)) {
        try alts.append(allocator, try allocator.dupe(u8, "0"));
    }

    // 3. Positive part: x >= 1
    if (max_opt == null or max_opt.? >= 1) {
        const pos_min: i64 = if (min_opt) |mn| @max(mn, 1) else 1;
        if (max_opt == null or pos_min <= max_opt.?) {
            var buf = std.ArrayListUnmanaged(u8){};
            errdefer buf.deinit(allocator);
            if (max_opt) |mx| {
                try appendPositiveIntRange(allocator, &buf, @intCast(pos_min), @intCast(mx));
            } else {
                try appendPositiveIntGe(allocator, &buf, @intCast(pos_min));
            }
            try alts.append(allocator, try buf.toOwnedSlice(allocator));
        }
    }

    if (alts.items.len == 0) return error.UnsatisfiableSchema;
    if (alts.items.len == 1) {
        const single = alts.items[0];
        alts.items.len = 0;
        return single;
    }

    var out = std.ArrayListUnmanaged(u8){};
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "(?:");
    for (alts.items, 0..) |a, i| {
        if (i > 0) try out.append(allocator, '|');
        try out.appendSlice(allocator, a);
    }
    try out.append(allocator, ')');
    return try out.toOwnedSlice(allocator);
}

const DecimalParts = struct {
    neg: bool,
    int_part: u64,
    frac_buf: [16]u8 = .{0} ** 16,
    frac_len: usize = 0,
    underflowed_to_zero: bool = false,

    fn frac(self: *const DecimalParts) []const u8 {
        return self.frac_buf[0..self.frac_len];
    }

    fn fromF64(val: f64) SchemaError!DecimalParts {
        if (!std.math.isFinite(val)) return error.InvalidSchema;
        const neg = val < 0.0;
        const av = @abs(val);
        if (av >= 1.0e15) return error.SchemaComplexityExceeded;
        var tmp: [64]u8 = undefined;
        const s = std.fmt.bufPrint(&tmp, "{d:.9}", .{av}) catch return error.InvalidSchema;
        const dot = std.mem.indexOfScalar(u8, s, '.') orelse s.len;
        const int_val = std.fmt.parseInt(u64, s[0..dot], 10) catch return error.InvalidSchema;
        var res = DecimalParts{
            .neg = neg and (av != 0.0),
            .int_part = int_val,
        };
        if (dot + 1 < s.len) {
            var f = s[dot + 1 ..];
            while (f.len > 0 and f[f.len - 1] == '0') f = f[0 .. f.len - 1];
            const copy_n = @min(f.len, res.frac_buf.len);
            @memcpy(res.frac_buf[0..copy_n], f[0..copy_n]);
            res.frac_len = copy_n;
        }
        if (av != 0.0 and res.int_part == 0 and res.frac_len == 0) {
            res.underflowed_to_zero = true;
        }
        return res;
    }
};

/// Appends regex matching non-empty fractional digits `f` representing `.f >= .bound` (or `>` if `excl`).
fn appendFracGe(allocator: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), bound: []const u8, excl: bool) !void {
    if (bound.len == 0) {
        if (excl) {
            try out.appendSlice(allocator, "0*[1-9][0-9]*");
        } else {
            try out.appendSlice(allocator, "[0-9]+");
        }
        return;
    }
    var alts = std.ArrayListUnmanaged([]u8){};
    defer {
        for (alts.items) |a| allocator.free(a);
        alts.deinit(allocator);
    }

    // Exact prefix + continuation
    {
        var buf = std.ArrayListUnmanaged(u8){};
        errdefer buf.deinit(allocator);
        try buf.appendSlice(allocator, bound);
        if (excl) {
            try buf.appendSlice(allocator, "0*[1-9][0-9]*");
        } else {
            try buf.appendSlice(allocator, "[0-9]*");
        }
        try alts.append(allocator, try buf.toOwnedSlice(allocator));
    }

    for (0..bound.len) |i| {
        if (bound[i] < '9') {
            var buf = std.ArrayListUnmanaged(u8){};
            errdefer buf.deinit(allocator);
            try buf.appendSlice(allocator, bound[0..i]);
            try appendDigitClass(allocator, &buf, bound[i] + 1, '9');
            try buf.appendSlice(allocator, "[0-9]*");
            try alts.append(allocator, try buf.toOwnedSlice(allocator));
        }
    }

    if (alts.items.len == 0) return error.UnsatisfiableSchema;

    try out.appendSlice(allocator, "(?:");
    for (alts.items, 0..) |a, idx| {
        if (idx > 0) try out.append(allocator, '|');
        try out.appendSlice(allocator, a);
    }
    try out.append(allocator, ')');
}

/// Appends regex matching non-empty fractional digits `f` representing `.f <= .bound` (or `<` if `excl`).
fn appendFracLe(allocator: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), bound: []const u8, excl: bool) !void {
    if (bound.len == 0) {
        if (!excl) {
            try out.appendSlice(allocator, "0+");
        }
        return;
    }
    var alts = std.ArrayListUnmanaged([]u8){};
    defer {
        for (alts.items) |a| allocator.free(a);
        alts.deinit(allocator);
    }

    if (!excl) {
        var buf = std.ArrayListUnmanaged(u8){};
        errdefer buf.deinit(allocator);
        try buf.appendSlice(allocator, bound);
        try buf.appendSlice(allocator, "0*");
        try alts.append(allocator, try buf.toOwnedSlice(allocator));
    }

    for (0..bound.len) |i| {
        // Shorter prefix `bound[0..i]` (with i >= 1) is strictly less than `bound` since bound has no trailing '0'.
        if (i >= 1) {
            try alts.append(allocator, try allocator.dupe(u8, bound[0..i]));
        }
        if (bound[i] > '0') {
            var buf = std.ArrayListUnmanaged(u8){};
            errdefer buf.deinit(allocator);
            try buf.appendSlice(allocator, bound[0..i]);
            try appendDigitClass(allocator, &buf, '0', bound[i] - 1);
            try buf.appendSlice(allocator, "[0-9]*");
            try alts.append(allocator, try buf.toOwnedSlice(allocator));
        }
    }

    if (alts.items.len == 0) return error.UnsatisfiableSchema;

    try out.appendSlice(allocator, "(?:");
    for (alts.items, 0..) |a, idx| {
        if (idx > 0) try out.append(allocator, '|');
        try out.appendSlice(allocator, a);
    }
    try out.append(allocator, ')');
}

/// Appends regex matching non-empty fractional digits `f` with `.a <=/< .f <=/< .b`
/// (same integer part, `a <= b`). Returns false if no non-empty fractional matches.
fn appendFracBetween(
    allocator: std.mem.Allocator,
    out: *std.ArrayListUnmanaged(u8),
    a: []const u8,
    a_excl: bool,
    b: []const u8,
    b_excl: bool,
) !bool {
    const L = @max(a.len, b.len);
    if (L == 0) {
        if (a_excl or b_excl) return false;
        try out.appendSlice(allocator, "0+");
        return true;
    }
    var pa: [16]u8 = [_]u8{'0'} ** 16;
    var pb: [16]u8 = [_]u8{'0'} ** 16;
    @memcpy(pa[0..a.len], a);
    @memcpy(pb[0..b.len], b);

    var p: usize = 0;
    while (p < L and pa[p] == pb[p]) : (p += 1) {}
    if (p == L) {
        if (a_excl or b_excl) return false;
        if (a.len == 0) {
            try out.appendSlice(allocator, "0+");
        } else {
            try out.appendSlice(allocator, a);
            try out.appendSlice(allocator, "0*");
        }
        return true;
    }

    // Now pa[p] < pb[p]
    var alts = std.ArrayListUnmanaged([]u8){};
    defer {
        for (alts.items) |it| allocator.free(it);
        alts.deinit(allocator);
    }

    // 1. Lower branch starting with `pa[0..p+1]`
    {
        // Trim trailing zeros from tail `pa[p+1..L]`
        var tail = pa[p + 1 .. L];
        while (tail.len > 0 and tail[tail.len - 1] == '0') tail = tail[0 .. tail.len - 1];
        var buf = std.ArrayListUnmanaged(u8){};
        errdefer buf.deinit(allocator);
        try buf.appendSlice(allocator, pa[0 .. p + 1]);
        if (tail.len == 0) {
            if (!a_excl) {
                try buf.appendSlice(allocator, "[0-9]*");
            } else {
                try buf.appendSlice(allocator, "0*[1-9][0-9]*");
            }
        } else {
            try appendFracGe(allocator, &buf, tail, a_excl);
        }
        try alts.append(allocator, try buf.toOwnedSlice(allocator));
    }

    // 2. Middle digits strictly between pa[p] and pb[p]
    if (pa[p] + 1 <= pb[p] - 1) {
        var buf = std.ArrayListUnmanaged(u8){};
        errdefer buf.deinit(allocator);
        try buf.appendSlice(allocator, pa[0..p]);
        try appendDigitClass(allocator, &buf, pa[p] + 1, pb[p] - 1);
        try buf.appendSlice(allocator, "[0-9]*");
        try alts.append(allocator, try buf.toOwnedSlice(allocator));
    }

    // 3. Upper branch starting with `pb[0..p+1]`
    {
        var tail = pb[p + 1 .. L];
        while (tail.len > 0 and tail[tail.len - 1] == '0') tail = tail[0 .. tail.len - 1];
        if (tail.len == 0) {
            if (!b_excl) {
                var buf = std.ArrayListUnmanaged(u8){};
                errdefer buf.deinit(allocator);
                try buf.appendSlice(allocator, pb[0 .. p + 1]);
                try buf.appendSlice(allocator, "0*");
                try alts.append(allocator, try buf.toOwnedSlice(allocator));
            }
        } else {
            // `pb[0..p+1]` alone (equals .pb[0..p+1]000 < .pb since tail non-empty)
            try alts.append(allocator, try allocator.dupe(u8, pb[0 .. p + 1]));
            var buf = std.ArrayListUnmanaged(u8){};
            errdefer buf.deinit(allocator);
            try buf.appendSlice(allocator, pb[0 .. p + 1]);
            try appendFracLe(allocator, &buf, tail, b_excl);
            try alts.append(allocator, try buf.toOwnedSlice(allocator));
        }
    }

    if (alts.items.len == 0) return false;
    try out.appendSlice(allocator, "(?:");
    for (alts.items, 0..) |it, idx| {
        if (idx > 0) try out.append(allocator, '|');
        try out.appendSlice(allocator, it);
    }
    try out.append(allocator, ')');
    return true;
}

/// Appends exact regex matching non-negative decimal numbers in `[lo, hi]` (with inclusivity flags).
/// Either `lo` or `hi` may be null (meaning unbounded on that side within `>= 0`).
fn appendNonNegNumberRange(
    allocator: std.mem.Allocator,
    out: *std.ArrayListUnmanaged(u8),
    lo_int: u64,
    lo_frac: []const u8,
    lo_excl: bool,
    hi_opt: ?struct { int_part: u64, frac: []const u8, excl: bool },
) SchemaError!void {
    var alts = std.ArrayListUnmanaged([]u8){};
    defer {
        for (alts.items) |a| allocator.free(a);
        alts.deinit(allocator);
    }

    if (hi_opt) |hi| {
        if (hi.int_part < lo_int) return error.UnsatisfiableSchema;
        if (lo_int == hi.int_part) {
            // Exact integer if lo_frac is empty and !lo_excl and (hi.frac non-empty or !hi.excl)
            if (lo_frac.len == 0 and !lo_excl and (hi.frac.len > 0 or !hi.excl)) {
                var ibuf = std.ArrayListUnmanaged(u8){};
                errdefer ibuf.deinit(allocator);
                try ibuf.writer(allocator).print("{d}", .{lo_int});
                try alts.append(allocator, try ibuf.toOwnedSlice(allocator));
            }
            var fbuf = std.ArrayListUnmanaged(u8){};
            errdefer fbuf.deinit(allocator);
            if (try appendFracBetween(allocator, &fbuf, lo_frac, lo_excl, hi.frac, hi.excl)) {
                var full = std.ArrayListUnmanaged(u8){};
                errdefer full.deinit(allocator);
                try full.writer(allocator).print("{d}\\.", .{lo_int});
                try full.appendSlice(allocator, fbuf.items);
                try alts.append(allocator, try full.toOwnedSlice(allocator));
            }
        } else {
            // 1. Lower edge at lo_int
            {
                var buf = std.ArrayListUnmanaged(u8){};
                errdefer buf.deinit(allocator);
                if (lo_frac.len == 0) {
                    if (!lo_excl) {
                        try buf.writer(allocator).print("{d}(?:\\.[0-9]+)?", .{lo_int});
                    } else {
                        try buf.writer(allocator).print("{d}\\.0*[1-9][0-9]*", .{lo_int});
                    }
                } else {
                    try buf.writer(allocator).print("{d}\\.", .{lo_int});
                    try appendFracGe(allocator, &buf, lo_frac, lo_excl);
                }
                try alts.append(allocator, try buf.toOwnedSlice(allocator));
            }
            // 2. Strict middle integers lo_int+1 .. hi.int_part-1
            if (lo_int + 1 <= hi.int_part - 1) {
                var buf = std.ArrayListUnmanaged(u8){};
                errdefer buf.deinit(allocator);
                if (lo_int + 1 == 0) {
                    try buf.append(allocator, '0');
                } else {
                    try appendPositiveIntRange(allocator, &buf, lo_int + 1, hi.int_part - 1);
                }
                try buf.appendSlice(allocator, "(?:\\.[0-9]+)?");
                try alts.append(allocator, try buf.toOwnedSlice(allocator));
            }
            // 3. Upper edge at hi.int_part
            if (hi.frac.len == 0) {
                if (!hi.excl) {
                    var buf = std.ArrayListUnmanaged(u8){};
                    errdefer buf.deinit(allocator);
                    try buf.writer(allocator).print("{d}(?:\\.0+)?", .{hi.int_part});
                    try alts.append(allocator, try buf.toOwnedSlice(allocator));
                }
            } else {
                var buf = std.ArrayListUnmanaged(u8){};
                errdefer buf.deinit(allocator);
                try buf.writer(allocator).print("{d}(?:\\.", .{hi.int_part});
                try appendFracLe(allocator, &buf, hi.frac, hi.excl);
                try buf.appendSlice(allocator, ")?");
                try alts.append(allocator, try buf.toOwnedSlice(allocator));
            }
        }
    } else {
        // Unbounded above: >= (lo_int, lo_frac, lo_excl)
        {
            var buf = std.ArrayListUnmanaged(u8){};
            errdefer buf.deinit(allocator);
            if (lo_frac.len == 0) {
                if (!lo_excl) {
                    try buf.writer(allocator).print("{d}(?:\\.[0-9]+)?", .{lo_int});
                } else {
                    try buf.writer(allocator).print("{d}\\.0*[1-9][0-9]*", .{lo_int});
                }
            } else {
                try buf.writer(allocator).print("{d}\\.", .{lo_int});
                try appendFracGe(allocator, &buf, lo_frac, lo_excl);
            }
            try alts.append(allocator, try buf.toOwnedSlice(allocator));
        }
        {
            var buf = std.ArrayListUnmanaged(u8){};
            errdefer buf.deinit(allocator);
            try appendPositiveIntGe(allocator, &buf, lo_int + 1);
            try buf.appendSlice(allocator, "(?:\\.[0-9]+)?");
            try alts.append(allocator, try buf.toOwnedSlice(allocator));
        }
    }

    if (alts.items.len == 0) return error.UnsatisfiableSchema;

    try out.appendSlice(allocator, "(?:");
    for (alts.items, 0..) |a, idx| {
        if (idx > 0) try out.append(allocator, '|');
        try out.appendSlice(allocator, a);
    }
    try out.append(allocator, ')');
}

const NumBounds = struct {
    min: ?f64 = null,
    min_excl: bool = false,
    max: ?f64 = null,
    max_excl: bool = false,

    fn hasAny(self: NumBounds) bool {
        return self.min != null or self.max != null;
    }

    fn applyMin(self: *NumBounds, v: f64, excl: bool) void {
        if (self.min) |cur| {
            if (v > cur or (v == cur and excl and !self.min_excl)) {
                self.min = v;
                self.min_excl = excl;
            }
        } else {
            self.min = v;
            self.min_excl = excl;
        }
    }

    fn applyMax(self: *NumBounds, v: f64, excl: bool) void {
        if (self.max) |cur| {
            if (v < cur or (v == cur and excl and !self.max_excl)) {
                self.max = v;
                self.max_excl = excl;
            }
        } else {
            self.max = v;
            self.max_excl = excl;
        }
    }

    fn toIntBounds(self: NumBounds) SchemaError!struct { min: ?i64, max: ?i64 } {
        var lo: ?i64 = null;
        var hi: ?i64 = null;
        if (self.min) |v| {
            if (!std.math.isFinite(v)) return error.InvalidSchema;
            if (@abs(v) > 9.0e18) return error.SchemaComplexityExceeded;
            const c = @ceil(v);
            var iv: i64 = @intFromFloat(c);
            if (self.min_excl and @as(f64, @floatFromInt(iv)) <= v) iv += 1;
            lo = iv;
        }
        if (self.max) |v| {
            if (!std.math.isFinite(v)) return error.InvalidSchema;
            if (@abs(v) > 9.0e18) return error.SchemaComplexityExceeded;
            const f = @floor(v);
            var iv: i64 = @intFromFloat(f);
            if (self.max_excl and @as(f64, @floatFromInt(iv)) >= v) iv -= 1;
            hi = iv;
        }
        if (lo != null and hi != null and lo.? > hi.?) return error.UnsatisfiableSchema;
        return .{ .min = lo, .max = hi };
    }
};

fn buildNumberRangeRegex(allocator: std.mem.Allocator, bounds: NumBounds) SchemaError![]u8 {
    if (!bounds.hasAny()) return try allocator.dupe(u8, JSON_NUM_REGEX);
    if (bounds.min) |mn| {
        if (!std.math.isFinite(mn)) return error.InvalidSchema;
        if (bounds.max) |mx| {
            if (!std.math.isFinite(mx)) return error.InvalidSchema;
            if (mn > mx or (mn == mx and (bounds.min_excl or bounds.max_excl))) {
                return error.UnsatisfiableSchema;
            }
        }
    } else if (bounds.max) |mx| {
        if (!std.math.isFinite(mx)) return error.InvalidSchema;
    }

    var alts = std.ArrayListUnmanaged([]u8){};
    defer {
        for (alts.items) |a| allocator.free(a);
        alts.deinit(allocator);
    }

    // 1. Negative portion (x < 0): map x -> -x > 0
    const allow_neg = (bounds.min == null or bounds.min.? < 0.0);
    if (allow_neg) {
        // Magnitude lo for negative side: if max < 0, mag_lo = |max| (with max_excl); else mag_lo = 0 (strictly > 0)
        var neg_lo_dp = DecimalParts{ .neg = false, .int_part = 0 };
        var neg_lo_excl = true;
        if (bounds.max) |mx| {
            if (mx < 0.0) {
                neg_lo_dp = try DecimalParts.fromF64(mx);
                neg_lo_excl = bounds.max_excl or neg_lo_dp.underflowed_to_zero;
            }
        }
        var buf = std.ArrayListUnmanaged(u8){};
        errdefer buf.deinit(allocator);
        try buf.append(allocator, '-');
        var neg_ok = true;
        if (bounds.min) |mn| {
            const neg_hi_dp = try DecimalParts.fromF64(mn);
            appendNonNegNumberRange(
                allocator,
                &buf,
                neg_lo_dp.int_part,
                neg_lo_dp.frac(),
                neg_lo_excl,
                .{ .int_part = neg_hi_dp.int_part, .frac = neg_hi_dp.frac(), .excl = bounds.min_excl },
            ) catch |err| switch (err) {
                error.UnsatisfiableSchema => neg_ok = false,
                else => return err,
            };
        } else {
            appendNonNegNumberRange(
                allocator,
                &buf,
                neg_lo_dp.int_part,
                neg_lo_dp.frac(),
                neg_lo_excl,
                null,
            ) catch |err| switch (err) {
                error.UnsatisfiableSchema => neg_ok = false,
                else => return err,
            };
        }
        if (neg_ok) {
            try alts.append(allocator, try buf.toOwnedSlice(allocator));
        } else {
            buf.deinit(allocator);
        }
    }

    // 2. Non-negative portion (x >= 0)
    const allow_nonneg = (bounds.max == null or bounds.max.? > 0.0 or (bounds.max.? == 0.0 and !bounds.max_excl));
    if (allow_nonneg) {
        var pos_lo_dp = DecimalParts{ .neg = false, .int_part = 0 };
        var pos_lo_excl = false;
        if (bounds.min) |mn| {
            if (mn > 0.0 or (mn == 0.0 and bounds.min_excl)) {
                pos_lo_dp = try DecimalParts.fromF64(mn);
                pos_lo_excl = bounds.min_excl or pos_lo_dp.underflowed_to_zero;
            }
        }
        var buf = std.ArrayListUnmanaged(u8){};
        errdefer buf.deinit(allocator);
        var pos_ok = true;
        if (bounds.max) |mx| {
            const pos_hi_dp = try DecimalParts.fromF64(mx);
            appendNonNegNumberRange(
                allocator,
                &buf,
                pos_lo_dp.int_part,
                pos_lo_dp.frac(),
                pos_lo_excl,
                .{ .int_part = pos_hi_dp.int_part, .frac = pos_hi_dp.frac(), .excl = bounds.max_excl },
            ) catch |err| switch (err) {
                error.UnsatisfiableSchema => pos_ok = false,
                else => return err,
            };
        } else {
            appendNonNegNumberRange(
                allocator,
                &buf,
                pos_lo_dp.int_part,
                pos_lo_dp.frac(),
                pos_lo_excl,
                null,
            ) catch |err| switch (err) {
                error.UnsatisfiableSchema => pos_ok = false,
                else => return err,
            };
        }
        if (pos_ok) {
            try alts.append(allocator, try buf.toOwnedSlice(allocator));
        } else {
            buf.deinit(allocator);
        }
    }

    if (alts.items.len == 0) return error.UnsatisfiableSchema;
    if (alts.items.len == 1) {
        const single = alts.items[0];
        alts.items.len = 0;
        return single;
    }

    var out = std.ArrayListUnmanaged(u8){};
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "(?:");
    for (alts.items, 0..) |a, i| {
        if (i > 0) try out.append(allocator, '|');
        try out.appendSlice(allocator, a);
    }
    try out.append(allocator, ')');
    return try out.toOwnedSlice(allocator);
}

// =============================================================================
// 3. JSON String Pattern Wrapper
// =============================================================================

/// Transforms a JSON Schema regex `pattern` into a quoted JSON string regex,
/// handling anchored (`^...$`) vs unanchored patterns safely.
fn buildQuotedPatternRegex(allocator: std.mem.Allocator, raw_pat: []const u8) ![]u8 {
    // Check if `raw_pat` has a top-level '|' outside (...) and [...]
    var has_top_alt = false;
    var paren_d: usize = 0;
    var in_cc = false;
    var cc_at_start = false;
    var first_in_cc = false;
    var i: usize = 0;
    while (i < raw_pat.len) : (i += 1) {
        const c = raw_pat[i];
        if (in_cc) {
            if (c == '\\') {
                i += 1;
                cc_at_start = false;
                first_in_cc = false;
                continue;
            }
            if (cc_at_start and c == '^') {
                cc_at_start = false;
                continue;
            }
            if (c == ']' and !first_in_cc) {
                in_cc = false;
                continue;
            }
            cc_at_start = false;
            first_in_cc = false;
            continue;
        }
        if (c == '\\') {
            i += 1;
            continue;
        }
        if (c == '[') {
            in_cc = true;
            cc_at_start = true;
            first_in_cc = true;
        } else if (c == '(') {
            paren_d += 1;
        } else if (c == ')' and paren_d > 0) {
            paren_d -= 1;
        } else if (c == '|' and paren_d == 0) {
            has_top_alt = true;
        }
    }

    var inner = raw_pat;
    var anchored_start = false;
    var anchored_end = false;
    if (!has_top_alt) {
        if (inner.len > 0 and inner[0] == '^') {
            anchored_start = true;
            inner = inner[1..];
        }
        if (inner.len > 0 and inner[inner.len - 1] == '$') {
            // Verify trailing '$' is not escaped
            var bs_count: usize = 0;
            var k = inner.len - 1;
            while (k > 0 and inner[k - 1] == '\\') {
                bs_count += 1;
                k -= 1;
            }
            if ((bs_count & 1) == 0) {
                anchored_end = true;
                inner = inner[0 .. inner.len - 1];
            }
        }
    }

    // Rewrite inner pattern to sanitize '.', raw '"', and literal '\\' for JSON string wire syntax
    var sanitized = std.ArrayListUnmanaged(u8){};
    defer sanitized.deinit(allocator);
    in_cc = false;
    cc_at_start = false;
    first_in_cc = false;
    i = 0;
    while (i < inner.len) : (i += 1) {
        const c = inner[i];
        if (in_cc) {
            if (c == '\\' and i + 1 < inner.len) {
                try sanitized.append(allocator, '\\');
                try sanitized.append(allocator, inner[i + 1]);
                i += 1;
                cc_at_start = false;
                first_in_cc = false;
                continue;
            }
            if (cc_at_start and c == '^') {
                cc_at_start = false;
                try sanitized.append(allocator, c);
                continue;
            }
            if (c == ']' and !first_in_cc) {
                in_cc = false;
                try sanitized.append(allocator, c);
                continue;
            }
            cc_at_start = false;
            first_in_cc = false;
            try sanitized.append(allocator, c);
            continue;
        }
        if (c == '\\' and i + 1 < inner.len) {
            const nxt = inner[i + 1];
            if (nxt == '"') {
                // JSON string literal quote is `\"` (two chars: backslash + quote)
                try sanitized.appendSlice(allocator, "\\\\\"");
            } else if (nxt == '\\') {
                // JSON string literal backslash is `\\` (two backslash bytes in wire syntax)
                try sanitized.appendSlice(allocator, "\\\\\\\\");
            } else {
                try sanitized.append(allocator, '\\');
                try sanitized.append(allocator, nxt);
            }
            i += 1;
            continue;
        }
        if (c == '[') {
            in_cc = true;
            cc_at_start = true;
            first_in_cc = true;
            try sanitized.append(allocator, c);
        } else if (c == '.') {
            try sanitized.appendSlice(allocator, "[^\"\\\\\\x00-\\x1f\\n]");
        } else if (c == '"') {
            try sanitized.appendSlice(allocator, "\\\\\"");
        } else {
            try sanitized.append(allocator, c);
        }
    }

    var out = std.ArrayListUnmanaged(u8){};
    errdefer out.deinit(allocator);
    try out.append(allocator, '"');
    if (!anchored_start) try out.appendSlice(allocator, JSON_STR_CHAR ++ "*");
    try out.appendSlice(allocator, "(?:");
    try out.appendSlice(allocator, sanitized.items);
    try out.appendSlice(allocator, ")");
    if (!anchored_end) try out.appendSlice(allocator, JSON_STR_CHAR ++ "*");
    try out.append(allocator, '"');
    return try out.toOwnedSlice(allocator);
}

fn buildLengthBoundedStringRegex(allocator: std.mem.Allocator, min_len: ?u32, max_len: ?u32) SchemaError![]u8 {
    const mn = min_len orelse 0;
    if (mn > MAX_LENGTH_BOUND) return error.SchemaComplexityExceeded;
    if (max_len) |mx| {
        if (mx < mn) return error.UnsatisfiableSchema;
        if (mx > MAX_LENGTH_BOUND) return error.SchemaComplexityExceeded;
    }
    var out = std.ArrayListUnmanaged(u8){};
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "\"" ++ JSON_STR_CHAR);
    if (max_len) |mx| {
        if (mn == mx) {
            try out.writer(allocator).print("{{{d}}}", .{mn});
        } else {
            try out.writer(allocator).print("{{{d},{d}}}", .{ mn, mx });
        }
    } else if (mn > 0) {
        try out.writer(allocator).print("{{{d},}}", .{mn});
    } else {
        try out.append(allocator, '*');
    }
    try out.append(allocator, '"');
    return try out.toOwnedSlice(allocator);
}

// =============================================================================
// 4. JSON Pointer Resolution & `allOf` Schema Merging
// =============================================================================

fn resolveJsonPointer(allocator: std.mem.Allocator, root: std.json.Value, ref_str: []const u8) SchemaError!std.json.Value {
    if (ref_str.len == 0 or ref_str[0] != '#') return error.UnsupportedRef;
    if (ref_str.len == 1) return root;
    if (ref_str[1] != '/') return error.UnsupportedRef;

    var cur = root;
    var seg_it = std.mem.splitScalar(u8, ref_str[2..], '/');
    var unesc = std.ArrayListUnmanaged(u8){};
    defer unesc.deinit(allocator);

    while (seg_it.next()) |raw_seg| {
        unesc.clearRetainingCapacity();
        var i: usize = 0;
        while (i < raw_seg.len) : (i += 1) {
            if (raw_seg[i] == '~' and i + 1 < raw_seg.len) {
                if (raw_seg[i + 1] == '1') {
                    try unesc.append(allocator, '/');
                    i += 1;
                    continue;
                } else if (raw_seg[i + 1] == '0') {
                    try unesc.append(allocator, '~');
                    i += 1;
                    continue;
                }
            }
            try unesc.append(allocator, raw_seg[i]);
        }
        switch (cur) {
            .object => |obj| {
                cur = obj.get(unesc.items) orelse return error.InvalidSchema;
            },
            .array => |arr| {
                const idx = std.fmt.parseInt(usize, unesc.items, 10) catch return error.InvalidSchema;
                if (idx >= arr.items.len) return error.InvalidSchema;
                cur = arr.items[idx];
            },
            else => return error.InvalidSchema,
        }
    }
    return cur;
}

fn jsonValueToF64(v: std.json.Value) ?f64 {
    return switch (v) {
        .integer => |iv| @floatFromInt(iv),
        .float => |fv| fv,
        .number_string => |ns| std.fmt.parseFloat(f64, ns) catch null,
        else => null,
    };
}

fn jsonValueToU32(v: std.json.Value) ?u32 {
    return switch (v) {
        .integer => |iv| if (iv >= 0 and iv <= std.math.maxInt(u32)) @intCast(iv) else null,
        .float => |fv| if (std.math.isFinite(fv) and fv >= 0.0 and fv == @floor(fv) and fv <= 1.0e9) @intFromFloat(fv) else null,
        else => null,
    };
}

fn chargeWorkCounter(work_budget: *usize) SchemaError!void {
    work_budget.* += 1;
    if (work_budget.* > MAX_SCHEMA_WORK) return error.SchemaComplexityExceeded;
}

/// Deep-merges two JSON Schema objects (used for `allOf` and sibling constraint propagation)
/// inside a temporary `arena` allocator.
fn mergeSchemaObjects(
    arena: std.mem.Allocator,
    root: std.json.Value,
    a: std.json.ObjectMap,
    b: std.json.ObjectMap,
    depth: usize,
    work_budget: *usize,
) SchemaError!std.json.ObjectMap {
    if (depth > MAX_SCHEMA_DEPTH) return error.SchemaDepthExceeded;
    try chargeWorkCounter(work_budget);

    var out = std.json.ObjectMap.init(arena);
    try out.ensureTotalCapacity(@intCast(a.count() + b.count()));
    var copied: usize = 0;
    var ait = a.iterator();
    while (ait.next()) |e| {
        copied += 1;
        if ((copied & 7) == 0) try chargeWorkCounter(work_budget);
        try out.put(e.key_ptr.*, e.value_ptr.*);
    }

    var bit = b.iterator();
    while (bit.next()) |e| {
        copied += 1;
        if ((copied & 7) == 0) try chargeWorkCounter(work_budget);
        const k = e.key_ptr.*;
        const bv = e.value_ptr.*;
        if (std.mem.eql(u8, k, "properties")) {
            if (out.get("properties")) |av| {
                if (av == .object and bv == .object) {
                    var merged_props = std.json.ObjectMap.init(arena);
                    var pit = av.object.iterator();
                    while (pit.next()) |pe| try merged_props.put(pe.key_ptr.*, pe.value_ptr.*);
                    var qit = bv.object.iterator();
                    while (qit.next()) |qe| {
                        if (merged_props.get(qe.key_ptr.*)) |existing| {
                            if (existing == .object and qe.value_ptr.* == .object) {
                                const sub = try mergeSchemaObjects(arena, root, existing.object, qe.value_ptr.object, depth + 1, work_budget);
                                try merged_props.put(qe.key_ptr.*, .{ .object = sub });
                            } else {
                                try merged_props.put(qe.key_ptr.*, qe.value_ptr.*);
                            }
                        } else {
                            try merged_props.put(qe.key_ptr.*, qe.value_ptr.*);
                        }
                    }
                    try out.put("properties", .{ .object = merged_props });
                    continue;
                }
            }
            try out.put(k, bv);
        } else if (std.mem.eql(u8, k, "patternProperties")) {
            if (out.get("patternProperties")) |av| {
                if (av == .object and bv == .object) {
                    var mp = std.json.ObjectMap.init(arena);
                    var pit = av.object.iterator();
                    while (pit.next()) |pe| try mp.put(pe.key_ptr.*, pe.value_ptr.*);
                    var qit = bv.object.iterator();
                    while (qit.next()) |qe| try mp.put(qe.key_ptr.*, qe.value_ptr.*);
                    try out.put("patternProperties", .{ .object = mp });
                    continue;
                }
            }
            try out.put(k, bv);
        } else if (std.mem.eql(u8, k, "required")) {
            if (out.get("required")) |av| {
                if (av == .array and bv == .array) {
                    var req = std.json.Array.init(arena);
                    for (av.array.items) |it| try req.append(it);
                    for (bv.array.items) |it| {
                        if (it != .string) continue;
                        var dup = false;
                        for (req.items) |ex| {
                            if (ex == .string and std.mem.eql(u8, ex.string, it.string)) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) try req.append(it);
                    }
                    try out.put("required", .{ .array = req });
                    continue;
                }
            }
            try out.put(k, bv);
        } else if (std.mem.eql(u8, k, "additionalProperties")) {
            if (out.get("additionalProperties")) |av| {
                if (av == .bool and !av.bool) continue; // false wins
                if (bv == .bool and !bv.bool) {
                    try out.put(k, bv);
                    continue;
                }
                if (av == .object and bv == .object) {
                    const sub = try mergeSchemaObjects(arena, root, av.object, bv.object, depth + 1, work_budget);
                    try out.put(k, .{ .object = sub });
                    continue;
                }
                if (av == .object and bv == .bool and bv.bool) continue;
            }
            try out.put(k, bv);
        } else if (std.mem.eql(u8, k, "minimum") or std.mem.eql(u8, k, "minLength") or std.mem.eql(u8, k, "minItems")) {
            if (out.get(k)) |av| {
                if (jsonValueToF64(av)) |af| {
                    if (jsonValueToF64(bv)) |bf| {
                        if (bf > af) try out.put(k, bv);
                        continue;
                    }
                }
            }
            try out.put(k, bv);
        } else if (std.mem.eql(u8, k, "maximum") or std.mem.eql(u8, k, "maxLength") or std.mem.eql(u8, k, "maxItems")) {
            if (out.get(k)) |av| {
                if (jsonValueToF64(av)) |af| {
                    if (jsonValueToF64(bv)) |bf| {
                        if (bf < af) try out.put(k, bv);
                        continue;
                    }
                }
            }
            try out.put(k, bv);
        } else if (std.mem.eql(u8, k, "exclusiveMinimum")) {
            if (out.get(k)) |av| {
                if (jsonValueToF64(av)) |af| {
                    if (jsonValueToF64(bv)) |bf| {
                        if (bf > af) try out.put(k, bv);
                        continue;
                    }
                }
            }
            try out.put(k, bv);
        } else if (std.mem.eql(u8, k, "exclusiveMaximum")) {
            if (out.get(k)) |av| {
                if (jsonValueToF64(av)) |af| {
                    if (jsonValueToF64(bv)) |bf| {
                        if (bf < af) try out.put(k, bv);
                        continue;
                    }
                }
            }
            try out.put(k, bv);
        } else if (std.mem.eql(u8, k, "type")) {
            if (out.get("type")) |av| {
                // Intersect type sets
                const inter = try intersectTypeValues(arena, av, bv);
                try out.put("type", inter);
                continue;
            }
            try out.put(k, bv);
        } else if (std.mem.eql(u8, k, "allOf") or std.mem.eql(u8, k, "$defs") or std.mem.eql(u8, k, "definitions")) {
            // Skip metadata/already-expanded keys
        } else {
            try out.put(k, bv);
        }
    }
    return out;
}

const TypeMask = packed struct(u8) {
    object: bool = false,
    array: bool = false,
    string: bool = false,
    integer: bool = false,
    number: bool = false,
    boolean: bool = false,
    null_t: bool = false,
    _pad: u1 = 0,

    fn all() TypeMask {
        return .{ .object = true, .array = true, .string = true, .integer = true, .number = true, .boolean = true, .null_t = true };
    }

    fn fromValue(v: std.json.Value) SchemaError!TypeMask {
        var m = TypeMask{};
        switch (v) {
            .string => |s| try m.addName(s),
            .array => |arr| {
                if (arr.items.len == 0) return error.InvalidSchema;
                for (arr.items) |it| {
                    if (it != .string) return error.InvalidSchema;
                    try m.addName(it.string);
                }
            },
            else => return error.InvalidSchema,
        }
        return m;
    }

    fn addName(self: *TypeMask, s: []const u8) SchemaError!void {
        if (std.mem.eql(u8, s, "object")) {
            self.object = true;
        } else if (std.mem.eql(u8, s, "array")) {
            self.array = true;
        } else if (std.mem.eql(u8, s, "string")) {
            self.string = true;
        } else if (std.mem.eql(u8, s, "integer")) {
            self.integer = true;
        } else if (std.mem.eql(u8, s, "number")) {
            self.number = true;
        } else if (std.mem.eql(u8, s, "boolean")) {
            self.boolean = true;
        } else if (std.mem.eql(u8, s, "null")) {
            self.null_t = true;
        } else {
            return error.InvalidSchema;
        }
    }

    fn intersect(a: TypeMask, b: TypeMask) TypeMask {
        // integer is a subtype of number in JSON Schema
        const a_num = a.number or a.integer;
        const b_num = b.number or b.integer;
        return .{
            .object = a.object and b.object,
            .array = a.array and b.array,
            .string = a.string and b.string,
            .integer = (a.integer and b_num) or (b.integer and a_num),
            .number = a.number and b.number,
            .boolean = a.boolean and b.boolean,
            .null_t = a.null_t and b.null_t,
        };
    }

    fn isEmpty(self: TypeMask) bool {
        return @as(u8, @bitCast(self)) == 0;
    }
};

fn intersectTypeValues(arena: std.mem.Allocator, a: std.json.Value, b: std.json.Value) SchemaError!std.json.Value {
    const ma = try TypeMask.fromValue(a);
    const mb = try TypeMask.fromValue(b);
    const inter = TypeMask.intersect(ma, mb);
    if (inter.isEmpty()) return error.UnsatisfiableSchema;
    var arr = std.json.Array.init(arena);
    if (inter.object) try arr.append(.{ .string = "object" });
    if (inter.array) try arr.append(.{ .string = "array" });
    if (inter.string) try arr.append(.{ .string = "string" });
    if (inter.integer and !inter.number) try arr.append(.{ .string = "integer" });
    if (inter.number) try arr.append(.{ .string = "number" });
    if (inter.boolean) try arr.append(.{ .string = "boolean" });
    if (inter.null_t) try arr.append(.{ .string = "null" });
    if (arr.items.len == 1) return arr.items[0];
    return .{ .array = arr };
}

// =============================================================================
// 5. Full JSON Schema -> CFG Compiler Context
// =============================================================================

const SchemaCompiler = struct {
    allocator: std.mem.Allocator,
    arena: std.mem.Allocator,
    root: std.json.Value,
    builder: GrammarBuilder,

    // Cached generic JSON primitive rules
    ws_rule: u32 = 0,
    any_value_rule: ?u32 = null,
    any_object_rule: ?u32 = null,
    any_array_rule: ?u32 = null,
    any_string_rule: ?u32 = null,
    any_int_rule: ?u32 = null,
    any_num_rule: ?u32 = null,
    any_bool_rule: ?u32 = null,
    any_null_rule: ?u32 = null,

    // Cached common structural literals
    t_lbrace: u32 = 0,
    t_rbrace: u32 = 0,
    t_lbracket: u32 = 0,
    t_rbracket: u32 = 0,
    t_colon: u32 = 0,
    t_comma: u32 = 0,

    // Recursive `$ref` pointer -> RuleId cache (allows arbitrary recursion depth)
    ref_cache: std.StringHashMapUnmanaged(u32) = .{},
    // Memoized flattened `$defs` resolutions to avoid redundant work on shared `$ref`s
    flat_ref_cache: std.StringHashMapUnmanaged(std.json.Value) = .{},
    flat_ref_in_progress: std.StringHashMapUnmanaged(void) = .{},
    // Monotonic work budget bounding exponential `$ref` / `allOf` / `anyOf` expansion
    work_budget: usize = 0,

    fn chargeWork(self: *SchemaCompiler) SchemaError!void {
        return chargeWorkCounter(&self.work_budget);
    }

    fn allocRule(self: *SchemaCompiler) SchemaError!u32 {
        try self.chargeWork();
        return self.builder.newRule();
    }

    fn init(allocator: std.mem.Allocator, arena: std.mem.Allocator, root: std.json.Value) SchemaError!SchemaCompiler {
        var self = SchemaCompiler{
            .allocator = allocator,
            .arena = arena,
            .root = root,
            .builder = GrammarBuilder.init(allocator),
        };
        errdefer self.deinit();

        const ws_tid = try self.builder.addRegex(JSON_WS_REGEX);
        self.ws_rule = try self.builder.newRule();
        try self.builder.addProduction(self.ws_rule, &.{});
        try self.builder.addProduction(self.ws_rule, &.{.{ .terminal = ws_tid }});

        self.t_lbrace = try self.builder.addLiteral("{");
        self.t_rbrace = try self.builder.addLiteral("}");
        self.t_lbracket = try self.builder.addLiteral("[");
        self.t_rbracket = try self.builder.addLiteral("]");
        self.t_colon = try self.builder.addLiteral(":");
        self.t_comma = try self.builder.addLiteral(",");
        return self;
    }

    fn deinit(self: *SchemaCompiler) void {
        self.ref_cache.deinit(self.allocator);
        self.flat_ref_cache.deinit(self.allocator);
        self.flat_ref_in_progress.deinit(self.allocator);
        self.builder.deinit();
    }

    fn getAnyString(self: *SchemaCompiler) SchemaError!u32 {
        if (self.any_string_rule) |r| return r;
        const tid = try self.builder.addRegex(JSON_STRING_REGEX);
        const r = try self.builder.newRule();
        try self.builder.addProduction(r, &.{.{ .terminal = tid }});
        self.any_string_rule = r;
        return r;
    }

    fn getAnyInt(self: *SchemaCompiler) SchemaError!u32 {
        if (self.any_int_rule) |r| return r;
        const tid = try self.builder.addRegex(JSON_INT_REGEX);
        const r = try self.builder.newRule();
        try self.builder.addProduction(r, &.{.{ .terminal = tid }});
        self.any_int_rule = r;
        return r;
    }

    fn getAnyNum(self: *SchemaCompiler) SchemaError!u32 {
        if (self.any_num_rule) |r| return r;
        const tid = try self.builder.addRegex(JSON_NUM_REGEX);
        const r = try self.builder.newRule();
        try self.builder.addProduction(r, &.{.{ .terminal = tid }});
        self.any_num_rule = r;
        return r;
    }

    fn getAnyBool(self: *SchemaCompiler) SchemaError!u32 {
        if (self.any_bool_rule) |r| return r;
        const t_true = try self.builder.addLiteral("true");
        const t_false = try self.builder.addLiteral("false");
        const r = try self.builder.newRule();
        try self.builder.addProduction(r, &.{.{ .terminal = t_true }});
        try self.builder.addProduction(r, &.{.{ .terminal = t_false }});
        self.any_bool_rule = r;
        return r;
    }

    fn getAnyNull(self: *SchemaCompiler) SchemaError!u32 {
        if (self.any_null_rule) |r| return r;
        const t_null = try self.builder.addLiteral("null");
        const r = try self.builder.newRule();
        try self.builder.addProduction(r, &.{.{ .terminal = t_null }});
        self.any_null_rule = r;
        return r;
    }

    fn getAnyValue(self: *SchemaCompiler) SchemaError!u32 {
        if (self.any_value_rule) |r| return r;
        const r = try self.builder.newRule();
        self.any_value_rule = r;

        const r_obj = try self.getAnyObject();
        const r_arr = try self.getAnyArray();
        const r_str = try self.getAnyString();
        const r_num = try self.getAnyNum();
        const r_bool = try self.getAnyBool();
        const r_null = try self.getAnyNull();

        try self.builder.addProduction(r, &.{.{ .nonterminal = r_obj }});
        try self.builder.addProduction(r, &.{.{ .nonterminal = r_arr }});
        try self.builder.addProduction(r, &.{.{ .nonterminal = r_str }});
        try self.builder.addProduction(r, &.{.{ .nonterminal = r_num }});
        try self.builder.addProduction(r, &.{.{ .nonterminal = r_bool }});
        try self.builder.addProduction(r, &.{.{ .nonterminal = r_null }});
        return r;
    }

    fn getAnyObject(self: *SchemaCompiler) SchemaError!u32 {
        if (self.any_object_rule) |r| return r;
        const r = try self.builder.newRule();
        self.any_object_rule = r;

        const r_str = try self.getAnyString();
        const r_val = try self.getAnyValue();
        const r_pair = try self.builder.newRule();
        try self.builder.addProduction(r_pair, &.{
            .{ .nonterminal = r_str },
            .{ .nonterminal = self.ws_rule },
            .{ .terminal = self.t_colon },
            .{ .nonterminal = self.ws_rule },
            .{ .nonterminal = r_val },
        });

        const r_pairs = try self.builder.newRule();
        try self.builder.addProduction(r_pairs, &.{.{ .nonterminal = r_pair }});
        try self.builder.addProduction(r_pairs, &.{
            .{ .nonterminal = r_pairs },
            .{ .nonterminal = self.ws_rule },
            .{ .terminal = self.t_comma },
            .{ .nonterminal = self.ws_rule },
            .{ .nonterminal = r_pair },
        });

        try self.builder.addProduction(r, &.{
            .{ .terminal = self.t_lbrace },
            .{ .nonterminal = self.ws_rule },
            .{ .terminal = self.t_rbrace },
        });
        try self.builder.addProduction(r, &.{
            .{ .terminal = self.t_lbrace },
            .{ .nonterminal = self.ws_rule },
            .{ .nonterminal = r_pairs },
            .{ .nonterminal = self.ws_rule },
            .{ .terminal = self.t_rbrace },
        });
        return r;
    }

    fn getAnyArray(self: *SchemaCompiler) SchemaError!u32 {
        if (self.any_array_rule) |r| return r;
        const r = try self.builder.newRule();
        self.any_array_rule = r;

        const r_val = try self.getAnyValue();
        const r_elems = try self.builder.newRule();
        try self.builder.addProduction(r_elems, &.{.{ .nonterminal = r_val }});
        try self.builder.addProduction(r_elems, &.{
            .{ .nonterminal = r_elems },
            .{ .nonterminal = self.ws_rule },
            .{ .terminal = self.t_comma },
            .{ .nonterminal = self.ws_rule },
            .{ .nonterminal = r_val },
        });

        try self.builder.addProduction(r, &.{
            .{ .terminal = self.t_lbracket },
            .{ .nonterminal = self.ws_rule },
            .{ .terminal = self.t_rbracket },
        });
        try self.builder.addProduction(r, &.{
            .{ .terminal = self.t_lbracket },
            .{ .nonterminal = self.ws_rule },
            .{ .nonterminal = r_elems },
            .{ .nonterminal = self.ws_rule },
            .{ .terminal = self.t_rbracket },
        });
        return r;
    }

    fn compileConstValue(self: *SchemaCompiler, val: std.json.Value, depth: usize) SchemaError!u32 {
        if (depth > MAX_SCHEMA_DEPTH) return error.SchemaDepthExceeded;
        try self.chargeWork();

        const r = try self.builder.newRule();
        switch (val) {
            .null => {
                const t = try self.builder.addLiteral("null");
                try self.builder.addProduction(r, &.{.{ .terminal = t }});
            },
            .bool => |b| {
                const t = try self.builder.addLiteral(if (b) "true" else "false");
                try self.builder.addProduction(r, &.{.{ .terminal = t }});
            },
            .integer, .float, .number_string, .string => {
                var buf = std.ArrayListUnmanaged(u8){};
                try std.json.stringify(val, .{}, buf.writer(self.arena));
                const t = try self.builder.addLiteral(buf.items);
                try self.builder.addProduction(r, &.{.{ .terminal = t }});
            },
            .array => |arr| {
                var syms = std.ArrayListUnmanaged(Symbol){};
                try syms.append(self.arena, .{ .terminal = self.t_lbracket });
                try syms.append(self.arena, .{ .nonterminal = self.ws_rule });
                for (arr.items, 0..) |item, i| {
                    if (i > 0) {
                        try syms.append(self.arena, .{ .nonterminal = self.ws_rule });
                        try syms.append(self.arena, .{ .terminal = self.t_comma });
                        try syms.append(self.arena, .{ .nonterminal = self.ws_rule });
                    }
                    const ir = try self.compileConstValue(item, depth + 1);
                    try syms.append(self.arena, .{ .nonterminal = ir });
                }
                try syms.append(self.arena, .{ .nonterminal = self.ws_rule });
                try syms.append(self.arena, .{ .terminal = self.t_rbracket });
                try self.builder.addProduction(r, syms.items);
            },
            .object => |obj| {
                var syms = std.ArrayListUnmanaged(Symbol){};
                try syms.append(self.arena, .{ .terminal = self.t_lbrace });
                try syms.append(self.arena, .{ .nonterminal = self.ws_rule });
                var it = obj.iterator();
                var idx: usize = 0;
                while (it.next()) |e| {
                    if (idx > 0) {
                        try syms.append(self.arena, .{ .nonterminal = self.ws_rule });
                        try syms.append(self.arena, .{ .terminal = self.t_comma });
                        try syms.append(self.arena, .{ .nonterminal = self.ws_rule });
                    }
                    idx += 1;
                    var kbuf = std.ArrayListUnmanaged(u8){};
                    try std.json.stringify(std.json.Value{ .string = e.key_ptr.* }, .{}, kbuf.writer(self.arena));
                    const kt = try self.builder.addLiteral(kbuf.items);
                    try syms.append(self.arena, .{ .terminal = kt });
                    try syms.append(self.arena, .{ .nonterminal = self.ws_rule });
                    try syms.append(self.arena, .{ .terminal = self.t_colon });
                    try syms.append(self.arena, .{ .nonterminal = self.ws_rule });
                    const vr = try self.compileConstValue(e.value_ptr.*, depth + 1);
                    try syms.append(self.arena, .{ .nonterminal = vr });
                }
                try syms.append(self.arena, .{ .nonterminal = self.ws_rule });
                try syms.append(self.arena, .{ .terminal = self.t_rbrace });
                try self.builder.addProduction(r, syms.items);
            },
        }
        return r;
    }

    fn compileSchema(self: *SchemaCompiler, schema: std.json.Value, depth: usize) SchemaError!u32 {
        if (depth > MAX_SCHEMA_DEPTH) return error.SchemaDepthExceeded;
        try self.chargeWork();

        switch (schema) {
            .bool => |b| {
                if (b) return self.getAnyValue();
                return error.UnsatisfiableSchema;
            },
            .object => |obj| return self.compileObjectSchemaNode(obj, depth, null),
            else => return error.InvalidSchema,
        }
    }

    /// Follows `$ref` chains safely while detecting direct `$ref -> $ref` loops.
    fn resolveDirectRefChain(self: *SchemaCompiler, obj: std.json.ObjectMap, depth: usize) SchemaError!struct {
        target: std.json.Value,
        ref_key: []const u8,
        has_siblings: bool,
    } {
        const ref_v = obj.get("$ref").?;
        if (ref_v != .string) return error.InvalidSchema;
        const first_ref = ref_v.string;

        // Check whether outer object has sibling constraints besides $ref/$defs/metadata
        var has_siblings = false;
        var it = obj.iterator();
        while (it.next()) |e| {
            const k = e.key_ptr.*;
            if (!std.mem.eql(u8, k, "$ref") and
                !std.mem.eql(u8, k, "$defs") and
                !std.mem.eql(u8, k, "definitions") and
                !std.mem.eql(u8, k, "$schema") and
                !std.mem.eql(u8, k, "$id") and
                !std.mem.eql(u8, k, "title") and
                !std.mem.eql(u8, k, "description") and
                !std.mem.eql(u8, k, "default") and
                !std.mem.eql(u8, k, "examples"))
            {
                has_siblings = true;
                break;
            }
        }

        // Guard against direct `$ref -> $ref` cycles with no structural content
        var seen_hops: usize = 0;
        var cur_ref = first_ref;
        while (true) {
            const target = try resolveJsonPointer(self.arena, self.root, cur_ref);
            if (target == .object and target.object.get("$ref") != null and target.object.count() == 1) {
                const nxt = target.object.get("$ref").?;
                if (nxt != .string) return error.InvalidSchema;
                seen_hops += 1;
                if (seen_hops > MAX_SCHEMA_DEPTH or std.mem.eql(u8, nxt.string, first_ref)) {
                    return error.CyclicSchemaRef;
                }
                cur_ref = nxt.string;
                continue;
            }
            if (depth + seen_hops > MAX_SCHEMA_DEPTH) return error.SchemaDepthExceeded;
            return .{ .target = target, .ref_key = cur_ref, .has_siblings = has_siblings };
        }
    }

    fn compileObjectSchemaNode(
        self: *SchemaCompiler,
        obj: std.json.ObjectMap,
        depth: usize,
        preallocated_rule: ?u32,
    ) SchemaError!u32 {
        if (depth > MAX_SCHEMA_DEPTH) return error.SchemaDepthExceeded;
        try self.chargeWork();

        // 1. Handle `$ref`
        if (obj.get("$ref") != null) {
            const resolved = try self.resolveDirectRefChain(obj, depth);
            if (!resolved.has_siblings) {
                if (self.ref_cache.get(resolved.ref_key)) |cached_rule| {
                    if (preallocated_rule) |pr| {
                        try self.builder.addProduction(pr, &.{.{ .nonterminal = cached_rule }});
                        return pr;
                    }
                    return cached_rule;
                }
                // Reserve rule ID before recursing so self-recursive `$ref`s become recursive CFG rules.
                const r = preallocated_rule orelse try self.builder.newRule();
                const key_copy = try self.arena.dupe(u8, resolved.ref_key);
                try self.ref_cache.put(self.allocator, key_copy, r);

                switch (resolved.target) {
                    .bool => |b| {
                        if (!b) return error.UnsatisfiableSchema;
                        const any_r = try self.getAnyValue();
                        try self.builder.addProduction(r, &.{.{ .nonterminal = any_r }});
                    },
                    .object => |tobj| {
                        _ = try self.compileObjectSchemaNode(tobj, depth + 1, r);
                    },
                    else => return error.InvalidSchema,
                }
                return r;
            } else {
                // `$ref` with sibling constraints (draft-2020-12): merge target with siblings
                if (resolved.target == .bool) {
                    if (!resolved.target.bool) return error.UnsatisfiableSchema;
                    var stripped = std.json.ObjectMap.init(self.arena);
                    var it = obj.iterator();
                    while (it.next()) |e| {
                        if (!std.mem.eql(u8, e.key_ptr.*, "$ref")) try stripped.put(e.key_ptr.*, e.value_ptr.*);
                    }
                    return self.compileObjectSchemaNode(stripped, depth + 1, preallocated_rule);
                }
                if (resolved.target != .object) return error.InvalidSchema;
                var stripped = std.json.ObjectMap.init(self.arena);
                var it = obj.iterator();
                while (it.next()) |e| {
                    if (!std.mem.eql(u8, e.key_ptr.*, "$ref")) try stripped.put(e.key_ptr.*, e.value_ptr.*);
                }
                const merged = try mergeSchemaObjects(self.arena, self.root, resolved.target.object, stripped, depth + 1, &self.work_budget);
                return self.compileObjectSchemaNode(merged, depth + 1, preallocated_rule);
            }
        }

        // 2. Handle `allOf`: merge all subschemas + outer object constraints
        if (obj.get("allOf")) |all_v| {
            if (all_v != .array or all_v.array.items.len == 0) return error.InvalidSchema;
            var acc = std.json.ObjectMap.init(self.arena);
            var oit = obj.iterator();
            while (oit.next()) |e| {
                if (!std.mem.eql(u8, e.key_ptr.*, "allOf")) try acc.put(e.key_ptr.*, e.value_ptr.*);
            }

            var deferred_union_branches: ?[]const std.json.Value = null;
            for (all_v.array.items) |sub_raw| {
                const sub = try self.resolveAndFlattenSimpleRef(sub_raw, depth + 1);
                switch (sub) {
                    .bool => |b| if (!b) return error.UnsatisfiableSchema,
                    .object => |sobj| {
                        // Recursively flatten nested allOf inside inline branch
                        const flat = if (sobj.get("allOf") != null)
                            try self.flattenAllOf(sobj, depth + 1)
                        else
                            sobj;
                        if (flat.get("anyOf") orelse flat.get("oneOf")) |uv| {
                            if (uv == .array and deferred_union_branches == null) {
                                deferred_union_branches = uv.array.items;
                                // Merge non-union siblings of `flat` into `acc`
                                var clean_flat = std.json.ObjectMap.init(self.arena);
                                var fit = flat.iterator();
                                while (fit.next()) |fe| {
                                    if (!std.mem.eql(u8, fe.key_ptr.*, "anyOf") and !std.mem.eql(u8, fe.key_ptr.*, "oneOf")) {
                                        try clean_flat.put(fe.key_ptr.*, fe.value_ptr.*);
                                    }
                                }
                                acc = try mergeSchemaObjects(self.arena, self.root, acc, clean_flat, depth + 1, &self.work_budget);
                                continue;
                            }
                        }
                        acc = try mergeSchemaObjects(self.arena, self.root, acc, flat, depth + 1, &self.work_budget);
                    },
                    else => return error.InvalidSchema,
                }
            }

            if (deferred_union_branches) |branches| {
                const r = preallocated_rule orelse try self.builder.newRule();
                var added: usize = 0;
                for (branches) |br_raw| {
                    const br = try self.resolveAndFlattenSimpleRef(br_raw, depth + 1);
                    if (br == .bool) {
                        if (!br.bool) continue;
                        const sub_r = self.compileObjectSchemaNode(acc, depth + 1, null) catch |err| switch (err) {
                            error.UnsatisfiableSchema => continue,
                            else => return err,
                        };
                        try self.builder.addProduction(r, &.{.{ .nonterminal = sub_r }});
                        added += 1;
                    } else if (br == .object) {
                        const flat_br = if (br.object.get("allOf") != null)
                            try self.flattenAllOf(br.object, depth + 1)
                        else
                            br.object;
                        const merged_br = mergeSchemaObjects(self.arena, self.root, acc, flat_br, depth + 1, &self.work_budget) catch |err| switch (err) {
                            error.UnsatisfiableSchema => continue,
                            else => return err,
                        };
                        const sub_r = self.compileObjectSchemaNode(merged_br, depth + 1, null) catch |err| switch (err) {
                            error.UnsatisfiableSchema => continue,
                            else => return err,
                        };
                        try self.builder.addProduction(r, &.{.{ .nonterminal = sub_r }});
                        added += 1;
                    } else {
                        return error.InvalidSchema;
                    }
                }
                if (added == 0) return error.UnsatisfiableSchema;
                return r;
            }
            return self.compileObjectSchemaNode(acc, depth + 1, preallocated_rule);
        }

        // 3. Handle `anyOf` / `oneOf`
        if (obj.get("anyOf") orelse obj.get("oneOf")) |union_v| {
            if (union_v != .array or union_v.array.items.len == 0) return error.InvalidSchema;
            const r = preallocated_rule orelse try self.builder.newRule();

            // Check if outer object has sibling constraints to merge into each branch
            var outer_base = std.json.ObjectMap.init(self.arena);
            var has_outer = false;
            var oit = obj.iterator();
            while (oit.next()) |e| {
                const k = e.key_ptr.*;
                if (!std.mem.eql(u8, k, "anyOf") and !std.mem.eql(u8, k, "oneOf") and
                    !std.mem.eql(u8, k, "$defs") and !std.mem.eql(u8, k, "definitions") and
                    !std.mem.eql(u8, k, "title") and !std.mem.eql(u8, k, "description") and
                    !std.mem.eql(u8, k, "default") and !std.mem.eql(u8, k, "$schema") and
                    !std.mem.eql(u8, k, "$id"))
                {
                    try outer_base.put(k, e.value_ptr.*);
                    has_outer = true;
                }
            }

            var added: usize = 0;
            for (union_v.array.items) |br| {
                if (has_outer and br == .object) {
                    const br_d = try self.resolveAndFlattenSimpleRef(br, depth + 1);
                    if (br_d == .object) {
                        const flat_br = if (br_d.object.get("allOf") != null)
                            try self.flattenAllOf(br_d.object, depth + 1)
                        else
                            br_d.object;
                        const merged = mergeSchemaObjects(self.arena, self.root, outer_base, flat_br, depth + 1, &self.work_budget) catch |err| switch (err) {
                            error.UnsatisfiableSchema => continue,
                            else => return err,
                        };
                        const sr = self.compileObjectSchemaNode(merged, depth + 1, null) catch |err| switch (err) {
                            error.UnsatisfiableSchema => continue,
                            else => return err,
                        };
                        try self.builder.addProduction(r, &.{.{ .nonterminal = sr }});
                        added += 1;
                        continue;
                    }
                }
                const sr = self.compileSchema(br, depth + 1) catch |err| switch (err) {
                    error.UnsatisfiableSchema => continue,
                    else => return err,
                };
                try self.builder.addProduction(r, &.{.{ .nonterminal = sr }});
                added += 1;
            }
            if (added == 0) return error.UnsatisfiableSchema;
            return r;
        }

        // 4. Handle `const`
        if (obj.get("const")) |cv| {
            const cr = try self.compileConstValue(cv, depth + 1);
            if (preallocated_rule) |pr| {
                try self.builder.addProduction(pr, &.{.{ .nonterminal = cr }});
                return pr;
            }
            return cr;
        }

        // 5. Handle `enum`
        if (obj.get("enum")) |ev| {
            if (ev != .array or ev.array.items.len == 0) return error.UnsatisfiableSchema;
            const r = preallocated_rule orelse try self.builder.newRule();
            for (ev.array.items) |item| {
                const ir = try self.compileConstValue(item, depth + 1);
                try self.builder.addProduction(r, &.{.{ .nonterminal = ir }});
            }
            return r;
        }

        // 6. Determine allowed JSON types
        var types = TypeMask{};
        if (obj.get("type")) |tv| {
            types = try TypeMask.fromValue(tv);
        } else {
            // Infer type if structural keywords are present, else allow any JSON value
            const has_obj_kw = obj.get("properties") != null or obj.get("required") != null or
                obj.get("additionalProperties") != null or obj.get("patternProperties") != null;
            const has_arr_kw = obj.get("items") != null or obj.get("prefixItems") != null or
                obj.get("minItems") != null or obj.get("maxItems") != null;
            const has_str_kw = obj.get("pattern") != null or obj.get("minLength") != null or obj.get("maxLength") != null;
            const has_num_kw = obj.get("minimum") != null or obj.get("maximum") != null or
                obj.get("exclusiveMinimum") != null or obj.get("exclusiveMaximum") != null;

            if (has_obj_kw) types.object = true;
            if (has_arr_kw) types.array = true;
            if (has_str_kw) types.string = true;
            if (has_num_kw) types.number = true;
            if (types.isEmpty()) types = TypeMask.all();
        }

        // Count active branches
        var branch_rules = std.ArrayListUnmanaged(u32){};

        if (types.object) {
            try branch_rules.append(self.arena, try self.compileTypedObject(obj, depth));
        }
        if (types.array) {
            try branch_rules.append(self.arena, try self.compileTypedArray(obj, depth));
        }
        if (types.string) {
            try branch_rules.append(self.arena, try self.compileTypedString(obj));
        }
        if (types.number) {
            try branch_rules.append(self.arena, try self.compileTypedNumber(obj, false));
        } else if (types.integer) {
            try branch_rules.append(self.arena, try self.compileTypedNumber(obj, true));
        }
        if (types.boolean) {
            try branch_rules.append(self.arena, try self.getAnyBool());
        }
        if (types.null_t) {
            try branch_rules.append(self.arena, try self.getAnyNull());
        }

        if (branch_rules.items.len == 0) return error.UnsatisfiableSchema;

        if (preallocated_rule) |pr| {
            for (branch_rules.items) |br| {
                try self.builder.addProduction(pr, &.{.{ .nonterminal = br }});
            }
            return pr;
        }
        if (branch_rules.items.len == 1) return branch_rules.items[0];

        const r = try self.builder.newRule();
        for (branch_rules.items) |br| {
            try self.builder.addProduction(r, &.{.{ .nonterminal = br }});
        }
        return r;
    }

    /// Resolves a bare `{"$ref": "..."}` and memoizes its flattened result so shared `$defs`
    /// do not re-run `flattenAllOf` and burn work budget redundantly.
    fn resolveAndFlattenSimpleRef(self: *SchemaCompiler, val: std.json.Value, depth: usize) SchemaError!std.json.Value {
        if (depth > MAX_SCHEMA_DEPTH) return error.SchemaDepthExceeded;
        if (val == .object and val.object.get("$ref") != null and val.object.count() == 1) {
            const ref_v = val.object.get("$ref").?;
            if (ref_v != .string) return error.InvalidSchema;
            if (self.flat_ref_cache.get(ref_v.string)) |cached| {
                return cached;
            }
            const resolved = try self.resolveDirectRefChain(val.object, depth);
            if (self.flat_ref_cache.get(resolved.ref_key)) |cached| {
                return cached;
            }
            if (self.flat_ref_in_progress.contains(resolved.ref_key)) {
                return error.CyclicSchemaRef;
            }
            const key_copy = try self.arena.dupe(u8, resolved.ref_key);
            try self.flat_ref_in_progress.put(self.allocator, key_copy, {});
            defer _ = self.flat_ref_in_progress.remove(key_copy);

            const flattened: std.json.Value = switch (resolved.target) {
                .object => |tobj| .{ .object = try self.flattenAllOf(tobj, depth) },
                else => resolved.target,
            };
            try self.flat_ref_cache.put(self.allocator, key_copy, flattened);
            if (!std.mem.eql(u8, ref_v.string, resolved.ref_key)) {
                const orig_copy = try self.arena.dupe(u8, ref_v.string);
                try self.flat_ref_cache.put(self.allocator, orig_copy, flattened);
            }
            return flattened;
        }
        return val;
    }

    fn flattenAllOf(self: *SchemaCompiler, obj: std.json.ObjectMap, depth: usize) SchemaError!std.json.ObjectMap {
        if (depth > MAX_SCHEMA_DEPTH) return error.SchemaDepthExceeded;
        try self.chargeWork();
        if (obj.get("allOf")) |all_v| {
            if (all_v != .array) return error.InvalidSchema;
            var acc = std.json.ObjectMap.init(self.arena);
            var it = obj.iterator();
            while (it.next()) |e| {
                if (!std.mem.eql(u8, e.key_ptr.*, "allOf")) try acc.put(e.key_ptr.*, e.value_ptr.*);
            }
            for (all_v.array.items) |sub_raw| {
                const sub = try self.resolveAndFlattenSimpleRef(sub_raw, depth + 1);
                if (sub == .object) {
                    const flat = if (sub.object.get("allOf") != null)
                        try self.flattenAllOf(sub.object, depth + 1)
                    else
                        sub.object;
                    acc = try mergeSchemaObjects(self.arena, self.root, acc, flat, depth + 1, &self.work_budget);
                } else if (sub == .bool and !sub.bool) {
                    return error.UnsatisfiableSchema;
                }
            }
            return acc;
        }
        return obj;
    }

    fn compileTypedString(self: *SchemaCompiler, obj: std.json.ObjectMap) SchemaError!u32 {
        const pat_opt: ?[]const u8 = if (obj.get("pattern")) |pv| blk: {
            if (pv != .string) return error.InvalidSchema;
            break :blk pv.string;
        } else null;

        const min_len: ?u32 = if (obj.get("minLength")) |mv|
            (jsonValueToU32(mv) orelse return error.InvalidSchema)
        else
            null;
        const max_len: ?u32 = if (obj.get("maxLength")) |mv|
            (jsonValueToU32(mv) orelse return error.InvalidSchema)
        else
            null;

        if (min_len != null and max_len != null and min_len.? > max_len.?) {
            return error.UnsatisfiableSchema;
        }

        if (pat_opt == null and min_len == null and max_len == null) {
            return self.getAnyString();
        }

        if (pat_opt == null) {
            const len_pat = try buildLengthBoundedStringRegex(self.allocator, min_len, max_len);
            defer self.allocator.free(len_pat);
            const tid = try self.builder.addRegex(len_pat);
            const r = try self.builder.newRule();
            try self.builder.addProduction(r, &.{.{ .terminal = tid }});
            return r;
        }

        // Exact JSON-safe pattern (intersected with JSON string syntax and optional minLength/maxLength)
        const quoted_pat = try buildQuotedPatternRegex(self.allocator, pat_opt.?);
        defer self.allocator.free(quoted_pat);

        const len_pat = try buildLengthBoundedStringRegex(self.allocator, min_len, max_len);
        defer self.allocator.free(len_pat);

        var inter_rx = try rx_mod.CompiledRegex.compileIntersection(self.allocator, quoted_pat, len_pat);
        if (inter_rx.startState() == rx_mod.DEAD_STATE) {
            inter_rx.deinit();
            return error.UnsatisfiableSchema;
        }
        const tid = try self.builder.addCompiledRegex(inter_rx);
        const r = try self.builder.newRule();
        try self.builder.addProduction(r, &.{.{ .terminal = tid }});
        return r;
    }

    fn compileTypedNumber(self: *SchemaCompiler, obj: std.json.ObjectMap, is_integer: bool) SchemaError!u32 {
        var bounds = NumBounds{};
        if (obj.get("minimum")) |v| {
            const fv = jsonValueToF64(v) orelse return error.InvalidSchema;
            bounds.applyMin(fv, false);
        }
        if (obj.get("maximum")) |v| {
            const fv = jsonValueToF64(v) orelse return error.InvalidSchema;
            bounds.applyMax(fv, false);
        }
        if (obj.get("exclusiveMinimum")) |v| {
            switch (v) {
                .bool => |b| {
                    // Draft-04 boolean exclusiveMinimum modifies `minimum`
                    if (b and bounds.min != null) bounds.min_excl = true;
                },
                else => {
                    const fv = jsonValueToF64(v) orelse return error.InvalidSchema;
                    bounds.applyMin(fv, true);
                },
            }
        }
        if (obj.get("exclusiveMaximum")) |v| {
            switch (v) {
                .bool => |b| {
                    if (b and bounds.max != null) bounds.max_excl = true;
                },
                else => {
                    const fv = jsonValueToF64(v) orelse return error.InvalidSchema;
                    bounds.applyMax(fv, true);
                },
            }
        }

        if (!bounds.hasAny()) {
            return if (is_integer) self.getAnyInt() else self.getAnyNum();
        }

        const pat = if (is_integer) blk: {
            const ib = try bounds.toIntBounds();
            break :blk try buildIntRangeRegex(self.allocator, ib.min, ib.max);
        } else try buildNumberRangeRegex(self.allocator, bounds);
        defer self.allocator.free(pat);

        const tid = try self.builder.addRegex(pat);
        const r = try self.builder.newRule();
        try self.builder.addProduction(r, &.{.{ .terminal = tid }});
        return r;
    }

    fn compileTypedObject(self: *SchemaCompiler, obj: std.json.ObjectMap, depth: usize) SchemaError!u32 {
        const props_opt = obj.get("properties");
        const pat_props_opt = obj.get("patternProperties");
        const add_props_opt = obj.get("additionalProperties");
        const req_opt = obj.get("required");

        const has_props = props_opt != null and props_opt.? == .object and props_opt.?.object.count() > 0;
        const has_pat_props = pat_props_opt != null and pat_props_opt.? == .object and pat_props_opt.?.object.count() > 0;
        const has_req = req_opt != null and req_opt.? == .array and req_opt.?.array.items.len > 0;

        // Fast path: unconstrained `{"type": "object"}`
        if (!has_props and !has_pat_props and !has_req) {
            if (add_props_opt == null or (add_props_opt.? == .bool and add_props_opt.?.bool)) {
                return self.getAnyObject();
            }
            if (add_props_opt.? == .bool and !add_props_opt.?.bool) {
                // Only empty object `{}` allowed
                const r = try self.builder.newRule();
                try self.builder.addProduction(r, &.{
                    .{ .terminal = self.t_lbrace },
                    .{ .nonterminal = self.ws_rule },
                    .{ .terminal = self.t_rbrace },
                });
                return r;
            }
        }

        // Collect declared properties + any required keys absent from `properties`
        const PropItem = struct {
            name: []const u8,
            rule: u32,
            required: bool,
        };
        var prop_items = std.ArrayListUnmanaged(PropItem){};

        var req_set = std.StringHashMapUnmanaged(void){};
        if (req_opt) |rv| {
            if (rv != .array) return error.InvalidSchema;
            for (rv.array.items) |it| {
                if (it != .string) return error.InvalidSchema;
                try req_set.put(self.arena, it.string, {});
            }
        }

        if (props_opt) |pv| {
            if (pv != .object) return error.InvalidSchema;
            var pit = pv.object.iterator();
            while (pit.next()) |pe| {
                const pname = pe.key_ptr.*;
                const is_req = req_set.contains(pname);
                const val_rule = try self.compileSchema(pe.value_ptr.*, depth + 1);
                const pair_rule = try self.makeNamedPairRule(pname, val_rule);
                try prop_items.append(self.arena, .{
                    .name = pname,
                    .rule = pair_rule,
                    .required = is_req,
                });
            }
        }

        // Any required key missing from `properties`: allow value matching `additionalProperties` or any value
        if (req_opt) |rv| {
            for (rv.array.items) |it| {
                const rname = it.string;
                var found = false;
                for (prop_items.items) |pi| {
                    if (std.mem.eql(u8, pi.name, rname)) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    const val_rule = if (add_props_opt) |ap| blk: {
                        if (ap == .bool and !ap.bool) return error.UnsatisfiableSchema;
                        if (ap == .object) break :blk try self.compileSchema(ap, depth + 1);
                        break :blk try self.getAnyValue();
                    } else try self.getAnyValue();
                    const pair_rule = try self.makeNamedPairRule(rname, val_rule);
                    try prop_items.append(self.arena, .{
                        .name = rname,
                        .rule = pair_rule,
                        .required = true,
                    });
                }
            }
        }

        // Build extra-property rule for `patternProperties` and/or `additionalProperties`
        var extra_pair_rule: ?u32 = null;
        {
            var extra_branches = std.ArrayListUnmanaged(u32){};

            if (pat_props_opt) |ppv| {
                if (ppv != .object) return error.InvalidSchema;
                var ppit = ppv.object.iterator();
                while (ppit.next()) |ppe| {
                    const key_pat = try buildQuotedPatternRegex(self.arena, ppe.key_ptr.*);
                    var key_rx = try rx_mod.CompiledRegex.compileIntersection(self.allocator, key_pat, JSON_STRING_REGEX);
                    if (key_rx.startState() == rx_mod.DEAD_STATE) {
                        key_rx.deinit();
                        continue;
                    }
                    const key_tid = try self.builder.addCompiledRegex(key_rx);
                    const val_rule = try self.compileSchema(ppe.value_ptr.*, depth + 1);
                    const pr = try self.allocRule();
                    try self.builder.addProduction(pr, &.{
                        .{ .terminal = key_tid },
                        .{ .nonterminal = self.ws_rule },
                        .{ .terminal = self.t_colon },
                        .{ .nonterminal = self.ws_rule },
                        .{ .nonterminal = val_rule },
                    });
                    try extra_branches.append(self.arena, pr);
                }
            }

            // Default additionalProperties in JSON Schema is `true` when omitted
            const allow_add = if (add_props_opt) |ap|
                !(ap == .bool and !ap.bool)
            else
                true;

            if (allow_add) {
                const add_val_rule = if (add_props_opt) |ap| blk: {
                    if (ap == .object) break :blk try self.compileSchema(ap, depth + 1);
                    if (ap == .bool) break :blk try self.getAnyValue();
                    return error.InvalidSchema;
                } else try self.getAnyValue();
                const key_str_rule = try self.getAnyString();
                const pr = try self.allocRule();
                try self.builder.addProduction(pr, &.{
                    .{ .nonterminal = key_str_rule },
                    .{ .nonterminal = self.ws_rule },
                    .{ .terminal = self.t_colon },
                    .{ .nonterminal = self.ws_rule },
                    .{ .nonterminal = add_val_rule },
                });
                try extra_branches.append(self.arena, pr);
            }

            if (extra_branches.items.len == 1) {
                extra_pair_rule = extra_branches.items[0];
            } else if (extra_branches.items.len > 1) {
                const er = try self.allocRule();
                for (extra_branches.items) |eb| {
                    try self.builder.addProduction(er, &.{.{ .nonterminal = eb }});
                }
                extra_pair_rule = er;
            }
        }

        // Linear O(N) comma-exact property chain (`tail_started[i]`, `tail_empty[i]`)
        var tail_started = try self.allocRule();
        var tail_empty = try self.allocRule();

        if (extra_pair_rule) |ep| {
            // tail_started -> ε | tail_started "," ep (left-recursive O(1) depth)
            try self.builder.addProduction(tail_started, &.{});
            try self.builder.addProduction(tail_started, &.{
                .{ .nonterminal = tail_started },
                .{ .nonterminal = self.ws_rule },
                .{ .terminal = self.t_comma },
                .{ .nonterminal = self.ws_rule },
                .{ .nonterminal = ep },
            });
            // tail_empty -> ε | ep tail_started
            try self.builder.addProduction(tail_empty, &.{});
            try self.builder.addProduction(tail_empty, &.{
                .{ .nonterminal = ep },
                .{ .nonterminal = tail_started },
            });
        } else {
            try self.builder.addProduction(tail_started, &.{});
            try self.builder.addProduction(tail_empty, &.{});
        }

        var idx = prop_items.items.len;
        while (idx > 0) {
            idx -= 1;
            const p = prop_items.items[idx];
            const next_started = tail_started;
            const next_empty = tail_empty;

            tail_started = try self.allocRule();
            tail_empty = try self.allocRule();

            // Emitting p after previous property -> needs leading comma
            try self.builder.addProduction(tail_started, &.{
                .{ .nonterminal = self.ws_rule },
                .{ .terminal = self.t_comma },
                .{ .nonterminal = self.ws_rule },
                .{ .nonterminal = p.rule },
                .{ .nonterminal = next_started },
            });
            // Emitting p as first property -> no leading comma
            try self.builder.addProduction(tail_empty, &.{
                .{ .nonterminal = p.rule },
                .{ .nonterminal = next_started },
            });

            if (!p.required) {
                try self.builder.addProduction(tail_started, &.{.{ .nonterminal = next_started }});
                try self.builder.addProduction(tail_empty, &.{.{ .nonterminal = next_empty }});
            }
        }

        const obj_rule = try self.allocRule();
        try self.builder.addProduction(obj_rule, &.{
            .{ .terminal = self.t_lbrace },
            .{ .nonterminal = self.ws_rule },
            .{ .nonterminal = tail_empty },
            .{ .nonterminal = self.ws_rule },
            .{ .terminal = self.t_rbrace },
        });
        return obj_rule;
    }

    fn makeNamedPairRule(self: *SchemaCompiler, name: []const u8, val_rule: u32) SchemaError!u32 {
        var kbuf = std.ArrayListUnmanaged(u8){};
        try std.json.stringify(std.json.Value{ .string = name }, .{}, kbuf.writer(self.arena));
        const key_tid = try self.builder.addLiteral(kbuf.items);
        const r = try self.allocRule();
        try self.builder.addProduction(r, &.{
            .{ .terminal = key_tid },
            .{ .nonterminal = self.ws_rule },
            .{ .terminal = self.t_colon },
            .{ .nonterminal = self.ws_rule },
            .{ .nonterminal = val_rule },
        });
        return r;
    }

    fn compileTypedArray(self: *SchemaCompiler, obj: std.json.ObjectMap, depth: usize) SchemaError!u32 {
        const min_items: u32 = if (obj.get("minItems")) |mv|
            (jsonValueToU32(mv) orelse return error.InvalidSchema)
        else
            0;
        const max_items_opt: ?u32 = if (obj.get("maxItems")) |mv|
            (jsonValueToU32(mv) orelse return error.InvalidSchema)
        else
            null;

        if (min_items > MAX_ITEMS_BOUND) return error.SchemaComplexityExceeded;
        if (max_items_opt) |mx| {
            if (mx < min_items) return error.UnsatisfiableSchema;
            if (mx > MAX_ITEMS_BOUND) return error.SchemaComplexityExceeded;
        }

        // Parse prefixItems (draft-2020-12) or tuple items: [...] (draft-07)
        var prefix_rules = std.ArrayListUnmanaged(u32){};

        var tail_item_rule: ?u32 = null; // null means no additional items allowed beyond prefixItems
        var tail_allowed = true;

        if (obj.get("prefixItems")) |piv| {
            if (piv != .array) return error.InvalidSchema;
            for (piv.array.items) |it| {
                try prefix_rules.append(self.arena, try self.compileSchema(it, depth + 1));
            }
            if (obj.get("items")) |iv| {
                if (iv == .bool and !iv.bool) {
                    tail_allowed = false;
                } else {
                    tail_item_rule = try self.compileSchema(iv, depth + 1);
                }
            } else {
                tail_item_rule = try self.getAnyValue();
            }
        } else if (obj.get("items")) |iv| {
            if (iv == .array) {
                for (iv.array.items) |it| {
                    try prefix_rules.append(self.arena, try self.compileSchema(it, depth + 1));
                }
                if (obj.get("additionalItems")) |aiv| {
                    if (aiv == .bool and !aiv.bool) {
                        tail_allowed = false;
                    } else {
                        tail_item_rule = try self.compileSchema(aiv, depth + 1);
                    }
                } else {
                    tail_item_rule = try self.getAnyValue();
                }
            } else if (iv == .bool and !iv.bool) {
                tail_allowed = false;
            } else {
                tail_item_rule = try self.compileSchema(iv, depth + 1);
            }
        } else {
            tail_item_rule = try self.getAnyValue();
        }

        // Compute effective max items if tail is disallowed
        const eff_max: ?u32 = if (!tail_allowed) blk: {
            const p_len: u32 = @intCast(prefix_rules.items.len);
            if (max_items_opt) |mx| break :blk @min(mx, p_len);
            break :blk p_len;
        } else max_items_opt;

        if (eff_max) |mx| {
            if (mx < min_items) return error.UnsatisfiableSchema;
        }

        // Fast path: unconstrained `{"type": "array"}` with no bounds/prefix/item schema
        if (prefix_rules.items.len == 0 and min_items == 0 and eff_max == null and obj.get("items") == null) {
            return self.getAnyArray();
        }

        // Build exact positional array grammar:
        // fixed positions 0 .. fixed_n - 1, plus optional unbounded tail `tail_rest` when eff_max == null
        const p_len: u32 = @intCast(prefix_rules.items.len);
        const fixed_n: u32 = if (eff_max) |mx| mx else @max(p_len, min_items);

        // Rule `tail_after_k` represents items from index k onwards (preceded by comma if k > 0)
        var tail_rule = try self.allocRule();
        if (eff_max == null and tail_allowed) {
            const tr = tail_item_rule.?;
            if (fixed_n == 0) {
                // Can start from empty (first item has no comma, subsequent items have comma)
                const more_after_one = try self.allocRule();
                try self.builder.addProduction(more_after_one, &.{});
                try self.builder.addProduction(more_after_one, &.{
                    .{ .nonterminal = more_after_one },
                    .{ .nonterminal = self.ws_rule },
                    .{ .terminal = self.t_comma },
                    .{ .nonterminal = self.ws_rule },
                    .{ .nonterminal = tr },
                });
                try self.builder.addProduction(tail_rule, &.{});
                try self.builder.addProduction(tail_rule, &.{
                    .{ .nonterminal = tr },
                    .{ .nonterminal = more_after_one },
                });
            } else {
                // Already emitted >= 1 item, so any further tail item starts with ","
                try self.builder.addProduction(tail_rule, &.{});
                try self.builder.addProduction(tail_rule, &.{
                    .{ .nonterminal = tail_rule },
                    .{ .nonterminal = self.ws_rule },
                    .{ .terminal = self.t_comma },
                    .{ .nonterminal = self.ws_rule },
                    .{ .nonterminal = tr },
                });
            }
        } else {
            try self.builder.addProduction(tail_rule, &.{});
        }

        var pos = fixed_n;
        while (pos > 0) {
            pos -= 1;
            const elem_rule = if (pos < p_len) prefix_rules.items[pos] else tail_item_rule.?;
            const next_tail = tail_rule;
            tail_rule = try self.allocRule();

            if (pos == 0) {
                try self.builder.addProduction(tail_rule, &.{
                    .{ .nonterminal = elem_rule },
                    .{ .nonterminal = next_tail },
                });
            } else {
                try self.builder.addProduction(tail_rule, &.{
                    .{ .nonterminal = self.ws_rule },
                    .{ .terminal = self.t_comma },
                    .{ .nonterminal = self.ws_rule },
                    .{ .nonterminal = elem_rule },
                    .{ .nonterminal = next_tail },
                });
            }

            // If pos >= min_items, array may stop before emitting element `pos`
            if (pos >= min_items) {
                try self.builder.addProduction(tail_rule, &.{});
            }
        }

        const arr_rule = try self.allocRule();
        try self.builder.addProduction(arr_rule, &.{
            .{ .terminal = self.t_lbracket },
            .{ .nonterminal = self.ws_rule },
            .{ .nonterminal = tail_rule },
            .{ .nonterminal = self.ws_rule },
            .{ .terminal = self.t_rbracket },
        });
        return arr_rule;
    }
};

// =============================================================================
// 6. Public Entrypoints
// =============================================================================

/// Compiles `response_format: {"type": "json_object"}` into a `CompiledGrammar`.
pub fn compileJsonObject(allocator: std.mem.Allocator) SchemaError!CompiledGrammar {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();

    var compiler = try SchemaCompiler.init(allocator, arena_state.allocator(), .null);
    defer compiler.deinit();

    const obj_rule = try compiler.getAnyObject();
    const root_rule = try compiler.builder.newRule();
    try compiler.builder.addProduction(root_rule, &.{
        .{ .nonterminal = compiler.ws_rule },
        .{ .nonterminal = obj_rule },
        .{ .nonterminal = compiler.ws_rule },
    });
    compiler.builder.setStartRule(root_rule);
    return compiler.builder.build();
}

/// Compiles an already-parsed JSON Schema `std.json.Value` into a `CompiledGrammar`.
pub fn compileJsonSchemaValue(allocator: std.mem.Allocator, root_schema: std.json.Value) SchemaError!CompiledGrammar {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();

    var compiler = try SchemaCompiler.init(allocator, arena_state.allocator(), root_schema);
    defer compiler.deinit();

    const body_rule = try compiler.compileSchema(root_schema, 0);
    const root_rule = try compiler.builder.newRule();
    try compiler.builder.addProduction(root_rule, &.{
        .{ .nonterminal = compiler.ws_rule },
        .{ .nonterminal = body_rule },
        .{ .nonterminal = compiler.ws_rule },
    });
    compiler.builder.setStartRule(root_rule);
    return compiler.builder.build();
}

/// Parses and compiles a JSON Schema string into a `CompiledGrammar`.
pub fn compileJsonSchema(allocator: std.mem.Allocator, schema_json: []const u8) SchemaError!CompiledGrammar {
    if (schema_json.len == 0) return error.InvalidJson;
    if (schema_json.len > MAX_SCHEMA_JSON_BYTES) return error.SchemaTooLarge;
    if (!validateJsonNestingDepth(schema_json, MAX_JSON_NESTING_DEPTH)) return error.InvalidJson;

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, schema_json, .{}) catch {
        return error.InvalidJson;
    };
    defer parsed.deinit();

    return compileJsonSchemaValue(allocator, parsed.value);
}

// =============================================================================
// 7. Unit Tests
// =============================================================================

test "grammar_json_schema: compileJsonObject accepts arbitrary nested objects and rejects non-objects" {
    const alloc = std.testing.allocator;
    var g = try compileJsonObject(alloc);
    defer g.deinit();

    try std.testing.expect(try g.fullMatch("{}"));
    try std.testing.expect(try g.fullMatch("{\"a\": 1, \"b\": [true, null, {\"nested\": \"ok\\n\"}]}"));
    try std.testing.expect(!try g.fullMatch("[1, 2, 3]"));
    try std.testing.expect(!try g.fullMatch("\"just a string\""));
    try std.testing.expect(!try g.fullMatch("{\"a\": 1,}"));
}

test "grammar_json_schema: properties, required, optional, additionalProperties, patternProperties" {
    const alloc = std.testing.allocator;
    const schema =
        \\{
        \\  "type": "object",
        \\  "properties": {
        \\    "id": {"type": "integer", "minimum": 1, "maximum": 999},
        \\    "tag": {"type": ["string", "null"]},
        \\    "active": {"type": "boolean"}
        \\  },
        \\  "required": ["id"],
        \\  "patternProperties": {
        \\    "^x_[a-z]+$": {"type": "integer"}
        \\  },
        \\  "additionalProperties": false
        \\}
    ;

    var g = try compileJsonSchema(alloc, schema);
    defer g.deinit();

    try std.testing.expect(try g.fullMatch("{\"id\": 42}"));
    try std.testing.expect(try g.fullMatch("{\"id\": 1, \"tag\": null, \"active\": true}"));
    try std.testing.expect(try g.fullMatch("{\"id\": 999, \"tag\": \"v1\", \"x_score\": -5}"));
    try std.testing.expect(!try g.fullMatch("{}")); // missing required id
    try std.testing.expect(!try g.fullMatch("{\"id\": 0}")); // below minimum 1
    try std.testing.expect(!try g.fullMatch("{\"id\": 1000}")); // above maximum 999
    try std.testing.expect(!try g.fullMatch("{\"id\": 5, \"extra\": 1}")); // additionalProperties: false
    try std.testing.expect(!try g.fullMatch("{\"id\": 5, \"x_score\": \"bad\"}")); // patternProperties wrong type
}

test "grammar_json_schema: pattern, minLength, maxLength, const, enum" {
    const alloc = std.testing.allocator;
    const schema =
        \\{
        \\  "type": "object",
        \\  "properties": {
        \\    "code": {"type": "string", "pattern": "^[A-Z]{2}-[0-9]+$", "minLength": 5, "maxLength": 7},
        \\    "status": {"enum": ["ok", "err", 404]},
        \\    "version": {"const": 2}
        \\  },
        \\  "required": ["code", "status", "version"],
        \\  "additionalProperties": false
        \\}
    ;

    var g = try compileJsonSchema(alloc, schema);
    defer g.deinit();

    try std.testing.expect(try g.fullMatch("{\"code\": \"US-12\", \"status\": \"ok\", \"version\": 2}"));
    try std.testing.expect(try g.fullMatch("{\"code\": \"GB-9999\", \"status\": 404, \"version\": 2}"));
    try std.testing.expect(!try g.fullMatch("{\"code\": \"US-1\", \"status\": \"ok\", \"version\": 2}")); // len 4 < 5
    try std.testing.expect(!try g.fullMatch("{\"code\": \"US-12345\", \"status\": \"ok\", \"version\": 2}")); // len 8 > 7
    try std.testing.expect(!try g.fullMatch("{\"code\": \"us-12\", \"status\": \"ok\", \"version\": 2}")); // lowercase fails pattern
    try std.testing.expect(!try g.fullMatch("{\"code\": \"US-12\", \"status\": \"warn\", \"version\": 2}")); // not in enum
    try std.testing.expect(!try g.fullMatch("{\"code\": \"US-12\", \"status\": \"ok\", \"version\": 3}")); // const mismatch
}

test "grammar_json_schema: items, prefixItems, minItems, maxItems and exact float bounds" {
    const alloc = std.testing.allocator;
    const schema =
        \\{
        \\  "type": "object",
        \\  "properties": {
        \\    "tuple": {
        \\      "type": "array",
        \\      "prefixItems": [{"type": "string"}, {"type": "integer"}],
        \\      "items": {"type": "boolean"},
        \\      "minItems": 2,
        \\      "maxItems": 4
        \\    },
        \\    "prob": {
        \\      "type": "number",
        \\      "exclusiveMinimum": 0,
        \\      "maximum": 1
        \\    },
        \\    "temp": {
        \\      "type": "number",
        \\      "minimum": -10.5,
        \\      "exclusiveMaximum": 2.25
        \\    }
        \\  },
        \\  "required": ["tuple", "prob", "temp"],
        \\  "additionalProperties": false
        \\}
    ;

    var g = try compileJsonSchema(alloc, schema);
    defer g.deinit();

    try std.testing.expect(try g.fullMatch("{\"tuple\": [\"a\", 1], \"prob\": 0.5, \"temp\": -10.5}"));
    try std.testing.expect(try g.fullMatch("{\"tuple\": [\"a\", 1, true, false], \"prob\": 1, \"temp\": 2.24}"));
    try std.testing.expect(try g.fullMatch("{\"tuple\": [\"a\", 1, true], \"prob\": 0.001, \"temp\": 0}"));
    try std.testing.expect(!try g.fullMatch("{\"tuple\": [\"a\"], \"prob\": 0.5, \"temp\": 0}")); // < minItems
    try std.testing.expect(!try g.fullMatch("{\"tuple\": [\"a\", 1, true, false, true], \"prob\": 0.5, \"temp\": 0}")); // > maxItems
    try std.testing.expect(!try g.fullMatch("{\"tuple\": [\"a\", 1], \"prob\": 0, \"temp\": 0}")); // exclusiveMinimum 0
    try std.testing.expect(!try g.fullMatch("{\"tuple\": [\"a\", 1], \"prob\": 1.01, \"temp\": 0}")); // > maximum 1
    try std.testing.expect(!try g.fullMatch("{\"tuple\": [\"a\", 1], \"prob\": 0.5, \"temp\": 2.25}")); // exclusiveMaximum 2.25
    try std.testing.expect(!try g.fullMatch("{\"tuple\": [\"a\", 1], \"prob\": 0.5, \"temp\": -10.6}")); // < minimum -10.5
}

test "grammar_json_schema: anyOf, oneOf, allOf merging and deep recursive $ref/$defs beyond depth 8" {
    const alloc = std.testing.allocator;
    const schema =
        \\{
        \\  "$defs": {
        \\    "Base": {
        \\      "type": "object",
        \\      "properties": {"kind": {"type": "string"}},
        \\      "required": ["kind"]
        \\    },
        \\    "Node": {
        \\      "allOf": [
        \\        {"$ref": "#/$defs/Base"},
        \\        {
        \\          "type": "object",
        \\          "properties": {
        \\            "val": {"type": "integer", "minimum": -50, "maximum": 50},
        \\            "child": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]}
        \\          },
        \\          "required": ["val"],
        \\          "additionalProperties": false
        \\        }
        \\      ]
        \\    }
        \\  },
        \\  "$ref": "#/$defs/Node"
        \\}
    ;

    var g = try compileJsonSchema(alloc, schema);
    defer g.deinit();

    // Build a 12-level deeply nested JSON chain (beyond WarpPDA's depth 8 cap)
    var nested = std.ArrayListUnmanaged(u8){};
    defer nested.deinit(alloc);
    for (0..12) |lvl| {
        try nested.writer(alloc).print("{{\"kind\":\"n{d}\",\"val\":{d},\"child\":", .{ lvl, @as(i32, @intCast(lvl)) - 5 });
    }
    try nested.appendSlice(alloc, "null");
    for (0..12) |_| try nested.append(alloc, '}');

    try std.testing.expect(try g.fullMatch(nested.items));

    // Reject missing base required field `kind` (verifies allOf merged Base)
    try std.testing.expect(!try g.fullMatch("{\"val\": 1, \"child\": null}"));
    // Reject out-of-range integer
    try std.testing.expect(!try g.fullMatch("{\"kind\": \"x\", \"val\": 51, \"child\": null}"));
}

test "grammar_json_schema: negative float bounds, allOf+oneOf distribution, and fail-closed errors" {
    const alloc = std.testing.allocator;

    // 1. Negative-only float range [-10.5, -1.25]
    {
        const s = "{\"type\": \"number\", \"minimum\": -10.5, \"maximum\": -1.25}";
        var g = try compileJsonSchema(alloc, s);
        defer g.deinit();
        try std.testing.expect(try g.fullMatch("-1.25"));
        try std.testing.expect(try g.fullMatch("-3.75"));
        try std.testing.expect(try g.fullMatch("-10.5"));
        try std.testing.expect(!try g.fullMatch("-1.24"));
        try std.testing.expect(!try g.fullMatch("-10.51"));
        try std.testing.expect(!try g.fullMatch("0"));
    }

    // 2. allOf distributing base properties into oneOf union branches
    {
        const s =
            \\{
            \\  "allOf": [
            \\    {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"], "additionalProperties": false},
            \\    {"oneOf": [
            \\      {"properties": {"kind": {"const": "a"}, "name": {"type": "string"}}, "required": ["kind", "name"]},
            \\      {"properties": {"kind": {"const": "b"}, "flag": {"type": "boolean"}}, "required": ["kind", "flag"]}
            \\    ]}
            \\  ]
            \\}
        ;
        var g = try compileJsonSchema(alloc, s);
        defer g.deinit();
        try std.testing.expect(try g.fullMatch("{\"id\": 1, \"kind\": \"a\", \"name\": \"hi\"}"));
        try std.testing.expect(try g.fullMatch("{\"id\": 2, \"kind\": \"b\", \"flag\": true}"));
        try std.testing.expect(!try g.fullMatch("{\"id\": 1, \"kind\": \"a\", \"flag\": true}"));
        try std.testing.expect(!try g.fullMatch("{\"kind\": \"a\", \"name\": \"hi\"}"));
    }

    // 3. Fail-closed errors: direct ref cycle, external ref, unsatisfiable bounds
    try std.testing.expectError(error.CyclicSchemaRef, compileJsonSchema(alloc,
        \\{"$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"$ref": "#/$defs/A"}}, "$ref": "#/$defs/A"}
    ));
    try std.testing.expectError(error.UnsupportedRef, compileJsonSchema(alloc,
        \\{"$ref": "https://example.com/schema.json"}
    ));
    try std.testing.expectError(error.UnsatisfiableSchema, compileJsonSchema(alloc,
        \\{"type": "integer", "minimum": 10, "maximum": 5}
    ));
    try std.testing.expectError(error.UnsatisfiableSchema, compileJsonSchema(alloc,
        \\{"type": "string", "minLength": 5, "maxLength": 2}
    ));
}

test "grammar_json_schema: 30-level exponential $defs allOf diamond fails fast and shared $defs memoize" {
    const alloc = std.testing.allocator;

    // 1. 30-level exponential $defs allOf+anyOf diamond must fail cleanly in < 5 ms
    //    with error.SchemaComplexityExceeded instead of hanging for 2^30 iterations.
    {
        var sb = std.ArrayListUnmanaged(u8){};
        defer sb.deinit(alloc);
        try sb.appendSlice(alloc, "{\"$defs\":{\"D0\":{\"type\":\"object\",\"additionalProperties\":false}");
        for (1..31) |k| {
            try sb.writer(alloc).print(
                ",\"D{d}\":{{\"allOf\":[{{\"type\":\"object\"}},{{\"anyOf\":[{{\"$ref\":\"#/$defs/D{d}\"}},{{\"$ref\":\"#/$defs/D{d}\"}}]}}]}}",
                .{ k, k - 1, k - 1 },
            );
        }
        try sb.appendSlice(alloc, "},\"$ref\":\"#/$defs/D30\"}");

        // Leak-checked compile with std.testing.allocator
        try std.testing.expectError(error.SchemaComplexityExceeded, compileJsonSchema(alloc, sb.items));

        // Wall-clock bound (< 5 ms in Release builds; < 50 ms in unoptimized Debug builds)
        var fast_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer fast_arena.deinit();
        const t0 = std.time.nanoTimestamp();
        try std.testing.expectError(error.SchemaComplexityExceeded, compileJsonSchema(fast_arena.allocator(), sb.items));
        const elapsed_ns = std.time.nanoTimestamp() - t0;
        const limit_ms: i128 = if (@import("builtin").mode == .Debug) 50 else 5;
        try std.testing.expect(elapsed_ns < limit_ms * std.time.ns_per_ms);
    }

    // 2. Shared pure $defs in allOf benefit from flattening memoization (no redundant work burn)
    {
        var sb = std.ArrayListUnmanaged(u8){};
        defer sb.deinit(alloc);
        try sb.appendSlice(alloc, "{\"$defs\":{\"D0\":{\"type\":\"object\",\"properties\":{\"v\":{\"type\":\"integer\"}},\"required\":[\"v\"],\"additionalProperties\":false}");
        for (1..25) |k| {
            try sb.writer(alloc).print(
                ",\"D{d}\":{{\"allOf\":[{{\"$ref\":\"#/$defs/D{d}\"}},{{\"$ref\":\"#/$defs/D{d}\"}}]}}",
                .{ k, k - 1, k - 1 },
            );
        }
        try sb.appendSlice(alloc, "},\"$ref\":\"#/$defs/D24\"}");

        const t0 = std.time.nanoTimestamp();
        var g = try compileJsonSchema(alloc, sb.items);
        defer g.deinit();
        const elapsed_ns = std.time.nanoTimestamp() - t0;
        try std.testing.expect(elapsed_ns < 50 * std.time.ns_per_ms);
        try std.testing.expect(try g.fullMatch("{\"v\": 7}"));
        try std.testing.expect(!try g.fullMatch("{}"));
    }
}

test "grammar_json_schema: narrow float bounds, large integer bounds, pattern escapes/classes, and const depth" {
    const alloc = std.testing.allocator;

    // 1. Narrow strict float intervals collapsing under 9-decimal rounding -> UnsatisfiableSchema
    try std.testing.expectError(error.UnsatisfiableSchema, compileJsonSchema(alloc,
        \\{"type": "number", "minimum": 0, "exclusiveMaximum": 1e-12}
    ));
    try std.testing.expectError(error.UnsatisfiableSchema, compileJsonSchema(alloc,
        \\{"type": "number", "minimum": -1e-12, "exclusiveMaximum": 0}
    ));
    try std.testing.expectError(error.UnsatisfiableSchema, compileJsonSchema(alloc,
        \\{"type": "number", "minimum": 1e-13, "maximum": 1e-12}
    ));
    try std.testing.expectError(error.UnsatisfiableSchema, compileJsonSchema(alloc,
        \\{"type": "number", "minimum": -1e-12, "maximum": -1e-13}
    ));

    // Spanning zero with tiny negative tail must never emit "-(?:)" matching bare "-"
    {
        var g = try compileJsonSchema(alloc,
            \\{"type": "number", "minimum": -1e-12, "maximum": 1.0}
        );
        defer g.deinit();
        try std.testing.expect(try g.fullMatch("0"));
        try std.testing.expect(try g.fullMatch("0.5"));
        try std.testing.expect(!try g.fullMatch("-"));
        try std.testing.expect(!try g.fullMatch(""));
    }

    // 2. Integer bounds beyond +/-9e18 fail closed instead of silently clamping
    try std.testing.expectError(error.SchemaComplexityExceeded, compileJsonSchema(alloc,
        \\{"type": "integer", "minimum": 1e20}
    ));
    try std.testing.expectError(error.SchemaComplexityExceeded, compileJsonSchema(alloc,
        \\{"type": "integer", "maximum": -1e20}
    ));

    // 3. pattern with literal backslash matches JSON string wire syntax "a\\b"
    {
        var g = try compileJsonSchema(alloc,
            \\{"type": "string", "pattern": "^a\\\\b$"}
        );
        defer g.deinit();
        try std.testing.expect(try g.fullMatch("\"a\\\\b\""));
        try std.testing.expect(!try g.fullMatch("\"ab\""));
        try std.testing.expect(!try g.fullMatch("\"a\\b\""));
    }

    // 4. pattern with leading literal ']' inside [...] and [^...] compiles and matches cleanly
    {
        var g = try compileJsonSchema(alloc,
            \\{"type": "string", "pattern": "^[]a]$"}
        );
        defer g.deinit();
        try std.testing.expect(try g.fullMatch("\"]\""));
        try std.testing.expect(try g.fullMatch("\"a\""));
        try std.testing.expect(!try g.fullMatch("\"b\""));

        var g_neg = try compileJsonSchema(alloc,
            \\{"type": "string", "pattern": "^[^]a]$"}
        );
        defer g_neg.deinit();
        try std.testing.expect(try g_neg.fullMatch("\"b\""));
        try std.testing.expect(!try g_neg.fullMatch("\"]\""));
        try std.testing.expect(!try g_neg.fullMatch("\"a\""));
    }

    // 5. Deeply nested const exceeding MAX_SCHEMA_DEPTH (but under MAX_JSON_NESTING_DEPTH) fails closed
    {
        var sb = std.ArrayListUnmanaged(u8){};
        defer sb.deinit(alloc);
        try sb.appendSlice(alloc, "{\"const\":");
        const nest: usize = MAX_SCHEMA_DEPTH + 6;
        for (0..nest) |_| try sb.append(alloc, '[');
        try sb.append(alloc, '1');
        for (0..nest) |_| try sb.append(alloc, ']');
        try sb.append(alloc, '}');
        try std.testing.expectError(error.SchemaDepthExceeded, compileJsonSchema(alloc, sb.items));
    }
}

test "grammar_json_schema: differential fast-path mask matches brute-force Earley bit-for-bit" {
    const alloc = std.testing.allocator;

    const schema_json =
        \\{
        \\  "type": "object",
        \\  "properties": {
        \\    "name": { "type": "string" },
        \\    "code": { "type": "string", "pattern": "^[A-Z]{2}-[0-9]+$" },
        \\    "count": { "type": "integer", "minimum": 0, "maximum": 999 },
        \\    "score": { "type": "number" },
        \\    "active": { "type": "boolean" },
        \\    "tags": { "type": "array", "items": { "type": "string" } }
        \\  },
        \\  "required": ["name", "code", "count", "active", "tags"],
        \\  "additionalProperties": false
        \\}
    ;

    var g = try compileJsonSchema(alloc, schema_json);
    defer g.deinit();

    const tokens = [_][]const u8{
        "<eos>",      "{",            "}",         "[",
        "]",          ":",            ",",         "\"",
        " ",          "  ",           "\n",        "\t",
        "\"name\"",   "\"code\"",     "\"count\"", "\"score\"",
        "\"active\"", "\"tags\"",     "\":\"",     "\": \"",
        "\", ",       "\"}",          "\"]",       "hello",
        " world",     "\\n",          "\\u0041",   "\\q",
        "bad\n",      "\xE4\xB8\xAD", "AB-",       "123",
        "0",          "01",           "42",        "999",
        "1000",       "-1",           "3.14",      "true",
        "false",      "null",         "true,",     "\"t1\",",
        "\"t2\"]",    "42,",          "\"hello",   "world\"",
        "\"AB-42\"",  " \t\r\n",      "a",         "Z",
    };
    var specials = [_]bool{false} ** tokens.len;
    specials[0] = true;

    var vocab = try rx_mod.TokenVocabView.initFromSlices(alloc, tokens.len + 3, &tokens, &specials, &[_]u32{0});
    defer vocab.deinit(alloc);

    var eval = try cfg_mod.EarleyEvaluator.initBorrowed(alloc, &g);
    defer eval.deinit();

    const bw = vocab.bitmap_words;
    const fast_mask = try alloc.alloc(u32, bw);
    defer alloc.free(fast_mask);
    const ref_mask = try alloc.alloc(u32, bw);
    defer alloc.free(ref_mask);

    // Valid token sequence exercising object keys, plain string body, UTF-8, escape,
    // pattern string, bounded integer, boolean, and array with boundary-crossing tokens.
    const seq = [_]i32{
        1, // "{"
        12, // "\"name\""
        5, // ":"
        8, // " "
        46, // "\"hello"
        24, // " world"
        25, // "\\n"
        29, // "中"
        47, // "world\""
        6, // ","
        13, // "\"code\""
        5, // ":"
        48, // "\"AB-42\""
        6, // ","
        14, // "\"count\""
        5, // ":"
        45, // "42,"
        16, // "\"active\""
        5, // ":"
        42, // "true,"
        17, // "\"tags\""
        5, // ":"
        3, // "["
        43, // "\"t1\","
        44, // "\"t2\"]"
        2, // "}"
    };

    for (seq) |tid| {
        const c = eval.cloneCursor();
        const fast_res = try eval.fillMaskForCursorHashed(c, &vocab, fast_mask);

        // Brute-force reference evaluation
        @memset(ref_mask, 0);
        var ref_cnt: usize = 0;
        for (0..vocab.tok_count) |vtid| {
            if (!vocab.isTextToken(vtid)) continue;
            const bytes = vocab.tokenBytes(vtid);
            const end_s = try eval.stepSlice(c.state, bytes);
            eval.rewindSpeculative();
            if (end_s != null) {
                rx_mod.setMaskBit(ref_mask, vtid);
                ref_cnt += 1;
            }
        }
        if (eval.isAccepting(c.state)) {
            for (vocab.eos_ids) |eid| {
                if (eid < vocab.vocab_size and !rx_mod.getMaskBit(ref_mask, eid)) {
                    rx_mod.setMaskBit(ref_mask, eid);
                    ref_cnt += 1;
                }
            }
        }
        rx_mod.clearPaddingBits(vocab.vocab_size, ref_mask);

        try std.testing.expectEqual(ref_cnt, fast_res.allowed_count);
        try std.testing.expectEqualSlices(u32, ref_mask, fast_mask);

        const st = try eval.advanceToken(&vocab, tid);
        try std.testing.expect(st == .advanced);
    }

    // Final accepting state must allow EOS + trailing JSON whitespace and match reference bit-for-bit
    {
        const c_end = eval.cloneCursor();
        const res_end = try eval.fillMaskForCursorHashed(c_end, &vocab, fast_mask);
        @memset(ref_mask, 0);
        var ref_cnt: usize = 0;
        for (0..vocab.tok_count) |vtid| {
            if (!vocab.isTextToken(vtid)) continue;
            const bytes = vocab.tokenBytes(vtid);
            const end_s = try eval.stepSlice(c_end.state, bytes);
            eval.rewindSpeculative();
            if (end_s != null) {
                rx_mod.setMaskBit(ref_mask, vtid);
                ref_cnt += 1;
            }
        }
        if (eval.isAccepting(c_end.state)) {
            for (vocab.eos_ids) |eid| {
                if (eid < vocab.vocab_size and !rx_mod.getMaskBit(ref_mask, eid)) {
                    rx_mod.setMaskBit(ref_mask, eid);
                    ref_cnt += 1;
                }
            }
        }
        rx_mod.clearPaddingBits(vocab.vocab_size, ref_mask);
        try std.testing.expectEqual(ref_cnt, res_end.allowed_count);
        try std.testing.expectEqualSlices(u32, ref_mask, fast_mask);
        try std.testing.expect(rx_mod.getMaskBit(fast_mask, 0));
    }
}
