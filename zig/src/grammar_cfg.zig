// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// grammar_cfg.zig — Pure-Zig Arbitrary CFG / EBNF / Lark Earley Parser
//                   + Active Terminal Regex-DFA Stepper & Speculative Evaluator
// =============================================================================
// Parses both Lark (`start: ...`, `UPPER: /regex/`, `%ignore`) and GBNF/EBNF
// (`root ::= ...`, `[a-z]`, `{m,n}`) into a unified CFG+Regex IR, and evaluates
// byte-level Earley charts with O(1) speculative fork/restore and 128-bit
// structural-hash bitmask caching.

const std = @import("std");
const rx_mod = @import("grammar_regex.zig");

pub const TokenVocabView = rx_mod.TokenVocabView;
pub const CompiledRegex = rx_mod.CompiledRegex;
pub const ByteSet = rx_mod.ByteSet;
pub const DEAD_STATE = rx_mod.DEAD_STATE;

pub const MAX_RULES: usize = 4096;
pub const MAX_PRODS: usize = 16384;
pub const MAX_TERMINALS: usize = 4096;
pub const MAX_GRAMMAR_SOURCE_BYTES: usize = 256 * 1024;
pub const MAX_REPEAT_EXPAND: u32 = 256;

pub const MAX_EARLEY_ITEMS_PER_FRAME: usize = 1024;
pub const MAX_EARLEY_SCANS_PER_FRAME: usize = 256;
pub const MAX_CLOSURE_STEPS_PER_BYTE: usize = 8192;
pub const MAX_TOTAL_FRAMES: usize = 65536;
pub const MAX_TOTAL_POOL_BYTES: usize = 16 * 1024 * 1024;
pub const COMPACT_THRESHOLD_FRAMES: usize = 4096;
pub const MASK_CACHE_CAPACITY: usize = 256;
pub const SHARED_MASK_CACHE_CAPACITY: usize = 512;

pub const CfgError = error{
    InvalidGrammarSyntax,
    MissingStartRule,
    UndefinedSymbol,
    GrammarTooLarge,
    GrammarComplexityExceeded,
    InvalidRegex,
    RegexTooLarge,
    RegexStateLimitExceeded,
    RegexTooComplex,
    OutOfMemory,
};

// =============================================================================
// 1. Unified Grammar IR & Programmatic GrammarBuilder
// =============================================================================

pub const Symbol = union(enum) {
    nonterminal: u32,
    terminal: u32,
};

pub const Terminal = union(enum) {
    literal: []const u8,
    byte_set: ByteSet,
    regex: u32,
};

pub const Production = struct {
    lhs: u32,
    sym_off: u32,
    sym_len: u16,
};

pub const RuleInfo = struct {
    prod_off: u32,
    prod_len: u32,
    nullable: bool,
};

pub const CompiledGrammar = struct {
    allocator: std.mem.Allocator,
    rules: []RuleInfo,
    prods: []Production,
    symbols: []Symbol,
    terminals: []Terminal,
    term_nullable: []bool,
    lit_arena: []u8,
    regexes: []CompiledRegex,
    allowed_bytes: [256]bool,
    has_disallowed_bytes: bool,
    aug_start_rule: u32,
    aug_start_prod: u32,

    pub fn deinit(self: *CompiledGrammar) void {
        self.allocator.free(self.rules);
        self.allocator.free(self.prods);
        self.allocator.free(self.symbols);
        self.allocator.free(self.terminals);
        self.allocator.free(self.term_nullable);
        self.allocator.free(self.lit_arena);
        for (self.regexes) |*r| r.deinit();
        self.allocator.free(self.regexes);
    }

    pub inline fn prodSymbols(self: *const CompiledGrammar, prod_id: u32) []const Symbol {
        const p = self.prods[prod_id];
        return self.symbols[p.sym_off .. p.sym_off + p.sym_len];
    }

    pub fn fullMatch(self: *CompiledGrammar, input: []const u8) CfgError!bool {
        var eval = try EarleyEvaluator.initBorrowed(self.allocator, self);
        defer eval.deinit();
        const s_end = (try eval.stepSlice(eval.committed_state, input)) orelse return false;
        return eval.frames.items[s_end].is_accepting;
    }

    pub fn canMatchPrefix(self: *CompiledGrammar, input: []const u8) CfgError!bool {
        var eval = try EarleyEvaluator.initBorrowed(self.allocator, self);
        defer eval.deinit();
        return (try eval.stepSlice(eval.committed_state, input)) != null;
    }
};

pub const GrammarBuilder = struct {
    allocator: std.mem.Allocator,
    num_rules: u32 = 0,
    start_rule: ?u32 = null,

    raw_prods: std.ArrayListUnmanaged(RawProd) = .{},

    lit_arena: std.ArrayListUnmanaged(u8) = .{},
    lit_map: std.StringHashMapUnmanaged(u32) = .{},
    byte_set_map: std.AutoHashMapUnmanaged([4]u64, u32) = .{},
    regex_pat_map: std.StringHashMapUnmanaged(u32) = .{},
    regex_pats: std.ArrayListUnmanaged([]u8) = .{},
    regexes: std.ArrayListUnmanaged(CompiledRegex) = .{},
    raw_terms: std.ArrayListUnmanaged(RawTerm) = .{},
    ignore_patterns: std.ArrayListUnmanaged([]u8) = .{},

    const RawProd = struct {
        lhs: u32,
        syms: []Symbol,
    };

    const RawTerm = union(enum) {
        literal: struct { off: u32, len: u32 },
        byte_set: ByteSet,
        regex: u32,
    };

    pub fn init(allocator: std.mem.Allocator) GrammarBuilder {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *GrammarBuilder) void {
        for (self.raw_prods.items) |p| self.allocator.free(p.syms);
        self.raw_prods.deinit(self.allocator);
        self.lit_arena.deinit(self.allocator);
        var lit_it = self.lit_map.keyIterator();
        while (lit_it.next()) |k| self.allocator.free(k.*);
        self.lit_map.deinit(self.allocator);
        self.byte_set_map.deinit(self.allocator);
        self.regex_pat_map.deinit(self.allocator);
        for (self.regex_pats.items) |p| self.allocator.free(p);
        self.regex_pats.deinit(self.allocator);
        for (self.regexes.items) |*r| r.deinit();
        self.regexes.deinit(self.allocator);
        self.raw_terms.deinit(self.allocator);
        for (self.ignore_patterns.items) |p| self.allocator.free(p);
        self.ignore_patterns.deinit(self.allocator);
    }

    pub fn newRule(self: *GrammarBuilder) CfgError!u32 {
        if (self.num_rules >= MAX_RULES) return error.GrammarTooLarge;
        const id = self.num_rules;
        self.num_rules += 1;
        return id;
    }

    pub fn setStartRule(self: *GrammarBuilder, rule_id: u32) void {
        self.start_rule = rule_id;
    }

    pub fn addProduction(self: *GrammarBuilder, lhs: u32, syms: []const Symbol) CfgError!void {
        if (self.raw_prods.items.len >= MAX_PRODS) return error.GrammarTooLarge;
        if (syms.len > std.math.maxInt(u16)) return error.GrammarTooLarge;
        const owned = try self.allocator.dupe(Symbol, syms);
        errdefer self.allocator.free(owned);
        try self.raw_prods.append(self.allocator, .{ .lhs = lhs, .syms = owned });
    }

    pub fn addLiteral(self: *GrammarBuilder, bytes: []const u8) CfgError!u32 {
        if (self.lit_map.get(bytes)) |tid| return tid;
        if (self.raw_terms.items.len >= MAX_TERMINALS) return error.GrammarTooLarge;
        const off: u32 = @intCast(self.lit_arena.items.len);
        try self.lit_arena.appendSlice(self.allocator, bytes);
        const key_copy = try self.allocator.dupe(u8, bytes);
        errdefer self.allocator.free(key_copy);
        const tid: u32 = @intCast(self.raw_terms.items.len);
        try self.raw_terms.append(self.allocator, .{ .literal = .{ .off = off, .len = @intCast(bytes.len) } });
        try self.lit_map.put(self.allocator, key_copy, tid);
        return tid;
    }

    pub fn addByteSet(self: *GrammarBuilder, bs: ByteSet) CfgError!u32 {
        if (self.byte_set_map.get(bs.words)) |tid| return tid;
        if (self.raw_terms.items.len >= MAX_TERMINALS) return error.GrammarTooLarge;
        const tid: u32 = @intCast(self.raw_terms.items.len);
        try self.raw_terms.append(self.allocator, .{ .byte_set = bs });
        try self.byte_set_map.put(self.allocator, bs.words, tid);
        return tid;
    }

    pub fn addRegex(self: *GrammarBuilder, pattern: []const u8) CfgError!u32 {
        if (self.regex_pat_map.get(pattern)) |tid| return tid;
        if (self.raw_terms.items.len >= MAX_TERMINALS) return error.GrammarTooLarge;
        var compiled = try CompiledRegex.compile(self.allocator, pattern);
        var owns_compiled = true;
        errdefer if (owns_compiled) compiled.deinit();
        const pat_copy = try self.allocator.dupe(u8, pattern);
        var owns_pat = true;
        errdefer if (owns_pat) self.allocator.free(pat_copy);

        try self.regexes.ensureUnusedCapacity(self.allocator, 1);
        try self.regex_pats.ensureUnusedCapacity(self.allocator, 1);
        try self.raw_terms.ensureUnusedCapacity(self.allocator, 1);
        try self.regex_pat_map.ensureUnusedCapacity(self.allocator, 1);

        const rx_idx: u32 = @intCast(self.regexes.items.len);
        const tid: u32 = @intCast(self.raw_terms.items.len);
        self.regexes.appendAssumeCapacity(compiled);
        owns_compiled = false;
        self.regex_pats.appendAssumeCapacity(pat_copy);
        owns_pat = false;
        self.raw_terms.appendAssumeCapacity(.{ .regex = rx_idx });
        self.regex_pat_map.putAssumeCapacity(pat_copy, tid);
        return tid;
    }

    /// Inserts a pre-compiled `CompiledRegex` (e.g., from `CompiledRegex.compileIntersection`)
    /// transferring ownership to the builder.
    pub fn addCompiledRegex(self: *GrammarBuilder, compiled: CompiledRegex) CfgError!u32 {
        var c = compiled;
        var owns_c = true;
        errdefer if (owns_c) c.deinit();
        if (self.raw_terms.items.len >= MAX_TERMINALS) return error.GrammarTooLarge;
        try self.regexes.ensureUnusedCapacity(self.allocator, 1);
        try self.raw_terms.ensureUnusedCapacity(self.allocator, 1);
        const rx_idx: u32 = @intCast(self.regexes.items.len);
        const tid: u32 = @intCast(self.raw_terms.items.len);
        self.regexes.appendAssumeCapacity(c);
        owns_c = false;
        self.raw_terms.appendAssumeCapacity(.{ .regex = rx_idx });
        return tid;
    }

    pub fn addIgnoreRegex(self: *GrammarBuilder, pattern: []const u8) CfgError!void {
        const copy = try self.allocator.dupe(u8, pattern);
        errdefer self.allocator.free(copy);
        try self.ignore_patterns.append(self.allocator, copy);
    }

    pub fn addIgnoreLiteral(self: *GrammarBuilder, lit: []const u8) CfgError!void {
        var escaped = std.ArrayListUnmanaged(u8){};
        defer escaped.deinit(self.allocator);
        try appendEscapedRegexLiteral(self.allocator, &escaped, lit);
        try self.addIgnoreRegex(escaped.items);
    }

    /// Helper: creates a left-recursive optional rule `H -> ε | sym`.
    pub fn makeOptional(self: *GrammarBuilder, sym: Symbol) CfgError!u32 {
        const h = try self.newRule();
        try self.addProduction(h, &.{});
        try self.addProduction(h, &.{sym});
        return h;
    }

    /// Helper: creates a left-recursive star rule `H -> ε | H sym`.
    pub fn makeStar(self: *GrammarBuilder, sym: Symbol) CfgError!u32 {
        const h = try self.newRule();
        try self.addProduction(h, &.{});
        try self.addProduction(h, &.{ .{ .nonterminal = h }, sym });
        return h;
    }

    /// Helper: creates a left-recursive plus rule `H -> sym | H sym`.
    pub fn makePlus(self: *GrammarBuilder, sym: Symbol) CfgError!u32 {
        const h = try self.newRule();
        try self.addProduction(h, &.{sym});
        try self.addProduction(h, &.{ .{ .nonterminal = h }, sym });
        return h;
    }

    /// Helper: creates bounded repetition `sym{min, max}` (max == null => unbounded).
    pub fn makeRepeat(self: *GrammarBuilder, sym: Symbol, min: u32, max: ?u32) CfgError!u32 {
        if (min > MAX_REPEAT_EXPAND) return error.GrammarComplexityExceeded;
        if (max) |mx| {
            if (mx < min) return error.InvalidGrammarSyntax;
            if (mx > MAX_REPEAT_EXPAND) return error.GrammarComplexityExceeded;
        }
        if (min == 0 and max == null) return self.makeStar(sym);
        if (min == 1 and max == null) return self.makePlus(sym);
        if (min == 0 and max != null and max.? == 1) return self.makeOptional(sym);

        const h = try self.newRule();
        var seq = std.ArrayListUnmanaged(Symbol){};
        defer seq.deinit(self.allocator);

        for (0..min) |_| {
            try seq.append(self.allocator, sym);
        }
        if (max) |mx| {
            if (mx > min) {
                const opt_r = try self.makeOptional(sym);
                for (min..mx) |_| {
                    try seq.append(self.allocator, .{ .nonterminal = opt_r });
                }
            }
        } else {
            const star_r = try self.makeStar(sym);
            try seq.append(self.allocator, .{ .nonterminal = star_r });
        }
        try self.addProduction(h, seq.items);
        return h;
    }

    /// Finalizes the builder into an immutable `CompiledGrammar` (takes ownership of
    /// regexes & literal arena; builder should still be `deinit`ed afterward).
    pub fn build(self: *GrammarBuilder) CfgError!CompiledGrammar {
        const start_r = self.start_rule orelse return error.MissingStartRule;
        if (start_r >= self.num_rules) return error.MissingStartRule;

        // 1. Apply %ignore transformation if ignore patterns were registered
        var ign_rule_opt: ?u32 = null;
        if (self.ignore_patterns.items.len > 0) {
            var combined = std.ArrayListUnmanaged(u8){};
            defer combined.deinit(self.allocator);
            try combined.appendSlice(self.allocator, "(?:");
            for (self.ignore_patterns.items, 0..) |pat, idx| {
                if (idx > 0) try combined.append(self.allocator, '|');
                try combined.appendSlice(self.allocator, "(?:");
                try combined.appendSlice(self.allocator, pat);
                try combined.append(self.allocator, ')');
            }
            try combined.appendSlice(self.allocator, ")+");

            const ign_tid = try self.addRegex(combined.items);
            const ign_rule = try self.newRule();
            // Transform all existing productions so every terminal T becomes `T ign_rule`
            for (self.raw_prods.items) |*rp| {
                var has_term = false;
                for (rp.syms) |s| {
                    if (s == .terminal) {
                        has_term = true;
                        break;
                    }
                }
                if (!has_term) continue;
                var expanded = std.ArrayListUnmanaged(Symbol){};
                errdefer expanded.deinit(self.allocator);
                for (rp.syms) |s| {
                    try expanded.append(self.allocator, s);
                    if (s == .terminal) {
                        try expanded.append(self.allocator, .{ .nonterminal = ign_rule });
                    }
                }
                if (expanded.items.len > std.math.maxInt(u16)) return error.GrammarTooLarge;
                const new_syms = try expanded.toOwnedSlice(self.allocator);
                self.allocator.free(rp.syms);
                rp.syms = new_syms;
            }
            // Add ign_rule -> ε | IGN_REGEX after transforming user productions
            try self.addProduction(ign_rule, &.{});
            try self.addProduction(ign_rule, &.{.{ .terminal = ign_tid }});
            ign_rule_opt = ign_rule;
        }

        // 2. Add augmented start rule S' -> [ign_rule] start_r
        const aug_rule = try self.newRule();
        if (ign_rule_opt) |ir| {
            try self.addProduction(aug_rule, &.{ .{ .nonterminal = ir }, .{ .nonterminal = start_r } });
        } else {
            try self.addProduction(aug_rule, &.{.{ .nonterminal = start_r }});
        }

        // 3. Group productions contiguously by lhs
        const n_rules: usize = self.num_rules;
        const rule_counts = try self.allocator.alloc(u32, n_rules);
        defer self.allocator.free(rule_counts);
        @memset(rule_counts, 0);
        var total_syms: usize = 0;
        for (self.raw_prods.items) |rp| {
            rule_counts[rp.lhs] += 1;
            total_syms += rp.syms.len;
        }

        const rules = try self.allocator.alloc(RuleInfo, n_rules);
        errdefer self.allocator.free(rules);
        var p_off: u32 = 0;
        for (0..n_rules) |ri| {
            rules[ri] = .{
                .prod_off = p_off,
                .prod_len = rule_counts[ri],
                .nullable = false,
            };
            p_off += rule_counts[ri];
        }

        const prods = try self.allocator.alloc(Production, p_off);
        errdefer self.allocator.free(prods);
        const symbols = try self.allocator.alloc(Symbol, total_syms);
        errdefer self.allocator.free(symbols);

        const cursors = try self.allocator.alloc(u32, n_rules);
        defer self.allocator.free(cursors);
        for (0..n_rules) |ri| cursors[ri] = rules[ri].prod_off;

        var sym_cursor: u32 = 0;
        for (self.raw_prods.items) |rp| {
            const dst = cursors[rp.lhs];
            cursors[rp.lhs] = dst + 1;
            @memcpy(symbols[sym_cursor .. sym_cursor + rp.syms.len], rp.syms);
            prods[dst] = .{
                .lhs = rp.lhs,
                .sym_off = sym_cursor,
                .sym_len = @intCast(rp.syms.len),
            };
            sym_cursor += @intCast(rp.syms.len);
        }

        // 4. Materialize literals, regexes, and terminals
        const owned_lit_arena = try self.lit_arena.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(owned_lit_arena);
        const owned_regexes = try self.regexes.toOwnedSlice(self.allocator);
        errdefer {
            for (owned_regexes) |*r| r.deinit();
            self.allocator.free(owned_regexes);
        }

        const terminals = try self.allocator.alloc(Terminal, self.raw_terms.items.len);
        errdefer self.allocator.free(terminals);
        const term_nullable = try self.allocator.alloc(bool, self.raw_terms.items.len);
        errdefer self.allocator.free(term_nullable);

        for (self.raw_terms.items, 0..) |rt, ti| {
            switch (rt) {
                .literal => |span| {
                    terminals[ti] = .{ .literal = owned_lit_arena[span.off .. span.off + span.len] };
                    term_nullable[ti] = (span.len == 0);
                },
                .byte_set => |bs| {
                    terminals[ti] = .{ .byte_set = bs };
                    term_nullable[ti] = false;
                },
                .regex => |rx_idx| {
                    terminals[ti] = .{ .regex = rx_idx };
                    const rx = &owned_regexes[rx_idx];
                    term_nullable[ti] = rx.isAccepting(rx.startState());
                },
            }
        }

        // 5. Compute rule nullability fixpoint
        var changed = true;
        while (changed) {
            changed = false;
            for (prods) |p| {
                if (rules[p.lhs].nullable) continue;
                var all_null = true;
                for (symbols[p.sym_off .. p.sym_off + p.sym_len]) |sym| {
                    const sym_null = switch (sym) {
                        .nonterminal => |r| rules[r].nullable,
                        .terminal => |t| term_nullable[t],
                    };
                    if (!sym_null) {
                        all_null = false;
                        break;
                    }
                }
                if (all_null) {
                    rules[p.lhs].nullable = true;
                    changed = true;
                }
            }
        }

        var allowed_bytes: [256]bool = [_]bool{false} ** 256;
        for (terminals) |term| {
            switch (term) {
                .literal => |lit| {
                    for (lit) |b| allowed_bytes[b] = true;
                },
                .byte_set => |bs| bs.fillBools(&allowed_bytes),
                .regex => |rx_idx| owned_regexes[rx_idx].collectAllBytes(&allowed_bytes),
            }
        }
        var has_disallowed_bytes = false;
        for (allowed_bytes) |ok| {
            if (!ok) {
                has_disallowed_bytes = true;
                break;
            }
        }

        const aug_prod = rules[aug_rule].prod_off;
        return .{
            .allocator = self.allocator,
            .rules = rules,
            .prods = prods,
            .symbols = symbols,
            .terminals = terminals,
            .term_nullable = term_nullable,
            .lit_arena = owned_lit_arena,
            .regexes = owned_regexes,
            .allowed_bytes = allowed_bytes,
            .has_disallowed_bytes = has_disallowed_bytes,
            .aug_start_rule = aug_rule,
            .aug_start_prod = aug_prod,
        };
    }
};

pub fn appendEscapedRegexLiteral(
    allocator: std.mem.Allocator,
    out: *std.ArrayListUnmanaged(u8),
    lit: []const u8,
) !void {
    for (lit) |b| {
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

// =============================================================================
// 2. Lark Grammar Parser -> CompiledGrammar
// =============================================================================

fn lookupLarkCommon(name: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, name, "DIGIT")) return "[0-9]";
    if (std.mem.eql(u8, name, "HEXDIGIT")) return "[0-9a-fA-F]";
    if (std.mem.eql(u8, name, "INT")) return "[0-9]+";
    if (std.mem.eql(u8, name, "SIGNED_INT")) return "[+-]?[0-9]+";
    if (std.mem.eql(u8, name, "DECIMAL")) return "(?:[0-9]+\\.[0-9]*|\\.[0-9]+)";
    if (std.mem.eql(u8, name, "FLOAT")) return "(?:(?:[0-9]+\\.[0-9]*|\\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+)";
    if (std.mem.eql(u8, name, "SIGNED_FLOAT")) return "[+-]?(?:(?:[0-9]+\\.[0-9]*|\\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+)";
    if (std.mem.eql(u8, name, "NUMBER")) return "(?:(?:[0-9]+\\.[0-9]*|\\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[0-9]+(?:[eE][+-]?[0-9]+)?)";
    if (std.mem.eql(u8, name, "SIGNED_NUMBER")) return "[+-]?(?:(?:[0-9]+\\.[0-9]*|\\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[0-9]+(?:[eE][+-]?[0-9]+)?)";
    if (std.mem.eql(u8, name, "LCASE_LETTER")) return "[a-z]";
    if (std.mem.eql(u8, name, "UCASE_LETTER")) return "[A-Z]";
    if (std.mem.eql(u8, name, "LETTER")) return "[a-zA-Z]";
    if (std.mem.eql(u8, name, "WORD")) return "[a-zA-Z]+";
    if (std.mem.eql(u8, name, "CNAME")) return "[a-zA-Z_][a-zA-Z0-9_]*";
    if (std.mem.eql(u8, name, "ESCAPED_STRING")) return "\"(?:[^\"\\\\\\r\\n]|\\\\.)*\"";
    if (std.mem.eql(u8, name, "WS")) return "[ \\t\\f\\r\\n]+";
    if (std.mem.eql(u8, name, "WS_INLINE")) return "[ \\t]+";
    if (std.mem.eql(u8, name, "CR")) return "\\r";
    if (std.mem.eql(u8, name, "LF")) return "\\n";
    if (std.mem.eql(u8, name, "NEWLINE")) return "(?:\\r?\\n[\\t ]*)+";
    return null;
}

fn isIdentStart(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_';
}

fn isIdentCont(c: u8) bool {
    return isIdentStart(c) or (c >= '0' and c <= '9');
}

fn isGbnfIdentCont(c: u8) bool {
    return isIdentCont(c) or c == '-';
}

fn decodeQuotedString(
    allocator: std.mem.Allocator,
    src: []const u8,
    pos: *usize,
    quote: u8,
) CfgError![]u8 {
    if (pos.* >= src.len or src[pos.*] != quote) return error.InvalidGrammarSyntax;
    pos.* += 1;
    var out = std.ArrayListUnmanaged(u8){};
    errdefer out.deinit(allocator);

    while (pos.* < src.len) {
        const c = src[pos.*];
        pos.* += 1;
        if (c == quote) {
            return try out.toOwnedSlice(allocator);
        }
        if (c == '\\') {
            if (pos.* >= src.len) return error.InvalidGrammarSyntax;
            const e = src[pos.*];
            pos.* += 1;
            switch (e) {
                'n' => try out.append(allocator, '\n'),
                'r' => try out.append(allocator, '\r'),
                't' => try out.append(allocator, '\t'),
                'f' => try out.append(allocator, 0x0C),
                'v' => try out.append(allocator, 0x0B),
                '\\' => try out.append(allocator, '\\'),
                '"' => try out.append(allocator, '"'),
                '\'' => try out.append(allocator, '\''),
                'x' => {
                    const b = try parseHexU32(src, pos, 2);
                    try out.append(allocator, @intCast(b));
                },
                'u' => {
                    const cp = try parseHexU32(src, pos, 4);
                    if (cp >= 0xD800 and cp <= 0xDFFF) return error.InvalidGrammarSyntax;
                    var ubuf: [4]u8 = undefined;
                    const n = std.unicode.utf8Encode(@intCast(cp), &ubuf) catch return error.InvalidGrammarSyntax;
                    try out.appendSlice(allocator, ubuf[0..n]);
                },
                else => try out.append(allocator, e),
            }
        } else {
            try out.append(allocator, c);
        }
    }
    return error.InvalidGrammarSyntax;
}

fn parseHexU32(src: []const u8, pos: *usize, digits: usize) CfgError!u32 {
    if (pos.* + digits > src.len) return error.InvalidGrammarSyntax;
    var val: u32 = 0;
    for (0..digits) |_| {
        const c = src[pos.*];
        pos.* += 1;
        const d: u32 = switch (c) {
            '0'...'9' => c - '0',
            'a'...'f' => c - 'a' + 10,
            'A'...'F' => c - 'A' + 10,
            else => return error.InvalidGrammarSyntax,
        };
        val = (val << 4) | d;
    }
    return val;
}

fn parseRegexSlashLiteral(allocator: std.mem.Allocator, src: []const u8, pos: *usize) CfgError![]u8 {
    if (pos.* >= src.len or src[pos.*] != '/') return error.InvalidGrammarSyntax;
    pos.* += 1;
    var inner = std.ArrayListUnmanaged(u8){};
    defer inner.deinit(allocator);

    var in_class = false;
    var found_end = false;
    while (pos.* < src.len) {
        const c = src[pos.*];
        pos.* += 1;
        if (c == '\\') {
            if (pos.* >= src.len) return error.InvalidGrammarSyntax;
            const nxt = src[pos.*];
            pos.* += 1;
            if (nxt == '/') {
                try inner.append(allocator, '/');
            } else {
                try inner.append(allocator, '\\');
                try inner.append(allocator, nxt);
            }
            continue;
        }
        if (c == '[' and !in_class) {
            in_class = true;
            try inner.append(allocator, c);
            continue;
        }
        if (c == ']' and in_class) {
            in_class = false;
            try inner.append(allocator, c);
            continue;
        }
        if (c == '/' and !in_class) {
            found_end = true;
            break;
        }
        try inner.append(allocator, c);
    }
    if (!found_end) return error.InvalidGrammarSyntax;

    // Optional flags after closing '/' (e.g. /abc/i, /./s)
    var flag_i = false;
    var flag_s = false;
    while (pos.* < src.len and std.ascii.isAlphabetic(src[pos.*])) {
        const fc = src[pos.*];
        pos.* += 1;
        if (fc == 'i') flag_i = true else if (fc == 's') flag_s = true else if (fc == 'm') {} else return error.InvalidGrammarSyntax;
    }

    if (!flag_i and !flag_s) {
        return try inner.toOwnedSlice(allocator);
    }

    var wrapped = std.ArrayListUnmanaged(u8){};
    errdefer wrapped.deinit(allocator);
    try wrapped.appendSlice(allocator, "(?");
    if (flag_i) try wrapped.append(allocator, 'i');
    if (flag_s) try wrapped.append(allocator, 's');
    try wrapped.append(allocator, ':');
    try wrapped.appendSlice(allocator, inner.items);
    try wrapped.append(allocator, ')');
    return try wrapped.toOwnedSlice(allocator);
}

const LarkDef = struct {
    name: []const u8,
    body: std.ArrayListUnmanaged(u8),
    is_terminal_name: bool,
};

const LarkIgnoreSpec = union(enum) {
    regex: []u8,
    literal: []u8,
    ref_name: []u8,
};

fn isLarkLineDefStart(line: []const u8) bool {
    var i: usize = 0;
    while (i < line.len and (line[i] == ' ' or line[i] == '\t')) : (i += 1) {}
    if (i >= line.len) return false;
    if (line[i] == '%') return true;
    if (line[i] == '?' or line[i] == '!') i += 1;
    if (i >= line.len or !isIdentStart(line[i])) return false;
    while (i < line.len and isIdentCont(line[i])) : (i += 1) {}
    // Optional priority `.N`
    if (i < line.len and line[i] == '.') {
        i += 1;
        var has_d = false;
        while (i < line.len and line[i] >= '0' and line[i] <= '9') : (i += 1) has_d = true;
        if (!has_d) return false;
    }
    while (i < line.len and (line[i] == ' ' or line[i] == '\t')) : (i += 1) {}
    return i < line.len and line[i] == ':';
}

fn stripLineComment(line: []const u8, allow_slash_slash: bool) []const u8 {
    var i: usize = 0;
    var in_dq = false;
    var in_sq = false;
    var in_rx = false;
    var in_cc = false;
    while (i < line.len) {
        const c = line[i];
        if (in_dq) {
            if (c == '\\' and i + 1 < line.len) {
                i += 2;
                continue;
            }
            if (c == '"') in_dq = false;
            i += 1;
            continue;
        }
        if (in_sq) {
            if (c == '\\' and i + 1 < line.len) {
                i += 2;
                continue;
            }
            if (c == '\'') in_sq = false;
            i += 1;
            continue;
        }
        if (in_rx) {
            if (c == '\\' and i + 1 < line.len) {
                i += 2;
                continue;
            }
            if (c == '[') in_cc = true else if (c == ']') in_cc = false else if (c == '/' and !in_cc) in_rx = false;
            i += 1;
            continue;
        }
        if (in_cc) {
            if (c == '\\' and i + 1 < line.len) {
                i += 2;
                continue;
            }
            if (c == ']') in_cc = false;
            i += 1;
            continue;
        }
        if (c == '"') {
            in_dq = true;
            i += 1;
            continue;
        }
        if (c == '\'') {
            in_sq = true;
            i += 1;
            continue;
        }
        if (allow_slash_slash and c == '/' and i + 1 < line.len and line[i + 1] == '/') {
            return line[0..i];
        }
        if (allow_slash_slash and c == '/') {
            in_rx = true;
            i += 1;
            continue;
        }
        if (!allow_slash_slash and c == '[') {
            in_cc = true;
            i += 1;
            continue;
        }
        if (c == '#') {
            return line[0..i];
        }
        i += 1;
    }
    return line;
}

const LarkExprParser = struct {
    allocator: std.mem.Allocator,
    builder: *GrammarBuilder,
    rule_map: *const std.StringHashMapUnmanaged(u32),
    term_map: *const std.StringHashMapUnmanaged(u32),
    src: []const u8,
    pos: usize = 0,
    depth: u32 = 0,

    const MAX_DEPTH: u32 = 64;

    fn skipWs(self: *LarkExprParser) void {
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
                self.pos += 1;
            } else break;
        }
    }

    fn parseRuleBody(self: *LarkExprParser, target_rule: u32) CfgError!void {
        self.depth += 1;
        defer self.depth -= 1;
        if (self.depth > MAX_DEPTH) return error.GrammarComplexityExceeded;

        self.skipWs();
        // Leading '|' before first alternative is syntactic style in Lark, not an epsilon branch
        if (self.pos < self.src.len and self.src[self.pos] == '|') {
            self.pos += 1;
        }

        while (true) {
            self.skipWs();
            var seq = std.ArrayListUnmanaged(Symbol){};
            defer seq.deinit(self.allocator);

            while (self.pos < self.src.len) {
                self.skipWs();
                if (self.pos >= self.src.len) break;
                const c = self.src[self.pos];
                if (c == '|' or c == ')' or c == ']') break;
                // Optional Lark alias `-> alias_name` at end of branch
                if (c == '-' and self.pos + 1 < self.src.len and self.src[self.pos + 1] == '>') {
                    self.pos += 2;
                    self.skipWs();
                    if (self.pos >= self.src.len or !isIdentStart(self.src[self.pos])) return error.InvalidGrammarSyntax;
                    while (self.pos < self.src.len and isIdentCont(self.src[self.pos])) : (self.pos += 1) {}
                    self.skipWs();
                    break;
                }
                const sym = try self.parseQuantifiedAtom();
                try seq.append(self.allocator, sym);
            }

            try self.builder.addProduction(target_rule, seq.items);
            self.skipWs();
            if (self.pos < self.src.len and self.src[self.pos] == '|') {
                self.pos += 1;
                continue;
            }
            break;
        }
    }

    fn parseQuantifiedAtom(self: *LarkExprParser) CfgError!Symbol {
        var sym = try self.parseAtom();
        while (true) {
            self.skipWs();
            if (self.pos >= self.src.len) break;
            const c = self.src[self.pos];
            if (c == '*') {
                self.pos += 1;
                sym = .{ .nonterminal = try self.builder.makeStar(sym) };
            } else if (c == '+') {
                self.pos += 1;
                sym = .{ .nonterminal = try self.builder.makePlus(sym) };
            } else if (c == '?') {
                self.pos += 1;
                sym = .{ .nonterminal = try self.builder.makeOptional(sym) };
            } else if (c == '~') {
                self.pos += 1;
                self.skipWs();
                const lo = try self.parseUint();
                self.skipWs();
                if (self.pos + 1 < self.src.len and self.src[self.pos] == '.' and self.src[self.pos + 1] == '.') {
                    self.pos += 2;
                    self.skipWs();
                    const hi = try self.parseUint();
                    sym = .{ .nonterminal = try self.builder.makeRepeat(sym, lo, hi) };
                } else {
                    sym = .{ .nonterminal = try self.builder.makeRepeat(sym, lo, lo) };
                }
            } else if (c == '{') {
                const q = try self.parseBraceRange();
                sym = .{ .nonterminal = try self.builder.makeRepeat(sym, q.min, q.max) };
            } else {
                break;
            }
        }
        return sym;
    }

    fn parseUint(self: *LarkExprParser) CfgError!u32 {
        var val: u32 = 0;
        var has = false;
        while (self.pos < self.src.len and self.src[self.pos] >= '0' and self.src[self.pos] <= '9') {
            has = true;
            if (val > MAX_REPEAT_EXPAND) return error.GrammarComplexityExceeded;
            val = val * 10 + (self.src[self.pos] - '0');
            self.pos += 1;
        }
        if (!has) return error.InvalidGrammarSyntax;
        return val;
    }

    fn parseBraceRange(self: *LarkExprParser) CfgError!struct { min: u32, max: ?u32 } {
        self.pos += 1; // '{'
        self.skipWs();
        const lo = try self.parseUint();
        self.skipWs();
        if (self.pos < self.src.len and self.src[self.pos] == '}') {
            self.pos += 1;
            return .{ .min = lo, .max = lo };
        }
        if (self.pos >= self.src.len or self.src[self.pos] != ',') return error.InvalidGrammarSyntax;
        self.pos += 1;
        self.skipWs();
        if (self.pos < self.src.len and self.src[self.pos] == '}') {
            self.pos += 1;
            return .{ .min = lo, .max = null };
        }
        const hi = try self.parseUint();
        self.skipWs();
        if (self.pos >= self.src.len or self.src[self.pos] != '}') return error.InvalidGrammarSyntax;
        self.pos += 1;
        return .{ .min = lo, .max = hi };
    }

    fn parseAtom(self: *LarkExprParser) CfgError!Symbol {
        self.skipWs();
        if (self.pos >= self.src.len) return error.InvalidGrammarSyntax;
        const c = self.src[self.pos];

        if (c == '(') {
            self.pos += 1;
            const sub_rule = try self.builder.newRule();
            try self.parseRuleBody(sub_rule);
            self.skipWs();
            if (self.pos >= self.src.len or self.src[self.pos] != ')') return error.InvalidGrammarSyntax;
            self.pos += 1;
            return .{ .nonterminal = sub_rule };
        }
        if (c == '[') {
            self.pos += 1;
            const sub_rule = try self.builder.newRule();
            try self.parseRuleBody(sub_rule);
            self.skipWs();
            if (self.pos >= self.src.len or self.src[self.pos] != ']') return error.InvalidGrammarSyntax;
            self.pos += 1;
            const opt_rule = try self.builder.makeOptional(.{ .nonterminal = sub_rule });
            return .{ .nonterminal = opt_rule };
        }
        if (c == '"' or c == '\'') {
            const lit = try decodeQuotedString(self.allocator, self.src, &self.pos, c);
            defer self.allocator.free(lit);

            // Optional case-insensitive flag `"foo"i`
            var case_ins = false;
            if (self.pos < self.src.len and self.src[self.pos] == 'i' and
                (self.pos + 1 >= self.src.len or !isIdentCont(self.src[self.pos + 1])))
            {
                case_ins = true;
                self.pos += 1;
            }

            // Optional Lark range `"a".."z"`
            const saved = self.pos;
            self.skipWs();
            if (!case_ins and lit.len == 1 and self.pos + 1 < self.src.len and
                self.src[self.pos] == '.' and self.src[self.pos + 1] == '.')
            {
                self.pos += 2;
                self.skipWs();
                if (self.pos >= self.src.len or (self.src[self.pos] != '"' and self.src[self.pos] != '\'')) {
                    return error.InvalidGrammarSyntax;
                }
                const lit2 = try decodeQuotedString(self.allocator, self.src, &self.pos, self.src[self.pos]);
                defer self.allocator.free(lit2);
                if (lit2.len != 1 or lit[0] > lit2[0]) return error.InvalidGrammarSyntax;
                var bs = ByteSet{};
                bs.setRange(lit[0], lit2[0]);
                return .{ .terminal = try self.builder.addByteSet(bs) };
            }
            self.pos = saved;

            if (case_ins) {
                var pat = std.ArrayListUnmanaged(u8){};
                defer pat.deinit(self.allocator);
                try pat.appendSlice(self.allocator, "(?i:");
                try appendEscapedRegexLiteral(self.allocator, &pat, lit);
                try pat.append(self.allocator, ')');
                return .{ .terminal = try self.builder.addRegex(pat.items) };
            }
            return .{ .terminal = try self.builder.addLiteral(lit) };
        }
        if (c == '/') {
            const pat = try parseRegexSlashLiteral(self.allocator, self.src, &self.pos);
            defer self.allocator.free(pat);
            return .{ .terminal = try self.builder.addRegex(pat) };
        }
        if (isIdentStart(c)) {
            const start = self.pos;
            while (self.pos < self.src.len and isIdentCont(self.src[self.pos])) : (self.pos += 1) {}
            const name = self.src[start..self.pos];
            if (self.term_map.get(name)) |tid| return .{ .terminal = tid };
            if (self.rule_map.get(name)) |rid| return .{ .nonterminal = rid };
            return error.UndefinedSymbol;
        }
        return error.InvalidGrammarSyntax;
    }
};

/// Compiles a Lark grammar (`start: ...`, `UPPER: /regex/`, `%ignore ...`, `%import common.*`).
pub fn compileLark(allocator: std.mem.Allocator, source: []const u8) CfgError!CompiledGrammar {
    if (source.len == 0) return error.InvalidGrammarSyntax;
    if (source.len > MAX_GRAMMAR_SOURCE_BYTES) return error.GrammarTooLarge;

    var builder = GrammarBuilder.init(allocator);
    defer builder.deinit();

    var defs = std.ArrayListUnmanaged(LarkDef){};
    defer {
        for (defs.items) |*d| d.body.deinit(allocator);
        defs.deinit(allocator);
    }
    var ignores = std.ArrayListUnmanaged(LarkIgnoreSpec){};
    defer {
        for (ignores.items) |ig| switch (ig) {
            .regex => |r| allocator.free(r),
            .literal => |l| allocator.free(l),
            .ref_name => |n| allocator.free(n),
        };
        ignores.deinit(allocator);
    }

    var rule_map = std.StringHashMapUnmanaged(u32){};
    defer rule_map.deinit(allocator);
    var term_map = std.StringHashMapUnmanaged(u32){};
    defer term_map.deinit(allocator);
    // Maps terminal names -> regex pattern strings (for `%ignore TERM_NAME`)
    var term_regex_src = std.StringHashMapUnmanaged([]u8){};
    defer {
        var it = term_regex_src.valueIterator();
        while (it.next()) |v| allocator.free(v.*);
        term_regex_src.deinit(allocator);
    }

    // Pass 1: split logical definitions and directives
    var line_it = std.mem.splitScalar(u8, source, '\n');
    while (line_it.next()) |raw_line| {
        const clean = std.mem.trim(u8, stripLineComment(raw_line, true), " \t\r");
        if (clean.len == 0) continue;

        if (clean[0] == '%') {
            if (std.mem.startsWith(u8, clean, "%ignore")) {
                var p: usize = "%ignore".len;
                while (p < clean.len and (clean[p] == ' ' or clean[p] == '\t')) : (p += 1) {}
                if (p >= clean.len) return error.InvalidGrammarSyntax;
                if (clean[p] == '/') {
                    const pat = try parseRegexSlashLiteral(allocator, clean, &p);
                    errdefer allocator.free(pat);
                    try ignores.append(allocator, .{ .regex = pat });
                } else if (clean[p] == '"' or clean[p] == '\'') {
                    const lit = try decodeQuotedString(allocator, clean, &p, clean[p]);
                    errdefer allocator.free(lit);
                    try ignores.append(allocator, .{ .literal = lit });
                } else if (isIdentStart(clean[p])) {
                    const s = p;
                    while (p < clean.len and isIdentCont(clean[p])) : (p += 1) {}
                    const ref_name = try allocator.dupe(u8, clean[s..p]);
                    errdefer allocator.free(ref_name);
                    try ignores.append(allocator, .{ .ref_name = ref_name });
                } else {
                    return error.InvalidGrammarSyntax;
                }
            } else if (std.mem.startsWith(u8, clean, "%import")) {
                var rest = std.mem.trim(u8, clean["%import".len..], " \t");
                if (!std.mem.startsWith(u8, rest, "common")) return error.InvalidGrammarSyntax;
                rest = std.mem.trim(u8, rest["common".len..], " \t");
                if (rest.len == 0) return error.InvalidGrammarSyntax;
                if (rest[0] == '.') {
                    rest = rest[1..];
                    var name_end: usize = 0;
                    while (name_end < rest.len and isIdentCont(rest[name_end])) : (name_end += 1) {}
                    const cname = rest[0..name_end];
                    const pat = lookupLarkCommon(cname) orelse return error.UndefinedSymbol;
                    var alias: []const u8 = cname;
                    const after = std.mem.trim(u8, rest[name_end..], " \t");
                    if (std.mem.startsWith(u8, after, "->")) {
                        alias = std.mem.trim(u8, after[2..], " \t");
                        if (alias.len == 0) return error.InvalidGrammarSyntax;
                    }
                    const tid = try builder.addRegex(pat);
                    try term_map.put(allocator, alias, tid);
                    const pat_dup = try allocator.dupe(u8, pat);
                    errdefer allocator.free(pat_dup);
                    if (term_regex_src.fetchRemove(alias)) |old| allocator.free(old.value);
                    try term_regex_src.put(allocator, alias, pat_dup);
                } else if (rest[0] == '(') {
                    const close = std.mem.indexOfScalar(u8, rest, ')') orelse return error.InvalidGrammarSyntax;
                    var items_it = std.mem.splitScalar(u8, rest[1..close], ',');
                    while (items_it.next()) |it_raw| {
                        const cname = std.mem.trim(u8, it_raw, " \t");
                        if (cname.len == 0) continue;
                        const pat = lookupLarkCommon(cname) orelse return error.UndefinedSymbol;
                        const tid = try builder.addRegex(pat);
                        try term_map.put(allocator, cname, tid);
                        const pat_dup = try allocator.dupe(u8, pat);
                        errdefer allocator.free(pat_dup);
                        if (term_regex_src.fetchRemove(cname)) |old| allocator.free(old.value);
                        try term_regex_src.put(allocator, cname, pat_dup);
                    }
                } else {
                    return error.InvalidGrammarSyntax;
                }
            } else {
                // Ignore unknown harmless directives like %declare
            }
            continue;
        }

        if (isLarkLineDefStart(clean)) {
            var p: usize = 0;
            if (clean[p] == '?' or clean[p] == '!') p += 1;
            const name_start = p;
            while (p < clean.len and isIdentCont(clean[p])) : (p += 1) {}
            const name = clean[name_start..p];
            // Skip optional priority `.N`
            if (p < clean.len and clean[p] == '.') {
                p += 1;
                while (p < clean.len and clean[p] >= '0' and clean[p] <= '9') : (p += 1) {}
            }
            while (p < clean.len and (clean[p] == ' ' or clean[p] == '\t')) : (p += 1) {}
            if (p >= clean.len or clean[p] != ':') return error.InvalidGrammarSyntax;
            p += 1;
            const body_slice = std.mem.trim(u8, clean[p..], " \t");

            var is_term_name = false;
            for (name) |ch| {
                if (ch >= 'A' and ch <= 'Z') {
                    is_term_name = true;
                    break;
                } else if (ch >= 'a' and ch <= 'z') {
                    is_term_name = false;
                    break;
                }
            }

            var body = std.ArrayListUnmanaged(u8){};
            var owns_body = true;
            errdefer if (owns_body) body.deinit(allocator);
            try body.appendSlice(allocator, body_slice);
            try defs.append(allocator, .{
                .name = name,
                .body = body,
                .is_terminal_name = is_term_name,
            });
            owns_body = false;
        } else {
            // Continuation of previous definition (amortized O(1) append)
            if (defs.items.len == 0) return error.InvalidGrammarSyntax;
            const prev = &defs.items[defs.items.len - 1];
            try prev.body.append(allocator, '\n');
            try prev.body.appendSlice(allocator, clean);
        }
    }

    // Pass 2: pre-register single-atom terminal definitions and all rule IDs
    const def_compiled_as_term = try allocator.alloc(bool, defs.items.len);
    defer allocator.free(def_compiled_as_term);
    @memset(def_compiled_as_term, false);

    for (defs.items, 0..) |d, di| {
        const body_bytes = d.body.items;
        if (d.is_terminal_name) {
            // Check if body is a single /regex/ or "literal"
            var p: usize = 0;
            while (p < body_bytes.len and (body_bytes[p] == ' ' or body_bytes[p] == '\t' or body_bytes[p] == '\n')) : (p += 1) {}
            if (p < body_bytes.len and body_bytes[p] == '/') {
                const pat = parseRegexSlashLiteral(allocator, body_bytes, &p) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => null,
                };
                if (pat) |pat_ok| {
                    defer allocator.free(pat_ok);
                    while (p < body_bytes.len and (body_bytes[p] == ' ' or body_bytes[p] == '\t' or body_bytes[p] == '\n')) : (p += 1) {}
                    if (p == body_bytes.len) {
                        const tid = try builder.addRegex(pat_ok);
                        try term_map.put(allocator, d.name, tid);
                        const pat_dup = try allocator.dupe(u8, pat_ok);
                        errdefer allocator.free(pat_dup);
                        if (term_regex_src.fetchRemove(d.name)) |old| allocator.free(old.value);
                        try term_regex_src.put(allocator, d.name, pat_dup);
                        def_compiled_as_term[di] = true;
                        continue;
                    }
                }
            } else if (p < body_bytes.len and (body_bytes[p] == '"' or body_bytes[p] == '\'')) {
                const lit = decodeQuotedString(allocator, body_bytes, &p, body_bytes[p]) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => null,
                };
                if (lit) |lit_ok| {
                    defer allocator.free(lit_ok);
                    while (p < body_bytes.len and (body_bytes[p] == ' ' or body_bytes[p] == '\t' or body_bytes[p] == '\n')) : (p += 1) {}
                    if (p == body_bytes.len) {
                        const tid = try builder.addLiteral(lit_ok);
                        try term_map.put(allocator, d.name, tid);
                        var esc = std.ArrayListUnmanaged(u8){};
                        defer esc.deinit(allocator);
                        try appendEscapedRegexLiteral(allocator, &esc, lit_ok);
                        const esc_owned = try esc.toOwnedSlice(allocator);
                        errdefer allocator.free(esc_owned);
                        if (term_regex_src.fetchRemove(d.name)) |old| allocator.free(old.value);
                        try term_regex_src.put(allocator, d.name, esc_owned);
                        def_compiled_as_term[di] = true;
                        continue;
                    }
                }
            }
        }
        // Otherwise register as a CFG rule (handles both lowercase rules and compound UPPER terminals)
        if (!rule_map.contains(d.name)) {
            const rid = try builder.newRule();
            try rule_map.put(allocator, d.name, rid);
        }
    }

    // Pass 3: compile all non-atomic rule bodies
    for (defs.items, 0..) |d, di| {
        if (def_compiled_as_term[di]) continue;
        const body_bytes = d.body.items;
        const rid = rule_map.get(d.name).?;
        var ep = LarkExprParser{
            .allocator = allocator,
            .builder = &builder,
            .rule_map = &rule_map,
            .term_map = &term_map,
            .src = body_bytes,
        };
        try ep.parseRuleBody(rid);
        ep.skipWs();
        if (ep.pos != body_bytes.len) return error.InvalidGrammarSyntax;
    }

    // Pass 4: register %ignore directives
    for (ignores.items) |ig| {
        switch (ig) {
            .regex => |r| try builder.addIgnoreRegex(r),
            .literal => |l| try builder.addIgnoreLiteral(l),
            .ref_name => |n| {
                if (term_regex_src.get(n)) |pat| {
                    try builder.addIgnoreRegex(pat);
                } else {
                    return error.UndefinedSymbol;
                }
            },
        }
    }

    const start_rid = rule_map.get("start") orelse return error.MissingStartRule;
    builder.setStartRule(start_rid);
    return builder.build();
}

// =============================================================================
// 3. GBNF / EBNF Grammar Parser -> CompiledGrammar
// =============================================================================

fn isGbnfLineDefStart(line: []const u8) bool {
    var i: usize = 0;
    while (i < line.len and (line[i] == ' ' or line[i] == '\t')) : (i += 1) {}
    if (i >= line.len or !isIdentStart(line[i])) return false;
    while (i < line.len and isGbnfIdentCont(line[i])) : (i += 1) {}
    while (i < line.len and (line[i] == ' ' or line[i] == '\t')) : (i += 1) {}
    return i + 2 < line.len and line[i] == ':' and line[i + 1] == ':' and line[i + 2] == '=';
}

const GbnfExprParser = struct {
    allocator: std.mem.Allocator,
    builder: *GrammarBuilder,
    rule_map: *const std.StringHashMapUnmanaged(u32),
    src: []const u8,
    pos: usize = 0,
    depth: u32 = 0,

    const MAX_DEPTH: u32 = 64;

    fn skipWs(self: *GbnfExprParser) void {
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
                self.pos += 1;
            } else break;
        }
    }

    fn parseRuleBody(self: *GbnfExprParser, target_rule: u32) CfgError!void {
        self.depth += 1;
        defer self.depth -= 1;
        if (self.depth > MAX_DEPTH) return error.GrammarComplexityExceeded;

        while (true) {
            self.skipWs();
            var seq = std.ArrayListUnmanaged(Symbol){};
            defer seq.deinit(self.allocator);

            while (self.pos < self.src.len) {
                self.skipWs();
                if (self.pos >= self.src.len) break;
                const c = self.src[self.pos];
                if (c == '|' or c == ')') break;
                const sym = try self.parseQuantifiedAtom();
                try seq.append(self.allocator, sym);
            }

            try self.builder.addProduction(target_rule, seq.items);
            self.skipWs();
            if (self.pos < self.src.len and self.src[self.pos] == '|') {
                self.pos += 1;
                continue;
            }
            break;
        }
    }

    fn parseQuantifiedAtom(self: *GbnfExprParser) CfgError!Symbol {
        var sym = try self.parseAtom();
        while (true) {
            self.skipWs();
            if (self.pos >= self.src.len) break;
            const c = self.src[self.pos];
            if (c == '*') {
                self.pos += 1;
                sym = .{ .nonterminal = try self.builder.makeStar(sym) };
            } else if (c == '+') {
                self.pos += 1;
                sym = .{ .nonterminal = try self.builder.makePlus(sym) };
            } else if (c == '?') {
                self.pos += 1;
                sym = .{ .nonterminal = try self.builder.makeOptional(sym) };
            } else if (c == '{') {
                const q = try self.parseBraceRange();
                sym = .{ .nonterminal = try self.builder.makeRepeat(sym, q.min, q.max) };
            } else {
                break;
            }
        }
        return sym;
    }

    fn parseUint(self: *GbnfExprParser) CfgError!u32 {
        var val: u32 = 0;
        var has = false;
        while (self.pos < self.src.len and self.src[self.pos] >= '0' and self.src[self.pos] <= '9') {
            has = true;
            if (val > MAX_REPEAT_EXPAND) return error.GrammarComplexityExceeded;
            val = val * 10 + (self.src[self.pos] - '0');
            self.pos += 1;
        }
        if (!has) return error.InvalidGrammarSyntax;
        return val;
    }

    fn parseBraceRange(self: *GbnfExprParser) CfgError!struct { min: u32, max: ?u32 } {
        self.pos += 1; // '{'
        self.skipWs();
        const lo = try self.parseUint();
        self.skipWs();
        if (self.pos < self.src.len and self.src[self.pos] == '}') {
            self.pos += 1;
            return .{ .min = lo, .max = lo };
        }
        if (self.pos >= self.src.len or self.src[self.pos] != ',') return error.InvalidGrammarSyntax;
        self.pos += 1;
        self.skipWs();
        if (self.pos < self.src.len and self.src[self.pos] == '}') {
            self.pos += 1;
            return .{ .min = lo, .max = null };
        }
        const hi = try self.parseUint();
        self.skipWs();
        if (self.pos >= self.src.len or self.src[self.pos] != '}') return error.InvalidGrammarSyntax;
        self.pos += 1;
        return .{ .min = lo, .max = hi };
    }

    fn parseCharClassRaw(self: *GbnfExprParser) CfgError![]const u8 {
        const start = self.pos;
        if (self.pos >= self.src.len or self.src[self.pos] != '[') return error.InvalidGrammarSyntax;
        self.pos += 1;
        if (self.pos < self.src.len and self.src[self.pos] == '^') self.pos += 1;
        var first = true;
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c == '\\') {
                if (self.pos + 1 >= self.src.len) return error.InvalidGrammarSyntax;
                self.pos += 2;
                first = false;
                continue;
            }
            if (c == ']' and !first) {
                self.pos += 1;
                return self.src[start..self.pos];
            }
            self.pos += 1;
            first = false;
        }
        return error.InvalidGrammarSyntax;
    }

    fn parseAtom(self: *GbnfExprParser) CfgError!Symbol {
        self.skipWs();
        if (self.pos >= self.src.len) return error.InvalidGrammarSyntax;
        const c = self.src[self.pos];

        if (c == '(') {
            self.pos += 1;
            const sub_rule = try self.builder.newRule();
            try self.parseRuleBody(sub_rule);
            self.skipWs();
            if (self.pos >= self.src.len or self.src[self.pos] != ')') return error.InvalidGrammarSyntax;
            self.pos += 1;
            return .{ .nonterminal = sub_rule };
        }
        if (c == '"') {
            const lit = try decodeQuotedString(self.allocator, self.src, &self.pos, '"');
            defer self.allocator.free(lit);
            return .{ .terminal = try self.builder.addLiteral(lit) };
        }
        if (c == '[') {
            const cc_slice = try self.parseCharClassRaw();
            return .{ .terminal = try self.builder.addRegex(cc_slice) };
        }
        if (c == '.') {
            self.pos += 1;
            return .{ .terminal = try self.builder.addRegex(".") };
        }
        if (isIdentStart(c)) {
            const start = self.pos;
            while (self.pos < self.src.len and isGbnfIdentCont(self.src[self.pos])) : (self.pos += 1) {}
            const name = self.src[start..self.pos];
            const rid = self.rule_map.get(name) orelse return error.UndefinedSymbol;
            return .{ .nonterminal = rid };
        }
        return error.InvalidGrammarSyntax;
    }
};

/// Compiles a GBNF / EBNF grammar (`root ::= ...`, `"literal"`, `[a-z]`, `{m,n}`).
pub fn compileGbnf(allocator: std.mem.Allocator, source: []const u8) CfgError!CompiledGrammar {
    if (source.len == 0) return error.InvalidGrammarSyntax;
    if (source.len > MAX_GRAMMAR_SOURCE_BYTES) return error.GrammarTooLarge;

    var builder = GrammarBuilder.init(allocator);
    defer builder.deinit();

    const GbnfDef = struct { name: []const u8, body: std.ArrayListUnmanaged(u8) };
    var defs = std.ArrayListUnmanaged(GbnfDef){};
    defer {
        for (defs.items) |*d| d.body.deinit(allocator);
        defs.deinit(allocator);
    }

    var rule_map = std.StringHashMapUnmanaged(u32){};
    defer rule_map.deinit(allocator);

    var line_it = std.mem.splitScalar(u8, source, '\n');
    while (line_it.next()) |raw_line| {
        const clean = std.mem.trim(u8, stripLineComment(raw_line, false), " \t\r");
        if (clean.len == 0) continue;

        if (isGbnfLineDefStart(clean)) {
            var p: usize = 0;
            while (p < clean.len and isGbnfIdentCont(clean[p])) : (p += 1) {}
            const name = clean[0..p];
            while (p < clean.len and (clean[p] == ' ' or clean[p] == '\t')) : (p += 1) {}
            if (p + 3 > clean.len or !std.mem.eql(u8, clean[p .. p + 3], "::=")) return error.InvalidGrammarSyntax;
            p += 3;
            const body_slice = std.mem.trim(u8, clean[p..], " \t");
            var body = std.ArrayListUnmanaged(u8){};
            var owns_body = true;
            errdefer if (owns_body) body.deinit(allocator);
            try body.appendSlice(allocator, body_slice);
            try defs.append(allocator, .{ .name = name, .body = body });
            owns_body = false;
            if (!rule_map.contains(name)) {
                const rid = try builder.newRule();
                try rule_map.put(allocator, name, rid);
            }
        } else {
            if (defs.items.len == 0) return error.InvalidGrammarSyntax;
            const prev = &defs.items[defs.items.len - 1];
            try prev.body.append(allocator, '\n');
            try prev.body.appendSlice(allocator, clean);
        }
    }

    for (defs.items) |d| {
        const body_bytes = d.body.items;
        const rid = rule_map.get(d.name).?;
        var ep = GbnfExprParser{
            .allocator = allocator,
            .builder = &builder,
            .rule_map = &rule_map,
            .src = body_bytes,
        };
        try ep.parseRuleBody(rid);
        ep.skipWs();
        if (ep.pos != body_bytes.len) return error.InvalidGrammarSyntax;
    }

    const root_rid = rule_map.get("root") orelse return error.MissingStartRule;
    builder.setStartRule(root_rid);
    return builder.build();
}

// =============================================================================
// 4. Persistent Arena Earley Parser + Active Terminal Scanner + Mask Cache
// =============================================================================

const EarleyItem = struct {
    prod_id: u32,
    dot: u16,
    origin: u32,
};

const ActiveScan = struct {
    term_id: u32,
    sub_state: u32,
    origin: u32,
};

const Frame = struct {
    items_off: u32,
    items_len: u32,
    scans_off: u32,
    scans_len: u32,
    exp_terms_off: u32,
    exp_terms_len: u32,
    is_accepting: bool,
    hash_valid: bool = false,
    summary_hash: [16]u8,
};

const CanonItem = struct {
    is_self: u8,
    prod_id: u32,
    dot: u16,
    origin_hash: [16]u8,
};

const CanonScan = struct {
    term_id: u32,
    sub_state: u32,
    origin_hash: [16]u8,
};

const ArenaMark = struct {
    frames_len: usize,
    items_len: usize,
    scans_len: usize,
    exp_terms_len: usize,
};

pub const CfgMaskCacheEntry = struct {
    valid: bool = false,
    hash: [16]u8 = .{0} ** 16,
    vocab_ptr: usize = 0,
    bitmap_words: usize = 0,
    allowed_count: u32 = 0,
    all_ones: bool = false,
    mask_wyhash: u64 = 0,
    bits: []u32 = &.{},
    hash_next: i16 = -1,
    hash_bucket: u16 = 0,
    lru_prev: i16 = -1,
    lru_next: i16 = -1,
};

fn CfgMaskCacheImpl(comptime CAP: usize) type {
    comptime {
        std.debug.assert(CAP > 0 and CAP <= 4096);
        std.debug.assert((CAP & (CAP - 1)) == 0);
    }
    const BUCKET_COUNT: usize = CAP * 2;
    return struct {
        const Self = @This();

        entries: [CAP]CfgMaskCacheEntry = [_]CfgMaskCacheEntry{.{}} ** CAP,
        buckets: [BUCKET_COUNT]i16 = [_]i16{-1} ** BUCKET_COUNT,
        lru_head: i16 = -1,
        lru_tail: i16 = -1,
        free_head: i16 = -1,
        next_fresh: u16 = 0,
        used_count: u16 = 0,

        fn hashBucket(hash: [16]u8, vocab_ptr: usize, bitmap_words: usize) u16 {
            const lo = std.mem.readInt(u64, hash[0..8], .little);
            const hi = std.mem.readInt(u64, hash[8..16], .little);
            var x: u64 = lo ^ (hi *% 0x9E37_79B9_7F4A_7C15);
            x ^= @as(u64, vocab_ptr) *% 0xBF58_476D_1CE4_E5B9;
            x ^= @as(u64, bitmap_words) *% 0x94D0_49BB_1331_11EB;
            x ^= x >> 30;
            x *%= 0xBF58_476D_1CE4_E5B9;
            x ^= x >> 27;
            return @intCast(x & (BUCKET_COUNT - 1));
        }

        fn unlinkLru(self: *Self, idx: i16) void {
            const e = &self.entries[@intCast(idx)];
            if (e.lru_prev != -1) {
                self.entries[@intCast(e.lru_prev)].lru_next = e.lru_next;
            } else {
                self.lru_head = e.lru_next;
            }
            if (e.lru_next != -1) {
                self.entries[@intCast(e.lru_next)].lru_prev = e.lru_prev;
            } else {
                self.lru_tail = e.lru_prev;
            }
            e.lru_prev = -1;
            e.lru_next = -1;
        }

        fn pushLruFront(self: *Self, idx: i16) void {
            const e = &self.entries[@intCast(idx)];
            e.lru_prev = -1;
            e.lru_next = self.lru_head;
            if (self.lru_head != -1) {
                self.entries[@intCast(self.lru_head)].lru_prev = idx;
            } else {
                self.lru_tail = idx;
            }
            self.lru_head = idx;
        }

        fn touchLru(self: *Self, idx: i16) void {
            if (self.lru_head == idx) return;
            self.unlinkLru(idx);
            self.pushLruFront(idx);
        }

        fn unlinkHash(self: *Self, idx: i16) void {
            const b = self.entries[@intCast(idx)].hash_bucket;
            var cur = self.buckets[b];
            var prev: i16 = -1;
            while (cur != -1) {
                const next = self.entries[@intCast(cur)].hash_next;
                if (cur == idx) {
                    if (prev == -1) {
                        self.buckets[b] = next;
                    } else {
                        self.entries[@intCast(prev)].hash_next = next;
                    }
                    self.entries[@intCast(idx)].hash_next = -1;
                    return;
                }
                prev = cur;
                cur = next;
            }
        }

        fn pushHash(self: *Self, idx: i16, b: u16) void {
            const e = &self.entries[@intCast(idx)];
            e.hash_bucket = b;
            e.hash_next = self.buckets[b];
            self.buckets[b] = idx;
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            for (&self.entries) |*e| {
                if (e.bits.len > 0) allocator.free(e.bits);
                e.* = .{};
            }
            self.buckets = [_]i16{-1} ** BUCKET_COUNT;
            self.lru_head = -1;
            self.lru_tail = -1;
            self.free_head = -1;
            self.next_fresh = 0;
            self.used_count = 0;
        }

        pub fn lookup(self: *Self, hash: [16]u8, vocab_ptr: usize, bitmap_words: usize) ?*CfgMaskCacheEntry {
            const b = hashBucket(hash, vocab_ptr, bitmap_words);
            var cur = self.buckets[b];
            while (cur != -1) {
                const e = &self.entries[@intCast(cur)];
                if (e.valid and e.vocab_ptr == vocab_ptr and e.bitmap_words == bitmap_words and
                    std.mem.eql(u8, &e.hash, &hash))
                {
                    self.touchLru(cur);
                    return e;
                }
                cur = e.hash_next;
            }
            return null;
        }

        pub fn insertWithHash(
            self: *Self,
            allocator: std.mem.Allocator,
            hash: [16]u8,
            vocab_ptr: usize,
            bits: []const u32,
            allowed_count: usize,
            all_ones: bool,
            mask_wyhash: u64,
        ) !void {
            const b = hashBucket(hash, vocab_ptr, bits.len);
            var cur = self.buckets[b];
            while (cur != -1) {
                const e = &self.entries[@intCast(cur)];
                if (e.valid and e.vocab_ptr == vocab_ptr and e.bitmap_words == bits.len and
                    std.mem.eql(u8, &e.hash, &hash))
                {
                    @memcpy(e.bits, bits);
                    e.allowed_count = @intCast(allowed_count);
                    e.all_ones = all_ones;
                    e.mask_wyhash = mask_wyhash;
                    self.touchLru(cur);
                    return;
                }
                cur = e.hash_next;
            }

            const slot_idx: i16 = blk: {
                if (self.free_head != -1) {
                    const idx = self.free_head;
                    self.free_head = self.entries[@intCast(idx)].lru_next;
                    self.entries[@intCast(idx)].lru_next = -1;
                    break :blk idx;
                }
                if (self.next_fresh < CAP) {
                    const idx: i16 = @intCast(self.next_fresh);
                    self.next_fresh += 1;
                    break :blk idx;
                }
                break :blk self.lru_tail;
            };

            const slot = &self.entries[@intCast(slot_idx)];
            if (slot.valid) {
                self.unlinkHash(slot_idx);
                self.unlinkLru(slot_idx);
                slot.valid = false;
                self.used_count -= 1;
            }

            if (slot.bits.len != bits.len) {
                if (slot.bits.len > 0) allocator.free(slot.bits);
                slot.bits = &.{};
                slot.bits = allocator.alloc(u32, bits.len) catch |err| {
                    slot.lru_next = self.free_head;
                    self.free_head = slot_idx;
                    return err;
                };
            }

            @memcpy(slot.bits, bits);
            slot.valid = true;
            slot.hash = hash;
            slot.vocab_ptr = vocab_ptr;
            slot.bitmap_words = bits.len;
            slot.allowed_count = @intCast(allowed_count);
            slot.all_ones = all_ones;
            slot.mask_wyhash = mask_wyhash;
            self.pushHash(slot_idx, b);
            self.pushLruFront(slot_idx);
            self.used_count += 1;
        }

        pub fn insert(
            self: *Self,
            allocator: std.mem.Allocator,
            hash: [16]u8,
            vocab_ptr: usize,
            bits: []const u32,
            allowed_count: usize,
            all_ones: bool,
        ) !void {
            const wy = std.hash.Wyhash.hash(rx_mod.MASK_WYHASH_SEED, std.mem.sliceAsBytes(bits));
            try self.insertWithHash(allocator, hash, vocab_ptr, bits, allowed_count, all_ones, wy);
        }
    };
}

const CfgMaskCache = CfgMaskCacheImpl(MASK_CACHE_CAPACITY);

pub const SharedCfgMaskCache = struct {
    mu: std.Thread.Mutex = .{},
    allocator: std.mem.Allocator,
    cache: CfgMaskCacheImpl(SHARED_MASK_CACHE_CAPACITY) = .{},

    pub fn init(allocator: std.mem.Allocator) SharedCfgMaskCache {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *SharedCfgMaskCache) void {
        self.mu.lock();
        defer self.mu.unlock();
        self.cache.deinit(self.allocator);
    }

    pub fn lookupCopy(
        self: *SharedCfgMaskCache,
        hash: [16]u8,
        vocab_ptr: usize,
        out_words: []u32,
    ) ?rx_mod.MaskFillResult {
        self.mu.lock();
        defer self.mu.unlock();
        if (self.cache.lookup(hash, vocab_ptr, out_words.len)) |hit| {
            @memcpy(out_words, hit.bits);
            return .{
                .allowed_count = hit.allowed_count,
                .mask_wyhash = hit.mask_wyhash,
                .all_ones = hit.all_ones,
            };
        }
        return null;
    }

    pub fn isAllOnes(self: *SharedCfgMaskCache, hash: [16]u8, vocab_ptr: usize, bitmap_words: usize) bool {
        self.mu.lock();
        defer self.mu.unlock();
        if (self.cache.lookup(hash, vocab_ptr, bitmap_words)) |hit| {
            return hit.all_ones;
        }
        return false;
    }

    pub fn insert(
        self: *SharedCfgMaskCache,
        hash: [16]u8,
        vocab_ptr: usize,
        bits: []const u32,
        res: rx_mod.MaskFillResult,
    ) !void {
        self.mu.lock();
        defer self.mu.unlock();
        try self.cache.insertWithHash(
            self.allocator,
            hash,
            vocab_ptr,
            bits,
            res.allowed_count,
            res.all_ones,
            res.mask_wyhash,
        );
    }
};

/// Reference-counted compiled CFG + thread-safe regex-DFA synchronization and
/// warmed 512-entry cross-request mask cache.
pub const SharedCompiledGrammar = struct {
    allocator: std.mem.Allocator,
    refs: std.atomic.Value(u32),
    grammar_mu: std.Thread.Mutex = .{},
    grammar: CompiledGrammar,
    shared_cache: SharedCfgMaskCache,

    /// Transfers ownership of `grammar` into a ref-counted handle (refs = 1).
    /// On allocation failure, caller retains ownership of `grammar`.
    pub fn create(allocator: std.mem.Allocator, grammar: CompiledGrammar) !*SharedCompiledGrammar {
        const ptr = try allocator.create(SharedCompiledGrammar);
        ptr.* = .{
            .allocator = allocator,
            .refs = std.atomic.Value(u32).init(1),
            .grammar = grammar,
            .shared_cache = SharedCfgMaskCache.init(allocator),
        };
        return ptr;
    }

    pub fn acquire(self: *SharedCompiledGrammar) void {
        _ = self.refs.fetchAdd(1, .monotonic);
    }

    pub fn release(self: *SharedCompiledGrammar) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            const alloc = self.allocator;
            self.shared_cache.deinit();
            self.grammar.deinit();
            alloc.destroy(self);
        }
    }
};

pub const EarleyCursor = struct {
    state: u32,
    finished: bool = false,
};

pub const EarleyStepResult = union(enum) {
    advanced: EarleyCursor,
    finished,
    invalid,
};

pub const EarleyEvaluator = struct {
    allocator: std.mem.Allocator,
    grammar: *CompiledGrammar,
    owns_grammar: bool,
    shared_grammar: ?*SharedCompiledGrammar = null,
    shared_mask_cache: ?*SharedCfgMaskCache = null,

    // Persistent parent-linked Earley chart arena (committed prefix + speculative tail)
    frames: std.ArrayListUnmanaged(Frame) = .{},
    items_pool: std.ArrayListUnmanaged(EarleyItem) = .{},
    scans_pool: std.ArrayListUnmanaged(ActiveScan) = .{},
    exp_terms_pool: std.ArrayListUnmanaged(u32) = .{},

    committed_state: u32 = 0,
    committed_mark: ArenaMark = .{ .frames_len = 0, .items_len = 0, .scans_len = 0, .exp_terms_len = 0 },
    finished: bool = false,
    next_compact_at: usize = COMPACT_THRESHOLD_FRAMES,
    max_pool_bytes: usize = MAX_TOTAL_POOL_BYTES,
    hash_computations: usize = 0,
    compaction_attempts: usize = 0,

    // Reusable per-step deduplication & structural-hash scratch buffers (zero per-byte heap allocs)
    scratch_items: std.ArrayListUnmanaged(EarleyItem) = .{},
    scratch_item_set: std.AutoHashMapUnmanaged(EarleyItem, void) = .{},
    scratch_scans: std.ArrayListUnmanaged(ActiveScan) = .{},
    scratch_scan_set: std.AutoHashMapUnmanaged(ActiveScan, void) = .{},
    scratch_exp_terms: std.ArrayListUnmanaged(u32) = .{},
    scratch_exp_set: std.AutoHashMapUnmanaged(u32, void) = .{},
    hash_items_scratch: std.ArrayListUnmanaged(CanonItem) = .{},
    hash_scans_scratch: std.ArrayListUnmanaged(CanonScan) = .{},
    hash_bytes_scratch: std.ArrayListUnmanaged(u8) = .{},
    hash_work_stack: std.ArrayListUnmanaged(u32) = .{},

    mask_cache: CfgMaskCache = .{},

    /// Wraps `grammar` in a heap-owned `EarleyEvaluator`. On error, ownership of
    /// `grammar` remains with the caller.
    pub fn initOwned(allocator: std.mem.Allocator, grammar: CompiledGrammar) CfgError!EarleyEvaluator {
        const ptr = try allocator.create(CompiledGrammar);
        errdefer allocator.destroy(ptr);
        ptr.* = grammar;
        var ev = try initBorrowed(allocator, ptr);
        ev.owns_grammar = true;
        return ev;
    }

    pub fn initBorrowed(allocator: std.mem.Allocator, grammar: *CompiledGrammar) CfgError!EarleyEvaluator {
        var self = EarleyEvaluator{
            .allocator = allocator,
            .grammar = grammar,
            .owns_grammar = false,
        };
        errdefer self.deinit();

        // Build initial Earley frame 0: seed (aug_start_prod, dot=0, origin=0)
        self.clearScratch();
        const start_item = EarleyItem{
            .prod_id = grammar.aug_start_prod,
            .dot = 0,
            .origin = 0,
        };
        try self.addScratchItem(start_item);
        const s0 = try self.finalizeFrame(0, true);
        self.committed_state = s0;
        self.committed_mark = self.mark();
        return self;
    }

    /// Creates an evaluator backed by a ref-counted `SharedCompiledGrammar` with
    /// thread-safe regex-DFA synchronization and cross-request warmed mask cache.
    pub fn initShared(allocator: std.mem.Allocator, shared: *SharedCompiledGrammar) CfgError!EarleyEvaluator {
        shared.acquire();
        var self = EarleyEvaluator{
            .allocator = allocator,
            .grammar = &shared.grammar,
            .owns_grammar = false,
            .shared_grammar = shared,
            .shared_mask_cache = &shared.shared_cache,
        };
        errdefer self.deinit();

        self.clearScratch();
        const start_item = EarleyItem{
            .prod_id = shared.grammar.aug_start_prod,
            .dot = 0,
            .origin = 0,
        };
        try self.addScratchItem(start_item);
        const s0 = try self.finalizeFrame(0, true);
        self.committed_state = s0;
        self.committed_mark = self.mark();
        return self;
    }

    /// Attaches an optional thread-safe shared mask cache consulted on thread-local misses.
    pub fn attachSharedMaskCache(self: *EarleyEvaluator, shared_cache: ?*SharedCfgMaskCache) void {
        self.shared_mask_cache = shared_cache;
    }

    pub fn deinit(self: *EarleyEvaluator) void {
        self.frames.deinit(self.allocator);
        self.items_pool.deinit(self.allocator);
        self.scans_pool.deinit(self.allocator);
        self.exp_terms_pool.deinit(self.allocator);
        self.scratch_items.deinit(self.allocator);
        self.scratch_item_set.deinit(self.allocator);
        self.scratch_scans.deinit(self.allocator);
        self.scratch_scan_set.deinit(self.allocator);
        self.scratch_exp_terms.deinit(self.allocator);
        self.scratch_exp_set.deinit(self.allocator);
        self.hash_items_scratch.deinit(self.allocator);
        self.hash_scans_scratch.deinit(self.allocator);
        self.hash_bytes_scratch.deinit(self.allocator);
        self.hash_work_stack.deinit(self.allocator);
        self.mask_cache.deinit(self.allocator);
        if (self.shared_grammar) |sh| {
            sh.release();
            self.shared_grammar = null;
        } else if (self.owns_grammar) {
            self.grammar.deinit();
            self.allocator.destroy(self.grammar);
        }
    }

    pub inline fn cloneCursor(self: *const EarleyEvaluator) EarleyCursor {
        return .{ .state = self.committed_state, .finished = self.finished };
    }

    /// Returns the 128-bit structural summary hash of `state` when already computed.
    pub inline fn frameSummaryHash(self: *const EarleyEvaluator, state: u32) ?[16]u8 {
        if (state >= self.frames.items.len) return null;
        const f = self.frames.items[state];
        if (!f.hash_valid) return null;
        return f.summary_hash;
    }

    inline fn mark(self: *const EarleyEvaluator) ArenaMark {
        return .{
            .frames_len = self.frames.items.len,
            .items_len = self.items_pool.items.len,
            .scans_len = self.scans_pool.items.len,
            .exp_terms_len = self.exp_terms_pool.items.len,
        };
    }

    inline fn rewindTo(self: *EarleyEvaluator, m: ArenaMark) void {
        self.frames.shrinkRetainingCapacity(m.frames_len);
        self.items_pool.shrinkRetainingCapacity(m.items_len);
        self.scans_pool.shrinkRetainingCapacity(m.scans_len);
        self.exp_terms_pool.shrinkRetainingCapacity(m.exp_terms_len);
    }

    /// O(1) speculative arena cleanup after evaluating a batch / tree of draft tokens.
    pub inline fn rewindSpeculative(self: *EarleyEvaluator) void {
        self.rewindTo(self.committed_mark);
    }

    fn clearScratch(self: *EarleyEvaluator) void {
        self.scratch_items.clearRetainingCapacity();
        self.scratch_item_set.clearRetainingCapacity();
        self.scratch_scans.clearRetainingCapacity();
        self.scratch_scan_set.clearRetainingCapacity();
        self.scratch_exp_terms.clearRetainingCapacity();
        self.scratch_exp_set.clearRetainingCapacity();
    }

    fn addScratchItem(self: *EarleyEvaluator, item: EarleyItem) CfgError!void {
        const gop = try self.scratch_item_set.getOrPut(self.allocator, item);
        if (gop.found_existing) return;
        if (self.scratch_items.items.len >= MAX_EARLEY_ITEMS_PER_FRAME) {
            return error.GrammarComplexityExceeded;
        }
        try self.scratch_items.append(self.allocator, item);
    }

    fn addScratchScan(self: *EarleyEvaluator, scan: ActiveScan) CfgError!void {
        const gop = try self.scratch_scan_set.getOrPut(self.allocator, scan);
        if (gop.found_existing) return;
        if (self.scratch_scans.items.len >= MAX_EARLEY_SCANS_PER_FRAME) {
            return error.GrammarComplexityExceeded;
        }
        try self.scratch_scans.append(self.allocator, scan);
    }

    fn addScratchExpTerm(self: *EarleyEvaluator, tid: u32) CfgError!void {
        const gop = try self.scratch_exp_set.getOrPut(self.allocator, tid);
        if (gop.found_existing) return;
        try self.scratch_exp_terms.append(self.allocator, tid);
    }

    fn advanceOriginOnTerminal(self: *EarleyEvaluator, origin_state: u32, term_id: u32) CfgError!void {
        const oframe = self.frames.items[origin_state];
        const oitems = self.items_pool.items[oframe.items_off .. oframe.items_off + oframe.items_len];
        for (oitems) |oi| {
            const syms = self.grammar.prodSymbols(oi.prod_id);
            if (oi.dot < syms.len) {
                switch (syms[oi.dot]) {
                    .terminal => |t| {
                        if (t == term_id) {
                            try self.addScratchItem(.{
                                .prod_id = oi.prod_id,
                                .dot = oi.dot + 1,
                                .origin = oi.origin,
                            });
                        }
                    },
                    .nonterminal => {},
                }
            }
        }
    }

    fn projectedPoolBytes(
        self: *const EarleyEvaluator,
        add_frames: usize,
        add_items: usize,
        add_scans: usize,
        add_exps: usize,
    ) usize {
        return (self.frames.items.len + add_frames) * @sizeOf(Frame) +
            (self.items_pool.items.len + add_items) * @sizeOf(EarleyItem) +
            (self.scans_pool.items.len + add_scans) * @sizeOf(ActiveScan) +
            (self.exp_terms_pool.items.len + add_exps) * @sizeOf(u32);
    }

    fn finalizeFrame(self: *EarleyEvaluator, new_state_id: u32, compute_hash: bool) CfgError!u32 {
        if (self.frames.items.len >= MAX_TOTAL_FRAMES) return error.GrammarComplexityExceeded;

        // Run Earley closure (Predict + Aycock-Horspool nullable + Complete)
        var steps: usize = 0;
        var idx: usize = 0;
        var is_acc = false;
        const aug_prod = self.grammar.aug_start_prod;
        const aug_len = self.grammar.prods[aug_prod].sym_len;

        while (idx < self.scratch_items.items.len) : (idx += 1) {
            steps += 1;
            if (steps > MAX_CLOSURE_STEPS_PER_BYTE) return error.GrammarComplexityExceeded;
            const item = self.scratch_items.items[idx];
            const prod = self.grammar.prods[item.prod_id];
            const syms = self.grammar.symbols[prod.sym_off .. prod.sym_off + prod.sym_len];

            if (item.dot < syms.len) {
                switch (syms[item.dot]) {
                    .nonterminal => |nt| {
                        const rinfo = self.grammar.rules[nt];
                        var p_i: u32 = 0;
                        while (p_i < rinfo.prod_len) : (p_i += 1) {
                            try self.addScratchItem(.{
                                .prod_id = rinfo.prod_off + p_i,
                                .dot = 0,
                                .origin = new_state_id,
                            });
                        }
                        if (rinfo.nullable) {
                            try self.addScratchItem(.{
                                .prod_id = item.prod_id,
                                .dot = item.dot + 1,
                                .origin = item.origin,
                            });
                        }
                    },
                    .terminal => |tid| {
                        if (self.grammar.term_nullable[tid]) {
                            try self.addScratchItem(.{
                                .prod_id = item.prod_id,
                                .dot = item.dot + 1,
                                .origin = item.origin,
                            });
                        }
                        try self.addScratchExpTerm(tid);
                    },
                }
            } else {
                // Completed production
                if (item.prod_id == aug_prod and item.dot == aug_len and item.origin == 0) {
                    is_acc = true;
                }
                // Aycock-Horspool handles zero-width completions (origin == new_state_id) directly
                if (item.origin < new_state_id) {
                    const lhs_nt = prod.lhs;
                    const oframe = self.frames.items[item.origin];
                    const oitems = self.items_pool.items[oframe.items_off .. oframe.items_off + oframe.items_len];
                    for (oitems) |oi| {
                        const osyms = self.grammar.prodSymbols(oi.prod_id);
                        if (oi.dot < osyms.len) {
                            switch (osyms[oi.dot]) {
                                .nonterminal => |nt| {
                                    if (nt == lhs_nt) {
                                        try self.addScratchItem(.{
                                            .prod_id = oi.prod_id,
                                            .dot = oi.dot + 1,
                                            .origin = oi.origin,
                                        });
                                    }
                                },
                                .terminal => {},
                            }
                        }
                    }
                }
            }
        }

        if (self.projectedPoolBytes(
            1,
            self.scratch_items.items.len,
            self.scratch_scans.items.len,
            self.scratch_exp_terms.items.len,
        ) > self.max_pool_bytes) {
            return error.GrammarComplexityExceeded;
        }

        const saved_mark = self.mark();
        errdefer self.rewindTo(saved_mark);

        const items_off: u32 = @intCast(self.items_pool.items.len);
        const items_len: u32 = @intCast(self.scratch_items.items.len);
        try self.items_pool.appendSlice(self.allocator, self.scratch_items.items);

        const scans_off: u32 = @intCast(self.scans_pool.items.len);
        const scans_len: u32 = @intCast(self.scratch_scans.items.len);
        try self.scans_pool.appendSlice(self.allocator, self.scratch_scans.items);

        const exp_off: u32 = @intCast(self.exp_terms_pool.items.len);
        const exp_len: u32 = @intCast(self.scratch_exp_terms.items.len);
        try self.exp_terms_pool.appendSlice(self.allocator, self.scratch_exp_terms.items);

        const id: u32 = @intCast(self.frames.items.len);
        try self.frames.append(self.allocator, .{
            .items_off = items_off,
            .items_len = items_len,
            .scans_off = scans_off,
            .scans_len = scans_len,
            .exp_terms_off = exp_off,
            .exp_terms_len = exp_len,
            .is_accepting = is_acc,
            .hash_valid = false,
            .summary_hash = .{0} ** 16,
        });
        if (compute_hash) {
            _ = try self.ensureFrameSummaryHash(id);
        }
        return id;
    }

    /// Lazily computes `summary_hash` for `root_fid` and only the strictly
    /// reachable unhashed origin frames it depends on (post-order iterative DAG
    /// walk; origins strictly decrease so termination is guaranteed).
    fn ensureFrameSummaryHash(self: *EarleyEvaluator, root_fid: u32) CfgError![16]u8 {
        if (self.frames.items[root_fid].hash_valid) {
            return self.frames.items[root_fid].summary_hash;
        }
        self.hash_work_stack.clearRetainingCapacity();
        try self.hash_work_stack.append(self.allocator, root_fid);
        while (self.hash_work_stack.items.len > 0) {
            const fid = self.hash_work_stack.items[self.hash_work_stack.items.len - 1];
            if (self.frames.items[fid].hash_valid) {
                _ = self.hash_work_stack.pop();
                continue;
            }
            const f = self.frames.items[fid];
            var pushed_dep = false;
            const items = self.items_pool.items[f.items_off .. f.items_off + f.items_len];
            for (items) |it| {
                if (it.origin != fid and !self.frames.items[it.origin].hash_valid) {
                    try self.hash_work_stack.append(self.allocator, it.origin);
                    pushed_dep = true;
                }
            }
            const scans = self.scans_pool.items[f.scans_off .. f.scans_off + f.scans_len];
            for (scans) |sc| {
                if (!self.frames.items[sc.origin].hash_valid) {
                    try self.hash_work_stack.append(self.allocator, sc.origin);
                    pushed_dep = true;
                }
            }
            if (!pushed_dep) {
                _ = self.hash_work_stack.pop();
                const h = try self.computeSummaryHashForFrame(fid);
                self.frames.items[fid].summary_hash = h;
                self.frames.items[fid].hash_valid = true;
            }
        }
        return self.frames.items[root_fid].summary_hash;
    }

    /// Computes a deterministic 128-bit dual-seed Wyhash bisimulation digest
    /// for frame `fid` using reusable scratch buffers (zero per-byte heap allocs).
    fn computeSummaryHashForFrame(self: *EarleyEvaluator, fid: u32) CfgError![16]u8 {
        self.hash_computations += 1;
        const f = self.frames.items[fid];
        const items = self.items_pool.items[f.items_off .. f.items_off + f.items_len];
        const scans = self.scans_pool.items[f.scans_off .. f.scans_off + f.scans_len];

        self.hash_items_scratch.clearRetainingCapacity();
        try self.hash_items_scratch.ensureTotalCapacity(self.allocator, items.len);
        for (items) |it| {
            if (it.origin == fid) {
                self.hash_items_scratch.appendAssumeCapacity(.{
                    .is_self = 1,
                    .prod_id = it.prod_id,
                    .dot = it.dot,
                    .origin_hash = .{0} ** 16,
                });
            } else {
                self.hash_items_scratch.appendAssumeCapacity(.{
                    .is_self = 0,
                    .prod_id = it.prod_id,
                    .dot = it.dot,
                    .origin_hash = self.frames.items[it.origin].summary_hash,
                });
            }
        }
        std.sort.pdq(CanonItem, self.hash_items_scratch.items, {}, struct {
            fn lessThan(_: void, a: CanonItem, b: CanonItem) bool {
                if (a.is_self != b.is_self) return a.is_self < b.is_self;
                if (a.prod_id != b.prod_id) return a.prod_id < b.prod_id;
                if (a.dot != b.dot) return a.dot < b.dot;
                return std.mem.order(u8, &a.origin_hash, &b.origin_hash) == .lt;
            }
        }.lessThan);

        self.hash_scans_scratch.clearRetainingCapacity();
        try self.hash_scans_scratch.ensureTotalCapacity(self.allocator, scans.len);
        for (scans) |sc| {
            self.hash_scans_scratch.appendAssumeCapacity(.{
                .term_id = sc.term_id,
                .sub_state = sc.sub_state,
                .origin_hash = self.frames.items[sc.origin].summary_hash,
            });
        }
        std.sort.pdq(CanonScan, self.hash_scans_scratch.items, {}, struct {
            fn lessThan(_: void, a: CanonScan, b: CanonScan) bool {
                if (a.term_id != b.term_id) return a.term_id < b.term_id;
                if (a.sub_state != b.sub_state) return a.sub_state < b.sub_state;
                return std.mem.order(u8, &a.origin_hash, &b.origin_hash) == .lt;
            }
        }.lessThan);

        const total_bytes = 1 + 4 + self.hash_items_scratch.items.len * 23 +
            4 + self.hash_scans_scratch.items.len * 24;
        self.hash_bytes_scratch.clearRetainingCapacity();
        try self.hash_bytes_scratch.ensureTotalCapacity(self.allocator, total_bytes);
        self.hash_bytes_scratch.items.len = total_bytes;
        const buf = self.hash_bytes_scratch.items;

        var off: usize = 0;
        buf[off] = if (f.is_accepting) 1 else 0;
        off += 1;
        std.mem.writeInt(u32, buf[off..][0..4], @intCast(self.hash_items_scratch.items.len), .little);
        off += 4;
        for (self.hash_items_scratch.items) |ci| {
            buf[off] = ci.is_self;
            std.mem.writeInt(u32, buf[off + 1 ..][0..4], ci.prod_id, .little);
            std.mem.writeInt(u16, buf[off + 5 ..][0..2], ci.dot, .little);
            @memcpy(buf[off + 7 ..][0..16], &ci.origin_hash);
            off += 23;
        }
        std.mem.writeInt(u32, buf[off..][0..4], @intCast(self.hash_scans_scratch.items.len), .little);
        off += 4;
        for (self.hash_scans_scratch.items) |cs| {
            std.mem.writeInt(u32, buf[off..][0..4], cs.term_id, .little);
            std.mem.writeInt(u32, buf[off + 4 ..][0..4], cs.sub_state, .little);
            @memcpy(buf[off + 8 ..][0..16], &cs.origin_hash);
            off += 24;
        }

        const w0 = std.hash.Wyhash.hash(0x9E37_79B9_7F4A_7C15, buf);
        const w1 = std.hash.Wyhash.hash(0xBF58_476D_1CE4_E5B9, buf);
        var out: [16]u8 = undefined;
        std.mem.writeInt(u64, out[0..8], w0, .little);
        std.mem.writeInt(u64, out[8..16], w1, .little);
        return out;
    }

    pub fn stepByte(self: *EarleyEvaluator, state: u32, b: u8, compute_hash: bool) CfgError!?u32 {
        if (state >= self.frames.items.len) return null;
        const frame = self.frames.items[state];
        self.clearScratch();

        // 1. Advance existing active terminal scans
        const scans_start = frame.scans_off;
        const scans_end = scans_start + frame.scans_len;
        var si: usize = scans_start;
        while (si < scans_end) : (si += 1) {
            const sc = self.scans_pool.items[si];
            switch (self.grammar.terminals[sc.term_id]) {
                .literal => |lit| {
                    if (sc.sub_state < lit.len and lit[sc.sub_state] == b) {
                        const nxt = sc.sub_state + 1;
                        if (nxt == lit.len) {
                            try self.advanceOriginOnTerminal(sc.origin, sc.term_id);
                        } else {
                            try self.addScratchScan(.{
                                .term_id = sc.term_id,
                                .sub_state = nxt,
                                .origin = sc.origin,
                            });
                        }
                    }
                },
                .byte_set => {},
                .regex => |rx_idx| {
                    const rx = &self.grammar.regexes[rx_idx];
                    if (try rx.advanceByte(sc.sub_state, b)) |nxt_dfa| {
                        if (rx.isAccepting(nxt_dfa)) {
                            try self.advanceOriginOnTerminal(sc.origin, sc.term_id);
                        }
                        if (rx.hasOutgoingBytes(nxt_dfa)) {
                            try self.addScratchScan(.{
                                .term_id = sc.term_id,
                                .sub_state = nxt_dfa,
                                .origin = sc.origin,
                            });
                        }
                    }
                },
            }
        }

        // 2. Start new expected terminals from `state`
        const exp_start = frame.exp_terms_off;
        const exp_end = exp_start + frame.exp_terms_len;
        var ei: usize = exp_start;
        while (ei < exp_end) : (ei += 1) {
            const tid = self.exp_terms_pool.items[ei];
            switch (self.grammar.terminals[tid]) {
                .literal => |lit| {
                    if (lit.len > 0 and lit[0] == b) {
                        if (lit.len == 1) {
                            try self.advanceOriginOnTerminal(state, tid);
                        } else {
                            try self.addScratchScan(.{
                                .term_id = tid,
                                .sub_state = 1,
                                .origin = state,
                            });
                        }
                    }
                },
                .byte_set => |bs| {
                    if (bs.has(b)) {
                        try self.advanceOriginOnTerminal(state, tid);
                    }
                },
                .regex => |rx_idx| {
                    const rx = &self.grammar.regexes[rx_idx];
                    const s0 = rx.startState();
                    if (s0 != DEAD_STATE) {
                        if (try rx.advanceByte(s0, b)) |nxt_dfa| {
                            if (rx.isAccepting(nxt_dfa)) {
                                try self.advanceOriginOnTerminal(state, tid);
                            }
                            if (rx.hasOutgoingBytes(nxt_dfa)) {
                                try self.addScratchScan(.{
                                    .term_id = tid,
                                    .sub_state = nxt_dfa,
                                    .origin = state,
                                });
                            }
                        }
                    }
                },
            }
        }

        if (self.scratch_items.items.len == 0 and self.scratch_scans.items.len == 0) {
            return null;
        }

        const new_state_id: u32 = @intCast(self.frames.items.len);
        return try self.finalizeFrame(new_state_id, compute_hash);
    }

    fn stepSliceWithHash(self: *EarleyEvaluator, state: u32, bytes: []const u8, compute_hash: bool) CfgError!?u32 {
        if (bytes.len == 0) {
            if (compute_hash and state < self.frames.items.len) {
                _ = try self.ensureFrameSummaryHash(state);
            }
            return state;
        }
        var cur = state;
        for (bytes, 0..) |b, i| {
            const is_last = (i + 1 == bytes.len);
            cur = (try self.stepByte(cur, b, compute_hash and is_last)) orelse return null;
        }
        return cur;
    }

    pub fn stepSlice(self: *EarleyEvaluator, state: u32, bytes: []const u8) CfgError!?u32 {
        return self.stepSliceWithHash(state, bytes, true);
    }

    pub fn fillAllowedFirstBytes(self: *const EarleyEvaluator, state: u32, out: *[256]bool) void {
        if (state >= self.frames.items.len) return;
        const frame = self.frames.items[state];

        const scans = self.scans_pool.items[frame.scans_off .. frame.scans_off + frame.scans_len];
        for (scans) |sc| {
            switch (self.grammar.terminals[sc.term_id]) {
                .literal => |lit| {
                    if (sc.sub_state < lit.len) out[lit[sc.sub_state]] = true;
                },
                .byte_set => {},
                .regex => |rx_idx| {
                    self.grammar.regexes[rx_idx].fillAllowedFirstBytes(sc.sub_state, out);
                },
            }
        }

        const exps = self.exp_terms_pool.items[frame.exp_terms_off .. frame.exp_terms_off + frame.exp_terms_len];
        for (exps) |tid| {
            switch (self.grammar.terminals[tid]) {
                .literal => |lit| {
                    if (lit.len > 0) out[lit[0]] = true;
                },
                .byte_set => |bs| bs.fillBools(out),
                .regex => |rx_idx| {
                    const rx = &self.grammar.regexes[rx_idx];
                    rx.fillAllowedFirstBytes(rx.startState(), out);
                },
            }
        }
    }

    pub fn isAccepting(self: *const EarleyEvaluator, state: u32) bool {
        if (state >= self.frames.items.len) return false;
        return self.frames.items[state].is_accepting;
    }

    /// Speculative non-mutating token step (appends above committed_mark; caller rewinds via `rewindSpeculative`).
    pub fn stepToken(
        self: *EarleyEvaluator,
        c: EarleyCursor,
        vocab: *const TokenVocabView,
        tok_id: i32,
    ) CfgError!EarleyStepResult {
        if (c.finished or tok_id < 0) return .invalid;
        const utok: u32 = @intCast(tok_id);
        if (vocab.isEosToken(utok)) {
            if (self.isAccepting(c.state)) return .finished;
            return .invalid;
        }
        const bytes = vocab.tokenBytes(utok);
        if (bytes.len == 0) return .invalid;
        const nxt = if (self.shared_grammar) |sh| blk: {
            sh.grammar_mu.lock();
            defer sh.grammar_mu.unlock();
            break :blk (try self.stepSlice(c.state, bytes)) orelse return .invalid;
        } else (try self.stepSlice(c.state, bytes)) orelse return .invalid;
        return .{ .advanced = .{ .state = nxt, .finished = false } };
    }

    /// Permanently advances the committed state on an emitted token (reclaims speculative frames
    /// and compacts old unreachable committed frames periodically).
    pub fn advanceToken(
        self: *EarleyEvaluator,
        vocab: *const TokenVocabView,
        tok_id: i32,
    ) CfgError!EarleyStepResult {
        self.rewindSpeculative();
        const cur = EarleyCursor{ .state = self.committed_state, .finished = self.finished };
        const res = try self.stepToken(cur, vocab, tok_id);
        switch (res) {
            .advanced => |nc| {
                self.committed_state = nc.state;
                self.committed_mark = self.mark();
                if (self.frames.items.len >= self.next_compact_at) {
                    try self.compactCommitted();
                }
            },
            .finished => {
                self.finished = true;
                self.committed_mark = self.mark();
            },
            .invalid => {
                self.rewindSpeculative();
            },
        }
        return res;
    }

    /// Compacts committed frames by keeping only frames reachable via `origin` chains
    /// from `committed_state` (plus root frame 0). Preserves exact Earley semantics in O(live depth).
    fn compactCommitted(self: *EarleyEvaluator) !void {
        self.compaction_attempts += 1;
        const n = self.frames.items.len;
        if (n <= 2) return;

        const keep = try self.allocator.alloc(bool, n);
        defer self.allocator.free(keep);
        @memset(keep, false);

        var work = std.ArrayListUnmanaged(u32){};
        defer work.deinit(self.allocator);

        keep[0] = true;
        try work.append(self.allocator, 0);
        if (!keep[self.committed_state]) {
            keep[self.committed_state] = true;
            try work.append(self.allocator, self.committed_state);
        }

        var head: usize = 0;
        while (head < work.items.len) : (head += 1) {
            const fid = work.items[head];
            const f = self.frames.items[fid];
            const items = self.items_pool.items[f.items_off .. f.items_off + f.items_len];
            for (items) |it| {
                if (!keep[it.origin]) {
                    keep[it.origin] = true;
                    try work.append(self.allocator, it.origin);
                }
            }
            const scans = self.scans_pool.items[f.scans_off .. f.scans_off + f.scans_len];
            for (scans) |sc| {
                if (!keep[sc.origin]) {
                    keep[sc.origin] = true;
                    try work.append(self.allocator, sc.origin);
                }
            }
        }

        // Only compact if at least 25% of frames are reclaimable; otherwise back off geometrically
        if (work.items.len * 4 >= n * 3) {
            self.next_compact_at = @max(self.frames.items.len *| 2, COMPACT_THRESHOLD_FRAMES);
            return;
        }

        const remap = try self.allocator.alloc(u32, n);
        defer self.allocator.free(remap);

        var new_frames = std.ArrayListUnmanaged(Frame){};
        errdefer new_frames.deinit(self.allocator);
        var new_items = std.ArrayListUnmanaged(EarleyItem){};
        errdefer new_items.deinit(self.allocator);
        var new_scans = std.ArrayListUnmanaged(ActiveScan){};
        errdefer new_scans.deinit(self.allocator);
        var new_exps = std.ArrayListUnmanaged(u32){};
        errdefer new_exps.deinit(self.allocator);

        var next_id: u32 = 0;
        for (0..n) |old_i| {
            if (keep[old_i]) {
                remap[old_i] = next_id;
                next_id += 1;
            }
        }

        for (0..n) |old_i| {
            if (!keep[old_i]) continue;
            const old_f = self.frames.items[old_i];
            const i_off: u32 = @intCast(new_items.items.len);
            for (self.items_pool.items[old_f.items_off .. old_f.items_off + old_f.items_len]) |it| {
                try new_items.append(self.allocator, .{
                    .prod_id = it.prod_id,
                    .dot = it.dot,
                    .origin = remap[it.origin],
                });
            }
            const s_off: u32 = @intCast(new_scans.items.len);
            for (self.scans_pool.items[old_f.scans_off .. old_f.scans_off + old_f.scans_len]) |sc| {
                try new_scans.append(self.allocator, .{
                    .term_id = sc.term_id,
                    .sub_state = sc.sub_state,
                    .origin = remap[sc.origin],
                });
            }
            const e_off: u32 = @intCast(new_exps.items.len);
            try new_exps.appendSlice(
                self.allocator,
                self.exp_terms_pool.items[old_f.exp_terms_off .. old_f.exp_terms_off + old_f.exp_terms_len],
            );
            try new_frames.append(self.allocator, .{
                .items_off = i_off,
                .items_len = old_f.items_len,
                .scans_off = s_off,
                .scans_len = old_f.scans_len,
                .exp_terms_off = e_off,
                .exp_terms_len = old_f.exp_terms_len,
                .is_accepting = old_f.is_accepting,
                .hash_valid = old_f.hash_valid,
                .summary_hash = old_f.summary_hash,
            });
        }

        self.frames.deinit(self.allocator);
        self.items_pool.deinit(self.allocator);
        self.scans_pool.deinit(self.allocator);
        self.exp_terms_pool.deinit(self.allocator);

        self.frames = new_frames;
        self.items_pool = new_items;
        self.scans_pool = new_scans;
        self.exp_terms_pool = new_exps;
        self.committed_state = remap[self.committed_state];
        self.committed_mark = self.mark();
        self.next_compact_at = @max(self.frames.items.len *| 2, COMPACT_THRESHOLD_FRAMES);
    }

    fn computeMaskNoCache(
        self: *EarleyEvaluator,
        state: u32,
        vocab: *const TokenVocabView,
        out_words: []u32,
    ) CfgError!rx_mod.MaskFillResult {
        const bw = vocab.bitmap_words;

        var skip_class_bits: u8 = 0;
        if (vocab.has_pure_masks) {
            const f0 = self.frames.items[state];
            const scans0 = self.scans_pool.items[f0.scans_off .. f0.scans_off + f0.scans_len];
            for (scans0) |sc| {
                switch (self.grammar.terminals[sc.term_id]) {
                    .regex => |rx_idx| {
                        skip_class_bits |= try self.grammar.regexes[rx_idx].detectEnterSelfLoopClasses(sc.sub_state);
                    },
                    else => {},
                }
            }
            const exps0 = self.exp_terms_pool.items[f0.exp_terms_off .. f0.exp_terms_off + f0.exp_terms_len];
            for (exps0) |tid| {
                switch (self.grammar.terminals[tid]) {
                    .regex => |rx_idx| {
                        const rx = &self.grammar.regexes[rx_idx];
                        const s0 = rx.startState();
                        if (s0 != DEAD_STATE) {
                            skip_class_bits |= try rx.detectEnterSelfLoopClasses(s0);
                        }
                    },
                    else => {},
                }
            }
        }

        var allowed = rx_mod.applyPureClassMasks(vocab, skip_class_bits, out_words[0..bw]);
        const pure_cls = vocab.tok_pure_class;

        var first_bytes: [256]bool = [_]bool{false} ** 256;
        self.fillAllowedFirstBytes(state, &first_bytes);

        const mask_mark = self.mark();
        defer self.rewindTo(mask_mark);

        const RxScanRef = struct { rx_idx: u32, dfa_state: u32 };
        const LitScanRef = struct { lit: []const u8, off: u32 };

        for (0..256) |bi| {
            if (!first_bytes[bi]) continue;
            const b0: u8 = @intCast(bi);
            const bucket = vocab.firstByteBucket(b0);
            if (bucket.len == 0) continue;

            self.rewindTo(mask_mark);
            const s1 = (try self.stepByte(state, b0, false)) orelse continue;
            const s1_mark = self.mark();

            const f1 = self.frames.items[s1];
            const f1_scans = self.scans_pool.items[f1.scans_off .. f1.scans_off + f1.scans_len];
            const f1_exps = self.exp_terms_pool.items[f1.exp_terms_off .. f1.exp_terms_off + f1.exp_terms_len];

            var f1_first_bytes: [256]bool = [_]bool{false} ** 256;
            self.fillAllowedFirstBytes(s1, &f1_first_bytes);

            const pure_rx_scan: ?RxScanRef = blk: {
                if (f1.items_len == 0 and f1_scans.len == 1) {
                    const sc = f1_scans[0];
                    switch (self.grammar.terminals[sc.term_id]) {
                        .regex => |rx_idx| break :blk .{ .rx_idx = rx_idx, .dfa_state = sc.sub_state },
                        else => {},
                    }
                } else if (f1_scans.len == 0 and f1_exps.len == 1) {
                    switch (self.grammar.terminals[f1_exps[0]]) {
                        .regex => |rx_idx| {
                            const rx = &self.grammar.regexes[rx_idx];
                            const s0 = rx.startState();
                            if (s0 != DEAD_STATE and !rx.isAccepting(s0)) break :blk .{ .rx_idx = rx_idx, .dfa_state = s0 };
                        },
                        else => {},
                    }
                }
                break :blk null;
            };

            var f1_rx_scans: [4]RxScanRef = undefined;
            var f1_rx_len: usize = 0;
            var f1_lit_scans: [4]LitScanRef = undefined;
            var f1_lit_len: usize = 0;
            var f1_self_loop_bits: u8 = 0;

            for (f1_scans) |sc| {
                switch (self.grammar.terminals[sc.term_id]) {
                    .regex => |rx_idx| {
                        if (f1_rx_len < f1_rx_scans.len) {
                            f1_rx_scans[f1_rx_len] = .{ .rx_idx = rx_idx, .dfa_state = sc.sub_state };
                            f1_rx_len += 1;
                        }
                        f1_self_loop_bits |= try self.grammar.regexes[rx_idx].detectSelfLoopClasses(sc.sub_state);
                    },
                    .literal => |lit| {
                        if (f1_lit_len < f1_lit_scans.len and sc.sub_state < lit.len) {
                            f1_lit_scans[f1_lit_len] = .{ .lit = lit, .off = sc.sub_state };
                            f1_lit_len += 1;
                        }
                    },
                    .byte_set => {},
                }
            }
            for (f1_exps) |etid| {
                switch (self.grammar.terminals[etid]) {
                    .regex => |rx_idx| {
                        const rx = &self.grammar.regexes[rx_idx];
                        const s0 = rx.startState();
                        if (s0 != DEAD_STATE) {
                            if (f1_rx_len < f1_rx_scans.len) {
                                f1_rx_scans[f1_rx_len] = .{ .rx_idx = rx_idx, .dfa_state = s0 };
                                f1_rx_len += 1;
                            }
                            f1_self_loop_bits |= try rx.detectEnterSelfLoopClasses(s0);
                        }
                    },
                    .literal => |lit| {
                        if (f1_lit_len < f1_lit_scans.len and lit.len > 0) {
                            f1_lit_scans[f1_lit_len] = .{ .lit = lit, .off = 0 };
                            f1_lit_len += 1;
                        }
                    },
                    .byte_set => {},
                }
            }

            const bucket_may_skip = skip_class_bits != 0 and (rx_mod.bytePureClassBits(b0) & skip_class_bits) != 0;
            const check_allowed = self.grammar.has_disallowed_bytes;
            const allowed_any = &self.grammar.allowed_bytes;

            tok_loop: for (bucket) |tid| {
                if (bucket_may_skip and (pure_cls[tid] & skip_class_bits) != 0) continue;

                const bytes = vocab.tokenBytes(tid);
                if (bytes.len == 1) {
                    rx_mod.setMaskBit(out_words, tid);
                    allowed += 1;
                    continue;
                }

                const tail = bytes[1..];
                if (!f1_first_bytes[tail[0]]) continue;

                if (check_allowed) {
                    for (tail[1..]) |bb| {
                        if (!allowed_any[bb]) continue :tok_loop;
                    }
                }

                if (f1_self_loop_bits != 0) {
                    var rem_acc: u8 = f1_self_loop_bits;
                    for (tail) |bb| {
                        rem_acc &= rx_mod.bytePureClassBits(bb);
                        if (rem_acc == 0) break;
                    }
                    if (rem_acc != 0) {
                        rx_mod.setMaskBit(out_words, tid);
                        allowed += 1;
                        continue;
                    }
                }

                if (pure_rx_scan) |prs| {
                    // Pure regex scan fast-path: accept whenever the sole scan survives
                    // all remaining bytes (even on final accept), reject immediately if
                    // it dies without ever reaching an accepting state.
                    const rx = &self.grammar.regexes[prs.rx_idx];
                    var q = prs.dfa_state;
                    var saw_accept = false;
                    var decided = false;
                    var ok = false;
                    for (tail, 0..) |bb, ti| {
                        const qn = (try rx.advanceByte(q, bb)) orelse {
                            if (!saw_accept) {
                                decided = true;
                                ok = false;
                            }
                            break;
                        };
                        if (rx.isAccepting(qn)) {
                            saw_accept = true;
                        }
                        if (ti + 1 < tail.len) {
                            if (!rx.hasOutgoingBytes(qn)) {
                                if (!saw_accept) {
                                    decided = true;
                                    ok = false;
                                }
                                break;
                            }
                        } else if (!rx.isAccepting(qn) and !rx.hasOutgoingBytes(qn)) {
                            if (!saw_accept) {
                                decided = true;
                                ok = false;
                            }
                            break;
                        }
                        q = qn;
                    } else {
                        decided = true;
                        ok = true;
                    }
                    if (decided) {
                        if (ok) {
                            rx_mod.setMaskBit(out_words, tid);
                            allowed += 1;
                        }
                        continue;
                    }
                } else {
                    // Active scan survival fast-accept: if any active regex or literal
                    // scan in f1 survives every byte in `tail`, the Earley frame is
                    // guaranteed non-empty without executing Earley closures.
                    var survived = false;
                    for (f1_rx_scans[0..f1_rx_len]) |rs| {
                        const rx = &self.grammar.regexes[rs.rx_idx];
                        var q = rs.dfa_state;
                        for (tail, 0..) |bb, ti| {
                            const qn = (try rx.advanceByte(q, bb)) orelse break;
                            if (ti + 1 < tail.len) {
                                if (!rx.hasOutgoingBytes(qn)) break;
                            } else if (!rx.isAccepting(qn) and !rx.hasOutgoingBytes(qn)) {
                                break;
                            }
                            q = qn;
                        } else {
                            survived = true;
                            break;
                        }
                    }
                    if (!survived) {
                        for (f1_lit_scans[0..f1_lit_len]) |ls| {
                            if (ls.off + tail.len <= ls.lit.len and
                                std.mem.eql(u8, ls.lit[ls.off .. ls.off + tail.len], tail))
                            {
                                survived = true;
                                break;
                            }
                        }
                    }
                    if (survived) {
                        rx_mod.setMaskBit(out_words, tid);
                        allowed += 1;
                        continue;
                    }
                }

                const end_s = try self.stepSliceWithHash(s1, tail, false);
                self.rewindTo(s1_mark);
                if (end_s != null) {
                    rx_mod.setMaskBit(out_words, tid);
                    allowed += 1;
                }
            }
        }

        if (self.frames.items[state].is_accepting) {
            for (vocab.eos_ids) |eid| {
                if (eid < vocab.vocab_size and !rx_mod.getMaskBit(out_words, eid)) {
                    rx_mod.setMaskBit(out_words, eid);
                    allowed += 1;
                }
            }
        }

        rx_mod.clearPaddingBits(vocab.vocab_size, out_words[0..bw]);
        const all_ones = rx_mod.isAllOnesMask(vocab.vocab_size, out_words[0..bw]);
        const wy = std.hash.Wyhash.hash(rx_mod.MASK_WYHASH_SEED, std.mem.sliceAsBytes(out_words[0..bw]));
        return .{
            .allowed_count = allowed,
            .mask_wyhash = wy,
            .all_ones = all_ones,
        };
    }

    /// Computes exact allowed-token bitmask for `c` and returns allowed count,
    /// precomputed Wyhash, and all-ones flag. Consults thread-local O(1) cache,
    /// optional shared cache, and self-loop/active-scan fast-paths.
    pub fn fillMaskForCursorHashed(
        self: *EarleyEvaluator,
        c: EarleyCursor,
        vocab: *const TokenVocabView,
        out_words: []u32,
    ) CfgError!rx_mod.MaskFillResult {
        const bw = vocab.bitmap_words;
        std.debug.assert(out_words.len >= bw);
        if (c.finished or c.state >= self.frames.items.len) {
            @memset(out_words[0..bw], 0);
            return .{
                .allowed_count = 0,
                .mask_wyhash = std.hash.Wyhash.hash(rx_mod.MASK_WYHASH_SEED, std.mem.sliceAsBytes(out_words[0..bw])),
                .all_ones = (vocab.vocab_size == 0),
            };
        }

        const hash = try self.ensureFrameSummaryHash(c.state);
        const vocab_ptr = @intFromPtr(vocab);

        if (self.mask_cache.lookup(hash, vocab_ptr, bw)) |hit| {
            @memcpy(out_words[0..bw], hit.bits);
            return .{
                .allowed_count = hit.allowed_count,
                .mask_wyhash = hit.mask_wyhash,
                .all_ones = hit.all_ones,
            };
        }

        if (self.shared_mask_cache) |sc| {
            if (sc.lookupCopy(hash, vocab_ptr, out_words[0..bw])) |hit| {
                self.mask_cache.insertWithHash(
                    self.allocator,
                    hash,
                    vocab_ptr,
                    out_words[0..bw],
                    hit.allowed_count,
                    hit.all_ones,
                    hit.mask_wyhash,
                ) catch {};
                return hit;
            }
        }

        const res = if (self.shared_grammar) |sh| blk: {
            sh.grammar_mu.lock();
            defer sh.grammar_mu.unlock();
            break :blk try self.computeMaskNoCache(c.state, vocab, out_words);
        } else try self.computeMaskNoCache(c.state, vocab, out_words);

        try self.mask_cache.insertWithHash(
            self.allocator,
            hash,
            vocab_ptr,
            out_words[0..bw],
            res.allowed_count,
            res.all_ones,
            res.mask_wyhash,
        );
        if (self.shared_mask_cache) |sc| {
            try sc.insert(hash, vocab_ptr, out_words[0..bw], res);
        }
        return res;
    }

    /// Computes exact allowed-token bitmask for `c` using first-byte CSR filtering,
    /// self-loop/active-scan fast paths, and O(1) 128-bit structural-hash LRU caching.
    pub fn fillMaskForCursor(
        self: *EarleyEvaluator,
        c: EarleyCursor,
        vocab: *const TokenVocabView,
        out_words: []u32,
    ) CfgError!usize {
        const res = try self.fillMaskForCursorHashed(c, vocab, out_words);
        return res.allowed_count;
    }

    pub fn isAllOnesForCursor(self: *EarleyEvaluator, c: EarleyCursor, vocab: *const TokenVocabView) bool {
        if (c.finished or c.state >= self.frames.items.len) return false;
        const f = self.frames.items[c.state];
        if (!f.hash_valid) return false;
        const vocab_ptr = @intFromPtr(vocab);
        if (self.mask_cache.lookup(f.summary_hash, vocab_ptr, vocab.bitmap_words)) |hit| {
            return hit.all_ones;
        }
        if (self.shared_mask_cache) |sc| {
            return sc.isAllOnes(f.summary_hash, vocab_ptr, vocab.bitmap_words);
        }
        return false;
    }
};

// =============================================================================
// 5. Unit Tests
// =============================================================================

test "grammar_cfg: Lark syntax with %ignore, regex terminals, optional, grouping, recursion" {
    const alloc = std.testing.allocator;
    const lark =
        \\// Arithmetic expression grammar
        \\start: expr
        \\expr: term (("+" | "-") term)*
        \\term: factor (("*" | "/") factor)*
        \\factor: NUMBER | "(" expr ")"
        \\NUMBER: /[0-9]+/
        \\%ignore /[ \t]+/
    ;

    var g = try compileLark(alloc, lark);
    defer g.deinit();

    try std.testing.expect(try g.fullMatch("1 + 2 * (3 + 4)"));
    try std.testing.expect(try g.fullMatch("  42  "));
    try std.testing.expect(try g.fullMatch("((10-2)/4)"));
    try std.testing.expect(!try g.fullMatch("1 + * 2"));
    try std.testing.expect(!try g.fullMatch("(1 + 2"));
    try std.testing.expect(!try g.fullMatch("1 + 2)"));
    try std.testing.expect(!try g.fullMatch(""));
}

test "grammar_cfg: Lark %import common, optional [...], aliases, and %ignore TERM" {
    const alloc = std.testing.allocator;
    const lark =
        \\start: "SELECT" cols "FROM" CNAME ["WHERE" cond]
        \\cols: CNAME ("," CNAME)* -> col_list
        \\cond: CNAME "=" INT
        \\%import common.CNAME
        \\%import common.INT
        \\%import common.WS
        \\%ignore WS
    ;

    var g = try compileLark(alloc, lark);
    defer g.deinit();

    try std.testing.expect(try g.fullMatch("SELECT id, name FROM users"));
    try std.testing.expect(try g.fullMatch("SELECT id FROM users WHERE age = 30"));
    try std.testing.expect(!try g.fullMatch("SELECT FROM users"));
    try std.testing.expect(!try g.fullMatch("SELECT id FROM users WHERE age = abc"));

    // Leading '|' style in Lark does not introduce spurious epsilon branch
    const leading_bar =
        \\start:
        \\    | "alpha"
        \\    | "beta"
    ;
    var g_bar = try compileLark(alloc, leading_bar);
    defer g_bar.deinit();
    try std.testing.expect(try g_bar.fullMatch("alpha"));
    try std.testing.expect(try g_bar.fullMatch("beta"));
    try std.testing.expect(!try g_bar.fullMatch(""));
}

test "grammar_cfg: GBNF / EBNF syntax with char classes, quantifiers, recursion, left-recursion" {
    const alloc = std.testing.allocator;
    const gbnf =
        \\# Balanced paren list of hex codes
        \\root ::= expr
        \\expr ::= expr "," item | item
        \\item ::= [A-F]{2} "-" [0-9]{1,3} | "(" expr ")"
    ;

    var g = try compileGbnf(alloc, gbnf);
    defer g.deinit();

    try std.testing.expect(try g.fullMatch("AB-12"));
    try std.testing.expect(try g.fullMatch("AA-1,(BB-22,CC-333)"));
    try std.testing.expect(!try g.fullMatch("AG-12"));
    try std.testing.expect(!try g.fullMatch("AA-1234"));
    try std.testing.expect(!try g.fullMatch("(AA-1"));
}

test "grammar_cfg: multi-byte BPE tokens crossing terminal boundaries & speculative tree fork" {
    const alloc = std.testing.allocator;
    const gbnf =
        \\root ::= "[" num ("," num)* "]"
        \\num ::= [0-9]+
    ;
    var g = try compileGbnf(alloc, gbnf);
    defer g.deinit();

    const slices = [_][]const u8{
        "<eos>", // 0 (EOS)
        "[", // 1
        "12,", // 2 (crosses num -> "," boundary)
        "34]", // 3 (crosses num -> "]" boundary)
        "56", // 4
        ",", // 5
        "]", // 6
        "abc", // 7
        "12,34]", // 8 (crosses 3 terminals in one token)
    };
    const specials = [_]bool{ true, false, false, false, false, false, false, false, false };
    var vocab = try TokenVocabView.initFromSlices(alloc, slices.len, &slices, &specials, &[_]u32{0});
    defer vocab.deinit(alloc);

    var eval = try EarleyEvaluator.initBorrowed(alloc, &g);
    defer eval.deinit();

    var mask = [_]u32{0} ** 2;
    const c0 = eval.cloneCursor();
    const n0 = try eval.fillMaskForCursor(c0, &vocab, &mask);
    try std.testing.expectEqual(@as(usize, 1), n0); // only "["(1)
    try std.testing.expect(rx_mod.getMaskBit(&mask, 1));

    // Commit "["(1)
    const r1 = try eval.advanceToken(&vocab, 1);
    try std.testing.expect(r1 == .advanced);
    const c1 = eval.cloneCursor();

    // After "[": allowed tokens are "12,"(2), "34]"(3), "56"(4), "12,34]"(8)
    const n1 = try eval.fillMaskForCursor(c1, &vocab, &mask);
    try std.testing.expectEqual(@as(usize, 4), n1);
    try std.testing.expect(rx_mod.getMaskBit(&mask, 2));
    try std.testing.expect(rx_mod.getMaskBit(&mask, 3));
    try std.testing.expect(rx_mod.getMaskBit(&mask, 4));
    try std.testing.expect(rx_mod.getMaskBit(&mask, 8));
    try std.testing.expect(!rx_mod.getMaskBit(&mask, 5)); // "," not allowed yet
    try std.testing.expect(!rx_mod.getMaskBit(&mask, 6)); // "]" not allowed yet

    // Speculative tree: branch A takes "12,"(2) -> "34]"(3); branch B takes "12,34]"(8)
    const ra = try eval.stepToken(c1, &vocab, 2);
    const ca = switch (ra) {
        .advanced => |x| x,
        else => unreachable,
    };
    const na = try eval.fillMaskForCursor(ca, &vocab, &mask);
    try std.testing.expectEqual(@as(usize, 4), na); // after "12,", same tokens as after "["

    const ra2 = try eval.stepToken(ca, &vocab, 3);
    const ca2 = switch (ra2) {
        .advanced => |x| x,
        else => unreachable,
    };
    const na2 = try eval.fillMaskForCursor(ca2, &vocab, &mask);
    try std.testing.expectEqual(@as(usize, 1), na2); // only EOS(0)
    try std.testing.expect(rx_mod.getMaskBit(&mask, 0));

    // Branch B from committed c1 without mutating c1
    const rb = try eval.stepToken(c1, &vocab, 8);
    const cb = switch (rb) {
        .advanced => |x| x,
        else => unreachable,
    };
    const nb = try eval.fillMaskForCursor(cb, &vocab, &mask);
    try std.testing.expectEqual(@as(usize, 1), nb); // only EOS(0)
    try std.testing.expect(rx_mod.getMaskBit(&mask, 0));

    // Rewind speculative arena -> committed cursor c1 stays intact
    eval.rewindSpeculative();
    try std.testing.expectEqual(c1.state, eval.committed_state);
    try std.testing.expectEqual(@as(usize, 4), try eval.fillMaskForCursor(eval.cloneCursor(), &vocab, &mask));
}

test "grammar_cfg: nullable cycles terminate cleanly without infinite recursion" {
    const alloc = std.testing.allocator;
    {
        const gbnf =
            \\root ::= a "x"
            \\a ::= b | ""
            \\b ::= a | "y"
        ;
        var g = try compileGbnf(alloc, gbnf);
        defer g.deinit();

        try std.testing.expect(try g.fullMatch("x"));
        try std.testing.expect(try g.fullMatch("yx"));
        try std.testing.expect(!try g.fullMatch("yyx"));
        try std.testing.expect(!try g.fullMatch("y"));
    }
    {
        const gbnf2 =
            \\root ::= a "x"
            \\a ::= b | ""
            \\b ::= a "y" | a
        ;
        var g2 = try compileGbnf(alloc, gbnf2);
        defer g2.deinit();

        try std.testing.expect(try g2.fullMatch("x"));
        try std.testing.expect(try g2.fullMatch("yx"));
        try std.testing.expect(try g2.fullMatch("yyx"));
        try std.testing.expect(!try g2.fullMatch("y"));
    }
}

test "grammar_cfg: fillMaskForCursor skips hashing on speculative probes with exact cache parity" {
    const alloc = std.testing.allocator;
    const gbnf =
        \\root ::= "[" num ("," num)* "]"
        \\num ::= [0-9]+
    ;
    var g = try compileGbnf(alloc, gbnf);
    defer g.deinit();

    const slices = [_][]const u8{
        "<eos>", // 0
        "[", // 1
        "12,", // 2
        "34]", // 3
        "56", // 4
        "12,34]", // 5
        "12,34,56]", // 6
        "12,bad", // 7
    };
    const specials = [_]bool{ true, false, false, false, false, false, false, false };
    var vocab = try TokenVocabView.initFromSlices(alloc, slices.len, &slices, &specials, &[_]u32{0});
    defer vocab.deinit(alloc);

    var eval = try EarleyEvaluator.initBorrowed(alloc, &g);
    defer eval.deinit();

    _ = try eval.advanceToken(&vocab, 1); // "["
    const c1 = eval.cloneCursor();

    var mask_a = [_]u32{0} ** 2;
    const hashes_before = eval.hash_computations;
    const n_a = try eval.fillMaskForCursor(c1, &vocab, &mask_a);
    // Transient probes inside fillMaskForCursor must perform zero summary hash computations
    try std.testing.expectEqual(hashes_before, eval.hash_computations);
    try std.testing.expectEqual(@as(usize, 5), n_a);
    try std.testing.expect(rx_mod.getMaskBit(&mask_a, 2));
    try std.testing.expect(rx_mod.getMaskBit(&mask_a, 3));
    try std.testing.expect(rx_mod.getMaskBit(&mask_a, 4));
    try std.testing.expect(rx_mod.getMaskBit(&mask_a, 5));
    try std.testing.expect(rx_mod.getMaskBit(&mask_a, 6));
    try std.testing.expect(!rx_mod.getMaskBit(&mask_a, 7));

    // Advance by "12," -> structurally bisimilar to c1, must hit LRU cache with exact mask parity
    const r2 = try eval.advanceToken(&vocab, 2);
    try std.testing.expect(r2 == .advanced);
    const c2 = eval.cloneCursor();
    const hashes_before_hit = eval.hash_computations;
    var mask_b = [_]u32{0} ** 2;
    const n_b = try eval.fillMaskForCursor(c2, &vocab, &mask_b);
    try std.testing.expectEqual(hashes_before_hit, eval.hash_computations);
    try std.testing.expectEqual(n_a, n_b);
    try std.testing.expectEqualSlices(u32, &mask_a, &mask_b);
}

test "grammar_cfg: right-recursive grammar triggers geometric compaction backoff and pool cap" {
    const alloc = std.testing.allocator;
    const gbnf =
        \\root ::= "(" root ")" | "a"
    ;
    var g = try compileGbnf(alloc, gbnf);
    defer g.deinit();

    const slices = [_][]const u8{ "<eos>", "(", ")", "a" };
    const specials = [_]bool{ true, false, false, false };
    var vocab = try TokenVocabView.initFromSlices(alloc, slices.len, &slices, &specials, &[_]u32{0});
    defer vocab.deinit(alloc);

    // 1. Advance > COMPACT_THRESHOLD_FRAMES (4096) on right-recursive chain where all frames stay live
    {
        var eval = try EarleyEvaluator.initBorrowed(alloc, &g);
        defer eval.deinit();
        for (0..4200) |_| {
            const res = try eval.advanceToken(&vocab, 1);
            try std.testing.expect(res == .advanced);
        }
        // Geometric backoff must trigger only once around 4096 (next_compact_at doubles to >= 8192)
        try std.testing.expectEqual(@as(usize, 1), eval.compaction_attempts);
        try std.testing.expect(eval.next_compact_at >= 8192);
    }

    // 2. Pool byte ceiling fails closed cleanly with GrammarComplexityExceeded
    {
        var eval = try EarleyEvaluator.initBorrowed(alloc, &g);
        defer eval.deinit();
        eval.max_pool_bytes = 8192;
        var hit_cap = false;
        for (0..500) |_| {
            _ = eval.advanceToken(&vocab, 1) catch |err| {
                try std.testing.expectEqual(error.GrammarComplexityExceeded, err);
                hit_cap = true;
                break;
            };
        }
        try std.testing.expect(hit_cap);
    }
}

test "grammar_cfg: multi-line Lark/GBNF rules and OOM safety without leaks or double-frees" {
    const alloc = std.testing.allocator;

    // 1. Multi-line Lark and GBNF rules (200 continuation lines) parse cleanly in linear time
    {
        var lark_buf = std.ArrayListUnmanaged(u8){};
        defer lark_buf.deinit(alloc);
        try lark_buf.appendSlice(alloc, "start: \"item0\"\n");
        for (1..200) |i| {
            try lark_buf.writer(alloc).print("    | \"item{d}\"\n", .{i});
        }
        var g_lark = try compileLark(alloc, lark_buf.items);
        defer g_lark.deinit();
        try std.testing.expect(try g_lark.fullMatch("item0"));
        try std.testing.expect(try g_lark.fullMatch("item199"));
        try std.testing.expect(!try g_lark.fullMatch("item200"));
    }
    {
        var gbnf_buf = std.ArrayListUnmanaged(u8){};
        defer gbnf_buf.deinit(alloc);
        try gbnf_buf.appendSlice(alloc, "root ::= \"k0\"\n");
        for (1..200) |i| {
            try gbnf_buf.writer(alloc).print("    | \"k{d}\"\n", .{i});
        }
        var g_gbnf = try compileGbnf(alloc, gbnf_buf.items);
        defer g_gbnf.deinit();
        try std.testing.expect(try g_gbnf.fullMatch("k0"));
        try std.testing.expect(try g_gbnf.fullMatch("k199"));
        try std.testing.expect(!try g_gbnf.fullMatch("k200"));
    }

    // 2. OOM safety across compileLark (with /regex/i, %import, %ignore) and compileGbnf
    const lark_sample =
        \\start: WORD "=" INT
        \\WORD: /[a-z]+/i
        \\%import common.INT
        \\%import common (WS)
        \\%ignore WS
    ;
    try std.testing.checkAllAllocationFailures(alloc, struct {
        fn run(a: std.mem.Allocator) !void {
            var g = try compileLark(a, lark_sample);
            g.deinit();
        }
    }.run, .{});

    const gbnf_sample =
        \\root ::= word "=" num
        \\word ::= [a-z]+
        \\num ::= [0-9]+
    ;
    try std.testing.checkAllAllocationFailures(alloc, struct {
        fn run(a: std.mem.Allocator) !void {
            var g = try compileGbnf(a, gbnf_sample);
            g.deinit();
        }
    }.run, .{});

    // 3. CfgMaskCache.insert OOM resize does not double-free victim slot
    {
        var cache = CfgMaskCache{};
        defer cache.deinit(alloc);
        const small_bits = [_]u32{ 0x1111_1111, 0x2222_2222 };
        for (0..MASK_CACHE_CAPACITY) |i| {
            var h = [_]u8{0} ** 16;
            std.mem.writeInt(u64, h[0..8], @intCast(i), .little);
            try cache.insert(alloc, h, 1, &small_bits, 16, false);
        }
        var fail_alloc = std.testing.FailingAllocator.init(alloc, .{ .fail_index = 0 });
        const larger_bits = [_]u32{ 1, 2, 3, 4 };
        try std.testing.expectError(
            error.OutOfMemory,
            cache.insert(fail_alloc.allocator(), [_]u8{0xFF} ** 16, 2, &larger_bits, 4, false),
        );
        try std.testing.expect(cache.lookup([_]u8{0} ** 16, 1, small_bits.len) == null);
    }
}

fn refFillCfgTokenMask(
    eval: *EarleyEvaluator,
    state: u32,
    vocab: *const TokenVocabView,
    out_words: []u32,
) CfgError!usize {
    const bw = vocab.bitmap_words;
    @memset(out_words[0..bw], 0);
    if (state >= eval.frames.items.len) return 0;

    const saved = eval.mark();
    defer eval.rewindTo(saved);

    var allowed: usize = 0;
    for (0..vocab.tok_count) |tid| {
        if (!vocab.isTextToken(tid)) continue;
        const bytes = vocab.tokenBytes(tid);
        if (bytes.len == 0) continue;
        const end_s = try eval.stepSliceWithHash(state, bytes, false);
        eval.rewindTo(saved);
        if (end_s != null) {
            rx_mod.setMaskBit(out_words, tid);
            allowed += 1;
        }
    }
    if (eval.frames.items[state].is_accepting) {
        for (vocab.eos_ids) |eid| {
            if (eid < vocab.vocab_size and !rx_mod.getMaskBit(out_words, eid)) {
                rx_mod.setMaskBit(out_words, eid);
                allowed += 1;
            }
        }
    }
    rx_mod.clearPaddingBits(vocab.vocab_size, out_words[0..bw]);
    return allowed;
}

test "grammar_cfg: differential fast-path matches brute-force Earley bit-for-bit across Lark SQL and GBNF" {
    const alloc = std.testing.allocator;

    const tokens = [_][]const u8{
        "<eos>",         "<pad>",        "SELECT",       "SELECT ",
        "FROM",          " FROM ",       "WHERE",        " WHERE ",
        "id",            "name",         "user_id",      "users",
        "age",           "a",            "_",            " ",
        "  ",            "\t",           "\r\n",         ",",
        ", ",            "=",            " = ",          "0",
        "1",             "42",           "007",          "123,",
        "id,",           "id, name",     "age = 30",     "(",
        ")",             "[",            "]",            "{",
        "}",             ":",            "\"",           "\"hello",
        "hello\"",       "\"ok\"",       "\"a\":",       "\",",
        "\"}",           "\"]",          "a\\nb",        "bad\n",
        "12,34]",        "34]",          "true",         "true,",
        "false",         "null",         "1.5",          "01",
        "\xC3\xA9",      "\xE4\xB8\xAD", "SELECT_extra", "foo bar",
        "\"hello world", "world\"",      ";",            "+",
        "-",             "*",
    };
    var specials = [_]bool{false} ** tokens.len;
    specials[0] = true;
    specials[1] = true;

    var vocab = try TokenVocabView.initFromSlices(alloc, tokens.len + 5, &tokens, &specials, &[_]u32{0});
    defer vocab.deinit(alloc);

    const bw = vocab.bitmap_words;
    const fast_mask = try alloc.alloc(u32, bw);
    defer alloc.free(fast_mask);
    const ref_mask = try alloc.alloc(u32, bw);
    defer alloc.free(ref_mask);

    // 1. Lark SQL grammar (CNAME, INT, WS, %ignore WS, keywords vs identifiers)
    {
        const lark =
            \\start: "SELECT" cols "FROM" CNAME ["WHERE" cond]
            \\cols: CNAME ("," CNAME)*
            \\cond: CNAME "=" INT
            \\%import common.CNAME
            \\%import common.INT
            \\%import common.WS
            \\%ignore WS
        ;
        var g = try compileLark(alloc, lark);
        defer g.deinit();
        var eval = try EarleyEvaluator.initBorrowed(alloc, &g);
        defer eval.deinit();

        const trace_toks = [_]i32{ 3, 10, 20, 9, 5, 11, 7, 12, 22, 25 };
        for (trace_toks) |tid| {
            const c = eval.cloneCursor();
            const fast_res = try eval.fillMaskForCursorHashed(c, &vocab, fast_mask);
            const ref_cnt = try refFillCfgTokenMask(&eval, c.state, &vocab, ref_mask);
            try std.testing.expectEqual(ref_cnt, fast_res.allowed_count);
            try std.testing.expectEqualSlices(u32, ref_mask, fast_mask);
            const expected_wy = std.hash.Wyhash.hash(rx_mod.MASK_WYHASH_SEED, std.mem.sliceAsBytes(ref_mask));
            try std.testing.expectEqual(expected_wy, fast_res.mask_wyhash);

            const step = try eval.advanceToken(&vocab, tid);
            try std.testing.expect(step == .advanced);
        }
        // Check final accepting state
        const c_end = eval.cloneCursor();
        const fast_end = try eval.fillMaskForCursorHashed(c_end, &vocab, fast_mask);
        const ref_end = try refFillCfgTokenMask(&eval, c_end.state, &vocab, ref_mask);
        try std.testing.expectEqual(ref_end, fast_end.allowed_count);
        try std.testing.expectEqualSlices(u32, ref_mask, fast_mask);
    }

    // 2. GBNF grammar with overlapping regexes, literals, strings, and recursion
    {
        const gbnf =
            \\root ::= obj | arr
            \\obj ::= "{" ws pair (ws "," ws pair)* ws "}"
            \\pair ::= str ws ":" ws val
            \\arr ::= "[" ws val (ws "," ws val)* ws "]"
            \\val ::= str | num | "true" | "false" | "null" | obj | arr
            \\str ::= "\"" ([^"\\\x00-\x1f] | "\\" ["\\/bfnrt])* "\""
            \\num ::= [0-9]+ ("." [0-9]+)?
            \\ws ::= [ \t\r\n]*
        ;
        var g = try compileGbnf(alloc, gbnf);
        defer g.deinit();
        var eval = try EarleyEvaluator.initBorrowed(alloc, &g);
        defer eval.deinit();

        const trace_toks = [_]i32{ 35, 38, 13, 40, 37, 15, 39, 15, 61, 36 };
        for (trace_toks) |tid| {
            const c = eval.cloneCursor();
            const fast_res = try eval.fillMaskForCursorHashed(c, &vocab, fast_mask);
            const ref_cnt = try refFillCfgTokenMask(&eval, c.state, &vocab, ref_mask);
            try std.testing.expectEqual(ref_cnt, fast_res.allowed_count);
            try std.testing.expectEqualSlices(u32, ref_mask, fast_mask);

            const step = try eval.advanceToken(&vocab, tid);
            try std.testing.expect(step == .advanced);
        }
        const c_end = eval.cloneCursor();
        const fast_end = try eval.fillMaskForCursorHashed(c_end, &vocab, fast_mask);
        const ref_end = try refFillCfgTokenMask(&eval, c_end.state, &vocab, ref_mask);
        try std.testing.expectEqual(ref_end, fast_end.allowed_count);
        try std.testing.expectEqualSlices(u32, ref_mask, fast_mask);
    }
}

test "grammar_cfg: lazy summary_hash matches byte-by-byte hash and never collides across origins" {
    const alloc = std.testing.allocator;
    const gbnf =
        \\root ::= "{" "a" ":" str "}" | "[" str "]"
        \\str ::= "\"" [a-z]+ "\""
    ;
    var g = try compileGbnf(alloc, gbnf);
    defer g.deinit();

    // Compare multi-byte token `:"he` against single-byte steps `:`, `"`, `h`, `e`
    var ev_multi = try EarleyEvaluator.initBorrowed(alloc, &g);
    defer ev_multi.deinit();
    var ev_single = try EarleyEvaluator.initBorrowed(alloc, &g);
    defer ev_single.deinit();

    const s_m0 = (try ev_multi.stepSlice(ev_multi.committed_state, "{a")).?;
    const s_m1 = (try ev_multi.stepSlice(s_m0, ":\"he")).?;

    var s_s = ev_single.committed_state;
    for ("{a:\"he") |b| {
        s_s = (try ev_single.stepByte(s_s, b, true)).?;
    }

    try std.testing.expectEqualSlices(
        u8,
        &ev_single.frameSummaryHash(s_s).?,
        &ev_multi.frameSummaryHash(s_m1).?,
    );

    // Distinct outer contexts `:"he` (expects `}` after `"`) vs `["he` (expects `]` after `"`)
    // MUST produce distinct summary_hash values and distinct masks even when started mid-token.
    const s_arr = (try ev_multi.stepSlice(ev_multi.committed_state, "[\"he")).?;
    try std.testing.expect(!std.mem.eql(
        u8,
        &ev_multi.frameSummaryHash(s_m1).?,
        &ev_multi.frameSummaryHash(s_arr).?,
    ));

    const slices = [_][]const u8{ "<eos>", "llo\"}", "llo\"]", "x" };
    const specials = [_]bool{ true, false, false, false };
    var vocab = try TokenVocabView.initFromSlices(alloc, slices.len, &slices, &specials, &[_]u32{0});
    defer vocab.deinit(alloc);

    var m_obj = [_]u32{0} ** 2;
    var m_arr = [_]u32{0} ** 2;
    _ = try ev_multi.fillMaskForCursor(.{ .state = s_m1 }, &vocab, &m_obj);
    _ = try ev_multi.fillMaskForCursor(.{ .state = s_arr }, &vocab, &m_arr);
    try std.testing.expect(rx_mod.getMaskBit(&m_obj, 1));
    try std.testing.expect(!rx_mod.getMaskBit(&m_obj, 2));
    try std.testing.expect(!rx_mod.getMaskBit(&m_arr, 1));
    try std.testing.expect(rx_mod.getMaskBit(&m_arr, 2));
}

test "grammar_cfg: SharedCfgMaskCache warm hits, SharedCompiledGrammar concurrency, and OOM safety" {
    const alloc = std.testing.allocator;
    const lark =
        \\start: "{" CNAME ":" INT "}"
        \\%import common.CNAME
        \\%import common.INT
        \\%import common.WS
        \\%ignore WS
    ;
    const slices = [_][]const u8{ "<eos>", "{", "foo", ":", "123", "}" };
    const specials = [_]bool{ true, false, false, false, false, false };
    var vocab = try TokenVocabView.initFromSlices(alloc, slices.len, &slices, &specials, &[_]u32{0});
    defer vocab.deinit(alloc);

    var g = try compileLark(alloc, lark);
    errdefer g.deinit();
    const shared = try SharedCompiledGrammar.create(alloc, g);
    defer shared.release();

    // Evaluator 1 warms the shared mask cache
    var ev1 = try EarleyEvaluator.initShared(alloc, shared);
    defer ev1.deinit();
    var m1 = [_]u32{0} ** 2;
    const r1 = try ev1.fillMaskForCursorHashed(ev1.cloneCursor(), &vocab, &m1);
    try std.testing.expectEqual(@as(usize, 1), r1.allowed_count);
    try std.testing.expect(rx_mod.getMaskBit(&m1, 1));

    // Evaluator 2 hits the warmed shared cache immediately with exact parity
    var ev2 = try EarleyEvaluator.initShared(alloc, shared);
    defer ev2.deinit();
    var m2 = [_]u32{0} ** 2;
    const r2 = try ev2.fillMaskForCursorHashed(ev2.cloneCursor(), &vocab, &m2);
    try std.testing.expectEqual(r1.allowed_count, r2.allowed_count);
    try std.testing.expectEqual(r1.mask_wyhash, r2.mask_wyhash);
    try std.testing.expectEqualSlices(u32, &m1, &m2);

    // Concurrent stepping and mask projection across 4 threads sharing one SharedCompiledGrammar
    const ThreadCtx = struct {
        shared: *SharedCompiledGrammar,
        vocab: *const TokenVocabView,
        alloc: std.mem.Allocator,
        ok: std.atomic.Value(bool) = std.atomic.Value(bool).init(true),

        fn run(ctx: *@This()) void {
            var ev = EarleyEvaluator.initShared(ctx.alloc, ctx.shared) catch {
                ctx.ok.store(false, .release);
                return;
            };
            defer ev.deinit();
            var mask = [_]u32{0} ** 2;
            const seq = [_]i32{ 1, 2, 3, 4, 5 };
            for (seq) |tid| {
                _ = ev.fillMaskForCursorHashed(ev.cloneCursor(), ctx.vocab, &mask) catch {
                    ctx.ok.store(false, .release);
                    return;
                };
                const st = ev.advanceToken(ctx.vocab, tid) catch {
                    ctx.ok.store(false, .release);
                    return;
                };
                if (st != .advanced) {
                    ctx.ok.store(false, .release);
                    return;
                }
            }
            const end_res = ev.fillMaskForCursorHashed(ev.cloneCursor(), ctx.vocab, &mask) catch {
                ctx.ok.store(false, .release);
                return;
            };
            if (!rx_mod.getMaskBit(&mask, 0) or end_res.allowed_count != 1) {
                ctx.ok.store(false, .release);
            }
        }
    };

    var tctx = ThreadCtx{ .shared = shared, .vocab = &vocab, .alloc = alloc };
    var threads: [4]std.Thread = undefined;
    for (&threads) |*th| th.* = try std.Thread.spawn(.{}, ThreadCtx.run, .{&tctx});
    for (&threads) |*th| th.join();
    try std.testing.expect(tctx.ok.load(.acquire));

    // OOM safety for EarleyEvaluator.initShared
    try std.testing.checkAllAllocationFailures(alloc, struct {
        fn run(a: std.mem.Allocator, sh: *SharedCompiledGrammar) !void {
            var ev = try EarleyEvaluator.initShared(a, sh);
            ev.deinit();
        }
    }.run, .{shared});
}

test "grammar_cfg: SQL Lark literal-to-regex boundary mask parity" {
    const alloc = std.testing.allocator;
    const lark =
        \\start: "SELECT " cols " FROM " IDENT " WHERE " IDENT " = " NUM ";"
        \\cols: IDENT (", " IDENT)*
        \\IDENT: /[a-z_][a-z0-9_]{1,15}/
        \\NUM: /[1-9][0-9]{0,5}/
    ;
    const slices = [_][]const u8{
        "<eos>", "SELECT", " ",      " id",  " The",   " 123",   " _a",        " a",      " a12345678901234567",
        " id,",  " id!",   ", ",     "name", " FROM",  " users", " WHERE",     " org_id", " = ",
        "42",    ";",      " = 42;", "id(",  "users.", "foo\n",  "id\xc3\xa9", "foo_bar",
    };
    const specials = [_]bool{true} ++ ([_]bool{false} ** (slices.len - 1));
    var vocab = try TokenVocabView.initFromSlices(alloc, slices.len, &slices, &specials, &[_]u32{0});
    defer vocab.deinit(alloc);

    var g = try compileLark(alloc, lark);
    defer g.deinit();
    var ev = try EarleyEvaluator.initBorrowed(alloc, &g);
    defer ev.deinit();

    // Step through a full valid SQL sequence, verifying computeTokenMask matches brute-force stepToken at every state.
    const seq = [_]i32{ 1, 3, 11, 12, 13, 14, 15, 16, 20 }; // "SELECT" + " id" + ", " + "name" + " FROM" + " users" + " WHERE" + " org_id" + " = 42;"
    var fast_mask = [_]u32{0} ** 2;
    for (seq) |step_tok| {
        const cur = ev.cloneCursor();
        _ = try ev.fillMaskForCursorHashed(cur, &vocab, &fast_mask);
        for (0..slices.len) |ti| {
            const want = blk: {
                if (ti == 0) break :blk ev.isAccepting(cur.state);
                const s = try ev.stepSlice(cur.state, slices[ti]);
                ev.rewindSpeculative();
                break :blk s != null;
            };
            const got = rx_mod.getMaskBit(&fast_mask, ti);
            try std.testing.expectEqual(want, got);
        }
        const st = try ev.advanceToken(&vocab, step_tok);
        try std.testing.expectEqual(EarleyStepResult{ .advanced = .{ .state = ev.committed_state, .finished = false } }, st);
    }
    const end_cur = ev.cloneCursor();
    const end_res = try ev.fillMaskForCursorHashed(end_cur, &vocab, &fast_mask);
    try std.testing.expect(rx_mod.getMaskBit(&fast_mask, 0));
    try std.testing.expectEqual(@as(usize, 1), end_res.allowed_count);
}
