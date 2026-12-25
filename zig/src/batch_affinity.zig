// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// batch_affinity.zig — Galaxy Tier 3 (G3.2): Starvation-Free Expert/Domain-Affinity
// Micro-Batch Admission Scheduler for NeuTR Strata Continuous Batching (B=16..48)
//
// Physics & Motivation (Qwen4-35B-A3B: 40L, E=256 top-8, 4.375 bpw Planar-P6):
//   - MoE expert routing is strongly domain-clustered (code syntax, JSON/tool-call
//     schemas, CJK/Unicode scripts, LaTeX/math notation, natural language prose).
//   - Admitting waiting requests with high domain/token-signature overlap against
//     currently active decode slots increases MoE expert sharing across the batch,
//     reducing unique active experts U per verify step -> fewer cold DRAM bytes
//     with STRICTLY 0.000000 KL (pure scheduling, zero model perturbation!).
//   - Strictly enforces a FIFO aging deadline (`max_wait_ns`, default 250 ms) so
//     NO out-of-domain request can EVER starve behind an infinite same-domain stream.
//
// Drop-in `zig/src/engine.zig` Integration Guide (Zero Core Changes Required Here):
//   1. Add `domain_sig: u64 = 0,` to `GenRequest` and populate at request enqueue:
//        `req.domain_sig = batch_affinity.fingerprintCombined(req.prompt_tokens, raw_prompt_opt);`
//   2. At waiting admission (`engine.zig` ~L5184 batch-prefill pack & ~L5460 fallback):
//        Build stack arrays `active_sigs[0..active.len]` and `cands[0..waiting.len]`
//        (marking `eligible = !cancelled and moe_ok and loop_ok`), then call:
//        `batch_affinity.selectBestWaitingIndex(active_sigs, cands, std.time.nanoTimestamp(), batch_affinity.DEFAULT_MAX_WAIT_NS)`
//        instead of blindly popping index 0!
// =============================================================================

const std = @import("std");

/// Default starvation-prevention FIFO aging ceiling (250 ms).
pub const DEFAULT_MAX_WAIT_NS: i128 = 250 * std.time.ns_per_ms;

/// Wave 12 (#6b): Default team co-scheduling bonus weight as a fraction of full 64-bit
/// domain overlap (+0.35 * 64 = +22.4 effective overlap bits per same-team active slot;
/// ZERO impact whenever `team_hash == 0`).
pub const DEFAULT_TEAM_BONUS_WEIGHT: f32 = 0.35;

/// Bounded sampling caps guaranteeing O(1) < 2 us fingerprinting even on 128K-token prompts.
pub const MAX_SAMPLE_TOKENS: usize = 256;
pub const MAX_SAMPLE_BYTES: usize = 512;

pub const DomainKind = enum(u8) {
    prose = 0,
    code = 1,
    json_tool = 2,
    cjk = 3,
    latex_math = 4,
};

pub const WaitingCandidate = struct {
    sig: u64,
    enqueued_ns: i128,
    eligible: bool = true,
    team_hash: u64 = 0,
};

pub const SelectionResult = struct {
    index: usize,
    starvation_override: bool,
    mean_overlap_bits: f32,
    team_bonus_bits: f32 = 0.0,
};

// -----------------------------------------------------------------------------
// Fast Comptime SIMD 64-Bit SimHash Engine (4 KiB L1-resident LUT, 8 NEON adds/hash)
// -----------------------------------------------------------------------------

const Vec8i16 = @Vector(8, i16);

const BYTE_SIGN_LUT: [256]Vec8i16 = blk: {
    @setEvalBranchQuota(10000);
    var tbl: [256]Vec8i16 = undefined;
    for (0..256) |b| {
        var v: [8]i16 = undefined;
        for (0..8) |bit| {
            v[bit] = if (((b >> @intCast(bit)) & 1) != 0) 1 else -1;
        }
        tbl[b] = v;
    }
    break :blk tbl;
};

pub inline fn splitmix64(x_in: u64) u64 {
    var z = x_in +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

// Well-separated deterministic 64-bit domain basis signatures (16-bit orthogonal quadrants
// plus independent splitmix anchors so every domain pair is ~orthogonal while intra-domain
// votes reinforce strongly!).
const DOMAIN_BASIS: [5]u64 = .{
    0xA55A_3C96_69C3_5AA5, // prose
    0xF00F_0FF0_C33C_3CC3, // code
    0xCC33_AA55_33CC_55AA, // json_tool
    0xFF00_FF00_00FF_00FF, // cjk
    0x0F0F_F0F0_5555_AAAA, // latex_math
};

const SimHash64 = struct {
    acc: [8]Vec8i16 = [_]Vec8i16{@splat(0)} ** 8,

    inline fn addHash1(self: *SimHash64, h: u64) void {
        inline for (0..8) |k| {
            const byte: u8 = @truncate(h >> @intCast(k * 8));
            self.acc[k] += BYTE_SIGN_LUT[byte];
        }
    }

    inline fn addHashWeighted(self: *SimHash64, h: u64, weight: i16) void {
        if (weight == 0) return;
        if (weight == 1) {
            self.addHash1(h);
            return;
        }
        const wv: Vec8i16 = @splat(weight);
        inline for (0..8) |k| {
            const byte: u8 = @truncate(h >> @intCast(k * 8));
            self.acc[k] += BYTE_SIGN_LUT[byte] * wv;
        }
    }

    inline fn finalize(self: *const SimHash64) u64 {
        var sig: u64 = 0;
        const zero: Vec8i16 = @splat(0);
        inline for (0..8) |k| {
            const mask_vec = self.acc[k] >= zero;
            const bits: u8 = @bitCast(mask_vec);
            sig |= @as(u64, bits) << @intCast(k * 8);
        }
        return sig;
    }
};

// -----------------------------------------------------------------------------
// Fast Structural Feature Extractor & Domain Classifier (< 1 us on Grace CPU)
// -----------------------------------------------------------------------------

const TextFeatures = struct {
    n_bytes: u32 = 0,
    n_alpha: u32 = 0,
    n_digit: u32 = 0,
    n_space: u32 = 0,
    n_code_sym: u32 = 0,
    n_code_kw: u32 = 0,
    n_json_pat: u32 = 0,
    n_json_kw: u32 = 0,
    n_cjk_runes: u32 = 0,
    n_latex_pat: u32 = 0,
    n_latex_cmd: u32 = 0,
    n_quote: u32 = 0,
    n_colon: u32 = 0,
    n_brace: u32 = 0,
};

inline fn isAsciiAlpha(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z');
}

inline fn isAsciiAlnumOrUnderscore(c: u8) bool {
    return isAsciiAlpha(c) or (c >= '0' and c <= '9') or c == '_';
}

inline fn hashBytesFnv(slice: []const u8, domain_salt: u64) u64 {
    var h: u64 = 0xCBF29CE484222325 ^ domain_salt;
    for (slice) |b| {
        const lc: u8 = if (b >= 'A' and b <= 'Z') b + 32 else b;
        h ^= lc;
        h *%= 0x100000001B3;
    }
    return splitmix64(h);
}

inline fn isCodeKeyword(w: []const u8) bool {
    if (w.len < 2 or w.len > 10) return false;
    return switch (w.len) {
        2 => std.mem.eql(u8, w, "fn") or std.mem.eql(u8, w, "if"),
        3 => std.mem.eql(u8, w, "def") or std.mem.eql(u8, w, "pub") or std.mem.eql(u8, w, "var") or
            std.mem.eql(u8, w, "let") or std.mem.eql(u8, w, "int") or std.mem.eql(u8, w, "for"),
        4 => std.mem.eql(u8, w, "func") or std.mem.eql(u8, w, "void") or std.mem.eql(u8, w, "auto") or
            std.mem.eql(u8, w, "impl") or std.mem.eql(u8, w, "self") or std.mem.eql(u8, w, "elif"),
        5 => std.mem.eql(u8, w, "const") or std.mem.eql(u8, w, "class") or std.mem.eql(u8, w, "while") or
            std.mem.eql(u8, w, "async") or std.mem.eql(u8, w, "await") or std.mem.eql(u8, w, "match"),
        6 => std.mem.eql(u8, w, "struct") or std.mem.eql(u8, w, "return") or std.mem.eql(u8, w, "import") or
            std.mem.eql(u8, w, "extern") or std.mem.eql(u8, w, "static") or std.mem.eql(u8, w, "inline"),
        7 => std.mem.eql(u8, w, "include") or std.mem.eql(u8, w, "typedef") or std.mem.eql(u8, w, "package") or
            std.mem.eql(u8, w, "comptime"[0..7]),
        8 => std.mem.eql(u8, w, "function") or std.mem.eql(u8, w, "template") or std.mem.eql(u8, w, "comptime") or
            std.mem.eql(u8, w, "typename"),
        9 => std.mem.eql(u8, w, "namespace") or std.mem.eql(u8, w, "constexpr"),
        else => false,
    };
}

inline fn isJsonToolKeyword(w: []const u8) bool {
    if (w.len < 4 or w.len > 11) return false;
    return switch (w.len) {
        4 => std.mem.eql(u8, w, "type") or std.mem.eql(u8, w, "name") or std.mem.eql(u8, w, "enum") or
            std.mem.eql(u8, w, "null") or std.mem.eql(u8, w, "true"),
        5 => std.mem.eql(u8, w, "tools") or std.mem.eql(u8, w, "items") or std.mem.eql(u8, w, "false"),
        6 => std.mem.eql(u8, w, "object") or std.mem.eql(u8, w, "string") or std.mem.eql(u8, w, "schema"),
        8 => std.mem.eql(u8, w, "required") or std.mem.eql(u8, w, "function") or std.mem.eql(u8, w, "toolcall"),
        9 => std.mem.eql(u8, w, "arguments") or std.mem.eql(u8, w, "tool_call"),
        10 => std.mem.eql(u8, w, "properties") or std.mem.eql(u8, w, "parameters"),
        11 => std.mem.eql(u8, w, "description"),
        else => false,
    };
}

fn scanTextSegment(seg: []const u8, feat: *TextFeatures, sh: ?*SimHash64, tok_weight: i16) void {
    feat.n_bytes += @intCast(seg.len);
    var i: usize = 0;
    while (i < seg.len) {
        const c = seg[i];
        // Fast UTF-8 CJK / Kana / Hangul detection (3-byte sequences 0xE3..0xE9, 0xEA..0xED, 0xEF)
        if (c >= 0xE3 and c <= 0xEF and i + 2 < seg.len and (seg[i + 1] & 0xC0) == 0x80 and (seg[i + 2] & 0xC0) == 0x80) {
            feat.n_cjk_runes += 1;
            if (sh) |s| {
                const rune_u24: u64 = (@as(u64, c) << 16) | (@as(u64, seg[i + 1]) << 8) | @as(u64, seg[i + 2]);
                s.addHashWeighted(splitmix64(rune_u24 ^ 0x434A4B5F52554E45), tok_weight);
            }
            i += 3;
            continue;
        }
        // LaTeX backslash macro: \frac, \sum, \alpha, \begin, \[ ...
        if (c == '\\' and i + 1 < seg.len) {
            const nxt = seg[i + 1];
            if (isAsciiAlpha(nxt)) {
                const start = i;
                i += 2;
                while (i < seg.len and isAsciiAlpha(seg[i]) and (i - start) < 20) : (i += 1) {}
                feat.n_latex_cmd += 1;
                if (sh) |s| s.addHashWeighted(hashBytesFnv(seg[start..i], 0x4C415445585F434D), tok_weight * 2);
                continue;
            } else if (nxt == '[' or nxt == ']' or nxt == '(' or nxt == ')' or nxt == '{' or nxt == '}') {
                feat.n_latex_pat += 2;
                i += 2;
                continue;
            }
        }
        // Math delimiters: $$, $...$, _{, ^{
        if (c == '$') {
            feat.n_latex_pat += 2;
            if (i + 1 < seg.len and seg[i + 1] == '$') {
                feat.n_latex_pat += 3;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if ((c == '_' or c == '^') and i + 1 < seg.len and seg[i + 1] == '{') {
            feat.n_latex_pat += 3;
            i += 2;
            continue;
        }
        // Quoted JSON key pattern: "key":
        if (c == '"') {
            feat.n_quote += 1;
            if (i + 2 < seg.len) {
                var j = i + 1;
                while (j < seg.len and (j - i) < 24 and seg[j] != '"' and seg[j] != '\n') : (j += 1) {}
                if (j < seg.len and seg[j] == '"') {
                    var k = j + 1;
                    while (k < seg.len and seg[k] == ' ') : (k += 1) {}
                    if (k < seg.len and seg[k] == ':') {
                        feat.n_json_pat += 3;
                        const key = seg[i + 1 .. j];
                        if (isJsonToolKeyword(key)) feat.n_json_kw += 2;
                        if (sh) |s| s.addHashWeighted(hashBytesFnv(key, 0x4A534F4E5F4B4559), tok_weight * 2);
                        i = k + 1;
                        continue;
                    }
                }
            }
            i += 1;
            continue;
        }
        // ASCII word token
        if (isAsciiAlpha(c)) {
            const start = i;
            i += 1;
            while (i < seg.len and isAsciiAlnumOrUnderscore(seg[i]) and (i - start) < 24) : (i += 1) {}
            const word = seg[start..i];
            feat.n_alpha += @intCast(word.len);
            if (word.len >= 2 and word.len <= 11) {
                var lc_buf: [12]u8 = undefined;
                for (word, 0..) |ch, wi| lc_buf[wi] = if (ch >= 'A' and ch <= 'Z') ch + 32 else ch;
                const lc = lc_buf[0..word.len];
                if (isCodeKeyword(lc)) feat.n_code_kw += 1;
                if (isJsonToolKeyword(lc)) feat.n_json_kw += 1;
            }
            if (sh) |s| s.addHashWeighted(hashBytesFnv(word, 0x574F52445F544F4B), tok_weight);
            continue;
        }
        if (c >= '0' and c <= '9') {
            feat.n_digit += 1;
            i += 1;
            continue;
        }
        if (c == ' ' or c == '\n' or c == '\r' or c == '\t') {
            feat.n_space += 1;
            i += 1;
            continue;
        }
        // Code & JSON punctuation / 2-char operators
        if (c == '{' or c == '}' or c == '[' or c == ']') {
            feat.n_brace += 1;
            feat.n_code_sym += 1;
            if (i + 1 < seg.len and ((c == '{' and seg[i + 1] == '"') or (c == '[' and seg[i + 1] == '{'))) {
                feat.n_json_pat += 2;
            }
            if (sh) |s| s.addHashWeighted(splitmix64(@as(u64, c) ^ 0x53594D5F42524143), tok_weight);
            i += 1;
            continue;
        }
        if (c == ':') {
            feat.n_colon += 1;
            if (i + 1 < seg.len and seg[i + 1] == ':') {
                feat.n_code_sym += 3;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if (c == ';' or c == '#' or c == '<' or c == '>' or c == '(' or c == ')' or c == '=' or c == '!' or c == '&' or c == '|') {
            feat.n_code_sym += 1;
            if (i + 1 < seg.len) {
                const n = seg[i + 1];
                if ((c == '-' and n == '>') or (c == '=' and (n == '>' or n == '=')) or (c == '!' and n == '=')) {
                    feat.n_code_sym += 2;
                    if (sh) |s| s.addHashWeighted(splitmix64((@as(u64, c) << 8) | n ^ 0x4F505F4249475241), tok_weight);
                    i += 2;
                    continue;
                }
            }
            i += 1;
            continue;
        }
        if (c == '-' and i + 1 < seg.len and seg[i + 1] == '>') {
            feat.n_code_sym += 3;
            i += 2;
            continue;
        }
        i += 1;
    }
}

fn scoreDomains(f: TextFeatures) [5]u32 {
    const cjk_score: u32 = f.n_cjk_runes * 14;
    const latex_score: u32 = f.n_latex_cmd * 16 + f.n_latex_pat * 10;
    const json_score: u32 = f.n_json_pat * 12 + f.n_json_kw * 8 +
        (if (f.n_quote >= 4 and f.n_colon >= 2 and f.n_brace >= 2) @as(u32, 18) else 0);
    const code_score: u32 = f.n_code_kw * 12 + f.n_code_sym * 4;
    // Prose dominates when alphabetic words & spaces dominate without heavy structural markers
    const struct_max = @max(@max(cjk_score, latex_score), @max(json_score, code_score));
    const prose_raw: u32 = (f.n_alpha / 5) + (f.n_space / 3);
    const prose_score: u32 = if (struct_max < 24) prose_raw + 20 else prose_raw / 2;
    return .{ prose_score, code_score, json_score, cjk_score, latex_score };
}

fn classifyFromScores(scores: [5]u32) DomainKind {
    var best_idx: usize = 0;
    var best_val: u32 = scores[0];
    for (1..5) |k| {
        if (scores[k] > best_val) {
            best_val = scores[k];
            best_idx = k;
        }
    }
    return @enumFromInt(best_idx);
}

/// Fast O(1)-bounded domain classifier over raw UTF-8 prompt text (< 1 us).
pub fn classifyDomain(text: []const u8) DomainKind {
    if (text.len == 0) return .prose;
    var feat = TextFeatures{};
    if (text.len <= MAX_SAMPLE_BYTES) {
        scanTextSegment(text, &feat, null, 1);
    } else {
        const pre = text[0..192];
        const mid_start = (text.len - 64) / 2;
        const mid = text[mid_start .. mid_start + 64];
        const suf = text[text.len - 256 ..];
        scanTextSegment(pre, &feat, null, 1);
        scanTextSegment(mid, &feat, null, 1);
        scanTextSegment(suf, &feat, null, 1);
    }
    return classifyFromScores(scoreDomains(feat));
}

/// Compute a 64-bit domain + lexical SimHash fingerprint from raw UTF-8 prompt text.
/// Bounded to <= 512 sampled bytes (prefix + middle + suffix) so latency is < 1.5 us
/// even for multi-megabyte prompts!
pub fn fingerprintText(text: []const u8) u64 {
    if (text.len == 0) return DOMAIN_BASIS[@intFromEnum(DomainKind.prose)];
    var feat = TextFeatures{};
    var sh = SimHash64{};

    if (text.len <= MAX_SAMPLE_BYTES) {
        scanTextSegment(text, &feat, &sh, 1);
    } else {
        const pre = text[0..192];
        const mid_start = (text.len - 64) / 2;
        const mid = text[mid_start .. mid_start + 64];
        const suf = text[text.len - 256 ..];
        scanTextSegment(pre, &feat, &sh, 1);
        scanTextSegment(mid, &feat, &sh, 1);
        scanTextSegment(suf, &feat, &sh, 2); // recent suffix weighs 2x (drives immediate decode routing!)
    }

    const scores = scoreDomains(feat);
    const dom = classifyFromScores(scores);
    const dom_idx = @intFromEnum(dom);

    // Inject strong deterministic domain-regime basis anchor scaled relative to lexical token count
    // so same-domain requests cluster tightly while lexical tokens still resolve sub-domains!
    const anchor_w: i16 = @intCast(@min(@as(u32, 96), @max(@as(u32, 24), (feat.n_bytes / 12) + 20)));
    sh.addHashWeighted(DOMAIN_BASIS[dom_idx], anchor_w);

    // Secondary domain signal (e.g. code inside JSON tool call or math inside prose)
    var sec_idx: usize = dom_idx;
    var sec_val: u32 = 0;
    for (0..5) |k| {
        if (k != dom_idx and scores[k] > sec_val) {
            sec_val = scores[k];
            sec_idx = k;
        }
    }
    if (sec_idx != dom_idx and sec_val * 3 >= scores[dom_idx] and sec_val >= 16) {
        sh.addHashWeighted(DOMAIN_BASIS[sec_idx], @max(@as(i16, 4), @divTrunc(anchor_w, 4)));
    }
    return sh.finalize();
}

/// Compute a 64-bit token-ID unigram + bigram + vocab-bucket SimHash fingerprint directly
/// from `GenRequest.prompt_tokens` (`[]const i32`) in < 1 us with ZERO allocations!
pub fn fingerprintTokens(tokens: []const i32) u64 {
    if (tokens.len == 0) return DOMAIN_BASIS[0];
    var sh = SimHash64{};

    // Coarse 8-bucket vocab range histogram (captures ASCII/punct vs English vs CJK vs special IDs!)
    var range_hist: [8]u16 = .{ 0, 0, 0, 0, 0, 0, 0, 0 };

    const addToken = struct {
        inline fn call(s: *SimHash64, hist: *[8]u16, tok: i32, prev_tok: i32, has_prev: bool, w: i16) void {
            const ut: u64 = @bitCast(@as(i64, tok));
            s.addHashWeighted(splitmix64(ut ^ 0x544F4B5F554E4931), w);
            if (has_prev) {
                const up: u64 = @bitCast(@as(i64, prev_tok));
                const bi = (up *% 0x9E3779B97F4A7C15) ^ (ut *% 0xBF58476D1CE4E5B9);
                s.addHashWeighted(splitmix64(bi ^ 0x544F4B5F42494732), w);
            }
            const bucket: usize = if (tok < 0)
                7
            else if (tok < 256)
                0
            else if (tok < 4096)
                1
            else if (tok < 16384)
                2
            else if (tok < 65536)
                3
            else if (tok < 120000)
                4
            else if (tok < 200000)
                5
            else
                6;
            hist[bucket] +|= 1;
        }
    }.call;

    if (tokens.len <= MAX_SAMPLE_TOKENS) {
        var prev: i32 = 0;
        const suffix_start = if (tokens.len > 64) tokens.len - 64 else 0;
        for (tokens, 0..) |t, idx| {
            const w: i16 = if (idx >= suffix_start) 2 else 1;
            addToken(&sh, &range_hist, t, prev, idx > 0, w);
            prev = t;
        }
    } else {
        // O(1) bounded window: 96 prefix + 32 strided middle + 128 suffix = 256 tokens max!
        var prev: i32 = 0;
        for (tokens[0..96], 0..) |t, idx| {
            addToken(&sh, &range_hist, t, prev, idx > 0, 1);
            prev = t;
        }
        const mid_lo: usize = 96;
        const mid_hi: usize = tokens.len - 128;
        const mid_span = mid_hi - mid_lo;
        const step = @max(@as(usize, 1), mid_span / 32);
        var mi: usize = mid_lo;
        var taken: usize = 0;
        while (mi < mid_hi and taken < 32) : ({
            mi += step;
            taken += 1;
        }) {
            addToken(&sh, &range_hist, tokens[mi], prev, false, 1);
            prev = tokens[mi];
        }
        const suf = tokens[tokens.len - 128 ..];
        for (suf, 0..) |t, idx| {
            addToken(&sh, &range_hist, t, prev, idx > 0, 2);
            prev = t;
        }
    }

    // Inject dominant token-ID regime bucket votes (coarse domain prior even without text!)
    for (range_hist, 0..) |cnt, b| {
        if (cnt >= 8) {
            const bw: i16 = @intCast(@min(@as(u16, 24), cnt / 4));
            sh.addHashWeighted(splitmix64(@as(u64, b) *% 0xD6E8FEB86659FD93 ^ 0x564F4341425F424B), bw);
        }
    }

    return sh.finalize();
}

/// Unified fingerprint combining raw UTF-8 text (when available at enqueue) + token IDs.
pub fn fingerprintCombined(tokens: []const i32, text: ?[]const u8) u64 {
    const raw = text orelse return fingerprintTokens(tokens);
    if (raw.len == 0) return fingerprintTokens(tokens);
    if (tokens.len == 0) return fingerprintText(raw);

    // Combine text signature (domain + lexical) and token signature (exact BPE IDs)
    // via weighted 64-bit vote fusion (2/3 text domain+lexical, 1/3 BPE token IDs)
    const sig_txt = fingerprintText(raw);
    const sig_tok = fingerprintTokens(tokens);
    var sh = SimHash64{};
    sh.addHashWeighted(sig_txt, 2);
    sh.addHashWeighted(sig_tok, 1);
    return sh.finalize();
}

// -----------------------------------------------------------------------------
// Similarity Metrics & Starvation-Free Micro-Batch Admission Scheduler
// -----------------------------------------------------------------------------

/// Number of matching bits in [0..64] between two 64-bit signatures (1 CPU popcnt!).
pub inline fn hammingOverlap(a: u64, b: u64) u8 {
    return @intCast(64 - @as(u8, @popCount(a ^ b)));
}

/// Normalized bit-agreement in [0.0, 1.0].
pub inline fn normalizedOverlap(a: u64, b: u64) f32 {
    return @as(f32, @floatFromInt(hammingOverlap(a, b))) / 64.0;
}

/// SimHash Jaccard / positive-cosine overlap estimate in [0.0, 1.0] (orthogonal 32/64 -> 0.0).
pub inline fn jaccardEstimate(a: u64, b: u64) f32 {
    const ov = hammingOverlap(a, b);
    if (ov <= 32) return 0.0;
    return @as(f32, @floatFromInt(ov - 32)) / 32.0;
}

/// Deterministic case-insensitive 64-bit hash for agent team names (`X-Strata-Agent-Team`
/// or `AgentFeedBoard` team). Returns `0` for empty/whitespace strings so untagged requests
/// receive strictly zero team bonus. Matches `agent_feed.hashLowerFnv` bit-for-bit.
pub fn hashTeamName(team: []const u8) u64 {
    const trimmed = std.mem.trim(u8, team, " \t\r\n");
    if (trimmed.len == 0) return 0;
    var h: u64 = 0xCBF29CE484222325;
    for (trimmed) |c| {
        const lc: u8 = if (c >= 'A' and c <= 'Z') c + 32 else c;
        h ^= lc;
        h *%= 0x100000001B3;
    }
    const out = splitmix64(h);
    return if (out == 0) 1 else out;
}

/// Total Hamming overlap bits between candidate `cand_sig` and all currently active slots.
pub inline fn batchAffinityScore(active_sigs: []const u64, cand_sig: u64) u64 {
    var sum: u64 = 0;
    for (active_sigs) |asig| {
        sum += hammingOverlap(cand_sig, asig);
    }
    return sum;
}

/// Fraction in `[0.0, 1.0]` of active slots sharing `cand_team`.
/// Returns `0.0` immediately when `cand_team == 0` or `active_teams.len == 0`.
pub inline fn teamMatchFraction(active_teams: []const u64, cand_team: u64) f32 {
    if (cand_team == 0 or active_teams.len == 0) return 0.0;
    var matches: usize = 0;
    for (active_teams) |at| {
        if (at == cand_team) matches += 1;
    }
    return @as(f32, @floatFromInt(matches)) / @as(f32, @floatFromInt(active_teams.len));
}

/// Effective team co-scheduling bonus in bit-overlap units (`team_bonus_weight * 64.0 * match_frac`).
/// Strictly `0.0` whenever `cand_team == 0`, `active_teams.len == 0`, or `team_bonus_weight <= 0.0`.
pub inline fn teamBonusBits(active_teams: []const u64, cand_team: u64, team_bonus_weight: f32) f32 {
    if (cand_team == 0 or active_teams.len == 0 or team_bonus_weight <= 0.0) return 0.0;
    return team_bonus_weight * 64.0 * teamMatchFraction(active_teams, cand_team);
}

/// Core starvation-free admission selector:
///   - Picks the eligible waiting request maximizing Hamming/Jaccard overlap against
///     `active_sigs` (maximizing MoE expert sharing -> minimizing unique experts U, 0.0 KL).
///   - Strictly enforces the FIFO aging deadline `max_wait_ns` (default 250 ms):
///     if ANY eligible waiting item has waited `>= max_wait_ns`, immediately selects
///     the OLDEST expired eligible item (FIFO tie-break) so NO request ever starves!
///   - Fast paths: empty waiting -> null; 1 eligible item -> O(1); empty active -> strict FIFO.
pub fn selectBestWaitingIndex(
    active_sigs: []const u64,
    waiting_items: []const WaitingCandidate,
    now_ns: i128,
    max_wait_ns: i128,
) ?usize {
    const res = selectBestWaitingDetailed(active_sigs, waiting_items, now_ns, max_wait_ns) orelse return null;
    return res.index;
}

/// Detailed variant returning starvation-override flag & mean overlap bits for scheduler telemetry.
pub fn selectBestWaitingDetailed(
    active_sigs: []const u64,
    waiting_items: []const WaitingCandidate,
    now_ns: i128,
    max_wait_ns: i128,
) ?SelectionResult {
    return selectBestWaitingWithTeams(active_sigs, &.{}, waiting_items, now_ns, max_wait_ns, 0.0);
}

/// Wave 12 (#6b): Team-aware starvation-free admission selector.
/// Combines 64-bit domain SimHash overlap with a configurable `team_bonus_weight` (default `0.35`)
/// so concurrent agents from the same team (sharing tools/system prompt/domain experts) co-schedule
/// in the same `B=8..32` batch, reducing `d_n_unique` active MoE experts per verify step.
/// Strictly zero impact when `team_hash == 0` or `active_teams.len == 0` or `team_bonus_weight <= 0.0`,
/// and strictly honors `max_wait_ns` FIFO aging so no request can ever starve.
pub fn selectBestWaitingWithTeams(
    active_sigs: []const u64,
    active_teams: []const u64,
    waiting_items: []const WaitingCandidate,
    now_ns: i128,
    max_wait_ns: i128,
    team_bonus_weight: f32,
) ?SelectionResult {
    if (waiting_items.len == 0) return null;

    // Single-item O(1) fast path
    if (waiting_items.len == 1) {
        const c = waiting_items[0];
        if (!c.eligible) return null;
        const wait_ns = if (now_ns > c.enqueued_ns) now_ns - c.enqueued_ns else 0;
        const eff_max = if (max_wait_ns > 0) max_wait_ns else 0;
        const mean_ov: f32 = if (active_sigs.len > 0)
            @as(f32, @floatFromInt(batchAffinityScore(active_sigs, c.sig))) / @as(f32, @floatFromInt(active_sigs.len))
        else
            64.0;
        const t_bonus = teamBonusBits(active_teams, c.team_hash, team_bonus_weight);
        return .{
            .index = 0,
            .starvation_override = (wait_ns >= eff_max),
            .mean_overlap_bits = mean_ov,
            .team_bonus_bits = t_bonus,
        };
    }

    // Empty active batch: strict FIFO (pick oldest / first eligible seed request)
    if (active_sigs.len == 0) {
        var best_fifo: ?usize = null;
        var oldest_enq: i128 = std.math.maxInt(i128);
        for (waiting_items, 0..) |cand, i| {
            if (!cand.eligible) continue;
            if (best_fifo == null or cand.enqueued_ns < oldest_enq) {
                best_fifo = i;
                oldest_enq = cand.enqueued_ns;
            }
        }
        const idx = best_fifo orelse return null;
        return .{ .index = idx, .starvation_override = false, .mean_overlap_bits = 64.0, .team_bonus_bits = 0.0 };
    }

    const eff_max_wait: i128 = if (max_wait_ns > 0) max_wait_ns else 0;
    const inv_b = 1.0 / @as(f32, @floatFromInt(active_sigs.len));
    const use_teams = (active_teams.len > 0 and team_bonus_weight > 0.0);

    var expired_idx: ?usize = null;
    var expired_wait_ns: i128 = -1;

    var best_aff_idx: ?usize = null;
    var best_aff_score_bits: f32 = -1.0;
    var best_aff_raw_sum: u64 = 0;
    var best_aff_team_bonus: f32 = 0.0;
    var best_aff_enq: i128 = std.math.maxInt(i128);

    for (waiting_items, 0..) |cand, i| {
        if (!cand.eligible) continue;

        const wait_ns: i128 = if (now_ns > cand.enqueued_ns) now_ns - cand.enqueued_ns else 0;
        if (wait_ns >= eff_max_wait) {
            // Strict starvation ceiling hit: pick the oldest expired candidate (FIFO tie-break)
            if (expired_idx == null or wait_ns > expired_wait_ns) {
                expired_idx = i;
                expired_wait_ns = wait_ns;
            }
            continue;
        }

        // Only compute affinity if no expired candidate has already claimed the override
        if (expired_idx == null) {
            const raw_sum = batchAffinityScore(active_sigs, cand.sig);
            const t_bonus: f32 = if (use_teams and cand.team_hash != 0)
                teamBonusBits(active_teams, cand.team_hash, team_bonus_weight)
            else
                0.0;
            const total_score: f32 = @as(f32, @floatFromInt(raw_sum)) * inv_b + t_bonus;

            const is_better = if (best_aff_idx == null)
                true
            else if (t_bonus == 0.0 and best_aff_team_bonus == 0.0)
                // Exact integer comparison when neither candidate has a team bonus (bit-exact parity!)
                (raw_sum > best_aff_raw_sum or (raw_sum == best_aff_raw_sum and cand.enqueued_ns < best_aff_enq))
            else
                (total_score > best_aff_score_bits + 1e-5 or
                    (@abs(total_score - best_aff_score_bits) <= 1e-5 and cand.enqueued_ns < best_aff_enq));

            if (is_better) {
                best_aff_idx = i;
                best_aff_score_bits = total_score;
                best_aff_raw_sum = raw_sum;
                best_aff_team_bonus = t_bonus;
                best_aff_enq = cand.enqueued_ns;
            }
        }
    }

    if (expired_idx) |eidx| {
        const sc = batchAffinityScore(active_sigs, waiting_items[eidx].sig);
        const tb = if (use_teams) teamBonusBits(active_teams, waiting_items[eidx].team_hash, team_bonus_weight) else 0.0;
        return .{
            .index = eidx,
            .starvation_override = true,
            .mean_overlap_bits = @as(f32, @floatFromInt(sc)) * inv_b,
            .team_bonus_bits = tb,
        };
    }
    if (best_aff_idx) |aidx| {
        return .{
            .index = aidx,
            .starvation_override = false,
            .mean_overlap_bits = @as(f32, @floatFromInt(best_aff_raw_sum)) * inv_b,
            .team_bonus_bits = best_aff_team_bonus,
        };
    }
    return null;
}

/// Iteratively select up to `out_indices.len` waiting candidates to admit in one micro-batch,
/// updating the running active-signature set after each pick so newly admitted slots cluster
/// coherently (0 heap allocations, stack-buffered up to 64 total active slots).
pub fn selectBatchAdmissions(
    initial_active_sigs: []const u64,
    waiting_items: []const WaitingCandidate,
    now_ns: i128,
    max_wait_ns: i128,
    out_indices: []usize,
) usize {
    return selectBatchAdmissionsWithTeams(initial_active_sigs, &.{}, waiting_items, now_ns, max_wait_ns, 0.0, out_indices);
}

/// Wave 12 (#6b): Team-aware iterative multi-slot batch admission selector.
/// Updates BOTH running `cur_active_sigs` AND `cur_active_teams` after each pick so same-team
/// agents cluster together into the same `B=8..32` batch while honoring `max_wait_ns`.
pub fn selectBatchAdmissionsWithTeams(
    initial_active_sigs: []const u64,
    initial_active_teams: []const u64,
    waiting_items: []const WaitingCandidate,
    now_ns: i128,
    max_wait_ns: i128,
    team_bonus_weight: f32,
    out_indices: []usize,
) usize {
    if (out_indices.len == 0 or waiting_items.len == 0) return 0;

    var cur_active: [64]u64 = undefined;
    var cur_teams: [64]u64 = [_]u64{0} ** 64;
    var n_active: usize = @min(initial_active_sigs.len, cur_active.len);
    @memcpy(cur_active[0..n_active], initial_active_sigs[0..n_active]);
    const n_init_t = @min(initial_active_teams.len, n_active);
    if (n_init_t > 0) @memcpy(cur_teams[0..n_init_t], initial_active_teams[0..n_init_t]);

    // Track already-picked indices in a stack bitset (fast path up to 256 waiting items)
    var picked_mask: [4]u64 = .{ 0, 0, 0, 0 };
    const max_w = @min(waiting_items.len, 256);

    var n_out: usize = 0;
    while (n_out < out_indices.len) {
        var tmp_cands: [256]WaitingCandidate = undefined;
        for (0..max_w) |i| {
            const is_picked = ((picked_mask[i >> 6] >> @intCast(i & 63)) & 1) != 0;
            tmp_cands[i] = .{
                .sig = waiting_items[i].sig,
                .enqueued_ns = waiting_items[i].enqueued_ns,
                .eligible = waiting_items[i].eligible and !is_picked,
                .team_hash = waiting_items[i].team_hash,
            };
        }
        const active_t_slice: []const u64 = if (team_bonus_weight > 0.0 and n_active > 0) cur_teams[0..n_active] else &.{};
        const sel = selectBestWaitingWithTeams(
            cur_active[0..n_active],
            active_t_slice,
            tmp_cands[0..max_w],
            now_ns,
            max_wait_ns,
            team_bonus_weight,
        ) orelse break;
        const pick = sel.index;
        picked_mask[pick >> 6] |= (@as(u64, 1) << @intCast(pick & 63));
        out_indices[n_out] = pick;
        n_out += 1;
        if (n_active < cur_active.len) {
            cur_active[n_active] = waiting_items[pick].sig;
            cur_teams[n_active] = waiting_items[pick].team_hash;
            n_active += 1;
        }
    }
    return n_out;
}

// =============================================================================
// GCPU Upgrade #5: Boot-Time Self-Measured Cost-Planned Mixed-Step Scheduler
// =============================================================================
// Replaces static hard-coded `prefill_chunk` heuristics with a hardware-measured
// latency surface (`decode_us[B]` for B in {1,2,4,8,16,32,64} and
// `prefill_us[chunk]` for chunk in {32,64,128,256,512,1024,2048,4096,8192}).
//
// Populated either via boot-time self-calibration (`calibrateBoot` /
// `runBootCalibration`) or continuous online EMA updates (`recordDecodeStep`,
// `recordPrefillStep`). Automatically adapts to ANY GPU (NVIDIA DGX Spark GB10,
// AMD Strix Halo unified memory, or NVIDIA RTX 5090) so interactive TTFT and
// active-batch TPOT remain inside `latency_budget_us` with 0 heap allocations.
// =============================================================================

pub const DECODE_BUCKETS = [_]usize{ 1, 2, 4, 8, 16, 32, 64 };
pub const PREFILL_BUCKETS = [_]usize{ 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192 };
pub const DECODE_BUCKET_COUNT: usize = DECODE_BUCKETS.len;
pub const PREFILL_BUCKET_COUNT: usize = PREFILL_BUCKETS.len;
pub const MAX_PLAN_ADMISSIONS: usize = 64;
pub const COST_TAIL_ABSORB_THRESHOLD: usize = 64;
pub const DEFAULT_COST_EMA_ALPHA: f64 = 0.20;
pub const DEFAULT_DEADLINE_BOOST_NS: i128 = 100 * std.time.ns_per_ms;

/// Hardware-neutral startup priors (Spark GB10 ballpark, in microseconds).
/// Immediately superseded by boot calibration or rescaled on the first real GPU step.
pub const DEFAULT_DECODE_US = [DECODE_BUCKET_COUNT]f64{
    15_000.0, // B = 1
    16_500.0, // B = 2
    18_500.0, // B = 4
    21_500.0, // B = 8
    26_000.0, // B = 16
    33_000.0, // B = 32
    44_000.0, // B = 64
};

pub const DEFAULT_PREFILL_US = [PREFILL_BUCKET_COUNT]f64{
    9_000.0, // chunk = 32
    11_500.0, // chunk = 64
    16_000.0, // chunk = 128
    24_000.0, // chunk = 256
    40_000.0, // chunk = 512
    72_000.0, // chunk = 1024
    136_000.0, // chunk = 2048
    265_000.0, // chunk = 4096
    520_000.0, // chunk = 8192
};

pub const RequestPriority = enum(u8) {
    background = 0,
    normal = 1,
    interactive = 2,
    realtime = 3,
};

pub const BucketSample = struct {
    /// Batch size `B` (for decode) or token count `chunk` (for prefill).
    size: usize,
    /// Measured wall-clock GPU step latency in microseconds.
    latency_us: f64,
};

pub const PrefillRequest = struct {
    /// Caller-defined request identifier (e.g. queue index or request sequence ID).
    request_id: usize = 0,
    /// Remaining prompt tokens to prefill (after subtracting any prefix-cache hit).
    remaining_tokens: usize,
    /// Scheduling priority class (higher admitted first unless deadline/aging overrides).
    priority: RequestPriority = .normal,
    /// Optional absolute deadline in nanoseconds (`0` = no explicit deadline).
    deadline_ns: i128 = 0,
    /// Enqueue timestamp in nanoseconds (used for FIFO tie-breaking and starvation aging).
    enqueued_ns: i128 = 0,
    /// Optional 64-bit domain SimHash signature from `fingerprintCombined`.
    domain_sig: u64 = 0,
    /// Optional 64-bit team hash from `hashTeamName`.
    team_hash: u64 = 0,
    /// True if this request already holds a GPU KV slot (in-flight chunked prefill).
    in_flight: bool = false,
    /// False to skip requests incompatible with the current step (e.g. different MoE mode).
    eligible: bool = true,
};

pub const PlannedAdmission = struct {
    /// Original index inside the caller's `waiting_prefills` slice.
    waiting_index: usize,
    /// Copied `PrefillRequest.request_id`.
    request_id: usize,
    /// Number of prefill tokens allocated to this request in the current mixed step.
    chunk_tokens: usize,
    /// True if `chunk_tokens == remaining_tokens` (request finishes prefill this step).
    completes_prefill: bool,
    /// Priority of the admitted request.
    priority: RequestPriority,
    /// True if promoted by an overdue/imminent deadline or starvation aging ceiling.
    deadline_or_starvation_boost: bool,
};

pub const MixedStepPlan = struct {
    /// Optimal prefill token chunk budget computed for the step (`0` => decode-only).
    prefill_chunk_tokens: usize = 0,
    /// Sum of `chunk_tokens` across `admissions[0..n_admissions]`.
    total_prefill_tokens: usize = 0,
    /// Number of valid entries in `admissions`.
    n_admissions: usize = 0,
    /// Priority- and deadline-ordered prefill admissions for this mixed step.
    admissions: [MAX_PLAN_ADMISSIONS]PlannedAdmission = undefined,
    /// Predicted decode latency (us) for `active_decode_slots`.
    est_decode_us: f64 = 0.0,
    /// Predicted prefill latency (us) for `total_prefill_tokens`.
    est_prefill_us: f64 = 0.0,
    /// Predicted total mixed-step latency (us) = `est_decode_us + est_prefill_us`.
    est_total_step_us: f64 = 0.0,
    /// Requested latency budget (us).
    latency_budget_us: f64 = 0.0,
    /// Remaining latency headroom (us) = `latency_budget_us - est_total_step_us`.
    headroom_us: f64 = 0.0,
    /// True when prefill was deferred to protect active decoders' TPOT budget.
    prefill_deferred: bool = false,
    /// True when an overdue/starved prefill forced a minimum chunk despite tight budget.
    starvation_override: bool = false,
    /// True when `est_total_step_us > latency_budget_us`.
    over_budget: bool = false,

    pub fn slice(self: *const MixedStepPlan) []const PlannedAdmission {
        return self.admissions[0..self.n_admissions];
    }
};

pub const CostPlannerConfig = struct {
    /// Online EMA smoothing factor in `(0, 1]` (default 0.20).
    ema_alpha: f64 = DEFAULT_COST_EMA_ALPHA,
    /// FIFO starvation aging ceiling in nanoseconds (default 250 ms).
    max_wait_ns: i128 = DEFAULT_MAX_WAIT_NS,
    /// Slack threshold below which an explicit deadline escalates priority (default 100 ms).
    deadline_boost_ns: i128 = DEFAULT_DEADLINE_BOOST_NS,
    /// Minimum chunk size considered for normal mixed-step prefill (default 32 tokens).
    min_prefill_chunk: usize = PREFILL_BUCKETS[0],
    /// Maximum chunk size allowed in a single mixed step (default 8192 tokens).
    max_prefill_chunk: usize = PREFILL_BUCKETS[PREFILL_BUCKET_COUNT - 1],
    /// Chunk alignment quantum (default 32 tokens; matches warp/tile granularity).
    chunk_quantum: usize = 32,
    /// Team co-scheduling bonus weight when active signatures/teams are supplied.
    team_bonus_weight: f32 = DEFAULT_TEAM_BONUS_WEIGHT,
    /// Allow absorbing a `< 64` token residual tail if the total step stays within budget.
    enable_tail_absorb: bool = true,
};

pub const CostPlannerStats = struct {
    boot_calibrated: bool,
    decode_buckets_measured: usize,
    prefill_buckets_measured: usize,
    total_decode_updates: u64,
    total_prefill_updates: u64,
    decode_us: [DECODE_BUCKET_COUNT]f64,
    prefill_us: [PREFILL_BUCKET_COUNT]f64,
};

fn interpolateUnmeasuredBuckets(
    comptime N: usize,
    buckets: *const [N]usize,
    priors: *const [N]f64,
    values: *[N]f64,
    measured: *const [N]bool,
) void {
    var any_measured = false;
    for (measured) |m| {
        if (m) {
            any_measured = true;
            break;
        }
    }
    if (!any_measured) return;

    for (0..N) |i| {
        if (measured[i]) continue;

        var left1: ?usize = null;
        var left2: ?usize = null;
        var j: usize = i;
        while (j > 0) {
            j -= 1;
            if (measured[j]) {
                if (left1 == null) {
                    left1 = j;
                } else {
                    left2 = j;
                    break;
                }
            }
        }

        var right1: ?usize = null;
        for (i + 1..N) |r| {
            if (measured[r]) {
                right1 = r;
                break;
            }
        }

        if (left1 != null and right1 != null) {
            const l = left1.?;
            const r = right1.?;
            const span: f64 = @floatFromInt(buckets[r] - buckets[l]);
            const off: f64 = @floatFromInt(buckets[i] - buckets[l]);
            const t = off / span;
            values[i] = @max(1.0, values[l] * (1.0 - t) + values[r] * t);
        } else if (left1 != null) {
            const l1 = left1.?;
            if (left2) |l2| {
                const dx: f64 = @floatFromInt(buckets[l1] - buckets[l2]);
                const slope = @max(0.0, (values[l1] - values[l2]) / dx);
                const ext: f64 = @floatFromInt(buckets[i] - buckets[l1]);
                values[i] = @max(1.0, values[l1] + slope * ext);
            } else {
                const scale = values[l1] / @max(1.0, priors[l1]);
                values[i] = @max(1.0, priors[i] * scale);
            }
        } else if (right1) |r1| {
            const scale = values[r1] / @max(1.0, priors[r1]);
            values[i] = @max(1.0, priors[i] * scale);
        }
    }
}

fn findBucketIndex(comptime N: usize, buckets: *const [N]usize, size: usize) ?usize {
    for (buckets, 0..) |b, i| {
        if (b == size) return i;
    }
    return null;
}

/// Hardware-agnostic boot-calibrated + online-EMA cost-planned mixed-step scheduler.
pub const CostPlannedScheduler = struct {
    /// Measured/interpolated decode step latency (us) for `DECODE_BUCKETS` {1,2,4,8,16,32,64}.
    decode_us: [DECODE_BUCKET_COUNT]f64 = DEFAULT_DECODE_US,
    /// Measured/interpolated prefill chunk latency (us) for `PREFILL_BUCKETS` {32..8192}.
    prefill_us: [PREFILL_BUCKET_COUNT]f64 = DEFAULT_PREFILL_US,
    decode_measured: [DECODE_BUCKET_COUNT]bool = [_]bool{false} ** DECODE_BUCKET_COUNT,
    prefill_measured: [PREFILL_BUCKET_COUNT]bool = [_]bool{false} ** PREFILL_BUCKET_COUNT,
    decode_samples: [DECODE_BUCKET_COUNT]u64 = [_]u64{0} ** DECODE_BUCKET_COUNT,
    prefill_samples: [PREFILL_BUCKET_COUNT]u64 = [_]u64{0} ** PREFILL_BUCKET_COUNT,
    total_decode_updates: u64 = 0,
    total_prefill_updates: u64 = 0,
    boot_calibrated: bool = false,
    cfg: CostPlannerConfig = .{},

    pub fn init(cfg: CostPlannerConfig) CostPlannedScheduler {
        var sanitized = cfg;
        if (!std.math.isFinite(sanitized.ema_alpha) or sanitized.ema_alpha <= 0.0) {
            sanitized.ema_alpha = DEFAULT_COST_EMA_ALPHA;
        } else if (sanitized.ema_alpha > 1.0) {
            sanitized.ema_alpha = 1.0;
        }
        if (sanitized.min_prefill_chunk == 0) sanitized.min_prefill_chunk = 1;
        if (sanitized.max_prefill_chunk < sanitized.min_prefill_chunk) {
            sanitized.max_prefill_chunk = sanitized.min_prefill_chunk;
        }
        if (sanitized.chunk_quantum == 0) sanitized.chunk_quantum = 1;
        return .{ .cfg = sanitized };
    }

    /// Populate tables from boot-time measured `(size, latency_us)` probe samples.
    /// Any bucket not explicitly probed is smoothly interpolated/extrapolated from
    /// the measured anchors so partial boot sweeps (e.g. 3 decode + 4 prefill probes)
    /// accurately characterize the full hardware latency curve.
    pub fn calibrateBoot(
        self: *CostPlannedScheduler,
        decode_probes: []const BucketSample,
        prefill_probes: []const BucketSample,
    ) void {
        if (decode_probes.len > 0) {
            self.decode_measured = [_]bool{false} ** DECODE_BUCKET_COUNT;
            self.decode_samples = [_]u64{0} ** DECODE_BUCKET_COUNT;
            var any_dec = false;
            for (decode_probes) |p| {
                if (p.size == 0 or !std.math.isFinite(p.latency_us) or p.latency_us <= 0.0) continue;
                if (findBucketIndex(DECODE_BUCKET_COUNT, &DECODE_BUCKETS, p.size)) |idx| {
                    self.decode_us[idx] = p.latency_us;
                    self.decode_measured[idx] = true;
                    self.decode_samples[idx] += 1;
                    any_dec = true;
                }
            }
            if (any_dec) {
                interpolateUnmeasuredBuckets(
                    DECODE_BUCKET_COUNT,
                    &DECODE_BUCKETS,
                    &DEFAULT_DECODE_US,
                    &self.decode_us,
                    &self.decode_measured,
                );
            }
            // Apply any non-power-of-2 boot probes as refinements after anchor interpolation
            for (decode_probes) |p| {
                if (p.size == 0 or !std.math.isFinite(p.latency_us) or p.latency_us <= 0.0) continue;
                if (findBucketIndex(DECODE_BUCKET_COUNT, &DECODE_BUCKETS, p.size) == null) {
                    self.recordDecodeStep(p.size, p.latency_us);
                }
            }
        }

        if (prefill_probes.len > 0) {
            self.prefill_measured = [_]bool{false} ** PREFILL_BUCKET_COUNT;
            self.prefill_samples = [_]u64{0} ** PREFILL_BUCKET_COUNT;
            var any_pre = false;
            for (prefill_probes) |p| {
                if (p.size == 0 or !std.math.isFinite(p.latency_us) or p.latency_us <= 0.0) continue;
                if (findBucketIndex(PREFILL_BUCKET_COUNT, &PREFILL_BUCKETS, p.size)) |idx| {
                    self.prefill_us[idx] = p.latency_us;
                    self.prefill_measured[idx] = true;
                    self.prefill_samples[idx] += 1;
                    any_pre = true;
                }
            }
            if (any_pre) {
                interpolateUnmeasuredBuckets(
                    PREFILL_BUCKET_COUNT,
                    &PREFILL_BUCKETS,
                    &DEFAULT_PREFILL_US,
                    &self.prefill_us,
                    &self.prefill_measured,
                );
            }
            for (prefill_probes) |p| {
                if (p.size == 0 or !std.math.isFinite(p.latency_us) or p.latency_us <= 0.0) continue;
                if (findBucketIndex(PREFILL_BUCKET_COUNT, &PREFILL_BUCKETS, p.size) == null) {
                    self.recordPrefillStep(p.size, p.latency_us);
                }
            }
        }

        if (decode_probes.len > 0 or prefill_probes.len > 0) {
            self.boot_calibrated = true;
        }
    }

    /// Execute a live boot-time self-calibration sweep across all canonical decode and
    /// prefill buckets using caller-supplied hardware benchmark callbacks.
    /// Callbacks returning `<= 0.0` (or NaN) indicate skipped buckets, which are then
    /// interpolated automatically from the measured anchors.
    pub fn runBootCalibration(
        self: *CostPlannedScheduler,
        ctx: anytype,
        comptime measureDecodeFn: fn (@TypeOf(ctx), usize) f64,
        comptime measurePrefillFn: fn (@TypeOf(ctx), usize) f64,
    ) void {
        var dec_buf: [DECODE_BUCKET_COUNT]BucketSample = undefined;
        var n_dec: usize = 0;
        for (DECODE_BUCKETS) |b| {
            const us = measureDecodeFn(ctx, b);
            if (std.math.isFinite(us) and us > 0.0) {
                dec_buf[n_dec] = .{ .size = b, .latency_us = us };
                n_dec += 1;
            }
        }

        var pre_buf: [PREFILL_BUCKET_COUNT]BucketSample = undefined;
        var n_pre: usize = 0;
        for (PREFILL_BUCKETS) |c| {
            const us = measurePrefillFn(ctx, c);
            if (std.math.isFinite(us) and us > 0.0) {
                pre_buf[n_pre] = .{ .size = c, .latency_us = us };
                n_pre += 1;
            }
        }

        self.calibrateBoot(dec_buf[0..n_dec], pre_buf[0..n_pre]);
    }

    /// Online EMA update for a measured GPU decode step of batch size `batch_size`.
    /// Snaps unmeasured exact buckets on first observation, rescales unmeasured priors
    /// on the very first observation when uncalibrated, and uses normalized-LMS EMA
    /// interpolation for non-power-of-2 batch sizes so `predictDecodeUs(B)` converges
    /// directly to observed hardware speed.
    pub fn recordDecodeStep(self: *CostPlannedScheduler, batch_size: usize, latency_us: f64) void {
        if (batch_size == 0 or !std.math.isFinite(latency_us) or latency_us <= 0.0) return;
        const alpha = self.cfg.ema_alpha;

        if (self.total_decode_updates == 0 and !self.boot_calibrated) {
            const prior_pred = @max(1.0, self.predictDecodeUs(batch_size));
            const scale = latency_us / prior_pred;
            for (0..DECODE_BUCKET_COUNT) |k| {
                if (!self.decode_measured[k]) {
                    self.decode_us[k] = @max(1.0, self.decode_us[k] * scale);
                }
            }
        }

        if (findBucketIndex(DECODE_BUCKET_COUNT, &DECODE_BUCKETS, batch_size)) |idx| {
            if (!self.decode_measured[idx]) {
                self.decode_us[idx] = latency_us;
                self.decode_measured[idx] = true;
                interpolateUnmeasuredBuckets(
                    DECODE_BUCKET_COUNT,
                    &DECODE_BUCKETS,
                    &DEFAULT_DECODE_US,
                    &self.decode_us,
                    &self.decode_measured,
                );
            } else {
                self.decode_us[idx] = @max(1.0, (1.0 - alpha) * self.decode_us[idx] + alpha * latency_us);
            }
            self.decode_samples[idx] += 1;
            self.total_decode_updates += 1;
            return;
        }

        if (batch_size > DECODE_BUCKETS[DECODE_BUCKET_COUNT - 1]) {
            const top = DECODE_BUCKET_COUNT - 1;
            const pred_b = @max(1.0, self.predictDecodeUs(batch_size));
            const ratio = std.math.clamp(self.decode_us[top] / pred_b, 0.25, 1.0);
            const implied_top = @max(1.0, latency_us * ratio);
            self.decode_us[top] = @max(1.0, (1.0 - alpha) * self.decode_us[top] + alpha * implied_top);
            self.decode_samples[top] += 1;
            self.total_decode_updates += 1;
            return;
        }

        // Interior non-power-of-2 batch size: normalized-LMS update across bounding buckets
        var lo: usize = 0;
        while (lo + 1 < DECODE_BUCKET_COUNT and DECODE_BUCKETS[lo + 1] < batch_size) : (lo += 1) {}
        const hi = lo + 1;
        const span: f64 = @floatFromInt(DECODE_BUCKETS[hi] - DECODE_BUCKETS[lo]);
        const t: f64 = @as(f64, @floatFromInt(batch_size - DECODE_BUCKETS[lo])) / span;
        const w0 = 1.0 - t;
        const w1 = t;
        const pred = w0 * self.decode_us[lo] + w1 * self.decode_us[hi];
        const err = latency_us - pred;
        const denom = w0 * w0 + w1 * w1;
        self.decode_us[lo] = @max(1.0, self.decode_us[lo] + alpha * (w0 / denom) * err);
        self.decode_us[hi] = @max(1.0, self.decode_us[hi] + alpha * (w1 / denom) * err);
        self.decode_samples[if (t < 0.5) lo else hi] += 1;
        self.total_decode_updates += 1;
    }

    /// Online EMA update for a measured GPU prefill chunk of `chunk_tokens` tokens.
    pub fn recordPrefillStep(self: *CostPlannedScheduler, chunk_tokens: usize, latency_us: f64) void {
        if (chunk_tokens == 0 or !std.math.isFinite(latency_us) or latency_us <= 0.0) return;
        const alpha = self.cfg.ema_alpha;

        if (self.total_prefill_updates == 0 and !self.boot_calibrated) {
            const prior_pred = @max(1.0, self.predictPrefillUs(chunk_tokens));
            const scale = latency_us / prior_pred;
            for (0..PREFILL_BUCKET_COUNT) |k| {
                if (!self.prefill_measured[k]) {
                    self.prefill_us[k] = @max(1.0, self.prefill_us[k] * scale);
                }
            }
        }

        if (findBucketIndex(PREFILL_BUCKET_COUNT, &PREFILL_BUCKETS, chunk_tokens)) |idx| {
            if (!self.prefill_measured[idx]) {
                self.prefill_us[idx] = latency_us;
                self.prefill_measured[idx] = true;
                interpolateUnmeasuredBuckets(
                    PREFILL_BUCKET_COUNT,
                    &PREFILL_BUCKETS,
                    &DEFAULT_PREFILL_US,
                    &self.prefill_us,
                    &self.prefill_measured,
                );
            } else {
                self.prefill_us[idx] = @max(1.0, (1.0 - alpha) * self.prefill_us[idx] + alpha * latency_us);
            }
            self.prefill_samples[idx] += 1;
            self.total_prefill_updates += 1;
            return;
        }

        if (chunk_tokens < PREFILL_BUCKETS[0]) {
            const pred_sub = @max(1.0, self.predictPrefillUs(chunk_tokens));
            const ratio = std.math.clamp(self.prefill_us[0] / pred_sub, 1.0, 4.0);
            const implied_min = @max(1.0, latency_us * ratio);
            self.prefill_us[0] = @max(1.0, (1.0 - alpha) * self.prefill_us[0] + alpha * implied_min);
            self.prefill_samples[0] += 1;
            self.total_prefill_updates += 1;
            return;
        }

        if (chunk_tokens > PREFILL_BUCKETS[PREFILL_BUCKET_COUNT - 1]) {
            const top = PREFILL_BUCKET_COUNT - 1;
            const pred_big = @max(1.0, self.predictPrefillUs(chunk_tokens));
            const ratio = std.math.clamp(self.prefill_us[top] / pred_big, 0.1, 1.0);
            const implied_top = @max(1.0, latency_us * ratio);
            self.prefill_us[top] = @max(1.0, (1.0 - alpha) * self.prefill_us[top] + alpha * implied_top);
            self.prefill_samples[top] += 1;
            self.total_prefill_updates += 1;
            return;
        }

        var lo: usize = 0;
        while (lo + 1 < PREFILL_BUCKET_COUNT and PREFILL_BUCKETS[lo + 1] < chunk_tokens) : (lo += 1) {}
        const hi = lo + 1;
        const span: f64 = @floatFromInt(PREFILL_BUCKETS[hi] - PREFILL_BUCKETS[lo]);
        const t: f64 = @as(f64, @floatFromInt(chunk_tokens - PREFILL_BUCKETS[lo])) / span;
        const w0 = 1.0 - t;
        const w1 = t;
        const pred = w0 * self.prefill_us[lo] + w1 * self.prefill_us[hi];
        const err = latency_us - pred;
        const denom = w0 * w0 + w1 * w1;
        self.prefill_us[lo] = @max(1.0, self.prefill_us[lo] + alpha * (w0 / denom) * err);
        self.prefill_us[hi] = @max(1.0, self.prefill_us[hi] + alpha * (w1 / denom) * err);
        self.prefill_samples[if (t < 0.5) lo else hi] += 1;
        self.total_prefill_updates += 1;
    }

    /// Predict GPU decode step latency (us) for `batch_size` active decode slots.
    pub fn predictDecodeUs(self: *const CostPlannedScheduler, batch_size: usize) f64 {
        if (batch_size == 0) return 0.0;
        if (batch_size <= DECODE_BUCKETS[0]) return self.decode_us[0];
        const last = DECODE_BUCKET_COUNT - 1;
        if (batch_size >= DECODE_BUCKETS[last]) {
            if (batch_size == DECODE_BUCKETS[last]) return self.decode_us[last];
            const dx: f64 = @floatFromInt(DECODE_BUCKETS[last] - DECODE_BUCKETS[last - 1]);
            const slope = @max(0.0, (self.decode_us[last] - self.decode_us[last - 1]) / dx);
            const ext: f64 = @floatFromInt(batch_size - DECODE_BUCKETS[last]);
            return self.decode_us[last] + slope * ext;
        }
        var lo: usize = 0;
        while (lo + 1 < DECODE_BUCKET_COUNT and DECODE_BUCKETS[lo + 1] < batch_size) : (lo += 1) {}
        if (DECODE_BUCKETS[lo] == batch_size) return self.decode_us[lo];
        if (DECODE_BUCKETS[lo + 1] == batch_size) return self.decode_us[lo + 1];
        const span: f64 = @floatFromInt(DECODE_BUCKETS[lo + 1] - DECODE_BUCKETS[lo]);
        const t: f64 = @as(f64, @floatFromInt(batch_size - DECODE_BUCKETS[lo])) / span;
        return self.decode_us[lo] * (1.0 - t) + self.decode_us[lo + 1] * t;
    }

    /// Predict GPU prefill step latency (us) for `chunk_tokens` prompt tokens.
    pub fn predictPrefillUs(self: *const CostPlannedScheduler, chunk_tokens: usize) f64 {
        if (chunk_tokens == 0) return 0.0;
        if (chunk_tokens < PREFILL_BUCKETS[0]) {
            const dx0: f64 = @floatFromInt(PREFILL_BUCKETS[1] - PREFILL_BUCKETS[0]);
            const slope0 = @max(0.0, (self.prefill_us[1] - self.prefill_us[0]) / dx0);
            const c0: f64 = @floatFromInt(PREFILL_BUCKETS[0]);
            const base_overhead = std.math.clamp(
                self.prefill_us[0] - slope0 * c0,
                0.25 * self.prefill_us[0],
                self.prefill_us[0],
            );
            const frac = @as(f64, @floatFromInt(chunk_tokens)) / c0;
            return base_overhead + (self.prefill_us[0] - base_overhead) * frac;
        }
        const last = PREFILL_BUCKET_COUNT - 1;
        if (chunk_tokens >= PREFILL_BUCKETS[last]) {
            if (chunk_tokens == PREFILL_BUCKETS[last]) return self.prefill_us[last];
            const dx: f64 = @floatFromInt(PREFILL_BUCKETS[last] - PREFILL_BUCKETS[last - 1]);
            const slope = @max(0.0, (self.prefill_us[last] - self.prefill_us[last - 1]) / dx);
            const ext: f64 = @floatFromInt(chunk_tokens - PREFILL_BUCKETS[last]);
            return self.prefill_us[last] + slope * ext;
        }
        var lo: usize = 0;
        while (lo + 1 < PREFILL_BUCKET_COUNT and PREFILL_BUCKETS[lo + 1] < chunk_tokens) : (lo += 1) {}
        if (PREFILL_BUCKETS[lo] == chunk_tokens) return self.prefill_us[lo];
        if (PREFILL_BUCKETS[lo + 1] == chunk_tokens) return self.prefill_us[lo + 1];
        const span: f64 = @floatFromInt(PREFILL_BUCKETS[lo + 1] - PREFILL_BUCKETS[lo]);
        const t: f64 = @as(f64, @floatFromInt(chunk_tokens - PREFILL_BUCKETS[lo])) / span;
        return self.prefill_us[lo] * (1.0 - t) + self.prefill_us[lo + 1] * t;
    }

    /// Choose the largest aligned prefill chunk size in `[min_prefill_chunk, max_prefill_chunk]`
    /// whose predicted latency fits inside `prefill_budget_us` (`0` if even `min_prefill_chunk`
    /// does not fit).
    pub fn optimalPrefillChunk(self: *const CostPlannedScheduler, prefill_budget_us: f64) usize {
        if (!std.math.isFinite(prefill_budget_us) or prefill_budget_us <= 0.0) return 0;
        const min_c = self.cfg.min_prefill_chunk;
        const max_c = self.cfg.max_prefill_chunk;
        if (self.predictPrefillUs(min_c) > prefill_budget_us) return 0;
        if (self.predictPrefillUs(max_c) <= prefill_budget_us) return max_c;

        var lo: usize = min_c;
        var hi: usize = max_c;
        while (lo < hi) {
            const mid = lo + (hi - lo + 1) / 2;
            if (self.predictPrefillUs(mid) <= prefill_budget_us) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        const q = self.cfg.chunk_quantum;
        if (q > 1 and lo > min_c) {
            const snapped = (lo / q) * q;
            if (snapped >= min_c) return snapped;
        }
        return lo;
    }

    /// Plan a mixed decode + chunked-prefill step strictly within `latency_budget_us`.
    /// Chooses the optimal prefill chunk size from hardware-measured latencies and packs
    /// `waiting_prefills` in deadline-, starvation-, and priority-ordered sequence so
    /// interactive TTFT and active-decoder TPOT stay within budget on any GPU.
    pub fn planMixedStep(
        self: *const CostPlannedScheduler,
        active_decode_slots: usize,
        waiting_prefills: []const PrefillRequest,
        latency_budget_us: f64,
    ) MixedStepPlan {
        // Detect whether caller supplied real Unix-epoch ns timestamps (>= 1e18) or synthetic
        // relative test timestamps so 3-arg calls behave identically in production & unit tests.
        const unix_epoch_ns_floor: i128 = 1_000_000_000_000_000_000;
        var has_any_ts = false;
        var has_wall_ts = false;
        var max_enq_ns: i128 = 0;
        for (waiting_prefills) |req| {
            if (req.enqueued_ns > 0) {
                has_any_ts = true;
                if (req.enqueued_ns >= unix_epoch_ns_floor) has_wall_ts = true;
                if (req.enqueued_ns > max_enq_ns) max_enq_ns = req.enqueued_ns;
            }
            if (req.deadline_ns > 0) {
                has_any_ts = true;
                if (req.deadline_ns >= unix_epoch_ns_floor) has_wall_ts = true;
            }
        }
        const effective_now_ns: i128 = if (!has_any_ts or has_wall_ts)
            std.time.nanoTimestamp()
        else
            max_enq_ns;

        return self.planMixedStepAt(
            active_decode_slots,
            waiting_prefills,
            latency_budget_us,
            effective_now_ns,
            &.{},
            &.{},
            0,
        );
    }

    /// Deterministic & affinity-aware variant of `planMixedStep` with explicit `now_ns`,
    /// active batch domain/team signatures (for MoE expert sharing tie-breaking), and
    /// optional `max_new_slots` (`0` = unlimited up to `MAX_PLAN_ADMISSIONS`).
    pub fn planMixedStepAt(
        self: *const CostPlannedScheduler,
        active_decode_slots: usize,
        waiting_prefills: []const PrefillRequest,
        latency_budget_us: f64,
        now_ns: i128,
        active_sigs: []const u64,
        active_teams: []const u64,
        max_new_slots: usize,
    ) MixedStepPlan {
        const eff_budget_us: f64 = if (std.math.isFinite(latency_budget_us) and latency_budget_us > 0.0)
            latency_budget_us
        else
            0.0;
        const est_decode_us = if (active_decode_slots > 0) self.predictDecodeUs(active_decode_slots) else 0.0;

        var plan = MixedStepPlan{
            .est_decode_us = est_decode_us,
            .est_total_step_us = est_decode_us,
            .latency_budget_us = eff_budget_us,
            .headroom_us = eff_budget_us - est_decode_us,
            .over_budget = (est_decode_us > eff_budget_us + 1e-6),
        };

        if (waiting_prefills.len == 0) return plan;

        const ScoredCand = struct {
            waiting_index: usize,
            overdue: bool,
            starved: bool,
            imminent: bool,
            has_deadline: bool,
            deadline_ns: i128,
            enqueued_ns: i128,
            priority: u8,
            in_flight: bool,
            affinity_bits: f32,
            remaining_tokens: usize,
            request_id: usize,
        };

        var cands: [256]ScoredCand = undefined;
        var n_cands: usize = 0;
        const inv_active: f32 = if (active_sigs.len > 0) 1.0 / @as(f32, @floatFromInt(active_sigs.len)) else 0.0;
        const use_affinity = (active_sigs.len > 0);
        const use_teams = (active_teams.len > 0 and self.cfg.team_bonus_weight > 0.0);

        const max_scan = @min(waiting_prefills.len, cands.len);
        for (waiting_prefills[0..max_scan], 0..) |req, idx| {
            if (!req.eligible or req.remaining_tokens == 0) continue;
            const wait_ns: i128 = if (req.enqueued_ns > 0 and now_ns > req.enqueued_ns) now_ns - req.enqueued_ns else 0;
            const starved = (req.enqueued_ns > 0 and self.cfg.max_wait_ns > 0 and wait_ns >= self.cfg.max_wait_ns);
            const has_dl = (req.deadline_ns > 0);
            const overdue = (has_dl and req.deadline_ns <= now_ns);
            const imminent = (has_dl and !overdue and (req.deadline_ns - now_ns) <= self.cfg.deadline_boost_ns);

            var aff: f32 = 0.0;
            if (use_affinity and req.domain_sig != 0) {
                aff = @as(f32, @floatFromInt(batchAffinityScore(active_sigs, req.domain_sig))) * inv_active;
            }
            if (use_teams and req.team_hash != 0) {
                aff += teamBonusBits(active_teams, req.team_hash, self.cfg.team_bonus_weight);
            }

            cands[n_cands] = .{
                .waiting_index = idx,
                .overdue = overdue,
                .starved = starved,
                .imminent = imminent,
                .has_deadline = has_dl,
                .deadline_ns = req.deadline_ns,
                .enqueued_ns = req.enqueued_ns,
                .priority = @intFromEnum(req.priority),
                .in_flight = req.in_flight,
                .affinity_bits = aff,
                .remaining_tokens = req.remaining_tokens,
                .request_id = req.request_id,
            };
            n_cands += 1;
        }
        if (n_cands == 0) return plan;

        // Deterministic insertion sort by:
        //   1. Overdue deadline (EDF: smallest deadline_ns first)
        //   2. Starvation-aged >= max_wait_ns (FIFO: oldest enqueued_ns first)
        //   3. Imminent deadline within deadline_boost_ns (EDF: smallest deadline_ns first)
        //   4. Priority descending (realtime > interactive > normal > background)
        //   5. In-flight chunked prefills ahead of cold admissions at equal priority
        //   6. Explicit deadline (EDF) ahead of no-deadline at equal priority
        //   7. Domain + team MoE affinity descending (when active batch signatures supplied)
        //   8. Enqueue timestamp ascending (FIFO) then original slice index
        const isBefore = struct {
            fn call(a: ScoredCand, b: ScoredCand) bool {
                if (a.overdue != b.overdue) return a.overdue;
                if (a.overdue and b.overdue and a.deadline_ns != b.deadline_ns) return a.deadline_ns < b.deadline_ns;

                if (a.starved != b.starved) return a.starved;
                if (a.starved and b.starved and a.enqueued_ns != b.enqueued_ns) return a.enqueued_ns < b.enqueued_ns;

                if (a.imminent != b.imminent) return a.imminent;
                if (a.imminent and b.imminent and a.deadline_ns != b.deadline_ns) return a.deadline_ns < b.deadline_ns;

                if (a.priority != b.priority) return a.priority > b.priority;
                if (a.in_flight != b.in_flight) return a.in_flight;

                if (a.has_deadline != b.has_deadline) return a.has_deadline;
                if (a.has_deadline and b.has_deadline and a.deadline_ns != b.deadline_ns) return a.deadline_ns < b.deadline_ns;

                if (@abs(a.affinity_bits - b.affinity_bits) > 1e-4) return a.affinity_bits > b.affinity_bits;
                if (a.enqueued_ns != b.enqueued_ns) return a.enqueued_ns < b.enqueued_ns;
                return a.waiting_index < b.waiting_index;
            }
        }.call;

        for (1..n_cands) |i| {
            const key = cands[i];
            var j = i;
            while (j > 0 and isBefore(key, cands[j - 1])) : (j -= 1) {
                cands[j] = cands[j - 1];
            }
            cands[j] = key;
        }

        const prefill_headroom_us = eff_budget_us - est_decode_us;
        var chunk_budget = self.optimalPrefillChunk(prefill_headroom_us);

        // Allow a short prompt (< min_prefill_chunk) to fit if its predicted latency fits headroom
        if (chunk_budget == 0 and prefill_headroom_us > 0.0) {
            const top_rem = cands[0].remaining_tokens;
            if (top_rem < self.cfg.min_prefill_chunk and self.predictPrefillUs(top_rem) <= prefill_headroom_us) {
                chunk_budget = top_rem;
            }
        }

        if (chunk_budget == 0) {
            if (active_decode_slots == 0) {
                // Idle GPU: always guarantee minimum forward progress even under ultra-tight budget
                chunk_budget = @min(cands[0].remaining_tokens, self.cfg.min_prefill_chunk);
            } else if (cands[0].overdue or cands[0].starved) {
                // Starvation / overdue deadline rescue: admit minimum progress chunk to guarantee liveness
                chunk_budget = @min(cands[0].remaining_tokens, self.cfg.min_prefill_chunk);
                plan.starvation_override = true;
            } else {
                // Active decoders already consume the step budget -> defer prefill to protect TPOT!
                plan.prefill_deferred = true;
                return plan;
            }
        }

        var assigned_tokens: usize = 0;
        var new_slots_used: usize = 0;

        for (cands[0..n_cands]) |cand| {
            if (plan.n_admissions >= MAX_PLAN_ADMISSIONS) break;
            if (!cand.in_flight and max_new_slots > 0 and new_slots_used >= max_new_slots) continue;

            const rem_budget: usize = if (assigned_tokens < chunk_budget) chunk_budget - assigned_tokens else 0;
            if (rem_budget == 0) break;

            var take = @min(cand.remaining_tokens, rem_budget);
            // Tail absorption: if fewer than 64 tokens would remain AND absorbing them still stays
            // strictly inside `latency_budget_us`, finish this request in the same step!
            if (self.cfg.enable_tail_absorb and cand.remaining_tokens > take and
                (cand.remaining_tokens - take) < COST_TAIL_ABSORB_THRESHOLD)
            {
                const absorbed_total = assigned_tokens + cand.remaining_tokens;
                if (absorbed_total <= self.cfg.max_prefill_chunk and
                    est_decode_us + self.predictPrefillUs(absorbed_total) <= eff_budget_us)
                {
                    take = cand.remaining_tokens;
                }
            }
            if (take == 0) continue;

            plan.admissions[plan.n_admissions] = .{
                .waiting_index = cand.waiting_index,
                .request_id = cand.request_id,
                .chunk_tokens = take,
                .completes_prefill = (take == cand.remaining_tokens),
                .priority = @enumFromInt(cand.priority),
                .deadline_or_starvation_boost = (cand.overdue or cand.starved or cand.imminent),
            };
            plan.n_admissions += 1;
            assigned_tokens += take;
            if (!cand.in_flight) new_slots_used += 1;

            // Under starvation override, only force minimum progress for the single starving request
            if (plan.starvation_override) break;
        }

        plan.prefill_chunk_tokens = @max(chunk_budget, assigned_tokens);
        plan.total_prefill_tokens = assigned_tokens;
        plan.est_prefill_us = if (assigned_tokens > 0) self.predictPrefillUs(assigned_tokens) else 0.0;
        plan.est_total_step_us = est_decode_us + plan.est_prefill_us;
        plan.headroom_us = eff_budget_us - plan.est_total_step_us;
        plan.over_budget = (plan.est_total_step_us > eff_budget_us + 1e-6);
        return plan;
    }

    /// Snapshot current latency tables and update counters for `/health` telemetry.
    pub fn snapshotStats(self: *const CostPlannedScheduler) CostPlannerStats {
        var dec_cnt: usize = 0;
        for (self.decode_measured) |m| {
            if (m) dec_cnt += 1;
        }
        var pre_cnt: usize = 0;
        for (self.prefill_measured) |m| {
            if (m) pre_cnt += 1;
        }
        return .{
            .boot_calibrated = self.boot_calibrated,
            .decode_buckets_measured = dec_cnt,
            .prefill_buckets_measured = pre_cnt,
            .total_decode_updates = self.total_decode_updates,
            .total_prefill_updates = self.total_prefill_updates,
            .decode_us = self.decode_us,
            .prefill_us = self.prefill_us,
        };
    }
};

// =============================================================================
// Unit Tests: Domain Clustering, Starvation-Free Override, Fast Paths & Latency
// =============================================================================

test "domain classification and intra-domain clustering accuracy across 5 domains" {
    const code_a =
        \\pub fn solve_moe_tile(const ptr: [*]const u8, rows: usize) usize {
        \\    var acc: usize = 0;
        \\    for (0..rows) |r| { if (ptr[r] != 0) acc += r; }
        \\    return acc;
        \\}
    ;
    const code_b =
        \\def compute_matmul_tile(x_ptr, w_ptr, rows: int) -> int:
        \\    acc = 0
        \\    for r in range(rows):
        \\        if x_ptr[r] != 0: acc += r
        \\    return acc
    ;
    const json_a =
        \\{"type": "function", "function": {"name": "search_docs", "description": "Query index",
        \\"parameters": {"type": "object", "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}}, "required": ["query"]}}}
    ;
    const json_b =
        \\{"type": "function", "function": {"name": "run_sql", "description": "Execute SQL",
        \\"parameters": {"type": "object", "properties": {"sql": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["sql"]}}}
    ;
    const cjk_a = "请解释混合专家模型在低比特量化下的内存带宽瓶颈，以及如何优化张量核心利用率。";
    const cjk_b = "大规模稀疏专家网络在推理阶段需要平衡批处理吞吐量与单请求延迟，减少显存带宽消耗。";
    const latex_a =
        \\Evaluate the integral \int_0^{\infty} \frac{\sin(x)}{x} dx = \frac{\pi}{2} using
        \\\sum_{n=1}^{\infty} \frac{1}{n^2} = \frac{\pi^2}{6} and \alpha_{k} = \sqrt{k}.
    ;
    const latex_b =
        \\Prove that \sum_{k=0}^{n} \binom{n}{k} \alpha^{k} \beta^{n-k} = (\alpha + \beta)^n
        \\and compute \lim_{x \to 0} \frac{\ln(1+x)}{x} = \int_0^1 t^{0} dt.
    ;
    const prose_a =
        \\Yesterday afternoon we walked along the quiet harbor watching the ferries arrive
        \\before stopping at a small bakery near the station for warm bread and coffee.
    ;
    const prose_b =
        \\The mountain trail wound gently through tall pine trees while hikers paused beside
        \\the clear stream to rest and admire the bright autumn leaves overhead.
    ;

    // 1. Exact domain classification on all 5 domains
    try std.testing.expectEqual(DomainKind.code, classifyDomain(code_a));
    try std.testing.expectEqual(DomainKind.code, classifyDomain(code_b));
    try std.testing.expectEqual(DomainKind.json_tool, classifyDomain(json_a));
    try std.testing.expectEqual(DomainKind.json_tool, classifyDomain(json_b));
    try std.testing.expectEqual(DomainKind.cjk, classifyDomain(cjk_a));
    try std.testing.expectEqual(DomainKind.cjk, classifyDomain(cjk_b));
    try std.testing.expectEqual(DomainKind.latex_math, classifyDomain(latex_a));
    try std.testing.expectEqual(DomainKind.latex_math, classifyDomain(latex_b));
    try std.testing.expectEqual(DomainKind.prose, classifyDomain(prose_a));
    try std.testing.expectEqual(DomainKind.prose, classifyDomain(prose_b));

    // 2. Intra-domain overlap strictly dominates cross-domain overlap for every single domain!
    const sigs_a = [5]u64{
        fingerprintText(prose_a),
        fingerprintText(code_a),
        fingerprintText(json_a),
        fingerprintText(cjk_a),
        fingerprintText(latex_a),
    };
    const sigs_b = [5]u64{
        fingerprintText(prose_b),
        fingerprintText(code_b),
        fingerprintText(json_b),
        fingerprintText(cjk_b),
        fingerprintText(latex_b),
    };

    for (0..5) |d| {
        const same_ov = hammingOverlap(sigs_a[d], sigs_b[d]);
        try std.testing.expect(same_ov >= 46); // strong positive clustering (>= 72% bit agreement)
        for (0..5) |other| {
            if (other == d) continue;
            const cross_ov = hammingOverlap(sigs_a[d], sigs_b[other]);
            try std.testing.expect(same_ov > cross_ov + 6);
        }
    }

    // 3. Token-ID SimHash clustering (zero text required!)
    const code_toks_1 = [_]i32{ 120, 44, 901, 18, 44, 902, 512, 18, 33, 901, 120, 44, 512, 77, 18, 902 };
    const code_toks_2 = [_]i32{ 120, 44, 901, 18, 44, 902, 512, 18, 33, 901, 120, 44, 512, 88, 18, 902 };
    const cjk_toks_1 = [_]i32{ 140112, 145201, 138900, 150004, 141222, 149001, 140112, 145201, 155100, 142333, 148001, 140112 };
    const st1 = fingerprintTokens(&code_toks_1);
    const st2 = fingerprintTokens(&code_toks_2);
    const sc1 = fingerprintTokens(&cjk_toks_1);
    try std.testing.expect(hammingOverlap(st1, st2) > hammingOverlap(st1, sc1) + 10);
}

test "affinity admission selects matching domain when within max_wait_ns" {
    const sig_code_active1 = fingerprintText("pub fn foo(x: i32) i32 { return x + 1; }");
    const sig_code_active2 = fingerprintText("const bar = struct { pub fn run(self: *Self) void { return; } };");
    const active_sigs = [_]u64{ sig_code_active1, sig_code_active2 };

    const sig_cjk = fingerprintText("请总结一下这篇文章的主要观点和核心技术路线。");
    const sig_json = fingerprintText("{\"type\":\"function\",\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}");
    const sig_code_wait = fingerprintText("fn compute_sum(items: []const f32) f32 { var s: f32 = 0; for (items) |v| { s += v; } return s; }");

    const now_ns: i128 = 1_000_000_000; // 1.0 s
    const waiting = [_]WaitingCandidate{
        .{ .sig = sig_cjk, .enqueued_ns = now_ns - 80 * std.time.ns_per_ms },
        .{ .sig = sig_json, .enqueued_ns = now_ns - 60 * std.time.ns_per_ms },
        .{ .sig = sig_code_wait, .enqueued_ns = now_ns - 10 * std.time.ns_per_ms },
    };

    const res = selectBestWaitingDetailed(&active_sigs, &waiting, now_ns, DEFAULT_MAX_WAIT_NS).?;
    try std.testing.expectEqual(@as(usize, 2), res.index); // picks code_wait ahead of older cjk/json!
    try std.testing.expect(!res.starvation_override);
    try std.testing.expect(res.mean_overlap_bits >= 44.0);
}

test "starvation-free FIFO deadline strictly overrides domain affinity at >= max_wait_ns" {
    const sig_code = fingerprintText("pub fn kernel(x: []f32) void { for (x) |*v| { v.* = v.* * 2.0; } }");
    const sig_cjk = fingerprintText("请帮我把这段中文技术文档翻译成更简洁的表述方式。");
    const sig_latex = fingerprintText("\\int_0^1 \\frac{\\alpha x^2}{1+x^2} dx = \\sum_{k=0}^{\\infty} \\beta_k");
    const active_sigs = [_]u64{ sig_code, sig_code, sig_code };

    const now_ns: i128 = 5_000_000_000;

    // At 249 ms: CJK has NOT expired yet -> affinity still prefers code (index 2)
    {
        const waiting = [_]WaitingCandidate{
            .{ .sig = sig_cjk, .enqueued_ns = now_ns - 249 * std.time.ns_per_ms },
            .{ .sig = sig_latex, .enqueued_ns = now_ns - 200 * std.time.ns_per_ms },
            .{ .sig = sig_code, .enqueued_ns = now_ns - 5 * std.time.ns_per_ms },
        };
        const res = selectBestWaitingDetailed(&active_sigs, &waiting, now_ns, DEFAULT_MAX_WAIT_NS).?;
        try std.testing.expectEqual(@as(usize, 2), res.index);
        try std.testing.expect(!res.starvation_override);
    }

    // At 250 ms: CJK hits exact deadline -> MUST immediately override code affinity!
    {
        const waiting = [_]WaitingCandidate{
            .{ .sig = sig_cjk, .enqueued_ns = now_ns - 250 * std.time.ns_per_ms },
            .{ .sig = sig_latex, .enqueued_ns = now_ns - 200 * std.time.ns_per_ms },
            .{ .sig = sig_code, .enqueued_ns = now_ns - 5 * std.time.ns_per_ms },
        };
        const res = selectBestWaitingDetailed(&active_sigs, &waiting, now_ns, DEFAULT_MAX_WAIT_NS).?;
        try std.testing.expectEqual(@as(usize, 0), res.index);
        try std.testing.expect(res.starvation_override);
    }

    // Two expired requests: MUST pick the OLDEST expired request (index 1 at 310 ms > index 0 at 260 ms)!
    {
        const waiting = [_]WaitingCandidate{
            .{ .sig = sig_cjk, .enqueued_ns = now_ns - 260 * std.time.ns_per_ms },
            .{ .sig = sig_latex, .enqueued_ns = now_ns - 310 * std.time.ns_per_ms },
            .{ .sig = sig_code, .enqueued_ns = now_ns - 1 * std.time.ns_per_ms },
        };
        const res = selectBestWaitingDetailed(&active_sigs, &waiting, now_ns, DEFAULT_MAX_WAIT_NS).?;
        try std.testing.expectEqual(@as(usize, 1), res.index);
        try std.testing.expect(res.starvation_override);
    }
}

test "empty, single-item, ineligible, empty-active, and batch admission fast paths" {
    const sig_a = fingerprintText("pub fn a() void { return; }");
    const sig_b = fingerprintText("{\"type\":\"object\",\"properties\":{\"id\":{\"type\":\"string\"}}}");
    const active = [_]u64{sig_a};
    const now_ns: i128 = 10_000_000_000;

    // 1. Empty waiting queue
    try std.testing.expectEqual(@as(?usize, null), selectBestWaitingIndex(&active, &.{}, now_ns, DEFAULT_MAX_WAIT_NS));

    // 2. Single eligible item fast path
    const one_ok = [_]WaitingCandidate{.{ .sig = sig_b, .enqueued_ns = now_ns - 10 }};
    try std.testing.expectEqual(@as(?usize, 0), selectBestWaitingIndex(&active, &one_ok, now_ns, DEFAULT_MAX_WAIT_NS));

    // 3. Single ineligible item -> null
    const one_no = [_]WaitingCandidate{.{ .sig = sig_b, .enqueued_ns = now_ns - 10, .eligible = false }};
    try std.testing.expectEqual(@as(?usize, null), selectBestWaitingIndex(&active, &one_no, now_ns, DEFAULT_MAX_WAIT_NS));

    // 4. Empty active batch -> strict oldest FIFO regardless of signature
    const fifo_q = [_]WaitingCandidate{
        .{ .sig = sig_a, .enqueued_ns = now_ns - 50 },
        .{ .sig = sig_b, .enqueued_ns = now_ns - 120 },
        .{ .sig = sig_a, .enqueued_ns = now_ns - 90, .eligible = false },
    };
    try std.testing.expectEqual(@as(?usize, 1), selectBestWaitingIndex(&.{}, &fifo_q, now_ns, DEFAULT_MAX_WAIT_NS));

    // 5. Clock skew safety (enqueued_ns > now_ns must never underflow or trigger false override)
    const skew_q = [_]WaitingCandidate{
        .{ .sig = sig_b, .enqueued_ns = now_ns + 500_000_000 },
        .{ .sig = sig_a, .enqueued_ns = now_ns - 1_000_000 },
    };
    const skew_res = selectBestWaitingDetailed(&active, &skew_q, now_ns, DEFAULT_MAX_WAIT_NS).?;
    try std.testing.expectEqual(@as(usize, 1), skew_res.index);
    try std.testing.expect(!skew_res.starvation_override);

    // 6. Iterative multi-slot batch admission clusters same-domain items first
    const sig_code = fingerprintText("const x = 1; pub fn add(a: i32, b: i32) i32 { return a + b; }");
    const sig_cjk = fingerprintText("深度神经网络推理引擎在批处理场景下如何调度请求以提升吞吐量。");
    const batch_q = [_]WaitingCandidate{
        .{ .sig = sig_cjk, .enqueued_ns = now_ns - 40 * std.time.ns_per_ms },
        .{ .sig = sig_code, .enqueued_ns = now_ns - 30 * std.time.ns_per_ms },
        .{ .sig = sig_cjk, .enqueued_ns = now_ns - 20 * std.time.ns_per_ms },
        .{ .sig = sig_code, .enqueued_ns = now_ns - 10 * std.time.ns_per_ms },
    };
    var picked: [2]usize = undefined;
    const n_picked = selectBatchAdmissions(&active, &batch_q, now_ns, DEFAULT_MAX_WAIT_NS, &picked);
    try std.testing.expectEqual(@as(usize, 2), n_picked);
    try std.testing.expectEqual(@as(usize, 1), picked[0]);
    try std.testing.expectEqual(@as(usize, 3), picked[1]);
}

test "latency check: fingerprinting and B=32 admission stay well under budget" {
    // Long 4,096-token prompt & 4 KiB text prompt to verify O(1) bounded sampling!
    var long_toks: [4096]i32 = undefined;
    for (0..4096) |i| long_toks[i] = @intCast((i * 131 + 17) % 120000);

    const base_code = "pub fn compute(x: []const f32, y: []f32) void { for (x, 0..) |v, i| { y[i] = v * 2.0 + 1.0; } }\n";
    var long_text: [4096]u8 = undefined;
    for (0..4096) |i| long_text[i] = base_code[i % base_code.len];

    var active_sigs: [32]u64 = undefined;
    for (0..32) |i| active_sigs[i] = splitmix64(@as(u64, i) + 1);
    var waiting: [32]WaitingCandidate = undefined;
    const now_ns: i128 = 10_000_000_000;
    for (0..32) |i| {
        waiting[i] = .{
            .sig = splitmix64(@as(u64, i) + 100),
            .enqueued_ns = now_ns - @as(i128, @intCast(i + 1)) * std.time.ns_per_ms,
        };
    }

    const iters: usize = 2000;
    var sink: u64 = 0;

    const t0 = std.time.nanoTimestamp();
    for (0..iters) |it| {
        long_toks[4095] = @intCast(it);
        sink ^= fingerprintTokens(&long_toks);
    }
    const t1 = std.time.nanoTimestamp();
    for (0..iters) |it| {
        long_text[4095] = @truncate(it);
        sink ^= fingerprintText(&long_text);
    }
    const t2 = std.time.nanoTimestamp();
    for (0..iters) |it| {
        waiting[0].sig ^= @as(u64, @intCast(it & 1));
        sink +%= selectBestWaitingIndex(&active_sigs, &waiting, now_ns, DEFAULT_MAX_WAIT_NS) orelse 0;
    }
    const t3 = std.time.nanoTimestamp();

    std.mem.doNotOptimizeAway(&sink);
    const ns_tok = @as(f64, @floatFromInt(t1 - t0)) / @as(f64, @floatFromInt(iters));
    const ns_txt = @as(f64, @floatFromInt(t2 - t1)) / @as(f64, @floatFromInt(iters));
    const ns_sel = @as(f64, @floatFromInt(t3 - t2)) / @as(f64, @floatFromInt(iters));

    // Debug mode is ~5-15x slower than ReleaseFast; verify generous bound in Debug and strict < 2000 ns in optimized builds!
    const max_allowed_ns: f64 = if (@import("builtin").mode == .Debug) 150_000.0 else 2_000.0;
    try std.testing.expect(ns_tok < max_allowed_ns);
    try std.testing.expect(ns_txt < max_allowed_ns);
    try std.testing.expect(ns_sel < max_allowed_ns);
}

test "Wave 12 (#6b): team-aware MoE co-scheduling, zero-impact when team_hash==0, and starvation freedom" {
    // 1. Canonical team hashing: empty -> 0, case-insensitive, trimmed, distinct teams distinct
    try std.testing.expectEqual(@as(u64, 0), hashTeamName(""));
    try std.testing.expectEqual(@as(u64, 0), hashTeamName("   \t\n "));
    const th_kernel = hashTeamName("kernel-team");
    const th_kernel_upper = hashTeamName("  KERNEL-TEAM ");
    const th_web = hashTeamName("frontend-team");
    try std.testing.expect(th_kernel != 0);
    try std.testing.expectEqual(th_kernel, th_kernel_upper);
    try std.testing.expect(th_kernel != th_web);

    const sig_active = fingerprintText("pub fn quant_gemv(x: []const f32) void { return; }");
    const sig_same_dom_other_team = fingerprintText("pub fn quant_gemv(x: []const f32) void { return; }");
    const sig_same_team_slight_diff = fingerprintText("pub fn dispatch_tile(buf: []f32, n: usize) void { for (0..n) |i| buf[i] *= 2.0; }");
    const active_sigs = [_]u64{ sig_active, sig_active };
    const active_teams = [_]u64{ th_kernel, th_kernel };
    const now_ns: i128 = 20_000_000_000;

    // 2. With identical/similar domain, same-team candidate strictly wins via +0.35 * 64 = +22.4 bit bonus!
    {
        const waiting = [_]WaitingCandidate{
            .{ .sig = sig_same_dom_other_team, .enqueued_ns = now_ns - 50 * std.time.ns_per_ms, .team_hash = th_web },
            .{ .sig = sig_same_team_slight_diff, .enqueued_ns = now_ns - 10 * std.time.ns_per_ms, .team_hash = th_kernel },
        };
        const res = selectBestWaitingWithTeams(&active_sigs, &active_teams, &waiting, now_ns, DEFAULT_MAX_WAIT_NS, DEFAULT_TEAM_BONUS_WEIGHT).?;
        try std.testing.expectEqual(@as(usize, 1), res.index);
        try std.testing.expect(!res.starvation_override);
        try std.testing.expect(res.team_bonus_bits > 20.0);

        // With team_bonus_weight == 0.0, pure domain affinity wins (index 0 has exact sig match)
        const res_off = selectBestWaitingWithTeams(&active_sigs, &active_teams, &waiting, now_ns, DEFAULT_MAX_WAIT_NS, 0.0).?;
        try std.testing.expectEqual(@as(usize, 0), res_off.index);
        try std.testing.expectEqual(@as(f32, 0.0), res_off.team_bonus_bits);
    }

    // 3. Zero regression when team_hash == 0: identical winner and zero team_bonus_bits!
    {
        const sig_cjk = fingerprintText("请分析混合专家模型在批处理下的显存带宽瓶颈。");
        const sig_code = fingerprintText("pub fn run(n: usize) usize { var s: usize = 0; for (0..n) |i| s += i; return s; }");
        const waiting_no_team = [_]WaitingCandidate{
            .{ .sig = sig_cjk, .enqueued_ns = now_ns - 60 * std.time.ns_per_ms, .team_hash = 0 },
            .{ .sig = sig_code, .enqueued_ns = now_ns - 10 * std.time.ns_per_ms, .team_hash = 0 },
        };
        const base_res = selectBestWaitingDetailed(&active_sigs, &waiting_no_team, now_ns, DEFAULT_MAX_WAIT_NS).?;
        const team_res = selectBestWaitingWithTeams(&active_sigs, &active_teams, &waiting_no_team, now_ns, DEFAULT_MAX_WAIT_NS, DEFAULT_TEAM_BONUS_WEIGHT).?;
        try std.testing.expectEqual(base_res.index, team_res.index);
        try std.testing.expectEqual(base_res.mean_overlap_bits, team_res.mean_overlap_bits);
        try std.testing.expectEqual(@as(f32, 0.0), team_res.team_bonus_bits);
    }

    // 4. Multi-slot batch admission co-schedules all same-team agents into one batch!
    {
        const sig_base = fingerprintText("Summarize the status of our sprint tasks and coordinate dependencies.");
        const batch_q = [_]WaitingCandidate{
            .{ .sig = sig_base, .enqueued_ns = now_ns - 40 * std.time.ns_per_ms, .team_hash = th_web },
            .{ .sig = sig_base, .enqueued_ns = now_ns - 35 * std.time.ns_per_ms, .team_hash = th_kernel },
            .{ .sig = sig_base, .enqueued_ns = now_ns - 30 * std.time.ns_per_ms, .team_hash = th_web },
            .{ .sig = sig_base, .enqueued_ns = now_ns - 25 * std.time.ns_per_ms, .team_hash = th_kernel },
            .{ .sig = sig_base, .enqueued_ns = now_ns - 20 * std.time.ns_per_ms, .team_hash = th_kernel },
        };
        var picked: [3]usize = undefined;
        const init_sigs = [_]u64{sig_base};
        const init_teams = [_]u64{th_kernel};
        const n = selectBatchAdmissionsWithTeams(&init_sigs, &init_teams, &batch_q, now_ns, DEFAULT_MAX_WAIT_NS, DEFAULT_TEAM_BONUS_WEIGHT, &picked);
        try std.testing.expectEqual(@as(usize, 3), n);
        try std.testing.expectEqual(@as(usize, 1), picked[0]);
        try std.testing.expectEqual(@as(usize, 3), picked[1]);
        try std.testing.expectEqual(@as(usize, 4), picked[2]);
    }

    // 5. Starvation ceiling (250 ms) strictly overrides team affinity!
    {
        const waiting_starve = [_]WaitingCandidate{
            .{ .sig = sig_same_dom_other_team, .enqueued_ns = now_ns - 260 * std.time.ns_per_ms, .team_hash = th_web },
            .{ .sig = sig_active, .enqueued_ns = now_ns - 5 * std.time.ns_per_ms, .team_hash = th_kernel },
        };
        const res = selectBestWaitingWithTeams(&active_sigs, &active_teams, &waiting_starve, now_ns, DEFAULT_MAX_WAIT_NS, DEFAULT_TEAM_BONUS_WEIGHT).?;
        try std.testing.expectEqual(@as(usize, 0), res.index);
        try std.testing.expect(res.starvation_override);
    }
}

test "GCPU Upgrade #5: CostPlannedScheduler boot calibration, interpolation, and online EMA convergence" {
    var sched = CostPlannedScheduler.init(.{ .ema_alpha = 0.25 });

    // 1. Sparse boot calibration (only 3 decode anchors + 3 prefill anchors) interpolates all missing buckets!
    const dec_probes = [_]BucketSample{
        .{ .size = 1, .latency_us = 2_000.0 },
        .{ .size = 8, .latency_us = 3_400.0 },
        .{ .size = 64, .latency_us = 9_000.0 },
    };
    const pre_probes = [_]BucketSample{
        .{ .size = 32, .latency_us = 1_000.0 },
        .{ .size = 512, .latency_us = 5_800.0 }, // 10 us/tok + 680 us fixed
        .{ .size = 8192, .latency_us = 82_600.0 },
    };
    sched.calibrateBoot(&dec_probes, &pre_probes);

    try std.testing.expect(sched.boot_calibrated);
    try std.testing.expectApproxEqAbs(@as(f64, 2_000.0), sched.predictDecodeUs(1), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 3_400.0), sched.predictDecodeUs(8), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 9_000.0), sched.predictDecodeUs(64), 1e-6);
    // Interpolated B=4 sits strictly between B=1 (2000) and B=8 (3400): 2000 + (3/7)*1400 = 2600
    try std.testing.expectApproxEqAbs(@as(f64, 2_600.0), sched.predictDecodeUs(4), 1e-6);
    // Interpolated chunk=1024 sits strictly between 512 and 8192
    const pred_1024 = sched.predictPrefillUs(1024);
    try std.testing.expect(pred_1024 > 9_000.0 and pred_1024 < 12_500.0);

    // 2. Exact-bucket online EMA update
    sched.recordDecodeStep(8, 5_400.0); // 0.75 * 3400 + 0.25 * 5400 = 3900
    try std.testing.expectApproxEqAbs(@as(f64, 3_900.0), sched.predictDecodeUs(8), 1e-6);

    // 3. Non-power-of-2 normalized-LMS online EMA update moves prediction accurately toward observation
    const before_b6 = sched.predictDecodeUs(6);
    sched.recordDecodeStep(6, before_b6 + 1_000.0);
    const after_b6 = sched.predictDecodeUs(6);
    try std.testing.expectApproxEqAbs(before_b6 + 250.0, after_b6, 1e-4);

    // 4. Live callback-driven boot self-calibration
    const MockGpu = struct {
        scale: f64,
        fn measureDec(self: @This(), b: usize) f64 {
            return self.scale * (1_500.0 + 100.0 * @as(f64, @floatFromInt(b)));
        }
        fn measurePre(self: @This(), c: usize) f64 {
            return self.scale * (800.0 + 5.0 * @as(f64, @floatFromInt(c)));
        }
    };
    var live_sched = CostPlannedScheduler.init(.{});
    live_sched.runBootCalibration(MockGpu{ .scale = 1.0 }, MockGpu.measureDec, MockGpu.measurePre);
    const st = live_sched.snapshotStats();
    try std.testing.expect(st.boot_calibrated);
    try std.testing.expectEqual(DECODE_BUCKET_COUNT, st.decode_buckets_measured);
    try std.testing.expectEqual(PREFILL_BUCKET_COUNT, st.prefill_buckets_measured);
    try std.testing.expectApproxEqAbs(@as(f64, 2_300.0), live_sched.predictDecodeUs(8), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 11_040.0), live_sched.predictPrefillUs(2048), 1e-6);

    // 5. Uncalibrated cold-start auto-rescaling on first real measurement (e.g. fast 4x RTX 5090)
    var cold_sched = CostPlannedScheduler.init(.{ .ema_alpha = 0.20 });
    cold_sched.recordDecodeStep(1, 1_500.0); // 10x faster than 15,000 us default prior
    try std.testing.expectApproxEqAbs(@as(f64, 1_500.0), cold_sched.predictDecodeUs(1), 1e-6);
    try std.testing.expect(cold_sched.predictDecodeUs(8) < 3_000.0); // unmeasured buckets rescaled automatically!
}

test "GCPU Upgrade #5: CostPlannedScheduler adapts optimal prefill chunk across 4x RTX 5090, Spark GB10, and Strix Halo" {
    // Same workload (active_decode_slots = 8, 25 ms interactive budget, 8192-token waiting prompt)
    // across three distinct GPU profiles!
    const waiting = [_]PrefillRequest{
        .{ .request_id = 101, .remaining_tokens = 8192, .priority = .interactive },
    };

    // Profile A: 4x RTX 5090 TP=4 (high-BW GDDR7)
    var rtx5090 = CostPlannedScheduler.init(.{});
    rtx5090.calibrateBoot(
        &.{
            .{ .size = 1, .latency_us = 1_800.0 },
            .{ .size = 8, .latency_us = 2_400.0 },
            .{ .size = 64, .latency_us = 6_000.0 },
        },
        &.{
            .{ .size = 32, .latency_us = 1_200.0 },
            .{ .size = 512, .latency_us = 3_600.0 },
            .{ .size = 4096, .latency_us = 21_500.0 },
            .{ .size = 8192, .latency_us = 42_000.0 },
        },
    );

    // Profile B: NVIDIA DGX Spark GB10
    var spark = CostPlannedScheduler.init(.{});
    spark.calibrateBoot(
        &.{
            .{ .size = 1, .latency_us = 12_000.0 },
            .{ .size = 8, .latency_us = 16_000.0 },
            .{ .size = 64, .latency_us = 38_000.0 },
        },
        &.{
            .{ .size = 32, .latency_us = 6_000.0 },
            .{ .size = 256, .latency_us = 14_000.0 },
            .{ .size = 1024, .latency_us = 42_000.0 },
            .{ .size = 8192, .latency_us = 310_000.0 },
        },
    );

    // Profile C: AMD Strix Halo (memory-bandwidth constrained at B=8)
    var strix = CostPlannedScheduler.init(.{});
    strix.calibrateBoot(
        &.{
            .{ .size = 1, .latency_us = 24_000.0 },
            .{ .size = 8, .latency_us = 32_000.0 },
            .{ .size = 64, .latency_us = 70_000.0 },
        },
        &.{
            .{ .size = 32, .latency_us = 10_000.0 },
            .{ .size = 256, .latency_us = 30_000.0 },
            .{ .size = 1024, .latency_us = 105_000.0 },
            .{ .size = 8192, .latency_us = 820_000.0 },
        },
    );

    const budget_25ms: f64 = 25_000.0;
    const plan_rtx5090 = rtx5090.planMixedStep(8, &waiting, budget_25ms);
    const plan_spark = spark.planMixedStep(8, &waiting, budget_25ms);
    const plan_strix = strix.planMixedStep(8, &waiting, budget_25ms);

    // 4x RTX 5090 fits a huge ~4096-token chunk inside 25 ms!
    try std.testing.expect(!plan_rtx5090.prefill_deferred);
    try std.testing.expect(!plan_rtx5090.over_budget);
    try std.testing.expect(plan_rtx5090.prefill_chunk_tokens >= 4096);
    try std.testing.expect(plan_rtx5090.est_total_step_us <= budget_25ms + 1e-3);

    // Spark GB10 has 9 ms headroom after 16 ms decode -> fits a smaller chunk (~96..128 tokens) inside 25 ms!
    try std.testing.expect(!plan_spark.prefill_deferred);
    try std.testing.expect(!plan_spark.over_budget);
    try std.testing.expect(plan_spark.prefill_chunk_tokens >= 64 and plan_spark.prefill_chunk_tokens < 256);
    try std.testing.expect(plan_spark.est_total_step_us <= budget_25ms + 1e-3);

    // Strix Halo decode (32 ms) already exceeds 25 ms -> defers prefill to protect TPOT!
    try std.testing.expect(plan_strix.prefill_deferred);
    try std.testing.expectEqual(@as(usize, 0), plan_strix.n_admissions);
    try std.testing.expectEqual(@as(usize, 0), plan_strix.total_prefill_tokens);

    // With a 55 ms budget on Strix Halo (23 ms prefill headroom), it admits a balanced chunk inside budget!
    const plan_strix_55 = strix.planMixedStep(8, &waiting, 55_000.0);
    try std.testing.expect(!plan_strix_55.prefill_deferred);
    try std.testing.expect(!plan_strix_55.over_budget);
    try std.testing.expect(plan_strix_55.prefill_chunk_tokens >= 128 and plan_strix_55.prefill_chunk_tokens < 256);
    try std.testing.expect(plan_strix_55.est_total_step_us <= 55_000.0 + 1e-3);

    // Monotonic hardware scaling: 4x RTX 5090 chunk >> Spark chunk > Strix chunk at 55 ms
    const plan_rtx5090_55 = rtx5090.planMixedStep(8, &waiting, 55_000.0);
    const plan_spark_55 = spark.planMixedStep(8, &waiting, 55_000.0);
    try std.testing.expect(plan_rtx5090_55.prefill_chunk_tokens > plan_spark_55.prefill_chunk_tokens);
    try std.testing.expect(plan_spark_55.prefill_chunk_tokens > plan_strix_55.prefill_chunk_tokens);
}

test "GCPU Upgrade #5: CostPlannedScheduler priority, EDF deadline, starvation rescue, and tail absorption" {
    var sched = CostPlannedScheduler.init(.{
        .max_wait_ns = 250 * std.time.ns_per_ms,
        .deadline_boost_ns = 100 * std.time.ns_per_ms,
    });
    // Linear latency surface: decode B=4 = 10 ms; prefill = 1 ms + 25 us/tok (256 tok = 7.4 ms, 512 tok = 13.8 ms)
    sched.calibrateBoot(
        &.{
            .{ .size = 1, .latency_us = 8_000.0 },
            .{ .size = 4, .latency_us = 10_000.0 },
            .{ .size = 64, .latency_us = 30_000.0 },
        },
        &.{
            .{ .size = 32, .latency_us = 1_800.0 },
            .{ .size = 512, .latency_us = 13_800.0 },
            .{ .size = 8192, .latency_us = 205_800.0 },
        },
    );

    const now_ns: i128 = 50_000_000_000;

    // 1. Priority + EDF deadline ordering:
    //    idx 0: background, no deadline
    //    idx 1: normal, overdue deadline (now - 10 ms)  -> MUST be #1!
    //    idx 2: realtime, no deadline                   -> MUST be #2!
    //    idx 3: interactive, slack 200 ms               -> MUST be #3!
    //    idx 4: normal, slack 40 ms (imminent <= 100ms) -> imminent deadline beats realtime/interactive!
    const reqs = [_]PrefillRequest{
        .{ .request_id = 10, .remaining_tokens = 200, .priority = .background, .enqueued_ns = now_ns - 50 * std.time.ns_per_ms },
        .{ .request_id = 20, .remaining_tokens = 128, .priority = .normal, .deadline_ns = now_ns - 10 * std.time.ns_per_ms, .enqueued_ns = now_ns - 80 * std.time.ns_per_ms },
        .{ .request_id = 30, .remaining_tokens = 128, .priority = .realtime, .enqueued_ns = now_ns - 5 * std.time.ns_per_ms },
        .{ .request_id = 40, .remaining_tokens = 128, .priority = .interactive, .deadline_ns = now_ns + 200 * std.time.ns_per_ms, .enqueued_ns = now_ns - 20 * std.time.ns_per_ms },
        .{ .request_id = 50, .remaining_tokens = 128, .priority = .normal, .deadline_ns = now_ns + 40 * std.time.ns_per_ms, .enqueued_ns = now_ns - 30 * std.time.ns_per_ms },
    };

    // Budget = 25 ms -> decode 10 ms + 15 ms prefill headroom -> ~544 tokens -> fits 4 requests (128*4=512) + partial 5th
    const plan = sched.planMixedStepAt(4, &reqs, 25_000.0, now_ns, &.{}, &.{}, 0);
    try std.testing.expect(!plan.over_budget);
    try std.testing.expect(plan.n_admissions >= 4);
    try std.testing.expectEqual(@as(usize, 20), plan.admissions[0].request_id); // overdue EDF first
    try std.testing.expect(plan.admissions[0].deadline_or_starvation_boost);
    try std.testing.expectEqual(@as(usize, 50), plan.admissions[1].request_id); // imminent EDF second
    try std.testing.expect(plan.admissions[1].deadline_or_starvation_boost);
    try std.testing.expectEqual(@as(usize, 30), plan.admissions[2].request_id); // realtime third
    try std.testing.expectEqual(@as(usize, 40), plan.admissions[3].request_id); // interactive fourth

    // 2. Tight budget where decode (10 ms) > budget (9 ms), but a request has waited >= 250 ms -> starvation rescue!
    const starving_reqs = [_]PrefillRequest{
        .{ .request_id = 77, .remaining_tokens = 512, .priority = .background, .enqueued_ns = now_ns - 300 * std.time.ns_per_ms },
    };
    const rescue = sched.planMixedStepAt(4, &starving_reqs, 9_000.0, now_ns, &.{}, &.{}, 0);
    try std.testing.expect(rescue.starvation_override);
    try std.testing.expect(!rescue.prefill_deferred);
    try std.testing.expectEqual(@as(usize, 1), rescue.n_admissions);
    try std.testing.expectEqual(@as(usize, 32), rescue.admissions[0].chunk_tokens);

    // 3. Tail absorption: budget fits ~544 tokens (at 25 ms, optimal chunk snapped to 544);
    //    request has 550 tokens (6 tokens left < 64) and 550 tokens takes 14.75 ms -> total 24.75 ms <= 25 ms!
    const tail_reqs = [_]PrefillRequest{
        .{ .request_id = 88, .remaining_tokens = 550, .priority = .interactive, .enqueued_ns = now_ns - 1_000 },
    };
    const tail_plan = sched.planMixedStepAt(4, &tail_reqs, 25_000.0, now_ns, &.{}, &.{}, 0);
    try std.testing.expectEqual(@as(usize, 1), tail_plan.n_admissions);
    try std.testing.expectEqual(@as(usize, 550), tail_plan.admissions[0].chunk_tokens);
    try std.testing.expect(tail_plan.admissions[0].completes_prefill);
    try std.testing.expect(!tail_plan.over_budget);
}

test "GCPU Upgrade #5: CostPlannedScheduler edge cases (idle GPU, max_new_slots, affinity tie-break, invalid inputs)" {
    var sched = CostPlannedScheduler.init(.{ .ema_alpha = 0.25 });
    sched.calibrateBoot(
        &.{
            .{ .size = 1, .latency_us = 10_000.0 },
            .{ .size = 32, .latency_us = 25_000.0 },
            .{ .size = 64, .latency_us = 41_000.0 },
        },
        &.{
            .{ .size = 32, .latency_us = 2_000.0 },
            .{ .size = 4096, .latency_us = 42_640.0 },
            .{ .size = 8192, .latency_us = 83_600.0 },
        },
    );

    // 1. Invalid EMA observations (0, negative, NaN, +inf) are safely ignored
    const snap_before = sched.snapshotStats();
    sched.recordDecodeStep(0, 5000.0);
    sched.recordDecodeStep(8, -100.0);
    sched.recordDecodeStep(8, std.math.nan(f64));
    sched.recordDecodeStep(8, std.math.inf(f64));
    sched.recordPrefillStep(0, 5000.0);
    sched.recordPrefillStep(512, 0.0);
    sched.recordPrefillStep(512, std.math.nan(f64));
    const snap_after = sched.snapshotStats();
    try std.testing.expectEqual(snap_before.total_decode_updates, snap_after.total_decode_updates);
    try std.testing.expectEqual(snap_before.total_prefill_updates, snap_after.total_prefill_updates);

    // 2. Boundary predictions & linear extrapolation beyond top buckets
    try std.testing.expectEqual(@as(f64, 0.0), sched.predictDecodeUs(0));
    try std.testing.expectEqual(@as(f64, 0.0), sched.predictPrefillUs(0));
    try std.testing.expect(sched.predictDecodeUs(96) > sched.predictDecodeUs(64));
    try std.testing.expect(sched.predictPrefillUs(16384) > sched.predictPrefillUs(8192));
    try std.testing.expect(sched.predictPrefillUs(16) > 0.0 and sched.predictPrefillUs(16) < sched.predictPrefillUs(32));

    // Sub-32, interior, and >8192 online prefill updates work without panic/NaN
    sched.recordPrefillStep(16, 1_500.0);
    sched.recordPrefillStep(384, 6_000.0);
    sched.recordPrefillStep(12288, 125_000.0);
    try std.testing.expect(std.math.isFinite(sched.predictPrefillUs(512)));

    // 3. Idle GPU (active_decode_slots == 0) always guarantees forward progress even under tiny budget
    const idle_reqs = [_]PrefillRequest{
        .{ .request_id = 1, .remaining_tokens = 200, .priority = .normal },
    };
    const idle_plan = sched.planMixedStep(0, &idle_reqs, 500.0);
    try std.testing.expect(!idle_plan.prefill_deferred);
    try std.testing.expectEqual(@as(usize, 1), idle_plan.n_admissions);
    try std.testing.expectEqual(@as(usize, 32), idle_plan.admissions[0].chunk_tokens);

    // 4. `max_new_slots` cap preserves in-flight prefills while capping newly admitted cold slots
    const now_ns: i128 = 100_000_000_000;
    const sig_code = fingerprintText("pub fn gemv(x: []const f32) f32 { return x[0]; }");
    const sig_cjk = fingerprintText("请分析混合专家模型推理延迟和显存带宽之间的关系。");
    const team_k = hashTeamName("kernel-team");
    const slot_reqs = [_]PrefillRequest{
        .{ .request_id = 1, .remaining_tokens = 64, .priority = .normal, .in_flight = true, .enqueued_ns = now_ns - 5000 },
        .{ .request_id = 2, .remaining_tokens = 64, .priority = .normal, .in_flight = false, .domain_sig = sig_cjk, .enqueued_ns = now_ns - 4000 },
        .{ .request_id = 3, .remaining_tokens = 64, .priority = .normal, .in_flight = false, .domain_sig = sig_code, .team_hash = team_k, .enqueued_ns = now_ns - 3000 },
        .{ .request_id = 4, .remaining_tokens = 64, .priority = .normal, .in_flight = false, .eligible = false, .enqueued_ns = now_ns - 9000 },
    };
    const active_sigs = [_]u64{sig_code};
    const active_teams = [_]u64{team_k};
    const capped = sched.planMixedStepAt(1, &slot_reqs, 50_000.0, now_ns, &active_sigs, &active_teams, 1);
    // Must admit in-flight #1 + ONLY 1 new slot, picking #3 (matching code domain + kernel-team) over #2 (cjk)!
    try std.testing.expectEqual(@as(usize, 2), capped.n_admissions);
    try std.testing.expectEqual(@as(usize, 1), capped.admissions[0].request_id);
    try std.testing.expectEqual(@as(usize, 3), capped.admissions[1].request_id);
}
