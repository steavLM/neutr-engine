// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// shadow_suffix.zig — Pure-Zig Mirror of Lossless Shadow Suffix Transforms,
//                     Adaptive Wide-Verify Escalation Policy (W=16/32/64),
//                     and Exact Exponential-Race (T > 0) Speculative Sampler
//
// Strictly 0.000000 KL Lossless (:8085-safe), 0 B GPU VRAM, zero external deps.
// Mirrors `engines/common/neutr_shadow_suffix.h` for direct use inside the
// native Zig server (`glimmer_grace_spec.zig` / `engine.zig`) alongside the
// Zig BPE tokenizer (`tokenizer.zig`).
// =============================================================================

const std = @import("std");

pub const WideVerifyTier = enum(i32) {
    wide_16 = 16,
    wide_32 = 32,
    wide_64 = 64,
};

pub const ShadowCueFlags = struct {
    pub const NONE: u32 = 0;
    pub const JSON: u32 = 1 << 0;
    pub const DIFF: u32 = 1 << 1;
    pub const LINE_STRIP: u32 = 1 << 2;
};

/// Non-wasteful adaptive verify-width escalation policy matching
/// `neutr_spec::WideVerifyPolicy` in `engines/common/neutr_shadow_suffix.h`.
pub const WideVerifyPolicy = struct {
    w32_min_cont_strong: i32 = 18,
    w32_min_cont_general: i32 = 22,
    w64_min_cont_strong: i32 = 36,
    w64_min_cont_general: i32 = 42,
    strong_match_len: i32 = 5,
    general_match_len: i32 = 4,
    max_allowed_width: WideVerifyTier = .wide_64,

    pub fn canWide32(self: WideVerifyPolicy, cont_len: i32, matched_len: i32, from_cursor: bool) bool {
        if (@intFromEnum(self.max_allowed_width) < @intFromEnum(WideVerifyTier.wide_32)) return false;
        if ((from_cursor or matched_len >= self.strong_match_len) and cont_len >= self.w32_min_cont_strong) {
            return true;
        }
        return matched_len >= self.general_match_len and cont_len >= self.w32_min_cont_general;
    }

    pub fn canWide64(self: WideVerifyPolicy, cont_len: i32, matched_len: i32, from_cursor: bool) bool {
        if (@intFromEnum(self.max_allowed_width) < @intFromEnum(WideVerifyTier.wide_64)) return false;
        if ((from_cursor or matched_len >= self.strong_match_len) and cont_len >= self.w64_min_cont_strong) {
            return true;
        }
        return matched_len >= self.general_match_len and cont_len >= self.w64_min_cont_general;
    }

    pub fn selectTier(self: WideVerifyPolicy, cont_len: i32, matched_len: i32, from_cursor: bool) WideVerifyTier {
        if (self.canWide64(cont_len, matched_len, from_cursor)) return .wide_64;
        if (self.canWide32(cont_len, matched_len, from_cursor)) return .wide_32;
        return .wide_16;
    }
};

/// Bijective SplitMix64 hash -> deterministic i.i.d. Uniform(2^-53, 1.0].
pub inline fn splitmix64Mix(z_in: u64) u64 {
    var z = (z_in ^ (z_in >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

pub inline fn expRaceU(seed: u64, abs_pos: u64, token_id: u32) f64 {
    const z = splitmix64Mix(seed +% (abs_pos *% 0x9e3779b97f4a7c15) +% (@as(u64, token_id) *% 0xbf58476d1ce4e5b9));
    const mant: u64 = (z >> 11) | 1;
    return @as(f64, @floatFromInt(mant)) * (1.0 / @as(f64, @floatFromInt(@as(u64, 1) << 53)));
}

pub const ExpRaceResult = struct {
    token_id: i32 = -1,
    prob: f32 = 0.0,
};

/// Exact Exponential-Race draw preserving target marginal distribution (0.000000 KL).
pub fn expRaceDraw(token_ids: []const i32, probs: []const f32, seed: u64, abs_pos: u64) ExpRaceResult {
    var best = ExpRaceResult{};
    const n = @min(token_ids.len, probs.len);
    if (n == 0) return best;
    var best_score: f64 = -std.math.inf(f64);
    for (0..n) |i| {
        const p = probs[i];
        if (!(p > 0.0) or !std.math.isFinite(p)) continue;
        const tid = token_ids[i];
        const u = expRaceU(seed, abs_pos, @bitCast(tid));
        const sc = @log(u) / @as(f64, @floatCast(p));
        if (sc > best_score or (sc == best_score and tid < best.token_id)) {
            best_score = sc;
            best.token_id = tid;
            best.prob = p;
        }
    }
    return best;
}

/// Fast cue detector over decoded reply bytes; returns `ShadowCueFlags.NONE` on plain prose.
pub fn detectShadowCues(reply_tail: []const u8) u32 {
    var cues: u32 = ShadowCueFlags.NONE;
    if (reply_tail.len < 2) return cues;
    var i: usize = 0;
    while (i + 1 < reply_tail.len) : (i += 1) {
        const c0 = reply_tail[i];
        const c1 = reply_tail[i + 1];
        if (c0 == '\\' and (c1 == '"' or c1 == 'n' or c1 == 't')) {
            cues |= ShadowCueFlags.JSON;
        }
        if (c0 == '@' and c1 == '@') {
            cues |= ShadowCueFlags.DIFF;
        }
        if (c0 == '\n' and (c1 == '+' or c1 == '-')) {
            cues |= ShadowCueFlags.DIFF;
        }
        if (i + 3 < reply_tail.len) {
            if ((c0 == '-' and c1 == '-' and reply_tail[i + 2] == '-' and reply_tail[i + 3] == ' ') or
                (c0 == '+' and c1 == '+' and reply_tail[i + 2] == '+' and reply_tail[i + 3] == ' '))
            {
                cues |= ShadowCueFlags.DIFF;
            }
        }
    }
    return cues;
}

/// Escape raw UTF-8 text as a JSON string body (without enclosing quotes).
pub fn shadowJsonEscape(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    const hex = "0123456789abcdef";
    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();
    try out.ensureTotalCapacity(raw.len + raw.len / 8 + 16);
    for (raw) |c| {
        switch (c) {
            '"' => try out.appendSlice("\\\""),
            '\\' => try out.appendSlice("\\\\"),
            '\n' => try out.appendSlice("\\n"),
            '\r' => try out.appendSlice("\\r"),
            '\t' => try out.appendSlice("\\t"),
            0x08 => try out.appendSlice("\\b"),
            0x0c => try out.appendSlice("\\f"),
            else => if (c < 0x20) {
                try out.appendSlice("\\u00");
                try out.append(hex[(c >> 4) & 0x0f]);
                try out.append(hex[c & 0x0f]);
            } else {
                try out.append(c);
            },
        }
    }
    return out.toOwnedSlice();
}

/// Strip contiguous monotonic line-number prefixes (>= 5 consecutive lines with
/// n_{i+1} == n_i + 1 and identical delimiter ':', '|', '\t', or "->").
/// Returns `null` when no qualifying monotonic run exists (zero rewrite on normal text/YAML ports).
pub fn shadowStripLineNumbers(allocator: std.mem.Allocator, raw: []const u8) !?[]u8 {
    if (raw.len == 0) return null;
    const LineSlice = struct {
        start: usize,
        len: usize,
        has_num: bool,
        num: i64,
        delim_kind: u8,
        body_off: usize,
    };

    var lines = std.ArrayList(LineSlice).init(allocator);
    defer lines.deinit();

    var pos: usize = 0;
    while (pos < raw.len) {
        const nl_opt = std.mem.indexOfScalarPos(u8, raw, pos, '\n');
        const end = if (nl_opt) |nl| nl + 1 else raw.len;
        const sv = raw[pos..end];

        var ls = LineSlice{
            .start = pos,
            .len = end - pos,
            .has_num = false,
            .num = 0,
            .delim_kind = 0,
            .body_off = 0,
        };
        var i: usize = 0;
        while (i < sv.len and (sv[i] == ' ' or sv[i] == '\t')) : (i += 1) {}
        const d0 = i;
        var val: i64 = 0;
        var overflow = false;
        while (i < sv.len and sv[i] >= '0' and sv[i] <= '9') : (i += 1) {
            if (i - d0 >= 9) {
                overflow = true;
                break;
            }
            val = val * 10 + @as(i64, sv[i] - '0');
        }
        if (!overflow and i > d0 and i < sv.len) {
            var dk: u8 = 0;
            var after: usize = i;
            if (sv[i] == ':') {
                dk = 1;
                after = i + 1;
            } else if (sv[i] == '|') {
                dk = 2;
                after = i + 1;
            } else if (sv[i] == '\t') {
                dk = 3;
                after = i + 1;
            } else if (sv[i] == '-' and i + 1 < sv.len and sv[i + 1] == '>') {
                dk = 4;
                after = i + 2;
            }
            if (dk != 0) {
                if (after < sv.len and sv[after] == ' ') after += 1;
                var body_end = sv.len;
                while (body_end > after and (sv[body_end - 1] == '\n' or sv[body_end - 1] == '\r' or sv[body_end - 1] == ' ')) {
                    body_end -= 1;
                }
                var all_num = body_end > after;
                for (sv[after..body_end]) |ch| {
                    if (!((ch >= '0' and ch <= '9') or ch == ':' or ch == '.')) {
                        all_num = false;
                        break;
                    }
                }
                if (!all_num) {
                    ls.has_num = true;
                    ls.num = val;
                    ls.delim_kind = dk;
                    ls.body_off = after;
                }
            }
        }
        try lines.append(ls);
        pos = end;
    }

    const mask = try allocator.alloc(u8, lines.items.len);
    defer allocator.free(mask);
    @memset(mask, 0);

    var any_stripped = false;
    var idx: usize = 0;
    while (idx < lines.items.len) {
        if (!lines.items[idx].has_num) {
            idx += 1;
            continue;
        }
        var run_end = idx + 1;
        while (run_end < lines.items.len and
            lines.items[run_end].has_num and
            lines.items[run_end].delim_kind == lines.items[idx].delim_kind and
            lines.items[run_end].num == lines.items[run_end - 1].num + 1)
        {
            run_end += 1;
        }
        if (run_end - idx >= 5) {
            any_stripped = true;
            for (idx..run_end) |k| mask[k] = 1;
        }
        idx = run_end;
    }

    if (!any_stripped) return null;

    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();
    try out.ensureTotalCapacity(raw.len);
    for (lines.items, 0..) |ls, k| {
        if (mask[k] != 0) {
            try out.appendSlice(raw[ls.start + ls.body_off .. ls.start + ls.len]);
        } else {
            try out.appendSlice(raw[ls.start .. ls.start + ls.len]);
        }
    }
    return try out.toOwnedSlice();
}

/// Build unified-diff `+`/`-`/` ` prefixed shadow view of raw UTF-8 text so
/// unified-diff patches match unmodified source text directly across `+/-` prefixes.
pub fn shadowUnifiedDiff(allocator: std.mem.Allocator, raw: []const u8, prefix_ch: u8) ![]u8 {
    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();
    try out.ensureTotalCapacity(raw.len + raw.len / 16 + 16);
    var pos: usize = 0;
    while (pos < raw.len) {
        try out.append(prefix_ch);
        const nl_opt = std.mem.indexOfScalarPos(u8, raw, pos, '\n');
        const end = if (nl_opt) |nl| nl + 1 else raw.len;
        try out.appendSlice(raw[pos..end]);
        pos = end;
    }
    return try out.toOwnedSlice();
}

const PolyColumnFit = struct {
    ok: bool = false,
    deg: usize = 0,
    tab: [4]i64 = .{ 0, 0, 0, 0 },

    fn advance(self: *PolyColumnFit) i64 {
        var k: usize = self.deg;
        while (k > 0) {
            k -= 1;
            self.tab[k] += self.tab[k + 1];
        }
        return self.tab[0];
    }
};

fn fitPolynomialColumn(vals: []const i64) PolyColumnFit {
    var fit = PolyColumnFit{};
    const n = vals.len;
    if (n < 3 or n > 12) return fit;

    var lvl: [4][12]i64 = undefined;
    var len: [4]usize = .{ 0, 0, 0, 0 };
    len[0] = n;
    for (0..n) |i| lvl[0][i] = vals[i];
    for (1..4) |k| {
        len[k] = if (len[k - 1] > 0) len[k - 1] - 1 else 0;
        for (0..len[k]) |i| {
            lvl[k][i] = lvl[k - 1][i + 1] - lvl[k - 1][i];
        }
    }

    for (0..4) |deg| {
        const need: usize = if (deg == 0) 3 else deg + 2;
        if (n < need or len[deg] < 2) continue;
        var constant = true;
        for (1..len[deg]) |i| {
            if (lvl[deg][i] != lvl[deg][0]) {
                constant = false;
                break;
            }
        }
        if (!constant) continue;
        fit.ok = true;
        fit.deg = deg;
        for (0..deg + 1) |k| fit.tab[k] = lvl[k][len[k] - 1];
        return fit;
    }
    return fit;
}

inline fn isDigitTok(tok: i32, digit0: i32) bool {
    return tok >= digit0 and tok <= digit0 + 9;
}

/// Proposes up to `out.len` exact continuation tokens for repeating structured
/// templates containing polynomial numeric columns (degrees 0..3) over single-digit
/// token IDs `[digit0, digit0 + 9]`. Strictly lossless (verified by target model).
pub fn numericProgressionDraft(hist: []const i32, digit0: i32, out: []i32) usize {
    if (out.len == 0 or digit0 < 0 or hist.len < 9) return 0;

    // Fast early gate: scan the 32-token tail and require at least 3 single-digit
    // tokens before running the 512-token segmentation and period search.
    const gate_start: usize = if (hist.len > 32) hist.len - 32 else 0;
    var tail_digit_hits: usize = 0;
    for (hist[gate_start..]) |tok| {
        if (isDigitTok(tok, digit0)) {
            tail_digit_hits += 1;
            if (tail_digit_hits >= 3) break;
        }
    }
    if (tail_digit_hits < 3) return 0;

    const cap_k = @min(out.len, 63);

    const TokSeg = struct {
        is_num: bool,
        value: i64,
        width: usize,
        zero_pad: bool,
        lit_start: usize,
        lit_len: usize,
    };

    const win_start: usize = if (hist.len > 512) hist.len - 512 else 0;
    var segs_buf: [512]TokSeg = undefined;
    var ns: usize = 0;

    var i: usize = win_start;
    while (i < hist.len and ns < segs_buf.len) {
        if (isDigitTok(hist[i], digit0)) {
            const d0 = i;
            var val: i64 = 0;
            var overflow = false;
            while (i < hist.len and isDigitTok(hist[i], digit0)) {
                if (i - d0 >= 12) {
                    overflow = true;
                    break;
                }
                val = val * 10 + @as(i64, hist[i] - digit0);
                i += 1;
            }
            if (overflow) {
                while (i < hist.len and isDigitTok(hist[i], digit0)) : (i += 1) {}
                segs_buf[ns] = .{ .is_num = false, .value = 0, .width = 0, .zero_pad = false, .lit_start = d0, .lit_len = i - d0 };
            } else {
                const w = i - d0;
                const zpad = (w > 1 and hist[d0] == digit0);
                segs_buf[ns] = .{ .is_num = true, .value = val, .width = w, .zero_pad = zpad, .lit_start = d0, .lit_len = w };
            }
            ns += 1;
        } else {
            const l0 = i;
            while (i < hist.len and !isDigitTok(hist[i], digit0)) : (i += 1) {}
            segs_buf[ns] = .{ .is_num = false, .value = 0, .width = 0, .zero_pad = false, .lit_start = l0, .lit_len = i - l0 };
            ns += 1;
        }
    }
    if (ns < 6) return 0;

    const segs = segs_buf[0..ns];

    var P: usize = 2;
    while (P <= 16) : (P += 1) {
        var tail_lit: usize = 0;
        while (tail_lit <= 1) : (tail_lit += 1) {
            if (tail_lit == 1 and segs[ns - 1].is_num) continue;
            if (ns < tail_lit) continue;
            const end_s = ns - tail_lit;
            if (end_s < 3 * P) continue;

            var n_rows: usize = 1;
            while (n_rows < 8 and end_s >= (n_rows + 1) * P) {
                const row_cur = end_s - (n_rows + 1) * P;
                const row_last = end_s - P;
                var match = true;
                for (0..P) |j| {
                    const a = segs[row_cur + j];
                    const b = segs[row_last + j];
                    if (a.is_num != b.is_num) {
                        match = false;
                        break;
                    }
                    if (!a.is_num) {
                        if (a.lit_len != b.lit_len or
                            !std.mem.eql(i32, hist[a.lit_start .. a.lit_start + a.lit_len], hist[b.lit_start .. b.lit_start + b.lit_len]))
                        {
                            match = false;
                            break;
                        }
                    }
                }
                if (!match) break;
                n_rows += 1;
            }
            if (n_rows < 3) continue;

            var start_seg_j: usize = 0;
            var lit_skip_toks: usize = 0;
            if (tail_lit == 1) {
                const tpl0 = segs[end_s - P];
                const tail = segs[ns - 1];
                if (tpl0.is_num or tail.lit_len > tpl0.lit_len) continue;
                if (!std.mem.eql(i32, hist[tpl0.lit_start .. tpl0.lit_start + tail.lit_len], hist[tail.lit_start .. tail.lit_start + tail.lit_len])) {
                    continue;
                }
                if (tail.lit_len == tpl0.lit_len) {
                    start_seg_j = 1;
                    lit_skip_toks = 0;
                } else {
                    start_seg_j = 0;
                    lit_skip_toks = tail.lit_len;
                }
            }

            var col_fits: [16]PolyColumnFit = .{PolyColumnFit{}} ** 16;
            var col_pad_width: [16]usize = .{0} ** 16;
            var all_cols_ok = true;
            var any_num_col = false;
            var col_vals_buf: [12]i64 = undefined;

            for (0..P) |j| {
                const ref_idx = end_s - P + j;
                if (!segs[ref_idx].is_num) continue;
                any_num_col = true;
                var all_zpad = true;
                const zwidth = segs[ref_idx].width;
                for (0..n_rows) |r| {
                    const s = segs[end_s - (n_rows - r) * P + j];
                    col_vals_buf[r] = s.value;
                    if (!s.zero_pad or s.width != zwidth) all_zpad = false;
                }
                const f = fitPolynomialColumn(col_vals_buf[0..n_rows]);
                if (!f.ok) {
                    all_cols_ok = false;
                    break;
                }
                col_fits[j] = f;
                if (all_zpad) col_pad_width[j] = zwidth;
            }
            if (!all_cols_ok or !any_num_col) continue;

            var emitted: usize = 0;
            var j = start_seg_j;
            var first_skip = lit_skip_toks;
            while (emitted < cap_k) {
                const tpl = segs[end_s - P + j];
                if (!tpl.is_num) {
                    var t = first_skip;
                    while (t < tpl.lit_len and emitted < cap_k) : (t += 1) {
                        out[emitted] = hist[tpl.lit_start + t];
                        emitted += 1;
                    }
                    first_skip = 0;
                } else {
                    const next_v = col_fits[j].advance();
                    if (next_v < 0) return emitted;
                    var digits: [24]u8 = undefined;
                    var nd: usize = 0;
                    var tmp: i64 = next_v;
                    while (true) {
                        digits[nd] = @intCast(@as(u8, '0') + @as(u8, @intCast(@mod(tmp, 10))));
                        nd += 1;
                        tmp = @divTrunc(tmp, 10);
                        if (tmp == 0 or nd >= 20) break;
                    }
                    while (nd < col_pad_width[j] and nd < 20) {
                        digits[nd] = '0';
                        nd += 1;
                    }
                    var d = nd;
                    while (d > 0 and emitted < cap_k) {
                        d -= 1;
                        out[emitted] = digit0 + @as(i32, digits[d] - '0');
                        emitted += 1;
                    }
                }
                j = (j + 1) % P;
            }
            if (emitted > 0) return emitted;
        }
    }
    return 0;
}

// =============================================================================
// Unit Tests
// =============================================================================

test "numericProgressionDraft predicts degree 0..2 progressions and zero-padding" {
    const digit0: i32 = 100;
    const tok_row: i32 = 500;
    const tok_col: i32 = 501;
    const tok_nl: i32 = 502;
    // "row 1: 1\nrow 2: 4\nrow 3: 9\nrow 4: 16\nrow 5: 25\n"
    const hist = [_]i32{
        tok_row, digit0 + 1, tok_col, digit0 + 1, tok_nl,
        tok_row, digit0 + 2, tok_col, digit0 + 4, tok_nl,
        tok_row, digit0 + 3, tok_col, digit0 + 9, tok_nl,
        tok_row, digit0 + 4, tok_col, digit0 + 1, digit0 + 6, tok_nl,
        tok_row, digit0 + 5, tok_col, digit0 + 2, digit0 + 5, tok_nl,
    };
    var out: [32]i32 = undefined;
    const n = numericProgressionDraft(&hist, digit0, &out);
    try std.testing.expect(n >= 12);
    // Next row: "row 6: 36\n"
    try std.testing.expectEqual(tok_row, out[0]);
    try std.testing.expectEqual(digit0 + 6, out[1]);
    try std.testing.expectEqual(tok_col, out[2]);
    try std.testing.expectEqual(digit0 + 3, out[3]);
    try std.testing.expectEqual(digit0 + 6, out[4]);
    try std.testing.expectEqual(tok_nl, out[5]);
    // Following row: "row 7: 49\n"
    try std.testing.expectEqual(tok_row, out[6]);
    try std.testing.expectEqual(digit0 + 7, out[7]);
    try std.testing.expectEqual(tok_col, out[8]);
    try std.testing.expectEqual(digit0 + 4, out[9]);
    try std.testing.expectEqual(digit0 + 9, out[10]);
    try std.testing.expectEqual(tok_nl, out[11]);

    // Early gate skips non-numeric prose tails (0, 1, or 2 digits in last 32 tokens)
    var prose: [128]i32 = undefined;
    for (&prose, 0..) |*t, idx| t.* = @intCast(1000 + idx);
    try std.testing.expectEqual(@as(usize, 0), numericProgressionDraft(&prose, digit0, &out));
    prose[120] = digit0 + 1;
    prose[125] = digit0 + 2;
    try std.testing.expectEqual(@as(usize, 0), numericProgressionDraft(&prose, digit0, &out));

    // Zero-padded degree-1 progression with partial literal tail passes early gate
    const zpad_hist = [_]i32{
        tok_row, digit0 + 0, digit0 + 1, tok_nl,
        tok_row, digit0 + 0, digit0 + 2, tok_nl,
        tok_row, digit0 + 0, digit0 + 3, tok_nl,
        tok_row,
    };
    const nz = numericProgressionDraft(&zpad_hist, digit0, &out);
    try std.testing.expect(nz >= 7);
    try std.testing.expectEqual(digit0 + 0, out[0]);
    try std.testing.expectEqual(digit0 + 4, out[1]);
    try std.testing.expectEqual(tok_nl, out[2]);
    try std.testing.expectEqual(tok_row, out[3]);
    try std.testing.expectEqual(digit0 + 0, out[4]);
    try std.testing.expectEqual(digit0 + 5, out[5]);
    try std.testing.expectEqual(tok_nl, out[6]);

    // Unified-diff shadow transform
    const diff = try shadowUnifiedDiff(std.testing.allocator, "line1\nline2\n", '+');
    defer std.testing.allocator.free(diff);
    try std.testing.expectEqualStrings("+line1\n+line2\n", diff);
}

test "WideVerifyPolicy enforces non-wasteful W=16/32/64 escalation" {
    const pol = WideVerifyPolicy{};
    try std.testing.expectEqual(WideVerifyTier.wide_16, pol.selectTier(15, 10, true));
    try std.testing.expectEqual(WideVerifyTier.wide_16, pol.selectTier(17, 10, true));
    try std.testing.expectEqual(WideVerifyTier.wide_32, pol.selectTier(18, 5, false));
    try std.testing.expectEqual(WideVerifyTier.wide_16, pol.selectTier(21, 4, false));
    try std.testing.expectEqual(WideVerifyTier.wide_32, pol.selectTier(22, 4, false));
    try std.testing.expectEqual(WideVerifyTier.wide_32, pol.selectTier(35, 10, true));
    try std.testing.expectEqual(WideVerifyTier.wide_64, pol.selectTier(36, 5, false));
    try std.testing.expectEqual(WideVerifyTier.wide_64, pol.selectTier(42, 4, false));
}

test "shadowJsonEscape, shadowStripLineNumbers, and detectShadowCues" {
    const alloc = std.testing.allocator;
    const esc = try shadowJsonEscape(alloc, "fn(\"ok\")\n\t\x01");
    defer alloc.free(esc);
    try std.testing.expectEqualStrings("fn(\\\"ok\\\")\\n\\t\\u0001", esc);

    const numbered =
        "101: fn alpha() {\n" ++
        "102:     return 1;\n" ++
        "103: }\n" ++
        "104: fn beta() {\n" ++
        "105:     return 2;\n" ++
        "106: }\n";
    const stripped_opt = try shadowStripLineNumbers(alloc, numbered);
    try std.testing.expect(stripped_opt != null);
    defer alloc.free(stripped_opt.?);
    try std.testing.expect(std.mem.indexOf(u8, stripped_opt.?, "101:") == null);
    try std.testing.expect(std.mem.indexOf(u8, stripped_opt.?, "fn alpha() {\n    return 1;\n") != null);

    const ports = "1: 8080\n2: 8081\n3: 8082\n4: 8083\n5: 8084\n6: 8085\n";
    try std.testing.expect((try shadowStripLineNumbers(alloc, ports)) == null);

    try std.testing.expectEqual(ShadowCueFlags.NONE, detectShadowCues("Plain prose with zero escapes."));
    try std.testing.expect((detectShadowCues("{\"a\":\"x\\\"y\\n") & ShadowCueFlags.JSON) != 0);
    try std.testing.expect((detectShadowCues("@@ -1,2 +1,2 @@\n+line") & ShadowCueFlags.DIFF) != 0);
}

test "expRaceDraw preserves exact marginal probabilities and permutation invariance" {
    const ids = [_]i32{ 10, 20, 30, 40, 50 };
    const probs = [_]f32{ 0.55, 0.25, 0.12, 0.05, 0.03 };
    var counts = [_]u64{ 0, 0, 0, 0, 0 };
    const seed: u64 = 0x20261226DEADBEEF;
    const samples: u64 = 50_000;
    for (0..samples) |pos| {
        const r = expRaceDraw(&ids, &probs, seed, @intCast(pos));
        counts[@intCast(@divExact(r.token_id, 10) - 1)] += 1;
    }
    for (0..5) |i| {
        const emp = @as(f64, @floatFromInt(counts[i])) / @as(f64, @floatFromInt(samples));
        try std.testing.expect(@abs(emp - @as(f64, probs[i])) < 0.008);
    }

    const rev_ids = [_]i32{ 50, 40, 30, 20, 10 };
    const rev_probs = [_]f32{ 0.03, 0.05, 0.12, 0.25, 0.55 };
    for (0..256) |pos| {
        const a = expRaceDraw(&ids, &probs, seed, @intCast(pos));
        const b = expRaceDraw(&rev_ids, &rev_probs, seed, @intCast(pos));
        try std.testing.expectEqual(a.token_id, b.token_id);
    }
}
