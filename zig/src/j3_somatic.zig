// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Opt-in, default-OFF J3 somatic telemetry accumulator.
//
// Computes bounded-memory online logprob-distribution summaries from existing
// Wave 8 top-k logprobs packets (`api_v2.GlimmerTopLogprobsResult`) without
// modifying `libstrata_glimmer_cuda.so` or its 54-symbol C ABI.
//
// Feature alignment:
//   - Per-trajectory fields match `run_hle_diamond.py` / `j6_telemetry.py`:
//       `delta_margin_mean`, `delta_margin_p10`, `fringe_entropy_mean`,
//       `vel_wobble` (null; reserved for future GPU residual velocity hook),
//       `router_jitter` (null; reserved for future GPU MoE router hook),
//       `log_output_tokens` (= log1p(completion_tokens)).
//   - First-token fields match `j3_brier_head.py` (`top_k = 8`):
//       `tok0_delta_margin`, `tok0_fringe_entropy`.
//
// Reference schema for the frozen single-turn J3 MLP (`j3_exp1_direct_mlp.npz`,
// 12 -> 16 -> 1 tanh/sigmoid, calibrated on single-turn cot_decoding_ab
// exp1_records, NOT multi-turn traces):
//   0: mean_lp_answer
//   1: delta_answer
//   2: delta_content
//   3: logit_gap_answer
//   4: logit_gap_content
//   5: tok0_delta_margin
//   6: tok0_fringe_entropy
//   7: log_output_tokens
//   8: log_reasoning_chars
//   9: log_n_answer_tokens
//  10: uniq_4gram
//  11: finish_stop

const std = @import("std");
const api_v2 = @import("glimmer_api_v2_wire.zig");

/// Maximum top-k entries consumed for `fringe_entropy_mean` (`lps[1:16]`),
/// matching `j6_telemetry.py`.
pub const DEFAULT_SOMATIC_TOP_K: u8 = 16;

/// Maximum top-k entries consumed for `tok0_delta_margin` / `tok0_fringe_entropy`,
/// matching `j3_brier_head.py` (`raw_tok0_top8`).
pub const TOK0_FRINGE_TOP_K: usize = 8;

/// Fixed uniform histogram bins over [0.0, 1.0] for bounded-memory p10
/// estimation (1024 * 4 B = 4 KiB stack/inline storage, zero heap allocation).
pub const HIST_BINS: usize = 1024;

/// Exact 12-feature ordering expected by `j3_exp1_direct_mlp.npz`.
pub const J3_EXP1_DIRECT_FEATURES = [_][]const u8{
    "mean_lp_answer",
    "delta_answer",
    "delta_content",
    "logit_gap_answer",
    "logit_gap_content",
    "tok0_delta_margin",
    "tok0_fringe_entropy",
    "log_output_tokens",
    "log_reasoning_chars",
    "log_n_answer_tokens",
    "uniq_4gram",
    "finish_stop",
};

pub const SomaticSnapshot = struct {
    delta_margin_mean: ?f64 = null,
    delta_margin_p10: ?f64 = null,
    fringe_entropy_mean: ?f64 = null,
    tok0_delta_margin: ?f64 = null,
    tok0_fringe_entropy: ?f64 = null,
    /// Reserved for future GPU residual velocity hook (kept null without C ABI change).
    vel_wobble: ?f64 = null,
    /// Reserved for future GPU MoE router jitter hook (kept null without C ABI change).
    router_jitter: ?f64 = null,
    log_output_tokens: f64 = 0.0,
    n_tokens_sampled: u64 = 0,

    pub fn writeJson(self: SomaticSnapshot, writer: anytype) !void {
        try writer.writeAll("{\"delta_margin_mean\":");
        try writeOptFloat(writer, self.delta_margin_mean);
        try writer.writeAll(",\"delta_margin_p10\":");
        try writeOptFloat(writer, self.delta_margin_p10);
        try writer.writeAll(",\"fringe_entropy_mean\":");
        try writeOptFloat(writer, self.fringe_entropy_mean);
        try writer.writeAll(",\"tok0_delta_margin\":");
        try writeOptFloat(writer, self.tok0_delta_margin);
        try writer.writeAll(",\"tok0_fringe_entropy\":");
        try writeOptFloat(writer, self.tok0_fringe_entropy);
        try writer.writeAll(",\"vel_wobble\":");
        try writeOptFloat(writer, self.vel_wobble);
        try writer.writeAll(",\"router_jitter\":");
        try writeOptFloat(writer, self.router_jitter);
        try writer.writeAll(",\"log_output_tokens\":");
        try writeOptFloat(writer, self.log_output_tokens);
        try writer.print(",\"n_tokens_sampled\":{d}}}", .{self.n_tokens_sampled});
    }
};

fn writeOptFloat(writer: anytype, val: ?f64) !void {
    const raw = val orelse {
        try writer.writeAll("null");
        return;
    };
    if (!std.math.isFinite(raw)) {
        try writer.writeAll("null");
        return;
    }
    const clean: f64 = if (raw == 0.0) 0.0 else raw;
    if (clean == @trunc(clean) and @abs(clean) < 1e15) {
        try writer.print("{d:.1}", .{clean});
    } else {
        try writer.print("{d}", .{clean});
    }
}

fn lpToProb(lp: f64) f64 {
    if (!std.math.isFinite(lp)) return 0.0;
    const clamped = std.math.clamp(lp, -745.0, 0.0);
    return @exp(clamped);
}

fn normalizedEntropy(probs: []const f64, denom_floor_len: usize) f64 {
    if (probs.len == 0) return 0.0;
    var sum_p: f64 = 0.0;
    for (probs) |p| sum_p += p;
    if (sum_p <= 1e-12) return 0.0;
    const denom = @log(@as(f64, @floatFromInt(@max(probs.len, denom_floor_len))));
    var ent: f64 = 0.0;
    for (probs) |p| {
        if (p > 1e-12) {
            const pt = p / sum_p;
            ent -= pt * @log(@max(pt, 1e-12));
        }
    }
    return std.math.clamp(ent / denom, 0.0, 1.0);
}

fn extractSortedTopLogprobs(
    pkt: *const api_v2.GlimmerTopLogprobsResult,
    top_k: usize,
    out: *[api_v2.MAX_TOP_LOGPROBS]f64,
) usize {
    const k = @min(top_k, api_v2.MAX_TOP_LOGPROBS);
    var n: usize = 0;
    for (0..k) |j| {
        if (pkt.top_token_ids[j] < 0) break;
        const lp: f64 = @floatCast(pkt.top_logprobs[j]);
        if (!std.math.isFinite(lp)) continue;
        out[n] = lp;
        n += 1;
    }
    // Insertion sort descending (n <= 20).
    var i: usize = 1;
    while (i < n) : (i += 1) {
        const key = out[i];
        var j: usize = i;
        while (j > 0 and out[j - 1] < key) : (j -= 1) {
            out[j] = out[j - 1];
        }
        out[j] = key;
    }
    return n;
}

fn marginToBin(margin: f64) usize {
    const clamped = std.math.clamp(margin, 0.0, 1.0);
    const scaled = @floor(clamped * @as(f64, @floatFromInt(HIST_BINS)));
    if (scaled >= @as(f64, @floatFromInt(HIST_BINS))) return HIST_BINS - 1;
    return @intFromFloat(scaled);
}

/// Fixed-size, zero-allocation online accumulator for per-token somatic signals.
pub const SomaticAccumulator = struct {
    margin_sum: f64 = 0.0,
    margin_count: u64 = 0,
    margin_min: f64 = 1.0,
    margin_max: f64 = 0.0,
    fringe_ent_sum: f64 = 0.0,
    fringe_ent_count: u64 = 0,
    has_tok0: bool = false,
    tok0_delta_margin: ?f64 = null,
    tok0_fringe_entropy: ?f64 = null,
    hist: [HIST_BINS]u32 = [_]u32{0} ** HIST_BINS,
    hist_total: u64 = 0,

    pub fn init() SomaticAccumulator {
        return .{};
    }

    /// Accumulates one token's top-k logprobs packet. Packets with fewer than
    /// 2 valid finite entries are ignored (never imputed as zero).
    pub fn recordPacket(self: *SomaticAccumulator, pkt: *const api_v2.GlimmerTopLogprobsResult, top_k: usize) void {
        var sorted: [api_v2.MAX_TOP_LOGPROBS]f64 = undefined;
        const n = extractSortedTopLogprobs(pkt, top_k, &sorted);
        self.recordSortedLogprobs(sorted[0..n]);
    }

    /// Accumulates already-sorted (descending) finite logprobs for one token.
    pub fn recordSortedLogprobs(self: *SomaticAccumulator, sorted_lps: []const f64) void {
        if (sorted_lps.len < 2) return;
        const p1 = lpToProb(sorted_lps[0]);
        const p2 = lpToProb(sorted_lps[1]);
        const margin = std.math.clamp(p1 - p2, 0.0, 1.0);

        self.margin_sum += margin;
        self.margin_count += 1;
        if (margin < self.margin_min) self.margin_min = margin;
        if (margin > self.margin_max) self.margin_max = margin;
        const bin = marginToBin(margin);
        self.hist[bin] +|= 1;
        self.hist_total += 1;

        var fringe_probs: [api_v2.MAX_TOP_LOGPROBS]f64 = undefined;
        // Mean fringe entropy uses lps[1:16] and requires >= 2 fringe entries, matching j6_telemetry.py.
        const fringe_end = @min(sorted_lps.len, @as(usize, DEFAULT_SOMATIC_TOP_K));
        if (fringe_end >= 3) {
            const fringe_len = fringe_end - 1;
            for (0..fringe_len) |i| {
                fringe_probs[i] = lpToProb(sorted_lps[i + 1]);
            }
            const ent = normalizedEntropy(fringe_probs[0..fringe_len], 2);
            self.fringe_ent_sum += ent;
            self.fringe_ent_count += 1;
        }

        // First-token features match j3_brier_head.py (`top_k = 8`, denom floor 2).
        if (!self.has_tok0) {
            self.has_tok0 = true;
            self.tok0_delta_margin = margin;
            const t0_end = @min(sorted_lps.len, TOK0_FRINGE_TOP_K);
            const t0_len = t0_end - 1;
            for (0..t0_len) |i| {
                fringe_probs[i] = lpToProb(sorted_lps[i + 1]);
            }
            self.tok0_fringe_entropy = normalizedEntropy(fringe_probs[0..t0_len], 2);
        }
    }

    fn quantileFromHist(self: *const SomaticAccumulator, rank_idx: u64) f64 {
        var cum: u64 = 0;
        const denom_bins: f64 = @floatFromInt(HIST_BINS);
        for (self.hist, 0..) |count, b| {
            if (count == 0) continue;
            const next_cum = cum + count;
            if (rank_idx < next_cum) {
                const offset_in_bin = @as(f64, @floatFromInt(rank_idx - cum)) + 0.5;
                const est = (@as(f64, @floatFromInt(b)) + offset_in_bin / @as(f64, @floatFromInt(count))) / denom_bins;
                return std.math.clamp(est, self.margin_min, self.margin_max);
            }
            cum = next_cum;
        }
        return self.margin_max;
    }

    fn computeDeltaMarginP10(self: *const SomaticAccumulator) ?f64 {
        if (self.margin_count == 0) return null;
        if (self.margin_count == 1) return self.margin_min;
        const pos = 0.10 * @as(f64, @floatFromInt(self.margin_count - 1));
        const lo_idx: u64 = @intFromFloat(@floor(pos));
        const hi_idx: u64 = @min(self.margin_count - 1, lo_idx + 1);
        const frac = pos - @floor(pos);
        // Use hist_total guard in case saturating bins ever diverged on extreme synthetic counts.
        const lo_rank = @min(lo_idx, self.hist_total -| 1);
        const hi_rank = @min(hi_idx, self.hist_total -| 1);
        const lo_val = self.quantileFromHist(lo_rank);
        const hi_val = self.quantileFromHist(hi_rank);
        return lo_val * (1.0 - frac) + hi_val * frac;
    }

    pub fn finalize(self: *const SomaticAccumulator, completion_tokens: usize) SomaticSnapshot {
        return .{
            .delta_margin_mean = if (self.margin_count > 0)
                self.margin_sum / @as(f64, @floatFromInt(self.margin_count))
            else
                null,
            .delta_margin_p10 = self.computeDeltaMarginP10(),
            .fringe_entropy_mean = if (self.fringe_ent_count > 0)
                self.fringe_ent_sum / @as(f64, @floatFromInt(self.fringe_ent_count))
            else
                null,
            .tok0_delta_margin = self.tok0_delta_margin,
            .tok0_fringe_entropy = self.tok0_fringe_entropy,
            .vel_wobble = null,
            .router_jitter = null,
            .log_output_tokens = std.math.log1p(@as(f64, @floatFromInt(completion_tokens))),
            .n_tokens_sampled = self.margin_count,
        };
    }
};

// =============================================================================
// Unit Tests
// =============================================================================

fn makeTestPacket(lps: []const f32) api_v2.GlimmerTopLogprobsResult {
    var pkt = api_v2.GlimmerTopLogprobsResult{
        .chosen_token_id = 0,
        .chosen_logprob = if (lps.len > 0) lps[0] else 0.0,
        .top_token_ids = [_]i32{-1} ** api_v2.MAX_TOP_LOGPROBS,
        .top_logprobs = [_]f32{0.0} ** api_v2.MAX_TOP_LOGPROBS,
    };
    for (lps, 0..) |lp, i| {
        if (i >= api_v2.MAX_TOP_LOGPROBS) break;
        pkt.top_token_ids[i] = @intCast(i + 1);
        pkt.top_logprobs[i] = lp;
    }
    return pkt;
}

test "j3_somatic: empty accumulator fails closed with nulls" {
    const acc = SomaticAccumulator.init();
    const snap = acc.finalize(50);
    try std.testing.expect(snap.delta_margin_mean == null);
    try std.testing.expect(snap.delta_margin_p10 == null);
    try std.testing.expect(snap.fringe_entropy_mean == null);
    try std.testing.expect(snap.tok0_delta_margin == null);
    try std.testing.expect(snap.tok0_fringe_entropy == null);
    try std.testing.expect(snap.vel_wobble == null);
    try std.testing.expect(snap.router_jitter == null);
    try std.testing.expectApproxEqRel(std.math.log1p(@as(f64, 50.0)), snap.log_output_tokens, 1e-12);
    try std.testing.expectEqual(@as(u64, 0), snap.n_tokens_sampled);

    var buf = std.ArrayList(u8).init(std.testing.allocator);
    defer buf.deinit();
    try snap.writeJson(buf.writer());
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, buf.items, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try std.testing.expect(obj.get("delta_margin_mean").? == .null);
    try std.testing.expect(obj.get("delta_margin_p10").? == .null);
    try std.testing.expect(obj.get("fringe_entropy_mean").? == .null);
    try std.testing.expect(obj.get("tok0_delta_margin").? == .null);
    try std.testing.expect(obj.get("tok0_fringe_entropy").? == .null);
    try std.testing.expect(obj.get("vel_wobble").? == .null);
    try std.testing.expect(obj.get("router_jitter").? == .null);
    try std.testing.expectEqual(@as(i64, 0), obj.get("n_tokens_sampled").?.integer);
}

test "j3_somatic: matches j6_telemetry and j3_brier_head math on unsorted packets" {
    var acc = SomaticAccumulator.init();

    // Unsorted packet 0 matching test_harness_v2.py values: [-0.1, -2.5, -3.2, -3.8]
    const pkt0 = makeTestPacket(&.{ -3.2, -0.1, -3.8, -2.5 });
    // Packet 1 matching test_harness_v2.py values: [-0.5, -1.2, -2.0]
    const pkt1 = makeTestPacket(&.{ -0.5, -2.0, -1.2 });

    acc.recordPacket(&pkt0, DEFAULT_SOMATIC_TOP_K);
    acc.recordPacket(&pkt1, DEFAULT_SOMATIC_TOP_K);

    const snap = acc.finalize(2);
    const m0 = @exp(@as(f64, @as(f32, -0.1))) - @exp(@as(f64, @as(f32, -2.5)));
    const m1 = @exp(@as(f64, @as(f32, -0.5))) - @exp(@as(f64, @as(f32, -1.2)));
    const expected_mean = 0.5 * (m0 + m1);
    const expected_p10 = @min(m0, m1) + 0.10 * @abs(m0 - m1);

    try std.testing.expectApproxEqAbs(expected_mean, snap.delta_margin_mean.?, 1e-12);
    try std.testing.expectApproxEqAbs(expected_p10, snap.delta_margin_p10.?, 2.0 / @as(f64, @floatFromInt(HIST_BINS)));
    try std.testing.expectApproxEqAbs(m0, snap.tok0_delta_margin.?, 1e-12);
    try std.testing.expect(snap.fringe_entropy_mean.? > 0.0 and snap.fringe_entropy_mean.? <= 1.0);
    try std.testing.expect(snap.tok0_fringe_entropy.? > 0.0 and snap.tok0_fringe_entropy.? <= 1.0);
    try std.testing.expectEqual(@as(u64, 2), snap.n_tokens_sampled);
    try std.testing.expectApproxEqRel(std.math.log1p(@as(f64, 2.0)), snap.log_output_tokens, 1e-12);
}

test "j3_somatic: top_k=2 computes margin and tok0 entropy=0 while mean fringe entropy stays null" {
    var acc = SomaticAccumulator.init();
    const pkt = makeTestPacket(&.{ -0.2, -2.0 });
    acc.recordPacket(&pkt, DEFAULT_SOMATIC_TOP_K);
    const snap = acc.finalize(1);

    const expected_m = @exp(@as(f64, @as(f32, -0.2))) - @exp(@as(f64, @as(f32, -2.0)));
    try std.testing.expectApproxEqAbs(expected_m, snap.delta_margin_mean.?, 1e-12);
    try std.testing.expectApproxEqAbs(expected_m, snap.delta_margin_p10.?, 1e-12);
    try std.testing.expect(snap.fringe_entropy_mean == null);
    try std.testing.expectApproxEqAbs(expected_m, snap.tok0_delta_margin.?, 1e-12);
    try std.testing.expectEqual(@as(f64, 0.0), snap.tok0_fringe_entropy.?);
}

test "j3_somatic: uniform fringe has entropy 1.0 and degenerate/non-finite entries are ignored" {
    var acc = SomaticAccumulator.init();
    // Single valid entry + NaN/Inf must be skipped completely.
    var bad = makeTestPacket(&.{ -0.1, std.math.nan(f32), -std.math.inf(f32) });
    acc.recordPacket(&bad, DEFAULT_SOMATIC_TOP_K);
    try std.testing.expectEqual(@as(u64, 0), acc.margin_count);
    try std.testing.expect(!acc.has_tok0);

    // Uniform 4-way fringe -> normalized entropy == 1.0.
    const uniform_pkt = makeTestPacket(&.{ -0.1, -2.0, -2.0, -2.0, -2.0 });
    acc.recordPacket(&uniform_pkt, DEFAULT_SOMATIC_TOP_K);
    const snap = acc.finalize(1);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), snap.fringe_entropy_mean.?, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), snap.tok0_fringe_entropy.?, 1e-12);

    // Verify top_k=16 cap for fringe_entropy_mean and top_k=8 cap for tok0_fringe_entropy
    // even when 20 packets are passed (tail entries at indices 16..19 are excluded).
    var acc2 = SomaticAccumulator.init();
    var lps20: [20]f32 = undefined;
    lps20[0] = -0.5;
    for (1..20) |i| {
        lps20[i] = if (i < 16) -2.0 else -10.0;
    }
    const pkt20 = makeTestPacket(&lps20);
    acc2.recordPacket(&pkt20, api_v2.MAX_TOP_LOGPROBS);
    const snap2 = acc2.finalize(1);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), snap2.fringe_entropy_mean.?, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), snap2.tok0_fringe_entropy.?, 1e-12);
}

test "j3_somatic: bounded histogram p10 tracks uniform distribution over 1000 samples" {
    var acc = SomaticAccumulator.init();
    // Feed margins k / 999 for k in 0..1000 via sorted logprobs [log(m), -745].
    const n_samples: usize = 1000;
    for (0..n_samples) |k| {
        const m = @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(n_samples - 1));
        const lp1 = if (m <= 0.0) -745.0 else @log(m);
        acc.recordSortedLogprobs(&.{ lp1, -745.0 });
    }
    const snap = acc.finalize(n_samples);
    try std.testing.expectEqual(@as(u64, n_samples), snap.n_tokens_sampled);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), snap.delta_margin_mean.?, 2e-3);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), snap.delta_margin_p10.?, 2e-3);
}

test "j3_somatic: J3_EXP1_DIRECT_FEATURES matches j3_exp1_direct_mlp.npz schema ordering" {
    const expected = [_][]const u8{
        "mean_lp_answer",
        "delta_answer",
        "delta_content",
        "logit_gap_answer",
        "logit_gap_content",
        "tok0_delta_margin",
        "tok0_fringe_entropy",
        "log_output_tokens",
        "log_reasoning_chars",
        "log_n_answer_tokens",
        "uniq_4gram",
        "finish_stop",
    };
    try std.testing.expectEqual(expected.len, J3_EXP1_DIRECT_FEATURES.len);
    for (expected, J3_EXP1_DIRECT_FEATURES) |a, b| {
        try std.testing.expectEqualStrings(a, b);
    }
}
