// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// ir_boundary_cut.zig -- Zero-Embedder Pre-RoPE IR Key Semantic Boundary Detector
// =============================================================================
// Opt-in (:8086 only, default OFF = 0-bit diff on :8085 lossless) sliding-window
// semantic boundary detector for ORB1 Era Compaction and Qwen/Glimmer live-tail
// chunking.
//
// Algorithm:
//   - Maintains two adjacent sliding window sums over d_IR-dimensional vectors:
//       K_prev = sum_{j = t-2w}^{t-w-1} k_j
//       K_curr = sum_{j = t-w}^{t-1}    k_j
//   - Computes finite-safe cosine similarity:
//       rho_t = <K_prev, K_curr> / (||K_prev||_2 * ||K_curr||_2 + eps)
//   - Maintains online Welford running mean mu_t and sample std sigma_t over
//     prior cosine observations (n_obs).
//   - Emits a boundary cut at step t iff:
//       delta_t >= max_seg
//       OR (delta_t >= min_seg AND n_{t-1} >= 4 AND rho_t < mu_{t-1} - z_cut * max(sigma_{t-1}, sigma_floor))
//     resetting delta_t = 0 on cut.
//
// Dual input paths:
//   1. `pushIrKey(key_ir)`: consumes GPU-streamed pre-RoPE IR key vectors directly
//      (zero external embedder calls).
//   2. `pushTokenId(tok_id)` / `segmentTokenStream` / `segmentTextBytes`:
//      deterministic zero-embedder fallback via seeded signed-hash Rademacher
//      projection (`dim = 64`) of token IDs or lightweight lexical/byte n-grams.
// =============================================================================

const std = @import("std");
const http_common = @import("server_http_common.zig");

pub const MAX_IR_DIM: usize = 128;
pub const DEFAULT_FALLBACK_DIM: usize = 64;
pub const DEFAULT_WINDOW_W: usize = 16;
pub const MAX_WINDOW_W: usize = 256;
pub const DEFAULT_MIN_SEG: usize = 64;
pub const DEFAULT_MAX_SEG: usize = 1024;
pub const MAX_SEG_LIMIT: usize = 65_536;
pub const DEFAULT_Z_CUT: f32 = 1.5;
pub const MIN_WELFORD_OBS: u64 = 4;
pub const COSINE_EPS: f64 = 1.0e-8;
/// Tiny floor on `sigma_{t-1}` preventing floating-point ULP rounding noise from
/// firing false semantic cuts on mathematically constant-topic streams.
const SIGMA_NOISE_FLOOR: f64 = 1.0e-5;
/// Periodic exact sum recompute interval eliminating cumulative f64 drift on 1T+ streams.
const RECOMPUTE_INTERVAL: u64 = 1024;

pub const IrBoundaryError = error{
    InvalidIrDim,
    InvalidWindowWidth,
    InvalidMinSeg,
    InvalidMaxSeg,
    InvalidZCut,
    OutOfMemory,
};

pub const IrBoundaryConfig = struct {
    /// Strictly opt-in; default OFF guarantees 0-bit diff on :8085 lossless and default :8086.
    enabled: bool = false,
    /// Dimension of pre-RoPE IR key digests (`1..=128`; default 64 for fallback projection).
    dim: usize = DEFAULT_FALLBACK_DIM,
    /// Half-window length `w` (compares adjacent `[t-2w, t-w)` vs `[t-w, t)`).
    window_w: usize = DEFAULT_WINDOW_W,
    /// Minimum segment length `L_min_seg` before a semantic dip may trigger a cut.
    min_seg: usize = DEFAULT_MIN_SEG,
    /// Hard maximum segment length `L_max_seg` guaranteeing bounded chunk sizes.
    max_seg: usize = DEFAULT_MAX_SEG,
    /// Z-score drop threshold `z_c` below running mean `mu_{t-1}`.
    z_cut: f32 = DEFAULT_Z_CUT,

    pub fn validate(self: IrBoundaryConfig) IrBoundaryError!IrBoundaryConfig {
        if (self.dim == 0 or self.dim > MAX_IR_DIM) return error.InvalidIrDim;
        if (self.window_w == 0 or self.window_w > MAX_WINDOW_W) return error.InvalidWindowWidth;
        if (self.min_seg == 0 or self.min_seg > MAX_SEG_LIMIT) return error.InvalidMinSeg;
        if (self.max_seg < self.min_seg or self.max_seg > MAX_SEG_LIMIT) return error.InvalidMaxSeg;
        if (!std.math.isFinite(self.z_cut) or self.z_cut <= 0.0) return error.InvalidZCut;
        return self;
    }
};

/// Loads opt-in IR boundary config from environment variables:
///   - `STRATA_ORB1_IR_CUT`         (bool, default `false`)
///   - `STRATA_ORB1_IR_CUT_W`       (int, default `16`, clamped `[1, 256]`)
///   - `STRATA_ORB1_IR_CUT_MIN_SEG` (int, default `64`, clamped `[1, 65536]`)
///   - `STRATA_ORB1_IR_CUT_MAX_SEG` (int, default `1024`, clamped `[min_seg, 65536]`)
///   - `STRATA_ORB1_IR_CUT_Z`       (float, default `1.5`, clamped `[0.1, 10.0]`)
///
/// Strictly `:8086`-only: when `is_lossy_tier == false` (`:8085` lossless), ALWAYS
/// returns `.{ .enabled = false }` regardless of environment variables!
pub fn configFromEnv(is_lossy_tier: bool) IrBoundaryConfig {
    if (!is_lossy_tier) return .{ .enabled = false };
    const enabled = http_common.envBool("STRATA_ORB1_IR_CUT", false);
    const raw_w = http_common.envI32("STRATA_ORB1_IR_CUT_W", @intCast(DEFAULT_WINDOW_W));
    const raw_min = http_common.envI32("STRATA_ORB1_IR_CUT_MIN_SEG", @intCast(DEFAULT_MIN_SEG));
    const raw_max = http_common.envI32("STRATA_ORB1_IR_CUT_MAX_SEG", @intCast(DEFAULT_MAX_SEG));
    const raw_z = http_common.envF32("STRATA_ORB1_IR_CUT_Z", DEFAULT_Z_CUT);
    return sanitizeConfig(is_lossy_tier, enabled, raw_w, raw_min, raw_max, raw_z);
}

/// Pure deterministic config sanitizer (unit-testable without mutating process env).
pub fn sanitizeConfig(
    is_lossy_tier: bool,
    enabled: bool,
    raw_w: i32,
    raw_min_seg: i32,
    raw_max_seg: i32,
    raw_z: f32,
) IrBoundaryConfig {
    if (!is_lossy_tier) return .{ .enabled = false };
    const w: usize = @intCast(std.math.clamp(raw_w, 1, @as(i32, @intCast(MAX_WINDOW_W))));
    const min_seg: usize = @intCast(std.math.clamp(raw_min_seg, 1, @as(i32, @intCast(MAX_SEG_LIMIT))));
    const max_seg: usize = @intCast(std.math.clamp(raw_max_seg, @as(i32, @intCast(min_seg)), @as(i32, @intCast(MAX_SEG_LIMIT))));
    const z_cut: f32 = if (std.math.isFinite(raw_z) and raw_z > 0.0)
        std.math.clamp(raw_z, 0.1, 10.0)
    else
        DEFAULT_Z_CUT;
    return .{
        .enabled = enabled,
        .dim = DEFAULT_FALLBACK_DIM,
        .window_w = w,
        .min_seg = min_seg,
        .max_seg = max_seg,
        .z_cut = z_cut,
    };
}

pub const CutReason = enum(u8) {
    none = 0,
    semantic_dip = 1,
    max_seg = 2,
    eof = 3,
};

pub const CutDecision = struct {
    cut: bool = false,
    reason: CutReason = .none,
    rho: f64 = 0.0,
    mu_prev: f64 = 0.0,
    sigma_prev: f64 = 0.0,
    n_obs_prev: u64 = 0,
    seg_len_before_cut: usize = 0,
    invalid_input: bool = false,
};

pub const SegmentSpan = struct {
    start: usize,
    end: usize,
    reason: CutReason,
};

pub const SegmentationResult = struct {
    segments: []SegmentSpan,
    semantic_cuts: u64 = 0,
    max_seg_cuts: u64 = 0,

    pub fn deinit(self: *SegmentationResult, allocator: std.mem.Allocator) void {
        if (self.segments.len > 0) allocator.free(self.segments);
        self.segments = &.{};
    }
};

/// Seeded SplitMix64 mixing function for deterministic zero-embedder Rademacher hashes.
inline fn splitMix64(x_in: u64) u64 {
    var z = x_in +% 0x9E37_79B9_7F4A_7C15;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    return z ^ (z >> 31);
}

/// Deterministic signed-hash Rademacher projection of an arbitrary 64-bit hash into
/// `out` with exact unit L2 norm (`+/- 1 / sqrt(dim)`).
pub fn projectHashRademacher(key_hash: u64, out: []f32) void {
    if (out.len == 0) return;
    const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(out.len))));
    var word: u64 = 0;
    for (out, 0..) |*dst, i| {
        const bit_idx: u6 = @intCast(i & 63);
        if (bit_idx == 0) {
            const chunk: u64 = @intCast(i >> 6);
            word = splitMix64(key_hash ^ (0x517C_C1B7_2722_0A95 +% chunk *% 0x9E37_79B9_7F4A_7C15));
        }
        const bit: u1 = @truncate(word >> bit_idx);
        dst.* = if (bit == 1) scale else -scale;
    }
}

/// Deterministic signed-hash Rademacher projection for a token ID (`dim <= 128`).
pub fn projectTokenIdRademacher(tok_id: i32, out: []f32) void {
    const raw_u64: u64 = @as(u32, @bitCast(tok_id));
    projectHashRademacher(raw_u64, out);
}

/// Lightweight case-folded FNV-1a 64-bit hash for lexical words / byte n-grams.
fn hashTokenSliceFnv1a(slice: []const u8) u64 {
    var h: u64 = 0xCBF2_9CE4_8422_2325;
    for (slice) |b| {
        const c = std.ascii.toLower(b);
        h ^= @as(u64, c);
        h *%= 0x0000_0100_0000_01B3;
    }
    return h;
}

/// Online sliding-window pre-RoPE IR-key semantic boundary detector.
pub const IrBoundaryDetector = struct {
    allocator: std.mem.Allocator,
    cfg: IrBoundaryConfig,
    /// Circular ring of `2 * cfg.window_w` vectors, each of length `cfg.dim`.
    ring: []f32,
    sum_prev: [MAX_IR_DIM]f64 = [_]f64{0.0} ** MAX_IR_DIM,
    sum_curr: [MAX_IR_DIM]f64 = [_]f64{0.0} ** MAX_IR_DIM,
    /// Number of valid finite vectors ingested into the sliding ring.
    valid_count: u64 = 0,
    /// Steps since last cut (`Delta_t`).
    seg_len: usize = 0,
    /// Welford online statistics over observed cosine similarities `rho_t`.
    n_obs: u64 = 0,
    mean_rho: f64 = 0.0,
    m2_rho: f64 = 0.0,
    /// Cumulative telemetry counters.
    semantic_cuts: u64 = 0,
    max_seg_cuts: u64 = 0,
    invalid_inputs: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, cfg_in: IrBoundaryConfig) IrBoundaryError!IrBoundaryDetector {
        const cfg = try cfg_in.validate();
        const ring_elems = (2 * cfg.window_w) * cfg.dim;
        const ring = try allocator.alloc(f32, ring_elems);
        @memset(ring, 0.0);
        return .{
            .allocator = allocator,
            .cfg = cfg,
            .ring = ring,
        };
    }

    pub fn deinit(self: *IrBoundaryDetector) void {
        self.allocator.free(self.ring);
        self.ring = &.{};
    }

    pub fn reset(self: *IrBoundaryDetector) void {
        @memset(self.ring, 0.0);
        @memset(&self.sum_prev, 0.0);
        @memset(&self.sum_curr, 0.0);
        self.valid_count = 0;
        self.seg_len = 0;
        self.n_obs = 0;
        self.mean_rho = 0.0;
        self.m2_rho = 0.0;
        self.semantic_cuts = 0;
        self.max_seg_cuts = 0;
        self.invalid_inputs = 0;
    }

    pub fn currentStd(self: *const IrBoundaryDetector) f64 {
        if (self.n_obs < 2) return 0.0;
        const denom: f64 = @floatFromInt(self.n_obs - 1);
        const variance = @max(0.0, self.m2_rho / denom);
        return @sqrt(variance);
    }

    fn recomputeWindowSumsFromRing(self: *IrBoundaryDetector) void {
        const w = self.cfg.window_w;
        const d = self.cfg.dim;
        const ring_len = 2 * w;
        @memset(self.sum_prev[0..d], 0.0);
        @memset(self.sum_curr[0..d], 0.0);
        if (self.valid_count < ring_len) return;
        const base = self.valid_count - ring_len;
        for (0..w) |k| {
            const p_slot: usize = @intCast((base + k) % ring_len);
            const c_slot: usize = @intCast((base + w + k) % ring_len);
            const p_vec = self.ring[p_slot * d .. (p_slot + 1) * d];
            const c_vec = self.ring[c_slot * d .. (c_slot + 1) * d];
            for (0..d) |i| {
                self.sum_prev[i] += @as(f64, p_vec[i]);
                self.sum_curr[i] += @as(f64, c_vec[i]);
            }
        }
    }

    /// Consumes one pre-RoPE IR key vector (`key_ir.len == cfg.dim`) and evaluates the
    /// sliding-window semantic boundary rule. Fail-closed on dimension mismatch, NaN, or Inf:
    /// invalid vectors never corrupt Welford statistics or window sums and only advance
    /// `seg_len` up to `max_seg`.
    pub fn pushIrKey(self: *IrBoundaryDetector, key_ir: []const f32) CutDecision {
        const d = self.cfg.dim;
        const w = self.cfg.window_w;
        const ring_len = 2 * w;

        self.seg_len += 1;
        const seg_before = self.seg_len;

        // Fail-closed validation: dimension mismatch or non-finite element
        var valid = (key_ir.len == d);
        if (valid) {
            for (key_ir) |v| {
                if (!std.math.isFinite(v)) {
                    valid = false;
                    break;
                }
            }
        }
        if (!valid) {
            self.invalid_inputs += 1;
            const mu_prev = self.mean_rho;
            const sigma_prev = self.currentStd();
            const n_prev = self.n_obs;
            if (self.seg_len >= self.cfg.max_seg) {
                self.seg_len = 0;
                self.max_seg_cuts += 1;
                return .{
                    .cut = true,
                    .reason = .max_seg,
                    .rho = 0.0,
                    .mu_prev = mu_prev,
                    .sigma_prev = sigma_prev,
                    .n_obs_prev = n_prev,
                    .seg_len_before_cut = seg_before,
                    .invalid_input = true,
                };
            }
            return .{
                .cut = false,
                .reason = .none,
                .rho = 0.0,
                .mu_prev = mu_prev,
                .sigma_prev = sigma_prev,
                .n_obs_prev = n_prev,
                .seg_len_before_cut = seg_before,
                .invalid_input = true,
            };
        }

        // Update adjacent window sums in O(d)
        const slot: usize = @intCast(self.valid_count % ring_len);
        const slot_slice = self.ring[slot * d .. (slot + 1) * d];
        if (self.valid_count < w) {
            for (0..d) |i| {
                self.sum_curr[i] += @as(f64, key_ir[i]);
            }
        } else if (self.valid_count < ring_len) {
            const mid_slot: usize = @intCast((self.valid_count - w) % ring_len);
            const mid_slice = self.ring[mid_slot * d .. (mid_slot + 1) * d];
            for (0..d) |i| {
                const mv: f64 = mid_slice[i];
                const kv: f64 = key_ir[i];
                self.sum_prev[i] += mv;
                self.sum_curr[i] += kv - mv;
            }
        } else {
            const mid_slot: usize = @intCast((self.valid_count - w) % ring_len);
            const mid_slice = self.ring[mid_slot * d .. (mid_slot + 1) * d];
            for (0..d) |i| {
                const old_p: f64 = slot_slice[i];
                const mv: f64 = mid_slice[i];
                const kv: f64 = key_ir[i];
                self.sum_prev[i] += mv - old_p;
                self.sum_curr[i] += kv - mv;
            }
        }
        @memcpy(slot_slice, key_ir);
        self.valid_count += 1;

        if (self.valid_count >= ring_len and (self.valid_count % RECOMPUTE_INTERVAL) == 0) {
            self.recomputeWindowSumsFromRing();
        }

        const mu_prev = self.mean_rho;
        const sigma_prev = self.currentStd();
        const n_prev = self.n_obs;

        var rho: f64 = 0.0;
        var rho_valid = false;
        if (self.valid_count >= ring_len) {
            var dot: f64 = 0.0;
            var n_prev_sq: f64 = 0.0;
            var n_curr_sq: f64 = 0.0;
            for (0..d) |i| {
                const p = self.sum_prev[i];
                const c = self.sum_curr[i];
                dot += p * c;
                n_prev_sq += p * p;
                n_curr_sq += c * c;
            }
            if (n_prev_sq > 1.0e-16 and n_curr_sq > 1.0e-16 and
                std.math.isFinite(dot) and std.math.isFinite(n_prev_sq) and std.math.isFinite(n_curr_sq))
            {
                const denom = @sqrt(n_prev_sq) * @sqrt(n_curr_sq) + COSINE_EPS;
                rho = std.math.clamp(dot / denom, -1.0, 1.0);
                rho_valid = std.math.isFinite(rho);
            }
        }

        // Evaluate boundary rule BEFORE folding rho_t into Welford (uses mu_{t-1}, sigma_{t-1}, n_{t-1})
        const eff_sigma = @max(sigma_prev, SIGMA_NOISE_FLOOR);
        const z_thresh = mu_prev - @as(f64, self.cfg.z_cut) * eff_sigma;
        const semantic_hit = rho_valid and
            (self.seg_len >= self.cfg.min_seg) and
            (n_prev >= MIN_WELFORD_OBS) and
            (rho < z_thresh);
        const max_hit = self.seg_len >= self.cfg.max_seg;

        // Online Welford update on valid finite cosine observations
        if (rho_valid) {
            self.n_obs += 1;
            const n_f: f64 = @floatFromInt(self.n_obs);
            const delta = rho - self.mean_rho;
            self.mean_rho += delta / n_f;
            const delta2 = rho - self.mean_rho;
            self.m2_rho += delta * delta2;
        }

        if (semantic_hit) {
            self.seg_len = 0;
            self.semantic_cuts += 1;
            return .{
                .cut = true,
                .reason = .semantic_dip,
                .rho = rho,
                .mu_prev = mu_prev,
                .sigma_prev = sigma_prev,
                .n_obs_prev = n_prev,
                .seg_len_before_cut = seg_before,
            };
        }
        if (max_hit) {
            self.seg_len = 0;
            self.max_seg_cuts += 1;
            return .{
                .cut = true,
                .reason = .max_seg,
                .rho = rho,
                .mu_prev = mu_prev,
                .sigma_prev = sigma_prev,
                .n_obs_prev = n_prev,
                .seg_len_before_cut = seg_before,
            };
        }
        return .{
            .cut = false,
            .reason = .none,
            .rho = rho,
            .mu_prev = mu_prev,
            .sigma_prev = sigma_prev,
            .n_obs_prev = n_prev,
            .seg_len_before_cut = seg_before,
        };
    }

    /// Zero-embedder fallback: projects `tok_id` deterministically via seeded Rademacher
    /// hash into `cfg.dim` floats and evaluates the boundary detector.
    pub fn pushTokenId(self: *IrBoundaryDetector, tok_id: i32) CutDecision {
        var proj: [MAX_IR_DIM]f32 = undefined;
        projectTokenIdRademacher(tok_id, proj[0..self.cfg.dim]);
        return self.pushIrKey(proj[0..self.cfg.dim]);
    }

    /// Zero-embedder fallback for arbitrary hashed lexical/byte unit.
    pub fn pushUnitHash(self: *IrBoundaryDetector, unit_hash: u64) CutDecision {
        var proj: [MAX_IR_DIM]f32 = undefined;
        projectHashRademacher(unit_hash, proj[0..self.cfg.dim]);
        return self.pushIrKey(proj[0..self.cfg.dim]);
    }
};

/// Segments a stream of GPU-exported pre-RoPE IR key vectors into contiguous index spans
/// `[start, end)`. Returns a single full span when `cfg.enabled == false`.
pub fn segmentIrKeyStream(
    allocator: std.mem.Allocator,
    keys: []const []const f32,
    cfg: IrBoundaryConfig,
) IrBoundaryError!SegmentationResult {
    if (keys.len == 0) {
        return .{ .segments = try allocator.alloc(SegmentSpan, 0) };
    }
    if (!cfg.enabled) {
        const one = try allocator.alloc(SegmentSpan, 1);
        one[0] = .{ .start = 0, .end = keys.len, .reason = .eof };
        return .{ .segments = one };
    }
    var det = try IrBoundaryDetector.init(allocator, cfg);
    defer det.deinit();

    var segs = std.ArrayList(SegmentSpan).init(allocator);
    errdefer segs.deinit();

    var seg_start: usize = 0;
    for (keys, 0..) |k, idx| {
        const dec = det.pushIrKey(k);
        if (dec.cut) {
            const cut_end = idx + 1;
            if (cut_end > seg_start) {
                try segs.append(.{
                    .start = seg_start,
                    .end = cut_end,
                    .reason = dec.reason,
                });
                seg_start = cut_end;
            }
        }
    }
    if (seg_start < keys.len) {
        try segs.append(.{
            .start = seg_start,
            .end = keys.len,
            .reason = .eof,
        });
    }
    return .{
        .segments = try segs.toOwnedSlice(),
        .semantic_cuts = det.semantic_cuts,
        .max_seg_cuts = det.max_seg_cuts,
    };
}

/// Segments a token-ID stream using deterministic zero-embedder Rademacher projections.
/// Returns a single full span `[0, tokens.len)` when `cfg.enabled == false`.
pub fn segmentTokenStream(
    allocator: std.mem.Allocator,
    tokens: []const i32,
    cfg: IrBoundaryConfig,
) IrBoundaryError!SegmentationResult {
    if (tokens.len == 0) {
        return .{ .segments = try allocator.alloc(SegmentSpan, 0) };
    }
    if (!cfg.enabled) {
        const one = try allocator.alloc(SegmentSpan, 1);
        one[0] = .{ .start = 0, .end = tokens.len, .reason = .eof };
        return .{ .segments = one };
    }
    var det = try IrBoundaryDetector.init(allocator, cfg);
    defer det.deinit();

    var segs = std.ArrayList(SegmentSpan).init(allocator);
    errdefer segs.deinit();

    var seg_start: usize = 0;
    for (tokens, 0..) |tid, idx| {
        const dec = det.pushTokenId(tid);
        if (dec.cut) {
            const cut_end = idx + 1;
            if (cut_end > seg_start) {
                try segs.append(.{
                    .start = seg_start,
                    .end = cut_end,
                    .reason = dec.reason,
                });
                seg_start = cut_end;
            }
        }
    }
    if (seg_start < tokens.len) {
        try segs.append(.{
            .start = seg_start,
            .end = tokens.len,
            .reason = .eof,
        });
    }
    return .{
        .segments = try segs.toOwnedSlice(),
        .semantic_cuts = det.semantic_cuts,
        .max_seg_cuts = det.max_seg_cuts,
    };
}

pub fn isLexicalWordByte(b: u8) bool {
    return std.ascii.isAlphanumeric(b) or b == '_';
}

pub const LexicalUnit = struct {
    start: usize,
    end: usize,
    hash: u64,
};

/// Shared deterministic zero-embedder lexical tokenizer used by both `segmentTextBytes`
/// and `OrbitalSession.planEraSemanticBoundaries`. Splits ASCII `[A-Za-z0-9_]` words and
/// falls back to UTF-8-aligned <=4-byte chunks for punctuation/non-ASCII runs, returning
/// each unit's byte span and case-folded FNV-1a hash.
pub fn nextLexicalUnit(text: []const u8, pos_io: *usize) ?LexicalUnit {
    var pos = pos_io.*;
    while (pos < text.len and std.ascii.isWhitespace(text[pos])) : (pos += 1) {}
    if (pos >= text.len) {
        pos_io.* = pos;
        return null;
    }
    const unit_start = pos;
    if (isLexicalWordByte(text[pos])) {
        while (pos < text.len and isLexicalWordByte(text[pos])) : (pos += 1) {}
    } else {
        const target = @min(text.len, pos + 4);
        pos += 1;
        while (pos < target and !std.ascii.isWhitespace(text[pos]) and !isLexicalWordByte(text[pos])) : (pos += 1) {}
        while (pos < text.len and (text[pos] & 0xC0) == 0x80) : (pos += 1) {}
    }
    pos_io.* = pos;
    const unit = text[unit_start..pos];
    return .{
        .start = unit_start,
        .end = pos,
        .hash = hashTokenSliceFnv1a(unit),
    };
}

/// Segments raw UTF-8 text bytes into byte spans `[start, end)` at detected zero-embedder
/// topic boundaries (word/4-byte-chunk Rademacher projection). Always aligns cuts cleanly
/// to token/UTF-8 boundaries. Returns a single span `[0, text.len)` when `cfg.enabled == false`.
pub fn segmentTextBytes(
    allocator: std.mem.Allocator,
    text: []const u8,
    cfg: IrBoundaryConfig,
) IrBoundaryError!SegmentationResult {
    if (text.len == 0) {
        return .{ .segments = try allocator.alloc(SegmentSpan, 0) };
    }
    if (!cfg.enabled) {
        const one = try allocator.alloc(SegmentSpan, 1);
        one[0] = .{ .start = 0, .end = text.len, .reason = .eof };
        return .{ .segments = one };
    }
    var det = try IrBoundaryDetector.init(allocator, cfg);
    defer det.deinit();

    var segs = std.ArrayList(SegmentSpan).init(allocator);
    errdefer segs.deinit();

    var seg_start_byte: usize = 0;
    var pos: usize = 0;
    while (nextLexicalUnit(text, &pos)) |u| {
        const dec = det.pushUnitHash(u.hash);
        if (dec.cut) {
            // Advance past any immediately following spaces/tabs so next segment starts cleanly
            var cut_byte = u.end;
            while (cut_byte < text.len and (text[cut_byte] == ' ' or text[cut_byte] == '\t')) : (cut_byte += 1) {}
            if (cut_byte > seg_start_byte) {
                try segs.append(.{
                    .start = seg_start_byte,
                    .end = cut_byte,
                    .reason = dec.reason,
                });
                seg_start_byte = cut_byte;
                pos = cut_byte;
            }
        }
    }
    if (seg_start_byte < text.len) {
        try segs.append(.{
            .start = seg_start_byte,
            .end = text.len,
            .reason = .eof,
        });
    }
    return .{
        .segments = try segs.toOwnedSlice(),
        .semantic_cuts = det.semantic_cuts,
        .max_seg_cuts = det.max_seg_cuts,
    };
}

// =============================================================================
// Unit Tests
// =============================================================================

test "ir_boundary_cut: two-topic orthogonal IR key stream fires exact semantic cut and respects min_seg/max_seg" {
    const alloc = std.testing.allocator;
    const dim: usize = 32;
    const w: usize = 16;

    var u_vec: [dim]f32 = [_]f32{0.0} ** dim;
    var v_vec: [dim]f32 = [_]f32{0.0} ** dim;
    // Orthogonal non-zero topic digests
    for (0..16) |i| u_vec[i] = 0.25;
    for (16..32) |i| v_vec[i] = 0.25;

    var keys: [200][]const f32 = undefined;
    for (0..100) |i| keys[i] = &u_vec;
    for (100..200) |i| keys[i] = &v_vec;

    // 1. Default OFF returns single unsplit span with 0 cuts
    {
        var off_res = try segmentIrKeyStream(alloc, &keys, .{ .enabled = false, .dim = dim });
        defer off_res.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 1), off_res.segments.len);
        try std.testing.expectEqual(@as(usize, 0), off_res.segments[0].start);
        try std.testing.expectEqual(@as(usize, 200), off_res.segments[0].end);
        try std.testing.expectEqual(@as(u64, 0), off_res.semantic_cuts);
    }

    // 2. Enabled: constant u for 100 steps -> orthogonal v for 100 steps
    //    MUST NOT fire early during constant u, MUST fire right after shift at index 100!
    {
        var res = try segmentIrKeyStream(alloc, &keys, .{
            .enabled = true,
            .dim = dim,
            .window_w = w,
            .min_seg = 64,
            .max_seg = 1024,
            .z_cut = 1.5,
        });
        defer res.deinit(alloc);
        try std.testing.expect(res.semantic_cuts >= 1);
        try std.testing.expectEqual(@as(u64, 0), res.max_seg_cuts);
        try std.testing.expect(res.segments.len >= 2);
        try std.testing.expectEqual(CutReason.semantic_dip, res.segments[0].reason);
        // Cut must occur at or right after the shift at step 100 (within 1 window of shift)
        try std.testing.expect(res.segments[0].end >= 100 and res.segments[0].end <= 100 + w);
        // Partition coverage invariant: contiguous [0, 200)
        try std.testing.expectEqual(@as(usize, 0), res.segments[0].start);
        for (1..res.segments.len) |si| {
            try std.testing.expectEqual(res.segments[si - 1].end, res.segments[si].start);
        }
        try std.testing.expectEqual(@as(usize, 200), res.segments[res.segments.len - 1].end);
    }

    // 3. min_seg guard: if topic shifts at step 40 while min_seg = 64, cut MUST wait until >= 64
    {
        var early_shift: [140][]const f32 = undefined;
        for (0..40) |i| early_shift[i] = &u_vec;
        for (40..140) |i| early_shift[i] = &v_vec;
        var res = try segmentIrKeyStream(alloc, &early_shift, .{
            .enabled = true,
            .dim = dim,
            .window_w = 8,
            .min_seg = 64,
            .max_seg = 1024,
            .z_cut = 1.5,
        });
        defer res.deinit(alloc);
        for (res.segments) |seg| {
            if (seg.reason != .eof) {
                try std.testing.expect(seg.end - seg.start >= 64);
            }
        }
    }
}

test "ir_boundary_cut: constant-topic stream cuts only at max_seg and zero/NaN/Inf inputs fail closed" {
    const alloc = std.testing.allocator;
    const dim: usize = 16;

    var const_vec: [dim]f32 = [_]f32{0.5} ** dim;
    var const_keys: [300][]const f32 = undefined;
    for (&const_keys) |*k| k.* = &const_vec;

    // 1. Constant-topic stream -> 0 semantic cuts, cuts strictly at max_seg = 128!
    {
        var res = try segmentIrKeyStream(alloc, &const_keys, .{
            .enabled = true,
            .dim = dim,
            .window_w = 16,
            .min_seg = 32,
            .max_seg = 128,
            .z_cut = 1.5,
        });
        defer res.deinit(alloc);
        try std.testing.expectEqual(@as(u64, 0), res.semantic_cuts);
        try std.testing.expectEqual(@as(u64, 2), res.max_seg_cuts);
        try std.testing.expectEqual(@as(usize, 3), res.segments.len);
        try std.testing.expectEqual(@as(usize, 128), res.segments[0].end - res.segments[0].start);
        try std.testing.expectEqual(@as(usize, 128), res.segments[1].end - res.segments[1].start);
        try std.testing.expectEqual(@as(usize, 44), res.segments[2].end - res.segments[2].start);
    }

    // 2. All-zero, NaN, Inf, and wrong-dimension inputs never crash, divide by zero, or corrupt Welford stats
    {
        var det = try IrBoundaryDetector.init(alloc, .{
            .enabled = true,
            .dim = dim,
            .window_w = 4,
            .min_seg = 8,
            .max_seg = 32,
            .z_cut = 1.5,
        });
        defer det.deinit();

        const zero_vec: [dim]f32 = [_]f32{0.0} ** dim;
        var nan_vec: [dim]f32 = [_]f32{0.5} ** dim;
        nan_vec[3] = std.math.nan(f32);
        var inf_vec: [dim]f32 = [_]f32{0.5} ** dim;
        inf_vec[5] = std.math.inf(f32);
        const short_vec: [4]f32 = .{ 1.0, 2.0, 3.0, 4.0 };

        for (0..12) |_| {
            const d0 = det.pushIrKey(&zero_vec);
            try std.testing.expect(!d0.cut);
            try std.testing.expect(std.math.isFinite(d0.rho));
        }
        const d_nan = det.pushIrKey(&nan_vec);
        try std.testing.expect(d_nan.invalid_input);
        try std.testing.expect(!d_nan.cut);
        const d_inf = det.pushIrKey(&inf_vec);
        try std.testing.expect(d_inf.invalid_input);
        const d_short = det.pushIrKey(&short_vec);
        try std.testing.expect(d_short.invalid_input);
        try std.testing.expectEqual(@as(u64, 3), det.invalid_inputs);
        try std.testing.expectEqual(@as(u64, 0), det.n_obs);
        try std.testing.expect(std.math.isFinite(det.mean_rho));
        try std.testing.expect(std.math.isFinite(det.currentStd()));
    }

    // 3. :8085 lossless tier strictly forces enabled = false
    const lossless_cfg = sanitizeConfig(false, true, 16, 64, 1024, 1.5);
    try std.testing.expect(!lossless_cfg.enabled);
    const lossy_cfg = sanitizeConfig(true, true, 16, 64, 1024, 1.5);
    try std.testing.expect(lossy_cfg.enabled);
    try std.testing.expectEqual(@as(usize, 16), lossy_cfg.window_w);
}

test "ir_boundary_cut: zero-embedder token-stream and text-stream topic shifts trigger semantic boundaries" {
    const alloc = std.testing.allocator;

    // 1. Token stream: Topic A uses token IDs 10..21 repeatedly; Topic B switches to disjoint IDs 5000..5011
    {
        var toks: [240]i32 = undefined;
        for (0..120) |i| toks[i] = @intCast(10 + (i % 12));
        for (120..240) |i| toks[i] = @intCast(5000 + (i % 12));

        var res = try segmentTokenStream(alloc, &toks, .{
            .enabled = true,
            .dim = 64,
            .window_w = 16,
            .min_seg = 64,
            .max_seg = 1024,
            .z_cut = 1.5,
        });
        defer res.deinit(alloc);
        try std.testing.expect(res.semantic_cuts >= 1);
        try std.testing.expect(res.segments.len >= 2);
        try std.testing.expectEqual(CutReason.semantic_dip, res.segments[0].reason);
        // Semantic cut fires right after token 120 topic shift!
        try std.testing.expect(res.segments[0].end >= 120 and res.segments[0].end <= 144);
    }

    // 2. Text stream: coding/systems engineering text -> cooking/culinary recipe text
    {
        const topic_a =
            "kernel allocator pointer buffer struct mutex thread atomic register cache ";
        const topic_b =
            "simmer garlic butter onion olive tomato basil oregano skillet pasta ";

        var text = std.ArrayList(u8).init(alloc);
        defer text.deinit();
        for (0..12) |_| try text.appendSlice(topic_a);
        const shift_byte = text.items.len;
        for (0..12) |_| try text.appendSlice(topic_b);

        var res = try segmentTextBytes(alloc, text.items, .{
            .enabled = true,
            .dim = 64,
            .window_w = 16,
            .min_seg = 64,
            .max_seg = 1024,
            .z_cut = 1.5,
        });
        defer res.deinit(alloc);
        try std.testing.expect(res.semantic_cuts >= 1);
        try std.testing.expect(res.segments.len >= 2);
        try std.testing.expectEqual(CutReason.semantic_dip, res.segments[0].reason);
        // First boundary lands right after `shift_byte` (within ~1 window of words into topic B)
        try std.testing.expect(res.segments[0].end >= shift_byte);
        try std.testing.expect(res.segments[0].end <= shift_byte + 200);
        // Every segment covers the full text contiguously
        try std.testing.expectEqual(@as(usize, 0), res.segments[0].start);
        for (1..res.segments.len) |si| {
            try std.testing.expectEqual(res.segments[si - 1].end, res.segments[si].start);
        }
        try std.testing.expectEqual(text.items.len, res.segments[res.segments.len - 1].end);
    }
}
