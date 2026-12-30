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
pub const DEFAULT_SNAP_RADIUS: usize = 0;
pub const MAX_SNAP_RADIUS: usize = 64;
pub const SNAP_HYSTERESIS: f64 = 1.0e-4;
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
    InvalidSnapRadius,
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
    /// Band 2 local cosine minimum snap radius (`0..=64`; default `0` = 100% 0-bit legacy parity).
    snap_radius: usize = DEFAULT_SNAP_RADIUS,

    pub fn validate(self: IrBoundaryConfig) IrBoundaryError!IrBoundaryConfig {
        if (self.dim == 0 or self.dim > MAX_IR_DIM) return error.InvalidIrDim;
        if (self.window_w == 0 or self.window_w > MAX_WINDOW_W) return error.InvalidWindowWidth;
        if (self.min_seg == 0 or self.min_seg > MAX_SEG_LIMIT) return error.InvalidMinSeg;
        if (self.max_seg < self.min_seg or self.max_seg > MAX_SEG_LIMIT) return error.InvalidMaxSeg;
        if (!std.math.isFinite(self.z_cut) or self.z_cut <= 0.0) return error.InvalidZCut;
        if (self.snap_radius > MAX_SNAP_RADIUS) return error.InvalidSnapRadius;
        return self;
    }
};

/// Loads opt-in IR boundary config from environment variables:
///   - `STRATA_ORB1_IR_CUT`         (bool, default `false`)
///   - `STRATA_ORB1_IR_CUT_W`       (int, default `16`, clamped `[1, 256]`)
///   - `STRATA_ORB1_IR_CUT_MIN_SEG` (int, default `64`, clamped `[1, 65536]`)
///   - `STRATA_ORB1_IR_CUT_MAX_SEG` (int, default `1024`, clamped `[min_seg, 65536]`)
///   - `STRATA_ORB1_IR_CUT_Z`       (float, default `1.5`, clamped `[0.1, 10.0]`)
///   - `STRATA_ORB1_IR_CUT_SNAP_R`  (int, default `0`, clamped `[0, 64]`)
///
/// Strictly `:8086`-only: when `is_lossy_tier == false` (`:8085` lossless), ALWAYS
/// returns `.{ .enabled = false, .snap_radius = 0 }` regardless of environment variables!
pub fn configFromEnv(is_lossy_tier: bool) IrBoundaryConfig {
    if (!is_lossy_tier) return .{ .enabled = false, .snap_radius = 0 };
    const enabled = http_common.envBool("STRATA_ORB1_IR_CUT", false);
    const raw_w = http_common.envI32("STRATA_ORB1_IR_CUT_W", @intCast(DEFAULT_WINDOW_W));
    const raw_min = http_common.envI32("STRATA_ORB1_IR_CUT_MIN_SEG", @intCast(DEFAULT_MIN_SEG));
    const raw_max = http_common.envI32("STRATA_ORB1_IR_CUT_MAX_SEG", @intCast(DEFAULT_MAX_SEG));
    const raw_z = http_common.envF32("STRATA_ORB1_IR_CUT_Z", DEFAULT_Z_CUT);
    const raw_snap_r = http_common.envI32("STRATA_ORB1_IR_CUT_SNAP_R", @intCast(DEFAULT_SNAP_RADIUS));
    return sanitizeConfigWithSnap(is_lossy_tier, enabled, raw_w, raw_min, raw_max, raw_z, raw_snap_r);
}

/// Pure deterministic config sanitizer (unit-testable without mutating process env).
/// Backward-compatible 6-argument signature defaulting `snap_radius = 0`.
pub fn sanitizeConfig(
    is_lossy_tier: bool,
    enabled: bool,
    raw_w: i32,
    raw_min_seg: i32,
    raw_max_seg: i32,
    raw_z: f32,
) IrBoundaryConfig {
    return sanitizeConfigWithSnap(
        is_lossy_tier,
        enabled,
        raw_w,
        raw_min_seg,
        raw_max_seg,
        raw_z,
        @intCast(DEFAULT_SNAP_RADIUS),
    );
}

/// Pure deterministic config sanitizer including Band 2 local cosine minimum `snap_radius`.
pub fn sanitizeConfigWithSnap(
    is_lossy_tier: bool,
    enabled: bool,
    raw_w: i32,
    raw_min_seg: i32,
    raw_max_seg: i32,
    raw_z: f32,
    raw_snap_r: i32,
) IrBoundaryConfig {
    if (!is_lossy_tier) return .{ .enabled = false, .snap_radius = 0 };
    const w: usize = @intCast(std.math.clamp(raw_w, 1, @as(i32, @intCast(MAX_WINDOW_W))));
    const min_seg: usize = @intCast(std.math.clamp(raw_min_seg, 1, @as(i32, @intCast(MAX_SEG_LIMIT))));
    const max_seg: usize = @intCast(std.math.clamp(raw_max_seg, @as(i32, @intCast(min_seg)), @as(i32, @intCast(MAX_SEG_LIMIT))));
    const z_cut: f32 = if (std.math.isFinite(raw_z) and raw_z > 0.0)
        std.math.clamp(raw_z, 0.1, 10.0)
    else
        DEFAULT_Z_CUT;
    const snap_r: usize = @intCast(std.math.clamp(raw_snap_r, 0, @as(i32, @intCast(MAX_SNAP_RADIUS))));
    return .{
        .enabled = enabled,
        .dim = DEFAULT_FALLBACK_DIM,
        .window_w = w,
        .min_seg = min_seg,
        .max_seg = max_seg,
        .z_cut = z_cut,
        .snap_radius = snap_r,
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

/// Finite-safe cosine similarity between two equal-length f64 window sum vectors.
fn cosineFromSums(a: []const f64, b: []const f64) ?f64 {
    if (a.len == 0 or a.len != b.len) return null;
    var dot: f64 = 0.0;
    var na_sq: f64 = 0.0;
    var nb_sq: f64 = 0.0;
    for (a, b) |av, bv| {
        dot += av * bv;
        na_sq += av * av;
        nb_sq += bv * bv;
    }
    if (!(na_sq > 1.0e-16 and nb_sq > 1.0e-16 and
        std.math.isFinite(dot) and std.math.isFinite(na_sq) and std.math.isFinite(nb_sq)))
    {
        return null;
    }
    const denom = @sqrt(na_sq) * @sqrt(nb_sq) + COSINE_EPS;
    const rho = std.math.clamp(dot / denom, -1.0, 1.0);
    return if (std.math.isFinite(rho)) rho else null;
}

inline fn absDiffUsize(a: usize, b: usize) usize {
    return if (a >= b) a - b else b - a;
}

/// Evaluates exact Band 2 centered window cosine `rho_bar(c) = cos(sum[c-w..c), sum[c..c+w))`
/// on an IR-key slice (clamping window edges to `[0, keys.len)`). Fail-closed (returns `null`)
/// on empty windows, zero norms, dimension mismatches, or non-finite values.
pub fn windowCosineIrKeys(keys: []const []const f32, cut_idx: usize, w: usize) ?f64 {
    if (w == 0 or keys.len < 2 or cut_idx == 0 or cut_idx >= keys.len) return null;
    const l_start = cut_idx -| w;
    const r_end = @min(keys.len, cut_idx + w);
    const d = keys[l_start].len;
    if (d == 0 or d > MAX_IR_DIM) return null;

    var sum_l: [MAX_IR_DIM]f64 = [_]f64{0.0} ** MAX_IR_DIM;
    var sum_r: [MAX_IR_DIM]f64 = [_]f64{0.0} ** MAX_IR_DIM;
    for (l_start..cut_idx) |idx| {
        const vec = keys[idx];
        if (vec.len != d) return null;
        for (0..d) |i| {
            if (!std.math.isFinite(vec[i])) return null;
            sum_l[i] += @as(f64, vec[i]);
        }
    }
    for (cut_idx..r_end) |idx| {
        const vec = keys[idx];
        if (vec.len != d) return null;
        for (0..d) |i| {
            if (!std.math.isFinite(vec[i])) return null;
            sum_r[i] += @as(f64, vec[i]);
        }
    }
    return cosineFromSums(sum_l[0..d], sum_r[0..d]);
}

/// Evaluates exact Band 2 centered window cosine over Rademacher-projected token IDs.
pub fn windowCosineTokens(tokens: []const i32, dim: usize, cut_idx: usize, w: usize) ?f64 {
    if (w == 0 or dim == 0 or dim > MAX_IR_DIM or tokens.len < 2 or cut_idx == 0 or cut_idx >= tokens.len) {
        return null;
    }
    const l_start = cut_idx -| w;
    const r_end = @min(tokens.len, cut_idx + w);
    var sum_l: [MAX_IR_DIM]f64 = [_]f64{0.0} ** MAX_IR_DIM;
    var sum_r: [MAX_IR_DIM]f64 = [_]f64{0.0} ** MAX_IR_DIM;
    var proj: [MAX_IR_DIM]f32 = undefined;
    for (l_start..cut_idx) |idx| {
        projectTokenIdRademacher(tokens[idx], proj[0..dim]);
        for (0..dim) |i| sum_l[i] += @as(f64, proj[i]);
    }
    for (cut_idx..r_end) |idx| {
        projectTokenIdRademacher(tokens[idx], proj[0..dim]);
        for (0..dim) |i| sum_r[i] += @as(f64, proj[i]);
    }
    return cosineFromSums(sum_l[0..dim], sum_r[0..dim]);
}

/// Evaluates exact Band 2 centered window cosine over Rademacher-projected lexical unit hashes.
pub fn windowCosineUnitHashes(hashes: []const u64, dim: usize, cut_idx: usize, w: usize) ?f64 {
    if (w == 0 or dim == 0 or dim > MAX_IR_DIM or hashes.len < 2 or cut_idx == 0 or cut_idx >= hashes.len) {
        return null;
    }
    const l_start = cut_idx -| w;
    const r_end = @min(hashes.len, cut_idx + w);
    var sum_l: [MAX_IR_DIM]f64 = [_]f64{0.0} ** MAX_IR_DIM;
    var sum_r: [MAX_IR_DIM]f64 = [_]f64{0.0} ** MAX_IR_DIM;
    var proj: [MAX_IR_DIM]f32 = undefined;
    for (l_start..cut_idx) |idx| {
        projectHashRademacher(hashes[idx], proj[0..dim]);
        for (0..dim) |i| sum_l[i] += @as(f64, proj[i]);
    }
    for (cut_idx..r_end) |idx| {
        projectHashRademacher(hashes[idx], proj[0..dim]);
        for (0..dim) |i| sum_r[i] += @as(f64, proj[i]);
    }
    return cosineFromSums(sum_l[0..dim], sum_r[0..dim]);
}

fn refineBoundaryCutCore(
    stream_len: usize,
    cut_idx: usize,
    min_bound: usize,
    max_bound: usize,
    w: usize,
    snap_radius: usize,
    ctx: anytype,
    comptime evalRho: fn (@TypeOf(ctx), usize, usize) ?f64,
) usize {
    if (snap_radius == 0 or w == 0 or stream_len < 2 or cut_idx == 0 or cut_idx >= stream_len) {
        return cut_idx;
    }
    // When stream_len >= 2*w, require symmetric full-width windows [c-w, c) vs [c, c+w)
    // by clamping cut_idx and candidates to [w, stream_len - w] (matches C++ host refiner
    // and prevents asymmetric short-tail windows from biasing the local minimum).
    const sym_lo: usize = if (stream_len >= 2 * w) w else 1;
    const sym_hi: usize = if (stream_len >= 2 * w) (stream_len - w) else (stream_len - 1);
    if (cut_idx < sym_lo or cut_idx > sym_hi) return cut_idx;

    const lo_bound = @max(sym_lo, min_bound);
    const hi_bound = @min(sym_hi, max_bound);
    if (lo_bound > hi_bound or cut_idx < lo_bound or cut_idx > hi_bound) return cut_idx;

    const eff_r = @min(snap_radius, MAX_SNAP_RADIUS);
    const c_lo = @max(lo_bound, cut_idx -| eff_r);
    const c_hi = @min(hi_bound, cut_idx +| eff_r);
    if (c_lo > c_hi) return cut_idx;

    const rho_x = evalRho(ctx, cut_idx, w) orelse return cut_idx;
    var best_c: usize = cut_idx;
    var best_rho: f64 = rho_x;

    var c: usize = c_lo;
    while (c <= c_hi) : (c += 1) {
        const rho_c = evalRho(ctx, c, w) orelse continue;
        if (rho_c < best_rho or
            (rho_c == best_rho and absDiffUsize(c, cut_idx) < absDiffUsize(best_c, cut_idx)))
        {
            best_rho = rho_c;
            best_c = c;
        }
    }

    if (best_rho + SNAP_HYSTERESIS < rho_x) {
        return best_c;
    }
    return cut_idx;
}

/// Band 2 local cosine minimum boundary snap for IR-key streams:
/// Evaluates `rho_bar(c) = cos(K_{c-w:c}, K_{c:c+w})` for `c` in
/// `[max(min_bound, cut_idx - snap_radius), min(max_bound, cut_idx + snap_radius)]`,
/// finds `x*` minimizing `rho_bar(c)`, and snaps `cut_idx <- x*` iff
/// `rho_bar(x*) + 1e-4 < rho_bar(cut_idx)`.
pub fn refineBoundaryCutLocalMin(
    keys: []const []const f32,
    cut_idx: usize,
    min_bound: usize,
    max_bound: usize,
    w: usize,
    snap_radius: usize,
) usize {
    const Ctx = struct {
        keys: []const []const f32,
        fn eval(self: @This(), c: usize, win_w: usize) ?f64 {
            return windowCosineIrKeys(self.keys, c, win_w);
        }
    };
    return refineBoundaryCutCore(keys.len, cut_idx, min_bound, max_bound, w, snap_radius, Ctx{ .keys = keys }, Ctx.eval);
}

/// Band 2 local cosine minimum boundary snap for Rademacher-projected token-ID streams.
pub fn refineBoundaryCutLocalMinTokens(
    tokens: []const i32,
    dim: usize,
    cut_idx: usize,
    min_bound: usize,
    max_bound: usize,
    w: usize,
    snap_radius: usize,
) usize {
    const Ctx = struct {
        tokens: []const i32,
        dim: usize,
        fn eval(self: @This(), c: usize, win_w: usize) ?f64 {
            return windowCosineTokens(self.tokens, self.dim, c, win_w);
        }
    };
    return refineBoundaryCutCore(
        tokens.len,
        cut_idx,
        min_bound,
        max_bound,
        w,
        snap_radius,
        Ctx{ .tokens = tokens, .dim = dim },
        Ctx.eval,
    );
}

/// Band 2 local cosine minimum boundary snap for Rademacher-projected lexical unit-hash streams.
pub fn refineBoundaryCutLocalMinUnitHashes(
    hashes: []const u64,
    dim: usize,
    cut_idx: usize,
    min_bound: usize,
    max_bound: usize,
    w: usize,
    snap_radius: usize,
) usize {
    const Ctx = struct {
        hashes: []const u64,
        dim: usize,
        fn eval(self: @This(), c: usize, win_w: usize) ?f64 {
            return windowCosineUnitHashes(self.hashes, self.dim, c, win_w);
        }
    };
    return refineBoundaryCutCore(
        hashes.len,
        cut_idx,
        min_bound,
        max_bound,
        w,
        snap_radius,
        Ctx{ .hashes = hashes, .dim = dim },
        Ctx.eval,
    );
}

/// Applies Band 2 local cosine minimum refinement to every internal `.semantic_dip` cut in
/// `segs` while strictly preserving contiguity, non-emptiness, `[0, len)` coverage, and
/// `min_seg` / `max_seg` length invariants. Complete no-op when `cfg.snap_radius == 0`.
fn refineSemanticSegments(
    segs: *std.ArrayList(SegmentSpan),
    max_seg_cuts: *u64,
    cfg: IrBoundaryConfig,
    ctx: anytype,
    comptime refineFn: fn (@TypeOf(ctx), usize, usize, usize) usize,
) IrBoundaryError!void {
    if (cfg.snap_radius == 0 or segs.items.len < 2) return;
    var i: usize = 0;
    while (i + 1 < segs.items.len) : (i += 1) {
        if (segs.items[i].reason != .semantic_dip) continue;
        const x = segs.items[i].end;
        const left_min = segs.items[i].start + cfg.min_seg;
        const left_max = segs.items[i].start + cfg.max_seg;

        const right_max = if (segs.items[i + 1].reason != .eof)
            segs.items[i + 1].end -| cfg.min_seg
        else
            segs.items[i + 1].end -| 1;

        var right_min: usize = 0;
        if (segs.items[i + 1].reason == .semantic_dip) {
            right_min = segs.items[i + 1].end -| cfg.max_seg;
        } else if (segs.items[i + 1].reason == .max_seg) {
            var j: usize = i + 1;
            while (j < segs.items.len and segs.items[j].reason == .max_seg) : (j += 1) {}
            if (j < segs.items.len and segs.items[j].reason == .semantic_dip) {
                const j_len = segs.items[j].end - segs.items[j].start;
                const slack = cfg.max_seg -| j_len;
                right_min = x -| slack;
            } else {
                right_min = 0;
            }
        } else {
            right_min = 0;
        }

        const min_bound = @max(left_min, right_min);
        const max_bound = @min(left_max, right_max);
        if (min_bound > max_bound or x < min_bound or x > max_bound) continue;

        const snapped = refineFn(ctx, x, min_bound, max_bound);
        if (snapped == x or snapped < min_bound or snapped > max_bound) continue;

        segs.items[i].end = snapped;
        segs.items[i + 1].start = snapped;

        if (snapped < x) {
            var k: usize = i + 1;
            while (k < segs.items.len and (segs.items[k].end - segs.items[k].start) > cfg.max_seg) : (k += 1) {
                if (segs.items[k].reason == .max_seg and k + 1 < segs.items.len) {
                    const new_end = segs.items[k].start + cfg.max_seg;
                    segs.items[k].end = new_end;
                    segs.items[k + 1].start = new_end;
                } else {
                    const orig_end = segs.items[k].end;
                    const split_pt = segs.items[k].start + cfg.max_seg;
                    const was_eof = (segs.items[k].reason == .eof);
                    segs.items[k].end = split_pt;
                    segs.items[k].reason = .max_seg;
                    if (was_eof) max_seg_cuts.* += 1;
                    try segs.insert(k + 1, .{
                        .start = split_pt,
                        .end = orig_end,
                        .reason = .eof,
                    });
                }
            }
        }
    }
}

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
    var max_seg_cuts = det.max_seg_cuts;
    if (det.cfg.snap_radius > 0) {
        const RefCtx = struct {
            keys: []const []const f32,
            w: usize,
            snap_r: usize,
            fn refine(self: @This(), x: usize, lo: usize, hi: usize) usize {
                return refineBoundaryCutLocalMin(self.keys, x, lo, hi, self.w, self.snap_r);
            }
        };
        try refineSemanticSegments(
            &segs,
            &max_seg_cuts,
            det.cfg,
            RefCtx{ .keys = keys, .w = det.cfg.window_w, .snap_r = det.cfg.snap_radius },
            RefCtx.refine,
        );
    }
    return .{
        .segments = try segs.toOwnedSlice(),
        .semantic_cuts = det.semantic_cuts,
        .max_seg_cuts = max_seg_cuts,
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
    var max_seg_cuts = det.max_seg_cuts;
    if (det.cfg.snap_radius > 0) {
        const RefCtx = struct {
            tokens: []const i32,
            dim: usize,
            w: usize,
            snap_r: usize,
            fn refine(self: @This(), x: usize, lo: usize, hi: usize) usize {
                return refineBoundaryCutLocalMinTokens(self.tokens, self.dim, x, lo, hi, self.w, self.snap_r);
            }
        };
        try refineSemanticSegments(
            &segs,
            &max_seg_cuts,
            det.cfg,
            RefCtx{ .tokens = tokens, .dim = det.cfg.dim, .w = det.cfg.window_w, .snap_r = det.cfg.snap_radius },
            RefCtx.refine,
        );
    }
    return .{
        .segments = try segs.toOwnedSlice(),
        .semantic_cuts = det.semantic_cuts,
        .max_seg_cuts = max_seg_cuts,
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

    // Fast path (`snap_radius == 0`): 100% 0-bit identical to legacy segmentation.
    if (det.cfg.snap_radius == 0) {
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

    // Band 2 path (`snap_radius > 0`): record lexical-unit spans, snap `.semantic_dip`
    // unit cuts to the exact local cosine minimum, and map back to clean byte boundaries.
    var unit_hashes = std.ArrayList(u64).init(allocator);
    defer unit_hashes.deinit();
    var unit_cut_bytes = std.ArrayList(usize).init(allocator);
    defer unit_cut_bytes.deinit();
    var unit_segs = std.ArrayList(SegmentSpan).init(allocator);
    defer unit_segs.deinit();

    var seg_start_unit: usize = 0;
    var pos: usize = 0;
    while (nextLexicalUnit(text, &pos)) |u| {
        const u_idx = unit_hashes.items.len;
        var cut_byte = u.end;
        while (cut_byte < text.len and (text[cut_byte] == ' ' or text[cut_byte] == '\t')) : (cut_byte += 1) {}
        try unit_hashes.append(u.hash);
        try unit_cut_bytes.append(cut_byte);

        const dec = det.pushUnitHash(u.hash);
        if (dec.cut) {
            const cut_end_u = u_idx + 1;
            if (cut_end_u > seg_start_unit) {
                try unit_segs.append(.{
                    .start = seg_start_unit,
                    .end = cut_end_u,
                    .reason = dec.reason,
                });
                seg_start_unit = cut_end_u;
            }
        }
    }
    const n_units = unit_hashes.items.len;
    if (n_units == 0) {
        const one = try allocator.alloc(SegmentSpan, 1);
        one[0] = .{ .start = 0, .end = text.len, .reason = .eof };
        return .{ .segments = one };
    }
    if (seg_start_unit < n_units) {
        try unit_segs.append(.{
            .start = seg_start_unit,
            .end = n_units,
            .reason = .eof,
        });
    }

    var max_seg_cuts = det.max_seg_cuts;
    const RefCtx = struct {
        hashes: []const u64,
        dim: usize,
        w: usize,
        snap_r: usize,
        fn refine(self: @This(), x: usize, lo: usize, hi: usize) usize {
            return refineBoundaryCutLocalMinUnitHashes(self.hashes, self.dim, x, lo, hi, self.w, self.snap_r);
        }
    };
    try refineSemanticSegments(
        &unit_segs,
        &max_seg_cuts,
        det.cfg,
        RefCtx{ .hashes = unit_hashes.items, .dim = det.cfg.dim, .w = det.cfg.window_w, .snap_r = det.cfg.snap_radius },
        RefCtx.refine,
    );

    var byte_segs = std.ArrayList(SegmentSpan).init(allocator);
    errdefer byte_segs.deinit();
    var seg_start_byte: usize = 0;
    for (unit_segs.items, 0..) |us, idx| {
        const is_last = (idx + 1 == unit_segs.items.len);
        const end_byte = if (is_last or us.end >= n_units)
            text.len
        else
            unit_cut_bytes.items[us.end - 1];
        if (end_byte > seg_start_byte) {
            try byte_segs.append(.{
                .start = seg_start_byte,
                .end = end_byte,
                .reason = us.reason,
            });
            seg_start_byte = end_byte;
        }
    }
    if (seg_start_byte < text.len) {
        try byte_segs.append(.{
            .start = seg_start_byte,
            .end = text.len,
            .reason = .eof,
        });
    }
    return .{
        .segments = try byte_segs.toOwnedSlice(),
        .semantic_cuts = det.semantic_cuts,
        .max_seg_cuts = max_seg_cuts,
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

test "ir_boundary_cut: Band 2 config sanitizer, dual-port firewall, and validate() bounds" {
    // 1. :8085 lossless tier strictly forces enabled = false and snap_radius = 0
    const lossless_snap = sanitizeConfigWithSnap(false, true, 16, 64, 1024, 1.5, 32);
    try std.testing.expect(!lossless_snap.enabled);
    try std.testing.expectEqual(@as(usize, 0), lossless_snap.snap_radius);

    // 2. :8086 lossy tier clamps snap_radius into [0, MAX_SNAP_RADIUS=64]
    const neg_snap = sanitizeConfigWithSnap(true, true, 16, 64, 1024, 1.5, -10);
    try std.testing.expectEqual(@as(usize, 0), neg_snap.snap_radius);
    const mid_snap = sanitizeConfigWithSnap(true, true, 16, 64, 1024, 1.5, 24);
    try std.testing.expectEqual(@as(usize, 24), mid_snap.snap_radius);
    const hi_snap = sanitizeConfigWithSnap(true, true, 16, 64, 1024, 1.5, 999);
    try std.testing.expectEqual(MAX_SNAP_RADIUS, hi_snap.snap_radius);

    // 3. Backward-compatible 6-arg sanitizeConfig defaults snap_radius = 0
    const compat = sanitizeConfig(true, true, 16, 64, 1024, 1.5);
    try std.testing.expectEqual(@as(usize, 0), compat.snap_radius);

    // 4. validate() enforces snap_radius <= MAX_SNAP_RADIUS
    const ok_cfg = try (IrBoundaryConfig{ .enabled = true, .snap_radius = MAX_SNAP_RADIUS }).validate();
    try std.testing.expectEqual(MAX_SNAP_RADIUS, ok_cfg.snap_radius);
    try std.testing.expectError(
        error.InvalidSnapRadius,
        (IrBoundaryConfig{ .enabled = true, .snap_radius = MAX_SNAP_RADIUS + 1 }).validate(),
    );

    // 5. configFromEnv(false) always returns disabled with snap_radius = 0
    const env_lossless = configFromEnv(false);
    try std.testing.expect(!env_lossless.enabled);
    try std.testing.expectEqual(@as(usize, 0), env_lossless.snap_radius);
}

test "ir_boundary_cut: Band 2 refineBoundaryCutLocalMin exact snap, 1e-4 hysteresis, bounds, and NaN safety" {
    const dim: usize = 32;
    const w: usize = 16;

    var u_vec: [dim]f32 = [_]f32{0.0} ** dim;
    var v_vec: [dim]f32 = [_]f32{0.0} ** dim;
    for (0..16) |i| u_vec[i] = 0.25;
    for (16..32) |i| v_vec[i] = 0.25;

    var keys: [200][]const f32 = undefined;
    for (0..100) |i| keys[i] = &u_vec;
    for (100..200) |i| keys[i] = &v_vec;

    // Delayed detection at x = 108 snaps cleanly to exact minimum x* = 100
    try std.testing.expectEqual(@as(usize, 108), refineBoundaryCutLocalMin(&keys, 108, 64, 180, w, 0));
    try std.testing.expectEqual(@as(usize, 100), refineBoundaryCutLocalMin(&keys, 108, 64, 180, w, 16));
    // Early detection at x = 94 also snaps forward to exact minimum x* = 100
    try std.testing.expectEqual(@as(usize, 100), refineBoundaryCutLocalMin(&keys, 94, 64, 180, w, 16));
    // Bound enforcement: min_bound = 103 stops snap at 103
    try std.testing.expectEqual(@as(usize, 103), refineBoundaryCutLocalMin(&keys, 108, 103, 180, w, 16));
    // Already at exact minimum 100: stays at 100
    try std.testing.expectEqual(@as(usize, 100), refineBoundaryCutLocalMin(&keys, 100, 64, 180, w, 16));

    // Hysteresis guard (1e-4):
    // Construct a 2D stream of length 10, w = 2, where candidate c = 4 vs c = 5 differs in
    // cosine by < 1e-4 (no snap) vs > 1e-4 (snaps).
    const e0: [2]f32 = .{ 1.0, 0.0 };
    // Case A: improvement ~5e-5 < 1e-4 -> MUST NOT snap
    // At c = 5: left=[3,4] = (2, 0), right=[5,6] = (2, delta) => cos = 2 / sqrt(4 + delta^2) ≈ 1 - delta^2 / 8
    // At c = 4: left=[2,3] = (2, 0), right=[4,5] = (2, delta_small) => higher or lower by controlled amount
    {
        // Left side all e0, right side has a tiny tilt on index 6 so c=5 has slightly lower cos than c=4
        // Make c=5 have tilt 0.02 (cos = 1/sqrt(1+0.0001) ≈ 0.9999500) and c=4 have tilt 0 (cos = 1.0):
        // Improvement at c=5 from c=4 is ~5e-5 < 1e-4 -> MUST stay at c=4!
        const tiny_tilt: [2]f32 = .{ 1.0, 0.02 };
        var h_keys: [10][]const f32 = .{
            &e0, &e0, &e0, &e0, &e0,
            &e0, &tiny_tilt, &tiny_tilt, &tiny_tilt, &tiny_tilt,
        };
        const rho_4 = windowCosineIrKeys(&h_keys, 4, 2).?;
        const rho_5 = windowCosineIrKeys(&h_keys, 5, 2).?;
        try std.testing.expect(rho_5 < rho_4);
        try std.testing.expect((rho_4 - rho_5) < SNAP_HYSTERESIS);
        // Must NOT snap from 4 -> 5 when improvement < 1e-4
        try std.testing.expectEqual(@as(usize, 4), refineBoundaryCutLocalMin(&h_keys, 4, 2, 5, 2, 1));
    }
    {
        // Larger tilt 0.10: at c=5, right sum = (2, 0.10), cos ≈ 0.99875; at c=4, cos = 1.0
        // Improvement ~1.25e-3 > 1e-4 -> MUST snap 4 -> 5!
        const big_tilt: [2]f32 = .{ 1.0, 0.10 };
        var h_keys: [10][]const f32 = .{
            &e0, &e0, &e0, &e0, &e0,
            &e0, &big_tilt, &big_tilt, &big_tilt, &big_tilt,
        };
        const rho_4 = windowCosineIrKeys(&h_keys, 4, 2).?;
        const rho_5 = windowCosineIrKeys(&h_keys, 5, 2).?;
        try std.testing.expect(rho_5 + SNAP_HYSTERESIS < rho_4);
        try std.testing.expectEqual(@as(usize, 5), refineBoundaryCutLocalMin(&h_keys, 4, 2, 5, 2, 1));
    }

    // Fail-closed NaN guard: NaN inside cut_idx's window leaves cut_idx unchanged
    var nan_vec: [dim]f32 = [_]f32{0.25} ** dim;
    nan_vec[0] = std.math.nan(f32);
    keys[105] = &nan_vec;
    try std.testing.expectEqual(@as(usize, 108), refineBoundaryCutLocalMin(&keys, 108, 64, 180, w, 16));

    // P2-3 symmetric full-window clamp `[w, stream_len - w]` when `stream_len >= 2 * w`:
    // Even if a single-token orthogonal outlier sits at `stream_len - 1`, candidates must
    // never enter the `< w` right tail, and a cut already inside `< w` tail stays unchanged.
    {
        var tail_keys: [64][]const f32 = undefined;
        for (0..63) |i| tail_keys[i] = &u_vec;
        tail_keys[63] = &v_vec;
        // w = 8 -> symmetric range is [8, 56]. Cut at 54 with snap_radius = 16 must NOT snap to 63!
        const snapped_near_tail = refineBoundaryCutLocalMin(&tail_keys, 54, 8, 63, 8, 16);
        try std.testing.expect(snapped_near_tail >= 8 and snapped_near_tail <= 56);
        // Cut already inside `< w` tail (e.g., 60 > 56) returns unchanged
        try std.testing.expectEqual(@as(usize, 60), refineBoundaryCutLocalMin(&tail_keys, 60, 8, 63, 8, 16));
        // Cut already inside `< w` head (e.g., 4 < 8) returns unchanged
        try std.testing.expectEqual(@as(usize, 4), refineBoundaryCutLocalMin(&tail_keys, 4, 1, 56, 8, 16));
    }
}

test "ir_boundary_cut: Band 2 end-to-end snap on IR keys, tokens, text, and max_seg cascade invariants" {
    const alloc = std.testing.allocator;
    const dim: usize = 32;
    const w: usize = 16;

    // 1. Noisy Topic A -> orthogonal Topic B at exact index 100 (length 300, max_seg = 128)
    //    Topic A oscillates gently within its subspace so Welford sigma > 0 delays causal
    //    detection past 100 (no false cut during [0, 100)); Band 2 snap_radius = 16 snaps the
    //    boundary back to exact 100 while preserving max_seg = 128!
    var u_a: [dim]f32 = [_]f32{0.0} ** dim;
    var u_b: [dim]f32 = [_]f32{0.0} ** dim;
    var v_vec: [dim]f32 = [_]f32{0.0} ** dim;
    u_a[0] = 1.0;
    u_b[0] = 0.95;
    u_b[1] = 0.31225;
    v_vec[16] = 1.0;

    var keys: [300][]const f32 = undefined;
    for (0..100) |i| keys[i] = if ((i % 9) < 5) &u_a else &u_b;
    for (100..300) |i| keys[i] = &v_vec;

    const cfg_no_snap = IrBoundaryConfig{
        .enabled = true,
        .dim = dim,
        .window_w = w,
        .min_seg = 64,
        .max_seg = 128,
        .z_cut = 3.0,
        .snap_radius = 0,
    };
    const cfg_snap = IrBoundaryConfig{
        .enabled = true,
        .dim = dim,
        .window_w = w,
        .min_seg = 64,
        .max_seg = 128,
        .z_cut = 3.0,
        .snap_radius = 16,
    };

    var res_plain = try segmentIrKeyStream(alloc, &keys, cfg_no_snap);
    defer res_plain.deinit(alloc);
    var res_snap = try segmentIrKeyStream(alloc, &keys, cfg_snap);
    defer res_snap.deinit(alloc);

    try std.testing.expect(res_plain.semantic_cuts >= 1);
    try std.testing.expectEqual(CutReason.semantic_dip, res_plain.segments[0].reason);
    try std.testing.expect(res_plain.segments[0].end > 100); // causal detection delayed past 100

    // Band 2 snaps back to exact true topic boundary 100!
    try std.testing.expectEqual(@as(usize, 100), res_snap.segments[0].end);
    const rho_plain = windowCosineIrKeys(&keys, res_plain.segments[0].end, w).?;
    const rho_snap = windowCosineIrKeys(&keys, res_snap.segments[0].end, w).?;
    try std.testing.expect(rho_snap + SNAP_HYSTERESIS < rho_plain);

    // Verify strict contiguity, non-empty, [0, 300) coverage, min_seg=64, max_seg=128
    try std.testing.expectEqual(@as(usize, 0), res_snap.segments[0].start);
    for (res_snap.segments, 0..) |seg, si| {
        try std.testing.expect(seg.end > seg.start);
        const seg_len = seg.end - seg.start;
        try std.testing.expect(seg_len <= 128);
        if (seg.reason != .eof) {
            try std.testing.expect(seg_len >= 64);
        }
        if (si > 0) {
            try std.testing.expectEqual(res_snap.segments[si - 1].end, seg.start);
        }
    }
    try std.testing.expectEqual(@as(usize, 300), res_snap.segments[res_snap.segments.len - 1].end);

    // 2. Token stream with snap_radius = 16 snaps closer to exact shift at 120
    {
        var toks: [240]i32 = undefined;
        for (0..120) |i| toks[i] = @intCast(10 + (i % 12));
        for (120..240) |i| toks[i] = @intCast(5000 + (i % 12));

        var tok_plain = try segmentTokenStream(alloc, &toks, .{
            .enabled = true,
            .dim = 64,
            .window_w = 16,
            .min_seg = 64,
            .max_seg = 1024,
            .z_cut = 1.5,
            .snap_radius = 0,
        });
        defer tok_plain.deinit(alloc);
        var tok_snap = try segmentTokenStream(alloc, &toks, .{
            .enabled = true,
            .dim = 64,
            .window_w = 16,
            .min_seg = 64,
            .max_seg = 1024,
            .z_cut = 1.5,
            .snap_radius = 16,
        });
        defer tok_snap.deinit(alloc);

        try std.testing.expect(tok_snap.segments.len >= 2);
        try std.testing.expectEqual(@as(usize, 0), tok_snap.segments[0].start);
        for (1..tok_snap.segments.len) |si| {
            try std.testing.expectEqual(tok_snap.segments[si - 1].end, tok_snap.segments[si].start);
            try std.testing.expect(tok_snap.segments[si].end > tok_snap.segments[si].start);
        }
        try std.testing.expectEqual(@as(usize, 240), tok_snap.segments[tok_snap.segments.len - 1].end);
        // Snapped cut has cosine <= plain cut
        const r_p = windowCosineTokens(&toks, 64, tok_plain.segments[0].end, 16).?;
        const r_s = windowCosineTokens(&toks, 64, tok_snap.segments[0].end, 16).?;
        try std.testing.expect(r_s <= r_p);
        try std.testing.expect(absDiffUsize(tok_snap.segments[0].end, 120) <= absDiffUsize(tok_plain.segments[0].end, 120));
    }

    // 3. Text stream with snap_radius = 16 maintains exact byte contiguity & UTF-8 word alignment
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

        var txt_plain = try segmentTextBytes(alloc, text.items, .{
            .enabled = true,
            .dim = 64,
            .window_w = 16,
            .min_seg = 64,
            .max_seg = 1024,
            .z_cut = 1.5,
            .snap_radius = 0,
        });
        defer txt_plain.deinit(alloc);
        var txt_snap = try segmentTextBytes(alloc, text.items, .{
            .enabled = true,
            .dim = 64,
            .window_w = 16,
            .min_seg = 64,
            .max_seg = 1024,
            .z_cut = 1.5,
            .snap_radius = 16,
        });
        defer txt_snap.deinit(alloc);

        try std.testing.expect(txt_snap.segments.len >= 2);
        try std.testing.expectEqual(@as(usize, 0), txt_snap.segments[0].start);
        for (1..txt_snap.segments.len) |si| {
            try std.testing.expectEqual(txt_snap.segments[si - 1].end, txt_snap.segments[si].start);
            try std.testing.expect(txt_snap.segments[si].end > txt_snap.segments[si].start);
        }
        try std.testing.expectEqual(text.items.len, txt_snap.segments[txt_snap.segments.len - 1].end);
        // Snapped byte boundary lands at or closer to the true topic shift byte
        try std.testing.expect(absDiffUsize(txt_snap.segments[0].end, shift_byte) <= absDiffUsize(txt_plain.segments[0].end, shift_byte));
    }
}
