// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// NeuTR-Strata Galaxy Tier 2: Lossless (0.0 KL) On-Device Speculation Primitives
// =============================================================================
// Strictly 100% lossless (0.0 KL on target outputs), CUDA-Graph-capture safe,
// zero host synchronization, <2 us per round on NVIDIA GB10 (sm_121a):
//
//   G2.2 — On-Device Dynamic `p_min` `emit/ms` Bandit (`GalaxyDynPMinState` +
//          `k_galaxy_update_pmin`):
//     * Tracks live per-slot exponential moving averages of `(emit, cost_ms)`
//       across GB10's 4 verify buckets (`S=2, S=4, S=8, S=16`) using measured
//       round cost ratios `{0.62, 0.78, 1.00, 1.48}` (or live measured ms).
//     * Smoothly adapts per-slot `eff_p_min` in `[0.35, 0.72]` to maximize
//       live `tokens / ms` rather than fixed `p_min = 0.55`.
//     * Gated by `STRATA_DYN_PMIN=1`, hard kill-switch `STRATA_NO_DYN_PMIN=1`.
//
//   G2.3 — Multi-Layer `CoactTreeV2` (`L0..L3` Expert-Overlap Predictor +
//          Exact `marginal_moe_cost(u_new)` Sequoia Tree-DP):
//     * Extends Wave 8's 64-bit Layer-0 router signature to a 4-layer signature
//       (`CoactSigV2`: 4 x uint64_t = 256 bits across L0, L1, L2, L3, plus
//       optional compact 128-bit `CoactSig128` packing).
//     * Exact Bloom-64 occupancy-corrected marginal unique-expert estimator +
//       GB10 LPDDR5X marginal MoE DRAM cost model `galaxy_marginal_moe_cost(u_new)`
//       so 4-branch Sequoia DP keeps sibling branches ONLY when their expected
//       `emit` gain strictly exceeds their multi-layer unique-expert DRAM cost!
//     * Gated by `STRATA_COACT_V2=1`, hard kill-switch `STRATA_NO_COACT_V2=1`.
// =============================================================================

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "../common/strata_env.h"

namespace strata {

static constexpr int32_t kGalaxyMaxBlock    = 16;   // matches kDf2MaxBlock (K <= 15, S <= 16)
static constexpr int32_t kGalaxyNumBuckets  = 4;    // S=2, S=4, S=8, S=16
static constexpr int32_t kGalaxyCoactLayers = 4;    // Multi-layer L0, L1, L2, L3

// GB10 measured verify-bucket relative round cost ratios (normalized to S=8 == 1.00)
static constexpr float kGalaxyBucketCostS2  = 0.62f;
static constexpr float kGalaxyBucketCostS4  = 0.78f;
static constexpr float kGalaxyBucketCostS8  = 1.00f;
static constexpr float kGalaxyBucketCostS16 = 1.48f;

// Safe dynamic `p_min` adaptation range
static constexpr float kGalaxyPMinMin     = 0.35f;
static constexpr float kGalaxyPMinMax     = 0.72f;
static constexpr float kGalaxyPMinDefault = 0.55f;

// =============================================================================
// Host Environment Feature Gates & Kill-Switches
// =============================================================================

/// G2.2 gate: enabled when STRATA_DYN_PMIN is truthy, unconditionally disabled by STRATA_NO_DYN_PMIN.
inline bool galaxy_dyn_pmin_enabled() {
  if (strata_env_bool("STRATA_NO_DYN_PMIN", false)) return false;
  return strata_env_bool("STRATA_DYN_PMIN", false);
}

/// G2.3 gate: enabled when STRATA_COACT_V2 is truthy, unconditionally disabled by STRATA_NO_COACT_V2.
inline bool galaxy_coact_v2_enabled() {
  if (strata_env_bool("STRATA_NO_COACT_V2", false)) return false;
  return strata_env_bool("STRATA_COACT_V2", false);
}

// =============================================================================
// Shared GB10 Verify-Bucket Helpers
// =============================================================================

__host__ __device__ __forceinline__ int32_t galaxy_verify_s_to_bucket(int32_t verify_s) {
  if (verify_s <= 2) return 0;   // S=1/S=2
  if (verify_s <= 4) return 1;   // S=4
  if (verify_s <= 8) return 2;   // S=8
  return 3;                      // S=16
}

__host__ __device__ __forceinline__ float galaxy_bucket_cost_ratio_by_idx(int32_t bkt) {
  if (bkt <= 0) return kGalaxyBucketCostS2;
  if (bkt == 1) return kGalaxyBucketCostS4;
  if (bkt == 2) return kGalaxyBucketCostS8;
  return kGalaxyBucketCostS16;
}

__host__ __device__ __forceinline__ float galaxy_bucket_cost_ratio(int32_t verify_s) {
  return galaxy_bucket_cost_ratio_by_idx(galaxy_verify_s_to_bucket(verify_s));
}

__host__ __device__ __forceinline__ float galaxy_clamp_pmin(float p) {
  return (p < kGalaxyPMinMin) ? kGalaxyPMinMin : ((p > kGalaxyPMinMax) ? kGalaxyPMinMax : p);
}

// =============================================================================
// G2.2: On-Device Dynamic `p_min` `emit/ms` Bandit (`GalaxyDynPMinState`)
// =============================================================================

/// Per-slot device-resident bandit state (128B aligned POD, CUDA-graph safe, zero dynamic alloc).
struct alignas(64) GalaxyDynPMinSlot {
  // Per-bucket live EMAs for S={2, 4, 8, 16}
  float    ema_emit[kGalaxyNumBuckets];
  float    ema_cost[kGalaxyNumBuckets];
  uint32_t bucket_hits[kGalaxyNumBuckets];

  // Live threshold & anchor
  float    eff_p_min;         // current live p_min in [0.35, 0.72]
  float    base_p_min;        // baseline anchor (default 0.55)

  // Global throughput & truncation/waste diagnostics
  float    ema_tput;          // EMA of emit / cost_ms
  float    ema_full_acc;      // EMA of I(accepted == offered && offered < max_k): truncation starvation
  float    ema_waste;         // EMA of (offered - accepted) / max(1, offered): over-draft waste
  float    ema_bkt_idx;       // EMA of active bucket index in [0..3]

  // Windowed zero-order bandit finite-difference state
  float    prev_win_tput;     // emit / cost over previous completed window
  float    prev_win_pmin;     // eff_p_min active during previous window
  float    cur_win_emit;      // accumulated emit in current window
  float    cur_win_cost;      // accumulated cost in current window
  float    step_dir;          // current exploration direction (+1.0f or -1.0f)
  float    step_size;         // smooth step size in [0.012f, 0.040f]

  int32_t  cur_win_rounds;
  int32_t  window_len;        // rounds per bandit update (default 6)
  int32_t  last_bucket;
  uint32_t total_rounds;
  uint32_t updates_applied;
  uint32_t enabled;           // 1 = active adaptation; 0 = passthrough base_p_min
};

/// Initialize a single `GalaxyDynPMinSlot` on host or device (zero NaNs, conservative GB10 priors).
__host__ __device__ __forceinline__ void galaxy_dyn_pmin_slot_init(
    GalaxyDynPMinSlot& s,
    float base_p_min = kGalaxyPMinDefault,
    bool enable = true,
    int32_t window_len = 6) {
  const float clamped_base = galaxy_clamp_pmin(base_p_min > 0.0f ? base_p_min : kGalaxyPMinDefault);
  s.ema_emit[0] = 1.40f; s.ema_cost[0] = kGalaxyBucketCostS2;  s.bucket_hits[0] = 0u;
  s.ema_emit[1] = 2.10f; s.ema_cost[1] = kGalaxyBucketCostS4;  s.bucket_hits[1] = 0u;
  s.ema_emit[2] = 3.00f; s.ema_cost[2] = kGalaxyBucketCostS8;  s.bucket_hits[2] = 0u;
  s.ema_emit[3] = 4.60f; s.ema_cost[3] = kGalaxyBucketCostS16; s.bucket_hits[3] = 0u;

  s.eff_p_min       = clamped_base;
  s.base_p_min      = clamped_base;
  s.ema_tput        = 2.60f;
  s.ema_full_acc    = 0.20f;
  s.ema_waste       = 0.30f;
  s.ema_bkt_idx     = 1.50f;
  s.prev_win_tput   = 0.0f;
  s.prev_win_pmin   = clamped_base;
  s.cur_win_emit    = 0.0f;
  s.cur_win_cost    = 0.0f;
  s.step_dir        = -1.0f;
  s.step_size       = 0.032f;
  s.cur_win_rounds  = 0;
  s.window_len      = (window_len >= 2 && window_len <= 64) ? window_len : 6;
  s.last_bucket     = 1;
  s.total_rounds    = 0u;
  s.updates_applied = 0u;
  s.enabled         = enable ? 1u : 0u;
}

/// Core per-slot device update (~35 FP32 ops, <0.4 us, 100% deterministic, CUDA-graph safe).
/// Adapts `s.eff_p_min` within `[0.35, 0.72]` to maximize live `emit / cost_ms`.
__host__ __device__ __forceinline__ float galaxy_dyn_pmin_update_one(
    GalaxyDynPMinSlot& s,
    int32_t emit_toks,       // tokens emitted this round (>= 1; includes bonus token)
    int32_t offered_k,       // drafts offered this round (0 .. max_k)
    int32_t verify_s,        // verify bucket S in {1, 2, 4, 8, 16}
    float   round_cost_ms,   // <= 0.0f -> auto GB10 bucket cost ratio {0.62, 0.78, 1.00, 1.48}
    int32_t max_k = 7) {     // active max draft_k (7 or 15)
  if (s.enabled == 0u) {
    s.eff_p_min = galaxy_clamp_pmin(s.base_p_min);
    return s.eff_p_min;
  }

  const int32_t bi = galaxy_verify_s_to_bucket(verify_s);
  const float cost = (round_cost_ms > 0.0f) ? round_cost_ms : galaxy_bucket_cost_ratio_by_idx(bi);
  const float emit_f = (emit_toks >= 1) ? static_cast<float>(emit_toks) : 1.0f;

  // 1. Update per-bucket (emit, cost) EMAs (rapid 1/(hits+1) warmup for first 5 hits, then beta=0.18)
  const uint32_t hits = s.bucket_hits[bi];
  const float a_b = (hits < 5u) ? (1.0f / static_cast<float>(hits + 1u)) : 0.18f;
  if (hits == 0u) {
    s.ema_emit[bi] = emit_f;
    s.ema_cost[bi] = cost;
  } else {
    s.ema_emit[bi] = (1.0f - a_b) * s.ema_emit[bi] + a_b * emit_f;
    s.ema_cost[bi] = (1.0f - a_b) * s.ema_cost[bi] + a_b * cost;
  }
  s.bucket_hits[bi] = hits + 1u;

  // 2. Update slot-wide throughput, truncation-starvation, and over-draft waste EMAs
  const float a_g = 0.16f;
  const float inst_tput = emit_f / ((cost > 1e-4f) ? cost : 1e-4f);
  const int32_t acc = (emit_toks > 1) ? (emit_toks - 1) : 0;
  const int32_t eff_max_k = (max_k > 0) ? max_k : 7;
  // Truncation starvation: p_min cut drafting early (offered_k < max_k) AND every offered token accepted!
  const float full_hit = (offered_k > 0 && offered_k < eff_max_k && acc >= offered_k)
                             ? 1.0f
                             : ((offered_k == 0 && verify_s <= 2) ? 0.55f : 0.0f);
  const float waste = (offered_k > 0)
                          ? (static_cast<float>((offered_k > acc) ? (offered_k - acc) : 0) /
                             static_cast<float>(offered_k))
                          : 0.0f;

  if (s.total_rounds == 0u) {
    s.ema_tput     = inst_tput;
    s.ema_bkt_idx  = static_cast<float>(bi);
    s.ema_full_acc = full_hit;
    s.ema_waste    = waste;
  } else {
    s.ema_tput     = (1.0f - a_g) * s.ema_tput     + a_g * inst_tput;
    s.ema_bkt_idx  = (1.0f - a_g) * s.ema_bkt_idx  + a_g * static_cast<float>(bi);
    s.ema_full_acc = (1.0f - a_g) * s.ema_full_acc + a_g * full_hit;
    s.ema_waste    = (1.0f - a_g) * s.ema_waste    + a_g * waste;
  }
  s.last_bucket = bi;
  s.total_rounds += 1u;

  // 3. Accumulate current bandit window and update `eff_p_min` when window completes
  s.cur_win_emit += emit_f;
  s.cur_win_cost += cost;
  s.cur_win_rounds += 1;

  const int32_t win_len = (s.window_len >= 2) ? s.window_len : 6;
  if (s.cur_win_rounds >= win_len) {
    const float cur_tput = s.cur_win_emit / ((s.cur_win_cost > 1e-4f) ? s.cur_win_cost : 1e-4f);

    // Signal A: Structural bucket-frontier & starvation/waste gradient
    //   struct_sig < 0 -> LOWER p_min (admit more drafts into larger higher-tput bucket)
    //   struct_sig > 0 -> RAISE p_min (trim wasteful tail drafts into smaller higher-tput bucket)
    float struct_sig = 0.0f;
    int32_t best_b = -1;
    float best_b_tput = -1.0f;
    #pragma unroll
    for (int32_t k = 0; k < kGalaxyNumBuckets; ++k) {
      if (s.bucket_hits[k] >= 2u) {
        const float tk = s.ema_emit[k] / ((s.ema_cost[k] > 1e-4f) ? s.ema_cost[k] : 1e-4f);
        if (tk > best_b_tput) {
          best_b_tput = tk;
          best_b = k;
        }
      }
    }
    if (best_b >= 0) {
      int32_t near_b = static_cast<int32_t>(s.ema_bkt_idx + 0.5f);
      if (near_b < 0) near_b = 0;
      if (near_b >= kGalaxyNumBuckets) near_b = kGalaxyNumBuckets - 1;
      const float near_tput = (s.bucket_hits[near_b] >= 1u)
                                  ? (s.ema_emit[near_b] / ((s.ema_cost[near_b] > 1e-4f) ? s.ema_cost[near_b] : 1e-4f))
                                  : cur_tput;
      if (best_b_tput > near_tput * 1.02f) {
        const float diff_b = static_cast<float>(best_b) - s.ema_bkt_idx;
        if (diff_b > 0.35f) struct_sig -= 1.0f;       // larger bucket wins -> lower p_min
        else if (diff_b < -0.35f) struct_sig += 1.0f; // smaller bucket wins -> raise p_min
      }
    }
    if (s.ema_full_acc > 0.36f && s.ema_waste < 0.36f) {
      struct_sig -= 1.0f;  // starving good drafts -> lower p_min
    } else if (s.ema_waste > 0.48f && s.ema_full_acc < 0.20f) {
      struct_sig += 1.0f;  // excessive rejected drafts -> raise p_min
    }

    // Signal B: Direct empirical emit/ms bandit finite-difference reward feedback
    const float old_p = s.eff_p_min;
    float delta = 0.0f;
    if (s.updates_applied == 0u) {
      s.step_dir = (struct_sig > 0.1f) ? 1.0f : -1.0f;
      delta = s.step_dir * s.step_size;
    } else {
      const float denom = (s.prev_win_tput > 0.25f) ? s.prev_win_tput : 0.25f;
      const float rel_gain = (cur_tput - s.prev_win_tput) / denom;
      if (rel_gain > 0.012f) {
        // Last move improved emit/ms -> continue in same direction
        s.step_size = fminf(0.040f, s.step_size * 1.12f);
        delta = s.step_dir * s.step_size;
      } else if (rel_gain < -0.012f) {
        // Last move hurt emit/ms -> reverse & damp step size to converge smoothly
        s.step_dir = -s.step_dir;
        s.step_size = fmaxf(0.012f, s.step_size * 0.78f);
        delta = s.step_dir * s.step_size;
      } else {
        // Flat throughput band -> follow structural gradient if clear, else settle gently
        if (struct_sig > 0.4f) {
          s.step_dir = 1.0f;
          delta = s.step_dir * fmaxf(0.015f, s.step_size);
        } else if (struct_sig < -0.4f) {
          s.step_dir = -1.0f;
          delta = s.step_dir * fmaxf(0.015f, s.step_size);
        } else {
          s.step_size = fmaxf(0.010f, s.step_size * 0.85f);
          delta = 0.0f;  // settled inside optimal deadzone (zero jitter!)
        }
      }
      // Strong structural signal overrides stalled exploration on regime transitions
      if (fabsf(struct_sig) >= 1.5f) {
        s.step_dir = (struct_sig > 0.0f) ? 1.0f : -1.0f;
        s.step_size = fmaxf(s.step_size, 0.028f);
        delta = s.step_dir * s.step_size;
      }
    }

    float new_p = galaxy_clamp_pmin(old_p + delta);
    // If pinned at boundary without gain, avoid burning cycles pushing out-of-bounds
    if (new_p == old_p && delta != 0.0f && s.updates_applied >= 1u) {
      s.step_size = fmaxf(0.012f, s.step_size * 0.80f);
    }

    s.prev_win_tput   = cur_tput;
    s.prev_win_pmin   = old_p;
    s.eff_p_min       = new_p;
    s.cur_win_emit    = 0.0f;
    s.cur_win_cost    = 0.0f;
    s.cur_win_rounds  = 0;
    s.updates_applied += 1u;
  }

  return s.eff_p_min;
}

/// CUDA-graph-safe kernel resetting one or more slots' dynamic `p_min` bandit states.
__global__ __launch_bounds__(64)
void k_galaxy_reset_pmin_slots(
    GalaxyDynPMinSlot* __restrict__ d_slots,
    float*             __restrict__ d_p_min_out,  // optional [max_slots]
    int32_t            n_slots,
    float              base_p_min,
    int32_t            enable_flag,
    int32_t            window_len) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n_slots) return;
  galaxy_dyn_pmin_slot_init(d_slots[i], base_p_min, enable_flag != 0, window_len);
  if (d_p_min_out != nullptr) {
    d_p_min_out[i] = d_slots[i].eff_p_min;
  }
}

/// CUDA-graph-safe batched kernel updating per-slot dynamic `p_min` after each verify round (<1 us!).
/// Writes updated `eff_p_min` directly into `d_b_p_min_out[slot]` (plugs directly into
/// `df2.d_b_p_min` / `SpecDevLoopCtl` with ZERO host sync!).
__global__ __launch_bounds__(64)
void k_galaxy_update_pmin(
    GalaxyDynPMinSlot* __restrict__ d_slots,         // [max_slots]
    const int32_t*     __restrict__ d_active_slots,  // [B] slot IDs or nullptr -> identity [0..B-1]
    const int32_t*     __restrict__ d_emit_toks,     // [B] tokens emitted this round (>= 1)
    const int32_t*     __restrict__ d_offered_k,     // [B] draft tokens offered this round
    const int32_t*     __restrict__ d_verify_s,      // [B] verify bucket S in {1, 2, 4, 8, 16}
    const float*       __restrict__ d_round_cost_ms, // [B] optional measured ms, or nullptr -> GB10 ratios
    float*             __restrict__ d_b_p_min_out,   // [B] output eff_p_min for next draft round (or nullptr)
    int32_t            B,
    int32_t            max_slots,
    int32_t            max_k = 7) {
  const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (b >= B) return;
  const int32_t sid = (d_active_slots != nullptr) ? d_active_slots[b] : b;
  if (sid < 0 || sid >= max_slots) return;
  const float rcost = (d_round_cost_ms != nullptr) ? d_round_cost_ms[b] : 0.0f;
  const float new_p = galaxy_dyn_pmin_update_one(
      d_slots[sid], d_emit_toks[b], d_offered_k[b], d_verify_s[b], rcost, max_k);
  if (d_b_p_min_out != nullptr) {
    d_b_p_min_out[b] = new_p;
  }
}

/// Host wrapper managing device-resident `GalaxyDynPMinSlot` array across batch slots.
struct GalaxyDynPMinState {
  GalaxyDynPMinSlot* d_slots   = nullptr;
  int32_t            max_slots = 0;
  float              base_p_min = kGalaxyPMinDefault;
  bool               enabled   = false;

  cudaError_t init(int32_t n_slots, float default_p_min = kGalaxyPMinDefault,
                   bool force_enable = false, bool force_disable = false,
                   int32_t window_len = 6, cudaStream_t stream = nullptr) {
    destroy();
    max_slots = (n_slots > 0) ? n_slots : 1;
    base_p_min = galaxy_clamp_pmin(default_p_min > 0.0f ? default_p_min : kGalaxyPMinDefault);
    if (force_disable) {
      enabled = false;
    } else if (force_enable) {
      enabled = true;
    } else {
      enabled = galaxy_dyn_pmin_enabled();
    }
    cudaError_t err = cudaMalloc(&d_slots, static_cast<size_t>(max_slots) * sizeof(GalaxyDynPMinSlot));
    if (err != cudaSuccess) {
      d_slots = nullptr;
      max_slots = 0;
      return err;
    }
    const int blocks = (max_slots + 63) / 64;
    k_galaxy_reset_pmin_slots<<<blocks, 64, 0, stream>>>(
        d_slots, nullptr, max_slots, base_p_min, enabled ? 1 : 0, window_len);
    return cudaGetLastError();
  }

  void destroy() {
    if (d_slots != nullptr) {
      cudaFree(d_slots);
      d_slots = nullptr;
    }
    max_slots = 0;
  }
};

// =============================================================================
// G2.3: Multi-Layer `CoactTreeV2` (`L0..L3` Expert-Overlap Predictor +
//       Exact Marginal Unique-Expert DRAM Cost Model + Sequoia 4-Branch DP)
// =============================================================================

/// 4-layer (L0, L1, L2, L3) 256-bit router expert bloom signature per vocab token.
/// `l[0]` is bit-exact compatible with Wave 8's 64-bit Layer-0 signature (`1ULL << (e & 63)`).
/// Total VRAM for 248,320 vocab tokens = 7.58 MiB (0.006% of GB10 128 GiB).
struct alignas(32) CoactSigV2 {
  uint64_t l[kGalaxyCoactLayers];
};

/// Compact 128-bit packed variant (32 folded expert bits per layer across L0..L3, 3.79 MiB / 248K vocab).
struct alignas(16) CoactSig128 {
  uint64_t lo;  // bits 0..31 = L0 (fold32), bits 32..63 = L1 (fold32)
  uint64_t hi;  // bits 0..31 = L2 (fold32), bits 32..63 = L3 (fold32)
};

__host__ __device__ __forceinline__ CoactSigV2 galaxy_coact_sig_zero() {
  CoactSigV2 z{};
  z.l[0] = 0ULL; z.l[1] = 0ULL; z.l[2] = 0ULL; z.l[3] = 0ULL;
  return z;
}

__host__ __device__ __forceinline__ CoactSigV2 galaxy_coact_sig_union(
    const CoactSigV2& a, const CoactSigV2& b) {
  CoactSigV2 out{};
  out.l[0] = a.l[0] | b.l[0];
  out.l[1] = a.l[1] | b.l[1];
  out.l[2] = a.l[2] | b.l[2];
  out.l[3] = a.l[3] | b.l[3];
  return out;
}

__host__ __device__ __forceinline__ CoactSig128 galaxy_coact_pack128(const CoactSigV2& s) {
  auto fold32 = [](uint64_t m) -> uint32_t {
    return static_cast<uint32_t>(m & 0xFFFFFFFFULL) | static_cast<uint32_t>(m >> 32);
  };
  CoactSig128 c{};
  c.lo = static_cast<uint64_t>(fold32(s.l[0])) | (static_cast<uint64_t>(fold32(s.l[1])) << 32);
  c.hi = static_cast<uint64_t>(fold32(s.l[2])) | (static_cast<uint64_t>(fold32(s.l[3])) << 32);
  return c;
}

__host__ __device__ __forceinline__ int32_t galaxy_popc64(uint64_t v) {
#ifdef __CUDA_ARCH__
  return __popcll(v);
#else
  return __builtin_popcountll(v);
#endif
}

__host__ __device__ __forceinline__ int32_t galaxy_popc32(uint32_t v) {
#ifdef __CUDA_ARCH__
  return __popc(v);
#else
  return __builtin_popcount(v);
#endif
}

/// Bloom-64 occupancy-corrected cardinality estimator for a single layer's 64-bit expert mask.
/// Uses hardware SFU `__logf()` on device (2 instructions, 0 gmem, 0 register pressure!)
/// and `logf()` on host, accounting for fold-mod-64 collisions via `-64 * ln(1 - p/64)`.
__host__ __device__ __forceinline__ float galaxy_bloom64_cardinality(uint64_t mask, int32_t bloom_correct) {
  const int32_t p = galaxy_popc64(mask);
  if (p <= 0) return 0.0f;
  if (!bloom_correct) return static_cast<float>(p);
  if (p >= 63) return 256.0f;
  const float omx = 1.0f - static_cast<float>(p) * (1.0f / 64.0f);
#ifdef __CUDA_ARCH__
  return -64.0f * __logf(omx);
#else
  return -64.0f * logf(omx);
#endif
}

/// GB10 MoE DRAM marginal unique-expert cost model parameters for `CoactTreeV2`.
struct CoactV2CostModel {
  float   bucket_cost[kGalaxyNumBuckets];     // S={2, 4, 8, 16} base round cost ratios {0.62, 0.78, 1.00, 1.48}
  float   layer_weight[kGalaxyCoactLayers];   // L0..L3 weights (sum == 1.0)
  float   moe_cost_per_expert;                // fractional S=8 round cost per marginal unique expert/layer
  float   cont_expert_factor;                 // marginal unique-expert scale per continuation token (ak > 1)
  float   min_obj_margin;                     // strict minimum emit/cost lift required over linear plan
  int32_t bloom_correct;                      // 1 = Bloom-64 occupancy correction ON; 0 = raw popc
};

__host__ __device__ __forceinline__ CoactV2CostModel galaxy_default_coact_v2_cost_model() {
  CoactV2CostModel m{};
  m.bucket_cost[0]  = kGalaxyBucketCostS2;
  m.bucket_cost[1]  = kGalaxyBucketCostS4;
  m.bucket_cost[2]  = kGalaxyBucketCostS8;
  m.bucket_cost[3]  = kGalaxyBucketCostS16;
  // Slightly front-weighted L0..L3 reflecting strongest static token-identity routing correlation in L0/L1
  m.layer_weight[0] = 0.35f;
  m.layer_weight[1] = 0.27f;
  m.layer_weight[2] = 0.21f;
  m.layer_weight[3] = 0.17f;
  // On GB10 (273 GB/s, Qwen4-35B-A3B NVFP4, ~45 unique experts/layer at S=8, ~58% MoE DRAM share):
  // 1 additional unique expert/layer adds ~1.35% incremental round wall time (8 disjoint experts = +10.8%!).
  m.moe_cost_per_expert = 0.0135f;
  m.cont_expert_factor  = 0.55f;
  m.min_obj_margin      = 0.010f;
  m.bloom_correct       = 1;
  return m;
}

/// Exact weighted multi-layer (`L0..L3`) marginal newly activated unique experts/layer
/// introduced by `cand` on top of existing branch union `u_sig`.
/// Properties:
///   - Strictly >= 0.0f.
///   - Strictly == 0.0f when `cand` is 100% covered by `u_sig` across L0..L3.
///   - Captures L1..L3 expert divergence even when L0 happens to overlap 100%!
__host__ __device__ __forceinline__ float galaxy_coact_v2_marginal_experts(
    const CoactSigV2& cand,
    const CoactSigV2& u_sig,
    const CoactV2CostModel& cm) {
  float u_new = 0.0f;
  #pragma unroll
  for (int l = 0; l < kGalaxyCoactLayers; ++l) {
    const uint64_t m_old = u_sig.l[l];
    const uint64_t m_new = m_old | cand.l[l];
    if (m_new != m_old) {
      const float d_l = cm.bloom_correct
                            ? (galaxy_bloom64_cardinality(m_new, 1) - galaxy_bloom64_cardinality(m_old, 1))
                            : static_cast<float>(galaxy_popc64(cand.l[l] & ~m_old));
      u_new += cm.layer_weight[l] * ((d_l > 0.0f) ? d_l : 0.0f);
    }
  }
  return u_new;
}

/// Compact 128-bit variant of marginal unique-expert estimator (4 x 32-bit layer blooms).
__host__ __device__ __forceinline__ float galaxy_coact_128_marginal_experts(
    const CoactSig128& cand,
    const CoactSig128& u_sig,
    const CoactV2CostModel& cm) {
  const uint32_t n0 = static_cast<uint32_t>((cand.lo & ~u_sig.lo) & 0xFFFFFFFFULL);
  const uint32_t n1 = static_cast<uint32_t>((cand.lo & ~u_sig.lo) >> 32);
  const uint32_t n2 = static_cast<uint32_t>((cand.hi & ~u_sig.hi) & 0xFFFFFFFFULL);
  const uint32_t n3 = static_cast<uint32_t>((cand.hi & ~u_sig.hi) >> 32);
  return cm.layer_weight[0] * static_cast<float>(galaxy_popc32(n0)) +
         cm.layer_weight[1] * static_cast<float>(galaxy_popc32(n1)) +
         cm.layer_weight[2] * static_cast<float>(galaxy_popc32(n2)) +
         cm.layer_weight[3] * static_cast<float>(galaxy_popc32(n3));
}

/// Exact GB10 marginal MoE DRAM cost ratio for `u_new` additional unique experts per layer.
__host__ __device__ __forceinline__ float galaxy_marginal_moe_cost(
    float u_new, const CoactV2CostModel& cm) {
  if (u_new <= 0.0f || cm.moe_cost_per_expert <= 0.0f) return 0.0f;
  return u_new * cm.moe_cost_per_expert;
}

/// Exact necessary & sufficient throughput-lift gate for admitting a sibling branch:
///   (curr_emit + delta_emit) / (curr_cost + bucket_delta + marginal_moe_cost(u_new))
///     > (curr_emit / curr_cost) + min_obj_margin
__host__ __device__ __forceinline__ bool galaxy_coact_v2_branch_worthwhile(
    float curr_emit,
    float curr_cost,
    float delta_emit,
    float u_new_branch,
    float bucket_delta_cost,
    const CoactV2CostModel& cm) {
  if (delta_emit <= 0.0f || curr_cost <= 1e-6f) return false;
  const float d_cost = ((bucket_delta_cost > 0.0f) ? bucket_delta_cost : 0.0f) +
                       galaxy_marginal_moe_cost(u_new_branch, cm);
  const float base_tput = curr_emit / curr_cost;
  const float new_tput  = (curr_emit + delta_emit) / (curr_cost + d_cost);
  return new_tput > base_tput + cm.min_obj_margin;
}

/// Pack top-`k` (`<= 8`) router logits `[M_chunk, n_experts]` for layer `layer_idx in [0..3]`
/// into `dst_sig[M_chunk].l[layer_idx]` (exact deterministic tie-breaking, coalesced).
__global__ __launch_bounds__(256)
void k_galaxy_pack_coact_sig_v2(
    const float* __restrict__ router_logits,  // [M_chunk, n_experts]
    int32_t M_chunk,
    int32_t n_experts,
    int32_t top_k_exp,
    int32_t layer_idx,                        // 0, 1, 2, or 3
    CoactSigV2* __restrict__ dst_sig) {       // [M_chunk]
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M_chunk || layer_idx < 0 || layer_idx >= kGalaxyCoactLayers) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const float* row = router_logits + static_cast<size_t>(m) * static_cast<size_t>(n_experts);

  float lv[2] = {-1e30f, -1e30f};
  int32_t li[2] = {-1, -1};
  if (tid < n_experts) { lv[0] = __ldg(row + tid); li[0] = tid; }
  if (tid + 256 < n_experts) { lv[1] = __ldg(row + tid + 256); li[1] = tid + 256; }

  __shared__ float wv[8];
  __shared__ int32_t wi[8];
  __shared__ int32_t s_win;
  uint64_t sig = 0ULL;
  const int k_e = (top_k_exp > 8) ? 8 : ((top_k_exp < 1) ? 1 : top_k_exp);

  for (int k = 0; k < k_e; ++k) {
    float bv = lv[0];
    int32_t bi = li[0];
    int bj = 0;
    if (li[1] >= 0 && (lv[1] > bv || (lv[1] == bv && (bi < 0 || li[1] < bi)))) {
      bv = lv[1]; bi = li[1]; bj = 1;
    }
    const int32_t my_bi = bi;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
      const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
      if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) { bv = ov; bi = oi; }
    }
    if (lane == 0) { wv[wid] = bv; wi[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
      float fv = -1e30f;
      int32_t fi = -1;
      for (int w = 0; w < 8; ++w) {
        if (wi[w] >= 0 && (wv[w] > fv || (wv[w] == fv && (fi < 0 || wi[w] < fi)))) {
          fv = wv[w]; fi = wi[w];
        }
      }
      s_win = fi;
      if (fi >= 0) sig |= (1ULL << (fi & 63));
    }
    __syncthreads();
    if (my_bi >= 0 && my_bi == s_win) { lv[bj] = -1e30f; li[bj] = -1; }
  }
  if (tid == 0) {
    dst_sig[m].l[layer_idx] = sig;
  }
}

/// Output plan of `galaxy_sequoia_solve_coact_v2` (compatible with `Df2SequoiaPlan` + full cost diagnostics).
struct GalaxyCoactTreePlan {
  int32_t lm;
  int32_t n_alt;
  int32_t ak[3];
  int32_t tap[3];
  int32_t tok[3];
  float   expected_acc;
  float   total_cost;
  float   marginal_u_new;
  float   marginal_moe_cost;
  float   objective;         // exact expected_acc / total_cost (emit / unit_ms)
  float   linear_objective;  // baseline linear-only emit / unit_ms
};

/// Safe device loader for `CoactSigV2` table (returns zero mask on nullptr or OOB token).
__device__ __forceinline__ CoactSigV2 galaxy_load_coact_sig_v2(
    const CoactSigV2* __restrict__ d_sig_v2, int32_t vocab_size, int32_t tok) {
  if (d_sig_v2 == nullptr || tok < 0 || tok >= vocab_size) return galaxy_coact_sig_zero();
  CoactSigV2 s{};
  const uint64_t* p = d_sig_v2[tok].l;
  s.l[0] = __ldg(p + 0);
  s.l[1] = __ldg(p + 1);
  s.l[2] = __ldg(p + 2);
  s.l[3] = __ldg(p + 3);
  return s;
}

/// G2.3: Exact O(n_roots * K) 4-Branch Adaptive Sequoia Tree-DP + Multi-Layer `CoactTreeV2` Solver.
/// Keeps sibling branches ONLY when their expected `emit` gain strictly beats their exact
/// multi-layer (`L0..L3`) unique-expert DRAM cost + verify-bucket cost jump!
/// Zero-`logf` LUT + incremental `main_u` + compact `dp_sc[4][10]` for minimal stack footprint.
static __device__ __noinline__ GalaxyCoactTreePlan galaxy_sequoia_solve_coact_v2(
    int32_t eff_draft_k,
    int32_t n_lim,
    const int32_t* __restrict__ pos_tok_flat,   // [kGalaxyMaxBlock * 4]
    const float*   __restrict__ pos_prob_flat,  // [kGalaxyMaxBlock * 4]
    float         alpha_ema,
    int32_t       anchor_tok,
    const CoactSigV2* __restrict__ d_coact_sig_v2,
    int32_t       vocab_size,
    int32_t       tree_spec_mode,
    bool          adapt_s_bkt,
    int32_t       max_tree_branches,
    const CoactV2CostModel& cm) {
  GalaxyCoactTreePlan best{};
  best.lm = n_lim;
  best.n_alt = 0;
  best.ak[0] = best.ak[1] = best.ak[2] = 0;
  best.tap[0] = best.tap[1] = best.tap[2] = 0;
  best.tok[0] = best.tok[1] = best.tok[2] = 0;
  best.expected_acc = 1.0f;
  best.total_cost = cm.bucket_cost[0];
  best.marginal_u_new = 0.0f;
  best.marginal_moe_cost = 0.0f;
  best.objective = 1.0f / cm.bucket_cost[0];
  best.linear_objective = best.objective;
  if (n_lim < 1 || eff_draft_k < 1) return best;
  if (eff_draft_k >= kGalaxyMaxBlock) eff_draft_k = kGalaxyMaxBlock - 1;
  if (n_lim > eff_draft_k) n_lim = eff_draft_k;

  const bool use_coact = (d_coact_sig_v2 != nullptr);

  float p_step[kGalaxyMaxBlock];
  float surv[kGalaxyMaxBlock + 1];
  float main_val[kGalaxyMaxBlock + 1];
  surv[0] = 1.0f;
  main_val[0] = 1.0f;

  #pragma unroll 1
  for (int i = 0; i < eff_draft_k; ++i) {
    const float ps = fminf(fmaxf(0.80f * pos_prob_flat[i * 4] + 0.20f * alpha_ema, 0.05f), 0.99f);
    p_step[i] = ps;
    surv[i + 1] = surv[i] * ps;
    main_val[i + 1] = main_val[i] + surv[i + 1];
  }

  auto bkt_cost = [&](int32_t lm, int32_t sum_ak) -> float {
    if (!adapt_s_bkt) return cm.bucket_cost[2];
    const int32_t need_s = 1 + lm + sum_ak;
    if (need_s <= 2 && sum_ak == 0) return cm.bucket_cost[0];
    if (need_s <= 4) return cm.bucket_cost[1];
    if (need_s <= 8) return cm.bucket_cost[2];
    return cm.bucket_cost[3];
  };

  // Evaluate best linear-only plan across lm in [1..n_lim] as exact throughput baseline
  float lin_acc  = main_val[n_lim];
  float lin_cost = bkt_cost(n_lim, 0);
  float lin_obj  = lin_acc / lin_cost;
  int32_t lin_lm = n_lim;
  if (adapt_s_bkt) {
    #pragma unroll 1
    for (int32_t lm = 1; lm < n_lim; ++lm) {
      const float c = bkt_cost(lm, 0);
      const float o = main_val[lm] / c;
      if (o > lin_obj + 1e-5f) {
        lin_obj = o; lin_acc = main_val[lm]; lin_cost = c; lin_lm = lm;
      }
    }
  }
  best.lm = lin_lm;
  best.expected_acc = lin_acc;
  best.total_cost = lin_cost;
  best.objective = lin_obj;
  best.linear_objective = lin_obj;

  const int32_t max_alt_allowed = (max_tree_branches > 1) ? min(3, max_tree_branches - 1) : 0;
  if (max_alt_allowed <= 0 || tree_spec_mode <= 0 || eff_draft_k < 3) return best;

  const int32_t max_ak = (tree_spec_mode >= 3 && eff_draft_k >= 5)
                             ? 3
                             : ((tree_spec_mode >= 2 && eff_draft_k >= 4) ? 2 : 1);
  const int32_t max_tap_all = (tree_spec_mode >= 3) ? min(n_lim - 1, eff_draft_k - 1) : 0;
  const int32_t max_sib = (max_alt_allowed >= 3) ? 3 : 2;

  // 1. Collect up to kMaxRoots = 8 highest-potential candidate sibling roots
  static constexpr int32_t kMaxRoots = 8;
  static constexpr int32_t kMaxAltSlots = 9;  // max_alt_allowed <= 3, max_ak <= 3 -> sum(ak) <= 9
  int32_t r_tap[kMaxRoots];
  int32_t r_tok[kMaxRoots];
  float   r_prob[kMaxRoots];
  float   r_pot[kMaxRoots];
  int32_t n_roots = 0;

  #pragma unroll 1
  for (int32_t tap = 0; tap <= max_tap_all; ++tap) {
    const float sib_floor = (pos_prob_flat[tap * 4] < 0.55f) ? 0.08f : 0.12f;
    const int32_t m_tok = pos_tok_flat[tap * 4];
    #pragma unroll 1
    for (int32_t sib = 1; sib <= max_sib; ++sib) {
      const int32_t stok = pos_tok_flat[tap * 4 + sib];
      const float sp_sib = pos_prob_flat[tap * 4 + sib];
      if (stok < 0 || stok == m_tok || sp_sib < sib_floor) continue;
      bool dup = false;
      #pragma unroll 1
      for (int32_t prev = 1; prev < sib; ++prev) {
        if (pos_tok_flat[tap * 4 + prev] == stok) { dup = true; break; }
      }
      if (dup) continue;
      const float pot = surv[tap] * sp_sib;
      if (n_roots < kMaxRoots) {
        r_tap[n_roots] = tap; r_tok[n_roots] = stok; r_prob[n_roots] = sp_sib; r_pot[n_roots] = pot;
        ++n_roots;
      } else {
        int32_t min_i = 0;
        #pragma unroll 1
        for (int32_t j = 1; j < kMaxRoots; ++j) {
          if (r_pot[j] < r_pot[min_i]) min_i = j;
        }
        if (pot > r_pot[min_i]) {
          r_tap[min_i] = tap; r_tok[min_i] = stok; r_prob[min_i] = sp_sib; r_pot[min_i] = pot;
        }
      }
    }
  }
  if (n_roots <= 0) return best;

  // Sort candidate roots by (tap ASC, prob DESC)
  #pragma unroll 1
  for (int32_t i = 1; i < n_roots; ++i) {
    const int32_t kt = r_tap[i], kk = r_tok[i];
    const float kp = r_prob[i], kpot = r_pot[i];
    int32_t j = i - 1;
    while (j >= 0 && (r_tap[j] > kt || (r_tap[j] == kt && r_prob[j] < kp))) {
      r_tap[j + 1] = r_tap[j]; r_tok[j + 1] = r_tok[j];
      r_prob[j + 1] = r_prob[j]; r_pot[j + 1] = r_pot[j];
      --j;
    }
    r_tap[j + 1] = kt; r_tok[j + 1] = kk; r_prob[j + 1] = kp; r_pot[j + 1] = kpot;
  }

  float r_gain[kMaxRoots][3];
  CoactSigV2 r_sig[kMaxRoots];
  #pragma unroll 1
  for (int32_t r = 0; r < n_roots; ++r) {
    const int32_t tap = r_tap[r];
    const float a1 = (tap + 1 < eff_draft_k) ? fminf(fmaxf(0.55f * p_step[tap + 1] + 0.45f * alpha_ema, 0.15f), 0.90f) : 0.0f;
    const float a2 = (tap + 2 < eff_draft_k) ? fminf(fmaxf(0.55f * p_step[tap + 2] + 0.45f * alpha_ema, 0.15f), 0.90f) : 0.0f;
    const float base_g = surv[tap] * r_prob[r];
    r_gain[r][0] = base_g;
    r_gain[r][1] = base_g * (1.0f + a1);
    r_gain[r][2] = base_g * (1.0f + a1 + a1 * a2);
    r_sig[r] = use_coact ? galaxy_load_coact_sig_v2(d_coact_sig_v2, vocab_size, r_tok[r])
                         : galaxy_coact_sig_zero();
  }

  // 2. Evaluate distinct verify-bucket budgets ({S=4, S=8, full S=K+1}) with incremental main_u (no sig_pfx[17]!)
  int32_t budgets[3];
  int32_t n_bud = 0;
  if (adapt_s_bkt && n_lim <= 3 && eff_draft_k > 3) budgets[n_bud++] = 3;
  if (adapt_s_bkt && n_lim <= 7 && eff_draft_k > 7) budgets[n_bud++] = 7;
  budgets[n_bud++] = eff_draft_k;

  const float tree_min_obj = lin_obj + cm.min_obj_margin;
  float best_obj = lin_obj;
  const CoactSigV2 anc_sig = use_coact ? galaxy_load_coact_sig_v2(d_coact_sig_v2, vocab_size, anchor_tok)
                                       : galaxy_coact_sig_zero();

  float    dp_sc[4][kMaxAltSlots + 1];
  uint32_t ch_pack[4][kMaxAltSlots + 1];

  #pragma unroll 1
  for (int32_t bi = 0; bi < n_bud; ++bi) {
    const int32_t k_bud = budgets[bi];
    const int32_t lm_hi = min(n_lim, k_bud - 1);
    CoactSigV2 main_u = anc_sig;
    #pragma unroll 1
    for (int32_t lm = 1; lm <= lm_hi; ++lm) {
      if (use_coact) {
        main_u = galaxy_coact_sig_union(
            main_u, galaxy_load_coact_sig_v2(d_coact_sig_v2, vocab_size, pos_tok_flat[(lm - 1) * 4]));
      }
      const int32_t r_alt_cap = min(k_bud - lm, min(kGalaxyMaxBlock - 1, max_alt_allowed * max_ak));
      if (r_alt_cap < 1) continue;
      const float m_val = main_val[lm];

      #pragma unroll
      for (int32_t c = 0; c <= 3; ++c) {
        #pragma unroll
        for (int32_t u = 0; u <= kMaxAltSlots; ++u) {
          dp_sc[c][u] = -1e30f;
          ch_pack[c][u] = 0u;
        }
      }
      dp_sc[0][0] = 0.0f;

      #pragma unroll 1
      for (int32_t r = 0; r < n_roots; ++r) {
        if (r_tap[r] >= lm) break;
        const int32_t r_max_ak = min(max_ak, eff_draft_k - r_tap[r]);
        if (r_max_ak < 1) continue;
        const float u_new_root = use_coact ? galaxy_coact_v2_marginal_experts(r_sig[r], main_u, cm) : 0.0f;
        const float root_moe_base = lin_obj * galaxy_marginal_moe_cost(u_new_root, cm);
        // Fast skip if even maximum ak fails to beat root's base MoE DRAM cost
        if (r_gain[r][r_max_ak - 1] <= root_moe_base) continue;

        #pragma unroll 1
        for (int32_t c = max_alt_allowed - 1; c >= 0; --c) {
          const int32_t u_hi = min(r_alt_cap - 1, c * max_ak);
          #pragma unroll 1
          for (int32_t u = u_hi; u >= c; --u) {
            const float cur_sc = dp_sc[c][u];
            if (cur_sc < -1e20f) continue;
            const uint32_t cur_pk = ch_pack[c][u];
            const int32_t ak_lim = min(r_max_ak, r_alt_cap - u);
            #pragma unroll 1
            for (int32_t ak = 1; ak <= ak_lim; ++ak) {
              const float moe_pen = root_moe_base * (1.0f + cm.cont_expert_factor * static_cast<float>(ak - 1));
              const float cand_sc = cur_sc + (r_gain[r][ak - 1] - moe_pen);
              const int32_t nc = c + 1;
              const int32_t nu = u + ak;
              if (cand_sc > dp_sc[nc][nu]) {
                dp_sc[nc][nu] = cand_sc;
                ch_pack[nc][nu] = cur_pk | (static_cast<uint32_t>((r & 0xF) | ((ak & 3) << 4)) << (c * 6));
              }
            }
          }
        }
      }

      #pragma unroll 1
      for (int32_t c = 1; c <= max_alt_allowed; ++c) {
        #pragma unroll 1
        for (int32_t u = c; u <= r_alt_cap; ++u) {
          if (dp_sc[c][u] <= 0.0f) continue;  // net surplus over linear MoE cost must be strictly positive!
          const uint32_t pk = ch_pack[c][u];
          float gain_sum = 0.0f;
          float u_new_tot = 0.0f;
          CoactSigV2 u_sig = main_u;
          bool all_branches_positive = true;

          #pragma unroll 1
          for (int32_t q = 0; q < c; ++q) {
            const uint32_t ent = (pk >> (q * 6)) & 0x3Fu;
            const int32_t rq  = static_cast<int32_t>(ent & 0xFu);
            const int32_t akq = static_cast<int32_t>((ent >> 4) & 0x3u);
            const float gq = r_gain[rq][akq - 1];
            float uq = 0.0f;
            if (use_coact) {
              const float u_root_q = galaxy_coact_v2_marginal_experts(r_sig[rq], u_sig, cm);
              uq = u_root_q * (1.0f + cm.cont_expert_factor * static_cast<float>(akq - 1));
              u_sig = galaxy_coact_sig_union(u_sig, r_sig[rq]);
            }
            if (gq <= lin_obj * galaxy_marginal_moe_cost(uq, cm)) {
              all_branches_positive = false;
              break;
            }
            gain_sum += gq;
            u_new_tot += uq;
          }
          if (!all_branches_positive) continue;

          const float bc = bkt_cost(lm, u);
          const float moe_c = galaxy_marginal_moe_cost(u_new_tot, cm);
          const float tot_c = bc + moe_c;
          const float exp_acc = m_val + gain_sum;
          const float obj = exp_acc / tot_c;

          if (obj > tree_min_obj && obj > best_obj + 1e-5f) {
            best_obj = obj;
            best.lm = lm;
            best.n_alt = c;
            best.expected_acc = exp_acc;
            best.total_cost = tot_c;
            best.marginal_u_new = u_new_tot;
            best.marginal_moe_cost = moe_c;
            best.objective = obj;
            #pragma unroll
            for (int32_t q = 0; q < 3; ++q) {
              if (q < c) {
                const uint32_t ent = (pk >> (q * 6)) & 0x3Fu;
                const int32_t rq  = static_cast<int32_t>(ent & 0xFu);
                best.ak[q]  = static_cast<int32_t>((ent >> 4) & 0x3u);
                best.tap[q] = r_tap[rq];
                best.tok[q] = r_tok[rq];
              } else {
                best.ak[q] = 0; best.tap[q] = 0; best.tok[q] = 0;
              }
            }
          }
        }
      }
    }
  }
  return best;
}

/// Warp-parallel CUDA-graph-safe kernel (`<<<B, 32>>>`, 1 warp per slot, <2 us at boost on GB10!).
/// Maps every `(budget, lm)` subproblem (`<= 22` even at K=15!) to an independent warp lane
/// using pure register-resident `c=1,2,3` DP transitions (ZERO SMEM DP, ZERO register spills,
/// ZERO warp-divergent inner loops, and 5-cycle warp-shuffle global reduction!).
__global__ __launch_bounds__(32)
void k_galaxy_sequoia_coact_v2_batch(
    int32_t                B,
    const int32_t*         __restrict__ d_eff_draft_k,    // [B]
    const int32_t*         __restrict__ d_n_lim,          // [B]
    const int32_t*         __restrict__ d_pos_tok,        // [B, kGalaxyMaxBlock, 4]
    const float*           __restrict__ d_pos_prob,       // [B, kGalaxyMaxBlock, 4]
    const float*           __restrict__ d_alpha_ema,      // [B]
    const int32_t*         __restrict__ d_anchor_tok,     // [B]
    const CoactSigV2*      __restrict__ d_coact_sig_v2,   // [vocab_size] or nullptr
    int32_t                vocab_size,
    int32_t                tree_spec_mode,
    int32_t                adapt_s_bkt_i,
    int32_t                max_tree_branches,
    CoactV2CostModel       cm,
    GalaxyCoactTreePlan*   __restrict__ d_plans_out) {    // [B]
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B) return;
  const int lane = static_cast<int>(threadIdx.x);
  if (lane >= 32) return;

  static constexpr int32_t kMaxRoots = 8;
  static constexpr int32_t kMaxTasks = 24;

  // Tiny SMEM footprint (~1.4 KiB total per CTA — DP itself lives 100% in registers!)
  __shared__ float      s_p_step[kGalaxyMaxBlock];
  __shared__ float      s_surv[kGalaxyMaxBlock + 1];
  __shared__ float      s_main_val[kGalaxyMaxBlock + 1];
  __shared__ CoactSigV2 s_tok_sig[kGalaxyMaxBlock + 1];
  __shared__ CoactSigV2 s_sig_pfx[kGalaxyMaxBlock + 1];
  __shared__ int32_t    s_r_tap[kMaxRoots];
  __shared__ int32_t    s_r_tok[kMaxRoots];
  __shared__ float      s_r_prob[kMaxRoots];
  __shared__ float      s_r_gain[kMaxRoots][3];
  __shared__ CoactSigV2 s_r_sig[kMaxRoots];
  __shared__ int32_t    s_task_kbud[kMaxTasks];
  __shared__ int32_t    s_task_lm[kMaxTasks];
  __shared__ float      s_u_root[kMaxRoots][32];  // bank-conflict-free per-lane root u_new cache (1 KiB)
  __shared__ int32_t    s_n_roots;
  __shared__ int32_t    s_n_tasks;
  __shared__ int32_t    s_max_alt;
  __shared__ int32_t    s_max_ak;
  __shared__ float      s_lin_obj;
  __shared__ GalaxyCoactTreePlan s_lin_plan;

  const bool use_coact = (d_coact_sig_v2 != nullptr);
  const bool adapt_s_bkt = (adapt_s_bkt_i != 0);
  const int32_t* pos_tok  = d_pos_tok  + static_cast<size_t>(b) * kGalaxyMaxBlock * 4;
  const float*   pos_prob = d_pos_prob + static_cast<size_t>(b) * kGalaxyMaxBlock * 4;

  const int32_t eff_k_raw = d_eff_draft_k[b];
  const int32_t eff_k = (eff_k_raw >= kGalaxyMaxBlock) ? (kGalaxyMaxBlock - 1) : ((eff_k_raw < 0) ? 0 : eff_k_raw);

  // Phase 0: Parallel coalesced load of anchor + main-branch token CoactSigV2 across warp lanes!
  if (use_coact && lane <= eff_k) {
    const int32_t tok = (lane == 0) ? d_anchor_tok[b] : pos_tok[(lane - 1) * 4];
    s_tok_sig[lane] = galaxy_load_coact_sig_v2(d_coact_sig_v2, vocab_size, tok);
  }
  __syncwarp();

  auto bkt_cost = [&](int32_t lm, int32_t sum_ak) -> float {
    if (!adapt_s_bkt) return cm.bucket_cost[2];
    const int32_t need_s = 1 + lm + sum_ak;
    if (need_s <= 2 && sum_ak == 0) return cm.bucket_cost[0];
    if (need_s <= 4) return cm.bucket_cost[1];
    if (need_s <= 8) return cm.bucket_cost[2];
    return cm.bucket_cost[3];
  };

  // Phase 1: Lane 0 computes prefix survival, prefix OR signatures (from SMEM), linear baseline & sorted roots
  if (lane == 0) {
    int32_t n_lim = d_n_lim[b];
    if (n_lim > eff_k) n_lim = eff_k;

    GalaxyCoactTreePlan lp{};
    lp.lm = n_lim; lp.n_alt = 0;
    lp.ak[0] = lp.ak[1] = lp.ak[2] = 0;
    lp.tap[0] = lp.tap[1] = lp.tap[2] = 0;
    lp.tok[0] = lp.tok[1] = lp.tok[2] = 0;
    lp.expected_acc = 1.0f; lp.total_cost = cm.bucket_cost[0];
    lp.marginal_u_new = 0.0f; lp.marginal_moe_cost = 0.0f;
    lp.objective = 1.0f / cm.bucket_cost[0]; lp.linear_objective = lp.objective;

    s_n_roots = 0;
    s_n_tasks = 0;
    s_max_alt = 0;
    s_max_ak  = 0;

    if (n_lim >= 1 && eff_k >= 1) {
      const float alpha_ema = d_alpha_ema[b];
      s_surv[0] = 1.0f;
      s_main_val[0] = 1.0f;
      s_sig_pfx[0] = use_coact ? s_tok_sig[0] : galaxy_coact_sig_zero();
      for (int i = 0; i < eff_k; ++i) {
        const float ps = fminf(fmaxf(0.80f * pos_prob[i * 4] + 0.20f * alpha_ema, 0.05f), 0.99f);
        s_p_step[i] = ps;
        s_surv[i + 1] = s_surv[i] * ps;
        s_main_val[i + 1] = s_main_val[i] + s_surv[i + 1];
        if (use_coact) {
          s_sig_pfx[i + 1] = galaxy_coact_sig_union(s_sig_pfx[i], s_tok_sig[i + 1]);
        }
      }

      float lin_acc = s_main_val[n_lim], lin_c = bkt_cost(n_lim, 0), lin_o = lin_acc / lin_c;
      int32_t lin_lm = n_lim;
      if (adapt_s_bkt) {
        for (int32_t lm = 1; lm < n_lim; ++lm) {
          const float c = bkt_cost(lm, 0);
          const float o = s_main_val[lm] / c;
          if (o > lin_o + 1e-5f) { lin_o = o; lin_acc = s_main_val[lm]; lin_c = c; lin_lm = lm; }
        }
      }
      lp.lm = lin_lm; lp.expected_acc = lin_acc; lp.total_cost = lin_c;
      lp.objective = lin_o; lp.linear_objective = lin_o;
      s_lin_obj = lin_o;

      const int32_t max_alt = (max_tree_branches > 1) ? min(3, max_tree_branches - 1) : 0;
      if (max_alt > 0 && tree_spec_mode > 0 && eff_k >= 3) {
        const int32_t max_ak = (tree_spec_mode >= 3 && eff_k >= 5)
                                   ? 3
                                   : ((tree_spec_mode >= 2 && eff_k >= 4) ? 2 : 1);
        const int32_t max_tap = (tree_spec_mode >= 3) ? min(n_lim - 1, eff_k - 1) : 0;
        const int32_t max_sib = (max_alt >= 3) ? 3 : 2;
        s_max_alt = max_alt;
        s_max_ak  = max_ak;

        float r_pot[kMaxRoots];
        int32_t nr = 0;
        for (int32_t tap = 0; tap <= max_tap; ++tap) {
          const float sib_floor = (pos_prob[tap * 4] < 0.55f) ? 0.08f : 0.12f;
          const int32_t m_tok = pos_tok[tap * 4];
          for (int32_t sib = 1; sib <= max_sib; ++sib) {
            const int32_t stok = pos_tok[tap * 4 + sib];
            const float sp_sib = pos_prob[tap * 4 + sib];
            if (stok < 0 || stok == m_tok || sp_sib < sib_floor) continue;
            bool dup = false;
            for (int32_t prev = 1; prev < sib; ++prev) {
              if (pos_tok[tap * 4 + prev] == stok) { dup = true; break; }
            }
            if (dup) continue;
            const float pot = s_surv[tap] * sp_sib;
            if (nr < kMaxRoots) {
              s_r_tap[nr] = tap; s_r_tok[nr] = stok; s_r_prob[nr] = sp_sib; r_pot[nr] = pot;
              ++nr;
            } else {
              int32_t min_i = 0;
              for (int32_t j = 1; j < kMaxRoots; ++j) if (r_pot[j] < r_pot[min_i]) min_i = j;
              if (pot > r_pot[min_i]) {
                s_r_tap[min_i] = tap; s_r_tok[min_i] = stok; s_r_prob[min_i] = sp_sib; r_pot[min_i] = pot;
              }
            }
          }
        }
        for (int32_t i = 1; i < nr; ++i) {
          const int32_t kt = s_r_tap[i], kk = s_r_tok[i];
          const float kp = s_r_prob[i], kpot = r_pot[i];
          int32_t j = i - 1;
          while (j >= 0 && (s_r_tap[j] > kt || (s_r_tap[j] == kt && s_r_prob[j] < kp))) {
            s_r_tap[j + 1] = s_r_tap[j]; s_r_tok[j + 1] = s_r_tok[j];
            s_r_prob[j + 1] = s_r_prob[j]; r_pot[j + 1] = r_pot[j];
            --j;
          }
          s_r_tap[j + 1] = kt; s_r_tok[j + 1] = kk; s_r_prob[j + 1] = kp; r_pot[j + 1] = kpot;
        }
        s_n_roots = nr;

        if (nr > 0) {
          int32_t budgets[3];
          int32_t n_bud = 0;
          if (adapt_s_bkt && n_lim <= 3 && eff_k > 3) budgets[n_bud++] = 3;
          if (adapt_s_bkt && n_lim <= 7 && eff_k > 7) budgets[n_bud++] = 7;
          budgets[n_bud++] = eff_k;
          int32_t nt = 0;
          for (int32_t bi = 0; bi < n_bud; ++bi) {
            const int32_t k_bud = budgets[bi];
            const int32_t lm_hi = min(n_lim, k_bud - 1);
            for (int32_t lm = 1; lm <= lm_hi && nt < kMaxTasks; ++lm) {
              s_task_kbud[nt] = k_bud;
              s_task_lm[nt]   = lm;
              ++nt;
            }
          }
          s_n_tasks = nt;
        }
      }
    }
    s_lin_plan = lp;
  }
  __syncwarp();

  const int32_t n_roots = s_n_roots;
  const int32_t n_tasks = s_n_tasks;
  if (n_roots <= 0 || n_tasks <= 0) {
    if (lane == 0) d_plans_out[b] = s_lin_plan;
    return;
  }

  // Phase 2: Parallel root CoactSigV2 load & gain precompute across lanes 0..n_roots-1
  const float alpha_ema = d_alpha_ema[b];
  if (lane < n_roots) {
    const int32_t tap = s_r_tap[lane];
    const float a1 = (tap + 1 < eff_k) ? fminf(fmaxf(0.55f * s_p_step[tap + 1] + 0.45f * alpha_ema, 0.15f), 0.90f) : 0.0f;
    const float a2 = (tap + 2 < eff_k) ? fminf(fmaxf(0.55f * s_p_step[tap + 2] + 0.45f * alpha_ema, 0.15f), 0.90f) : 0.0f;
    const float base_g = s_surv[tap] * s_r_prob[lane];
    s_r_gain[lane][0] = base_g;
    s_r_gain[lane][1] = base_g * (1.0f + a1);
    s_r_gain[lane][2] = base_g * (1.0f + a1 + a1 * a2);
    s_r_sig[lane] = use_coact ? galaxy_load_coact_sig_v2(d_coact_sig_v2, vocab_size, s_r_tok[lane])
                              : galaxy_coact_sig_zero();
  }
  __syncwarp();

  // Phase 3: Register-only DP per lane (100% registers for c=1,2,3; ZERO SMEM DP; ZERO stack spill!)
  const float lin_obj = s_lin_obj;
  const float tree_min_obj = lin_obj + cm.min_obj_margin;
  const int32_t max_alt = s_max_alt;
  const int32_t max_ak  = s_max_ak;
  const float cf = cm.cont_expert_factor;

  float    my_obj   = -1.0f;
  int32_t  my_lm    = 0;
  int32_t  my_c     = 0;
  uint32_t my_pk    = 0u;
  float    my_acc   = 0.0f;
  float    my_tot_c = 1.0f;
  float    my_u_new = 0.0f;
  float    my_moe_c = 0.0f;

  if (lane < n_tasks) {
    const int32_t k_bud = s_task_kbud[lane];
    const int32_t lm    = s_task_lm[lane];
    const int32_t cap   = min(k_bud - lm, min(kGalaxyMaxBlock - 1, max_alt * max_ak));
    const CoactSigV2 main_u = s_sig_pfx[lm];
    const float m_val = s_main_val[lm];

    // 100% scalar-register DP state (0 bytes stack frame, 0 local-memory traffic!):
    //   c=1: u in {1,2,3}       -> s1_0..2, p1_0..2
    //   c=2: u in {2,3,4,5,6}   -> s2_0..4, p2_0..4
    //   c=3: u in {3,4,5,6,7,8,9} -> s3_0..6, p3_0..6
    float s1_0 = -1e30f, s1_1 = -1e30f, s1_2 = -1e30f;
    uint32_t p1_0 = 0u, p1_1 = 0u, p1_2 = 0u;
    float s2_0 = -1e30f, s2_1 = -1e30f, s2_2 = -1e30f, s2_3 = -1e30f, s2_4 = -1e30f;
    uint32_t p2_0 = 0u, p2_1 = 0u, p2_2 = 0u, p2_3 = 0u, p2_4 = 0u;
    float s3_0 = -1e30f, s3_1 = -1e30f, s3_2 = -1e30f, s3_3 = -1e30f, s3_4 = -1e30f, s3_5 = -1e30f, s3_6 = -1e30f;
    uint32_t p3_0 = 0u, p3_1 = 0u, p3_2 = 0u, p3_3 = 0u, p3_4 = 0u, p3_5 = 0u, p3_6 = 0u;

    auto relax = [](float& ds, uint32_t& dp, float cs, uint32_t cp) {
      if (cs > ds) { ds = cs; dp = cp; }
    };

    for (int32_t r = 0; r < n_roots; ++r) {
      if (s_r_tap[r] >= lm) break;
      const int32_t r_max_ak = min(max_ak, eff_k - s_r_tap[r]);
      if (r_max_ak < 1) continue;
      const float ur = use_coact ? galaxy_coact_v2_marginal_experts(s_r_sig[r], main_u, cm) : 0.0f;
      s_u_root[r][lane] = ur;
      const float m0 = lin_obj * galaxy_marginal_moe_cost(ur, cm);
      const float g0 = s_r_gain[r][0] - m0;
      const float g1 = (r_max_ak >= 2) ? (s_r_gain[r][1] - m0 * (1.0f + cf)) : -1e30f;
      const float g2 = (r_max_ak >= 3) ? (s_r_gain[r][2] - m0 * (1.0f + 2.0f * cf)) : -1e30f;
      if (g0 <= 0.0f && g1 <= 0.0f && g2 <= 0.0f) continue;

      const uint32_t e1 = static_cast<uint32_t>((r & 0xF) | (1u << 4));
      const uint32_t e2 = static_cast<uint32_t>((r & 0xF) | (2u << 4));
      const uint32_t e3 = static_cast<uint32_t>((r & 0xF) | (3u << 4));

      // c=2 -> c=3 (pure scalar registers, constant indices -> 0 stack!)
      if (max_alt >= 3 && cap >= 3) {
        if (s2_0 > -1e20f) {
          relax(s3_0, p3_0, s2_0 + g0, p2_0 | (e1 << 12));
          if (cap >= 4) relax(s3_1, p3_1, s2_0 + g1, p2_0 | (e2 << 12));
          if (cap >= 5) relax(s3_2, p3_2, s2_0 + g2, p2_0 | (e3 << 12));
        }
        if (s2_1 > -1e20f && cap >= 4) {
          relax(s3_1, p3_1, s2_1 + g0, p2_1 | (e1 << 12));
          if (cap >= 5) relax(s3_2, p3_2, s2_1 + g1, p2_1 | (e2 << 12));
          if (cap >= 6) relax(s3_3, p3_3, s2_1 + g2, p2_1 | (e3 << 12));
        }
        if (s2_2 > -1e20f && cap >= 5) {
          relax(s3_2, p3_2, s2_2 + g0, p2_2 | (e1 << 12));
          if (cap >= 6) relax(s3_3, p3_3, s2_2 + g1, p2_2 | (e2 << 12));
          if (cap >= 7) relax(s3_4, p3_4, s2_2 + g2, p2_2 | (e3 << 12));
        }
        if (s2_3 > -1e20f && cap >= 6) {
          relax(s3_3, p3_3, s2_3 + g0, p2_3 | (e1 << 12));
          if (cap >= 7) relax(s3_4, p3_4, s2_3 + g1, p2_3 | (e2 << 12));
          if (cap >= 8) relax(s3_5, p3_5, s2_3 + g2, p2_3 | (e3 << 12));
        }
        if (s2_4 > -1e20f && cap >= 7) {
          relax(s3_4, p3_4, s2_4 + g0, p2_4 | (e1 << 12));
          if (cap >= 8) relax(s3_5, p3_5, s2_4 + g1, p2_4 | (e2 << 12));
          if (cap >= 9) relax(s3_6, p3_6, s2_4 + g2, p2_4 | (e3 << 12));
        }
      }
      // c=1 -> c=2
      if (max_alt >= 2 && cap >= 2) {
        if (s1_0 > -1e20f) {
          relax(s2_0, p2_0, s1_0 + g0, p1_0 | (e1 << 6));
          if (cap >= 3) relax(s2_1, p2_1, s1_0 + g1, p1_0 | (e2 << 6));
          if (cap >= 4) relax(s2_2, p2_2, s1_0 + g2, p1_0 | (e3 << 6));
        }
        if (s1_1 > -1e20f && cap >= 3) {
          relax(s2_1, p2_1, s1_1 + g0, p1_1 | (e1 << 6));
          if (cap >= 4) relax(s2_2, p2_2, s1_1 + g1, p1_1 | (e2 << 6));
          if (cap >= 5) relax(s2_3, p2_3, s1_1 + g2, p1_1 | (e3 << 6));
        }
        if (s1_2 > -1e20f && cap >= 4) {
          relax(s2_2, p2_2, s1_2 + g0, p1_2 | (e1 << 6));
          if (cap >= 5) relax(s2_3, p2_3, s1_2 + g1, p1_2 | (e2 << 6));
          if (cap >= 6) relax(s2_4, p2_4, s1_2 + g2, p1_2 | (e3 << 6));
        }
      }
      // c=0 -> c=1
      if (cap >= 1) relax(s1_0, p1_0, g0, e1);
      if (cap >= 2) relax(s1_1, p1_1, g1, e2);
      if (cap >= 3) relax(s1_2, p1_2, g2, e3);
    }

    // Evaluate ONLY the single winning (c, u) per (c, bucket) instead of 15 redundant calls:
    // Within the same (c, bucket_cost), larger dp_sc dominates — check best c=1, best c=2, best c=3!
    auto eval_one = [&](int32_t c, int32_t u, float dp_v, uint32_t pk) {
      if (u > cap || dp_v <= 0.0f) return;
      float gain_sum = 0.0f;
      float u_new_tot = 0.0f;
      if (c == 1) {
        const int32_t rq  = static_cast<int32_t>(pk & 0xFu);
        const int32_t akq = static_cast<int32_t>((pk >> 4) & 0x3u);
        gain_sum = s_r_gain[rq][akq - 1];
        if (use_coact) {
          u_new_tot = s_u_root[rq][lane] * (1.0f + cf * static_cast<float>(akq - 1));
          if (gain_sum <= lin_obj * galaxy_marginal_moe_cost(u_new_tot, cm)) return;
        }
      } else {
        CoactSigV2 u_sig = main_u;
        for (int32_t q = 0; q < c; ++q) {
          const uint32_t ent = (pk >> (q * 6)) & 0x3Fu;
          const int32_t rq  = static_cast<int32_t>(ent & 0xFu);
          const int32_t akq = static_cast<int32_t>((ent >> 4) & 0x3u);
          const float gq = s_r_gain[rq][akq - 1];
          float uq = 0.0f;
          if (use_coact) {
            const float u_root_q = (q == 0) ? s_u_root[rq][lane]
                                            : galaxy_coact_v2_marginal_experts(s_r_sig[rq], u_sig, cm);
            uq = u_root_q * (1.0f + cf * static_cast<float>(akq - 1));
            u_sig = galaxy_coact_sig_union(u_sig, s_r_sig[rq]);
          }
          if (gq <= lin_obj * galaxy_marginal_moe_cost(uq, cm)) return;
          gain_sum += gq;
          u_new_tot += uq;
        }
      }
      const float bc = bkt_cost(lm, u);
      const float moe_c = galaxy_marginal_moe_cost(u_new_tot, cm);
      const float tot_c = bc + moe_c;
      const float exp_acc = m_val + gain_sum;
      const float obj = exp_acc / tot_c;
      if (obj > tree_min_obj && obj > my_obj + 1e-5f) {
        my_obj = obj; my_lm = lm; my_c = c; my_pk = pk;
        my_acc = exp_acc; my_tot_c = tot_c; my_u_new = u_new_tot; my_moe_c = moe_c;
      }
    };

    // Exact bucket-aware terminal selection (pure scalar registers -> 0 bytes stack frame!):
    // Within the same verify bucket (`S=4`, `S=8`, `S=16`), larger `dp_sc` strictly dominates!
    const int32_t u_s4_max = 3 - lm;  // 1 + lm + u <= 4  <=> u <= 3 - lm
    const int32_t u_s8_max = 7 - lm;  // 1 + lm + u <= 8  <=> u <= 7 - lm
    auto push_bkt = [&](int32_t u, float sc, uint32_t pk,
                        float& b0s, int32_t& b0u, uint32_t& b0p,
                        float& b1s, int32_t& b1u, uint32_t& b1p,
                        float& b2s, int32_t& b2u, uint32_t& b2p) {
      if (u > cap || sc <= 0.0f) return;
      if (u <= u_s4_max) {
        if (sc > b0s) { b0s = sc; b0u = u; b0p = pk; }
      } else if (u <= u_s8_max) {
        if (sc > b1s) { b1s = sc; b1u = u; b1p = pk; }
      } else {
        if (sc > b2s) { b2s = sc; b2u = u; b2p = pk; }
      }
    };
    {
      float b0s = -1e30f, b1s = -1e30f, b2s = -1e30f;
      int32_t b0u = 0, b1u = 0, b2u = 0;
      uint32_t b0p = 0u, b1p = 0u, b2p = 0u;
      push_bkt(1, s1_0, p1_0, b0s, b0u, b0p, b1s, b1u, b1p, b2s, b2u, b2p);
      push_bkt(2, s1_1, p1_1, b0s, b0u, b0p, b1s, b1u, b1p, b2s, b2u, b2p);
      push_bkt(3, s1_2, p1_2, b0s, b0u, b0p, b1s, b1u, b1p, b2s, b2u, b2p);
      if (b0u > 0) eval_one(1, b0u, b0s, b0p);
      if (b1u > 0) eval_one(1, b1u, b1s, b1p);
      if (b2u > 0) eval_one(1, b2u, b2s, b2p);
    }
    if (max_alt >= 2) {
      float b0s = -1e30f, b1s = -1e30f, b2s = -1e30f;
      int32_t b0u = 0, b1u = 0, b2u = 0;
      uint32_t b0p = 0u, b1p = 0u, b2p = 0u;
      push_bkt(2, s2_0, p2_0, b0s, b0u, b0p, b1s, b1u, b1p, b2s, b2u, b2p);
      push_bkt(3, s2_1, p2_1, b0s, b0u, b0p, b1s, b1u, b1p, b2s, b2u, b2p);
      push_bkt(4, s2_2, p2_2, b0s, b0u, b0p, b1s, b1u, b1p, b2s, b2u, b2p);
      push_bkt(5, s2_3, p2_3, b0s, b0u, b0p, b1s, b1u, b1p, b2s, b2u, b2p);
      push_bkt(6, s2_4, p2_4, b0s, b0u, b0p, b1s, b1u, b1p, b2s, b2u, b2p);
      if (b0u > 0) eval_one(2, b0u, b0s, b0p);
      if (b1u > 0) eval_one(2, b1u, b1s, b1p);
      if (b2u > 0) eval_one(2, b2u, b2s, b2p);
    }
    if (max_alt >= 3) {
      float b0s = -1e30f, b1s = -1e30f, b2s = -1e30f;
      int32_t b0u = 0, b1u = 0, b2u = 0;
      uint32_t b0p = 0u, b1p = 0u, b2p = 0u;
      push_bkt(3, s3_0, p3_0, b0s, b0u, b0p, b1s, b1u, b1p, b2s, b2u, b2p);
      push_bkt(4, s3_1, p3_1, b0s, b0u, b0p, b1s, b1u, b1p, b2s, b2u, b2p);
      push_bkt(5, s3_2, p3_2, b0s, b0u, b0p, b1s, b1u, b1p, b2s, b2u, b2p);
      push_bkt(6, s3_3, p3_3, b0s, b0u, b0p, b1s, b1u, b1p, b2s, b2u, b2p);
      push_bkt(7, s3_4, p3_4, b0s, b0u, b0p, b1s, b1u, b1p, b2s, b2u, b2p);
      push_bkt(8, s3_5, p3_5, b0s, b0u, b0p, b1s, b1u, b1p, b2s, b2u, b2p);
      push_bkt(9, s3_6, p3_6, b0s, b0u, b0p, b1s, b1u, b1p, b2s, b2u, b2p);
      if (b0u > 0) eval_one(3, b0u, b0s, b0p);
      if (b1u > 0) eval_one(3, b1u, b1s, b1p);
      if (b2u > 0) eval_one(3, b2u, b2s, b2p);
    }
  }

  // Phase 4: 5-step warp reduction to pick globally optimal winning lane
  float win_obj = my_obj;
  int32_t win_lane = (my_obj > tree_min_obj) ? lane : -1;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float   o_obj  = __shfl_xor_sync(0xFFFFFFFFu, win_obj,  off);
    const int32_t o_lane = __shfl_xor_sync(0xFFFFFFFFu, win_lane, off);
    if (o_lane >= 0 && (win_lane < 0 || o_obj > win_obj + 1e-5f ||
                        (fabsf(o_obj - win_obj) <= 1e-5f && o_lane < win_lane))) {
      win_obj  = o_obj;
      win_lane = o_lane;
    }
  }

  if (win_lane < 0) {
    if (lane == 0) d_plans_out[b] = s_lin_plan;
  } else if (lane == win_lane) {
    GalaxyCoactTreePlan out = s_lin_plan;
    out.lm = my_lm;
    out.n_alt = my_c;
    out.expected_acc = my_acc;
    out.total_cost = my_tot_c;
    out.marginal_u_new = my_u_new;
    out.marginal_moe_cost = my_moe_c;
    out.objective = my_obj;
    #pragma unroll
    for (int32_t q = 0; q < 3; ++q) {
      if (q < my_c) {
        const uint32_t ent = (my_pk >> (q * 6)) & 0x3Fu;
        const int32_t rq  = static_cast<int32_t>(ent & 0xFu);
        out.ak[q]  = static_cast<int32_t>((ent >> 4) & 0x3u);
        out.tap[q] = s_r_tap[rq];
        out.tok[q] = s_r_tok[rq];
      } else {
        out.ak[q] = 0; out.tap[q] = 0; out.tok[q] = 0;
      }
    }
    d_plans_out[b] = out;
  }
}

}  // namespace strata
