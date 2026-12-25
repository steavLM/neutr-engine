// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_glimmer_cascade_df2.cuh
//
// Cascaded DFlash-2 Speculative Drafting (0.000000 KL) for Meta Muse Glimmer 1.5 (30B NVFP4)
// on NVIDIA DGX Spark GB10 (Blackwell sm_121a):
//   Confidence-Gated Cascaded DFlash-2 (K=15 -> K=30 Adaptive Tree-16 / Tree-32)
//   + Zero-Cost Grace SAM Suffix Tree-32 Extension
//
// GB10 Measured Latency Foundation:
//   - 5L DFlash-2 draft (K=15):                  6.96 ms (~7.0 ms)
//   - 52L Target TMA48 verify at M=16:          55.4 ms  -> 1-hop = 62.4 ms
//   - 52L Target TMA48 verify at M=32 (CoreA):  65.0 ms  -> 2-hop = 79.0 ms
//     (-36.7% wall time per 30 drafted tokens vs two M=16 rounds = 124.8 ms!)
//   - Zero-cost Grace SAM Tree-32 extend:       72.0 ms  (+0 ms draft, +9.6 ms verify!)
//
// Mathematical 0.000000 KL Guarantee:
//   - Greedy verification (`k_glimmer_verify_cascade_tree32_greedy`):
//     1-warp exact Tree-32 walk, 100% bit-identical to autoregressive greedy decode.
//   - Stateless Zero Entropy Speculation (`k_glimmer_verify_cascade_tree32_ze`
//     and 2-stage multi-CTA `_stage1/_stage2` for V=202,048):
//     Uses the exact Wave 4 `gumbel_noise_f64(req_seed, abs_pos, vocab_id)`
//     contract (bit-identical to `glimmer_okc::gumbel_noise_f64`), guaranteeing
//     accepted + bonus tokens are 100% bit-identical to autoregressive Gumbel-Max
//     sampling -> provably 0.000000 KL divergence.
//
// Components (namespace glimmer_cascade::, standalone, 0B register spills,
//             100% CUDA Graph Conditional-IF safe, zero host sync):
//   1. Online GB10 Cost-Model & Confidence Gate:
//      - `CascadeLatencyModel`, `CascadeGateConfig`, `CascadeGateStats`
//      - `k_glimmer_cascade_telemetry_update` (online device-side EMA)
//      - `k_glimmer_cascade_gate_eval` (exact S_k, E1, E2_est, SAM fast-path ->
//        writes device `d_cascade_mode` in {0=M16_TREE16, 1=M32_CASCADE_DF2,
//        2=M32_SAM_EXTEND})
//   2. Exact 32-Node (`uint64_t`) Cascaded Tree Builder:
//      - `GlimmerCascadeTree32View`, `GlimmerCascadeTree32`
//      - `k_glimmer_build_cascade_tree32` (supports Greedy + Viterbi lookahead +
//        ZE ze_beta=0.25 + Grace SAM extension; emits strict DAG parent[i] < i,
//        depth[i] in [0..31], exact uint64_t ancestor tree_mask[32] with top-32
//        bits strictly zero, and tree_pos_offset[i] == depth[i])
//   3. Exact 0.000000 KL Verifiers (M=16 and M=32 unified):
//      - `k_glimmer_argmax_tree32_logits`
//      - `k_glimmer_verify_cascade_tree32_greedy`
//      - `k_glimmer_verify_cascade_tree32_ze` (1-CTA, 512 threads, 0B spills)
//      - `k_glimmer_verify_cascade_tree32_ze_stage1` / `_stage2` (multi-CTA V=202K)
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "glimmer_device_profile.cuh"

namespace glimmer_cascade {

static constexpr int32_t kCascadeHop1K            = 15;
static constexpr int32_t kCascadeHop2K            = 15;
static constexpr int32_t kCascadeMaxSteps         = 30;  // Hop-1 (0..14) + Hop-2 (15..29)
static constexpr int32_t kCascadeMaxCands         = 16;
static constexpr int32_t kTree16Nodes             = 16;
static constexpr int32_t kTree32Nodes             = 32;
static constexpr int32_t kCascadeMaxFront         = 128;
static constexpr int32_t kCascadeVerifySplitMax   = 8;
static constexpr int32_t kCascadeVerifyDefSplits  = 2;   // 32 * 2 = 64 CTAs on GB10 48 SMs
static constexpr float   kCascadeDefaultZeBeta    = 0.25f;
static constexpr float   kCascadeDefaultBranchTh  = 0.80f;
static constexpr float   kCascadeDefaultDepthDec  = 0.96f;

// Device-resident adaptive cascade mode (CUDA Graph Conditional-IF compatible)
enum class CascadeMode : int32_t {
  M16_TREE16      = 0,  // Skip Hop-2; verify Hop-1 Tree-16 (M=16)
  M32_CASCADE_DF2 = 1,  // Run Hop-2 DFlash-2; verify Cascaded Tree-32 (M=32)
  M32_SAM_EXTEND  = 2,  // Skip Hop-2 DFlash-2; extend Hop-1 to Tree-32 via Grace SAM (M=32)
};

// Tree scoring mode matching Wave 4 `glimmer_okc::TreeBuildMode`
enum class CascadeTreeBuildMode : int32_t {
  GREEDY_CONFIDENCE = 0,  // Exact expected-acceptance best-first + optional Viterbi lookahead
  ZERO_ENTROPY      = 1,  // ZE (arXiv:2612.25280): Phi_beta(q; u_t), ze_beta=0.25f (0.0 KL exact)
};

// =============================================================================
// Stateless Fixed-Randomness PRNG & Gumbel-Max
// Bit-identical to Wave 4 `glimmer_okc::{splitmix64, stateless_hash64,
//   stateless_u01_f64, stateless_u01, gumbel_noise_f64}`!
// =============================================================================

__host__ __device__ __forceinline__ uint64_t splitmix64(uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__host__ __device__ __forceinline__ uint64_t stateless_hash64(
    uint64_t req_seed, int32_t abs_pos, int32_t tok_id) noexcept {
  const uint64_t h = splitmix64(
      req_seed ^ (static_cast<uint64_t>(static_cast<uint32_t>(abs_pos)) * 0x9e3779b97f4a7c15ULL));
  return splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(tok_id)) * 0xbf58476d1ce4e5b9ULL));
}

// Exact 52-bit uniform strictly in [2^-53, 1 - 2^-53] -- exact in FP64, NEVER 1.0 (+inf)!
__host__ __device__ __forceinline__ double stateless_u01_f64(
    uint64_t req_seed, int32_t abs_pos, int32_t tok_id) noexcept {
  const uint64_t m52 = stateless_hash64(req_seed, abs_pos, tok_id) >> 12;
  return (static_cast<double>(m52) + 0.5) * 0x1.0p-52;
}

// FP32 uniform strictly in (0, 1) derived from the exact same hash stream.
__host__ __device__ __forceinline__ float stateless_u01(
    uint64_t req_seed, int32_t abs_pos, int32_t tok_id) noexcept {
  const float u = static_cast<float>(stateless_u01_f64(req_seed, abs_pos, tok_id));
  return (u < 1.0e-7f) ? 1.0e-7f : ((u > 0.99999994f) ? 0.99999994f : u);
}

// Exact Gumbel(0, 1) noise: -log(-log(u)) in FP64.
__host__ __device__ __forceinline__ double gumbel_noise_f64(
    uint64_t req_seed, int32_t abs_pos, int32_t tok_id) noexcept {
  const double u = stateless_u01_f64(req_seed, abs_pos, tok_id);
  return -log(-log(u));
}

// =============================================================================
// Internal Warp/Device Primitives (0B spills)
// =============================================================================
namespace detail {

__device__ __forceinline__ uint32_t float_to_ord_u32(float x) noexcept {
  const uint32_t b = __float_as_uint(x + 0.0f);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ float ord_u32_to_float(uint32_t k) noexcept {
  const uint32_t b = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
  return __uint_as_float(b);
}

__device__ __forceinline__ uint32_t warp_max_u32(uint32_t v) noexcept {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const uint32_t other = __shfl_down_sync(0xFFFFFFFFu, v, o);
    if (other > v) v = other;
  }
  return v;
}

__device__ __forceinline__ uint32_t warp_min_u32(uint32_t v) noexcept {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const uint32_t other = __shfl_down_sync(0xFFFFFFFFu, v, o);
    if (other < v) v = other;
  }
  return v;
}

__device__ __forceinline__ uint32_t warp_sum_u32(uint32_t v) noexcept {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, o);
  }
  return v;
}

__device__ __forceinline__ double warp_max_f64(double v) noexcept {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const double other = __shfl_down_sync(0xFFFFFFFFu, v, o);
    if (other > v) v = other;
  }
  return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) noexcept {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, o);
  }
  return v;
}

__device__ __forceinline__ uint32_t min_p_threshold_key(
    uint32_t max_k, double row_max, double inv_t, float min_p) noexcept {
  if (!(min_p > 0.0f)) return 0u;
  if (min_p >= 1.0f) return max_k;
  const float min_p_logit = static_cast<float>(row_max + log(static_cast<double>(min_p)) / inv_t);
  const uint32_t mp_key   = float_to_ord_u32(min_p_logit);
  return (mp_key > max_k) ? max_k : mp_key;
}


__device__ __forceinline__ uint32_t cta_reduce_max_u32(uint32_t val, uint32_t* s_u32) noexcept {
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  val = warp_max_u32(val);
  if (lane == 0) s_u32[wid] = val;
  __syncthreads();
  uint32_t out = 0u;
  if (wid == 0) {
    out = (lane < (blockDim.x >> 5)) ? s_u32[lane] : 0u;
    out = warp_max_u32(out);
    if (lane == 0) s_u32[0] = out;
  }
  __syncthreads();
  return s_u32[0];
}

__device__ __forceinline__ uint32_t cta_reduce_min_u32(uint32_t val, uint32_t* s_u32) noexcept {
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  val = warp_min_u32(val);
  if (lane == 0) s_u32[wid] = val;
  __syncthreads();
  uint32_t out = 0xFFFFFFFFu;
  if (wid == 0) {
    out = (lane < (blockDim.x >> 5)) ? s_u32[lane] : 0xFFFFFFFFu;
    out = warp_min_u32(out);
    if (lane == 0) s_u32[0] = out;
  }
  __syncthreads();
  return s_u32[0];
}

__device__ __forceinline__ uint32_t cta_reduce_sum_u32(uint32_t val, uint32_t* s_u32) noexcept {
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  val = warp_sum_u32(val);
  if (lane == 0) s_u32[wid] = val;
  __syncthreads();
  uint32_t out = 0u;
  if (wid == 0) {
    out = (lane < (blockDim.x >> 5)) ? s_u32[lane] : 0u;
    out = warp_sum_u32(out);
    if (lane == 0) s_u32[0] = out;
  }
  __syncthreads();
  return s_u32[0];
}

__device__ __forceinline__ double cta_reduce_sum_f64(double val, double* s_f64) noexcept {
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  val = warp_sum_f64(val);
  if (lane == 0) s_f64[wid] = val;
  __syncthreads();
  double out = 0.0;
  if (wid == 0) {
    out = (lane < (blockDim.x >> 5)) ? s_f64[lane] : 0.0;
    out = warp_sum_f64(out);
    if (lane == 0) s_f64[0] = out;
  }
  __syncthreads();
  return s_f64[0];
}

// Exact 256-thread CTA-wide top_k -> min_p -> top_p threshold computation (bit-identical to okc_spec, 0B spills!)
__device__ __forceinline__ uint32_t cta_compute_row_tau_key(
    const float* __restrict__ logits,
    int32_t   V,
    double    inv_t,
    int32_t   top_k,
    float     top_p,
    float     min_p,
    double*   s_f64,    // [8]
    uint32_t* s_u32     // [8]
) noexcept {
  const int tid  = threadIdx.x;
  const int bdim = blockDim.x;
  uint32_t local_max_k = 0u;
  uint32_t local_min_k = 0xFFFFFFFFu;
  for (int32_t v = tid; v < V; v += bdim) {
    const float lv = __ldg(logits + v);
    if (!isfinite(lv)) continue;
    const uint32_t k = float_to_ord_u32(lv);
    if (k > local_max_k) local_max_k = k;
    if (k < local_min_k) local_min_k = k;
  }
  const uint32_t max_k = cta_reduce_max_u32(local_max_k, s_u32);
  const uint32_t min_k = cta_reduce_min_u32(local_min_k, s_u32);
  if (min_k > max_k) return 0u;

  const double row_max = static_cast<double>(ord_u32_to_float(max_k));
  uint32_t tau_key = min_k;

  if (top_k > 0 && top_k < V) {
    uint32_t lo = min_k, hi = max_k;
    while (lo < hi) {
      const uint32_t mid = lo + ((hi - lo) >> 1) + 1u;
      uint32_t c = 0u;
      for (int32_t v = tid; v < V; v += bdim) {
        const float lv = __ldg(logits + v);
        if (isfinite(lv) && float_to_ord_u32(lv) >= mid) ++c;
      }
      const uint32_t tot = cta_reduce_sum_u32(c, s_u32);
      if (tot >= static_cast<uint32_t>(top_k)) lo = mid;
      else hi = mid - 1u;
    }
    tau_key = lo;
  }

  if (min_p > 0.0f) {
    const uint32_t mp_key = min_p_threshold_key(max_k, row_max, inv_t, min_p);
    if (mp_key > tau_key) tau_key = mp_key;
  }

  if (top_p > 0.0f && top_p < 1.0f) {
    double local_z = 0.0;
    for (int32_t v = tid; v < V; v += bdim) {
      const float lv = __ldg(logits + v);
      if (isfinite(lv) && float_to_ord_u32(lv) >= tau_key) {
        local_z += exp((static_cast<double>(lv) - row_max) * inv_t);
      }
    }
    const double Z = cta_reduce_sum_f64(local_z, s_f64);
    if (Z > 0.0 && isfinite(Z)) {
      const double target_mass = static_cast<double>(top_p) * Z;
      uint32_t lo = tau_key, hi = max_k;
      while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1) + 1u;
        double m = 0.0;
        for (int32_t v = tid; v < V; v += bdim) {
          const float lv = __ldg(logits + v);
          if (isfinite(lv) && float_to_ord_u32(lv) >= mid) {
            m += exp((static_cast<double>(lv) - row_max) * inv_t);
          }
        }
        const double tot_m = cta_reduce_sum_f64(m, s_f64);
        if (tot_m >= target_mass) lo = mid;
        else hi = mid - 1u;
      }
      tau_key = lo;
    }
  }
  return tau_key;
}

// 100% bit-exact Gumbel-Max candidate evaluator with provable upper-bound pruning.
// Uses exact 52-bit `stateless_u01_f64` so `u` and `1.0 - u` (for u >= 0.5) are exact in FP64.
__device__ __forceinline__ void eval_gumbel_pruned(
    float    lv,
    int32_t  v,
    double   inv_t,
    uint64_t req_seed,
    int32_t  abs_pos,
    double   prune_g,
    double&  best_g,
    int32_t& best_v,
    float&   best_lv) noexcept {
  if (!isfinite(lv)) return;
  const double base   = static_cast<double>(lv) * inv_t;
  const double thresh = (best_g > prune_g) ? best_g : prune_g;
  const double need_g = thresh - base;
  // Exact max of 52-bit gumbel_noise_f64 is -log(-log(1 - 2^-53)) = 36.73680057 < 38.0
  if (need_g > 38.0) return;
  const double u = stateless_u01_f64(req_seed, abs_pos, v);
  if (need_g > 0.5) {
    const double one_minus_u = 1.0 - u;
    const float  ng_lo = static_cast<float>(need_g) - 1.0e-3f;
    const double y_hi  = static_cast<double>(__expf(-ng_lo)) * 1.01;
    if (one_minus_u > y_hi) return;
  }
  const double g = base + (-log(-log(u)));
  if (g > best_g || (g == best_g && v < best_v)) {
    best_g  = g;
    best_v  = v;
    best_lv = lv;
  }
}

// Exact warp-parallel fixed-randomness Gumbel-Max draw (bit-identical to Wave 4 okc_spec).
// Handles top_k -> min_p -> top_p support filtering AND T <= 0 greedy fallback cleanly.
__device__ __forceinline__ void warp_fixed_randomness_gumbel_draw(
    const float* __restrict__ logits,
    int32_t   V,
    float     temperature,
    int32_t   top_k,
    float     top_p,
    uint64_t  req_seed,
    int32_t   abs_pos,
    int32_t&  out_tok,
    float&    out_tok_logit,
    uint32_t& out_tau_key,
    float     min_p = 0.0f) noexcept {
  const int lane = threadIdx.x & 31;

  // Exact greedy fallback when temperature <= 0.0f
  if (!(temperature > 0.0f)) {
    float   best_lv = -FLT_MAX;
    int32_t best_v  = 0x7FFFFFFF;
    for (int32_t v = lane; v < V; v += 32) {
      const float lv = __ldg(logits + v);
      if (!isfinite(lv)) continue;
      if (lv > best_lv || (lv == best_lv && v < best_v)) {
        best_lv = lv;
        best_v  = v;
      }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float   olv = __shfl_down_sync(0xFFFFFFFFu, best_lv, o);
      const int32_t ov  = __shfl_down_sync(0xFFFFFFFFu, best_v,  o);
      if (olv > best_lv || (olv == best_lv && ov < best_v)) {
        best_lv = olv;
        best_v  = ov;
      }
    }
    if (lane == 0 && (best_v < 0 || best_v >= V)) {
      best_v  = 0;
      best_lv = (V > 0) ? __ldg(logits + 0) : -FLT_MAX;
    }
    out_tok       = __shfl_sync(0xFFFFFFFFu, best_v,  0);
    out_tok_logit = __shfl_sync(0xFFFFFFFFu, best_lv, 0);
    out_tau_key   = 0u;
    return;
  }

  const double inv_t = 1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f);
  uint32_t tau_key   = 0u;

  if ((top_k > 0 && top_k < V) || (top_p > 0.0f && top_p < 1.0f) || (min_p > 0.0f)) {
    uint32_t lmax = 0u, lmin = 0xFFFFFFFFu;
    for (int32_t v = lane; v < V; v += 32) {
      const float lv = __ldg(logits + v);
      if (!isfinite(lv)) continue;
      const uint32_t k = float_to_ord_u32(lv);
      if (k > lmax) lmax = k;
      if (k < lmin) lmin = k;
    }
    const uint32_t max_k = __shfl_sync(0xFFFFFFFFu, warp_max_u32(lmax), 0);
    const uint32_t min_k = __shfl_sync(0xFFFFFFFFu, warp_min_u32(lmin), 0);
    if (min_k <= max_k) {
      const double row_max = static_cast<double>(ord_u32_to_float(max_k));
      tau_key = min_k;

      if (top_k > 0 && top_k < V) {
        uint32_t lo = min_k, hi = max_k;
        while (lo < hi) {
          const uint32_t mid = lo + ((hi - lo) >> 1) + 1u;
          uint32_t c = 0u;
          for (int32_t v = lane; v < V; v += 32) {
            const float lv = __ldg(logits + v);
            if (isfinite(lv) && float_to_ord_u32(lv) >= mid) ++c;
          }
          const uint32_t tot = __shfl_sync(0xFFFFFFFFu, warp_sum_u32(c), 0);
          if (tot >= static_cast<uint32_t>(top_k)) lo = mid;
          else hi = mid - 1u;
        }
        tau_key = lo;
      }

      if (min_p > 0.0f) {
        const uint32_t mp_key = min_p_threshold_key(max_k, row_max, inv_t, min_p);
        if (mp_key > tau_key) tau_key = mp_key;
      }

      if (top_p > 0.0f && top_p < 1.0f) {
        double lz = 0.0;
        for (int32_t v = lane; v < V; v += 32) {
          const float lv = __ldg(logits + v);
          if (isfinite(lv) && float_to_ord_u32(lv) >= tau_key) {
            lz += exp((static_cast<double>(lv) - row_max) * inv_t);
          }
        }
        const double Z = __shfl_sync(0xFFFFFFFFu, warp_sum_f64(lz), 0);
        if (Z > 0.0 && isfinite(Z)) {
          const double target_mass = static_cast<double>(top_p) * Z;
          uint32_t lo = tau_key, hi = max_k;
          while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1) + 1u;
            double lm = 0.0;
            for (int32_t v = lane; v < V; v += 32) {
              const float lv = __ldg(logits + v);
              if (isfinite(lv) && float_to_ord_u32(lv) >= mid) {
                lm += exp((static_cast<double>(lv) - row_max) * inv_t);
              }
            }
            const double tot_m = __shfl_sync(0xFFFFFFFFu, warp_sum_f64(lm), 0);
            if (tot_m >= target_mass) lo = mid;
            else hi = mid - 1u;
          }
          tau_key = lo;
        }
      }
    }
  }

  double  best_s  = -DBL_MAX;
  int32_t best_v  = 0x7FFFFFFF;
  float   best_lv = -FLT_MAX;
  double  prune_g = -DBL_MAX;

  const bool aligned4 = (tau_key == 0u) && ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u);
  if (aligned4) {
    const int32_t V4 = V >> 2;
    const float4* l4 = reinterpret_cast<const float4*>(logits);
    int32_t iter = 0;
    for (int32_t base4 = 0; base4 < V4; base4 += 32, ++iter) {
      const int32_t idx4 = base4 + lane;
      if (idx4 < V4) {
        const float4 f4 = __ldg(l4 + idx4);
        const int32_t v0 = idx4 << 2;
        eval_gumbel_pruned(f4.x, v0 + 0, inv_t, req_seed, abs_pos, prune_g, best_s, best_v, best_lv);
        eval_gumbel_pruned(f4.y, v0 + 1, inv_t, req_seed, abs_pos, prune_g, best_s, best_v, best_lv);
        eval_gumbel_pruned(f4.z, v0 + 2, inv_t, req_seed, abs_pos, prune_g, best_s, best_v, best_lv);
        eval_gumbel_pruned(f4.w, v0 + 3, inv_t, req_seed, abs_pos, prune_g, best_s, best_v, best_lv);
      }
      if (iter == 0 || iter == 1 || iter == 4 || iter == 16) {
        prune_g = __shfl_sync(0xFFFFFFFFu, warp_max_f64(best_s), 0);
      }
    }
    const int32_t tail_v = (V4 << 2) + lane;
    if (tail_v < V) {
      eval_gumbel_pruned(__ldg(logits + tail_v), tail_v, inv_t, req_seed, abs_pos,
                         prune_g, best_s, best_v, best_lv);
    }
  } else {
    int32_t iter = 0;
    for (int32_t base = 0; base < V; base += 32, ++iter) {
      const int32_t v = base + lane;
      if (v < V) {
        const float lv = __ldg(logits + v);
        if (isfinite(lv) && (tau_key == 0u || float_to_ord_u32(lv) >= tau_key)) {
          eval_gumbel_pruned(lv, v, inv_t, req_seed, abs_pos, prune_g, best_s, best_v, best_lv);
        }
      }
      if (iter == 0 || iter == 1 || iter == 4 || iter == 16) {
        prune_g = __shfl_sync(0xFFFFFFFFu, warp_max_f64(best_s), 0);
      }
    }
  }

  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const double  os  = __shfl_down_sync(0xFFFFFFFFu, best_s,  o);
    const int32_t ov  = __shfl_down_sync(0xFFFFFFFFu, best_v,  o);
    const float   olv = __shfl_down_sync(0xFFFFFFFFu, best_lv, o);
    if (os > best_s || (os == best_s && ov < best_v)) {
      best_s  = os;
      best_v  = ov;
      best_lv = olv;
    }
  }
  if (lane == 0 && (best_v < 0 || best_v >= V)) {
    best_v  = 0;
    best_lv = (V > 0) ? __ldg(logits + 0) : -FLT_MAX;
  }
  out_tok       = __shfl_sync(0xFFFFFFFFu, best_v,  0);
  out_tok_logit = __shfl_sync(0xFFFFFFFFu, best_lv, 0);
  out_tau_key   = tau_key;
}

// 1-warp (32-lane) exact Tree-32 walk given per-node target predicted token `pred`
// (each lane `0..active-1` holds `tok`, `par`, `pred` for its own tree node).
__device__ __forceinline__ void warp_walk_tree32(
    int32_t  active,
    int32_t  tok,
    int32_t  par,
    int32_t  pred,
    int32_t& out_my_acc_idx,
    int32_t& out_my_tok,
    int32_t& out_acc,
    int32_t& out_bonus) noexcept {
  const int  lane = threadIdx.x & 31;
  const bool own  = (lane < active);

  int32_t  cur        = 0;
  int32_t  acc        = 0;
  int32_t  want       = __shfl_sync(0xFFFFFFFFu, pred, 0);
  uint32_t used       = 1u;
  int32_t  my_acc_idx = (lane == 0) ? 0 : -1;
  int32_t  my_out_tok = 0;

  const int32_t max_steps = (active > 1) ? (active - 1) : 0;
  for (int32_t step = 0; step < max_steps; ++step) {
    const uint32_t kids =
        __ballot_sync(0xFFFFFFFFu, own && lane > 0 && par == cur && tok == want) & ~used;
    if (kids == 0u) break;
    cur = __ffs(kids) - 1;
    used |= (1u << cur);
    if (lane == step)     my_out_tok = want;
    if (lane == step + 1) my_acc_idx = cur;
    acc  = step + 1;
    want = __shfl_sync(0xFFFFFFFFu, pred, cur);
  }
  if (want < 0 || want == 0x7FFFFFFF) want = 0;
  if (lane == acc) my_out_tok = want;  // bonus token emitted at deepest accepted node

  out_my_acc_idx = own ? my_acc_idx : -1;
  out_my_tok     = own ? my_out_tok : 0;
  out_acc        = acc;
  out_bonus      = want;
}

}  // namespace detail

// =============================================================================
// 1. Online GB10 Cost-Model & Confidence Gate
// =============================================================================

struct alignas(16) CascadeLatencyModel {
  float t_draft_ms = 7.0f;   // 5L DFlash-2 K=15 draft (GB10 measured 6.96 ms)
  float t_ver16_ms = 55.4f;  // 52L Target TMA48 M=16 verify
  float t_ver32_ms = 65.0f;  // 52L Target TMA48 M=32 verify (Wave 4-CoreA)
  float ema_alpha  = 0.10f;  // Online telemetry EMA smoothing weight
};
static_assert(sizeof(CascadeLatencyModel) == 16, "CascadeLatencyModel must be 16 bytes");

struct CascadeGateConfig {
  float   t_draft_ms        = 7.0f;   // Fallback / initial DFlash-2 draft latency (ms)
  float   t_ver16_ms        = 55.4f;  // Fallback / initial Target M=16 verify latency (ms)
  float   t_ver32_ms        = 65.0f;  // Fallback / initial Target M=32 verify latency (ms)
  float   hysteresis_margin = 0.02f;  // Required relative tok/s uplift to trigger Hop-2
  float   min_p_tail        = 0.75f;  // Tail confidence floor tau (protects against tail cliffs)
  float   min_e1            = 4.0f;   // Expected Hop-1 acceptance floor
  int32_t sam_min_match_len = 12;     // Grace SAM/Suffix zero-cost extend threshold
  float   sam_accept_prior  = 0.94f;  // Prior per-token acceptance on Grace SAM suffix
  int32_t hop1_k            = 15;     // Hop-1 draft positions (<= 15)
  int32_t hop2_k            = 15;     // Hop-2 draft positions (<= 15)
  int32_t tail_window       = 1;      // 1 = exact p_top1[hop1_k - 1]; >1 = trailing geomean
  float   temperature       = 1.0f;   // Used only if inputs_are_logits == true
  bool    inputs_are_logits = false;  // false: [p_top1, p_top2]; true: [logit1, logit2]
};

struct alignas(16) CascadeGateStats {
  float   e1;            // Exact 1 + sum_{j=0..hop1_k-1} S_j
  float   e2_est;        // Exact S_tail * p_tail * (1 - p_tail^hop2_k) / (1 - p_tail)
  float   s_tail;        // Exact S_{hop1_k-1} = prod_{j=0..hop1_k-1} p_top1[j]
  float   p_tail;        // Tail confidence (p_top1[hop1_k-1] or trailing geomean)
  float   rate_m16;      // E1 / (t_draft + t_ver16)  [tok/ms]
  float   rate_m32_df2;  // (E1 + E2_est) / (2*t_draft + t_ver32) [tok/ms]
  float   rate_m32_sam;  // (E1 + E2_sam) / (t_draft + t_ver32) [tok/ms]
  float   branch_mass;   // Diagnostic sum_{j=0..hop1_k-1} S_{j-1} * p_top2[j]
  int32_t mode;          // 0=M16_TREE16, 1=M32_CASCADE_DF2, 2=M32_SAM_EXTEND
  int32_t target_m;      // 16 or 32
  int32_t do_hop2_draft; // 1 iff mode == M32_CASCADE_DF2
  int32_t sam_match_len; // Grace SAM match length observed
};
static_assert(sizeof(CascadeGateStats) == 48, "CascadeGateStats must be 48 bytes");

__device__ __forceinline__ uint64_t cascade_read_globaltimer_ns() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 300)
  uint64_t t = 0ULL;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
#else
  return 0ULL;
#endif
}

__device__ __forceinline__ void cascade_apply_lat_ema(
    CascadeLatencyModel* __restrict__ d_lat,
    float obs_draft_ms,
    float obs_ver16_ms,
    float obs_ver32_ms) noexcept {
  const float alpha = fminf(fmaxf(d_lat->ema_alpha, 1.0e-3f), 0.5f);
  const float keep  = 1.0f - alpha;
  if (obs_draft_ms > 0.05f && obs_draft_ms < 500.0f) {
    d_lat->t_draft_ms = fmaf(keep, d_lat->t_draft_ms, alpha * obs_draft_ms);
  }
  if (obs_ver16_ms > 0.5f && obs_ver16_ms < 5000.0f) {
    d_lat->t_ver16_ms = fmaf(keep, d_lat->t_ver16_ms, alpha * obs_ver16_ms);
  }
  if (obs_ver32_ms > 0.5f && obs_ver32_ms < 5000.0f) {
    d_lat->t_ver32_ms = fmaf(keep, d_lat->t_ver32_ms, alpha * obs_ver32_ms);
  } else if (obs_ver16_ms > 0.5f && obs_ver16_ms < 5000.0f &&
             d_lat->t_ver32_ms < d_lat->t_ver16_ms) {
    // Prevent stale unmeasured M=32 seed from inverting below live M=16 latency.
    d_lat->t_ver32_ms = d_lat->t_ver16_ms;
  }
}

// Online device-side telemetry EMA update (zero host sync, CUDA Graph safe).
// Pass obs_*_ms <= 0.0f to skip updating that component on this round.
__global__ __launch_bounds__(32)
void k_glimmer_cascade_telemetry_update(
    CascadeLatencyModel* __restrict__ d_lat,
    float obs_draft_ms,
    float obs_ver16_ms,
    float obs_ver32_ms) {
  if (blockIdx.x == 0 && threadIdx.x == 0 && d_lat != nullptr) {
    cascade_apply_lat_ema(d_lat, obs_draft_ms, obs_ver16_ms, obs_ver32_ms);
  }
}

// Records a GPU-side `%globaltimer` nanosecond timestamp (slot idx in 0..2).
// Safe no-op if `%globaltimer` is unavailable at compile time.
__global__ __launch_bounds__(32)
void k_glimmer_cascade_record_ts(
    uint64_t* __restrict__ d_ts,
    int32_t                idx) {
  if (blockIdx.x == 0 && threadIdx.x == 0 && d_ts != nullptr && idx >= 0 && idx < 3) {
    d_ts[idx] = cascade_read_globaltimer_ns();
  }
}

// Updates CascadeLatencyModel directly from device-recorded `%globaltimer` timestamps
// (`d_ts[0]=draft_t0`, `d_ts[1]=draft_t1`, `d_ts[2]=ver_t0`) — zero host sync, graph safe!
__global__ __launch_bounds__(32)
void k_glimmer_cascade_telemetry_update_from_ts(
    CascadeLatencyModel* __restrict__ d_lat,
    const uint64_t*      __restrict__ d_ts,
    const int32_t*       __restrict__ d_bypass_flag,
    int32_t                           is_ver32) {
  if (blockIdx.x == 0 && threadIdx.x == 0 && d_lat != nullptr && d_ts != nullptr) {
    const uint64_t t_end = cascade_read_globaltimer_ns();
    if (t_end == 0ULL) return;
    const bool bypassed = (d_bypass_flag != nullptr && __ldg(d_bypass_flag) != 0);
    float obs_draft = 0.0f;
    if (!bypassed && d_ts[0] > 0ULL && d_ts[1] > d_ts[0]) {
      obs_draft = static_cast<float>(d_ts[1] - d_ts[0]) * 1.0e-6f;
    }
    float obs_ver16 = 0.0f;
    float obs_ver32 = 0.0f;
    if (d_ts[2] > 0ULL && t_end > d_ts[2]) {
      const float ver_ms = static_cast<float>(t_end - d_ts[2]) * 1.0e-6f;
      if (is_ver32 != 0) obs_ver32 = ver_ms;
      else               obs_ver16 = ver_ms;
    }
    cascade_apply_lat_ema(d_lat, obs_draft, obs_ver16, obs_ver32);
  }
}

// Online GB10 Cost-Model & Confidence Gate Evaluation.
// Grid: dim3(B), Block: 32 (1 warp per sequence, 0B SMEM, 0B spills, < 2 us!).
// Writes device-resident `d_cascade_mode[b]` in {0, 1, 2} for CUDA Graph Conditional-IF.
__global__ __launch_bounds__(32)
void k_glimmer_cascade_gate_eval(
    const float*               __restrict__ d_hop1_top2,        // [B, hop1_k, input_stride] (probs or logits)
    int32_t                                 input_stride,       // >= 2 (e.g. 2 or 16)
    const float*               __restrict__ d_hop1_log_z,       // optional [B, hop1_k] if inputs_are_logits
    const int32_t*             __restrict__ d_sam_match_len,    // optional [B] Grace SAM suffix length
    int32_t                                 sam_match_len_imm,  // fallback when d_sam_match_len == nullptr
    const CascadeLatencyModel* __restrict__ d_live_lat,         // optional device EMA latency model
    CascadeGateConfig                       cfg,
    int32_t*                   __restrict__ d_cascade_mode,     // [B] OUT: 0=M16, 1=M32_DF2, 2=M32_SAM
    int32_t*                   __restrict__ d_target_m          = nullptr, // optional [B] OUT: 16 or 32
    int32_t*                   __restrict__ d_do_hop2_draft     = nullptr, // optional [B] OUT: 1 iff mode==1
    int32_t*                   __restrict__ d_do_verify_m32     = nullptr, // optional [B] OUT: 1 iff mode!=0
    CascadeGateStats*          __restrict__ d_stats             = nullptr  // optional [B] OUT diagnostics
) {
  const int32_t b    = static_cast<int32_t>(blockIdx.x);
  const int     lane = threadIdx.x & 31;

  const int32_t hop1_row_k    = max(cfg.hop1_k, 1);
  const int32_t K1            = min(hop1_row_k, kCascadeHop1K);
  const int32_t K2            = min(max(cfg.hop2_k, 1), kCascadeHop2K);
  const int32_t stride        = (input_stride > 0) ? input_stride : 2;
  const bool    missing_log_z = cfg.inputs_are_logits && (d_hop1_log_z == nullptr);

  float p1 = 0.0f;
  float p2 = 0.0f;
  if (lane < K1 && d_hop1_top2 != nullptr && !missing_log_z) {
    const size_t base = (static_cast<size_t>(b) * static_cast<size_t>(hop1_row_k) + lane) *
                        static_cast<size_t>(stride);
    const float v0    = __ldg(d_hop1_top2 + base + 0);
    const float v1    = (stride >= 2) ? __ldg(d_hop1_top2 + base + 1) : 0.0f;
    if (!cfg.inputs_are_logits) {
      p1 = isfinite(v0) ? fminf(fmaxf(v0, 0.0f), 1.0f) : 0.0f;
      p2 = isfinite(v1) ? fminf(fmaxf(v1, 0.0f), fmaxf(0.0f, 1.0f - p1)) : 0.0f;
    } else {
      const float inv_t = 1.0f / fmaxf(cfg.temperature, 1.0e-5f);
      const float lz    = __ldg(d_hop1_log_z + static_cast<size_t>(b) * static_cast<size_t>(hop1_row_k) + lane);
      if (isfinite(v0) && isfinite(lz)) {
        p1 = __expf(fminf(fmaxf((v0 - lz) * inv_t, -60.0f), 0.0f));
      }
      if (isfinite(v1) && isfinite(lz)) {
        p2 = __expf(fminf(fmaxf((v1 - lz) * inv_t, -60.0f), 0.0f));
      }
    }
  }

  // Exact inclusive prefix product S_k = prod_{j=0..k} p_top1[j] in 4 warp shuffles!
  float sk = (lane < K1) ? p1 : 1.0f;
  #pragma unroll
  for (int off = 1; off < 16; off <<= 1) {
    const float prev = __shfl_up_sync(0xFFFFFFFFu, sk, off);
    if (lane >= off && lane < K1) sk *= prev;
  }

  // S_{j-1} for diagnostic branch mass sum_{j=0..K1-1} S_{j-1} * p_top2[j]
  const float sk_prev = __shfl_up_sync(0xFFFFFFFFu, sk, 1);
  const float s_prev  = (lane == 0) ? 1.0f : ((lane < K1) ? sk_prev : 0.0f);
  float bmass = (lane < K1) ? (s_prev * p2) : 0.0f;

  // Exact sum_{j=0..K1-1} S_j via 4-step warp reduction across lanes 0..15
  float sum_s = (lane < K1) ? sk : 0.0f;
  #pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    sum_s += __shfl_xor_sync(0xFFFFFFFFu, sum_s, off);
    bmass += __shfl_xor_sync(0xFFFFFFFFu, bmass, off);
  }

  // Tail confidence p_tail (exact p_top1[K1-1] when tail_window <= 1, else trailing geomean)
  const int32_t tw = min(max(cfg.tail_window, 1), K1);
  float log_tw = (lane >= (K1 - tw) && lane < K1) ? __logf(fmaxf(p1, 1.0e-7f)) : 0.0f;
  #pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    log_tw += __shfl_xor_sync(0xFFFFFFFFu, log_tw, off);
  }

  const float s_tail = __shfl_sync(0xFFFFFFFFu, sk, K1 - 1);
  const float p_last = __shfl_sync(0xFFFFFFFFu, p1, K1 - 1);

  if (lane == 0) {
    const float e1     = 1.0f + sum_s;
    const float p_tail = (tw <= 1)
        ? p_last
        : fminf(fmaxf(__expf(log_tw / static_cast<float>(tw)), 0.0f), 1.0f);

    // Exact geometric sum sum_{m=1..K2} s_tail * p_tail^m via Horner FMAs:
    // singularity-free as p_tail -> 1.0f (smoothly equals s_tail * K2 at p_tail = 1.0f).
    float g_sum = 0.0f;
    for (int32_t m = 0; m < K2; ++m) {
      g_sum = fmaf(g_sum, p_tail, 1.0f);
    }
    const float e2_est = s_tail * p_tail * g_sum;

    const float t_draft = (d_live_lat != nullptr) ? d_live_lat->t_draft_ms : cfg.t_draft_ms;
    const float t_ver16 = (d_live_lat != nullptr) ? d_live_lat->t_ver16_ms : cfg.t_ver16_ms;
    const float t_ver32 = (d_live_lat != nullptr) ? d_live_lat->t_ver32_ms : cfg.t_ver32_ms;

    const float t_1hop = fmaxf(t_draft + t_ver16, 1.0e-3f);
    const float t_2hop = fmaxf(2.0f * t_draft + t_ver32, 1.0e-3f);
    const float t_sam  = fmaxf(t_draft + t_ver32, 1.0e-3f);

    const float rate_m16     = e1 / t_1hop;
    const float rate_m32_df2 = (e1 + e2_est) / t_2hop;

    const int32_t sam_len = (d_sam_match_len != nullptr)
        ? __ldg(d_sam_match_len + b) : sam_match_len_imm;
    const int32_t sam_ext = min(max(sam_len, 0), kTree32Nodes - (K1 + 1));

    // Exact expected tokens for SAM-extended Tree-32: sum_{m=1..sam_ext} s_tail * p_sam^m
    float sam_g = 0.0f;
    const float p_sam = fminf(fmaxf(cfg.sam_accept_prior, 0.0f), 1.0f);
    for (int32_t m = 0; m < sam_ext; ++m) {
      sam_g = fmaf(sam_g, p_sam, 1.0f);
    }
    const float e2_sam_est   = s_tail * p_sam * sam_g;
    const float rate_m32_sam = (e1 + e2_sam_est) / t_sam;

    int32_t mode = static_cast<int32_t>(CascadeMode::M16_TREE16);
    if (!missing_log_z) {
      if (sam_len >= cfg.sam_min_match_len &&
          sam_ext > 0 &&
          rate_m32_sam > rate_m16 * (1.0f + cfg.hysteresis_margin)) {
        // Zero-cost Grace SAM fast-path: extends Tree-16 -> Tree-32 with 0 ms extra DFlash-2!
        mode = static_cast<int32_t>(CascadeMode::M32_SAM_EXTEND);
      } else if (rate_m32_df2 > rate_m16 * (1.0f + cfg.hysteresis_margin) &&
                 p_tail >= cfg.min_p_tail &&
                 e1 >= cfg.min_e1) {
        mode = static_cast<int32_t>(CascadeMode::M32_CASCADE_DF2);
      }
    }

    const int32_t target_m      = (mode == static_cast<int32_t>(CascadeMode::M16_TREE16)) ? 16 : 32;
    const int32_t do_hop2_draft = (mode == static_cast<int32_t>(CascadeMode::M32_CASCADE_DF2)) ? 1 : 0;
    const int32_t do_ver32      = (target_m == 32) ? 1 : 0;

    if (d_cascade_mode)  d_cascade_mode[b]  = mode;
    if (d_target_m)      d_target_m[b]      = target_m;
    if (d_do_hop2_draft) d_do_hop2_draft[b] = do_hop2_draft;
    if (d_do_verify_m32) d_do_verify_m32[b] = do_ver32;
    if (d_stats) {
      CascadeGateStats st;
      st.e1            = e1;
      st.e2_est        = e2_est;
      st.s_tail        = s_tail;
      st.p_tail        = p_tail;
      st.rate_m16      = rate_m16;
      st.rate_m32_df2  = rate_m32_df2;
      st.rate_m32_sam  = rate_m32_sam;
      st.branch_mass   = bmass;
      st.mode          = mode;
      st.target_m      = target_m;
      st.do_hop2_draft = do_hop2_draft;
      st.sam_match_len = sam_len;
      d_stats[b]       = st;
    }
  }
}

// =============================================================================
// 2. Exact 32-Node (`uint64_t`) Cascaded Tree Descriptor & Builder
// =============================================================================

struct alignas(16) CascadeNodePartial {
  double  best_g;    // max (lv * inv_t + gumbel_noise_f64)
  int32_t best_tok;  // deterministic lowest-id tie-broken argmax token id
  float   best_lv;   // raw logit of best_tok
};
static_assert(sizeof(CascadeNodePartial) == 16, "CascadeNodePartial must be 16 bytes");

struct GlimmerCascadeTree32View {
  int32_t*            d_tree_tokens           = nullptr;  // [B, 32]
  int32_t*            d_tree_parent           = nullptr;  // [B, 32] (-1 for root 0; parent[i] < i)
  int32_t*            d_tree_depth            = nullptr;  // [B, 32] (0..31)
  uint64_t*           d_tree_mask             = nullptr;  // [B, 32] exact ancestor bitmask (top-32 bits 0)
  int32_t*            d_tree_pos_offset       = nullptr;  // [B, 32] == d_tree_depth (RoPE/SWA/NoPE offset)
  int32_t*            d_active_nodes          = nullptr;  // [B] 16 (M16) or 32 (M32)
  int32_t*            d_hop1_tail_nid         = nullptr;  // [B] node index of Hop-1 primary tail
  int32_t*            d_accepted_tree_indices = nullptr;  // [B, 32] accepted node indices [0..n_acc], -1 after
  int32_t*            d_out_toks              = nullptr;  // [B, 32] accepted draft tokens + bonus
  int32_t*            d_n_accepted            = nullptr;  // [B] 0..31 (0..15 in M16 mode)
  int32_t*            d_bonus_tok             = nullptr;  // [B] bonus token at deepest accepted node
  CascadeNodePartial* d_verify_partials       = nullptr;  // [B, 32, kCascadeVerifySplitMax]
};

struct GlimmerCascadeTree32 {
  GlimmerCascadeTree32View view{};
  int32_t                  max_batch = 0;

  cudaError_t allocate(int32_t batch_cap = 1) {
    free_buffers();
    max_batch = (batch_cap > 0) ? batch_cap : 1;
    const size_t n32 = static_cast<size_t>(max_batch) * kTree32Nodes;
    cudaError_t ce;
    if ((ce = cudaMalloc(&view.d_tree_tokens,           n32 * sizeof(int32_t)))  != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_tree_parent,           n32 * sizeof(int32_t)))  != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_tree_depth,            n32 * sizeof(int32_t)))  != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_tree_mask,             n32 * sizeof(uint64_t))) != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_tree_pos_offset,       n32 * sizeof(int32_t)))  != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_active_nodes,          max_batch * sizeof(int32_t))) != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_hop1_tail_nid,         max_batch * sizeof(int32_t))) != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_accepted_tree_indices, n32 * sizeof(int32_t)))  != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_out_toks,              n32 * sizeof(int32_t)))  != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_n_accepted,            max_batch * sizeof(int32_t))) != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_bonus_tok,             max_batch * sizeof(int32_t))) != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_verify_partials,       n32 * kCascadeVerifySplitMax * sizeof(CascadeNodePartial))) != cudaSuccess) { free_buffers(); return ce; }
    return cudaSuccess;
  }

  void free_buffers() noexcept {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(view.d_tree_tokens);
    freep(view.d_tree_parent);
    freep(view.d_tree_depth);
    freep(view.d_tree_mask);
    freep(view.d_tree_pos_offset);
    freep(view.d_active_nodes);
    freep(view.d_hop1_tail_nid);
    freep(view.d_accepted_tree_indices);
    freep(view.d_out_toks);
    freep(view.d_n_accepted);
    freep(view.d_bonus_tok);
    freep(view.d_verify_partials);
    max_batch = 0;
  }
};

// Exact 32-Node (`uint64_t`) Cascaded Tree Builder (supports M16_TREE16,
// M32_CASCADE_DF2, and zero-cost M32_SAM_EXTEND; Greedy + Viterbi + ZE).
// Grid: dim3(B), Block: 32 (1 warp per sequence, ~7.6 KB SMEM, 0B register spills!).
__global__ __launch_bounds__(32)
void k_glimmer_build_cascade_tree32(
    const int32_t*           __restrict__ d_anchor_tok,       // [B] optional (nullptr -> anchor_imm)
    int32_t                               anchor_imm,
    const int32_t*           __restrict__ d_cascade_mode,     // [B] optional (nullptr -> cascade_mode_imm)
    int32_t                               cascade_mode_imm,   // CascadeMode: 0=M16, 1=M32_DF2, 2=M32_SAM
    const int32_t*           __restrict__ d_hop1_cand_ids,    // [B, hop1_k, cand_stride]
    const float*             __restrict__ d_hop1_cand_probs,  // [B, hop1_k, cand_stride]
    const int32_t*           __restrict__ d_hop2_cand_ids,    // [B, hop2_k, cand_stride] optional
    const float*             __restrict__ d_hop2_cand_probs,  // [B, hop2_k, cand_stride] optional
    const float*             __restrict__ d_viterbi_B,        // [B, hop1_k+hop2_k, cand_stride] optional
    int32_t                               hop1_k,             // <= 15 (default 15)
    int32_t                               hop2_k,             // <= 15 (default 15)
    int32_t                               k_cands,            // <= 16 (2..16)
    int32_t                               cand_stride,        // >= k_cands
    int32_t                               vocab_size,
    int32_t                               build_mode_int,     // CascadeTreeBuildMode (0=GREEDY, 1=ZE)
    float                                 branch_thresh,      // default 0.80f
    float                                 depth_decay,        // default 0.96f
    float                                 viterbi_gamma,      // default 0.50f (used if d_viterbi_B != nullptr)
    float                                 ze_beta,            // default 0.25f (ZE mode)
    const uint64_t*          __restrict__ d_req_seeds,        // [B] optional
    uint64_t                              req_seed_imm,
    const int32_t*           __restrict__ d_pos0,             // [B] optional
    int32_t                               pos0_imm,
    const int32_t*           __restrict__ d_sam_toks,         // [B, sam_stride] optional Grace SAM continuation
    int32_t                               sam_stride,         // >= 16 if d_sam_toks != nullptr
    const int32_t*           __restrict__ d_sam_match_len,    // [B] optional
    int32_t                               sam_match_len_imm,
    GlimmerCascadeTree32View              out) {
  __shared__ int32_t  s_cand_ids[kCascadeMaxSteps][kCascadeMaxCands];
  __shared__ float    s_cand_lw[kCascadeMaxSteps][kCascadeMaxCands];
  __shared__ float    s_cand_vit[kCascadeMaxSteps][kCascadeMaxCands];
  __shared__ float    s_step_p1[kCascadeMaxSteps];

  __shared__ float    s_f_prio[kCascadeMaxFront];
  __shared__ float    s_f_logp[kCascadeMaxFront];
  __shared__ int32_t  s_f_tok[kCascadeMaxFront];
  __shared__ int32_t  s_f_par[kCascadeMaxFront];
  __shared__ int32_t  s_f_dep[kCascadeMaxFront];
  __shared__ uint8_t  s_f_flags[kCascadeMaxFront];  // bit0=used, bit1=is_hop1_primary

  __shared__ int32_t  s_n_tok[kTree32Nodes];
  __shared__ int32_t  s_n_par[kTree32Nodes];
  __shared__ int32_t  s_n_dep[kTree32Nodes];
  __shared__ uint64_t s_n_mask[kTree32Nodes];
  __shared__ float    s_n_logp[kTree32Nodes];

  const int32_t b    = static_cast<int32_t>(blockIdx.x);
  const int     lane = threadIdx.x & 31;

  const int32_t hop1_row_k = max(hop1_k, 1);
  const int32_t hop2_row_k = max(hop2_k, 0);
  const int32_t K1         = min(hop1_row_k, kCascadeHop1K);
  const int32_t K2_in      = min(hop2_row_k, kCascadeHop2K);
  const int32_t stride     = max(cand_stride, 1);
  const int32_t KC         = min(min(max(k_cands, 1), kCascadeMaxCands), stride);
  const int32_t anchor   = (d_anchor_tok   != nullptr) ? __ldg(d_anchor_tok + b)   : anchor_imm;
  const int32_t cmode    = (d_cascade_mode != nullptr) ? __ldg(d_cascade_mode + b) : cascade_mode_imm;
  const uint64_t seed    = (d_req_seeds    != nullptr) ? __ldg(d_req_seeds + b)    : (req_seed_imm + static_cast<uint64_t>(b));
  const int32_t pos0     = (d_pos0         != nullptr) ? __ldg(d_pos0 + b)         : pos0_imm;
  const int32_t sam_len  = (d_sam_match_len != nullptr) ? __ldg(d_sam_match_len + b) : sam_match_len_imm;
  const int32_t v_bound  = (vocab_size > 0) ? vocab_size : 202048;

  const bool is_m16      = (cmode == static_cast<int32_t>(CascadeMode::M16_TREE16));
  const bool is_sam_mode = (cmode == static_cast<int32_t>(CascadeMode::M32_SAM_EXTEND));
  const bool is_df2_mode = (!is_m16 && !is_sam_mode);
  const int32_t target_nodes = is_m16 ? kTree16Nodes : kTree32Nodes;

  const bool has_hop2 = is_df2_mode && (d_hop2_cand_ids != nullptr) &&
                        (d_hop2_cand_probs != nullptr) && (K2_in > 0);
  const int32_t K2    = has_hop2 ? K2_in : 0;
  const int32_t total_steps = K1 + K2;  // <= 30

  const auto bmode     = static_cast<CascadeTreeBuildMode>(build_mode_int);
  const bool is_ze     = (bmode == CascadeTreeBuildMode::ZERO_ENTROPY);
  const float log_dec  = __logf(fminf(fmaxf(depth_decay, 1.0e-4f), 1.0f));
  const bool use_vit   = (d_viterbi_B != nullptr) && (viterbi_gamma > 0.0f);

  // ---------------------------------------------------------------------------
  // Zero-SMEM O(1) Warp-Parallel Fast Paths (~2.0-2.5 us, 0B spills!)
  //   1. M16_TREE16 confident chain (all p1 >= branch_thresh)
  //   2. M32_SAM_EXTEND full 16-token Grace SAM continuation
  //   3. M32_CASCADE_DF2 confident 30-step Hop-1+Hop-2 chain + globally optimal
  //      32nd-slot 2nd-best branch (provably identical to full best-first!)
  // ---------------------------------------------------------------------------
  if (!is_ze && !use_vit && K1 == kCascadeHop1K) {
    if (is_m16) {
      int32_t t1 = 0;
      float   p1 = 1.0f;
      if (lane < kCascadeHop1K) {
        const size_t idx = (static_cast<size_t>(b) * static_cast<size_t>(hop1_row_k) + lane) *
                           static_cast<size_t>(stride);
        t1 = __ldg(d_hop1_cand_ids + idx);
        p1 = fminf(fmaxf(__ldg(d_hop1_cand_probs + idx), 0.0f), 1.0f);
      }
      const uint32_t bad = __ballot_sync(
          0xFFFFFFFFu, (lane < kCascadeHop1K) && (p1 < branch_thresh || t1 < 0 || t1 >= v_bound));
      if (bad == 0u) {
        const int32_t prev_t1 = __shfl_up_sync(0xFFFFFFFFu, t1, 1);
        const size_t  o       = static_cast<size_t>(b) * kTree32Nodes + lane;
        const bool    act_n   = (lane < kTree16Nodes);
        const int32_t tok_o   = (lane == 0) ? anchor : (act_n ? prev_t1 : 0);
        const int32_t par_o   = (lane == 0) ? -1 : (act_n ? (lane - 1) : -1);
        const int32_t dep_o   = act_n ? lane : 0;
        const uint64_t msk_o  = act_n ? ((1ULL << (lane + 1)) - 1ULL) : 0ULL;
        out.d_tree_tokens[o] = tok_o;
        out.d_tree_parent[o] = par_o;
        out.d_tree_depth[o]  = dep_o;
        out.d_tree_mask[o]   = msk_o;
        if (out.d_tree_pos_offset) out.d_tree_pos_offset[o] = dep_o;
        if (lane == 0) {
          if (out.d_active_nodes)  out.d_active_nodes[b]  = kTree16Nodes;
          if (out.d_hop1_tail_nid) out.d_hop1_tail_nid[b] = kCascadeHop1K;
        }
        return;
      }
    } else if (is_sam_mode && d_sam_toks != nullptr && sam_len >= 16 && sam_stride >= 16) {
      int32_t my_tok = anchor;
      if (lane >= 1 && lane <= kCascadeHop1K) {
        const size_t idx = (static_cast<size_t>(b) * static_cast<size_t>(hop1_row_k) + (lane - 1)) *
                           static_cast<size_t>(stride);
        my_tok = __ldg(d_hop1_cand_ids + idx);
      } else if (lane > kCascadeHop1K) {
        my_tok = __ldg(d_sam_toks + static_cast<size_t>(b) * sam_stride + (lane - 16));
      }
      const uint32_t bad = __ballot_sync(
          0xFFFFFFFFu, (lane > 0) && (my_tok < 0 || my_tok >= v_bound));
      if (bad == 0u) {
        const size_t   o     = static_cast<size_t>(b) * kTree32Nodes + lane;
        const uint64_t msk_o = ((1ULL << (lane + 1)) - 1ULL) & 0xFFFFFFFFULL;
        out.d_tree_tokens[o] = my_tok;
        out.d_tree_parent[o] = (lane == 0) ? -1 : (lane - 1);
        out.d_tree_depth[o]  = lane;
        out.d_tree_mask[o]   = msk_o;
        if (out.d_tree_pos_offset) out.d_tree_pos_offset[o] = lane;
        if (lane == 0) {
          if (out.d_active_nodes)  out.d_active_nodes[b]  = kTree32Nodes;
          if (out.d_hop1_tail_nid) out.d_hop1_tail_nid[b] = kCascadeHop1K;
        }
        return;
      }
    } else if (is_df2_mode && has_hop2 && K2 == kCascadeHop2K && KC >= 2) {
      int32_t t1 = 0, t2 = -1;
      float   p1 = 1.0f, p2 = 0.0f;
      if (lane < kCascadeHop1K) {
        const size_t idx = (static_cast<size_t>(b) * static_cast<size_t>(hop1_row_k) + lane) *
                           static_cast<size_t>(stride);
        t1 = __ldg(d_hop1_cand_ids + idx + 0);
        t2 = __ldg(d_hop1_cand_ids + idx + 1);
        p1 = fminf(fmaxf(__ldg(d_hop1_cand_probs + idx + 0), 0.0f), 1.0f);
        p2 = fminf(fmaxf(__ldg(d_hop1_cand_probs + idx + 1), 0.0f), 1.0f);
      } else if (lane < kCascadeMaxSteps) {
        const int32_t s2 = lane - kCascadeHop1K;
        const size_t idx = (static_cast<size_t>(b) * static_cast<size_t>(hop2_row_k) + s2) *
                           static_cast<size_t>(stride);
        t1 = __ldg(d_hop2_cand_ids + idx + 0);
        t2 = __ldg(d_hop2_cand_ids + idx + 1);
        p1 = fminf(fmaxf(__ldg(d_hop2_cand_probs + idx + 0), 0.0f), 1.0f);
        p2 = fminf(fmaxf(__ldg(d_hop2_cand_probs + idx + 1), 0.0f), 1.0f);
      }
      const uint32_t bad = __ballot_sync(
          0xFFFFFFFFu,
          (lane < kCascadeMaxSteps) &&
              (p1 < branch_thresh || p2 > p1 || t1 < 0 || t1 >= v_bound));
      if (bad == 0u) {
        const float lw1 = (lane < kCascadeMaxSteps)
            ? (__logf(fmaxf(p1, 1.0e-12f)) + log_dec) : 0.0f;
        float cum_lp = lw1;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const float prev = __shfl_up_sync(0xFFFFFFFFu, cum_lp, off);
          if (lane >= off && lane < kCascadeMaxSteps) cum_lp += prev;
        }
        const float up_lp         = __shfl_up_sync(0xFFFFFFFFu, cum_lp, 1);
        const float par_lp        = (lane == 0) ? 0.0f : up_lp;
        const float chain_tail_lp = __shfl_sync(0xFFFFFFFFu, cum_lp, kCascadeMaxSteps - 1);

        const bool valid_b2 = (lane < kCascadeMaxSteps) && (t2 >= 0) && (t2 < v_bound) && (t2 != t1);
        float   b2_lp = valid_b2 ? (par_lp + __logf(fmaxf(p2, 1.0e-12f)) + log_dec) : -1.0e30f;
        int32_t b2_st = valid_b2 ? lane : 32;
        int32_t b2_tk = valid_b2 ? t2   : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float   olp = __shfl_xor_sync(0xFFFFFFFFu, b2_lp, off);
          const int32_t ost = __shfl_xor_sync(0xFFFFFFFFu, b2_st, off);
          const int32_t otk = __shfl_xor_sync(0xFFFFFFFFu, b2_tk, off);
          if (olp > b2_lp || (olp == b2_lp && ost < b2_st)) {
            b2_lp = olp;
            b2_st = ost;
            b2_tk = otk;
          }
        }
        if (b2_st < kCascadeMaxSteps && chain_tail_lp >= b2_lp) {
          const int32_t prev_t1 = __shfl_up_sync(0xFFFFFFFFu, t1, 1);
          const size_t  o       = static_cast<size_t>(b) * kTree32Nodes + lane;
          int32_t  tok_o = 0;
          int32_t  par_o = -1;
          int32_t  dep_o = 0;
          uint64_t msk_o = 1ULL;
          if (lane == 0) {
            tok_o = anchor;
            par_o = -1;
            dep_o = 0;
            msk_o = 1ULL;
          } else if (lane <= kCascadeMaxSteps) {
            tok_o = prev_t1;
            par_o = lane - 1;
            dep_o = lane;
            msk_o = (1ULL << (lane + 1)) - 1ULL;
          } else {
            // Node 31: single highest-value 2nd-best branch across Hop-1 + Hop-2!
            tok_o = b2_tk;
            par_o = b2_st;
            dep_o = b2_st + 1;
            msk_o = ((1ULL << (b2_st + 1)) - 1ULL) | (1ULL << 31);
          }
          out.d_tree_tokens[o] = tok_o;
          out.d_tree_parent[o] = par_o;
          out.d_tree_depth[o]  = dep_o;
          out.d_tree_mask[o]   = msk_o;
          if (out.d_tree_pos_offset) out.d_tree_pos_offset[o] = dep_o;
          if (lane == 0) {
            if (out.d_active_nodes)  out.d_active_nodes[b]  = kTree32Nodes;
            if (out.d_hop1_tail_nid) out.d_hop1_tail_nid[b] = kCascadeHop1K;
          }
          return;
        }
      }
    }
  }

  // Step 1 (General Branching / ZE / Viterbi Path):
  // Load 2 steps per iteration across all 32 lanes (half=0: lanes 0..15, half=1: lanes 16..31)
  // -> 100% warp utilization, 2x faster than 1-step-per-iteration!
  const int  half = lane >> 4;   // 0 or 1
  const int  cl   = lane & 15;   // 0..15 candidate index
  const bool act_cl = (cl < KC);
  for (int32_t s_base = 0; s_base < total_steps; s_base += 2) {
    const int32_t s     = s_base + half;
    const bool    s_ok  = (s < total_steps);
    const bool    my_ok = s_ok && act_cl;
    int32_t cid = -(cl + 1);
    float   q   = 0.0f;
    float   vb  = 0.0f;
    if (my_ok) {
      if (s < K1) {
        const size_t idx = (static_cast<size_t>(b) * static_cast<size_t>(hop1_row_k) + s) *
                           static_cast<size_t>(stride) + cl;
        cid = __ldg(d_hop1_cand_ids + idx);
        q   = fminf(fmaxf(__ldg(d_hop1_cand_probs + idx), 0.0f), 1.0f);
      } else {
        const int32_t s2 = s - K1;
        const size_t idx = (static_cast<size_t>(b) * static_cast<size_t>(hop2_row_k) + s2) *
                           static_cast<size_t>(stride) + cl;
        cid = __ldg(d_hop2_cand_ids + idx);
        q   = fminf(fmaxf(__ldg(d_hop2_cand_probs + idx), 0.0f), 1.0f);
      }
      if (use_vit) {
        const size_t v_step = (s < K1) ? static_cast<size_t>(s)
                                       : (static_cast<size_t>(hop1_row_k) + static_cast<size_t>(s - K1));
        const size_t vidx = (static_cast<size_t>(b) * static_cast<size_t>(hop1_row_k + hop2_row_k) + v_step) *
                            static_cast<size_t>(stride) + cl;
        vb = __ldg(d_viterbi_B + vidx);
      }
    }

    // Independent 16-lane reductions within each half-warp (lanes 0..15 and 16..31)!
    float p1 = my_ok ? q : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      p1 = fmaxf(p1, __shfl_xor_sync(0xFFFFFFFFu, p1, off));
    }

    float vit_adv = 0.0f;
    if (use_vit) {
      float vmax = my_ok ? vb : -1.0e30f;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, off));
      }
      vit_adv = my_ok ? (viterbi_gamma * (vb - vmax)) : -1.0e30f;
    }

    float lw = -1.0e30f;
    const bool valid_tok = my_ok && (cid >= 0) && (cid < v_bound);
    if (is_ze) {
      float rs = -1.0e30f;
      if (valid_tok) {
        const float u      = stateless_u01(seed, pos0 + s, cid);
        const float q_safe = (q > 1.0e-12f) ? q : 1.0e-12f;
        rs = ze_beta * (__logf(u) / q_safe);
      }
      float max_rs = rs;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        max_rs = fmaxf(max_rs, __shfl_xor_sync(0xFFFFFFFFu, max_rs, off));
      }
      double pe = valid_tok ? exp(static_cast<double>(rs - max_rs)) : 0.0;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        pe += __shfl_xor_sync(0xFFFFFFFFu, pe, off);
      }
      const float log_pz = static_cast<float>(log(pe > 1.0e-30 ? pe : 1.0e-30));
      lw = valid_tok ? ((rs - max_rs) - log_pz) : -1.0e30f;
    } else {
      lw = valid_tok ? (__logf(fmaxf(q, 1.0e-12f)) + log_dec) : -1.0e30f;
    }

    if (my_ok) {
      s_cand_ids[s][cl] = cid;
      s_cand_lw[s][cl]  = lw;
      s_cand_vit[s][cl] = vit_adv;
    }
    if (cl == 0 && s_ok) {
      s_step_p1[s] = p1;
    }
  }
  const bool act = (lane < KC);

  // Initialize node slots (all 32 lanes in parallel)
  s_n_tok[lane]  = (lane == 0) ? anchor : 0;
  s_n_par[lane]  = -1;
  s_n_dep[lane]  = 0;
  s_n_mask[lane] = (lane == 0) ? 1ULL : 0ULL;
  s_n_logp[lane] = 0.0f;
  __syncwarp();

  int32_t n_nodes       = 1;
  int32_t f_cnt         = 0;
  int32_t hop1_tail_nid = -1;

  // Helper lambda: push top `fanout` unique valid candidates from `step` under parent `par_nid`.
  // Executed by ALL 32 lanes in lockstep so warp shuffles & __match_any_sync are 100% uniform.
  auto push_step_children = [&](int32_t par_nid, int32_t step, float par_logp,
                                int32_t child_dep, bool par_is_hop1_prim,
                                bool skip_primary_c0) {
    const int32_t cand_id_l = act ? s_cand_ids[step][lane] : -(lane + 1);
    const float   lw_l  = act ? s_cand_lw[step][lane]  : -1.0e30f;
    const float   vit_l = act ? s_cand_vit[step][lane] : 0.0f;
    const float   pr_l  = act ? (par_logp + lw_l + vit_l) : -1.0e30f;

    // 1-instruction hardware deduplication across lanes 0..KC-1
    const uint32_t eq_prev = __match_any_sync(0xFFFFFFFFu, cand_id_l) & ((1u << lane) - 1u);
    bool avail = act && (cand_id_l >= 0) && (cand_id_l < v_bound) && (eq_prev == 0u);
    if (skip_primary_c0 && lane == 0) avail = false;

    const float p1 = s_step_p1[step];
    const int32_t max_k_d = (step <= 1) ? 4 : ((step <= 4) ? 3 : 2);
    int32_t fanout = min(max_k_d, KC);
    if (!is_ze && p1 >= branch_thresh) {
      // In M=16 mode: linear chain (fanout=1) matches Wave 4 Tree-16;
      // In M=32 mode: keep fanout=min(2, KC) so node 31 captures highest-value 2nd-best branch!
      fanout = is_m16 ? 1 : min(2, KC);
    }
    if (skip_primary_c0 && fanout < min(2, KC)) fanout = min(2, KC);

    // Track primary Hop-1 token ID (lane 0 = Hop-1 argmax that Hop-2 was conditioned on)
    const int32_t prim_tok = __shfl_sync(0xFFFFFFFFu, cand_id_l, 0);

    for (int32_t r = 0; r < fanout; ++r) {
      float   v   = avail ? pr_l : -1.0e30f;
      int32_t idx = avail ? lane : 32;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        const float   ov   = __shfl_xor_sync(0xFFFFFFFFu, v,   off);
        const int32_t oidx = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if (ov > v || (ov == v && oidx < idx)) {
          v   = ov;
          idx = oidx;
        }
      }
      const int32_t best_c = __shfl_sync(0xFFFFFFFFu, idx, 0);
      if (best_c >= KC) break;
      if (lane == best_c) avail = false;

      const float   best_p  = __shfl_sync(0xFFFFFFFFu, v,    0);
      const float   best_lw = __shfl_sync(0xFFFFFFFFu, lw_l, best_c);
      const int32_t best_id = __shfl_sync(0xFFFFFFFFu, cand_id_l, best_c);

      // 1-instruction check that (par_nid, best_id) is not already in the tree
      const uint32_t dup_tree = __ballot_sync(
          0xFFFFFFFFu, (lane < n_nodes) && (s_n_par[lane] == par_nid) && (s_n_tok[lane] == best_id));
      if (dup_tree != 0u) continue;

      if (f_cnt < kCascadeMaxFront) {
        if (lane == 0) {
          s_f_prio[f_cnt]  = best_p;
          s_f_logp[f_cnt]  = par_logp + best_lw;
          s_f_tok[f_cnt]   = best_id;
          s_f_par[f_cnt]   = par_nid;
          s_f_dep[f_cnt]   = child_dep;
          const bool is_p1 = par_is_hop1_prim && (step < K1) && (best_id == prim_tok);
          s_f_flags[f_cnt] = is_p1 ? 2u : 0u;
        }
        ++f_cnt;
      }
    }
    __syncwarp();
  };

  if (is_sam_mode) {
    // -------------------------------------------------------------------------
    // Mode 2: Zero-Cost Grace SAM-Extended Tree-32
    //   - Nodes 1..K1: Hop-1 primary chain (while saving Hop-1 Viterbi branches)
    //   - Nodes K1+1..min(31, K1+sam_len): Grace SAM continuation from Hop-1 tail
    //   - Remaining slots (if sam_len < 16): top Hop-1 Viterbi branches
    // -------------------------------------------------------------------------
    float chain_lp = 0.0f;
    for (int32_t d = 0; d < K1 && n_nodes < target_nodes; ++d) {
      const int32_t par_nid  = n_nodes - 1;
      const int32_t tok_top1 = s_cand_ids[d][0];
      const float   lw_top1  = s_cand_lw[d][0];
      const int32_t safe_tok = (tok_top1 >= 0 && tok_top1 < v_bound) ? tok_top1 : 0;

      // Save Hop-1 2nd-best..fanout branches in frontier before advancing chain
      push_step_children(par_nid, d, chain_lp, d + 1, false, true);

      chain_lp += lw_top1;
      if (lane == 0) {
        s_n_tok[n_nodes]  = safe_tok;
        s_n_par[n_nodes]  = par_nid;
        s_n_dep[n_nodes]  = d + 1;
        s_n_mask[n_nodes] = s_n_mask[par_nid] | (1ULL << n_nodes);
        s_n_logp[n_nodes] = chain_lp;
      }
      ++n_nodes;
      __syncwarp();
    }
    hop1_tail_nid = n_nodes - 1;

    // Attach Grace SAM continuation chain directly onto hop1_tail_nid (depths 16..31!)
    if (d_sam_toks != nullptr && sam_len > 0 && sam_stride > 0) {
      const int32_t sam_cap = min(sam_len, min(sam_stride, target_nodes - n_nodes));
      int32_t cur_par = hop1_tail_nid;
      for (int32_t j = 0; j < sam_cap && n_nodes < target_nodes; ++j) {
        const int32_t st = __ldg(d_sam_toks + static_cast<size_t>(b) * sam_stride + j);
        if (st < 0 || st >= v_bound) break;
        const int32_t cdep = s_n_dep[cur_par] + 1;
        if (cdep >= kTree32Nodes) break;
        if (lane == 0) {
          s_n_tok[n_nodes]  = st;
          s_n_par[n_nodes]  = cur_par;
          s_n_dep[n_nodes]  = cdep;
          s_n_mask[n_nodes] = s_n_mask[cur_par] | (1ULL << n_nodes);
          s_n_logp[n_nodes] = s_n_logp[cur_par] + log_dec;
        }
        cur_par = n_nodes;
        ++n_nodes;
        __syncwarp();
      }
    }

    // Fill any remaining slots (e.g. sam_len in 12..15) with highest-value Hop-1 branches!
    while (n_nodes < target_nodes) {
      float   best_p  = -FLT_MAX;
      int32_t best_fi = 0x7FFFFFFF;
      const int32_t n_slots = (f_cnt + 31) >> 5;
      for (int32_t slot = 0; slot < n_slots; ++slot) {
        const int fi = (slot << 5) + lane;
        if (fi < f_cnt && (s_f_flags[fi] & 1u) == 0u) {
          const float p = s_f_prio[fi];
          if (p > best_p || (p == best_p && fi < best_fi)) {
            best_p  = p;
            best_fi = fi;
          }
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float   op  = __shfl_xor_sync(0xFFFFFFFFu, best_p,  off);
        const int32_t ofi = __shfl_xor_sync(0xFFFFFFFFu, best_fi, off);
        if (op > best_p || (op == best_p && ofi < best_fi)) {
          best_p  = op;
          best_fi = ofi;
        }
      }
      if (best_fi >= f_cnt) break;

      const int32_t p_tok = s_f_tok[best_fi];
      const int32_t p_par = s_f_par[best_fi];
      const int32_t p_dep = s_f_dep[best_fi];
      const float   p_lp  = s_f_logp[best_fi];
      if (lane == 0) s_f_flags[best_fi] |= 1u;
      __syncwarp();

      const uint32_t dup_tree = __ballot_sync(
          0xFFFFFFFFu, (lane < n_nodes) && (s_n_par[lane] == p_par) && (s_n_tok[lane] == p_tok));
      if (dup_tree != 0u) continue;

      const int32_t nid = n_nodes;
      if (lane == 0) {
        s_n_tok[nid]  = p_tok;
        s_n_par[nid]  = p_par;
        s_n_dep[nid]  = p_dep;
        s_n_mask[nid] = s_n_mask[p_par] | (1ULL << nid);
        s_n_logp[nid] = p_lp;
      }
      ++n_nodes;
      __syncwarp();

      if (p_dep < K1 && n_nodes < target_nodes) {
        push_step_children(nid, p_dep, p_lp, p_dep + 1, false, false);
      }
    }
  } else {
    // -------------------------------------------------------------------------
    // Mode 0 (M16_TREE16) & Mode 1 (M32_CASCADE_DF2):
    //   Exact best-first Viterbi / ZE tree expansion over Hop-1 (0..K1-1)
    //   and Hop-2 (K1..K1+K2-1, attached strictly at the Hop-1 primary tail!).
    // -------------------------------------------------------------------------
    push_step_children(0, 0, 0.0f, 1, true, false);

    while (n_nodes < target_nodes) {
      float   best_p  = -FLT_MAX;
      int32_t best_fi = 0x7FFFFFFF;
      const int32_t n_slots = (f_cnt + 31) >> 5;
      for (int32_t slot = 0; slot < n_slots; ++slot) {
        const int fi = (slot << 5) + lane;
        if (fi < f_cnt && (s_f_flags[fi] & 1u) == 0u) {
          const float p = s_f_prio[fi];
          if (p > best_p || (p == best_p && fi < best_fi)) {
            best_p  = p;
            best_fi = fi;
          }
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float   op  = __shfl_xor_sync(0xFFFFFFFFu, best_p,  off);
        const int32_t ofi = __shfl_xor_sync(0xFFFFFFFFu, best_fi, off);
        if (op > best_p || (op == best_p && ofi < best_fi)) {
          best_p  = op;
          best_fi = ofi;
        }
      }
      if (best_fi >= f_cnt) break;

      const int32_t p_tok  = s_f_tok[best_fi];
      const int32_t p_par  = s_f_par[best_fi];
      const int32_t p_dep  = s_f_dep[best_fi];
      const float   p_lp   = s_f_logp[best_fi];
      const bool    p_prim = ((s_f_flags[best_fi] & 2u) != 0u);
      if (lane == 0) s_f_flags[best_fi] |= 1u;
      __syncwarp();

      const uint32_t dup_tree = __ballot_sync(
          0xFFFFFFFFu, (lane < n_nodes) && (s_n_par[lane] == p_par) && (s_n_tok[lane] == p_tok));
      if (dup_tree != 0u) continue;

      const int32_t nid = n_nodes;
      if (lane == 0) {
        s_n_tok[nid]  = p_tok;
        s_n_par[nid]  = p_par;
        s_n_dep[nid]  = p_dep;
        s_n_mask[nid] = s_n_mask[p_par] | (1ULL << nid);
        s_n_logp[nid] = p_lp;
      }
      ++n_nodes;
      __syncwarp();

      if (p_dep == K1 && p_prim) {
        hop1_tail_nid = nid;
      }

      if (n_nodes < target_nodes) {
        if (p_dep < K1) {
          push_step_children(nid, p_dep, p_lp, p_dep + 1, p_prim, false);
        } else if (has_hop2 && p_dep == K1 && p_prim) {
          // Exact Hop-1 primary tail -> attach Hop-2 continuation!
          push_step_children(nid, K1, p_lp, K1 + 1, false, false);
        } else if (has_hop2 && p_dep > K1 && p_dep < total_steps) {
          push_step_children(nid, p_dep, p_lp, p_dep + 1, false, false);
        }
      }
    }
  }

  // Deterministic valid-DAG padding if degenerate inputs (e.g. k_cands == 1 and
  // K1+K2 < 31) leave trailing active slots unfilled: attaches unique fallback
  // leaves under root 0 so EVERY active node satisfies parent[i] < i & unique siblings.
  int32_t pad_cand = 0;
  while (n_nodes < target_nodes) {
    while (pad_cand < v_bound) {
      const uint32_t dup_root = __ballot_sync(
          0xFFFFFFFFu, (lane < n_nodes) && (s_n_par[lane] == 0) && (s_n_tok[lane] == pad_cand));
      if (dup_root == 0u) break;
      ++pad_cand;
    }
    const int32_t safe_pad = (pad_cand < v_bound) ? pad_cand : 0;
    if (lane == 0) {
      s_n_tok[n_nodes]  = safe_pad;
      s_n_par[n_nodes]  = 0;
      s_n_dep[n_nodes]  = 1;
      s_n_mask[n_nodes] = 1ULL | (1ULL << n_nodes);
      s_n_logp[n_nodes] = -1.0e20f;
    }
    ++pad_cand;
    ++n_nodes;
    __syncwarp();
  }

  // Coalesced 32-lane store of verified Tree-32 metadata
  const size_t o   = static_cast<size_t>(b) * kTree32Nodes + lane;
  const bool   act_node = (lane < target_nodes);
  const int32_t dep_out = act_node ? s_n_dep[lane] : 0;
  // Guarantee strict top-32 bits zero on uint64_t tree_mask
  const uint64_t mask_out = act_node ? (s_n_mask[lane] & 0xFFFFFFFFULL) : 0ULL;

  out.d_tree_tokens[o]     = act_node ? s_n_tok[lane] : 0;
  out.d_tree_parent[o]     = act_node ? s_n_par[lane] : -1;
  out.d_tree_depth[o]      = dep_out;
  out.d_tree_mask[o]       = mask_out;
  if (out.d_tree_pos_offset) out.d_tree_pos_offset[o] = dep_out;

  if (lane == 0) {
    if (out.d_active_nodes)  out.d_active_nodes[b]  = target_nodes;
    if (out.d_hop1_tail_nid) out.d_hop1_tail_nid[b] = hop1_tail_nid;
  }
}

// =============================================================================
// 3. Strictly 0.000000 KL Tree-32 Verifiers (Greedy + Stateless ZE)
// =============================================================================

// Helper: Extract exact lowest-id tie-broken argmax over [B, logits_seq_stride, V] FP32 logits.
// Grid: dim3(B, 32), Block: 256 (0B spills!).
__global__ __launch_bounds__(256)
void k_glimmer_argmax_tree32_logits(
    const float*   __restrict__ target_logits,    // [B, logits_seq_stride, V]
    int32_t                     vocab_size,
    const int32_t* __restrict__ d_active_nodes,   // optional [B] (nullptr -> min(32, logits_seq_stride))
    int32_t*       __restrict__ d_target_argmax,  // [B, 32]
    int32_t                     logits_seq_stride = kTree32Nodes
) {
  __shared__ float   s_val[8];
  __shared__ int32_t s_idx[8];

  const int32_t b          = static_cast<int32_t>(blockIdx.x);
  const int32_t node_v     = static_cast<int32_t>(blockIdx.y);
  const int32_t seq_stride = (logits_seq_stride > 0) ? logits_seq_stride : kTree32Nodes;
  const int32_t active     = (d_active_nodes != nullptr)
      ? min(min(max(__ldg(d_active_nodes + b), 1), kTree32Nodes), seq_stride)
      : min(kTree32Nodes, seq_stride);

  const size_t node_off = static_cast<size_t>(b) * kTree32Nodes + node_v;
  if (node_v >= active) {
    if (threadIdx.x == 0) d_target_argmax[node_off] = 0;
    return;
  }

  const int tid  = threadIdx.x;
  const int lane = tid & 31;
  const int wid  = tid >> 5;
  const size_t logit_row = static_cast<size_t>(b) * static_cast<size_t>(seq_stride) + node_v;
  const float* row = target_logits + logit_row * static_cast<size_t>(vocab_size);

  float   best_v = -FLT_MAX;
  int32_t best_i = 0x7FFFFFFF;
  for (int32_t v = tid; v < vocab_size; v += 256) {
    const float lv = __ldg(row + v);
    if (!isfinite(lv)) continue;
    if (lv > best_v || (lv == best_v && v < best_i)) {
      best_v = lv;
      best_i = v;
    }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float   ov = __shfl_down_sync(0xFFFFFFFFu, best_v, o);
    const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, o);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_val[wid] = best_v;
    s_idx[wid] = best_i;
  }
  __syncthreads();

  if (wid == 0) {
    float   wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
    int32_t wi = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float   ov = __shfl_down_sync(0xFFFFFFFFu, wv, o);
      const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, o);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      if (wi < 0 || wi >= vocab_size) wi = 0;
      d_target_argmax[node_off] = wi;
    }
  }
}

// 3a. Exact Greedy Tree-32 Verifier (1 warp per sequence, 0B SMEM, 0B spills, ~1.5 us!).
// Handles BOTH M=16 (`active_nodes == 16`) and M=32 (`active_nodes == 32`) seamlessly.
// Strictly 0.000000 KL: 100% bit-identical to greedy autoregressive decode.
__global__ __launch_bounds__(32)
void k_glimmer_verify_cascade_tree32_greedy(
    GlimmerCascadeTree32View    tree,
    const int32_t* __restrict__ d_target_argmax,  // [B, logits_seq_stride]
    int32_t                     logits_seq_stride = kTree32Nodes
) {
  const int32_t b          = static_cast<int32_t>(blockIdx.x);
  const int     lane       = threadIdx.x & 31;
  const size_t  off        = static_cast<size_t>(b) * kTree32Nodes;
  const int32_t seq_stride = (logits_seq_stride > 0) ? logits_seq_stride : kTree32Nodes;
  const size_t  pred_off   = static_cast<size_t>(b) * static_cast<size_t>(seq_stride);
  const int32_t active     = (tree.d_active_nodes != nullptr)
      ? min(min(max(__ldg(tree.d_active_nodes + b), 1), kTree32Nodes), seq_stride)
      : min(kTree32Nodes, seq_stride);

  const bool    own  = (lane < active);
  const int32_t tok  = own ? __ldg(tree.d_tree_tokens + off + lane) : -1;
  const int32_t par  = own ? __ldg(tree.d_tree_parent + off + lane) : -2;
  const int32_t pred = own ? __ldg(d_target_argmax    + pred_off + lane) : -1;

  int32_t my_acc_idx = -1;
  int32_t my_out_tok = 0;
  int32_t acc        = 0;
  int32_t bonus      = 0;
  detail::warp_walk_tree32(active, tok, par, pred, my_acc_idx, my_out_tok, acc, bonus);

  tree.d_out_toks[off + lane]              = my_out_tok;
  tree.d_accepted_tree_indices[off + lane] = my_acc_idx;
  if (lane == 0) {
    if (tree.d_n_accepted) tree.d_n_accepted[b] = acc;
    if (tree.d_bonus_tok)  tree.d_bonus_tok[b]  = bonus;
  }
}

// 3b. Exact Stateless Zero Entropy Speculation (ZE) Tree-32 Verifier (0.000000 KL!).
// Uses exact `gumbel_noise_f64(req_seed, pos0 + tree_depth[v], vocab_id)` (100%
// bit-identical to autoregressive Gumbel-Max decode!).
// Grid: dim3(B), Block: 512 (16 warps; 128 regs/thr budget -> 0B spills! Each warp
// handles node `wid` and, when `wid + 16 < active`, node `wid + 16`).
__global__ __launch_bounds__(512, 1)
void k_glimmer_verify_cascade_tree32_ze(
    GlimmerCascadeTree32View    tree,
    const float*   __restrict__ target_logits,    // [B, logits_seq_stride, V]
    int32_t                     vocab_size,
    float                       temperature,
    int32_t                     top_k,
    float                       top_p,
    const uint64_t* __restrict__ d_req_seeds,     // [B] optional (nullptr -> req_seed_imm + b)
    uint64_t                    req_seed_imm,
    const int32_t* __restrict__ d_pos0,           // [B] optional (nullptr -> pos0_imm)
    int32_t                     pos0_imm,
    float                       min_p             = 0.0f,   // <= 0: disabled
    const float*   __restrict__ d_min_p           = nullptr,
    int32_t                     logits_seq_stride = kTree32Nodes) {
  __shared__ int32_t s_z[kTree32Nodes];

  const int32_t b          = static_cast<int32_t>(blockIdx.x);
  const int     wid        = threadIdx.x >> 5;  // 0..15
  const int     lane       = threadIdx.x & 31;
  const size_t  off        = static_cast<size_t>(b) * kTree32Nodes;
  const int32_t seq_stride = (logits_seq_stride > 0) ? logits_seq_stride : kTree32Nodes;
  const int32_t active     = (tree.d_active_nodes != nullptr)
      ? min(min(max(__ldg(tree.d_active_nodes + b), 1), kTree32Nodes), seq_stride)
      : min(kTree32Nodes, seq_stride);

  const uint64_t seed   = (d_req_seeds != nullptr) ? __ldg(d_req_seeds + b)
                                                   : (req_seed_imm + static_cast<uint64_t>(b));
  const int32_t  pos0   = (d_pos0      != nullptr) ? __ldg(d_pos0 + b)  : pos0_imm;
  const float    eff_mp = (d_min_p     != nullptr) ? __ldg(d_min_p + b) : min_p;

  const int32_t* pos_ptr = (tree.d_tree_pos_offset != nullptr)
      ? tree.d_tree_pos_offset : tree.d_tree_depth;

  // Pass 1: nodes 0..15; Pass 2 (only in M=32 mode): nodes 16..31
  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int32_t node_v = wid + (pass << 4);
    if (node_v < active) {
      const int32_t dep_v    = __ldg(pos_ptr + off + node_v);
      const size_t  logit_r  = static_cast<size_t>(b) * static_cast<size_t>(seq_stride) + node_v;
      const float*  row_v    = target_logits + logit_r * static_cast<size_t>(vocab_size);
      int32_t  z_tok   = 0;
      float    z_logit = 0.0f;
      uint32_t tau_k   = 0u;
      detail::warp_fixed_randomness_gumbel_draw(
          row_v, vocab_size, temperature, top_k, top_p, seed, pos0 + dep_v,
          z_tok, z_logit, tau_k, eff_mp);
      if (lane == 0) s_z[node_v] = z_tok;
    } else if (lane == 0) {
      s_z[node_v] = -1;
    }
  }
  __syncthreads();

  // Warp 0 walks the verified Tree-32 in 1 warp (32 lanes -> 1-to-1 with nodes 0..31!)
  if (wid == 0) {
    const bool    own  = (lane < active);
    const int32_t tok  = own ? __ldg(tree.d_tree_tokens + off + lane) : -1;
    const int32_t par  = own ? __ldg(tree.d_tree_parent + off + lane) : -2;
    const int32_t pred = own ? s_z[lane] : -1;

    int32_t my_acc_idx = -1;
    int32_t my_out_tok = 0;
    int32_t acc        = 0;
    int32_t bonus      = 0;
    detail::warp_walk_tree32(active, tok, par, pred, my_acc_idx, my_out_tok, acc, bonus);

    tree.d_out_toks[off + lane]              = my_out_tok;
    tree.d_accepted_tree_indices[off + lane] = my_acc_idx;
    if (lane == 0) {
      if (tree.d_n_accepted) tree.d_n_accepted[b] = acc;
      if (tree.d_bonus_tok)  tree.d_bonus_tok[b]  = bonus;
    }
  }
}

// 3c. 2-Stage Multi-CTA Fast ZE Tree-32 Verifier for Full Vocab (V = 202,048 on GB10!)
// Stage 1: Grid = dim3(B * 32 * S), Block = 256. Bit-identical to 1-CTA ZE verifier!
__global__ __launch_bounds__(256, 4)
void k_glimmer_verify_cascade_tree32_ze_stage1(
    GlimmerCascadeTree32View    tree,
    const float*   __restrict__ target_logits,    // [B, logits_seq_stride, V]
    int32_t                     vocab_size,
    float                       temperature,
    const uint64_t* __restrict__ d_req_seeds,
    uint64_t                    req_seed_imm,
    const int32_t* __restrict__ d_pos0,
    int32_t                     pos0_imm,
    int32_t                     splits_per_node,  // S in [1, kCascadeVerifySplitMax]
    CascadeNodePartial* __restrict__ d_partials,  // [B, 32, S]
    int32_t                     logits_seq_stride = kTree32Nodes
) {
  __shared__ double  s_g[8];
  __shared__ int32_t s_v[8];
  __shared__ float   s_lv[8];

  const int32_t S          = max(splits_per_node, 1);
  const int32_t bid        = static_cast<int32_t>(blockIdx.x);
  const int32_t split_id   = bid % S;
  const int32_t bn         = bid / S;
  const int32_t node_v     = bn & 31;
  const int32_t b          = bn >> 5;
  const int32_t seq_stride = (logits_seq_stride > 0) ? logits_seq_stride : kTree32Nodes;

  const int32_t active = (tree.d_active_nodes != nullptr)
      ? min(min(max(__ldg(tree.d_active_nodes + b), 1), kTree32Nodes), seq_stride)
      : min(kTree32Nodes, seq_stride);

  if (node_v >= active) {
    if (threadIdx.x == 0) {
      CascadeNodePartial p;
      p.best_g   = -DBL_MAX;
      p.best_tok = 0x7FFFFFFF;
      p.best_lv  = -FLT_MAX;
      d_partials[(static_cast<size_t>(b) * kTree32Nodes + node_v) * S + split_id] = p;
    }
    return;
  }

  const int tid  = threadIdx.x;
  const int lane = tid & 31;
  const int wid  = tid >> 5;

  const size_t   node_off  = static_cast<size_t>(b) * kTree32Nodes + node_v;
  const size_t   logit_row = static_cast<size_t>(b) * static_cast<size_t>(seq_stride) + node_v;
  const uint64_t seed      = (d_req_seeds != nullptr) ? __ldg(d_req_seeds + b)
                                                      : (req_seed_imm + static_cast<uint64_t>(b));
  const int32_t  pos0      = (d_pos0      != nullptr) ? __ldg(d_pos0 + b) : pos0_imm;
  const int32_t* pos_ptr   = (tree.d_tree_pos_offset != nullptr)
      ? tree.d_tree_pos_offset : tree.d_tree_depth;
  const int32_t  abs_pos   = pos0 + __ldg(pos_ptr + node_off);
  const bool     greedy    = !(temperature > 0.0f);
  const double   inv_t     = greedy ? 1.0 : (1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f));

  const float* row_v = target_logits + logit_row * static_cast<size_t>(vocab_size);

  const int32_t chunk4  = (((vocab_size + 3) >> 2) + S - 1) / S;
  const int32_t v_begin = min(vocab_size, (split_id * chunk4) << 2);
  const int32_t v_end   = min(vocab_size, ((split_id + 1) * chunk4) << 2);

  double  best_g  = -DBL_MAX;
  int32_t best_v  = 0x7FFFFFFF;
  float   best_lv = -FLT_MAX;
  double  prune_g = -DBL_MAX;

  if (v_begin < v_end) {
    if (greedy) {
      for (int32_t v = v_begin + tid; v < v_end; v += 256) {
        const float lv = __ldg(row_v + v);
        if (!isfinite(lv)) continue;
        const double g = static_cast<double>(lv);
        if (g > best_g || (g == best_g && v < best_v)) {
          best_g  = g;
          best_v  = v;
          best_lv = lv;
        }
      }
    } else if ((reinterpret_cast<uintptr_t>(row_v) & 15u) == 0u) {
      const int32_t idx4_beg = v_begin >> 2;
      const int32_t idx4_end = v_end >> 2;
      const float4* l4 = reinterpret_cast<const float4*>(row_v);
      int32_t iter = 0;
      for (int32_t base4 = idx4_beg; base4 < idx4_end; base4 += 256, ++iter) {
        const int32_t idx4 = base4 + tid;
        if (idx4 < idx4_end) {
          const float4 f4 = __ldg(l4 + idx4);
          const int32_t v0 = idx4 << 2;
          detail::eval_gumbel_pruned(f4.x, v0 + 0, inv_t, seed, abs_pos, prune_g, best_g, best_v, best_lv);
          detail::eval_gumbel_pruned(f4.y, v0 + 1, inv_t, seed, abs_pos, prune_g, best_g, best_v, best_lv);
          detail::eval_gumbel_pruned(f4.z, v0 + 2, inv_t, seed, abs_pos, prune_g, best_g, best_v, best_lv);
          detail::eval_gumbel_pruned(f4.w, v0 + 3, inv_t, seed, abs_pos, prune_g, best_g, best_v, best_lv);
        }
        if (iter == 0 || iter == 1 || iter == 4 || iter == 12) {
          prune_g = __shfl_sync(0xFFFFFFFFu, detail::warp_max_f64(best_g), 0);
        }
      }
      const int32_t tail_v = (idx4_end << 2) + tid;
      if (tail_v < v_end) {
        detail::eval_gumbel_pruned(__ldg(row_v + tail_v), tail_v, inv_t, seed, abs_pos,
                                   prune_g, best_g, best_v, best_lv);
      }
    } else {
      int32_t iter = 0;
      for (int32_t base = v_begin; base < v_end; base += 256, ++iter) {
        const int32_t v = base + tid;
        if (v < v_end) {
          detail::eval_gumbel_pruned(__ldg(row_v + v), v, inv_t, seed, abs_pos,
                                     prune_g, best_g, best_v, best_lv);
        }
        if (iter == 0 || iter == 1 || iter == 4 || iter == 12) {
          prune_g = __shfl_sync(0xFFFFFFFFu, detail::warp_max_f64(best_g), 0);
        }
      }
    }
  }

  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const double  og  = __shfl_down_sync(0xFFFFFFFFu, best_g,  o);
    const int32_t ov  = __shfl_down_sync(0xFFFFFFFFu, best_v,  o);
    const float   olv = __shfl_down_sync(0xFFFFFFFFu, best_lv, o);
    if (og > best_g || (og == best_g && ov < best_v)) {
      best_g  = og;
      best_v  = ov;
      best_lv = olv;
    }
  }
  if (lane == 0) {
    s_g[wid]  = best_g;
    s_v[wid]  = best_v;
    s_lv[wid] = best_lv;
  }
  __syncthreads();

  if (wid == 0) {
    double  wg  = (lane < 8) ? s_g[lane]  : -DBL_MAX;
    int32_t wv  = (lane < 8) ? s_v[lane]  : 0x7FFFFFFF;
    float   wlv = (lane < 8) ? s_lv[lane] : -FLT_MAX;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const double  og  = __shfl_down_sync(0xFFFFFFFFu, wg,  o);
      const int32_t ov  = __shfl_down_sync(0xFFFFFFFFu, wv,  o);
      const float   olv = __shfl_down_sync(0xFFFFFFFFu, wlv, o);
      if (og > wg || (og == wg && ov < wv)) {
        wg  = og;
        wv  = ov;
        wlv = olv;
      }
    }
    if (lane == 0) {
      CascadeNodePartial p;
      p.best_g   = wg;
      p.best_tok = wv;
      p.best_lv  = wlv;
      d_partials[node_off * S + split_id] = p;
    }
  }
}


// 3d. Multi-CTA Truncated (top_k / min_p / top_p) ZE Tree-32 Stage 1 (32 CTAs in parallel, 0B spills!)
// Eliminates the 1-CTA warp-serial top_p cliff in Gate A2 (T=0.6, top_p=0.95, top_k=40, min_p=0.02)!
// Grid: dim3(B * 32), Block: 256 (1 CTA per tree node -> pairs with stage2(S=1), bit-identical to Tree-16!)
__global__ __launch_bounds__(256, 4)
void k_glimmer_verify_cascade_tree32_ze_topk_stage1(
    GlimmerCascadeTree32View        tree,
    const float*   __restrict__     target_logits,    // [B, logits_seq_stride, V]
    int32_t                         vocab_size,
    float                           temperature,
    int32_t                         top_k,
    float                           top_p,
    const uint64_t* __restrict__    d_req_seeds,
    uint64_t                        req_seed_imm,
    const int32_t* __restrict__     d_pos0,
    int32_t                         pos0_imm,
    CascadeNodePartial* __restrict__ d_partials,      // [B, 32] (S = 1)
    float                           min_p             = 0.0f,
    const float*   __restrict__     d_min_p           = nullptr,
    int32_t                         logits_seq_stride = kTree32Nodes
) {
  __shared__ double   s_f64[8];
  __shared__ uint32_t s_u32[8];
  __shared__ int32_t  s_v[8];
  __shared__ float    s_lv[8];

  const int32_t bn         = static_cast<int32_t>(blockIdx.x);
  const int32_t node_v     = bn & 31;
  const int32_t b          = bn >> 5;
  const int32_t seq_stride = (logits_seq_stride > 0) ? logits_seq_stride : kTree32Nodes;
  const size_t  node_off   = static_cast<size_t>(b) * kTree32Nodes + node_v;

  const int32_t active = (tree.d_active_nodes != nullptr)
      ? min(min(max(__ldg(tree.d_active_nodes + b), 1), kTree32Nodes), seq_stride)
      : min(kTree32Nodes, seq_stride);

  if (node_v >= active) {
    if (threadIdx.x == 0) {
      CascadeNodePartial p;
      p.best_g   = -DBL_MAX;
      p.best_tok = 0x7FFFFFFF;
      p.best_lv  = -FLT_MAX;
      d_partials[node_off] = p;
    }
    return;
  }

  const int tid  = threadIdx.x;
  const int lane = tid & 31;
  const int wid  = tid >> 5;

  const size_t   logit_row = static_cast<size_t>(b) * static_cast<size_t>(seq_stride) + node_v;
  const uint64_t seed      = (d_req_seeds != nullptr) ? __ldg(d_req_seeds + b)
                                                      : (req_seed_imm + static_cast<uint64_t>(b));
  const int32_t  pos0      = (d_pos0      != nullptr) ? __ldg(d_pos0 + b) : pos0_imm;
  const float    eff_mp    = (d_min_p     != nullptr) ? __ldg(d_min_p + b) : min_p;
  const int32_t* pos_ptr   = (tree.d_tree_pos_offset != nullptr)
      ? tree.d_tree_pos_offset : tree.d_tree_depth;
  const int32_t  abs_pos   = pos0 + __ldg(pos_ptr + node_off);
  const bool     greedy    = !(temperature > 0.0f);
  const double   inv_t     = greedy ? 1.0 : (1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f));
  const float*   row_v     = target_logits + logit_row * static_cast<size_t>(vocab_size);

  double  best_g  = -DBL_MAX;
  int32_t best_v  = 0x7FFFFFFF;
  float   best_lv = -FLT_MAX;

  if (greedy) {
    for (int32_t v = tid; v < vocab_size; v += 256) {
      const float lv = __ldg(row_v + v);
      if (!isfinite(lv)) continue;
      const double g = static_cast<double>(lv);
      if (g > best_g || (g == best_g && v < best_v)) {
        best_g  = g;
        best_v  = v;
        best_lv = lv;
      }
    }
  } else {
    uint32_t tau_k = 0u;
    const bool need_trunc = (top_k > 0 && top_k < vocab_size) || (top_p > 0.0f && top_p < 1.0f) || (eff_mp > 0.0f);
    if (need_trunc) {
      tau_k = detail::cta_compute_row_tau_key(row_v, vocab_size, inv_t, top_k, top_p, eff_mp, s_f64, s_u32);
    }

    double prune_g = -DBL_MAX;
    int32_t iter = 0;
    for (int32_t base = 0; base < vocab_size; base += 256, ++iter) {
      const int32_t v = base + tid;
      if (v < vocab_size) {
        const float lv = __ldg(row_v + v);
        if (isfinite(lv) && (tau_k == 0u || detail::float_to_ord_u32(lv) >= tau_k)) {
          detail::eval_gumbel_pruned(lv, v, inv_t, seed, abs_pos, prune_g, best_g, best_v, best_lv);
        }
      }
      if (iter == 0 || iter == 1 || iter == 4 || iter == 12) {
        prune_g = __shfl_sync(0xFFFFFFFFu, detail::warp_max_f64(best_g), 0);
      }
    }
  }

  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const double  og  = __shfl_down_sync(0xFFFFFFFFu, best_g, o);
    const int32_t ov  = __shfl_down_sync(0xFFFFFFFFu, best_v, o);
    const float   olv = __shfl_down_sync(0xFFFFFFFFu, best_lv, o);
    if (og > best_g || (og == best_g && ov < best_v)) {
      best_g  = og;
      best_v  = ov;
      best_lv = olv;
    }
  }
  if (lane == 0) {
    s_f64[wid] = best_g;
    s_v[wid]   = best_v;
    s_lv[wid]  = best_lv;
  }
  __syncthreads();

  if (wid == 0) {
    double  wg  = (lane < 8) ? s_f64[lane] : -DBL_MAX;
    int32_t wv  = (lane < 8) ? s_v[lane]   : 0x7FFFFFFF;
    float   wlv = (lane < 8) ? s_lv[lane]  : -FLT_MAX;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const double  og  = __shfl_down_sync(0xFFFFFFFFu, wg, o);
      const int32_t ov  = __shfl_down_sync(0xFFFFFFFFu, wv, o);
      const float   olv = __shfl_down_sync(0xFFFFFFFFu, wlv, o);
      if (og > wg || (og == wg && ov < wv)) {
        wg  = og;
        wv  = ov;
        wlv = olv;
      }
    }
    if (lane == 0) {
      CascadeNodePartial p;
      p.best_g   = wg;
      p.best_tok = wv;
      p.best_lv  = wlv;
      d_partials[node_off] = p;
    }
  }
}

// Stage 2: Grid = dim3(B), Block = 32 (1 warp reduces all S splits per node + walks Tree-32!).
__global__ __launch_bounds__(32)
void k_glimmer_verify_cascade_tree32_ze_stage2(
    GlimmerCascadeTree32View              tree,
    const CascadeNodePartial* __restrict__ d_partials,  // [B, 32, S]
    int32_t                               splits_per_node,
    int32_t                               logits_seq_stride = kTree32Nodes) {
  const int32_t b          = static_cast<int32_t>(blockIdx.x);
  const int     lane       = threadIdx.x & 31;
  const size_t  off        = static_cast<size_t>(b) * kTree32Nodes;
  const int32_t S          = max(splits_per_node, 1);
  const int32_t seq_stride = (logits_seq_stride > 0) ? logits_seq_stride : kTree32Nodes;
  const int32_t active     = (tree.d_active_nodes != nullptr)
      ? min(min(max(__ldg(tree.d_active_nodes + b), 1), kTree32Nodes), seq_stride)
      : min(kTree32Nodes, seq_stride);

  const bool own = (lane < active);
  int32_t pred = -1;
  if (own) {
    const size_t pbase = (off + lane) * S;
    double  bg = -DBL_MAX;
    int32_t bv = 0x7FFFFFFF;
    for (int32_t s = 0; s < S; ++s) {
      const CascadeNodePartial p = d_partials[pbase + s];
      if (p.best_g > bg || (p.best_g == bg && p.best_tok < bv)) {
        bg = p.best_g;
        bv = p.best_tok;
      }
    }
    if (bv < 0 || bv == 0x7FFFFFFF) bv = 0;
    pred = bv;
  }

  const int32_t tok = own ? __ldg(tree.d_tree_tokens + off + lane) : -1;
  const int32_t par = own ? __ldg(tree.d_tree_parent + off + lane) : -2;

  int32_t my_acc_idx = -1;
  int32_t my_out_tok = 0;
  int32_t acc        = 0;
  int32_t bonus      = 0;
  detail::warp_walk_tree32(active, tok, par, pred, my_acc_idx, my_out_tok, acc, bonus);

  tree.d_out_toks[off + lane]              = my_out_tok;
  tree.d_accepted_tree_indices[off + lane] = my_acc_idx;
  if (lane == 0) {
    if (tree.d_n_accepted) tree.d_n_accepted[b] = acc;
    if (tree.d_bonus_tok)  tree.d_bonus_tok[b]  = bonus;
  }
}

// =============================================================================
// 4. Clean Host Launcher Helpers (100% CUDA Graph Capturable, Zero Host Sync)
// =============================================================================

inline cudaError_t launch_cascade_telemetry_update(
    CascadeLatencyModel* d_lat,
    float obs_draft_ms,
    float obs_ver16_ms,
    float obs_ver32_ms,
    cudaStream_t stream = nullptr) {
  if (!d_lat) return cudaSuccess;
  k_glimmer_cascade_telemetry_update<<<1, 32, 0, stream>>>(
      d_lat, obs_draft_ms, obs_ver16_ms, obs_ver32_ms);
  return cudaGetLastError();
}

inline cudaError_t launch_cascade_record_ts(
    uint64_t* d_ts,
    int32_t idx,
    cudaStream_t stream = nullptr) {
  if (!d_ts) return cudaSuccess;
  k_glimmer_cascade_record_ts<<<1, 32, 0, stream>>>(d_ts, idx);
  return cudaGetLastError();
}

inline cudaError_t launch_cascade_telemetry_update_from_ts(
    CascadeLatencyModel* d_lat,
    const uint64_t* d_ts,
    const int32_t* d_bypass_flag,
    int32_t is_ver32,
    cudaStream_t stream = nullptr) {
  if (!d_lat || !d_ts) return cudaSuccess;
  k_glimmer_cascade_telemetry_update_from_ts<<<1, 32, 0, stream>>>(
      d_lat, d_ts, d_bypass_flag, is_ver32);
  return cudaGetLastError();
}

inline cudaError_t launch_cascade_gate_eval(
    int32_t batch_size,
    const float* d_hop1_top2,
    int32_t input_stride,
    const float* d_hop1_log_z,
    const int32_t* d_sam_match_len,
    int32_t sam_match_len_imm,
    const CascadeLatencyModel* d_live_lat,
    const CascadeGateConfig& cfg,
    int32_t* d_cascade_mode,
    int32_t* d_target_m          = nullptr,
    int32_t* d_do_hop2_draft     = nullptr,
    int32_t* d_do_verify_m32     = nullptr,
    CascadeGateStats* d_stats    = nullptr,
    cudaStream_t stream          = nullptr) {
  if (batch_size <= 0) return cudaSuccess;
  k_glimmer_cascade_gate_eval<<<static_cast<uint32_t>(batch_size), 32, 0, stream>>>(
      d_hop1_top2, input_stride, d_hop1_log_z,
      d_sam_match_len, sam_match_len_imm,
      d_live_lat, cfg,
      d_cascade_mode, d_target_m, d_do_hop2_draft, d_do_verify_m32, d_stats);
  return cudaGetLastError();
}

inline cudaError_t launch_build_cascade_tree32(
    int32_t batch_size,
    const int32_t* d_anchor_tok,
    int32_t anchor_imm,
    const int32_t* d_cascade_mode,
    int32_t cascade_mode_imm,
    const int32_t* d_hop1_cand_ids,
    const float* d_hop1_cand_probs,
    const int32_t* d_hop2_cand_ids,
    const float* d_hop2_cand_probs,
    const float* d_viterbi_B,
    int32_t hop1_k,
    int32_t hop2_k,
    int32_t k_cands,
    int32_t cand_stride,
    int32_t vocab_size,
    CascadeTreeBuildMode build_mode,
    const GlimmerCascadeTree32View& out,
    float branch_thresh          = kCascadeDefaultBranchTh,
    float depth_decay            = kCascadeDefaultDepthDec,
    float viterbi_gamma          = 0.50f,
    float ze_beta                = kCascadeDefaultZeBeta,
    const uint64_t* d_req_seeds  = nullptr,
    uint64_t req_seed_imm        = 0x20260410ULL,
    const int32_t* d_pos0        = nullptr,
    int32_t pos0_imm             = 0,
    const int32_t* d_sam_toks    = nullptr,
    int32_t sam_stride           = 16,
    const int32_t* d_sam_match_len = nullptr,
    int32_t sam_match_len_imm    = 0,
    cudaStream_t stream          = nullptr) {
  if (batch_size <= 0) return cudaSuccess;
  k_glimmer_build_cascade_tree32<<<static_cast<uint32_t>(batch_size), 32, 0, stream>>>(
      d_anchor_tok, anchor_imm, d_cascade_mode, cascade_mode_imm,
      d_hop1_cand_ids, d_hop1_cand_probs,
      d_hop2_cand_ids, d_hop2_cand_probs,
      d_viterbi_B, hop1_k, hop2_k, k_cands, cand_stride, vocab_size,
      static_cast<int32_t>(build_mode), branch_thresh, depth_decay,
      viterbi_gamma, ze_beta,
      d_req_seeds, req_seed_imm, d_pos0, pos0_imm,
      d_sam_toks, sam_stride, d_sam_match_len, sam_match_len_imm, out);
  return cudaGetLastError();
}

inline cudaError_t launch_verify_cascade_tree32_greedy(
    int32_t batch_size,
    const GlimmerCascadeTree32View& tree,
    const int32_t* d_target_argmax,
    cudaStream_t stream = nullptr,
    int32_t logits_seq_stride = kTree32Nodes) {
  if (batch_size <= 0) return cudaSuccess;
  k_glimmer_verify_cascade_tree32_greedy<<<static_cast<uint32_t>(batch_size), 32, 0, stream>>>(
      tree, d_target_argmax, logits_seq_stride);
  return cudaGetLastError();
}

inline cudaError_t launch_verify_cascade_tree32_ze(
    int32_t batch_size,
    const GlimmerCascadeTree32View& tree,
    const float* target_logits,
    int32_t vocab_size,
    float temperature,
    int32_t top_k                = 0,
    float top_p                  = 1.0f,
    const uint64_t* d_req_seeds  = nullptr,
    uint64_t req_seed_imm        = 0x20260410ULL,
    const int32_t* d_pos0        = nullptr,
    int32_t pos0_imm             = 0,
    float min_p                  = 0.0f,
    const float* d_min_p         = nullptr,
    cudaStream_t stream          = nullptr,
    int32_t logits_seq_stride    = kTree32Nodes) {
  if (batch_size <= 0) return cudaSuccess;
  if (tree.d_verify_partials != nullptr && vocab_size >= 4096) {
    const bool truncated = (top_k > 0 && top_k < vocab_size) ||
                           (top_p > 0.0f && top_p < 1.0f) ||
                           (min_p > 0.0f) || (d_min_p != nullptr);
    if (!truncated) {
      const int32_t S = glimmer_hw::glimmer_device_profile().verify_gumbel_splits(
          batch_size, kTree32Nodes, kCascadeVerifySplitMax);
      k_glimmer_verify_cascade_tree32_ze_stage1<<<
          static_cast<uint32_t>(batch_size * kTree32Nodes * S), 256, 0, stream>>>(
          tree, target_logits, vocab_size, temperature,
          d_req_seeds, req_seed_imm, d_pos0, pos0_imm, S, tree.d_verify_partials,
          logits_seq_stride);
      cudaError_t ce = cudaGetLastError();
      if (ce != cudaSuccess) return ce;
      k_glimmer_verify_cascade_tree32_ze_stage2<<<static_cast<uint32_t>(batch_size), 32, 0, stream>>>(
          tree, tree.d_verify_partials, S, logits_seq_stride);
      return cudaGetLastError();
    } else {
      // 32 CTAs in parallel (1 CTA/node, 256 threads/CTA) -> eliminates 1-CTA top_p cliff!
      k_glimmer_verify_cascade_tree32_ze_topk_stage1<<<
          static_cast<uint32_t>(batch_size * kTree32Nodes), 256, 0, stream>>>(
          tree, target_logits, vocab_size, temperature, top_k, top_p,
          d_req_seeds, req_seed_imm, d_pos0, pos0_imm, tree.d_verify_partials,
          min_p, d_min_p, logits_seq_stride);
      cudaError_t ce = cudaGetLastError();
      if (ce != cudaSuccess) return ce;
      k_glimmer_verify_cascade_tree32_ze_stage2<<<static_cast<uint32_t>(batch_size), 32, 0, stream>>>(
          tree, tree.d_verify_partials, 1, logits_seq_stride);
      return cudaGetLastError();
    }
  }
  k_glimmer_verify_cascade_tree32_ze<<<static_cast<uint32_t>(batch_size), 512, 0, stream>>>(
      tree, target_logits, vocab_size, temperature, top_k, top_p,
      d_req_seeds, req_seed_imm, d_pos0, pos0_imm, min_p, d_min_p, logits_seq_stride);
  return cudaGetLastError();
}

}  // namespace glimmer_cascade
