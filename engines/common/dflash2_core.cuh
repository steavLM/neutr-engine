// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// dflash2_core.cuh — Shared DFlash-2 Device & Host Primitives
// =============================================================================
// Extracts the verified shared core between Qwen (`engines/qwen/strata_dflash2.cuh`)
// and Glimmer (`engines/glimmer/dflash2/*.cuh`) while preserving exact per-engine
// semantics, kernel symbols, launch bounds, and zero register spills:
//   - `cand_better(sc_a, id_a, sc_b, id_b)`: strict total-order candidate
//     comparator (valid ID >= 0 beats invalid < 0; higher score wins; equal score
//     tie-breaks toward smaller ID; NaN never beats finite when both IDs >= 0).
//   - `bitonic_pair_step(sa, ia, sb, ib, asc_dir)`, `sanitize_topk_score(tv)`,
//     `finalize_topk_id<CLAMP_SENTINEL>(id)`: shared building blocks used by both
//     the device bitonic sort and pure-host unit simulations.
//   - `warp_allreduce_sum(v)` (CUDA/HIP only): 5-shuffle butterfly reduction.
//   - `prune_rescored_topk_impl<MAX_K, CLAMP_SENTINEL>(...)` (CUDA/HIP only):
//     dedup + MAX_K-element parallel SMEM bitonic sort.
//       * Qwen   : `<kDf2MaxTopK, false>` (writes `s_i[tid]` verbatim)
//       * Glimmer: `<kGlimmerMaxRescoreK, true>` (clamps `0x7FFFFFFF` -> `0`)
//
// Intentionally NOT unified here: `gqa4_attend_subtile8_core`.
//   Qwen's `df2_gqa4_attend_subtile8` reloads 1 Q head `float4` via `__ldg`
//   inside the `#pragma unroll 1` k-loop (4 live regs -> 0 B spills), enforces
//   `MODE == 1` causal upper bounds (`base_pos + k < bound`), skips rescaling
//   via `__any_sync`, and calls `eval_exp_neg`. Glimmer's
//   `glimmer_gqa4_attend_subtile8` passes `float4 q0..q3` by value (16 live
//   regs), uses `#pragma unroll`, omits `MODE == 1` upper-bound checks
//   (strictly non-causal), omits `__any_sync`, and calls `fast_exp_neg`
//   (`__expf` fast path). Forcing a single helper across those axes would risk
//   register spills and SASS/perf changes without local `nvcc` verification.
//
// Zero engine-specific includes; pure host-safe, CUDA-safe, and HIP-safe.
// =============================================================================
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata {
namespace dflash2_core {

static constexpr float   kTopkSentinelScore = -1e30f;
static constexpr int32_t kTopkSentinelId    = 0x7FFFFFFF;

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_DFLASH2_CORE_HD __host__ __device__ __forceinline__
#else
#define STRATA_DFLASH2_CORE_HD inline
#endif

// Valid ID (>= 0) beats invalid (< 0); higher score wins; equal score tie-breaks
// toward smaller ID. When both IDs are non-negative and either score is NaN,
// both `sc_a > sc_b` and `sc_a == sc_b` evaluate false, matching both engines.
STRATA_DFLASH2_CORE_HD bool cand_better(
    float sc_a, int32_t id_a, float sc_b, int32_t id_b) noexcept {
  return (id_a >= 0) && (id_b < 0 || sc_a > sc_b || (sc_a == sc_b && id_a < id_b));
}

STRATA_DFLASH2_CORE_HD float sanitize_topk_score(float tv) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return isfinite(tv) ? tv : kTopkSentinelScore;
#else
  return std::isfinite(tv) ? tv : kTopkSentinelScore;
#endif
}

template <bool CLAMP_SENTINEL>
STRATA_DFLASH2_CORE_HD int32_t finalize_topk_id(int32_t id) noexcept {
  if constexpr (CLAMP_SENTINEL) {
    return (id < kTopkSentinelId) ? id : 0;
  } else {
    return id;
  }
}

// Sentinel-based bitonic compare-swap (score DESC, id ASC). Padded/deduped
// slots carry (kTopkSentinelScore, kTopkSentinelId) so negative IDs are NOT
// treated as sentinels here, preserving exact per-engine kernel semantics.
STRATA_DFLASH2_CORE_HD void bitonic_pair_step(
    float& sa, int32_t& ia, float& sb, int32_t& ib, bool asc_dir) noexcept {
  const bool a_better = (sa > sb) || (sa == sb && ia < ib);
  if (asc_dir ? !a_better : a_better) {
    const float   tv = sa; sa = sb; sb = tv;
    const int32_t ti = ia; ia = ib; ib = ti;
  }
}

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ float warp_allreduce_sum(float v) noexcept {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  return v;
}

// Dedup + MAX_K-element parallel SMEM bitonic sort (launch with MAX_K threads).
// CLAMP_SENTINEL=false keeps raw sentinel IDs (Qwen); true clamps 0x7FFFFFFF -> 0 (Glimmer).
template <int MAX_K, bool CLAMP_SENTINEL>
__device__ __forceinline__ void prune_rescored_topk_impl(
    float* __restrict__ top_vals,
    int32_t* __restrict__ top_ids,
    int32_t n_pos,
    int32_t rescore_k) {
  static_assert(MAX_K >= 2 && (MAX_K & (MAX_K - 1)) == 0,
                "MAX_K must be a power of two >= 2");
  const int p = static_cast<int>(blockIdx.x);
  if (p >= n_pos) return;
  const int tid = threadIdx.x;
  __shared__ float   s_v[MAX_K];
  __shared__ int32_t s_i[MAX_K];
  const size_t base = static_cast<size_t>(p) * rescore_k;
  if (tid < rescore_k) {
    s_v[tid] = sanitize_topk_score(top_vals[base + tid]);
    s_i[tid] = top_ids[base + tid];
  } else {
    s_v[tid] = kTopkSentinelScore;
    s_i[tid] = kTopkSentinelId;
  }
  __syncthreads();
  // Dedup any duplicate IDs before sort
  if (tid < rescore_k) {
    const int32_t my_id = s_i[tid];
    for (int prev = 0; prev < tid; ++prev) {
      if (s_i[prev] == my_id) {
        s_v[tid] = kTopkSentinelScore;
        s_i[tid] = kTopkSentinelId;
        break;
      }
    }
  }
  __syncthreads();
  for (int k_bit = 2; k_bit <= MAX_K; k_bit <<= 1) {
    for (int j_bit = k_bit >> 1; j_bit > 0; j_bit >>= 1) {
      const int ixj = tid ^ j_bit;
      if (ixj > tid) {
        float   sa = s_v[tid], sb = s_v[ixj];
        int32_t ia = s_i[tid], ib = s_i[ixj];
        bitonic_pair_step(sa, ia, sb, ib, (tid & k_bit) == 0);
        s_v[tid] = sa; s_i[tid] = ia;
        s_v[ixj] = sb; s_i[ixj] = ib;
      }
      __syncthreads();
    }
  }
  if (tid < rescore_k) {
    top_vals[base + tid] = s_v[tid];
    top_ids[base + tid]  = finalize_topk_id<CLAMP_SENTINEL>(s_i[tid]);
  }
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

#undef STRATA_DFLASH2_CORE_HD

}  // namespace dflash2_core
}  // namespace strata
