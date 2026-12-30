// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_glimmer_selective_kv.cuh — Live GPU Certified Selective Global-KV
//                                   Attention Engine (:8086 Superluminal ONLY)
//
// Strictly isolated under `#if STRATA_ENABLE_SUPERLUMINAL_ENABLED` (0 B VRAM
// and zero codepath impact on :8085 Lossless or when --selective-kv is OFF).
//
// Architecture (Muse Glimmer 1.5: 13 Global NoPE layers, Hq=32, Hkv=2, Hd=128):
//   1. `SelKvBlockSummary` (1,024 B / block / kv_head, dynamically grown per
//      slot on demand): stores exact block mean K, mean V, and outward-rounded
//      FP16 axis-aligned bounding box [min_k, max_k] so every token key satisfies
//      `float(min_k[c]) <= K_{j,c} <= float(max_k[c])` with zero rounding leak.
//   2. `k_glimmer_selkv_update_blocks<IS_NVFP4>` & `k_glimmer_selkv_update_batched`:
//      O(1) per-layer summary maintenance on every Global NoPE KV append (works
//      for both NVFP4_UNIT and BF16_DEBUG global KV, block_size in {16, 64},
//      dynamic d_pos0, and full-slot rebuild after prefix restore).
//   3. `k_glimmer_selkv_select_and_residual`:
//      Selects Top-p cold blocks (by worst-case GQA-16 box support upper bound)
//      plus a deterministic rotating Round-Robin cold block (starvation-free),
//      and accumulates exact shifted Jensen lower bound `res_z_hat`, exact
//      Edmundson-Madansky secant upper bound `res_z_plus`, and residual mean-V
//      accumulation `res_v[128]` (when eta_summary == 1) over all unselected
//      cold blocks.
//   4. `k_glimmer_selkv_attend_and_certify<IS_NVFP4>`:
//      1 CTA per (q_head, m), 128 threads (1 thread per head dim c), 0 B spills.
//      Attends exact blocks (sink + selected top-p + recent tail), evaluates
//      exact `L_g = log(Z^+ / Z_hat)` matching `neutr_selective_kv_cert.h` and
//      `NeuTRGlimmerSelectiveKvCert.lean`, updates live GPU telemetry atomically
//      (`steps_evaluated`, `steps_certified`, `steps_fallback_exact`,
//      `max_observed_kl_bound`), and **fails closed inline** by scanning the
//      remaining unselected cold blocks whenever `!(isfinite(L_g) && L_g <= kl_budget)`!
//      Applies Glimmer's fused sigmoid output gate + optional pre_f16_out.
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../common/neutr_output_cert.hpp"
#include "../common/neutr_selective_kv_cert.h"
#include "../common/strata_arch_macros.h"
#include "../common/strata_env.h"
#include "glimmer_wave8_cabi.h"
#include "strata_glimmer_attn_kv.cuh"

namespace glimmer_selkv {

using glimmer_attn::BF16Block16KV;
using glimmer_attn::GlimmerHybridKVCache;
using glimmer_attn::GlobalKVMode;
using glimmer_attn::NVFP4Block16KV;
using glimmer_attn::kGqaRatio;
using glimmer_attn::kHd;
using glimmer_attn::kHkv;
using glimmer_attn::kHq;
using glimmer_attn::kMaxSlots;
using glimmer_attn::kNumGlobalLayers;
using glimmer_attn::kQDim;

static constexpr int32_t kMaxSelKvM      = 16;     // Linear M=1..16 decode/verify
static constexpr int32_t kMaxTopP        = 256;    // Max cold blocks selected per step
static constexpr int32_t kMaxMaskWords   = 2048;   // 65,536 blocks (4M tok @ B=64, 1M @ B=16)
static constexpr int32_t kMaxMaskBits    = kMaxMaskWords * 32;
static constexpr int32_t kMaxAnytimePull = 16;     // Max anytime cold-block pulls per step

// Opt-in Value-Aware Output-Ball & Anytime Pull runtime config (:8086 ONLY).
// Defaults OFF (0) -> 0-bit diff on :8085 Lossless and default :8086 runs.
struct SelKvOutputCertConfig {
  bool    enabled        = false;  // STRATA_SELKV_OUTPUT_CERT (default 0 = OFF)
  float   output_eps     = 0.05f;  // STRATA_SELKV_OUTPUT_EPS  (default 0.05, clamped (0, 2.0])
  int32_t anytime_pull_k = 4;      // STRATA_SELKV_ANYTIME_PULL_K (default 4, clamped [0, 16])

  static inline SelKvOutputCertConfig from_env() noexcept {
    SelKvOutputCertConfig c{};
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    c.enabled        = strata_env_bool("STRATA_SELKV_OUTPUT_CERT", false);
    c.output_eps     = strata_env_float("STRATA_SELKV_OUTPUT_EPS", 0.05f, 1.0e-6f, 2.0f);
    c.anytime_pull_k = strata_env_int("STRATA_SELKV_ANYTIME_PULL_K", 4, 0, kMaxAnytimePull);
#endif
    return c;
  }
};

// 1,024 B contiguous per-block summary for one KV head (zero alignment padding).
struct alignas(16) SelKvBlockSummary {
  __half mean_k[kHd];  // 256 B: exact block mean K
  __half mean_v[kHd];  // 256 B: exact block mean V
  __half min_k[kHd];   // 256 B: outward downward-rounded coordinate min K
  __half max_k[kHd];   // 256 B: outward upward-rounded coordinate max K
};
static_assert(sizeof(SelKvBlockSummary) == 1024, "SelKvBlockSummary must be 1024 bytes");

// 64 B device telemetry block (atomic GPU updates, zero host sync on hot decode).
struct alignas(64) SelKvDeviceTelemetry {
  uint64_t steps_evaluated;
  uint64_t steps_certified;
  uint64_t steps_fallback_exact;
  uint64_t max_kl_bound_f64_bits;
  uint32_t rr_counter;
  uint32_t pad0;
  uint64_t steps_certified_output;
  uint64_t anytime_blocks_pulled;
  uint64_t pad1;
};
static_assert(sizeof(SelKvDeviceTelemetry) == 64, "SelKvDeviceTelemetry must be 64 bytes");

// Per-(m, q_head) residual certificate & summary accumulator written by Kernel 2.
struct alignas(16) SelKvHeadResidual {
  double  res_m;
  double  res_z_hat;
  double  res_z_plus;
  int32_t n_residual;
  int32_t pad;
  float   res_v[kHd];  // 512 B: residual mean-V accumulation when eta_summary == 1
};
static_assert(sizeof(SelKvHeadResidual) == 544, "SelKvHeadResidual must be 544 bytes");

// Companion per-block anytime candidate entry (32 B, 16-byte aligned).
struct alignas(16) SelKvAnytimeCandidate {
  double  z_lo;         // Shifted box lower bound: |b| * exp(lo_v - res_m)
  double  z_hi;         // Shifted Edmundson-Madansky upper bound U_b
  double  res_z_hat_b;  // Shifted Jensen weight: |b| * exp(z_bar - res_m)
  float   v_radius;     // Exact max_{t in blk} ||v_t - mean_v[blk]||_2
  int32_t blk_id;       // Cold block index
};
static_assert(sizeof(SelKvAnytimeCandidate) == 32, "SelKvAnytimeCandidate must be 32 bytes");

// Companion per-(m, q_head) top-K unselected cold blocks ranked by U_b.
struct alignas(16) SelKvAnytimeCandidates {
  int32_t               count;
  int32_t               pad[3];
  SelKvAnytimeCandidate cands[kMaxAnytimePull];
};
static_assert(sizeof(SelKvAnytimeCandidates) == 16 + 32 * kMaxAnytimePull,
              "SelKvAnytimeCandidates size check");

// Companion per-(m, kvh) sound enclosing value ball over all unselected cold blocks R.
// Every token v_t in every block b in R satisfies ||v_t - v_ref||_2 <= v_ref_radius,
// which remains strictly valid for any remaining subset R' subseteq R after anytime pulls.
struct alignas(16) SelKvResidualValueBall {
  float   v_ref[kHd];    // 512 B: unweighted mean of mean_v[b] over unselected cold blocks R
  float   v_ref_radius;  //   4 B: max_{b in R} (||mean_v[b] - v_ref||_2 + v_radius[b])
  int32_t valid;         //   4 B: 1 if finite & valid, 0 -> fail closed
  int32_t pad[2];        //   8 B
};
static_assert(sizeof(SelKvResidualValueBall) == 528, "SelKvResidualValueBall must be 528 bytes");

namespace detail {

// Branchless / LUT-free FP4 E2M1 nibble -> FP32 (0 B local memory on sm_86..sm_121a).
__device__ __forceinline__ float e2m1_nib_to_f32(uint8_t nib) noexcept {
  const uint32_t mag = static_cast<uint32_t>(nib & 7u);
  const float v = (mag < 4u)
      ? (static_cast<float>(mag) * 0.5f)
      : ((mag == 4u) ? 2.0f : ((mag == 5u) ? 3.0f : ((mag == 6u) ? 4.0f : 6.0f)));
  return (nib & 8u) ? -v : v;
}

template <bool IS_NVFP4>
__device__ __forceinline__ float load_kv_k_f32(
    const uint8_t* g_layer_base, int32_t tok_pos, int32_t kv_head, int32_t c) noexcept {
  const int32_t blk16 = tok_pos >> 4;
  const int32_t sub   = tok_pos & 15;
  if constexpr (IS_NVFP4) {
    const NVFP4Block16KV::HeadTile& tile =
        reinterpret_cast<const NVFP4Block16KV*>(g_layer_base)[blk16].head[kv_head];
    const uint8_t packed = __ldg(&tile.k_q[sub][c >> 1]);
    const uint8_t nib    = (c & 1) ? static_cast<uint8_t>((packed >> 4) & 0xFu)
                                   : static_cast<uint8_t>(packed & 0xFu);
    const float sc       = glimmer_attn::ue4m3_to_f32(__ldg(&tile.k_sc[sub][c >> 4]));
    return e2m1_nib_to_f32(nib) * sc;
  } else {
    const BF16Block16KV::HeadTile& tile =
        reinterpret_cast<const BF16Block16KV*>(g_layer_base)[blk16].head[kv_head];
    return __bfloat162float(__ldg(&tile.k[sub][c]));
  }
}

template <bool IS_NVFP4>
__device__ __forceinline__ float load_kv_v_f32(
    const uint8_t* g_layer_base, int32_t tok_pos, int32_t kv_head, int32_t c) noexcept {
  const int32_t blk16 = tok_pos >> 4;
  const int32_t sub   = tok_pos & 15;
  if constexpr (IS_NVFP4) {
    const NVFP4Block16KV::HeadTile& tile =
        reinterpret_cast<const NVFP4Block16KV*>(g_layer_base)[blk16].head[kv_head];
    const uint8_t packed = __ldg(&tile.v_q[sub][c >> 1]);
    const uint8_t nib    = (c & 1) ? static_cast<uint8_t>((packed >> 4) & 0xFu)
                                   : static_cast<uint8_t>(packed & 0xFu);
    const float sc       = glimmer_attn::ue4m3_to_f32(__ldg(&tile.v_sc[sub][c >> 4]));
    return e2m1_nib_to_f32(nib) * sc;
  } else {
    const BF16Block16KV::HeadTile& tile =
        reinterpret_cast<const BF16Block16KV*>(g_layer_base)[blk16].head[kv_head];
    return __bfloat162float(__ldg(&tile.v[sub][c]));
  }
}

// Portable outward-downward FP16 rounding: guarantees __half2float(out) <= clamped(v).
__device__ __forceinline__ __half f32_to_f16_rd_safe(float v) noexcept {
  if (isnan(v)) return __float2half_rn(v);
  const float c = fminf(fmaxf(v, -65504.0f), 65504.0f);
  __half h = __float2half_rn(c);
  if (__half2float(h) > c) {
    uint16_t bits = __half_as_ushort(h);
    if ((bits & 0x7FFFu) == 0u) {
      bits = 0x8001u;
    } else if ((bits & 0x8000u) == 0u) {
      bits -= 1u;
    } else if (bits < 0xFBFFu) {
      bits += 1u;
    }
    h = __ushort_as_half(bits);
  }
  return h;
}

// Portable outward-upward FP16 rounding: guarantees __half2float(out) >= clamped(v).
__device__ __forceinline__ __half f32_to_f16_ru_safe(float v) noexcept {
  if (isnan(v)) return __float2half_rn(v);
  const float c = fminf(fmaxf(v, -65504.0f), 65504.0f);
  __half h = __float2half_rn(c);
  if (__half2float(h) < c) {
    uint16_t bits = __half_as_ushort(h);
    if ((bits & 0x7FFFu) == 0u) {
      bits = 0x0001u;
    } else if ((bits & 0x8000u) != 0u) {
      bits -= 1u;
    } else if (bits < 0x7BFFu) {
      bits += 1u;
    }
    h = __ushort_as_half(bits);
  }
  return h;
}

__device__ __forceinline__ double secant_exp_shifted_dev(
    double z_bar, double lo, double hi, double shift) noexcept {
  if (!(hi > lo)) {
    return exp(lo - shift);
  }
  const double zc   = (z_bar < lo) ? lo : ((z_bar > hi) ? hi : z_bar);
  const double w_hi = (zc - lo) / (hi - lo);
  const double w_lo = (hi - zc) / (hi - lo);
  return w_lo * exp(lo - shift) + w_hi * exp(hi - shift);
}

__device__ __forceinline__ void atomic_max_nonneg_f64(uint64_t* addr, double val) noexcept {
  if (!(val >= 0.0) || !isfinite(val)) return;
  const unsigned long long nv = static_cast<unsigned long long>(__double_as_longlong(val));
  unsigned long long* uaddr   = reinterpret_cast<unsigned long long*>(addr);
  unsigned long long old      = *uaddr;
  while (nv > old) {
    const unsigned long long prev = atomicCAS(uaddr, old, nv);
    if (prev == old) break;
    old = prev;
  }
}

__device__ __forceinline__ int32_t sink_blocks_for(int32_t block_size) noexcept {
  return (block_size == 64) ? 2 : 4;  // 128 tok @ B=64, 64 tok @ B=16
}

__device__ __forceinline__ int32_t recent_blocks_for(int32_t block_size) noexcept {
  return (block_size == 64) ? 4 : 16;  // 256 recent tokens always exact
}

__device__ __forceinline__ float qnan_f32() noexcept {
#if defined(__CUDA_ARCH__)
  return __int_as_float(0x7FC00000);
#else
  return std::numeric_limits<float>::quiet_NaN();
#endif
}

__device__ __forceinline__ double qnan_f64() noexcept {
#if defined(__CUDA_ARCH__)
  return __longlong_as_double(0x7FF8000000000000LL);
#else
  return std::numeric_limits<double>::quiet_NaN();
#endif
}

}  // namespace detail

// =============================================================================
// Kernel 1a: Update Touched Block Summaries (+ Optional Value Radius) (0 B spills)
// Grid: dim3(n_blks_to_update, 2), Block: 128 (tid = head dim c in 0..127)
// =============================================================================
template <bool IS_NVFP4>
__global__ __launch_bounds__(128, 4)
void k_glimmer_selkv_update_blocks(
    const uint8_t*     __restrict__ g_layer_base,
    SelKvBlockSummary* __restrict__ layer_summaries,  // [2, cap_blks]
    int32_t                         cap_blks,
    int32_t                         block_size,
    const int32_t*     __restrict__ d_pos0,
    int32_t                         pos0_host,
    int32_t                         M,
    int32_t                         total_len_override,
    const int32_t*     __restrict__ d_end_pos,
    float*             __restrict__ layer_v_radius = nullptr) {  // [2, cap_blks] or nullptr
  const int32_t kvh = static_cast<int32_t>(blockIdx.y);
  const int32_t c   = static_cast<int32_t>(threadIdx.x);
  const int32_t p0  = (d_pos0 != nullptr) ? __ldg(d_pos0) : pos0_host;
  const int32_t end_pos =
      (d_end_pos != nullptr)
          ? __ldg(d_end_pos)
          : ((total_len_override > 0) ? total_len_override : (p0 + M));
  if (end_pos <= 0 || block_size <= 0) return;

  const int32_t first_blk = (p0 > 0) ? (p0 / block_size) : 0;
  const int32_t blk       = first_blk + static_cast<int32_t>(blockIdx.x);
  if (blk < 0 || blk >= cap_blks) return;

  const int32_t t0 = blk * block_size;
  if (t0 >= end_pos) return;
  const int32_t t1 = (t0 + block_size < end_pos) ? (t0 + block_size) : end_pos;
  const int32_t cnt = t1 - t0;
  if (cnt <= 0) return;

  float sum_k = 0.0f;
  float sum_v = 0.0f;
  float mn_k  = 3.402823466e+38f;
  float mx_k  = -3.402823466e+38f;
  for (int32_t t = t0; t < t1; ++t) {
    const float kv_k = detail::load_kv_k_f32<IS_NVFP4>(g_layer_base, t, kvh, c);
    const float kv_v = detail::load_kv_v_f32<IS_NVFP4>(g_layer_base, t, kvh, c);
    sum_k += kv_k;
    sum_v += kv_v;
    mn_k   = fminf(mn_k, kv_k);
    mx_k   = fmaxf(mx_k, kv_k);
  }
  const float inv_n = 1.0f / static_cast<float>(cnt);
  const __half mean_v_h = __float2half_rn(sum_v * inv_n);
  SelKvBlockSummary& dst = layer_summaries[static_cast<size_t>(kvh) * cap_blks + blk];
  dst.mean_k[c] = __float2half_rn(sum_k * inv_n);
  dst.mean_v[c] = mean_v_h;
  dst.min_k[c]  = detail::f32_to_f16_rd_safe(mn_k);
  dst.max_k[c]  = detail::f32_to_f16_ru_safe(mx_k);

  if (layer_v_radius != nullptr) {
    __shared__ float s_vred[4];
    const int32_t warp = c >> 5;
    const int32_t lane = c & 31;
    const float mv_stored = __half2float(mean_v_h);
    const float wbad_mv   = glimmer_attn::warp_reduce_sum(isfinite(mv_stored) ? 0.0f : 1.0f);
    if (lane == 0) s_vred[warp] = wbad_mv;
    __syncthreads();
    float max_dist_sq = 0.0f;
    if (c == 0) {
      const float tot_bad_mv = s_vred[0] + s_vred[1] + s_vred[2] + s_vred[3];
      if (!isfinite(tot_bad_mv) || tot_bad_mv > 0.0f) {
        max_dist_sq = detail::qnan_f32();
      }
    }
    __syncthreads();
    for (int32_t t = t0; t < t1; ++t) {
      const float kv_v = detail::load_kv_v_f32<IS_NVFP4>(g_layer_base, t, kvh, c);
      const float diff = kv_v - mv_stored;
      const float wsum = glimmer_attn::warp_reduce_sum(diff * diff);
      if (lane == 0) s_vred[warp] = wsum;
      __syncthreads();
      if (c == 0) {
        const float dsq = s_vred[0] + s_vred[1] + s_vred[2] + s_vred[3];
        if (!isfinite(dsq)) {
          max_dist_sq = detail::qnan_f32();
        } else if (isfinite(max_dist_sq) && dsq > max_dist_sq) {
          max_dist_sq = dsq;
        }
      }
      __syncthreads();
    }
    if (c == 0) {
      // Outward 1+1e-6 factor guards FP32/sqrtf rounding; non-finite stays NaN (never laundered to 0).
      layer_v_radius[static_cast<size_t>(kvh) * cap_blks + blk] =
          isfinite(max_dist_sq)
              ? ((max_dist_sq > 0.0f) ? (sqrtf(max_dist_sq) * (1.0f + 1.0e-6f)) : 0.0f)
              : detail::qnan_f32();
    }
  }
}

// =============================================================================
// Kernel 1b: Batched Multi-Slot Single-Token Block Summary Update (0 B spills)
// Grid: dim3(B, 2), Block: 128 (tid = head dim c in 0..127)
// =============================================================================
template <bool IS_NVFP4>
__global__ __launch_bounds__(128, 4)
void k_glimmer_selkv_update_batched(
    const uint8_t*       __restrict__ global_base_bytes,
    size_t                            global_slot_stride_bytes,
    size_t                            global_layer_bytes,
    int32_t                           g_idx,
    SelKvBlockSummary* const* __restrict__ slot_ptrs,
    const int32_t*       __restrict__ slot_caps,
    int32_t                           max_slots,
    int32_t                           block_size,
    const int32_t*       __restrict__ d_slot_ids,
    const int32_t*       __restrict__ d_pos_ids,
    int32_t                           B,
    float* const*        __restrict__ slot_v_radius_ptrs = nullptr) {
  const int32_t b   = static_cast<int32_t>(blockIdx.x);
  const int32_t kvh = static_cast<int32_t>(blockIdx.y);
  const int32_t c   = static_cast<int32_t>(threadIdx.x);
  if (b >= B || block_size <= 0) return;
  const int32_t sid = __ldg(d_slot_ids + b);
  const int32_t pos = __ldg(d_pos_ids + b);
  if (sid < 0 || sid >= max_slots || pos < 0) return;

  SelKvBlockSummary* slot_base = slot_ptrs[sid];
  const int32_t cap_blks       = slot_caps[sid];
  if (slot_base == nullptr || cap_blks <= 0) return;

  const int32_t blk = pos / block_size;
  if (blk >= cap_blks) return;
  const int32_t t0  = blk * block_size;
  const int32_t t1  = pos + 1;
  const int32_t cnt = t1 - t0;
  if (cnt <= 0) return;

  const uint8_t* g_layer_base =
      global_base_bytes + static_cast<size_t>(sid) * global_slot_stride_bytes +
      static_cast<size_t>(g_idx) * global_layer_bytes;

  float sum_k = 0.0f;
  float sum_v = 0.0f;
  float mn_k  = 3.402823466e+38f;
  float mx_k  = -3.402823466e+38f;
  for (int32_t t = t0; t < t1; ++t) {
    const float kv_k = detail::load_kv_k_f32<IS_NVFP4>(g_layer_base, t, kvh, c);
    const float kv_v = detail::load_kv_v_f32<IS_NVFP4>(g_layer_base, t, kvh, c);
    sum_k += kv_k;
    sum_v += kv_v;
    mn_k   = fminf(mn_k, kv_k);
    mx_k   = fmaxf(mx_k, kv_k);
  }
  const float inv_n = 1.0f / static_cast<float>(cnt);
  const __half mean_v_h = __float2half_rn(sum_v * inv_n);
  const size_t layer_stride = static_cast<size_t>(kHkv) * cap_blks;
  const size_t blk_offset =
      static_cast<size_t>(g_idx) * layer_stride + static_cast<size_t>(kvh) * cap_blks + blk;
  SelKvBlockSummary& dst = slot_base[blk_offset];
  dst.mean_k[c] = __float2half_rn(sum_k * inv_n);
  dst.mean_v[c] = mean_v_h;
  dst.min_k[c]  = detail::f32_to_f16_rd_safe(mn_k);
  dst.max_k[c]  = detail::f32_to_f16_ru_safe(mx_k);

  float* vrad_base = (slot_v_radius_ptrs != nullptr) ? slot_v_radius_ptrs[sid] : nullptr;
  if (vrad_base != nullptr) {
    __shared__ float s_vred[4];
    const int32_t warp = c >> 5;
    const int32_t lane = c & 31;
    const float mv_stored = __half2float(mean_v_h);
    const float wbad_mv   = glimmer_attn::warp_reduce_sum(isfinite(mv_stored) ? 0.0f : 1.0f);
    if (lane == 0) s_vred[warp] = wbad_mv;
    __syncthreads();
    float max_dist_sq = 0.0f;
    if (c == 0) {
      const float tot_bad_mv = s_vred[0] + s_vred[1] + s_vred[2] + s_vred[3];
      if (!isfinite(tot_bad_mv) || tot_bad_mv > 0.0f) {
        max_dist_sq = detail::qnan_f32();
      }
    }
    __syncthreads();
    for (int32_t t = t0; t < t1; ++t) {
      const float kv_v = detail::load_kv_v_f32<IS_NVFP4>(g_layer_base, t, kvh, c);
      const float diff = kv_v - mv_stored;
      const float wsum = glimmer_attn::warp_reduce_sum(diff * diff);
      if (lane == 0) s_vred[warp] = wsum;
      __syncthreads();
      if (c == 0) {
        const float dsq = s_vred[0] + s_vred[1] + s_vred[2] + s_vred[3];
        if (!isfinite(dsq)) {
          max_dist_sq = detail::qnan_f32();
        } else if (isfinite(max_dist_sq) && dsq > max_dist_sq) {
          max_dist_sq = dsq;
        }
      }
      __syncthreads();
    }
    if (c == 0) {
      vrad_base[blk_offset] =
          isfinite(max_dist_sq)
              ? ((max_dist_sq > 0.0f) ? (sqrtf(max_dist_sq) * (1.0f + 1.0e-6f)) : 0.0f)
              : detail::qnan_f32();
    }
  }
}

// =============================================================================
// Kernel 2: Top-p + Starvation-Free RR Selection & Residual Certificate Prep
//           (+ Optional Residual Value-Ball & Top-K Anytime Pull Candidates)
// Grid: dim3(2, M), Block: 128 (tid = head dim c in 0..127, 0 B spills!)
// =============================================================================
__global__ __launch_bounds__(128, 2)
void k_glimmer_selkv_select_and_residual(
    const __nv_bfloat16*     __restrict__ q,                          // [M, 32, 128]
    const SelKvBlockSummary* __restrict__ layer_summaries,            // [2, cap_blks]
    int32_t                               cap_blks,
    int32_t                               block_size,
    int32_t                               top_p_blocks,
    int32_t                               eta_summary,
    float                                 attn_scale,
    const int32_t*           __restrict__ d_pos0,
    int32_t                               pos0_host,
    uint32_t*                __restrict__ d_sel_mask,                 // [M, 2, kMaxMaskWords]
    int32_t*                 __restrict__ d_sel_list,                 // [M, 2, kMaxTopP]
    int32_t*                 __restrict__ d_sel_count,                // [M, 2]
    SelKvHeadResidual*       __restrict__ d_res,                      // [M, 32]
    SelKvDeviceTelemetry*    __restrict__ d_tel,
    const float*             __restrict__ layer_v_radius   = nullptr, // [2, cap_blks] or nullptr
    int32_t                               anytime_pull_cap = 0,       // 0..kMaxAnytimePull
    int32_t                               output_cert_en   = 0,       // 0 = OFF, 1 = ON
    SelKvAnytimeCandidates*  __restrict__ d_anytime        = nullptr, // [M, 32] or nullptr
    SelKvResidualValueBall*  __restrict__ d_res_vball      = nullptr) { // [M, 2] or nullptr
  const int32_t kvh  = static_cast<int32_t>(blockIdx.x);
  const int32_t m    = static_cast<int32_t>(blockIdx.y);
  const int32_t c    = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = c >> 5;
  const int32_t lane = c & 31;

  const int32_t p0       = (d_pos0 != nullptr) ? __ldg(d_pos0) : pos0_host;
  const int32_t seq_len  = p0 + m + 1;
  const int32_t tot_blks = (seq_len + block_size - 1) / block_size;
  const int32_t sink_b   = detail::sink_blocks_for(block_size);
  const int32_t rec_b    = detail::recent_blocks_for(block_size);
  const int32_t cold_s   = sink_b;
  const int32_t cold_e   = tot_blks - rec_b;
  const int32_t n_cold   = cold_e - cold_s;
  const int32_t eff_top  = (top_p_blocks < kMaxTopP) ? top_p_blocks : kMaxTopP;

  const int32_t pair_idx = m * kHkv + kvh;
  SelKvHeadResidual* res_group = d_res + static_cast<size_t>(m) * kHq + kvh * kGqaRatio;

  const bool do_oc =
      (output_cert_en != 0 && layer_v_radius != nullptr && d_res_vball != nullptr);
  const int32_t eff_pull_cap =
      (do_oc && d_anytime != nullptr && anytime_pull_cap > 0)
          ? ((anytime_pull_cap < kMaxAnytimePull) ? anytime_pull_cap : kMaxAnytimePull)
          : 0;

  // Short context, unbacked summary capacity, or bitmask overflow -> sentinel -1 (exact attention)
  if (n_cold <= eff_top || tot_blks > cap_blks || cold_e > kMaxMaskBits || eff_top < 1) {
    if (c == 0) {
      d_sel_count[pair_idx] = -1;
      if (do_oc) {
        d_res_vball[pair_idx].v_ref_radius = 0.0f;
        d_res_vball[pair_idx].valid        = 0;
      }
    }
    if (c < kGqaRatio) {
      res_group[c].res_m      = -1.0e300;
      res_group[c].res_z_hat  = 0.0;
      res_group[c].res_z_plus = 0.0;
      res_group[c].n_residual = 0;
      if (do_oc && d_anytime != nullptr) {
        d_anytime[static_cast<size_t>(m) * kHq + kvh * kGqaRatio + c].count = 0;
      }
    }
    return;
  }

  __shared__ float   s_x[kGqaRatio][kHd];                  // 8,192 B
  __shared__ float   s_top_sc[kMaxTopP];                   // 1,024 B
  __shared__ int32_t s_top_id[kMaxTopP];                   // 1,024 B
  __shared__ double  s_res_m[kGqaRatio];                   //   128 B
  __shared__ double  s_res_zh[kGqaRatio];                  //   128 B
  __shared__ double  s_res_zp[kGqaRatio];                  //   128 B
  __shared__ float   s_red[3][4];                          //    48 B
  __shared__ float   s_w_hat;                              //     4 B
  __shared__ int32_t s_top_n;                              //     4 B
  __shared__ int32_t s_rr_blk;                             //     4 B
  // Anytime candidate top-K buffers in __shared__ (0 B local memory spills!)
  __shared__ int32_t s_ac_n[kGqaRatio];                    //    64 B
  __shared__ int32_t s_ac_id[kGqaRatio][kMaxAnytimePull];  // 1,024 B
  __shared__ float   s_ac_vr[kGqaRatio][kMaxAnytimePull];  // 1,024 B
  __shared__ double  s_ac_zhi[kGqaRatio][kMaxAnytimePull]; // 2,048 B
  __shared__ double  s_ac_zlo[kGqaRatio][kMaxAnytimePull]; // 2,048 B
  __shared__ double  s_ac_zh[kGqaRatio][kMaxAnytimePull];  // 2,048 B

  // Load 16 scaled query rows into SMEM and zero residual V accumulators
  for (int32_t g = 0; g < kGqaRatio; ++g) {
    const int32_t qh = kvh * kGqaRatio + g;
    const __nv_bfloat16 qv = __ldg(q + static_cast<size_t>(m) * kQDim + qh * kHd + c);
    s_x[g][c] = __bfloat162float(qv) * attn_scale;
    if (eta_summary == 1) {
      res_group[g].res_v[c] = 0.0f;
    }
  }
  if (c < kGqaRatio) {
    s_res_m[c]  = -1.0e300;
    s_res_zh[c] = 0.0;
    s_res_zp[c] = 0.0;
    s_ac_n[c]   = 0;
  }
  if (c == 0) {
    s_top_n = 0;
    const uint32_t rr_step = (d_tel != nullptr) ? atomicAdd(&d_tel->rr_counter, 1u) : 0u;
    s_rr_blk = (eff_top >= 2) ? (cold_s + static_cast<int32_t>((rr_step + static_cast<uint32_t>(kvh)) % static_cast<uint32_t>(n_cold))) : -1;
  }

  uint32_t* my_mask = d_sel_mask + static_cast<size_t>(pair_idx) * kMaxMaskWords;
  const int32_t w_lo = cold_s >> 5;
  const int32_t w_hi = (cold_e + 31) >> 5;
  for (int32_t w = w_lo + c; w < w_hi; w += 128) {
    my_mask[w] = 0u;
  }
  __syncthreads();

  const SelKvBlockSummary* kvh_sum = layer_summaries + static_cast<size_t>(kvh) * cap_blks;
  const int32_t top_cap = (s_rr_blk >= 0) ? (eff_top - 1) : eff_top;

  // Pass 1: Score every cold block via GQA-16 worst-case box upper bound u_b(x_g)
  for (int32_t b = cold_s; b < cold_e; ++b) {
    if (b == s_rr_blk) continue;
    const float lo_k = __half2float(__ldg(&kvh_sum[b].min_k[c]));
    const float hi_k = __half2float(__ldg(&kvh_sum[b].max_k[c]));
    float blk_max_hi = -3.402823466e+38f;
    for (int32_t g = 0; g < kGqaRatio; ++g) {
      const float xc = s_x[g][c];
      const float p1 = xc * lo_k;
      const float p2 = xc * hi_k;
      const float hi_part = glimmer_attn::warp_reduce_sum(fmaxf(p1, p2));
      if (lane == 0) s_red[0][warp] = hi_part;
      __syncthreads();
      if (c == 0) {
        const float hi_tot = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3];
        if (hi_tot > blk_max_hi) blk_max_hi = hi_tot;
      }
      __syncthreads();
    }
    if (c == 0 && top_cap > 0) {
      if (s_top_n < top_cap) {
        int32_t pos = s_top_n++;
        while (pos > 0 && blk_max_hi > s_top_sc[pos - 1]) {
          s_top_sc[pos] = s_top_sc[pos - 1];
          s_top_id[pos] = s_top_id[pos - 1];
          --pos;
        }
        s_top_sc[pos] = blk_max_hi;
        s_top_id[pos] = b;
      } else if (blk_max_hi > s_top_sc[top_cap - 1]) {
        int32_t pos = top_cap - 1;
        while (pos > 0 && blk_max_hi > s_top_sc[pos - 1]) {
          s_top_sc[pos] = s_top_sc[pos - 1];
          s_top_id[pos] = s_top_id[pos - 1];
          --pos;
        }
        s_top_sc[pos] = blk_max_hi;
        s_top_id[pos] = b;
      }
    }
    __syncthreads();
  }

  // Publish selection bitmask + compact list
  if (c == 0) {
    int32_t out_n = s_top_n;
    int32_t* my_list = d_sel_list + static_cast<size_t>(pair_idx) * kMaxTopP;
    for (int32_t i = 0; i < s_top_n; ++i) {
      const int32_t bid = s_top_id[i];
      my_list[i] = bid;
      my_mask[bid >> 5] |= (1u << (bid & 31));
    }
    if (s_rr_blk >= 0) {
      my_list[out_n++] = s_rr_blk;
      my_mask[s_rr_blk >> 5] |= (1u << (s_rr_blk & 31));
    }
    d_sel_count[pair_idx] = out_n;
  }
  __syncthreads();

  // Pass 2a: Find max residual upper bound s_res_m[g] over all unselected cold blocks
  //          (+ accumulate unweighted mean of unselected mean_v when output_cert_en != 0)
  float   v_ref_acc    = 0.0f;
  int32_t n_unselected = 0;
  for (int32_t b = cold_s; b < cold_e; ++b) {
    if (((my_mask[b >> 5] >> (b & 31)) & 1u) != 0u) continue;
    if (do_oc) {
      v_ref_acc += __half2float(__ldg(&kvh_sum[b].mean_v[c]));
      ++n_unselected;
    }
    const float lo_k = __half2float(__ldg(&kvh_sum[b].min_k[c]));
    const float hi_k = __half2float(__ldg(&kvh_sum[b].max_k[c]));
    for (int32_t g = 0; g < kGqaRatio; ++g) {
      const float xc = s_x[g][c];
      const float p1 = xc * lo_k;
      const float p2 = xc * hi_k;
      const float hi_part = glimmer_attn::warp_reduce_sum(fmaxf(p1, p2));
      if (lane == 0) s_red[0][warp] = hi_part;
      __syncthreads();
      if (c == 0) {
        const double hi_tot = static_cast<double>(s_red[0][0]) + static_cast<double>(s_red[0][1]) +
                              static_cast<double>(s_red[0][2]) + static_cast<double>(s_red[0][3]);
        if (hi_tot > s_res_m[g]) s_res_m[g] = hi_tot;
      }
      __syncthreads();
    }
  }

  float   v_ref_c       = 0.0f;
  float   max_v_ref_rad = 0.0f;
  int32_t vball_ok      = 0;
  if (do_oc) {
    v_ref_c = (n_unselected > 0) ? (v_ref_acc / static_cast<float>(n_unselected)) : 0.0f;
    const float bad_f = isfinite(v_ref_c) ? 0.0f : 1.0f;
    const float wbad  = glimmer_attn::warp_reduce_sum(bad_f);
    if (lane == 0) s_red[0][warp] = wbad;
    __syncthreads();
    if (c == 0) {
      const float tot_bad = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3];
      vball_ok = (n_unselected > 0 && tot_bad == 0.0f) ? 1 : 0;
    }
    d_res_vball[pair_idx].v_ref[c] = v_ref_c;
    __syncthreads();
  }

  // Pass 2b: Accumulate exact shifted Jensen Z_res_hat, Edmundson-Madansky Z_res_plus,
  //          mean-V, sound cold-value ball radius around v_ref, and top-K anytime candidates
  const double blk_cnt_d = static_cast<double>(block_size);
  for (int32_t b = cold_s; b < cold_e; ++b) {
    if (((my_mask[b >> 5] >> (b & 31)) & 1u) != 0u) continue;
    const float mk_c = __half2float(__ldg(&kvh_sum[b].mean_k[c]));
    const float lo_k = __half2float(__ldg(&kvh_sum[b].min_k[c]));
    const float hi_k = __half2float(__ldg(&kvh_sum[b].max_k[c]));
    const float mv_c = (eta_summary == 1 || do_oc) ? __half2float(__ldg(&kvh_sum[b].mean_v[c])) : 0.0f;

    float blk_v_rad = 0.0f;
    if (do_oc) {
      const float dv  = mv_c - v_ref_c;
      const float wsq = glimmer_attn::warp_reduce_sum(dv * dv);
      if (lane == 0) s_red[0][warp] = wsq;
      __syncthreads();
      if (c == 0) {
        const float dsq = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3];
        blk_v_rad = __ldg(layer_v_radius + static_cast<size_t>(kvh) * cap_blks + b);
        if (!isfinite(dsq) || dsq < 0.0f || !isfinite(blk_v_rad) || blk_v_rad < 0.0f) {
          vball_ok = 0;
        } else {
          const float tot_r = ((dsq > 0.0f) ? (sqrtf(dsq) * (1.0f + 1.0e-6f)) : 0.0f) + blk_v_rad;
          if (!isfinite(tot_r)) {
            vball_ok = 0;
          } else if (tot_r > max_v_ref_rad) {
            max_v_ref_rad = tot_r;
          }
        }
      }
      __syncthreads();
    }

    for (int32_t g = 0; g < kGqaRatio; ++g) {
      const float xc = s_x[g][c];
      const float p1 = xc * lo_k;
      const float p2 = xc * hi_k;
      const float zb_part = glimmer_attn::warp_reduce_sum(xc * mk_c);
      const float lo_part = glimmer_attn::warp_reduce_sum(fminf(p1, p2));
      const float hi_part = glimmer_attn::warp_reduce_sum(fmaxf(p1, p2));
      if (lane == 0) {
        s_red[0][warp] = zb_part;
        s_red[1][warp] = lo_part;
        s_red[2][warp] = hi_part;
      }
      __syncthreads();
      if (c == 0) {
        const double z_bar = static_cast<double>(s_red[0][0]) + static_cast<double>(s_red[0][1]) +
                             static_cast<double>(s_red[0][2]) + static_cast<double>(s_red[0][3]);
        double lo_v = static_cast<double>(s_red[1][0]) + static_cast<double>(s_red[1][1]) +
                      static_cast<double>(s_red[1][2]) + static_cast<double>(s_red[1][3]);
        double hi_v = static_cast<double>(s_red[2][0]) + static_cast<double>(s_red[2][1]) +
                      static_cast<double>(s_red[2][2]) + static_cast<double>(s_red[2][3]);
        if (z_bar < lo_v) lo_v = z_bar;
        if (z_bar > hi_v) hi_v = z_bar;
        const double shift = s_res_m[g];
        const double wp_b  = blk_cnt_d * detail::secant_exp_shifted_dev(z_bar, lo_v, hi_v, shift);
        s_res_zp[g] += wp_b;
        const double wh_b = (eta_summary == 1 || eff_pull_cap > 0)
                                ? (blk_cnt_d * exp(z_bar - shift))
                                : 0.0;
        if (eta_summary == 1) {
          s_res_zh[g] += wh_b;
          s_w_hat = static_cast<float>(wh_b);
        }
        if (eff_pull_cap > 0) {
          const double wlo_b = blk_cnt_d * exp(lo_v - shift);
          int32_t cur_n = s_ac_n[g];
          if (cur_n < eff_pull_cap) {
            int32_t pos = cur_n++;
            while (pos > 0 && wp_b > s_ac_zhi[g][pos - 1]) {
              s_ac_zhi[g][pos] = s_ac_zhi[g][pos - 1];
              s_ac_zlo[g][pos] = s_ac_zlo[g][pos - 1];
              s_ac_zh[g][pos]  = s_ac_zh[g][pos - 1];
              s_ac_vr[g][pos]  = s_ac_vr[g][pos - 1];
              s_ac_id[g][pos]  = s_ac_id[g][pos - 1];
              --pos;
            }
            s_ac_zhi[g][pos] = wp_b;
            s_ac_zlo[g][pos] = wlo_b;
            s_ac_zh[g][pos]  = wh_b;
            s_ac_vr[g][pos]  = blk_v_rad;
            s_ac_id[g][pos]  = b;
            s_ac_n[g]        = cur_n;
          } else if (wp_b > s_ac_zhi[g][eff_pull_cap - 1]) {
            int32_t pos = eff_pull_cap - 1;
            while (pos > 0 && wp_b > s_ac_zhi[g][pos - 1]) {
              s_ac_zhi[g][pos] = s_ac_zhi[g][pos - 1];
              s_ac_zlo[g][pos] = s_ac_zlo[g][pos - 1];
              s_ac_zh[g][pos]  = s_ac_zh[g][pos - 1];
              s_ac_vr[g][pos]  = s_ac_vr[g][pos - 1];
              s_ac_id[g][pos]  = s_ac_id[g][pos - 1];
              --pos;
            }
            s_ac_zhi[g][pos] = wp_b;
            s_ac_zlo[g][pos] = wlo_b;
            s_ac_zh[g][pos]  = wh_b;
            s_ac_vr[g][pos]  = blk_v_rad;
            s_ac_id[g][pos]  = b;
          }
        }
      }
      __syncthreads();
      if (eta_summary == 1) {
        res_group[g].res_v[c] += s_w_hat * mv_c;
      }
      __syncthreads();
    }
  }

  if (c < kGqaRatio) {
    res_group[c].res_m      = s_res_m[c];
    res_group[c].res_z_hat  = s_res_zh[c];
    res_group[c].res_z_plus = s_res_zp[c];
    res_group[c].n_residual = n_cold - d_sel_count[pair_idx];
  }
  if (do_oc) {
    if (c == 0) {
      d_res_vball[pair_idx].v_ref_radius = max_v_ref_rad;
      d_res_vball[pair_idx].valid        = vball_ok;
    }
    if (d_anytime != nullptr && c < kGqaRatio) {
      SelKvAnytimeCandidates& dst_ac =
          d_anytime[static_cast<size_t>(m) * kHq + kvh * kGqaRatio + c];
      const int32_t cnt = (eff_pull_cap > 0) ? s_ac_n[c] : 0;
      dst_ac.count = cnt;
      for (int32_t i = 0; i < cnt; ++i) {
        dst_ac.cands[i].z_lo        = s_ac_zlo[c][i];
        dst_ac.cands[i].z_hi        = s_ac_zhi[c][i];
        dst_ac.cands[i].res_z_hat_b = s_ac_zh[c][i];
        dst_ac.cands[i].v_radius    = s_ac_vr[c][i];
        dst_ac.cands[i].blk_id      = s_ac_id[c][i];
      }
    }
  }
}

// =============================================================================
// Kernel 3: Certified Sparse Global Attention + Value-Aware Output-Ball Cert +
//           Anytime Incremental Cold-Block Pull + Fail-Closed Exact Fallback
// Grid: dim3(32, M), Block: 128 (tid = head dim c in 0..127, 0 B spills!)
// =============================================================================
template <bool IS_NVFP4>
__global__ __launch_bounds__(128, 2)
void k_glimmer_selkv_attend_and_certify(
    const __nv_bfloat16*          __restrict__ q,                           // [M, 32, 128]
    const __nv_bfloat16*          __restrict__ gate,                        // [M, gate_stride]
    int32_t                                    gate_stride,
    __nv_bfloat16*                __restrict__ attn_out,                    // [M, 32, 128]
    __half*                       __restrict__ pre_f16_out,                 // [M, 32, 128] or nullptr
    const uint8_t*                __restrict__ g_layer_base,
    int32_t                                    block_size,
    int32_t                                    eta_summary,
    float                                      kl_budget,
    float                                      attn_scale,
    const int32_t*                __restrict__ d_pos0,
    int32_t                                    pos0_host,
    const uint32_t*               __restrict__ d_sel_mask,                  // [M, 2, kMaxMaskWords]
    const int32_t*                __restrict__ d_sel_list,                  // [M, 2, kMaxTopP]
    const int32_t*                __restrict__ d_sel_count,                 // [M, 2]
    const SelKvHeadResidual*      __restrict__ d_res,                       // [M, 32]
    SelKvDeviceTelemetry*         __restrict__ d_tel,
    const SelKvBlockSummary*      __restrict__ layer_summaries = nullptr,   // [2, cap_blks] or nullptr
    int32_t                                    cap_blks        = 0,
    int32_t                                    output_cert_en  = 0,         // 0 = OFF, 1 = ON
    float                                      output_eps      = 0.05f,
    int32_t                                    anytime_pull_k  = 0,         // 0..kMaxAnytimePull
    const SelKvAnytimeCandidates* __restrict__ d_anytime       = nullptr,   // [M, 32] or nullptr
    const SelKvResidualValueBall* __restrict__ d_res_vball     = nullptr) { // [M, 2] or nullptr
  const int32_t qh   = static_cast<int32_t>(blockIdx.x);
  const int32_t m    = static_cast<int32_t>(blockIdx.y);
  const int32_t kvh  = qh >> 4;
  const int32_t c    = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = c >> 5;
  const int32_t lane = c & 31;

  const int32_t p0       = (d_pos0 != nullptr) ? __ldg(d_pos0) : pos0_host;
  const int32_t seq_len  = p0 + m + 1;
  const int32_t tot_blks = (seq_len + block_size - 1) / block_size;
  const int32_t sink_b   = detail::sink_blocks_for(block_size);
  const int32_t rec_b    = detail::recent_blocks_for(block_size);
  const int32_t cold_s   = sink_b;
  const int32_t cold_e   = tot_blks - rec_b;

  const size_t q_off = static_cast<size_t>(m) * kQDim + qh * kHd + c;
  const float x_c    = __bfloat162float(__ldg(q + q_off)) * attn_scale;

  __shared__ float    s_warp[4];
  __shared__ float    s_score;
  __shared__ int32_t  s_cert_mode;     // 0 = fallback exact, 1 = KL cert, 2 = output-ball cert
  __shared__ float    s_ex_scale;
  __shared__ float    s_res_scale;
  __shared__ float    s_inv_z;
  // Anytime state & O(K log K) fractional-radius scratch in __shared__ (0 B local spills!)
  __shared__ int32_t  s_pulled_blks[kMaxAnytimePull];
  __shared__ int32_t  s_n_pulled;
  __shared__ uint32_t s_pulled_mask;
  __shared__ int32_t  s_rem_n_blocks;
  __shared__ double   s_rem_z_hat;
  __shared__ double   s_rem_z_plus;
  __shared__ double   s_final_kl;
  __shared__ int32_t  s_next_cand_idx;
  __shared__ int32_t  s_next_blk_id;
  __shared__ float    s_next_z_hat_f;
  __shared__ double   s_grp_d[kMaxAnytimePull + 1];
  __shared__ double   s_grp_L[kMaxAnytimePull + 1];
  __shared__ double   s_grp_U[kMaxAnytimePull + 1];
  __shared__ int32_t  s_grp_ord[kMaxAnytimePull + 1];

  float m_ex = -3.402823466e+38f;
  float z_ex = 0.0f;
  float o_ex = 0.0f;

  auto attend_block = [&](int32_t blk_id) {
    const int32_t t0 = blk_id * block_size;
    const int32_t t1 = (t0 + block_size < seq_len) ? (t0 + block_size) : seq_len;
    for (int32_t t = t0; t < t1; ++t) {
      const float k_c  = detail::load_kv_k_f32<IS_NVFP4>(g_layer_base, t, kvh, c);
      const float wsum = glimmer_attn::warp_reduce_sum(x_c * k_c);
      if (lane == 0) s_warp[warp] = wsum;
      __syncthreads();
      if (c == 0) {
        s_score = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
      }
      __syncthreads();
      const float sc    = s_score;
      const float m_new = fmaxf(m_ex, sc);
      const float alpha = (z_ex > 0.0f) ? expf(m_ex - m_new) : 0.0f;
      const float p     = expf(sc - m_new);
      const float v_c   = detail::load_kv_v_f32<IS_NVFP4>(g_layer_base, t, kvh, c);
      z_ex = z_ex * alpha + p;
      o_ex = o_ex * alpha + p * v_c;
      m_ex = m_new;
    }
  };

  const int32_t pair_idx = m * kHkv + kvh;
  const int32_t n_sel    = d_sel_count[pair_idx];
  const SelKvHeadResidual& res = d_res[static_cast<size_t>(m) * kHq + qh];

  float y_val = 0.0f;
  if (n_sel < 0 || res.n_residual <= 0) {
    // Short context (no blocks pruned): exact full-KV attention
    for (int32_t b = 0; b < tot_blks; ++b) {
      attend_block(b);
    }
    y_val = (z_ex > 0.0f) ? (o_ex / z_ex) : 0.0f;
  } else {
    // 1. Attend exact sink blocks [0, sink_b)
    for (int32_t b = 0; b < sink_b && b < tot_blks; ++b) {
      attend_block(b);
    }
    // 2. Attend selected Top-p + RR cold blocks
    const int32_t* my_list = d_sel_list + static_cast<size_t>(pair_idx) * kMaxTopP;
    for (int32_t i = 0; i < n_sel; ++i) {
      attend_block(my_list[i]);
    }
    // 3. Attend exact recent tail blocks [cold_e, tot_blks)
    for (int32_t b = cold_e; b < tot_blks; ++b) {
      attend_block(b);
    }

    float res_v_c = (eta_summary == 1) ? res.res_v[c] : 0.0f;

    // 4. Exact Edmundson-Madansky KL certificate check (matching neutr_selective_kv_cert.h)
    if (c == 0) {
      s_cert_mode    = 0;
      s_n_pulled     = 0;
      s_pulled_mask  = 0u;
      s_rem_n_blocks = res.n_residual;
      s_rem_z_hat    = (eta_summary == 1) ? res.res_z_hat : 0.0;
      s_rem_z_plus   = res.res_z_plus;
      s_final_kl     = 1.0e300;
      s_ex_scale     = 0.0f;
      s_res_scale    = 0.0f;
      s_inv_z        = 0.0f;

      const double m_ex_d = static_cast<double>(m_ex);
      const double m_all  = (m_ex_d > res.res_m) ? m_ex_d : res.res_m;
      const double ex_sc  = exp(m_ex_d - m_all);
      const double rs_sc  = exp(res.res_m - m_all);
      const double z_ex_s = static_cast<double>(z_ex) * ex_sc;
      const double z_hat  = z_ex_s + ((eta_summary == 1) ? (s_rem_z_hat * rs_sc) : 0.0);
      const double z_plus = z_ex_s + s_rem_z_plus * rs_sc;

      if (z_hat > 0.0 && isfinite(z_hat) && isfinite(z_plus) && z_plus >= z_hat * (1.0 - 1.0e-12)) {
        const double ratio = (z_plus > z_hat) ? (z_plus / z_hat) : 1.0;
        const double kl_b  = log(ratio);
        s_final_kl = kl_b;
        if (isfinite(kl_b) && kl_b <= static_cast<double>(kl_budget)) {
          s_cert_mode = 1;
          s_ex_scale  = static_cast<float>(ex_sc);
          s_res_scale = static_cast<float>(rs_sc);
          s_inv_z     = static_cast<float>(1.0 / z_hat);
        }
      }
    }
    __syncthreads();

    // 5. Opt-in Value-Aware Output-Ball Cert + Anytime Incremental Cold-Block Pull
    //    (:8086 ONLY, default OFF -> skipped cleanly when output_cert_en == 0)
    if (s_cert_mode == 0 && output_cert_en != 0 && d_res_vball != nullptr &&
        isfinite(output_eps) && output_eps > 0.0f &&
        isfinite(res.res_m) && isfinite(res.res_z_plus) && res.res_z_plus >= 0.0 &&
        (eta_summary != 1 || (isfinite(res.res_z_hat) && res.res_z_hat >= 0.0)) &&
        isfinite(m_ex) && isfinite(z_ex) && z_ex > 0.0f) {
      // Conservative 65,536-block swamping guard on s_rem_z_plus before any anytime subtraction
      if (c == 0 && s_rem_z_plus > 0.0) {
        s_rem_z_plus *= (1.0 + static_cast<double>(res.n_residual) * 2.220446049250313e-16);
      }
      __syncthreads();

      const bool vball_ok = (d_res_vball[pair_idx].valid != 0);

      auto check_fast_output_radius = [&]() {
        const float c_act_c = (z_ex > 0.0f) ? (o_ex / z_ex) : 0.0f;
        const float v_ref_c = __ldg(&d_res_vball[pair_idx].v_ref[c]);
        const float diff_c  = v_ref_c - c_act_c;
        const float wsq     = glimmer_attn::warp_reduce_sum(diff_c * diff_c);
        if (lane == 0) s_warp[warp] = wsq;
        __syncthreads();
        if (c == 0) {
          const double dsq = static_cast<double>(s_warp[0]) + static_cast<double>(s_warp[1]) +
                             static_cast<double>(s_warp[2]) + static_cast<double>(s_warp[3]);
          const double v_ref_rad = static_cast<double>(d_res_vball[pair_idx].v_ref_radius);
          const double m_ex_d = static_cast<double>(m_ex);
          if (isfinite(m_ex_d) && isfinite(z_ex) && z_ex > 0.0f &&
              isfinite(s_rem_z_plus) && s_rem_z_plus >= 0.0 &&
              isfinite(dsq) && dsq >= 0.0 && isfinite(v_ref_rad) && v_ref_rad >= 0.0) {
            const double m_all   = (m_ex_d > res.res_m) ? m_ex_d : res.res_m;
            const double z_ex_s  = static_cast<double>(z_ex) * exp(m_ex_d - m_all);
            const double z_rem_p = s_rem_z_plus * exp(res.res_m - m_all);
            const double out_rad = neutr_output_cert::eval_value_weighted_output_radius_scalar(
                z_ex_s, z_rem_p, sqrt(dsq), v_ref_rad, 0.0);
            if (isfinite(out_rad) && out_rad <= static_cast<double>(output_eps)) {
              s_cert_mode = 2;
            }
          }
        }
        __syncthreads();
      };

      // 5a. Fast supergroup value-aware output-radius check (0 extra mean_v loads)
      if (vball_ok) {
        check_fast_output_radius();
      }

      // 5b. Anytime incremental cold-block pull: A^{(r+1)} = A^{(r)} U {b*}
      //     (also runs tighter O(K log K) exact fractional-support output-radius check)
      if (s_cert_mode == 0 && anytime_pull_k > 0 && d_anytime != nullptr &&
          layer_summaries != nullptr && cap_blks > 0) {
        const SelKvAnytimeCandidates* cand_ptr = d_anytime + static_cast<size_t>(m) * kHq + qh;
        const int32_t raw_nc  = cand_ptr->count;
        const bool    nc_ok   = (raw_nc >= 0 && raw_nc <= kMaxAnytimePull);
        const int32_t n_cands = nc_ok ? raw_nc : 0;
        const int32_t max_pulls = (anytime_pull_k < n_cands) ? anytime_pull_k : n_cands;

        for (int32_t step = 0; step < max_pulls; ++step) {
          if (s_cert_mode != 0) break;

          const float c_act_c = (z_ex > 0.0f) ? (o_ex / z_ex) : 0.0f;
          bool    cand_all_ok  = nc_ok;
          double  best_slack   = -1.0;
          int32_t n_grp        = 0;
          double  sum_cand_zhi = 0.0;
          double  m_all_pre    = 0.0;
          double  ex_sc_pre    = 0.0;
          double  rs_sc_pre    = 0.0;
          if (c == 0) {
            s_next_cand_idx = -1;
            s_next_blk_id   = -1;
            s_next_z_hat_f  = 0.0f;
            const double m_ex_d = static_cast<double>(m_ex);
            if (!isfinite(m_ex_d) || !isfinite(z_ex) || !(z_ex > 0.0f) ||
                !isfinite(s_rem_z_plus) || s_rem_z_plus < 0.0) {
              cand_all_ok = false;
            } else {
              m_all_pre = (m_ex_d > res.res_m) ? m_ex_d : res.res_m;
              ex_sc_pre = exp(m_ex_d - m_all_pre);
              rs_sc_pre = exp(res.res_m - m_all_pre);
              if (!isfinite(ex_sc_pre) || !isfinite(rs_sc_pre)) {
                cand_all_ok = false;
              }
            }
          }
          __syncthreads();

          // Score each unpulled candidate: b* = argmax U_b * (||mean_v[b] - c_active||_2 + r_b)
          for (int32_t i = 0; i < n_cands; ++i) {
            if (((s_pulled_mask >> static_cast<uint32_t>(i)) & 1u) != 0u) continue;
            const int32_t bid = cand_ptr->cands[i].blk_id;
            if (bid < cold_s || bid >= cold_e || bid >= cap_blks) {
              if (c == 0) cand_all_ok = false;
              continue;
            }

            const float mv_c = __half2float(
                __ldg(&layer_summaries[static_cast<size_t>(kvh) * cap_blks + bid].mean_v[c]));
            const float dv  = mv_c - c_act_c;
            const float wsq = glimmer_attn::warp_reduce_sum(dv * dv);
            if (lane == 0) s_warp[warp] = wsq;
            __syncthreads();
            if (c == 0) {
              const double dsq = static_cast<double>(s_warp[0]) + static_cast<double>(s_warp[1]) +
                                 static_cast<double>(s_warp[2]) + static_cast<double>(s_warp[3]);
              const double vrad  = static_cast<double>(cand_ptr->cands[i].v_radius);
              const double zhi_r = cand_ptr->cands[i].z_hi;
              const double zlo_r = cand_ptr->cands[i].z_lo;
              const double zhb_r = cand_ptr->cands[i].res_z_hat_b;
              const double zhi_s = zhi_r * rs_sc_pre;
              double       zlo_s = zlo_r * rs_sc_pre;
              const bool   bounds_order_ok = (zlo_r <= zhi_r * (1.0 + 1.0e-12));
              if (zlo_s > zhi_s) zlo_s = zhi_s;
              if (cand_all_ok && bounds_order_ok &&
                  isfinite(dsq) && dsq >= 0.0 && isfinite(vrad) && vrad >= 0.0 &&
                  isfinite(zhi_r) && zhi_r >= 0.0 && isfinite(zlo_r) && zlo_r >= 0.0 &&
                  isfinite(zhb_r) && zhb_r >= 0.0 &&
                  isfinite(zhi_s) && zhi_s >= 0.0 && isfinite(zlo_s) && zlo_s >= 0.0) {
                const double d_i   = sqrt(dsq) + vrad;
                const double slack = zhi_s * d_i;
                if (!isfinite(d_i) || !isfinite(slack)) {
                  cand_all_ok = false;
                } else {
                  if (slack > best_slack) {
                    best_slack      = slack;
                    s_next_cand_idx = i;
                    s_next_blk_id   = bid;
                    s_next_z_hat_f  = static_cast<float>(zhb_r);
                  }
                  s_grp_d[n_grp] = d_i;
                  s_grp_L[n_grp] = zlo_s;
                  s_grp_U[n_grp] = zhi_s;
                  ++n_grp;
                  sum_cand_zhi += zhi_r;
                }
              } else {
                cand_all_ok = false;
              }
            }
            __syncthreads();
          }

          // Tighter exact O(K log K) fractional-support check over {unpulled cands} U {bulk}
          if (vball_ok) {
            const float v_ref_c = __ldg(&d_res_vball[pair_idx].v_ref[c]);
            const float diff_c  = v_ref_c - c_act_c;
            const float wsq     = glimmer_attn::warp_reduce_sum(diff_c * diff_c);
            if (lane == 0) s_warp[warp] = wsq;
            __syncthreads();
            if (c == 0) {
              if (!cand_all_ok) {
                // Corrupt/OOB candidate detected -> abort certification & pull loop (fail closed!)
                s_next_cand_idx = -1;
                s_next_blk_id   = -1;
              } else if (n_grp > 0 && isfinite(s_rem_z_plus) && isfinite(sum_cand_zhi) &&
                         isfinite(rs_sc_pre) && isfinite(ex_sc_pre)) {
                const double dsq_ref = static_cast<double>(s_warp[0]) + static_cast<double>(s_warp[1]) +
                                       static_cast<double>(s_warp[2]) + static_cast<double>(s_warp[3]);
                const double v_ref_rad = static_cast<double>(d_res_vball[pair_idx].v_ref_radius);
                if (isfinite(dsq_ref) && dsq_ref >= 0.0 && isfinite(v_ref_rad) && v_ref_rad >= 0.0) {
                  int32_t tot_grp = n_grp;
                  if (s_rem_n_blocks > n_grp) {
                    const double diff_bulk = s_rem_z_plus - sum_cand_zhi * (1.0 - 1.0e-10);
                    if (!isfinite(diff_bulk)) {
                      cand_all_ok = false;
                    } else {
                      const double rem_bulk_raw = (diff_bulk > 0.0) ? diff_bulk : 0.0;
                      const double u_bulk_s     = rem_bulk_raw * rs_sc_pre;
                      if (!isfinite(u_bulk_s)) {
                        cand_all_ok = false;
                      } else if (u_bulk_s > 0.0) {
                        const double d_bulk = sqrt(dsq_ref) + v_ref_rad;
                        if (!isfinite(d_bulk)) {
                          cand_all_ok = false;
                        } else {
                          s_grp_d[tot_grp] = d_bulk;
                          s_grp_L[tot_grp] = 0.0;
                          s_grp_U[tot_grp] = u_bulk_s;
                          ++tot_grp;
                        }
                      }
                    }
                  }
                  if (cand_all_ok) {
                    const double z_ex_s    = static_cast<double>(z_ex) * ex_sc_pre;
                    const double tight_rad = neutr_output_cert::eval_head_output_ball_radius_from_scalars(
                        z_ex_s, 0.0, s_grp_d, s_grp_L, s_grp_U, tot_grp, s_grp_ord);
                    if (isfinite(tight_rad) && tight_rad <= static_cast<double>(output_eps)) {
                      s_cert_mode = 2;
                    }
                  }
                }
              }
            }
            __syncthreads();
          } else {
            if (c == 0 && !cand_all_ok) {
              s_next_cand_idx = -1;
              s_next_blk_id   = -1;
            }
            __syncthreads();
          }

          if (s_cert_mode != 0 || s_next_cand_idx < 0 || s_next_blk_id < 0) break;

          // Pull highest-slack cold block b* into exact active attention
          const int32_t b_pull = s_next_blk_id;
          attend_block(b_pull);

          if (eta_summary == 1) {
            const float mv_pull = __half2float(
                __ldg(&layer_summaries[static_cast<size_t>(kvh) * cap_blks + b_pull].mean_v[c]));
            res_v_c -= s_next_z_hat_f * mv_pull;
          }

          if (c == 0) {
            const int32_t ci = s_next_cand_idx;
            if (s_n_pulled < kMaxAnytimePull) {
              s_pulled_blks[s_n_pulled++] = b_pull;
            }
            s_pulled_mask |= (1u << static_cast<uint32_t>(ci));
            s_rem_n_blocks -= 1;

            if (s_rem_n_blocks <= 0) {
              s_rem_z_hat  = 0.0;
              s_rem_z_plus = 0.0;
            } else {
              const double zh_b = cand_ptr->cands[ci].res_z_hat_b;
              const double zp_b = cand_ptr->cands[ci].z_hi;
              if (eta_summary == 1) {
                if (isfinite(s_rem_z_hat) && isfinite(zh_b) && zh_b >= 0.0) {
                  const double d_zh = s_rem_z_hat - zh_b * (1.0 + 1.0e-12);
                  s_rem_z_hat = isfinite(d_zh) ? ((d_zh > 0.0) ? d_zh : 0.0) : detail::qnan_f64();
                } else {
                  s_rem_z_hat = detail::qnan_f64();
                }
              }
              if (isfinite(s_rem_z_plus) && isfinite(zp_b) && zp_b >= 0.0) {
                const double d_zp = s_rem_z_plus - zp_b * (1.0 - 1.0e-12);
                s_rem_z_plus = isfinite(d_zp) ? ((d_zp > 0.0) ? d_zp : 0.0) : detail::qnan_f64();
              } else {
                s_rem_z_plus = detail::qnan_f64();
              }
              if (isfinite(s_rem_z_plus) && isfinite(s_rem_z_hat) && s_rem_z_plus < s_rem_z_hat) {
                s_rem_z_plus = s_rem_z_hat;
              }
            }

            // Re-evaluate exact KL certificate after pulling b*
            const double m_ex_d = static_cast<double>(m_ex);
            if (isfinite(m_ex_d) && isfinite(z_ex) && z_ex > 0.0f &&
                isfinite(s_rem_z_plus) && (eta_summary != 1 || isfinite(s_rem_z_hat))) {
              const double m_all  = (m_ex_d > res.res_m) ? m_ex_d : res.res_m;
              const double ex_sc  = exp(m_ex_d - m_all);
              const double rs_sc  = exp(res.res_m - m_all);
              const double z_ex_s = static_cast<double>(z_ex) * ex_sc;
              const double z_hat  = z_ex_s + ((eta_summary == 1) ? (s_rem_z_hat * rs_sc) : 0.0);
              const double z_plus = z_ex_s + s_rem_z_plus * rs_sc;

              if (z_hat > 0.0 && isfinite(z_hat) && isfinite(z_plus) &&
                  z_plus >= z_hat * (1.0 - 1.0e-12)) {
                const double ratio = (z_plus > z_hat) ? (z_plus / z_hat) : 1.0;
                const double kl_b  = log(ratio);
                s_final_kl = kl_b;
                if (isfinite(kl_b) && kl_b <= static_cast<double>(kl_budget)) {
                  s_cert_mode = 1;
                  s_ex_scale  = static_cast<float>(ex_sc);
                  s_res_scale = (s_rem_n_blocks > 0 && s_rem_z_hat > 0.0)
                                    ? static_cast<float>(rs_sc)
                                    : 0.0f;
                  s_inv_z     = static_cast<float>(1.0 / z_hat);
                }
              }
            }
          }
          __syncthreads();

          if (s_cert_mode == 0 && vball_ok) {
            check_fast_output_radius();
          }
        }
      }
    }

    // 6. Live GPU Telemetry Update (atomic, zero host sync)
    if (c == 0 && d_tel != nullptr) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&d_tel->steps_evaluated), 1ULL);
      if (s_cert_mode == 1) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_tel->steps_certified), 1ULL);
      } else if (s_cert_mode == 2) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_tel->steps_certified), 1ULL);
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_tel->steps_certified_output), 1ULL);
      } else {
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_tel->steps_fallback_exact), 1ULL);
      }
      if (s_n_pulled > 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_tel->anytime_blocks_pulled),
                  static_cast<unsigned long long>(s_n_pulled));
      }
      if (isfinite(s_final_kl) && s_final_kl >= 0.0) {
        detail::atomic_max_nonneg_f64(&d_tel->max_kl_bound_f64_bits, s_final_kl);
      }
    }

    // 7. Emit Certified Output or Fail Closed to Exact Scan of Remaining Unpulled Blocks
    if (s_cert_mode == 1) {
      // KL-CERTIFIED SPARSE PATH
      if (eta_summary == 1) {
        y_val = (o_ex * s_ex_scale + res_v_c * s_res_scale) * s_inv_z;
      } else {
        y_val = (z_ex > 0.0f) ? (o_ex / z_ex) : 0.0f;
      }
    } else if (s_cert_mode == 2) {
      // VALUE-AWARE OUTPUT-BALL CERTIFIED PATH (exact c_active satisfies ||y - c_active||_2 <= output_eps)
      y_val = (z_ex > 0.0f) ? (o_ex / z_ex) : 0.0f;
    } else {
      // FAIL-CLOSED EXACT FALLBACK: scan only unselected, unpulled cold blocks (zero double-counting!)
      const uint32_t* my_mask = d_sel_mask + static_cast<size_t>(pair_idx) * kMaxMaskWords;
      const int32_t n_pulled  = s_n_pulled;
      for (int32_t b = cold_s; b < cold_e; ++b) {
        if (((my_mask[b >> 5] >> (b & 31)) & 1u) != 0u) continue;
        bool already_pulled = false;
        for (int32_t p = 0; p < n_pulled; ++p) {
          if (s_pulled_blks[p] == b) {
            already_pulled = true;
            break;
          }
        }
        if (!already_pulled) {
          attend_block(b);
        }
      }
      y_val = (z_ex > 0.0f) ? (o_ex / z_ex) : 0.0f;
    }
  }

  // Apply Muse Glimmer 1.5 fused sigmoid output gate + optional FP16 O-proj pre-input
  const __nv_bfloat16 gv = __ldg(gate + static_cast<size_t>(m) * gate_stride + qh * kHd + c);
  const float y_gated    = y_val * glimmer_attn::fast_sigmoid(__bfloat162float(gv));
  const __nv_bfloat16 ob = __float2bfloat16_rn(y_gated);
  attn_out[q_off]        = ob;
  if (pre_f16_out != nullptr) {
    pre_f16_out[q_off] = glimmer_attn::bf16_to_f16_clamped(ob);
  }
}

// =============================================================================
// Runtime Container (:8086 Superluminal ONLY; 0 B VRAM until configured!)
// =============================================================================
struct GlimmerSelectiveKvRuntime {
  bool                                  ready      = false;
  int32_t                               max_slots  = 0;
  int32_t                               device_id  = 0;
  uint64_t                              pool_gen   = 0ULL;
  neutr_selective_kv::SelectiveKvParams cfg{};
  SelKvOutputCertConfig                 out_cert_cfg{};

  // Per-slot dynamically grown summary slabs: [kNumGlobalLayers, kHkv, cap_blks]
  std::vector<SelKvBlockSummary*>       slot_summaries;
  std::vector<float*>                   slot_v_radius;  // Allocated ONLY when out_cert_cfg.enabled
  std::vector<int32_t>                  slot_cap_blks;

  // Device mirror of per-slot pointers/capacities for batched CUDA-Graph updates
  SelKvBlockSummary**                   d_slot_ptrs          = nullptr;
  float**                               d_slot_v_radius_ptrs = nullptr;
  int32_t*                              d_slot_caps          = nullptr;

  // Shared per-step workspace (~560 KiB base; +280 KiB only when STRATA_SELKV_OUTPUT_CERT=1)
  SelKvDeviceTelemetry*                 d_tel       = nullptr;
  SelKvHeadResidual*                    d_res       = nullptr;
  SelKvAnytimeCandidates*               d_anytime   = nullptr;
  SelKvResidualValueBall*               d_res_vball = nullptr;
  uint32_t*                             d_sel_mask  = nullptr;
  int32_t*                              d_sel_list  = nullptr;
  int32_t*                              d_sel_count = nullptr;

  void destroy() noexcept {
    for (auto*& p : slot_summaries) {
      if (p != nullptr) { cudaFree(p); p = nullptr; }
    }
    for (auto*& p : slot_v_radius) {
      if (p != nullptr) { cudaFree(p); p = nullptr; }
    }
    slot_summaries.clear();
    slot_v_radius.clear();
    slot_cap_blks.clear();
    auto cf = [](auto*& p) { if (p != nullptr) { cudaFree(p); p = nullptr; } };
    cf(d_slot_ptrs);
    cf(d_slot_v_radius_ptrs);
    cf(d_slot_caps);
    cf(d_tel);
    cf(d_res);
    cf(d_anytime);
    cf(d_res_vball);
    cf(d_sel_mask);
    cf(d_sel_list);
    cf(d_sel_count);
    out_cert_cfg = SelKvOutputCertConfig{};
    ready        = false;
    max_slots    = 0;
    pool_gen    += 1ULL;
  }

  bool init(int32_t n_slots, const neutr_selective_kv::SelectiveKvParams& params, int32_t dev_id) {
    destroy();
    if (n_slots <= 0 || n_slots > kMaxSlots) return false;
    max_slots    = n_slots;
    device_id    = dev_id;
    cfg          = params;
    out_cert_cfg = SelKvOutputCertConfig::from_env();

    slot_summaries.assign(static_cast<size_t>(max_slots), nullptr);
    slot_v_radius.assign(static_cast<size_t>(max_slots), nullptr);
    slot_cap_blks.assign(static_cast<size_t>(max_slots), 0);

    const size_t mask_bytes  = static_cast<size_t>(kMaxSelKvM) * kHkv * kMaxMaskWords * sizeof(uint32_t);
    const size_t list_bytes  = static_cast<size_t>(kMaxSelKvM) * kHkv * kMaxTopP * sizeof(int32_t);
    const size_t cnt_bytes   = static_cast<size_t>(kMaxSelKvM) * kHkv * sizeof(int32_t);
    const size_t res_bytes   = static_cast<size_t>(kMaxSelKvM) * kHq * sizeof(SelKvHeadResidual);

    if (cudaMalloc(&d_slot_ptrs, static_cast<size_t>(max_slots) * sizeof(SelKvBlockSummary*)) != cudaSuccess ||
        cudaMalloc(&d_slot_caps, static_cast<size_t>(max_slots) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_tel, sizeof(SelKvDeviceTelemetry)) != cudaSuccess ||
        cudaMalloc(&d_res, res_bytes) != cudaSuccess ||
        cudaMalloc(&d_sel_mask, mask_bytes) != cudaSuccess ||
        cudaMalloc(&d_sel_list, list_bytes) != cudaSuccess ||
        cudaMalloc(&d_sel_count, cnt_bytes) != cudaSuccess) {
      destroy();
      return false;
    }
    (void)cudaMemset(d_slot_ptrs, 0, static_cast<size_t>(max_slots) * sizeof(SelKvBlockSummary*));
    (void)cudaMemset(d_slot_caps, 0, static_cast<size_t>(max_slots) * sizeof(int32_t));
    (void)cudaMemset(d_tel, 0, sizeof(SelKvDeviceTelemetry));
    (void)cudaMemset(d_sel_count, 0, cnt_bytes);

    if (out_cert_cfg.enabled) {
      const size_t anytime_bytes = static_cast<size_t>(kMaxSelKvM) * kHq * sizeof(SelKvAnytimeCandidates);
      const size_t vball_bytes   = static_cast<size_t>(kMaxSelKvM) * kHkv * sizeof(SelKvResidualValueBall);
      if (cudaMalloc(&d_slot_v_radius_ptrs, static_cast<size_t>(max_slots) * sizeof(float*)) != cudaSuccess ||
          cudaMalloc(&d_anytime, anytime_bytes) != cudaSuccess ||
          cudaMalloc(&d_res_vball, vball_bytes) != cudaSuccess) {
        destroy();
        return false;
      }
      (void)cudaMemset(d_slot_v_radius_ptrs, 0, static_cast<size_t>(max_slots) * sizeof(float*));
      (void)cudaMemset(d_anytime, 0, anytime_bytes);
      (void)cudaMemset(d_res_vball, 0, vball_bytes);
    }

    ready     = true;
    pool_gen += 1ULL;
    return true;
  }

  bool ensure_slot_capacity(int32_t slot_id, int32_t needed_tokens, cudaStream_t s, bool* grew_out = nullptr) {
    if (grew_out != nullptr) *grew_out = false;
    if (!ready || slot_id < 0 || slot_id >= max_slots) return false;
    if (needed_tokens <= 0) return true;

    const int32_t blk_sz    = (cfg.block_size == 16) ? 16 : 64;
    const int32_t need_blks = (needed_tokens + blk_sz - 1) / blk_sz;
    const int32_t cur_cap   = slot_cap_blks[static_cast<size_t>(slot_id)];
    const bool    vrad_ok   = (!out_cert_cfg.enabled) || (slot_v_radius[static_cast<size_t>(slot_id)] != nullptr);
    if (need_blks <= cur_cap && slot_summaries[static_cast<size_t>(slot_id)] != nullptr && vrad_ok) {
      return true;
    }

    int32_t new_cap = std::max<int32_t>(cur_cap > 0 ? cur_cap * 2 : 64, need_blks);
    new_cap = std::min<int32_t>(new_cap, kMaxMaskBits);
    if (new_cap < need_blks) return false;

    const size_t new_bytes =
        static_cast<size_t>(kNumGlobalLayers) * kHkv * static_cast<size_t>(new_cap) * sizeof(SelKvBlockSummary);
    SelKvBlockSummary* new_buf = nullptr;
    if (cudaMalloc(&new_buf, new_bytes) != cudaSuccess) {
      return false;
    }

    float* new_vrad = nullptr;
    if (out_cert_cfg.enabled) {
      const size_t new_vrad_bytes =
          static_cast<size_t>(kNumGlobalLayers) * kHkv * static_cast<size_t>(new_cap) * sizeof(float);
      if (cudaMalloc(&new_vrad, new_vrad_bytes) != cudaSuccess) {
        cudaFree(new_buf);
        return false;
      }
      (void)cudaMemsetAsync(new_vrad, 0, new_vrad_bytes, s);
    }

    SelKvBlockSummary* old_buf  = slot_summaries[static_cast<size_t>(slot_id)];
    float*             old_vrad = slot_v_radius[static_cast<size_t>(slot_id)];
    if (old_buf != nullptr && cur_cap > 0) {
      const size_t copy_bytes      = static_cast<size_t>(cur_cap) * sizeof(SelKvBlockSummary);
      const size_t copy_vrad_bytes = static_cast<size_t>(cur_cap) * sizeof(float);
      for (int32_t g = 0; g < kNumGlobalLayers; ++g) {
        for (int32_t kvh = 0; kvh < kHkv; ++kvh) {
          const size_t old_off = (static_cast<size_t>(g) * kHkv + kvh) * static_cast<size_t>(cur_cap);
          const size_t new_off = (static_cast<size_t>(g) * kHkv + kvh) * static_cast<size_t>(new_cap);
          (void)cudaMemcpyAsync(
              new_buf + new_off, old_buf + old_off, copy_bytes, cudaMemcpyDeviceToDevice, s);
          if (new_vrad != nullptr && old_vrad != nullptr) {
            (void)cudaMemcpyAsync(
                new_vrad + new_off, old_vrad + old_off, copy_vrad_bytes, cudaMemcpyDeviceToDevice, s);
          }
        }
      }
      (void)cudaStreamSynchronize(s);
      cudaFree(old_buf);
      if (old_vrad != nullptr) cudaFree(old_vrad);
    } else if (old_vrad != nullptr) {
      (void)cudaStreamSynchronize(s);
      cudaFree(old_vrad);
    }

    slot_summaries[static_cast<size_t>(slot_id)] = new_buf;
    slot_v_radius[static_cast<size_t>(slot_id)]  = new_vrad;
    slot_cap_blks[static_cast<size_t>(slot_id)]  = new_cap;
    (void)cudaMemcpyAsync(
        d_slot_ptrs + slot_id, &slot_summaries[static_cast<size_t>(slot_id)],
        sizeof(SelKvBlockSummary*), cudaMemcpyHostToDevice, s);
    (void)cudaMemcpyAsync(
        d_slot_caps + slot_id, &slot_cap_blks[static_cast<size_t>(slot_id)],
        sizeof(int32_t), cudaMemcpyHostToDevice, s);
    if (d_slot_v_radius_ptrs != nullptr) {
      (void)cudaMemcpyAsync(
          d_slot_v_radius_ptrs + slot_id, &slot_v_radius[static_cast<size_t>(slot_id)],
          sizeof(float*), cudaMemcpyHostToDevice, s);
    }
    pool_gen += 1ULL;
    if (grew_out != nullptr) *grew_out = true;
    return true;
  }

  void update_layer(
      const GlimmerHybridKVCache& kv,
      int32_t g_idx,
      int32_t slot_id,
      const int32_t* d_pos0,
      int32_t pos0_host,
      int32_t M,
      cudaStream_t s,
      int32_t total_len_override = 0,
      const int32_t* d_end_pos = nullptr) const {
    if (!ready || M <= 0 || slot_id < 0 || slot_id >= max_slots ||
        g_idx < 0 || g_idx >= kNumGlobalLayers) return;
    SelKvBlockSummary* slot_buf = slot_summaries[static_cast<size_t>(slot_id)];
    const int32_t cap_blks      = slot_cap_blks[static_cast<size_t>(slot_id)];
    if (slot_buf == nullptr || cap_blks <= 0) return;

    const int32_t blk_sz  = (cfg.block_size == 16) ? 16 : 64;
    const int32_t n_touch = (M + blk_sz - 1) / blk_sz + 1;
    const size_t  layer_off = static_cast<size_t>(g_idx) * kHkv * static_cast<size_t>(cap_blks);
    SelKvBlockSummary* layer_sum = slot_buf + layer_off;
    float* slot_vrad  = out_cert_cfg.enabled ? slot_v_radius[static_cast<size_t>(slot_id)] : nullptr;
    float* layer_vrad = (slot_vrad != nullptr) ? (slot_vrad + layer_off) : nullptr;
    const uint8_t* g_base =
        kv.global_base_bytes() + static_cast<size_t>(slot_id) * kv.global_slot_stride_bytes() +
        static_cast<size_t>(g_idx) * kv.global_layer_bytes;
    const dim3 grid(static_cast<unsigned>(n_touch), static_cast<unsigned>(kHkv));
    if (kv.cfg.global_mode == GlobalKVMode::NVFP4_UNIT) {
      k_glimmer_selkv_update_blocks<true><<<grid, 128u, 0, s>>>(
          g_base, layer_sum, cap_blks, blk_sz, d_pos0, pos0_host, M, total_len_override,
          d_end_pos, layer_vrad);
    } else {
      k_glimmer_selkv_update_blocks<false><<<grid, 128u, 0, s>>>(
          g_base, layer_sum, cap_blks, blk_sz, d_pos0, pos0_host, M, total_len_override,
          d_end_pos, layer_vrad);
    }
  }

  void update_all_layers(
      const GlimmerHybridKVCache& kv,
      int32_t slot_id,
      const int32_t* d_pos0,
      int32_t pos0_host,
      int32_t M,
      cudaStream_t s,
      const int32_t* d_end_pos = nullptr) const {
    for (int32_t g = 0; g < kNumGlobalLayers; ++g) {
      update_layer(kv, g, slot_id, d_pos0, pos0_host, M, s, 0, d_end_pos);
    }
  }

  void update_layer_batched(
      const GlimmerHybridKVCache& kv,
      int32_t g_idx,
      const int32_t* d_slot_ids,
      const int32_t* d_pos_ids,
      int32_t B,
      cudaStream_t s) const {
    if (!ready || B <= 0 || g_idx < 0 || g_idx >= kNumGlobalLayers) return;
    const int32_t blk_sz = (cfg.block_size == 16) ? 16 : 64;
    const dim3 grid(static_cast<unsigned>(B), static_cast<unsigned>(kHkv));
    float* const* vrad_ptrs = out_cert_cfg.enabled ? d_slot_v_radius_ptrs : nullptr;
    if (kv.cfg.global_mode == GlobalKVMode::NVFP4_UNIT) {
      k_glimmer_selkv_update_batched<true><<<grid, 128u, 0, s>>>(
          kv.global_base_bytes(), kv.global_slot_stride_bytes(), kv.global_layer_bytes, g_idx,
          d_slot_ptrs, d_slot_caps, max_slots, blk_sz, d_slot_ids, d_pos_ids, B, vrad_ptrs);
    } else {
      k_glimmer_selkv_update_batched<false><<<grid, 128u, 0, s>>>(
          kv.global_base_bytes(), kv.global_slot_stride_bytes(), kv.global_layer_bytes, g_idx,
          d_slot_ptrs, d_slot_caps, max_slots, blk_sz, d_slot_ids, d_pos_ids, B, vrad_ptrs);
    }
  }

  bool rebuild_slot(
      const GlimmerHybridKVCache& kv,
      int32_t slot_id,
      int32_t seq_len,
      cudaStream_t s) {
    if (!ready || slot_id < 0 || slot_id >= max_slots) return false;
    if (seq_len <= 0) return true;
    if (!ensure_slot_capacity(slot_id, seq_len, s)) return false;
    for (int32_t g = 0; g < kNumGlobalLayers; ++g) {
      update_layer(kv, g, slot_id, nullptr, 0, seq_len, s, seq_len);
    }
    return true;
  }

  void launch_global_attn_certified(
      const __nv_bfloat16* q,
      const __nv_bfloat16* gate,
      int32_t gate_stride,
      __nv_bfloat16* attn_out,
      __half* pre_f16_out,
      const GlimmerHybridKVCache& kv,
      int32_t layer_id,
      int32_t slot_id,
      const int32_t* d_pos0,
      int32_t pos0_host,
      int32_t M,
      float attn_scale,
      cudaStream_t s) const {
    if (!ready || M <= 0 || M > kMaxSelKvM || slot_id < 0 || slot_id >= max_slots) return;
    const int32_t g_idx         = kv.map_global_idx(layer_id);
    SelKvBlockSummary* slot_buf = slot_summaries[static_cast<size_t>(slot_id)];
    const int32_t cap_blks      = slot_cap_blks[static_cast<size_t>(slot_id)];
    if (slot_buf == nullptr || cap_blks <= 0) return;

    const int32_t blk_sz    = (cfg.block_size == 16) ? 16 : 64;
    const size_t  layer_off = static_cast<size_t>(g_idx) * kHkv * static_cast<size_t>(cap_blks);
    const SelKvBlockSummary* layer_sum = slot_buf + layer_off;
    const float* slot_vrad  = out_cert_cfg.enabled ? slot_v_radius[static_cast<size_t>(slot_id)] : nullptr;
    const float* layer_vrad = (slot_vrad != nullptr) ? (slot_vrad + layer_off) : nullptr;
    const int32_t oc_en     = (out_cert_cfg.enabled && layer_vrad != nullptr && d_res_vball != nullptr) ? 1 : 0;
    const int32_t pull_k    = (oc_en != 0) ? out_cert_cfg.anytime_pull_k : 0;
    const uint8_t* g_base =
        kv.global_base_bytes() + static_cast<size_t>(slot_id) * kv.global_slot_stride_bytes() +
        static_cast<size_t>(g_idx) * kv.global_layer_bytes;

    k_glimmer_selkv_select_and_residual<<<dim3(static_cast<unsigned>(kHkv), static_cast<unsigned>(M)), 128u, 0, s>>>(
        q, layer_sum, cap_blks, blk_sz, cfg.top_p_blocks, cfg.eta_summary, attn_scale,
        d_pos0, pos0_host, d_sel_mask, d_sel_list, d_sel_count, d_res, d_tel,
        layer_vrad, pull_k, oc_en, d_anytime, d_res_vball);

    const dim3 att_grid(static_cast<unsigned>(kHq), static_cast<unsigned>(M));
    if (kv.cfg.global_mode == GlobalKVMode::NVFP4_UNIT) {
      k_glimmer_selkv_attend_and_certify<true><<<att_grid, 128u, 0, s>>>(
          q, gate, gate_stride, attn_out, pre_f16_out, g_base, blk_sz,
          cfg.eta_summary, cfg.kl_budget, attn_scale, d_pos0, pos0_host,
          d_sel_mask, d_sel_list, d_sel_count, d_res, d_tel,
          layer_sum, cap_blks, oc_en, out_cert_cfg.output_eps, pull_k, d_anytime, d_res_vball);
    } else {
      k_glimmer_selkv_attend_and_certify<false><<<att_grid, 128u, 0, s>>>(
          q, gate, gate_stride, attn_out, pre_f16_out, g_base, blk_sz,
          cfg.eta_summary, cfg.kl_budget, attn_scale, d_pos0, pos0_host,
          d_sel_mask, d_sel_list, d_sel_count, d_res, d_tel,
          layer_sum, cap_blks, oc_en, out_cert_cfg.output_eps, pull_k, d_anytime, d_res_vball);
    }
  }

  void read_telemetry(GlimmerSelectiveKvTelemetry* out) const noexcept {
    if (!out) return;
    if (!ready || d_tel == nullptr) return;
    SelKvDeviceTelemetry host_tel{};
    if (cudaMemcpy(&host_tel, d_tel, sizeof(host_tel), cudaMemcpyDeviceToHost) == cudaSuccess) {
      out->steps_evaluated      = host_tel.steps_evaluated;
      out->steps_certified      = host_tel.steps_certified;
      out->steps_fallback_exact = host_tel.steps_fallback_exact;
      double max_kl = 0.0;
      std::memcpy(&max_kl, &host_tel.max_kl_bound_f64_bits, sizeof(double));
      out->max_observed_kl_bound = std::isfinite(max_kl) ? max_kl : 0.0;
    }
  }

  void read_output_cert_telemetry(
      uint64_t* out_steps_certified_output,
      uint64_t* out_anytime_blocks_pulled) const noexcept {
    if (out_steps_certified_output != nullptr) *out_steps_certified_output = 0ULL;
    if (out_anytime_blocks_pulled != nullptr) *out_anytime_blocks_pulled = 0ULL;
    if (!ready || d_tel == nullptr) return;
    SelKvDeviceTelemetry host_tel{};
    if (cudaMemcpy(&host_tel, d_tel, sizeof(host_tel), cudaMemcpyDeviceToHost) == cudaSuccess) {
      if (out_steps_certified_output != nullptr) {
        *out_steps_certified_output = host_tel.steps_certified_output;
      }
      if (out_anytime_blocks_pulled != nullptr) {
        *out_anytime_blocks_pulled = host_tel.anytime_blocks_pulled;
      }
    }
  }

  size_t physical_bytes() const noexcept {
    if (!ready) return 0ull;
    size_t tot = sizeof(SelKvDeviceTelemetry) +
                 static_cast<size_t>(kMaxSelKvM) * kHq * sizeof(SelKvHeadResidual) +
                 static_cast<size_t>(kMaxSelKvM) * kHkv * kMaxMaskWords * sizeof(uint32_t) +
                 static_cast<size_t>(kMaxSelKvM) * kHkv * kMaxTopP * sizeof(int32_t);
    if (d_anytime != nullptr) {
      tot += static_cast<size_t>(kMaxSelKvM) * kHq * sizeof(SelKvAnytimeCandidates);
    }
    if (d_res_vball != nullptr) {
      tot += static_cast<size_t>(kMaxSelKvM) * kHkv * sizeof(SelKvResidualValueBall);
    }
    for (size_t s = 0; s < slot_cap_blks.size(); ++s) {
      const int32_t cap = slot_cap_blks[s];
      if (cap > 0) {
        tot += static_cast<size_t>(kNumGlobalLayers) * kHkv * static_cast<size_t>(cap) * sizeof(SelKvBlockSummary);
        if (s < slot_v_radius.size() && slot_v_radius[s] != nullptr) {
          tot += static_cast<size_t>(kNumGlobalLayers) * kHkv * static_cast<size_t>(cap) * sizeof(float);
        }
      }
    }
    return tot;
  }
};

}  // namespace glimmer_selkv
