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

#include "../common/neutr_selective_kv_cert.h"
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
  uint32_t pad[7];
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

}  // namespace detail

// =============================================================================
// Kernel 1a: Update Touched Block Summaries for One Global Layer (0 B spills)
// Grid: dim3(n_blks_to_update, 2), Block: 128 (tid = head dim c in 0..127)
// =============================================================================
template <bool IS_NVFP4>
__global__ __launch_bounds__(128, 4)
void k_glimmer_selkv_update_blocks(
    const uint8_t*    __restrict__ g_layer_base,
    SelKvBlockSummary* __restrict__ layer_summaries,  // [2, cap_blks]
    int32_t                        cap_blks,
    int32_t                        block_size,
    const int32_t*    __restrict__ d_pos0,
    int32_t                        pos0_host,
    int32_t                        M,
    int32_t                        total_len_override,
    const int32_t*    __restrict__ d_end_pos) {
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
  SelKvBlockSummary& dst = layer_summaries[static_cast<size_t>(kvh) * cap_blks + blk];
  dst.mean_k[c] = __float2half_rn(sum_k * inv_n);
  dst.mean_v[c] = __float2half_rn(sum_v * inv_n);
  dst.min_k[c]  = detail::f32_to_f16_rd_safe(mn_k);
  dst.max_k[c]  = detail::f32_to_f16_ru_safe(mx_k);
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
    int32_t                           B) {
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
  const size_t layer_stride = static_cast<size_t>(kHkv) * cap_blks;
  SelKvBlockSummary& dst =
      slot_base[static_cast<size_t>(g_idx) * layer_stride + static_cast<size_t>(kvh) * cap_blks + blk];
  dst.mean_k[c] = __float2half_rn(sum_k * inv_n);
  dst.mean_v[c] = __float2half_rn(sum_v * inv_n);
  dst.min_k[c]  = detail::f32_to_f16_rd_safe(mn_k);
  dst.max_k[c]  = detail::f32_to_f16_ru_safe(mx_k);
}

// =============================================================================
// Kernel 2: Top-p + Starvation-Free RR Selection & Residual Certificate Prep
// Grid: dim3(2, M), Block: 128 (tid = head dim c in 0..127, 0 B spills!)
// =============================================================================
__global__ __launch_bounds__(128, 2)
void k_glimmer_selkv_select_and_residual(
    const __nv_bfloat16*     __restrict__ q,                // [M, 32, 128]
    const SelKvBlockSummary* __restrict__ layer_summaries,  // [2, cap_blks]
    int32_t                               cap_blks,
    int32_t                               block_size,
    int32_t                               top_p_blocks,
    int32_t                               eta_summary,
    float                                 attn_scale,
    const int32_t*           __restrict__ d_pos0,
    int32_t                               pos0_host,
    uint32_t*                __restrict__ d_sel_mask,       // [M, 2, kMaxMaskWords]
    int32_t*                 __restrict__ d_sel_list,       // [M, 2, kMaxTopP]
    int32_t*                 __restrict__ d_sel_count,      // [M, 2]
    SelKvHeadResidual*       __restrict__ d_res,            // [M, 32]
    SelKvDeviceTelemetry*    __restrict__ d_tel) {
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

  // Short context, unbacked summary capacity, or bitmask overflow -> sentinel -1 (exact attention)
  if (n_cold <= eff_top || tot_blks > cap_blks || cold_e > kMaxMaskBits || eff_top < 1) {
    if (c == 0) {
      d_sel_count[pair_idx] = -1;
    }
    if (c < kGqaRatio) {
      res_group[c].res_m      = -1.0e300;
      res_group[c].res_z_hat  = 0.0;
      res_group[c].res_z_plus = 0.0;
      res_group[c].n_residual = 0;
    }
    return;
  }

  __shared__ float   s_x[kGqaRatio][kHd];  // 8,192 B
  __shared__ float   s_top_sc[kMaxTopP];   // 1,024 B
  __shared__ int32_t s_top_id[kMaxTopP];   // 1,024 B
  __shared__ double  s_res_m[kGqaRatio];   //   128 B
  __shared__ double  s_res_zh[kGqaRatio];  //   128 B
  __shared__ double  s_res_zp[kGqaRatio];  //   128 B
  __shared__ float   s_red[3][4];          //    48 B
  __shared__ float   s_w_hat;              //     4 B
  __shared__ int32_t s_top_n;              //     4 B
  __shared__ int32_t s_rr_blk;             //     4 B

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
  for (int32_t b = cold_s; b < cold_e; ++b) {
    if (((my_mask[b >> 5] >> (b & 31)) & 1u) != 0u) continue;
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

  // Pass 2b: Accumulate exact shifted Jensen Z_res_hat, Edmundson-Madansky Z_res_plus, and mean-V
  const double blk_cnt_d = static_cast<double>(block_size);
  for (int32_t b = cold_s; b < cold_e; ++b) {
    if (((my_mask[b >> 5] >> (b & 31)) & 1u) != 0u) continue;
    const float mk_c = __half2float(__ldg(&kvh_sum[b].mean_k[c]));
    const float lo_k = __half2float(__ldg(&kvh_sum[b].min_k[c]));
    const float hi_k = __half2float(__ldg(&kvh_sum[b].max_k[c]));
    const float mv_c = (eta_summary == 1) ? __half2float(__ldg(&kvh_sum[b].mean_v[c])) : 0.0f;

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
        s_res_zp[g] += blk_cnt_d * detail::secant_exp_shifted_dev(z_bar, lo_v, hi_v, shift);
        if (eta_summary == 1) {
          const double wh = blk_cnt_d * exp(z_bar - shift);
          s_res_zh[g] += wh;
          s_w_hat = static_cast<float>(wh);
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
}

// =============================================================================
// Kernel 3: Certified Sparse Global Attention + Inline Fail-Closed Exact Fallback
// Grid: dim3(32, M), Block: 128 (tid = head dim c in 0..127, 0 B spills!)
// =============================================================================
template <bool IS_NVFP4>
__global__ __launch_bounds__(128, 2)
void k_glimmer_selkv_attend_and_certify(
    const __nv_bfloat16*     __restrict__ q,             // [M, 32, 128]
    const __nv_bfloat16*     __restrict__ gate,          // [M, gate_stride]
    int32_t                               gate_stride,
    __nv_bfloat16*           __restrict__ attn_out,      // [M, 32, 128]
    __half*                  __restrict__ pre_f16_out,   // [M, 32, 128] or nullptr
    const uint8_t*           __restrict__ g_layer_base,
    int32_t                               block_size,
    int32_t                               eta_summary,
    float                                 kl_budget,
    float                                 attn_scale,
    const int32_t*           __restrict__ d_pos0,
    int32_t                               pos0_host,
    const uint32_t*          __restrict__ d_sel_mask,    // [M, 2, kMaxMaskWords]
    const int32_t*           __restrict__ d_sel_list,    // [M, 2, kMaxTopP]
    const int32_t*           __restrict__ d_sel_count,   // [M, 2]
    const SelKvHeadResidual* __restrict__ d_res,         // [M, 32]
    SelKvDeviceTelemetry*    __restrict__ d_tel) {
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

  __shared__ float   s_warp[4];
  __shared__ float   s_score;
  __shared__ int32_t s_fallback;
  __shared__ float   s_ex_scale;
  __shared__ float   s_res_scale;
  __shared__ float   s_inv_z;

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

    // 4. Exact Edmundson-Madansky KL certificate check (matching neutr_selective_kv_cert.h)
    if (c == 0) {
      const double m_ex_d = static_cast<double>(m_ex);
      const double m_all  = (m_ex_d > res.res_m) ? m_ex_d : res.res_m;
      const double ex_sc  = exp(m_ex_d - m_all);
      const double rs_sc  = exp(res.res_m - m_all);
      const double z_ex_s = static_cast<double>(z_ex) * ex_sc;
      const double z_hat  = z_ex_s + ((eta_summary == 1) ? (res.res_z_hat * rs_sc) : 0.0);
      const double z_plus = z_ex_s + res.res_z_plus * rs_sc;

      bool certified = false;
      double kl_b    = 1.0e300;
      if (z_hat > 0.0 && isfinite(z_hat) && isfinite(z_plus) && z_plus >= z_hat * (1.0 - 1.0e-12)) {
        const double ratio = (z_plus > z_hat) ? (z_plus / z_hat) : 1.0;
        kl_b = log(ratio);
        if (isfinite(kl_b) && kl_b <= static_cast<double>(kl_budget)) {
          certified = true;
        }
      }

      if (d_tel != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_tel->steps_evaluated), 1ULL);
        if (certified) {
          atomicAdd(reinterpret_cast<unsigned long long*>(&d_tel->steps_certified), 1ULL);
        } else {
          atomicAdd(reinterpret_cast<unsigned long long*>(&d_tel->steps_fallback_exact), 1ULL);
        }
        if (isfinite(kl_b) && kl_b >= 0.0) {
          detail::atomic_max_nonneg_f64(&d_tel->max_kl_bound_f64_bits, kl_b);
        }
      }

      s_fallback  = certified ? 0 : 1;
      s_ex_scale  = static_cast<float>(ex_sc);
      s_res_scale = static_cast<float>(rs_sc);
      s_inv_z     = (certified && z_hat > 0.0) ? static_cast<float>(1.0 / z_hat) : 0.0f;
    }
    __syncthreads();

    if (s_fallback == 0) {
      // CERTIFIED SPARSE PATH: skip all unselected cold KV blocks in VRAM!
      if (eta_summary == 1) {
        y_val = (o_ex * s_ex_scale + res.res_v[c] * s_res_scale) * s_inv_z;
      } else {
        y_val = (z_ex > 0.0f) ? (o_ex / z_ex) : 0.0f;
      }
    } else {
      // FAIL-CLOSED EXACT FALLBACK: finish scanning only unselected cold blocks!
      const uint32_t* my_mask = d_sel_mask + static_cast<size_t>(pair_idx) * kMaxMaskWords;
      for (int32_t b = cold_s; b < cold_e; ++b) {
        if (((my_mask[b >> 5] >> (b & 31)) & 1u) == 0u) {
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

  // Per-slot dynamically grown summary slabs: [kNumGlobalLayers, kHkv, cap_blks]
  std::vector<SelKvBlockSummary*>       slot_summaries;
  std::vector<int32_t>                  slot_cap_blks;

  // Device mirror of per-slot pointers/capacities for batched CUDA-Graph updates
  SelKvBlockSummary**                   d_slot_ptrs = nullptr;
  int32_t*                              d_slot_caps = nullptr;

  // Shared per-step workspace (~560 KiB total)
  SelKvDeviceTelemetry*                 d_tel       = nullptr;
  SelKvHeadResidual*                    d_res       = nullptr;
  uint32_t*                             d_sel_mask  = nullptr;
  int32_t*                              d_sel_list  = nullptr;
  int32_t*                              d_sel_count = nullptr;

  void destroy() noexcept {
    for (auto*& p : slot_summaries) {
      if (p != nullptr) { cudaFree(p); p = nullptr; }
    }
    slot_summaries.clear();
    slot_cap_blks.clear();
    auto cf = [](auto*& p) { if (p != nullptr) { cudaFree(p); p = nullptr; } };
    cf(d_slot_ptrs);
    cf(d_slot_caps);
    cf(d_tel);
    cf(d_res);
    cf(d_sel_mask);
    cf(d_sel_list);
    cf(d_sel_count);
    ready     = false;
    max_slots = 0;
    pool_gen += 1ULL;
  }

  bool init(int32_t n_slots, const neutr_selective_kv::SelectiveKvParams& params, int32_t dev_id) {
    destroy();
    if (n_slots <= 0 || n_slots > kMaxSlots) return false;
    max_slots = n_slots;
    device_id = dev_id;
    cfg       = params;

    slot_summaries.assign(static_cast<size_t>(max_slots), nullptr);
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
    if (need_blks <= cur_cap && slot_summaries[static_cast<size_t>(slot_id)] != nullptr) {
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
    SelKvBlockSummary* old_buf = slot_summaries[static_cast<size_t>(slot_id)];
    if (old_buf != nullptr && cur_cap > 0) {
      const size_t copy_bytes = static_cast<size_t>(cur_cap) * sizeof(SelKvBlockSummary);
      for (int32_t g = 0; g < kNumGlobalLayers; ++g) {
        for (int32_t kvh = 0; kvh < kHkv; ++kvh) {
          const size_t old_off = (static_cast<size_t>(g) * kHkv + kvh) * static_cast<size_t>(cur_cap);
          const size_t new_off = (static_cast<size_t>(g) * kHkv + kvh) * static_cast<size_t>(new_cap);
          (void)cudaMemcpyAsync(
              new_buf + new_off, old_buf + old_off, copy_bytes, cudaMemcpyDeviceToDevice, s);
        }
      }
      (void)cudaStreamSynchronize(s);
      cudaFree(old_buf);
    }

    slot_summaries[static_cast<size_t>(slot_id)] = new_buf;
    slot_cap_blks[static_cast<size_t>(slot_id)]  = new_cap;
    (void)cudaMemcpyAsync(
        d_slot_ptrs + slot_id, &new_buf, sizeof(SelKvBlockSummary*), cudaMemcpyHostToDevice, s);
    (void)cudaMemcpyAsync(
        d_slot_caps + slot_id, &new_cap, sizeof(int32_t), cudaMemcpyHostToDevice, s);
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
    SelKvBlockSummary* layer_sum =
        slot_buf + static_cast<size_t>(g_idx) * kHkv * static_cast<size_t>(cap_blks);
    const uint8_t* g_base =
        kv.global_base_bytes() + static_cast<size_t>(slot_id) * kv.global_slot_stride_bytes() +
        static_cast<size_t>(g_idx) * kv.global_layer_bytes;
    const dim3 grid(static_cast<unsigned>(n_touch), static_cast<unsigned>(kHkv));
    if (kv.cfg.global_mode == GlobalKVMode::NVFP4_UNIT) {
      k_glimmer_selkv_update_blocks<true><<<grid, 128u, 0, s>>>(
          g_base, layer_sum, cap_blks, blk_sz, d_pos0, pos0_host, M, total_len_override, d_end_pos);
    } else {
      k_glimmer_selkv_update_blocks<false><<<grid, 128u, 0, s>>>(
          g_base, layer_sum, cap_blks, blk_sz, d_pos0, pos0_host, M, total_len_override, d_end_pos);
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
    if (kv.cfg.global_mode == GlobalKVMode::NVFP4_UNIT) {
      k_glimmer_selkv_update_batched<true><<<grid, 128u, 0, s>>>(
          kv.global_base_bytes(), kv.global_slot_stride_bytes(), kv.global_layer_bytes, g_idx,
          d_slot_ptrs, d_slot_caps, max_slots, blk_sz, d_slot_ids, d_pos_ids, B);
    } else {
      k_glimmer_selkv_update_batched<false><<<grid, 128u, 0, s>>>(
          kv.global_base_bytes(), kv.global_slot_stride_bytes(), kv.global_layer_bytes, g_idx,
          d_slot_ptrs, d_slot_caps, max_slots, blk_sz, d_slot_ids, d_pos_ids, B);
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

    const int32_t blk_sz = (cfg.block_size == 16) ? 16 : 64;
    const SelKvBlockSummary* layer_sum =
        slot_buf + static_cast<size_t>(g_idx) * kHkv * static_cast<size_t>(cap_blks);
    const uint8_t* g_base =
        kv.global_base_bytes() + static_cast<size_t>(slot_id) * kv.global_slot_stride_bytes() +
        static_cast<size_t>(g_idx) * kv.global_layer_bytes;

    k_glimmer_selkv_select_and_residual<<<dim3(static_cast<unsigned>(kHkv), static_cast<unsigned>(M)), 128u, 0, s>>>(
        q, layer_sum, cap_blks, blk_sz, cfg.top_p_blocks, cfg.eta_summary, attn_scale,
        d_pos0, pos0_host, d_sel_mask, d_sel_list, d_sel_count, d_res, d_tel);

    const dim3 att_grid(static_cast<unsigned>(kHq), static_cast<unsigned>(M));
    if (kv.cfg.global_mode == GlobalKVMode::NVFP4_UNIT) {
      k_glimmer_selkv_attend_and_certify<true><<<att_grid, 128u, 0, s>>>(
          q, gate, gate_stride, attn_out, pre_f16_out, g_base, blk_sz,
          cfg.eta_summary, cfg.kl_budget, attn_scale, d_pos0, pos0_host,
          d_sel_mask, d_sel_list, d_sel_count, d_res, d_tel);
    } else {
      k_glimmer_selkv_attend_and_certify<false><<<att_grid, 128u, 0, s>>>(
          q, gate, gate_stride, attn_out, pre_f16_out, g_base, blk_sz,
          cfg.eta_summary, cfg.kl_budget, attn_scale, d_pos0, pos0_host,
          d_sel_mask, d_sel_list, d_sel_count, d_res, d_tel);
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

  size_t physical_bytes() const noexcept {
    if (!ready) return 0ull;
    size_t tot = sizeof(SelKvDeviceTelemetry) +
                 static_cast<size_t>(kMaxSelKvM) * kHq * sizeof(SelKvHeadResidual) +
                 static_cast<size_t>(kMaxSelKvM) * kHkv * kMaxMaskWords * sizeof(uint32_t) +
                 static_cast<size_t>(kMaxSelKvM) * kHkv * kMaxTopP * sizeof(int32_t);
    for (int32_t cap : slot_cap_blks) {
      if (cap > 0) {
        tot += static_cast<size_t>(kNumGlobalLayers) * kHkv * static_cast<size_t>(cap) * sizeof(SelKvBlockSummary);
      }
    }
    return tot;
  }
};

}  // namespace glimmer_selkv
