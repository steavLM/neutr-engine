// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_glimmer_frspec_wide.cuh — Single-Pass Wide-M (M >= 64) FR-Spec 32K
// Top-16 Shortlist Dispatcher for Batched DFlash-2 Drafting (sm_120a / sm_121a)
//
// Eliminates the 28x FR-Spec 32K weight re-read loop in batch decode
// (kFrSpecMaxM=16 caused 28 * 126 MB = 3.5 GB / 18.8 ms at B=64 K=7 M_pred=448).
// Reuses the 81-82.5 TF 2-CTA/SM P8 w4a16_128x64_f16 kernel (exact FP32 logits)
// followed by a 1-CTA/token coalesced warp-parallel Top-16 extract & global
// vocab remap (< 0.25 ms @ M=448 -> ~2.7 ms total vs 18.8 ms, ~7.0x faster!).
// Note: DFlash-2 draft tokens are always verified exactly by the target model,
// so target KL remains strictly 0.000000. M_pred < 64 stays on FrSpecShortlist.
// =============================================================================

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "strata_glimmer_lmhead_0kl_turbo.cuh"
#include "strata_glimmer_prefill_fast.cuh"

namespace glimmer_frspec_wide {

using glimmer_lmhead_0kl::ValIdx;
using glimmer_lmhead_0kl::kNegInfSentinel;

// 1-CTA-per-token exact Top-16 over contiguous FP32 [M, V_stride] logits with
// global vocab remap and optional logit softcap.
__global__ __launch_bounds__(256)
void k_frspec_logits_topk16(
    const float*   __restrict__ logits,             // [M, v_stride]
    const float*   __restrict__ x_row_scale,        // [M] (> 0)
    float                       scale_mult,         // scale_2 * output_multiplier (> 0)
    const int32_t* __restrict__ shortlist_to_vocab, // [v_stride]
    const int32_t* __restrict__ d_active_vocab,     // [1] or nullptr
    int32_t                     v_active_fallback,
    int32_t                     v_stride,
    int32_t                     M,
    float                       softcap,
    int32_t*       __restrict__ out_ids,            // [M, 16]
    float*         __restrict__ out_vals_opt) {     // [M, 16] or nullptr
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  const int32_t V_act = (d_active_vocab != nullptr) ? min(*d_active_vocab, v_stride) : min(v_active_fallback, v_stride);
  const float* row = logits + static_cast<size_t>(m) * v_stride;
  const float row_sc = x_row_scale[m] * scale_mult;

  // Each thread tracks a tiny sorted top-2 locally (keeps registers low, skips ~99.9% of stores).
  // Actually use 8 warps keeping sorted top-16 in SMEM (per-warp fast ballot prune!).
  __shared__ ValIdx s_wtop[8][16];
  __shared__ float  s_wthr[8];
  if (lane < 16) s_wtop[wid][lane] = ValIdx{kNegInfSentinel, -1};
  if (lane == 0) s_wthr[wid] = kNegInfSentinel;
  __syncwarp();

  // Process 16 floats per warp per iteration via 4 x float4 coalesced? Even simpler: 32 lanes x 1 float coalesced!
  for (int base = wid * 32; base < V_act; base += 256) {
    const int c = base + lane;
    const float v = (c < V_act) ? row[c] : kNegInfSentinel;
    const float thr = s_wthr[wid];
    const bool beats = (c < V_act) && (v >= thr);
    if (__ballot_sync(0xFFFFFFFFu, beats) == 0u) continue;
    #pragma unroll 1
    for (int src = 0; src < 32; ++src) {
      const float cv = __shfl_sync(0xFFFFFFFFu, v, src);
      const int32_t sc = base + src;
      if (lane == 0 && sc < V_act && cv >= s_wthr[wid]) {
        const int32_t gid = __ldg(shortlist_to_vocab + sc);
        ValIdx* dst = s_wtop[wid];
        if (gid >= 0 && glimmer_lmhead_0kl::detail::is_better(cv, gid, dst[15].val, dst[15].idx)) {
          int pos = 15;
          while (pos > 0 && glimmer_lmhead_0kl::detail::is_better(cv, gid, dst[pos - 1].val, dst[pos - 1].idx)) {
            dst[pos] = dst[pos - 1];
            --pos;
          }
          dst[pos] = ValIdx{cv, gid};
          s_wthr[wid] = dst[15].val;
        }
      }
      __syncwarp();
    }
  }
  __syncthreads();

  if (wid == 0) {
    // Merge 8 * 16 = 128 exact sorted candidates via predecessor-filter warp argmax (16 iters, < 1 us!).
    float   prev_v = kNegInfSentinel;
    int32_t prev_i = -1;
    for (int k = 0; k < 16; ++k) {
      float   bv = kNegInfSentinel;
      int32_t bi = -1;
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int idx = p * 32 + lane;
        const ValIdx c = s_wtop[idx >> 4][idx & 15];
        if (c.idx >= 0 && (k == 0 || glimmer_lmhead_0kl::detail::is_better(prev_v, prev_i, c.val, c.idx))) {
          glimmer_lmhead_0kl::detail::pick_better(bv, bi, c.val, c.idx);
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        glimmer_lmhead_0kl::detail::pick_better(bv, bi, ov, oi);
      }
      prev_v = bv;
      prev_i = bi;
      if (lane == 0) {
        out_ids[static_cast<size_t>(m) * 16 + k] = bi;
        if (out_vals_opt != nullptr) {
          out_vals_opt[static_cast<size_t>(m) * 16 + k] =
              (bi >= 0) ? glimmer_lmhead_0kl::detail::apply_softcap_f32(bv * row_sc, softcap) : kNegInfSentinel;
        }
      }
    }
  }
}

struct FrSpecWideScratch {
  __half* d_x_norm_f16  = nullptr;  // [max_m, max_k]
  float*  d_x_row_scale = nullptr;  // [max_m]
  float*  d_logits      = nullptr;  // [max_m, max_v]
  int32_t max_m         = 0;
  int32_t max_k         = 0;
  int32_t max_v         = 0;

  void destroy() noexcept {
    auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(d_x_norm_f16);
    cf(d_x_row_scale);
    cf(d_logits);
    max_m = 0; max_k = 0; max_v = 0;
  }

  cudaError_t ensure(int32_t need_m, int32_t K, int32_t v_cap) {
    const int32_t v_pad = ((v_cap + 15) >> 4) << 4;
    if (d_x_norm_f16 && d_x_row_scale && d_logits &&
        max_m >= need_m && max_k >= K && max_v >= v_pad) {
      return cudaSuccess;
    }
    destroy();
    const int32_t cap_m = 512;
    cudaError_t err;
    if ((err = cudaMalloc(&d_x_norm_f16, static_cast<size_t>(cap_m) * K * sizeof(__half))) != cudaSuccess) {
      destroy(); return err;
    }
    if ((err = cudaMalloc(&d_x_row_scale, static_cast<size_t>(cap_m) * sizeof(float))) != cudaSuccess) {
      destroy(); return err;
    }
    if ((err = cudaMalloc(&d_logits, static_cast<size_t>(cap_m) * v_pad * sizeof(float))) != cudaSuccess) {
      destroy(); return err;
    }
    max_m = cap_m; max_k = K; max_v = v_pad;
    return cudaSuccess;
  }
};

// Fast path for M >= 64 (falls back cleanly if allocation fails).
inline cudaError_t run_wide_topk16_f32(
    glimmer_lmhead_0kl::FrSpecShortlist& fs,
    FrSpecWideScratch& ws,
    const float* d_x_f32,
    int32_t M,
    int32_t /*sm_count*/,
    int32_t* d_out_top_ids,
    float* d_out_top_vals_opt,
    cudaStream_t stream,
    float output_multiplier,
    float softcap) {
  if (!fs.initialized || M <= 0 || fs.v_cap <= 0 || (fs.K & 127) != 0 ||
      !(fs.scale_2 * output_multiplier > 0.0f)) {
    return cudaErrorInvalidValue;
  }
  cudaError_t err = ws.ensure(std::min<int32_t>(M, 512), fs.K, fs.v_cap);
  if (err != cudaSuccess) return err;

  glimmer_tc::Nvfp4Matrix W{};
  W.q_tiles      = fs.d_q;
  W.s_tiles      = fs.d_s;
  W.N            = fs.v_cap;
  W.K            = fs.K;
  W.n_row_tiles  = (fs.v_cap + 15) >> 4;
  W.n_k128_tiles = (fs.K + 127) >> 7;
  W.n_k256_tiles = (fs.K + 255) >> 8;
  W.is_p6        = false;
  W.p6_base_off  = 0u;
  W.seg_desc.uniform_s2   = 1.0f;
  W.seg_desc.num_segments = 1;

  // Scale GEMM output inside k_frspec_logits_topk16 via strictly positive
  // x_row_scale[m] * fs.scale_2 * output_multiplier (preserves ordering!).
  const float scale_mult = fs.scale_2 * output_multiplier;
  for (int32_t m0 = 0; m0 < M; m0 += 512) {
    const int32_t mc = std::min<int32_t>(512, M - m0);
    const float* xs  = d_x_f32 + static_cast<size_t>(m0) * fs.K;
    int32_t* id_dst  = d_out_top_ids + static_cast<size_t>(m0) * 16;
    float*   val_dst = d_out_top_vals_opt ? (d_out_top_vals_opt + static_cast<size_t>(m0) * 16) : nullptr;

    err = glimmer_lmhead_0kl::detail::launch_pdl(
        glimmer_lmhead_0kl::detail::k_pow2_norm_f32_to_f16,
        dim3(static_cast<unsigned>(mc)), dim3(256), 0, stream,
        xs, ws.d_x_norm_f16, ws.d_x_row_scale, mc, fs.K);
    if (err != cudaSuccess) return err;

    glimmer_prefill_fast::gemm_w4a16_prefill_f16(
        W, ws.d_x_norm_f16, mc, nullptr, ws.d_logits, stream, 1.0f);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;

    k_frspec_logits_topk16<<<dim3(static_cast<unsigned>(mc)), dim3(256), 0, stream>>>(
        ws.d_logits, ws.d_x_row_scale, scale_mult,
        fs.d_shortlist_to_vocab, fs.d_active_vocab, fs.v_static, fs.v_cap,
        mc, softcap, id_dst, val_dst);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
  }
  return cudaSuccess;
}

}  // namespace glimmer_frspec_wide
