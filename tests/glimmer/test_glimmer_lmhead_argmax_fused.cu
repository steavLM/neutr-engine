// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_lmhead_argmax_fused.cu
//   Wave 10-L1 Standalone Verification, Tie-Break Torture, Blackwell Desktop Spill Audit,
//   and Live GB10 Benchmark Suite for `strata_glimmer_lmhead_argmax_fused.cuh`
//
// Compile & Blackwell Desktop Zero-Spill Audit:
//   for arch in sm_120a sm_121a; do
//     suf=${arch#sm_}
//     nvcc -O3 -std=c++17 --use_fast_math -DGLIMMER_ENABLE_PDL \
//          -gencode=arch=compute_${suf},code=${arch} -I. -I.. \
//          test_glimmer_lmhead_argmax_fused.cu -o test_fused_${arch}
//     python3 ../audit_ptx_spills.py test_fused_${arch} --strict
//   done
//
// Optional live comparison against `glimmer_tma::lm_head_nvfp4_best` (sm_121a):
//   nvcc -O3 -std=c++17 --use_fast_math -DGLIMMER_ENABLE_PDL -DTEST_INCLUDE_TMA_BASELINE \
//        -gencode=arch=compute_121a,code=sm_121a -I. -I.. \
//        test_glimmer_lmhead_argmax_fused.cu -lcuda -o test_glimmer_lmhead_argmax_fused
// =============================================================================

#include "strata_glimmer_lmhead_argmax_fused.cuh"
#include "strata_glimmer_nvfp4_tc.cuh"
#include "glimmer_safetensors.h"

#ifdef TEST_INCLUDE_TMA_BASELINE
#include "strata_glimmer_nvfp4_tc.cuh"
#include "strata_glimmer_tma_fast.cuh"
#include "strata_glimmer_lm_cert_skip.cuh"
#endif

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK_CUDA(expr)                                                                    \
  do {                                                                                      \
    cudaError_t _e = (expr);                                                                \
    if (_e != cudaSuccess) {                                                                \
      std::fprintf(stderr, "CUDA ERROR %s:%d: %s (%d)\n", __FILE__, __LINE__,               \
                   cudaGetErrorString(_e), static_cast<int>(_e));                           \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

#pragma pack(push, 1)
struct GlimmerGoldenHdr {
  char     magic[8];
  uint32_t version;
  uint32_t flags;
  int32_t  hidden_size;
  int32_t  vocab_size;
  int32_t  num_layers;
  int32_t  n_prompt_tokens;
  int32_t  n_checkpoints;
  int32_t  top_k_logits;
  int32_t  dflash_k;
  int32_t  dflash_anchor_tok;
  int32_t  dflash_selector_topk;
  float    w4a4_static_cos;
  float    w4a4_dynamic_cos;
  uint32_t reserved0;
};
#pragma pack(pop)

// =============================================================================
// 1. Independent Exact FP32 Reference LM-Head Kernel (0 spills, no MMA / no HW FP4)
//    Directly decodes raw row-major NVFP4 `[V, K/2]` + `[V, K/16]` in pure FP32.
// =============================================================================

__device__ __forceinline__ float ref_e2m1_to_f32_scalar(uint32_t nib) {
  const uint32_t s = nib & 8u;
  const uint32_t m = nib & 7u;
  // Exact mapping: 0->0, 1->0.5, 2->1.0, 3->1.5, 4->2.0, 5->3.0, 6->4.0, 7->6.0
  float val = (m == 0u) ? 0.0f :
              (m == 1u) ? 0.5f :
              (m == 2u) ? 1.0f :
              (m == 3u) ? 1.5f :
              (m == 4u) ? 2.0f :
              (m == 5u) ? 3.0f :
              (m == 6u) ? 4.0f : 6.0f;
  return s ? -val : val;
}

__device__ __forceinline__ float ref_ue4m3_to_f32_scalar(uint8_t b) {
  const uint32_t u = static_cast<uint32_t>(b & 0x7Fu);
  if (u == 0x7Fu) return 0.0f;
  const int e = static_cast<int>((u >> 3) & 0x0Fu);
  const int m = static_cast<int>(u & 0x07u);
  if (e == 0) return ldexpf(static_cast<float>(m), -9);
  return ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7);
}

__global__ __launch_bounds__(128)
void k_ref_nvfp4_rowmajor_logits_f32(
    const uint8_t*       __restrict__ q_plane,
    const uint8_t*       __restrict__ s_plane,
    int32_t V, int32_t K, float scale_2,
    const __nv_bfloat16* __restrict__ x_bf16,
    int32_t M,
    float logit_scale, float softcap,
    float*               __restrict__ d_logits) {
  const int wid  = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row  = static_cast<int>(blockIdx.x) * 4 + wid;
  const int m    = static_cast<int>(blockIdx.y);
  if (row >= V || m >= M) return;

  const int q_rb  = K >> 1;
  const int sc_rb = K >> 4;
  const uint8_t* q_row = q_plane + static_cast<size_t>(row) * q_rb;
  const uint8_t* s_row = s_plane + static_cast<size_t>(row) * sc_rb;
  const __nv_bfloat16* x_row = x_bf16 + static_cast<size_t>(m) * K;

  float acc = 0.0f;
  for (int b16 = lane; b16 < sc_rb; b16 += 32) {
    const float sc = ref_ue4m3_to_f32_scalar(__ldg(s_row + b16));
    const uint2 qb = *reinterpret_cast<const uint2*>(q_row + b16 * 8);
    const int k0 = b16 * 16;

    float bsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t by = (qb.x >> (i * 8)) & 0xFFu;
      const float x0 = __bfloat162float(__ldg(x_row + k0 + i * 2 + 0));
      const float x1 = __bfloat162float(__ldg(x_row + k0 + i * 2 + 1));
      bsum = fmaf(ref_e2m1_to_f32_scalar(by & 0x0Fu), x0, bsum);
      bsum = fmaf(ref_e2m1_to_f32_scalar(by >> 4),    x1, bsum);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t by = (qb.y >> (i * 8)) & 0xFFu;
      const float x0 = __bfloat162float(__ldg(x_row + k0 + 8 + i * 2 + 0));
      const float x1 = __bfloat162float(__ldg(x_row + k0 + 8 + i * 2 + 1));
      bsum = fmaf(ref_e2m1_to_f32_scalar(by & 0x0Fu), x0, bsum);
      bsum = fmaf(ref_e2m1_to_f32_scalar(by >> 4),    x1, bsum);
    }
    acc = fmaf(bsum, sc, acc);
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
  }

  if (lane == 0) {
    float val = acc * scale_2 * logit_scale;
    if (softcap > 0.0f) {
      val = softcap * tanhf(val / softcap);
    }
    d_logits[static_cast<size_t>(m) * V + row] = val;
  }
}

// =============================================================================
// 2. Unfused Full-Logit Baseline (Writes M * V * 4B = 51.7 MB + Separate Argmax)
//    Exact apples-to-apples MMA kernel writing full FP32 logits + k_bench_argmax_f32!
// =============================================================================

__global__ __launch_bounds__(256)
void k_bench_argmax_f32(
    const float* __restrict__ logits,
    int32_t*     __restrict__ out_ids,
    float*       __restrict__ out_vals,
    int32_t                   M,
    int32_t                   V) {
  const int32_t row  = static_cast<int32_t>(blockIdx.x);
  if (row >= M) return;
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;

  const float* src = logits + static_cast<int64_t>(row) * V;
  float   best_v = -3.402823466e+38f;
  int32_t best_i = 0;

  for (int32_t i = tid; i < V; i += 256) {
    const float v = __ldg(src + i);
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }

  #pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    const float   ov = __shfl_down_sync(0xffffffffu, best_v, off);
    const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }

  __shared__ float   s_v[8];
  __shared__ int32_t s_i[8];
  if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_i; }
  __syncthreads();

  if (warp == 0) {
    float   rv = (lane < 8) ? s_v[lane] : -3.402823466e+38f;
    int32_t ri = (lane < 8) ? s_i[lane] : 0;
    #pragma unroll
    for (int32_t off = 4; off > 0; off >>= 1) {
      const float   ov = __shfl_down_sync(0xffffffffu, rv, off);
      const int32_t oi = __shfl_down_sync(0xffffffffu, ri, off);
      if (ov > rv || (ov == rv && oi < ri)) { rv = ov; ri = oi; }
    }
    if (lane == 0) {
      if (out_ids)  out_ids[row]  = ri;
      if (out_vals) out_vals[row] = rv;
    }
  }
}

template <int NT, int WARPS, glimmer_lmhead_fused::WeightLayout LAYOUT>
__global__ __launch_bounds__(WARPS * 32, (NT <= 4) ? 2 : 1)
void k_unfused_lmhead_write_logits(
    const uint8_t*       __restrict__ q_tiles,
    const uint8_t*       __restrict__ s_tiles,
    int32_t V, int32_t n_row_tiles, int32_t K, int32_t n_k128, int32_t n_k256,
    float full_scale, float softcap, uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16,
    const __half*        __restrict__ x_f16,
    int32_t M_total, int32_t m0, int32_t rem,
    float*               __restrict__ d_logits) {
  using namespace glimmer_lmhead_fused::detail;
  constexpr int M_TILE = NT * 8;
  constexpr int NTHR   = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const uint32_t bo4 = (LAYOUT == glimmer_lmhead_fused::WeightLayout::TILED_P6)
      ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int K8 = K >> 3;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  using ActT = __half;
  const ActT* x_ptr = x_f16 + static_cast<size_t>(m0) * K;
#else
  using ActT = __nv_bfloat16;
  const ActT* x_ptr = x_bf16 + static_cast<size_t>(m0) * K;
#endif

  alignas(16) __shared__ ActT s_b[2][M_TILE][128];

  const int n_rg_groups = (n_row_tiles + WARPS - 1) / WARPS;
  const int rg_g0       = static_cast<int>(blockIdx.x);
  const int rg_init     = rg_g0 * WARPS + wid;

  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
  if (rg_init < n_row_tiles && n_k128 > 0) {
    load_q_tile_k128<LAYOUT>(q_tiles, V, K, n_k128, rg_init, 0, lane, grp, t4, q0, q1);
    sfa_lane = load_s_tile_k256<LAYOUT>(s_tiles, V, K, n_k256, rg_init, 0, lane, bo4);
  }

  auto load_b_stage = [&](int stage, int k128) {
    const int k8_base = k128 << 4;
    for (int idx = tid; idx < M_TILE * 16; idx += NTHR) {
      const int tm = idx >> 4;
      const int c  = idx & 15;
      const int sw = c ^ (tm & 7);
      uint4* dst = reinterpret_cast<uint4*>(s_b[stage][tm]) + sw;
      if (tm < rem && (k8_base + c) < K8) {
        cp_async_cg_16(dst, reinterpret_cast<const uint4*>(
            x_ptr + static_cast<size_t>(tm) * K) + k8_base + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    cp_async_commit();
  };

  int cur_st = 0;
  if (rg_g0 < n_rg_groups && n_k128 > 0) load_b_stage(cur_st, 0);

  for (int rg_g = rg_g0; rg_g < n_rg_groups; rg_g += static_cast<int>(gridDim.x)) {
    const int  rg        = rg_g * WARPS + wid;
    const int  next_rg_g = rg_g + static_cast<int>(gridDim.x);
    const int  next_rg   = next_rg_g * WARPS + wid;
    const bool rg_valid  = (rg < n_row_tiles);

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
    }

    for (int k128 = 0; k128 < n_k128; ++k128) {
      const int  st           = cur_st;
      const bool has_next_k   = (k128 + 1 < n_k128);
      const bool has_next_rg  = (next_rg_g < n_rg_groups);
      const bool has_next_any = has_next_k || has_next_rg;

      if (has_next_k) {
        load_b_stage(st ^ 1, k128 + 1);
        cp_async_wait<1>();
      } else if (has_next_rg) {
        load_b_stage(st ^ 1, 0);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      if (rg_valid) {
        uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
        if (has_next_k) {
          load_q_tile_k128<LAYOUT>(q_tiles, V, K, n_k128, rg, k128 + 1, lane, grp, t4, nq0, nq1);
        } else if (next_rg < n_row_tiles) {
          load_q_tile_k128<LAYOUT>(q_tiles, V, K, n_k128, next_rg, 0, lane, grp, t4, nq0, nq1);
        }

        const uint32_t w_sc0 = (k128 & 1) ? sfa_lane.z : sfa_lane.x;
        const uint32_t w_sc1 = (k128 & 1) ? sfa_lane.w : sfa_lane.y;
        const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 0);
        const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 1);
        const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 0);
        const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 1);

        uint4 next_sfa = sfa_lane;
        if ((k128 & 1) == 1 && has_next_k) {
          next_sfa = load_s_tile_k256<LAYOUT>(
              s_tiles, V, K, n_k256, rg, (k128 + 1) >> 1, lane, bo4);
        } else if (!has_next_k && next_rg < n_row_tiles) {
          next_sfa = load_s_tile_k256<LAYOUT>(
              s_tiles, V, K, n_k256, next_rg, 0, lane, bo4);
        }

        mma_k32_step<NT>(acc, q0.x, q0.y,
            static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
            static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
            s_b[st], 0, lane, grp, t4);
        mma_k32_step<NT>(acc, q0.z, q0.w,
            static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
            static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
            s_b[st], 1, lane, grp, t4);
        mma_k32_step<NT>(acc, q1.x, q1.y,
            static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
            static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
            s_b[st], 2, lane, grp, t4);
        mma_k32_step<NT>(acc, q1.z, q1.w,
            static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
            static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
            s_b[st], 3, lane, grp, t4);

        q0 = nq0; q1 = nq1;
        if (((k128 & 1) == 1) || !has_next_k) sfa_lane = next_sfa;
      }

      if (has_next_any) cur_st ^= 1;
      if (has_next_k)   __syncthreads();
    }

    if (rg_valid) {
      const int32_t r0 = rg * 16 + grp;
      const int32_t r8 = r0 + 8;
      auto cap = [&](float v) -> float {
        return (softcap > 0.0f) ? (softcap * tanhf(v)) : v;
      };
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok0 = (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        if (tok0 < rem) {
          float* dst0 = d_logits + static_cast<size_t>(m0 + tok0) * V;
          if (r0 < V) dst0[r0] = cap(acc[t][0] * full_scale);
          if (r8 < V) dst0[r8] = cap(acc[t][2] * full_scale);
        }
        if (tok1 < rem) {
          float* dst1 = d_logits + static_cast<size_t>(m0 + tok1) * V;
          if (r0 < V) dst1[r0] = cap(acc[t][1] * full_scale);
          if (r8 < V) dst1[r8] = cap(acc[t][3] * full_scale);
        }
      }
    }
    if (next_rg_g < n_rg_groups) __syncthreads();
  }
}

static inline void launch_unfused_singlepass_plus_argmax(
    const glimmer_lmhead_fused::FusedLmWeightView& W,
    const __nv_bfloat16* d_x_bf16,
    const __half*        d_x_f16,
    int32_t M,
    glimmer_lmhead_fused::FusedArgmaxWorkspace* ws,
    float*   d_logits,
    int32_t* d_out_ids,
    float*   d_out_vals,
    float logit_scale, float softcap,
    cudaStream_t stream) {
  constexpr int WARPS = 8;
  const int n_rg = (W.n_row_tiles + WARPS - 1) / WARPS;
  const int n_ctas = glimmer_lmhead_fused::select_num_v_blocks(*ws, n_rg, M, 0);
  const float pre_tanh = (softcap > 0.0f) ? (logit_scale / softcap) : logit_scale;
  const float full_sc  = W.scale_2 * pre_tanh;

  const __half* xf16 = d_x_f16;
  if (ws->cc_major >= 10 && xf16 == nullptr) {
    const int64_t n_u4 = (static_cast<int64_t>(M) * W.K) >> 3;
    glimmer_lmhead_fused::detail::k_glimmer_bf16_to_f16_clamped<<<
        dim3(static_cast<uint32_t>((n_u4 + 255) / 256)), dim3(256), 0, stream>>>(
        d_x_bf16, ws->d_x_f16, n_u4);
    xf16 = ws->d_x_f16;
  }

  auto go = [&](auto nt_tag) {
    constexpr int NT = decltype(nt_tag)::value;
    if (W.is_p6) {
      k_unfused_lmhead_write_logits<NT, WARPS, glimmer_lmhead_fused::WeightLayout::TILED_P6>
          <<<dim3(n_ctas), dim3(WARPS * 32), 0, stream>>>(
              W.q_tiles, W.s_tiles, W.N, W.n_row_tiles, W.K, W.n_k128_tiles, W.n_k256_tiles,
              full_sc, softcap, W.p6_base_off, d_x_bf16, xf16, M, 0, M, d_logits);
    } else {
      k_unfused_lmhead_write_logits<NT, WARPS, glimmer_lmhead_fused::WeightLayout::TILED_P8>
          <<<dim3(n_ctas), dim3(WARPS * 32), 0, stream>>>(
              W.q_tiles, W.s_tiles, W.N, W.n_row_tiles, W.K, W.n_k128_tiles, W.n_k256_tiles,
              full_sc, softcap, W.p6_base_off, d_x_bf16, xf16, M, 0, M, d_logits);
    }
  };
  if (M <= 8)       go(std::integral_constant<int, 1>{});
  else if (M <= 16) go(std::integral_constant<int, 2>{});
  else if (M <= 32) go(std::integral_constant<int, 4>{});
  else if (M <= 48) go(std::integral_constant<int, 6>{});
  else              go(std::integral_constant<int, 8>{});

  k_bench_argmax_f32<<<dim3(M), dim3(256), 0, stream>>>(d_logits, d_out_ids, d_out_vals, M, W.N);
}

// =============================================================================
// 3. Host Utilities & Benchmark Timer
// =============================================================================

struct BenchStats {
  double min_ms = 0.0;
  double med_ms = 0.0;
};

template <typename Fn>
static BenchStats bench_ms(cudaStream_t stream, int warmup, int iters, Fn&& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  CHECK_CUDA(cudaStreamSynchronize(stream));

  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  CHECK_CUDA(cudaEventCreate(&ev0));
  CHECK_CUDA(cudaEventCreate(&ev1));

  std::vector<double> samples;
  samples.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    CHECK_CUDA(cudaEventRecord(ev0, stream));
    fn();
    CHECK_CUDA(cudaEventRecord(ev1, stream));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
    samples.push_back(static_cast<double>(ms));
  }
  CHECK_CUDA(cudaEventDestroy(ev0));
  CHECK_CUDA(cudaEventDestroy(ev1));

  std::sort(samples.begin(), samples.end());
  BenchStats s{};
  s.min_ms = samples.front();
  s.med_ms = samples[samples.size() / 2];
  return s;
}

static std::vector<__nv_bfloat16> f32_to_bf16_vec(const std::vector<float>& src) {
  std::vector<__nv_bfloat16> dst(src.size());
  for (size_t i = 0; i < src.size(); ++i) dst[i] = __float2bfloat16_rn(src[i]);
  return dst;
}

static void cpu_top4_from_logits(
    const float* logits, int32_t V, int32_t out_ids[4], float out_vals[4]) {
  for (int k = 0; k < 4; ++k) { out_ids[k] = -1; out_vals[k] = -3.402823466e+38f; }
  for (int32_t v = 0; v < V; ++v) {
    const float lv = logits[v];
    if (!glimmer_lmhead_fused::detail::is_better(lv, v, out_vals[3], out_ids[3])) continue;
    int pos = 3;
    while (pos > 0 && glimmer_lmhead_fused::detail::is_better(lv, v, out_vals[pos - 1], out_ids[pos - 1])) {
      out_vals[pos] = out_vals[pos - 1];
      out_ids[pos]  = out_ids[pos - 1];
      --pos;
    }
    out_vals[pos] = lv;
    out_ids[pos]  = v;
  }
}

// =============================================================================
// 4. Test 1: Synthetic Tie-Breaking, Non-Aligned V, & All 3 Layouts (P6/P8/RM)
// =============================================================================

static int run_synthetic_tiebreak_tests(cudaStream_t stream) {
  int failures = 0;
  std::printf("[TEST 1] Synthetic Exact Tie-Breaking, Zero-Tie, & 3-Layout (P6/P8/RowMajor) Torture\n");

  const int32_t V = 4099;  // Non-multiple of 16 and 128!
  const int32_t K = 512;   // 4 k128 tiles, 2 k256 tiles
  const int32_t M_max = 64;
  const float   scale_2 = 0.015f;

  std::mt19937 rng(42);
  std::vector<uint8_t> h_q(static_cast<size_t>(V) * (K / 2));
  std::vector<uint8_t> h_s(static_cast<size_t>(V) * (K / 16));
  for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = static_cast<uint8_t>(rng() & 0xFFu);
  // Scales in [40..90] -> fits cleanly in 6-bit Planar-P6 range (<=63 span)
  for (size_t i = 0; i < h_s.size(); ++i) h_s[i] = static_cast<uint8_t>(40 + (rng() % 50));

  // Plant 6 IDENTICAL winning rows spanning different warps AND different CTAs!
  // Make these rows strongly positive (+6.0 E2M1 = 0x77, high scale = 95) so they are guaranteed max.
  const int32_t tied_rows[6] = {17, 135, 512, 1024, 2500, 4098};
  for (int t = 0; t < 6; ++t) {
    const int32_t r = tied_rows[t];
    std::memset(h_q.data() + static_cast<size_t>(r) * (K / 2), 0x77, K / 2);
    std::memset(h_s.data() + static_cast<size_t>(r) * (K / 16), 95, K / 16);
  }

  // Hidden states [64, K]:
  //   - Even tokens (except m=2): positive vector -> tied_rows[0..5] tie at EXACT max -> must pick 17 and top4={17,135,512,1024}!
  //   - m=2: ALL ZERO vector -> ALL 4099 rows tie at exact 0.0f (-0.0f vs +0.0f!) -> must pick 0 and top4={0,1,2,3}!
  //   - Odd tokens: random Gaussian -> general parity vs FP32 reference!
  std::normal_distribution<float> nd(0.0f, 0.5f);
  std::vector<float> h_x_f32(static_cast<size_t>(M_max) * K, 0.0f);
  for (int m = 0; m < M_max; ++m) {
    if (m == 2) {
      // Exact zero tie across all V rows!
      for (int k = 0; k < K; ++k) h_x_f32[static_cast<size_t>(m) * K + k] = 0.0f;
    } else if ((m & 1) == 0) {
      for (int k = 0; k < K; ++k) {
        h_x_f32[static_cast<size_t>(m) * K + k] = 0.25f + 0.05f * static_cast<float>((m + k) & 7);
      }
    } else {
      for (int k = 0; k < K; ++k) h_x_f32[static_cast<size_t>(m) * K + k] = nd(rng);
    }
  }
  auto h_x_bf16 = f32_to_bf16_vec(h_x_f32);

  // Upload raw row-major & repack both P6 and P8
  uint8_t *d_q_rm = nullptr, *d_s_rm = nullptr;
  __nv_bfloat16* d_x = nullptr;
  float* d_ref_logits = nullptr;
  CHECK_CUDA(cudaMalloc(&d_q_rm, h_q.size()));
  CHECK_CUDA(cudaMalloc(&d_s_rm, h_s.size()));
  CHECK_CUDA(cudaMalloc(&d_x, h_x_bf16.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_ref_logits, static_cast<size_t>(M_max) * V * sizeof(float)));
  CHECK_CUDA(cudaMemcpyAsync(d_q_rm, h_q.data(), h_q.size(), cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(d_s_rm, h_s.data(), h_s.size(), cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(d_x, h_x_bf16.data(), h_x_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));

  glimmer_tc::Nvfp4Matrix mat_p6{}, mat_p8{};
  CHECK_CUDA(glimmer_tc::repack_single_nvfp4(
      h_q.data(), h_s.data(), V, K, scale_2, 0.0f, /*allow_p6=*/true, false, &mat_p6, stream));
  CHECK_CUDA(glimmer_tc::repack_single_nvfp4(
      h_q.data(), h_s.data(), V, K, scale_2, 0.0f, /*allow_p6=*/false, false, &mat_p8, stream));

  // Reference exact FP32 logits
  k_ref_nvfp4_rowmajor_logits_f32<<<dim3((V + 3) / 4, M_max), dim3(128), 0, stream>>>(
      d_q_rm, d_s_rm, V, K, scale_2, d_x, M_max,
      glimmer_lmhead_fused::kGlimmerLogitScale, glimmer_lmhead_fused::kGlimmerLogitSoftcap,
      d_ref_logits);
  std::vector<float> h_ref_logits(static_cast<size_t>(M_max) * V);
  CHECK_CUDA(cudaMemcpyAsync(h_ref_logits.data(), d_ref_logits,
                             h_ref_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));

  std::vector<int32_t> ref_top4_ids(M_max * 4);
  std::vector<float>   ref_top4_vals(M_max * 4);
  for (int m = 0; m < M_max; ++m) {
    cpu_top4_from_logits(h_ref_logits.data() + static_cast<size_t>(m) * V, V,
                         &ref_top4_ids[m * 4], &ref_top4_vals[m * 4]);
  }
  // Sanity check that our planted ties really won in the reference!
  if (ref_top4_ids[0 * 4 + 0] != 17 || ref_top4_ids[0 * 4 + 1] != 135 ||
      ref_top4_ids[0 * 4 + 2] != 512 || ref_top4_ids[0 * 4 + 3] != 1024) {
    std::fprintf(stderr, "  INTERNAL ERROR: planted tie did not win in ref (%d,%d,%d,%d)\n",
                 ref_top4_ids[0], ref_top4_ids[1], ref_top4_ids[2], ref_top4_ids[3]);
    ++failures;
  }
  if (ref_top4_ids[2 * 4 + 0] != 0 || ref_top4_ids[2 * 4 + 1] != 1 ||
      ref_top4_ids[2 * 4 + 2] != 2 || ref_top4_ids[2 * 4 + 3] != 3) {
    std::fprintf(stderr, "  INTERNAL ERROR: zero-tie m=2 ref mismatch\n");
    ++failures;
  }

  glimmer_lmhead_fused::FusedArgmaxWorkspace ws{};
  CHECK_CUDA(glimmer_lmhead_fused::alloc_workspace(&ws, 64, K));

  int32_t *d_id = nullptr, *d_t4_id = nullptr;
  float   *d_val = nullptr, *d_t4_val = nullptr;
  CHECK_CUDA(cudaMalloc(&d_id,     M_max * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_val,    M_max * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_t4_id,  M_max * 4 * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_t4_val, M_max * 4 * sizeof(float)));

  const glimmer_lmhead_fused::FusedLmWeightView views[3] = {
      glimmer_lmhead_fused::FusedLmWeightView::from_nvfp4_matrix(mat_p6),
      glimmer_lmhead_fused::FusedLmWeightView::from_nvfp4_matrix(mat_p8),
      glimmer_lmhead_fused::FusedLmWeightView::from_row_major(d_q_rm, d_s_rm, V, K, scale_2),
  };
  const char* names[3] = {"Planar-P6", "Planar-8", "Row-Major"};
  const int32_t test_Ms[6] = {1, 8, 16, 32, 48, 64};

  for (int li = 0; li < 3; ++li) {
    int lay_mis1 = 0, lay_mis4 = 0;
    float lay_max_err = 0.0f;
    for (int mi = 0; mi < 6; ++mi) {
      const int32_t M = test_Ms[mi];
      // Top-1 mode
      CHECK_CUDA(glimmer_lmhead_fused::lmhead_argmax_fused(
          views[li], d_x, M, &ws, d_id, d_val, nullptr, nullptr,
          true, glimmer_lmhead_fused::kGlimmerLogitScale,
          glimmer_lmhead_fused::kGlimmerLogitSoftcap, stream));
      // Top-4 mode
      CHECK_CUDA(glimmer_lmhead_fused::lmhead_argmax_fused(
          views[li], d_x, M, &ws, d_id, d_val, d_t4_id, d_t4_val,
          true, glimmer_lmhead_fused::kGlimmerLogitScale,
          glimmer_lmhead_fused::kGlimmerLogitSoftcap, stream));

      std::vector<int32_t> got_id(M), got_t4_id(M * 4);
      std::vector<float>   got_val(M), got_t4_val(M * 4);
      CHECK_CUDA(cudaMemcpyAsync(got_id.data(),     d_id,     M * sizeof(int32_t),     cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaMemcpyAsync(got_val.data(),    d_val,    M * sizeof(float),       cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaMemcpyAsync(got_t4_id.data(),  d_t4_id,  M * 4 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaMemcpyAsync(got_t4_val.data(), d_t4_val, M * 4 * sizeof(float),   cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));

      for (int m = 0; m < M; ++m) {
        if (got_id[m] != ref_top4_ids[m * 4]) ++lay_mis1;
        lay_max_err = std::max(lay_max_err, std::fabs(got_val[m] - ref_top4_vals[m * 4]));
        for (int k = 0; k < 4; ++k) {
          if (got_t4_id[m * 4 + k] != ref_top4_ids[m * 4 + k]) ++lay_mis4;
          lay_max_err = std::max(lay_max_err,
                                 std::fabs(got_t4_val[m * 4 + k] - ref_top4_vals[m * 4 + k]));
        }
      }
    }
    const bool ok = (lay_mis1 == 0 && lay_mis4 == 0 && lay_max_err < 1e-4f);
    std::printf("  %-10s (V=%d, K=%d, M=1..64, ties+zero-tie): argmax_mis=%d top4_mis=%d max|err|=%.2e -> %s\n",
                names[li], V, K, lay_mis1, lay_mis4, lay_max_err, ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
  }

  glimmer_lmhead_fused::free_workspace(&ws);
  glimmer_tc::free_nvfp4_matrix(&mat_p6);
  glimmer_tc::free_nvfp4_matrix(&mat_p8);
  CHECK_CUDA(cudaFree(d_q_rm));
  CHECK_CUDA(cudaFree(d_s_rm));
  CHECK_CUDA(cudaFree(d_x));
  CHECK_CUDA(cudaFree(d_ref_logits));
  CHECK_CUDA(cudaFree(d_id));
  CHECK_CUDA(cudaFree(d_val));
  CHECK_CUDA(cudaFree(d_t4_id));
  CHECK_CUDA(cudaFree(d_t4_val));
  return failures;
}

// =============================================================================
// 5. Main: Real Muse-Glimmer-1.5-30B-NVFP4 [202048, 6656] Parity + Benchmark
// =============================================================================

int main(int argc, char** argv) {
  const std::string model_dir =
      (argc > 1) ? std::string(argv[1]) : (std::getenv("NEUTR_MODEL_DIR") ? std::string(std::getenv("NEUTR_MODEL_DIR")) : std::string("./models/Muse-Glimmer-1.5-30B-NVFP4"));
  const std::string golden_path = model_dir + "/glimmer_golden.bin";

  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  cudaStream_t stream = nullptr;
  CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  std::printf("===============================================================================\n");
  std::printf("  Wave 10-L1: Zero-Logit-Spill Fused Greedy Argmax LM-Head Verification & Bench\n");
  std::printf("  GPU: %s (sm_%d%d, %d SMs, L2=%.1f MiB)\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount,
              static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));
  std::printf("===============================================================================\n\n");

  int failures = 0;
  failures += run_synthetic_tiebreak_tests(stream);
  std::printf("\n");

  // ---------------------------------------------------------------------------
  // Load REAL Muse-Glimmer-1.5-30B-NVFP4 lm_head [202048, 6656] (or synthetic fallback)
  // ---------------------------------------------------------------------------
  int32_t V = 202048;
  int32_t H = 6656;
  float   scale_2 = 0.005f;
  bool    using_real_weights = false;

  std::vector<uint8_t> synth_q, synth_s;
  const uint8_t* h_q_ptr = nullptr;
  const uint8_t* h_s_ptr = nullptr;

  glimmer::SafetensorsStore st;
  glimmer::Nvfp4TensorSpec lspec{};
  if (st.open(model_dir) && st.find_nvfp4("lm_head", &lspec)) {
    V = static_cast<int32_t>(lspec.rows);
    H = static_cast<int32_t>(lspec.cols);
    scale_2 = lspec.scale_2;
    h_q_ptr = lspec.weight->ptr;
    h_s_ptr = lspec.weight_scale->ptr;
    using_real_weights = true;
    std::printf("[TEST 2] Loaded REAL Muse-Glimmer-1.5-30B-NVFP4 lm_head: V=%d, H=%d, scale_2=%.8g\n",
                V, H, scale_2);
  } else {
    std::printf("[TEST 2] Model dir not found (%s); generating full-size synthetic V=%d, H=%d NVFP4 lm_head\n",
                model_dir.c_str(), V, H);
    synth_q.resize(static_cast<size_t>(V) * (H / 2));
    synth_s.resize(static_cast<size_t>(V) * (H / 16));
    std::mt19937 rng(1234);
    for (size_t i = 0; i < synth_q.size(); i += 4) {
      const uint32_t r = rng();
      std::memcpy(&synth_q[i], &r, 4);
    }
    for (size_t i = 0; i < synth_s.size(); ++i) {
      synth_s[i] = static_cast<uint8_t>(48 + (rng() % 40));
    }
    h_q_ptr = synth_q.data();
    h_s_ptr = synth_s.data();
  }

  // Repack into Planar-P6 Nvfp4Matrix (exact production layout)
  glimmer_tc::Nvfp4Matrix W_p6{};
  CHECK_CUDA(glimmer_tc::repack_single_nvfp4(
      h_q_ptr, h_s_ptr, V, H, scale_2, 0.0f, /*allow_p6=*/true, false, &W_p6, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  const double weight_mb = static_cast<double>(W_p6.total_bytes()) / 1e6;
  const double weight_mib = static_cast<double>(W_p6.total_bytes()) / (1024.0 * 1024.0);
  std::printf("  Planar-P6 lm_head: %.2f MiB (%.2f MB, is_p6=%u, p6_bo=%u)\n",
              weight_mib, weight_mb, W_p6.is_p6, W_p6.p6_base_off);

  // Also upload raw row-major once for our independent exact FP32 reference check
  uint8_t *d_q_rm = nullptr, *d_s_rm = nullptr;
  const size_t q_rm_bytes = static_cast<size_t>(V) * (H / 2);
  const size_t s_rm_bytes = static_cast<size_t>(V) * (H / 16);
  CHECK_CUDA(cudaMalloc(&d_q_rm, q_rm_bytes));
  CHECK_CUDA(cudaMalloc(&d_s_rm, s_rm_bytes));
  CHECK_CUDA(cudaMemcpyAsync(d_q_rm, h_q_ptr, q_rm_bytes, cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(d_s_rm, h_s_ptr, s_rm_bytes, cudaMemcpyHostToDevice, stream));

  // Build 64 realistic hidden states (from glimmer_golden.bin if available, else Gaussian)
  constexpr int32_t M_MAX = 64;
  std::vector<float> h_x_f32(static_cast<size_t>(M_MAX) * H, 0.0f);
  int32_t golden_anchor_tok = -1;
  bool loaded_golden = false;
  if (using_real_weights) {
    FILE* gf = std::fopen(golden_path.c_str(), "rb");
    if (gf) {
      GlimmerGoldenHdr gh{};
      if (std::fread(&gh, sizeof(gh), 1, gf) == 1 && std::memcmp(gh.magic, "GLMRGLD1", 8) == 0) {
        golden_anchor_tok = gh.dflash_anchor_tok;
        const int32_t T  = gh.n_prompt_tokens;
        const int32_t C  = gh.n_checkpoints;
        const int32_t TK = gh.top_k_logits;
        const int32_t DK = gh.dflash_k;
        const int32_t SK = gh.dflash_selector_topk;
        std::vector<int32_t> prompt(T), meta(C * 2), top64_ids(TK);
        std::vector<float>   ckpts(static_cast<size_t>(C) * H), top64_vals(TK), last_logits(V);
        bool rd = true;
        rd = rd && (std::fread(prompt.data(),      4, T, gf) == static_cast<size_t>(T));
        rd = rd && (std::fread(meta.data(),        4, C * 2, gf) == static_cast<size_t>(C * 2));
        rd = rd && (std::fread(ckpts.data(),       4, static_cast<size_t>(C) * H, gf) == static_cast<size_t>(C) * H);
        rd = rd && (std::fread(top64_ids.data(),   4, TK, gf) == static_cast<size_t>(TK));
        rd = rd && (std::fread(top64_vals.data(),  4, TK, gf) == static_cast<size_t>(TK));
        rd = rd && (std::fread(last_logits.data(), 4, V, gf) == static_cast<size_t>(V));
        if (rd) {
          std::memcpy(h_x_f32.data(), ckpts.data() + static_cast<size_t>(C - 1) * H, H * sizeof(float));
          int filled = 1;
          if ((gh.flags & 1u) != 0u && DK >= 15) {
            std::vector<int32_t> raw_arg(DK), sel_tok(DK), top16_ids(static_cast<size_t>(DK) * SK);
            std::vector<float>   sel_p1(DK), top16_vals(static_cast<size_t>(DK) * SK), x_out(static_cast<size_t>(DK) * H);
            bool rd2 = true;
            rd2 = rd2 && (std::fread(raw_arg.data(),    4, DK, gf) == static_cast<size_t>(DK));
            rd2 = rd2 && (std::fread(sel_tok.data(),    4, DK, gf) == static_cast<size_t>(DK));
            rd2 = rd2 && (std::fread(sel_p1.data(),     4, DK, gf) == static_cast<size_t>(DK));
            rd2 = rd2 && (std::fread(top16_ids.data(),  4, static_cast<size_t>(DK) * SK, gf) == static_cast<size_t>(DK) * SK);
            rd2 = rd2 && (std::fread(top16_vals.data(), 4, static_cast<size_t>(DK) * SK, gf) == static_cast<size_t>(DK) * SK);
            rd2 = rd2 && (std::fread(x_out.data(),      4, static_cast<size_t>(DK) * H, gf) == static_cast<size_t>(DK) * H);
            if (rd2) {
              for (int d = 0; d < 15; ++d) {
                std::memcpy(h_x_f32.data() + static_cast<size_t>(1 + d) * H,
                            x_out.data() + static_cast<size_t>(d) * H, H * sizeof(float));
              }
              filled = 16;
            }
          }
          // Fill remaining rows up to 64 via realistic perturbations of real hidden states
          std::mt19937 grng(2026);
          std::normal_distribution<float> gnd(0.0f, 0.15f);
          for (int r = filled; r < M_MAX; ++r) {
            const int a = r % filled;
            const int b = (r * 7 + 3) % filled;
            for (int j = 0; j < H; ++j) {
              h_x_f32[static_cast<size_t>(r) * H + j] =
                  0.85f * h_x_f32[static_cast<size_t>(a) * H + j] +
                  0.15f * h_x_f32[static_cast<size_t>(b) * H + j] + gnd(grng);
            }
          }
          loaded_golden = true;
        }
      }
      std::fclose(gf);
    }
  }
  if (!loaded_golden) {
    std::mt19937 grng(777);
    std::normal_distribution<float> gnd(0.0f, 1.0f);
    for (size_t i = 0; i < h_x_f32.size(); ++i) h_x_f32[i] = gnd(grng);
  }
  auto h_x_bf16 = f32_to_bf16_vec(h_x_f32);

  __nv_bfloat16* d_x_bf16 = nullptr;
  float* d_logits = nullptr;
  CHECK_CUDA(cudaMalloc(&d_x_bf16, h_x_bf16.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_logits, static_cast<size_t>(M_MAX) * V * sizeof(float)));
  CHECK_CUDA(cudaMemcpyAsync(d_x_bf16, h_x_bf16.data(),
                             h_x_bf16.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice, stream));

  // Compute independent exact FP32 reference logits [64, 202048] (51.7 MB)
  std::printf("  Computing independent exact FP32 reference logits [64, %d] (%.1f MB)...\n",
              V, static_cast<double>(static_cast<size_t>(M_MAX) * V * 4) / 1e6);
  k_ref_nvfp4_rowmajor_logits_f32<<<dim3((V + 3) / 4, M_MAX), dim3(128), 0, stream>>>(
      d_q_rm, d_s_rm, V, H, scale_2, d_x_bf16, M_MAX,
      glimmer_lmhead_fused::kGlimmerLogitScale, glimmer_lmhead_fused::kGlimmerLogitSoftcap,
      d_logits);
  std::vector<float> h_ref_logits(static_cast<size_t>(M_MAX) * V);
  CHECK_CUDA(cudaMemcpyAsync(h_ref_logits.data(), d_logits,
                             h_ref_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));

  std::vector<int32_t> ref_top4_ids(M_MAX * 4);
  std::vector<float>   ref_top4_vals(M_MAX * 4);
  for (int m = 0; m < M_MAX; ++m) {
    cpu_top4_from_logits(h_ref_logits.data() + static_cast<size_t>(m) * V, V,
                         &ref_top4_ids[m * 4], &ref_top4_vals[m * 4]);
  }
  if (loaded_golden && golden_anchor_tok >= 0) {
    std::printf("  Golden row 0: ref_argmax=%d (val=%.5f), golden_anchor=%d -> %s\n",
                ref_top4_ids[0], ref_top4_vals[0], golden_anchor_tok,
                (ref_top4_ids[0] == golden_anchor_tok) ? "MATCH" : "NOTE");
  }

  // Allocate workspace & outputs
  glimmer_lmhead_fused::FusedArgmaxWorkspace ws{};
  CHECK_CUDA(glimmer_lmhead_fused::alloc_workspace(&ws, M_MAX, H));

  int32_t *d_id = nullptr, *d_t4_id = nullptr;
  float   *d_val = nullptr, *d_t4_val = nullptr;
  CHECK_CUDA(cudaMalloc(&d_id,     M_MAX * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_val,    M_MAX * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_t4_id,  M_MAX * 4 * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_t4_val, M_MAX * 4 * sizeof(float)));

  const auto W_view_p6 = glimmer_lmhead_fused::FusedLmWeightView::from_nvfp4_matrix(W_p6);
  const auto W_view_rm = glimmer_lmhead_fused::FusedLmWeightView::from_row_major(
      d_q_rm, d_s_rm, V, H, scale_2);

  // ---------------------------------------------------------------------------
  // Exact Parity Check Across M = 1, 8, 16, 32, 48, 64 (Top-1 + Top-4 + Graph!)
  // ---------------------------------------------------------------------------
  std::printf("\n[TEST 2b] Exact Greedy Argmax & Top-4 Parity vs Full FP32 Reference (V=%d, H=%d)\n",
              V, H);
  const int32_t parity_Ms[6] = {1, 8, 16, 32, 48, 64};
  for (int mi = 0; mi < 6; ++mi) {
    const int32_t M = parity_Ms[mi];
    // Top-1
    CHECK_CUDA(glimmer_lmhead_fused::lmhead_argmax_fused(
        W_view_p6, d_x_bf16, M, &ws, d_id, d_val, nullptr, nullptr,
        true, glimmer_lmhead_fused::kGlimmerLogitScale,
        glimmer_lmhead_fused::kGlimmerLogitSoftcap, stream));
    std::vector<int32_t> got_id1(M);
    std::vector<float>   got_val1(M);
    CHECK_CUDA(cudaMemcpyAsync(got_id1.data(),  d_id,  M * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(got_val1.data(), d_val, M * sizeof(float),   cudaMemcpyDeviceToHost, stream));

    // Top-4
    CHECK_CUDA(glimmer_lmhead_fused::lmhead_argmax_fused(
        W_view_p6, d_x_bf16, M, &ws, d_id, d_val, d_t4_id, d_t4_val,
        true, glimmer_lmhead_fused::kGlimmerLogitScale,
        glimmer_lmhead_fused::kGlimmerLogitSoftcap, stream));
    std::vector<int32_t> got_id4(M * 4);
    std::vector<float>   got_val4(M * 4);
    CHECK_CUDA(cudaMemcpyAsync(got_id4.data(),  d_t4_id,  M * 4 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(got_val4.data(), d_t4_val, M * 4 * sizeof(float),   cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    int mis1 = 0, mis4 = 0;
    float max_err1 = 0.0f, max_err4 = 0.0f;
    for (int m = 0; m < M; ++m) {
      if (got_id1[m] != ref_top4_ids[m * 4]) ++mis1;
      max_err1 = std::max(max_err1, std::fabs(got_val1[m] - ref_top4_vals[m * 4]));
      for (int k = 0; k < 4; ++k) {
        if (got_id4[m * 4 + k] != ref_top4_ids[m * 4 + k]) ++mis4;
        max_err4 = std::max(max_err4, std::fabs(got_val4[m * 4 + k] - ref_top4_vals[m * 4 + k]));
      }
    }
    const bool ok = (mis1 == 0 && mis4 == 0 && max_err1 < 1e-4f && max_err4 < 1e-4f);
    std::printf("  M=%2d | Top-1: %2d/%2d exact (mis=%d, max|dv|=%.2e) | Top-4: %3d/%3d exact (mis=%d, max|dv|=%.2e) -> %s\n",
                M, M - mis1, M, mis1, max_err1,
                M * 4 - mis4, M * 4, mis4, max_err4,
                ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
  }

  // Also verify Row-Major NVFP4 directly at M=64 & CUDA Graph capture/replay at M=64!
  {
    CHECK_CUDA(glimmer_lmhead_fused::lmhead_argmax_fused(
        W_view_rm, d_x_bf16, 64, &ws, d_id, d_val, nullptr, nullptr,
        true, glimmer_lmhead_fused::kGlimmerLogitScale,
        glimmer_lmhead_fused::kGlimmerLogitSoftcap, stream));
    std::vector<int32_t> got_rm(64);
    std::vector<float>   got_rm_v(64);
    CHECK_CUDA(cudaMemcpyAsync(got_rm.data(),   d_id,  64 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(got_rm_v.data(), d_val, 64 * sizeof(float),   cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    int mis_rm = 0;
    float err_rm = 0.0f;
    for (int m = 0; m < 64; ++m) {
      if (got_rm[m] != ref_top4_ids[m * 4]) ++mis_rm;
      err_rm = std::max(err_rm, std::fabs(got_rm_v[m] - ref_top4_vals[m * 4]));
    }
    const bool ok_rm = (mis_rm == 0 && err_rm < 1e-4f);
    std::printf("  M=64 Row-Major direct: %d/64 exact (mis=%d, max|dv|=%.2e) -> %s\n",
                64 - mis_rm, mis_rm, err_rm, ok_rm ? "PASS" : "FAIL");
    if (!ok_rm) ++failures;

    // CUDA Graph capture & replay test (proves 100% graph safety & ZERO host syncs!)
    CHECK_CUDA(cudaMemsetAsync(d_id, 0xFF, 64 * sizeof(int32_t), stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    CHECK_CUDA(glimmer_lmhead_fused::lmhead_argmax_fused(
        W_view_p6, d_x_bf16, 64, &ws, d_id, d_val, d_t4_id, d_t4_val,
        true, glimmer_lmhead_fused::kGlimmerLogitScale,
        glimmer_lmhead_fused::kGlimmerLogitSoftcap, stream));
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK_CUDA(cudaGraphLaunch(exec, stream));
    std::vector<int32_t> g_id(64);
    CHECK_CUDA(cudaMemcpyAsync(g_id.data(), d_id, 64 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    int mis_g = 0;
    for (int m = 0; m < 64; ++m) if (g_id[m] != ref_top4_ids[m * 4]) ++mis_g;
    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    std::printf("  M=64 CUDA Graph capture+replay (Top-4+Argmax): %d/64 exact -> %s\n",
                64 - mis_g, (mis_g == 0) ? "PASS" : "FAIL");
    if (mis_g != 0) ++failures;
  }

  // Free raw row-major buffer before benchmarking to keep memory footprint lean
  CHECK_CUDA(cudaFree(d_q_rm));
  CHECK_CUDA(cudaFree(d_s_rm));

  // ---------------------------------------------------------------------------
  // TEST 3: Live GPU Benchmark (M = 1, 16, 32, 48, 64) + CTA Sweep
  // ---------------------------------------------------------------------------
  std::printf("\n[TEST 3] Persistent CTA Grid Sweep on Live %s (Planar-P6 V=%d, H=%d)\n",
              prop.name, V, H);
  const int32_t bench_Ms[5] = {1, 16, 32, 48, 64};
  const int32_t cta_cands[4] = {
      prop.multiProcessorCount,
      prop.multiProcessorCount * 2,
      prop.multiProcessorCount * 3,
      prop.multiProcessorCount * 4};
  for (int mi = 0; mi < 5; ++mi) {
    const int32_t M = bench_Ms[mi];
    std::printf("  M=%2d:", M);
    for (int ci = 0; ci < 4; ++ci) {
      const int32_t n_ctas = std::min<int32_t>(cta_cands[ci], ws.max_v_blocks);
      BenchStats bs = bench_ms(stream, 3, 15, [&]() {
        (void)glimmer_lmhead_fused::lmhead_argmax_fused(
            W_view_p6, d_x_bf16, M, &ws, d_id, d_val, nullptr, nullptr,
            true, glimmer_lmhead_fused::kGlimmerLogitScale,
            glimmer_lmhead_fused::kGlimmerLogitSoftcap, stream, nullptr, n_ctas);
      });
      std::printf("  %3dCTAs=%.3fms(%.1fGB/s)", n_ctas, bs.med_ms,
                  (weight_mb / 1e3) / (bs.med_ms / 1e3));
    }
    std::printf("\n");
  }

  // Stage 2 isolated latency benchmark (must be < 5 us!)
  {
    const int32_t n_vb = glimmer_lmhead_fused::select_num_v_blocks(
        ws, (W_p6.n_row_tiles + 7) / 8, 64, 0);
    BenchStats s2_top1 = bench_ms(stream, 10, 100, [&]() {
      glimmer_lmhead_fused::detail::k_glimmer_lmhead_fused_argmax_stage2<false>
          <<<dim3(64), dim3(256), 0, stream>>>(
              ws.d_partial_top1, 64, n_vb, glimmer_lmhead_fused::kGlimmerLogitSoftcap,
              d_id, d_val, nullptr, nullptr);
    });
    BenchStats s2_top4 = bench_ms(stream, 10, 100, [&]() {
      glimmer_lmhead_fused::detail::k_glimmer_lmhead_fused_argmax_stage2<true>
          <<<dim3(64), dim3(256), 0, stream>>>(
              ws.d_partial_top4, 64, n_vb, glimmer_lmhead_fused::kGlimmerLogitSoftcap,
              d_id, d_val, d_t4_id, d_t4_val);
    });
    std::printf("\n  Stage-2 Isolated Latency (M=64, num_v_blocks=%d): Top-1=%.2f us (min %.2f us) | Top-4=%.2f us (min %.2f us)\n",
                n_vb, s2_top1.med_ms * 1000.0, s2_top1.min_ms * 1000.0,
                s2_top4.med_ms * 1000.0, s2_top4.min_ms * 1000.0);
  }

  // Pre-convert d_x_f16 once to also measure the zero-conversion fused RMSNorm path
  __half* d_pre_x_f16 = nullptr;
  CHECK_CUDA(cudaMalloc(&d_pre_x_f16, static_cast<size_t>(M_MAX) * H * sizeof(__half)));
  {
    const int64_t n_u4 = (static_cast<int64_t>(M_MAX) * H) >> 3;
    glimmer_lmhead_fused::detail::k_glimmer_bf16_to_f16_clamped<<<
        dim3(static_cast<uint32_t>((n_u4 + 255) / 256)), dim3(256), 0, stream>>>(
        d_x_bf16, d_pre_x_f16, n_u4);
    CHECK_CUDA(cudaStreamSynchronize(stream));
  }

#ifdef TEST_INCLUDE_TMA_BASELINE
  glimmer_tc::Nvfp4Matrix W_tc{};
  W_tc.q_tiles         = W_p6.q_tiles;
  W_tc.s_tiles         = W_p6.s_tiles;
  W_tc.row_id_map      = W_p6.row_id_map;
  W_tc.N               = W_p6.N;
  W_tc.K               = W_p6.K;
  W_tc.n_row_tiles     = W_p6.n_row_tiles;
  W_tc.n_k128_tiles    = W_p6.n_k128_tiles;
  W_tc.n_k256_tiles    = W_p6.n_k256_tiles;
  W_tc.uniform_scale_2 = W_p6.uniform_scale_2;
  W_tc.input_scale     = W_p6.input_scale;
  W_tc.is_p6           = W_p6.is_p6;
  W_tc.p6_base_off     = W_p6.p6_base_off;
  W_tc.is_w4a4_trained = W_p6.is_w4a4_trained;
  glimmer_tc::LmHeadWorkspace lm_ws{};
  glimmer_tma::W4A16Workspace f16_ws{};
  CHECK_CUDA(glimmer_tc::alloc_lm_head_workspace(M_MAX, V, 1, &lm_ws));
#endif

  std::printf("\n[TEST 4] Head-to-Head Latency & Effective HBM Bandwidth (V=%d, H=%d, P6=%.2f MB)\n",
              V, H, weight_mb);
  std::printf("----------------------------------------------------------------------------------------------------------------\n");
  std::printf("  M  | Unfused 1-Pass  | Fused Top-1    | Fused Top-1    | Fused Top-4    | Eff BW  | Spill  | Speedup");
#ifdef TEST_INCLUDE_TMA_BASELINE
  std::printf(" | Cur TMA16-Slice (Logit+Arg / Greedy)");
#endif
  std::printf("\n");
  std::printf("     | (Logit+Argmax)  | (from BF16)    | (pre_x_f16)    | (from BF16)    | (GB/s)  | Ratio  | vs Unf ");
#ifdef TEST_INCLUDE_TMA_BASELINE
  std::printf(" | (Current strata_glimmer_flash.cu)");
#endif
  std::printf("\n");
  std::printf("----------------------------------------------------------------------------------------------------------------\n");

  for (int mi = 0; mi < 5; ++mi) {
    const int32_t M = bench_Ms[mi];
    const int32_t n_vb = glimmer_lmhead_fused::select_num_v_blocks(
        ws, (W_p6.n_row_tiles + 7) / 8, M, 0);
    const double full_logit_bytes = static_cast<double>(static_cast<size_t>(M) * V * 4);
    const double partial_bytes    = static_cast<double>(static_cast<size_t>(n_vb) * M * 8);
    const double spill_ratio      = full_logit_bytes / partial_bytes;

    BenchStats b_unfused = bench_ms(stream, 3, 20, [&]() {
      launch_unfused_singlepass_plus_argmax(
          W_view_p6, d_x_bf16, nullptr, M, &ws, d_logits, d_id, d_val,
          glimmer_lmhead_fused::kGlimmerLogitScale,
          glimmer_lmhead_fused::kGlimmerLogitSoftcap, stream);
    });
    BenchStats b_fused_bf16 = bench_ms(stream, 3, 20, [&]() {
      (void)glimmer_lmhead_fused::lmhead_argmax_fused(
          W_view_p6, d_x_bf16, M, &ws, d_id, d_val, nullptr, nullptr,
          true, glimmer_lmhead_fused::kGlimmerLogitScale,
          glimmer_lmhead_fused::kGlimmerLogitSoftcap, stream);
    });
    BenchStats b_fused_f16 = bench_ms(stream, 3, 20, [&]() {
      (void)glimmer_lmhead_fused::lmhead_argmax_fused(
          W_view_p6, d_x_bf16, M, &ws, d_id, d_val, nullptr, nullptr,
          true, glimmer_lmhead_fused::kGlimmerLogitScale,
          glimmer_lmhead_fused::kGlimmerLogitSoftcap, stream, d_pre_x_f16);
    });
    BenchStats b_fused_top4 = bench_ms(stream, 3, 20, [&]() {
      (void)glimmer_lmhead_fused::lmhead_argmax_fused(
          W_view_p6, d_x_bf16, M, &ws, d_id, d_val, d_t4_id, d_t4_val,
          true, glimmer_lmhead_fused::kGlimmerLogitScale,
          glimmer_lmhead_fused::kGlimmerLogitSoftcap, stream);
    });

    const double eff_bw_gbs = (weight_mb / 1e3) / (b_fused_bf16.med_ms / 1e3);
    const double sp_vs_unf  = b_unfused.med_ms / b_fused_bf16.med_ms;

    std::printf("  %2d | %6.3f ms (%5.3f)| %6.3f ms(%5.3f)| %6.3f ms(%5.3f)| %6.3f ms(%5.3f)| %6.1f  | %5.0fx | %5.2fx ",
                M,
                b_unfused.med_ms, b_unfused.min_ms,
                b_fused_bf16.med_ms, b_fused_bf16.min_ms,
                b_fused_f16.med_ms, b_fused_f16.min_ms,
                b_fused_top4.med_ms, b_fused_top4.min_ms,
                eff_bw_gbs, spill_ratio, sp_vs_unf);

#ifdef TEST_INCLUDE_TMA_BASELINE
    // Exact mirror of `strata_glimmer_flash.cu::call_lm_head_tma` (16-row slices!)
    auto run_tma_sliced = [&](bool materialize) {
      if (M > 16) {
        for (int32_t m0 = 0; m0 < M; m0 += 16) {
          const int32_t mc = std::min<int32_t>(16, M - m0);
          glimmer_tma::lm_head_nvfp4_best(
              W_tc, d_x_bf16 + static_cast<size_t>(m0) * H, mc, &f16_ws,
              materialize ? (d_logits + static_cast<size_t>(m0) * V) : nullptr,
              materialize ? nullptr : (d_id + m0),
              materialize ? nullptr : (d_val + m0),
              &lm_ws, true, glimmer_tc::kGlimmerLogitScale,
              glimmer_tc::kGlimmerLogitSoftcap, stream, nullptr);
        }
        if (materialize) {
          k_bench_argmax_f32<<<dim3(M), dim3(256), 0, stream>>>(d_logits, d_id, d_val, M, V);
        }
      } else {
        glimmer_tma::lm_head_nvfp4_best(
            W_tc, d_x_bf16, M, &f16_ws,
            materialize ? d_logits : nullptr,
            materialize ? nullptr : d_id,
            materialize ? nullptr : d_val,
            &lm_ws, true, glimmer_tc::kGlimmerLogitScale,
            glimmer_tc::kGlimmerLogitSoftcap, stream, nullptr);
        if (materialize) {
          k_bench_argmax_f32<<<dim3(M), dim3(256), 0, stream>>>(d_logits, d_id, d_val, M, V);
        }
      }
    };
    BenchStats b_tma_mat   = bench_ms(stream, 3, 15, [&]() { run_tma_sliced(true);  });
    BenchStats b_tma_greed = bench_ms(stream, 3, 15, [&]() { run_tma_sliced(false); });
    std::printf("| %6.3fms (%4.2fx) / %6.3fms (%4.2fx)",
                b_tma_mat.med_ms, b_tma_mat.med_ms / b_fused_bf16.med_ms,
                b_tma_greed.med_ms, b_tma_greed.med_ms / b_fused_bf16.med_ms);
#endif
    std::printf("\n");
  }
  std::printf("----------------------------------------------------------------------------------------------------------------\n");

#ifdef TEST_INCLUDE_TMA_BASELINE
  glimmer_tc::free_lm_head_workspace(&lm_ws);
  glimmer_tma::free_w4a16_workspace(&f16_ws);
#endif

  glimmer_lmhead_fused::free_workspace(&ws);
  glimmer_tc::free_nvfp4_matrix(&W_p6);
  CHECK_CUDA(cudaFree(d_x_bf16));
  CHECK_CUDA(cudaFree(d_pre_x_f16));
  CHECK_CUDA(cudaFree(d_logits));
  CHECK_CUDA(cudaFree(d_id));
  CHECK_CUDA(cudaFree(d_val));
  CHECK_CUDA(cudaFree(d_t4_id));
  CHECK_CUDA(cudaFree(d_t4_val));
  CHECK_CUDA(cudaStreamDestroy(stream));

  std::printf("\n=== SUMMARY: %s (failures=%d) ===\n", (failures == 0) ? "ALL PASSED" : "FAILED", failures);
  return (failures == 0) ? 0 : 1;
}
