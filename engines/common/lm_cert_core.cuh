// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// lm_cert_core.cuh — Shared SLMC01 Phase-A & Phase-B Core Primitives
// =============================================================================
// Extracts the verified shared core between Qwen (`strata_lm_cert_skip.cuh`)
// and Glimmer (`strata_glimmer_lm_cert_skip.cuh`) while preserving EXACT
// per-engine rounding semantics, kernel symbols, launch bounds, and 0 B spills:
//   Phase A:
//     - `SlmcHeader` (`SLMC01` 64-byte packed header + static_assert)
//     - `atomicMaxFloat` (byte-identical device CAS helper)
//     - `k_lm_cert_set_cond_if` & `k_lm_cert_set_cond_if_tracked` (internal-
//       linkage `static __global__` kernels guarded behind
//       STRATA_HAS_CUDA_COND_GRAPH so multi-TU inclusion never produces
//       duplicate-symbol linker errors)
//   Phase B:
//     - `fmaf_ru_compat`, `sqrtf_ru_compat`, `compute_perp_norms`,
//       `compute_ub_scalar` (exact IEEE round-to-+inf on CUDA via `__fmaf_ru` /
//       `__fsqrt_ru`, and exact error-free TwoSum / double-square ceiling on
//       host & HIP for CPU simulation tests)
//     - `project_ut_x_smem<R>` & `reduce_x_perp_from_warp_sums<R, ROUND_UP_UB>`
//     - `k_lm_cert_scan_ub_core<R, M_CAP, ROUND_UP_UB, HAS_SOFTCAP, ACCUM_LOCAL_UB>`
//       called by each engine's `__global__` wrapper:
//         * Qwen   : `<32, M_CAP, false, false, true>`  (`fmaf`, `sqrtf`,
//                    `local_ub[M_CAP]`, no softcap)
//         * Glimmer: `<R,  M_CAP, true,  true,  false>` (`__fmaf_ru` + ULP
//                    bump, `__fsqrt_ru`, `sat_raw` softcap guard, NO
//                    `local_ub[]` + `#pragma unroll 1` -> 0 B spills at M=64, R=64)
//
// Zero engine-specific includes; pure host-safe, CUDA-safe, and HIP-safe.
// =============================================================================
#pragma once

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include "strata_gpu_compat.cuh"
#elif defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#include "cuda_cond_graph_compat.cuh"

namespace strata {
namespace lm_cert_core {

static constexpr uint16_t kSlmcVersion     = 1;
static constexpr uint32_t kSlmcFlagPerRowE = 1u << 0;

#pragma pack(push, 1)
struct SlmcHeader {
  char     magic[6];      // "SLMC01"
  uint16_t version;       // 1
  uint32_t vocab;         // V (e.g. 248320 for Qwen, 202048 for Glimmer)
  uint32_t hidden;        // H (e.g. 2048 for Qwen, 6656 for Glimmer)
  uint32_t rank;          // r (32 or 64)
  uint32_t flags;         // bit 0: per-row E_fp16 present
  uint64_t u_off;         // byte offset of U_T: float32[rank, hidden]
  uint64_t c_off;         // byte offset of C:   float16[vocab, rank]
  uint64_t r_off;         // byte offset of R:   float32[vocab]
  uint64_t e_off;         // byte offset of E:   float16[vocab]
  float    eps_ortho;     // strict upper bound on ||I - U^T U||_2 + FP32 norm slack
  float    max_fp16_err;  // global max_v E_v
};
#pragma pack(pop)
static_assert(sizeof(SlmcHeader) == 64, "SlmcHeader must be 64 bytes");

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_LM_CERT_CORE_HD __host__ __device__ __forceinline__
#else
#define STRATA_LM_CERT_CORE_HD inline
#endif

STRATA_LM_CERT_CORE_HD float fmaf_compat(float a, float b, float c) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return fmaf(a, b, c);
#else
  return std::fmaf(a, b, c);
#endif
}

STRATA_LM_CERT_CORE_HD float fabsf_compat(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return fabsf(x);
#else
  return std::fabs(x);
#endif
}

STRATA_LM_CERT_CORE_HD float fmax0_compat(float x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return fmaxf(0.0f, x);
#else
  return (x > 0.0f) ? x : 0.0f;
#endif
}

// Exact IEEE-754 binary32 round-to-+infinity FMA:
//   - CUDA device: single-instruction `__fmaf_ru` (`fma.rp.f32`).
//   - Host / HIP : exact TwoProd (48 <= 53 mantissa bits in binary64) +
//                  Knuth TwoSum residual -> exact ceiling without `-frounding-math`.
STRATA_LM_CERT_CORE_HD float fmaf_ru_compat(float a, float b, float c) {
#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
  return __fmaf_ru(a, b, c);
#elif defined(__HIP_DEVICE_COMPILE__)
  const double p  = static_cast<double>(a) * static_cast<double>(b);
  const double cd = static_cast<double>(c);
  const double s  = p + cd;
  if (!isfinite(s)) return static_cast<float>(s);
  const double v   = s - p;
  const double err = (p - (s - v)) + (cd - v);
  if (s < -static_cast<double>(FLT_MAX)) return -FLT_MAX;
  float f = static_cast<float>(s);
  if (!isfinite(f)) return (f < 0.0f) ? -FLT_MAX : f;
  const double rem = (s - static_cast<double>(f)) + err;
  if (rem > 0.0) f = nextafterf(f, __int_as_float(0x7F800000));
  return f;
#else
  const double p  = static_cast<double>(a) * static_cast<double>(b);
  const double cd = static_cast<double>(c);
  const double s  = p + cd;
  if (!std::isfinite(s)) return static_cast<float>(s);
  const double v   = s - p;
  const double err = (p - (s - v)) + (cd - v);
  constexpr float kFltMax = std::numeric_limits<float>::max();
  if (s < -static_cast<double>(kFltMax)) return -kFltMax;
  float f = static_cast<float>(s);
  if (!std::isfinite(f)) return (f < 0.0f) ? -kFltMax : f;
  const double rem = (s - static_cast<double>(f)) + err;
  if (rem > 0.0) f = std::nextafter(f, std::numeric_limits<float>::infinity());
  return f;
#endif
}

// Exact IEEE-754 binary32 round-to-+infinity sqrt:
//   - CUDA device: single-instruction `__fsqrt_ru` (`sqrt.rp.f32`).
//   - Host / HIP : double(f)*double(f) is exact (48 <= 53 mantissa bits).
STRATA_LM_CERT_CORE_HD float sqrtf_ru_compat(float x) {
#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
  return __fsqrt_ru(x);
#elif defined(__HIP_DEVICE_COMPILE__)
  if (x <= 0.0f || !isfinite(x)) return sqrtf(x);
  const double xd = static_cast<double>(x);
  float f = static_cast<float>(sqrt(xd));
  if (static_cast<double>(f) * static_cast<double>(f) < xd && isfinite(f)) {
    f = nextafterf(f, __int_as_float(0x7F800000));
  }
  return f;
#else
  if (x <= 0.0f || !std::isfinite(x)) return std::sqrt(x);
  const double xd = static_cast<double>(x);
  float f = static_cast<float>(std::sqrt(xd));
  if (static_cast<double>(f) * static_cast<double>(f) < xd && std::isfinite(f)) {
    f = std::nextafter(f, std::numeric_limits<float>::infinity());
  }
  return f;
#endif
}

template <bool ROUND_UP_UB>
STRATA_LM_CERT_CORE_HD void compute_perp_norms(
    float x2, float p2, float eps_ortho, float& out_x_norm, float& out_x_perp) {
  const float x2_c    = fmax0_compat(x2);
  const float perp_sq = fmax0_compat(x2 - p2) + eps_ortho * x2;
  const float perp_c  = fmax0_compat(perp_sq);
  if constexpr (ROUND_UP_UB) {
    out_x_norm = sqrtf_ru_compat(x2_c);
    out_x_perp = sqrtf_ru_compat(perp_c);
  } else {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    out_x_norm = sqrtf(x2_c);
    out_x_perp = sqrtf(perp_c);
#else
    out_x_norm = std::sqrt(x2_c);
    out_x_perp = std::sqrt(perp_c);
#endif
  }
}

template <bool ROUND_UP_UB>
STRATA_LM_CERT_CORE_HD float compute_ub_scalar(
    float d, float r_v, float xperp, float e_v, float xnorm) {
  if constexpr (ROUND_UP_UB) {
    const float ub0 = fmaf_ru_compat(e_v, xnorm, d);
    const float ub1 = fmaf_ru_compat(r_v, xperp, ub0);
    return ub1 + fmaf_compat(1e-6f, fabsf_compat(ub1), 1e-6f);
  } else {
    return fmaf_compat(r_v, xperp, fmaf_compat(e_v, xnorm, d));
  }
}

#undef STRATA_LM_CERT_CORE_HD

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
  int32_t* addr_i = reinterpret_cast<int32_t*>(addr);
  int32_t old = *addr_i;
  while (true) {
    const float old_f = __int_as_float(old);
    if (old_f >= val) break;
    const int32_t desired = __float_as_int(val);
    const int32_t prev = atomicCAS(addr_i, old, desired);
    if (prev == old) break;
    old = prev;
  }
}

// Shared Stage-1 projection p = U_T @ s_x across 8 warps with coalesced float4 loads.
template <int R>
__device__ __forceinline__ void project_ut_x_smem(
    const float* __restrict__ d_U_T,
    int32_t hidden,
    const float* __restrict__ s_x,
    int m, int wid, int lane,
    float* __restrict__ s_p_buf,
    float* __restrict__ d_p) {
  const int n_f4 = hidden >> 2;
  for (int r = wid; r < R; r += 8) {
    const float4* u_row = reinterpret_cast<const float4*>(d_U_T + static_cast<size_t>(r) * hidden);
    const float4* x_row = reinterpret_cast<const float4*>(s_x);
    float acc = 0.0f;
    for (int i = lane; i < n_f4; i += 32) {
      const float4 u4 = __ldg(u_row + i);
      const float4 x4 = x_row[i];
      acc = fmaf(u4.x, x4.x, acc);
      acc = fmaf(u4.y, x4.y, acc);
      acc = fmaf(u4.z, x4.z, acc);
      acc = fmaf(u4.w, x4.w, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
      s_p_buf[r] = acc;
      d_p[static_cast<size_t>(m) * R + r] = acc;
    }
  }
}

// Shared Stage-1 tid==0 norm reduction preserving Qwen `sqrtf` vs Glimmer `__fsqrt_ru`.
template <int R, bool ROUND_UP_UB>
__device__ __forceinline__ void reduce_x_perp_from_warp_sums(
    const float (&s_x2_warp)[8],
    const float (&s_p_buf)[R],
    float eps_ortho,
    float& out_x_norm,
    float& out_x_perp) {
  float x2 = 0.0f;
  #pragma unroll
  for (int w = 0; w < 8; ++w) x2 += s_x2_warp[w];
  float p2 = 0.0f;
  if constexpr (R <= 32) {
    #pragma unroll
    for (int r = 0; r < R; ++r) p2 = fmaf(s_p_buf[r], s_p_buf[r], p2);
  } else {
    for (int r = 0; r < R; ++r) p2 = fmaf(s_p_buf[r], s_p_buf[r], p2);
  }
  compute_perp_norms<ROUND_UP_UB>(x2, p2, eps_ortho, out_x_norm, out_x_perp);
}

template <int R, int ROWS_PER_WARP>
__device__ __forceinline__ void scan_ub_load_row_slice(
    const __half* __restrict__ d_C,
    const float*  __restrict__ d_R,
    const __half* __restrict__ d_E,
    float max_fp16_err,
    int32_t vocab,
    int warp_v0, int v, bool valid, int lane, int sub_row, int k_base,
    float2& f0, float2& f1, float2& f2, float2& f3,
    float& r_v, float& e_v) {
  uint4 c_raw = make_uint4(0u, 0u, 0u, 0u);
  if (valid) {
    c_raw = __ldg(reinterpret_cast<const uint4*>(
        d_C + static_cast<size_t>(v) * R + k_base));
  }
  const __half2* ch2 = reinterpret_cast<const __half2*>(&c_raw);
  f0 = __half22float2(ch2[0]);
  f1 = __half22float2(ch2[1]);
  f2 = __half22float2(ch2[2]);
  f3 = __half22float2(ch2[3]);

  float r_load = 0.0f;
  float e_load = max_fp16_err;
  if (lane < ROWS_PER_WARP) {
    const int vr = warp_v0 + lane;
    if (vr < vocab) {
      r_load = __ldg(d_R + vr);
      if (d_E != nullptr) e_load = __half2float(__ldg(d_E + vr));
    }
  }
  r_v = __shfl_sync(0xFFFFFFFFu, r_load, sub_row);
  e_v = __shfl_sync(0xFFFFFFFFu, e_load, sub_row);
}

template <int R>
__device__ __forceinline__ float scan_ub_dot_m(
    const float2& f0, const float2& f1, const float2& f2, const float2& f3,
    const float* __restrict__ pm) {
  float d = fmaf(f0.x, pm[0], f0.y * pm[1]);
  d = fmaf(f1.x, pm[2], d);
  d = fmaf(f1.y, pm[3], d);
  d = fmaf(f2.x, pm[4], d);
  d = fmaf(f2.y, pm[5], d);
  d = fmaf(f3.x, pm[6], d);
  d = fmaf(f3.y, pm[7], d);
  if constexpr (R == 64) d += __shfl_xor_sync(0xFFFFFFFFu, d, 4);
  d += __shfl_xor_sync(0xFFFFFFFFu, d, 2);
  d += __shfl_xor_sync(0xFFFFFFFFu, d, 1);
  return d;
}

// Parameterized Stage-2 Upper-Bound Scan Core (called by engine __global__ wrappers
// so external kernel names, launch bounds, exact rounding, and 0 B spills stay intact).
template <int R, int M_CAP, bool ROUND_UP_UB, bool HAS_SOFTCAP, bool ACCUM_LOCAL_UB>
__device__ __forceinline__ void k_lm_cert_scan_ub_core(
    const __half*  __restrict__ d_C,
    const float*   __restrict__ d_R,
    const __half*  __restrict__ d_E,
    float max_fp16_err,
    int32_t vocab,
    const float*   __restrict__ d_p,
    const float*   __restrict__ d_x_norm,
    const float*   __restrict__ d_x_perp_norm,
    const int32_t* __restrict__ d_seed_tok,
    const float*   __restrict__ d_seed_val,
    int32_t M,
    int32_t max_cands,
    float pre_tanh_scale,
    float*         __restrict__ d_ub_max,
    int32_t*       __restrict__ d_cand_ids,
    int32_t*       __restrict__ d_n_cands) {
  static_assert(R == 32 || R == 64, "k_lm_cert_scan_ub_core supports R=32 or R=64");
  if (M <= 0 || M > M_CAP) return;

  constexpr int WARPS           = 4;
  constexpr int THREADS_PER_ROW = (R == 32) ? 4 : 8;
  constexpr int ROWS_PER_WARP   = 32 / THREADS_PER_ROW;
  constexpr int ROWS_PER_CTA    = WARPS * ROWS_PER_WARP;

  __shared__ float   s_p[M_CAP][R];
  __shared__ float   s_xnorm[M_CAP];
  __shared__ float   s_xperp[M_CAP];
  __shared__ float   s_thresh[M_CAP];
  __shared__ int32_t s_seed_tok[M_CAP];
  __shared__ int32_t s_overflow[M_CAP];
  __shared__ float   s_red_ub[WARPS][M_CAP];

  const int tid     = static_cast<int>(threadIdx.x);
  const int wid     = tid >> 5;
  const int lane    = tid & 31;
  const int sub_row = lane / THREADS_PER_ROW;
  const int t_lane  = lane & (THREADS_PER_ROW - 1);
  const int k_base  = t_lane << 3;

  const float sat_raw = (HAS_SOFTCAP && pre_tanh_scale > 0.0f)
      ? (8.5f / pre_tanh_scale)
      : 1e30f;

  for (int idx = tid; idx < M * R; idx += 128) {
    s_p[idx / R][idx % R] = __ldg(d_p + idx);
  }
  if (tid < M) {
    s_xnorm[tid]    = __ldg(d_x_norm + tid);
    s_xperp[tid]    = __ldg(d_x_perp_norm + tid);
    const float sv  = __ldg(d_seed_val + tid);
    if constexpr (HAS_SOFTCAP) {
      s_thresh[tid] = fminf(sv, sat_raw);
    } else {
      s_thresh[tid] = sv;
    }
    s_seed_tok[tid] = __ldg(d_seed_tok + tid);
    if constexpr (ROUND_UP_UB) {
      s_overflow[tid] = (s_seed_tok[tid] < 0) ? 1 : 0;
    } else {
      s_overflow[tid] = 0;
    }
  }
  if constexpr (!ACCUM_LOCAL_UB) {
    for (int idx = tid; idx < WARPS * M; idx += 128) {
      s_red_ub[idx / M][idx % M] = -1e30f;
    }
  }
  __syncthreads();

  const int n_steps = (vocab + ROWS_PER_CTA - 1) / ROWS_PER_CTA;

  if constexpr (ACCUM_LOCAL_UB) {
    float local_ub[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) local_ub[m] = -1e30f;

    for (int step = static_cast<int>(blockIdx.x); step < n_steps; step += static_cast<int>(gridDim.x)) {
      const int warp_v0 = step * ROWS_PER_CTA + wid * ROWS_PER_WARP;
      const int v       = warp_v0 + sub_row;
      const bool valid  = (v < vocab);

      float2 f0, f1, f2, f3;
      float r_v = 0.0f, e_v = 0.0f;
      scan_ub_load_row_slice<R, ROWS_PER_WARP>(
          d_C, d_R, d_E, max_fp16_err, vocab,
          warp_v0, v, valid, lane, sub_row, k_base,
          f0, f1, f2, f3, r_v, e_v);

      #pragma unroll
      for (int m = 0; m < M_CAP; ++m) {
        if (m >= M) break;
        const float d = scan_ub_dot_m<R>(f0, f1, f2, f3, s_p[m] + k_base);
        if (t_lane == 0 && valid && v != s_seed_tok[m]) {
          const float ub = compute_ub_scalar<ROUND_UP_UB>(d, r_v, s_xperp[m], e_v, s_xnorm[m]);
          if (ub > local_ub[m]) local_ub[m] = ub;
          if (ub >= s_thresh[m]) {
            if (!s_overflow[m]) {
              const int slot = atomicAdd(&d_n_cands[m], 1);
              if (slot < max_cands) {
                d_cand_ids[static_cast<size_t>(m) * max_cands + slot] = v;
              } else {
                s_overflow[m] = 1;
              }
            }
          }
        }
      }
    }

    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
      if (m >= M) break;
      float u = (t_lane == 0) ? local_ub[m] : -1e30f;
      #pragma unroll
      for (int off = 16; off >= THREADS_PER_ROW; off >>= 1) {
        const float ou = __shfl_down_sync(0xFFFFFFFFu, u, off);
        if (ou > u) u = ou;
      }
      if (lane == 0) s_red_ub[wid][m] = u;
    }
    __syncthreads();

    if (tid < M && d_ub_max != nullptr) {
      float u = s_red_ub[0][tid];
      #pragma unroll
      for (int w = 1; w < WARPS; ++w) {
        if (s_red_ub[w][tid] > u) u = s_red_ub[w][tid];
      }
      atomicMaxFloat(&d_ub_max[tid], u);
    }
  } else {
    const bool track_ub = (d_ub_max != nullptr);

    for (int step = static_cast<int>(blockIdx.x); step < n_steps; step += static_cast<int>(gridDim.x)) {
      const int warp_v0 = step * ROWS_PER_CTA + wid * ROWS_PER_WARP;
      const int v       = warp_v0 + sub_row;
      const bool valid  = (v < vocab);

      float2 f0, f1, f2, f3;
      float r_v = 0.0f, e_v = 0.0f;
      scan_ub_load_row_slice<R, ROWS_PER_WARP>(
          d_C, d_R, d_E, max_fp16_err, vocab,
          warp_v0, v, valid, lane, sub_row, k_base,
          f0, f1, f2, f3, r_v, e_v);

      #pragma unroll 1
      for (int m = 0; m < M; ++m) {
        const float d = scan_ub_dot_m<R>(f0, f1, f2, f3, s_p[m] + k_base);

        float ub_lane = -1e30f;
        if (t_lane == 0 && valid && v != s_seed_tok[m]) {
          const float ub = compute_ub_scalar<ROUND_UP_UB>(d, r_v, s_xperp[m], e_v, s_xnorm[m]);
          ub_lane = ub;
          if (ub >= s_thresh[m]) {
            if (!s_overflow[m]) {
              const int slot = atomicAdd(&d_n_cands[m], 1);
              if (slot < max_cands) {
                d_cand_ids[static_cast<size_t>(m) * max_cands + slot] = v;
              } else {
                s_overflow[m] = 1;
              }
            }
          }
        }
        if (track_ub) {
          #pragma unroll
          for (int off = 16; off >= THREADS_PER_ROW; off >>= 1) {
            const float ou = __shfl_down_sync(0xFFFFFFFFu, ub_lane, off);
            if (ou > ub_lane) ub_lane = ou;
          }
          if (lane == 0 && ub_lane > s_red_ub[wid][m]) {
            s_red_ub[wid][m] = ub_lane;
          }
        }
      }
    }

    if (track_ub) {
      __syncthreads();
      if (tid < M) {
        float u = s_red_ub[0][tid];
        #pragma unroll
        for (int w = 1; w < WARPS; ++w) {
          if (s_red_ub[w][tid] > u) u = s_red_ub[w][tid];
        }
        atomicMaxFloat(&d_ub_max[tid], u);
      }
    }
  }
}
#endif  // defined(__CUDACC__) || defined(__HIPCC__)

#if STRATA_HAS_CUDA_COND_GRAPH
static __global__ __launch_bounds__(32)
void k_lm_cert_set_cond_if(
    const int32_t* __restrict__          d_run_full,
    ::strata::cuda_cond_graph::CondHandle_t h_run_full_lm) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const unsigned int run_full =
        (d_run_full == nullptr || __ldg(d_run_full) != 0) ? 1u : 0u;
    if (h_run_full_lm != 0) {
      cudaGraphSetConditional(h_run_full_lm, run_full);
    }
  }
}

static __global__ __launch_bounds__(32)
void k_lm_cert_set_cond_if_tracked(
    const int32_t* __restrict__          d_run_full,
    ::strata::cuda_cond_graph::CondHandle_t h_run_full_lm,
    uint64_t* __restrict__               d_stat_calls,
    uint64_t* __restrict__               d_stat_skips) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const unsigned int run_full =
        (d_run_full == nullptr || __ldg(d_run_full) != 0) ? 1u : 0u;
    if (d_stat_calls != nullptr) *d_stat_calls += 1ULL;
    if (d_stat_skips != nullptr && run_full == 0u) *d_stat_skips += 1ULL;
    if (h_run_full_lm != 0) {
      cudaGraphSetConditional(h_run_full_lm, run_full);
    }
  }
}
#endif  // STRATA_HAS_CUDA_COND_GRAPH

}  // namespace lm_cert_core
}  // namespace strata
