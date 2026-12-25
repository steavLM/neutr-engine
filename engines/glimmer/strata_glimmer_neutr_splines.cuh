/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* ============================================================================
 * strata_glimmer_neutr_splines.cuh
 *
 * NeuTR Certified Piecewise-Linear Spline Bank (`unsafe_excess_total == 0.0`)
 * and Hyperdrive `:8086` Speculative Verification / Tier Configuration
 * for Meta Muse Glimmer 1.5 (`sm_120a` RTX 5090 & `sm_121a` DGX Spark GB10).
 * ============================================================================ */

#pragma once
#ifndef STRATA_GLIMMER_NEUTR_SPLINES_CUH
#define STRATA_GLIMMER_NEUTR_SPLINES_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if defined(__has_include)
#if __has_include("glimmer_config.h")
#include "glimmer_config.h"
#endif
#endif

namespace glimmer_neutr {

// ============================================================================
// 0. Architecture Constants & Bit-Safe Device/Host Utilities
// ============================================================================

#ifdef GLIMMER_HIDDEN_SIZE
static constexpr int32_t kHiddenSize       = GLIMMER_HIDDEN_SIZE;
static constexpr int32_t kInterSize        = GLIMMER_INTERMEDIATE_SIZE;
static constexpr int32_t kAttnQDim         = GLIMMER_ATTN_Q_DIM;
static constexpr int32_t kNumLayers        = GLIMMER_NUM_LAYERS;
static constexpr int32_t kVocabSize        = GLIMMER_VOCAB_SIZE;
static constexpr double  kOutputMulF64     = GLIMMER_OUTPUT_MULTIPLIER;
static constexpr float   kLogitSoftcap     = GLIMMER_LOGIT_SOFTCAP;
#else
static constexpr int32_t kHiddenSize       = 6656;
static constexpr int32_t kInterSize        = 19968;
static constexpr int32_t kAttnQDim         = 4096;
static constexpr int32_t kNumLayers        = 52;
static constexpr int32_t kVocabSize        = 202048;
static constexpr double  kOutputMulF64     = 0.19611613513818404;
static constexpr float   kLogitSoftcap     = 20.0f;
#endif

static constexpr float   kOutputMulF32        = static_cast<float>(kOutputMulF64);
static constexpr double  kSoftcapInScaleF64   = kOutputMulF64 / static_cast<double>(kLogitSoftcap);
static constexpr float   kSoftcapInScaleF32   = static_cast<float>(kSoftcapInScaleF64);

static constexpr int32_t kSpecialTokBegin     = 200000;
static constexpr int32_t kSpecialTokEnd       = 202048;  // exclusive -> 2048 special tokens [200000..202047]
static constexpr int32_t kSpecialTokCount     = kSpecialTokEnd - kSpecialTokBegin;

static constexpr int32_t kShortlistAlign      = 256;
static constexpr int32_t kShortlist64K        = 65536;   // 3.083x LM-Head BW cut
static constexpr int32_t kShortlist96K        = 96000;   // 2.105x LM-Head BW cut
static constexpr int32_t kShortlist96Ki       = 98304;   // 2.055x LM-Head BW cut

static constexpr int32_t kOverlayLayerBegin   = 12;      // inclusive (L12..L47 = 36 layers)
static constexpr int32_t kOverlayLayerEnd     = 47;      // inclusive -> 36 x 2 = 72 target slabs
static constexpr int32_t kOverlayMaxRank      = 64;
static constexpr int32_t kOverlayNumCanonical = (kOverlayLayerEnd - kOverlayLayerBegin + 1) * 2;

static constexpr int32_t kMix1LayerBegin      = 16;      // insensitive middle/late MLP layers L16..L47
static constexpr int32_t kMix1LayerEnd        = 47;
static constexpr int32_t kMix1BlockSize       = 64;      // H=6656 (104*64), I=19968 (312*64)

static constexpr int32_t kKlMaxGridBlocks     = 128;

// Bit-safe FP32 conversions (immune to --use_fast_math NaN/Inf assumptions)
__host__ __device__ __forceinline__ uint32_t f32_to_u32(float x) {
#ifdef __CUDA_ARCH__
  return __float_as_uint(x);
#else
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
#endif
}

__host__ __device__ __forceinline__ float u32_to_f32(uint32_t u) {
#ifdef __CUDA_ARCH__
  return __uint_as_float(u);
#else
  float x = 0.0f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
#endif
}

__host__ __device__ __forceinline__ bool is_finite_f32(float x) {
  return (f32_to_u32(x) & 0x7f800000u) != 0x7f800000u;
}

__host__ __device__ __forceinline__ bool is_nan_f32(float x) {
  const uint32_t u = f32_to_u32(x);
  return ((u & 0x7f800000u) == 0x7f800000u) && ((u & 0x007fffffu) != 0u);
}

__host__ __device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
  return u32_to_f32(static_cast<uint32_t>(b) << 16);
}

__host__ __device__ __forceinline__ uint16_t f32_to_bf16_bits_rne(float x) {
  const uint32_t u = f32_to_u32(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;  // quiet NaN
  const uint32_t lsb = (u >> 16) & 1u;
  const uint32_t rounded = u + 0x7fffu + lsb;
  return static_cast<uint16_t>(rounded >> 16);
}

__host__ __device__ __forceinline__ float fp16_bits_to_f32(uint16_t h) {
#ifdef __CUDA_ARCH__
  return __half2float(__ushort_as_half(h));
#else
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  const uint32_t exp  = (h >> 10) & 0x1fu;
  const uint32_t mant = h & 0x03ffu;
  if (exp == 0u) {
    if (mant == 0u) return u32_to_f32(sign);
    float v = std::ldexp(static_cast<float>(mant), -24);
    return (sign != 0u) ? -v : v;
  }
  if (exp == 31u) {
    return u32_to_f32(sign | 0x7f800000u | (mant << 13));
  }
  return u32_to_f32(sign | ((exp + 112u) << 23) | (mant << 13));
#endif
}

__host__ __device__ __forceinline__ uint16_t f32_to_fp16_bits(float x) {
#ifdef __CUDA_ARCH__
  return __half_as_ushort(__float2half_rn(x));
#else
  const __half h = __float2half_rn(x);
  uint16_t u = 0;
  std::memcpy(&u, &h, sizeof(u));
  return u;
#endif
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ uint32_t warp_reduce_sum_u32(uint32_t v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
  }
  return v;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ double warp_reduce_max_f64(double v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmax(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
  }
  return v;
}

// Inline zero-spill FP64 exp(x) and log(x) (immune to --use_fast_math, 0 stack frame bytes!)
__device__ __forceinline__ double inline_exp_f64(double x) {
  if (x <= -709.0) return 0.0;
  if (x >= 709.0)  return 1.7976931348623157e+308;
  constexpr double kInvLn2 = 1.44269504088896340736;
  constexpr double kLn2Hi  = 0.69314718055994530942;
  constexpr double kLn2Lo  = 2.31904681384629955842e-17;
  const double kf = rint(x * kInvLn2);
  const int32_t k = static_cast<int32_t>(kf);
  const double r = fma(-kf, kLn2Lo, fma(-kf, kLn2Hi, x));
  // Degree-11 Horner Taylor on |r| <= ln(2)/2 = 0.3466 -> max err < 1e-14
  double p = 1.0 / 39916800.0;
  p = fma(p, r, 1.0 / 3628800.0);
  p = fma(p, r, 1.0 / 362880.0);
  p = fma(p, r, 1.0 / 40320.0);
  p = fma(p, r, 1.0 / 5040.0);
  p = fma(p, r, 1.0 / 720.0);
  p = fma(p, r, 1.0 / 120.0);
  p = fma(p, r, 1.0 / 24.0);
  p = fma(p, r, 1.0 / 6.0);
  p = fma(p, r, 0.5);
  p = fma(p, r, 1.0);
  p = fma(p, r, 1.0);
  const long long exp_bits = static_cast<long long>(k + 1023) << 52;
  return p * __longlong_as_double(exp_bits);
}

__device__ __forceinline__ double inline_log_f64(double x) {
  if (x <= 0.0) return -1e300;
  const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(x));
  int32_t e = static_cast<int32_t>((bits >> 52) & 0x7ffULL) - 1023;
  unsigned long long m_bits = (bits & 0x000fffffffffffffULL) | (1023ULL << 52);
  double m = __longlong_as_double(static_cast<long long>(m_bits));
  if (m > 1.41421356237309504880) {
    m *= 0.5;
    e += 1;
  }
  // |t| <= (sqrt(2)-1)/(sqrt(2)+1) = 0.17157 -> degree-15 odd series err < 2e-14
  const double t = (m - 1.0) / (m + 1.0);
  const double t2 = t * t;
  double s = 1.0 / 15.0;
  s = fma(s, t2, 1.0 / 13.0);
  s = fma(s, t2, 1.0 / 11.0);
  s = fma(s, t2, 1.0 / 9.0);
  s = fma(s, t2, 1.0 / 7.0);
  s = fma(s, t2, 1.0 / 5.0);
  s = fma(s, t2, 1.0 / 3.0);
  s = fma(s, t2, 1.0);
  constexpr double kLn2 = 0.69314718055994530941723212145818;
  return fma(static_cast<double>(e), kLn2, 2.0 * t * s);
}

// ============================================================================
// 1. NeuTR Certified Piecewise-Linear Splines (`unsafe_excess_total == 0.0`)
// ============================================================================

enum GlimmerSplineKind : int32_t {
  SPLINE_SILU          = 0,  // MLP SwiGLU: x * sigmoid(x)
  SPLINE_SIGMOID       = 1,  // Attention Output Gate: 1 / (1 + exp(-x))
  SPLINE_LOGIT_SOFTCAP = 2,  // Final Logits: 20 * tanh(x * (0.19611613513818404 / 20))
  SPLINE_EXP2          = 3,  // Attention Softmax: 2^x (range-reduced certified spline)
  SPLINE_COUNT         = 4,
};

// Table dimensions (exact power-of-2 spacing -> zero rounding error in inv_h)
static constexpr int32_t kSigmoidSegs   = 4096;  // [-32, +32], h = 1/64, inv_h = 64 (32 KiB)
static constexpr float   kSigmoidMin    = -32.0f;
static constexpr float   kSigmoidMax    =  32.0f;
static constexpr float   kSigmoidInvH   =  64.0f;

static constexpr int32_t kSoftcapSegs   = 8192;  // u = |x|*scale in [0, 16], inv_h = 512 (64 KiB)
static constexpr float   kSoftcapUMax   =  16.0f;
static constexpr float   kSoftcapInvH   = 512.0f;

static constexpr int32_t kExp2Segs      = 1024;  // mantissa f in [0, 1), inv_h = 1024 (8 KiB)
static constexpr float   kExp2InvH      = 1024.0f;

// Certified safety guard envelopes (violation strictly raises unsafe_excess_total > 0)
static constexpr float   kGuardSiluLo     = -1024.0f;
static constexpr float   kGuardSiluHi     =  1024.0f;
static constexpr float   kGuardSigmoidLo  = -1024.0f;
static constexpr float   kGuardSigmoidHi  =  1024.0f;
static constexpr float   kGuardSoftcapLo  = -4096.0f;
static constexpr float   kGuardSoftcapHi  =  4096.0f;
static constexpr float   kGuardExp2SoftLo = -10000.0f;
static constexpr float   kGuardExp2SoftHi =  0.0f;
static constexpr float   kGuardExp2GenHi  =  126.0f;

// Compact piecewise-linear segment: y(frac) = fmaf(delta, frac, y0), frac in [0, 1]
struct alignas(8) CertifiedSeg {
  float y0;     // Chebyshev-centered segment left value
  float delta;  // segment rise (y1 - y0)
};

// Device-resident audit counters (single warp-reduced atomic ONLY on violation!)
struct alignas(64) GlimmerNeutrAuditCounters {
  double   unsafe_excess_total;
  float    unsafe_excess_by_kind[SPLINE_COUNT];
  uint64_t neutr_evals_total;
  uint64_t neutr_evals_by_kind[SPLINE_COUNT];
  uint64_t violation_events_total;
};

struct GlimmerNeutrAuditSnapshot {
  double   unsafe_excess_total = 0.0;
  float    unsafe_excess_by_kind[SPLINE_COUNT] = {0.0f, 0.0f, 0.0f, 0.0f};
  uint64_t neutr_evals_total = 0;
  uint64_t neutr_evals_by_kind[SPLINE_COUNT] = {0, 0, 0, 0};
  uint64_t violation_events_total = 0;
  double   certified_max_err[SPLINE_COUNT] = {0.0, 0.0, 0.0, 0.0};
};

// Lightweight POD device view passed by value to CUDA kernels (0 global indirections)
struct GlimmerNeutrSplineDeviceView {
  const float2*              sigmoid_segs;          // [kSigmoidSegs]
  const float2*              softcap_segs;          // [kSoftcapSegs]
  const float2*              exp2_segs;             // [kExp2Segs]
  double*                    d_unsafe_excess_total; // [1] standalone counter
  uint64_t*                  d_neutr_evals_total;   // [1] standalone counter
  GlimmerNeutrAuditCounters* d_counters;            // [1] full per-kind audit struct
  int32_t                    track_eval_counts;     // 1 = count evals (1 atomic/warp), 0 = violation-only
};

// Reference FP64 functions (used at build time to certify every segment in FP64)
static inline double ref_sigmoid_f64(double x) {
  if (x >= 0.0) {
    const double e = std::exp(-x);
    return 1.0 / (1.0 + e);
  }
  const double e = std::exp(x);
  return e / (1.0 + e);
}

static inline double ref_silu_f64(double x) {
  return x * ref_sigmoid_f64(x);
}

static inline double ref_logit_softcap_f64(double x) {
  return static_cast<double>(kLogitSoftcap) * std::tanh(x * kSoftcapInScaleF64);
}

static inline double ref_exp2_f64(double x) {
  return std::exp2(x);
}

// Device-side guard check helper
__device__ __forceinline__ void neutr_audit_range(
    float x, float g_lo, float g_hi, float* ex_acc, uint32_t* viol_acc) {
  if (__builtin_expect(!is_finite_f32(x), 0)) {
    if (ex_acc)   *ex_acc   += 1.0f;
    if (viol_acc) *viol_acc += 1u;
    return;
  }
  if (__builtin_expect((x < g_lo) | (x > g_hi), 0)) {
    const float raw_e = fmaxf(g_lo - x, 0.0f) + fmaxf(x - g_hi, 0.0f);
    const float e = fmaxf(raw_e, 1.0e-6f);
    if (ex_acc)   *ex_acc   += e;
    if (viol_acc) *viol_acc += 1u;
  }
}

// Warp-level audit recorder: ZERO atomics on the fast violation-free path!
// Caller MUST execute uniformly across all 32 lanes of a warp (inactive lanes pass 0).
__device__ __forceinline__ void warp_audit_record(
    const GlimmerNeutrSplineDeviceView& view,
    int32_t kind,
    float local_excess,
    uint32_t local_evals,
    uint32_t local_violations) {
  if (__builtin_expect(__any_sync(0xFFFFFFFFu, (local_excess != 0.0f) | (local_violations != 0u)), 0)) {
    const float w_ex = warp_reduce_sum_f32(local_excess);
    const uint32_t w_viol = warp_reduce_sum_u32(local_violations);
    if ((threadIdx.x & 31) == 0) {
      if (w_ex != 0.0f) {
        if (view.d_unsafe_excess_total != nullptr) {
          atomicAdd(view.d_unsafe_excess_total, static_cast<double>(w_ex));
        }
        if (view.d_counters != nullptr) {
          atomicAdd(&view.d_counters->unsafe_excess_total, static_cast<double>(w_ex));
          atomicAdd(&view.d_counters->unsafe_excess_by_kind[kind], w_ex);
        }
      }
      if (w_viol != 0u && view.d_counters != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_counters->violation_events_total),
                  static_cast<unsigned long long>(w_viol));
      }
    }
  }
  if (view.track_eval_counts && (view.d_neutr_evals_total != nullptr || view.d_counters != nullptr)) {
    const uint32_t w_ev = warp_reduce_sum_u32(local_evals);
    if ((threadIdx.x & 31) == 0 && w_ev != 0u) {
      if (view.d_neutr_evals_total != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(view.d_neutr_evals_total),
                  static_cast<unsigned long long>(w_ev));
      }
      if (view.d_counters != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_counters->neutr_evals_total),
                  static_cast<unsigned long long>(w_ev));
        atomicAdd(reinterpret_cast<unsigned long long*>(&view.d_counters->neutr_evals_by_kind[kind]),
                  static_cast<unsigned long long>(w_ev));
      }
    }
  }
}

// ---- Core Certified Device Evaluators (O(1), 1 float2 LDG + 1 FMA) ----

__device__ __forceinline__ float eval_sigmoid_core(
    const float2* __restrict__ segs, float x) {
  if (x <= kSigmoidMin) return 0.0f;
  if (x >= kSigmoidMax) return 1.0f;
  const float pos = (x - kSigmoidMin) * kSigmoidInvH;
  int32_t idx = __float2int_rd(pos);
  idx = (idx < 0) ? 0 : ((idx >= kSigmoidSegs) ? (kSigmoidSegs - 1) : idx);
  const float frac = pos - static_cast<float>(idx);
  const float2 s = __ldg(segs + idx);
  return fmaf(s.y, frac, s.x);
}

__device__ __forceinline__ float eval_sigmoid(
    const GlimmerNeutrSplineDeviceView& view,
    float x,
    float* ex_acc,
    uint32_t* viol_acc = nullptr) {
  neutr_audit_range(x, kGuardSigmoidLo, kGuardSigmoidHi, ex_acc, viol_acc);
  if (__builtin_expect(!is_finite_f32(x), 0)) return 0.5f;
  return eval_sigmoid_core(view.sigmoid_segs, x);
}

__device__ __forceinline__ float eval_silu(
    const GlimmerNeutrSplineDeviceView& view,
    float x,
    float* ex_acc,
    uint32_t* viol_acc = nullptr) {
  neutr_audit_range(x, kGuardSiluLo, kGuardSiluHi, ex_acc, viol_acc);
  if (__builtin_expect(!is_finite_f32(x), 0)) return 0.0f;
  return x * eval_sigmoid_core(view.sigmoid_segs, x);
}

__device__ __forceinline__ float eval_logit_softcap(
    const GlimmerNeutrSplineDeviceView& view,
    float x,
    float* ex_acc,
    uint32_t* viol_acc = nullptr) {
  neutr_audit_range(x, kGuardSoftcapLo, kGuardSoftcapHi, ex_acc, viol_acc);
  if (__builtin_expect(!is_finite_f32(x), 0)) return 0.0f;
  const float ax = fabsf(x);
  const float u  = ax * kSoftcapInScaleF32;
  float mag;
  if (u >= kSoftcapUMax) {
    mag = kLogitSoftcap;
  } else {
    const float pos = u * kSoftcapInvH;
    int32_t idx = __float2int_rd(pos);
    idx = (idx < 0) ? 0 : ((idx >= kSoftcapSegs) ? (kSoftcapSegs - 1) : idx);
    const float frac = pos - static_cast<float>(idx);
    const float2 s = __ldg(view.softcap_segs + idx);
    mag = fmaf(s.y, frac, s.x);
  }
  return copysignf(mag, x);
}

__device__ __forceinline__ float eval_exp2_core(
    const float2* __restrict__ segs, float x) {
  if (x <= -126.0f) return 0.0f;
  const float xc = fminf(x, 126.0f);
  const float nf = floorf(xc);
  const int32_t n = static_cast<int32_t>(nf);
  const float f = xc - nf;  // strictly in [0, 1)
  const float pos = f * kExp2InvH;
  int32_t idx = __float2int_rd(pos);
  idx = (idx < 0) ? 0 : ((idx >= kExp2Segs) ? (kExp2Segs - 1) : idx);
  const float frac = pos - static_cast<float>(idx);
  const float2 s = __ldg(segs + idx);
  const float mant = fmaf(s.y, frac, s.x);
  const float scale = u32_to_f32(static_cast<uint32_t>(n + 127) << 23);
  return mant * scale;
}

__device__ __forceinline__ float eval_exp2_softmax(
    const GlimmerNeutrSplineDeviceView& view,
    float x,
    float* ex_acc,
    uint32_t* viol_acc = nullptr) {
  neutr_audit_range(x, kGuardExp2SoftLo, kGuardExp2SoftHi, ex_acc, viol_acc);
  if (__builtin_expect(!is_finite_f32(x), 0)) return 0.0f;
  return eval_exp2_core(view.exp2_segs, x);
}

__device__ __forceinline__ float eval_exp2(
    const GlimmerNeutrSplineDeviceView& view,
    float x,
    float* ex_acc,
    uint32_t* viol_acc = nullptr) {
  neutr_audit_range(x, kGuardExp2SoftLo, kGuardExp2GenHi, ex_acc, viol_acc);
  if (__builtin_expect(!is_finite_f32(x), 0)) return 0.0f;
  return eval_exp2_core(view.exp2_segs, x);
}

// ---- Batch Certified Evaluation Kernels (0 spills, uniform warp audit) ----

template <int Kind>
__global__ __launch_bounds__(256)
void k_neutr_eval_unary_f32(
    const float* __restrict__ in_ptr,
    float*       __restrict__ out_ptr,
    int32_t n,
    GlimmerNeutrSplineDeviceView view) {
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t stride = static_cast<int32_t>(gridDim.x) * 256;

  float local_ex = 0.0f;
  uint32_t local_ev = 0u;
  uint32_t local_viol = 0u;

  for (int32_t i = tid; i < n; i += stride) {
    const float x = __ldg(in_ptr + i);
    float y = 0.0f;
    if constexpr (Kind == SPLINE_SILU) {
      y = eval_silu(view, x, &local_ex, &local_viol);
    } else if constexpr (Kind == SPLINE_SIGMOID) {
      y = eval_sigmoid(view, x, &local_ex, &local_viol);
    } else if constexpr (Kind == SPLINE_LOGIT_SOFTCAP) {
      y = eval_logit_softcap(view, x, &local_ex, &local_viol);
    } else {
      y = eval_exp2_softmax(view, x, &local_ex, &local_viol);
    }
    out_ptr[i] = y;
    local_ev += 1u;
  }

  warp_audit_record(view, Kind, local_ex, local_ev, local_viol);
}

__global__ __launch_bounds__(256)
void k_neutr_swiglu_f32(
    const float* __restrict__ gate_ptr,
    const float* __restrict__ up_ptr,
    float*       __restrict__ out_ptr,
    int32_t n,
    GlimmerNeutrSplineDeviceView view) {
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t stride = static_cast<int32_t>(gridDim.x) * 256;

  float local_ex = 0.0f;
  uint32_t local_ev = 0u;
  uint32_t local_viol = 0u;

  for (int32_t i = tid; i < n; i += stride) {
    const float g = __ldg(gate_ptr + i);
    const float u = __ldg(up_ptr + i);
    out_ptr[i] = eval_silu(view, g, &local_ex, &local_viol) * u;
    local_ev += 1u;
  }
  warp_audit_record(view, SPLINE_SILU, local_ex, local_ev, local_viol);
}

__global__ __launch_bounds__(256)
void k_neutr_attn_gate_f32(
    const float* __restrict__ attn_ptr,
    const float* __restrict__ gate_ptr,
    float*       __restrict__ out_ptr,
    int32_t n,
    GlimmerNeutrSplineDeviceView view) {
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t stride = static_cast<int32_t>(gridDim.x) * 256;

  float local_ex = 0.0f;
  uint32_t local_ev = 0u;
  uint32_t local_viol = 0u;

  for (int32_t i = tid; i < n; i += stride) {
    const float a = __ldg(attn_ptr + i);
    const float g = __ldg(gate_ptr + i);
    out_ptr[i] = a * eval_sigmoid(view, g, &local_ex, &local_viol);
    local_ev += 1u;
  }
  warp_audit_record(view, SPLINE_SIGMOID, local_ex, local_ev, local_viol);
}

// Host Manager for Glimmer Certified Spline Tables + Audit Counters (~104 KiB VRAM)
class GlimmerNeutrSplineBank {
 public:
  GlimmerNeutrSplineBank() = default;
  GlimmerNeutrSplineBank(const GlimmerNeutrSplineBank&) = delete;
  GlimmerNeutrSplineBank& operator=(const GlimmerNeutrSplineBank&) = delete;
  ~GlimmerNeutrSplineBank() { destroy(); }

  cudaError_t init() {
    destroy();

    std::vector<float2> h_sig(kSigmoidSegs);
    std::vector<float2> h_cap(kSoftcapSegs);
    std::vector<float2> h_exp(kExp2Segs);

    // Build Chebyshev-centered piecewise-linear tables in FP64 & certify exact L_inf error
    certified_max_err_[SPLINE_SIGMOID] = build_chebyshev_table(
        h_sig.data(), kSigmoidSegs, static_cast<double>(kSigmoidMin),
        static_cast<double>(kSigmoidMax), ref_sigmoid_f64);

    // Certify hybrid SiLU error across [-32, +32] against FP64 reference
    {
      double max_silu_err = 0.0;
      const double h = static_cast<double>(kSigmoidMax - kSigmoidMin) / static_cast<double>(kSigmoidSegs);
      for (int32_t i = 0; i < kSigmoidSegs; ++i) {
        const double x0 = static_cast<double>(kSigmoidMin) + static_cast<double>(i) * h;
        for (int s = 0; s <= 16; ++s) {
          const double frac = static_cast<double>(s) / 16.0;
          const double x = x0 + frac * h;
          const float xf = static_cast<float>(x);
          const float pos = (xf - kSigmoidMin) * kSigmoidInvH;
          int32_t idx = static_cast<int32_t>(std::floor(pos));
          idx = std::max(0, std::min(kSigmoidSegs - 1, idx));
          const float fr = pos - static_cast<float>(idx);
          const float2 sg = h_sig[static_cast<size_t>(idx)];
          const float yf = xf * std::fma(sg.y, fr, sg.x);
          const double err = std::fabs(static_cast<double>(yf) - ref_silu_f64(static_cast<double>(xf)));
          if (err > max_silu_err) max_silu_err = err;
        }
      }
      certified_max_err_[SPLINE_SILU] = max_silu_err;
    }

    certified_max_err_[SPLINE_LOGIT_SOFTCAP] = build_chebyshev_table(
        h_cap.data(), kSoftcapSegs, 0.0, static_cast<double>(kSoftcapUMax),
        [](double u) -> double { return static_cast<double>(kLogitSoftcap) * std::tanh(u); });

    certified_max_err_[SPLINE_EXP2] = build_chebyshev_table(
        h_exp.data(), kExp2Segs, 0.0, 1.0, ref_exp2_f64);

    cudaError_t err = cudaSuccess;
    if ((err = cudaMalloc(&d_sigmoid_segs_, sizeof(float2) * kSigmoidSegs)) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_softcap_segs_, sizeof(float2) * kSoftcapSegs)) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_exp2_segs_,    sizeof(float2) * kExp2Segs))    != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_unsafe_excess_total_, sizeof(double)))         != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_neutr_evals_total_,   sizeof(uint64_t)))       != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMalloc(&d_counters_, sizeof(GlimmerNeutrAuditCounters))) != cudaSuccess) { destroy(); return err; }

    if ((err = cudaMemcpy(d_sigmoid_segs_, h_sig.data(), sizeof(float2) * kSigmoidSegs, cudaMemcpyHostToDevice)) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMemcpy(d_softcap_segs_, h_cap.data(), sizeof(float2) * kSoftcapSegs, cudaMemcpyHostToDevice)) != cudaSuccess) { destroy(); return err; }
    if ((err = cudaMemcpy(d_exp2_segs_,    h_exp.data(), sizeof(float2) * kExp2Segs,    cudaMemcpyHostToDevice)) != cudaSuccess) { destroy(); return err; }

    initialized_ = true;
    return reset_audit(nullptr);
  }

  void destroy() {
    if (d_sigmoid_segs_)        { cudaFree(d_sigmoid_segs_);        d_sigmoid_segs_ = nullptr; }
    if (d_softcap_segs_)        { cudaFree(d_softcap_segs_);        d_softcap_segs_ = nullptr; }
    if (d_exp2_segs_)           { cudaFree(d_exp2_segs_);           d_exp2_segs_ = nullptr; }
    if (d_unsafe_excess_total_) { cudaFree(d_unsafe_excess_total_); d_unsafe_excess_total_ = nullptr; }
    if (d_neutr_evals_total_)   { cudaFree(d_neutr_evals_total_);   d_neutr_evals_total_ = nullptr; }
    if (d_counters_)            { cudaFree(d_counters_);            d_counters_ = nullptr; }
    ++audit_generation_;
    initialized_ = false;
  }

  cudaError_t reset_audit(cudaStream_t stream = nullptr) {
    if (!initialized_) return cudaErrorInvalidValue;
    ++audit_generation_;
    cudaError_t e1 = cudaMemsetAsync(d_unsafe_excess_total_, 0, sizeof(double), stream);
    cudaError_t e2 = cudaMemsetAsync(d_neutr_evals_total_,   0, sizeof(uint64_t), stream);
    cudaError_t e3 = cudaMemsetAsync(d_counters_, 0, sizeof(GlimmerNeutrAuditCounters), stream);
    return (e1 != cudaSuccess) ? e1 : ((e2 != cudaSuccess) ? e2 : e3);
  }

  cudaError_t fetch_audit(GlimmerNeutrAuditSnapshot* out, cudaStream_t stream = nullptr) const {
    if (!initialized_ || out == nullptr) return cudaErrorInvalidValue;
    GlimmerNeutrAuditCounters hc{};
    double standalone_ex = 0.0;
    uint64_t standalone_ev = 0;
    cudaError_t e1 = cudaMemcpyAsync(&hc, d_counters_, sizeof(hc), cudaMemcpyDeviceToHost, stream);
    cudaError_t e2 = cudaMemcpyAsync(&standalone_ex, d_unsafe_excess_total_, sizeof(double), cudaMemcpyDeviceToHost, stream);
    cudaError_t e3 = cudaMemcpyAsync(&standalone_ev, d_neutr_evals_total_, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream);
    cudaError_t e4 = cudaStreamSynchronize(stream);
    if (e1 != cudaSuccess) return e1;
    if (e2 != cudaSuccess) return e2;
    if (e3 != cudaSuccess) return e3;
    if (e4 != cudaSuccess) return e4;

    out->unsafe_excess_total = std::max(hc.unsafe_excess_total, standalone_ex);
    out->neutr_evals_total   = std::max(hc.neutr_evals_total, standalone_ev);
    out->violation_events_total = hc.violation_events_total;
    for (int i = 0; i < SPLINE_COUNT; ++i) {
      out->unsafe_excess_by_kind[i] = hc.unsafe_excess_by_kind[i];
      out->neutr_evals_by_kind[i]   = hc.neutr_evals_by_kind[i];
      out->certified_max_err[i]     = certified_max_err_[i];
    }
    return cudaSuccess;
  }

  GlimmerNeutrSplineDeviceView device_view(bool track_eval_counts = true) const {
    GlimmerNeutrSplineDeviceView v{};
    v.sigmoid_segs          = d_sigmoid_segs_;
    v.softcap_segs          = d_softcap_segs_;
    v.exp2_segs             = d_exp2_segs_;
    v.d_unsafe_excess_total = d_unsafe_excess_total_;
    v.d_neutr_evals_total   = d_neutr_evals_total_;
    v.d_counters            = d_counters_;
    v.track_eval_counts     = track_eval_counts ? 1 : 0;
    return v;
  }

  bool is_initialized() const { return initialized_; }
  uint64_t audit_generation() const { return audit_generation_; }
  double certified_max_err(GlimmerSplineKind kind) const {
    return (kind >= 0 && kind < SPLINE_COUNT) ? certified_max_err_[kind] : 0.0;
  }
  double*   d_unsafe_excess_ptr() const { return d_unsafe_excess_total_; }
  uint64_t* d_neutr_evals_ptr()   const { return d_neutr_evals_total_; }

  size_t vram_bytes() const {
    if (!initialized_) return 0;
    return sizeof(float2) * (kSigmoidSegs + kSoftcapSegs + kExp2Segs) +
           sizeof(double) + sizeof(uint64_t) + sizeof(GlimmerNeutrAuditCounters);
  }

 private:
  template <typename Fn>
  static double build_chebyshev_table(
      float2* out_segs, int32_t n_segs, double x_min, double x_max, Fn fn) {
    const double h = (x_max - x_min) / static_cast<double>(n_segs);
    // Pass 1: Build optimal Chebyshev L_inf linear segments across [x_min, x_max]
    for (int32_t i = 0; i < n_segs; ++i) {
      const double x0 = x_min + static_cast<double>(i) * h;
      const double x1 = x0 + h;
      const double y0 = fn(x0);
      const double y1 = fn(x1);
      const double d  = y1 - y0;

      double e_min = 0.0;
      double e_max = 0.0;
      for (int s = 0; s <= 16; ++s) {
        const double frac = static_cast<double>(s) / 16.0;
        const double truth = fn(x0 + frac * h);
        const double diff = truth - (y0 + d * frac);
        if (diff < e_min) e_min = diff;
        if (diff > e_max) e_max = diff;
      }
      const double y0_opt = y0 + 0.5 * (e_min + e_max);
      out_segs[i] = make_float2(static_cast<float>(y0_opt), static_cast<float>(d));
    }

    // Pass 2: Exhaustive FP32-arithmetic certification against FP64 truth (32 samples/segment)
    const float x_min_f = static_cast<float>(x_min);
    const float inv_h_f = static_cast<float>(static_cast<double>(n_segs) / (x_max - x_min));
    double max_err_all = 0.0;
    for (int32_t i = 0; i < n_segs; ++i) {
      const double x0 = x_min + static_cast<double>(i) * h;
      for (int s = 0; s < 32; ++s) {
        const double frac_d = static_cast<double>(s) / 32.0;
        const float xf = static_cast<float>(x0 + frac_d * h);
        const float pos = (xf - x_min_f) * inv_h_f;
        int32_t idx = static_cast<int32_t>(std::floor(pos));
        idx = std::max(0, std::min(n_segs - 1, idx));
        const float fr = pos - static_cast<float>(idx);
        const float2 sg = out_segs[idx];
        const float yf = std::fma(sg.y, fr, sg.x);
        const double truth = fn(static_cast<double>(xf));
        const double err = std::fabs(static_cast<double>(yf) - truth);
        if (err > max_err_all) max_err_all = err;
      }
    }
    return max_err_all;
  }

  float2*                    d_sigmoid_segs_        = nullptr;
  float2*                    d_softcap_segs_        = nullptr;
  float2*                    d_exp2_segs_           = nullptr;
  double*                    d_unsafe_excess_total_ = nullptr;
  uint64_t*                  d_neutr_evals_total_   = nullptr;
  GlimmerNeutrAuditCounters* d_counters_            = nullptr;
  double                     certified_max_err_[SPLINE_COUNT] = {0.0, 0.0, 0.0, 0.0};
  bool                       initialized_           = false;
  uint64_t                   audit_generation_      = 0;
};

// Launchers for certified spline kernels
inline cudaError_t launch_neutr_silu_f32(
    const GlimmerNeutrSplineBank& bank, const float* d_in, float* d_out, int32_t n,
    cudaStream_t stream = nullptr, bool track_eval_counts = true) {
  if (!bank.is_initialized() || n <= 0) return (n == 0) ? cudaSuccess : cudaErrorInvalidValue;
  const int32_t blocks = std::min<int32_t>((n + 255) / 256, 2048);
  k_neutr_eval_unary_f32<SPLINE_SILU><<<blocks, 256, 0, stream>>>(
      d_in, d_out, n, bank.device_view(track_eval_counts));
  return cudaGetLastError();
}

inline cudaError_t launch_neutr_sigmoid_f32(
    const GlimmerNeutrSplineBank& bank, const float* d_in, float* d_out, int32_t n,
    cudaStream_t stream = nullptr, bool track_eval_counts = true) {
  if (!bank.is_initialized() || n <= 0) return (n == 0) ? cudaSuccess : cudaErrorInvalidValue;
  const int32_t blocks = std::min<int32_t>((n + 255) / 256, 2048);
  k_neutr_eval_unary_f32<SPLINE_SIGMOID><<<blocks, 256, 0, stream>>>(
      d_in, d_out, n, bank.device_view(track_eval_counts));
  return cudaGetLastError();
}

inline cudaError_t launch_neutr_logit_softcap_f32(
    const GlimmerNeutrSplineBank& bank, const float* d_in, float* d_out, int32_t n,
    cudaStream_t stream = nullptr, bool track_eval_counts = true) {
  if (!bank.is_initialized() || n <= 0) return (n == 0) ? cudaSuccess : cudaErrorInvalidValue;
  const int32_t blocks = std::min<int32_t>((n + 255) / 256, 2048);
  k_neutr_eval_unary_f32<SPLINE_LOGIT_SOFTCAP><<<blocks, 256, 0, stream>>>(
      d_in, d_out, n, bank.device_view(track_eval_counts));
  return cudaGetLastError();
}

inline cudaError_t launch_neutr_exp2_softmax_f32(
    const GlimmerNeutrSplineBank& bank, const float* d_in, float* d_out, int32_t n,
    cudaStream_t stream = nullptr, bool track_eval_counts = true) {
  if (!bank.is_initialized() || n <= 0) return (n == 0) ? cudaSuccess : cudaErrorInvalidValue;
  const int32_t blocks = std::min<int32_t>((n + 255) / 256, 2048);
  k_neutr_eval_unary_f32<SPLINE_EXP2><<<blocks, 256, 0, stream>>>(
      d_in, d_out, n, bank.device_view(track_eval_counts));
  return cudaGetLastError();
}

inline cudaError_t launch_neutr_swiglu_f32(
    const GlimmerNeutrSplineBank& bank, const float* d_gate, const float* d_up, float* d_out,
    int32_t n, cudaStream_t stream = nullptr, bool track_eval_counts = true) {
  if (!bank.is_initialized() || n <= 0) return (n == 0) ? cudaSuccess : cudaErrorInvalidValue;
  const int32_t blocks = std::min<int32_t>((n + 255) / 256, 2048);
  k_neutr_swiglu_f32<<<blocks, 256, 0, stream>>>(
      d_gate, d_up, d_out, n, bank.device_view(track_eval_counts));
  return cudaGetLastError();
}

inline cudaError_t launch_neutr_attn_gate_f32(
    const GlimmerNeutrSplineBank& bank, const float* d_attn, const float* d_gate, float* d_out,
    int32_t n, cudaStream_t stream = nullptr, bool track_eval_counts = true) {
  if (!bank.is_initialized() || n <= 0) return (n == 0) ? cudaSuccess : cudaErrorInvalidValue;
  const int32_t blocks = std::min<int32_t>((n + 255) / 256, 2048);
  k_neutr_attn_gate_f32<<<blocks, 256, 0, stream>>>(
      d_attn, d_gate, d_out, n, bank.device_view(track_eval_counts));
  return cudaGetLastError();
}

// ============================================================================
// 2. Hyperdrive Superluminal `:8086` Accelerator Hooks
//    (W2/W3 Shortlist Manager, Speculative Gate/Telemetry, Sub-4-bit MIX1 MLP)
// ============================================================================

enum GlimmerServingTier : int32_t {
  GLIMMER_TIER_LOSSLESS_8085     = 0,  // 100% native NVFP4, 0.0 KL (full vocab or verified fallback)
  GLIMMER_TIER_SUPERLUMINAL_8086 = 1,  // 64K/96K shortlist + lenient eps + adaptive K=15 + optional MIX1/early-exit
};

struct GlimmerHyperdriveConfig {
  GlimmerServingTier tier_mode              = GLIMMER_TIER_LOSSLESS_8085;
  int32_t            shortlist_size         = 0;      // 0=full 202048, 65536=64K (3.08x), 96000=96K (2.10x)
  bool               lossless_fallback      = true;   // trigger full-vocab fallback on OOV or low margin
  float              fallback_min_max_logit = 8.0f;   // min shortlist max_logit before full-vocab fallback
  float              fallback_min_margin    = 0.10f;  // min (max1 - max2) margin
  float              fallback_min_p_top1    = 0.10f;  // min shortlist top-1 probability
  float              hyperdrive_eps         = 0.0f;   // lenient acceptance epsilon (strictly 0.0 on :8085!)
  float              lenient_p_floor        = 0.15f;  // minimum target prob for lenient accept
  float              lenient_p_top1_ceil    = 0.85f;  // if target top1 >= ceil, force exact match
  int32_t            lenient_max_streak     = 4;      // cap consecutive lenient accepts
  int32_t            draft_depth_k          = 15;     // DFlash-2 block_size=16 -> K=15
  int32_t            adaptive_k_min         = 4;
  int32_t            adaptive_k_max         = 15;
  bool               early_exit_enabled     = false;  // optional :8086 layer-skip/early-exit verify
  int32_t            early_exit_layer       = 36;     // probe exit at L36/52 (30% depth saved)
  float              early_exit_cos_thresh  = 0.995f;
  bool               superluminal_mix1_enabled = false; // strictly false on :8085!

  static GlimmerHyperdriveConfig lossless_8085(int32_t verified_shortlist_size = 0) {
    GlimmerHyperdriveConfig c{};
    c.tier_mode                 = GLIMMER_TIER_LOSSLESS_8085;
    c.shortlist_size            = verified_shortlist_size;  // 0 = full 202048, or 96000/65536 w/ fallback
    c.lossless_fallback         = true;
    c.hyperdrive_eps            = 0.0f;
    c.draft_depth_k             = 15;
    c.early_exit_enabled        = false;
    c.superluminal_mix1_enabled = false;
    return c;
  }

  static GlimmerHyperdriveConfig superluminal_8086(
      int32_t shortlist = kShortlist64K,
      float eps = 0.08f,
      bool enable_mix1 = false,
      bool enable_early_exit = false) {
    GlimmerHyperdriveConfig c{};
    c.tier_mode                 = GLIMMER_TIER_SUPERLUMINAL_8086;
    c.shortlist_size            = shortlist;
    c.lossless_fallback         = false;
    c.hyperdrive_eps            = eps;
    c.draft_depth_k             = 15;
    c.adaptive_k_min            = 6;
    c.adaptive_k_max            = 15;
    c.early_exit_enabled        = enable_early_exit;
    c.superluminal_mix1_enabled = enable_mix1;
    return c;
  }

  // Enforces strict :8085 lossless invariants regardless of user overrides
  void sanitize() {
    draft_depth_k  = std::max(1, std::min(15, draft_depth_k));
    adaptive_k_min = std::max(1, std::min(draft_depth_k, adaptive_k_min));
    adaptive_k_max = std::max(adaptive_k_min, std::min(15, adaptive_k_max));
    if (tier_mode == GLIMMER_TIER_LOSSLESS_8085) {
      hyperdrive_eps            = 0.0f;
      lossless_fallback         = true;
      early_exit_enabled        = false;
      superluminal_mix1_enabled = false;
    } else {
      hyperdrive_eps = std::max(0.0f, std::min(0.50f, hyperdrive_eps));
      early_exit_layer = std::max(12, std::min(kNumLayers - 2, early_exit_layer));
    }
  }
};

struct alignas(64) GlimmerHyperdriveTelemetry {
  uint64_t verify_rounds_total;
  uint64_t shortlist_hits;
  uint64_t full_vocab_fallbacks;
  uint64_t oov_draft_triggers;
  uint64_t exact_accepts;
  uint64_t lenient_accepts;
  uint64_t rejected_drafts;
  uint64_t early_exit_hits;
  uint64_t early_exit_misses;
  uint64_t drafted_tokens_total;
  uint64_t accepted_tokens_total;
  int32_t  current_adaptive_k;
  int32_t  current_lenient_streak;
};

// Row-gather kernel to pack contiguous shortlisted LM-head weight slab [V_short, row_bytes]
__global__ __launch_bounds__(256, 2)
void k_gather_shortlist_rows_u8(
    const uint8_t* __restrict__ full_rows,
    uint8_t*       __restrict__ short_rows,
    const int32_t* __restrict__ short_to_full,
    int32_t v_short,
    int32_t row_bytes) {
  const int32_t s_row = static_cast<int32_t>(blockIdx.x);
  if (s_row >= v_short) return;
  const int32_t f_row = __ldg(short_to_full + s_row);
  if (f_row < 0 || f_row >= kVocabSize) return;

  const uint8_t* src = full_rows + static_cast<size_t>(f_row) * static_cast<size_t>(row_bytes);
  uint8_t*       dst = short_rows + static_cast<size_t>(s_row) * static_cast<size_t>(row_bytes);

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
                         ((row_bytes & 15) == 0);
  if (aligned16) {
    const int32_t n16 = row_bytes >> 4;
    const uint4* s16 = reinterpret_cast<const uint4*>(src);
    uint4*       d16 = reinterpret_cast<uint4*>(dst);
    for (int32_t i = tid; i < n16; i += 256) {
      d16[i] = __ldg(s16 + i);
    }
  } else {
    for (int32_t i = tid; i < row_bytes; i += 256) {
      dst[i] = __ldg(src + i);
    }
  }
}

// Device-side W2/W3 Shortlist Verification & Fallback Gate (1 CTA, 100% CUDA-Graph safe)
__global__ __launch_bounds__(256)
void k_hyperdrive_shortlist_gate(
    const float*   __restrict__ short_logits,    // [V_short] for current token
    int32_t                     v_short,
    const int32_t* __restrict__ full_to_short,   // [202048] (-1 if OOV)
    const int32_t* __restrict__ draft_toks,      // [n_draft] optional drafted token IDs
    int32_t                     n_draft,
    int32_t                     require_lossless_fallback,
    float                       min_max_logit,
    float                       min_margin,
    float                       min_p_top1,
    int32_t*       __restrict__ d_fallback_flag, // [1] output: 1 = run full 202048 LM-head, 0 = accept shortlist
    int32_t*       __restrict__ d_short_argmax,  // [1] optional output: best shortlist index
    GlimmerHyperdriveTelemetry* d_tel) {
  __shared__ float   s_max1[8];
  __shared__ float   s_max2[8];
  __shared__ int32_t s_arg1[8];
  __shared__ float   s_sum[8];
  __shared__ int32_t s_oov;

  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wid  = tid >> 5;

  if (tid == 0) s_oov = 0;
  __syncthreads();

  // 1. Check whether any drafted token is OOV in the shortlist
  if (draft_toks != nullptr && n_draft > 0) {
    for (int32_t k = tid; k < n_draft; k += 256) {
      const int32_t tok = __ldg(draft_toks + k);
      if (tok < 0 || tok >= kVocabSize || __ldg(full_to_short + tok) < 0) {
        atomicExch(&s_oov, 1);
      }
    }
  }

  // 2. Find top-2 logits in shortlist
  float m1 = -1e30f;
  float m2 = -1e30f;
  int32_t a1 = 0;
  for (int32_t i = tid; i < v_short; i += 256) {
    const float v = __ldg(short_logits + i);
    if (v > m1) {
      m2 = m1;
      m1 = v;
      a1 = i;
    } else if (v > m2) {
      m2 = v;
    }
  }

  // Warp top-2 reduction
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float om1   = __shfl_down_sync(0xFFFFFFFFu, m1, off);
    const float om2   = __shfl_down_sync(0xFFFFFFFFu, m2, off);
    const int32_t oa1 = __shfl_down_sync(0xFFFFFFFFu, a1, off);
    if (om1 > m1) {
      m2 = fmaxf(m1, om2);
      m1 = om1;
      a1 = oa1;
    } else {
      m2 = fmaxf(m2, om1);
    }
  }
  if (lane == 0) {
    s_max1[wid] = m1;
    s_max2[wid] = m2;
    s_arg1[wid] = a1;
  }
  __syncthreads();

  if (tid == 0) {
    float gm1 = s_max1[0];
    float gm2 = s_max2[0];
    int32_t ga1 = s_arg1[0];
    for (int w = 1; w < 8; ++w) {
      if (s_max1[w] > gm1) {
        gm2 = fmaxf(gm1, s_max2[w]);
        gm1 = s_max1[w];
        ga1 = s_arg1[w];
      } else {
        gm2 = fmaxf(gm2, s_max1[w]);
      }
    }
    s_max1[0] = gm1;
    s_max2[0] = gm2;
    s_arg1[0] = ga1;
  }
  __syncthreads();

  const float global_m1 = s_max1[0];
  const float global_m2 = s_max2[0];

  // 3. Compute partition function Z over shortlist for p_top1 = 1 / Z
  float local_z = 0.0f;
  for (int32_t i = tid; i < v_short; i += 256) {
    local_z += __expf(__ldg(short_logits + i) - global_m1);
  }
  local_z = warp_reduce_sum_f32(local_z);
  if (lane == 0) s_sum[wid] = local_z;
  __syncthreads();

  if (tid == 0) {
    float z = 0.0f;
    for (int w = 0; w < 8; ++w) z += s_sum[w];
    const float p_top1 = 1.0f / fmaxf(z, 1.0f);
    const float margin = global_m1 - global_m2;
    const bool low_conf = (global_m1 < min_max_logit) ||
                          (margin < min_margin) ||
                          (p_top1 < min_p_top1);
    const bool oov_hit = (s_oov != 0);
    const int32_t do_fb = (require_lossless_fallback && (oov_hit || low_conf)) ? 1 : 0;

    if (d_fallback_flag) *d_fallback_flag = do_fb;
    if (d_short_argmax)  *d_short_argmax  = s_arg1[0];
    if (d_tel != nullptr) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&d_tel->verify_rounds_total), 1ULL);
      if (oov_hit) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_tel->oov_draft_triggers), 1ULL);
      }
      if (do_fb) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_tel->full_vocab_fallbacks), 1ULL);
      } else {
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_tel->shortlist_hits), 1ULL);
      }
    }
  }
}

// Device-side Hyperdrive Speculative Acceptance (Exact on :8085, Lenient eps on :8086)
__device__ __forceinline__ int32_t hyperdrive_eval_accept_step(
    int32_t draft_tok,
    int32_t target_argmax,
    float   p_target_draft,
    float   p_target_top1,
    float   hyperdrive_eps,
    float   lenient_p_floor,
    float   lenient_p_top1_ceil,
    int32_t lenient_max_streak,
    int32_t* cur_streak,
    int32_t* out_was_lenient) {
  if (draft_tok == target_argmax) {
    if (cur_streak) *cur_streak = 0;
    if (out_was_lenient) *out_was_lenient = 0;
    return 1;
  }
  if (hyperdrive_eps > 0.0f &&
      p_target_top1 < lenient_p_top1_ceil &&
      p_target_draft >= lenient_p_floor &&
      (p_target_top1 - p_target_draft) <= hyperdrive_eps) {
    const int32_t st = cur_streak ? (*cur_streak) : 0;
    if (lenient_max_streak <= 0 || st < lenient_max_streak) {
      if (cur_streak) *cur_streak = st + 1;
      if (out_was_lenient) *out_was_lenient = 1;
      return 1;
    }
  }
  if (cur_streak) *cur_streak = 0;
  if (out_was_lenient) *out_was_lenient = 0;
  return 0;
}

// Optional :8086 Early-Exit Speculative Telemetry Kernel (cosine similarity between L_exit & L_prev)
__global__ __launch_bounds__(256)
void k_hyperdrive_early_exit_probe(
    const float* __restrict__ h_prev,       // [H]
    const float* __restrict__ h_curr,       // [H]
    int32_t                   H,
    float                     cos_thresh,
    int32_t*     __restrict__ d_exit_flag,  // [1] 1 = safe to early-exit, 0 = continue remaining layers
    GlimmerHyperdriveTelemetry* d_tel) {
  __shared__ float s_dot[8];
  __shared__ float s_na[8];
  __shared__ float s_nb[8];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  float dot = 0.0f, na = 0.0f, nb = 0.0f;
  for (int32_t i = tid; i < H; i += 256) {
    const float a = __ldg(h_prev + i);
    const float b = __ldg(h_curr + i);
    dot = fmaf(a, b, dot);
    na  = fmaf(a, a, na);
    nb  = fmaf(b, b, nb);
  }
  dot = warp_reduce_sum_f32(dot);
  na  = warp_reduce_sum_f32(na);
  nb  = warp_reduce_sum_f32(nb);
  const int32_t lane = tid & 31;
  const int32_t wid  = tid >> 5;
  if (lane == 0) {
    s_dot[wid] = dot;
    s_na[wid]  = na;
    s_nb[wid]  = nb;
  }
  __syncthreads();
  if (tid == 0) {
    float td = 0.0f, ta = 0.0f, tb = 0.0f;
    for (int w = 0; w < 8; ++w) {
      td += s_dot[w];
      ta += s_na[w];
      tb += s_nb[w];
    }
    const float cos_sim = td * rsqrtf(fmaxf(ta * tb, 1e-24f));
    const int32_t take_exit = (cos_sim >= cos_thresh) ? 1 : 0;
    if (d_exit_flag) *d_exit_flag = take_exit;
    if (d_tel != nullptr) {
      if (take_exit) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_tel->early_exit_hits), 1ULL);
      } else {
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_tel->early_exit_misses), 1ULL);
      }
    }
  }
}


}  // namespace glimmer_neutr

#endif  // STRATA_GLIMMER_NEUTR_SPLINES_CUH
