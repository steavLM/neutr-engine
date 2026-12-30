// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_ir_coherence.cuh — Infrared-Band Pre-RoPE Scoring, Participation-Ratio
//                           Adaptive Top-K, Zero-Embedder IR Boundary Cuts, and
//                           Robust Median/MAD Attention Lock/Mirror Monitor
//
// Desktop CUDA/HIP + Host C++20 header-only primitives strictly behind opt-in
// toggles (default OFF = 0-bit diff on :8085 lossless tier):
//
//   1. Infrared-Band Pre-RoPE Subspace + Mean-Centered Centroids + Envelope +
//      Subspace-Split IR + Orthogonal Residual Key Envelope (Band 5):
//        I = {j < d_r/2 : theta_j * max(B - 1, 1) < pi/2}
//        M_IR = I U (I + d_r/2) U [d_r, d_h)
//        c_tilde_{h,b} = nu(c_{h,b} - mu_h),  nu(x) = x / max(||x||_2, 1e-6)
//        U_env(q, k_b^-, k_b^+) = sum_{d in M_IR} (q_{+,d} k_{b,d}^+ + q_{-,d} k_{b,d}^-)
//        a_lo/a_hi = <Pi Q, mu_ir> +/- (||Pi Q||_2 * rho_ir + ||Q_perp||_2 * ortho_d)
//
//   2. Participation-Ratio Adaptive Top-K (O(K) per query, 0 B device spills):
//        pi_r = softmax((s_(r) - s_(1)) / max(tau * sigma, 1e-4))
//        PR_*(pi) = (sum_r pi_r)^2 / max(sum_r pi_r^2, 1e-12)
//        k_eff = clip(ceil(gamma * PR_*(pi)), k_min, N_elig)
//
//   3. Zero-Embedder Pre-RoPE IR Key Semantic Boundary Detector:
//        K_{a:b}^{IR} = sum_{t=a}^{b-1} k_t^{IR}
//        rho_t = cos(K_{t-2w:t-w}^{IR}, K_{t-w:t}^{IR})
//        cut(t) <=> dt >= L_max || (dt >= L_min && n_{t-1} >= 4 && rho_t < mu_{t-1} - z_c * sigma_{t-1})
//
//   4. Training-Free Robust Median/MAD Attention Lock vs. Mirror Monitor:
//        d = 1.4826 * MAD(s), sigma = (d > 1e-6) ? d : max(std(s), 1e-6)
//        z_rob = clip((s - med(s)) / sigma, -20, 20)
//        Distinguishes isolated evidence Lock from self-echoing Mirror loops
//        so Hyper-Loop escalates depth when attention drifts despite high p1.
//
// Invariants:
//   - All toggles default OFF -> 0-bit diff on :8085 lossless path.
//   - Zero raw getenv() calls (uses strata_env.h).
//   - Zero external runtime dependencies; CUDA + HIP + Host C++20 portable.
// =============================================================================

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include "strata_gpu_compat.cuh"
#elif defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "strata_env.h"

#ifndef STRATA_HD_FN
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_HD_FN __host__ __device__ __forceinline__
#else
#define STRATA_HD_FN inline
#endif
#endif

namespace strata {
namespace coherence {

static constexpr int32_t kMaxIrHeadDim      = 256;
static constexpr int32_t kMaxIrMaskWords    = (kMaxIrHeadDim + 31) / 32;  // 8 uint32_t words
static constexpr int32_t kMaxIrBoundaryWin  = 128;
static constexpr int32_t kMaxMonitorBlocks  = 256;
static constexpr float   kHalfPi            = 1.5707963267948966f;
static constexpr float   kMadToSigma        = 1.4826f;

// =============================================================================
// 1. Infrared-Band Pre-RoPE Subspace + Mean-Centered Centroids + Envelope
// =============================================================================

struct IrBandConfig {
  bool    enabled         = false;     // STRATA_QSA_IR_BAND (default 0 = OFF)
  int32_t head_dim        = 128;       // Per-head dimension (<= 256)
  int32_t rope_dim        = 0;         // RoPE dimensions (0 = full NoPE; e.g. 64 for partial RoPE)
  int32_t block_size      = 32;        // Block span B in tokens (32 for Glimmer L1, 4 for Qwen QSA)
  float   rope_base       = 1000000.0f;// RoPE frequency base theta
  float   centroid_weight = 0.5f;      // STRATA_QSA_IR_CENTROID_W (mean-centered centroid blend)
  float   phase_limit_rad = kHalfPi;   // Maximum intra-block phase spread (< pi/2)

  static inline IrBandConfig defaults() noexcept {
    return IrBandConfig{};
  }

  static inline IrBandConfig from_env(int32_t hd = 128, int32_t rd = 0,
                                      int32_t blk = 32, float base = 1000000.0f) {
    IrBandConfig c{};
    c.enabled         = strata_env_bool("STRATA_QSA_IR_BAND", false);
    c.head_dim        = std::max<int32_t>(1, std::min<int32_t>(hd, kMaxIrHeadDim));
    c.rope_dim        = std::max<int32_t>(0, std::min<int32_t>(rd, c.head_dim));
    c.block_size      = std::max<int32_t>(1, blk);
    c.rope_base       = (std::isfinite(base) && base > 1.0f) ? base : 1000000.0f;
    c.centroid_weight = strata_env_float("STRATA_QSA_IR_CENTROID_W", 0.5f, 0.0f, 8.0f);
    c.phase_limit_rad = kHalfPi;
    return c;
  }
};

struct IrSubspaceMask {
  uint32_t words[kMaxIrMaskWords]{};
  int32_t  head_dim = 0;
  int32_t  n_ir     = 0;

  STRATA_HD_FN bool contains(int32_t d) const noexcept {
    if (d < 0 || d >= head_dim || d >= kMaxIrHeadDim) return false;
    return ((words[d >> 5] >> (d & 31)) & 1u) != 0u;
  }
};

// Build exact Infrared-Band mask:
//   I = {j < d_r/2 : theta_j * max(B - 1, 1) < phase_limit_rad},
//   M_IR = I U (I + d_r/2) U [d_r, d_h),  theta_j = rope_base^(-2j / d_r).
inline IrSubspaceMask build_ir_rope_mask(int32_t head_dim,
                                         int32_t rope_dim,
                                         int32_t block_size,
                                         float   rope_base = 1000000.0f,
                                         float   phase_limit_rad = kHalfPi) noexcept {
  IrSubspaceMask m{};
  const int32_t dh = std::max<int32_t>(0, std::min<int32_t>(head_dim, kMaxIrHeadDim));
  const int32_t dr = std::max<int32_t>(0, std::min<int32_t>(rope_dim, dh)) & ~1;
  const int32_t half_dr = dr >> 1;
  const double span = static_cast<double>(std::max<int32_t>(1, block_size - 1));
  const double base = (std::isfinite(rope_base) && rope_base > 1.0f)
                          ? static_cast<double>(rope_base) : 1000000.0;
  const double lim  = (std::isfinite(phase_limit_rad) && phase_limit_rad > 0.0f)
                          ? static_cast<double>(phase_limit_rad) : static_cast<double>(kHalfPi);
  m.head_dim = dh;

  auto set_bit = [&](int32_t d) {
    if (d >= 0 && d < dh) {
      const uint32_t bit = 1u << (d & 31);
      if ((m.words[d >> 5] & bit) == 0u) {
        m.words[d >> 5] |= bit;
        ++m.n_ir;
      }
    }
  };

  for (int32_t j = 0; j < half_dr; ++j) {
    const double exp_arg = -2.0 * static_cast<double>(j) / static_cast<double>(dr);
    const double theta_j = std::pow(base, exp_arg);
    if (theta_j * span < lim) {
      set_bit(j);
      set_bit(j + half_dr);
    }
  }
  for (int32_t d = dr; d < dh; ++d) {
    set_bit(d);
  }
  return m;
}

// Unit-sphere normalization on M_IR with per-head massive-activation mean subtraction:
//   c_tilde_d = (c_d - mu_d) / max(||(c - mu)_IR||_2, 1e-6)  for d in M_IR, else 0.
inline float normalize_ir_centered_centroid_host(const float*          c_blk,
                                                 const float*          mu_head,
                                                 const IrSubspaceMask& mask,
                                                 float*                c_tilde_out) noexcept {
  if (!c_blk || !c_tilde_out || mask.head_dim <= 0) return 0.0f;
  double norm_sq = 0.0;
  for (int32_t d = 0; d < mask.head_dim; ++d) {
    if (mask.contains(d)) {
      const double mu = (mu_head != nullptr && std::isfinite(mu_head[d])) ? static_cast<double>(mu_head[d]) : 0.0;
      const double v  = (std::isfinite(c_blk[d]) ? static_cast<double>(c_blk[d]) : 0.0) - mu;
      c_tilde_out[d] = static_cast<float>(v);
      norm_sq += v * v;
    } else {
      c_tilde_out[d] = 0.0f;
    }
  }
  const double denom = std::max(std::sqrt(norm_sq), 1.0e-6);
  const float inv = static_cast<float>(1.0 / denom);
  for (int32_t d = 0; d < mask.head_dim; ++d) {
    if (mask.contains(d)) {
      c_tilde_out[d] *= inv;
    }
  }
  return static_cast<float>(std::sqrt(norm_sq));
}

// Exact Min/Max Envelope Upper Bound on M_IR:
//   q_IR^T x_t <= sum_{d in M_IR} (max(q_d, 0) * k_max_d + min(q_d, 0) * k_min_d)
inline float score_ir_envelope_upper_host(const float*          q,
                                          const float*          k_min,
                                          const float*          k_max,
                                          const IrSubspaceMask& mask) noexcept {
  if (!q || !k_min || !k_max || mask.head_dim <= 0) return -1.0e30f;
  double acc = 0.0;
  for (int32_t d = 0; d < mask.head_dim; ++d) {
    if (!mask.contains(d)) continue;
    const double qd = std::isfinite(q[d]) ? static_cast<double>(q[d]) : 0.0;
    const double lo = std::isfinite(k_min[d]) ? static_cast<double>(k_min[d]) : 0.0;
    const double hi = std::isfinite(k_max[d]) ? static_cast<double>(k_max[d]) : 0.0;
    const double k_lo = (lo <= hi) ? lo : hi;
    const double k_hi = (lo <= hi) ? hi : lo;
    acc += (qd >= 0.0) ? (qd * k_hi) : (qd * k_lo);
  }
  return std::isfinite(acc) ? static_cast<float>(acc) : -1.0e30f;
}

// Combined IR-Band Mean-Centered Centroid + Min/Max Envelope Score
inline float score_ir_centered_envelope_host(const float*          q,
                                             const float*          k_min,
                                             const float*          k_max,
                                             const float*          c_blk,
                                             const float*          mu_head,
                                             const IrSubspaceMask& mask,
                                             float                 centroid_weight = 0.5f) noexcept {
  const float u_env = score_ir_envelope_upper_host(q, k_min, k_max, mask);
  if (!c_blk || centroid_weight <= 0.0f) return u_env;
  float c_tilde[kMaxIrHeadDim]{};
  normalize_ir_centered_centroid_host(c_blk, mu_head, mask, c_tilde);
  double dot = 0.0;
  for (int32_t d = 0; d < mask.head_dim; ++d) {
    if (!mask.contains(d)) continue;
    const double qd = std::isfinite(q[d]) ? static_cast<double>(q[d]) : 0.0;
    dot += qd * static_cast<double>(c_tilde[d]);
  }
  const double res = static_cast<double>(u_env) + static_cast<double>(centroid_weight) * dot;
  return std::isfinite(res) ? static_cast<float>(res) : -1.0e30f;
}

// =============================================================================
// 1b. Subspace-Split IR + Orthogonal Residual Key Envelope (Band 5)
//     Splits k_t = Pi(k_t) + (I - Pi^T Pi) k_t using M_IR:
//       mu_ir   = mean_t Pi(k_t)                    (0 outside M_IR)
//       rho_ir  = max_t ||Pi(k_t) - mu_ir||_2       (L2 radius on M_IR)
//       ortho_d = max_t ||(I - Pi^T Pi) k_t||_2     (L2 norm bound on M_IR^perp)
//     Exact per-block logit bounds for Q = q * attn_scale:
//       a_lo = <Pi Q, mu_ir> - (||Pi Q||_2 * rho_ir + ||Q_perp||_2 * ortho_d)
//       a_hi = <Pi Q, mu_ir> + (||Pi Q||_2 * rho_ir + ||Q_perp||_2 * ortho_d)
// =============================================================================

struct IrOrthoBlockEnvelope {
  float   mu_ir[kMaxIrHeadDim]{};
  float   rho_ir  = 0.0f;
  float   ortho_d = 0.0f;
  int32_t count   = 0;
};

// Host+Device zero-spill scalar Band 5 bound evaluator (pure register FMA, STACK:0 LOCAL:0).
// Uses IEEE-754 directed rounding (__fmul_ru/__fadd_ru/__fsub_rd on CUDA; outward padding +
// nextafter on Host/HIP) so a_lo <= exact_dot <= a_hi holds with ZERO round-to-nearest truncation!
// Fails closed (returns false, *a_lo = -1e30f, *a_hi = +1e30f) on non-finite or negative norms.
STRATA_HD_FN bool score_ir_ortho_envelope_f32(float  dot_ir,
                                              float  norm_q_ir,
                                              float  norm_q_perp,
                                              float  rho_ir,
                                              float  ortho_d,
                                              float* a_lo,
                                              float* a_hi) noexcept {
  if (!a_lo || !a_hi) return false;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  const bool ok = isfinite(dot_ir) && isfinite(norm_q_ir) && isfinite(norm_q_perp) &&
                  isfinite(rho_ir) && isfinite(ortho_d) &&
                  (norm_q_ir >= 0.0f) && (norm_q_perp >= 0.0f) &&
                  (rho_ir >= 0.0f) && (ortho_d >= 0.0f);
#else
  const bool ok = std::isfinite(dot_ir) && std::isfinite(norm_q_ir) && std::isfinite(norm_q_perp) &&
                  std::isfinite(rho_ir) && std::isfinite(ortho_d) &&
                  (norm_q_ir >= 0.0f) && (norm_q_perp >= 0.0f) &&
                  (rho_ir >= 0.0f) && (ortho_d >= 0.0f);
#endif
  if (!ok) {
    *a_lo = -1.0e30f;
    *a_hi =  1.0e30f;
    return false;
  }
#if defined(__CUDA_ARCH__)
  const float rad = __fadd_ru(__fmul_ru(norm_q_ir, rho_ir), __fmul_ru(norm_q_perp, ortho_d));
  const float lo  = __fsub_rd(dot_ir, rad);
  const float hi  = __fadd_ru(dot_ir, rad);
  if (!isfinite(lo) || !isfinite(hi)) {
    *a_lo = -1.0e30f;
    *a_hi =  1.0e30f;
    return false;
  }
#elif defined(__HIP_DEVICE_COMPILE__)
  const float kPad = 1.0f + 4.0f * FLT_EPSILON;
  const float rad  = (norm_q_ir * rho_ir + norm_q_perp * ortho_d) * kPad;
  const float lo   = nextafterf(nextafterf(dot_ir - rad, -3.402823466e+38f), -3.402823466e+38f);
  const float hi   = nextafterf(nextafterf(dot_ir + rad,  3.402823466e+38f),  3.402823466e+38f);
  if (!isfinite(lo) || !isfinite(hi)) {
    *a_lo = -1.0e30f;
    *a_hi =  1.0e30f;
    return false;
  }
#else
  const double kPad  = 1.0 + 4.0 * static_cast<double>(FLT_EPSILON);
  const double rad_d = (static_cast<double>(norm_q_ir) * static_cast<double>(rho_ir) +
                        static_cast<double>(norm_q_perp) * static_cast<double>(ortho_d)) * kPad;
  const double lo_d  = static_cast<double>(dot_ir) - rad_d;
  const double hi_d  = static_cast<double>(dot_ir) + rad_d;
  if (!std::isfinite(lo_d) || !std::isfinite(hi_d)) {
    *a_lo = -1.0e30f;
    *a_hi =  1.0e30f;
    return false;
  }
  float lo = static_cast<float>(lo_d);
  float hi = static_cast<float>(hi_d);
  if (std::isfinite(lo) && static_cast<double>(lo) > lo_d) {
    lo = std::nextafter(lo, -std::numeric_limits<float>::infinity());
  }
  if (std::isfinite(hi) && static_cast<double>(hi) < hi_d) {
    hi = std::nextafter(hi, std::numeric_limits<float>::infinity());
  }
  lo = std::nextafter(lo, -std::numeric_limits<float>::infinity());
  hi = std::nextafter(hi,  std::numeric_limits<float>::infinity());
  if (!std::isfinite(lo) || !std::isfinite(hi)) {
    *a_lo = -1.0e30f;
    *a_hi =  1.0e30f;
    return false;
  }
#endif
  *a_lo = lo;
  *a_hi = hi;
  return true;
}

// Build exact Band 5 subspace-split IR + orthogonal residual block envelope on host.
// `keys` has row-major shape [n_toks, mask.head_dim]. Rounds rho_ir and ortho_d upward to FP32
// so Cauchy-Schwarz bounds remain strictly sound. Fails closed on non-finite keys.
inline bool build_ir_ortho_block_envelope_host(const float*          keys,
                                               int32_t               n_toks,
                                               const IrSubspaceMask& mask,
                                               IrOrthoBlockEnvelope* out_env) noexcept {
  if (!out_env) return false;
  *out_env = IrOrthoBlockEnvelope{};
  const int32_t dh = mask.head_dim;
  if (!keys || n_toks <= 0 || dh <= 0 || dh > kMaxIrHeadDim) return false;

  double sum_ir[kMaxIrHeadDim]{};
  for (int32_t t = 0; t < n_toks; ++t) {
    const float* kt = keys + static_cast<size_t>(t) * static_cast<size_t>(dh);
    for (int32_t d = 0; d < dh; ++d) {
      const float v = kt[d];
      if (!std::isfinite(v)) {
        *out_env = IrOrthoBlockEnvelope{};
        return false;
      }
      if (mask.contains(d)) {
        sum_ir[d] += static_cast<double>(v);
      }
    }
  }

  const double inv_n = 1.0 / static_cast<double>(n_toks);
  for (int32_t d = 0; d < dh; ++d) {
    if (mask.contains(d)) {
      const double m = sum_ir[d] * inv_n;
      if (!std::isfinite(m)) {
        *out_env = IrOrthoBlockEnvelope{};
        return false;
      }
      out_env->mu_ir[d] = static_cast<float>(m);
    } else {
      out_env->mu_ir[d] = 0.0f;
    }
  }

  // Measure radii strictly against the stored FP32 mu_ir and round UPWARD to FP32.
  double max_ir_sq    = 0.0;
  double max_ortho_sq = 0.0;
  for (int32_t t = 0; t < n_toks; ++t) {
    const float* kt = keys + static_cast<size_t>(t) * static_cast<size_t>(dh);
    double ir_sq    = 0.0;
    double ortho_sq = 0.0;
    for (int32_t d = 0; d < dh; ++d) {
      const double v = static_cast<double>(kt[d]);
      if (mask.contains(d)) {
        const double diff = v - static_cast<double>(out_env->mu_ir[d]);
        ir_sq += diff * diff;
      } else {
        ortho_sq += v * v;
      }
    }
    if (!std::isfinite(ir_sq) || !std::isfinite(ortho_sq)) {
      *out_env = IrOrthoBlockEnvelope{};
      return false;
    }
    if (ir_sq > max_ir_sq) max_ir_sq = ir_sq;
    if (ortho_sq > max_ortho_sq) max_ortho_sq = ortho_sq;
  }

  auto round_up_f64_to_f32 = [](double x) noexcept -> float {
    if (!(x > 0.0)) return 0.0f;
    const double x_safe = x * (1.0 + 1.0e-12);
    float f = static_cast<float>(x_safe);
    if (std::isfinite(f) && static_cast<double>(f) < x_safe) {
      f = std::nextafter(f, std::numeric_limits<float>::infinity());
    }
    return f;
  };

  const float rho_ir  = round_up_f64_to_f32(std::sqrt(max_ir_sq));
  const float ortho_d = round_up_f64_to_f32(std::sqrt(max_ortho_sq));
  if (!std::isfinite(rho_ir) || !std::isfinite(ortho_d)) {
    *out_env = IrOrthoBlockEnvelope{};
    return false;
  }
  out_env->rho_ir  = rho_ir;
  out_env->ortho_d = ortho_d;
  out_env->count   = n_toks;
  return true;
}

// Compute exact Band 5 lower/upper attention-logit bounds for scaled query Q = q * attn_scale
// with outward directed FP32 rounding (`a_lo` downward, `a_hi` upward + 2-ULP outward safety).
// Fails closed (returns false, *a_lo = -1e30f, *a_hi = +1e30f) on invalid/non-finite inputs.
inline bool score_ir_ortho_envelope_bounds_host(const float*                q,
                                                const IrOrthoBlockEnvelope& env,
                                                const IrSubspaceMask&       mask,
                                                float                       attn_scale,
                                                float*                      a_lo,
                                                float*                      a_hi) noexcept {
  if (!a_lo || !a_hi) return false;
  *a_lo = -1.0e30f;
  *a_hi =  1.0e30f;
  const int32_t dh = mask.head_dim;
  if (!q || env.count <= 0 || dh <= 0 || dh > kMaxIrHeadDim ||
      !std::isfinite(attn_scale) ||
      !std::isfinite(env.rho_ir) || env.rho_ir < 0.0f ||
      !std::isfinite(env.ortho_d) || env.ortho_d < 0.0f) {
    return false;
  }

  double dot_ir     = 0.0;
  double abs_dot_ir = 0.0;
  double q_ir_sq    = 0.0;
  double q_perp_sq  = 0.0;
  const double sc   = static_cast<double>(attn_scale);
  for (int32_t d = 0; d < dh; ++d) {
    if (!std::isfinite(q[d])) return false;
    const double qd = static_cast<double>(q[d]) * sc;
    if (!std::isfinite(qd)) return false;
    if (mask.contains(d)) {
      if (!std::isfinite(env.mu_ir[d])) return false;
      const double prod = qd * static_cast<double>(env.mu_ir[d]);
      dot_ir     += prod;
      abs_dot_ir += std::fabs(prod);
      q_ir_sq    += qd * qd;
    } else {
      q_perp_sq += qd * qd;
    }
  }

  const double rad_raw = std::sqrt(q_ir_sq) * static_cast<double>(env.rho_ir) +
                         std::sqrt(q_perp_sq) * static_cast<double>(env.ortho_d);
  const double rad     = rad_raw * (1.0 + 1.0e-12) + abs_dot_ir * 1.0e-12;
  const double lo_d    = dot_ir - rad;
  const double hi_d    = dot_ir + rad;
  if (!std::isfinite(lo_d) || !std::isfinite(hi_d)) return false;

  float lo = static_cast<float>(lo_d);
  float hi = static_cast<float>(hi_d);
  if (std::isfinite(lo) && static_cast<double>(lo) > lo_d) {
    lo = std::nextafter(lo, -std::numeric_limits<float>::infinity());
  }
  if (std::isfinite(hi) && static_cast<double>(hi) < hi_d) {
    hi = std::nextafter(hi, std::numeric_limits<float>::infinity());
  }
  // 2-ULP outward safety padding guarantees strict containment a_lo <= exact_dot <= a_hi
  lo = std::nextafter(std::nextafter(lo, -std::numeric_limits<float>::infinity()),
                      -std::numeric_limits<float>::infinity());
  hi = std::nextafter(std::nextafter(hi,  std::numeric_limits<float>::infinity()),
                       std::numeric_limits<float>::infinity());
  if (!std::isfinite(lo) || !std::isfinite(hi)) return false;

  *a_lo = lo;
  *a_hi = hi;
  return true;
}

// =============================================================================
// 2. Participation-Ratio Adaptive Top-K (O(K) per query)
// =============================================================================

struct PrTopKConfig {
  bool    enabled = false;  // STRATA_QSA_PR_TOPK (default 0 = OFF)
  float   tau     = 1.0f;   // STRATA_QSA_PR_TAU (temperature multiplier on sigma)
  float   gamma   = 1.5f;   // STRATA_QSA_PR_GAMMA (support safety multiplier)
  int32_t k_min   = 16;     // STRATA_QSA_PR_KMIN (floor on retained middle blocks)

  static inline PrTopKConfig defaults() noexcept {
    return PrTopKConfig{};
  }

  static inline PrTopKConfig from_env(int32_t default_k_min = 16) {
    PrTopKConfig c{};
    c.enabled = strata_env_bool("STRATA_QSA_PR_TOPK", false);
    c.tau     = strata_env_float("STRATA_QSA_PR_TAU", 1.0f, 0.05f, 16.0f);
    c.gamma   = strata_env_float("STRATA_QSA_PR_GAMMA", 1.5f, 0.5f, 8.0f);
    c.k_min   = strata_env_int("STRATA_QSA_PR_KMIN", default_k_min, 1, 1024);
    return c;
  }
};

struct PrTopKDecision {
  int32_t k_eff       = 0;
  float   pr_support  = 0.0f;
  float   score_sigma = 0.0f;
};

// Host O(K) Participation-Ratio Adaptive Top-K:
//   pi_r = softmax((s_r - s_max) / max(tau * sigma, 1e-4))
//   PR_*(pi) = (sum_r pi_r)^2 / max(sum_r pi_r^2, 1e-12)
//   k_eff = min(n_elig, clip(ceil(gamma * PR_*), min(k_min, n_elig), k_cap))
inline PrTopKDecision compute_pr_adaptive_topk_host(const float*        scores,
                                                    int32_t             n_cands,
                                                    int32_t             k_cap,
                                                    const PrTopKConfig& cfg) noexcept {
  PrTopKDecision dec{};
  const int32_t n_elig = std::max<int32_t>(0, std::min<int32_t>(n_cands, k_cap));
  if (n_elig <= 0) return dec;
  if (!cfg.enabled || !scores) {
    dec.k_eff = n_elig;
    dec.pr_support = static_cast<float>(n_elig);
    return dec;
  }

  // Pass 1: count valid finite scores, find max & mean
  int32_t n_fin = 0;
  double  s_max = -1.0e300;
  double  s_sum = 0.0;
  for (int32_t i = 0; i < n_cands; ++i) {
    const float v = scores[i];
    if (!std::isfinite(v) || v <= -1.0e29f) continue;
    if (static_cast<double>(v) > s_max) s_max = static_cast<double>(v);
    s_sum += static_cast<double>(v);
    ++n_fin;
  }
  const int32_t eff_elig = std::min<int32_t>(n_fin, n_elig);
  if (eff_elig <= 0) {
    dec.k_eff = 0;
    return dec;
  }
  const int32_t eff_k_min = std::max<int32_t>(1, std::min<int32_t>(cfg.k_min, eff_elig));
  if (eff_elig <= eff_k_min) {
    dec.k_eff = eff_elig;
    dec.pr_support = static_cast<float>(eff_elig);
    return dec;
  }

  const double mean = s_sum / static_cast<double>(n_fin);
  double var_sum = 0.0;
  for (int32_t i = 0; i < n_cands; ++i) {
    const float v = scores[i];
    if (!std::isfinite(v) || v <= -1.0e29f) continue;
    const double d = static_cast<double>(v) - mean;
    var_sum += d * d;
  }
  const double sigma = std::sqrt(var_sum / static_cast<double>(n_fin));
  const double denom = std::max(static_cast<double>(cfg.tau) * sigma, 1.0e-4);

  // Pass 2: exact unnormalized softmax moments (scale-invariant PR_*!)
  double w_sum  = 0.0;
  double w2_sum = 0.0;
  for (int32_t i = 0; i < n_cands; ++i) {
    const float v = scores[i];
    if (!std::isfinite(v) || v <= -1.0e29f) continue;
    const double z = std::max(-80.0, (static_cast<double>(v) - s_max) / denom);
    const double w = std::exp(z);
    w_sum  += w;
    w2_sum += w * w;
  }
  const double pr = (w_sum * w_sum) / std::max(w2_sum, 1.0e-12);
  const int32_t raw_k = static_cast<int32_t>(std::ceil(static_cast<double>(cfg.gamma) * pr));
  dec.score_sigma = static_cast<float>(sigma);
  dec.pr_support  = static_cast<float>(pr);
  dec.k_eff       = std::max<int32_t>(eff_k_min, std::min<int32_t>(eff_elig, raw_k));
  return dec;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
namespace device_detail {

__device__ __forceinline__ float warp_sum_f32(float v) noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  for (int off = warpSize >> 1; off > 0; off >>= 1) {
    v += __shfl_down(v, off);
  }
  return __shfl(v, 0);
#else
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
#endif
}

__device__ __forceinline__ float warp_max_f32(float v) noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  for (int off = warpSize >> 1; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_down(v, off));
  }
  return __shfl(v, 0);
#else
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  }
  return v;
#endif
}

// Block-cooperative O(K) Participation-Ratio Adaptive Top-K over 256 threads
// (8 warps on CUDA, 4 wavefronts on HIP wave64; 0 B spills, 0 extra DRAM!).
// `s_scratch` must have >= 16 floats in shared memory.
__device__ __forceinline__ int32_t block_pr_adaptive_topk_256(
    const float* __restrict__ s_scores,
    int32_t                   n_cands,
    int32_t                   k_cap,
    float                     tau,
    float                     gamma,
    int32_t                   k_min,
    int32_t                   tid,
    float*                    s_scratch,
    float*                    out_pr = nullptr) noexcept {
  const int32_t n_elig = min(n_cands, k_cap);
  if (n_elig <= 0) {
    if (out_pr) *out_pr = 0.0f;
    return 0;
  }
  const int32_t eff_k_min = max(1, min(k_min, n_elig));
  if (n_elig <= eff_k_min) {
    if (out_pr) *out_pr = static_cast<float>(n_elig);
    return n_elig;
  }

  const int32_t n_warps = 256 / warpSize;
  const int32_t wid     = tid / warpSize;
  const int32_t lane    = tid & (warpSize - 1);

  float loc_max = -1.0e30f;
  float loc_sum = 0.0f;
  float loc_cnt = 0.0f;
  for (int32_t i = tid; i < n_cands; i += 256) {
    const float v = s_scores[i];
    if (isfinite(v) && v > -1.0e29f) {
      loc_max = fmaxf(loc_max, v);
      loc_sum += v;
      loc_cnt += 1.0f;
    }
  }
  loc_max = warp_max_f32(loc_max);
  loc_sum = warp_sum_f32(loc_sum);
  loc_cnt = warp_sum_f32(loc_cnt);
  if (lane == 0) {
    s_scratch[wid]     = loc_max;
    s_scratch[8 + wid] = loc_sum;
  }
  __syncthreads();

  float g_max = -1.0e30f;
  float g_sum = 0.0f;
  for (int32_t w = 0; w < n_warps; ++w) {
    g_max = fmaxf(g_max, s_scratch[w]);
    g_sum += s_scratch[8 + w];
  }
  __syncthreads();  // Prevent WAR race before overwriting s_scratch[0..n_warps-1]
  if (lane == 0) s_scratch[wid] = loc_cnt;
  __syncthreads();
  float g_cnt = 0.0f;
  for (int32_t w = 0; w < n_warps; ++w) g_cnt += s_scratch[w];
  __syncthreads();  // Ensure uniform g_cnt read before next s_scratch write or early return
  const int32_t n_fin = static_cast<int32_t>(g_cnt);
  if (n_fin <= eff_k_min) {
    if (out_pr) *out_pr = static_cast<float>(min(n_fin, n_elig));
    return max(0, min(n_fin, n_elig));
  }

  const float mean = g_sum / fmaxf(g_cnt, 1.0f);
  float loc_var = 0.0f;
  for (int32_t i = tid; i < n_cands; i += 256) {
    const float v = s_scores[i];
    if (isfinite(v) && v > -1.0e29f) {
      const float d = v - mean;
      loc_var = fmaf(d, d, loc_var);
    }
  }
  loc_var = warp_sum_f32(loc_var);
  if (lane == 0) s_scratch[wid] = loc_var;
  __syncthreads();
  float g_var = 0.0f;
  for (int32_t w = 0; w < n_warps; ++w) g_var += s_scratch[w];
  __syncthreads();  // Prevent WAR race before overwriting s_scratch[0..15] with loc_w/loc_w2
  const float sigma = sqrtf(fmaxf(0.0f, g_var / fmaxf(g_cnt, 1.0f)));
  const float inv_denom = 1.0f / fmaxf(tau * sigma, 1.0e-4f);

  float loc_w  = 0.0f;
  float loc_w2 = 0.0f;
  for (int32_t i = tid; i < n_cands; i += 256) {
    const float v = s_scores[i];
    if (isfinite(v) && v > -1.0e29f) {
      const float z = fmaxf(-80.0f, (v - g_max) * inv_denom);
      const float w = __expf(z);
      loc_w  += w;
      loc_w2 = fmaf(w, w, loc_w2);
    }
  }
  loc_w  = warp_sum_f32(loc_w);
  loc_w2 = warp_sum_f32(loc_w2);
  if (lane == 0) {
    s_scratch[wid]     = loc_w;
    s_scratch[8 + wid] = loc_w2;
  }
  __syncthreads();

  float g_w  = 0.0f;
  float g_w2 = 0.0f;
  for (int32_t w = 0; w < n_warps; ++w) {
    g_w  += s_scratch[w];
    g_w2 += s_scratch[8 + w];
  }
  const float pr = (g_w * g_w) / fmaxf(g_w2, 1.0e-12f);
  const int32_t raw_k = static_cast<int32_t>(ceilf(gamma * pr));
  const int32_t eff_elig = min(n_fin, n_elig);
  const int32_t k_eff = max(min(eff_k_min, eff_elig), min(eff_elig, raw_k));
  if (out_pr) *out_pr = pr;
  return k_eff;
}

}  // namespace device_detail
#endif

// =============================================================================
// 3. Zero-Embedder Pre-RoPE IR Key Semantic Boundary Detector
// =============================================================================

struct IrBoundaryConfig {
  bool    enabled  = false;  // STRATA_QSA_IR_CUT (default 0 = OFF)
  int32_t window_w = 16;     // STRATA_QSA_IR_CUT_W (clamped 2..128)
  int32_t min_seg  = 64;     // STRATA_QSA_IR_CUT_MIN_SEG
  int32_t max_seg  = 1024;   // STRATA_QSA_IR_CUT_MAX_SEG
  float   z_cut    = 1.5f;   // STRATA_QSA_IR_CUT_Z

  static inline IrBoundaryConfig defaults() noexcept {
    return IrBoundaryConfig{};
  }

  static inline IrBoundaryConfig from_env() {
    IrBoundaryConfig c{};
    c.enabled  = strata_env_bool("STRATA_QSA_IR_CUT", false);
    c.window_w = strata_env_int("STRATA_QSA_IR_CUT_W", 16, 2, kMaxIrBoundaryWin);
    c.min_seg  = strata_env_int("STRATA_QSA_IR_CUT_MIN_SEG", 64, 4, 65536);
    c.max_seg  = strata_env_int("STRATA_QSA_IR_CUT_MAX_SEG", 1024, c.min_seg, 262144);
    c.z_cut    = strata_env_float("STRATA_QSA_IR_CUT_Z", 1.5f, 0.1f, 8.0f);
    return c;
  }
};

struct IrBoundaryDecision {
  bool    cut         = false;
  bool    forced_max  = false;
  bool    rho_valid   = false;
  float   rho         = 1.0f;
  float   threshold   = 0.0f;
  int32_t seg_len     = 0;
};

// Streaming O(d_IR) detector:
//   K_{t-2w:t-w}^{IR}, K_{t-w:t}^{IR}, rho_t = cos(K_prev, K_curr)
//   cut(t) <=> dt >= L_max || (dt >= L_min && n_{t-1} >= 4 && rho_t < mu_{t-1} - z_c * sigma_{t-1})
class IrBoundaryDetector {
 public:
  IrBoundaryConfig cfg{};
  int32_t dim          = 0;
  int32_t total_steps  = 0;
  int32_t seg_len      = 0;
  int32_t n_obs        = 0;
  int32_t cuts_emitted = 0;
  double  mu_rho       = 0.0;
  double  m2_rho       = 0.0;

  void init(const IrBoundaryConfig& c, int32_t ir_dim) noexcept {
    cfg = c;
    cfg.window_w = std::max<int32_t>(2, std::min<int32_t>(cfg.window_w, kMaxIrBoundaryWin));
    cfg.min_seg  = std::max<int32_t>(4, cfg.min_seg);
    cfg.max_seg  = std::max<int32_t>(cfg.min_seg, cfg.max_seg);
    dim = std::max<int32_t>(1, std::min<int32_t>(ir_dim, kMaxIrHeadDim));
    reset();
  }

  void reset() noexcept {
    total_steps  = 0;
    seg_len      = 0;
    n_obs        = 0;
    cuts_emitted = 0;
    mu_rho       = 0.0;
    m2_rho       = 0.0;
    std::memset(ring_, 0, sizeof(ring_));
    std::memset(sum_prev_, 0, sizeof(sum_prev_));
    std::memset(sum_curr_, 0, sizeof(sum_curr_));
  }

  IrBoundaryDecision push(const float* k_ir) noexcept {
    IrBoundaryDecision dec{};
    if (!k_ir || dim <= 0) return dec;
    const int32_t w   = cfg.window_w;
    const int32_t cap = 2 * w;
    const int32_t idx_new = total_steps % cap;

    if (total_steps < w) {
      for (int32_t d = 0; d < dim; ++d) {
        const float v = std::isfinite(k_ir[d]) ? k_ir[d] : 0.0f;
        ring_[idx_new][d] = v;
        sum_prev_[d] += static_cast<double>(v);
      }
    } else if (total_steps < cap) {
      for (int32_t d = 0; d < dim; ++d) {
        const float v = std::isfinite(k_ir[d]) ? k_ir[d] : 0.0f;
        ring_[idx_new][d] = v;
        sum_curr_[d] += static_cast<double>(v);
      }
    } else {
      const int32_t idx_mid = (total_steps - w) % cap;
      for (int32_t d = 0; d < dim; ++d) {
        const float v_old = ring_[idx_new][d];
        const float v_mid = ring_[idx_mid][d];
        const float v_new = std::isfinite(k_ir[d]) ? k_ir[d] : 0.0f;
        sum_prev_[d] += static_cast<double>(v_mid) - static_cast<double>(v_old);
        sum_curr_[d] += static_cast<double>(v_new) - static_cast<double>(v_mid);
        ring_[idx_new][d] = v_new;
      }
      // Periodic exact recompute from ring buffer every 1024 steps (matches Zig RECOMPUTE_INTERVAL)
      if (((total_steps + 1) & 1023) == 0) {
        for (int32_t d = 0; d < dim; ++d) {
          sum_prev_[d] = 0.0;
          sum_curr_[d] = 0.0;
        }
        const int32_t prev_start = (total_steps + 1 - cap) % cap;
        const int32_t curr_start = (total_steps + 1 - w) % cap;
        for (int32_t j = 0; j < w; ++j) {
          const int32_t ip = (prev_start + j) % cap;
          const int32_t ic = (curr_start + j) % cap;
          for (int32_t d = 0; d < dim; ++d) {
            sum_prev_[d] += static_cast<double>(ring_[ip][d]);
            sum_curr_[d] += static_cast<double>(ring_[ic][d]);
          }
        }
      }
    }

    ++total_steps;
    ++seg_len;
    dec.seg_len = seg_len;

    if (total_steps >= cap) {
      double dot = 0.0, n_a = 0.0, n_b = 0.0;
      for (int32_t d = 0; d < dim; ++d) {
        const double a = sum_prev_[d];
        const double b = sum_curr_[d];
        dot += a * b;
        n_a += a * a;
        n_b += b * b;
      }
      const double denom = std::sqrt(n_a * n_b);
      if (denom > 1.0e-8) {
        const double rho = std::max(-1.0, std::min(1.0, dot / denom));
        dec.rho       = static_cast<float>(rho);
        dec.rho_valid = true;

        // Evaluate cut strictly against PRIOR stats (mu_{t-1}, sigma_{t-1}, n_{t-1}) with
        // 1e-5 sigma noise floor (matches Zig SIGMA_NOISE_FLOOR) to prevent 1-ULP false cuts!
        const double sigma_prev = (n_obs >= 2)
            ? std::sqrt(std::max(0.0, m2_rho / static_cast<double>(n_obs - 1)))
            : 0.0;
        const double eff_sigma = std::max(sigma_prev, 1.0e-5);
        const double thresh = mu_rho - static_cast<double>(cfg.z_cut) * eff_sigma;
        dec.threshold = static_cast<float>(thresh);

        if (seg_len >= cfg.max_seg) {
          dec.cut        = true;
          dec.forced_max = true;
        } else if (seg_len >= cfg.min_seg && n_obs >= 4 && rho < thresh) {
          dec.cut = true;
        }

        // Update online Welford statistics with current rho_t
        ++n_obs;
        const double delta = rho - mu_rho;
        mu_rho += delta / static_cast<double>(n_obs);
        const double delta2 = rho - mu_rho;
        m2_rho += delta * delta2;
      } else if (seg_len >= cfg.max_seg) {
        dec.cut        = true;
        dec.forced_max = true;
      }
    } else if (seg_len >= cfg.max_seg) {
      dec.cut        = true;
      dec.forced_max = true;
    }

    if (dec.cut) {
      ++cuts_emitted;
      seg_len = 0;
    }
    return dec;
  }

 private:
  float  ring_[2 * kMaxIrBoundaryWin][kMaxIrHeadDim]{};
  double sum_prev_[kMaxIrHeadDim]{};
  double sum_curr_[kMaxIrHeadDim]{};
};

// Band 2 Local Cosine Minimum Boundary Snap (host C++ counterpart):
//   Evaluates rho_bar(x) = cos(K_{x-w:x}, K_{x:x+w}) across
//     x in [max(min_idx, cut_idx - snap_radius), min(max_idx, cut_idx + snap_radius)]
//   (clamped to valid window domain [window_w, n_toks - window_w]),
//   snapping x <- x* iff rho_bar(x*) + hysteresis < rho_bar(cut_idx).
//   Fails safe by returning `cut_idx` unchanged on invalid/non-finite inputs.
inline int32_t refine_ir_boundary_cut_local_min_host(const float* keys,
                                                     int32_t      n_toks,
                                                     int32_t      dim,
                                                     int32_t      cut_idx,
                                                     int32_t      min_idx,
                                                     int32_t      max_idx,
                                                     int32_t      window_w,
                                                     int32_t      snap_radius,
                                                     float        hysteresis = 1.0e-4f,
                                                     float*       out_best_rho = nullptr) noexcept {
  if (!keys || n_toks <= 0 || dim <= 0 || window_w <= 0 || snap_radius <= 0 ||
      !std::isfinite(hysteresis) || hysteresis < 0.0f) {
    return cut_idx;
  }
  if (cut_idx < window_w || cut_idx + window_w > n_toks) {
    return cut_idx;
  }

  const int32_t lo = std::max<int32_t>(std::max<int32_t>(min_idx, cut_idx - snap_radius), window_w);
  const int32_t hi = std::min<int32_t>(std::min<int32_t>(max_idx, cut_idx + snap_radius), n_toks - window_w);
  if (lo > hi) {
    return cut_idx;
  }

  auto eval_rho_bar = [&](int32_t x, double& out_rho) -> bool {
    if (x < window_w || x + window_w > n_toks) return false;
    double dot   = 0.0;
    double nl_sq = 0.0;
    double nr_sq = 0.0;
    for (int32_t d = 0; d < dim; ++d) {
      double sl = 0.0;
      double sr = 0.0;
      for (int32_t j = 0; j < window_w; ++j) {
        const float vl = keys[static_cast<size_t>(x - window_w + j) * static_cast<size_t>(dim) + static_cast<size_t>(d)];
        const float vr = keys[static_cast<size_t>(x + j) * static_cast<size_t>(dim) + static_cast<size_t>(d)];
        if (!std::isfinite(vl) || !std::isfinite(vr)) return false;
        sl += static_cast<double>(vl);
        sr += static_cast<double>(vr);
      }
      dot   += sl * sr;
      nl_sq += sl * sl;
      nr_sq += sr * sr;
    }
    const double denom = std::sqrt(nl_sq * nr_sq);
    if (!(denom > 1.0e-8) || !std::isfinite(denom) || !std::isfinite(dot)) return false;
    out_rho = std::max(-1.0, std::min(1.0, dot / denom));
    return std::isfinite(out_rho);
  };

  double rho_orig = 0.0;
  if (!eval_rho_bar(cut_idx, rho_orig)) {
    return cut_idx;
  }

  int32_t best_x   = cut_idx;
  double  best_rho = rho_orig;
  for (int32_t x = lo; x <= hi; ++x) {
    double rx = 0.0;
    if (!eval_rho_bar(x, rx)) continue;
    const bool strictly_better = (rx < best_rho);
    const bool tie_closer = (rx == best_rho) &&
                            (std::abs(x - cut_idx) < std::abs(best_x - cut_idx));
    if (strictly_better || tie_closer) {
      best_rho = rx;
      best_x   = x;
    }
  }

  if (best_x != cut_idx && (best_rho + static_cast<double>(hysteresis) < rho_orig)) {
    if (out_best_rho) *out_best_rho = static_cast<float>(best_rho);
    return best_x;
  }
  if (out_best_rho) *out_best_rho = static_cast<float>(rho_orig);
  return cut_idx;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
// Zero-spill GPU kernel computing sliding IR-key window cosine rho_t for a
// contiguous pre-RoPE key sequence [n_toks, head_dim] (FP16) under IR mask.
// Grid: n_toks (positions < 2*w write rho = 1.0f), Block: 128 threads.
static __global__ __launch_bounds__(128)
void k_ir_key_window_cosine_fp16(
    const __half* __restrict__ k_pre_rope,  // [n_toks, head_dim]
    int32_t                    n_toks,
    int32_t                    head_dim,
    int32_t                    window_w,
    IrSubspaceMask             ir_mask,
    float*        __restrict__ out_rho) {
  const int32_t t   = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (t >= n_toks) return;
  if (window_w < 1 || t + 1 < 2 * window_w) {
    if (tid == 0) out_rho[t] = 1.0f;
    return;
  }

  const int32_t n_warps = 128 / warpSize;
  const int32_t wid     = tid / warpSize;
  const int32_t lane    = tid & (warpSize - 1);

  float loc_dot = 0.0f;
  float loc_na  = 0.0f;
  float loc_nb  = 0.0f;
  const int32_t a0 = t + 1 - 2 * window_w;
  const int32_t b0 = t + 1 - window_w;

  for (int32_t d = tid; d < head_dim; d += 128) {
    if (!ir_mask.contains(d)) continue;
    float sa = 0.0f;
    float sb = 0.0f;
    for (int32_t j = 0; j < window_w; ++j) {
      sa += __half2float(__ldg(k_pre_rope + static_cast<size_t>(a0 + j) * head_dim + d));
      sb += __half2float(__ldg(k_pre_rope + static_cast<size_t>(b0 + j) * head_dim + d));
    }
    loc_dot = fmaf(sa, sb, loc_dot);
    loc_na  = fmaf(sa, sa, loc_na);
    loc_nb  = fmaf(sb, sb, loc_nb);
  }

  loc_dot = device_detail::warp_sum_f32(loc_dot);
  loc_na  = device_detail::warp_sum_f32(loc_na);
  loc_nb  = device_detail::warp_sum_f32(loc_nb);

  __shared__ float s_dot[8];
  __shared__ float s_na[8];
  __shared__ float s_nb[8];
  if (lane == 0) {
    s_dot[wid] = loc_dot;
    s_na[wid]  = loc_na;
    s_nb[wid]  = loc_nb;
  }
  __syncthreads();

  if (tid == 0) {
    float g_dot = 0.0f, g_na = 0.0f, g_nb = 0.0f;
    for (int32_t w = 0; w < n_warps; ++w) {
      g_dot += s_dot[w];
      g_na  += s_na[w];
      g_nb  += s_nb[w];
    }
    const float denom = sqrtf(fmaxf(0.0f, g_na * g_nb));
    const float rho   = (denom > 1.0e-8f) ? fmaxf(-1.0f, fminf(1.0f, g_dot / denom)) : 1.0f;
    out_rho[t] = rho;
  }
}
#endif

// =============================================================================
// 4. Training-Free Robust Median/MAD Attention Lock vs. Mirror Monitor
// =============================================================================

struct AttnLockMirrorConfig {
  bool    enabled       = false;  // STRATA_HYPERLOOP_ATTN_MONITOR (default 0 = OFF)
  float   z_thresh      = 2.0f;   // Robust z-score floor for peak significance
  float   lock_r_min    = 0.08f;  // Minimum peak isolation s_u for evidence Lock
  float   lock_m_coh    = 0.20f;  // Minimum top-1 vs top-2 excess margin M2 for Lock
  float   lock_pr_max   = 6.0f;   // Maximum effective support PR_* for sharp Lock
  float   mirror_m3_min = 0.15f;  // Minimum forward/reverse mirror ratio M3
  float   mirror_sym_th = 0.68f;  // Normalized fwd/rev geometric symmetry floor for Mirror
  int32_t peak_pad      = 2;      // Neighborhood radius excluded from distractor D_u

  static inline AttnLockMirrorConfig defaults() noexcept {
    return AttnLockMirrorConfig{};
  }

  static inline AttnLockMirrorConfig from_env() {
    AttnLockMirrorConfig c{};
    c.enabled       = strata_env_bool("STRATA_HYPERLOOP_ATTN_MONITOR", false);
    c.z_thresh      = strata_env_float("STRATA_ATTN_LOCK_Z_THRESH", 2.0f, 0.25f, 10.0f);
    c.lock_r_min    = strata_env_float("STRATA_ATTN_LOCK_R_MIN", 0.08f, 0.01f, 0.99f);
    c.lock_m_coh    = strata_env_float("STRATA_ATTN_LOCK_M_COH", 0.20f, 0.01f, 0.99f);
    c.lock_pr_max   = strata_env_float("STRATA_ATTN_LOCK_PR_MAX", 6.0f, 1.1f, 64.0f);
    c.mirror_m3_min = strata_env_float("STRATA_ATTN_MIRROR_M3_MIN", 0.15f, 0.01f, 0.99f);
    c.mirror_sym_th = strata_env_float("STRATA_ATTN_MIRROR_SYM_TH", 0.68f, 0.10f, 0.999f);
    c.peak_pad      = strata_env_int("STRATA_ATTN_LOCK_PEAK_PAD", 2, 0, 16);
    return c;
  }
};

struct AttnLockMirrorVerdict {
  bool  is_lock               = false;  // Sharp, isolated evidence Lock
  bool  is_mirror             = false;  // Self-echoing / symmetric diffuse Mirror loop
  bool  should_escalate_depth = false;  // Signal to Hyper-Loop: override high p1 -> deep pass!
  float median                = 0.0f;
  float sigma_rob             = 0.0f;
  float peak_excess           = 0.0f;   // P_u
  float isolation_su          = 0.0f;   // s_u = clip((P_u - D_u) / (P_u + 1e-12), 0, 1)
  float coherence_m2          = 0.0f;   // M_2 = (e_(1) - e_(2)) / (e_(1) + 1e-12)
  float pr_support            = 0.0f;   // PR_*(e)
  float mirror_m3             = 0.0f;   // M_3 from g_b = sqrt(s_fwd * s_rev)
  float mirror_sym            = 0.0f;   // Normalized fwd/rev geometric symmetry in [0, 1]
};

namespace host_detail {

inline float sorted_quantile(const float* sorted, int32_t n, float q) noexcept {
  if (!sorted || n <= 0) return 0.0f;
  if (n == 1) return sorted[0];
  const float pos = std::max<float>(0.0f, std::min<float>(1.0f, q)) * static_cast<float>(n - 1);
  const int32_t lo = static_cast<int32_t>(std::floor(pos));
  const int32_t hi = std::min<int32_t>(n - 1, lo + 1);
  const float frac = pos - static_cast<float>(lo);
  return sorted[lo] * (1.0f - frac) + sorted[hi] * frac;
}

}  // namespace host_detail

// Evaluate training-free Robust Median/MAD Attention Lock vs. Mirror Monitor.
// - `s_fwd[0..n-1]`: block attention scores (e.g. QSA block scores along sequence).
// - `s_rev[0..n-1]`: optional reverse-order / counter-direction attention scores
//                    (when nullptr, compares s_fwd[b] against s_fwd[n - 1 - b] to
//                    detect symmetric echo/repetition loops).
inline AttnLockMirrorVerdict evaluate_attn_lock_mirror(
    const float*                s_fwd,
    int32_t                     n_in,
    const AttnLockMirrorConfig& cfg,
    const float*                s_rev = nullptr) noexcept {
  AttnLockMirrorVerdict v{};
  if (!s_fwd || n_in < 2) return v;

  const int32_t n = std::min<int32_t>(n_in, kMaxMonitorBlocks);
  float vals[kMaxMonitorBlocks]{};
  float sorted[kMaxMonitorBlocks]{};
  int32_t n_valid = 0;
  double sum = 0.0;
  for (int32_t i = 0; i < n; ++i) {
    const float x = std::isfinite(s_fwd[i]) ? s_fwd[i] : 0.0f;
    vals[i] = x;
    sorted[n_valid++] = x;
    sum += static_cast<double>(x);
  }
  if (n_valid < 2) return v;

  std::sort(sorted, sorted + n_valid);
  const float med = host_detail::sorted_quantile(sorted, n_valid, 0.5f);

  float abs_dev[kMaxMonitorBlocks]{};
  const double mean = sum / static_cast<double>(n_valid);
  double var_sum = 0.0;
  for (int32_t i = 0; i < n_valid; ++i) {
    abs_dev[i] = std::fabs(vals[i] - med);
    const double d = static_cast<double>(vals[i]) - mean;
    var_sum += d * d;
  }
  std::sort(abs_dev, abs_dev + n_valid);
  const float mad_s = kMadToSigma * host_detail::sorted_quantile(abs_dev, n_valid, 0.5f);
  const float std_s = static_cast<float>(std::sqrt(var_sum / static_cast<double>(n_valid)));
  const float sigma = (mad_s > 1.0e-6f) ? mad_s : std::max<float>(std_s, 1.0e-6f);

  v.median    = med;
  v.sigma_rob = sigma;

  // Clipped robust z-scores z_rob in [-20, 20] and Q_0.75 baseline
  float z_rob[kMaxMonitorBlocks]{};
  float z_sorted[kMaxMonitorBlocks]{};
  for (int32_t i = 0; i < n_valid; ++i) {
    const float zr = std::max<float>(-20.0f, std::min<float>(20.0f, (vals[i] - med) / sigma));
    z_rob[i] = zr;
    z_sorted[i] = zr;
  }
  std::sort(z_sorted, z_sorted + n_valid);
  const float q75 = (n_valid >= 4) ? host_detail::sorted_quantile(z_sorted, n_valid, 0.75f) : 0.0f;

  // Excesses e_b = (z_rob_b - q75)_+, peak P_u, distractor D_u, top-2 margin M_2, PR_*(e)
  float exc[kMaxMonitorBlocks]{};
  float p_u = 0.0f;
  int32_t j_u = 0;
  double e_sum = 0.0, e2_sum = 0.0;
  float e_top1 = 0.0f, e_top2 = 0.0f;
  for (int32_t i = 0; i < n_valid; ++i) {
    const float eb = std::max<float>(0.0f, z_rob[i] - q75);
    exc[i] = eb;
    if (eb > p_u) {
      p_u = eb;
      j_u = i;
    }
    if (eb >= e_top1) {
      e_top2 = e_top1;
      e_top1 = eb;
    } else if (eb > e_top2) {
      e_top2 = eb;
    }
    e_sum  += static_cast<double>(eb);
    e2_sum += static_cast<double>(eb) * static_cast<double>(eb);
  }

  float d_u = 0.0f;
  for (int32_t i = 0; i < n_valid; ++i) {
    if (std::abs(i - j_u) > cfg.peak_pad && exc[i] > d_u) {
      d_u = exc[i];
    }
  }
  const float s_u = std::max<float>(0.0f, std::min<float>(1.0f, (p_u - d_u) / (p_u + 1.0e-12f)));
  const float m2  = (e_top1 > 1.0e-9f) ? ((e_top1 - e_top2) / (e_top1 + 1.0e-12f)) : 0.0f;
  const float pr2 = (e2_sum > 1.0e-12)
      ? static_cast<float>((e_sum * e_sum) / e2_sum)
      : static_cast<float>(n_valid);

  v.peak_excess  = p_u;
  v.isolation_su = s_u;
  v.coherence_m2 = m2;
  v.pr_support   = pr2;

  v.is_lock = (p_u >= cfg.z_thresh) &&
              (s_u >= cfg.lock_r_min) &&
              (m2 >= cfg.lock_m_coh) &&
              (pr2 <= cfg.lock_pr_max);

  // Forward / reverse attention symmetry geometric mean g_b = sqrt(s_fwd_+ * s_rev_+)
  float g[kMaxMonitorBlocks]{};
  float g_min = 1.0e30f;
  double g_sum = 0.0;
  double fwd_pos_sum = 0.0;
  double rev_pos_sum = 0.0;
  for (int32_t i = 0; i < n_valid; ++i) {
    const float sf = std::max<float>(0.0f, vals[i]);
    const float sr_raw = (s_rev != nullptr)
        ? (std::isfinite(s_rev[i]) ? s_rev[i] : 0.0f)
        : vals[n_valid - 1 - i];
    const float sr = std::max<float>(0.0f, sr_raw);
    const float gb = std::sqrt(sf * sr);
    g[i] = gb;
    if (gb < g_min) g_min = gb;
    g_sum += static_cast<double>(gb);
    fwd_pos_sum += static_cast<double>(sf);
    rev_pos_sum += static_cast<double>(sr);
  }
  float gp_top1 = 0.0f, gp_top2 = 0.0f;
  for (int32_t i = 0; i < n_valid; ++i) {
    const float gp = std::max<float>(0.0f, g[i] - g_min);
    if (gp >= gp_top1) {
      gp_top2 = gp_top1;
      gp_top1 = gp;
    } else if (gp > gp_top2) {
      gp_top2 = gp;
    }
  }
  const float m3 = (gp_top1 > 1.0e-9f) ? ((gp_top1 - gp_top2) / (gp_top1 + 1.0e-9f)) : 0.0f;
  const double sym_denom = std::sqrt(fwd_pos_sum * rev_pos_sum);
  const float mirror_sym = (sym_denom > 1.0e-9)
      ? static_cast<float>(std::max(0.0, std::min(1.0, g_sum / sym_denom)))
      : 0.0f;

  v.mirror_m3  = m3;
  v.mirror_sym = mirror_sym;

  // Mirror fires when NOT cleanly locked onto an isolated evidence peak AND
  // either forward/reverse symmetry is high (self-echo/repetition loop) or
  // geometric-mean peak dominates diffuse attention.
  v.is_mirror = (!v.is_lock) && (n_valid >= 4) &&
                ((mirror_sym >= cfg.mirror_sym_th) ||
                 (gp_top1 > 1.0e-6f && m3 >= cfg.mirror_m3_min && pr2 > cfg.lock_pr_max));

  v.should_escalate_depth = v.is_mirror ||
                            (!v.is_lock && (pr2 > cfg.lock_pr_max) && (s_u < cfg.lock_r_min));
  return v;
}

}  // namespace coherence
}  // namespace strata
