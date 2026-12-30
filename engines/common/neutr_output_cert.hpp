// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// neutr_output_cert.hpp — Certified Output-Ball, Subspace-Split IR+Ortho Key
//                         Envelope, Exact Fractional Support sigma_Y(p),
//                         Multi-Head Minkowski Sum sigma_O(p), Exact Greedy
//                         Argmax Certificate, and Anytime Cold-Block Pull
//
// Pure header-only C++17/C++20 + CUDA host/device primitives with zero external
// dependencies. Every primitive is finite-safe and fail-closed (+inf / false / -1)
// on NaN, Inf, or invalid domain inputs.
//
// Core Mathematical Primitives:
//   1. Sharp tanh(Delta/4) Softmax Output-Diameter Bound (Band 5):
//        - Exact RoPE shift logit error bound:
//            |omega_t^*| <= (2 / sqrt(d)) * sum_{0 <= j < d_r/2}
//                           ||q_{[j]}||_2 * ||k_hat_{[j]}||_2 *
//                           |sin(theta_j * (delta_true - delta_comp) / 2)|
//        - Sharp active output-ball radius:
//            r_A = diam(V_A) * tanh((max_t delta_hi[t] - min_t delta_lo[t]) / 4)
//                + sum_{t in A} pi[t] * ||v_t - v_hat_t||_2
//   2. Subspace-Split IR + Orthogonal Residual Key Envelope (Band 5):
//        Q = scale * q, Q_ir = Pi * Q, Q_perp = (I - Pi^T Pi) * Q
//        a_lo = <Q_ir, mu_ir> - (||Q_ir||_2 * rho_ir + ||Q_perp||_2 * ortho_d)
//        a_hi = <Q_ir, mu_ir> + (||Q_ir||_2 * rho_ir + ||Q_perp||_2 * ortho_d)
//        z_lo = blk_cnt * exp(a_lo - shift), z_hi = blk_cnt * exp(a_hi - shift)
//   3. Exact Fractional Support Function sigma_Y(p) in O(|J| log |J|) (Band 6):
//        sigma_Y(p) = max_{0 <= k <= |J|} (sum m_(j)^(k) b_(j)) / (sum m_(j)^(k))
//        where b_j = <p, c_j> + r_j * ||p||_2, sorted descending b_(1) >= ... >= b_(|J|),
//        and m_(j)^(k) = (j < k) ? U_(j) : L_(j).
//        Verified equivalent to the unique Dinkelbach root:
//        min { s : sum_j [L_j(b_j - s) + (U_j - L_j) max(b_j - s, 0)] <= 0 }.
//   4. Value-Aware Output Error Radius (Host & Zero-Spill Device):
//        max_{y in Y} ||y - c_active||_2
//          <= max_{m in [L, U]} (z_ex * r_active + sum_b m_b (||c_b - c_active||_2 + r_b))
//                             / (z_ex + sum_b m_b)
//   5. Exact Additive Multi-Head Minkowski Sum sigma_O(p) & Exact Greedy Argmax
//      Certificate (Band 6):
//        sigma_O(p) = <p, b> + sum_h sigma_{Y_h}(W_h^T p)
//        certified <=> max_{j != k} (sigma_O(w_j - w_k) + beta_j - beta_k) < 0
//   6. Anytime Greedy Cold-Block Pull Selector:
//        b* = argmax_{b in B} U_b * (||c_b - c_active||_2 + r_b)
// =============================================================================
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#ifndef NEUTR_OC_HD
#  if defined(__CUDACC__) || defined(__HIPCC__)
#    define NEUTR_OC_HD __host__ __device__
#  else
#    define NEUTR_OC_HD
#  endif
#endif

#ifndef NEUTR_OC_HD_INLINE
#  if defined(__CUDACC__) || defined(__HIPCC__)
#    define NEUTR_OC_HD_INLINE __host__ __device__ __forceinline__
#  else
#    define NEUTR_OC_HD_INLINE inline
#  endif
#endif

namespace neutr_output_cert {

namespace detail {

NEUTR_OC_HD_INLINE double pos_inf() noexcept {
#if defined(__CUDA_ARCH__)
  return __longlong_as_double(0x7FF0000000000000LL);
#else
  return std::numeric_limits<double>::infinity();
#endif
}

NEUTR_OC_HD_INLINE double neg_inf() noexcept {
#if defined(__CUDA_ARCH__)
  return __longlong_as_double(static_cast<long long>(0xFFF0000000000000ULL));
#else
  return -std::numeric_limits<double>::infinity();
#endif
}

NEUTR_OC_HD_INLINE bool is_finite_f64(double x) noexcept {
#if defined(__CUDA_ARCH__)
  return isfinite(x);
#else
  return std::isfinite(x);
#endif
}

NEUTR_OC_HD_INLINE bool is_finite_f32(float x) noexcept {
#if defined(__CUDA_ARCH__)
  return isfinite(x);
#else
  return std::isfinite(x);
#endif
}

NEUTR_OC_HD_INLINE double nextafter_up_2ulp(double x) noexcept {
  if (!is_finite_f64(x)) return x;
#if defined(__CUDA_ARCH__)
  double y = ::nextafter(x, pos_inf());
  y = ::nextafter(y, pos_inf());
  return y;
#else
  double y = std::nextafter(x, pos_inf());
  y = std::nextafter(y, pos_inf());
  return y;
#endif
}

NEUTR_OC_HD_INLINE double nextafter_down_2ulp(double x) noexcept {
  if (!is_finite_f64(x)) return x;
#if defined(__CUDA_ARCH__)
  double y = ::nextafter(x, neg_inf());
  y = ::nextafter(y, neg_inf());
  return y;
#else
  double y = std::nextafter(x, neg_inf());
  y = std::nextafter(y, neg_inf());
  return y;
#endif
}

NEUTR_OC_HD_INLINE bool mask_contains(const uint32_t* mask_words, int32_t c) noexcept {
  return ((mask_words[c >> 5] >> (c & 31)) & 1u) != 0u;
}

// In-place descending index sort on caller-provided scratch buffer `order[0..n-1]`.
// Uses insertion sort on GPU device (zero recursion, zero local memory, ideal for
// small n <= 32 in shared memory) and std::sort O(n log n) on host.
NEUTR_OC_HD_INLINE void sort_indices_desc(
    const double* vals, int32_t n, int32_t* order) noexcept {
  for (int32_t i = 0; i < n; ++i) {
    order[i] = i;
  }
#if defined(__CUDA_ARCH__)
  for (int32_t i = 1; i < n; ++i) {
    const int32_t key_idx = order[i];
    const double  key_val = vals[key_idx];
    int32_t j = i - 1;
    while (j >= 0 && vals[order[j]] < key_val) {
      order[j + 1] = order[j];
      --j;
    }
    order[j + 1] = key_idx;
  }
#else
  std::sort(order, order + n, [vals](int32_t a, int32_t b) noexcept {
    if (vals[a] != vals[b]) return vals[a] > vals[b];
    return a < b;
  });
#endif
}

}  // namespace detail

// =============================================================================
// 1. Sharp tanh(Delta / 4) Softmax Output-Diameter Bound (Band 5)
// =============================================================================

// Exact RoPE relative-position shift logit error bound:
//   |omega_t^*| <= (2 / sqrt(d_total)) * sum_{0 <= j < d_rope / 2}
//                    ||q_{[j]}||_2 * ||k_hat_{[j]}||_2 *
//                    |sin(theta_j * (delta_true - delta_comp) / 2)|
// where NeoX pair [j] = (j, j + d_rope / 2).
// Fail-closed (+inf) on invalid dims, null pointers (when d_rope > 0), or NaN/Inf.
template <typename ThetaT>
NEUTR_OC_HD inline double rope_shift_logit_bound(
    const float*  q,
    const float*  k_hat,
    const ThetaT* theta,
    int32_t       d_rope,
    int32_t       d_total,
    double        delta_true,
    double        delta_comp) noexcept {
  if (d_total <= 0 || d_rope < 0 || d_rope > d_total || (d_rope & 1) != 0) {
    return detail::pos_inf();
  }
  if (!detail::is_finite_f64(delta_true) || !detail::is_finite_f64(delta_comp)) {
    return detail::pos_inf();
  }
  if (d_rope == 0) {
    return 0.0;
  }
  if (q == nullptr || k_hat == nullptr || theta == nullptr) {
    return detail::pos_inf();
  }

  const int32_t half_r = d_rope >> 1;
  const double  d_diff = delta_true - delta_comp;
  if (!detail::is_finite_f64(d_diff)) {
    return detail::pos_inf();
  }

  double acc = 0.0;
  for (int32_t j = 0; j < half_r; ++j) {
    const double q0 = static_cast<double>(q[j]);
    const double q1 = static_cast<double>(q[j + half_r]);
    const double k0 = static_cast<double>(k_hat[j]);
    const double k1 = static_cast<double>(k_hat[j + half_r]);
    const double th = static_cast<double>(theta[j]);
    if (!detail::is_finite_f64(q0) || !detail::is_finite_f64(q1) ||
        !detail::is_finite_f64(k0) || !detail::is_finite_f64(k1) ||
        !detail::is_finite_f64(th)) {
      return detail::pos_inf();
    }
    const double q_norm = std::sqrt(q0 * q0 + q1 * q1);
    const double k_norm = std::sqrt(k0 * k0 + k1 * k1);
    const double half_angle = 0.5 * th * d_diff;
    if (!detail::is_finite_f64(half_angle)) {
      return detail::pos_inf();
    }
    acc += q_norm * k_norm * std::fabs(std::sin(half_angle));
  }

  const double bound = (2.0 / std::sqrt(static_cast<double>(d_total))) * acc;
  return detail::is_finite_f64(bound) ? bound : detail::pos_inf();
}

// Exact pairwise Euclidean diameter max_{0 <= j < k < n} ||v_j - v_k||_2.
// Fail-closed (+inf) on invalid dimensions, null pointer, or non-finite values.
NEUTR_OC_HD inline double value_diameter_exact(
    const float* v, int32_t n, int32_t dv) noexcept {
  if (v == nullptr || n <= 0 || dv <= 0) {
    return detail::pos_inf();
  }
  for (int32_t t = 0; t < n; ++t) {
    const float* vt = v + static_cast<size_t>(t) * static_cast<size_t>(dv);
    for (int32_t d = 0; d < dv; ++d) {
      if (!detail::is_finite_f32(vt[d])) {
        return detail::pos_inf();
      }
    }
  }
  if (n == 1) {
    return 0.0;
  }

  double max_sq = 0.0;
  for (int32_t j = 0; j < n; ++j) {
    const float* vj = v + static_cast<size_t>(j) * static_cast<size_t>(dv);
    for (int32_t k = j + 1; k < n; ++k) {
      const float* vk = v + static_cast<size_t>(k) * static_cast<size_t>(dv);
      double sq = 0.0;
      for (int32_t d = 0; d < dv; ++d) {
        const double diff = static_cast<double>(vj[d]) - static_cast<double>(vk[d]);
        sq += diff * diff;
      }
      if (!detail::is_finite_f64(sq)) {
        return detail::pos_inf();
      }
      if (sq > max_sq) {
        max_sq = sq;
      }
    }
  }
  const double diam = std::sqrt(max_sq);
  return detail::is_finite_f64(diam) ? diam : detail::pos_inf();
}

// O(n * dv) sound diameter upper bound from any reference center:
//   max_{j, k} ||v_j - v_k||_2 <= 2 * max_j ||v_j - center||_2.
// Zero local arrays; safe on both host and CUDA device.
template <typename CenterT>
NEUTR_OC_HD inline double value_diameter_from_center(
    const float* v, const CenterT* center, int32_t n, int32_t dv) noexcept {
  if (v == nullptr || center == nullptr || n <= 0 || dv <= 0) {
    return detail::pos_inf();
  }
  for (int32_t d = 0; d < dv; ++d) {
    if (!detail::is_finite_f64(static_cast<double>(center[d]))) {
      return detail::pos_inf();
    }
  }
  double max_sq = 0.0;
  for (int32_t j = 0; j < n; ++j) {
    const float* vj = v + static_cast<size_t>(j) * static_cast<size_t>(dv);
    double sq = 0.0;
    for (int32_t d = 0; d < dv; ++d) {
      const double val = static_cast<double>(vj[d]);
      if (!detail::is_finite_f64(val)) {
        return detail::pos_inf();
      }
      const double diff = val - static_cast<double>(center[d]);
      sq += diff * diff;
    }
    if (!detail::is_finite_f64(sq)) {
      return detail::pos_inf();
    }
    if (sq > max_sq) {
      max_sq = sq;
    }
  }
  if (n == 1) {
    return 0.0;
  }
  const double diam = 2.0 * std::sqrt(max_sq);
  return detail::is_finite_f64(diam) ? diam : detail::pos_inf();
}

// Host O(n * dv) fast diameter upper bound: 2 * max_j ||v_j - mean_v||_2.
inline double value_diameter_fast_upper(const float* v, int32_t n, int32_t dv) {
  if (v == nullptr || n <= 0 || dv <= 0) {
    return detail::pos_inf();
  }
  std::vector<double> mean_v(static_cast<size_t>(dv), 0.0);
  const double inv_n = 1.0 / static_cast<double>(n);
  for (int32_t j = 0; j < n; ++j) {
    const float* vj = v + static_cast<size_t>(j) * static_cast<size_t>(dv);
    for (int32_t d = 0; d < dv; ++d) {
      const double val = static_cast<double>(vj[d]);
      if (!detail::is_finite_f64(val)) {
        return detail::pos_inf();
      }
      mean_v[static_cast<size_t>(d)] += val;
    }
  }
  for (int32_t d = 0; d < dv; ++d) {
    mean_v[static_cast<size_t>(d)] *= inv_n;
  }
  return value_diameter_from_center(v, mean_v.data(), n, dv);
}

// Sharp active output-ball radius (Band 5):
//   r_A = diam(V_A) * tanh((max_t delta_hi[t] - min_t delta_lo[t]) / 4)
//       + sum_{t in A} pi[t] * ||v_exact[t] - v_hat[t]||_2
// Uses exact pairwise diameter when (!use_fast_diameter && n_active <= 256),
// and the conservative O(n * dv) 2 * max_j ||v_j - mean_v||_2 bound otherwise.
// Fail-closed (+inf) on invalid inputs, non-unit/negative pi, delta_lo > delta_hi,
// or any NaN/Inf.
template <typename PiT, typename DeltaT>
inline double active_output_ball_radius(
    const float*  v_exact,
    const float*  v_hat,
    const PiT*    pi,
    const DeltaT* delta_lo,
    const DeltaT* delta_hi,
    int32_t       n_active,
    int32_t       dv,
    bool          use_fast_diameter = false) {
  if (v_exact == nullptr || v_hat == nullptr || pi == nullptr ||
      delta_lo == nullptr || delta_hi == nullptr || n_active <= 0 || dv <= 0) {
    return detail::pos_inf();
  }

  double min_lo = detail::pos_inf();
  double max_hi = detail::neg_inf();
  double pi_sum = 0.0;
  double val_err_sum = 0.0;
  double max_v_norm_sq = 0.0;

  for (int32_t t = 0; t < n_active; ++t) {
    const double pt = static_cast<double>(pi[t]);
    const double lo = static_cast<double>(delta_lo[t]);
    const double hi = static_cast<double>(delta_hi[t]);
    if (!detail::is_finite_f64(pt) || pt < 0.0 ||
        !detail::is_finite_f64(lo) || !detail::is_finite_f64(hi) || !(lo <= hi)) {
      return detail::pos_inf();
    }
    pi_sum += pt;
    if (lo < min_lo) min_lo = lo;
    if (hi > max_hi) max_hi = hi;

    const float* ve = v_exact + static_cast<size_t>(t) * static_cast<size_t>(dv);
    const float* vh = v_hat + static_cast<size_t>(t) * static_cast<size_t>(dv);
    double diff_sq = 0.0;
    double v_norm_sq = 0.0;
    for (int32_t d = 0; d < dv; ++d) {
      const double ev = static_cast<double>(ve[d]);
      const double hv = static_cast<double>(vh[d]);
      if (!detail::is_finite_f64(ev) || !detail::is_finite_f64(hv)) {
        return detail::pos_inf();
      }
      v_norm_sq += ev * ev;
      const double diff = ev - hv;
      diff_sq += diff * diff;
    }
    if (!detail::is_finite_f64(diff_sq) || !detail::is_finite_f64(v_norm_sq)) {
      return detail::pos_inf();
    }
    if (v_norm_sq > max_v_norm_sq) max_v_norm_sq = v_norm_sq;
    val_err_sum += pt * std::sqrt(diff_sq);
  }

  if (!detail::is_finite_f64(pi_sum) || std::fabs(pi_sum - 1.0) > 1.0e-4) {
    return detail::pos_inf();
  }

  const double span = max_hi - min_lo;
  if (!detail::is_finite_f64(span) || span < 0.0) {
    return detail::pos_inf();
  }

  const double diam = (!use_fast_diameter && n_active <= 256)
                          ? value_diameter_exact(v_exact, n_active, dv)
                          : value_diameter_fast_upper(v_exact, n_active, dv);
  if (!detail::is_finite_f64(diam)) {
    return detail::pos_inf();
  }

  // Include Higham summation rounding guard on |1 - sum(pi)| so catastrophic
  // cancellation near pi_sum ~= 1.0 never underestimates large-||v|| norm drift.
  const double sum_ulp_guard =
      (n_active > 1 || pi_sum != 1.0)
          ? (static_cast<double>(n_active) * 2.220446049250313e-16)
          : 0.0;
  const double norm_drift = (std::fabs(1.0 - pi_sum) + sum_ulp_guard) * std::sqrt(max_v_norm_sq);
  const double r_a_raw = diam * std::tanh(0.25 * span) + val_err_sum + norm_drift;
  const double r_a     = (r_a_raw > 0.0) ? detail::nextafter_up_2ulp(r_a_raw) : r_a_raw;
  return detail::is_finite_f64(r_a) ? r_a : detail::pos_inf();
}

// =============================================================================
// 2. Subspace-Split IR + Orthogonal Residual Key Envelope (Band 5)
// =============================================================================

// Compute exact IR centroid `out_mu_ir[0..dim-1]` (0 outside IR mask), exact IR
// Euclidean radius `out_rho_ir = max_t ||k_{t,ir} - mu_ir||_2` (accounting for
// FP32 storage of `out_mu_ir`), and exact orthogonal residual norm bound
// `out_ortho_d = max_t ||k_{t,perp}||_2`.
// Returns false (fail-closed) on invalid inputs or NaN/Inf.
NEUTR_OC_HD inline bool compute_ir_ortho_block_envelope(
    const float*    keys,
    int32_t         n_keys,
    int32_t         dim,
    const uint32_t* ir_mask_words,
    float*          out_mu_ir,
    double*         out_rho_ir,
    double*         out_ortho_d) noexcept {
  if (out_rho_ir != nullptr) *out_rho_ir = detail::pos_inf();
  if (out_ortho_d != nullptr) *out_ortho_d = detail::pos_inf();
  if (keys == nullptr || ir_mask_words == nullptr || out_mu_ir == nullptr ||
      out_rho_ir == nullptr || out_ortho_d == nullptr || n_keys <= 0 || dim <= 0) {
    return false;
  }

  const double inv_n = 1.0 / static_cast<double>(n_keys);
  for (int32_t c = 0; c < dim; ++c) {
    if (detail::mask_contains(ir_mask_words, c)) {
      double s = 0.0;
      for (int32_t t = 0; t < n_keys; ++t) {
        const float kv = keys[static_cast<size_t>(t) * static_cast<size_t>(dim) + static_cast<size_t>(c)];
        if (!detail::is_finite_f32(kv)) {
          return false;
        }
        s += static_cast<double>(kv);
      }
      const double mean_c = s * inv_n;
      const float  mean_f = static_cast<float>(mean_c);
      if (!detail::is_finite_f32(mean_f)) {
        return false;
      }
      out_mu_ir[c] = mean_f;
    } else {
      out_mu_ir[c] = 0.0f;
    }
  }

  double max_ir_sq = 0.0;
  double max_perp_sq = 0.0;
  for (int32_t t = 0; t < n_keys; ++t) {
    const float* kt = keys + static_cast<size_t>(t) * static_cast<size_t>(dim);
    double ir_sq = 0.0;
    double perp_sq = 0.0;
    for (int32_t c = 0; c < dim; ++c) {
      const double kv = static_cast<double>(kt[c]);
      if (!detail::is_finite_f64(kv)) {
        return false;
      }
      if (detail::mask_contains(ir_mask_words, c)) {
        const double diff = kv - static_cast<double>(out_mu_ir[c]);
        ir_sq += diff * diff;
      } else {
        perp_sq += kv * kv;
      }
    }
    if (!detail::is_finite_f64(ir_sq) || !detail::is_finite_f64(perp_sq)) {
      return false;
    }
    if (ir_sq > max_ir_sq) max_ir_sq = ir_sq;
    if (perp_sq > max_perp_sq) max_perp_sq = perp_sq;
  }

  const double rho_raw = std::sqrt(max_ir_sq);
  const double od_raw  = std::sqrt(max_perp_sq);
  const double rho     = (rho_raw > 0.0) ? detail::nextafter_up_2ulp(rho_raw) : 0.0;
  const double od      = (od_raw > 0.0) ? detail::nextafter_up_2ulp(od_raw) : 0.0;
  if (!detail::is_finite_f64(rho) || !detail::is_finite_f64(od)) {
    return false;
  }
  *out_rho_ir  = rho;
  *out_ortho_d = od;
  return true;
}

// Overflow-safe shifted Subspace-Split IR + Orthogonal Residual Key Envelope:
//   Q = scale * q, Q_ir = Pi * Q, Q_perp = (I - Pi^T Pi) * Q
//   a_lo = <Q_ir, mu_ir> - (||Q_ir||_2 * rho_ir + ||Q_perp||_2 * ortho_d)
//   a_hi = <Q_ir, mu_ir> + (||Q_ir||_2 * rho_ir + ||Q_perp||_2 * ortho_d)
//   z_lo = blk_cnt * exp(a_lo - logit_shift)
//   z_hi = blk_cnt * exp(a_hi - logit_shift)
// Fail-closed: sets a_lo=-inf, a_hi=+inf, z_lo=0, z_hi=+inf and returns false
// on any invalid parameter, NaN/Inf input, or non-finite z_hi overflow.
NEUTR_OC_HD inline bool ir_ortho_key_logit_bounds_shifted(
    const float*    q,
    const uint32_t* ir_mask_words,
    int32_t         dim,
    const float*    mu_ir,
    double          rho_ir,
    double          ortho_d,
    int32_t         blk_cnt,
    double          scale,
    double          logit_shift,
    double*         a_lo,
    double*         a_hi,
    double*         z_lo,
    double*         z_hi) noexcept {
  if (a_lo != nullptr) *a_lo = detail::neg_inf();
  if (a_hi != nullptr) *a_hi = detail::pos_inf();
  if (z_lo != nullptr) *z_lo = 0.0;
  if (z_hi != nullptr) *z_hi = detail::pos_inf();

  if (q == nullptr || ir_mask_words == nullptr || a_lo == nullptr || a_hi == nullptr ||
      dim <= 0 || blk_cnt <= 0 ||
      !detail::is_finite_f64(rho_ir) || rho_ir < 0.0 ||
      !detail::is_finite_f64(ortho_d) || ortho_d < 0.0 ||
      !detail::is_finite_f64(scale) || !detail::is_finite_f64(logit_shift)) {
    return false;
  }

  double dot_ir = 0.0;
  double q_ir_sq = 0.0;
  double q_perp_sq = 0.0;

  for (int32_t c = 0; c < dim; ++c) {
    const double q_raw = static_cast<double>(q[c]);
    if (!detail::is_finite_f64(q_raw)) {
      return false;
    }
    const double qc = q_raw * scale;
    if (!detail::is_finite_f64(qc)) {
      return false;
    }
    if (detail::mask_contains(ir_mask_words, c)) {
      if (mu_ir == nullptr) {
        return false;
      }
      const double mc = static_cast<double>(mu_ir[c]);
      if (!detail::is_finite_f64(mc)) {
        return false;
      }
      dot_ir  += qc * mc;
      q_ir_sq += qc * qc;
    } else {
      q_perp_sq += qc * qc;
    }
  }

  const double margin = std::sqrt(q_ir_sq) * rho_ir + std::sqrt(q_perp_sq) * ortho_d;
  const double lo = detail::nextafter_down_2ulp(dot_ir - margin);
  const double hi = detail::nextafter_up_2ulp(dot_ir + margin);
  if (!detail::is_finite_f64(margin) || !detail::is_finite_f64(lo) || !detail::is_finite_f64(hi)) {
    return false;
  }

  *a_lo = lo;
  *a_hi = hi;

  if (z_lo != nullptr || z_hi != nullptr) {
    const double cnt_d = static_cast<double>(blk_cnt);
    const double zlo_v = cnt_d * std::exp(lo - logit_shift);
    const double zhi_v = cnt_d * std::exp(hi - logit_shift);
    if (!detail::is_finite_f64(zlo_v) || !detail::is_finite_f64(zhi_v)) {
      if (z_lo != nullptr) *z_lo = detail::is_finite_f64(zlo_v) ? zlo_v : 0.0;
      if (z_hi != nullptr) *z_hi = detail::pos_inf();
      return false;
    }
    if (z_lo != nullptr) *z_lo = zlo_v;
    if (z_hi != nullptr) *z_hi = zhi_v;
  }
  return true;
}

// Unshifted Subspace-Split IR + Orthogonal Residual Key Envelope (logit_shift = 0).
NEUTR_OC_HD inline bool ir_ortho_key_logit_bounds(
    const float*    q,
    const uint32_t* ir_mask_words,
    int32_t         dim,
    const float*    mu_ir,
    double          rho_ir,
    double          ortho_d,
    int32_t         blk_cnt,
    double          scale,
    double*         a_lo,
    double*         a_hi,
    double*         z_lo,
    double*         z_hi) noexcept {
  return ir_ortho_key_logit_bounds_shifted(
      q, ir_mask_words, dim, mu_ir, rho_ir, ortho_d, blk_cnt, scale, 0.0,
      a_lo, a_hi, z_lo, z_hi);
}

// =============================================================================
// 3. Exact Fractional Support Function sigma_Y(p) in O(|J| log |J|) (Band 6)
// =============================================================================

struct OutputBallGroup {
  double       L        = 0.0;
  double       U        = 0.0;
  const float* c        = nullptr;
  double       r        = 0.0;
  int32_t      block_id = -1;
};

struct ScalarBallGroup {
  double  L        = 0.0;
  double  U        = 0.0;
  double  d        = 0.0;
  int32_t block_id = -1;
};

// Device + Host zero-allocation exact fractional support solver on precomputed
// scalar scores b[0..n-1] and weight intervals [L[i], U[i]].
// `order_scratch` must point to caller-owned storage of at least `n_groups` int32_ts
// (e.g. __shared__ memory on GPU so zero local-memory spills occur).
NEUTR_OC_HD_INLINE double eval_fractional_support_scalars_scratch(
    const double* b,
    const double* L,
    const double* U,
    int32_t       n_groups,
    int32_t*      order_scratch,
    int32_t*      out_split_k = nullptr,
    bool          allow_zero_L_if_sum_pos = false) noexcept {
  if (out_split_k != nullptr) *out_split_k = -1;
  if (b == nullptr || L == nullptr || U == nullptr || order_scratch == nullptr || n_groups <= 0) {
    return detail::pos_inf();
  }

  double sum_L = 0.0;
  for (int32_t i = 0; i < n_groups; ++i) {
    const double bi = b[i];
    const double li = L[i];
    const double ui = U[i];
    if (!detail::is_finite_f64(bi) || !detail::is_finite_f64(li) || !detail::is_finite_f64(ui)) {
      return detail::pos_inf();
    }
    if (allow_zero_L_if_sum_pos) {
      if (!(li >= 0.0) || !(li <= ui)) {
        return detail::pos_inf();
      }
    } else {
      if (!(li > 0.0) || !(li <= ui)) {
        return detail::pos_inf();
      }
    }
    sum_L += li;
  }
  if (!(sum_L > 0.0) || !detail::is_finite_f64(sum_L)) {
    return detail::pos_inf();
  }

  detail::sort_indices_desc(b, n_groups, order_scratch);

  double num = 0.0;
  double den = 0.0;
  for (int32_t i = 0; i < n_groups; ++i) {
    const int32_t idx = order_scratch[i];
    num += L[idx] * b[idx];
    den += L[idx];
  }
  if (!detail::is_finite_f64(num) || !detail::is_finite_f64(den) || !(den > 0.0)) {
    return detail::pos_inf();
  }

  double  best_val = num / den;
  int32_t best_k   = 0;
  if (!detail::is_finite_f64(best_val)) {
    return detail::pos_inf();
  }

  for (int32_t k = 0; k < n_groups; ++k) {
    const int32_t idx = order_scratch[k];
    const double  du  = U[idx] - L[idx];
    num += du * b[idx];
    den += du;
    if (!detail::is_finite_f64(num) || !detail::is_finite_f64(den) || !(den > 0.0)) {
      return detail::pos_inf();
    }
    const double val = num / den;
    if (!detail::is_finite_f64(val)) {
      return detail::pos_inf();
    }
    if (val > best_val) {
      best_val = val;
      best_k   = k + 1;
    }
  }

  if (out_split_k != nullptr) *out_split_k = best_k;
  return best_val;
}

// Exact fractional support function sigma_Y(p) in O(|J| log |J|):
//   b_j = <p, c_j> + r_j * ||p||_2
//   validates 0 <= L_j <= U_j, sum_j L_j > 0, r_j >= 0, and finiteness (fail-closed +inf).
template <typename PT>
inline double eval_fractional_support(
    const PT*              p,
    int32_t                dim,
    const OutputBallGroup* groups,
    int32_t                n_groups,
    int32_t*               out_split_k = nullptr) {
  if (out_split_k != nullptr) *out_split_k = -1;
  if (p == nullptr || dim <= 0 || groups == nullptr || n_groups <= 0) {
    return detail::pos_inf();
  }

  double p_norm_sq = 0.0;
  for (int32_t d = 0; d < dim; ++d) {
    const double pd = static_cast<double>(p[d]);
    if (!detail::is_finite_f64(pd)) {
      return detail::pos_inf();
    }
    p_norm_sq += pd * pd;
  }
  const double p_norm = std::sqrt(p_norm_sq);
  if (!detail::is_finite_f64(p_norm)) {
    return detail::pos_inf();
  }

  std::vector<double>  b(static_cast<size_t>(n_groups));
  std::vector<double>  L(static_cast<size_t>(n_groups));
  std::vector<double>  U(static_cast<size_t>(n_groups));
  std::vector<int32_t> order(static_cast<size_t>(n_groups));

  double sum_L = 0.0;
  for (int32_t j = 0; j < n_groups; ++j) {
    const OutputBallGroup& g = groups[j];
    if (g.c == nullptr || !detail::is_finite_f64(g.L) || !detail::is_finite_f64(g.U) ||
        !detail::is_finite_f64(g.r) || !(g.L >= 0.0) || !(g.L <= g.U) || !(g.r >= 0.0)) {
      return detail::pos_inf();
    }
    sum_L += g.L;
    double dot = 0.0;
    for (int32_t d = 0; d < dim; ++d) {
      const double cd = static_cast<double>(g.c[d]);
      if (!detail::is_finite_f64(cd)) {
        return detail::pos_inf();
      }
      dot += static_cast<double>(p[d]) * cd;
    }
    const double bj = dot + g.r * p_norm;
    if (!detail::is_finite_f64(bj)) {
      return detail::pos_inf();
    }
    b[static_cast<size_t>(j)] = bj;
    L[static_cast<size_t>(j)] = g.L;
    U[static_cast<size_t>(j)] = g.U;
  }
  if (!(sum_L > 0.0) || !detail::is_finite_f64(sum_L)) {
    return detail::pos_inf();
  }

  return eval_fractional_support_scalars_scratch(
      b.data(), L.data(), U.data(), n_groups, order.data(), out_split_k, true);
}

// Same as eval_fractional_support, plus constructs the concrete maximizing
// feasible point `out_y_star[0..dim-1]` in Y achieving <p, y*> == sigma_Y(p).
template <typename PT>
inline double eval_fractional_support_with_witness(
    const PT*              p,
    int32_t                dim,
    const OutputBallGroup* groups,
    int32_t                n_groups,
    double*                out_y_star,
    int32_t*               out_split_k = nullptr) {
  if (out_split_k != nullptr) *out_split_k = -1;
  if (p == nullptr || dim <= 0 || groups == nullptr || n_groups <= 0) {
    return detail::pos_inf();
  }

  double p_norm_sq = 0.0;
  for (int32_t d = 0; d < dim; ++d) {
    const double pd = static_cast<double>(p[d]);
    if (!detail::is_finite_f64(pd)) {
      return detail::pos_inf();
    }
    p_norm_sq += pd * pd;
  }
  const double p_norm = std::sqrt(p_norm_sq);
  if (!detail::is_finite_f64(p_norm)) {
    return detail::pos_inf();
  }

  std::vector<double>  b(static_cast<size_t>(n_groups));
  std::vector<double>  L(static_cast<size_t>(n_groups));
  std::vector<double>  U(static_cast<size_t>(n_groups));
  std::vector<int32_t> order(static_cast<size_t>(n_groups));

  double sum_L = 0.0;
  for (int32_t j = 0; j < n_groups; ++j) {
    const OutputBallGroup& g = groups[j];
    if (g.c == nullptr || !detail::is_finite_f64(g.L) || !detail::is_finite_f64(g.U) ||
        !detail::is_finite_f64(g.r) || !(g.L >= 0.0) || !(g.L <= g.U) || !(g.r >= 0.0)) {
      return detail::pos_inf();
    }
    sum_L += g.L;
    double dot = 0.0;
    for (int32_t d = 0; d < dim; ++d) {
      const double cd = static_cast<double>(g.c[d]);
      if (!detail::is_finite_f64(cd)) {
        return detail::pos_inf();
      }
      dot += static_cast<double>(p[d]) * cd;
    }
    const double bj = dot + g.r * p_norm;
    if (!detail::is_finite_f64(bj)) {
      return detail::pos_inf();
    }
    b[static_cast<size_t>(j)] = bj;
    L[static_cast<size_t>(j)] = g.L;
    U[static_cast<size_t>(j)] = g.U;
  }
  if (!(sum_L > 0.0) || !detail::is_finite_f64(sum_L)) {
    return detail::pos_inf();
  }

  int32_t best_k = -1;
  const double val = eval_fractional_support_scalars_scratch(
      b.data(), L.data(), U.data(), n_groups, order.data(), &best_k, true);
  if (out_split_k != nullptr) *out_split_k = best_k;
  if (!detail::is_finite_f64(val) || best_k < 0) {
    return detail::pos_inf();
  }

  if (out_y_star != nullptr) {
    for (int32_t d = 0; d < dim; ++d) out_y_star[d] = 0.0;
    double den = 0.0;
    const double inv_pnorm = (p_norm > 0.0) ? (1.0 / p_norm) : 0.0;
    for (int32_t rank = 0; rank < n_groups; ++rank) {
      const int32_t idx = order[static_cast<size_t>(rank)];
      const OutputBallGroup& g = groups[idx];
      const double m = (rank < best_k) ? g.U : g.L;
      den += m;
      const double step = m * g.r * inv_pnorm;
      for (int32_t d = 0; d < dim; ++d) {
        out_y_star[d] += m * static_cast<double>(g.c[d]) + step * static_cast<double>(p[d]);
      }
    }
    const double inv_den = 1.0 / den;
    for (int32_t d = 0; d < dim; ++d) {
      out_y_star[d] *= inv_den;
    }
  }
  return val;
}

// Dinkelbach residual g(s) = sum_j [L_j(b_j - s) + (U_j - L_j) max(b_j - s, 0)].
NEUTR_OC_HD inline double eval_dinkelbach_residual(
    double s, const double* b, const double* L, const double* U, int32_t n_groups) noexcept {
  if (!detail::is_finite_f64(s) || b == nullptr || L == nullptr || U == nullptr || n_groups <= 0) {
    return detail::pos_inf();
  }
  double g = 0.0;
  for (int32_t j = 0; j < n_groups; ++j) {
    const double diff = b[j] - s;
    const double pos_diff = (diff > 0.0) ? diff : 0.0;
    g += L[j] * diff + (U[j] - L[j]) * pos_diff;
  }
  return g;
}

// Independent Dinkelbach root solver verifying:
//   min { s : sum_j [L_j(b_j - s) + (U_j - L_j) max(b_j - s, 0)] <= 0 }
// equals eval_fractional_support(p, dim, groups, n_groups).
template <typename PT>
inline double eval_fractional_support_dinkelbach_check(
    const PT*              p,
    int32_t                dim,
    const OutputBallGroup* groups,
    int32_t                n_groups,
    double*                out_residual = nullptr) {
  if (out_residual != nullptr) *out_residual = detail::pos_inf();
  if (p == nullptr || dim <= 0 || groups == nullptr || n_groups <= 0) {
    return detail::pos_inf();
  }

  double p_norm_sq = 0.0;
  for (int32_t d = 0; d < dim; ++d) {
    const double pd = static_cast<double>(p[d]);
    if (!detail::is_finite_f64(pd)) {
      return detail::pos_inf();
    }
    p_norm_sq += pd * pd;
  }
  const double p_norm = std::sqrt(p_norm_sq);
  if (!detail::is_finite_f64(p_norm)) {
    return detail::pos_inf();
  }

  std::vector<double> b(static_cast<size_t>(n_groups));
  std::vector<double> L(static_cast<size_t>(n_groups));
  std::vector<double> U(static_cast<size_t>(n_groups));

  double s_lo = detail::pos_inf();
  double s_hi = detail::neg_inf();
  double init_num = 0.0;
  double init_den = 0.0;

  for (int32_t j = 0; j < n_groups; ++j) {
    const OutputBallGroup& g = groups[j];
    if (g.c == nullptr || !detail::is_finite_f64(g.L) || !detail::is_finite_f64(g.U) ||
        !detail::is_finite_f64(g.r) || !(g.L >= 0.0) || !(g.L <= g.U) || !(g.r >= 0.0)) {
      return detail::pos_inf();
    }
    double dot = 0.0;
    for (int32_t d = 0; d < dim; ++d) {
      const double cd = static_cast<double>(g.c[d]);
      if (!detail::is_finite_f64(cd)) {
        return detail::pos_inf();
      }
      dot += static_cast<double>(p[d]) * cd;
    }
    const double bj = dot + g.r * p_norm;
    if (!detail::is_finite_f64(bj)) {
      return detail::pos_inf();
    }
    b[static_cast<size_t>(j)] = bj;
    L[static_cast<size_t>(j)] = g.L;
    U[static_cast<size_t>(j)] = g.U;
    if (bj < s_lo) s_lo = bj;
    if (bj > s_hi) s_hi = bj;
    init_num += g.L * bj;
    init_den += g.L;
  }

  if (!detail::is_finite_f64(init_num) || !detail::is_finite_f64(init_den) || !(init_den > 0.0)) {
    return detail::pos_inf();
  }

  double s = init_num / init_den;
  bool converged = false;
  for (int iter = 0; iter < 64; ++iter) {
    double num = 0.0;
    double den = 0.0;
    double g_val = 0.0;
    for (int32_t j = 0; j < n_groups; ++j) {
      const double diff = b[static_cast<size_t>(j)] - s;
      const double m = (diff > 0.0) ? U[static_cast<size_t>(j)] : L[static_cast<size_t>(j)];
      g_val += m * diff;
      num   += m * b[static_cast<size_t>(j)];
      den   += m;
    }
    if (!detail::is_finite_f64(g_val) || !detail::is_finite_f64(num) ||
        !detail::is_finite_f64(den) || !(den > 0.0)) {
      return detail::pos_inf();
    }
    if (g_val > 0.0 && s > s_lo) s_lo = s;
    if (g_val < 0.0 && s < s_hi) s_hi = s;

    const double scale = den * (1.0 + std::fabs(s));
    if (std::fabs(g_val) <= 1.0e-15 * scale) {
      converged = true;
      break;
    }
    const double s_next = num / den;
    if (!detail::is_finite_f64(s_next)) {
      return detail::pos_inf();
    }
    if (std::fabs(s_next - s) <= 1.0e-15 * (1.0 + std::fabs(s))) {
      s = s_next;
      converged = true;
      break;
    }
    s = s_next;
  }

  if (!converged) {
    double lo = s_lo;
    double hi = s_hi;
    for (int iter = 0; iter < 80; ++iter) {
      const double mid = 0.5 * (lo + hi);
      const double gm = eval_dinkelbach_residual(mid, b.data(), L.data(), U.data(), n_groups);
      if (!detail::is_finite_f64(gm)) return detail::pos_inf();
      if (gm > 0.0) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    s = 0.5 * (lo + hi);
  }

  if (out_residual != nullptr) {
    *out_residual = eval_dinkelbach_residual(s, b.data(), L.data(), U.data(), n_groups);
  }
  return detail::is_finite_f64(s) ? s : detail::pos_inf();
}

// =============================================================================
// 4. Value-Aware Output Error Radius (Host & Zero-Spill Device)
// =============================================================================

// Fast single-supergroup scalar value-aware output error radius:
//   max_{m in [0, z_res_upper]} (z_ex * r_active + m * (center_dist + v_res_radius))
//                             / (z_ex + m)
// Zero local arrays; fail-closed (+inf) on invalid/NaN/Inf inputs.
NEUTR_OC_HD_INLINE double eval_value_weighted_output_radius_scalar(
    double z_ex,
    double z_res_upper,
    double center_dist,
    double v_res_radius,
    double r_active = 0.0) noexcept {
  if (!detail::is_finite_f64(z_ex) || !(z_ex > 0.0) ||
      !detail::is_finite_f64(z_res_upper) || z_res_upper < 0.0 ||
      !detail::is_finite_f64(center_dist) || center_dist < 0.0 ||
      !detail::is_finite_f64(v_res_radius) || v_res_radius < 0.0 ||
      !detail::is_finite_f64(r_active) || r_active < 0.0) {
    return detail::pos_inf();
  }
  if (z_res_upper == 0.0) {
    return r_active;
  }
  const double d_res = center_dist + v_res_radius;
  const double den   = z_ex + z_res_upper;
  if (!detail::is_finite_f64(d_res) || !detail::is_finite_f64(den) || !(den > 0.0)) {
    return detail::pos_inf();
  }
  const double bound_hi = (z_ex * r_active + z_res_upper * d_res) / den;
  const double bound    = (bound_hi > r_active) ? bound_hi : r_active;
  return detail::is_finite_f64(bound) ? bound : detail::pos_inf();
}

// Device + Host zero-allocation exact O(|B| log |B|) fractional output-ball radius:
//   max_{m_b in [L_b, U_b]} (z_ex * r_active + sum_{b=0}^{n-1} m_b * d_b)
//                         / (z_ex + sum_{b=0}^{n-1} m_b)
// where d_b = ||c_b - c_active||_2 + r_b >= 0 and 0 <= L_b <= U_b.
// Caller supplies `order_scratch[n_groups]` (e.g. __shared__ array on GPU -> 0 spills).
NEUTR_OC_HD_INLINE double eval_head_output_ball_radius_from_scalars(
    double        z_ex,
    double        r_active,
    const double* group_d,
    const double* group_L,
    const double* group_U,
    int32_t       n_groups,
    int32_t*      order_scratch) noexcept {
  if (!detail::is_finite_f64(z_ex) || !(z_ex > 0.0) ||
      !detail::is_finite_f64(r_active) || r_active < 0.0 || n_groups < 0) {
    return detail::pos_inf();
  }
  if (n_groups == 0) {
    return r_active;
  }
  if (group_d == nullptr || group_L == nullptr || group_U == nullptr ||
      order_scratch == nullptr) {
    return detail::pos_inf();
  }

  for (int32_t i = 0; i < n_groups; ++i) {
    if (!detail::is_finite_f64(group_d[i]) || group_d[i] < 0.0 ||
        !detail::is_finite_f64(group_L[i]) || group_L[i] < 0.0 ||
        !detail::is_finite_f64(group_U[i]) || !(group_L[i] <= group_U[i])) {
      return detail::pos_inf();
    }
  }

  detail::sort_indices_desc(group_d, n_groups, order_scratch);

  double num = z_ex * r_active;
  double den = z_ex;
  for (int32_t i = 0; i < n_groups; ++i) {
    const int32_t idx = order_scratch[i];
    num += group_L[idx] * group_d[idx];
    den += group_L[idx];
  }
  if (!detail::is_finite_f64(num) || !detail::is_finite_f64(den) || !(den > 0.0)) {
    return detail::pos_inf();
  }

  double best = num / den;
  if (!detail::is_finite_f64(best)) {
    return detail::pos_inf();
  }

  for (int32_t k = 0; k < n_groups; ++k) {
    const int32_t idx = order_scratch[k];
    const double  du  = group_U[idx] - group_L[idx];
    num += du * group_d[idx];
    den += du;
    if (!detail::is_finite_f64(num) || !detail::is_finite_f64(den) || !(den > 0.0)) {
      return detail::pos_inf();
    }
    const double cand = num / den;
    if (!detail::is_finite_f64(cand)) {
      return detail::pos_inf();
    }
    if (cand > best) {
      best = cand;
    }
  }
  return best;
}

// Host exact O(|B| log |B|) value-aware output error radius around `c_active`:
//   max_{y in Y} ||y - c_active||_2
//     <= max_{m in [L,U]} (z_ex * r_active + sum_b m_b * (||c_b - c_active||_2 + r_b))
//                       / (z_ex + sum_b m_b).
template <typename CT>
inline double eval_head_output_ball_radius_f64(
    double                 z_ex,
    const CT*              c_active,
    const OutputBallGroup* groups,
    int32_t                n_groups,
    int32_t                dim,
    double                 r_active = 0.0) {
  if (!detail::is_finite_f64(z_ex) || !(z_ex > 0.0) ||
      !detail::is_finite_f64(r_active) || r_active < 0.0 ||
      c_active == nullptr || dim <= 0 || n_groups < 0) {
    return detail::pos_inf();
  }
  for (int32_t d = 0; d < dim; ++d) {
    if (!detail::is_finite_f64(static_cast<double>(c_active[d]))) {
      return detail::pos_inf();
    }
  }
  if (n_groups == 0) {
    return r_active;
  }
  if (groups == nullptr) {
    return detail::pos_inf();
  }

  std::vector<double>  ds(static_cast<size_t>(n_groups));
  std::vector<double>  Ls(static_cast<size_t>(n_groups));
  std::vector<double>  Us(static_cast<size_t>(n_groups));
  std::vector<int32_t> order(static_cast<size_t>(n_groups));

  for (int32_t j = 0; j < n_groups; ++j) {
    const OutputBallGroup& g = groups[j];
    if (g.c == nullptr || !detail::is_finite_f64(g.L) || !detail::is_finite_f64(g.U) ||
        !detail::is_finite_f64(g.r) || g.L < 0.0 || !(g.L <= g.U) || g.r < 0.0) {
      return detail::pos_inf();
    }
    double sq = 0.0;
    for (int32_t d = 0; d < dim; ++d) {
      const double cd = static_cast<double>(g.c[d]);
      if (!detail::is_finite_f64(cd)) {
        return detail::pos_inf();
      }
      const double diff = cd - static_cast<double>(c_active[d]);
      sq += diff * diff;
    }
    const double dj = std::sqrt(sq) + g.r;
    if (!detail::is_finite_f64(dj)) {
      return detail::pos_inf();
    }
    ds[static_cast<size_t>(j)] = dj;
    Ls[static_cast<size_t>(j)] = g.L;
    Us[static_cast<size_t>(j)] = g.U;
  }

  return eval_head_output_ball_radius_from_scalars(
      z_ex, r_active, ds.data(), Ls.data(), Us.data(), n_groups, order.data());
}

// Scalar-group overload matching eval_value_weighted_output_radius(z_ex, r_active, res_groups).
inline double eval_value_weighted_output_radius(
    double                        z_ex,
    double                        r_active,
    const std::vector<ScalarBallGroup>& res_groups) {
  const int32_t n = static_cast<int32_t>(res_groups.size());
  if (n == 0) {
    return (detail::is_finite_f64(z_ex) && z_ex > 0.0 &&
            detail::is_finite_f64(r_active) && r_active >= 0.0)
               ? r_active
               : detail::pos_inf();
  }
  std::vector<double>  ds(static_cast<size_t>(n));
  std::vector<double>  Ls(static_cast<size_t>(n));
  std::vector<double>  Us(static_cast<size_t>(n));
  std::vector<int32_t> order(static_cast<size_t>(n));
  for (int32_t i = 0; i < n; ++i) {
    ds[static_cast<size_t>(i)] = res_groups[static_cast<size_t>(i)].d;
    Ls[static_cast<size_t>(i)] = res_groups[static_cast<size_t>(i)].L;
    Us[static_cast<size_t>(i)] = res_groups[static_cast<size_t>(i)].U;
  }
  return eval_head_output_ball_radius_from_scalars(
      z_ex, r_active, ds.data(), Ls.data(), Us.data(), n, order.data());
}

// Vector-group alias for eval_head_output_ball_radius_f64.
template <typename CT>
inline double eval_value_weighted_output_radius(
    double                 z_ex,
    const CT*              c_active,
    const OutputBallGroup* groups,
    int32_t                n_groups,
    int32_t                dim,
    double                 r_active = 0.0) {
  return eval_head_output_ball_radius_f64(z_ex, c_active, groups, n_groups, dim, r_active);
}

// =============================================================================
// 5. Exact Additive Multi-Head Minkowski Sum sigma_O(p) & Exact Greedy Argmax
//    Certificate (Band 6)
// =============================================================================

struct HeadOutputGroups {
  const OutputBallGroup* groups   = nullptr;
  int32_t                n_groups = 0;
};

// Exact additive multi-head Minkowski sum support function:
//   O = {b} + sum_{h=0}^{n_heads-1} W_h Y_h,   W_h in R^{d_out x d_v} (row-major)
//   sigma_O(p) = <p, b> + sum_{h=0}^{n_heads-1} sigma_{Y_h}(W_h^T p)
// `bias_b` may be nullptr (zero bias). Fail-closed (+inf) on invalid/NaN/Inf.
template <typename PT>
inline double eval_multihead_support(
    const PT*               p,
    int32_t                 d_out,
    const float*            bias_b,
    const float* const*     W_heads,
    const HeadOutputGroups* head_groups,
    int32_t                 n_heads,
    int32_t                 d_v) {
  if (p == nullptr || d_out <= 0 || W_heads == nullptr || head_groups == nullptr ||
      n_heads <= 0 || d_v <= 0) {
    return detail::pos_inf();
  }

  double total = 0.0;
  for (int32_t i = 0; i < d_out; ++i) {
    const double pi = static_cast<double>(p[i]);
    if (!detail::is_finite_f64(pi)) {
      return detail::pos_inf();
    }
    if (bias_b != nullptr) {
      const double bi = static_cast<double>(bias_b[i]);
      if (!detail::is_finite_f64(bi)) {
        return detail::pos_inf();
      }
      total += pi * bi;
    }
  }
  if (!detail::is_finite_f64(total)) {
    return detail::pos_inf();
  }

  std::vector<double> q_h(static_cast<size_t>(d_v));
  for (int32_t h = 0; h < n_heads; ++h) {
    const float* Wh = W_heads[h];
    if (Wh == nullptr || head_groups[h].groups == nullptr || head_groups[h].n_groups <= 0) {
      return detail::pos_inf();
    }
    std::fill(q_h.begin(), q_h.end(), 0.0);
    for (int32_t i = 0; i < d_out; ++i) {
      const double pi = static_cast<double>(p[i]);
      const float* row = Wh + static_cast<size_t>(i) * static_cast<size_t>(d_v);
      for (int32_t c = 0; c < d_v; ++c) {
        const double wic = static_cast<double>(row[c]);
        if (!detail::is_finite_f64(wic)) {
          return detail::pos_inf();
        }
        q_h[static_cast<size_t>(c)] += pi * wic;
      }
    }
    const double sh = eval_fractional_support(
        q_h.data(), d_v, head_groups[h].groups, head_groups[h].n_groups, nullptr);
    if (!detail::is_finite_f64(sh)) {
      return detail::pos_inf();
    }
    total += sh;
  }

  return detail::is_finite_f64(total) ? total : detail::pos_inf();
}

// Same as eval_multihead_support, plus constructs the concrete feasible witness
// `out_o_star[0..d_out-1]` in O achieving <p, o*> == sigma_O(p).
template <typename PT>
inline double eval_multihead_support_with_witness(
    const PT*               p,
    int32_t                 d_out,
    const float*            bias_b,
    const float* const*     W_heads,
    const HeadOutputGroups* head_groups,
    int32_t                 n_heads,
    int32_t                 d_v,
    double*                 out_o_star) {
  if (p == nullptr || d_out <= 0 || W_heads == nullptr || head_groups == nullptr ||
      n_heads <= 0 || d_v <= 0) {
    return detail::pos_inf();
  }

  double total = 0.0;
  for (int32_t i = 0; i < d_out; ++i) {
    const double pi = static_cast<double>(p[i]);
    if (!detail::is_finite_f64(pi)) {
      return detail::pos_inf();
    }
    const double bi = (bias_b != nullptr) ? static_cast<double>(bias_b[i]) : 0.0;
    if (!detail::is_finite_f64(bi)) {
      return detail::pos_inf();
    }
    total += pi * bi;
    if (out_o_star != nullptr) {
      out_o_star[i] = bi;
    }
  }
  if (!detail::is_finite_f64(total)) {
    return detail::pos_inf();
  }

  std::vector<double> q_h(static_cast<size_t>(d_v));
  std::vector<double> y_h(static_cast<size_t>(d_v));
  for (int32_t h = 0; h < n_heads; ++h) {
    const float* Wh = W_heads[h];
    if (Wh == nullptr || head_groups[h].groups == nullptr || head_groups[h].n_groups <= 0) {
      return detail::pos_inf();
    }
    std::fill(q_h.begin(), q_h.end(), 0.0);
    for (int32_t i = 0; i < d_out; ++i) {
      const double pi = static_cast<double>(p[i]);
      const float* row = Wh + static_cast<size_t>(i) * static_cast<size_t>(d_v);
      for (int32_t c = 0; c < d_v; ++c) {
        const double wic = static_cast<double>(row[c]);
        if (!detail::is_finite_f64(wic)) {
          return detail::pos_inf();
        }
        q_h[static_cast<size_t>(c)] += pi * wic;
      }
    }
    const double sh = eval_fractional_support_with_witness(
        q_h.data(), d_v, head_groups[h].groups, head_groups[h].n_groups,
        (out_o_star != nullptr) ? y_h.data() : nullptr, nullptr);
    if (!detail::is_finite_f64(sh)) {
      return detail::pos_inf();
    }
    total += sh;
    if (out_o_star != nullptr) {
      for (int32_t i = 0; i < d_out; ++i) {
        const float* row = Wh + static_cast<size_t>(i) * static_cast<size_t>(d_v);
        double acc = 0.0;
        for (int32_t c = 0; c < d_v; ++c) {
          acc += static_cast<double>(row[c]) * y_h[static_cast<size_t>(c)];
        }
        out_o_star[i] += acc;
      }
    }
  }

  return detail::is_finite_f64(total) ? total : detail::pos_inf();
}

struct ArgmaxCertResult {
  bool    certified        = false;
  double  worst_margin     = std::numeric_limits<double>::infinity();
  int32_t worst_challenger = -1;
};

// Exact greedy argmax certificate (Band 6):
//   certified <=> max_{j != winner_k} (sigma_O(w_j - w_k) + beta_j - beta_k) < 0
//                 AND tail_upper_bound < 0 (when provided).
// `W_vocab` is row-major [V, d_out]; `bias_vocab` may be nullptr (zero bias).
// `sigma_O_fn` is callable as `sigma_O_fn(const double* p, int32_t d_out) -> double`
// (or `sigma_O_fn(const float* p, int32_t d_out) -> double`).
// `tail_upper_bound` defaults to -inf (no non-shortlist tail). Passing NaN or +inf
// fails closed (certified = false, worst_margin = +inf).
template <typename SigmaOFn>
inline ArgmaxCertResult certify_greedy_argmax(
    int32_t        winner_k,
    const float*   W_vocab,
    const float*   bias_vocab,
    const int32_t* cand_ids,
    int32_t        n_cands,
    int32_t        d_out,
    SigmaOFn&&     sigma_O_fn,
    double         tail_upper_bound = -std::numeric_limits<double>::infinity(),
    int32_t        n_vocab          = -1) {
  ArgmaxCertResult res{};
  res.certified        = false;
  res.worst_margin     = detail::pos_inf();
  res.worst_challenger = -1;

  if (winner_k < 0 || W_vocab == nullptr || cand_ids == nullptr || n_cands <= 0 || d_out <= 0) {
    return res;
  }
  if (n_vocab == 0 || n_vocab < -1 || (n_vocab > 0 && winner_k >= n_vocab)) {
    return res;
  }
  if (std::isnan(tail_upper_bound) || (std::isinf(tail_upper_bound) && tail_upper_bound > 0.0)) {
    return res;
  }

  const float* wk = W_vocab + static_cast<size_t>(winner_k) * static_cast<size_t>(d_out);
  for (int32_t d = 0; d < d_out; ++d) {
    if (!detail::is_finite_f32(wk[d])) {
      return res;
    }
  }
  const double bk = (bias_vocab != nullptr) ? static_cast<double>(bias_vocab[winner_k]) : 0.0;
  if (!detail::is_finite_f64(bk)) {
    return res;
  }

  std::vector<double> diff_f64(static_cast<size_t>(d_out));
  std::vector<float>  diff_f32;
  if constexpr (!std::is_invocable_v<SigmaOFn, const double*, int32_t>) {
    diff_f32.resize(static_cast<size_t>(d_out));
  }

  double  worst_m  = tail_upper_bound;
  int32_t worst_id = -1;
  int32_t compared = 0;

  for (int32_t idx = 0; idx < n_cands; ++idx) {
    const int32_t j = cand_ids[idx];
    if (j < 0 || (n_vocab > 0 && j >= n_vocab)) {
      return res;
    }
    if (j == winner_k) {
      continue;
    }
    const float* wj = W_vocab + static_cast<size_t>(j) * static_cast<size_t>(d_out);
    const double bj = (bias_vocab != nullptr) ? static_cast<double>(bias_vocab[j]) : 0.0;
    if (!detail::is_finite_f64(bj)) {
      return res;
    }
    for (int32_t d = 0; d < d_out; ++d) {
      const double wjd = static_cast<double>(wj[d]);
      if (!detail::is_finite_f64(wjd)) {
        return res;
      }
      const double dd = wjd - static_cast<double>(wk[d]);
      diff_f64[static_cast<size_t>(d)] = dd;
      if constexpr (!std::is_invocable_v<SigmaOFn, const double*, int32_t>) {
        diff_f32[static_cast<size_t>(d)] = static_cast<float>(dd);
      }
    }

    double s_val = detail::pos_inf();
    if constexpr (std::is_invocable_v<SigmaOFn, const double*, int32_t>) {
      s_val = static_cast<double>(sigma_O_fn(diff_f64.data(), d_out));
    } else {
      s_val = static_cast<double>(sigma_O_fn(diff_f32.data(), d_out));
    }
    if (!detail::is_finite_f64(s_val)) {
      return res;
    }

    const double margin = s_val + (bj - bk);
    if (!detail::is_finite_f64(margin)) {
      return res;
    }
    if (margin > worst_m) {
      worst_m  = margin;
      worst_id = j;
    }
    ++compared;
  }

  if ((compared == 0 && !detail::is_finite_f64(tail_upper_bound)) ||
      !detail::is_finite_f64(worst_m)) {
    return res;
  }

  res.worst_margin     = worst_m;
  res.worst_challenger = worst_id;
  res.certified        = (worst_m < 0.0);
  return res;
}

// =============================================================================
// 6. Anytime Greedy Cold-Block Pull Selector
// =============================================================================

// Picks b* = argmax_{b in B} U_b * (||c_b - c_active||_2 + r_b) to pull into
// A_i^{(r+1)} = A_i^{(r)} U {b*}. Returns groups[best].block_id, or -1 on
// empty / invalid / NaN / Inf inputs (fail-closed).
template <typename CT>
NEUTR_OC_HD inline int32_t select_anytime_pull_block(
    const OutputBallGroup* groups,
    int32_t                n_groups,
    const CT*              c_active,
    int32_t                dim,
    int32_t*               out_group_idx = nullptr,
    double*                out_score     = nullptr) noexcept {
  if (out_group_idx != nullptr) *out_group_idx = -1;
  if (out_score != nullptr) *out_score = detail::pos_inf();

  if (groups == nullptr || n_groups <= 0 || c_active == nullptr || dim <= 0) {
    return -1;
  }
  for (int32_t d = 0; d < dim; ++d) {
    if (!detail::is_finite_f64(static_cast<double>(c_active[d]))) {
      return -1;
    }
  }

  int32_t best_idx   = -1;
  double  best_score = -1.0;

  for (int32_t i = 0; i < n_groups; ++i) {
    const OutputBallGroup& g = groups[i];
    if (g.c == nullptr || !detail::is_finite_f64(g.L) || !detail::is_finite_f64(g.U) ||
        !detail::is_finite_f64(g.r) || g.L < 0.0 || !(g.L <= g.U) || g.r < 0.0) {
      return -1;
    }
    double sq = 0.0;
    for (int32_t d = 0; d < dim; ++d) {
      const double cd = static_cast<double>(g.c[d]);
      if (!detail::is_finite_f64(cd)) {
        return -1;
      }
      const double diff = cd - static_cast<double>(c_active[d]);
      sq += diff * diff;
    }
    const double dist  = std::sqrt(sq);
    const double score = g.U * (dist + g.r);
    if (!detail::is_finite_f64(score)) {
      return -1;
    }
    if (score > best_score) {
      best_score = score;
      best_idx   = i;
    }
  }

  if (best_idx < 0) {
    return -1;
  }
  if (out_group_idx != nullptr) *out_group_idx = best_idx;
  if (out_score != nullptr) *out_score = best_score;
  return groups[best_idx].block_id;
}

}  // namespace neutr_output_cert
