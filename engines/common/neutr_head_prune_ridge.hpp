// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// neutr_head_prune_ridge.hpp — Band 3 Offline Precision & Compression Primitives
// =============================================================================
// Zero-dependency C++20 pure-inference offline calibration & analysis primitives:
//   1. Block Hadamard Incoherence Rotation & Symmetric 3/4-bit Quantization:
//      - Normalized fast Walsh-Hadamard transform `H` (`H = H^T = H^{-1}`)
//      - Orthogonal block transform `T = H D P` (`T^T T = I`, `T T^T = I`)
//      - FP16-emulated RMS block scale `sigma_16 = max(1e-8, ||w_tilde|| / sqrt(B))`,
//        `sigma_e = max(sigma_16, 1e-7)`, centered symmetric levels
//        `c_j = -2^(b-1) + j + 0.5` (`c_j = -c_{2^b - 1 - j}`), exact error identity
//        `W_hat - W == (Q_b(W_tilde) - W_tilde) * T`.
//   2. Balanced Low-Rank SVD Residual (`W = [W_|| W_perp]`):
//      - Exact symmetric Jacobi eigendecomposition on `W_perp^T W_perp` or
//        `W_perp W_perp^T` (dual-path for tall/wide rectangular matrices)
//      - Balanced factors `(F, G) = (U_r Sigma_r^{1/2}, Sigma_r^{1/2} V_r^T)`
//      - Perturbation bound:
//        `sigma_{r+1} + sqrt(sigma_1) * (||dF|| + ||dG||) + ||dF|| * ||dG||`.
//   3. Zero-Retrain Dead-Head Pruning + Closed-Form Ridge Compensation
//      (`:8086` Global NoPE / `W_O` offline calibration):
//      - Head energy ratio `kappa_h = E[max(||W_h y_h||_2, 1e-8) / max(||x||_2, 1e-8)]`
//      - Partition `H = K U D_0`, absorbed bias `b_tilde = b + sum_{h in D_0} E[W_h y_h]`
//      - SPD ridge system `(X_K^T X_K + lambda I) Delta_M_K^T = X_K^T A` solved via
//        exact Cholesky (`L L^T`), with Woodbury residual identity verification:
//        `|| (A - X_K Delta_M_K^T) - lambda (X_K X_K^T + lambda I)^{-1} A ||_F`.
//      - Exact affine map composition `compose_affine(R2, z2, R1, z1) -> (R2*R1, R2*z1 + z2)`.
// =============================================================================
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace neutr {
namespace headprune {

// ============================================================================
// Internal Helpers: Deterministic PRNG, IEEE FP16 Emulation, Exact Cholesky
// ============================================================================

inline constexpr double kFp16MaxFinite = 65504.0;
inline constexpr double kScaleRawFloor = 1.0e-8;
inline constexpr double kScaleEffFloor = 1.0e-7;
inline constexpr size_t kMaxDualWoodburySamples = 1024u;

// Gaussian N(0,1)-optimal uniform symmetric step sizes for centered levels
// c_j = -2^(b-1) + j + 0.5 (with unit-RMS block scale sigma_e = ||w|| / sqrt(B)).
inline constexpr double kGaussianUniformStep3 = 0.5860;
inline constexpr double kGaussianUniformStep4 = 0.3352;

namespace detail {

inline uint64_t splitmix64(uint64_t& state) noexcept {
  uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

inline bool is_power_of_two(size_t n) noexcept {
  return n > 0 && (n & (n - 1)) == 0;
}

inline double rne_nonneg(double v) noexcept {
  const double f = std::floor(v);
  const double d = v - f;
  if (d > 0.5) return f + 1.0;
  if (d < 0.5) return f;
  return (std::fmod(f, 2.0) == 0.0) ? f : (f + 1.0);
}

}  // namespace detail

// Exact IEEE 754 binary16 round-to-nearest-even emulation (saturating at +/-65504).
inline float round_fp16(float x) noexcept {
  if (!std::isfinite(x)) {
    if (std::isnan(x)) return 0.0f;
    return (x < 0.0f) ? static_cast<float>(-kFp16MaxFinite) : static_cast<float>(kFp16MaxFinite);
  }
  const bool neg = std::signbit(x);
  const double ax = std::fabs(static_cast<double>(x));
  if (ax == 0.0) return 0.0f;
  if (ax >= kFp16MaxFinite) {
    return neg ? static_cast<float>(-kFp16MaxFinite) : static_cast<float>(kFp16MaxFinite);
  }
  double rounded_mag = 0.0;
  const double min_normal = std::ldexp(1.0, -14);  // 2^-14
  if (ax < min_normal) {
    const double q = detail::rne_nonneg(std::ldexp(ax, 24));
    rounded_mag = std::ldexp(q, -24);
  } else {
    int exp_frexp = 0;
    const double mant = std::frexp(ax, &exp_frexp);  // mant in [0.5, 1.0)
    const double q = detail::rne_nonneg(std::ldexp(mant, 11));  // [1024, 2048]
    rounded_mag = std::ldexp(q, exp_frexp - 11);
    if (rounded_mag > kFp16MaxFinite) rounded_mag = kFp16MaxFinite;
  }
  return neg ? static_cast<float>(-rounded_mag) : static_cast<float>(rounded_mag);
}

// ============================================================================
// 1. Block Hadamard Incoherence Rotation & Symmetric 3/4-bit Quantization
// ============================================================================

// Exact normalized in-place Walsh-Hadamard transform (H = H^T = H^{-1}) for power-of-2 B.
inline void fwht_inplace(double* x, size_t B) {
  if (x == nullptr || !detail::is_power_of_two(B)) {
    throw std::invalid_argument("fwht_inplace: B must be a non-zero power of 2");
  }
  for (size_t i = 0; i < B; ++i) {
    if (!std::isfinite(x[i])) {
      throw std::invalid_argument("fwht_inplace: non-finite input element");
    }
  }
  for (size_t len = 1; len < B; len <<= 1) {
    const size_t step = len << 1;
    for (size_t i = 0; i < B; i += step) {
      for (size_t j = 0; j < len; ++j) {
        const double u = x[i + j];
        const double v = x[i + j + len];
        x[i + j] = u + v;
        x[i + j + len] = u - v;
      }
    }
  }
  const double inv_sqrt_b = 1.0 / std::sqrt(static_cast<double>(B));
  for (size_t i = 0; i < B; ++i) {
    x[i] *= inv_sqrt_b;
  }
}

inline void fwht_inplace(float* x, size_t B) {
  if (x == nullptr || !detail::is_power_of_two(B)) {
    throw std::invalid_argument("fwht_inplace: B must be a non-zero power of 2");
  }
  std::vector<double> tmp(B);
  for (size_t i = 0; i < B; ++i) {
    if (!std::isfinite(x[i])) {
      throw std::invalid_argument("fwht_inplace: non-finite input element");
    }
    tmp[i] = static_cast<double>(x[i]);
  }
  fwht_inplace(tmp.data(), B);
  for (size_t i = 0; i < B; ++i) x[i] = static_cast<float>(tmp[i]);
}

// Orthogonal block transform T = H D P where:
//   - P is a permutation of [0, dim): (P x)[i] = x[perm[i]]
//   - D is a Rademacher sign diagonal: (D u)[i] = diag_signs[i] * u[i], diag_signs[i] in {-1, +1}
//   - H is block-diagonal normalized Walsh-Hadamard with block size `block_size`.
struct HadamardTransform {
  size_t block_size = 0;
  std::vector<int8_t> diag_signs;
  std::vector<size_t> perm;
};

inline void validate_hadamard_transform(const HadamardTransform& tf) {
  if (!detail::is_power_of_two(tf.block_size)) {
    throw std::invalid_argument("HadamardTransform: block_size must be a power of 2");
  }
  const size_t dim = tf.perm.size();
  if (dim == 0 || (dim % tf.block_size) != 0) {
    throw std::invalid_argument("HadamardTransform: dim must be a positive multiple of block_size");
  }
  if (tf.diag_signs.size() != dim) {
    throw std::invalid_argument("HadamardTransform: diag_signs.size() must equal perm.size()");
  }
  std::vector<uint8_t> seen(dim, 0u);
  for (size_t i = 0; i < dim; ++i) {
    if (tf.diag_signs[i] != 1 && tf.diag_signs[i] != -1) {
      throw std::invalid_argument("HadamardTransform: diag_signs entries must be +1 or -1");
    }
    const size_t p = tf.perm[i];
    if (p >= dim || seen[p] != 0u) {
      throw std::invalid_argument("HadamardTransform: perm must be a valid bijection on [0, dim)");
    }
    seen[p] = 1u;
  }
}

// Deterministic seeded generator for T = H D P with Fisher-Yates permutation and Rademacher signs.
inline HadamardTransform make_hadamard_transform(
    size_t dim,
    size_t block_size,
    uint64_t seed = 0x517CC1B727220A95ULL) {
  if (!detail::is_power_of_two(block_size) || dim == 0 || (dim % block_size) != 0) {
    throw std::invalid_argument("make_hadamard_transform: invalid dim or block_size");
  }
  HadamardTransform tf{};
  tf.block_size = block_size;
  tf.diag_signs.resize(dim);
  tf.perm.resize(dim);
  std::iota(tf.perm.begin(), tf.perm.end(), size_t{0});

  uint64_t st = seed ^ (static_cast<uint64_t>(dim) * 0x9E3779B97F4A7C15ULL);
  for (size_t i = dim - 1; i > 0; --i) {
    const size_t j = static_cast<size_t>(detail::splitmix64(st) % (i + 1));
    std::swap(tf.perm[i], tf.perm[j]);
  }
  for (size_t i = 0; i < dim; ++i) {
    tf.diag_signs[i] = ((detail::splitmix64(st) & 1ULL) == 0ULL) ? int8_t{1} : int8_t{-1};
  }
  return tf;
}

// Identity transform (block_size = 1, D = I, P = I) useful for unrotated W3/W4 baselines.
inline HadamardTransform make_identity_transform(size_t dim) {
  if (dim == 0) {
    throw std::invalid_argument("make_identity_transform: dim must be > 0");
  }
  HadamardTransform tf{};
  tf.block_size = 1;
  tf.diag_signs.assign(dim, int8_t{1});
  tf.perm.resize(dim);
  std::iota(tf.perm.begin(), tf.perm.end(), size_t{0});
  return tf;
}

// Computes out = T * x = H * D * P * x (safe if out == x).
inline void apply_hadamard_T_f64(const HadamardTransform& tf, const double* x, double* out) {
  validate_hadamard_transform(tf);
  if (x == nullptr || out == nullptr) {
    throw std::invalid_argument("apply_hadamard_T_f64: null pointer");
  }
  const size_t dim = tf.perm.size();
  std::vector<double> buf(dim);
  for (size_t i = 0; i < dim; ++i) {
    const double xv = x[tf.perm[i]];
    if (!std::isfinite(xv)) {
      throw std::invalid_argument("apply_hadamard_T_f64: non-finite input element");
    }
    buf[i] = static_cast<double>(tf.diag_signs[i]) * xv;
  }
  if (tf.block_size > 1) {
    for (size_t b = 0; b < dim; b += tf.block_size) {
      fwht_inplace(buf.data() + b, tf.block_size);
    }
  }
  std::copy(buf.begin(), buf.end(), out);
}

// Computes out = T^T * x = P^T * D * H * x (safe if out == x).
inline void apply_hadamard_T_transpose_f64(const HadamardTransform& tf, const double* x, double* out) {
  validate_hadamard_transform(tf);
  if (x == nullptr || out == nullptr) {
    throw std::invalid_argument("apply_hadamard_T_transpose_f64: null pointer");
  }
  const size_t dim = tf.perm.size();
  std::vector<double> buf(dim);
  for (size_t i = 0; i < dim; ++i) {
    if (!std::isfinite(x[i])) {
      throw std::invalid_argument("apply_hadamard_T_transpose_f64: non-finite input element");
    }
    buf[i] = x[i];
  }
  if (tf.block_size > 1) {
    for (size_t b = 0; b < dim; b += tf.block_size) {
      fwht_inplace(buf.data() + b, tf.block_size);
    }
  }
  std::vector<double> res(dim, 0.0);
  for (size_t i = 0; i < dim; ++i) {
    res[tf.perm[i]] = static_cast<double>(tf.diag_signs[i]) * buf[i];
  }
  std::copy(res.begin(), res.end(), out);
}

inline void apply_hadamard_T(const HadamardTransform& tf, const float* x, float* out) {
  validate_hadamard_transform(tf);
  if (x == nullptr || out == nullptr) {
    throw std::invalid_argument("apply_hadamard_T: null pointer");
  }
  const size_t dim = tf.perm.size();
  std::vector<double> xd(dim), yd(dim);
  for (size_t i = 0; i < dim; ++i) xd[i] = static_cast<double>(x[i]);
  apply_hadamard_T_f64(tf, xd.data(), yd.data());
  for (size_t i = 0; i < dim; ++i) out[i] = static_cast<float>(yd[i]);
}

inline void apply_hadamard_T_transpose(const HadamardTransform& tf, const float* x, float* out) {
  validate_hadamard_transform(tf);
  if (x == nullptr || out == nullptr) {
    throw std::invalid_argument("apply_hadamard_T_transpose: null pointer");
  }
  const size_t dim = tf.perm.size();
  std::vector<double> xd(dim), yd(dim);
  for (size_t i = 0; i < dim; ++i) xd[i] = static_cast<double>(x[i]);
  apply_hadamard_T_transpose_f64(tf, xd.data(), yd.data());
  for (size_t i = 0; i < dim; ++i) out[i] = static_cast<float>(yd[i]);
}

// Verifies orthogonality T^T T = I by testing all standard basis vectors e_k.
// Returns max_{i,k} |(T^T T - I)_{i,k}|.
inline double verify_hadamard_orthogonality(const HadamardTransform& tf) {
  validate_hadamard_transform(tf);
  const size_t dim = tf.perm.size();
  std::vector<double> e(dim, 0.0), y(dim, 0.0), z(dim, 0.0);
  double max_err = 0.0;
  for (size_t k = 0; k < dim; ++k) {
    std::fill(e.begin(), e.end(), 0.0);
    e[k] = 1.0;
    apply_hadamard_T_f64(tf, e.data(), y.data());
    apply_hadamard_T_transpose_f64(tf, y.data(), z.data());
    for (size_t i = 0; i < dim; ++i) {
      const double target = (i == k) ? 1.0 : 0.0;
      max_err = std::max(max_err, std::fabs(z[i] - target));
    }
  }
  return max_err;
}

// Centered symmetric b-bit level c_j = -2^(b-1) + j + 0.5 (c_j = -c_{2^b - 1 - j}).
inline double symmetric_quant_level(int bits_b, size_t j) {
  if (bits_b != 3 && bits_b != 4) {
    throw std::invalid_argument("symmetric_quant_level: bits_b must be 3 or 4");
  }
  const size_t n_levels = size_t{1} << bits_b;
  if (j >= n_levels) {
    throw std::out_of_range("symmetric_quant_level: level index out of range");
  }
  const double half = static_cast<double>(size_t{1} << (bits_b - 1));
  return -half + static_cast<double>(j) + 0.5;
}

inline double default_gaussian_step(int bits_b) {
  if (bits_b == 3) return kGaussianUniformStep3;
  if (bits_b == 4) return kGaussianUniformStep4;
  throw std::invalid_argument("default_gaussian_step: bits_b must be 3 or 4");
}

struct HadamardQuantResult {
  size_t rows = 0;
  size_t cols = 0;
  size_t block_size = 0;
  int bits_b = 4;
  double step_scale = 0.0;
  std::vector<uint8_t> codes;              // [rows * cols], values in [0, 2^b - 1]
  std::vector<float> block_scales_fp16;    // [rows * (cols / block_size)], sigma_e
  std::vector<float> W_tilde;              // [rows * cols], W * T^T
  std::vector<float> Q_W_tilde;            // [rows * cols], Q_b(W_tilde)
  std::vector<float> W_hat;                // [rows * cols], Q_b(W_tilde) * T
  double mse = 0.0;
  double nmse = 0.0;
  double error_identity_max_abs = 0.0;     // max |(W_hat - W) - (Q_b(W_tilde) - W_tilde) * T|
  double error_identity_frob = 0.0;        // ||(W_hat - W) - (Q_b(W_tilde) - W_tilde) * T||_F
};

// Block Hadamard-rotated symmetric 3-bit / 4-bit weight quantization:
//   - Computes W_tilde = W * T^T (row-wise: w_tilde_r = T w_r^T).
//   - Per block of size `block_size`:
//       sigma_16 = round_fp16(max(1e-8, ||w_tilde_blk||_2 / sqrt(B)))
//       sigma_e  = max(sigma_16, 1e-7)
//       q_j      = (step_scale * sigma_e) * c_j,  c_j = -2^(b-1) + j + 0.5
//   - Dequantizes W_hat = Q_b(W_tilde) * T (row-wise: w_hat_r = T^T q_r^T).
//   - Verifies exact error identity: W_hat - W == (Q_b(W_tilde) - W_tilde) * T.
inline HadamardQuantResult quantize_hadamard_wb(
    const float* W,
    size_t rows,
    size_t cols,
    size_t block_size,
    int bits_b,
    const HadamardTransform& transform,
    double step_scale = 0.0) {
  if (W == nullptr || rows == 0 || cols == 0) {
    throw std::invalid_argument("quantize_hadamard_wb: empty or null W");
  }
  if (bits_b != 3 && bits_b != 4) {
    throw std::invalid_argument("quantize_hadamard_wb: bits_b must be 3 or 4");
  }
  if (block_size == 0 || (cols % block_size) != 0) {
    throw std::invalid_argument("quantize_hadamard_wb: cols must be a multiple of block_size");
  }
  validate_hadamard_transform(transform);
  if (transform.perm.size() != cols) {
    throw std::invalid_argument("quantize_hadamard_wb: transform dimension must match cols");
  }

  if (step_scale != 0.0 && (!std::isfinite(step_scale) || step_scale < 0.0)) {
    throw std::invalid_argument("quantize_hadamard_wb: step_scale must be finite and >= 0");
  }
  const double eff_step = (step_scale > 0.0) ? step_scale : default_gaussian_step(bits_b);
  const size_t n_levels = size_t{1} << bits_b;
  const double half = static_cast<double>(size_t{1} << (bits_b - 1));
  const size_t n_blocks_per_row = cols / block_size;
  const double inv_sqrt_b = 1.0 / std::sqrt(static_cast<double>(block_size));

  HadamardQuantResult res{};
  res.rows = rows;
  res.cols = cols;
  res.block_size = block_size;
  res.bits_b = bits_b;
  res.step_scale = eff_step;
  res.codes.resize(rows * cols);
  res.block_scales_fp16.resize(rows * n_blocks_per_row);
  res.W_tilde.resize(rows * cols);
  res.Q_W_tilde.resize(rows * cols);
  res.W_hat.resize(rows * cols);

  std::vector<double> w_row(cols), wt_row(cols), q_row(cols), wh_row(cols);
  std::vector<double> dq_row(cols), err_rhs_row(cols);

  double sum_sq_err = 0.0;
  double sum_sq_ref = 0.0;
  double id_frob_sq = 0.0;
  double id_max_abs = 0.0;

  for (size_t r = 0; r < rows; ++r) {
    const float* src_row = W + r * cols;
    for (size_t c = 0; c < cols; ++c) {
      const double v = static_cast<double>(src_row[c]);
      if (!std::isfinite(v)) {
        throw std::invalid_argument("quantize_hadamard_wb: non-finite weight element");
      }
      w_row[c] = v;
      sum_sq_ref += v * v;
    }

    // W_tilde_r = w_r * T^T = (T * w_r^T)^T
    apply_hadamard_T_f64(transform, w_row.data(), wt_row.data());

    for (size_t b = 0; b < n_blocks_per_row; ++b) {
      const size_t base = b * block_size;
      double norm_sq = 0.0;
      for (size_t j = 0; j < block_size; ++j) {
        const double v = wt_row[base + j];
        norm_sq += v * v;
      }
      const double rms = std::max(kScaleRawFloor, std::sqrt(norm_sq) * inv_sqrt_b);
      const float sigma_16 = round_fp16(static_cast<float>(rms));
      const double sigma_e = std::max(static_cast<double>(sigma_16), kScaleEffFloor);
      res.block_scales_fp16[r * n_blocks_per_row + b] = static_cast<float>(sigma_e);

      const double q_unit = eff_step * sigma_e;
      const double inv_q_unit = 1.0 / q_unit;

      for (size_t j = 0; j < block_size; ++j) {
        const size_t idx = base + j;
        const double u = wt_row[idx] * inv_q_unit;
        const double raw_idx = std::floor(u + half);
        const size_t code = (raw_idx <= 0.0)
                                ? size_t{0}
                                : (raw_idx >= static_cast<double>(n_levels - 1)
                                       ? (n_levels - 1)
                                       : static_cast<size_t>(raw_idx));
        const double level = -half + static_cast<double>(code) + 0.5;
        res.codes[r * cols + idx] = static_cast<uint8_t>(code);
        q_row[idx] = q_unit * level;
        dq_row[idx] = q_row[idx] - wt_row[idx];
      }
    }

    // W_hat_r = Q_b(W_tilde)_r * T = (T^T * q_r^T)^T
    apply_hadamard_T_transpose_f64(transform, q_row.data(), wh_row.data());
    // RHS of error identity: (Q_b(W_tilde) - W_tilde)_r * T
    apply_hadamard_T_transpose_f64(transform, dq_row.data(), err_rhs_row.data());

    for (size_t c = 0; c < cols; ++c) {
      res.W_tilde[r * cols + c] = static_cast<float>(wt_row[c]);
      res.Q_W_tilde[r * cols + c] = static_cast<float>(q_row[c]);
      res.W_hat[r * cols + c] = static_cast<float>(wh_row[c]);

      const double diff = wh_row[c] - w_row[c];
      sum_sq_err += diff * diff;

      const double id_err = std::fabs(diff - err_rhs_row[c]);
      id_max_abs = std::max(id_max_abs, id_err);
      id_frob_sq += id_err * id_err;
    }
  }

  res.mse = sum_sq_err / static_cast<double>(rows * cols);
  res.nmse = sum_sq_err / std::max(sum_sq_ref, 1.0e-30);
  res.error_identity_max_abs = id_max_abs;
  res.error_identity_frob = std::sqrt(id_frob_sq);
  return res;
}

// ============================================================================
// 2. Balanced Low-Rank SVD Residual: W = [W_|| W_perp], (F, G) = (U_r S^{1/2}, S^{1/2} V_r^T)
// ============================================================================

struct SymmetricEigenResult {
  size_t dim = 0;
  std::vector<double> eigenvalues;  // descending order
  std::vector<double> eigenvectors; // [dim x dim] row-major, column j is eigenvector j
  size_t sweeps = 0;
};

// Exact cyclic Jacobi eigendecomposition for real symmetric matrices A = V diag(evals) V^T.
inline SymmetricEigenResult jacobi_symmetric_eigen(
    const std::vector<double>& A_in,
    size_t d,
    size_t max_sweeps = 100) {
  if (d == 0 || A_in.size() != d * d) {
    throw std::invalid_argument("jacobi_symmetric_eigen: invalid matrix dimensions");
  }
  std::vector<double> A(d * d);
  double frob_sq = 0.0;
  for (size_t i = 0; i < d; ++i) {
    for (size_t j = 0; j < d; ++j) {
      const double aij = A_in[i * d + j];
      const double aji = A_in[j * d + i];
      if (!std::isfinite(aij) || !std::isfinite(aji)) {
        throw std::invalid_argument("jacobi_symmetric_eigen: non-finite matrix element");
      }
      const double sym = 0.5 * (aij + aji);
      A[i * d + j] = sym;
      frob_sq += sym * sym;
    }
  }
  if (!std::isfinite(frob_sq)) {
    throw std::invalid_argument("jacobi_symmetric_eigen: matrix Frobenius norm overflow");
  }
  std::vector<double> V(d * d, 0.0);
  for (size_t i = 0; i < d; ++i) V[i * d + i] = 1.0;

  const double scale = std::max(1.0, std::sqrt(frob_sq));
  const double tol = 1.0e-15 * scale;
  size_t sweeps_done = 0;

  for (size_t sweep = 0; sweep < max_sweeps; ++sweep) {
    sweeps_done = sweep + 1;
    double max_off = 0.0;
    for (size_t p = 0; p < d; ++p) {
      for (size_t q = p + 1; q < d; ++q) {
        max_off = std::max(max_off, std::fabs(A[p * d + q]));
      }
    }
    if (max_off <= tol) break;

    for (size_t p = 0; p < d; ++p) {
      for (size_t q = p + 1; q < d; ++q) {
        const double apq = A[p * d + q];
        if (std::fabs(apq) <= tol) continue;
        const double app = A[p * d + p];
        const double aqq = A[q * d + q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0)
                             ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                             : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        A[p * d + p] = app - t * apq;
        A[q * d + q] = aqq + t * apq;
        A[p * d + q] = 0.0;
        A[q * d + p] = 0.0;

        for (size_t r = 0; r < d; ++r) {
          if (r == p || r == q) continue;
          const double arp = A[r * d + p];
          const double arq = A[r * d + q];
          const double nrp = c * arp - s * arq;
          const double nrq = s * arp + c * arq;
          A[r * d + p] = nrp;
          A[p * d + r] = nrp;
          A[r * d + q] = nrq;
          A[q * d + r] = nrq;
        }
        for (size_t r = 0; r < d; ++r) {
          const double vrp = V[r * d + p];
          const double vrq = V[r * d + q];
          V[r * d + p] = c * vrp - s * vrq;
          V[r * d + q] = s * vrp + c * vrq;
        }
      }
    }
  }

  std::vector<size_t> order(d);
  std::iota(order.begin(), order.end(), size_t{0});
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return A[a * d + a] > A[b * d + b];
  });

  SymmetricEigenResult out{};
  out.dim = d;
  out.sweeps = sweeps_done;
  out.eigenvalues.resize(d);
  out.eigenvectors.resize(d * d);
  for (size_t col = 0; col < d; ++col) {
    const size_t src = order[col];
    out.eigenvalues[col] = A[src * d + src];
    for (size_t r = 0; r < d; ++r) {
      out.eigenvectors[r * d + col] = V[r * d + src];
    }
  }
  return out;
}

// Exact spectral norm ||M||_2 = sigma_1(M) via scale-normalized dual-path symmetric Jacobi eigendecomposition.
inline double spectral_norm_2(const std::vector<double>& M, size_t rows, size_t cols) {
  if (rows == 0 || cols == 0 || M.size() != rows * cols) {
    throw std::invalid_argument("spectral_norm_2: invalid dimensions");
  }
  double max_abs = 0.0;
  for (double v : M) {
    if (!std::isfinite(v)) {
      throw std::invalid_argument("spectral_norm_2: non-finite matrix element");
    }
    max_abs = std::max(max_abs, std::fabs(v));
  }
  if (max_abs == 0.0) return 0.0;
  const double inv_scale = 1.0 / max_abs;
  if (rows >= cols) {
    std::vector<double> gram(cols * cols, 0.0);
    for (size_t i = 0; i < cols; ++i) {
      for (size_t j = i; j < cols; ++j) {
        double acc = 0.0;
        for (size_t r = 0; r < rows; ++r) {
          acc += (M[r * cols + i] * inv_scale) * (M[r * cols + j] * inv_scale);
        }
        gram[i * cols + j] = acc;
        gram[j * cols + i] = acc;
      }
    }
    const auto eig = jacobi_symmetric_eigen(gram, cols);
    return max_abs * std::sqrt(std::max(eig.eigenvalues[0], 0.0));
  }
  std::vector<double> gram(rows * rows, 0.0);
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = i; j < rows; ++j) {
      double acc = 0.0;
      for (size_t c = 0; c < cols; ++c) {
        acc += (M[i * cols + c] * inv_scale) * (M[j * cols + c] * inv_scale);
      }
      gram[i * rows + j] = acc;
      gram[j * rows + i] = acc;
    }
  }
  const auto eig = jacobi_symmetric_eigen(gram, rows);
  return max_abs * std::sqrt(std::max(eig.eigenvalues[0], 0.0));
}

// Exact balanced low-rank perturbation upper bound:
//   ||W_perp - (F + dF)(G + dG)||_2
//     <= sigma_{r+1} + sqrt(sigma_1) * (||dF||_2 + ||dG||_2) + ||dF||_2 * ||dG||_2
// Fail-closed: returns +inf if any input is non-finite or negative (never NaN).
inline double low_rank_perturbation_bound(
    double sigma_r_plus_1,
    double sigma_1,
    double norm_dF,
    double norm_dG) noexcept {
  if (!std::isfinite(sigma_r_plus_1) || sigma_r_plus_1 < 0.0 ||
      !std::isfinite(sigma_1) || sigma_1 < 0.0 ||
      !std::isfinite(norm_dF) || norm_dF < 0.0 ||
      !std::isfinite(norm_dG) || norm_dG < 0.0) {
    return std::numeric_limits<double>::infinity();
  }
  return sigma_r_plus_1 + std::sqrt(sigma_1) * (norm_dF + norm_dG) + norm_dF * norm_dG;
}

struct BalancedLowRankSVDResult {
  size_t rows = 0;
  size_t cols = 0;
  size_t rank = 0;
  std::vector<double> F;                 // [rows * rank], U_r * Sigma_r^{1/2}
  std::vector<double> G;                 // [rank * cols], Sigma_r^{1/2} * V_r^T
  std::vector<double> singular_values;   // [min(rows, cols)], descending
  double sigma_1 = 0.0;                  // largest singular value
  double sigma_r_plus_1 = 0.0;           // (r+1)-th singular value (0 if rank == min(rows, cols))
  double reconstruction_frob_err = 0.0;  // ||W_perp - F * G||_F
};

// Computes balanced low-rank SVD residual factors (F, G) = (U_r Sigma_r^{1/2}, Sigma_r^{1/2} V_r^T)
// via dual-path exact symmetric Jacobi eigendecomposition of W_perp^T W_perp (when rows >= cols)
// or W_perp W_perp^T (when rows < cols).
inline BalancedLowRankSVDResult balanced_low_rank_svd(
    const std::vector<double>& W_perp,
    size_t rows,
    size_t cols,
    size_t rank) {
  if (rows == 0 || cols == 0 || W_perp.size() != rows * cols) {
    throw std::invalid_argument("balanced_low_rank_svd: invalid matrix dimensions");
  }
  double max_abs = 0.0;
  for (double v : W_perp) {
    if (!std::isfinite(v)) {
      throw std::invalid_argument("balanced_low_rank_svd: non-finite matrix element");
    }
    max_abs = std::max(max_abs, std::fabs(v));
  }
  const size_t k = std::min(rows, cols);
  const size_t r = std::min(rank, k);

  BalancedLowRankSVDResult out{};
  out.rows = rows;
  out.cols = cols;
  out.rank = r;
  out.singular_values.resize(k, 0.0);
  out.F.assign(rows * r, 0.0);
  out.G.assign(r * cols, 0.0);

  if (max_abs == 0.0) {
    return out;
  }

  // Scale-normalize W_perp so Gram formation is exactly scale-invariant and never underflows/overflows.
  const double inv_scale = 1.0 / max_abs;
  const double root_scale = std::sqrt(max_abs);
  std::vector<double> W_scaled(rows * cols);
  for (size_t idx = 0; idx < rows * cols; ++idx) {
    W_scaled[idx] = W_perp[idx] * inv_scale;
  }

  constexpr double kEps = std::numeric_limits<double>::epsilon();
  const double max_dim = static_cast<double>(std::max(rows, cols));
  bool check_residual_spec = false;
  double s_tol = 0.0;
  double null_tol = 0.0;

  if (rows >= cols) {
    // Tall or square: eigendecompose G_gram = W_scaled^T W_scaled (cols x cols)
    std::vector<double> gram(cols * cols, 0.0);
    for (size_t i = 0; i < cols; ++i) {
      for (size_t j = i; j < cols; ++j) {
        double acc = 0.0;
        for (size_t row = 0; row < rows; ++row) {
          acc += W_scaled[row * cols + i] * W_scaled[row * cols + j];
        }
        gram[i * cols + j] = acc;
        gram[j * cols + i] = acc;
      }
    }
    const auto eig = jacobi_symmetric_eigen(gram, cols);
    std::vector<double> gram_sv(k, 0.0);
    for (size_t j = 0; j < k; ++j) {
      gram_sv[j] = std::sqrt(std::max(eig.eigenvalues[j], 0.0));
    }
    const double s0 = gram_sv[0];
    s_tol = std::sqrt(max_dim * kEps) * s0;
    null_tol = 64.0 * max_dim * kEps * s0;

    // Directly measure un-squared ||W_scaled * v_j||_2 for modes at/below Gram roundoff floor
    // so true nullspaces zero cleanly while real sub-s_tol singular values are preserved.
    for (size_t j = 0; j < k; ++j) {
      if (gram_sv[j] > s_tol) {
        out.singular_values[j] = gram_sv[j];
      } else {
        double sq = 0.0;
        for (size_t row = 0; row < rows; ++row) {
          double acc = 0.0;
          for (size_t c = 0; c < cols; ++c) {
            acc += W_scaled[row * cols + c] * eig.eigenvectors[c * cols + j];
          }
          sq += acc * acc;
        }
        const double w_nrm = std::sqrt(sq);
        out.singular_values[j] = (w_nrm <= null_tol) ? 0.0 : w_nrm;
        if (j < r || out.singular_values[j] > 0.0) check_residual_spec = true;
      }
    }

    // Recover orthonormal U_r via u_j = (W_scaled * v_j) / sigma_j with MGS stabilization
    std::vector<double> U_cols(rows * r, 0.0);
    for (size_t j = 0; j < r; ++j) {
      const double sj = gram_sv[j];
      if (sj <= s_tol) continue;
      for (size_t row = 0; row < rows; ++row) {
        double acc = 0.0;
        for (size_t c = 0; c < cols; ++c) {
          acc += W_scaled[row * cols + c] * eig.eigenvectors[c * cols + j];
        }
        U_cols[row * r + j] = acc / sj;
      }
      for (size_t prev = 0; prev < j; ++prev) {
        double dot = 0.0;
        for (size_t row = 0; row < rows; ++row) {
          dot += U_cols[row * r + j] * U_cols[row * r + prev];
        }
        for (size_t row = 0; row < rows; ++row) {
          U_cols[row * r + j] -= dot * U_cols[row * r + prev];
        }
      }
      double nrm = 0.0;
      for (size_t row = 0; row < rows; ++row) nrm += U_cols[row * r + j] * U_cols[row * r + j];
      nrm = std::sqrt(nrm);
      if (!std::isfinite(nrm) || nrm < 0.5) {
        for (size_t row = 0; row < rows; ++row) U_cols[row * r + j] = 0.0;
        check_residual_spec = true;
        continue;
      }
      for (size_t row = 0; row < rows; ++row) U_cols[row * r + j] /= nrm;
      const double root_s = std::sqrt(sj) * root_scale;
      for (size_t row = 0; row < rows; ++row) {
        out.F[row * r + j] = U_cols[row * r + j] * root_s;
      }
      for (size_t c = 0; c < cols; ++c) {
        out.G[j * cols + c] = root_s * eig.eigenvectors[c * cols + j];
      }
    }
  } else {
    // Wide: eigendecompose G_gram = W_scaled W_scaled^T (rows x rows)
    std::vector<double> gram(rows * rows, 0.0);
    for (size_t i = 0; i < rows; ++i) {
      for (size_t j = i; j < rows; ++j) {
        double acc = 0.0;
        for (size_t c = 0; c < cols; ++c) {
          acc += W_scaled[i * cols + c] * W_scaled[j * cols + c];
        }
        gram[i * rows + j] = acc;
        gram[j * rows + i] = acc;
      }
    }
    const auto eig = jacobi_symmetric_eigen(gram, rows);
    std::vector<double> gram_sv(k, 0.0);
    for (size_t j = 0; j < k; ++j) {
      gram_sv[j] = std::sqrt(std::max(eig.eigenvalues[j], 0.0));
    }
    const double s0 = gram_sv[0];
    s_tol = std::sqrt(max_dim * kEps) * s0;
    null_tol = 64.0 * max_dim * kEps * s0;

    for (size_t j = 0; j < k; ++j) {
      if (gram_sv[j] > s_tol) {
        out.singular_values[j] = gram_sv[j];
      } else {
        double sq = 0.0;
        for (size_t c = 0; c < cols; ++c) {
          double acc = 0.0;
          for (size_t row = 0; row < rows; ++row) {
            acc += W_scaled[row * cols + c] * eig.eigenvectors[row * rows + j];
          }
          sq += acc * acc;
        }
        const double w_nrm = std::sqrt(sq);
        out.singular_values[j] = (w_nrm <= null_tol) ? 0.0 : w_nrm;
        if (j < r || out.singular_values[j] > 0.0) check_residual_spec = true;
      }
    }

    // Recover orthonormal V_r via v_j = (W_scaled^T * u_j) / sigma_j with MGS stabilization
    std::vector<double> V_cols(cols * r, 0.0);
    for (size_t j = 0; j < r; ++j) {
      const double sj = gram_sv[j];
      if (sj <= s_tol) continue;
      for (size_t c = 0; c < cols; ++c) {
        double acc = 0.0;
        for (size_t row = 0; row < rows; ++row) {
          acc += W_scaled[row * cols + c] * eig.eigenvectors[row * rows + j];
        }
        V_cols[c * r + j] = acc / sj;
      }
      for (size_t prev = 0; prev < j; ++prev) {
        double dot = 0.0;
        for (size_t c = 0; c < cols; ++c) {
          dot += V_cols[c * r + j] * V_cols[c * r + prev];
        }
        for (size_t c = 0; c < cols; ++c) {
          V_cols[c * r + j] -= dot * V_cols[c * r + prev];
        }
      }
      double nrm = 0.0;
      for (size_t c = 0; c < cols; ++c) nrm += V_cols[c * r + j] * V_cols[c * r + j];
      nrm = std::sqrt(nrm);
      if (!std::isfinite(nrm) || nrm < 0.5) {
        for (size_t c = 0; c < cols; ++c) V_cols[c * r + j] = 0.0;
        check_residual_spec = true;
        continue;
      }
      for (size_t c = 0; c < cols; ++c) V_cols[c * r + j] /= nrm;
      const double root_s = std::sqrt(sj) * root_scale;
      for (size_t row = 0; row < rows; ++row) {
        out.F[row * r + j] = eig.eigenvectors[row * rows + j] * root_s;
      }
      for (size_t c = 0; c < cols; ++c) {
        out.G[j * cols + c] = root_s * V_cols[c * r + j];
      }
    }
  }

  std::sort(out.singular_values.begin(), out.singular_values.end(), std::greater<double>());
  for (size_t j = 0; j < k; ++j) {
    out.singular_values[j] *= max_abs;
  }

  std::vector<double> resid(rows * cols, 0.0);
  double err_sq = 0.0;
  for (size_t row = 0; row < rows; ++row) {
    for (size_t c = 0; c < cols; ++c) {
      double approx = 0.0;
      for (size_t j = 0; j < r; ++j) approx += out.F[row * r + j] * out.G[j * cols + c];
      const double diff = W_perp[row * cols + c] - approx;
      resid[row * cols + c] = diff;
      err_sq += diff * diff;
    }
  }
  out.reconstruction_frob_err = std::sqrt(err_sq);
  out.sigma_1 = out.singular_values[0];
  out.sigma_r_plus_1 = (r < k) ? out.singular_values[r] : 0.0;
  if (check_residual_spec) {
    // Measure exact spectral norm ||W_perp - F G||_2 directly on the residual matrix
    // (free of the large factored singular values) so rotated degenerate tails and
    // unfactored sub-s_tol modes never under-report the certified perturbation bound.
    const double resid_spec = spectral_norm_2(resid, rows, cols);
    if (resid_spec > null_tol * max_abs) {
      out.sigma_r_plus_1 = std::max(out.sigma_r_plus_1, resid_spec * (1.0 + 64.0 * kEps));
    }
  }
  return out;
}

inline BalancedLowRankSVDResult balanced_low_rank_svd(
    const float* W_perp,
    size_t rows,
    size_t cols,
    size_t rank) {
  if (W_perp == nullptr) {
    throw std::invalid_argument("balanced_low_rank_svd: null W_perp");
  }
  std::vector<double> wd(rows * cols);
  for (size_t i = 0; i < rows * cols; ++i) wd[i] = static_cast<double>(W_perp[i]);
  return balanced_low_rank_svd(wd, rows, cols, rank);
}

// Column-partition helper W = [W_|| W_perp]: extracts W_|| (first `parallel_cols` columns)
// and computes the balanced low-rank SVD residual on W_perp (remaining `cols - parallel_cols` columns).
struct SplitLowRankResult {
  size_t rows = 0;
  size_t parallel_cols = 0;
  size_t perp_cols = 0;
  std::vector<double> W_parallel;  // [rows * parallel_cols]
  BalancedLowRankSVDResult perp_svd;
};

inline SplitLowRankResult split_and_low_rank_residual(
    const float* W,
    size_t rows,
    size_t cols,
    size_t parallel_cols,
    size_t rank) {
  if (W == nullptr || rows == 0 || cols == 0 || parallel_cols >= cols) {
    throw std::invalid_argument("split_and_low_rank_residual: invalid split dimensions");
  }
  const size_t perp_cols = cols - parallel_cols;
  SplitLowRankResult out{};
  out.rows = rows;
  out.parallel_cols = parallel_cols;
  out.perp_cols = perp_cols;
  out.W_parallel.resize(rows * parallel_cols);
  std::vector<double> W_perp(rows * perp_cols);

  for (size_t r = 0; r < rows; ++r) {
    for (size_t c = 0; c < parallel_cols; ++c) {
      const double v = static_cast<double>(W[r * cols + c]);
      if (!std::isfinite(v)) {
        throw std::invalid_argument("split_and_low_rank_residual: non-finite element in W_parallel");
      }
      out.W_parallel[r * parallel_cols + c] = v;
    }
    for (size_t c = 0; c < perp_cols; ++c) {
      const double v = static_cast<double>(W[r * cols + (parallel_cols + c)]);
      if (!std::isfinite(v)) {
        throw std::invalid_argument("split_and_low_rank_residual: non-finite element in W_perp");
      }
      W_perp[r * perp_cols + c] = v;
    }
  }
  out.perp_svd = balanced_low_rank_svd(W_perp, rows, perp_cols, rank);
  return out;
}

// ============================================================================
// 3. Exact Cholesky SPD Solver & Zero-Retrain Dead-Head Pruning + Ridge Repair
// ============================================================================

// Exact lower-triangular Cholesky decomposition A = L L^T for SPD matrix A [d x d].
inline std::vector<double> cholesky_factor_spd(const std::vector<double>& A, size_t d) {
  if (d == 0 || A.size() != d * d) {
    throw std::invalid_argument("cholesky_factor_spd: invalid matrix dimensions");
  }
  for (double v : A) {
    if (!std::isfinite(v)) {
      throw std::invalid_argument("cholesky_factor_spd: non-finite matrix element");
    }
  }
  std::vector<double> L(d * d, 0.0);
  for (size_t i = 0; i < d; ++i) {
    for (size_t j = 0; j <= i; ++j) {
      double sum = A[i * d + j];
      for (size_t k = 0; k < j; ++k) {
        sum -= L[i * d + k] * L[j * d + k];
      }
      if (i == j) {
        if (!(sum > 0.0) || !std::isfinite(sum)) {
          throw std::runtime_error("cholesky_factor_spd: matrix is not strictly positive definite");
        }
        L[i * d + j] = std::sqrt(sum);
      } else {
        L[i * d + j] = sum / L[j * d + j];
      }
    }
  }
  return L;
}

// Solves (L L^T) X = B where L is [d x d] lower triangular and B is [d x n_rhs] row-major.
inline std::vector<double> cholesky_solve_spd(
    const std::vector<double>& L,
    size_t d,
    const std::vector<double>& B,
    size_t n_rhs) {
  if (d == 0 || n_rhs == 0 || L.size() != d * d || B.size() != d * n_rhs) {
    throw std::invalid_argument("cholesky_solve_spd: invalid dimensions");
  }
  for (double v : L) {
    if (!std::isfinite(v)) {
      throw std::invalid_argument("cholesky_solve_spd: non-finite element in L");
    }
  }
  for (double v : B) {
    if (!std::isfinite(v)) {
      throw std::invalid_argument("cholesky_solve_spd: non-finite element in B");
    }
  }
  std::vector<double> Y(d * n_rhs, 0.0);
  std::vector<double> X(d * n_rhs, 0.0);
  // Forward substitution: L Y = B
  for (size_t i = 0; i < d; ++i) {
    const double diag = L[i * d + i];
    if (!std::isfinite(diag) || !(diag > 0.0)) {
      throw std::invalid_argument("cholesky_solve_spd: non-positive or non-finite diagonal in L");
    }
    for (size_t rhs = 0; rhs < n_rhs; ++rhs) {
      double sum = B[i * n_rhs + rhs];
      for (size_t k = 0; k < i; ++k) {
        sum -= L[i * d + k] * Y[k * n_rhs + rhs];
      }
      Y[i * n_rhs + rhs] = sum / diag;
    }
  }
  // Backward substitution: L^T X = Y
  for (size_t ii = d; ii > 0; --ii) {
    const size_t i = ii - 1;
    const double diag = L[i * d + i];
    if (!std::isfinite(diag) || !(diag > 0.0)) {
      throw std::invalid_argument("cholesky_solve_spd: non-positive or non-finite diagonal in L");
    }
    for (size_t rhs = 0; rhs < n_rhs; ++rhs) {
      double sum = Y[i * n_rhs + rhs];
      for (size_t k = i + 1; k < d; ++k) {
        sum -= L[k * d + i] * X[k * n_rhs + rhs];
      }
      X[i * n_rhs + rhs] = sum / diag;
    }
  }
  return X;
}

// Computes per-head energy contribution ratio:
//   kappa_h = E[ max(||W_h y_h||_2, 1e-8) / max(||x||_2, 1e-8) ]
// Layouts (row-major):
//   - W_heads: [n_heads, d_out, d_v]
//   - Y_heads: [n_samples, n_heads, d_v]
//   - X_in:    [n_samples, d_in] (d_in defaults to d_out when d_in == 0)
inline std::vector<double> compute_head_kappa(
    const float* W_heads,
    const float* Y_heads,
    const float* X_in,
    size_t n_samples,
    size_t n_heads,
    size_t d_v,
    size_t d_out,
    size_t d_in = 0) {
  if (W_heads == nullptr || Y_heads == nullptr || X_in == nullptr) {
    throw std::invalid_argument("compute_head_kappa: null input pointer");
  }
  if (n_samples == 0 || n_heads == 0 || d_v == 0 || d_out == 0) {
    throw std::invalid_argument("compute_head_kappa: dimensions must be > 0");
  }
  const size_t eff_d_in = (d_in == 0) ? d_out : d_in;
  const size_t w_total = n_heads * d_out * d_v;
  for (size_t i = 0; i < w_total; ++i) {
    if (!std::isfinite(W_heads[i])) {
      throw std::invalid_argument("compute_head_kappa: non-finite element in W_heads");
    }
  }
  const size_t y_total = n_samples * n_heads * d_v;
  for (size_t i = 0; i < y_total; ++i) {
    if (!std::isfinite(Y_heads[i])) {
      throw std::invalid_argument("compute_head_kappa: non-finite element in Y_heads");
    }
  }
  const size_t x_total = n_samples * eff_d_in;
  for (size_t i = 0; i < x_total; ++i) {
    if (!std::isfinite(X_in[i])) {
      throw std::invalid_argument("compute_head_kappa: non-finite element in X_in");
    }
  }

  std::vector<double> kappa(n_heads, 0.0);
  std::vector<double> z_buf(d_out, 0.0);

  for (size_t n = 0; n < n_samples; ++n) {
    double x_norm_sq = 0.0;
    const float* x_row = X_in + n * eff_d_in;
    for (size_t j = 0; j < eff_d_in; ++j) {
      const double xv = static_cast<double>(x_row[j]);
      x_norm_sq += xv * xv;
    }
    const double denom = std::max(std::sqrt(x_norm_sq), 1.0e-8);

    for (size_t h = 0; h < n_heads; ++h) {
      const float* W_h = W_heads + h * d_out * d_v;
      const float* y_nh = Y_heads + (n * n_heads + h) * d_v;
      double z_norm_sq = 0.0;
      for (size_t o = 0; o < d_out; ++o) {
        const float* W_ho = W_h + o * d_v;
        double acc = 0.0;
        for (size_t j = 0; j < d_v; ++j) {
          acc += static_cast<double>(W_ho[j]) * static_cast<double>(y_nh[j]);
        }
        z_buf[o] = acc;
        z_norm_sq += acc * acc;
      }
      const double numer = std::max(std::sqrt(z_norm_sq), 1.0e-8);
      kappa[h] += numer / denom;
    }
  }
  const double inv_n = 1.0 / static_cast<double>(n_samples);
  for (size_t h = 0; h < n_heads; ++h) {
    kappa[h] *= inv_n;
    if (!std::isfinite(kappa[h])) {
      throw std::invalid_argument("compute_head_kappa: non-finite kappa overflow");
    }
  }
  return kappa;
}

struct HeadPruneRidgeResult {
  size_t n_heads = 0;
  size_t d_v = 0;
  size_t d_out = 0;
  size_t drop_k = 0;
  double alpha = 0.0;
  double lambda = 0.0;

  std::vector<double> kappa;             // [n_heads]
  std::vector<size_t> kept_heads;        // K (ascending head indices)
  std::vector<size_t> dropped_heads;     // D_0 (drop_k lowest-kappa heads)

  std::vector<float> W_K_repaired;       // [|K|, d_out, d_v]: W_K' = W_K + Delta_M_K
  std::vector<float> W_full_repaired;    // [n_heads, d_out, d_v]: 0 on D_0, W_K' on K
  std::vector<float> b_tilde;            // [d_out]: b + sum_{h in D_0} E[W_h y_h]

  double mse_before = 0.0;               // un-repaired pruned (M_{D_0}=0, original b) vs Y_full
  double nmse_before = 0.0;
  double mse_bias_only = 0.0;            // pruned + absorbed bias b_tilde (before ridge) vs Y_full
  double nmse_bias_only = 0.0;
  double mse_after = 0.0;                // pruned + b_tilde + ridge repair vs Y_full
  double nmse_after = 0.0;

  // Exact Woodbury / push-through residual identity error:
  //   || (A - X_K Delta_M_K^T) - lambda (X_K X_K^T + lambda I)^{-1} A ||_F
  double residual_identity_error = 0.0;

  std::string to_json_string() const {
    std::ostringstream oss;
    char buf[512];
    oss << "{\"n_heads\":" << n_heads
        << ",\"d_v\":" << d_v
        << ",\"d_out\":" << d_out
        << ",\"drop_k\":" << drop_k;
    std::snprintf(buf, sizeof(buf), ",\"alpha\":%.6g,\"lambda\":%.6g", alpha, lambda);
    oss << buf << ",\"dropped_heads\":[";
    for (size_t i = 0; i < dropped_heads.size(); ++i) {
      if (i > 0) oss << ",";
      oss << dropped_heads[i];
    }
    oss << "]";
    std::snprintf(
        buf, sizeof(buf),
        ",\"mse_before\":%.8g,\"nmse_before\":%.8g,"
        "\"mse_bias_only\":%.8g,\"nmse_bias_only\":%.8g,"
        "\"mse_after\":%.8g,\"nmse_after\":%.8g,"
        "\"residual_identity_error\":%.6e}",
        mse_before, nmse_before,
        mse_bias_only, nmse_bias_only,
        mse_after, nmse_after,
        residual_identity_error);
    oss << buf;
    return oss.str();
  }
};

// Zero-retrain dead-head pruning with exact absorbed bias and closed-form SPD Cholesky
// ridge compensation for kept heads K = H \ D_0.
inline HeadPruneRidgeResult prune_heads_and_ridge_repair(
    const float* W_heads,
    const float* bias_b,
    const float* Y_heads,
    const float* X_in,
    size_t n_samples,
    size_t n_heads,
    size_t d_v,
    size_t d_out,
    size_t drop_k,
    double alpha = 1.0e-2,
    size_t d_in = 0,
    bool verify_residual_identity = true) {
  if (W_heads == nullptr || Y_heads == nullptr || X_in == nullptr) {
    throw std::invalid_argument("prune_heads_and_ridge_repair: null input pointer");
  }
  if (n_samples == 0 || n_heads == 0 || d_v == 0 || d_out == 0) {
    throw std::invalid_argument("prune_heads_and_ridge_repair: dimensions must be > 0");
  }
  if (drop_k > n_heads) {
    throw std::invalid_argument("prune_heads_and_ridge_repair: drop_k exceeds n_heads");
  }
  if (!std::isfinite(alpha) || alpha <= 0.0) {
    throw std::invalid_argument("prune_heads_and_ridge_repair: alpha must be finite and > 0");
  }

  HeadPruneRidgeResult res{};
  res.n_heads = n_heads;
  res.d_v = d_v;
  res.d_out = d_out;
  res.drop_k = drop_k;
  res.alpha = alpha;

  // 1. Score heads via kappa_h and partition H = K U D_0
  res.kappa = compute_head_kappa(W_heads, Y_heads, X_in, n_samples, n_heads, d_v, d_out, d_in);
  std::vector<size_t> order(n_heads);
  std::iota(order.begin(), order.end(), size_t{0});
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return res.kappa[a] < res.kappa[b];
  });

  std::vector<uint8_t> is_dropped(n_heads, 0u);
  res.dropped_heads.reserve(drop_k);
  for (size_t i = 0; i < drop_k; ++i) {
    res.dropped_heads.push_back(order[i]);
    is_dropped[order[i]] = 1u;
  }
  res.kept_heads.reserve(n_heads - drop_k);
  for (size_t h = 0; h < n_heads; ++h) {
    if (!is_dropped[h]) res.kept_heads.push_back(h);
  }
  const size_t n_kept = res.kept_heads.size();
  const size_t d_X = n_kept * d_v;

  // 2. Compute Y_full, Y_kept_raw, and mean dropped contribution E[sum_{h in D_0} W_h y_h]
  std::vector<double> b_orig(d_out, 0.0);
  if (bias_b != nullptr) {
    for (size_t o = 0; o < d_out; ++o) {
      if (!std::isfinite(bias_b[o])) {
        throw std::invalid_argument("prune_heads_and_ridge_repair: non-finite element in bias_b");
      }
      b_orig[o] = static_cast<double>(bias_b[o]);
    }
  }
  std::vector<double> Y_full(n_samples * d_out, 0.0);
  std::vector<double> Y_kept_no_b(n_samples * d_out, 0.0);
  std::vector<double> drop_mean(d_out, 0.0);

  for (size_t n = 0; n < n_samples; ++n) {
    for (size_t o = 0; o < d_out; ++o) {
      Y_full[n * d_out + o] = b_orig[o];
    }
    for (size_t h = 0; h < n_heads; ++h) {
      const float* W_h = W_heads + h * d_out * d_v;
      const float* y_nh = Y_heads + (n * n_heads + h) * d_v;
      for (size_t o = 0; o < d_out; ++o) {
        const float* W_ho = W_h + o * d_v;
        double acc = 0.0;
        for (size_t j = 0; j < d_v; ++j) {
          acc += static_cast<double>(W_ho[j]) * static_cast<double>(y_nh[j]);
        }
        Y_full[n * d_out + o] += acc;
        if (is_dropped[h]) {
          drop_mean[o] += acc;
        } else {
          Y_kept_no_b[n * d_out + o] += acc;
        }
      }
    }
  }

  const double inv_n = 1.0 / static_cast<double>(n_samples);
  std::vector<double> b_tilde_d(d_out, 0.0);
  res.b_tilde.resize(d_out);
  for (size_t o = 0; o < d_out; ++o) {
    b_tilde_d[o] = b_orig[o] + drop_mean[o] * inv_n;
    res.b_tilde[o] = static_cast<float>(b_tilde_d[o]);
  }

  // Compute reference energy, un-repaired MSE/NMSE, bias-only MSE/NMSE, and target residual A
  double y_full_sq = 0.0;
  double err_before_sq = 0.0;
  double err_bias_sq = 0.0;
  std::vector<double> A(n_samples * d_out, 0.0);
  for (size_t n = 0; n < n_samples; ++n) {
    for (size_t o = 0; o < d_out; ++o) {
      const size_t idx = n * d_out + o;
      const double yf = Y_full[idx];
      y_full_sq += yf * yf;
      const double y_raw_pruned = Y_kept_no_b[idx] + b_orig[o];
      const double d_before = yf - y_raw_pruned;
      err_before_sq += d_before * d_before;

      const double y_bias_only = Y_kept_no_b[idx] + b_tilde_d[o];
      const double a_no = yf - y_bias_only;
      A[idx] = a_no;
      err_bias_sq += a_no * a_no;
    }
  }
  const double denom_elem = static_cast<double>(n_samples * d_out);
  const double denom_norm = std::max(y_full_sq, 1.0e-30);
  res.mse_before = err_before_sq / denom_elem;
  res.nmse_before = err_before_sq / denom_norm;
  res.mse_bias_only = err_bias_sq / denom_elem;
  res.nmse_bias_only = err_bias_sq / denom_norm;

  // Initialize repaired weights
  res.W_K_repaired.resize(n_kept * d_out * d_v, 0.0f);
  res.W_full_repaired.assign(n_heads * d_out * d_v, 0.0f);
  for (size_t ki = 0; ki < n_kept; ++ki) {
    const size_t h = res.kept_heads[ki];
    const float* src = W_heads + h * d_out * d_v;
    std::copy(src, src + d_out * d_v, res.W_K_repaired.data() + ki * d_out * d_v);
    std::copy(src, src + d_out * d_v, res.W_full_repaired.data() + h * d_out * d_v);
  }

  // Degenerate cases: drop_k == 0 or n_kept == 0
  if (n_kept == 0 || drop_k == 0) {
    res.lambda = std::max(alpha * 1.0e-6, 1.0e-12);
    res.mse_after = res.mse_bias_only;
    res.nmse_after = res.nmse_bias_only;
    res.residual_identity_error = 0.0;
    return res;
  }

  // 3. Build kept-head concatenated feature matrix X_K [n_samples, d_X]
  std::vector<double> X_K(n_samples * d_X, 0.0);
  for (size_t n = 0; n < n_samples; ++n) {
    for (size_t ki = 0; ki < n_kept; ++ki) {
      const size_t h = res.kept_heads[ki];
      const float* y_nh = Y_heads + (n * n_heads + h) * d_v;
      for (size_t j = 0; j < d_v; ++j) {
        X_K[n * d_X + ki * d_v + j] = static_cast<double>(y_nh[j]);
      }
    }
  }

  // 4. Form Gram matrix G_X = X_K^T X_K [d_X, d_X] and ridge lambda
  std::vector<double> G_X(d_X * d_X, 0.0);
  for (size_t p = 0; p < d_X; ++p) {
    for (size_t q = p; q < d_X; ++q) {
      double acc = 0.0;
      for (size_t n = 0; n < n_samples; ++n) {
        acc += X_K[n * d_X + p] * X_K[n * d_X + q];
      }
      G_X[p * d_X + q] = acc;
      G_X[q * d_X + p] = acc;
    }
  }
  double tr_G = 0.0;
  for (size_t p = 0; p < d_X; ++p) tr_G += G_X[p * d_X + p];
  const double mean_diag = tr_G / static_cast<double>(d_X);
  res.lambda = alpha * std::max(mean_diag, 1.0e-6);
  res.lambda = std::max(res.lambda, 1.0e-12 * std::max(mean_diag, 1.0));

  // Regularize G_reg = G_X + lambda * I
  for (size_t p = 0; p < d_X; ++p) G_X[p * d_X + p] += res.lambda;

  // Form RHS = X_K^T A [d_X, d_out]
  std::vector<double> RHS(d_X * d_out, 0.0);
  for (size_t p = 0; p < d_X; ++p) {
    for (size_t o = 0; o < d_out; ++o) {
      double acc = 0.0;
      for (size_t n = 0; n < n_samples; ++n) {
        acc += X_K[n * d_X + p] * A[n * d_out + o];
      }
      RHS[p * d_out + o] = acc;
    }
  }

  // 5. Solve SPD (G_X + lambda I) Delta_M_K^T = X_K^T A via exact Cholesky
  const auto L_primal = cholesky_factor_spd(G_X, d_X);
  // Delta_MT has shape [d_X, d_out] (row p, col o)
  const auto Delta_MT = cholesky_solve_spd(L_primal, d_X, RHS, d_out);

  // Apply Delta_M_K to W_K' = W_K + Delta_M_K
  for (size_t ki = 0; ki < n_kept; ++ki) {
    const size_t h = res.kept_heads[ki];
    for (size_t o = 0; o < d_out; ++o) {
      for (size_t j = 0; j < d_v; ++j) {
        const double delta = Delta_MT[(ki * d_v + j) * d_out + o];
        const size_t w_off = o * d_v + j;
        const double w_new = static_cast<double>(W_heads[h * d_out * d_v + w_off]) + delta;
        res.W_K_repaired[ki * d_out * d_v + w_off] = static_cast<float>(w_new);
        res.W_full_repaired[h * d_out * d_v + w_off] = static_cast<float>(w_new);
      }
    }
  }

  // 6. Compute repaired residual R_primal = A - X_K * Delta_M_K^T [n_samples, d_out]
  //    and exact MSE / NMSE after repair (in f64 exact solve; also matches W_K' float)
  std::vector<double> R_primal(n_samples * d_out, 0.0);
  double err_after_sq = 0.0;
  for (size_t n = 0; n < n_samples; ++n) {
    for (size_t o = 0; o < d_out; ++o) {
      double pred_delta = 0.0;
      for (size_t p = 0; p < d_X; ++p) {
        pred_delta += X_K[n * d_X + p] * Delta_MT[p * d_out + o];
      }
      const double r_no = A[n * d_out + o] - pred_delta;
      R_primal[n * d_out + o] = r_no;
      err_after_sq += r_no * r_no;
    }
  }
  res.mse_after = err_after_sq / denom_elem;
  res.nmse_after = err_after_sq / denom_norm;

  // 7. Residual identity verification:
  //    - For n_samples <= 1024: exact dual Woodbury identity:
  //        || (A - X_K Delta_M_K^T) - lambda * (X_K X_K^T + lambda I_N)^{-1} A ||_F
  //    - For n_samples > 1024: O(d_X^2 * d_out) primal normal-equation relative residual:
  //        || (G_X + lambda I) Delta_M_K^T - RHS ||_F / max(||RHS||_F, 1.0)
  //      (avoids O(N^2) RAM / O(N^3) Cholesky blowup on large calibration corpora).
  if (verify_residual_identity && n_samples <= kMaxDualWoodburySamples) {
    std::vector<double> K_reg(n_samples * n_samples, 0.0);
    for (size_t i = 0; i < n_samples; ++i) {
      for (size_t j = i; j < n_samples; ++j) {
        double acc = 0.0;
        for (size_t p = 0; p < d_X; ++p) {
          acc += X_K[i * d_X + p] * X_K[j * d_X + p];
        }
        K_reg[i * n_samples + j] = acc;
        K_reg[j * n_samples + i] = acc;
      }
      K_reg[i * n_samples + i] += res.lambda;
    }
    const auto L_dual = cholesky_factor_spd(K_reg, n_samples);
    const auto Z_dual = cholesky_solve_spd(L_dual, n_samples, A, d_out);
    double id_err_sq = 0.0;
    for (size_t idx = 0; idx < n_samples * d_out; ++idx) {
      const double diff = R_primal[idx] - res.lambda * Z_dual[idx];
      id_err_sq += diff * diff;
    }
    res.residual_identity_error = std::sqrt(id_err_sq);
  } else if (verify_residual_identity) {
    double primal_err_sq = 0.0;
    double rhs_norm_sq = 0.0;
    for (size_t p = 0; p < d_X; ++p) {
      for (size_t o = 0; o < d_out; ++o) {
        double lhs = 0.0;
        for (size_t q = 0; q < d_X; ++q) {
          lhs += G_X[p * d_X + q] * Delta_MT[q * d_out + o];
        }
        const double rhs_val = RHS[p * d_out + o];
        const double diff = lhs - rhs_val;
        primal_err_sq += diff * diff;
        rhs_norm_sq += rhs_val * rhs_val;
      }
    }
    res.residual_identity_error = std::sqrt(primal_err_sq) / std::max(std::sqrt(rhs_norm_sq), 1.0);
  }

  return res;
}

// ============================================================================
// 4. Exact Affine Map Composition: (R2, z2) o (R1, z1) = (R2 * R1, R2 * z1 + z2)
// ============================================================================

struct AffineMap {
  size_t out_dim = 0;
  size_t in_dim = 0;
  std::vector<double> R;  // [out_dim * in_dim] row-major
  std::vector<double> z;  // [out_dim]
};

inline AffineMap compose_affine(
    const std::vector<double>& R2,
    const std::vector<double>& z2,
    const std::vector<double>& R1,
    const std::vector<double>& z1,
    size_t d_out,
    size_t d_mid,
    size_t d_in) {
  if (d_out == 0 || d_mid == 0 || d_in == 0 ||
      R2.size() != d_out * d_mid || z2.size() != d_out ||
      R1.size() != d_mid * d_in || z1.size() != d_mid) {
    throw std::invalid_argument("compose_affine: dimension mismatch");
  }
  for (double v : R2) if (!std::isfinite(v)) throw std::invalid_argument("compose_affine: non-finite R2");
  for (double v : z2) if (!std::isfinite(v)) throw std::invalid_argument("compose_affine: non-finite z2");
  for (double v : R1) if (!std::isfinite(v)) throw std::invalid_argument("compose_affine: non-finite R1");
  for (double v : z1) if (!std::isfinite(v)) throw std::invalid_argument("compose_affine: non-finite z1");
  AffineMap out{};
  out.out_dim = d_out;
  out.in_dim = d_in;
  out.R.assign(d_out * d_in, 0.0);
  out.z.assign(d_out, 0.0);

  for (size_t i = 0; i < d_out; ++i) {
    double zi = z2[i];
    for (size_t m = 0; m < d_mid; ++m) {
      const double r2_im = R2[i * d_mid + m];
      zi += r2_im * z1[m];
      for (size_t j = 0; j < d_in; ++j) {
        out.R[i * d_in + j] += r2_im * R1[m * d_in + j];
      }
    }
    out.z[i] = zi;
  }
  return out;
}

inline AffineMap compose_affine(const AffineMap& f2, const AffineMap& f1) {
  if (f2.in_dim != f1.out_dim) {
    throw std::invalid_argument("compose_affine: f2.in_dim must equal f1.out_dim");
  }
  return compose_affine(f2.R, f2.z, f1.R, f1.z, f2.out_dim, f2.in_dim, f1.in_dim);
}

inline std::vector<double> apply_affine(const AffineMap& f, const std::vector<double>& x) {
  if (x.size() != f.in_dim || f.R.size() != f.out_dim * f.in_dim || f.z.size() != f.out_dim) {
    throw std::invalid_argument("apply_affine: dimension mismatch");
  }
  for (double v : f.R) if (!std::isfinite(v)) throw std::invalid_argument("apply_affine: non-finite R");
  for (double v : f.z) if (!std::isfinite(v)) throw std::invalid_argument("apply_affine: non-finite z");
  for (double v : x) if (!std::isfinite(v)) throw std::invalid_argument("apply_affine: non-finite x");
  std::vector<double> y(f.out_dim, 0.0);
  for (size_t i = 0; i < f.out_dim; ++i) {
    double acc = f.z[i];
    for (size_t j = 0; j < f.in_dim; ++j) {
      acc += f.R[i * f.in_dim + j] * x[j];
    }
    y[i] = acc;
  }
  return y;
}

}  // namespace headprune
}  // namespace neutr
