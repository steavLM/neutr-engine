// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_head_prune_ridge.cpp — Host C++20 unit & mathematical-invariant tests for
// engines/common/neutr_head_prune_ridge.hpp (Band 3: Hadamard-rotated W3/W4,
// balanced low-rank SVD residual, and zero-retrain dead-head pruning + ridge).
// =============================================================================
// Compile:
//   g++ -O2 -std=c++20 -Wall -Wextra -Wpedantic -Werror -DNDEBUG -Iengines/common \
//       tests/common/test_head_prune_ridge.cpp -o /tmp/test_head_prune_ridge -lm

#include "neutr_head_prune_ridge.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

using namespace neutr::headprune;

static int g_failures = 0;
static int g_checks = 0;

#define TEST_CHECK_TRUE(cond, msg)                                                     \
  do {                                                                                 \
    ++g_checks;                                                                        \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond); \
      ++g_failures;                                                                    \
    }                                                                                  \
  } while (0)

#define TEST_CHECK_NEAR(a, b, tol, msg)                                                \
  do {                                                                                 \
    ++g_checks;                                                                        \
    const double _va = static_cast<double>(a);                                         \
    const double _vb = static_cast<double>(b);                                         \
    if (!std::isfinite(_va) || !std::isfinite(_vb) || std::fabs(_va - _vb) > (tol)) {  \
      std::fprintf(stderr, "[FAIL] %s:%d: %s (got %.10g, expected %.10g, tol %.3g)\n", \
                   __FILE__, __LINE__, msg, _va, _vb, static_cast<double>(tol));       \
      ++g_failures;                                                                    \
    }                                                                                  \
  } while (0)

// ---------------------------------------------------------------------------
// 1. FWHT Involution, T = H D P Orthogonality (T^T T = I, T T^T = I), FP16 RNE
// ---------------------------------------------------------------------------
static void test_hadamard_orthogonality_and_fp16() {
  std::mt19937 rng(42);
  std::normal_distribution<double> nd(0.0, 1.0);

  // FWHT H^2 = I across power-of-2 block sizes
  for (size_t B : {size_t{2}, size_t{4}, size_t{8}, size_t{16}, size_t{32}, size_t{64}, size_t{128}}) {
    std::vector<double> x(B), y(B);
    for (size_t i = 0; i < B; ++i) x[i] = nd(rng);
    y = x;
    fwht_inplace(y.data(), B);
    fwht_inplace(y.data(), B);
    double max_err = 0.0;
    for (size_t i = 0; i < B; ++i) max_err = std::max(max_err, std::fabs(y[i] - x[i]));
    TEST_CHECK_TRUE(max_err < 1.0e-12, "fwht_inplace double involution H^2 = I");

    std::vector<float> xf(B), yf(B);
    for (size_t i = 0; i < B; ++i) xf[i] = static_cast<float>(x[i]);
    yf = xf;
    fwht_inplace(yf.data(), B);
    fwht_inplace(yf.data(), B);
    float max_err_f = 0.0f;
    for (size_t i = 0; i < B; ++i) max_err_f = std::max(max_err_f, std::fabs(yf[i] - xf[i]));
    TEST_CHECK_TRUE(max_err_f < 1.0e-5f, "fwht_inplace float involution H^2 = I");
  }

  // T = H D P orthogonality: T^T T = I and T T^T = I (single-block & multi-block)
  for (auto [dim, blk] : std::vector<std::pair<size_t, size_t>>{{16, 16}, {64, 16}, {64, 64}, {128, 32}}) {
    const auto tf = make_hadamard_transform(dim, blk, 0xCAFEBABEULL + dim);
    const double ortho_err = verify_hadamard_orthogonality(tf);
    TEST_CHECK_TRUE(ortho_err < 1.0e-12, "T^T T = I exact to 1e-12");

    // Also verify T T^T = I and in-place aliasing safety (out == x)
    std::vector<float> x(dim), tmp(dim), roundtrip(dim);
    for (size_t i = 0; i < dim; ++i) x[i] = static_cast<float>(nd(rng));
    apply_hadamard_T_transpose(tf, x.data(), tmp.data());
    apply_hadamard_T(tf, tmp.data(), roundtrip.data());
    double max_tt = 0.0;
    for (size_t i = 0; i < dim; ++i) {
      max_tt = std::max(max_tt, static_cast<double>(std::fabs(roundtrip[i] - x[i])));
    }
    TEST_CHECK_TRUE(max_tt < 1.0e-5, "T (T^T x) == x in float32");

    // In-place aliasing check
    std::vector<float> alias = x;
    apply_hadamard_T(tf, alias.data(), alias.data());
    apply_hadamard_T_transpose(tf, alias.data(), alias.data());
    double max_alias = 0.0;
    for (size_t i = 0; i < dim; ++i) {
      max_alias = std::max(max_alias, static_cast<double>(std::fabs(alias[i] - x[i])));
    }
    TEST_CHECK_TRUE(max_alias < 1.0e-5, "apply_hadamard_T / T^T safe when out == x");
  }

  // Exact IEEE FP16 round-to-nearest-even checks
  TEST_CHECK_NEAR(round_fp16(0.0f), 0.0f, 1e-12, "FP16 zero");
  TEST_CHECK_NEAR(round_fp16(1.0f), 1.0f, 1e-12, "FP16 1.0");
  TEST_CHECK_NEAR(round_fp16(-2.5f), -2.5f, 1e-12, "FP16 -2.5");
  TEST_CHECK_NEAR(round_fp16(65504.0f), 65504.0f, 1e-12, "FP16 max finite");
  TEST_CHECK_NEAR(round_fp16(1.0e9f), 65504.0f, 1e-12, "FP16 saturate overflow");
  // Tie-to-even at 1.0 + 2^-11 -> 1.0, and 1.0 + 3*2^-11 -> 1.0 + 2^-9
  TEST_CHECK_NEAR(round_fp16(1.0f + std::ldexp(1.0f, -11)), 1.0f, 1e-12, "FP16 RNE tie to even down");
  TEST_CHECK_NEAR(round_fp16(1.0f + 3.0f * std::ldexp(1.0f, -11)),
                  1.0f + std::ldexp(1.0f, -9), 1e-12, "FP16 RNE tie to even up");
  // Subnormal min positive 2^-24
  TEST_CHECK_NEAR(round_fp16(std::ldexp(1.0f, -24)), std::ldexp(1.0f, -24), 1e-12, "FP16 min subnormal");
  TEST_CHECK_NEAR(round_fp16(std::ldexp(1.0f, -25)), 0.0f, 1e-12, "FP16 subnormal tie to 0");
}

// ---------------------------------------------------------------------------
// 2. Hadamard W3/W4 Quantization: Symmetry, Exact Error Identity, Outlier Gain
// ---------------------------------------------------------------------------
static void test_hadamard_w3_w4_quantization() {
  // Exact symmetric levels c_j = -c_{2^b - 1 - j}
  for (int b : {3, 4}) {
    const size_t n_levels = size_t{1} << b;
    for (size_t j = 0; j < n_levels; ++j) {
      const double cj = symmetric_quant_level(b, j);
      const double cj_mirror = symmetric_quant_level(b, n_levels - 1 - j);
      TEST_CHECK_NEAR(cj, -cj_mirror, 1e-15, "symmetric centered level c_j == -c_{2^b-1-j}");
    }
  }

  std::mt19937 rng(2026);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  const size_t rows = 32;
  const size_t cols = 128;
  const size_t B = 64;
  std::vector<float> W_gauss(rows * cols);
  for (auto& v : W_gauss) v = nd(rng);

  const auto tf = make_hadamard_transform(cols, B, 0x123456789ABCDEFULL);
  const auto q3 = quantize_hadamard_wb(W_gauss.data(), rows, cols, B, 3, tf);
  const auto q4 = quantize_hadamard_wb(W_gauss.data(), rows, cols, B, 4, tf);

  // Exact error identity: W_hat - W == (Q_b(W_tilde) - W_tilde) * T
  TEST_CHECK_TRUE(q3.error_identity_max_abs < 1.0e-12, "W3 exact error identity max_abs < 1e-12");
  TEST_CHECK_TRUE(q3.error_identity_frob < 1.0e-10, "W3 exact error identity frob < 1e-10");
  TEST_CHECK_TRUE(q4.error_identity_max_abs < 1.0e-12, "W4 exact error identity max_abs < 1e-12");
  TEST_CHECK_TRUE(q4.error_identity_frob < 1.0e-10, "W4 exact error identity frob < 1e-10");

  // W4 strictly outperforms W3 on Gaussian weights (theoretical ~0.0115 vs ~0.0374)
  TEST_CHECK_TRUE(q4.nmse < 0.02, "Hadamard W4 Gaussian NMSE < 0.02");
  TEST_CHECK_TRUE(q3.nmse < 0.05, "Hadamard W3 Gaussian NMSE < 0.05");
  TEST_CHECK_TRUE(q4.nmse < 0.5 * q3.nmse, "Hadamard W4 NMSE < 0.5 * W3 NMSE");

  // Heavy-outlier matrix: inject 35x outlier spikes on 2 columns per block
  std::vector<float> W_outlier = W_gauss;
  for (size_t r = 0; r < rows; ++r) {
    W_outlier[r * cols + 7] = ((r % 2 == 0) ? 35.0f : -35.0f);
    W_outlier[r * cols + 71] = ((r % 2 == 0) ? -32.0f : 32.0f);
  }
  const auto tf_id = make_identity_transform(cols);
  const auto q4_plain = quantize_hadamard_wb(W_outlier.data(), rows, cols, B, 4, tf_id);
  const auto q4_had = quantize_hadamard_wb(W_outlier.data(), rows, cols, B, 4, tf);

  TEST_CHECK_TRUE(q4_had.error_identity_frob < 1.0e-9, "Outlier Hadamard W4 exact error identity");
  TEST_CHECK_TRUE(q4_plain.error_identity_frob < 1.0e-9, "Outlier Plain W4 exact error identity");
  TEST_CHECK_TRUE(q4_had.nmse < 0.15 * q4_plain.nmse,
                  "Hadamard-rotated W4 dramatically lowers heavy-outlier NMSE vs plain W4");

  // Also verify against plain max-abs symmetric W4 baseline
  double maxabs_err_sq = 0.0, ref_sq = 0.0;
  for (size_t r = 0; r < rows; ++r) {
    for (size_t b = 0; b < cols / B; ++b) {
      double mabs = 0.0;
      for (size_t j = 0; j < B; ++j) {
        const double v = static_cast<double>(W_outlier[r * cols + b * B + j]);
        mabs = std::max(mabs, std::fabs(v));
        ref_sq += v * v;
      }
      const double step = std::max(mabs / 7.5, 1.0e-7);
      for (size_t j = 0; j < B; ++j) {
        const double v = static_cast<double>(W_outlier[r * cols + b * B + j]);
        const double idx = std::clamp(std::floor(v / step + 8.0), 0.0, 15.0);
        const double qv = step * (-8.0 + idx + 0.5);
        maxabs_err_sq += (qv - v) * (qv - v);
      }
    }
  }
  const double plain_maxabs_nmse = maxabs_err_sq / std::max(ref_sq, 1.0e-30);
  TEST_CHECK_TRUE(q4_had.nmse < 0.35 * plain_maxabs_nmse,
                  "Hadamard-rotated W4 also dramatically beats plain max-abs W4 on outliers");

  // Zero-matrix stability: sigma_e floors at 1e-7, all finite, zero NaN
  std::vector<float> W_zero(4 * 32, 0.0f);
  const auto tf_z = make_hadamard_transform(32, 16, 7);
  const auto q_zero = quantize_hadamard_wb(W_zero.data(), 4, 32, 16, 4, tf_z);
  for (float s : q_zero.block_scales_fp16) {
    TEST_CHECK_TRUE(std::isfinite(s) && s >= 1.0e-7f, "zero-block scale floored at 1e-7");
  }
  for (float v : q_zero.W_hat) {
    TEST_CHECK_TRUE(std::isfinite(v), "zero-block W_hat finite");
  }
}

// ---------------------------------------------------------------------------
// 3. Balanced Low-Rank SVD Residual (Tall, Wide, Square) & Perturbation Bound
// ---------------------------------------------------------------------------
static void test_balanced_low_rank_svd_and_bound() {
  std::mt19937 rng(777);
  std::normal_distribution<double> nd(0.0, 1.0);

  // Test tall (36x20), wide (20x36), and square (24x24) matrices -> exercises BOTH dual paths!
  for (auto [rows, cols, rank] : std::vector<std::tuple<size_t, size_t, size_t>>{
           {36, 20, 6}, {20, 36, 6}, {24, 24, 8}}) {
    std::vector<double> W(rows * cols);
    for (auto& v : W) v = nd(rng);

    const size_t k = std::min(rows, cols);
    // Full rank reconstruction check
    const auto full_svd = balanced_low_rank_svd(W, rows, cols, k);
    TEST_CHECK_TRUE(full_svd.reconstruction_frob_err < 1.0e-10,
                    "full-rank balanced SVD reconstructs W_perp to < 1e-10");
    TEST_CHECK_NEAR(full_svd.sigma_r_plus_1, 0.0, 1e-12, "full-rank sigma_{k+1} == 0");

    // Truncated rank-r check
    const auto svd = balanced_low_rank_svd(W, rows, cols, rank);
    TEST_CHECK_NEAR(svd.sigma_1, svd.singular_values[0], 1e-15, "sigma_1 matches singular_values[0]");
    TEST_CHECK_NEAR(svd.sigma_r_plus_1, svd.singular_values[rank], 1e-15, "sigma_{r+1} matches");

    // Verify balanced factor spectral norms: ||F||_2 == ||G||_2 == sqrt(sigma_1)
    const double norm_F = spectral_norm_2(svd.F, rows, rank);
    const double norm_G = spectral_norm_2(svd.G, rank, cols);
    TEST_CHECK_NEAR(norm_F, std::sqrt(svd.sigma_1), 1e-9, "||F||_2 == sqrt(sigma_1)");
    TEST_CHECK_NEAR(norm_G, std::sqrt(svd.sigma_1), 1e-9, "||G||_2 == sqrt(sigma_1)");

    // Verify exact Eckart-Young spectral residual: ||W_perp - F G||_2 == sigma_{r+1}
    std::vector<double> resid(rows * cols, 0.0);
    for (size_t i = 0; i < rows; ++i) {
      for (size_t c = 0; c < cols; ++c) {
        double fg = 0.0;
        for (size_t j = 0; j < rank; ++j) fg += svd.F[i * rank + j] * svd.G[j * cols + c];
        resid[i * cols + c] = W[i * cols + c] - fg;
      }
    }
    const double resid_spec = spectral_norm_2(resid, rows, cols);
    TEST_CHECK_NEAR(resid_spec, svd.sigma_r_plus_1, 1e-9, "||W_perp - F G||_2 == sigma_{r+1}");

    // Verify perturbation bound across multiple random perturbations (dF, dG)
    for (double eps : {0.01, 0.1, 0.5}) {
      std::vector<double> dF(rows * rank), dG(rank * cols);
      for (auto& v : dF) v = nd(rng) * eps;
      for (auto& v : dG) v = nd(rng) * eps;

      const double norm_dF = spectral_norm_2(dF, rows, rank);
      const double norm_dG = spectral_norm_2(dG, rank, cols);
      const double bound = low_rank_perturbation_bound(svd.sigma_r_plus_1, svd.sigma_1, norm_dF, norm_dG);

      std::vector<double> pert_err(rows * cols, 0.0);
      for (size_t i = 0; i < rows; ++i) {
        for (size_t c = 0; c < cols; ++c) {
          double approx = 0.0;
          for (size_t j = 0; j < rank; ++j) {
            approx += (svd.F[i * rank + j] + dF[i * rank + j]) *
                      (svd.G[j * cols + c] + dG[j * cols + c]);
          }
          pert_err[i * cols + c] = W[i * cols + c] - approx;
        }
      }
      const double actual_err = spectral_norm_2(pert_err, rows, cols);
      TEST_CHECK_TRUE(actual_err <= bound + 1.0e-9,
                      "||W_perp - (F+dF)(G+dG)||_2 <= low_rank_perturbation_bound");
    }
  }

  // Test split_and_low_rank_residual W = [W_|| W_perp]
  std::vector<float> W_full(16 * 24);
  for (auto& v : W_full) v = static_cast<float>(nd(rng));
  const auto split = split_and_low_rank_residual(W_full.data(), 16, 24, 8, 4);
  TEST_CHECK_TRUE(split.parallel_cols == 8 && split.perp_cols == 16, "W = [W_|| W_perp] split shapes");
  TEST_CHECK_TRUE(split.perp_svd.rank == 4 && split.perp_svd.sigma_1 >= split.perp_svd.sigma_r_plus_1,
                  "W_perp balanced SVD singular values ordered");
}

// ---------------------------------------------------------------------------
// 4. Zero-Retrain Dead-Head Pruning + Closed-Form Ridge Repair & Identity Check
// ---------------------------------------------------------------------------
static void test_dead_head_pruning_and_ridge_repair() {
  std::mt19937 rng(2027);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  const size_t n_heads = 8;
  const size_t d_v = 8;
  const size_t d_out = 32;
  const size_t n_samples = 160;
  const size_t drop_k = 2;

  // Construct W_heads [n_heads, d_out, d_v]:
  // Heads 2 and 5 are weak/redundant "dead" heads (small kappa_h, linear combo of kept heads + bias drift)
  std::vector<float> W_heads(n_heads * d_out * d_v);
  for (size_t h = 0; h < n_heads; ++h) {
    const float scale = (h == 2 || h == 5) ? 0.14f : 1.0f;
    for (size_t i = 0; i < d_out * d_v; ++i) {
      W_heads[h * d_out * d_v + i] = nd(rng) * scale;
    }
  }
  std::vector<float> bias_b(d_out);
  for (auto& v : bias_b) v = nd(rng) * 0.3f;

  // Mixing matrices linking dead heads' outputs strongly to kept heads + constant mean offset
  std::vector<float> mix2(d_v * d_v), mix5(d_v * d_v);
  for (auto& v : mix2) v = nd(rng) * 0.4f;
  for (auto& v : mix5) v = nd(rng) * 0.4f;

  std::vector<float> X_in(n_samples * d_out);
  std::vector<float> Y_heads(n_samples * n_heads * d_v, 0.0f);
  for (size_t n = 0; n < n_samples; ++n) {
    for (size_t o = 0; o < d_out; ++o) X_in[n * d_out + o] = nd(rng);
    for (size_t h = 0; h < n_heads; ++h) {
      if (h == 2 || h == 5) continue;
      for (size_t j = 0; j < d_v; ++j) {
        Y_heads[(n * n_heads + h) * d_v + j] = nd(rng);
      }
    }
    // Dead head 2 = 0.7 * mix2 * y_0 + 0.3 * mix5 * y_1 + constant offset 1.2 + small noise
    // Dead head 5 = 0.6 * mix5 * y_3 + 0.4 * mix2 * y_4 - constant offset 0.9 + small noise
    for (size_t j = 0; j < d_v; ++j) {
      float acc2 = 1.2f + 0.03f * nd(rng);
      float acc5 = -0.9f + 0.03f * nd(rng);
      for (size_t k = 0; k < d_v; ++k) {
        acc2 += 0.7f * mix2[j * d_v + k] * Y_heads[(n * n_heads + 0) * d_v + k]
              + 0.3f * mix5[j * d_v + k] * Y_heads[(n * n_heads + 1) * d_v + k];
        acc5 += 0.6f * mix5[j * d_v + k] * Y_heads[(n * n_heads + 3) * d_v + k]
              + 0.4f * mix2[j * d_v + k] * Y_heads[(n * n_heads + 4) * d_v + k];
      }
      Y_heads[(n * n_heads + 2) * d_v + j] = acc2;
      Y_heads[(n * n_heads + 5) * d_v + j] = acc5;
    }
  }

  // 1. Check compute_head_kappa ranks heads {2, 5} as the two lowest-kappa heads
  const auto kappa = compute_head_kappa(W_heads.data(), Y_heads.data(), X_in.data(),
                                        n_samples, n_heads, d_v, d_out);
  TEST_CHECK_TRUE(kappa.size() == n_heads, "kappa has length n_heads");
  for (size_t h = 0; h < n_heads; ++h) {
    if (h != 2 && h != 5) {
      TEST_CHECK_TRUE(kappa[2] < kappa[h], "dead head 2 has strictly lower kappa than live heads");
      TEST_CHECK_TRUE(kappa[5] < kappa[h], "dead head 5 has strictly lower kappa than live heads");
    }
  }

  // 2. Run prune_heads_and_ridge_repair
  const auto res = prune_heads_and_ridge_repair(
      W_heads.data(), bias_b.data(), Y_heads.data(), X_in.data(),
      n_samples, n_heads, d_v, d_out, drop_k, 1.0e-2);

  TEST_CHECK_TRUE(res.dropped_heads.size() == 2, "dropped exactly 2 heads");
  const bool dropped_2_and_5 =
      (res.dropped_heads[0] == 2 && res.dropped_heads[1] == 5) ||
      (res.dropped_heads[0] == 5 && res.dropped_heads[1] == 2);
  TEST_CHECK_TRUE(dropped_2_and_5, "dropped exact lowest-kappa heads {2, 5}");
  TEST_CHECK_TRUE(res.kept_heads.size() == n_heads - drop_k, "kept remaining 6 heads");

  // Dropped heads are strictly zeroed in W_full_repaired
  for (size_t dh : res.dropped_heads) {
    for (size_t i = 0; i < d_out * d_v; ++i) {
      TEST_CHECK_NEAR(res.W_full_repaired[dh * d_out * d_v + i], 0.0f, 1e-12,
                      "dropped head weight zeroed");
    }
  }

  // Bias absorption strictly improves over raw pruning, and ridge repair drastically lowers NMSE
  TEST_CHECK_TRUE(res.nmse_bias_only < res.nmse_before,
                  "absorbed bias b_tilde lowers NMSE vs raw pruning");
  TEST_CHECK_TRUE(res.nmse_after < 0.05 * res.nmse_before,
                  "closed-form ridge repair achieves >20x NMSE reduction vs un-repaired pruning");
  TEST_CHECK_TRUE(res.nmse_after < 0.1 * res.nmse_bias_only,
                  "closed-form ridge repair achieves >10x NMSE reduction beyond bias absorption");

  // Exact Woodbury residual identity check (< 1e-7, typically < 1e-11)
  TEST_CHECK_TRUE(res.residual_identity_error < 1.0e-7,
                  "Woodbury residual identity ||(A - X_K dM_K^T) - lambda(X_K X_K^T + lambda I)^-1 A||_F < 1e-7");

  // Verify direct forward evaluation using returned float W_full_repaired and b_tilde matches mse_after
  double fwd_err_sq = 0.0;
  for (size_t n = 0; n < n_samples; ++n) {
    for (size_t o = 0; o < d_out; ++o) {
      double y_orig = static_cast<double>(bias_b[o]);
      double y_rep = static_cast<double>(res.b_tilde[o]);
      for (size_t h = 0; h < n_heads; ++h) {
        const float* Wh = W_heads.data() + (h * d_out + o) * d_v;
        const float* Wr = res.W_full_repaired.data() + (h * d_out + o) * d_v;
        const float* yh = Y_heads.data() + (n * n_heads + h) * d_v;
        for (size_t j = 0; j < d_v; ++j) {
          y_orig += static_cast<double>(Wh[j]) * static_cast<double>(yh[j]);
          y_rep += static_cast<double>(Wr[j]) * static_cast<double>(yh[j]);
        }
      }
      const double diff = y_orig - y_rep;
      fwd_err_sq += diff * diff;
    }
  }
  const double fwd_mse = fwd_err_sq / static_cast<double>(n_samples * d_out);
  TEST_CHECK_NEAR(fwd_mse, res.mse_after, 1.0e-5,
                  "direct forward pass with W_full_repaired + b_tilde matches mse_after");

  // Edge case: drop_k == 0 -> exact 0 error and unchanged weights/bias
  const auto res_zero = prune_heads_and_ridge_repair(
      W_heads.data(), bias_b.data(), Y_heads.data(), X_in.data(),
      n_samples, n_heads, d_v, d_out, 0, 1.0e-2);
  TEST_CHECK_NEAR(res_zero.mse_before, 0.0, 1e-15, "drop_k=0 mse_before == 0");
  TEST_CHECK_NEAR(res_zero.mse_after, 0.0, 1e-15, "drop_k=0 mse_after == 0");
  TEST_CHECK_TRUE(res_zero.dropped_heads.empty() && res_zero.kept_heads.size() == n_heads,
                  "drop_k=0 keeps all heads");

  // Edge case: nullptr bias & rank-deficient collinear kept heads (ridge lambda keeps SPD!)
  std::vector<float> Y_collinear = Y_heads;
  for (size_t n = 0; n < n_samples; ++n) {
    // Make head 1 an exact copy of head 0 -> rank-deficient X_K^T X_K
    for (size_t j = 0; j < d_v; ++j) {
      Y_collinear[(n * n_heads + 1) * d_v + j] = Y_collinear[(n * n_heads + 0) * d_v + j];
    }
  }
  const auto res_col = prune_heads_and_ridge_repair(
      W_heads.data(), nullptr, Y_collinear.data(), X_in.data(),
      n_samples, n_heads, d_v, d_out, 2, 1.0e-2);
  TEST_CHECK_TRUE(std::isfinite(res_col.nmse_after) && res_col.nmse_after < res_col.nmse_before,
                  "rank-deficient collinear X_K stays strictly SPD and lowers NMSE");
  TEST_CHECK_TRUE(res_col.residual_identity_error < 1.0e-7,
                  "Woodbury residual identity < 1e-7 on collinear X_K");

  // JSON formatting check
  const std::string json = res.to_json_string();
  TEST_CHECK_TRUE(json.find("\"nmse_after\"") != std::string::npos &&
                      json.find("\"residual_identity_error\"") != std::string::npos,
                  "HeadPruneRidgeResult::to_json_string emits expected fields");
}

// ---------------------------------------------------------------------------
// 5. Exact Affine Composition: (R2, z2) o (R1, z1) == (R2*R1, R2*z1 + z2)
// ---------------------------------------------------------------------------
static void test_affine_composition() {
  std::mt19937 rng(999);
  std::normal_distribution<double> nd(0.0, 1.0);

  const size_t d0 = 7, d1 = 5, d2 = 9, d3 = 4;
  auto make_random_affine = [&](size_t out_d, size_t in_d) {
    AffineMap f{};
    f.out_dim = out_d;
    f.in_dim = in_d;
    f.R.resize(out_d * in_d);
    f.z.resize(out_d);
    for (auto& v : f.R) v = nd(rng);
    for (auto& v : f.z) v = nd(rng);
    return f;
  };

  const auto f1 = make_random_affine(d1, d0);
  const auto f2 = make_random_affine(d2, d1);
  const auto f3 = make_random_affine(d3, d2);

  const auto f21 = compose_affine(f2.R, f2.z, f1.R, f1.z, d2, d1, d0);
  TEST_CHECK_TRUE(f21.out_dim == d2 && f21.in_dim == d0, "compose_affine output dimensions");

  // Evaluate (f2 o f1)(x) == f2(f1(x)) over 20 random vectors
  for (int t = 0; t < 20; ++t) {
    std::vector<double> x(d0);
    for (auto& v : x) v = nd(rng);
    const auto y_seq = apply_affine(f2, apply_affine(f1, x));
    const auto y_comp = apply_affine(f21, x);
    for (size_t i = 0; i < d2; ++i) {
      TEST_CHECK_NEAR(y_comp[i], y_seq[i], 1.0e-12, "(f2 o f1)(x) == f2(f1(x))");
    }
  }

  // Associativity: (f3 o f2) o f1 == f3 o (f2 o f1)
  const auto lhs = compose_affine(compose_affine(f3, f2), f1);
  const auto rhs = compose_affine(f3, compose_affine(f2, f1));
  for (size_t i = 0; i < lhs.R.size(); ++i) {
    TEST_CHECK_NEAR(lhs.R[i], rhs.R[i], 1.0e-12, "compose_affine R associativity");
  }
  for (size_t i = 0; i < lhs.z.size(); ++i) {
    TEST_CHECK_NEAR(lhs.z[i], rhs.z[i], 1.0e-12, "compose_affine z associativity");
  }
}

// ---------------------------------------------------------------------------
// 6. P1-4 Regressions: Rank-1 64x64 SVD Noise Floor, NaN Rejection, +inf Bound,
//    alpha=1e-20 Collinear X_K Floor, and n_samples > 1024 Primal Residual Path
// ---------------------------------------------------------------------------
template <typename Fn>
static void expect_throws_invalid_arg(Fn&& fn, const char* msg) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  TEST_CHECK_TRUE(threw, msg);
}

static void test_p1_4_numerical_safety_regressions() {
  std::mt19937 rng(4040);
  std::normal_distribution<double> nd(0.0, 1.0);

  // 1. Exact rank-1 64x64 (tall/square path) and 24x64 (wide path) SVD noise floor & F^T F == G G^T
  for (auto [rows, cols, rank] : std::vector<std::tuple<size_t, size_t, size_t>>{
           {64, 64, 16}, {24, 64, 12}}) {
    std::vector<double> u(rows), v(cols);
    double u_sq = 0.0, v_sq = 0.0;
    for (size_t i = 0; i < rows; ++i) {
      u[i] = nd(rng);
      u_sq += u[i] * u[i];
    }
    for (size_t j = 0; j < cols; ++j) {
      v[j] = nd(rng);
      v_sq += v[j] * v[j];
    }
    const double true_sigma1 = std::sqrt(u_sq) * std::sqrt(v_sq);
    std::vector<double> W_rank1(rows * cols, 0.0);
    for (size_t i = 0; i < rows; ++i) {
      for (size_t j = 0; j < cols; ++j) {
        W_rank1[i * cols + j] = u[i] * v[j];
      }
    }

    const auto svd = balanced_low_rank_svd(W_rank1, rows, cols, rank);
    TEST_CHECK_NEAR(svd.sigma_1, true_sigma1, 1.0e-9, "rank-1 sigma_1 exact");
    TEST_CHECK_NEAR(svd.sigma_r_plus_1, 0.0, 1.0e-15, "rank-1 sigma_{r+1} == 0");
    TEST_CHECK_TRUE(svd.reconstruction_frob_err < 1.0e-10, "rank-1 F*G reconstructs W cleanly");

    // All nullspace singular values and factor slices j >= 1 MUST be strictly zero (no noise amplification)
    for (size_t j = 1; j < svd.singular_values.size(); ++j) {
      TEST_CHECK_NEAR(svd.singular_values[j], 0.0, 1.0e-15, "rank-1 nullspace singular value zeroed");
    }
    double max_null_F = 0.0, max_null_G = 0.0;
    for (size_t j = 1; j < rank; ++j) {
      for (size_t i = 0; i < rows; ++i) max_null_F = std::max(max_null_F, std::fabs(svd.F[i * rank + j]));
      for (size_t c = 0; c < cols; ++c) max_null_G = std::max(max_null_G, std::fabs(svd.G[j * cols + c]));
    }
    TEST_CHECK_NEAR(max_null_F, 0.0, 1.0e-15, "rank-1 nullspace F[:, j>=1] strictly 0");
    TEST_CHECK_NEAR(max_null_G, 0.0, 1.0e-15, "rank-1 nullspace G[j>=1, :] strictly 0");

    // Verify exact balancedness F^T F == G G^T across all r x r entries
    double max_bal_diff = 0.0;
    for (size_t a = 0; a < rank; ++a) {
      for (size_t b = 0; b < rank; ++b) {
        double ftf = 0.0, ggt = 0.0;
        for (size_t i = 0; i < rows; ++i) ftf += svd.F[i * rank + a] * svd.F[i * rank + b];
        for (size_t c = 0; c < cols; ++c) ggt += svd.G[a * cols + c] * svd.G[b * cols + c];
        max_bal_diff = std::max(max_bal_diff, std::fabs(ftf - ggt));
      }
    }
    TEST_CHECK_TRUE(max_bal_diff < 1.0e-10, "rank-1 balancedness F^T F == G G^T");
  }

  // 2. low_rank_perturbation_bound fail-closed (+inf, never NaN)
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double pinf = std::numeric_limits<double>::infinity();
  for (double b : {
           low_rank_perturbation_bound(qnan, 1.0, 0.1, 0.1),
           low_rank_perturbation_bound(0.1, qnan, 0.1, 0.1),
           low_rank_perturbation_bound(0.1, 1.0, qnan, 0.1),
           low_rank_perturbation_bound(0.1, 1.0, 0.1, qnan),
           low_rank_perturbation_bound(pinf, 1.0, 0.1, 0.1),
           low_rank_perturbation_bound(-0.1, 1.0, 0.1, 0.1),
           low_rank_perturbation_bound(0.1, -1.0, 0.1, 0.1),
       }) {
    TEST_CHECK_TRUE(std::isinf(b) && b > 0.0 && !std::isnan(b),
                    "low_rank_perturbation_bound returns +inf on NaN/Inf/negative");
  }

  // 3. NaN/Inf rejection across all APIs (throws std::invalid_argument, zero silent coercion)
  const float qnan_f = std::numeric_limits<float>::quiet_NaN();
  const float pinf_f = std::numeric_limits<float>::infinity();
  {
    const auto tf16 = make_hadamard_transform(16, 16, 99);
    std::vector<float> w_nan(32, 1.0f);
    w_nan[5] = qnan_f;
    expect_throws_invalid_arg([&]() { (void)quantize_hadamard_wb(w_nan.data(), 2, 16, 16, 4, tf16); },
                              "quantize_hadamard_wb rejects NaN");
    w_nan[5] = pinf_f;
    expect_throws_invalid_arg([&]() { (void)quantize_hadamard_wb(w_nan.data(), 2, 16, 16, 4, tf16); },
                              "quantize_hadamard_wb rejects Inf");

    std::vector<float> v_nan(16, 1.0f), v_out(16, 0.0f);
    v_nan[3] = qnan_f;
    expect_throws_invalid_arg([&]() { fwht_inplace(v_nan.data(), 16); }, "fwht_inplace rejects NaN");
    expect_throws_invalid_arg([&]() { apply_hadamard_T(tf16, v_nan.data(), v_out.data()); },
                              "apply_hadamard_T rejects NaN");
    expect_throws_invalid_arg([&]() { apply_hadamard_T_transpose(tf16, v_nan.data(), v_out.data()); },
                              "apply_hadamard_T_transpose rejects NaN");

    std::vector<double> mat_nan(16, 0.0);
    mat_nan[0] = 1.0;
    mat_nan[5] = qnan;
    expect_throws_invalid_arg([&]() { (void)jacobi_symmetric_eigen(mat_nan, 4); },
                              "jacobi_symmetric_eigen rejects NaN");
    expect_throws_invalid_arg([&]() { (void)balanced_low_rank_svd(mat_nan, 4, 4, 2); },
                              "balanced_low_rank_svd rejects NaN");
    expect_throws_invalid_arg([&]() { (void)spectral_norm_2(mat_nan, 4, 4); },
                              "spectral_norm_2 rejects NaN");

    std::vector<double> L_bad = {1.0, 0.0, 0.0, 0.0};
    std::vector<double> B_ok = {1.0, 2.0};
    expect_throws_invalid_arg([&]() { (void)cholesky_solve_spd(L_bad, 2, B_ok, 1); },
                              "cholesky_solve_spd rejects zero diagonal");
    L_bad[3] = qnan;
    expect_throws_invalid_arg([&]() { (void)cholesky_solve_spd(L_bad, 2, B_ok, 1); },
                              "cholesky_solve_spd rejects NaN diagonal");

    // compute_head_kappa & prune_heads_and_ridge_repair reject NaN in W/Y/X/bias
    std::vector<float> W(4 * 8 * 4, 0.5f);
    std::vector<float> Y(16 * 4 * 4, 0.5f);
    std::vector<float> X(16 * 8, 0.5f);
    std::vector<float> b(8, 0.1f);
    W[2] = qnan_f;
    expect_throws_invalid_arg([&]() { (void)compute_head_kappa(W.data(), Y.data(), X.data(), 16, 4, 4, 8); },
                              "compute_head_kappa rejects NaN in W_heads");
    W[2] = 0.5f;
    Y[3] = qnan_f;
    expect_throws_invalid_arg([&]() { (void)compute_head_kappa(W.data(), Y.data(), X.data(), 16, 4, 4, 8); },
                              "compute_head_kappa rejects NaN in Y_heads");
    Y[3] = 0.5f;
    X[4] = pinf_f;
    expect_throws_invalid_arg([&]() { (void)compute_head_kappa(W.data(), Y.data(), X.data(), 16, 4, 4, 8); },
                              "compute_head_kappa rejects Inf in X_in");
    X[4] = 0.5f;
    b[1] = qnan_f;
    expect_throws_invalid_arg(
        [&]() { (void)prune_heads_and_ridge_repair(W.data(), b.data(), Y.data(), X.data(), 16, 4, 4, 8, 1); },
        "prune_heads_and_ridge_repair rejects NaN in bias_b");
  }

  // 4. Tiny alpha = 1e-20 on rank-deficient collinear X_K stays strictly SPD via lambda floor
  {
    const size_t n_heads = 4, d_v = 4, d_out = 8, n_samples = 64;
    std::vector<float> W(n_heads * d_out * d_v), Y(n_samples * n_heads * d_v), X(n_samples * d_out);
    for (size_t h = 0; h < n_heads; ++h) {
      const float sc = (h == 3) ? 0.1f : 1.0f;
      for (size_t i = 0; i < d_out * d_v; ++i) W[h * d_out * d_v + i] = static_cast<float>(nd(rng)) * sc;
    }
    for (size_t n = 0; n < n_samples; ++n) {
      for (size_t o = 0; o < d_out; ++o) X[n * d_out + o] = static_cast<float>(nd(rng));
      for (size_t h = 0; h < n_heads; ++h) {
        for (size_t j = 0; j < d_v; ++j) {
          Y[(n * n_heads + h) * d_v + j] = static_cast<float>(nd(rng));
        }
      }
      // Make head 1 identical to head 0 (rank-deficient X_K) and head 3 correlated with head 0
      for (size_t j = 0; j < d_v; ++j) {
        const float y0 = Y[(n * n_heads + 0) * d_v + j];
        Y[(n * n_heads + 1) * d_v + j] = y0;
        Y[(n * n_heads + 3) * d_v + j] = 0.8f * y0 + 0.5f;
      }
    }
    const auto res_tiny = prune_heads_and_ridge_repair(
        W.data(), nullptr, Y.data(), X.data(), n_samples, n_heads, d_v, d_out, 1, 1.0e-20);
    TEST_CHECK_TRUE(std::isfinite(res_tiny.lambda) && res_tiny.lambda >= 1.0e-12,
                    "alpha=1e-20 floors lambda >= 1e-12 on collinear X_K");
    TEST_CHECK_TRUE(std::isfinite(res_tiny.nmse_after) && res_tiny.nmse_after < res_tiny.nmse_before,
                    "alpha=1e-20 on collinear X_K solves cleanly and lowers NMSE");
    TEST_CHECK_TRUE(std::isfinite(res_tiny.residual_identity_error) &&
                        res_tiny.residual_identity_error < 1.0e-3,
                    "alpha=1e-20 Woodbury residual identity stays finite and within O(kappa * eps)");
  }

  // 5. Large-N (n_samples = 1100 > 1024) uses O(d_X^2 d_out) primal residual without O(N^2) dual alloc
  {
    const size_t n_heads = 4, d_v = 4, d_out = 8, n_samples = 1100;
    std::vector<float> W(n_heads * d_out * d_v), Y(n_samples * n_heads * d_v), X(n_samples * d_out);
    for (size_t h = 0; h < n_heads; ++h) {
      const float sc = (h == 3) ? 0.1f : 1.0f;
      for (size_t i = 0; i < d_out * d_v; ++i) W[h * d_out * d_v + i] = static_cast<float>(nd(rng)) * sc;
    }
    for (size_t n = 0; n < n_samples; ++n) {
      for (size_t o = 0; o < d_out; ++o) X[n * d_out + o] = static_cast<float>(nd(rng));
      for (size_t h = 0; h < n_heads; ++h) {
        for (size_t j = 0; j < d_v; ++j) Y[(n * n_heads + h) * d_v + j] = static_cast<float>(nd(rng));
      }
      for (size_t j = 0; j < d_v; ++j) {
        Y[(n * n_heads + 3) * d_v + j] = 0.7f * Y[(n * n_heads + 0) * d_v + j] + 0.6f;
      }
    }
    const auto res_big = prune_heads_and_ridge_repair(
        W.data(), nullptr, Y.data(), X.data(), n_samples, n_heads, d_v, d_out, 1, 1.0e-2);
    TEST_CHECK_TRUE(std::isfinite(res_big.nmse_after) && res_big.nmse_after < 0.05 * res_big.nmse_before,
                    "n_samples > 1024 ridge repair lowers NMSE");
    TEST_CHECK_TRUE(std::isfinite(res_big.residual_identity_error) && res_big.residual_identity_error < 1.0e-12,
                    "n_samples > 1024 primal normal-equation relative residual < 1e-12");
  }

  // 6. Scale-invariant SVD & sound certified perturbation bound on tiny-scale and high-dynamic-range matrices
  {
    auto verify_certified_residual = [](const std::vector<double>& W,
                                        size_t rows,
                                        size_t cols,
                                        size_t rank,
                                        const char* label) {
      const auto svd = balanced_low_rank_svd(W, rows, cols, rank);
      std::vector<double> resid(rows * cols, 0.0);
      for (size_t i = 0; i < rows; ++i) {
        for (size_t c = 0; c < cols; ++c) {
          double fg = 0.0;
          for (size_t j = 0; j < svd.rank; ++j) fg += svd.F[i * svd.rank + j] * svd.G[j * cols + c];
          resid[i * cols + c] = W[i * cols + c] - fg;
        }
      }
      const double actual_spec = spectral_norm_2(resid, rows, cols);
      const double cert_bound = low_rank_perturbation_bound(svd.sigma_r_plus_1, svd.sigma_1, 0.0, 0.0);
      TEST_CHECK_TRUE(std::isfinite(cert_bound) && actual_spec <= cert_bound,
                      label);
      // Verify balancedness F^T F == G G^T
      double max_bal = 0.0;
      for (size_t a = 0; a < svd.rank; ++a) {
        for (size_t b = 0; b < svd.rank; ++b) {
          double ftf = 0.0, ggt = 0.0;
          for (size_t i = 0; i < rows; ++i) ftf += svd.F[i * svd.rank + a] * svd.F[i * svd.rank + b];
          for (size_t c = 0; c < cols; ++c) ggt += svd.G[a * cols + c] * svd.G[b * cols + c];
          max_bal = std::max(max_bal, std::fabs(ftf - ggt));
        }
      }
      const double scale_ref = std::max(svd.sigma_1, 1.0e-300);
      TEST_CHECK_TRUE(max_bal <= 1.0e-11 * scale_ref, "balancedness F^T F == G G^T preserved under scaling");
      return svd;
    };

    // 6a. Tiny-scale full-rank matrix 5e-8 * I_64 (Carbon Repro 1) and ultra-tiny 1e-200 * I_16
    {
      std::vector<double> W_tiny(64 * 64, 0.0);
      for (size_t i = 0; i < 64; ++i) W_tiny[i * 64 + i] = 5.0e-8;
      const auto svd = verify_certified_residual(W_tiny, 64, 64, 4,
                                                 "5e-8 * I_64 satisfies ||W - F G||_2 <= cert_bound");
      TEST_CHECK_NEAR(svd.sigma_1, 5.0e-8, 1.0e-18, "5e-8 * I_64 preserves sigma_1 == 5e-8");
      TEST_CHECK_NEAR(svd.sigma_r_plus_1, 5.0e-8, 1.0e-18, "5e-8 * I_64 preserves sigma_{r+1} == 5e-8");
    }
    {
      std::vector<double> W_ultra(16 * 16, 0.0);
      for (size_t i = 0; i < 16; ++i) W_ultra[i * 16 + i] = 1.0e-200;
      const auto svd = verify_certified_residual(W_ultra, 16, 16, 4,
                                                 "1e-200 * I_16 avoids Gram underflow and certifies residual");
      TEST_CHECK_TRUE(std::fabs(svd.sigma_1 - 1.0e-200) <= 1.0e-212, "1e-200 * I_16 preserves sigma_1");
    }

    // 6b. High-dynamic-range rotated square (64x64) and wide (24x64) matrices (Carbon Repro 2 + mixed tail)
    auto make_orth = [&](size_t n) {
      std::vector<double> A(n * n, 0.0);
      for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) A[i * n + j] = nd(rng);
      }
      // Modified Gram-Schmidt columns
      for (size_t j = 0; j < n; ++j) {
        for (size_t p = 0; p < j; ++p) {
          double d = 0.0;
          for (size_t i = 0; i < n; ++i) d += A[i * n + j] * A[i * n + p];
          for (size_t i = 0; i < n; ++i) A[i * n + j] -= d * A[i * n + p];
        }
        double nrm = 0.0;
        for (size_t i = 0; i < n; ++i) nrm += A[i * n + j] * A[i * n + j];
        nrm = std::sqrt(nrm);
        for (size_t i = 0; i < n; ++i) A[i * n + j] /= nrm;
      }
      return A;
    };

    const auto U64 = make_orth(64);
    const auto V64 = make_orth(64);
    const auto U24 = make_orth(24);
    {
      // Square 64x64: U * diag(100, 1e-5, ..., 1e-5) * V^T, rank=4
      std::vector<double> W_hdr(64 * 64, 0.0);
      for (size_t i = 0; i < 64; ++i) {
        for (size_t c = 0; c < 64; ++c) {
          double acc = 0.0;
          for (size_t m = 0; m < 64; ++m) {
            const double sm = (m == 0) ? 100.0 : 1.0e-5;
            acc += U64[i * 64 + m] * sm * V64[c * 64 + m];
          }
          W_hdr[i * 64 + c] = acc;
        }
      }
      const auto svd = verify_certified_residual(W_hdr, 64, 64, 4,
                                                 "64x64 HDR diag(100, 1e-5...) satisfies ||W - FG||_2 <= bound");
      TEST_CHECK_TRUE(svd.sigma_r_plus_1 >= 1.0e-5 * 0.999, "64x64 HDR reports non-zero sigma_{r+1} >= 1e-5");
    }
    {
      // Rotated mixed-tail 64x64: U * diag(100, 10, 3e-6, 1e-6, 5e-7...) * V^T, rank=2
      std::vector<double> W_mix(64 * 64, 0.0);
      for (size_t i = 0; i < 64; ++i) {
        for (size_t c = 0; c < 64; ++c) {
          double acc = 0.0;
          for (size_t m = 0; m < 64; ++m) {
            const double sm = (m == 0) ? 100.0 : (m == 1 ? 10.0 : (m == 2 ? 3.0e-6 : (m == 3 ? 1.0e-6 : 5.0e-7)));
            acc += U64[i * 64 + m] * sm * V64[c * 64 + m];
          }
          W_mix[i * 64 + c] = acc;
        }
      }
      const auto svd = verify_certified_residual(W_mix, 64, 64, 2,
                                                 "64x64 rotated mixed-tail satisfies ||W - FG||_2 <= bound");
      TEST_CHECK_TRUE(svd.sigma_r_plus_1 >= 3.0e-6 * 0.999, "64x64 rotated mixed-tail captures exact 3e-6 tail");
    }
    {
      // Wide 24x64: U24 * diag(100, 1e-5, ..., 1e-5) * V64[:, :24]^T, rank=4
      std::vector<double> W_wide(24 * 64, 0.0);
      for (size_t i = 0; i < 24; ++i) {
        for (size_t c = 0; c < 64; ++c) {
          double acc = 0.0;
          for (size_t m = 0; m < 24; ++m) {
            const double sm = (m == 0) ? 100.0 : (m == 1 ? 3.0e-6 : 1.0e-6);
            acc += U24[i * 24 + m] * sm * V64[c * 64 + m];
          }
          W_wide[i * 64 + c] = acc;
        }
      }
      const auto svd = verify_certified_residual(W_wide, 24, 64, 4,
                                                 "24x64 wide HDR satisfies ||W - FG||_2 <= bound");
      TEST_CHECK_TRUE(svd.sigma_r_plus_1 >= 3.0e-6 * 0.999, "24x64 wide HDR captures exact 3e-6 residual");
    }
  }

  // 7. apply_affine rejects NaN/Inf in R, z, and x (matching compose_affine)
  {
    AffineMap af{};
    af.out_dim = 2;
    af.in_dim = 2;
    af.R = {1.0, 0.0, 0.0, 1.0};
    af.z = {0.0, 0.0};
    std::vector<double> x = {1.0, 2.0};
    af.R[1] = qnan;
    expect_throws_invalid_arg([&]() { (void)apply_affine(af, x); }, "apply_affine rejects NaN in R");
    af.R[1] = 0.0;
    af.z[0] = pinf;
    expect_throws_invalid_arg([&]() { (void)apply_affine(af, x); }, "apply_affine rejects Inf in z");
    af.z[0] = 0.0;
    x[1] = qnan;
    expect_throws_invalid_arg([&]() { (void)apply_affine(af, x); }, "apply_affine rejects NaN in x");
  }
}

int main() {
  try {
    test_hadamard_orthogonality_and_fp16();
    test_hadamard_w3_w4_quantization();
    test_balanced_low_rank_svd_and_bound();
    test_dead_head_pruning_and_ridge_repair();
    test_affine_composition();
    test_p1_4_numerical_safety_regressions();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[FAIL] uncaught exception: %s\n", e.what());
    return 1;
  }

  if (g_failures != 0) {
    std::fprintf(stderr, "[FAIL] test_head_prune_ridge: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
  }
  std::printf("[PASS] test_head_prune_ridge: %d/%d checks passed\n", g_checks, g_checks);
  return 0;
}
