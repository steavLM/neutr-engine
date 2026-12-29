// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_nvfp4_precision.cpp — Host C++20 unit & mathematical-invariant tests for
// engines/common/neutr_nvfp4_precision.hpp (pure-inference NVFP4 recovery).
// =============================================================================
// Compile:
//   g++ -O2 -std=c++20 -Wall -Wextra -Wpedantic -Werror -Iengines/common \
//       tests/common/test_nvfp4_precision.cpp -o /tmp/test_nvfp4_precision -lm

#include "neutr_nvfp4_precision.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace neutr::nvfp4;

static int g_failures = 0;

#define TEST_CHECK_TRUE(cond, msg)                                                      \
  do {                                                                                  \
    if (!(cond)) {                                                                      \
      std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, msg, #cond);  \
      ++g_failures;                                                                     \
    }                                                                                   \
  } while (0)

#define TEST_CHECK_NEAR(a, b, tol, msg)                                                 \
  do {                                                                                  \
    const double _va = static_cast<double>(a);                                          \
    const double _vb = static_cast<double>(b);                                          \
    if (std::fabs(_va - _vb) > (tol)) {                                                 \
      std::fprintf(stderr, "[FAIL] %s:%d: %s (got %.8g, expected %.8g, tol %.3g)\n",    \
                   __FILE__, __LINE__, msg, _va, _vb, static_cast<double>(tol));        \
      ++g_failures;                                                                     \
    }                                                                                   \
  } while (0)

// ---------------------------------------------------------------------------
// 1. Exact UE4M3, BF16, E2M1, E0M3, and FourOverSix Codec Tests
// ---------------------------------------------------------------------------
static void test_exact_codecs() {
  TEST_CHECK_NEAR(ue4m3_to_float(0), 0.0f, 1e-12, "UE4M3 zero");
  TEST_CHECK_NEAR(ue4m3_to_float(1), 1.0f / 512.0f, 1e-12, "UE4M3 min subnormal 2^-9");
  TEST_CHECK_NEAR(ue4m3_to_float(7), 7.0f / 512.0f, 1e-12, "UE4M3 max subnormal 7*2^-9");
  TEST_CHECK_NEAR(ue4m3_to_float(8), 1.0f / 64.0f, 1e-12, "UE4M3 min normal 2^-6");
  TEST_CHECK_NEAR(ue4m3_to_float(56), 1.0f, 1e-12, "UE4M3 1.0 (e=7, m=0 -> 56)");
  TEST_CHECK_NEAR(ue4m3_to_float(126), 448.0f, 1e-12, "UE4M3 max finite 448");

  for (uint8_t c = 0; c < 127; ++c) {
    const float v = ue4m3_to_float(c);
    const uint8_t rt = float_to_ue4m3(v, false);
    TEST_CHECK_TRUE(rt == c, "UE4M3 exact round-trip");
    const uint8_t tagged = ue4m3_set_format_tag(c, FP4Format::E0M3);
    TEST_CHECK_TRUE(ue4m3_format_tag(tagged) == FP4Format::E0M3, "UE4M3 bit-7 E0M3 tag");
    TEST_CHECK_NEAR(ue4m3_to_float(tagged), v, 1e-12, "UE4M3 decode ignores bit-7 tag");
  }
  TEST_CHECK_TRUE(float_to_ue4m3(1000.0f) == 126u, "UE4M3 saturates at 448");
  TEST_CHECK_TRUE(float_to_ue4m3(1e-8f, true) == 1u, "UE4M3 clamps to min subnormal 2^-9");

  const std::array<float, 8> e2m1_expected = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  for (uint8_t i = 0; i < 8; ++i) {
    TEST_CHECK_NEAR(e2m1_to_float(i), e2m1_expected[i], 1e-12, "E2M1 pos");
    TEST_CHECK_NEAR(e2m1_to_float(static_cast<uint8_t>(i | 8u)), -e2m1_expected[i], 1e-12, "E2M1 neg");
    TEST_CHECK_NEAR(e2m1_to_float(float_to_e2m1(e2m1_expected[i])), e2m1_expected[i], 1e-12, "E2M1 rt pos");
    if (i > 0) {
      TEST_CHECK_NEAR(e2m1_to_float(float_to_e2m1(-e2m1_expected[i])), -e2m1_expected[i], 1e-12, "E2M1 rt neg");
    }
  }
  TEST_CHECK_NEAR(e2m1_to_float(float_to_e2m1(0.25f)), 0.0f, 1e-12, "E2M1 tie 0.25->0");
  TEST_CHECK_NEAR(e2m1_to_float(float_to_e2m1(0.75f)), 1.0f, 1e-12, "E2M1 tie 0.75->1");
  TEST_CHECK_NEAR(e2m1_to_float(float_to_e2m1(1.25f)), 1.0f, 1e-12, "E2M1 tie 1.25->1");
  TEST_CHECK_NEAR(e2m1_to_float(float_to_e2m1(1.75f)), 2.0f, 1e-12, "E2M1 tie 1.75->2");
  TEST_CHECK_NEAR(e2m1_to_float(float_to_e2m1(2.50f)), 2.0f, 1e-12, "E2M1 tie 2.5->2");
  TEST_CHECK_NEAR(e2m1_to_float(float_to_e2m1(3.50f)), 4.0f, 1e-12, "E2M1 tie 3.5->4");
  TEST_CHECK_NEAR(e2m1_to_float(float_to_e2m1(5.00f)), 4.0f, 1e-12, "E2M1 tie 5.0->4");
  TEST_CHECK_NEAR(e2m1_to_float(float_to_e2m1(9.00f)), 6.0f, 1e-12, "E2M1 saturate->6");

  for (uint8_t i = 0; i < 8; ++i) {
    TEST_CHECK_NEAR(e0m3_to_float(i), static_cast<float>(i), 1e-12, "E0M3 pos");
    TEST_CHECK_NEAR(e0m3_to_float(static_cast<uint8_t>(i | 8u)), -static_cast<float>(i), 1e-12, "E0M3 neg");
    TEST_CHECK_NEAR(e0m3_to_float(float_to_e0m3(static_cast<float>(i))), static_cast<float>(i), 1e-12, "E0M3 rt");
  }
  TEST_CHECK_NEAR(e0m3_to_float(float_to_e0m3(0.5f)), 0.0f, 1e-12, "E0M3 tie 0.5->0");
  TEST_CHECK_NEAR(e0m3_to_float(float_to_e0m3(1.5f)), 2.0f, 1e-12, "E0M3 tie 1.5->2");
  TEST_CHECK_NEAR(e0m3_to_float(float_to_e0m3(2.5f)), 2.0f, 1e-12, "E0M3 tie 2.5->2");
  TEST_CHECK_NEAR(e0m3_to_float(float_to_e0m3(6.5f)), 6.0f, 1e-12, "E0M3 tie 6.5->6");
  TEST_CHECK_NEAR(e0m3_to_float(float_to_e0m3(-9.0f)), -7.0f, 1e-12, "E0M3 saturate->-7");

  std::vector<float> blk16 = {
      5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f,
      5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 5.0f, 6.0f};
  const auto q_std = quantize_nvfp4(blk16.data(), 1, 16, NVFP4QuantMode::StandardE2M1, false, 1.0f);
  const auto q_46  = quantize_nvfp4(blk16.data(), 1, 16, NVFP4QuantMode::FourOverSix, false, 1.0f);
  const auto q_e0  = quantize_nvfp4(blk16.data(), 1, 16, NVFP4QuantMode::UniformE0M3, false, 1.0f);
  const auto m_std = compute_precision_metrics(blk16.data(), dequantize_nvfp4(q_std).data(), 16);
  const auto m_46  = compute_precision_metrics(blk16.data(), dequantize_nvfp4(q_46).data(), 16);
  const auto m_e0  = compute_precision_metrics(blk16.data(), dequantize_nvfp4(q_e0).data(), 16);
  TEST_CHECK_TRUE(m_46.mse < m_std.mse, "FourOverSix strictly lowers MSE vs Standard E2M1 on 5-heavy block");
  TEST_CHECK_TRUE(m_e0.mse < m_std.mse, "E0M3 strictly lowers MSE vs Standard E2M1 on 5-heavy block");

  // NaN sanitization guard in float_to_e2m1 / float_to_e0m3 / quantize_nvfp4
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  TEST_CHECK_TRUE(float_to_e2m1(qnan) == 0u, "float_to_e2m1(NaN) == 0");
  TEST_CHECK_TRUE(float_to_e2m1(-qnan) == 0u, "float_to_e2m1(-NaN) == 0");
  TEST_CHECK_TRUE(float_to_e0m3(qnan) == 0u, "float_to_e0m3(NaN) == 0");
  TEST_CHECK_TRUE(float_to_e0m3(-qnan) == 0u, "float_to_e0m3(-NaN) == 0");
  {
    std::vector<float> nan_blk(16, 1.0f);
    nan_blk[3] = qnan;
    nan_blk[11] = -qnan;
    for (auto mode : {NVFP4QuantMode::StandardE2M1, NVFP4QuantMode::FourOverSix, NVFP4QuantMode::UniformE0M3}) {
      const auto qn = quantize_nvfp4(nan_blk.data(), 1, 16, mode);
      const auto dn = dequantize_nvfp4(qn);
      TEST_CHECK_TRUE(std::isfinite(qn.global_scale) && qn.global_scale > 0.0f, "tensor scale ignores NaN");
      TEST_CHECK_NEAR(dn[3], 0.0f, 1e-12, "NaN element quantizes to 0");
      TEST_CHECK_NEAR(dn[11], 0.0f, 1e-12, "-NaN element quantizes to 0");
      TEST_CHECK_NEAR(dn[0], 1.0f, 0.25f, "finite neighbors remain intact");
    }
  }

  std::printf("[PASS] test_exact_codecs (MSE std=%.4f, 4/6=%.4f, E0M3=%.4f)\n",
              m_std.mse, m_46.mse, m_e0.mse);
}

// ---------------------------------------------------------------------------
// 2. SpliceGEMM (arXiv:2611.04887): Sparse BF16 Hot-Channel Compensation
// ---------------------------------------------------------------------------
static void test_splice_gemm() {
  // Neighbor-effect protection example: (48, 1, ..., 1)
  std::vector<float> neighbor_x(16, 1.0f);
  neighbor_x[0] = 48.0f;
  const auto q_unprot = quantize_nvfp4(neighbor_x.data(), 1, 16, NVFP4QuantMode::StandardE2M1, false, 1.0f);
  const auto deq_unprot = dequantize_nvfp4(q_unprot);
  TEST_CHECK_NEAR(deq_unprot[1], 0.0f, 1e-6, "Unprotected outlier (48,1,...,1) crushes neighbors to 0");

  std::vector<float> id_w(16 * 16, 0.0f);
  for (size_t i = 0; i < 16; ++i) id_w[i * 16 + i] = 1.0f;
  const auto splice_neighbor = splice_gemm(neighbor_x.data(), id_w.data(), 1, 16, 16, {0u});
  TEST_CHECK_NEAR(splice_neighbor.Y[0], 48.0f, 0.25f, "Protected outlier exact within 1 BF16 ULP");
  TEST_CHECK_NEAR(splice_neighbor.Y[1], 1.0f, 1e-3, "Neighbor 1.0 recovered after masking channel 0");

  std::mt19937 rng(2026);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  const size_t M = 24, N = 64, K = 256, S = 16;
  std::vector<float> X(M * K), W(N * K);
  for (size_t m = 0; m < M; ++m) {
    for (size_t k = 0; k < K; ++k) {
      const float scale = (k % 16 == 3) ? 18.0f : 1.0f;
      X[m * K + k] = norm(rng) * scale;
    }
  }
  for (auto& v : W) v = norm(rng) * 0.25f;

  const auto sel = select_sparse_bf16_channels(X.data(), M, K, S);
  TEST_CHECK_NEAR(sel.constant_C, 3.6802692178, 1e-6, "Exact constant C = (1105/576)^2");
  TEST_CHECK_TRUE(sel.corollary1_mean_gap_holds, "Corollary 1 mean-gap holds on centered outlier channels");
  TEST_CHECK_TRUE(sel.hot_channels.size() == S, "Selected exact channel budget");
  for (uint32_t j : sel.hot_channels) {
    TEST_CHECK_TRUE((j % 16) == 3u, "Top-variance selector finds all 16 outlier channels");
  }

  const auto Y_ref = gemm_fp32_nt(X.data(), W.data(), M, N, K);
  const auto Y_plain = nvfp4_gemm_nt(
      quantize_nvfp4(X.data(), M, K, NVFP4QuantMode::StandardE2M1),
      quantize_nvfp4(W.data(), N, K, NVFP4QuantMode::StandardE2M1));
  const auto Y_splice = splice_gemm(X.data(), W.data(), M, N, K, sel.hot_channels);
  TEST_CHECK_TRUE(Y_splice.used_decode_path, "M=24 <= 32 dispatches low-latency decode path");

  const auto m_plain = compute_precision_metrics(Y_ref.data(), Y_plain.data(), M * N);
  const auto m_splice = compute_precision_metrics(Y_ref.data(), Y_splice.Y.data(), M * N);
  TEST_CHECK_TRUE(m_splice.nmse < m_plain.nmse * 0.15, "SpliceGEMM cuts NMSE by >85% on outlier activations");
  TEST_CHECK_TRUE(m_splice.snr_db > m_plain.snr_db + 8.0, "SpliceGEMM boosts SNR by >8 dB");

  // Tiny/zero bulk alpha, duplicate & OOB hot_channels, and decoupled W_hot regression
  {
    const size_t Mt = 4, Nt = 8, Kt = 32;
    std::vector<float> Xt(Mt * Kt, 1e-18f);
    std::vector<float> Wt(Nt * Kt, 1e-18f);
    for (size_t m = 0; m < Mt; ++m) {
      Xt[m * Kt + 2] = 3.5f + static_cast<float>(m);
      Xt[m * Kt + 9] = -2.0f;
    }
    for (size_t n = 0; n < Nt; ++n) {
      Wt[n * Kt + 2] = (n % 2 == 0) ? 0.0f : 1.5f;
      Wt[n * Kt + 9] = (n % 3 == 0) ? 0.0f : -0.75f;
    }
    const auto out_tiny = splice_gemm(Xt.data(), Wt.data(), Mt, Nt, Kt, {2u, 9u});
    for (size_t m = 0; m < Mt; ++m) {
      for (size_t n = 0; n < Nt; ++n) {
        const float y = out_tiny.Y[m * Nt + n];
        TEST_CHECK_TRUE(std::isfinite(y), "tiny bulk alpha produces zero NaN/Inf");
        const float expected =
            round_bf16(Xt[m * Kt + 2]) * round_bf16(Wt[n * Kt + 2]) +
            round_bf16(Xt[m * Kt + 9]) * round_bf16(Wt[n * Kt + 9]);
        TEST_CHECK_NEAR(y, expected, 1e-4, "tiny bulk alpha matches decoupled X_hot @ W_hot^T");
      }
    }

    const auto out_dirty = splice_gemm(Xt.data(), Wt.data(), Mt, Nt, Kt, {9u, 2u, 2u, 9999u, 32u, 9u});
    for (size_t i = 0; i < Mt * Nt; ++i) {
      TEST_CHECK_NEAR(out_dirty.Y[i], out_tiny.Y[i], 1e-12, "duplicate/OOB hot_channels deduplicated identically");
    }

    std::vector<float> Xt35(Mt * Kt, 1e-14f), Wt35(Nt * Kt, 1e-14f);
    for (size_t m = 0; m < Mt; ++m) Xt35[m * Kt + 2] = 4.0f;
    for (size_t n = 0; n < Nt; ++n) Wt35[n * Kt + 2] = (n == 0) ? 0.0f : 2.0f;
    const auto out_35 = splice_gemm(Xt35.data(), Wt35.data(), Mt, Nt, Kt, {2u});
    for (float y : out_35.Y) TEST_CHECK_TRUE(std::isfinite(y), "alpha_bulk~1e-35 produces finite Y");
    TEST_CHECK_NEAR(out_35.Y[0], 0.0f, 1e-12, "zero W_hot with tiny alpha_bulk == 0");
    TEST_CHECK_NEAR(out_35.Y[1], 8.0f, 1e-4, "non-zero W_hot with tiny alpha_bulk exact");
  }

  std::printf("[PASS] test_splice_gemm (NMSE %.5f->%.5f, SNR %.2f->%.2f dB)\n",
              m_plain.nmse, m_splice.nmse, m_plain.snr_db, m_splice.snr_db);
}

// ---------------------------------------------------------------------------
// 3. ResServe (arXiv:2611.08713): M-Ext Decode + Selective K-Ext + ResAttn
// ---------------------------------------------------------------------------
static void test_resserve() {
  std::mt19937 rng(8713);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  const size_t M_dec = 16, M_pre = 96, N = 64, K = 256;

  std::vector<float> X_dec(M_dec * K), X_pre(M_pre * K), W(N * K);
  for (size_t m = 0; m < M_dec; ++m) {
    for (size_t k = 0; k < K; ++k) {
      const float s = (k % 8 == 0) ? 4.0f : 1.0f;
      X_dec[m * K + k] = norm(rng) * s;
    }
  }
  for (size_t m = 0; m < M_pre; ++m) {
    for (size_t k = 0; k < K; ++k) {
      const float s = (k % 8 == 0) ? 4.0f : 1.0f;
      X_pre[m * K + k] = norm(rng) * s;
    }
  }
  for (auto& v : W) v = norm(rng) * 0.25f;

  const auto Y_dec_ref = gemm_fp32_nt(X_dec.data(), W.data(), M_dec, N, K);
  const auto Y_dec_plain = nvfp4_gemm_nt(
      quantize_nvfp4(X_dec.data(), M_dec, K), quantize_nvfp4(W.data(), N, K));
  ResServeConfig rcfg;
  rcfg.m_ext_max_rows = 64;
  const auto Y_dec_mext = resserve_linear_forward(X_dec.data(), W.data(), M_dec, N, K, rcfg);
  TEST_CHECK_TRUE(Y_dec_mext.used_m_ext, "M=16 <= 64 dispatches M-Ext decode path");

  const auto m_plain = compute_precision_metrics(Y_dec_ref.data(), Y_dec_plain.data(), M_dec * N);
  const auto m_mext  = compute_precision_metrics(Y_dec_ref.data(), Y_dec_mext.Y.data(), M_dec * N);
  TEST_CHECK_TRUE(m_mext.nmse < m_plain.nmse * 0.75, "ResServe M-Ext reduces NMSE by >25% vs plain NVFP4");

  const auto Y_pre_ref = gemm_fp32_nt(X_pre.data(), W.data(), M_pre, N, K);
  double prev_nmse = 1e9;
  for (float rho : {0.0f, 0.125f, 0.25f, 0.5f, 1.0f}) {
    rcfg.prefill_rho = rho;
    const auto plan = calibrate_resserve_prefill_plan(X_pre.data(), M_pre, K, rho);
    TEST_CHECK_TRUE(plan.K_selected == static_cast<size_t>(std::llround(K * rho)), "Exact K_selected = K*rho");
    const auto out_pre = resserve_linear_forward(X_pre.data(), W.data(), M_pre, N, K, rcfg, &plan);
    TEST_CHECK_TRUE(!out_pre.used_m_ext, "M=96 > 64 dispatches selective K-Ext prefill");
    TEST_CHECK_TRUE(out_pre.k_eff == K + plan.K_selected, "Exact K_eff = K*(1+rho)");
    const auto mp = compute_precision_metrics(Y_pre_ref.data(), out_pre.Y.data(), M_pre * N);
    TEST_CHECK_TRUE(mp.nmse <= prev_nmse + 1e-6, "Selective prefill NMSE decreases monotonically with rho");
    prev_nmse = mp.nmse;
  }

  // ResAttn decode attention
  const size_t H_q = 8, L_kv = 64, D = 64;
  std::vector<float> Q(H_q * D), K_mat(L_kv * D), V_mat(L_kv * D);
  for (auto& v : Q) v = norm(rng) * 1.5f;
  for (auto& v : K_mat) v = norm(rng);
  for (auto& v : V_mat) v = norm(rng);
  const auto K_q = quantize_nvfp4(K_mat.data(), L_kv, D);
  const auto V_q = quantize_nvfp4(V_mat.data(), L_kv, D);
  const auto K_deq = dequantize_nvfp4(K_q);
  const auto V_deq = dequantize_nvfp4(V_q);
  std::vector<float> O_ref(H_q * D, 0.0f);
  const float inv_sd = 1.0f / std::sqrt(static_cast<float>(D));
  for (size_t h = 0; h < H_q; ++h) {
    std::vector<float> sc(L_kv, 0.0f);
    float mx = -1e30f;
    for (size_t l = 0; l < L_kv; ++l) {
      float dot = 0.0f;
      for (size_t d = 0; d < D; ++d) dot += Q[h * D + d] * K_deq[l * D + d];
      sc[l] = dot * inv_sd;
      if (sc[l] > mx) mx = sc[l];
    }
    float sm = 0.0f;
    for (auto& s : sc) { s = std::exp(s - mx); sm += s; }
    for (size_t l = 0; l < L_kv; ++l) {
      const float p = sc[l] / sm;
      for (size_t d = 0; d < D; ++d) O_ref[h * D + d] += p * V_deq[l * D + d];
    }
  }
  const auto O_no_res = resserve_resattn_decode(Q.data(), K_q, V_q, H_q, L_kv, D, false);
  const auto O_resattn = resserve_resattn_decode(Q.data(), K_q, V_q, H_q, L_kv, D, true);
  const auto ma_base = compute_precision_metrics(O_ref.data(), O_no_res.data(), H_q * D);
  const auto ma_res  = compute_precision_metrics(O_ref.data(), O_resattn.data(), H_q * D);
  TEST_CHECK_TRUE(ma_res.nmse < ma_base.nmse * 0.25, "ResAttn cuts decode attention NMSE by >75%");

  // Validate k_per_g in {0,1,2,4,8} and shared W_base.global_scale in K-Ext
  {
    for (float bad_rho : {-0.1f, 0.375f, 0.625f, 0.75f, 0.875f, 1.25f, std::numeric_limits<float>::quiet_NaN()}) {
      bool threw = false;
      try {
        (void)calibrate_resserve_prefill_plan(X_pre.data(), M_pre, K, bad_rho);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      TEST_CHECK_TRUE(threw, "calibrate_resserve_prefill_plan rejects invalid rho");
    }
    const size_t Mp = 8, Np = 4, Kp = 16;
    std::vector<float> Xp(Mp * Kp, 0.5f), Wp(Np * Kp, 0.1f);
    for (size_t m = 0; m < Mp; ++m) { Xp[m * Kp + 0] = 3.0f; Xp[m * Kp + 8] = 3.0f; }
    Wp[0 * Kp + 1] = 5000.0f;
    ResServeConfig scfg;
    scfg.m_ext_max_rows = 2;
    scfg.prefill_rho = 0.125f;
    const auto plan_s = calibrate_resserve_prefill_plan(Xp.data(), Mp, Kp, 0.125f);
    const auto out_s  = resserve_linear_forward(Xp.data(), Wp.data(), Mp, Np, Kp, scfg, &plan_s);
    const NVFP4Tensor Wb_ref = quantize_nvfp4(Wp.data(), Np, Kp, NVFP4QuantMode::StandardE2M1, false);
    const auto xr_ref = resserve_quantize_base_and_residue(Xp.data(), Mp, Kp, &plan_s, scfg.share_base_tensor_scale);
    std::vector<float> Wsel_fp(Np * plan_s.K_selected, 0.0f);
    for (size_t n = 0; n < Np; ++n) {
      for (size_t i = 0; i < plan_s.K_selected; ++i) {
        Wsel_fp[n * plan_s.K_selected + i] = Wp[n * Kp + plan_s.selected_cols[i]];
      }
    }
    const NVFP4Tensor Wsel_shared =
        quantize_nvfp4(Wsel_fp.data(), Np, plan_s.K_selected, NVFP4QuantMode::StandardE2M1, false, Wb_ref.global_scale);
    const auto yb_ref = nvfp4_gemm_nt(xr_ref.base, Wb_ref);
    const auto yr_ref = nvfp4_gemm_nt(xr_ref.residue, Wsel_shared);
    for (size_t i = 0; i < Mp * Np; ++i) {
      TEST_CHECK_NEAR(out_s.Y[i], yb_ref[i] + yr_ref[i], 1e-6, "K-Ext W_sel_q shares W_base.global_scale");
    }
  }

  std::printf("[PASS] test_resserve (M-Ext NMSE %.5f->%.5f; ResAttn NMSE %.5f->%.5f)\n",
              m_plain.nmse, m_mext.nmse, ma_base.nmse, ma_res.nmse);
}

// ---------------------------------------------------------------------------
// 4. FlipQuant (arXiv:2611.18769): Bucketed KL Gradient + Algorithm 1 + Readback
// ---------------------------------------------------------------------------
static void test_flipquant() {
  std::mt19937 rng(18769);
  std::normal_distribution<float> norm(0.0f, 1.0f);

  // Finite-difference check of bucketed KL gradient
  {
    const size_t M = 3, V = 16, K_top = 6;
    std::vector<float> zt(M * V), zs(M * V);
    for (size_t i = 0; i < M * V; ++i) {
      zt[i] = norm(rng) * 1.5f;
      zs[i] = zt[i] + 0.3f * norm(rng);
    }
    const auto kl0 = compute_bucketed_kl_and_grad(zt.data(), zs.data(), M, V, K_top);
    const float eps = 1e-3f;
    double max_grad_err = 0.0;
    for (size_t i = 0; i < M * V; ++i) {
      std::vector<float> zp = zs, zm = zs;
      zp[i] += eps;
      zm[i] -= eps;
      const double lp = compute_bucketed_kl_and_grad(zt.data(), zp.data(), M, V, K_top).mean_kl;
      const double lm = compute_bucketed_kl_and_grad(zt.data(), zm.data(), M, V, K_top).mean_kl;
      const double num_g = (lp - lm) / (2.0 * eps);
      const double err = std::fabs(num_g - static_cast<double>(kl0.d_student_logits[i]));
      if (err > max_grad_err) max_grad_err = err;
    }
    TEST_CHECK_TRUE(max_grad_err < 1e-4, "Bucketed KL analytical gradient matches finite differences");
  }

  // Finite-difference check of FlipQuant tile gradient g_u = dL / dm_u
  {
    const size_t Mt = 4, Nt = 32, Kt = 64;
    std::vector<float> Xt(Mt * Kt), W0t(Nt * Kt), W1t(Nt * Kt), Dt(Nt * Kt), Zt(Mt * Nt);
    for (auto& v : Xt) v = norm(rng) * 0.25f;
    for (size_t i = 0; i < Nt * Kt; ++i) {
      W0t[i] = norm(rng) * 0.2f;
      W1t[i] = W0t[i] + norm(rng) * 0.05f;
      Dt[i] = W1t[i] - W0t[i];
    }
    Zt = gemm_fp32_nt(Xt.data(), W0t.data(), Mt, Nt, Kt);
    for (auto& v : Zt) v += norm(rng) * 0.2f;
    const auto Y0t = gemm_fp32_nt(Xt.data(), W0t.data(), Mt, Nt, Kt);
    const auto kl_t = compute_bucketed_kl_and_grad(Zt.data(), Y0t.data(), Mt, Nt, 8);
    const auto g_u = compute_flipquant_tile_gradients(kl_t.d_student_logits.data(), Xt.data(), Dt.data(),
                                                      Mt, Nt, Kt, 16, 64);
    const float eps = 1e-3f;
    for (size_t rt = 0; rt < 2; ++rt) {
      std::vector<float> Wp = W0t, Wm = W0t;
      for (size_t n = rt * 16; n < (rt + 1) * 16; ++n) {
        for (size_t k = 0; k < Kt; ++k) {
          Wp[n * Kt + k] += eps * Dt[n * Kt + k];
          Wm[n * Kt + k] -= eps * Dt[n * Kt + k];
        }
      }
      const double lp = compute_bucketed_kl_and_grad(
          Zt.data(), gemm_fp32_nt(Xt.data(), Wp.data(), Mt, Nt, Kt).data(), Mt, Nt, 8).mean_kl;
      const double lm = compute_bucketed_kl_and_grad(
          Zt.data(), gemm_fp32_nt(Xt.data(), Wm.data(), Mt, Nt, Kt).data(), Mt, Nt, 8).mean_kl;
      TEST_CHECK_NEAR(g_u[rt], (lp - lm) / (2.0 * eps), 1e-4, "FlipQuant tile gradient matches finite diff");
    }
  }

  // End-to-end FlipQuant Algorithm 1 on mixed uniform/spiky weight matrix
  const size_t M = 256, N = 128, K = 128;
  std::vector<float> X(M * K), W(N * K);
  for (auto& v : X) v = norm(rng);
  std::uniform_real_distribution<float> unif(-1.0f, 1.0f);
  const float inv_sqrt_k = 1.0f / std::sqrt(static_cast<float>(K));
  for (size_t n = 0; n < N; ++n) {
    const size_t rt = n / 16;
    for (size_t k = 0; k < K; ++k) {
      const size_t kt = k / 64;
      if ((rt + kt) % 2 == 0) {
        W[n * K + k] = unif(rng) * 1.6f * inv_sqrt_k;
      } else {
        const float u = norm(rng) * inv_sqrt_k;
        W[n * K + k] = (k % 16 == 0) ? (u * 4.0f) : (u * 0.25f);
      }
    }
  }

  FlipQuantConfig fcfg;
  fcfg.tile_r = 16;
  fcfg.tile_k = 64;
  fcfg.top_k_buckets = 32;
  fcfg.epochs = 25;
  fcfg.batch_size = 64;
  fcfg.lr = 0.02f;
  const auto fq = optimize_flipquant_map(W.data(), X.data(), M, N, K, fcfg, true);

  TEST_CHECK_TRUE(fq.flipped_fraction > 0.0 && fq.flipped_fraction < 1.0,
                  "FlipQuant learns non-trivial mixed E2M1/E0M3 tile map");
  TEST_CHECK_TRUE(fq.final_loss < fq.initial_loss,
                  "FlipQuant strictly lowers bucketed KL loss vs all-E2M1 FourOverSix");

  const size_t rb_err = flipquant_verify_identity_readback(fq.packed_weight, fq.flip_map, 16, 64);
  TEST_CHECK_TRUE(rb_err == 0, "FlipQuant Appendix D.7 identity read-back has 0 mismatches");

  const auto fq_mse = optimize_flipquant_map(W.data(), X.data(), M, N, K, fcfg, false);
  TEST_CHECK_TRUE(fq_mse.final_loss < fq_mse.initial_loss,
                  "FlipQuant MSE-guided mode strictly lowers layer output MSE vs FourOverSix");

  // Short-run STE duty settle regression (60 total steps must not collapse winning E0M3 tile)
  {
    const size_t Ms = 64, Ns = 32, Ks = 64;
    std::vector<float> Xs(Ms * Ks), Ws(Ns * Ks);
    for (auto& v : Xs) v = norm(rng);
    const std::array<float, 8> e2m1_signed_vals = {-6.0f, -3.0f, -1.5f, -0.5f, 0.5f, 1.5f, 3.0f, 6.0f};
    for (size_t n = 0; n < Ns; ++n) {
      for (size_t k = 0; k < Ks; ++k) {
        if (n < 16) {
          Ws[n * Ks + k] = unif(rng) * 3.5f;
        } else {
          Ws[n * Ks + k] = e2m1_signed_vals[(n * 7 + k * 3) % e2m1_signed_vals.size()] * 0.5f;
        }
      }
    }
    FlipQuantConfig scfg;
    scfg.tile_r = 16;
    scfg.tile_k = 64;
    scfg.epochs = 60;
    scfg.batch_size = Ms;
    scfg.lr = 0.02f;
    scfg.theta_init = -1.0f;
    scfg.ste_duty_settle = true;
    const auto fq_short = optimize_flipquant_map(Ws.data(), Xs.data(), Ms, Ns, Ks, scfg, false);
    TEST_CHECK_TRUE(fq_short.theta[0] > 2.0f * scfg.lr, "winning tile climbs monotonically past 2*lr");
    TEST_CHECK_TRUE(fq_short.flip_map[0] == 1u, "short 60-step run preserves winning E0M3 tile");
    TEST_CHECK_TRUE(fq_short.flip_map[1] == 0u, "short 60-step run keeps E2M1-native tile in E2M1");
    TEST_CHECK_TRUE(fq_short.final_loss < fq_short.initial_loss, "short 60-step run strictly lowers MSE");

    scfg.ste_duty_settle = false;
    const auto fq_raw = optimize_flipquant_map(Ws.data(), Xs.data(), Ms, Ns, Ks, scfg, false);
    for (size_t u = 0; u < fq_raw.flip_map.size(); ++u) {
      TEST_CHECK_TRUE(fq_raw.flip_map[u] == (fq_raw.theta[u] > 0.0f ? 1u : 0u),
                      "ste_duty_settle=false matches exact Algorithm 1 1[theta_u > 0]");
    }
    TEST_CHECK_TRUE(fq_raw.flip_map[0] == 1u && fq_raw.flip_map[1] == 0u,
                    "pure Algorithm 1 selects exact map on 60-step run");
  }

  // Bucketed KL tail underflow (q_tail <= 1e-300) preserves sum_k g_k == 0 and exact tail gradient
  {
    const size_t M_sp = 1, V_sp = 12, K_sp = 4;
    std::vector<float> zt(V_sp, 0.0f), zs(V_sp, 0.0f);
    for (size_t j = 0; j < K_sp; ++j) zt[j] = 1.5f - 0.1f * static_cast<float>(j);
    for (size_t j = K_sp; j < V_sp; ++j) zt[j] = 0.2f * static_cast<float>(j - K_sp) * 0.1f;
    zs[0] = 1000.0f;
    zs[1] = 999.0f;
    zs[2] = 998.0f;
    zs[3] = 997.0f;
    for (size_t j = K_sp; j < V_sp; ++j) zs[j] = 0.3f * static_cast<float>(j - K_sp);

    const auto kl_sp = compute_bucketed_kl_and_grad(zt.data(), zs.data(), M_sp, V_sp, K_sp);
    TEST_CHECK_TRUE(std::isfinite(kl_sp.mean_kl) && kl_sp.mean_kl > 0.0, "KL finite under q_tail underflow");
    double g_sum = 0.0;
    for (size_t j = 0; j < V_sp; ++j) {
      TEST_CHECK_TRUE(std::isfinite(kl_sp.d_student_logits[j]), "grad finite under q_tail underflow");
      g_sum += static_cast<double>(kl_sp.d_student_logits[j]);
    }
    TEST_CHECK_NEAR(g_sum, 0.0, 1e-6, "sum_k g_k == 0 under q_tail <= 1e-300");
    const float eps = 1e-2f;
    for (size_t j = K_sp; j < V_sp; ++j) {
      TEST_CHECK_TRUE(kl_sp.d_student_logits[j] < 0.0f, "tail gradient restores collapsed tail logits");
      std::vector<float> zp = zs, zm = zs;
      zp[j] += eps;
      zm[j] -= eps;
      const double lp = compute_bucketed_kl_and_grad(zt.data(), zp.data(), M_sp, V_sp, K_sp).mean_kl;
      const double lm = compute_bucketed_kl_and_grad(zt.data(), zm.data(), M_sp, V_sp, K_sp).mean_kl;
      TEST_CHECK_NEAR(kl_sp.d_student_logits[j], (lp - lm) / (2.0 * eps), 1e-4,
                      "tail gradient matches finite diff under q_tail == 0");
    }
  }

  std::printf("[PASS] test_flipquant (Bucketed KL %.6f->%.6f, MSE %.6f->%.6f, flipped=%.1f%%, D.7 err=%zu)\n",
              fq.initial_loss, fq.final_loss, fq_mse.initial_loss, fq_mse.final_loss,
              fq.flipped_fraction * 100.0, rb_err);
}

int main() {
  test_exact_codecs();
  test_splice_gemm();
  test_resserve();
  test_flipquant();
  if (g_failures > 0) {
    std::fprintf(stderr, "FAILED: %d check(s) failed.\n", g_failures);
    return 1;
  }
  std::printf("ALL NVFP4 PRECISION TESTS PASSED (0 failures).\n");
  return 0;
}
