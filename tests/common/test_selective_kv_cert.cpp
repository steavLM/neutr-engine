// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_selective_kv_cert.cpp — Host C++20 Unit Tests for Certified Selective
//                              Global-KV Attention (neutr_selective_kv_cert.h)
// =============================================================================

#include "neutr_selective_kv_cert.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#define TEST_CHECK(cond)                                                          \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                               \
    }                                                                             \
  } while (0)

namespace {

using namespace neutr_selective_kv;

uint32_t xorshift32(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

float rand_uniform(uint32_t& s, float lo, float hi) {
  const float u = static_cast<float>(xorshift32(s) & 0xFFFFFFu) / static_cast<float>(0x1000000u);
  return lo + (hi - lo) * u;
}

void test_dual_port_firewall() {
  SelectiveKvParams cfg{};
  cfg.tier_magic       = kTierMagicOrbs;
  cfg.flags            = 0u;
  cfg.tier_commit_hash = 0x8086140000000001ULL;
  cfg.kl_budget        = 0.05f;
  cfg.block_size       = 64;
  cfg.top_p_blocks     = 16;
  cfg.eta_summary      = 1;

  // Strictly denied on :8085 Lossless (both hyperdrive 0 and 1, even if port spoofed)
  TEST_CHECK(authorize_selective_kv(0, kPortLossless8085, cfg) == kStatusErrSuperDenied);
  TEST_CHECK(authorize_selective_kv(1, kPortLossless8085, cfg) == kStatusErrSuperDenied);
  TEST_CHECK(authorize_selective_kv(1, kPortSuperluminal8086, cfg) == kStatusErrSuperDenied);
  TEST_CHECK(authorize_selective_kv(2, kPortLossless8085, cfg) == kStatusErrSuperDenied);

  // Authorized on :8086 Superluminal with valid ORBS magic and commit hash
  TEST_CHECK(authorize_selective_kv(2, kPortSuperluminal8086, cfg) == kStatusOk);
  TEST_CHECK(authorize_selective_kv(3, kPortSuperluminal8086, cfg) == kStatusOk);

  // Reject bad magic, zero commit hash, non-zero flags, invalid budgets/block sizes
  SelectiveKvParams bad = cfg;
  bad.tier_magic = 0xDEADBEEFu;
  TEST_CHECK(authorize_selective_kv(2, kPortSuperluminal8086, bad) == kStatusErrSuperDenied);

  bad = cfg;
  bad.tier_commit_hash = 0ULL;
  TEST_CHECK(authorize_selective_kv(2, kPortSuperluminal8086, bad) == kStatusErrSuperDenied);

  bad = cfg;
  bad.kl_budget = 0.0f;
  TEST_CHECK(authorize_selective_kv(2, kPortSuperluminal8086, bad) == kStatusErrInvalid);

  bad = cfg;
  bad.kl_budget = std::numeric_limits<float>::quiet_NaN();
  TEST_CHECK(authorize_selective_kv(2, kPortSuperluminal8086, bad) == kStatusErrInvalid);

  bad = cfg;
  bad.block_size = 32;
  TEST_CHECK(authorize_selective_kv(2, kPortSuperluminal8086, bad) == kStatusErrInvalid);
}

void test_quantize_zero_width_guard() {
  // Constant tensor (h == l) must never divide by zero or emit NaN/Inf.
  const float q0 = quantize_uniform_guarded(3.25f, 3.25f, 3.25f, 3);
  TEST_CHECK(std::isfinite(q0) && q0 == 3.25f);

  const float q1 = quantize_uniform_guarded(-1.0f, -2.0f, 5.0f, 3);
  TEST_CHECK(std::isfinite(q1) && std::fabs(q1 - (-1.0f)) <= 0.5f + 1e-6f);
}

void test_exact_kl_and_l2_bounds_randomized() {
  constexpr int32_t kDim    = 16;
  constexpr int32_t kNTotal = 192;
  constexpr int32_t kBlock  = 32;
  uint32_t seed = 0x1400C3E7u;

  for (int trial = 0; trial < 200; ++trial) {
    // Generate synthetic NoPE keys/values with cluster structure (plus mild noise).
    std::vector<std::vector<float>> keys(kNTotal, std::vector<float>(kDim));
    std::vector<std::vector<float>> vals(kNTotal, std::vector<float>(kDim));
    double v_max_norm = 0.0;

    const int32_t n_blocks = kNTotal / kBlock;
    for (int32_t b = 0; b < n_blocks; ++b) {
      std::vector<float> center(kDim);
      for (int32_t c = 0; c < kDim; ++c) center[c] = rand_uniform(seed, -0.6f, 0.6f);
      const float spread = (trial % 4 == 0) ? 0.02f : 0.12f;
      for (int32_t t = 0; t < kBlock; ++t) {
        const int32_t idx = b * kBlock + t;
        double vn2 = 0.0;
        for (int32_t c = 0; c < kDim; ++c) {
          keys[static_cast<size_t>(idx)][static_cast<size_t>(c)] =
              center[static_cast<size_t>(c)] + rand_uniform(seed, -spread, spread);
          const float vc = rand_uniform(seed, -0.5f, 0.5f);
          vals[static_cast<size_t>(idx)][static_cast<size_t>(c)] = vc;
          vn2 += static_cast<double>(vc) * static_cast<double>(vc);
        }
        v_max_norm = std::max(v_max_norm, std::sqrt(vn2));
      }
    }

    // Build block summaries and verify exact merge + set-difference subtraction.
    std::vector<BlockSummary> blocks(static_cast<size_t>(n_blocks));
    for (int32_t b = 0; b < n_blocks; ++b) {
      blocks[static_cast<size_t>(b)].reset(kDim);
      for (int32_t t = 0; t < kBlock; ++t) {
        const int32_t idx = b * kBlock + t;
        blocks[static_cast<size_t>(b)].add_token(
            keys[static_cast<size_t>(idx)].data(),
            vals[static_cast<size_t>(idx)].data());
      }
    }

    // Merge blocks 0 and 1, then subtract block 0 -> must recover block 1's exact count & sums!
    const BlockSummary m01 = BlockSummary::merge(blocks[0], blocks[1]);
    TEST_CHECK(m01.count == 2 * kBlock);
    BlockSummary diff1;
    TEST_CHECK(BlockSummary::subtract(m01, blocks[0], diff1));
    TEST_CHECK(diff1.count == kBlock);
    for (int32_t c = 0; c < kDim; ++c) {
      TEST_CHECK(std::fabs(diff1.sum_k[static_cast<size_t>(c)] -
                           blocks[1].sum_k[static_cast<size_t>(c)]) < 1e-9);
      TEST_CHECK(std::fabs(diff1.sum_v[static_cast<size_t>(c)] -
                           blocks[1].sum_v[static_cast<size_t>(c)]) < 1e-9);
    }

    // Query vector x_g = q / sqrt(d)
    std::vector<float> x_g(kDim);
    for (int32_t c = 0; c < kDim; ++c) x_g[static_cast<size_t>(c)] = rand_uniform(seed, -0.4f, 0.4f);

    // Exact set I = blocks 0, 1 (64 tokens); Residual set R = blocks 2..5 (128 tokens)
    std::vector<const float*> exact_k;
    std::vector<const float*> exact_v;
    for (int32_t i = 0; i < 2 * kBlock; ++i) {
      exact_k.push_back(keys[static_cast<size_t>(i)].data());
      exact_v.push_back(vals[static_cast<size_t>(i)].data());
    }
    std::vector<BlockSummary> residuals(blocks.begin() + 2, blocks.end());

    // Compute ground-truth exact softmax attention p^Q and y^FP
    std::vector<double> z_all(kNTotal, 0.0);
    double z_max = -std::numeric_limits<double>::infinity();
    for (int32_t i = 0; i < kNTotal; ++i) {
      double dot = 0.0;
      for (int32_t c = 0; c < kDim; ++c) {
        dot += static_cast<double>(x_g[static_cast<size_t>(c)]) *
               static_cast<double>(keys[static_cast<size_t>(i)][static_cast<size_t>(c)]);
      }
      z_all[static_cast<size_t>(i)] = dot;
      z_max = std::max(z_max, dot);
    }
    double z_true = 0.0;
    std::vector<double> p_true(kNTotal, 0.0);
    std::vector<double> y_true(kDim, 0.0);
    for (int32_t i = 0; i < kNTotal; ++i) {
      p_true[static_cast<size_t>(i)] = std::exp(z_all[static_cast<size_t>(i)] - z_max);
      z_true += p_true[static_cast<size_t>(i)];
    }
    for (int32_t i = 0; i < kNTotal; ++i) {
      p_true[static_cast<size_t>(i)] /= z_true;
      for (int32_t c = 0; c < kDim; ++c) {
        y_true[static_cast<size_t>(c)] +=
            p_true[static_cast<size_t>(i)] * static_cast<double>(vals[static_cast<size_t>(i)][static_cast<size_t>(c)]);
      }
    }

    for (int32_t eta = 0; eta <= 1; ++eta) {
      const HeadCertResult cert = evaluate_certified_head(
          x_g.data(), kDim, exact_k, exact_v, residuals,
          eta, /*kl_budget=*/10.0, /*l2_budget=*/0.0,
          /*eps_k=*/0.0, /*eps_v=*/0.0, v_max_norm);
      TEST_CHECK(std::isfinite(cert.kl_bound) && cert.kl_bound >= -1e-12);
      TEST_CHECK(std::isfinite(cert.l2_bound) && cert.l2_bound >= -1e-12);

      // Compute empirical D_KL(p_hat || p_true) and verify 0 <= D_KL <= L_g!
      std::vector<double> w_hat(kNTotal, 0.0);
      double z_hat_emp = 0.0;
      for (int32_t i = 0; i < 2 * kBlock; ++i) {
        w_hat[static_cast<size_t>(i)] = std::exp(z_all[static_cast<size_t>(i)] - z_max);
        z_hat_emp += w_hat[static_cast<size_t>(i)];
      }
      if (eta == 1) {
        for (int32_t b = 2; b < n_blocks; ++b) {
          double z_bar = 0.0;
          for (int32_t t = 0; t < kBlock; ++t) {
            z_bar += z_all[static_cast<size_t>(b * kBlock + t)];
          }
          z_bar /= static_cast<double>(kBlock);
          const double w_tok = std::exp(z_bar - z_max);
          for (int32_t t = 0; t < kBlock; ++t) {
            w_hat[static_cast<size_t>(b * kBlock + t)] = w_tok;
            z_hat_emp += w_tok;
          }
        }
      }
      double kl_emp = 0.0;
      for (int32_t i = 0; i < kNTotal; ++i) {
        const double ph = w_hat[static_cast<size_t>(i)] / z_hat_emp;
        if (ph > 0.0) {
          kl_emp += ph * std::log(ph / p_true[static_cast<size_t>(i)]);
        }
      }
      TEST_CHECK(kl_emp >= -1e-9);
      TEST_CHECK(kl_emp <= cert.kl_bound + 1e-9);

      // Compute empirical ||y_hat - y_true||_2 and verify <= E_g!
      double l2_sq = 0.0;
      for (int32_t c = 0; c < kDim; ++c) {
        const double d = cert.y_hat[static_cast<size_t>(c)] - y_true[static_cast<size_t>(c)];
        l2_sq += d * d;
      }
      const double l2_emp = std::sqrt(l2_sq);
      TEST_CHECK(l2_emp <= cert.l2_bound + 1e-9);
    }
  }
}

void test_fail_closed_fallback_and_nan_rejection() {
  constexpr int32_t kDim = 4;
  float x_ok[kDim]  = {1.0f, -1.0f, 0.5f, 0.25f};
  float x_nan[kDim] = {1.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f};
  float k0[kDim]    = {0.1f, 0.2f, 0.3f, 0.4f};
  float v0[kDim]    = {1.0f, 0.0f, 0.0f, 0.0f};
  float k1[kDim]    = {4.0f, -4.0f, 2.0f, 1.0f};
  float k2[kDim]    = {-4.0f, 4.0f, -2.0f, -1.0f};

  BlockSummary wide;
  wide.reset(kDim);
  wide.add_token(k1, v0);
  wide.add_token(k2, v0);

  // Wide residual box with tiny KL budget must trigger FALLBACK_EXACT.
  const HeadCertResult fb = evaluate_certified_head(
      x_ok, kDim, {k0}, {v0}, {wide}, 1, 0.001, 0.0, 0.0, 0.0, 1.0);
  TEST_CHECK(fb.verdict == CertVerdict::FALLBACK_EXACT);
  TEST_CHECK(fb.kl_bound > 0.001);

  // NaN query must fail closed to FALLBACK_EXACT.
  const HeadCertResult fb_nan = evaluate_certified_head(
      x_nan, kDim, {k0}, {v0}, {wide}, 1, 10.0, 0.0, 0.0, 0.0, 1.0);
  TEST_CHECK(fb_nan.verdict == CertVerdict::FALLBACK_EXACT);
}

void test_gqa_round_robin_starvation_freedom() {
  // 4 GQA heads, 16 blocks: head 0 has huge scores (100..115) on blocks 0..15,
  // while heads 1, 2, 3 strongly prefer blocks 13, 14, 15 respectively.
  // Pure max_g would starve heads 1..3; shared Top-2 + Round-Robin guarantees all heads get picks!
  constexpr int32_t kG = 4;
  constexpr int32_t kB = 16;
  std::vector<std::vector<float>> scores(kG, std::vector<float>(kB, 0.0f));
  for (int32_t b = 0; b < kB; ++b) {
    scores[0][static_cast<size_t>(b)] = 100.0f + static_cast<float>(kB - b);
  }
  scores[1][13] = 50.0f;
  scores[2][14] = 50.0f;
  scores[3][15] = 50.0f;

  const auto picked = select_gqa_blocks_round_robin(scores, /*k_shared=*/2, /*max_total=*/6, /*step_t=*/0);
  TEST_CHECK(picked.size() == 6u);

  bool has_13 = false, has_14 = false, has_15 = false;
  for (int32_t b : picked) {
    if (b == 13) has_13 = true;
    if (b == 14) has_14 = true;
    if (b == 15) has_15 = true;
  }
  TEST_CHECK(has_13 && has_14 && has_15);
}

}  // namespace

int main() {
  test_dual_port_firewall();
  test_quantize_zero_width_guard();
  test_exact_kl_and_l2_bounds_randomized();
  test_fail_closed_fallback_and_nan_rejection();
  test_gqa_round_robin_starvation_freedom();
  std::printf("[PASS] test_selective_kv_cert: all certified selective KV tests passed\n");
  return 0;
}
