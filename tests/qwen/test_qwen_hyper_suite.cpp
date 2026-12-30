// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_qwen_hyper_suite.cpp — Host C++20 Unit Test Suite for Qwen4 Hyper-MoE,
//                             Hyper-Loop, Hyper-LMHead Tier B, and QSA Cold-Start
//                             Guard (ASan + UBSan + -Wall -Wextra -Wpedantic -Werror)
//
// Compile & run from repo root:
//   clang++ -O2 -std=c++20 -Wall -Wextra -Wpedantic -Werror \
//     -fsanitize=address,undefined -Iengines/common -Iengines/qwen \
//     tests/qwen/test_qwen_hyper_suite.cpp -o /tmp/test_qwen_hyper && /tmp/test_qwen_hyper
// =============================================================================

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "qwen_config.h"
#include "strata_ir_coherence.cuh"
#include "strata_qwen_hyperlmhead.cuh"
#include "strata_qwen_hyperloop.cuh"
#include "strata_qwen_hypermoe.cuh"

namespace {

int g_checks_passed = 0;
int g_checks_failed = 0;

#define TEST_CHECK(cond)                                                            \
  do {                                                                              \
    if (cond) {                                                                     \
      ++g_checks_passed;                                                            \
    } else {                                                                        \
      ++g_checks_failed;                                                            \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);        \
    }                                                                               \
  } while (0)

#define TEST_NEAR(a, b, tol)                                                        \
  do {                                                                              \
    const double _va = static_cast<double>(a);                                      \
    const double _vb = static_cast<double>(b);                                      \
    if (std::isfinite(_va) && std::isfinite(_vb) && std::fabs(_va - _vb) <= (tol)) { \
      ++g_checks_passed;                                                            \
    } else {                                                                        \
      ++g_checks_failed;                                                            \
      std::fprintf(stderr, "FAIL [%s:%d]: |%g - %g| > %g\n",                        \
                   __FILE__, __LINE__, _va, _vb, static_cast<double>(tol));         \
    }                                                                               \
  } while (0)

// -----------------------------------------------------------------------------
// 1. Hyper-MoE Mode A (0.000000 KL): Coupon-Collector U_hat(M) & Bellman M*
// -----------------------------------------------------------------------------
void test_hypermoe_mode_a_coupon_collector_and_bellman() {
  using namespace strata::hypermoe;

  // Verify deferred GDN ring capacity matches kGdnMaxPendS == 32
  TEST_CHECK(kHyperMoeGdnMaxPendS == 32);
  TEST_NEAR(kQwen4ExpertMBP6, 1.72032, 1e-6);

  // Exact Coupon-Collector formula U_hat(M) = E * (1 - (1 - K / E)^M) on Qwen4 (E=256, K=8)
  const auto exact_ref = [](int32_t m) {
    return 256.0 * (1.0 - std::pow(1.0 - 8.0 / 256.0, static_cast<double>(m)));
  };
  TEST_NEAR(expected_unique_experts_exact(1),  8.0,            1e-9);
  TEST_NEAR(expected_unique_experts_exact(4),  exact_ref(4),   1e-9);
  TEST_NEAR(expected_unique_experts_exact(8),  exact_ref(8),   1e-9);
  TEST_NEAR(expected_unique_experts_exact(16), exact_ref(16),  1e-9);
  TEST_NEAR(expected_unique_experts_exact(24), exact_ref(24),  1e-9);
  TEST_NEAR(expected_unique_experts_exact(32), exact_ref(32),  1e-9);
  TEST_NEAR(expected_unique_experts_exact(64), exact_ref(64),  1e-9);
  // Sanity bounds matching GB10 bandwidth reality: U(8)~57.5, U(32)~163.3, U(64)~222.4
  TEST_CHECK(expected_unique_experts_exact(8)  > 56.0  && expected_unique_experts_exact(8)  < 59.0);
  TEST_CHECK(expected_unique_experts_exact(32) > 162.0 && expected_unique_experts_exact(32) < 165.0);
  TEST_CHECK(expected_unique_experts_exact(64) > 220.0 && expected_unique_experts_exact(64) < 225.0);
  TEST_CHECK(expected_unique_experts_exact(0) == 0.0);

  // Bellman M* selection on Qwen4 Planar-P6 (1.72 MB/expert, 40L, 240 GB/s)
  HyperMoeBellmanParams bp{};
  bp.dram_bw_gbps = 240.0f;

  // (a) Medium-entropy prose (q_hat = 0.55): must contract to M* = 4 and strictly beat blind M=64 blowup!
  HyperMoeBellmanDecision dec_prose{};
  const int32_t m_prose = select_bellman_tree_width(0.55f, bp, 32, &dec_prose);
  const double j_prose_64 = evaluate_bellman_throughput(64, 0.55f, bp);
  TEST_CHECK(m_prose == 4);
  TEST_CHECK(dec_prose.best_tok_per_ms > j_prose_64 * 2.0);

  // (b) Moderate-high acceptance (q_hat = 0.90): climbs from M* = 4 to M* = 8
  HyperMoeBellmanDecision dec_mod{};
  const int32_t m_mod = select_bellman_tree_width(0.90f, bp, 32, &dec_mod);
  TEST_CHECK(m_mod == 8);
  TEST_CHECK(dec_mod.best_tok_per_ms > evaluate_bellman_throughput(4, 0.90f, bp));
  TEST_CHECK(dec_mod.best_tok_per_ms > evaluate_bellman_throughput(64, 0.90f, bp));

  // (c) High-confidence code/JSON (q_hat = 0.96 -> M* = 24, q_hat = 0.985 -> M* = 32)
  HyperMoeBellmanDecision dec_code{};
  const int32_t m_code = select_bellman_tree_width(0.96f, bp, 32, &dec_code);
  TEST_CHECK(m_code == 24 || m_code == 32);
  TEST_CHECK(dec_code.best_tok_per_ms > evaluate_bellman_throughput(4, 0.96f, bp));
  TEST_CHECK(dec_code.best_tok_per_ms > evaluate_bellman_throughput(8, 0.96f, bp));

  HyperMoeBellmanDecision dec_json{};
  const int32_t m_json = select_bellman_tree_width(0.985f, bp, 32, &dec_json);
  TEST_CHECK(m_json == 32);
  TEST_CHECK(dec_json.best_tok_per_ms > evaluate_bellman_throughput(8, 0.985f, bp));

  // Cap respected (max_allowed_m = 16 prevents selecting 24/32)
  TEST_CHECK(select_bellman_tree_width(0.985f, bp, 16) == 16);

  // EMA -> q_hat edge cases (NaN, Inf, low/high bounds)
  TEST_NEAR(q_hat_from_ema_acc(4.0f), 0.75f, 1e-6);
  TEST_CHECK(q_hat_from_ema_acc(std::numeric_limits<float>::quiet_NaN()) == 0.05f);
  TEST_CHECK(q_hat_from_ema_acc(std::numeric_limits<float>::infinity()) == 0.05f);
  TEST_CHECK(q_hat_from_ema_acc(500.0f) == 0.99f);

  // [P1-4] Unbiased inversion of right-truncated slot_ema_acc (obs_acc = m_acc - 1 <= K):
  // Prove NO deadlock at M*=4 (K=3) and smooth convergence from cold start / K=3 -> M* >= 24 at q=0.95..0.97!
  {
    const double mu_k3_q90 = expected_accepted_drafts_truncated(0.90, 3);
    const double mu_k3_q95 = expected_accepted_drafts_truncated(0.95, 3);
    TEST_NEAR(q_hat_from_truncated_ema_drafts(static_cast<float>(mu_k3_q90), 3), 0.90, 1e-3);
    TEST_NEAR(q_hat_from_truncated_ema_drafts(static_cast<float>(mu_k3_q95), 3), 0.95, 1e-3);

    // Closed-loop simulation starting WORST-CASE trapped at K=3 (ema=2.1) with true q=0.96 -> MUST climb to M* >= 24!
    float ema = 2.1f;
    int32_t cur_k = 3;
    int32_t last_m = 4;
    for (int rd = 0; rd < 20; ++rd) {
      const float obs = static_cast<float>(expected_accepted_drafts_truncated(0.96, cur_k));
      ema = 0.80f * ema + 0.20f * obs;
      const float q_est = q_hat_from_truncated_ema_drafts(ema, cur_k);
      last_m = select_bellman_tree_width(q_est, bp, 32);
      cur_k = std::max<int32_t>(3, last_m - 1);
    }
    TEST_CHECK(last_m >= 24);  // Escapes K=3 and converges to M* = 24..32!

    // Closed-loop cold start (probe M*=16, K=15) with true q=0.96 -> converges to M* >= 24!
    float ema_cold = 4.0f;
    int32_t k_cold = 15;
    int32_t m_cold = 16;
    for (int rd = 0; rd < 15; ++rd) {
      const float obs = static_cast<float>(expected_accepted_drafts_truncated(0.96, k_cold));
      ema_cold = (rd == 0) ? obs : (0.80f * ema_cold + 0.20f * obs);
      const float q_est = q_hat_from_truncated_ema_drafts(ema_cold, k_cold);
      m_cold = select_bellman_tree_width(q_est, bp, 32);
      k_cold = std::max<int32_t>(3, m_cold - 1);
    }
    TEST_CHECK(m_cold >= 24);

    // Conversely, medium-entropy prose (q=0.55) from cold start contracts cleanly to M* == 4!
    float ema_prose = 4.0f;
    int32_t k_prose = 15;
    int32_t m_prose_sim = 16;
    for (int rd = 0; rd < 10; ++rd) {
      const float obs = static_cast<float>(expected_accepted_drafts_truncated(0.55, k_prose));
      ema_prose = (rd == 0) ? obs : (0.80f * ema_prose + 0.20f * obs);
      const float q_est = q_hat_from_truncated_ema_drafts(ema_prose, k_prose);
      m_prose_sim = select_bellman_tree_width(q_est, bp, 32);
      k_prose = std::max<int32_t>(3, m_prose_sim - 1);
    }
    TEST_CHECK(m_prose_sim == 4);
  }

  // [P0-6] Exact 4-Nibble Sequoia `tas_raw` Unpack for 3-Branch and 4-Branch Trees
  {
    using strata::hyperlmhead::hl_pack_tas4;
    using strata::hyperlmhead::hl_derive_parent_slot;

    // 4-branch Sequoia tree: tas0=5 (tap0=0), tas1=6 (tap1=1), tas2=7 (tap2=2), sb=8
    const int32_t tas4_a = hl_pack_tas4(5, 0, 6, 1, 7, 2);
    const int32_t exp_par_a[8] = {-1, 0, 1, 2, 3, 0, 1, 2};
    const int32_t exp_dep_a[8] = { 0, 1, 2, 3, 4, 1, 2, 3};
    for (int32_t s = 0; s < 8; ++s) {
      TEST_CHECK(hl_derive_parent_slot(s, 8, tas4_a) == exp_par_a[s]);
      TEST_CHECK(hm_token_depth_slot(s, 8, tas4_a)   == exp_dep_a[s]);
    }

    // 4-branch Sequoia tree with 2-node alt0 branch: tas0=4 (tap0=0), tas1=6 (tap1=1), tas2=7 (tap2=2), sb=8
    const int32_t tas4_b = hl_pack_tas4(4, 0, 6, 1, 7, 2);
    const int32_t exp_par_b[8] = {-1, 0, 1, 2, 0, 4, 1, 2};
    const int32_t exp_dep_b[8] = { 0, 1, 2, 3, 1, 2, 2, 3};
    for (int32_t s = 0; s < 8; ++s) {
      TEST_CHECK(hl_derive_parent_slot(s, 8, tas4_b) == exp_par_b[s]);
      TEST_CHECK(hm_token_depth_slot(s, 8, tas4_b)   == exp_dep_b[s]);
    }

    // 3-branch Sequoia tree (tas2=0): tas0=4 (tap0=0), tas1=6 (tap1=1), sb=8
    const int32_t tas3 = hl_pack_tas4(4, 0, 6, 1, 0, 0);
    const int32_t exp_par_3[8] = {-1, 0, 1, 2, 0, 4, 1, 6};
    const int32_t exp_dep_3[8] = { 0, 1, 2, 3, 1, 2, 2, 3};
    for (int32_t s = 0; s < 8; ++s) {
      TEST_CHECK(hl_derive_parent_slot(s, 8, tas3) == exp_par_3[s]);
      TEST_CHECK(hm_token_depth_slot(s, 8, tas3)   == exp_dep_3[s]);
    }
  }

  // Default config must be OFF (0-bit diff baseline)
  const HyperMoeConfig def = HyperMoeConfig::defaults();
  TEST_CHECK(!def.tree_ctrl_enabled);
  TEST_CHECK(!def.mode_b_enabled());
  TEST_CHECK(def.mass_eps == 0.0f);
}

// -----------------------------------------------------------------------------
// 2. Hyper-MoE Mode B: Safe 24 Middle GDN Layer Mask, Depth Scaling & Parseval Renorm
// -----------------------------------------------------------------------------
void test_hypermoe_mode_b_safe_mask_and_parseval_renorm() {
  using namespace strata::hypermoe;

  // Verify exact 24 safe middle GDN layers on Qwen4 (L=40)
  TEST_CHECK(popcount_u64(kQwen4SafeMiddleGdnMask) == 24);

  HyperMoeConfig cfg = HyperMoeConfig::defaults(40);
  cfg.mass_eps = 0.08f;
  cfg.depth_gamma = 0.15f;
  cfg.min_k = 2;
  TEST_CHECK(cfg.mode_b_enabled());

  int32_t eligible_cnt = 0;
  for (int32_t il = 0; il < 40; ++il) {
    const bool is_full = ((il & 3) == 3);
    const bool elig = cfg.is_mode_b_layer_eligible(il, is_full, 40);
    if (il < 4 || il >= 36 || is_full) {
      // L0..3, L36..39, and ALL 10 Full-Attn layers MUST stay at exact K=8!
      TEST_CHECK(!elig);
    } else {
      TEST_CHECK(elig);
      ++eligible_cnt;
    }
  }
  TEST_CHECK(eligible_cnt == 24);
  // Explicit is_full_attn=true flag also protects even a non-(il%4==3) index
  TEST_CHECK(!cfg.is_mode_b_layer_eligible(12, /*is_full_attn=*/true, 40));

  // Verify target mass tightens monotonically with speculative tree depth d_m
  const float tau_d0 = cfg.target_mass_for_depth(0);
  const float tau_d4 = cfg.target_mass_for_depth(4);
  const float tau_d8 = cfg.target_mass_for_depth(8);
  TEST_NEAR(tau_d0, 1.0f - 0.08f, 1e-6);
  TEST_NEAR(tau_d4, 1.0f - 0.08f * (1.0f + 0.15f * 4.0f), 1e-6);
  TEST_CHECK(tau_d0 > tau_d4 && tau_d4 > tau_d8);

  // Skewed router distribution (top-3 cover 0.90, top-4 cover 0.94, top-8 cover 1.00)
  const int32_t base_ids[8] = {10, 22, 35, 48, 61, 74, 89, 102};
  const float   base_w[8]   = {0.42f, 0.30f, 0.18f, 0.04f, 0.025f, 0.015f, 0.012f, 0.008f};

  // (a) Protected boundary layer L0 -> 0-bit identity (all 8 experts untouched)
  {
    int32_t ids[8]; float w[8];
    std::memcpy(ids, base_ids, sizeof(ids));
    std::memcpy(w, base_w, sizeof(w));
    const auto r = prune_token_depth_mass_host(ids, w, 8, /*layer=*/0, false, 6, cfg);
    TEST_CHECK(!r.pruned && r.kept_k == 8);
    for (int i = 0; i < 8; ++i) {
      TEST_CHECK(ids[i] == base_ids[i]);
      TEST_NEAR(w[i], base_w[i], 1e-7);
    }
  }

  // (b) Protected Full-Attn layer L15 -> 0-bit identity
  {
    int32_t ids[8]; float w[8];
    std::memcpy(ids, base_ids, sizeof(ids));
    std::memcpy(w, base_w, sizeof(w));
    const auto r = prune_token_depth_mass_host(ids, w, 8, /*layer=*/15, true, 6, cfg);
    TEST_CHECK(!r.pruned && r.kept_k == 8);
  }

  // (c) Safe middle GDN layer L12 at root d_m=0 (tau = 0.92 -> needs 4 experts: 0.42+0.30+0.18+0.04 = 0.94 >= 0.92)
  {
    int32_t ids[8]; float w[8];
    std::memcpy(ids, base_ids, sizeof(ids));
    std::memcpy(w, base_w, sizeof(w));
    const auto r = prune_token_depth_mass_host(ids, w, 8, /*layer=*/12, false, /*depth=*/0, cfg);
    TEST_CHECK(r.pruned && r.kept_k == 4);
    TEST_NEAR(r.renorm_sum, 1.0f, 1e-6);
    float sum_w = 0.0f;
    for (int i = 0; i < 4; ++i) {
      TEST_CHECK(ids[i] == base_ids[i]);
      sum_w += w[i];
    }
    TEST_NEAR(sum_w, 1.0f, 1e-6);
    for (int i = 4; i < 8; ++i) {
      TEST_CHECK(ids[i] == -1);
      TEST_CHECK(w[i] == 0.0f);
    }
  }

  // (d) Safe middle GDN layer L12 at deeper speculative node d_m=4 (tau = 0.872 -> needs 3 experts: 0.90 >= 0.872)
  {
    int32_t ids[8]; float w[8];
    std::memcpy(ids, base_ids, sizeof(ids));
    std::memcpy(w, base_w, sizeof(w));
    const auto r = prune_token_depth_mass_host(ids, w, 8, /*layer=*/12, false, /*depth=*/4, cfg);
    TEST_CHECK(r.pruned && r.kept_k == 3);
    TEST_NEAR(r.renorm_sum, 1.0f, 1e-6);
    TEST_CHECK(ids[3] == -1 && w[3] == 0.0f);
  }

  // (e) Disabled config (mass_eps == 0.0) -> exact identity on safe layer L12
  {
    HyperMoeConfig off_cfg = HyperMoeConfig::defaults(40);
    int32_t ids[8]; float w[8];
    std::memcpy(ids, base_ids, sizeof(ids));
    std::memcpy(w, base_w, sizeof(w));
    const auto r = prune_token_depth_mass_host(ids, w, 8, 12, false, 4, off_cfg);
    TEST_CHECK(!r.pruned && r.kept_k == 8);
  }

  // (f) M==1 negative sel_ids kernel safety truth table (GGML dp4a M==1 kernels MUST bypass M==1 to grouped)
  TEST_CHECK( m1_qtype_supports_neg_sel_ids(kHmQtypeNvfp4, kHmQtypeNvfp4, kHmQtypeNvfp4));
  TEST_CHECK( m1_qtype_supports_neg_sel_ids(kHmQtypeQ3_32, kHmQtypeQ3_32, kHmQtypeQ3_32));
  TEST_CHECK( m1_qtype_supports_neg_sel_ids(kHmQtypeQ2_16, kHmQtypeQ2_16, kHmQtypeQ2_16));
  TEST_CHECK( m1_qtype_supports_neg_sel_ids(kHmQtypeI4_H,  kHmQtypeI4_H,  kHmQtypeI4_H));
  TEST_CHECK( m1_qtype_supports_neg_sel_ids(kHmQtypeQ3_H,  kHmQtypeQ3_H,  kHmQtypeQ3_H));
  TEST_CHECK( m1_qtype_supports_neg_sel_ids(kHmQtypeQ2_H,  kHmQtypeQ2_H,  kHmQtypeQ2_H));
  // GGML dp4a quantized MoE types (Q4_0=2, Q5_0=6, Q8_0=8, Q4_K=12, Q6_K=14, IQ2_S=22, IQ3_XXS=18, IQ3_S=21, IQ4_NL=20, IQ4_XS=23)
  for (int32_t ggml_qt : {2, 6, 8, 12, 14, 18, 20, 21, 22, 23}) {
    TEST_CHECK(!m1_qtype_supports_neg_sel_ids(ggml_qt, ggml_qt, ggml_qt));
  }
  // Mixed gate/up/down qtypes conservatively reject unguarded M==1 path
  TEST_CHECK(!m1_qtype_supports_neg_sel_ids(kHmQtypeNvfp4, kHmQtypeNvfp4, 12));
}

// -----------------------------------------------------------------------------
// 3. Hyper-Loop: Bellman Depth, U-Loop Spans & Anchored Re-Entry, LatentLoop Final-Pass K=8
// -----------------------------------------------------------------------------
void test_hyperloop_bellman_uloop_and_latentloop() {
  using namespace strata::hyperloop;

  // Default OFF -> always T=1 and full K=8
  const HyperLoopConfig off = HyperLoopConfig::defaults();
  TEST_CHECK(!off.enabled);
  TEST_CHECK(select_bellman_loop_depth(0.10f, 0.05f, off, 4) == 1);
  TEST_CHECK(effective_latentloop_topk(0, 4, 12, 4, 36, 8, off) == 8);

  HyperLoopConfig cfg = HyperLoopConfig::defaults();
  cfg.enabled = true;
  cfg.max_T = 4;
  cfg.cost_lambda = 0.15f;
  cfg.uloop_enabled = true;
  cfg.early_top_k = 4;

  // (a) Reflexive Bellman depth T(t) in {1..T_max}
  const int32_t t_easy = select_bellman_loop_depth(0.96f, 6.0f, cfg, 4);
  const int32_t t_hard = select_bellman_loop_depth(0.15f, 0.10f, cfg, 4);
  TEST_CHECK(t_easy == 1);
  TEST_CHECK(t_hard >= 2 && t_hard <= 4);
  // NaN / Inf resilience
  const int32_t t_nan = select_bellman_loop_depth(
      std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), cfg, 4);
  TEST_CHECK(t_nan >= 1 && t_nan <= 4);

  // Monotonic velocity continuation gate
  TEST_CHECK(should_continue_loop_pass(0, 4, 0.40f, 0.25f, cfg));
  TEST_CHECK(!should_continue_loop_pass(0, 4, 0.005f, 0.90f, cfg));
  TEST_CHECK(!should_continue_loop_pass(3, 4, 0.90f, 0.10f, cfg));
  TEST_CHECK(!should_continue_loop_pass(0, 4, std::numeric_limits<float>::quiet_NaN(), 0.20f, cfg));

  // (b) U-Loop non-uniform suffix spans on Qwen4 core [4, 36) for T = 4
  // Default uncertified / multi-bank caps MUST refuse span contraction
  // (preventing KV/GDN holes on [4..span_start), ep=1 layer-phase desync, and L3->L20 manifold mismatch)
  {
    const ULoopSafetyCaps unsafe_default{};
    const ULoopSafetyCaps multi_bank_no_clone{/*kv_gdn_hole_free_bank=*/false, /*anchor_manifold_aligned=*/true};
    const ULoopSafetyCaps unaligned_anchor{/*kv_gdn_hole_free_bank=*/true, /*anchor_manifold_aligned=*/false};
    for (int32_t p = 0; p < 4; ++p) {
      const auto s_def = build_uloop_span(p, 4, 4, 36, true, /*num_state_slots=*/2, unsafe_default);
      const auto s_mb  = build_uloop_span(p, 4, 4, 36, true, /*num_state_slots=*/2, multi_bank_no_clone);
      const auto s_una = build_uloop_span(p, 4, 4, 36, true, /*num_state_slots=*/0, unaligned_anchor);
      TEST_CHECK(s_def.span_start == 4 && s_def.span_end == 36 && !s_def.contracted);
      TEST_CHECK(s_mb.span_start  == 4 && s_mb.span_end  == 36 && !s_mb.contracted);
      TEST_CHECK(s_una.span_start == 4 && s_una.span_end == 36 && !s_una.contracted);
    }
  }
  // When BOTH hole-free KV/GDN bank AND anchor manifold alignment are certified, intermediate passes contract!
  const ULoopSafetyCaps certified_caps{/*kv_gdn_hole_free_bank=*/true, /*anchor_manifold_aligned=*/true};
  const auto sp0 = build_uloop_span(0, 4, 4, 36, true, 2, certified_caps);
  const auto sp1 = build_uloop_span(1, 4, 4, 36, true, 2, certified_caps);
  const auto sp2 = build_uloop_span(2, 4, 4, 36, true, 2, certified_caps);
  const auto sp3 = build_uloop_span(3, 4, 4, 36, true, 2, certified_caps);
  // Pass 0 & final pass 3 MUST execute full core [4, 36); span_end == core_end ALWAYS!
  TEST_CHECK(sp0.span_start == 4 && sp0.span_end == 36 && !sp0.anchored_reentry && !sp0.is_final_pass && !sp0.contracted);
  TEST_CHECK(sp3.span_start == 4 && sp3.span_end == 36 && sp3.anchored_reentry && sp3.is_final_pass && !sp3.contracted);
  // Intermediate passes 1 & 2 MUST be contracted suffix spans aligned to Qwen4 4-layer block phase
  TEST_CHECK(sp1.span_start > 4 && sp1.span_end == 36 && ((sp1.span_start - 4) % 4) == 0 && sp1.contracted);
  TEST_CHECK(sp2.span_start > 4 && sp2.span_end == 36 && ((sp2.span_start - 4) % 4) == 0 && sp2.contracted);
  TEST_CHECK(sp1.width() <= sp2.width() && sp2.width() < 32);
  TEST_CHECK(sp1.anchored_reentry && sp2.anchored_reentry);
  TEST_NEAR(sp1.reentry_eta, 0.25f, 1e-6);

  // (b2) Multi-Bank Hole-Free Floor: persistent loop banks (num_state_slots=2, no bank clone)
  // MUST NEVER drop below min_T = 3 on avail_T >= 3, even for p1 = 0.999 / margin = 10.0!
  TEST_CHECK(hole_free_min_loop_passes(/*avail_T=*/1, /*n_slots=*/2, false) == 1);
  TEST_CHECK(hole_free_min_loop_passes(/*avail_T=*/2, /*n_slots=*/2, false) == 2);
  TEST_CHECK(hole_free_min_loop_passes(/*avail_T=*/3, /*n_slots=*/2, false) == 3);
  TEST_CHECK(hole_free_min_loop_passes(/*avail_T=*/4, /*n_slots=*/2, false) == 3);
  TEST_CHECK(hole_free_min_loop_passes(/*avail_T=*/4, /*n_slots=*/2, /*has_bank_clone=*/true) == 1);
  TEST_CHECK(hole_free_min_loop_passes(/*avail_T=*/4, /*n_slots=*/0, false) == 1);
  {
    const int32_t min_T = hole_free_min_loop_passes(4, 2, false);
    const int32_t t_easy_mb = select_bellman_loop_depth(0.999f, 10.0f, cfg, 4, 4, 36, 8, nullptr, min_T, 2);
    TEST_CHECK(t_easy_mb == 3);  // Strictly refuses T=1/T=2 holes in ep=0/ep=1!
    // Mid-loop gate MUST NOT exit after pass 0 (only base bank written) or pass 1 (only ep=0 written)
    TEST_CHECK(should_continue_loop_pass(/*completed_pass=*/0, /*target_T=*/4, 0.0001f, 0.999f, cfg, min_T));
    TEST_CHECK(should_continue_loop_pass(/*completed_pass=*/1, /*target_T=*/4, 0.0001f, 0.999f, cfg, min_T));
    // After pass 2 (all 3 banks ep=-1,0,1 populated!), converged token MAY halt before pass 3!
    TEST_CHECK(!should_continue_loop_pass(/*completed_pass=*/2, /*target_T=*/4, 0.0001f, 0.999f, cfg, min_T));
  }

  // (b3) Lockstep M > 1 Batch/Verify Protection (zero mixed halted/active KV/GDN or LoopCD clobber)
  {
    const float batch_p1[4]  = {0.98f, 0.97f, 0.12f, 0.95f};  // 3 easy tokens + 1 hard token
    const float batch_mrg[4] = {6.0f,  5.5f,  0.08f, 5.0f};
    const int32_t t_batch_free = select_bellman_loop_depth_batch(batch_p1, batch_mrg, 4, cfg, 4, 4, 36, 8, /*min_T=*/1);
    TEST_CHECK(t_batch_free >= 2);  // Hard token forces uniform lockstep T_batch >= 2 for all 4 rows!
    const float batch_easy_p1[4]  = {0.98f, 0.97f, 0.96f, 0.99f};
    const float batch_easy_mrg[4] = {6.0f,  5.5f,  5.0f,  7.0f};
    const int32_t t_batch_mb = select_bellman_loop_depth_batch(
        batch_easy_p1, batch_easy_mrg, 4, cfg, 4, 4, 36, 8, /*min_T=*/3, /*n_slots=*/2);
    TEST_CHECK(t_batch_mb == 3);  // Respects multi-bank hole-free floor across batch

    // Lockstep velocity continuation: 3 converged + 1 active -> ALL continue!
    const float vel_mixed[4] = {0.001f, 0.001f, 0.45f, 0.001f};
    TEST_CHECK(should_continue_loop_pass_batch(2, 4, vel_mixed, batch_p1, 4, cfg, 3));
    // NaN on any row -> fail-safe lockstep continue!
    const float vel_nan[4] = {0.001f, std::numeric_limits<float>::quiet_NaN(), 0.001f, 0.001f};
    TEST_CHECK(should_continue_loop_pass_batch(2, 4, vel_nan, batch_easy_p1, 4, cfg, 3));
    // ALL 4 converged AND past bank floor -> clean uniform halt!
    const float vel_all_done[4] = {0.001f, 0.002f, 0.001f, 0.0005f};
    TEST_CHECK(!should_continue_loop_pass_batch(2, 4, vel_all_done, batch_easy_p1, 4, cfg, 3));
  }

  // (c) U-Loop Anchored Re-Entry exact deviation identity: ||h_reentry - a||_2 == eta * ||y_prev - a||_2
  std::vector<float> anchor(256), y_prev(256), h_out(256);
  for (size_t i = 0; i < anchor.size(); ++i) {
    anchor[i] = std::sin(0.13f * static_cast<float>(i));
    y_prev[i] = anchor[i] + 1.75f * std::cos(0.29f * static_cast<float>(i));
  }
  for (int32_t T : {2, 3, 4}) {
    double dev_norm = 0.0, exp_norm = 0.0;
    anchored_reentry_mix_host(anchor.data(), y_prev.data(), h_out.data(),
                              anchor.size(), T, &dev_norm, &exp_norm);
    TEST_CHECK(exp_norm > 1.0);
    TEST_NEAR(dev_norm, exp_norm, 1e-5);
  }

  // (d) LatentLoop asymmetric early-visit thinning + HARD FINAL-PASS K=8 GUARANTEE
  // Non-final core passes (p = 0, 1, 2 of T = 4) thin to early_top_k = 4
  TEST_CHECK(effective_latentloop_topk(0, 4, 12, 4, 36, 8, cfg) == 4);
  TEST_CHECK(effective_latentloop_topk(1, 4, 20, 4, 36, 8, cfg) == 4);
  TEST_CHECK(effective_latentloop_topk(2, 4, 35, 4, 36, 8, cfg) == 4);
  // Final pass (p = 3 of T = 4) ALWAYS restores full K = 8 across entire core!
  for (int32_t il = 4; il < 36; ++il) {
    TEST_CHECK(effective_latentloop_topk(3, 4, il, 4, 36, 8, cfg) == 8);
  }
  // Prelude (L0..3) and Coda (L36..39) ALWAYS stay full K = 8 even on pass 0!
  TEST_CHECK(effective_latentloop_topk(0, 4, 0,  4, 36, 8, cfg) == 8);
  TEST_CHECK(effective_latentloop_topk(0, 4, 3,  4, 36, 8, cfg) == 8);
  TEST_CHECK(effective_latentloop_topk(0, 4, 36, 4, 36, 8, cfg) == 8);
  TEST_CHECK(effective_latentloop_topk(0, 4, 39, 4, 36, 8, cfg) == 8);

  // Verify host LatentLoop top-K thinning preserves exact L1 weight sum = 1.0 and -1 sentinels
  int32_t ll_ids[8] = {5, 19, 31, 44, 58, 77, 99, 120};
  float   ll_w[8]   = {0.05f, 0.30f, 0.10f, 0.25f, 0.02f, 0.15f, 0.08f, 0.05f};
  const int32_t kept = apply_latentloop_topk_host(ll_ids, ll_w, 8, 4);
  TEST_CHECK(kept == 4);
  // Top-4 should be ids {19 (0.30), 44 (0.25), 77 (0.15), 31 (0.10)} renormalized to sum 1.0
  TEST_CHECK(ll_ids[0] == 19 && ll_ids[1] == 44 && ll_ids[2] == 77 && ll_ids[3] == 31);
  TEST_NEAR(ll_w[0] + ll_w[1] + ll_w[2] + ll_w[3], 1.0f, 1e-6);
  for (int i = 4; i < 8; ++i) {
    TEST_CHECK(ll_ids[i] == -1 && ll_w[i] == 0.0f);
  }

  // (e) Single-horizon in-distribution Bellman depth selection ({1, target_T} ONLY!):
  //   - base_T == 1 ALWAYS returns 1 even on maximum uncertainty
  //   - base_T == 2 returns ONLY {1, 2} (NEVER upgrades to 3 or 4!)
  //   - base_T == 3 returns ONLY {1, 3} (NEVER exits mid-horizon at 2, NEVER upgrades to 4!)
  //   - Batch lockstep returns base_T if ANY lane is uncertain, 1 ONLY if ALL lanes are confident
  {
    HyperLoopConfig ih_cfg{};
    ih_cfg.enabled       = true;
    ih_cfg.max_T         = 4;
    ih_cfg.cost_lambda   = 0.15f;
    ih_cfg.uloop_enabled = false;
    ih_cfg.early_top_k   = 8;

    // base_T == 1 NEVER loops even on extreme uncertainty
    TEST_CHECK(select_bellman_in_horizon_depth(1, 0.05f, 0.0f, ih_cfg, 3, 12, 28, 8) == 1);
    TEST_CHECK(select_bellman_in_horizon_depth(1, 0.01f, 0.0f, ih_cfg, 4, 12, 28, 8) == 1);

    // Disabled config ALWAYS returns 1
    HyperLoopConfig dis_cfg = ih_cfg;
    dis_cfg.enabled = false;
    TEST_CHECK(select_bellman_in_horizon_depth(2, 0.05f, 0.0f, dis_cfg, 3, 12, 28, 8) == 1);
    TEST_CHECK(select_bellman_in_horizon_depth(3, 0.05f, 0.0f, dis_cfg, 3, 12, 28, 8) == 1);

    // base_T == 2: high confidence -> 1, high uncertainty -> 2, NEVER 3 or 4!
    HyperLoopBellmanDecision dec2_hi{}, dec2_lo{};
    const int32_t t2_hi = select_bellman_in_horizon_depth(
        2, 0.95f, 3.0f, ih_cfg, /*avail_max_T=*/3, 12, 28, 8, &dec2_hi, /*num_state_slots=*/2);
    const int32_t t2_lo = select_bellman_in_horizon_depth(
        2, 0.15f, 0.1f, ih_cfg, /*avail_max_T=*/3, 12, 28, 8, &dec2_lo, /*num_state_slots=*/2);
    TEST_CHECK(t2_hi == 1);
    TEST_CHECK(t2_lo == 2);
    TEST_CHECK(dec2_lo.net_value > 0.0f);
    // Sweep full (p1, mrg) grid for base_T == 2: output MUST lie strictly in {1, 2}
    for (int ip = 0; ip <= 10; ++ip) {
      for (int im = 0; im <= 10; ++im) {
        const float p1 = 0.05f + 0.09f * static_cast<float>(ip);
        const float mg = 0.5f * static_cast<float>(im);
        const int32_t t = select_bellman_in_horizon_depth(2, p1, mg, ih_cfg, 4, 12, 28, 8, nullptr, 2);
        TEST_CHECK(t == 1 || t == 2);
      }
    }

    // base_T == 3: high confidence -> 1, high uncertainty -> 3, NEVER 2 (mid-horizon) or 4!
    HyperLoopBellmanDecision dec3_hi{}, dec3_lo{};
    const int32_t t3_hi = select_bellman_in_horizon_depth(
        3, 0.95f, 3.0f, ih_cfg, /*avail_max_T=*/3, 12, 28, 8, &dec3_hi, /*num_state_slots=*/2);
    const int32_t t3_lo = select_bellman_in_horizon_depth(
        3, 0.15f, 0.1f, ih_cfg, /*avail_max_T=*/3, 12, 28, 8, &dec3_lo, /*num_state_slots=*/2);
    TEST_CHECK(t3_hi == 1);
    TEST_CHECK(t3_lo == 3);
    TEST_CHECK(dec3_lo.net_value > 0.0f);
    // Sweep full (p1, mrg) grid for base_T == 3: output MUST lie strictly in {1, 3}
    for (int ip = 0; ip <= 10; ++ip) {
      for (int im = 0; im <= 10; ++im) {
        const float p1 = 0.05f + 0.09f * static_cast<float>(ip);
        const float mg = 0.5f * static_cast<float>(im);
        const int32_t t = select_bellman_in_horizon_depth(3, p1, mg, ih_cfg, 4, 12, 28, 8, nullptr, 2);
        TEST_CHECK(t == 1 || t == 3);
      }
    }

    // Batch lockstep: returns base_T if ANY lane is uncertain, 1 ONLY if ALL lanes are confident!
    const float p_all_conf[4]  = {0.95f, 0.97f, 0.96f, 0.98f};
    const float m_all_conf[4]  = {3.0f,  4.0f,  3.5f,  5.0f};
    const float p_one_unc[4]   = {0.95f, 0.97f, 0.15f, 0.98f};
    const float m_one_unc[4]   = {3.0f,  4.0f,  0.1f,  5.0f};
    TEST_CHECK(select_bellman_in_horizon_depth_batch(1, p_one_unc, m_one_unc, 4, ih_cfg, 3, 12, 28, 8, 2) == 1);
    TEST_CHECK(select_bellman_in_horizon_depth_batch(2, p_all_conf, m_all_conf, 4, ih_cfg, 3, 12, 28, 8, 2) == 1);
    TEST_CHECK(select_bellman_in_horizon_depth_batch(2, p_one_unc,  m_one_unc,  4, ih_cfg, 3, 12, 28, 8, 2) == 2);
    TEST_CHECK(select_bellman_in_horizon_depth_batch(3, p_all_conf, m_all_conf, 4, ih_cfg, 3, 12, 28, 8, 2) == 1);
    TEST_CHECK(select_bellman_in_horizon_depth_batch(3, p_one_unc,  m_one_unc,  4, ih_cfg, 3, 12, 28, 8, 2) == 3);

    // [P0-1] Horizon down-shift guard: when base_T > avail_max_T (e.g. --loop-passes 4 > trained_max=3)
    // OR base_T > cfg.max_T (e.g. STRATA_HYPERLOOP_MAX_T=2 < base_T=3), MUST return base_T unchanged
    // so decode NEVER down-shifts to a mismatched 1 < target_T < base_T horizon!
    {
      HyperLoopBellmanDecision dec_p0{};
      TEST_CHECK(select_bellman_in_horizon_depth(4, 0.99f, 6.0f, ih_cfg, /*avail_max_T=*/3, 12, 28, 8, &dec_p0, 2) == 4);
      TEST_CHECK(dec_p0.chosen_T == 4);
      TEST_CHECK(select_bellman_in_horizon_depth_batch(4, p_all_conf, m_all_conf, 4, ih_cfg, /*avail_max_T=*/3, 12, 28, 8, 2) == 4);

      HyperLoopConfig low_max_cfg = ih_cfg;
      low_max_cfg.max_T = 2;
      TEST_CHECK(select_bellman_in_horizon_depth(3, 0.99f, 6.0f, low_max_cfg, /*avail_max_T=*/3, 12, 28, 8, &dec_p0, 2) == 3);
      TEST_CHECK(dec_p0.chosen_T == 3);
      TEST_CHECK(select_bellman_in_horizon_depth_batch(3, p_all_conf, m_all_conf, 4, low_max_cfg, /*avail_max_T=*/3, 12, 28, 8, 2) == 3);
    }

    // [Track D Item #4] Attention Lock vs. Mirror escalation -> Hyper-Loop depth override:
    //   - Sharp isolated Lock allows complacent high p1=0.98, mrg=5.0 -> fast T=1!
    //   - Self-echoing / symmetric diffuse Mirror overrides complacent high p1=0.98, mrg=5.0 -> full base_T!
    {
      using namespace strata::coherence;
      AttnLockMirrorConfig mon_cfg = AttnLockMirrorConfig::defaults();
      mon_cfg.enabled = true;

      // Sharp evidence Lock at block 11 among 32 low-background blocks
      float s_lock[32]{};
      for (int i = 0; i < 32; ++i) s_lock[i] = 1.0f + 0.05f * static_cast<float>(i % 3);
      s_lock[11] = 18.0f;
      const auto v_lock = evaluate_attn_lock_mirror(s_lock, 32, mon_cfg);
      TEST_CHECK(v_lock.is_lock);
      TEST_CHECK(!v_lock.should_escalate_depth);
      TEST_CHECK(select_bellman_in_horizon_depth(
          2, 0.98f, 5.0f, ih_cfg, 3, 12, 28, 8, nullptr, 2, ULoopSafetyCaps{}, v_lock.should_escalate_depth) == 1);
      TEST_CHECK(select_bellman_in_horizon_depth(
          3, 0.98f, 5.0f, ih_cfg, 3, 12, 28, 8, nullptr, 2, ULoopSafetyCaps{}, v_lock.should_escalate_depth) == 1);
      TEST_CHECK(select_bellman_in_horizon_depth_batch(
          3, p_all_conf, m_all_conf, 4, ih_cfg, 3, 12, 28, 8, 2, ULoopSafetyCaps{}, v_lock.should_escalate_depth) == 1);

      // Symmetric echo / Mirror pattern (no isolated Lock, high fwd/rev symmetry)
      float s_mirror[32]{};
      for (int i = 0; i < 32; ++i) s_mirror[i] = 4.0f + 0.8f * std::sin(3.14159265f * static_cast<float>(i) / 31.0f);
      const auto v_mirror = evaluate_attn_lock_mirror(s_mirror, 32, mon_cfg);
      TEST_CHECK(!v_mirror.is_lock);
      TEST_CHECK(v_mirror.is_mirror);
      TEST_CHECK(v_mirror.should_escalate_depth);
      TEST_CHECK(select_bellman_in_horizon_depth(
          2, 0.98f, 5.0f, ih_cfg, 3, 12, 28, 8, nullptr, 2, ULoopSafetyCaps{}, v_mirror.should_escalate_depth) == 2);
      TEST_CHECK(select_bellman_in_horizon_depth(
          3, 0.98f, 5.0f, ih_cfg, 3, 12, 28, 8, nullptr, 2, ULoopSafetyCaps{}, v_mirror.should_escalate_depth) == 3);
      TEST_CHECK(select_bellman_in_horizon_depth_batch(
          3, p_all_conf, m_all_conf, 4, ih_cfg, 3, 12, 28, 8, 2, ULoopSafetyCaps{}, v_mirror.should_escalate_depth) == 3);
    }
  }
}

// -----------------------------------------------------------------------------
// 4. Hyper-LMHead Tier B: 32K + 1K DynCtx Budget & Ancestral Tree-Walk Isolation
// -----------------------------------------------------------------------------
void test_hyperlmhead_ancestral_tree_walk_and_complement_isolation() {
  using namespace strata::hyperlmhead;

  // Byte budget verification: 278.12 MB full vs 37.80 MB shortlist+dynctx (-86.4%)
  const double full_mb = qwen4_full_lmhead_mb();
  const double short_mb = qwen4_shortlist_dynctx_mb();
  const double pct_saved = 100.0 * (1.0 - short_mb / full_mb);
  TEST_NEAR(full_mb,  278.1184, 1e-2);
  TEST_NEAR(short_mb,  37.84704, 1e-2);
  TEST_CHECK(pct_saved > 86.3 && pct_saved < 86.5);

  // Default config OFF
  const HyperLmHeadConfig def = HyperLmHeadConfig::defaults();
  TEST_CHECK(!def.enabled);

  HyperLmHeadConfig cfg = HyperLmHeadConfig::defaults();
  cfg.enabled = true;
  cfg.margin_thresh = 0.50f;
  cfg.ptop1_thresh = 0.15f;
  cfg.max_fb_rows = 2;

  // Build a 32-node speculative tree:
  //   Accepted path P = {0 -> 1 -> 2 -> 3 -> 4} (4 accepted edges, path_len = 5)
  //   Remaining 27 nodes {5..31} are rejected off-path sibling leaves hanging off nodes 0..4,
  //   ALL heavily poisoned with OOV flags, tiny margins (0.01), and tiny p_top1 (0.01)!
  std::vector<AncestralNodeSummary> nodes(32);
  const int32_t path_toks[5] = {100, 101, 102, 103, 104};
  for (int32_t i = 0; i < 5; ++i) {
    nodes[i].parent_idx      = (i == 0) ? -1 : (i - 1);
    nodes[i].proposed_tok    = path_toks[i];
    nodes[i].proposed_in_act = true;
    // Nodes 0..3 match their child (path_toks[i+1]); bonus node 4 predicts 999 (no matching child)
    nodes[i].active_argmax   = (i < 4) ? path_toks[i + 1] : 999;
    nodes[i].max1            = 12.0f;
    nodes[i].max2            = 8.0f;    // margin = 4.0 >> 0.50
    nodes[i].log_z_active    = 12.2f;   // p_top1 = exp(-0.2) ~ 0.819 >> 0.15
    nodes[i].row_oov_flag    = 0u;
  }
  for (int32_t i = 5; i < 32; ++i) {
    // Attach sibling leaves under nodes 0..3 with non-matching tokens, and make them ALL uncertain!
    nodes[i].parent_idx      = (i - 5) % 4;
    nodes[i].proposed_tok    = 5000 + i;
    nodes[i].proposed_in_act = true;  // off-path sibling token in V_active, but leaf itself is poisoned
    nodes[i].active_argmax   = 7000 + i;
    nodes[i].max1            = 3.01f;
    nodes[i].max2            = 3.00f;  // poisoned margin 0.01 < 0.50
    nodes[i].log_z_active    = 9.0f;   // poisoned p_top1 ~ 0.0025 < 0.15
    nodes[i].row_oov_flag    = 1u;     // poisoned OOV flag on off-path leaf!
  }

  // Case A: All 5 accepted-path nodes are confident; 27 off-path leaves are poisoned -> MUST have m_fb == 0!
  {
    const auto res = ancestral_tree_walk_guard_host(nodes.data(), 32, cfg);
    TEST_CHECK(res.path_len == 5);
    TEST_CHECK(res.n_accepted == 4);
    TEST_CHECK(res.m_fb == 0);
    TEST_CHECK(!res.need_full_fallback);
    for (int i = 0; i < 5; ++i) TEST_CHECK(res.path_rows[i] == i);
  }

  // Case B: Poison ONLY 2 accepted-path rows (node 2 low margin; node 4 OOV flag) alongside 27 poisoned leaves
  {
    std::vector<AncestralNodeSummary> nodes_b = nodes;
    nodes_b[2].max1 = 11.20f;
    nodes_b[2].max2 = 10.95f;         // margin = 0.25 < 0.50 -> kUncertainLowMargin
    nodes_b[2].log_z_active = 12.0f;  // p_top1 = exp(-0.8) ~ 0.45 >= 0.15
    nodes_b[4].row_oov_flag = 1u;     // OOV unresolved -> kUncertainOovChild

    const auto res = ancestral_tree_walk_guard_host(nodes_b.data(), 32, cfg);
    TEST_CHECK(res.path_len == 5);
    TEST_CHECK(res.m_fb == 2);
    TEST_CHECK(!res.need_full_fallback);  // 2 <= max_fb_rows (2): stays on row-compacted complement!
    TEST_CHECK(res.fb_row_ids[0] == 2 && (res.fb_reasons[0] & kUncertainLowMargin) != 0u);
    TEST_CHECK(res.fb_row_ids[1] == 4 && (res.fb_reasons[1] & kUncertainOovChild) != 0u);

    // Score complement V \ V_short ONLY on compacted rows {2, 4} and verify 0 OOV exact recovery!
    const float comp_logits_row2[3] = {10.5f, 14.5f, 9.0f};
    const int32_t comp_ids_row2[3]  = {190000, 200123, 210000};
    merge_complement_row_host(nodes_b[res.fb_row_ids[0]], comp_logits_row2, comp_ids_row2, 3);
    TEST_CHECK(nodes_b[2].active_argmax == 200123);
    TEST_NEAR(nodes_b[2].max1, 14.5f, 1e-6);
    TEST_NEAR(nodes_b[2].max2, 11.20f, 1e-6);
    TEST_CHECK(nodes_b[2].row_oov_flag == 0u);

    // Duplicate V_dyn winner guard: if complement re-evaluates the existing winner id=200123,
    // max2 MUST NOT be clobbered to max1!
    const float dup_logits[2] = {14.5f, 12.1f};
    const int32_t dup_ids[2]  = {200123, 220000};
    merge_complement_row_host(nodes_b[2], dup_logits, dup_ids, 2);
    TEST_CHECK(nodes_b[2].active_argmax == 200123);
    TEST_NEAR(nodes_b[2].max1, 14.5f, 1e-6);
    TEST_NEAR(nodes_b[2].max2, 12.1f, 1e-6);
  }

  // Case C: OOV child on accepted-path node 1 plus uncertain nodes 2 & 4 -> 3 rows > max_fb_rows (2) escalates cleanly
  {
    std::vector<AncestralNodeSummary> nodes_c = nodes;
    nodes_c[2].max1 = 11.20f;
    nodes_c[2].max2 = 10.95f;
    nodes_c[2].log_z_active = 12.0f;
    nodes_c[4].row_oov_flag = 1u;
    nodes_c[5].parent_idx = 1;
    nodes_c[5].proposed_in_act = false;  // Unshortlisted child of node 1
    const auto res = ancestral_tree_walk_guard_host(nodes_c.data(), 32, cfg);
    TEST_CHECK(res.m_fb == 3);  // nodes {1, 2, 4} -> exceeds max_fb_rows (2) -> escalates cleanly
    TEST_CHECK(res.need_full_fallback);
    TEST_CHECK(res.fb_row_ids[0] == 1 && (res.fb_reasons[0] & kUncertainOovChild) != 0u);
    TEST_CHECK(res.fb_row_ids[1] == 2 && (res.fb_reasons[1] & kUncertainLowMargin) != 0u);
    TEST_CHECK(res.fb_row_ids[2] == 4 && (res.fb_reasons[2] & kUncertainOovChild) != 0u);
  }

  // [P1-3] Case D: Post-rescore 2nd-walk branch-switch escalation guard!
  {
    std::vector<AncestralNodeSummary> nodes_d(3);
    // Root node 0 initially predicts 888 (not matching child 1 proposing 101) with tight margin -> rescored!
    nodes_d[0].parent_idx = -1; nodes_d[0].proposed_tok = 100; nodes_d[0].active_argmax = 888;
    nodes_d[0].max1 = 10.1f; nodes_d[0].max2 = 9.9f; nodes_d[0].log_z_active = 10.8f;
    // Child node 1 proposes 101 and IS UNCERTAIN (margin 0.10 < 0.50); unvisited in Walk 1!
    nodes_d[1].parent_idx = 0;  nodes_d[1].proposed_tok = 101; nodes_d[1].active_argmax = 202;
    nodes_d[1].max1 = 9.10f; nodes_d[1].max2 = 9.00f; nodes_d[1].log_z_active = 10.0f;
    // Sibling node 2 proposes 303 and IS CONFIDENT!
    nodes_d[2].parent_idx = 0;  nodes_d[2].proposed_tok = 303; nodes_d[2].active_argmax = 404;
    nodes_d[2].max1 = 14.0f; nodes_d[2].max2 = 9.0f; nodes_d[2].log_z_active = 14.1f;

    const auto walk1 = ancestral_tree_walk_guard_host(nodes_d.data(), 3, cfg);
    TEST_CHECK(walk1.path_len == 1 && walk1.m_fb == 1 && walk1.fb_row_ids[0] == 0);

    // Rescoring node 0 switches argmax from 888 -> 101 (uncertain child 1!) -> MUST escalate!
    nodes_d[0].active_argmax = 101;
    nodes_d[0].max1 = 13.0f; nodes_d[0].max2 = 10.1f;
    TEST_CHECK(post_rescore_needs_escalation_host(
        nodes_d.data(), 3, walk1.fb_row_ids, walk1.m_fb, cfg));

    // If rescoring node 0 instead switches argmax -> 303 (already confident child 2!) -> NO escalation needed!
    nodes_d[0].active_argmax = 303;
    TEST_CHECK(!post_rescore_needs_escalation_host(
        nodes_d.data(), 3, walk1.fb_row_ids, walk1.m_fb, cfg));
  }

  // [P1-5] Case E: Exact log_z (ZERO +ln(2) V_dyn\V_short double-count) & +1 ULP second_logit tie guard!
  {
    // Full vocab has:
    //   V_short: {id=10 -> 10.5f, id=20 -> 9.0f}
    //   V_dyn \ V_short: {id=200500 -> 12.0f}
    //   Other V \ V_short: {id=210000 -> 8.5f, id=220000 -> 10.0f}
    auto lse2 = [](double a, double b) {
      const double hi = std::max(a, b), lo = std::min(a, b);
      return hi + std::log1p(std::exp(lo - hi));
    };
    const double lse_short_only = lse2(10.5, 9.0);
    const double lse_active     = lse2(lse_short_only, 12.0);
    const double lse_full_exact = lse2(lse2(lse_active, 8.5), 10.0);

    AncestralNodeSummary row{};
    row.active_argmax = 200500;
    row.max1 = 12.0f;
    row.max2 = 10.5f;
    row.log_z_active = static_cast<float>(lse_active);

    // Complement V \ V_short re-evaluates V_dyn winner id=200500 at +1 ULP (12.0f + 1e-5f) plus other rows!
    const float comp_logits[3] = {12.00001f, 8.5f, 10.0f};
    const int32_t comp_ids[3]  = {200500, 210000, 220000};
    merge_complement_row_host(row, comp_logits, comp_ids, 3, static_cast<float>(lse_short_only));

    TEST_CHECK(row.active_argmax == 200500);
    TEST_NEAR(row.max1, 12.00001, 1e-5);
    TEST_NEAR(row.max2, 10.5, 1e-5);  // MUST NOT be clobbered to 12.0f on +1 ULP tie!
    TEST_NEAR(row.log_z_active, lse_full_exact, 1e-4);  // Exact full-vocab LSE (ZERO +ln(2) inflation!)
  }
}

// -----------------------------------------------------------------------------
// 5. QSA Cold-Start Split-K Guard Truth Table & QwenEngineConfig Default-OFF Check
// -----------------------------------------------------------------------------
void test_qsa_cold_start_guard_and_config_defaults() {
  // Mirror exact guard semantics from engines/qwen/qwen_attn_gdn.cu and qwen_loader.cu:
  //   1. cudaMemset(d_qsa_n_sel, 0xFF, ...) initializes all int32 entries to -1 (never uninitialized garbage).
  int32_t buf[8];
  std::memset(buf, 0xFF, sizeof(buf));
  for (int32_t v : buf) TEST_CHECK(v == -1);

  //   2. Single-seq split-K USE_QSA is valid ONLY when per-token d_qsa_n_sel was freshly populated
  //      on this layer (i.e., !qsa_sparse_prefill && (M < 16 || save_verify_bufs)).
  auto qsa_single_per_tok_valid = [](bool use_qsa_layer, bool qsa_sparse_prefill,
                                     int32_t M, bool save_verify_bufs) -> bool {
    if (!use_qsa_layer) return false;
    if (qsa_sparse_prefill) return false;  // grp10/grp16 writes grouped indices, not per-token!
    return (M < 16) || save_verify_bufs;
  };
  TEST_CHECK(!qsa_single_per_tok_valid(true, false, /*M=*/32, /*save_verify_bufs=*/false));  // Cold-start bug case!
  TEST_CHECK(!qsa_single_per_tok_valid(true, true,  /*M=*/64, /*save_verify_bufs=*/false));  // Grouped prefill case!
  TEST_CHECK( qsa_single_per_tok_valid(true, false, /*M=*/1,  /*save_verify_bufs=*/false));  // Decode M=1 OK
  TEST_CHECK( qsa_single_per_tok_valid(true, false, /*M=*/8,  /*save_verify_bufs=*/false));  // Verify M=8 OK
  TEST_CHECK( qsa_single_per_tok_valid(true, false, /*M=*/32, /*save_verify_bufs=*/true));   // Verify M=32 OK

  // Verify QwenEngineConfig registers all new Hyper-* toggles default-OFF and serializes cleanly
  const QwenEngineConfig qcfg{};
  TEST_CHECK(!qcfg.hypermoe_tree_ctrl);
  TEST_NEAR(qcfg.hypermoe_dram_bw_gbps, 240.0, 1e-6);
  TEST_NEAR(qcfg.hypermoe_mass_eps, 0.0, 1e-6);
  TEST_CHECK(!qcfg.hyperloop);
  TEST_CHECK(qcfg.hyperloop_max_t == 4);
  TEST_CHECK(qcfg.hyperloop_early_topk == 4);
  TEST_CHECK(!qcfg.hyperlmhead_shortlist);
  TEST_CHECK(qcfg.hyperlmhead_max_fb_rows == 2);

  const std::string json = qwen_config_to_json(qcfg);
  TEST_CHECK(json.find("\"STRATA_HYPERMOE_TREE_CTRL\":false") != std::string::npos);
  TEST_CHECK(json.find("\"STRATA_HYPERLOOP\":false") != std::string::npos);
  TEST_CHECK(json.find("\"STRATA_HYPERLMHEAD_SHORTLIST\":false") != std::string::npos);

  // [Track D] Verify ALL 4 Desktop-Only Coherence Suite configs default OFF (0-bit diff on :8085!)
  // plus Qwen4 QSA partial-RoPE M_IR mask (head_dim=128, rotary_dim=64, block_size=4) invariants.
  {
    using namespace strata::coherence;
    const IrBandConfig ir_def = IrBandConfig::defaults();
    const PrTopKConfig pr_def = PrTopKConfig::defaults();
    const IrBoundaryConfig cut_def = IrBoundaryConfig::defaults();
    const AttnLockMirrorConfig mon_def = AttnLockMirrorConfig::defaults();
    TEST_CHECK(!ir_def.enabled);
    TEST_CHECK(!pr_def.enabled);
    TEST_CHECK(!cut_def.enabled);
    TEST_CHECK(!mon_def.enabled);

    const IrSubspaceMask q4_mask = build_ir_rope_mask(/*head_dim=*/128, /*rope_dim=*/64, /*block_size=*/4, 1000000.0f);
    TEST_CHECK(q4_mask.head_dim == 128);
    // All 64 NoPE dims [64..127] MUST be in M_IR, and fast high-freq dim 0 (theta_0=1.0, span=3 >= pi/2) MUST be excluded!
    TEST_CHECK(!q4_mask.contains(0));
    TEST_CHECK(!q4_mask.contains(32));
    for (int32_t d = 64; d < 128; ++d) TEST_CHECK(q4_mask.contains(d));
    TEST_CHECK(q4_mask.n_ir > 64 && q4_mask.n_ir < 128);

    // Verify [P2-2] complete 4-token QSA block range formula (never copies incomplete trailing blocks!)
    auto complete_qsa_blks = [](int32_t p_beg, int32_t m_acc, size_t max_blks,
                                size_t& out_blk_cnt, size_t& out_sb_cnt) {
      const int32_t pos_end = p_beg + m_acc;
      const size_t b0 = std::min<size_t>(static_cast<size_t>(p_beg >> 2), max_blks);
      const size_t b_end_full = std::min<size_t>(static_cast<size_t>(pos_end >> 2), max_blks);
      out_blk_cnt = (b_end_full > b0) ? (b_end_full - b0) : 0u;
      const size_t sb0 = b0 >> 3;
      out_sb_cnt = (out_blk_cnt > 0u) ? (((b_end_full - 1u) >> 3) - sb0 + 1u) : 0u;
    };
    size_t bc = 99, sc = 99;
    complete_qsa_blks(100, 1, 1024, bc, sc); TEST_CHECK(bc == 0 && sc == 0);  // pos 100 incomplete
    complete_qsa_blks(103, 1, 1024, bc, sc); TEST_CHECK(bc == 1 && sc == 1);  // pos 103 completes blk 25
    complete_qsa_blks(101, 5, 1024, bc, sc); TEST_CHECK(bc == 1 && sc == 1);  // completes blk 25, skips partial blk 26
    complete_qsa_blks(126, 8, 1024, bc, sc); TEST_CHECK(bc == 2 && sc == 2);  // crosses sb 3 -> sb 4
  }
}

// -----------------------------------------------------------------------------
// 6. Band 6 Exact Greedy Argmax Certificates (Hyper-LMHead + Hyper-Loop)
// -----------------------------------------------------------------------------
void test_band6_argmax_certificates_lmhead_and_loop() {
  // 6a. Env-var defaults & parsing (default OFF = 0-bit parity!)
  unsetenv("STRATA_HYPERLMHEAD_ARGMAX_CERT");
  unsetenv("STRATA_HYPERLMHEAD_PERT_RADIUS");
  unsetenv("STRATA_HYPERLOOP_ARGMAX_CERT");
  unsetenv("STRATA_HYPERLOOP_WDIFF_BOUND");
  {
    const auto hl_def = strata::hyperlmhead::HyperLmHeadConfig::from_env();
    TEST_CHECK(!hl_def.argmax_cert_enabled);
    TEST_NEAR(hl_def.argmax_pert_radius, 0.0f, 1e-6);

    const auto lp_def = strata::hyperloop::HyperLoopConfig::from_env();
    TEST_CHECK(!lp_def.argmax_cert_enabled);
    TEST_NEAR(lp_def.argmax_w_diff_norm_bound, 2.0f, 1e-6);
  }
  setenv("STRATA_HYPERLMHEAD_ARGMAX_CERT", "1", 1);
  setenv("STRATA_HYPERLMHEAD_PERT_RADIUS", "0.25", 1);
  setenv("STRATA_HYPERLOOP_ARGMAX_CERT", "true", 1);
  setenv("STRATA_HYPERLOOP_WDIFF_BOUND", "3.5", 1);
  {
    const auto hl_on = strata::hyperlmhead::HyperLmHeadConfig::from_env(/*allow_lossy_8086=*/true);
    TEST_CHECK(hl_on.argmax_cert_enabled);
    TEST_NEAR(hl_on.argmax_pert_radius, 0.25f, 1e-6);

    const auto lp_on = strata::hyperloop::HyperLoopConfig::from_env(/*allow_lossy_8086=*/true);
    TEST_CHECK(lp_on.argmax_cert_enabled);
    TEST_NEAR(lp_on.argmax_w_diff_norm_bound, 3.5f, 1e-6);

    // :8085 lossless firewall (allow_lossy_8086=false) MUST force argmax_cert_enabled == false!
    const auto hl_8085 = strata::hyperlmhead::HyperLmHeadConfig::from_env(/*allow_lossy_8086=*/false);
    TEST_CHECK(!hl_8085.argmax_cert_enabled);
    TEST_NEAR(hl_8085.argmax_pert_radius, 0.0f, 1e-6);

    const auto lp_8085 = strata::hyperloop::HyperLoopConfig::from_env(/*allow_lossy_8086=*/false);
    TEST_CHECK(!lp_8085.argmax_cert_enabled);
    TEST_NEAR(lp_8085.argmax_w_diff_norm_bound, 2.0f, 1e-6);
  }
  // Range clamping checks
  setenv("STRATA_HYPERLMHEAD_PERT_RADIUS", "25.0", 1);
  setenv("STRATA_HYPERLOOP_WDIFF_BOUND", "500.0", 1);
  {
    TEST_NEAR(strata::hyperlmhead::HyperLmHeadConfig::from_env().argmax_pert_radius, 10.0f, 1e-6);
    TEST_NEAR(strata::hyperloop::HyperLoopConfig::from_env().argmax_w_diff_norm_bound, 100.0f, 1e-6);
  }
  setenv("STRATA_HYPERLMHEAD_PERT_RADIUS", "-2.0", 1);
  setenv("STRATA_HYPERLOOP_WDIFF_BOUND", "0.001", 1);
  {
    TEST_NEAR(strata::hyperlmhead::HyperLmHeadConfig::from_env().argmax_pert_radius, 0.0f, 1e-6);
    TEST_NEAR(strata::hyperloop::HyperLoopConfig::from_env().argmax_w_diff_norm_bound, 0.01f, 1e-6);
  }
  unsetenv("STRATA_HYPERLMHEAD_ARGMAX_CERT");
  unsetenv("STRATA_HYPERLMHEAD_PERT_RADIUS");
  unsetenv("STRATA_HYPERLOOP_ARGMAX_CERT");
  unsetenv("STRATA_HYPERLOOP_WDIFF_BOUND");

  // 6b. Exact Greedy Argmax Margin Certificate (`certify_shortlist_argmax_exact` & support form)
  {
    using namespace strata::hyperlmhead;

    const float comp_logits[3]  = {9.50f, 9.20f, 8.00f};
    const float w_diff_norms[3] = {1.50f, 2.00f, 3.00f};
    // Winner z_k=10.0, pert_radius=0.10:
    //   shortlist max: max(-0.50+0.15, -0.80+0.20, -2.00+0.30) = -0.35 < 0
    //   complement:    (9.00 + 0.10*2.0) - (10.00 - 0.10*1.5) = 9.20 - 9.85 = -0.65 < 0
    const auto c_pass = certify_shortlist_argmax_exact(
        10.0f, comp_logits, 3, w_diff_norms, 0.10f,
        /*has_comp_bound=*/true, /*z_comp_upper=*/9.00f, /*max_comp_w_norm=*/2.0f, /*w_k_norm=*/1.5f);
    TEST_CHECK(c_pass.certified);
    TEST_CHECK(c_pass.has_comp_bound);
    TEST_NEAR(c_pass.cert_margin, -0.35f, 1e-5);
    TEST_NEAR(c_pass.comp_margin, -0.65f, 1e-5);

    // Shortlist-only cert (`has_comp_bound=false`) MUST report has_comp_bound == false!
    const auto c_short_only = certify_shortlist_argmax_exact(
        10.0f, comp_logits, 3, w_diff_norms, 0.10f, /*has_comp_bound=*/false);
    TEST_CHECK(c_short_only.certified);
    TEST_CHECK(!c_short_only.has_comp_bound);

    // Same shortlist with winner embedded at index 1 using skip_winner_idx=1
    const float full_short[4] = {9.50f, 10.0f, 9.20f, 8.00f};
    const float full_norms[4] = {1.50f,  0.0f, 2.00f, 3.00f};
    const auto c_skip = certify_shortlist_argmax_exact(
        full_short[1], full_short, 4, full_norms, 0.10f,
        true, 9.00f, 2.0f, 1.5f, /*skip_winner_idx=*/1);
    TEST_CHECK(c_skip.certified);
    TEST_NEAR(c_skip.cert_margin, c_pass.cert_margin, 1e-6);

    // Perturbation breaks shortlist separation (9.50 - 10.0 + 0.40 * 1.50 = +0.10 > 0) -> REJECT!
    const auto c_fail_short = certify_shortlist_argmax_exact(
        10.0f, comp_logits, 3, w_diff_norms, 0.40f, true, 7.0f, 1.0f, 1.0f);
    TEST_CHECK(!c_fail_short.certified);
    TEST_CHECK(c_fail_short.cert_margin > 0.0f);

    // Perturbation breaks complement separation (9.70 + 0.20 = 9.90 > 10.0 - 0.15 = 9.85) -> REJECT!
    const auto c_fail_comp = certify_shortlist_argmax_exact(
        10.0f, comp_logits, 3, w_diff_norms, 0.10f, true, 9.70f, 2.0f, 1.5f);
    TEST_CHECK(!c_fail_comp.certified);
    TEST_CHECK(c_fail_comp.comp_margin > 0.0f);

    // Exact zero margin tie (dyadic binary32: 9.75 - 10.0 + 0.125 * 2.0 == 0.0) -> MUST NOT certify!
    const float tie_logit[1] = {9.75f};
    const float tie_norm[1]  = {2.00f};
    const auto c_tie = certify_shortlist_argmax_exact(10.0f, tie_logit, 1, tie_norm, 0.125f);
    TEST_CHECK(!c_tie.certified);
    TEST_NEAR(c_tie.cert_margin, 0.0f, 1e-7);

    // Fail-closed on NaN/Inf/negative norms/missing norms when pert_radius > 0
    const float nan_logit[1] = {std::numeric_limits<float>::quiet_NaN()};
    const float neg_norm[1]  = {-1.0f};
    TEST_CHECK(!certify_shortlist_argmax_exact(std::numeric_limits<float>::quiet_NaN(), comp_logits, 3, w_diff_norms, 0.10f).certified);
    TEST_CHECK(!certify_shortlist_argmax_exact(10.0f, nan_logit, 1, tie_norm, 0.10f).certified);
    TEST_CHECK(!certify_shortlist_argmax_exact(10.0f, tie_logit, 1, neg_norm, 0.10f).certified);
    TEST_CHECK(!certify_shortlist_argmax_exact(10.0f, comp_logits, 3, nullptr, 0.10f).certified);
    TEST_CHECK(!certify_shortlist_argmax_exact(10.0f, comp_logits, 3, w_diff_norms, -0.01f).certified);
    TEST_CHECK(!certify_shortlist_argmax_exact(10.0f, comp_logits, 3, w_diff_norms, 0.10f, true, std::numeric_limits<float>::infinity(), 1.0f, 1.0f).certified);

    // Directional support form: max_j (sigma_O(w_j - w_k) + beta_j - beta_k) < 0
    const float sig[3]  = {-0.60f, -0.40f, -1.20f};
    const float beta[3] = { 0.10f,  0.15f,  0.00f};
    const auto s_pass = certify_shortlist_argmax_exact_support(
        sig, beta, 3, true, 10.0f, 9.0f, 0.10f, 2.0f, 1.5f);
    TEST_CHECK(s_pass.certified);
    TEST_NEAR(s_pass.cert_margin, -0.25f, 1e-5);

    const float beta_bad[3] = {0.10f, 0.45f, 0.00f};  // -0.40 + 0.45 = +0.05 >= 0
    TEST_CHECK(!certify_shortlist_argmax_exact_support(sig, beta_bad, 3).certified);
    const float sig_nan[2] = {-0.5f, std::numeric_limits<float>::quiet_NaN()};
    TEST_CHECK(!certify_shortlist_argmax_exact_support(sig_nan, nullptr, 2).certified);

    // 6c. Wiring into ancestral_tree_walk_guard_host & post_rescore_needs_escalation_host
    HyperLmHeadConfig cfg_off = HyperLmHeadConfig::defaults();
    cfg_off.enabled             = true;
    cfg_off.margin_thresh       = 0.50f;
    cfg_off.ptop1_thresh        = 0.15f;
    cfg_off.max_fb_rows         = 2;
    cfg_off.argmax_cert_enabled = false;
    cfg_off.argmax_pert_radius  = 0.05f;

    HyperLmHeadConfig cfg_on = cfg_off;
    cfg_on.argmax_cert_enabled = true;

    // 3-node accepted chain 0 -> 1 -> 2:
    //   Node 0: tight margin 0.25 (< 0.50) AND low p_top1 = exp(-2.5) ~ 0.082 (< 0.15),
    //           certified via scalar node-level Band 6 bounds!
    //   Node 1: tight margin 0.20 (< 0.50), certified via precomputed attach_argmax_cert_host!
    //   Node 2: confident bonus node.
    std::vector<AncestralNodeSummary> nodes(3);
    nodes[0].parent_idx = -1; nodes[0].proposed_tok = 10; nodes[0].active_argmax = 11;
    nodes[0].max1 = 10.00f; nodes[0].max2 = 9.75f; nodes[0].log_z_active = 12.50f;
    nodes[0].has_argmax_cert       = true;
    nodes[0].has_precomputed_cert  = false;
    nodes[0].max_short_w_diff_norm = 2.0f;   // -0.25 + 0.05*2.0 = -0.15 < 0
    nodes[0].z_comp_upper          = 9.50f;  // 9.50 + 0.05*2.0 = 9.60 < 10.0 - 0.05*1.5 = 9.925
    nodes[0].max_comp_w_norm       = 2.0f;
    nodes[0].w_k_norm              = 1.5f;

    nodes[1].parent_idx = 0; nodes[1].proposed_tok = 11; nodes[1].active_argmax = 12;
    nodes[1].max1 = 10.00f; nodes[1].max2 = 9.80f; nodes[1].log_z_active = 12.20f;
    attach_argmax_cert_host(nodes[1], c_pass);

    nodes[2].parent_idx = 1; nodes[2].proposed_tok = 12; nodes[2].active_argmax = 999;
    nodes[2].max1 = 14.00f; nodes[2].max2 = 10.00f; nodes[2].log_z_active = 14.10f;
    attach_argmax_cert_host(nodes[2], c_pass);

    // Default-OFF 0-bit parity: ignores attached cert -> nodes 0 & 1 BOTH fall back!
    const auto r_off = ancestral_tree_walk_guard_host(nodes.data(), 3, cfg_off);
    TEST_CHECK(r_off.m_fb == 2);
    TEST_CHECK(r_off.fb_row_ids[0] == 0 && (r_off.fb_reasons[0] & (kUncertainLowMargin | kUncertainLowPTop1)) == (kUncertainLowMargin | kUncertainLowPTop1));
    TEST_CHECK(r_off.fb_row_ids[1] == 1 && (r_off.fb_reasons[1] & kUncertainLowMargin) != 0u);

    // Argmax cert ON: certified nodes 0, 1 & 2 bypass low-margin / low-p1 fallback -> m_fb == 0!
    const auto r_on = ancestral_tree_walk_guard_host(nodes.data(), 3, cfg_on);
    TEST_CHECK(r_on.path_len == 3 && r_on.n_accepted == 2);
    TEST_CHECK(r_on.m_fb == 0);
    TEST_CHECK(!r_on.need_full_fallback);

    // [P0-2 Regression] Failed OR missing OR shortlist-only Band 6 cert MUST NEVER be overruled by
    // comfortable unperturbed heuristic margins (max1=10.0, max2=9.4 [m=0.60>=0.50], lse=10.2 [p1=0.82>=0.15])!
    {
      AncestralNodeSummary heur_ok{};
      heur_ok.parent_idx      = -1;
      heur_ok.proposed_tok    = 10;
      heur_ok.proposed_in_act = true;
      heur_ok.active_argmax   = 999;
      heur_ok.max1            = 10.0f;
      heur_ok.max2            =  9.4f;  // unperturbed margin 0.60 >= 0.50
      heur_ok.log_z_active    = 10.2f;  // unperturbed p1 = exp(-0.2) ~ 0.819 >= 0.15

      // (a) Default OFF: heuristic passes -> m_fb == 0
      TEST_CHECK(ancestral_tree_walk_guard_host(&heur_ok, 1, cfg_off).m_fb == 0);

      // (b) Cert ON with explicit failed precomputed cert_margin = +0.85f -> MUST fail closed (m_fb == 1)!
      AncestralNodeSummary n_fail_cm = heur_ok;
      n_fail_cm.has_argmax_cert      = true;
      n_fail_cm.has_precomputed_cert = true;
      n_fail_cm.argmax_cert_margin   = 0.85f;
      const auto rf1 = ancestral_tree_walk_guard_host(&n_fail_cm, 1, cfg_on);
      TEST_CHECK(rf1.m_fb == 1 && rf1.fb_row_ids[0] == 0 && (rf1.fb_reasons[0] & kUncertainLowMargin) != 0u);

      // (c) Cert ON with z_comp_upper = 12.0 > max1 -> MUST fail closed (m_fb == 1)!
      AncestralNodeSummary n_fail_comp = heur_ok;
      n_fail_comp.has_argmax_cert       = true;
      n_fail_comp.has_precomputed_cert  = false;
      n_fail_comp.max_short_w_diff_norm = 1.0f;
      n_fail_comp.z_comp_upper          = 12.0f;
      n_fail_comp.max_comp_w_norm       = 1.0f;
      n_fail_comp.w_k_norm              = 1.0f;
      const auto rf2 = ancestral_tree_walk_guard_host(&n_fail_comp, 1, cfg_on);
      TEST_CHECK(rf2.m_fb == 1 && rf2.fb_row_ids[0] == 0 && (rf2.fb_reasons[0] & kUncertainLowMargin) != 0u);

      // (d) Cert ON with missing cert (`has_argmax_cert == false`) -> MUST fail closed (m_fb == 1)!
      const auto rf3 = ancestral_tree_walk_guard_host(&heur_ok, 1, cfg_on);
      TEST_CHECK(rf3.m_fb == 1 && rf3.fb_row_ids[0] == 0);

      // (e) Cert ON with shortlist-only cert attached (`has_comp_bound == false`) -> MUST fail closed!
      AncestralNodeSummary n_short_only = heur_ok;
      attach_argmax_cert_host(n_short_only, c_short_only);
      const auto rf4 = ancestral_tree_walk_guard_host(&n_short_only, 1, cfg_on);
      TEST_CHECK(rf4.m_fb == 1 && rf4.fb_row_ids[0] == 0);

      // (f) Post-rescore 2nd-walk MUST escalate onto a newly-accepted child with failed cert (+0.85) or z_comp_upper=12.0!
      AncestralNodeSummary pair_bad[2]{};
      pair_bad[0] = nodes[0];
      pair_bad[0].active_argmax = 77;
      pair_bad[1] = n_fail_cm;
      pair_bad[1].parent_idx = 0;
      pair_bad[1].proposed_tok = 77;
      const int32_t res0[1] = {0};
      TEST_CHECK(post_rescore_needs_escalation_host(pair_bad, 2, res0, 1, cfg_on));
      pair_bad[1] = n_fail_comp;
      pair_bad[1].parent_idx = 0;
      pair_bad[1].proposed_tok = 77;
      TEST_CHECK(post_rescore_needs_escalation_host(pair_bad, 2, res0, 1, cfg_on));
    }

    // OOV preservation: even on certified node 0, OOV child / row_oov_flag STILL triggers fallback!
    {
      auto nodes_oov = nodes;
      nodes_oov[1].proposed_in_act = false;  // OOV child of certified node 0
      const auto r_oov = ancestral_tree_walk_guard_host(nodes_oov.data(), 3, cfg_on);
      TEST_CHECK(r_oov.m_fb == 1);
      TEST_CHECK(r_oov.fb_row_ids[0] == 0 && (r_oov.fb_reasons[0] & kUncertainOovChild) != 0u);
    }

    // Fail-closed on NaN input: certified node 1 with NaN log_z_active or NaN cert_margin MUST fall back!
    {
      auto nodes_nan = nodes;
      nodes_nan[1].log_z_active = std::numeric_limits<float>::quiet_NaN();
      const auto r_nan = ancestral_tree_walk_guard_host(nodes_nan.data(), 3, cfg_on);
      TEST_CHECK(r_nan.m_fb == 1 && r_nan.fb_row_ids[0] == 1);

      auto nodes_nan_cm = nodes;
      nodes_nan_cm[1].argmax_cert_margin = std::numeric_limits<float>::quiet_NaN();
      const auto r_nan_cm = ancestral_tree_walk_guard_host(nodes_nan_cm.data(), 3, cfg_on);
      TEST_CHECK(r_nan_cm.m_fb == 1 && r_nan_cm.fb_row_ids[0] == 1);
    }

    // Fail-closed when pert_radius increases enough to invalidate node 0's scalar cert!
    {
      HyperLmHeadConfig cfg_big_r = cfg_on;
      cfg_big_r.argmax_pert_radius = 0.20f;  // -0.25 + 0.20*2.0 = +0.15 > 0 -> cert fails on node 0!
      const auto r_fail = ancestral_tree_walk_guard_host(nodes.data(), 3, cfg_big_r);
      TEST_CHECK(r_fail.m_fb == 1 && r_fail.fb_row_ids[0] == 0);
      TEST_CHECK((r_fail.fb_reasons[0] & kUncertainLowMargin) != 0u);
    }

    // Post-rescore 2nd-walk respects Band 6 cert (does NOT escalate onto certified child 1,
    // DOES escalate when cert is disabled!)
    {
      const int32_t rescored[1] = {0};
      TEST_CHECK(post_rescore_needs_escalation_host(nodes.data(), 3, rescored, 1, cfg_off));
      TEST_CHECK(!post_rescore_needs_escalation_host(nodes.data(), 3, rescored, 1, cfg_on));
    }
  }

  // 6d. Exact Greedy Argmax Early-Exit Halt Certificate in Hyper-Loop
  {
    using namespace strata::hyperloop;

    float cm = 0.0f;
    // R_pass = 0.02 * 20.0 = 0.40; margin = (8.0 - 10.0) + 0.40 * 2.0 = -1.20 < 0 -> PASS!
    TEST_CHECK(certify_hyperloop_early_halt(10.0f, 8.0f, 0.02f, 20.0f, 2.0f, &cm));
    TEST_NEAR(cm, -1.20f, 1e-5);

    // R_pass = 0.40; margin = (9.3 - 10.0) + 0.40 * 2.0 = +0.10 > 0 -> REJECT!
    TEST_CHECK(!certify_hyperloop_early_halt(10.0f, 9.3f, 0.02f, 20.0f, 2.0f, &cm));
    TEST_CHECK(cm > 0.0f);

    // Exact zero margin tie (dyadic binary32: 9.5 - 10.0 + (0.0625 * 4.0) * 2.0 == 0.0) -> REJECT!
    TEST_CHECK(!certify_hyperloop_early_halt(10.0f, 9.5f, 0.0625f, 4.0f, 2.0f, &cm));
    TEST_NEAR(cm, 0.0f, 1e-7);

    // Fail-closed on NaN / Inf / negative residual_vel / negative hidden_norm / non-positive w_bound
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    TEST_CHECK(!certify_hyperloop_early_halt(qnan, 8.0f, 0.01f, 10.0f, 2.0f));
    TEST_CHECK(!certify_hyperloop_early_halt(10.0f, pinf, 0.01f, 10.0f, 2.0f));
    TEST_CHECK(!certify_hyperloop_early_halt(10.0f, 8.0f, -0.01f, 10.0f, 2.0f));
    TEST_CHECK(!certify_hyperloop_early_halt(10.0f, 8.0f, 0.01f, -1.0f, 2.0f));
    TEST_CHECK(!certify_hyperloop_early_halt(10.0f, 8.0f, 0.01f, 10.0f, 0.0f));
    TEST_CHECK(!certify_hyperloop_early_halt(10.0f, 8.0f, 0.01f, 10.0f, -2.0f));

    // Directional support form: sigma_O(w_2 - w_1) + beta_diff < 0
    TEST_CHECK(certify_hyperloop_early_halt_support(-0.50f, 0.10f, &cm));
    TEST_NEAR(cm, -0.40f, 1e-5);
    TEST_CHECK(!certify_hyperloop_early_halt_support(-0.10f, 0.10f));
    TEST_CHECK(!certify_hyperloop_early_halt_support(qnan, 0.0f));
    TEST_CHECK(!certify_hyperloop_early_halt_support(-0.50f, pinf));

    // Wiring into should_continue_loop_pass & should_continue_loop_pass_batch
    HyperLoopConfig lp_off = HyperLoopConfig::defaults();
    lp_off.enabled             = true;
    lp_off.max_T               = 4;
    lp_off.cost_lambda         = 0.15f;
    lp_off.argmax_cert_enabled = false;
    lp_off.argmax_w_diff_norm_bound = 2.0f;

    HyperLoopConfig lp_on = lp_off;
    lp_on.argmax_cert_enabled = true;

    HyperLoopHaltCertInput cert_good{};
    cert_good.top1_logit  = 10.0f;
    cert_good.top2_logit  = 8.0f;
    cert_good.hidden_norm = 10.0f;  // vel=0.005 -> R_pass=0.05 -> margin=-2.0+0.10=-1.90 < 0

    HyperLoopHaltCertInput cert_tight{};
    cert_tight.top1_logit  = 10.0f;
    cert_tight.top2_logit  = 9.95f;
    cert_tight.hidden_norm = 10.0f; // vel=0.005 -> R_pass=0.05 -> margin=-0.05+0.10=+0.05 > 0

    HyperLoopHaltCertInput cert_sup_ok{};
    cert_sup_ok.use_support_cert = true;
    cert_sup_ok.sigma_diff       = -0.30f;
    cert_sup_ok.beta_diff        = 0.05f;

    // Default-OFF 0-bit parity: low velocity 0.005f halts early even with tight margin or nullptr cert!
    TEST_CHECK(!should_continue_loop_pass(0, 4, 0.005f, 0.90f, lp_off, 1, &cert_tight));
    TEST_CHECK(!should_continue_loop_pass(0, 4, 0.005f, 0.90f, lp_off, 1, nullptr));

    // Cert ON: certified early halt ALLOWED (returns false), uncertified early halt REFUSED (returns true)!
    TEST_CHECK(!should_continue_loop_pass(0, 4, 0.005f, 0.90f, lp_on, 1, &cert_good));
    TEST_CHECK(!should_continue_loop_pass(0, 4, 0.005f, 0.90f, lp_on, 1, &cert_sup_ok));
    TEST_CHECK( should_continue_loop_pass(0, 4, 0.005f, 0.90f, lp_on, 1, &cert_tight));
    TEST_CHECK( should_continue_loop_pass(0, 4, 0.005f, 0.90f, lp_on, 1, nullptr));
    TEST_CHECK( should_continue_loop_pass(0, 4, qnan,   0.90f, lp_on, 1, &cert_good));

    // Final pass (completed_pass == T - 1) ALWAYS halts even when cert is tight or missing!
    TEST_CHECK(!should_continue_loop_pass(3, 4, 0.005f, 0.90f, lp_on, 1, &cert_tight));
    TEST_CHECK(!should_continue_loop_pass(3, 4, 0.005f, 0.90f, lp_on, 1, nullptr));

    // Lockstep batch: ALL rows must satisfy cert to halt early; ANY failing row forces continue!
    const float vels[4] = {0.005f, 0.004f, 0.003f, 0.002f};
    const float p1s[4]  = {0.92f,  0.95f,  0.93f,  0.91f};
    const HyperLoopHaltCertInput batch_all_ok[4]  = {cert_good, cert_good, cert_sup_ok, cert_good};
    const HyperLoopHaltCertInput batch_one_bad[4] = {cert_good, cert_good, cert_tight,  cert_good};
    TEST_CHECK(!should_continue_loop_pass_batch(0, 4, vels, p1s, 4, lp_off, 1, batch_one_bad));
    TEST_CHECK(!should_continue_loop_pass_batch(0, 4, vels, p1s, 4, lp_on,  1, batch_all_ok));
    TEST_CHECK( should_continue_loop_pass_batch(0, 4, vels, p1s, 4, lp_on,  1, batch_one_bad));
    TEST_CHECK( should_continue_loop_pass_batch(0, 4, vels, p1s, 4, lp_on,  1, nullptr));
    TEST_CHECK(!should_continue_loop_pass_batch(3, 4, vels, p1s, 4, lp_on,  1, batch_one_bad));
  }
}

}  // namespace

int main() {
  test_hypermoe_mode_a_coupon_collector_and_bellman();
  test_hypermoe_mode_b_safe_mask_and_parseval_renorm();
  test_hyperloop_bellman_uloop_and_latentloop();
  test_hyperlmhead_ancestral_tree_walk_and_complement_isolation();
  test_qsa_cold_start_guard_and_config_defaults();
  test_band6_argmax_certificates_lmhead_and_loop();

  if (g_checks_failed != 0) {
    std::fprintf(stderr, "test_qwen_hyper_suite FAILED: %d passed, %d failed\n",
                 g_checks_passed, g_checks_failed);
    return 1;
  }
  std::printf("test_qwen_hyper_suite PASS: %d/%d checks passed\n",
              g_checks_passed, g_checks_passed);
  return 0;
}
