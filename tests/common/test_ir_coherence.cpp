// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_ir_coherence.cpp — Host Unit Tests for strata_ir_coherence.cuh
//   1. Infrared-Band Pre-RoPE Subspace + Mean-Centered Centroids + Envelope
//   2. Participation-Ratio Adaptive Top-K (PR_*)
//   3. Zero-Embedder Pre-RoPE IR Key Semantic Boundary Detection
//   4. Training-Free Robust Median/MAD Attention Lock vs. Mirror Monitor
// =============================================================================

#include "strata_ir_coherence.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int g_checks = 0;
static int g_fails  = 0;

#define TEST_CHECK(cond)                                                          \
  do {                                                                            \
    ++g_checks;                                                                   \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
      ++g_fails;                                                                  \
    }                                                                             \
  } while (0)

static void test_ir_band_subspace_and_envelope() {
  using namespace strata::coherence;

  // 1a. Full-NoPE (Glimmer: head_dim=128, rope_dim=0): ALL 128 dims are IR!
  const auto m_nope = build_ir_rope_mask(128, 0, 32, 1000000.0f);
  TEST_CHECK(m_nope.n_ir == 128);
  for (int32_t d = 0; d < 128; ++d) {
    TEST_CHECK(m_nope.contains(d));
  }
  TEST_CHECK(!m_nope.contains(-1));
  TEST_CHECK(!m_nope.contains(128));

  // 1b. Partial RoPE (Qwen4: head_dim=256, rope_dim=64, block=4, base=1e6):
  //     All 192 NoPE dims [64..255] MUST be IR; high-freq j=0 (theta=1, span=3 >= pi/2)
  //     MUST be excluded, while low-freq j=31 (theta ~ 1e-6, span=3 < pi/2) MUST be included!
  const auto m_qwen = build_ir_rope_mask(256, 64, 4, 1000000.0f);
  TEST_CHECK(!m_qwen.contains(0));
  TEST_CHECK(!m_qwen.contains(32));
  TEST_CHECK(m_qwen.contains(31));
  TEST_CHECK(m_qwen.contains(63));
  for (int32_t d = 64; d < 256; ++d) {
    TEST_CHECK(m_qwen.contains(d));
  }
  TEST_CHECK(m_qwen.n_ir > 192 && m_qwen.n_ir < 256);

  // 1c. Exact Envelope Upper Bound Guarantee: for EVERY token x_t inside [k_min, k_max],
  //     q_IR^T x_t <= U_env(q, k_min, k_max)!
  const int32_t D = 64;
  const auto m_env = build_ir_rope_mask(D, 32, 16, 10000.0f);
  float q[D]{}, k_min[D]{}, k_max[D]{}, c_blk[D]{}, mu_h[D]{};
  for (int32_t d = 0; d < D; ++d) {
    q[d]     = (d % 2 == 0) ? (0.3f * (d % 7 - 3)) : (-0.25f * (d % 5 - 2));
    k_min[d] = -1.0f - 0.1f * (d % 4);
    k_max[d] =  1.2f + 0.1f * (d % 3);
    mu_h[d]  = 5.0f;  // Simulated massive activation offset
    c_blk[d] = mu_h[d] + 0.5f * (k_min[d] + k_max[d]);
  }
  const float u_env = score_ir_envelope_upper_host(q, k_min, k_max, m_env);
  for (int32_t s = 0; s < 16; ++s) {
    const float alpha = static_cast<float>(s) / 15.0f;
    double exact_dot = 0.0;
    for (int32_t d = 0; d < D; ++d) {
      if (!m_env.contains(d)) continue;
      const float x_d = k_min[d] * (1.0f - alpha) + k_max[d] * alpha;
      exact_dot += static_cast<double>(q[d]) * static_cast<double>(x_d);
    }
    TEST_CHECK(static_cast<double>(u_env) + 1e-4 >= exact_dot);
  }

  // 1d. Mean-centering removes massive-activation offset mu_h completely!
  float c_tilde_a[D]{}, c_tilde_b[D]{};
  float c_blk_shifted[D]{}, mu_h_shifted[D]{};
  for (int32_t d = 0; d < D; ++d) {
    mu_h_shifted[d]  = mu_h[d] + 100.0f;
    c_blk_shifted[d] = c_blk[d] + 100.0f;
  }
  normalize_ir_centered_centroid_host(c_blk, mu_h, m_env, c_tilde_a);
  normalize_ir_centered_centroid_host(c_blk_shifted, mu_h_shifted, m_env, c_tilde_b);
  double nrm2 = 0.0;
  for (int32_t d = 0; d < D; ++d) {
    TEST_CHECK(std::fabs(c_tilde_a[d] - c_tilde_b[d]) < 1e-4f);
    if (!m_env.contains(d)) TEST_CHECK(c_tilde_a[d] == 0.0f);
    nrm2 += static_cast<double>(c_tilde_a[d]) * static_cast<double>(c_tilde_a[d]);
  }
  TEST_CHECK(std::fabs(nrm2 - 1.0) < 1e-4);

  const float comb = score_ir_centered_envelope_host(q, k_min, k_max, c_blk, mu_h, m_env, 0.5f);
  TEST_CHECK(std::isfinite(comb));
}

static void test_pr_adaptive_topk() {
  using namespace strata::coherence;

  // 2a. Default OFF -> exact full k_cap (0-bit diff)
  PrTopKConfig off = PrTopKConfig::defaults();
  TEST_CHECK(!off.enabled);
  std::vector<float> sharp(256, 0.1f);
  sharp[0] = 20.0f;
  sharp[1] = 19.5f;
  const auto d_off = compute_pr_adaptive_topk_host(sharp.data(), 256, 256, off);
  TEST_CHECK(d_off.k_eff == 256);

  // 2b. Sharp needle distribution -> PR_* ~ 2 -> k_eff clamps to k_min!
  PrTopKConfig on = PrTopKConfig::defaults();
  on.enabled = true;
  on.tau     = 1.0f;
  on.gamma   = 1.5f;
  on.k_min   = 16;
  const auto d_sharp = compute_pr_adaptive_topk_host(sharp.data(), 256, 256, on);
  TEST_CHECK(d_sharp.pr_support < 5.0f);
  TEST_CHECK(d_sharp.k_eff == 16);

  // 2c. Broad flat distribution -> PR_* ~ 256 -> k_eff expands to full 256!
  std::vector<float> flat(256, 5.0f);
  const auto d_flat = compute_pr_adaptive_topk_host(flat.data(), 256, 256, on);
  TEST_CHECK(d_flat.pr_support > 250.0f);
  TEST_CHECK(d_flat.k_eff == 256);

  // 2d. Medium-width (40 high blocks out of 256) -> intermediate k_eff strictly between k_min and 256
  std::vector<float> med(256, 0.0f);
  for (int i = 0; i < 40; ++i) med[i] = 10.0f;
  const auto d_med = compute_pr_adaptive_topk_host(med.data(), 256, 256, on);
  TEST_CHECK(d_med.k_eff > 30 && d_med.k_eff < 120);

  // 2e. NaN / -inf sentinel filtering
  std::vector<float> dirty(64, -1.0e38f);
  for (int i = 0; i < 20; ++i) dirty[i] = 1.0f;
  dirty[0] = 10.0f;
  dirty[21] = NAN;
  const auto d_dirty = compute_pr_adaptive_topk_host(dirty.data(), 64, 64, on);
  TEST_CHECK(d_dirty.k_eff >= 16 && d_dirty.k_eff <= 20);
}

static void test_ir_semantic_boundary_detector() {
  using namespace strata::coherence;

  IrBoundaryConfig cfg = IrBoundaryConfig::defaults();
  cfg.enabled  = true;
  cfg.window_w = 8;
  cfg.min_seg  = 24;
  cfg.max_seg  = 200;
  cfg.z_cut    = 1.5f;

  IrBoundaryDetector det;
  det.init(cfg, 16);

  float u[16]{}, v[16]{};
  for (int d = 0; d < 8; ++d) u[d] = 1.0f;
  for (int d = 8; d < 16; ++d) v[d] = 1.0f;  // Strictly orthogonal topic!

  int semantic_cuts = 0;
  int cut_pos = -1;
  // Topic A for 60 steps (slight deterministic jitter so sigma_prev > 0)
  for (int t = 0; t < 60; ++t) {
    float k[16]{};
    for (int d = 0; d < 16; ++d) k[d] = u[d] + 0.02f * ((t + d) % 3 - 1);
    const auto dec = det.push(k);
    if (dec.cut && !dec.forced_max) ++semantic_cuts;
  }
  TEST_CHECK(semantic_cuts == 0);

  // Switch cleanly to Topic B for 40 steps -> rho_t drops near 0 -> semantic cut MUST fire!
  for (int t = 60; t < 100; ++t) {
    float k[16]{};
    for (int d = 0; d < 16; ++d) k[d] = v[d] + 0.02f * ((t + d) % 3 - 1);
    const auto dec = det.push(k);
    if (dec.cut && !dec.forced_max && cut_pos < 0) {
      cut_pos = t;
    }
  }
  TEST_CHECK(cut_pos >= 60 && cut_pos <= 76);

  // Constant topic past max_seg MUST force a max_seg cut
  det.reset();
  int forced_cuts = 0;
  for (int t = 0; t < 205; ++t) {
    const auto dec = det.push(u);
    if (dec.cut && dec.forced_max) ++forced_cuts;
  }
  TEST_CHECK(forced_cuts == 1);
}

static void test_attn_lock_vs_mirror_monitor() {
  using namespace strata::coherence;

  AttnLockMirrorConfig cfg = AttnLockMirrorConfig::defaults();
  cfg.enabled = true;

  // 4a. Genuine isolated evidence Lock: one strong asymmetric needle block at index 7
  std::vector<float> lock_scores(32, 0.2f);
  for (int i = 0; i < 32; ++i) lock_scores[i] += 0.01f * static_cast<float>(i % 5);
  lock_scores[7] = 12.0f;
  const auto v_lock = evaluate_attn_lock_mirror(lock_scores.data(), 32, cfg);
  TEST_CHECK(v_lock.is_lock);
  TEST_CHECK(!v_lock.is_mirror);
  TEST_CHECK(!v_lock.should_escalate_depth);
  TEST_CHECK(v_lock.isolation_su > 0.8f);
  TEST_CHECK(v_lock.coherence_m2 > 0.5f);

  // 4b. Self-echoing Mirror loop: symmetric repeated peaks across sequence (no single lock)
  std::vector<float> mirror_scores(32, 2.0f);
  for (int i = 0; i < 32; ++i) {
    mirror_scores[i] = 2.0f + 0.5f * std::cos(static_cast<float>(i - 15.5f) * 0.4f);
  }
  const auto v_mirror = evaluate_attn_lock_mirror(mirror_scores.data(), 32, cfg);
  TEST_CHECK(!v_mirror.is_lock);
  TEST_CHECK(v_mirror.is_mirror);
  TEST_CHECK(v_mirror.should_escalate_depth);
  TEST_CHECK(v_mirror.mirror_sym > 0.9f);

  // 4c. Explicit forward/reverse echo test
  std::vector<float> fwd(24, 1.0f);
  std::vector<float> rev(24, 1.0f);
  for (int i = 0; i < 24; i += 4) {
    fwd[i] = 3.0f;
    rev[i] = 3.0f;
  }
  const auto v_echo = evaluate_attn_lock_mirror(fwd.data(), 24, cfg, rev.data());
  TEST_CHECK(!v_echo.is_lock);
  TEST_CHECK(v_echo.is_mirror);
  TEST_CHECK(v_echo.should_escalate_depth);
}

int main() {
  test_ir_band_subspace_and_envelope();
  test_pr_adaptive_topk();
  test_ir_semantic_boundary_detector();
  test_attn_lock_vs_mirror_monitor();

  if (g_fails != 0) {
    std::fprintf(stderr, "FAILED: %d / %d checks failed\n", g_fails, g_checks);
    return 1;
  }
  std::printf("PASS: %d / %d IR coherence checks passed\n", g_checks, g_checks);
  return 0;
}
