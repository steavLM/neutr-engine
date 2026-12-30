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

static void test_ir_ortho_block_envelope_band5() {
  using namespace strata::coherence;

  // Partial-RoPE subspace: head_dim=64, rope_dim=32, block=16, base=10000 -> both M_IR and M_IR^perp non-empty!
  constexpr int32_t D = 64;
  const auto mask = build_ir_rope_mask(D, 32, 16, 10000.0f);
  TEST_CHECK(mask.n_ir > 32 && mask.n_ir < D);

  std::vector<int32_t> ir_dims;
  std::vector<int32_t> ortho_dims;
  for (int32_t d = 0; d < D; ++d) {
    if (mask.contains(d)) ir_dims.push_back(d);
    else ortho_dims.push_back(d);
  }
  TEST_CHECK(!ir_dims.empty() && !ortho_dims.empty());

  // Construct 2 * |M_IR| keys: on M_IR, each pair perturbs one IR coordinate by +/- r_ir around mu0
  // (exact L2 radius = r_ir, while axis-aligned box half-width is r_ir along EVERY IR dim -> sqrt(|M_IR|) looser!).
  // On M_IR^perp, keys rotate on a circle of exact L2 norm r_ortho.
  const int32_t n_ir   = static_cast<int32_t>(ir_dims.size());
  const int32_t n_toks = 2 * n_ir;
  const float   r_ir   = 0.5f;
  const float   r_ort  = 0.75f;
  std::vector<float> keys(static_cast<size_t>(n_toks) * D, 0.0f);
  std::vector<float> k_min(D,  1.0e30f);
  std::vector<float> k_max(D, -1.0e30f);

  for (int32_t t = 0; t < n_toks; ++t) {
    float* kt = keys.data() + static_cast<size_t>(t) * D;
    for (int32_t d : ir_dims) {
      kt[d] = 1.0f + 0.05f * static_cast<float>(d & 7);
    }
    const int32_t pert_dim = ir_dims[static_cast<size_t>(t / 2)];
    kt[pert_dim] += ((t & 1) == 0) ? r_ir : -r_ir;

    const float ang = 6.28318530718f * static_cast<float>(t) / static_cast<float>(n_toks);
    kt[ortho_dims[0]] = r_ort * std::cos(ang);
    if (ortho_dims.size() >= 2u) {
      kt[ortho_dims[1]] = r_ort * std::sin(ang);
    }

    for (int32_t d = 0; d < D; ++d) {
      if (kt[d] < k_min[d]) k_min[d] = kt[d];
      if (kt[d] > k_max[d]) k_max[d] = kt[d];
    }
  }

  IrOrthoBlockEnvelope env{};
  TEST_CHECK(build_ir_ortho_block_envelope_host(keys.data(), n_toks, mask, &env));
  TEST_CHECK(env.count == n_toks);
  TEST_CHECK(std::fabs(env.rho_ir - r_ir) < 1.0e-5f);
  TEST_CHECK(std::fabs(env.ortho_d - r_ort) < 1.0e-5f);
  for (int32_t d = 0; d < D; ++d) {
    if (!mask.contains(d)) {
      TEST_CHECK(env.mu_ir[d] == 0.0f);
    } else {
      const float expected_mu = 1.0f + 0.05f * static_cast<float>(d & 7);
      TEST_CHECK(std::fabs(env.mu_ir[d] - expected_mu) < 1.0e-5f);
    }
  }

  // Exact soundness across mixed queries and attention scales: a_lo <= Q^T k_t <= a_hi for EVERY t!
  const float scales[2] = {1.0f / std::sqrt(static_cast<float>(D)), 0.35f};
  for (int qi = 0; qi < 4; ++qi) {
    float q[D]{};
    for (int32_t d = 0; d < D; ++d) {
      q[d] = std::sin(0.31f * static_cast<float>(d + 1) + 0.7f * static_cast<float>(qi));
    }
    for (float sc : scales) {
      float a_lo = 0.0f, a_hi = 0.0f;
      TEST_CHECK(score_ir_ortho_envelope_bounds_host(q, env, mask, sc, &a_lo, &a_hi));
      TEST_CHECK(a_lo <= a_hi);
      for (int32_t t = 0; t < n_toks; ++t) {
        const float* kt = keys.data() + static_cast<size_t>(t) * D;
        double dot = 0.0;
        for (int32_t d = 0; d < D; ++d) {
          dot += static_cast<double>(q[d]) * static_cast<double>(sc) * static_cast<double>(kt[d]);
        }
        // Directed FP32 rounding guarantees ZERO-slack containment: a_lo <= dot <= a_hi!
        TEST_CHECK(static_cast<double>(a_lo) <= dot);
        TEST_CHECK(dot <= static_cast<double>(a_hi));
      }

      // Verify device-inline scalar helper matches host vector evaluator identically
      double dot_ir = 0.0, q_ir_sq = 0.0, q_perp_sq = 0.0;
      for (int32_t d = 0; d < D; ++d) {
        const double qd = static_cast<double>(q[d]) * static_cast<double>(sc);
        if (mask.contains(d)) {
          dot_ir += qd * static_cast<double>(env.mu_ir[d]);
          q_ir_sq += qd * qd;
        } else {
          q_perp_sq += qd * qd;
        }
      }
      float d_lo = 0.0f, d_hi = 0.0f;
      TEST_CHECK(score_ir_ortho_envelope_f32(
          static_cast<float>(dot_ir), static_cast<float>(std::sqrt(q_ir_sq)),
          static_cast<float>(std::sqrt(q_perp_sq)), env.rho_ir, env.ortho_d, &d_lo, &d_hi));
      TEST_CHECK(std::fabs(d_lo - a_lo) < 1.0e-4f);
      TEST_CHECK(std::fabs(d_hi - a_hi) < 1.0e-4f);
    }
  }

  // Tightness vs axis-aligned box on diagonal IR query: Band 5 L2 ball excess = sqrt(n_ir) * r_ir
  // vs axis-aligned box excess = n_ir * r_ir (dramatically tighter!).
  {
    float q_diag[D]{};
    for (int32_t d : ir_dims) q_diag[d] = 1.0f;
    float a_lo = 0.0f, a_hi = 0.0f;
    TEST_CHECK(score_ir_ortho_envelope_bounds_host(q_diag, env, mask, 1.0f, &a_lo, &a_hi));
    const float u_box = score_ir_envelope_upper_host(q_diag, k_min.data(), k_max.data(), mask);
    TEST_CHECK(a_hi < u_box - 5.0f);  // sqrt(n_ir)*0.5 (~3.5) vs n_ir*0.5 (~24)
  }

  // Exact 3D directed-rounding regression test (zero slack!):
  //   keys[0] = (1, 1, 2^-12), q = (2^24, 2^24, 4096), attn_scale = 1.0
  //   Exact dot = 2^25 + 1 = 33554433.0. Under RN truncation, float(33554433.0) == 33554432.0f < 33554433.0!
  //   Directed outward rounding MUST certify a_lo <= exact_dot <= a_hi with ZERO slack!
  {
    IrSubspaceMask mask3{};
    mask3.head_dim = 3;
    mask3.words[0] = (1u << 0) | (1u << 1);  // dims {0, 1} in M_IR; dim {2} in M_IR^perp
    mask3.n_ir     = 2;

    const float key3[3] = {1.0f, 1.0f, 1.0f / 4096.0f};
    const float q3[3]   = {16777216.0f, 16777216.0f, 4096.0f};
    const double exact_dot = static_cast<double>(q3[0]) * static_cast<double>(key3[0]) +
                             static_cast<double>(q3[1]) * static_cast<double>(key3[1]) +
                             static_cast<double>(q3[2]) * static_cast<double>(key3[2]);
    TEST_CHECK(exact_dot == 33554433.0);

    IrOrthoBlockEnvelope env3{};
    TEST_CHECK(build_ir_ortho_block_envelope_host(key3, 1, mask3, &env3));
    float a_lo3 = 0.0f, a_hi3 = 0.0f;
    TEST_CHECK(score_ir_ortho_envelope_bounds_host(q3, env3, mask3, 1.0f, &a_lo3, &a_hi3));
    TEST_CHECK(static_cast<double>(a_lo3) <= exact_dot);
    TEST_CHECK(exact_dot <= static_cast<double>(a_hi3));
    TEST_CHECK(a_hi3 > 33554432.0f);

    // Same counterexample through device-inline scalar score_ir_ortho_envelope_f32 (ZERO slack!)
    float d_lo3 = 0.0f, d_hi3 = 0.0f;
    const float dot_ir3 = 33554432.0f;
    const float n_q_ir3 = static_cast<float>(std::sqrt(2.0) * 16777216.0);
    TEST_CHECK(score_ir_ortho_envelope_f32(dot_ir3, n_q_ir3, 4096.0f, env3.rho_ir, env3.ortho_d, &d_lo3, &d_hi3));
    TEST_CHECK(static_cast<double>(d_lo3) <= exact_dot);
    TEST_CHECK(exact_dot <= static_cast<double>(d_hi3));

    // Also test symmetric 2-key IR-only split where rho_ir = 2^-12 (exact_dots = 33554433.0 and 33554431.0)
    IrSubspaceMask mask3_all{};
    mask3_all.head_dim = 3;
    mask3_all.words[0] = (1u << 0) | (1u << 1) | (1u << 2);
    mask3_all.n_ir     = 3;
    const float keys3_pair[6] = {1.0f, 1.0f, 1.0f / 4096.0f, 1.0f, 1.0f, -1.0f / 4096.0f};
    IrOrthoBlockEnvelope env3_all{};
    TEST_CHECK(build_ir_ortho_block_envelope_host(keys3_pair, 2, mask3_all, &env3_all));
    float lo_all = 0.0f, hi_all = 0.0f;
    TEST_CHECK(score_ir_ortho_envelope_bounds_host(q3, env3_all, mask3_all, 1.0f, &lo_all, &hi_all));
    TEST_CHECK(static_cast<double>(lo_all) <= 33554431.0);
    TEST_CHECK(33554433.0 <= static_cast<double>(hi_all));
  }

  // Fail-closed checks on NaN / Inf / negative norms
  {
    float a_lo = 0.0f, a_hi = 0.0f;
    TEST_CHECK(!score_ir_ortho_envelope_f32(NAN, 1.0f, 1.0f, 0.5f, 0.5f, &a_lo, &a_hi));
    TEST_CHECK(!score_ir_ortho_envelope_f32(1.0f, -0.1f, 1.0f, 0.5f, 0.5f, &a_lo, &a_hi));
    TEST_CHECK(!score_ir_ortho_envelope_f32(1.0f, 1.0f, 1.0f, -0.5f, 0.5f, &a_lo, &a_hi));
    TEST_CHECK(!score_ir_ortho_envelope_f32(1.0f, 1.0f, 1.0f, 0.5f, INFINITY, &a_lo, &a_hi));
    TEST_CHECK(a_lo <= -1.0e29f && a_hi >= 1.0e29f);

    std::vector<float> bad_keys = keys;
    bad_keys[3] = NAN;
    IrOrthoBlockEnvelope bad_env{};
    TEST_CHECK(!build_ir_ortho_block_envelope_host(bad_keys.data(), n_toks, mask, &bad_env));
    TEST_CHECK(bad_env.count == 0);
    TEST_CHECK(!score_ir_ortho_envelope_bounds_host(keys.data(), bad_env, mask, 1.0f, &a_lo, &a_hi));

    float bad_q[D]{};
    bad_q[0] = INFINITY;
    TEST_CHECK(!score_ir_ortho_envelope_bounds_host(bad_q, env, mask, 1.0f, &a_lo, &a_hi));
  }
}

static void test_ir_boundary_local_min_snap_band2() {
  using namespace strata::coherence;

  constexpr int32_t N = 120;
  constexpr int32_t D = 16;
  std::vector<float> keys(static_cast<size_t>(N) * D, 0.0f);
  // Topic A on [0..59], orthogonal Topic B on [60..119] -> true cosine minimum at x = 60 (rho_bar = 0.0)
  for (int32_t t = 0; t < N; ++t) {
    float* kt = keys.data() + static_cast<size_t>(t) * D;
    if (t < 60) {
      for (int32_t d = 0; d < 8; ++d) kt[d] = 1.0f;
    } else {
      for (int32_t d = 8; d < 16; ++d) kt[d] = 1.0f;
    }
  }

  // Late streaming cut at 65 snaps directly to exact boundary 60
  float best_rho = 1.0f;
  const int32_t snapped_late = refine_ir_boundary_cut_local_min_host(
      keys.data(), N, D, /*cut_idx=*/65, /*min_idx=*/20, /*max_idx=*/100,
      /*window_w=*/8, /*snap_radius=*/8, /*hysteresis=*/1.0e-4f, &best_rho);
  TEST_CHECK(snapped_late == 60);
  TEST_CHECK(std::fabs(best_rho) < 1.0e-5f);

  // Early cut at 56 also snaps to exact boundary 60
  const int32_t snapped_early = refine_ir_boundary_cut_local_min_host(
      keys.data(), N, D, /*cut_idx=*/56, /*min_idx=*/20, /*max_idx=*/100,
      /*window_w=*/8, /*snap_radius=*/8, /*hysteresis=*/1.0e-4f);
  TEST_CHECK(snapped_early == 60);

  // Respects [min_idx, max_idx] clamp: min_idx=62 stops at 62 even though 60 is within snap_radius
  const int32_t snapped_clamped = refine_ir_boundary_cut_local_min_host(
      keys.data(), N, D, /*cut_idx=*/65, /*min_idx=*/62, /*max_idx=*/100,
      /*window_w=*/8, /*snap_radius=*/8, /*hysteresis=*/1.0e-4f);
  TEST_CHECK(snapped_clamped == 62);

  // Hysteresis prevents jitter on a nearly-constant plateau (improvement < hysteresis -> keep cut_idx!)
  std::vector<float> flat_keys(static_cast<size_t>(N) * D, 0.0f);
  for (int32_t t = 0; t < N; ++t) {
    flat_keys[static_cast<size_t>(t) * D + 0] = 1.0f;
    // Tiny perturbation at t=60 creates a ~5e-5 dip in cosine (< 1e-3 hysteresis, > 1e-6 hysteresis)
    flat_keys[static_cast<size_t>(t) * D + 1] = (t >= 60) ? 0.01f : 0.0f;
  }
  const int32_t kept_hyst = refine_ir_boundary_cut_local_min_host(
      flat_keys.data(), N, D, /*cut_idx=*/63, /*min_idx=*/20, /*max_idx=*/100,
      /*window_w=*/8, /*snap_radius=*/6, /*hysteresis=*/1.0e-3f);
  TEST_CHECK(kept_hyst == 63);
  const int32_t snapped_tight_hyst = refine_ir_boundary_cut_local_min_host(
      flat_keys.data(), N, D, /*cut_idx=*/63, /*min_idx=*/20, /*max_idx=*/100,
      /*window_w=*/8, /*snap_radius=*/6, /*hysteresis=*/1.0e-6f);
  TEST_CHECK(snapped_tight_hyst == 60);

  // Fail-safe on NaN key inside cut_idx window or invalid bounds -> returns cut_idx unchanged
  std::vector<float> nan_keys = keys;
  nan_keys[static_cast<size_t>(64) * D + 0] = NAN;
  TEST_CHECK(refine_ir_boundary_cut_local_min_host(
                 nan_keys.data(), N, D, 65, 20, 100, 8, 8, 1.0e-4f) == 65);
  TEST_CHECK(refine_ir_boundary_cut_local_min_host(
                 keys.data(), N, D, 4, 0, 100, 8, 8, 1.0e-4f) == 4);
}

int main() {
  test_ir_band_subspace_and_envelope();
  test_pr_adaptive_topk();
  test_ir_semantic_boundary_detector();
  test_attn_lock_vs_mirror_monitor();
  test_ir_ortho_block_envelope_band5();
  test_ir_boundary_local_min_snap_band2();

  if (g_fails != 0) {
    std::fprintf(stderr, "FAILED: %d / %d checks failed\n", g_fails, g_checks);
    return 1;
  }
  std::printf("PASS: %d / %d IR coherence checks passed\n", g_checks, g_checks);
  return 0;
}
