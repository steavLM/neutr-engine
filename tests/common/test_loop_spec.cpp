// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Exhaustive mathematical verification suite for neutr_loop_spec.hpp
// Compiles cleanly under:
//   clang++ -O2 -std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined \
//     -Iengines/common \
//     tests/common/test_loop_spec.cpp -o /tmp/test_loop_spec_2026

#include "neutr_loop_spec.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace neutr::loopspec;

static int g_tests_passed = 0;

#define CHECK(cond, msg)                                                                  \
  do {                                                                                    \
    if (!(cond)) {                                                                        \
      std::cerr << "[FAIL] " << __func__ << ":" << __LINE__ << " — " << (msg) << "\n";   \
      std::exit(1);                                                                       \
    }                                                                                     \
  } while (0)

#define CHECK_NEAR(a, b, tol, msg)                                                        \
  do {                                                                                    \
    const double _va = (a);                                                               \
    const double _vb = (b);                                                               \
    if (!std::isfinite(_va) || !std::isfinite(_vb) || std::abs(_va - _vb) > (tol)) {      \
      std::cerr << "[FAIL] " << __func__ << ":" << __LINE__ << " — " << (msg)             \
                << " (got=" << _va << ", expected=" << _vb << ", tol=" << (tol) << ")\n"; \
      std::exit(1);                                                                       \
    }                                                                                     \
  } while (0)

// ============================================================================
// Test 1: U-Loop + EARS (arXiv:2612.41726)
// ============================================================================
static void test_uloop_and_ears() {
  // 1A. Verify exact schedule enumeration on Qwen4 40-layer architecture (W=4, K=3 -> 16 schedules)
  ULoopConfig cfg40;
  cfg40.num_layers = 40;
  cfg40.core_start = 18;
  cfg40.core_end = 21;  // W = 4
  cfg40.num_iterations = 3;
  cfg40.max_extra_layer_calls = 8;
  cfg40.entropy_threshold = 0.5;

  const auto scheds_k3 = enumerate_uloop_schedules(cfg40);
  CHECK(scheds_k3.size() == 16, "W=4, K=3, B_max=8 must yield 16 feasible schedules");

  // Paper exact test: K=4, W=4, exact budget B(pi)=9 => exactly 10 feasible schedules
  ULoopConfig cfg_k4 = cfg40;
  cfg_k4.num_iterations = 4;
  cfg_k4.max_extra_layer_calls = 9;
  cfg_k4.exact_budget_only = true;
  const auto scheds_k4_b9 = enumerate_uloop_schedules(cfg_k4);
  CHECK(scheds_k4_b9.size() == 10, "W=4, K=4, exact B=9 must yield exactly 10 feasible schedules");
  for (const auto& s : scheds_k4_b9) {
    CHECK(s.extra_layer_calls() == 9, "Every K=4 exact-budget schedule must have B(pi)=9");
    CHECK(s.total_layer_calls() == 49, "Qwen4 L=40 + B=9 must equal 49 calls");
  }

  // Verify W4[1,4] geometry, pattern, savings (37.5%), and Eq. (10) generation layer calls
  ULoopSchedule w4_1_4{40, 18, 21, {1, 4}};
  CHECK(w4_1_4.label() == "W4[1,4]", "Schedule label must be W4[1,4]");
  CHECK(w4_1_4.pattern() == ULoopPattern::Expanding, "W4[1,4] recurrent passes [1,4] must classify as expanding");
  // Verify all 7 ULoopPattern classifications are cleanly reachable over recurrent pass widths
  CHECK((ULoopSchedule{40, 18, 21, {}}).pattern() == ULoopPattern::Backbone, "Empty widths -> backbone");
  CHECK((ULoopSchedule{40, 18, 21, {4, 4}}).pattern() == ULoopPattern::Uniform, "W4[4,4] -> uniform");
  CHECK((ULoopSchedule{40, 18, 21, {3, 2, 1}}).pattern() == ULoopPattern::Contracting, "W4[3,2,1] -> contracting");
  CHECK((ULoopSchedule{40, 18, 21, {1, 2, 4}}).pattern() == ULoopPattern::Expanding, "W4[1,2,4] -> expanding");
  CHECK((ULoopSchedule{40, 18, 21, {3, 1, 4}}).pattern() == ULoopPattern::ContractThenExpand, "W4[3,1,4] -> contract_then_expand");
  CHECK((ULoopSchedule{40, 18, 21, {1, 4, 2}}).pattern() == ULoopPattern::ExpandThenContract, "W4[1,4,2] -> expand_then_contract");
  CHECK((ULoopSchedule{40, 18, 21, {1, 4, 1, 4}}).pattern() == ULoopPattern::NonMonotonic, "W4[1,4,1,4] -> non_monotonic");
  CHECK(w4_1_4.extra_layer_calls() == 5, "W4[1,4] B(pi) = 5");
  CHECK(w4_1_4.total_layer_calls() == 45, "W4[1,4] C(pi) = 45 on L=40");
  CHECK_NEAR(w4_1_4.savings_vs_uniform(), 0.375, 1e-12, "W4[1,4] saves exactly 37.5% extra calls");
  CHECK(w4_1_4.span_for_iteration(0) == std::make_pair(18, 21), "Iter 1 span [18,21]");
  CHECK(w4_1_4.span_for_iteration(1) == std::make_pair(21, 21), "Iter 2 span [21,21]");
  CHECK(w4_1_4.span_for_iteration(2) == std::make_pair(18, 21), "Iter 3 span [18,21]");
  CHECK(w4_1_4.generation_layer_calls(100, 50) == 40 * 99 + 50 * 45, "Eq. (10) exact layer calls");

  // 1B. Verify Anchored Re-entry (Eq. 5-6) and Coda input (Eq. 7) exact math
  std::vector<double> x0 = {1.0, -0.5, 0.25, 2.0};
  auto layer_fn = [](int l, const std::vector<double>& h) {
    std::vector<double> out(h.size());
    const double s = 0.02 * (static_cast<double>(l % 5) - 2.0);
    for (size_t i = 0; i < h.size(); ++i) out[i] = h[i] + s * std::tanh(h[i] + 0.1 * static_cast<double>(i));
    return out;
  };
  const auto trace = execute_uloop_forward(w4_1_4, x0, layer_fn);
  CHECK(trace.executed_layer_calls == 45, "Executed layer calls must match C(pi)=45");
  CHECK(trace.persistent_kv_layers == 40, "Persistent KV layers must stay invariant at L=40");
  CHECK(trace.reentry_deviation_norms.size() == 2, "K=3 has 2 recurrent re-entries");
  for (size_t i = 0; i < trace.reentry_deviation_norms.size(); ++i) {
    CHECK_NEAR(trace.reentry_deviation_norms[i], trace.expected_deviation_norms[i], 1e-12,
               "Eq. (6) anchored re-entry deviation identity ||h^(r)-h^(1)|| = eta*||y_{r-1}-h^(1)||");
  }

  // 1C. Verify EARS picks the true best U-Loop schedule (W4[1,4]) under fixed budget B_max=6
  // even when another schedule is uncalibrated (over-sharp logits) or better only on low-entropy tokens!
  ULoopConfig cfg_sel = cfg40;
  cfg_sel.max_extra_layer_calls = 6;  // Excludes W4[4,4] (B=8), includes W4[1,4] (B=5)
  const auto feasible_scheds = enumerate_uloop_schedules(cfg_sel);
  CHECK(feasible_scheds.size() == 13, "W=4, K=3, B_max=6 must have 13 feasible schedules");

  std::mt19937_64 rng(20261225ULL);
  std::normal_distribution<double> noise(0.0, 0.15);
  constexpr int V = 8;

  // Build synthetic trajectories: half low-entropy (H < 0.2), half high-entropy (H > 1.2)
  auto make_split = [&](int n_trajs, int len,
                        const std::function<std::vector<double>(int, bool, int, const std::vector<double>&)>& tweak,
                        const std::vector<EARSTrajectory>* ref_base) {
    std::vector<EARSTrajectory> trajs;
    trajs.reserve(static_cast<size_t>(n_trajs));
    for (int i = 0; i < n_trajs; ++i) {
      EARSTrajectory tr;
      tr.positions.reserve(static_cast<size_t>(len));
      for (int t = 0; t < len; ++t) {
        const bool high_ent = (t % 2 == 1);
        const int tgt = (i + t) % V;
        std::vector<double> base_logits;
        if (ref_base != nullptr) {
          base_logits = (*ref_base)[static_cast<size_t>(i)].positions[static_cast<size_t>(t)].logits;
        } else {
          base_logits.assign(V, 0.0);
          if (high_ent) {
            // Backbone has high entropy (~1.6 nats): modest logit on target and runner-up
            for (int c = 0; c < V; ++c) base_logits[static_cast<size_t>(c)] = noise(rng);
            base_logits[static_cast<size_t>(tgt)] += 0.9;
            base_logits[static_cast<size_t>((tgt + 1) % V)] += 0.85;
          } else {
            // Low entropy (~0.08 nats): backbone already super confident
            for (int c = 0; c < V; ++c) base_logits[static_cast<size_t>(c)] = -3.0 + noise(rng);
            base_logits[static_cast<size_t>(tgt)] = 2.5;
          }
        }
        tr.positions.push_back(EARSTokenPosition{tgt, tweak(tgt, high_ent, t, base_logits)});
      }
      trajs.push_back(std::move(tr));
    }
    return trajs;
  };

  auto id_tweak = [](int, bool, int, const std::vector<double>& z) { return z; };
  EARSCandidateData backbone;
  backbone.schedule = ULoopSchedule{40, 18, 21, {}};
  backbone.cal_trajectories = make_split(12, 20, id_tweak, nullptr);
  backbone.sel_trajectories = make_split(24, 20, id_tweak, nullptr);
  backbone.held_trajectories = make_split(24, 20, id_tweak, nullptr);

  // Include ALL 16 schedules (3 infeasible with B > 6, including W4[4,4] given artificially high gain
  // to verify EARS strictly enforces the B_max=6 budget!)
  std::vector<EARSCandidateData> candidates;
  for (const auto& s : scheds_k3) {
    EARSCandidateData cd;
    cd.schedule = s;
    // True high-entropy gain peaks at W4[1,4] among feasible schedules; W4[4,4] is infeasible (B=8 > 6).
    // W4[1,4] also has logit temperature scale 2.0 (uncalibrated!) to verify EARS temperature calibration!
    double hi_boost = 0.1 * static_cast<double>(s.widths[1]) - 0.05 * static_cast<double>(s.widths[0]);
    double lo_boost = 0.0;
    double logit_scale = 1.0;
    if (s.label() == "W4[1,4]") {
      hi_boost = 1.45;
      logit_scale = 2.2;  // Needs temperature T ~ 2.2 calibration to reveal true calibrated gain!
    } else if (s.label() == "W4[4,1]") {
      // Decoy: huge boost on LOW-entropy tokens, tiny gain on high-entropy tokens
      hi_boost = 0.05;
      lo_boost = 3.0;
    } else if (s.label() == "W4[4,4]") {
      hi_boost = 2.5;  // Higher gain, but INFEASIBLE under B_max = 6!
    }
    auto sched_tweak = [=](int tgt, bool high_ent, int, const std::vector<double>& base_z) {
      std::vector<double> z = base_z;
      if (high_ent) z[static_cast<size_t>(tgt)] += hi_boost;
      else z[static_cast<size_t>(tgt)] += lo_boost;
      for (double& v : z) v *= logit_scale;
      return z;
    };
    cd.cal_trajectories = make_split(12, 20, sched_tweak, &backbone.cal_trajectories);
    cd.sel_trajectories = make_split(24, 20, sched_tweak, &backbone.sel_trajectories);
    cd.held_trajectories = make_split(24, 20, sched_tweak, &backbone.held_trajectories);
    candidates.push_back(std::move(cd));
  }

  const auto receipt = select_uloop_schedule_ears(cfg_sel, backbone, candidates);
  CHECK(receipt.selected_schedule.label() == "W4[1,4]",
        "EARS must select true best feasible schedule W4[1,4] over uncalibrated/low-entropy decoys and infeasible W4[4,4]");
  CHECK(receipt.selected_ears_gain > 0.10, "W4[1,4] must yield substantial calibrated high-entropy gain");
  CHECK(receipt.cross_split_spearman_rho > 0.90, "Cross-split Spearman correlation must exceed 0.90");
  CHECK(receipt.masked_sel_positions < receipt.total_sel_positions, "Entropy mask must filter low-entropy tokens");

  // Verify zero-dependency JSON receipt serialization
  const std::string receipt_str = receipt.to_json_string();
  CHECK(receipt_str.find("\"selected_schedule\":{\"label\":\"W4[1,4]\"") != std::string::npos,
        "U-Loop EARS JSON receipt must serialize selected_schedule cleanly");

  std::cout << "[PASS] Test 1: U-Loop + EARS (selected=" << receipt.selected_schedule.label()
            << ", gain=" << receipt.selected_ears_gain
            << ", rho=" << receipt.cross_split_spearman_rho << ")\n";
  ++g_tests_passed;
}

// ============================================================================
// Test 2: LatentLoop Asymmetric Compute Allocator (arXiv:2610.19975)
// ============================================================================
static void test_latentloop_asymmetric_allocator() {
  // 2A. Verify strictly increasing asymmetric residual scales alpha_1 < alpha_2 <= ...
  const auto s2 = latentloop_asymmetric_scales(2);
  CHECK(s2.size() == 2 && s2[0] == 0.25 && s2[1] == 1.0, "2-visit optimal fixed scales (0.25, 1.0)");
  const auto s4 = latentloop_asymmetric_scales(4);
  CHECK(s4.size() == 4 && s4[0] < s4[1] && s4[1] < s4[2] && s4[2] < s4[3],
        "4-visit residual scales must be strictly increasing");

  // 2B. Verify exact causal alignment of Mean Encoder (Eq. 3) + Scaled Decoder Writeback (Eq. 4)
  // For k=2, T=6:
  //   - Latent j=0 averages H[0], H[1]; writes w0*Delta[0] to pos 1, w1*Delta[0] to pos 2
  //   - Latent j=1 averages H[2], H[3]; writes w0*Delta[1] to pos 3, w1*Delta[1] to pos 4
  //   - Latent j=2 averages H[4], H[5]; writes w0*Delta[2] to pos 5 (pos 6 out of bounds)
  //   - Position 0 MUST receive ZERO writeback (strict causality!)
  constexpr size_t T = 6, D = 4;
  Matrix H(T, D, 0.0);
  for (size_t t = 0; t < T; ++t) {
    for (size_t c = 0; c < D; ++c) H(t, c) = static_cast<double>((t + 1) * 10 + c);
  }
  const Matrix Z = latentloop_encode_mean(H, 2);
  CHECK(Z.rows == 3 && Z.cols == D, "k=2 compresses T=6 to l=3");
  for (size_t c = 0; c < D; ++c) {
    CHECK_NEAR(Z(0, c), 0.5 * (H(0, c) + H(1, c)), 1e-12, "Mean encoder Eq. (3) pair 0");
    CHECK_NEAR(Z(1, c), 0.5 * (H(2, c) + H(3, c)), 1e-12, "Mean encoder Eq. (3) pair 1");
  }
  // Verify causal conv initialized to 0.5 reproduces mean encoder identically
  const std::vector<std::vector<double>> conv_mean_w(2, std::vector<double>(D, 0.5));
  const Matrix Z_conv = latentloop_encode_causal_conv(H, 2, conv_mean_w);
  for (size_t i = 0; i < Z.data.size(); ++i) {
    CHECK_NEAR(Z_conv.data[i], Z.data[i], 1e-12, "Causal conv with a_r=0.5 equals mean encoder");
  }

  // Scaled decoder with paper learned means w_0 = 0.199 > w_1 = 0.160 (Sec. 4.5 Fig. 6)
  std::vector<std::vector<double>> w_sd = {std::vector<double>(D, 0.199), std::vector<double>(D, 0.160)};
  Matrix Delta(3, D, 1.0);
  for (size_t j = 0; j < 3; ++j) {
    for (size_t c = 0; c < D; ++c) Delta(j, c) = static_cast<double>(j + 1);
  }
  const Matrix dec = latentloop_decode_writeback(Delta, T, 2, w_sd);
  for (size_t c = 0; c < D; ++c) {
    CHECK_NEAR(dec(0, c), 0.0, 1e-15, "Token 0 must receive zero latent writeback");
    CHECK_NEAR(dec(1, c), 0.199 * 1.0, 1e-12, "Receiver 2j (pos 1) gets w_0 * Delta_0");
    CHECK_NEAR(dec(2, c), 0.160 * 1.0, 1e-12, "Receiver 2j+1 (pos 2) gets w_1 * Delta_0");
    CHECK_NEAR(dec(3, c), 0.199 * 2.0, 1e-12, "Receiver 2j (pos 3) gets w_0 * Delta_1");
    CHECK_NEAR(dec(4, c), 0.160 * 2.0, 1e-12, "Receiver 2j+1 (pos 4) gets w_1 * Delta_1");
    CHECK_NEAR(dec(5, c), 0.199 * 3.0, 1e-12, "Receiver 2j (pos 5) gets w_0 * Delta_2");
  }
  // Verify strict zero future leakage: perturbing H[4..5] cannot change dec[0..4]!
  Matrix H_pert = H;
  H_pert(4, 0) += 1000.0;
  H_pert(5, 0) -= 500.0;
  auto f1 = [](const Matrix& X) {
    Matrix Y = X;
    for (double& v : Y.data) v = 1.5 * v;
    return Y;
  };
  auto f2 = [](const Matrix& X) { return X; };
  const Matrix Y_orig = execute_latentloop_middle(H, 2, w_sd, f1, f2);
  const Matrix Y_pert = execute_latentloop_middle(H_pert, 2, w_sd, f1, f2);
  for (size_t t = 0; t < 4; ++t) {
    for (size_t c = 0; c < D; ++c) {
      CHECK_NEAR(Y_orig(t, c), Y_pert(t, c), 1e-12, "Strict causality: future tokens never leak backward");
    }
  }

  // 2C. Verify 4-step matched-budget allocation on LatentLoop 3B reference tier (Table 6)!
  MoEArchSpec base_3b;
  base_3b.num_layers = 16;
  base_3b.entry_layers = 4;
  base_3b.middle_layers = 8;
  base_3b.exit_layers = 4;
  base_3b.num_visits = 1;
  base_3b.d_model = 1408;
  base_3b.d_expert = 704;
  base_3b.d_head = 176;
  base_3b.n_q_heads = 8;
  base_3b.n_kv_heads = 2;
  base_3b.stored_experts = 64;
  base_3b.active_experts = 8;
  base_3b.seq_len = 4096;
  base_3b.vocab_size = 32000;

  const auto ll_3b = allocate_latentloop_matched_budget(
      base_3b, LatentLoopStrategy::SequenceCompression, 2, 2, true, 40000);
  // Must match Table 6 closely (d_h = 140, wider d > MoE Loop's 1184, deviations < 1.5%!)
  CHECK(ll_3b.allocated.d_head == 140, "3B LatentLoop matched d_head must be 140 (Table 6)");
  CHECK(ll_3b.allocated.d_model > 1200 && ll_3b.allocated.d_model < 1360,
        "3B LatentLoop reallocates saved first-visit FLOPs to wider model width (~1296)");
  CHECK(ll_3b.allocated.stored_experts > base_3b.stored_experts,
        "Looped MoE sharing allocates saved params to larger expert pool (~75 vs 64)");
  CHECK(std::abs(ll_3b.delta_backbone_params_pct) < 1.0, "Backbone params matched within 1%");
  CHECK(std::abs(ll_3b.delta_kv_bytes_pct) < 1.0, "KV cache matched within 1%");
  CHECK(std::abs(ll_3b.delta_step_flops_pct) < 1.5, "Step FLOPs matched tightly");
  CHECK(std::abs(ll_3b.delta_total_train_flops_pct) < 0.05, "Total training FLOPs matched within 0.05%");

  // Also test ReducedActiveExperts mode (e.g. Qwen4 40-layer MoE: 4 early experts vs 8 final)
  const auto exp_alloc = allocate_latentloop_matched_budget(
      base_3b, LatentLoopStrategy::ReducedActiveExperts, 2, 1, false, 40000);
  CHECK(exp_alloc.allocated.first_visit_active_experts == 4 &&
            exp_alloc.allocated.active_experts == 8,
        "ReducedActiveExperts assigns 4 active experts on visit 1 vs 8 on final visit");
  CHECK(std::abs(exp_alloc.delta_total_train_flops_pct) < 0.05, "Total FLOPs matched under ReducedActiveExperts");

  // Verify power-law compute-optimal frontier minimizer (Eq. 5)
  PowerLawScalingCurve curve;
  const double C = 1.85e20;
  auto [F_opt, D_opt, L_opt] = curve.compute_optimal_point(C);
  CHECK_NEAR(F_opt * D_opt, C, C * 1e-12, "Compute-optimal point satisfies F * D == C");
  CHECK(L_opt < curve.predict_nll(F_opt * 1.5, C / (F_opt * 1.5)) &&
            L_opt < curve.predict_nll(F_opt * 0.6, C / (F_opt * 0.6)),
        "Analytical compute-optimal point strictly minimizes power-law NLL");

  std::cout << "[PASS] Test 2: LatentLoop (3B d=" << ll_3b.allocated.d_model
            << ", d_h=" << ll_3b.allocated.d_head << ", E=" << ll_3b.allocated.stored_experts
            << ", dP=" << ll_3b.delta_backbone_params_pct << "%, dKV=" << ll_3b.delta_kv_bytes_pct
            << "%, dC=" << ll_3b.delta_total_train_flops_pct << "%)\n";
  ++g_tests_passed;
}

// ============================================================================
// Test 3: LoopKV Exact DP Planner & Bit-Plane Selective V Fetch (arXiv:2611.04137)
// ============================================================================
static void test_loopkv_dp_and_v_fetch() {
  // 3A. Ouro-1.4B geometry (T=4, L=24, H=16, D=128) => KIVI-4 = 240 KiB/tok
  LoopKVByteModel ouro;
  ouro.num_loops = 4;
  ouro.num_layers = 24;
  ouro.n_kv_heads = 16;
  ouro.head_dim = 128;
  ouro.group_size = 32;
  CHECK_NEAR(ouro.bytes_per_cell_int4() / 1024.0, 2.5, 1e-12, "INT4 cell = 2.5 KiB");
  CHECK_NEAR(ouro.bytes_per_cell_int2() / 1024.0, 1.5, 1e-12, "INT2 cell = 1.5 KiB");
  CHECK_NEAR(ouro.uniform_kivi4_stored_kib(), 240.0, 1e-12, "Uniform KIVI-4 = 240 KiB");

  // Realistic LoopKV sensitivity profile following P1 & P2 (Sec. 2.4 & App. E):
  //   - Middle layers {7, 8, 10, 11} are 4.9x more sensitive to INT2
  //   - Loop 0 (loop 1 in 1-indexed) is most sensitive, loop 2 (loop 3) tolerates sharing (0.69x KL_share total)
  std::vector<LoopKVCellProfile> prof;
  for (int t = 0; t < 4; ++t) {
    for (int l = 0; l < 24; ++l) {
      LoopKVCellProfile c;
      c.loop_idx = t;
      c.layer_idx = l;
      const bool hot_mid = (l == 7 || l == 8 || l == 10 || l == 11);
      const bool edge_layer = (l < 6 || l >= 18);
      const double layer_mult = hot_mid ? 4.9 : (edge_layer ? 0.35 : 1.0);
      const double loop_mult = (t == 0) ? 3.0 : (t == 1 ? 1.6 : (t == 2 ? 1.0 : 1.2));
      c.damage_int4 = 0.004 * layer_mult * loop_mult;
      c.damage_int2 = 0.045 * layer_mult * loop_mult;
      // P2: Loop 0 sharing is prohibitive, loop 1 moderate in a few layers, loop 2 cheap in most layers
      if (t == 0) {
        c.damage_share = 25.0 * layer_mult;
      } else if (t == 1) {
        c.damage_share = (l >= 18) ? 0.032 : 0.45 * layer_mult;
      } else if (t == 2) {
        c.damage_share = hot_mid ? 0.08 : 0.022;
      } else {
        c.damage_share = 0.0;
      }
      prof.push_back(c);
    }
  }

  // LoopKV-M: storage budget M_max = 156 KiB (strictly >= 35% savings vs 240 KiB KIVI-4!), D_max = 2.0
  const auto plan_m = solve_loopkv_knapsack_dp(ouro, prof, /*max_damage=*/2.0, /*max_stored_kib=*/156.0);
  CHECK(plan_m.feasible, "LoopKV-M DP plan must be feasible");
  CHECK(plan_m.total_damage <= 2.0 + 1e-9, "LoopKV-M must strictly satisfy additive damage budget");
  CHECK(plan_m.total_stored_kib <= 156.0 + 1e-9, "LoopKV-M must strictly satisfy storage budget");
  CHECK(plan_m.memory_savings_vs_kivi4 >= 0.35, "LoopKV-M must beat uniform KIVI-4 by >= 35% KV memory");
  CHECK(plan_m.count_share >= 20, "LoopKV-M must exploit per-cell sharing in late loops");
  CHECK(plan_m.total_read_kib < 240.0, "LoopKV-M must also reduce memory reads below KIVI-4");

  // Verify Loop 0 has ZERO shared cells (P2) and sensitive middle layers in Loop 0 stay INT4 (P1)
  for (int l = 0; l < 24; ++l) {
    CHECK(plan_m.mode_at(0, l) != LoopKVMode::ShareFinalLoop, "Loop 0 must never share final loop");
  }
  CHECK(plan_m.mode_at(0, 7) == LoopKVMode::Int4 && plan_m.mode_at(0, 8) == LoopKVMode::Int4,
        "Sensitive middle layers in loop 0 must remain INT4");

  // Verify LoopKV-R (unconstrained storage, tighter damage budget 1.19) shares 0 cells and minimizes reads
  const auto plan_r = solve_loopkv_knapsack_dp(ouro, prof, /*max_damage=*/1.19);
  CHECK(plan_r.feasible && plan_r.count_share == 0 && plan_r.total_read_kib < 240.0,
        "LoopKV-R (read-optimized, no storage cap) must share 0 cells and minimize reads");

  // Also test on Qwen4 40-layer geometry (T=4, L=40 -> 120 free cells) to verify scalability & >=35% savings
  LoopKVByteModel qwen4_kv;
  qwen4_kv.num_loops = 4;
  qwen4_kv.num_layers = 40;
  qwen4_kv.n_kv_heads = 8;
  qwen4_kv.head_dim = 128;
  std::vector<LoopKVCellProfile> prof40;
  for (int t = 0; t < 4; ++t) {
    for (int l = 0; l < 40; ++l) {
      LoopKVCellProfile c{t, l, 0.002, (l >= 14 && l <= 24 ? 0.12 : 0.015) * (t == 0 ? 2.5 : 1.0),
                          (t == 0 ? 15.0 : (t == 1 ? (l >= 30 ? 0.02 : 0.4) : 0.015))};
      prof40.push_back(c);
    }
  }
  const double q4_m_budget = qwen4_kv.uniform_kivi4_stored_kib() * 0.64;  // 36% savings target
  const auto plan40 = solve_loopkv_knapsack_dp(qwen4_kv, prof40, 2.5, q4_m_budget);
  CHECK(plan40.feasible && plan40.memory_savings_vs_kivi4 >= 0.35,
        "LoopKV DP must scale to 40-layer Qwen4 and achieve >= 35% KV memory savings");

  // 3B. Two-stage high-2-bit / selective-low-2-bit V fetch simulator + Proposition 1 verification
  std::mt19937_64 rng(261104137ULL);
  std::normal_distribution<double> nd(0.0, 1.0);
  constexpr size_t N_hist = 256, D_h = 128;
  Matrix V(N_hist, D_h, 0.0);
  for (double& x : V.data) x = nd(rng);
  const auto page = BitPlaneVPage::quantize(V, 32);

  // Sparse realistic attention scores: sink (0..7) + ~15% hot tokens, ~85% cold tokens well below tau=14
  std::vector<double> scores(N_hist, 0.0);
  for (size_t j = 0; j < N_hist; ++j) {
    if (j < 8) scores[j] = 12.0 + 0.5 * nd(rng);          // attention sink
    else if (j % 7 == 0) scores[j] = 8.0 + 0.5 * nd(rng); // hot tokens
    else scores[j] = -5.0 + 0.5 * nd(rng);                // cold tokens (gap > 14*ln2 = 9.704)
  }
  double sink_seed = scores[0];
  for (size_t j = 1; j < 8; ++j) sink_seed = std::max(sink_seed, scores[j]);

  const auto sim = simulate_loopkv_selective_v_fetch(page, scores, /*tau=*/14.0, sink_seed);
  CHECK(sim.cold_tokens > N_hist / 2, "Majority of far tokens should be classified cold");
  CHECK(sim.v_read_savings_fraction > 0.35, "Selective lo-plane skipping must save >35% of V bytes");
  // Exact Proposition 1 certification: ||Delta o||_inf <= tight_bound <= loose_bound
  CHECK(sim.max_abs_output_error <= sim.prop1_tight_bound + 1e-12,
        "Proposition 1 tight bound must hold strictly");
  CHECK(sim.prop1_tight_bound <= sim.prop1_loose_bound + 1e-12,
        "Proposition 1 loose bound must upper-bound tight bound");
  CHECK(sim.max_abs_output_error < 1e-3, "Selective V fetch error at tau=14 must be negligible");

  std::cout << "[PASS] Test 3: LoopKV (Ouro stored=" << plan_m.total_stored_kib
            << "/" << plan_m.kivi4_stored_kib << " KiB, savings="
            << (plan_m.memory_savings_vs_kivi4 * 100.0) << "%, V_err=" << sim.max_abs_output_error
            << " <= Prop1=" << sim.prop1_tight_bound << ")\n";
  ++g_tests_passed;
}

// ============================================================================
// Test 4: LoopVQ Sub 1-Bit Cross-Loop VQ Codec (arXiv:2611.05304)
// ============================================================================
static void test_loopvq_sub1bit_codec() {
  std::mt19937_64 rng(261105304ULL);
  std::normal_distribution<double> nd(0.0, 1.0);
  constexpr int Tc = 4;
  constexpr int D = 64;
  constexpr size_t N_cal = 640;   // > 2.5x K=256 so every cluster genuinely compresses multiple tokens
  constexpr size_t N_eval = 160;

  // Generate realistic cross-loop-correlated, channel-independent KV caches matching LoopVQ Fig. 2b:
  //   - Adjacent loop steps of the SAME channel have high correlation (|r| ~ 0.92)
  //   - Distinct channels within a head have low cross-channel correlation (|r| ~ 0)
  auto gen_correlated_loops = [&](size_t N) {
    std::vector<Matrix> loops(Tc, Matrix(N, D, 0.0));
    Matrix base(N, D, 0.0);
    for (size_t j = 0; j < N; ++j) {
      for (int c = 0; c < D; ++c) base(j, static_cast<size_t>(c)) = nd(rng);
    }
    for (int m = 0; m < Tc; ++m) {
      const double scale = 0.85 + 0.1 * static_cast<double>(m);
      for (size_t j = 0; j < N; ++j) {
        for (int c = 0; c < D; ++c) {
          loops[static_cast<size_t>(m)](j, static_cast<size_t>(c)) =
              scale * base(j, static_cast<size_t>(c)) + 0.18 * nd(rng);
        }
      }
    }
    return loops;
  };

  const auto cal_kv = gen_correlated_loops(N_cal);
  const auto eval_kv = gen_correlated_loops(N_eval);

  // Test both 0.5 bpe (G=16, b=8, K=256) and 0.25 bpe (G=32, b=8, K=256)
  for (int G : {16, 32}) {
    const double target_bpe = 8.0 / static_cast<double>(G);  // 0.50 or 0.25

    // LoopVQ: couples T_c = 4 loops jointly
    LoopVQConfig cfg_lvq;
    cfg_lvq.num_loops_coupled = Tc;
    cfg_lvq.subvec_dim = G;
    cfg_lvq.codebook_bits = 8;
    cfg_lvq.head_dim = D;
    cfg_lvq.kmeans_iters = 15;
    cfg_lvq.seed = 42;

    LoopVQCodec lvq(cfg_lvq);
    lvq.fit(cal_kv);
    const auto lvq_met = lvq.evaluate(eval_kv);
    CHECK_NEAR(lvq_met.bits_per_element, target_bpe, 1e-12,
               "LoopVQ packed buffer must hit exact 0.50 / 0.25 bits per element");

    // Independent per-loop CQ baseline at IDENTICAL bitwidth (T_c = 1, same G, same b=8)
    double cq_sig = 0.0, cq_err = 0.0;
    for (int m = 0; m < Tc; ++m) {
      LoopVQConfig cfg_cq = cfg_lvq;
      cfg_cq.num_loops_coupled = 1;
      LoopVQCodec cq(cfg_cq);
      std::vector<Matrix> single_cal = {cal_kv[static_cast<size_t>(m)]};
      std::vector<Matrix> single_eval = {eval_kv[static_cast<size_t>(m)]};
      cq.fit(single_cal);
      const auto cq_pack = cq.pack(single_eval);
      CHECK_NEAR(cq_pack.actual_bits_per_element(), target_bpe, 1e-12, "Baseline CQ bpe match");
      const auto cq_rec = cq.unpack(cq_pack);
      for (size_t i = 0; i < single_eval[0].data.size(); ++i) {
        const double x = single_eval[0].data[i];
        const double e = x - cq_rec[0].data[i];
        cq_sig += x * x;
        cq_err += e * e;
      }
    }
    const double cq_snr_db = 10.0 * std::log10(cq_sig / cq_err);

    CHECK(lvq_met.snr_db > cq_snr_db + 2.0,
          "LoopVQ must beat independent per-loop VQ by > 2 dB SNR on correlated loops at matched bpe");

    // Verify exact no-STE output-matching KL codebook fine-tuning (Eq. 6 & App. A.2 Eq. 9)
    // Models coupled multi-loop readout q_j(B) = softmax(W_o * sum_m gamma_m * x_hat_j^{(m)})
    // with unequal loop sensitivity gamma = {2.5, 1.2, 0.4, 0.8} (matching LoopVQ Table 1 & App. A.1)
    if (G == 16) {
      constexpr size_t V_out = 8;
      Matrix W_o(V_out, D, 0.0);
      for (double& w : W_o.data) w = 0.35 * nd(rng);
      const std::array<double, Tc> gamma = {2.5, 1.2, 0.4, 0.8};

      // Precompute full-precision teacher distributions p_j
      std::vector<std::vector<double>> teacher_p(N_cal);
      for (size_t j = 0; j < N_cal; ++j) {
        std::vector<double> agg(D, 0.0);
        for (int m = 0; m < Tc; ++m) {
          for (int c = 0; c < D; ++c) {
            agg[static_cast<size_t>(c)] += gamma[static_cast<size_t>(m)] * cal_kv[static_cast<size_t>(m)](j, static_cast<size_t>(c));
          }
        }
        std::vector<double> logits(V_out, 0.0);
        for (size_t v = 0; v < V_out; ++v) logits[v] = vec_dot(W_o.data.data() + v * D, agg.data(), D);
        teacher_p[j] = softmax(logits, 1.0);
      }

      auto kl_loss_grad = [&](const std::vector<Matrix>& recon) {
        double total_kl = 0.0;
        std::vector<Matrix> grads(Tc, Matrix(N_cal, D, 0.0));
        const double inv_N = 1.0 / static_cast<double>(N_cal);
        for (size_t j = 0; j < N_cal; ++j) {
          std::vector<double> agg(D, 0.0);
          for (int m = 0; m < Tc; ++m) {
            for (int c = 0; c < D; ++c) {
              agg[static_cast<size_t>(c)] += gamma[static_cast<size_t>(m)] * recon[static_cast<size_t>(m)](j, static_cast<size_t>(c));
            }
          }
          std::vector<double> logits(V_out, 0.0);
          for (size_t v = 0; v < V_out; ++v) logits[v] = vec_dot(W_o.data.data() + v * D, agg.data(), D);
          const auto qj = softmax(logits, 1.0);
          total_kl += kl_divergence(teacher_p[j], qj) * inv_N;
          // dKL(p||q)/d(logits) = q - p; dKL/d(x_hat^{(m)}) = gamma_m * W_o^T (q - p) / N
          std::vector<double> d_agg(D, 0.0);
          for (size_t v = 0; v < V_out; ++v) {
            const double diff = (qj[v] - teacher_p[j][v]) * inv_N;
            for (int c = 0; c < D; ++c) d_agg[static_cast<size_t>(c)] += diff * W_o(v, static_cast<size_t>(c));
          }
          for (int m = 0; m < Tc; ++m) {
            for (int c = 0; c < D; ++c) {
              grads[static_cast<size_t>(m)](j, static_cast<size_t>(c)) = gamma[static_cast<size_t>(m)] * d_agg[static_cast<size_t>(c)];
            }
          }
        }
        return std::make_pair(total_kl, std::move(grads));
      };
      const auto hist = lvq.fine_tune_output_matching(cal_kv, kl_loss_grad, 20, 0.02);
      CHECK(hist.front() > 1e-4 && hist.back() < hist.front() * 0.65,
            "Loop-aware output-matching KL fine-tuning must reduce KL by > 35%");
    }

    std::cout << "[PASS] Test 4 (" << target_bpe << " bpe): LoopVQ SNR=" << lvq_met.snr_db
              << " dB vs Independent-CQ SNR=" << cq_snr_db << " dB\n";
  }
  ++g_tests_passed;
}

// ============================================================================
// Test 5: PASTree Pairwise Tree + Attention Mask + Inverse-Free GDN (arXiv:2612.38485)
// ============================================================================
static void test_pastree_and_tree_gdn() {
  // 5A. Reproduce PASTree Figure 1 ("Albert Einstein" vs "Marie Curie"):
  //   Root = "," (token 0)
  //   Depth 1 candidates: 1=Albert (0.60), 2=Marie (0.40)
  //   Depth 2 candidates: 10=Einstein (marginal 0.74), 11=Curie (marginal 0.11), 12=Newton (0.09), 13=Bohr (0.06)
  //   True conditionals: P(Einstein | Albert)=0.92, P(Curie | Albert)=0.01;
  //                      P(Curie | Marie)=0.96, P(Einstein | Marie)=0.01!
  //   Depth 3 candidates: 20="," (0.80), 21="." (0.20)
  std::vector<BlockDraftStepInput> steps(3);

  // Depth 1 (parent = root)
  steps[0].candidate_token_ids = {1, 2};
  steps[0].marginal_logits = {std::log(0.60), std::log(0.40)};
  steps[0].pair_scores = Matrix(1, 2, 0.0);
  steps[0].pair_scores(0, 0) = std::log(0.60);
  steps[0].pair_scores(0, 1) = std::log(0.40);

  // Depth 2 (parent in {Albert, Marie})
  steps[1].candidate_token_ids = {10, 11, 12, 13};
  steps[1].marginal_logits = {std::log(0.74), std::log(0.11), std::log(0.09), std::log(0.06)};
  steps[1].pair_scores = Matrix(2, 4, 0.0);
  // Under Albert (idx 0): Einstein is 0.92, Curie is 0.01
  steps[1].pair_scores(0, 0) = std::log(0.92);
  steps[1].pair_scores(0, 1) = std::log(0.01);
  steps[1].pair_scores(0, 2) = std::log(0.04);
  steps[1].pair_scores(0, 3) = std::log(0.03);
  // Under Marie (idx 1): Curie is 0.96, Einstein is 0.01
  steps[1].pair_scores(1, 0) = std::log(0.01);
  steps[1].pair_scores(1, 1) = std::log(0.96);
  steps[1].pair_scores(1, 2) = std::log(0.02);
  steps[1].pair_scores(1, 3) = std::log(0.01);

  // Depth 3 (parent in {Einstein, Curie, Newton, Bohr})
  steps[2].candidate_token_ids = {20, 21};
  steps[2].marginal_logits = {std::log(0.80), std::log(0.20)};
  steps[2].pair_scores = Matrix(4, 2, 0.0);
  for (size_t p = 0; p < 4; ++p) {
    steps[2].pair_scores(p, 0) = std::log(0.85);
    steps[2].pair_scores(p, 1) = std::log(0.15);
  }

  constexpr size_t budget = 7;  // root + 6 draft nodes
  const auto dd_tree = build_pastree(0, steps, budget, PASTreeScoringMode::MarginalDDTree, 1024);
  const auto pa_tree = build_pastree(0, steps, budget, PASTreeScoringMode::PairwisePASTree, 1024);

  // True conditional probability oracle matching the exact bigram transitions above
  auto true_oracle = [](const std::vector<int>& prefix, int next_tok) -> double {
    if (prefix.size() == 1) return (next_tok == 1) ? 0.60 : (next_tok == 2 ? 0.40 : 0.0);
    if (prefix.size() == 2) {
      if (prefix[1] == 1) return (next_tok == 10) ? 0.92 : (next_tok == 11 ? 0.01 : 0.035);
      if (prefix[1] == 2) return (next_tok == 11) ? 0.96 : (next_tok == 10 ? 0.01 : 0.015);
    }
    if (prefix.size() == 3) return (next_tok == 20) ? 0.85 : 0.15;
    return 0.0;
  };

  const double e_al_dd = compute_tree_expected_acceptance_length(dd_tree, true_oracle);
  const double e_al_pa = compute_tree_expected_acceptance_length(pa_tree, true_oracle);
  CHECK(e_al_pa > e_al_dd + 0.5, "PASTree must achieve substantially higher expected acceptance length than DDTree");

  // Verify Marie -> Curie -> "," is accepted in PASTree (all 3 tokens => accepted len 4) vs only Marie in DDTree!
  const std::vector<int> marie_curie = {2, 11, 20};
  CHECK(tree_greedy_accepted_length(pa_tree, marie_curie) == 4,
        "PASTree must accept full 'Marie Curie ,' branch");
  CHECK(tree_greedy_accepted_length(dd_tree, marie_curie) < 4,
        "Marginal DDTree misses Curie under Marie at budget 7");

  // 5B. Verify DFlash-2 Eq. (5) pair-score helper & larger 24-node tree with attention + GDN verification!
  std::mt19937_64 rng(261238485ULL);
  std::normal_distribution<double> nd(0.0, 1.0);
  constexpr size_t D_blk = 6, K_cand = 8, dp = 16;
  std::vector<BlockDraftStepInput> big_steps(D_blk);
  for (size_t t = 0; t < D_blk; ++t) {
    big_steps[t].candidate_token_ids.resize(K_cand);
    big_steps[t].marginal_logits.resize(K_cand);
    for (size_t c = 0; c < K_cand; ++c) {
      big_steps[t].candidate_token_ids[c] = static_cast<int>((t + 1) * 100 + c);
      big_steps[t].marginal_logits[c] = -0.35 * static_cast<double>(c);
    }
    const size_t Kp = (t == 0) ? 1 : K_cand;
    Matrix A_emb(Kp, dp, 0.0), B_emb(K_cand, dp, 0.0);
    std::vector<double> H_ht(dp, 1.0);
    for (size_t p = 0; p < Kp; ++p) {
      for (size_t d = 0; d < dp; ++d) A_emb(p, d) = nd(rng);
    }
    for (size_t c = 0; c < K_cand; ++c) {
      for (size_t d = 0; d < dp; ++d) B_emb(c, d) = nd(rng);
    }
    big_steps[t].pair_scores = compute_dflash2_pair_scores(big_steps[t].marginal_logits, A_emb, H_ht, B_emb);
  }
  const auto big_tree = build_pastree(0, big_steps, 24, PASTreeScoringMode::PairwisePASTree, 4096);
  CHECK(big_tree.nodes.size() == 24, "Big tree must fill exact budget 24");

  // Validate tree DAG/ancestry invariants: zero cycles, topological order, strict causal ancestry
  for (size_t i = 0; i < big_tree.nodes.size(); ++i) {
    CHECK(big_tree.attn_meta.attends_to(i, i), "Every node attends to itself");
    CHECK(big_tree.attn_meta.position_ids[i] == 4096 + big_tree.nodes[i].depth,
          "RoPE position_id must equal history_len + depth");
    if (i > 0) {
      const int p = big_tree.nodes[i].parent_id;
      CHECK(p >= 0 && static_cast<size_t>(p) < i, "Parent index must precede child (topological, acyclic)");
      CHECK(big_tree.attn_meta.attends_to(i, static_cast<size_t>(p)), "Node must attend to parent");
    }
    for (size_t j = i + 1; j < big_tree.nodes.size(); ++j) {
      CHECK(!big_tree.attn_meta.attends_to(i, j), "No node may attend to later/descendant nodes");
    }
  }

  // Validate GDN compact parent-pointer fork schedule: zero leaks, exact peak slots == num_leaves,
  // and exact numerical equivalence between:
  //   (1) Inverse-free binary-factorized Neumann solver (Eq. 10-11)
  //   (2) Fork-schedule stateful execution with zero redundant branch copies
  //   (3) Independent ReplaySSM per-node replay!
  const size_t N = big_tree.nodes.size();
  constexpr size_t dk = 8, dv = 8;
  Matrix S_init(dk, dv, 0.0), Q(N, dk, 0.0), K(N, dk, 0.0), V(N, dv, 0.0);
  std::vector<double> g_dec(N, 0.0), beta_st(N, 0.0);
  for (double& x : S_init.data) x = 0.2 * nd(rng);
  for (size_t i = 0; i < N; ++i) {
    std::vector<double> ki(dk), qi(dk);
    for (size_t c = 0; c < dk; ++c) {
      ki[c] = nd(rng);
      qi[c] = nd(rng);
    }
    const double kn = vec_norm2(ki), qn = vec_norm2(qi);
    for (size_t c = 0; c < dk; ++c) {
      K(i, c) = ki[c] / kn;
      Q(i, c) = qi[c] / qn;
    }
    for (size_t c = 0; c < dv; ++c) V(i, c) = 0.5 * nd(rng);
    g_dec[i] = -0.15 * (0.2 + std::abs(nd(rng)));
    beta_st[i] = 0.35;
  }

  // (1) Inverse-free parallel binary-factorized Neumann tree GDN
  const Matrix O_neumann = verify_tree_gdn_inverse_free(big_tree, S_init, Q, K, V, g_dec, beta_st, 1.0);

  // (2) Execute compact parent-pointer fork_schedule on `peak_state_slots` state slots
  std::vector<Matrix> slots(static_cast<size_t>(big_tree.gdn_meta.peak_state_slots), Matrix(dk, dv, 0.0));
  slots[0] = S_init;
  Matrix O_fork(N, dv, 0.0);
  CHECK(big_tree.gdn_meta.fork_schedule.size() == N, "Fork schedule visits every tree node once");
  for (const auto& op : big_tree.gdn_meta.fork_schedule) {
    CHECK(op.src_state_slot >= 0 && op.src_state_slot < big_tree.gdn_meta.peak_state_slots, "Valid src slot");
    CHECK(op.dst_state_slot >= 0 && op.dst_state_slot < big_tree.gdn_meta.peak_state_slots, "Valid dst slot");
    if (op.forked_copy) {
      slots[static_cast<size_t>(op.dst_state_slot)] = slots[static_cast<size_t>(op.src_state_slot)];
    }
    Matrix& S = slots[static_cast<size_t>(op.dst_state_slot)];
    const size_t t = static_cast<size_t>(op.node_id);
    const double eg = std::exp(g_dec[t]);
    const double bt = beta_st[t];
    std::vector<double> stk(dv, 0.0);
    for (size_t c = 0; c < dv; ++c) {
      for (size_t r = 0; r < dk; ++r) stk[c] += S(r, c) * K(t, r);
    }
    for (size_t r = 0; r < dk; ++r) {
      for (size_t c = 0; c < dv; ++c) S(r, c) = eg * S(r, c) + bt * K(t, r) * (V(t, c) - eg * stk[c]);
    }
    for (size_t c = 0; c < dv; ++c) {
      double acc = 0.0;
      for (size_t r = 0; r < dk; ++r) acc += S(r, c) * Q(t, r);
      O_fork(t, c) = acc;
    }
  }

  // (3) Compare against independent ReplaySSM for every node!
  double max_diff_neumann = 0.0, max_diff_fork = 0.0;
  for (size_t i = 0; i < N; ++i) {
    const Matrix S_ref = replay_accepted_gdn_state(big_tree, static_cast<int>(i), S_init, K, V, g_dec, beta_st);
    for (size_t c = 0; c < dv; ++c) {
      double ref_o = 0.0;
      for (size_t r = 0; r < dk; ++r) ref_o += S_ref(r, c) * Q(i, r);
      max_diff_neumann = std::max(max_diff_neumann, std::abs(O_neumann(i, c) - ref_o));
      max_diff_fork = std::max(max_diff_fork, std::abs(O_fork(i, c) - ref_o));
    }
  }
  CHECK(max_diff_neumann < 1e-11, "Inverse-free binary-factorized tree GDN must match exact recurrence");
  CHECK(max_diff_fork < 1e-11, "Compact parent-pointer GDN fork schedule must match exact recurrence");

  // Count leaves and confirm minimal fork copies == num_leaves - 1
  std::vector<int> child_cnt(N, 0);
  for (size_t i = 1; i < N; ++i) ++child_cnt[static_cast<size_t>(big_tree.nodes[i].parent_id)];
  int num_leaves = 0;
  for (size_t i = 0; i < N; ++i) {
    if (child_cnt[i] == 0) ++num_leaves;
  }
  CHECK(big_tree.gdn_meta.peak_state_slots == num_leaves, "Peak GDN slots must equal num_leaves");
  CHECK(big_tree.gdn_meta.total_fork_copies == num_leaves - 1, "Zero redundant branch copies");

  std::cout << "[PASS] Test 5: PASTree (E[AL] PASTree=" << e_al_pa << " vs DDTree=" << e_al_dd
            << ", Neumann_err=" << max_diff_neumann << ", Fork_err=" << max_diff_fork
            << ", GDN_slots=" << big_tree.gdn_meta.peak_state_slots << "/" << N << ")\n";
  ++g_tests_passed;
}

// ============================================================================
// Test 6: DraftPort Affine/Procrustes + Cross-Tokenizer End-Boundary Alignment
//         (arXiv:2612.39087)
// ============================================================================
static void test_draftport_mapper_and_tokenizer() {
  // 6A. Proportional layer mapping Eq. (4) (e.g., 36-layer donor -> 40-layer Qwen4 target)
  const auto mapped = draftport_map_layers({1, 9, 18, 27, 35}, 36, 40);
  CHECK(mapped == (std::vector<int>{1, 10, 20, 30, 39}), "Eq. (4) proportional layer mapping exact");

  // 6B. Closed-form Cholesky ridge regression (Eq. 6-7) achieves near-zero residual on noiseless map
  std::mt19937_64 rng(261239087ULL);
  std::normal_distribution<double> nd(0.0, 1.0);
  constexpr size_t din = 16, dout = 12, M_cal = 200, M_test = 64;

  Matrix W_true(dout, din, 0.0);
  std::vector<double> b_true(dout, 0.0);
  for (double& v : W_true.data) v = 0.4 * nd(rng);
  for (double& v : b_true) v = 0.5 * nd(rng);

  auto gen_pairs = [&](size_t M, double noise_std) {
    Matrix X(din, M, 0.0), Z(dout, M, 0.0);
    for (size_t c = 0; c < M; ++c) {
      for (size_t r = 0; r < din; ++r) X(r, c) = nd(rng) + 0.3 * static_cast<double>(r % 4);
      for (size_t r = 0; r < dout; ++r) {
        double s = b_true[r];
        for (size_t k = 0; k < din; ++k) s += W_true(r, k) * X(k, c);
        Z(r, c) = s + noise_std * nd(rng);
      }
    }
    return std::make_pair(std::move(X), std::move(Z));
  };

  auto [X_clean, Z_clean] = gen_pairs(M_cal, 0.0);
  auto [X_test, Z_test] = gen_pairs(M_test, 0.0);
  const auto ridge = DraftPortAffineMapper::fit_ridge_cv(X_clean, Z_clean);
  const double test_err = ridge.relative_error(X_test, Z_test);
  CHECK(test_err < 1e-7, "Ridge affine mapper must achieve near-zero residual on noiseless cross-model states");

  // 6C. Frobenius-scaled Orthogonal Procrustes on exact scaled orthogonal transform (d=12 -> d=12)
  constexpr size_t dp = 12;
  // Build true orthogonal matrix Q_orth via Jacobi eigen of random symmetric matrix
  Matrix G_sym(dp, dp, 0.0);
  for (size_t i = 0; i < dp; ++i) {
    for (size_t j = i; j < dp; ++j) {
      const double v = nd(rng);
      G_sym(i, j) = v;
      G_sym(j, i) = v;
    }
  }
  std::vector<double> ev_tmp;
  Matrix Q_orth;
  jacobi_symmetric_eigen(G_sym, ev_tmp, Q_orth);
  const double true_scale = 2.75;
  std::vector<double> bp_true(dp, 0.0);
  for (double& v : bp_true) v = nd(rng);

  Matrix Xp(dp, M_cal, 0.0), Zp(dp, M_cal, 0.0);
  for (size_t c = 0; c < M_cal; ++c) {
    for (size_t r = 0; r < dp; ++r) Xp(r, c) = nd(rng) + 0.5;
    for (size_t r = 0; r < dp; ++r) {
      double s = bp_true[r];
      for (size_t k = 0; k < dp; ++k) s += true_scale * Q_orth(r, k) * Xp(k, c);
      Zp(r, c) = s;
    }
  }
  const auto proc = DraftPortAffineMapper::fit_procrustes(Xp, Zp);
  CHECK_NEAR(proc.procrustes_scale, true_scale, 1e-9, "Procrustes must recover exact Frobenius scale");
  CHECK(proc.train_rel_frob_error < 1e-10, "Procrustes must recover exact orthogonal rotation to machine precision");
  // Verify orthogonality of W / s
  Matrix R_rec = proc.W;
  for (double& v : R_rec.data) v /= proc.procrustes_scale;
  Matrix RtR = matmul(R_rec.transpose(), R_rec);
  for (size_t i = 0; i < dp; ++i) {
    for (size_t j = 0; j < dp; ++j) {
      CHECK_NEAR(RtR(i, j), (i == j ? 1.0 : 0.0), 1e-10, "Recovered Procrustes R must be orthogonal");
    }
  }

  // 6D. Cross-tokenizer character/byte end-boundary alignment on Figure 1 AND UTF-8 code/math prompts!
  // Figure 1 exact example: "Unbelievably, yes."
  std::vector<std::pair<int, std::string>> qwen_fig1 = {
      {10, "Un"}, {11, "belie"}, {12, "vably"}, {13, ","}, {14, " yes"}, {15, "."}};
  std::vector<std::pair<int, std::string>> mistral_fig1 = {
      {20, "Un"}, {21, "bel"}, {22, "iev"}, {23, "ably"}, {24, ","}, {25, " yes"}, {26, "."}};
  const auto al_fig1 = align_tokens_by_end_boundary(qwen_fig1, mistral_fig1);
  CHECK(al_fig1.exact_text_match && al_fig1.reconstructed_src_text == "Unbelievably, yes.",
        "Exact string reconstruction on Figure 1");
  // Expected paired positions: (0,0) "Un"@2, (2,3) "vably"/"ably"@12, (3,4) ","@13, (4,5) " yes"@17, (5,6) "."@18
  CHECK(al_fig1.pairs.size() == 5, "Figure 1 must yield exactly 5 end-boundary pairs");
  CHECK(al_fig1.unpaired_src.size() == 1 && al_fig1.unpaired_src[0] == 1,
        "Only Qwen 'belie' is unpaired");
  CHECK(al_fig1.src_pairing_rate > al_fig1.exact_span_rate,
        "End-boundary pairing must pair strictly more tokens than exact-span pairing");

  // UTF-8 math + C++/Python code prompt with two mismatched tokenizers (complete byte-fallback vocabs)
  auto build_vocab_with_bytes = [](std::vector<std::string> merges) {
    std::vector<std::string> v;
    v.reserve(256 + merges.size());
    for (int b = 0; b < 256; ++b) v.push_back(std::string(1, static_cast<char>(b)));
    for (auto& m : merges) v.push_back(std::move(m));
    return SimpleVocabTokenizer(std::move(v));
  };
  const auto tok_qwen4 = build_vocab_with_bytes({
      "def ", "solve", "(", "α", "β", "λ", "∑", "→", "∀", "∈", "return ", "Un", "belie", "vably",
      "std::vector", "<double>", " == ", "0.25", "日本語", "测试"});
  const auto tok_glimmer = build_vocab_with_bytes({
      "def", " solve(", "α", "β", "λ", "∑", "→", "∀", "∈", "ret", "urn ", "Un", "bel", "iev", "ably",
      "std::", "vector<", "double>", "==", " 0.", "25", "日本", "語", "测", "试"});

  const std::string utf8_code_math =
      "def solve(α, β, λ): # ∀x∈ℝ: ∑(α→β) Unbelievably std::vector<double> == 0.25 日本語测试\nreturn α+β";
  const auto enc_src = tok_qwen4.encode(utf8_code_math);
  const auto enc_tgt = tok_glimmer.encode(utf8_code_math);
  const auto al_utf8 = align_tokens_by_end_boundary(enc_src, enc_tgt);
  CHECK(al_utf8.exact_text_match, "UTF-8/ASCII code+math prompt must match identically across tokenizers");
  CHECK(al_utf8.reconstructed_src_text == utf8_code_math, "Exact UTF-8 string reconstruction (src)");
  CHECK(al_utf8.reconstructed_tgt_text == utf8_code_math, "Exact UTF-8 string reconstruction (tgt)");
  CHECK(al_utf8.pairs.size() >= 10, "UTF-8 code/math prompt must produce rich end-boundary pairs");
  // Verify every pair has matching end_char AND end_byte
  for (const auto& pr : al_utf8.pairs) {
    CHECK(al_utf8.src_spans[pr.src_pos].end_char == al_utf8.tgt_spans[pr.tgt_pos].end_char,
          "Paired tokens must share exact UTF-8 codepoint end index");
    CHECK(al_utf8.src_spans[pr.src_pos].end_byte == al_utf8.tgt_spans[pr.tgt_pos].end_byte,
          "Paired tokens must share exact byte end index");
  }

  // Verify CrossVocabProjectionTable preserves exact simplex probability mass (sum == 1.0)
  const auto xtbl = CrossVocabProjectionTable::build(tok_qwen4, tok_glimmer);
  std::vector<double> q_src(tok_qwen4.id_to_piece.size(), 0.0);
  q_src[static_cast<size_t>(tok_qwen4.piece_to_id.at("def "))] = 0.35;
  q_src[static_cast<size_t>(tok_qwen4.piece_to_id.at("std::vector"))] = 0.25;
  q_src[static_cast<size_t>(tok_qwen4.piece_to_id.at("∑"))] = 0.20;
  q_src[static_cast<size_t>(tok_qwen4.piece_to_id.at("日本語"))] = 0.20;
  const auto q_tgt = xtbl.project_next_token_probs(q_src);
  double q_sum = 0.0;
  for (double p : q_tgt) {
    CHECK(p >= 0.0, "Projected probabilities must be non-negative");
    q_sum += p;
  }
  CHECK_NEAR(q_sum, 1.0, 1e-12, "Exact simplex probability mass preservation");
  CHECK_NEAR(q_tgt[static_cast<size_t>(tok_glimmer.piece_to_id.at("∑"))], 0.20, 1e-12,
             "Exact shared UTF-8 token ∑ retains full probability mass");
  CHECK_NEAR(q_tgt[static_cast<size_t>(tok_glimmer.piece_to_id.at("std::"))], 0.25, 1e-12,
             "Split token 'std::vector' projects mass onto leading target piece 'std::'");

  // Verify lossless one-hot rejection sampling certificate (Sec. 3.4, Eq. 1)
  const std::vector<double> p_tgt = {0.10, 0.45, 0.25, 0.15, 0.05};
  const auto rej = draftport_lossless_verify_step(p_tgt, 2);
  for (size_t x = 0; x < p_tgt.size(); ++x) {
    CHECK_NEAR(rej.exact_marginal_emitted_dist[x], p_tgt[x], 1e-15,
               "Lossless rejection sampling must reproduce target distribution identically");
  }

  // Verify chat-template section pairing (App. A, Fig. 5)
  std::vector<ChatSectionTokens> chat_secs = {
      {true, {{1, "<|im_start|>"}, {2, "user"}, {3, "\n"}}, {{10, "<s>"}, {11, "[INST]"}}},
      {false, qwen_fig1, mistral_fig1}};
  const auto chat_pairs = align_chat_sections(chat_secs);
  CHECK(chat_pairs.size() == 6 && chat_pairs[0].is_template_anchor &&
            chat_pairs[0].src_pos == 2 && chat_pairs[0].tgt_pos == 1,
        "Appendix A chat template must pair only final template anchor tokens plus message pairs");

  std::cout << "[PASS] Test 6: DraftPort (ridge_err=" << test_err
            << ", procrustes_err=" << proc.train_rel_frob_error
            << ", utf8_pairs=" << al_utf8.pairs.size() << "/" << enc_src.size() << ")\n";
  ++g_tests_passed;
}

// ============================================================================
// Test 7: DSpine2 Compact-WY + Token Spine + SpecDiag (arXiv:2612.42290)
// ============================================================================
static void test_dspine2_and_specdiag() {
  std::mt19937_64 rng(261242290ULL);
  std::normal_distribution<double> nd(0.0, 1.0);

  // 7A. Verify Proposition A.1: 7-slot compact-WY matches sequential GDN recurrence identically!
  constexpr size_t B = 7, dh = 16;
  Matrix S_prev(dh, dh, 0.0), Q(B, dh, 0.0), K(B, dh, 0.0), V(B, dh, 0.0);
  std::vector<double> g_dec(B, 0.0), beta_g(B, 0.0);
  for (double& x : S_prev.data) x = 0.25 * nd(rng);
  for (size_t i = 0; i < B; ++i) {
    std::vector<double> qi(dh), ki(dh);
    for (size_t c = 0; c < dh; ++c) {
      qi[c] = nd(rng);
      ki[c] = nd(rng);
      V(i, c) = 0.5 * nd(rng);
    }
    const double qn = vec_norm2(qi), kn = vec_norm2(ki);
    for (size_t c = 0; c < dh; ++c) {
      Q(i, c) = qi[c] / qn;
      K(i, c) = ki[c] / kn;
    }
    g_dec[i] = -0.1 * (0.5 + std::abs(nd(rng)));
    beta_g[i] = 0.4;
  }
  const Matrix O_wy = dspine2_compact_wy_linear_continuation(S_prev, Q, K, V, g_dec, beta_g);

  // Sequential ground truth (Eq. 5)
  Matrix S_seq = S_prev;
  const double inv_sqrt_dh = 1.0 / std::sqrt(static_cast<double>(dh));
  double max_wy_err = 0.0;
  for (size_t i = 0; i < B; ++i) {
    const double eg = std::exp(g_dec[i]);
    const double bt = beta_g[i];
    std::vector<double> stk(dh, 0.0);
    for (size_t c = 0; c < dh; ++c) {
      for (size_t r = 0; r < dh; ++r) stk[c] += S_seq(r, c) * K(i, r);
    }
    for (size_t r = 0; r < dh; ++r) {
      for (size_t c = 0; c < dh; ++c) S_seq(r, c) = eg * S_seq(r, c) + bt * K(i, r) * (V(i, c) - eg * stk[c]);
    }
    for (size_t c = 0; c < dh; ++c) {
      double o_ref = 0.0;
      for (size_t r = 0; r < dh; ++r) o_ref += S_seq(r, c) * Q(i, r);
      o_ref *= inv_sqrt_dh;
      max_wy_err = std::max(max_wy_err, std::abs(O_wy(i, c) - o_ref));
    }
  }
  CHECK(max_wy_err < 1e-12, "DSpine2 Proposition A.1 compact-WY must match sequential GDN to < 1e-12");

  // 7B. Verify Sparse Token Spine (Eq. 2) + Fused Readout (Eq. 3)
  constexpr size_t d_model = 32, C_core = 64;
  Matrix H_post(B, d_model, 0.0), sl_logits(B - 1, C_core, 0.0), E_sl(C_core, d_model, 0.0);
  std::vector<double> anchor_emb(d_model, 0.0);
  for (double& x : H_post.data) x = nd(rng);
  for (double& x : sl_logits.data) x = nd(rng);
  for (double& x : E_sl.data) x = nd(rng);
  for (double& x : anchor_emb) x = nd(rng);
  const auto sp = compute_dspine2_token_spine(
      H_post, anchor_emb, sl_logits, E_sl, Matrix::identity(d_model), 0.25, /*top_k=*/16, /*heads=*/8);
  CHECK(sp.topk_indices.size() == B - 1 && sp.topk_indices[0].size() == 16,
        "Token Spine retains exactly top-16 shortlist tokens per sender row");
  for (size_t s = 0; s + 1 < B; ++s) {
    double psum = 0.0;
    for (double p : sp.topk_probs[s]) psum += p;
    CHECK_NEAR(psum, 1.0, 1e-12, "Renormalized top-16 probabilities must sum to 1");
  }
  for (size_t c = 0; c < d_model; ++c) {
    CHECK_NEAR(sp.shifted_soft_embeddings(0, c), anchor_emb[c], 1e-12, "Slot 0 anchored at e(x_a)");
  }

  // Fused Readout Eq. (3) sanity check
  Matrix W_gate(16, 2 * d_model, 0.1), W_up(16, 2 * d_model, 0.1), W_down(d_model, 16, 0.1);
  Matrix W_lm_sl(32, d_model, 0.05);
  std::vector<double> h_raw0(d_model);
  for (size_t c = 0; c < d_model; ++c) h_raw0[c] = sp.pre_ffn_hidden(0, c);
  auto [h_tilde, out_logits] = dspine2_fused_readout_step(h_raw0, anchor_emb, W_gate, W_up, W_down, W_lm_sl);
  CHECK(h_tilde.size() == d_model && out_logits.size() == 32, "Fused Readout shapes valid");

  // 7C. Verify SpecDiag prefix retrieval distance finder & exact 4-class separation:
  //   {SWA_distant_prefix_miss, GDN_linear_state_miss, local_entropy_branch, calibration_drift}
  std::vector<int> long_hist(4096, 1);
  // Place a 4-gram record [701, 702, 703, 704] -> 999 at distant index 500 (distance ~ 3592 > 2048!)
  long_hist[500] = 701;
  long_hist[501] = 702;
  long_hist[502] = 703;
  long_hist[503] = 704;
  long_hist[504] = 999;
  // Trailing query ends with [701, 702, 703, 704]
  long_hist[4092] = 701;
  long_hist[4093] = 702;
  long_hist[4094] = 703;
  long_hist[4095] = 704;
  const int64_t dist_far = find_prefix_retrieval_distance(long_hist, 999);
  CHECK(dist_far == 4096 - 504, "Exact 4-gram distant prefix retrieval distance");
  CHECK(classify_prefix_distance_band(dist_far) == PrefixDistanceBand::D_2K_8K, "Distance band 2K-8K");

  // Near pre-anchor match (within final 8 tokens)
  std::vector<int> near_hist = {10, 20, 30, 888, 5, 10, 20, 30};
  const int64_t dist_near = find_prefix_retrieval_distance(near_hist, 888);
  CHECK(dist_near == 5 && dist_near <= 8, "3-gram fallback pre-anchor retrieval distance <= 8");

  SpecDiagAnalyzer diag;
  std::vector<SpecDiagRoundEvent> events;

  // 1) SWA_distant_prefix_miss: distant prefix match d=3592 > 2048, low target entropy
  SpecDiagRoundEvent ev_swa;
  ev_swa.accepted_draft_tokens = 2;
  ev_swa.first_reject_slot = 2;
  ev_swa.target_entropy_nats = 0.20;
  ev_swa.prefix_retrieval_dist = dist_far;
  ev_swa.gdn_state_logit_deficit = 0.01;  // GDN unaffected by distant source record (Fig. 3a)
  ev_swa.pre_anchor_query_resolved = false;
  const auto cl_swa = diag.classify_rejection(ev_swa);
  CHECK(cl_swa.l3_category == SpecDiagL3Category::Beyond2KRetrieval, "Table 9 Priority 3 Beyond2KRetrieval");
  CHECK(cl_swa.cause == SpecDiagRejectionCause::SWA_distant_prefix_miss,
        "Distant prefix miss > 2K must classify as SWA_distant_prefix_miss");

  // 2) GDN_linear_state_miss: query-resolved pre-anchor state miss (Fig. 3a-b, high GDN logit deficit)
  SpecDiagRoundEvent ev_gdn;
  ev_gdn.accepted_draft_tokens = 0;
  ev_gdn.first_reject_slot = 0;
  ev_gdn.target_entropy_nats = 0.15;
  ev_gdn.prefix_retrieval_dist = dist_near;
  ev_gdn.gdn_state_logit_deficit = 4.89;
  ev_gdn.pre_anchor_query_resolved = true;
  const auto cl_gdn = diag.classify_rejection(ev_gdn);
  CHECK(cl_gdn.l3_category == SpecDiagL3Category::InWindowRetrieval, "Table 9 Priority 2 InWindowRetrieval");
  CHECK(cl_gdn.cause == SpecDiagRejectionCause::GDN_linear_state_miss,
        "Pre-anchor query-resolved miss must classify as GDN_linear_state_miss");

  // 3) local_entropy_branch: H_tgt >= 1.20 nats (Table 9 Priority 1)
  SpecDiagRoundEvent ev_ent;
  ev_ent.accepted_draft_tokens = 3;
  ev_ent.first_reject_slot = 3;
  ev_ent.target_entropy_nats = 1.85;
  ev_ent.prefix_retrieval_dist = -1;
  const auto cl_ent = diag.classify_rejection(ev_ent);
  CHECK(cl_ent.l3_category == SpecDiagL3Category::HighEntropy, "Table 9 Priority 1 HighEntropy");
  CHECK(cl_ent.cause == SpecDiagRejectionCause::local_entropy_branch,
        "High target entropy must classify as local_entropy_branch");

  // 4) calibration_drift: novel mid-entropy slot-0 calibration miss without GDN state deficit
  SpecDiagRoundEvent ev_cal;
  ev_cal.accepted_draft_tokens = 0;
  ev_cal.first_reject_slot = 0;
  ev_cal.target_entropy_nats = 0.65;
  ev_cal.prefix_retrieval_dist = -1;
  ev_cal.gdn_state_logit_deficit = 0.05;
  ev_cal.pre_anchor_query_resolved = false;
  const auto cl_cal = diag.classify_rejection(ev_cal);
  CHECK(cl_cal.l3_category == SpecDiagL3Category::Slot0MidEntropy, "Table 9 Priority 6 Slot0MidEntropy");
  CHECK(cl_cal.cause == SpecDiagRejectionCause::calibration_drift,
        "Novel mid-entropy calibration error must classify as calibration_drift");

  // 5) Full-block accepted round (no rejection!)
  SpecDiagRoundEvent ev_full;
  ev_full.proposed_block_B = 7;
  ev_full.accepted_draft_tokens = 7;
  ev_full.had_rejection = false;

  events = {ev_swa, ev_gdn, ev_ent, ev_cal, ev_full};
  // Total emitted = (1+2)+(1+0)+(1+3)+(1+0)+(1+7) = 3+1+4+1+8 = 17 over 5 rounds => MAL = 3.40
  const auto sum = diag.summarize(events, /*T_AR=*/8.10, /*T_verify=*/9.45, /*T_draft=*/1.30);
  CHECK_NEAR(sum.mean_accepted_length, 3.40, 1e-12, "Exact MAL calculation");
  CHECK_NEAR(sum.tpot_speedup_estimate, 8.10 * 3.40 / (9.45 + 1.30), 1e-12, "Exact Eq. (4) TPOT speedup");
  CHECK(sum.cause_counts.at(SpecDiagRejectionCause::SWA_distant_prefix_miss) == 1 &&
            sum.cause_counts.at(SpecDiagRejectionCause::GDN_linear_state_miss) == 1 &&
            sum.cause_counts.at(SpecDiagRejectionCause::local_entropy_branch) == 1 &&
            sum.cause_counts.at(SpecDiagRejectionCause::calibration_drift) == 1,
        "SpecDiag must cleanly separate all 4 rejection causes");

  // Verify zero-dependency JSON receipt serialization
  const std::string jstr = sum.to_json_string();
  CHECK(jstr.find("\"mean_accepted_length\":3.4") != std::string::npos,
        "SpecDiag JSON receipt must contain mean_accepted_length 3.4");

  std::cout << "[PASS] Test 7: DSpine2+SpecDiag (WY_err=" << max_wy_err
            << ", MAL=" << sum.mean_accepted_length
            << ", Speedup=" << sum.tpot_speedup_estimate << "x)\n";
  ++g_tests_passed;
}

// ============================================================================
// Test 8: Numerical & Edge-Case Regression Suite
// ============================================================================
static void test_edge_case_regressions() {
  std::mt19937_64 rng(20261229ULL);
  std::normal_distribution<double> nd(0.0, 1.0);

  // Rectangular K=5 DraftPort Procrustes: exact Frobenius norm-matching scale s_frob = ||Z_c||_F / ||R X_c||_F
  {
    constexpr size_t K_layers = 5, d_prime = 16, d_out = 16;
    constexpr size_t d_in = K_layers * d_prime;  // 80 > 16 (rectangular!)
    constexpr size_t M = 180;
    Matrix X(d_in, M, 0.0), Z(d_out, M, 0.0);
    Matrix W_mix(d_out, d_in, 0.0);
    for (double& v : W_mix.data) v = 0.25 * nd(rng);
    for (size_t c = 0; c < M; ++c) {
      for (size_t r = 0; r < d_in; ++r) X(r, c) = nd(rng) + 0.4;
      for (size_t r = 0; r < d_out; ++r) {
        double s = 0.7;
        for (size_t k = 0; k < d_in; ++k) s += W_mix(r, k) * X(k, c);
        Z(r, c) = s + 0.5 * nd(rng);
      }
    }

    const auto proc_frob = DraftPortAffineMapper::fit_procrustes(X, Z, ProcrustesScaleMode::FrobeniusNormMatch);
    const auto proc_ls = DraftPortAffineMapper::fit_procrustes(X, Z, ProcrustesScaleMode::LeastSquaresTrace);

    // Center X and Z to verify exact ||s R X_c||_F == ||Z_c||_F variance preservation!
    std::vector<double> mu_x(d_in, 0.0), mu_z(d_out, 0.0);
    for (size_t c = 0; c < M; ++c) {
      for (size_t r = 0; r < d_in; ++r) mu_x[r] += X(r, c) / static_cast<double>(M);
      for (size_t r = 0; r < d_out; ++r) mu_z[r] += Z(r, c) / static_cast<double>(M);
    }
    Matrix Xc(d_in, M, 0.0), Zc(d_out, M, 0.0);
    for (size_t c = 0; c < M; ++c) {
      for (size_t r = 0; r < d_in; ++r) Xc(r, c) = X(r, c) - mu_x[r];
      for (size_t r = 0; r < d_out; ++r) Zc(r, c) = Z(r, c) - mu_z[r];
    }
    const Matrix WXc = matmul(proc_frob.W, Xc);
    const double norm_ratio = WXc.frobenius_norm() / Zc.frobenius_norm();
    CHECK_NEAR(norm_ratio, 1.0, 1e-11,
               "Rectangular K=5 Procrustes Frobenius scale must preserve ||W X_c||_F / ||Z_c||_F == 1.0");
    CHECK(proc_frob.procrustes_scale_ls <= proc_frob.procrustes_scale_frob + 1e-12,
          "Cauchy-Schwarz: s_ls <= s_frob");
    CHECK(proc_ls.train_rel_frob_error <= proc_frob.train_rel_frob_error + 1e-12,
          "Rectangular s_ls must achieve minimum Frobenius error among scales for fixed R");
    // Verify broken legacy scale (trace_sig / ||X_c||_F^2) suffered severe >2.5x variance collapse!
    const double legacy_s = proc_ls.procrustes_scale_ls *
                            (matmul(proc_ls.W, Xc).frobenius_norm_sq() /
                             (proc_ls.procrustes_scale_ls * proc_ls.procrustes_scale_ls * Xc.frobenius_norm_sq()));
    CHECK(proc_frob.procrustes_scale_frob > 2.0 * legacy_s,
          "Fixed s_frob eliminates >2x rectangular variance collapse of legacy trace/||X_c||_F^2");
  }

  // Direct one-sided Jacobi thin_svd: tiny-norm (1e-10), ill-conditioned (kappa=1e11), rank-deficient!
  {
    auto verify_svd = [](const Matrix& A, const std::string& tag) {
      Matrix U, V;
      std::vector<double> S;
      thin_svd(A, U, S, V);
      const size_t k = std::min(A.rows, A.cols);
      CHECK(U.rows == A.rows && U.cols == k && V.rows == A.cols && V.cols == k && S.size() == k,
            tag + " SVD shapes");
      Matrix UtU = matmul(U.transpose(), U);
      Matrix VtV = matmul(V.transpose(), V);
      for (size_t i = 0; i < k; ++i) {
        for (size_t j = 0; j < k; ++j) {
          CHECK_NEAR(UtU(i, j), (i == j ? 1.0 : 0.0), 1e-11, tag + " U orthonormal");
          CHECK_NEAR(VtV(i, j), (i == j ? 1.0 : 0.0), 1e-11, tag + " V orthonormal");
        }
      }
      Matrix US(A.rows, k, 0.0);
      for (size_t i = 0; i < A.rows; ++i) {
        for (size_t j = 0; j < k; ++j) US(i, j) = U(i, j) * S[j];
      }
      Matrix rec = matmul(US, V.transpose());
      double err2 = 0.0, ref2 = 0.0;
      for (size_t i = 0; i < A.data.size(); ++i) {
        const double d = rec.data[i] - A.data[i];
        err2 += d * d;
        ref2 += A.data[i] * A.data[i];
      }
      const double rel = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
      CHECK(rel < 1e-12, tag + " reconstruction rel error < 1e-12");
      return S;
    };

    // Tiny-norm 5x4 matrix (||A|| ~ 1e-10; old jacobi_symmetric_eigen exited at sweep 0!)
    Matrix A_tiny(5, 4, 0.0);
    for (double& x : A_tiny.data) x = 1e-10 * nd(rng);
    auto S_tiny = verify_svd(A_tiny, "tiny-norm 1e-10");
    CHECK(S_tiny[0] > 1e-11 && S_tiny[3] > 0.0, "tiny-norm singular values non-degenerate");

    // Tiny-norm symmetric eigen directly
    Matrix Sym_tiny = matmul(A_tiny.transpose(), A_tiny);  // ~1e-20!
    std::vector<double> ev_t;
    Matrix Vt;
    jacobi_symmetric_eigen(Sym_tiny, ev_t, Vt);
    Matrix VD(4, 4, 0.0);
    for (size_t i = 0; i < 4; ++i) {
      for (size_t j = 0; j < 4; ++j) VD(i, j) = Vt(i, j) * ev_t[j];
    }
    Matrix sym_rec = matmul(VD, Vt.transpose());
    double sym_e2 = 0.0;
    for (size_t i = 0; i < Sym_tiny.data.size(); ++i) {
      double d = sym_rec.data[i] - Sym_tiny.data[i];
      sym_e2 += d * d;
    }
    CHECK(std::sqrt(sym_e2) / Sym_tiny.frobenius_norm() < 1e-11,
          "jacobi_symmetric_eigen relative tolerance works at 1e-20 norm");

    // Ill-conditioned kappa = 1e11 (old A^T A squared 1e-11 to 1e-22 and lost it completely!)
    Matrix Q1(4, 4, 0.0), Q2(4, 4, 0.0);
    for (size_t i = 0; i < 4; ++i) {
      for (size_t j = i; j < 4; ++j) {
        double a = nd(rng), b = nd(rng);
        Q1(i, j) = Q1(j, i) = a;
        Q2(i, j) = Q2(j, i) = b;
      }
    }
    std::vector<double> tmp_e;
    Matrix U_true, V_true;
    jacobi_symmetric_eigen(Q1, tmp_e, U_true);
    jacobi_symmetric_eigen(Q2, tmp_e, V_true);
    const std::array<double, 4> true_sv = {1.0, 1e-4, 1e-8, 1e-11};
    Matrix U_sig(4, 4, 0.0);
    for (size_t i = 0; i < 4; ++i) {
      for (size_t j = 0; j < 4; ++j) U_sig(i, j) = U_true(i, j) * true_sv[j];
    }
    Matrix A_ill = matmul(U_sig, V_true.transpose());
    auto S_ill = verify_svd(A_ill, "kappa=1e11");
    for (size_t j = 0; j < 4; ++j) {
      CHECK(std::abs(S_ill[j] - true_sv[j]) / true_sv[j] < 1e-3,
            "Direct one-sided Jacobi preserves sigma down to 1e-11 without kappa^2 loss");
    }

    // Rank-deficient rectangular matrices (both m > n and m < n)
    Matrix A_rank2_tall(6, 4, 0.0);
    for (size_t i = 0; i < 6; ++i) {
      const double u0 = nd(rng), u1 = nd(rng);
      A_rank2_tall(i, 0) = u0;
      A_rank2_tall(i, 1) = 2.0 * u0;  // col 1 dependent on col 0!
      A_rank2_tall(i, 2) = u1;
      A_rank2_tall(i, 3) = -0.5 * u1; // col 3 dependent on col 2!
    }
    (void)verify_svd(A_rank2_tall, "rank-2 6x4");
    (void)verify_svd(A_rank2_tall.transpose(), "rank-2 4x6");
  }

  // DraftPort UTF-8 split 4-byte emoji BPE alignment, mid-codepoint rejection, & fail-closed mismatch
  {
    // Counterexample 1: source has unsplit 4-byte emoji 4-byte UTF-8 sequence ("\xF0\x9F\x8E\x89"), target splits it across 2 BPE tokens!
    std::vector<std::pair<int, std::string>> src_emoji = {
        {1, "\xF0\x9F\x8E\x89"}, {2, " "}, {3, "hello"}, {4, " "}, {5, "world"}};
    std::vector<std::pair<int, std::string>> tgt_emoji = {
        {10, "\xF0\x9F"}, {11, "\x8E\x89"}, {12, " "}, {13, "hello"}, {14, " "}, {15, "world"}};
    const auto al_split = align_tokens_by_end_boundary(src_emoji, tgt_emoji);
    CHECK(al_split.exact_text_match, "Split emoji documents reconstruct identically");
    CHECK(al_split.pairs.size() == 5,
          "Byte-split 4-byte emoji must NOT desync subsequent tokens (all 5 boundaries pair!)");
    CHECK(al_split.pairs[0].src_pos == 0 && al_split.pairs[0].tgt_pos == 1 && al_split.pairs[0].end_char == 1,
          "Emoji end boundary pairs src[0] with tgt[1] at end_char=1");
    CHECK(al_split.pairs[4].src_pos == 4 && al_split.pairs[4].tgt_pos == 5 && al_split.pairs[4].end_byte == 16,
          "Trailing ASCII tokens remain perfectly synchronized");

    // Counterexample 2: BOTH tokenizers split 4-byte emoji after byte 2 -> mid-codepoint endpoint MUST be rejected!
    std::vector<std::pair<int, std::string>> both_split_a = {
        {1, "\xF0\x9F"}, {2, "\x8E\x89"}, {3, " ok"}};
    std::vector<std::pair<int, std::string>> both_split_b = {
        {10, "\xF0\x9F"}, {11, "\x8E\x89"}, {12, " ok"}};
    const auto al_mid = align_tokens_by_end_boundary(both_split_a, both_split_b);
    CHECK(al_mid.exact_text_match, "Mid-split documents match");
    CHECK(al_mid.pairs.size() == 2 && al_mid.pairs[0].src_pos == 1 && al_mid.pairs[0].tgt_pos == 1,
          "Mid-codepoint continuation-byte endpoint (byte 2) MUST be rejected from pairs");
    CHECK(al_mid.unpaired_src.size() == 1 && al_mid.unpaired_src[0] == 0,
          "Mid-codepoint token 0 is marked unpaired");

    // Counterexample 3: Mismatched document strings -> fail closed with 0 pairs!
    std::vector<std::pair<int, std::string>> diff_a = {{1, "foo"}, {2, "bar"}};
    std::vector<std::pair<int, std::string>> diff_b = {{1, "baz"}, {2, "qux"}};
    const auto al_diff = align_tokens_by_end_boundary(diff_a, diff_b);
    CHECK(!al_diff.exact_text_match && al_diff.pairs.empty() &&
              al_diff.unpaired_src.size() == 2 && al_diff.unpaired_tgt.size() == 2,
          "Mismatched text must fail closed with zero corrupted pairs");
  }

  // LoopKV Proposition 1 bound when seed_m0 > max(scores) (attention sink regime)
  {
    constexpr size_t N = 16, D = 32;
    Matrix V(N, D, 0.0);
    // Construct page where every group has exact scale sigma = 1.0 (range [0, 15]) and col 0 has lo = 0!
    for (size_t j = 0; j < N; ++j) {
      V(j, 0) = 0.0;   // code = 0 => hi = 0, lo = 0 (midpoint error = 1.5 * sigma = 1.5!)
      V(j, 1) = 15.0;  // sets scale = (15 - 0)/15 = 1.0
      for (size_t c = 2; c < D; ++c) V(j, c) = 4.0;  // code = 4 => hi = 1, lo = 0
    }
    const auto page = BitPlaneVPage::quantize(V, 32);
    const std::vector<double> scores(N, 0.0);  // all far logits = 0.0
    const double seed_m0 = 20.0;               // sink dominates far scores (20.0 >> 0.0)
    const auto sim = simulate_loopkv_selective_v_fetch(page, scores, /*tau=*/14.0, seed_m0);
    CHECK(sim.cold_tokens == N, "All 16 far tokens are cold under dominant sink seed_m0=20");
    CHECK(sim.max_abs_output_error <= sim.prop1_tight_bound + 1e-15,
          "Proposition 1 tight bound holds when seed_m0 > max(scores)");
    CHECK(sim.prop1_tight_bound <= sim.prop1_loose_bound + 1e-15,
          "Proposition 1 loose bound holds when seed_m0 > max(scores) (sink mass in Z & a_max!)");
    CHECK(sim.max_abs_output_error < 1e-6,
          "Actual output error is tiny under sink partition mass");
  }

  // EARS clamped backtracking, shifted-logit centered variance, & masked target bounds
  {
    // Clamped backtracking counterexample: at beta=1.0, huge logits give tiny hess (~1e-9) and positive grad
    // so raw Newton step is -4e8 << beta_min=0.05 while true minimizer is interior (~0.25) and NLL(0.05) > NLL(1.0)!
    EARSTrajectory tr;
    // 80% examples strongly favor correct token 0 (z = [20, 0]), 20% misclassified (z = [0, 20]):
    // Optimal beta* = (1/20) * ln(0.8 / 0.2) = ln(4)/20 ~= 0.06931 (T* ~= 14.427, interior in [0.05, 20]!)
    // At beta = 1.0: p(wrong) = e^{-20} ~= 2e-9 => hess ~= 400 * 2e-9 ~= 8e-7, grad ~= 0.2 * 20 = 4.0,
    // raw_step = -grad/hess ~= -5e6! And at beta_min = 0.05, NLL(0.05) = 0.8*ln(1+e^-1) + 0.2*ln(1+e^1) = 0.513 < NLL(1.0)=4.0,
    // so make beta_min = 0.001 (max_temp = 1000) where NLL(0.001) ~= ln(2) = 0.693 > NLL(beta*)!
    // Even better: with z = [15, 0] (99% right, 1% wrong): beta* = ln(99)/15 ~= 0.3063 (T* ~= 3.264),
    // NLL(1.0) = 0.01*15 = 0.15, NLL(0.05) = 0.99*ln(1+e^-0.75) + 0.01*ln(1+e^0.75) = 0.391 > NLL(1.0) = 0.15.
    // At beta=1.0: hess ~= 225 * e^-15 = 6.9e-5, grad ~= 0.15, raw_step = -2174 << beta_min=0.05!
    // Old unclamped backtracking evaluated trial_beta=0.05 on all 25 halvings, rejected ALL 25, and returned T=1.0!
    for (int i = 0; i < 100; ++i) {
      tr.positions.push_back(EARSTokenPosition{i == 0 ? 1 : 0, {15.0, 0.0}});
    }
    const double expected_beta = std::log(99.0) / 15.0;
    const double expected_T = 1.0 / expected_beta;
    auto [T_fit, nll_fit] = fit_ears_temperature({tr}, 0.05, 20.0);
    CHECK_NEAR(T_fit, expected_T, 1e-5,
               "EARS Newton solver with clamped backtracking finds exact interior T* instead of aborting at T=1");

    // Huge constant logit shift (+1e8): centered variance prevents cancellation in Hessian
    EARSTrajectory tr_shifted = tr;
    for (auto& pos : tr_shifted.positions) {
      for (double& z : pos.logits) z += 1e8;
    }
    auto [T_shift, nll_shift] = fit_ears_temperature({tr_shifted}, 0.05, 20.0);
    CHECK_NEAR(T_shift, expected_T, 1e-5, "Centered variance is invariant to +1e8 logit shift");
    CHECK_NEAR(nll_shift, nll_fit, 1e-6, "Shifted-logit NLL matches unshifted NLL");

    // Masked prompt tokens (target_token = -1) & out-of-range mask indices
    EARSTrajectory tr_masked = tr;
    tr_masked.positions.push_back(EARSTokenPosition{-1, {1.0, 2.0}});
    auto [T_mask, nll_mask] = fit_ears_temperature({tr_masked}, 0.05, 20.0);
    CHECK_NEAR(nll_mask, nll_fit, 1e-9,
               "Masked prompt token (tgt=-1) does not dilute trajectory NLL denominator");
    std::vector<std::vector<size_t>> bad_masks = {{0, 100, 999}};  // idx 100 is tgt=-1, idx 999 is OOB
    const double gain_safe = compute_ears_gain({tr_masked}, T_mask, {tr_masked}, T_mask, bad_masks);
    CHECK_NEAR(gain_safe, 0.0, 1e-12, "compute_ears_gain safely ignores masked/OOB positions");
  }

  // LoopVQ pre-fit / shape / bit-buffer guards
  {
    LoopVQConfig vcfg;
    vcfg.num_loops_coupled = 2; vcfg.subvec_dim = 8; vcfg.codebook_bits = 4; vcfg.head_dim = 16;
    LoopVQCodec unfitted(vcfg);
    std::vector<Matrix> ok_kv = {Matrix(8, 16, 0.1), Matrix(8, 16, 0.2)};
    bool caught_pack = false, caught_unpack = false, caught_shape = false, caught_trunc = false;
    try { (void)unfitted.pack(ok_kv); } catch (const std::logic_error&) { caught_pack = true; }
    LoopVQPackedCache dummy{vcfg, 8, std::vector<uint8_t>(64, 0)};
    try { (void)unfitted.unpack(dummy); } catch (const std::logic_error&) { caught_unpack = true; }
    std::vector<Matrix> bad_kv = {Matrix(8, 16, 0.1), Matrix(8, 12, 0.2)};  // wrong head_dim
    try { unfitted.fit(bad_kv); } catch (const std::invalid_argument&) { caught_shape = true; }
    unfitted.fit(ok_kv);
    auto packed = unfitted.pack(ok_kv);
    packed.packed_bits.resize(1);  // truncated!
    try { (void)unfitted.unpack(packed); } catch (const std::invalid_argument&) { caught_trunc = true; }
    CHECK(caught_pack && caught_unpack && caught_shape && caught_trunc,
          "LoopVQ enforces pre-fit, shape, and bit-buffer truncation checks");
  }

  // PASTree topological assert & full-vocab MarginalDDTree flag
  {
    PASTreeResult bad_tree;
    bad_tree.nodes = {
        PASTreeNode{0, -1, 0, 1, 0, 0, 1.0, 1.0},
        PASTreeNode{1, 2, 2, 2, 0, 0, 0.5, 0.5},  // parent_id=2 > node_id=1 (non-topological!)
        PASTreeNode{2, 0, 1, 3, 0, 0, 0.5, 0.5},
    };
    bad_tree.attn_meta = build_tree_attention_metadata(bad_tree.nodes, 0);
    bool caught_meta = false, caught_verify = false;
    try { (void)build_tree_gdn_metadata(bad_tree.nodes); } catch (const std::invalid_argument&) { caught_meta = true; }
    Matrix S0(2, 2, 0.0), Q(3, 2, 0.0), K(3, 2, 0.0), V(3, 2, 0.0);
    try {
      (void)verify_tree_gdn_inverse_free(bad_tree, S0, Q, K, V, {0, 0, 0}, {0.5, 0.5, 0.5});
    } catch (const std::invalid_argument&) { caught_verify = true; }
    CHECK(caught_meta && caught_verify, "PASTree GDN enforces topological parent_id < i");

    // Full-vocab log-prob mode in MarginalDDTree does NOT inflate top-K tail mass
    std::vector<BlockDraftStepInput> fv_steps(1);
    fv_steps[0].candidate_token_ids = {10, 11};
    fv_steps[0].marginal_logits = {std::log(0.15), std::log(0.05)};  // 80% mass in omitted vocab tail!
    fv_steps[0].marginal_logits_are_full_vocab_log_probs = true;
    const auto dd_fv = build_pastree(0, fv_steps, 3, PASTreeScoringMode::MarginalDDTree, 0);
    CHECK_NEAR(dd_fv.nodes[1].step_prob, 0.15, 1e-12,
               "MarginalDDTree with full-vocab log-probs preserves exact 0.15 without top-K inflation");
    CHECK_NEAR(dd_fv.nodes[2].step_prob, 0.05, 1e-12,
               "MarginalDDTree with full-vocab log-probs preserves exact 0.05");
  }

  // DraftPort non-finite Cholesky fail-closed & 1-pu <= 1e-15 bonus distribution
  {
    Matrix X_nan(4, 10, 1.0), Z_ok(4, 10, 1.0);
    X_nan(1, 3) = std::numeric_limits<double>::quiet_NaN();
    bool caught_nan = false;
    try { (void)DraftPortAffineMapper::fit_ridge_fixed(X_nan, Z_ok, 1e-4); }
    catch (const std::runtime_error&) { caught_nan = true; }
    CHECK(caught_nan, "fit_ridge_fixed fails closed on NaN instead of infinite Cholesky loop");

    const std::vector<double> p_near1 = {1.0 - 5e-16, 3e-16, 2e-16};
    const auto step = draftport_lossless_verify_step(p_near1, 0);
    double bonus_sum = 0.0, marg_sum = 0.0, max_diff = 0.0;
    for (size_t x = 0; x < p_near1.size(); ++x) {
      bonus_sum += step.residual_bonus_dist[x];
      marg_sum += step.exact_marginal_emitted_dist[x];
      max_diff = std::max(max_diff, std::abs(step.exact_marginal_emitted_dist[x] - p_near1[x]));
    }
    CHECK_NEAR(step.accept_prob, 1.0, 1e-15, "Degenerate 1-pu <= 1e-15 clamps accept_prob to 1.0");
    CHECK_NEAR(bonus_sum, 1.0, 1e-12, "residual_bonus_dist remains a valid normalized distribution");
    CHECK_NEAR(marg_sum, 1.0, 1e-15, "exact_marginal_emitted_dist sums to 1.0");
    CHECK(max_diff <= 1e-15, "exact_marginal_emitted_dist stays within 1e-15 of p_target");
  }

  // DSpine2 SpecDiag full-block default had_rejection guard, dist==0 Novel, & shape asserts
  {
    SpecDiagAnalyzer diag;
    SpecDiagRoundEvent ev_full_default;
    ev_full_default.proposed_block_B = 7;
    ev_full_default.accepted_draft_tokens = 7;
    // Deliberately leave default had_rejection == true!
    const auto sum = diag.summarize({ev_full_default});
    CHECK(sum.total_rejections == 0 && sum.cause_counts.empty(),
          "summarize() must not count full-block acceptance (acc == B) as rejection");

    CHECK(classify_prefix_distance_band(0) == PrefixDistanceBand::Novel,
          "prefix_retrieval_dist == 0 classifies as Novel (causal matches require d >= 1)");
    SpecDiagRoundEvent ev_d0;
    ev_d0.prefix_retrieval_dist = 0;
    ev_d0.target_entropy_nats = 0.2;
    ev_d0.first_reject_slot = 0;
    CHECK(diag.classify_rejection(ev_d0).l3_category == SpecDiagL3Category::Slot0Easy,
          "prefix_retrieval_dist == 0 is NOT misclassified as InWindowRetrieval");

    // Shape asserts on compact-WY, Token Spine, and Fused Readout
    bool caught_wy = false, caught_spine = false, caught_ro = false;
    try {
      (void)dspine2_compact_wy_linear_continuation(
          Matrix(4, 4, 0.0), Matrix(3, 8, 0.0), Matrix(3, 8, 0.0), Matrix(3, 8, 0.0), {0, 0, 0}, {0.5, 0.5, 0.5});
    } catch (const std::invalid_argument&) { caught_wy = true; }
    try {
      (void)compute_dspine2_token_spine(
          Matrix(4, 8, 0.0), std::vector<double>(6, 0.0), Matrix(3, 10, 0.0), Matrix(10, 8, 0.0), Matrix::identity(8));
    } catch (const std::invalid_argument&) { caught_spine = true; }
    try {
      (void)dspine2_fused_readout_step(
          std::vector<double>(8, 0.0), std::vector<double>(4, 0.0),
          Matrix(4, 16, 0.0), Matrix(4, 16, 0.0), Matrix(8, 4, 0.0), Matrix(5, 8, 0.0));
    } catch (const std::invalid_argument&) { caught_ro = true; }
    CHECK(caught_wy && caught_spine && caught_ro,
          "DSpine2 compact-WY, Token Spine, and Fused Readout enforce explicit shape assertions");
  }

  // LoopKV DP input validation & fail-closed NaN budgets + DraftPort empty lambda_grid guard
  {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    LoopKVByteModel bad_loops{}; bad_loops.num_loops = 0; bad_loops.num_layers = 4;
    CHECK(!solve_loopkv_knapsack_dp(bad_loops, {}, 1.0).feasible,
          "LoopKV DP fails closed on num_loops=0");
    LoopKVByteModel neg_loops{}; neg_loops.num_loops = -2; neg_loops.num_layers = 4;
    CHECK(!solve_loopkv_knapsack_dp(neg_loops, {}, 1.0).feasible,
          "LoopKV DP fails closed on negative num_loops");
    LoopKVByteModel neg_layers{}; neg_layers.num_loops = 2; neg_layers.num_layers = -1;
    CHECK(!solve_loopkv_knapsack_dp(neg_layers, {}, 1.0).feasible,
          "LoopKV DP fails closed on negative num_layers");
    LoopKVByteModel zero_grp{}; zero_grp.num_loops = 2; zero_grp.num_layers = 2; zero_grp.group_size = 0;
    CHECK(!solve_loopkv_knapsack_dp(zero_grp, {}, 1.0).feasible,
          "LoopKV DP fails closed on group_size=0 without div0");
    LoopKVByteModel ok_m{}; ok_m.num_loops = 2; ok_m.num_layers = 2;
    CHECK(!solve_loopkv_knapsack_dp(ok_m, {}, qnan).feasible,
          "LoopKV DP fails closed on max_damage=NaN");
    CHECK(!solve_loopkv_knapsack_dp(ok_m, {}, 1.0, qnan).feasible,
          "LoopKV DP fails closed on max_stored_kib=NaN");
    CHECK(!solve_loopkv_knapsack_dp(ok_m, {}, -0.01).feasible,
          "LoopKV DP fails closed on negative max_damage");
    CHECK(!solve_loopkv_knapsack_dp(ok_m, {}, 1.0, -1.0).feasible,
          "LoopKV DP fails closed on negative max_stored_kib");

    // DraftPort fit_ridge_cv with empty lambda_grid and M > n_val + 1 must not UB on front()
    Matrix X_ok(4, 20, 0.0), Z_ok(4, 20, 0.0);
    for (size_t c = 0; c < 20; ++c) {
      for (size_t r = 0; r < 4; ++r) {
        X_ok(r, c) = static_cast<double>((c + 1) * (r + 1)) * 0.1;
        Z_ok(r, c) = 2.0 * X_ok(r, c) + 0.5;
      }
    }
    const auto m_empty_grid = DraftPortAffineMapper::fit_ridge_cv(X_ok, Z_ok, {});
    CHECK(std::isfinite(m_empty_grid.selected_lambda) && m_empty_grid.selected_lambda > 0.0,
          "fit_ridge_cv handles empty lambda_grid safely");
    CHECK(m_empty_grid.relative_error(X_ok, Z_ok) < 1e-3,
          "fit_ridge_cv with empty lambda_grid still recovers linear map");
  }

  std::cout << "[PASS] Test 8: Numerical & Edge-Case Regressions\n";
  ++g_tests_passed;
}

int main() {
  test_uloop_and_ears();
  test_latentloop_asymmetric_allocator();
  test_loopkv_dp_and_v_fetch();
  test_loopvq_sub1bit_codec();
  test_pastree_and_tree_gdn();
  test_draftport_mapper_and_tokenizer();
  test_dspine2_and_specdiag();
  test_edge_case_regressions();
  std::cout << "\nALL " << g_tests_passed << "/8 SUITES PASSED WITH ZERO ERRORS.\n";
  return 0;
}
