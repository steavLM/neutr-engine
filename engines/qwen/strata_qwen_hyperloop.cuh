// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_qwen_hyperloop.cuh — Reflexive Per-Token Looped-Transformer Runtime
//                             for Qwen4-35B-A3B (Desktop CUDA/HIP)
//
// Desktop-only production implementation combining three orthogonal primitives
// strictly behind opt-in `STRATA_HYPERLOOP=1` (default 0 = 0-bit diff baseline):
//
//   1. Reflexive Per-Token Bellman Loop-Depth Controller (T(t) in {1..T_max}):
//      Maps token uncertainty (top-1 probability / top-2 logit margin) and
//      per-pass residual velocity delta_p = ||s_p - s_{p-1}|| / (||s_{p-1}|| + eps)
//      against marginal pass cost lambda_step to pick T(t) in {1..T_max} and
//      halt monotonically once marginal expected gain drops below cost.
//
//   2. U-Loop Non-Uniform Suffix Spans (arXiv:2612.41726):
//      - Pass 0 executes the full core [core_start, core_end).
//      - Intermediate passes 1 <= p < T-1 execute contracted/expanding suffix
//        spans [span_start(p), core_end) aligned to Qwen4's 4-layer block phase
//        (3 GDN + 1 Full-Attn), reducing intermediate core layer compute while
//        terminating at common core_end.
//      - Final pass p == T-1 ALWAYS executes the full core [core_start, core_end).
//      - Anchored re-entry (Eq. 5-6):
//          h_reentry = (1 - eta) * h_anchor + eta * y_prev,   eta = 1 / T
//        satisfying exact deviation identity:
//          ||h_reentry - h_anchor||_2 == eta * ||y_prev - h_anchor||_2.
//
//   3. LatentLoop Asymmetric Early-Visit MoE Expert Thinning (arXiv:2610.19975):
//      - On non-final core passes (0 <= pass < T-1), thins routed MoE to
//        `early_top_k` (default 4) with exact Parseval L1 renormalization.
//      - Hard final-pass guarantee: pass == T-1 (and all Prelude/Coda layers)
//        ALWAYS execute full model K=8 routed experts!
//
// Invariants:
//   - Default OFF (STRATA_HYPERLOOP=0): 0-bit diff vs baseline engine.
//   - Zero external runtime or training dependencies; desktop-only CUDA/HIP.
//   - Zero raw getenv(): parsed once via strata_env_* helpers.
// =============================================================================

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include "strata_gpu_compat.cuh"
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

#include "../common/strata_env.h"

namespace strata {
namespace hyperloop {

static constexpr int32_t kHyperLoopMaxSupportedT = 8;
static constexpr int32_t kQwen4BlockPhase        = 4;  // 3 GDN + 1 Full-Attn per block

// -----------------------------------------------------------------------------
// Configuration (Parsed Once at Startup; Default OFF)
// -----------------------------------------------------------------------------
struct HyperLoopConfig {
  bool    enabled                  = false;  // STRATA_HYPERLOOP (default 0 = OFF)
  int32_t max_T                    = 4;      // STRATA_HYPERLOOP_MAX_T (clamped 1..8)
  float   cost_lambda              = 0.15f;  // STRATA_HYPERLOOP_COST_LAMBDA (Bellman step cost)
  bool    uloop_enabled            = true;   // STRATA_HYPERLOOP_ULOOP (non-uniform suffix spans)
  int32_t early_top_k              = 4;      // STRATA_HYPERLOOP_EARLY_TOPK (LatentLoop non-final pass K, clamped 2..8)
  bool    argmax_cert_enabled      = false;  // STRATA_HYPERLOOP_ARGMAX_CERT (default 0 = OFF, :8086 only)
  float   argmax_w_diff_norm_bound = 2.0f;   // STRATA_HYPERLOOP_WDIFF_BOUND (clamped [0.01, 100.0], default 2.0)

  static inline HyperLoopConfig defaults() noexcept {
    return HyperLoopConfig{};
  }

  static inline HyperLoopConfig from_env(bool allow_lossy_8086 = true) {
    HyperLoopConfig c = defaults();
    c.enabled       = strata_env_bool("STRATA_HYPERLOOP", false);
    c.max_T         = strata_env_int("STRATA_HYPERLOOP_MAX_T", 4, 1, kHyperLoopMaxSupportedT);
    c.cost_lambda   = strata_env_float("STRATA_HYPERLOOP_COST_LAMBDA", 0.15f, 0.0f, 10.0f);
    c.uloop_enabled = strata_env_bool("STRATA_HYPERLOOP_ULOOP", true);
    c.early_top_k   = strata_env_int("STRATA_HYPERLOOP_EARLY_TOPK", 4, 2, 8);
    if (allow_lossy_8086) {
      c.argmax_cert_enabled      = strata_env_bool("STRATA_HYPERLOOP_ARGMAX_CERT", false);
      c.argmax_w_diff_norm_bound = strata_env_float("STRATA_HYPERLOOP_WDIFF_BOUND", 2.0f, 0.01f, 100.0f);
    }
    return c;
  }
};

// -----------------------------------------------------------------------------
// Band 6 Exact Greedy Argmax Early-Exit Halt Certificate
// -----------------------------------------------------------------------------
struct HyperLoopHaltCertInput {
  float top1_logit        = 0.0f;
  float top2_logit        = 0.0f;
  float hidden_norm       = 0.0f;
  float w_diff_norm_bound = 0.0f;    // All-challenger upper bound max_{j != k} ||w_j - w_k||_2 (0.0f => use cfg.argmax_w_diff_norm_bound)
  bool  use_support_cert  = false;   // true => evaluate all-challenger worst_challenger_support
  float sigma_diff        = 1.0e30f; // worst_challenger_support = max_{j != k} (sigma_O(w_j - w_k) + beta_j - beta_k) (or max_{j != k} sigma_O(w_j - w_k) with additive beta_diff)
  float beta_diff         = 0.0f;    // Optional additive bias bound (0.0f when folded into sigma_diff)
};

// Exact Band 6 Greedy Argmax Early-Exit Halt Certificate (all-challenger isotropic L2 output ball):
//   Requires `w_diff_norm_bound >= max_{j != k} ||w_j - w_k||_2` across ALL challengers j != k in V
//   (e.g., `2 * max_v ||w_v||_2`, NOT runner-up-only `||w_2 - w_1||_2`), so since z_j <= top2_logit
//   for every j != k, checking:
//     (top2_logit - top1_logit) + (residual_vel * hidden_norm) * w_diff_norm_bound < 0
//   certifies zero greedy argmax flips against the ENTIRE vocabulary!
//   Fails closed (returns false, *out_cert_margin = +1e30f) on NaN/Inf, negative
//   residual_vel/hidden_norm, non-positive w_diff_norm_bound, or non-negative margin.
inline bool certify_hyperloop_early_halt(float  top1_logit,
                                         float  top2_logit,
                                         float  residual_vel,
                                         float  hidden_norm,
                                         float  w_diff_norm_bound,
                                         float* out_cert_margin = nullptr) noexcept {
  if (out_cert_margin) *out_cert_margin = 1.0e30f;
  if (!std::isfinite(top1_logit) || !std::isfinite(top2_logit) ||
      !std::isfinite(residual_vel) || !std::isfinite(hidden_norm) ||
      !std::isfinite(w_diff_norm_bound)) {
    return false;
  }
  if (residual_vel < 0.0f || hidden_norm < 0.0f || !(w_diff_norm_bound > 0.0f)) {
    return false;
  }
  const double r_pass = static_cast<double>(residual_vel) * static_cast<double>(hidden_norm);
  if (!std::isfinite(r_pass) || r_pass < 0.0) return false;
  const double margin = (static_cast<double>(top2_logit) - static_cast<double>(top1_logit)) +
                        r_pass * static_cast<double>(w_diff_norm_bound);
  if (!std::isfinite(margin)) return false;
  const float margin_f32 = static_cast<float>(margin);
  if (!std::isfinite(margin_f32)) return false;
  if (out_cert_margin) *out_cert_margin = margin_f32;
  return (margin < 0.0) && (margin_f32 < 0.0f);
}

// Exact Band 6 Greedy Argmax Early-Exit Halt Certificate (all-challenger directional support form):
//   Certifies worst_challenger_support = max_{j != k} (sigma_O(w_j - w_k) + beta_j - beta_k) < 0
//   (or `worst_challenger_support + beta_diff < 0` when bias bound is supplied separately).
//   Fail-closed on NaN/Inf.
inline bool certify_hyperloop_early_halt_support(float  worst_challenger_support,
                                                 float  beta_diff = 0.0f,
                                                 float* out_cert_margin = nullptr) noexcept {
  if (out_cert_margin) *out_cert_margin = 1.0e30f;
  if (!std::isfinite(worst_challenger_support) || !std::isfinite(beta_diff)) {
    return false;
  }
  const double margin = static_cast<double>(worst_challenger_support) + static_cast<double>(beta_diff);
  if (!std::isfinite(margin)) return false;
  const float margin_f32 = static_cast<float>(margin);
  if (!std::isfinite(margin_f32)) return false;
  if (out_cert_margin) *out_cert_margin = margin_f32;
  return (margin < 0.0) && (margin_f32 < 0.0f);
}

// -----------------------------------------------------------------------------
// 1. Reflexive Per-Token Bellman Loop-Depth Controller (Hole-Free + Lockstep)
// -----------------------------------------------------------------------------
struct HyperLoopBellmanDecision {
  int32_t chosen_T        = 1;
  int32_t min_hole_free_T = 1;
  float   uncertainty     = 0.0f;
  float   net_value       = 0.0f;
};

// Safety capabilities required before contracting intermediate U-Loop passes
// (span_start > core_start). Both MUST hold simultaneously:
//   - kv_gdn_hole_free_bank: skipped [core_start..span_start) will NOT leave
//     unwritten KV/GDN holes or desynchronize shared ep banks across layers
//     (e.g., dual-bank cloned state, read-only pass, or num_state_slots == 0).
//   - anchor_manifold_aligned: re-entry anchor & entry projection match
//     span_start (NOT L(core_start-1) injected directly into L(span_start)).
struct ULoopSafetyCaps {
  bool kv_gdn_hole_free_bank   = false;
  bool anchor_manifold_aligned = false;
};

// Hole-free minimum pass count for a slot with `avail_T` horizon and
// `num_state_slots` persistent extra KV+GDN loop banks.
// Without per-position bank cloning into unvisited extra banks, exiting at
// T < 1 + min(avail_T - 1, num_state_slots) leaves unwritten KV/GDN holes at
// `pos` that corrupt subsequent tokens at pos' > pos running deeper passes.
inline constexpr int32_t hole_free_min_loop_passes(int32_t avail_T,
                                                   int32_t num_state_slots,
                                                   bool    has_bank_clone = false) noexcept {
  if (avail_T <= 1) return 1;
  if (has_bank_clone || num_state_slots <= 0) return 1;
  const int32_t extra_banks = (avail_T - 1 < num_state_slots) ? (avail_T - 1) : num_state_slots;
  return 1 + extra_banks;
}

// Contracted U-Loop spans are legal ONLY on intermediate passes (1 <= p < T-1)
// when BOTH KV/GDN hole-freedom AND anchor-manifold alignment are certified.
inline constexpr bool can_contract_uloop_pass(int32_t pass_idx,
                                              int32_t total_T,
                                              int32_t num_state_slots,
                                              const ULoopSafetyCaps& caps) noexcept {
  if (total_T < 3 || pass_idx <= 0 || pass_idx >= total_T - 1) return false;
  if (!caps.anchor_manifold_aligned) return false;
  if (!caps.kv_gdn_hole_free_bank && num_state_slots > 0) return false;
  return true;
}

// Compute relative pass cost factor for pass p in [0..T-1] when U-Loop and/or LatentLoop
// are active (cheaper intermediate passes lower marginal Bellman step cost!).
inline float relative_pass_cost(int32_t pass_idx,
                                int32_t total_T,
                                int32_t core_start,
                                int32_t core_end,
                                int32_t model_K,
                                const HyperLoopConfig& cfg,
                                int32_t num_state_slots = 0,
                                ULoopSafetyCaps caps = ULoopSafetyCaps{}) noexcept {
  if (pass_idx <= 0 || total_T <= 1) return 1.0f;
  const int32_t core_len = std::max<int32_t>(1, core_end - core_start);
  float layer_frac = 1.0f;
  if (cfg.uloop_enabled && can_contract_uloop_pass(pass_idx, total_T, num_state_slots, caps) &&
      core_len >= 2 * kQwen4BlockPhase) {
    // Contract-then-expand suffix ratio (matches build_uloop_span below)
    const float frac = static_cast<float>(pass_idx) / static_cast<float>(total_T - 1);
    const int32_t raw_w = std::max<int32_t>(kQwen4BlockPhase,
        static_cast<int32_t>(std::round(static_cast<float>(core_len) * (0.25f + 0.50f * frac))));
    const int32_t aligned_w = std::min<int32_t>(
        core_len - kQwen4BlockPhase,
        std::max<int32_t>(kQwen4BlockPhase, (raw_w / kQwen4BlockPhase) * kQwen4BlockPhase));
    layer_frac = static_cast<float>(aligned_w) / static_cast<float>(core_len);
  }
  float moe_frac = 1.0f;
  if (pass_idx < total_T - 1 && model_K > 0 && cfg.early_top_k < model_K) {
    // MoE accounts for ~60% of core layer cost on Qwen4-35B-A3B
    const float k_ratio = static_cast<float>(cfg.early_top_k) / static_cast<float>(model_K);
    moe_frac = 0.40f + 0.60f * k_ratio;
  }
  return layer_frac * moe_frac;
}

// Reflexive per-token Bellman depth selection T(t) in {min_hole_free_T .. min(max_T, avail_max_T)}.
// Maximizes: V(T) = U(p1, margin) * (1 - gamma^(T-1)) - cost_lambda * sum_{p=1}^{T-1} c_pass(p)
// subject to T >= min_hole_free_T so persistent multi-bank KV/GDN states never develop holes!
inline int32_t select_bellman_loop_depth(float top1_prob,
                                         float top2_margin,
                                         const HyperLoopConfig& cfg,
                                         int32_t avail_max_T = kHyperLoopMaxSupportedT,
                                         int32_t core_start = 4,
                                         int32_t core_end = 36,
                                         int32_t model_K = 8,
                                         HyperLoopBellmanDecision* out = nullptr,
                                         int32_t min_hole_free_T = 1,
                                         int32_t num_state_slots = 0,
                                         ULoopSafetyCaps caps = ULoopSafetyCaps{}) noexcept {
  const int32_t t_cap = std::max<int32_t>(
      1, std::min<int32_t>(cfg.max_T, std::min<int32_t>(avail_max_T, kHyperLoopMaxSupportedT)));
  const int32_t eff_min_T = std::max<int32_t>(1, std::min<int32_t>(min_hole_free_T, t_cap));
  HyperLoopBellmanDecision dec{};
  dec.chosen_T        = eff_min_T;
  dec.min_hole_free_T = eff_min_T;
  if (!cfg.enabled) {
    dec.chosen_T = 1;
    dec.min_hole_free_T = 1;
    if (out) *out = dec;
    return 1;
  }
  if (t_cap <= eff_min_T) {
    if (out) *out = dec;
    return eff_min_T;
  }

  const float p1 = std::isfinite(top1_prob)
      ? std::max<float>(0.0f, std::min<float>(1.0f, top1_prob))
      : 0.5f;
  const float mrg = std::isfinite(top2_margin)
      ? std::max<float>(0.0f, top2_margin)
      : 0.0f;

  // Bounded uncertainty score U in [0, 1]: high when p1 is low or top1-top2 margin is tight.
  const float u_prob = 1.0f - p1;
  const float u_mrg  = std::exp(-0.5f * mrg);
  const float U = std::max<float>(0.0f, std::min<float>(1.0f, 0.65f * u_prob + 0.35f * u_mrg));
  dec.uncertainty = U;

  // Diminishing-returns decay per extra loop pass (matches empirical Looped-Transformer gain curve)
  constexpr float kGainDecay = 0.55f;
  auto eval_v = [&](int32_t T) -> float {
    if (T <= 1) return 0.0f;
    const float expected_gain = U * (1.0f - std::pow(kGainDecay, static_cast<float>(T - 1)));
    float cum_cost = 0.0f;
    for (int32_t p = 1; p < T; ++p) {
      cum_cost += relative_pass_cost(p, T, core_start, core_end, model_K, cfg, num_state_slots, caps);
    }
    return expected_gain - cfg.cost_lambda * cum_cost;
  };

  float best_val = eval_v(eff_min_T);
  int32_t best_T = eff_min_T;
  for (int32_t T = eff_min_T + 1; T <= t_cap; ++T) {
    const float net_v = eval_v(T);
    if (net_v > best_val) {
      best_val = net_v;
      best_T = T;
    }
  }
  dec.chosen_T  = best_T;
  dec.net_value = best_val;
  if (out) *out = dec;
  return best_T;
}

// Lockstep batch/verify Bellman depth selector for M >= 1 tokens:
// Computes uniform T_batch = max_{m in [0..M)} T(m) >= min_hole_free_T so all M rows
// execute identical loop passes with zero mixed halted/active KV/GDN corruption or LoopCD clobber.
inline int32_t select_bellman_loop_depth_batch(const float* top1_probs,
                                               const float* top2_margins,
                                               int32_t M,
                                               const HyperLoopConfig& cfg,
                                               int32_t avail_max_T = kHyperLoopMaxSupportedT,
                                               int32_t core_start = 4,
                                               int32_t core_end = 36,
                                               int32_t model_K = 8,
                                               int32_t min_hole_free_T = 1,
                                               int32_t num_state_slots = 0,
                                               ULoopSafetyCaps caps = ULoopSafetyCaps{}) noexcept {
  if (!cfg.enabled) return 1;
  const int32_t t_cap = std::max<int32_t>(
      1, std::min<int32_t>(cfg.max_T, std::min<int32_t>(avail_max_T, kHyperLoopMaxSupportedT)));
  const int32_t eff_min_T = std::max<int32_t>(1, std::min<int32_t>(min_hole_free_T, t_cap));
  if (M <= 0 || top1_probs == nullptr || top2_margins == nullptr) return eff_min_T;
  int32_t worst_T = eff_min_T;
  for (int32_t m = 0; m < M; ++m) {
    const int32_t tm = select_bellman_loop_depth(
        top1_probs[m], top2_margins[m], cfg, avail_max_T,
        core_start, core_end, model_K, nullptr, eff_min_T, num_state_slots, caps);
    if (tm > worst_T) worst_T = tm;
  }
  return worst_T;
}

// Single-horizon in-distribution Bellman depth selector over strictly {1, base_T}:
//   - NEVER turns on looping when base_T <= 1 (always returns 1).
//   - NEVER upgrades above base_T and NEVER down-shifts base_T to a different 1 < target_T < base_T
//     when base_T > min(avail_max_T, cfg.max_T, kHyperLoopMaxSupportedT) ([P0-1]: returns base_T unchanged).
//   - NEVER exits mid-horizon (e.g. T=2 when base_T=3) directly into Coda; compares ONLY {1, base_T}
//     using exact Bellman value V(base_T) vs V(1) = 0, paired with exact hole-free KV/GDN/QSA
//     bank propagation when T = 1 is selected!
//   - When `attn_escalate` is true (Attention Lock vs. Mirror monitor), overrides high p1 -> base_T.
inline int32_t select_bellman_in_horizon_depth(int32_t base_T,
                                               float top1_prob,
                                               float top2_margin,
                                               const HyperLoopConfig& cfg,
                                               int32_t avail_max_T = kHyperLoopMaxSupportedT,
                                               int32_t core_start = 4,
                                               int32_t core_end = 36,
                                               int32_t model_K = 8,
                                               HyperLoopBellmanDecision* out = nullptr,
                                               int32_t num_state_slots = 0,
                                               ULoopSafetyCaps caps = ULoopSafetyCaps{},
                                               bool attn_escalate = false) noexcept {
  HyperLoopBellmanDecision dec{};
  dec.chosen_T        = 1;
  dec.min_hole_free_T = 1;
  if (!cfg.enabled || base_T <= 1) {
    if (out) *out = dec;
    return 1;
  }
  const int32_t ceiling_T = std::min<int32_t>(
      avail_max_T, std::min<int32_t>(cfg.max_T, kHyperLoopMaxSupportedT));
  // [P0-1] Never down-shift a configured horizon base_T to a different 1 < target_T < base_T:
  // return base_T unchanged so decode stays 100% horizon-consistent with prefill.
  if (base_T > ceiling_T) {
    dec.chosen_T = base_T;
    if (out) *out = dec;
    return base_T;
  }
  const int32_t target_T = base_T;
  if (attn_escalate) {
    dec.chosen_T    = target_T;
    dec.uncertainty = 1.0f;
    dec.net_value   = 1.0f;
    if (out) *out = dec;
    return target_T;
  }

  const float p1 = std::isfinite(top1_prob)
      ? std::max<float>(0.0f, std::min<float>(1.0f, top1_prob))
      : 0.5f;
  const float mrg = std::isfinite(top2_margin)
      ? std::max<float>(0.0f, top2_margin)
      : 0.0f;

  const float u_prob = 1.0f - p1;
  const float u_mrg  = std::exp(-0.5f * mrg);
  const float U = std::max<float>(0.0f, std::min<float>(1.0f, 0.65f * u_prob + 0.35f * u_mrg));
  dec.uncertainty = U;

  constexpr float kGainDecay = 0.55f;
  const float expected_gain = U * (1.0f - std::pow(kGainDecay, static_cast<float>(target_T - 1)));
  float cum_cost = 0.0f;
  for (int32_t p = 1; p < target_T; ++p) {
    cum_cost += relative_pass_cost(p, target_T, core_start, core_end, model_K, cfg, num_state_slots, caps);
  }
  const float v_target = expected_gain - cfg.cost_lambda * cum_cost;
  if (v_target > 0.0f) {
    dec.chosen_T  = target_T;
    dec.net_value = v_target;
  } else {
    dec.chosen_T  = 1;
    dec.net_value = 0.0f;
  }
  if (out) *out = dec;
  return dec.chosen_T;
}

// Lockstep batch in-horizon Bellman depth selector over strictly {1, base_T}:
// Returns base_T if ANY active slot/token needs base_T (or triggers attn_escalate); returns 1 ONLY if ALL M lanes are confident.
inline int32_t select_bellman_in_horizon_depth_batch(int32_t base_T,
                                                     const float* top1_probs,
                                                     const float* top2_margins,
                                                     int32_t M,
                                                     const HyperLoopConfig& cfg,
                                                     int32_t avail_max_T = kHyperLoopMaxSupportedT,
                                                     int32_t core_start = 4,
                                                     int32_t core_end = 36,
                                                     int32_t model_K = 8,
                                                     int32_t num_state_slots = 0,
                                                     ULoopSafetyCaps caps = ULoopSafetyCaps{},
                                                     bool attn_escalate = false) noexcept {
  if (!cfg.enabled || base_T <= 1) return 1;
  const int32_t ceiling_T = std::min<int32_t>(
      avail_max_T, std::min<int32_t>(cfg.max_T, kHyperLoopMaxSupportedT));
  if (base_T > ceiling_T) return base_T;
  const int32_t target_T = base_T;
  if (attn_escalate) return target_T;
  if (M <= 0 || top1_probs == nullptr || top2_margins == nullptr) return target_T;
  int32_t worst_T = 1;
  for (int32_t m = 0; m < M; ++m) {
    const int32_t tm = select_bellman_in_horizon_depth(
        base_T, top1_probs[m], top2_margins[m], cfg, avail_max_T,
        core_start, core_end, model_K, nullptr, num_state_slots, caps, false);
    if (tm > worst_T) worst_T = tm;
    if (worst_T >= target_T) return target_T;
  }
  return worst_T;
}

// Mid-loop velocity continuation gate after completing pass `completed_pass` (0-based).
// Enforces the bank-floor invariant: NEVER halts before `completed_pass + 1 >= min(min_hole_free_T, target_T)`.
// When `cfg.argmax_cert_enabled` is true (`STRATA_HYPERLOOP_ARGMAX_CERT=1`), an early halt
// (`completed_pass + 1 < target_T`) is allowed ONLY when the Band 6 greedy argmax certificate holds
// (fail-closed if `cert_in == nullptr` or any input is invalid/non-finite).
// When `cfg.argmax_cert_enabled == false` (default): 100% 0-bit identical to baseline!
inline bool should_continue_loop_pass(int32_t completed_pass,
                                      int32_t target_T,
                                      float   residual_velocity,
                                      float   top1_prob,
                                      const HyperLoopConfig& cfg,
                                      int32_t min_hole_free_T = 1,
                                      const HyperLoopHaltCertInput* cert_in = nullptr) noexcept {
  if (!cfg.enabled) return false;
  if (completed_pass < 0 || completed_pass + 1 >= target_T) return false;
  const int32_t eff_min_T = std::max<int32_t>(1, std::min<int32_t>(min_hole_free_T, target_T));
  if (completed_pass + 1 < eff_min_T) return true;  // Must finish writing all persistent KV/GDN banks!

  bool bellman_continue = false;
  if (std::isfinite(residual_velocity) && residual_velocity > 0.0f) {
    const float p1 = std::isfinite(top1_prob)
        ? std::max<float>(0.0f, std::min<float>(1.0f, top1_prob))
        : 0.5f;
    const float decay = std::pow(0.65f, static_cast<float>(completed_pass));
    const float marginal_gain = (1.0f - 0.5f * p1) * residual_velocity * decay;
    bellman_continue = (marginal_gain > (0.25f * cfg.cost_lambda));
  }

  if (!cfg.argmax_cert_enabled) {
    return bellman_continue;
  }
  if (bellman_continue) return true;
  if (cert_in == nullptr || !std::isfinite(residual_velocity) || residual_velocity < 0.0f) {
    return true;  // Fail closed: cannot certify early halt without valid finite inputs
  }
  if (cert_in->use_support_cert) {
    return !certify_hyperloop_early_halt_support(cert_in->sigma_diff, cert_in->beta_diff);
  }
  if (!std::isfinite(cert_in->w_diff_norm_bound) || cert_in->w_diff_norm_bound < 0.0f) {
    return true;  // Fail closed on invalid w_diff_norm_bound override
  }
  const float eff_w_bound = (cert_in->w_diff_norm_bound > 0.0f)
                                ? cert_in->w_diff_norm_bound
                                : cfg.argmax_w_diff_norm_bound;
  return !certify_hyperloop_early_halt(
      cert_in->top1_logit, cert_in->top2_logit, residual_velocity,
      cert_in->hidden_norm, eff_w_bound);
}

// Lockstep batch/verify mid-loop continuation gate for M >= 1 tokens:
// Continues ALL M tokens in lockstep if bank floor not yet reached OR if ANY token has non-finite
// velocity or has not converged (or fails Band 6 argmax cert when `cfg.argmax_cert_enabled == true`);
// halts ONLY when ALL M tokens converge cleanly together.
inline bool should_continue_loop_pass_batch(int32_t completed_pass,
                                            int32_t target_T,
                                            const float* velocities,
                                            const float* top1_probs,
                                            int32_t M,
                                            const HyperLoopConfig& cfg,
                                            int32_t min_hole_free_T = 1,
                                            const HyperLoopHaltCertInput* cert_inputs = nullptr) noexcept {
  if (!cfg.enabled) return false;
  if (completed_pass < 0 || completed_pass + 1 >= target_T) return false;
  const int32_t eff_min_T = std::max<int32_t>(1, std::min<int32_t>(min_hole_free_T, target_T));
  if (completed_pass + 1 < eff_min_T) return true;
  if (M <= 0 || velocities == nullptr || top1_probs == nullptr) {
    return cfg.argmax_cert_enabled ? true : false;
  }
  if (cfg.argmax_cert_enabled && cert_inputs == nullptr) {
    return true;  // Fail closed: cannot certify early halt without per-row cert inputs
  }
  for (int32_t m = 0; m < M; ++m) {
    if (!std::isfinite(velocities[m])) return true;  // Fail-safe lockstep continue on non-finite velocity
    const HyperLoopHaltCertInput* ci = (cert_inputs != nullptr) ? &cert_inputs[m] : nullptr;
    if (should_continue_loop_pass(completed_pass, target_T, velocities[m], top1_probs[m], cfg, eff_min_T, ci)) {
      return true;
    }
  }
  return false;
}

// -----------------------------------------------------------------------------
// 2. U-Loop Non-Uniform Suffix Spans & Anchored Re-Entry (arXiv:2612.41726)
// -----------------------------------------------------------------------------
struct ULoopSpan {
  int32_t span_start       = 0;     // Inclusive layer index in [core_start, core_end)
  int32_t span_end         = 0;     // Exclusive layer index == core_end (ALWAYS!)
  bool    is_final_pass    = true;  // True iff pass_idx == total_T - 1
  bool    anchored_reentry = false; // True iff pass_idx >= 1
  bool    contracted       = false; // True iff span_start > core_start
  float   reentry_eta      = 1.0f;  // Eq. (5): eta = 1 / total_T

  inline int32_t width() const noexcept {
    return (span_end > span_start) ? (span_end - span_start) : 0;
  }
};

// Build the half-open core layer span [span_start, span_end) for 0-based pass_idx in [0..total_T-1].
// Hard correctness invariants:
//   - span_end == core_end ALWAYS (never skips core_end - 1 where save_sprev / apply_loop_cd run!).
//   - Pass 0 and final pass (total_T - 1) ALWAYS cover the full core [core_start, core_end).
//   - Intermediate passes 1 <= p < total_T - 1 contract ONLY when `uloop_enabled` AND
//     `can_contract_uloop_pass(pass_idx, total_T, num_state_slots, caps)` holds (preventing
//     multi-bank KV/GDN holes, ep=1 desync, and L3->L20 anchor manifold mismatch).
inline ULoopSpan build_uloop_span(int32_t pass_idx,
                                  int32_t total_T,
                                  int32_t core_start,
                                  int32_t core_end,
                                  bool    uloop_enabled,
                                  int32_t num_state_slots = 0,
                                  ULoopSafetyCaps caps = ULoopSafetyCaps{}) noexcept {
  ULoopSpan sp{};
  sp.span_start       = core_start;
  sp.span_end         = core_end;  // Hard invariant: ALWAYS terminates at core_end!
  sp.is_final_pass    = (total_T <= 1) || (pass_idx >= total_T - 1);
  sp.anchored_reentry = (total_T >= 2) && (pass_idx >= 1);
  sp.contracted       = false;
  sp.reentry_eta      = (total_T >= 1) ? (1.0f / static_cast<float>(total_T)) : 1.0f;

  const int32_t core_len = core_end - core_start;
  if (!uloop_enabled || !can_contract_uloop_pass(pass_idx, total_T, num_state_slots, caps) ||
      core_len < 2 * kQwen4BlockPhase) {
    return sp;
  }

  // Contract-then-expand suffix schedule (only when hole-free KV/GDN & manifold-aligned):
  const float frac = static_cast<float>(pass_idx) / static_cast<float>(total_T - 1);
  const float target_ratio = 0.25f + 0.50f * frac;  // in (0.25, 0.75) for intermediate passes
  int32_t raw_w = static_cast<int32_t>(std::round(static_cast<float>(core_len) * target_ratio));
  // Align width to Qwen4's 4-layer block phase (3 GDN + 1 Full-Attn)
  int32_t aligned_w = (raw_w / kQwen4BlockPhase) * kQwen4BlockPhase;
  if (aligned_w < kQwen4BlockPhase) aligned_w = kQwen4BlockPhase;
  if (aligned_w >= core_len) aligned_w = core_len - kQwen4BlockPhase;
  sp.span_start = core_end - aligned_w;
  sp.contracted = (sp.span_start > core_start);
  return sp;
}

// Exact U-Loop Anchored Re-Entry (arXiv:2612.41726 Eq. 5-6):
//   h_out[i] = (1 - eta) * anchor[i] + eta * y_prev[i],   eta = 1 / total_T
// Guarantees exact norm deviation identity:
//   ||h_out - anchor||_2 == eta * ||y_prev - anchor||_2
inline void anchored_reentry_mix_host(const float* anchor,
                                      const float* y_prev,
                                      float*       h_out,
                                      size_t       dim,
                                      int32_t      total_T,
                                      double*      out_dev_norm = nullptr,
                                      double*      out_expected_norm = nullptr) noexcept {
  const double eta = (total_T >= 1) ? (1.0 / static_cast<double>(total_T)) : 1.0;
  const double one_m_eta = 1.0 - eta;
  double dev_sq = 0.0;
  double raw_sq = 0.0;
  for (size_t i = 0; i < dim; ++i) {
    const double a = static_cast<double>(anchor[i]);
    const double y = static_cast<double>(y_prev[i]);
    const double h = one_m_eta * a + eta * y;
    h_out[i] = static_cast<float>(h);
    const double d1 = static_cast<double>(h_out[i]) - a;
    const double d2 = y - a;
    dev_sq += d1 * d1;
    raw_sq += d2 * d2;
  }
  if (out_dev_norm)      *out_dev_norm      = std::sqrt(dev_sq);
  if (out_expected_norm) *out_expected_norm = eta * std::sqrt(raw_sq);
}

// -----------------------------------------------------------------------------
// 3. LatentLoop Asymmetric Early-Visit MoE Expert Thinning (arXiv:2610.19975)
// -----------------------------------------------------------------------------
// Returns the effective active MoE top-K for layer `il` on loop pass `pass_idx` of `total_T`.
// Hard guarantee:
//   - Final pass (`pass_idx >= total_T - 1`) ALWAYS returns full `model_K` (e.g. K=8).
//   - Prelude (`il < core_start`), Coda (`il >= core_end`), T <= 1, or disabled config
//     ALWAYS return full `model_K`.
//   - Non-final core visits (`0 <= pass_idx < total_T - 1`) thin to `cfg.early_top_k`.
inline int32_t effective_latentloop_topk(int32_t pass_idx,
                                         int32_t total_T,
                                         int32_t il,
                                         int32_t core_start,
                                         int32_t core_end,
                                         int32_t model_K,
                                         const HyperLoopConfig& cfg) noexcept {
  if (!cfg.enabled || total_T <= 1 || model_K <= 0) return model_K;
  if (pass_idx < 0 || pass_idx >= total_T - 1) return model_K;  // Final pass: ALWAYS full K!
  if (il < core_start || il >= core_end) return model_K;        // Prelude/Coda: ALWAYS full K!
  const int32_t ek = std::max<int32_t>(2, std::min<int32_t>(cfg.early_top_k, model_K));
  return ek;
}

// Host evaluator for LatentLoop top-K thinning with exact L1 renormalization
inline int32_t apply_latentloop_topk_host(int32_t* ids,
                                          float*   weights,
                                          int32_t  model_K,
                                          int32_t  eff_k) noexcept {
  if (ids == nullptr || weights == nullptr || model_K <= 0 || model_K > 16) return 0;
  if (eff_k >= model_K) {
    int32_t c = 0;
    for (int32_t k = 0; k < model_K; ++k) {
      if (ids[k] >= 0) ++c;
    }
    return c;
  }
  struct Entry { int32_t id; float w; };
  Entry arr[16]{};
  float orig_sum = 0.0f;
  int32_t n_valid = 0;
  for (int32_t k = 0; k < model_K; ++k) {
    if (ids[k] >= 0 && std::isfinite(weights[k]) && weights[k] > 0.0f) {
      arr[n_valid++] = Entry{ids[k], weights[k]};
      orig_sum += weights[k];
    }
  }
  if (n_valid <= eff_k || orig_sum <= 1e-12f) return n_valid;

  std::sort(arr, arr + n_valid, [](const Entry& a, const Entry& b) {
    if (a.w != b.w) return a.w > b.w;
    return a.id < b.id;
  });

  float kept_sum = 0.0f;
  for (int32_t k = 0; k < eff_k; ++k) kept_sum += arr[k].w;
  const float renorm = (kept_sum > 1e-12f) ? (orig_sum / kept_sum) : 1.0f;
  for (int32_t k = 0; k < model_K; ++k) {
    if (k < eff_k) {
      ids[k] = arr[k].id;
      weights[k] = arr[k].w * renorm;
    } else {
      ids[k] = -1;
      weights[k] = 0.0f;
    }
  }
  return eff_k;
}

// -----------------------------------------------------------------------------
// Zero-Spill CUDA/HIP Device Kernels for U-Loop & LatentLoop
// -----------------------------------------------------------------------------
#if defined(__CUDACC__) || defined(STRATA_HIP_AMD)

__global__ __launch_bounds__(256)
void k_hyperloop_anchored_reentry(
    const float* __restrict__ d_anchor,  // [M, hc_dim]
    float*       __restrict__ d_res_hc,  // [M, hc_dim] (in: y_prev, out: h_reentry)
    size_t                    total_elems,
    float                     eta) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                     static_cast<size_t>(threadIdx.x);
  if (idx >= total_elems) return;
  const float a = d_anchor[idx];
  const float y = d_res_hc[idx];
  d_res_hc[idx] = fmaf(eta, y - a, a);
}

template <int32_t MAX_K = 8>
__global__ __launch_bounds__(256)
void k_hyperloop_latent_thin_topk(
    int32_t*       __restrict__ sel_ids,       // [M, K]
    float*         __restrict__ sel_weights,   // [M, K]
    int32_t                     M,
    int32_t                     K,
    int32_t                     keep_k,
    const int32_t* __restrict__ d_tok_bi) {    // optional [M]
  const int32_t m = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (threadIdx.x >= 256u || m >= M || K <= 0 || K > MAX_K || keep_k >= K || keep_k < 1) return;
  if (d_tok_bi != nullptr && d_tok_bi[m] < 0) return;

  int32_t* row_ids = sel_ids + static_cast<size_t>(m) * static_cast<size_t>(K);
  float*   row_w   = sel_weights + static_cast<size_t>(m) * static_cast<size_t>(K);

  // [NEW-P0-3] Static SMEM scratch (8 KiB for MAX_K=8, 16 KiB for MAX_K=16):
  // eliminates dynamic-index .local stack / AMDGPU private scratch spills (0 B spill!).
  __shared__ int32_t s_ids[256][MAX_K];
  __shared__ float   s_w[256][MAX_K];
  int32_t* ids = s_ids[threadIdx.x];
  float*   w   = s_w[threadIdx.x];
  float   orig_sum = 0.0f;
  int32_t n_valid = 0;

  #pragma unroll
  for (int32_t k = 0; k < MAX_K; ++k) {
    if (k < K) {
      const int32_t eid = row_ids[k];
      const float   wv  = row_w[k];
      if (eid >= 0 && isfinite(wv) && wv > 0.0f) {
        ids[k] = eid;
        w[k]   = wv;
        orig_sum += wv;
        ++n_valid;
      } else {
        ids[k] = -1;
        w[k]   = -1.0f;
      }
    } else {
      ids[k] = -1;
      w[k]   = -1.0f;
    }
  }
  if (n_valid == 0 || orig_sum <= 1e-12f) return;
  if (n_valid == K && n_valid <= keep_k) return;

  #pragma unroll
  for (int32_t i = 1; i < MAX_K; ++i) {
    const float   key_w = w[i];
    const int32_t key_i = ids[i];
    int32_t j = i - 1;
    while (j >= 0 && (w[j] < key_w || (w[j] == key_w && ids[j] > key_i))) {
      w[j + 1]   = w[j];
      ids[j + 1] = ids[j];
      --j;
    }
    w[j + 1]   = key_w;
    ids[j + 1] = key_i;
  }

  const int32_t eff_keep = (n_valid < keep_k) ? n_valid : keep_k;
  float kept_sum = 0.0f;
  for (int32_t k = 0; k < eff_keep; ++k) kept_sum += w[k];
  const float renorm = (kept_sum > 1e-12f) ? (orig_sum / kept_sum) : 1.0f;
  for (int32_t k = 0; k < K; ++k) {
    if (k < eff_keep) {
      row_ids[k] = ids[k];
      row_w[k]   = w[k] * renorm;
    } else {
      row_ids[k] = -1;
      row_w[k]   = 0.0f;
    }
  }
}

inline void dispatch_hyperloop_latent_thin(
    int32_t*       d_sel_ids,
    float*         d_sel_weights,
    int32_t        M,
    int32_t        K,
    int32_t        keep_k,
    const int32_t* d_tok_bi,
    cudaStream_t   stream) {
  if (M <= 0 || K <= 0 || K > 16 || keep_k >= K || keep_k < 1) return;
  const uint32_t grid = static_cast<uint32_t>((M + 255) / 256);
  if (K <= 8) {
    k_hyperloop_latent_thin_topk<8><<<grid, 256, 0, stream>>>(
        d_sel_ids, d_sel_weights, M, K, keep_k, d_tok_bi);
  } else {
    k_hyperloop_latent_thin_topk<16><<<grid, 256, 0, stream>>>(
        d_sel_ids, d_sel_weights, M, K, keep_k, d_tok_bi);
  }
}

// Zero-spill vectorized GPU clone of core linear GDN S state (BF16 stored as uint16_t)
// from main bank's active ping-pong buffer (selected on-GPU via d_buf_idx[slot_id] & 1)
// into extra loop bank dst_S for one batch slot. ZERO host sync, 0 B .local/private scratch!
// Grid: dim3(n_blocks_per_layer, loop_n_core_lin), Block: 256.
__global__ __launch_bounds__(256)
void k_hyperloop_clone_gdn_S_slot(
    const uint16_t* __restrict__ src_S,
    const uint16_t* __restrict__ src_S_bak,
    const int32_t*  __restrict__ d_buf_idx,
    uint16_t*       __restrict__ dst_S,
    int32_t                      slot_id,
    int32_t                      loop_core_lin_first,
    int32_t                      loop_n_core_lin,
    size_t                       src_seq_stride,
    size_t                       dst_seq_stride,
    size_t                       layer_elems) {
  const int32_t li = static_cast<int32_t>(blockIdx.y);
  if (li < 0 || li >= loop_n_core_lin) return;
  const int32_t cur_b = (d_buf_idx != nullptr && src_S_bak != nullptr) ? (d_buf_idx[slot_id] & 1) : 0;
  const uint16_t* base_src = (cur_b != 0) ? src_S_bak : src_S;
  const uint16_t* s_ptr = base_src + static_cast<size_t>(slot_id) * src_seq_stride
                        + static_cast<size_t>(loop_core_lin_first + li) * layer_elems;
  uint16_t*       d_ptr = dst_S + static_cast<size_t>(slot_id) * dst_seq_stride
                        + static_cast<size_t>(li) * layer_elems;
  const size_t tid    = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x)
                      + static_cast<size_t>(threadIdx.x);
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  const bool aligned16 =
      (((reinterpret_cast<uintptr_t>(s_ptr) | reinterpret_cast<uintptr_t>(d_ptr)) & 15u) == 0u) &&
      ((layer_elems & 7u) == 0u);
  if (aligned16) {
    const size_t n_vec = layer_elems >> 3;
    const uint4* __restrict__ sv = reinterpret_cast<const uint4*>(s_ptr);
    uint4*       __restrict__ dv = reinterpret_cast<uint4*>(d_ptr);
    for (size_t i = tid; i < n_vec; i += stride) {
      dv[i] = sv[i];
    }
  } else {
    for (size_t i = tid; i < layer_elems; i += stride) {
      d_ptr[i] = s_ptr[i];
    }
  }
}
#endif  // __CUDACC__ || STRATA_HIP_AMD

}  // namespace hyperloop
}  // namespace strata
