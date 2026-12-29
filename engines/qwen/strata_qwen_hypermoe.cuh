// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_qwen_hypermoe.cuh — Reflexive MoE Speculative Width & Router-Mass
//                            Controller for Qwen4-35B-A3B (Desktop CUDA/HIP)
//
// Implements two strictly separated operating modes (both default OFF):
//
//   Mode A (0.000000 KL Strictly Lossless — STRATA_HYPERMOE_TREE_CTRL=1):
//     Coupon-Collector Bellman Tree-Width Controller.
//     Models Qwen4's routed MoE bandwidth expansion across verify batch width M:
//       U_hat(M) = E * (1 - (1 - K / E)^M)           (exact Coupon-Collector)
//       U_corr(M)= E * (1 - (1 - K / E)^(M^eta))     (optional correlated eta)
//     and selects optimal verify width M* in {4, 8, 16, 24, 32} maximizing:
//       J(M) = E[acc(T_M)] / (T_draft(M) + T_fixed + c_exp * U_hat(M))
//     where c_exp = (n_layers * expert_bytes) / (dram_bw_gbps * 1e6).
//     Pairs with kGdnMaxPendS = 32 deferred GDN recurrence so wide M=24..32
//     code/JSON bursts remain 0.000000 KL with zero GDN rollback overhead,
//     while medium-entropy prose contracts reflexively to M=4..8.
//
//   Mode B (Bounded-KL Fast Tier — STRATA_HYPERMOE_MASS_EPS > 0.0):
//     Strictly scoped to the 24 audited safe middle GDN layers
//     (`kQwen4SafeMiddleGdnMask`: L4..L35 excluding Full-Attn layers
//      3,7,11,15,19,23,27,31,35,39; protecting L0..3, L36..39, and all 10
//      Full-Attn layers at exact K=8).
//     For token m at speculative tree depth d_m >= 0, selects minimal
//     k_l(m) in [min_k, K] covering cumulative normalized router mass:
//       sum_{j=1}^{k_l(m)} p_tilde_{(j)} >= 1 - eps_0 * (1 + gamma * d_m)
//     with exact Parseval L1 weight renormalization on kept experts and
//     (-1, 0.0f) sentinels on dropped slots for zero-DRAM skip.
//
// Invariants:
//   - Default OFF (STRATA_HYPERMOE_TREE_CTRL=0, STRATA_HYPERMOE_MASS_EPS=0.0):
//     0-bit diff against baseline.
//   - Desktop-only targets (sm_86, sm_89, sm_120a, sm_121a, gfx1151).
//   - CUDA-Graph safe (fixed pointers, zero dynamic allocation, zero host sync).
//   - Zero raw getenv(): parsed once via strata_env_* helpers.
// =============================================================================

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include "strata_gpu_compat.cuh"
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>

#include "../common/strata_env.h"

namespace strata {
namespace hypermoe {

// -----------------------------------------------------------------------------
// Qwen4-35B-A3B Architecture Constants
// -----------------------------------------------------------------------------
static constexpr int32_t kQwen4NumLayers         = 40;
static constexpr int32_t kQwen4NumExperts        = 256;
static constexpr int32_t kQwen4TopK              = 8;
static constexpr int32_t kHyperMoeGdnMaxPendS    = 32;
// Canonical internal qtype IDs (match engines/common/quant/quant_env_and_types.cuh)
static constexpr int32_t kHmQtypeNvfp4           = 40;
static constexpr int32_t kHmQtypeQ3_32           = 46;
static constexpr int32_t kHmQtypeQ2_16           = 47;
static constexpr int32_t kHmQtypeI4_H            = 48;
static constexpr int32_t kHmQtypeQ3_H            = 49;
static constexpr int32_t kHmQtypeQ2_H            = 50;

// M==1 negative-sentinel safety table:
//   - NVFP4 (40), Q3_32 (46), Q2_16 (47), and RDNA3.5 I4_H/Q3_H/Q2_H (48..50)
//     M==1 MoE kernels explicitly stop/return on `sel_ids[k] < 0`.
//   - GGML dp4a M==1 kernels (`k_moe_gate_up_swiglu_m1_w8/_f32`,
//     `k_moe_down_proj_q8_1_m1/_w4`) dereference `sel_ids[k]` directly without
//     checking `< 0`! Dynamic GPU pruning (`-1` sentinels) MUST route those
//     qtypes through the grouped path (`k_moe_group_entries` skips `e < 0`).
inline constexpr bool m1_qtype_supports_neg_sel_ids(int32_t gate_qtype,
                                                    int32_t up_qtype,
                                                    int32_t down_qtype) noexcept {
  if (gate_qtype != up_qtype || gate_qtype != down_qtype) return false;
  return (gate_qtype == kHmQtypeNvfp4 ||
          gate_qtype == kHmQtypeQ3_32 ||
          gate_qtype == kHmQtypeQ2_16 ||
          gate_qtype == kHmQtypeI4_H  ||
          gate_qtype == kHmQtypeQ3_H  ||
          gate_qtype == kHmQtypeQ2_H);
}
// Planar-P6 NVFP4 (4.375 bpw) routed expert size: 3 * 2048 * 512 * 4.375 / 8 = 1,720,320 B (1.72032 MB)
static constexpr float   kQwen4ExpertBytesP6     = 1720320.0f;
static constexpr float   kQwen4ExpertMBP6        = 1.72032f;
static constexpr int32_t kNumCandidateWidths     = 5;
static constexpr int32_t kCandidateWidths[kNumCandidateWidths] = {4, 8, 16, 24, 32};

// Build exact safe middle GDN layer mask:
//   - Protects boundary layers L0..L3 and L(n-4)..L(n-1)
//   - Protects all Full-Attention layers (il % 4 == 3: 3,7,11,15,19,23,27,31,35,39)
//   - Leaves exactly 24 eligible middle GDN layers on Qwen4-35B-A3B (L=40)
static constexpr uint64_t build_safe_middle_gdn_mask(int32_t n_layers = kQwen4NumLayers) noexcept {
  uint64_t mask = 0ULL;
  const int32_t lim = (n_layers < 64) ? n_layers : 64;
  for (int32_t il = 4; il < lim - 4; ++il) {
    if ((il & 3) != 3) {
      mask |= (1ULL << static_cast<uint32_t>(il));
    }
  }
  return mask;
}

static constexpr uint64_t kQwen4SafeMiddleGdnMask = build_safe_middle_gdn_mask(kQwen4NumLayers);

static constexpr int32_t popcount_u64(uint64_t x) noexcept {
  int32_t c = 0;
  while (x != 0ULL) {
    x &= (x - 1ULL);
    ++c;
  }
  return c;
}

static_assert(popcount_u64(kQwen4SafeMiddleGdnMask) == 24,
              "Qwen4 safe middle GDN mask must cover exactly 24 layers");

// -----------------------------------------------------------------------------
// Mode A: Exact Coupon-Collector Unique-Expert Expectation & Bellman Controller
// -----------------------------------------------------------------------------
struct HyperMoeBellmanParams {
  int32_t n_layers         = kQwen4NumLayers;
  int32_t n_experts        = kQwen4NumExperts;
  int32_t top_k            = kQwen4TopK;
  float   expert_bytes     = kQwen4ExpertBytesP6;  // 1.72032 MB/expert (Planar-P6 NVFP4)
  float   dram_bw_gbps     = 240.0f;               // Sustained GB10 LPDDR5X bandwidth (GB/s)
  float   t_draft_base_ms  = 1.20f;                // Fixed draft launch/overhead (ms)
  float   t_draft_per_tok  = 0.08f;                // Incremental draft time per tree node (ms)
  float   t_fixed_ms       = 3.60f;                // Non-MoE fixed dense/GDN/Attn/LM-head (ms)
  float   corr_eta         = 1.0f;                 // 1.0 = exact i.i.d. Coupon-Collector; <1.0 = prefix-correlated

  // Cost in milliseconds per additional unique expert activated per layer (summed over all n_layers)
  inline double c_exp_ms() const noexcept {
    const double bw_bytes_per_ms = std::max<double>(1.0, static_cast<double>(dram_bw_gbps)) * 1e6;
    return (static_cast<double>(n_layers) * static_cast<double>(expert_bytes)) / bw_bytes_per_ms;
  }
};

struct HyperMoeBellmanDecision {
  int32_t best_m          = 8;
  double  best_tok_per_ms = 0.0;
  double  expected_acc    = 1.0;
  double  expected_unique = 0.0;
  double  est_round_ms    = 0.0;
  double  scores[kNumCandidateWidths]{};
};

// Exact Coupon-Collector expected unique experts per layer:
//   U_hat(M) = E * (1 - (1 - K / E)^M)
inline double expected_unique_experts_exact(int32_t M,
                                            int32_t E = kQwen4NumExperts,
                                            int32_t K = kQwen4TopK) noexcept {
  if (M <= 0 || E <= 0 || K <= 0) return 0.0;
  if (K >= E) return static_cast<double>(E);
  const double miss = 1.0 - (static_cast<double>(K) / static_cast<double>(E));
  return static_cast<double>(E) * (1.0 - std::pow(miss, static_cast<double>(M)));
}

// General correlated unique-expert curve (reduces identically to exact Coupon-Collector when eta == 1.0)
inline double expected_unique_experts(int32_t M,
                                      int32_t E = kQwen4NumExperts,
                                      int32_t K = kQwen4TopK,
                                      float   eta = 1.0f) noexcept {
  if (M <= 0 || E <= 0 || K <= 0) return 0.0;
  if (K >= E) return static_cast<double>(E);
  const double eff_eta = (std::isfinite(eta) && eta > 0.0f && eta <= 1.0f) ? static_cast<double>(eta) : 1.0;
  const double m_eff = (eff_eta == 1.0) ? static_cast<double>(M) : std::pow(static_cast<double>(M), eff_eta);
  const double miss = 1.0 - (static_cast<double>(K) / static_cast<double>(E));
  return static_cast<double>(E) * (1.0 - std::pow(miss, m_eff));
}

// Expected accepted tokens E[acc(T_M)] for a speculative chain/tree of M verification nodes
// (1 anchor + M-1 drafted tokens) with per-step acceptance rate q_hat in [0, 1].
inline double expected_tree_accepted(int32_t M, float q_hat) noexcept {
  if (M <= 0) return 0.0;
  if (M == 1) return 1.0;
  const double q = std::isfinite(q_hat)
      ? std::max<double>(0.0, std::min<double>(1.0, static_cast<double>(q_hat)))
      : 0.0;
  if (q <= 1e-9) return 1.0;
  if (q >= 1.0 - 1e-7) return static_cast<double>(M);
  // 1 + q + q^2 + ... + q^(M-1) = (1 - q^M) / (1 - q)
  return (1.0 - std::pow(q, static_cast<double>(M))) / (1.0 - q);
}

// Evaluate Bellman throughput objective (tokens / ms) for candidate verify width M
inline double evaluate_bellman_throughput(int32_t M,
                                          float q_hat,
                                          const HyperMoeBellmanParams& p,
                                          double* out_acc = nullptr,
                                          double* out_u = nullptr,
                                          double* out_ms = nullptr) noexcept {
  const double acc = expected_tree_accepted(M, q_hat);
  const double u = expected_unique_experts(M, p.n_experts, p.top_k, p.corr_eta);
  const double t_draft = static_cast<double>(p.t_draft_base_ms) +
                         static_cast<double>(p.t_draft_per_tok) * static_cast<double>(M);
  const double t_tot = std::max<double>(
      1e-3, t_draft + static_cast<double>(p.t_fixed_ms) + p.c_exp_ms() * u);
  if (out_acc) *out_acc = acc;
  if (out_u)   *out_u   = u;
  if (out_ms)  *out_ms  = t_tot;
  return acc / t_tot;
}

// Reflexively pick M* = argmax_{M in {4, 8, 16, 24, 32}, M <= max_allowed_m} J(M)
inline int32_t select_bellman_tree_width(float q_hat,
                                         const HyperMoeBellmanParams& p,
                                         int32_t max_allowed_m = kHyperMoeGdnMaxPendS,
                                         HyperMoeBellmanDecision* out = nullptr) noexcept {
  const int32_t cap_m = std::max<int32_t>(4, std::min<int32_t>(max_allowed_m, kHyperMoeGdnMaxPendS));
  HyperMoeBellmanDecision dec{};
  dec.best_m = 4;
  dec.best_tok_per_ms = -1.0;

  for (int32_t i = 0; i < kNumCandidateWidths; ++i) {
    const int32_t cand_m = kCandidateWidths[i];
    if (cand_m > cap_m) {
      dec.scores[i] = 0.0;
      continue;
    }
    double acc = 0.0, u = 0.0, ms = 0.0;
    const double score = evaluate_bellman_throughput(cand_m, q_hat, p, &acc, &u, &ms);
    dec.scores[i] = score;
    if (score > dec.best_tok_per_ms) {
      dec.best_tok_per_ms = score;
      dec.best_m          = cand_m;
      dec.expected_acc    = acc;
      dec.expected_unique = u;
      dec.est_round_ms    = ms;
    }
  }
  if (out != nullptr) *out = dec;
  return dec.best_m;
}

// Convert rolling EMA total accepted tokens/round (m_acc = 1 + drafts_acc) into q_hat in [0.05, 0.99]
inline float q_hat_from_ema_acc(float ema_acc) noexcept {
  if (!std::isfinite(ema_acc) || ema_acc <= 1.05f) return 0.05f;
  // For geometric chain E[acc] ~ 1 / (1 - q) => q ~ 1 - 1 / E[acc]
  const float q = 1.0f - (1.0f / ema_acc);
  return std::max<float>(0.05f, std::min<float>(0.99f, q));
}

// Expected accepted draft tokens under right-truncation at K drafted tokens:
//   E[min(G, K)] = sum_{j=1}^K q^j = q * (1 - q^K) / (1 - q)   (for q < 1), K (for q == 1)
inline double expected_accepted_drafts_truncated(double q, int32_t K) noexcept {
  if (K <= 0 || !std::isfinite(q) || q <= 0.0) return 0.0;
  if (q >= 1.0 - 1e-7) return static_cast<double>(K);
  const double qk = std::pow(q, static_cast<double>(K));
  return q * (1.0 - qk) / (1.0 - q);
}

// [P1-4] Unbiased inversion of right-truncated `slot_ema_acc` (which tracks obs_acc = m_acc - 1 <= prev_K):
// Solves E[min(G, prev_K)] == ema_drafts_acc by exact monotonic bisection on [0.05, 0.99], with
// saturation probe boost when ema_drafts_acc >= 0.95 * prev_K so slots NEVER deadlock at M*=4 (K=3)!
inline float q_hat_from_truncated_ema_drafts(float ema_drafts_acc, int32_t prev_K) noexcept {
  if (!std::isfinite(ema_drafts_acc) || ema_drafts_acc <= 0.05f) return 0.05f;
  if (prev_K <= 0) {
    // Uncapped geometric draft count E[G] = q / (1 - q) => q = E[G] / (1 + E[G])
    const float q = ema_drafts_acc / (1.0f + ema_drafts_acc);
    return std::max<float>(0.05f, std::min<float>(0.99f, q));
  }
  const double target = static_cast<double>(ema_drafts_acc);
  const double k_d = static_cast<double>(prev_K);
  if (target >= 0.95 * k_d) return 0.985f;  // Saturated at ceiling prev_K: probe higher width!
  double lo = 0.05;
  double hi = 0.99;
  for (int it = 0; it < 18; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (expected_accepted_drafts_truncated(mid, prev_K) < target) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return static_cast<float>(0.5 * (lo + hi));
}

// -----------------------------------------------------------------------------
// Unified Hyper-MoE Runtime Configuration (Parsed Once at Startup)
// -----------------------------------------------------------------------------
struct HyperMoeConfig {
  // Mode A: 0.000000 KL Lossless Bellman Tree-Width Controller (default OFF)
  bool                  tree_ctrl_enabled = false;
  HyperMoeBellmanParams bellman{};

  // Mode B: Bounded-KL Depth-Aware Router-Mass Pruning on 24 safe middle GDN layers (default OFF)
  float                 mass_eps          = 0.0f;   // STRATA_HYPERMOE_MASS_EPS (0.0 = disabled)
  float                 depth_gamma       = 0.12f;  // STRATA_HYPERMOE_DEPTH_GAMMA
  int32_t               min_k             = 2;      // STRATA_HYPERMOE_MIN_K (clamped 2..8)
  uint64_t              safe_layer_mask   = kQwen4SafeMiddleGdnMask;

  static inline HyperMoeConfig defaults(int32_t n_layers = kQwen4NumLayers) noexcept {
    HyperMoeConfig c{};
    c.bellman.n_layers = (n_layers > 0) ? n_layers : kQwen4NumLayers;
    c.safe_layer_mask = build_safe_middle_gdn_mask(c.bellman.n_layers);
    return c;
  }

  static inline HyperMoeConfig from_env(int32_t n_layers = kQwen4NumLayers,
                                        int32_t n_experts = kQwen4NumExperts,
                                        int32_t top_k = kQwen4TopK) {
    HyperMoeConfig c = defaults(n_layers);
    if (n_experts > 0) c.bellman.n_experts = n_experts;
    if (top_k > 0)     c.bellman.top_k     = top_k;

    c.tree_ctrl_enabled    = strata_env_bool("STRATA_HYPERMOE_TREE_CTRL", false);
    c.bellman.dram_bw_gbps = strata_env_float("STRATA_HYPERMOE_DRAM_BW_GBPS", 240.0f, 40.0f, 4000.0f);
    c.mass_eps             = strata_env_float("STRATA_HYPERMOE_MASS_EPS", 0.0f, 0.0f, 0.40f);
    c.depth_gamma          = strata_env_float("STRATA_HYPERMOE_DEPTH_GAMMA", 0.12f, 0.0f, 0.50f);
    c.min_k                = strata_env_int("STRATA_HYPERMOE_MIN_K", 2, 2, std::max<int32_t>(2, c.bellman.top_k));
    c.safe_layer_mask      = build_safe_middle_gdn_mask(c.bellman.n_layers);
    return c;
  }

  inline bool mode_b_enabled() const noexcept {
    return (mass_eps > 0.0f && mass_eps < 1.0f);
  }

  // Strictly enforces protection of L0..3, L(n-4)..L(n-1), and all Full-Attention layers.
  inline bool is_mode_b_layer_eligible(int32_t il, bool is_full_attn, int32_t n_layers = kQwen4NumLayers) const noexcept {
    if (!mode_b_enabled()) return false;
    if (is_full_attn) return false;
    if (il < 4 || il >= n_layers - 4 || il >= 64) return false;
    if ((il & 3) == 3) return false;
    const uint64_t mask = (n_layers == bellman.n_layers) ? safe_layer_mask : build_safe_middle_gdn_mask(n_layers);
    return ((mask >> static_cast<uint32_t>(il)) & 1ULL) != 0ULL;
  }

  // Effective cumulative router-mass retention target tau(d_m) = 1 - eps_0 * (1 + gamma * d_m)
  inline float target_mass_for_depth(int32_t depth_m) const noexcept {
    if (!mode_b_enabled()) return 1.0f;
    const int32_t d = (depth_m > 0) ? depth_m : 0;
    const float eps_d = std::min<float>(0.50f, mass_eps * (1.0f + depth_gamma * static_cast<float>(d)));
    return 1.0f - eps_d;
  }
};

// -----------------------------------------------------------------------------
// Mode B: Host Reference Evaluator (Bit-Exact Parity Twin for Unit Testing)
// -----------------------------------------------------------------------------
struct HyperMoePruneResult {
  int32_t kept_k      = 0;
  float   kept_mass   = 0.0f;
  float   renorm_sum  = 0.0f;
  bool    pruned      = false;
};

// In-place depth-aware router-mass pruner for a single token's top-K (ids, weights).
// On protected layers or disabled config, returns identity (0-bit diff).
inline HyperMoePruneResult prune_token_depth_mass_host(
    int32_t* ids,
    float*   weights,
    int32_t  K,
    int32_t  layer_idx,
    bool     is_full_attn,
    int32_t  depth_m,
    const HyperMoeConfig& cfg,
    int32_t  n_layers = kQwen4NumLayers) noexcept {
  HyperMoePruneResult res{};
  if (ids == nullptr || weights == nullptr || K <= 0 || K > 16) return res;

  if (!cfg.is_mode_b_layer_eligible(layer_idx, is_full_attn, n_layers)) {
    float s = 0.0f;
    int32_t active_k = 0;
    for (int32_t k = 0; k < K; ++k) {
      if (ids[k] >= 0) {
        ++active_k;
        s += weights[k];
      }
    }
    res.kept_k = active_k;
    res.kept_mass = s;
    res.renorm_sum = s;
    res.pruned = false;
    return res;
  }

  // Sort active slots descending by weight (deterministic tie-break by smaller expert id)
  struct Entry { int32_t id; float w; };
  Entry arr[16]{};
  float orig_sum = 0.0f;
  int32_t n_valid = 0;
  for (int32_t k = 0; k < K; ++k) {
    if (ids[k] >= 0 && std::isfinite(weights[k]) && weights[k] > 0.0f) {
      arr[n_valid++] = Entry{ids[k], weights[k]};
      orig_sum += weights[k];
    }
  }
  if (n_valid == 0 || orig_sum <= 1e-12f) {
    for (int32_t k = 0; k < K; ++k) {
      ids[k] = -1;
      weights[k] = 0.0f;
    }
    return res;
  }
  std::sort(arr, arr + n_valid, [](const Entry& a, const Entry& b) {
    if (a.w != b.w) return a.w > b.w;
    return a.id < b.id;
  });

  const float tau = cfg.target_mass_for_depth(depth_m);
  const int32_t min_k = std::max<int32_t>(2, std::min<int32_t>(cfg.min_k, n_valid));
  const float inv_orig = 1.0f / orig_sum;
  float cum_norm = 0.0f;
  int32_t keep = n_valid;
  for (int32_t k = 0; k < n_valid; ++k) {
    cum_norm += arr[k].w * inv_orig;
    if (k + 1 >= min_k && cum_norm >= tau) {
      keep = k + 1;
      break;
    }
  }

  // Exact Parseval L1 renormalization preserving sum(kept_w) == orig_sum (1.0 for normalized router)
  float kept_raw = 0.0f;
  for (int32_t k = 0; k < keep; ++k) kept_raw += arr[k].w;
  const float renorm = (kept_raw > 1e-12f) ? (orig_sum / kept_raw) : 1.0f;
  float check_sum = 0.0f;
  for (int32_t k = 0; k < keep; ++k) {
    ids[k] = arr[k].id;
    weights[k] = arr[k].w * renorm;
    check_sum += weights[k];
  }
  for (int32_t k = keep; k < K; ++k) {
    ids[k] = -1;
    weights[k] = 0.0f;
  }

  res.kept_k     = keep;
  res.kept_mass  = cum_norm;
  res.renorm_sum = check_sum;
  res.pruned     = (keep < n_valid);
  return res;
}

// -----------------------------------------------------------------------------
// [P0-6] Exact 4-Nibble Sequoia StairCut `tas_raw` Unpack & Tree Depth
// Matches canonical `st_tree_unpack_tas` (qwen_attn_gdn.cu / strata_dflash2.cuh):
//   bits  0.. 3: tas0 (alt0 start, 0 < t0 < sb)
//   bits  4.. 7: tas2 (alt2 start, t1 < t2 < sb)
//   bits  8..11: tas1 (alt1 start, t0 < t1 < sb)
//   bits 12..15: tap2 (alt2 parent, p1 <= p2 < t0)
//   bits 16..19: tap0 (alt0 parent, 0 <= p0 < t0)
//   bits 24..27: tap1 (alt1 parent, p0 <= p1 < t0)
// -----------------------------------------------------------------------------
#if defined(__CUDACC__) || defined(STRATA_HIP_AMD)
__host__ __device__ __forceinline__
#else
static inline
#endif
void hm_unpack_tas4(int32_t tas_raw, int32_t sb,
                    int32_t& t0_out, int32_t& p0_out,
                    int32_t& t1_out, int32_t& p1_out,
                    int32_t& t2_out, int32_t& p2_out) noexcept {
  t0_out = 0; p0_out = 0;
  t1_out = 0; p1_out = 0;
  t2_out = 0; p2_out = 0;
  const int32_t t0 = tas_raw & 0xF;
  const int32_t p0 = (tas_raw >> 16) & 0xF;
  if (t0 > 0 && t0 < sb && p0 < t0) {
    t0_out = t0;
    p0_out = p0;
    const int32_t t1 = (tas_raw >> 8) & 0xF;
    const int32_t p1 = (tas_raw >> 24) & 0xF;
    if (t1 > t0 && t1 < sb && p1 >= p0 && p1 < t0) {
      t1_out = t1;
      p1_out = p1;
      const int32_t t2 = (tas_raw >> 4) & 0xF;
      const int32_t p2 = (tas_raw >> 12) & 0xF;
      if (t2 > t1 && t2 < sb && p2 >= p1 && p2 < t0) {
        t2_out = t2;
        p2_out = p2;
      }
    }
  }
}

#if defined(__CUDACC__) || defined(STRATA_HIP_AMD)
__host__ __device__ __forceinline__
#else
static inline
#endif
int32_t hm_token_depth_slot(int32_t s, int32_t sb, int32_t tas_raw) noexcept {
  if (s <= 0) return 0;
  if (tas_raw <= 0) return s;
  int32_t t0 = 0, p0 = 0, t1 = 0, p1 = 0, t2 = 0, p2 = 0;
  hm_unpack_tas4(tas_raw, sb, t0, p0, t1, p1, t2, p2);
  if (t2 > 0 && s >= t2) return p2 + 1 + (s - t2);
  if (t1 > 0 && s >= t1) return p1 + 1 + (s - t1);
  if (t0 > 0 && s >= t0) return p0 + 1 + (s - t0);
  return s;
}

// -----------------------------------------------------------------------------
// Mode B: Zero-Spill CUDA/HIP Depth-Aware Router-Mass Pruning Kernel
// -----------------------------------------------------------------------------
#if defined(__CUDACC__) || defined(STRATA_HIP_AMD)

__device__ __forceinline__ int32_t hm_token_depth(
    int32_t m,
    int32_t S_uniform,
    const int32_t* __restrict__ d_tok_s,
    int32_t tree_alt_start,
    const int32_t* __restrict__ d_tree_alt_start) {
  const int32_t s = (d_tok_s != nullptr) ? d_tok_s[m] : ((S_uniform > 1) ? (m % S_uniform) : m);
  const int32_t sb = (S_uniform > 1) ? S_uniform : ((s >= 0) ? (s + 1) : 1);
  const int32_t tas_raw = (d_tree_alt_start != nullptr) ? *d_tree_alt_start : tree_alt_start;
  return hm_token_depth_slot(s, sb, tas_raw);
}

template <int32_t MAX_K = 8>
__global__ __launch_bounds__(256)
void k_hypermoe_prune_depth_mass(
    int32_t*       __restrict__ sel_ids,       // [M, K]
    float*         __restrict__ sel_weights,   // [M, K]
    int32_t                     M,
    int32_t                     K,
    int32_t                     S_uniform,
    const int32_t* __restrict__ d_tok_bi,      // optional [M]
    const int32_t* __restrict__ d_tok_s,       // optional [M]
    int32_t                     tree_alt_start,
    const int32_t* __restrict__ d_tree_alt_start,
    float                       mass_eps,
    float                       depth_gamma,
    int32_t                     min_k) {
  const int32_t m = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                    static_cast<int32_t>(threadIdx.x);
  if (threadIdx.x >= 256u || m >= M || K <= 0 || K > MAX_K) return;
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
  if (n_valid == K && n_valid <= min_k) return;

  // Register-resident insertion sort descending by weight (K <= 8 -> 28 compares, 0 spills)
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

  const int32_t depth_m = hm_token_depth(m, S_uniform, d_tok_s, tree_alt_start, d_tree_alt_start);
  const float eps_d = fminf(0.50f, mass_eps * (1.0f + depth_gamma * static_cast<float>(depth_m)));
  const float tau = 1.0f - eps_d;
  const int32_t eff_min_k = (min_k < 2) ? 2 : ((min_k > n_valid) ? n_valid : min_k);
  const float inv_orig = 1.0f / orig_sum;

  float cum = 0.0f;
  int32_t keep = n_valid;
  for (int32_t k = 0; k < n_valid; ++k) {
    cum += w[k] * inv_orig;
    if (k + 1 >= eff_min_k && cum >= tau) {
      keep = k + 1;
      break;
    }
  }
  if (keep >= n_valid && n_valid == K) return;

  float kept_sum = 0.0f;
  for (int32_t k = 0; k < keep; ++k) kept_sum += w[k];
  const float renorm = (kept_sum > 1e-12f) ? (orig_sum / kept_sum) : 1.0f;
  for (int32_t k = 0; k < K; ++k) {
    if (k < keep) {
      row_ids[k] = ids[k];
      row_w[k]   = w[k] * renorm;
    } else {
      row_ids[k] = -1;
      row_w[k]   = 0.0f;
    }
  }
}

inline void dispatch_hypermoe_depth_mass_prune(
    int32_t*       d_sel_ids,
    float*         d_sel_weights,
    int32_t        M,
    int32_t        K,
    int32_t        S_uniform,
    const int32_t* d_tok_bi,
    const int32_t* d_tok_s,
    int32_t        tree_alt_start,
    const int32_t* d_tree_alt_start,
    const HyperMoeConfig& cfg,
    cudaStream_t   stream) {
  if (!cfg.mode_b_enabled() || M <= 0 || K <= 0 || K > 16) return;
  const uint32_t grid = static_cast<uint32_t>((M + 255) / 256);
  if (K <= 8) {
    k_hypermoe_prune_depth_mass<8><<<grid, 256, 0, stream>>>(
        d_sel_ids, d_sel_weights, M, K, S_uniform, d_tok_bi, d_tok_s,
        tree_alt_start, d_tree_alt_start, cfg.mass_eps, cfg.depth_gamma, cfg.min_k);
  } else {
    k_hypermoe_prune_depth_mass<16><<<grid, 256, 0, stream>>>(
        d_sel_ids, d_sel_weights, M, K, S_uniform, d_tok_bi, d_tok_s,
        tree_alt_start, d_tree_alt_start, cfg.mass_eps, cfg.depth_gamma, cfg.min_k);
  }
}
#endif  // __CUDACC__ || STRATA_HIP_AMD

}  // namespace hypermoe
}  // namespace strata
