// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// neutr_selective_kv_cert.h — Certified Selective Global-KV Attention Core
//                             (:8086 Superluminal Only; Fail-Closed Fallback)
//
// Pure header-only C++17/C++20 + CUDA host/device primitives implementing:
//   1. Hard dual-port firewall (`:8085` Lossless strictly denied with -2).
//   2. Additive dyadic block summaries with exact set-difference subtraction
//      (`mu(A \ U) = mu(A) - mu(A \cap U)`), zero RoPE phase corruption
//      (averaging post-rotation or NoPE keys directly), and axis-aligned
//      bounding boxes `X_A = prod_c [min K_jc, max K_jc]`.
//   3. Zero-width-guarded uniform quantization (`h == l -> Q(u) = u`).
//   4. Starvation-free GQA block selection (shared Top-k_s + rotating
//      per-head Round-Robin).
//   5. Exact Delta_D = 0 Jensen lower bound (`Z_hat <= Z^Q`), numerically
//      stable Edmundson-Madansky secant upper bound (`Z^Q <= Z^+`), certified
//      KL bound `L_g = log(Z^+ / Z_hat)`, L2 output error bound `E_g`, and
//      fail-closed fallback to exact attention whenever `L_g > kl_budget` or
//      any bound is non-finite.
//
// Machine-checked companion specification:
//   `formal/lean/NeuTRGlimmerSelectiveKvCert.lean`
// =============================================================================

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifndef NEUTR_HD
#  if defined(__CUDACC__)
#    define NEUTR_HD __host__ __device__
#  else
#    define NEUTR_HD
#  endif
#endif

namespace neutr_selective_kv {

// Dual-port firewall constants matching glimmer_wave8_cabi.h and Lean spec.
static constexpr int32_t  kPortLossless8085        = 8085;
static constexpr int32_t  kPortSuperluminal8086    = 8086;
static constexpr int32_t  kHyperdriveTurboMin      = 2;
static constexpr uint32_t kTierMagicOrbs           = 0x4F524253u;  // "ORBS"
static constexpr int32_t  kStatusOk                = 0;
static constexpr int32_t  kStatusErrInvalid        = -1;
static constexpr int32_t  kStatusErrSuperDenied    = -2;
static constexpr uint64_t kLosslessMask            = 0x000000000000FFFFULL;
static constexpr uint64_t kFlagSuperSelectiveKv    = (1ULL << 24);

static_assert((kFlagSuperSelectiveKv & kLosslessMask) == 0ULL,
              "Selective KV flag must remain strictly disjoint from :8085 lossless mask");

// Runtime configuration for Certified Selective Global-KV Attention (:8086 only).
struct SelectiveKvParams {
  uint32_t tier_magic       = 0u;      // Must equal kTierMagicOrbs ("ORBS")
  uint32_t flags            = 0u;      // Reserved; must be 0
  uint64_t tier_commit_hash = 0ULL;    // Must be non-zero
  float    kl_budget        = 0.05f;   // Certified KL upper bound L_g threshold in (0, 2.0]
  int32_t  block_size       = 64;      // Cold block granularity in {16, 64}
  int32_t  top_p_blocks     = 32;      // Max selected cold blocks per step (>= 1)
  int32_t  eta_summary      = 1;       // 1 = include residual block summaries, 0 = pure sparse
};

// Fail-closed dual-port firewall check (:8085 lossless always returns -2).
NEUTR_HD inline int32_t authorize_selective_kv(
    int32_t hyperdrive_mode,
    int32_t port,
    const SelectiveKvParams& cfg) noexcept {
  if (hyperdrive_mode < kHyperdriveTurboMin || port == kPortLossless8085) {
    return kStatusErrSuperDenied;
  }
  if (cfg.tier_magic != kTierMagicOrbs || cfg.flags != 0u || cfg.tier_commit_hash == 0ULL) {
    return kStatusErrSuperDenied;
  }
  if (!(cfg.kl_budget > 0.0f && cfg.kl_budget <= 2.0f)) {
    return kStatusErrInvalid;
  }
  if ((cfg.block_size != 16 && cfg.block_size != 64) || cfg.top_p_blocks < 1 ||
      (cfg.eta_summary != 0 && cfg.eta_summary != 1)) {
    return kStatusErrInvalid;
  }
  return kStatusOk;
}

// Zero-width guarded uniform quantizer Q_nu(u) matching the formal spec:
//   h > l -> l + alpha * floor((u - l) / alpha + 0.5), alpha = (h - l) / (2^nu - 1)
//   h == l -> u (zero division-by-zero)
NEUTR_HD inline float quantize_uniform_guarded(
    float u, float l, float h, int32_t bits) noexcept {
  if (!(h > l) || bits <= 0 || bits > 16) {
    return u;
  }
  const float levels = static_cast<float>((1u << static_cast<uint32_t>(bits)) - 1u);
  const float alpha  = (h - l) / levels;
  if (!(alpha > 0.0f)) {
    return u;
  }
  const float clamped = (u < l) ? l : ((u > h) ? h : u);
  const float q = std::floor((clamped - l) / alpha + 0.5f);
  return l + alpha * q;
}

// Exact psi_0(u) = 1 - exp(-u) and psi_1(u) = min(sqrt(u/2), sqrt(1 - exp(-u)))
// for Pinsker / Bretagnolle-Huber TV bounds.
NEUTR_HD inline double psi_tv_bound(double u, int32_t eta) noexcept {
  if (!(u > 0.0)) return 0.0;
  const double bh_inner = 1.0 - std::exp(-u);
  if (eta == 0) {
    return (bh_inner > 0.0) ? bh_inner : 0.0;
  }
  const double pinsker = std::sqrt(0.5 * u);
  const double bh      = std::sqrt((bh_inner > 0.0) ? bh_inner : 0.0);
  return (pinsker < bh) ? pinsker : bh;
}

// Numerically shifted Edmundson-Madansky secant chord upper bound on exp(z - shift)
// for z in [lo, hi] with known mean z_bar in [lo, hi]:
//   c(z_bar; lo, hi) = ((hi - z_bar) / (hi - lo)) * exp(lo - shift)
//                    + ((z_bar - lo) / (hi - lo)) * exp(hi - shift)
NEUTR_HD inline double secant_exp_shifted(
    double z_bar, double lo, double hi, double shift) noexcept {
  if (!(hi > lo)) {
    return std::exp(lo - shift);
  }
  const double zc = (z_bar < lo) ? lo : ((z_bar > hi) ? hi : z_bar);
  const double w_hi = (zc - lo) / (hi - lo);
  const double w_lo = (hi - zc) / (hi - lo);
  return w_lo * std::exp(lo - shift) + w_hi * std::exp(hi - shift);
}

// Axis-aligned bounding-box support bounds [lo, hi] for dot(x, k), k in prod_c [min_c, max_c]:
//   u_A(x)  = sum_c max(x_c * min_c, x_c * max_c)
//   lo_A(x) = -u_A(-x) = sum_c min(x_c * min_c, x_c * max_c)
NEUTR_HD inline void box_dot_bounds(
    const float* x,
    const float* box_min,
    const float* box_max,
    int32_t dim,
    double& out_lo,
    double& out_hi) noexcept {
  double lo = 0.0;
  double hi = 0.0;
  for (int32_t c = 0; c < dim; ++c) {
    const double xc = static_cast<double>(x[c]);
    const double a  = xc * static_cast<double>(box_min[c]);
    const double b  = xc * static_cast<double>(box_max[c]);
    lo += (a < b) ? a : b;
    hi += (a > b) ? a : b;
  }
  out_lo = lo;
  out_hi = hi;
}

// Additive summary node for a dyadic block A of post-rotation / NoPE keys & values.
struct BlockSummary {
  int32_t count = 0;
  int32_t dim   = 0;
  std::vector<double> sum_k;
  std::vector<double> sum_v;
  std::vector<float>  min_k;
  std::vector<float>  max_k;

  void reset(int32_t d) {
    count = 0;
    dim   = d;
    sum_k.assign(static_cast<size_t>(d), 0.0);
    sum_v.assign(static_cast<size_t>(d), 0.0);
    min_k.assign(static_cast<size_t>(d), std::numeric_limits<float>::infinity());
    max_k.assign(static_cast<size_t>(d), -std::numeric_limits<float>::infinity());
  }

  void add_token(const float* k_vec, const float* v_vec) {
    ++count;
    for (int32_t c = 0; c < dim; ++c) {
      const float kc = k_vec[c];
      sum_k[static_cast<size_t>(c)] += static_cast<double>(kc);
      sum_v[static_cast<size_t>(c)] += static_cast<double>(v_vec[c]);
      if (kc < min_k[static_cast<size_t>(c)]) min_k[static_cast<size_t>(c)] = kc;
      if (kc > max_k[static_cast<size_t>(c)]) max_k[static_cast<size_t>(c)] = kc;
    }
  }

  // Exact binary carry-merge: mu(A1 U A2) = mu(A1) + mu(A2).
  static BlockSummary merge(const BlockSummary& a, const BlockSummary& b) {
    BlockSummary out;
    out.reset(a.dim);
    out.count = a.count + b.count;
    for (int32_t c = 0; c < a.dim; ++c) {
      const size_t i = static_cast<size_t>(c);
      out.sum_k[i] = a.sum_k[i] + b.sum_k[i];
      out.sum_v[i] = a.sum_v[i] + b.sum_v[i];
      out.min_k[i] = std::min(a.min_k[i], b.min_k[i]);
      out.max_k[i] = std::max(a.max_k[i], b.max_k[i]);
    }
    return out;
  }

  // Exact set-difference residual: D = A \ U, preserving the enclosing box X_A (valid superset of X_D).
  // Returns false if D is empty (`a.count <= overlap.count`).
  static bool subtract(const BlockSummary& a, const BlockSummary& overlap, BlockSummary& out_residual) {
    if (a.count <= overlap.count || a.dim != overlap.dim) {
      return false;
    }
    out_residual.reset(a.dim);
    out_residual.count = a.count - overlap.count;
    for (int32_t c = 0; c < a.dim; ++c) {
      const size_t i = static_cast<size_t>(c);
      out_residual.sum_k[i] = a.sum_k[i] - overlap.sum_k[i];
      out_residual.sum_v[i] = a.sum_v[i] - overlap.sum_v[i];
      // Since D is a subset of A, X_D subseteq X_A, so [a.min_k, a.max_k] remains a sound enclosure.
      out_residual.min_k[i] = a.min_k[i];
      out_residual.max_k[i] = a.max_k[i];
    }
    return true;
  }
};

enum class CertVerdict : uint8_t {
  FALLBACK_EXACT = 0,
  ACCEPT_SPARSE  = 1,
};

struct HeadCertResult {
  CertVerdict verdict      = CertVerdict::FALLBACK_EXACT;
  double      kl_bound     = std::numeric_limits<double>::infinity();  // L_g = log(Z^+ / Z_hat)
  double      l2_bound     = std::numeric_limits<double>::infinity();  // Certified ||y_hat - y_FP||_2
  double      delta_g      = 0.0;                                      // ||x_g||_2 * eps_K
  double      z_hat_scaled = 0.0;
  double      z_plus_scaled = 0.0;
  std::vector<double> y_hat;
};

// Evaluates Certified Selective Global-KV Attention for one query head x_g = q_g / sqrt(d)
// over an exact token index set I (`exact_indices`) and disjoint residual block summaries R
// (`residuals`). Computes exact shifted Z_hat (Delta_D = 0), Edmundson-Madansky Z^+,
// certified KL bound L_g = log(Z^+ / Z_hat), certified L2 output error bound E_g, and
// fail-closed ACCEPT_SPARSE vs FALLBACK_EXACT decision.
inline HeadCertResult evaluate_certified_head(
    const float* x_g,
    int32_t dim,
    const std::vector<const float*>& exact_k,
    const std::vector<const float*>& exact_v,
    const std::vector<BlockSummary>& residuals,
    int32_t eta_summary,
    double kl_budget,
    double l2_budget,
    double eps_k,
    double eps_v,
    double v_max_norm) {
  HeadCertResult res;
  res.y_hat.assign(static_cast<size_t>(dim), 0.0);

  if (!x_g || dim <= 0 || !(kl_budget > 0.0) || exact_k.size() != exact_v.size() ||
      (eta_summary != 0 && eta_summary != 1)) {
    res.verdict = CertVerdict::FALLBACK_EXACT;
    return res;
  }

  // Compute ||x_g||_2 and verify finiteness of query vector.
  double x_norm_sq = 0.0;
  for (int32_t c = 0; c < dim; ++c) {
    const double xc = static_cast<double>(x_g[c]);
    if (!std::isfinite(xc)) {
      res.verdict = CertVerdict::FALLBACK_EXACT;
      return res;
    }
    x_norm_sq += xc * xc;
  }
  const double x_norm = std::sqrt(x_norm_sq);
  res.delta_g = x_norm * eps_k;

  // Pass 1: compute exact logits z_{gj} on I and (z_bar, lo, hi) on each residual D in R,
  // tracking global max logit shift for overflow-free log-sum-exp arithmetic.
  const size_t n_exact = exact_k.size();
  const size_t n_res   = residuals.size();
  std::vector<double> exact_z(n_exact, 0.0);
  std::vector<double> res_zbar(n_res, 0.0);
  std::vector<double> res_lo(n_res, 0.0);
  std::vector<double> res_hi(n_res, 0.0);

  double shift = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < n_exact; ++i) {
    double dot = 0.0;
    for (int32_t c = 0; c < dim; ++c) {
      dot += static_cast<double>(x_g[c]) * static_cast<double>(exact_k[i][c]);
    }
    if (!std::isfinite(dot)) {
      res.verdict = CertVerdict::FALLBACK_EXACT;
      return res;
    }
    exact_z[i] = dot;
    if (dot > shift) shift = dot;
  }

  for (size_t r = 0; r < n_res; ++r) {
    const BlockSummary& bs = residuals[r];
    if (bs.count <= 0 || bs.dim != dim) {
      res.verdict = CertVerdict::FALLBACK_EXACT;
      return res;
    }
    const double inv_m = 1.0 / static_cast<double>(bs.count);
    double z_bar = 0.0;
    for (int32_t c = 0; c < dim; ++c) {
      z_bar += static_cast<double>(x_g[c]) * (bs.sum_k[static_cast<size_t>(c)] * inv_m);
    }
    double lo = 0.0, hi = 0.0;
    box_dot_bounds(x_g, bs.min_k.data(), bs.max_k.data(), dim, lo, hi);
    if (!std::isfinite(z_bar) || !std::isfinite(lo) || !std::isfinite(hi)) {
      res.verdict = CertVerdict::FALLBACK_EXACT;
      return res;
    }
    // Guard tiny floating-point rounding at box boundaries while preserving lo <= z_bar <= hi.
    if (z_bar < lo) lo = z_bar;
    if (z_bar > hi) hi = z_bar;
    res_zbar[r] = z_bar;
    res_lo[r]   = lo;
    res_hi[r]   = hi;
    if (hi > shift) shift = hi;
  }

  if (!std::isfinite(shift)) {
    res.verdict = CertVerdict::FALLBACK_EXACT;
    return res;
  }

  // Pass 2: accumulate shifted Z_I, Z_hat (Delta_D = 0), Z_plus (Edmundson-Madansky), and y_hat.
  double z_exact_sum = 0.0;
  for (size_t i = 0; i < n_exact; ++i) {
    const double w = std::exp(exact_z[i] - shift);
    z_exact_sum += w;
    for (int32_t c = 0; c < dim; ++c) {
      res.y_hat[static_cast<size_t>(c)] += w * static_cast<double>(exact_v[i][c]);
    }
  }

  double z_res_hat  = 0.0;
  double z_res_plus = 0.0;
  for (size_t r = 0; r < n_res; ++r) {
    const BlockSummary& bs = residuals[r];
    const double m         = static_cast<double>(bs.count);
    const double w_plus    = m * secant_exp_shifted(res_zbar[r], res_lo[r], res_hi[r], shift);
    z_res_plus += w_plus;
    if (eta_summary == 1) {
      const double w_hat = m * std::exp(res_zbar[r] - shift);
      z_res_hat += w_hat;
      const double inv_m = 1.0 / m;
      for (int32_t c = 0; c < dim; ++c) {
        res.y_hat[static_cast<size_t>(c)] += w_hat * (bs.sum_v[static_cast<size_t>(c)] * inv_m);
      }
    }
  }

  const double z_hat  = z_exact_sum + z_res_hat;
  const double z_plus = z_exact_sum + z_res_plus;
  res.z_hat_scaled    = z_hat;
  res.z_plus_scaled   = z_plus;

  if (!(z_hat > 0.0) || !std::isfinite(z_hat) || !std::isfinite(z_plus) || z_plus < z_hat * (1.0 - 1e-12)) {
    res.verdict = CertVerdict::FALLBACK_EXACT;
    return res;
  }

  const double inv_z_hat = 1.0 / z_hat;
  for (int32_t c = 0; c < dim; ++c) {
    res.y_hat[static_cast<size_t>(c)] *= inv_z_hat;
  }

  const double ratio = (z_plus > z_hat) ? (z_plus / z_hat) : 1.0;
  const double l_g   = std::log(ratio);
  const double v_delta = 2.0 * v_max_norm;
  const double b1 = psi_tv_bound(l_g + 2.0 * res.delta_g, 1);
  const double b2 = psi_tv_bound(l_g, eta_summary) + std::tanh(0.5 * res.delta_g);
  const double l2_err = eps_v + v_delta * ((b1 < b2) ? b1 : b2);

  res.kl_bound = l_g;
  res.l2_bound = l2_err;

  if (!std::isfinite(l_g) || !std::isfinite(l2_err) || l_g > kl_budget ||
      (l2_budget > 0.0 && l2_err > l2_budget)) {
    res.verdict = CertVerdict::FALLBACK_EXACT;
    return res;
  }

  res.verdict = CertVerdict::ACCEPT_SPARSE;
  return res;
}

// Starvation-free GQA block selection:
//   1. Pick shared Top-k_s blocks ranked by max_{g in G} score[g][b].
//   2. Fill remaining budget (P - |S|) using deterministic rotating Round-Robin
//      across GQA heads `order_RR(t, i) = (t + i) % G`, picking each head's
//      highest-scoring unselected block.
inline std::vector<int32_t> select_gqa_blocks_round_robin(
    const std::vector<std::vector<float>>& head_scores,  // [G][n_blocks]
    int32_t k_shared,
    int32_t max_total_blocks,
    int32_t step_t) {
  std::vector<int32_t> selected;
  const int32_t G = static_cast<int32_t>(head_scores.size());
  if (G <= 0 || max_total_blocks <= 0) return selected;
  const int32_t n_blocks = static_cast<int32_t>(head_scores[0].size());
  if (n_blocks <= 0) return selected;

  const int32_t target_p = std::min(max_total_blocks, n_blocks);
  const int32_t target_s = std::min(std::max(0, k_shared), target_p);

  std::vector<uint8_t> chosen(static_cast<size_t>(n_blocks), 0u);
  std::vector<int32_t> order(static_cast<size_t>(n_blocks));
  for (int32_t b = 0; b < n_blocks; ++b) order[static_cast<size_t>(b)] = b;

  // Step 1: Shared Top-k_s by max over GQA heads (tie-break by smaller block id).
  if (target_s > 0) {
    std::vector<float> max_s(static_cast<size_t>(n_blocks), -std::numeric_limits<float>::infinity());
    for (int32_t b = 0; b < n_blocks; ++b) {
      for (int32_t g = 0; g < G; ++g) {
        const float sc = head_scores[static_cast<size_t>(g)][static_cast<size_t>(b)];
        if (sc > max_s[static_cast<size_t>(b)]) max_s[static_cast<size_t>(b)] = sc;
      }
    }
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
      const float sa = max_s[static_cast<size_t>(a)];
      const float sb = max_s[static_cast<size_t>(b)];
      if (sa != sb) return sa > sb;
      return a < b;
    });
    for (int32_t i = 0; i < target_s; ++i) {
      const int32_t bid = order[static_cast<size_t>(i)];
      chosen[static_cast<size_t>(bid)] = 1u;
      selected.push_back(bid);
    }
  }

  // Step 2: Per-head rotating Round-Robin for remaining slots.
  std::vector<std::vector<int32_t>> head_ranks(static_cast<size_t>(G));
  std::vector<size_t> head_cursor(static_cast<size_t>(G), 0u);
  for (int32_t g = 0; g < G; ++g) {
    auto& hr = head_ranks[static_cast<size_t>(g)];
    hr.resize(static_cast<size_t>(n_blocks));
    for (int32_t b = 0; b < n_blocks; ++b) hr[static_cast<size_t>(b)] = b;
    const auto& sc_g = head_scores[static_cast<size_t>(g)];
    std::stable_sort(hr.begin(), hr.end(), [&](int32_t a, int32_t b) {
      if (sc_g[static_cast<size_t>(a)] != sc_g[static_cast<size_t>(b)]) {
        return sc_g[static_cast<size_t>(a)] > sc_g[static_cast<size_t>(b)];
      }
      return a < b;
    });
  }

  int32_t rr_turn = 0;
  const int32_t base_g = ((step_t % G) + G) % G;
  while (static_cast<int32_t>(selected.size()) < target_p) {
    bool progressed = false;
    for (int32_t i = 0; i < G && static_cast<int32_t>(selected.size()) < target_p; ++i) {
      const int32_t g = (base_g + rr_turn + i) % G;
      auto& cur = head_cursor[static_cast<size_t>(g)];
      const auto& hr = head_ranks[static_cast<size_t>(g)];
      while (cur < hr.size() && chosen[static_cast<size_t>(hr[cur])]) {
        ++cur;
      }
      if (cur < hr.size()) {
        const int32_t bid = hr[cur++];
        chosen[static_cast<size_t>(bid)] = 1u;
        selected.push_back(bid);
        progressed = true;
      }
    }
    if (!progressed) break;
    ++rr_turn;
  }
  return selected;
}

}  // namespace neutr_selective_kv
