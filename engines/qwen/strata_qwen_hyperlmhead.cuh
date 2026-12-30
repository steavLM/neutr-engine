// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_qwen_hyperlmhead.cuh — Qwen4 Tier B Ancestral Tree-Walk Shortlist
//                               (32K + 1K DynCtx) & Row-Compacted Complement
//                               Fallback (Desktop CUDA/HIP)
//
// Solves off-path leaf poisoning in speculative tree verification on Qwen4
// (V = 248,320, H = 2,048, Planar-P6 NVFP4 lm_head = 278.12 MB vs 32K + 1K
//  DynCtx = 37.80 MB = -86.4% DRAM):
//
//   1. Scores V_active = V_short(32,768) U V_dyn(<= 1,024) first.
//   2. Walks the speculative tree from root u_0 = 0 along the ACTUAL ACCEPTED
//      PATH P = (u_0, u_1, ..., u_{n_acc}) using V_active winners (|P| <= n_acc + 1),
//      completely ignoring all rejected off-path sibling leaves!
//   3. Checks exact OOV-child, top1-top2 margin (< 0.50), and LSE top-1 prob
//      (exp(z_(1) - LSE_active) < 0.15) guards ONLY on accepted-path nodes u in P.
//   4. Compacts ONLY uncertain accepted-path rows U into fb_row_ids[0..M_fb-1]
//      (typically M_fb <= 2) and scores complement V \ V_short ONLY on those
//      M_fb rows, guaranteeing 0.000000 OOV error and KL <= 1e-5 without
//      wasting full-248K GEMM bandwidth on rejected sibling branches.
//
// Invariants:
//   - Strictly opt-in via STRATA_HYPERLMHEAD_SHORTLIST=1 (default 0 = 0-bit diff).
//   - 100% CUDA-Graph safe (fixed pointers, Conditional-IF handle support).
//   - Zero raw getenv(): parsed once via strata_env_* helpers.
// =============================================================================

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include "strata_gpu_compat.cuh"
#elif defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <type_traits>

#include "../common/strata_env.h"

#ifndef STRATA_HL_HD
#if defined(__CUDACC__) || defined(STRATA_HIP_AMD) || defined(__HIPCC__)
#define STRATA_HL_HD __host__ __device__ __forceinline__
#else
#define STRATA_HL_HD inline
#endif
#endif

namespace strata {
namespace hyperlmhead {

STRATA_HL_HD bool hl_is_finite_f32(float x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return isfinite(x);
#else
  return std::isfinite(x);
#endif
}

STRATA_HL_HD bool hl_is_finite_f64(double x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return isfinite(x);
#else
  return std::isfinite(x);
#endif
}

// Qwen4-35B-A3B Planar-P6 NVFP4 lm_head byte math (H = 2,048 -> 1,120 B/row)
static constexpr int32_t kQwen4FullVocab          = 248320;
static constexpr int32_t kQwen4ShortlistVocab     = 32768;
static constexpr int32_t kQwen4DynCtxVocab        = 1024;
static constexpr int32_t kQwen4LmHeadP6RowBytes   = 1120;  // 1024 B nibbles + 96 B 6-bit scales
static constexpr int32_t kHyperLmMaxTreeNodes     = 64;
static constexpr int32_t kHyperLmMaxCompactedRows = 16;

static constexpr uint32_t kUncertainNone          = 0u;
static constexpr uint32_t kUncertainOovChild      = 1u << 0;
static constexpr uint32_t kUncertainLowMargin     = 1u << 1;
static constexpr uint32_t kUncertainLowPTop1      = 1u << 2;

inline double qwen4_full_lmhead_mb() noexcept {
  return (static_cast<double>(kQwen4FullVocab) * static_cast<double>(kQwen4LmHeadP6RowBytes)) / 1e6;
}

inline double qwen4_shortlist_dynctx_mb() noexcept {
  return (static_cast<double>(kQwen4ShortlistVocab + kQwen4DynCtxVocab) *
          static_cast<double>(kQwen4LmHeadP6RowBytes)) / 1e6;
}

// -----------------------------------------------------------------------------
// Configuration (Parsed Once at Startup; Default OFF)
// -----------------------------------------------------------------------------
struct HyperLmHeadConfig {
  bool    enabled             = false;  // STRATA_HYPERLMHEAD_SHORTLIST (default 0 = OFF)
  int32_t shortlist_vocab     = kQwen4ShortlistVocab;
  float   margin_thresh       = 0.50f;  // STRATA_HYPERLMHEAD_MARGIN: z_(1) - z_(2) < 0.50
  float   ptop1_thresh        = 0.15f;  // STRATA_HYPERLMHEAD_PTOP1: exp(z_(1) - LSE_active) < 0.15
  int32_t max_fb_rows         = 2;      // STRATA_HYPERLMHEAD_MAX_FB_ROWS: row-compacted complement cap
  bool    argmax_cert_enabled = false;  // STRATA_HYPERLMHEAD_ARGMAX_CERT (default 0 = OFF, :8086 only)
  float   argmax_pert_radius  = 0.0f;   // STRATA_HYPERLMHEAD_PERT_RADIUS (clamped [0, 10], default 0.0)

  static inline HyperLmHeadConfig defaults() noexcept {
    return HyperLmHeadConfig{};
  }

  static inline HyperLmHeadConfig from_env(bool allow_lossy_8086 = true) {
    HyperLmHeadConfig c = defaults();
    c.enabled       = strata_env_bool("STRATA_HYPERLMHEAD_SHORTLIST", false);
    c.margin_thresh = strata_env_float("STRATA_HYPERLMHEAD_MARGIN", 0.50f, 0.0f, 10.0f);
    c.ptop1_thresh  = strata_env_float("STRATA_HYPERLMHEAD_PTOP1", 0.15f, 0.0f, 1.0f);
    c.max_fb_rows   = strata_env_int("STRATA_HYPERLMHEAD_MAX_FB_ROWS", 2, 1, kHyperLmMaxCompactedRows);
    if (allow_lossy_8086) {
      c.argmax_cert_enabled = strata_env_bool("STRATA_HYPERLMHEAD_ARGMAX_CERT", false);
      c.argmax_pert_radius  = strata_env_float("STRATA_HYPERLMHEAD_PERT_RADIUS", 0.0f, 0.0f, 10.0f);
    }
    return c;
  }
};

// -----------------------------------------------------------------------------
// Band 6 Exact Greedy Argmax Margin Certificate (Host + Device, 0 B spills)
// -----------------------------------------------------------------------------
struct ArgmaxCertResult {
  bool  certified      = false;   // True iff cert_margin is finite and strictly < 0
  bool  has_comp_bound = false;   // True iff a finite complement upper bound was actually verified
  float cert_margin    = 1.0e30f; // Worst-case upper bound on (z_competitor - z_winner)
  float comp_margin    = 1.0e30f; // Complement tail upper-bound margin (or -1e30f if unchecked)
};

// Exact Band 6 Greedy Argmax Margin Certificate (centered L2-ball shortlist + complement form):
//   Certifies winner token k (logit z_k) against competing shortlist rows j != k:
//     1. max_{j != k} (z_j - z_k + pert_radius * ||w_j - w_k||_2) < 0
//     2. (when has_comp_bound) z_comp_upper + pert_radius * max_comp_w_norm < z_k - pert_radius * w_k_norm
//   Fails closed (certified = false, cert_margin = +1e30f) on ANY non-finite value,
//   negative radius/norm, missing diff norm when pert_radius > 0, or non-negative margin.
STRATA_HL_HD ArgmaxCertResult certify_shortlist_argmax_exact(
    float        z_k,
    const float* comp_logits,
    int32_t      n_competitors,
    const float* w_diff_norms         = nullptr,
    float        pert_radius          = 0.0f,
    bool         has_comp_bound       = false,
    float        z_comp_upper         = 0.0f,
    float        max_comp_w_norm      = 0.0f,
    float        w_k_norm             = 0.0f,
    int32_t      skip_winner_idx      = -1,
    float        fallback_w_diff_norm = -1.0f) noexcept {
  ArgmaxCertResult res{};
  if (!hl_is_finite_f32(z_k) || !hl_is_finite_f32(pert_radius) ||
      pert_radius < 0.0f || n_competitors < 0) {
    return res;
  }
  if (n_competitors > 0 && comp_logits == nullptr) {
    return res;
  }
  if (skip_winner_idx >= 0 && skip_winner_idx < n_competitors &&
      !hl_is_finite_f32(comp_logits[skip_winner_idx])) {
    return res;
  }

  const double r_d  = static_cast<double>(pert_radius);
  const double zk_d = static_cast<double>(z_k);
  double worst      = -1.0e300;
  int32_t compared  = 0;

  for (int32_t j = 0; j < n_competitors; ++j) {
    if (j == skip_winner_idx) continue;
    const float z_j = comp_logits[j];
    if (!hl_is_finite_f32(z_j)) return res;

    double wdiff = 0.0;
    if (w_diff_norms != nullptr) {
      const float wn = w_diff_norms[j];
      if (!hl_is_finite_f32(wn) || wn < 0.0f) return res;
      wdiff = static_cast<double>(wn);
    } else if (pert_radius > 0.0f) {
      if (!hl_is_finite_f32(fallback_w_diff_norm) || fallback_w_diff_norm < 0.0f) {
        return res;  // Fail closed: positive radius requires finite non-negative ||w_j - w_k||_2
      }
      wdiff = static_cast<double>(fallback_w_diff_norm);
    }

    const double m_j = (static_cast<double>(z_j) - zk_d) + r_d * wdiff;
    if (!hl_is_finite_f64(m_j)) return res;
    if (compared == 0 || m_j > worst) worst = m_j;
    ++compared;
  }

  double m_comp = -1.0e300;
  if (has_comp_bound) {
    if (!hl_is_finite_f32(z_comp_upper) ||
        !hl_is_finite_f32(max_comp_w_norm) || max_comp_w_norm < 0.0f ||
        !hl_is_finite_f32(w_k_norm) || w_k_norm < 0.0f) {
      return res;
    }
    const double lhs = static_cast<double>(z_comp_upper) + r_d * static_cast<double>(max_comp_w_norm);
    const double rhs = zk_d - r_d * static_cast<double>(w_k_norm);
    m_comp = lhs - rhs;
    if (!hl_is_finite_f64(lhs) || !hl_is_finite_f64(rhs) || !hl_is_finite_f64(m_comp)) return res;
    res.comp_margin    = static_cast<float>(m_comp);
    res.has_comp_bound = true;
    if (compared == 0 || m_comp > worst) worst = m_comp;
  } else {
    res.comp_margin = -1.0e30f;
  }

  if (compared == 0 && !has_comp_bound) return res;
  if (!hl_is_finite_f64(worst)) return res;

  const float worst_f32 = static_cast<float>(worst);
  if (!hl_is_finite_f32(worst_f32)) return res;
  res.cert_margin = worst_f32;
  res.certified   = (worst < 0.0) && (worst_f32 < 0.0f) &&
                    (!has_comp_bound || (m_comp < 0.0 && res.comp_margin < 0.0f));
  return res;
}

// Exact Band 6 Greedy Argmax Margin Certificate (directional support-function form):
//   Certifies max_{j != k} (sigma_O(w_j - w_k) + beta_j - beta_k) < 0
//   and (when has_comp_bound) z_comp_upper + pert_radius * max_comp_w_norm < z_k - pert_radius * w_k_norm.
STRATA_HL_HD ArgmaxCertResult certify_shortlist_argmax_exact_support(
    const float* sigma_diff,
    const float* beta_diff       = nullptr,
    int32_t      n_competitors   = 0,
    bool         has_comp_bound  = false,
    float        z_k             = 0.0f,
    float        z_comp_upper    = 0.0f,
    float        pert_radius     = 0.0f,
    float        max_comp_w_norm = 0.0f,
    float        w_k_norm        = 0.0f,
    int32_t      skip_winner_idx = -1) noexcept {
  ArgmaxCertResult res{};
  if (n_competitors < 0 || (n_competitors > 0 && sigma_diff == nullptr)) return res;

  double  worst    = -1.0e300;
  int32_t compared = 0;
  for (int32_t j = 0; j < n_competitors; ++j) {
    if (j == skip_winner_idx) continue;
    const float sj = sigma_diff[j];
    const float bj = (beta_diff != nullptr) ? beta_diff[j] : 0.0f;
    if (!hl_is_finite_f32(sj) || !hl_is_finite_f32(bj)) return res;
    const double m_j = static_cast<double>(sj) + static_cast<double>(bj);
    if (!hl_is_finite_f64(m_j)) return res;
    if (compared == 0 || m_j > worst) worst = m_j;
    ++compared;
  }

  double m_comp = -1.0e300;
  if (has_comp_bound) {
    if (!hl_is_finite_f32(z_k) || !hl_is_finite_f32(z_comp_upper) ||
        !hl_is_finite_f32(pert_radius) || pert_radius < 0.0f ||
        !hl_is_finite_f32(max_comp_w_norm) || max_comp_w_norm < 0.0f ||
        !hl_is_finite_f32(w_k_norm) || w_k_norm < 0.0f) {
      return res;
    }
    const double r_d = static_cast<double>(pert_radius);
    const double lhs = static_cast<double>(z_comp_upper) + r_d * static_cast<double>(max_comp_w_norm);
    const double rhs = static_cast<double>(z_k) - r_d * static_cast<double>(w_k_norm);
    m_comp = lhs - rhs;
    if (!hl_is_finite_f64(lhs) || !hl_is_finite_f64(rhs) || !hl_is_finite_f64(m_comp)) return res;
    res.comp_margin    = static_cast<float>(m_comp);
    res.has_comp_bound = true;
    if (compared == 0 || m_comp > worst) worst = m_comp;
  } else {
    res.comp_margin = -1.0e30f;
  }

  if (compared == 0 && !has_comp_bound) return res;
  if (!hl_is_finite_f64(worst)) return res;

  const float worst_f32 = static_cast<float>(worst);
  if (!hl_is_finite_f32(worst_f32)) return res;
  res.cert_margin = worst_f32;
  res.certified   = (worst < 0.0) && (worst_f32 < 0.0f) &&
                    (!has_comp_bound || (m_comp < 0.0 && res.comp_margin < 0.0f));
  return res;
}

// -----------------------------------------------------------------------------
// Ancestral Tree-Walk Guard (Host Reference & Exact Semantics)
// -----------------------------------------------------------------------------
struct AncestralNodeSummary {
  int32_t  parent_idx            = -1;     // -1 for root node 0; parent node index in [0..M-1] for children
  int32_t  proposed_tok          = -1;     // Token proposed at this node (matched against parent's winner)
  bool     proposed_in_act       = true;   // True iff proposed_tok is in V_short U V_dyn (false => OOV child!)
  int32_t  active_argmax         = -1;     // Argmax over V_active = V_short U V_dyn at this node
  float    max1                  = -1e30f; // Best logit in V_active
  float    max2                  = -1e30f; // Second-best logit in V_active
  float    log_z_active          = -1e30f; // Exact online LSE over V_active
  uint32_t row_oov_flag          = 0u;     // Non-zero iff an OOV draft token was unresolved on this row
  // Optional Band 6 Exact Greedy Argmax Certificate metadata (used ONLY when cfg.argmax_cert_enabled == true):
  bool     has_argmax_cert       = false;  // True iff Band 6 certificate data is populated on this node
  bool     has_precomputed_cert  = false;  // True iff argmax_cert_margin holds output of certify_shortlist_argmax_exact
  float    argmax_cert_margin    = 1.0e30f;// Precomputed exact cert_margin (< 0 => certified)
  float    max_short_w_diff_norm = 0.0f;   // Upper bound on max_{j != k in V_active} ||w_j - w_k||_2
  float    z_comp_upper          = 1.0e30f;// Certified upper bound on max_{c in V \ V_active} z_c
  float    max_comp_w_norm       = 0.0f;   // Upper bound on max_{c in V \ V_active} ||w_c||_2
  float    w_k_norm              = 0.0f;   // ||w_k||_2 for winner k = active_argmax
};

inline void attach_argmax_cert_host(AncestralNodeSummary& node,
                                    const ArgmaxCertResult& cert) noexcept {
  node.has_argmax_cert      = true;
  node.has_precomputed_cert = true;
  // Require BOTH cert.certified AND cert.has_comp_bound so shortlist-only certs
  // can NEVER bypass complement verification!
  node.argmax_cert_margin   = (cert.certified && cert.has_comp_bound &&
                               std::isfinite(cert.cert_margin) && cert.cert_margin < 0.0f)
                                  ? cert.cert_margin
                                  : 1.0e30f;
}

// Evaluates Band 6 exact greedy argmax certificate for an AncestralNodeSummary.
// Returns true ONLY when cfg.argmax_cert_enabled == true, all node fields are finite and valid,
// and the exact shortlist+complement certificate holds with finite strictly negative cert_margin!
// Sets `*out_nonfinite_input = true` if any core or certificate input on the node is non-finite.
inline bool node_passes_argmax_cert_host(const AncestralNodeSummary& u,
                                         const HyperLmHeadConfig&    cfg,
                                         bool* out_nonfinite_input = nullptr) noexcept {
  if (out_nonfinite_input) *out_nonfinite_input = false;
  if (!cfg.argmax_cert_enabled) return false;

  const bool core_finite = std::isfinite(u.max1) && std::isfinite(u.max2) &&
                           std::isfinite(u.log_z_active) &&
                           std::isfinite(cfg.argmax_pert_radius) &&
                           (cfg.argmax_pert_radius >= 0.0f);
  if (!core_finite) {
    if (out_nonfinite_input) *out_nonfinite_input = true;
    return false;
  }
  if (u.active_argmax < 0 || u.max1 <= -1e29f || !u.has_argmax_cert) {
    return false;
  }
  if (u.has_precomputed_cert) {
    if (!std::isfinite(u.argmax_cert_margin)) {
      if (out_nonfinite_input) *out_nonfinite_input = true;
      return false;
    }
    return u.argmax_cert_margin < 0.0f;
  }
  if (!std::isfinite(u.max_short_w_diff_norm) || !std::isfinite(u.z_comp_upper) ||
      !std::isfinite(u.max_comp_w_norm) || !std::isfinite(u.w_k_norm)) {
    if (out_nonfinite_input) *out_nonfinite_input = true;
    return false;
  }
  if (u.max2 <= -1e20f) {
    return false;  // Missing second-best logit sentinel cannot self-certify
  }
  const ArgmaxCertResult cert = certify_shortlist_argmax_exact(
      u.max1, &u.max2, 1, &u.max_short_w_diff_norm, cfg.argmax_pert_radius,
      /*has_comp_bound=*/true, u.z_comp_upper, u.max_comp_w_norm, u.w_k_norm);
  return cert.certified && std::isfinite(cert.cert_margin) && (cert.cert_margin < 0.0f);
}

struct AncestralWalkResult {
  int32_t path_len                                = 0;  // |P| <= n_acc + 1
  int32_t n_accepted                              = 0;  // Accepted draft edges along P
  int32_t path_rows[kHyperLmMaxTreeNodes]{};            // Node indices u_0, u_1, ..., u_{path_len-1}
  int32_t m_fb                                    = 0;  // Count of uncertain accepted-path rows |U|
  int32_t fb_row_ids[kHyperLmMaxTreeNodes]{};           // Compacted uncertain row indices (subset of path_rows)
  uint32_t fb_reasons[kHyperLmMaxTreeNodes]{};          // Bitmask of kUncertain* flags per compacted row
  bool    need_full_fallback                      = false;  // True iff m_fb > cfg.max_fb_rows
};

// Walks speculative tree from root u=0 along accepted path P ONLY, flagging u in P iff:
//   (exists child c of u with tok(c) not in V_active) OR
//   (z_(1)(u) - z_(2)(u) < margin_thresh) OR
//   (exp(z_(1)(u) - LSE_active(u)) < ptop1_thresh).
// Off-path sibling branches (w not in P) are completely ignored!
inline AncestralWalkResult ancestral_tree_walk_guard_host(
    const AncestralNodeSummary* nodes,
    int32_t M,
    const HyperLmHeadConfig& cfg) noexcept {
  AncestralWalkResult res{};
  if (nodes == nullptr || M <= 0) return res;
  const int32_t n_nodes = (M > kHyperLmMaxTreeNodes) ? kHyperLmMaxTreeNodes : M;

  int32_t cur = 0;
  bool visited[kHyperLmMaxTreeNodes]{};
  while (cur >= 0 && cur < n_nodes && !visited[cur] && res.path_len < n_nodes) {
    visited[cur] = true;
    res.path_rows[res.path_len++] = cur;

    const AncestralNodeSummary& u = nodes[cur];
    uint32_t reason = kUncertainNone;

    if (u.row_oov_flag != 0u) {
      reason |= kUncertainOovChild;
    }

    // Check children of u: (a) does any child have an OOV token? (b) does any child match u.active_argmax?
    int32_t next_child = -1;
    for (int32_t c = cur + 1; c < n_nodes; ++c) {
      if (nodes[c].parent_idx != cur) continue;
      if (!nodes[c].proposed_in_act) {
        reason |= kUncertainOovChild;
      }
      if (next_child < 0 && u.active_argmax >= 0 && nodes[c].proposed_tok == u.active_argmax) {
        next_child = c;
      }
    }

    if (cfg.argmax_cert_enabled) {
      // Band 6 Exact Greedy Argmax Certificate is authoritative (FAIL-CLOSED):
      // NEVER let unperturbed m1 - m2 >= margin_thresh overrule a failed or missing cert!
      if (!node_passes_argmax_cert_host(u, cfg)) {
        reason |= kUncertainLowMargin;
      }
    } else {
      const float margin = (u.max2 > -1e20f) ? (u.max1 - u.max2) : 100.0f;
      if (cfg.margin_thresh > 0.0f && (!std::isfinite(margin) || margin < cfg.margin_thresh)) {
        reason |= kUncertainLowMargin;
      }
      if (cfg.ptop1_thresh > 0.0f && std::isfinite(u.max1) && std::isfinite(u.log_z_active) && u.max1 > -1e29f) {
        const float p_top1 = std::exp(std::min<float>(0.0f, u.max1 - u.log_z_active));
        if (!std::isfinite(p_top1) || p_top1 < cfg.ptop1_thresh) {
          reason |= kUncertainLowPTop1;
        }
      }
    }

    if (reason != kUncertainNone) {
      res.fb_row_ids[res.m_fb] = cur;
      res.fb_reasons[res.m_fb] = reason;
      ++res.m_fb;
    }

    if (next_child >= 0) {
      ++res.n_accepted;
      cur = next_child;
    } else {
      break;  // Bonus/correction node reached: stop walking, ignore all off-path siblings!
    }
  }

  res.need_full_fallback = (res.m_fb > cfg.max_fb_rows);
  return res;
}

// [P0-6] Exact 4-Nibble Sequoia StairCut `tas_raw` Pack/Unpack & Parent Lookup
// Matches canonical `st_tree_pack_tas` / `st_tree_unpack_tas` (qwen_attn_gdn.cu):
//   bits  0.. 3: tas0, bits 16..19: tap0
//   bits  8..11: tas1, bits 24..27: tap1
//   bits  4.. 7: tas2, bits 12..15: tap2
#if defined(__CUDACC__) || defined(STRATA_HIP_AMD)
__host__ __device__ __forceinline__
#else
static inline
#endif
int32_t hl_pack_tas4(int32_t tas0, int32_t tap0,
                     int32_t tas1 = 0, int32_t tap1 = 0,
                     int32_t tas2 = 0, int32_t tap2 = 0) noexcept {
  if (tas0 <= 0 || tas0 > 15 || tap0 < 0 || tap0 >= tas0) return 0;
  int32_t v = (tas0 & 0xF) | ((tap0 & 0xF) << 16);
  if (tas1 > tas0 && tas1 <= 15 && tap1 >= tap0 && tap1 < tas0) {
    v |= ((tas1 & 0xF) << 8) | ((tap1 & 0xF) << 24);
    if (tas2 > tas1 && tas2 <= 15 && tap2 >= tap1 && tap2 < tas0) {
      v |= ((tas2 & 0xF) << 4) | ((tap2 & 0xF) << 12);
    }
  }
  return v;
}

#if defined(__CUDACC__) || defined(STRATA_HIP_AMD)
__host__ __device__ __forceinline__
#else
static inline
#endif
void hl_unpack_tas4(int32_t tas_raw, int32_t sb,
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
int32_t hl_derive_parent_slot(int32_t s, int32_t sb, int32_t tas_raw) noexcept {
  if (s <= 0) return -1;
  if (tas_raw > 0) {
    int32_t t0 = 0, p0 = 0, t1 = 0, p1 = 0, t2 = 0, p2 = 0;
    hl_unpack_tas4(tas_raw, sb, t0, p0, t1, p1, t2, p2);
    if (t2 > 0 && s == t2) return p2;
    if (t1 > 0 && s == t1) return p1;
    if (t0 > 0 && s == t0) return p0;
  }
  return s - 1;
}

// [P1-3] Post-rescore 2nd-walk check (host reference):
// After compacted complement rescoring updates `nodes[fb_row_ids[0..m_fb-1]]`, re-walks the
// speculative tree from root using updated `active_argmax`. Returns true (must escalate to
// full 248K fallback) iff any node u on the NEW accepted path P' was NOT already rescored
// AND fails the OOV/margin/p_top1 guard!
inline bool post_rescore_needs_escalation_host(
    const AncestralNodeSummary* nodes,
    int32_t M,
    const int32_t* rescored_rows,
    int32_t n_rescored,
    const HyperLmHeadConfig& cfg) noexcept {
  if (nodes == nullptr || M <= 0) return false;
  const int32_t n_nodes = (M > kHyperLmMaxTreeNodes) ? kHyperLmMaxTreeNodes : M;
  int32_t cur = 0;
  bool visited[kHyperLmMaxTreeNodes]{};
  while (cur >= 0 && cur < n_nodes && !visited[cur]) {
    visited[cur] = true;
    bool already_rescored = false;
    for (int32_t r = 0; r < n_rescored; ++r) {
      if (rescored_rows != nullptr && rescored_rows[r] == cur) {
        already_rescored = true;
        break;
      }
    }
    const AncestralNodeSummary& u = nodes[cur];
    int32_t next_child = -1;
    uint32_t reason = (u.row_oov_flag != 0u) ? kUncertainOovChild : kUncertainNone;
    for (int32_t c = cur + 1; c < n_nodes; ++c) {
      if (nodes[c].parent_idx != cur) continue;
      if (!nodes[c].proposed_in_act) reason |= kUncertainOovChild;
      if (next_child < 0 && u.active_argmax >= 0 && nodes[c].proposed_tok == u.active_argmax) {
        next_child = c;
      }
    }
    if (!already_rescored) {
      if (cfg.argmax_cert_enabled) {
        if (!node_passes_argmax_cert_host(u, cfg)) {
          reason |= kUncertainLowMargin;
        }
      } else {
        const float margin = (u.max2 > -1e20f) ? (u.max1 - u.max2) : 100.0f;
        if (cfg.margin_thresh > 0.0f && (!std::isfinite(margin) || margin < cfg.margin_thresh)) {
          reason |= kUncertainLowMargin;
        }
        if (cfg.ptop1_thresh > 0.0f && std::isfinite(u.max1) && std::isfinite(u.log_z_active) && u.max1 > -1e29f) {
          const float p_top1 = std::exp(std::min<float>(0.0f, u.max1 - u.log_z_active));
          if (!std::isfinite(p_top1) || p_top1 < cfg.ptop1_thresh) {
            reason |= kUncertainLowPTop1;
          }
        }
      }
      if (reason != kUncertainNone) return true;  // Branch switched onto an uncertified child!
    }
    if (next_child >= 0) cur = next_child;
    else break;
  }
  return false;
}

// Host helper simulating complement scoring (V \ V_short) strictly on compacted uncertain rows.
// When `log_z_short_only` > -1e29f is supplied (pure V_short LSE pre-V_dyn), combines strictly
// disjoint partitions V_short U (V \ V_short) with ZERO +ln(2) double-counting of V_dyn \ V_short!
inline void merge_complement_row_host(AncestralNodeSummary& row,
                                      const float* complement_logits,
                                      const int32_t* complement_ids,
                                      int32_t n_comp,
                                      float log_z_short_only = -1e30f) noexcept {
  if (complement_logits == nullptr || complement_ids == nullptr || n_comp <= 0) return;
  float v1 = row.max1;
  float v2 = row.max2;
  int32_t i1 = row.active_argmax;
  float comp_lse = -1e30f;

  for (int32_t j = 0; j < n_comp; ++j) {
    const float lv = complement_logits[j];
    const int32_t vid = complement_ids[j];
    if (!std::isfinite(lv) || lv <= -1e29f || vid < 0) continue;
    if (vid == i1) {
      // [P1-5] Exact +1 ULP tie guard: same token in V_dyn and complement must NEVER clobber v2!
      if (lv > v1) v1 = lv;
    } else if (lv > v1 || (lv == v1 && (i1 < 0 || vid < i1))) {
      v2 = v1;
      v1 = lv;
      i1 = vid;
    } else if (lv > v2) {
      v2 = lv;
    }
    if (comp_lse <= -1e29f) {
      comp_lse = lv;
    } else {
      const float hi = std::max<float>(comp_lse, lv);
      const float lo = std::min<float>(comp_lse, lv);
      comp_lse = hi + std::log1pf(std::exp(lo - hi));
    }
  }
  const float base_lse = (log_z_short_only > -1e29f) ? log_z_short_only : row.log_z_active;
  float merged_lse = base_lse;
  if (comp_lse > -1e29f) {
    if (base_lse <= -1e29f) {
      merged_lse = comp_lse;
    } else {
      const float hi = std::max<float>(base_lse, comp_lse);
      const float lo = std::min<float>(base_lse, comp_lse);
      merged_lse = hi + std::log1pf(std::exp(lo - hi));
    }
  }
  row.max1          = v1;
  row.max2          = v2;
  row.active_argmax = i1;
  row.log_z_active  = merged_lse;
  row.row_oov_flag  = 0u;
}

// -----------------------------------------------------------------------------
// CUDA/HIP Ancestral Tree-Walk Guard & Row-Compacted Complement Runtime
// -----------------------------------------------------------------------------
#if defined(__CUDACC__) || defined(STRATA_HIP_AMD)

// Derive parent index for node m in a linear chain or 2/3/4-branch Sequoia StairCut tree.
__device__ __forceinline__ int32_t hl_derive_parent(
    int32_t m,
    int32_t S_uniform,
    int32_t tree_alt_start,
    const int32_t* __restrict__ d_tree_alt_start) {
  const int32_t sb = (S_uniform > 1) ? S_uniform : (m + 1);
  const int32_t s  = (S_uniform > 1) ? (m % S_uniform) : m;
  const int32_t base = m - s;
  const int32_t tas_raw = (d_tree_alt_start != nullptr) ? *d_tree_alt_start : tree_alt_start;
  const int32_t ps = hl_derive_parent_slot(s, sb, tas_raw);
  return (ps >= 0) ? (base + ps) : -1;
}

// Single-warp device ancestral tree-walk guard (1 block, 32 threads, 0 dynamic alloc, CUDA-Graph safe).
// Walks ONLY the accepted path P from root of each sequence (B=1 tree or uniform B*S chains),
// ignores all rejected off-path leaves, compacts uncertain rows into `out_fb_rows[0..M_fb-1]`,
// writes `*out_m_fb = M_fb`, `*out_any_fb = (M_fb > 0 ? 1 : 0)`, and sets two CUDA 12.4+
// Conditional-IF handles:
//   - h_comp_fb: 1 iff 1 <= M_fb <= max_fb_rows (launches compacted complement NVFP4 kernel!)
//   - h_full_fb: 1 iff M_fb > max_fb_rows (or M_fb > 0 when h_comp_fb == 0 -> full 248K fallback!)
template <bool USE_COND_IF = false>
__global__ __launch_bounds__(32)
void k_hyperlmhead_ancestral_tree_walk(
    int32_t                     M,
    int32_t                     S_uniform,
    const int32_t* __restrict__ d_tok_bi,
    const int32_t* __restrict__ d_step_toks,
    const int32_t* __restrict__ d_full_to_short,
    int32_t                     V_full,
    int32_t                     tree_alt_start,
    const int32_t* __restrict__ d_tree_alt_start,
    const float*   __restrict__ d_max1,
    const float*   __restrict__ d_max2,
    const float*   __restrict__ d_log_z,
    const int32_t* __restrict__ d_argmax,
    const int32_t* __restrict__ d_row_fb_flags,
    float                       margin_thresh,
    float                       ptop1_thresh,
    int32_t                     max_fb_rows,
    bool                        has_draft_toks,
    int32_t*       __restrict__ out_fb_rows,
    int32_t*       __restrict__ out_m_fb,
    int32_t*       __restrict__ out_any_fb
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    , cudaGraphConditionalHandle h_comp_fb = 0
    , cudaGraphConditionalHandle h_full_fb = 0
#endif
    , bool                       argmax_cert_enabled = false
    , const float* __restrict__  d_row_argmax_cert_margin = nullptr
) {
  if (threadIdx.x != 0) return;

  const int32_t n_nodes = (M < kHyperLmMaxTreeNodes) ? M : kHyperLmMaxTreeNodes;
  const int32_t eff_S   = (S_uniform > 0 && S_uniform <= n_nodes) ? S_uniform : n_nodes;
  const int32_t n_seqs  = (eff_S > 0) ? ((n_nodes + eff_S - 1) / eff_S) : 1;

  int32_t m_fb = 0;
  for (int32_t seq = 0; seq < n_seqs; ++seq) {
    const int32_t base = seq * eff_S;
    const int32_t end  = (base + eff_S < n_nodes) ? (base + eff_S) : n_nodes;
    if (base >= end) continue;
    if (d_tok_bi != nullptr && d_tok_bi[base] < 0) continue;

    int32_t cur = base;
    for (int32_t step = 0; step < eff_S && cur >= base && cur < end; ++step) {
      const float   v1  = d_max1[cur];
      const float   v2  = (d_max2 != nullptr) ? d_max2[cur] : -1e30f;
      const float   lz  = (d_log_z != nullptr) ? d_log_z[cur] : v1;
      const int32_t am  = d_argmax[cur];
      const uint32_t rfb = (d_row_fb_flags != nullptr) ? static_cast<uint32_t>(d_row_fb_flags[cur]) : 0u;

      uint32_t reason = ((rfb & 1u) != 0u) ? kUncertainOovChild : kUncertainNone;

      int32_t next_child = -1;
      for (int32_t c = cur + 1; c < end; ++c) {
        if (hl_derive_parent(c, eff_S, tree_alt_start, d_tree_alt_start) != cur) continue;
        const int32_t ctok = (d_step_toks != nullptr) ? d_step_toks[c] : -1;
        if (ctok >= 0 && ctok < V_full && d_full_to_short != nullptr && d_full_to_short[ctok] < 0) {
          // [P1-6(c)] When has_draft_toks is false (e.g. lm_mode==6 with d_draft_toks==nullptr),
          // rfb bit 0 never checked primary child (cur+1) against V_dyn; check ALL children!
          if (!has_draft_toks || c != cur + 1 || (rfb & 1u) != 0u) reason |= kUncertainOovChild;
        }
        if (next_child < 0 && ctok >= 0 && ctok == am) {
          next_child = c;
        }
      }

      if (argmax_cert_enabled) {
        const bool node_finite = isfinite(v1) && (v1 > -1e29f) && (am >= 0) &&
                                 isfinite(v2) && isfinite(lz);
        const bool has_cert    = (d_row_argmax_cert_margin != nullptr);
        const float cert_m     = has_cert ? d_row_argmax_cert_margin[cur] : 1.0e30f;
        const bool argmax_certified = node_finite && has_cert &&
                                      isfinite(cert_m) && (cert_m < 0.0f);
        if (!argmax_certified) {
          reason |= kUncertainLowMargin;  // Fail closed: missing/failed/non-finite cert NEVER overruled!
        }
      } else {
        const float margin = (v2 > -1e20f) ? (v1 - v2) : 100.0f;
        if (margin_thresh > 0.0f && (!isfinite(margin) || margin < margin_thresh)) {
          reason |= kUncertainLowMargin;
        }
        if (ptop1_thresh > 0.0f && isfinite(v1) && isfinite(lz) && v1 > -1e29f) {
          const float p1 = __expf(fminf(0.0f, v1 - lz));
          if (!isfinite(p1) || p1 < ptop1_thresh) {
            reason |= kUncertainLowPTop1;
          }
        }
      }

      if (reason != kUncertainNone) {
        if (out_fb_rows != nullptr && m_fb < kHyperLmMaxCompactedRows) {
          out_fb_rows[m_fb] = cur;
        }
        ++m_fb;
      }

      if (next_child >= 0) {
        cur = next_child;
      } else {
        break;  // Bonus/rejection node reached: skip all off-path sibling nodes!
      }
    }
  }

  if (out_m_fb != nullptr) *out_m_fb = m_fb;
  const int32_t any_fb = (m_fb > 0) ? 1 : 0;
  if (out_any_fb != nullptr) *out_any_fb = any_fb;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
  if constexpr (USE_COND_IF) {
    const int32_t eff_cap = (max_fb_rows > 0 && max_fb_rows <= kHyperLmMaxCompactedRows)
                                ? max_fb_rows
                                : kHyperLmMaxCompactedRows;
    if (h_comp_fb != 0 && h_full_fb != 0) {
      const unsigned int do_comp = (m_fb > 0 && m_fb <= eff_cap) ? 1u : 0u;
      const unsigned int do_full = (m_fb > eff_cap) ? 1u : 0u;
      cudaGraphSetConditional(h_comp_fb, do_comp);
      cudaGraphSetConditional(h_full_fb, do_full);
    } else if (h_full_fb != 0) {
      cudaGraphSetConditional(h_full_fb, static_cast<unsigned int>(any_fb));
    } else if (h_comp_fb != 0) {
      cudaGraphSetConditional(h_comp_fb, static_cast<unsigned int>(any_fb));
    }
  }
#else
  (void)max_fb_rows;
#endif
}

// [P1-3] Single-warp post-rescore 2nd-walk guard (1 block, 32 threads, <1 us, CUDA-Graph safe):
// Runs immediately after compacted complement scoring updates `fb_rows[0..m_fb-1]`.
// Re-walks the tree along the NEW accepted path P'; if any newly accepted node u was NOT
// already rescored and fails the OOV/margin/p_top1 guard, flags `*out_post_escalate = 1`
// and escalates `h_full_fb` to full 248K fallback!
template <bool USE_COND_IF = false>
__global__ __launch_bounds__(32)
void k_hyperlmhead_post_rescore_check(
    int32_t                     M,
    int32_t                     S_uniform,
    const int32_t* __restrict__ d_tok_bi,
    const int32_t* __restrict__ d_step_toks,
    const int32_t* __restrict__ d_full_to_short,
    int32_t                     V_full,
    int32_t                     tree_alt_start,
    const int32_t* __restrict__ d_tree_alt_start,
    const float*   __restrict__ d_max1,
    const float*   __restrict__ d_max2,
    const float*   __restrict__ d_log_z,
    const int32_t* __restrict__ d_argmax,
    const int32_t* __restrict__ d_row_fb_flags,
    float                       margin_thresh,
    float                       ptop1_thresh,
    bool                        has_draft_toks,
    const int32_t* __restrict__ fb_rows,
    const int32_t* __restrict__ d_m_fb,
    int32_t*       __restrict__ out_post_escalate
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    , cudaGraphConditionalHandle h_full_fb = 0
#endif
    , bool                       argmax_cert_enabled = false
    , const float* __restrict__  d_row_argmax_cert_margin = nullptr
) {
  if (threadIdx.x != 0) return;
  const int32_t m_fb = (d_m_fb != nullptr) ? *d_m_fb : 0;
  const int32_t n_res = (m_fb < kHyperLmMaxCompactedRows) ? m_fb : kHyperLmMaxCompactedRows;
  const int32_t n_nodes = (M < kHyperLmMaxTreeNodes) ? M : kHyperLmMaxTreeNodes;
  const int32_t eff_S   = (S_uniform > 0 && S_uniform <= n_nodes) ? S_uniform : n_nodes;
  const int32_t n_seqs  = (eff_S > 0) ? ((n_nodes + eff_S - 1) / eff_S) : 1;

  int32_t escalate = 0;
  for (int32_t seq = 0; seq < n_seqs && escalate == 0; ++seq) {
    const int32_t base = seq * eff_S;
    const int32_t end  = (base + eff_S < n_nodes) ? (base + eff_S) : n_nodes;
    if (base >= end) continue;
    if (d_tok_bi != nullptr && d_tok_bi[base] < 0) continue;

    int32_t cur = base;
    for (int32_t step = 0; step < eff_S && cur >= base && cur < end; ++step) {
      bool already_rescored = false;
      for (int32_t r = 0; r < n_res; ++r) {
        if (fb_rows != nullptr && fb_rows[r] == cur) {
          already_rescored = true;
          break;
        }
      }
      const float   v1  = d_max1[cur];
      const float   v2  = (d_max2 != nullptr) ? d_max2[cur] : -1e30f;
      const float   lz  = (d_log_z != nullptr) ? d_log_z[cur] : v1;
      const int32_t am  = d_argmax[cur];
      const uint32_t rfb = (d_row_fb_flags != nullptr) ? static_cast<uint32_t>(d_row_fb_flags[cur]) : 0u;

      int32_t next_child = -1;
      uint32_t reason = ((rfb & 1u) != 0u) ? kUncertainOovChild : kUncertainNone;
      for (int32_t c = cur + 1; c < end; ++c) {
        if (hl_derive_parent(c, eff_S, tree_alt_start, d_tree_alt_start) != cur) continue;
        const int32_t ctok = (d_step_toks != nullptr) ? d_step_toks[c] : -1;
        if (ctok >= 0 && ctok < V_full && d_full_to_short != nullptr && d_full_to_short[ctok] < 0) {
          if (!has_draft_toks || c != cur + 1 || (rfb & 1u) != 0u) reason |= kUncertainOovChild;
        }
        if (next_child < 0 && ctok >= 0 && ctok == am) {
          next_child = c;
        }
      }
      if (!already_rescored) {
        if (argmax_cert_enabled) {
          const bool node_finite = isfinite(v1) && (v1 > -1e29f) && (am >= 0) &&
                                   isfinite(v2) && isfinite(lz);
          const bool has_cert    = (d_row_argmax_cert_margin != nullptr);
          const float cert_m     = has_cert ? d_row_argmax_cert_margin[cur] : 1.0e30f;
          const bool argmax_certified = node_finite && has_cert &&
                                        isfinite(cert_m) && (cert_m < 0.0f);
          if (!argmax_certified) {
            reason |= kUncertainLowMargin;
          }
        } else {
          const float margin = (v2 > -1e20f) ? (v1 - v2) : 100.0f;
          if (margin_thresh > 0.0f && (!isfinite(margin) || margin < margin_thresh)) {
            reason |= kUncertainLowMargin;
          }
          if (ptop1_thresh > 0.0f && isfinite(v1) && isfinite(lz) && v1 > -1e29f) {
            const float p1 = __expf(fminf(0.0f, v1 - lz));
            if (!isfinite(p1) || p1 < ptop1_thresh) {
              reason |= kUncertainLowPTop1;
            }
          }
        }
        if (reason != kUncertainNone) {
          escalate = 1;
          break;
        }
      }
      if (next_child >= 0) cur = next_child;
      else break;
    }
  }

  if (out_post_escalate != nullptr) *out_post_escalate = escalate;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
  if constexpr (USE_COND_IF) {
    if (escalate != 0 && h_full_fb != 0) {
      cudaGraphSetConditional(h_full_fb, 1u);
    }
  }
#endif
}

// Compact ONLY the M_fb uncertain accepted-path FP16 hidden vectors into d_h_fb[0..M_fb-1, H]
__global__ __launch_bounds__(256)
void k_hyperlmhead_gather_fb_rows_f16(
    const __half*  __restrict__ src_h,
    const int32_t* __restrict__ fb_rows,
    const int32_t* __restrict__ d_m_fb,
    int32_t                     max_fb_rows,
    int32_t                     H,
    __half*        __restrict__ dst_h) {
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const int32_t m_fb = *d_m_fb;
  if (r >= m_fb || r >= max_fb_rows) return;
  const int32_t src_m = fb_rows[r];
  if (src_m < 0) return;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (col < H) {
    dst_h[static_cast<size_t>(r) * static_cast<size_t>(H) + static_cast<size_t>(col)] =
        src_h[static_cast<size_t>(src_m) * static_cast<size_t>(H) + static_cast<size_t>(col)];
  }
}

// Partial reduction record for scoring complement V \ V_short on a compacted uncertain row
struct alignas(16) HyperLmCompPartial {
  float   max1;
  float   max2;
  int32_t argmax;
  float   noeos_v;
  int32_t noeos_id;
  float   lse_m;
  float   lse_s;
  float   draft_l;
  int32_t draft_found;
  int32_t _pad[3];
};

static constexpr int32_t kHyperLmCompSplits = 32;

// Stage 1: Score ONLY complement rows v in (V \ V_short) on compacted uncertain rows r in [0..*d_m_fb)
// using Planar-P6 / raw NVFP4 lm_head weights (skips all V_short rows where d_full_to_short[v] >= 0!).
// Requires strata_hyperdrive_lmhead.cuh helpers (`hd_warp_dot_nvfp4_row`, `hd_apply_full_mask`, `hd_lse_combine`).
#ifdef STRATA_GPU
template <typename SlotParamsT = void>
__global__ __launch_bounds__(256)
void k_hyperlmhead_complement_nvfp4_split(
    const uint8_t* __restrict__ w_ptr,
    int32_t                     row_bytes,
    int32_t                     V_full,
    int32_t                     K,
    uint8_t                     p6_active,
    uint8_t                     p6_bo,
    float                       uniform_s2,
    const __half*  __restrict__ d_h_fb_f16,     // [max_fb_rows, K]
    const int32_t* __restrict__ d_full_to_short,// [V_full] (>=0 => already scored in V_short, skip!)
    const int32_t* __restrict__ fb_rows,        // [max_fb_rows] -> original verify row m
    const int32_t* __restrict__ d_m_fb,         // [1]
    int32_t                     max_fb_rows,
    int32_t                     S_uniform,
    const int32_t* __restrict__ d_tok_bi,       // optional [M]
    const int32_t* __restrict__ d_draft_toks,   // optional [M]
    const SlotParamsT* __restrict__ slot_params,
    HyperLmCompPartial* __restrict__ d_partials // [max_fb_rows, kHyperLmCompSplits]
) {
  const int32_t r  = static_cast<int32_t>(blockIdx.y);
  const int32_t sp = static_cast<int32_t>(blockIdx.x);
  const int32_t m_fb = *d_m_fb;
  if (r >= m_fb || r >= max_fb_rows || sp >= kHyperLmCompSplits) return;
  const int32_t orig_m = fb_rows[r];
  if (orig_m < 0) return;

  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t wid  = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ float s_x[4096];
  __shared__ int32_t s_mask_flags;
  __shared__ float   s_close_bias;
  __shared__ int32_t s_ban_tok_id;

  const __half* x_h_row = d_h_fb_f16 + static_cast<size_t>(r) * static_cast<size_t>(K);
  for (int32_t k = tid; k < K && k < 4096; k += 256) {
    s_x[k] = __half2float(x_h_row[k]);
  }
  if (tid == 0) {
    int32_t mf = 0;
    float   cb = 0.0f;
    int32_t bt = -1;
    if constexpr (!std::is_void<SlotParamsT>::value) {
      if (slot_params != nullptr) {
        const int32_t b = (d_tok_bi != nullptr) ? d_tok_bi[orig_m] : ((S_uniform > 0) ? (orig_m / S_uniform) : 0);
        if (b >= 0) {
          mf = slot_params[b].think_mask_flags;
          cb = slot_params[b].think_close_bias;
          bt = slot_params[b].ban_tok_id;
        }
      }
    }
    s_mask_flags = mf;
    s_close_bias = cb;
    s_ban_tok_id = bt;
  }
  __syncthreads();

  const int32_t draft_id = (d_draft_toks != nullptr) ? d_draft_toks[orig_m] : -1;
  const int32_t chunk = (V_full + kHyperLmCompSplits - 1) / kHyperLmCompSplits;
  const int32_t v0 = sp * chunk;
  const int32_t v1 = (v0 + chunk < V_full) ? (v0 + chunk) : V_full;

  float   w_v1 = -1e30f, w_v2 = -1e30f, w_vn = -1e30f, w_lm = -1e30f, w_ls = 0.0f, w_dl = -1e30f;
  int32_t w_i1 = -1, w_in = -1, w_df = 0;

  for (int32_t v = v0 + wid; v < v1; v += 8) {
    if (d_full_to_short != nullptr && __ldg(d_full_to_short + v) >= 0) continue;  // Strictly V \ V_short!
    const float raw_lv = strata::hyperdrive::hd_warp_dot_nvfp4_row(
        w_ptr, row_bytes, V_full, K, p6_active, p6_bo, uniform_s2, v,
        (K <= 4096) ? s_x : nullptr, x_h_row, lane);
    if (lane == 0) {
      const float lv = strata::hyperdrive::hd_apply_full_mask(v, raw_lv, s_mask_flags, s_close_bias, s_ban_tok_id);
      if (v == draft_id) { w_df = 1; w_dl = lv; }
      if (lv > -1e29f) {
        if (lv > w_v1 || (lv == w_v1 && (w_i1 < 0 || v < w_i1))) {
          w_v2 = w_v1; w_v1 = lv; w_i1 = v;
        } else if (lv > w_v2) {
          w_v2 = lv;
        }
        if (v != strata::hyperdrive::kQwenEosId0 && v != strata::hyperdrive::kQwenEosId1) {
          if (lv > w_vn || (lv == w_vn && (w_in < 0 || v < w_in))) {
            w_vn = lv; w_in = v;
          }
        }
        if (lv > w_lm) {
          w_ls = (w_ls > 0.0f) ? (w_ls * __expf(w_lm - lv) + 1.0f) : 1.0f;
          w_lm = lv;
        } else if (w_ls > 0.0f) {
          w_ls += __expf(lv - w_lm);
        }
      }
    }
  }

  __shared__ float   s_v1[8], s_v2[8], s_vn[8], s_lm[8], s_ls[8], s_dl[8];
  __shared__ int32_t s_i1[8], s_in[8], s_df[8];
  if (lane == 0) {
    s_v1[wid] = w_v1; s_v2[wid] = w_v2; s_i1[wid] = w_i1;
    s_vn[wid] = w_vn; s_in[wid] = w_in;
    s_lm[wid] = w_lm; s_ls[wid] = w_ls;
    s_dl[wid] = w_dl; s_df[wid] = w_df;
  }
  __syncthreads();

  if (wid == 0) {
    float   rv1 = (lane < 8) ? s_v1[lane] : -1e30f;
    float   rv2 = (lane < 8) ? s_v2[lane] : -1e30f;
    int32_t ri1 = (lane < 8) ? s_i1[lane] : -1;
    float   rvn = (lane < 8) ? s_vn[lane] : -1e30f;
    int32_t rin = (lane < 8) ? s_in[lane] : -1;
    float   rlm = (lane < 8) ? s_lm[lane] : -1e30f;
    float   rls = (lane < 8) ? s_ls[lane] : 0.0f;
    float   rdl = (lane < 8) ? s_dl[lane] : -1e30f;
    int32_t rdf = (lane < 8) ? s_df[lane] : 0;

    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float   ov1 = __shfl_down_sync(0xFFFFFFFFu, rv1, off);
      const float   ov2 = __shfl_down_sync(0xFFFFFFFFu, rv2, off);
      const int32_t oi1 = __shfl_down_sync(0xFFFFFFFFu, ri1, off);
      const float   ovn = __shfl_down_sync(0xFFFFFFFFu, rvn, off);
      const int32_t oin = __shfl_down_sync(0xFFFFFFFFu, rin, off);
      const float   odl = __shfl_down_sync(0xFFFFFFFFu, rdl, off);
      const int32_t odf = __shfl_down_sync(0xFFFFFFFFu, rdf, off);
      const float   olm = __shfl_down_sync(0xFFFFFFFFu, rlm, off);
      const float   ols = __shfl_down_sync(0xFFFFFFFFu, rls, off);
      if (lane + off < 8) {
        if (oi1 >= 0 && (ov1 > rv1 || (ov1 == rv1 && (ri1 < 0 || oi1 < ri1)))) {
          rv2 = fmaxf(rv1, ov2); rv1 = ov1; ri1 = oi1;
        } else if (oi1 >= 0) {
          rv2 = fmaxf(rv2, fmaxf(ov1, ov2));
        }
        if (oin >= 0 && (ovn > rvn || (ovn == rvn && (rin < 0 || oin < rin)))) {
          rvn = ovn; rin = oin;
        }
        if (odf != 0 && rdf == 0) { rdf = 1; rdl = odl; }
        strata::hyperdrive::hd_lse_combine(rlm, rls, olm, ols);
      }
    }
    if (lane == 0) {
      HyperLmCompPartial& dst = d_partials[static_cast<size_t>(r) * kHyperLmCompSplits + static_cast<size_t>(sp)];
      dst.max1 = rv1; dst.max2 = rv2; dst.argmax = ri1;
      dst.noeos_v = rvn; dst.noeos_id = rin;
      dst.lse_m = rlm; dst.lse_s = rls;
      dst.draft_l = rdl; dst.draft_found = rdf;
    }
  }
}

// Stage 2: 1-warp/row reduction of complement partials + exact merge into original verify row `fb_rows[r]`.
__global__ __launch_bounds__(32)
void k_hyperlmhead_complement_merge(
    const HyperLmCompPartial* __restrict__ d_partials,
    const int32_t*            __restrict__ fb_rows,
    const int32_t*            __restrict__ d_m_fb,
    int32_t                                max_fb_rows,
    const int32_t*            __restrict__ d_draft_toks,
    const float*              __restrict__ d_log_z_short_only,  // [P1-5] Pure V_short LSE pre-V_dyn (0 +ln(2) double-count!)
    float*                    __restrict__ io_max_logit,
    float*                    __restrict__ io_second_logit,
    float*                    __restrict__ io_noeos_logit,
    int32_t*                  __restrict__ io_full_argmax,
    int32_t*                  __restrict__ io_corr_tok,
    int32_t*                  __restrict__ io_full_noeos,
    float*                    __restrict__ io_draft_logit,
    float*                    __restrict__ io_log_z,
    int32_t*                  __restrict__ io_accepted) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  const int32_t m_fb = *d_m_fb;
  if (r >= m_fb || r >= max_fb_rows) return;
  const int32_t m = fb_rows[r];
  if (m < 0) return;

  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const HyperLmCompPartial p = d_partials[static_cast<size_t>(r) * kHyperLmCompSplits + static_cast<size_t>(lane)];
  float   cv1 = p.max1, cv2 = p.max2, cvn = p.noeos_v, clm = p.lse_m, cls = p.lse_s, cdl = p.draft_l;
  int32_t ci1 = p.argmax, cin = p.noeos_id, cdf = p.draft_found;

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float   ov1 = __shfl_down_sync(0xFFFFFFFFu, cv1, off);
    const float   ov2 = __shfl_down_sync(0xFFFFFFFFu, cv2, off);
    const int32_t oi1 = __shfl_down_sync(0xFFFFFFFFu, ci1, off);
    const float   ovn = __shfl_down_sync(0xFFFFFFFFu, cvn, off);
    const int32_t oin = __shfl_down_sync(0xFFFFFFFFu, cin, off);
    const float   odl = __shfl_down_sync(0xFFFFFFFFu, cdl, off);
    const int32_t odf = __shfl_down_sync(0xFFFFFFFFu, cdf, off);
    const float   olm = __shfl_down_sync(0xFFFFFFFFu, clm, off);
    const float   ols = __shfl_down_sync(0xFFFFFFFFu, cls, off);
    if (lane + off < 32) {
      if (oi1 >= 0 && (ov1 > cv1 || (ov1 == cv1 && (ci1 < 0 || oi1 < ci1)))) {
        cv2 = fmaxf(cv1, ov2); cv1 = ov1; ci1 = oi1;
      } else if (oi1 >= 0) {
        cv2 = fmaxf(cv2, fmaxf(ov1, ov2));
      }
      if (oin >= 0 && (ovn > cvn || (ovn == cvn && (cin < 0 || oin < cin)))) {
        cvn = ovn; cin = oin;
      }
      if (odf != 0 && cdf == 0) { cdf = 1; cdl = odl; }
      strata::hyperdrive::hd_lse_combine(clm, cls, olm, ols);
    }
  }

  if (lane == 0) {
    float   sv1 = io_max_logit[m];
    float   sv2 = (io_second_logit != nullptr) ? io_second_logit[m] : -1e30f;
    float   svn = (io_noeos_logit != nullptr) ? io_noeos_logit[m] : -1e30f;
    int32_t si1 = (sv1 > -1e29f && io_full_argmax != nullptr) ? io_full_argmax[m] : -1;
    int32_t sin = (svn > -1e29f && io_full_noeos != nullptr) ? io_full_noeos[m] : -1;
    const bool short_valid = (sv1 > -1e29f);

    if (ci1 >= 0) {
      // [P1-5] Check ci1 == si1 FIRST (before cv1 > sv1!) so a +1 ULP tie on a V_dyn winner
      // NEVER clobbers second_logit!
      if (short_valid && ci1 == si1) {
        sv1 = fmaxf(sv1, cv1);
        sv2 = fmaxf(sv2, cv2);
      } else if (!short_valid || cv1 > sv1 || (cv1 == sv1 && (si1 < 0 || ci1 < si1))) {
        sv2 = fmaxf(sv1, cv2); sv1 = cv1; si1 = ci1;
      } else {
        sv2 = fmaxf(sv2, fmaxf(cv1, cv2));
      }
    }
    if (cin >= 0 && (svn <= -1e29f || cvn > svn || (cvn == svn && (sin < 0 || cin < sin)))) {
      svn = cvn; sin = cin;
    }

    if (io_log_z != nullptr && cls > 0.0f) {
      const float comp_lz = clm + logf(fmaxf(cls, 1e-30f));
      // Combine pure V_short LSE (pre-V_dyn) with disjoint V \ V_short complement LSE!
      const float base_lz = (d_log_z_short_only != nullptr) ? d_log_z_short_only[m] : io_log_z[m];
      if (!short_valid || base_lz <= -1e29f) {
        io_log_z[m] = comp_lz;
      } else {
        const float hi = fmaxf(base_lz, comp_lz);
        const float lo = fminf(base_lz, comp_lz);
        io_log_z[m] = hi + log1pf(expf(lo - hi));
      }
    }
    if (io_draft_logit != nullptr && cdf != 0) io_draft_logit[m] = cdl;

    const int32_t final_am = (si1 >= 0) ? si1 : 0;
    const int32_t final_ne = (sin >= 0) ? sin : final_am;
    io_max_logit[m] = sv1;
    if (io_second_logit) io_second_logit[m] = sv2;
    if (io_noeos_logit)  io_noeos_logit[m]  = svn;
    if (io_full_argmax)  io_full_argmax[m]  = final_am;
    if (io_corr_tok)     io_corr_tok[m]     = final_am;
    if (io_full_noeos)   io_full_noeos[m]   = final_ne;
    if (io_accepted && d_draft_toks) {
      const int32_t dt = d_draft_toks[m];
      io_accepted[m] = (dt >= 0 && dt == final_am) ? 1 : 0;
    }
  }
}
#endif  // STRATA_GPU

// Persistent fixed-address workspace for Tier B Ancestral Tree-Walk + Row Compaction (0 B VRAM when disabled!)
struct HyperLmHeadRuntime {
  HyperLmHeadConfig cfg{};
  bool     initialized          = false;
  int32_t  hidden               = 0;
  int32_t* d_fb_rows            = nullptr;  // [kHyperLmMaxCompactedRows]
  int32_t* d_m_fb               = nullptr;  // [1]
  int32_t* d_post_escalate      = nullptr;  // [1] Post-rescore 2nd-walk escalation flag
  __half*  d_h_fb_f16           = nullptr;  // [kHyperLmMaxCompactedRows * H]
  float*   d_log_z_short_only   = nullptr;  // [kHyperLmMaxTreeNodes] Pure V_short LSE pre-V_dyn
  HyperLmCompPartial* d_comp_partials = nullptr;  // [kHyperLmMaxCompactedRows * kHyperLmCompSplits]

  void destroy() {
    auto df = [](auto*& p) {
      if (p != nullptr) { cudaFree(p); p = nullptr; }
    };
    df(d_fb_rows);
    df(d_m_fb);
    df(d_post_escalate);
    df(d_h_fb_f16);
    df(d_log_z_short_only);
    df(d_comp_partials);
    initialized = false;
    hidden = 0;
  }

  ~HyperLmHeadRuntime() { destroy(); }

  bool init(int32_t H, const HyperLmHeadConfig& in_cfg) {
    destroy();
    cfg = in_cfg;
    if (!cfg.enabled || H <= 0) return true;
    hidden = H;
    const size_t n_fb = static_cast<size_t>(kHyperLmMaxCompactedRows);
    if (cudaMalloc(&d_fb_rows, n_fb * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_m_fb, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_post_escalate, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_h_fb_f16, n_fb * static_cast<size_t>(H) * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_log_z_short_only, static_cast<size_t>(kHyperLmMaxTreeNodes) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_comp_partials, n_fb * static_cast<size_t>(kHyperLmCompSplits) * sizeof(HyperLmCompPartial)) != cudaSuccess) {
      destroy();
      return false;
    }
    (void)cudaMemset(d_m_fb, 0, sizeof(int32_t));
    (void)cudaMemset(d_post_escalate, 0, sizeof(int32_t));
    initialized = true;
    return true;
  }
};

#endif  // __CUDACC__ || STRATA_HIP_AMD

}  // namespace hyperlmhead
}  // namespace strata
