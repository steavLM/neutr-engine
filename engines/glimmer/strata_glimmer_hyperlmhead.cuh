// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_hyperlmhead.cuh — Hyper-LMHead Dual-Tier Accelerator for
//   Meta Muse Glimmer 1.5 (V = 202,048, H = 6,656, Planar-P6/8 NVFP4)
//
// Tier A (`STRATA_HYPERLMHEAD_ZERO_MAT=1`, strictly 0.000000 KL, :8085 & :8086):
//   Zero-Materialization Tree-64 Online ZE Epilogue for `is_ze && M <= 64`:
//     - Fuses 64-bit Philox-4x32-10 Exponential-Race (`z_v/T - ln(E_v)`) +
//       online `(max_s, sum_e)` + Certified Top-64 directly into the LM-head
//       reduction epilogue with `0 B` `[M, V]` `d_logits` DRAM write+read.
//     - Exact single-row fallback when `top_p`/`top_k`/`min_p` tail reaches
//       rank 64 on an accepted-path node (`0.81 MB` instead of `51.72 MB`;
//       off-path uncertified nodes trigger ZERO fallback).
//
// Tier B (`STRATA_HYPERLMHEAD_TIERB=1`, :8086 fast mode ONLY):
//   Ancestral Tree-Walk `32K + 1K DynCtx` Shortlist Guard + Row-Compacted
//   Complement `Cond-IF` Fallback:
//     - Walks Tree-64 from root FIRST using active-shortlist winners, checking
//       margin (`z_(1) - z_(2) < 0.50`), LSE probability (`p1_active < 0.15`),
//       and OOV child guards ONLY on accepted path rows (`<= n_acc + 1`),
//       completely ignoring all 40-55 off-path rejected sibling leaves.
//     - Compacts ONLY uncertain path rows (`M_fb <= 2`) and scores ONLY the
//       complement `V \ V_short` rows inside `cudaGraphCondTypeIf`.
//
// Dual compilation:
//   - Plain host C++20 (`clang++ -std=c++20`, zero CUDA headers required)
//   - NVIDIA CUDA (`nvcc` sm_86/sm_89/sm_120a/sm_121a, 0 B PTX spills)
// =============================================================================
#pragma once
#ifndef STRATA_GLIMMER_HYPERLMHEAD_CUH
#define STRATA_GLIMMER_HYPERLMHEAD_CUH

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "../common/strata_env.h"

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "strata_glimmer_lmhead_0kl_turbo.cuh"
#define GLIMMER_HLM_HD __host__ __device__ __forceinline__
#else
#define GLIMMER_HLM_HD inline
#endif

namespace glimmer_hyperlmhead {

static constexpr int32_t  kMaxM                 = 64;
static constexpr int32_t  kCertTopK             = 64;
static constexpr float    kNegInfVal            = -3.402823466e+38f;
static constexpr float    kTierBDefaultMargin   = 0.50f;
static constexpr float    kTierBDefaultMinProb  = 0.15f;
static constexpr int32_t  kTierBMaxCompactedFb  = 2;

struct alignas(8) TopValIdx {
  float   val;
  int32_t idx;
};
static_assert(sizeof(TopValIdx) == 8 && alignof(TopValIdx) == 8, "TopValIdx must be 8B aligned");

struct alignas(16) ZeOnlinePartial {
  double   max_s;
  double   sum_e;
  double   best_score;
  int32_t  best_tok;
  uint32_t valid_cnt;
};
static_assert(sizeof(ZeOnlinePartial) == 32, "ZeOnlinePartial must be 32 bytes");

struct alignas(8) ZeLsePartial {
  double   max_s;
  double   sum_e;
  uint32_t valid_cnt;
  uint32_t flags;  // bit 0: has_valid
};
static_assert(sizeof(ZeLsePartial) == 24, "ZeLsePartial must be 24 bytes");

struct ZeCertRowResult {
  int32_t sampled_tok   = 0;
  float   sampled_logit = kNegInfVal;
  bool    certified     = false;
};

// =============================================================================
// 1. Exact IEEE-754 Ordinal Ordering, 64-Bit Philox-4x32-10 & Online LSE
// =============================================================================

GLIMMER_HLM_HD bool is_nan_f32(float x) noexcept {
#if defined(__CUDA_ARCH__)
  return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u;
#else
  return std::isnan(x);
#endif
}

GLIMMER_HLM_HD bool is_finite_f32(float x) noexcept {
#if defined(__CUDA_ARCH__)
  return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
#else
  return std::isfinite(x);
#endif
}

GLIMMER_HLM_HD bool is_finite_f64(double x) noexcept {
#if defined(__CUDA_ARCH__)
  return ((__double_as_longlong(x) >> 52) & 0x7FFLL) != 0x7FFLL;
#else
  return std::isfinite(x);
#endif
}

GLIMMER_HLM_HD uint32_t float_to_ord_u32(float x) noexcept {
  const float y = x + 0.0f;
#if defined(__CUDA_ARCH__)
  const uint32_t b = __float_as_uint(y);
#else
  uint32_t b = 0u;
  std::memcpy(&b, &y, sizeof(b));
#endif
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

GLIMMER_HLM_HD float ord_u32_to_float(uint32_t k) noexcept {
  const uint32_t b = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
#if defined(__CUDA_ARCH__)
  return __uint_as_float(b);
#else
  float y = 0.0f;
  std::memcpy(&y, &b, sizeof(y));
  return y;
#endif
}

GLIMMER_HLM_HD bool top_better(float va, int32_t ia, float vb, int32_t ib) noexcept {
  if (ib < 0) return (ia >= 0);
  if (ia < 0) return false;
  const bool na = is_nan_f32(va);
  const bool nb = is_nan_f32(vb);
  if (na || nb) return (!na && nb) || (na && nb && ia < ib);
  return (va > vb) || (va == vb && ia < ib);
}

GLIMMER_HLM_HD bool race_better_f64(
    int32_t idx_a, double score_a, int32_t idx_b, double score_b) noexcept {
  if (idx_a < 0) return false;
  if (idx_b < 0) return true;
  if (score_a != score_b) return score_a > score_b;
  return idx_a < idx_b;
}

// Canonical Glimmer SplitMix64 Stateless PRNG & Gumbel(0, 1) — BIT-IDENTICAL to
// `glimmer_cascade::{splitmix64, stateless_hash64, stateless_u01_f64, gumbel_noise_f64}`
// (`strata_glimmer_cascade_df2.cuh:102-128`, `strata_glimmer_hyperflash.cuh:877`,
// `okc_spec_tree_verifiers.cuh:130`) so Tier A `ZERO_MAT=1` preserves exact ZE
// draft-target coupling and seed parity with `ZERO_MAT=0`!
GLIMMER_HLM_HD uint64_t ze_splitmix64(uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

GLIMMER_HLM_HD uint64_t ze_stateless_hash64(
    uint64_t req_seed, int32_t abs_pos, int32_t tok_id) noexcept {
  const uint64_t h = ze_splitmix64(
      req_seed ^ (static_cast<uint64_t>(static_cast<uint32_t>(abs_pos)) * 0x9e3779b97f4a7c15ULL));
  return ze_splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(tok_id)) * 0xbf58476d1ce4e5b9ULL));
}

// Exact 52-bit uniform strictly in [2^-53, 1 - 2^-53] — exact in FP64, NEVER 1.0 (+inf)!
GLIMMER_HLM_HD double ze_stateless_u01_f64(
    uint64_t req_seed, int32_t abs_pos, int32_t tok_id) noexcept {
  const uint64_t m52 = ze_stateless_hash64(req_seed, abs_pos, tok_id) >> 12;
  return (static_cast<double>(m52) + 0.5) * 0x1.0p-52;
}

// Exact Gumbel(0, 1) noise: -log(-log(u)) in FP64 (max value = 53*ln(2) ~= 36.7368 < 38.0).
GLIMMER_HLM_HD double ze_gumbel_noise_f64(
    uint64_t req_seed, int32_t abs_pos, int32_t tok_id) noexcept {
  const double u = ze_stateless_u01_f64(req_seed, abs_pos, tok_id);
  return -::log(-::log(u));
}

GLIMMER_HLM_HD double ze_exp_race_score_f64(
    float z_v, double inv_t,
    uint64_t req_seed, int32_t abs_pos, int32_t tok_id) noexcept {
  return static_cast<double>(z_v) * inv_t + ze_gumbel_noise_f64(req_seed, abs_pos, tok_id);
}

// Softcap helper matching Glimmer `softcap * tanh(val / softcap)` (no-op when softcap <= 0).
GLIMMER_HLM_HD float apply_softcap_scalar_f32(float val, float softcap) noexcept {
  if (!(softcap > 0.0f) || !is_finite_f32(val)) return val;
#if defined(__CUDA_ARCH__)
  return softcap * tanhf(val / softcap);
#else
  return softcap * std::tanh(val / softcap);
#endif
}

// Host-testable DynCtx score-mode resolution (mirrors `strata_glimmer_dynctx.cuh` P0-5 fix).
struct TierBDynCtxScaleDecision {
  bool  score_scale;
  float sc_cap;
  bool  apply_out_cap;
};

GLIMMER_HLM_HD TierBDynCtxScaleDecision resolve_tierb_dynctx_scale(
    bool  apply_softcap,
    bool  inputs_are_softcapped,
    bool  apply_logit_scale,
    float softcap) noexcept {
  TierBDynCtxScaleDecision d{};
  d.score_scale   = apply_softcap || inputs_are_softcapped || apply_logit_scale;
  d.sc_cap        = inputs_are_softcapped ? softcap : 0.0f;
  d.apply_out_cap = apply_softcap && !inputs_are_softcapped;
  return d;
}

GLIMMER_HLM_HD void lse_add_f64(double& max_s, double& sum_e, double scaled_val) noexcept {
  if (!is_finite_f64(scaled_val)) return;
  if (sum_e <= 0.0 || !is_finite_f64(max_s)) {
    max_s = scaled_val;
    sum_e = 1.0;
    return;
  }
  if (scaled_val > max_s) {
    const double diff = max_s - scaled_val;
    sum_e = (diff > -700.0 ? sum_e * ::exp(diff) : 0.0) + 1.0;
    max_s = scaled_val;
  } else {
    const double diff = scaled_val - max_s;
    if (diff > -700.0) sum_e += ::exp(diff);
  }
}

GLIMMER_HLM_HD void lse_combine_f64(double& max_a, double& sum_a, double max_b, double sum_b) noexcept {
  if (sum_b <= 0.0 || !is_finite_f64(max_b)) return;
  if (sum_a <= 0.0 || !is_finite_f64(max_a)) {
    max_a = max_b;
    sum_a = sum_b;
    return;
  }
  const double m_new = (max_a >= max_b) ? max_a : max_b;
  sum_a = sum_a * ::exp(max_a - m_new) + sum_b * ::exp(max_b - m_new);
  max_a = m_new;
}

GLIMMER_HLM_HD uint32_t min_p_threshold_key(
    uint32_t max_k, double row_max, double inv_t, float min_p) noexcept {
  if (!(min_p > 0.0f)) return 0u;
  if (min_p >= 1.0f) return max_k;
  const double z_mp = row_max + ::log(static_cast<double>(min_p)) / inv_t;
  uint32_t mk = float_to_ord_u32(static_cast<float>(z_mp));
  if (mk < max_k) {
    const float z_cand = ord_u32_to_float(mk);
    if (::exp((static_cast<double>(z_cand) - row_max) * inv_t) < static_cast<double>(min_p)) {
      ++mk;
    }
  }
  return (mk > max_k) ? max_k : mk;
}

// =============================================================================
// 2. Tier A (0.000000 KL): Certified Top-64 Filtered Philox Exp-Race &
//    Exact Materialized Reference (Bit-Exact Equivalence Contract)
// =============================================================================

// Exact Top-64 filter certification + Philox Exp-Race draw on a merged descending
// Top-64 list `top[0..cnt_top-1]` plus global online LSE `(g_max_s, g_sum_e)`.
// Sets `out.certified = true` ONLY when the active `top_k -> min_p -> top_p`
// threshold is provably strictly above `floor_k = ord(top[63])` (or the entire
// valid support fits within `<= 64`). Otherwise returns `certified = false` so
// ONLY that single accepted-path row invokes exact full-row fallback!
GLIMMER_HLM_HD ZeCertRowResult certify_top64_and_draw(
    const TopValIdx* top,
    int32_t          cnt_top,
    uint32_t         valid_cnt,
    double           g_max_s,
    double           g_sum_e,
    float            temperature,
    int32_t          top_k,
    float            top_p,
    float            min_p,
    uint64_t         req_seed,
    uint32_t         abs_pos) noexcept {
  ZeCertRowResult res{};
  if (top == nullptr || cnt_top <= 0 || valid_cnt == 0u) {
    res.certified = true;
    return res;
  }

  if (!(temperature > 0.0f)) {
    res.sampled_tok   = top[0].idx;
    res.sampled_logit = top[0].val;
    res.certified     = true;
    return res;
  }

  const double   inv_t    = 1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f);
  const bool     complete = (valid_cnt <= static_cast<uint32_t>(kCertTopK)) &&
                            (cnt_top == static_cast<int32_t>(valid_cnt));
  const uint32_t max_k    = float_to_ord_u32(top[0].val);
  const uint32_t floor_k  = complete ? 0u : float_to_ord_u32(top[cnt_top - 1].val);
  const double   row_max  = static_cast<double>(ord_u32_to_float(max_k));

  const bool     has_topk = (top_k > 0 && static_cast<uint32_t>(top_k) < valid_cnt);
  const uint32_t mp_k     = (min_p > 0.0f) ? min_p_threshold_key(max_k, row_max, inv_t, min_p) : 0u;

  uint32_t tau_k = 0u;
  bool pre_topp_subset_exact = complete;
  bool pre_topp_tau_valid    = true;

  if (has_topk) {
    if (top_k < cnt_top) {
      const uint32_t tk_k = float_to_ord_u32(top[top_k - 1].val);
      if (complete || tk_k > floor_k) {
        tau_k = tk_k;
        pre_topp_subset_exact = true;
      } else {
        pre_topp_tau_valid = false;
      }
    } else {
      pre_topp_tau_valid = false;
    }
  }

  if (min_p > 0.0f) {
    if (!pre_topp_tau_valid) {
      if (!complete && mp_k > floor_k) {
        tau_k = mp_k;
        pre_topp_tau_valid    = true;
        pre_topp_subset_exact = true;
      }
    } else {
      if (mp_k > tau_k) tau_k = mp_k;
      if (complete || tau_k > floor_k) pre_topp_subset_exact = true;
    }
  }

  bool     certified = false;
  uint32_t tau_final = tau_k;

  if (pre_topp_tau_valid) {
    if (top_p > 0.0f && top_p < 1.0f && tau_k < max_k) {
      double z_surv = 0.0;
      bool   z_from_global_lse = false;
      if (pre_topp_subset_exact) {
        for (int32_t i = 0; i < cnt_top; ++i) {
          if (float_to_ord_u32(top[i].val) < tau_k) break;
          const double d = (static_cast<double>(top[i].val) - row_max) * inv_t;
          if (d > -700.0) z_surv += ::exp(d);
        }
      } else if (tau_k == 0u) {
        if (is_finite_f64(g_max_s) && g_sum_e >= 1.0) {
          // Re-base global online LSE to `row_max * inv_t` for exact partition sum Z_surv.
          z_surv = g_sum_e * ::exp(g_max_s - row_max * inv_t);
          z_from_global_lse = true;
        }
      }

      if (z_surv > 0.0 && is_finite_f64(z_surv) && (pre_topp_subset_exact || z_from_global_lse)) {
        const double tgt = static_cast<double>(top_p) * z_surv;
        const double eps = z_from_global_lse ? (1.0e-7 * z_surv) : 0.0;
        double cum = 0.0;
        int32_t i  = 0;
        while (i < cnt_top) {
          const uint32_t g_k = float_to_ord_u32(top[i].val);
          if (g_k < tau_k) break;
          const double prev_cum = cum;
          double g_mass = 0.0;
          while (i < cnt_top && float_to_ord_u32(top[i].val) == g_k) {
            const double d = (static_cast<double>(top[i].val) - row_max) * inv_t;
            if (d > -700.0) g_mass += ::exp(d);
            ++i;
          }
          cum += g_mass;
          if (cum >= tgt) {
            const bool key_safe    = complete || (g_k > floor_k);
            const bool margin_safe = (!z_from_global_lse) ||
                                     ((prev_cum == 0.0 || prev_cum < tgt - eps) && cum > tgt + eps);
            if (key_safe && margin_safe) {
              tau_final = g_k;
              certified = true;
            }
            break;
          }
        }
        if (!certified && complete) {
          for (int32_t j = cnt_top - 1; j >= 0; --j) {
            const uint32_t kj = float_to_ord_u32(top[j].val);
            if (kj >= tau_k) {
              tau_final = kj;
              certified = true;
              break;
            }
          }
        }
      }
    } else {
      certified = pre_topp_subset_exact;
      tau_final = tau_k;
    }
  }

  if (!certified) {
    res.certified = false;
    return res;
  }

  double  best_sc = -DBL_MAX;
  int32_t best_id = -1;
  float   best_lg = kNegInfVal;
  for (int32_t i = 0; i < cnt_top; ++i) {
    const float   lg = top[i].val;
    const int32_t v  = top[i].idx;
    if (float_to_ord_u32(lg) < tau_final) break;
    const double sc = ze_exp_race_score_f64(lg, inv_t, req_seed, static_cast<int32_t>(abs_pos), v);
    if (race_better_f64(v, sc, best_id, best_sc)) {
      best_sc = sc;
      best_id = v;
      best_lg = lg;
    }
  }
  res.sampled_tok   = (best_id >= 0) ? best_id : 0;
  res.sampled_logit = best_lg;
  res.certified     = true;
  return res;
}

// Host exact materialized single-row reference draw (identical order & tie-breaking).
inline int32_t materialized_row_ze_draw_cpu(
    const float* row_logits,
    int32_t      V,
    float        temperature,
    int32_t      top_k,
    float        top_p,
    float        min_p,
    uint64_t     req_seed,
    uint32_t     abs_pos) {
  if (row_logits == nullptr || V <= 0) return 0;
  if (!(temperature > 0.0f)) {
    float   bv = kNegInfVal;
    int32_t bi = -1;
    for (int32_t v = 0; v < V; ++v) {
      if (is_finite_f32(row_logits[v]) && top_better(row_logits[v], v, bv, bi)) {
        bv = row_logits[v];
        bi = v;
      }
    }
    return (bi >= 0) ? bi : 0;
  }
  const double inv_t = 1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f);
  const bool filtered = (top_k > 0 && top_k < V) || (top_p > 0.0f && top_p < 1.0f) || (min_p > 0.0f);
  uint32_t tau_k = 0u;
  if (filtered) {
    std::vector<TopValIdx> ord;
    ord.reserve(static_cast<size_t>(V));
    for (int32_t v = 0; v < V; ++v) {
      if (is_finite_f32(row_logits[v])) ord.push_back(TopValIdx{row_logits[v], v});
    }
    if (ord.empty()) return 0;
    std::sort(ord.begin(), ord.end(), [](const TopValIdx& a, const TopValIdx& b) {
      return top_better(a.val, a.idx, b.val, b.idx);
    });
    const uint32_t max_k   = float_to_ord_u32(ord[0].val);
    const double   row_max = static_cast<double>(ord_u32_to_float(max_k));
    if (top_k > 0 && static_cast<size_t>(top_k) < ord.size()) {
      tau_k = float_to_ord_u32(ord[static_cast<size_t>(top_k - 1)].val);
    }
    if (min_p > 0.0f) {
      const uint32_t mp_k = min_p_threshold_key(max_k, row_max, inv_t, min_p);
      if (mp_k > tau_k) tau_k = mp_k;
    }
    if (top_p > 0.0f && top_p < 1.0f && tau_k < max_k) {
      double z_surv = 0.0;
      for (const auto& e : ord) {
        if (float_to_ord_u32(e.val) < tau_k) break;
        const double d = (static_cast<double>(e.val) - row_max) * inv_t;
        if (d > -700.0) z_surv += ::exp(d);
      }
      const double tgt = static_cast<double>(top_p) * z_surv;
      double cum = 0.0;
      size_t i   = 0u;
      while (i < ord.size()) {
        const uint32_t g_k = float_to_ord_u32(ord[i].val);
        if (g_k < tau_k) break;
        double g_mass = 0.0;
        while (i < ord.size() && float_to_ord_u32(ord[i].val) == g_k) {
          const double d = (static_cast<double>(ord[i].val) - row_max) * inv_t;
          if (d > -700.0) g_mass += ::exp(d);
          ++i;
        }
        cum += g_mass;
        if (cum >= tgt) {
          tau_k = g_k;
          break;
        }
      }
    }
  }

  double  best_sc = -DBL_MAX;
  int32_t best_id = -1;
  for (int32_t v = 0; v < V; ++v) {
    const float lg = row_logits[v];
    if (!is_finite_f32(lg)) continue;
    if (filtered && float_to_ord_u32(lg) < tau_k) continue;
    const double sc = ze_exp_race_score_f64(lg, inv_t, req_seed, static_cast<int32_t>(abs_pos), v);
    if (race_better_f64(v, sc, best_id, best_sc)) {
      best_sc = sc;
      best_id = v;
    }
  }
  return (best_id >= 0) ? best_id : 0;
}

// Host zero-materialization Tree-64 online ZE simulator (streams tiles in chunks
// with ZERO `[M, V]` logit storage + exact single-row fallback ONLY on uncertified
// accepted-path nodes!).
struct Tree64OnlineZeResult {
  int32_t n_accepted             = 0;
  int32_t bonus_tok              = 0;
  int32_t out_toks[kMaxM]{};
  int32_t accepted_indices[kMaxM]{};
  int32_t fallback_rows_executed = 0;
  int32_t offpath_uncertified    = 0;
};

template <typename ComputeLogitFn>
inline Tree64OnlineZeResult run_tree64_online_ze_cpu(
    int32_t          M,
    int32_t          V,
    const int32_t*   tree_tokens,
    const int32_t*   tree_parent,
    const int32_t*   tree_depth,
    float            temperature,
    int32_t          top_k,
    float            top_p,
    float            min_p,
    uint64_t         req_seed,
    int32_t          pos0,
    ComputeLogitFn&& compute_logit_fn,
    int32_t          tile_v = 256) {
  Tree64OnlineZeResult out{};
  for (int32_t i = 0; i < kMaxM; ++i) out.accepted_indices[i] = -1;
  if (M <= 0 || M > kMaxM || V <= 0) return out;

  const bool filtered = (temperature > 0.0f) &&
                        ((top_k > 0 && top_k < V) || (top_p > 0.0f && top_p < 1.0f) || (min_p > 0.0f));
  const double inv_t = (temperature > 0.0f)
      ? (1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f))
      : 1.0;

  int32_t row_tok[kMaxM]{};
  bool    row_cert[kMaxM]{};

  if (!filtered) {
    // Unfiltered single-pass tiled online reduction: 0 B [M, V] materialization!
    ZeOnlinePartial acc[kMaxM];
    for (int32_t m = 0; m < M; ++m) {
      acc[m] = {-DBL_MAX, 0.0, -DBL_MAX, -1, 0u};
    }
    for (int32_t v0 = 0; v0 < V; v0 += tile_v) {
      const int32_t v1 = std::min<int32_t>(V, v0 + tile_v);
      for (int32_t m = 0; m < M; ++m) {
        const uint32_t abs_pos = static_cast<uint32_t>(pos0 + tree_depth[m]);
        for (int32_t v = v0; v < v1; ++v) {
          const float lg = compute_logit_fn(m, v);
          if (!is_finite_f32(lg)) continue;
          acc[m].valid_cnt += 1u;
          const double sc = (temperature > 0.0f)
              ? ze_exp_race_score_f64(lg, inv_t, req_seed, static_cast<int32_t>(abs_pos), v)
              : static_cast<double>(lg);
          lse_add_f64(acc[m].max_s, acc[m].sum_e, static_cast<double>(lg) * inv_t);
          if (race_better_f64(v, sc, acc[m].best_tok, acc[m].best_score)) {
            acc[m].best_score = sc;
            acc[m].best_tok   = v;
          }
        }
      }
    }
    for (int32_t m = 0; m < M; ++m) {
      row_tok[m]  = (acc[m].best_tok >= 0) ? acc[m].best_tok : 0;
      row_cert[m] = true;
    }
  } else {
    // Filtered single-pass tiled online Top-64 + LSE reduction: 0 B [M, V] materialization!
    TopValIdx top64[kMaxM][kCertTopK];
    int32_t   top_cnt[kMaxM]{};
    ZeLsePartial lse[kMaxM];
    for (int32_t m = 0; m < M; ++m) {
      lse[m] = {-DBL_MAX, 0.0, 0u, 0u};
      for (int32_t k = 0; k < kCertTopK; ++k) top64[m][k] = {kNegInfVal, -1};
    }
    for (int32_t v0 = 0; v0 < V; v0 += tile_v) {
      const int32_t v1 = std::min<int32_t>(V, v0 + tile_v);
      for (int32_t m = 0; m < M; ++m) {
        for (int32_t v = v0; v < v1; ++v) {
          const float lg = compute_logit_fn(m, v);
          if (!is_finite_f32(lg)) continue;
          lse[m].valid_cnt += 1u;
          lse[m].flags |= 1u;
          lse_add_f64(lse[m].max_s, lse[m].sum_e, static_cast<double>(lg) * inv_t);
          // Insert into sorted Top-64 buffer if better than tail
          int32_t& cnt = top_cnt[m];
          if (cnt < kCertTopK || top_better(lg, v, top64[m][kCertTopK - 1].val, top64[m][kCertTopK - 1].idx)) {
            int32_t ins = (cnt < kCertTopK) ? cnt++ : (kCertTopK - 1);
            top64[m][ins] = {lg, v};
            while (ins > 0 && top_better(top64[m][ins].val, top64[m][ins].idx,
                                         top64[m][ins - 1].val, top64[m][ins - 1].idx)) {
              std::swap(top64[m][ins], top64[m][ins - 1]);
              --ins;
            }
          }
        }
      }
    }
    for (int32_t m = 0; m < M; ++m) {
      const uint32_t abs_pos = static_cast<uint32_t>(pos0 + tree_depth[m]);
      const ZeCertRowResult cr = certify_top64_and_draw(
          top64[m], top_cnt[m], lse[m].valid_cnt, lse[m].max_s, lse[m].sum_e,
          temperature, top_k, top_p, min_p, req_seed, abs_pos);
      row_tok[m]  = cr.sampled_tok;
      row_cert[m] = cr.certified;
    }
  }

  // Walk Tree-64 from root 0, invoking single-row exact fallback ONLY if an accepted-path
  // row is uncertified (off-path uncertified nodes are NEVER materialized!).
  bool visited[kMaxM]{};
  int32_t cur = 0;
  visited[0] = true;
  out.accepted_indices[0] = 0;
  int32_t acc_cnt = 0;
  std::vector<float> single_row_buf;

  for (int32_t step = 0; step < M; ++step) {
    if (!row_cert[cur]) {
      single_row_buf.resize(static_cast<size_t>(V));
      for (int32_t v = 0; v < V; ++v) single_row_buf[static_cast<size_t>(v)] = compute_logit_fn(cur, v);
      const uint32_t abs_pos = static_cast<uint32_t>(pos0 + tree_depth[cur]);
      row_tok[cur] = materialized_row_ze_draw_cpu(
          single_row_buf.data(), V, temperature, top_k, top_p, min_p, req_seed, abs_pos);
      row_cert[cur] = true;
      out.fallback_rows_executed += 1;
    }
    const int32_t want = row_tok[cur];
    int32_t next_node = -1;
    for (int32_t c = cur + 1; c < M; ++c) {
      if (!visited[c] && tree_parent[c] == cur && tree_tokens[c] == want) {
        next_node = c;
        break;
      }
    }
    if (next_node < 0) {
      out.out_toks[acc_cnt] = want;
      out.bonus_tok         = want;
      break;
    }
    out.out_toks[acc_cnt]             = want;
    visited[next_node]                = true;
    out.accepted_indices[acc_cnt + 1] = next_node;
    acc_cnt += 1;
    cur = next_node;
    if (step == M - 1) {
      if (!row_cert[cur]) {
        single_row_buf.resize(static_cast<size_t>(V));
        for (int32_t v = 0; v < V; ++v) single_row_buf[static_cast<size_t>(v)] = compute_logit_fn(cur, v);
        const uint32_t abs_pos = static_cast<uint32_t>(pos0 + tree_depth[cur]);
        row_tok[cur] = materialized_row_ze_draw_cpu(
            single_row_buf.data(), V, temperature, top_k, top_p, min_p, req_seed, abs_pos);
        row_cert[cur] = true;
        out.fallback_rows_executed += 1;
      }
      out.out_toks[acc_cnt] = row_tok[cur];
      out.bonus_tok         = row_tok[cur];
    }
  }
  out.n_accepted = acc_cnt;
  for (int32_t m = 0; m < M; ++m) {
    if (!visited[m] && !row_cert[m]) out.offpath_uncertified += 1;
  }
  return out;
}

// =============================================================================
// 3. Tier B (:8086 Fast Mode): Ancestral Tree-Walk `32K + 1K DynCtx` Guard
//    Fixes `opts.prefix_only = false` off-path leaf poisoning!
// =============================================================================

struct TierBTreeGuardConfig {
  float   margin_thresh       = kTierBDefaultMargin;   // 0.50f
  float   min_p1_active       = kTierBDefaultMinProb;  // 0.15f
  float   softcap             = 0.0f;                  // >0: apply softcap when writing d_out_maxval
  int32_t max_compacted_fb    = kTierBMaxCompactedFb;  // 2
  bool    max2_is_margin      = false;                 // true when short_max2 holds precomputed (m1 - m2)
  bool    argmax_cert_enabled = false;                 // STRATA_HYPERLMHEAD_ARGMAX_CERT (default 0 = OFF, :8086 only)
  float   argmax_pert_radius  = 0.0f;                  // STRATA_HYPERLMHEAD_PERT_RADIUS (clamped [0, 10], default 0.0)

  static inline TierBTreeGuardConfig defaults() noexcept {
    return TierBTreeGuardConfig{};
  }

  static inline TierBTreeGuardConfig from_env(bool allow_lossy_8086 = true) noexcept {
    TierBTreeGuardConfig c = defaults();
    if (allow_lossy_8086) {
      c.argmax_cert_enabled = strata_env_bool("STRATA_HYPERLMHEAD_ARGMAX_CERT", false);
      c.argmax_pert_radius  = strata_env_float("STRATA_HYPERLMHEAD_PERT_RADIUS", 0.0f, 0.0f, 10.0f);
    }
    return c;
  }
};

// Band 6 Exact Greedy Argmax Margin Certificate Result (0 B device spill, pure registers).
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
GLIMMER_HLM_HD ArgmaxCertResult certify_shortlist_argmax_exact(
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
  if (!is_finite_f32(z_k) || !is_finite_f32(pert_radius) || pert_radius < 0.0f || n_competitors < 0) {
    return res;
  }
  if (n_competitors > 0 && comp_logits == nullptr) {
    return res;
  }
  if (skip_winner_idx >= 0 && skip_winner_idx < n_competitors &&
      !is_finite_f32(comp_logits[skip_winner_idx])) {
    return res;
  }

  const double r_d  = static_cast<double>(pert_radius);
  const double zk_d = static_cast<double>(z_k);
  double worst      = -1.0e300;
  int32_t compared  = 0;

  for (int32_t j = 0; j < n_competitors; ++j) {
    if (j == skip_winner_idx) continue;
    const float z_j = comp_logits[j];
    if (!is_finite_f32(z_j)) return res;

    double wdiff = 0.0;
    if (w_diff_norms != nullptr) {
      const float wn = w_diff_norms[j];
      if (!is_finite_f32(wn) || wn < 0.0f) return res;
      wdiff = static_cast<double>(wn);
    } else if (pert_radius > 0.0f) {
      if (!is_finite_f32(fallback_w_diff_norm) || fallback_w_diff_norm < 0.0f) {
        return res;  // Fail closed: positive radius requires finite non-negative ||w_j - w_k||_2
      }
      wdiff = static_cast<double>(fallback_w_diff_norm);
    }

    const double m_j = (static_cast<double>(z_j) - zk_d) + r_d * wdiff;
    if (!is_finite_f64(m_j)) return res;
    if (compared == 0 || m_j > worst) worst = m_j;
    ++compared;
  }

  double m_comp = -1.0e300;
  if (has_comp_bound) {
    if (!is_finite_f32(z_comp_upper) ||
        !is_finite_f32(max_comp_w_norm) || max_comp_w_norm < 0.0f ||
        !is_finite_f32(w_k_norm) || w_k_norm < 0.0f) {
      return res;
    }
    const double lhs = static_cast<double>(z_comp_upper) + r_d * static_cast<double>(max_comp_w_norm);
    const double rhs = zk_d - r_d * static_cast<double>(w_k_norm);
    m_comp = lhs - rhs;
    if (!is_finite_f64(lhs) || !is_finite_f64(rhs) || !is_finite_f64(m_comp)) return res;
    res.comp_margin    = static_cast<float>(m_comp);
    res.has_comp_bound = true;
    if (compared == 0 || m_comp > worst) worst = m_comp;
  } else {
    res.comp_margin = -1.0e30f;
  }

  if (compared == 0 && !has_comp_bound) {
    return res;  // Fail closed: no competitors and no complement bound to certify
  }
  if (!is_finite_f64(worst)) return res;

  const float worst_f32 = static_cast<float>(worst);
  if (!is_finite_f32(worst_f32)) return res;
  res.cert_margin = worst_f32;
  res.certified   = (worst < 0.0) && (worst_f32 < 0.0f) &&
                    (!has_comp_bound || (m_comp < 0.0 && res.comp_margin < 0.0f));
  return res;
}

// Exact Band 6 Greedy Argmax Margin Certificate (directional support-function form):
//   Certifies max_{j != k} (sigma_O(w_j - w_k) + beta_j - beta_k) < 0
//   and (when has_comp_bound) z_comp_upper + pert_radius * max_comp_w_norm < z_k - pert_radius * w_k_norm.
GLIMMER_HLM_HD ArgmaxCertResult certify_shortlist_argmax_exact_support(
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
    if (!is_finite_f32(sj) || !is_finite_f32(bj)) return res;
    const double m_j = static_cast<double>(sj) + static_cast<double>(bj);
    if (!is_finite_f64(m_j)) return res;
    if (compared == 0 || m_j > worst) worst = m_j;
    ++compared;
  }

  double m_comp = -1.0e300;
  if (has_comp_bound) {
    if (!is_finite_f32(z_k) || !is_finite_f32(z_comp_upper) ||
        !is_finite_f32(pert_radius) || pert_radius < 0.0f ||
        !is_finite_f32(max_comp_w_norm) || max_comp_w_norm < 0.0f ||
        !is_finite_f32(w_k_norm) || w_k_norm < 0.0f) {
      return res;
    }
    const double r_d = static_cast<double>(pert_radius);
    const double lhs = static_cast<double>(z_comp_upper) + r_d * static_cast<double>(max_comp_w_norm);
    const double rhs = static_cast<double>(z_k) - r_d * static_cast<double>(w_k_norm);
    m_comp = lhs - rhs;
    if (!is_finite_f64(lhs) || !is_finite_f64(rhs) || !is_finite_f64(m_comp)) return res;
    res.comp_margin    = static_cast<float>(m_comp);
    res.has_comp_bound = true;
    if (compared == 0 || m_comp > worst) worst = m_comp;
  } else {
    res.comp_margin = -1.0e30f;
  }

  if (compared == 0 && !has_comp_bound) return res;
  if (!is_finite_f64(worst)) return res;

  const float worst_f32 = static_cast<float>(worst);
  if (!is_finite_f32(worst_f32)) return res;
  res.cert_margin = worst_f32;
  res.certified   = (worst < 0.0) && (worst_f32 < 0.0f) &&
                    (!has_comp_bound || (m_comp < 0.0 && res.comp_margin < 0.0f));
  return res;
}

// Register-only summary POD (ZERO local arrays -> 0 B `.local` stack spill on GPU!)
struct TierBTreeGuardSummary {
  int32_t  path_len           = 0;
  int32_t  fb_count           = 0;
  int32_t  need_full_fallback = 0;
  uint64_t visited_mask       = 0ULL;
  uint64_t certified_mask     = 0ULL;
};

struct TierBTreeGuardResult {
  int32_t  path_len           = 0;
  int32_t  path_rows[kMaxM]{};
  int32_t  fb_count           = 0;
  int32_t  fb_rows[kMaxM]{};
  bool     need_full_fallback = false;
  uint64_t certified_mask     = 0ULL;
};

GLIMMER_HLM_HD bool tierb_row_is_uncertain(
    int32_t        row,
    const int32_t* short_argmax,
    const float*   short_max1,
    const float*   short_max2,
    const float*   short_lse_opt,
    uint64_t       child_oov_mask,
    const TierBTreeGuardConfig& cfg,
    const float*   row_argmax_cert_margin_opt = nullptr) noexcept {
  const int32_t wid      = short_argmax[row];
  const float   m1       = short_max1[row];
  const float   m2       = (short_max2 != nullptr) ? short_max2[row] : kNegInfVal;
  const bool    valid_m1 = (wid >= 0) && is_finite_f32(m1);
  const bool    valid_m2 = is_finite_f32(m2) && (m2 > -1.0e20f);
  const float   margin   = (valid_m1 && valid_m2) ? (cfg.max2_is_margin ? m2 : (m1 - m2)) : 0.0f;

  // OOV child and invalid/non-finite top-1 ALWAYS fail closed!
  if (((child_oov_mask >> row) & 1ULL) != 0ULL) {
    return true;
  }
  if (!valid_m1) {
    return true;
  }

  // Band 6 Exact Greedy Argmax Margin Certificate (strictly opt-in; default OFF = 0-bit diff):
  // When enabled, the Band 6 certificate is authoritative (FAIL-CLOSED):
  //   - NEVER falls through to the unperturbed margin/p1 heuristic when the cert fails or is absent!
  //   - Returns false (certain) ONLY when all row inputs are finite, row_argmax_cert_margin_opt != nullptr,
  //     and cert_margin is finite and strictly < 0.0f (OOV & valid_m1 already cleared above).
  if (cfg.argmax_cert_enabled) {
    const bool m2_fin  = (short_max2 == nullptr) || is_finite_f32(m2);
    const bool lse_fin = (short_lse_opt == nullptr) || is_finite_f32(short_lse_opt[row]);
    if (!m2_fin || !lse_fin || !is_finite_f32(cfg.argmax_pert_radius) ||
        cfg.argmax_pert_radius < 0.0f || row_argmax_cert_margin_opt == nullptr) {
      return true;  // Fail closed on missing cert buffer or any non-finite input!
    }
    const float cm = row_argmax_cert_margin_opt[row];
    return !(is_finite_f32(cm) && (cm < 0.0f));
  }

  bool uncertain = false;
  if (cfg.margin_thresh > 0.0f && (!valid_m2 || !(margin >= cfg.margin_thresh))) {
    uncertain = true;
  }
  if (short_lse_opt != nullptr && cfg.min_p1_active > 0.0f) {
    const float lse = short_lse_opt[row];
    if (!is_finite_f32(lse) || !(::exp(static_cast<double>(m1) - static_cast<double>(lse)) >=
                                 static_cast<double>(cfg.min_p1_active))) {
      uncertain = true;
    }
  }
  return uncertain;
}

// Zero-stack-array host/device ancestral Tree-64 walk guard (`0 B` `.local` spill on GPU!).
// Writes uncertain row indices into caller-provided `out_fb_rows` (e.g. `__shared__` on GPU)
// and tracks `certified_mask` (bit `m == 1` iff row `m` was certified OR queued for rescore).
GLIMMER_HLM_HD TierBTreeGuardSummary tierb_ancestral_tree_walk_guard_inplace(
    int32_t        M,
    const int32_t* tree_tokens,         // [M]
    const int32_t* tree_parent,         // [M] (nullptr => linear chain parent[m]=m-1)
    const int32_t* short_argmax,        // [M] merged 32K + 1K DynCtx argmax
    const float*   short_max1,          // [M]
    const float*   short_max2,          // [M]
    const float*   short_lse_opt,       // optional [M] active-set logsumexp
    uint64_t       child_oov_mask,      // bit m = 1 iff any child of row m is OOV from V_active
    const TierBTreeGuardConfig& cfg,
    int32_t*       out_fb_rows,         // optional [kMaxM]
    int32_t*       out_path_rows_opt,
    const float*   row_argmax_cert_margin_opt = nullptr) noexcept {
  TierBTreeGuardSummary sum{};
  if (M <= 0 || M > kMaxM || tree_tokens == nullptr || short_argmax == nullptr ||
      short_max1 == nullptr) {
    sum.need_full_fallback = 1;
    return sum;
  }

  uint64_t visited = 0ULL;
  int32_t  cur     = 0;
  for (int32_t step = 0; step < M; ++step) {
    if (cur < 0 || cur >= M || ((visited >> cur) & 1ULL) != 0ULL) break;
    visited |= (1ULL << cur);
    if (out_path_rows_opt != nullptr) out_path_rows_opt[sum.path_len] = cur;
    sum.path_len += 1;

    const bool uncertain = tierb_row_is_uncertain(
        cur, short_argmax, short_max1, short_max2, short_lse_opt, child_oov_mask, cfg,
        row_argmax_cert_margin_opt);
    if (uncertain) {
      if (out_fb_rows != nullptr && sum.fb_count < kMaxM) {
        out_fb_rows[sum.fb_count] = cur;
      }
      sum.fb_count += 1;
      if (sum.fb_count > cfg.max_compacted_fb) {
        sum.need_full_fallback = 1;
      }
    }
    // Every visited node is either already certified OR included in compacted rescore (when !need_full_fallback).
    sum.certified_mask |= (1ULL << cur);

    const int32_t wid = short_argmax[cur];
    int32_t next_node = -1;
    if (tree_parent == nullptr) {
      if (cur + 1 < M && tree_tokens[cur + 1] == wid) {
        next_node = cur + 1;
      }
    } else {
      for (int32_t c = cur + 1; c < M; ++c) {
        if (((visited >> c) & 1ULL) == 0ULL && tree_parent[c] == cur && tree_tokens[c] == wid) {
          next_node = c;
          break;
        }
      }
    }
    if (next_node < 0) break;  // Bonus node reached (`path_len == n_acc + 1`)!
    cur = next_node;
  }
  sum.visited_mask = visited;
  return sum;
}

// Post-rescore ancestral walk check (P1-3): walks from root `0` using the UPDATED
// `post_argmax` after compacted `M_fb <= 2` rescore. If any newly-accepted child `cur`
// was NOT in `pre_certified_mask` AND fails the margin/LSE/OOV guard, returns true so
// the caller escalates cleanly to exact full-vocab fallback! (0 stack arrays!)
GLIMMER_HLM_HD bool tierb_post_rescore_needs_full_fallback(
    int32_t        M,
    const int32_t* tree_tokens,
    const int32_t* tree_parent,
    const int32_t* post_argmax,         // [M] updated argmax after compacted fallback scatter
    const float*   short_max1,
    const float*   short_max2,
    const float*   short_lse_opt,
    uint64_t       child_oov_mask,
    uint64_t       pre_certified_mask,
    const TierBTreeGuardConfig& cfg,
    const float*   row_argmax_cert_margin_opt = nullptr) noexcept {
  if (M <= 0 || M > kMaxM || tree_tokens == nullptr || post_argmax == nullptr ||
      short_max1 == nullptr) {
    return true;
  }
  uint64_t visited = 0ULL;
  int32_t  cur     = 0;
  for (int32_t step = 0; step < M; ++step) {
    if (cur < 0 || cur >= M || ((visited >> cur) & 1ULL) != 0ULL) break;
    visited |= (1ULL << cur);
    if (((pre_certified_mask >> cur) & 1ULL) == 0ULL) {
      if (tierb_row_is_uncertain(
              cur, post_argmax, short_max1, short_max2, short_lse_opt, child_oov_mask, cfg,
              row_argmax_cert_margin_opt)) {
        return true;
      }
    }
    const int32_t wid = post_argmax[cur];
    int32_t next_node = -1;
    if (tree_parent == nullptr) {
      if (cur + 1 < M && tree_tokens[cur + 1] == wid) {
        next_node = cur + 1;
      }
    } else {
      for (int32_t c = cur + 1; c < M; ++c) {
        if (((visited >> c) & 1ULL) == 0ULL && tree_parent[c] == cur && tree_tokens[c] == wid) {
          next_node = c;
          break;
        }
      }
    }
    if (next_node < 0) break;
    cur = next_node;
  }
  return false;
}

// Host convenience wrapper around `tierb_ancestral_tree_walk_guard_inplace`
inline TierBTreeGuardResult tierb_ancestral_tree_walk_guard(
    int32_t        M,
    const int32_t* tree_tokens,         // [M]
    const int32_t* tree_parent,         // [M] (nullptr => linear chain parent[m]=m-1)
    const int32_t* short_argmax,        // [M] merged 32K + 1K DynCtx argmax
    const float*   short_max1,          // [M]
    const float*   short_max2,          // [M]
    const float*   short_lse_opt,       // optional [M] active-set logsumexp
    const uint8_t* child_oov_row_opt,   // optional [M]: 1 if any child of row m is OOV from V_active
    const TierBTreeGuardConfig& cfg,
    const float*   row_argmax_cert_margin_opt = nullptr) noexcept {
  TierBTreeGuardResult res{};
  uint64_t oov_mask = 0ULL;
  if (child_oov_row_opt != nullptr && M > 0 && M <= kMaxM) {
    for (int32_t m = 0; m < M; ++m) {
      if (child_oov_row_opt[m] != 0u) oov_mask |= (1ULL << m);
    }
  }
  const TierBTreeGuardSummary sum = tierb_ancestral_tree_walk_guard_inplace(
      M, tree_tokens, tree_parent, short_argmax, short_max1, short_max2,
      short_lse_opt, oov_mask, cfg, res.fb_rows, res.path_rows, row_argmax_cert_margin_opt);
  res.path_len           = sum.path_len;
  res.fb_count           = sum.fb_count;
  res.need_full_fallback = (sum.need_full_fallback != 0);
  res.certified_mask     = sum.certified_mask;
  return res;
}

#if defined(__CUDACC__)

// =============================================================================
// 4. CUDA Production Kernels (0 B Register Spills, Graph Conditional-IF Safe!)
// =============================================================================

namespace cuda_detail {

using glimmer_lmhead_0kl::WeightLayout;
using glimmer_lmhead_0kl::LmWeightView;
using glimmer_lmhead_0kl::kGlimmerHidden;
using glimmer_lmhead_0kl::kGlimmerOutputMultiplier;
using glimmer_lmhead_0kl::kGlimmerLogitSoftcap;
using glimmer_lmhead_0kl::CondHandle_t;

// -----------------------------------------------------------------------------
// Tier A Kernel 1: Zero-Materialization Online Unfiltered ZE MMA (M = 1..64)
// Computes W4A16 Planar-P6/8/Row-Major LM-head + 64-bit Philox Exp-Race +
// online FP64 LSE directly in registers/SMEM -> writes ONLY [M, num_ctas]
// ZeOnlinePartial (32 B/entry), 0 B `d_logits` DRAM write+read!
// -----------------------------------------------------------------------------
template <WeightLayout LAYOUT, int NT>
__global__ __launch_bounds__(128, (NT <= 2 ? 2 : 1))
void k_hyperlm_online_ze_unfiltered_stage1(
    const uint8_t*   __restrict__ q_ptr,
    const uint8_t*   __restrict__ s_ptr,
    int32_t                       V,
    int32_t                       K,
    int32_t                       n_row_tiles,
    int32_t                       n_k128,
    int32_t                       n_k256,
    uint8_t                       p6_bo,
    float                         scale_mult,
    float                         softcap,
    const __half*    __restrict__ x_norm_f16,       // [M, K]
    const float*     __restrict__ x_row_scale,      // [M]
    int32_t                       M,
    const int32_t*   __restrict__ d_tree_depth,     // optional [M]
    const int32_t*   __restrict__ d_pos0,           // optional [1]
    int32_t                       pos0_imm,
    const uint64_t*  __restrict__ d_req_seed,       // optional [1]
    uint64_t                      req_seed_imm,
    float                         temperature,
    ZeOnlinePartial* __restrict__ d_partials) {     // [M, gridDim.x]
  static_assert(NT == 1 || NT == 2 || NT == 4 || NT == 6 || NT == 8,
                "NT must be 1, 2, 4, 6, or 8");
  constexpr int WARPS  = 4;
  constexpr int NTHR   = WARPS * 32;
  constexpr int M_TILE = NT * 8;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  // SMEM at NT=8: s_b (32 KiB) + s_wze (4*64*32 = 8 KiB) + metadata (~0.6 KiB) = 40.6 KiB <= 48 KiB!
  alignas(16) __shared__ __half          s_b[2][M_TILE][128];
  alignas(16) __shared__ ZeOnlinePartial s_wze[WARPS][M_TILE];
  __shared__ float                       s_row_sc[M_TILE];
  __shared__ int32_t                     s_row_dep[M_TILE];

  for (int i = tid; i < WARPS * M_TILE; i += NTHR) {
    s_wze[i / M_TILE][i % M_TILE] = {-DBL_MAX, 0.0, -DBL_MAX, -1, 0u};
  }

  glimmer_lmhead_0kl::detail::pdl_wait();

  if (tid < M_TILE) {
    s_row_sc[tid]  = (tid < M) ? (x_row_scale[tid] * scale_mult) : 0.0f;
    s_row_dep[tid] = (tid < M) ? ((d_tree_depth != nullptr) ? __ldg(d_tree_depth + tid) : tid) : 0;
  }
  __syncthreads();

  const int32_t  pos0     = (d_pos0 != nullptr) ? __ldg(d_pos0) : pos0_imm;
  const uint64_t req_seed = (d_req_seed != nullptr) ? __ldg(d_req_seed) : req_seed_imm;
  const bool     greedy   = !(temperature > 0.0f);
  const double   inv_t    = greedy ? 1.0 : (1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f));

  const int n_rg_groups = (n_row_tiles + WARPS - 1) / WARPS;
  const int rg_g0       = static_cast<int>(blockIdx.x);
  const uint64_t pol    = glimmer_lmhead_0kl::detail::l2_evict_first_policy();

  auto load_b_stage = [&](int stage, int k128) {
    const int k8_base = k128 << 4;
    const int c       = tid & 15;
    const int tm0     = tid >> 4;
    const int sw      = c ^ (tm0 & 7);
    const bool k_ok   = (k8_base + c) < (K >> 3);
    #pragma unroll 1
    for (int tm = tm0; tm < M_TILE; tm += (NTHR >> 4)) {
      uint4* dst = reinterpret_cast<uint4*>(s_b[stage][tm]) + sw;
      if (tm < M && k_ok) {
        glimmer_lmhead_0kl::detail::cp_async_cg_16(
            dst, reinterpret_cast<const uint4*>(x_norm_f16 + static_cast<size_t>(tm) * K) + k8_base + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    glimmer_lmhead_0kl::detail::cp_async_commit();
  };

  int cur_st = 0;
  if (rg_g0 < n_rg_groups && n_k128 > 0) load_b_stage(cur_st, 0);

  for (int rg_g = rg_g0; rg_g < n_rg_groups; rg_g += static_cast<int>(gridDim.x)) {
    const int  rg       = rg_g * WARPS + wid;
    const bool rg_valid = (rg < n_row_tiles);

    uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
    if (rg_valid && n_k128 > 0) {
      glimmer_lmhead_0kl::detail::load_q_tile_k128_pol<LAYOUT>(
          q_ptr, V, K, n_k128, rg, 0, lane, grp, t4, pol, q0, q1);
      const uint32_t bo4_loc = (LAYOUT == WeightLayout::TILED_P6)
          ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
      sfa_lane = glimmer_lmhead_0kl::detail::load_s_tile_k256_pol<LAYOUT>(
          s_ptr, V, K, n_k256, rg, 0, lane, bo4_loc, pol);
    }

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
    }

    for (int k128 = 0; k128 < n_k128; ++k128) {
      const int  st          = cur_st;
      const bool has_next_k  = (k128 + 1 < n_k128);
      const bool has_next_rg = (rg_g + static_cast<int>(gridDim.x) < n_rg_groups);
      if (has_next_k) {
        load_b_stage(st ^ 1, k128 + 1);
        glimmer_lmhead_0kl::detail::cp_async_wait<1>();
      } else if (has_next_rg) {
        load_b_stage(st ^ 1, 0);
        glimmer_lmhead_0kl::detail::cp_async_wait<1>();
      } else {
        glimmer_lmhead_0kl::detail::cp_async_wait<0>();
      }
      __syncthreads();

      if (rg_valid) {
        float tacc[NT][4];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          tacc[t][0] = 0.0f; tacc[t][1] = 0.0f; tacc[t][2] = 0.0f; tacc[t][3] = 0.0f;
        }
        const uint32_t w_sc0 = (k128 & 1) ? sfa_lane.z : sfa_lane.x;
        const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 0);
        const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 1);
        glimmer_lmhead_0kl::detail::mma_k32_f16_step<NT>(tacc, q0.x, q0.y,
            static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
            static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
            s_b[st], 0, lane, grp, t4);
        glimmer_lmhead_0kl::detail::mma_k32_f16_step<NT>(tacc, q0.z, q0.w,
            static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
            static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
            s_b[st], 1, lane, grp, t4);

        const uint32_t w_sc1 = (k128 & 1) ? sfa_lane.w : sfa_lane.y;
        const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 0);
        const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 1);
        glimmer_lmhead_0kl::detail::mma_k32_f16_step<NT>(tacc, q1.x, q1.y,
            static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
            static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
            s_b[st], 2, lane, grp, t4);
        glimmer_lmhead_0kl::detail::mma_k32_f16_step<NT>(tacc, q1.z, q1.w,
            static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
            static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
            s_b[st], 3, lane, grp, t4);

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          acc[t][0] = __fadd_rn(acc[t][0], tacc[t][0]);
          acc[t][1] = __fadd_rn(acc[t][1], tacc[t][1]);
          acc[t][2] = __fadd_rn(acc[t][2], tacc[t][2]);
          acc[t][3] = __fadd_rn(acc[t][3], tacc[t][3]);
        }

        if (has_next_k) {
          glimmer_lmhead_0kl::detail::load_q_tile_k128_pol<LAYOUT>(
              q_ptr, V, K, n_k128, rg, k128 + 1, lane, grp, t4, pol, q0, q1);
          if ((k128 & 1) == 1) {
            const uint32_t bo4_loc = (LAYOUT == WeightLayout::TILED_P6)
                ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
            sfa_lane = glimmer_lmhead_0kl::detail::load_s_tile_k256_pol<LAYOUT>(
                s_ptr, V, K, n_k256, rg, (k128 + 1) >> 1, lane, bo4_loc, pol);
          }
        }
      }
      if (has_next_k || has_next_rg) {
        __syncthreads();
        cur_st = st ^ 1;
      }
    }

    if (rg_valid) {
      const int32_t r0 = rg * 16 + grp;
      const int32_t r8 = r0 + 8;

      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
          const int m    = (t << 3) + (t4 << 1) + pair;
          const bool m_ok = (m < M);
          const float sc  = m_ok ? s_row_sc[m] : 0.0f;
          const uint32_t abs_pos = m_ok ? static_cast<uint32_t>(pos0 + s_row_dep[m]) : 0u;

          double   ms   = -DBL_MAX;
          double   se   = 0.0;
          double   bsc  = -DBL_MAX;
          int32_t  btok = -1;
          uint32_t vcnt = 0u;

          if (m_ok) {
            const double prev_win = s_wze[wid][m].best_score;
            auto eval_one = [&](int32_t v, float raw_a) {
              if (v >= V) return;
              const float lg = glimmer_lmhead_0kl::detail::apply_softcap_f32(raw_a * sc, softcap);
              if (!is_finite_f32(lg)) return;
              vcnt += 1u;
              const double scaled = static_cast<double>(lg) * inv_t;
              lse_add_f64(ms, se, scaled);
              const double cur_cut = (bsc > prev_win) ? bsc : prev_win;
              // Max 52-bit SplitMix64 Gumbel is 53*ln(2) ~= 36.7368; 38.0 is a strictly sound upper bound (0.000000 KL!)
              if (greedy) {
                if (race_better_f64(v, scaled, btok, bsc)) { btok = v; bsc = scaled; }
              } else if (scaled + 38.0 >= cur_cut) {
                const double er = ze_exp_race_score_f64(
                    lg, inv_t, req_seed, static_cast<int32_t>(abs_pos), v);
                if (race_better_f64(v, er, btok, bsc)) { btok = v; bsc = er; }
              }
            };
            eval_one(r0, acc[t][pair]);
            eval_one(r8, acc[t][pair + 2]);
          }

          #pragma unroll
          for (int off = 16; off >= 4; off >>= 1) {
            const double   om  = __shfl_xor_sync(0xFFFFFFFFu, ms,   off);
            const double   os  = __shfl_xor_sync(0xFFFFFFFFu, se,   off);
            const double   ob  = __shfl_xor_sync(0xFFFFFFFFu, bsc,  off);
            const int32_t  oi  = __shfl_xor_sync(0xFFFFFFFFu, btok, off);
            const uint32_t oc  = __shfl_xor_sync(0xFFFFFFFFu, vcnt, off);
            lse_combine_f64(ms, se, om, os);
            if (race_better_f64(oi, ob, btok, bsc)) { btok = oi; bsc = ob; }
            vcnt += oc;
          }
          if (grp == 0 && m_ok && vcnt > 0u) {
            ZeOnlinePartial& dst = s_wze[wid][m];
            lse_combine_f64(dst.max_s, dst.sum_e, ms, se);
            if (race_better_f64(btok, bsc, dst.best_tok, dst.best_score)) {
              dst.best_tok   = btok;
              dst.best_score = bsc;
            }
            dst.valid_cnt += vcnt;
          }
        }
      }
    }
  }

  __syncthreads();
  if (tid < M) {
    ZeOnlinePartial out_p = s_wze[0][tid];
    #pragma unroll
    for (int w = 1; w < WARPS; ++w) {
      const ZeOnlinePartial o = s_wze[w][tid];
      lse_combine_f64(out_p.max_s, out_p.sum_e, o.max_s, o.sum_e);
      if (race_better_f64(o.best_tok, o.best_score, out_p.best_tok, out_p.best_score)) {
        out_p.best_tok   = o.best_tok;
        out_p.best_score = o.best_score;
      }
      out_p.valid_cnt += o.valid_cnt;
    }
    d_partials[static_cast<size_t>(tid) * gridDim.x + blockIdx.x] = out_p;
  }
  __syncthreads();
  glimmer_lmhead_0kl::detail::pdl_launch_dependents();
}

__global__ __launch_bounds__(256)
void k_hyperlm_online_ze_unfiltered_stage2(
    const ZeOnlinePartial* __restrict__ d_partials,   // [M, num_ctas]
    int32_t                             M,
    int32_t                             num_ctas,
    int32_t*               __restrict__ out_toks) {   // [M]
  __shared__ double  s_bsc[8];
  __shared__ int32_t s_btk[8];
  glimmer_lmhead_0kl::detail::pdl_wait();
  const int m    = static_cast<int>(blockIdx.x);
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  if (m < M) {
    const ZeOnlinePartial* row = d_partials + static_cast<size_t>(m) * num_ctas;
    double  bsc = -DBL_MAX;
    int32_t btk = -1;
    for (int i = tid; i < num_ctas; i += 256) {
      const ZeOnlinePartial p = row[i];
      if (race_better_f64(p.best_tok, p.best_score, btk, bsc)) {
        btk = p.best_tok;
        bsc = p.best_score;
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const double  ob = __shfl_xor_sync(0xFFFFFFFFu, bsc, off);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, btk, off);
      if (race_better_f64(oi, ob, btk, bsc)) { btk = oi; bsc = ob; }
    }
    if (lane == 0) { s_bsc[wid] = bsc; s_btk[wid] = btk; }
  }
  __syncthreads();
  if (m < M && wid == 0) {
    double  bsc = (lane < 8) ? s_bsc[lane] : -DBL_MAX;
    int32_t btk = (lane < 8) ? s_btk[lane] : -1;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const double  ob = __shfl_xor_sync(0xFFFFFFFFu, bsc, off);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, btk, off);
      if (race_better_f64(oi, ob, btk, bsc)) { btk = oi; bsc = ob; }
    }
    if (lane == 0) out_toks[m] = (btk >= 0) ? btk : 0;
  }
  __syncthreads();
  glimmer_lmhead_0kl::detail::pdl_launch_dependents();
}

// Runtime fallback kernel for Tier A: draws exact SplitMix64 ZE tokens directly from
// materialized FP32 logits `[M, V]` so `T > 0` can NEVER degrade silently to `T = 0` greedy!
__global__ __launch_bounds__(256)
void k_hyperlm_materialized_ze_draw(
    const float*    __restrict__ d_logits,       // [M, V]
    int32_t                      M,
    int32_t                      V,
    const int32_t*  __restrict__ d_tree_depth,   // optional [M]
    const int32_t*  __restrict__ d_pos0,         // optional [1]
    int32_t                      pos0_imm,
    const uint64_t* __restrict__ d_req_seed,     // optional [1]
    uint64_t                     req_seed_imm,
    float                        temperature,
    int32_t*        __restrict__ d_out_toks) {   // [M]
  __shared__ double  s_bsc[8];
  __shared__ int32_t s_btk[8];
  const int32_t m    = static_cast<int32_t>(blockIdx.x);
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t wid  = tid >> 5;
  const int32_t lane = tid & 31;
  if (m >= M) return;

  const int32_t  pos0     = (d_pos0 != nullptr) ? __ldg(d_pos0) : pos0_imm;
  const int32_t  dep      = (d_tree_depth != nullptr) ? __ldg(d_tree_depth + m) : m;
  const int32_t  abs_pos  = pos0 + dep;
  const uint64_t req_seed = (d_req_seed != nullptr) ? __ldg(d_req_seed) : req_seed_imm;
  const bool     greedy   = !(temperature > 0.0f);
  const double   inv_t    = greedy ? 1.0 : (1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f));
  const float*   row      = d_logits + static_cast<size_t>(m) * static_cast<size_t>(V);

  double  bsc = -DBL_MAX;
  int32_t btk = -1;
  for (int32_t v = tid; v < V; v += 256) {
    const float lg = __ldg(row + v);
    if (!is_finite_f32(lg)) continue;
    const double sc = greedy
        ? static_cast<double>(lg)
        : ze_exp_race_score_f64(lg, inv_t, req_seed, abs_pos, v);
    if (race_better_f64(v, sc, btk, bsc)) {
      btk = v;
      bsc = sc;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const double  ob = __shfl_xor_sync(0xFFFFFFFFu, bsc, off);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, btk, off);
    if (race_better_f64(oi, ob, btk, bsc)) { btk = oi; bsc = ob; }
  }
  if (lane == 0) { s_bsc[wid] = bsc; s_btk[wid] = btk; }
  __syncthreads();
  if (wid == 0) {
    double  wb = (lane < 8) ? s_bsc[lane] : -DBL_MAX;
    int32_t wi = (lane < 8) ? s_btk[lane] : -1;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const double  ob = __shfl_xor_sync(0xFFFFFFFFu, wb, off);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
      if (race_better_f64(oi, ob, wi, wb)) { wi = oi; wb = ob; }
    }
    if (lane == 0) d_out_toks[m] = (wi >= 0) ? wi : 0;
  }
}

// -----------------------------------------------------------------------------
// Tier B Kernels: Zero-Spill Ancestral Tree-Walk Guard + Compacted <=2-Row
//                 Rescore + Post-Rescore Ancestral Verification (0 B `.local`!)
// -----------------------------------------------------------------------------

__global__ __launch_bounds__(32)
void k_hyperlm_tierb_ancestral_guard(
    int32_t                     M,
    const int32_t* __restrict__ d_tree_tokens,      // [M]
    const int32_t* __restrict__ d_tree_parent,      // [M] or nullptr
    const int32_t* __restrict__ d_full_to_short,    // [V_full]
    int32_t                     V_full,
    const int32_t* __restrict__ d_short_argmax,     // [M]
    const float*   __restrict__ d_short_max1,       // [M]
    const float*   __restrict__ d_short_max2,       // [M]
    const float*   __restrict__ d_short_lse_opt,    // optional [M]
    TierBTreeGuardConfig        cfg,
    int32_t*       __restrict__ d_out_argmax,       // [M]
    float*         __restrict__ d_out_maxval,       // optional [M]
    int32_t*       __restrict__ d_fb_rows,          // [kMaxM]
    int32_t*       __restrict__ d_fb_count,         // [1]
    int32_t*       __restrict__ d_run_full_flag,    // [1]
    uint64_t*      __restrict__ d_cert_mask,        // [1]
    uint64_t*      __restrict__ d_oov_mask,         // [1]
    CondHandle_t                h_compacted_fb = 0,
    CondHandle_t                h_full_fb      = 0,
    const float*   __restrict__ d_row_argmax_cert_margin_opt = nullptr) {
  __shared__ int32_t s_fb_rows[kMaxM];
  if (blockIdx.x != 0 || threadIdx.x != 0) return;

  // Register-only 64-bit bitmask (ZERO `.local` stack arrays -> 0 B spills!)
  uint64_t child_oov_mask = 0ULL;
  const int32_t M_eff = (M > 0 && M <= kMaxM) ? M : 0;
  if (d_full_to_short != nullptr && d_tree_tokens != nullptr) {
    for (int32_t c = 1; c < M_eff; ++c) {
      const int32_t par = (d_tree_parent != nullptr) ? __ldg(d_tree_parent + c) : (c - 1);
      if (par >= 0 && par < M_eff) {
        const int32_t tok = __ldg(d_tree_tokens + c);
        if (tok < 0 || tok >= V_full || __ldg(d_full_to_short + tok) < 0) {
          child_oov_mask |= (1ULL << par);
        }
      }
    }
  }
  const TierBTreeGuardSummary g = tierb_ancestral_tree_walk_guard_inplace(
      M_eff, d_tree_tokens, d_tree_parent, d_short_argmax, d_short_max1, d_short_max2,
      d_short_lse_opt, child_oov_mask, cfg, s_fb_rows, nullptr, d_row_argmax_cert_margin_opt);

  for (int32_t m = 0; m < M_eff; ++m) {
    if (d_out_argmax != nullptr) d_out_argmax[m] = __ldg(d_short_argmax + m);
    if (d_out_maxval != nullptr && d_short_max1 != nullptr) {
      d_out_maxval[m] = apply_softcap_scalar_f32(__ldg(d_short_max1 + m), cfg.softcap);
    }
  }
  if (d_fb_count != nullptr)      *d_fb_count      = g.fb_count;
  if (d_run_full_flag != nullptr) *d_run_full_flag = g.need_full_fallback;
  if (d_cert_mask != nullptr)     *d_cert_mask     = g.certified_mask;
  if (d_oov_mask != nullptr)      *d_oov_mask      = child_oov_mask;
  if (d_fb_rows != nullptr) {
    for (int32_t i = 0; i < g.fb_count && i < kMaxM; ++i) d_fb_rows[i] = s_fb_rows[i];
  }
#if GLIMMER_LM0KL_HAS_COND_GRAPH
  const unsigned int run_full = (g.need_full_fallback != 0) ? 1u : 0u;
  const unsigned int run_comp = (g.need_full_fallback == 0 && g.fb_count > 0) ? 1u : 0u;
  if (h_compacted_fb != 0) cudaGraphSetConditional(h_compacted_fb, run_comp);
  if (h_full_fb      != 0) cudaGraphSetConditional(h_full_fb,      run_full);
#else
  (void)h_compacted_fb;
  (void)h_full_fb;
#endif
}

// Post-rescore 1-warp guard (P1-3): re-walks Tree-64 using updated `d_out_argmax` after
// compacted `M_fb <= 2` rescore; if a rescored node now accepts a previously unvisited
// child whose row was not certified, escalates `d_run_full_flag = 1` & `h_full_fb = 1u`!
__global__ __launch_bounds__(32)
void k_hyperlm_tierb_post_rescore_guard(
    int32_t                     M,
    const int32_t* __restrict__ d_tree_tokens,
    const int32_t* __restrict__ d_tree_parent,
    const int32_t* __restrict__ d_out_argmax,
    const float*   __restrict__ d_short_max1,
    const float*   __restrict__ d_short_max2,
    const float*   __restrict__ d_short_lse_opt,
    const uint64_t* __restrict__ d_cert_mask,
    const uint64_t* __restrict__ d_oov_mask,
    TierBTreeGuardConfig        cfg,
    int32_t*       __restrict__ d_run_full_flag,
    CondHandle_t                h_full_fb = 0,
    const float*   __restrict__ d_row_argmax_cert_margin_opt = nullptr) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const int32_t  M_eff     = (M > 0 && M <= kMaxM) ? M : 0;
  const uint64_t cert_mask = (d_cert_mask != nullptr) ? *d_cert_mask : 0ULL;
  const uint64_t oov_mask  = (d_oov_mask  != nullptr) ? *d_oov_mask  : 0ULL;
  const bool escalate = tierb_post_rescore_needs_full_fallback(
      M_eff, d_tree_tokens, d_tree_parent, d_out_argmax,
      d_short_max1, d_short_max2, d_short_lse_opt, oov_mask, cert_mask, cfg,
      d_row_argmax_cert_margin_opt);
  if (escalate) {
    if (d_run_full_flag != nullptr) *d_run_full_flag = 1;
#if GLIMMER_LM0KL_HAS_COND_GRAPH
    if (h_full_fb != 0) cudaGraphSetConditional(h_full_fb, 1u);
#else
    (void)h_full_fb;
#endif
  }
}

__global__ __launch_bounds__(32)
void k_hyperlm_tierb_pack_meta_pair(
    const int32_t* __restrict__ d_fb_count,
    const int32_t* __restrict__ d_run_full_flag,
    int32_t*       __restrict__ d_meta_pair) {
  if (blockIdx.x == 0 && threadIdx.x == 0 && d_meta_pair != nullptr) {
    d_meta_pair[0] = (d_fb_count != nullptr) ? *d_fb_count : 0;
    d_meta_pair[1] = (d_run_full_flag != nullptr) ? *d_run_full_flag : 0;
  }
}

__global__ __launch_bounds__(256)
void k_hyperlm_tierb_pack_fb_rows(
    const __nv_bfloat16* __restrict__ d_x_bf16,    // [M, K]
    const int32_t*       __restrict__ d_fb_rows,   // [fb_count]
    const int32_t*       __restrict__ d_fb_count,  // [1]
    int32_t                           K,
    int32_t                           max_fb,
    __nv_bfloat16*       __restrict__ d_x_fb) {    // [max_fb, K]
  const int32_t r   = static_cast<int32_t>(blockIdx.x);
  const int32_t cnt = min(*d_fb_count, max_fb);
  if (r >= cnt) return;
  const int32_t src_row = d_fb_rows[r];
  const uint4*  src4    = reinterpret_cast<const uint4*>(d_x_bf16 + static_cast<size_t>(src_row) * K);
  uint4*        dst4    = reinterpret_cast<uint4*>(d_x_fb   + static_cast<size_t>(r) * K);
  const int32_t n_u4    = K >> 3;
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < n_u4; i += static_cast<int32_t>(blockDim.x)) {
    dst4[i] = src4[i];
  }
}

__global__ __launch_bounds__(32)
void k_hyperlm_tierb_scatter_fb_argmax(
    const int32_t* __restrict__ d_fb_rows,
    const int32_t* __restrict__ d_fb_count,
    const int32_t* __restrict__ d_fb_argmax,
    const float*   __restrict__ d_fb_maxval,
    int32_t                     max_fb,
    int32_t*       __restrict__ d_out_argmax,
    float*         __restrict__ d_out_maxval) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t cnt = min(*d_fb_count, max_fb);
  if (tid < cnt) {
    const int32_t dst_row = d_fb_rows[tid];
    if (d_out_argmax != nullptr) d_out_argmax[dst_row] = d_fb_argmax[tid];
    if (d_out_maxval != nullptr && d_fb_maxval != nullptr) d_out_maxval[dst_row] = d_fb_maxval[tid];
  }
}

}  // namespace cuda_detail

// Pre-allocated Graph-Safe Workspace for Tier A (0-KL Online ZE) + Tier B (Compacted <=2-Row FB)
struct HyperLmHeadWorkspace {
  ZeOnlinePartial* d_ze_partials    = nullptr;  // [kMaxM * max_ctas]
  int32_t*         d_ze_sampled_tok = nullptr;  // [kMaxM]
  __half*          d_x_norm_f16     = nullptr;  // [kMaxM * K]
  float*           d_x_row_scale    = nullptr;  // [kMaxM]
  // Tier B compacted <=2-row fallback scratch (2 * 6656 * 2 B = 26 KiB!)
  __nv_bfloat16*   d_fb_x_bf16      = nullptr;  // [kTierBMaxCompactedFb * K]
  int32_t*         d_fb_rows        = nullptr;  // [kMaxM]
  int32_t*         d_fb_count       = nullptr;  // [1]
  int32_t*         d_fb_run_full    = nullptr;  // [1]
  int32_t*         d_fb_argmax      = nullptr;  // [kTierBMaxCompactedFb]
  float*           d_fb_maxval      = nullptr;  // [kTierBMaxCompactedFb]
  uint64_t*        d_fb_cert_mask   = nullptr;  // [1] pre-rescore certified row bitmask
  uint64_t*        d_fb_oov_mask    = nullptr;  // [1] pre-rescore child OOV bitmask
  int32_t*         d_fb_meta_pair   = nullptr;  // [2] {fb_count, run_full}
  int32_t*         h_fb_meta_pinned = nullptr;  // [2] pinned host readback for eager mode
  int32_t          K                = 0;
  int32_t          max_ctas         = 0;
  bool             initialized      = false;

  cudaError_t init(int32_t hidden = glimmer_lmhead_0kl::kGlimmerHidden, int32_t sms = 48) {
    destroy();
    K        = hidden;
    max_ctas = std::max<int32_t>(1, std::min<int32_t>(sms * 2, 170));
    cudaError_t ce;
    if ((ce = cudaMalloc(&d_ze_partials,    static_cast<size_t>(kMaxM) * static_cast<size_t>(max_ctas) * sizeof(ZeOnlinePartial))) != cudaSuccess) { destroy(); return ce; }
    if ((ce = cudaMalloc(&d_ze_sampled_tok, static_cast<size_t>(kMaxM) * sizeof(int32_t))) != cudaSuccess) { destroy(); return ce; }
    if ((ce = cudaMalloc(&d_x_norm_f16,     static_cast<size_t>(kMaxM) * static_cast<size_t>(K) * sizeof(__half))) != cudaSuccess) { destroy(); return ce; }
    if ((ce = cudaMalloc(&d_x_row_scale,    static_cast<size_t>(kMaxM) * sizeof(float))) != cudaSuccess) { destroy(); return ce; }
    if ((ce = cudaMalloc(&d_fb_x_bf16,      static_cast<size_t>(kTierBMaxCompactedFb) * static_cast<size_t>(K) * sizeof(__nv_bfloat16))) != cudaSuccess) { destroy(); return ce; }
    if ((ce = cudaMalloc(&d_fb_rows,        static_cast<size_t>(kMaxM) * sizeof(int32_t))) != cudaSuccess) { destroy(); return ce; }
    if ((ce = cudaMalloc(&d_fb_count,       sizeof(int32_t))) != cudaSuccess) { destroy(); return ce; }
    if ((ce = cudaMalloc(&d_fb_run_full,    sizeof(int32_t))) != cudaSuccess) { destroy(); return ce; }
    if ((ce = cudaMalloc(&d_fb_argmax,      static_cast<size_t>(kTierBMaxCompactedFb) * sizeof(int32_t))) != cudaSuccess) { destroy(); return ce; }
    if ((ce = cudaMalloc(&d_fb_maxval,      static_cast<size_t>(kTierBMaxCompactedFb) * sizeof(float))) != cudaSuccess) { destroy(); return ce; }
    if ((ce = cudaMalloc(&d_fb_cert_mask,   sizeof(uint64_t))) != cudaSuccess) { destroy(); return ce; }
    if ((ce = cudaMalloc(&d_fb_oov_mask,    sizeof(uint64_t))) != cudaSuccess) { destroy(); return ce; }
    if ((ce = cudaMalloc(&d_fb_meta_pair,   2u * sizeof(int32_t))) != cudaSuccess) { destroy(); return ce; }
    if ((ce = cudaHostAlloc(&h_fb_meta_pinned, 2u * sizeof(int32_t), cudaHostAllocDefault)) != cudaSuccess) {
      h_fb_meta_pinned = nullptr;
      destroy();
      return ce;
    }
    initialized = true;
    return cudaSuccess;
  }

  void destroy() noexcept {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_ze_partials);
    freep(d_ze_sampled_tok);
    freep(d_x_norm_f16);
    freep(d_x_row_scale);
    freep(d_fb_x_bf16);
    freep(d_fb_rows);
    freep(d_fb_count);
    freep(d_fb_run_full);
    freep(d_fb_argmax);
    freep(d_fb_maxval);
    freep(d_fb_cert_mask);
    freep(d_fb_oov_mask);
    freep(d_fb_meta_pair);
    if (h_fb_meta_pinned) { cudaFreeHost(h_fb_meta_pinned); h_fb_meta_pinned = nullptr; }
    K           = 0;
    max_ctas    = 0;
    initialized = false;
  }

  ~HyperLmHeadWorkspace() { destroy(); }
  HyperLmHeadWorkspace() = default;
  HyperLmHeadWorkspace(const HyperLmHeadWorkspace&) = delete;
  HyperLmHeadWorkspace& operator=(const HyperLmHeadWorkspace&) = delete;

  // Tier A Unfiltered Zero-Materialization Online ZE (M = 1..64, 0 B `d_logits` DRAM!)
  cudaError_t run_online_ze_unfiltered(
      const glimmer_lmhead_0kl::LmWeightView& w,
      const __nv_bfloat16* d_x_bf16,
      int32_t              M,
      const int32_t*       d_tree_depth,
      const int32_t*       d_pos0,
      int32_t              pos0_imm,
      const uint64_t*      d_req_seed,
      uint64_t             req_seed_imm,
      float                temperature,
      int32_t*             d_out_sampled_tok,
      cudaStream_t         stream,
      float                output_multiplier = glimmer_lmhead_0kl::kGlimmerOutputMultiplier,
      float                softcap           = glimmer_lmhead_0kl::kGlimmerLogitSoftcap) const {
    if (!initialized || M <= 0 || M > kMaxM || w.K != K || d_out_sampled_tok == nullptr) {
      return cudaErrorInvalidValue;
    }
    // P0-4: Reject sm_86 stride-4 swizzled weights & unaligned K (kernel assumes Planar-P6/8/RowMajor K%128==0)
    if (w.is_sm86_stride4 != 0u || (w.K & 127) != 0) {
      return cudaErrorNotSupported;
    }
    const int32_t num_ctas   = std::max<int32_t>(1, std::min<int32_t>(max_ctas, (w.n_row_tiles + 3) / 4));
    const float   scale_mult = w.scale_2 * output_multiplier;

    cudaError_t err = glimmer_lmhead_0kl::detail::launch_pdl(
        glimmer_lmhead_0kl::detail::k_pow2_norm_bf16_to_f16,
        dim3(static_cast<unsigned>(M)), dim3(256u), 0, stream,
        d_x_bf16, d_x_norm_f16, d_x_row_scale, M, K, static_cast<const uint8_t*>(nullptr));
    if (err != cudaSuccess) return err;

    auto dispatch = [&](auto layout_tag) -> cudaError_t {
      constexpr glimmer_lmhead_0kl::WeightLayout L = decltype(layout_tag)::value;
      if (M <= 8) {
        return glimmer_lmhead_0kl::detail::launch_pdl(
            cuda_detail::k_hyperlm_online_ze_unfiltered_stage1<L, 1>,
            dim3(static_cast<unsigned>(num_ctas)), dim3(128u), 0, stream,
            w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
            w.p6_base_off, scale_mult, softcap, d_x_norm_f16, d_x_row_scale, M,
            d_tree_depth, d_pos0, pos0_imm, d_req_seed, req_seed_imm, temperature, d_ze_partials);
      } else if (M <= 16) {
        return glimmer_lmhead_0kl::detail::launch_pdl(
            cuda_detail::k_hyperlm_online_ze_unfiltered_stage1<L, 2>,
            dim3(static_cast<unsigned>(num_ctas)), dim3(128u), 0, stream,
            w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
            w.p6_base_off, scale_mult, softcap, d_x_norm_f16, d_x_row_scale, M,
            d_tree_depth, d_pos0, pos0_imm, d_req_seed, req_seed_imm, temperature, d_ze_partials);
      } else if (M <= 32) {
        return glimmer_lmhead_0kl::detail::launch_pdl(
            cuda_detail::k_hyperlm_online_ze_unfiltered_stage1<L, 4>,
            dim3(static_cast<unsigned>(num_ctas)), dim3(128u), 0, stream,
            w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
            w.p6_base_off, scale_mult, softcap, d_x_norm_f16, d_x_row_scale, M,
            d_tree_depth, d_pos0, pos0_imm, d_req_seed, req_seed_imm, temperature, d_ze_partials);
      } else if (M <= 48) {
        return glimmer_lmhead_0kl::detail::launch_pdl(
            cuda_detail::k_hyperlm_online_ze_unfiltered_stage1<L, 6>,
            dim3(static_cast<unsigned>(num_ctas)), dim3(128u), 0, stream,
            w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
            w.p6_base_off, scale_mult, softcap, d_x_norm_f16, d_x_row_scale, M,
            d_tree_depth, d_pos0, pos0_imm, d_req_seed, req_seed_imm, temperature, d_ze_partials);
      }
      return glimmer_lmhead_0kl::detail::launch_pdl(
          cuda_detail::k_hyperlm_online_ze_unfiltered_stage1<L, 8>,
          dim3(static_cast<unsigned>(num_ctas)), dim3(128u), 0, stream,
          w.q_ptr, w.s_ptr, w.V, w.K, w.n_row_tiles, w.n_k128_tiles, w.n_k256_tiles,
          w.p6_base_off, scale_mult, softcap, d_x_norm_f16, d_x_row_scale, M,
          d_tree_depth, d_pos0, pos0_imm, d_req_seed, req_seed_imm, temperature, d_ze_partials);
    };

    if (w.layout == glimmer_lmhead_0kl::WeightLayout::TILED_P6) {
      err = dispatch(std::integral_constant<glimmer_lmhead_0kl::WeightLayout, glimmer_lmhead_0kl::WeightLayout::TILED_P6>{});
    } else if (w.layout == glimmer_lmhead_0kl::WeightLayout::TILED_P8) {
      err = dispatch(std::integral_constant<glimmer_lmhead_0kl::WeightLayout, glimmer_lmhead_0kl::WeightLayout::TILED_P8>{});
    } else {
      err = dispatch(std::integral_constant<glimmer_lmhead_0kl::WeightLayout, glimmer_lmhead_0kl::WeightLayout::ROW_MAJOR>{});
    }
    if (err != cudaSuccess) return err;

    return glimmer_lmhead_0kl::detail::launch_pdl(
        cuda_detail::k_hyperlm_online_ze_unfiltered_stage2,
        dim3(static_cast<unsigned>(M)), dim3(256u), 0, stream,
        d_ze_partials, M, num_ctas, d_out_sampled_tok);
  }

  // Exact SplitMix64 ZE draw from materialized logits `[M, V]` (used ONLY on runtime fallback
  // if `run_online_ze_unfiltered` fails so `T > 0` NEVER degrades silently to `T = 0` greedy!).
  static cudaError_t draw_materialized_ze_fallback(
      const float*    d_logits,
      int32_t         M,
      int32_t         V,
      const int32_t*  d_tree_depth,
      const int32_t*  d_pos0,
      int32_t         pos0_imm,
      const uint64_t* d_req_seed,
      uint64_t        req_seed_imm,
      float           temperature,
      int32_t*        d_out_sampled_tok,
      cudaStream_t    stream) {
    if (d_logits == nullptr || d_out_sampled_tok == nullptr || M <= 0 || V <= 0) {
      return cudaErrorInvalidValue;
    }
    cuda_detail::k_hyperlm_materialized_ze_draw<<<static_cast<unsigned>(M), 256u, 0, stream>>>(
        d_logits, M, V, d_tree_depth, d_pos0, pos0_imm, d_req_seed, req_seed_imm,
        temperature, d_out_sampled_tok);
    return cudaGetLastError();
  }

  // Tier B (:8086 Fast Mode): Ancestral Tree-64 Guard + Compacted M_fb <= 2 Rescore!
  // Walks from root 0 along active-shortlist argmax, ignores all off-path rejected leaves,
  // scores ONLY `M_fb <= 2` uncertain accepted-path rows via `compacted_fb_fn`, and falls
  // back to `full_fb_fn` ONLY if > 2 on-path rows are uncertain.
  template <typename CompactedFbFn, typename FullFbFn>
  cudaError_t dispatch_tierb_ancestral_or_fallback(
      const __nv_bfloat16* d_x_bf16,
      int32_t              M,
      const int32_t*       d_tree_tokens,
      const int32_t*       d_tree_parent,
      const int32_t*       d_full_to_short,
      int32_t              V_full,
      const int32_t*       d_short_argmax,
      const float*         d_short_max1,
      const float*         d_short_max2,
      const float*         d_short_lse_opt,
      int32_t*             d_out_argmax,
      float*               d_out_maxval,
      const TierBTreeGuardConfig& cfg,
      cudaStream_t         stream,
      cudaGraph_t          cond_root_graph_opt,
      cudaStream_t         cond_cap_stream,
      CompactedFbFn&&      compacted_fb_fn,
      FullFbFn&&           full_fb_fn,
      const float*         d_row_argmax_cert_margin_opt = nullptr) const {
    if (!initialized || M <= 0 || M > kMaxM || d_x_bf16 == nullptr || d_out_argmax == nullptr) {
      return cudaErrorInvalidValue;
    }
    const int32_t max_fb = std::max<int32_t>(1, std::min<int32_t>(cfg.max_compacted_fb, kTierBMaxCompactedFb));

    // NEW-P2-2: Check stream capture unconditionally BEFORE any eager sync path.
    // While `stream` is actively capturing, NEVER fall through to eager `cudaStreamSynchronize(stream)`:
    // either inject CUDA 13 Cond-IF nodes (when available) or invoke exact `full_fb_fn(stream)` directly!
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
         cap_st == cudaStreamCaptureStatusActive);
    if (is_capturing) {
#if GLIMMER_LM0KL_HAS_COND_GRAPH
      if (cond_cap_stream != nullptr) {
        cudaGraph_t root_g = cond_root_graph_opt;
        if (root_g == nullptr) {
          unsigned long long cap_id_tmp = 0;
          const cudaGraphNode_t* deps_tmp = nullptr;
          size_t nd_tmp = 0;
          cudaError_t ce = glimmer_lmhead_0kl::detail::stream_get_capture_info_compat(
              stream, &cap_st, &cap_id_tmp, &root_g, &deps_tmp, &nd_tmp);
          if (ce != cudaSuccess) root_g = nullptr;
        }
        if (root_g != nullptr) {
          glimmer_lmhead_0kl::CondHandle_t h_comp = 0, h_full = 0;
          cudaError_t ce = cudaGraphConditionalHandleCreate(&h_comp, root_g, 0u, 0u);
          if (ce == cudaSuccess) {
            ce = cudaGraphConditionalHandleCreate(&h_full, root_g, 0u, 0u);
          }
          if (ce == cudaSuccess) {
            cuda_detail::k_hyperlm_tierb_ancestral_guard<<<1u, 32u, 0, stream>>>(
                M, d_tree_tokens, d_tree_parent, d_full_to_short, V_full,
                d_short_argmax, d_short_max1, d_short_max2, d_short_lse_opt,
                cfg, d_out_argmax, d_out_maxval, d_fb_rows, d_fb_count, d_fb_run_full,
                d_fb_cert_mask, d_fb_oov_mask, h_comp, h_full, d_row_argmax_cert_margin_opt);
            ce = cudaGetLastError();
            if (ce == cudaSuccess) {
              ce = glimmer_lmhead_0kl::detail::inject_cond_if_node(stream, cond_cap_stream, h_comp, [&](cudaStream_t cs) {
                cuda_detail::k_hyperlm_tierb_pack_fb_rows<<<static_cast<unsigned>(max_fb), 256u, 0, cs>>>(
                    d_x_bf16, d_fb_rows, d_fb_count, K, max_fb, d_fb_x_bf16);
                compacted_fb_fn(d_fb_x_bf16, max_fb, d_fb_argmax, d_fb_maxval, cs);
                cuda_detail::k_hyperlm_tierb_scatter_fb_argmax<<<1u, 32u, 0, cs>>>(
                    d_fb_rows, d_fb_count, d_fb_argmax, d_fb_maxval, max_fb, d_out_argmax, d_out_maxval);
                // P1-3: Re-walk tree with rescored argmax; if a previously uncertified child is now
                // accepted, escalate h_full = 1u so the immediately following IF(h_full) runs exact fallback!
                cuda_detail::k_hyperlm_tierb_post_rescore_guard<<<1u, 32u, 0, cs>>>(
                    M, d_tree_tokens, d_tree_parent, d_out_argmax,
                    d_short_max1, d_short_max2, d_short_lse_opt,
                    d_fb_cert_mask, d_fb_oov_mask, cfg, d_fb_run_full, h_full,
                    d_row_argmax_cert_margin_opt);
              });
            }
            if (ce == cudaSuccess) {
              ce = glimmer_lmhead_0kl::detail::inject_cond_if_node(stream, cond_cap_stream, h_full, [&](cudaStream_t cs) {
                full_fb_fn(cs);
              });
            }
            if (ce == cudaSuccess) return cudaSuccess;
          }
        }
      }
#else
      (void)cond_root_graph_opt;
      (void)cond_cap_stream;
#endif
      // Capture-safe fallback when cond_cap_stream is null or Cond-IF injection declines:
      full_fb_fn(stream);
      return cudaGetLastError();
    }

    cuda_detail::k_hyperlm_tierb_ancestral_guard<<<1u, 32u, 0, stream>>>(
        M, d_tree_tokens, d_tree_parent, d_full_to_short, V_full,
        d_short_argmax, d_short_max1, d_short_max2, d_short_lse_opt,
        cfg, d_out_argmax, d_out_maxval, d_fb_rows, d_fb_count, d_fb_run_full,
        d_fb_cert_mask, d_fb_oov_mask, 0, 0, d_row_argmax_cert_margin_opt);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) return ce;
    cuda_detail::k_hyperlm_tierb_pack_meta_pair<<<1u, 32u, 0, stream>>>(
        d_fb_count, d_fb_run_full, d_fb_meta_pair);
    if ((ce = cudaGetLastError()) != cudaSuccess) return ce;
    if ((ce = cudaMemcpyAsync(h_fb_meta_pinned, d_fb_meta_pair, 2u * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, stream)) != cudaSuccess) return ce;
    if ((ce = cudaStreamSynchronize(stream)) != cudaSuccess) return ce;

    const int32_t fb_cnt   = h_fb_meta_pinned[0];
    const int32_t run_full = h_fb_meta_pinned[1];
    if (run_full != 0) {
      full_fb_fn(stream);
      return cudaGetLastError();
    }
    if (fb_cnt > 0) {
      const int32_t eff_fb = std::min<int32_t>(fb_cnt, max_fb);
      cuda_detail::k_hyperlm_tierb_pack_fb_rows<<<static_cast<unsigned>(eff_fb), 256u, 0, stream>>>(
          d_x_bf16, d_fb_rows, d_fb_count, K, eff_fb, d_fb_x_bf16);
      compacted_fb_fn(d_fb_x_bf16, eff_fb, d_fb_argmax, d_fb_maxval, stream);
      cuda_detail::k_hyperlm_tierb_scatter_fb_argmax<<<1u, 32u, 0, stream>>>(
          d_fb_rows, d_fb_count, d_fb_argmax, d_fb_maxval, eff_fb, d_out_argmax, d_out_maxval);
      // P1-3: Post-rescore ancestral walk verification in eager path too!
      cuda_detail::k_hyperlm_tierb_post_rescore_guard<<<1u, 32u, 0, stream>>>(
          M, d_tree_tokens, d_tree_parent, d_out_argmax,
          d_short_max1, d_short_max2, d_short_lse_opt,
          d_fb_cert_mask, d_fb_oov_mask, cfg, d_fb_run_full, 0, d_row_argmax_cert_margin_opt);
      if ((ce = cudaGetLastError()) != cudaSuccess) return ce;
      if ((ce = cudaMemcpyAsync(&h_fb_meta_pinned[1], d_fb_run_full, sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream)) != cudaSuccess) return ce;
      if ((ce = cudaStreamSynchronize(stream)) != cudaSuccess) return ce;
      if (h_fb_meta_pinned[1] != 0) {
        full_fb_fn(stream);
      }
      return cudaGetLastError();
    }
    return cudaSuccess;
  }
};

#endif  // defined(__CUDACC__)

}  // namespace glimmer_hyperlmhead

#endif  // STRATA_GLIMMER_HYPERLMHEAD_CUH
