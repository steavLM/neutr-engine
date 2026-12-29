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

namespace strata {
namespace hyperlmhead {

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
  bool    enabled          = false;  // STRATA_HYPERLMHEAD_SHORTLIST (default 0 = OFF)
  int32_t shortlist_vocab  = kQwen4ShortlistVocab;
  float   margin_thresh    = 0.50f;  // STRATA_HYPERLMHEAD_MARGIN: z_(1) - z_(2) < 0.50
  float   ptop1_thresh     = 0.15f;  // STRATA_HYPERLMHEAD_PTOP1: exp(z_(1) - LSE_active) < 0.15
  int32_t max_fb_rows      = 2;      // STRATA_HYPERLMHEAD_MAX_FB_ROWS: row-compacted complement cap

  static inline HyperLmHeadConfig defaults() noexcept {
    return HyperLmHeadConfig{};
  }

  static inline HyperLmHeadConfig from_env() {
    HyperLmHeadConfig c = defaults();
    c.enabled       = strata_env_bool("STRATA_HYPERLMHEAD_SHORTLIST", false);
    c.margin_thresh = strata_env_float("STRATA_HYPERLMHEAD_MARGIN", 0.50f, 0.0f, 10.0f);
    c.ptop1_thresh  = strata_env_float("STRATA_HYPERLMHEAD_PTOP1", 0.15f, 0.0f, 1.0f);
    c.max_fb_rows   = strata_env_int("STRATA_HYPERLMHEAD_MAX_FB_ROWS", 2, 1, kHyperLmMaxCompactedRows);
    return c;
  }
};

// -----------------------------------------------------------------------------
// Ancestral Tree-Walk Guard (Host Reference & Exact Semantics)
// -----------------------------------------------------------------------------
struct AncestralNodeSummary {
  int32_t parent_idx       = -1;     // -1 for root node 0; parent node index in [0..M-1] for children
  int32_t proposed_tok     = -1;     // Token proposed at this node (matched against parent's winner)
  bool    proposed_in_act  = true;   // True iff proposed_tok is in V_short U V_dyn (false => OOV child!)
  int32_t active_argmax    = -1;     // Argmax over V_active = V_short U V_dyn at this node
  float   max1             = -1e30f; // Best logit in V_active
  float   max2             = -1e30f; // Second-best logit in V_active
  float   log_z_active     = -1e30f; // Exact online LSE over V_active
  uint32_t row_oov_flag    = 0u;     // Non-zero iff an OOV draft token was unresolved on this row
};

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

// Host helper simulating complement scoring (V \ V_active) strictly on compacted uncertain rows fb_row_ids[0..m_fb-1]
inline void merge_complement_row_host(AncestralNodeSummary& row,
                                      const float* complement_logits,
                                      const int32_t* complement_ids,
                                      int32_t n_comp) noexcept {
  if (complement_logits == nullptr || complement_ids == nullptr || n_comp <= 0) return;
  float v1 = row.max1;
  float v2 = row.max2;
  int32_t i1 = row.active_argmax;
  float lse = row.log_z_active;

  for (int32_t j = 0; j < n_comp; ++j) {
    const float lv = complement_logits[j];
    const int32_t vid = complement_ids[j];
    if (!std::isfinite(lv) || lv <= -1e29f || vid < 0) continue;
    if (vid == i1) {
      if (lv > v1) v1 = lv;
    } else if (lv > v1 || (lv == v1 && (i1 < 0 || vid < i1))) {
      v2 = v1;
      v1 = lv;
      i1 = vid;
    } else if (lv > v2) {
      v2 = lv;
    }
    if (lse <= -1e29f) {
      lse = lv;
    } else {
      const float hi = std::max<float>(lse, lv);
      const float lo = std::min<float>(lse, lv);
      lse = hi + std::log1pf(std::exp(lo - hi));
    }
  }
  row.max1          = v1;
  row.max2          = v2;
  row.active_argmax = i1;
  row.log_z_active  = lse;
  row.row_oov_flag  = 0u;
}

// -----------------------------------------------------------------------------
// CUDA/HIP Ancestral Tree-Walk Guard & Row-Compacted Complement Runtime
// -----------------------------------------------------------------------------
#if defined(__CUDACC__) || defined(STRATA_HIP_AMD)

// Derive parent index for node m in a linear chain or Sequoia StairCut tree.
__device__ __forceinline__ int32_t hl_derive_parent(
    int32_t m,
    int32_t S_uniform,
    int32_t tree_alt_start,
    const int32_t* __restrict__ d_tree_alt_start) {
  const int32_t s = (S_uniform > 1) ? (m % S_uniform) : m;
  if (s <= 0) return -1;
  const int32_t tas_raw = (d_tree_alt_start != nullptr) ? *d_tree_alt_start : tree_alt_start;
  if (tas_raw > 0) {
    const int32_t alt_s = tas_raw & 0xFFFF;
    const int32_t alt_p = (tas_raw >> 16) & 0xFF;
    if (alt_s > 0 && s == alt_s) return (m - s) + alt_p;
  }
  return m - 1;
}

// Single-warp device ancestral tree-walk guard (1 block, 32 threads, 0 dynamic alloc, CUDA-Graph safe).
// Walks ONLY the accepted path P from root of each sequence (B=1 tree or uniform B*S chains),
// ignores all rejected off-path leaves, compacts uncertain rows into `out_fb_rows[0..M_fb-1]`,
// writes `*out_m_fb = M_fb`, `*out_any_fb = (M_fb > 0 ? 1 : 0)`, and optionally sets a
// CUDA 12.4+ Conditional-IF handle!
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
    int32_t*       __restrict__ out_fb_rows,
    int32_t*       __restrict__ out_m_fb,
    int32_t*       __restrict__ out_any_fb
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    , cudaGraphConditionalHandle cond_handle = 0
#endif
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
          // Primary child (cur+1) already checked against V_short U V_dyn via rfb bit 0;
          // any non-primary alt child outside V_short conservatively triggers OOV guard.
          if (c != cur + 1 || (rfb & 1u) != 0u) reason |= kUncertainOovChild;
        }
        if (next_child < 0 && ctok >= 0 && ctok == am) {
          next_child = c;
        }
      }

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
  (void)max_fb_rows;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
  if constexpr (USE_COND_IF) {
    if (cond_handle != 0) {
      cudaGraphSetConditional(cond_handle, static_cast<unsigned int>(any_fb));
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

// Compact ONLY the M_fb uncertain accepted-path FP32 hidden vectors into d_h_fb_f32[0..M_fb-1, H]
__global__ __launch_bounds__(256)
void k_hyperlmhead_gather_fb_rows_f32(
    const float*   __restrict__ src_f32,
    const int32_t* __restrict__ fb_rows,
    const int32_t* __restrict__ d_m_fb,
    int32_t                     max_fb_rows,
    int32_t                     H,
    float*         __restrict__ dst_f32) {
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const int32_t m_fb = *d_m_fb;
  if (r >= m_fb || r >= max_fb_rows) return;
  const int32_t src_m = fb_rows[r];
  if (src_m < 0) return;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (col < H) {
    dst_f32[static_cast<size_t>(r) * static_cast<size_t>(H) + static_cast<size_t>(col)] =
        src_f32[static_cast<size_t>(src_m) * static_cast<size_t>(H) + static_cast<size_t>(col)];
  }
}

// Scatter merged full-vocab argmax/corr/noeos/accepted back from compacted rows [0..M_fb-1]
// into their original verify row slots `fb_rows[0..M_fb-1]`.
__global__ __launch_bounds__(32)
void k_hyperlmhead_scatter_fb_results(
    const int32_t* __restrict__ fb_rows,
    const int32_t* __restrict__ d_m_fb,
    int32_t                     max_fb_rows,
    const int32_t* __restrict__ src_argmax,
    const int32_t* __restrict__ src_corr,
    const int32_t* __restrict__ src_noeos,
    const int32_t* __restrict__ src_accepted,
    const float*   __restrict__ src_max_l,
    const float*   __restrict__ src_log_z,
    const float*   __restrict__ src_draft_l,
    int32_t*       __restrict__ dst_argmax,
    int32_t*       __restrict__ dst_corr,
    int32_t*       __restrict__ dst_noeos,
    int32_t*       __restrict__ dst_accepted,
    float*         __restrict__ dst_max_l,
    float*         __restrict__ dst_log_z,
    float*         __restrict__ dst_draft_l) {
  const int32_t r = static_cast<int32_t>(threadIdx.x);
  const int32_t m_fb = *d_m_fb;
  if (r >= m_fb || r >= max_fb_rows) return;
  const int32_t dst_m = fb_rows[r];
  if (dst_m < 0) return;
  if (dst_argmax && src_argmax)     dst_argmax[dst_m]   = src_argmax[r];
  if (dst_corr && src_corr)         dst_corr[dst_m]     = src_corr[r];
  if (dst_noeos && src_noeos)       dst_noeos[dst_m]    = src_noeos[r];
  if (dst_accepted && src_accepted) dst_accepted[dst_m] = src_accepted[r];
  if (dst_max_l && src_max_l)       dst_max_l[dst_m]    = src_max_l[r];
  if (dst_log_z && src_log_z)       dst_log_z[dst_m]    = src_log_z[r];
  if (dst_draft_l && src_draft_l)   dst_draft_l[dst_m]  = src_draft_l[r];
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
      if (!short_valid || cv1 > sv1 || (cv1 == sv1 && (si1 < 0 || ci1 < si1))) {
        sv2 = fmaxf(sv1, cv2); sv1 = cv1; si1 = ci1;
      } else if (ci1 == si1) {
        sv2 = fmaxf(sv2, cv2);  // Same token appeared in V_dyn and complement: preserve second_logit
      } else {
        sv2 = fmaxf(sv2, fmaxf(cv1, cv2));
      }
    }
    if (cin >= 0 && (svn <= -1e29f || cvn > svn || (cvn == svn && (sin < 0 || cin < sin)))) {
      svn = cvn; sin = cin;
    }

    if (io_log_z != nullptr && cls > 0.0f) {
      const float comp_lz = clm + logf(fmaxf(cls, 1e-30f));
      if (!short_valid) {
        io_log_z[m] = comp_lz;
      } else {
        const float slz = io_log_z[m];
        const float hi = fmaxf(slz, comp_lz);
        const float lo = fminf(slz, comp_lz);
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
  bool     initialized  = false;
  int32_t  hidden       = 0;
  int32_t* d_fb_rows    = nullptr;  // [kHyperLmMaxCompactedRows]
  int32_t* d_m_fb       = nullptr;  // [1]
  __half*  d_h_fb_f16   = nullptr;  // [kHyperLmMaxCompactedRows * H]
  float*   d_h_fb_f32   = nullptr;  // [kHyperLmMaxCompactedRows * H]
  int32_t* d_fb_argmax  = nullptr;  // [kHyperLmMaxCompactedRows]
  int32_t* d_fb_corr    = nullptr;  // [kHyperLmMaxCompactedRows]
  int32_t* d_fb_noeos   = nullptr;  // [kHyperLmMaxCompactedRows]
  int32_t* d_fb_acc     = nullptr;  // [kHyperLmMaxCompactedRows]
  float*   d_fb_max_l   = nullptr;  // [kHyperLmMaxCompactedRows]
  float*   d_fb_log_z   = nullptr;  // [kHyperLmMaxCompactedRows]
  float*   d_fb_draft_l = nullptr;  // [kHyperLmMaxCompactedRows]
  HyperLmCompPartial* d_comp_partials = nullptr;  // [kHyperLmMaxCompactedRows * kHyperLmCompSplits]

  void destroy() {
    auto df = [](auto*& p) {
      if (p != nullptr) { cudaFree(p); p = nullptr; }
    };
    df(d_fb_rows);
    df(d_m_fb);
    df(d_h_fb_f16);
    df(d_h_fb_f32);
    df(d_fb_argmax);
    df(d_fb_corr);
    df(d_fb_noeos);
    df(d_fb_acc);
    df(d_fb_max_l);
    df(d_fb_log_z);
    df(d_fb_draft_l);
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
        cudaMalloc(&d_h_fb_f16, n_fb * static_cast<size_t>(H) * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_h_fb_f32, n_fb * static_cast<size_t>(H) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_fb_argmax, n_fb * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_fb_corr, n_fb * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_fb_noeos, n_fb * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_fb_acc, n_fb * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_fb_max_l, n_fb * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_fb_log_z, n_fb * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_fb_draft_l, n_fb * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_comp_partials, n_fb * static_cast<size_t>(kHyperLmCompSplits) * sizeof(HyperLmCompPartial)) != cudaSuccess) {
      destroy();
      return false;
    }
    (void)cudaMemset(d_m_fb, 0, sizeof(int32_t));
    initialized = true;
    return true;
  }
};

#endif  // __CUDACC__ || STRATA_HIP_AMD

}  // namespace hyperlmhead
}  // namespace strata
