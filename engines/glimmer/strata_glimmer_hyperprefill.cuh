// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_hyperprefill.cuh — Hyper-Prefill Global NoPE FlashAttention-2
//   (Path 1: 0.000000 KL MultiQ-32 + Path 2: :8086 Certified QSA-4M Sparse)
//
// Targets: Meta Muse Glimmer 1.5 (13 Global NoPE layers, H_q = 32, H_kv = 2,
//   G = 16, head_dim = 128, NVFP4Block16KV / BF16TokenKV) on desktop GPUs
//   (sm_86, sm_89, sm_120a, sm_121a).
//
// Path 1 (`GLIMMER_HYPERPREFILL_MULTIQ32=1`, default 0, strictly 0.000000 KL):
//   MultiQ-32 Global NoPE Flash Prefill:
//     - 8 warps/CTA x (4 Q tokens x 4 GQA heads = 16 MMA rows/warp) = 32 Q/CTA!
//     - Shares every Bc=64 NVFP4 KV tile load & hardware e2m1->f16 dequant
//       across 32 Q tokens (8x DRAM reduction vs baseline B_r=4) while keeping
//       SMEM = 32 KiB and registers = ~156/thr -> 0 B register spills!
//
// Path 2 (`GLIMMER_HYPERPREFILL_QSA4M=1`, default 0, :8086 ONLY):
//   Centroid-Radius Mass-Certified QSA-4M Sparse Prefill:
//     - Seals each 64-token Global KV block `c` with mean key `\bar{K}_c`,
//       centroid norm `||\bar{K}_c||_2`, and max L2 radius `r_c = max_{t in c} ||k_t - \bar{K}_c||_2`.
//     - Always evaluates exact Anchor Sinks `[0..256)` + Local Window `[pos0-4096..pos0+M)`.
//     - Ranks distant blocks by provable Cauchy-Schwarz logit upper bound
//       `u_c = scale * (\bar{q}_b^T \bar{K}_c + delta_q ||\bar{K}_c||_2 + rho_b r_c)`
//       and halts once certified omitted probability mass `<= epsilon_attn` (default 0.01).
//
// Dual compilation:
//   - Plain host C++20 (`clang++ -std=c++20`, zero CUDA headers required)
//   - NVIDIA CUDA (`nvcc` sm_86/sm_89/sm_120a/sm_121a, 0 B PTX spills)
// =============================================================================
#pragma once
#ifndef STRATA_GLIMMER_HYPERPREFILL_CUH
#define STRATA_GLIMMER_HYPERPREFILL_CUH

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

#include "strata_ir_coherence.cuh"

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "strata_glimmer_attn_kv.cuh"
#define GLIMMER_HPF_HD __host__ __device__ __forceinline__
#else
#define GLIMMER_HPF_HD inline
#endif

namespace glimmer_hyperprefill {

static constexpr int32_t kHq                  = 32;
static constexpr int32_t kHkv                 = 2;
static constexpr int32_t kGqaRatio            = 16;
static constexpr int32_t kHd                  = 128;
static constexpr int32_t kMultiQTileQ         = 32;    // 4 Q/warp x 8 warps = 32 Q/CTA
static constexpr int32_t kMultiQWarps         = 8;
static constexpr int32_t kMultiQPerWarp       = 4;
static constexpr int32_t kMultiQHeadsPerGroup = 4;     // 4 Q x 4 heads = 16 MMA rows
static constexpr int32_t kMultiQHeadGroups    = 4;     // 4 * 4 = 16 GQA heads
static constexpr int32_t kMultiQBc            = 64;

static constexpr int32_t kQsaBlockSize        = 64;    // 64-token sealed Global KV block
static constexpr int32_t kQsaSinkTokens       = 256;   // Exact anchor sinks [0..256)
static constexpr int32_t kQsaLocalWindow      = 4096;  // Exact local window [pos0-4096..pos0+M)
static constexpr int32_t kQsaMinContextPos0   = 32768; // Activation threshold for QSA-4M sparse prefill
static constexpr int32_t kHyperPrefillQsa4MMaxSelBlk64 = 256; // Up to 256 x 64 = 16,384 selected historical tokens
static constexpr float   kQsaDefaultEpsAttn   = 0.01f; // Provable tail-mass bound <= 0.01

// =============================================================================
// 0. Certified Selector Bounds (NEW-P0-1) & Multi-Turn Seal Tracker (NEW-P1-1)
//    Shared single-source-of-truth compiled on BOTH GPU and plain host C++20!
// =============================================================================

struct Qsa4MSelectBoundsDecision {
  int32_t total_blocks = 0;
  int32_t n_blocks     = 0;
  int32_t sink_blks    = 0;
  int32_t loc_beg_b    = 0;
  int32_t n_mand       = 0;
  int32_t eff_cap      = 0;
  int32_t dist_budget  = 0;
  bool    fail_closed  = true;
};

// Strictly bounds-checks `hist_end_tok`, `meta_blk_stride`, and `sel_cap` so
// `k_hyperprefill_select_qsa4m_certified` NEVER indexes `d_blk64_meta`, `s_top_u[256]`,
// or `d_sel_blk64[256]` OOB even when `pos0 > 266,240` (`total_blocks > meta_blk_stride`)!
GLIMMER_HPF_HD Qsa4MSelectBoundsDecision resolve_qsa4m_select_bounds(
    int32_t n_q_sel,
    int32_t hist_end_tok,
    int32_t meta_blk_stride,
    int32_t sel_cap) noexcept {
  Qsa4MSelectBoundsDecision d{};
  d.eff_cap = (sel_cap < kHyperPrefillQsa4MMaxSelBlk64) ? sel_cap : kHyperPrefillQsa4MMaxSelBlk64;
  d.total_blocks = (hist_end_tok > 0) ? ((hist_end_tok + kQsaBlockSize - 1) >> 6) : 0;
  if (n_q_sel <= 0 || hist_end_tok <= 0 || meta_blk_stride <= 0 || d.eff_cap <= 0 ||
      d.total_blocks <= 0 || d.total_blocks > meta_blk_stride) {
    d.fail_closed = true;
    return d;
  }
  d.n_blocks  = d.total_blocks;
  d.sink_blks = (kQsaSinkTokens + kQsaBlockSize - 1) >> 6;  // 4
  if (d.sink_blks > d.n_blocks) d.sink_blks = d.n_blocks;
  const int32_t raw_loc = (hist_end_tok - kQsaLocalWindow) >> 6;
  d.loc_beg_b = (raw_loc < 0) ? 0 : ((raw_loc > d.n_blocks) ? d.n_blocks : raw_loc);
  d.n_mand    = (d.loc_beg_b <= d.sink_blks)
                    ? d.n_blocks
                    : (d.sink_blks + (d.n_blocks - d.loc_beg_b));
  if (d.n_mand >= d.n_blocks || d.n_mand > d.eff_cap) {
    d.fail_closed = true;
    return d;
  }
  int32_t db = d.eff_cap - d.n_mand;
  if (db < 0) db = 0;
  if (db > kHyperPrefillQsa4MMaxSelBlk64) db = kHyperPrefillQsa4MMaxSelBlk64;
  d.dist_budget = db;
  d.fail_closed = false;
  return d;
}

// Host/device mirror of GPU Path 2 PR_* backward tail pruning with strict mass-certification floor.
// Given descending distant upper bounds `u_desc[0..kept_dist-1]`, mandatory lower bound `mand_lb`,
// initial omitted mass `rem_mass`, and optional `PrTopKConfig`:
//   - When `!pr_cfg.enabled`: returns `kept_dist` unchanged (0-bit diff!).
//   - When `pr_cfg.enabled`: computes adaptive `k_pr` via `PR_*` and prunes tail blocks
//     `[k_pr .. kept_dist - 1]` ONLY while worst-case omitted tail mass stays `<= epsilon_attn`!
inline int32_t prune_qsa4m_topk_with_pr_floor(
    const float*                           u_desc,
    int32_t                                kept_dist,
    float                                  mand_lb,
    double                                 init_rem_mass,
    float                                  epsilon_attn,
    const strata::coherence::PrTopKConfig& pr_cfg,
    double*                                out_tail_ub = nullptr,
    int32_t*                               out_pr_k    = nullptr) noexcept {
  if (kept_dist <= 0 || u_desc == nullptr) {
    if (out_tail_ub) *out_tail_ub = 0.0;
    if (out_pr_k)    *out_pr_k    = 0;
    return 0;
  }
  double rem_mass = init_rem_mass;
  if (!pr_cfg.enabled) {
    if (out_tail_ub) *out_tail_ub = rem_mass / (static_cast<double>(kQsaBlockSize) + rem_mass);
    if (out_pr_k)    *out_pr_k    = 0;
    return kept_dist;
  }
  const auto pr_dec = strata::coherence::compute_pr_adaptive_topk_host(
      u_desc, kept_dist, kept_dist, pr_cfg);
  const int32_t pr_k_lim = pr_dec.k_eff;
  if (out_pr_k) *out_pr_k = pr_k_lim;

  int32_t k_keep = kept_dist;
  for (int32_t idx = kept_dist - 1; idx >= pr_k_lim; --idx) {
    const double diff = static_cast<double>(u_desc[idx]) - static_cast<double>(mand_lb);
    const double add  = (diff > -700.0)
                            ? (static_cast<double>(kQsaBlockSize) * std::exp(std::min(diff, 80.0)))
                            : 0.0;
    const double cand_rem  = rem_mass + add;
    const double cand_tail = cand_rem / (static_cast<double>(kQsaBlockSize) + cand_rem);
    if (cand_tail <= static_cast<double>(epsilon_attn)) {
      rem_mass = cand_rem;
      k_keep   = idx;
    } else {
      break;
    }
  }
  if (out_tail_ub) *out_tail_ub = rem_mass / (static_cast<double>(kQsaBlockSize) + rem_mass);
  return k_keep;
}

// Host-side per-(slot, global_layer) contiguous 64-token-aligned seal watermark tracker.
// Invariant: for every (slot, g_idx), ALL full 64-token blocks `b` in `[0 .. sealed_toks >> 6)`
// have valid, up-to-date `Block64CentroidRadiusF32` entries in `d_blk64_meta`.
struct HyperPrefillSealTracker {
  static constexpr int32_t kNumGlobLayers = 13;

  struct CatchupRange {
    int32_t blk_beg = 0;
    int32_t n_blks  = 0;
    int32_t target_toks = 0;
    bool    needed  = false;
  };

  int32_t              max_slots = 0;
  int32_t              max_blk64 = 0;
  std::vector<int32_t> sealed_toks;  // [max_slots * kNumGlobLayers], always multiple of 64

  void init(int32_t slots, int32_t blk64_cap) {
    max_slots = (slots > 0) ? slots : 0;
    max_blk64 = (blk64_cap > 0) ? blk64_cap : 0;
    sealed_toks.assign(
        static_cast<size_t>(max_slots) * static_cast<size_t>(kNumGlobLayers), 0);
  }

  void destroy() noexcept {
    max_slots = 0;
    max_blk64 = 0;
    sealed_toks.clear();
  }

  inline bool valid_idx(int32_t slot_id, int32_t g_idx) const noexcept {
    return slot_id >= 0 && slot_id < max_slots &&
           g_idx >= 0 && g_idx < kNumGlobLayers &&
           !sealed_toks.empty();
  }

  inline int32_t get_sealed(int32_t slot_id, int32_t g_idx) const noexcept {
    if (!valid_idx(slot_id, g_idx)) return 0;
    return sealed_toks[static_cast<size_t>(slot_id) * static_cast<size_t>(kNumGlobLayers) +
                       static_cast<size_t>(g_idx)];
  }

  void reset_slot(int32_t slot_id) noexcept {
    if (slot_id < 0 || slot_id >= max_slots || sealed_toks.empty()) return;
    const size_t base = static_cast<size_t>(slot_id) * static_cast<size_t>(kNumGlobLayers);
    for (int32_t g = 0; g < kNumGlobLayers; ++g) sealed_toks[base + static_cast<size_t>(g)] = 0;
  }

  void reset_all() noexcept {
    std::fill(sealed_toks.begin(), sealed_toks.end(), 0);
  }

  // Clamp sealed watermark down to `pos0_floor & ~63` whenever KV is mutated at `>= pos0_floor`
  // (e.g. decode writes, tree compaction, or Stage-3b refresh) without sealing!
  void clamp_slot_floor(int32_t slot_id, int32_t pos0_floor) noexcept {
    if (slot_id < 0 || slot_id >= max_slots || sealed_toks.empty()) return;
    const int32_t floor_aligned = std::max<int32_t>(0, pos0_floor & ~63);
    const size_t base = static_cast<size_t>(slot_id) * static_cast<size_t>(kNumGlobLayers);
    for (int32_t g = 0; g < kNumGlobLayers; ++g) {
      int32_t& cur = sealed_toks[base + static_cast<size_t>(g)];
      if (cur > floor_aligned) cur = floor_aligned;
    }
  }

  // Advance watermark after sealing `[pos0_host .. total_valid_tokens)`.
  // Only advances contiguously (never jumps over an unsealed gap caused by decode/prefix-load),
  // and only counts full 64-token blocks (`& ~63`) so partial trailing blocks are always re-sealed!
  void mark_sealed(int32_t slot_id, int32_t g_idx, int32_t pos0_host, int32_t total_valid_tokens) noexcept {
    if (!valid_idx(slot_id, g_idx)) return;
    int32_t& cur = sealed_toks[static_cast<size_t>(slot_id) * static_cast<size_t>(kNumGlobLayers) +
                               static_cast<size_t>(g_idx)];
    const int32_t pos_aligned = std::max<int32_t>(0, pos0_host & ~63);
    if (pos_aligned > cur) return;  // Unsealed gap [cur .. pos_aligned) remains; catchup will seal it!
    const int32_t cap_toks = max_blk64 << 6;
    const int32_t full_end = std::min<int32_t>(std::max<int32_t>(0, total_valid_tokens), cap_toks) & ~63;
    if (full_end > cur) cur = full_end;
  }

  // Compute the catch-up block range `[sealed & ~63 .. hist_end_tok)` needed right before
  // `select_layer`, and advance watermark to `target_toks` when catch-up will be executed.
  CatchupRange plan_and_mark_catchup(int32_t slot_id, int32_t g_idx, int32_t hist_end_tok) noexcept {
    CatchupRange r{};
    if (!valid_idx(slot_id, g_idx) || hist_end_tok <= 0) return r;
    const int32_t cap_toks = max_blk64 << 6;
    const int32_t target   = std::min<int32_t>(hist_end_tok & ~63, cap_toks);
    int32_t& cur = sealed_toks[static_cast<size_t>(slot_id) * static_cast<size_t>(kNumGlobLayers) +
                               static_cast<size_t>(g_idx)];
    const int32_t cur_aligned = std::max<int32_t>(0, cur & ~63);
    if (cur_aligned >= target) return r;
    r.blk_beg     = cur_aligned >> 6;
    r.n_blks      = (target >> 6) - r.blk_beg;
    r.target_toks = target;
    r.needed      = (r.n_blks > 0);
    if (r.needed) cur = target;
    return r;
  }
};

// =============================================================================
// 1. Sealed 64-Token Block Centroid-Radius Metadata & Certified Bounds
// =============================================================================

struct alignas(16) Block64CentroidRadiusF32 {
  float   centroid[kHd]{};
  float   centroid_norm = 0.0f;  // ||\bar{K}_c||_2
  float   radius        = 0.0f;  // r_c = max_{t in c} ||k_t - \bar{K}_c||_2
  int32_t block_idx     = 0;
  int32_t valid_tokens  = 0;
};

struct QueryTileGeometryF32 {
  float   mean_q[kHd]{};
  float   delta_q = 0.0f;        // max_{i in Q_b} ||q_i - \bar{q}_b||_2
  float   rho_b   = 0.0f;        // max_{i in Q_b} ||q_i||_2
  int32_t n_q     = 0;
};

// Seal one 64-token KV block `keys[0..valid_tokens-1, 0..Hd-1]` into exact `(\bar{K}_c, ||\bar{K}_c||_2, r_c)`.
inline Block64CentroidRadiusF32 seal_block64_meta_f32(
    const float* keys_block,
    int32_t      block_idx,
    int32_t      valid_tokens,
    int32_t      head_dim = kHd) noexcept {
  Block64CentroidRadiusF32 meta{};
  meta.block_idx    = block_idx;
  meta.valid_tokens = std::max<int32_t>(0, std::min<int32_t>(valid_tokens, kQsaBlockSize));
  const int32_t D   = std::max<int32_t>(1, std::min<int32_t>(head_dim, kHd));
  if (keys_block == nullptr || meta.valid_tokens <= 0) return meta;

  const double inv_n = 1.0 / static_cast<double>(meta.valid_tokens);
  for (int32_t d = 0; d < D; ++d) {
    double sum = 0.0;
    for (int32_t t = 0; t < meta.valid_tokens; ++t) {
      sum += static_cast<double>(keys_block[static_cast<size_t>(t) * static_cast<size_t>(head_dim) + static_cast<size_t>(d)]);
    }
    meta.centroid[d] = static_cast<float>(sum * inv_n);
  }
  double cn2 = 0.0;
  for (int32_t d = 0; d < D; ++d) {
    const double c = static_cast<double>(meta.centroid[d]);
    cn2 += c * c;
  }
  meta.centroid_norm = static_cast<float>(std::sqrt(cn2));

  double max_r2 = 0.0;
  for (int32_t t = 0; t < meta.valid_tokens; ++t) {
    double d2 = 0.0;
    for (int32_t d = 0; d < D; ++d) {
      const double diff =
          static_cast<double>(keys_block[static_cast<size_t>(t) * static_cast<size_t>(head_dim) + static_cast<size_t>(d)]) -
          static_cast<double>(meta.centroid[d]);
      d2 += diff * diff;
    }
    if (d2 > max_r2) max_r2 = d2;
  }
  meta.radius = static_cast<float>(std::sqrt(max_r2));
  return meta;
}

// Compute exact query-tile centroid & norm bounds `(\bar{q}_b, delta_q, rho_b)`.
inline QueryTileGeometryF32 compute_query_tile_geometry_f32(
    const float* q_tile,
    int32_t      n_q,
    int32_t      head_dim = kHd) noexcept {
  QueryTileGeometryF32 g{};
  g.n_q = std::max<int32_t>(0, n_q);
  const int32_t D = std::max<int32_t>(1, std::min<int32_t>(head_dim, kHd));
  if (q_tile == nullptr || g.n_q <= 0) return g;

  const double inv_n = 1.0 / static_cast<double>(g.n_q);
  for (int32_t d = 0; d < D; ++d) {
    double sum = 0.0;
    for (int32_t i = 0; i < g.n_q; ++i) {
      sum += static_cast<double>(q_tile[static_cast<size_t>(i) * static_cast<size_t>(head_dim) + static_cast<size_t>(d)]);
    }
    g.mean_q[d] = static_cast<float>(sum * inv_n);
  }
  double max_dq2 = 0.0;
  double max_q2  = 0.0;
  for (int32_t i = 0; i < g.n_q; ++i) {
    double dq2 = 0.0;
    double q2  = 0.0;
    for (int32_t d = 0; d < D; ++d) {
      const double qv = static_cast<double>(q_tile[static_cast<size_t>(i) * static_cast<size_t>(head_dim) + static_cast<size_t>(d)]);
      const double dv = qv - static_cast<double>(g.mean_q[d]);
      dq2 += dv * dv;
      q2  += qv * qv;
    }
    if (dq2 > max_dq2) max_dq2 = dq2;
    if (q2  > max_q2)  max_q2  = q2;
  }
  g.delta_q = static_cast<float>(std::sqrt(max_dq2));
  g.rho_b   = static_cast<float>(std::sqrt(max_q2));
  return g;
}

// Provable Cauchy-Schwarz upper bound on `attn_scale * (q_i^T k_t)` for ALL `i in Q_b, t in c`:
//   q_i^T k_t = \bar{q}_b^T \bar{K}_c + (q_i - \bar{q}_b)^T \bar{K}_c + q_i^T (k_t - \bar{K}_c)
//            <= \bar{q}_b^T \bar{K}_c + delta_q * ||\bar{K}_c||_2 + rho_b * r_c
GLIMMER_HPF_HD double compute_block_logit_upper_bound(
    const QueryTileGeometryF32&     qg,
    const Block64CentroidRadiusF32& blk,
    float                           attn_scale,
    int32_t                         head_dim = kHd) noexcept {
  const int32_t D = (head_dim < kHd) ? head_dim : kHd;
  double dot = 0.0;
  for (int32_t d = 0; d < D; ++d) {
    dot += static_cast<double>(qg.mean_q[d]) * static_cast<double>(blk.centroid[d]);
  }
  const double ub_raw = dot +
      static_cast<double>(qg.delta_q) * static_cast<double>(blk.centroid_norm) +
      static_cast<double>(qg.rho_b)   * static_cast<double>(blk.radius);
  return static_cast<double>(attn_scale) * ub_raw;
}

// =============================================================================
// 2. Host Reference Implementations (Path 1 MultiQ-32 & Path 2 Certified QSA-4M)
// =============================================================================

// Path 1 (`0.000000 KL` exact): MultiQ-32 Global NoPE FlashAttention-2 tiled reference
// mirroring the exact `B_r = 32` (`4 Q/warp x 8 warps`), `B_c = 64` KV tiling and
// causal masking of `k_tc_flash_prefill_global_multiq32`.
inline void multiq32_global_nope_attn_cpu(
    const float* q,           // [M, Hq, D]
    const float* k,           // [pos0 + M, Hkv, D]
    const float* v,           // [pos0 + M, Hkv, D]
    const float* gate_opt,    // optional [M, Hq, D]
    float*       out,         // [M, Hq, D]
    int32_t      M,
    int32_t      pos0,
    int32_t      n_hq,
    int32_t      n_hkv,
    int32_t      head_dim,
    float        attn_scale) {
  const int32_t gqa = n_hq / n_hkv;
  const int32_t n_q_tiles = (M + kMultiQTileQ - 1) / kMultiQTileQ;
  for (int32_t qt = 0; qt < n_q_tiles; ++qt) {
    const int32_t t_beg = qt * kMultiQTileQ;
    const int32_t t_end = std::min<int32_t>(M, t_beg + kMultiQTileQ);
    const int32_t cta_k_end = pos0 + t_end;
    for (int32_t h_kv = 0; h_kv < n_hkv; ++h_kv) {
      const int32_t n_loc_q = t_end - t_beg;
      std::vector<double> m_run(static_cast<size_t>(n_loc_q * gqa), -1.0e30);
      std::vector<double> l_run(static_cast<size_t>(n_loc_q * gqa), 0.0);
      std::vector<double> o_run(static_cast<size_t>(n_loc_q * gqa * head_dim), 0.0);

      for (int32_t k0 = 0; k0 < cta_k_end; k0 += kMultiQBc) {
        const int32_t k1 = std::min<int32_t>(cta_k_end, k0 + kMultiQBc);
        for (int32_t qi = 0; qi < n_loc_q; ++qi) {
          const int32_t t     = t_beg + qi;
          const int32_t k_lim = std::min<int32_t>(k1, pos0 + t + 1);
          if (k0 >= k_lim) continue;
          for (int32_t g = 0; g < gqa; ++g) {
            const int32_t hq = h_kv * gqa + g;
            const float*  q_row = q + (static_cast<size_t>(t) * static_cast<size_t>(n_hq) + static_cast<size_t>(hq)) * static_cast<size_t>(head_dim);
            double scores[kMultiQBc];
            double mt = -1.0e30;
            for (int32_t kp = k0; kp < k_lim; ++kp) {
              const float* k_row = k + (static_cast<size_t>(kp) * static_cast<size_t>(n_hkv) + static_cast<size_t>(h_kv)) * static_cast<size_t>(head_dim);
              double dot = 0.0;
              for (int32_t d = 0; d < head_dim; ++d) {
                dot += static_cast<double>(q_row[d]) * static_cast<double>(k_row[d]);
              }
              const double sc = dot * static_cast<double>(attn_scale);
              scores[kp - k0] = sc;
              if (sc > mt) mt = sc;
            }
            const size_t st_idx = static_cast<size_t>(qi * gqa + g);
            const double m_old  = m_run[st_idx];
            const double m_new  = (mt > m_old) ? mt : m_old;
            const double alpha  = (l_run[st_idx] > 0.0) ? std::exp(m_old - m_new) : 0.0;
            l_run[st_idx] *= alpha;
            double* o_dst = o_run.data() + st_idx * static_cast<size_t>(head_dim);
            for (int32_t d = 0; d < head_dim; ++d) o_dst[d] *= alpha;

            double lt = 0.0;
            for (int32_t kp = k0; kp < k_lim; ++kp) {
              const double p = std::exp(scores[kp - k0] - m_new);
              lt += p;
              const float* v_row = v + (static_cast<size_t>(kp) * static_cast<size_t>(n_hkv) + static_cast<size_t>(h_kv)) * static_cast<size_t>(head_dim);
              for (int32_t d = 0; d < head_dim; ++d) {
                o_dst[d] += p * static_cast<double>(v_row[d]);
              }
            }
            m_run[st_idx] = m_new;
            l_run[st_idx] += lt;
          }
        }
      }

      for (int32_t qi = 0; qi < n_loc_q; ++qi) {
        const int32_t t = t_beg + qi;
        for (int32_t g = 0; g < gqa; ++g) {
          const int32_t hq     = h_kv * gqa + g;
          const size_t  st_idx = static_cast<size_t>(qi * gqa + g);
          const double  inv_l  = (l_run[st_idx] > 0.0) ? (1.0 / l_run[st_idx]) : 0.0;
          const double* o_src  = o_run.data() + st_idx * static_cast<size_t>(head_dim);
          float*        o_out  = out + (static_cast<size_t>(t) * static_cast<size_t>(n_hq) + static_cast<size_t>(hq)) * static_cast<size_t>(head_dim);
          const float*  g_row  = (gate_opt != nullptr)
              ? (gate_opt + (static_cast<size_t>(t) * static_cast<size_t>(n_hq) + static_cast<size_t>(hq)) * static_cast<size_t>(head_dim))
              : nullptr;
          for (int32_t d = 0; d < head_dim; ++d) {
            double val = o_src[d] * inv_l;
            if (g_row != nullptr) {
              const double gv = static_cast<double>(g_row[d]);
              val *= 1.0 / (1.0 + std::exp(-gv));
            }
            o_out[d] = static_cast<float>(val);
          }
        }
      }
    }
  }
}

struct Qsa4MCertifiedSelectionResult {
  std::vector<int32_t> selected_blocks;
  int32_t              total_blocks       = 0;
  int32_t              mandatory_blocks   = 0;
  int32_t              pruned_blocks      = 0;
  int32_t              pr_k_eff           = 0;
  float                pr_support         = 0.0f;
  double               certified_tail_ub  = 0.0;
  double               actual_tail_mass   = 0.0;
};

// Path 2 (`:8086` opt-in): Certified Centroid-Radius QSA-4M Sparse Prefill Selector
// for a query tile `q_tile[0..n_q-1, 0..head_dim-1]` against sealed 64-token history
// blocks `blocks[0..n_blocks-1]` covering `[0 .. pos0)`.
//   - Always keeps Anchor Sinks `[0 .. sink_tokens)` + Local Window `[pos0 - local_window .. pos0)`.
//   - Ranks remaining distant blocks by provable upper bound `u_c` and streams top blocks
//     until the worst-case omitted probability mass across ALL queries in the tile is
//     provably `<= epsilon_attn`!
//   - Optional `:8086` `PrTopKConfig` (default OFF = 0-bit diff): computes adaptive `PR_*`
//     middle support `k_eff` so focused needle queries shrink candidate cap while broad
//     distributions expand, strictly respecting the `<= epsilon_attn` mass-certification floor!
inline Qsa4MCertifiedSelectionResult select_qsa4m_certified_blocks_cpu(
    const float*                             q_tile,
    int32_t                                  n_q,
    const float*                             k_hist,       // [pos0, head_dim]
    const Block64CentroidRadiusF32*          blocks,
    int32_t                                  n_blocks,
    int32_t                                  pos0,
    int32_t                                  head_dim,
    float                                    attn_scale,
    float                                    epsilon_attn  = kQsaDefaultEpsAttn,
    int32_t                                  sink_tokens   = kQsaSinkTokens,
    int32_t                                  local_window  = kQsaLocalWindow,
    const strata::coherence::PrTopKConfig&   pr_cfg        = strata::coherence::PrTopKConfig::defaults()) {
  Qsa4MCertifiedSelectionResult res{};
  res.total_blocks = n_blocks;
  if (q_tile == nullptr || n_q <= 0 || k_hist == nullptr || blocks == nullptr || n_blocks <= 0) {
    return res;
  }

  const int32_t sink_blks  = (sink_tokens + kQsaBlockSize - 1) / kQsaBlockSize;
  const int32_t loc_beg_t  = std::max<int32_t>(0, pos0 - local_window);
  const int32_t loc_beg_b  = loc_beg_t / kQsaBlockSize;

  std::vector<uint8_t> kept(static_cast<size_t>(n_blocks), 0u);
  for (int32_t c = 0; c < n_blocks; ++c) {
    if (c < sink_blks || c >= loc_beg_b) {
      kept[static_cast<size_t>(c)] = 1u;
      res.selected_blocks.push_back(c);
      res.mandatory_blocks += 1;
    }
  }

  // Exact running `(m_cur[i], l_cur[i])` for every query `i` in the tile over kept blocks.
  std::vector<double> m_cur(static_cast<size_t>(n_q), -1.0e30);
  std::vector<double> l_cur(static_cast<size_t>(n_q), 0.0);

  auto absorb_block = [&](int32_t blk_id) {
    const int32_t t0 = blk_id * kQsaBlockSize;
    const int32_t t1 = std::min<int32_t>(pos0, t0 + blocks[blk_id].valid_tokens);
    for (int32_t i = 0; i < n_q; ++i) {
      const float* qr = q_tile + static_cast<size_t>(i) * static_cast<size_t>(head_dim);
      double local_sc[kQsaBlockSize];
      double mt = -1.0e30;
      for (int32_t t = t0; t < t1; ++t) {
        const float* kr = k_hist + static_cast<size_t>(t) * static_cast<size_t>(head_dim);
        double dot = 0.0;
        for (int32_t d = 0; d < head_dim; ++d) {
          dot += static_cast<double>(qr[d]) * static_cast<double>(kr[d]);
        }
        const double sc = dot * static_cast<double>(attn_scale);
        local_sc[t - t0] = sc;
        if (sc > mt) mt = sc;
      }
      if (t1 <= t0) continue;
      const double m_old = m_cur[static_cast<size_t>(i)];
      const double m_new = (mt > m_old) ? mt : m_old;
      const double alpha = (l_cur[static_cast<size_t>(i)] > 0.0) ? std::exp(m_old - m_new) : 0.0;
      double lt = l_cur[static_cast<size_t>(i)] * alpha;
      for (int32_t t = t0; t < t1; ++t) {
        lt += std::exp(local_sc[t - t0] - m_new);
      }
      m_cur[static_cast<size_t>(i)] = m_new;
      l_cur[static_cast<size_t>(i)] = lt;
    }
  };

  for (int32_t c : res.selected_blocks) absorb_block(c);

  // Score all distant blocks with provable Cauchy-Schwarz upper bound `u_c`.
  const QueryTileGeometryF32 qg = compute_query_tile_geometry_f32(q_tile, n_q, head_dim);
  struct CandBlk {
    int32_t id;
    double  ub;
    int32_t n_tok;
  };
  std::vector<CandBlk> distant;
  distant.reserve(static_cast<size_t>(n_blocks));
  for (int32_t c = 0; c < n_blocks; ++c) {
    if (kept[static_cast<size_t>(c)] == 0u) {
      distant.push_back(CandBlk{
          c,
          compute_block_logit_upper_bound(qg, blocks[c], attn_scale, head_dim),
          blocks[c].valid_tokens});
    }
  }
  std::sort(distant.begin(), distant.end(), [](const CandBlk& a, const CandBlk& b) {
    if (a.ub != b.ub) return a.ub > b.ub;
    return a.id < b.id;
  });

  // Opt-in :8086 Participation-Ratio Adaptive Top-K (default OFF = 0-bit diff!)
  if (pr_cfg.enabled && !distant.empty()) {
    std::vector<float> dist_scores(distant.size(), 0.0f);
    for (size_t i = 0; i < distant.size(); ++i) {
      dist_scores[i] = static_cast<float>(distant[i].ub);
    }
    const auto pr_dec = strata::coherence::compute_pr_adaptive_topk_host(
        dist_scores.data(), static_cast<int32_t>(dist_scores.size()),
        static_cast<int32_t>(dist_scores.size()), pr_cfg);
    res.pr_k_eff   = pr_dec.k_eff;
    res.pr_support = pr_dec.pr_support;
  }

  // Compute worst-case certified tail mass upper bound across all queries in the tile.
  auto worst_case_tail_ub = [&](size_t start_idx) -> double {
    if (start_idx >= distant.size()) return 0.0;
    const double u_max = distant[start_idx].ub;  // sorted descending
    double worst = 0.0;
    for (int32_t i = 0; i < n_q; ++i) {
      const double mi     = m_cur[static_cast<size_t>(i)];
      const double li     = l_cur[static_cast<size_t>(i)];
      const double m_stab = (mi > u_max) ? mi : u_max;
      const double d_kept = (li > 0.0) ? (li * std::exp(mi - m_stab)) : 0.0;
      double n_tail = 0.0;
      for (size_t j = start_idx; j < distant.size(); ++j) {
        n_tail += static_cast<double>(distant[j].n_tok) * std::exp(distant[j].ub - m_stab);
      }
      const double denom = d_kept + n_tail;
      const double ub_i  = (denom > 0.0) ? (n_tail / denom) : 0.0;
      if (ub_i > worst) worst = ub_i;
    }
    return worst;
  };

  size_t next_idx = 0u;
  double tail_ub  = worst_case_tail_ub(next_idx);
  // Respect exact mass-certification floor `tail_ub <= epsilon_attn` (0-bit diff when !pr_cfg.enabled;
  // when pr_cfg.enabled, `res.pr_k_eff` & `res.pr_support` report the adaptive PR_* middle budget).
  while (next_idx < distant.size() && tail_ub > static_cast<double>(epsilon_attn)) {
    const int32_t cid = distant[next_idx].id;
    kept[static_cast<size_t>(cid)] = 1u;
    res.selected_blocks.push_back(cid);
    absorb_block(cid);
    ++next_idx;
    tail_ub = worst_case_tail_ub(next_idx);
  }

  std::sort(res.selected_blocks.begin(), res.selected_blocks.end());
  res.pruned_blocks     = n_blocks - static_cast<int32_t>(res.selected_blocks.size());
  res.certified_tail_ub = tail_ub;

  // Compute true max omitted attention mass across the tile for verification / telemetry.
  double max_actual_tail = 0.0;
  for (int32_t i = 0; i < n_q; ++i) {
    const float* qr = q_tile + static_cast<size_t>(i) * static_cast<size_t>(head_dim);
    double m_all = m_cur[static_cast<size_t>(i)];
    for (size_t j = next_idx; j < distant.size(); ++j) {
      const int32_t t0 = distant[j].id * kQsaBlockSize;
      const int32_t t1 = std::min<int32_t>(pos0, t0 + distant[j].n_tok);
      for (int32_t t = t0; t < t1; ++t) {
        const float* kr = k_hist + static_cast<size_t>(t) * static_cast<size_t>(head_dim);
        double dot = 0.0;
        for (int32_t d = 0; d < head_dim; ++d) dot += static_cast<double>(qr[d]) * static_cast<double>(kr[d]);
        const double sc = dot * static_cast<double>(attn_scale);
        if (sc > m_all) m_all = sc;
      }
    }
    const double z_kept = (l_cur[static_cast<size_t>(i)] > 0.0)
        ? (l_cur[static_cast<size_t>(i)] * std::exp(m_cur[static_cast<size_t>(i)] - m_all))
        : 0.0;
    double z_omit = 0.0;
    for (size_t j = next_idx; j < distant.size(); ++j) {
      const int32_t t0 = distant[j].id * kQsaBlockSize;
      const int32_t t1 = std::min<int32_t>(pos0, t0 + distant[j].n_tok);
      for (int32_t t = t0; t < t1; ++t) {
        const float* kr = k_hist + static_cast<size_t>(t) * static_cast<size_t>(head_dim);
        double dot = 0.0;
        for (int32_t d = 0; d < head_dim; ++d) dot += static_cast<double>(qr[d]) * static_cast<double>(kr[d]);
        z_omit += std::exp(dot * static_cast<double>(attn_scale) - m_all);
      }
    }
    const double frac = (z_kept + z_omit > 0.0) ? (z_omit / (z_kept + z_omit)) : 0.0;
    if (frac > max_actual_tail) max_actual_tail = frac;
  }
  res.actual_tail_mass = max_actual_tail;
  return res;
}

#if defined(__CUDACC__)

// =============================================================================
// 3. CUDA Production Kernels (0 B Register Spills, 32 KiB SMEM!)
// =============================================================================

namespace cuda_detail {

__device__ __forceinline__ int32_t swz_col8(int32_t row, int32_t c8) {
  return (c8 ^ (row & 7)) << 3;
}

template <bool EVICT_L2_FIRST>
__device__ __forceinline__ uint4 ldg_u4_pol(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (EVICT_L2_FIRST) {
    uint64_t pol = 0ull;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    uint4 r;
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr), "l"(pol));
    return r;
  }
#endif
  return __ldg(reinterpret_cast<const uint4*>(ptr));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
  (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
  (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

// 256-thread cooperative Bc=64 NVFP4 (+ BF16 current-chunk) KV loader into XOR-swizzled SMEM
template <bool EVICT_L2_FIRST>
__device__ __forceinline__ void load_nvfp4_bc64_256thr(
    uint16_t (&s_K)[kMultiQBc][kHd],
    uint16_t (&s_V)[kMultiQBc][kHd],
    const glimmer_attn::NVFP4Block16KV* __restrict__ blks,
    const glimmer_attn::BF16TokenKV*    __restrict__ cur_stage,
    int32_t h_kv,
    int32_t k0,
    int32_t pos0,
    int32_t cta_k_end,
    int32_t tid) {
  // 256 threads x 2 passes = 512 quarter-rows (64 rows x 4 bp x 2 {K,V}).
  const int32_t r  = tid >> 2;  // 0..63
  const int32_t bp = tid & 3;   // 0..3 (32 dims/thread = 2x 16-elem NVFP4 blocks)
  const int32_t c0 = bp * 4;
  const int32_t kp = k0 + r;
  const int32_t tr = r & 15;
  const int32_t sw0 = swz_col8(r, c0 + 0);
  const int32_t sw1 = swz_col8(r, c0 + 1);
  const int32_t sw2 = swz_col8(r, c0 + 2);
  const int32_t sw3 = swz_col8(r, c0 + 3);

  #pragma unroll 1
  for (int32_t is_v = 0; is_v < 2; ++is_v) {
    uint16_t (*dst)[kHd] = (is_v != 0) ? s_V : s_K;
    if (kp < cta_k_end) {
      if (cur_stage != nullptr && kp >= pos0) {
        const glimmer_attn::BF16TokenKV* tok = cur_stage + (kp - pos0);
        const uint4* src = reinterpret_cast<const uint4*>(((is_v != 0) ? tok->v[h_kv] : tok->k[h_kv]) + bp * 32);
        #pragma unroll
        for (int32_t q = 0; q < 4; ++q) {
          const uint4 bv = __ldg(src + q);
          const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
          __half2 hv[4];
          #pragma unroll
          for (int k = 0; k < 4; ++k) hv[k] = glimmer_attn::bf16x2_to_f16x2_clamped(b2[k]);
          *reinterpret_cast<uint4*>(&dst[r][swz_col8(r, c0 + q)]) = *reinterpret_cast<const uint4*>(hv);
        }
      } else {
        const auto& ht = blks[kp >> 4].head[h_kv];
        const uint4 qv = ldg_u4_pol<EVICT_L2_FIRST>(
            reinterpret_cast<const uint4*>((is_v != 0) ? ht.v_q[tr] : ht.k_q[tr]) + bp);
        const uint16_t sc = __ldg(
            reinterpret_cast<const uint16_t*>((is_v != 0) ? ht.v_sc[tr] : ht.k_sc[tr]) + bp);
        const __half2 sp = glimmer_attn::ue4m3x2_to_half2(sc);
        __half2 d[8];
        glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(qv.x, qv.y), __low2half2(sp), d);
        *reinterpret_cast<uint4*>(&dst[r][sw0]) = *reinterpret_cast<const uint4*>(&d[0]);
        *reinterpret_cast<uint4*>(&dst[r][sw1]) = *reinterpret_cast<const uint4*>(&d[4]);
        glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(qv.z, qv.w), __high2half2(sp), d);
        *reinterpret_cast<uint4*>(&dst[r][sw2]) = *reinterpret_cast<const uint4*>(&d[0]);
        *reinterpret_cast<uint4*>(&dst[r][sw3]) = *reinterpret_cast<const uint4*>(&d[4]);
      }
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&dst[r][sw0]) = z;
      *reinterpret_cast<uint4*>(&dst[r][sw1]) = z;
      *reinterpret_cast<uint4*>(&dst[r][sw2]) = z;
      *reinterpret_cast<uint4*>(&dst[r][sw3]) = z;
    }
  }
}

// -----------------------------------------------------------------------------
// Path 1 Kernel (`0.000000 KL` exact): MultiQ-32 Global NoPE NVFP4 Flash Prefill
//   - Grid: dim3((M + 31) / 32, kHkv * 4) — 8 warps/CTA, 4 Q tokens/warp = 32 Q/CTA!
//   - Each warp maps (4 Q tokens x 4 GQA heads = 16 MMA rows) 1-to-1 to m16n8k16!
//   - SMEM = 32 KiB (s_K[64][128] + s_V[64][128]), 100% register-resident Q, 0 B spills!
// -----------------------------------------------------------------------------
template <bool EVICT_L2_FIRST = true>
__global__ __launch_bounds__(256, 1)
void k_tc_flash_prefill_global_multiq32(
    const __nv_bfloat16*             __restrict__ q,
    const __nv_bfloat16*             __restrict__ gate,
    int32_t                                       gate_stride,
    __nv_bfloat16*                   __restrict__ attn_out,
    const void*                      __restrict__ kv_base,
    const glimmer_attn::BF16TokenKV* __restrict__ cur_kv_stage,
    const int32_t*                   __restrict__ d_pos0,
    int32_t                                       pos0_host,
    int32_t                                       M,
    float                                         attn_scale,
    __half*                          __restrict__ pre_f16_out) {
  const int32_t num_t_tiles = (M + kMultiQTileQ - 1) >> 5;
  const int32_t t_tile      = (num_t_tiles - 1) - static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv        = static_cast<int32_t>(blockIdx.y) >> 2;
  const int32_t h_grp       = static_cast<int32_t>(blockIdx.y) & 3;
  const int32_t t_block     = t_tile * kMultiQTileQ;

  const int32_t tid     = static_cast<int32_t>(threadIdx.x);
  const int32_t wid     = tid >> 5;   // 0..7 -> owns 4 Q tokens [t_warp .. t_warp + 3]
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;  // 0..7
  const int32_t t4      = lane & 3;
  const int32_t m_id    = lane >> 3;
  const int32_t r_in_8  = lane & 7;

  const int32_t t_warp  = t_block + wid * kMultiQPerWarp;
  const int32_t qi0     = groupID >> 2;            // 0 or 1
  const int32_t qi1     = qi0 + 2;                 // 2 or 3
  const int32_t t0      = t_warp + qi0;
  const int32_t t1      = t_warp + qi1;
  const int32_t h_loc   = h_kv * kGqaRatio + h_grp * kMultiQHeadsPerGroup + (groupID & 3);
  const bool    act0    = (t0 < M);
  const bool    act1    = (t1 < M);

  glimmer_attn::pdl_wait_prior();

  const int32_t pos0      = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
  const int32_t cta_k_end = pos0 + min(t_block + kMultiQTileQ, M);

  // 100% register-resident Q (32 regs/thr, zero s_Q SMEM!)
  uint32_t q_reg[8][4];
  #pragma unroll
  for (int32_t ko = 0; ko < 8; ++ko) {
    const int32_t d0 = ko * 16 + t4 * 2;
    const int32_t d1 = d0 + 8;
    if (act0) {
      const __nv_bfloat16* qr0 = q + (static_cast<int64_t>(t0) * kHq + h_loc) * kHd;
      const __nv_bfloat162 b00 = __ldg(reinterpret_cast<const __nv_bfloat162*>(qr0 + d0));
      const __nv_bfloat162 b01 = __ldg(reinterpret_cast<const __nv_bfloat162*>(qr0 + d1));
      const __half2 h00 = glimmer_attn::bf16x2_to_f16x2_clamped(b00);
      const __half2 h01 = glimmer_attn::bf16x2_to_f16x2_clamped(b01);
      q_reg[ko][0] = *reinterpret_cast<const uint32_t*>(&h00);
      q_reg[ko][2] = *reinterpret_cast<const uint32_t*>(&h01);
    } else {
      q_reg[ko][0] = 0u;
      q_reg[ko][2] = 0u;
    }
    if (act1) {
      const __nv_bfloat16* qr1 = q + (static_cast<int64_t>(t1) * kHq + h_loc) * kHd;
      const __nv_bfloat162 b10 = __ldg(reinterpret_cast<const __nv_bfloat162*>(qr1 + d0));
      const __nv_bfloat162 b11 = __ldg(reinterpret_cast<const __nv_bfloat162*>(qr1 + d1));
      const __half2 h10 = glimmer_attn::bf16x2_to_f16x2_clamped(b10);
      const __half2 h11 = glimmer_attn::bf16x2_to_f16x2_clamped(b11);
      q_reg[ko][1] = *reinterpret_cast<const uint32_t*>(&h10);
      q_reg[ko][3] = *reinterpret_cast<const uint32_t*>(&h11);
    } else {
      q_reg[ko][1] = 0u;
      q_reg[ko][3] = 0u;
    }
  }

  __shared__ alignas(16) uint16_t s_K[kMultiQBc][kHd];
  __shared__ alignas(16) uint16_t s_V[kMultiQBc][kHd];

  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;
  float o[16][4];
  #pragma unroll
  for (int32_t j = 0; j < 16; ++j) {
    o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
  }

  const auto* nv_blks     = reinterpret_cast<const glimmer_attn::NVFP4Block16KV*>(kv_base);
  const float scale_log2e = attn_scale * glimmer_attn::kLog2E;
  const int32_t k_lim0    = act0 ? (pos0 + t0 + 1) : 0;
  const int32_t k_lim1    = act1 ? (pos0 + t1 + 1) : 0;
  const int32_t warp_max_k = (t_warp < M) ? (pos0 + min(t_warp + kMultiQPerWarp, M)) : 0;

  #pragma unroll 1
  for (int32_t k0 = 0; k0 < cta_k_end; k0 += kMultiQBc) {
    load_nvfp4_bc64_256thr<EVICT_L2_FIRST>(s_K, s_V, nv_blks, cur_kv_stage, h_kv, k0, pos0, cta_k_end, tid);
    __syncthreads();

    if (k0 < warp_max_k) {
      float s[8][4];
      #pragma unroll
      for (int32_t n = 0; n < 8; ++n) {
        s[n][0] = 0.0f; s[n][1] = 0.0f; s[n][2] = 0.0f; s[n][3] = 0.0f;
      }

      const int32_t k_row_base = ((m_id & 2) << 2) + r_in_8;
      #pragma unroll
      for (int32_t ko = 0; ko < 8; ++ko) {
        const uint32_t a0 = q_reg[ko][0], a1 = q_reg[ko][1], a2 = q_reg[ko][2], a3 = q_reg[ko][3];
        const int32_t k_c8 = ko * 2 + (m_id & 1);
        #pragma unroll
        for (int32_t np = 0; np < 4; ++np) {
          const int32_t k_row = np * 16 + k_row_base;
          uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
          ldmatrix_x4(b0_lo, b1_lo, b0_hi, b1_hi, &s_K[k_row][swz_col8(k_row, k_c8)]);
          glimmer_attn::mma_m16n8k16<true>(
              s[np * 2 + 0][0], s[np * 2 + 0][1], s[np * 2 + 0][2], s[np * 2 + 0][3],
              a0, a1, a2, a3, b0_lo, b1_lo);
          glimmer_attn::mma_m16n8k16<true>(
              s[np * 2 + 1][0], s[np * 2 + 1][1], s[np * 2 + 1][2], s[np * 2 + 1][3],
              a0, a1, a2, a3, b0_hi, b1_hi);
        }
      }

      const bool full_tile0 = act0 && (k0 + kMultiQBc <= k_lim0);
      const bool full_tile1 = act1 && (k0 + kMultiQBc <= k_lim1);

      float mt0 = -1.0e30f;
      float mt1 = -1.0e30f;
      if (full_tile0 && full_tile1) {
        #pragma unroll
        for (int32_t n = 0; n < 8; ++n) {
          mt0 = fmaxf(mt0, fmaxf(s[n][0], s[n][1]));
          mt1 = fmaxf(mt1, fmaxf(s[n][2], s[n][3]));
        }
      } else {
        #pragma unroll
        for (int32_t n = 0; n < 8; ++n) {
          const int32_t kp0 = k0 + n * 8 + t4 * 2;
          if (!act0 || !(kp0 < k_lim0))     s[n][0] = -1.0e30f;
          if (!act0 || !(kp0 + 1 < k_lim0)) s[n][1] = -1.0e30f;
          if (!act1 || !(kp0 < k_lim1))     s[n][2] = -1.0e30f;
          if (!act1 || !(kp0 + 1 < k_lim1)) s[n][3] = -1.0e30f;
          mt0 = fmaxf(mt0, fmaxf(s[n][0], s[n][1]));
          mt1 = fmaxf(mt1, fmaxf(s[n][2], s[n][3]));
        }
      }

      mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
      mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
      mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
      mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));

      const float m0_new    = fmaxf(m0, mt0);
      const float m1_new    = fmaxf(m1, mt1);
      const float neg_m0_sc = -m0_new * scale_log2e;
      const float neg_m1_sc = -m1_new * scale_log2e;

      const bool unchanged = (m0_new == m0) && (m1_new == m1) && (l0 > 0.0f) && (l1 > 0.0f);
      if (!__all_sync(0xFFFFFFFFu, unchanged)) {
        const float al0 = (l0 > 0.0f) ? exp2f((m0 - m0_new) * scale_log2e) : 0.0f;
        const float al1 = (l1 > 0.0f) ? exp2f((m1 - m1_new) * scale_log2e) : 0.0f;
        l0 *= al0;
        l1 *= al1;
        #pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
          o[j][0] *= al0; o[j][1] *= al0;
          o[j][2] *= al1; o[j][3] *= al1;
        }
      }
      m0 = m0_new;
      m1 = m1_new;

      float lt0 = 0.0f, lt1 = 0.0f;
      if (full_tile0 && full_tile1) {
        #pragma unroll
        for (int32_t ks = 0; ks < 4; ++ks) {
          const float p0 = exp2f(fmaf(s[ks * 2 + 0][0], scale_log2e, neg_m0_sc));
          const float p1 = exp2f(fmaf(s[ks * 2 + 0][1], scale_log2e, neg_m0_sc));
          const float p2 = exp2f(fmaf(s[ks * 2 + 0][2], scale_log2e, neg_m1_sc));
          const float p3 = exp2f(fmaf(s[ks * 2 + 0][3], scale_log2e, neg_m1_sc));
          const float p4 = exp2f(fmaf(s[ks * 2 + 1][0], scale_log2e, neg_m0_sc));
          const float p5 = exp2f(fmaf(s[ks * 2 + 1][1], scale_log2e, neg_m0_sc));
          const float p6 = exp2f(fmaf(s[ks * 2 + 1][2], scale_log2e, neg_m1_sc));
          const float p7 = exp2f(fmaf(s[ks * 2 + 1][3], scale_log2e, neg_m1_sc));
          lt0 += (p0 + p1) + (p4 + p5);
          lt1 += (p2 + p3) + (p6 + p7);
          s[ks][0] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p0, p1));
          s[ks][1] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p2, p3));
          s[ks][2] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p4, p5));
          s[ks][3] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p6, p7));
        }
      } else {
        #pragma unroll
        for (int32_t ks = 0; ks < 4; ++ks) {
          const int32_t kp0 = k0 + ks * 16 + t4 * 2;
          const bool v00 = act0 && (kp0 < k_lim0),     v01 = act0 && (kp0 + 1 < k_lim0);
          const bool v04 = act0 && (kp0 + 8 < k_lim0), v05 = act0 && (kp0 + 9 < k_lim0);
          const bool v10 = act1 && (kp0 < k_lim1),     v11 = act1 && (kp0 + 1 < k_lim1);
          const bool v14 = act1 && (kp0 + 8 < k_lim1), v15 = act1 && (kp0 + 9 < k_lim1);
          const float p0 = v00 ? exp2f(fmaf(s[ks * 2 + 0][0], scale_log2e, neg_m0_sc)) : 0.0f;
          const float p1 = v01 ? exp2f(fmaf(s[ks * 2 + 0][1], scale_log2e, neg_m0_sc)) : 0.0f;
          const float p2 = v10 ? exp2f(fmaf(s[ks * 2 + 0][2], scale_log2e, neg_m1_sc)) : 0.0f;
          const float p3 = v11 ? exp2f(fmaf(s[ks * 2 + 0][3], scale_log2e, neg_m1_sc)) : 0.0f;
          const float p4 = v04 ? exp2f(fmaf(s[ks * 2 + 1][0], scale_log2e, neg_m0_sc)) : 0.0f;
          const float p5 = v05 ? exp2f(fmaf(s[ks * 2 + 1][1], scale_log2e, neg_m0_sc)) : 0.0f;
          const float p6 = v14 ? exp2f(fmaf(s[ks * 2 + 1][2], scale_log2e, neg_m1_sc)) : 0.0f;
          const float p7 = v15 ? exp2f(fmaf(s[ks * 2 + 1][3], scale_log2e, neg_m1_sc)) : 0.0f;
          lt0 += (p0 + p1) + (p4 + p5);
          lt1 += (p2 + p3) + (p6 + p7);
          s[ks][0] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p0, p1));
          s[ks][1] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p2, p3));
          s[ks][2] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p4, p5));
          s[ks][3] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p6, p7));
        }
      }

      lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
      lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
      lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
      lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
      l0 += lt0;
      l1 += lt1;

      const int32_t v_row_base = ((m_id & 1) << 3) + r_in_8;
      #pragma unroll
      for (int32_t ks = 0; ks < 4; ++ks) {
        const uint32_t pa0   = __float_as_uint(s[ks][0]);
        const uint32_t pa1   = __float_as_uint(s[ks][1]);
        const uint32_t pa2   = __float_as_uint(s[ks][2]);
        const uint32_t pa3   = __float_as_uint(s[ks][3]);
        const int32_t  v_row = ks * 16 + v_row_base;
        #pragma unroll
        for (int32_t jp = 0; jp < 8; ++jp) {
          const int32_t v_c8 = jp * 2 + (m_id >> 1);
          uint32_t bv0_lo, bv1_lo, bv0_hi, bv1_hi;
          ldmatrix_x4_trans(bv0_lo, bv1_lo, bv0_hi, bv1_hi, &s_V[v_row][swz_col8(v_row, v_c8)]);
          glimmer_attn::mma_m16n8k16<true>(
              o[jp * 2 + 0][0], o[jp * 2 + 0][1], o[jp * 2 + 0][2], o[jp * 2 + 0][3],
              pa0, pa1, pa2, pa3, bv0_lo, bv1_lo);
          glimmer_attn::mma_m16n8k16<true>(
              o[jp * 2 + 1][0], o[jp * 2 + 1][1], o[jp * 2 + 1][2], o[jp * 2 + 1][3],
              pa0, pa1, pa2, pa3, bv0_hi, bv1_hi);
        }
      }
    }
    if (k0 + kMultiQBc < cta_k_end) __syncthreads();
  }

  // Epilogue: normalize + optional Sigmoid gate -> BF16 (+ optional FP16)
  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  if (act0) {
    __nv_bfloat16* out0 = attn_out + (static_cast<int64_t>(t0) * kHq + h_loc) * kHd;
    __half*        f160 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(t0) * kHq + h_loc) * kHd) : nullptr;
    const __nv_bfloat16* g0 = gate ? (gate + static_cast<int64_t>(t0) * gate_stride + h_loc * kHd) : nullptr;
    #pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
      const int32_t d = j * 8 + t4 * 2;
      float v0 = o[j][0] * inv_l0;
      float v1 = o[j][1] * inv_l0;
      if (g0 != nullptr) {
        const float2 gf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(g0 + d)));
        v0 *= glimmer_attn::fast_sigmoid(gf.x);
        v1 *= glimmer_attn::fast_sigmoid(gf.y);
      }
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1);
      *reinterpret_cast<__nv_bfloat162*>(out0 + d) = b0;
      if (f160 != nullptr) *reinterpret_cast<__half2*>(f160 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b0);
    }
  }
  if (act1) {
    __nv_bfloat16* out1 = attn_out + (static_cast<int64_t>(t1) * kHq + h_loc) * kHd;
    __half*        f161 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(t1) * kHq + h_loc) * kHd) : nullptr;
    const __nv_bfloat16* g1 = gate ? (gate + static_cast<int64_t>(t1) * gate_stride + h_loc * kHd) : nullptr;
    #pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
      const int32_t d = j * 8 + t4 * 2;
      float v0 = o[j][2] * inv_l1;
      float v1 = o[j][3] * inv_l1;
      if (g1 != nullptr) {
        const float2 gf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(g1 + d)));
        v0 *= glimmer_attn::fast_sigmoid(gf.x);
        v1 *= glimmer_attn::fast_sigmoid(gf.y);
      }
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(v0, v1);
      *reinterpret_cast<__nv_bfloat162*>(out1 + d) = b1;
      if (f161 != nullptr) *reinterpret_cast<__half2*>(f161 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b1);
    }
  }
  glimmer_attn::pdl_launch_dependents();
}

__device__ __forceinline__ float e2m1_nib_to_f32_dev(uint8_t nib) {
  return __low2float(glimmer_attn::e2m1x2_to_half2(static_cast<uint8_t>(nib & 0x0Fu)));
}

// -----------------------------------------------------------------------------
// Path 2 Kernel (:8086 ONLY): Seal 64-Token NVFP4 Global KV Block Metadata
//   Computes exact `(\bar{K}_c, ||\bar{K}_c||_2, r_c)` for each 64-token block!
//   Grid: dim3(n_blocks, kHkv), Block: 128 (1 thread/dim, 0 B spills!).
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(128)
void k_hyperprefill_seal_block64_meta_nvfp4(
    const glimmer_attn::NVFP4Block16KV* __restrict__ blks,
    int32_t                                          blk64_beg,
    int32_t                                          n_blocks,
    int32_t                                          total_valid_tokens,
    int32_t                                          meta_blk_stride,
    Block64CentroidRadiusF32*           __restrict__ out_meta) {  // [kHkv, meta_blk_stride]
  const int32_t c_rel = static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv  = static_cast<int32_t>(blockIdx.y);
  const int32_t d     = static_cast<int32_t>(threadIdx.x);  // 0..127
  if (c_rel >= n_blocks) return;
  const int32_t c_idx = blk64_beg + c_rel;
  if (c_idx < 0 || c_idx >= meta_blk_stride) return;
  const int32_t t0    = c_idx * kQsaBlockSize;
  const int32_t n_tok = min(kQsaBlockSize, max(0, total_valid_tokens - t0));

  __shared__ float s_centroid[kHd];
  __shared__ float s_red[4];

  const int32_t lane = d & 31;
  const int32_t wid  = d >> 5;

  // Pass 1: compute mean key \bar{K}_c[d] across n_tok tokens
  float sum_d = 0.0f;
  const int32_t blk16_off = d >> 4;   // 0..7
  const int32_t elem_in16 = d & 15;   // 0..15
  for (int32_t t = 0; t < n_tok; ++t) {
    const int32_t kp = t0 + t;
    const auto& ht   = blks[kp >> 4].head[h_kv];
    const int32_t tr = kp & 15;
    const uint8_t qbyte = ht.k_q[tr][(blk16_off << 3) + (elem_in16 >> 1)];
    const uint8_t nib   = (elem_in16 & 1) ? (qbyte >> 4) : (qbyte & 0x0Fu);
    const uint8_t sc    = ht.k_sc[tr][blk16_off];
    const float   val   = e2m1_nib_to_f32_dev(nib) * glimmer_attn::ue4m3_to_f32(sc);
    sum_d += val;
  }
  const float mu_d = (n_tok > 0) ? (sum_d / static_cast<float>(n_tok)) : 0.0f;
  s_centroid[d] = mu_d;

  // Centroid L2 norm via 4-warp reduction
  float sq = mu_d * mu_d;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  if (lane == 0) s_red[wid] = sq;
  __syncthreads();
  float cn = 0.0f;
  if (wid == 0) {
    float v = (lane < 4) ? s_red[lane] : 0.0f;
    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    if (lane == 0) s_red[0] = sqrtf(v);
  }
  __syncthreads();
  cn = s_red[0];

  // Pass 2: compute max L2 radius r_c = max_{t in c} ||k_t - \bar{K}_c||_2
  float max_r2 = 0.0f;
  for (int32_t t = 0; t < n_tok; ++t) {
    const int32_t kp = t0 + t;
    const auto& ht   = blks[kp >> 4].head[h_kv];
    const int32_t tr = kp & 15;
    const uint8_t qbyte = ht.k_q[tr][(blk16_off << 3) + (elem_in16 >> 1)];
    const uint8_t nib   = (elem_in16 & 1) ? (qbyte >> 4) : (qbyte & 0x0Fu);
    const uint8_t sc    = ht.k_sc[tr][blk16_off];
    const float   val   = e2m1_nib_to_f32_dev(nib) * glimmer_attn::ue4m3_to_f32(sc);
    const float   diff  = val - mu_d;
    float d2 = diff * diff;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, off);
    if (lane == 0) s_red[wid] = d2;
    __syncthreads();
    if (wid == 0) {
      float v = (lane < 4) ? s_red[lane] : 0.0f;
      #pragma unroll
      for (int off = 2; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
      if (lane == 0 && v > max_r2) max_r2 = v;
    }
    __syncthreads();
  }

  Block64CentroidRadiusF32& dst =
      out_meta[static_cast<size_t>(h_kv) * static_cast<size_t>(meta_blk_stride) + static_cast<size_t>(c_idx)];
  dst.centroid[d] = mu_d;
  if (d == 0) {
    dst.centroid_norm = cn;
    dst.radius        = sqrtf(max_r2);
    dst.block_idx     = c_idx;
    dst.valid_tokens  = n_tok;
  }
}

// -----------------------------------------------------------------------------
// Path 2 Kernel (:8086 ONLY): MultiQ-32 Certified Block-Sparse Global NoPE Prefill
//   Attends ONLY to certified selected 64-token blocks `d_sel_blk64[0..n_sel-1]`
//   + exact causal current chunk `[pos0 & ~63 .. pos0 + M)`!
//   SMEM = 32 KiB, 0 B register spills!
// -----------------------------------------------------------------------------
template <bool EVICT_L2_FIRST = true>
__global__ __launch_bounds__(256, 1)
void k_tc_flash_prefill_global_qsa4m_certified(
    const __nv_bfloat16*             __restrict__ q,
    const __nv_bfloat16*             __restrict__ gate,
    int32_t                                       gate_stride,
    __nv_bfloat16*                   __restrict__ attn_out,
    const void*                      __restrict__ kv_base,
    const glimmer_attn::BF16TokenKV* __restrict__ cur_kv_stage,
    const int32_t*                   __restrict__ d_pos0,
    int32_t                                       pos0_host,
    int32_t                                       M,
    float                                         attn_scale,
    __half*                          __restrict__ pre_f16_out,
    const int32_t*                   __restrict__ d_sel_blk64,  // [kHkv, sel_cap]
    const int32_t*                   __restrict__ d_cnt_blk64,  // [kHkv] (< 0 => dense fallback!)
    int32_t                                       sel_cap) {
  const int32_t num_t_tiles = (M + kMultiQTileQ - 1) >> 5;
  const int32_t t_tile      = (num_t_tiles - 1) - static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv        = static_cast<int32_t>(blockIdx.y) >> 2;
  const int32_t h_grp       = static_cast<int32_t>(blockIdx.y) & 3;
  const int32_t t_block     = t_tile * kMultiQTileQ;

  const int32_t tid     = static_cast<int32_t>(threadIdx.x);
  const int32_t wid     = tid >> 5;
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;
  const int32_t t4      = lane & 3;
  const int32_t m_id    = lane >> 3;
  const int32_t r_in_8  = lane & 7;

  const int32_t t_warp  = t_block + wid * kMultiQPerWarp;
  const int32_t qi0     = groupID >> 2;
  const int32_t qi1     = qi0 + 2;
  const int32_t t0      = t_warp + qi0;
  const int32_t t1      = t_warp + qi1;
  const int32_t h_loc   = h_kv * kGqaRatio + h_grp * kMultiQHeadsPerGroup + (groupID & 3);
  const bool    act0    = (t0 < M);
  const bool    act1    = (t1 < M);

  glimmer_attn::pdl_wait_prior();

  const int32_t pos0      = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
  const int32_t cta_k_end = pos0 + min(t_block + kMultiQTileQ, M);
  const int32_t hist_end  = pos0 & ~63;

  const int32_t raw_cnt    = (d_cnt_blk64 != nullptr && d_sel_blk64 != nullptr) ? __ldg(d_cnt_blk64 + h_kv) : -1;
  const bool    use_sparse = (raw_cnt >= 0) && (hist_end > 0);
  const int32_t n_sp       = use_sparse ? min(raw_cnt, sel_cap) : 0;
  const int32_t loc_start  = use_sparse ? hist_end : 0;
  const int32_t n_loc      = (cta_k_end > loc_start) ? ((cta_k_end - loc_start + kMultiQBc - 1) >> 6) : 0;
  const int32_t total_it   = n_sp + n_loc;
  const int32_t* sel_row   = use_sparse ? (d_sel_blk64 + static_cast<size_t>(h_kv) * static_cast<size_t>(sel_cap)) : nullptr;

  uint32_t q_reg[8][4];
  #pragma unroll
  for (int32_t ko = 0; ko < 8; ++ko) {
    const int32_t d0 = ko * 16 + t4 * 2;
    const int32_t d1 = d0 + 8;
    if (act0) {
      const __nv_bfloat16* qr0 = q + (static_cast<int64_t>(t0) * kHq + h_loc) * kHd;
      const __half2 h00 = glimmer_attn::bf16x2_to_f16x2_clamped(__ldg(reinterpret_cast<const __nv_bfloat162*>(qr0 + d0)));
      const __half2 h01 = glimmer_attn::bf16x2_to_f16x2_clamped(__ldg(reinterpret_cast<const __nv_bfloat162*>(qr0 + d1)));
      q_reg[ko][0] = *reinterpret_cast<const uint32_t*>(&h00);
      q_reg[ko][2] = *reinterpret_cast<const uint32_t*>(&h01);
    } else {
      q_reg[ko][0] = 0u; q_reg[ko][2] = 0u;
    }
    if (act1) {
      const __nv_bfloat16* qr1 = q + (static_cast<int64_t>(t1) * kHq + h_loc) * kHd;
      const __half2 h10 = glimmer_attn::bf16x2_to_f16x2_clamped(__ldg(reinterpret_cast<const __nv_bfloat162*>(qr1 + d0)));
      const __half2 h11 = glimmer_attn::bf16x2_to_f16x2_clamped(__ldg(reinterpret_cast<const __nv_bfloat162*>(qr1 + d1)));
      q_reg[ko][1] = *reinterpret_cast<const uint32_t*>(&h10);
      q_reg[ko][3] = *reinterpret_cast<const uint32_t*>(&h11);
    } else {
      q_reg[ko][1] = 0u; q_reg[ko][3] = 0u;
    }
  }

  __shared__ alignas(16) uint16_t s_K[kMultiQBc][kHd];
  __shared__ alignas(16) uint16_t s_V[kMultiQBc][kHd];

  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;
  float o[16][4];
  #pragma unroll
  for (int32_t j = 0; j < 16; ++j) {
    o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
  }

  const auto* nv_blks     = reinterpret_cast<const glimmer_attn::NVFP4Block16KV*>(kv_base);
  const float scale_log2e = attn_scale * glimmer_attn::kLog2E;
  const int32_t k_lim0    = act0 ? (pos0 + t0 + 1) : 0;
  const int32_t k_lim1    = act1 ? (pos0 + t1 + 1) : 0;
  const int32_t warp_max_k = (t_warp < M) ? (pos0 + min(t_warp + kMultiQPerWarp, M)) : 0;

  bool need_prev_sync = false;
  #pragma unroll 1
  for (int32_t iter = 0; iter < total_it; ++iter) {
    int32_t k0 = 0;
    if (iter < n_sp) {
      const int32_t bid = __ldg(sel_row + iter);
      if (bid < 0 || bid >= (hist_end >> 6)) continue;
      k0 = bid << 6;
    } else {
      k0 = loc_start + (iter - n_sp) * kMultiQBc;
    }
    if (need_prev_sync) __syncthreads();
    load_nvfp4_bc64_256thr<EVICT_L2_FIRST>(s_K, s_V, nv_blks, cur_kv_stage, h_kv, k0, pos0, cta_k_end, tid);
    __syncthreads();
    need_prev_sync = true;

    if (k0 < warp_max_k) {
      float s[8][4];
      #pragma unroll
      for (int32_t n = 0; n < 8; ++n) {
        s[n][0] = 0.0f; s[n][1] = 0.0f; s[n][2] = 0.0f; s[n][3] = 0.0f;
      }
      const int32_t k_row_base = ((m_id & 2) << 2) + r_in_8;
      #pragma unroll
      for (int32_t ko = 0; ko < 8; ++ko) {
        const uint32_t a0 = q_reg[ko][0], a1 = q_reg[ko][1], a2 = q_reg[ko][2], a3 = q_reg[ko][3];
        const int32_t k_c8 = ko * 2 + (m_id & 1);
        #pragma unroll
        for (int32_t np = 0; np < 4; ++np) {
          const int32_t k_row = np * 16 + k_row_base;
          uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
          ldmatrix_x4(b0_lo, b1_lo, b0_hi, b1_hi, &s_K[k_row][swz_col8(k_row, k_c8)]);
          glimmer_attn::mma_m16n8k16<true>(
              s[np * 2 + 0][0], s[np * 2 + 0][1], s[np * 2 + 0][2], s[np * 2 + 0][3],
              a0, a1, a2, a3, b0_lo, b1_lo);
          glimmer_attn::mma_m16n8k16<true>(
              s[np * 2 + 1][0], s[np * 2 + 1][1], s[np * 2 + 1][2], s[np * 2 + 1][3],
              a0, a1, a2, a3, b0_hi, b1_hi);
        }
      }

      const bool full_tile0 = act0 && (k0 + kMultiQBc <= k_lim0);
      const bool full_tile1 = act1 && (k0 + kMultiQBc <= k_lim1);
      float mt0 = -1.0e30f, mt1 = -1.0e30f;
      if (full_tile0 && full_tile1) {
        #pragma unroll
        for (int32_t n = 0; n < 8; ++n) {
          mt0 = fmaxf(mt0, fmaxf(s[n][0], s[n][1]));
          mt1 = fmaxf(mt1, fmaxf(s[n][2], s[n][3]));
        }
      } else {
        #pragma unroll
        for (int32_t n = 0; n < 8; ++n) {
          const int32_t kp0 = k0 + n * 8 + t4 * 2;
          if (!act0 || !(kp0 < k_lim0))     s[n][0] = -1.0e30f;
          if (!act0 || !(kp0 + 1 < k_lim0)) s[n][1] = -1.0e30f;
          if (!act1 || !(kp0 < k_lim1))     s[n][2] = -1.0e30f;
          if (!act1 || !(kp0 + 1 < k_lim1)) s[n][3] = -1.0e30f;
          mt0 = fmaxf(mt0, fmaxf(s[n][0], s[n][1]));
          mt1 = fmaxf(mt1, fmaxf(s[n][2], s[n][3]));
        }
      }
      mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
      mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
      mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
      mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));

      const float m0_new    = fmaxf(m0, mt0);
      const float m1_new    = fmaxf(m1, mt1);
      const float neg_m0_sc = -m0_new * scale_log2e;
      const float neg_m1_sc = -m1_new * scale_log2e;
      const bool unchanged = (m0_new == m0) && (m1_new == m1) && (l0 > 0.0f) && (l1 > 0.0f);
      if (!__all_sync(0xFFFFFFFFu, unchanged)) {
        const float al0 = (l0 > 0.0f) ? exp2f((m0 - m0_new) * scale_log2e) : 0.0f;
        const float al1 = (l1 > 0.0f) ? exp2f((m1 - m1_new) * scale_log2e) : 0.0f;
        l0 *= al0; l1 *= al1;
        #pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
          o[j][0] *= al0; o[j][1] *= al0;
          o[j][2] *= al1; o[j][3] *= al1;
        }
      }
      m0 = m0_new; m1 = m1_new;

      float lt0 = 0.0f, lt1 = 0.0f;
      if (full_tile0 && full_tile1) {
        #pragma unroll
        for (int32_t ks = 0; ks < 4; ++ks) {
          const float p0 = exp2f(fmaf(s[ks * 2 + 0][0], scale_log2e, neg_m0_sc));
          const float p1 = exp2f(fmaf(s[ks * 2 + 0][1], scale_log2e, neg_m0_sc));
          const float p2 = exp2f(fmaf(s[ks * 2 + 0][2], scale_log2e, neg_m1_sc));
          const float p3 = exp2f(fmaf(s[ks * 2 + 0][3], scale_log2e, neg_m1_sc));
          const float p4 = exp2f(fmaf(s[ks * 2 + 1][0], scale_log2e, neg_m0_sc));
          const float p5 = exp2f(fmaf(s[ks * 2 + 1][1], scale_log2e, neg_m0_sc));
          const float p6 = exp2f(fmaf(s[ks * 2 + 1][2], scale_log2e, neg_m1_sc));
          const float p7 = exp2f(fmaf(s[ks * 2 + 1][3], scale_log2e, neg_m1_sc));
          lt0 += (p0 + p1) + (p4 + p5);
          lt1 += (p2 + p3) + (p6 + p7);
          s[ks][0] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p0, p1));
          s[ks][1] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p2, p3));
          s[ks][2] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p4, p5));
          s[ks][3] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p6, p7));
        }
      } else {
        #pragma unroll
        for (int32_t ks = 0; ks < 4; ++ks) {
          const int32_t kp0 = k0 + ks * 16 + t4 * 2;
          const bool v00 = act0 && (kp0 < k_lim0),     v01 = act0 && (kp0 + 1 < k_lim0);
          const bool v04 = act0 && (kp0 + 8 < k_lim0), v05 = act0 && (kp0 + 9 < k_lim0);
          const bool v10 = act1 && (kp0 < k_lim1),     v11 = act1 && (kp0 + 1 < k_lim1);
          const bool v14 = act1 && (kp0 + 8 < k_lim1), v15 = act1 && (kp0 + 9 < k_lim1);
          const float p0 = v00 ? exp2f(fmaf(s[ks * 2 + 0][0], scale_log2e, neg_m0_sc)) : 0.0f;
          const float p1 = v01 ? exp2f(fmaf(s[ks * 2 + 0][1], scale_log2e, neg_m0_sc)) : 0.0f;
          const float p2 = v10 ? exp2f(fmaf(s[ks * 2 + 0][2], scale_log2e, neg_m1_sc)) : 0.0f;
          const float p3 = v11 ? exp2f(fmaf(s[ks * 2 + 0][3], scale_log2e, neg_m1_sc)) : 0.0f;
          const float p4 = v04 ? exp2f(fmaf(s[ks * 2 + 1][0], scale_log2e, neg_m0_sc)) : 0.0f;
          const float p5 = v05 ? exp2f(fmaf(s[ks * 2 + 1][1], scale_log2e, neg_m0_sc)) : 0.0f;
          const float p6 = v14 ? exp2f(fmaf(s[ks * 2 + 1][2], scale_log2e, neg_m1_sc)) : 0.0f;
          const float p7 = v15 ? exp2f(fmaf(s[ks * 2 + 1][3], scale_log2e, neg_m1_sc)) : 0.0f;
          lt0 += (p0 + p1) + (p4 + p5);
          lt1 += (p2 + p3) + (p6 + p7);
          s[ks][0] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p0, p1));
          s[ks][1] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p2, p3));
          s[ks][2] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p4, p5));
          s[ks][3] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p6, p7));
        }
      }
      lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
      lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
      lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
      lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
      l0 += lt0; l1 += lt1;

      const int32_t v_row_base = ((m_id & 1) << 3) + r_in_8;
      #pragma unroll
      for (int32_t ks = 0; ks < 4; ++ks) {
        const uint32_t pa0   = __float_as_uint(s[ks][0]);
        const uint32_t pa1   = __float_as_uint(s[ks][1]);
        const uint32_t pa2   = __float_as_uint(s[ks][2]);
        const uint32_t pa3   = __float_as_uint(s[ks][3]);
        const int32_t  v_row = ks * 16 + v_row_base;
        #pragma unroll
        for (int32_t jp = 0; jp < 8; ++jp) {
          const int32_t v_c8 = jp * 2 + (m_id >> 1);
          uint32_t bv0_lo, bv1_lo, bv0_hi, bv1_hi;
          ldmatrix_x4_trans(bv0_lo, bv1_lo, bv0_hi, bv1_hi, &s_V[v_row][swz_col8(v_row, v_c8)]);
          glimmer_attn::mma_m16n8k16<true>(
              o[jp * 2 + 0][0], o[jp * 2 + 0][1], o[jp * 2 + 0][2], o[jp * 2 + 0][3],
              pa0, pa1, pa2, pa3, bv0_lo, bv1_lo);
          glimmer_attn::mma_m16n8k16<true>(
              o[jp * 2 + 1][0], o[jp * 2 + 1][1], o[jp * 2 + 1][2], o[jp * 2 + 1][3],
              pa0, pa1, pa2, pa3, bv0_hi, bv1_hi);
        }
      }
    }
  }

  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  if (act0) {
    __nv_bfloat16* out0 = attn_out + (static_cast<int64_t>(t0) * kHq + h_loc) * kHd;
    __half*        f160 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(t0) * kHq + h_loc) * kHd) : nullptr;
    const __nv_bfloat16* g0 = gate ? (gate + static_cast<int64_t>(t0) * gate_stride + h_loc * kHd) : nullptr;
    #pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
      const int32_t d = j * 8 + t4 * 2;
      float v0 = o[j][0] * inv_l0, v1 = o[j][1] * inv_l0;
      if (g0 != nullptr) {
        const float2 gf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(g0 + d)));
        v0 *= glimmer_attn::fast_sigmoid(gf.x); v1 *= glimmer_attn::fast_sigmoid(gf.y);
      }
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1);
      *reinterpret_cast<__nv_bfloat162*>(out0 + d) = b0;
      if (f160 != nullptr) *reinterpret_cast<__half2*>(f160 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b0);
    }
  }
  if (act1) {
    __nv_bfloat16* out1 = attn_out + (static_cast<int64_t>(t1) * kHq + h_loc) * kHd;
    __half*        f161 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(t1) * kHq + h_loc) * kHd) : nullptr;
    const __nv_bfloat16* g1 = gate ? (gate + static_cast<int64_t>(t1) * gate_stride + h_loc * kHd) : nullptr;
    #pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
      const int32_t d = j * 8 + t4 * 2;
      float v0 = o[j][2] * inv_l1, v1 = o[j][3] * inv_l1;
      if (g1 != nullptr) {
        const float2 gf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(g1 + d)));
        v0 *= glimmer_attn::fast_sigmoid(gf.x); v1 *= glimmer_attn::fast_sigmoid(gf.y);
      }
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(v0, v1);
      *reinterpret_cast<__nv_bfloat162*>(out1 + d) = b1;
      if (f161 != nullptr) *reinterpret_cast<__half2*>(f161 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b1);
    }
  }
  glimmer_attn::pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// Path 2 Kernel (:8086 ONLY): Certified Centroid-Radius GPU Block Selector
//   Grid: dim3(kHkv), Block: 256 (0 B register spills!).
//   Always keeps Anchor Sinks `[0..256)` (blocks 0..3) + Local Window 4096
//   (last 64 blocks of history `[0..hist_end_tok)`), ranks distant sealed
//   64-token blocks by provable Cauchy-Schwarz upper bound `u_c`, selects up to
//   `sel_cap` blocks stopping early once worst-case omitted tail mass <= eps,
//   and fails closed (`d_cnt_blk64[h_kv] = -1` -> exact dense fallback!) if
//   `sel_cap` is insufficient to certify `<= epsilon_attn`!
// -----------------------------------------------------------------------------
static constexpr int32_t kQsaGpuSelCap = kHyperPrefillQsa4MMaxSelBlk64;  // Up to 256 x 64 = 16,384 selected historical tokens

__global__ __launch_bounds__(256, 1)
void k_hyperprefill_select_qsa4m_certified(
    const __nv_bfloat16*            __restrict__ q_sel,          // [n_q_sel, kHq, kHd]
    int32_t                                      n_q_sel,        // <= 64
    const Block64CentroidRadiusF32* __restrict__ blk_meta,       // [kHkv, meta_blk_stride]
    int32_t                                      meta_blk_stride,
    int32_t                                      hist_end_tok,   // pos0 & ~63
    float                                        attn_scale,
    float                                        epsilon_attn,
    int32_t                                      sel_cap,        // <= kQsaGpuSelCap
    int32_t*                        __restrict__ d_sel_blk64,    // [kHkv, sel_cap]
    int32_t*                        __restrict__ d_cnt_blk64,    // [kHkv]
    strata::coherence::PrTopKConfig              pr_cfg = strata::coherence::PrTopKConfig::defaults()) {
  const int32_t h_kv = static_cast<int32_t>(blockIdx.x);
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  if (h_kv >= kHkv) return;

  // NEW-P0-1: Fail closed (`-1` -> exact dense fallback) whenever `total_blocks > meta_blk_stride`
  // (e.g. pos0 > 266,240), `n_blocks <= 0`, or mandatory blocks exceed `eff_cap`, and clamp
  // `loc_beg_b` & `dist_budget <= kHyperPrefillQsa4MMaxSelBlk64` so SMEM/VRAM can NEVER go OOB!
  const Qsa4MSelectBoundsDecision bnd =
      resolve_qsa4m_select_bounds(n_q_sel, hist_end_tok, meta_blk_stride, sel_cap);
  if (bnd.fail_closed) {
    if (tid == 0) d_cnt_blk64[h_kv] = -1;
    return;
  }
  const int32_t n_blocks  = bnd.n_blocks;
  const int32_t eff_cap   = bnd.eff_cap;
  const int32_t sink_blks = bnd.sink_blks;
  const int32_t loc_beg_b = bnd.loc_beg_b;
  const int32_t n_mand    = bnd.n_mand;
  (void)n_mand;

  __shared__ float   s_mean_q[kHd];
  __shared__ float   s_red[8];
  __shared__ float   s_delta_q;
  __shared__ float   s_rho_b;
  __shared__ float   s_top_u[kQsaGpuSelCap];
  __shared__ int32_t s_top_id[kQsaGpuSelCap];
  __shared__ float   s_mand_lb;
  __shared__ double  s_rem_mass;
  __shared__ int32_t s_kept_dist;
  __shared__ int32_t s_n_sel;
  __shared__ float   s_pr_scratch[16];

  const int32_t wid  = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n_tot_q = n_q_sel * kGqaRatio;

  // 1. Compute mean query vector \bar{q}_b across all (n_q_sel x kGqaRatio) queries for this h_kv
  if (tid < kHd) {
    float acc = 0.0f;
    for (int32_t qi = 0; qi < n_q_sel; ++qi) {
      for (int32_t g = 0; g < kGqaRatio; ++g) {
        const int32_t hq = h_kv * kGqaRatio + g;
        acc += __bfloat162float(__ldg(q_sel + (static_cast<size_t>(qi) * kHq + hq) * kHd + tid));
      }
    }
    s_mean_q[tid] = acc / static_cast<float>(n_tot_q);
  }
  __syncthreads();

  // 2. Compute exact delta_q = max ||q - \bar{q}_b||_2 and rho_b = max ||q||_2
  float loc_dq = 0.0f;
  float loc_rq = 0.0f;
  for (int32_t idx = tid; idx < n_tot_q; idx += 256) {
    const int32_t qi = idx / kGqaRatio;
    const int32_t hq = h_kv * kGqaRatio + (idx % kGqaRatio);
    const __nv_bfloat16* qr = q_sel + (static_cast<size_t>(qi) * kHq + hq) * kHd;
    float d2 = 0.0f, q2 = 0.0f;
    for (int32_t d = 0; d < kHd; ++d) {
      const float qv = __bfloat162float(__ldg(qr + d));
      const float dv = qv - s_mean_q[d];
      d2 = fmaf(dv, dv, d2);
      q2 = fmaf(qv, qv, q2);
    }
    if (d2 > loc_dq) loc_dq = d2;
    if (q2 > loc_rq) loc_rq = q2;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    loc_dq = fmaxf(loc_dq, __shfl_xor_sync(0xFFFFFFFFu, loc_dq, off));
    loc_rq = fmaxf(loc_rq, __shfl_xor_sync(0xFFFFFFFFu, loc_rq, off));
  }
  if (lane == 0) s_red[wid] = loc_dq;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? s_red[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) s_delta_q = sqrtf(v);
  }
  __syncthreads();
  if (lane == 0) s_red[wid] = loc_rq;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? s_red[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) s_rho_b = sqrtf(v);
  }
  __syncthreads();

  const float delta_q = s_delta_q;
  const float rho_b   = s_rho_b;
  const Block64CentroidRadiusF32* meta_row =
      blk_meta + static_cast<size_t>(h_kv) * static_cast<size_t>(meta_blk_stride);

  // 3. Lower bound on mandatory denominator anchor logit:
  //    min_{q, k in c} q^T k >= \bar{q}^T \bar{K}_c - delta_q * ||\bar{K}_c||_2 - rho_b * r_c
  float my_mand_lb = -1.0e30f;
  for (int32_t c = tid; c < n_blocks; c += 256) {
    if (c < sink_blks || c >= loc_beg_b) {
      const Block64CentroidRadiusF32& b = meta_row[c];
      float dot = 0.0f;
      for (int32_t d = 0; d < kHd; ++d) dot = fmaf(s_mean_q[d], b.centroid[d], dot);
      const float lb = attn_scale * (dot - delta_q * b.centroid_norm - rho_b * b.radius);
      if (lb > my_mand_lb) my_mand_lb = lb;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    my_mand_lb = fmaxf(my_mand_lb, __shfl_xor_sync(0xFFFFFFFFu, my_mand_lb, off));
  }
  if (lane == 0) s_red[wid] = my_mand_lb;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? s_red[lane] : -1.0e30f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) s_mand_lb = v;
  }
  __syncthreads();

  // 4. Select distant blocks up to `dist_budget` (clamped to `[0, kHyperPrefillQsa4MMaxSelBlk64]`)
  //    using exact Cauchy-Schwarz upper bound `u_c`; accumulate omitted mass upper bound relative to `mand_lb`!
  const int32_t dist_budget = bnd.dist_budget;
  if (tid == 0) {
    const float mand_lb = s_mand_lb;
    int32_t kept_dist   = 0;
    double  rem_mass    = 0.0;
    // Maintain a min-heap / sorted top-`dist_budget` buffer in SMEM for distant blocks [sink_blks .. loc_beg_b)
    for (int32_t c = sink_blks; c < loc_beg_b; ++c) {
      const Block64CentroidRadiusF32& b = meta_row[c];
      float dot = 0.0f;
      for (int32_t d = 0; d < kHd; ++d) dot = fmaf(s_mean_q[d], b.centroid[d], dot);
      const float uc = attn_scale * (dot + delta_q * b.centroid_norm + rho_b * b.radius);
      if (kept_dist < dist_budget) {
        s_top_u[kept_dist]  = uc;
        s_top_id[kept_dist] = c;
        ++kept_dist;
      } else if (dist_budget > 0) {
        int32_t min_i = 0;
        float   min_u = s_top_u[0];
        for (int32_t i = 1; i < dist_budget; ++i) {
          if (s_top_u[i] < min_u) { min_u = s_top_u[i]; min_i = i; }
        }
        if (uc > min_u) {
          const double diff = static_cast<double>(min_u) - static_cast<double>(mand_lb);
          rem_mass += (diff > -700.0) ? (static_cast<double>(kQsaBlockSize) * exp(min(diff, 80.0))) : 0.0;
          s_top_u[min_i]  = uc;
          s_top_id[min_i] = c;
        } else {
          const double diff = static_cast<double>(uc) - static_cast<double>(mand_lb);
          rem_mass += (diff > -700.0) ? (static_cast<double>(kQsaBlockSize) * exp(min(diff, 80.0))) : 0.0;
        }
      } else {
        const double diff = static_cast<double>(uc) - static_cast<double>(mand_lb);
        rem_mass += (diff > -700.0) ? (static_cast<double>(kQsaBlockSize) * exp(min(diff, 80.0))) : 0.0;
      }
    }
    s_kept_dist = kept_dist;
    s_rem_mass  = rem_mass;
  }
  __syncthreads();

  // Optional :8086 Participation-Ratio Adaptive Top-K shrinkage (0 B spills, 0-bit diff when OFF!):
  // Shrinks kept distant blocks toward `k_pr` ONLY while preserving certified `tail_ub <= epsilon_attn`!
  int32_t pr_k_lim = s_kept_dist;
  if (pr_cfg.enabled && s_kept_dist > pr_cfg.k_min) {
    pr_k_lim = strata::coherence::device_detail::block_pr_adaptive_topk_256(
        s_top_u, s_kept_dist, s_kept_dist,
        pr_cfg.tau, pr_cfg.gamma, pr_cfg.k_min,
        tid, s_pr_scratch, nullptr);
  }

  if (tid == 0) {
    int32_t kept_dist   = s_kept_dist;
    double  rem_mass    = s_rem_mass;
    const float mand_lb = s_mand_lb;
    if (pr_cfg.enabled && pr_k_lim < kept_dist && kept_dist > 1) {
      // Sort top `kept_dist` (<= 256) descending by `s_top_u`, then greedily prune tail down
      // to `pr_k_lim` as long as worst-case omitted tail mass stays certified `<= epsilon_attn`.
      for (int32_t i = 0; i < kept_dist - 1; ++i) {
        int32_t best_i = i;
        float   best_u = s_top_u[i];
        for (int32_t j = i + 1; j < kept_dist; ++j) {
          if (s_top_u[j] > best_u) { best_u = s_top_u[j]; best_i = j; }
        }
        if (best_i != i) {
          const float   tu = s_top_u[i];  s_top_u[i]  = s_top_u[best_i];  s_top_u[best_i]  = tu;
          const int32_t ti = s_top_id[i]; s_top_id[i] = s_top_id[best_i]; s_top_id[best_i] = ti;
        }
      }
      int32_t k_keep = kept_dist;
      for (int32_t idx = kept_dist - 1; idx >= pr_k_lim; --idx) {
        const double diff = static_cast<double>(s_top_u[idx]) - static_cast<double>(mand_lb);
        const double add  = (diff > -700.0) ? (static_cast<double>(kQsaBlockSize) * exp(min(diff, 80.0))) : 0.0;
        const double cand_rem  = rem_mass + add;
        const double cand_tail = cand_rem / (static_cast<double>(kQsaBlockSize) + cand_rem);
        if (cand_tail <= static_cast<double>(epsilon_attn)) {
          rem_mass = cand_rem;
          k_keep   = idx;
        } else {
          break;
        }
      }
      kept_dist = k_keep;
    }

    // Worst-case denominator mass from mandatory blocks >= kQsaBlockSize * exp(mand_lb)
    // => tail_ub = rem_mass / (kQsaBlockSize + rem_mass) <= epsilon_attn!
    const double tail_ub = rem_mass / (static_cast<double>(kQsaBlockSize) + rem_mass);
    if (tail_ub > static_cast<double>(epsilon_attn)) {
      // Fail closed to exact dense prefill (`-1`) if `sel_cap` cannot certify `<= epsilon_attn`!
      s_n_sel = -1;
    } else {
      int32_t* out_row = d_sel_blk64 + static_cast<size_t>(h_kv) * static_cast<size_t>(sel_cap);
      int32_t w = 0;
      bool overflow = false;
      for (int32_t c = 0; c < sink_blks; ++c) {
        if (w < eff_cap) out_row[w++] = c; else overflow = true;
      }
      for (int32_t i = 0; i < kept_dist; ++i) {
        if (w < eff_cap) out_row[w++] = s_top_id[i]; else overflow = true;
      }
      for (int32_t c = loc_beg_b; c < n_blocks; ++c) {
        if (w < eff_cap) out_row[w++] = c; else overflow = true;
      }
      s_n_sel = overflow ? -1 : w;
    }
    s_rem_mass = rem_mass;
    (void)s_rem_mass;
    d_cnt_blk64[h_kv] = s_n_sel;
  }
}

}  // namespace cuda_detail

// Pre-allocated opt-in workspace for Path 2 certified QSA-4M prefill (0 B VRAM when default OFF!)
struct HyperPrefillQsa4MWorkspace {
  static constexpr int32_t kNumGlobLayers = 13;
  static constexpr int32_t kSel64Cap      = cuda_detail::kQsaGpuSelCap;

  Block64CentroidRadiusF32* d_blk64_meta = nullptr;  // [max_slots, kNumGlobLayers, kHkv, max_blk64]
  int32_t*                  d_sel_blk64  = nullptr;  // [kHkv, kSel64Cap]
  int32_t*                  d_cnt_blk64  = nullptr;  // [kHkv]
  int32_t                   max_slots    = 0;
  int32_t                   max_blk64    = 0;
  bool                      ready        = false;
  HyperPrefillSealTracker   seal_tracker{};

  bool init(int32_t slots, int32_t max_ctx) {
    destroy();
    if (slots <= 0 || max_ctx < kQsaBlockSize) return false;
    max_slots = slots;
    // Cap per-slot metadata table cleanly to <= 4096 blocks (262,144 tokens)
    max_blk64 = std::min<int32_t>(4096, (max_ctx + kQsaBlockSize - 1) >> 6);
    const size_t n_meta =
        static_cast<size_t>(max_slots) * static_cast<size_t>(kNumGlobLayers) *
        static_cast<size_t>(kHkv) * static_cast<size_t>(max_blk64);
    if (cudaMalloc(&d_blk64_meta, n_meta * sizeof(Block64CentroidRadiusF32)) != cudaSuccess ||
        cudaMalloc(&d_sel_blk64, static_cast<size_t>(kHkv) * static_cast<size_t>(kSel64Cap) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_cnt_blk64, static_cast<size_t>(kHkv) * sizeof(int32_t)) != cudaSuccess) {
      destroy();
      return false;
    }
    (void)cudaMemset(d_blk64_meta, 0, n_meta * sizeof(Block64CentroidRadiusF32));
    seal_tracker.init(max_slots, max_blk64);
    ready = true;
    return true;
  }

  void destroy() noexcept {
    if (d_blk64_meta) { (void)cudaFree(d_blk64_meta); d_blk64_meta = nullptr; }
    if (d_sel_blk64)  { (void)cudaFree(d_sel_blk64);  d_sel_blk64  = nullptr; }
    if (d_cnt_blk64)  { (void)cudaFree(d_cnt_blk64);  d_cnt_blk64  = nullptr; }
    seal_tracker.destroy();
    max_slots = 0;
    max_blk64 = 0;
    ready     = false;
  }

  ~HyperPrefillQsa4MWorkspace() { destroy(); }
  HyperPrefillQsa4MWorkspace() = default;
  HyperPrefillQsa4MWorkspace(const HyperPrefillQsa4MWorkspace&) = delete;
  HyperPrefillQsa4MWorkspace& operator=(const HyperPrefillQsa4MWorkspace&) = delete;

  inline void reset_slot(int32_t slot_id) noexcept {
    seal_tracker.reset_slot(slot_id);
  }

  inline void reset_all() noexcept {
    seal_tracker.reset_all();
  }

  inline void clamp_slot_sealed_floor(int32_t slot_id, int32_t pos0_floor) noexcept {
    seal_tracker.clamp_slot_floor(slot_id, pos0_floor);
  }

  inline Block64CentroidRadiusF32* layer_meta_ptr(int32_t slot_id, int32_t g_idx) const noexcept {
    const size_t layer_stride = static_cast<size_t>(kHkv) * static_cast<size_t>(max_blk64);
    const size_t slot_stride  = static_cast<size_t>(kNumGlobLayers) * layer_stride;
    return d_blk64_meta + static_cast<size_t>(slot_id) * slot_stride +
           static_cast<size_t>(g_idx) * layer_stride;
  }

  void seal_layer_nvfp4(
      const glimmer_attn::NVFP4Block16KV* nv_blks,
      int32_t slot_id,
      int32_t g_idx,
      int32_t pos0_host,
      int32_t append_len,
      int32_t total_valid_tokens,
      cudaStream_t stream) {
    if (!ready || nv_blks == nullptr || slot_id < 0 || slot_id >= max_slots ||
        g_idx < 0 || g_idx >= kNumGlobLayers || append_len <= 0) {
      return;
    }
    const int32_t blk_beg = std::max<int32_t>(0, pos0_host >> 6);
    const int32_t blk_end = std::min<int32_t>(max_blk64, (total_valid_tokens + kQsaBlockSize - 1) >> 6);
    const int32_t n_blks  = blk_end - blk_beg;
    if (n_blks <= 0) return;
    cuda_detail::k_hyperprefill_seal_block64_meta_nvfp4
        <<<dim3(static_cast<unsigned>(n_blks), static_cast<unsigned>(kHkv)), 128u, 0, stream>>>(
            nv_blks, blk_beg, n_blks, total_valid_tokens, max_blk64,
            layer_meta_ptr(slot_id, g_idx));
    seal_tracker.mark_sealed(slot_id, g_idx, pos0_host, total_valid_tokens);
  }

  // NEW-P1-1: Catch-up seal `[sealed_toks & ~63 .. hist_end_tok)` right before `select_layer`
  // so Turn 2+ prefill after multi-turn decode or prefix/brain restore NEVER reads zeroed/stale boxes!
  void catchup_seal_layer_nvfp4(
      const glimmer_attn::NVFP4Block16KV* nv_blks,
      int32_t slot_id,
      int32_t g_idx,
      int32_t hist_end_tok,
      cudaStream_t stream) {
    if (!ready || nv_blks == nullptr || slot_id < 0 || slot_id >= max_slots ||
        g_idx < 0 || g_idx >= kNumGlobLayers || hist_end_tok <= 0) {
      return;
    }
    const auto r = seal_tracker.plan_and_mark_catchup(slot_id, g_idx, hist_end_tok);
    if (!r.needed || r.n_blks <= 0) return;
    cuda_detail::k_hyperprefill_seal_block64_meta_nvfp4
        <<<dim3(static_cast<unsigned>(r.n_blks), static_cast<unsigned>(kHkv)), 128u, 0, stream>>>(
            nv_blks, r.blk_beg, r.n_blks, r.target_toks, max_blk64,
            layer_meta_ptr(slot_id, g_idx));
  }

  void select_layer(
      const __nv_bfloat16* d_q_sel,
      int32_t n_q_sel,
      int32_t slot_id,
      int32_t g_idx,
      int32_t hist_end_tok,
      float attn_scale,
      float epsilon_attn,
      cudaStream_t stream,
      const strata::coherence::PrTopKConfig& pr_cfg = strata::coherence::PrTopKConfig::defaults()) const {
    if (!ready || slot_id < 0 || slot_id >= max_slots || g_idx < 0 || g_idx >= kNumGlobLayers) return;
    cuda_detail::k_hyperprefill_select_qsa4m_certified<<<static_cast<unsigned>(kHkv), 256u, 0, stream>>>(
        d_q_sel, n_q_sel, layer_meta_ptr(slot_id, g_idx), max_blk64,
        hist_end_tok, attn_scale, epsilon_attn, kSel64Cap, d_sel_blk64, d_cnt_blk64, pr_cfg);
  }
};

static inline void launch_glimmer_tc_flash_prefill_global_multiq32(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    int32_t gate_stride,
    __nv_bfloat16* attn_out,
    const void* kv_base,
    const glimmer_attn::BF16TokenKV* cur_kv_stage,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t M,
    float attn_scale,
    cudaStream_t stream = nullptr,
    __half* pre_f16_out = nullptr,
    bool keep_kv_in_l2 = false) {
  if (M <= 0) return;
  const dim3 grid(static_cast<unsigned>((M + kMultiQTileQ - 1) / kMultiQTileQ),
                  static_cast<unsigned>(kHkv * kMultiQHeadGroups), 1u);
  const dim3 block(256u);
  if (!keep_kv_in_l2) {
    glimmer_attn::launch_kernel_pdl(
        cuda_detail::k_tc_flash_prefill_global_multiq32<true>, grid, block, 0, stream,
        q, gate, gate_stride, attn_out, kv_base, cur_kv_stage,
        d_pos0, pos0_host, M, attn_scale, pre_f16_out);
  } else {
    glimmer_attn::launch_kernel_pdl(
        cuda_detail::k_tc_flash_prefill_global_multiq32<false>, grid, block, 0, stream,
        q, gate, gate_stride, attn_out, kv_base, cur_kv_stage,
        d_pos0, pos0_host, M, attn_scale, pre_f16_out);
  }
}

static inline void launch_glimmer_tc_flash_prefill_global_qsa4m_certified(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    int32_t gate_stride,
    __nv_bfloat16* attn_out,
    const void* kv_base,
    const glimmer_attn::BF16TokenKV* cur_kv_stage,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t M,
    float attn_scale,
    const int32_t* d_sel_blk64,
    const int32_t* d_cnt_blk64,
    int32_t sel_cap,
    cudaStream_t stream = nullptr,
    __half* pre_f16_out = nullptr,
    bool keep_kv_in_l2 = false) {
  if (M <= 0) return;
  const dim3 grid(static_cast<unsigned>((M + kMultiQTileQ - 1) / kMultiQTileQ),
                  static_cast<unsigned>(kHkv * kMultiQHeadGroups), 1u);
  const dim3 block(256u);
  if (!keep_kv_in_l2) {
    glimmer_attn::launch_kernel_pdl(
        cuda_detail::k_tc_flash_prefill_global_qsa4m_certified<true>, grid, block, 0, stream,
        q, gate, gate_stride, attn_out, kv_base, cur_kv_stage,
        d_pos0, pos0_host, M, attn_scale, pre_f16_out, d_sel_blk64, d_cnt_blk64, sel_cap);
  } else {
    glimmer_attn::launch_kernel_pdl(
        cuda_detail::k_tc_flash_prefill_global_qsa4m_certified<false>, grid, block, 0, stream,
        q, gate, gate_stride, attn_out, kv_base, cur_kv_stage,
        d_pos0, pos0_host, M, attn_scale, pre_f16_out, d_sel_blk64, d_cnt_blk64, sel_cap);
  }
}

#endif  // defined(__CUDACC__)

}  // namespace glimmer_hyperprefill

#endif  // STRATA_GLIMMER_HYPERPREFILL_CUH
