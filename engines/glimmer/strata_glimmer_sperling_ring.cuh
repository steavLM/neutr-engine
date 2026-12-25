// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_sperling_ring.cuh — Opt-In (:8086 Superluminal ONLY)
// F5 Sperling Retroactive Partial-Report KV Ring Buffer Metadata + Kernels
//
// Empirical Basis (Lane F5 Go/No-Go on Qwen2.5-7B-Instruct-1M):
//   - Holding recent tool-output KV blocks (64 tokens/block) in a temporary
//     ring buffer and retroactively scoring them with the real follow-up query
//     Q_{t+1} (with strict rollback of Q_{t+1} KV/cursor before generation)
//     achieved 100.0% Hop-1 EM at k=10% permanent GPU KV (+71.9 pp vs H2O,
//     0.00 MB/tok decode churn, +0.44% TTFT overhead at 128K).
//   - Pure FIFO forgets older blocks outside the ring cap and Hop-2 lags
//     SnapKV/H2O. Therefore this module is designed to COMPLEMENT keepkv20's
//     causal blk64 max(H2O) + KIVI-INT4-g64 long-term pool (default OFF!).
//
// Strict Fail-Closed Isolation:
//   - Default SperlingConfig{} is OFF (enabled=0), tier_port=8085, magic=0,
//     tier_commit_hash=0ULL -> 0 B allocated, zero CUDA launches.
//   - Any attempt to enable on :8085 lossless (or with bad magic/zero hash)
//     fails closed with SPERLING_ERR_FORBIDDEN_8085 / SPERLING_ERR_BAD_CONFIG.
//
// Env Controls (read via SperlingConfig::from_env):
//   - STRATA_SPERLING_RING=1       (default OFF)
//   - STRATA_SPERLING_RING_TOK=N   (default 32768, rounded down to blk64)
//   - STRATA_SPERLING_TTL=T        (default 2 turns)
//   - STRATA_SPERLING_KEEP_PCT=K   (default 20, clamped [1, 100])
//
// Silicon Hygiene:
//   - 0 B stack spills, 0 B local memory across all kernels on sm_120a/sm_121a.
// =============================================================================
#pragma once
#ifndef STRATA_GLIMMER_SPERLING_RING_CUH
#define STRATA_GLIMMER_SPERLING_RING_CUH

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "strata_glimmer_attn_kv.cuh"
#include "../common/strata_env.h"

namespace glimmer_sperling {

static constexpr int32_t  kBlkTok               = 64;
static constexpr int32_t  kHd                   = glimmer_attn::kHd;        // 128
static constexpr int32_t  kHkv                  = glimmer_attn::kHkv;       // 2
static constexpr int32_t  kHq                   = glimmer_attn::kHq;        // 32
static constexpr int32_t  kGqaRatio             = glimmer_attn::kGqaRatio;  // 16
static constexpr int32_t  kMaxSlots             = glimmer_attn::kMaxSlots;  // 64
static constexpr float    kAttnScale            = glimmer_attn::kAttnScale;

static constexpr uint32_t kTierLossless8085     = 8085u;
static constexpr uint32_t kTierSuperluminal8086 = 8086u;
static constexpr uint32_t kSperlingTierMagic    = 0x53505236u;  // "SPR6"

static constexpr int32_t  kDefaultRingTok       = 32768;
static constexpr int32_t  kDefaultTtlTurns      = 2;
static constexpr int32_t  kDefaultKeepPct       = 20;

enum SperlingStatus : int32_t {
  SPERLING_OK                 = 0,
  SPERLING_DISABLED           = 1,
  SPERLING_ERR_FORBIDDEN_8085 = -8085,
  SPERLING_ERR_BAD_CONFIG     = -2,
  SPERLING_ERR_INVALID_ARG    = -3,
  SPERLING_ERR_OOM            = -4,
  SPERLING_ERR_STATE          = -5,
  SPERLING_ERR_CUDA           = -6,
};

// Device state word indices in d_state[4] / d_cue_snap_state[4]
static constexpr int32_t kStateHead           = 0;
static constexpr int32_t kStateCount          = 1;
static constexpr int32_t kStateKvCursorTok    = 2;
static constexpr int32_t kStateLastLogicalBlk = 3;
static constexpr int32_t kStateWords          = 4;

// Commit stats indices in d_stats[5]
static constexpr int32_t kStatPromoted        = 0;
static constexpr int32_t kStatSurvivedTtl     = 1;
static constexpr int32_t kStatExpiredEvicted  = 2;
static constexpr int32_t kStatPinnedKept      = 3;
static constexpr int32_t kStatRemainingValid  = 4;
static constexpr int32_t kStatWords           = 5;

struct alignas(16) SperlingRingEntry {
  int32_t logical_blk_id;       // Logical 64-token block index (-1 if empty)
  int32_t ring_slot;            // Physical slot in [0, ring_max_blocks)
  int32_t ttl_turns_remaining;  // Un-demoted turns left before expiry
  uint8_t pinned;               // 1 => sink / recent protected (not evicted)
  uint8_t promoted;             // 1 => promoted into permanent keepkv20 pool
  uint8_t valid;                // 1 => active un-demoted block in ring
  uint8_t pad0;
};
static_assert(sizeof(SperlingRingEntry) == 16, "SperlingRingEntry must be 16 bytes");

struct SperlingCommitStats {
  int32_t n_candidates              = 0;
  int32_t n_promoted                = 0;
  int32_t n_survived_ttl            = 0;
  int32_t n_expired_evicted         = 0;
  int32_t n_pinned_kept             = 0;
  int32_t n_remaining_valid         = 0;
  int32_t used_full_keep_fast_path  = 0;
  int32_t kv_cursor_after_rollback  = 0;
};

struct SperlingConfig {
  int32_t  enabled               = 0;                   // Default OFF
  uint32_t tier_port             = kTierLossless8085;   // Fail-closed :8085 default
  uint32_t tier_magic            = 0u;
  uint64_t tier_commit_hash      = 0ULL;
  int32_t  ring_max_tok          = kDefaultRingTok;     // Multiple of 64
  int32_t  ttl_turns             = kDefaultTtlTurns;    // >= 1
  int32_t  keep_pct              = kDefaultKeepPct;     // [1, 100]
  int32_t  sink_blocks           = 1;                   // Protect logical blocks [0, sink_blocks)
  int32_t  recent_protect_blocks = 1;                   // Protect N latest valid logical blocks
  int32_t  use_max_agg           = 1;                   // 1 => max (F5 winner), 0 => mean
  float    attn_scale            = kAttnScale;

  static constexpr SperlingConfig lossless_8085() noexcept {
    return SperlingConfig{};
  }

  static constexpr SperlingConfig superluminal_8086(
      uint64_t commit_hash,
      int32_t  ring_tok    = kDefaultRingTok,
      int32_t  ttl         = kDefaultTtlTurns,
      int32_t  keep_p      = kDefaultKeepPct,
      int32_t  sink_blks   = 1,
      int32_t  recent_blks = 1,
      int32_t  max_agg     = 1,
      float    scale       = kAttnScale) noexcept {
    SperlingConfig c{};
    c.enabled               = 1;
    c.tier_port             = kTierSuperluminal8086;
    c.tier_magic            = kSperlingTierMagic;
    c.tier_commit_hash      = commit_hash;
    c.ring_max_tok          = ring_tok;
    c.ttl_turns             = ttl;
    c.keep_pct              = keep_p;
    c.sink_blocks           = sink_blks;
    c.recent_protect_blocks = recent_blks;
    c.use_max_agg           = max_agg;
    c.attn_scale            = scale;
    return c;
  }

  static inline SperlingConfig from_env(
      uint32_t tier_port,
      uint64_t commit_hash,
      int32_t  max_ctx,
      float    scale = kAttnScale) noexcept {
    SperlingConfig c{};
    c.tier_port        = tier_port;
    c.tier_commit_hash = commit_hash;
    c.attn_scale       = scale;

    if (!strata_env_bool("STRATA_SPERLING_RING", false)) {
      c.enabled = 0;
      return c;
    }

    c.enabled    = 1;
    c.tier_magic = (tier_port == kTierSuperluminal8086) ? kSperlingTierMagic : 0u;

    const int32_t max_tok_cap = (max_ctx >= kBlkTok) ? ((max_ctx / kBlkTok) * kBlkTok) : kDefaultRingTok;
    int32_t req_tok = strata_env_int("STRATA_SPERLING_RING_TOK", kDefaultRingTok, kBlkTok, max_tok_cap);
    req_tok = (req_tok / kBlkTok) * kBlkTok;

    const int32_t req_ttl = strata_env_int("STRATA_SPERLING_TTL", kDefaultTtlTurns, 1, INT32_MAX);
    const int32_t req_keep = strata_env_int("STRATA_SPERLING_KEEP_PCT", kDefaultKeepPct, 1, 100);

    c.ring_max_tok = req_tok;
    c.ttl_turns    = req_ttl;
    c.keep_pct     = req_keep;
    return c;
  }

  SperlingStatus validate() const noexcept {
    if (enabled == 0) return SPERLING_DISABLED;
    if (tier_port != kTierSuperluminal8086) return SPERLING_ERR_FORBIDDEN_8085;
    if (tier_magic != kSperlingTierMagic) return SPERLING_ERR_BAD_CONFIG;
    if (tier_commit_hash == 0ULL) return SPERLING_ERR_BAD_CONFIG;
    if (ring_max_tok < kBlkTok || (ring_max_tok % kBlkTok) != 0) return SPERLING_ERR_BAD_CONFIG;
    if (ttl_turns < 1) return SPERLING_ERR_BAD_CONFIG;
    if (keep_pct < 1 || keep_pct > 100) return SPERLING_ERR_BAD_CONFIG;
    if (sink_blocks < 0 || recent_protect_blocks < 0) return SPERLING_ERR_BAD_CONFIG;
    if (!(attn_scale > 0.0f) || !std::isfinite(attn_scale)) return SPERLING_ERR_BAD_CONFIG;
    return SPERLING_OK;
  }
};

// =============================================================================
// 1. Device Helpers & Ring Buffer Kernels (0 B stack spill)
// =============================================================================

__device__ __forceinline__ float sperling_warp_reduce_sum(float v) {
  #pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float sperling_warp_reduce_max(float v) {
  #pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  }
  return v;
}

__device__ __forceinline__ bool sperling_is_better_cand(
    int32_t valid_a, float sc_a, int32_t bid_a, int32_t slot_a,
    int32_t valid_b, float sc_b, int32_t bid_b, int32_t slot_b) {
  if (valid_a == 0) return false;
  if (valid_b == 0) return true;
  if (sc_a != sc_b) return sc_a > sc_b;
  if (bid_a != bid_b) return bid_a > bid_b;
  return slot_a < slot_b;
}

__global__ __launch_bounds__(256, 4)
void k_sperling_init_entries(
    SperlingRingEntry* __restrict__ d_entries,
    float* __restrict__             d_scores,
    int32_t                         ring_max_blocks) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
  if (idx >= ring_max_blocks) return;
  SperlingRingEntry e{};
  e.logical_blk_id      = -1;
  e.ring_slot           = idx;
  e.ttl_turns_remaining = 0;
  e.pinned              = 0u;
  e.promoted            = 0u;
  e.valid               = 0u;
  e.pad0                = 0u;
  d_entries[idx] = e;
  d_scores[idx]  = -FLT_MAX;
}

// Tracks (logical_blk_id, ring_slot, ttl_turns_remaining, pinned) in FIFO ring.
// Prefers updating an existing entry for logical_blk_id, then empty slots,
// then oldest unpinned slot (never clobbers a pinned sink/recent block).
__global__ __launch_bounds__(1, 1)
void k_sperling_append_ring_block(
    SperlingRingEntry* __restrict__ d_entries,
    float* __restrict__             d_scores,
    int32_t* __restrict__           d_state,
    int32_t* __restrict__           d_out_slot,
    int32_t* __restrict__           d_out_evicted,
    int32_t                         ring_max_blocks,
    int32_t                         logical_blk_id,
    int32_t                         ttl_turns,
    int32_t                         pinned,
    int32_t                         new_kv_cursor_tok) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;

  const int32_t head       = d_state[kStateHead];
  int32_t       count      = d_state[kStateCount];
  int32_t       cursor_tok = d_state[kStateKvCursorTok];
  const int32_t min_cursor = (logical_blk_id + 1) * kBlkTok;
  const int32_t next_cursor = (new_kv_cursor_tok >= 0)
                                  ? new_kv_cursor_tok
                                  : max(cursor_tok, min_cursor);

  // 1. Existing active entry for logical_blk_id -> refresh in place (no dup)
  for (int32_t i = 0; i < ring_max_blocks; ++i) {
    const SperlingRingEntry cur = d_entries[i];
    if (cur.valid != 0u && cur.logical_blk_id == logical_blk_id) {
      SperlingRingEntry upd = cur;
      upd.ttl_turns_remaining = max(cur.ttl_turns_remaining, ttl_turns);
      upd.pinned              = (cur.pinned != 0u || pinned != 0) ? 1u : 0u;
      upd.promoted            = 0u;
      d_entries[i] = upd;
      d_state[kStateKvCursorTok]    = next_cursor;
      d_state[kStateLastLogicalBlk] = max(d_state[kStateLastLogicalBlk], logical_blk_id);
      if (d_out_slot)    *d_out_slot    = i;
      if (d_out_evicted) *d_out_evicted = -1;
      return;
    }
  }

  // 2. Find first empty slot starting at FIFO head
  int32_t chosen  = -1;
  int32_t evicted = -1;
  for (int32_t off = 0; off < ring_max_blocks; ++off) {
    const int32_t sl = (head + off) % ring_max_blocks;
    if (d_entries[sl].valid == 0u) {
      chosen = sl;
      break;
    }
  }

  // 3. Otherwise evict oldest unpinned valid slot starting at FIFO head
  if (chosen < 0) {
    for (int32_t off = 0; off < ring_max_blocks; ++off) {
      const int32_t sl = (head + off) % ring_max_blocks;
      if (d_entries[sl].pinned == 0u) {
        chosen  = sl;
        evicted = d_entries[sl].logical_blk_id;
        break;
      }
    }
  }

  if (chosen < 0) {
    // All slots are pinned; fail safely without clobbering pinned blocks
    if (d_out_slot)    *d_out_slot    = -1;
    if (d_out_evicted) *d_out_evicted = -1;
    return;
  }

  const bool was_empty = (d_entries[chosen].valid == 0u);
  SperlingRingEntry e{};
  e.logical_blk_id      = logical_blk_id;
  e.ring_slot           = chosen;
  e.ttl_turns_remaining = ttl_turns;
  e.pinned              = (pinned != 0) ? 1u : 0u;
  e.promoted            = 0u;
  e.valid               = 1u;
  e.pad0                = 0u;
  d_entries[chosen] = e;
  d_scores[chosen]  = -FLT_MAX;

  if (was_empty) count += 1;
  d_state[kStateHead]           = (chosen + 1) % ring_max_blocks;
  d_state[kStateCount]          = count;
  d_state[kStateKvCursorTok]    = next_cursor;
  d_state[kStateLastLogicalBlk] = max(d_state[kStateLastLogicalBlk], logical_blk_id);

  if (d_out_slot)    *d_out_slot    = chosen;
  if (d_out_evicted) *d_out_evicted = evicted;
}

// Retroactive causal-safe scorer: Q_{t+1} vs ring-block K vectors.
// Layouts:
//   d_q_cue  : [M_q, kHq, kHd] BF16
//   d_ring_k : [ring_max_blocks, kBlkTok, kHkv, kHd] BF16
//   d_entries: [ring_max_blocks] (pre-cue snapshot when cue_active == true!)
// Aggregation:
//   use_max_agg != 0: max over causal (q_idx, h_q, t_in_blk) of (Q . K * attn_scale)
//   use_max_agg == 0: mean over causal (q_idx, h_q, t_in_blk) of (Q . K * attn_scale)
// Multi-layer accumulation:
//   accumulate == 0: overwrite d_scores[rs]
//   accumulate != 0: max (use_max_agg) or sum (!use_max_agg) into d_scores[rs]
// Grid: (ring_max_blocks), Block: 256 (8 warps)
__global__ __launch_bounds__(256, 4)
void k_sperling_retro_score_ring_blocks(
    const __nv_bfloat16* __restrict__     d_q_cue,
    const __nv_bfloat16* __restrict__     d_ring_k,
    const SperlingRingEntry* __restrict__ d_entries,
    float* __restrict__                   d_scores,
    int32_t                               ring_max_blocks,
    int32_t                               M_q,
    int32_t                               cue_pos_start,
    float                                 attn_scale,
    int32_t                               use_max_agg,
    int32_t                               accumulate) {
  const int32_t rs   = static_cast<int32_t>(blockIdx.x);
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  if (rs >= ring_max_blocks) return;

  const SperlingRingEntry entry = d_entries[rs];
  if (entry.valid == 0u || entry.promoted != 0u || entry.logical_blk_id < 0 || M_q <= 0) {
    if (tid == 0 && accumulate == 0) {
      d_scores[rs] = -FLT_MAX;
    }
    return;
  }

  const int32_t blk_pos_start = entry.logical_blk_id * kBlkTok;
  const int32_t max_q_pos     = cue_pos_start + M_q - 1;
  const int32_t d0            = lane * 4;

  float    local_acc = (use_max_agg != 0) ? -FLT_MAX : 0.0f;
  uint32_t local_cnt = 0u;

  const size_t blk_k_base = static_cast<size_t>(rs) * kBlkTok * kHkv * kHd;

  for (int32_t kr = warp; kr < kBlkTok * kHkv; kr += 8) {
    const int32_t t       = kr >> 1;
    const int32_t h_kv    = kr & 1;
    const int32_t key_pos = blk_pos_start + t;
    if (key_pos > max_q_pos) continue;

    const __nv_bfloat16* k_ptr =
        d_ring_k + blk_k_base + (static_cast<size_t>(t) * kHkv + h_kv) * kHd + d0;
    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_ptr));
    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
    const float2 kf0 = __bfloat1622float2(kb[0]);
    const float2 kf1 = __bfloat1622float2(kb[1]);

    const int32_t h_base = h_kv * kGqaRatio;
    for (int32_t qi = 0; qi < M_q; ++qi) {
      const int32_t q_pos = cue_pos_start + qi;
      if (key_pos > q_pos) continue;

      const size_t q_tok_base = static_cast<size_t>(qi) * kHq * kHd;
      #pragma unroll
      for (int32_t g = 0; g < kGqaRatio; ++g) {
        const __nv_bfloat16* q_ptr =
            d_q_cue + q_tok_base + static_cast<size_t>(h_base + g) * kHd + d0;
        const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_ptr));
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
        const float2 qf0 = __bfloat1622float2(qb[0]);
        const float2 qf1 = __bfloat1622float2(qb[1]);
        float dot = fmaf(qf0.x, kf0.x, fmaf(qf0.y, kf0.y, fmaf(qf1.x, kf1.x, qf1.y * kf1.y)));
        dot = sperling_warp_reduce_sum(dot) * attn_scale;
        if (lane == 0) {
          if (use_max_agg != 0) {
            local_acc = (local_cnt == 0u) ? dot : fmaxf(local_acc, dot);
          } else {
            local_acc += dot;
          }
          local_cnt += 1u;
        }
      }
    }
  }

  __shared__ float    s_val[8];
  __shared__ uint32_t s_cnt[8];
  if (lane == 0) {
    s_val[warp] = local_acc;
    s_cnt[warp] = local_cnt;
  }
  __syncthreads();

  if (tid == 0) {
    uint64_t tot_cnt = 0ULL;
    float    res     = (use_max_agg != 0) ? -FLT_MAX : 0.0f;
    for (int32_t w = 0; w < 8; ++w) {
      if (s_cnt[w] > 0u) {
        if (use_max_agg != 0) {
          res = (tot_cnt == 0ULL) ? s_val[w] : fmaxf(res, s_val[w]);
        } else {
          res += s_val[w];
        }
        tot_cnt += static_cast<uint64_t>(s_cnt[w]);
      }
    }
    const float blk_score = (tot_cnt == 0ULL)
                                ? -FLT_MAX
                                : ((use_max_agg != 0) ? res : (res / static_cast<float>(tot_cnt)));
    if (accumulate != 0) {
      if (tot_cnt > 0ULL) {
        if (use_max_agg != 0) {
          d_scores[rs] = fmaxf(d_scores[rs], blk_score);
        } else {
          d_scores[rs] = (d_scores[rs] <= -0.5f * FLT_MAX) ? blk_score : (d_scores[rs] + blk_score);
        }
      }
    } else {
      d_scores[rs] = blk_score;
    }
  }
}

// Bit-for-bit restore of pre-cue ring entries and cursor/state words.
// Guarantees zero Q_cue KV cursor or ring metadata leaks into generation!
__global__ __launch_bounds__(256, 4)
void k_sperling_restore_cue_snapshot(
    SperlingRingEntry* __restrict__       d_entries,
    const SperlingRingEntry* __restrict__ d_cue_snap_entries,
    int32_t* __restrict__                 d_state,
    const int32_t* __restrict__           d_cue_snap_state,
    int32_t                               ring_max_blocks) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
  if (idx < ring_max_blocks) {
    d_entries[idx] = d_cue_snap_entries[idx];
  }
  if (idx < kStateWords) {
    d_state[idx] = d_cue_snap_state[idx];
  }
}

// Promote top-k scored ring blocks into permanent retention marks (d_perm_keep
// and optional d_out_keep_mask), decay TTL on non-promoted unpinned blocks,
// evict expired blocks, and recompute ring active count while preserving the
// rolled-back pre-cue head, kv_cursor_tok, and last_logical_blk bit-for-bit.
// Grid: (1), Block: 256 (0 B stack spill)
__global__ __launch_bounds__(256, 1)
void k_sperling_commit_ring_promotions(
    SperlingRingEntry* __restrict__ d_entries,
    const float* __restrict__       d_scores,
    uint8_t* __restrict__           d_promote_mask,
    uint8_t* __restrict__           d_perm_keep,
    uint8_t* __restrict__           d_out_keep_mask,
    int32_t* __restrict__           d_state,
    int32_t* __restrict__           d_stats,
    int32_t                         ring_max_blocks,
    int32_t                         max_logical_blocks,
    int32_t                         keep_pct,
    int32_t                         k_budget_override,
    int32_t                         sink_blocks,
    int32_t                         recent_protect_blocks) {
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ int32_t s_k_budget;
  __shared__ int32_t s_full_keep;
  __shared__ int32_t s_recent_cut;
  __shared__ int32_t s_prev_max_blk;
  __shared__ int32_t s_stats[kStatWords];

  __shared__ float   s_best_sc[8];
  __shared__ int32_t s_best_bid[8];
  __shared__ int32_t s_best_slot[8];
  __shared__ int32_t s_best_valid[8];
  __shared__ int32_t s_max_blk[8];
  __shared__ int32_t s_max_valid[8];
  __shared__ int32_t s_cand_cnt;

  if (tid == 0) {
    s_cand_cnt     = 0;
    s_k_budget     = 0;
    s_full_keep    = 0;
    s_recent_cut   = INT32_MAX;
    s_prev_max_blk = INT32_MAX;
    #pragma unroll
    for (int32_t i = 0; i < kStatWords; ++i) s_stats[i] = 0;
  }
  __syncthreads();

  // 1. Clear promote mask and count active un-demoted candidates
  int32_t my_cand = 0;
  for (int32_t sl = tid; sl < ring_max_blocks; sl += 256) {
    d_promote_mask[sl] = 0u;
    const SperlingRingEntry e = d_entries[sl];
    if (e.valid != 0u && e.promoted == 0u && e.logical_blk_id >= 0) {
      my_cand += 1;
    }
  }
  if (my_cand > 0) atomicAdd(&s_cand_cnt, my_cand);
  __syncthreads();

  if (tid == 0) {
    const int32_t n_cand = s_cand_cnt;
    int32_t k_bud = 0;
    if (n_cand > 0) {
      if (k_budget_override >= 0) {
        k_bud = min(n_cand, k_budget_override);
      } else if (keep_pct >= 100) {
        k_bud = n_cand;
      } else {
        k_bud = max(1, (n_cand * keep_pct + 50) / 100);
        if (k_bud > n_cand) k_bud = n_cand;
      }
    }
    s_k_budget  = k_bud;
    s_full_keep = (n_cand > 0 && (k_budget_override < 0 && keep_pct >= 100)) || (n_cand > 0 && k_bud >= n_cand) ? 1 : 0;
  }
  __syncthreads();

  const int32_t k_budget  = s_k_budget;
  const bool    full_keep = (s_full_keep != 0);

  // 2. Compute recent_protect_blocks cutoff (skip when full_keep fast path active)
  if (!full_keep && recent_protect_blocks > 0) {
    for (int32_t r = 0; r < recent_protect_blocks; ++r) {
      const int32_t upper = s_prev_max_blk;
      int32_t mv = 0;
      int32_t mb = -1;
      for (int32_t sl = tid; sl < ring_max_blocks; sl += 256) {
        const SperlingRingEntry e = d_entries[sl];
        if (e.valid != 0u && e.promoted == 0u && e.logical_blk_id >= 0 && e.logical_blk_id < upper) {
          if (!mv || e.logical_blk_id > mb) {
            mv = 1;
            mb = e.logical_blk_id;
          }
        }
      }
      #pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) {
        const int32_t ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
        const int32_t ob = __shfl_xor_sync(0xFFFFFFFFu, mb, off);
        if (ov && (!mv || ob > mb)) {
          mv = 1;
          mb = ob;
        }
      }
      if (lane == 0) {
        s_max_valid[warp] = mv;
        s_max_blk[warp]   = mb;
      }
      __syncthreads();
      if (tid == 0) {
        int32_t wv = 0;
        int32_t wb = -1;
        for (int32_t w = 0; w < 8; ++w) {
          if (s_max_valid[w] && (!wv || s_max_blk[w] > wb)) {
            wv = 1;
            wb = s_max_blk[w];
          }
        }
        if (wv) {
          s_recent_cut   = wb;
          s_prev_max_blk = wb;
        } else {
          s_prev_max_blk = -1;
        }
      }
      __syncthreads();
      if (s_prev_max_blk < 0) break;
    }
  }

  // 3. Exact deterministic top-k selection (skipped completely on k=100% fast path!)
  if (!full_keep && k_budget > 0) {
    for (int32_t round = 0; round < k_budget; ++round) {
      int32_t bv = 0;
      float   bs = -FLT_MAX;
      int32_t bb = -1;
      int32_t bl = ring_max_blocks;
      for (int32_t sl = tid; sl < ring_max_blocks; sl += 256) {
        const SperlingRingEntry e = d_entries[sl];
        if (e.valid != 0u && e.promoted == 0u && e.logical_blk_id >= 0 && d_promote_mask[sl] == 0u) {
          float sc = d_scores[sl];
          if (isnan(sc)) sc = -FLT_MAX;
          if (sperling_is_better_cand(1, sc, e.logical_blk_id, sl, bv, bs, bb, bl)) {
            bv = 1;
            bs = sc;
            bb = e.logical_blk_id;
            bl = sl;
          }
        }
      }
      #pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) {
        const int32_t ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const float   os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
        const int32_t ob = __shfl_xor_sync(0xFFFFFFFFu, bb, off);
        const int32_t ol = __shfl_xor_sync(0xFFFFFFFFu, bl, off);
        if (sperling_is_better_cand(ov, os, ob, ol, bv, bs, bb, bl)) {
          bv = ov;
          bs = os;
          bb = ob;
          bl = ol;
        }
      }
      if (lane == 0) {
        s_best_valid[warp] = bv;
        s_best_sc[warp]    = bs;
        s_best_bid[warp]   = bb;
        s_best_slot[warp]  = bl;
      }
      __syncthreads();
      if (tid == 0) {
        int32_t wv = 0;
        float   ws = -FLT_MAX;
        int32_t wb = -1;
        int32_t wl = ring_max_blocks;
        for (int32_t w = 0; w < 8; ++w) {
          if (sperling_is_better_cand(s_best_valid[w], s_best_sc[w], s_best_bid[w], s_best_slot[w],
                                      wv, ws, wb, wl)) {
            wv = s_best_valid[w];
            ws = s_best_sc[w];
            wb = s_best_bid[w];
            wl = s_best_slot[w];
          }
        }
        if (wv && wl >= 0 && wl < ring_max_blocks) {
          d_promote_mask[wl] = 1u;
        }
      }
      __syncthreads();
    }
  }

  // 4. Apply promotions, TTL decay, and non-pinned expiry
  const int32_t recent_cut = s_recent_cut;
  int32_t loc_prom = 0;
  int32_t loc_surv = 0;
  int32_t loc_evic = 0;
  int32_t loc_pin  = 0;
  int32_t loc_rem  = 0;

  for (int32_t sl = tid; sl < ring_max_blocks; sl += 256) {
    SperlingRingEntry e = d_entries[sl];
    if (e.valid == 0u) continue;
    if (e.promoted != 0u || e.logical_blk_id < 0) {
      loc_rem += 1;
      continue;
    }

    const bool is_promoted = full_keep || (d_promote_mask[sl] != 0u);
    const bool is_protected = (e.pinned != 0u) ||
                              (e.logical_blk_id < sink_blocks) ||
                              (recent_protect_blocks > 0 && e.logical_blk_id >= recent_cut);

    if (is_promoted) {
      if (e.logical_blk_id < max_logical_blocks) {
        d_perm_keep[e.logical_blk_id] = 1u;
        if (d_out_keep_mask != nullptr) {
          d_out_keep_mask[e.logical_blk_id] = 1u;
        }
      }
      e.promoted            = 1u;
      e.valid               = 0u;
      e.ttl_turns_remaining = 0;
      loc_prom += 1;
    } else if (is_protected) {
      loc_pin += 1;
      loc_rem += 1;
    } else {
      e.ttl_turns_remaining -= 1;
      if (e.ttl_turns_remaining <= 0) {
        e.valid               = 0u;
        e.logical_blk_id      = -1;
        e.ttl_turns_remaining = 0;
        e.pinned              = 0u;
        e.promoted            = 0u;
        loc_evic += 1;
      } else {
        loc_surv += 1;
        loc_rem += 1;
      }
    }
    d_entries[sl] = e;
  }

  if (loc_prom > 0) atomicAdd(&s_stats[kStatPromoted], loc_prom);
  if (loc_surv > 0) atomicAdd(&s_stats[kStatSurvivedTtl], loc_surv);
  if (loc_evic > 0) atomicAdd(&s_stats[kStatExpiredEvicted], loc_evic);
  if (loc_pin  > 0) atomicAdd(&s_stats[kStatPinnedKept], loc_pin);
  if (loc_rem  > 0) atomicAdd(&s_stats[kStatRemainingValid], loc_rem);
  __syncthreads();

  if (tid == 0) {
    // Only update active ring count; head, kv_cursor_tok, and last_logical_blk
    // remain strictly at their rolled-back pre-cue snapshot values!
    d_state[kStateCount] = s_stats[kStatRemainingValid];
    if (d_stats != nullptr) {
      #pragma unroll
      for (int32_t i = 0; i < kStatWords; ++i) d_stats[i] = s_stats[i];
    }
  }
}

// =============================================================================
// 2. Host-Side Per-Slot & Runtime Manager (0 B Allocated When Disabled!)
// =============================================================================

struct SperlingRingSlot {
  int32_t ring_max_blocks      = 0;
  int32_t max_logical_blocks   = 0;
  int32_t turn_idx             = 0;
  bool    cue_active           = false;
  int32_t pre_cue_state_host[kStateWords]{};
  size_t  allocated_bytes      = 0;

  SperlingRingEntry* d_entries          = nullptr;  // [ring_max_blocks]
  SperlingRingEntry* d_cue_snap_entries = nullptr;  // [ring_max_blocks]
  float*             d_scores           = nullptr;  // [ring_max_blocks]
  uint8_t*           d_promote_mask     = nullptr;  // [ring_max_blocks]
  uint8_t*           d_perm_keep        = nullptr;  // [max_logical_blocks]
  int32_t*           d_state            = nullptr;  // [kStateWords]
  int32_t*           d_cue_snap_state   = nullptr;  // [kStateWords]
  int32_t*           d_out_slot         = nullptr;  // [1]
  int32_t*           d_out_evicted      = nullptr;  // [1]
  int32_t*           d_stats            = nullptr;  // [kStatWords]
};

struct SperlingRingRuntime {
  SperlingConfig   cfg{};  // Default OFF, fail-closed :8085
  bool             ready              = false;
  int32_t          max_slots          = 0;
  int32_t          ring_max_blocks    = 0;
  int32_t          max_logical_blocks = 0;
  SperlingRingSlot slots[kMaxSlots]{};

  bool is_enabled() const noexcept {
    return ready && cfg.enabled != 0;
  }

  size_t total_allocated_bytes() const noexcept {
    if (!ready) return 0;
    size_t total = 0;
    for (int32_t s = 0; s < max_slots; ++s) total += slots[s].allocated_bytes;
    return total;
  }

  void destroy_slot(int32_t s) noexcept {
    if (s < 0 || s >= kMaxSlots) return;
    auto& st = slots[s];
    if (st.d_entries)          { (void)cudaFree(st.d_entries);          st.d_entries          = nullptr; }
    if (st.d_cue_snap_entries) { (void)cudaFree(st.d_cue_snap_entries); st.d_cue_snap_entries = nullptr; }
    if (st.d_scores)           { (void)cudaFree(st.d_scores);           st.d_scores           = nullptr; }
    if (st.d_promote_mask)     { (void)cudaFree(st.d_promote_mask);     st.d_promote_mask     = nullptr; }
    if (st.d_perm_keep)        { (void)cudaFree(st.d_perm_keep);        st.d_perm_keep        = nullptr; }
    if (st.d_state)            { (void)cudaFree(st.d_state);            st.d_state            = nullptr; }
    if (st.d_cue_snap_state)   { (void)cudaFree(st.d_cue_snap_state);   st.d_cue_snap_state   = nullptr; }
    if (st.d_out_slot)         { (void)cudaFree(st.d_out_slot);         st.d_out_slot         = nullptr; }
    if (st.d_out_evicted)      { (void)cudaFree(st.d_out_evicted);      st.d_out_evicted      = nullptr; }
    if (st.d_stats)            { (void)cudaFree(st.d_stats);            st.d_stats            = nullptr; }
    st = SperlingRingSlot{};
  }

  void destroy() noexcept {
    for (int32_t s = 0; s < kMaxSlots; ++s) destroy_slot(s);
    ready              = false;
    max_slots          = 0;
    ring_max_blocks    = 0;
    max_logical_blocks = 0;
    cfg                = SperlingConfig{};
  }

  ~SperlingRingRuntime() { destroy(); }

  SperlingStatus init(const SperlingConfig& in_cfg, int32_t slots_n, int32_t max_blk64) noexcept {
    destroy();
    const SperlingStatus vst = in_cfg.validate();
    if (vst == SPERLING_DISABLED) {
      cfg = in_cfg;
      return SPERLING_DISABLED;  // 0 B allocated!
    }
    if (vst != SPERLING_OK) {
      return vst;  // Fail closed!
    }
    if (slots_n <= 0 || slots_n > kMaxSlots || max_blk64 <= 0) {
      return SPERLING_ERR_INVALID_ARG;
    }

    cfg                = in_cfg;
    max_slots          = slots_n;
    ring_max_blocks    = cfg.ring_max_tok / kBlkTok;
    max_logical_blocks = max_blk64;
    ready              = true;
    return SPERLING_OK;
  }

  SperlingStatus ensure_slot_ready(int32_t s, cudaStream_t stream = nullptr) noexcept {
    if (!is_enabled()) return SPERLING_DISABLED;
    if (s < 0 || s >= max_slots) return SPERLING_ERR_INVALID_ARG;
    auto& st = slots[s];
    if (st.d_entries != nullptr) return SPERLING_OK;

    const size_t b_entries = static_cast<size_t>(ring_max_blocks) * sizeof(SperlingRingEntry);
    const size_t b_scores  = static_cast<size_t>(ring_max_blocks) * sizeof(float);
    const size_t b_pmask   = static_cast<size_t>(ring_max_blocks) * sizeof(uint8_t);
    const size_t b_perm    = static_cast<size_t>(max_logical_blocks) * sizeof(uint8_t);
    const size_t b_state   = static_cast<size_t>(kStateWords) * sizeof(int32_t);
    const size_t b_stats   = static_cast<size_t>(kStatWords) * sizeof(int32_t);

    if (cudaMalloc(&st.d_entries, b_entries) != cudaSuccess ||
        cudaMalloc(&st.d_cue_snap_entries, b_entries) != cudaSuccess ||
        cudaMalloc(&st.d_scores, b_scores) != cudaSuccess ||
        cudaMalloc(&st.d_promote_mask, b_pmask) != cudaSuccess ||
        cudaMalloc(&st.d_perm_keep, b_perm) != cudaSuccess ||
        cudaMalloc(&st.d_state, b_state) != cudaSuccess ||
        cudaMalloc(&st.d_cue_snap_state, b_state) != cudaSuccess ||
        cudaMalloc(&st.d_out_slot, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&st.d_out_evicted, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&st.d_stats, b_stats) != cudaSuccess) {
      destroy_slot(s);
      return SPERLING_ERR_OOM;
    }

    st.ring_max_blocks    = ring_max_blocks;
    st.max_logical_blocks = max_logical_blocks;
    st.allocated_bytes    = (b_entries * 2u) + b_scores + b_pmask + b_perm +
                            (b_state * 2u) + (sizeof(int32_t) * 2u) + b_stats;
    return reset_slot(s, stream);
  }

  SperlingStatus reset_slot(int32_t s, cudaStream_t stream = nullptr) noexcept {
    if (!is_enabled()) return SPERLING_DISABLED;
    if (s < 0 || s >= max_slots) return SPERLING_ERR_INVALID_ARG;
    auto& st = slots[s];
    if (st.d_entries == nullptr) return SPERLING_OK;

    const int32_t blocks = (st.ring_max_blocks + 255) / 256;
    k_sperling_init_entries<<<blocks, 256u, 0, stream>>>(
        st.d_entries, st.d_scores, st.ring_max_blocks);
    k_sperling_init_entries<<<blocks, 256u, 0, stream>>>(
        st.d_cue_snap_entries, st.d_scores, st.ring_max_blocks);

    const int32_t init_state[kStateWords] = {0, 0, 0, -1};
    if (cudaMemcpyAsync(st.d_state, init_state, sizeof(init_state),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(st.d_cue_snap_state, init_state, sizeof(init_state),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemsetAsync(st.d_perm_keep, 0,
                        static_cast<size_t>(st.max_logical_blocks) * sizeof(uint8_t),
                        stream) != cudaSuccess ||
        cudaMemsetAsync(st.d_promote_mask, 0,
                        static_cast<size_t>(st.ring_max_blocks) * sizeof(uint8_t),
                        stream) != cudaSuccess ||
        cudaMemsetAsync(st.d_stats, 0,
                        static_cast<size_t>(kStatWords) * sizeof(int32_t),
                        stream) != cudaSuccess) {
      return SPERLING_ERR_CUDA;
    }

    st.turn_idx   = 0;
    st.cue_active = false;
    std::memcpy(st.pre_cue_state_host, init_state, sizeof(init_state));
    return SPERLING_OK;
  }

  SperlingStatus append_ring_block(
      int32_t      s,
      int32_t      logical_blk_id,
      int32_t      ttl_turns_override = -1,
      int32_t      pinned_override    = -1,
      int32_t      new_kv_cursor_tok  = -1,
      cudaStream_t stream             = nullptr) noexcept {
    if (!is_enabled()) return SPERLING_DISABLED;
    if (s < 0 || s >= max_slots || logical_blk_id < 0 || logical_blk_id >= max_logical_blocks) {
      return SPERLING_ERR_INVALID_ARG;
    }
    const SperlingStatus est = ensure_slot_ready(s, stream);
    if (est != SPERLING_OK) return est;

    auto& st = slots[s];
    if (st.cue_active) return SPERLING_ERR_STATE;

    const int32_t ttl    = (ttl_turns_override >= 1) ? ttl_turns_override : cfg.ttl_turns;
    const int32_t pinned = (pinned_override >= 0) ? ((pinned_override != 0) ? 1 : 0)
                                                  : ((logical_blk_id < cfg.sink_blocks) ? 1 : 0);

    k_sperling_append_ring_block<<<1u, 1u, 0, stream>>>(
        st.d_entries, st.d_scores, st.d_state, st.d_out_slot, st.d_out_evicted,
        st.ring_max_blocks, logical_blk_id, ttl, pinned, new_kv_cursor_tok);
    return (cudaGetLastError() == cudaSuccess) ? SPERLING_OK : SPERLING_ERR_CUDA;
  }

  // Snapshot pre-cue KV cursor and ring entries BEFORE forwarding Q_{t+1}.
  SperlingStatus begin_cue_snapshot(int32_t s, cudaStream_t stream = nullptr) noexcept {
    if (!is_enabled()) return SPERLING_DISABLED;
    if (s < 0 || s >= max_slots) return SPERLING_ERR_INVALID_ARG;
    const SperlingStatus est = ensure_slot_ready(s, stream);
    if (est != SPERLING_OK) return est;

    auto& st = slots[s];
    const size_t b_entries = static_cast<size_t>(st.ring_max_blocks) * sizeof(SperlingRingEntry);
    if (cudaMemcpyAsync(st.d_cue_snap_entries, st.d_entries, b_entries,
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(st.d_cue_snap_state, st.d_state,
                        static_cast<size_t>(kStateWords) * sizeof(int32_t),
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(st.pre_cue_state_host, st.d_state,
                        static_cast<size_t>(kStateWords) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
      return SPERLING_ERR_CUDA;
    }
    st.cue_active = true;
    return SPERLING_OK;
  }

  // Retroactively score ring blocks using follow-up query Q_{t+1}.
  // Always reads d_cue_snap_entries when cue_active == true so temporary cue
  // mutations cannot contaminate scoring.
  SperlingStatus retro_score_ring_blocks(
      int32_t              s,
      const __nv_bfloat16* d_q_cue,
      const __nv_bfloat16* d_ring_k,
      int32_t              M_q,
      int32_t              cue_pos_start,
      float                attn_scale_override = 0.0f,
      int32_t              accumulate          = 0,
      cudaStream_t         stream              = nullptr) noexcept {
    if (!is_enabled()) return SPERLING_DISABLED;
    if (s < 0 || s >= max_slots || !d_q_cue || !d_ring_k || M_q <= 0 || cue_pos_start < 0) {
      return SPERLING_ERR_INVALID_ARG;
    }
    const auto& st = slots[s];
    if (st.d_entries == nullptr) return SPERLING_ERR_STATE;

    const SperlingRingEntry* src_entries = st.cue_active ? st.d_cue_snap_entries : st.d_entries;
    const float scale = (attn_scale_override > 0.0f) ? attn_scale_override : cfg.attn_scale;

    k_sperling_retro_score_ring_blocks<<<static_cast<unsigned>(st.ring_max_blocks), 256u, 0, stream>>>(
        d_q_cue, d_ring_k, src_entries, st.d_scores,
        st.ring_max_blocks, M_q, cue_pos_start, scale, cfg.use_max_agg, accumulate);
    return (cudaGetLastError() == cudaSuccess) ? SPERLING_OK : SPERLING_ERR_CUDA;
  }

  // Strictly restore pre-cue KV cursor and ring entries without promoting.
  SperlingStatus rollback_cue_snapshot(int32_t s, cudaStream_t stream = nullptr) noexcept {
    if (!is_enabled()) return SPERLING_DISABLED;
    if (s < 0 || s >= max_slots) return SPERLING_ERR_INVALID_ARG;
    auto& st = slots[s];
    if (!st.cue_active || st.d_entries == nullptr) return SPERLING_ERR_STATE;

    const int32_t blocks = (st.ring_max_blocks + 255) / 256;
    k_sperling_restore_cue_snapshot<<<blocks, 256u, 0, stream>>>(
        st.d_entries, st.d_cue_snap_entries,
        st.d_state, st.d_cue_snap_state, st.ring_max_blocks);
    st.cue_active = false;
    return (cudaGetLastError() == cudaSuccess) ? SPERLING_OK : SPERLING_ERR_CUDA;
  }

  // Restore pre-cue cursor/state bit-for-bit, promote top-k ring blocks into
  // permanent retention marks (d_perm_keep + optional d_out_keep_mask), decay
  // TTL on un-promoted unpinned blocks, and evict expired blocks.
  SperlingStatus commit_promoted_and_rollback_cue(
      int32_t              s,
      uint8_t*             d_out_keep_mask   = nullptr,
      SperlingCommitStats* out_stats         = nullptr,
      int32_t              k_budget_override = -1,
      cudaStream_t         stream            = nullptr) noexcept {
    if (!is_enabled()) return SPERLING_DISABLED;
    if (s < 0 || s >= max_slots) return SPERLING_ERR_INVALID_ARG;
    auto& st = slots[s];
    if (!st.cue_active || st.d_entries == nullptr) return SPERLING_ERR_STATE;

    const int32_t blocks = (st.ring_max_blocks + 255) / 256;
    k_sperling_restore_cue_snapshot<<<blocks, 256u, 0, stream>>>(
        st.d_entries, st.d_cue_snap_entries,
        st.d_state, st.d_cue_snap_state, st.ring_max_blocks);

    k_sperling_commit_ring_promotions<<<1u, 256u, 0, stream>>>(
        st.d_entries, st.d_scores, st.d_promote_mask, st.d_perm_keep,
        d_out_keep_mask, st.d_state, st.d_stats,
        st.ring_max_blocks, st.max_logical_blocks,
        cfg.keep_pct, k_budget_override,
        cfg.sink_blocks, cfg.recent_protect_blocks);

    if (cudaGetLastError() != cudaSuccess) return SPERLING_ERR_CUDA;

    st.cue_active = false;
    st.turn_idx  += 1;

    if (out_stats != nullptr) {
      int32_t h_stats[kStatWords]{};
      int32_t h_state[kStateWords]{};
      if (cudaMemcpyAsync(h_stats, st.d_stats, sizeof(h_stats),
                          cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
          cudaMemcpyAsync(h_state, st.d_state, sizeof(h_state),
                          cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
          cudaStreamSynchronize(stream) != cudaSuccess) {
        return SPERLING_ERR_CUDA;
      }
      out_stats->n_promoted               = h_stats[kStatPromoted];
      out_stats->n_survived_ttl           = h_stats[kStatSurvivedTtl];
      out_stats->n_expired_evicted        = h_stats[kStatExpiredEvicted];
      out_stats->n_pinned_kept            = h_stats[kStatPinnedKept];
      out_stats->n_remaining_valid        = h_stats[kStatRemainingValid];
      out_stats->n_candidates             = h_stats[kStatPromoted] + h_stats[kStatSurvivedTtl] +
                                            h_stats[kStatExpiredEvicted] + h_stats[kStatPinnedKept];
      out_stats->used_full_keep_fast_path =
          ((k_budget_override < 0 && cfg.keep_pct >= 100) ||
           (out_stats->n_candidates > 0 && k_budget_override >= out_stats->n_candidates)) ? 1 : 0;
      out_stats->kv_cursor_after_rollback = h_state[kStateKvCursorTok];
    }
    return SPERLING_OK;
  }
};

}  // namespace glimmer_sperling

#endif  // STRATA_GLIMMER_SPERLING_RING_CUH
