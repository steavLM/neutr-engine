// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_hyperflash_policy.h — Pure Host/Device Reflexive Hyper-Flash Policy,
//   Latency-Model Guard, Draft-Offer Accounting & Shared-SAM Sentinel Helpers
//
// Shared single-source-of-truth helpers compiled identically by both NVCC
// (inside `engines/glimmer/*.cuh`) and plain C++20 host unit tests (zero CUDA
// headers required when `__CUDACC__` is not defined).
// =============================================================================
#pragma once
#ifndef STRATA_GLIMMER_HYPERFLASH_POLICY_H
#define STRATA_GLIMMER_HYPERFLASH_POLICY_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#if defined(__CUDACC__)
#define GLIMMER_HF_HD __host__ __device__ __forceinline__
#else
#define GLIMMER_HF_HD inline
#endif

namespace glimmer_hf_policy {

// =============================================================================
// 1. Wave 9 / Hyper-Flash Burst-1, Shared-Hint, SAM-Bypass & ZE Unlock Policy
// =============================================================================

static constexpr float   kSamBypassHighConfP1      = 0.99f;
static constexpr int32_t kSharedSamRingCapacity    = 131072;
static constexpr int32_t kSharedSamNgTableSize     = 131072;
static constexpr int32_t kSamSeedStageTokens       = 8192;   // 32 KiB dedicated H2D stage
static constexpr int32_t kSamSeedPinnedRingSlots   = 4;      // 4 x 32 KiB = 128 KiB event-guarded pinned bounce ring
static constexpr int32_t kSamBoundarySentinel      = -1;
static constexpr int32_t kHyperFlashMaxFront       = 96;     // Best-first frontier capacity (recycled + min-evict)

// Latency observation bitmask indices inside HyperFlashLatencyModel::obs_mask
static constexpr uint32_t kLatObsFlashBit = 1u << 0;
static constexpr uint32_t kLatObsVer16Bit = 1u << 1;
static constexpr uint32_t kLatObsVer32Bit = 1u << 2;
static constexpr uint32_t kLatObsVer48Bit = 1u << 3;
static constexpr uint32_t kLatObsVer64Bit = 1u << 4;

static constexpr uint32_t kLatModeTagGreedy = 0u;
static constexpr uint32_t kLatModeTagZe     = 1u;

// Observe a completed speculative burst in Wave9ColdProseController.
// When `sam_bypass_rounds > 0` and `calibrated_root_p1 < 0.0f` (because DFlash-2
// was bypassed and `d_root_p1` stayed at its `-1.0f` sentinel), treat the burst as
// high confidence (`0.99f`) so `M64_SAM_EXTEND` unlocks immediately instead of
// staying locked behind the default `0.78f < 0.85f` prior.
inline void update_wave9_sam_bypass_confidence(
    float&  acc_ema,
    float&  last_root_p1,
    float   obs_avg_acc,
    float   calibrated_root_p1,
    float   high_acc_ema_thresh,
    float   wide_root_p1_thresh,
    int32_t sam_bypass_rounds) noexcept {
  if (calibrated_root_p1 >= 0.0f && calibrated_root_p1 <= 1.0f) {
    last_root_p1 = calibrated_root_p1;
  } else if (sam_bypass_rounds > 0) {
    last_root_p1 = kSamBypassHighConfP1;
  }
  if (sam_bypass_rounds > 0 && obs_avg_acc >= 4.0f && acc_ema < high_acc_ema_thresh) {
    acc_ema = high_acc_ema_thresh;
  }
  if (((obs_avg_acc >= 7.0f && last_root_p1 >= wide_root_p1_thresh) ||
       (obs_avg_acc >= 6.0f && last_root_p1 >= 0.80f)) &&
      acc_ema < high_acc_ema_thresh) {
    acc_ema = high_acc_ema_thresh;
  }
}

// Greedy Burst-1 / seeded-hint Hyper-Flash unlock predicate.
// Prevents Wave9ColdProseController's default Burst-1 prior (`acc_ema=3.2`,
// `last_root_p1=0.78 < 0.85` -> `is_cold_or_low=true`) from locking out
// Hyper-Flash when `hyperflash_max_hops >= 3` or when `sam_shared_slot` has
// seeded `"spec_draft_hint"` tokens.
inline bool should_unlock_greedy_hyperflash(
    bool    kv_allows_cascade,
    int32_t max_new_tokens,
    int32_t hyperflash_max_hops,
    int32_t rounds_seen,
    bool    effort_none_locked,
    bool    is_cold_or_low,
    bool    is_high_acc,
    bool    prefer_cascade_on_high,
    bool    skip_cascade_1x_highsm,
    bool    shared_sam_seeded) noexcept {
  if (!kv_allows_cascade || max_new_tokens <= 16 || skip_cascade_1x_highsm || effort_none_locked) {
    return false;
  }
  if (shared_sam_seeded && (rounds_seen == 0 || !is_cold_or_low)) {
    return true;
  }
  if (hyperflash_max_hops >= 3 && rounds_seen == 0) {
    return true;
  }
  return is_high_acc && prefer_cascade_on_high && (max_new_tokens > 24);
}

// Sampled Zero-Entropy (`SPEC_SAMPLED_ZE`, temperature > 0 on :8085 SAFE) unlock predicate.
inline bool should_unlock_ze_hyperflash(
    bool    is_ze_mode,
    bool    kv_allows_cascade,
    int32_t max_new_tokens,
    bool    skip_cascade_1x_highsm) noexcept {
  return is_ze_mode && kv_allows_cascade && (max_new_tokens > 16) && !skip_cascade_1x_highsm;
}

inline int32_t hyperflash_target_m_for_hops(int32_t hyperflash_max_hops) noexcept {
  if (hyperflash_max_hops >= 4) return 64;
  if (hyperflash_max_hops >= 3) return 48;
  if (hyperflash_max_hops >= 2) return 32;
  return 16;
}

// =============================================================================
// 2. Non-Shadowing Latency Resolution & %globaltimer EMA Update
// =============================================================================

struct EffectiveHyperFlashLatencies {
  float t_flash_ms = 7.0f;
  float t_ver16_ms = 55.4f;
  float t_ver32_ms = 65.0f;
  float t_ver48_ms = 70.0f;
  float t_ver64_ms = 75.0f;
};

// Selects each latency entry from the live device EMA ONLY when:
//   1. `has_live` is true,
//   2. `live_mode_tag == cfg_mode_tag` (greedy vs ZE isolation), AND
//   3. The corresponding observation bit in `live_obs_mask` has actually been
//      populated by `%globaltimer` (or explicit telemetry update).
// Otherwise preserves `cfg_t_*_ms` verbatim so unmeasured startup defaults never
// shadow per-mode or user-configured `cfg.hyperflash_cfg.t_ver*_ms`.
GLIMMER_HF_HD EffectiveHyperFlashLatencies resolve_hyperflash_latencies(
    bool     has_live,
    uint32_t live_obs_mask,
    uint32_t live_mode_tag,
    uint32_t cfg_mode_tag,
    float    live_flash_ms,
    float    live_ver16_ms,
    float    live_ver32_ms,
    float    live_ver48_ms,
    float    live_ver64_ms,
    float    cfg_flash_ms,
    float    cfg_ver16_ms,
    float    cfg_ver32_ms,
    float    cfg_ver48_ms,
    float    cfg_ver64_ms) noexcept {
  EffectiveHyperFlashLatencies out{};
  const bool mode_ok = has_live && (live_mode_tag == cfg_mode_tag);
  out.t_flash_ms = (mode_ok && ((live_obs_mask & kLatObsFlashBit) != 0u)) ? live_flash_ms : cfg_flash_ms;
  out.t_ver16_ms = (mode_ok && ((live_obs_mask & kLatObsVer16Bit) != 0u)) ? live_ver16_ms : cfg_ver16_ms;
  out.t_ver32_ms = (mode_ok && ((live_obs_mask & kLatObsVer32Bit) != 0u)) ? live_ver32_ms : cfg_ver32_ms;
  out.t_ver48_ms = (mode_ok && ((live_obs_mask & kLatObsVer48Bit) != 0u)) ? live_ver48_ms : cfg_ver48_ms;
  out.t_ver64_ms = (mode_ok && ((live_obs_mask & kLatObsVer64Bit) != 0u)) ? live_ver64_ms : cfg_ver64_ms;
  return out;
}

GLIMMER_HF_HD void update_single_lat_ema(
    float&    field_ms,
    uint32_t& obs_mask,
    uint32_t  bit,
    float     obs_ms,
    float     min_valid_ms,
    float     max_valid_ms,
    float     alpha) noexcept {
  if (!(obs_ms > min_valid_ms && obs_ms < max_valid_ms)) return;
  if ((obs_mask & bit) == 0u) {
    field_ms = obs_ms;
    obs_mask |= bit;
  } else {
    const float keep = 1.0f - alpha;
    field_ms = keep * field_ms + alpha * obs_ms;
  }
}

// =============================================================================
// 3. Exact `drafts_offered` Accounting Invariant (`drafts_accepted <= drafts_offered`)
// =============================================================================

inline uint64_t compute_burst_drafts_offered(
    int32_t  rounds_executed,
    int32_t  draft_k,
    int32_t  active_verify_m,
    int32_t  n_accepted,
    uint64_t exact_dev_offered = 0ULL) noexcept {
  const uint64_t rds = static_cast<uint64_t>(rounds_executed > 0 ? rounds_executed : 1);
  const int32_t  eff_k = (draft_k > 0) ? draft_k : 0;
  const int32_t  m_off = (active_verify_m > 1) ? (active_verify_m - 1) : eff_k;
  const int32_t  per_round_k = (m_off > eff_k) ? m_off : eff_k;
  uint64_t offered = (exact_dev_offered > 0ULL)
      ? exact_dev_offered
      : (rds * static_cast<uint64_t>(per_round_k));
  const uint64_t acc_u64 = static_cast<uint64_t>(n_accepted > 0 ? n_accepted : 0);
  if (offered < acc_u64) offered = acc_u64;
  return offered;
}

// =============================================================================
// 4. Shared-SAM Boundary-Sentinel Reference Hash & Ingest Model (Host-Testable)
//    Bit-identical hash math to `strata_glimmer_ngram_sam.cuh::ngram_sam_detail`!
// =============================================================================

GLIMMER_HF_HD uint64_t sam_splitmix64(uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

GLIMMER_HF_HD uint64_t sam_ng_hash_step(uint64_t acc, int32_t tok) noexcept {
  const uint64_t u = static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 0x9e3779b97f4a7c15ULL;
  acc ^= sam_splitmix64(u);
  acc = (acc << 27) | (acc >> 37);
  return acc * 0x94d049bb133111ebULL + 0x517cc1b727220a95ULL;
}

GLIMMER_HF_HD uint64_t sam_ng_hash_final(uint64_t acc, uint32_t len) noexcept {
  return sam_splitmix64(acc ^ (static_cast<uint64_t>(len) * 0xff51afd7ed558ccdULL));
}

GLIMMER_HF_HD uint32_t sam_ng_tag(uint64_t h, uint32_t len) noexcept {
  const uint32_t t = static_cast<uint32_t>((h >> 32) ^ (len * 0x27d4eb2du));
  return (t == 0u) ? 1u : t;
}

GLIMMER_HF_HD uint64_t sam_ng_pack(uint32_t tag, uint32_t pos) noexcept {
  return (static_cast<uint64_t>(tag) << 32) | static_cast<uint64_t>(pos);
}

GLIMMER_HF_HD uint32_t sam_ng_unpack_tag(uint64_t ent) noexcept {
  return static_cast<uint32_t>(ent >> 32);
}

GLIMMER_HF_HD uint32_t sam_ng_unpack_pos(uint64_t ent) noexcept {
  return static_cast<uint32_t>(ent & 0xFFFFFFFFULL);
}

// Pure-host mirror of `sam_shared_slot` (`enable_sam = false`, `ring_cap = 131072`,
// `-1` boundary sentinel between consecutive seeds, packed atomic `(tag32, pos32)` table,
// zero cross-hint 3..8-grams).
struct SharedSamHostModel {
  uint32_t              ring_cap   = static_cast<uint32_t>(kSharedSamRingCapacity);
  uint32_t              ring_mask  = static_cast<uint32_t>(kSharedSamRingCapacity - 1);
  uint32_t              ng_mask    = static_cast<uint32_t>(kSharedSamNgTableSize - 1);
  bool                  enable_sam = false;
  uint32_t              ring_len   = 0u;
  std::vector<int32_t>  ring_toks;
  std::vector<uint64_t> ng_entries;

  SharedSamHostModel() { init(); }

  void init(uint32_t cap = static_cast<uint32_t>(kSharedSamRingCapacity),
            uint32_t ng_sz = static_cast<uint32_t>(kSharedSamNgTableSize)) {
    ring_cap   = cap;
    ring_mask  = cap - 1u;
    ng_mask    = ng_sz - 1u;
    enable_sam = false;
    ring_len   = 0u;
    ring_toks.assign(cap, kSamBoundarySentinel);
    ng_entries.assign(ng_sz, 0ULL);
  }

  // Mirrors `glimmer_sam_seed(..., shared=1)` parallel copy + 3..8-gram index:
  // inserts a `-1` boundary sentinel when `ring_len > 0` before copying `tokens`.
  void seed_shared(const int32_t* tokens, int32_t n_tokens) {
    if (tokens == nullptr || n_tokens <= 0) return;
    uint32_t base = ring_len;
    if (base > 0u) {
      ring_toks[base & ring_mask] = kSamBoundarySentinel;
      base += 1u;
    }
    for (int32_t i = 0; i < n_tokens; ++i) {
      ring_toks[(base + static_cast<uint32_t>(i)) & ring_mask] = tokens[i];
    }
    const uint32_t new_len = base + static_cast<uint32_t>(n_tokens);
    // Parallel-equivalent 3..8-gram indexing over [base .. new_len - 1], stopping at any tok < 0.
    for (int32_t i = 0; i < n_tokens; ++i) {
      const uint32_t pos   = base + static_cast<uint32_t>(i);
      const uint32_t avail = pos + 1u;
      const uint32_t max_n = (avail < 8u) ? avail : 8u;
      uint64_t acc = 0ULL;
      for (uint32_t len = 1u; len <= max_n; ++len) {
        const int32_t t = ring_toks[(pos - (len - 1u)) & ring_mask];
        if (t < 0) break;  // Boundary sentinel blocks ALL cross-hint n-grams!
        acc = sam_ng_hash_step(acc, t);
        if (len >= 3u) {
          const uint64_t h   = sam_ng_hash_final(acc, len);
          const uint32_t b0  = static_cast<uint32_t>(h) & ng_mask;
          const uint32_t tag = sam_ng_tag(h, len);
          uint32_t dst_idx   = b0;
          uint32_t oldest    = 0xFFFFFFFFu;
          for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t idx = (b0 + p) & ng_mask;
            const uint64_t ent = ng_entries[idx];
            const uint32_t k   = sam_ng_unpack_tag(ent);
            if (k == 0u || k == tag) {
              dst_idx = idx;
              break;
            }
            const uint32_t ep = sam_ng_unpack_pos(ent);
            if (ep < oldest) {
              oldest  = ep;
              dst_idx = idx;
            }
          }
          ng_entries[dst_idx] = sam_ng_pack(tag, pos);
        }
      }
    }
    ring_len = new_len;
  }

  // Exact 3..8-gram presence check against the hash table & ring (verifies zero
  // cross-hint / sentinel-touching entries were ever indexed).
  bool has_ngram(const int32_t* seq, int32_t n) const {
    if (seq == nullptr || n < 3 || n > 8 || ring_len < static_cast<uint32_t>(n)) {
      return false;
    }
    uint64_t acc = 0ULL;
    for (int32_t len = 1; len <= n; ++len) {
      const int32_t t = seq[n - len];
      acc = sam_ng_hash_step(acc, t);
    }
    const uint64_t h   = sam_ng_hash_final(acc, static_cast<uint32_t>(n));
    const uint32_t b0  = static_cast<uint32_t>(h) & ng_mask;
    const uint32_t tag = sam_ng_tag(h, static_cast<uint32_t>(n));
    const uint32_t win_start = (ring_len > ring_cap) ? (ring_len - ring_cap) : 0u;
    for (uint32_t p = 0u; p < 4u; ++p) {
      const uint32_t idx = (b0 + p) & ng_mask;
      const uint64_t ent = ng_entries[idx];
      if (sam_ng_unpack_tag(ent) != tag) continue;
      const uint32_t cand_end = sam_ng_unpack_pos(ent);
      if (cand_end < win_start || cand_end >= ring_len) continue;
      if (cand_end - win_start + 1u < static_cast<uint32_t>(n)) continue;
      bool match = true;
      for (int32_t k = 0; k < n; ++k) {
        const int32_t tc = ring_toks[(cand_end - static_cast<uint32_t>(k)) & ring_mask];
        if (tc != seq[n - 1 - k]) {
          match = false;
          break;
        }
      }
      if (match) return true;
    }
    return false;
  }

  // Probe query suffix `query[0..q_len-1]` against `ring_toks` + `ng_keys`/`ng_pos`.
  // Returns continuation tokens in `out_cont` (capped at `max_cont`, stopping at `-1`).
  int32_t probe_suffix(
      const int32_t* query,
      int32_t        q_len,
      int32_t        min_match_len,
      int32_t        max_cont,
      std::vector<int32_t>& out_cont) const {
    out_cont.clear();
    if (query == nullptr || q_len < min_match_len || ring_len < static_cast<uint32_t>(min_match_len)) {
      return 0;
    }
    const uint32_t win_start = (ring_len > ring_cap) ? (ring_len - ring_cap) : 0u;
    const uint32_t max_n     = (static_cast<uint32_t>(q_len) < 8u) ? static_cast<uint32_t>(q_len) : 8u;

    uint32_t best_mlen = 0u;
    uint32_t best_pos  = 0u;
    uint64_t acc = 0ULL;
    for (uint32_t len = 1u; len <= max_n; ++len) {
      const int32_t t = query[q_len - static_cast<int32_t>(len)];
      if (t < 0) break;
      acc = sam_ng_hash_step(acc, t);
      if (len >= 3u) {
        const uint64_t h   = sam_ng_hash_final(acc, len);
        const uint32_t b0  = static_cast<uint32_t>(h) & ng_mask;
        const uint32_t tag = sam_ng_tag(h, len);
        for (uint32_t p = 0u; p < 4u; ++p) {
          const uint32_t idx = (b0 + p) & ng_mask;
          const uint64_t ent = ng_entries[idx];
          if (sam_ng_unpack_tag(ent) != tag) continue;
          const uint32_t cand_end = sam_ng_unpack_pos(ent);
          if (cand_end < win_start || cand_end >= ring_len - 1u) continue;
          uint32_t ext = 0u;
          const uint32_t max_ext = std::min<uint32_t>(
              32u, std::min<uint32_t>(cand_end - win_start + 1u, static_cast<uint32_t>(q_len)));
          while (ext < max_ext) {
            const int32_t tc = ring_toks[(cand_end - ext) & ring_mask];
            const int32_t tq = query[q_len - 1 - static_cast<int32_t>(ext)];
            if (tc < 0 || tq < 0 || tc != tq) break;
            ++ext;
          }
          if (ext >= static_cast<uint32_t>(min_match_len) && ext >= len) {
            if (ext > best_mlen || (ext == best_mlen && cand_end > best_pos)) {
              best_mlen = ext;
              best_pos  = cand_end;
            }
          }
        }
      }
    }
    if (best_mlen < static_cast<uint32_t>(min_match_len)) return 0;
    const uint32_t avail = ring_len - 1u - best_pos;
    const uint32_t lim   = std::min<uint32_t>(avail, static_cast<uint32_t>(max_cont));
    for (uint32_t k = 0u; k < lim; ++k) {
      const int32_t tok = ring_toks[(best_pos + 1u + k) & ring_mask];
      if (tok < 0) break;  // Never bleed past `-1` boundary sentinel!
      out_cont.push_back(tok);
    }
    return static_cast<int32_t>(best_mlen);
  }
};

// =============================================================================
// 5. Pure-Host Mirror of `k_glimmer_build_hyperflash_tree64` 96-Slot Frontier
//    Verifies popped-slot recycling + min-priority eviction prevents Hop-4
//    depth 49..60 truncation on M64_4HOP & high-branching ZE/PASTree!
// =============================================================================

struct HyperFlashFrontierEntry {
  float   prio  = -1.0e30f;
  int32_t tok   = 0;
  int32_t par   = -1;
  int32_t dep   = 0;
  uint8_t flags = 0u;  // bit0=used (popped), bit1=is_primary_spine
};

struct HyperFlashFrontier96 {
  HyperFlashFrontierEntry slots[kHyperFlashMaxFront]{};
  int32_t                 f_cnt        = 0;
  int32_t                 recycled_cnt = 0;
  int32_t                 evicted_cnt  = 0;
  int32_t                 dropped_cnt  = 0;

  void reset() noexcept {
    f_cnt        = 0;
    recycled_cnt = 0;
    evicted_cnt  = 0;
    dropped_cnt  = 0;
    for (int32_t i = 0; i < kHyperFlashMaxFront; ++i) slots[i] = HyperFlashFrontierEntry{};
  }

  // Exact host equivalent of `push_step_children` slot allocation in
  // `strata_glimmer_hyperflash.cuh`:
  //   1. Append while `f_cnt < 96`,
  //   2. Else recycle lowest-index popped slot `(flags & 1u) != 0u`,
  //   3. Else find lowest-priority live slot `worst_fi` (tie: highest index) and
  //      evict iff `prio > slots[worst_fi].prio`.
  bool push(float prio, int32_t tok, int32_t par, int32_t dep, bool is_primary) noexcept {
    int32_t dst_fi = -1;
    if (f_cnt < kHyperFlashMaxFront) {
      dst_fi = f_cnt++;
    } else {
      for (int32_t fi = 0; fi < kHyperFlashMaxFront; ++fi) {
        if ((slots[fi].flags & 1u) != 0u) {
          dst_fi = fi;
          ++recycled_cnt;
          break;
        }
      }
      if (dst_fi < 0) {
        float   worst_p  = 3.402823466e+38f;
        int32_t worst_fi = -1;
        for (int32_t fi = 0; fi < kHyperFlashMaxFront; ++fi) {
          const float p = slots[fi].prio;
          if (p < worst_p || (p == worst_p && fi > worst_fi)) {
            worst_p  = p;
            worst_fi = fi;
          }
        }
        if (worst_fi >= 0 && prio > worst_p) {
          dst_fi = worst_fi;
          ++evicted_cnt;
        }
      }
    }
    if (dst_fi < 0) {
      ++dropped_cnt;
      return false;
    }
    slots[dst_fi].prio  = prio;
    slots[dst_fi].tok   = tok;
    slots[dst_fi].par   = par;
    slots[dst_fi].dep   = dep;
    slots[dst_fi].flags = is_primary ? 2u : 0u;
    return true;
  }

  // Exact host equivalent of `pop_best_frontier`
  int32_t pop_best() noexcept {
    float   best_p  = -3.402823466e+38f;
    int32_t best_fi = -1;
    for (int32_t fi = 0; fi < f_cnt; ++fi) {
      if ((slots[fi].flags & 1u) == 0u) {
        const float p = slots[fi].prio;
        if (best_fi < 0 || p > best_p || (p == best_p && fi < best_fi)) {
          best_p  = p;
          best_fi = fi;
        }
      }
    }
    if (best_fi >= 0) {
      slots[best_fi].flags |= 1u;
    }
    return best_fi;
  }
};

// =============================================================================
// 6. Non-Sticky SM-Quota Profile Policy (NEW-P2-4, Host-Testable Mirror)
// =============================================================================

struct SmQuotaProfileState {
  int32_t num_sms           = 48;  // Immutable physical hardware SM count
  int32_t effective_num_sms = 0;   // 0 => no active override (use full physical num_sms)

  inline int32_t effective_sms() const noexcept {
    return (effective_num_sms > 0 && effective_num_sms < num_sms) ? effective_num_sms : num_sms;
  }

  inline bool is_high_sm_tier() const noexcept {
    return num_sms > 64;
  }

  inline void set_override(int32_t eff_sms) noexcept {
    if (eff_sms <= 0 || eff_sms >= num_sms) {
      effective_num_sms = 0;
    } else {
      effective_num_sms = eff_sms;
    }
  }
};

// Default Hyper-Flash max_hops policy:
// On <=64-SM SoCs (e.g. 48-SM DGX Spark GB10), M=32 Hop-2 verification is
// compute-saturated and takes 0 Hop-2 steps while still paying +1.0..2.8 ms/rnd
// of 2-hop graph scaffolding overhead. Default to 1 hop on <=64 SMs and 2 hops
// on >64 SMs (RTX 3090/4090/5090), while honoring explicit env overrides (1..4)
// whenever cascade_df2 is enabled.
GLIMMER_HF_HD int32_t resolve_default_hyperflash_max_hops(
    int32_t effective_sms,
    int32_t cascade_df2_enabled,
    int32_t env_override) noexcept {
  if (cascade_df2_enabled == 0) {
    return 1;
  }
  if (env_override >= 1 && env_override <= 4) {
    return env_override;
  }
  return (effective_sms > 64) ? 2 : 1;
}

}  // namespace glimmer_hf_policy

#endif  // STRATA_GLIMMER_HYPERFLASH_POLICY_H
