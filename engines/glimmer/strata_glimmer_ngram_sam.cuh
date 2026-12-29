// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_glimmer_ngram_sam.cuh
//
// Zero-Host-Sync GPU N-Gram + Online Suffix Automaton (SAM) Proposer &
// On-Device Conditional CUDA 12.4+/13.0 WHILE/IF Speculative Loop Engine
// for Meta Muse Glimmer 1.5 (DFlash-2 block_size=16, K=15) in NeuTR-Strata.
//
// Key properties:
//   - 100% GPU-resident, zero dynamic allocations, zero host syncs, 100%
//     CUDA Graph & Conditional WHILE/IF Graph capturable.
//   - Hybrid single-warp proposer (`<<<1, 32>>>`, < 0.02 ms):
//       1) Online GPU Suffix Automaton (SAM) tracks exact longest suffix match
//          of arbitrary length (up to ring_capacity) via suffix-link chain walk.
//       2) Multi-scale 3..8-gram warp-parallel 4-way probe (24 lanes) with
//          backward exact-match extension (up to 32 tokens) for recency hits
//          and post-rollover coverage.
//       3) Deterministic 5-step warp reduction selects the longest exact match
//          (tie-broken by most recent occurrence) with >= min_hit continuation
//          tokens, emitting up to K=15 draft tokens in coalesced warp writes.
//   - Conditional DFlash-2 Bypass Gate:
//       * On HIT (draft_len >= min_hit, default 6, and matched_len >= min_match_len):
//           writes d_draft_out[0..draft_len-1], *d_draft_len_out = draft_len,
//           *d_used_bypass_flag = 1, and sets `dflash_if_handle = 0u` so the
//           GPU SKIPS the entire 5-layer DFlash-2 forward pass inside the
//           conditional CUDA graph (unlocking 200+ tok/s coding/agentic bursts!).
//       * On MISS:
//           writes *d_draft_len_out = 0, *d_used_bypass_flag = 0, and sets
//           `dflash_if_handle = 1u` to seamlessly run DFlash-2 inside `IF`.
// =============================================================================

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include "../common/strata_locality_domain_compat.cuh"

#if defined(__CUDACC__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
#define GLIMMER_HAS_COND_GRAPH 1
#else
#define GLIMMER_HAS_COND_GRAPH 0
#endif

namespace glimmer {

static constexpr uint32_t kNgramSamDefaultRingCap     = 16384u;  // 16K ring (64 KiB/slot for slots 1..31)
static constexpr uint32_t kNgramSamDefaultNgTabSize   = 32768u;  // 32K entries (256 KiB/slot)
static constexpr uint32_t kNgramSamDefaultSamStates   = 16384u;  // 16K SAM states
static constexpr uint32_t kNgramSamDefaultSamEdges    = 32768u;  // 32K SAM edges
static constexpr uint32_t kNgramSamDefaultSamHashSize = 65536u;  // 64K open-addressed trans table
// Wave 4 expanded Slot-0 defaults (~5.75 MiB VRAM; 131K ring/ng + 65K SAM states)
static constexpr uint32_t kNgramSamSlot0RingCap       = 131072u;
static constexpr uint32_t kNgramSamSlot0NgTabSize     = 131072u;
static constexpr uint32_t kNgramSamSlot0SamStates     = 65536u;
static constexpr uint32_t kNgramSamSlot0SamEdges      = 65536u;
static constexpr uint32_t kNgramSamSlot0SamHashSize   = 131072u;
static constexpr int32_t  kNgramSamMaxDraftK          = 15;      // DFlash-2 block_size=16 -> K=15
static constexpr int32_t  kNgramSamDefaultMinHit      = 6;       // >= 6 continuation tokens to bypass DFlash-2
static constexpr int32_t  kNgramSamDefaultMinMatch    = 4;       // >= 4 token match for zero-risk tree branch fusion
static constexpr int32_t  kNgramSamDefaultMinBypassMatch = 8;    // >= 8 token exact match required to bypass DFlash-2
static constexpr int32_t  kNgramSamMinN               = 3;
static constexpr int32_t  kNgramSamMaxN               = 8;       // 3..8-gram (6 lengths x 4 probes = 24 lanes)
static constexpr int32_t  kNgramSamMaxBackExt         = 32;      // backward extension window
static constexpr int32_t  kNgramSamMaxSamHops         = 8;       // suffix-link hops checked in parallel (lanes 24..31)
static constexpr uint32_t kNgramSamNgProbes           = 4u;
static constexpr uint32_t kNgramSamTransProbes        = 16u;
static constexpr int32_t  kNgramSamMaxCloneEdges      = 16;

#if GLIMMER_HAS_COND_GRAPH
using GlimmerCondHandle_t = cudaGraphConditionalHandle;
#else
using GlimmerCondHandle_t = unsigned long long;
#endif

struct GlimmerNgramSamConfig {
  uint32_t ring_capacity        = kNgramSamDefaultRingCap;
  uint32_t ng_table_size        = kNgramSamDefaultNgTabSize;
  uint32_t sam_max_states       = kNgramSamDefaultSamStates;
  uint32_t sam_max_edges        = kNgramSamDefaultSamEdges;
  uint32_t sam_hash_size        = kNgramSamDefaultSamHashSize;
  int32_t  max_draft_k          = kNgramSamMaxDraftK;
  int32_t  min_hit_bypass       = kNgramSamDefaultMinHit;
  int32_t  min_match_len        = kNgramSamDefaultMinMatch;
  int32_t  min_bypass_match_len = kNgramSamDefaultMinBypassMatch;
  int32_t  min_ngram            = kNgramSamMinN;
  int32_t  max_ngram            = kNgramSamMaxN;
  bool     enable_sam           = true;
  bool     expand_slot0         = true;  // Wave 4: auto-expand slot 0 to 131K ring / 65K SAM
};

// Source tag written into telemetry metadata
enum GlimmerProposeSource : int32_t {
  GLIMMER_SRC_MISS   = 0,
  GLIMMER_SRC_NGRAM  = 1,
  GLIMMER_SRC_SAM    = 2,
  GLIMMER_SRC_SHARED = 3,
};

struct alignas(16) GlimmerNgramSamMeta {
  int32_t  draft_len       = 0;
  int32_t  matched_len     = 0;
  int32_t  source          = GLIMMER_SRC_MISS;
  int32_t  bypass_dflash   = 0;
  uint32_t match_end_pos   = 0u;
  uint32_t avail_cont      = 0u;
  uint32_t dflash_if_val   = 1u;
  uint32_t sam_states_used = 1u;
};

// Packed 16B SAM transition hash entry (epoch-tagged -> O(1) zero-memset rollover!)
struct alignas(16) GlimmerSamHashEntry {
  uint64_t key;    // ((uint64_t)(uint32_t)state << 32) | (uint32_t)(tok + 1)
  int32_t  next;   // next state id (>= 1)
  uint32_t epoch;  // matches *d_sam_epoch iff entry is live
};

// Packed 16B per-state outgoing edge list node (for bounded O(1) SAM state cloning)
struct alignas(16) GlimmerSamEdge {
  int32_t  tok;
  int32_t  next_state;
  int32_t  next_edge;  // -1 terminator
  uint32_t epoch;
};

// Control header stored inside each slot's GPU slab (64B aligned)
struct alignas(64) GlimmerNgramSamSlotHeader {
  uint32_t ring_len;
  uint32_t sam_epoch;
  int32_t  sam_num_states;
  int32_t  sam_num_edges;
  int32_t  sam_last_state;
  int32_t  pad[11];
};

// Trivially copyable device-passable view for one sequence slot (zero host pointers!)
struct GlimmerNgramSamSlotState {
  GlimmerNgramSamSlotHeader* hdr          = nullptr;
  int32_t*                   ring_toks    = nullptr;
  uint64_t*                  ng_entries   = nullptr;  // Packed atomic (tag32 << 32) | pos32 (P2-8: zero tag/pos tear!)
  int32_t*                   sam_len      = nullptr;
  int32_t*                   sam_link     = nullptr;
  uint32_t*                  sam_endpos   = nullptr;
  uint32_t*                  sam_prevpos  = nullptr;
  int32_t*                   sam_edge_hd  = nullptr;
  GlimmerSamEdge*            sam_edges    = nullptr;
  GlimmerSamHashEntry*       sam_htab     = nullptr;

  uint32_t ring_cap       = 0u;
  uint32_t ring_mask      = 0u;
  uint32_t ng_mask        = 0u;
  uint32_t sam_max_states = 0u;
  uint32_t sam_max_edges  = 0u;
  uint32_t sam_hash_mask  = 0u;
  int32_t  max_draft_k          = kNgramSamMaxDraftK;
  int32_t  min_hit_bypass       = kNgramSamDefaultMinHit;
  int32_t  min_match_len        = kNgramSamDefaultMinMatch;
  int32_t  min_bypass_match_len = kNgramSamDefaultMinBypassMatch;
  int32_t  min_ngram            = kNgramSamMinN;
  int32_t  max_ngram            = kNgramSamMaxN;
  int32_t  enable_sam           = 1;

  __host__ __device__ __forceinline__ bool valid() const noexcept {
    return hdr != nullptr && ring_toks != nullptr && ng_entries != nullptr &&
           ring_cap >= 16u && (ring_cap & (ring_cap - 1u)) == 0u;
  }
};

namespace ngram_sam_detail {

__host__ __device__ __forceinline__ uint64_t splitmix64(uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__host__ __device__ __forceinline__ uint64_t ng_hash_step(uint64_t acc, int32_t tok) noexcept {
  const uint64_t u = static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 0x9e3779b97f4a7c15ULL;
  acc ^= splitmix64(u);
  acc = (acc << 27) | (acc >> 37);
  return acc * 0x94d049bb133111ebULL + 0x517cc1b727220a95ULL;
}

__host__ __device__ __forceinline__ uint64_t ng_hash_final(uint64_t acc, uint32_t len) noexcept {
  return splitmix64(acc ^ (static_cast<uint64_t>(len) * 0xff51afd7ed558ccdULL));
}

__host__ __device__ __forceinline__ uint32_t ng_tag(uint64_t h, uint32_t len) noexcept {
  uint32_t t = static_cast<uint32_t>((h >> 32) ^ (len * 0x27d4eb2du));
  return (t == 0u) ? 1u : t;
}

__host__ __device__ __forceinline__ uint64_t ng_pack(uint32_t tag, uint32_t pos) noexcept {
  return (static_cast<uint64_t>(tag) << 32) | static_cast<uint64_t>(pos);
}

__host__ __device__ __forceinline__ uint32_t ng_unpack_tag(uint64_t entry) noexcept {
  return static_cast<uint32_t>(entry >> 32);
}

__host__ __device__ __forceinline__ uint32_t ng_unpack_pos(uint64_t entry) noexcept {
  return static_cast<uint32_t>(entry & 0xFFFFFFFFULL);
}

__host__ __device__ __forceinline__ uint64_t sam_edge_key(int32_t st, int32_t tok) noexcept {
  return (static_cast<uint64_t>(static_cast<uint32_t>(st)) << 32) |
         static_cast<uint64_t>(static_cast<uint32_t>(tok) + 1u);
}

__host__ __device__ __forceinline__ uint32_t sam_hash_idx(uint64_t key, uint32_t mask) noexcept {
  return static_cast<uint32_t>(splitmix64(key)) & mask;
}

// O(1) bounded open-addressed transition lookup for SAM
__device__ __forceinline__ int32_t sam_find_trans(
    const GlimmerNgramSamSlotState& st, int32_t state, int32_t tok, uint32_t epoch) noexcept {
  const uint64_t key = sam_edge_key(state, tok);
  const uint32_t h0  = sam_hash_idx(key, st.sam_hash_mask);
  for (uint32_t p = 0u; p < kNgramSamTransProbes; ++p) {
    const uint32_t idx = (h0 + p) & st.sam_hash_mask;
    const GlimmerSamHashEntry e = st.sam_htab[idx];
    if (e.epoch != epoch) return -1;
    if (e.key == key) return e.next;
  }
  return -1;
}

// O(1) bounded open-addressed transition insert/update for SAM (returns false if probe window full)
__device__ __forceinline__ bool sam_set_trans(
    const GlimmerNgramSamSlotState& st, int32_t state, int32_t tok, int32_t next_st,
    uint32_t epoch, bool record_edge) noexcept {
  const uint64_t key = sam_edge_key(state, tok);
  const uint32_t h0  = sam_hash_idx(key, st.sam_hash_mask);
  for (uint32_t p = 0u; p < kNgramSamTransProbes; ++p) {
    const uint32_t idx = (h0 + p) & st.sam_hash_mask;
    GlimmerSamHashEntry& e = st.sam_htab[idx];
    if (e.epoch != epoch) {
      e.key   = key;
      e.next  = next_st;
      e.epoch = epoch;
      if (record_edge) {
        const int32_t eid = st.hdr->sam_num_edges;
        if (static_cast<uint32_t>(eid) < st.sam_max_edges) {
          st.hdr->sam_num_edges = eid + 1;
          st.sam_edges[eid] = GlimmerSamEdge{tok, next_st, st.sam_edge_hd[state], epoch};
          st.sam_edge_hd[state] = eid;
        }
      }
      return true;
    }
    if (e.key == key) {
      e.next = next_st;
      if (record_edge) {
        int32_t eid = st.sam_edge_hd[state];
        int32_t hops = 0;
        while (eid >= 0 && hops < kNgramSamMaxCloneEdges) {
          if (st.sam_edges[eid].epoch != epoch) break;
          if (st.sam_edges[eid].tok == tok) {
            st.sam_edges[eid].next_state = next_st;
            return true;
          }
          eid = st.sam_edges[eid].next_edge;
          ++hops;
        }
      }
      return true;
    }
  }
  return false;
}

__device__ __forceinline__ void sam_reset_epoch(const GlimmerNgramSamSlotState& st) noexcept {
  uint32_t ep = st.hdr->sam_epoch + 1u;
  if (ep == 0u) ep = 1u;
  st.hdr->sam_epoch      = ep;
  st.hdr->sam_num_states = 1;
  st.hdr->sam_num_edges  = 0;
  st.hdr->sam_last_state = 0;
  st.sam_len[0]          = 0;
  st.sam_link[0]         = -1;
  st.sam_endpos[0]       = 0u;
  st.sam_prevpos[0]      = 0u;
  st.sam_edge_hd[0]      = -1;
}

// Online Suffix Automaton extend by one token at logical index `pos` (strictly O(1) bounded!)
__device__ __forceinline__ void sam_extend_one(
    const GlimmerNgramSamSlotState& st, int32_t tok, uint32_t pos) noexcept {
  if (!st.enable_sam || st.sam_len == nullptr || st.sam_htab == nullptr) return;
  if (static_cast<uint32_t>(st.hdr->sam_num_states + 2) >= st.sam_max_states ||
      static_cast<uint32_t>(st.hdr->sam_num_edges + kNgramSamMaxCloneEdges + 4) >= st.sam_max_edges) {
    sam_reset_epoch(st);
  }
  const uint32_t epoch = st.hdr->sam_epoch;
  const int32_t cur = st.hdr->sam_num_states++;
  const int32_t last = st.hdr->sam_last_state;
  st.sam_len[cur]     = st.sam_len[last] + 1;
  st.sam_link[cur]    = 0;
  st.sam_endpos[cur]  = pos;
  st.sam_prevpos[cur] = 0u;
  st.sam_edge_hd[cur] = -1;

  int32_t p = last;
  int32_t guard = 0;
  while (p != -1 && guard < 128) {
    const int32_t nxt = sam_find_trans(st, p, tok, epoch);
    if (nxt != -1) break;
    if (!sam_set_trans(st, p, tok, cur, epoch, true)) {
      sam_reset_epoch(st);
      return;
    }
    p = st.sam_link[p];
    ++guard;
  }

  if (p == -1) {
    st.sam_link[cur] = 0;
  } else {
    const int32_t q = sam_find_trans(st, p, tok, epoch);
    if (q < 0) {
      st.sam_link[cur] = 0;
    } else if (st.sam_len[p] + 1 == st.sam_len[q]) {
      st.sam_link[cur] = q;
    } else {
      const int32_t clone = st.hdr->sam_num_states++;
      st.sam_len[clone]     = st.sam_len[p] + 1;
      st.sam_link[clone]    = st.sam_link[q];
      st.sam_endpos[clone]  = st.sam_endpos[q];
      st.sam_prevpos[clone] = st.sam_prevpos[q];
      st.sam_edge_hd[clone] = -1;

      // Copy up to kNgramSamMaxCloneEdges outgoing edges of q -> clone
      int32_t eid = st.sam_edge_hd[q];
      int32_t copied = 0;
      while (eid >= 0 && copied < kNgramSamMaxCloneEdges) {
        const GlimmerSamEdge eg = st.sam_edges[eid];
        if (eg.epoch != epoch) break;
        sam_set_trans(st, clone, eg.tok, eg.next_state, epoch, true);
        eid = eg.next_edge;
        ++copied;
      }

      int32_t rguard = 0;
      while (p != -1 && rguard < 128) {
        if (sam_find_trans(st, p, tok, epoch) != q) break;
        sam_set_trans(st, p, tok, clone, epoch, true);
        p = st.sam_link[p];
        ++rguard;
      }
      st.sam_link[q]   = clone;
      st.sam_link[cur] = clone;
    }
  }
  st.hdr->sam_last_state = cur;

  // Refresh endpos/prevpos on immediate suffix link ancestors (4 hops) so queries always see freshest match!
  int32_t anc = st.sam_link[cur];
  #pragma unroll
  for (int h = 0; h < 4; ++h) {
    if (anc <= 0) break;
    if (st.sam_endpos[anc] != pos) {
      st.sam_prevpos[anc] = st.sam_endpos[anc];
      st.sam_endpos[anc]  = pos;
    }
    anc = st.sam_link[anc];
  }
}

// Appends one token into ring buffer, updates 3..8-gram open-addressed table, and extends SAM.
// Tokens < 0 (e.g., -1 boundary sentinel between independent shared hints) break n-gram hashing
// and SAM extension so cross-hint n-grams are NEVER indexed.
__device__ __forceinline__ void ingest_one_token(
    const GlimmerNgramSamSlotState& st, int32_t tok) noexcept {
  const uint32_t pos = st.hdr->ring_len;
  st.ring_toks[pos & st.ring_mask] = tok;
  st.hdr->ring_len = pos + 1u;

  if (tok < 0) {
    if (st.enable_sam && st.hdr != nullptr) {
      st.hdr->sam_last_state = 0;
    }
    return;
  }

  // Insert 3..8-gram hashes ending at `pos` (stop immediately at any `< 0` boundary sentinel!)
  const uint32_t avail = pos + 1u;
  const uint32_t max_n = (avail < static_cast<uint32_t>(st.max_ngram))
      ? avail : static_cast<uint32_t>(st.max_ngram);
  const uint32_t min_n = static_cast<uint32_t>(st.min_ngram);
  uint64_t acc = 0ULL;
  for (uint32_t len = 1u; len <= max_n; ++len) {
    const int32_t t = st.ring_toks[(pos - (len - 1u)) & st.ring_mask];
    if (t < 0) break;
    acc = ng_hash_step(acc, t);
    if (len >= min_n) {
      const uint64_t h   = ng_hash_final(acc, len);
      const uint32_t b0  = static_cast<uint32_t>(h) & st.ng_mask;
      const uint32_t tag = ng_tag(h, len);
      uint32_t dst_idx   = b0;
      uint32_t oldest    = 0xFFFFFFFFu;
      for (uint32_t p = 0u; p < kNgramSamNgProbes; ++p) {
        const uint32_t idx = (b0 + p) & st.ng_mask;
        const uint64_t ent = st.ng_entries[idx];
        const uint32_t k   = ng_unpack_tag(ent);
        if (k == 0u || k == tag) {
          dst_idx = idx;
          break;
        }
        const uint32_t ep = ng_unpack_pos(ent);
        if (ep < oldest) {
          oldest  = ep;
          dst_idx = idx;
        }
      }
      st.ng_entries[dst_idx] = ng_pack(tag, pos);
    }
  }

  // Extend Online SAM
  sam_extend_one(st, tok, pos);
}

// Verify exact match ending at `cand_end` against tail ending at `q_end`, extending backward up to `max_ext`
__device__ __forceinline__ uint32_t exact_backward_match_len(
    const GlimmerNgramSamSlotState& st,
    uint32_t cand_end, uint32_t q_end, uint32_t win_start, uint32_t max_ext) noexcept {
  if (cand_end < win_start || cand_end >= q_end) return 0u;
  const uint32_t max_c = cand_end - win_start + 1u;
  const uint32_t max_q = q_end - win_start + 1u;
  uint32_t lim = (max_c < max_q) ? max_c : max_q;
  if (lim > max_ext) lim = max_ext;
  uint32_t m = 0u;
  while (m < lim) {
    const int32_t tc = st.ring_toks[(cand_end - m) & st.ring_mask];
    const int32_t tq = st.ring_toks[(q_end - m) & st.ring_mask];
    if (tc < 0 || tq < 0 || tc != tq) break;
    ++m;
  }
  return m;
}

// Cross-slot exact backward verification: `ref_st` (shared pool) ending at `ref_cand_end` vs `q_st` tail ending at `q_end`
__device__ __forceinline__ uint32_t exact_backward_match_len_cross(
    const GlimmerNgramSamSlotState& ref_st,
    uint32_t ref_cand_end, uint32_t ref_win_start,
    const GlimmerNgramSamSlotState& q_st,
    uint32_t q_end, uint32_t q_win_start, uint32_t max_ext) noexcept {
  if (ref_cand_end < ref_win_start) return 0u;
  const uint32_t max_c = ref_cand_end - ref_win_start + 1u;
  const uint32_t max_q = q_end - q_win_start + 1u;
  uint32_t lim = (max_c < max_q) ? max_c : max_q;
  if (lim > max_ext) lim = max_ext;
  uint32_t m = 0u;
  while (m < lim) {
    const int32_t tc = ref_st.ring_toks[(ref_cand_end - m) & ref_st.ring_mask];
    const int32_t tq = q_st.ring_toks[(q_end - m) & q_st.ring_mask];
    if (tc < 0 || tq < 0 || tc != tq) break;
    ++m;
  }
  return m;
}

__device__ __forceinline__ int32_t ld_acquire_sys_i32(const volatile int32_t* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700) && \
    (defined(__LP64__) || defined(_WIN64) || defined(__x86_64__) || defined(__aarch64__))
  int32_t val = 0;
  asm volatile("ld.acquire.sys.global.b32 %0, [%1];"
               : "=r"(val)
               : "l"(reinterpret_cast<const void*>(const_cast<const int32_t*>(ptr)))
               : "memory");
  return val;
#else
  return *ptr;
#endif
}

static inline cudaError_t graph_add_node_compat(
    cudaGraphNode_t*       out,
    cudaGraph_t            g,
    const cudaGraphNode_t* deps,
    size_t                 ndep,
    cudaGraphNodeParams*   np) noexcept {
#if CUDART_VERSION >= 13000
  return cudaGraphAddNode(out, g, deps, nullptr, ndep, np);
#else
  return cudaGraphAddNode(out, g, deps, ndep, np);
#endif
}

}  // namespace ngram_sam_detail

// =============================================================================
// Device Kernels (Zero Host Sync, 100% CUDA Graph & WHILE-Loop Capturable)
// =============================================================================

// Parallel reset of one slot (< 5 us in L2)
__global__ __launch_bounds__(256)
void k_glimmer_ngram_sam_reset(GlimmerNgramSamSlotState st) {
  if (blockIdx.x != 0 || !st.valid()) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t n   = blockDim.x;
  const uint32_t ng_sz = st.ng_mask + 1u;
  for (uint32_t i = tid; i < ng_sz; i += n) {
    st.ng_entries[i] = 0ULL;
  }
  if (st.sam_htab != nullptr) {
    const uint32_t ht_sz = st.sam_hash_mask + 1u;
    for (uint32_t i = tid; i < ht_sz; i += n) {
      st.sam_htab[i].epoch = 0u;
    }
  }
  if (tid == 0u) {
    st.hdr->ring_len       = 0u;
    st.hdr->sam_epoch      = 1u;
    st.hdr->sam_num_states = 1;
    st.hdr->sam_num_edges  = 0;
    st.hdr->sam_last_state = 0;
    if (st.sam_len != nullptr) {
      st.sam_len[0]     = 0;
      st.sam_link[0]    = -1;
      st.sam_endpos[0]  = 0u;
      st.sam_prevpos[0] = 0u;
      st.sam_edge_hd[0] = -1;
    }
  }
}

// Ingest fixed count `n_new` tokens on GPU (`<<<1, 32>>>`)
__global__ __launch_bounds__(32)
void k_glimmer_ngram_sam_ingest(
    GlimmerNgramSamSlotState    st,
    const int32_t* __restrict__ new_toks,
    int32_t                     n_new) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || !st.valid() || new_toks == nullptr || n_new <= 0) return;
  for (int32_t i = 0; i < n_new; ++i) {
    ngram_sam_detail::ingest_one_token(st, new_toks[i]);
  }
}

// Dynamic-count ingest for inside CUDA Graph WHILE loops (`<<<1, 32>>>`)
__global__ __launch_bounds__(32)
void k_glimmer_ngram_sam_ingest_dev_count(
    GlimmerNgramSamSlotState    st,
    const int32_t* __restrict__ new_toks,
    const int32_t* __restrict__ d_n_new,
    int32_t                     max_n_new) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || !st.valid() || new_toks == nullptr || d_n_new == nullptr) return;
  int32_t n_new = *d_n_new;
  if (n_new <= 0) return;
  if (n_new > max_n_new) n_new = max_n_new;
  for (int32_t i = 0; i < n_new; ++i) {
    ngram_sam_detail::ingest_one_token(st, new_toks[i]);
  }
}

// Parallel shared-slot ring copy (`<<<32, 256>>>`, O1 + H1):
// Optionally writes a `-1` boundary sentinel at `base_len` before copying `new_toks[0..n_new-1]`
// so consecutive `glimmer_sam_seed(..., shared=1)` calls never cross-contaminate n-grams.
__global__ __launch_bounds__(256)
void k_glimmer_ngram_shared_copy_ring(
    GlimmerNgramSamSlotState    st,
    const int32_t* __restrict__ new_toks,
    int32_t                     n_new,
    int32_t                     insert_sentinel) {
  if (!st.valid() || new_toks == nullptr || n_new <= 0) return;
  const uint32_t base_len = st.hdr->ring_len;
  const bool     has_sent = (insert_sentinel != 0) && (base_len > 0u);
  const uint32_t tok_base = base_len + (has_sent ? 1u : 0u);
  const uint32_t tid      = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride   = gridDim.x * blockDim.x;
  if (has_sent && tid == 0u) {
    st.ring_toks[base_len & st.ring_mask] = -1;
  }
  for (uint32_t i = tid; i < static_cast<uint32_t>(n_new); i += stride) {
    st.ring_toks[(tok_base + i) & st.ring_mask] = __ldg(new_toks + i);
  }
}

// Parallel shared-slot 3..8-gram hash indexer (`<<<32, 256>>>`, O1 + H1):
// Zero serial host sync, zero online SAM state overhead (`enable_sam = false`), and stops at `< 0` sentinels!
__global__ __launch_bounds__(256)
void k_glimmer_ngram_shared_index_parallel(
    GlimmerNgramSamSlotState st,
    int32_t                  n_new,
    int32_t                  insert_sentinel) {
  if (!st.valid() || n_new <= 0) return;
  const uint32_t base_len = st.hdr->ring_len;
  const bool     has_sent = (insert_sentinel != 0) && (base_len > 0u);
  const uint32_t tok_base = base_len + (has_sent ? 1u : 0u);
  const uint32_t min_n    = static_cast<uint32_t>(st.min_ngram);
  const uint32_t max_ng   = static_cast<uint32_t>(st.max_ngram);
  const uint32_t tid      = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride   = gridDim.x * blockDim.x;

  for (uint32_t i = tid; i < static_cast<uint32_t>(n_new); i += stride) {
    const uint32_t pos = tok_base + i;
    const uint32_t avail = pos + 1u;
    const uint32_t lim_n = (avail < max_ng) ? avail : max_ng;
    uint64_t acc = 0ULL;
    for (uint32_t len = 1u; len <= lim_n; ++len) {
      const int32_t t = st.ring_toks[(pos - (len - 1u)) & st.ring_mask];
      if (t < 0) break;
      acc = ngram_sam_detail::ng_hash_step(acc, t);
      if (len >= min_n) {
        const uint64_t h       = ngram_sam_detail::ng_hash_final(acc, len);
        const uint32_t b0      = static_cast<uint32_t>(h) & st.ng_mask;
        const uint32_t tag     = ngram_sam_detail::ng_tag(h, len);
        const uint64_t new_ent = ngram_sam_detail::ng_pack(tag, pos);
        // P2-8: Single 64-bit atomicCAS over packed `(tag32 << 32) | pos32` — ZERO tag/pos tearing!
        bool placed = false;
        uint32_t oldest_idx = b0;
        uint64_t oldest_ent = 0xFFFFFFFFFFFFFFFFULL;
        uint32_t oldest_pos = 0xFFFFFFFFu;
        for (uint32_t p = 0u; p < kNgramSamNgProbes; ++p) {
          const uint32_t idx = (b0 + p) & st.ng_mask;
          unsigned long long* slot_ptr = reinterpret_cast<unsigned long long*>(&st.ng_entries[idx]);
          uint64_t cur = static_cast<uint64_t>(*slot_ptr);
          for (int retry = 0; retry < 4; ++retry) {
            const uint32_t cur_tag = ngram_sam_detail::ng_unpack_tag(cur);
            const uint32_t cur_pos = ngram_sam_detail::ng_unpack_pos(cur);
            if (cur_tag == 0u) {
              const uint64_t prev = static_cast<uint64_t>(atomicCAS(slot_ptr, 0ULL, static_cast<unsigned long long>(new_ent)));
              if (prev == 0ULL) { placed = true; break; }
              cur = prev;
              continue;
            }
            if (cur_tag == tag) {
              if (pos <= cur_pos) { placed = true; break; }
              const uint64_t prev = static_cast<uint64_t>(
                  atomicCAS(slot_ptr, static_cast<unsigned long long>(cur), static_cast<unsigned long long>(new_ent)));
              if (prev == cur) { placed = true; break; }
              cur = prev;
              continue;
            }
            if (cur_pos < oldest_pos) {
              oldest_pos = cur_pos;
              oldest_idx = idx;
              oldest_ent = cur;
            }
            break;
          }
          if (placed) break;
        }
        if (!placed && oldest_pos < pos) {
          unsigned long long* slot_ptr = reinterpret_cast<unsigned long long*>(&st.ng_entries[oldest_idx]);
          (void)atomicCAS(slot_ptr, static_cast<unsigned long long>(oldest_ent),
                          static_cast<unsigned long long>(new_ent));
        }
      }
    }
  }
}

// Commit shared-slot `ring_len` after parallel `<<<32, 256>>>` copy + index (`<<<1, 32>>>`).
__global__ __launch_bounds__(32)
void k_glimmer_ngram_shared_commit_len(
    GlimmerNgramSamSlotState st,
    int32_t                  n_new,
    int32_t                  insert_sentinel) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || !st.valid() || n_new <= 0) return;
  const uint32_t base_len = st.hdr->ring_len;
  const uint32_t add_sent = (insert_sentinel != 0 && base_len > 0u) ? 1u : 0u;
  st.hdr->ring_len = base_len + add_sent + static_cast<uint32_t>(n_new);
}

// Single-warp Hybrid GPU N-Gram + Online Suffix Automaton Proposer & DFlash-2 Bypass Gate!
// Launch: `<<<1, 32, 0, stream>>>` (< 0.02 ms!, 0B register spills).
//   - Lanes  0..23: parallel 3..8-gram x 4-way probe + exact backward extension up to 32 tokens
//   - Lanes 24..31: parallel Online SAM suffix-link chain walk (8 hops, arbitrary match length!)
//   - Optional `shared_state` fallback probe (requires `win_mlen >= max(8, min_bypass_match_len)`
//     and `avail >= min_hit_bypass`) when per-slot SAM/N-Gram does not qualify for bypass.
//   - Wave 4 Bypass Separation:
//       * Bypass (`bypass = 1`, `dflash_if_handle = 0u`): ONLY when `hit && win_mlen >= min_bypass_match_len (default 8)
//         && draft_len >= min_hit_bypass (default 6)`.
//       * Non-bypass hit (`4 <= win_mlen < min_bypass_match_len`, `bypass = 0`, `dflash_if_handle = 1u`):
//         STILL writes continuation tokens into `d_draft_out[0..draft_len-1]` and populates
//         `d_meta_out` (`draft_len`, `matched_len`, `source`, `bypass_dflash=0`, `dflash_if_val=1`)
//         so `k_build_dflash_tree16_bilinear` can fuse them as a zero-risk tree branch without
//         prematurely skipping DFlash-2! `*d_draft_len_out = 0`, `*d_used_bypass_flag = 0`.
__global__ __launch_bounds__(32)
void k_glimmer_ngram_sam_propose(
    GlimmerNgramSamSlotState                     st,
    int32_t* __restrict__                        d_draft_out,
    int32_t* __restrict__                        d_draft_len_out,
    int32_t                                      max_k,
    int32_t* __restrict__                        d_used_bypass_flag,
    GlimmerCondHandle_t                          dflash_if_handle = 0,
    GlimmerNgramSamMeta* __restrict__            d_meta_out       = nullptr,
    int32_t                                      min_hit_override = -1,
    const GlimmerNgramSamSlotState* __restrict__ shared_state     = nullptr) {
  if (blockIdx.x != 0) return;
  const uint32_t lane = threadIdx.x;
  if (lane >= 32u) return;

  __shared__ uint32_t s_hash_lo[kNgramSamMaxN + 1];
  __shared__ uint32_t s_tags[kNgramSamMaxN + 1];
  __shared__ uint32_t s_sam_pos[kNgramSamMaxSamHops];
  __shared__ uint32_t s_sam_len[kNgramSamMaxSamHops];

  const int32_t  eff_max_k    = (max_k > 0 && max_k <= kNgramSamMaxDraftK) ? max_k : st.max_draft_k;
  const int32_t  min_hit      = (min_hit_override > 0) ? min_hit_override : st.min_hit_bypass;
  const uint32_t min_mlen     = static_cast<uint32_t>((st.min_match_len > 1) ? st.min_match_len : 1);
  const uint32_t raw_byp_mlen = static_cast<uint32_t>(
      (st.min_bypass_match_len > 1) ? st.min_bypass_match_len : kNgramSamDefaultMinBypassMatch);
  const uint32_t min_byp_mlen = (raw_byp_mlen > min_mlen) ? raw_byp_mlen : min_mlen;

  const bool ok = st.valid() && (eff_max_k > 0);
  const uint32_t cur_len = ok ? st.hdr->ring_len : 0u;
  if (!ok || cur_len < min_mlen) {
    if (lane == 0u) {
      if (d_draft_len_out)    *d_draft_len_out    = 0;
      if (d_used_bypass_flag) *d_used_bypass_flag = 0;
      if (d_meta_out) {
        GlimmerNgramSamMeta m{};
        m.dflash_if_val   = 1u;
        m.sam_states_used = ok ? static_cast<uint32_t>(st.hdr->sam_num_states) : 0u;
        *d_meta_out = m;
      }
#if GLIMMER_HAS_COND_GRAPH
      if (dflash_if_handle != 0) cudaGraphSetConditional(dflash_if_handle, 1u);
#else
      (void)dflash_if_handle;
#endif
    }
    return;
  }

  const uint32_t win_start = (cur_len > st.ring_cap) ? (cur_len - st.ring_cap) : 0u;
  const uint32_t live_len  = cur_len - win_start;
  const uint32_t q_end     = cur_len - 1u;
  const uint32_t min_n     = static_cast<uint32_t>(st.min_ngram);
  const uint32_t max_n     = (live_len < static_cast<uint32_t>(st.max_ngram))
      ? live_len : static_cast<uint32_t>(st.max_ngram);

  // Lane 0 populates tiny shared tables (<= 8 L1 loads + 8 SAM hops -> 0B local memory spills!)
  if (lane == 0u) {
    uint64_t acc = 0ULL;
    for (uint32_t len = 1u; len <= max_n; ++len) {
      const int32_t tok = st.ring_toks[(q_end - (len - 1u)) & st.ring_mask];
      acc = ngram_sam_detail::ng_hash_step(acc, tok);
      if (len >= min_n) {
        const uint64_t h = ngram_sam_detail::ng_hash_final(acc, len);
        s_hash_lo[len] = static_cast<uint32_t>(h);
        s_tags[len]    = ngram_sam_detail::ng_tag(h, len);
      }
    }
    #pragma unroll
    for (int h = 0; h < kNgramSamMaxSamHops; ++h) {
      s_sam_pos[h] = 0u;
      s_sam_len[h] = 0u;
    }
    if (st.enable_sam && st.sam_len != nullptr && st.sam_link != nullptr) {
      int32_t q = st.sam_link[st.hdr->sam_last_state];
      #pragma unroll
      for (int h = 0; h < kNgramSamMaxSamHops; ++h) {
        if (q <= 0) break;
        uint32_t ep = st.sam_endpos[q];
        if (ep >= q_end) ep = st.sam_prevpos[q];
        s_sam_pos[h] = ep;
        s_sam_len[h] = static_cast<uint32_t>(st.sam_len[q]);
        q = st.sam_link[q];
      }
    }
  }
  __syncwarp();

  uint32_t my_byp  = 0u;
  uint32_t my_mlen = 0u;
  uint32_t my_pos  = 0u;
  int32_t  my_src  = GLIMMER_SRC_MISS;

  if (cur_len >= min_mlen + 1u) {
    if (lane < 24u) {
      // Lanes 0..23: Multi-scale N-gram probe (6 lengths [3..8] x 4 probes) + backward extension
      const uint32_t g     = lane >> 2;
      const uint32_t probe = lane & 3u;
      const uint32_t n     = min_n + g;
      if (n <= max_n) {
        const uint32_t idx = ((s_hash_lo[n] & st.ng_mask) + probe) & st.ng_mask;
        const uint64_t ent = st.ng_entries[idx];
        if (ngram_sam_detail::ng_unpack_tag(ent) == s_tags[n]) {
          const uint32_t cand_end = ngram_sam_detail::ng_unpack_pos(ent);
          if (cand_end >= win_start && cand_end < q_end) {
            const uint32_t avail = q_end - cand_end;
            const uint32_t ext = ngram_sam_detail::exact_backward_match_len(
                st, cand_end, q_end, win_start, static_cast<uint32_t>(kNgramSamMaxBackExt));
            if (ext >= min_mlen && ext >= n) {
              my_mlen = ext;
              my_pos  = cand_end;
              my_src  = GLIMMER_SRC_NGRAM;
              my_byp  = (ext >= min_byp_mlen && avail >= static_cast<uint32_t>(min_hit)) ? 1u : 0u;
            }
          }
        }
      }
    } else {
      // Lanes 24..31: Online SAM suffix-link candidates (arbitrary match length!)
      const int h = static_cast<int>(lane - 24u);
      const uint32_t cand_end = s_sam_pos[h];
      const uint32_t slen     = s_sam_len[h];
      if (slen >= min_mlen && cand_end >= win_start && cand_end < q_end) {
        const uint32_t avail = q_end - cand_end;
        const uint32_t check_cap = (slen < 64u) ? slen : 64u;
        const uint32_t verified = ngram_sam_detail::exact_backward_match_len(
            st, cand_end, q_end, win_start, check_cap);
        if (verified >= min_mlen) {
          my_mlen = (verified == check_cap && slen > check_cap) ? slen : verified;
          my_pos  = cand_end;
          my_src  = GLIMMER_SRC_SAM;
          my_byp  = (my_mlen >= min_byp_mlen && avail >= static_cast<uint32_t>(min_hit)) ? 1u : 0u;
        }
      }
    }
  }

  // Deterministic 5-step warp reduction: maximize (my_byp, my_mlen, my_pos)
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const uint32_t o_byp  = __shfl_down_sync(0xFFFFFFFFu, my_byp,  off);
    const uint32_t o_mlen = __shfl_down_sync(0xFFFFFFFFu, my_mlen, off);
    const uint32_t o_pos  = __shfl_down_sync(0xFFFFFFFFu, my_pos,  off);
    const int32_t  o_src  = __shfl_down_sync(0xFFFFFFFFu, my_src,  off);
    if (o_byp > my_byp ||
        (o_byp == my_byp && (o_mlen > my_mlen ||
         (o_mlen == my_mlen && o_mlen > 0u && o_pos > my_pos)))) {
      my_byp  = o_byp;
      my_mlen = o_mlen;
      my_pos  = o_pos;
      my_src  = o_src;
    }
  }

  uint32_t win_byp  = __shfl_sync(0xFFFFFFFFu, my_byp,  0);
  uint32_t win_mlen = __shfl_sync(0xFFFFFFFFu, my_mlen, 0);
  uint32_t win_pos  = __shfl_sync(0xFFFFFFFFu, my_pos,  0);
  int32_t  win_src  = __shfl_sync(0xFFFFFFFFu, my_src,  0);
  bool     from_shared = false;

  // Wave 4 shared_state fallback probe: when per-slot SAM has win_mlen < min_bypass_match_len
  // (or insufficient continuation for bypass), probe shared_state requiring win_mlen >= max(8, min_byp_mlen)
  // Read fields directly from `shared_state` pointer (no local struct copy -> 0B stack spills!).
  uint32_t       sh_last      = 0u;
  const int32_t* sh_ring_toks = nullptr;
  uint32_t       sh_ring_mask = 0u;
  if (win_byp == 0u && shared_state != nullptr) {
    const GlimmerNgramSamSlotState& sh = *shared_state;
    const uint32_t sh_min_mlen = (min_byp_mlen > 8u) ? min_byp_mlen : 8u;
    if (sh.valid() && sh.hdr != st.hdr && live_len >= sh_min_mlen) {
      const uint32_t sh_len = sh.hdr->ring_len;
      if (sh_len >= sh_min_mlen + static_cast<uint32_t>(min_hit)) {
        const uint32_t sh_win_start = (sh_len > sh.ring_cap) ? (sh_len - sh.ring_cap) : 0u;
        sh_last      = sh_len - 1u;
        sh_ring_toks = sh.ring_toks;
        sh_ring_mask = sh.ring_mask;
        uint32_t sm_len = 0u;
        uint32_t sm_pos = 0u;
        if (lane < 24u) {
          const uint32_t g     = lane >> 2;
          const uint32_t probe = lane & 3u;
          const uint32_t n     = min_n + g;
          if (n <= max_n) {
            const uint32_t idx = ((s_hash_lo[n] & sh.ng_mask) + probe) & sh.ng_mask;
            const uint64_t ent = sh.ng_entries[idx];
            if (ngram_sam_detail::ng_unpack_tag(ent) == s_tags[n]) {
              const uint32_t cand_end = ngram_sam_detail::ng_unpack_pos(ent);
              if (cand_end >= sh_win_start && cand_end < sh_last &&
                  (sh_last - cand_end) >= static_cast<uint32_t>(min_hit)) {
                const uint32_t ext = ngram_sam_detail::exact_backward_match_len_cross(
                    sh, cand_end, sh_win_start, st, q_end, win_start,
                    static_cast<uint32_t>(kNgramSamMaxBackExt));
                if (ext >= sh_min_mlen && ext >= n) {
                  sm_len = ext;
                  sm_pos = cand_end;
                }
              }
            }
          }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const uint32_t o_len = __shfl_down_sync(0xFFFFFFFFu, sm_len, off);
          const uint32_t o_pos = __shfl_down_sync(0xFFFFFFFFu, sm_pos, off);
          if (o_len > sm_len || (o_len == sm_len && o_len > 0u && o_pos > sm_pos)) {
            sm_len = o_len;
            sm_pos = o_pos;
          }
        }
        const uint32_t sh_w_len = __shfl_sync(0xFFFFFFFFu, sm_len, 0);
        const uint32_t sh_w_pos = __shfl_sync(0xFFFFFFFFu, sm_pos, 0);
        if (sh_w_len >= sh_min_mlen) {
          win_byp     = 1u;
          win_mlen    = sh_w_len;
          win_pos     = sh_w_pos;
          win_src     = GLIMMER_SRC_SHARED;
          from_shared = true;
        }
      }
    }
  }

  const bool hit = (win_mlen >= min_mlen) && (win_src != GLIMMER_SRC_MISS);

  int32_t  draft_len  = 0;
  uint32_t avail_cont = 0u;
  if (hit) {
    const int32_t* const c_ring_toks = from_shared ? sh_ring_toks : st.ring_toks;
    const uint32_t       c_ring_mask = from_shared ? sh_ring_mask : st.ring_mask;
    const uint32_t c_end = from_shared ? sh_last : q_end;
    const uint32_t raw_avail = (c_end > win_pos) ? (c_end - win_pos) : 0u;
    const int32_t  raw_len   = (static_cast<uint32_t>(eff_max_k) < raw_avail)
        ? eff_max_k : static_cast<int32_t>(raw_avail);
    const int32_t  tok_l = (static_cast<int32_t>(lane) < raw_len)
        ? c_ring_toks[(win_pos + 1u + lane) & c_ring_mask]
        : 0;
    const uint32_t sent_mask = __ballot_sync(0xFFFFFFFFu, (static_cast<int32_t>(lane) < raw_len) && (tok_l < 0));
    draft_len  = (sent_mask != 0u) ? (__ffs(sent_mask) - 1) : raw_len;
    avail_cont = (sent_mask != 0u) ? static_cast<uint32_t>(draft_len) : raw_avail;
    if (d_draft_out != nullptr && static_cast<int32_t>(lane) < draft_len) {
      d_draft_out[lane] = tok_l;
    }
  }

  if (lane == 0u) {
    const bool bypass = hit && (win_mlen >= min_byp_mlen) && (draft_len >= min_hit);
    const uint32_t if_val = bypass ? 0u : 1u;
    if (d_draft_len_out)    *d_draft_len_out    = bypass ? draft_len : 0;
    if (d_used_bypass_flag) *d_used_bypass_flag = bypass ? 1 : 0;
    if (d_meta_out) {
      GlimmerNgramSamMeta m{};
      m.draft_len       = hit ? draft_len : 0;
      m.matched_len     = hit ? static_cast<int32_t>(win_mlen) : 0;
      m.source          = hit ? win_src : GLIMMER_SRC_MISS;
      m.bypass_dflash   = bypass ? 1 : 0;
      m.match_end_pos   = hit ? win_pos : 0u;
      m.avail_cont      = avail_cont;
      m.dflash_if_val   = if_val;
      m.sam_states_used = static_cast<uint32_t>(st.hdr->sam_num_states);
      *d_meta_out = m;
    }
#if GLIMMER_HAS_COND_GRAPH
    if (dflash_if_handle != 0) {
      cudaGraphSetConditional(dflash_if_handle, if_val);
    }
#else
    (void)dflash_if_handle;
#endif
  }
}

// Batched multi-slot proposer (`<<<B_slots, 32, 0, stream>>>`, zero host sync!, 0B spills)
__global__ __launch_bounds__(32)
void k_glimmer_ngram_sam_propose_batch(
    const GlimmerNgramSamSlotState* __restrict__ d_slots,
    const int32_t* __restrict__                  d_slot_ids,
    int32_t                                      B_slots,
    int32_t* __restrict__                        d_draft_out,       // [B_slots, max_k]
    int32_t* __restrict__                        d_draft_len_out,   // [B_slots]
    int32_t                                      max_k,
    int32_t* __restrict__                        d_used_bypass_out, // [B_slots]
    GlimmerNgramSamMeta* __restrict__            d_meta_out   = nullptr,
    const GlimmerNgramSamSlotState* __restrict__ shared_state = nullptr) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= B_slots) return;
  const int32_t sid = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
  const GlimmerNgramSamSlotState& st = d_slots[sid];
  const uint32_t lane = threadIdx.x;
  if (lane >= 32u) return;

  __shared__ uint32_t s_hash_lo[kNgramSamMaxN + 1];
  __shared__ uint32_t s_tags[kNgramSamMaxN + 1];
  __shared__ uint32_t s_sam_pos[kNgramSamMaxSamHops];
  __shared__ uint32_t s_sam_len[kNgramSamMaxSamHops];

  const int32_t  eff_max_k    = (max_k > 0 && max_k <= kNgramSamMaxDraftK) ? max_k : st.max_draft_k;
  const int32_t  min_hit      = st.min_hit_bypass;
  const uint32_t min_mlen     = static_cast<uint32_t>((st.min_match_len > 1) ? st.min_match_len : 1);
  const uint32_t raw_byp_mlen = static_cast<uint32_t>(
      (st.min_bypass_match_len > 1) ? st.min_bypass_match_len : kNgramSamDefaultMinBypassMatch);
  const uint32_t min_byp_mlen = (raw_byp_mlen > min_mlen) ? raw_byp_mlen : min_mlen;
  int32_t* out_row = d_draft_out + static_cast<size_t>(b) * eff_max_k;

  const bool ok = st.valid() && (eff_max_k > 0);
  const uint32_t cur_len = ok ? st.hdr->ring_len : 0u;
  if (!ok || cur_len < min_mlen) {
    if (lane == 0u) {
      if (d_draft_len_out)   d_draft_len_out[b]   = 0;
      if (d_used_bypass_out) d_used_bypass_out[b] = 0;
      if (d_meta_out)        d_meta_out[b]        = GlimmerNgramSamMeta{};
    }
    return;
  }

  const uint32_t win_start = (cur_len > st.ring_cap) ? (cur_len - st.ring_cap) : 0u;
  const uint32_t live_len  = cur_len - win_start;
  const uint32_t q_end     = cur_len - 1u;
  const uint32_t min_n     = static_cast<uint32_t>(st.min_ngram);
  const uint32_t max_n     = (live_len < static_cast<uint32_t>(st.max_ngram))
      ? live_len : static_cast<uint32_t>(st.max_ngram);

  if (lane == 0u) {
    uint64_t acc = 0ULL;
    for (uint32_t len = 1u; len <= max_n; ++len) {
      const int32_t tok = st.ring_toks[(q_end - (len - 1u)) & st.ring_mask];
      acc = ngram_sam_detail::ng_hash_step(acc, tok);
      if (len >= min_n) {
        const uint64_t h = ngram_sam_detail::ng_hash_final(acc, len);
        s_hash_lo[len] = static_cast<uint32_t>(h);
        s_tags[len]    = ngram_sam_detail::ng_tag(h, len);
      }
    }
    #pragma unroll
    for (int h = 0; h < kNgramSamMaxSamHops; ++h) {
      s_sam_pos[h] = 0u;
      s_sam_len[h] = 0u;
    }
    if (st.enable_sam && st.sam_len != nullptr && st.sam_link != nullptr) {
      int32_t q = st.sam_link[st.hdr->sam_last_state];
      #pragma unroll
      for (int h = 0; h < kNgramSamMaxSamHops; ++h) {
        if (q <= 0) break;
        uint32_t ep = st.sam_endpos[q];
        if (ep >= q_end) ep = st.sam_prevpos[q];
        s_sam_pos[h] = ep;
        s_sam_len[h] = static_cast<uint32_t>(st.sam_len[q]);
        q = st.sam_link[q];
      }
    }
  }
  __syncwarp();

  uint32_t my_byp  = 0u;
  uint32_t my_mlen = 0u;
  uint32_t my_pos  = 0u;
  int32_t  my_src  = GLIMMER_SRC_MISS;

  if (cur_len >= min_mlen + 1u) {
    if (lane < 24u) {
      const uint32_t g     = lane >> 2;
      const uint32_t probe = lane & 3u;
      const uint32_t n     = min_n + g;
      if (n <= max_n) {
        const uint32_t idx = ((s_hash_lo[n] & st.ng_mask) + probe) & st.ng_mask;
        const uint64_t ent = st.ng_entries[idx];
        if (ngram_sam_detail::ng_unpack_tag(ent) == s_tags[n]) {
          const uint32_t cand_end = ngram_sam_detail::ng_unpack_pos(ent);
          if (cand_end >= win_start && cand_end < q_end) {
            const uint32_t avail = q_end - cand_end;
            const uint32_t ext = ngram_sam_detail::exact_backward_match_len(
                st, cand_end, q_end, win_start, static_cast<uint32_t>(kNgramSamMaxBackExt));
            if (ext >= min_mlen && ext >= n) {
              my_mlen = ext;
              my_pos  = cand_end;
              my_src  = GLIMMER_SRC_NGRAM;
              my_byp  = (ext >= min_byp_mlen && avail >= static_cast<uint32_t>(min_hit)) ? 1u : 0u;
            }
          }
        }
      }
    } else {
      const int h = static_cast<int>(lane - 24u);
      const uint32_t cand_end = s_sam_pos[h];
      const uint32_t slen     = s_sam_len[h];
      if (slen >= min_mlen && cand_end >= win_start && cand_end < q_end) {
        const uint32_t avail = q_end - cand_end;
        const uint32_t check_cap = (slen < 64u) ? slen : 64u;
        const uint32_t verified = ngram_sam_detail::exact_backward_match_len(
            st, cand_end, q_end, win_start, check_cap);
        if (verified >= min_mlen) {
          my_mlen = (verified == check_cap && slen > check_cap) ? slen : verified;
          my_pos  = cand_end;
          my_src  = GLIMMER_SRC_SAM;
          my_byp  = (my_mlen >= min_byp_mlen && avail >= static_cast<uint32_t>(min_hit)) ? 1u : 0u;
        }
      }
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const uint32_t o_byp  = __shfl_down_sync(0xFFFFFFFFu, my_byp,  off);
    const uint32_t o_mlen = __shfl_down_sync(0xFFFFFFFFu, my_mlen, off);
    const uint32_t o_pos  = __shfl_down_sync(0xFFFFFFFFu, my_pos,  off);
    const int32_t  o_src  = __shfl_down_sync(0xFFFFFFFFu, my_src,  off);
    if (o_byp > my_byp ||
        (o_byp == my_byp && (o_mlen > my_mlen ||
         (o_mlen == my_mlen && o_mlen > 0u && o_pos > my_pos)))) {
      my_byp  = o_byp;
      my_mlen = o_mlen;
      my_pos  = o_pos;
      my_src  = o_src;
    }
  }

  uint32_t win_byp  = __shfl_sync(0xFFFFFFFFu, my_byp,  0);
  uint32_t win_mlen = __shfl_sync(0xFFFFFFFFu, my_mlen, 0);
  uint32_t win_pos  = __shfl_sync(0xFFFFFFFFu, my_pos,  0);
  int32_t  win_src  = __shfl_sync(0xFFFFFFFFu, my_src,  0);
  bool     from_shared = false;

  uint32_t       sh_last      = 0u;
  const int32_t* sh_ring_toks = nullptr;
  uint32_t       sh_ring_mask = 0u;
  if (win_byp == 0u && shared_state != nullptr) {
    const GlimmerNgramSamSlotState& sh = *shared_state;
    const uint32_t sh_min_mlen = (min_byp_mlen > 8u) ? min_byp_mlen : 8u;
    if (sh.valid() && sh.hdr != st.hdr && live_len >= sh_min_mlen) {
      const uint32_t sh_len = sh.hdr->ring_len;
      if (sh_len >= sh_min_mlen + static_cast<uint32_t>(min_hit)) {
        const uint32_t sh_win_start = (sh_len > sh.ring_cap) ? (sh_len - sh.ring_cap) : 0u;
        sh_last      = sh_len - 1u;
        sh_ring_toks = sh.ring_toks;
        sh_ring_mask = sh.ring_mask;
        uint32_t sm_len = 0u;
        uint32_t sm_pos = 0u;
        if (lane < 24u) {
          const uint32_t g     = lane >> 2;
          const uint32_t probe = lane & 3u;
          const uint32_t n     = min_n + g;
          if (n <= max_n) {
            const uint32_t idx = ((s_hash_lo[n] & sh.ng_mask) + probe) & sh.ng_mask;
            const uint64_t ent = sh.ng_entries[idx];
            if (ngram_sam_detail::ng_unpack_tag(ent) == s_tags[n]) {
              const uint32_t cand_end = ngram_sam_detail::ng_unpack_pos(ent);
              if (cand_end >= sh_win_start && cand_end < sh_last &&
                  (sh_last - cand_end) >= static_cast<uint32_t>(min_hit)) {
                const uint32_t ext = ngram_sam_detail::exact_backward_match_len_cross(
                    sh, cand_end, sh_win_start, st, q_end, win_start,
                    static_cast<uint32_t>(kNgramSamMaxBackExt));
                if (ext >= sh_min_mlen && ext >= n) {
                  sm_len = ext;
                  sm_pos = cand_end;
                }
              }
            }
          }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const uint32_t o_len = __shfl_down_sync(0xFFFFFFFFu, sm_len, off);
          const uint32_t o_pos = __shfl_down_sync(0xFFFFFFFFu, sm_pos, off);
          if (o_len > sm_len || (o_len == sm_len && o_len > 0u && o_pos > sm_pos)) {
            sm_len = o_len;
            sm_pos = o_pos;
          }
        }
        const uint32_t sh_w_len = __shfl_sync(0xFFFFFFFFu, sm_len, 0);
        const uint32_t sh_w_pos = __shfl_sync(0xFFFFFFFFu, sm_pos, 0);
        if (sh_w_len >= sh_min_mlen) {
          win_byp     = 1u;
          win_mlen    = sh_w_len;
          win_pos     = sh_w_pos;
          win_src     = GLIMMER_SRC_SHARED;
          from_shared = true;
        }
      }
    }
  }

  const bool hit = (win_mlen >= min_mlen) && (win_src != GLIMMER_SRC_MISS);

  int32_t  draft_len  = 0;
  uint32_t avail_cont = 0u;
  if (hit) {
    const int32_t* const c_ring_toks = from_shared ? sh_ring_toks : st.ring_toks;
    const uint32_t       c_ring_mask = from_shared ? sh_ring_mask : st.ring_mask;
    const uint32_t c_end = from_shared ? sh_last : q_end;
    const uint32_t raw_avail = (c_end > win_pos) ? (c_end - win_pos) : 0u;
    const int32_t  raw_len   = (static_cast<uint32_t>(eff_max_k) < raw_avail)
        ? eff_max_k : static_cast<int32_t>(raw_avail);
    const int32_t  tok_l = (static_cast<int32_t>(lane) < raw_len)
        ? c_ring_toks[(win_pos + 1u + lane) & c_ring_mask]
        : 0;
    const uint32_t sent_mask = __ballot_sync(0xFFFFFFFFu, (static_cast<int32_t>(lane) < raw_len) && (tok_l < 0));
    draft_len  = (sent_mask != 0u) ? (__ffs(sent_mask) - 1) : raw_len;
    avail_cont = (sent_mask != 0u) ? static_cast<uint32_t>(draft_len) : raw_avail;
    if (static_cast<int32_t>(lane) < draft_len) {
      out_row[lane] = tok_l;
    }
  }

  if (lane == 0u) {
    const bool bypass = hit && (win_mlen >= min_byp_mlen) && (draft_len >= min_hit);
    if (d_draft_len_out)   d_draft_len_out[b]   = bypass ? draft_len : 0;
    if (d_used_bypass_out) d_used_bypass_out[b] = bypass ? 1 : 0;
    if (d_meta_out) {
      GlimmerNgramSamMeta m{};
      m.draft_len       = hit ? draft_len : 0;
      m.matched_len     = hit ? static_cast<int32_t>(win_mlen) : 0;
      m.source          = hit ? win_src : GLIMMER_SRC_MISS;
      m.bypass_dflash   = bypass ? 1 : 0;
      m.match_end_pos   = hit ? win_pos : 0u;
      m.avail_cont      = avail_cont;
      m.dflash_if_val   = bypass ? 0u : 1u;
      m.sam_states_used = static_cast<uint32_t>(st.hdr->sam_num_states);
      d_meta_out[b] = m;
    }
  }
}

// =============================================================================
// GlimmerNgramSamPool — Contiguous Multi-Slot GPU Allocator (1..32 slots)
// =============================================================================
struct GlimmerNgramSamPool {
  GlimmerNgramSamConfig     cfg{};
  GlimmerNgramSamConfig     slot0_cfg{};
  GlimmerNgramSamConfig     shared_slot_cfg{};
  int32_t                   num_slots              = 0;
  int32_t                   shared_slot_id         = -1;
  size_t                    slot0_slab_bytes       = 0;
  size_t                    shared_slot_slab_bytes = 0;
  size_t                    slab_stride            = 0;
  size_t                    total_slab_bytes       = 0;
  uint8_t*                  d_slab_base            = nullptr;
  GlimmerNgramSamSlotState* d_slot_tbl             = nullptr;

  static constexpr int32_t kAsyncMaxSlots  = 128;
  static constexpr int32_t kAsyncRingSlots = 4;
  static constexpr int32_t kAsyncSlotCap   = 4096;  // 4 * 4096 * 4 B = 64 KiB staging ring

  mutable cudaStream_t sam_async_stream                      = nullptr;
  const strata::locality_domain::ProcessSmQuotaPartitioner* sm_quota_partitioner = nullptr;
  mutable int32_t*     d_async_tok_ring                      = nullptr;
  mutable cudaEvent_t  ev_stage_ready[kAsyncRingSlots]{};
  mutable cudaEvent_t  ev_buf_done[kAsyncRingSlots]{};
  mutable cudaEvent_t  ev_slot_done[kAsyncMaxSlots]{};
  mutable bool         buf_in_use[kAsyncRingSlots]{};
  mutable bool         slot_async_pending[kAsyncMaxSlots]{};
  mutable bool         slot_waited[kAsyncMaxSlots]{};
  mutable cudaStream_t slot_waited_stream[kAsyncMaxSlots]{};
  mutable uint64_t     async_next_idx                        = 0ULL;
  mutable bool         async_ready                           = false;
  mutable bool         async_failed                          = false;
  mutable bool         async_any_pending                     = false;

  static inline bool async_prefill_enabled() noexcept {
    static const bool on = []() {
      const char* ev = std::getenv("NEUTR_SAM_ASYNC_PREFILL");
      return !(ev != nullptr && ev[0] == '0' && ev[1] == '\0');
    }();
    return on;
  }

  static inline bool stream_is_capturing(cudaStream_t stream) noexcept {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    return (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone);
  }

  inline void set_sm_quota_partitioner(
      const strata::locality_domain::ProcessSmQuotaPartitioner* part) noexcept {
    sm_quota_partitioner = part;
  }

  inline bool ensure_async_initialized() const noexcept {
    if (async_ready) return true;
    if (async_failed || num_slots <= 0 || num_slots > kAsyncMaxSlots) return false;
    cudaError_t ce = cudaSuccess;
    if (sm_quota_partitioner != nullptr && sm_quota_partitioner->active) {
      if (!sm_quota_partitioner->create_aux_stream(&sam_async_stream, cudaStreamNonBlocking)) {
        ce = cudaErrorUnknown;
      }
    } else {
      int least_prio = 0, greatest_prio = 0;
      ce = cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
      if (ce == cudaSuccess) {
        ce = cudaStreamCreateWithPriority(&sam_async_stream, cudaStreamNonBlocking, least_prio);
      } else {
        (void)cudaGetLastError();
        ce = cudaStreamCreateWithFlags(&sam_async_stream, cudaStreamNonBlocking);
      }
    }
    if (ce != cudaSuccess || sam_async_stream == nullptr) {
      (void)cudaGetLastError();
      destroy_async();
      async_failed = true;
      return false;
    }
    ce = cudaMalloc(
        reinterpret_cast<void**>(&d_async_tok_ring),
        static_cast<size_t>(kAsyncRingSlots) * static_cast<size_t>(kAsyncSlotCap) * sizeof(int32_t));
    if (ce != cudaSuccess || d_async_tok_ring == nullptr) {
      (void)cudaGetLastError();
      destroy_async();
      async_failed = true;
      return false;
    }
    for (int32_t b = 0; b < kAsyncRingSlots; ++b) {
      if (cudaEventCreateWithFlags(&ev_stage_ready[b], cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&ev_buf_done[b], cudaEventDisableTiming) != cudaSuccess) {
        (void)cudaGetLastError();
        destroy_async();
        async_failed = true;
        return false;
      }
      buf_in_use[b] = false;
    }
    for (int32_t s = 0; s < num_slots; ++s) {
      if (cudaEventCreateWithFlags(&ev_slot_done[s], cudaEventDisableTiming) != cudaSuccess) {
        (void)cudaGetLastError();
        destroy_async();
        async_failed = true;
        return false;
      }
      slot_async_pending[s] = false;
      slot_waited[s]        = false;
      slot_waited_stream[s] = nullptr;
    }
    async_next_idx    = 0ULL;
    async_any_pending = false;
    async_ready       = true;
    return true;
  }

  inline void destroy_async() const noexcept {
    if (sam_async_stream != nullptr) {
      (void)cudaStreamSynchronize(sam_async_stream);
    }
    for (int32_t s = 0; s < kAsyncMaxSlots; ++s) {
      if (ev_slot_done[s] != nullptr) {
        (void)cudaEventDestroy(ev_slot_done[s]);
        ev_slot_done[s] = nullptr;
      }
      slot_async_pending[s] = false;
      slot_waited[s]        = false;
      slot_waited_stream[s] = nullptr;
    }
    for (int32_t b = 0; b < kAsyncRingSlots; ++b) {
      if (ev_stage_ready[b] != nullptr) {
        (void)cudaEventDestroy(ev_stage_ready[b]);
        ev_stage_ready[b] = nullptr;
      }
      if (ev_buf_done[b] != nullptr) {
        (void)cudaEventDestroy(ev_buf_done[b]);
        ev_buf_done[b] = nullptr;
      }
      buf_in_use[b] = false;
    }
    if (d_async_tok_ring != nullptr) {
      (void)cudaFree(d_async_tok_ring);
      d_async_tok_ring = nullptr;
    }
    if (sam_async_stream != nullptr) {
      (void)cudaStreamDestroy(sam_async_stream);
      sam_async_stream = nullptr;
    }
    async_next_idx    = 0ULL;
    async_any_pending = false;
    async_ready       = false;
  }

  inline void wait_async_ingest(int32_t sid, cudaStream_t stream = 0) const noexcept {
    if (!async_ready || !async_any_pending || sid < 0 || sid >= num_slots || sid >= kAsyncMaxSlots) return;
    if (!slot_async_pending[sid]) return;
    if (slot_waited[sid] && slot_waited_stream[sid] == stream) return;
    if (stream_is_capturing(stream)) return;
    if (ev_slot_done[sid] != nullptr) {
      (void)cudaStreamWaitEvent(stream, ev_slot_done[sid], 0);
      slot_waited[sid]        = true;
      slot_waited_stream[sid] = stream;
    }
  }

  inline void wait_async_ingest_all(cudaStream_t stream = 0) const noexcept {
    if (!async_ready || !async_any_pending || stream_is_capturing(stream)) return;
    for (int32_t s = 0; s < num_slots && s < kAsyncMaxSlots; ++s) {
      if (slot_async_pending[s] && !(slot_waited[s] && slot_waited_stream[s] == stream)) {
        if (ev_slot_done[s] != nullptr) {
          (void)cudaStreamWaitEvent(stream, ev_slot_done[s], 0);
          slot_waited[s]        = true;
          slot_waited_stream[s] = stream;
        }
      }
    }
  }

  // Drain all pending async SAM ingest work before entering CUDA Graph capture or
  // launching a captured graph whose body skips wait_async_ingest() during capture.
  inline void sync_async_ingest_before_capture(cudaStream_t stream = 0) const noexcept {
    if (!async_ready || !async_any_pending) return;
    if (!stream_is_capturing(stream)) {
      wait_async_ingest_all(stream);
    }
    if (sam_async_stream != nullptr && !stream_is_capturing(sam_async_stream)) {
      (void)cudaStreamSynchronize(sam_async_stream);
      for (int32_t s = 0; s < num_slots && s < kAsyncMaxSlots; ++s) {
        slot_async_pending[s] = false;
        slot_waited[s]        = false;
        slot_waited_stream[s] = nullptr;
      }
      for (int32_t b = 0; b < kAsyncRingSlots; ++b) {
        buf_in_use[b] = false;
      }
      async_any_pending = false;
    }
  }

  static inline size_t align128(size_t n) noexcept { return (n + 127u) & ~size_t(127u); }

  static inline GlimmerNgramSamConfig resolve_slot0_cfg(const GlimmerNgramSamConfig& c) noexcept {
    GlimmerNgramSamConfig s0 = c;
    if (c.expand_slot0 && c.ring_capacity >= kNgramSamDefaultRingCap) {
      if (s0.ring_capacity  < kNgramSamSlot0RingCap)     s0.ring_capacity  = kNgramSamSlot0RingCap;
      if (s0.ng_table_size  < kNgramSamSlot0NgTabSize)   s0.ng_table_size  = kNgramSamSlot0NgTabSize;
      if (s0.sam_max_states < kNgramSamSlot0SamStates)   s0.sam_max_states = kNgramSamSlot0SamStates;
      if (s0.sam_max_edges  < kNgramSamSlot0SamEdges)    s0.sam_max_edges  = kNgramSamSlot0SamEdges;
      if (s0.sam_hash_size  < kNgramSamSlot0SamHashSize) s0.sam_hash_size  = kNgramSamSlot0SamHashSize;
    }
    return s0;
  }

  static inline GlimmerNgramSamConfig resolve_shared_slot_cfg(const GlimmerNgramSamConfig& c) noexcept {
    // O1 + H1: Shared hint slot uses N-gram lookup only (never online SAM state),
    // expanded to 131,072-token ring & 131,072-entry table to eliminate wrap eviction.
    GlimmerNgramSamConfig sh = c;
    sh.enable_sam     = false;
    sh.ring_capacity  = (c.ring_capacity < kNgramSamSlot0RingCap) ? kNgramSamSlot0RingCap : c.ring_capacity;
    sh.ng_table_size  = (c.ng_table_size < kNgramSamSlot0NgTabSize) ? kNgramSamSlot0NgTabSize : c.ng_table_size;
    sh.sam_max_states = 0u;
    sh.sam_max_edges  = 0u;
    sh.sam_hash_size  = 0u;
    return sh;
  }

  inline const GlimmerNgramSamConfig& config_for_slot(int32_t sid) const noexcept {
    if (sid == shared_slot_id && shared_slot_id >= 0) return shared_slot_cfg;
    if (sid == 0) return slot0_cfg;
    return cfg;
  }

  inline size_t slot_offset_bytes(int32_t sid) const noexcept {
    size_t off = 0;
    for (int32_t s = 0; s < sid; ++s) {
      if (s == shared_slot_id && shared_slot_id >= 0) off += shared_slot_slab_bytes;
      else if (s == 0)                                off += slot0_slab_bytes;
      else                                            off += slab_stride;
    }
    return off;
  }

  static inline size_t compute_slab_bytes(const GlimmerNgramSamConfig& c) noexcept {
    size_t off = 0;
    off += align128(sizeof(GlimmerNgramSamSlotHeader));
    off += align128(static_cast<size_t>(c.ring_capacity) * sizeof(int32_t));
    off += align128(static_cast<size_t>(c.ng_table_size) * sizeof(uint64_t));
    if (c.enable_sam) {
      off += align128(static_cast<size_t>(c.sam_max_states) * sizeof(int32_t));  // len
      off += align128(static_cast<size_t>(c.sam_max_states) * sizeof(int32_t));  // link
      off += align128(static_cast<size_t>(c.sam_max_states) * sizeof(uint32_t)); // endpos
      off += align128(static_cast<size_t>(c.sam_max_states) * sizeof(uint32_t)); // prevpos
      off += align128(static_cast<size_t>(c.sam_max_states) * sizeof(int32_t));  // edge_hd
      off += align128(static_cast<size_t>(c.sam_max_edges)  * sizeof(GlimmerSamEdge));
      off += align128(static_cast<size_t>(c.sam_hash_size)  * sizeof(GlimmerSamHashEntry));
    }
    return align128(off);
  }

  inline GlimmerNgramSamSlotState make_slot_view(int32_t sid) const noexcept {
    GlimmerNgramSamSlotState st{};
    if (d_slab_base == nullptr || sid < 0 || sid >= num_slots) return st;
    const GlimmerNgramSamConfig& sc = config_for_slot(sid);
    uint8_t* p = d_slab_base + slot_offset_bytes(sid);
    size_t off = 0;
    st.hdr       = reinterpret_cast<GlimmerNgramSamSlotHeader*>(p + off);
    off += align128(sizeof(GlimmerNgramSamSlotHeader));
    st.ring_toks  = reinterpret_cast<int32_t*>(p + off);
    off += align128(static_cast<size_t>(sc.ring_capacity) * sizeof(int32_t));
    st.ng_entries = reinterpret_cast<uint64_t*>(p + off);
    off += align128(static_cast<size_t>(sc.ng_table_size) * sizeof(uint64_t));
    if (sc.enable_sam) {
      st.sam_len     = reinterpret_cast<int32_t*>(p + off);
      off += align128(static_cast<size_t>(sc.sam_max_states) * sizeof(int32_t));
      st.sam_link    = reinterpret_cast<int32_t*>(p + off);
      off += align128(static_cast<size_t>(sc.sam_max_states) * sizeof(int32_t));
      st.sam_endpos  = reinterpret_cast<uint32_t*>(p + off);
      off += align128(static_cast<size_t>(sc.sam_max_states) * sizeof(uint32_t));
      st.sam_prevpos = reinterpret_cast<uint32_t*>(p + off);
      off += align128(static_cast<size_t>(sc.sam_max_states) * sizeof(uint32_t));
      st.sam_edge_hd = reinterpret_cast<int32_t*>(p + off);
      off += align128(static_cast<size_t>(sc.sam_max_states) * sizeof(int32_t));
      st.sam_edges   = reinterpret_cast<GlimmerSamEdge*>(p + off);
      off += align128(static_cast<size_t>(sc.sam_max_edges) * sizeof(GlimmerSamEdge));
      st.sam_htab    = reinterpret_cast<GlimmerSamHashEntry*>(p + off);
    }
    st.ring_cap             = sc.ring_capacity;
    st.ring_mask            = sc.ring_capacity - 1u;
    st.ng_mask              = sc.ng_table_size - 1u;
    st.sam_max_states       = sc.sam_max_states;
    st.sam_max_edges        = sc.sam_max_edges;
    st.sam_hash_mask        = (sc.sam_hash_size > 0u) ? (sc.sam_hash_size - 1u) : 0u;
    st.max_draft_k          = sc.max_draft_k;
    st.min_hit_bypass       = sc.min_hit_bypass;
    st.min_match_len        = sc.min_match_len;
    st.min_bypass_match_len = sc.min_bypass_match_len;
    st.min_ngram            = sc.min_ngram;
    st.max_ngram            = sc.max_ngram;
    st.enable_sam           = sc.enable_sam ? 1 : 0;
    return st;
  }

  cudaError_t init(int32_t max_slots, const GlimmerNgramSamConfig& config = GlimmerNgramSamConfig{},
                   cudaStream_t stream = 0, int32_t shared_slot_override = -1) {
    destroy();
    if (max_slots <= 0 || max_slots > 128) return cudaErrorInvalidValue;
    cfg                    = config;
    slot0_cfg              = resolve_slot0_cfg(config);
    shared_slot_id         = (shared_slot_override >= 0 && shared_slot_override < max_slots)
                                 ? shared_slot_override : -1;
    shared_slot_cfg        = resolve_shared_slot_cfg(config);
    num_slots              = max_slots;
    slot0_slab_bytes       = compute_slab_bytes(slot0_cfg);
    shared_slot_slab_bytes = compute_slab_bytes(shared_slot_cfg);
    slab_stride            = compute_slab_bytes(cfg);
    total_slab_bytes       = slot_offset_bytes(num_slots);
    cudaError_t ce = cudaMalloc(&d_slab_base, total_slab_bytes);
    if (ce != cudaSuccess) { destroy(); return ce; }
    ce = cudaMalloc(&d_slot_tbl, static_cast<size_t>(num_slots) * sizeof(GlimmerNgramSamSlotState));
    if (ce != cudaSuccess) { destroy(); return ce; }

    GlimmerNgramSamSlotState h_tbl[128];
    for (int32_t s = 0; s < num_slots; ++s) {
      h_tbl[s] = make_slot_view(s);
    }
    ce = cudaMemcpyAsync(d_slot_tbl, h_tbl,
                         static_cast<size_t>(num_slots) * sizeof(GlimmerNgramSamSlotState),
                         cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) { destroy(); return ce; }
    for (int32_t s = 0; s < num_slots; ++s) {
      reset_slot(s, stream);
    }
    return cudaSuccess;
  }

  void destroy() noexcept {
    destroy_async();
    if (d_slab_base) { cudaFree(d_slab_base); d_slab_base = nullptr; }
    if (d_slot_tbl)  { cudaFree(d_slot_tbl);  d_slot_tbl  = nullptr; }
    num_slots              = 0;
    shared_slot_id         = -1;
    slot0_slab_bytes       = 0;
    shared_slot_slab_bytes = 0;
    slab_stride            = 0;
    total_slab_bytes       = 0;
    async_failed           = false;
  }

  ~GlimmerNgramSamPool() { destroy(); }
  GlimmerNgramSamPool() = default;
  GlimmerNgramSamPool(const GlimmerNgramSamPool&) = delete;
  GlimmerNgramSamPool& operator=(const GlimmerNgramSamPool&) = delete;

  inline GlimmerNgramSamSlotState slot_state(int32_t sid) const noexcept {
    return make_slot_view(sid);
  }

  inline const GlimmerNgramSamSlotState* slot_state_dev_ptr(int32_t sid) const noexcept {
    return (d_slot_tbl != nullptr && sid >= 0 && sid < num_slots) ? (d_slot_tbl + sid) : nullptr;
  }

  inline size_t total_vram_bytes() const noexcept {
    return total_slab_bytes;
  }

  inline void reset_slot(int32_t sid, cudaStream_t stream = 0) const {
    if (sid < 0 || sid >= num_slots) return;
    wait_async_ingest(sid, stream);
    k_glimmer_ngram_sam_reset<<<1u, 256u, 0, stream>>>(make_slot_view(sid));
  }

  // Overlaps single-thread SAM/n-gram ingest on a dedicated low-priority non-blocking side stream.
  // Copies each chunk's token IDs (<= 16 KiB for 4K chunk) into a 4-slot device staging ring on
  // `main_stream`, orders `sam_async_stream` after that D2D copy, and records a per-slot completion
  // event waited on before any non-async SAM read/write/reset on `main_stream`.
  // Returns true if queued asynchronously, false if caller should fall back to `enqueue_ingest`.
  inline bool enqueue_ingest_async(int32_t sid, const int32_t* d_new_toks, int32_t n_new,
                                   cudaStream_t main_stream = 0) const {
    if (!async_prefill_enabled() || sid < 0 || sid >= num_slots || sid >= kAsyncMaxSlots ||
        d_new_toks == nullptr || n_new <= 1 || stream_is_capturing(main_stream)) {
      return false;
    }
    if (!ensure_async_initialized()) return false;
    const GlimmerNgramSamSlotState st = make_slot_view(sid);
    bool queued_any = false;
    for (int32_t off = 0; off < n_new; off += kAsyncSlotCap) {
      const int32_t sub = (n_new - off < kAsyncSlotCap) ? (n_new - off) : kAsyncSlotCap;
      const int32_t b   = static_cast<int32_t>(async_next_idx & static_cast<uint64_t>(kAsyncRingSlots - 1));
      async_next_idx += 1ULL;
      if (buf_in_use[b]) {
        (void)cudaStreamWaitEvent(main_stream, ev_buf_done[b], 0);
      }
      int32_t* dst = d_async_tok_ring + static_cast<size_t>(b) * static_cast<size_t>(kAsyncSlotCap);
      if (cudaMemcpyAsync(dst, d_new_toks + off, static_cast<size_t>(sub) * sizeof(int32_t),
                          cudaMemcpyDeviceToDevice, main_stream) != cudaSuccess) {
        (void)cudaGetLastError();
        if (queued_any && cudaEventRecord(ev_slot_done[sid], sam_async_stream) == cudaSuccess) {
          slot_async_pending[sid] = true;
          slot_waited[sid]        = false;
          slot_waited_stream[sid] = nullptr;
          async_any_pending       = true;
        }
        return queued_any;
      }
      if (cudaEventRecord(ev_stage_ready[b], main_stream) != cudaSuccess ||
          cudaStreamWaitEvent(sam_async_stream, ev_stage_ready[b], 0) != cudaSuccess) {
        (void)cudaGetLastError();
        if (queued_any && cudaEventRecord(ev_slot_done[sid], sam_async_stream) == cudaSuccess) {
          slot_async_pending[sid] = true;
          slot_waited[sid]        = false;
          slot_waited_stream[sid] = nullptr;
          async_any_pending       = true;
        }
        return queued_any;
      }
      k_glimmer_ngram_sam_ingest<<<1u, 32u, 0, sam_async_stream>>>(st, dst, sub);
      queued_any = true;
      if (cudaEventRecord(ev_buf_done[b], sam_async_stream) != cudaSuccess) {
        (void)cudaGetLastError();
        break;
      }
      buf_in_use[b] = true;
    }
    if (queued_any && cudaEventRecord(ev_slot_done[sid], sam_async_stream) == cudaSuccess) {
      slot_async_pending[sid] = true;
      slot_waited[sid]        = false;
      slot_waited_stream[sid] = nullptr;
      async_any_pending       = true;
    }
    return queued_any;
  }

  inline void enqueue_ingest(int32_t sid, const int32_t* d_new_toks, int32_t n_new,
                             cudaStream_t stream = 0) const {
    if (sid < 0 || sid >= num_slots || n_new <= 0) return;
    wait_async_ingest(sid, stream);
    k_glimmer_ngram_sam_ingest<<<1u, 32u, 0, stream>>>(make_slot_view(sid), d_new_toks, n_new);
  }

  // Parallel `<<<32, 256>>>` 3..8-gram ingest for `sam_shared_slot` (O1 + H1, zero host sync!).
  // Inserts a `-1` boundary sentinel before the new hint when `insert_sentinel == true`.
  inline void enqueue_shared_ingest_parallel(
      int32_t sid, const int32_t* d_new_toks, int32_t n_new,
      bool insert_sentinel, cudaStream_t stream = 0) const {
    if (sid < 0 || sid >= num_slots || d_new_toks == nullptr || n_new <= 0) return;
    wait_async_ingest(sid, stream);
    const GlimmerNgramSamSlotState st = make_slot_view(sid);
    const int32_t sent = insert_sentinel ? 1 : 0;
    k_glimmer_ngram_shared_copy_ring<<<32u, 256u, 0, stream>>>(st, d_new_toks, n_new, sent);
    k_glimmer_ngram_shared_index_parallel<<<32u, 256u, 0, stream>>>(st, n_new, sent);
    k_glimmer_ngram_shared_commit_len<<<1u, 32u, 0, stream>>>(st, n_new, sent);
  }

  inline void enqueue_ingest_dev_count(int32_t sid, const int32_t* d_new_toks,
                                       const int32_t* d_n_new, int32_t max_n_new,
                                       cudaStream_t stream = 0) const {
    if (sid < 0 || sid >= num_slots || max_n_new <= 0) return;
    wait_async_ingest(sid, stream);
    k_glimmer_ngram_sam_ingest_dev_count<<<1u, 32u, 0, stream>>>(
        make_slot_view(sid), d_new_toks, d_n_new, max_n_new);
  }

  inline void enqueue_propose(int32_t sid, int32_t* d_draft_out, int32_t* d_draft_len_out,
                              int32_t max_k, int32_t* d_used_bypass_flag,
                              GlimmerCondHandle_t dflash_if_handle = 0,
                              GlimmerNgramSamMeta* d_meta_out = nullptr,
                              int32_t min_hit_override = -1,
                              cudaStream_t stream = 0,
                              const GlimmerNgramSamSlotState* d_shared_state = nullptr) const {
    if (sid < 0 || sid >= num_slots) return;
    if (d_shared_state != nullptr) wait_async_ingest_all(stream);
    else                           wait_async_ingest(sid, stream);
    k_glimmer_ngram_sam_propose<<<1u, 32u, 0, stream>>>(
        make_slot_view(sid), d_draft_out, d_draft_len_out, max_k, d_used_bypass_flag,
        dflash_if_handle, d_meta_out, min_hit_override, d_shared_state);
  }
};

// =============================================================================
// On-Device Conditional CUDA 12.4+/13.0 WHILE + IF Speculative Loop Controller
//
// Graph topology (100% resident on GPU, ZERO host syncs per step!):
//   [k_glimmer_cond_while_seed]
//     -> [WHILE(while_handle)]
//          1) k_glimmer_ngram_sam_propose  -> sets `dflash_if_handle` (0=bypass, 1=run)
//          2) IF(dflash_if_handle)         -> runs 5-layer DFlash-2 forward pass
//          3) caller `verify_commit_fn`    -> target verify + KV commit + ingest + rollback
//          4) k_glimmer_cond_while_ctrl    -> increments step, checks EOS/cancel/max_steps
// =============================================================================
struct alignas(64) GlimmerCondWhileCtrlBlock {
  volatile int32_t cancel_mask;    // host CPU writes non-zero to abort immediately
  volatile int32_t active_mask;    // bit 0 active (1 = run)
  int32_t          step_counter;   // completed loop iterations
  int32_t          eos_hit;        // set to 1 by verify kernel on EOS token
  int32_t          bypass_steps;   // count of steps that bypassed DFlash-2 via N-Gram/SAM
  int32_t          dflash_steps;   // count of steps that executed DFlash-2
  int32_t          max_steps;      // dynamic max steps per launch (readable without re-capture!)
  int32_t          pad[9];
};

__global__ __launch_bounds__(32)
void k_glimmer_cond_while_seed(
    GlimmerCondWhileCtrlBlock* ctrl,
    GlimmerCondHandle_t        while_handle) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || ctrl == nullptr) return;
  ctrl->step_counter = 0;
  ctrl->eos_hit      = 0;
  ctrl->bypass_steps = 0;
  ctrl->dflash_steps = 0;
  __threadfence_system();
  const uint32_t act  = static_cast<uint32_t>(ngram_sam_detail::ld_acquire_sys_i32(&ctrl->active_mask));
  const uint32_t canc = static_cast<uint32_t>(ngram_sam_detail::ld_acquire_sys_i32(&ctrl->cancel_mask));
  const int32_t  mxs  = ctrl->max_steps;
  const unsigned int go = (mxs > 0 && ((act & ~canc) != 0u)) ? 1u : 0u;
#if GLIMMER_HAS_COND_GRAPH
  if (while_handle != 0) cudaGraphSetConditional(while_handle, go);
#else
  (void)while_handle; (void)go;
#endif
}

__global__ __launch_bounds__(32)
void k_glimmer_cond_while_ctrl(
    GlimmerCondWhileCtrlBlock* ctrl,
    const int32_t* __restrict__ d_used_bypass_flag,
    GlimmerCondHandle_t        while_handle) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || ctrl == nullptr) return;
  if (d_used_bypass_flag != nullptr) {
    if (*d_used_bypass_flag != 0) ctrl->bypass_steps += 1;
    else                          ctrl->dflash_steps += 1;
  }
  const int32_t next_step = ctrl->step_counter + 1;
  ctrl->step_counter = next_step;
  __threadfence_system();
  const uint32_t act  = static_cast<uint32_t>(ngram_sam_detail::ld_acquire_sys_i32(&ctrl->active_mask));
  const uint32_t canc = static_cast<uint32_t>(ngram_sam_detail::ld_acquire_sys_i32(&ctrl->cancel_mask));
  const bool keep = (next_step < ctrl->max_steps) && (ctrl->eos_hit == 0) && ((act & ~canc) != 0u);
#if GLIMMER_HAS_COND_GRAPH
  if (while_handle != 0) cudaGraphSetConditional(while_handle, keep ? 1u : 0u);
#else
  (void)while_handle; (void)keep;
#endif
}

struct GlimmerCondWhileSpecLoop {
  GlimmerCondWhileCtrlBlock* h_ctrl   = nullptr;
  GlimmerCondWhileCtrlBlock* d_ctrl   = nullptr;
  cudaGraph_t                root_g   = nullptr;
  cudaGraphExec_t            exec_g   = nullptr;
  GlimmerCondHandle_t        h_while  = 0;
  GlimmerCondHandle_t        h_dflash = 0;

  static constexpr bool supported() noexcept { return GLIMMER_HAS_COND_GRAPH != 0; }

  cudaError_t init_ctrl() {
    if (h_ctrl != nullptr) return cudaSuccess;
    cudaError_t ce = cudaHostAlloc(
        reinterpret_cast<void**>(&h_ctrl), sizeof(GlimmerCondWhileCtrlBlock),
        cudaHostAllocMapped);
    if (ce != cudaSuccess) { h_ctrl = nullptr; return ce; }
    ce = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_ctrl), h_ctrl, 0);
    if (ce != cudaSuccess) {
      cudaFreeHost(h_ctrl);
      h_ctrl = nullptr; d_ctrl = nullptr;
      return ce;
    }
    std::memset(h_ctrl, 0, sizeof(GlimmerCondWhileCtrlBlock));
    h_ctrl->active_mask = 1;
    h_ctrl->max_steps   = 1;
    return cudaSuccess;
  }

  void destroy_graph() noexcept {
    if (exec_g) { cudaGraphExecDestroy(exec_g); exec_g = nullptr; }
    if (root_g) { cudaGraphDestroy(root_g);     root_g = nullptr; }
    h_while  = 0;
    h_dflash = 0;
  }

  void destroy() noexcept {
    destroy_graph();
    if (h_ctrl) { cudaFreeHost(h_ctrl); h_ctrl = nullptr; d_ctrl = nullptr; }
  }

  ~GlimmerCondWhileSpecLoop() { destroy(); }
  GlimmerCondWhileSpecLoop() = default;
  GlimmerCondWhileSpecLoop(const GlimmerCondWhileSpecLoop&) = delete;
  GlimmerCondWhileSpecLoop& operator=(const GlimmerCondWhileSpecLoop&) = delete;

  // Builds a complete GPU-resident conditional WHILE + IF(dflash_if) graph:
  //   dflash_body_fn(cudaStream_t cap_st): enqueues DFlash-2 forward pass
  //   post_draft_fn(cudaStream_t cap_st):  enqueues target verify + commit + ingest + rollback
  template <typename DFlashBodyFn, typename PostDraftFn>
  cudaError_t build(
      cudaStream_t                    stream,
      GlimmerNgramSamSlotState        slot_state,
      int32_t*                        d_draft_out,
      int32_t*                        d_draft_len_out,
      int32_t                         max_k,
      int32_t*                        d_used_bypass_flag,
      GlimmerNgramSamMeta*            d_meta_out,
      int32_t                         min_hit_override,
      DFlashBodyFn&&                  dflash_body_fn,
      PostDraftFn&&                   post_draft_fn,
      bool                            release_template_graph = true,
      const GlimmerNgramSamSlotState* d_shared_state         = nullptr) {
#if GLIMMER_HAS_COND_GRAPH
    cudaError_t ce = init_ctrl();
    if (ce != cudaSuccess) return ce;
    destroy_graph();

    ce = cudaGraphCreate(&root_g, 0);
    if (ce != cudaSuccess) return ce;

    ce = cudaGraphConditionalHandleCreate(&h_while, root_g, 0u, 0u);
    if (ce != cudaSuccess) { destroy_graph(); return ce; }
    ce = cudaGraphConditionalHandleCreate(&h_dflash, root_g, 1u, 0u);
    if (ce != cudaSuccess) { destroy_graph(); return ce; }

    // 1. Seed kernel node in root_g
    cudaGraphNode_t n_seed = nullptr;
    {
      GlimmerCondWhileCtrlBlock* a_ctrl = d_ctrl;
      GlimmerCondHandle_t        a_hw   = h_while;
      void* args[] = {&a_ctrl, &a_hw};
      cudaKernelNodeParams kp{};
      kp.func           = reinterpret_cast<void*>(k_glimmer_cond_while_seed);
      kp.gridDim        = dim3(1u, 1u, 1u);
      kp.blockDim       = dim3(32u, 1u, 1u);
      kp.sharedMemBytes = 0;
      kp.kernelParams   = args;
      ce = cudaGraphAddKernelNode(&n_seed, root_g, nullptr, 0, &kp);
      if (ce != cudaSuccess) { destroy_graph(); return ce; }
    }

    // 2. WHILE(h_while) node in root_g
    cudaGraphNode_t n_while = nullptr;
    cudaGraph_t     while_body = nullptr;
    {
      cudaGraphNodeParams np{};
      np.type               = cudaGraphNodeTypeConditional;
      np.conditional.handle = h_while;
      np.conditional.type   = cudaGraphCondTypeWhile;
      np.conditional.size   = 1;
      ce = ngram_sam_detail::graph_add_node_compat(&n_while, root_g, &n_seed, 1, &np);
      if (ce != cudaSuccess) { destroy_graph(); return ce; }
      while_body = np.conditional.phGraph_out[0];
    }

    // 3. Inside while_body: Node A = k_glimmer_ngram_sam_propose (all 9 args!)
    cudaGraphNode_t n_propose = nullptr;
    {
      GlimmerNgramSamSlotState        a_st   = slot_state;
      int32_t*                        a_out  = d_draft_out;
      int32_t*                        a_len  = d_draft_len_out;
      int32_t                         a_mk   = max_k;
      int32_t*                        a_byp  = d_used_bypass_flag;
      GlimmerCondHandle_t             a_if   = h_dflash;
      GlimmerNgramSamMeta*            a_meta = d_meta_out;
      int32_t                         a_mh   = min_hit_override;
      const GlimmerNgramSamSlotState* a_sh   = d_shared_state;
      void* args[] = {&a_st, &a_out, &a_len, &a_mk, &a_byp, &a_if, &a_meta, &a_mh, &a_sh};
      cudaKernelNodeParams kp{};
      kp.func           = reinterpret_cast<void*>(k_glimmer_ngram_sam_propose);
      kp.gridDim        = dim3(1u, 1u, 1u);
      kp.blockDim       = dim3(32u, 1u, 1u);
      kp.sharedMemBytes = 0;
      kp.kernelParams   = args;
      ce = cudaGraphAddKernelNode(&n_propose, while_body, nullptr, 0, &kp);
      if (ce != cudaSuccess) { destroy_graph(); return ce; }
    }

    // 4. Inside while_body: Node B = IF(h_dflash) -> runs DFlash-2 ONLY on SAM/N-Gram miss!
    cudaGraphNode_t n_if = nullptr;
    cudaGraph_t     if_body = nullptr;
    {
      cudaGraphNodeParams np{};
      np.type               = cudaGraphNodeTypeConditional;
      np.conditional.handle = h_dflash;
      np.conditional.type   = cudaGraphCondTypeIf;
      np.conditional.size   = 1;
      ce = ngram_sam_detail::graph_add_node_compat(&n_if, while_body, &n_propose, 1, &np);
      if (ce != cudaSuccess) { destroy_graph(); return ce; }
      if_body = np.conditional.phGraph_out[0];
    }

    // 5. Capture DFlash-2 body directly into if_body
    ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) { destroy_graph(); return ce; }
    ce = cudaStreamBeginCaptureToGraph(stream, if_body, nullptr, nullptr, 0,
                                       cudaStreamCaptureModeThreadLocal);
    if (ce != cudaSuccess) { destroy_graph(); return ce; }
    dflash_body_fn(stream);
    cudaGraph_t cap_if = nullptr;
    ce = cudaStreamEndCapture(stream, &cap_if);
    if (ce != cudaSuccess) { destroy_graph(); return ce; }

    // 6. Capture post-draft (target verify + commit + ingest + while_ctrl) into while_body after n_if!
    ce = cudaStreamBeginCaptureToGraph(stream, while_body, &n_if, nullptr, 1,
                                       cudaStreamCaptureModeThreadLocal);
    if (ce != cudaSuccess) { destroy_graph(); return ce; }
    post_draft_fn(stream);
    k_glimmer_cond_while_ctrl<<<1u, 32u, 0, stream>>>(d_ctrl, d_used_bypass_flag, h_while);
    cudaGraph_t cap_post = nullptr;
    ce = cudaStreamEndCapture(stream, &cap_post);
    if (ce != cudaSuccess) { destroy_graph(); return ce; }

    // 7. Instantiate executable graph
    ce = cudaGraphInstantiate(&exec_g, root_g, 0);
    if (ce != cudaSuccess) { destroy_graph(); return ce; }
    if (release_template_graph) {
      cudaGraphDestroy(root_g);
      root_g = nullptr;
    }
    return cudaSuccess;
#else
    (void)stream; (void)slot_state; (void)d_draft_out; (void)d_draft_len_out;
    (void)max_k; (void)d_used_bypass_flag; (void)d_meta_out; (void)min_hit_override;
    (void)dflash_body_fn; (void)post_draft_fn; (void)release_template_graph; (void)d_shared_state;
    return cudaErrorNotSupported;
#endif
  }

  cudaError_t launch(int32_t max_steps, cudaStream_t stream = 0) {
    if (exec_g == nullptr || h_ctrl == nullptr) return cudaErrorInvalidValue;
    h_ctrl->cancel_mask = 0;
    h_ctrl->active_mask = 1;
    h_ctrl->max_steps   = max_steps;
    return cudaGraphLaunch(exec_g, stream);
  }
};

}  // namespace glimmer
