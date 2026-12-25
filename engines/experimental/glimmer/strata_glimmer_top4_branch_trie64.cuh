#pragma once
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_top4_branch_trie64.cuh
//
// Wave 10 Lever 2 (Track W10-L2): Zero-Training, 100% Lossless (0.000000 KL)
// Conditioned Top-4 Multi-Branch OmniTrie-64 (B=4 DFlash-2 Second-Hop Tree)
// for Meta Muse Glimmer 1.5 (30B NVFP4 + 5L DFlash-2 K=15 Assistant).
//
// Root-Cause Motivation (Cold Prose `effort=none`):
//   In single-hop OmniTrie-64, DFlash-2 predicts all 15 positions conditioned
//   ONLY on root x_0. On cold prose (effort=none), p(x_1 | x_0) is flat
//   (~0.35 / 0.25 / 0.15 / 0.10), so top-2/3/4 depth-1 branches lack genuine
//   5-layer transformer conditioning for depths 2..15. When top-1 misses
//   (~50-55% of cold-prose steps), 1-hop accepts only 1 token and discards
//   the round.
//
// Architecture (Zero Host Syncs, 0 B Register Spills, 0.000000 KL):
//   1. Hop 1 (B=1): Standard 5L DFlash-2 pass + 2D bilinear trellis gives
//      root x_0's calibrated depth-1 candidates (x_1^(0..15), p_0..p_15)
//      at temperature T_1 = 1.50f (Muse Glimmer 5.10x raw-logit fix).
//   2. Device-Side Conditional Entropy Gate (`k_glimmer_top4_hop1_gate_and_prep`,
//      1 CTA, 0 host syncs, 0 B spills):
//      - Saves Hop-1 trellis (15 KB) & top_ids (960 B) into L2-resident
//        workspace so Hop-2 can safely reuse engine scratch buffers.
//      - If p_0 >= p1_skip_thresh (default 0.78f; warm code/math/agentic):
//        sets `do_hop2 = 0` and CUDA 13.0 conditional handle `h_hop2_if = 0`
//        -> SKIPS Hop-2 with 0.000 ms overhead!
//      - If p_0 < p1_skip_thresh (cold prose / high entropy):
//        sets `do_hop2 = 1`, `h_hop2_if = 1`, and prepares 4 Hop-2 lanes:
//          * d_hop2_slot_ids[0..3]  = {slot_id, slot_id, slot_id, slot_id}
//            (all 4 lanes share verified context KV read-only; ZERO KV copy,
//             ZERO KV mutation!)
//          * d_hop2_pos0[0..3]      = {pos0, pos0, pos0, pos0}
//            (A3C-P0-3 SAFE: exact verified KV upper bound `ctx_len`!)
//          * d_hop2_rope_pos0[0..3] = {pos0+1, pos0+1, pos0+1, pos0+1}
//            (EXACT RoPE position for anchor x_1^(b) at pos0+1 & masks at
//             pos0+2..pos0+16!)
//   3. Hop 2 (B=4, inside IF(h_hop2_if)): Single batched B=4 DFlash-2 pass
//      (M_tot = 64 = 4x16 exact Blackwell NVFP4 tile!) conditioned on the 4
//      depth-1 candidates [x_1^(0..3)] (or [x_1^(1..4)] in Top-5 Hybrid mode),
//      emitting 4 full conditioned 15-step 2D bilinear trellises!
//   4. Water-Filling Optimal Tree Packer (`k_glimmer_build_top4_branch_trie64`,
//      1 CTA, 0 host syncs, 0 B spills across sm_120a/sm_121a!):
//      - Exact greedy max-expected-acceptance priority queue over node 0 +
//        conditioned branches into M_budget in [16..64] (32 GB10, 32/48 5090,
//        64 multi-GPU TP=4), guaranteeing:
//          * parent_idx[0] == -1, depth[0] == 0, mask_u64[0] == 1ULL
//          * 0 <= parent_idx[i] < i (strict topological order)
//          * depth[i] == depth[parent_idx[i]] + 1 <= 15
//          * mask_u64[i] == mask_u64[parent_idx[i]] | (1ULL << i)
//          * strictly distinct sibling tokens under every parent
//          * 100% drop-in compatibility with `k_glimmer_verify_greedy_tree64`
//            and `k_glimmer_compact_global_tree64` (strict 0.000000 KL!).
// =============================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

#include "strata_glimmer_dflash2.cuh"
#include "strata_glimmer_tree64_spec.cuh"

namespace glimmer_top4_trie64 {

// =============================================================================
// 0. Compile-Time Constants & Conditional Graph Compatibility
// =============================================================================

static constexpr int32_t kTop4Branches   = 4;
static constexpr int32_t kTree64MaxNodes = glimmer_tree64::kTree64MaxNodes;  // 64
static constexpr int32_t kTree64MaxDepth = 15;
static constexpr int32_t kDraftK         = glimmer::kGlimmerDraftK;          // 15
static constexpr int32_t kSelectorTopK   = 16;
static constexpr int32_t kTrellisStride  = 256;
static constexpr int32_t kMaxFront       = 256;

static constexpr uint8_t kSrcRoot        = glimmer_tree64::kSrcRoot;         // 0x00u
static constexpr uint8_t kSrcHop1DF2     = glimmer_tree64::kSrcZeDf2;        // 0x01u
static constexpr uint8_t kSrcHop2Branch  = 0x10u;                            // Bit 4 = conditioned Hop-2 branch

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
#define GLIMMER_TOP4_HAS_COND_GRAPH 1
using GlimmerTop4CondHandle_t = cudaGraphConditionalHandle;
#else
#define GLIMMER_TOP4_HAS_COND_GRAPH 0
using GlimmerTop4CondHandle_t = unsigned long long;
#endif

namespace detail {

static inline cudaError_t graph_add_node_compat(
    cudaGraphNode_t*       out,
    cudaGraph_t            g,
    const cudaGraphNode_t* deps,
    size_t                 ndep,
    cudaGraphNodeParams*   np) noexcept {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
  return cudaGraphAddNode(out, g, deps, nullptr, ndep, np);
#else
  return cudaGraphAddNode(out, g, deps, ndep, np);
#endif
}

__device__ __forceinline__ int32_t clamp_tok(int32_t tok, int32_t vocab_size) noexcept {
  return (tok >= 0 && tok < vocab_size) ? tok : 0;
}

__device__ __forceinline__ void atomic_add_u64(uint64_t* ptr, uint64_t val) noexcept {
  if (val != 0ULL) {
    atomicAdd(reinterpret_cast<unsigned long long*>(ptr), static_cast<unsigned long long>(val));
  }
}

}  // namespace detail

// =============================================================================
// 1. Compact POD Tree64 Metadata, Config, Telemetry & Workspace
// =============================================================================

struct GlimmerTree64Meta {
  int32_t  parent_idx[kTree64MaxNodes];  // -1 root, -2 padded, strict parent_idx[i] < i
  int32_t  depth[kTree64MaxNodes];       // 0..15 (root = 0, padded = 0)
  uint64_t mask_u64[kTree64MaxNodes];    // strictly lower-triangular 64-bit ancestor mask
  int32_t  tokens[kTree64MaxNodes];      // valid vocab token IDs in [0, vocab_size - 1]
  int32_t  active_nodes;                 // emitted node count in [1..M_budget <= 64]
  float    root_p1;                      // calibrated depth-1 top-1 probability p_0
  float    expected_accept;              // 1 + sum_{v>=1} P(v)
  int32_t  used_hop2;                    // 1 if B=4 Hop-2 executed, 0 if skipped
};

enum Top4BranchPackMode : int32_t {
  PACK_MODE_TRELLIS_WATERFILL = 0,  // Water-filling across Top-4 conditioned 2D trellises (+ optional Hop-1 d1 tail)
  PACK_MODE_4BEAM_WATERFILL   = 1,  // Pure 4-beam water-filling: score(b, d) = p_b * prod_{j=2..d} q_{b, j}
  PACK_MODE_HOP1_ONLY         = 2,  // Force 1-hop OmniTrie-64 (skips Hop-2; exact A/B ablation baseline)
};

enum Top4BranchB0Mode : int32_t {
  B0_MODE_HOP2_TOP4       = 0,  // B=4 Hop-2 runs on [x_1^(0), x_1^(1), x_1^(2), x_1^(3)] (all 4 branches Hop-2!)
  B0_MODE_HOP1_B0_HOP2_14 = 1,  // b=0 uses Hop-1 (sees x_0!), B=4 Hop-2 runs on [x_1^(1), x_1^(2), x_1^(3), x_1^(4)] (Top-5!)
  B0_MODE_HOP2_TOP4_MERGE = 2,  // B=4 Hop-2 runs on [x_1^(0..3)], plus b=0 merges deduplicated top-2 Hop-1 d2 children!
  B0_MODE_ENSEMBLE_ALL4   = 3,  // Full calibrated mixture w1*p_Hop1 + w2*p_Hop2 across ALL 4 branches [x_1^(0..3)]!
  B0_MODE_ENSEMBLE_TOP5   = 4,  // b=0 uses Hop-1, B=4 Hop-2 runs on [x_1^(1..4)] with full calibrated mixture w1*p_Hop1 + w2*p_Hop2!
};

struct Top4BranchConfig {
  int32_t m_budget          = 64;     // Verify budget M in [16..64] (32 GB10, 32/48 5090, 64 multi-GPU TP=4)
  int32_t max_depth         = 15;     // Hard cap <= 15 (matches OmniTrie-64 & Global KV compactor)
  float   p1_skip_thresh    = 0.78f;  // Conditional entropy gate: p_0 >= thresh -> SKIP Hop-2 (0 ms)!
  float   hop1_calib_temp   = 1.50f;  // Calibrated softmax temperature for Hop-1 raw trellis scores
  float   hop2_calib_temp   = 1.50f;  // Calibrated softmax temperature for Hop-2 raw trellis scores
  float   depth_decay       = 0.96f;  // Geometric horizon discount per tree depth
  int32_t pack_mode         = static_cast<int32_t>(PACK_MODE_TRELLIS_WATERFILL);
  int32_t b0_mode           = static_cast<int32_t>(B0_MODE_ENSEMBLE_TOP5);
  int32_t hop1_d1_max       = 12;     // Max depth-1 candidates considered from Hop-1 (matches Wave 9 OmniTrie-64!)
  int32_t hop2_d2_max       = 6;      // Max children per branch at depth 2 (matches Wave 9 OmniTrie-64!)
  int32_t hop2_d3_max       = 3;      // Max children per node at depth 3+ (matches Wave 9 OmniTrie-64!)
  int32_t hop1_only_d1      = 12;     // Depth-1 fanout cap when Hop-2 is skipped (1-hop fallback)
  int32_t hop1_only_d2      = 6;      // Depth-2 fanout cap when Hop-2 is skipped
  int32_t hop1_only_d3      = 3;      // Depth-3+ fanout cap when Hop-2 is skipped
  int32_t ensure_all_top4   = 0;      // 1 = gently prioritize all 4 Hop-2 roots if p_b >= 1e-4; 0 = pure mass
  float   hop1_tail_scale   = 1.00f;  // Prior multiplier for Hop-1 tail candidates (1.0 = exact unbiased mass!)
  int32_t use_dual_anchor   = 1;      // 1 = Zero-Gap Dual-Anchor [x_0, x_1^(b), MASK x 14] @ pos0; 0 = [x_1^(b), MASK x 15] @ pos0+1
  int32_t hop2_pred_k       = 8;      // Dual-anchor predicted depths 2..(1+hop2_pred_k) in [1..14] (8 -> M_pred=32 fast!)
  float   hop2_blend_w      = 0.45f;  // Ensemble mixture weight for Hop-2 in B0_MODE_ENSEMBLE_* (w1 = 1 - hop2_blend_w)
  int32_t hop2_use_raw_lm   = 0;      // 1 = overwrite Hop-2 d_h2=0 trellis with raw LM-head top_vals (ablation flag)
};

struct Top4BranchStats {
  uint64_t total_rounds;
  uint64_t hop2_fired;
  uint64_t hop2_skipped;
  float    sum_root_p1;
  uint32_t _pad0;
};

struct Top4BranchWorkspaceView {
  // Saved Hop-1 buffers (so B=4 Hop-2 can safely reuse GlimmerDFlash2Engine scratch!)
  float*           d_hop1_trellis   = nullptr;  // [15 * 256] FP32 (15,360 B)
  int32_t*         d_hop1_top_ids   = nullptr;  // [15 * 16]  int32 (960 B)
  int32_t*         d_hop1_d1_order  = nullptr;  // [16] candidate indices sorted desc by calibrated p
  float*           d_hop1_d1_probs  = nullptr;  // [16] calibrated depth-1 probs in sorted order
  int32_t*         d_hop1_d1_toks   = nullptr;  // [16] distinct depth-1 tokens in sorted order
  int32_t*         d_hop1_d1_count  = nullptr;  // [1]  number of distinct valid depth-1 tokens

  // Device-side gate & B=4 Hop-2 launch descriptors (0 host syncs!)
  int32_t*         d_do_hop2        = nullptr;  // [1] 1 = fire B=4 Hop-2, 0 = skip Hop-2
  int32_t*         d_n_branches     = nullptr;  // [1] number of active Hop-2 branches in [0..4]
  float*           d_root_p1        = nullptr;  // [1] calibrated Hop-1 top-1 probability p_0
  int32_t*         d_hop2_anchors   = nullptr;  // [4] anchor tokens for B=4 Hop-2
  float*           d_hop2_probs     = nullptr;  // [4] calibrated p_b for each Hop-2 branch
  int32_t*         d_hop2_cidx      = nullptr;  // [4] Hop-1 d=0 candidate index for each Hop-2 branch
  int32_t*         d_hop2_slot_ids  = nullptr;  // [4] {slot_id, slot_id, slot_id, slot_id}
  int32_t*         d_hop2_pos0      = nullptr;  // [4] {pos0, pos0, pos0, pos0} (A3C-P0-3 KV upper bound!)
  int32_t*         d_hop2_rope_pos0 = nullptr;  // [4] {pos0+1, pos0+1, pos0+1, pos0+1} (exact RoPE!)
  int32_t*         d_hop1_b0_cidx   = nullptr;  // [1] Hop-1 d=0 candidate index for rank-0 token x_1^(0)
  int32_t*         d_hop1_b0_tok    = nullptr;  // [1] rank-0 token x_1^(0)
  float*           d_hop1_b0_prob   = nullptr;  // [1] calibrated p_0

  // Telemetry counters & optional compact POD metadata output
  Top4BranchStats*   d_stats        = nullptr;  // [1]
  GlimmerTree64Meta* d_meta         = nullptr;  // [1]
};

struct Top4BranchWorkspace {
  Top4BranchWorkspaceView view{};
  uint8_t*                d_arena     = nullptr;
  size_t                  arena_bytes = 0;

  cudaError_t allocate(cudaStream_t stream = nullptr) {
    free_buffers();
    auto align_up = [](size_t off, size_t a) -> size_t { return (off + a - 1) & ~(a - 1); };
    size_t off = 0;
    auto reserve = [&](size_t bytes, size_t align = 16) -> size_t {
      off = align_up(off, align);
      const size_t r = off;
      off += bytes;
      return r;
    };

    const size_t o_tr     = reserve(static_cast<size_t>(kDraftK) * kTrellisStride * sizeof(float), 256);
    const size_t o_tids   = reserve(static_cast<size_t>(kDraftK) * kSelectorTopK * sizeof(int32_t), 64);
    const size_t o_d1ord  = reserve(kSelectorTopK * sizeof(int32_t), 64);
    const size_t o_d1prb  = reserve(kSelectorTopK * sizeof(float), 64);
    const size_t o_d1tok  = reserve(kSelectorTopK * sizeof(int32_t), 64);
    const size_t o_d1cnt  = reserve(sizeof(int32_t), 16);
    const size_t o_do2    = reserve(sizeof(int32_t), 16);
    const size_t o_nbr    = reserve(sizeof(int32_t), 16);
    const size_t o_rp1    = reserve(sizeof(float), 16);
    const size_t o_h2anc  = reserve(kTop4Branches * sizeof(int32_t), 16);
    const size_t o_h2prb  = reserve(kTop4Branches * sizeof(float), 16);
    const size_t o_h2cidx = reserve(kTop4Branches * sizeof(int32_t), 16);
    const size_t o_h2sid  = reserve(kTop4Branches * sizeof(int32_t), 16);
    const size_t o_h2pos  = reserve(kTop4Branches * sizeof(int32_t), 16);
    const size_t o_h2rpos = reserve(kTop4Branches * sizeof(int32_t), 16);
    const size_t o_b0cidx = reserve(sizeof(int32_t), 16);
    const size_t o_b0tok  = reserve(sizeof(int32_t), 16);
    const size_t o_b0prb  = reserve(sizeof(float), 16);
    const size_t o_stats  = reserve(sizeof(Top4BranchStats), 64);
    const size_t o_meta   = reserve(sizeof(GlimmerTree64Meta), 64);

    arena_bytes = align_up(off, 256);
    cudaError_t ce = cudaMalloc(&d_arena, arena_bytes);
    if (ce != cudaSuccess) {
      d_arena     = nullptr;
      arena_bytes = 0;
      return ce;
    }
    ce = cudaMemsetAsync(d_arena, 0, arena_bytes, stream);
    if (ce != cudaSuccess) {
      free_buffers();
      return ce;
    }

    view.d_hop1_trellis   = reinterpret_cast<float*>(d_arena + o_tr);
    view.d_hop1_top_ids   = reinterpret_cast<int32_t*>(d_arena + o_tids);
    view.d_hop1_d1_order  = reinterpret_cast<int32_t*>(d_arena + o_d1ord);
    view.d_hop1_d1_probs  = reinterpret_cast<float*>(d_arena + o_d1prb);
    view.d_hop1_d1_toks   = reinterpret_cast<int32_t*>(d_arena + o_d1tok);
    view.d_hop1_d1_count  = reinterpret_cast<int32_t*>(d_arena + o_d1cnt);
    view.d_do_hop2        = reinterpret_cast<int32_t*>(d_arena + o_do2);
    view.d_n_branches     = reinterpret_cast<int32_t*>(d_arena + o_nbr);
    view.d_root_p1        = reinterpret_cast<float*>(d_arena + o_rp1);
    view.d_hop2_anchors   = reinterpret_cast<int32_t*>(d_arena + o_h2anc);
    view.d_hop2_probs     = reinterpret_cast<float*>(d_arena + o_h2prb);
    view.d_hop2_cidx      = reinterpret_cast<int32_t*>(d_arena + o_h2cidx);
    view.d_hop2_slot_ids  = reinterpret_cast<int32_t*>(d_arena + o_h2sid);
    view.d_hop2_pos0      = reinterpret_cast<int32_t*>(d_arena + o_h2pos);
    view.d_hop2_rope_pos0 = reinterpret_cast<int32_t*>(d_arena + o_h2rpos);
    view.d_hop1_b0_cidx   = reinterpret_cast<int32_t*>(d_arena + o_b0cidx);
    view.d_hop1_b0_tok    = reinterpret_cast<int32_t*>(d_arena + o_b0tok);
    view.d_hop1_b0_prob   = reinterpret_cast<float*>(d_arena + o_b0prb);
    view.d_stats          = reinterpret_cast<Top4BranchStats*>(d_arena + o_stats);
    view.d_meta           = reinterpret_cast<GlimmerTree64Meta*>(d_arena + o_meta);
    return cudaSuccess;
  }

  cudaError_t reset_stats(cudaStream_t stream = nullptr) const {
    if (view.d_stats == nullptr) return cudaSuccess;
    return cudaMemsetAsync(view.d_stats, 0, sizeof(Top4BranchStats), stream);
  }

  void free_buffers() {
    if (d_arena != nullptr) {
      cudaFree(d_arena);
      d_arena = nullptr;
    }
    arena_bytes = 0;
    view        = Top4BranchWorkspaceView{};
  }

  ~Top4BranchWorkspace() { free_buffers(); }
  Top4BranchWorkspace() = default;
  Top4BranchWorkspace(const Top4BranchWorkspace&) = delete;
  Top4BranchWorkspace& operator=(const Top4BranchWorkspace&) = delete;
};

// =============================================================================
// 2. Kernel 1: Hop-1 Save + Calibrated Depth-1 Top-4 Selection +
//    Device-Side Conditional Entropy Gate (<<<1, 256>>>, 0 host syncs, 0B spills)
// =============================================================================

__global__ __launch_bounds__(256, 1)
void k_glimmer_top4_hop1_gate_and_prep(
    const float*             __restrict__ d_hop1_trellis_in,  // [15, 256] FP32 from dflash.d_sel_trellis
    const int32_t*           __restrict__ d_hop1_top_ids_in,  // [draft_k, top_stride] int32 from dflash.d_top_ids
    const int32_t*           __restrict__ d_pos0,             // [1] exact verified KV length (A3C-P0-3!)
    int32_t                               slot_id,            // verified KV slot shared read-only by all 4 Hop-2 lanes
    int32_t                               draft_k,            // 15
    int32_t                               top_k,              // <= 16
    int32_t                               top_stride,         // >= top_k (e.g. 64 or 16)
    int32_t                               vocab_size,
    Top4BranchConfig                      cfg,
    Top4BranchWorkspaceView               ws,
    GlimmerTop4CondHandle_t               h_hop2_if = 0) {
  const int32_t tid     = static_cast<int32_t>(threadIdx.x);  // 0..255
  const int32_t S       = min(max(draft_k, 1), kDraftK);
  const int32_t k_cands = min(max(top_k, 1), kSelectorTopK);

  __shared__ int32_t s_tok[kSelectorTopK];
  __shared__ float   s_prob[kSelectorTopK];
  __shared__ int32_t s_cidx[kSelectorTopK];
  __shared__ uint8_t s_used[kSelectorTopK];

  // 1. Cooperative coalesced save of Hop-1 trellis [S * 256] & top_ids [S * 16]
  const int32_t tr_elems = S * kTrellisStride;
  for (int32_t i = tid; i < tr_elems; i += 256) {
    ws.d_hop1_trellis[i] = __ldg(d_hop1_trellis_in + i);
  }
  const int32_t id_elems = S * kSelectorTopK;
  for (int32_t i = tid; i < id_elems; i += 256) {
    const int32_t d = i >> 4;
    const int32_t c = i & 15;
    int32_t tk = 0;
    if (c < k_cands) {
      tk = detail::clamp_tok(__ldg(d_hop1_top_ids_in + static_cast<size_t>(d) * top_stride + c), vocab_size);
    }
    ws.d_hop1_top_ids[i] = tk;
  }

  // 2. Warp 0 computes exact calibrated softmax over depth-1 (d=0) candidates
  if (tid < 32) {
    const float inv_t = (cfg.hop1_calib_temp > 1.0e-3f) ? (1.0f / cfg.hop1_calib_temp) : 1.0f;
    const bool act = (tid < k_cands);
    float z = -1.0e30f;
    int32_t tk = 0;
    if (act) {
      const float raw = __ldg(d_hop1_trellis_in + tid);
      z  = isfinite(raw) ? (raw * inv_t) : -1.0e30f;
      tk = detail::clamp_tok(__ldg(d_hop1_top_ids_in + tid), vocab_size);
    }

    float mz = z;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      mz = fmaxf(mz, __shfl_xor_sync(0xFFFFFFFFu, mz, off));
    }
    const float ez = (act && z > -1.0e20f) ? __expf(z - mz) : 0.0f;
    float sz = ez;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sz += __shfl_xor_sync(0xFFFFFFFFu, sz, off);
    }
    const float p = (act && sz > 0.0f) ? (ez / sz) : (act ? (1.0f / static_cast<float>(k_cands)) : 0.0f);

    if (tid < kSelectorTopK) {
      s_tok[tid]  = tk;
      s_prob[tid] = p;
      s_cidx[tid] = tid;
      s_used[tid] = act ? 0u : 1u;
    }
    __syncwarp();

    if (tid == 0) {
      // Deduplicate any identical tokens in d=0 top_ids, summing probability mass into first slot
      for (int32_t i = 0; i < k_cands; ++i) {
        if (s_used[i]) continue;
        const int32_t ti = s_tok[i];
        for (int32_t j = i + 1; j < k_cands; ++j) {
          if (!s_used[j] && s_tok[j] == ti) {
            s_prob[i] += s_prob[j];
            s_prob[j]  = -1.0f;
            s_used[j]  = 1u;
          }
        }
      }

      // Deterministic selection sort of distinct depth-1 candidates descending by calibrated prob
      int32_t n_dist = 0;
#pragma unroll 1
      for (int32_t r = 0; r < k_cands; ++r) {
        int32_t bi = -1;
        float   bp = -1.0f;
        for (int32_t i = 0; i < k_cands; ++i) {
          if (!s_used[i] && s_prob[i] > bp) {
            bp = s_prob[i];
            bi = i;
          }
        }
        if (bi < 0) break;
        s_used[bi] = 1u;
        ws.d_hop1_d1_order[n_dist] = s_cidx[bi];
        ws.d_hop1_d1_probs[n_dist] = bp;
        ws.d_hop1_d1_toks[n_dist]  = s_tok[bi];
        ++n_dist;
      }
      for (int32_t r = n_dist; r < kSelectorTopK; ++r) {
        ws.d_hop1_d1_order[r] = -1;
        ws.d_hop1_d1_probs[r] = 0.0f;
        ws.d_hop1_d1_toks[r]  = 0;
      }
      ws.d_hop1_d1_count[0] = n_dist;

      const float   root_p1 = (n_dist > 0) ? ws.d_hop1_d1_probs[0] : 1.0f;
      const int32_t b0_tok  = (n_dist > 0) ? ws.d_hop1_d1_toks[0]  : 0;
      const int32_t b0_cidx = (n_dist > 0) ? ws.d_hop1_d1_order[0] : 0;
      ws.d_root_p1[0]      = root_p1;
      ws.d_hop1_b0_tok[0]  = b0_tok;
      ws.d_hop1_b0_cidx[0] = b0_cidx;
      ws.d_hop1_b0_prob[0] = root_p1;

      const bool use_top5_shift =
          (cfg.b0_mode == static_cast<int32_t>(B0_MODE_HOP1_B0_HOP2_14)) ||
          (cfg.b0_mode == static_cast<int32_t>(B0_MODE_ENSEMBLE_TOP5));
      const int32_t br_start    = use_top5_shift ? 1 : 0;
      const int32_t avail_br    = (n_dist > br_start) ? (n_dist - br_start) : 0;
      const int32_t n_br        = (avail_br < kTop4Branches) ? avail_br : kTop4Branches;

      const bool want_hop2 = (cfg.pack_mode != static_cast<int32_t>(PACK_MODE_HOP1_ONLY)) &&
                             (n_dist >= 2) &&
                             (n_br >= 1) &&
                             (root_p1 < cfg.p1_skip_thresh);

      ws.d_do_hop2[0]    = want_hop2 ? 1 : 0;
      ws.d_n_branches[0] = n_br;

      const int32_t pos0 = (d_pos0 != nullptr) ? __ldg(d_pos0) : 0;
      for (int32_t b = 0; b < kTop4Branches; ++b) {
        const int32_t src_r = br_start + b;
        if (b < n_br && src_r < n_dist) {
          ws.d_hop2_anchors[b] = ws.d_hop1_d1_toks[src_r];
          ws.d_hop2_probs[b]   = ws.d_hop1_d1_probs[src_r];
          ws.d_hop2_cidx[b]    = ws.d_hop1_d1_order[src_r];
        } else {
          ws.d_hop2_anchors[b] = b0_tok;
          ws.d_hop2_probs[b]   = 0.0f;
          ws.d_hop2_cidx[b]    = -1;
        }
        ws.d_hop2_slot_ids[b]  = slot_id;   // Shared read-only context KV slot!
        ws.d_hop2_pos0[b]      = pos0;      // A3C-P0-3 SAFE: exact verified KV upper bound!
        ws.d_hop2_rope_pos0[b] = pos0 + 1;  // EXACT RoPE offset for anchor x_1^(b) at pos0+1!
      }

      if (ws.d_stats != nullptr) {
        detail::atomic_add_u64(&ws.d_stats->total_rounds, 1ULL);
        detail::atomic_add_u64(want_hop2 ? &ws.d_stats->hop2_fired : &ws.d_stats->hop2_skipped, 1ULL);
        atomicAdd(&ws.d_stats->sum_root_p1, root_p1);
      }

#if GLIMMER_TOP4_HAS_COND_GRAPH
      if (h_hop2_if != 0) {
        cudaGraphSetConditional(h_hop2_if, want_hop2 ? 1u : 0u);
      }
#else
      (void)h_hop2_if;
#endif
    }
  }
}

// =============================================================================
// 3. Kernel 2: Unified Water-Filling Optimal Tree Packer
//    (`k_glimmer_build_top4_branch_trie64` — 1 CTA, 0 host syncs, 0 B spills!)
//
//    Packs node 0 (root x_0) + conditioned Hop-2 branches (and/or Hop-1 fast
//    1-hop fallback when entropy gate skipped Hop-2) into exact
//    `GlimmerOmniTree64View` (+ optional `GlimmerTree64Meta`), with:
//      - exact greedy max-expected-acceptance priority queue
//      - guaranteed parent_idx[i] < i, depth[i] <= 15, distinct sibling tokens
//      - bit-exact 64-bit ancestor mask `mask_u64[i] = mask_u64[par] | (1ULL<<i)`
//      - 100% compatibility with `k_glimmer_verify_greedy_tree64` &
//        `k_glimmer_compact_global_tree64` (0.000000 KL!).
// =============================================================================

__global__ __launch_bounds__(256, 1)
void k_glimmer_build_top4_branch_trie64(
    const int32_t*             __restrict__ d_anchor_tok,     // [1] root x_0
    Top4BranchWorkspaceView                 ws,
    const float*               __restrict__ d_hop2_trellis,   // [4, 15, 256] FP32 (ignored when do_hop2==0)
    const int32_t*             __restrict__ d_hop2_top_ids,   // [4, draft_k, hop2_stride] int32
    int32_t                                 draft_k,          // 15
    int32_t                                 top_k,            // <= 16
    int32_t                                 hop2_top_stride,  // >= top_k (e.g. 64 or 16)
    int32_t                                 vocab_size,
    Top4BranchConfig                        cfg,
    glimmer_tree64::GlimmerOmniTree64View   out,
    GlimmerTree64Meta*         __restrict__ d_meta_out  = nullptr,
    int32_t*                   __restrict__ d_draft_out = nullptr) {
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);  // 0..255
  const int32_t wid  = tid >> 5;                           // 0..7
  const int32_t lane = tid & 31;                           // 0..31

  const int32_t S        = min(max(draft_k, 1), kDraftK);
  const int32_t k_cands  = min(max(top_k, 1), kSelectorTopK);
  const int32_t m_target = min(max(cfg.m_budget, 1), kTree64MaxNodes);
  const int32_t max_dep  = min(max(cfg.max_depth, 1), min(S, kTree64MaxDepth));

  // Total SMEM: ~11.8 KiB -> 0 B register spills on sm_120a/sm_121a!
  __shared__ int32_t  s_h1_ids[kDraftK][kSelectorTopK];                   //   960 B
  __shared__ int32_t  s_h2_ids[kTop4Branches][kDraftK - 1][kSelectorTopK];// 3,584 B (depths 2..15 -> 14 steps)

  __shared__ int32_t  s_n_tok[kTree64MaxNodes];                           //   256 B
  __shared__ int32_t  s_n_par[kTree64MaxNodes];                           //   256 B
  __shared__ int32_t  s_n_dep[kTree64MaxNodes];                           //   256 B
  __shared__ uint64_t s_n_mask[kTree64MaxNodes];                          //   512 B
  __shared__ uint8_t  s_n_src[kTree64MaxNodes];                           //    64 B
  __shared__ float    s_n_lp[kTree64MaxNodes];                            //   256 B
  __shared__ float    s_n_prob[kTree64MaxNodes];                          //   256 B
  __shared__ int8_t   s_n_br[kTree64MaxNodes];                            //    64 B (-1=Hop1, 0..3=Hop2 branch)
  __shared__ int8_t   s_n_cidx[kTree64MaxNodes];                          //    64 B (-2=Hop2 d1 root, -1=leaf, 0..15)

  __shared__ float    s_f_prio[kMaxFront];                                // 1,024 B
  __shared__ float    s_f_lp[kMaxFront];                                  // 1,024 B
  __shared__ int32_t  s_f_tok[kMaxFront];                                 // 1,024 B
  __shared__ uint8_t  s_f_par[kMaxFront];                                 //   256 B
  __shared__ uint8_t  s_f_dep[kMaxFront];                                 //   256 B
  __shared__ int8_t   s_f_br[kMaxFront];                                  //   256 B
  __shared__ int8_t   s_f_cidx[kMaxFront];                                //   256 B
  __shared__ uint8_t  s_f_src[kMaxFront];                                 //   256 B

  __shared__ int32_t  s_ctok[kSelectorTopK];                              //    64 B
  __shared__ float    s_cprob[kSelectorTopK];                             //    64 B
  __shared__ uint8_t  s_cused[kSelectorTopK];                             //    16 B
  __shared__ int32_t  s_ens_tok[32];                                      //   128 B (calibrated 1Hop+Hop2 mixture)
  __shared__ float    s_ens_p[32];                                        //   128 B
  __shared__ int8_t   s_ens_br[32];                                       //    32 B
  __shared__ int8_t   s_ens_ci[32];                                       //    32 B
  __shared__ uint8_t  s_ens_src[32];                                      //    32 B
  __shared__ int32_t  s_out_meta[4];                                      //    16 B ([0]=n_nodes,[1]=do_hop2,[2]=n_br)
  __shared__ float    s_out_f[2];                                         //     8 B ([0]=root_p1,[1]=exp_acc)

  const bool do_hop2 = (__ldg(ws.d_do_hop2) != 0) &&
                       (d_hop2_trellis != nullptr) &&
                       (d_hop2_top_ids != nullptr);

  // Step 0: Cooperative load of Hop-1 & Hop-2 candidate token IDs + frontier reset
  s_f_prio[tid] = -1.0e30f;

  const int32_t h1_cnt = S * kSelectorTopK;
  for (int32_t i = tid; i < h1_cnt; i += 256) {
    s_h1_ids[i >> 4][i & 15] = detail::clamp_tok(__ldg(ws.d_hop1_top_ids + i), vocab_size);
  }

  if (do_hop2) {
    const int32_t h2_dk    = (cfg.use_dual_anchor != 0)
        ? min(max(cfg.hop2_pred_k, 1), kDraftK - 1)
        : draft_k;
    const int32_t h2_steps = min(max_dep - 1, min(h2_dk, kDraftK - 1));
    const int32_t h2_tot   = kTop4Branches * h2_steps * kSelectorTopK;
    for (int32_t idx = tid; idx < h2_tot; idx += 256) {
      const int32_t c    = idx & 15;
      const int32_t bd   = idx >> 4;
      const int32_t d_h2 = bd % h2_steps;
      const int32_t b    = bd / h2_steps;
      int32_t tk = 0;
      if (c < k_cands) {
        const size_t off = static_cast<size_t>(b * h2_dk + d_h2) * hop2_top_stride + c;
        tk = detail::clamp_tok(__ldg(d_hop2_top_ids + off), vocab_size);
      }
      s_h2_ids[b][d_h2][c] = tk;
    }
  }
  __syncthreads();

  // Step 1: Single-Warp Exact Greedy Max-Expected-Acceptance Water-Filling Packer
  if (wid == 0) {
    const float inv_t1    = (cfg.hop1_calib_temp > 1.0e-3f) ? (1.0f / cfg.hop1_calib_temp) : 1.0f;
    const float inv_t2    = (cfg.hop2_calib_temp > 1.0e-3f) ? (1.0f / cfg.hop2_calib_temp) : 1.0f;
    const float log_dec   = (cfg.depth_decay > 0.0f && cfg.depth_decay < 1.0f) ? __logf(cfg.depth_decay) : 0.0f;
    const float log_tail  = (cfg.hop1_tail_scale > 1.0e-4f) ? __logf(cfg.hop1_tail_scale) : 0.0f;
    const float root_p1   = __ldg(ws.d_root_p1);
    const int32_t n_dist  = min(max(__ldg(ws.d_hop1_d1_count), 0), k_cands);
    const int32_t n_br    = min(max(__ldg(ws.d_n_branches), 0), kTop4Branches);
    const int32_t anc_tok = detail::clamp_tok(__ldg(d_anchor_tok), vocab_size);

    int32_t n_nodes = 1;
    int32_t f_cnt   = 0;

    auto push_frontier_lane0 = [&](int32_t par, int32_t dep, int32_t tok,
                                   int8_t br, int8_t cidx, uint8_t src,
                                   float lp, float prio, bool dedup_parent) {
      if (tok < 0 || tok >= vocab_size || !isfinite(prio) || prio <= -1.0e20f) return;
      if (dedup_parent) {
        for (int32_t i = 0; i < f_cnt; ++i) {
          if (s_f_prio[i] > -1.0e20f && static_cast<int32_t>(s_f_par[i]) == par && s_f_tok[i] == tok) {
            const float p_old = __expf(fmaxf(s_f_lp[i], -30.0f));
            const float p_new = __expf(fmaxf(lp, -30.0f));
            const float p_or  = fminf(0.9999f, 1.0f - (1.0f - p_old) * (1.0f - p_new));
            s_f_lp[i]   = __logf(fmaxf(p_or, 1.0e-12f));
            s_f_prio[i] = fmaxf(s_f_prio[i], prio);
            s_f_src[i] |= src;
            return;
          }
        }
      }
      int32_t dst = -1;
      if (f_cnt < kMaxFront) {
        dst = f_cnt++;
      } else {
        float worst_p = prio;
        for (int32_t i = 0; i < kMaxFront; ++i) {
          if (s_f_prio[i] <= -1.0e20f) {
            dst = i;
            break;
          }
          if (s_f_prio[i] < worst_p) {
            worst_p = s_f_prio[i];
            dst     = i;
          }
        }
      }
      if (dst >= 0) {
        s_f_prio[dst] = prio;
        s_f_lp[dst]   = lp;
        s_f_tok[dst]  = tok;
        s_f_par[dst]  = static_cast<uint8_t>(par);
        s_f_dep[dst]  = static_cast<uint8_t>(dep);
        s_f_br[dst]   = br;
        s_f_cidx[dst] = cidx;
        s_f_src[dst]  = src;
      }
    };

    // Initialize node 0 (root x_0) and seed depth-1 frontier entries
    if (lane == 0) {
      s_n_tok[0]  = anc_tok;
      s_n_par[0]  = -1;
      s_n_dep[0]  = 0;
      s_n_mask[0] = 1ULL;
      s_n_src[0]  = kSrcRoot;
      s_n_lp[0]   = 0.0f;
      s_n_prob[0] = 1.0f;
      s_n_br[0]   = -1;
      s_n_cidx[0] = 0;

      if (m_target > 1 && n_dist > 0) {
        if (!do_hop2) {
          // Entropy gate skipped Hop-2 -> fast single-hop OmniTrie-64 depth-1 seeding
          const int32_t d1_lim = min(n_dist, max(1, min(cfg.hop1_only_d1, kSelectorTopK)));
          for (int32_t r = 0; r < d1_lim; ++r) {
            const float   pr   = __ldg(ws.d_hop1_d1_probs + r);
            const int32_t tk   = __ldg(ws.d_hop1_d1_toks + r);
            const int32_t cidx = __ldg(ws.d_hop1_d1_order + r);
            const float   lp   = __logf(fmaxf(pr, 1.0e-12f));
            push_frontier_lane0(0, 1, tk, -1, static_cast<int8_t>(cidx),
                                kSrcHop1DF2, lp, lp + log_dec, false);
          }
        } else {
          // Hop-2 executed! Seed top-4 conditioned branches + optional Hop-1 depth-1 tail
          const bool top5_shift =
              (cfg.b0_mode == static_cast<int32_t>(B0_MODE_HOP1_B0_HOP2_14)) ||
              (cfg.b0_mode == static_cast<int32_t>(B0_MODE_ENSEMBLE_TOP5));
          const bool pure_4beam = (cfg.pack_mode == static_cast<int32_t>(PACK_MODE_4BEAM_WATERFILL));

          if (top5_shift) {
            // Rank 0 uses Hop-1 trellis (conditioned directly on x_0)
            const float   p0   = __ldg(ws.d_hop1_b0_prob);
            const int32_t t0   = __ldg(ws.d_hop1_b0_tok);
            const int32_t ci0  = __ldg(ws.d_hop1_b0_cidx);
            const float   lp0  = __logf(fmaxf(p0, 1.0e-12f));
            const float   pri0 = lp0 + log_dec + ((cfg.ensure_all_top4 != 0 && p0 >= 1.0e-4f) ? 40.0f : 0.0f);
            push_frontier_lane0(0, 1, t0, -1, static_cast<int8_t>(ci0),
                                kSrcHop1DF2, lp0, pri0, false);
          }

          for (int32_t b = 0; b < n_br; ++b) {
            const float   pb  = __ldg(ws.d_hop2_probs + b);
            const int32_t tb  = __ldg(ws.d_hop2_anchors + b);
            if (pb <= 0.0f) continue;
            const float   lp  = __logf(fmaxf(pb, 1.0e-12f));
            const float   pri = lp + log_dec + ((cfg.ensure_all_top4 != 0 && pb >= 1.0e-4f) ? 40.0f : 0.0f);
            // cidx = -2 signals: depth-1 Hop-2 branch root -> expand from Hop-2 d_h2=0 row!
            push_frontier_lane0(0, 1, tb, static_cast<int8_t>(b), -2,
                                static_cast<uint8_t>(kSrcHop1DF2 | kSrcHop2Branch),
                                lp, pri, false);
          }

          const int32_t tail_start = top5_shift ? (1 + n_br) : n_br;
          const int32_t tail_lim   = pure_4beam
              ? min(n_dist, tail_start + 4)  // allows filling 61..63 when M=64
              : min(n_dist, max(tail_start, min(cfg.hop1_d1_max, kSelectorTopK)));
          for (int32_t r = tail_start; r < tail_lim; ++r) {
            const float   pr   = __ldg(ws.d_hop1_d1_probs + r);
            const int32_t tk   = __ldg(ws.d_hop1_d1_toks + r);
            const int32_t cidx = __ldg(ws.d_hop1_d1_order + r);
            if (pr <= 0.0f) continue;
            const float   lp   = __logf(fmaxf(pr, 1.0e-12f)) + log_tail;
            // In pure 4-beam mode, tail candidates are leaves (cidx = -1) with lower priority
            const int8_t  eff_cidx = pure_4beam ? static_cast<int8_t>(-1) : static_cast<int8_t>(cidx);
            const float   eff_pri  = pure_4beam ? (lp - 20.0f) : (lp + log_dec);
            push_frontier_lane0(0, 1, tk, -1, eff_cidx, kSrcHop1DF2, lp, eff_pri, false);
          }
        }
      }
    }
    __syncwarp();

    // Main greedy max-expected-acceptance water-filling loop
#pragma unroll 1
    for (int32_t iter = 0; iter < kTree64MaxNodes - 1; ++iter) {
      if (n_nodes >= m_target) break;

      // 1a. Warp-parallel argmax over active frontier [0..f_cnt-1]
      const int32_t cur_fcnt = __shfl_sync(0xFFFFFFFFu, f_cnt, 0);
      float   best_p = -1.0e30f;
      int32_t best_i = -1;
      for (int32_t i = lane; i < cur_fcnt; i += 32) {
        const float p = s_f_prio[i];
        if (p > best_p || (p == best_p && p > -1.0e20f && (best_i < 0 || i < best_i))) {
          best_p = p;
          best_i = i;
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float   op = __shfl_xor_sync(0xFFFFFFFFu, best_p, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (op > best_p || (op == best_p && oi >= 0 && (best_i < 0 || oi < best_i))) {
          best_p = op;
          best_i = oi;
        }
      }

      if (best_i < 0 || best_p <= -1.0e20f) break;

      // 1b. Commit winning node as nid = n_nodes (strict topological order: par < nid!)
      const int32_t cur_nid = n_nodes;
      if (lane == 0) {
        s_f_prio[best_i]   = -1.0e30f;
        const int32_t par  = static_cast<int32_t>(s_f_par[best_i]);
        const int32_t dep  = static_cast<int32_t>(s_f_dep[best_i]);
        const float   lp   = s_f_lp[best_i];
        s_n_tok[cur_nid]   = s_f_tok[best_i];
        s_n_par[cur_nid]   = par;
        s_n_dep[cur_nid]   = dep;
        s_n_mask[cur_nid]  = s_n_mask[par] | (1ULL << cur_nid);
        s_n_src[cur_nid]   = s_f_src[best_i];
        s_n_lp[cur_nid]    = lp;
        s_n_prob[cur_nid]  = __expf(fmaxf(lp, -30.0f));
        s_n_br[cur_nid]    = s_f_br[best_i];
        s_n_cidx[cur_nid]  = s_f_cidx[best_i];
      }
      ++n_nodes;
      __syncwarp();

      if (n_nodes >= m_target) break;

      // 1c. Expand freshly-committed node's children into frontier in 1 parallel warp pass
      const int32_t cur_dep  = s_n_dep[cur_nid];
      const int32_t cur_br   = static_cast<int32_t>(s_n_br[cur_nid]);
      const int32_t cur_cidx = static_cast<int32_t>(s_n_cidx[cur_nid]);
      const float   cur_lp   = s_n_lp[cur_nid];

      if (cur_dep >= max_dep || cur_cidx == -1) continue;

      const bool is_h2_node = (do_hop2 && cur_br >= 0 && cur_br < kTop4Branches);
      const int32_t next_dep = cur_dep + 1;

      const float* row_ptr = nullptr;
      float        eff_inv_t = inv_t1;
      int32_t      max_kids  = 1;
      uint8_t      child_src = kSrcHop1DF2;
      int8_t       child_br  = -1;
      bool         can_exp   = false;
      int32_t      h2_d_idx  = 0;

      if (is_h2_node) {
        h2_d_idx = cur_dep - 1;  // cur_dep=1 -> d_h2=0 (depth 2); cur_dep=14 -> d_h2=13 (depth 15)
        const int32_t h2_lim = (cfg.use_dual_anchor != 0)
            ? min(max(cfg.hop2_pred_k, 1), kDraftK - 1)
            : min(S, kDraftK - 1);
        if (h2_d_idx >= 0 && h2_d_idx < h2_lim) {
          const size_t br_base = static_cast<size_t>(cur_br * kDraftK + h2_d_idx) * kTrellisStride;
          row_ptr   = d_hop2_trellis + br_base + ((h2_d_idx == 0 || cur_cidx < 0) ? 0 : (cur_cidx * 16));
          eff_inv_t = inv_t2;
          child_src = kSrcHop2Branch;
          child_br  = static_cast<int8_t>(cur_br);
          if (cfg.pack_mode == static_cast<int32_t>(PACK_MODE_4BEAM_WATERFILL)) {
            max_kids = 1;
          } else {
            max_kids = (cur_dep == 1) ? cfg.hop2_d2_max : cfg.hop2_d3_max;
          }
          can_exp = true;
        }
      } else if (cur_cidx >= 0 && cur_dep < S) {
        row_ptr   = ws.d_hop1_trellis + static_cast<size_t>(cur_dep) * kTrellisStride + cur_cidx * 16;
        eff_inv_t = inv_t1;
        child_src = kSrcHop1DF2;
        child_br  = -1;
        if (!do_hop2) {
          max_kids = (cur_dep == 1) ? cfg.hop1_only_d2 : cfg.hop1_only_d3;
        } else if (cfg.pack_mode == static_cast<int32_t>(PACK_MODE_4BEAM_WATERFILL)) {
          max_kids = 1;
        } else {
          max_kids = (cur_dep == 1) ? cfg.hop2_d2_max : cfg.hop2_d3_max;
        }
        can_exp = true;
      }

      if (!can_exp) continue;
      max_kids = min(max(max_kids, 1), k_cands);

      const bool do_d2_ensemble =
          is_h2_node && (cur_dep == 1) &&
          (cfg.pack_mode == static_cast<int32_t>(PACK_MODE_TRELLIS_WATERFILL)) &&
          ((cfg.b0_mode == static_cast<int32_t>(B0_MODE_ENSEMBLE_ALL4)) ||
           (cfg.b0_mode == static_cast<int32_t>(B0_MODE_ENSEMBLE_TOP5))) &&
          (1 < S);

      // Warp-parallel calibrated softmax over k_cands <= 16 candidate children
      const bool act = (lane < k_cands);
      float z = -1.0e30f;
      int32_t c_tok = 0;
      if (act) {
        const float raw = __ldg(row_ptr + lane);
        z     = isfinite(raw) ? (raw * eff_inv_t) : -1.0e30f;
        c_tok = is_h2_node ? s_h2_ids[cur_br][h2_d_idx][lane] : s_h1_ids[cur_dep][lane];
      }
      float mz = z;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        mz = fmaxf(mz, __shfl_xor_sync(0xFFFFFFFFu, mz, off));
      }
      const float ez = (act && z > -1.0e20f) ? __expf(z - mz) : 0.0f;
      float sz = ez;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        sz += __shfl_xor_sync(0xFFFFFFFFu, sz, off);
      }
      const float cp = (act && sz > 0.0f) ? (ez / sz) : 0.0f;

      if (do_d2_ensemble) {
        // Exact calibrated mixture w1 * p_Hop1(v | x_0, x_1^(b)) + w2 * p_Hop2(v | x_0, x_1^(b))
        // over Supp(Hop-1) U Supp(Hop-2) (<= 32 distinct tokens -> 1-warp 5-step shuffle selection!)
        const int32_t h1_ci = __ldg(ws.d_hop2_cidx + cur_br);
        const float   w2    = fminf(fmaxf(cfg.hop2_blend_w, 0.0f), 1.0f);
        const float   w1    = 1.0f - w2;

        float p1 = 0.0f;
        int32_t t1 = 0;
        if (h1_ci >= 0 && h1_ci < k_cands) {
          const float* h1_row = ws.d_hop1_trellis + static_cast<size_t>(1) * kTrellisStride + h1_ci * 16;
          float z1 = -1.0e30f;
          if (act) {
            const float raw1 = __ldg(h1_row + lane);
            z1 = isfinite(raw1) ? (raw1 * inv_t1) : -1.0e30f;
            t1 = s_h1_ids[1][lane];
          }
          float m1 = z1;
#pragma unroll
          for (int off = 8; off > 0; off >>= 1) m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, off));
          const float e1 = (act && z1 > -1.0e20f) ? __expf(z1 - m1) : 0.0f;
          float s1 = e1;
#pragma unroll
          for (int off = 8; off > 0; off >>= 1) s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, off);
          p1 = (act && s1 > 0.0f) ? (e1 / s1) : 0.0f;
        }

        if (lane < kSelectorTopK) {
          s_ctok[lane]  = c_tok;  // Hop-2 token
          s_cprob[lane] = cp;     // Hop-2 prob
          s_ens_tok[lane] = t1;   // Hop-1 token
          s_ens_p[lane]   = p1;   // Hop-1 prob
        }
        __syncwarp();

        int32_t n_ens = 0;
        if (lane == 0) {
          const bool is_rank0_br =
              (cfg.b0_mode == static_cast<int32_t>(B0_MODE_ENSEMBLE_ALL4)) && (cur_br == 0);
          // 1. Insert Hop-1 candidates (deduplicated) with weight w1
          for (int32_t i = 0; i < k_cands; ++i) {
            const float pi = s_ens_p[i];
            if (pi <= 0.0f) continue;
            const int32_t ti = s_ens_tok[i];
            int32_t dup = -1;
            for (int32_t j = 0; j < n_ens; ++j) {
              if (s_ens_tok[j] == ti) { dup = j; break; }
            }
            if (dup >= 0) {
              s_ens_p[dup] += w1 * pi;
            } else {
              s_ens_tok[n_ens] = ti;
              s_ens_p[n_ens]   = w1 * pi;
              s_ens_br[n_ens]  = -1;
              s_ens_ci[n_ens]  = static_cast<int8_t>(i);
              s_ens_src[n_ens] = kSrcHop1DF2;
              ++n_ens;
            }
          }
          // 2. Merge Hop-2 conditioned candidates with weight w2
          for (int32_t i = 0; i < k_cands; ++i) {
            const float pi = s_cprob[i];
            if (pi <= 0.0f) continue;
            const int32_t ti = s_ctok[i];
            int32_t dup = -1;
            for (int32_t j = 0; j < n_ens; ++j) {
              if (s_ens_tok[j] == ti) { dup = j; break; }
            }
            if (dup >= 0) {
              const float old_h1_p = (w1 > 1.0e-5f) ? (s_ens_p[dup] / w1) : 0.0f;
              s_ens_p[dup]   += w2 * pi;
              s_ens_src[dup] |= kSrcHop2Branch;
              // On alt branches where Hop-2 assigns higher prob than Hop-1, follow Hop-2 continuation!
              if (!is_rank0_br && pi > old_h1_p) {
                s_ens_br[dup] = static_cast<int8_t>(cur_br);
                s_ens_ci[dup] = static_cast<int8_t>(i);
              }
            } else if (n_ens < 32) {
              s_ens_tok[n_ens] = ti;
              s_ens_p[n_ens]   = w2 * pi;
              s_ens_br[n_ens]  = static_cast<int8_t>(cur_br);
              s_ens_ci[n_ens]  = static_cast<int8_t>(i);
              s_ens_src[n_ens] = kSrcHop2Branch;
              ++n_ens;
            }
          }
        }
        n_ens = __shfl_sync(0xFFFFFFFFu, n_ens, 0);

        float my_p = (lane < n_ens) ? s_ens_p[lane] : -1.0f;
#pragma unroll 1
        for (int32_t k = 0; k < max_kids; ++k) {
          float   bp = my_p;
          int32_t bi = (my_p > 0.0f) ? lane : -1;
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            const float   op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (op > bp || (op == bp && oi >= 0 && (bi < 0 || oi < bi))) {
              bp = op;
              bi = oi;
            }
          }
          bp = __shfl_sync(0xFFFFFFFFu, bp, 0);
          bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
          if (bi < 0 || bp <= 1.0e-9f) break;
          if (lane == bi) my_p = -1.0f;
          if (lane == 0) {
            const float lp  = cur_lp + __logf(fmaxf(bp, 1.0e-12f));
            const float pri = lp + log_dec * static_cast<float>(next_dep);
            push_frontier_lane0(cur_nid, next_dep, s_ens_tok[bi],
                                s_ens_br[bi], s_ens_ci[bi], s_ens_src[bi],
                                lp, pri, false);
          }
        }
        __syncwarp();
        continue;
      }

      if (lane < kSelectorTopK) {
        s_ctok[lane]  = c_tok;
        s_cprob[lane] = cp;
        s_cused[lane] = (act && cp > 0.0f) ? 0u : 1u;
      }
      __syncwarp();

      // Warp-parallel duplicate check across lanes 0..k_cands-1 (skips scalar dedup 99.99% of steps!)
      bool my_dup = false;
      if (act && cp > 0.0f) {
        for (int32_t j = 0; j < lane; ++j) {
          if (s_cused[j] == 0u && s_ctok[j] == c_tok) {
            my_dup = true;
            break;
          }
        }
      }
      const uint32_t dup_mask = __ballot_sync(0xFFFFFFFFu, my_dup);
      if (dup_mask != 0u) {
        if (lane == 0) {
          for (int32_t i = 0; i < k_cands; ++i) {
            if (s_cused[i]) continue;
            const int32_t ti = s_ctok[i];
            for (int32_t j = i + 1; j < k_cands; ++j) {
              if (!s_cused[j] && s_ctok[j] == ti) {
                s_cprob[i] += s_cprob[j];
                s_cprob[j]  = -1.0f;
                s_cused[j]  = 1u;
              }
            }
          }
        }
        __syncwarp();
      }

      // Warp-parallel top-`max_kids` selection via 4-step shuffle argmax (zero scalar scan!)
      float my_p = (act && s_cused[lane] == 0u) ? s_cprob[lane] : -1.0f;
#pragma unroll 1
      for (int32_t k = 0; k < max_kids; ++k) {
        float   bp = my_p;
        int32_t bi = (my_p > 0.0f) ? lane : -1;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          const float   op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
          const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
          if (op > bp || (op == bp && oi >= 0 && (bi < 0 || oi < bi))) {
            bp = op;
            bi = oi;
          }
        }
        bp = __shfl_sync(0xFFFFFFFFu, bp, 0);
        bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
        if (bi < 0 || bp <= 1.0e-9f) break;
        if (lane == bi) my_p = -1.0f;
        if (lane == 0) {
          const float lp  = cur_lp + __logf(fmaxf(bp, 1.0e-12f));
          const float pri = lp + log_dec * static_cast<float>(next_dep);
          push_frontier_lane0(cur_nid, next_dep, s_ctok[bi],
                              child_br, static_cast<int8_t>(bi), child_src,
                              lp, pri, false);
        }
      }
      __syncwarp();

      // Optional B0_MODE_HOP2_TOP4_MERGE: on depth-1 branch 0, also fuse top-2
      // Hop-1 d=1 candidates (which directly saw root x_0!) with sibling dedup!
      if (is_h2_node && cur_br == 0 && cur_dep == 1 &&
          cfg.b0_mode == static_cast<int32_t>(B0_MODE_HOP2_TOP4_MERGE) &&
          cfg.pack_mode == static_cast<int32_t>(PACK_MODE_TRELLIS_WATERFILL) &&
          1 < S) {
        const int32_t h1_b0_ci = __ldg(ws.d_hop1_b0_cidx);
        if (h1_b0_ci >= 0 && h1_b0_ci < k_cands) {
          const float* h1_row = ws.d_hop1_trellis + static_cast<size_t>(1) * kTrellisStride + h1_b0_ci * 16;
          float z1 = -1.0e30f;
          int32_t t1 = 0;
          if (act) {
            const float raw1 = __ldg(h1_row + lane);
            z1 = isfinite(raw1) ? (raw1 * inv_t1) : -1.0e30f;
            t1 = s_h1_ids[1][lane];
          }
          float m1 = z1;
#pragma unroll
          for (int off = 8; off > 0; off >>= 1) {
            m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, off));
          }
          const float e1 = (act && z1 > -1.0e20f) ? __expf(z1 - m1) : 0.0f;
          float s1 = e1;
#pragma unroll
          for (int off = 8; off > 0; off >>= 1) {
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, off);
          }
          const float p1 = (act && s1 > 0.0f) ? (e1 / s1) : 0.0f;
          if (lane < kSelectorTopK) {
            s_ctok[lane]  = t1;
            s_cprob[lane] = p1;
            s_cused[lane] = (act && p1 > 0.0f) ? 0u : 1u;
          }
          __syncwarp();
          if (lane == 0) {
            for (int32_t k = 0; k < 2; ++k) {
              int32_t bi = -1;
              float   bp = 0.0f;
              for (int32_t i = 0; i < k_cands; ++i) {
                if (!s_cused[i] && s_cprob[i] > bp) {
                  bp = s_cprob[i];
                  bi = i;
                }
              }
              if (bi < 0 || bp <= 1.0e-5f) break;
              s_cused[bi] = 1u;
              const float lp  = cur_lp + __logf(fmaxf(bp * cfg.hop1_tail_scale, 1.0e-12f));
              const float pri = lp + log_dec * static_cast<float>(next_dep);
              push_frontier_lane0(cur_nid, next_dep, s_ctok[bi],
                                  -1, static_cast<int8_t>(bi), kSrcHop1DF2,
                                  lp, pri, /*dedup_parent=*/true);
            }
          }
          __syncwarp();
        }
      }
    }

    if (lane == 0) {
      float exp_acc = 0.0f;
      for (int32_t i = 0; i < n_nodes; ++i) exp_acc += s_n_prob[i];
      s_out_meta[0] = n_nodes;
      s_out_meta[1] = do_hop2 ? 1 : 0;
      s_out_meta[2] = n_br;
      s_out_f[0]    = root_p1;
      s_out_f[1]    = exp_acc;
    }
  }
  __syncthreads();

  // Step 2: Parallel write-out to GlimmerOmniTree64View & optional GlimmerTree64Meta
  const int32_t n_nodes = s_out_meta[0];
  const int32_t used_h2 = s_out_meta[1];
  const float   root_p1 = s_out_f[0];
  const float   exp_acc = s_out_f[1];

  if (tid < kTree64MaxNodes) {
    int32_t  tk  = 0;
    int32_t  par = -2;
    int32_t  dep = 0;
    uint64_t msk = 1ULL | (1ULL << tid);
    uint8_t  src = 0u;
    if (tid < n_nodes) {
      tk  = s_n_tok[tid];
      par = s_n_par[tid];
      dep = s_n_dep[tid];
      msk = s_n_mask[tid];
      src = s_n_src[tid];
    }
    out.d_tree_tokens[tid] = tk;
    out.d_tree_parent[tid] = par;
    out.d_tree_depth[tid]  = dep;
    out.d_tree_mask[tid]   = msk;
    if (out.d_tree_source != nullptr) out.d_tree_source[tid] = src;

    if (d_meta_out != nullptr) {
      d_meta_out->tokens[tid]     = tk;
      d_meta_out->parent_idx[tid] = par;
      d_meta_out->depth[tid]      = dep;
      d_meta_out->mask_u64[tid]   = msk;
    }
  }

  if (tid == 0) {
    if (out.d_active_nodes      != nullptr) out.d_active_nodes[0]      = n_nodes;
    if (out.d_expected_accept   != nullptr) out.d_expected_accept[0]   = exp_acc;
    if (out.d_root_p1           != nullptr) out.d_root_p1[0]           = root_p1;
    if (out.d_resolved_topology != nullptr) {
      out.d_resolved_topology[0] = used_h2
          ? static_cast<int32_t>(glimmer_tree64::TOPOLOGY_WIDE_SHALLOW_COLDPROSE)
          : ((root_p1 < 0.70f)
                 ? static_cast<int32_t>(glimmer_tree64::TOPOLOGY_WIDE_SHALLOW_COLDPROSE)
                 : ((root_p1 < 0.85f)
                        ? static_cast<int32_t>(glimmer_tree64::TOPOLOGY_BALANCED_HYBRID)
                        : static_cast<int32_t>(glimmer_tree64::TOPOLOGY_DEEP_SPINE_CODE_MATH)));
    }
    if (d_meta_out != nullptr) {
      d_meta_out->active_nodes    = n_nodes;
      d_meta_out->root_p1         = root_p1;
      d_meta_out->expected_accept = exp_acc;
      d_meta_out->used_hop2       = used_h2;
    }
    if (d_draft_out != nullptr) {
      // Populate primary spine [0..S-1] from highest-prob depth-1..S chain in tree
      int32_t cur = 0;
      for (int32_t d = 0; d < S; ++d) {
        int32_t best_c = -1;
        float   best_v = -1.0f;
        for (int32_t i = cur + 1; i < n_nodes; ++i) {
          if (s_n_par[i] == cur && s_n_prob[i] > best_v) {
            best_v = s_n_prob[i];
            best_c = i;
          }
        }
        if (best_c >= 0) {
          d_draft_out[d] = s_n_tok[best_c];
          cur            = best_c;
        } else {
          d_draft_out[d] = s_h1_ids[d][0];
        }
      }
    }
  }
}

// =============================================================================
// 4. Clean Integration API for `strata_glimmer_spec_devloop.cuh`
//    (Zero Host Syncs, Supports Both Direct Stream & CUDA 13.0 Conditional IF!)
// =============================================================================

struct Top4BranchDraftParams {
  int32_t                       slot_id       = 0;
  int32_t                       draft_k       = kDraftK;
  int32_t                       attn_splits   = 0;
  int32_t                       is_neutr      = 0;
  int32_t                       pos0_hint     = -1;
  const int32_t*                d_anchor_tok  = nullptr;  // [1] root x_0
  const int32_t*                d_pos0        = nullptr;  // [1] exact verified KV length (A3C-P0-3!)
  Top4BranchConfig              cfg{};
  glimmer_tree64::GlimmerOmniTree64View tree_out{};
  GlimmerTree64Meta*            d_meta_out    = nullptr;  // optional compact POD mirror
  int32_t*                      d_draft_out   = nullptr;  // optional [15] primary spine
};

__global__ __launch_bounds__(32, 1)
void k_glimmer_top4_init_slot_id(int32_t* __restrict__ d_slot_ids, int32_t slot_id) {
  if (threadIdx.x < kTop4Branches) {
    d_slot_ids[threadIdx.x] = slot_id;
  }
}

// Dual-Anchor Zero-Gap Hop-2 Block Input Setup (`<<<1, 256>>>`, 0 B spills):
// Places [x_0, x_1^(b), MASK x 14] at EXACT RoPE positions [pos0, pos0+1, pos0+2..pos0+15]
// for every lane b=0..B_slots-1, eliminating the missing-x_0 context hole while keeping
// d_pos0 = {pos0, pos0, pos0, pos0} as the exact A3C-P0-3 verified KV upper bound!
__global__ __launch_bounds__(256, 1)
void k_glimmer_top4_setup_dual_anchor_inputs(
    const int32_t* __restrict__ d_root_anchor,    // [1] x_0 at pos0
    const int32_t* __restrict__ d_branch_anchors, // [B_slots] x_1^(b) at pos0+1
    const int32_t* __restrict__ d_pos0,           // [B_slots] exact verified KV upper bound
    int32_t                     B_slots,
    int32_t                     B_df,             // 16
    int32_t                     mask_token_id,
    int32_t*       __restrict__ d_df_toks,        // [B_slots * B_df]
    int32_t*       __restrict__ d_df_pos) {       // [B_slots * B_df]
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + static_cast<int32_t>(threadIdx.x);
  if (idx >= B_slots * B_df) return;
  const int32_t b = idx / B_df;
  const int32_t t = idx % B_df;
  const int32_t p0 = d_pos0[b];
  if (t == 0) {
    d_df_toks[idx] = d_root_anchor[0];
  } else if (t == 1) {
    d_df_toks[idx] = d_branch_anchors[b];
  } else {
    d_df_toks[idx] = mask_token_id;
  }
  d_df_pos[idx] = p0 + t;
}

// Fused Layer-4 Finish + RMSNorm + Quant extracting ONLY Dual-Anchor predicted rows
// t = 2 .. (1 + h2_pred_k) directly into contiguous [b * h2_pred_k + (t - 2)] (0 B spills!).
__global__ __launch_bounds__(256, 1)
void k_glimmer_top4_dual_anchor_finish_last_layer(
    const float*             __restrict__ sub_out,     // [M_tot, H]
    const float*             __restrict__ dyn,         // [M_tot, 1664]
    const float*             __restrict__ base,        // [2, 2, H]
    float*                   __restrict__ resid_io,    // [M_tot, H]
    const float*             __restrict__ w_norm,      // [H]
    float*                   __restrict__ dst_f32,     // [B_slots * h2_pred_k, H]
    glimmer::GlimmerNVFP4Act              dst_nv,
    __half*                  __restrict__ dst_f16,
    int32_t M_tot, int32_t H, int32_t block_stride, int32_t h2_pred_k, float eps,
    bool write_nv, bool write_f16,
    int32_t is_neutr, strata::FastSplineTables tbl) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M_tot) return;
  const int32_t b        = m / block_stride;
  const int32_t local_t  = m % block_stride;
  const int32_t tid      = static_cast<int32_t>(threadIdx.x);
  const int32_t wid      = tid >> 5;
  const int32_t lane     = tid & 31;
  const int32_t n_groups = H >> 4;
  const size_t  dyn_b    = (static_cast<size_t>(m) * 4 + 2) * n_groups;

  // Skip t=0 (x_0), t=1 (x_1^(b)), and any rows past 2 + h2_pred_k!
  if (local_t < 2 || local_t >= 2 + h2_pred_k) return;

  extern __shared__ float s_row[];
  __shared__ float s_red[8];
  __shared__ float s_inv_rms;
  __shared__ float s_inv_s2;

  const float* sm  = sub_out + static_cast<size_t>(m) * H;
  const float* sm1 = sub_out + static_cast<size_t>(m - 1) * H;  // local_t >= 2 -> always valid!
  float* res_p     = resid_io + static_cast<size_t>(m) * H;

  float ss = 0.0f;
  for (int32_t c = tid; c < H; c += 256) {
    const int32_t g  = c >> 4;
    const float   w0 = __ldg(base + 2 * H + c) + __ldg(dyn + dyn_b + g);
    const float   w1 = __ldg(base + 3 * H + c) + __ldg(dyn + dyn_b + n_groups + g);
    const float   v  = fmaf(w1, __ldg(sm1 + c), w0 * __ldg(sm + c));
    const float   rn = res_p[c] + v;
    res_p[c]         = rn;
    s_row[c]         = rn;
    ss               = fmaf(rn, rn, ss);
  }

  ss = glimmer::df2_detail::warp_sum(ss);
  if (lane == 0) s_red[wid] = ss;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    float ex = 0.0f, tl = 0.0f;
    s_inv_rms = glimmer::df2_detail::fast_rsqrt(tot / static_cast<float>(H) + eps, is_neutr, tbl, &ex, &tl);
  }
  __syncthreads();

  const int32_t out_m = b * h2_pred_k + (local_t - 2);
  const float   inv   = s_inv_rms;
  float*  out_f = (dst_f32 != nullptr) ? (dst_f32 + static_cast<size_t>(out_m) * H) : nullptr;
  __half* out_h = (write_f16 && dst_f16 != nullptr) ? (dst_f16 + static_cast<size_t>(out_m) * H) : nullptr;

  float amax = 0.0f;
  for (int32_t c = tid; c < H; c += 256) {
    const float v = (s_row[c] * inv) * __ldg(w_norm + c);
    s_row[c] = v;
    if (out_f) out_f[c] = v;
    if (out_h) out_h[c] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
    if (write_nv) amax = fmaxf(amax, fabsf(v));
  }
  if (!write_nv || dst_nv.q == nullptr) return;

  amax = glimmer::df2_detail::warp_max(amax);
  if (lane == 0) s_red[wid] = amax;
  __syncthreads();
  if (tid == 0) {
    float mx = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
    dst_nv.s2[out_m] = (mx > 0.0f) ? (mx * (1.0f / (6.0f * 448.0f))) : 0.0f;
    s_inv_s2         = (mx > 0.0f) ? ((6.0f * 448.0f) / mx) : 0.0f;
  }
  __syncthreads();

  const float inv_s2 = s_inv_s2;
  const int32_t nb16 = H >> 4;
  const int32_t hw   = tid >> 4;
  const int32_t l16  = tid & 15;
  uint8_t* dq  = dst_nv.q  + static_cast<size_t>(out_m) * (H >> 1);
  uint8_t* dsc = dst_nv.sc + static_cast<size_t>(out_m) * nb16;
  for (int32_t b0 = 0; b0 < nb16; b0 += 16) {
    const int32_t b16 = b0 + hw;
    const bool    ok  = (b16 < nb16);
    const float   v   = ok ? s_row[(b16 << 4) + l16] : 0.0f;
    float bm = fabsf(v);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, off));
    const uint8_t sc8 = ok ? glimmer::df2_detail::f32_to_ue4m3(bm * (1.0f / 6.0f) * inv_s2) : 0u;
    const float   sc_q  = glimmer::df2_detail::ue4m3_to_f32(sc8);
    const float   inv_b = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
    const float   vs    = v * inv_b;
    const float   vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
    if (ok) {
      if ((l16 & 1) == 0) dq[(b16 << 3) + (l16 >> 1)] = glimmer::df2_detail::f32x2_to_e2m1x2(vs, vs_hi);
      if (l16 == 0)       dsc[b16] = sc8;
    }
  }
}

// Stage 1: Hop-1 B=1 DFlash-2 + 2D Bilinear Trellis + Entropy Gate & Hop-2 Prep
// Returns stage2_k (> 0 on success, 0 on invalid engine state).
static inline int32_t enqueue_top4_hop1_draft_and_gate(
    const glimmer::GlimmerDFlash2Engine&  dflash,
    const glimmer::GlimmerExternalEmbed&  tok_embd,
    const glimmer::GlimmerExternalLMHead& lm_head,
    strata::FastSplineTables              tbl,
    const Top4BranchWorkspaceView&        ws,
    const Top4BranchDraftParams&          p,
    cudaStream_t                          stream,
    GlimmerTop4CondHandle_t               h_hop2_if = 0) {
  if (!dflash.loaded || p.d_anchor_tok == nullptr || p.d_pos0 == nullptr) return 0;

  // Defensive: if engine was initialized with < 4 batch slots, degrade cleanly to 1-hop!
  Top4BranchConfig eff_cfg = p.cfg;
  if (dflash.max_batch_slots < kTop4Branches) {
    eff_cfg.pack_mode = static_cast<int32_t>(PACK_MODE_HOP1_ONLY);
  }

  const int32_t* d_slot_single = nullptr;
  if (p.slot_id != 0 && ws.d_hop2_slot_ids != nullptr) {
    k_glimmer_top4_init_slot_id<<<1u, 32u, 0, stream>>>(ws.d_hop2_slot_ids, p.slot_id);
    d_slot_single = ws.d_hop2_slot_ids;
  }

  const int32_t stage2_k = dflash.enqueue_draft_backbone_and_topk(
      /*B_slots=*/1, p.draft_k, d_slot_single, p.d_anchor_tok, p.d_pos0,
      tok_embd, lm_head, p.attn_splits, p.is_neutr, tbl, stream, p.pos0_hint, nullptr);
  if (stage2_k <= 0) return 0;

  const int32_t S = std::min<int32_t>(std::max<int32_t>(p.draft_k, 1), kDraftK);
  glimmer::k_glimmer_selector_trellis_scores<<<dim3(static_cast<uint32_t>(S), 1u), 256u, 0, stream>>>(
      dflash.d_pred_cb, dflash.d_succ_cb, dflash.d_sel_hid,
      dflash.d_top_vals, dflash.d_top_ids, p.d_anchor_tok,
      1, p.draft_k, dflash.cfg.selector_top_k, stage2_k, dflash.cfg.vocab_size,
      dflash.d_sel_trellis);

  k_glimmer_top4_hop1_gate_and_prep<<<1u, 256u, 0, stream>>>(
      dflash.d_sel_trellis, dflash.d_top_ids, p.d_pos0,
      p.slot_id, p.draft_k, dflash.cfg.selector_top_k, stage2_k,
      dflash.cfg.vocab_size, eff_cfg, ws, h_hop2_if);

  return stage2_k;
}

// Optional raw-LM-head d=0 override kernel (copies top_vals[b, 0, 0..15] into d_trellis[b, 0, 0..15], 0 B spills!)
__global__ __launch_bounds__(64, 1)
void k_glimmer_top4_copy_raw_lm_d0_to_trellis(
    const float* __restrict__ d_top_vals,   // [B_slots, h2_pred_k, stage2_k]
    int32_t                   B_slots,
    int32_t                   h2_pred_k,
    int32_t                   top_k,
    int32_t                   stage2_k,
    float*       __restrict__ d_trellis) {  // [B_slots, 15, 256]
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t b   = tid >> 4;
  const int32_t c   = tid & 15;
  if (b < B_slots && c < top_k) {
    d_trellis[static_cast<size_t>(b * kDraftK + 0) * kTrellisStride + c] =
        __ldg(d_top_vals + static_cast<size_t>(b * h2_pred_k + 0) * stage2_k + c);
  }
}

// Dual-Anchor Zero-Gap B=4 DFlash-2 Backbone + TopK (`[x_0, x_1^(b), MASK x 14]` @ `pos0..pos0+15`)
// Emits ONLY `h2_pred_k` rows/lane (`t = 2..1+h2_pred_k`, M_pred = 4 * h2_pred_k) into d_sel_hid,
// d_top_vals, d_top_ids, and d_sel_trellis[4, 15, 256] (ZERO KV mutation, ZERO context gap!).
static inline int32_t enqueue_top4_hop2_dual_anchor_batch4(
    const glimmer::GlimmerDFlash2Engine&  dflash,
    const glimmer::GlimmerExternalEmbed&  tok_embd,
    const glimmer::GlimmerExternalLMHead& lm_head,
    strata::FastSplineTables              tbl,
    const Top4BranchWorkspaceView&        ws,
    const Top4BranchDraftParams&          p,
    cudaStream_t                          stream) {
  if (!dflash.loaded || dflash.max_batch_slots < kTop4Branches || p.d_anchor_tok == nullptr) return 0;

  const int32_t B_slots   = kTop4Branches;
  const int32_t B_df      = dflash.cfg.block_size;  // 16
  const int32_t h2_pred_k = std::min<int32_t>(std::max<int32_t>(p.cfg.hop2_pred_k, 1), B_df - 2);  // 1..14
  const int32_t M_tot     = B_slots * B_df;         // 64
  const int32_t M_pred    = B_slots * h2_pred_k;    // 32 (k=8) .. 56 (k=14)
  const int32_t H         = dflash.cfg.hidden_size;
  const int32_t I         = dflash.cfg.intermediate_size;
  const int32_t Q_DIM     = dflash.cfg.num_heads * 128;
  const size_t  smem_h    = static_cast<size_t>(H) * sizeof(float);

  const bool use_nv  = (dflash.cfg.gemm_mode == glimmer::GemmMode::W4A4_NVFP4_TC);
  const bool use_f16 = !use_nv;
  const bool conv_nv = (dflash.cfg.conv_mode == glimmer::ConvProjMode::NVFP4_TC);
  const int32_t auto_splits = (p.pos0_hint >= 0 && p.pos0_hint <= 256)
      ? 1
      : ((glimmer_hw::glimmer_device_profile().num_sms > 64) ? glimmer::kGlimmerMaxAttnSplits : 4);
  const int32_t splits = (p.attn_splits >= 1 && p.attn_splits <= glimmer::kGlimmerMaxAttnSplits)
      ? p.attn_splits : auto_splits;

  // Step 0: Dual-Anchor Zero-Gap [x_0, x_1^(b), MASK x 14] @ exact [pos0..pos0+15]
  k_glimmer_top4_setup_dual_anchor_inputs<<<(M_tot + 255) / 256, 256, 0, stream>>>(
      p.d_anchor_tok, ws.d_hop2_anchors, ws.d_hop2_pos0,
      B_slots, B_df, dflash.cfg.mask_token_id, dflash.d_df_toks, dflash.d_df_pos);
  glimmer::k_glimmer_raw_embed_lookup<<<M_tot, 256, 0, stream>>>(tok_embd, dflash.d_df_toks, dflash.d_h, M_tot);

  glimmer::k_glimmer_rmsnorm_quant<<<M_tot, 256, smem_h, stream>>>(
      dflash.d_h, dflash.layers[0].d_input_norm, dflash.d_x, dflash.d_act_nv, dflash.d_act_f16,
      M_tot, H, dflash.cfg.rms_norm_eps, conv_nv && use_nv, conv_nv && use_f16, p.is_neutr, tbl);

  // Steps 1..5: 5 DFlash-2 Decoder Layers
  for (int32_t l = 0; l < dflash.cfg.num_layers; ++l) {
    const auto& L = dflash.layers[l];
    dflash.dispatch_conv_proj(L.attn_conv_proj_bf16, L.attn_conv_proj_nv, dflash.d_x, dflash.d_dyn, M_tot, stream, &L.attn_conv_proj_bf12);
    glimmer::k_glimmer_conv_prepare_quant<<<M_tot, 256, smem_h, stream>>>(
        dflash.d_x, dflash.d_dyn, L.d_attn_conv_base, dflash.d_act_nv, dflash.d_act_f16, M_tot, H, B_df, use_nv, use_f16);
    dflash.dispatch_p6_gemm(L.p6_qkv, dflash.d_qkv, M_tot, stream);
    glimmer::k_glimmer_qkv_norm_rope_pack<<<dim3(dflash.cfg.num_heads + dflash.cfg.num_kv_heads, M_tot), 128, 0, stream>>>(
        dflash.d_qkv, L.d_q_norm, L.d_k_norm, dflash.d_inv_freq, dflash.d_df_pos,
        dflash.d_q, dflash.d_tmp_k, dflash.d_tmp_v, M_tot, dflash.cfg.num_heads, dflash.cfg.num_kv_heads,
        dflash.cfg.rms_norm_eps, p.is_neutr, tbl);

    const int n_rblks = (B_df + 7) >> 3;
    glimmer::k_glimmer_attn_noncausal_gqa4_split<<<dim3(dflash.cfg.num_kv_heads, splits, B_slots * n_rblks), 256, 0, stream>>>(
        dflash.d_q, dflash.d_kc_pool, dflash.d_vc_pool, dflash.d_tmp_k, dflash.d_tmp_v,
        ws.d_hop2_slot_ids, ws.d_hop2_pos0,
        l, dflash.cfg.num_layers, B_slots, B_df, dflash.cfg.num_heads, dflash.cfg.num_kv_heads, dflash.cfg.sliding_window,
        splits, dflash.d_attn_out, dflash.d_part_o, dflash.d_part_m, dflash.d_part_l, p.is_neutr, tbl);
    if (splits > 1) {
      glimmer::k_glimmer_attn_split_reduce<<<dim3(dflash.cfg.num_heads, M_tot), 128, 0, stream>>>(
          dflash.d_part_o, dflash.d_part_m, dflash.d_part_l, dflash.d_attn_out, M_tot, dflash.cfg.num_heads,
          splits, p.is_neutr, tbl, ws.d_hop2_pos0, B_df);
    }

    glimmer::k_glimmer_quant_f32_to_nvfp4_and_f16<<<M_tot, 256, 0, stream>>>(
        dflash.d_attn_out, dflash.d_act_nv, dflash.d_act_f16, M_tot, Q_DIM, use_nv, use_f16);
    dflash.dispatch_p6_gemm(L.p6_o_proj, dflash.d_sub_out, M_tot, stream);
    glimmer::k_glimmer_conv_finish_add_rmsnorm_quant<<<M_tot, 256, smem_h, stream>>>(
        dflash.d_sub_out, dflash.d_dyn, L.d_attn_conv_base, dflash.d_h, L.d_post_attn_norm,
        dflash.d_x, dflash.d_act_nv, dflash.d_act_f16, M_tot, H, B_df, dflash.cfg.rms_norm_eps,
        false, conv_nv && use_nv, conv_nv && use_f16, p.is_neutr, tbl);

    dflash.dispatch_conv_proj(L.mlp_conv_proj_bf16, L.mlp_conv_proj_nv, dflash.d_x, dflash.d_dyn, M_tot, stream, &L.mlp_conv_proj_bf12);
    glimmer::k_glimmer_conv_prepare_quant<<<M_tot, 256, smem_h, stream>>>(
        dflash.d_x, dflash.d_dyn, L.d_mlp_conv_base, dflash.d_act_nv, dflash.d_act_f16, M_tot, H, B_df, use_nv, use_f16);

    if (use_nv) {
      glimmer_tc::Nvfp4ActMatrix x_h{dflash.d_act_nv.q, dflash.d_act_nv.sc, dflash.d_act_nv.s2, M_tot, H, H};
      glimmer_tc::Nvfp4ActMatrix x_i{dflash.d_act_nv.q, dflash.d_act_nv.sc, dflash.d_act_nv.s2, M_tot, I, I};
      auto* d_mlp_bf16 = reinterpret_cast<__nv_bfloat16*>(dflash.d_mlp_act);
      glimmer_tma::fused_gate_up_swiglu_best(
          L.p6_gate_up, x_h, M_tot, 0.0f, glimmer_tc::Nvfp4ActMatrix{}, d_mlp_bf16, stream);
      glimmer_tc::quantize_bf16_to_nvfp4(d_mlp_bf16, M_tot, I, 0.0f, x_i, stream);
      glimmer_tma::gemm_nvfp4_w4a4_variant<true>(
          L.p6_down_proj, x_i, M_tot, glimmer_tma::GemmVariant::VAR_B_TMA, nullptr, dflash.d_sub_out, stream, 1.0f);
    } else {
      glimmer_tma::gemm_nvfp4_w4a16_best(
          L.p6_gate_up, nullptr, M_tot, nullptr, nullptr, dflash.d_mlp_gu_f32, stream, 1.0f, dflash.d_act_f16);
      glimmer_tc::detail::launch_pdl(
          glimmer::k_glimmer_swiglu_gu_f32_to_f16,
          dim3(static_cast<uint32_t>((I + 255) / 256), static_cast<uint32_t>(M_tot)),
          dim3(256), 0, stream,
          dflash.d_mlp_gu_f32, dflash.d_act_f16, M_tot, I, p.is_neutr, tbl);
      glimmer_tma::gemm_nvfp4_w4a16_best(
          L.p6_down_proj, nullptr, M_tot, nullptr, nullptr, dflash.d_sub_out, stream, 1.0f, dflash.d_act_f16);
    }

    const bool is_last = (l == dflash.cfg.num_layers - 1);
    if (!is_last) {
      glimmer::k_glimmer_conv_finish_add_rmsnorm_quant<<<M_tot, 256, smem_h, stream>>>(
          dflash.d_sub_out, dflash.d_dyn, L.d_mlp_conv_base, dflash.d_h, dflash.layers[l + 1].d_input_norm,
          dflash.d_x, dflash.d_act_nv, dflash.d_act_f16, M_tot, H, B_df, dflash.cfg.rms_norm_eps,
          false, conv_nv && use_nv, conv_nv && use_f16, p.is_neutr, tbl);
    } else {
      const bool next_nv  = (lm_head.format == glimmer::LMHeadFormat::NVFP4_PLANAR && use_nv);
      const bool next_f16 = (lm_head.format == glimmer::LMHeadFormat::W2_SHORTLIST ||
                             (lm_head.format == glimmer::LMHeadFormat::NVFP4_PLANAR && use_f16));
      k_glimmer_top4_dual_anchor_finish_last_layer<<<M_tot, 256, smem_h, stream>>>(
          dflash.d_sub_out, dflash.d_dyn, L.d_mlp_conv_base, dflash.d_h, dflash.d_final_norm,
          dflash.d_x, dflash.d_act_nv, dflash.d_act_f16, M_tot, H, B_df, h2_pred_k,
          dflash.cfg.rms_norm_eps, next_nv, next_f16, p.is_neutr, tbl);
    }
  }

  // Step 6: Candidate Selector hidden_projection [M_pred, 6656] -> [M_pred, 256]
  {
    dim3 g_sel((dflash.cfg.selector_rank + 7) >> 3, (M_pred + 15) >> 4);
    glimmer::k_glimmer_gemm_bf16_m16_n8_sk4<<<g_sel, 128, 0, stream>>>(
        dflash.d_x, dflash.sel_hid_proj.w, dflash.d_sel_hid, M_pred, dflash.cfg.selector_rank, H);
  }

  // Step 7: Draft LM-Head (Fused W2 Top-64 + P6 Rescore-64 OR NVFP4 OR BF16) on ONLY M_pred rows!
  const int32_t top_k = dflash.cfg.selector_top_k;
  int32_t lm_vocab = 0;
  const int32_t* eff_vmap = nullptr;
  bool do_w2_rescore = false;
  bool fused_w2_topk = false;

  if (lm_head.format == glimmer::LMHeadFormat::W2_SHORTLIST && lm_head.w2.q != nullptr && lm_head.w2.vocab_short > 0) {
    lm_vocab = lm_head.w2.vocab_short;
    eff_vmap = lm_head.w2.vmap;
    const bool has_rescore_src = (lm_head.nv_p6 != nullptr && lm_head.nv_p6->q_tiles != nullptr) ||
                                 (lm_head.nv_q != nullptr && lm_head.nv_sc != nullptr);
    do_w2_rescore = (lm_head.rescore_k > 0 && has_rescore_src);
    fused_w2_topk = true;
  } else if (lm_head.format == glimmer::LMHeadFormat::NVFP4_PLANAR &&
             ((lm_head.nv_p6 != nullptr && lm_head.nv_p6->q_tiles != nullptr) || lm_head.nv_q != nullptr)) {
    lm_vocab = (lm_head.nv_p6 != nullptr && lm_head.nv_p6->N > 0) ? lm_head.nv_p6->N : lm_head.full_vocab;
    eff_vmap = lm_head.vmap;
    if (lm_head.nv_p6 != nullptr && lm_head.nv_p6->q_tiles != nullptr) {
      dflash.dispatch_p6_gemm(*lm_head.nv_p6, dflash.d_logits, M_pred, stream, dflash.cfg.output_multiplier);
    } else {
      dim3 g_lm((lm_vocab + 31) >> 5, (M_pred + 15) >> 4);
      if (use_nv) {
        glimmer::k_glimmer_gemm_nvfp4_w4a4_m16<32><<<g_lm, 128, 0, stream>>>(
            dflash.d_act_nv.q, dflash.d_act_nv.sc, dflash.d_act_nv.s2, lm_head.nv_q, lm_head.nv_sc,
            lm_head.nv_s2 * dflash.cfg.output_multiplier, dflash.d_logits, M_pred, lm_vocab, H);
      } else {
        glimmer::k_glimmer_gemm_nvfp4_w4a16_m16<32><<<g_lm, 128, 0, stream>>>(
            dflash.d_act_f16, lm_head.nv_q, lm_head.nv_sc,
            lm_head.nv_s2 * dflash.cfg.output_multiplier, dflash.d_logits, M_pred, lm_vocab, H);
      }
    }
  } else if (lm_head.format == glimmer::LMHeadFormat::BF16 && lm_head.bf16_w != nullptr) {
    lm_vocab = lm_head.bf16_vocab;
    eff_vmap = lm_head.vmap;
    dim3 g_bf((lm_vocab + 63) >> 6, (M_pred + 15) >> 4);
    glimmer::k_glimmer_gemm_bf16_m16<64><<<g_bf, 128, 0, stream>>>(
        dflash.d_x, lm_head.bf16_w, dflash.d_logits, M_pred, lm_vocab, H);
  } else {
    return 0;
  }

  const int32_t stage2_k = do_w2_rescore
      ? std::min<int32_t>(glimmer::kGlimmerMaxRescoreK, std::max<int32_t>(top_k, lm_head.rescore_k))
      : top_k;

  if (fused_w2_topk) {
    const int32_t n_tiles = (lm_vocab + 63) >> 6;
    const int32_t w2_ctas = std::min<int32_t>(dflash.w2_fused_ctas_cap, std::max<int32_t>(1, n_tiles));
    dim3 g_w2(static_cast<uint32_t>(w2_ctas), static_cast<uint32_t>((M_pred + 15) >> 4));
    glimmer_tc::detail::launch_pdl(
        glimmer::k_glimmer_gemm_w2_f16_m16_fused_topk, g_w2, dim3(256), 0, stream,
        dflash.d_act_f16, lm_head.w2.q, lm_head.w2.sz, dflash.d_part_vals, dflash.d_part_ids,
        M_pred, lm_vocab, H, stage2_k, dflash.cfg.output_multiplier, dflash.cfg.final_logit_softcapping);
    glimmer::k_glimmer_topk_stage2<<<M_pred, 256, 0, stream>>>(
        dflash.d_part_vals, dflash.d_part_ids, eff_vmap, M_pred, stage2_k, stage2_k,
        do_w2_rescore, dflash.d_top_vals, dflash.d_top_ids, w2_ctas);
  } else {
    const int32_t s1_ctas = (lm_vocab <= 65536) ? 16 : glimmer::kGlimmerStage1CTAs;
    glimmer::k_glimmer_topk16_stage1<<<dim3(s1_ctas, M_pred), 256, 0, stream>>>(
        dflash.d_logits, M_pred, lm_vocab, glimmer::kGlimmerStage1TopK, dflash.d_part_vals, dflash.d_part_ids);
    glimmer::k_glimmer_topk_stage2<<<M_pred, 256, 0, stream>>>(
        dflash.d_part_vals, dflash.d_part_ids, eff_vmap, M_pred, glimmer::kGlimmerStage1TopK, stage2_k,
        do_w2_rescore, dflash.d_top_vals, dflash.d_top_ids, s1_ctas);
  }

  if (do_w2_rescore) {
    if (lm_head.nv_p6 != nullptr && lm_head.nv_p6->q_tiles != nullptr) {
      const auto& p6 = *lm_head.nv_p6;
      glimmer::k_glimmer_rescore_nvfp4_p6_topk<<<dim3(stage2_k, M_pred), 128, 0, stream>>>(
          p6.q_tiles, p6.s_tiles, p6.n_k128_tiles, p6.n_k256_tiles,
          p6.is_p6, p6.p6_base_off, p6.seg_desc,
          dflash.d_top_ids, dflash.d_x, dflash.d_top_vals,
          M_pred, p6.N, H, stage2_k, dflash.cfg.output_multiplier, dflash.cfg.final_logit_softcapping,
          p6.is_sm86_stride4);
    } else {
      glimmer::k_glimmer_rescore_nvfp4_topk<<<dim3(stage2_k, M_pred), 128, 0, stream>>>(
          lm_head.nv_q, lm_head.nv_sc, lm_head.nv_s2, dflash.d_top_ids, dflash.d_x, dflash.d_top_vals,
          M_pred, lm_head.full_vocab, H, stage2_k, dflash.cfg.output_multiplier, dflash.cfg.final_logit_softcapping);
    }
    glimmer::k_glimmer_sort_rescored_topk<<<M_pred, 64, 0, stream>>>(dflash.d_top_vals, dflash.d_top_ids, M_pred, stage2_k);
  }

  // Step 8: 2D Bilinear Trellis for all 4 branches (d_h2 = 0 anchored on x_1^(b), d_h2 = 1..h2_pred_k-1!)
  glimmer::k_glimmer_selector_trellis_scores<<<
      dim3(static_cast<uint32_t>(h2_pred_k), static_cast<uint32_t>(B_slots)), 256u, 0, stream>>>(
      dflash.d_pred_cb, dflash.d_succ_cb, dflash.d_sel_hid,
      dflash.d_top_vals, dflash.d_top_ids, ws.d_hop2_anchors,
      B_slots, h2_pred_k, dflash.cfg.selector_top_k, stage2_k, dflash.cfg.vocab_size,
      dflash.d_sel_trellis);

  if (p.cfg.hop2_use_raw_lm != 0) {
    k_glimmer_top4_copy_raw_lm_d0_to_trellis<<<1u, 64u, 0, stream>>>(
        dflash.d_top_vals, B_slots, h2_pred_k, dflash.cfg.selector_top_k, stage2_k, dflash.d_sel_trellis);
  }

  return stage2_k;
}

// Stage 2: Hop-2 B=4 Batched DFlash-2 + 4x 2D Bilinear Trellis
// Enqueue inside CUDA 13.0 `IF(h_hop2_if)` body (or conditional host branch).
// Automatically dispatches Dual-Anchor Zero-Gap [x_0, x_1^(b), MASK x 14] @ pos0
// (when cfg.use_dual_anchor != 0) or Single-Anchor [x_1^(b), MASK x 15] @ pos0+1!
static inline int32_t enqueue_top4_hop2_draft_batch4(
    const glimmer::GlimmerDFlash2Engine&  dflash,
    const glimmer::GlimmerExternalEmbed&  tok_embd,
    const glimmer::GlimmerExternalLMHead& lm_head,
    strata::FastSplineTables              tbl,
    const Top4BranchWorkspaceView&        ws,
    const Top4BranchDraftParams&          p,
    cudaStream_t                          stream) {
  if (!dflash.loaded || dflash.max_batch_slots < kTop4Branches) return 0;

  if (p.cfg.use_dual_anchor != 0) {
    return enqueue_top4_hop2_dual_anchor_batch4(
        dflash, tok_embd, lm_head, tbl, ws, p, stream);
  }

  const int32_t stage2_k = dflash.enqueue_draft_backbone_and_topk(
      /*B_slots=*/kTop4Branches,
      p.draft_k,
      ws.d_hop2_slot_ids,   // {slot_id, slot_id, slot_id, slot_id} -> ZERO KV copy, ZERO KV mutation!
      ws.d_hop2_anchors,    // [x_1^(0..3)] (or [x_1^(1..4)] in B0_MODE_HOP1_B0_HOP2_14)
      ws.d_hop2_pos0,       // A3C-P0-3 SAFE: exact verified KV upper bound `pos0`!
      tok_embd, lm_head, p.attn_splits, p.is_neutr, tbl, stream,
      p.pos0_hint,
      ws.d_hop2_rope_pos0); // EXACT RoPE position `pos0 + 1`!
  if (stage2_k <= 0) return 0;

  const int32_t S = std::min<int32_t>(std::max<int32_t>(p.draft_k, 1), kDraftK);
  glimmer::k_glimmer_selector_trellis_scores<<<
      dim3(static_cast<uint32_t>(S), static_cast<uint32_t>(kTop4Branches)), 256u, 0, stream>>>(
      dflash.d_pred_cb, dflash.d_succ_cb, dflash.d_sel_hid,
      dflash.d_top_vals, dflash.d_top_ids, ws.d_hop2_anchors,
      kTop4Branches, p.draft_k, dflash.cfg.selector_top_k, stage2_k, dflash.cfg.vocab_size,
      dflash.d_sel_trellis);

  return stage2_k;
}

// Stage 3: Water-Filling Optimal Tree Packer (reads `ws.d_do_hop2[0]` on device!)
static inline cudaError_t enqueue_top4_build_trie64(
    const glimmer::GlimmerDFlash2Engine& dflash,
    const Top4BranchWorkspaceView&       ws,
    const Top4BranchDraftParams&         p,
    int32_t                              hop2_top_stride,
    cudaStream_t                         stream) {
  Top4BranchConfig eff_cfg = p.cfg;
  if (dflash.max_batch_slots < kTop4Branches) {
    eff_cfg.pack_mode = static_cast<int32_t>(PACK_MODE_HOP1_ONLY);
  }
  const int32_t eff_stride = (hop2_top_stride > 0) ? hop2_top_stride : dflash.cfg.selector_top_k;
  k_glimmer_build_top4_branch_trie64<<<1u, 256u, 0, stream>>>(
      p.d_anchor_tok, ws,
      dflash.d_sel_trellis, dflash.d_top_ids,
      p.draft_k, dflash.cfg.selector_top_k, eff_stride,
      dflash.cfg.vocab_size, eff_cfg,
      p.tree_out, p.d_meta_out, p.d_draft_out);
  return cudaGetLastError();
}

// =============================================================================
// 5. Self-Contained CUDA 13.0 Conditional IF Graph Runner (`Top4BranchCondGraph`)
//    Captures ONCE:
//      [Hop-1 B=1 + Gate] -> IF(h_hop2_if){ [Hop-2 B=4 + 4x Trellis] } -> [Water-Fill Pack]
//    Replay executes with ZERO host syncs and 0.000 ms Hop-2 overhead whenever
//    calibrated root_p1 >= p1_skip_thresh!
// =============================================================================

struct Top4BranchCondGraph {
  cudaGraph_t             root_g     = nullptr;
  cudaGraphExec_t         exec_g     = nullptr;
  GlimmerTop4CondHandle_t h_always_1 = 0;
  GlimmerTop4CondHandle_t h_hop2_if  = 0;
  bool                    ready      = false;

  void destroy() {
    if (exec_g != nullptr) { cudaGraphExecDestroy(exec_g); exec_g = nullptr; }
    if (root_g != nullptr) { cudaGraphDestroy(root_g);     root_g = nullptr; }
    h_always_1 = 0;
    h_hop2_if  = 0;
    ready      = false;
  }

  ~Top4BranchCondGraph() { destroy(); }
  Top4BranchCondGraph() = default;
  Top4BranchCondGraph(const Top4BranchCondGraph&) = delete;
  Top4BranchCondGraph& operator=(const Top4BranchCondGraph&) = delete;

  template <typename Hop1Fn, typename Hop2Fn, typename PackFn>
  cudaError_t build(
      Hop1Fn&&     hop1_fn,  // void(GlimmerTop4CondHandle_t h_if, cudaStream_t s)
      Hop2Fn&&     hop2_fn,  // void(cudaStream_t s)
      PackFn&&     pack_fn,  // void(cudaStream_t s)
      cudaStream_t cap_stream) {
    destroy();
#if !GLIMMER_TOP4_HAS_COND_GRAPH
    (void)hop1_fn; (void)hop2_fn; (void)pack_fn; (void)cap_stream;
    return cudaErrorNotSupported;
#else
    cudaError_t ce = cudaGraphCreate(&root_g, 0);
    if (ce != cudaSuccess) { destroy(); return ce; }

    ce = cudaGraphConditionalHandleCreate(&h_always_1, root_g, 1u, cudaGraphCondAssignDefault);
    if (ce != cudaSuccess) { destroy(); return ce; }
    ce = cudaGraphConditionalHandleCreate(&h_hop2_if, root_g, 0u, cudaGraphCondAssignDefault);
    if (ce != cudaSuccess) { destroy(); return ce; }

    auto add_if_node = [&](GlimmerTop4CondHandle_t h_cond, const cudaGraphNode_t* dep, size_t ndep,
                           cudaGraphNode_t& out_node, cudaGraph_t& out_body) -> cudaError_t {
      cudaGraphNodeParams np{};
      np.type               = cudaGraphNodeTypeConditional;
      np.conditional.handle = h_cond;
      np.conditional.type   = cudaGraphCondTypeIf;
      np.conditional.size   = 1;
      cudaError_t err = detail::graph_add_node_compat(&out_node, root_g, dep, ndep, &np);
      if (err == cudaSuccess) out_body = np.conditional.phGraph_out[0];
      return err;
    };

    // Node 1: Always-true conditional scope in root_g capturing Hop-1 B=1 + Gate
    // (Being a conditional body of root_g allows legal cudaGraphSetConditional(h_hop2_if, ...)!)
    cudaGraphNode_t n_hop1 = nullptr;
    cudaGraph_t     g_hop1 = nullptr;
    ce = add_if_node(h_always_1, nullptr, 0, n_hop1, g_hop1);
    if (ce != cudaSuccess) { destroy(); return ce; }

    ce = cudaStreamSynchronize(cap_stream);
    if (ce != cudaSuccess) { destroy(); return ce; }
    ce = cudaStreamBeginCaptureToGraph(cap_stream, g_hop1, nullptr, nullptr, 0,
                                       cudaStreamCaptureModeThreadLocal);
    if (ce != cudaSuccess) { destroy(); return ce; }
    hop1_fn(h_hop2_if, cap_stream);
    cudaGraph_t cap_tmp = nullptr;
    ce = cudaStreamEndCapture(cap_stream, &cap_tmp);
    if (ce != cudaSuccess) { destroy(); return ce; }

    // Node 2: CUDA 13.0 Conditional IF(h_hop2_if) wrapping Hop-2 B=4
    cudaGraphNode_t n_if = nullptr;
    cudaGraph_t     g_if = nullptr;
    ce = add_if_node(h_hop2_if, &n_hop1, 1, n_if, g_if);
    if (ce != cudaSuccess) { destroy(); return ce; }

    ce = cudaStreamSynchronize(cap_stream);
    if (ce != cudaSuccess) { destroy(); return ce; }
    ce = cudaStreamBeginCaptureToGraph(cap_stream, g_if, nullptr, nullptr, 0,
                                       cudaStreamCaptureModeThreadLocal);
    if (ce != cudaSuccess) { destroy(); return ce; }
    hop2_fn(cap_stream);
    ce = cudaStreamEndCapture(cap_stream, &cap_tmp);
    if (ce != cudaSuccess) { destroy(); return ce; }

    // Node 3: Water-Filling Optimal Tree Packer captured directly into root_g after n_if
    ce = cudaStreamSynchronize(cap_stream);
    if (ce != cudaSuccess) { destroy(); return ce; }
    ce = cudaStreamBeginCaptureToGraph(cap_stream, root_g, &n_if, nullptr, 1,
                                       cudaStreamCaptureModeThreadLocal);
    if (ce != cudaSuccess) { destroy(); return ce; }
    pack_fn(cap_stream);
    ce = cudaStreamEndCapture(cap_stream, &cap_tmp);
    if (ce != cudaSuccess) { destroy(); return ce; }

    ce = cudaGraphInstantiate(&exec_g, root_g, 0);
    if (ce != cudaSuccess) { destroy(); return ce; }
    ready = true;
    return cudaSuccess;
#endif
  }

  cudaError_t build_for_dflash2(
      const glimmer::GlimmerDFlash2Engine&  dflash,
      const glimmer::GlimmerExternalEmbed&  tok_embd,
      const glimmer::GlimmerExternalLMHead& lm_head,
      strata::FastSplineTables              tbl,
      const Top4BranchWorkspaceView&        ws,
      const Top4BranchDraftParams&          p,
      cudaStream_t                          cap_stream) {
    int32_t stage2_k_cap = dflash.cfg.selector_top_k;
    return build(
        [&](GlimmerTop4CondHandle_t h_if, cudaStream_t s) {
          const int32_t sk = enqueue_top4_hop1_draft_and_gate(
              dflash, tok_embd, lm_head, tbl, ws, p, s, h_if);
          if (sk > 0) stage2_k_cap = sk;
        },
        [&](cudaStream_t s) {
          const int32_t sk = enqueue_top4_hop2_draft_batch4(
              dflash, tok_embd, lm_head, tbl, ws, p, s);
          if (sk > 0) stage2_k_cap = sk;
        },
        [&](cudaStream_t s) {
          (void)enqueue_top4_build_trie64(dflash, ws, p, stage2_k_cap, s);
        },
        cap_stream);
  }

  cudaError_t launch(cudaStream_t stream) const {
    if (!ready || exec_g == nullptr) return cudaErrorInvalidValue;
    return cudaGraphLaunch(exec_g, stream);
  }
};

}  // namespace glimmer_top4_trie64
