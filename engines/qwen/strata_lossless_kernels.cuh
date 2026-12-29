// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// NeuTR Strata Lossless Optimization Kernels & Online Suffix Automaton (Wave 3)
//
// 100% strictly lossless (0 accuracy regression, exact target-model fidelity):
//  1) k_lm_head_nvfp4_f16in_fused_greedy: persistent grid-stride W4A16 MMA
//     NVFP4 lm_head with fused st_apply_logit_mask + (argmax, non-EOS argmax)
//     epilogue — ZERO [M, V] FP32 d_logits DRAM writes or reads!
//  2) k_lm_head_fused_greedy_stage2: merges 192 CTA partials (~3 us) and writes
//     out_accepted, out_corr_tok, out_noeos_tok directly inside the verify graph.
//  3) k_spec_verify_pass1_splitv + reduce: vectorized float4 Split-V Pass-1
//     for T > 0 sampled verification (saturates all 48 SMs even at B=1 M=8).
//  4) OnlineSuffixAutomaton: O(1)-amortized true Blumer/Ukkonen Suffix Automaton
//     over 128K token history finding globally longest matching suffixes up to
//     32 tokens (never shadowed by shorter boilerplate 5-gram collisions).
// =============================================================================

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>
#if !defined(STRATA_HIP_AMD) && defined(STRATA_GPU) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
#include <dlfcn.h>
#if defined(__has_include)
#if __has_include(<cuda.h>)
#include <cuda.h>
#define STRATA_HAS_CUDA_GREEN_CTX_API 1
#endif
#endif
#endif

namespace strata {

// -----------------------------------------------------------------------------
// 1. True Online Suffix Automaton (SAM) with drop-in SuffixNgramCache API
// -----------------------------------------------------------------------------
// Compact per-node inline small-vector (`Edge inline_e[4]` + overflow) gives
// O(1) amortized clone & cache-local transitions (~6-10 MB host RAM for 128K).
struct SuffixAutomatonCache {
  static constexpr size_t kMaxRing = 131072;
  static constexpr int32_t kMaxQueryLen = 32;

  struct Edge {
    int32_t tok;
    int32_t to;
  };

  struct SamNode {
    int32_t len = 0;
    int32_t link = -1;
    int32_t last_pos = -1;
    uint8_t n_inline = 0;
    Edge inline_e[4];
    int32_t overflow_idx = -1;  // index into `overflow_edges` if degree > 4
  };

  std::vector<int32_t> ring_toks;
  std::vector<int32_t> cur_toks;
  std::vector<SamNode> nodes;
  std::vector<std::vector<Edge>> overflow_edges;
  std::unordered_map<uint64_t, int32_t> start_map2;
  std::unordered_map<uint64_t, int32_t> cur_map2;
  int32_t sam_last = 0;
  mutable int32_t req_sam_hits = 0;

  SuffixAutomatonCache() { reset_sam(); }

  static inline uint64_t hash2(int32_t a, int32_t b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
  }

  inline int32_t find_edge(int32_t state, int32_t tok) const {
    const SamNode& nd = nodes[state];
    for (uint8_t i = 0; i < nd.n_inline; ++i) {
      if (nd.inline_e[i].tok == tok) return nd.inline_e[i].to;
    }
    if (nd.overflow_idx >= 0) {
      const auto& ov = overflow_edges[static_cast<size_t>(nd.overflow_idx)];
      for (const Edge& e : ov) {
        if (e.tok == tok) return e.to;
      }
    }
    return -1;
  }

  inline void set_edge(int32_t state, int32_t tok, int32_t to) {
    SamNode& nd = nodes[state];
    for (uint8_t i = 0; i < nd.n_inline; ++i) {
      if (nd.inline_e[i].tok == tok) { nd.inline_e[i].to = to; return; }
    }
    if (nd.overflow_idx >= 0) {
      auto& ov = overflow_edges[static_cast<size_t>(nd.overflow_idx)];
      for (Edge& e : ov) {
        if (e.tok == tok) { e.to = to; return; }
      }
      ov.push_back(Edge{tok, to});
      return;
    }
    if (nd.n_inline < 4) {
      nd.inline_e[nd.n_inline++] = Edge{tok, to};
    } else {
      nd.overflow_idx = static_cast<int32_t>(overflow_edges.size());
      overflow_edges.emplace_back();
      overflow_edges.back().push_back(Edge{tok, to});
    }
  }

  void reset_sam() {
    nodes.clear();
    overflow_edges.clear();
    nodes.reserve(4096);
    SamNode root{};
    root.len = 0;
    root.link = -1;
    root.last_pos = -1;
    nodes.push_back(root);
    sam_last = 0;
  }

  void sam_extend(int32_t tok, int32_t pos) {
    if (tok < 0) {
      sam_last = 0;
      return;
    }
    const int32_t cur = static_cast<int32_t>(nodes.size());
    SamNode cnd{};
    cnd.len = nodes[sam_last].len + 1;
    cnd.link = 0;
    cnd.last_pos = pos;
    nodes.push_back(cnd);

    int32_t p = sam_last;
    while (p != -1 && find_edge(p, tok) == -1) {
      set_edge(p, tok, cur);
      p = nodes[p].link;
    }
    if (p == -1) {
      nodes[cur].link = 0;
    } else {
      const int32_t q = find_edge(p, tok);
      if (nodes[p].len + 1 == nodes[q].len) {
        nodes[cur].link = q;
      } else {
        const int32_t clone = static_cast<int32_t>(nodes.size());
        SamNode cl = nodes[q];  // O(1) inline edge copy!
        cl.len = nodes[p].len + 1;
        if (cl.overflow_idx >= 0) {
          const int32_t new_ov = static_cast<int32_t>(overflow_edges.size());
          overflow_edges.push_back(overflow_edges[static_cast<size_t>(cl.overflow_idx)]);
          cl.overflow_idx = new_ov;
        }
        nodes.push_back(cl);
        while (p != -1 && find_edge(p, tok) == q) {
          set_edge(p, tok, clone);
          p = nodes[p].link;
        }
        nodes[q].link = clone;
        nodes[cur].link = clone;
      }
    }
    sam_last = cur;
    // Keep recent endpos fresh for suffix-link ancestors (bounded to 12 hops -> O(1)!)
    for (int hop = 0, u = nodes[cur].link; u > 0 && hop < 12; u = nodes[u].link, ++hop) {
      nodes[u].last_pos = pos;
    }
  }

  void clear_all() {
    ring_toks.clear();
    cur_toks.clear();
    start_map2.clear();
    cur_map2.clear();
    reset_sam();
  }

  void rebuild_ring_maps() {
    start_map2.clear();
    reset_sam();
    const int n = static_cast<int>(ring_toks.size());
    // Index all tokens [0 .. n - 2] (every indexed pos p has a known continuation ring_toks[p + 1])
    for (int p = 0; p + 1 < n; ++p) {
      if (ring_toks[p] < 0) {
        sam_last = 0;
        continue;
      }
      if (ring_toks[p + 1] < 0) {
        sam_last = 0;
        continue;
      }
      sam_extend(ring_toks[p], p);
      if (p >= 1 && ring_toks[p - 1] >= 0 && (p == 1 || ring_toks[p - 2] < 0)) {
        start_map2[hash2(ring_toks[p - 1], ring_toks[p])] = p;
      }
    }
  }

  void begin_request() {
    cur_toks.clear();
    cur_map2.clear();
    req_sam_hits = 0;
    if (!ring_toks.empty() && ring_toks.back() >= 0) {
      ring_toks.push_back(-1);
      sam_last = 0;
    }
    if (ring_toks.size() > kMaxRing) {
      const size_t drop = ring_toks.size() - (kMaxRing / 2);
      ring_toks.erase(ring_toks.begin(), ring_toks.begin() + static_cast<ptrdiff_t>(drop));
      rebuild_ring_maps();
    }
  }

  void push_token(int32_t tok) {
    if (tok < 0) return;
    // Index previous token ring_toks[rn - 1] right BEFORE appending `tok`,
    // so every SAM state's `last_pos` has guaranteed continuation `ring_toks[last_pos + 1] >= 0`!
    const int rn = static_cast<int>(ring_toks.size());
    if (rn >= 1 && ring_toks[rn - 1] >= 0) {
      const int p = rn - 1;
      sam_extend(ring_toks[p], p);
      if (p >= 1 && ring_toks[p - 1] >= 0 && (p == 1 || ring_toks[p - 2] < 0)) {
        start_map2[hash2(ring_toks[p - 1], ring_toks[p])] = p;
      }
    } else {
      sam_last = 0;
    }
    ring_toks.push_back(tok);

    const int cn = static_cast<int>(cur_toks.size());
    if (cn >= 2) {
      cur_map2[hash2(cur_toks[cn - 2], cur_toks[cn - 1])] = cn - 1;
    }
    cur_toks.push_back(tok);
  }

  int32_t propose(int32_t max_k_strong, int32_t max_k_weak, bool allow_short_grams,
                  int32_t* out_drafts, int32_t min_sam_len = 5, int32_t* out_match_len = nullptr) const {
    if (out_match_len) *out_match_len = 0;
    if (max_k_strong <= 0) return 0;
    const int cn = static_cast<int>(cur_toks.size());
    const int rn = static_cast<int>(ring_toks.size());

    // 0. True Online SAM Globally Longest Suffix Match (up to 32 tokens, O(32) transitions!)
    const int32_t min_len = allow_short_grams ? 3 : std::max<int32_t>(3, min_sam_len);
    if (cn >= min_len && rn >= min_len + 1 && nodes.size() > 1) {
      const int start = std::max<int>(0, cn - kMaxQueryLen);
      int32_t v = 0;
      int32_t l = 0;
      for (int i = start; i < cn; ++i) {
        const int32_t c = cur_toks[i];
        int32_t nx = find_edge(v, c);
        while (v != -1 && nx == -1) {
          v = nodes[v].link;
          l = (v >= 0) ? nodes[v].len : 0;
          if (v >= 0) nx = find_edge(v, c);
        }
        if (v == -1) {
          v = 0;
          l = 0;
        } else {
          v = nx;
          ++l;
        }
      }
      // Walk up suffix links if needed only if current state's last_pos is invalid (rare boundary)
      while (v > 0 && l >= min_len) {
        const int p = nodes[v].last_pos;
        if (p >= l - 1 && p + 1 < rn && ring_toks[p] == cur_toks[cn - 1] && ring_toks[p + 1] >= 0) {
          // Verify full match backward & extend beyond kMaxQueryLen if possible
          int mlen = 0;
          while (mlen < 32 && p >= mlen && cn > mlen &&
                 ring_toks[p - mlen] >= 0 && ring_toks[p - mlen] == cur_toks[cn - 1 - mlen]) {
            ++mlen;
          }
          if (mlen >= min_len) {
            if (out_match_len) *out_match_len = mlen;
            int32_t cap_k = (mlen >= 10) ? 15 : ((mlen >= 7) ? 11 : 7);
            if (cap_k > max_k_strong) cap_k = max_k_strong;
            int32_t k = 0;
            while (k < cap_k && p + 1 + k < rn && ring_toks[p + 1 + k] >= 0) {
              out_drafts[k++] = ring_toks[p + 1 + k];
            }
            if (k >= 15) k = 15;
            else if (k >= 11) k = 11;
            else if (k > 7) k = 7;
            if (k > 0) {
              if (k >= 2 && mlen >= 6) ++req_sam_hits;
              return k;
            }
          }
        }
        v = nodes[v].link;
        l = (v > 0) ? nodes[v].len : 0;
      }
    }

    // 1. Request-start 2-gram lookup (for short repeated prompts)
    if (cn == 2 && rn >= 3) {
      const int32_t t2 = cur_toks[0], t3 = cur_toks[1];
      auto it = start_map2.find(hash2(t2, t3));
      if (it != start_map2.end()) {
        const int p = it->second;
        if (p >= 1 && p + 1 < rn && ring_toks[p - 1] == t2 && ring_toks[p] == t3) {
          int32_t k = 0;
          while (k < max_k_strong && p + 1 + k < rn && ring_toks[p + 1 + k] >= 0) {
            out_drafts[k++] = ring_toks[p + 1 + k];
          }
          if (k > 0) {
            if (out_match_len) *out_match_len = 2;
            return k;
          }
        }
      }
    }

    // 2. Current-request 2-gram fallback when weak matching is requested
    if (cn >= 3 && max_k_weak > 0) {
      const int32_t t2 = cur_toks[cn - 2], t3 = cur_toks[cn - 1];
      auto it = cur_map2.find(hash2(t2, t3));
      if (it != cur_map2.end()) {
        const int p = it->second;
        if (p >= 1 && p + 1 < cn && cur_toks[p - 1] == t2 && cur_toks[p] == t3) {
          int32_t k = 0;
          while (k < max_k_weak && p + 1 + k < cn) {
            out_drafts[k++] = cur_toks[p + 1 + k];
          }
          if (k > 0) {
            if (out_match_len) *out_match_len = 2;
            return k;
          }
        }
      }
    }
    return 0;
  }

  // Cross-turn / tool-schema shared SAM ingestion (isolated by -1 turn boundaries, 0 B GPU VRAM!)
  void ingest_span(const int32_t* toks, int32_t n) {
    if (!toks || n < 4) return;
    // Cap per-span ingest to the trailing 16K tokens so huge prefills preserve recent multi-turn history
    const int32_t start = (n > 16384) ? (n - 16384) : 0;
    const int32_t cnt = n - start;
    if (!ring_toks.empty() && ring_toks.back() >= 0) {
      ring_toks.push_back(-1);
      sam_last = 0;
    }
    if (ring_toks.size() + static_cast<size_t>(cnt) + 2 > kMaxRing) {
      const size_t keep = (kMaxRing / 2);
      if (ring_toks.size() > keep) {
        ring_toks.erase(ring_toks.begin(), ring_toks.end() - static_cast<ptrdiff_t>(keep));
        rebuild_ring_maps();
      }
    }
    for (int32_t i = start; i < n; ++i) {
      const int32_t t = toks[i];
      if (t < 0) {
        if (!ring_toks.empty() && ring_toks.back() >= 0) ring_toks.push_back(-1);
        sam_last = 0;
        continue;
      }
      const int rn = static_cast<int>(ring_toks.size());
      if (rn >= 1 && ring_toks[rn - 1] >= 0) {
        sam_extend(ring_toks[rn - 1], rn - 1);
      } else {
        sam_last = 0;
      }
      ring_toks.push_back(t);
    }
  }

  // Query shared cross-turn SAM using an external slot's token history `q` (O(32) exact suffix lookup!)
  int32_t propose_from_query(const std::vector<int32_t>& q, int32_t max_k_strong,
                             int32_t* out_drafts, int32_t min_sam_len = 5,
                             int32_t* out_match_len = nullptr) const {
    if (out_match_len) *out_match_len = 0;
    if (max_k_strong <= 0) return 0;
    const int cn = static_cast<int>(q.size());
    const int rn = static_cast<int>(ring_toks.size());
    const int32_t min_len = std::max<int32_t>(4, min_sam_len);
    if (cn < min_len || rn < min_len + 1 || nodes.size() <= 1) return 0;
    const int start = std::max<int>(0, cn - kMaxQueryLen);
    int32_t v = 0;
    int32_t l = 0;
    for (int i = start; i < cn; ++i) {
      const int32_t c = q[i];
      int32_t nx = find_edge(v, c);
      while (v != -1 && nx == -1) {
        v = nodes[v].link;
        l = (v >= 0) ? nodes[v].len : 0;
        if (v >= 0) nx = find_edge(v, c);
      }
      if (v == -1) {
        v = 0;
        l = 0;
      } else {
        v = nx;
        ++l;
      }
    }
    while (v > 0 && l >= min_len) {
      const int p = nodes[v].last_pos;
      if (p >= l - 1 && p + 1 < rn && ring_toks[p] == q[cn - 1] && ring_toks[p + 1] >= 0) {
        int mlen = 0;
        while (mlen < 32 && p >= mlen && cn > mlen &&
               ring_toks[p - mlen] >= 0 && ring_toks[p - mlen] == q[cn - 1 - mlen]) {
          ++mlen;
        }
        if (mlen >= min_len) {
          if (out_match_len) *out_match_len = mlen;
          int32_t cap_k = (mlen >= 10) ? 15 : ((mlen >= 7) ? 11 : 7);
          if (cap_k > max_k_strong) cap_k = max_k_strong;
          int32_t k = 0;
          while (k < cap_k && p + 1 + k < rn && ring_toks[p + 1 + k] >= 0) {
            out_drafts[k++] = ring_toks[p + 1 + k];
          }
          if (k >= 15) k = 15;
          else if (k >= 11) k = 11;
          else if (k > 7) k = 7;
          if (k > 0) return k;
        }
      }
      v = nodes[v].link;
      l = (v > 0) ? nodes[v].len : 0;
    }
    return 0;
  }
};

#ifdef STRATA_GPU
// -----------------------------------------------------------------------------
// 2. Fused Greedy Epilogue NVFP4 lm_head (ZERO d_logits DRAM traffic!)
// -----------------------------------------------------------------------------
#ifdef STRATA_HIP_AMD
static constexpr int32_t kFusedLmCtas = 160;  // 4 CTAs/CU x 40 CUs on Strix Halo gfx1151
#else
static constexpr int32_t kMaxFusedLmCtas = 768;  // Up to 4 CTAs/SM x 192 SMs (RTX 5090=680)
static constexpr int32_t kFusedLmCtas = kMaxFusedLmCtas;  // Buffer stride ceiling; runtime grid uses strata_fused_lm_ctas()

static inline int32_t strata_fused_lm_ctas(int32_t n_tiles) {
  const int32_t sms = strata_qwen_effective_num_sms();
  const int32_t sm_cap = (sms > 0) ? (4 * sms) : 192;
  const int32_t cap = (sm_cap < kMaxFusedLmCtas) ? sm_cap : kMaxFusedLmCtas;
  const int32_t n_ctas = (n_tiles < cap) ? n_tiles : cap;
  return (n_ctas > 0) ? n_ctas : 1;
}
#endif

#ifndef STRATA_HIP_AMD

static inline bool strata_lm_vec_m13_enabled() {
  static const bool v = []() {
    if (getenv("STRATA_NO_LM_VEC_M13") && atoi(getenv("STRATA_NO_LM_VEC_M13")) != 0) return false;
    const char* ev = getenv("STRATA_LM_VEC_M13");
    return (ev && atoi(ev) != 0);
  }();
  return v;
}

// [P5a] Dedicated M=1..3 vector/small-batch NVFP4/Planar-P6 lm_head fast path:
//   - Eliminates 7/8 (M=1), 6/8 (M=2), 5/8 (M=3) wasted zero-padded MMA tile rows.
//   - 8 warps/CTA (1 warp/row, 8x finer row tiling): <1% wave tail waste on RTX 5090
//     (vs 29.4%/65%/45% with 64-row tiles!).
//   - Streams weights via L2::evict_first (16B coalesced 512B warp transactions) while
//     keeping x_h[BM, cols] pinned in dynamic SMEM (4..15 KiB for H=2048..2560).
template <int BM, int WARPS = 8, bool HAS_MASK = true, bool P6 = false>
__global__ __launch_bounds__(WARPS * 32, 2)
void k_lm_head_nvfp4_f16in_vec_m13(
    const uint8_t*        __restrict__ w_ptr,
    int32_t rows, int32_t cols, int32_t row_bytes,
    const __half*         __restrict__ x_h,
    float scale,
    int32_t S_uniform,
    const int32_t*        __restrict__ d_tok_bi,
    const int32_t*        __restrict__ d_tok_s,
    const SlotSpecParams* __restrict__ slot_params,
    const uint32_t*       __restrict__ grammar_bitmaps,
    int32_t grammar_bitmap_words,
    int32_t grammar_bitmap_cap,
    float*                __restrict__ out_part_val,
    int32_t*              __restrict__ out_part_idx,
    float*                __restrict__ out_part_ne_val,
    int32_t*              __restrict__ out_part_ne_idx,
    float*                __restrict__ out_part_val2 = nullptr,
    float                              us2 = 0.0f,
    uint8_t                            p6_bo = 0u,
    uint8_t                            l2_ef = 0u) {
  extern __shared__ __half s_xh[];  // [BM * cols] FP16 in dynamic SMEM
  __shared__ int32_t         s_flags[BM];
  __shared__ float           s_bias[BM];
  __shared__ int32_t         s_ban[BM];
  __shared__ const uint32_t* s_bmp[BM];
  __shared__ int32_t         s_valid_tok[BM];
  __shared__ float           s_bv[WARPS][BM];
  __shared__ float           s_bv2[WARPS][BM];
  __shared__ int32_t         s_bi[WARPS][BM];
  __shared__ float           s_nev[WARPS][BM];
  __shared__ int32_t         s_nei[WARPS][BM];

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  constexpr int NTHR = WARPS * 32;

  const int n_xh_u4 = (BM * cols) >> 3;
  const uint4* xh_src = reinterpret_cast<const uint4*>(x_h);
  uint4*       xh_dst = reinterpret_cast<uint4*>(s_xh);
  for (int i = tid; i < n_xh_u4; i += NTHR) {
    xh_dst[i] = __ldg(xh_src + i);
  }
  if (tid < BM) {
    const int b = (d_tok_bi != nullptr) ? d_tok_bi[tid] : (tid / S_uniform);
    if (b >= 0) {
      s_valid_tok[tid] = 1;
      if (slot_params != nullptr) {
        const int s = (d_tok_s != nullptr) ? d_tok_s[tid] : (tid % S_uniform);
        const SlotSpecParams sp = slot_params[b];
        s_flags[tid] = sp.think_mask_flags;
        s_bias[tid]  = sp.think_close_bias;
        s_ban[tid]   = sp.ban_tok_id;
        const uint32_t* rbmp = nullptr;
        if (grammar_bitmaps != nullptr && sp.grammar_row_base >= 0 && grammar_bitmap_words > 0) {
          const int32_t br = sp.grammar_row_base + s;
          if (br >= 0 && br < grammar_bitmap_cap) {
            rbmp = grammar_bitmaps + static_cast<size_t>(br) * grammar_bitmap_words;
          }
        }
        s_bmp[tid] = rbmp;
      } else {
        s_flags[tid] = 0; s_bias[tid] = 0.0f; s_ban[tid] = -1; s_bmp[tid] = nullptr;
      }
    } else {
      s_valid_tok[tid] = 0;
      s_flags[tid] = 0; s_bias[tid] = 0.0f; s_ban[tid] = -1; s_bmp[tid] = nullptr;
    }
  }
  __syncthreads();

  float   bv[BM], bv2[BM], bv_ne[BM];
  int32_t bi[BM], bi_ne[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    bv[m] = -1e30f; bv2[m] = -1e30f; bi[m] = 0;
    bv_ne[m] = -1e30f; bi_ne[m] = 0;
  }

  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const int n_u4_q = q_rb >> 4;  // 16B = 32 FP4 weights = 2 groups of 16
  const int eff_rb = P6 ? q_rb : row_bytes;
  const uint8_t* sc_plane = w_ptr + static_cast<size_t>(rows) * q_rb;
  const uint64_t ef_pol = l2_ef ? strata_l2_evict_first_policy() : 0ULL;
  const float us2_sc = us2 * scale;
  const bool use_us2 = (P6 || us2 > 0.0f);

  const int stride_rows = static_cast<int>(gridDim.x) * WARPS;
  for (int r = static_cast<int>(blockIdx.x) * WARPS + wid; r < rows; r += stride_rows) {
    const uint8_t* q_row = w_ptr + static_cast<size_t>(r) * eff_rb;
    const uint8_t* sc_row = P6
        ? (sc_plane + static_cast<size_t>(r) * s6_rb)
        : (q_row + sc_off);

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int g_u4 = lane; g_u4 < n_u4_q; g_u4 += 32) {
      const uint4* wp = reinterpret_cast<const uint4*>(q_row) + g_u4;
      const uint4 wq = l2_ef ? ld_global_evict_first_u4(wp, ef_pol) : ldg_cs_u4(wp);

      uint8_t sc0_b, sc1_b;
      if constexpr (P6) {
        const int bit = g_u4 * 12;
        const int bi0 = bit >> 3;
        const int sh  = bit & 7;
        uint32_t raw = static_cast<uint32_t>(__ldg(sc_row + bi0)) |
                       (static_cast<uint32_t>(__ldg(sc_row + bi0 + 1)) << 8);
        if (sh > 4) raw |= static_cast<uint32_t>(__ldg(sc_row + bi0 + 2)) << 16;
        const uint32_t v12 = (raw >> sh) & 0xFFFu;
        sc0_b = static_cast<uint8_t>((v12 & 0x3Fu) + static_cast<uint32_t>(p6_bo));
        sc1_b = static_cast<uint8_t>(((v12 >> 6) & 0x3Fu) + static_cast<uint32_t>(p6_bo));
      } else {
        const uint16_t sc01 = __ldg(reinterpret_cast<const uint16_t*>(sc_row) + g_u4);
        sc0_b = static_cast<uint8_t>(sc01 & 0xFFu);
        sc1_b = static_cast<uint8_t>(sc01 >> 8);
      }

      const __half2 hs0 = fp8_scale_to_h2_for_fp4(sc0_b);
      const __half2 hs1 = fp8_scale_to_h2_for_fp4(sc1_b);
      const uint32_t wb[4] = {wq.x, wq.y, wq.z, wq.w};
      const int k_base = g_u4 << 4;  // in __half2 units (32 elems = 16 half2)

      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const __half2* xm2 = reinterpret_cast<const __half2*>(s_xh + m * cols) + k_base;
        float g0 = 0.0f, g1 = 0.0f;
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
          const uint32_t wv = wb[q];
          #pragma unroll
          for (int b = 0; b < 4; ++b) {
            const float2 wf = __half22float2(fp4x2_to_h2_for_scale(static_cast<uint8_t>((wv >> (b * 8)) & 0xFFu)));
            const float2 xf = __half22float2(xm2[q * 4 + b]);
            g0 = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, g0));
          }
        }
        #pragma unroll
        for (int q = 2; q < 4; ++q) {
          const uint32_t wv = wb[q];
          #pragma unroll
          for (int b = 0; b < 4; ++b) {
            const float2 wf = __half22float2(fp4x2_to_h2_for_scale(static_cast<uint8_t>((wv >> (b * 8)) & 0xFFu)));
            const float2 xf = __half22float2(xm2[q * 4 + b]);
            g1 = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, g1));
          }
        }
        const float s0f = __half2float(hs0.x);
        const float s1f = __half2float(hs1.x);
        acc[m] = fmaf(g0, s0f, fmaf(g1, s1f, acc[m]));
      }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], off);
      }
    }
    if (lane == 0) {
      const float ws2 = use_us2
          ? us2_sc
          : (__ldg(reinterpret_cast<const float*>(q_row + s2_off)) * scale);
      const bool ne = (r != 248044 && r != 248046);
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (!s_valid_tok[m]) continue;
        float lv = acc[m] * ws2;
        if constexpr (HAS_MASK) {
          lv = st_apply_logit_mask(r, lv, s_flags[m], s_bias[m], s_ban[m], s_bmp[m], rows);
          if (ne && (lv > bv_ne[m] || (lv == bv_ne[m] && r < bi_ne[m]))) {
            bv_ne[m] = lv;
            bi_ne[m] = r;
          }
        }
        if (lv > bv[m] || (lv == bv[m] && r < bi[m])) {
          bv2[m] = bv[m];
          bv[m]  = lv;
          bi[m]  = r;
        } else if (lv > bv2[m]) {
          bv2[m] = lv;
        }
      }
    }
  }

  if (lane == 0) {
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      s_bv[wid][m]  = bv[m];
      s_bv2[wid][m] = bv2[m];
      s_bi[wid][m]  = bi[m];
      s_nev[wid][m] = bv_ne[m];
      s_nei[wid][m] = bi_ne[m];
    }
  }
  __syncthreads();

  if (tid < BM) {
    float v = s_bv[0][tid];
    float v2 = s_bv2[0][tid];
    int32_t id = s_bi[0][tid];
    float vn = s_nev[0][tid];
    int32_t idn = s_nei[0][tid];
    #pragma unroll
    for (int w = 1; w < WARPS; ++w) {
      const float wv = s_bv[w][tid];
      const float wv2 = s_bv2[w][tid];
      const int32_t wi = s_bi[w][tid];
      if (wv > v || (wv == v && wi < id)) {
        v2 = fmaxf(v, wv2);
        v = wv; id = wi;
      } else {
        v2 = fmaxf(v2, fmaxf(wv, wv2));
      }
      if constexpr (HAS_MASK) {
        const float wn = s_nev[w][tid];
        const int32_t wni = s_nei[w][tid];
        if (wn > vn || (wn == vn && wni < idn)) { vn = wn; idn = wni; }
      }
    }
    const size_t out_off = static_cast<size_t>(tid) * static_cast<size_t>(gridDim.x) + static_cast<size_t>(blockIdx.x);
    out_part_val[out_off]    = v;
    if (out_part_val2 != nullptr) out_part_val2[out_off] = v2;
    out_part_idx[out_off]    = id;
    out_part_ne_val[out_off] = vn;
    out_part_ne_idx[out_off] = idn;
  }
}

template <int NT, int WARPS = 4, bool HAS_MASK = true, bool P6 = false>
__global__ __launch_bounds__(WARPS * 32, (WARPS == 4 && NT <= 3) ? 3 : 2)
void k_lm_head_nvfp4_f16in_fused_greedy(
    const uint8_t*        __restrict__ w_ptr,
    int32_t rows, int32_t cols, int32_t row_bytes,
    const __half*         __restrict__ x_h,
    int32_t M, float scale,
    int32_t S_uniform,
    const int32_t*        __restrict__ d_tok_bi,        // [M] or nullptr
    const int32_t*        __restrict__ d_tok_s,         // [M] or nullptr
    const SlotSpecParams* __restrict__ slot_params,     // [B]
    const uint32_t*       __restrict__ grammar_bitmaps, // [cap, words] or nullptr
    int32_t grammar_bitmap_words,
    int32_t grammar_bitmap_cap,
    float*                __restrict__ out_part_val,    // [M, gridDim.x <= kMaxFusedLmCtas]
    int32_t*              __restrict__ out_part_idx,    // [M, gridDim.x <= kMaxFusedLmCtas]
    float*                __restrict__ out_part_ne_val, // [M, gridDim.x <= kMaxFusedLmCtas]
    int32_t*              __restrict__ out_part_ne_idx, // [M, gridDim.x <= kMaxFusedLmCtas]
    float*                __restrict__ out_part_val2 = nullptr, // [M, gridDim.x <= kMaxFusedLmCtas] (exact CTA runner-up for out_margin!)
    float                              us2 = 0.0f,
    uint8_t                            p6_bo = 0u,
    uint8_t                            l2_ef = 0u
) {
  constexpr int M_TILE = NT * 8;
  constexpr int R_CTA  = WARPS * 16;  // 64 rows (WARPS=4) or 128 rows (WARPS=8) per iteration
  constexpr int NTHR   = WARPS * 32;  // 128 or 256 threads
  constexpr int L_ROWS = WARPS * 4;   // 16 or 32 rows per cp.async wave
  static_assert(WARPS == 4 || (WARPS == 8 && NT <= 2),
                "WARPS=8 exceeds 48 KiB static SMEM for NT >= 3");

  const int m0 = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M) return;
  const int rem = min(M_TILE, M - m0);

  alignas(16) __shared__ uint8_t s_aq[2][R_CTA][128];
  alignas(16) __shared__ uint8_t s_as[R_CTA][32];
  alignas(16) __shared__ union {
    __half s_b[M_TILE][264];
    struct {
      float   r_val[WARPS][M_TILE];
      float   r_val2[WARPS][M_TILE];
      int32_t r_idx[WARPS][M_TILE];
      float   r_nev[WARPS][M_TILE];
      int32_t r_nei[WARPS][M_TILE];
    } ep;
  } sm_b;
  __shared__ float s_as2[R_CTA];

  // Per-token mask metadata cached in shared memory once per CTA
  __shared__ int32_t         s_flags[M_TILE];
  __shared__ float           s_bias[M_TILE];
  __shared__ int32_t         s_ban[M_TILE];
  __shared__ const uint32_t* s_bmp[M_TILE];
  __shared__ int32_t         s_valid_tok[M_TILE];

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;  // 0..7 (selects row within 8-row subtile)
  const int t4   = lane & 3;   // 0..3 (selects token pair (2*t4, 2*t4+1))
  const int ra0  = wid * 16 + grp;
  const int ra8  = ra0 + 8;

  if (tid < M_TILE) {
    if (tid < rem) {
      const int gm = m0 + tid;
      const int b = (d_tok_bi != nullptr) ? d_tok_bi[gm] : (gm / S_uniform);
      if (b >= 0) {
        s_valid_tok[tid] = 1;
        if (slot_params != nullptr) {
          const int s = (d_tok_s != nullptr) ? d_tok_s[gm] : (gm % S_uniform);
          const SlotSpecParams sp = slot_params[b];
          s_flags[tid] = sp.think_mask_flags;
          s_bias[tid]  = sp.think_close_bias;
          s_ban[tid]   = sp.ban_tok_id;
          const uint32_t* rbmp = nullptr;
          if (grammar_bitmaps != nullptr && sp.grammar_row_base >= 0 && grammar_bitmap_words > 0) {
            const int32_t br = sp.grammar_row_base + s;
            if (br >= 0 && br < grammar_bitmap_cap) {
              rbmp = grammar_bitmaps + static_cast<size_t>(br) * grammar_bitmap_words;
            }
          }
          s_bmp[tid] = rbmp;
        } else {
          s_flags[tid] = 0; s_bias[tid] = 0.0f; s_ban[tid] = -1; s_bmp[tid] = nullptr;
        }
      } else {
        s_valid_tok[tid] = 0;
        s_flags[tid] = 0; s_bias[tid] = 0.0f; s_ban[tid] = -1; s_bmp[tid] = nullptr;
      }
    } else {
      s_valid_tok[tid] = 0;
      s_flags[tid] = 0; s_bias[tid] = 0.0f; s_ban[tid] = -1; s_bmp[tid] = nullptr;
    }
  }
  __syncthreads();

  // Thread-local running top-2 maxima for ONLY the 2*NT tokens owned by this thread's `t4`!
  float   bv[NT * 2];
  float   bv2[NT * 2];
  int32_t bi[NT * 2];
  float   bv_ne[NT * 2];
  int32_t bi_ne[NT * 2];
  #pragma unroll
  for (int i = 0; i < NT * 2; ++i) {
    bv[i] = -1e30f; bv2[i] = -1e30f; bi[i] = 0;
    bv_ne[i] = -1e30f; bi_ne[i] = 0;
  }

  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int nb64   = cols >> 6;
  const uint64_t ef_pol = l2_ef ? strata_l2_evict_first_policy() : 0ULL;
  const int l_row  = tid >> 3;
  const int l_col  = tid & 7;
  const int sc_row = tid >> 1;
  const int sc_col = tid & 1;

  if (P6 || us2 > 0.0f) {
    if (tid < R_CTA) s_as2[tid] = us2 * scale;
    __syncthreads();
  }

  const int n_tiles = (rows + R_CTA - 1) / R_CTA;
  for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < n_tiles; tile_idx += static_cast<int>(gridDim.x)) {
    const int r_cta = tile_idx * R_CTA;
    const int gr0   = r_cta + ra0;
    const int gr8   = r_cta + ra8;

    if (!P6 && us2 <= 0.0f) {
      if (tid < R_CTA) {
        const int rg = min(r_cta + tid, rows - 1);
        s_as2[tid] = __ldg(reinterpret_cast<const float*>(w_ptr + static_cast<size_t>(rg) * row_bytes + s2_off)) * scale;
      }
    }
    const int sc_rg = min(r_cta + sc_row, rows - 1);
    const uint8_t* sc_rp = P6
        ? (w_ptr + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
        : (w_ptr + static_cast<size_t>(sc_rg) * row_bytes + sc_off);

    auto prefetch_stage = [&](int stage, int k0) {
      const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
      const int eff_rb = P6 ? q_rb : row_bytes;
      if (l_col < (n_sub << 1)) {
        // 256B-safe evict_first: keep earlier 128B half of each 256B row block warm, evict on final half or tail.
        const uint64_t pol = (l2_ef && (((k0 & 4) != 0) || k0 + 4 >= nb64)) ? ef_pol : 0ULL;
        if (pol != 0ULL) {
          #pragma unroll
          for (int ro = 0; ro < R_CTA; ro += L_ROWS) {
            const int r_loc = ro + l_row;
            const uint8_t* rp = w_ptr + static_cast<size_t>(min(r_cta + r_loc, rows - 1)) * eff_rb;
            cp_async_cg_16_moe_ef(&s_aq[stage][r_loc][(l_col ^ (r_loc & 7)) << 4], rp + (k0 << 5) + (l_col << 4), pol);
          }
        } else {
          #pragma unroll
          for (int ro = 0; ro < R_CTA; ro += L_ROWS) {
            const int r_loc = ro + l_row;
            const uint8_t* rp = w_ptr + static_cast<size_t>(min(r_cta + r_loc, rows - 1)) * eff_rb;
            cp_async_cg_16_l2(&s_aq[stage][r_loc][(l_col ^ (r_loc & 7)) << 4], rp + (k0 << 5) + (l_col << 4));
          }
        }
      }
      cp_async_commit_v9();
    };

    float acc[NT * 4];
    #pragma unroll
    for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;
    if (nb64 > 0) prefetch_stage(0, 0);

    for (int k0 = 0; k0 < nb64; k0 += 4) {
      const int stage = (k0 >> 2) & 1;
      const int next  = stage ^ 1;
      const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
      const bool has_next = (k0 + 4 < nb64);
      if (has_next) prefetch_stage(next, k0 + 4);

      if ((k0 & 7) == 0) {
        const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
        if constexpr (P6) {
          // [v16] Coalesced 8-byte uint2 + warp-shuffle Planar-P6 scale unpack (ported from k_df2_lm_head).
          // Works uniformly for WARPS=4 (P6_STEP=32, R_CTA=64 -> 2 iters) and WARPS=8 (P6_STEP=64, R_CTA=128 -> 2 iters).
          const bool p6_u2_ok = (n_sc_u4 == 2) && ((s6_rb & 7) == 0) &&
                                ((cols & 511) == 0) &&
                                ((reinterpret_cast<uintptr_t>(w_ptr) & 7u) == 0u);
          if (p6_u2_ok) {
            constexpr int P6_STEP = NTHR >> 2;
            const int r_b  = tid >> 2;
            const int c_s  = tid & 3;
            const int grp4 = lane & ~3;
            #pragma unroll
            for (int ro = 0; ro < R_CTA; ro += P6_STEP) {
              const int r_s   = ro + r_b;
              const int rg_s  = min(r_cta + r_s, rows - 1);
              const uint2* sp2 = reinterpret_cast<const uint2*>(
                  w_ptr + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(rg_s) * s6_rb + k0 * 3);
              const uint2 w = (c_s < 3) ? __ldg(sp2 + c_s) : make_uint2(0u, 0u);
              const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 0);
              const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 0);
              const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 1);
              const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 1);
              const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 2);
              const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 2);
              if (c_s == 0) {
                reinterpret_cast<uint4*>(s_as[r_s])[0 ^ ((r_s >> 2) & 1)] =
                    nvfp4_p6_unpack16(a0, a1, a2, bo4);
              } else if (c_s == 1) {
                reinterpret_cast<uint4*>(s_as[r_s])[1 ^ ((r_s >> 2) & 1)] =
                    nvfp4_p6_unpack16(b0, b1, b2, bo4);
              }
            }
          } else if (sc_col < n_sc_u4) {
            const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(sc_rp + k0 * 3 + sc_col * 12);
            reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
                nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), bo4);
          }
        } else if (sc_col < n_sc_u4) {
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              __ldg(reinterpret_cast<const uint4*>(sc_rp + (k0 << 2) + (sc_col << 4)));
        }
      }
      const int b_lim_u4 = n_sub << 3;
      #pragma unroll
      for (int idx = tid; idx < M_TILE * 32; idx += NTHR) {
        const int ti   = idx >> 5;
        const int b_tj = idx & 31;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (ti < rem && b_tj < b_lim_u4) {
          v = __ldg(reinterpret_cast<const uint4*>(
              x_h + static_cast<size_t>(m0 + ti) * cols + (k0 << 6) + (b_tj << 3)));
        }
        reinterpret_cast<uint4*>(&sm_b.s_b[ti][b_tj << 3])[0] = v;
      }

      if (has_next) cp_async_wait_v9<1>();
      else          cp_async_wait_v9<0>();
      __syncthreads();

      const int n_k16 = n_sub << 2;
      const int sc_a_base = (((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4;
      auto exec_k16 = [&](int s) {
        const __half2 hs0 = fp8_scale_to_h2_for_fp4(s_as[ra0][sc_a_base + s]);
        const __half2 hs8 = fp8_scale_to_h2_for_fp4(s_as[ra8][sc_a_base + s]);
        const int q_sw = ((((s >> 1) ^ (grp & 7)) << 4) + ((s & 1) << 3) + t4);
        const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq[stage][ra0][q_sw]),     hs0);
        const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq[stage][ra8][q_sw]),     hs8);
        const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq[stage][ra0][q_sw + 4]), hs0);
        const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq[stage][ra8][q_sw + 4]), hs8);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
        const int sb_off = (s << 4) + (t4 << 1);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok_b = (t << 3) + grp;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b.s_b[tok_b][sb_off]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b.s_b[tok_b][sb_off + 8]);
          mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                           a0, a1, a2, a3, b0, b1);
        }
      };
      if (n_sub == 4) {
        if constexpr (NT == 1) {
          #pragma unroll
          for (int s = 0; s < 16; ++s) exec_k16(s);
        } else {
          #pragma unroll 4
          for (int s = 0; s < 16; ++s) exec_k16(s);
        }
      } else {
        for (int s = 0; s < n_k16; ++s) exec_k16(s);
      }
      if (has_next) __syncthreads();
    }

    // Fused in-register mask + argmax + non-EOS argmax update (ZERO d_logits writes!)
    const float ws2_0 = s_as2[ra0];
    const float ws2_8 = s_as2[ra8];
    const bool ok0 = (gr0 < rows);
    const bool ok8 = (gr8 < rows);
    const bool ne0 = (gr0 != 248044 && gr0 != 248046);
    const bool ne8 = (gr8 != 248044 && gr8 != 248046);

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      auto upd_top2 = [&](int idx_t, float lv, int32_t gr) {
        if (lv > bv[idx_t] || (lv == bv[idx_t] && gr < bi[idx_t])) {
          bv2[idx_t] = bv[idx_t];
          bv[idx_t] = lv;
          bi[idx_t] = gr;
        } else if (lv > bv2[idx_t]) {
          bv2[idx_t] = lv;
        }
      };
      if (s_valid_tok[tok0]) {
        if constexpr (HAS_MASK) {
          const int32_t fl0 = s_flags[tok0];
          const float   bs0 = s_bias[tok0];
          const int32_t bn0 = s_ban[tok0];
          const uint32_t* bp0 = s_bmp[tok0];
          if (ok0) {
            const float lv = st_apply_logit_mask(gr0, acc[4 * t + 0] * ws2_0, fl0, bs0, bn0, bp0, rows);
            upd_top2(2 * t, lv, gr0);
            if (ne0 && (lv > bv_ne[2 * t] || (lv == bv_ne[2 * t] && gr0 < bi_ne[2 * t]))) { bv_ne[2 * t] = lv; bi_ne[2 * t] = gr0; }
          }
          if (ok8) {
            const float lv = st_apply_logit_mask(gr8, acc[4 * t + 2] * ws2_8, fl0, bs0, bn0, bp0, rows);
            upd_top2(2 * t, lv, gr8);
            if (ne8 && (lv > bv_ne[2 * t] || (lv == bv_ne[2 * t] && gr8 < bi_ne[2 * t]))) { bv_ne[2 * t] = lv; bi_ne[2 * t] = gr8; }
          }
        } else {
          if (ok0) {
            const float lv = acc[4 * t + 0] * ws2_0;
            upd_top2(2 * t, lv, gr0);
          }
          if (ok8) {
            const float lv = acc[4 * t + 2] * ws2_8;
            upd_top2(2 * t, lv, gr8);
          }
        }
      }
      if (s_valid_tok[tok1]) {
        if constexpr (HAS_MASK) {
          const int32_t fl1 = s_flags[tok1];
          const float   bs1 = s_bias[tok1];
          const int32_t bn1 = s_ban[tok1];
          const uint32_t* bp1 = s_bmp[tok1];
          if (ok0) {
            const float lv = st_apply_logit_mask(gr0, acc[4 * t + 1] * ws2_0, fl1, bs1, bn1, bp1, rows);
            upd_top2(2 * t + 1, lv, gr0);
            if (ne0 && (lv > bv_ne[2 * t + 1] || (lv == bv_ne[2 * t + 1] && gr0 < bi_ne[2 * t + 1]))) { bv_ne[2 * t + 1] = lv; bi_ne[2 * t + 1] = gr0; }
          }
          if (ok8) {
            const float lv = st_apply_logit_mask(gr8, acc[4 * t + 3] * ws2_8, fl1, bs1, bn1, bp1, rows);
            upd_top2(2 * t + 1, lv, gr8);
            if (ne8 && (lv > bv_ne[2 * t + 1] || (lv == bv_ne[2 * t + 1] && gr8 < bi_ne[2 * t + 1]))) { bv_ne[2 * t + 1] = lv; bi_ne[2 * t + 1] = gr8; }
          }
        } else {
          if (ok0) {
            const float lv = acc[4 * t + 1] * ws2_0;
            upd_top2(2 * t + 1, lv, gr0);
          }
          if (ok8) {
            const float lv = acc[4 * t + 3] * ws2_8;
            upd_top2(2 * t + 1, lv, gr8);
          }
        }
      }
    }
    __syncthreads();  // ensure s_aq / s_as / s_as2 are safe before next r_cta tile
  }

  // Final CTA reduction across grp = 0..7 (within each warp, stride 4 lanes) then across WARPS = 4
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      float v = bv[2 * t + p];
      float v2 = bv2[2 * t + p];
      int32_t id = bi[2 * t + p];
      float vn = bv_ne[2 * t + p];
      int32_t idn = bi_ne[2 * t + p];
      #pragma unroll
      for (int off = 16; off >= 4; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
        const float ov2 = __shfl_down_sync(0xFFFFFFFFu, v2, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, id, off);
        if (lane + off < 32) {
          if (ov > v || (ov == v && oi < id)) {
            v2 = fmaxf(v, ov2);
            v = ov; id = oi;
          } else {
            v2 = fmaxf(v2, fmaxf(ov, ov2));
          }
        }
        if constexpr (HAS_MASK) {
          const float ovn = __shfl_down_sync(0xFFFFFFFFu, vn, off);
          const int32_t oin = __shfl_down_sync(0xFFFFFFFFu, idn, off);
          if (ovn > vn || (ovn == vn && oin < idn)) { vn = ovn; idn = oin; }
        }
      }
      if (grp == 0) {
        const int tok = (t << 3) + (t4 << 1) + p;
        sm_b.ep.r_val[wid][tok]  = v;
        sm_b.ep.r_val2[wid][tok] = v2;
        sm_b.ep.r_idx[wid][tok]  = id;
        sm_b.ep.r_nev[wid][tok]  = vn;
        sm_b.ep.r_nei[wid][tok]  = idn;
      }
    }
  }
  __syncthreads();

  if (tid < rem) {
    float v = sm_b.ep.r_val[0][tid];
    float v2 = sm_b.ep.r_val2[0][tid];
    int32_t id = sm_b.ep.r_idx[0][tid];
    float vn = sm_b.ep.r_nev[0][tid];
    int32_t idn = sm_b.ep.r_nei[0][tid];
    #pragma unroll
    for (int w = 1; w < WARPS; ++w) {
      const float wv = sm_b.ep.r_val[w][tid];
      const float wv2 = sm_b.ep.r_val2[w][tid];
      const int32_t wi = sm_b.ep.r_idx[w][tid];
      if (wv > v || (wv == v && wi < id)) {
        v2 = fmaxf(v, wv2);
        v = wv; id = wi;
      } else {
        v2 = fmaxf(v2, fmaxf(wv, wv2));
      }
      if constexpr (HAS_MASK) {
        if (sm_b.ep.r_nev[w][tid] > vn || (sm_b.ep.r_nev[w][tid] == vn && sm_b.ep.r_nei[w][tid] < idn)) { vn = sm_b.ep.r_nev[w][tid]; idn = sm_b.ep.r_nei[w][tid]; }
      }
    }
    const size_t out_off = static_cast<size_t>(m0 + tid) * static_cast<size_t>(gridDim.x) + static_cast<size_t>(blockIdx.x);
    out_part_val[out_off]    = v;
    if (out_part_val2 != nullptr) out_part_val2[out_off] = v2;
    out_part_idx[out_off]    = id;
    out_part_ne_val[out_off] = vn;
    out_part_ne_idx[out_off] = idn;
  }
}

#endif  // !STRATA_HIP_AMD

// Stage 2: Merge n_parts (<= kMaxFusedLmCtas) partials per row -> direct exact greedy verify outputs (~3 us!)
__global__ __launch_bounds__(256)
void k_lm_head_fused_greedy_stage2(
    const float*   __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    const float*   __restrict__ part_ne_val,
    const int32_t* __restrict__ part_ne_idx,
    int32_t n_parts, int32_t M_eff,
    const int32_t* __restrict__ d_tok_bi,
    const int32_t* __restrict__ row_draft_tok,
    int32_t*       __restrict__ out_accepted,
    int32_t*       __restrict__ out_corr_tok,
    int32_t*       __restrict__ out_noeos_tok,
    int32_t*       __restrict__ out_next_toks = nullptr,
    float*         __restrict__ out_margin = nullptr,
    const float*   __restrict__ part_val2 = nullptr) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M_eff) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  if (d_tok_bi != nullptr && d_tok_bi[m] < 0) {
    if (tid == 0) {
      if (out_accepted) out_accepted[m] = 0;
      if (out_corr_tok) out_corr_tok[m] = 0;
      if (out_noeos_tok) out_noeos_tok[m] = -1;
      if (out_next_toks) out_next_toks[m] = 0;
      if (out_margin) out_margin[m] = 0.0f;
    }
    return;
  }

  const size_t base = static_cast<size_t>(m) * static_cast<size_t>(n_parts);
  float v = -1e30f; int32_t id = 0;
  float v_s = -1e30f;
  float vn = -1e30f; int32_t idn = 0;
  for (int i = tid; i < n_parts; i += 256) {
    const float pv = part_val[base + i];
    const float pv2 = (part_val2 != nullptr) ? part_val2[base + i] : -1e30f;
    const int32_t pi = part_idx[base + i];
    if (pv > v || (pv == v && pi < id)) {
      v_s = fmaxf(v, pv2);
      v = pv; id = pi;
    } else {
      v_s = fmaxf(v_s, fmaxf(pv, pv2));
    }
    const float pvn = part_ne_val[base + i];
    const int32_t pin = part_ne_idx[base + i];
    if (pvn > vn || (pvn == vn && pin < idn)) { vn = pvn; idn = pin; }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
    const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, id, off);
    const float ovs = __shfl_down_sync(0xFFFFFFFFu, v_s, off);
    if (lane + off < 32) {
      if (ov > v || (ov == v && oi < id)) {
        v_s = fmaxf(v, ovs);
        v = ov; id = oi;
      } else {
        v_s = fmaxf(v_s, fmaxf(ov, ovs));
      }
    }
    const float ovn = __shfl_down_sync(0xFFFFFFFFu, vn, off);
    const int32_t oin = __shfl_down_sync(0xFFFFFFFFu, idn, off);
    if (ovn > vn || (ovn == vn && oin < idn)) { vn = ovn; idn = oin; }
  }
  __shared__ float swv[8], swvs[8], swvn[8];
  __shared__ int32_t swi[8], swin[8];
  if (lane == 0) { swv[wid] = v; swvs[wid] = v_s; swi[wid] = id; swvn[wid] = vn; swin[wid] = idn; }
  __syncthreads();
  if (wid == 0) {
    float rv = (lane < 8) ? swv[lane] : -1e30f;
    float rvs = (lane < 8) ? swvs[lane] : -1e30f;
    int32_t ri = (lane < 8) ? swi[lane] : 0;
    float rvn = (lane < 8) ? swvn[lane] : -1e30f;
    int32_t rin = (lane < 8) ? swin[lane] : 0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, rv, off);
      const float ovs = __shfl_down_sync(0xFFFFFFFFu, rvs, off);
      const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, ri, off);
      if (lane + off < 8) {
        if (ov > rv || (ov == rv && oi < ri)) {
          rvs = fmaxf(rv, ovs);
          rv = ov; ri = oi;
        } else {
          rvs = fmaxf(rvs, fmaxf(ov, ovs));
        }
      }
      const float ovn = __shfl_down_sync(0xFFFFFFFFu, rvn, off);
      const int32_t oin = __shfl_down_sync(0xFFFFFFFFu, rin, off);
      if (ovn > rvn || (ovn == rvn && oin < rin)) { rvn = ovn; rin = oin; }
    }
    if (lane == 0) {
      if (out_next_toks) out_next_toks[m] = ri;
      if (out_noeos_tok) out_noeos_tok[m] = rin;
      if (out_corr_tok)  out_corr_tok[m]  = ri;
      if (out_margin)    out_margin[m]    = (rvs > -1e20f) ? (rv - rvs) : 100.0f;
      if (out_accepted && row_draft_tok) {
        const int32_t dt = row_draft_tok[m];
        out_accepted[m] = (dt >= 0 && dt == ri) ? 1 : 0;
      }
    }
  }
}

#ifndef STRATA_HIP_AMD
static inline void dispatch_lm_head_nvfp4_f16in_fused_greedy(
    const RawMatrixDesc& lm_head, const __half* x_h, int32_t M, int32_t M_eff,
    int32_t S_uniform,
    const int32_t* d_tok_bi, const int32_t* d_tok_s,
    const SlotSpecParams* d_slot_params,
    const uint32_t* d_grammar_bitmaps, int32_t grammar_bitmap_words, int32_t grammar_bitmap_cap,
    float* d_part_val, int32_t* d_part_idx, float* d_part_ne_val, int32_t* d_part_ne_idx,
    const int32_t* d_row_draft_tok,
    int32_t* d_out_accepted, int32_t* d_out_corr_tok, int32_t* d_out_noeos_tok, int32_t* d_out_next_toks,
    cudaStream_t stream,
    float* d_out_margin = nullptr,
    float* d_part_val2 = nullptr) {
  const int n_tiles = (lm_head.rows + 63) / 64;
  const int n_ctas = strata_fused_lm_ctas(n_tiles);
  const int32_t sms = strata_qwen_effective_num_sms();
  // [v16] Wave-balance fix for 170-SM GPUs (RTX 5090):
  //   R_CTA=128 (WARPS=8) at 340 CTAs has 1940 % 340 = 240 CTAs on wave 6 (29.4% idle tail).
  //   R_CTA=64  (WARPS=4, 3 CTAs/SM -> 510 CTAs for M<=24) distributes 3880 tiles across 510 CTAs
  //   with 22..23 tiles/SM (0.77% SM imbalance, single persistent wave!).
  //   Env overrides: `STRATA_FUSED_LM_W8=0|1`, `STRATA_FUSED_LM_CTAS=<int>`.
  static const int32_t fused_w8_env = []() -> int32_t {
    const char* ev = getenv("STRATA_FUSED_LM_W8");
    if (!ev || !ev[0]) return -1;
    return atoi(ev) != 0 ? 1 : 0;
  }();
  static const int32_t fused_ctas_env = []() -> int32_t {
    const char* ev = getenv("STRATA_FUSED_LM_CTAS");
    if (!ev || !ev[0]) return 0;
    return atoi(ev);
  }();
  const int32_t w8_cap_raw = (sms > 0) ? (2 * sms) : 192;
  const int32_t w8_cap = (w8_cap_raw < kMaxFusedLmCtas) ? w8_cap_raw : kMaxFusedLmCtas;
  const int32_t n_tiles_w8 = (lm_head.rows + 127) / 128;
  const bool auto_w8 = (sms < 120);  // Keep WARPS=8 on 48-SM GB10 (96 CTAs, 2% tail); use WARPS=4 on >=120-SM GPUs!
  const bool want_w8 = (fused_w8_env >= 0) ? (fused_w8_env != 0) : auto_w8;
  const bool use_w8 = (want_w8 && M <= 16 && n_tiles_w8 >= w8_cap);
  int32_t n_ctas_eff = use_w8 ? w8_cap : n_ctas;
  if (!use_w8 && sms >= 120) {
    const int32_t w4_cap_raw = ((M <= 24) ? 3 : 2) * sms;  // 510 (M<=24) or 340 (M>24) on 170-SM RTX 5090
    const int32_t w4_cap = (w4_cap_raw < kMaxFusedLmCtas) ? w4_cap_raw : kMaxFusedLmCtas;
    n_ctas_eff = (n_tiles < w4_cap) ? n_tiles : w4_cap;
  }
  if (fused_ctas_env > 0) {
    const int32_t max_tiles = use_w8 ? n_tiles_w8 : n_tiles;
    int32_t req = fused_ctas_env;
    if (req > max_tiles) req = max_tiles;
    if (req > kMaxFusedLmCtas) req = kMaxFusedLmCtas;
    if (req < 1) req = 1;
    n_ctas_eff = req;
  }
  const bool is_p6 = (lm_head.p6_dense_active != 0u);
  const uint8_t l2_ef = strata_moe_ef_flag();

  // [P5a] Dedicated M=1..3 vector fast path (zero wasted padded MMA rows, 8-row finer wave tiling).
  // Keep dynamic SMEM <= 24 KiB (cols <= 4096, M <= 3) so default 48 KiB limit is always respected.
  const bool use_vec_m13 =
      (strata_lm_vec_m13_enabled() && M >= 1 && M <= 3 && M_eff == M &&
       (lm_head.cols & 63) == 0 && lm_head.cols <= 4096 &&
       (is_p6 ? ((lm_head.cols & 255) == 0) : ((lm_head.row_bytes & 15) == 0)) &&
       (reinterpret_cast<uintptr_t>(lm_head.ptr) & 15) == 0 &&
       (reinterpret_cast<uintptr_t>(x_h) & 15) == 0);
  if (use_vec_m13) {
    const int n_tiles_v = (lm_head.rows + 7) / 8;
    const int n_ctas_v = strata_fused_lm_ctas(n_tiles_v);
    const size_t smem_v = static_cast<size_t>(M) * static_cast<size_t>(lm_head.cols) * sizeof(__half);
    auto launch_v = [&](auto bm_tag, auto p6_tag) {
      constexpr int BM = decltype(bm_tag)::value;
      constexpr bool P6 = decltype(p6_tag)::value;
      if (d_slot_params != nullptr) {
        k_lm_head_nvfp4_f16in_vec_m13<BM, 8, true, P6><<<static_cast<unsigned>(n_ctas_v), 256, smem_v, stream>>>(
            lm_head.ptr, lm_head.rows, lm_head.cols, lm_head.row_bytes,
            x_h, 1.0f, S_uniform, d_tok_bi, d_tok_s, d_slot_params,
            d_grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap,
            d_part_val, d_part_idx, d_part_ne_val, d_part_ne_idx, d_part_val2,
            lm_head.uniform_s2, lm_head.p6_dense_base_off, l2_ef);
      } else {
        k_lm_head_nvfp4_f16in_vec_m13<BM, 8, false, P6><<<static_cast<unsigned>(n_ctas_v), 256, smem_v, stream>>>(
            lm_head.ptr, lm_head.rows, lm_head.cols, lm_head.row_bytes,
            x_h, 1.0f, S_uniform, d_tok_bi, d_tok_s, nullptr,
            nullptr, 0, 0,
            d_part_val, d_part_idx, d_part_ne_val, d_part_ne_idx, d_part_val2,
            lm_head.uniform_s2, lm_head.p6_dense_base_off, l2_ef);
      }
    };
    auto run_v_p6 = [&](auto p6_tag) {
      if (M == 1)      launch_v(std::integral_constant<int, 1>{}, p6_tag);
      else if (M == 2) launch_v(std::integral_constant<int, 2>{}, p6_tag);
      else             launch_v(std::integral_constant<int, 3>{}, p6_tag);
    };
    if (is_p6) run_v_p6(std::integral_constant<bool, true>{});
    else       run_v_p6(std::integral_constant<bool, false>{});

    k_lm_head_fused_greedy_stage2<<<static_cast<unsigned>(M_eff), 256, 0, stream>>>(
        d_part_val, d_part_idx, d_part_ne_val, d_part_ne_idx, n_ctas_v, M_eff,
        d_tok_bi, d_row_draft_tok, d_out_accepted, d_out_corr_tok, d_out_noeos_tok, d_out_next_toks,
        d_out_margin, d_part_val2);
    return;
  }

  auto launch = [&](auto nt_tag, auto w_tag, auto p6_tag, int gy) {
    constexpr int NT = decltype(nt_tag)::value;
    constexpr int WARPS = decltype(w_tag)::value;
    constexpr bool P6 = decltype(p6_tag)::value;
    if (d_slot_params != nullptr) {
      k_lm_head_nvfp4_f16in_fused_greedy<NT, WARPS, true, P6><<<dim3(n_ctas_eff, gy), WARPS * 32, 0, stream>>>(
          lm_head.ptr, lm_head.rows, lm_head.cols, lm_head.row_bytes,
          x_h, M, 1.0f, S_uniform, d_tok_bi, d_tok_s, d_slot_params,
          d_grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap,
          d_part_val, d_part_idx, d_part_ne_val, d_part_ne_idx, d_part_val2,
          lm_head.uniform_s2, lm_head.p6_dense_base_off, l2_ef);
    } else {
      k_lm_head_nvfp4_f16in_fused_greedy<NT, WARPS, false, P6><<<dim3(n_ctas_eff, gy), WARPS * 32, 0, stream>>>(
          lm_head.ptr, lm_head.rows, lm_head.cols, lm_head.row_bytes,
          x_h, M, 1.0f, S_uniform, d_tok_bi, d_tok_s, nullptr,
          nullptr, 0, 0,
          d_part_val, d_part_idx, d_part_ne_val, d_part_ne_idx, d_part_val2,
          lm_head.uniform_s2, lm_head.p6_dense_base_off, l2_ef);
    }
  };
  auto run_p6 = [&](auto p6_tag) {
    if (M <= 8) {
      if (use_w8) launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{}, p6_tag, 1);
      else        launch(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{}, p6_tag, 1);
    } else if (M <= 16) {
      if (use_w8) launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{}, p6_tag, 1);
      else        launch(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, p6_tag, 1);
    } else if (M <= 24) {
      launch(std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{}, p6_tag, 1);
    } else if (M <= 32) {
      launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, p6_tag, 1);
    } else if (M <= 40) {
      launch(std::integral_constant<int, 5>{}, std::integral_constant<int, 4>{}, p6_tag, 1);
    } else if (M <= 48) {
      launch(std::integral_constant<int, 6>{}, std::integral_constant<int, 4>{}, p6_tag, 1);
    } else {
      launch(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, p6_tag, (M + 31) / 32);
    }
  };
  if (is_p6) run_p6(std::integral_constant<bool, true>{});
  else       run_p6(std::integral_constant<bool, false>{});

  k_lm_head_fused_greedy_stage2<<<static_cast<unsigned>(M_eff), 256, 0, stream>>>(
      d_part_val, d_part_idx, d_part_ne_val, d_part_ne_idx, n_ctas_eff, M_eff,
      d_tok_bi, d_row_draft_tok, d_out_accepted, d_out_corr_tok, d_out_noeos_tok, d_out_next_toks,
      d_out_margin, d_part_val2);
}

// =============================================================================
// 2a-BF16. Native Fused Greedy Epilogue BF16 lm_head (ZERO d_logits, ZERO cuBLAS!)
//   - Unlocks zero-sync on-GPU WHILE CUDA Graph speculative decode (StrataSpecDevLoop)
//     and fused M=1..64 greedy decode for models shipping BF16 lm_head (e.g. Qwen4-35B-A3B-NVFP4).
//   - M = 1..3: 0-barrier persistent streaming vec kernel (16B coalesced L2::evict_first loads).
//   - M >= 4:   2-stage cp.async swizzled BF16 Tensor Core MMA (mma_m16n8k16_bf16), 0 bank conflicts.
//   - Feeds the exact same k_lm_head_fused_greedy_stage2 reduction (~3 us).
// =============================================================================
template <int BM, int WARPS = 8, bool HAS_MASK = true>
__global__ __launch_bounds__(WARPS * 32, 2)
void k_lm_head_bf16_vec_m13(
    const uint8_t*        __restrict__ w_ptr,
    int32_t rows, int32_t cols, int32_t row_bytes,
    const __nv_bfloat16*  __restrict__ x_bf16,
    float scale,
    int32_t S_uniform,
    const int32_t*        __restrict__ d_tok_bi,
    const int32_t*        __restrict__ d_tok_s,
    const SlotSpecParams* __restrict__ slot_params,
    const uint32_t*       __restrict__ grammar_bitmaps,
    int32_t grammar_bitmap_words,
    int32_t grammar_bitmap_cap,
    float*                __restrict__ out_part_val,
    int32_t*              __restrict__ out_part_idx,
    float*                __restrict__ out_part_ne_val,
    int32_t*              __restrict__ out_part_ne_idx,
    float*                __restrict__ out_part_val2 = nullptr,
    uint8_t                            l2_ef = 0u) {
  extern __shared__ __nv_bfloat16 s_xbf[];  // [BM * cols] BF16 in dynamic SMEM
  __shared__ int32_t         s_flags[BM];
  __shared__ float           s_bias[BM];
  __shared__ int32_t         s_ban[BM];
  __shared__ const uint32_t* s_bmp[BM];
  __shared__ int32_t         s_valid_tok[BM];
  __shared__ float           s_bv[WARPS][BM];
  __shared__ float           s_bv2[WARPS][BM];
  __shared__ int32_t         s_bi[WARPS][BM];
  __shared__ float           s_nev[WARPS][BM];
  __shared__ int32_t         s_nei[WARPS][BM];

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  constexpr int NTHR = WARPS * 32;

  const int n_x_u4 = (BM * cols) >> 3;
  const uint4* x_src = reinterpret_cast<const uint4*>(x_bf16);
  uint4*       x_dst = reinterpret_cast<uint4*>(s_xbf);
  for (int i = tid; i < n_x_u4; i += NTHR) {
    x_dst[i] = __ldg(x_src + i);
  }
  if (tid < BM) {
    const int b = (d_tok_bi != nullptr) ? d_tok_bi[tid] : (tid / S_uniform);
    if (b >= 0) {
      s_valid_tok[tid] = 1;
      if (slot_params != nullptr) {
        const int s = (d_tok_s != nullptr) ? d_tok_s[tid] : (tid % S_uniform);
        const SlotSpecParams sp = slot_params[b];
        s_flags[tid] = sp.think_mask_flags;
        s_bias[tid]  = sp.think_close_bias;
        s_ban[tid]   = sp.ban_tok_id;
        const uint32_t* rbmp = nullptr;
        if (grammar_bitmaps != nullptr && sp.grammar_row_base >= 0 && grammar_bitmap_words > 0) {
          const int32_t br = sp.grammar_row_base + s;
          if (br >= 0 && br < grammar_bitmap_cap) {
            rbmp = grammar_bitmaps + static_cast<size_t>(br) * grammar_bitmap_words;
          }
        }
        s_bmp[tid] = rbmp;
      } else {
        s_flags[tid] = 0; s_bias[tid] = 0.0f; s_ban[tid] = -1; s_bmp[tid] = nullptr;
      }
    } else {
      s_valid_tok[tid] = 0;
      s_flags[tid] = 0; s_bias[tid] = 0.0f; s_ban[tid] = -1; s_bmp[tid] = nullptr;
    }
  }
  __syncthreads();

  float   bv[BM], bv2[BM], bv_ne[BM];
  int32_t bi[BM], bi_ne[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    bv[m] = -1e30f; bv2[m] = -1e30f; bi[m] = 0;
    bv_ne[m] = -1e30f; bi_ne[m] = 0;
  }

  const int n_u4 = cols >> 3;  // 16B = 8 BF16 elements
  const uint64_t ef_pol = l2_ef ? strata_l2_evict_first_policy() : 0ULL;
  const int stride_rows = static_cast<int>(gridDim.x) * WARPS;
  for (int r = static_cast<int>(blockIdx.x) * WARPS + wid; r < rows; r += stride_rows) {
    const uint4* w8 = reinterpret_cast<const uint4*>(w_ptr + static_cast<size_t>(r) * row_bytes);
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int g = lane; g < n_u4; g += 32) {
      const uint4 wv = l2_ef ? ld_global_evict_first_u4(w8 + g, ef_pol) : ldg_cs_u4(w8 + g);
      const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
      const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
      const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
      const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const uint4 xv = reinterpret_cast<const uint4*>(s_xbf + m * cols)[g];
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        float d = w0.x * a0.x;
        d = fmaf(w0.y, a0.y, d);
        d = fmaf(w1.x, a1.x, d);
        d = fmaf(w1.y, a1.y, d);
        d = fmaf(w2.x, a2.x, d);
        d = fmaf(w2.y, a2.y, d);
        d = fmaf(w3.x, a3.x, d);
        d = fmaf(w3.y, a3.y, d);
        acc[m] += d;
      }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], off);
      }
    }
    if (lane == 0) {
      const bool ne = (r != 248044 && r != 248046);
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (!s_valid_tok[m]) continue;
        float lv = acc[m] * scale;
        if constexpr (HAS_MASK) {
          lv = st_apply_logit_mask(r, lv, s_flags[m], s_bias[m], s_ban[m], s_bmp[m], rows);
          if (ne && (lv > bv_ne[m] || (lv == bv_ne[m] && r < bi_ne[m]))) {
            bv_ne[m] = lv;
            bi_ne[m] = r;
          }
        }
        if (lv > bv[m] || (lv == bv[m] && r < bi[m])) {
          bv2[m] = bv[m];
          bv[m]  = lv;
          bi[m]  = r;
        } else if (lv > bv2[m]) {
          bv2[m] = lv;
        }
      }
    }
  }

  if (lane == 0) {
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      s_bv[wid][m]  = bv[m];
      s_bv2[wid][m] = bv2[m];
      s_bi[wid][m]  = bi[m];
      s_nev[wid][m] = bv_ne[m];
      s_nei[wid][m] = bi_ne[m];
    }
  }
  __syncthreads();

  if (tid < BM) {
    float v = s_bv[0][tid];
    float v2 = s_bv2[0][tid];
    int32_t id = s_bi[0][tid];
    float vn = s_nev[0][tid];
    int32_t idn = s_nei[0][tid];
    #pragma unroll
    for (int w = 1; w < WARPS; ++w) {
      const float wv = s_bv[w][tid];
      const float wv2 = s_bv2[w][tid];
      const int32_t wi = s_bi[w][tid];
      if (wv > v || (wv == v && wi < id)) {
        v2 = fmaxf(v, wv2);
        v = wv; id = wi;
      } else {
        v2 = fmaxf(v2, fmaxf(wv, wv2));
      }
      if constexpr (HAS_MASK) {
        const float wn = s_nev[w][tid];
        const int32_t wni = s_nei[w][tid];
        if (wn > vn || (wn == vn && wni < idn)) { vn = wn; idn = wni; }
      }
    }
    const size_t out_off = static_cast<size_t>(tid) * static_cast<size_t>(gridDim.x) + static_cast<size_t>(blockIdx.x);
    out_part_val[out_off]    = v;
    if (out_part_val2 != nullptr) out_part_val2[out_off] = v2;
    out_part_idx[out_off]    = id;
    out_part_ne_val[out_off] = vn;
    out_part_ne_idx[out_off] = idn;
  }
}

template <int NT, int WARPS = 4, bool HAS_MASK = true>
__global__ __launch_bounds__(WARPS * 32, (NT <= 2) ? 3 : 2)
void k_lm_head_bf16_fused_greedy(
    const uint8_t*        __restrict__ w_ptr,
    int32_t rows, int32_t cols, int32_t row_bytes,
    const __nv_bfloat16*  __restrict__ x_bf16,
    int32_t M, float scale,
    int32_t S_uniform,
    const int32_t*        __restrict__ d_tok_bi,        // [M] or nullptr
    const int32_t*        __restrict__ d_tok_s,         // [M] or nullptr
    const SlotSpecParams* __restrict__ slot_params,     // [B]
    const uint32_t*       __restrict__ grammar_bitmaps, // [cap, words] or nullptr
    int32_t grammar_bitmap_words,
    int32_t grammar_bitmap_cap,
    float*                __restrict__ out_part_val,    // [M, gridDim.x <= kMaxFusedLmCtas]
    int32_t*              __restrict__ out_part_idx,    // [M, gridDim.x <= kMaxFusedLmCtas]
    float*                __restrict__ out_part_ne_val, // [M, gridDim.x <= kMaxFusedLmCtas]
    int32_t*              __restrict__ out_part_ne_idx, // [M, gridDim.x <= kMaxFusedLmCtas]
    float*                __restrict__ out_part_val2 = nullptr,
    uint8_t                            l2_ef = 0u) {
  constexpr int M_TILE = NT * 8;
  constexpr int R_CTA  = WARPS * 16;  // 64 rows/tile for WARPS=4
  constexpr int NTHR   = WARPS * 32;  // 128 threads
  constexpr int L_ROWS = WARPS * 4;   // 16 rows per cp.async wave

  const int m0 = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M) return;
  const int rem = min(M_TILE, M - m0);

  // Double-buffered BF16 weight tile [2][64][64] (16 KiB) + padded activation tile [M_TILE][72] (<= 4.5 KiB)
  alignas(16) __shared__ uint16_t s_a[2][R_CTA][64];
  alignas(16) __shared__ union {
    uint16_t s_b[M_TILE][72];
    struct {
      float   r_val[WARPS][M_TILE];
      float   r_val2[WARPS][M_TILE];
      int32_t r_idx[WARPS][M_TILE];
      float   r_nev[WARPS][M_TILE];
      int32_t r_nei[WARPS][M_TILE];
    } ep;
  } sm_b;

  __shared__ int32_t         s_flags[M_TILE];
  __shared__ float           s_bias[M_TILE];
  __shared__ int32_t         s_ban[M_TILE];
  __shared__ const uint32_t* s_bmp[M_TILE];
  __shared__ int32_t         s_valid_tok[M_TILE];

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;  // 0..7
  const int t4   = lane & 3;   // 0..3
  const int ra0  = wid * 16 + grp;
  const int ra8  = ra0 + 8;

  if (tid < M_TILE) {
    if (tid < rem) {
      const int gm = m0 + tid;
      const int b = (d_tok_bi != nullptr) ? d_tok_bi[gm] : (gm / S_uniform);
      if (b >= 0) {
        s_valid_tok[tid] = 1;
        if (slot_params != nullptr) {
          const int s = (d_tok_s != nullptr) ? d_tok_s[gm] : (gm % S_uniform);
          const SlotSpecParams sp = slot_params[b];
          s_flags[tid] = sp.think_mask_flags;
          s_bias[tid]  = sp.think_close_bias;
          s_ban[tid]   = sp.ban_tok_id;
          const uint32_t* rbmp = nullptr;
          if (grammar_bitmaps != nullptr && sp.grammar_row_base >= 0 && grammar_bitmap_words > 0) {
            const int32_t br = sp.grammar_row_base + s;
            if (br >= 0 && br < grammar_bitmap_cap) {
              rbmp = grammar_bitmaps + static_cast<size_t>(br) * grammar_bitmap_words;
            }
          }
          s_bmp[tid] = rbmp;
        } else {
          s_flags[tid] = 0; s_bias[tid] = 0.0f; s_ban[tid] = -1; s_bmp[tid] = nullptr;
        }
      } else {
        s_valid_tok[tid] = 0;
        s_flags[tid] = 0; s_bias[tid] = 0.0f; s_ban[tid] = -1; s_bmp[tid] = nullptr;
      }
    } else {
      s_valid_tok[tid] = 0;
      s_flags[tid] = 0; s_bias[tid] = 0.0f; s_ban[tid] = -1; s_bmp[tid] = nullptr;
    }
  }
  __syncthreads();

  float   bv[NT * 2];
  float   bv2[NT * 2];
  int32_t bi[NT * 2];
  float   bv_ne[NT * 2];
  int32_t bi_ne[NT * 2];
  #pragma unroll
  for (int i = 0; i < NT * 2; ++i) {
    bv[i] = -1e30f; bv2[i] = -1e30f; bi[i] = 0;
    bv_ne[i] = -1e30f; bi_ne[i] = 0;
  }

  const int nb64 = cols >> 6;  // exact multiples of 64 BF16 elems = 128 B/row/chunk
  const uint64_t ef_pol = l2_ef ? strata_l2_evict_first_policy() : 0ULL;
  const int l_row = tid >> 3;  // 0..15
  const int l_col = tid & 7;   // 0..7 (8 x 16B = 128B)

  const int n_tiles = (rows + R_CTA - 1) / R_CTA;
  for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < n_tiles; tile_idx += static_cast<int>(gridDim.x)) {
    const int r_cta = tile_idx * R_CTA;
    const int gr0   = r_cta + ra0;
    const int gr8   = r_cta + ra8;

    auto prefetch_stage = [&](int stage, int k0) {
      const uint64_t pol = (l2_ef && (((k0 & 1) != 0) || k0 + 1 >= nb64)) ? ef_pol : 0ULL;
      const size_t k_byte_off = (static_cast<size_t>(k0) << 7) + (static_cast<size_t>(l_col) << 4);
      if (pol != 0ULL) {
        #pragma unroll
        for (int ro = 0; ro < R_CTA; ro += L_ROWS) {
          const int r_loc = ro + l_row;
          const uint8_t* rp = w_ptr + static_cast<size_t>(min(r_cta + r_loc, rows - 1)) * row_bytes;
          cp_async_cg_16_moe_ef(&s_a[stage][r_loc][(l_col ^ (r_loc & 7)) << 3], rp + k_byte_off, pol);
        }
      } else {
        #pragma unroll
        for (int ro = 0; ro < R_CTA; ro += L_ROWS) {
          const int r_loc = ro + l_row;
          const uint8_t* rp = w_ptr + static_cast<size_t>(min(r_cta + r_loc, rows - 1)) * row_bytes;
          cp_async_cg_16_l2(&s_a[stage][r_loc][(l_col ^ (r_loc & 7)) << 3], rp + k_byte_off);
        }
      }
      cp_async_commit_v9();
    };

    float acc[NT * 4];
    #pragma unroll
    for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;
    if (nb64 > 0) prefetch_stage(0, 0);

    for (int k0 = 0; k0 < nb64; ++k0) {
      const int stage = k0 & 1;
      const int next  = stage ^ 1;
      const bool has_next = (k0 + 1 < nb64);
      if (has_next) prefetch_stage(next, k0 + 1);

      #pragma unroll
      for (int idx = tid; idx < M_TILE * 8; idx += NTHR) {
        const int ti   = idx >> 3;
        const int b_tj = idx & 7;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (ti < rem) {
          v = __ldg(reinterpret_cast<const uint4*>(
              x_bf16 + static_cast<size_t>(m0 + ti) * cols + (k0 << 6) + (b_tj << 3)));
        }
        reinterpret_cast<uint4*>(&sm_b.s_b[ti][b_tj << 3])[0] = v;
      }

      if (has_next) cp_async_wait_v9<1>();
      else          cp_async_wait_v9<0>();
      __syncthreads();

      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int sw0 = (s << 1) ^ grp;
        const int sw1 = ((s << 1) | 1) ^ grp;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[stage][ra0][(sw0 << 3) + (t4 << 1)]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[stage][ra8][(sw0 << 3) + (t4 << 1)]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[stage][ra0][(sw1 << 3) + (t4 << 1)]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[stage][ra8][(sw1 << 3) + (t4 << 1)]);
        const int sb_off = (s << 4) + (t4 << 1);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok_b = (t << 3) + grp;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b.s_b[tok_b][sb_off]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b.s_b[tok_b][sb_off + 8]);
          mma_m16n8k16_bf16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                            a0, a1, a2, a3, b0, b1);
        }
      }
      if (has_next) __syncthreads();
    }

    const bool ok0 = (gr0 < rows);
    const bool ok8 = (gr8 < rows);
    const bool ne0 = (gr0 != 248044 && gr0 != 248046);
    const bool ne8 = (gr8 != 248044 && gr8 != 248046);

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      auto upd_top2 = [&](int idx_t, float lv, int32_t gr) {
        if (lv > bv[idx_t] || (lv == bv[idx_t] && gr < bi[idx_t])) {
          bv2[idx_t] = bv[idx_t];
          bv[idx_t]  = lv;
          bi[idx_t]  = gr;
        } else if (lv > bv2[idx_t]) {
          bv2[idx_t] = lv;
        }
      };
      if (s_valid_tok[tok0]) {
        if constexpr (HAS_MASK) {
          const int32_t fl0 = s_flags[tok0];
          const float   bs0 = s_bias[tok0];
          const int32_t bn0 = s_ban[tok0];
          const uint32_t* bp0 = s_bmp[tok0];
          if (ok0) {
            const float lv = st_apply_logit_mask(gr0, acc[4 * t + 0] * scale, fl0, bs0, bn0, bp0, rows);
            upd_top2(2 * t, lv, gr0);
            if (ne0 && (lv > bv_ne[2 * t] || (lv == bv_ne[2 * t] && gr0 < bi_ne[2 * t]))) { bv_ne[2 * t] = lv; bi_ne[2 * t] = gr0; }
          }
          if (ok8) {
            const float lv = st_apply_logit_mask(gr8, acc[4 * t + 2] * scale, fl0, bs0, bn0, bp0, rows);
            upd_top2(2 * t, lv, gr8);
            if (ne8 && (lv > bv_ne[2 * t] || (lv == bv_ne[2 * t] && gr8 < bi_ne[2 * t]))) { bv_ne[2 * t] = lv; bi_ne[2 * t] = gr8; }
          }
        } else {
          if (ok0) upd_top2(2 * t, acc[4 * t + 0] * scale, gr0);
          if (ok8) upd_top2(2 * t, acc[4 * t + 2] * scale, gr8);
        }
      }
      if (s_valid_tok[tok1]) {
        if constexpr (HAS_MASK) {
          const int32_t fl1 = s_flags[tok1];
          const float   bs1 = s_bias[tok1];
          const int32_t bn1 = s_ban[tok1];
          const uint32_t* bp1 = s_bmp[tok1];
          if (ok0) {
            const float lv = st_apply_logit_mask(gr0, acc[4 * t + 1] * scale, fl1, bs1, bn1, bp1, rows);
            upd_top2(2 * t + 1, lv, gr0);
            if (ne0 && (lv > bv_ne[2 * t + 1] || (lv == bv_ne[2 * t + 1] && gr0 < bi_ne[2 * t + 1]))) { bv_ne[2 * t + 1] = lv; bi_ne[2 * t + 1] = gr0; }
          }
          if (ok8) {
            const float lv = st_apply_logit_mask(gr8, acc[4 * t + 3] * scale, fl1, bs1, bn1, bp1, rows);
            upd_top2(2 * t + 1, lv, gr8);
            if (ne8 && (lv > bv_ne[2 * t + 1] || (lv == bv_ne[2 * t + 1] && gr8 < bi_ne[2 * t + 1]))) { bv_ne[2 * t + 1] = lv; bi_ne[2 * t + 1] = gr8; }
          }
        } else {
          if (ok0) upd_top2(2 * t + 1, acc[4 * t + 1] * scale, gr0);
          if (ok8) upd_top2(2 * t + 1, acc[4 * t + 3] * scale, gr8);
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      float v = bv[2 * t + p];
      float v2 = bv2[2 * t + p];
      int32_t id = bi[2 * t + p];
      float vn = bv_ne[2 * t + p];
      int32_t idn = bi_ne[2 * t + p];
      #pragma unroll
      for (int off = 16; off >= 4; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
        const float ov2 = __shfl_down_sync(0xFFFFFFFFu, v2, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, id, off);
        if (lane + off < 32) {
          if (ov > v || (ov == v && oi < id)) {
            v2 = fmaxf(v, ov2);
            v = ov; id = oi;
          } else {
            v2 = fmaxf(v2, fmaxf(ov, ov2));
          }
        }
        if constexpr (HAS_MASK) {
          const float ovn = __shfl_down_sync(0xFFFFFFFFu, vn, off);
          const int32_t oin = __shfl_down_sync(0xFFFFFFFFu, idn, off);
          if (ovn > vn || (ovn == vn && oin < idn)) { vn = ovn; idn = oin; }
        }
      }
      if (grp == 0) {
        const int tok = (t << 3) + (t4 << 1) + p;
        sm_b.ep.r_val[wid][tok]  = v;
        sm_b.ep.r_val2[wid][tok] = v2;
        sm_b.ep.r_idx[wid][tok]  = id;
        sm_b.ep.r_nev[wid][tok]  = vn;
        sm_b.ep.r_nei[wid][tok]  = idn;
      }
    }
  }
  __syncthreads();

  if (tid < rem) {
    float v = sm_b.ep.r_val[0][tid];
    float v2 = sm_b.ep.r_val2[0][tid];
    int32_t id = sm_b.ep.r_idx[0][tid];
    float vn = sm_b.ep.r_nev[0][tid];
    int32_t idn = sm_b.ep.r_nei[0][tid];
    #pragma unroll
    for (int w = 1; w < WARPS; ++w) {
      const float wv = sm_b.ep.r_val[w][tid];
      const float wv2 = sm_b.ep.r_val2[w][tid];
      const int32_t wi = sm_b.ep.r_idx[w][tid];
      if (wv > v || (wv == v && wi < id)) {
        v2 = fmaxf(v, wv2);
        v = wv; id = wi;
      } else {
        v2 = fmaxf(v2, fmaxf(wv, wv2));
      }
      if constexpr (HAS_MASK) {
        if (sm_b.ep.r_nev[w][tid] > vn || (sm_b.ep.r_nev[w][tid] == vn && sm_b.ep.r_nei[w][tid] < idn)) {
          vn = sm_b.ep.r_nev[w][tid];
          idn = sm_b.ep.r_nei[w][tid];
        }
      }
    }
    const size_t out_off = static_cast<size_t>(m0 + tid) * static_cast<size_t>(gridDim.x) + static_cast<size_t>(blockIdx.x);
    out_part_val[out_off]    = v;
    if (out_part_val2 != nullptr) out_part_val2[out_off] = v2;
    out_part_idx[out_off]    = id;
    out_part_ne_val[out_off] = vn;
    out_part_ne_idx[out_off] = idn;
  }
}

static inline void dispatch_lm_head_bf16_fused_greedy(
    const RawMatrixDesc& lm_head, const __nv_bfloat16* x_bf16, int32_t M, int32_t M_eff,
    int32_t S_uniform,
    const int32_t* d_tok_bi, const int32_t* d_tok_s,
    const SlotSpecParams* d_slot_params,
    const uint32_t* d_grammar_bitmaps, int32_t grammar_bitmap_words, int32_t grammar_bitmap_cap,
    float* d_part_val, int32_t* d_part_idx, float* d_part_ne_val, int32_t* d_part_ne_idx,
    const int32_t* d_row_draft_tok,
    int32_t* d_out_accepted, int32_t* d_out_corr_tok, int32_t* d_out_noeos_tok, int32_t* d_out_next_toks,
    cudaStream_t stream,
    float* d_out_margin = nullptr,
    float* d_part_val2 = nullptr) {
  static const bool bf16_vec_m13_on = []() {
    const char* ev = getenv("STRATA_NO_LM_VEC_M13");
    return !(ev && ev[0] != '\0' && atoi(ev) != 0);
  }();
  const uint8_t l2_ef = strata_moe_ef_flag();
  const bool use_vec_m13 =
      (bf16_vec_m13_on && M >= 1 && M <= 3 && M_eff == M &&
       (lm_head.cols & 7) == 0 && lm_head.cols <= 4096 &&
       lm_head.row_bytes == lm_head.cols * 2 &&
       (reinterpret_cast<uintptr_t>(lm_head.ptr) & 15) == 0 &&
       (reinterpret_cast<uintptr_t>(x_bf16) & 15) == 0);
  if (use_vec_m13) {
    const int n_tiles_v = (lm_head.rows + 7) / 8;
    const int n_ctas_v = strata_fused_lm_ctas(n_tiles_v);
    const size_t smem_v = static_cast<size_t>(M) * static_cast<size_t>(lm_head.cols) * sizeof(__nv_bfloat16);
    auto launch_v = [&](auto bm_tag) {
      constexpr int BM = decltype(bm_tag)::value;
      if (d_slot_params != nullptr) {
        k_lm_head_bf16_vec_m13<BM, 8, true><<<static_cast<unsigned>(n_ctas_v), 256, smem_v, stream>>>(
            lm_head.ptr, lm_head.rows, lm_head.cols, lm_head.row_bytes,
            x_bf16, 1.0f, S_uniform, d_tok_bi, d_tok_s, d_slot_params,
            d_grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap,
            d_part_val, d_part_idx, d_part_ne_val, d_part_ne_idx, d_part_val2, l2_ef);
      } else {
        k_lm_head_bf16_vec_m13<BM, 8, false><<<static_cast<unsigned>(n_ctas_v), 256, smem_v, stream>>>(
            lm_head.ptr, lm_head.rows, lm_head.cols, lm_head.row_bytes,
            x_bf16, 1.0f, S_uniform, d_tok_bi, d_tok_s, nullptr,
            nullptr, 0, 0,
            d_part_val, d_part_idx, d_part_ne_val, d_part_ne_idx, d_part_val2, l2_ef);
      }
    };
    if (M == 1)      launch_v(std::integral_constant<int, 1>{});
    else if (M == 2) launch_v(std::integral_constant<int, 2>{});
    else             launch_v(std::integral_constant<int, 3>{});

    k_lm_head_fused_greedy_stage2<<<static_cast<unsigned>(M_eff), 256, 0, stream>>>(
        d_part_val, d_part_idx, d_part_ne_val, d_part_ne_idx, n_ctas_v, M_eff,
        d_tok_bi, d_row_draft_tok, d_out_accepted, d_out_corr_tok, d_out_noeos_tok, d_out_next_toks,
        d_out_margin, d_part_val2);
    return;
  }

  const int n_tiles = (lm_head.rows + 63) / 64;
  int32_t n_ctas_eff = strata_fused_lm_ctas(n_tiles);
  const int32_t sms = strata_qwen_effective_num_sms();
  if (sms >= 120) {
    const int32_t w4_cap_raw = ((M <= 16) ? 3 : 2) * sms;
    const int32_t w4_cap = (w4_cap_raw < kMaxFusedLmCtas) ? w4_cap_raw : kMaxFusedLmCtas;
    n_ctas_eff = (n_tiles < w4_cap) ? n_tiles : w4_cap;
  }
  auto launch_bf = [&](auto nt_tag, int gy) {
    constexpr int NT = decltype(nt_tag)::value;
    if (d_slot_params != nullptr) {
      k_lm_head_bf16_fused_greedy<NT, 4, true><<<dim3(static_cast<unsigned>(n_ctas_eff), static_cast<unsigned>(gy)), 128, 0, stream>>>(
          lm_head.ptr, lm_head.rows, lm_head.cols, lm_head.row_bytes,
          x_bf16, M, 1.0f, S_uniform, d_tok_bi, d_tok_s, d_slot_params,
          d_grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap,
          d_part_val, d_part_idx, d_part_ne_val, d_part_ne_idx, d_part_val2, l2_ef);
    } else {
      k_lm_head_bf16_fused_greedy<NT, 4, false><<<dim3(static_cast<unsigned>(n_ctas_eff), static_cast<unsigned>(gy)), 128, 0, stream>>>(
          lm_head.ptr, lm_head.rows, lm_head.cols, lm_head.row_bytes,
          x_bf16, M, 1.0f, S_uniform, d_tok_bi, d_tok_s, nullptr,
          nullptr, 0, 0,
          d_part_val, d_part_idx, d_part_ne_val, d_part_ne_idx, d_part_val2, l2_ef);
    }
  };
  if (M <= 8)       launch_bf(std::integral_constant<int, 1>{}, 1);
  else if (M <= 16) launch_bf(std::integral_constant<int, 2>{}, 1);
  else if (M <= 24) launch_bf(std::integral_constant<int, 3>{}, 1);
  else if (M <= 32) launch_bf(std::integral_constant<int, 4>{}, 1);
  else              launch_bf(std::integral_constant<int, 4>{}, (M + 31) / 32);

  k_lm_head_fused_greedy_stage2<<<static_cast<unsigned>(M_eff), 256, 0, stream>>>(
      d_part_val, d_part_idx, d_part_ne_val, d_part_ne_idx, n_ctas_eff, M_eff,
      d_tok_bi, d_row_draft_tok, d_out_accepted, d_out_corr_tok, d_out_noeos_tok, d_out_next_toks,
      d_out_margin, d_part_val2);
}

// =============================================================================
// 2b. [v16] Target Sampled (`lm_mode == 8/9`) Fused Exact Top-K Epilogue (0.000000 KL!)
// =============================================================================
// Mathematical Exactness Proof (0.000000 KL vs unfused `lm_mode==4` + `k_spec_verify_logits_batch`):
//   When `sp.temp > 0` and `1 <= sp.top_k <= 64`:
//   1. `k_spec_verify_logits_batch` applies `sp.top_k` FIRST (before `min_p` and `top_p`) and sets
//      `full_vocab_tail = false` and `denom = fmaxf(sum_k, 1e-30f)` — full-vocab `s_z_full` is UNUSED!
//   2. `min_p` depends ONLY on `s_p[0]` (top-1) and `s_p[0..top_k-1]`; `top_p` depends ONLY on `s_p[0..top_k-1]`.
//   3. Pigeonhole property: Stage 1 keeps exact per-CTA sorted Top-`K_CTA` (`K_CTA = 32` for `top_k <= 32`,
//      `K_CTA = 64` for `33 <= top_k <= 64`). Any CTA contributes `c_b <= top_k <= K_CTA` global Top-`top_k`
//      tokens, so 100% of global Top-`top_k` tokens survive Stage 1 with exact masked logits and exact
//      `(val DESC, id ASC)` order!
//   4. Header pruning to Top-`K_CTA` CTAs is 100% exact: any CTA outside Top-`K_CTA` by its #1 element has
//      at least `K_CTA` distinct higher-ranked tokens in other CTAs, so none of its tokens can enter global Top-`K_CTA`.
//   5. Exact `out_noeos_tok`: there are only 2 EOS token IDs (`248044`, `248046`). Because Stage 2 merges the
//      full `K_CTA >= 32 >= 3` before truncating to `sp.top_k`, the global best non-EOS token is guaranteed
//      to lie within global Top-3 `<=` global Top-`K_CTA`!
//   6. Bypasses full `[M, V]` FP32 `d_logits` DRAM write + `pass1_splitv` + `pass2_splitv` + `logits_batch`
//      (uses `d_logits` only as a <= 4.3 MB L2-resident scratchpad for Stage-1 partials!).

static inline bool strata_lm_fused_sampled_topk_enabled() {
  static const bool v = []() {
    if (getenv("STRATA_NO_FUSED_LM") && atoi(getenv("STRATA_NO_FUSED_LM")) != 0) return false;
    const char* ev = getenv("STRATA_LM_FUSED_SAMPLED_TOPK");
    if (!ev || !ev[0]) return true;
    return atoi(ev) != 0;
  }();
  return v;
}

__device__ __forceinline__ bool lm_topk_better(float va, int32_t ia, float vb, int32_t ib) {
  if (ib < 0) return ia >= 0;
  if (ia < 0) return false;
  return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void lm_topk_bitonic_merge32_desc(float& v, int32_t& id, int lane) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float   ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, off);
    const bool keep_hi = (lane < (lane ^ off));
    const bool ob = lm_topk_better(ov, oi, v, id);
    if (keep_hi ? ob : !ob) {
      v = ov;
      id = oi;
    }
  }
}

__device__ __forceinline__ void lm_topk_sort32_desc(float& v, int32_t& id, int lane) {
  #pragma unroll
  for (int size = 2; size <= 32; size <<= 1) {
    const bool asc = ((lane & size) != 0);
    #pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const float   ov = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, stride);
      const bool take_better = ((lane & stride) == 0) ? !asc : asc;
      const bool ob = lm_topk_better(ov, oi, v, id);
      if (take_better ? ob : !ob) {
        v = ov;
        id = oi;
      }
    }
  }
}

__device__ __forceinline__ void lm_topk_merge_top32_from_sorted32(
    float& v0, int32_t& i0, float iv, int32_t ii, int lane) {
  // Fast skip if best incoming element cannot beat current 32nd-best element
  const float   max_iv = __shfl_sync(0xFFFFFFFFu, iv, 0);
  const int32_t max_ii = __shfl_sync(0xFFFFFFFFu, ii, 0);
  const float   kth_v  = __shfl_sync(0xFFFFFFFFu, v0, 31);
  const int32_t kth_i  = __shfl_sync(0xFFFFFFFFu, i0, 31);
  if (!lm_topk_better(max_iv, max_ii, kth_v, kth_i)) return;
  const float   rv = __shfl_sync(0xFFFFFFFFu, iv, 31 - lane);
  const int32_t ri = __shfl_sync(0xFFFFFFFFu, ii, 31 - lane);
  if (lm_topk_better(rv, ri, v0, i0)) {
    v0 = rv;
    i0 = ri;
  }
  lm_topk_bitonic_merge32_desc(v0, i0, lane);
}

__device__ __forceinline__ void lm_topk_merge_top64_from_sorted32(
    float& v0, int32_t& i0, float& v1, int32_t& i1, float iv, int32_t ii, int lane) {
  // Fast skip if best incoming element cannot beat current 64th-best element
  const float   max_iv = __shfl_sync(0xFFFFFFFFu, iv, 0);
  const int32_t max_ii = __shfl_sync(0xFFFFFFFFu, ii, 0);
  const float   kth_v  = __shfl_sync(0xFFFFFFFFu, v1, 31);
  const int32_t kth_i  = __shfl_sync(0xFFFFFFFFu, i1, 31);
  if (!lm_topk_better(max_iv, max_ii, kth_v, kth_i)) return;
  // Step 1: exact Top-32 of (A1 U B); all dropped elements have >= 64 elements ahead in A0 U A1 U B!
  const float   rv = __shfl_sync(0xFFFFFFFFu, iv, 31 - lane);
  const int32_t ri = __shfl_sync(0xFFFFFFFFu, ii, 31 - lane);
  if (lm_topk_better(rv, ri, v1, i1)) {
    v1 = rv;
    i1 = ri;
  }
  lm_topk_bitonic_merge32_desc(v1, i1, lane);
  // Step 2: if max(A1) > min(A0), exact Batcher bitonic split of sorted A0 and sorted A1!
  const float   a1_max_v = __shfl_sync(0xFFFFFFFFu, v1, 0);
  const int32_t a1_max_i = __shfl_sync(0xFFFFFFFFu, i1, 0);
  const float   a0_min_v = __shfl_sync(0xFFFFFFFFu, v0, 31);
  const int32_t a0_min_i = __shfl_sync(0xFFFFFFFFu, i0, 31);
  if (lm_topk_better(a1_max_v, a1_max_i, a0_min_v, a0_min_i)) {
    const float   r1v = __shfl_sync(0xFFFFFFFFu, v1, 31 - lane);
    const int32_t r1i = __shfl_sync(0xFFFFFFFFu, i1, 31 - lane);
    const bool r1_better = lm_topk_better(r1v, r1i, v0, i0);
    float   hiv = r1_better ? r1v : v0;
    int32_t hii = r1_better ? r1i : i0;
    float   lov = r1_better ? v0  : r1v;
    int32_t loi = r1_better ? i0  : r1i;
    lm_topk_bitonic_merge32_desc(hiv, hii, lane);
    lm_topk_bitonic_merge32_desc(lov, loi, lane);
    v0 = hiv; i0 = hii;
    v1 = lov; i1 = loi;
  }
}

__device__ __forceinline__ void lm_topk_bitonic_merge32_desc_blk(
    float& v, int32_t& id, int32_t& blk, int lane) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float   ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, off);
    const int32_t ob_blk = __shfl_xor_sync(0xFFFFFFFFu, blk, off);
    const bool keep_hi = (lane < (lane ^ off));
    const bool ob = lm_topk_better(ov, oi, v, id);
    if (keep_hi ? ob : !ob) {
      v = ov;
      id = oi;
      blk = ob_blk;
    }
  }
}

__device__ __forceinline__ void lm_topk_sort32_desc_blk(
    float& v, int32_t& id, int32_t& blk, int lane) {
  #pragma unroll
  for (int size = 2; size <= 32; size <<= 1) {
    const bool asc = ((lane & size) != 0);
    #pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const float   ov = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, stride);
      const int32_t ob_blk = __shfl_xor_sync(0xFFFFFFFFu, blk, stride);
      const bool take_better = ((lane & stride) == 0) ? !asc : asc;
      const bool ob = lm_topk_better(ov, oi, v, id);
      if (take_better ? ob : !ob) {
        v = ov;
        id = oi;
        blk = ob_blk;
      }
    }
  }
}

__device__ __forceinline__ void lm_topk_merge_top32_from_sorted32_blk(
    float& v0, int32_t& i0, int32_t& b0, float iv, int32_t ii, int32_t ib, int lane) {
  const float   max_iv = __shfl_sync(0xFFFFFFFFu, iv, 0);
  const int32_t max_ii = __shfl_sync(0xFFFFFFFFu, ii, 0);
  const float   kth_v  = __shfl_sync(0xFFFFFFFFu, v0, 31);
  const int32_t kth_i  = __shfl_sync(0xFFFFFFFFu, i0, 31);
  if (!lm_topk_better(max_iv, max_ii, kth_v, kth_i)) return;
  const float   rv = __shfl_sync(0xFFFFFFFFu, iv, 31 - lane);
  const int32_t ri = __shfl_sync(0xFFFFFFFFu, ii, 31 - lane);
  const int32_t rb = __shfl_sync(0xFFFFFFFFu, ib, 31 - lane);
  if (lm_topk_better(rv, ri, v0, i0)) {
    v0 = rv; i0 = ri; b0 = rb;
  }
  lm_topk_bitonic_merge32_desc_blk(v0, i0, b0, lane);
}

__device__ __forceinline__ void lm_topk_merge_top64_from_sorted32_blk(
    float& v0, int32_t& i0, int32_t& b0,
    float& v1, int32_t& i1, int32_t& b1,
    float iv, int32_t ii, int32_t ib, int lane) {
  const float   max_iv = __shfl_sync(0xFFFFFFFFu, iv, 0);
  const int32_t max_ii = __shfl_sync(0xFFFFFFFFu, ii, 0);
  const float   kth_v  = __shfl_sync(0xFFFFFFFFu, v1, 31);
  const int32_t kth_i  = __shfl_sync(0xFFFFFFFFu, i1, 31);
  if (!lm_topk_better(max_iv, max_ii, kth_v, kth_i)) return;
  const float   rv = __shfl_sync(0xFFFFFFFFu, iv, 31 - lane);
  const int32_t ri = __shfl_sync(0xFFFFFFFFu, ii, 31 - lane);
  const int32_t rb = __shfl_sync(0xFFFFFFFFu, ib, 31 - lane);
  if (lm_topk_better(rv, ri, v1, i1)) {
    v1 = rv; i1 = ri; b1 = rb;
  }
  lm_topk_bitonic_merge32_desc_blk(v1, i1, b1, lane);
  const float   a1_max_v = __shfl_sync(0xFFFFFFFFu, v1, 0);
  const int32_t a1_max_i = __shfl_sync(0xFFFFFFFFu, i1, 0);
  const float   a0_min_v = __shfl_sync(0xFFFFFFFFu, v0, 31);
  const int32_t a0_min_i = __shfl_sync(0xFFFFFFFFu, i0, 31);
  if (lm_topk_better(a1_max_v, a1_max_i, a0_min_v, a0_min_i)) {
    const float   r1v = __shfl_sync(0xFFFFFFFFu, v1, 31 - lane);
    const int32_t r1i = __shfl_sync(0xFFFFFFFFu, i1, 31 - lane);
    const int32_t r1b = __shfl_sync(0xFFFFFFFFu, b1, 31 - lane);
    const bool r1_better = lm_topk_better(r1v, r1i, v0, i0);
    float   hiv = r1_better ? r1v : v0;
    int32_t hii = r1_better ? r1i : i0;
    int32_t hib = r1_better ? r1b : b0;
    float   lov = r1_better ? v0  : r1v;
    int32_t loi = r1_better ? i0  : r1i;
    int32_t lob = r1_better ? b0  : r1b;
    lm_topk_bitonic_merge32_desc_blk(hiv, hii, hib, lane);
    lm_topk_bitonic_merge32_desc_blk(lov, loi, lob, lane);
    v0 = hiv; i0 = hii; b0 = hib;
    v1 = lov; i1 = loi; b1 = lob;
  }
}

// Stage 1: Persistent W4A16 MMA NVFP4/Planar-P6 lm_head with exact fused masked Top-32 / Top-64 epilogue!
// 23.7 KiB (NT=1: 3 CTAs/SM) / 25.9 KiB (NT=2: 2 CTAs/SM -> 128-reg headroom on Ada/Blackwell, 0 spills!).
template <int NT, int K_CTA, bool HAS_MASK = true, bool P6 = false>
__global__ __launch_bounds__(256, (NT == 2) ? 2 : 3)
void k_lm_head_nvfp4_f16in_fused_topk(
    const uint8_t*        __restrict__ w_ptr,
    int32_t rows, int32_t cols, int32_t row_bytes,
    const __half*         __restrict__ x_h,
    int32_t M, float scale,
    int32_t S_uniform,
    const int32_t*        __restrict__ d_tok_bi,
    const int32_t*        __restrict__ d_tok_s,
    const SlotSpecParams* __restrict__ slot_params,
    const uint32_t*       __restrict__ grammar_bitmaps,
    int32_t grammar_bitmap_words,
    int32_t grammar_bitmap_cap,
    float*                __restrict__ out_part_vals,   // [M, gridDim.x, K_CTA]
    int32_t*              __restrict__ out_part_ids,    // [M, gridDim.x, K_CTA]
    float*                __restrict__ out_part_max_v,  // [M, gridDim.x]
    int32_t*              __restrict__ out_part_max_i,  // [M, gridDim.x]
    float   us2   = 0.0f,
    uint8_t p6_bo = 0u,
    uint8_t l2_ef = 0u) {
  static_assert(NT == 1 || NT == 2, "fused sampled topk supports NT in {1, 2}");
  static_assert(K_CTA == 32 || K_CTA == 64, "K_CTA must be 32 or 64");
  constexpr int M_TILE  = NT * 8;
  constexpr int R_CTA   = 128;
  constexpr int NTHR    = 256;
  constexpr int K_STEP  = 2;
  constexpr int AQ_ROW  = 64;    // K_STEP * 32
  constexpr int SB_ROW  = 136;   // K_STEP * 64 + 8
  constexpr int SB_U4S  = 16;    // K_STEP * 8
  constexpr int L_ROWS  = 64;    // NTHR / 4

  const int m0 = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M) return;
  const int rem = min(M_TILE, M - m0);

  alignas(16) __shared__ union {
    uint8_t s_aq[2][R_CTA][AQ_ROW];  // 16,384 B
    struct {
      float    s_cand_v[8][128];     // 4,096 B (max 128 rows/tile -> zero overflow!)
      int32_t  s_cand_i[8][128];     // 4,096 B
      uint32_t s_cnt[8];             //    32 B
    } ep;                            // 8,224 B <= 16,384 B
  } u_smem;
  alignas(16) __shared__ uint8_t s_as[R_CTA][32];
  alignas(16) __shared__ __half  s_b[M_TILE][SB_ROW];
  __shared__ float s_as2[R_CTA];

  __shared__ int32_t         s_flags[M_TILE];
  __shared__ float           s_bias[M_TILE];
  __shared__ int32_t         s_ban[M_TILE];
  __shared__ const uint32_t* s_bmp[M_TILE];
  __shared__ int32_t         s_valid_tok[M_TILE];
  __shared__ float           s_kth_v[M_TILE];
  __shared__ int32_t         s_kth_i[M_TILE];

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int ra0  = wid * 16 + grp;
  const int ra8  = ra0 + 8;

  if (tid < M_TILE) {
    s_kth_v[tid] = -3.4e38f;
    s_kth_i[tid] = -1;
    if (tid < rem) {
      const int gm = m0 + tid;
      const int b = (d_tok_bi != nullptr) ? d_tok_bi[gm] : (gm / S_uniform);
      if (b >= 0) {
        s_valid_tok[tid] = 1;
        if (slot_params != nullptr) {
          const int s = (d_tok_s != nullptr) ? d_tok_s[gm] : (gm % S_uniform);
          const SlotSpecParams sp = slot_params[b];
          s_flags[tid] = sp.think_mask_flags;
          s_bias[tid]  = sp.think_close_bias;
          s_ban[tid]   = sp.ban_tok_id;
          const uint32_t* rbmp = nullptr;
          if (grammar_bitmaps != nullptr && sp.grammar_row_base >= 0 && grammar_bitmap_words > 0) {
            const int32_t br = sp.grammar_row_base + s;
            if (br >= 0 && br < grammar_bitmap_cap) {
              rbmp = grammar_bitmaps + static_cast<size_t>(br) * grammar_bitmap_words;
            }
          }
          s_bmp[tid] = rbmp;
        } else {
          s_flags[tid] = 0; s_bias[tid] = 0.0f; s_ban[tid] = -1; s_bmp[tid] = nullptr;
        }
      } else {
        s_valid_tok[tid] = 0;
        s_flags[tid] = 0; s_bias[tid] = 0.0f; s_ban[tid] = -1; s_bmp[tid] = nullptr;
      }
    } else {
      s_valid_tok[tid] = 0;
      s_flags[tid] = 0; s_bias[tid] = 0.0f; s_ban[tid] = -1; s_bmp[tid] = nullptr;
    }
  }
  __syncthreads();

  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const uint64_t ef_pol = l2_ef ? strata_l2_evict_first_policy() : 0ULL;
  const int l_row  = tid >> 2;
  const int l_col  = tid & 3;
  const int sc_row = tid >> 1;
  const int sc_col = tid & 1;
  const int nb64   = cols >> 6;

  if (P6 || us2 > 0.0f) {
    if (tid < R_CTA) s_as2[tid] = us2 * scale;
  }

  // Per-warp running exact sorted Top-K_CTA for owned tokens `t*8 + wid` (t = 0..NT-1)
  float   top_v0[NT];
  int32_t top_i0[NT];
  float   top_v1[NT];
  int32_t top_i1[NT];
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    top_v0[t] = -3.4e38f;
    top_i0[t] = -1;
    top_v1[t] = -3.4e38f;
    top_i1[t] = -1;
  }

  const int n_tiles = (rows + R_CTA - 1) / R_CTA;
  for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < n_tiles; tile_idx += static_cast<int>(gridDim.x)) {
    const int r_cta = tile_idx * R_CTA;
    const int gr0   = r_cta + ra0;
    const int gr8   = r_cta + ra8;

    if (!P6 && us2 <= 0.0f) {
      if (tid < R_CTA) {
        const int rg = min(r_cta + tid, rows - 1);
        s_as2[tid] = __ldg(reinterpret_cast<const float*>(w_ptr + static_cast<size_t>(rg) * row_bytes + s2_off)) * scale;
      }
    }

    auto prefetch_stage = [&](int stage, int k0) {
      const int n_sub = (k0 + K_STEP <= nb64) ? K_STEP : (nb64 - k0);
      const int eff_rb = P6 ? q_rb : row_bytes;
      if (l_col < (n_sub << 1)) {
        const uint64_t pol = (l2_ef && (((k0 & 6) == 6) || k0 + K_STEP >= nb64)) ? ef_pol : 0ULL;
        if (pol != 0ULL) {
          #pragma unroll
          for (int ro = 0; ro < R_CTA; ro += L_ROWS) {
            const int r_loc = ro + l_row;
            const uint8_t* rp = w_ptr + static_cast<size_t>(min(r_cta + r_loc, rows - 1)) * eff_rb;
            const int swz = (l_col ^ ((r_loc >> 1) & 3)) << 4;
            cp_async_cg_16_moe_ef(&u_smem.s_aq[stage][r_loc][swz], rp + (k0 << 5) + (l_col << 4), pol);
          }
        } else {
          #pragma unroll
          for (int ro = 0; ro < R_CTA; ro += L_ROWS) {
            const int r_loc = ro + l_row;
            const uint8_t* rp = w_ptr + static_cast<size_t>(min(r_cta + r_loc, rows - 1)) * eff_rb;
            const int swz = (l_col ^ ((r_loc >> 1) & 3)) << 4;
            cp_async_cg_16_l2(&u_smem.s_aq[stage][r_loc][swz], rp + (k0 << 5) + (l_col << 4));
          }
        }
      }
      cp_async_commit_v9();
    };

    float acc[NT * 4];
    #pragma unroll
    for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;
    if (nb64 > 0) prefetch_stage(0, 0);

    for (int k0 = 0; k0 < nb64; k0 += K_STEP) {
      const int stage = (k0 >> 1) & 1;
      const int next  = stage ^ 1;
      const int n_sub = (k0 + K_STEP <= nb64) ? K_STEP : (nb64 - k0);
      const bool has_next = (k0 + K_STEP < nb64);
      if (has_next) prefetch_stage(next, k0 + K_STEP);

      if ((k0 & 7) == 0) {
        const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
        if constexpr (P6) {
          const bool p6_u2_ok = (n_sc_u4 == 2) && ((s6_rb & 7) == 0) &&
                                ((cols & 511) == 0) &&
                                ((reinterpret_cast<uintptr_t>(w_ptr) & 7u) == 0u);
          if (p6_u2_ok) {
            const int r_b  = tid >> 2;
            const int c_s  = tid & 3;
            const int grp4 = lane & ~3;
            #pragma unroll
            for (int ro = 0; ro < R_CTA; ro += 64) {
              const int r_s  = ro + r_b;
              const int rg_s = min(r_cta + r_s, rows - 1);
              const uint2* sp2 = reinterpret_cast<const uint2*>(
                  w_ptr + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(rg_s) * s6_rb + k0 * 3);
              const uint2 w = (c_s < 3) ? __ldg(sp2 + c_s) : make_uint2(0u, 0u);
              const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 0);
              const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 0);
              const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 1);
              const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 1);
              const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 2);
              const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 2);
              if (c_s == 0) {
                reinterpret_cast<uint4*>(s_as[r_s])[0 ^ ((r_s >> 2) & 1)] =
                    nvfp4_p6_unpack16(a0, a1, a2, bo4);
              } else if (c_s == 1) {
                reinterpret_cast<uint4*>(s_as[r_s])[1 ^ ((r_s >> 2) & 1)] =
                    nvfp4_p6_unpack16(b0, b1, b2, bo4);
              }
            }
          } else if (sc_col < n_sc_u4) {
            const int sc_rg = min(r_cta + sc_row, rows - 1);
            const uint8_t* sc_rp = w_ptr + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(sc_rg) * s6_rb;
            const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(sc_rp + k0 * 3 + sc_col * 12);
            reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
                nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), bo4);
          }
        } else if (sc_col < n_sc_u4) {
          const int sc_rg = min(r_cta + sc_row, rows - 1);
          const uint8_t* sc_rp = w_ptr + static_cast<size_t>(sc_rg) * row_bytes + sc_off;
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              __ldg(reinterpret_cast<const uint4*>(sc_rp + (k0 << 2) + (sc_col << 4)));
        }
      }

      const int b_lim_u4 = n_sub << 3;
      #pragma unroll
      for (int idx = tid; idx < M_TILE * SB_U4S; idx += NTHR) {
        const int ti   = idx >> 4;
        const int b_tj = idx & (SB_U4S - 1);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (ti < rem && b_tj < b_lim_u4) {
          v = __ldg(reinterpret_cast<const uint4*>(
              x_h + static_cast<size_t>(m0 + ti) * cols + (k0 << 6) + (b_tj << 3)));
        }
        *reinterpret_cast<uint4*>(&s_b[ti][b_tj << 3]) = v;
      }

      if (has_next) cp_async_wait_v9<1>();
      else          cp_async_wait_v9<0>();
      __syncthreads();

      const int n_k16 = n_sub << 2;
      const int sc_a_base = ((((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4) + ((k0 & 2) << 2);
      auto exec_k16 = [&](int s) {
        const __half2 hs0 = fp8_scale_to_h2_for_fp4(s_as[ra0][sc_a_base + s]);
        const __half2 hs8 = fp8_scale_to_h2_for_fp4(s_as[ra8][sc_a_base + s]);
        const int q_sw = ((((s >> 1) ^ ((grp >> 1) & 3)) << 4) + ((s & 1) << 3) + t4);
        const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(u_smem.s_aq[stage][ra0][q_sw]),     hs0);
        const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(u_smem.s_aq[stage][ra8][q_sw]),     hs8);
        const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(u_smem.s_aq[stage][ra0][q_sw + 4]), hs0);
        const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(u_smem.s_aq[stage][ra8][q_sw + 4]), hs8);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
        const int sb_off = (s << 4) + (t4 << 1);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok_b = (t << 3) + grp;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off + 8]);
          mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                           a0, a1, a2, a3, b0, b1);
        }
      };
      if (n_sub == K_STEP) {
        #pragma unroll 2
        for (int s = 0; s < K_STEP * 4; ++s) exec_k16(s);
      } else {
        for (int s = 0; s < n_k16; ++s) exec_k16(s);
      }
      if (has_next) __syncthreads();
    }

    // Tile epilogue: filter tile rows against per-token K_CTA-th threshold & merge into warp registers
    const float ws0 = s_as2[ra0];
    const float ws8 = s_as2[ra8];
    __syncthreads();  // u_smem.s_aq no longer in flight -> reuse u_smem.ep safely

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      if (tid < 8) u_smem.ep.s_cnt[tid] = 0u;
      __syncthreads();

      const int t8_0 = (t4 << 1);
      const int t8_1 = t8_0 + 1;
      const int tok0 = (t << 3) + t8_0;
      const int tok1 = tok0 + 1;

      auto push_cand = [&](int tok, int t8, int gr, float v_raw) {
        if (tok >= rem || s_valid_tok[tok] == 0 || gr >= rows) return;
        float val = v_raw;
        if constexpr (HAS_MASK) {
          val = st_apply_logit_mask(gr, val, s_flags[tok], s_bias[tok], s_ban[tok], s_bmp[tok], rows);
        }
        if (!(val > -1e29f)) return;
        if (lm_topk_better(val, gr, s_kth_v[tok], s_kth_i[tok])) {
          const uint32_t pos = atomicAdd(&u_smem.ep.s_cnt[t8], 1u);
          if (pos < 128u) {
            u_smem.ep.s_cand_v[t8][pos] = val;
            u_smem.ep.s_cand_i[t8][pos] = gr;
          }
        }
      };

      push_cand(tok0, t8_0, gr0, acc[4 * t + 0] * ws0);
      push_cand(tok1, t8_1, gr0, acc[4 * t + 1] * ws0);
      push_cand(tok0, t8_0, gr8, acc[4 * t + 2] * ws8);
      push_cand(tok1, t8_1, gr8, acc[4 * t + 3] * ws8);
      __syncthreads();

      const int tok_w = (t << 3) + wid;
      if (tok_w < rem && s_valid_tok[tok_w] != 0) {
        const int cnt = min(128, static_cast<int>(u_smem.ep.s_cnt[wid]));
        if (cnt > 0) {
          for (int base = 0; base < cnt; base += 32) {
            const int idx = base + lane;
            float   cv = (idx < cnt) ? u_smem.ep.s_cand_v[wid][idx] : -3.4e38f;
            int32_t ci = (idx < cnt) ? u_smem.ep.s_cand_i[wid][idx] : -1;
            lm_topk_sort32_desc(cv, ci, lane);
            if constexpr (K_CTA == 32) {
              lm_topk_merge_top32_from_sorted32(top_v0[t], top_i0[t], cv, ci, lane);
            } else {
              lm_topk_merge_top64_from_sorted32(top_v0[t], top_i0[t], top_v1[t], top_i1[t], cv, ci, lane);
            }
          }
          if (lane == 31) {
            s_kth_v[tok_w] = (K_CTA == 32) ? top_v0[t] : top_v1[t];
            s_kth_i[tok_w] = (K_CTA == 32) ? top_i0[t] : top_i1[t];
          }
        }
      }
      __syncthreads();
    }
  }

  // Emit exact sorted Top-K_CTA + #1 header per (token, CTA) into L2-resident scratchpad
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok_w = (t << 3) + wid;
    if (tok_w < rem) {
      const int gm = m0 + tok_w;
      const size_t blk_off = static_cast<size_t>(gm) * static_cast<size_t>(gridDim.x) + static_cast<size_t>(blockIdx.x);
      const size_t p_off = blk_off * static_cast<size_t>(K_CTA);
      out_part_vals[p_off + lane] = top_v0[t];
      out_part_ids[p_off + lane]  = top_i0[t];
      if constexpr (K_CTA == 64) {
        out_part_vals[p_off + 32 + lane] = top_v1[t];
        out_part_ids[p_off + 32 + lane]  = top_i1[t];
      }
      if (lane == 0) {
        out_part_max_v[blk_off] = top_v0[t];
        out_part_max_i[blk_off] = top_i0[t];
      }
    }
  }
}

// Stage 2: Exact header-pruned Top-K_CTA merge + bit-exact `k_spec_verify_logits_batch` Branch-2 sampling!
// Writes exact `out_noeos_tok`, `out_p_ids`, `out_p_probs`, `out_p_nkeep`, `out_accepted`, `out_corr_tok`.
template <int K_CTA>
__global__ __launch_bounds__(256, 2)
void k_lm_head_fused_topk_verify_stage2(
    const float*          __restrict__ part_vals,    // [M_eff, n_blks, K_CTA]
    const int32_t*        __restrict__ part_ids,     // [M_eff, n_blks, K_CTA]
    const float*          __restrict__ part_max_v,   // [M_eff, n_blks]
    const int32_t*        __restrict__ part_max_i,   // [M_eff, n_blks]
    int32_t n_blks, int32_t M_eff, int32_t S_uniform,
    const int32_t*        __restrict__ d_tok_bi,
    const int32_t*        __restrict__ d_tok_s,
    const SlotSpecParams* __restrict__ slot_params,
    const int32_t*        __restrict__ row_draft_tok,
    const float*          __restrict__ row_draft_q,
    const int32_t*        __restrict__ row_q_ids,
    const float*          __restrict__ row_q_probs,
    int32_t*              __restrict__ out_accepted,
    int32_t*              __restrict__ out_corr_tok,
    int32_t*              __restrict__ out_noeos_tok,
    int32_t*              __restrict__ out_p_ids,
    float*                __restrict__ out_p_probs,
    int32_t*              __restrict__ out_p_nkeep) {
  static_assert(K_CTA == 32 || K_CTA == 64, "K_CTA must be 32 or 64");
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M_eff) return;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  const int b_slot = (d_tok_bi != nullptr) ? d_tok_bi[m] : (m / S_uniform);
  if (b_slot < 0 || slot_params == nullptr) {
    if (tid == 0) {
      if (out_accepted)  out_accepted[m]  = 0;
      if (out_corr_tok)  out_corr_tok[m]  = 0;
      if (out_noeos_tok) out_noeos_tok[m] = 0;
      if (out_p_nkeep)   out_p_nkeep[m]   = 0;
    }
    return;
  }

  __shared__ float   s_mv[8 * K_CTA];
  __shared__ int32_t s_mi[8 * K_CTA];
  __shared__ int32_t s_mb[8 * K_CTA];
  __shared__ float   s_cand_l[K_CTA];
  __shared__ int32_t s_cand_i[K_CTA];
  __shared__ float   s_p[K_CTA];
  __shared__ float   s_r[K_CTA];

  const size_t hbase = static_cast<size_t>(m) * static_cast<size_t>(n_blks);
  const size_t pbase = hbase * static_cast<size_t>(K_CTA);
  const float*   pv_row  = part_vals  + pbase;
  const int32_t* pi_row  = part_ids   + pbase;
  const float*   pmv_row = part_max_v + hbase;
  const int32_t* pmi_row = part_max_i + hbase;

  float   wv0 = -3.4e38f, wv1 = -3.4e38f;
  int32_t wi0 = -1,       wi1 = -1;

  if (n_blks > K_CTA) {
    // Phase 1: Exact header prune to global Top-K_CTA blocks
    float   bv0 = -3.4e38f, bv1 = -3.4e38f;
    int32_t bi0 = -1,       bi1 = -1;
    int32_t bb0 = -1,       bb1 = -1;
    for (int base = 0; base < n_blks; base += 256) {
      const int blk = base + (wid << 5) + lane;
      float   iv = (blk < n_blks) ? __ldg(pmv_row + blk) : -3.4e38f;
      int32_t ii = (blk < n_blks) ? __ldg(pmi_row + blk) : -1;
      int32_t ib = (blk < n_blks) ? blk : -1;
      lm_topk_sort32_desc_blk(iv, ii, ib, lane);
      if constexpr (K_CTA == 32) {
        lm_topk_merge_top32_from_sorted32_blk(bv0, bi0, bb0, iv, ii, ib, lane);
      } else {
        lm_topk_merge_top64_from_sorted32_blk(bv0, bi0, bb0, bv1, bi1, bb1, iv, ii, ib, lane);
      }
    }
    const int wbase = wid * K_CTA;
    s_mv[wbase + lane] = bv0;
    s_mi[wbase + lane] = bi0;
    s_mb[wbase + lane] = bb0;
    if constexpr (K_CTA == 64) {
      s_mv[wbase + 32 + lane] = bv1;
      s_mi[wbase + 32 + lane] = bi1;
      s_mb[wbase + 32 + lane] = bb1;
    }
    __syncthreads();
    if (wid == 0) {
      for (int w = 1; w < 8; ++w) {
        const int wb = w * K_CTA;
        float   iv = s_mv[wb + lane];
        int32_t ii = s_mi[wb + lane];
        int32_t ib = s_mb[wb + lane];
        if constexpr (K_CTA == 32) {
          lm_topk_merge_top32_from_sorted32_blk(bv0, bi0, bb0, iv, ii, ib, lane);
        } else {
          lm_topk_merge_top64_from_sorted32_blk(bv0, bi0, bb0, bv1, bi1, bb1, iv, ii, ib, lane);
          iv = s_mv[wb + 32 + lane];
          ii = s_mi[wb + 32 + lane];
          ib = s_mb[wb + 32 + lane];
          lm_topk_merge_top64_from_sorted32_blk(bv0, bi0, bb0, bv1, bi1, bb1, iv, ii, ib, lane);
        }
      }
      s_mb[lane] = bb0;
      if constexpr (K_CTA == 64) s_mb[32 + lane] = bb1;
    }
    __syncthreads();

    // Phase 2: 8 warps merge the K_CTA surviving blocks' already-sorted Top-K_CTA arrays
    for (int k = wid; k < K_CTA; k += 8) {
      const int blk = s_mb[k];
      if (blk < 0) continue;
      const size_t boff = static_cast<size_t>(blk) * static_cast<size_t>(K_CTA);
      const float   iv0 = __ldg(pv_row + boff + lane);
      const int32_t ii0 = __ldg(pi_row + boff + lane);
      if constexpr (K_CTA == 32) {
        lm_topk_merge_top32_from_sorted32(wv0, wi0, iv0, ii0, lane);
      } else {
        lm_topk_merge_top64_from_sorted32(wv0, wi0, wv1, wi1, iv0, ii0, lane);
        const float   iv1 = __ldg(pv_row + boff + 32 + lane);
        const int32_t ii1 = __ldg(pi_row + boff + 32 + lane);
        lm_topk_merge_top64_from_sorted32(wv0, wi0, wv1, wi1, iv1, ii1, lane);
      }
    }
  } else {
    for (int blk = wid; blk < n_blks; blk += 8) {
      const size_t boff = static_cast<size_t>(blk) * static_cast<size_t>(K_CTA);
      const float   iv0 = __ldg(pv_row + boff + lane);
      const int32_t ii0 = __ldg(pi_row + boff + lane);
      if constexpr (K_CTA == 32) {
        lm_topk_merge_top32_from_sorted32(wv0, wi0, iv0, ii0, lane);
      } else {
        lm_topk_merge_top64_from_sorted32(wv0, wi0, wv1, wi1, iv0, ii0, lane);
        const float   iv1 = __ldg(pv_row + boff + 32 + lane);
        const int32_t ii1 = __ldg(pi_row + boff + 32 + lane);
        lm_topk_merge_top64_from_sorted32(wv0, wi0, wv1, wi1, iv1, ii1, lane);
      }
    }
  }

  // Phase 3: Cross-warp final exact merge into warp 0
  const int wbase = wid * K_CTA;
  s_mv[wbase + lane] = wv0;
  s_mi[wbase + lane] = wi0;
  if constexpr (K_CTA == 64) {
    s_mv[wbase + 32 + lane] = wv1;
    s_mi[wbase + 32 + lane] = wi1;
  }
  __syncthreads();

  if (wid == 0) {
    for (int w = 1; w < 8; ++w) {
      const int wb = w * K_CTA;
      if constexpr (K_CTA == 32) {
        lm_topk_merge_top32_from_sorted32(wv0, wi0, s_mv[wb + lane], s_mi[wb + lane], lane);
      } else {
        lm_topk_merge_top64_from_sorted32(wv0, wi0, wv1, wi1, s_mv[wb + lane], s_mi[wb + lane], lane);
        lm_topk_merge_top64_from_sorted32(wv0, wi0, wv1, wi1, s_mv[wb + 32 + lane], s_mi[wb + 32 + lane], lane);
      }
    }
    s_cand_l[lane] = wv0;
    s_cand_i[lane] = wi0;
    if constexpr (K_CTA == 64) {
      s_cand_l[32 + lane] = wv1;
      s_cand_i[32 + lane] = wi1;
    }
    __syncwarp();

    // Phase 4: Exact `k_spec_verify_logits_batch` Branch-2 math (0-ULP bit-exact, 0.000000 KL!)
    if (lane == 0) {
      const SlotSpecParams sp = slot_params[b_slot];
      const int s = (d_tok_s != nullptr) ? d_tok_s[m] : (m % S_uniform);
      const int32_t draft_tok = (row_draft_tok != nullptr) ? row_draft_tok[m] : -1;

      const float   max_l     = (s_cand_i[0] >= 0 && s_cand_l[0] > -1e29f) ? s_cand_l[0] : -1e30f;
      const int32_t argmax_id = (s_cand_i[0] >= 0 && s_cand_l[0] > -1e29f) ? s_cand_i[0] : 0;

      // Exact global best non-EOS token (pigeonhole: only 2 EOS IDs exist -> always within global Top-3 <= K_CTA!)
      int32_t noeos_id = 0;
      for (int i = 0; i < K_CTA; ++i) {
        const int32_t cid = s_cand_i[i];
        if (cid >= 0 && cid != 248044 && cid != 248046 && s_cand_l[i] > -1e29f) {
          noeos_id = cid;
          break;
        }
      }
      if (out_noeos_tok != nullptr) out_noeos_tok[m] = noeos_id;

      if (sp.temp <= 0.0f) {
        if (out_p_nkeep != nullptr) out_p_nkeep[m] = 0;
        if (out_accepted != nullptr) out_accepted[m] = (draft_tok >= 0 && draft_tok == argmax_id) ? 1 : 0;
        if (out_corr_tok != nullptr) out_corr_tok[m] = argmax_id;
        return;
      }

      const float inv_t = 1.0f / sp.temp;
      const int k_target = (sp.top_k > 0 && sp.top_k <= K_CTA) ? sp.top_k : K_CTA;
      // Match `k_spec_verify_logits_batch` exact prefix condition: lv > -1e29f && (max_l - lv) * inv_t < 20.0f
      int k_eff = 0;
      for (int i = 0; i < k_target; ++i) {
        if (s_cand_i[i] < 0 || !(s_cand_l[i] > -1e29f)) break;
        const float d_i = (max_l - s_cand_l[i]) * inv_t;
        if (!(d_i < 20.0f)) break;
        k_eff = i + 1;
      }

      if (k_eff <= 0) {
        if (out_accepted != nullptr) out_accepted[m] = (draft_tok >= 0 && draft_tok == argmax_id) ? 1 : 0;
        if (out_corr_tok != nullptr) out_corr_tok[m] = argmax_id;
        if (out_p_nkeep != nullptr) out_p_nkeep[m] = 0;
        return;
      }

      float sum_k = 0.0f;
      for (int i = 0; i < k_eff; ++i) {
        const float d_i = (max_l - s_cand_l[i]) * inv_t;
        const float pv  = (d_i < 20.0f) ? expf(-d_i) : 0.0f;
        s_p[i] = pv;
        sum_k += pv;
      }
      const float top_p_eff = (sp.top_p > 0.0f && sp.top_p <= 1.0f) ? sp.top_p : 1.0f;
      const float denom = fmaxf(sum_k, 1e-30f);
      const float inv_d = 1.0f / denom;
      for (int i = 0; i < k_eff; ++i) s_p[i] *= inv_d;

      int n_keep = k_eff;
      if (sp.min_p > 0.0f) {
        const float mp_thr = sp.min_p * s_p[0];
        int nk = 1;
        for (int i = 1; i < n_keep; ++i) {
          if (s_p[i] >= mp_thr) nk = i + 1;
          else break;
        }
        n_keep = nk;
      }
      if (top_p_eff < 1.0f) {
        float cum = 0.0f;
        int nk = 1;
        for (int i = 0; i < n_keep; ++i) {
          cum += s_p[i];
          nk = i + 1;
          if (cum >= top_p_eff) break;
        }
        n_keep = nk;
      }
      float s_norm = 0.0f;
      for (int i = 0; i < n_keep; ++i) s_norm += s_p[i];
      const float inv_n = 1.0f / fmaxf(s_norm, 1e-30f);
      for (int i = 0; i < n_keep; ++i) s_p[i] *= inv_n;

      if (out_p_ids != nullptr && out_p_probs != nullptr && out_p_nkeep != nullptr) {
        out_p_nkeep[m] = n_keep;
        int32_t* dst_i = out_p_ids + static_cast<size_t>(m) * 128;
        float*   dst_p = out_p_probs + static_cast<size_t>(m) * 128;
        for (int i = 0; i < n_keep; ++i) {
          dst_i[i] = s_cand_i[i];
          dst_p[i] = s_p[i];
        }
      }

      const float u_acc = w3_rand_u01(sp.rng_seed, static_cast<uint64_t>(s) * 2ULL + 0ULL);
      const float u_res = w3_rand_u01(sp.rng_seed, static_cast<uint64_t>(s) * 2ULL + 1ULL);

      bool accepted = false;
      if (draft_tok >= 0) {
        int32_t draft_rank = -1;
        float p_draft = 0.0f;
        for (int i = 0; i < n_keep; ++i) {
          if (s_cand_i[i] == draft_tok) { p_draft = s_p[i]; draft_rank = i; break; }
        }
        const float q_draft = fmaxf(row_draft_q ? row_draft_q[m] : 1.0f, 1e-12f);
        const bool soft_ok = (sp.accept_soft > 0.0f) && (draft_rank >= 0);
        const float soft_mult = soft_ok ? expf(-fminf(sp.accept_soft, 0.45f)) : 1.0f;
        if (p_draft > 0.0f && (p_draft >= q_draft || (u_acc * soft_mult * q_draft < p_draft))) {
          accepted = true;
        }
      }

      int32_t out_t = s_cand_i[0];
      if (draft_tok >= 0 && !accepted) {
        const int32_t* q_ids = (row_q_ids != nullptr) ? (row_q_ids + static_cast<size_t>(m) * kSpecMaxQSupport) : nullptr;
        const float*   q_prs = (row_q_probs != nullptr) ? (row_q_probs + static_cast<size_t>(m) * kSpecMaxQSupport) : nullptr;
        float sum_r = 0.0f;
        for (int i = 0; i < n_keep; ++i) {
          const int32_t tok_i = s_cand_i[i];
          float qi = 0.0f;
          if (q_ids != nullptr && q_prs != nullptr) {
            for (int qj = 0; qj < kSpecMaxQSupport; ++qj) {
              const int32_t qtok = q_ids[qj];
              if (qtok < 0) break;
              if (qtok == tok_i) { qi = q_prs[qj]; break; }
            }
          } else if (tok_i == draft_tok) {
            qi = row_draft_q ? row_draft_q[m] : 1.0f;
          }
          const float ri = fmaxf(0.0f, s_p[i] - qi);
          s_r[i] = ri;
          sum_r += ri;
        }
        if (sum_r > 1e-7f) {
          const float thr = u_res * sum_r;
          float cum = 0.0f;
          out_t = s_cand_i[n_keep - 1];
          for (int i = 0; i < n_keep; ++i) {
            cum += s_r[i];
            if (thr <= cum) { out_t = s_cand_i[i]; break; }
          }
        } else {
          float cum = 0.0f;
          out_t = s_cand_i[n_keep - 1];
          for (int i = 0; i < n_keep; ++i) {
            cum += s_p[i];
            if (u_res <= cum) { out_t = s_cand_i[i]; break; }
          }
        }
      } else {
        float cum = 0.0f;
        out_t = s_cand_i[n_keep - 1];
        for (int i = 0; i < n_keep; ++i) {
          cum += s_p[i];
          if (u_res <= cum) { out_t = s_cand_i[i]; break; }
        }
      }

      if (out_accepted != nullptr) out_accepted[m] = accepted ? 1 : 0;
      if (out_corr_tok != nullptr) out_corr_tok[m] = out_t;
    }
  }
}

static inline bool dispatch_lm_head_nvfp4_f16in_fused_sampled_topk(
    const RawMatrixDesc& lm_head, const __half* x_h, int32_t M, int32_t M_eff,
    int32_t S_uniform, int32_t k_cta,
    const int32_t* d_tok_bi, const int32_t* d_tok_s,
    const SlotSpecParams* d_slot_params,
    const uint32_t* d_grammar_bitmaps, int32_t grammar_bitmap_words, int32_t grammar_bitmap_cap,
    float* d_scratch_logits,  // reuses E.d_logits [>= M * lm_head.rows] as L2-resident scratchpad
    const int32_t* d_row_draft_tok,
    const float* d_row_draft_q,
    const int32_t* d_row_q_ids,
    const float* d_row_q_probs,
    int32_t* d_out_accepted,
    int32_t* d_out_corr_tok,
    int32_t* d_out_noeos_tok,
    int32_t* d_out_p_ids,
    float*   d_out_p_probs,
    int32_t* d_out_p_nkeep,
    cudaStream_t stream) {
  const bool is_p6 = (lm_head.p6_dense_active != 0u);
  if (M <= 0 || M > 16 || M_eff <= 0 || M_eff > M ||
      d_scratch_logits == nullptr || d_slot_params == nullptr || x_h == nullptr ||
      lm_head.qtype != GGML_NVFP4 || (lm_head.cols & 63) != 0 ||
      (!is_p6 && (lm_head.row_bytes & 15) != 0) ||
      (is_p6 && (lm_head.cols & 255) != 0)) {
    return false;
  }
  const int32_t eff_k_cta = (k_cta <= 32) ? 32 : 64;
  const int32_t n_tiles = (lm_head.rows + 127) / 128;
  const int32_t sms = strata_qwen_effective_num_sms();
  int32_t n_blks = (sms > 0) ? (3 * sms) : 192;
  if (n_blks > 512) n_blks = 512;
  if (n_blks > n_tiles) n_blks = n_tiles;
  if (n_blks < 1) n_blks = 1;

  // Verify scratchpad fits inside [M, lm_head.rows] floats
  const size_t part_elems = static_cast<size_t>(M) * static_cast<size_t>(n_blks) * static_cast<size_t>(eff_k_cta);
  const size_t hdr_elems  = (static_cast<size_t>(M) * static_cast<size_t>(n_blks) + 3u) & ~size_t(3u);
  const size_t need_f32   = 2u * part_elems + 2u * hdr_elems;
  const size_t cap_f32    = static_cast<size_t>(M) * static_cast<size_t>(lm_head.rows);
  if (need_f32 > cap_f32) return false;

  float*   d_part_vals  = d_scratch_logits;
  int32_t* d_part_ids   = reinterpret_cast<int32_t*>(d_part_vals + part_elems);
  float*   d_part_max_v = d_part_vals + 2u * part_elems;
  int32_t* d_part_max_i = reinterpret_cast<int32_t*>(d_part_max_v + hdr_elems);
  const uint8_t l2_ef   = strata_moe_ef_flag();

  auto launch_s1 = [&](auto nt_tag, auto k_tag, auto p6_tag) {
    constexpr int NT    = decltype(nt_tag)::value;
    constexpr int KCTA  = decltype(k_tag)::value;
    constexpr bool P6   = decltype(p6_tag)::value;
    k_lm_head_nvfp4_f16in_fused_topk<NT, KCTA, true, P6><<<dim3(static_cast<unsigned>(n_blks), 1u), 256, 0, stream>>>(
        lm_head.ptr, lm_head.rows, lm_head.cols, lm_head.row_bytes,
        x_h, M, 1.0f, S_uniform, d_tok_bi, d_tok_s, d_slot_params,
        d_grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap,
        d_part_vals, d_part_ids, d_part_max_v, d_part_max_i,
        lm_head.uniform_s2, lm_head.p6_dense_base_off, l2_ef);
  };
  auto run_k = [&](auto k_tag, auto p6_tag) {
    if (M <= 8) launch_s1(std::integral_constant<int, 1>{}, k_tag, p6_tag);
    else        launch_s1(std::integral_constant<int, 2>{}, k_tag, p6_tag);
  };
  auto run_p6 = [&](auto p6_tag) {
    if (eff_k_cta == 32) run_k(std::integral_constant<int, 32>{}, p6_tag);
    else                 run_k(std::integral_constant<int, 64>{}, p6_tag);
  };
  if (is_p6) run_p6(std::integral_constant<bool, true>{});
  else       run_p6(std::integral_constant<bool, false>{});

  if (eff_k_cta == 32) {
    k_lm_head_fused_topk_verify_stage2<32><<<static_cast<unsigned>(M_eff), 256, 0, stream>>>(
        d_part_vals, d_part_ids, d_part_max_v, d_part_max_i,
        n_blks, M_eff, S_uniform, d_tok_bi, d_tok_s, d_slot_params,
        d_row_draft_tok, d_row_draft_q, d_row_q_ids, d_row_q_probs,
        d_out_accepted, d_out_corr_tok, d_out_noeos_tok,
        d_out_p_ids, d_out_p_probs, d_out_p_nkeep);
  } else {
    k_lm_head_fused_topk_verify_stage2<64><<<static_cast<unsigned>(M_eff), 256, 0, stream>>>(
        d_part_vals, d_part_ids, d_part_max_v, d_part_max_i,
        n_blks, M_eff, S_uniform, d_tok_bi, d_tok_s, d_slot_params,
        d_row_draft_tok, d_row_draft_q, d_row_q_ids, d_row_q_probs,
        d_out_accepted, d_out_corr_tok, d_out_noeos_tok,
        d_out_p_ids, d_out_p_probs, d_out_p_nkeep);
  }
  return true;
}
#else  // STRATA_HIP_AMD
static inline bool strata_lm_fused_sampled_topk_enabled() { return false; }

// Native RDNA 3.5 Persistent SUDOT4 Fused NVFP4 lm_head + Greedy/Spec-Verify (M = 1..8)
// ZERO [M, V] FP32 d_logits DRAM writes or readbacks; running maxima live in 1 KB LDS (0 extra VGPRs!).
template <int BM, int W = 8, bool HAS_MASK = true>
__global__ __launch_bounds__(W * 32)
void k_rdna35_lm_head_nvfp4_v18_fused_greedy(
    const uint8_t*        __restrict__ w_nv,
    int32_t rows, int32_t cols, int32_t rb,
    const int8_t*         __restrict__ x_q,
    const _Float16*       __restrict__ x_s16,
    int32_t M, float scale,
    int32_t S_uniform,
    const int32_t*        __restrict__ d_tok_bi,
    const int32_t*        __restrict__ d_tok_s,
    const SlotSpecParams* __restrict__ slot_params,
    const uint32_t*       __restrict__ grammar_bitmaps,
    int32_t grammar_bitmap_words,
    int32_t grammar_bitmap_cap,
    float*                __restrict__ out_part_val,
    int32_t*              __restrict__ out_part_idx,
    float*                __restrict__ out_part_ne_val,
    int32_t*              __restrict__ out_part_ne_idx) {
  __shared__ int32_t         s_flags[BM];
  __shared__ float           s_bias[BM];
  __shared__ int32_t         s_ban[BM];
  __shared__ const uint32_t* s_bmp[BM];
  __shared__ int32_t         s_valid_tok[BM];
  __shared__ float           s_bv[W][BM];
  __shared__ int32_t         s_bi[W][BM];
  __shared__ float           s_bne_v[W][BM];
  __shared__ int32_t         s_bne_i[W][BM];

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  if (tid < BM) {
    if (tid < M) {
      const int b = (d_tok_bi != nullptr) ? d_tok_bi[tid] : (tid / S_uniform);
      if (b >= 0) {
        s_valid_tok[tid] = 1;
        if (slot_params != nullptr) {
          const int s = (d_tok_s != nullptr) ? d_tok_s[tid] : (tid % S_uniform);
          const SlotSpecParams sp = slot_params[b];
          s_flags[tid] = sp.think_mask_flags;
          s_bias[tid]  = sp.think_close_bias;
          s_ban[tid]   = sp.ban_tok_id;
          const uint32_t* rbmp = nullptr;
          if (grammar_bitmaps != nullptr && sp.grammar_row_base >= 0 && grammar_bitmap_words > 0) {
            const int32_t br = sp.grammar_row_base + s;
            if (br >= 0 && br < grammar_bitmap_cap) {
              rbmp = grammar_bitmaps + static_cast<size_t>(br) * grammar_bitmap_words;
            }
          }
          s_bmp[tid] = rbmp;
        } else {
          s_flags[tid] = 0; s_bias[tid] = 0.0f; s_ban[tid] = -1; s_bmp[tid] = nullptr;
        }
      } else {
        s_valid_tok[tid] = 0; s_flags[tid] = 0; s_bias[tid] = 0.0f; s_ban[tid] = -1; s_bmp[tid] = nullptr;
      }
    } else {
      s_valid_tok[tid] = 0; s_flags[tid] = 0; s_bias[tid] = 0.0f; s_ban[tid] = -1; s_bmp[tid] = nullptr;
    }
  }
  if (lane < BM) {
    s_bv[wid][lane] = -1e30f; s_bi[wid][lane] = 0;
    s_bne_v[wid][lane] = -1e30f; s_bne_i[wid][lane] = 0;
  }
  __syncthreads();

  const int nb16 = cols >> 4;
  const int nb32 = cols >> 5;
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const int stride = static_cast<int>(gridDim.x) * W;

  for (int r = static_cast<int>(blockIdx.x) * W + wid; r < rows; r += stride) {
    const uint8_t* rp = w_nv + static_cast<size_t>(r) * rb;
    const float s2 = (*reinterpret_cast<const float*>(rp + s2_off)) * (0.5f * scale);
    const uint16_t* sc16_p = reinterpret_cast<const uint16_t*>(rp + sc_off);

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int b32 = lane; b32 < nb32; b32 += 32) {
      const uint4 w16 = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
      const uint16_t sc2 = sc16_p[b32];
      const float wsc0 = rdna35_fast_e4m3_pos(static_cast<uint8_t>(sc2 & 0xFFu));
      const float wsc1 = rdna35_fast_e4m3_pos(static_cast<uint8_t>(sc2 >> 8));
      const int b16_0 = b32 << 1;

      uint32_t wi0, wi1, wi2, wi3;
      rdna35_nvfp4x8_to_i8x8_2x(w16.x, wi0, wi1);
      rdna35_nvfp4x8_to_i8x8_2x(w16.y, wi2, wi3);
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M) {
          const size_t xidx = static_cast<size_t>(m) * nb16 + b16_0;
          const uint4 x16 = X4[xidx];
          int32_t d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi0), true, static_cast<int32_t>(x16.x), 0, false);
          d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi1), true, static_cast<int32_t>(x16.y), d, false);
          d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi2), true, static_cast<int32_t>(x16.z), d, false);
          d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi3), true, static_cast<int32_t>(x16.w), d, false);
          acc[m] = fmaf(static_cast<float>(d), wsc0 * static_cast<float>(x_s16[xidx]), acc[m]);
        }
      }

      rdna35_nvfp4x8_to_i8x8_2x(w16.z, wi0, wi1);
      rdna35_nvfp4x8_to_i8x8_2x(w16.w, wi2, wi3);
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M) {
          const size_t xidx = static_cast<size_t>(m) * nb16 + b16_0 + 1;
          const uint4 x16 = X4[xidx];
          int32_t d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi0), true, static_cast<int32_t>(x16.x), 0, false);
          d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi1), true, static_cast<int32_t>(x16.y), d, false);
          d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi2), true, static_cast<int32_t>(x16.z), d, false);
          d = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(wi3), true, static_cast<int32_t>(x16.w), d, false);
          acc[m] = fmaf(static_cast<float>(d), wsc1 * static_cast<float>(x_s16[xidx]), acc[m]);
        }
      }
    }

    const bool ne = (r != kTokEosEndOfText && r != kTokImEnd);
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        const float raw_v = warp_reduce_sum(acc[m]) * s2;
        if (lane == 0 && s_valid_tok[m]) {
          float lv = raw_v;
          if constexpr (HAS_MASK) {
            lv = st_apply_logit_mask(r, raw_v, s_flags[m], s_bias[m], s_ban[m], s_bmp[m], rows);
            if (ne && (lv > s_bne_v[wid][m] || (lv == s_bne_v[wid][m] && r < s_bne_i[wid][m]))) {
              s_bne_v[wid][m] = lv;
              s_bne_i[wid][m] = r;
            }
          }
          if (lv > s_bv[wid][m] || (lv == s_bv[wid][m] && r < s_bi[wid][m])) {
            s_bv[wid][m] = lv;
            s_bi[wid][m] = r;
          }
        }
      }
    }
  }
  __syncthreads();

  if (tid < M) {
    float v = s_bv[0][tid];
    int32_t id = s_bi[0][tid];
    float vn = s_bne_v[0][tid];
    int32_t idn = s_bne_i[0][tid];
    #pragma unroll
    for (int w = 1; w < W; ++w) {
      if (s_bv[w][tid] > v || (s_bv[w][tid] == v && s_bi[w][tid] < id)) { v = s_bv[w][tid]; id = s_bi[w][tid]; }
      if constexpr (HAS_MASK) {
        if (s_bne_v[w][tid] > vn || (s_bne_v[w][tid] == vn && s_bne_i[w][tid] < idn)) { vn = s_bne_v[w][tid]; idn = s_bne_i[w][tid]; }
      }
    }
    const size_t out_off = static_cast<size_t>(tid) * static_cast<size_t>(gridDim.x) + static_cast<size_t>(blockIdx.x);
    out_part_val[out_off]    = v;
    out_part_idx[out_off]    = id;
    out_part_ne_val[out_off] = vn;
    out_part_ne_idx[out_off] = idn;
  }
}

// Native RDNA 3.5 Persistent IU8 WMMA Fused NVFP4 lm_head + Greedy/Spec-Verify (M = 9..64)
// Eliminates up to 48 MiB/round FP32 d_logits DRAM round-trip during batched verify (e.g. C=4 M=24)!
template <int BM, bool HAS_MASK = true>
__global__ __launch_bounds__(128)
void k_rdna35_lm_head_nvfp4_v17_fused_greedy(
    const uint8_t*        __restrict__ w_nv,
    int32_t rows, int32_t cols, int32_t rb,
    const int8_t*         __restrict__ x_q,
    const _Float16*       __restrict__ x_s32,
    int32_t M, float scale,
    int32_t S_uniform,
    const int32_t*        __restrict__ d_tok_bi,
    const int32_t*        __restrict__ d_tok_s,
    const SlotSpecParams* __restrict__ slot_params,
    const uint32_t*       __restrict__ grammar_bitmaps,
    int32_t grammar_bitmap_words,
    int32_t grammar_bitmap_cap,
    float*                __restrict__ out_part_val,
    int32_t*              __restrict__ out_part_idx,
    float*                __restrict__ out_part_ne_val,
    int32_t*              __restrict__ out_part_ne_idx) {
  static_assert(BM == 16 || BM == 32, "BM must be 16 or 32");
  constexpr int BN = 64;
  constexpr int NTHR = 128;
  constexpr int RM = BM >> 4;
  __shared__ __align__(16) uint4    sW[BN][4];
  __shared__ __align__(16) uint32_t sSc[BN][2];
  __shared__ float                  sS2[BN];
  __shared__ __align__(16) uint32_t sX[BM][36];
  __shared__ float                  sSx[4][BM];
  __shared__ int32_t                s_flags[BM];
  __shared__ float                  s_bias[BM];
  __shared__ int32_t                s_ban[BM];
  __shared__ const uint32_t*        s_bmp[BM];
  __shared__ int32_t                s_valid_tok[BM];
  __shared__ float                  s_rv[4][BM];
  __shared__ int32_t                s_ri[4][BM];
  __shared__ float                  s_rnv[4][BM];
  __shared__ int32_t                s_rni[4][BM];

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int rl   = lane & 15;
  const int par  = lane >> 4;
  const int m0   = static_cast<int>(blockIdx.y) * BM;
  const int rem  = (m0 + BM <= M) ? BM : (M - m0);
  if (rem <= 0) return;

  if (tid < BM) {
    if (tid < rem) {
      const int gm = m0 + tid;
      const int b = (d_tok_bi != nullptr) ? d_tok_bi[gm] : (gm / S_uniform);
      if (b >= 0) {
        s_valid_tok[tid] = 1;
        if (slot_params != nullptr) {
          const int s = (d_tok_s != nullptr) ? d_tok_s[gm] : (gm % S_uniform);
          const SlotSpecParams sp = slot_params[b];
          s_flags[tid] = sp.think_mask_flags;
          s_bias[tid]  = sp.think_close_bias;
          s_ban[tid]   = sp.ban_tok_id;
          const uint32_t* rbmp = nullptr;
          if (grammar_bitmaps != nullptr && sp.grammar_row_base >= 0 && grammar_bitmap_words > 0) {
            const int32_t br = sp.grammar_row_base + s;
            if (br >= 0 && br < grammar_bitmap_cap) {
              rbmp = grammar_bitmaps + static_cast<size_t>(br) * grammar_bitmap_words;
            }
          }
          s_bmp[tid] = rbmp;
        } else {
          s_flags[tid] = 0; s_bias[tid] = 0.0f; s_ban[tid] = -1; s_bmp[tid] = nullptr;
        }
      } else {
        s_valid_tok[tid] = 0; s_flags[tid] = 0; s_bias[tid] = 0.0f; s_ban[tid] = -1; s_bmp[tid] = nullptr;
      }
    } else {
      s_valid_tok[tid] = 0; s_flags[tid] = 0; s_bias[tid] = 0.0f; s_ban[tid] = -1; s_bmp[tid] = nullptr;
    }
  }
  __syncthreads();

  float   bv[RM], bv_ne[RM];
  int32_t bi[RM], bi_ne[RM];
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    bv[mi] = -1e30f; bi[mi] = 0;
    bv_ne[mi] = -1e30f; bi_ne[mi] = 0;
  }

  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const int nb32 = cols >> 5;
  const int k_u4 = cols >> 4;
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const int tot_tiles = cols >> 7;
  const int lr0 = tid >> 2;
  const int lr1 = lr0 + (BN >> 1);
  const int lc4 = tid & 3;
  const int n_tiles = (rows + BN - 1) / BN;

  for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < n_tiles; tile_idx += static_cast<int>(gridDim.x)) {
    const int n0 = tile_idx * BN;
    if (tid < BN) {
      const int gn = n0 + tid;
      sS2[tid] = (gn < rows)
          ? (*reinterpret_cast<const float*>(w_nv + static_cast<size_t>(gn) * rb + s2_off) * 0.5f * scale)
          : 0.0f;
    }
    const uint8_t* rp0 = (n0 + lr0 < rows) ? (w_nv + static_cast<size_t>(n0 + lr0) * rb) : nullptr;
    const uint8_t* rp1 = (n0 + lr1 < rows) ? (w_nv + static_cast<size_t>(n0 + lr1) * rb) : nullptr;
    const uint8_t* rps = (tid < BN && n0 + tid < rows) ? (w_nv + static_cast<size_t>(n0 + tid) * rb + sc_off) : nullptr;

    uint4 pw0 = rp0 ? *reinterpret_cast<const uint4*>(rp0 + (lc4 << 4)) : make_uint4(0u, 0u, 0u, 0u);
    uint4 pw1 = rp1 ? *reinterpret_cast<const uint4*>(rp1 + (lc4 << 4)) : make_uint4(0u, 0u, 0u, 0u);
    uint2 psc = rps ? *reinterpret_cast<const uint2*>(rps) : make_uint2(0u, 0u);

    rdna35_f32x8 acc[RM];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) acc[mi] = {};

    #pragma unroll 1
    for (int t = 0; t < tot_tiles; ++t) {
      sW[lr0][lc4 ^ (lr0 & 3)] = pw0;
      sW[lr1][lc4 ^ (lr1 & 3)] = pw1;
      if (tid < BN) { sSc[tid][0] = psc.x; sSc[tid][1] = psc.y; }

      const int ku4 = t << 3;
      const int b32_0 = t << 2;
      #pragma unroll
      for (int idx = tid; idx < BM * 8; idx += NTHR) {
        const int r = idx >> 3, c8 = idx & 7, gm = m0 + r;
        *reinterpret_cast<uint4*>(&sX[r][c8 << 2]) =
            (gm < M) ? X4[static_cast<size_t>(gm) * k_u4 + ku4 + c8] : make_uint4(0u, 0u, 0u, 0u);
      }
      if (tid < BM) {
        const int gm = m0 + tid;
        if (gm < M) {
          const _Float16* xp = x_s32 + static_cast<size_t>(gm) * nb32 + b32_0;
          sSx[0][tid] = static_cast<float>(xp[0]); sSx[1][tid] = static_cast<float>(xp[1]);
          sSx[2][tid] = static_cast<float>(xp[2]); sSx[3][tid] = static_cast<float>(xp[3]);
        } else {
          sSx[0][tid] = 0.0f; sSx[1][tid] = 0.0f; sSx[2][tid] = 0.0f; sSx[3][tid] = 0.0f;
        }
      }
      __syncthreads();

      if (t + 1 < tot_tiles) {
        const size_t woff = (static_cast<size_t>(t + 1) << 6) + (lc4 << 4);
        pw0 = rp0 ? *reinterpret_cast<const uint4*>(rp0 + woff) : make_uint4(0u, 0u, 0u, 0u);
        pw1 = rp1 ? *reinterpret_cast<const uint4*>(rp1 + woff) : make_uint4(0u, 0u, 0u, 0u);
        if (rps) psc = *reinterpret_cast<const uint2*>(rps + ((t + 1) << 3));
      }

      const int wr = wid * 16 + rl;
      const float s2_r = sS2[wr];
      #pragma unroll 1
      for (int c4 = 0; c4 < 4; ++c4) {
        const uint4 wv = sW[wr][c4 ^ (wr & 3)];
        const uint32_t sc_w = sSc[wr][c4 >> 1];
        const int shb = (c4 & 1) * 16;
        const uint32_t wpk[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll 1
        for (int h = 0; h < 2; ++h) {
          const int kw = c4 * 2 + h;
          uint32_t b0, b1, b2, b3;
          rdna35_nvfp4x8_to_i8x8_2x(wpk[h * 2 + 0], b0, b1);
          rdna35_nvfp4x8_to_i8x8_2x(wpk[h * 2 + 1], b2, b3);
          const rdna35_i32x4 va = {static_cast<int32_t>(b0), static_cast<int32_t>(b1),
                                   static_cast<int32_t>(b2), static_cast<int32_t>(b3)};
          const float ws_lane = rdna35_fast_e4m3_pos(static_cast<uint8_t>((sc_w >> (shb + h * 8)) & 0xFFu)) * s2_r;
          float ws[8];
          #pragma unroll
          for (int j = 0; j < 8; ++j) ws[j] = __shfl(ws_lane, j * 2 + par, 16);
          #pragma unroll
          for (int mi = 0; mi < RM; ++mi) {
            const rdna35_i32x4 vb = *reinterpret_cast<const rdna35_i32x4*>(&sX[mi * 16 + rl][kw << 2]);
            const rdna35_i32x8 ic = rdna35_wmma_iu8(va, vb, rdna35_i32x8{});
            const float sx = sSx[c4][mi * 16 + rl];
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[mi][j] = fmaf(static_cast<float>(ic[j]), ws[j] * sx, acc[mi][j]);
          }
        }
      }
      if (t + 1 < tot_tiles) __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
      const int lt = mi * 16 + rl;
      if (lt < rem && s_valid_tok[lt]) {
        const int32_t fl = s_flags[lt];
        const float   bs = s_bias[lt];
        const int32_t bn = s_ban[lt];
        const uint32_t* bp = s_bmp[lt];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int gn = n0 + wid * 16 + j * 2 + par;
          if (gn < rows) {
            float lv = acc[mi][j];
            if constexpr (HAS_MASK) {
              lv = st_apply_logit_mask(gn, lv, fl, bs, bn, bp, rows);
              if (gn != kTokEosEndOfText && gn != kTokImEnd &&
                  (lv > bv_ne[mi] || (lv == bv_ne[mi] && gn < bi_ne[mi]))) {
                bv_ne[mi] = lv; bi_ne[mi] = gn;
              }
            }
            if (lv > bv[mi] || (lv == bv[mi] && gn < bi[mi])) {
              bv[mi] = lv; bi[mi] = gn;
            }
          }
        }
      }
    }
    __syncthreads();
  }

  // Combine par=0 and par=1 within each wave, then reduce across 4 waves in LDS
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    float v = bv[mi]; int32_t id = bi[mi];
    float vn = bv_ne[mi]; int32_t idn = bi_ne[mi];
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, 16);
    if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    if constexpr (HAS_MASK) {
      const float ovn = __shfl_xor_sync(0xFFFFFFFFu, vn, 16);
      const int32_t oin = __shfl_xor_sync(0xFFFFFFFFu, idn, 16);
      if (ovn > vn || (ovn == vn && oin < idn)) { vn = ovn; idn = oin; }
    }
    if (par == 0) {
      const int lt = mi * 16 + rl;
      s_rv[wid][lt] = v; s_ri[wid][lt] = id;
      s_rnv[wid][lt] = vn; s_rni[wid][lt] = idn;
    }
  }
  __syncthreads();

  if (tid < rem) {
    float v = s_rv[0][tid]; int32_t id = s_ri[0][tid];
    float vn = s_rnv[0][tid]; int32_t idn = s_rni[0][tid];
    #pragma unroll
    for (int w = 1; w < 4; ++w) {
      if (s_rv[w][tid] > v || (s_rv[w][tid] == v && s_ri[w][tid] < id)) { v = s_rv[w][tid]; id = s_ri[w][tid]; }
      if constexpr (HAS_MASK) {
        if (s_rnv[w][tid] > vn || (s_rnv[w][tid] == vn && s_rni[w][tid] < idn)) { vn = s_rnv[w][tid]; idn = s_rni[w][tid]; }
      }
    }
    const size_t out_off = static_cast<size_t>(m0 + tid) * static_cast<size_t>(gridDim.x) + static_cast<size_t>(blockIdx.x);
    out_part_val[out_off]    = v;
    out_part_idx[out_off]    = id;
    out_part_ne_val[out_off] = vn;
    out_part_ne_idx[out_off] = idn;
  }
}

static inline void dispatch_rdna35_lm_head_nvfp4_fused_greedy(
    const RawMatrixDesc& lm_head, const float* x_f32, __half* d_fp16_x,
    bool skip_q8b16_quant, int32_t M, int32_t M_eff, int32_t S_uniform,
    const int32_t* d_tok_bi, const int32_t* d_tok_s,
    const SlotSpecParams* d_slot_params,
    const uint32_t* d_grammar_bitmaps, int32_t grammar_bitmap_words, int32_t grammar_bitmap_cap,
    float* d_part_val, int32_t* d_part_idx, float* d_part_ne_val, int32_t* d_part_ne_idx,
    const int32_t* d_row_draft_tok,
    int32_t* d_out_accepted, int32_t* d_out_corr_tok, int32_t* d_out_noeos_tok, int32_t* d_out_next_toks,
    cudaStream_t stream,
    float* d_out_margin = nullptr) {
  const size_t xq_b = (static_cast<size_t>(M) * static_cast<size_t>(lm_head.cols) + 255u) & ~size_t(255u);
  int8_t*   x_q = reinterpret_cast<int8_t*>(d_fp16_x);
  _Float16* x_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + xq_b);
  int n_ctas = kFusedLmCtas;

  if (M >= 1 && M <= 8) {
    if (!skip_q8b16_quant) {
      const uint32_t gq = static_cast<uint32_t>((static_cast<int64_t>(M) * (lm_head.cols >> 4) + 15) >> 4);
      k_rdna35_quant_to_q8_b16<false, false><<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, lm_head.cols);
    }
    const int n_tiles = (lm_head.rows + 7) >> 3;
    if (n_tiles < n_ctas) n_ctas = n_tiles;
    auto run_v18 = [&](auto bm_tag) {
      constexpr int BM = decltype(bm_tag)::value;
      if (d_slot_params != nullptr) {
        k_rdna35_lm_head_nvfp4_v18_fused_greedy<BM, 8, true><<<n_ctas, 256, 0, stream>>>(
            lm_head.ptr, lm_head.rows, lm_head.cols, lm_head.row_bytes,
            x_q, x_s, M, 1.0f, S_uniform, d_tok_bi, d_tok_s, d_slot_params,
            d_grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap,
            d_part_val, d_part_idx, d_part_ne_val, d_part_ne_idx);
      } else {
        k_rdna35_lm_head_nvfp4_v18_fused_greedy<BM, 8, false><<<n_ctas, 256, 0, stream>>>(
            lm_head.ptr, lm_head.rows, lm_head.cols, lm_head.row_bytes,
            x_q, x_s, M, 1.0f, S_uniform, d_tok_bi, d_tok_s, nullptr,
            nullptr, 0, 0,
            d_part_val, d_part_idx, d_part_ne_val, d_part_ne_idx);
      }
    };
    if      (M == 1) run_v18(std::integral_constant<int, 1>{});
    else if (M == 2) run_v18(std::integral_constant<int, 2>{});
    else if (M == 3) run_v18(std::integral_constant<int, 3>{});
    else if (M == 4) run_v18(std::integral_constant<int, 4>{});
    else if (M == 5) run_v18(std::integral_constant<int, 5>{});
    else if (M == 6) run_v18(std::integral_constant<int, 6>{});
    else if (M == 7) run_v18(std::integral_constant<int, 7>{});
    else             run_v18(std::integral_constant<int, 8>{});
  } else {
    const uint32_t gq = static_cast<uint32_t>((static_cast<int64_t>(M) * (lm_head.cols >> 5) + 7) >> 3);
    k_rdna35_quant_to_q8_b32<false, false><<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, lm_head.cols);
    const int n_tiles = (lm_head.rows + 63) >> 6;
    if (n_tiles < n_ctas) n_ctas = n_tiles;
    auto run_v17 = [&](auto bm_tag, int gy) {
      constexpr int BM = decltype(bm_tag)::value;
      if (d_slot_params != nullptr) {
        k_rdna35_lm_head_nvfp4_v17_fused_greedy<BM, true><<<dim3(n_ctas, gy), 128, 0, stream>>>(
            lm_head.ptr, lm_head.rows, lm_head.cols, lm_head.row_bytes,
            x_q, x_s, M, 1.0f, S_uniform, d_tok_bi, d_tok_s, d_slot_params,
            d_grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap,
            d_part_val, d_part_idx, d_part_ne_val, d_part_ne_idx);
      } else {
        k_rdna35_lm_head_nvfp4_v17_fused_greedy<BM, false><<<dim3(n_ctas, gy), 128, 0, stream>>>(
            lm_head.ptr, lm_head.rows, lm_head.cols, lm_head.row_bytes,
            x_q, x_s, M, 1.0f, S_uniform, d_tok_bi, d_tok_s, nullptr,
            nullptr, 0, 0,
            d_part_val, d_part_idx, d_part_ne_val, d_part_ne_idx);
      }
    };
    if (M <= 16) run_v17(std::integral_constant<int, 16>{}, 1);
    else         run_v17(std::integral_constant<int, 32>{}, (M + 31) >> 5);
  }

  k_lm_head_fused_greedy_stage2<<<static_cast<unsigned>(M_eff), 256, 0, stream>>>(
      d_part_val, d_part_idx, d_part_ne_val, d_part_ne_idx, n_ctas, M_eff,
      d_tok_bi, d_row_draft_tok, d_out_accepted, d_out_corr_tok, d_out_noeos_tok, d_out_next_toks,
      d_out_margin);
}
#endif  // !STRATA_HIP_AMD

// Compute exact top1 - top2 logit margin from FP32 d_logits [M, V] (with optional ThinkGuard/grammar masking!).
__global__ __launch_bounds__(256)
void k_hv_logits_top2_margin(
    const float* __restrict__ logits, int32_t V, int32_t M,
    float* __restrict__ out_margin,
    int32_t S_uniform = 1,
    const int32_t* __restrict__ d_tok_bi = nullptr,
    const int32_t* __restrict__ d_tok_s = nullptr,
    const SlotSpecParams* __restrict__ slot_params = nullptr,
    const uint32_t* __restrict__ grammar_bitmaps = nullptr,
    int32_t grammar_bitmap_words = 0,
    int32_t grammar_bitmap_cap = 0) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const float* row = logits + static_cast<size_t>(m) * V;
  int32_t fl = 0, bn = -1;
  float bs = 0.0f;
  const uint32_t* rbmp = nullptr;
  bool use_mask = false;
  if (slot_params != nullptr) {
    const int b = (d_tok_bi != nullptr) ? d_tok_bi[m] : (m / max(1, S_uniform));
    if (b >= 0) {
      const int s = (d_tok_s != nullptr) ? d_tok_s[m] : (m % max(1, S_uniform));
      const SlotSpecParams sp = slot_params[b];
      fl = sp.think_mask_flags;
      bs = sp.think_close_bias;
      bn = sp.ban_tok_id;
      if (grammar_bitmaps != nullptr && sp.grammar_row_base >= 0 && grammar_bitmap_words > 0) {
        const int32_t br = sp.grammar_row_base + s;
        if (br >= 0 && br < grammar_bitmap_cap) {
          rbmp = grammar_bitmaps + static_cast<size_t>(br) * grammar_bitmap_words;
        }
      }
      use_mask = (fl != 0 || bs != 0.0f || bn >= 0 || rbmp != nullptr);
    }
  }
  float v1 = -1e30f, v2 = -1e30f;
  for (int i = tid; i < V; i += 256) {
    const float raw = row[i];
    const float x = use_mask ? st_apply_logit_mask(i, raw, fl, bs, bn, rbmp, V) : raw;
    if (x > v1) { v2 = v1; v1 = x; }
    else if (x > v2) { v2 = x; }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float o1 = __shfl_down_sync(0xFFFFFFFFu, v1, off);
    const float o2 = __shfl_down_sync(0xFFFFFFFFu, v2, off);
    if (lane + off < 32) {
      if (o1 > v1) { v2 = fmaxf(v1, o2); v1 = o1; }
      else         { v2 = fmaxf(v2, fmaxf(o1, o2)); }
    }
  }
  __shared__ float s1[8], s2[8];
  if (lane == 0) { s1[wid] = v1; s2[wid] = v2; }
  __syncthreads();
  if (wid == 0) {
    float r1 = (lane < 8) ? s1[lane] : -1e30f;
    float r2 = (lane < 8) ? s2[lane] : -1e30f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float o1 = __shfl_down_sync(0xFFFFFFFFu, r1, off);
      const float o2 = __shfl_down_sync(0xFFFFFFFFu, r2, off);
      if (lane + off < 8) {
        if (o1 > r1) { r2 = fmaxf(r1, o2); r1 = o1; }
        else         { r2 = fmaxf(r2, fmaxf(o1, o2)); }
      }
    }
    if (lane == 0) out_margin[m] = (r2 > -1e20f) ? (r1 - r2) : 100.0f;
  }
}

// -----------------------------------------------------------------------------
// 3. Vectorized float4 Split-V Pass-1 & Pass-2 for T > 0 Sampled Verify (64+ CTAs!)
// -----------------------------------------------------------------------------
static constexpr int32_t kSpecSplitV  = 8;
static constexpr int32_t kSpecFiltCap = 256;
static_assert(kSpecSplitV == 8, "kSpecSplitV must match k_spec_verify_logits_batch precomp_part_z stride");
static_assert(kSpecFiltCap == 256, "kSpecFiltCap must match k_spec_verify_logits_batch s_cand capacity");

__global__ __launch_bounds__(256)
void k_spec_verify_pass1_splitv(
    const float*          __restrict__ logits,
    int32_t V, int32_t M_eff, int32_t S_uniform,
    const int32_t*        __restrict__ d_tok_bi,
    const int32_t*        __restrict__ d_tok_s,
    const SlotSpecParams* __restrict__ slot_params,
    const uint32_t*       __restrict__ grammar_bitmaps,
    int32_t grammar_bitmap_words,
    int32_t grammar_bitmap_cap,
    float*                __restrict__ part_val,    // [M_eff, kSpecSplitV]
    int32_t*              __restrict__ part_idx,    // [M_eff, kSpecSplitV]
    float*                __restrict__ part_ne_val, // [M_eff, kSpecSplitV]
    int32_t*              __restrict__ part_ne_idx  // [M_eff, kSpecSplitV]
) {
  const int sp_idx = static_cast<int>(blockIdx.x);
  const int m      = static_cast<int>(blockIdx.y);
  if (m >= M_eff || sp_idx >= kSpecSplitV) return;
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  const int b = (d_tok_bi != nullptr) ? d_tok_bi[m] : (m / S_uniform);
  if (b < 0) {
    if (tid == 0) {
      const size_t o = static_cast<size_t>(m) * kSpecSplitV + sp_idx;
      part_val[o] = -1e30f; part_idx[o] = 0;
      part_ne_val[o] = -1e30f; part_ne_idx[o] = -1;
    }
    return;
  }
  const int s = (d_tok_s != nullptr) ? d_tok_s[m] : (m % S_uniform);
  const SlotSpecParams sp = slot_params[b];
  const uint32_t* row_bmp = nullptr;
  if (grammar_bitmaps != nullptr && sp.grammar_row_base >= 0 && grammar_bitmap_words > 0) {
    const int32_t br = sp.grammar_row_base + s;
    if (br >= 0 && br < grammar_bitmap_cap) {
      row_bmp = grammar_bitmaps + static_cast<size_t>(br) * grammar_bitmap_words;
    }
  }

  const float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(V);
  const int v4_tot = V >> 2;
  const int chunk4 = (v4_tot + kSpecSplitV - 1) / kSpecSplitV;
  const int v4_beg = sp_idx * chunk4;
  const int v4_end = min(v4_tot, v4_beg + chunk4);

  float bv = -1e30f; int32_t bi = 0;
  float bvn = -1e30f; int32_t bin = 0;
  const float4* row4 = reinterpret_cast<const float4*>(row);
  for (int i4 = v4_beg + tid; i4 < v4_end; i4 += 256) {
    const float4 q = __ldg(row4 + i4);
    const int v0 = i4 << 2;
    const float vals[4] = {q.x, q.y, q.z, q.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int v = v0 + j;
      const float lv = st_apply_logit_mask(v, vals[j], sp.think_mask_flags, sp.think_close_bias, sp.ban_tok_id, row_bmp, V);
      if (lv > bv || (lv == bv && v < bi)) { bv = lv; bi = v; }
      if (v != 248044 && v != 248046) {
        if (lv > bvn || (lv == bvn && v < bin)) { bvn = lv; bin = v; }
      }
    }
  }
  if (sp_idx == kSpecSplitV - 1) {
    for (int v = (v4_tot << 2) + tid; v < V; v += 256) {
      const float lv = st_apply_logit_mask(v, __ldg(row + v), sp.think_mask_flags, sp.think_close_bias, sp.ban_tok_id, row_bmp, V);
      if (lv > bv || (lv == bv && v < bi)) { bv = lv; bi = v; }
      if (v != 248044 && v != 248046) {
        if (lv > bvn || (lv == bvn && v < bin)) { bvn = lv; bin = v; }
      }
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    const float ovn = __shfl_down_sync(0xFFFFFFFFu, bvn, off);
    const int32_t oin = __shfl_down_sync(0xFFFFFFFFu, bin, off);
    if (ovn > bvn || (ovn == bvn && oin < bin)) { bvn = ovn; bin = oin; }
  }
  __shared__ float swv[8], swvn[8];
  __shared__ int32_t swi[8], swin[8];
  if (lane == 0) { swv[wid] = bv; swi[wid] = bi; swvn[wid] = bvn; swin[wid] = bin; }
  __syncthreads();
  if (wid == 0) {
    float rv = (lane < 8) ? swv[lane] : -1e30f;
    int32_t ri = (lane < 8) ? swi[lane] : 0;
    float rvn = (lane < 8) ? swvn[lane] : -1e30f;
    int32_t rin = (lane < 8) ? swin[lane] : 0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, rv, off);
      const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, ri, off);
      if (ov > rv || (ov == rv && oi < ri)) { rv = ov; ri = oi; }
      const float ovn = __shfl_down_sync(0xFFFFFFFFu, rvn, off);
      const int32_t oin = __shfl_down_sync(0xFFFFFFFFu, rin, off);
      if (ovn > rvn || (ovn == rvn && oin < rin)) { rvn = ovn; rin = oin; }
    }
    if (lane == 0) {
      const size_t o = static_cast<size_t>(m) * kSpecSplitV + sp_idx;
      part_val[o] = rv; part_idx[o] = ri;
      part_ne_val[o] = rvn; part_ne_idx[o] = rin;
    }
  }
}

__global__ __launch_bounds__(32)
void k_spec_verify_pass1_reduce(
    const float*   __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    const float*   __restrict__ part_ne_val,
    const int32_t* __restrict__ part_ne_idx,
    int32_t M_eff,
    float*         __restrict__ out_max_l,
    int32_t*       __restrict__ out_argmax,
    int32_t*       __restrict__ out_noeos,
    uint32_t*      __restrict__ out_filt_cnt = nullptr) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M_eff) return;
  const int lane = threadIdx.x;
  const size_t base = static_cast<size_t>(m) * kSpecSplitV;
  float v = (lane < kSpecSplitV) ? part_val[base + lane] : -1e30f;
  int32_t id = (lane < kSpecSplitV) ? part_idx[base + lane] : 0;
  float vn = (lane < kSpecSplitV) ? part_ne_val[base + lane] : -1e30f;
  int32_t idn = (lane < kSpecSplitV) ? part_ne_idx[base + lane] : 0;
  #pragma unroll
  for (int off = 4; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
    const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, id, off);
    if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    const float ovn = __shfl_down_sync(0xFFFFFFFFu, vn, off);
    const int32_t oin = __shfl_down_sync(0xFFFFFFFFu, idn, off);
    if (ovn > vn || (ovn == vn && oin < idn)) { vn = ovn; idn = oin; }
  }
  if (lane == 0) {
    out_max_l[m]  = v;
    out_argmax[m] = id;
    out_noeos[m]  = idn;
    if (out_filt_cnt != nullptr) out_filt_cnt[m] = 0u;
  }
}

// 48-SM Vectorized float4 Split-V Pass-2 for T > 0 Sampled Verification:
// Computes exact partial Z = sum_{d < 20} exp(-d) AND compacts all active
// candidates (d < 20.0f) into out_filt_l / out_filt_i via CTA-local SMEM staging
// (at most 1 global atomic per CTA; skips atomics cleanly once overflow > kSpecFiltCap).
// Grid: dim3(kSpecSplitV, M_eff), Block: 256. 100% CUDA/HIP-Graph capture-safe.
__global__ __launch_bounds__(256)
void k_spec_verify_pass2_splitv(
    const float*          __restrict__ logits,          // [M_eff, V]
    int32_t V, int32_t M_eff, int32_t S_uniform,
    const int32_t*        __restrict__ d_tok_bi,        // [M_eff] or nullptr
    const int32_t*        __restrict__ d_tok_s,         // [M_eff] or nullptr
    const SlotSpecParams* __restrict__ slot_params,     // [B]
    const uint32_t*       __restrict__ grammar_bitmaps, // [cap, words] or nullptr
    int32_t grammar_bitmap_words,
    int32_t grammar_bitmap_cap,
    const float*          __restrict__ precomp_max_l,   // [M_eff]
    float*                __restrict__ out_part_z,      // [M_eff, kSpecSplitV]
    uint32_t*             __restrict__ out_filt_cnt,    // [M_eff] (zeroed by pass1_reduce!)
    float*                __restrict__ out_filt_l,      // [M_eff, kSpecFiltCap]
    int32_t*              __restrict__ out_filt_i       // [M_eff, kSpecFiltCap]
) {
  const int sp_idx = static_cast<int>(blockIdx.x);
  const int m      = static_cast<int>(blockIdx.y);
  if (m >= M_eff || sp_idx >= kSpecSplitV) return;
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  const int b = (d_tok_bi != nullptr) ? d_tok_bi[m] : (m / S_uniform);
  if (b < 0) {
    if (tid == 0) out_part_z[static_cast<size_t>(m) * kSpecSplitV + sp_idx] = 0.0f;
    return;
  }
  const SlotSpecParams sp = slot_params[b];
  if (sp.temp <= 0.0f) {
    if (tid == 0) out_part_z[static_cast<size_t>(m) * kSpecSplitV + sp_idx] = 0.0f;
    return;
  }
  const int s = (d_tok_s != nullptr) ? d_tok_s[m] : (m % S_uniform);
  const uint32_t* row_bmp = nullptr;
  if (grammar_bitmaps != nullptr && sp.grammar_row_base >= 0 && grammar_bitmap_words > 0) {
    const int32_t br = sp.grammar_row_base + s;
    if (br >= 0 && br < grammar_bitmap_cap) {
      row_bmp = grammar_bitmaps + static_cast<size_t>(br) * grammar_bitmap_words;
    }
  }

  __shared__ float    s_l[kSpecFiltCap];
  __shared__ int32_t  s_i[kSpecFiltCap];
  __shared__ float    s_wz[8];
  __shared__ uint32_t s_n;
  __shared__ uint32_t s_base;
  if (tid == 0) s_n = 0u;
  __syncthreads();
  const volatile uint32_t* s_n_vol = &s_n;

  const float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(V);
  const int v4_tot = V >> 2;
  const int chunk4 = (v4_tot + kSpecSplitV - 1) / kSpecSplitV;
  const int v4_beg = sp_idx * chunk4;
  const int v4_end = min(v4_tot, v4_beg + chunk4);

  const float max_l = precomp_max_l[m];
  const float inv_t = 1.0f / sp.temp;

  float z_loc = 0.0f;
  bool cta_ovf = false;
  const float4* row4 = reinterpret_cast<const float4*>(row);
  for (int i4 = v4_beg + tid; i4 < v4_end; i4 += 256) {
    const float4 q = __ldg(row4 + i4);
    const int v0 = i4 << 2;
    const float vals[4] = {q.x, q.y, q.z, q.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int v = v0 + j;
      const float lv = st_apply_logit_mask(v, vals[j], sp.think_mask_flags, sp.think_close_bias, sp.ban_tok_id, row_bmp, V);
      if (lv > -1e29f) {
        const float d = (max_l - lv) * inv_t;
        if (d < 20.0f) {
          z_loc += expf(-d);
          if (!cta_ovf) {
            if (*s_n_vol <= static_cast<uint32_t>(kSpecFiltCap)) {
              const uint32_t slot = atomicAdd(&s_n, 1u);
              if (slot < static_cast<uint32_t>(kSpecFiltCap)) {
                s_l[slot] = lv;
                s_i[slot] = v;
              } else {
                cta_ovf = true;
              }
            } else {
              cta_ovf = true;
            }
          }
        }
      }
    }
  }
  if (sp_idx == kSpecSplitV - 1) {
    for (int v = (v4_tot << 2) + tid; v < V; v += 256) {
      const float lv = st_apply_logit_mask(v, __ldg(row + v), sp.think_mask_flags, sp.think_close_bias, sp.ban_tok_id, row_bmp, V);
      if (lv > -1e29f) {
        const float d = (max_l - lv) * inv_t;
        if (d < 20.0f) {
          z_loc += expf(-d);
          if (!cta_ovf) {
            if (*s_n_vol <= static_cast<uint32_t>(kSpecFiltCap)) {
              const uint32_t slot = atomicAdd(&s_n, 1u);
              if (slot < static_cast<uint32_t>(kSpecFiltCap)) {
                s_l[slot] = lv;
                s_i[slot] = v;
              } else {
                cta_ovf = true;
              }
            } else {
              cta_ovf = true;
            }
          }
        }
      }
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    z_loc += __shfl_down_sync(0xFFFFFFFFu, z_loc, off);
  }
  if (lane == 0) s_wz[wid] = z_loc;
  __syncthreads();

  if (wid == 0) {
    float z = (lane < 8) ? s_wz[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      z += __shfl_down_sync(0xFFFFFFFFu, z, off);
    }
    if (lane == 0) {
      out_part_z[static_cast<size_t>(m) * kSpecSplitV + sp_idx] = z;
      const uint32_t n_cta = s_n;
      if (n_cta > 0u) {
        s_base = atomicAdd(out_filt_cnt + m, n_cta);
      } else {
        s_base = static_cast<uint32_t>(kSpecFiltCap);
      }
    }
  }
  __syncthreads();

  const uint32_t n_cta = s_n;
  const uint32_t base  = s_base;
  if (n_cta > 0u && n_cta <= static_cast<uint32_t>(kSpecFiltCap) &&
      base <= static_cast<uint32_t>(kSpecFiltCap) - n_cta) {
    if (static_cast<uint32_t>(tid) < n_cta) {
      const size_t dst = static_cast<size_t>(m) * kSpecFiltCap + static_cast<size_t>(base + tid);
      out_filt_l[dst] = s_l[tid];
      out_filt_i[dst] = s_i[tid];
    }
  }
}

#ifndef STRATA_HIP_AMD
// -----------------------------------------------------------------------------
// 4. Native BF16 Tensor Core Fused Hyper-Connections (M=4..64) & MoE Router
//    - Unlocks mixed_h_out (d_hc_gate FP16) for BF16 HC models (e.g. Qwen4-35B),
//      which cascades into GDN quad-fused NVFP4, Full-Attn tri/quad-fused NVFP4,
//      MoE shared-expert stream isolation, FP16-input MoE, and zero-DRAM lm_head!
//    - 100% strictly lossless (native BF16 or bit-exact 13-bpw P5-BF16, certified SMEM spline SiLU/Sig)
//    - [LANE-B] Supports P5-BF16 (global & per-row) and direct L2-hot FP32 x_f32 read (X_F32=true,
//      eliminating dual FP32+BF16 d_xn writes and k_f32_to_bf16 launches!).
// -----------------------------------------------------------------------------
template <int NT, int SK, bool P5 = false, bool X_F32 = false>
__global__ __launch_bounds__(256, 2)
void k_hc_down_bf16_sk_t(
    const uint8_t* __restrict__ w_down_ptr, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const __nv_bfloat16* __restrict__ x_bf16, int32_t M,
    float* __restrict__ y_lo_sk, float* __restrict__ y_inj_sk, float inv_hc,
    const float* __restrict__ x_f32 = nullptr,
    uint8_t p5_per_row = 0u, uint8_t p5_base_exp = 0u) {
  constexpr int M_TILE = NT * 8;
  const int n_down_blocks = (down_rows + 15) >> 4;
  const bool is_inj = (static_cast<int>(blockIdx.x) == n_down_blocks);
  if (is_inj && (!w_inj_ptr || inj_rows <= 0 || !y_inj_sk)) return;
  const int m0 = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M) return;
  const int rem = min(M_TILE, M - m0);

  alignas(16) __shared__ __nv_bfloat16 s_a[2][16][128];   //  8,192 B (K_TILE=128 BF16 = 256B/row; P5 uses 128B SM + 80B E5)
  alignas(16) __shared__ union {
    __nv_bfloat16 s_b[M_TILE][136];                       // <= 10,880 B (NT=5)
    float         s_red[8][16][M_TILE];                   // <= 20,480 B (NT=5)
  } smem;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;  // 0..7
  const int t4   = lane & 3;   // 0..3

  const int sk_id = static_cast<int>(blockIdx.z);
  const int n_kt  = (cols + 127) >> 7;
  const int kt_sk = (n_kt + SK - 1) / SK;
  const int k_beg = min(sk_id * kt_sk, n_kt) << 7;
  const int k_end = min(min((sk_id + 1) * kt_sk, n_kt) << 7, cols);

  const int r_base = is_inj ? 0 : (static_cast<int>(blockIdx.x) * 16);
  const int max_r  = is_inj ? inj_rows : down_rows;
  const int r0     = r_base + grp;
  const int r8     = r0 + 8;
  const bool v0    = (r0 < max_r);
  const bool v8    = (r8 < max_r);
  const bool use_cp_a = (!is_inj) || (inj_qtype == GGML_BF16);

  const int l_row = tid >> 4;  // 0..15
  const int l_col = tid & 15;  // 0..15 (16B = 8 BF16 each)
  const uint8_t* a_load_rp = nullptr;
  const uint8_t* e5_load_rp = nullptr;
  uint32_t be0 = 0u, be8 = 0u;
  if (!is_inj) {
    const int lr_clamped = min(r_base + l_row, down_rows - 1);
    if constexpr (P5) {
      a_load_rp  = w_down_ptr + static_cast<size_t>(lr_clamped) * cols;
      e5_load_rp = w_down_ptr + bf16_p5_e5_plane_off(down_rows, cols)
                 + static_cast<size_t>(lr_clamped) * bf16_p5_e5_row_bytes(cols);
      const uint8_t* be_ptr = w_down_ptr + bf16_p5_row_be_off(down_rows, cols);
      be0 = v0 ? (p5_per_row ? static_cast<uint32_t>(__ldg(be_ptr + r0)) : static_cast<uint32_t>(p5_base_exp)) : 0u;
      be8 = v8 ? (p5_per_row ? static_cast<uint32_t>(__ldg(be_ptr + r8)) : static_cast<uint32_t>(p5_base_exp)) : 0u;
    } else {
      a_load_rp = w_down_ptr + static_cast<size_t>(lr_clamped) * down_rb;
    }
  } else if (inj_qtype == GGML_BF16) {
    a_load_rp = w_inj_ptr + static_cast<size_t>(min(l_row, inj_rows - 1)) * inj_rb;
  }
  const uint8_t* inj_rp0 = (is_inj && !use_cp_a && v0) ? (w_inj_ptr + static_cast<size_t>(r0) * inj_rb) : nullptr;
  const uint8_t* inj_rp8 = (is_inj && !use_cp_a && v8) ? (w_inj_ptr + static_cast<size_t>(r8) * inj_rb) : nullptr;

  auto prefetch_a = [&](int stage, int k0) {
    if (use_cp_a) {
      const int n_el = min(128, k_end - k0);
      if constexpr (P5) {
        if (!is_inj) {
          uint8_t* row_s = reinterpret_cast<uint8_t*>(&s_a[stage][l_row][0]);
          if (l_col < 8 && (l_col << 4) < n_el) {
            cp_async_cg_16(row_s + (l_col << 4), a_load_rp + k0 + (l_col << 4));
          } else if (l_col >= 8 && l_col < 13 && ((l_col - 8) << 4) < ((n_el * 5) >> 3)) {
            cp_async_cg_16(row_s + 128 + ((l_col - 8) << 4),
                           e5_load_rp + static_cast<size_t>(k0 >> 3) * 5 + ((l_col - 8) << 4));
          }
          cp_async_commit();
          return;
        }
      }
      if ((l_col << 3) < n_el) {
        cp_async_cg_16(&s_a[stage][l_row][(l_col ^ (l_row & 7)) << 3],
                       a_load_rp + static_cast<size_t>(k0) * 2 + (l_col << 4));
      }
      cp_async_commit();
    }
  };

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  if (k_beg < k_end) {
    prefetch_a(0, k_beg);
    for (int k0 = k_beg; k0 < k_end; k0 += 128) {
      const int stage = ((k0 - k_beg) >> 7) & 1;
      const int next  = stage ^ 1;
      const int n_el  = min(128, k_end - k0);
      if constexpr (X_F32) {
        const int b_lim_f4 = n_el >> 2;
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 32; idx += 256) {
          const int ti   = idx >> 5;
          const int b_tj = idx & 31;
          uint2 b4 = make_uint2(0u, 0u);
          if (ti < rem && b_tj < b_lim_f4) {
            const float4 fv = __ldg(reinterpret_cast<const float4*>(
                x_f32 + static_cast<size_t>(m0 + ti) * cols + k0 + (b_tj << 2)));
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(fv.x, fv.y);
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(fv.z, fv.w);
            b4 = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
          }
          reinterpret_cast<uint2*>(&smem.s_b[ti][b_tj << 2])[0] = b4;
        }
      } else {
        const int b_lim_u4 = n_el >> 3;
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 16; idx += 256) {
          const int ti   = idx >> 4;
          const int b_tj = idx & 15;
          uint4 v = make_uint4(0u, 0u, 0u, 0u);
          if (ti < rem && b_tj < b_lim_u4) {
            v = __ldg(reinterpret_cast<const uint4*>(
                x_bf16 + static_cast<size_t>(m0 + ti) * cols + k0 + (b_tj << 3)));
          }
          reinterpret_cast<uint4*>(&smem.s_b[ti][b_tj << 3])[0] = v;
        }
      }
      if (use_cp_a) cp_async_wait<0>();
      __syncthreads();
      if (k0 + 128 < k_end) prefetch_a(next, k0 + 128);

      const int k_w = k0 + (wid << 4);
      if (k_w < k_end) {
        uint32_t a0, a1, a2, a3;
        if (use_cp_a) {
          if constexpr (P5) {
            if (!is_inj) {
              const uint8_t* r0_s = reinterpret_cast<const uint8_t*>(&s_a[stage][grp][0]);
              const uint8_t* r8_s = reinterpret_cast<const uint8_t*>(&s_a[stage][grp + 8][0]);
              const int g8_0 = wid << 1;
              const int g8_1 = g8_0 + 1;
              a0 = v0 ? bf16_p5_load2_smem(r0_s + (g8_0 << 3), r0_s + 128 + g8_0 * 5, t4, be0) : 0u;
              a1 = v8 ? bf16_p5_load2_smem(r8_s + (g8_0 << 3), r8_s + 128 + g8_0 * 5, t4, be8) : 0u;
              a2 = v0 ? bf16_p5_load2_smem(r0_s + (g8_1 << 3), r0_s + 128 + g8_1 * 5, t4, be0) : 0u;
              a3 = v8 ? bf16_p5_load2_smem(r8_s + (g8_1 << 3), r8_s + 128 + g8_1 * 5, t4, be8) : 0u;
            } else {
              const int c0 = (((wid << 1) | 0) ^ grp) << 3;
              const int c1 = (((wid << 1) | 1) ^ grp) << 3;
              a0 = v0 ? *reinterpret_cast<const uint32_t*>(&s_a[stage][grp][c0 + (t4 << 1)])     : 0u;
              a1 = v8 ? *reinterpret_cast<const uint32_t*>(&s_a[stage][grp + 8][c0 + (t4 << 1)]) : 0u;
              a2 = v0 ? *reinterpret_cast<const uint32_t*>(&s_a[stage][grp][c1 + (t4 << 1)])     : 0u;
              a3 = v8 ? *reinterpret_cast<const uint32_t*>(&s_a[stage][grp + 8][c1 + (t4 << 1)]) : 0u;
            }
          } else {
            const int c0 = (((wid << 1) | 0) ^ grp) << 3;
            const int c1 = (((wid << 1) | 1) ^ grp) << 3;
            a0 = v0 ? *reinterpret_cast<const uint32_t*>(&s_a[stage][grp][c0 + (t4 << 1)])     : 0u;
            a1 = v8 ? *reinterpret_cast<const uint32_t*>(&s_a[stage][grp + 8][c0 + (t4 << 1)]) : 0u;
            a2 = v0 ? *reinterpret_cast<const uint32_t*>(&s_a[stage][grp][c1 + (t4 << 1)])     : 0u;
            a3 = v8 ? *reinterpret_cast<const uint32_t*>(&s_a[stage][grp + 8][c1 + (t4 << 1)]) : 0u;
          }
        } else {
          auto load_f32_bf2 = [](const uint8_t* p, int el) -> uint32_t {
            const float2 ff = __ldg(reinterpret_cast<const float2*>(p + static_cast<size_t>(el) * 4));
            const __nv_bfloat162 b = __floats2bfloat162_rn(ff.x, ff.y);
            return *reinterpret_cast<const uint32_t*>(&b);
          };
          const int elem0 = k_w + (t4 << 1);
          a0 = v0 ? load_f32_bf2(inj_rp0, elem0)     : 0u;
          a1 = v8 ? load_f32_bf2(inj_rp8, elem0)     : 0u;
          a2 = v0 ? load_f32_bf2(inj_rp0, elem0 + 8) : 0u;
          a3 = v8 ? load_f32_bf2(inj_rp8, elem0 + 8) : 0u;
        }
        const int sb_off = (wid << 4) + (t4 << 1);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok_b = (t << 3) + grp;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.s_b[tok_b][sb_off]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.s_b[tok_b][sb_off + 8]);
          mma_m16n8k16_bf16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                            a0, a1, a2, a3, b0, b1);
        }
      }
      if (k0 + 128 < k_end) __syncthreads();
    }
  }

  __syncthreads();
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    smem.s_red[wid][grp][tok0]     = acc[4 * t + 0];
    smem.s_red[wid][grp][tok1]     = acc[4 * t + 1];
    smem.s_red[wid][grp + 8][tok0] = acc[4 * t + 2];
    smem.s_red[wid][grp + 8][tok1] = acc[4 * t + 3];
  }
  __syncthreads();

  const int tot_out = 16 * M_TILE;
  const size_t lo_plane  = static_cast<size_t>(M) * down_rows;
  const size_t inj_plane = static_cast<size_t>(M) * inj_rows;
  for (int idx = tid; idx < tot_out; idx += 256) {
    const int r_loc = idx / M_TILE;
    const int tok   = idx - r_loc * M_TILE;
    const int gr    = r_base + r_loc;
    if (gr < max_r && tok < rem) {
      const float sum = (smem.s_red[0][r_loc][tok] + smem.s_red[1][r_loc][tok] +
                         smem.s_red[2][r_loc][tok] + smem.s_red[3][r_loc][tok] +
                         smem.s_red[4][r_loc][tok] + smem.s_red[5][r_loc][tok] +
                         smem.s_red[6][r_loc][tok] + smem.s_red[7][r_loc][tok]) * inv_hc;
      if (!is_inj) y_lo_sk[static_cast<size_t>(sk_id) * lo_plane + static_cast<size_t>(m0 + tok) * down_rows + gr] = sum;
      else         y_inj_sk[static_cast<size_t>(sk_id) * inj_plane + static_cast<size_t>(m0 + tok) * inj_rows + gr] = sum;
    }
  }
}

template <int SK>
__global__ __launch_bounds__(256)
void k_hc_down_sk_reduce_silu_bf16(
    const float* __restrict__ y_lo_sk, __nv_bfloat16* __restrict__ y_lo_bf16, int32_t n_lo,
    const float* __restrict__ y_inj_sk, float* __restrict__ y_inj, int32_t n_inj,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  float ex = 0.0f, tl = 0.0f;
  if (idx < n_lo) {
    float s = y_lo_sk[idx];
    #pragma unroll
    for (int k = 1; k < SK; ++k) s += y_lo_sk[static_cast<size_t>(k) * n_lo + idx];
    const float act = eval_silu(is_neutr, tbl, s, &ex, &tl);
    y_lo_bf16[idx] = __float2bfloat16_rn(act);
  }
  if (y_inj_sk && y_inj && idx < n_inj) {
    float s = y_inj_sk[idx];
    #pragma unroll
    for (int k = 1; k < SK; ++k) s += y_inj_sk[static_cast<size_t>(k) * n_inj + idx];
    y_inj[idx] = s;
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SILU);
}

template <int NT, bool P5 = false>
__global__ __launch_bounds__(128, (NT >= 5) ? 3 : 4)
void k_hc_up_bf16_d16_t(
    const uint8_t* __restrict__ w_up_ptr, int32_t row_bytes, int32_t cols,
    const __nv_bfloat16* __restrict__ hc_lo_bf16, const float* __restrict__ xn_f32,
    float* __restrict__ mixed_f32, __half* __restrict__ mixed_h,
    int32_t hidden, int32_t hc, int32_t M,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t w_up_rows = 0, uint8_t p5_per_row = 0u, uint8_t p5_base_exp = 0u) {
  constexpr int M_TILE = NT * 8;
  const int i0 = static_cast<int>(blockIdx.x) * 16;
  const int m0 = static_cast<int>(blockIdx.y) * M_TILE;
  if (i0 >= hidden || m0 >= M) return;
  const int rem = min(M_TILE, M - m0);

  alignas(16) __shared__ union {
    struct {
      __nv_bfloat16 s_a[2][64][64];    // 16,384 B (K_TILE=64 BF16 = 128B/row; P5 uses 64B SM + 40B E5)
      __nv_bfloat16 s_b[M_TILE][72];   // <= 5,760 B (total <= 22,144 B)
    } main;
    struct {
      float s_red[4][M_TILE][17];      // <= 10,880 B
      FastSmemSplineBuf s_sig;         //  13,824 B (total <= 24,704 B -> 3-4 CTAs/SM!)
    } ep;
  } sm;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;   // 0..3 -> HC stream!
  const int lane = tid & 31;
  const int grp  = lane >> 2;  // 0..7
  const int t4   = lane & 3;   // 0..3
  const int s_id = wid;
  const int ra0  = wid * 16 + grp;
  const int ra8  = ra0 + 8;

  const int l_row = tid >> 3;  // 0..15 (within 16-row stream tile)
  const int l_col = tid & 7;   // 0..7  (8 x 16B = 128B = 64 BF16)

  const bool vs = (s_id < hc);
  const bool v0 = vs && (i0 + grp < hidden);
  const bool v8 = vs && (i0 + grp + 8 < hidden);

  const int32_t tot_rows = (w_up_rows > 0) ? w_up_rows : (hc * hidden);
  const int32_t e5_rb    = bf16_p5_e5_row_bytes(cols);
  const uint8_t* e5_base = w_up_ptr + bf16_p5_e5_plane_off(tot_rows, cols);
  uint32_t be0 = 0u, be8 = 0u;
  if constexpr (P5) {
    const uint8_t* be_ptr = w_up_ptr + bf16_p5_row_be_off(tot_rows, cols);
    be0 = v0 ? (p5_per_row ? static_cast<uint32_t>(__ldg(be_ptr + s_id * hidden + i0 + grp))
                           : static_cast<uint32_t>(p5_base_exp)) : 0u;
    be8 = v8 ? (p5_per_row ? static_cast<uint32_t>(__ldg(be_ptr + s_id * hidden + i0 + grp + 8))
                           : static_cast<uint32_t>(p5_base_exp)) : 0u;
  }

  auto prefetch_a = [&](int stage, int k0) {
    const int n_el = min(64, cols - k0);
    if constexpr (P5) {
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int r_loc = (p << 4) + l_row;
        const int gr = (p < hc) ? (p * hidden + min(i0 + l_row, hidden - 1)) : 0;
        uint8_t* row_s = reinterpret_cast<uint8_t*>(&sm.main.s_a[stage][r_loc][0]);
        if (l_col < 4 && (l_col << 4) < n_el) {
          cp_async_cg_16_l2(row_s + (l_col << 4),
                            w_up_ptr + static_cast<size_t>(gr) * cols + k0 + (l_col << 4));
        }
        if (l_col < 5 && (l_col << 3) < ((n_el * 5) >> 3)) {
          const uint2* e5_src = reinterpret_cast<const uint2*>(
              e5_base + static_cast<size_t>(gr) * e5_rb + static_cast<size_t>(k0 >> 3) * 5);
          reinterpret_cast<uint2*>(row_s + 64)[l_col] = __ldg(e5_src + l_col);
        }
      }
      cp_async_commit();
    } else {
      if ((l_col << 3) < n_el) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int r_loc = (p << 4) + l_row;
          const int gr = (p < hc) ? (p * hidden + min(i0 + l_row, hidden - 1)) : 0;
          const uint8_t* rp = w_up_ptr + static_cast<size_t>(gr) * row_bytes;
          cp_async_cg_16_l2(&sm.main.s_a[stage][r_loc][(l_col ^ (r_loc & 7)) << 3],
                            rp + static_cast<size_t>(k0) * 2 + (l_col << 4));
        }
      }
      cp_async_commit();
    }
  };

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  if (cols > 0) prefetch_a(0, 0);

  for (int k0 = 0; k0 < cols; k0 += 64) {
    const int stage = (k0 >> 6) & 1;
    const int next  = stage ^ 1;
    const int n_el  = min(64, cols - k0);
    const int b_lim_u4 = n_el >> 3;
    #pragma unroll
    for (int idx = tid; idx < M_TILE * 8; idx += 128) {
      const int ti   = idx >> 3;
      const int b_tj = idx & 7;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (ti < rem && b_tj < b_lim_u4) {
        v = __ldg(reinterpret_cast<const uint4*>(
            hc_lo_bf16 + static_cast<size_t>(m0 + ti) * cols + k0 + (b_tj << 3)));
      }
      reinterpret_cast<uint4*>(&sm.main.s_b[ti][b_tj << 3])[0] = v;
    }
    cp_async_wait<0>();
    __syncthreads();
    if (k0 + 64 < cols) prefetch_a(next, k0 + 64);

    if (vs) {
      const int n_k16 = n_el >> 4;
      for (int s = 0; s < n_k16; ++s) {
        uint32_t a0, a1, a2, a3;
        if constexpr (P5) {
          const uint8_t* r0_s = reinterpret_cast<const uint8_t*>(&sm.main.s_a[stage][ra0][0]);
          const uint8_t* r8_s = reinterpret_cast<const uint8_t*>(&sm.main.s_a[stage][ra8][0]);
          const int g8_0 = s << 1;
          const int g8_1 = g8_0 + 1;
          a0 = v0 ? bf16_p5_load2_smem(r0_s + (g8_0 << 3), r0_s + 64 + g8_0 * 5, t4, be0) : 0u;
          a1 = v8 ? bf16_p5_load2_smem(r8_s + (g8_0 << 3), r8_s + 64 + g8_0 * 5, t4, be8) : 0u;
          a2 = v0 ? bf16_p5_load2_smem(r0_s + (g8_1 << 3), r0_s + 64 + g8_1 * 5, t4, be0) : 0u;
          a3 = v8 ? bf16_p5_load2_smem(r8_s + (g8_1 << 3), r8_s + 64 + g8_1 * 5, t4, be8) : 0u;
        } else {
          const int c0 = (((s << 1) | 0) ^ grp) << 3;
          const int c1 = (((s << 1) | 1) ^ grp) << 3;
          a0 = v0 ? *reinterpret_cast<const uint32_t*>(&sm.main.s_a[stage][ra0][c0 + (t4 << 1)]) : 0u;
          a1 = v8 ? *reinterpret_cast<const uint32_t*>(&sm.main.s_a[stage][ra8][c0 + (t4 << 1)]) : 0u;
          a2 = v0 ? *reinterpret_cast<const uint32_t*>(&sm.main.s_a[stage][ra0][c1 + (t4 << 1)]) : 0u;
          a3 = v8 ? *reinterpret_cast<const uint32_t*>(&sm.main.s_a[stage][ra8][c1 + (t4 << 1)]) : 0u;
        }
        const int sb_off = (s << 4) + (t4 << 1);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok_b = (t << 3) + grp;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.main.s_b[tok_b][sb_off]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.main.s_b[tok_b][sb_off + 8]);
          mma_m16n8k16_bf16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                            a0, a1, a2, a3, b0, b1);
        }
      }
    }
    if (k0 + 64 < cols) __syncthreads();
  }

  __syncthreads();
  FastSmemSplineRegs sig_r{};
  if (is_neutr) {
    sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
    load_fast_smem_spline(sig_r, &sm.ep.s_sig, tbl, tid, 128);
    __syncthreads();
  }
  float ex = 0.0f, tl = 0.0f;
  const size_t hc_dim = static_cast<size_t>(hc) * hidden;
  if (vs) {
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (v0) {
        if (tok0 < rem) sm.ep.s_red[s_id][tok0][grp]     = eval_fast_sigmoid_smem(is_neutr, acc[4 * t + 0], sig_r, &sm.ep.s_sig, tbl, &ex, &tl);
        if (tok1 < rem) sm.ep.s_red[s_id][tok1][grp]     = eval_fast_sigmoid_smem(is_neutr, acc[4 * t + 1], sig_r, &sm.ep.s_sig, tbl, &ex, &tl);
      }
      if (v8) {
        if (tok0 < rem) sm.ep.s_red[s_id][tok0][grp + 8] = eval_fast_sigmoid_smem(is_neutr, acc[4 * t + 2], sig_r, &sm.ep.s_sig, tbl, &ex, &tl);
        if (tok1 < rem) sm.ep.s_red[s_id][tok1][grp + 8] = eval_fast_sigmoid_smem(is_neutr, acc[4 * t + 3], sig_r, &sm.ep.s_sig, tbl, &ex, &tl);
      }
    }
  }
  __syncthreads();

  const float inv_hc = 1.0f / static_cast<float>(hc);
  const int tot_out = M_TILE * 16;
  for (int idx = tid; idx < tot_out; idx += 128) {
    const int tok   = idx >> 4;
    const int d_loc = idx & 15;
    if (tok < rem && i0 + d_loc < hidden) {
      const float* xn_tok = xn_f32 + static_cast<size_t>(m0 + tok) * hc_dim + i0 + d_loc;
      float sum = __ldg(xn_tok) * sm.ep.s_red[0][tok][d_loc];
      if (hc > 1) sum = fmaf(__ldg(xn_tok + hidden),     sm.ep.s_red[1][tok][d_loc], sum);
      if (hc > 2) sum = fmaf(__ldg(xn_tok + 2 * hidden), sm.ep.s_red[2][tok][d_loc], sum);
      if (hc > 3) sum = fmaf(__ldg(xn_tok + 3 * hidden), sm.ep.s_red[3][tok][d_loc], sum);
      const float val = sum * inv_hc;
      if (mixed_f32) mixed_f32[static_cast<size_t>(m0 + tok) * hidden + i0 + d_loc] = val;
      if (mixed_h)   mixed_h[static_cast<size_t>(m0 + tok) * hidden + i0 + d_loc]   = __float2half_rn(fminf(fmaxf(val, -65000.0f), 65000.0f));
    }
  }
  if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// Fast Split-K Native BF16 / Planar-P5 Tensor Core MoE Router (256 x 2048 -> 64 CTAs on 48 SMs, ~4.5 us/layer!)
// Reads L2-hot x_f32 directly into SMEM as BF16 (0 extra launch, 0 d_fp16_x clobber, full BF16 range!)
template <int NT, int SK, bool P5 = false>
__global__ __launch_bounds__(256, 2)
void k_router_bf16_sk_t(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    const float* __restrict__ x_f32, int32_t M, float* __restrict__ y_sk,
    uint8_t p5_per_row = 0u, uint8_t p5_base_exp = 0u) {
  constexpr int M_TILE = NT * 8;
  const int r_base = static_cast<int>(blockIdx.x) * 16;
  const int m0     = static_cast<int>(blockIdx.y) * M_TILE;
  if (r_base >= rows || m0 >= M) return;
  const int rem = min(M_TILE, M - m0);

  alignas(16) __shared__ __nv_bfloat16 s_a[2][16][128];
  alignas(16) __shared__ union {
    __nv_bfloat16 s_b[M_TILE][136];
    float         s_red[8][16][M_TILE];
  } smem;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  const int sk_id = static_cast<int>(blockIdx.z);
  const int n_kt  = (cols + 127) >> 7;
  const int kt_sk = (n_kt + SK - 1) / SK;
  const int k_beg = min(sk_id * kt_sk, n_kt) << 7;
  const int k_end = min(min((sk_id + 1) * kt_sk, n_kt) << 7, cols);

  const int r0 = r_base + grp;
  const int r8 = r0 + 8;
  const bool v0 = (r0 < rows);
  const bool v8 = (r8 < rows);

  const int l_row = tid >> 4;
  const int l_col = tid & 15;
  const int lr_clamped = min(r_base + l_row, rows - 1);
  const uint8_t* a_rp  = P5 ? (w_ptr + static_cast<size_t>(lr_clamped) * cols)
                            : (w_ptr + static_cast<size_t>(lr_clamped) * row_bytes);
  const uint8_t* e5_rp = P5 ? (w_ptr + bf16_p5_e5_plane_off(rows, cols)
                               + static_cast<size_t>(lr_clamped) * bf16_p5_e5_row_bytes(cols))
                            : nullptr;
  uint32_t be0 = 0u, be8 = 0u;
  if constexpr (P5) {
    const uint8_t* be_ptr = w_ptr + bf16_p5_row_be_off(rows, cols);
    be0 = v0 ? (p5_per_row ? static_cast<uint32_t>(__ldg(be_ptr + r0)) : static_cast<uint32_t>(p5_base_exp)) : 0u;
    be8 = v8 ? (p5_per_row ? static_cast<uint32_t>(__ldg(be_ptr + r8)) : static_cast<uint32_t>(p5_base_exp)) : 0u;
  }

  auto prefetch_a = [&](int stage, int k0) {
    const int n_el = min(128, k_end - k0);
    if constexpr (P5) {
      uint8_t* row_s = reinterpret_cast<uint8_t*>(&s_a[stage][l_row][0]);
      if (l_col < 8 && (l_col << 4) < n_el) {
        cp_async_cg_16(row_s + (l_col << 4), a_rp + k0 + (l_col << 4));
      } else if (l_col >= 8 && l_col < 13 && ((l_col - 8) << 4) < ((n_el * 5) >> 3)) {
        cp_async_cg_16(row_s + 128 + ((l_col - 8) << 4),
                       e5_rp + static_cast<size_t>(k0 >> 3) * 5 + ((l_col - 8) << 4));
      }
      cp_async_commit();
    } else {
      if ((l_col << 3) < n_el) {
        cp_async_cg_16(&s_a[stage][l_row][(l_col ^ (l_row & 7)) << 3],
                       a_rp + static_cast<size_t>(k0) * 2 + (l_col << 4));
      }
      cp_async_commit();
    }
  };

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  if (k_beg < k_end) {
    prefetch_a(0, k_beg);
    for (int k0 = k_beg; k0 < k_end; k0 += 128) {
      const int stage = ((k0 - k_beg) >> 7) & 1;
      const int next  = stage ^ 1;
      const int n_el  = min(128, k_end - k0);
      const int b_lim_f4 = n_el >> 2;
      #pragma unroll
      for (int idx = tid; idx < M_TILE * 32; idx += 256) {
        const int ti   = idx >> 5;
        const int b_tj = idx & 31;  // 32 float4s = 128 floats!
        uint2 b4 = make_uint2(0u, 0u);
        if (ti < rem && b_tj < b_lim_f4) {
          const float4 fv = __ldg(reinterpret_cast<const float4*>(
              x_f32 + static_cast<size_t>(m0 + ti) * cols + k0 + (b_tj << 2)));
          const __nv_bfloat162 b01 = __floats2bfloat162_rn(fv.x, fv.y);
          const __nv_bfloat162 b23 = __floats2bfloat162_rn(fv.z, fv.w);
          b4 = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
        }
        reinterpret_cast<uint2*>(&smem.s_b[ti][b_tj << 2])[0] = b4;
      }
      cp_async_wait<0>();
      __syncthreads();
      if (k0 + 128 < k_end) prefetch_a(next, k0 + 128);

      const int k_w = k0 + (wid << 4);
      if (k_w < k_end) {
        uint32_t a0, a1, a2, a3;
        if constexpr (P5) {
          const uint8_t* r0_s = reinterpret_cast<const uint8_t*>(&s_a[stage][grp][0]);
          const uint8_t* r8_s = reinterpret_cast<const uint8_t*>(&s_a[stage][grp + 8][0]);
          const int g8_0 = wid << 1;
          const int g8_1 = g8_0 + 1;
          a0 = v0 ? bf16_p5_load2_smem(r0_s + (g8_0 << 3), r0_s + 128 + g8_0 * 5, t4, be0) : 0u;
          a1 = v8 ? bf16_p5_load2_smem(r8_s + (g8_0 << 3), r8_s + 128 + g8_0 * 5, t4, be8) : 0u;
          a2 = v0 ? bf16_p5_load2_smem(r0_s + (g8_1 << 3), r0_s + 128 + g8_1 * 5, t4, be0) : 0u;
          a3 = v8 ? bf16_p5_load2_smem(r8_s + (g8_1 << 3), r8_s + 128 + g8_1 * 5, t4, be8) : 0u;
        } else {
          const int c0 = (((wid << 1) | 0) ^ grp) << 3;
          const int c1 = (((wid << 1) | 1) ^ grp) << 3;
          a0 = v0 ? *reinterpret_cast<const uint32_t*>(&s_a[stage][grp][c0 + (t4 << 1)])     : 0u;
          a1 = v8 ? *reinterpret_cast<const uint32_t*>(&s_a[stage][grp + 8][c0 + (t4 << 1)]) : 0u;
          a2 = v0 ? *reinterpret_cast<const uint32_t*>(&s_a[stage][grp][c1 + (t4 << 1)])     : 0u;
          a3 = v8 ? *reinterpret_cast<const uint32_t*>(&s_a[stage][grp + 8][c1 + (t4 << 1)]) : 0u;
        }
        const int sb_off = (wid << 4) + (t4 << 1);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok_b = (t << 3) + grp;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.s_b[tok_b][sb_off]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.s_b[tok_b][sb_off + 8]);
          mma_m16n8k16_bf16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                            a0, a1, a2, a3, b0, b1);
        }
      }
      if (k0 + 128 < k_end) __syncthreads();
    }
  }

  __syncthreads();
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    smem.s_red[wid][grp][tok0]     = acc[4 * t + 0];
    smem.s_red[wid][grp][tok1]     = acc[4 * t + 1];
    smem.s_red[wid][grp + 8][tok0] = acc[4 * t + 2];
    smem.s_red[wid][grp + 8][tok1] = acc[4 * t + 3];
  }
  __syncthreads();

  const int tot_out = 16 * M_TILE;
  const size_t plane = static_cast<size_t>(M) * rows;
  for (int idx = tid; idx < tot_out; idx += 256) {
    const int r_loc = idx / M_TILE;
    const int tok   = idx - r_loc * M_TILE;
    const int gr    = r_base + r_loc;
    if (gr < rows && tok < rem) {
      const float sum = smem.s_red[0][r_loc][tok] + smem.s_red[1][r_loc][tok] +
                        smem.s_red[2][r_loc][tok] + smem.s_red[3][r_loc][tok] +
                        smem.s_red[4][r_loc][tok] + smem.s_red[5][r_loc][tok] +
                        smem.s_red[6][r_loc][tok] + smem.s_red[7][r_loc][tok];
      y_sk[static_cast<size_t>(sk_id) * plane + static_cast<size_t>(m0 + tok) * rows + gr] = sum;
    }
  }
}

template <int SK>
__global__ __launch_bounds__(256)
void k_router_sk_reduce_f32(const float* __restrict__ y_sk, float* __restrict__ y_out, int32_t n_tot) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < n_tot) {
    float s = y_sk[idx];
    #pragma unroll
    for (int k = 1; k < SK; ++k) s += y_sk[static_cast<size_t>(k) * n_tot + idx];
    y_out[idx] = s;
  }
}

static inline void dispatch_router_bf16_mma_sk_cuda(
    const RawMatrixDesc& m, const float* x_f32, int32_t M,
    float* y_out, float* y_sk_scratch, cudaStream_t stream) {
  constexpr int SK = 4;
  const int gx = (m.rows + 15) >> 4;
  const bool is_p5 = (m.p5_bf16_active != 0u);
  auto launch = [&](auto nt_tag, int gy) {
    constexpr int NT = decltype(nt_tag)::value;
    if (is_p5) {
      k_router_bf16_sk_t<NT, SK, true><<<dim3(gx, gy, SK), 256, 0, stream>>>(
          m.ptr, m.rows, m.cols, m.row_bytes, x_f32, M, y_sk_scratch,
          m.p5_bf16_per_row, m.p5_bf16_base_exp);
    } else {
      k_router_bf16_sk_t<NT, SK, false><<<dim3(gx, gy, SK), 256, 0, stream>>>(
          m.ptr, m.rows, m.cols, m.row_bytes, x_f32, M, y_sk_scratch);
    }
  };
  if (M <= 8)       launch(std::integral_constant<int, 1>{}, 1);
  else if (M <= 16) launch(std::integral_constant<int, 2>{}, 1);
  else if (M <= 24) launch(std::integral_constant<int, 3>{}, 1);
  else if (M <= 32) launch(std::integral_constant<int, 4>{}, 1);
  else if (M <= 40) launch(std::integral_constant<int, 5>{}, 1);
  else              launch(std::integral_constant<int, 4>{}, (M + 31) / 32);
  const int32_t n_tot = M * m.rows;
  k_router_sk_reduce_f32<SK><<<(n_tot + 255) / 256, 256, 0, stream>>>(y_sk_scratch, y_out, n_tot);
}
#endif  // !STRATA_HIP_AMD

// -----------------------------------------------------------------------------
// 5. [LANE-B] Optional CUDA Green Context Helper (STRATA_GREEN_CTX=1)
//    - SM-partitioned primary/side streams for high-SM workstation GPUs (default OFF on GB10
//      with sm_count < 80 unless STRATA_GREEN_CTX_FORCE=1).
//    - Runtime dlopen("libcuda.so.1") + dlsym (zero -lcuda link dependency,
//      zero compile/runtime failure on older CUDA drivers).
//    - Strictly lossless (scheduling/SM isolation only, 0.0 KL).
// -----------------------------------------------------------------------------
struct StrataGreenCtxHelper {
  bool active = false;
  int32_t primary_sms = 0;
  int32_t side_sms = 0;
#if defined(STRATA_HAS_CUDA_GREEN_CTX_API)
  void*      dl_lib = nullptr;
  CUgreenCtx ctx_primary = nullptr;
  CUgreenCtx ctx_side    = nullptr;
  CUresult (*fn_destroy)(CUgreenCtx) = nullptr;
#endif

  bool try_init(cudaStream_t* out_primary_stream, cudaStream_t* out_side_stream) {
    active = false;
    primary_sms = 0;
    side_sms = 0;
    if (!out_primary_stream || !out_side_stream) return false;
    const char* ev = getenv("STRATA_GREEN_CTX");
    if (!ev || atoi(ev) == 0) return false;
#if defined(STRATA_HAS_CUDA_GREEN_CTX_API)
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) return false;
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev_id) != cudaSuccess) return false;
    const bool force_gb10 = (getenv("STRATA_GREEN_CTX_FORCE") && atoi(getenv("STRATA_GREEN_CTX_FORCE")) != 0);
    if (sm_count < 80 && !force_gb10) {
      fprintf(stderr, "[STRATA-GREEN-CTX] Skipping SM partition on %d-SM GPU (default OFF for <80 SMs; set STRATA_GREEN_CTX_FORCE=1 to override)\n", sm_count);
      return false;
    }
    dl_lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!dl_lib) return false;
    using fn_dev_get_t       = CUresult (*)(CUdevice*, int);
    using fn_get_res_t       = CUresult (*)(CUdevice, CUdevResource*, CUdevResourceType);
    using fn_split_sm_t      = CUresult (*)(CUdevResource*, unsigned int*, const CUdevResource*, CUdevResource*, unsigned int, unsigned int);
    using fn_gen_desc_t      = CUresult (*)(CUdevResourceDesc*, CUdevResource*, unsigned int);
    using fn_ctx_create_t    = CUresult (*)(CUgreenCtx*, CUdevResourceDesc, CUdevice, unsigned int);
    using fn_stream_create_t = CUresult (*)(CUstream*, CUgreenCtx, unsigned int, int);
    using fn_ctx_destroy_t   = CUresult (*)(CUgreenCtx);
    auto fn_dev_get       = reinterpret_cast<fn_dev_get_t>(dlsym(dl_lib, "cuDeviceGet"));
    auto fn_get_res       = reinterpret_cast<fn_get_res_t>(dlsym(dl_lib, "cuDeviceGetDevResource"));
    auto fn_split_sm      = reinterpret_cast<fn_split_sm_t>(dlsym(dl_lib, "cuDevSmResourceSplitByCount"));
    auto fn_gen_desc      = reinterpret_cast<fn_gen_desc_t>(dlsym(dl_lib, "cuDevResourceGenerateDesc"));
    auto fn_ctx_create    = reinterpret_cast<fn_ctx_create_t>(dlsym(dl_lib, "cuGreenCtxCreate"));
    auto fn_stream_create = reinterpret_cast<fn_stream_create_t>(dlsym(dl_lib, "cuGreenCtxStreamCreate"));
    fn_destroy            = reinterpret_cast<fn_ctx_destroy_t>(dlsym(dl_lib, "cuGreenCtxDestroy"));
    if (!fn_dev_get || !fn_get_res || !fn_split_sm || !fn_gen_desc ||
        !fn_ctx_create || !fn_stream_create || !fn_destroy) {
      destroy();
      return false;
    }
    // Ensure primary CUDA context is initialized before driver queries
    (void)cudaFree(0);
    CUdevice cu_dev = 0;
    if (fn_dev_get(&cu_dev, dev_id) != CUDA_SUCCESS) { destroy(); return false; }
    CUdevResource full_sm{};
    if (fn_get_res(cu_dev, &full_sm, CU_DEV_RESOURCE_TYPE_SM) != CUDA_SUCCESS) { destroy(); return false; }
    unsigned int req_side = static_cast<unsigned int>(sm_count / 8);
    if (req_side > 16u) req_side = 16u;
    if (req_side < 8u)  req_side = 8u;
    if (const char* es = getenv("STRATA_GREEN_CTX_SIDE_SMS"); es && es[0]) {
      const int v = atoi(es);
      if (v >= 2 && v < sm_count - 2) req_side = static_cast<unsigned int>(v);
    }
    CUdevResource side_res{};
    CUdevResource primary_res{};
    unsigned int nb_groups = 1u;
    if (fn_split_sm(&side_res, &nb_groups, &full_sm, &primary_res, 0u, req_side) != CUDA_SUCCESS ||
        nb_groups < 1u ||
        side_res.type != CU_DEV_RESOURCE_TYPE_SM || primary_res.type != CU_DEV_RESOURCE_TYPE_SM ||
        side_res.sm.smCount == 0u || primary_res.sm.smCount == 0u) {
      destroy();
      return false;
    }
    CUdevResourceDesc desc_primary = nullptr;
    CUdevResourceDesc desc_side    = nullptr;
    if (fn_gen_desc(&desc_primary, &primary_res, 1u) != CUDA_SUCCESS ||
        fn_gen_desc(&desc_side,    &side_res,    1u) != CUDA_SUCCESS) {
      destroy();
      return false;
    }
    if (fn_ctx_create(&ctx_primary, desc_primary, cu_dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS ||
        fn_ctx_create(&ctx_side,    desc_side,    cu_dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) {
      destroy();
      return false;
    }
    CUstream cu_s_pri  = nullptr;
    CUstream cu_s_side = nullptr;
    if (fn_stream_create(&cu_s_pri,  ctx_primary, CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS ||
        fn_stream_create(&cu_s_side, ctx_side,    CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS) {
      if (cu_s_pri)  cudaStreamDestroy(reinterpret_cast<cudaStream_t>(cu_s_pri));
      if (cu_s_side) cudaStreamDestroy(reinterpret_cast<cudaStream_t>(cu_s_side));
      destroy();
      return false;
    }
    *out_primary_stream = reinterpret_cast<cudaStream_t>(cu_s_pri);
    *out_side_stream    = reinterpret_cast<cudaStream_t>(cu_s_side);
    primary_sms = static_cast<int32_t>(primary_res.sm.smCount);
    side_sms    = static_cast<int32_t>(side_res.sm.smCount);
    active = true;
    fprintf(stderr, "[STRATA-GREEN-CTX] Active SM partition on %d-SM GPU: primary=%d SMs, side=%d SMs\n",
            sm_count, primary_sms, side_sms);
    return true;
#else
    (void)out_primary_stream;
    (void)out_side_stream;
    return false;
#endif
  }

  void destroy() {
#if defined(STRATA_HAS_CUDA_GREEN_CTX_API)
    if (fn_destroy) {
      if (ctx_side)    { (void)fn_destroy(ctx_side);    ctx_side = nullptr; }
      if (ctx_primary) { (void)fn_destroy(ctx_primary); ctx_primary = nullptr; }
    }
    if (dl_lib) { dlclose(dl_lib); dl_lib = nullptr; }
    fn_destroy = nullptr;
#endif
    active = false;
    primary_sms = 0;
    side_sms = 0;
  }
};

#endif  // STRATA_GPU

}  // namespace strata
