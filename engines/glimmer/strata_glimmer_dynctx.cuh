#pragma once
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_dynctx.cuh — ASCII-First Ranked Shortlist + Dynamic Context
//                             (`<= 1,024` per-slot OOV rows, GPU-packed in
//                             `< 15 us` from Planar-P6) + Zero-Sync CUDA Graph
//                             `cudaGraphCondTypeIf` Margin/Confidence Guard
// =============================================================================
// Extracted verbatim from `strata_glimmer_lm_cert_skip.cuh` (lines 2498-3770).
// `strata_glimmer_lm_cert_skip.cuh` includes this header at its tail so every
// existing caller continues to work unchanged.
// =============================================================================

#include "strata_glimmer_lm_cert_skip.cuh"

namespace glimmer_dynctx {

using glimmer_lm_cert::ActDtype;
using glimmer_lm_cert::CondHandle_t;
using glimmer_lm_cert::GlimmerLmWeightView;
using glimmer_lm_cert::kGlimmerHidden;
using glimmer_lm_cert::kGlimmerVocab;
using glimmer_lm_cert::kGlimmerSpecialStart;
using glimmer_lm_cert::kGlimmerSpecialEnd;
using glimmer_lm_cert::kGlimmerOutputMultiplier;
using glimmer_lm_cert::kGlimmerLogitSoftcap;

static constexpr int32_t kMaxDynCtx        = 1024;
static constexpr int32_t kMaxDynRowTiles   = kMaxDynCtx / 16;  // 64 row-tiles
static constexpr int32_t kMaxDynSplits     = 32;
static constexpr int32_t kMaxShortSplits   = 64;
static constexpr int32_t kMaxM             = 512;

struct alignas(16) DynCtxPartial {
  float   max1;         // best logit (-1e30f if none)
  float   max2;         // second-best logit (-1e30f if < 2)
  int32_t argmax1;      // global vocab ID of max1 (-1 if none)
  int32_t draft_found;  // 1 iff draft_tok matched a valid dyn_ctx entry in this split
};

struct DynCtxGuardOpts {
  float   fallback_margin_thresh    = 0.50f;  // (max1 - max2) < thresh -> full 202K (<=0 disables)
  float   fallback_min_logit_thresh = -1e25f; // max1 < thresh -> full 202K (< -1e20 disables)
  bool    check_oov_draft           = true;   // trigger full 202K if draft_tok not in static U dyn_ctx
  bool    prefix_only               = false;  // true = M=16 spec-verify prefix-only guard
  bool    apply_softcap             = true;   // output softcapped max1 (Glimmer 20*tanh(u/20))
  bool    inputs_are_softcapped     = false;  // false = compare & guard in pre-softcap scaled logit space (immune to tanh saturation!); true = when merging with external softcapped shortlist max1
  bool    apply_logit_scale         = false;  // P0-5: scale dynamic logits by logit_scale even when apply_softcap==false && inputs_are_softcapped==false (Tier B pre-softcap scaled merge!)
  float   logit_scale               = kGlimmerOutputMultiplier;
  float   softcap                   = kGlimmerLogitSoftcap;
};

namespace detail {

using glimmer_lm_cert::detail::apply_softcap;
using glimmer_lm_cert::detail::load_x_row_to_smem;
using glimmer_lm_cert::detail::mk_argmax_key;
using glimmer_lm_cert::detail::unpack_argmax_key;
using glimmer_lm_cert::detail::warp_dot_glimmer_nvfp4_row;

// Update (max1, argmax1, max2) with a new candidate (val, id); ties break to smaller id!
__device__ __forceinline__ void top2_update(
    float& m1, int32_t& id1, float& m2, float val, int32_t id) {
  if (id < 0 || val <= -1e29f) return;
  if (id1 < 0 || val > m1 || (val == m1 && id < id1)) {
    if (id1 >= 0 && m1 > m2) m2 = m1;
    m1  = val;
    id1 = id;
  } else if (id != id1 && val > m2) {
    m2 = val;
  }
}

// Merge two disjoint top-2 summaries (a) and (b) into (a)
__device__ __forceinline__ void top2_merge(
    float& am1, int32_t& aid1, float& am2,
    float bm1, int32_t bid1, float bm2) {
  if (bid1 < 0 || bm1 <= -1e29f) return;
  if (aid1 < 0 || bm1 > am1 || (bm1 == am1 && bid1 < aid1)) {
    const float prev_am1 = am1;
    am1  = bm1;
    aid1 = bid1;
    am2  = fmaxf(prev_am1, bm2);
  } else {
    if (bid1 != aid1) am2 = fmaxf(am2, bm1);
    else              am2 = fmaxf(am2, bm2);
  }
}

// Reset one slot dynamic context count + 25.3 KB deduplication bitmap (< 2 us!)
__global__ __launch_bounds__(256)
void k_dynctx_reset_slot(
    int32_t*  __restrict__ d_dyn_cnt,
    int32_t*  __restrict__ d_dyn_packed_cnt,
    uint32_t* __restrict__ d_seen_bits,   // [max_slots, seen_words]
    int32_t slot, int32_t seen_words) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  uint32_t* my_bits = d_seen_bits + static_cast<size_t>(slot) * seen_words;
  if (idx < seen_words) my_bits[idx] = 0u;
  if (idx == 0) {
    d_dyn_cnt[slot]        = 0;
    d_dyn_packed_cnt[slot] = 0;
  }
}

// O(1) GPU-deduped dynamic context ingestion (skips static shortlist tokens!)
__global__ __launch_bounds__(256)
void k_dynctx_ingest_tokens(
    const int32_t* __restrict__ d_in_toks,
    int32_t n_toks,
    const int32_t* __restrict__ d_full_to_short,  // [V_full] (>=0 => already in static shortlist)
    int32_t V_full,
    int32_t slot, int32_t seen_words,
    uint32_t*      __restrict__ d_seen_bits,      // [max_slots, seen_words]
    int32_t*       __restrict__ d_dyn_ids,        // [max_slots, kMaxDynCtx]
    int32_t*       __restrict__ d_dyn_cnt) {      // [max_slots]
  const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (i >= n_toks) return;
  const int32_t tok = __ldg(d_in_toks + i);
  if (tok < 0 || tok >= V_full) return;
  if (d_full_to_short != nullptr && __ldg(d_full_to_short + tok) >= 0) return;

  uint32_t* my_bits = d_seen_bits + static_cast<size_t>(slot) * seen_words;
  const uint32_t mask = 1u << (tok & 31);
  const uint32_t prev = atomicOr(&my_bits[tok >> 5], mask);
  if ((prev & mask) == 0u) {
    const int32_t pos = atomicAdd(&d_dyn_cnt[slot], 1);
    if (pos < kMaxDynCtx) {
      d_dyn_ids[static_cast<size_t>(slot) * kMaxDynCtx + pos] = tok;
    } else {
      atomicMin(&d_dyn_cnt[slot], kMaxDynCtx);
    }
  }
}

// Clamp d_dyn_cnt[slot] to kMaxDynCtx (1-thread safeguard after batch ingest)
__global__ __launch_bounds__(32)
void k_dynctx_clamp_cnt(int32_t* __restrict__ d_dyn_cnt, int32_t slot) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    if (d_dyn_cnt[slot] > kMaxDynCtx) d_dyn_cnt[slot] = kMaxDynCtx;
  }
}

// Helper: extract 4 uint32_t Q words for one source row `src_r` and `(k128, t4)` from tiled or row-major NVFP4
template <bool ROW_MAJOR>
__device__ __forceinline__ void load_src_q_row_k128_t4(
    const uint8_t* __restrict__ src_q,
    int32_t src_V, int32_t K, int32_t n_k128,
    int32_t src_r, int k128, int t4,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3) {
  if (src_r < 0 || src_r >= src_V) {
    w0 = w1 = w2 = w3 = 0u;
    return;
  }
  if constexpr (ROW_MAJOR) {
    const int q_rb = K >> 1;
    const int kb   = (k128 << 6) + (t4 << 2);
    const uint8_t* rowp = src_q + static_cast<size_t>(src_r) * q_rb;
    auto rd32 = [&](int off) -> uint32_t {
      return (off + 4 <= q_rb) ? __ldg(reinterpret_cast<const uint32_t*>(rowp + off)) : 0u;
    };
    w0 = rd32(kb +  0);
    w1 = rd32(kb + 16);
    w2 = rd32(kb + 32);
    w3 = rd32(kb + 48);
  } else {
    const int s_rg   = src_r >> 4;
    const int s_grp  = src_r & 7;
    const int s_half = (src_r >> 3) & 1;
    const int s_lane = (s_grp << 2) | t4;
    const size_t t_idx = static_cast<size_t>(s_rg) * static_cast<size_t>(n_k128) + k128;
    const uint4* qp = reinterpret_cast<const uint4*>(src_q + t_idx * 1024ull);
    const uint4 q0 = __ldg(qp + (s_lane << 1) + 0);
    const uint4 q1 = __ldg(qp + (s_lane << 1) + 1);
    w0 = (s_half == 0) ? q0.x : q0.y;
    w1 = (s_half == 0) ? q0.z : q0.w;
    w2 = (s_half == 0) ? q1.x : q1.y;
    w3 = (s_half == 0) ? q1.z : q1.w;
  }
}

// GPU Fast Planar-P6 / Planar-8 Q-Tile Row Packer (`< 15 us` for dyn_ctx, `< 3 ms` for 64K shortlist!)
template <bool ROW_MAJOR>
__global__ __launch_bounds__(256)
void k_dynctx_pack_q_tiles(
    const uint8_t* __restrict__ src_q,
    int32_t src_V, int32_t K, int32_t n_k128,
    const int32_t* __restrict__ d_row_ids,         // [n_rows]
    int32_t fixed_n_rows,
    const int32_t* __restrict__ d_cnt_ptr,         // optional device count
    const int32_t* __restrict__ d_packed_cnt_ptr,  // optional incremental start count
    uint8_t*       __restrict__ dst_q) {           // [n_dst_rg, n_k128, 1024]
  const int32_t n_rows = (d_cnt_ptr != nullptr) ? min(__ldg(d_cnt_ptr), fixed_n_rows) : fixed_n_rows;
  const int32_t p_cnt  = (d_packed_cnt_ptr != nullptr) ? __ldg(d_packed_cnt_ptr) : 0;
  if (n_rows <= p_cnt) return;

  const int32_t rg0 = p_cnt >> 4;
  const int32_t rg1 = (n_rows + 15) >> 4;
  const int tid     = static_cast<int>(threadIdx.x);
  const int wid     = tid >> 5;
  const int lane    = tid & 31;
  const int grp     = lane >> 2;
  const int t4      = lane & 3;

  const int tile_idx = static_cast<int>(blockIdx.x) * 8 + wid;
  const int dst_rg   = tile_idx / n_k128;
  if (dst_rg < rg0 || dst_rg >= rg1) return;
  const int k128     = tile_idx - dst_rg * n_k128;

  const int dr0 = dst_rg * 16 + grp;
  const int dr8 = dr0 + 8;
  const int32_t sr0 = (dr0 < n_rows) ? __ldg(d_row_ids + dr0) : -1;
  const int32_t sr8 = (dr8 < n_rows) ? __ldg(d_row_ids + dr8) : -1;

  uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
  load_src_q_row_k128_t4<ROW_MAJOR>(src_q, src_V, K, n_k128, sr0, k128, t4, a0, a1, a2, a3);
  load_src_q_row_k128_t4<ROW_MAJOR>(src_q, src_V, K, n_k128, sr8, k128, t4, b0, b1, b2, b3);

  uint4* out = reinterpret_cast<uint4*>(dst_q + static_cast<size_t>(tile_idx) * 1024ull);
  out[(lane << 1) + 0] = make_uint4(a0, b0, a1, b1);
  out[(lane << 1) + 1] = make_uint4(a2, b2, a3, b3);
}

// GPU Fast Planar-P6 / Planar-8 S-Tile Row Packer (ZERO bit-unpacking for P6!)
template <bool P6, bool ROW_MAJOR>
__global__ __launch_bounds__(256)
void k_dynctx_pack_s_tiles(
    const uint8_t* __restrict__ src_s,
    int32_t src_V, int32_t K, int32_t n_k256,
    const int32_t* __restrict__ d_row_ids,
    int32_t fixed_n_rows,
    const int32_t* __restrict__ d_cnt_ptr,
    const int32_t* __restrict__ d_packed_cnt_ro,
    uint8_t*       __restrict__ dst_s) {
  const int32_t n_rows = (d_cnt_ptr != nullptr) ? min(__ldg(d_cnt_ptr), fixed_n_rows) : fixed_n_rows;
  const int32_t p_cnt  = (d_packed_cnt_ro != nullptr) ? __ldg(d_packed_cnt_ro) : 0;
  if (n_rows <= p_cnt) return;

  const int32_t rg0  = p_cnt >> 4;
  const int32_t rg1  = (n_rows + 15) >> 4;
  const int tid      = static_cast<int>(threadIdx.x);
  const int tile_idx = static_cast<int>(blockIdx.x) * 16 + (tid >> 4);
  const int idx      = tid & 15;
  const int dst_rg   = tile_idx / n_k256;
  if (dst_rg < rg0 || dst_rg >= rg1) return;
  const int k256     = tile_idx - dst_rg * n_k256;

  const int r_loc = (idx >> 1) + ((idx & 1) << 3);
  const int dr    = dst_rg * 16 + r_loc;
  const int32_t sr = (dr < n_rows) ? __ldg(d_row_ids + dr) : -1;

  if constexpr (ROW_MAJOR) {
    const int sc_rb = K >> 4;
    const int sb    = k256 << 4;
    uint4 pack = make_uint4(0u, 0u, 0u, 0u);
    if (sr >= 0 && sr < src_V && sb + 16 <= sc_rb) {
      pack = __ldg(reinterpret_cast<const uint4*>(
          src_s + static_cast<size_t>(sr) * sc_rb + sb));
    } else if (sr >= 0 && sr < src_V) {
      uint8_t tmp[16];
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        tmp[i] = (sb + i < sc_rb) ? __ldg(src_s + static_cast<size_t>(sr) * sc_rb + sb + i) : 0u;
      }
      pack.x = uint32_t(tmp[0]) | (uint32_t(tmp[1]) << 8) | (uint32_t(tmp[2]) << 16) | (uint32_t(tmp[3]) << 24);
      pack.y = uint32_t(tmp[4]) | (uint32_t(tmp[5]) << 8) | (uint32_t(tmp[6]) << 16) | (uint32_t(tmp[7]) << 24);
      pack.z = uint32_t(tmp[8]) | (uint32_t(tmp[9]) << 8) | (uint32_t(tmp[10]) << 16) | (uint32_t(tmp[11]) << 24);
      pack.w = uint32_t(tmp[12]) | (uint32_t(tmp[13]) << 8) | (uint32_t(tmp[14]) << 16) | (uint32_t(tmp[15]) << 24);
    }
    uint4* out = reinterpret_cast<uint4*>(dst_s + static_cast<size_t>(tile_idx) * 256ull);
    out[idx] = pack;
  } else if constexpr (P6) {
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
    if (sr >= 0 && sr < src_V) {
      const int s_rg   = sr >> 4;
      const int s_grp  = sr & 7;
      const int s_half = (sr >> 3) & 1;
      const int s_idx  = (s_grp << 1) | s_half;
      const size_t st_idx = static_cast<size_t>(s_rg) * static_cast<size_t>(n_k256) + k256;
      const uint32_t* sp = reinterpret_cast<const uint32_t*>(src_s + st_idx * 192ull);
      w0 = __ldg(sp +  0 + s_idx);
      w1 = __ldg(sp + 16 + s_idx);
      w2 = __ldg(sp + 32 + s_idx);
    }
    uint32_t* out = reinterpret_cast<uint32_t*>(dst_s + static_cast<size_t>(tile_idx) * 192ull);
    out[ 0 + idx] = w0;
    out[16 + idx] = w1;
    out[32 + idx] = w2;
  } else {
    uint4 pack = make_uint4(0u, 0u, 0u, 0u);
    if (sr >= 0 && sr < src_V) {
      const int s_rg   = sr >> 4;
      const int s_grp  = sr & 7;
      const int s_half = (sr >> 3) & 1;
      const int s_idx  = (s_grp << 1) | s_half;
      const size_t st_idx = static_cast<size_t>(s_rg) * static_cast<size_t>(n_k256) + k256;
      const uint4* sp = reinterpret_cast<const uint4*>(src_s + st_idx * 256ull);
      pack = __ldg(sp + s_idx);
    }
    uint4* out = reinterpret_cast<uint4*>(dst_s + static_cast<size_t>(tile_idx) * 256ull);
    out[idx] = pack;
  }
}

__global__ __launch_bounds__(32)
void k_dynctx_commit_packed_cnt(
    const int32_t* __restrict__ d_cnt_ptr,
    int32_t*       __restrict__ d_packed_cnt_ptr,
    int32_t slot,
    int32_t cap_r = kMaxDynCtx) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    // P1 #5: Never commit unpacked rows beyond cap_r!
    const int32_t lim = (cap_r < kMaxDynCtx) ? ((cap_r > 0) ? cap_r : 0) : kMaxDynCtx;
    const int32_t c   = __ldg(d_cnt_ptr + slot);
    const int32_t tgt = (c > lim) ? lim : ((c < 0) ? 0 : c);
    const int32_t cur = d_packed_cnt_ptr[slot];
    if (tgt > cur) d_packed_cnt_ptr[slot] = tgt;
  }
}

// =============================================================================
// Fast Dynamic Context Scorer (scores <= 1,024 packed rows in < 15 us for M=1..64!)
// =============================================================================
template <bool P6, ActDtype DTYPE>
__global__ __launch_bounds__(256)
void k_dynctx_score_packed_splits(
    const uint8_t* __restrict__ dyn_q_tiles,
    const uint8_t* __restrict__ dyn_s_tiles,
    const int32_t* __restrict__ dyn_row_ids,      // [kMaxDynCtx] global vocab IDs
    const int32_t* __restrict__ d_dyn_cnt_ptr,    // [1] count of active rows for this slot
    int32_t K, int32_t n_k128, int32_t n_k256,
    float scale_2, uint8_t p6_bo,
    const void*    __restrict__ x_ptr,            // [M, K]
    int32_t M, int32_t n_splits,
    const int32_t* __restrict__ d_draft_toks,     // optional [M]
    bool apply_softcap_flag, float logit_scale, float softcap,
    DynCtxPartial* __restrict__ d_partials) {     // [M, n_splits]
  const int sp = static_cast<int>(blockIdx.x);
  const int m  = static_cast<int>(blockIdx.y);
  if (sp >= n_splits || m >= M) return;

  const int32_t n_dyn = min(__ldg(d_dyn_cnt_ptr), kMaxDynCtx);
  const int tid  = static_cast<int>(threadIdx.x);
  if (n_dyn <= 0) {
    if (tid == 0) {
      d_partials[static_cast<size_t>(m) * n_splits + sp] = {-1e30f, -1e30f, -1, 0};
    }
    return;
  }

  extern __shared__ float s_x[];  // [K] FP32
  __shared__ float   s_m1[8];
  __shared__ float   s_m2[8];
  __shared__ int32_t s_id1[8];
  __shared__ int32_t s_df[8];

  const int wid  = tid >> 5;
  const int lane = tid & 31;

  (void)load_x_row_to_smem<DTYPE, false>(x_ptr, m, K, s_x, tid, 256);
  __syncthreads();

  const int32_t dt = (d_draft_toks != nullptr) ? __ldg(d_draft_toks + m) : -1;
  float   wm1 = -1e30f, wm2 = -1e30f;
  int32_t wid1 = -1, wdf = 0;

  const int stride = n_splits * 8;
  for (int i = sp * 8 + wid; i < n_dyn; i += stride) {
    const float raw_z = warp_dot_glimmer_nvfp4_row<P6, false>(
        dyn_q_tiles, dyn_s_tiles, K, n_k128, n_k256, scale_2, p6_bo, i, s_x, lane);
    if (lane == 0) {
      const int32_t gid = __ldg(dyn_row_ids + i);
      const float val = apply_softcap_flag ? apply_softcap(raw_z, logit_scale, softcap) : raw_z;
      top2_update(wm1, wid1, wm2, val, gid);
      if (dt >= 0 && gid == dt) wdf = 1;
    }
  }
  if (lane == 0) {
    s_m1[wid]  = wm1;
    s_m2[wid]  = wm2;
    s_id1[wid] = wid1;
    s_df[wid]  = wdf;
  }
  __syncthreads();

  if (tid == 0) {
    float   bm1 = -1e30f, bm2 = -1e30f;
    int32_t bid1 = -1, bdf = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      top2_merge(bm1, bid1, bm2, s_m1[w], s_id1[w], s_m2[w]);
      bdf |= s_df[w];
    }
    d_partials[static_cast<size_t>(m) * n_splits + sp] = {bm1, bm2, bid1, bdf};
  }
}

// Self-contained W4A16 top-2 scorer over any GlimmerLmWeightView (static shortlist or full 202K)
template <bool P6, bool ROW_MAJOR, ActDtype DTYPE>
__global__ __launch_bounds__(256)
void k_dynctx_score_view_top2_splits(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    const int32_t* __restrict__ row_id_map,  // optional [N]
    int32_t N, int32_t K, int32_t n_k128, int32_t n_k256,
    float scale_2, uint8_t p6_bo,
    const void*    __restrict__ x_ptr,
    int32_t M, int32_t n_splits,
    bool apply_softcap_flag, float logit_scale, float softcap,
    DynCtxPartial* __restrict__ d_partials) {  // [M, n_splits]
  const int sp = static_cast<int>(blockIdx.x);
  const int m  = static_cast<int>(blockIdx.y);
  if (sp >= n_splits || m >= M) return;

  extern __shared__ float s_x[];
  __shared__ float   s_m1[8];
  __shared__ float   s_m2[8];
  __shared__ int32_t s_id1[8];

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  (void)load_x_row_to_smem<DTYPE, false>(x_ptr, m, K, s_x, tid, 256);
  __syncthreads();

  float   wm1 = -1e30f, wm2 = -1e30f;
  int32_t wid1 = -1;
  const int stride = n_splits * 8;
  for (int i = sp * 8 + wid; i < N; i += stride) {
    const float raw_z = warp_dot_glimmer_nvfp4_row<P6, ROW_MAJOR>(
        q_tiles, s_tiles, K, n_k128, n_k256, scale_2, p6_bo, i, s_x, lane);
    if (lane == 0) {
      const int32_t gid = (row_id_map != nullptr) ? __ldg(row_id_map + i) : i;
      const float val = apply_softcap_flag ? apply_softcap(raw_z, logit_scale, softcap) : raw_z;
      top2_update(wm1, wid1, wm2, val, gid);
    }
  }
  if (lane == 0) {
    s_m1[wid]  = wm1;
    s_m2[wid]  = wm2;
    s_id1[wid] = wid1;
  }
  __syncthreads();

  if (tid == 0) {
    float   bm1 = -1e30f, bm2 = -1e30f;
    int32_t bid1 = -1;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      top2_merge(bm1, bid1, bm2, s_m1[w], s_id1[w], s_m2[w]);
    }
    d_partials[static_cast<size_t>(m) * n_splits + sp] = {bm1, bm2, bid1, 0};
  }
}

__global__ __launch_bounds__(64)
void k_dynctx_reduce_view_top2(
    const DynCtxPartial* __restrict__ d_partials,
    int32_t M, int32_t n_splits,
    int32_t* __restrict__ d_out_argmax,
    float*   __restrict__ d_out_max1,
    float*   __restrict__ d_out_max2) {
  for (int m = static_cast<int>(threadIdx.x); m < M; m += static_cast<int>(blockDim.x)) {
    float   bm1 = -1e30f, bm2 = -1e30f;
    int32_t bid1 = -1;
    const DynCtxPartial* rowp = d_partials + static_cast<size_t>(m) * n_splits;
    for (int sp = 0; sp < n_splits; ++sp) {
      const DynCtxPartial p = rowp[sp];
      top2_merge(bm1, bid1, bm2, p.max1, p.argmax1, p.max2);
    }
    if (d_out_argmax) d_out_argmax[m] = (bid1 >= 0) ? bid1 : 0;
    if (d_out_max1)   d_out_max1[m]   = bm1;
    if (d_out_max2)   d_out_max2[m]   = bm2;
  }
}

// =============================================================================
// Merge Static Shortlist + Dynamic Context + Cond-IF Margin/Confidence Guard
// =============================================================================
__global__ __launch_bounds__(64)
void k_dynctx_merge_and_set_cond_if(
    const int32_t*       __restrict__ d_short_argmax,  // [M]
    const float*         __restrict__ d_short_max1,    // [M]
    const float*         __restrict__ d_short_max2,    // optional [M]
    const DynCtxPartial* __restrict__ d_dyn_partials,  // [M, n_splits]
    int32_t M, int32_t n_splits,
    const int32_t*       __restrict__ d_full_to_short, // [V_full]
    int32_t V_full,
    const int32_t*       __restrict__ d_draft_toks,    // optional [M]
    float   margin_thresh,
    float   min_logit_thresh,
    bool    check_oov_draft,
    bool    prefix_only,
    bool    apply_out_softcap,
    float   softcap,
    int32_t*             __restrict__ d_out_argmax,    // [M]
    float*               __restrict__ d_out_max1,      // optional [M]
    float*               __restrict__ d_out_margin,    // optional [M]
    int32_t*             __restrict__ d_out_accepted,  // optional [M]
    int32_t*             __restrict__ d_run_full_flag, // [1]
    uint64_t*            __restrict__ d_stat_calls,    // optional [1]
    uint64_t*            __restrict__ d_stat_dyn_hits, // optional [1]
    uint64_t*            __restrict__ d_stat_fallbacks,// optional [1]
    CondHandle_t         h_run_full_lm = 0,
    bool                 softcap_dyn_partials = false) {
  __shared__ int32_t s_merged_id[kMaxM];
  __shared__ float   s_merged_m1[kMaxM];
  __shared__ float   s_merged_margin[kMaxM];
  __shared__ int32_t s_row_fb[kMaxM];
  __shared__ int32_t s_row_dyn_hit[kMaxM];

  const int tid = static_cast<int>(threadIdx.x);
  const int32_t M_eff = (M <= 0) ? 0 : ((M > kMaxM) ? kMaxM : M);

  // D6: Loop over all rows m in [0, M_eff) so M > 64 (up to kMaxM == 512) is handled cleanly!
  for (int m = tid; m < M_eff; m += static_cast<int>(blockDim.x)) {
    const int32_t sid1 = (d_short_argmax != nullptr) ? __ldg(d_short_argmax + m) : -1;
    const float   sm1  = (d_short_max1   != nullptr) ? __ldg(d_short_max1   + m) : -1e30f;
    const float   sm2  = (d_short_max2   != nullptr) ? __ldg(d_short_max2   + m) : -1e30f;

    float   dm1 = -1e30f, dm2 = -1e30f;
    int32_t did1 = -1, ddf = 0;
    bool dyn_nonfinite = false;
    if (d_dyn_partials != nullptr && n_splits > 0) {
      const DynCtxPartial* rowp = d_dyn_partials + static_cast<size_t>(m) * n_splits;
      for (int sp = 0; sp < n_splits; ++sp) {
        const DynCtxPartial p = rowp[sp];
        if (p.argmax1 >= 0 && (!isfinite(p.max1) || (p.max2 > -1e20f && !isfinite(p.max2)))) {
          dyn_nonfinite = true;
        }
        top2_merge(dm1, did1, dm2, p.max1, p.argmax1, p.max2);
        ddf |= p.draft_found;
      }
    }

    // D7: Optional direct-caller softcap harmonization for d_dyn_partials vs external softcapped shortlist
    if (softcap_dyn_partials && softcap > 0.0f && did1 >= 0) {
      if (isfinite(dm1)) dm1 = softcap * tanhf(dm1 / softcap);
      if (dm2 > -1e20f && isfinite(dm2)) dm2 = softcap * tanhf(dm2 / softcap);
    }

    int32_t mid1 = sid1;
    float   mm1  = sm1;
    float   mm2  = sm2;
    top2_merge(mm1, mid1, mm2, dm1, did1, dm2);

    const bool dyn_won  = (did1 >= 0 && mid1 == did1 && (did1 != sid1));
    const bool valid_m1 = (mid1 >= 0) && isfinite(mm1) && !dyn_nonfinite &&
                          (d_short_max1 == nullptr || isfinite(sm1));
    const bool valid_m2 = isfinite(mm2) && (mm2 > -1e20f);
    const float margin  = (valid_m1 && valid_m2) ? (mm1 - mm2) : 0.0f;
    const float out_m1  = (apply_out_softcap && softcap > 0.0f)
        ? (softcap * tanhf(mm1 / softcap))
        : mm1;

    int32_t fb = 0;
    // D1 + D2: NaN-safe fail-closed margin guard; missing max2 (mm2 <= -1e20f) forces fb = 1 when margin_thresh > 0!
    if (!valid_m1) fb = 1;
    if (margin_thresh > 0.0f && (!valid_m2 || !(margin >= margin_thresh))) fb = 1;
    // D1: NaN-safe fail-closed min_logit guard
    if (min_logit_thresh > -1e20f && (!isfinite(out_m1) || !(out_m1 >= min_logit_thresh))) fb = 1;
    // D4: Fail-closed OOV draft guard (missing table or out-of-range draft token forces fb = 1!)
    if (check_oov_draft && d_draft_toks != nullptr) {
      const int32_t dt = __ldg(d_draft_toks + m);
      if (d_full_to_short == nullptr || dt < 0 || dt >= V_full ||
          (__ldg(d_full_to_short + dt) < 0 && ddf == 0)) {
        fb = 1;
      }
    }

    s_merged_id[m]     = mid1;
    s_merged_m1[m]     = out_m1;
    s_merged_margin[m] = margin;
    s_row_fb[m]        = fb;
    s_row_dyn_hit[m]   = (dyn_won || ddf != 0) ? 1 : 0;
  }
  __syncthreads();

  __shared__ int32_t s_run_full;
  if (tid == 0) {
    // D12: M < 0 or M > kMaxM fails closed; M == 0 skips full LM and STILL writes CondHandle!
    int32_t run_full = (M < 0 || M > kMaxM) ? 1 : 0;
    int32_t any_hit  = 0;
    if (run_full == 0) {
      if (prefix_only) {
        for (int32_t m = 0; m < M_eff; ++m) {
          any_hit |= s_row_dyn_hit[m];
          if (s_row_fb[m] != 0) {
            run_full = 1;
            break;
          }
          const int32_t dt = (d_draft_toks != nullptr) ? d_draft_toks[m] : -1;
          if (dt >= 0 && s_merged_id[m] != dt) break;  // certified first mismatch
        }
      } else {
        for (int32_t m = 0; m < M_eff; ++m) {
          any_hit |= s_row_dyn_hit[m];
          if (s_row_fb[m] != 0) run_full = 1;
        }
      }
    }
    s_run_full = run_full;
    if (d_run_full_flag)  *d_run_full_flag = run_full;
    if (d_stat_calls)     *d_stat_calls += 1ULL;
    if (d_stat_dyn_hits && any_hit) *d_stat_dyn_hits += 1ULL;
    if (d_stat_fallbacks && run_full) *d_stat_fallbacks += 1ULL;
#if GLIMMER_LM_CERT_HAS_COND_GRAPH
    if (h_run_full_lm != 0) {
      cudaGraphSetConditional(h_run_full_lm, static_cast<unsigned int>(run_full));
    }
#else
    (void)h_run_full_lm;
#endif
  }
  __syncthreads();

  for (int m = tid; m < M_eff; m += static_cast<int>(blockDim.x)) {
    if (d_out_margin) d_out_margin[m] = s_merged_margin[m];
    if (s_run_full == 0) {
      if (d_out_argmax) d_out_argmax[m] = s_merged_id[m];
      if (d_out_max1)   d_out_max1[m]   = s_merged_m1[m];
      if (d_out_accepted && d_draft_toks) {
        const int32_t dt = d_draft_toks[m];
        d_out_accepted[m] = (dt >= 0 && dt == s_merged_id[m]) ? 1 : 0;
      }
    }
  }
}

// Pure-C++ UTF-8 + JSON \uXXXX codepoint classifier for GPT-2 byte-level BPE pure-ASCII tokens
static inline bool is_gpt2_bpe_pure_ascii_json_key(const char* s, size_t len) noexcept {
  size_t i = 0;
  while (i < len) {
    uint32_t cp = 0;
    const uint8_t b0 = static_cast<uint8_t>(s[i]);
    if (b0 == '\\' && i + 1 < len) {
      const char esc = s[i + 1];
      if (esc == 'u' && i + 5 < len) {
        uint32_t hex = 0;
        bool ok = true;
        for (int k = 0; k < 4; ++k) {
          const char ch = s[i + 2 + k];
          hex <<= 4;
          if (ch >= '0' && ch <= '9')      hex |= static_cast<uint32_t>(ch - '0');
          else if (ch >= 'a' && ch <= 'f') hex |= static_cast<uint32_t>(10 + ch - 'a');
          else if (ch >= 'A' && ch <= 'F') hex |= static_cast<uint32_t>(10 + ch - 'A');
          else { ok = false; break; }
        }
        if (!ok) return false;
        cp = hex;
        i += 6;
      } else {
        // standard JSON escape (\n, \t, \", \\, etc.) -> ASCII
        cp = 0x20u;
        i += 2;
      }
    } else if (b0 < 0x80u) {
      cp = b0;
      ++i;
    } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < len) {
      cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6) |
           static_cast<uint32_t>(static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
      i += 2;
    } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < len) {
      cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
           (static_cast<uint32_t>(static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
           static_cast<uint32_t>(static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
      i += 3;
    } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < len) {
      cp = (static_cast<uint32_t>(b0 & 0x07u) << 18) |
           (static_cast<uint32_t>(static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
           (static_cast<uint32_t>(static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) |
           static_cast<uint32_t>(static_cast<uint8_t>(s[i + 3]) & 0x3Fu);
      i += 4;
    } else {
      return false;
    }
    // GPT-2 byte-to-unicode mapping for ASCII bytes [0x00..0x7F]:
    //   0x21..0x7E -> self (< 0x80)
    //   0x00..0x20 -> U+0100..U+0120 (including space Ġ = U+0120, newline Ċ = U+010A, tab ĉ = U+0109)
    //   0x7F       -> U+0121
    const bool ok_ascii = (cp < 0x80u) || (cp >= 0x0100u && cp <= 0x0121u);
    if (!ok_ascii) return false;
  }
  return true;
}

}  // namespace detail

// =============================================================================
// ASCII-First Ranked Shortlist Builder (Fixes `[0..63487]` dropping 81,398 ASCII tokens!)
//   1. Always pins all 2,048 Glimmer special tokens [200000..202047]
//   2. Ranks ALL pure-ASCII tokens (including `"MER"` = 66682!) by ascending BPE ID
//   3. Fills remaining slots up to V_short (64K / 96K / 128K) with lowest-ID multilingual
// =============================================================================
static inline bool build_ascii_first_shortlist_from_tokenizer(
    const std::string& tokenizer_json_path,
    int32_t V_full,
    int32_t V_short,
    std::vector<int32_t>& out_ids,
    int32_t* out_ascii_included = nullptr,
    int32_t* out_ascii_total = nullptr) {
  if (V_short <= 0 || V_short > V_full) return false;
  std::ifstream ifs(tokenizer_json_path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) return false;
  const std::streamsize fsz = ifs.tellg();
  if (fsz <= 0) return false;
  ifs.seekg(0, std::ios::beg);
  std::string data(static_cast<size_t>(fsz), '\0');
  if (!ifs.read(&data[0], fsz)) return false;

  const size_t vpos = data.find("\"vocab\"");
  if (vpos == std::string::npos) return false;
  size_t pos = data.find('{', vpos);
  if (pos == std::string::npos) return false;
  ++pos;

  std::vector<uint8_t> is_ascii(static_cast<size_t>(V_full), 0u);
  int32_t total_ascii = 0;

  while (pos < data.size()) {
    while (pos < data.size() && (data[pos] == ' ' || data[pos] == '\n' ||
                                 data[pos] == '\r' || data[pos] == '\t' || data[pos] == ',')) {
      ++pos;
    }
    if (pos >= data.size() || data[pos] == '}') break;
    if (data[pos] != '"') return false;
    const size_t kstart = ++pos;
    while (pos < data.size()) {
      if (data[pos] == '\\') { pos += 2; continue; }
      if (data[pos] == '"') break;
      ++pos;
    }
    if (pos >= data.size()) return false;
    const size_t klen = pos - kstart;
    ++pos;  // skip closing double quote
    while (pos < data.size() && data[pos] != ':') ++pos;
    if (pos >= data.size()) return false;
    ++pos;  // skip colon
    while (pos < data.size() && (data[pos] == ' ' || data[pos] == '\t')) ++pos;
    int32_t id = 0;
    bool neg = false;
    if (pos < data.size() && data[pos] == '-') { neg = true; ++pos; }
    while (pos < data.size() && data[pos] >= '0' && data[pos] <= '9') {
      id = id * 10 + (data[pos] - '0');
      ++pos;
    }
    if (neg) id = -id;
    if (id >= 0 && id < std::min<int32_t>(V_full, kGlimmerSpecialStart)) {
      if (detail::is_gpt2_bpe_pure_ascii_json_key(data.data() + kstart, klen)) {
        if (!is_ascii[id]) {
          is_ascii[id] = 1u;
          ++total_ascii;
        }
      }
    }
  }

  out_ids.clear();
  out_ids.reserve(static_cast<size_t>(V_short));
  std::vector<uint8_t> taken(static_cast<size_t>(V_full), 0u);

  // 1. Pin all Glimmer special tokens [200000..V_full-1]
  const int32_t sp_start = std::min<int32_t>(kGlimmerSpecialStart, V_full);
  for (int32_t id = sp_start; id < V_full && static_cast<int32_t>(out_ids.size()) < V_short; ++id) {
    out_ids.push_back(id);
    taken[id] = 1u;
  }
  // 2. Pure-ASCII tokens sorted by ascending BPE merge ID (highest frequency first!)
  int32_t ascii_inc = 0;
  for (int32_t id = 0; id < sp_start && static_cast<int32_t>(out_ids.size()) < V_short; ++id) {
    if (is_ascii[id] && !taken[id]) {
      out_ids.push_back(id);
      taken[id] = 1u;
      ++ascii_inc;
    }
  }
  // 3. Remaining multilingual tokens by ascending BPE ID
  for (int32_t id = 0; id < sp_start && static_cast<int32_t>(out_ids.size()) < V_short; ++id) {
    if (!taken[id]) {
      out_ids.push_back(id);
      taken[id] = 1u;
    }
  }

  if (out_ascii_included) *out_ascii_included = ascii_inc;
  if (out_ascii_total)    *out_ascii_total    = total_ascii;
  return static_cast<int32_t>(out_ids.size()) == V_short;
}

// =============================================================================
// GlimmerDynCtxShortlist: Ranked Static Shortlist + Per-Slot Dynamic Context
//                         + `< 15 us` GPU Planar-P6 Packer + Cond-IF Margin Guard
// =============================================================================
struct GlimmerDynCtxShortlist {
  bool     active          = false;
  int32_t  V_full          = 0;
  int32_t  V_short         = 0;
  int32_t  K               = 0;
  int32_t  n_k128          = 0;
  int32_t  n_k256          = 0;
  int32_t  short_row_tiles = 0;
  float    scale_2         = 0.0f;
  uint8_t  is_p6           = 0u;
  uint8_t  p6_base_off     = 0u;
  int32_t  max_slots       = 0;
  int32_t  packed_slot_cap = 0;
  int32_t  seen_words      = 0;
  size_t   vram_bytes      = 0;

  // Static ranked shortlist (Blackwell Warp-Direct Planar-P6 / Planar-8)
  uint8_t*  d_short_q_tiles = nullptr;
  uint8_t*  d_short_s_tiles = nullptr;
  int32_t*  d_short_to_full = nullptr;  // [V_short]
  int32_t*  d_full_to_short = nullptr;  // [V_full] (-1 if OOV, else 0..V_short-1)

  // Per-slot dynamic context tables (`<= 1,024` unique OOV tokens/slot)
  int32_t*  d_dyn_ids        = nullptr;  // [max_slots, kMaxDynCtx]
  int32_t*  d_dyn_cnt        = nullptr;  // [max_slots]
  int32_t*  d_dyn_packed_cnt = nullptr;  // [max_slots]
  uint32_t* d_seen_bits      = nullptr;  // [max_slots, seen_words]

  // Packed contiguous Planar-P6 / Planar-8 tiles for up to `packed_slot_cap` slots (`3.67 MiB/slot`)
  uint8_t*  d_dyn_q_tiles    = nullptr;
  uint8_t*  d_dyn_s_tiles    = nullptr;
  size_t    dyn_q_slot_bytes = 0;
  size_t    dyn_s_slot_bytes = 0;

  // Scratch workspace for dynamic-context scoring + top-2 + Cond-IF guard
  DynCtxPartial* d_dyn_partials   = nullptr;  // [kMaxM, kMaxDynSplits]
  DynCtxPartial* d_short_partials = nullptr;  // [kMaxM, kMaxShortSplits]
  int32_t*       d_short_argmax   = nullptr;  // [kMaxM]
  float*         d_short_max1     = nullptr;  // [kMaxM]
  float*         d_short_max2     = nullptr;  // [kMaxM]
  int32_t*       d_run_full       = nullptr;  // [1]
  int32_t*       d_tmp_ingest     = nullptr;  // [kMaxDynCtx] host-ingest staging
  uint64_t*      d_stat_calls     = nullptr;  // [1]
  uint64_t*      d_stat_dyn_hits  = nullptr;  // [1]
  uint64_t*      d_stat_fallbacks = nullptr;  // [1]

  GlimmerLmWeightView short_view() const noexcept {
    GlimmerLmWeightView v{};
    v.q_tiles      = d_short_q_tiles;
    v.s_tiles      = d_short_s_tiles;
    v.row_id_map   = d_short_to_full;
    v.N            = V_short;
    v.K            = K;
    v.n_row_tiles  = short_row_tiles;
    v.n_k128_tiles = n_k128;
    v.n_k256_tiles = n_k256;
    v.scale_2      = scale_2;
    v.is_p6        = is_p6;
    v.p6_base_off  = p6_base_off;
    v.is_row_major = 0u;
    return v;
  }

  // Zero-copy bridge to populate a `glimmer_tc::Nvfp4Matrix` descriptor for `glimmer_tma::lm_head_nvfp4_best`
  template <typename Nvfp4MatT>
  void fill_short_nvfp4_matrix(Nvfp4MatT* dst) const noexcept {
    if (!dst) return;
    *dst = Nvfp4MatT{};
    dst->q_tiles         = d_short_q_tiles;
    dst->s_tiles         = d_short_s_tiles;
    dst->row_id_map      = d_short_to_full;
    dst->N               = V_short;
    dst->K               = K;
    dst->n_row_tiles     = short_row_tiles;
    dst->n_k128_tiles    = n_k128;
    dst->n_k256_tiles    = n_k256;
    dst->uniform_scale_2 = scale_2;
    dst->is_p6           = is_p6;
    dst->p6_base_off     = p6_base_off;
    dst->seg_desc.uniform_s2   = scale_2;
    dst->seg_desc.num_segments = 1u;
    dst->seg_desc.seg_end[0]   = V_short;
    dst->seg_desc.seg_s2[0]    = scale_2;
  }

  void destroy() {
    auto sf = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
    sf(d_short_q_tiles); sf(d_short_s_tiles); sf(d_short_to_full); sf(d_full_to_short);
    sf(d_dyn_ids); sf(d_dyn_cnt); sf(d_dyn_packed_cnt); sf(d_seen_bits);
    sf(d_dyn_q_tiles); sf(d_dyn_s_tiles);
    sf(d_dyn_partials); sf(d_short_partials);
    sf(d_short_argmax); sf(d_short_max1); sf(d_short_max2);
    sf(d_run_full); sf(d_tmp_ingest);
    sf(d_stat_calls); sf(d_stat_dyn_hits); sf(d_stat_fallbacks);
    active = false;
    V_full = V_short = K = n_k128 = n_k256 = short_row_tiles = 0;
    max_slots = packed_slot_cap = seen_words = 0;
    vram_bytes = 0;
  }

  // Build static ranked shortlist + per-slot dynamic context directly on GPU from `full_lm_head`!
  bool init_from_ranked_ids(
      const GlimmerLmWeightView& full_lm_head,
      const int32_t*             h_ranked_ids,
      int32_t                    req_V_short,
      int32_t                    req_max_slots = 8,
      int32_t                    req_packed_slots = 4,
      cudaStream_t               stream = nullptr) {
    destroy();
    if (!full_lm_head.valid() || !h_ranked_ids || req_V_short <= 0 ||
        req_V_short > full_lm_head.N || req_max_slots <= 0) {
      return false;
    }

    V_full          = full_lm_head.N;
    V_short         = req_V_short;
    K               = full_lm_head.K;
    n_k128          = full_lm_head.n_k128_tiles;
    n_k256          = full_lm_head.n_k256_tiles;
    short_row_tiles = (V_short + 15) >> 4;
    scale_2         = full_lm_head.scale_2;
    is_p6           = full_lm_head.is_row_major ? 0u : full_lm_head.is_p6;
    p6_base_off     = is_p6 ? full_lm_head.p6_base_off : 0u;
    max_slots       = req_max_slots;
    // P0 #2: Guarantee 1:1 packed buffer per slot (packed_slot_cap >= max_slots) so concurrent slots NEVER alias!
    packed_slot_cap = std::max<int32_t>(req_max_slots, req_packed_slots);
    seen_words      = (V_full + 31) >> 5;

    const size_t s_tile_b    = is_p6 ? 192ull : 256ull;
    const size_t sq_bytes    = static_cast<size_t>(short_row_tiles) * n_k128 * 1024ull;
    const size_t ss_bytes    = static_cast<size_t>(short_row_tiles) * n_k256 * s_tile_b;
    dyn_q_slot_bytes         = static_cast<size_t>(kMaxDynRowTiles) * n_k128 * 1024ull;
    dyn_s_slot_bytes         = static_cast<size_t>(kMaxDynRowTiles) * n_k256 * s_tile_b;

    auto ok = [](cudaError_t e) { return e == cudaSuccess; };
    if (!ok(cudaMalloc(&d_short_q_tiles, sq_bytes)) ||
        !ok(cudaMalloc(&d_short_s_tiles, ss_bytes)) ||
        !ok(cudaMalloc(&d_short_to_full, static_cast<size_t>(V_short) * sizeof(int32_t))) ||
        !ok(cudaMalloc(&d_full_to_short, static_cast<size_t>(V_full) * sizeof(int32_t))) ||
        !ok(cudaMalloc(&d_dyn_ids,       static_cast<size_t>(max_slots) * kMaxDynCtx * sizeof(int32_t))) ||
        !ok(cudaMalloc(&d_dyn_cnt,       static_cast<size_t>(max_slots) * sizeof(int32_t))) ||
        !ok(cudaMalloc(&d_dyn_packed_cnt,static_cast<size_t>(max_slots) * sizeof(int32_t))) ||
        !ok(cudaMalloc(&d_seen_bits,     static_cast<size_t>(max_slots) * seen_words * sizeof(uint32_t))) ||
        !ok(cudaMalloc(&d_dyn_q_tiles,   static_cast<size_t>(packed_slot_cap) * dyn_q_slot_bytes)) ||
        !ok(cudaMalloc(&d_dyn_s_tiles,   static_cast<size_t>(packed_slot_cap) * dyn_s_slot_bytes)) ||
        !ok(cudaMalloc(&d_dyn_partials,  static_cast<size_t>(kMaxM) * kMaxDynSplits * sizeof(DynCtxPartial))) ||
        !ok(cudaMalloc(&d_short_partials,static_cast<size_t>(kMaxM) * kMaxShortSplits * sizeof(DynCtxPartial))) ||
        !ok(cudaMalloc(&d_short_argmax,  static_cast<size_t>(kMaxM) * sizeof(int32_t))) ||
        !ok(cudaMalloc(&d_short_max1,    static_cast<size_t>(kMaxM) * sizeof(float))) ||
        !ok(cudaMalloc(&d_short_max2,    static_cast<size_t>(kMaxM) * sizeof(float))) ||
        !ok(cudaMalloc(&d_run_full,      sizeof(int32_t))) ||
        !ok(cudaMalloc(&d_tmp_ingest,    static_cast<size_t>(kMaxDynCtx) * sizeof(int32_t))) ||
        !ok(cudaMalloc(&d_stat_calls,    sizeof(uint64_t))) ||
        !ok(cudaMalloc(&d_stat_dyn_hits, sizeof(uint64_t))) ||
        !ok(cudaMalloc(&d_stat_fallbacks,sizeof(uint64_t)))) {
      destroy();
      return false;
    }

    std::vector<int32_t> h_f2s(static_cast<size_t>(V_full), -1);
    for (int32_t i = 0; i < V_short; ++i) {
      const int32_t gid = h_ranked_ids[i];
      if (gid >= 0 && gid < V_full) h_f2s[gid] = i;
    }
    if (!ok(cudaMemcpyAsync(d_short_to_full, h_ranked_ids, static_cast<size_t>(V_short) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream)) ||
        !ok(cudaMemcpyAsync(d_full_to_short, h_f2s.data(), static_cast<size_t>(V_full) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream)) ||
        !ok(cudaMemsetAsync(d_dyn_cnt,        0, static_cast<size_t>(max_slots) * sizeof(int32_t), stream)) ||
        !ok(cudaMemsetAsync(d_dyn_packed_cnt, 0, static_cast<size_t>(max_slots) * sizeof(int32_t), stream)) ||
        !ok(cudaMemsetAsync(d_seen_bits,      0, static_cast<size_t>(max_slots) * seen_words * sizeof(uint32_t), stream)) ||
        !ok(cudaMemsetAsync(d_stat_calls,     0, sizeof(uint64_t), stream)) ||
        !ok(cudaMemsetAsync(d_stat_dyn_hits,  0, sizeof(uint64_t), stream)) ||
        !ok(cudaMemsetAsync(d_stat_fallbacks, 0, sizeof(uint64_t), stream))) {
      destroy();
      return false;
    }

    // Pack static shortlist directly on GPU from `full_lm_head`!
    const int32_t total_q_tiles = short_row_tiles * n_k128;
    const int32_t total_s_tiles = short_row_tiles * n_k256;
    if (full_lm_head.is_row_major) {
      detail::k_dynctx_pack_q_tiles<true><<<(total_q_tiles + 7) / 8, 256, 0, stream>>>(
          full_lm_head.q_tiles, V_full, K, n_k128, d_short_to_full, V_short,
          nullptr, nullptr, d_short_q_tiles);
      detail::k_dynctx_pack_s_tiles<false, true><<<(total_s_tiles + 15) / 16, 256, 0, stream>>>(
          full_lm_head.s_tiles, V_full, K, n_k256, d_short_to_full, V_short,
          nullptr, nullptr, d_short_s_tiles);
    } else if (is_p6) {
      detail::k_dynctx_pack_q_tiles<false><<<(total_q_tiles + 7) / 8, 256, 0, stream>>>(
          full_lm_head.q_tiles, V_full, K, n_k128, d_short_to_full, V_short,
          nullptr, nullptr, d_short_q_tiles);
      detail::k_dynctx_pack_s_tiles<true, false><<<(total_s_tiles + 15) / 16, 256, 0, stream>>>(
          full_lm_head.s_tiles, V_full, K, n_k256, d_short_to_full, V_short,
          nullptr, nullptr, d_short_s_tiles);
    } else {
      detail::k_dynctx_pack_q_tiles<false><<<(total_q_tiles + 7) / 8, 256, 0, stream>>>(
          full_lm_head.q_tiles, V_full, K, n_k128, d_short_to_full, V_short,
          nullptr, nullptr, d_short_q_tiles);
      detail::k_dynctx_pack_s_tiles<false, false><<<(total_s_tiles + 15) / 16, 256, 0, stream>>>(
          full_lm_head.s_tiles, V_full, K, n_k256, d_short_to_full, V_short,
          nullptr, nullptr, d_short_s_tiles);
    }

    if (!ok(cudaStreamSynchronize(stream))) {
      destroy();
      return false;
    }

    vram_bytes = sq_bytes + ss_bytes +
                 static_cast<size_t>(packed_slot_cap) * (dyn_q_slot_bytes + dyn_s_slot_bytes) +
                 static_cast<size_t>(V_short + V_full) * sizeof(int32_t);
    active = true;
    return true;
  }

  void reset_slot(int32_t slot, cudaStream_t stream = nullptr) const {
    if (!active || slot < 0 || slot >= max_slots) return;
    detail::k_dynctx_reset_slot<<<(seen_words + 255) / 256, 256, 0, stream>>>(
        d_dyn_cnt, d_dyn_packed_cnt, d_seen_bits, slot, seen_words);
  }

  // Pack newly ingested OOV rows [packed_cnt .. n_dyn) directly from `full_lm_head` Planar-P6 (< 15 us!)
  void pack_slot_rows_gpu(
      const GlimmerLmWeightView& full_lm_head,
      int32_t slot,
      int32_t max_rows_hint = kMaxDynCtx,
      cudaStream_t stream = nullptr) const {
    if (!active || !full_lm_head.valid() || slot < 0 || slot >= max_slots) return;
    const int32_t pslot = slot;  // P0 #2: packed_slot_cap >= max_slots -> 0 cross-slot aliasing!
    const int32_t cap_r = std::max<int32_t>(16, std::min<int32_t>(max_rows_hint, kMaxDynCtx));
    const int32_t n_rg  = (cap_r + 15) >> 4;
    const int32_t tq    = n_rg * n_k128;
    const int32_t ts    = n_rg * n_k256;

    const int32_t* ids_ptr = d_dyn_ids + static_cast<size_t>(slot) * kMaxDynCtx;
    uint8_t*       dq_ptr  = d_dyn_q_tiles + static_cast<size_t>(pslot) * dyn_q_slot_bytes;
    uint8_t*       ds_ptr  = d_dyn_s_tiles + static_cast<size_t>(pslot) * dyn_s_slot_bytes;

    if (full_lm_head.is_row_major) {
      detail::k_dynctx_pack_q_tiles<true><<<(tq + 7) / 8, 256, 0, stream>>>(
          full_lm_head.q_tiles, V_full, K, n_k128, ids_ptr, kMaxDynCtx,
          d_dyn_cnt + slot, d_dyn_packed_cnt + slot, dq_ptr);
      detail::k_dynctx_pack_s_tiles<false, true><<<(ts + 15) / 16, 256, 0, stream>>>(
          full_lm_head.s_tiles, V_full, K, n_k256, ids_ptr, kMaxDynCtx,
          d_dyn_cnt + slot, d_dyn_packed_cnt + slot, ds_ptr);
    } else if (is_p6) {
      detail::k_dynctx_pack_q_tiles<false><<<(tq + 7) / 8, 256, 0, stream>>>(
          full_lm_head.q_tiles, V_full, K, n_k128, ids_ptr, kMaxDynCtx,
          d_dyn_cnt + slot, d_dyn_packed_cnt + slot, dq_ptr);
      detail::k_dynctx_pack_s_tiles<true, false><<<(ts + 15) / 16, 256, 0, stream>>>(
          full_lm_head.s_tiles, V_full, K, n_k256, ids_ptr, kMaxDynCtx,
          d_dyn_cnt + slot, d_dyn_packed_cnt + slot, ds_ptr);
    } else {
      detail::k_dynctx_pack_q_tiles<false><<<(tq + 7) / 8, 256, 0, stream>>>(
          full_lm_head.q_tiles, V_full, K, n_k128, ids_ptr, kMaxDynCtx,
          d_dyn_cnt + slot, d_dyn_packed_cnt + slot, dq_ptr);
      detail::k_dynctx_pack_s_tiles<false, false><<<(ts + 15) / 16, 256, 0, stream>>>(
          full_lm_head.s_tiles, V_full, K, n_k256, ids_ptr, kMaxDynCtx,
          d_dyn_cnt + slot, d_dyn_packed_cnt + slot, ds_ptr);
    }
    detail::k_dynctx_commit_packed_cnt<<<1, 32, 0, stream>>>(d_dyn_cnt, d_dyn_packed_cnt, slot, cap_r);
  }

  // Ingest device token IDs (prompt or recent output) + incrementally pack new OOV rows on GPU!
  void ingest_and_pack_gpu(
      const GlimmerLmWeightView& full_lm_head,
      int32_t slot,
      const int32_t* d_toks,
      int32_t n_toks,
      cudaStream_t stream = nullptr,
      int32_t max_rows_hint = kMaxDynCtx) const {
    if (!active || slot < 0 || slot >= max_slots || !d_toks || n_toks <= 0) return;
    detail::k_dynctx_ingest_tokens<<<(n_toks + 255) / 256, 256, 0, stream>>>(
        d_toks, n_toks, d_full_to_short, V_full, slot, seen_words,
        d_seen_bits, d_dyn_ids, d_dyn_cnt);
    detail::k_dynctx_clamp_cnt<<<1, 32, 0, stream>>>(d_dyn_cnt, slot);
    pack_slot_rows_gpu(full_lm_head, slot, max_rows_hint, stream);
  }

  // Convenience host-token ingestion (chunks up to kMaxDynCtx at a time)
  cudaError_t ingest_and_pack_host(
      const GlimmerLmWeightView& full_lm_head,
      int32_t slot,
      const int32_t* h_toks,
      int32_t n_toks,
      cudaStream_t stream = nullptr) const {
    if (!active || slot < 0 || slot >= max_slots || !h_toks || n_toks <= 0) return cudaSuccess;
    for (int32_t off = 0; off < n_toks; off += kMaxDynCtx) {
      const int32_t chunk = std::min<int32_t>(kMaxDynCtx, n_toks - off);
      cudaError_t ce = cudaMemcpyAsync(d_tmp_ingest, h_toks + off,
                                       static_cast<size_t>(chunk) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream);
      if (ce != cudaSuccess) return ce;
      detail::k_dynctx_ingest_tokens<<<(chunk + 255) / 256, 256, 0, stream>>>(
          d_tmp_ingest, chunk, d_full_to_short, V_full, slot, seen_words,
          d_seen_bits, d_dyn_ids, d_dyn_cnt);
    }
    detail::k_dynctx_clamp_cnt<<<1, 32, 0, stream>>>(d_dyn_cnt, slot);
    pack_slot_rows_gpu(full_lm_head, slot, kMaxDynCtx, stream);
    return cudaSuccess;
  }

  // Self-contained static shortlist top-2 scorer (produces d_short_argmax, d_short_max1, d_short_max2)
  template <ActDtype DTYPE = ActDtype::BF16>
  void score_static_shortlist_top2(
      const void* x_ptr, int32_t M,
      cudaStream_t stream,
      const DynCtxGuardOpts& opts = DynCtxGuardOpts{}) const {
    if (!active || M <= 0 || M > kMaxM) return;
    const int32_t sms = glimmer_hw::glimmer_device_profile().effective_sms();
    const int32_t n_splits = std::max<int32_t>(1, std::min<int32_t>(kMaxShortSplits, (sms + M - 1) / M));
    const size_t smem_x = static_cast<size_t>(K) * sizeof(float);
    const dim3 grid(static_cast<unsigned>(n_splits), static_cast<unsigned>(M));
    const float sc_cap      = opts.inputs_are_softcapped ? opts.softcap : 0.0f;
    const bool  score_scale = opts.apply_softcap || opts.inputs_are_softcapped;
    if (is_p6) {
      detail::k_dynctx_score_view_top2_splits<true, false, DTYPE><<<grid, 256, smem_x, stream>>>(
          d_short_q_tiles, d_short_s_tiles, d_short_to_full, V_short, K, n_k128, n_k256,
          scale_2, p6_base_off, x_ptr, M, n_splits,
          score_scale, opts.logit_scale, sc_cap, d_short_partials);
    } else {
      detail::k_dynctx_score_view_top2_splits<false, false, DTYPE><<<grid, 256, smem_x, stream>>>(
          d_short_q_tiles, d_short_s_tiles, d_short_to_full, V_short, K, n_k128, n_k256,
          scale_2, p6_base_off, x_ptr, M, n_splits,
          score_scale, opts.logit_scale, sc_cap, d_short_partials);
    }
    detail::k_dynctx_reduce_view_top2<<<1, 64, 0, stream>>>(
        d_short_partials, M, n_splits, d_short_argmax, d_short_max1, d_short_max2);
  }

  // Score packed dynamic context rows + merge with static shortlist + evaluate Cond-IF guard!
  template <ActDtype DTYPE = ActDtype::BF16>
  void dispatch_score_merge_and_guard(
      int32_t slot,
      const void* x_ptr, int32_t M,
      const int32_t* d_draft_toks,     // optional [M]
      const int32_t* ext_short_argmax, // optional [M] (nullptr => internal d_short_argmax)
      const float*   ext_short_max1,   // optional [M]
      const float*   ext_short_max2,   // optional [M]
      int32_t*       d_out_argmax,     // [M]
      float*         d_out_max1,       // optional [M]
      float*         d_out_margin,     // optional [M]
      int32_t*       d_out_accepted,   // optional [M]
      cudaStream_t   stream,
      const DynCtxGuardOpts& opts = DynCtxGuardOpts{},
      CondHandle_t   h_run_full_lm = 0) const {
    if (!active || slot < 0 || slot >= max_slots || M <= 0 || M > kMaxM) {
      // D12: Always write CondHandle & d_run_full even on M == 0 / invalid-arg early exit!
      const int32_t fb_val = (M == 0) ? 0 : 1;
      if (h_run_full_lm != 0 || d_run_full != nullptr) {
        glimmer_lm_cert::detail::k_lm_cert_force_cond_if<<<1u, 32u, 0, stream>>>(
            d_run_full, fb_val, h_run_full_lm);
      }
      return;
    }

    const int32_t pslot    = slot;  // P0 #2: packed_slot_cap >= max_slots -> 0 cross-slot aliasing!
    const int32_t n_splits = (M <= 1) ? 16 : ((M <= 4) ? 12 : ((M <= 16) ? 6 : 2));
    const size_t  smem_x   = static_cast<size_t>(K) * sizeof(float);
    const dim3    grid(static_cast<unsigned>(n_splits), static_cast<unsigned>(M));

    const uint8_t* dq_ptr  = d_dyn_q_tiles + static_cast<size_t>(pslot) * dyn_q_slot_bytes;
    const uint8_t* ds_ptr  = d_dyn_s_tiles + static_cast<size_t>(pslot) * dyn_s_slot_bytes;
    const int32_t* ids_ptr = d_dyn_ids + static_cast<size_t>(slot) * kMaxDynCtx;
    // D7 + P0-5: When inputs_are_softcapped == true, ALWAYS apply the identical softcap to d_dyn_partials
    //     so dynamic logits compare in the exact same space as external softcapped max1/max2!
    //     When apply_logit_scale == true (Tier B pre-softcap merge), multiply dynamic logits by
    //     opts.logit_scale (5.10x output_multiplier) WITHOUT tanh softcap (sc_cap == 0.0f)!
    const float sc_cap      = opts.inputs_are_softcapped ? opts.softcap : 0.0f;
    const bool  score_scale = opts.apply_softcap || opts.inputs_are_softcapped || opts.apply_logit_scale;

    if (is_p6) {
      detail::k_dynctx_score_packed_splits<true, DTYPE><<<grid, 256, smem_x, stream>>>(
          dq_ptr, ds_ptr, ids_ptr, d_dyn_packed_cnt + slot, K, n_k128, n_k256,
          scale_2, p6_base_off, x_ptr, M, n_splits, d_draft_toks,
          score_scale, opts.logit_scale, sc_cap, d_dyn_partials);
    } else {
      detail::k_dynctx_score_packed_splits<false, DTYPE><<<grid, 256, smem_x, stream>>>(
          dq_ptr, ds_ptr, ids_ptr, d_dyn_packed_cnt + slot, K, n_k128, n_k256,
          scale_2, p6_base_off, x_ptr, M, n_splits, d_draft_toks,
          score_scale, opts.logit_scale, sc_cap, d_dyn_partials);
    }

    // D3: Never mix external ext_short_argmax with internal d_short_max1 (or vice versa): fail closed!
    if ((ext_short_argmax != nullptr) != (ext_short_max1 != nullptr)) {
      if (h_run_full_lm != 0 || d_run_full != nullptr) {
        glimmer_lm_cert::detail::k_lm_cert_force_cond_if<<<1u, 32u, 0, stream>>>(
            d_run_full, 1, h_run_full_lm);
      }
      return;
    }
    const bool use_ext_short = (ext_short_argmax != nullptr && ext_short_max1 != nullptr);
    const int32_t* sa = use_ext_short ? ext_short_argmax : d_short_argmax;
    const float*   s1 = use_ext_short ? ext_short_max1   : d_short_max1;
    const float*   s2 = (ext_short_max2 != nullptr)
                            ? ext_short_max2
                            : (use_ext_short ? nullptr : d_short_max2);
    const bool apply_out_cap = opts.apply_softcap && !opts.inputs_are_softcapped;

    detail::k_dynctx_merge_and_set_cond_if<<<1, 64, 0, stream>>>(
        sa, s1, s2, d_dyn_partials, M, n_splits, d_full_to_short, V_full, d_draft_toks,
        opts.fallback_margin_thresh, opts.fallback_min_logit_thresh,
        opts.check_oov_draft, opts.prefix_only, apply_out_cap, opts.softcap,
        d_out_argmax, d_out_max1, d_out_margin, d_out_accepted,
        d_run_full, d_stat_calls, d_stat_dyn_hits, d_stat_fallbacks, h_run_full_lm);
  }

  // Zero-Sync CUDA 12.4+/13.0 `cudaGraphCondTypeIf` Dispatch (Static Shortlist + DynCtx -> IF(fallback) Full 202K!)
  template <ActDtype DTYPE = ActDtype::BF16, typename FullLmFallbackFn>
  cudaError_t dispatch_dynctx_cond_if(
      int32_t        slot,
      const void*    x_ptr,
      int32_t        M,
      const int32_t* d_draft_toks,
      const int32_t* ext_short_argmax,  // nullptr => runs built-in score_static_shortlist_top2
      const float*   ext_short_max1,
      const float*   ext_short_max2,
      int32_t*       d_out_argmax,
      float*         d_out_max1,
      float*         d_out_margin,
      int32_t*       d_out_accepted,
      cudaStream_t   stream,
      cudaGraph_t    root_graph,
      cudaStream_t   cap_stream,
      FullLmFallbackFn&& full_lm_fallback_fn,
      const DynCtxGuardOpts& opts = DynCtxGuardOpts{},
      bool*          out_used_cond_if = nullptr,
      bool*          out_eager_skipped = nullptr) const {
    if (out_used_cond_if)  *out_used_cond_if  = false;
    if (out_eager_skipped) *out_eager_skipped = false;
    if (!active || slot < 0 || slot >= max_slots || M <= 0 || M > kMaxM) return cudaErrorInvalidValue;
    if ((ext_short_argmax != nullptr) != (ext_short_max1 != nullptr)) return cudaErrorInvalidValue;

    if (ext_short_argmax == nullptr) {
      score_static_shortlist_top2<DTYPE>(x_ptr, M, stream, opts);
    }

#if GLIMMER_LM_CERT_HAS_COND_GRAPH
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
         cap_st == cudaStreamCaptureStatusActive);

    if (is_capturing) {
      if (cap_stream == nullptr) return cudaErrorInvalidValue;
      cudaGraph_t root_g_use = root_graph;
      if (root_g_use == nullptr) {
        unsigned long long cap_id_tmp = 0;
        const cudaGraphNode_t* deps_tmp = nullptr;
        size_t nd_tmp = 0;
        if (glimmer_lm_cert::detail::stream_get_capture_info_compat(
                stream, &cap_st, &cap_id_tmp, &root_g_use, &deps_tmp, &nd_tmp) != cudaSuccess) {
          root_g_use = nullptr;
        }
      }
      if (root_g_use == nullptr) return cudaErrorInvalidValue;

      CondHandle_t h_run_full_lm = 0;
      cudaError_t ce = cudaGraphConditionalHandleCreate(&h_run_full_lm, root_g_use, 0u, 0u);
      if (ce != cudaSuccess || h_run_full_lm == 0) return (ce != cudaSuccess) ? ce : cudaErrorUnknown;

      dispatch_score_merge_and_guard<DTYPE>(
          slot, x_ptr, M, d_draft_toks, ext_short_argmax, ext_short_max1, ext_short_max2,
          d_out_argmax, d_out_max1, d_out_margin, d_out_accepted,
          stream, opts, h_run_full_lm);

      ce = glimmer_lm_cert::detail::inject_if_into_capturing_stream(
          stream, cap_stream, h_run_full_lm, std::forward<FullLmFallbackFn>(full_lm_fallback_fn));
      if (ce != cudaSuccess) return ce;

      if (out_used_cond_if) *out_used_cond_if = true;
      return cudaSuccess;
    }
#else
    (void)root_graph; (void)cap_stream;
#endif

    dispatch_score_merge_and_guard<DTYPE>(
        slot, x_ptr, M, d_draft_toks, ext_short_argmax, ext_short_max1, ext_short_max2,
        d_out_argmax, d_out_max1, d_out_margin, d_out_accepted, stream, opts, 0);
    int32_t run_full = 1;
    cudaError_t ce = cudaMemcpyAsync(&run_full, d_run_full, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    if (ce != cudaSuccess) return ce;
    ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) return ce;
    if (run_full != 0) {
      full_lm_fallback_fn(stream);
    } else if (out_eager_skipped) {
      *out_eager_skipped = true;
    }
    return cudaSuccess;
  }
};

}  // namespace glimmer_dynctx
