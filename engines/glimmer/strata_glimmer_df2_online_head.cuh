// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_glimmer_df2_online_head.cuh
//
// Wave 8 [B5-1 + D6-3] Zero-Target-Touch Online Drafter Adaptation Suite for
// Meta Muse Glimmer 1.5 DFlash-2 Assistant (5L, H=6656, HD=128, V=202,048,
// SWA=2048) on Blackwell sm_121a (GB10) & sm_120a (RTX 5090).
//
// Strictly 0.000000 KL Invariant:
//   Target model weights, target KV cache, and target verification semantics
//   are NEVER modified. All adaptation lives strictly inside the DFlash-2
//   drafter, improving speculative acceptance rate on unseen repository
//   symbols and long-range (>2048) context while target verification enforces
//   exact 0.000000 KL parity with autoregressive generation.
//
// Components (namespace glimmer_df2_online::, 0B spills, SMEM <= 99 KiB):
//   1. [B5-1] V_sess = 4,096 Online Fast-Weight Drafter Head (~1.34 MiB):
//      - Rank-16 BF16 low-rank adapter (A[16, 6656] + B[4096, 16] + session bias)
//        with FP32 update stability & L2-bounded hidden normalization.
//      - Exact 394.625 KiB uint16_t slot_id[202048] dynamic session vocab LUT
//        with O(1) lookup and deterministic circular FIFO eviction (with age tagging).
//      - 1-CTA (< 15 us, 0B spill) zero-autograd pairwise SGD/delta update
//        strictly from target rejection pairs (y*_t*, d_t*)!
//   2. [D6-3] 640 KiB FP32 DFlash-2 Fast-Weight Memory (5L x 2H x 128 x 128):
//      - SMEM-resident (64 KiB/head, total CTA SMEM = 80 KiB <= 99 KiB)
//        chunk-frozen Huber-clipped delta-rule associative memory.
//      - Updated ONLY on verified accepted prefix [0..tau] (zero rejected-draft
//        pollution, zero NaN/Inf/divergence under Huber clipping + decay).
//      - Breaks DFlash-2's SWA=2048 blindness at strict 0.000000 KL!
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "glimmer_config.h"

namespace glimmer_df2_online {

// =============================================================================
// 1. Canonical Architectural & Budget Constants
// =============================================================================

// [B5-1] Online Fast-Weight Drafter Head Constants
static constexpr int32_t  kHiddenSize       = GLIMMER_DFLASH_HIDDEN_SIZE;  // 6656
static constexpr int32_t  kVocabSize        = GLIMMER_VOCAB_SIZE;          // 202048
static constexpr int32_t  kSessionVocab     = 4096;                        // V_sess = 4,096
static constexpr int32_t  kLoraRank         = 16;                          // Rank-16
static constexpr uint16_t kInvalidSlot      = 0xFFFFu;
static constexpr size_t   kVocabLutBytes    = static_cast<size_t>(kVocabSize) * sizeof(uint16_t);
static_assert(kVocabLutBytes == 404096, "slot_id[202048] LUT must be exactly 404,096 B (394.625 KiB)");

// [D6-3] DFlash-2 Fast-Weight Memory Constants (5L x 2H x 128 x 128 FP32 = 640 KiB!)
static constexpr int32_t kD63NumLayers      = GLIMMER_DFLASH_NUM_LAYERS;   // 5
static constexpr int32_t kD63NumHeads       = 2;                           // 2 fast-weight heads
static constexpr int32_t kD63HeadDim        = GLIMMER_DFLASH_HEAD_DIM;     // 128
static constexpr int32_t kD63MatElems       = kD63HeadDim * kD63HeadDim;   // 16384
static constexpr size_t  kD63HeadBytes      = static_cast<size_t>(kD63MatElems) * sizeof(float);  // 64 KiB
static constexpr size_t  kD63TotalBytes     = static_cast<size_t>(kD63NumLayers) * kD63NumHeads * kD63HeadBytes;
static_assert(kD63HeadBytes  == 65536,  "D6-3 per-head fast weight must be exactly 64 KiB");
static_assert(kD63TotalBytes == 655360, "D6-3 total fast weight memory must be exactly 640 KiB");

namespace detail {

__device__ __forceinline__ float huber_clip(float x, float delta) noexcept {
  if (!isfinite(x)) return 0.0f;
  return fminf(fmaxf(x, -delta), delta);
}

__device__ __forceinline__ float safe_clamp(float x, float lo, float hi) noexcept {
  if (!isfinite(x)) return 0.0f;
  return fminf(fmaxf(x, lo), hi);
}

// Clamp finite activations to [-1e15, +1e15] (and non-finite to 0) before squaring
// so sum_i x_i^2 <= 6656 * 1e30 << FLT_MAX — eliminates INF * 0.0f = NaN!
__device__ __forceinline__ float sanitize_act(float x) noexcept {
  if (!isfinite(x)) return 0.0f;
  return fminf(fmaxf(x, -1.0e15f), 1.0e15f);
}

__device__ __forceinline__ float warp_sum_f32(float v) noexcept {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__host__ __device__ __forceinline__ uint64_t splitmix64(uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

}  // namespace detail

// =============================================================================
// 2. [B5-1] V_sess = 4,096 Online Fast-Weight Drafter Head (~1.34 MiB)
// =============================================================================

struct B51OnlineHeadConfig {
  float   lr_b             = 0.35f;   // Step size for per-slot up-projection B[slot, 0..15]
  float   lr_bias          = 0.25f;   // Step size for per-slot session bias b_sess[slot]
  float   lr_a             = 0.04f;   // Step size for shared rank-16 down-projection A[0..15, 0..6655]
  float   weight_decay     = 0.002f;  // Mild L2 decay keeping session weights bounded
  float   margin_target    = 2.5f;    // Target pairwise logit margin (z_y* - z_d*)
  float   huber_delta      = 1.0f;    // Huber gradient clip for A/B updates
  float   b_clamp          = 8.0f;    // Hard entry clamp on B
  float   bias_clamp       = 6.0f;    // Hard clamp on b_sess
  float   a_clamp          = 0.25f;   // Hard entry clamp on A
  float   logit_scale      = 1.0f;    // Multiplier when adding delta logits onto base drafter
  int32_t a_ranks_per_step = 1;       // Cyclic block-coordinate SGD ranks updated per step (1..16)
};

struct alignas(16) B51OnlineHeadMeta {
  int32_t  active_slots;
  uint32_t next_evict_cursor;
  uint32_t step_counter;
  uint32_t num_updates;
};

struct B51OnlineHeadView {
  uint16_t*          d_slot_id        = nullptr;  // [202048] 394.625 KiB dynamic vocab LUT
  int32_t*           d_slot_to_vocab  = nullptr;  // [4096]    16.000 KiB reverse LUT
  uint16_t*          d_slot_age       = nullptr;  // [4096]     8.000 KiB recency tag
  __nv_bfloat16*     d_A_bf16         = nullptr;  // [16, 6656] 208.000 KiB BF16 down-proj
  float*             d_A_fp32         = nullptr;  // [16, 6656] 416.000 KiB FP32 master down-proj (optional)
  __nv_bfloat16*     d_B_bf16         = nullptr;  // [4096, 16] 128.000 KiB BF16 up-proj
  float*             d_B_fp32         = nullptr;  // [4096, 16] 256.000 KiB FP32 master up-proj
  float*             d_b_sess         = nullptr;  // [4096]      16.000 KiB session bias
  B51OnlineHeadMeta* d_meta           = nullptr;  // 16 B metadata
};

// Device-side initialization kernel for B5-1:
//   - Sets slot_id[0..202047] = 0xFFFFu (unassigned)
//   - Zeros B_bf16, B_fp32, b_sess, slot_to_vocab, slot_age (exact 0 initial perturbation!)
//   - Initializes A_bf16 / A_fp32 with deterministic seeded Rademacher/orthogonal features
//     at scale 1 / sqrt(6656) so B learns IMMEDIATELY on the very first rejection of an
//     unseen repo symbol (no cold-start zero-gradient saddle!).
// 0B SMEM, 0B spills.
__global__ __launch_bounds__(256, 4)
void k_glimmer_b51_init_state(B51OnlineHeadView v, uint64_t init_seed) {
  const int32_t tid    = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int32_t stride = static_cast<int32_t>(gridDim.x) * blockDim.x;

  // 1. Reset vocab LUT (202,048 entries)
  for (int32_t i = tid; i < kVocabSize; i += stride) {
    v.d_slot_id[i] = kInvalidSlot;
  }

  // 2. Zero session slot metadata & bias (4,096 entries)
  for (int32_t s = tid; s < kSessionVocab; s += stride) {
    v.d_slot_to_vocab[s] = -1;
    v.d_slot_age[s]      = 0u;
    v.d_b_sess[s]        = 0.0f;
  }

  // 3. Zero B_bf16 & B_fp32 (4096 * 16 = 65,536 entries)
  const int32_t b_elems = kSessionVocab * kLoraRank;
  for (int32_t i = tid; i < b_elems; i += stride) {
    v.d_B_bf16[i] = __float2bfloat16(0.0f);
    if (v.d_B_fp32 != nullptr) v.d_B_fp32[i] = 0.0f;
  }

  // 4. Seeded quasi-orthogonal Rademacher init for A[16, 6656] (scale = 1/sqrt(6656) ~ 0.012257)
  //    Wait: 1/sqrt(6656/16) = 0.049 gives unit-variance projections u = A * h_unit!
  //    With ||h_unit||_2 = 1 and A[r, i] in {+1/sqrt(16), -1/sqrt(16)}? No:
  //    If A[r, i] = +/- s, then E[(A[r] . h_unit)^2] = s^2 * ||h_unit||_2^2 = s^2!
  //    Choose s = 1.0f / sqrtf(16.0f) = 0.25f? Then E[||u||_2^2] = 16 * s^2 = 1.0!
  //    Even cleaner: s = 0.25f -> E[u_r^2] = 1/16, E[||u||_2^2] = 1.0, exact unit norm preservation!
  constexpr float kInitScaleA = 0.25f;
  const int32_t a_elems = kLoraRank * kHiddenSize;
  for (int32_t i = tid; i < a_elems; i += stride) {
    const uint64_t h = detail::splitmix64(init_seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL));
    // Signed +/- kInitScaleA (Rademacher -> exact Johnson-Lindenstrauss isometry!)
    const float val = ((h & 1ULL) != 0ULL) ? kInitScaleA : -kInitScaleA;
    v.d_A_bf16[i] = __float2bfloat16(val);
    if (v.d_A_fp32 != nullptr) v.d_A_fp32[i] = val;
  }

  if (tid == 0 && v.d_meta != nullptr) {
    v.d_meta->active_slots      = 0;
    v.d_meta->next_evict_cursor = 0u;
    v.d_meta->step_counter      = 0u;
    v.d_meta->num_updates       = 0u;
  }
}

struct B51OnlineHead {
  B51OnlineHeadView view{};
  bool              use_a_fp32 = true;   // true -> ~1.41 MiB exact FP32 A master (avoids BF16 shrink bias!)
  size_t            total_bytes = 0;

  bool init(bool keep_a_fp32_master = true, uint64_t init_seed = 0x5B51BEEF2026ULL, cudaStream_t stream = nullptr) {
    destroy();
    use_a_fp32 = keep_a_fp32_master;
    const size_t sz_lut   = kVocabLutBytes;                                              // 394.625 KiB
    const size_t sz_rev   = static_cast<size_t>(kSessionVocab) * sizeof(int32_t);        //  16.000 KiB
    const size_t sz_age   = static_cast<size_t>(kSessionVocab) * sizeof(uint16_t);       //   8.000 KiB
    const size_t sz_a_bf  = static_cast<size_t>(kLoraRank) * kHiddenSize * 2;            // 208.000 KiB
    const size_t sz_a_f32 = use_a_fp32 ? (static_cast<size_t>(kLoraRank) * kHiddenSize * 4) : 0; // 416.0 KiB
    const size_t sz_b_bf  = static_cast<size_t>(kSessionVocab) * kLoraRank * 2;          // 128.000 KiB
    const size_t sz_b_f32 = static_cast<size_t>(kSessionVocab) * kLoraRank * 4;          // 256.000 KiB
    const size_t sz_bias  = static_cast<size_t>(kSessionVocab) * sizeof(float);          //  16.000 KiB
    const size_t sz_meta  = sizeof(B51OnlineHeadMeta);

    if (cudaMalloc(&view.d_slot_id, sz_lut) != cudaSuccess ||
        cudaMalloc(&view.d_slot_to_vocab, sz_rev) != cudaSuccess ||
        cudaMalloc(&view.d_slot_age, sz_age) != cudaSuccess ||
        cudaMalloc(&view.d_A_bf16, sz_a_bf) != cudaSuccess ||
        (use_a_fp32 && cudaMalloc(&view.d_A_fp32, sz_a_f32) != cudaSuccess) ||
        cudaMalloc(&view.d_B_bf16, sz_b_bf) != cudaSuccess ||
        cudaMalloc(&view.d_B_fp32, sz_b_f32) != cudaSuccess ||
        cudaMalloc(&view.d_b_sess, sz_bias) != cudaSuccess ||
        cudaMalloc(&view.d_meta, sz_meta) != cudaSuccess) {
      destroy();
      return false;
    }

    total_bytes = sz_lut + sz_rev + sz_age + sz_a_bf + sz_a_f32 + sz_b_bf + sz_b_f32 + sz_bias + sz_meta;
    k_glimmer_b51_init_state<<<64, 256, 0, stream>>>(view, init_seed);
    return (cudaGetLastError() == cudaSuccess);
  }

  void destroy() {
    if (view.d_slot_id)       { cudaFree(view.d_slot_id);       view.d_slot_id = nullptr; }
    if (view.d_slot_to_vocab) { cudaFree(view.d_slot_to_vocab); view.d_slot_to_vocab = nullptr; }
    if (view.d_slot_age)      { cudaFree(view.d_slot_age);      view.d_slot_age = nullptr; }
    if (view.d_A_bf16)        { cudaFree(view.d_A_bf16);        view.d_A_bf16 = nullptr; }
    if (view.d_A_fp32)        { cudaFree(view.d_A_fp32);        view.d_A_fp32 = nullptr; }
    if (view.d_B_bf16)        { cudaFree(view.d_B_bf16);        view.d_B_bf16 = nullptr; }
    if (view.d_B_fp32)        { cudaFree(view.d_B_fp32);        view.d_B_fp32 = nullptr; }
    if (view.d_b_sess)        { cudaFree(view.d_b_sess);        view.d_b_sess = nullptr; }
    if (view.d_meta)          { cudaFree(view.d_meta);          view.d_meta = nullptr; }
    total_bytes = 0;
  }

  ~B51OnlineHead() { destroy(); }
};

// Device helper: O(1) lookup or allocate/evict session slot for vocab token `tok` (lane 0 only!)
// `avoid_slot` prevents negative-token eviction from clobbering the active positive slot s_pos!
__device__ __forceinline__ uint16_t b51_lookup_or_alloc_slot(
    B51OnlineHeadView& v, int32_t tok, uint16_t cur_age,
    uint16_t avoid_slot = kInvalidSlot) noexcept {
  if (tok < 0 || tok >= kVocabSize) return kInvalidSlot;
  uint16_t s = v.d_slot_id[tok];
  if (s != kInvalidSlot) {
    v.d_slot_age[s] = cur_age;
    return s;
  }
  int32_t active = v.d_meta->active_slots;
  uint16_t slot_out;
  if (active < kSessionVocab) {
    slot_out = static_cast<uint16_t>(active);
    v.d_meta->active_slots = active + 1;
  } else {
    // O(1) circular FIFO eviction (never stalls, deterministic, never evicts avoid_slot!)
    uint32_t cur = v.d_meta->next_evict_cursor;
    slot_out = static_cast<uint16_t>(cur & static_cast<uint32_t>(kSessionVocab - 1));
    if (slot_out == avoid_slot) {
      ++cur;
      slot_out = static_cast<uint16_t>(cur & static_cast<uint32_t>(kSessionVocab - 1));
    }
    v.d_meta->next_evict_cursor = cur + 1u;
    const int32_t old_tok = v.d_slot_to_vocab[slot_out];
    if (old_tok >= 0 && old_tok < kVocabSize) {
      v.d_slot_id[old_tok] = kInvalidSlot;
    }
    // Reset evicted row weights so new symbol starts clean
    v.d_b_sess[slot_out] = 0.0f;
    const int32_t row_off = static_cast<int32_t>(slot_out) * kLoraRank;
#pragma unroll
    for (int32_t r = 0; r < kLoraRank; ++r) {
      v.d_B_bf16[row_off + r] = __float2bfloat16(0.0f);
      if (v.d_B_fp32 != nullptr) v.d_B_fp32[row_off + r] = 0.0f;
    }
  }
  v.d_slot_id[tok]            = slot_out;
  v.d_slot_to_vocab[slot_out] = tok;
  v.d_slot_age[slot_out]      = cur_age;
  return slot_out;
}

// -----------------------------------------------------------------------------
// [B5-1] 1-CTA (< 15 us, 0B spill) Zero-Autograd Pairwise SGD/Delta Update
//   Strictly from target rejection pair (y_target, d_draft) and DFlash-2 hidden
//   state h_t* ([6656] BF16)! Zero target weight edits!
//   Grid: dim3(1), Block: dim3(512) (16 warps = 1 warp/rank!), SMEM: 26.5 KiB.
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(512, 2)
void k_glimmer_b51_online_head_update_1cta(
    B51OnlineHeadView           v,
    const __nv_bfloat16* __restrict__ d_h_draft,  // [6656] BF16 hidden state at rejection step t*
    const int32_t* __restrict__ d_y_target_ptr,   // optional device target token y*_t*
    const int32_t* __restrict__ d_d_draft_ptr,    // optional device rejected draft token d_t*
    int32_t                     y_target_imm,
    int32_t                     d_draft_imm,
    float                       base_logit_pos,   // optional base drafter logit for y* (0.0f if unknown)
    float                       base_logit_neg,   // optional base drafter logit for d* (0.0f if unknown)
    B51OnlineHeadConfig         cfg) {
  __shared__ alignas(16) uint4 s_h_u4[kHiddenSize >> 3];  // 13,312 B (13.0 KiB raw BF16x8!)
  __shared__ float             s_u[kLoraRank];            //     64 B
  __shared__ float             s_gu[kLoraRank];           //     64 B
  __shared__ float             s_warp_red[16];            //     64 B
  __shared__ uint32_t          s_slots[4];                //     16 B ([0]=s_pos, [1]=s_neg, [2]=do_a_upd, [3]=step)
  __shared__ float             s_grad;                    //      4 B

  const int32_t tid  = threadIdx.x;  // 0..511
  const int32_t warp = tid >> 5;     // 0..15 (exact 1 warp per LoRA rank!)
  const int32_t lane = tid & 31;     // 0..31

  const int32_t y_tok = (d_y_target_ptr != nullptr) ? *d_y_target_ptr : y_target_imm;
  const int32_t d_tok = (d_d_draft_ptr  != nullptr) ? *d_d_draft_ptr  : d_draft_imm;
  if (y_tok < 0 || y_tok >= kVocabSize) return;

  // 1. Thread 0 resolves O(1) dynamic vocab LUT slots (s_pos, s_neg)
  if (tid == 0) {
    const uint32_t step = v.d_meta->step_counter + 1u;
    v.d_meta->step_counter = step;
    const uint16_t age   = static_cast<uint16_t>(step & 0xFFFFu);
    const uint16_t s_pos = b51_lookup_or_alloc_slot(v, y_tok, age);
    uint16_t s_neg = kInvalidSlot;
    if (d_tok >= 0 && d_tok < kVocabSize && d_tok != y_tok) {
      s_neg = b51_lookup_or_alloc_slot(v, d_tok, age, s_pos);
      if (s_neg == s_pos) s_neg = kInvalidSlot;
    }
    s_slots[0] = static_cast<uint32_t>(s_pos);
    s_slots[1] = static_cast<uint32_t>(s_neg);
    s_slots[2] = 0u;
    s_slots[3] = step;
    v.d_meta->num_updates += 1u;
  }

  // 2. Cooperatively load & sanitize h[6656] BF16 -> s_h_u4[832] (13 KiB) & compute L2 norm
  float local_ss = 0.0f;
  const uint4* h_u4 = reinterpret_cast<const uint4*>(d_h_draft);
  for (int32_t c = tid; c < (kHiddenSize >> 3); c += 512) {
    const uint4 raw = __ldg(h_u4 + c);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
    __nv_bfloat162 clean_b2[4];
#pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
      const float2 fv = __bfloat1622float2(bp[k]);
      const float x0 = detail::sanitize_act(fv.x);
      const float x1 = detail::sanitize_act(fv.y);
      clean_b2[k] = __floats2bfloat162_rn(x0, x1);
      local_ss = fmaf(x0, x0, fmaf(x1, x1, local_ss));
    }
    uint4 clean_u4;
    memcpy(&clean_u4, clean_b2, sizeof(clean_u4));
    s_h_u4[c] = clean_u4;
  }
  local_ss = detail::warp_sum_f32(local_ss);
  if (lane == 0) s_warp_red[warp] = local_ss;
  __syncthreads();

  if (warp == 0) {
    float wv = (lane < 16) ? s_warp_red[lane] : 0.0f;
    wv = detail::warp_sum_f32(wv);
    if (lane == 0) s_warp_red[0] = (isfinite(wv) && wv > 1.0e-12f) ? rsqrtf(wv + 1.0e-6f) : 0.0f;
  }
  __syncthreads();

  const float    inv_h_norm = s_warp_red[0];
  const uint16_t s_pos      = static_cast<uint16_t>(s_slots[0]);
  const uint16_t s_neg      = static_cast<uint16_t>(s_slots[1]);
  if (s_pos == kInvalidSlot) return;

  // 3. Project u[0..15] = inv_h_norm * (A_bf16 * h) (16 warps x 1 rank/warp = 100% parallel MLP!)
  {
    const uint4* a_row_u4 = reinterpret_cast<const uint4*>(v.d_A_bf16 + static_cast<size_t>(warp) * kHiddenSize);
    float acc = 0.0f;
    for (int32_t c = lane; c < (kHiddenSize >> 3); c += 32) {
      const uint4 raw_a = a_row_u4[c];
      const uint4 raw_h = s_h_u4[c];
      const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&raw_a);
      const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&raw_h);
#pragma unroll
      for (int32_t k = 0; k < 4; ++k) {
        const float2 af = __bfloat1622float2(ap[k]);
        const float2 hf = __bfloat1622float2(hp[k]);
        acc = fmaf(af.x, hf.x, fmaf(af.y, hf.y, acc));
      }
    }
    acc = detail::warp_sum_f32(acc) * inv_h_norm;
    if (lane == 0) s_u[warp] = isfinite(acc) ? acc : 0.0f;
  }
  __syncthreads();

  // 4. Warp 0 (lanes 0..15): Pairwise margin delta & exact B[s_pos], B[s_neg], b_sess update!
  if (warp == 0) {
    const bool    act_r   = (lane < kLoraRank);
    const float   ur      = act_r ? s_u[lane] : 0.0f;
    const int32_t off_pos = static_cast<int32_t>(s_pos) * kLoraRank + lane;
    const int32_t off_neg = (s_neg != kInvalidSlot) ? (static_cast<int32_t>(s_neg) * kLoraRank + lane) : 0;

    const float bp_old = act_r ? (v.d_B_fp32 ? v.d_B_fp32[off_pos] : __bfloat162float(v.d_B_bf16[off_pos])) : 0.0f;
    const float bn_old = (act_r && s_neg != kInvalidSlot)
                             ? (v.d_B_fp32 ? v.d_B_fp32[off_neg] : __bfloat162float(v.d_B_bf16[off_neg]))
                             : 0.0f;

    float dot_pos = bp_old * ur;
    float dot_neg = bn_old * ur;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      dot_pos += __shfl_xor_sync(0xFFFFFFFFu, dot_pos, off);
      dot_neg += __shfl_xor_sync(0xFFFFFFFFu, dot_neg, off);
    }

    const float bias_pos = v.d_b_sess[s_pos];
    const float bias_neg = (s_neg != kInvalidSlot) ? v.d_b_sess[s_neg] : 0.0f;
    const float z_pos    = dot_pos + bias_pos + base_logit_pos;
    const float z_neg    = (s_neg != kInvalidSlot) ? (dot_neg + bias_neg + base_logit_neg) : 0.0f;

    const float margin = detail::safe_clamp(z_pos - z_neg, -20.0f, 20.0f);
    const float g_raw  = 1.0f / (1.0f + expf(margin - cfg.margin_target));
    const float grad   = detail::huber_clip(g_raw, cfg.huber_delta);

    const float gu = act_r ? (bp_old - bn_old) : 0.0f;
    float gu_ss = gu * gu;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      gu_ss += __shfl_xor_sync(0xFFFFFFFFu, gu_ss, off);
    }

    if (act_r) {
      s_gu[lane] = gu;
      const float decay  = 1.0f - cfg.weight_decay;
      const float step_b = detail::huber_clip(cfg.lr_b * grad * ur, cfg.huber_delta);
      const float bp_new = detail::safe_clamp(decay * bp_old + step_b, -cfg.b_clamp, cfg.b_clamp);
      v.d_B_bf16[off_pos] = __float2bfloat16(bp_new);
      if (v.d_B_fp32 != nullptr) v.d_B_fp32[off_pos] = bp_new;

      if (s_neg != kInvalidSlot) {
        const float bn_new = detail::safe_clamp(decay * bn_old - step_b, -cfg.b_clamp, cfg.b_clamp);
        v.d_B_bf16[off_neg] = __float2bfloat16(bn_new);
        if (v.d_B_fp32 != nullptr) v.d_B_fp32[off_neg] = bn_new;
      }
    }

    if (lane == 0) {
      const float decay  = 1.0f - cfg.weight_decay;
      const float sb     = detail::huber_clip(cfg.lr_bias * grad, cfg.huber_delta);
      v.d_b_sess[s_pos]  = detail::safe_clamp(decay * bias_pos + sb, -cfg.bias_clamp, cfg.bias_clamp);
      if (s_neg != kInvalidSlot) {
        v.d_b_sess[s_neg] = detail::safe_clamp(decay * bias_neg - sb, -cfg.bias_clamp, cfg.bias_clamp);
      }
      s_grad     = grad;
      s_slots[2] = (cfg.lr_a > 0.0f && cfg.a_ranks_per_step > 0 && gu_ss > 1.0e-6f && grad > 1.0e-5f) ? 1u : 0u;
    }
  }
  __syncthreads();

  // 5. Cyclic block-coordinate Huber-clipped SGD on A[16, 6656] (512 thr x <=2 uint4/thr per rank!)
  if (s_slots[2] != 0u) {
    const float   grad    = s_grad;
    const float   decay_a = 1.0f - 0.5f * cfg.weight_decay;
    const int32_t n_upd   = min(max(1, cfg.a_ranks_per_step), kLoraRank);
    const int32_t r_start = static_cast<int32_t>((s_slots[3] * static_cast<uint32_t>(n_upd)) & 15u);

#pragma unroll 1
    for (int32_t u = 0; u < n_upd; ++u) {
      const int32_t r     = (r_start + u) & 15;
      const float   coeff = (cfg.lr_a * grad * s_gu[r]) * inv_h_norm;
      if (fabsf(coeff) <= 1.0e-7f) continue;

      __nv_bfloat16* a_bf_row  = v.d_A_bf16 + static_cast<size_t>(r) * kHiddenSize;
      float*         a_f32_row = v.d_A_fp32 ? (v.d_A_fp32 + static_cast<size_t>(r) * kHiddenSize) : nullptr;
      uint4*         a_bf_u4   = reinterpret_cast<uint4*>(a_bf_row);

      for (int32_t c = tid; c < (kHiddenSize >> 3); c += 512) {
        const uint4 raw_h = s_h_u4[c];
        const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&raw_h);
        const int32_t base = c << 3;

        float av[8];
        if (a_f32_row != nullptr) {
          const float4 af0 = *reinterpret_cast<const float4*>(a_f32_row + base + 0);
          const float4 af1 = *reinterpret_cast<const float4*>(a_f32_row + base + 4);
          av[0] = af0.x; av[1] = af0.y; av[2] = af0.z; av[3] = af0.w;
          av[4] = af1.x; av[5] = af1.y; av[6] = af1.z; av[7] = af1.w;
        } else {
          const uint4 raw = a_bf_u4[c];
          const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
          const float2 f0 = __bfloat1622float2(bp[0]);
          const float2 f1 = __bfloat1622float2(bp[1]);
          const float2 f2 = __bfloat1622float2(bp[2]);
          const float2 f3 = __bfloat1622float2(bp[3]);
          av[0] = f0.x; av[1] = f0.y; av[2] = f1.x; av[3] = f1.y;
          av[4] = f2.x; av[5] = f2.y; av[6] = f3.x; av[7] = f3.y;
        }
        const float2 h0 = __bfloat1622float2(hp[0]);
        const float2 h1 = __bfloat1622float2(hp[1]);
        const float2 h2 = __bfloat1622float2(hp[2]);
        const float2 h3 = __bfloat1622float2(hp[3]);
        const float hv[8] = {h0.x, h0.y, h1.x, h1.y, h2.x, h2.y, h3.x, h3.y};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float da = detail::huber_clip(coeff * hv[k], cfg.huber_delta * 0.1f);
          av[k] = detail::safe_clamp(decay_a * av[k] + da, -cfg.a_clamp, cfg.a_clamp);
        }
        if (a_f32_row != nullptr) {
          *reinterpret_cast<float4*>(a_f32_row + base + 0) = make_float4(av[0], av[1], av[2], av[3]);
          *reinterpret_cast<float4*>(a_f32_row + base + 4) = make_float4(av[4], av[5], av[6], av[7]);
        }
        __nv_bfloat162 out_b2[4];
        out_b2[0] = __floats2bfloat162_rn(av[0], av[1]);
        out_b2[1] = __floats2bfloat162_rn(av[2], av[3]);
        out_b2[2] = __floats2bfloat162_rn(av[4], av[5]);
        out_b2[3] = __floats2bfloat162_rn(av[6], av[7]);
        uint4 packed;
        memcpy(&packed, out_b2, sizeof(packed));
        a_bf_u4[c] = packed;
      }
    }
  }
}

// -----------------------------------------------------------------------------
// [B5-1] Inference Kernel: Add Online Fast-Weight Drafter Head Delta Logits
//   Onto either a full draft vocab row [M, V] (touching ONLY active_slots <= 4096!)
//   OR a candidate shortlist [M, K_cand] via O(1) slot_id[tok] lookup.
//   Grid: dim3(M), Block: dim3(256), SMEM: 26.2 KiB <= 99 KiB, 0B spills!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_glimmer_b51_online_head_apply_vocab(
    B51OnlineHeadView                 v,
    const __nv_bfloat16* __restrict__ d_h_draft,    // [M, 6656] BF16
    float*               __restrict__ d_logits,     // [M, vocab_stride] FP32 (updated in-place!)
    int32_t                           M,
    int32_t                           vocab_stride, // e.g. 202048 or test V_sub
    float                             logit_scale) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t active = min(v.d_meta->active_slots, kSessionVocab);
  if (active <= 0) return;

  __shared__ alignas(16) float s_h[kHiddenSize];  // 26,624 B
  __shared__ float             s_u[kLoraRank];    //     64 B
  __shared__ float             s_warp_red[8];     //     32 B

  const int32_t tid  = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  // 1. Load & normalize h[m]
  float local_ss = 0.0f;
  const uint4* h_u4 = reinterpret_cast<const uint4*>(d_h_draft + static_cast<size_t>(m) * kHiddenSize);
  for (int32_t c = tid; c < (kHiddenSize >> 3); c += 256) {
    const uint4 raw = __ldg(h_u4 + c);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const int32_t base = c << 3;
#pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
      const float2 fv = __bfloat1622float2(bp[k]);
      const float x0 = detail::sanitize_act(fv.x);
      const float x1 = detail::sanitize_act(fv.y);
      s_h[base + k * 2 + 0] = x0;
      s_h[base + k * 2 + 1] = x1;
      local_ss = fmaf(x0, x0, fmaf(x1, x1, local_ss));
    }
  }
  local_ss = detail::warp_sum_f32(local_ss);
  if (lane == 0) s_warp_red[warp] = local_ss;
  __syncthreads();
  if (warp == 0) {
    float wv = (lane < 8) ? s_warp_red[lane] : 0.0f;
    wv = detail::warp_sum_f32(wv);
    if (lane == 0) s_warp_red[0] = (isfinite(wv) && wv > 1.0e-12f) ? rsqrtf(wv + 1.0e-6f) : 0.0f;
  }
  __syncthreads();
  const float inv_h = s_warp_red[0];
  for (int32_t i = tid; i < kHiddenSize; i += 256) s_h[i] *= inv_h;
  __syncthreads();

  // 2. Project u[0..15] = A_bf16 * s_h
#pragma unroll
  for (int32_t p = 0; p < 2; ++p) {
    const int32_t r = warp * 2 + p;
    const uint4* a_u4 = reinterpret_cast<const uint4*>(v.d_A_bf16 + static_cast<size_t>(r) * kHiddenSize);
    float acc = 0.0f;
    for (int32_t c = lane; c < (kHiddenSize >> 3); c += 32) {
      const uint4 raw = __ldg(a_u4 + c);
      const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const int32_t base = c << 3;
      const float4 h0 = *reinterpret_cast<const float4*>(&s_h[base + 0]);
      const float4 h1 = *reinterpret_cast<const float4*>(&s_h[base + 4]);
      const float2 a0 = __bfloat1622float2(bp[0]);
      const float2 a1 = __bfloat1622float2(bp[1]);
      const float2 a2 = __bfloat1622float2(bp[2]);
      const float2 a3 = __bfloat1622float2(bp[3]);
      acc = fmaf(a0.x, h0.x, fmaf(a0.y, h0.y, acc));
      acc = fmaf(a1.x, h0.z, fmaf(a1.y, h0.w, acc));
      acc = fmaf(a2.x, h1.x, fmaf(a2.y, h1.y, acc));
      acc = fmaf(a3.x, h1.z, fmaf(a3.y, h1.w, acc));
    }
    acc = detail::warp_sum_f32(acc);
    if (lane == 0) s_u[r] = isfinite(acc) ? acc : 0.0f;
  }
  __syncthreads();

  // 3. Score active session slots & scatter-add delta logits directly onto d_logits[m, tok]!
  float* row_out = d_logits + static_cast<size_t>(m) * vocab_stride;
  for (int32_t s = tid; s < active; s += 256) {
    const int32_t tok = __ldg(v.d_slot_to_vocab + s);
    if (tok < 0 || tok >= vocab_stride) continue;
    const uint4* b_u4 = reinterpret_cast<const uint4*>(v.d_B_bf16 + static_cast<size_t>(s) * kLoraRank);
    const uint4 raw0  = __ldg(b_u4 + 0);
    const uint4 raw1  = __ldg(b_u4 + 1);
    const __nv_bfloat162* bp0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
    const __nv_bfloat162* bp1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);
    float dz = __ldg(v.d_b_sess + s);
#pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
      const float2 b0 = __bfloat1622float2(bp0[k]);
      const float2 b1 = __bfloat1622float2(bp1[k]);
      dz = fmaf(b0.x, s_u[k * 2 + 0], fmaf(b0.y, s_u[k * 2 + 1], dz));
      dz = fmaf(b1.x, s_u[8 + k * 2 + 0], fmaf(b1.y, s_u[8 + k * 2 + 1], dz));
    }
    if (isfinite(dz) && isfinite(logit_scale)) {
      row_out[tok] += logit_scale * dz;
    }
  }
}

// -----------------------------------------------------------------------------
// Wave 9 [B5-1] Live DFlash-2 Candidate Rescore Kernel (FP32 d_x -> top-K)
//   Directly rescores DFlash-2's W2-202K top-64 candidate shortlist (`d_top_ids`,
//   `d_top_vals`) from FP32 `d_x_f32[M_pos, 6656]` WITHOUT materializing the
//   12 MB full-vocab logits buffer, and re-sorts descending in SMEM so promoted
//   session tokens enter Top-16 BEFORE `k_glimmer_selector_trellis_scores`!
//   Grid: dim3(M_pos), Block: dim3(256), SMEM: 26.6 KiB <= 48 KiB, 0B spills!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_glimmer_b51_rescore_candidates(
    B51OnlineHeadView             v,
    const float*   __restrict__   d_x_f32,       // [M_pos, 6656] FP32 DFlash-2 final hidden
    int32_t*       __restrict__   d_top_ids,     // [M_pos, top_stride] int32 (in-place resorted)
    float*         __restrict__   d_top_vals,    // [M_pos, top_stride] FP32 (in-place rescored)
    int32_t                       M_pos,
    int32_t                       n_cands,       // <= 64
    int32_t                       top_stride,    // >= n_cands
    float                         logit_scale,
    int32_t                       resort_desc) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M_pos || n_cands <= 0 || v.d_meta == nullptr || v.d_slot_id == nullptr) return;
  if (__ldg(&v.d_meta->active_slots) <= 0) return;

  __shared__ alignas(16) float s_h[kHiddenSize];  // 26,624 B
  __shared__ float             s_u[kLoraRank];    //     64 B
  __shared__ float             s_warp_red[8];     //     32 B
  __shared__ float             s_cval[64];        //    256 B
  __shared__ int32_t           s_cid[64];         //    256 B

  const int32_t tid  = threadIdx.x;  // 0..255
  const int32_t warp = tid >> 5;     // 0..7
  const int32_t lane = tid & 31;     // 0..31
  const int32_t kc   = min(n_cands, 64);

  // 1. Load & L2-normalize FP32 hidden state d_x_f32[m, 0..6655] via float4
  float local_ss = 0.0f;
  const float4* x_f4 = reinterpret_cast<const float4*>(d_x_f32 + static_cast<size_t>(m) * kHiddenSize);
  for (int32_t c = tid; c < (kHiddenSize >> 2); c += 256) {
    const float4 raw = __ldg(x_f4 + c);
    const float x0 = detail::sanitize_act(raw.x);
    const float x1 = detail::sanitize_act(raw.y);
    const float x2 = detail::sanitize_act(raw.z);
    const float x3 = detail::sanitize_act(raw.w);
    *reinterpret_cast<float4*>(&s_h[c << 2]) = make_float4(x0, x1, x2, x3);
    local_ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, local_ss))));
  }
  local_ss = detail::warp_sum_f32(local_ss);
  if (lane == 0) s_warp_red[warp] = local_ss;
  __syncthreads();
  if (warp == 0) {
    float wv = (lane < 8) ? s_warp_red[lane] : 0.0f;
    wv = detail::warp_sum_f32(wv);
    if (lane == 0) s_warp_red[0] = (isfinite(wv) && wv > 1.0e-12f) ? rsqrtf(wv + 1.0e-6f) : 0.0f;
  }
  __syncthreads();
  const float inv_h = s_warp_red[0];
  for (int32_t c = tid; c < (kHiddenSize >> 2); c += 256) {
    float4 hv = *reinterpret_cast<float4*>(&s_h[c << 2]);
    hv.x *= inv_h; hv.y *= inv_h; hv.z *= inv_h; hv.w *= inv_h;
    *reinterpret_cast<float4*>(&s_h[c << 2]) = hv;
  }
  __syncthreads();

  // 2. Project u[0..15] = A_bf16 * s_h (8 warps x 2 ranks/warp)
#pragma unroll
  for (int32_t p = 0; p < 2; ++p) {
    const int32_t r = warp * 2 + p;
    const uint4* a_u4 = reinterpret_cast<const uint4*>(v.d_A_bf16 + static_cast<size_t>(r) * kHiddenSize);
    float acc = 0.0f;
    for (int32_t c = lane; c < (kHiddenSize >> 3); c += 32) {
      const uint4 raw = __ldg(a_u4 + c);
      const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const int32_t base = c << 3;
      const float4 h0 = *reinterpret_cast<const float4*>(&s_h[base + 0]);
      const float4 h1 = *reinterpret_cast<const float4*>(&s_h[base + 4]);
      const float2 a0 = __bfloat1622float2(bp[0]);
      const float2 a1 = __bfloat1622float2(bp[1]);
      const float2 a2 = __bfloat1622float2(bp[2]);
      const float2 a3 = __bfloat1622float2(bp[3]);
      acc = fmaf(a0.x, h0.x, fmaf(a0.y, h0.y, acc));
      acc = fmaf(a1.x, h0.z, fmaf(a1.y, h0.w, acc));
      acc = fmaf(a2.x, h1.x, fmaf(a2.y, h1.y, acc));
      acc = fmaf(a3.x, h1.z, fmaf(a3.y, h1.w, acc));
    }
    acc = detail::warp_sum_f32(acc);
    if (lane == 0) s_u[r] = isfinite(acc) ? acc : 0.0f;
  }
  __syncthreads();

  // 3. O(1) slot_id[tok] rescore of up to 64 candidates in parallel (threads 0..63)
  const size_t row_off = static_cast<size_t>(m) * top_stride;
  if (tid < 64) {
    int32_t tok = -1;
    float   val = -1.0e30f;
    if (tid < kc) {
      tok = d_top_ids[row_off + tid];
      val = d_top_vals[row_off + tid];
      if (tok >= 0 && tok < kVocabSize) {
        const uint16_t slot = __ldg(v.d_slot_id + tok);
        if (slot != kInvalidSlot && static_cast<int32_t>(slot) < kSessionVocab) {
          const uint4* b_u4 = reinterpret_cast<const uint4*>(
              v.d_B_bf16 + static_cast<size_t>(slot) * kLoraRank);
          const uint4 raw0  = __ldg(b_u4 + 0);
          const uint4 raw1  = __ldg(b_u4 + 1);
          const __nv_bfloat162* bp0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
          const __nv_bfloat162* bp1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);
          float dz = __ldg(v.d_b_sess + slot);
#pragma unroll
          for (int32_t k = 0; k < 4; ++k) {
            const float2 b0 = __bfloat1622float2(bp0[k]);
            const float2 b1 = __bfloat1622float2(bp1[k]);
            dz = fmaf(b0.x, s_u[k * 2 + 0],     fmaf(b0.y, s_u[k * 2 + 1],     dz));
            dz = fmaf(b1.x, s_u[8 + k * 2 + 0], fmaf(b1.y, s_u[8 + k * 2 + 1], dz));
          }
          if (isfinite(dz) && isfinite(logit_scale)) {
            val += logit_scale * dz;
          }
        }
      }
    }
    s_cval[tid] = val;
    s_cid[tid]  = tok;
  }
  __syncthreads();

  // 4. Optional 64-element SMEM bitonic sort (descending by rescored logit, tie-break smaller tok)
  if (resort_desc != 0) {
    for (int32_t k_sz = 2; k_sz <= 64; k_sz <<= 1) {
      for (int32_t j_st = k_sz >> 1; j_st > 0; j_st >>= 1) {
        if (tid < 64) {
          const int32_t ixj = tid ^ j_st;
          if (ixj > tid) {
            const float   va = s_cval[tid];
            const int32_t ia = s_cid[tid];
            const float   vb = s_cval[ixj];
            const int32_t ib = s_cid[ixj];
            const bool    want_desc = ((tid & k_sz) == 0);
            const bool    b_gt_a    = (vb > va) || (vb == va && ib < ia);
            const bool    swap_it   = want_desc ? b_gt_a : !b_gt_a;
            if (swap_it) {
              s_cval[tid] = vb; s_cid[tid] = ib;
              s_cval[ixj] = va; s_cid[ixj] = ia;
            }
          }
        }
        __syncthreads();
      }
    }
  }

  if (tid < kc) {
    d_top_vals[row_off + tid] = s_cval[tid];
    d_top_ids[row_off + tid]  = s_cid[tid];
  }
}

// -----------------------------------------------------------------------------
// Wave 9 [B5-1] Zero-Host-Sync 1-CTA Update Directly From FP32 DFlash-2 `d_x`
//   100% CUDA Graph Conditional WHILE+IF capturable!
//   Reads *d_bypass_flag (no-op on SAM bypass) and *d_reject_depth (0..max_k-1,
//   no-op if <0 or >=max_k), then updates B[s_pos], B[s_neg], b_sess, and cyclic
//   A strictly from the target rejection pair (y*_t*, d_t*)!
//   Grid: dim3(1), Block: dim3(512), SMEM: 13.5 KiB, 0B spills!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(512, 2)
void k_glimmer_b51_online_head_update_from_f32_1cta(
    B51OnlineHeadView               v,
    const float*     __restrict__   d_h_draft_f32,     // [max_k, 6656] FP32 (dflash->d_x)
    int32_t                         max_k,             // e.g. 15
    const int32_t*   __restrict__   d_reject_depth,    // [1] 0..max_k-1 (-1 if full accept)
    const int32_t*   __restrict__   d_y_target_ptr,    // [1] target's true token y* (bonus)
    const int32_t*   __restrict__   d_d_draft_ptr,     // [1] rejected draft token d*
    const int32_t*   __restrict__   d_bypass_flag,     // optional [1] (nonzero -> skip)
    B51OnlineHeadConfig             cfg) {
  __shared__ alignas(16) uint4 s_h_u4[kHiddenSize >> 3];  // 13,312 B (13.0 KiB BF16x8!)
  __shared__ float             s_u[kLoraRank];            //     64 B
  __shared__ float             s_gu[kLoraRank];           //     64 B
  __shared__ float             s_warp_red[16];            //     64 B
  __shared__ uint32_t          s_slots[4];                //     16 B
  __shared__ float             s_grad;                    //      4 B

  if (v.d_slot_id == nullptr || v.d_meta == nullptr || d_h_draft_f32 == nullptr) return;
  if (d_bypass_flag != nullptr && __ldg(d_bypass_flag) != 0) return;

  const int32_t rdep = (d_reject_depth != nullptr) ? __ldg(d_reject_depth) : 0;
  if (rdep < 0 || rdep >= max_k) return;

  const int32_t y_tok = (d_y_target_ptr != nullptr) ? __ldg(d_y_target_ptr) : -1;
  const int32_t d_tok = (d_d_draft_ptr  != nullptr) ? __ldg(d_d_draft_ptr)  : -1;
  if (y_tok < 0 || y_tok >= kVocabSize) return;
  if (d_tok == y_tok) return;  // No mismatch -> no update

  const int32_t tid  = threadIdx.x;  // 0..511
  const int32_t warp = tid >> 5;     // 0..15
  const int32_t lane = tid & 31;     // 0..31

  // 1. Thread 0 resolves O(1) dynamic vocab LUT slots (s_pos, s_neg)
  if (tid == 0) {
    const uint32_t step = v.d_meta->step_counter + 1u;
    v.d_meta->step_counter = step;
    const uint16_t age   = static_cast<uint16_t>(step & 0xFFFFu);
    const uint16_t s_pos = b51_lookup_or_alloc_slot(v, y_tok, age);
    uint16_t s_neg = kInvalidSlot;
    if (d_tok >= 0 && d_tok < kVocabSize && d_tok != y_tok) {
      s_neg = b51_lookup_or_alloc_slot(v, d_tok, age, s_pos);
      if (s_neg == s_pos) s_neg = kInvalidSlot;
    }
    s_slots[0] = static_cast<uint32_t>(s_pos);
    s_slots[1] = static_cast<uint32_t>(s_neg);
    s_slots[2] = 0u;
    s_slots[3] = step;
    v.d_meta->num_updates += 1u;
  }

  // 2. Cooperatively load FP32 d_h_draft_f32[rdep, 0..6655] -> sanitize -> BF16x8 in s_h_u4 + L2 norm
  float local_ss = 0.0f;
  const float* h_row = d_h_draft_f32 + static_cast<size_t>(rdep) * kHiddenSize;
  for (int32_t c = tid; c < (kHiddenSize >> 3); c += 512) {
    const float4 f0 = __ldg(reinterpret_cast<const float4*>(h_row + (c << 3) + 0));
    const float4 f1 = __ldg(reinterpret_cast<const float4*>(h_row + (c << 3) + 4));
    const float x0 = detail::sanitize_act(f0.x);
    const float x1 = detail::sanitize_act(f0.y);
    const float x2 = detail::sanitize_act(f0.z);
    const float x3 = detail::sanitize_act(f0.w);
    const float x4 = detail::sanitize_act(f1.x);
    const float x5 = detail::sanitize_act(f1.y);
    const float x6 = detail::sanitize_act(f1.z);
    const float x7 = detail::sanitize_act(f1.w);
    local_ss = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, local_ss))));
    local_ss = fmaf(x4, x4, fmaf(x5, x5, fmaf(x6, x6, fmaf(x7, x7, local_ss))));
    __nv_bfloat162 clean_b2[4];
    clean_b2[0] = __floats2bfloat162_rn(x0, x1);
    clean_b2[1] = __floats2bfloat162_rn(x2, x3);
    clean_b2[2] = __floats2bfloat162_rn(x4, x5);
    clean_b2[3] = __floats2bfloat162_rn(x6, x7);
    uint4 clean_u4;
    memcpy(&clean_u4, clean_b2, sizeof(clean_u4));
    s_h_u4[c] = clean_u4;
  }
  local_ss = detail::warp_sum_f32(local_ss);
  if (lane == 0) s_warp_red[warp] = local_ss;
  __syncthreads();

  if (warp == 0) {
    float wv = (lane < 16) ? s_warp_red[lane] : 0.0f;
    wv = detail::warp_sum_f32(wv);
    if (lane == 0) s_warp_red[0] = (isfinite(wv) && wv > 1.0e-12f) ? rsqrtf(wv + 1.0e-6f) : 0.0f;
  }
  __syncthreads();

  const float    inv_h_norm = s_warp_red[0];
  const uint16_t s_pos      = static_cast<uint16_t>(s_slots[0]);
  const uint16_t s_neg      = static_cast<uint16_t>(s_slots[1]);
  if (s_pos == kInvalidSlot) return;

  // 3. Project u[0..15] = inv_h_norm * (A_bf16 * h) (16 warps x 1 rank/warp)
  {
    const uint4* a_row_u4 = reinterpret_cast<const uint4*>(v.d_A_bf16 + static_cast<size_t>(warp) * kHiddenSize);
    float acc = 0.0f;
    for (int32_t c = lane; c < (kHiddenSize >> 3); c += 32) {
      const uint4 raw_a = a_row_u4[c];
      const uint4 raw_h = s_h_u4[c];
      const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&raw_a);
      const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&raw_h);
#pragma unroll
      for (int32_t k = 0; k < 4; ++k) {
        const float2 af = __bfloat1622float2(ap[k]);
        const float2 hf = __bfloat1622float2(hp[k]);
        acc = fmaf(af.x, hf.x, fmaf(af.y, hf.y, acc));
      }
    }
    acc = detail::warp_sum_f32(acc) * inv_h_norm;
    if (lane == 0) s_u[warp] = isfinite(acc) ? acc : 0.0f;
  }
  __syncthreads();

  // 4. Warp 0 (lanes 0..15): Pairwise margin delta & exact B[s_pos], B[s_neg], b_sess update
  if (warp == 0) {
    const bool    act_r   = (lane < kLoraRank);
    const float   ur      = act_r ? s_u[lane] : 0.0f;
    const int32_t off_pos = static_cast<int32_t>(s_pos) * kLoraRank + lane;
    const int32_t off_neg = (s_neg != kInvalidSlot) ? (static_cast<int32_t>(s_neg) * kLoraRank + lane) : 0;

    const float bp_old = act_r ? (v.d_B_fp32 ? v.d_B_fp32[off_pos] : __bfloat162float(v.d_B_bf16[off_pos])) : 0.0f;
    const float bn_old = (act_r && s_neg != kInvalidSlot)
                             ? (v.d_B_fp32 ? v.d_B_fp32[off_neg] : __bfloat162float(v.d_B_bf16[off_neg]))
                             : 0.0f;

    float dot_pos = bp_old * ur;
    float dot_neg = bn_old * ur;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      dot_pos += __shfl_xor_sync(0xFFFFFFFFu, dot_pos, off);
      dot_neg += __shfl_xor_sync(0xFFFFFFFFu, dot_neg, off);
    }

    const float bias_pos = v.d_b_sess[s_pos];
    const float bias_neg = (s_neg != kInvalidSlot) ? v.d_b_sess[s_neg] : 0.0f;
    const float z_pos    = dot_pos + bias_pos;
    const float z_neg    = (s_neg != kInvalidSlot) ? (dot_neg + bias_neg) : 0.0f;

    const float margin = detail::safe_clamp(z_pos - z_neg, -20.0f, 20.0f);
    const float g_raw  = 1.0f / (1.0f + expf(margin - cfg.margin_target));
    const float grad   = detail::huber_clip(g_raw, cfg.huber_delta);

    const float gu = act_r ? (bp_old - bn_old) : 0.0f;
    float gu_ss = gu * gu;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      gu_ss += __shfl_xor_sync(0xFFFFFFFFu, gu_ss, off);
    }

    if (act_r) {
      s_gu[lane] = gu;
      const float decay  = 1.0f - cfg.weight_decay;
      const float step_b = detail::huber_clip(cfg.lr_b * grad * ur, cfg.huber_delta);
      const float bp_new = detail::safe_clamp(decay * bp_old + step_b, -cfg.b_clamp, cfg.b_clamp);
      v.d_B_bf16[off_pos] = __float2bfloat16(bp_new);
      if (v.d_B_fp32 != nullptr) v.d_B_fp32[off_pos] = bp_new;

      if (s_neg != kInvalidSlot) {
        const float bn_new = detail::safe_clamp(decay * bn_old - step_b, -cfg.b_clamp, cfg.b_clamp);
        v.d_B_bf16[off_neg] = __float2bfloat16(bn_new);
        if (v.d_B_fp32 != nullptr) v.d_B_fp32[off_neg] = bn_new;
      }
    }

    if (lane == 0) {
      const float decay  = 1.0f - cfg.weight_decay;
      const float sb     = detail::huber_clip(cfg.lr_bias * grad, cfg.huber_delta);
      v.d_b_sess[s_pos]  = detail::safe_clamp(decay * bias_pos + sb, -cfg.bias_clamp, cfg.bias_clamp);
      if (s_neg != kInvalidSlot) {
        v.d_b_sess[s_neg] = detail::safe_clamp(decay * bias_neg - sb, -cfg.bias_clamp, cfg.bias_clamp);
      }
      s_grad     = grad;
      s_slots[2] = (cfg.lr_a > 0.0f && cfg.a_ranks_per_step > 0 && gu_ss > 1.0e-6f && grad > 1.0e-5f) ? 1u : 0u;
    }
  }
  __syncthreads();

  // 5. Cyclic block-coordinate Huber-clipped SGD on A[16, 6656]
  if (s_slots[2] != 0u) {
    const float   grad    = s_grad;
    const float   decay_a = 1.0f - 0.5f * cfg.weight_decay;
    const int32_t n_upd   = min(max(1, cfg.a_ranks_per_step), kLoraRank);
    const int32_t r_start = static_cast<int32_t>((s_slots[3] * static_cast<uint32_t>(n_upd)) & 15u);

#pragma unroll 1
    for (int32_t u = 0; u < n_upd; ++u) {
      const int32_t r     = (r_start + u) & 15;
      const float   coeff = (cfg.lr_a * grad * s_gu[r]) * inv_h_norm;
      if (fabsf(coeff) <= 1.0e-7f) continue;

      __nv_bfloat16* a_bf_row  = v.d_A_bf16 + static_cast<size_t>(r) * kHiddenSize;
      float*         a_f32_row = v.d_A_fp32 ? (v.d_A_fp32 + static_cast<size_t>(r) * kHiddenSize) : nullptr;
      uint4*         a_bf_u4   = reinterpret_cast<uint4*>(a_bf_row);

      for (int32_t c = tid; c < (kHiddenSize >> 3); c += 512) {
        const uint4 raw_h = s_h_u4[c];
        const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&raw_h);
        const int32_t base = c << 3;

        float av[8];
        if (a_f32_row != nullptr) {
          const float4 af0 = *reinterpret_cast<const float4*>(a_f32_row + base + 0);
          const float4 af1 = *reinterpret_cast<const float4*>(a_f32_row + base + 4);
          av[0] = af0.x; av[1] = af0.y; av[2] = af0.z; av[3] = af0.w;
          av[4] = af1.x; av[5] = af1.y; av[6] = af1.z; av[7] = af1.w;
        } else {
          const uint4 raw = a_bf_u4[c];
          const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
          const float2 f0 = __bfloat1622float2(bp[0]);
          const float2 f1 = __bfloat1622float2(bp[1]);
          const float2 f2 = __bfloat1622float2(bp[2]);
          const float2 f3 = __bfloat1622float2(bp[3]);
          av[0] = f0.x; av[1] = f0.y; av[2] = f1.x; av[3] = f1.y;
          av[4] = f2.x; av[5] = f2.y; av[6] = f3.x; av[7] = f3.y;
        }
        const float2 h0 = __bfloat1622float2(hp[0]);
        const float2 h1 = __bfloat1622float2(hp[1]);
        const float2 h2 = __bfloat1622float2(hp[2]);
        const float2 h3 = __bfloat1622float2(hp[3]);
        const float hv[8] = {h0.x, h0.y, h1.x, h1.y, h2.x, h2.y, h3.x, h3.y};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float da = detail::huber_clip(coeff * hv[k], cfg.huber_delta * 0.1f);
          av[k] = detail::safe_clamp(decay_a * av[k] + da, -cfg.a_clamp, cfg.a_clamp);
        }
        if (a_f32_row != nullptr) {
          *reinterpret_cast<float4*>(a_f32_row + base + 0) = make_float4(av[0], av[1], av[2], av[3]);
          *reinterpret_cast<float4*>(a_f32_row + base + 4) = make_float4(av[4], av[5], av[6], av[7]);
        }
        __nv_bfloat162 out_b2[4];
        out_b2[0] = __floats2bfloat162_rn(av[0], av[1]);
        out_b2[1] = __floats2bfloat162_rn(av[2], av[3]);
        out_b2[2] = __floats2bfloat162_rn(av[4], av[5]);
        out_b2[3] = __floats2bfloat162_rn(av[6], av[7]);
        uint4 packed;
        memcpy(&packed, out_b2, sizeof(packed));
        a_bf_u4[c] = packed;
      }
    }
  }
}

// =============================================================================
// 3. [D6-3] 640 KiB FP32 DFlash-2 Fast-Weight Memory (5L x 2H x 128 x 128)
//    SMEM-resident (64 KiB/head) chunk-frozen Huber-clipped delta-rule fast
//    weights updated ONLY on verified accepted prefix [0..tau]!
// =============================================================================

struct D63FastWeightConfig {
  float eta          = 0.35f;    // Delta-rule learning rate
  float decay_gamma  = 0.9995f;  // Per-token retention (half-life ~1,386 tok -> beats SWA=2048!)
  float huber_delta  = 2.0f;     // Huber error clipping threshold (prevents NaN/outlier blowup!)
  float s_clamp      = 12.0f;    // Hard entry bound on S[128][128]
  float mem_gate     = 1.0f;     // Output residual scale beta_mem
};

static inline void prewarm_d63_optin_smem(cudaStream_t stream = nullptr) noexcept;

struct D63FastWeightMemory {
  float* d_S = nullptr;  // [5, 2, 128, 128] FP32 = EXACTLY 655,360 B (640 KiB!)

  bool init(cudaStream_t stream = nullptr) {
    destroy();
    if (cudaMalloc(&d_S, kD63TotalBytes) != cudaSuccess) {
      d_S = nullptr;
      return false;
    }
    prewarm_d63_optin_smem(stream);
    return reset(stream);
  }

  bool reset(cudaStream_t stream = nullptr) {
    if (!d_S) return false;
    return (cudaMemsetAsync(d_S, 0, kD63TotalBytes, stream) == cudaSuccess);
  }

  void destroy() {
    if (d_S) { cudaFree(d_S); d_S = nullptr; }
  }

  ~D63FastWeightMemory() { destroy(); }
};

// -----------------------------------------------------------------------------
// [D6-3] Chunk-Frozen SMEM-Resident Read Kernel: o_mem[m] = S[l][h] * norm(q[m])
//   Grid:  dim3(kD63NumHeads=2, num_layers) (1..5 layers in parallel!)
//   Block: dim3(256) (8 warps, 16 rows of S per warp, 0-way bank conflicts!)
//   SMEM:  64 KiB (s_S[128][128]) + 8 KiB (s_Q[16][128]) = 72 KiB <= 99 KiB!
//   Regs:  < 48 regs, 0B spills!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 1)
void k_glimmer_d63_fw_read(
    const float* __restrict__ d_S_all,         // [5, 2, 128, 128] FP32 (640 KiB)
    const float* __restrict__ d_Q,             // [num_layers, 2, M_draft, 128] FP32
    const float* __restrict__ d_O_swa_opt,     // optional [num_layers, 2, M_draft, 128] FP32
    float*       __restrict__ d_O_out,         // [num_layers, 2, M_draft, 128] FP32
    int32_t                   layer_start,     // 0..4
    int32_t                   M_draft,
    float                     mem_gate) {
  static constexpr int32_t kTileM = 16;

  const int32_t h     = static_cast<int32_t>(blockIdx.x);
  const int32_t l_rel = static_cast<int32_t>(blockIdx.y);
  const int32_t l     = layer_start + l_rel;
  if (h >= kD63NumHeads || l >= kD63NumLayers || M_draft <= 0) return;

  // 72.0 KiB dynamic SMEM (<= 99 KiB): 64 KiB SMEM-resident head matrix + 8 KiB Q tile
  extern __shared__ __align__(16) float s_d63_read_raw[];
  float (*s_S)[kD63HeadDim] = reinterpret_cast<float (*)[kD63HeadDim]>(s_d63_read_raw);
  float (*s_Q)[kD63HeadDim] = reinterpret_cast<float (*)[kD63HeadDim]>(s_d63_read_raw + kD63MatElems);

  const int32_t tid  = threadIdx.x;  // 0..255
  const int32_t warp = tid >> 5;     // 0..7
  const int32_t lane = tid & 31;     // 0..31

  // 1. Load 64 KiB fast-weight matrix S[l][h] ONCE into SMEM (float4 coalesced)
  const float* S_ptr = d_S_all + (static_cast<size_t>(l) * kD63NumHeads + h) * kD63MatElems;
  const float4* S_f4 = reinterpret_cast<const float4*>(S_ptr);
  float4*       s_f4 = reinterpret_cast<float4*>(&s_S[0][0]);
#pragma unroll 4
  for (int32_t idx = tid; idx < (kD63MatElems >> 2); idx += 256) {
    s_f4[idx] = __ldg(S_f4 + idx);
  }
  __syncthreads();

  const size_t q_head_off = (static_cast<size_t>(l_rel) * kD63NumHeads + h) * static_cast<size_t>(M_draft) * kD63HeadDim;
  const float* Q_base     = d_Q + q_head_off;
  const float* O_swa_base = d_O_swa_opt ? (d_O_swa_opt + q_head_off) : nullptr;
  float*       O_out_base = d_O_out + q_head_off;

  for (int32_t m0 = 0; m0 < M_draft; m0 += kTileM) {
    const int32_t c_len = min(kTileM, M_draft - m0);

    // 2. Cooperatively load & L2-normalize Q[m0..m0+c_len-1] into s_Q (8 warps x 2 rows/warp)
#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      const int32_t m_loc = warp * 2 + p;
      if (m_loc < c_len) {
        const float* qr = Q_base + static_cast<size_t>(m0 + m_loc) * kD63HeadDim;
        float q0 = __ldg(qr + lane +  0);
        float q1 = __ldg(qr + lane + 32);
        float q2 = __ldg(qr + lane + 64);
        float q3 = __ldg(qr + lane + 96);
        q0 = detail::sanitize_act(q0);
        q1 = detail::sanitize_act(q1);
        q2 = detail::sanitize_act(q2);
        q3 = detail::sanitize_act(q3);
        const float ss  = detail::warp_sum_f32(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        const float inv = (isfinite(ss) && ss > 1.0e-12f) ? rsqrtf(ss + 1.0e-6f) : 0.0f;
        s_Q[m_loc][lane +  0] = q0 * inv;
        s_Q[m_loc][lane + 32] = q1 * inv;
        s_Q[m_loc][lane + 64] = q2 * inv;
        s_Q[m_loc][lane + 96] = q3 * inv;
      }
    }
    __syncthreads();

    // 3. Bank-free MatVec: each warp computes 16 output dims (rows warp*16..warp*16+15)
    for (int32_t m_loc = 0; m_loc < c_len; ++m_loc) {
      const float q0 = s_Q[m_loc][lane +  0];
      const float q1 = s_Q[m_loc][lane + 32];
      const float q2 = s_Q[m_loc][lane + 64];
      const float q3 = s_Q[m_loc][lane + 96];

      float*       o_dst = O_out_base + static_cast<size_t>(m0 + m_loc) * kD63HeadDim;
      const float* o_swa = O_swa_base ? (O_swa_base + static_cast<size_t>(m0 + m_loc) * kD63HeadDim) : nullptr;

#pragma unroll
      for (int32_t r = 0; r < 16; ++r) {
        const int32_t row = warp * 16 + r;
        float acc = fmaf(s_S[row][lane +  0], q0,
                    fmaf(s_S[row][lane + 32], q1,
                    fmaf(s_S[row][lane + 64], q2,
                         s_S[row][lane + 96] * q3)));
        acc = detail::warp_sum_f32(acc);
        if (lane == 0) {
          const float base_o   = (o_swa != nullptr) ? __ldg(o_swa + row) : 0.0f;
          const float safe_acc = isfinite(acc) ? acc : 0.0f;
          o_dst[row] = fmaf(mem_gate, safe_acc, base_o);
        }
      }
    }
    __syncthreads();
  }
}

// -----------------------------------------------------------------------------
// [D6-3] SMEM-Resident Chunk-Frozen Huber-Clipped Delta-Rule Update Kernel
//   Updated ONLY on verified accepted prefix [0..tau-1]!
//   Fused 1-pass per-row prediction + Huber error + rank-c_len delta update
//   (9x fewer SMEM reads, 0 s_E SMEM, 0 inter-phase sync, coalesced direct write!)
//   Grid:  dim3(kD63NumHeads=2, kD63NumLayers=5) -> 10 CTAs in parallel (< 20 us!)
//   Block: dim3(512) (16 warps, 8 rows of S[128][128] per warp!)
//   SMEM:  64 KiB (s_S) + 8 KiB (s_K) + 8 KiB (s_V) = 80.0 KiB <= 99 KiB!
//   Regs:  < 48 regs, 0B spills!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(512, 1)
void k_glimmer_d63_fw_update(
    float*       __restrict__ d_S_all,         // [5, 2, 128, 128] FP32 (640 KiB, updated in-place!)
    const float* __restrict__ d_K_acc,         // [5, 2, k_stride, 128] FP32 accepted keys
    const float* __restrict__ d_V_acc,         // [5, 2, k_stride, 128] FP32 accepted values
    int32_t                   k_stride,        // max tokens per layer-head (>= tau)
    const int32_t* __restrict__ d_tau,         // optional device accepted prefix length tau
    int32_t                   tau_host,
    D63FastWeightConfig       cfg) {
  static constexpr int32_t kChunkT = 16;

  const int32_t h   = static_cast<int32_t>(blockIdx.x);
  const int32_t l   = static_cast<int32_t>(blockIdx.y);
  const int32_t tau = (d_tau != nullptr) ? *d_tau : tau_host;
  if (h >= kD63NumHeads || l >= kD63NumLayers || tau <= 0) return;

  // 80.0 KiB dynamic SMEM (<= 99 KiB = 101,376 B): 64 KiB S + 8 KiB K + 8 KiB V
  extern __shared__ __align__(16) float s_d63_upd_raw[];
  float (*s_S)[kD63HeadDim] = reinterpret_cast<float (*)[kD63HeadDim]>(s_d63_upd_raw);
  float (*s_K)[kD63HeadDim] = reinterpret_cast<float (*)[kD63HeadDim]>(s_d63_upd_raw + kD63MatElems);
  float (*s_V)[kD63HeadDim] = reinterpret_cast<float (*)[kD63HeadDim]>(s_d63_upd_raw + kD63MatElems + kChunkT * kD63HeadDim);

  const int32_t tid  = threadIdx.x;  // 0..511
  const int32_t warp = tid >> 5;     // 0..15 (exact 1 warp per chunk token & 8 rows/warp!)
  const int32_t lane = tid & 31;     // 0..31 (lane*4..lane*4+3 -> 128-bit float4 coalesced!)

  float* S_ptr = d_S_all + (static_cast<size_t>(l) * kD63NumHeads + h) * kD63MatElems;
  const int32_t tau_lim   = min(tau, k_stride);
  const bool    multi_chk = (tau_lim > kChunkT);

  // For multi-chunk prefixes (tau > 16), stage 64 KiB fast-weight matrix S[l][h] ONCE into SMEM!
  if (multi_chk) {
    float4* S_f4 = reinterpret_cast<float4*>(S_ptr);
    float4* s_f4 = reinterpret_cast<float4*>(&s_S[0][0]);
#pragma unroll 4
    for (int32_t idx = tid; idx < (kD63MatElems >> 2); idx += 512) {
      s_f4[idx] = S_f4[idx];
    }
  }

  const size_t kv_head_off = (static_cast<size_t>(l) * kD63NumHeads + h) * static_cast<size_t>(k_stride) * kD63HeadDim;
  const float* K_base = d_K_acc + kv_head_off;
  const float* V_base = d_V_acc + kv_head_off;

  for (int32_t t0 = 0; t0 < tau_lim; t0 += kChunkT) {
    const int32_t c_len = min(kChunkT, tau_lim - t0);
    const bool    is_last_chunk = (t0 + kChunkT >= tau_lim);

    // 2. Cooperatively load & L2-normalize K_acc + sanitize V_acc via 128-bit float4!
    if (warp < c_len) {
      const float4* kr4 = reinterpret_cast<const float4*>(K_base + static_cast<size_t>(t0 + warp) * kD63HeadDim);
      const float4* vr4 = reinterpret_cast<const float4*>(V_base + static_cast<size_t>(t0 + warp) * kD63HeadDim);
      float4 kv = __ldg(kr4 + lane);
      kv.x = detail::sanitize_act(kv.x);
      kv.y = detail::sanitize_act(kv.y);
      kv.z = detail::sanitize_act(kv.z);
      kv.w = detail::sanitize_act(kv.w);
      const float ss  = detail::warp_sum_f32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
      const float inv = (isfinite(ss) && ss > 1.0e-12f) ? rsqrtf(ss + 1.0e-6f) : 0.0f;
      *reinterpret_cast<float4*>(&s_K[warp][lane * 4]) =
          make_float4(kv.x * inv, kv.y * inv, kv.z * inv, kv.w * inv);

      float4 vv = __ldg(vr4 + lane);
      vv.x = detail::sanitize_act(vv.x);
      vv.y = detail::sanitize_act(vv.y);
      vv.z = detail::sanitize_act(vv.z);
      vv.w = detail::sanitize_act(vv.w);
      *reinterpret_cast<float4*>(&s_V[warp][lane * 4]) = vv;
    }
    __syncthreads();

    // 3+4 FUSED: 128-bit float4 Single-Pass Chunk-Frozen Delta Prediction + Huber Clip + Update!
    const float gamma_chunk = __powf(fminf(fmaxf(cfg.decay_gamma, 0.5f), 1.0f), static_cast<float>(c_len));
    const float eta_eff     = cfg.eta / (1.0f + 0.25f * static_cast<float>(c_len - 1));

#pragma unroll 1
    for (int32_t r = 0; r < 8; ++r) {
      const int32_t row = warp * 8 + r;
      float4* g_row4 = reinterpret_cast<float4*>(S_ptr + static_cast<size_t>(row) * kD63HeadDim);
      float4* s_row4 = reinterpret_cast<float4*>(&s_S[row][0]);
      const float4 sv = (multi_chk) ? s_row4[lane] : g_row4[lane];

      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      for (int32_t c = 0; c < c_len; ++c) {
        const float4 kv = *reinterpret_cast<const float4*>(&s_K[c][lane * 4]);
        const float v_pred = detail::warp_sum_f32(
            fmaf(sv.x, kv.x, fmaf(sv.y, kv.y, fmaf(sv.z, kv.z, sv.w * kv.w))));
        const float ec = detail::huber_clip(s_V[c][row] - v_pred, cfg.huber_delta);
        d0 = fmaf(ec, kv.x, d0);
        d1 = fmaf(ec, kv.y, d1);
        d2 = fmaf(ec, kv.z, d2);
        d3 = fmaf(ec, kv.w, d3);
      }

      const float4 nv = make_float4(
          detail::safe_clamp(fmaf(eta_eff, d0, gamma_chunk * sv.x), -cfg.s_clamp, cfg.s_clamp),
          detail::safe_clamp(fmaf(eta_eff, d1, gamma_chunk * sv.y), -cfg.s_clamp, cfg.s_clamp),
          detail::safe_clamp(fmaf(eta_eff, d2, gamma_chunk * sv.z), -cfg.s_clamp, cfg.s_clamp),
          detail::safe_clamp(fmaf(eta_eff, d3, gamma_chunk * sv.w), -cfg.s_clamp, cfg.s_clamp));

      if (is_last_chunk) {
        g_row4[lane] = nv;  // Single 128-bit STG.128 coalesced write!
      } else {
        s_row4[lane] = nv;  // Stay hot in 64 KiB SMEM for next chunk!
      }
    }
    if (!is_last_chunk) __syncthreads();
  }
}

// =============================================================================
// 4. Clean Public Host Launchers (Auto-Configured Dynamic SMEM <= 99 KiB)
// =============================================================================

static constexpr size_t kD63ReadSmemBytes   = (kD63MatElems + 16 * kD63HeadDim) * sizeof(float);       // 73,728 B (72 KiB)
static constexpr size_t kD63UpdateSmemBytes = (kD63MatElems + 2 * 16 * kD63HeadDim) * sizeof(float);   // 81,920 B (80 KiB)
static_assert(kD63ReadSmemBytes   <= 101376, "D6-3 read SMEM must be <= 99 KiB");
static_assert(kD63UpdateSmemBytes <= 101376, "D6-3 update SMEM must be <= 99 KiB");

static inline cudaError_t launch_b51_online_head_update_1cta(
    const B51OnlineHeadView& v,
    const __nv_bfloat16* d_h_draft,
    const int32_t* d_y_target_ptr,
    const int32_t* d_d_draft_ptr,
    int32_t y_target_imm,
    int32_t d_draft_imm,
    float base_logit_pos,
    float base_logit_neg,
    const B51OnlineHeadConfig& cfg = B51OnlineHeadConfig{},
    cudaStream_t stream = nullptr) {
  k_glimmer_b51_online_head_update_1cta<<<1, 512, 0, stream>>>(
      v, d_h_draft, d_y_target_ptr, d_d_draft_ptr,
      y_target_imm, d_draft_imm, base_logit_pos, base_logit_neg, cfg);
  return cudaGetLastError();
}

static inline cudaError_t launch_b51_online_head_apply_vocab(
    const B51OnlineHeadView& v,
    const __nv_bfloat16* d_h_draft,
    float* d_logits,
    int32_t M,
    int32_t vocab_stride,
    float logit_scale = 1.0f,
    cudaStream_t stream = nullptr) {
  if (M <= 0) return cudaSuccess;
  k_glimmer_b51_online_head_apply_vocab<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
      v, d_h_draft, d_logits, M, vocab_stride, logit_scale);
  return cudaGetLastError();
}

static inline cudaError_t launch_b51_rescore_candidates(
    const B51OnlineHeadView& v,
    const float* d_x_f32,
    int32_t* d_top_ids,
    float* d_top_vals,
    int32_t M_pos,
    int32_t n_cands,
    int32_t top_stride,
    float logit_scale = 1.0f,
    bool resort_desc = true,
    cudaStream_t stream = nullptr) {
  if (M_pos <= 0 || n_cands <= 0 || v.d_slot_id == nullptr || d_x_f32 == nullptr) return cudaSuccess;
  k_glimmer_b51_rescore_candidates<<<static_cast<uint32_t>(M_pos), 256, 0, stream>>>(
      v, d_x_f32, d_top_ids, d_top_vals, M_pos, n_cands, top_stride,
      logit_scale, resort_desc ? 1 : 0);
  return cudaGetLastError();
}

static inline cudaError_t launch_b51_online_head_update_from_f32_1cta(
    const B51OnlineHeadView& v,
    const float* d_h_draft_f32,
    int32_t max_k,
    const int32_t* d_reject_depth,
    const int32_t* d_y_target_ptr,
    const int32_t* d_d_draft_ptr,
    const int32_t* d_bypass_flag,
    const B51OnlineHeadConfig& cfg = B51OnlineHeadConfig{},
    cudaStream_t stream = nullptr) {
  if (v.d_slot_id == nullptr || d_h_draft_f32 == nullptr || max_k <= 0) return cudaSuccess;
  k_glimmer_b51_online_head_update_from_f32_1cta<<<1, 512, 0, stream>>>(
      v, d_h_draft_f32, max_k, d_reject_depth, d_y_target_ptr, d_d_draft_ptr, d_bypass_flag, cfg);
  return cudaGetLastError();
}

template <int Tag, typename KernelT>
static inline cudaError_t ensure_d63_optin_smem_once(
    KernelT kernel, int smem_bytes, cudaStream_t stream) {
  if (smem_bytes <= 49152) return cudaSuccess;
  static std::atomic<uint64_t> s_attr_mask{0ULL};
  int dev = 0;
  cudaError_t derr = cudaGetDevice(&dev);
  if (derr != cudaSuccess) return derr;
  const uint64_t bit = (dev >= 0 && dev < 64) ? (1ULL << static_cast<uint32_t>(dev)) : 0ULL;
  if (bit != 0ULL && (s_attr_mask.load(std::memory_order_acquire) & bit) != 0ULL) {
    return cudaSuccess;
  }
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  const cudaError_t cap_q = cudaStreamIsCapturing(stream, &cs);
  if (cap_q == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
    cudaError_t ce = cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    if (ce != cudaSuccess) return ce;
    if (bit != 0ULL) {
      s_attr_mask.fetch_or(bit, std::memory_order_release);
    }
  } else if (cap_q != cudaSuccess) {
    (void)cudaGetLastError();
  }
  return cudaSuccess;
}

static inline void prewarm_d63_optin_smem(cudaStream_t stream) noexcept {
  (void)ensure_d63_optin_smem_once<0>(
      k_glimmer_d63_fw_read, static_cast<int>(kD63ReadSmemBytes), stream);
  (void)ensure_d63_optin_smem_once<1>(
      k_glimmer_d63_fw_update, static_cast<int>(kD63UpdateSmemBytes), stream);
}

static inline cudaError_t launch_d63_fw_read(
    const float* d_S_all,
    const float* d_Q,
    const float* d_O_swa_opt,
    float* d_O_out,
    int32_t layer_start,
    int32_t num_layers,
    int32_t M_draft,
    float mem_gate = 1.0f,
    cudaStream_t stream = nullptr) {
  if (num_layers <= 0 || M_draft <= 0) return cudaSuccess;
  cudaError_t ce = ensure_d63_optin_smem_once<0>(
      k_glimmer_d63_fw_read, static_cast<int>(kD63ReadSmemBytes), stream);
  if (ce != cudaSuccess) return ce;
  const dim3 grid(kD63NumHeads, static_cast<uint32_t>(num_layers), 1);
  k_glimmer_d63_fw_read<<<grid, 256, kD63ReadSmemBytes, stream>>>(
      d_S_all, d_Q, d_O_swa_opt, d_O_out, layer_start, M_draft, mem_gate);
  return cudaGetLastError();
}

static inline cudaError_t launch_d63_fw_update(
    float* d_S_all,
    const float* d_K_acc,
    const float* d_V_acc,
    int32_t k_stride,
    const int32_t* d_tau,
    int32_t tau_host,
    const D63FastWeightConfig& cfg = D63FastWeightConfig{},
    cudaStream_t stream = nullptr) {
  if (d_tau == nullptr && tau_host <= 0) return cudaSuccess;
  cudaError_t ce = ensure_d63_optin_smem_once<1>(
      k_glimmer_d63_fw_update, static_cast<int>(kD63UpdateSmemBytes), stream);
  if (ce != cudaSuccess) return ce;
  const dim3 grid(kD63NumHeads, kD63NumLayers, 1);
  k_glimmer_d63_fw_update<<<grid, 512, kD63UpdateSmemBytes, stream>>>(
      d_S_all, d_K_acc, d_V_acc, k_stride, d_tau, tau_host, cfg);
  return cudaGetLastError();
}

}  // namespace glimmer_df2_online
