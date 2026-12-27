// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_kivi2_runtime.cuh — Opt-In (:8086 Superluminal ONLY)
// End-to-End KIVI-INT2-g64 & keepkv 20/80 (L51 +v_t) Runtime Pool + Dispatch
//
// Strictly isolated from :8085 Lossless (GLIMMER_KV_FULL_VMM):
//   - GLIMMER_KV_KIVI2       (4): 100% Kivi2Block64KV (160 B/tok/layer = 1.80x
//                                 smaller than NVFP4Block16KV 288 B/tok/layer)
//   - GLIMMER_KV_KEEPKV_20_80(5): Causal write-time block-64 promotion:
//                                 default = causal H2O blk64_max + Kivi4Block64KV
//                                 (STRATA_KEEPKV_SIGNAL=h2o|l51posv,
//                                  STRATA_KEEPKV_FMT=kivi4|nvfp4,
//                                  STRATA_KEEPKV_AGG=max|mean).
//                                 sink blk 0 + top-20% blocks -> Kivi4Block64KV
//                                 or 4xNVFP4Block16KV (288 B/tok/layer = 4.50 bpe),
//                                 rest 80% -> Kivi2Block64KV (160 B/tok/layer = 2.50 bpe)
//                                 => ~185.6 B/tok/layer (1.55x vs full NVFP4!)
//
// Exact causal staging invariant (per slot):
//   - n_sealed_blk64 = pos / 64   (sealed blocks in Kivi2 / NVFP4 pools)
//   - tail_len       = pos & 63   (0..63 recent tokens in exact BF16 tail)
//   - Global NoPE VMM pool maps 0 B when active (true VRAM savings!)
// =============================================================================
#ifndef STRATA_GLIMMER_KIVI2_RUNTIME_CUH
#define STRATA_GLIMMER_KIVI2_RUNTIME_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "strata_glimmer_attn_kv.cuh"
#include "strata_glimmer_kivi2_kv.cuh"
#include "strata_glimmer_kivi2_batch.cuh"
#include "strata_glimmer_prov_bias.cuh"
#include "strata_glimmer_sperling_ring.cuh"

namespace glimmer_kivi2_rt {

using glimmer_attn::kGqaRatio;
using glimmer_attn::kHd;
using glimmer_attn::kHidden;
using glimmer_attn::kHkv;
using glimmer_attn::kHq;
using glimmer_attn::kKvDim;
using glimmer_attn::kLog2E;
using glimmer_attn::kMaxSlots;
using glimmer_attn::kMaxSplits;
using glimmer_attn::kNumGlobalLayers;
using glimmer_attn::kQDim;
using glimmer_attn::kQkvGateDim;
using glimmer_attn::kRmsEps;
using glimmer_kivi2::Kivi2Block64KV;
using glimmer_kivi2::Kivi4Block64KV;
using glimmer_kivi2::kBlkTok;
using glimmer_kivi2::kNumSub;
using glimmer_kivi2::kSubTok;

static constexpr int32_t kMaxChunkTok   = 1024;
static constexpr int32_t kH2oObsWin     = 256;
static constexpr int32_t kVerifySaveCap = 16;  // covers DFlash-2 sequential verify M = K+1 (K <= 15)
static constexpr size_t  kNvfp4Blk64Bytes = 4u * sizeof(glimmer_attn::NVFP4Block16KV);  // 18,432 B
static constexpr size_t  kKivi4Blk64Bytes = sizeof(Kivi4Block64KV);                      // 18,432 B
static constexpr size_t  kKivi2Blk64Bytes = sizeof(Kivi2Block64KV);                      // 10,240 B

// =============================================================================
// 1b. Zero-Dequant BF16 -> QSA-4M L1 Summary + L1(32)->Blk64 Dedup (:8086 orbital-kivi2)
// =============================================================================

struct Kivi2SparseSelHook {
  void* ctx = nullptr;
  void (*select_fn)(void* ctx, const __nv_bfloat16* d_q_sel, int32_t g_idx, int32_t slot_id,
                    int32_t n_sealed_blk, int32_t sel_m, int32_t total_m, cudaStream_t stream) = nullptr;
  uint32_t* d_sel_64 = nullptr;  // [2 * cap64]
  int32_t*  d_cnt_64 = nullptr;  // [2]
  int32_t   cap64 = 0;
  int32_t   min_sealed_blk = 1;
};

struct Kivi2Qsa4MUpdateHook {
  void* ctx = nullptr;
  void (*update_fn)(void* ctx, const __nv_bfloat16* d_tail_k, const __nv_bfloat16* d_chunk_k,
                    int32_t tail_len, int32_t chunk_cap, int32_t blk_base, int32_t slot_id,
                    int32_t append_len, cudaStream_t stream) = nullptr;
};

// Dedup ascending-sorted QSA-4M L1(32) IDs -> sealed blk64 IDs (< n_sealed_blk).
// d_sel_32 rows are strictly ascending + unique (selector Stage 4c), so adjacent dedup is exact.
// Optionally accumulates C2C Orbital accepted count (h_kv == 0 only) into d_orb_total.
// Grid: (kHkv), Block: 32 (thread 0 serial, <= 512 entries)
__global__ void __launch_bounds__(32)
k_kivi2_rt_expand_l1_to_blk64(
    const uint32_t* __restrict__ d_sel_32,
    const int32_t*  __restrict__ d_cnt_32,
    int32_t                      cap32,
    int32_t                      n_sealed_blk,
    uint32_t*       __restrict__ d_sel_64,
    int32_t*        __restrict__ d_cnt_64,
    int32_t                      cap64,
    const int32_t*  __restrict__ d_orb_accepted = nullptr,
    unsigned long long*          d_orb_total    = nullptr) {
  if (threadIdx.x != 0) return;
  const int32_t h_kv = static_cast<int32_t>(blockIdx.x);
  const int32_t c32  = __ldg(d_cnt_32 + h_kv);
  if (c32 < 0) {
    d_cnt_64[h_kv] = -1;
    return;
  }
  if (h_kv == 0 && d_orb_accepted != nullptr && d_orb_total != nullptr) {
    const int32_t orb_acc = *d_orb_accepted;
    if (orb_acc > 0) atomicAdd(d_orb_total, static_cast<unsigned long long>(orb_acc));
  }
  const uint32_t* src = d_sel_32 + static_cast<size_t>(h_kv) * cap32;
  uint32_t*       dst = d_sel_64 + static_cast<size_t>(h_kv) * cap64;
  const int32_t   lim = min(c32, cap32);
  int32_t         out_n = 0;
  uint32_t        prev  = 0xFFFFFFFFu;
  for (int32_t i = 0; i < lim && out_n < cap64; ++i) {
    const uint32_t b64 = __ldg(src + i) >> 1;
    if (b64 >= static_cast<uint32_t>(n_sealed_blk)) continue;
    if (b64 != prev) {
      dst[out_n++] = b64;
      prev = b64;
    }
  }
  d_cnt_64[h_kv] = out_n;
}

// Single-layer QSA-4M L1 (32-tok mean key) rebuild from contiguous BF16 [T_tile, kHkv, 128].
// Used by :8086 PHOTON Stage-2 Skip-KV and Stage-3b exact refresh on KIVI-2 / orbital-kivi2.
// Grid: (l1_cnt, kHkv, 1), Block: 64
template <typename Qsa4MKeyT>
__global__ __launch_bounds__(64, 8)
void k_kivi2_rt_build_qsa4m_l1_single_layer_bf16(
    const __nv_bfloat16* __restrict__ d_k_norm,   // [T_tile, kHkv, 128]
    int32_t                           g_idx,
    int32_t                           pos0,
    int32_t                           T_tile,
    Qsa4MKeyT*           __restrict__ d_l1_base,
    size_t                            l1_slot_stride,
    size_t                            l1_layer_stride,
    size_t                            l1_head_stride,
    int32_t                           slot_id,
    int32_t                           max_l1_blks) {
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t h_kv = static_cast<int32_t>(blockIdx.y);
  if (T_tile <= 0 || pos0 < 0 || (pos0 & 31) != 0) return;
  const int32_t l1_blk = (pos0 >> 5) + static_cast<int32_t>(blockIdx.x);
  const int32_t l1_end = min(((pos0 + T_tile - 1) >> 5) + 1, max_l1_blks);
  if (l1_blk < 0 || l1_blk >= l1_end) return;

  const int32_t local0 = (l1_blk << 5) - pos0;
  const int32_t cnt    = min(32, T_tile - local0);
  if (local0 < 0 || cnt <= 0) return;

  float sum_lo = 0.0f, sum_hi = 0.0f;
  for (int32_t r = 0; r < cnt; ++r) {
    const __nv_bfloat16* src = d_k_norm + (static_cast<size_t>(local0 + r) * kHkv + h_kv) * kHd + tid * 2;
    const float2 fv = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(src)));
    sum_lo += fv.x;
    sum_hi += fv.y;
  }
  const float inv = 1.0f / static_cast<float>(cnt);
  Qsa4MKeyT* dst = d_l1_base +
      static_cast<size_t>(slot_id) * l1_slot_stride +
      static_cast<size_t>(g_idx) * l1_layer_stride +
      static_cast<size_t>(h_kv) * l1_head_stride;
  *reinterpret_cast<__half2*>(&dst[l1_blk].k[tid * 2]) =
      __floats2half2_rn(sum_lo * inv, sum_hi * inv);
}

// Per-head NoPE RMSNorm on external [T_tile, kHkv, 128] BF16 keys (matches qknorm_stage_nope).
// Grid: (T_tile, kHkv), Block: 64
__global__ __launch_bounds__(64, 4)
void k_kivi2_rt_knorm_ext_bf16(
    const __nv_bfloat16* __restrict__ k_in,
    __nv_bfloat16*       __restrict__ k_out,
    int32_t                           T_tile,
    float                             eps) {
  const int32_t t    = static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv = static_cast<int32_t>(blockIdx.y);
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  if (t >= T_tile) return;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t d0 = tid, d1 = tid + 64;
  __shared__ float s_w[2];
  const int64_t off = (static_cast<int64_t>(t) * kHkv + h_kv) * kHd;
  const float x0 = glimmer_attn::bf16_to_f32(__ldg(k_in + off + d0));
  const float x1 = glimmer_attn::bf16_to_f32(__ldg(k_in + off + d1));
  float sq = glimmer_attn::warp_reduce_sum(x0 * x0 + x1 * x1);
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / static_cast<float>(kHd)) + eps);
  k_out[off + d0] = glimmer_attn::f32_to_bf16(x0 * inv);
  k_out[off + d1] = glimmer_attn::f32_to_bf16(x1 * inv);
}

// Single-layer KIVI-2 INT2-g64 block-64 packer for external BF16 K/V [n_seal*64, kHkv, 128].
// Grid: (n_seal, kHkv, 1), Block: 128 (0B spills; identical quant math to k_kivi2_rt_seal_blocks).
__global__ __launch_bounds__(128, 2)
void k_kivi2_rt_seal_external_layer_bf16(
    const __nv_bfloat16* __restrict__ src_k_norm,  // [n_seal * 64, kHkv, 128]
    const __nv_bfloat16* __restrict__ src_v,       // [n_seal * 64, kHkv, 128]
    int32_t                           g_idx,
    int32_t                           blk_base,
    int32_t                           n_seal,
    Kivi2Block64KV*      __restrict__ d_k2_pool,
    size_t                            k2_layer_stride) {
  const int32_t lb  = static_cast<int32_t>(blockIdx.x);
  const int32_t hk  = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (lb >= n_seal) return;
  const int32_t phys = blk_base + lb;
  const int32_t t0   = lb * kBlkTok;
  Kivi2Block64KV::HeadTile& ht = (d_k2_pool + static_cast<size_t>(g_idx) * k2_layer_stride)[phys].head[hk];

  float kmin = FLT_MAX, kmax = -FLT_MAX;
  for (int t = 0; t < kBlkTok; ++t) {
    const float v = glimmer_attn::bf16_to_f32(__ldg(src_k_norm + (static_cast<size_t>(t0 + t) * kHkv + hk) * kHd + tid));
    kmin = fminf(kmin, v);
    kmax = fmaxf(kmax, v);
  }
  const __half h_ksc = __float2half_rn(fmaxf((kmax - kmin) * (1.0f / 3.0f), glimmer_kivi2::kMinFp16Scale));
  const __half h_kzp = __float2half_rn(kmin);
  const float  kinv  = 1.0f / fmaxf(__half2float(h_ksc), glimmer_kivi2::kMinFp16Scale);
  const float  kzp   = __half2float(h_kzp);
  ht.k_scale[tid] = h_ksc;
  ht.k_zp[tid]    = h_kzp;
  #pragma unroll 1
  for (int sub = 0; sub < kNumSub; ++sub) {
    uint32_t w = 0u;
    #pragma unroll 1
    for (int i = 0; i < kSubTok; ++i) {
      const float v = glimmer_attn::bf16_to_f32(
          __ldg(src_k_norm + (static_cast<size_t>(t0 + sub * kSubTok + i) * kHkv + hk) * kHd + tid));
      w |= (glimmer_kivi2::kivi2_quant_u2(v, kzp, kinv) << (2 * i));
    }
    ht.k_q[sub][tid] = w;
  }

  const int t_loc = tid >> 1;
  const int grp   = tid & 1;
  const int d_off = grp * 64;
  float vmin = FLT_MAX, vmax = -FLT_MAX;
  for (int j = 0; j < 64; ++j) {
    const float v = glimmer_attn::bf16_to_f32(
        __ldg(src_v + (static_cast<size_t>(t0 + t_loc) * kHkv + hk) * kHd + d_off + j));
    vmin = fminf(vmin, v);
    vmax = fmaxf(vmax, v);
  }
  const __half h_vsc = __float2half_rn(fmaxf((vmax - vmin) * (1.0f / 3.0f), glimmer_kivi2::kMinFp16Scale));
  const __half h_vzp = __float2half_rn(vmin);
  const float  vinv  = 1.0f / fmaxf(__half2float(h_vsc), glimmer_kivi2::kMinFp16Scale);
  const float  vzp   = __half2float(h_vzp);
  ht.v_scale[t_loc][grp] = h_vsc;
  ht.v_zp[t_loc][grp]    = h_vzp;
  #pragma unroll 1
  for (int wi = 0; wi < 4; ++wi) {
    uint32_t w = 0u;
    #pragma unroll 1
    for (int i = 0; i < 16; ++i) {
      const float v = glimmer_attn::bf16_to_f32(
          __ldg(src_v + (static_cast<size_t>(t0 + t_loc) * kHkv + hk) * kHd + d_off + wi * 16 + i));
      w |= (glimmer_kivi2::kivi2_quant_u2(v, vzp, vinv) << (2 * i));
    }
    ht.v_q[t_loc][grp * 4 + wi] = w;
  }
}

// Incremental QSA-4M L1 (32-tok mean key) rebuild straight from staged BF16 tail + chunk K.
// Grid: (l1_cnt, kHkv, kNumGlobalLayers), Block: 64 (1 thread = 2 BF16 dims of HD=128)
template <typename Qsa4MKeyT>
__global__ void __launch_bounds__(64, 8)
k_kivi2_rt_build_qsa4m_l1_from_bf16(
    const __nv_bfloat16* __restrict__ d_tail_k,
    const __nv_bfloat16* __restrict__ d_chunk_k,
    int32_t                           tail_len,
    int32_t                           chunk_cap,
    int32_t                           blk_base,
    int32_t                           append_len,
    Qsa4MKeyT*           __restrict__ d_l1_base,
    size_t                            l1_slot_stride,
    size_t                            l1_layer_stride,
    size_t                            l1_head_stride,
    int32_t                           slot_id,
    int32_t                           max_l1_blks) {
  const int32_t tid   = static_cast<int32_t>(threadIdx.x);
  const int32_t h_kv  = static_cast<int32_t>(blockIdx.y);
  const int32_t g_idx = static_cast<int32_t>(blockIdx.z);
  const int32_t base_tok  = blk_base * kBlkTok;
  const int32_t old_pos   = base_tok + tail_len;
  const int32_t touch_end = old_pos + append_len;
  if (append_len <= 0 || old_pos < 0) return;

  const int32_t l1_beg = old_pos >> 5;
  const int32_t l1_end = min(((touch_end - 1) >> 5) + 1, max_l1_blks);
  const int32_t l1_blk = l1_beg + static_cast<int32_t>(blockIdx.x);
  if (l1_blk < 0 || l1_blk >= l1_end) return;

  const int32_t tok_beg = l1_blk << 5;
  const int32_t cnt     = min(32, touch_end - tok_beg);
  if (cnt <= 0) return;

  const __nv_bfloat16* tk_l = d_tail_k + static_cast<size_t>(g_idx) * kBlkTok * kHkv * kHd;
  const __nv_bfloat16* ck_l = d_chunk_k + static_cast<size_t>(g_idx) * chunk_cap * kHkv * kHd;
  float sum_lo = 0.0f;
  float sum_hi = 0.0f;
  for (int32_t r = 0; r < cnt; ++r) {
    const int32_t vt = (tok_beg + r) - base_tok;
    const __nv_bfloat16* src = (vt < tail_len)
        ? (tk_l + (static_cast<size_t>(vt) * kHkv + h_kv) * kHd + tid * 2)
        : (ck_l + (static_cast<size_t>(vt - tail_len) * kHkv + h_kv) * kHd + tid * 2);
    const float2 fv = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(src)));
    sum_lo += fv.x;
    sum_hi += fv.y;
  }
  const float inv = 1.0f / static_cast<float>(cnt);
  Qsa4MKeyT* dst = d_l1_base +
      static_cast<size_t>(slot_id) * l1_slot_stride +
      static_cast<size_t>(g_idx) * l1_layer_stride +
      static_cast<size_t>(h_kv) * l1_head_stride;
  *reinterpret_cast<__half2*>(&dst[l1_blk].k[tid * 2]) =
      __floats2half2_rn(sum_lo * inv, sum_hi * inv);
}

// =============================================================================
// 1. QK-Norm (Global NoPE) + Stage Raw BF16 K/V for Current Chunk [M, 8704]
//    Matches glimmer_attn::k_fused_qknorm_rope_kvstore<true, ...> bit-for-bit!
// =============================================================================

__global__ __launch_bounds__(64, 4)
void k_kivi2_rt_qknorm_stage_nope(
    const __nv_bfloat16* __restrict__ qkvg_in,      // [M, kQkvGateDim]
    __nv_bfloat16* __restrict__       q_out,        // [M, kHq, 128]
    __nv_bfloat16* __restrict__       stage_k_out,  // [M, kHkv, 128]
    __nv_bfloat16* __restrict__       stage_v_out,  // [M, kHkv, 128]
    int32_t                           M,
    float                             eps) {
  const int32_t t    = static_cast<int32_t>(blockIdx.x);
  const int32_t by   = static_cast<int32_t>(blockIdx.y);  // 0..kHq+kHkv-1
  const int32_t tid  = static_cast<int32_t>(threadIdx.x); // 0..63
  if (t >= M) return;
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t d0   = tid;
  const int32_t d1   = tid + 64;

  __shared__ float s_w[2];

  if (by < kHq) {
    const __nv_bfloat16* src = qkvg_in + static_cast<int64_t>(t) * kQkvGateDim + by * kHd;
    __nv_bfloat16* dst = q_out + (static_cast<int64_t>(t) * kHq + by) * kHd;
    const float x0 = glimmer_attn::bf16_to_f32(__ldg(src + d0));
    const float x1 = glimmer_attn::bf16_to_f32(__ldg(src + d1));
    float sq = glimmer_attn::warp_reduce_sum(x0 * x0 + x1 * x1);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / static_cast<float>(kHd)) + eps);
    dst[d0] = glimmer_attn::f32_to_bf16(x0 * inv);
    dst[d1] = glimmer_attn::f32_to_bf16(x1 * inv);
  } else {
    const int32_t h_kv = by - kHq;
    const __nv_bfloat16* k_src = qkvg_in + static_cast<int64_t>(t) * kQkvGateDim + kQDim + h_kv * kHd;
    const __nv_bfloat16* v_src = k_src + kKvDim;
    const float kx0 = glimmer_attn::bf16_to_f32(__ldg(k_src + d0));
    const float kx1 = glimmer_attn::bf16_to_f32(__ldg(k_src + d1));
    const __nv_bfloat16 vb0 = __ldg(v_src + d0);
    const __nv_bfloat16 vb1 = __ldg(v_src + d1);
    float ksq = glimmer_attn::warp_reduce_sum(kx0 * kx0 + kx1 * kx1);
    if (lane == 0) s_w[warp] = ksq;
    __syncthreads();
    const float kinv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / static_cast<float>(kHd)) + eps);
    const int64_t dst_off = (static_cast<int64_t>(t) * kHkv + h_kv) * kHd;
    stage_k_out[dst_off + d0] = glimmer_attn::f32_to_bf16(kx0 * kinv);
    stage_k_out[dst_off + d1] = glimmer_attn::f32_to_bf16(kx1 * kinv);
    stage_v_out[dst_off + d0] = vb0;
    stage_v_out[dst_off + d1] = vb1;
  }
}

// =============================================================================
// 2. Causal Layer-51 Velocity: v_t = ||h_t - h_{t-1}|| / max(||h_{t-1}||, 1e-6)
//    Runs right after Layer 51 residual update (`d_h` [M, kHidden]).
//    Grid: (M), Block: 256
// =============================================================================

__global__ __launch_bounds__(256, 4)
void k_kivi2_rt_compute_l51_vel(
    const __nv_bfloat16* __restrict__ d_h,          // [M, kHidden]
    const __nv_bfloat16* __restrict__ d_prev_h51,   // [kHidden]
    int32_t                           has_prev,
    float* __restrict__               d_vel_out,    // [M]
    int32_t                           M) {
  const int32_t t    = static_cast<int32_t>(blockIdx.x);
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  if (t >= M) return;

  if (t == 0 && !has_prev) {
    if (tid == 0) d_vel_out[0] = 0.0f;
    return;
  }
  const __nv_bfloat16* cur  = d_h + static_cast<int64_t>(t) * kHidden;
  const __nv_bfloat16* prev = (t == 0) ? d_prev_h51 : (d_h + static_cast<int64_t>(t - 1) * kHidden);

  float sum_diff2 = 0.0f;
  float sum_prev2 = 0.0f;
  for (int32_t i = tid; i < kHidden; i += 256) {
    const float c = glimmer_attn::bf16_to_f32(__ldg(cur + i));
    const float p = glimmer_attn::bf16_to_f32(__ldg(prev + i));
    const float d = c - p;
    sum_diff2 = fmaf(d, d, sum_diff2);
    sum_prev2 = fmaf(p, p, sum_prev2);
  }
  sum_diff2 = glimmer_attn::warp_reduce_sum(sum_diff2);
  sum_prev2 = glimmer_attn::warp_reduce_sum(sum_prev2);
  __shared__ float s_d[8];
  __shared__ float s_p[8];
  if (lane == 0) { s_d[warp] = sum_diff2; s_p[warp] = sum_prev2; }
  __syncthreads();
  if (warp == 0) {
    float td = (lane < 8) ? s_d[lane] : 0.0f;
    float tp = (lane < 8) ? s_p[lane] : 0.0f;
    td = glimmer_attn::warp_reduce_sum(td);
    tp = glimmer_attn::warp_reduce_sum(tp);
    if (lane == 0) {
      d_vel_out[t] = sqrtf(td) / fmaxf(sqrtf(tp), 1.0e-6f);
    }
  }
}

// =============================================================================
// 2b. Causal Last-W_obs H2O Chunk Scorer (Prefill M > 1, zero query peeking)
//     Computes exact 2-pass FP32 online softmax column-sum / kHq over
//     virtual window [tail[0..tail_len) || chunk[0..M)] for q in [M-W_obs..M).
//     Grid: (W_obs, kHkv), Block: 128 (4 warps x 4 Q heads per warp, 0B SMEM!)
// =============================================================================

__global__ __launch_bounds__(128, 2)
void k_kivi2_rt_score_chunk_h2o(
    const __nv_bfloat16* __restrict__ d_q_rot,      // [M, kHq, 128]
    const __nv_bfloat16* __restrict__ d_tail_k,     // [64, kHkv, 128] (layer offset)
    const __nv_bfloat16* __restrict__ d_chunk_k,    // [M, kHkv, 128] (layer offset)
    float* __restrict__               d_tail_h2o,   // [64]
    float* __restrict__               d_chunk_h2o,  // [M]
    int32_t                           tail_len,
    int32_t                           M,
    int32_t                           q_start,
    float                             attn_scale) {
  const int32_t oi   = static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv = static_cast<int32_t>(blockIdx.y);
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;  // 0..3
  const int32_t lane = tid & 31;  // 0..31
  const int32_t q_local = q_start + oi;
  if (q_local >= M) return;

  const int32_t q_vt = tail_len + q_local;
  const float scale_log2e = attn_scale * kLog2E;
  const int32_t d0 = lane * 4;

  float qr[4][4];
  #pragma unroll
  for (int g = 0; g < 4; ++g) {
    const int32_t h = h_kv * kGqaRatio + warp * 4 + g;
    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(
        d_q_rot + (static_cast<int64_t>(q_local) * kHq + h) * kHd + d0));
    const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&qv);
    #pragma unroll
    for (int j = 0; j < 4; ++j) qr[g][j] = __bfloat162float(qb[j]);
  }

  float m[4] = {-1.0e30f, -1.0e30f, -1.0e30f, -1.0e30f};
  float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  // Pass 1: exact online-softmax LSE over causal keys [0..q_vt]
  for (int32_t vt = 0; vt <= q_vt; ++vt) {
    const __nv_bfloat16* k_row = (vt < tail_len)
        ? (d_tail_k + (static_cast<size_t>(vt) * kHkv + h_kv) * kHd + d0)
        : (d_chunk_k + (static_cast<size_t>(vt - tail_len) * kHkv + h_kv) * kHd + d0);
    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_row));
    const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kv);
    float kf[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) kf[j] = __bfloat162float(kb[j]);
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      float dot = qr[g][0] * kf[0] + qr[g][1] * kf[1] + qr[g][2] * kf[2] + qr[g][3] * kf[3];
      dot = glimmer_attn::warp_reduce_sum(dot) * scale_log2e;
      const float mn = fmaxf(m[g], dot);
      l[g] = l[g] * ((l[g] > 0.0f) ? exp2f(m[g] - mn) : 0.0f) + exp2f(dot - mn);
      m[g] = mn;
    }
  }

  float inv_norm[4];
  #pragma unroll
  for (int g = 0; g < 4; ++g) {
    inv_norm[g] = (l[g] > 0.0f) ? (1.0f / (l[g] * static_cast<float>(kHq))) : 0.0f;
  }

  // Pass 2: exact column sum / kHq
  for (int32_t vt = 0; vt <= q_vt; ++vt) {
    const __nv_bfloat16* k_row = (vt < tail_len)
        ? (d_tail_k + (static_cast<size_t>(vt) * kHkv + h_kv) * kHd + d0)
        : (d_chunk_k + (static_cast<size_t>(vt - tail_len) * kHkv + h_kv) * kHd + d0);
    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_row));
    const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kv);
    float kf[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) kf[j] = __bfloat162float(kb[j]);
    float w_sum = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      float dot = qr[g][0] * kf[0] + qr[g][1] * kf[1] + qr[g][2] * kf[2] + qr[g][3] * kf[3];
      dot = glimmer_attn::warp_reduce_sum(dot) * scale_log2e;
      w_sum += exp2f(dot - m[g]) * inv_norm[g];
    }
    if (lane == 0 && w_sum > 0.0f) {
      if (vt < tail_len) {
        atomicAdd(&d_tail_h2o[vt], w_sum);
      } else {
        atomicAdd(&d_chunk_h2o[vt - tail_len], w_sum);
      }
    }
  }
}

// =============================================================================
// 2c. Blackwell sm_121a PTX Helpers (cp.async, L2::256B, ldmatrix.x4, XOR swizzle)
// =============================================================================

__device__ __forceinline__ void rt_cp_async_cg_16_l2_256(void* dst_smem, const void* src_gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
               :: "r"(addr), "l"(src_gmem));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :: "r"(addr), "l"(src_gmem));
#else
  *reinterpret_cast<uint4*>(dst_smem) = *reinterpret_cast<const uint4*>(src_gmem);
#endif
}

__device__ __forceinline__ void rt_cp_async_cg_16_l2_256_z(
    void* dst_smem, const void* src_gmem, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
               :: "r"(addr), "l"(src_gmem), "r"(src_bytes));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(addr), "l"(src_gmem), "r"(src_bytes));
#else
  *reinterpret_cast<uint4*>(dst_smem) =
      src_bytes ? *reinterpret_cast<const uint4*>(src_gmem) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void rt_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void rt_cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

__device__ __forceinline__ uint4 rt_ldg_l2_256_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint4 r;
  asm volatile("ld.global.nc.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(ptr));
  return r;
#else
  return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ void rt_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
#else
  (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void rt_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
#else
  (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

// 16B-chunk XOR swizzle for [64][128] / [16][128] 16-bit SMEM tiles:
// 0-way bank conflicts for cp.async, ldmatrix.x4, and ldmatrix.x4.trans.
__device__ __forceinline__ int32_t rt_swz_col8(int32_t row, int32_t c8) {
  return (c8 ^ (row & 7)) << 3;
}

__device__ __forceinline__ void rt_load_bf16_k64_virtual_async(
    uint16_t (&s_K)[64][kHd],
    const __nv_bfloat16* __restrict__ d_tail_k,
    const __nv_bfloat16* __restrict__ d_chunk_k,
    int32_t h_kv,
    int32_t k0,
    int32_t tail_len,
    int32_t k_end,
    int32_t tid) {
  const int32_t r0      = tid >> 4;  // 0..7
  const int32_t c8      = tid & 15;  // 0..15 (x8 BF16 = 16B)
  const int32_t col_swz = rt_swz_col8(r0, c8);
  const int32_t d_off   = c8 * 8;

  if (k0 >= tail_len && k0 + 64 <= k_end) {
    const __nv_bfloat16* base = d_chunk_k + (static_cast<size_t>(k0 - tail_len + r0) * kHkv + h_kv) * kHd + d_off;
    #pragma unroll
    for (int32_t it = 0; it < 8; ++it) {
      rt_cp_async_cg_16_l2_256(&s_K[r0 + it * 8][col_swz], base + static_cast<size_t>(it) * 8 * kHkv * kHd);
    }
  } else {
    #pragma unroll 1
    for (int32_t it = 0; it < 8; ++it) {
      const int32_t r     = r0 + it * 8;
      const int32_t kp    = k0 + r;
      const bool    valid = (kp < k_end);
      const __nv_bfloat16* src = d_chunk_k;
      if (valid) {
        src = (kp < tail_len)
            ? (d_tail_k + (static_cast<size_t>(kp) * kHkv + h_kv) * kHd + d_off)
            : (d_chunk_k + (static_cast<size_t>(kp - tail_len) * kHkv + h_kv) * kHd + d_off);
      }
      rt_cp_async_cg_16_l2_256_z(&s_K[r][col_swz], src, valid ? 16 : 0);
    }
  }
}

// =============================================================================
// 2d. Tiled Tensor-Core Causal Last-W_obs H2O Chunk Scorer (BF16 m16n8k16)
//     Each CTA processes 4 observation queries sharing 1 XOR-swizzled s_K[64][128]
//     tile loaded via cp.async.cg.L2::256B -> 4x lower L2 reads & 1 wave on GB10
//     (128 CTAs <= 48 SMs x 3 CTAs/SM), plus CTA-reduced s_col[4][64] -> 1 atomicAdd
//     per key per CTA (8x lower atomic contention vs scalar per-query scorer!).
//     Grid: (ceil(W_obs / 4), kHkv), Block: 128 (4 warps x 1 obs query = 16 heads)
// =============================================================================

__global__ __launch_bounds__(128, 3)
void k_kivi2_rt_score_chunk_h2o_tiled(
    const __nv_bfloat16* __restrict__ d_q_rot,      // [M, kHq, 128]
    const __nv_bfloat16* __restrict__ d_tail_k,     // [64, kHkv, 128]
    const __nv_bfloat16* __restrict__ d_chunk_k,    // [M, kHkv, 128]
    float* __restrict__               d_tail_h2o,   // [64]
    float* __restrict__               d_chunk_h2o,  // [M]
    int32_t                           tail_len,
    int32_t                           M,
    int32_t                           q_start,
    float                             attn_scale) {
  const int32_t q_base  = q_start + static_cast<int32_t>(blockIdx.x) * 4;
  if (q_base >= M) return;
  const int32_t h_kv    = static_cast<int32_t>(blockIdx.y);
  const int32_t tid     = static_cast<int32_t>(threadIdx.x);
  const int32_t warp    = tid >> 5;   // 0..3
  const int32_t lane    = tid & 31;   // 0..31
  const int32_t groupID = lane >> 2;  // 0..7
  const int32_t tid4    = lane & 3;   // 0..3
  const int32_t m_id    = lane >> 3;  // 0..3
  const int32_t r_in_8  = lane & 7;   // 0..7

  const int32_t q_local = q_base + warp;
  const bool    active  = (q_local < M);
  const int32_t q_vt    = tail_len + q_local;
  const int32_t max_q_vt = tail_len + min(M, q_base + 4) - 1;
  const int32_t k_end    = max_q_vt + 1;
  const float   scale_log2e = attn_scale * kLog2E;

  __shared__ alignas(16) uint16_t s_K[64][kHd];
  __shared__ alignas(16) float    s_col[4][64];

  // Register-resident Q in native BF16 (exact match to d_q_rot, 0 FP16 clamp!)
  uint32_t q_reg[8][4];
  if (active) {
    const __nv_bfloat16* q_tok = d_q_rot + (static_cast<int64_t>(q_local) * kHq + h_kv * kGqaRatio) * kHd;
    const __nv_bfloat16* qr0   = q_tok + groupID * kHd;
    const __nv_bfloat16* qr1   = q_tok + (groupID + 8) * kHd;
    #pragma unroll
    for (int32_t ko = 0; ko < 8; ++ko) {
      const int32_t d0 = ko * 16 + tid4 * 2;
      const int32_t d1 = d0 + 8;
      q_reg[ko][0] = __ldg(reinterpret_cast<const uint32_t*>(qr0 + d0));
      q_reg[ko][1] = __ldg(reinterpret_cast<const uint32_t*>(qr1 + d0));
      q_reg[ko][2] = __ldg(reinterpret_cast<const uint32_t*>(qr0 + d1));
      q_reg[ko][3] = __ldg(reinterpret_cast<const uint32_t*>(qr1 + d1));
    }
  } else {
    #pragma unroll
    for (int32_t ko = 0; ko < 8; ++ko) {
      q_reg[ko][0] = 0u; q_reg[ko][1] = 0u; q_reg[ko][2] = 0u; q_reg[ko][3] = 0u;
    }
  }

  const int32_t k_row_base = ((m_id & 2) << 2) + r_in_8;
  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;

  // Pass 1: exact online-softmax LSE over causal virtual keys [0..q_vt]
  for (int32_t k0 = 0; k0 <= max_q_vt; k0 += 64) {
    rt_load_bf16_k64_virtual_async(s_K, d_tail_k, d_chunk_k, h_kv, k0, tail_len, k_end, tid);
    rt_cp_async_commit();
    rt_cp_async_wait_all();
    __syncthreads();

    if (active && k0 <= q_vt) {
      float s[8][4];
      #pragma unroll
      for (int32_t n = 0; n < 8; ++n) {
        s[n][0] = 0.0f; s[n][1] = 0.0f; s[n][2] = 0.0f; s[n][3] = 0.0f;
      }
      #pragma unroll
      for (int32_t ko = 0; ko < 8; ++ko) {
        const uint32_t a0 = q_reg[ko][0];
        const uint32_t a1 = q_reg[ko][1];
        const uint32_t a2 = q_reg[ko][2];
        const uint32_t a3 = q_reg[ko][3];
        const int32_t  k_c8 = ko * 2 + (m_id & 1);
        #pragma unroll
        for (int32_t np = 0; np < 4; ++np) {
          const int32_t k_row = np * 16 + k_row_base;
          uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
          rt_ldmatrix_x4(b0_lo, b1_lo, b0_hi, b1_hi, &s_K[k_row][rt_swz_col8(k_row, k_c8)]);
          glimmer_attn::mma_m16n8k16<false>(
              s[np * 2 + 0][0], s[np * 2 + 0][1], s[np * 2 + 0][2], s[np * 2 + 0][3],
              a0, a1, a2, a3, b0_lo, b1_lo);
          glimmer_attn::mma_m16n8k16<false>(
              s[np * 2 + 1][0], s[np * 2 + 1][1], s[np * 2 + 1][2], s[np * 2 + 1][3],
              a0, a1, a2, a3, b0_hi, b1_hi);
        }
      }

      const bool full_tile = (k0 + 64 <= q_vt + 1);
      float mt0 = -1.0e30f, mt1 = -1.0e30f;
      if (full_tile) {
        #pragma unroll
        for (int32_t n = 0; n < 8; ++n) {
          mt0 = fmaxf(mt0, fmaxf(s[n][0], s[n][1]));
          mt1 = fmaxf(mt1, fmaxf(s[n][2], s[n][3]));
        }
      } else {
        #pragma unroll
        for (int32_t n = 0; n < 8; ++n) {
          const int32_t kp0 = k0 + n * 8 + tid4 * 2;
          if (kp0 > q_vt)     { s[n][0] = -1.0e30f; s[n][2] = -1.0e30f; }
          if (kp0 + 1 > q_vt) { s[n][1] = -1.0e30f; s[n][3] = -1.0e30f; }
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
      const float al0 = (l0 > 0.0f) ? exp2f((m0 - m0_new) * scale_log2e) : 0.0f;
      const float al1 = (l1 > 0.0f) ? exp2f((m1 - m1_new) * scale_log2e) : 0.0f;
      m0 = m0_new;
      m1 = m1_new;

      float lt0 = 0.0f, lt1 = 0.0f;
      if (full_tile) {
        #pragma unroll
        for (int32_t n = 0; n < 8; ++n) {
          lt0 += exp2f(fmaf(s[n][0], scale_log2e, neg_m0_sc)) + exp2f(fmaf(s[n][1], scale_log2e, neg_m0_sc));
          lt1 += exp2f(fmaf(s[n][2], scale_log2e, neg_m1_sc)) + exp2f(fmaf(s[n][3], scale_log2e, neg_m1_sc));
        }
      } else {
        #pragma unroll
        for (int32_t n = 0; n < 8; ++n) {
          const int32_t kp0 = k0 + n * 8 + tid4 * 2;
          if (kp0 <= q_vt) {
            lt0 += exp2f(fmaf(s[n][0], scale_log2e, neg_m0_sc));
            lt1 += exp2f(fmaf(s[n][2], scale_log2e, neg_m1_sc));
          }
          if (kp0 + 1 <= q_vt) {
            lt0 += exp2f(fmaf(s[n][1], scale_log2e, neg_m0_sc));
            lt1 += exp2f(fmaf(s[n][3], scale_log2e, neg_m1_sc));
          }
        }
      }
      lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
      lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
      lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
      lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
      l0 = l0 * al0 + lt0;
      l1 = l1 * al1 + lt1;
    }
    __syncthreads();
  }

  const float inv_n0    = (active && l0 > 0.0f) ? (1.0f / (l0 * static_cast<float>(kHq))) : 0.0f;
  const float inv_n1    = (active && l1 > 0.0f) ? (1.0f / (l1 * static_cast<float>(kHq))) : 0.0f;
  const float neg_m0_sc = -m0 * scale_log2e;
  const float neg_m1_sc = -m1 * scale_log2e;

  // Pass 2: exact column sum / kHq reduced per CTA in SMEM -> 1 atomicAdd/key/CTA
  for (int32_t k0 = 0; k0 <= max_q_vt; k0 += 64) {
    rt_load_bf16_k64_virtual_async(s_K, d_tail_k, d_chunk_k, h_kv, k0, tail_len, k_end, tid);
    rt_cp_async_commit();
    rt_cp_async_wait_all();
    __syncthreads();

    if (active && k0 <= q_vt) {
      float s[8][4];
      #pragma unroll
      for (int32_t n = 0; n < 8; ++n) {
        s[n][0] = 0.0f; s[n][1] = 0.0f; s[n][2] = 0.0f; s[n][3] = 0.0f;
      }
      #pragma unroll
      for (int32_t ko = 0; ko < 8; ++ko) {
        const uint32_t a0 = q_reg[ko][0];
        const uint32_t a1 = q_reg[ko][1];
        const uint32_t a2 = q_reg[ko][2];
        const uint32_t a3 = q_reg[ko][3];
        const int32_t  k_c8 = ko * 2 + (m_id & 1);
        #pragma unroll
        for (int32_t np = 0; np < 4; ++np) {
          const int32_t k_row = np * 16 + k_row_base;
          uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
          rt_ldmatrix_x4(b0_lo, b1_lo, b0_hi, b1_hi, &s_K[k_row][rt_swz_col8(k_row, k_c8)]);
          glimmer_attn::mma_m16n8k16<false>(
              s[np * 2 + 0][0], s[np * 2 + 0][1], s[np * 2 + 0][2], s[np * 2 + 0][3],
              a0, a1, a2, a3, b0_lo, b1_lo);
          glimmer_attn::mma_m16n8k16<false>(
              s[np * 2 + 1][0], s[np * 2 + 1][1], s[np * 2 + 1][2], s[np * 2 + 1][3],
              a0, a1, a2, a3, b0_hi, b1_hi);
        }
      }

      const bool full_tile = (k0 + 64 <= q_vt + 1);
      #pragma unroll
      for (int32_t n = 0; n < 8; ++n) {
        const int32_t kp0 = k0 + n * 8 + tid4 * 2;
        const bool v0 = full_tile || (kp0 <= q_vt);
        const bool v1 = full_tile || (kp0 + 1 <= q_vt);
        float c0 = v0 ? fmaf(exp2f(fmaf(s[n][0], scale_log2e, neg_m0_sc)), inv_n0,
                             exp2f(fmaf(s[n][2], scale_log2e, neg_m1_sc)) * inv_n1) : 0.0f;
        float c1 = v1 ? fmaf(exp2f(fmaf(s[n][1], scale_log2e, neg_m0_sc)), inv_n0,
                             exp2f(fmaf(s[n][3], scale_log2e, neg_m1_sc)) * inv_n1) : 0.0f;
        #pragma unroll
        for (int32_t off = 4; off <= 16; off <<= 1) {
          c0 += __shfl_xor_sync(0xFFFFFFFFu, c0, off);
          c1 += __shfl_xor_sync(0xFFFFFFFFu, c1, off);
        }
        if (groupID == 0) {
          s_col[warp][n * 8 + tid4 * 2]     = c0;
          s_col[warp][n * 8 + tid4 * 2 + 1] = c1;
        }
      }
    } else if (groupID == 0) {
      #pragma unroll
      for (int32_t n = 0; n < 8; ++n) {
        s_col[warp][n * 8 + tid4 * 2]     = 0.0f;
        s_col[warp][n * 8 + tid4 * 2 + 1] = 0.0f;
      }
    }
    __syncthreads();

    if (tid < 64) {
      const int32_t vt = k0 + tid;
      if (vt <= max_q_vt) {
        const float w_tot = (s_col[0][tid] + s_col[1][tid]) + (s_col[2][tid] + s_col[3][tid]);
        if (w_tot > 0.0f) {
          if (vt < tail_len) {
            atomicAdd(&d_tail_h2o[vt], w_tot);
          } else {
            atomicAdd(&d_chunk_h2o[vt - tail_len], w_tot);
          }
        }
      }
    }
    __syncthreads();
  }
}

// =============================================================================
// 3. Pack Sealed 64-Token Blocks across ALL 13 Global Layers in 1 Launch!
//    Combines virtual sequence [tail[0..tail_len) || chunk[0..M)] into
//    blocks [0..n_seal-1] starting at logical block `blk_base`.
//    Grid: (n_seal, kHkv, kNumGlobalLayers), Block: 128
// =============================================================================

template <bool IS_KEEPKV, bool HI_IS_KIVI4>
__global__ __launch_bounds__(128, 2)
void k_kivi2_rt_seal_blocks(
    const __nv_bfloat16* __restrict__          d_tail_k,       // [13, 64, 2, 128]
    const __nv_bfloat16* __restrict__          d_tail_v,       // [13, 64, 2, 128]
    const __nv_bfloat16* __restrict__          d_chunk_k,      // [13, M_cap, 2, 128]
    const __nv_bfloat16* __restrict__          d_chunk_v,      // [13, M_cap, 2, 128]
    int32_t                                    tail_len,
    int32_t                                    chunk_cap,
    int32_t                                    blk_base,
    int32_t                                    n_seal,
    const uint8_t* __restrict__                d_blk_tier,     // [max_blk64] (keepkv only)
    const uint32_t* __restrict__               d_blk_phys,     // [max_blk64] (keepkv only)
    Kivi2Block64KV* __restrict__               d_k2_pool,      // [13, cap_k2]
    size_t                                     k2_layer_stride,
    Kivi4Block64KV* __restrict__               d_k4_pool,      // [13, cap_hi] (HI_IS_KIVI4)
    size_t                                     k4_layer_stride,
    glimmer_attn::NVFP4Block16KV* __restrict__ d_nv4_pool,     // [13, cap_hi * 4] (!HI_IS_KIVI4)
    size_t                                     nv4_layer_stride) {
  const int32_t lb    = static_cast<int32_t>(blockIdx.x);
  const int32_t hk    = static_cast<int32_t>(blockIdx.y);
  const int32_t g_idx = static_cast<int32_t>(blockIdx.z);
  const int32_t tid   = static_cast<int32_t>(threadIdx.x);  // 0..127
  if (lb >= n_seal) return;

  const int32_t blk_id = blk_base + lb;
  const int32_t v_base = lb * kBlkTok;  // offset inside [tail || chunk]

  auto load_tok_elem = [&](const __nv_bfloat16* t_buf, const __nv_bfloat16* c_buf,
                           int32_t t_loc, int32_t d) -> float {
    const int32_t vt = v_base + t_loc;
    if (vt < tail_len) {
      const size_t off = ((static_cast<size_t>(g_idx) * kBlkTok + vt) * kHkv + hk) * kHd + d;
      return __bfloat162float(__ldg(t_buf + off));
    }
    const int32_t ct = vt - tail_len;
    const size_t off = ((static_cast<size_t>(g_idx) * chunk_cap + ct) * kHkv + hk) * kHd + d;
    return __bfloat162float(__ldg(c_buf + off));
  };

  if constexpr (IS_KEEPKV) {
    if (d_blk_tier[blk_id] != 0u) {
      const uint32_t phys = d_blk_phys[blk_id];
      if constexpr (HI_IS_KIVI4) {
        Kivi4Block64KV::HeadTile& ht = (d_k4_pool + static_cast<size_t>(g_idx) * k4_layer_stride)[phys].head[hk];
        // K: asymmetric per-channel INT4 across 64 tokens
        float kmin = FLT_MAX, kmax = -FLT_MAX;
        for (int t = 0; t < kBlkTok; ++t) {
          const float v = load_tok_elem(d_tail_k, d_chunk_k, t, tid);
          kmin = fminf(kmin, v);
          kmax = fmaxf(kmax, v);
        }
        const __half h_ksc = __float2half_rn(fmaxf((kmax - kmin) * (1.0f / 15.0f), glimmer_kivi2::kMinFp16Scale));
        const __half h_kzp = __float2half_rn(kmin);
        const float  kinv  = 1.0f / fmaxf(__half2float(h_ksc), glimmer_kivi2::kMinFp16Scale);
        const float  kzp   = __half2float(h_kzp);
        ht.k_scale[tid] = h_ksc;
        ht.k_zp[tid]    = h_kzp;
        #pragma unroll
        for (int sub = 0; sub < kNumSub; ++sub) {
          #pragma unroll
          for (int g = 0; g < 2; ++g) {
            uint32_t w = 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
              const float v = load_tok_elem(d_tail_k, d_chunk_k, sub * kSubTok + g * 8 + i, tid);
              w |= (glimmer_kivi2::kivi4_quant_u4(v, kzp, kinv) << (4 * i));
            }
            ht.k_q[sub][g][tid] = w;
          }
        }
        // V: asymmetric per-token, 64-elem hd-group INT4
        const int t_loc = tid >> 1;
        const int grp   = tid & 1;
        const int d_off = grp * 64;
        float vmin = FLT_MAX, vmax = -FLT_MAX;
        for (int j = 0; j < 64; ++j) {
          const float v = load_tok_elem(d_tail_v, d_chunk_v, t_loc, d_off + j);
          vmin = fminf(vmin, v);
          vmax = fmaxf(vmax, v);
        }
        const __half h_vsc = __float2half_rn(fmaxf((vmax - vmin) * (1.0f / 15.0f), glimmer_kivi2::kMinFp16Scale));
        const __half h_vzp = __float2half_rn(vmin);
        const float  vinv  = 1.0f / fmaxf(__half2float(h_vsc), glimmer_kivi2::kMinFp16Scale);
        const float  vzp   = __half2float(h_vzp);
        ht.v_scale[t_loc][grp] = h_vsc;
        ht.v_zp[t_loc][grp]    = h_vzp;
        #pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
          uint32_t w = 0u;
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float v = load_tok_elem(d_tail_v, d_chunk_v, t_loc, d_off + wi * 8 + i);
            w |= (glimmer_kivi2::kivi4_quant_u4(v, vzp, vinv) << (4 * i));
          }
          ht.v_q[t_loc][grp * 8 + wi] = w;
        }
        return;
      } else {
        // Legacy 4 x NVFP4Block16KV
        glimmer_attn::NVFP4Block16KV* dst_b = d_nv4_pool + static_cast<size_t>(g_idx) * nv4_layer_stride + static_cast<size_t>(phys) * 4u;
        const int32_t t_loc = tid & 63;
        const bool    is_v  = (tid >= 64);
        const __nv_bfloat16* src = is_v ? d_tail_v : d_tail_k;
        const __nv_bfloat16* csrc = is_v ? d_chunk_v : d_chunk_k;
        auto& ht = dst_b[t_loc >> 4].head[hk];
        const int32_t r = t_loc & 15;
        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
        #pragma unroll 1
        #else
        #pragma unroll
        #endif
        for (int32_t g16 = 0; g16 < 8; ++g16) {
          float vals[16];
          #pragma unroll
          for (int32_t i = 0; i < 16; ++i) vals[i] = load_tok_elem(src, csrc, t_loc, g16 * 16 + i);
          uint2 q_blk;
          uint8_t sc_blk;
          glimmer_attn::quant_block16_nvfp4<false>(vals, 1.0f, q_blk, sc_blk);
          uint32_t* qdst = reinterpret_cast<uint32_t*>(is_v ? &ht.v_q[r][g16 * 8] : &ht.k_q[r][g16 * 8]);
          qdst[0] = q_blk.x;
          qdst[1] = q_blk.y;
          (is_v ? ht.v_sc[r] : ht.k_sc[r])[g16] = sc_blk;
        }
        return;
      }
    }
  }

  const uint32_t phys = IS_KEEPKV ? d_blk_phys[blk_id] : static_cast<uint32_t>(blk_id);
  Kivi2Block64KV::HeadTile& ht = (d_k2_pool + static_cast<size_t>(g_idx) * k2_layer_stride)[phys].head[hk];

  // K: per-channel across 64 tokens
  float kmin = FLT_MAX, kmax = -FLT_MAX;
  for (int t = 0; t < kBlkTok; ++t) {
    const float v = load_tok_elem(d_tail_k, d_chunk_k, t, tid);
    kmin = fminf(kmin, v);
    kmax = fmaxf(kmax, v);
  }
  const __half h_ksc = __float2half_rn(fmaxf((kmax - kmin) * (1.0f / 3.0f), glimmer_kivi2::kMinFp16Scale));
  const __half h_kzp = __float2half_rn(kmin);
  const float  kinv  = 1.0f / fmaxf(__half2float(h_ksc), glimmer_kivi2::kMinFp16Scale);
  const float  kzp   = __half2float(h_kzp);
  ht.k_scale[tid] = h_ksc;
  ht.k_zp[tid]    = h_kzp;
  #pragma unroll 1
  for (int sub = 0; sub < kNumSub; ++sub) {
    uint32_t w = 0u;
    #pragma unroll 1
    for (int i = 0; i < kSubTok; ++i) {
      const float v = load_tok_elem(d_tail_k, d_chunk_k, sub * kSubTok + i, tid);
      w |= (glimmer_kivi2::kivi2_quant_u2(v, kzp, kinv) << (2 * i));
    }
    ht.k_q[sub][tid] = w;
  }

  // V: per-token, 64-elem hd-group
  const int t_loc = tid >> 1;
  const int grp   = tid & 1;
  const int d_off = grp * 64;
  float vmin = FLT_MAX, vmax = -FLT_MAX;
  for (int j = 0; j < 64; ++j) {
    const float v = load_tok_elem(d_tail_v, d_chunk_v, t_loc, d_off + j);
    vmin = fminf(vmin, v);
    vmax = fmaxf(vmax, v);
  }
  const __half h_vsc = __float2half_rn(fmaxf((vmax - vmin) * (1.0f / 3.0f), glimmer_kivi2::kMinFp16Scale));
  const __half h_vzp = __float2half_rn(vmin);
  const float  vinv  = 1.0f / fmaxf(__half2float(h_vsc), glimmer_kivi2::kMinFp16Scale);
  const float  vzp   = __half2float(h_vzp);
  ht.v_scale[t_loc][grp] = h_vsc;
  ht.v_zp[t_loc][grp]    = h_vzp;
  #pragma unroll 1
  for (int wi = 0; wi < 4; ++wi) {
    uint32_t w = 0u;
    #pragma unroll 1
    for (int i = 0; i < 16; ++i) {
      const float v = load_tok_elem(d_tail_v, d_chunk_v, t_loc, d_off + wi * 16 + i);
      w |= (glimmer_kivi2::kivi2_quant_u2(v, vzp, vinv) << (2 * i));
    }
    ht.v_q[t_loc][grp * 4 + wi] = w;
  }
}

// Shift remaining tail tokens from [tail || chunk] into d_tail_k/v [0..new_tail)
// Grid: (kNumGlobalLayers, kHkv), Block: 128
__global__ __launch_bounds__(128, 4)
void k_kivi2_rt_update_tail(
    __nv_bfloat16* __restrict__       d_tail_k,
    __nv_bfloat16* __restrict__       d_tail_v,
    const __nv_bfloat16* __restrict__ d_chunk_k,
    const __nv_bfloat16* __restrict__ d_chunk_v,
    int32_t                           old_tail,
    int32_t                           M,
    int32_t                           chunk_cap,
    int32_t                           n_seal,
    int32_t                           new_tail) {
  const int32_t g_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t hk    = static_cast<int32_t>(blockIdx.y);
  const int32_t d     = static_cast<int32_t>(threadIdx.x);
  const int32_t start = n_seal * kBlkTok;
  // Copy left-to-right only when start > 0 (so source vt >= t is always non-overlapping backwards?
  // Wait: vt = start + t >= t always when reading tail, safe since n_seal >= 1 -> start >= 64 > new_tail!)
  if (n_seal == 0) {
    // Pure append: write chunk[0..M) into tail[old_tail..old_tail+M)
    for (int32_t c = 0; c < M; ++c) {
      const size_t src = ((static_cast<size_t>(g_idx) * chunk_cap + c) * kHkv + hk) * kHd + d;
      const size_t dst = ((static_cast<size_t>(g_idx) * kBlkTok + old_tail + c) * kHkv + hk) * kHd + d;
      d_tail_k[dst] = d_chunk_k[src];
      d_tail_v[dst] = d_chunk_v[src];
    }
    return;
  }
  for (int32_t t = 0; t < new_tail; ++t) {
    const int32_t vt = start + t;
    const size_t dst = ((static_cast<size_t>(g_idx) * kBlkTok + t) * kHkv + hk) * kHd + d;
    if (vt < old_tail) {
      const size_t src = ((static_cast<size_t>(g_idx) * kBlkTok + vt) * kHkv + hk) * kHd + d;
      d_tail_k[dst] = d_tail_k[src];
      d_tail_v[dst] = d_tail_v[src];
    } else {
      const int32_t ct = vt - old_tail;
      const size_t src = ((static_cast<size_t>(g_idx) * chunk_cap + ct) * kHkv + hk) * kHd + d;
      d_tail_k[dst] = d_chunk_k[src];
      d_tail_v[dst] = d_chunk_v[src];
    }
  }
}

// Append 1 token from d_chunk_k/v[0] (+ optional d_chunk_vel[0]) into d_tail[*][(*d_pos0)&63]
// When d_tail_h2o != nullptr, clears the NEXT slot's H2O accumulator so the next M=1 step starts clean.
// 100% CUDA Graph safe for M=1 decode steps where ((*d_pos0) & 63) < 63!
__global__ __launch_bounds__(128, 4)
void k_kivi2_rt_append_tail_m1(
    __nv_bfloat16* __restrict__       d_tail_k,
    __nv_bfloat16* __restrict__       d_tail_v,
    const __nv_bfloat16* __restrict__ d_chunk_k,
    const __nv_bfloat16* __restrict__ d_chunk_v,
    float* __restrict__               d_tail_vel,
    const float* __restrict__         d_chunk_vel,
    float* __restrict__               d_tail_h2o,
    int32_t                           chunk_cap,
    const int32_t* __restrict__       d_pos0) {
  const int32_t g_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t hk    = static_cast<int32_t>(blockIdx.y);
  const int32_t d     = static_cast<int32_t>(threadIdx.x);
  const int32_t pos0  = *d_pos0;
  const int32_t t_dst = pos0 & (kBlkTok - 1);
  const size_t  src   = (static_cast<size_t>(g_idx) * chunk_cap * kHkv + hk) * kHd + d;
  const size_t  dst   = ((static_cast<size_t>(g_idx) * kBlkTok + t_dst) * kHkv + hk) * kHd + d;
  d_tail_k[dst] = d_chunk_k[src];
  d_tail_v[dst] = d_chunk_v[src];
  if (g_idx == 0 && hk == 0 && d == 0) {
    if (d_tail_vel != nullptr && d_chunk_vel != nullptr) {
      d_tail_vel[t_dst] = d_chunk_vel[0];
    }
    if (d_tail_h2o != nullptr) {
      const int32_t next_t = (pos0 + 1) & (kBlkTok - 1);
      if (next_t != 0) d_tail_h2o[next_t] = 0.0f;
    }
  }
}

// =============================================================================
// 4. Shared Helper: Unpack 16-tok NVFP4 Sub-Block or KIVI-2 Sub-Block to FP16 SMEM
// =============================================================================

__device__ __forceinline__ void rt_warp_unpack_nvfp4_16_to_smem(
    uint16_t s_K[16][kHd + 8],
    uint16_t s_V[16][kHd + 8],
    const glimmer_attn::NVFP4Block16KV::HeadTile& ht,
    int32_t lane) {
  #pragma unroll
  for (int32_t iter = 0; iter < 2; ++iter) {
    const int32_t r = lane >> 1;
    const int32_t blk_pair = (lane & 1) + iter * 2;
    uint4* dst_k = reinterpret_cast<uint4*>(&s_K[r][blk_pair * 32]);
    uint4* dst_v = reinterpret_cast<uint4*>(&s_V[r][blk_pair * 32]);
    const uint4 kq = __ldg(reinterpret_cast<const uint4*>(ht.k_q[r]) + blk_pair);
    const uint16_t ksc = __ldg(reinterpret_cast<const uint16_t*>(ht.k_sc[r]) + blk_pair);
    const __half2 ksp = glimmer_attn::ue4m3x2_to_half2(ksc);
    __half2 klo[8], khi[8];
    glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(kq.x, kq.y), __low2half2(ksp), klo);
    glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(kq.z, kq.w), __high2half2(ksp), khi);
    dst_k[0] = *reinterpret_cast<const uint4*>(&klo[0]);
    dst_k[1] = *reinterpret_cast<const uint4*>(&klo[4]);
    dst_k[2] = *reinterpret_cast<const uint4*>(&khi[0]);
    dst_k[3] = *reinterpret_cast<const uint4*>(&khi[4]);

    const uint4 vq = __ldg(reinterpret_cast<const uint4*>(ht.v_q[r]) + blk_pair);
    const uint16_t vsc = __ldg(reinterpret_cast<const uint16_t*>(ht.v_sc[r]) + blk_pair);
    const __half2 vsp = glimmer_attn::ue4m3x2_to_half2(vsc);
    __half2 vlo[8], vhi[8];
    glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(vq.x, vq.y), __low2half2(vsp), vlo);
    glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(vq.z, vq.w), __high2half2(vsp), vhi);
    dst_v[0] = *reinterpret_cast<const uint4*>(&vlo[0]);
    dst_v[1] = *reinterpret_cast<const uint4*>(&vlo[4]);
    dst_v[2] = *reinterpret_cast<const uint4*>(&vhi[0]);
    dst_v[3] = *reinterpret_cast<const uint4*>(&vhi[4]);
  }
}

__device__ __forceinline__ void rt_warp_unpack_bf16_16_to_smem(
    uint16_t s_K[16][kHd + 8],
    uint16_t s_V[16][kHd + 8],
    const __nv_bfloat16* __restrict__ src_k,
    const __nv_bfloat16* __restrict__ src_v,
    int32_t valid_toks,
    int32_t lane) {
  #pragma unroll
  for (int32_t iter = 0; iter < 4; ++iter) {
    const int32_t idx = lane + iter * 32;  // 0..127 -> 16 toks x 8 chunks of 16 elems
    const int32_t r = idx >> 3;
    const int32_t c = idx & 7;
    uint4* dst_k = reinterpret_cast<uint4*>(&s_K[r][c * 16]);
    uint4* dst_v = reinterpret_cast<uint4*>(&s_V[r][c * 16]);
    if (r < valid_toks) {
      const uint4* sk = reinterpret_cast<const uint4*>(src_k + static_cast<size_t>(r) * kHkv * kHd + c * 16);
      const uint4* sv = reinterpret_cast<const uint4*>(src_v + static_cast<size_t>(r) * kHkv * kHd + c * 16);
      #pragma unroll
      for (int32_t j = 0; j < 2; ++j) {
        const uint4 kv = __ldg(sk + j);
        const uint4 vv = __ldg(sv + j);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
        __half2 kh[4], vh[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          kh[p] = glimmer_attn::bf16x2_to_f16x2_clamped(kb[p]);
          vh[p] = glimmer_attn::bf16x2_to_f16x2_clamped(vb[p]);
        }
        dst_k[j] = *reinterpret_cast<const uint4*>(kh);
        dst_v[j] = *reinterpret_cast<const uint4*>(vh);
      }
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      dst_k[0] = z; dst_k[1] = z; dst_v[0] = z; dst_v[1] = z;
    }
  }
}

// =============================================================================
// 5. M=1 Decode TC Split-K Kernel (KIVI-2 & keepkv 20/80, 0B spills!)
//    Grid: (n_splits, kHkv), Block: 128 (4 warps x 16 tok per 64-tok block!)
// =============================================================================

__device__ __forceinline__ void rt_add_prov_bias_pair(
    float&                      s_h0,
    float&                      s_h1,
    int32_t                     kv_pos,
    const float* __restrict__   b0_p,
    const float* __restrict__   b1_p,
    const uint8_t* __restrict__ d_kv_prov,
    int32_t                     prov_n_tags,
    int32_t                     prov_max_ctx,
    float                       bias_scale) {
  if (kv_pos >= 0 && kv_pos < prov_max_ctx) {
    const uint8_t tg = __ldg(d_kv_prov + kv_pos);
    if (tg < static_cast<uint8_t>(prov_n_tags)) {
      s_h0 = fmaf(__ldg(b0_p + tg), bias_scale, s_h0);
      s_h1 = fmaf(__ldg(b1_p + tg), bias_scale, s_h1);
    }
  }
}

template <bool IS_KEEPKV, bool HI_IS_KIVI4, bool SPARSE = false>
__global__ void __launch_bounds__(128, 2)
k_kivi2_rt_attn_decode_splitk(
    const __nv_bfloat16* __restrict__          d_q,
    const Kivi2Block64KV* __restrict__         d_k2_layer,
    const Kivi4Block64KV* __restrict__         d_k4_layer,
    const glimmer_attn::NVFP4Block16KV* __restrict__ d_nv4_layer,
    const uint8_t* __restrict__                d_blk_tier,
    const uint32_t* __restrict__               d_blk_phys,
    float* __restrict__                        d_part_m,
    float* __restrict__                        d_part_l,
    float* __restrict__                        d_part_o,
    const int32_t* __restrict__                d_pos0,
    int32_t                                    n_sealed_blk_host,
    int32_t                                    n_splits,
    float                                      attn_scale,
    const uint32_t* __restrict__               d_sel_64 = nullptr,
    const int32_t* __restrict__                d_cnt_64 = nullptr,
    int32_t                                    cap64 = 0,
    const float* __restrict__                  d_prov_layer_bias = nullptr,
    const uint8_t* __restrict__                d_kv_prov = nullptr,
    int32_t                                    prov_n_tags = 0,
    int32_t                                    prov_max_ctx = 0) {
  const int32_t sp      = blockIdx.x;
  const int32_t h_kv    = blockIdx.y;
  const int32_t tid     = threadIdx.x;
  const int32_t warp    = tid >> 5;
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid4    = lane & 3;

  const int32_t n_sealed_blk = (d_pos0 != nullptr) ? ((*d_pos0) >> 6) : n_sealed_blk_host;
  const int32_t raw_c64 = (SPARSE && d_cnt_64 != nullptr && d_sel_64 != nullptr) ? __ldg(d_cnt_64 + h_kv) : -1;
  const bool    use_sp  = SPARSE && (raw_c64 >= 0);
  const int32_t n_it    = use_sp ? min(raw_c64, cap64) : n_sealed_blk;
  const uint32_t* sel_row = use_sp ? (d_sel_64 + static_cast<size_t>(h_kv) * cap64) : nullptr;
  const int32_t blks_per_split = (n_it + n_splits - 1) / n_splits;
  const int32_t b_beg = (n_it > 0) ? (sp * blks_per_split) : 0;
  const int32_t b_end = (n_it > 0) ? min(n_it, b_beg + blks_per_split) : 0;
  if (b_beg >= b_end) {
    if (warp == 0 && tid4 == 0) {
      const int32_t h0 = h_kv * kGqaRatio + groupID;
      d_part_m[static_cast<int64_t>(h0) * n_splits + sp] = -1.0e30f;
      d_part_l[static_cast<int64_t>(h0) * n_splits + sp] = 0.0f;
      d_part_m[static_cast<int64_t>(h0 + 8) * n_splits + sp] = -1.0e30f;
      d_part_l[static_cast<int64_t>(h0 + 8) * n_splits + sp] = 0.0f;
    }
    return;
  }

  static constexpr int32_t kStride = kHd + 8;
  __shared__ uint16_t s_Q[kGqaRatio][kStride];
  __shared__ union {
    struct { uint16_t K[4][16][kStride]; uint16_t V[4][16][kStride]; } kv;
    struct { float o[4][kGqaRatio][kHd]; float m[4][kGqaRatio]; float l[4][kGqaRatio]; } red;
  } sm;

  const __nv_bfloat16* q_tok = d_q + static_cast<int64_t>(h_kv * kGqaRatio) * kHd;
  #pragma unroll
  for (int32_t iter = 0; iter < 2; ++iter) {
    const int32_t idx8 = tid + iter * 128;
    const int32_t g = idx8 >> 4;
    const int32_t c = idx8 & 15;
    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_tok + g * kHd + c * 8));
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    __half2 qh[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) qh[k] = glimmer_attn::bf16x2_to_f16x2_clamped(qb[k]);
    *reinterpret_cast<uint4*>(&s_Q[g][c * 8]) = *reinterpret_cast<const uint4*>(qh);
  }
  __syncthreads();

  const float scale_log2e = attn_scale * kLog2E;
  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;
  float o[16][4];
  #pragma unroll
  for (int j = 0; j < 16; ++j) { o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f; }

  for (int32_t idx = b_beg; idx < b_end; ++idx) {
    const int32_t blk = use_sp ? static_cast<int32_t>(__ldg(sel_row + idx)) : idx;
    if (use_sp && (blk < 0 || blk >= n_sealed_blk)) continue;
    if constexpr (IS_KEEPKV) {
      const uint8_t tier = __ldg(&d_blk_tier[blk]);
      const uint32_t phys = __ldg(&d_blk_phys[blk]);
      if (tier != 0u) {
        if constexpr (HI_IS_KIVI4) {
          const auto& ht = d_k4_layer[phys].head[h_kv];
          glimmer_kivi2::kivi4_warp_unpack_k16_to_smem(sm.kv.K[warp], ht, warp, lane);
          glimmer_kivi2::kivi4_warp_unpack_v16_to_smem(sm.kv.V[warp], ht, warp, lane);
        } else {
          rt_warp_unpack_nvfp4_16_to_smem(
              sm.kv.K[warp], sm.kv.V[warp],
              d_nv4_layer[static_cast<size_t>(phys) * 4u + warp].head[h_kv], lane);
        }
      } else {
        const auto& ht = d_k2_layer[phys].head[h_kv];
        glimmer_kivi2::kivi2_warp_unpack_k16_to_smem(sm.kv.K[warp], ht, warp, lane);
        glimmer_kivi2::kivi2_warp_unpack_v16_to_smem(sm.kv.V[warp], ht, warp, lane);
      }
    } else {
      const auto& ht = d_k2_layer[blk].head[h_kv];
      glimmer_kivi2::kivi2_warp_unpack_k16_to_smem(sm.kv.K[warp], ht, warp, lane);
      glimmer_kivi2::kivi2_warp_unpack_v16_to_smem(sm.kv.V[warp], ht, warp, lane);
    }
    __syncwarp();

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    #pragma unroll
    for (int32_t k_off = 0; k_off < kHd; k_off += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID    ][k_off + tid4 * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID + 8][k_off + tid4 * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID    ][k_off + 8 + tid4 * 2]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID + 8][k_off + 8 + tid4 * 2]);
      const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&sm.kv.K[warp][groupID    ][k_off + tid4 * 2]);
      const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&sm.kv.K[warp][groupID    ][k_off + 8 + tid4 * 2]);
      glimmer_attn::mma_m16n8k16<true>(s0, s1, s2, s3, a0, a1, a2, a3, b0_lo, b1_lo);
      const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&sm.kv.K[warp][groupID + 8][k_off + tid4 * 2]);
      const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&sm.kv.K[warp][groupID + 8][k_off + 8 + tid4 * 2]);
      glimmer_attn::mma_m16n8k16<true>(s4, s5, s6, s7, a0, a1, a2, a3, b0_hi, b1_hi);
    }
    s0 *= scale_log2e; s1 *= scale_log2e; s2 *= scale_log2e; s3 *= scale_log2e;
    s4 *= scale_log2e; s5 *= scale_log2e; s6 *= scale_log2e; s7 *= scale_log2e;
    if (d_prov_layer_bias != nullptr && d_kv_prov != nullptr &&
        (prov_n_tags == 5 || prov_n_tags == 6)) {
      const int32_t h0_p = h_kv * kGqaRatio + groupID;
      const float* b0_p = d_prov_layer_bias + static_cast<int64_t>(h0_p) * prov_n_tags;
      const float* b1_p = d_prov_layer_bias + static_cast<int64_t>(h0_p + 8) * prov_n_tags;
      const int32_t kp0 = (blk << 6) + (warp << 4) + tid4 * 2;
      rt_add_prov_bias_pair(s0, s2, kp0,     b0_p, b1_p, d_kv_prov, prov_n_tags, prov_max_ctx, kLog2E);
      rt_add_prov_bias_pair(s1, s3, kp0 + 1, b0_p, b1_p, d_kv_prov, prov_n_tags, prov_max_ctx, kLog2E);
      rt_add_prov_bias_pair(s4, s6, kp0 + 8, b0_p, b1_p, d_kv_prov, prov_n_tags, prov_max_ctx, kLog2E);
      rt_add_prov_bias_pair(s5, s7, kp0 + 9, b0_p, b1_p, d_kv_prov, prov_n_tags, prov_max_ctx, kLog2E);
    }

    float mt0 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
    float mt1 = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));
    const float m0_new = fmaxf(m0, mt0), m1_new = fmaxf(m1, mt1);
    const float al0 = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
    const float al1 = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;
    const float p0 = exp2f(s0 - m0_new), p1 = exp2f(s1 - m0_new);
    const float p4 = exp2f(s4 - m0_new), p5 = exp2f(s5 - m0_new);
    const float p2 = exp2f(s2 - m1_new), p3 = exp2f(s3 - m1_new);
    const float p6 = exp2f(s6 - m1_new), p7 = exp2f(s7 - m1_new);
    float lt0 = (p0 + p1) + (p4 + p5);
    lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1); lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
    float lt1 = (p2 + p3) + (p6 + p7);
    lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1); lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
    l0 = l0 * al0 + lt0; l1 = l1 * al1 + lt1; m0 = m0_new; m1 = m1_new;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      o[j][0] *= al0; o[j][1] *= al0; o[j][2] *= al1; o[j][3] *= al1;
    }
    const uint32_t pa0 = glimmer_attn::pack_16x2_u32<true>(p0, p1);
    const uint32_t pa1 = glimmer_attn::pack_16x2_u32<true>(p2, p3);
    const uint32_t pa2 = glimmer_attn::pack_16x2_u32<true>(p4, p5);
    const uint32_t pa3 = glimmer_attn::pack_16x2_u32<true>(p6, p7);
    #pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
      uint32_t bv0, bv1;
      glimmer_attn::ldmatrix_x2_trans(bv0, bv1, &sm.kv.V[warp][lane & 15][j * 8]);
      glimmer_attn::mma_m16n8k16<true>(o[j][0], o[j][1], o[j][2], o[j][3], pa0, pa1, pa2, pa3, bv0, bv1);
    }
    __syncwarp();
  }

  __syncthreads();
  if (tid4 == 0) {
    sm.red.m[warp][groupID] = m0; sm.red.l[warp][groupID] = l0;
    sm.red.m[warp][groupID + 8] = m1; sm.red.l[warp][groupID + 8] = l1;
  }
  #pragma unroll
  for (int32_t j = 0; j < 16; ++j) {
    const int32_t d = j * 8 + tid4 * 2;
    *reinterpret_cast<float2*>(&sm.red.o[warp][groupID    ][d]) = make_float2(o[j][0], o[j][1]);
    *reinterpret_cast<float2*>(&sm.red.o[warp][groupID + 8][d]) = make_float2(o[j][2], o[j][3]);
  }
  __syncthreads();

  for (int32_t g = 0; g < kGqaRatio; ++g) {
    float ma = -1.0e30f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) if (sm.red.l[w][g] > 0.0f) ma = fmaxf(ma, sm.red.m[w][g]);
    float la = 0.0f, oa = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float lw = sm.red.l[w][g];
      if (lw > 0.0f) {
        const float fac = exp2f(sm.red.m[w][g] - ma);
        la += lw * fac;
        oa = fmaf(sm.red.o[w][g][tid], fac, oa);
      }
    }
    const int32_t h = h_kv * kGqaRatio + g;
    const int64_t idx = static_cast<int64_t>(h) * n_splits + sp;
    if (tid == 0) { d_part_m[idx] = ma; d_part_l[idx] = la; }
    d_part_o[idx * kHd + tid] = oa;
  }
}

// Merge sealed Split-K partials + exact BF16 tail[0..tail_len) + chunk[0] (M=1) + sigmoid gate!
// Grid: (kHq), Block: 128 (1 thread per dim d=0..127)
// Single-warp (32 threads) barrier-free tail + Split-K merge + gate + inline H2O.
// Eliminates up to 128 CTA barriers/head (1,664/tok across 13 global layers!).
__global__ __launch_bounds__(32, 4)
void k_kivi2_rt_reduce_tail_gate(
    const float* __restrict__         d_part_m,
    const float* __restrict__         d_part_l,
    const float* __restrict__         d_part_o,
    const __nv_bfloat16* __restrict__ d_q,          // [kHq, 128]
    const __nv_bfloat16* __restrict__ d_tail_k,     // [64, kHkv, 128]
    const __nv_bfloat16* __restrict__ d_tail_v,     // [64, kHkv, 128]
    const __nv_bfloat16* __restrict__ d_cur_k,      // [kHkv, 128]
    const __nv_bfloat16* __restrict__ d_cur_v,      // [kHkv, 128]
    const __nv_bfloat16* __restrict__ d_gate,       // [kHq, 128]
    __nv_bfloat16* __restrict__       d_attn_out,   // [kHq, 128]
    __half* __restrict__              d_pre_f16,    // optional [kHq, 128]
    float* __restrict__               d_tail_h2o,   // optional [64] (causal H2O accumulate)
    int32_t                           n_splits,
    const int32_t* __restrict__       d_pos0,
    int32_t                           tail_len_host,
    float                             attn_scale,
    int32_t                           tail_base_pos_host = 0,
    const float* __restrict__         d_prov_layer_bias = nullptr,
    const uint8_t* __restrict__       d_kv_prov = nullptr,
    int32_t                           prov_n_tags = 0,
    int32_t                           prov_max_ctx = 0) {
  const int32_t h        = static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv     = h / kGqaRatio;
  const int32_t lane     = static_cast<int32_t>(threadIdx.x);  // 0..31
  const int32_t d0       = lane * 4;                           // 4 dims/lane (8B BF16 / 16B float4)
  const int32_t tail_len = (d_pos0 != nullptr) ? ((*d_pos0) & (kBlkTok - 1)) : tail_len_host;
  const int32_t tail_base_pos =
      (d_pos0 != nullptr) ? ((*d_pos0) & ~(kBlkTok - 1)) : tail_base_pos_host;

  float ma = -1.0e30f;
  float la = 0.0f;
  float oa0 = 0.0f, oa1 = 0.0f, oa2 = 0.0f, oa3 = 0.0f;
  const int64_t base = static_cast<int64_t>(h) * n_splits;
  for (int32_t s = 0; s < n_splits; ++s) {
    const float ls = __ldg(&d_part_l[base + s]);
    if (ls > 0.0f) {
      const float ms = __ldg(&d_part_m[base + s]);
      const float m_new = fmaxf(ma, ms);
      const float w_old = (la > 0.0f) ? exp2f(ma - m_new) : 0.0f;
      const float w_new = exp2f(ms - m_new);
      const float4 ov = *reinterpret_cast<const float4*>(&d_part_o[(base + s) * kHd + d0]);
      la  = la * w_old + ls * w_new;
      oa0 = fmaf(ov.x, w_new, oa0 * w_old);
      oa1 = fmaf(ov.y, w_new, oa1 * w_old);
      oa2 = fmaf(ov.z, w_new, oa2 * w_old);
      oa3 = fmaf(ov.w, w_new, oa3 * w_old);
      ma  = m_new;
    }
  }

  // Exact barrier-free warp online softmax over tail[0..tail_len) + current token.
  const float q_scale = attn_scale * kLog2E;
  const uint2 qv = __ldg(reinterpret_cast<const uint2*>(d_q + h * kHd + d0));
  const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
  const float2 qf0 = __bfloat1622float2(qb[0]);
  const float2 qf1 = __bfloat1622float2(qb[1]);
  const float q0 = qf0.x * q_scale, q1 = qf0.y * q_scale;
  const float q2 = qf1.x * q_scale, q3 = qf1.y * q_scale;

  __shared__ float s_sc[kBlkTok];
  const int32_t n_ext = tail_len + 1;
  for (int32_t t = 0; t < n_ext; ++t) {
    const __nv_bfloat16* k_row = (t < tail_len)
        ? (d_tail_k + (static_cast<size_t>(t) * kHkv + h_kv) * kHd + d0)
        : (d_cur_k + static_cast<size_t>(h_kv) * kHd + d0);
    const __nv_bfloat16* v_row = (t < tail_len)
        ? (d_tail_v + (static_cast<size_t>(t) * kHkv + h_kv) * kHd + d0)
        : (d_cur_v + static_cast<size_t>(h_kv) * kHd + d0);
    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_row));
    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
    const float2 kf0 = __bfloat1622float2(kb[0]);
    const float2 kf1 = __bfloat1622float2(kb[1]);
    float sc = (q0 * kf0.x + q1 * kf0.y) + (q2 * kf1.x + q3 * kf1.y);
    sc = glimmer_attn::warp_reduce_sum(sc);
    if (d_prov_layer_bias != nullptr && d_kv_prov != nullptr &&
        (prov_n_tags == 5 || prov_n_tags == 6)) {
      const int32_t kv_pos = tail_base_pos + t;
      if (kv_pos >= 0 && kv_pos < prov_max_ctx) {
        const uint8_t tg = __ldg(d_kv_prov + kv_pos);
        if (tg < static_cast<uint8_t>(prov_n_tags)) {
          sc = fmaf(__ldg(d_prov_layer_bias + static_cast<int64_t>(h) * prov_n_tags + tg), kLog2E, sc);
        }
      }
    }
    if (d_tail_h2o != nullptr && lane == 0) s_sc[t] = sc;
    const float m_new = fmaxf(ma, sc);
    const float w_old = (la > 0.0f) ? exp2f(ma - m_new) : 0.0f;
    const float p = exp2f(sc - m_new);
    const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v_row));
    const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
    const float2 vf0 = __bfloat1622float2(vb[0]);
    const float2 vf1 = __bfloat1622float2(vb[1]);
    la  = la * w_old + p;
    oa0 = fmaf(p, vf0.x, oa0 * w_old);
    oa1 = fmaf(p, vf0.y, oa1 * w_old);
    oa2 = fmaf(p, vf1.x, oa2 * w_old);
    oa3 = fmaf(p, vf1.y, oa3 * w_old);
    ma  = m_new;
  }
  if (d_tail_h2o != nullptr && lane == 0 && la > 0.0f) {
    const float inv_norm = 1.0f / (la * static_cast<float>(kHq));
    for (int32_t t = 0; t < n_ext; ++t) {
      atomicAdd(&d_tail_h2o[t], exp2f(s_sc[t] - ma) * inv_norm);
    }
  }

  const float inv_la = (la > 0.0f) ? (1.0f / la) : 0.0f;
  const uint2 gv = __ldg(reinterpret_cast<const uint2*>(d_gate + h * kHd + d0));
  const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
  const float2 gf0 = __bfloat1622float2(gb[0]);
  const float2 gf1 = __bfloat1622float2(gb[1]);
  const __nv_bfloat162 o0 = __floats2bfloat162_rn(
      (oa0 * inv_la) * glimmer_attn::fast_sigmoid(gf0.x),
      (oa1 * inv_la) * glimmer_attn::fast_sigmoid(gf0.y));
  const __nv_bfloat162 o1 = __floats2bfloat162_rn(
      (oa2 * inv_la) * glimmer_attn::fast_sigmoid(gf1.x),
      (oa3 * inv_la) * glimmer_attn::fast_sigmoid(gf1.y));
  __nv_bfloat162* out_p = reinterpret_cast<__nv_bfloat162*>(d_attn_out + h * kHd + d0);
  out_p[0] = o0;
  out_p[1] = o1;
  if (d_pre_f16 != nullptr) {
    __half2* f16_p = reinterpret_cast<__half2*>(d_pre_f16 + h * kHd + d0);
    f16_p[0] = glimmer_attn::bf16x2_to_f16x2_clamped(o0);
    f16_p[1] = glimmer_attn::bf16x2_to_f16x2_clamped(o1);
  }
}

// =============================================================================
// 6. M >= 1 Prefill / Verify Tensor Core FlashAttention (4-8 Q Warps sharing KV!)
//    Each warp owns 1 Q token x all 16 GQA heads (register-resident Q!).
//    Uses 8.7 KiB SMEM (s_K[16][136] + s_V[16][136]) -> high occupancy, 0B spills!
//    Grid: (ceil(M / 8), kHkv), Block: 256 (8 warps)
// =============================================================================

template <bool IS_KEEPKV, bool HI_IS_KIVI4>
__global__ void __launch_bounds__(256, 1)
k_kivi2_rt_attn_prefill_gqa16(
    const __nv_bfloat16* __restrict__                d_q,         // [M, kHq, 128]
    const __nv_bfloat16* __restrict__                d_gate,      // [M, kQkvGateDim]
    __nv_bfloat16* __restrict__                      d_attn_out,  // [M, kHq, 128]
    __half* __restrict__                             d_pre_f16,   // optional [M, kHq, 128]
    const Kivi2Block64KV* __restrict__               d_k2_layer,
    const Kivi4Block64KV* __restrict__               d_k4_layer,
    const glimmer_attn::NVFP4Block16KV* __restrict__ d_nv4_layer,
    const uint8_t* __restrict__                      d_blk_tier,
    const uint32_t* __restrict__                     d_blk_phys,
    const __nv_bfloat16* __restrict__                d_tail_k,    // [64, kHkv, 128]
    const __nv_bfloat16* __restrict__                d_tail_v,    // [64, kHkv, 128]
    const __nv_bfloat16* __restrict__                d_chunk_k,   // [M, kHkv, 128]
    const __nv_bfloat16* __restrict__                d_chunk_v,   // [M, kHkv, 128]
    int32_t                                          n_sealed_blk,
    int32_t                                          tail_len,
    int32_t                                          M,
    float                                            attn_scale,
    const float* __restrict__                        d_prov_layer_bias = nullptr,
    const uint8_t* __restrict__                      d_kv_prov = nullptr,
    int32_t                                          prov_n_tags = 0,
    int32_t                                          prov_max_ctx = 0) {
  // Reverse CTA order so longest causal rows launch first!
  const int32_t q_tile  = (static_cast<int32_t>(gridDim.x) - 1) - static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv    = static_cast<int32_t>(blockIdx.y);
  const int32_t tid     = static_cast<int32_t>(threadIdx.x);
  const int32_t warp    = tid >> 5;   // 0..7
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid4    = lane & 3;
  const int32_t q_t     = q_tile * 8 + warp;
  const bool    active  = (q_t < M);

  static constexpr int32_t kStride = kHd + 8;
  __shared__ uint16_t s_K[4][16][kStride];
  __shared__ uint16_t s_V[4][16][kStride];

  // Keep Q 100% register-resident (32 regs/thr) -> only 8.7 KiB SMEM!
  uint32_t q_a[8][4];
  if (active) {
    const __nv_bfloat16* q0_ptr = d_q + (static_cast<int64_t>(q_t) * kHq + h_kv * kGqaRatio + groupID) * kHd;
    const __nv_bfloat16* q1_ptr = q0_ptr + 8 * kHd;
    #pragma unroll
    for (int32_t ki = 0; ki < 8; ++ki) {
      const int32_t off = ki * 16 + tid4 * 2;
      const __half2 h0 = glimmer_attn::bf16x2_to_f16x2_clamped(*reinterpret_cast<const __nv_bfloat162*>(q0_ptr + off));
      const __half2 h1 = glimmer_attn::bf16x2_to_f16x2_clamped(*reinterpret_cast<const __nv_bfloat162*>(q1_ptr + off));
      const __half2 h2 = glimmer_attn::bf16x2_to_f16x2_clamped(*reinterpret_cast<const __nv_bfloat162*>(q0_ptr + off + 8));
      const __half2 h3 = glimmer_attn::bf16x2_to_f16x2_clamped(*reinterpret_cast<const __nv_bfloat162*>(q1_ptr + off + 8));
      q_a[ki][0] = *reinterpret_cast<const uint32_t*>(&h0);
      q_a[ki][1] = *reinterpret_cast<const uint32_t*>(&h1);
      q_a[ki][2] = *reinterpret_cast<const uint32_t*>(&h2);
      q_a[ki][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }
  } else {
    #pragma unroll
    for (int32_t ki = 0; ki < 8; ++ki) { q_a[ki][0] = 0u; q_a[ki][1] = 0u; q_a[ki][2] = 0u; q_a[ki][3] = 0u; }
  }

  const float scale_log2e = attn_scale * kLog2E;
  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;
  float o[16][4];
  #pragma unroll
  for (int j = 0; j < 16; ++j) { o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f; }

  auto attend_tile16_idx = [&](int32_t sub_idx, int32_t valid_n, int32_t k0_abs) {
    if (!active || valid_n <= 0) return;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    #pragma unroll
    for (int32_t ki = 0; ki < 8; ++ki) {
      const int32_t k_off = ki * 16;
      const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&s_K[sub_idx][groupID    ][k_off + tid4 * 2]);
      const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&s_K[sub_idx][groupID    ][k_off + 8 + tid4 * 2]);
      glimmer_attn::mma_m16n8k16<true>(s0, s1, s2, s3, q_a[ki][0], q_a[ki][1], q_a[ki][2], q_a[ki][3], b0_lo, b1_lo);
      const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&s_K[sub_idx][groupID + 8][k_off + tid4 * 2]);
      const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&s_K[sub_idx][groupID + 8][k_off + 8 + tid4 * 2]);
      glimmer_attn::mma_m16n8k16<true>(s4, s5, s6, s7, q_a[ki][0], q_a[ki][1], q_a[ki][2], q_a[ki][3], b0_hi, b1_hi);
    }
    const int32_t kp0 = tid4 * 2;
    const bool v0 = (kp0 < valid_n), v1 = (kp0 + 1 < valid_n), v4 = (kp0 + 8 < valid_n), v5 = (kp0 + 9 < valid_n);
    s0 = v0 ? (s0 * scale_log2e) : -1.0e30f; s1 = v1 ? (s1 * scale_log2e) : -1.0e30f;
    s2 = v0 ? (s2 * scale_log2e) : -1.0e30f; s3 = v1 ? (s3 * scale_log2e) : -1.0e30f;
    s4 = v4 ? (s4 * scale_log2e) : -1.0e30f; s5 = v5 ? (s5 * scale_log2e) : -1.0e30f;
    s6 = v4 ? (s6 * scale_log2e) : -1.0e30f; s7 = v5 ? (s7 * scale_log2e) : -1.0e30f;
    if (d_prov_layer_bias != nullptr && d_kv_prov != nullptr &&
        (prov_n_tags == 5 || prov_n_tags == 6)) {
      const int32_t h0_p = h_kv * kGqaRatio + groupID;
      const float* b0_p = d_prov_layer_bias + static_cast<int64_t>(h0_p) * prov_n_tags;
      const float* b1_p = d_prov_layer_bias + static_cast<int64_t>(h0_p + 8) * prov_n_tags;
      if (v0) rt_add_prov_bias_pair(s0, s2, k0_abs + kp0,     b0_p, b1_p, d_kv_prov, prov_n_tags, prov_max_ctx, kLog2E);
      if (v1) rt_add_prov_bias_pair(s1, s3, k0_abs + kp0 + 1, b0_p, b1_p, d_kv_prov, prov_n_tags, prov_max_ctx, kLog2E);
      if (v4) rt_add_prov_bias_pair(s4, s6, k0_abs + kp0 + 8, b0_p, b1_p, d_kv_prov, prov_n_tags, prov_max_ctx, kLog2E);
      if (v5) rt_add_prov_bias_pair(s5, s7, k0_abs + kp0 + 9, b0_p, b1_p, d_kv_prov, prov_n_tags, prov_max_ctx, kLog2E);
    }

    float mt0 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
    float mt1 = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));
    const float m0_new = fmaxf(m0, mt0), m1_new = fmaxf(m1, mt1);
    const float al0 = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
    const float al1 = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;
    const float p0 = v0 ? exp2f(s0 - m0_new) : 0.0f, p1 = v1 ? exp2f(s1 - m0_new) : 0.0f;
    const float p4 = v4 ? exp2f(s4 - m0_new) : 0.0f, p5 = v5 ? exp2f(s5 - m0_new) : 0.0f;
    const float p2 = v0 ? exp2f(s2 - m1_new) : 0.0f, p3 = v1 ? exp2f(s3 - m1_new) : 0.0f;
    const float p6 = v4 ? exp2f(s6 - m1_new) : 0.0f, p7 = v5 ? exp2f(s7 - m1_new) : 0.0f;
    float lt0 = (p0 + p1) + (p4 + p5);
    lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1); lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
    float lt1 = (p2 + p3) + (p6 + p7);
    lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1); lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
    l0 = l0 * al0 + lt0; l1 = l1 * al1 + lt1; m0 = m0_new; m1 = m1_new;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      o[j][0] *= al0; o[j][1] *= al0; o[j][2] *= al1; o[j][3] *= al1;
    }
    const uint32_t pa0 = glimmer_attn::pack_16x2_u32<true>(p0, p1);
    const uint32_t pa1 = glimmer_attn::pack_16x2_u32<true>(p2, p3);
    const uint32_t pa2 = glimmer_attn::pack_16x2_u32<true>(p4, p5);
    const uint32_t pa3 = glimmer_attn::pack_16x2_u32<true>(p6, p7);
    #pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
      uint32_t bv0, bv1;
      glimmer_attn::ldmatrix_x2_trans(bv0, bv1, &s_V[sub_idx][lane & 15][j * 8]);
      glimmer_attn::mma_m16n8k16<true>(o[j][0], o[j][1], o[j][2], o[j][3], pa0, pa1, pa2, pa3, bv0, bv1);
    }
  };

  // 1. Sealed 64-tok blocks: ALL 8 warps unpack in parallel (4 warps K, 4 warps V -> 2 barriers/64 tok!)
  for (int32_t blk = 0; blk < n_sealed_blk; ++blk) {
    const uint8_t tier = IS_KEEPKV ? __ldg(&d_blk_tier[blk]) : 0u;
    const uint32_t phys = IS_KEEPKV ? __ldg(&d_blk_phys[blk]) : static_cast<uint32_t>(blk);
    if (tier != 0u) {
      if constexpr (HI_IS_KIVI4) {
        const auto& ht = d_k4_layer[phys].head[h_kv];
        if (warp < 4) {
          glimmer_kivi2::kivi4_warp_unpack_k16_to_smem(s_K[warp], ht, warp, lane);
        } else {
          glimmer_kivi2::kivi4_warp_unpack_v16_to_smem(s_V[warp - 4], ht, warp - 4, lane);
        }
      } else {
        if (warp < 4) {
          rt_warp_unpack_nvfp4_16_to_smem(
              s_K[warp], s_V[warp], d_nv4_layer[static_cast<size_t>(phys) * 4u + warp].head[h_kv], lane);
        }
      }
    } else {
      const auto& ht = d_k2_layer[phys].head[h_kv];
      if (warp < 4) {
        glimmer_kivi2::kivi2_warp_unpack_k16_to_smem(s_K[warp], ht, warp, lane);
      } else {
        glimmer_kivi2::kivi2_warp_unpack_v16_to_smem(s_V[warp - 4], ht, warp - 4, lane);
      }
    }
    __syncthreads();
    #pragma unroll
    for (int32_t sub = 0; sub < kNumSub; ++sub) {
      attend_tile16_idx(sub, 16, (blk << 6) + (sub << 4));
    }
    __syncthreads();
  }

  // 2. Partial BF16 tail [0..tail_len)
  for (int32_t off = 0; off < tail_len; off += 16) {
    const int32_t vn = min(16, tail_len - off);
    if (warp == 0) {
      rt_warp_unpack_bf16_16_to_smem(
          s_K[0], s_V[0],
          d_tail_k + (static_cast<size_t>(off) * kHkv + h_kv) * kHd,
          d_tail_v + (static_cast<size_t>(off) * kHkv + h_kv) * kHd,
          vn, lane);
    }
    __syncthreads();
    attend_tile16_idx(0, vn, (n_sealed_blk << 6) + off);
    __syncthreads();
  }

  // 3. Causal chunk [0 .. min(M, q_tile*8 + 8))
  const int32_t max_q = min(M, q_tile * 8 + 8);
  for (int32_t off = 0; off < max_q; off += 16) {
    const int32_t vn_tile = min(16, max_q - off);
    if (warp == 0) {
      rt_warp_unpack_bf16_16_to_smem(
          s_K[0], s_V[0],
          d_chunk_k + (static_cast<size_t>(off) * kHkv + h_kv) * kHd,
          d_chunk_v + (static_cast<size_t>(off) * kHkv + h_kv) * kHd,
          vn_tile, lane);
    }
    __syncthreads();
    const int32_t vn_causal = active ? min(vn_tile, max(0, q_t - off + 1)) : 0;
    attend_tile16_idx(0, vn_causal, (n_sealed_blk << 6) + tail_len + off);
    __syncthreads();
  }

  if (active) {
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int32_t h0 = h_kv * kGqaRatio + groupID;
    const int32_t h1 = h0 + 8;
    const __nv_bfloat16* g_row0 = d_gate + static_cast<int64_t>(q_t) * kQkvGateDim + h0 * kHd;
    const __nv_bfloat16* g_row1 = d_gate + static_cast<int64_t>(q_t) * kQkvGateDim + h1 * kHd;
    __nv_bfloat16* out0 = d_attn_out + (static_cast<int64_t>(q_t) * kHq + h0) * kHd;
    __nv_bfloat16* out1 = d_attn_out + (static_cast<int64_t>(q_t) * kHq + h1) * kHd;
    __half* f160 = d_pre_f16 ? (d_pre_f16 + (static_cast<int64_t>(q_t) * kHq + h0) * kHd) : nullptr;
    __half* f161 = d_pre_f16 ? (d_pre_f16 + (static_cast<int64_t>(q_t) * kHq + h1) * kHd) : nullptr;
    #pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
      const int32_t d = j * 8 + tid4 * 2;
      const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g_row0 + d));
      const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g_row1 + d));
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(
          (o[j][0] * inv_l0) * glimmer_attn::fast_sigmoid(g0.x),
          (o[j][1] * inv_l0) * glimmer_attn::fast_sigmoid(g0.y));
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(
          (o[j][2] * inv_l1) * glimmer_attn::fast_sigmoid(g1.x),
          (o[j][3] * inv_l1) * glimmer_attn::fast_sigmoid(g1.y));
      *reinterpret_cast<__nv_bfloat162*>(out0 + d) = b0;
      *reinterpret_cast<__nv_bfloat162*>(out1 + d) = b1;
      if (d_pre_f16 != nullptr) {
        *reinterpret_cast<__half2*>(f160 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b0);
        *reinterpret_cast<__half2*>(f161 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b1);
      }
    }
  }
}

// =============================================================================
// 6b. Fast Wide-Q (Q_TILE=16 x 16 GQA = 256 Q rows/CTA) Tensor Core Prefill
//     - blockDim = 256 (8 warps), each warp computes 2 Q tokens x 16 GQA heads
//       (2x fewer KV block unpacks vs q_tile=8, 4x fewer vs full-vmm q_tile=4!)
//     - Dynamic SMEM = 96 KiB (98,304 B <= 101,376 B on sm_120a / sm_121a):
//         s_K[64][128] FP16 (16 KiB) + s_V[64][128] FP16 (16 KiB)
//         + s_Q[16][16][128] FP16 (64 KiB)
//     - XOR-swizzled K/V/Q tiles -> 0-way bank-conflict ldmatrix.x4 (Q, K)
//       and ldmatrix.x4.trans (V) (-66% SMEM load instructions vs LDS.32/x2!)
//     - Single 64-tok online softmax pass (unscaled max + FMA exp2f + __all_sync
//       rescale skip) + zero bounds checks on sealed 64-tok blocks!
//     - All 8 warps unpack in parallel (4 warps K, 4 warps V) including NVFP4!
//     - Keep k_kivi2_rt_attn_prefill_gqa16 above for M < 16 (DFlash-2 verify).
// =============================================================================

__device__ __forceinline__ void rt_kivi2_warp_unpack_k16_to_smem_swz(
    uint16_t (&s_K)[64][kHd],
    const Kivi2Block64KV::HeadTile& ht,
    int32_t sub,
    int32_t lane) {
  const int32_t row_base = sub * 16;
  const int32_t is_odd   = lane & 1;
  const int32_t dst_col  = lane & ~1;
  const int32_t row_off  = is_odd << 2;
  const int32_t c8_base  = lane >> 3;
  const int32_t col_in8  = dst_col & 6;
  const __half2 c1024    = __float2half2_rn(1024.0f);

  // Process 1 channel at a time to keep live regs low across q16's 128-reg o0+o1 accumulators
  #pragma unroll 1
  for (int32_t ch = 0; ch < 4; ++ch) {
    const int32_t  d     = lane + ch * 32;
    const int32_t  c8    = c8_base + ch * 4;
    const __half2  sc_h2 = __half2half2(__ldg(&ht.k_scale[d]));
    const __half2  zp_h2 = __half2half2(__ldg(&ht.k_zp[d]));
    const uint32_t w     = __ldg(&ht.k_q[sub][d]);
    #pragma unroll
    for (int32_t g = 0; g < 2; ++g) {
      const int32_t r_base = g * 8;
      #pragma unroll
      for (int32_t r = 0; r < 4; ++r) {
        const int32_t  i    = r_base + r;
        const uint32_t q_lo = (w >> (2 * i)) & 3u;
        const uint32_t q_hi = (w >> (2 * (i + 4))) & 3u;
        const uint32_t raw  = (0x6400u | q_lo) | ((0x6400u | q_hi) << 16);
        const __half2  hv   = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&raw), c1024), sc_h2, zp_h2);
        const uint32_t u_self = *reinterpret_cast<const uint32_t*>(&hv);
        const uint32_t u_peer = __shfl_xor_sync(0xFFFFFFFFu, u_self, 1);
        const uint32_t packed = is_odd
            ? __byte_perm(u_peer, u_self, 0x7632u)
            : __byte_perm(u_self, u_peer, 0x5410u);
        const int32_t row_loc = i + row_off;
        const int32_t col_swz = rt_swz_col8(row_loc, c8) + col_in8;
        *reinterpret_cast<uint32_t*>(&s_K[row_base + row_loc][col_swz]) = packed;
      }
    }
  }
}

__device__ __forceinline__ void rt_kivi2_warp_unpack_v16_to_smem_swz(
    uint16_t (&s_V)[64][kHd],
    const Kivi2Block64KV::HeadTile& ht,
    int32_t sub,
    int32_t lane) {
  const int32_t  t_loc   = lane >> 1;  // 0..15
  const int32_t  grp     = lane & 1;   // 0 or 1
  const int32_t  t_blk   = sub * kSubTok + t_loc;
  const __half2  sc_h2   = __half2half2(__ldg(&ht.v_scale[t_blk][grp]));
  const __half2  zp_h2   = __half2half2(__ldg(&ht.v_zp[t_blk][grp]));
  const uint4    wv      = __ldg(reinterpret_cast<const uint4*>(&ht.v_q[t_blk][grp * 4]));
  const uint32_t ws[4]   = {wv.x, wv.y, wv.z, wv.w};
  const int32_t  c8_base = grp * 8;
  const __half2  c1024   = __float2half2_rn(1024.0f);

  #pragma unroll
  for (int32_t wi = 0; wi < 4; ++wi) {
    const uint32_t w = ws[wi];
    __half2 h2[8];
    #pragma unroll
    for (int32_t p = 0; p < 8; ++p) {
      const uint32_t raw = (0x6400u | ((w >> (4 * p)) & 3u)) |
                           ((0x6400u | ((w >> (4 * p + 2)) & 3u)) << 16);
      h2[p] = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&raw), c1024), sc_h2, zp_h2);
    }
    *reinterpret_cast<uint4*>(&s_V[t_blk][rt_swz_col8(t_loc, c8_base + wi * 2 + 0)]) =
        *reinterpret_cast<const uint4*>(&h2[0]);
    *reinterpret_cast<uint4*>(&s_V[t_blk][rt_swz_col8(t_loc, c8_base + wi * 2 + 1)]) =
        *reinterpret_cast<const uint4*>(&h2[4]);
  }
}

__device__ __forceinline__ void rt_kivi4_warp_unpack_k16_to_smem_swz(
    uint16_t (&s_K)[64][kHd],
    const Kivi4Block64KV::HeadTile& ht,
    int32_t sub,
    int32_t lane) {
  const int32_t row_base = sub * 16;
  const int32_t is_odd   = lane & 1;
  const int32_t dst_col  = lane & ~1;
  const int32_t row_off  = is_odd << 2;
  const int32_t c8_base  = lane >> 3;
  const int32_t col_in8  = dst_col & 6;
  const __half2 c1024    = __float2half2_rn(1024.0f);

  // Process 1 channel at a time to keep live regs low across q16's 128-reg o0+o1 accumulators
  #pragma unroll 1
  for (int32_t ch = 0; ch < 4; ++ch) {
    const int32_t  d     = lane + ch * 32;
    const int32_t  c8    = c8_base + ch * 4;
    const __half2  sc_h2 = __half2half2(__ldg(&ht.k_scale[d]));
    const __half2  zp_h2 = __half2half2(__ldg(&ht.k_zp[d]));
    const uint32_t w0    = __ldg(&ht.k_q[sub][0][d]);
    const uint32_t w1    = __ldg(&ht.k_q[sub][1][d]);
    #pragma unroll
    for (int32_t g = 0; g < 2; ++g) {
      const uint32_t w      = (g == 0) ? w0 : w1;
      const int32_t  r_base = g * 8;
      #pragma unroll
      for (int32_t r = 0; r < 4; ++r) {
        const uint32_t q_lo = (w >> (4 * r)) & 0xFu;
        const uint32_t q_hi = (w >> (4 * (r + 4))) & 0xFu;
        const uint32_t raw  = (0x6400u | q_lo) | ((0x6400u | q_hi) << 16);
        const __half2  hv   = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&raw), c1024), sc_h2, zp_h2);
        const uint32_t u_self = *reinterpret_cast<const uint32_t*>(&hv);
        const uint32_t u_peer = __shfl_xor_sync(0xFFFFFFFFu, u_self, 1);
        const uint32_t packed = is_odd
            ? __byte_perm(u_peer, u_self, 0x7632u)
            : __byte_perm(u_self, u_peer, 0x5410u);
        const int32_t row_loc = r_base + r + row_off;
        const int32_t col_swz = rt_swz_col8(row_loc, c8) + col_in8;
        *reinterpret_cast<uint32_t*>(&s_K[row_base + row_loc][col_swz]) = packed;
      }
    }
  }
}

__device__ __forceinline__ void rt_kivi4_warp_unpack_v16_to_smem_swz(
    uint16_t (&s_V)[64][kHd],
    const Kivi4Block64KV::HeadTile& ht,
    int32_t sub,
    int32_t lane) {
  const int32_t  t_loc   = lane >> 1;
  const int32_t  grp     = lane & 1;
  const int32_t  t_blk   = sub * kSubTok + t_loc;
  const __half2  sc_h2   = __half2half2(__ldg(&ht.v_scale[t_blk][grp]));
  const __half2  zp_h2   = __half2half2(__ldg(&ht.v_zp[t_blk][grp]));
  const int32_t  c8_base = grp * 8;
  const __half2  c1024   = __float2half2_rn(1024.0f);

  #pragma unroll 1
  for (int32_t c = 0; c < 2; ++c) {
    const uint4    wv    = __ldg(reinterpret_cast<const uint4*>(&ht.v_q[t_blk][grp * 8 + c * 4]));
    const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
    #pragma unroll
    for (int32_t wi = 0; wi < 4; ++wi) {
      const uint32_t w = ws[wi];
      __half2 h2[4];
      #pragma unroll
      for (int32_t p = 0; p < 4; ++p) {
        const uint32_t raw = (0x6400u | ((w >> (8 * p)) & 0xFu)) |
                             ((0x6400u | ((w >> (8 * p + 4)) & 0xFu)) << 16);
        h2[p] = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&raw), c1024), sc_h2, zp_h2);
      }
      *reinterpret_cast<uint4*>(&s_V[t_blk][rt_swz_col8(t_loc, c8_base + c * 4 + wi)]) =
          *reinterpret_cast<const uint4*>(&h2[0]);
    }
  }
}

template <bool IS_V>
__device__ __forceinline__ void rt_nvfp4_warp_unpack_kv16_to_smem_swz(
    uint16_t (&s_tile)[64][kHd],
    const glimmer_attn::NVFP4Block16KV::HeadTile& ht,
    int32_t sub,
    int32_t lane) {
  const int32_t  r   = lane >> 1;  // 0..15
  const int32_t  bp0 = lane & 1;
  const int32_t  bp1 = bp0 + 2;
  const int32_t  row = sub * 16 + r;
  const uint4    q0  = rt_ldg_l2_256_u4(reinterpret_cast<const uint4*>(IS_V ? ht.v_q[r] : ht.k_q[r]) + bp0);
  const uint4    q1  = rt_ldg_l2_256_u4(reinterpret_cast<const uint4*>(IS_V ? ht.v_q[r] : ht.k_q[r]) + bp1);
  const uint16_t s0  = __ldg(reinterpret_cast<const uint16_t*>(IS_V ? ht.v_sc[r] : ht.k_sc[r]) + bp0);
  const uint16_t s1  = __ldg(reinterpret_cast<const uint16_t*>(IS_V ? ht.v_sc[r] : ht.k_sc[r]) + bp1);

  __half2 d0[8], d1[8];
  const __half2 sp0 = glimmer_attn::ue4m3x2_to_half2(s0);
  glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(q0.x, q0.y), __low2half2(sp0), d0);
  glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(q0.z, q0.w), __high2half2(sp0), d1);
  const int32_t c0 = bp0 * 4;
  *reinterpret_cast<uint4*>(&s_tile[row][rt_swz_col8(r, c0 + 0)]) = *reinterpret_cast<const uint4*>(&d0[0]);
  *reinterpret_cast<uint4*>(&s_tile[row][rt_swz_col8(r, c0 + 1)]) = *reinterpret_cast<const uint4*>(&d0[4]);
  *reinterpret_cast<uint4*>(&s_tile[row][rt_swz_col8(r, c0 + 2)]) = *reinterpret_cast<const uint4*>(&d1[0]);
  *reinterpret_cast<uint4*>(&s_tile[row][rt_swz_col8(r, c0 + 3)]) = *reinterpret_cast<const uint4*>(&d1[4]);

  const __half2 sp1 = glimmer_attn::ue4m3x2_to_half2(s1);
  glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(q1.x, q1.y), __low2half2(sp1), d0);
  glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(q1.z, q1.w), __high2half2(sp1), d1);
  const int32_t c1 = bp1 * 4;
  *reinterpret_cast<uint4*>(&s_tile[row][rt_swz_col8(r, c1 + 0)]) = *reinterpret_cast<const uint4*>(&d0[0]);
  *reinterpret_cast<uint4*>(&s_tile[row][rt_swz_col8(r, c1 + 1)]) = *reinterpret_cast<const uint4*>(&d0[4]);
  *reinterpret_cast<uint4*>(&s_tile[row][rt_swz_col8(r, c1 + 2)]) = *reinterpret_cast<const uint4*>(&d1[0]);
  *reinterpret_cast<uint4*>(&s_tile[row][rt_swz_col8(r, c1 + 3)]) = *reinterpret_cast<const uint4*>(&d1[4]);
}

__device__ __forceinline__ void rt_bf16_warp_unpack_kv16_to_smem_swz(
    uint16_t (&s_tile)[64][kHd],
    const __nv_bfloat16* __restrict__ src,
    int32_t sub,
    int32_t valid_toks,
    int32_t lane) {
  const int32_t row_base = sub * 16;
  #pragma unroll
  for (int32_t iter = 0; iter < 4; ++iter) {
    const int32_t idx = lane + iter * 32;  // 0..127 -> 16 rows x 8 chunks of 16 elems
    const int32_t r   = idx >> 3;          // 0..15
    const int32_t c16 = idx & 7;           // 0..7
    const int32_t c8  = c16 * 2;
    const int32_t row = row_base + r;
    uint4* dst0 = reinterpret_cast<uint4*>(&s_tile[row][rt_swz_col8(r, c8 + 0)]);
    uint4* dst1 = reinterpret_cast<uint4*>(&s_tile[row][rt_swz_col8(r, c8 + 1)]);
    if (row < valid_toks) {
      const uint4* sp = reinterpret_cast<const uint4*>(
          src + static_cast<size_t>(row) * kHkv * kHd + c16 * 16);
      const uint4 v0 = __ldg(sp + 0);
      const uint4 v1 = __ldg(sp + 1);
      const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
      const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
      __half2 h0[4], h1[4];
      #pragma unroll
      for (int32_t p = 0; p < 4; ++p) {
        h0[p] = glimmer_attn::bf16x2_to_f16x2_clamped(b0[p]);
        h1[p] = glimmer_attn::bf16x2_to_f16x2_clamped(b1[p]);
      }
      *dst0 = *reinterpret_cast<const uint4*>(h0);
      *dst1 = *reinterpret_cast<const uint4*>(h1);
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *dst0 = z;
      *dst1 = z;
    }
  }
}

template <bool FULL_TILE>
__device__ __forceinline__ void rt_q16_attend_tile64(
    const uint16_t (&s_Q_row)[kGqaRatio][kHd],
    const uint16_t (&s_K)[64][kHd],
    const uint16_t (&s_V)[64][kHd],
    float (&o)[16][4],
    float& m0, float& l0,
    float& m1, float& l1,
    int32_t valid_n,
    int32_t tid4,
    int32_t m_id,
    int32_t r_in_8,
    float   scale_log2e,
    int32_t h_kv,
    int32_t groupID,
    int32_t k0_abs,
    float   inv_attn_scale,
    const float* __restrict__   d_prov_layer_bias,
    const uint8_t* __restrict__ d_kv_prov,
    int32_t                     prov_n_tags,
    int32_t                     prov_max_ctx) {
  if constexpr (!FULL_TILE) {
    if (valid_n <= 0) return;
  }

  const int32_t q_row_base = ((m_id & 1) << 3) + r_in_8;
  const int32_t k_row_base = ((m_id & 2) << 2) + r_in_8;
  const int32_t v_row_base = ((m_id & 1) << 3) + r_in_8;

  // s[8][4] holds [16, 64] FP32 scores, then reuses s[0..3][0..3] in-place for packed pa[4][4].
  float s[8][4];
  #pragma unroll
  for (int32_t n = 0; n < 8; ++n) {
    s[n][0] = 0.0f; s[n][1] = 0.0f; s[n][2] = 0.0f; s[n][3] = 0.0f;
  }

  // 1. S = Q * K^T (64 mma.m16n8k16 fed by 8 ldmatrix.x4 on s_Q + 32 ldmatrix.x4 on s_K)
  #pragma unroll
  for (int32_t ko = 0; ko < 8; ++ko) {
    uint32_t a0, a1, a2, a3;
    const int32_t q_c8 = ko * 2 + (m_id >> 1);
    rt_ldmatrix_x4(a0, a1, a2, a3, &s_Q_row[q_row_base][rt_swz_col8(q_row_base, q_c8)]);
    const int32_t k_c8 = ko * 2 + (m_id & 1);
    #pragma unroll
    for (int32_t np = 0; np < 4; ++np) {
      const int32_t k_row = np * 16 + k_row_base;
      uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
      rt_ldmatrix_x4(b0_lo, b1_lo, b0_hi, b1_hi, &s_K[k_row][rt_swz_col8(k_row, k_c8)]);
      glimmer_attn::mma_m16n8k16<true>(
          s[np * 2 + 0][0], s[np * 2 + 0][1], s[np * 2 + 0][2], s[np * 2 + 0][3],
          a0, a1, a2, a3, b0_lo, b1_lo);
      glimmer_attn::mma_m16n8k16<true>(
          s[np * 2 + 1][0], s[np * 2 + 1][1], s[np * 2 + 1][2], s[np * 2 + 1][3],
          a0, a1, a2, a3, b0_hi, b1_hi);
    }
  }

  // 2. Single 64-tok FP32 online softmax (unscaled row-max + FMA exp2f + __all_sync skip)
  if (d_prov_layer_bias != nullptr && d_kv_prov != nullptr &&
      (prov_n_tags == 5 || prov_n_tags == 6)) {
    const int32_t h0_p = h_kv * kGqaRatio + groupID;
    const float* b0_p = d_prov_layer_bias + static_cast<int64_t>(h0_p) * prov_n_tags;
    const float* b1_p = d_prov_layer_bias + static_cast<int64_t>(h0_p + 8) * prov_n_tags;
    #pragma unroll
    for (int32_t n = 0; n < 8; ++n) {
      const int32_t kp_loc = n * 8 + tid4 * 2;
      if (FULL_TILE || kp_loc < valid_n) {
        rt_add_prov_bias_pair(s[n][0], s[n][2], k0_abs + kp_loc,
                              b0_p, b1_p, d_kv_prov, prov_n_tags, prov_max_ctx, inv_attn_scale);
      }
      if (FULL_TILE || (kp_loc + 1) < valid_n) {
        rt_add_prov_bias_pair(s[n][1], s[n][3], k0_abs + kp_loc + 1,
                              b0_p, b1_p, d_kv_prov, prov_n_tags, prov_max_ctx, inv_attn_scale);
      }
    }
  }
  float mt0 = -1.0e30f;
  float mt1 = -1.0e30f;
  if constexpr (FULL_TILE) {
    #pragma unroll
    for (int32_t n = 0; n < 8; ++n) {
      mt0 = fmaxf(mt0, fmaxf(s[n][0], s[n][1]));
      mt1 = fmaxf(mt1, fmaxf(s[n][2], s[n][3]));
    }
  } else {
    #pragma unroll
    for (int32_t n = 0; n < 8; ++n) {
      const int32_t kp0 = n * 8 + tid4 * 2;
      if (kp0 >= valid_n)     { s[n][0] = -1.0e30f; s[n][2] = -1.0e30f; }
      if (kp0 + 1 >= valid_n) { s[n][1] = -1.0e30f; s[n][3] = -1.0e30f; }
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

  float lt0 = 0.0f;
  float lt1 = 0.0f;
  if constexpr (FULL_TILE) {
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
      const int32_t kp0 = ks * 16 + tid4 * 2;
      const bool v0 = (kp0 < valid_n);
      const bool v1 = (kp0 + 1 < valid_n);
      const bool v4 = (kp0 + 8 < valid_n);
      const bool v5 = (kp0 + 9 < valid_n);
      const float p0 = v0 ? exp2f(fmaf(s[ks * 2 + 0][0], scale_log2e, neg_m0_sc)) : 0.0f;
      const float p1 = v1 ? exp2f(fmaf(s[ks * 2 + 0][1], scale_log2e, neg_m0_sc)) : 0.0f;
      const float p2 = v0 ? exp2f(fmaf(s[ks * 2 + 0][2], scale_log2e, neg_m1_sc)) : 0.0f;
      const float p3 = v1 ? exp2f(fmaf(s[ks * 2 + 0][3], scale_log2e, neg_m1_sc)) : 0.0f;
      const float p4 = v4 ? exp2f(fmaf(s[ks * 2 + 1][0], scale_log2e, neg_m0_sc)) : 0.0f;
      const float p5 = v5 ? exp2f(fmaf(s[ks * 2 + 1][1], scale_log2e, neg_m0_sc)) : 0.0f;
      const float p6 = v4 ? exp2f(fmaf(s[ks * 2 + 1][2], scale_log2e, neg_m1_sc)) : 0.0f;
      const float p7 = v5 ? exp2f(fmaf(s[ks * 2 + 1][3], scale_log2e, neg_m1_sc)) : 0.0f;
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

  // 3. O += P * V (64 mma.m16n8k16 fed by 32 ldmatrix.x4.trans on s_V)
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
      rt_ldmatrix_x4_trans(bv0_lo, bv1_lo, bv0_hi, bv1_hi, &s_V[v_row][rt_swz_col8(v_row, v_c8)]);
      glimmer_attn::mma_m16n8k16<true>(
          o[jp * 2 + 0][0], o[jp * 2 + 0][1], o[jp * 2 + 0][2], o[jp * 2 + 0][3],
          pa0, pa1, pa2, pa3, bv0_lo, bv1_lo);
      glimmer_attn::mma_m16n8k16<true>(
          o[jp * 2 + 1][0], o[jp * 2 + 1][1], o[jp * 2 + 1][2], o[jp * 2 + 1][3],
          pa0, pa1, pa2, pa3, bv0_hi, bv1_hi);
    }
  }
}

// =============================================================================
// 6b. Split-K Verify Kernel for M = 2..16 (DFlash-2 long-ctx verify saturation!)
//     Turns 2 CTAs (4.2% SM util on GB10) into 48 CTAs (100% SM util) / 172 on 5090.
//     Grid: (n_splits, kHkv, ceil(M/8)), Block: 256 (8 warps = 8 Q tokens)
// =============================================================================

template <bool IS_KEEPKV, bool HI_IS_KIVI4, bool SPARSE = false>
__global__ void __launch_bounds__(256, 1)
k_kivi2_rt_attn_verify_splitk(
    const __nv_bfloat16* __restrict__                d_q,
    const Kivi2Block64KV* __restrict__               d_k2_layer,
    const Kivi4Block64KV* __restrict__               d_k4_layer,
    const glimmer_attn::NVFP4Block16KV* __restrict__ d_nv4_layer,
    const uint8_t* __restrict__                      d_blk_tier,
    const uint32_t* __restrict__                     d_blk_phys,
    float* __restrict__                              d_part_m,
    float* __restrict__                              d_part_l,
    float* __restrict__                              d_part_o,
    int32_t                                          n_sealed_blk,
    int32_t                                          n_splits,
    int32_t                                          M,
    float                                            attn_scale,
    const uint32_t* __restrict__                     d_sel_64 = nullptr,
    const int32_t* __restrict__                      d_cnt_64 = nullptr,
    int32_t                                          cap64 = 0,
    const float* __restrict__                        d_prov_layer_bias = nullptr,
    const uint8_t* __restrict__                      d_kv_prov = nullptr,
    int32_t                                          prov_n_tags = 0,
    int32_t                                          prov_max_ctx = 0) {
  const int32_t sp      = static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv    = static_cast<int32_t>(blockIdx.y);
  const int32_t q_tile  = static_cast<int32_t>(blockIdx.z);
  const int32_t tid     = static_cast<int32_t>(threadIdx.x);
  const int32_t warp    = tid >> 5;
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid4    = lane & 3;
  const int32_t q_t     = q_tile * 8 + warp;
  const bool    active  = (q_t < M);

  const int32_t raw_c64 = (SPARSE && d_cnt_64 != nullptr && d_sel_64 != nullptr) ? __ldg(d_cnt_64 + h_kv) : -1;
  const bool    use_sp  = SPARSE && (raw_c64 >= 0);
  const int32_t n_it    = use_sp ? min(raw_c64, cap64) : n_sealed_blk;
  const uint32_t* sel_row = use_sp ? (d_sel_64 + static_cast<size_t>(h_kv) * cap64) : nullptr;
  const int32_t blks_per_split = (n_it + n_splits - 1) / n_splits;
  const int32_t b_beg = (n_it > 0) ? (sp * blks_per_split) : 0;
  const int32_t b_end = (n_it > 0) ? min(n_it, b_beg + blks_per_split) : 0;
  if (b_beg >= b_end) {
    if (active && tid4 == 0) {
      const int32_t h0 = h_kv * kGqaRatio + groupID;
      const int64_t i0 = (static_cast<int64_t>(q_t) * kHq + h0) * n_splits + sp;
      const int64_t i1 = (static_cast<int64_t>(q_t) * kHq + h0 + 8) * n_splits + sp;
      d_part_m[i0] = -1.0e30f; d_part_l[i0] = 0.0f;
      d_part_m[i1] = -1.0e30f; d_part_l[i1] = 0.0f;
    }
    return;
  }

  static constexpr int32_t kStride = kHd + 8;
  __shared__ uint16_t s_K[4][16][kStride];
  __shared__ uint16_t s_V[4][16][kStride];

  uint32_t q_a[8][4];
  if (active) {
    const __nv_bfloat16* q0_ptr = d_q + (static_cast<int64_t>(q_t) * kHq + h_kv * kGqaRatio + groupID) * kHd;
    const __nv_bfloat16* q1_ptr = q0_ptr + 8 * kHd;
    #pragma unroll
    for (int32_t ki = 0; ki < 8; ++ki) {
      const int32_t off = ki * 16 + tid4 * 2;
      const __half2 h0 = glimmer_attn::bf16x2_to_f16x2_clamped(*reinterpret_cast<const __nv_bfloat162*>(q0_ptr + off));
      const __half2 h1 = glimmer_attn::bf16x2_to_f16x2_clamped(*reinterpret_cast<const __nv_bfloat162*>(q1_ptr + off));
      const __half2 h2 = glimmer_attn::bf16x2_to_f16x2_clamped(*reinterpret_cast<const __nv_bfloat162*>(q0_ptr + off + 8));
      const __half2 h3 = glimmer_attn::bf16x2_to_f16x2_clamped(*reinterpret_cast<const __nv_bfloat162*>(q1_ptr + off + 8));
      q_a[ki][0] = *reinterpret_cast<const uint32_t*>(&h0);
      q_a[ki][1] = *reinterpret_cast<const uint32_t*>(&h1);
      q_a[ki][2] = *reinterpret_cast<const uint32_t*>(&h2);
      q_a[ki][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }
  } else {
    #pragma unroll
    for (int32_t ki = 0; ki < 8; ++ki) { q_a[ki][0] = 0u; q_a[ki][1] = 0u; q_a[ki][2] = 0u; q_a[ki][3] = 0u; }
  }

  const float scale_log2e = attn_scale * kLog2E;
  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;
  float o[16][4];
  #pragma unroll
  for (int j = 0; j < 16; ++j) { o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f; }

  for (int32_t idx = b_beg; idx < b_end; ++idx) {
    const int32_t blk = use_sp ? static_cast<int32_t>(__ldg(sel_row + idx)) : idx;
    if (use_sp && (blk < 0 || blk >= n_sealed_blk)) continue;
    const uint8_t tier = IS_KEEPKV ? __ldg(&d_blk_tier[blk]) : 0u;
    const uint32_t phys = IS_KEEPKV ? __ldg(&d_blk_phys[blk]) : static_cast<uint32_t>(blk);
    if (tier != 0u) {
      if constexpr (HI_IS_KIVI4) {
        const auto& ht = d_k4_layer[phys].head[h_kv];
        if (warp < 4) glimmer_kivi2::kivi4_warp_unpack_k16_to_smem(s_K[warp], ht, warp, lane);
        else          glimmer_kivi2::kivi4_warp_unpack_v16_to_smem(s_V[warp - 4], ht, warp - 4, lane);
      } else {
        if (warp < 4) {
          rt_warp_unpack_nvfp4_16_to_smem(
              s_K[warp], s_V[warp], d_nv4_layer[static_cast<size_t>(phys) * 4u + warp].head[h_kv], lane);
        }
      }
    } else {
      const auto& ht = d_k2_layer[phys].head[h_kv];
      if (warp < 4) glimmer_kivi2::kivi2_warp_unpack_k16_to_smem(s_K[warp], ht, warp, lane);
      else          glimmer_kivi2::kivi2_warp_unpack_v16_to_smem(s_V[warp - 4], ht, warp - 4, lane);
    }
    __syncthreads();
    if (active) {
      #pragma unroll
      for (int32_t sub = 0; sub < kNumSub; ++sub) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        #pragma unroll
        for (int32_t ki = 0; ki < 8; ++ki) {
          const int32_t k_off = ki * 16;
          const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&s_K[sub][groupID    ][k_off + tid4 * 2]);
          const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&s_K[sub][groupID    ][k_off + 8 + tid4 * 2]);
          glimmer_attn::mma_m16n8k16<true>(s0, s1, s2, s3, q_a[ki][0], q_a[ki][1], q_a[ki][2], q_a[ki][3], b0_lo, b1_lo);
          const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&s_K[sub][groupID + 8][k_off + tid4 * 2]);
          const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&s_K[sub][groupID + 8][k_off + 8 + tid4 * 2]);
          glimmer_attn::mma_m16n8k16<true>(s4, s5, s6, s7, q_a[ki][0], q_a[ki][1], q_a[ki][2], q_a[ki][3], b0_hi, b1_hi);
        }
        s0 *= scale_log2e; s1 *= scale_log2e; s2 *= scale_log2e; s3 *= scale_log2e;
        s4 *= scale_log2e; s5 *= scale_log2e; s6 *= scale_log2e; s7 *= scale_log2e;
        if (d_prov_layer_bias != nullptr && d_kv_prov != nullptr &&
            (prov_n_tags == 5 || prov_n_tags == 6)) {
          const int32_t h0_p = h_kv * kGqaRatio + groupID;
          const float* b0_p = d_prov_layer_bias + static_cast<int64_t>(h0_p) * prov_n_tags;
          const float* b1_p = d_prov_layer_bias + static_cast<int64_t>(h0_p + 8) * prov_n_tags;
          const int32_t kp0 = (blk << 6) + (sub << 4) + tid4 * 2;
          rt_add_prov_bias_pair(s0, s2, kp0,     b0_p, b1_p, d_kv_prov, prov_n_tags, prov_max_ctx, kLog2E);
          rt_add_prov_bias_pair(s1, s3, kp0 + 1, b0_p, b1_p, d_kv_prov, prov_n_tags, prov_max_ctx, kLog2E);
          rt_add_prov_bias_pair(s4, s6, kp0 + 8, b0_p, b1_p, d_kv_prov, prov_n_tags, prov_max_ctx, kLog2E);
          rt_add_prov_bias_pair(s5, s7, kp0 + 9, b0_p, b1_p, d_kv_prov, prov_n_tags, prov_max_ctx, kLog2E);
        }
        float mt0 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
        float mt1 = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));
        const float m0_new = fmaxf(m0, mt0), m1_new = fmaxf(m1, mt1);
        const float al0 = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
        const float al1 = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;
        const float p0 = exp2f(s0 - m0_new), p1 = exp2f(s1 - m0_new);
        const float p4 = exp2f(s4 - m0_new), p5 = exp2f(s5 - m0_new);
        const float p2 = exp2f(s2 - m1_new), p3 = exp2f(s3 - m1_new);
        const float p6 = exp2f(s6 - m1_new), p7 = exp2f(s7 - m1_new);
        float lt0 = (p0 + p1) + (p4 + p5);
        lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1); lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
        float lt1 = (p2 + p3) + (p6 + p7);
        lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1); lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
        l0 = l0 * al0 + lt0; l1 = l1 * al1 + lt1; m0 = m0_new; m1 = m1_new;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          o[j][0] *= al0; o[j][1] *= al0; o[j][2] *= al1; o[j][3] *= al1;
        }
        const uint32_t pa0 = glimmer_attn::pack_16x2_u32<true>(p0, p1);
        const uint32_t pa1 = glimmer_attn::pack_16x2_u32<true>(p2, p3);
        const uint32_t pa2 = glimmer_attn::pack_16x2_u32<true>(p4, p5);
        const uint32_t pa3 = glimmer_attn::pack_16x2_u32<true>(p6, p7);
        #pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
          uint32_t bv0, bv1;
          glimmer_attn::ldmatrix_x2_trans(bv0, bv1, &s_V[sub][lane & 15][j * 8]);
          glimmer_attn::mma_m16n8k16<true>(o[j][0], o[j][1], o[j][2], o[j][3], pa0, pa1, pa2, pa3, bv0, bv1);
        }
      }
    }
    __syncthreads();
  }

  if (active) {
    const int32_t h0 = h_kv * kGqaRatio + groupID;
    const int32_t h1 = h0 + 8;
    const int64_t idx0 = (static_cast<int64_t>(q_t) * kHq + h0) * n_splits + sp;
    const int64_t idx1 = (static_cast<int64_t>(q_t) * kHq + h1) * n_splits + sp;
    if (tid4 == 0) {
      d_part_m[idx0] = m0; d_part_l[idx0] = l0;
      d_part_m[idx1] = m1; d_part_l[idx1] = l1;
    }
    #pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
      const int32_t d = j * 8 + tid4 * 2;
      *reinterpret_cast<float2*>(&d_part_o[idx0 * kHd + d]) = make_float2(o[j][0], o[j][1]);
      *reinterpret_cast<float2*>(&d_part_o[idx1 * kHd + d]) = make_float2(o[j][2], o[j][3]);
    }
  }
}

// Single-warp barrier-free Split-K verify reduce + tail + causal chunk + gate!
// Grid: (kHq, M), Block: 32
__global__ __launch_bounds__(32, 4)
void k_kivi2_rt_reduce_verify_tail_gate(
    const float* __restrict__         d_part_m,
    const float* __restrict__         d_part_l,
    const float* __restrict__         d_part_o,
    const __nv_bfloat16* __restrict__ d_q,          // [M, kHq, 128]
    const __nv_bfloat16* __restrict__ d_tail_k,     // [64, kHkv, 128]
    const __nv_bfloat16* __restrict__ d_tail_v,     // [64, kHkv, 128]
    const __nv_bfloat16* __restrict__ d_chunk_k,    // [M, kHkv, 128]
    const __nv_bfloat16* __restrict__ d_chunk_v,    // [M, kHkv, 128]
    const __nv_bfloat16* __restrict__ d_gate,       // [M, kQkvGateDim]
    __nv_bfloat16* __restrict__       d_attn_out,   // [M, kHq, 128]
    __half* __restrict__              d_pre_f16,    // optional [M, kHq, 128]
    int32_t                           n_splits,
    int32_t                           tail_len,
    float                             attn_scale,
    int32_t                           tail_base_pos = 0,
    const float* __restrict__         d_prov_layer_bias = nullptr,
    const uint8_t* __restrict__       d_kv_prov = nullptr,
    int32_t                           prov_n_tags = 0,
    int32_t                           prov_max_ctx = 0) {
  const int32_t h    = static_cast<int32_t>(blockIdx.x);
  const int32_t q_t  = static_cast<int32_t>(blockIdx.y);
  const int32_t h_kv = h / kGqaRatio;
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t d0   = lane * 4;

  float ma = -1.0e30f;
  float la = 0.0f;
  float oa0 = 0.0f, oa1 = 0.0f, oa2 = 0.0f, oa3 = 0.0f;
  const int64_t base = (static_cast<int64_t>(q_t) * kHq + h) * n_splits;
  for (int32_t s = 0; s < n_splits; ++s) {
    const float ls = __ldg(&d_part_l[base + s]);
    if (ls > 0.0f) {
      const float ms = __ldg(&d_part_m[base + s]);
      const float m_new = fmaxf(ma, ms);
      const float w_old = (la > 0.0f) ? exp2f(ma - m_new) : 0.0f;
      const float w_new = exp2f(ms - m_new);
      const float4 ov = *reinterpret_cast<const float4*>(&d_part_o[(base + s) * kHd + d0]);
      la  = la * w_old + ls * w_new;
      oa0 = fmaf(ov.x, w_new, oa0 * w_old);
      oa1 = fmaf(ov.y, w_new, oa1 * w_old);
      oa2 = fmaf(ov.z, w_new, oa2 * w_old);
      oa3 = fmaf(ov.w, w_new, oa3 * w_old);
      ma  = m_new;
    }
  }

  const float q_scale = attn_scale * kLog2E;
  const int64_t q_off = (static_cast<int64_t>(q_t) * kHq + h) * kHd + d0;
  const uint2 qv = __ldg(reinterpret_cast<const uint2*>(d_q + q_off));
  const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
  const float2 qf0 = __bfloat1622float2(qb[0]);
  const float2 qf1 = __bfloat1622float2(qb[1]);
  const float q0 = qf0.x * q_scale, q1 = qf0.y * q_scale;
  const float q2 = qf1.x * q_scale, q3 = qf1.y * q_scale;

  const int32_t n_ext = tail_len + q_t + 1;
  for (int32_t t = 0; t < n_ext; ++t) {
    const __nv_bfloat16* k_row = (t < tail_len)
        ? (d_tail_k + (static_cast<size_t>(t) * kHkv + h_kv) * kHd + d0)
        : (d_chunk_k + (static_cast<size_t>(t - tail_len) * kHkv + h_kv) * kHd + d0);
    const __nv_bfloat16* v_row = (t < tail_len)
        ? (d_tail_v + (static_cast<size_t>(t) * kHkv + h_kv) * kHd + d0)
        : (d_chunk_v + (static_cast<size_t>(t - tail_len) * kHkv + h_kv) * kHd + d0);
    const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_row));
    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
    const float2 kf0 = __bfloat1622float2(kb[0]);
    const float2 kf1 = __bfloat1622float2(kb[1]);
    float sc = (q0 * kf0.x + q1 * kf0.y) + (q2 * kf1.x + q3 * kf1.y);
    sc = glimmer_attn::warp_reduce_sum(sc);
    if (d_prov_layer_bias != nullptr && d_kv_prov != nullptr &&
        (prov_n_tags == 5 || prov_n_tags == 6)) {
      const int32_t kv_pos = tail_base_pos + t;
      if (kv_pos >= 0 && kv_pos < prov_max_ctx) {
        const uint8_t tg = __ldg(d_kv_prov + kv_pos);
        if (tg < static_cast<uint8_t>(prov_n_tags)) {
          sc = fmaf(__ldg(d_prov_layer_bias + static_cast<int64_t>(h) * prov_n_tags + tg), kLog2E, sc);
        }
      }
    }
    const float m_new = fmaxf(ma, sc);
    const float w_old = (la > 0.0f) ? exp2f(ma - m_new) : 0.0f;
    const float p = exp2f(sc - m_new);
    const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v_row));
    const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vv);
    const float2 vf0 = __bfloat1622float2(vb[0]);
    const float2 vf1 = __bfloat1622float2(vb[1]);
    la  = la * w_old + p;
    oa0 = fmaf(p, vf0.x, oa0 * w_old);
    oa1 = fmaf(p, vf0.y, oa1 * w_old);
    oa2 = fmaf(p, vf1.x, oa2 * w_old);
    oa3 = fmaf(p, vf1.y, oa3 * w_old);
    ma  = m_new;
  }

  const float inv_la = (la > 0.0f) ? (1.0f / la) : 0.0f;
  const uint2 gv = __ldg(reinterpret_cast<const uint2*>(
      d_gate + static_cast<int64_t>(q_t) * kQkvGateDim + h * kHd + d0));
  const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
  const float2 gf0 = __bfloat1622float2(gb[0]);
  const float2 gf1 = __bfloat1622float2(gb[1]);
  const __nv_bfloat162 o0 = __floats2bfloat162_rn(
      (oa0 * inv_la) * glimmer_attn::fast_sigmoid(gf0.x),
      (oa1 * inv_la) * glimmer_attn::fast_sigmoid(gf0.y));
  const __nv_bfloat162 o1 = __floats2bfloat162_rn(
      (oa2 * inv_la) * glimmer_attn::fast_sigmoid(gf1.x),
      (oa3 * inv_la) * glimmer_attn::fast_sigmoid(gf1.y));
  __nv_bfloat162* out_p = reinterpret_cast<__nv_bfloat162*>(d_attn_out + q_off);
  out_p[0] = o0;
  out_p[1] = o1;
  if (d_pre_f16 != nullptr) {
    __half2* f16_p = reinterpret_cast<__half2*>(d_pre_f16 + q_off);
    f16_p[0] = glimmer_attn::bf16x2_to_f16x2_clamped(o0);
    f16_p[1] = glimmer_attn::bf16x2_to_f16x2_clamped(o1);
  }
}

template <bool IS_KEEPKV, bool HI_IS_KIVI4, bool SPARSE = false>
__global__ void __launch_bounds__(256, 1)
k_kivi2_rt_attn_prefill_q16(
    const __nv_bfloat16* __restrict__                d_q,         // [M, kHq, 128]
    const __nv_bfloat16* __restrict__                d_gate,      // [M, kQkvGateDim]
    __nv_bfloat16* __restrict__                      d_attn_out,  // [M, kHq, 128]
    __half* __restrict__                             d_pre_f16,   // optional [M, kHq, 128]
    const Kivi2Block64KV* __restrict__               d_k2_layer,
    const Kivi4Block64KV* __restrict__               d_k4_layer,
    const glimmer_attn::NVFP4Block16KV* __restrict__ d_nv4_layer,
    const uint8_t* __restrict__                      d_blk_tier,
    const uint32_t* __restrict__                     d_blk_phys,
    const __nv_bfloat16* __restrict__                d_tail_k,    // [64, kHkv, 128]
    const __nv_bfloat16* __restrict__                d_tail_v,    // [64, kHkv, 128]
    const __nv_bfloat16* __restrict__                d_chunk_k,   // [M, kHkv, 128]
    const __nv_bfloat16* __restrict__                d_chunk_v,   // [M, kHkv, 128]
    int32_t                                          n_sealed_blk,
    int32_t                                          tail_len,
    int32_t                                          M,
    float                                            attn_scale,
    const uint32_t* __restrict__                     d_sel_64 = nullptr,
    const int32_t* __restrict__                      d_cnt_64 = nullptr,
    int32_t                                          cap64 = 0,
    const float* __restrict__                        d_prov_layer_bias = nullptr,
    const uint8_t* __restrict__                      d_kv_prov = nullptr,
    int32_t                                          prov_n_tags = 0,
    int32_t                                          prov_max_ctx = 0) {
  static constexpr size_t kSmemBytes = (64u + 64u + 16u * kGqaRatio) * kHd * sizeof(uint16_t);
  static_assert(kSmemBytes == 98304u, "q16 dynamic SMEM must be exactly 96 KiB");

  // Reverse CTA order so longest causal rows launch first!
  const int32_t q_tile  = (static_cast<int32_t>(gridDim.x) - 1) - static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv    = static_cast<int32_t>(blockIdx.y);
  const int32_t tid     = static_cast<int32_t>(threadIdx.x);
  const int32_t warp    = tid >> 5;   // 0..7
  const int32_t lane    = tid & 31;   // 0..31
  const int32_t groupID = lane >> 2;  // 0..7
  const int32_t tid4    = lane & 3;   // 0..3
  const int32_t m_id    = lane >> 3;  // 0..3
  const int32_t r_in_8  = lane & 7;   // 0..7

  const int32_t t0   = q_tile * 16 + warp;
  const int32_t t1   = t0 + 8;
  const bool    act0 = (t0 < M);
  const bool    act1 = (t1 < M);

  extern __shared__ __align__(16) uint16_t smem_raw[];
  uint16_t (&s_K)[64][kHd]            = *reinterpret_cast<uint16_t (*)[64][kHd]>(smem_raw);
  uint16_t (&s_V)[64][kHd]            = *reinterpret_cast<uint16_t (*)[64][kHd]>(smem_raw + 64 * kHd);
  uint16_t (&s_Q)[16][kGqaRatio][kHd] = *reinterpret_cast<uint16_t (*)[16][kGqaRatio][kHd]>(smem_raw + 128 * kHd);

  // Cooperatively stage each warp's 2 Q tokens (16 GQA heads each) into XOR-swizzled s_Q
  #pragma unroll
  for (int32_t p = 0; p < 2; ++p) {
    const int32_t q_t = (p == 0) ? t0 : t1;
    const bool    act = (p == 0) ? act0 : act1;
    const int32_t slot = warp + p * 8;
    const __nv_bfloat16* q_base = d_q + (static_cast<int64_t>(q_t) * kHq + h_kv * kGqaRatio) * kHd;
    #pragma unroll
    for (int32_t iter = 0; iter < 8; ++iter) {
      const int32_t idx = lane + iter * 32;  // 0..255 -> 16 heads x 16 uint4s
      const int32_t r   = idx >> 4;          // 0..15
      const int32_t c8  = idx & 15;          // 0..15
      uint4* dst = reinterpret_cast<uint4*>(&s_Q[slot][r][rt_swz_col8(r, c8)]);
      if (act) {
        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_base + r * kHd + c8 * 8));
        const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
        __half2 qh[4];
        #pragma unroll
        for (int32_t k = 0; k < 4; ++k) qh[k] = glimmer_attn::bf16x2_to_f16x2_clamped(qb[k]);
        *dst = *reinterpret_cast<const uint4*>(qh);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  __syncthreads();

  const float scale_log2e = attn_scale * kLog2E;
  const float inv_attn_scale = 1.0f / attn_scale;
  float m0_0 = -1.0e30f, l0_0 = 0.0f, m0_1 = -1.0e30f, l0_1 = 0.0f;
  float m1_0 = -1.0e30f, l1_0 = 0.0f, m1_1 = -1.0e30f, l1_1 = 0.0f;
  float o0[16][4];
  float o1[16][4];
  #pragma unroll
  for (int32_t j = 0; j < 16; ++j) {
    o0[j][0] = 0.0f; o0[j][1] = 0.0f; o0[j][2] = 0.0f; o0[j][3] = 0.0f;
    o1[j][0] = 0.0f; o1[j][1] = 0.0f; o1[j][2] = 0.0f; o1[j][3] = 0.0f;
  }

  // 1. Sealed 64-tok blocks: ALL 8 warps unpack in parallel (4 warps K, 4 warps V),
  //    then compute BOTH Q-token rows per warp directly from XOR-swizzled SMEM!
  const int32_t sub_w = warp & 3;
  const bool    is_v  = (warp >= 4);
  const int32_t raw_c64 = (SPARSE && d_cnt_64 != nullptr && d_sel_64 != nullptr) ? __ldg(d_cnt_64 + h_kv) : -1;
  const bool    use_sp  = SPARSE && (raw_c64 >= 0);
  const int32_t n_it    = use_sp ? min(raw_c64, cap64) : n_sealed_blk;
  const uint32_t* sel_row = use_sp ? (d_sel_64 + static_cast<size_t>(h_kv) * cap64) : nullptr;
  for (int32_t idx = 0; idx < n_it; ++idx) {
    const int32_t blk = use_sp ? static_cast<int32_t>(__ldg(sel_row + idx)) : idx;
    if (use_sp && (blk < 0 || blk >= n_sealed_blk)) continue;
    const uint8_t  tier = IS_KEEPKV ? __ldg(&d_blk_tier[blk]) : 0u;
    const uint32_t phys = IS_KEEPKV ? __ldg(&d_blk_phys[blk]) : static_cast<uint32_t>(blk);
    if (tier != 0u) {
      if constexpr (HI_IS_KIVI4) {
        const auto& ht = d_k4_layer[phys].head[h_kv];
        if (!is_v) {
          rt_kivi4_warp_unpack_k16_to_smem_swz(s_K, ht, sub_w, lane);
        } else {
          rt_kivi4_warp_unpack_v16_to_smem_swz(s_V, ht, sub_w, lane);
        }
      } else {
        const auto& ht = d_nv4_layer[static_cast<size_t>(phys) * 4u + sub_w].head[h_kv];
        if (!is_v) {
          rt_nvfp4_warp_unpack_kv16_to_smem_swz<false>(s_K, ht, sub_w, lane);
        } else {
          rt_nvfp4_warp_unpack_kv16_to_smem_swz<true>(s_V, ht, sub_w, lane);
        }
      }
    } else {
      const auto& ht = d_k2_layer[phys].head[h_kv];
      if (!is_v) {
        rt_kivi2_warp_unpack_k16_to_smem_swz(s_K, ht, sub_w, lane);
      } else {
        rt_kivi2_warp_unpack_v16_to_smem_swz(s_V, ht, sub_w, lane);
      }
    }
    __syncthreads();
    if (act0) {
      rt_q16_attend_tile64<true>(
          s_Q[warp], s_K, s_V, o0, m0_0, l0_0, m0_1, l0_1, 64, tid4, m_id, r_in_8, scale_log2e,
          h_kv, groupID, blk << 6, inv_attn_scale, d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
    }
    if (act1) {
      rt_q16_attend_tile64<true>(
          s_Q[warp + 8], s_K, s_V, o1, m1_0, l1_0, m1_1, l1_1, 64, tid4, m_id, r_in_8, scale_log2e,
          h_kv, groupID, blk << 6, inv_attn_scale, d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
    }
    __syncthreads();
  }

  // 2. Partial BF16 tail [0..tail_len) in a single 64-tok pass (0 <= tail_len <= 63)
  if (tail_len > 0) {
    if (!is_v) {
      rt_bf16_warp_unpack_kv16_to_smem_swz(
          s_K, d_tail_k + static_cast<size_t>(h_kv) * kHd, sub_w, tail_len, lane);
    } else {
      rt_bf16_warp_unpack_kv16_to_smem_swz(
          s_V, d_tail_v + static_cast<size_t>(h_kv) * kHd, sub_w, tail_len, lane);
    }
    __syncthreads();
    if (act0) {
      rt_q16_attend_tile64<false>(
          s_Q[warp], s_K, s_V, o0, m0_0, l0_0, m0_1, l0_1, tail_len, tid4, m_id, r_in_8, scale_log2e,
          h_kv, groupID, n_sealed_blk << 6, inv_attn_scale, d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
    }
    if (act1) {
      rt_q16_attend_tile64<false>(
          s_Q[warp + 8], s_K, s_V, o1, m1_0, l1_0, m1_1, l1_1, tail_len, tid4, m_id, r_in_8, scale_log2e,
          h_kv, groupID, n_sealed_blk << 6, inv_attn_scale, d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
    }
    __syncthreads();
  }

  // 3. Causal chunk [0 .. min(M, q_tile*16 + 16)) in 64-tok tiles
  const int32_t max_q = min(M, q_tile * 16 + 16);
  for (int32_t off = 0; off < max_q; off += 64) {
    const int32_t vn_tile = min(64, max_q - off);
    if (!is_v) {
      rt_bf16_warp_unpack_kv16_to_smem_swz(
          s_K, d_chunk_k + (static_cast<size_t>(off) * kHkv + h_kv) * kHd, sub_w, vn_tile, lane);
    } else {
      rt_bf16_warp_unpack_kv16_to_smem_swz(
          s_V, d_chunk_v + (static_cast<size_t>(off) * kHkv + h_kv) * kHd, sub_w, vn_tile, lane);
    }
    __syncthreads();
    if (act0) {
      const int32_t vn0 = min(vn_tile, max(0, t0 - off + 1));
      rt_q16_attend_tile64<false>(
          s_Q[warp], s_K, s_V, o0, m0_0, l0_0, m0_1, l0_1, vn0, tid4, m_id, r_in_8, scale_log2e,
          h_kv, groupID, (n_sealed_blk << 6) + tail_len + off, inv_attn_scale,
          d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
    }
    if (act1) {
      const int32_t vn1 = min(vn_tile, max(0, t1 - off + 1));
      rt_q16_attend_tile64<false>(
          s_Q[warp + 8], s_K, s_V, o1, m1_0, l1_0, m1_1, l1_1, vn1, tid4, m_id, r_in_8, scale_log2e,
          h_kv, groupID, (n_sealed_blk << 6) + tail_len + off, inv_attn_scale,
          d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
    }
    __syncthreads();
  }

  // 4. Epilogue: FP32 normalize + fused Sigmoid output gate -> BF16 (+ optional FP16)
  auto write_row = [&](int32_t q_t, bool active, float (&o)[16][4], float l0, float l1) {
    if (!active) return;
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int32_t h0 = h_kv * kGqaRatio + groupID;
    const int32_t h1 = h0 + 8;
    const __nv_bfloat16* g_row0 = d_gate + static_cast<int64_t>(q_t) * kQkvGateDim + h0 * kHd;
    const __nv_bfloat16* g_row1 = d_gate + static_cast<int64_t>(q_t) * kQkvGateDim + h1 * kHd;
    __nv_bfloat16* out0 = d_attn_out + (static_cast<int64_t>(q_t) * kHq + h0) * kHd;
    __nv_bfloat16* out1 = d_attn_out + (static_cast<int64_t>(q_t) * kHq + h1) * kHd;
    __half* f160 = d_pre_f16 ? (d_pre_f16 + (static_cast<int64_t>(q_t) * kHq + h0) * kHd) : nullptr;
    __half* f161 = d_pre_f16 ? (d_pre_f16 + (static_cast<int64_t>(q_t) * kHq + h1) * kHd) : nullptr;
    #pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
      const int32_t d = j * 8 + tid4 * 2;
      const float2 g0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(g_row0 + d)));
      const float2 g1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(g_row1 + d)));
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(
          (o[j][0] * inv_l0) * glimmer_attn::fast_sigmoid(g0.x),
          (o[j][1] * inv_l0) * glimmer_attn::fast_sigmoid(g0.y));
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(
          (o[j][2] * inv_l1) * glimmer_attn::fast_sigmoid(g1.x),
          (o[j][3] * inv_l1) * glimmer_attn::fast_sigmoid(g1.y));
      *reinterpret_cast<__nv_bfloat162*>(out0 + d) = b0;
      *reinterpret_cast<__nv_bfloat162*>(out1 + d) = b1;
      if (d_pre_f16 != nullptr) {
        *reinterpret_cast<__half2*>(f160 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b0);
        *reinterpret_cast<__half2*>(f161 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b1);
      }
    }
  };
  write_row(t0, act0, o0, l0_0, l0_1);
  write_row(t1, act1, o1, l1_0, l1_1);
}

template <bool IS_KEEPKV, bool HI_IS_KIVI4, bool SPARSE = false>
static inline void ensure_kivi2_rt_attn_prefill_q16_smem(cudaStream_t stream = nullptr) noexcept {
  static constexpr size_t kDynSmem = (64u + 64u + 16u * kGqaRatio) * kHd * sizeof(uint16_t);
  static std::atomic<uint32_t> s_attr_mask{0u};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
    (void)cudaGetLastError();
    return;
  }
  const uint32_t bit = 1u << static_cast<uint32_t>(dev);
  if ((s_attr_mask.load(std::memory_order_acquire) & bit) != 0u) return;

  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  const cudaError_t cap_q = cudaStreamIsCapturing(stream, &cs);
  if (cap_q == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
    if (cudaFuncSetAttribute(
            k_kivi2_rt_attn_prefill_q16<IS_KEEPKV, HI_IS_KIVI4, SPARSE>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kDynSmem)) == cudaSuccess) {
      s_attr_mask.fetch_or(bit, std::memory_order_release);
    } else {
      (void)cudaGetLastError();
    }
  } else if (cap_q != cudaSuccess) {
    (void)cudaGetLastError();
  }
}

template <bool IS_KEEPKV, bool HI_IS_KIVI4, bool SPARSE = false>
static inline void launch_kivi2_rt_attn_prefill_q16(
    const __nv_bfloat16*                d_q,
    const __nv_bfloat16*                d_gate,
    __nv_bfloat16*                      d_attn_out,
    __half*                             d_pre_f16,
    const Kivi2Block64KV*               d_k2_layer,
    const Kivi4Block64KV*               d_k4_layer,
    const glimmer_attn::NVFP4Block16KV* d_nv4_layer,
    const uint8_t*                      d_blk_tier,
    const uint32_t*                     d_blk_phys,
    const __nv_bfloat16*                d_tail_k,
    const __nv_bfloat16*                d_tail_v,
    const __nv_bfloat16*                d_chunk_k,
    const __nv_bfloat16*                d_chunk_v,
    int32_t                             n_sealed_blk,
    int32_t                             tail_len,
    int32_t                             M,
    float                               attn_scale,
    cudaStream_t                        stream,
    const uint32_t*                     d_sel_64 = nullptr,
    const int32_t*                      d_cnt_64 = nullptr,
    int32_t                             cap64 = 0,
    const float*                        d_prov_layer_bias = nullptr,
    const uint8_t*                      d_kv_prov = nullptr,
    int32_t                             prov_n_tags = 0,
    int32_t                             prov_max_ctx = 0) {
  static constexpr size_t kDynSmem = (64u + 64u + 16u * kGqaRatio) * kHd * sizeof(uint16_t);
  ensure_kivi2_rt_attn_prefill_q16_smem<IS_KEEPKV, HI_IS_KIVI4, SPARSE>(stream);
  const dim3 grid(static_cast<unsigned>((M + 15) / 16), kHkv);
  k_kivi2_rt_attn_prefill_q16<IS_KEEPKV, HI_IS_KIVI4, SPARSE><<<grid, 256u, kDynSmem, stream>>>(
      d_q, d_gate, d_attn_out, d_pre_f16,
      d_k2_layer, d_k4_layer, d_nv4_layer, d_blk_tier, d_blk_phys,
      d_tail_k, d_tail_v, d_chunk_k, d_chunk_v,
      n_sealed_blk, tail_len, M, attn_scale, d_sel_64, d_cnt_64, cap64,
      d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
}

// =============================================================================
// 7. Per-Slot Grow-on-Demand Runtime Pool Manager (Exact 160 / 185.6 B/tok/L!)
// =============================================================================

struct GlimmerKivi2Slot {
  int32_t n_sealed_blk = 0;
  int32_t tail_len     = 0;
  int32_t cap_k2       = 0;   // blocks of 64 per layer
  int32_t cap_hi       = 0;   // blocks of 64 per layer (Kivi4 or 4xNVFP4)
  int32_t n_k2_used    = 0;
  int32_t n_hi_used    = 0;
  int32_t max_blk64    = 0;
  bool    has_prev_h51 = false;

  Kivi2Block64KV*               d_k2_pool  = nullptr;  // [13, cap_k2]
  Kivi4Block64KV*               d_k4_pool  = nullptr;  // [13, cap_hi] (hi_is_kivi4)
  glimmer_attn::NVFP4Block16KV* d_nv4_pool = nullptr;  // [13, cap_hi * 4] (!hi_is_kivi4)
  uint8_t*                      d_blk_tier = nullptr;  // [max_blk64]
  uint32_t*                     d_blk_phys = nullptr;  // [max_blk64]
  __nv_bfloat16*                d_tail_k   = nullptr;  // [13, 64, 2, 128]
  __nv_bfloat16*                d_tail_v   = nullptr;  // [13, 64, 2, 128]
  float*                        d_tail_vel = nullptr;  // [64]
  float*                        d_tail_h2o = nullptr;  // [64]
  __nv_bfloat16*                d_prev_h51 = nullptr;  // [kHidden]

  std::vector<uint8_t>  h_blk_tier;
  std::vector<uint32_t> h_blk_phys;
  std::vector<float>    h_blk_score;
  float                 h_tail_score[kBlkTok]{};
};

struct GlimmerKivi2Runtime {
  bool    ready        = false;
  bool    is_keepkv20  = false;
  bool    use_h2o      = true;   // default: causal blk64 max(H2O)
  bool    hi_is_kivi4  = true;   // default: asymmetric KIVI-INT4-g64
  bool    agg_use_mean = false;  // default: blk64 max
  int32_t max_slots    = 0;
  int32_t max_ctx      = 0;
  int32_t max_blk64    = 0;
  int32_t chunk_cap    = kMaxChunkTok;

  uint64_t total_k2_blocks_sealed = 0ULL;
  uint64_t total_hi_blocks_sealed = 0ULL;
  uint64_t pool_gen               = 0ULL;

  // Shared per-chunk staging [13, chunk_cap, 2, 128] BF16 (13.3 MiB total!)
  __nv_bfloat16* d_chunk_k   = nullptr;
  __nv_bfloat16* d_chunk_v   = nullptr;
  float*         d_chunk_vel = nullptr;  // [chunk_cap]
  float*         d_chunk_h2o = nullptr;  // [chunk_cap]

  // Deferred DFlash-2 verify scratch (allocated only for keepkv20; 0 B on kivi2 and :8085!)
  __nv_bfloat16* d_verify_q_save    = nullptr;  // [13, kVerifySaveCap, kHq, kHd] (~1.625 MiB when keepkv20+h2o)
  __nv_bfloat16* d_verify_h51       = nullptr;  // [kVerifySaveCap, kHidden] (128 KiB when keepkv20+l51posv)
  bool           verify_has_pending = false;
  int32_t        verify_slot        = -1;
  int32_t        verify_staged_M    = 0;
  float          verify_attn_scale  = 0.0f;
  bool           last_commit_ok     = true;

  GlimmerKivi2Slot  slots[kMaxSlots]{};
  Kivi2BatchScratch batch_scratch{};
  glimmer_prov::ProvBiasState prov_bias{};  // default-OFF opt-in (0 B when STRATA_PROV_BIAS_PATH unset)
  glimmer_sperling::SperlingRingRuntime sperling_ring{};  // Default OFF, 0 B extra VRAM!
  uint32_t* d_sel_64 = nullptr;  // [2 * sel_64_cap] (allocated only for orbital-kivi2)
  int32_t*  d_cnt_64 = nullptr;  // [2]
  int32_t   sel_64_cap = 0;

  bool ensure_sparse_buffers(int32_t cap64) {
    if (cap64 <= 0) return false;
    if (d_sel_64 && d_cnt_64 && sel_64_cap >= cap64) return true;
    if (d_sel_64) { (void)cudaFree(d_sel_64); d_sel_64 = nullptr; }
    if (d_cnt_64) { (void)cudaFree(d_cnt_64); d_cnt_64 = nullptr; }
    sel_64_cap = 0;
    if (cudaMalloc(&d_sel_64, 2u * static_cast<size_t>(cap64) * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_cnt_64, 2u * sizeof(int32_t)) != cudaSuccess) {
      if (d_sel_64) { (void)cudaFree(d_sel_64); d_sel_64 = nullptr; }
      if (d_cnt_64) { (void)cudaFree(d_cnt_64); d_cnt_64 = nullptr; }
      return false;
    }
    sel_64_cap = cap64;
    return true;
  }

  bool sperling_enabled() const noexcept {
    return sperling_ring.is_enabled();
  }

  bool init(int32_t slots_n, int32_t ctx_max, bool keepkv20, int32_t ch_cap = kMaxChunkTok,
            uint32_t tier_port = glimmer_sperling::kTierLossless8085,
            uint64_t tier_commit_hash = 0ULL) {
    destroy();
    if (slots_n <= 0 || slots_n > kMaxSlots || ctx_max <= 0) return false;
    max_slots    = slots_n;
    max_ctx      = ctx_max;
    max_blk64    = (ctx_max + kBlkTok - 1) / kBlkTok;
    is_keepkv20  = keepkv20;
    chunk_cap    = std::max<int32_t>(1, ch_cap);
    use_h2o      = true;
    hi_is_kivi4  = true;
    agg_use_mean = false;
    if (const char* ev = std::getenv("STRATA_KEEPKV_SIGNAL")) {
      use_h2o = (std::strcmp(ev, "l51posv") != 0 && std::strcmp(ev, "posv") != 0);
    }
    if (const char* ev = std::getenv("STRATA_KEEPKV_FMT")) {
      hi_is_kivi4 = (std::strcmp(ev, "nvfp4") != 0 && std::strcmp(ev, "mxfp4") != 0);
    }
    if (const char* ev = std::getenv("STRATA_KEEPKV_AGG")) {
      agg_use_mean = (std::strcmp(ev, "mean") == 0);
    } else if (const char* ev = std::getenv("STRATA_KEEPKV_VEL_AGG")) {
      agg_use_mean = (std::strcmp(ev, "mean") == 0);
    }

    const size_t ch_elems = static_cast<size_t>(kNumGlobalLayers) * chunk_cap * kHkv * kHd;
    if (cudaMalloc(&d_chunk_k, ch_elems * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_chunk_v, ch_elems * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_chunk_vel, static_cast<size_t>(chunk_cap) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_chunk_h2o, static_cast<size_t>(chunk_cap) * sizeof(float)) != cudaSuccess) {
      destroy();
      return false;
    }
    if (is_keepkv20) {
      if (use_h2o) {
        const size_t q_save_elems =
            static_cast<size_t>(kNumGlobalLayers) * kVerifySaveCap * kHq * kHd;
        if (cudaMalloc(&d_verify_q_save, q_save_elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
          destroy();
          return false;
        }
      } else {
        const size_t h51_elems = static_cast<size_t>(kVerifySaveCap) * kHidden;
        if (cudaMalloc(&d_verify_h51, h51_elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
          destroy();
          return false;
        }
      }
    }
    (void)cudaMemset(d_chunk_h2o, 0, static_cast<size_t>(chunk_cap) * sizeof(float));
    // Provenance bias (`d_bias` + `d_kv_prov`) is owned centrally by GlimmerHandle::full_prov_bias
    // (populated via glimmer_slot_set_prov_spans and passed into launch_global_qknorm_and_attn),
    // avoiding duplicate [max_slots, max_ctx] VRAM allocation here!
    prov_bias.destroy();
    // Default-OFF opt-in F5 Sperling ring buffer (strictly isolated from :8085 lossless).
    const glimmer_sperling::SperlingConfig sp_cfg =
        glimmer_sperling::SperlingConfig::from_env(tier_port, tier_commit_hash, ctx_max);
    if (sp_cfg.enabled != 0) {
      if (tier_port != glimmer_sperling::kTierSuperluminal8086) {
        std::fprintf(stderr,
                     "[glimmer:sperling] ERROR: STRATA_SPERLING_RING=1 rejected on lossless tier (%u)\n",
                     tier_port);
        destroy();
        return false;
      }
      if (!is_keepkv20) {
        std::fprintf(stderr,
                     "[glimmer:sperling] ERROR: STRATA_SPERLING_RING=1 requires keepkv20 pool\n");
        destroy();
        return false;
      }
      if (sperling_ring.init(sp_cfg, slots_n, max_blk64) != glimmer_sperling::SPERLING_OK) {
        std::fprintf(stderr,
                     "[glimmer:sperling] ERROR: invalid Sperling ring config or missing commit hash\n");
        destroy();
        return false;
      }
      std::fprintf(stderr,
                   "[glimmer:8086] Sperling ring active: ring_tok=%d ttl=%d keep_pct=%d (meta_bytes=%zu)\n",
                   sp_cfg.ring_max_tok, sp_cfg.ttl_turns, sp_cfg.keep_pct,
                   sperling_ring.total_allocated_bytes());
    }
    // Prewarm opt-in dynamic SMEM attributes for all k_kivi2_rt_attn_prefill_q16 instantiations
    // outside capture so graph capture never invokes cudaFuncSetAttribute lazily.
    ensure_kivi2_rt_attn_prefill_q16_smem<true, true, false>(nullptr);
    ensure_kivi2_rt_attn_prefill_q16_smem<true, false, false>(nullptr);
    ensure_kivi2_rt_attn_prefill_q16_smem<false, false, false>(nullptr);
    ensure_kivi2_rt_attn_prefill_q16_smem<false, false, true>(nullptr);
    clear_pending_verify();
    last_commit_ok = true;
    ready = true;
    return true;
  }

  void clear_pending_verify() noexcept {
    verify_has_pending = false;
    verify_slot        = -1;
    verify_staged_M    = 0;
    verify_attn_scale  = 0.0f;
  }

  void destroy_slot(int32_t s) {
    if (s < 0 || s >= kMaxSlots) return;
    auto& st = slots[s];
    if (st.d_k2_pool)  (void)cudaFree(st.d_k2_pool);
    if (st.d_k4_pool)  (void)cudaFree(st.d_k4_pool);
    if (st.d_nv4_pool) (void)cudaFree(st.d_nv4_pool);
    if (st.d_blk_tier) (void)cudaFree(st.d_blk_tier);
    if (st.d_blk_phys) (void)cudaFree(st.d_blk_phys);
    if (st.d_tail_k)   (void)cudaFree(st.d_tail_k);
    if (st.d_tail_v)   (void)cudaFree(st.d_tail_v);
    if (st.d_tail_vel) (void)cudaFree(st.d_tail_vel);
    if (st.d_tail_h2o) (void)cudaFree(st.d_tail_h2o);
    if (st.d_prev_h51) (void)cudaFree(st.d_prev_h51);
    st = GlimmerKivi2Slot{};
  }

  void destroy() {
    sperling_ring.destroy();
    for (int32_t s = 0; s < kMaxSlots; ++s) destroy_slot(s);
    batch_scratch.destroy();
    if (d_chunk_k)       { (void)cudaFree(d_chunk_k);       d_chunk_k       = nullptr; }
    if (d_chunk_v)       { (void)cudaFree(d_chunk_v);       d_chunk_v       = nullptr; }
    if (d_chunk_vel)     { (void)cudaFree(d_chunk_vel);     d_chunk_vel     = nullptr; }
    if (d_chunk_h2o)     { (void)cudaFree(d_chunk_h2o);     d_chunk_h2o     = nullptr; }
    if (d_verify_q_save) { (void)cudaFree(d_verify_q_save); d_verify_q_save = nullptr; }
    if (d_verify_h51)    { (void)cudaFree(d_verify_h51);    d_verify_h51    = nullptr; }
    if (d_sel_64)        { (void)cudaFree(d_sel_64);        d_sel_64        = nullptr; }
    if (d_cnt_64)        { (void)cudaFree(d_cnt_64);        d_cnt_64        = nullptr; }
    sel_64_cap = 0;
    prov_bias.destroy();
    clear_pending_verify();
    last_commit_ok = true;
    ready = false;
  }

  ~GlimmerKivi2Runtime() { destroy(); }

  bool ensure_slot_ready(int32_t s) {
    if (!ready || s < 0 || s >= max_slots) return false;
    auto& st = slots[s];
    if (st.d_tail_k != nullptr) return true;
    const size_t tail_elems = static_cast<size_t>(kNumGlobalLayers) * kBlkTok * kHkv * kHd;
    if (cudaMalloc(&st.d_tail_k, tail_elems * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&st.d_tail_v, tail_elems * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&st.d_tail_vel, static_cast<size_t>(kBlkTok) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&st.d_tail_h2o, static_cast<size_t>(kBlkTok) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&st.d_prev_h51, static_cast<size_t>(kHidden) * sizeof(__nv_bfloat16)) != cudaSuccess) {
      destroy_slot(s);
      return false;
    }
    (void)cudaMemset(st.d_tail_h2o, 0, static_cast<size_t>(kBlkTok) * sizeof(float));
    if (is_keepkv20) {
      if (cudaMalloc(&st.d_blk_tier, static_cast<size_t>(max_blk64) * sizeof(uint8_t)) != cudaSuccess ||
          cudaMalloc(&st.d_blk_phys, static_cast<size_t>(max_blk64) * sizeof(uint32_t)) != cudaSuccess) {
        destroy_slot(s);
        return false;
      }
      st.h_blk_tier.assign(static_cast<size_t>(max_blk64), 0u);
      st.h_blk_phys.assign(static_cast<size_t>(max_blk64), 0u);
    }
    st.max_blk64 = max_blk64;
    st.n_sealed_blk = 0;
    st.tail_len = 0;
    st.n_k2_used = 0;
    st.n_hi_used = 0;
    st.has_prev_h51 = false;
    st.h_blk_score.clear();
    std::memset(st.h_tail_score, 0, sizeof(st.h_tail_score));
    return true;
  }

  void reset_slot(int32_t s) {
    if (s < 0 || s >= max_slots) return;
    if (verify_slot == s) clear_pending_verify();
    if (sperling_ring.is_enabled()) (void)sperling_ring.reset_slot(s);
    auto& st = slots[s];
    st.n_sealed_blk = 0;
    st.tail_len = 0;
    st.n_k2_used = 0;
    st.n_hi_used = 0;
    st.has_prev_h51 = false;
    st.h_blk_score.clear();
    std::memset(st.h_tail_score, 0, sizeof(st.h_tail_score));
    if (st.d_tail_h2o) (void)cudaMemset(st.d_tail_h2o, 0, static_cast<size_t>(kBlkTok) * sizeof(float));
    (void)prov_bias.reset_slot(s);
  }

  // Geometric growth (+12.5%, >= align-blk aligned) bounds total D2D copy to O(n) (~8x final pool)
  // instead of O(n^2) (linear +256 blk steps re-copied ~64 GiB @ 1M / ~258 GiB @ 2M), while keeping
  // resident over-allocation <= 12.5% (resident d_k2_pool is the reported orbital-kivi2 KV footprint).
  // Fails closed past max_blk64.
  static int32_t grow_target_cap(int32_t cur_cap, int32_t need, int32_t max_blk, int32_t align) {
    const int64_t grown   = static_cast<int64_t>(cur_cap) + (static_cast<int64_t>(cur_cap) >> 3);
    const int64_t want    = std::max<int64_t>(need, grown);
    const int64_t aligned = ((want + align - 1) / align) * align;
    return static_cast<int32_t>(std::min<int64_t>(max_blk, aligned));
  }

  bool grow_k2(GlimmerKivi2Slot& st, int32_t need, cudaStream_t stream) {
    if (need <= st.cap_k2) return true;
    if (need > st.max_blk64) return false;
    const int32_t new_cap = grow_target_cap(st.cap_k2, need, st.max_blk64, 256);
    const size_t new_layer = static_cast<size_t>(new_cap);
    Kivi2Block64KV* d_new = nullptr;
    if (cudaMalloc(&d_new, static_cast<size_t>(kNumGlobalLayers) * new_layer * sizeof(Kivi2Block64KV)) != cudaSuccess) {
      return false;
    }
    if (st.d_k2_pool && st.n_k2_used > 0) {
      const size_t copy_b = static_cast<size_t>(st.n_k2_used) * sizeof(Kivi2Block64KV);
      for (int32_t g = 0; g < kNumGlobalLayers; ++g) {
        (void)cudaMemcpyAsync(
            d_new + static_cast<size_t>(g) * new_layer,
            st.d_k2_pool + static_cast<size_t>(g) * st.cap_k2,
            copy_b, cudaMemcpyDeviceToDevice, stream);
      }
      (void)cudaStreamSynchronize(stream);
    }
    if (st.d_k2_pool) (void)cudaFree(st.d_k2_pool);
    st.d_k2_pool = d_new;
    st.cap_k2 = new_cap;
    pool_gen += 1ULL;
    return true;
  }

  bool grow_hi(GlimmerKivi2Slot& st, int32_t need, cudaStream_t stream) {
    if (need <= st.cap_hi) return true;
    if (need > st.max_blk64) return false;
    const int32_t new_cap = grow_target_cap(st.cap_hi, need, st.max_blk64, 64);
    if (hi_is_kivi4) {
      const size_t new_layer = static_cast<size_t>(new_cap);
      Kivi4Block64KV* d_new = nullptr;
      if (cudaMalloc(&d_new, static_cast<size_t>(kNumGlobalLayers) * new_layer * sizeof(Kivi4Block64KV)) != cudaSuccess) {
        return false;
      }
      if (st.d_k4_pool && st.n_hi_used > 0) {
        const size_t copy_b = static_cast<size_t>(st.n_hi_used) * sizeof(Kivi4Block64KV);
        for (int32_t g = 0; g < kNumGlobalLayers; ++g) {
          (void)cudaMemcpyAsync(
              d_new + static_cast<size_t>(g) * new_layer,
              st.d_k4_pool + static_cast<size_t>(g) * st.cap_hi,
              copy_b, cudaMemcpyDeviceToDevice, stream);
        }
        (void)cudaStreamSynchronize(stream);
      }
      if (st.d_k4_pool) (void)cudaFree(st.d_k4_pool);
      st.d_k4_pool = d_new;
    } else {
      const size_t new_layer4 = static_cast<size_t>(new_cap) * 4u;
      glimmer_attn::NVFP4Block16KV* d_new = nullptr;
      if (cudaMalloc(&d_new, static_cast<size_t>(kNumGlobalLayers) * new_layer4 * sizeof(glimmer_attn::NVFP4Block16KV)) != cudaSuccess) {
        return false;
      }
      if (st.d_nv4_pool && st.n_hi_used > 0) {
        const size_t copy_b = static_cast<size_t>(st.n_hi_used) * 4u * sizeof(glimmer_attn::NVFP4Block16KV);
        for (int32_t g = 0; g < kNumGlobalLayers; ++g) {
          (void)cudaMemcpyAsync(
              d_new + static_cast<size_t>(g) * new_layer4,
              st.d_nv4_pool + static_cast<size_t>(g) * st.cap_hi * 4u,
              copy_b, cudaMemcpyDeviceToDevice, stream);
        }
        (void)cudaStreamSynchronize(stream);
      }
      if (st.d_nv4_pool) (void)cudaFree(st.d_nv4_pool);
      st.d_nv4_pool = d_new;
    }
    st.cap_hi = new_cap;
    pool_gen += 1ULL;
    return true;
  }

  __nv_bfloat16* chunk_k_layer(int32_t g_idx) const {
    return d_chunk_k + static_cast<size_t>(g_idx) * chunk_cap * kHkv * kHd;
  }
  __nv_bfloat16* chunk_v_layer(int32_t g_idx) const {
    return d_chunk_v + static_cast<size_t>(g_idx) * chunk_cap * kHkv * kHd;
  }
  __nv_bfloat16* tail_k_layer(int32_t s, int32_t g_idx) const {
    return slots[s].d_tail_k + static_cast<size_t>(g_idx) * kBlkTok * kHkv * kHd;
  }
  __nv_bfloat16* tail_v_layer(int32_t s, int32_t g_idx) const {
    return slots[s].d_tail_v + static_cast<size_t>(g_idx) * kBlkTok * kHkv * kHd;
  }
  __nv_bfloat16* verify_q_layer(int32_t g_idx) const {
    return d_verify_q_save + static_cast<size_t>(g_idx) * kVerifySaveCap * kHq * kHd;
  }

  void launch_global_qknorm_and_attn(
      int32_t s, int32_t layer_id,
      const __nv_bfloat16* d_qkvg,
      __nv_bfloat16* d_q_rot,
      __nv_bfloat16* d_attn_out,
      __half* d_pre_f16,
      glimmer_attn::GlimmerAttnWorkspace& attn_ws,
      const int32_t* d_pos0_opt,
      int32_t M, float attn_scale, int32_t hw_sms, cudaStream_t stream,
      bool defer_commit = false,
      const Kivi2SparseSelHook* sparse_hook = nullptr,
      int32_t sealed_blk_limit_opt = -1,
      const float* d_prov_layer_bias = nullptr,
      const uint8_t* d_kv_prov = nullptr,
      int32_t prov_n_tags = 0,
      int32_t prov_max_ctx = 0) {
    const int32_t g_idx = glimmer_attn::global_layer_idx(layer_id);
    auto& st = slots[s];
    const bool    has_blk_limit = (sealed_blk_limit_opt >= 0);
    const int32_t eff_n_sealed  = has_blk_limit
        ? std::min<int32_t>(st.n_sealed_blk, sealed_blk_limit_opt)
        : st.n_sealed_blk;
    const int32_t eff_tail_len  = has_blk_limit ? 0 : st.tail_len;
    __nv_bfloat16* ck = chunk_k_layer(g_idx);
    __nv_bfloat16* cv = chunk_v_layer(g_idx);
    __nv_bfloat16* tk = tail_k_layer(s, g_idx);
    __nv_bfloat16* tv = tail_v_layer(s, g_idx);

    if (defer_commit && g_idx == 0) {
      verify_has_pending = true;
      verify_slot        = s;
      verify_staged_M    = M;
      verify_attn_scale  = attn_scale;
      last_commit_ok     = true;
      if (is_keepkv20 && M > kVerifySaveCap) {
        std::fprintf(stderr,
                     "[glimmer:kivi2] ERROR: defer_commit M=%d exceeds kVerifySaveCap=%d\n",
                     M, kVerifySaveCap);
        last_commit_ok = false;
        clear_pending_verify();
      }
    }

    if (is_keepkv20 && use_h2o && g_idx == 0 && M > 1 && !defer_commit) {
      (void)cudaMemsetAsync(d_chunk_h2o, 0, static_cast<size_t>(M) * sizeof(float), stream);
    }

    k_kivi2_rt_qknorm_stage_nope<<<dim3(static_cast<unsigned>(M), kHq + kHkv), 64u, 0, stream>>>(
        d_qkvg, d_q_rot, ck, cv, M, kRmsEps);

    if (defer_commit && is_keepkv20 && use_h2o && d_verify_q_save != nullptr && M <= kVerifySaveCap) {
      (void)cudaMemcpyAsync(
          verify_q_layer(g_idx), d_q_rot,
          static_cast<size_t>(M) * kHq * kHd * sizeof(__nv_bfloat16),
          cudaMemcpyDeviceToDevice, stream);
    }

    const Kivi2Block64KV* k2_l = st.d_k2_pool ? (st.d_k2_pool + static_cast<size_t>(g_idx) * st.cap_k2) : nullptr;
    const Kivi4Block64KV* k4_l = st.d_k4_pool ? (st.d_k4_pool + static_cast<size_t>(g_idx) * st.cap_hi) : nullptr;
    const glimmer_attn::NVFP4Block16KV* nv4_l =
        st.d_nv4_pool ? (st.d_nv4_pool + static_cast<size_t>(g_idx) * st.cap_hi * 4u) : nullptr;

    const bool do_sparse =
        (sparse_hook != nullptr) && (sparse_hook->select_fn != nullptr) &&
        (sparse_hook->d_sel_64 != nullptr) && (sparse_hook->d_cnt_64 != nullptr) &&
        !is_keepkv20 && (eff_n_sealed >= sparse_hook->min_sealed_blk) &&
        ((M == 1) || (M >= 2 && M <= kVerifySaveCap && eff_n_sealed >= 4) || (M >= 16));
    if (do_sparse) {
      const int32_t sel_m = std::min<int32_t>(M, 64);
      const __nv_bfloat16* q_sel = d_q_rot + static_cast<size_t>(M - sel_m) * kQDim;
      sparse_hook->select_fn(sparse_hook->ctx, q_sel, g_idx, s, eff_n_sealed, sel_m, M, stream);
    }

    if (M == 1) {
      const int32_t* eff_pos0 = (defer_commit || do_sparse || has_blk_limit) ? nullptr : d_pos0_opt;
      const int32_t ns = (eff_n_sealed > 0)
          ? std::min<int32_t>({kMaxSplits, eff_n_sealed, std::max<int32_t>(1, hw_sms)})
          : 1;
      if (is_keepkv20) {
        if (hi_is_kivi4) {
          k_kivi2_rt_attn_decode_splitk<true, true><<<dim3(static_cast<unsigned>(ns), kHkv), 128u, 0, stream>>>(
              d_q_rot, k2_l, k4_l, nullptr, st.d_blk_tier, st.d_blk_phys,
              attn_ws.d_part_m, attn_ws.d_part_l, attn_ws.d_part_o,
              eff_pos0, eff_n_sealed, ns, attn_scale,
              nullptr, nullptr, 0,
              d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
        } else {
          k_kivi2_rt_attn_decode_splitk<true, false><<<dim3(static_cast<unsigned>(ns), kHkv), 128u, 0, stream>>>(
              d_q_rot, k2_l, nullptr, nv4_l, st.d_blk_tier, st.d_blk_phys,
              attn_ws.d_part_m, attn_ws.d_part_l, attn_ws.d_part_o,
              eff_pos0, eff_n_sealed, ns, attn_scale,
              nullptr, nullptr, 0,
              d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
        }
      } else if (do_sparse) {
        k_kivi2_rt_attn_decode_splitk<false, false, true><<<dim3(static_cast<unsigned>(ns), kHkv), 128u, 0, stream>>>(
            d_q_rot, k2_l, nullptr, nullptr, nullptr, nullptr,
            attn_ws.d_part_m, attn_ws.d_part_l, attn_ws.d_part_o,
            nullptr, eff_n_sealed, ns, attn_scale,
            sparse_hook->d_sel_64, sparse_hook->d_cnt_64, sparse_hook->cap64,
            d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
      } else {
        k_kivi2_rt_attn_decode_splitk<false, false><<<dim3(static_cast<unsigned>(ns), kHkv), 128u, 0, stream>>>(
            d_q_rot, k2_l, nullptr, nullptr, nullptr, nullptr,
            attn_ws.d_part_m, attn_ws.d_part_l, attn_ws.d_part_o,
            eff_pos0, eff_n_sealed, ns, attn_scale,
            nullptr, nullptr, 0,
            d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
      }
      k_kivi2_rt_reduce_tail_gate<<<dim3(kHq), 32u, 0, stream>>>(
          attn_ws.d_part_m, attn_ws.d_part_l, attn_ws.d_part_o,
          d_q_rot, tk, tv, ck, cv, d_qkvg + (kQDim + 2 * kKvDim),
          d_attn_out, d_pre_f16,
          (is_keepkv20 && use_h2o && !defer_commit) ? st.d_tail_h2o : nullptr,
          ns, eff_pos0, eff_tail_len, attn_scale,
          eff_n_sealed * kBlkTok, d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
    } else if (M >= 2 && M <= kVerifySaveCap && eff_n_sealed >= 4 &&
               M <= attn_ws.max_M_splitk && attn_ws.d_part_m && attn_ws.d_part_l && attn_ws.d_part_o) {
      // Split-K verify path (saturates all 48 GB10 / 170 5090 SMs on M=2..16 DFlash-2 verify!)
      const int32_t q_tiles = (M + 7) / 8;
      const int32_t denom   = q_tiles * kHkv;
      const int32_t target  = (std::max<int32_t>(1, hw_sms) + denom - 1) / denom;
      const int32_t ns = std::max<int32_t>(1, std::min<int32_t>({kMaxSplits, eff_n_sealed, target}));
      const dim3 vgrid(static_cast<unsigned>(ns), kHkv, static_cast<unsigned>(q_tiles));
      if (is_keepkv20) {
        if (hi_is_kivi4) {
          k_kivi2_rt_attn_verify_splitk<true, true><<<vgrid, 256u, 0, stream>>>(
              d_q_rot, k2_l, k4_l, nullptr, st.d_blk_tier, st.d_blk_phys,
              attn_ws.d_part_m, attn_ws.d_part_l, attn_ws.d_part_o,
              eff_n_sealed, ns, M, attn_scale,
              nullptr, nullptr, 0,
              d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
        } else {
          k_kivi2_rt_attn_verify_splitk<true, false><<<vgrid, 256u, 0, stream>>>(
              d_q_rot, k2_l, nullptr, nv4_l, st.d_blk_tier, st.d_blk_phys,
              attn_ws.d_part_m, attn_ws.d_part_l, attn_ws.d_part_o,
              eff_n_sealed, ns, M, attn_scale,
              nullptr, nullptr, 0,
              d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
        }
      } else if (do_sparse) {
        k_kivi2_rt_attn_verify_splitk<false, false, true><<<vgrid, 256u, 0, stream>>>(
            d_q_rot, k2_l, nullptr, nullptr, nullptr, nullptr,
            attn_ws.d_part_m, attn_ws.d_part_l, attn_ws.d_part_o,
            eff_n_sealed, ns, M, attn_scale,
            sparse_hook->d_sel_64, sparse_hook->d_cnt_64, sparse_hook->cap64,
            d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
      } else {
        k_kivi2_rt_attn_verify_splitk<false, false><<<vgrid, 256u, 0, stream>>>(
            d_q_rot, k2_l, nullptr, nullptr, nullptr, nullptr,
            attn_ws.d_part_m, attn_ws.d_part_l, attn_ws.d_part_o,
            eff_n_sealed, ns, M, attn_scale,
            nullptr, nullptr, 0,
            d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
      }
      k_kivi2_rt_reduce_verify_tail_gate<<<dim3(kHq, static_cast<unsigned>(M)), 32u, 0, stream>>>(
          attn_ws.d_part_m, attn_ws.d_part_l, attn_ws.d_part_o,
          d_q_rot, tk, tv, ck, cv, d_qkvg + (kQDim + 2 * kKvDim),
          d_attn_out, d_pre_f16, ns, eff_tail_len, attn_scale,
          eff_n_sealed * kBlkTok, d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
      if (is_keepkv20 && use_h2o && !defer_commit) {
        const int32_t w_obs   = std::min<int32_t>(kH2oObsWin, M);
        const int32_t q_start = M - w_obs;
        k_kivi2_rt_score_chunk_h2o_tiled<<<dim3(static_cast<unsigned>((w_obs + 3) / 4), kHkv), 128u, 0, stream>>>(
            d_q_rot, tk, ck, st.d_tail_h2o, d_chunk_h2o, eff_tail_len, M, q_start, attn_scale);
      }
    } else if (M >= 16) {
      if (is_keepkv20) {
        if (hi_is_kivi4) {
          launch_kivi2_rt_attn_prefill_q16<true, true>(
              d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), d_attn_out, d_pre_f16,
              k2_l, k4_l, nullptr, st.d_blk_tier, st.d_blk_phys, tk, tv, ck, cv,
              eff_n_sealed, eff_tail_len, M, attn_scale, stream,
              nullptr, nullptr, 0, d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
        } else {
          launch_kivi2_rt_attn_prefill_q16<true, false>(
              d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), d_attn_out, d_pre_f16,
              k2_l, nullptr, nv4_l, st.d_blk_tier, st.d_blk_phys, tk, tv, ck, cv,
              eff_n_sealed, eff_tail_len, M, attn_scale, stream,
              nullptr, nullptr, 0, d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
        }
        if (use_h2o && !defer_commit) {
          const int32_t w_obs = std::min<int32_t>(kH2oObsWin, M);
          const int32_t q_start = M - w_obs;
          k_kivi2_rt_score_chunk_h2o_tiled<<<dim3(static_cast<unsigned>((w_obs + 3) / 4), kHkv), 128u, 0, stream>>>(
              d_q_rot, tk, ck, st.d_tail_h2o, d_chunk_h2o, eff_tail_len, M, q_start, attn_scale);
        }
      } else if (do_sparse) {
        launch_kivi2_rt_attn_prefill_q16<false, false, true>(
            d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), d_attn_out, d_pre_f16,
            k2_l, nullptr, nullptr, nullptr, nullptr, tk, tv, ck, cv,
            eff_n_sealed, eff_tail_len, M, attn_scale, stream,
            sparse_hook->d_sel_64, sparse_hook->d_cnt_64, sparse_hook->cap64,
            d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
      } else {
        launch_kivi2_rt_attn_prefill_q16<false, false>(
            d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), d_attn_out, d_pre_f16,
            k2_l, nullptr, nullptr, nullptr, nullptr, tk, tv, ck, cv,
            eff_n_sealed, eff_tail_len, M, attn_scale, stream,
            nullptr, nullptr, 0, d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
      }
    } else {
      const dim3 grid(static_cast<unsigned>((M + 7) / 8), kHkv);
      if (is_keepkv20) {
        if (hi_is_kivi4) {
          k_kivi2_rt_attn_prefill_gqa16<true, true><<<grid, 256u, 0, stream>>>(
              d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), d_attn_out, d_pre_f16,
              k2_l, k4_l, nullptr, st.d_blk_tier, st.d_blk_phys, tk, tv, ck, cv,
              eff_n_sealed, eff_tail_len, M, attn_scale,
              d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
        } else {
          k_kivi2_rt_attn_prefill_gqa16<true, false><<<grid, 256u, 0, stream>>>(
              d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), d_attn_out, d_pre_f16,
              k2_l, nullptr, nv4_l, st.d_blk_tier, st.d_blk_phys, tk, tv, ck, cv,
              eff_n_sealed, eff_tail_len, M, attn_scale,
              d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
        }
        if (use_h2o && !defer_commit) {
          const int32_t w_obs = std::min<int32_t>(kH2oObsWin, M);
          const int32_t q_start = M - w_obs;
          k_kivi2_rt_score_chunk_h2o_tiled<<<dim3(static_cast<unsigned>((w_obs + 3) / 4), kHkv), 128u, 0, stream>>>(
              d_q_rot, tk, ck, st.d_tail_h2o, d_chunk_h2o, eff_tail_len, M, q_start, attn_scale);
        }
      } else {
        k_kivi2_rt_attn_prefill_gqa16<false, false><<<grid, 256u, 0, stream>>>(
            d_q_rot, d_qkvg + (kQDim + 2 * kKvDim), d_attn_out, d_pre_f16,
            k2_l, nullptr, nullptr, nullptr, nullptr, tk, tv, ck, cv,
            eff_n_sealed, eff_tail_len, M, attn_scale,
            d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
      }
    }
  }

  void launch_layer51_velocity(
      int32_t s, const __nv_bfloat16* d_h, int32_t M, cudaStream_t stream,
      bool defer_commit = false) {
    if (!is_keepkv20 || use_h2o || M <= 0) return;
    if (defer_commit) {
      if (d_verify_h51 != nullptr && M <= kVerifySaveCap) {
        (void)cudaMemcpyAsync(
            d_verify_h51, d_h,
            static_cast<size_t>(M) * kHidden * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream);
      } else {
        last_commit_ok = false;
      }
      return;
    }
    auto& st = slots[s];
    k_kivi2_rt_compute_l51_vel<<<static_cast<unsigned>(M), 256u, 0, stream>>>(
        d_h, st.d_prev_h51, st.has_prev_h51 ? 1 : 0, d_chunk_vel, M);
    (void)cudaMemcpyAsync(
        st.d_prev_h51, d_h + static_cast<size_t>(M - 1) * kHidden,
        static_cast<size_t>(kHidden) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
    st.has_prev_h51 = true;
  }

  void launch_append_tail_m1_graph(int32_t s, const int32_t* d_pos0, cudaStream_t stream) {
    auto& st = slots[s];
    k_kivi2_rt_append_tail_m1<<<dim3(kNumGlobalLayers, kHkv), 128u, 0, stream>>>(
        st.d_tail_k, st.d_tail_v, d_chunk_k, d_chunk_v,
        (is_keepkv20 && !use_h2o) ? st.d_tail_vel : nullptr,
        (is_keepkv20 && !use_h2o) ? d_chunk_vel : nullptr,
        (is_keepkv20 && use_h2o) ? st.d_tail_h2o : nullptr,
        chunk_cap, d_pos0);
  }

  bool commit_staged_chunk(
      int32_t s, int32_t M, cudaStream_t stream, bool h2o_in_chunk_override = false,
      const Kivi2Qsa4MUpdateHook* qsa_update_hook = nullptr) {
    if (M <= 0) return true;
    auto& st = slots[s];
    const bool    h2o_in_chunk = (M > 1) || h2o_in_chunk_override;
    const int32_t tot          = st.tail_len + M;
    const int32_t n_seal       = tot / kBlkTok;
    const int32_t new_tl       = tot % kBlkTok;

    if (n_seal == 0) {
      if (qsa_update_hook != nullptr && qsa_update_hook->update_fn != nullptr) {
        qsa_update_hook->update_fn(
            qsa_update_hook->ctx, st.d_tail_k, d_chunk_k,
            st.tail_len, chunk_cap, st.n_sealed_blk, s, M, stream);
      }
      if (is_keepkv20 && !use_h2o) {
        (void)cudaMemcpyAsync(st.d_tail_vel + st.tail_len, d_chunk_vel,
                              static_cast<size_t>(M) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
      } else if (is_keepkv20 && use_h2o && h2o_in_chunk) {
        // M == 1 non-deferred already accumulated into d_tail_h2o[st.tail_len] inside reduce_tail_gate;
        // deferred verify scores into d_chunk_h2o[0..n_accept) even when n_accept == 1!
        (void)cudaMemcpyAsync(st.d_tail_h2o + st.tail_len, d_chunk_h2o,
                              static_cast<size_t>(M) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        if (h2o_in_chunk_override && new_tl < kBlkTok) {
          (void)cudaMemsetAsync(st.d_tail_h2o + new_tl, 0,
                                static_cast<size_t>(kBlkTok - new_tl) * sizeof(float), stream);
        }
      }
      k_kivi2_rt_update_tail<<<dim3(kNumGlobalLayers, kHkv), 128u, 0, stream>>>(
          st.d_tail_k, st.d_tail_v, d_chunk_k, d_chunk_v, st.tail_len, M, chunk_cap, 0, new_tl);
      st.tail_len = new_tl;
      return true;
    }

    const int32_t blk_base = st.n_sealed_blk;
    if (is_keepkv20) {
      const float* d_tscore = use_h2o ? st.d_tail_h2o : st.d_tail_vel;
      const float* d_cscore = use_h2o ? d_chunk_h2o : d_chunk_vel;
      const bool copy_chunk_scores = (!use_h2o) || h2o_in_chunk;
      std::vector<float> h_cscore(static_cast<size_t>(M), 0.0f);
      const int32_t tail_copy = (use_h2o && !h2o_in_chunk) ? tot : st.tail_len;
      if (tail_copy > 0) {
        (void)cudaMemcpyAsync(st.h_tail_score, d_tscore,
                              static_cast<size_t>(tail_copy) * sizeof(float),
                              cudaMemcpyDeviceToHost, stream);
      }
      if (copy_chunk_scores) {
        (void)cudaMemcpyAsync(h_cscore.data(), d_cscore, static_cast<size_t>(M) * sizeof(float),
                              cudaMemcpyDeviceToHost, stream);
      }
      if (cudaStreamSynchronize(stream) != cudaSuccess) return false;

      std::vector<float> bscores(static_cast<size_t>(n_seal), 0.0f);
      for (int32_t lb = 0; lb < n_seal; ++lb) {
        float acc = 0.0f;
        for (int32_t i = 0; i < kBlkTok; ++i) {
          const int32_t vt = lb * kBlkTok + i;
          const float v = (vt < tail_copy)
              ? st.h_tail_score[vt]
              : h_cscore[static_cast<size_t>(vt - st.tail_len)];
          acc = agg_use_mean ? (acc + v) : std::max(acc, v);
        }
        bscores[static_cast<size_t>(lb)] = agg_use_mean ? (acc / static_cast<float>(kBlkTok)) : acc;
      }

      // Rank threshold: exact ~20% for prefill chunks (n_seal >= 4), running p80 for online decode!
      std::vector<uint8_t> promote(static_cast<size_t>(n_seal), 0u);
      if (n_seal >= 4) {
        const int32_t k_prom = std::max<int32_t>(1, static_cast<int32_t>(std::lround(0.20 * n_seal)));
        std::vector<int32_t> ord(static_cast<size_t>(n_seal));
        for (int32_t i = 0; i < n_seal; ++i) ord[static_cast<size_t>(i)] = i;
        std::sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) {
          if (blk_base + a == 0) return true;
          if (blk_base + b == 0) return false;
          return bscores[static_cast<size_t>(a)] > bscores[static_cast<size_t>(b)];
        });
        for (int32_t i = 0; i < std::min<int32_t>(k_prom, n_seal); ++i) {
          promote[static_cast<size_t>(ord[static_cast<size_t>(i)])] = 1u;
        }
      } else {
        float tau = FLT_MAX;
        if (st.h_blk_score.size() >= 5) {
          std::vector<float> tmp = st.h_blk_score;
          const size_t p80 = static_cast<size_t>(0.80 * static_cast<double>(tmp.size() - 1));
          std::nth_element(tmp.begin(), tmp.begin() + p80, tmp.end());
          tau = tmp[p80];
        }
        for (int32_t lb = 0; lb < n_seal; ++lb) {
          promote[static_cast<size_t>(lb)] = ((blk_base + lb == 0) || (bscores[static_cast<size_t>(lb)] >= tau)) ? 1u : 0u;
        }
      }
      int32_t add_k2 = 0, add_hi = 0;
      for (int32_t lb = 0; lb < n_seal; ++lb) {
        st.h_blk_score.push_back(bscores[static_cast<size_t>(lb)]);
        if (promote[static_cast<size_t>(lb)]) ++add_hi; else ++add_k2;
      }
      if (!grow_k2(st, st.n_k2_used + add_k2, stream) || !grow_hi(st, st.n_hi_used + add_hi, stream)) {
        return false;
      }
      for (int32_t lb = 0; lb < n_seal; ++lb) {
        const int32_t bid = blk_base + lb;
        if (promote[static_cast<size_t>(lb)]) {
          st.h_blk_tier[static_cast<size_t>(bid)] = 1u;
          st.h_blk_phys[static_cast<size_t>(bid)] = static_cast<uint32_t>(st.n_hi_used++);
          total_hi_blocks_sealed += 1ULL;
        } else {
          st.h_blk_tier[static_cast<size_t>(bid)] = 0u;
          st.h_blk_phys[static_cast<size_t>(bid)] = static_cast<uint32_t>(st.n_k2_used++);
          total_k2_blocks_sealed += 1ULL;
        }
      }
      (void)cudaMemcpyAsync(st.d_blk_tier + blk_base, st.h_blk_tier.data() + blk_base,
                            static_cast<size_t>(n_seal) * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
      (void)cudaMemcpyAsync(st.d_blk_phys + blk_base, st.h_blk_phys.data() + blk_base,
                            static_cast<size_t>(n_seal) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
      for (int32_t t = 0; t < new_tl; ++t) {
        const int32_t vt = n_seal * kBlkTok + t;
        st.h_tail_score[t] = (vt < tail_copy)
            ? st.h_tail_score[vt]
            : h_cscore[static_cast<size_t>(vt - st.tail_len)];
      }
      if (new_tl > 0) {
        (void)cudaMemcpyAsync(const_cast<float*>(d_tscore), st.h_tail_score,
                              static_cast<size_t>(new_tl) * sizeof(float),
                              cudaMemcpyHostToDevice, stream);
      }
      if (use_h2o && new_tl < kBlkTok) {
        (void)cudaMemsetAsync(st.d_tail_h2o + new_tl, 0,
                              static_cast<size_t>(kBlkTok - new_tl) * sizeof(float), stream);
      }
      if (hi_is_kivi4) {
        k_kivi2_rt_seal_blocks<true, true><<<dim3(static_cast<unsigned>(n_seal), kHkv, kNumGlobalLayers), 128u, 0, stream>>>(
            st.d_tail_k, st.d_tail_v, d_chunk_k, d_chunk_v, st.tail_len, chunk_cap, blk_base, n_seal,
            st.d_blk_tier, st.d_blk_phys,
            st.d_k2_pool, static_cast<size_t>(st.cap_k2),
            st.d_k4_pool, static_cast<size_t>(st.cap_hi),
            nullptr, 0u);
      } else {
        k_kivi2_rt_seal_blocks<true, false><<<dim3(static_cast<unsigned>(n_seal), kHkv, kNumGlobalLayers), 128u, 0, stream>>>(
            st.d_tail_k, st.d_tail_v, d_chunk_k, d_chunk_v, st.tail_len, chunk_cap, blk_base, n_seal,
            st.d_blk_tier, st.d_blk_phys,
            st.d_k2_pool, static_cast<size_t>(st.cap_k2),
            nullptr, 0u,
            st.d_nv4_pool, static_cast<size_t>(st.cap_hi) * 4u);
      }
    } else {
      if (!grow_k2(st, blk_base + n_seal, stream)) return false;
      st.n_k2_used = blk_base + n_seal;
      total_k2_blocks_sealed += static_cast<uint64_t>(n_seal);
      k_kivi2_rt_seal_blocks<false, false><<<dim3(static_cast<unsigned>(n_seal), kHkv, kNumGlobalLayers), 128u, 0, stream>>>(
          st.d_tail_k, st.d_tail_v, d_chunk_k, d_chunk_v, st.tail_len, chunk_cap, blk_base, n_seal,
          nullptr, nullptr,
          st.d_k2_pool, static_cast<size_t>(st.cap_k2), nullptr, 0u, nullptr, 0u);
    }

    if (qsa_update_hook != nullptr && qsa_update_hook->update_fn != nullptr) {
      qsa_update_hook->update_fn(
          qsa_update_hook->ctx, st.d_tail_k, d_chunk_k,
          st.tail_len, chunk_cap, blk_base, s, M, stream);
    }

    k_kivi2_rt_update_tail<<<dim3(kNumGlobalLayers, kHkv), 128u, 0, stream>>>(
        st.d_tail_k, st.d_tail_v, d_chunk_k, d_chunk_v, st.tail_len, M, chunk_cap, n_seal, new_tl);
    st.n_sealed_blk = blk_base + n_seal;
    st.tail_len = new_tl;
    if (sperling_ring.is_enabled() && is_keepkv20) {
      const int32_t cursor_tok = st.n_sealed_blk * kBlkTok + st.tail_len;
      for (int32_t lb = 0; lb < n_seal; ++lb) {
        if (sperling_ring.append_ring_block(s, blk_base + lb, -1, -1, cursor_tok, stream) !=
            glimmer_sperling::SPERLING_OK) {
          return false;
        }
      }
    }
    return true;
  }

  bool reserve_blocks(int32_t s, int32_t needed_blk, cudaStream_t stream) {
    if (!ready || is_keepkv20 || needed_blk <= 0) return true;
    return grow_k2(slots[s], needed_blk, stream);
  }

  // Pack an external 64-tok-aligned BF16 tile [T_tile, kHkv, 128] for ONE global layer `g_idx`
  // directly into INT2-g64 `st.d_k2_pool` (PHOTON Stage-2 Skip-KV & Stage-3b exact refresh).
  // Returns device pointer to RMSNormed K so caller can update QSA-4M L1/L2/L3.
  const __nv_bfloat16* write_external_fullrate_layer_bf16(
      int32_t s,
      int32_t g_idx,
      const __nv_bfloat16* d_k_in,
      const __nv_bfloat16* d_v_in,
      int32_t pos0,
      int32_t T_tile,
      bool apply_knorm,
      bool is_overwrite,
      float rms_eps,
      cudaStream_t stream) {
    if (is_keepkv20 || !ready || g_idx < 0 || g_idx >= kNumGlobalLayers ||
        !d_k_in || !d_v_in || pos0 < 0 || (pos0 % kBlkTok) != 0 ||
        T_tile <= 0 || (T_tile % kBlkTok) != 0 || T_tile > chunk_cap) {
      last_commit_ok = false;
      return nullptr;
    }
    auto& st = slots[s];
    const int32_t blk_base = pos0 / kBlkTok;
    const int32_t n_seal   = T_tile / kBlkTok;
    const int32_t blk_end  = blk_base + n_seal;
    if (!is_overwrite) {
      if (!grow_k2(st, blk_end, stream)) {
        last_commit_ok = false;
        return nullptr;
      }
    } else if (blk_end > st.cap_k2) {
      last_commit_ok = false;
      return nullptr;
    }
    const __nv_bfloat16* k_norm_ptr = d_k_in;
    if (apply_knorm) {
      __nv_bfloat16* ck = chunk_k_layer(g_idx);
      k_kivi2_rt_knorm_ext_bf16<<<dim3(static_cast<unsigned>(T_tile), kHkv), 64u, 0, stream>>>(
          d_k_in, ck, T_tile, rms_eps);
      k_norm_ptr = ck;
    }
    k_kivi2_rt_seal_external_layer_bf16<<<dim3(static_cast<unsigned>(n_seal), kHkv, 1u), 128u, 0, stream>>>(
        k_norm_ptr, d_v_in, g_idx, blk_base, n_seal, st.d_k2_pool, static_cast<size_t>(st.cap_k2));
    if (!is_overwrite && g_idx == kNumGlobalLayers - 1) {
      if (blk_end > st.n_k2_used) {
        total_k2_blocks_sealed += static_cast<uint64_t>(blk_end - st.n_k2_used);
        st.n_k2_used = blk_end;
      }
      if (blk_end > st.n_sealed_blk) st.n_sealed_blk = blk_end;
      st.tail_len = 0;
    }
    return k_norm_ptr;
  }

  glimmer_sperling::SperlingStatus sperling_begin_cue_snapshot(int32_t s, cudaStream_t stream) noexcept {
    return sperling_ring.begin_cue_snapshot(s, stream);
  }

  glimmer_sperling::SperlingStatus sperling_retro_score(
      int32_t s, const __nv_bfloat16* d_q_cue, const __nv_bfloat16* d_ring_k,
      int32_t M_q, int32_t cue_pos_start, float attn_scale, int32_t accumulate,
      cudaStream_t stream) noexcept {
    return sperling_ring.retro_score_ring_blocks(
        s, d_q_cue, d_ring_k, M_q, cue_pos_start, attn_scale, accumulate, stream);
  }

  glimmer_sperling::SperlingStatus sperling_rollback_cue_only(int32_t s, cudaStream_t stream) noexcept {
    return sperling_ring.rollback_cue_snapshot(s, stream);
  }

  // Updates sperling_ring permanent retention marks (d_perm_keep + optional d_out_keep_mask)
  // without mutating keepkv20 d_blk_tier / d_blk_phys until Kivi4 pack+remap is wired.
  glimmer_sperling::SperlingStatus sperling_commit_and_rollback_cue(
      int32_t s, uint8_t* d_out_keep_mask,
      glimmer_sperling::SperlingCommitStats* out_stats,
      int32_t k_budget_override, cudaStream_t stream) noexcept {
    return sperling_ring.commit_promoted_and_rollback_cue(
        s, d_out_keep_mask, out_stats, k_budget_override, stream);
  }

  bool commit_deferred_chunk(
      int32_t s, int32_t n_accept, cudaStream_t stream,
      const Kivi2Qsa4MUpdateHook* qsa_update_hook = nullptr) {
    if (!verify_has_pending || verify_slot != s) {
      last_commit_ok = false;
      return false;
    }
    const int32_t staged_M   = verify_staged_M;
    const float   attn_scale = verify_attn_scale;
    clear_pending_verify();
    if (n_accept <= 0) {
      last_commit_ok = true;
      return true;
    }
    if (n_accept > staged_M || s < 0 || s >= max_slots) {
      std::fprintf(stderr,
                   "[glimmer:kivi2] ERROR: commit_deferred_chunk slot=%d n_accept=%d > staged_M=%d\n",
                   s, n_accept, staged_M);
      last_commit_ok = false;
      return false;
    }
    auto& st = slots[s];
    if (is_keepkv20) {
      if (use_h2o) {
        if (d_verify_q_save == nullptr || n_accept > kVerifySaveCap) {
          last_commit_ok = false;
          return false;
        }
        (void)cudaMemsetAsync(d_chunk_h2o, 0, static_cast<size_t>(n_accept) * sizeof(float), stream);
        const int32_t w_obs   = std::min<int32_t>(kH2oObsWin, n_accept);
        const int32_t q_start = n_accept - w_obs;
        for (int32_t g_idx = 0; g_idx < kNumGlobalLayers; ++g_idx) {
          k_kivi2_rt_score_chunk_h2o_tiled<<<dim3(static_cast<unsigned>((w_obs + 3) / 4), kHkv), 128u, 0, stream>>>(
              verify_q_layer(g_idx), tail_k_layer(s, g_idx), chunk_k_layer(g_idx),
              st.d_tail_h2o, d_chunk_h2o, st.tail_len, n_accept, q_start, attn_scale);
        }
      } else {
        if (d_verify_h51 == nullptr || n_accept > kVerifySaveCap) {
          last_commit_ok = false;
          return false;
        }
        k_kivi2_rt_compute_l51_vel<<<static_cast<unsigned>(n_accept), 256u, 0, stream>>>(
            d_verify_h51, st.d_prev_h51, st.has_prev_h51 ? 1 : 0, d_chunk_vel, n_accept);
        (void)cudaMemcpyAsync(
            st.d_prev_h51, d_verify_h51 + static_cast<size_t>(n_accept - 1) * kHidden,
            static_cast<size_t>(kHidden) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
        st.has_prev_h51 = true;
      }
    }
    const bool ok = commit_staged_chunk(s, n_accept, stream, /*h2o_in_chunk_override=*/true, qsa_update_hook);
    last_commit_ok = ok;
    return ok;
  }

  // Prepare and upload per-active-slot descriptors once per batched decode step.
  // Also pre-allocates fallback split-K scratch if attn_ws is null or undersized.
  bool prepare_batch_descs(
      int32_t n_active, const int32_t* slot_ids, cudaStream_t stream,
      const glimmer_attn::GlimmerAttnWorkspace* attn_ws = nullptr,
      int32_t hw_sms = 48) {
    if (!ready || !slot_ids || n_active <= 0 || n_active > max_slots || n_active > chunk_cap) {
      return false;
    }
    if (!batch_scratch.ensure_descs(n_active)) return false;
    batch_scratch.h_descs.resize(static_cast<size_t>(n_active));
    int32_t max_sb = 0;
    for (int32_t b = 0; b < n_active; ++b) {
      const int32_t sid = slot_ids[b];
      if (sid < 0 || sid >= max_slots) return false;
      const auto& st = slots[sid];
      if (!st.d_tail_k || !st.d_tail_v) return false;
      Kivi2BatchSlotDesc d{};
      d.k2_layer_base    = st.d_k2_pool;
      d.k2_layer_stride  = static_cast<size_t>(st.cap_k2);
      d.k4_layer_base    = st.d_k4_pool;
      d.k4_layer_stride  = static_cast<size_t>(st.cap_hi);
      d.nv4_layer_base   = st.d_nv4_pool;
      d.nv4_layer_stride = static_cast<size_t>(st.cap_hi) * 4u;
      d.d_blk_tier       = st.d_blk_tier;
      d.d_blk_phys       = st.d_blk_phys;
      d.d_tail_k         = st.d_tail_k;
      d.d_tail_v         = st.d_tail_v;
      d.d_tail_h2o       = (is_keepkv20 && use_h2o) ? st.d_tail_h2o : nullptr;
      d.d_tail_vel       = (is_keepkv20 && !use_h2o) ? st.d_tail_vel : nullptr;
      d.d_prev_h51       = st.d_prev_h51;
      d.n_sealed_blk     = st.n_sealed_blk;
      d.tail_len         = st.tail_len;
      d.has_prev_h51     = st.has_prev_h51 ? 1 : 0;
      batch_scratch.h_descs[static_cast<size_t>(b)] = d;
      if (st.n_sealed_blk > max_sb) max_sb = st.n_sealed_blk;
    }
    batch_scratch.max_sealed_blk = max_sb;
    if (attn_ws == nullptr || n_active > attn_ws->max_M_splitk ||
        !attn_ws->d_part_m || !attn_ws->d_part_l || !attn_ws->d_part_o) {
      const int32_t ns = kivi2_choose_batch_splits(max_sb, n_active, hw_sms);
      if (!batch_scratch.ensure_part_fallback(n_active, ns)) return false;
    }
    return cudaMemcpyAsync(
               batch_scratch.d_descs, batch_scratch.h_descs.data(),
               static_cast<size_t>(n_active) * sizeof(Kivi2BatchSlotDesc),
               cudaMemcpyHostToDevice, stream) == cudaSuccess;
  }

  bool launch_global_qknorm_and_attn_batch(
      int32_t n_active, int32_t layer_id,
      const __nv_bfloat16* d_qkvg,
      __nv_bfloat16* d_q_rot,
      __nv_bfloat16* d_attn_out,
      __half* d_pre_f16,
      glimmer_attn::GlimmerAttnWorkspace& attn_ws,
      float attn_scale, int32_t hw_sms, cudaStream_t stream) {
    if (!ready || !batch_scratch.d_descs || n_active <= 0 ||
        n_active > max_slots || n_active > chunk_cap) {
      return false;
    }
    const int32_t g_idx = glimmer_attn::global_layer_idx(layer_id);
    __nv_bfloat16* ck = chunk_k_layer(g_idx);
    __nv_bfloat16* cv = chunk_v_layer(g_idx);

    k_kivi2_rt_qknorm_stage_batch<<<dim3(static_cast<unsigned>(n_active), kHq + kHkv), 64u, 0, stream>>>(
        d_qkvg, d_q_rot, ck, cv, n_active, kRmsEps);

    const int32_t ns = kivi2_choose_batch_splits(batch_scratch.max_sealed_blk, n_active, hw_sms);
    float* part_m = attn_ws.d_part_m;
    float* part_l = attn_ws.d_part_l;
    float* part_o = attn_ws.d_part_o;
    if (n_active > attn_ws.max_M_splitk || !part_m || !part_l || !part_o) {
      const size_t need_ml =
          static_cast<size_t>(n_active) * kHq * static_cast<size_t>(ns);
      if (need_ml > batch_scratch.part_ml_cap ||
          !batch_scratch.d_part_m || !batch_scratch.d_part_l || !batch_scratch.d_part_o) {
        if (!batch_scratch.ensure_part_fallback(n_active, ns)) return false;
      }
      part_m = batch_scratch.d_part_m;
      part_l = batch_scratch.d_part_l;
      part_o = batch_scratch.d_part_o;
    }

    const dim3 sk_grid(static_cast<unsigned>(ns), kHkv, static_cast<unsigned>(n_active));
    if (is_keepkv20) {
      if (hi_is_kivi4) {
        k_kivi2_rt_attn_decode_batch_splitk<true, true><<<sk_grid, 128u, 0, stream>>>(
            d_q_rot, batch_scratch.d_descs, g_idx, part_m, part_l, part_o, ns, attn_scale);
      } else {
        k_kivi2_rt_attn_decode_batch_splitk<true, false><<<sk_grid, 128u, 0, stream>>>(
            d_q_rot, batch_scratch.d_descs, g_idx, part_m, part_l, part_o, ns, attn_scale);
      }
    } else {
      k_kivi2_rt_attn_decode_batch_splitk<false, false><<<sk_grid, 128u, 0, stream>>>(
          d_q_rot, batch_scratch.d_descs, g_idx, part_m, part_l, part_o, ns, attn_scale);
    }

    k_kivi2_rt_reduce_tail_gate_batch<<<dim3(kHq, static_cast<unsigned>(n_active)), 128u, 0, stream>>>(
        part_m, part_l, part_o, d_q_rot, batch_scratch.d_descs, ck, cv,
        d_qkvg + (kQDim + 2 * kKvDim), kQkvGateDim,
        d_attn_out, d_pre_f16, g_idx, ns, (is_keepkv20 && use_h2o) ? 1 : 0, attn_scale);
    return true;
  }

  // Seal a single staged row `chunk_row` belonging to slot `s` whose tail_len == kBlkTok - 1.
  // Returns: 0 = ok, -1 = OOM, -2 = CUDA error.
  int32_t commit_single_staged_row(int32_t s, int32_t chunk_row, cudaStream_t stream) {
    auto& st = slots[s];
    const int32_t blk_base = st.n_sealed_blk;
    const int32_t old_tail = st.tail_len;
    if (old_tail != kBlkTok - 1 || chunk_row < 0 || chunk_row >= chunk_cap) return -2;

    const __nv_bfloat16* ck_row = d_chunk_k + static_cast<size_t>(chunk_row) * kHkv * kHd;
    const __nv_bfloat16* cv_row = d_chunk_v + static_cast<size_t>(chunk_row) * kHkv * kHd;

    if (is_keepkv20) {
      if (use_h2o) {
        if (cudaMemcpyAsync(st.h_tail_score, st.d_tail_h2o,
                            static_cast<size_t>(kBlkTok) * sizeof(float),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
          return -2;
        }
      } else {
        if (cudaMemcpyAsync(st.h_tail_score, st.d_tail_vel,
                            static_cast<size_t>(old_tail) * sizeof(float),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaMemcpyAsync(st.h_tail_score + old_tail, d_chunk_vel + chunk_row,
                            sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
          return -2;
        }
      }
      if (cudaStreamSynchronize(stream) != cudaSuccess) return -2;

      float acc = 0.0f;
      for (int32_t i = 0; i < kBlkTok; ++i) {
        const float v = st.h_tail_score[i];
        acc = agg_use_mean ? (acc + v) : std::max(acc, v);
      }
      const float bscore = agg_use_mean ? (acc / static_cast<float>(kBlkTok)) : acc;

      float tau = FLT_MAX;
      if (st.h_blk_score.size() >= 5) {
        std::vector<float> tmp = st.h_blk_score;
        const size_t p80 = static_cast<size_t>(0.80 * static_cast<double>(tmp.size() - 1));
        std::nth_element(tmp.begin(), tmp.begin() + p80, tmp.end());
        tau = tmp[p80];
      }
      const bool promote = (blk_base == 0) || (bscore >= tau);
      if (promote) {
        if (!grow_hi(st, st.n_hi_used + 1, stream)) return -1;
      } else {
        if (!grow_k2(st, st.n_k2_used + 1, stream)) return -1;
      }
      st.h_blk_score.push_back(bscore);
      if (promote) {
        st.h_blk_tier[static_cast<size_t>(blk_base)] = 1u;
        st.h_blk_phys[static_cast<size_t>(blk_base)] = static_cast<uint32_t>(st.n_hi_used++);
        total_hi_blocks_sealed += 1ULL;
      } else {
        st.h_blk_tier[static_cast<size_t>(blk_base)] = 0u;
        st.h_blk_phys[static_cast<size_t>(blk_base)] = static_cast<uint32_t>(st.n_k2_used++);
        total_k2_blocks_sealed += 1ULL;
      }
      if (cudaMemcpyAsync(st.d_blk_tier + blk_base, st.h_blk_tier.data() + blk_base,
                          sizeof(uint8_t), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
          cudaMemcpyAsync(st.d_blk_phys + blk_base, st.h_blk_phys.data() + blk_base,
                          sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return -2;
      }
      if (use_h2o) {
        if (cudaMemsetAsync(st.d_tail_h2o, 0,
                            static_cast<size_t>(kBlkTok) * sizeof(float), stream) != cudaSuccess) {
          return -2;
        }
      }
      if (hi_is_kivi4) {
        k_kivi2_rt_seal_blocks<true, true><<<dim3(1u, kHkv, kNumGlobalLayers), 128u, 0, stream>>>(
            st.d_tail_k, st.d_tail_v, ck_row, cv_row, old_tail, chunk_cap, blk_base, 1,
            st.d_blk_tier, st.d_blk_phys,
            st.d_k2_pool, static_cast<size_t>(st.cap_k2),
            st.d_k4_pool, static_cast<size_t>(st.cap_hi),
            nullptr, 0u);
      } else {
        k_kivi2_rt_seal_blocks<true, false><<<dim3(1u, kHkv, kNumGlobalLayers), 128u, 0, stream>>>(
            st.d_tail_k, st.d_tail_v, ck_row, cv_row, old_tail, chunk_cap, blk_base, 1,
            st.d_blk_tier, st.d_blk_phys,
            st.d_k2_pool, static_cast<size_t>(st.cap_k2),
            nullptr, 0u,
            st.d_nv4_pool, static_cast<size_t>(st.cap_hi) * 4u);
      }
    } else {
      if (!grow_k2(st, blk_base + 1, stream)) return -1;
      st.n_k2_used = blk_base + 1;
      total_k2_blocks_sealed += 1ULL;
      k_kivi2_rt_seal_blocks<false, false><<<dim3(1u, kHkv, kNumGlobalLayers), 128u, 0, stream>>>(
          st.d_tail_k, st.d_tail_v, ck_row, cv_row, old_tail, chunk_cap, blk_base, 1,
          nullptr, nullptr,
          st.d_k2_pool, static_cast<size_t>(st.cap_k2), nullptr, 0u, nullptr, 0u);
    }
    st.n_sealed_blk = blk_base + 1;
    st.tail_len = 0;
    return 0;
  }

  // Commit all n_active staged rows after layer 51 residual update.
  // Returns: 0 = ok, -1 = OOM, -2 = CUDA error.
  int32_t commit_staged_batch(
      int32_t n_active, const int32_t* slot_ids, const __nv_bfloat16* d_h, cudaStream_t stream) {
    if (!ready || !batch_scratch.d_descs || !slot_ids ||
        n_active <= 0 || n_active > max_slots || n_active > chunk_cap) {
      return -2;
    }
    const bool track_vel = is_keepkv20 && !use_h2o;
    const bool track_h2o = is_keepkv20 && use_h2o;
    if (track_vel) {
      k_kivi2_rt_compute_l51_vel_batch<<<static_cast<unsigned>(n_active), 256u, 0, stream>>>(
          d_h, batch_scratch.d_descs, d_chunk_vel, n_active);
      for (int32_t b = 0; b < n_active; ++b) {
        slots[slot_ids[b]].has_prev_h51 = true;
      }
    }

    k_kivi2_rt_append_tail_batch<<<dim3(kNumGlobalLayers, kHkv, static_cast<unsigned>(n_active)), 128u, 0, stream>>>(
        batch_scratch.d_descs, d_chunk_k, d_chunk_v,
        track_vel ? d_chunk_vel : nullptr,
        chunk_cap, n_active, track_h2o ? 1 : 0);

    for (int32_t b = 0; b < n_active; ++b) {
      const int32_t sid = slot_ids[b];
      if (slots[sid].tail_len < kBlkTok - 1) {
        slots[sid].tail_len += 1;
      } else {
        const int32_t rc = commit_single_staged_row(sid, b, stream);
        if (rc != 0) return rc;
      }
    }
    return 0;
  }

  size_t total_physical_bytes() const {
    size_t sum = 0;
    if (d_chunk_k) sum += static_cast<size_t>(kNumGlobalLayers) * chunk_cap * kHkv * kHd * sizeof(__nv_bfloat16) * 2u;
    if (d_chunk_vel) sum += static_cast<size_t>(chunk_cap) * sizeof(float);
    if (d_chunk_h2o) sum += static_cast<size_t>(chunk_cap) * sizeof(float);
    if (d_verify_q_save) sum += static_cast<size_t>(kNumGlobalLayers) * kVerifySaveCap * kHq * kHd * sizeof(__nv_bfloat16);
    if (d_verify_h51) sum += static_cast<size_t>(kVerifySaveCap) * kHidden * sizeof(__nv_bfloat16);
    for (int32_t s = 0; s < max_slots; ++s) {
      const auto& st = slots[s];
      sum += static_cast<size_t>(kNumGlobalLayers) * st.cap_k2 * kKivi2Blk64Bytes;
      if (st.d_k4_pool)  sum += static_cast<size_t>(kNumGlobalLayers) * st.cap_hi * kKivi4Blk64Bytes;
      if (st.d_nv4_pool) sum += static_cast<size_t>(kNumGlobalLayers) * st.cap_hi * kNvfp4Blk64Bytes;
      if (st.d_tail_k) sum += static_cast<size_t>(kNumGlobalLayers) * kBlkTok * kHkv * kHd * sizeof(__nv_bfloat16) * 2u;
      if (st.d_tail_vel) sum += static_cast<size_t>(kBlkTok) * sizeof(float);
      if (st.d_tail_h2o) sum += static_cast<size_t>(kBlkTok) * sizeof(float);
      if (st.d_prev_h51) sum += static_cast<size_t>(kHidden) * sizeof(__nv_bfloat16);
      if (st.d_blk_tier) sum += static_cast<size_t>(st.max_blk64) * (sizeof(uint8_t) + sizeof(uint32_t));
    }
    sum += batch_scratch.bytes();
    sum += prov_bias.allocated_bytes;
    sum += sperling_ring.total_allocated_bytes();
    if (d_sel_64) sum += 2u * static_cast<size_t>(sel_64_cap) * sizeof(uint32_t);
    if (d_cnt_64) sum += 2u * sizeof(int32_t);
    return sum;
  }
};

}  // namespace glimmer_kivi2_rt
#endif  // STRATA_GLIMMER_KIVI2_RUNTIME_CUH
