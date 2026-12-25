// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_kivi2_batch.cuh — Opt-In (:8086 Superluminal ONLY)
// Multi-Slot (B = 1..64) Dynamic Batching for KIVI-INT2-g64 & keepkv 20/80
//
// Strictly isolated from :8085 Lossless (GLIMMER_KV_FULL_VMM).
// Self-contained header included from strata_glimmer_kivi2_runtime.cuh:
//   - Device-copyable per-active-slot descriptor Kivi2BatchSlotDesc
//   - Batched NoPE QK-norm + per-slot row staging into d_chunk_k/v[g_idx, b]
//   - Batched Tensor Core split-K decode across heterogeneous slot lengths
//   - Batched split-K reduce + exact BF16 tail + sigmoid gate (+ inline H2O)
//   - Batched L51 velocity update (when !use_h2o) and non-sealing tail append
// =============================================================================
#ifndef STRATA_GLIMMER_KIVI2_BATCH_CUH
#define STRATA_GLIMMER_KIVI2_BATCH_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "strata_glimmer_attn_kv.cuh"
#include "strata_glimmer_kivi2_kv.cuh"

namespace glimmer_kivi2_rt {

static constexpr int32_t kMaxBatchSplits = glimmer_attn::kMaxSplits;

// =============================================================================
// 1. Per-Active-Slot Device Descriptor (uploaded once per batched decode step)
// =============================================================================

struct Kivi2BatchSlotDesc {
  const glimmer_kivi2::Kivi2Block64KV* k2_layer_base;
  size_t                               k2_layer_stride;
  const glimmer_kivi2::Kivi4Block64KV* k4_layer_base;
  size_t                               k4_layer_stride;
  const glimmer_attn::NVFP4Block16KV*  nv4_layer_base;
  size_t                               nv4_layer_stride;
  const uint8_t*                       d_blk_tier;
  const uint32_t*                      d_blk_phys;
  __nv_bfloat16*                       d_tail_k;
  __nv_bfloat16*                       d_tail_v;
  float*                               d_tail_h2o;
  float*                               d_tail_vel;
  __nv_bfloat16*                       d_prev_h51;
  int32_t                              n_sealed_blk;
  int32_t                              tail_len;
  int32_t                              has_prev_h51;
  int32_t                              pad0;
};

// Scratch owned by GlimmerKivi2Runtime for batched decode.
// Reuses caller's GlimmerAttnWorkspace::d_part_m/l/o when large enough; lazily
// allocates a compact fallback buffer only if attn_ws is undersized or null.
struct Kivi2BatchScratch {
  Kivi2BatchSlotDesc* d_descs         = nullptr;
  int32_t             descs_cap       = 0;
  int32_t             max_sealed_blk  = 0;

  float*              d_part_m        = nullptr;
  float*              d_part_l        = nullptr;
  float*              d_part_o        = nullptr;
  size_t              part_ml_cap     = 0;

  std::vector<Kivi2BatchSlotDesc> h_descs;

  bool ensure_descs(int32_t need) {
    if (need <= 0 || need > glimmer_attn::kMaxSlots) return false;
    if (need <= descs_cap && d_descs != nullptr) return true;
    if (d_descs) {
      (void)cudaFree(d_descs);
      d_descs = nullptr;
      descs_cap = 0;
    }
    const int32_t cap = std::min<int32_t>(
        glimmer_attn::kMaxSlots, std::max<int32_t>(need, 32));
    if (cudaMalloc(&d_descs, static_cast<size_t>(cap) * sizeof(Kivi2BatchSlotDesc)) != cudaSuccess) {
      return false;
    }
    descs_cap = cap;
    return true;
  }

  bool ensure_part_fallback(int32_t n_active, int32_t n_splits) {
    const size_t need_ml =
        static_cast<size_t>(n_active) * glimmer_attn::kHq * static_cast<size_t>(n_splits);
    if (need_ml <= part_ml_cap && d_part_m && d_part_l && d_part_o) return true;
    free_part_fallback();
    const size_t need_o = need_ml * glimmer_attn::kHd;
    if (cudaMalloc(&d_part_m, need_ml * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_part_l, need_ml * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_part_o, need_o * sizeof(float)) != cudaSuccess) {
      free_part_fallback();
      return false;
    }
    part_ml_cap = need_ml;
    return true;
  }

  void free_part_fallback() {
    if (d_part_m) { (void)cudaFree(d_part_m); d_part_m = nullptr; }
    if (d_part_l) { (void)cudaFree(d_part_l); d_part_l = nullptr; }
    if (d_part_o) { (void)cudaFree(d_part_o); d_part_o = nullptr; }
    part_ml_cap = 0;
  }

  void destroy() {
    if (d_descs) { (void)cudaFree(d_descs); d_descs = nullptr; }
    descs_cap = 0;
    max_sealed_blk = 0;
    free_part_fallback();
    h_descs.clear();
  }

  size_t bytes() const noexcept {
    size_t sum = 0;
    if (d_descs) sum += static_cast<size_t>(descs_cap) * sizeof(Kivi2BatchSlotDesc);
    if (part_ml_cap > 0) {
      sum += part_ml_cap * (2u + static_cast<size_t>(glimmer_attn::kHd)) * sizeof(float);
    }
    return sum;
  }
};

static inline int32_t kivi2_choose_batch_splits(
    int32_t max_sealed_blk, int32_t n_active, int32_t hw_sms) {
  if (max_sealed_blk <= 0) return 1;
  const int32_t sms = std::max<int32_t>(1, hw_sms);
  const int32_t denom = std::max<int32_t>(1, n_active * glimmer_attn::kHkv);
  const int32_t target = (sms * 2 + denom - 1) / denom;
  return std::max<int32_t>(
      1, std::min<int32_t>({kMaxBatchSplits, max_sealed_blk, target}));
}

// Standalone helper for NVFP4-g16 high tier inside batch split-K kernel
__device__ __forceinline__ void kivi2_batch_warp_unpack_nvfp4_16_to_smem(
    uint16_t s_K[16][glimmer_attn::kHd + 8],
    uint16_t s_V[16][glimmer_attn::kHd + 8],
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

// =============================================================================
// 2. Batched NoPE QK-Norm + Per-Slot Row Stage into d_chunk_k/v[g_idx, b]
//    Grid: (n_active, kHq + kHkv), Block: 64
// =============================================================================

__global__ __launch_bounds__(64, 4)
void k_kivi2_rt_qknorm_stage_batch(
    const __nv_bfloat16* __restrict__ qkvg_in,      // [n_active, kQkvGateDim]
    __nv_bfloat16* __restrict__       q_out,        // [n_active, kHq, 128]
    __nv_bfloat16* __restrict__       stage_k_out,  // [n_active, kHkv, 128] (layer offset)
    __nv_bfloat16* __restrict__       stage_v_out,  // [n_active, kHkv, 128] (layer offset)
    int32_t                           n_active,
    float                             eps) {
  const int32_t b    = static_cast<int32_t>(blockIdx.x);
  const int32_t by   = static_cast<int32_t>(blockIdx.y);
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  if (b >= n_active) return;

  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int32_t d0   = tid;
  const int32_t d1   = tid + 64;

  __shared__ float s_w[2];

  if (by < glimmer_attn::kHq) {
    const __nv_bfloat16* src =
        qkvg_in + static_cast<int64_t>(b) * glimmer_attn::kQkvGateDim + by * glimmer_attn::kHd;
    __nv_bfloat16* dst =
        q_out + (static_cast<int64_t>(b) * glimmer_attn::kHq + by) * glimmer_attn::kHd;
    const float x0 = glimmer_attn::bf16_to_f32(__ldg(src + d0));
    const float x1 = glimmer_attn::bf16_to_f32(__ldg(src + d1));
    float sq = glimmer_attn::warp_reduce_sum(x0 * x0 + x1 * x1);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / static_cast<float>(glimmer_attn::kHd)) + eps);
    dst[d0] = glimmer_attn::f32_to_bf16(x0 * inv);
    dst[d1] = glimmer_attn::f32_to_bf16(x1 * inv);
  } else {
    const int32_t h_kv = by - glimmer_attn::kHq;
    const __nv_bfloat16* k_src =
        qkvg_in + static_cast<int64_t>(b) * glimmer_attn::kQkvGateDim +
        glimmer_attn::kQDim + h_kv * glimmer_attn::kHd;
    const __nv_bfloat16* v_src = k_src + glimmer_attn::kKvDim;
    const float kx0 = glimmer_attn::bf16_to_f32(__ldg(k_src + d0));
    const float kx1 = glimmer_attn::bf16_to_f32(__ldg(k_src + d1));
    const __nv_bfloat16 vb0 = __ldg(v_src + d0);
    const __nv_bfloat16 vb1 = __ldg(v_src + d1);
    float ksq = glimmer_attn::warp_reduce_sum(kx0 * kx0 + kx1 * kx1);
    if (lane == 0) s_w[warp] = ksq;
    __syncthreads();
    const float kinv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / static_cast<float>(glimmer_attn::kHd)) + eps);
    const int64_t dst_off =
        (static_cast<int64_t>(b) * glimmer_attn::kHkv + h_kv) * glimmer_attn::kHd;
    stage_k_out[dst_off + d0] = glimmer_attn::f32_to_bf16(kx0 * kinv);
    stage_k_out[dst_off + d1] = glimmer_attn::f32_to_bf16(kx1 * kinv);
    stage_v_out[dst_off + d0] = vb0;
    stage_v_out[dst_off + d1] = vb1;
  }
}

// =============================================================================
// 3. Batched Tensor Core Split-K Decode (KIVI-2 & keepkv 20/80, 0B spills)
//    Grid: (n_splits, kHkv, n_active), Block: 128 (4 warps x 16 tok / blk64)
//    Handles heterogeneous per-slot n_sealed_blk cleanly via early return.
// =============================================================================

template <bool IS_KEEPKV, bool HI_IS_KIVI4>
__global__ void __launch_bounds__(128, 2)
k_kivi2_rt_attn_decode_batch_splitk(
    const __nv_bfloat16* __restrict__       d_q,       // [n_active, kHq, 128]
    const Kivi2BatchSlotDesc* __restrict__  d_descs,   // [n_active]
    int32_t                                 g_idx,
    float* __restrict__                     d_part_m,  // [n_active, kHq, n_splits]
    float* __restrict__                     d_part_l,  // [n_active, kHq, n_splits]
    float* __restrict__                     d_part_o,  // [n_active, kHq, n_splits, 128]
    int32_t                                 n_splits,
    float                                   attn_scale) {
  constexpr int32_t kHd       = glimmer_attn::kHd;
  constexpr int32_t kHq       = glimmer_attn::kHq;
  constexpr int32_t kGqaRatio = glimmer_attn::kGqaRatio;
  constexpr float   kLog2E    = glimmer_attn::kLog2E;

  const int32_t sp      = static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv    = static_cast<int32_t>(blockIdx.y);
  const int32_t b       = static_cast<int32_t>(blockIdx.z);
  const int32_t tid     = static_cast<int32_t>(threadIdx.x);
  const int32_t warp    = tid >> 5;
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid4    = lane & 3;

  const Kivi2BatchSlotDesc desc = d_descs[b];
  const int32_t n_sealed_blk = desc.n_sealed_blk;
  const int32_t blks_per_split = (n_sealed_blk + n_splits - 1) / n_splits;
  const int32_t b_beg = (n_sealed_blk > 0) ? (sp * blks_per_split) : 0;
  const int32_t b_end = (n_sealed_blk > 0) ? min(n_sealed_blk, b_beg + blks_per_split) : 0;

  if (b_beg >= b_end) {
    if (warp == 0 && tid4 == 0) {
      const int32_t h0 = h_kv * kGqaRatio + groupID;
      const int64_t i0 = (static_cast<int64_t>(b) * kHq + h0) * n_splits + sp;
      const int64_t i1 = (static_cast<int64_t>(b) * kHq + h0 + 8) * n_splits + sp;
      d_part_m[i0] = -1.0e30f;
      d_part_l[i0] = 0.0f;
      d_part_m[i1] = -1.0e30f;
      d_part_l[i1] = 0.0f;
    }
    return;
  }

  const glimmer_kivi2::Kivi2Block64KV* d_k2_layer =
      desc.k2_layer_base
          ? (desc.k2_layer_base + static_cast<size_t>(g_idx) * desc.k2_layer_stride)
          : nullptr;
  const glimmer_kivi2::Kivi4Block64KV* d_k4_layer = nullptr;
  const glimmer_attn::NVFP4Block16KV* d_nv4_layer = nullptr;
  const uint8_t* d_blk_tier = nullptr;
  const uint32_t* d_blk_phys = nullptr;
  if constexpr (IS_KEEPKV) {
    d_blk_tier = desc.d_blk_tier;
    d_blk_phys = desc.d_blk_phys;
    if constexpr (HI_IS_KIVI4) {
      d_k4_layer = desc.k4_layer_base
                       ? (desc.k4_layer_base + static_cast<size_t>(g_idx) * desc.k4_layer_stride)
                       : nullptr;
    } else {
      d_nv4_layer = desc.nv4_layer_base
                        ? (desc.nv4_layer_base + static_cast<size_t>(g_idx) * desc.nv4_layer_stride)
                        : nullptr;
    }
  }

  static constexpr int32_t kStride = kHd + 8;
  __shared__ uint16_t s_Q[kGqaRatio][kStride];
  __shared__ union {
    struct { uint16_t K[4][16][kStride]; uint16_t V[4][16][kStride]; } kv;
    struct { float o[4][kGqaRatio][kHd]; float m[4][kGqaRatio]; float l[4][kGqaRatio]; } red;
  } sm;

  const __nv_bfloat16* q_tok =
      d_q + (static_cast<int64_t>(b) * kHq + h_kv * kGqaRatio) * kHd;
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

  for (int32_t blk = b_beg; blk < b_end; ++blk) {
    if constexpr (IS_KEEPKV) {
      const uint8_t tier = __ldg(&d_blk_tier[blk]);
      const uint32_t phys = __ldg(&d_blk_phys[blk]);
      if (tier != 0u) {
        if constexpr (HI_IS_KIVI4) {
          const auto& ht = d_k4_layer[phys].head[h_kv];
          glimmer_kivi2::kivi4_warp_unpack_k16_to_smem(sm.kv.K[warp], ht, warp, lane);
          glimmer_kivi2::kivi4_warp_unpack_v16_to_smem(sm.kv.V[warp], ht, warp, lane);
        } else {
          kivi2_batch_warp_unpack_nvfp4_16_to_smem(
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
    const int64_t idx = (static_cast<int64_t>(b) * kHq + h) * n_splits + sp;
    if (tid == 0) { d_part_m[idx] = ma; d_part_l[idx] = la; }
    d_part_o[idx * kHd + tid] = oa;
  }
}

// =============================================================================
// 4. Batched Split-K Merge + Exact BF16 Tail + Staged Row b + Sigmoid Gate
//    Grid: (kHq, n_active), Block: 128
// =============================================================================

__global__ __launch_bounds__(128, 4)
void k_kivi2_rt_reduce_tail_gate_batch(
    const float* __restrict__              d_part_m,       // [n_active, kHq, n_splits]
    const float* __restrict__              d_part_l,       // [n_active, kHq, n_splits]
    const float* __restrict__              d_part_o,       // [n_active, kHq, n_splits, 128]
    const __nv_bfloat16* __restrict__      d_q,            // [n_active, kHq, 128]
    const Kivi2BatchSlotDesc* __restrict__ d_descs,        // [n_active]
    const __nv_bfloat16* __restrict__      d_chunk_k_l,    // [n_active, kHkv, 128]
    const __nv_bfloat16* __restrict__      d_chunk_v_l,    // [n_active, kHkv, 128]
    const __nv_bfloat16* __restrict__      d_gate,         // [n_active, gate_stride]
    int32_t                                gate_stride,
    __nv_bfloat16* __restrict__            d_attn_out,     // [n_active, kHq, 128]
    __half* __restrict__                   d_pre_f16,      // optional [n_active, kHq, 128]
    int32_t                                g_idx,
    int32_t                                n_splits,
    int32_t                                track_h2o,
    float                                  attn_scale) {
  constexpr int32_t kHd       = glimmer_attn::kHd;
  constexpr int32_t kHq       = glimmer_attn::kHq;
  constexpr int32_t kHkv      = glimmer_attn::kHkv;
  constexpr int32_t kGqaRatio = glimmer_attn::kGqaRatio;
  constexpr int32_t kBlkTok   = glimmer_kivi2::kBlkTok;
  constexpr float   kLog2E    = glimmer_attn::kLog2E;

  const int32_t h    = static_cast<int32_t>(blockIdx.x);
  const int32_t b    = static_cast<int32_t>(blockIdx.y);
  const int32_t h_kv = h / kGqaRatio;
  const int32_t d    = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = d >> 5;
  const int32_t lane = d & 31;

  const Kivi2BatchSlotDesc desc = d_descs[b];
  const int32_t tail_len = desc.tail_len;
  const size_t tail_layer_off = static_cast<size_t>(g_idx) * kBlkTok * kHkv * kHd;
  const __nv_bfloat16* tk = desc.d_tail_k + tail_layer_off;
  const __nv_bfloat16* tv = desc.d_tail_v + tail_layer_off;
  const __nv_bfloat16* ck = d_chunk_k_l + (static_cast<size_t>(b) * kHkv + h_kv) * kHd;
  const __nv_bfloat16* cv = d_chunk_v_l + (static_cast<size_t>(b) * kHkv + h_kv) * kHd;

  float ma = -1.0e30f;
  float la = 0.0f;
  float oa = 0.0f;
  const int64_t base = (static_cast<int64_t>(b) * kHq + h) * n_splits;
  for (int32_t s = 0; s < n_splits; ++s) {
    const float ls = d_part_l[base + s];
    if (ls > 0.0f) {
      const float ms = d_part_m[base + s];
      const float m_new = fmaxf(ma, ms);
      const float w_old = (la > 0.0f) ? exp2f(ma - m_new) : 0.0f;
      const float w_new = exp2f(ms - m_new);
      la = la * w_old + ls * w_new;
      oa = fmaf(d_part_o[(base + s) * kHd + d], w_new, oa * w_old);
      ma = m_new;
    }
  }

  const int64_t q_off = (static_cast<int64_t>(b) * kHq + h) * kHd + d;
  const float qd = glimmer_attn::bf16_to_f32(__ldg(d_q + q_off)) * (attn_scale * kLog2E);
  const bool do_h2o = (track_h2o != 0) && (desc.d_tail_h2o != nullptr);

  __shared__ float s_w[4];
  __shared__ float s_sc[kBlkTok];
  const int32_t n_ext = tail_len + 1;
  for (int32_t t = 0; t < n_ext; ++t) {
    const __nv_bfloat16* k_row = (t < tail_len)
        ? (tk + (static_cast<size_t>(t) * kHkv + h_kv) * kHd)
        : ck;
    const __nv_bfloat16* v_row = (t < tail_len)
        ? (tv + (static_cast<size_t>(t) * kHkv + h_kv) * kHd)
        : cv;
    float prod = qd * glimmer_attn::bf16_to_f32(__ldg(k_row + d));
    prod = glimmer_attn::warp_reduce_sum(prod);
    if (lane == 0) s_w[warp] = prod;
    __syncthreads();
    const float sc = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]);
    if (do_h2o && d == 0) s_sc[t] = sc;
    const float m_new = fmaxf(ma, sc);
    const float w_old = (la > 0.0f) ? exp2f(ma - m_new) : 0.0f;
    const float p = exp2f(sc - m_new);
    la = la * w_old + p;
    oa = fmaf(p, glimmer_attn::bf16_to_f32(__ldg(v_row + d)), oa * w_old);
    ma = m_new;
    __syncthreads();
  }
  if (do_h2o && d == 0 && la > 0.0f) {
    const float inv_norm = 1.0f / (la * static_cast<float>(kHq));
    for (int32_t t = 0; t < n_ext; ++t) {
      atomicAdd(&desc.d_tail_h2o[t], exp2f(s_sc[t] - ma) * inv_norm);
    }
  }

  const float val = (la > 0.0f) ? (oa / la) : 0.0f;
  const int64_t g_off = static_cast<int64_t>(b) * gate_stride + h * kHd + d;
  const float gv = glimmer_attn::fast_sigmoid(glimmer_attn::bf16_to_f32(__ldg(d_gate + g_off)));
  const __nv_bfloat16 out_bf = glimmer_attn::f32_to_bf16(val * gv);
  d_attn_out[q_off] = out_bf;
  if (d_pre_f16 != nullptr) d_pre_f16[q_off] = glimmer_attn::bf16_to_f16_clamped(out_bf);
}

// =============================================================================
// 5. Batched Post-Layer-51 Velocity Update (keepkv20 + !use_h2o only)
//    Grid: (n_active), Block: 256. Fuses per-slot d_prev_h51 refresh!
// =============================================================================

__global__ __launch_bounds__(256, 4)
void k_kivi2_rt_compute_l51_vel_batch(
    const __nv_bfloat16* __restrict__      d_h,        // [n_active, kHidden]
    const Kivi2BatchSlotDesc* __restrict__ d_descs,    // [n_active]
    float* __restrict__                    d_vel_out,  // [n_active]
    int32_t                                n_active) {
  constexpr int32_t kHidden = glimmer_attn::kHidden;
  const int32_t b    = static_cast<int32_t>(blockIdx.x);
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  if (b >= n_active) return;

  const Kivi2BatchSlotDesc desc = d_descs[b];
  const __nv_bfloat16* cur = d_h + static_cast<int64_t>(b) * kHidden;
  __nv_bfloat16* prev = desc.d_prev_h51;

  if (desc.has_prev_h51 == 0) {
    if (tid == 0) d_vel_out[b] = 0.0f;
    for (int32_t i = tid; i < kHidden; i += 256) {
      prev[i] = cur[i];
    }
    return;
  }

  float sum_diff2 = 0.0f;
  float sum_prev2 = 0.0f;
  for (int32_t i = tid; i < kHidden; i += 256) {
    const float c = glimmer_attn::bf16_to_f32(__ldg(cur + i));
    const float p = glimmer_attn::bf16_to_f32(__ldg(prev + i));
    const float diff = c - p;
    sum_diff2 = fmaf(diff, diff, sum_diff2);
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
      d_vel_out[b] = sqrtf(td) / fmaxf(sqrtf(tp), 1.0e-6f);
    }
  }
  // Ensure every thread finished reading prev[] before overwriting prev[] with cur[].
  __syncthreads();
  for (int32_t i = tid; i < kHidden; i += 256) {
    prev[i] = cur[i];
  }
}

// =============================================================================
// 6. Batched Non-Sealing Tail Append across all 13 Global Layers in 1 Launch
//    Grid: (kNumGlobalLayers, kHkv, n_active), Block: 128
//    Slots with tail_len == 63 are skipped and sealed individually on host.
// =============================================================================

__global__ __launch_bounds__(128, 4)
void k_kivi2_rt_append_tail_batch(
    const Kivi2BatchSlotDesc* __restrict__ d_descs,      // [n_active]
    const __nv_bfloat16* __restrict__      d_chunk_k,    // [13, chunk_cap, 2, 128]
    const __nv_bfloat16* __restrict__      d_chunk_v,    // [13, chunk_cap, 2, 128]
    const float* __restrict__              d_chunk_vel,  // optional [chunk_cap]
    int32_t                                chunk_cap,
    int32_t                                n_active,
    int32_t                                track_h2o) {
  constexpr int32_t kHd     = glimmer_attn::kHd;
  constexpr int32_t kHkv    = glimmer_attn::kHkv;
  constexpr int32_t kBlkTok = glimmer_kivi2::kBlkTok;

  const int32_t g_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t hk    = static_cast<int32_t>(blockIdx.y);
  const int32_t b     = static_cast<int32_t>(blockIdx.z);
  const int32_t d     = static_cast<int32_t>(threadIdx.x);
  if (b >= n_active) return;

  const Kivi2BatchSlotDesc desc = d_descs[b];
  if (desc.tail_len >= kBlkTok - 1) return;

  const size_t src = ((static_cast<size_t>(g_idx) * chunk_cap + b) * kHkv + hk) * kHd + d;
  const size_t dst = ((static_cast<size_t>(g_idx) * kBlkTok + desc.tail_len) * kHkv + hk) * kHd + d;
  desc.d_tail_k[dst] = d_chunk_k[src];
  desc.d_tail_v[dst] = d_chunk_v[src];

  if (g_idx == 0 && hk == 0 && d == 0) {
    if (d_chunk_vel != nullptr && desc.d_tail_vel != nullptr) {
      desc.d_tail_vel[desc.tail_len] = d_chunk_vel[b];
    }
    if (track_h2o != 0 && desc.d_tail_h2o != nullptr) {
      const int32_t next_t = desc.tail_len + 1;
      if (next_t < kBlkTok) desc.d_tail_h2o[next_t] = 0.0f;
    }
  }
}

}  // namespace glimmer_kivi2_rt
#endif  // STRATA_GLIMMER_KIVI2_BATCH_CUH
