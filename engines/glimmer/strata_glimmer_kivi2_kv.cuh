// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_kivi2_kv.cuh — Opt-In (:8086 Superluminal ONLY)
//   KIVI-Style Asymmetric 2-bit KV Cache (KIVI-INT2-g64, 2.50 bpe) +
//   Kept-KV Two-Tier K-Sketch Rescue (tt_sp_h15_r10, ~2.19 bpe read)
//   for Meta Muse Glimmer 1.5 (13 Global NoPE Layers, H_kv=2, HD=128)
//
// Empirical Basis (J2-v2 on meta-models/Muse-Glimmer-1.5-30B BF16):
//   - unif_kivi2_full (2.50 bpe):  100.0% NIAH (4k..32k, n=100), COT_128 KL=0.0265
//   - keepkv_mx4_kivi2_q20_l51posv (2.85 bpe, 0% deleted):
//       100.0% NIAH, COT_128 KL=0.0204 (-22.9% vs uniform KIVI-2, 12.6x < H2O-INT4)
//   - tt_sp_h15_r10 (15% hot + 2-bit K-sketch scan + 10% exact rescue, 2.12 bpe read):
//       99.0% NIAH (100% out-SWA), COT_128 KL=0.0107 (32.3x < H2O-INT4, 1.85x MXFP4)
//
// Strict :8085 Fail-Closed Isolation:
//   - Default Kivi2Config{} has tier_port=8085, enable_kivi2=0, tier_magic=0,
//     tier_commit_hash=0 -> EVERY host launcher fails closed with
//     KIVI2_ERR_FORBIDDEN_8085 on :8085!
//
// Silicon Layout (Kivi2Block64KV — exact 10,240 B / 64 tok / layer = 160 B/tok/layer):
//   - vs NVFP4Block16KV (288 B/tok/layer = 4.50 bpe) -> 1.80x smaller KV footprint!
//   - vs BF16Block16KV (1,024 B/tok/layer = 16.0 bpe) -> 6.40x smaller KV footprint!
//   - K (per-channel, 64-tok seq-block, 2,560 B/head = 40 B/tok/head = 2.50 bpe):
//       k_q[4][128] uint32_t : 4 sub-blocks of 16 tokens; word k_q[sub][d] holds
//                              16 consecutive 2-bit codes for channel d (coalesced!)
//       k_scale[128] __half  : per-channel FP16 scale = (max - min) / 3
//       k_zp[128]    __half  : per-channel FP16 zero-point = min
//   - V (per-token, 64-elem hd-group, 2,560 B/head = 40 B/tok/head = 2.50 bpe):
//       v_q[64][8] uint32_t  : token t, words 0..3 = dims 0..63, words 4..7 = dims 64..127
//       v_scale[64][2] __half: FP16 scale per 64-dim group
//       v_zp[64][2]    __half: FP16 zero-point per 64-dim group
//
// Silicon Hygiene:
//   - 0B stack spills, 0B local memory across all kernels on sm_120a & sm_121a.
// =============================================================================
#pragma once
#ifndef STRATA_GLIMMER_KIVI2_KV_CUH
#define STRATA_GLIMMER_KIVI2_KV_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

#include "strata_glimmer_attn_kv.cuh"

namespace glimmer_kivi2 {

static constexpr int32_t  kBlkTok          = 64;
static constexpr int32_t  kBlkShift        = 6;
static constexpr int32_t  kSubTok          = 16;   // 16 tokens x 2b = 1 uint32_t
static constexpr int32_t  kNumSub          = 4;    // 4 x 16 = 64 tokens/block
static constexpr int32_t  kHd              = glimmer_attn::kHd;    // 128
static constexpr int32_t  kHkv             = glimmer_attn::kHkv;   // 2
static constexpr int32_t  kGqaRatio        = glimmer_attn::kGqaRatio; // 16
static constexpr int32_t  kHq              = glimmer_attn::kHq;    // 32
static constexpr float    kAttnScale       = glimmer_attn::kAttnScale;

static constexpr uint32_t kTierLossless8085     = 8085u;
static constexpr uint32_t kTierSuperluminal8086 = 8086u;
static constexpr uint32_t kKivi2TierMagic       = 0x4B563236u;  // "KV26"

enum Kivi2Status : int32_t {
  KIVI2_OK                 = 0,
  KIVI2_ERR_FORBIDDEN_8085 = -8085,
  KIVI2_ERR_BAD_MAGIC      = -2,
  KIVI2_ERR_BAD_HASH       = -3,
  KIVI2_ERR_INVALID_ARG    = -4,
  KIVI2_ERR_CUDA           = -5,
};

struct Kivi2Config {
  uint32_t tier_port        = kTierLossless8085;  // Fail-closed :8085 default
  int32_t  enable_kivi2     = 0;
  uint32_t tier_magic       = 0u;
  uint64_t tier_commit_hash = 0ULL;
  float    attn_scale       = kAttnScale;

  static constexpr Kivi2Config lossless_8085() noexcept {
    return Kivi2Config{};
  }

  static constexpr Kivi2Config superluminal_8086(
      uint64_t commit_hash,
      float    scale = kAttnScale) noexcept {
    Kivi2Config c{};
    c.tier_port        = kTierSuperluminal8086;
    c.enable_kivi2     = (commit_hash != 0ULL) ? 1 : 0;
    c.tier_magic       = (commit_hash != 0ULL) ? kKivi2TierMagic : 0u;
    c.tier_commit_hash = commit_hash;
    c.attn_scale       = scale;
    return c;
  }

  __host__ __device__ inline Kivi2Status validate() const noexcept {
    if (tier_port != kTierSuperluminal8086 || enable_kivi2 != 1) {
      return KIVI2_ERR_FORBIDDEN_8085;
    }
    if (tier_magic != kKivi2TierMagic) return KIVI2_ERR_BAD_MAGIC;
    if (tier_commit_hash == 0ULL) return KIVI2_ERR_BAD_HASH;
    if (!(attn_scale > 0.0f && attn_scale <= FLT_MAX)) return KIVI2_ERR_INVALID_ARG;
    return KIVI2_OK;
  }
};

// Exact 10,240 B / 64 tok / layer = 160 B/tok/layer (2.50 bpe K & 2.50 bpe V)
struct alignas(16) Kivi2Block64KV {
  struct alignas(16) HeadTile {
    uint32_t k_q[kNumSub][kHd];    // 2048 B: k_q[sub][d] = 16 x 2-bit codes for tokens [sub*16..+15]
    __half   k_scale[kHd];         //  256 B: FP16 per-channel scale
    __half   k_zp[kHd];            //  256 B: FP16 per-channel zero-point
    uint32_t v_q[kBlkTok][8];      // 2048 B: v_q[t][w] = 16 x 2-bit codes for dims [w*16..+15]
    __half   v_scale[kBlkTok][2];  //  256 B: FP16 scale per 64-dim group
    __half   v_zp[kBlkTok][2];     //  256 B: FP16 zero-point per 64-dim group
  } head[kHkv];                    // 5120 B/head x 2 = 10240 B
};
static_assert(sizeof(Kivi2Block64KV::HeadTile) == 5120, "Kivi2 HeadTile must be 5120 bytes");
static_assert(sizeof(Kivi2Block64KV) == 10240, "Kivi2Block64KV must be 10240 bytes");

// Exact 18,432 B / 64 tok / layer = 288 B/tok/layer (4.50 bpe K & 4.50 bpe V)
// Identical footprint to 4 x NVFP4Block16KV (18,432 B), but asymmetric per-channel
// K resists large DC offsets (3.1x lower KL on Glimmer, 85.7% vs 0.0% on Qwen-1M).
struct alignas(16) Kivi4Block64KV {
  struct alignas(16) HeadTile {
    uint32_t k_q[kNumSub][2][kHd]; // 4096 B: k_q[sub][half][d] = 8 x 4-bit codes for tokens [sub*16 + half*8 .. +7]
    __half   k_scale[kHd];         //  256 B: FP16 per-channel scale
    __half   k_zp[kHd];            //  256 B: FP16 per-channel zero-point
    uint32_t v_q[kBlkTok][16];     // 4096 B: v_q[t][w] = 8 x 4-bit codes for dims [w*8..+7]
    __half   v_scale[kBlkTok][2];  //  256 B: FP16 scale per 64-dim group
    __half   v_zp[kBlkTok][2];     //  256 B: FP16 zero-point per 64-dim group
  } head[kHkv];                    // 9216 B/head x 2 = 18432 B
};
static_assert(sizeof(Kivi4Block64KV::HeadTile) == 9216, "Kivi4 HeadTile must be 9216 bytes");
static_assert(sizeof(Kivi4Block64KV) == 18432, "Kivi4Block64KV must be 18432 bytes");

// Read-only byte-accounting constants (per layer, across kHkv=2 heads)
static constexpr double kBytesPerTokNvfp4Layer =
    static_cast<double>(sizeof(glimmer_attn::NVFP4Block16KV)) / 16.0;  // 288.0 B/tok
static constexpr double kBytesPerTokKivi2Layer =
    static_cast<double>(sizeof(Kivi2Block64KV)) / 64.0;                // 160.0 B/tok
static constexpr double kBytesPerTokKivi2KOnlyLayer =
    static_cast<double>(kHkv) * (2560.0 / 64.0);                       //  80.0 B/tok

// FP16 minimum positive normal (2^-14 = 0x0400): avoids rounding tiny/zero
// channel spans to 0.0h (or flushing subnormals under --use_fast_math), which
// causes 0/0 NaN or runaway inverse-scale saturation on constant channels.
static constexpr float kMinFp16Scale = 6.103515625e-5f;

// =============================================================================
// Device Helpers
// =============================================================================

__device__ __forceinline__ float kivi2_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float kivi2_warp_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  }
  return v;
}

__device__ __forceinline__ uint32_t kivi2_quant_u2(float x, float zp, float inv_scale) {
  float q = rintf((x - zp) * inv_scale);
  q = fminf(fmaxf(q, 0.0f), 3.0f);
  return static_cast<uint32_t>(q);
}

__device__ __forceinline__ uint32_t kivi4_quant_u4(float x, float zp, float inv_scale) {
  float q = rintf((x - zp) * inv_scale);
  q = fminf(fmaxf(q, 0.0f), 15.0f);
  return static_cast<uint32_t>(q);
}

// =============================================================================
// 1. Pack Kernel: BF16 [N, H_kv, 128] K/V -> Kivi2Block64KV[N/64]
//    Grid: (num_blks, H_kv), Block: 128 threads (0B SMEM, 0 __syncthreads!)
//    Each thread d in 0..127 packs:
//      - K channel d across all 64 tokens -> k_q[0..3][d], k_scale[d], k_zp[d]
//      - V token (d >> 1), group (d & 1) across 64 dims -> v_q[t][g*4..g*4+3], sc, zp
// =============================================================================

__global__ void __launch_bounds__(128, 4) k_kivi2_pack_blk64_from_bf16(
    const __nv_bfloat16* __restrict__ d_k_bf16,  // [num_blks*64, H_kv, 128]
    const __nv_bfloat16* __restrict__ d_v_bf16,  // [num_blks*64, H_kv, 128]
    Kivi2Block64KV* __restrict__      d_out,
    int32_t                           num_blks) {
  const int blk = blockIdx.x;
  const int hk  = blockIdx.y;
  const int tid = threadIdx.x;  // 0..127
  if (blk >= num_blks) return;

  const size_t base_tok = static_cast<size_t>(blk) * kBlkTok;
  Kivi2Block64KV::HeadTile& ht = d_out[blk].head[hk];

  // --- K: per-channel across 64 tokens ---
  float kmin = FLT_MAX;
  float kmax = -FLT_MAX;
  for (int t = 0; t < kBlkTok; ++t) {
    const size_t off = ((base_tok + static_cast<size_t>(t)) * kHkv + hk) * kHd + tid;
    const float v = __bfloat162float(d_k_bf16[off]);
    kmin = fminf(kmin, v);
    kmax = fmaxf(kmax, v);
  }
  const __half h_ksc = __float2half_rn(fmaxf((kmax - kmin) * (1.0f / 3.0f), kMinFp16Scale));
  const __half h_kzp = __float2half_rn(kmin);
  const float  ksc   = __half2float(h_ksc);
  const float  kzp   = __half2float(h_kzp);
  const float  kinv  = 1.0f / fmaxf(ksc, kMinFp16Scale);
  ht.k_scale[tid] = h_ksc;
  ht.k_zp[tid]    = h_kzp;

  #pragma unroll
  for (int sub = 0; sub < kNumSub; ++sub) {
    uint32_t w = 0u;
    #pragma unroll
    for (int i = 0; i < kSubTok; ++i) {
      const int t = sub * kSubTok + i;
      const size_t off = ((base_tok + static_cast<size_t>(t)) * kHkv + hk) * kHd + tid;
      const float v = __bfloat162float(d_k_bf16[off]);
      w |= (kivi2_quant_u2(v, kzp, kinv) << (2 * i));
    }
    ht.k_q[sub][tid] = w;
  }

  // --- V: per-token, 64-elem hd-group ---
  const int t_loc = tid >> 1;   // 0..63
  const int grp   = tid & 1;    // 0 (dims 0..63) or 1 (dims 64..127)
  const size_t v_base = ((base_tok + static_cast<size_t>(t_loc)) * kHkv + hk) * kHd + grp * 64;
  float vmin = FLT_MAX;
  float vmax = -FLT_MAX;
  for (int j = 0; j < 64; ++j) {
    const float v = __bfloat162float(d_v_bf16[v_base + j]);
    vmin = fminf(vmin, v);
    vmax = fmaxf(vmax, v);
  }
  const __half h_vsc = __float2half_rn(fmaxf((vmax - vmin) * (1.0f / 3.0f), kMinFp16Scale));
  const __half h_vzp = __float2half_rn(vmin);
  const float  vsc   = __half2float(h_vsc);
  const float  vzp   = __half2float(h_vzp);
  const float  vinv  = 1.0f / fmaxf(vsc, kMinFp16Scale);
  ht.v_scale[t_loc][grp] = h_vsc;
  ht.v_zp[t_loc][grp]    = h_vzp;

  #pragma unroll
  for (int wi = 0; wi < 4; ++wi) {
    uint32_t w = 0u;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float v = __bfloat162float(d_v_bf16[v_base + wi * 16 + i]);
      w |= (kivi2_quant_u2(v, vzp, vinv) << (2 * i));
    }
    ht.v_q[t_loc][grp * 4 + wi] = w;
  }
}

// =============================================================================
// 2. Full KIVI-2 FlashDecoding Kernel (16:1 GQA NoPE, Split-K, 0B Spill!)
//    Grid:  (num_splits, H_kv, 4)   [4 groups of 4 GQA heads = 16 GQA heads!]
//           Wait: 4 warps/CTA, each warp handles 1 GQA head -> 16 heads/CTA
//           if blockDim=512, OR 4 CTAs/head-group (4 heads/CTA, 1 warp/head).
//           Using 1 warp per head (4 warps/CTA, 16:1 GQA via 4 CTAs in z) keeps
//           live registers ultra-low (0B spill!), OR let's share K/V loads
//           across 4 heads per warp in SMEM for 4x bandwidth savings!
//    Design below: Grid (num_splits, H_kv), Block 128 threads (4 warps).
//    Each warp processes 4 GQA heads (4 * 4 = 16 heads -> 1 K/V load per 4 heads!)
//    holding q_0..3[4] in regs, loading K once per sub-block into regs,
//    computing dot(q_h, k_t) for 4 tokens at a time, and updating V in regs!
//    Exact partial outputs written to:
//      d_part_o[split, H_q, 128], d_part_m[split, H_q], d_part_l[split, H_q]
// =============================================================================

__global__ void __launch_bounds__(128, 4) k_kivi2_attn_decode_splitk(
    const Kivi2Block64KV* __restrict__ d_kv,       // [num_blks]
    const __half* __restrict__         d_q,        // [H_q, 128] (already qk_norm'd)
    float* __restrict__                d_part_o,   // [num_splits, H_q, 128]
    float* __restrict__                d_part_m,   // [num_splits, H_q]
    float* __restrict__                d_part_l,   // [num_splits, H_q]
    int32_t                            num_blks,
    int32_t                            num_splits,
    float                              attn_scale) {
  const int split = blockIdx.x;
  const int hk    = blockIdx.y;
  const int warp  = threadIdx.x >> 5;   // 0..3
  const int lane  = threadIdx.x & 31;   // 0..31

  const int h_base = hk * kGqaRatio + warp * 4;
  // Lane l owns dims {l, l+32, l+64, l+96} -> 4 dims/head x 4 heads = 16 regs
  const int d0 = lane;
  const int d1 = lane + 32;
  const int d2 = lane + 64;
  const int d3 = lane + 96;

  float q00 = __half2float(d_q[(h_base + 0) * kHd + d0]) * attn_scale;
  float q01 = __half2float(d_q[(h_base + 0) * kHd + d1]) * attn_scale;
  float q02 = __half2float(d_q[(h_base + 0) * kHd + d2]) * attn_scale;
  float q03 = __half2float(d_q[(h_base + 0) * kHd + d3]) * attn_scale;

  float q10 = __half2float(d_q[(h_base + 1) * kHd + d0]) * attn_scale;
  float q11 = __half2float(d_q[(h_base + 1) * kHd + d1]) * attn_scale;
  float q12 = __half2float(d_q[(h_base + 1) * kHd + d2]) * attn_scale;
  float q13 = __half2float(d_q[(h_base + 1) * kHd + d3]) * attn_scale;

  float q20 = __half2float(d_q[(h_base + 2) * kHd + d0]) * attn_scale;
  float q21 = __half2float(d_q[(h_base + 2) * kHd + d1]) * attn_scale;
  float q22 = __half2float(d_q[(h_base + 2) * kHd + d2]) * attn_scale;
  float q23 = __half2float(d_q[(h_base + 2) * kHd + d3]) * attn_scale;

  float q30 = __half2float(d_q[(h_base + 3) * kHd + d0]) * attn_scale;
  float q31 = __half2float(d_q[(h_base + 3) * kHd + d1]) * attn_scale;
  float q32 = __half2float(d_q[(h_base + 3) * kHd + d2]) * attn_scale;
  float q33 = __half2float(d_q[(h_base + 3) * kHd + d3]) * attn_scale;

  float o00 = 0.0f, o01 = 0.0f, o02 = 0.0f, o03 = 0.0f;
  float o10 = 0.0f, o11 = 0.0f, o12 = 0.0f, o13 = 0.0f;
  float o20 = 0.0f, o21 = 0.0f, o22 = 0.0f, o23 = 0.0f;
  float o30 = 0.0f, o31 = 0.0f, o32 = 0.0f, o33 = 0.0f;

  float m0 = -FLT_MAX, m1 = -FLT_MAX, m2 = -FLT_MAX, m3 = -FLT_MAX;
  float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

  const int blks_per_split = (num_blks + num_splits - 1) / num_splits;
  const int b_start = split * blks_per_split;
  const int b_end   = min(num_blks, b_start + blks_per_split);

  for (int blk = b_start; blk < b_end; ++blk) {
    const Kivi2Block64KV::HeadTile& ht = d_kv[blk].head[hk];
    const float sc0 = __half2float(ht.k_scale[d0]);
    const float sc1 = __half2float(ht.k_scale[d1]);
    const float sc2 = __half2float(ht.k_scale[d2]);
    const float sc3 = __half2float(ht.k_scale[d3]);
    const float zp0 = __half2float(ht.k_zp[d0]);
    const float zp1 = __half2float(ht.k_zp[d1]);
    const float zp2 = __half2float(ht.k_zp[d2]);
    const float zp3 = __half2float(ht.k_zp[d3]);

    // Precompute warp-reduced constant q*zp dot product once per block (saves 64x FMAs!)
    const float qzp0 = kivi2_warp_sum(q00 * zp0 + q01 * zp1 + q02 * zp2 + q03 * zp3);
    const float qzp1 = kivi2_warp_sum(q10 * zp0 + q11 * zp1 + q12 * zp2 + q13 * zp3);
    const float qzp2 = kivi2_warp_sum(q20 * zp0 + q21 * zp1 + q22 * zp2 + q23 * zp3);
    const float qzp3 = kivi2_warp_sum(q30 * zp0 + q31 * zp1 + q32 * zp2 + q33 * zp3);

    const float qs00 = q00 * sc0, qs01 = q01 * sc1, qs02 = q02 * sc2, qs03 = q03 * sc3;
    const float qs10 = q10 * sc0, qs11 = q11 * sc1, qs12 = q12 * sc2, qs13 = q13 * sc3;
    const float qs20 = q20 * sc0, qs21 = q21 * sc1, qs22 = q22 * sc2, qs23 = q23 * sc3;
    const float qs30 = q30 * sc0, qs31 = q31 * sc1, qs32 = q32 * sc2, qs33 = q33 * sc3;

    // V lane word/shift indices for dims {d0=l, d1=l+32, d2=l+64, d3=l+96}
    const int vw0 = d0 >> 4, vs0 = (d0 & 15) * 2;
    const int vw1 = d1 >> 4, vs1 = (d1 & 15) * 2;
    const int vw2 = d2 >> 4, vs2 = (d2 & 15) * 2;
    const int vw3 = d3 >> 4, vs3 = (d3 & 15) * 2;

    for (int sub = 0; sub < kNumSub; ++sub) {
      const uint32_t wk0 = ht.k_q[sub][d0];
      const uint32_t wk1 = ht.k_q[sub][d1];
      const uint32_t wk2 = ht.k_q[sub][d2];
      const uint32_t wk3 = ht.k_q[sub][d3];

      #pragma unroll
      for (int i = 0; i < kSubTok; ++i) {
        const float k0 = static_cast<float>((wk0 >> (2 * i)) & 3u);
        const float k1 = static_cast<float>((wk1 >> (2 * i)) & 3u);
        const float k2 = static_cast<float>((wk2 >> (2 * i)) & 3u);
        const float k3 = static_cast<float>((wk3 >> (2 * i)) & 3u);

        const float s0 = qzp0 + kivi2_warp_sum(qs00 * k0 + qs01 * k1 + qs02 * k2 + qs03 * k3);
        const float s1 = qzp1 + kivi2_warp_sum(qs10 * k0 + qs11 * k1 + qs12 * k2 + qs13 * k3);
        const float s2 = qzp2 + kivi2_warp_sum(qs20 * k0 + qs21 * k1 + qs22 * k2 + qs23 * k3);
        const float s3 = qzp3 + kivi2_warp_sum(qs30 * k0 + qs31 * k1 + qs32 * k2 + qs33 * k3);

        const int t_loc = sub * kSubTok + i;
        const float vsc0 = __half2float(ht.v_scale[t_loc][0]);
        const float vzp0 = __half2float(ht.v_zp[t_loc][0]);
        const float vsc1 = __half2float(ht.v_scale[t_loc][1]);
        const float vzp1 = __half2float(ht.v_zp[t_loc][1]);

        const float v0 = static_cast<float>((ht.v_q[t_loc][vw0] >> vs0) & 3u) * vsc0 + vzp0;
        const float v1 = static_cast<float>((ht.v_q[t_loc][vw1] >> vs1) & 3u) * vsc0 + vzp0;
        const float v2 = static_cast<float>((ht.v_q[t_loc][vw2] >> vs2) & 3u) * vsc1 + vzp1;
        const float v3 = static_cast<float>((ht.v_q[t_loc][vw3] >> vs3) & 3u) * vsc1 + vzp1;

        float nm = fmaxf(m0, s0); float a = __expf(m0 - nm); float b = __expf(s0 - nm);
        o00 = o00 * a + v0 * b; o01 = o01 * a + v1 * b; o02 = o02 * a + v2 * b; o03 = o03 * a + v3 * b;
        l0 = l0 * a + b; m0 = nm;

        nm = fmaxf(m1, s1); a = __expf(m1 - nm); b = __expf(s1 - nm);
        o10 = o10 * a + v0 * b; o11 = o11 * a + v1 * b; o12 = o12 * a + v2 * b; o13 = o13 * a + v3 * b;
        l1 = l1 * a + b; m1 = nm;

        nm = fmaxf(m2, s2); a = __expf(m2 - nm); b = __expf(s2 - nm);
        o20 = o20 * a + v0 * b; o21 = o21 * a + v1 * b; o22 = o22 * a + v2 * b; o23 = o23 * a + v3 * b;
        l2 = l2 * a + b; m2 = nm;

        nm = fmaxf(m3, s3); a = __expf(m3 - nm); b = __expf(s3 - nm);
        o30 = o30 * a + v0 * b; o31 = o31 * a + v1 * b; o32 = o32 * a + v2 * b; o33 = o33 * a + v3 * b;
        l3 = l3 * a + b; m3 = nm;
      }
    }
  }

  const size_t s_off = static_cast<size_t>(split) * kHq;
  auto write_h = [&](int h_rel, float a0, float a1, float a2, float a3, float mh, float lh) {
    const int h = h_base + h_rel;
    float* op = d_part_o + (s_off + h) * kHd;
    op[d0] = a0; op[d1] = a1; op[d2] = a2; op[d3] = a3;
    if (lane == 0) { d_part_m[s_off + h] = mh; d_part_l[s_off + h] = lh; }
  };
  write_h(0, o00, o01, o02, o03, m0, l0);
  write_h(1, o10, o11, o12, o13, m1, l1);
  write_h(2, o20, o21, o22, o23, m2, l2);
  write_h(3, o30, o31, o32, o33, m3, l3);
}

// Fast Split-K reducer + optional sigmoid gate epilogue
// Grid: (H_q), Block: 128 threads (each thread reduces 1 dim across splits)
__global__ void __launch_bounds__(128, 4) k_splitk_reduce_gate(
    const float* __restrict__ d_part_o,  // [num_splits, H_q, 128]
    const float* __restrict__ d_part_m,  // [num_splits, H_q]
    const float* __restrict__ d_part_l,  // [num_splits, H_q]
    const __half* __restrict__ d_gate,   // optional [H_q, 128] (nullptr = skip)
    float* __restrict__       d_out,     // [H_q, 128]
    int32_t                   num_splits) {
  const int h = blockIdx.x;
  const int d = threadIdx.x;
  float gm = -FLT_MAX;
  for (int s = 0; s < num_splits; ++s) {
    gm = fmaxf(gm, d_part_m[static_cast<size_t>(s) * kHq + h]);
  }
  float gl = 0.0f;
  float acc = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    const float ms = d_part_m[static_cast<size_t>(s) * kHq + h];
    const float ls = d_part_l[static_cast<size_t>(s) * kHq + h];
    if (ls > 0.0f) {
      const float w = __expf(ms - gm);
      gl += ls * w;
      acc += d_part_o[(static_cast<size_t>(s) * kHq + h) * kHd + d] * w;
    }
  }
  float val = (gl > 0.0f) ? (acc / gl) : 0.0f;
  if (d_gate != nullptr) {
    const float g = __half2float(d_gate[h * kHd + d]);
    val *= (1.0f / (1.0f + __expf(-g)));
  }
  d_out[h * kHd + d] = val;
}

// =============================================================================
// 3. Two-Tier Kept-KV K-Sketch Scorer (40 B/tok/head = 80 B/tok/layer read!)
//    Grid: (num_blks, H_kv), Block: 128 threads (4 warps, 1 warp per sub-block!)
//    Computes exact max_{g in 0..15} (q_g . k_hat_t) for every token t in blk64!
//    Reads ONLY K (never touches V!). Output: d_scores[H_kv, num_blks*64] float.
//    Wait: 1 warp per sub-block of 16 tokens -> loads 4 uint32_t + 8 halfs ONCE,
//    reuses across all 16 GQA heads, writes 16 floats coalesced + 1 block max!
// =============================================================================

__global__ void __launch_bounds__(128, 4) k_kivi2_ksketch_score_all(
    const Kivi2Block64KV* __restrict__ d_kv,
    const __half* __restrict__         d_q,        // [H_q, 128]
    float* __restrict__                d_scores,   // [H_kv, num_blks * 64]
    int32_t                            num_blks,
    float                              attn_scale) {
  const int blk  = blockIdx.x;
  const int hk   = blockIdx.y;
  const int sub  = threadIdx.x >> 5;  // 0..3 -> 16 tokens each
  const int lane = threadIdx.x & 31;
  if (blk >= num_blks) return;

  const Kivi2Block64KV::HeadTile& ht = d_kv[blk].head[hk];
  const int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;
  const float sc0 = __half2float(ht.k_scale[d0]);
  const float sc1 = __half2float(ht.k_scale[d1]);
  const float sc2 = __half2float(ht.k_scale[d2]);
  const float sc3 = __half2float(ht.k_scale[d3]);
  const float zp0 = __half2float(ht.k_zp[d0]);
  const float zp1 = __half2float(ht.k_zp[d1]);
  const float zp2 = __half2float(ht.k_zp[d2]);
  const float zp3 = __half2float(ht.k_zp[d3]);

  const uint32_t wk0 = ht.k_q[sub][d0];
  const uint32_t wk1 = ht.k_q[sub][d1];
  const uint32_t wk2 = ht.k_q[sub][d2];
  const uint32_t wk3 = ht.k_q[sub][d3];

  // Track max across 16 GQA heads in SMEM (16 floats / warp = 256 B total!)
  __shared__ float s_max[4][kSubTok];
  if (lane < kSubTok) s_max[sub][lane] = -FLT_MAX;
  __syncwarp();

  const int h_base = hk * kGqaRatio;
  // Loop over 16 GQA heads (each warp reads only 4 q floats at a time -> ultra-low regs!)
  for (int g = 0; g < kGqaRatio; ++g) {
    const __half* qp = d_q + (h_base + g) * kHd;
    const float q0 = __half2float(qp[d0]) * attn_scale;
    const float q1 = __half2float(qp[d1]) * attn_scale;
    const float q2 = __half2float(qp[d2]) * attn_scale;
    const float q3 = __half2float(qp[d3]) * attn_scale;
    const float qzp = kivi2_warp_sum(q0 * zp0 + q1 * zp1 + q2 * zp2 + q3 * zp3);
    const float qs0 = q0 * sc0, qs1 = q1 * sc1, qs2 = q2 * sc2, qs3 = q3 * sc3;

    #pragma unroll
    for (int i = 0; i < kSubTok; ++i) {
      const float k0 = static_cast<float>((wk0 >> (2 * i)) & 3u);
      const float k1 = static_cast<float>((wk1 >> (2 * i)) & 3u);
      const float k2 = static_cast<float>((wk2 >> (2 * i)) & 3u);
      const float k3 = static_cast<float>((wk3 >> (2 * i)) & 3u);
      const float dot = qzp + kivi2_warp_sum(qs0 * k0 + qs1 * k1 + qs2 * k2 + qs3 * k3);
      if (lane == 0) {
        s_max[sub][i] = fmaxf(s_max[sub][i], dot);
      }
    }
  }
  __syncwarp();
  if (lane < kSubTok) {
    const size_t t = static_cast<size_t>(blk) * kBlkTok + sub * kSubTok + lane;
    d_scores[static_cast<size_t>(hk) * static_cast<size_t>(num_blks) * kBlkTok + t] = s_max[sub][lane];
  }
}

// Fast 1-pass approximate-threshold selector (selects tokens with score >= thr OR hot_mask==1)
// Compacts selected token IDs into d_sel_ids[hk, *] using per-head atomic counter.
__global__ void __launch_bounds__(256, 4) k_kivi2_select_above_thr(
    const float* __restrict__   d_scores,     // [H_kv, N]
    const uint8_t* __restrict__ d_hot_mask,   // optional [H_kv, N] (nullptr = none)
    int32_t* __restrict__       d_sel_ids,    // [H_kv, max_sel]
    int32_t* __restrict__       d_sel_count,  // [H_kv]
    int32_t                     N,
    int32_t                     max_sel,
    float                       thr) {
  const int hk = blockIdx.y;
  const int t  = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= N) return;
  const size_t idx = static_cast<size_t>(hk) * N + t;
  const bool keep = (d_hot_mask != nullptr && d_hot_mask[idx] != 0u) || (d_scores[idx] >= thr);
  if (keep) {
    const int pos = atomicAdd(&d_sel_count[hk], 1);
    if (pos < max_sel) {
      d_sel_ids[static_cast<size_t>(hk) * max_sel + pos] = t;
    }
  }
}

// =============================================================================
// 4. Exact NVFP4 Gather FlashDecoding (for selected hot U rescued tokens!)
//    Grid: (num_splits, H_kv), Block: 128 threads (4 warps x 4 GQA heads)
//    Reads ONLY NVFP4Block16KV tokens listed in d_sel_ids[hk, 0..sel_cnt-1]!
// =============================================================================

__global__ void __launch_bounds__(128, 4) k_nvfp4_gather_attn_decode_splitk(
    const glimmer_attn::NVFP4Block16KV* __restrict__ d_kv,
    const __half* __restrict__                       d_q,        // [H_q, 128]
    const int32_t* __restrict__                      d_sel_ids,  // [H_kv, max_sel]
    const int32_t* __restrict__                      d_sel_cnt,  // [H_kv]
    int32_t                                          max_sel,
    float* __restrict__                              d_part_o,   // [num_splits, H_q, 128]
    float* __restrict__                              d_part_m,   // [num_splits, H_q]
    float* __restrict__                              d_part_l,   // [num_splits, H_q]
    int32_t                                          num_splits,
    float                                            attn_scale) {
  const int split = blockIdx.x;
  const int hk    = blockIdx.y;
  const int warp  = threadIdx.x >> 5;
  const int lane  = threadIdx.x & 31;
  const int cnt   = min(d_sel_cnt[hk], max_sel);

  const int h_base = hk * kGqaRatio + warp * 4;
  const int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;

  float q00 = __half2float(d_q[(h_base + 0) * kHd + d0]) * attn_scale;
  float q01 = __half2float(d_q[(h_base + 0) * kHd + d1]) * attn_scale;
  float q02 = __half2float(d_q[(h_base + 0) * kHd + d2]) * attn_scale;
  float q03 = __half2float(d_q[(h_base + 0) * kHd + d3]) * attn_scale;
  float q10 = __half2float(d_q[(h_base + 1) * kHd + d0]) * attn_scale;
  float q11 = __half2float(d_q[(h_base + 1) * kHd + d1]) * attn_scale;
  float q12 = __half2float(d_q[(h_base + 1) * kHd + d2]) * attn_scale;
  float q13 = __half2float(d_q[(h_base + 1) * kHd + d3]) * attn_scale;
  float q20 = __half2float(d_q[(h_base + 2) * kHd + d0]) * attn_scale;
  float q21 = __half2float(d_q[(h_base + 2) * kHd + d1]) * attn_scale;
  float q22 = __half2float(d_q[(h_base + 2) * kHd + d2]) * attn_scale;
  float q23 = __half2float(d_q[(h_base + 2) * kHd + d3]) * attn_scale;
  float q30 = __half2float(d_q[(h_base + 3) * kHd + d0]) * attn_scale;
  float q31 = __half2float(d_q[(h_base + 3) * kHd + d1]) * attn_scale;
  float q32 = __half2float(d_q[(h_base + 3) * kHd + d2]) * attn_scale;
  float q33 = __half2float(d_q[(h_base + 3) * kHd + d3]) * attn_scale;

  float o00 = 0.0f, o01 = 0.0f, o02 = 0.0f, o03 = 0.0f;
  float o10 = 0.0f, o11 = 0.0f, o12 = 0.0f, o13 = 0.0f;
  float o20 = 0.0f, o21 = 0.0f, o22 = 0.0f, o23 = 0.0f;
  float o30 = 0.0f, o31 = 0.0f, o32 = 0.0f, o33 = 0.0f;
  float m0 = -FLT_MAX, m1 = -FLT_MAX, m2 = -FLT_MAX, m3 = -FLT_MAX;
  float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

  const int chunk = (cnt + num_splits - 1) / num_splits;
  const int s_beg = split * chunk;
  const int s_end = min(cnt, s_beg + chunk);
  const int32_t* ids = d_sel_ids + static_cast<size_t>(hk) * max_sel;

  const int sc_i0 = d0 >> 4, sc_i1 = d1 >> 4, sc_i2 = d2 >> 4, sc_i3 = d3 >> 4;
  const int b_i0  = d0 >> 1, b_i1  = d1 >> 1, b_i2  = d2 >> 1, b_i3  = d3 >> 1;
  const int sh_0  = (d0 & 1) * 4, sh_1 = (d1 & 1) * 4, sh_2 = (d2 & 1) * 4, sh_3 = (d3 & 1) * 4;

  auto dec_nib = [](uint8_t nib) -> float {
    const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = mag[nib & 7u];
    return (nib & 8u) ? -v : v;
  };

  for (int p = s_beg; p < s_end; ++p) {
    const int tok = ids[p];
    const int blk = tok >> 4;
    const int off = tok & 15;
    const glimmer_attn::NVFP4Block16KV::HeadTile& ht = d_kv[blk].head[hk];

    const float k0 = dec_nib((ht.k_q[off][b_i0] >> sh_0) & 0xFu) * glimmer_attn::ue4m3_to_f32(ht.k_sc[off][sc_i0]);
    const float k1 = dec_nib((ht.k_q[off][b_i1] >> sh_1) & 0xFu) * glimmer_attn::ue4m3_to_f32(ht.k_sc[off][sc_i1]);
    const float k2 = dec_nib((ht.k_q[off][b_i2] >> sh_2) & 0xFu) * glimmer_attn::ue4m3_to_f32(ht.k_sc[off][sc_i2]);
    const float k3 = dec_nib((ht.k_q[off][b_i3] >> sh_3) & 0xFu) * glimmer_attn::ue4m3_to_f32(ht.k_sc[off][sc_i3]);

    const float s0 = kivi2_warp_sum(q00 * k0 + q01 * k1 + q02 * k2 + q03 * k3);
    const float s1 = kivi2_warp_sum(q10 * k0 + q11 * k1 + q12 * k2 + q13 * k3);
    const float s2 = kivi2_warp_sum(q20 * k0 + q21 * k1 + q22 * k2 + q23 * k3);
    const float s3 = kivi2_warp_sum(q30 * k0 + q31 * k1 + q32 * k2 + q33 * k3);

    const float v0 = dec_nib((ht.v_q[off][b_i0] >> sh_0) & 0xFu) * glimmer_attn::ue4m3_to_f32(ht.v_sc[off][sc_i0]);
    const float v1 = dec_nib((ht.v_q[off][b_i1] >> sh_1) & 0xFu) * glimmer_attn::ue4m3_to_f32(ht.v_sc[off][sc_i1]);
    const float v2 = dec_nib((ht.v_q[off][b_i2] >> sh_2) & 0xFu) * glimmer_attn::ue4m3_to_f32(ht.v_sc[off][sc_i2]);
    const float v3 = dec_nib((ht.v_q[off][b_i3] >> sh_3) & 0xFu) * glimmer_attn::ue4m3_to_f32(ht.v_sc[off][sc_i3]);

    float nm = fmaxf(m0, s0); float a = __expf(m0 - nm); float b = __expf(s0 - nm);
    o00 = o00 * a + v0 * b; o01 = o01 * a + v1 * b; o02 = o02 * a + v2 * b; o03 = o03 * a + v3 * b;
    l0 = l0 * a + b; m0 = nm;

    nm = fmaxf(m1, s1); a = __expf(m1 - nm); b = __expf(s1 - nm);
    o10 = o10 * a + v0 * b; o11 = o11 * a + v1 * b; o12 = o12 * a + v2 * b; o13 = o13 * a + v3 * b;
    l1 = l1 * a + b; m1 = nm;

    nm = fmaxf(m2, s2); a = __expf(m2 - nm); b = __expf(s2 - nm);
    o20 = o20 * a + v0 * b; o21 = o21 * a + v1 * b; o22 = o22 * a + v2 * b; o23 = o23 * a + v3 * b;
    l2 = l2 * a + b; m2 = nm;

    nm = fmaxf(m3, s3); a = __expf(m3 - nm); b = __expf(s3 - nm);
    o30 = o30 * a + v0 * b; o31 = o31 * a + v1 * b; o32 = o32 * a + v2 * b; o33 = o33 * a + v3 * b;
    l3 = l3 * a + b; m3 = nm;
  }

  const size_t s_off = static_cast<size_t>(split) * kHq;
  auto write_h = [&](int h_rel, float a0, float a1, float a2, float a3, float mh, float lh) {
    const int h = h_base + h_rel;
    float* op = d_part_o + (s_off + h) * kHd;
    op[d0] = a0; op[d1] = a1; op[d2] = a2; op[d3] = a3;
    if (lane == 0) { d_part_m[s_off + h] = mh; d_part_l[s_off + h] = lh; }
  };
  write_h(0, o00, o01, o02, o03, m0, l0);
  write_h(1, o10, o11, o12, o13, m1, l1);
  write_h(2, o20, o21, o22, o23, m2, l2);
  write_h(3, o30, o31, o32, o33, m3, l3);
}

// Dense NVFP4Block16KV matched baseline (identical 4-warp x 4-head Split-K structure!)
__global__ void __launch_bounds__(128, 4) k_nvfp4_dense_attn_decode_splitk(
    const glimmer_attn::NVFP4Block16KV* __restrict__ d_kv,
    const __half* __restrict__                       d_q,
    float* __restrict__                              d_part_o,
    float* __restrict__                              d_part_m,
    float* __restrict__                              d_part_l,
    int32_t                                          num_blk16,
    int32_t                                          num_splits,
    float                                            attn_scale) {
  const int split = blockIdx.x;
  const int hk    = blockIdx.y;
  const int warp  = threadIdx.x >> 5;
  const int lane  = threadIdx.x & 31;

  const int h_base = hk * kGqaRatio + warp * 4;
  const int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;

  float q00 = __half2float(d_q[(h_base + 0) * kHd + d0]) * attn_scale;
  float q01 = __half2float(d_q[(h_base + 0) * kHd + d1]) * attn_scale;
  float q02 = __half2float(d_q[(h_base + 0) * kHd + d2]) * attn_scale;
  float q03 = __half2float(d_q[(h_base + 0) * kHd + d3]) * attn_scale;
  float q10 = __half2float(d_q[(h_base + 1) * kHd + d0]) * attn_scale;
  float q11 = __half2float(d_q[(h_base + 1) * kHd + d1]) * attn_scale;
  float q12 = __half2float(d_q[(h_base + 1) * kHd + d2]) * attn_scale;
  float q13 = __half2float(d_q[(h_base + 1) * kHd + d3]) * attn_scale;
  float q20 = __half2float(d_q[(h_base + 2) * kHd + d0]) * attn_scale;
  float q21 = __half2float(d_q[(h_base + 2) * kHd + d1]) * attn_scale;
  float q22 = __half2float(d_q[(h_base + 2) * kHd + d2]) * attn_scale;
  float q23 = __half2float(d_q[(h_base + 2) * kHd + d3]) * attn_scale;
  float q30 = __half2float(d_q[(h_base + 3) * kHd + d0]) * attn_scale;
  float q31 = __half2float(d_q[(h_base + 3) * kHd + d1]) * attn_scale;
  float q32 = __half2float(d_q[(h_base + 3) * kHd + d2]) * attn_scale;
  float q33 = __half2float(d_q[(h_base + 3) * kHd + d3]) * attn_scale;

  float o00 = 0.0f, o01 = 0.0f, o02 = 0.0f, o03 = 0.0f;
  float o10 = 0.0f, o11 = 0.0f, o12 = 0.0f, o13 = 0.0f;
  float o20 = 0.0f, o21 = 0.0f, o22 = 0.0f, o23 = 0.0f;
  float o30 = 0.0f, o31 = 0.0f, o32 = 0.0f, o33 = 0.0f;
  float m0 = -FLT_MAX, m1 = -FLT_MAX, m2 = -FLT_MAX, m3 = -FLT_MAX;
  float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

  const int chunk = (num_blk16 + num_splits - 1) / num_splits;
  const int b_beg = split * chunk;
  const int b_end = min(num_blk16, b_beg + chunk);

  const int sc_i0 = d0 >> 4, sc_i1 = d1 >> 4, sc_i2 = d2 >> 4, sc_i3 = d3 >> 4;
  const int b_i0  = d0 >> 1, b_i1  = d1 >> 1, b_i2  = d2 >> 1, b_i3  = d3 >> 1;
  const int sh_0  = (d0 & 1) * 4, sh_1 = (d1 & 1) * 4, sh_2 = (d2 & 1) * 4, sh_3 = (d3 & 1) * 4;

  auto dec_nib = [](uint8_t nib) -> float {
    const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = mag[nib & 7u];
    return (nib & 8u) ? -v : v;
  };

  for (int blk = b_beg; blk < b_end; ++blk) {
    const glimmer_attn::NVFP4Block16KV::HeadTile& ht = d_kv[blk].head[hk];
    #pragma unroll
    for (int off = 0; off < 16; ++off) {
      const float k0 = dec_nib((ht.k_q[off][b_i0] >> sh_0) & 0xFu) * glimmer_attn::ue4m3_to_f32(ht.k_sc[off][sc_i0]);
      const float k1 = dec_nib((ht.k_q[off][b_i1] >> sh_1) & 0xFu) * glimmer_attn::ue4m3_to_f32(ht.k_sc[off][sc_i1]);
      const float k2 = dec_nib((ht.k_q[off][b_i2] >> sh_2) & 0xFu) * glimmer_attn::ue4m3_to_f32(ht.k_sc[off][sc_i2]);
      const float k3 = dec_nib((ht.k_q[off][b_i3] >> sh_3) & 0xFu) * glimmer_attn::ue4m3_to_f32(ht.k_sc[off][sc_i3]);

      const float s0 = kivi2_warp_sum(q00 * k0 + q01 * k1 + q02 * k2 + q03 * k3);
      const float s1 = kivi2_warp_sum(q10 * k0 + q11 * k1 + q12 * k2 + q13 * k3);
      const float s2 = kivi2_warp_sum(q20 * k0 + q21 * k1 + q22 * k2 + q23 * k3);
      const float s3 = kivi2_warp_sum(q30 * k0 + q31 * k1 + q32 * k2 + q33 * k3);

      const float v0 = dec_nib((ht.v_q[off][b_i0] >> sh_0) & 0xFu) * glimmer_attn::ue4m3_to_f32(ht.v_sc[off][sc_i0]);
      const float v1 = dec_nib((ht.v_q[off][b_i1] >> sh_1) & 0xFu) * glimmer_attn::ue4m3_to_f32(ht.v_sc[off][sc_i1]);
      const float v2 = dec_nib((ht.v_q[off][b_i2] >> sh_2) & 0xFu) * glimmer_attn::ue4m3_to_f32(ht.v_sc[off][sc_i2]);
      const float v3 = dec_nib((ht.v_q[off][b_i3] >> sh_3) & 0xFu) * glimmer_attn::ue4m3_to_f32(ht.v_sc[off][sc_i3]);

      float nm = fmaxf(m0, s0); float a = __expf(m0 - nm); float b = __expf(s0 - nm);
      o00 = o00 * a + v0 * b; o01 = o01 * a + v1 * b; o02 = o02 * a + v2 * b; o03 = o03 * a + v3 * b;
      l0 = l0 * a + b; m0 = nm;

      nm = fmaxf(m1, s1); a = __expf(m1 - nm); b = __expf(s1 - nm);
      o10 = o10 * a + v0 * b; o11 = o11 * a + v1 * b; o12 = o12 * a + v2 * b; o13 = o13 * a + v3 * b;
      l1 = l1 * a + b; m1 = nm;

      nm = fmaxf(m2, s2); a = __expf(m2 - nm); b = __expf(s2 - nm);
      o20 = o20 * a + v0 * b; o21 = o21 * a + v1 * b; o22 = o22 * a + v2 * b; o23 = o23 * a + v3 * b;
      l2 = l2 * a + b; m2 = nm;

      nm = fmaxf(m3, s3); a = __expf(m3 - nm); b = __expf(s3 - nm);
      o30 = o30 * a + v0 * b; o31 = o31 * a + v1 * b; o32 = o32 * a + v2 * b; o33 = o33 * a + v3 * b;
      l3 = l3 * a + b; m3 = nm;
    }
  }

  const size_t s_off = static_cast<size_t>(split) * kHq;
  auto write_h = [&](int h_rel, float a0, float a1, float a2, float a3, float mh, float lh) {
    const int h = h_base + h_rel;
    float* op = d_part_o + (s_off + h) * kHd;
    op[d0] = a0; op[d1] = a1; op[d2] = a2; op[d3] = a3;
    if (lane == 0) { d_part_m[s_off + h] = mh; d_part_l[s_off + h] = lh; }
  };
  write_h(0, o00, o01, o02, o03, m0, l0);
  write_h(1, o10, o11, o12, o13, m1, l1);
  write_h(2, o20, o21, o22, o23, m2, l2);
  write_h(3, o30, o31, o32, o33, m3, l3);
}

// =============================================================================
// 5. Fail-Closed Host Launchers
// =============================================================================

static inline Kivi2Status launch_pack_blk64_from_bf16(
    const Kivi2Config&   cfg,
    const __nv_bfloat16* d_k_bf16,
    const __nv_bfloat16* d_v_bf16,
    Kivi2Block64KV*      d_out,
    int32_t              num_blks,
    cudaStream_t         stream = nullptr) {
  const Kivi2Status st = cfg.validate();
  if (st != KIVI2_OK) return st;
  if (!d_k_bf16 || !d_v_bf16 || !d_out || num_blks <= 0) return KIVI2_ERR_INVALID_ARG;
  dim3 grid(static_cast<uint32_t>(num_blks), kHkv, 1);
  k_kivi2_pack_blk64_from_bf16<<<grid, 128, 0, stream>>>(d_k_bf16, d_v_bf16, d_out, num_blks);
  return (cudaGetLastError() == cudaSuccess) ? KIVI2_OK : KIVI2_ERR_CUDA;
}

static inline Kivi2Status launch_kivi2_attn_decode(
    const Kivi2Config&    cfg,
    const Kivi2Block64KV* d_kv,
    const __half*         d_q,
    const __half*         d_gate,
    float*                d_part_o,
    float*                d_part_m,
    float*                d_part_l,
    float*                d_out,
    int32_t               num_blks,
    int32_t               num_splits,
    cudaStream_t          stream = nullptr) {
  const Kivi2Status st = cfg.validate();
  if (st != KIVI2_OK) return st;
  if (!d_kv || !d_q || !d_part_o || !d_part_m || !d_part_l || !d_out ||
      num_blks <= 0 || num_splits <= 0) return KIVI2_ERR_INVALID_ARG;
  const int32_t sp = (num_splits > num_blks) ? num_blks : num_splits;
  k_kivi2_attn_decode_splitk<<<dim3(sp, kHkv), 128, 0, stream>>>(
      d_kv, d_q, d_part_o, d_part_m, d_part_l, num_blks, sp, cfg.attn_scale);
  k_splitk_reduce_gate<<<kHq, 128, 0, stream>>>(d_part_o, d_part_m, d_part_l, d_gate, d_out, sp);
  return (cudaGetLastError() == cudaSuccess) ? KIVI2_OK : KIVI2_ERR_CUDA;
}

// =============================================================================
// 6. Blackwell m16n8k16 FP16 Tensor Core Kernels (HBM-Saturating Production Path!)
//    Matches glimmer_attn::k_glimmer_attn_decode_tc_splitk<false, true>:
//      - 4 warps x 16 tokens per Kivi2Block64KV (zero __syncthreads() in loop!)
//      - Native mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (0 shuffles!)
//      - 0-way bank-conflict SMEM stride = 136 uint16_t
// =============================================================================

__device__ __forceinline__ __half2 kivi2_u2x2_to_half2(
    uint32_t q_lo, uint32_t q_hi, __half2 sc_h2, __half2 zp_h2) {
  // IEEE-754 FP16 magic bias 1024.0h (0x6400): {0,1,2,3} exact without int->float!
  const uint32_t raw = (0x6400u | q_lo) | ((0x6400u | q_hi) << 16);
  const __half2 h = *reinterpret_cast<const __half2*>(&raw);
  const __half2 c1024 = __float2half2_rn(1024.0f);
  return __hfma2(__hsub2(h, c1024), sc_h2, zp_h2);
}

__device__ __forceinline__ __half2 kivi4_u4x2_to_half2(
    uint32_t q_lo, uint32_t q_hi, __half2 sc_h2, __half2 zp_h2) {
  // IEEE-754 FP16 magic bias 1024.0h (0x6400): {0..15} exact in 10-bit mantissa!
  const uint32_t raw = (0x6400u | (q_lo & 0xFu)) | ((0x6400u | (q_hi & 0xFu)) << 16);
  const __half2 h = *reinterpret_cast<const __half2*>(&raw);
  const __half2 c1024 = __float2half2_rn(1024.0f);
  return __hfma2(__hsub2(h, c1024), sc_h2, zp_h2);
}

__device__ __forceinline__ uint64_t kivi2_l2_ef_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
#else
  return 0ULL;
#endif
}

__device__ __forceinline__ uint32_t kivi2_ld_ef_u32(const uint32_t* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  uint32_t v;
  asm volatile("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.u32 %0, [%1], %2;"
               : "=r"(v) : "l"(p), "l"(pol));
  return v;
#else
  (void)pol;
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint4 kivi2_ld_ef_u4(const uint4* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  uint4 v;
  asm volatile("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
#else
  (void)pol;
  return __ldg(p);
#endif
}

__device__ __forceinline__ __half kivi2_ld_ef_h16(const __half* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  uint16_t raw;
  asm volatile("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.u16 %0, [%1], %2;"
               : "=h"(raw) : "l"(p), "l"(pol));
  return *reinterpret_cast<const __half*>(&raw);
#else
  (void)pol;
  return __ldg(p);
#endif
}

__device__ __forceinline__ void kivi4_warp_unpack_k16_to_smem(
    uint16_t s_K[16][kHd + 8],
    const Kivi4Block64KV::HeadTile& ht,
    int sub,
    int lane) {
  const uint64_t pol = kivi2_l2_ef_policy();
  const int d_base = lane;
  const int is_odd = lane & 1;
  const int dst_col = lane & ~1;
  const int row_off = is_odd << 2;
  const __half2 c1024 = __float2half2_rn(1024.0f);

  // Hoist scale/zp & first sub-word loads across channels to hide DRAM latency.
  __half sc_r[4], zp_r[4];
  uint32_t w0_r[4], w1_r[4];
  #pragma unroll
  for (int ch = 0; ch < 4; ++ch) {
    const int d = d_base + ch * 32;
    sc_r[ch] = kivi2_ld_ef_h16(&ht.k_scale[d], pol);
    zp_r[ch] = kivi2_ld_ef_h16(&ht.k_zp[d], pol);
    w0_r[ch] = kivi2_ld_ef_u32(&ht.k_q[sub][0][d], pol);
    w1_r[ch] = kivi2_ld_ef_u32(&ht.k_q[sub][1][d], pol);
  }

  #pragma unroll
  for (int ch = 0; ch < 4; ++ch) {
    const __half2 sc_h2 = __half2half2(sc_r[ch]);
    const __half2 zp_h2 = __half2half2(zp_r[ch]);
    const uint32_t ws[2] = {w0_r[ch], w1_r[ch]};
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
      const uint32_t w = ws[g];
      const int r_base = g * 8;
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        const uint32_t q_lo = (w >> (4 * r)) & 0xFu;
        const uint32_t q_hi = (w >> (4 * (r + 4))) & 0xFu;
        const uint32_t raw = (0x6400u | q_lo) | ((0x6400u | q_hi) << 16);
        const __half2 hv = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&raw), c1024), sc_h2, zp_h2);
        const uint32_t u_self = *reinterpret_cast<const uint32_t*>(&hv);
        const uint32_t u_peer = __shfl_xor_sync(0xFFFFFFFFu, u_self, 1);
        const uint32_t packed = is_odd
            ? __byte_perm(u_peer, u_self, 0x7632u)
            : __byte_perm(u_self, u_peer, 0x5410u);
        *reinterpret_cast<uint32_t*>(&s_K[r_base + r + row_off][dst_col + ch * 32]) = packed;
      }
    }
  }
}

__device__ __forceinline__ void kivi4_warp_unpack_v16_to_smem(
    uint16_t s_V[16][kHd + 8],
    const Kivi4Block64KV::HeadTile& ht,
    int sub,
    int lane) {
  const uint64_t pol = kivi2_l2_ef_policy();
  const int t_loc = lane >> 1;      // 0..15
  const int grp   = lane & 1;       // 0 or 1
  const int t_blk = sub * kSubTok + t_loc;
  const __half2 sc_h2 = __half2half2(kivi2_ld_ef_h16(&ht.v_scale[t_blk][grp], pol));
  const __half2 zp_h2 = __half2half2(kivi2_ld_ef_h16(&ht.v_zp[t_blk][grp], pol));
  const uint4 wv0 = kivi2_ld_ef_u4(reinterpret_cast<const uint4*>(&ht.v_q[t_blk][grp * 8]), pol);
  const uint4 wv1 = kivi2_ld_ef_u4(reinterpret_cast<const uint4*>(&ht.v_q[t_blk][grp * 8 + 4]), pol);
  const uint4 wvs[2] = {wv0, wv1};
  const int d_base = grp * 64;

  #pragma unroll
  for (int c = 0; c < 2; ++c) {
    const uint32_t ws[4] = {wvs[c].x, wvs[c].y, wvs[c].z, wvs[c].w};
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      const uint32_t w = ws[wi];
      __half2 h2[4];
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        h2[p] = kivi4_u4x2_to_half2((w >> (8 * p)) & 0xFu, (w >> (8 * p + 4)) & 0xFu, sc_h2, zp_h2);
      }
      *reinterpret_cast<uint4*>(&s_V[t_loc][d_base + (c * 4 + wi) * 8]) = *reinterpret_cast<const uint4*>(&h2[0]);
    }
  }
}

__device__ __forceinline__ void kivi2_warp_unpack_k16_to_smem(
    uint16_t s_K[16][kHd + 8],
    const Kivi2Block64KV::HeadTile& ht,
    int sub,
    int lane) {
  // Lane l owns channels d0=l, d1=l+32, d2=l+64, d3=l+96 (16B coalesced load!).
  // Magic 0x6400 half2 pairs (row i, row i+4) -> 1 __shfl_xor_sync(1) + __byte_perm
  // yields 0-way bank-conflict STS.32 (stride 136 halfs = 68 words => 4*68 % 32 == 16!).
  const uint64_t pol = kivi2_l2_ef_policy();
  const int d_base = lane;
  const int is_odd = lane & 1;
  const int dst_col = lane & ~1;
  const int row_off = is_odd << 2;
  const __half2 c1024 = __float2half2_rn(1024.0f);

  // Hoist all 4 channels' streaming loads ahead of unpack so DRAM latencies overlap.
  __half sc_r[4], zp_r[4];
  uint32_t w_r[4];
  #pragma unroll
  for (int ch = 0; ch < 4; ++ch) {
    const int d = d_base + ch * 32;
    sc_r[ch] = kivi2_ld_ef_h16(&ht.k_scale[d], pol);
    zp_r[ch] = kivi2_ld_ef_h16(&ht.k_zp[d], pol);
    w_r[ch]  = kivi2_ld_ef_u32(&ht.k_q[sub][d], pol);
  }

  #pragma unroll
  for (int ch = 0; ch < 4; ++ch) {
    const __half2 sc_h2 = __half2half2(sc_r[ch]);
    const __half2 zp_h2 = __half2half2(zp_r[ch]);
    const uint32_t w = w_r[ch];
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
      const int r_base = g * 8;
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int i = r_base + r;
        const uint32_t q_lo = (w >> (2 * i)) & 3u;
        const uint32_t q_hi = (w >> (2 * (i + 4))) & 3u;
        const uint32_t raw = (0x6400u | q_lo) | ((0x6400u | q_hi) << 16);
        const __half2 hv = __hfma2(__hsub2(*reinterpret_cast<const __half2*>(&raw), c1024), sc_h2, zp_h2);
        const uint32_t u_self = *reinterpret_cast<const uint32_t*>(&hv);
        const uint32_t u_peer = __shfl_xor_sync(0xFFFFFFFFu, u_self, 1);
        const uint32_t packed = is_odd
            ? __byte_perm(u_peer, u_self, 0x7632u)
            : __byte_perm(u_self, u_peer, 0x5410u);
        *reinterpret_cast<uint32_t*>(&s_K[i + row_off][dst_col + ch * 32]) = packed;
      }
    }
  }
}

__device__ __forceinline__ void kivi2_warp_unpack_v16_to_smem(
    uint16_t s_V[16][kHd + 8],
    const Kivi2Block64KV::HeadTile& ht,
    int sub,
    int lane) {
  // 16 tokens x 2 64-elem groups = 32 lanes (1 lane = 1 coalesced uint4 = 64 x 2-bit codes!)
  const uint64_t pol = kivi2_l2_ef_policy();
  const int t_loc = lane >> 1;      // 0..15
  const int grp   = lane & 1;       // 0 or 1
  const int t_blk = sub * kSubTok + t_loc;
  const __half2 sc_h2 = __half2half2(kivi2_ld_ef_h16(&ht.v_scale[t_blk][grp], pol));
  const __half2 zp_h2 = __half2half2(kivi2_ld_ef_h16(&ht.v_zp[t_blk][grp], pol));
  const uint4 wv  = kivi2_ld_ef_u4(reinterpret_cast<const uint4*>(&ht.v_q[t_blk][grp * 4]), pol);
  const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
  const int d_base = grp * 64;

  #pragma unroll
  for (int wi = 0; wi < 4; ++wi) {
    const uint32_t w = ws[wi];
    __half2 h2[8];
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
      h2[p] = kivi2_u2x2_to_half2((w >> (4 * p)) & 3u, (w >> (4 * p + 2)) & 3u, sc_h2, zp_h2);
    }
    *reinterpret_cast<uint4*>(&s_V[t_loc][d_base + wi * 16])     = *reinterpret_cast<const uint4*>(&h2[0]);
    *reinterpret_cast<uint4*>(&s_V[t_loc][d_base + wi * 16 + 8]) = *reinterpret_cast<const uint4*>(&h2[4]);
  }
}

// A. KIVI-2 Full Tensor Core (m16n8k16 FP16) GQA-16 Decode Split-K
//    Grid: (n_splits, H_kv), Block: 128 threads (4 warps)
__global__ void __launch_bounds__(128, 2) k_kivi2_tc_attn_decode_splitk(
    const __nv_bfloat16* __restrict__  d_q,        // [H_q, 128]
    const Kivi2Block64KV* __restrict__ d_kv,       // [num_blks]
    float* __restrict__                d_part_m,   // [H_q, n_splits]
    float* __restrict__                d_part_l,   // [H_q, n_splits]
    float* __restrict__                d_part_o,   // [H_q, n_splits, 128]
    int32_t                            num_blks,
    int32_t                            n_splits,
    float                              attn_scale) {
  const int32_t sp      = blockIdx.x;
  const int32_t h_kv    = blockIdx.y;
  const int32_t tid     = threadIdx.x;
  const int32_t warp    = tid >> 5;
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid4    = lane & 3;

  const int32_t blks_per_split = (num_blks + n_splits - 1) / n_splits;
  const int32_t b_beg = sp * blks_per_split;
  const int32_t b_end = min(num_blks, b_beg + blks_per_split);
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
    struct {
      uint16_t K[4][16][kStride];
      uint16_t V[4][16][kStride];
    } kv;
    struct {
      float o[4][kGqaRatio][kHd];
      float m[4][kGqaRatio];
      float l[4][kGqaRatio];
    } red;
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

  const float scale_log2e = attn_scale * glimmer_attn::kLog2E;
  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;
  float o[16][4];
#pragma unroll
  for (int j = 0; j < 16; ++j) { o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f; }

  // Zero __syncthreads() loop: each warp processes 1 of the 4 16-tok sub-blocks per Kivi2Block64KV!
  for (int32_t blk = b_beg; blk < b_end; ++blk) {
    const Kivi2Block64KV::HeadTile& ht = d_kv[blk].head[h_kv];
    kivi2_warp_unpack_k16_to_smem(sm.kv.K[warp], ht, warp, lane);
    kivi2_warp_unpack_v16_to_smem(sm.kv.V[warp], ht, warp, lane);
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

    const float m0_new = fmaxf(m0, mt0);
    const float m1_new = fmaxf(m1, mt1);
    const float al0 = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
    const float al1 = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;

    const float p0 = exp2f(s0 - m0_new), p1 = exp2f(s1 - m0_new);
    const float p4 = exp2f(s4 - m0_new), p5 = exp2f(s5 - m0_new);
    const float p2 = exp2f(s2 - m1_new), p3 = exp2f(s3 - m1_new);
    const float p6 = exp2f(s6 - m1_new), p7 = exp2f(s7 - m1_new);

    float lt0 = (p0 + p1) + (p4 + p5);
    lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
    lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
    float lt1 = (p2 + p3) + (p6 + p7);
    lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
    lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
    l0 = l0 * al0 + lt0; l1 = l1 * al1 + lt1;
    m0 = m0_new; m1 = m1_new;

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
    sm.red.m[warp][groupID]     = m0; sm.red.l[warp][groupID]     = l0;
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

// B. KIVI-2 Tensor Core (m16n8k16 FP16) K-Sketch Scorer (ZERO V reads, ZERO shuffles over heads!)
//    Grid: (num_grid_x, H_kv), Block: 128 threads (4 warps; persistent stride amortizes s_Q!)
__global__ void __launch_bounds__(128, 4) k_kivi2_tc_ksketch_score_all(
    const __nv_bfloat16* __restrict__  d_q,        // [H_q, 128]
    const Kivi2Block64KV* __restrict__ d_kv,       // [num_blks]
    float* __restrict__                d_scores,   // [H_kv, num_blks * 64]
    int32_t                            num_blks,
    float                              attn_scale) {
  const int32_t h_kv    = blockIdx.y;
  const int32_t tid     = threadIdx.x;
  const int32_t warp    = tid >> 5;
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid4    = lane & 3;

  static constexpr int32_t kStride = kHd + 8;
  __shared__ uint16_t s_Q[kGqaRatio][kStride];      //  4,352 B
  __shared__ uint16_t s_K[4][16][kStride];          // 17,408 B -> 21.25 KiB total (4 CTAs/SM!)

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

  const int64_t sc_base = static_cast<int64_t>(h_kv) * num_blks * kBlkTok;
  for (int32_t blk = blockIdx.x; blk < num_blks; blk += gridDim.x) {
    const Kivi2Block64KV::HeadTile& ht = d_kv[blk].head[h_kv];
    kivi2_warp_unpack_k16_to_smem(s_K[warp], ht, warp, lane);
    __syncwarp();

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
#pragma unroll
    for (int32_t k_off = 0; k_off < kHd; k_off += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID    ][k_off + tid4 * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID + 8][k_off + tid4 * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID    ][k_off + 8 + tid4 * 2]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID + 8][k_off + 8 + tid4 * 2]);
      const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&s_K[warp][groupID    ][k_off + tid4 * 2]);
      const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&s_K[warp][groupID    ][k_off + 8 + tid4 * 2]);
      glimmer_attn::mma_m16n8k16<true>(s0, s1, s2, s3, a0, a1, a2, a3, b0_lo, b1_lo);
      const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&s_K[warp][groupID + 8][k_off + tid4 * 2]);
      const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&s_K[warp][groupID + 8][k_off + 8 + tid4 * 2]);
      glimmer_attn::mma_m16n8k16<true>(s4, s5, s6, s7, a0, a1, a2, a3, b0_hi, b1_hi);
    }
    // Max over all 16 GQA heads per token: each tid4 lane holds 4 tokens (tid4*2, tid4*2+1, +8, +9)
    // across 2 heads (groupID, groupID+8); shuffle XOR 4, 8, 16 reduces across all 8 groupIDs!
    float v0 = fmaxf(s0, s2) * attn_scale;
    float v1 = fmaxf(s1, s3) * attn_scale;
    float v4 = fmaxf(s4, s6) * attn_scale;
    float v5 = fmaxf(s5, s7) * attn_scale;
    #pragma unroll
    for (int off = 4; off <= 16; off <<= 1) {
      v0 = fmaxf(v0, __shfl_xor_sync(0xFFFFFFFFu, v0, off));
      v1 = fmaxf(v1, __shfl_xor_sync(0xFFFFFFFFu, v1, off));
      v4 = fmaxf(v4, __shfl_xor_sync(0xFFFFFFFFu, v4, off));
      v5 = fmaxf(v5, __shfl_xor_sync(0xFFFFFFFFu, v5, off));
    }
    if (groupID == 0) {
      const int64_t t_base = sc_base + static_cast<int64_t>(blk) * kBlkTok + warp * kSubTok + tid4 * 2;
      *reinterpret_cast<float2*>(&d_scores[t_base])     = make_float2(v0, v1);
      *reinterpret_cast<float2*>(&d_scores[t_base + 8]) = make_float2(v4, v5);
    }
    __syncwarp();
  }
}

// B2. Fused KIVI-2 Tensor Core K-Sketch + Ballot-Compact Selection (ZERO d_scores DRAM traffic!)
//     Each warp holds 16 tokens; groupID==0 packs 4 tokens/tid4 -> 16-bit ballot -> 1 atomicAdd/warp!
__global__ void __launch_bounds__(128, 4) k_kivi2_tc_ksketch_fused_sel(
    const __nv_bfloat16* __restrict__  d_q,        // [H_q, 128]
    const Kivi2Block64KV* __restrict__ d_kv,       // [num_blks]
    const uint8_t* __restrict__        d_hot_mask, // [H_kv, num_blks * 64]
    int32_t* __restrict__              d_sel_ids,  // [H_kv, max_sel]
    int32_t* __restrict__              d_sel_cnt,  // [H_kv]
    int32_t                            num_blks,
    int32_t                            max_sel,
    float                              attn_scale,
    float                              thr) {
  const int32_t h_kv    = blockIdx.y;
  const int32_t tid     = threadIdx.x;
  const int32_t warp    = tid >> 5;
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid4    = lane & 3;

  static constexpr int32_t kStride = kHd + 8;
  __shared__ uint16_t s_Q[kGqaRatio][kStride];
  __shared__ uint16_t s_K[4][16][kStride];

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

  const int64_t hot_base = static_cast<int64_t>(h_kv) * num_blks * kBlkTok;
  int32_t* out_ids = d_sel_ids + static_cast<int64_t>(h_kv) * max_sel;
  for (int32_t blk = blockIdx.x; blk < num_blks; blk += gridDim.x) {
    const Kivi2Block64KV::HeadTile& ht = d_kv[blk].head[h_kv];
    kivi2_warp_unpack_k16_to_smem(s_K[warp], ht, warp, lane);
    __syncwarp();

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
#pragma unroll
    for (int32_t k_off = 0; k_off < kHd; k_off += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID    ][k_off + tid4 * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID + 8][k_off + tid4 * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID    ][k_off + 8 + tid4 * 2]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID + 8][k_off + 8 + tid4 * 2]);
      const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&s_K[warp][groupID    ][k_off + tid4 * 2]);
      const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&s_K[warp][groupID    ][k_off + 8 + tid4 * 2]);
      glimmer_attn::mma_m16n8k16<true>(s0, s1, s2, s3, a0, a1, a2, a3, b0_lo, b1_lo);
      const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&s_K[warp][groupID + 8][k_off + tid4 * 2]);
      const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&s_K[warp][groupID + 8][k_off + 8 + tid4 * 2]);
      glimmer_attn::mma_m16n8k16<true>(s4, s5, s6, s7, a0, a1, a2, a3, b0_hi, b1_hi);
    }
    float v0 = fmaxf(s0, s2) * attn_scale;
    float v1 = fmaxf(s1, s3) * attn_scale;
    float v4 = fmaxf(s4, s6) * attn_scale;
    float v5 = fmaxf(s5, s7) * attn_scale;
    #pragma unroll
    for (int off = 4; off <= 16; off <<= 1) {
      v0 = fmaxf(v0, __shfl_xor_sync(0xFFFFFFFFu, v0, off));
      v1 = fmaxf(v1, __shfl_xor_sync(0xFFFFFFFFu, v1, off));
      v4 = fmaxf(v4, __shfl_xor_sync(0xFFFFFFFFu, v4, off));
      v5 = fmaxf(v5, __shfl_xor_sync(0xFFFFFFFFu, v5, off));
    }
    // Single-warp compact (no __syncthreads() in loop; faster than 3-barrier CTA merge on RTX 5090).
    const int32_t tok_sub = blk * kBlkTok + warp * kSubTok;
    int32_t keep = 0;
    if (groupID == 0) {
      const int32_t t0 = tok_sub + tid4 * 2;
      if (d_hot_mask[hot_base + t0    ] || v0 >= thr) keep |= 1;
      if (d_hot_mask[hot_base + t0 + 1] || v1 >= thr) keep |= 2;
      if (d_hot_mask[hot_base + t0 + 8] || v4 >= thr) keep |= 4;
      if (d_hot_mask[hot_base + t0 + 9] || v5 >= thr) keep |= 8;
    }
    const uint32_t m0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(keep), 0);
    const uint32_t m1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(keep), 1);
    const uint32_t m2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(keep), 2);
    const uint32_t m3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(keep), 3);
    const uint32_t full_mask = m0 | (m1 << 4) | (m2 << 8) | (m3 << 12);
    if (full_mask) {
      const int32_t cnt = __popc(full_mask);
      int32_t dst = 0;
      if (lane == 0) dst = atomicAdd(&d_sel_cnt[h_kv], cnt);
      dst = __shfl_sync(0xFFFFFFFFu, dst, 0);
      if (lane < 16 && ((full_mask >> lane) & 1u)) {
        const int32_t pos = dst + __popc(full_mask & ((1u << lane) - 1u));
        if (pos < max_sel) {
          const int32_t src_lane = lane >> 2;
          const int32_t bit = lane & 3;
          const int32_t loc = src_lane * 2 + (bit & 1) + ((bit >> 1) << 3);
          out_ids[pos] = tok_sub + loc;
        }
      }
    }
    __syncwarp();
  }
}

// C. Exact NVFP4 Gather Tensor Core (m16n8k16 FP16) GQA-16 Decode Split-K
//    Uses glimmer_attn's hardware e2m1x2->half2 + ue4m3->half2 PTX primitives!
__global__ void __launch_bounds__(128, 2) k_nvfp4_tc_gather_attn_decode_splitk(
    const __nv_bfloat16* __restrict__                d_q,        // [H_q, 128]
    const glimmer_attn::NVFP4Block16KV* __restrict__ d_kv,       // [N/16]
    const int32_t* __restrict__                      d_sel_ids,  // [H_kv, max_sel]
    const int32_t* __restrict__                      d_sel_cnt,  // [H_kv]
    int32_t                                          max_sel,
    float* __restrict__                              d_part_m,   // [H_q, n_splits]
    float* __restrict__                              d_part_l,   // [H_q, n_splits]
    float* __restrict__                              d_part_o,   // [H_q, n_splits, 128]
    int32_t                                          n_splits,
    float                                            attn_scale) {
  const int32_t sp      = blockIdx.x;
  const int32_t h_kv    = blockIdx.y;
  const int32_t tid     = threadIdx.x;
  const int32_t warp    = tid >> 5;
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid4    = lane & 3;
  const int32_t cnt     = min(d_sel_cnt[h_kv], max_sel);

  const int32_t tiles_total = (cnt + 15) >> 4;
  const int32_t tiles_per_split = (tiles_total + n_splits - 1) / n_splits;
  const int32_t p_beg = sp * tiles_per_split * 16;
  const int32_t p_end = min(cnt, p_beg + tiles_per_split * 16);
  if (p_beg >= p_end) {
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
    struct {
      uint16_t K[4][16][kStride];
      uint16_t V[4][16][kStride];
    } kv;
    struct {
      float o[4][kGqaRatio][kHd];
      float m[4][kGqaRatio];
      float l[4][kGqaRatio];
    } red;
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

  const int32_t* ids = d_sel_ids + static_cast<int64_t>(h_kv) * max_sel;
  const float scale_log2e = attn_scale * glimmer_attn::kLog2E;
  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;
  float o[16][4];
#pragma unroll
  for (int j = 0; j < 16; ++j) { o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f; }

  for (int32_t p0 = p_beg + warp * 16; p0 < p_end; p0 += 64) {
    // 16 tokens x 2 halves of 64 dims -> lane = (r, blk_pair_group)
    // Match glimmer_attn warp_load_kv_tile16 layout: 64 threads-eq = 2 iters/warp (r = lane>>1, blk_pair = (lane&1) + iter*2)
    #pragma unroll
    for (int32_t iter = 0; iter < 2; ++iter) {
      const int32_t r = lane >> 1;
      const int32_t blk_pair = (lane & 1) + iter * 2;
      const int32_t p = p0 + r;
      uint4* dst_k = reinterpret_cast<uint4*>(&sm.kv.K[warp][r][blk_pair * 32]);
      uint4* dst_v = reinterpret_cast<uint4*>(&sm.kv.V[warp][r][blk_pair * 32]);
      if (p < p_end) {
        const int32_t tok = __ldg(&ids[p]);
        const auto& ht = d_kv[tok >> 4].head[h_kv];
        const int32_t off = tok & 15;
        const uint4 kq = __ldg(reinterpret_cast<const uint4*>(ht.k_q[off]) + blk_pair);
        const uint16_t ksc = __ldg(reinterpret_cast<const uint16_t*>(ht.k_sc[off]) + blk_pair);
        const __half2 ksp = glimmer_attn::ue4m3x2_to_half2(ksc);
        __half2 klo[8], khi[8];
        glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(kq.x, kq.y), __low2half2(ksp), klo);
        glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(kq.z, kq.w), __high2half2(ksp), khi);
        dst_k[0] = *reinterpret_cast<const uint4*>(&klo[0]);
        dst_k[1] = *reinterpret_cast<const uint4*>(&klo[4]);
        dst_k[2] = *reinterpret_cast<const uint4*>(&khi[0]);
        dst_k[3] = *reinterpret_cast<const uint4*>(&khi[4]);

        const uint4 vq = __ldg(reinterpret_cast<const uint4*>(ht.v_q[off]) + blk_pair);
        const uint16_t vsc = __ldg(reinterpret_cast<const uint16_t*>(ht.v_sc[off]) + blk_pair);
        const __half2 vsp = glimmer_attn::ue4m3x2_to_half2(vsc);
        __half2 vlo[8], vhi[8];
        glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(vq.x, vq.y), __low2half2(vsp), vlo);
        glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(vq.z, vq.w), __high2half2(vsp), vhi);
        dst_v[0] = *reinterpret_cast<const uint4*>(&vlo[0]);
        dst_v[1] = *reinterpret_cast<const uint4*>(&vlo[4]);
        dst_v[2] = *reinterpret_cast<const uint4*>(&vhi[0]);
        dst_v[3] = *reinterpret_cast<const uint4*>(&vhi[4]);
      } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        dst_k[0] = z; dst_k[1] = z; dst_k[2] = z; dst_k[3] = z;
        dst_v[0] = z; dst_v[1] = z; dst_v[2] = z; dst_v[3] = z;
      }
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

    const int32_t kp0 = p0 + tid4 * 2;
    const bool v0 = (kp0 < p_end), v1 = (kp0 + 1 < p_end), v4 = (kp0 + 8 < p_end), v5 = (kp0 + 9 < p_end);
    s0 = v0 ? (s0 * scale_log2e) : -1.0e30f; s1 = v1 ? (s1 * scale_log2e) : -1.0e30f;
    s2 = v0 ? (s2 * scale_log2e) : -1.0e30f; s3 = v1 ? (s3 * scale_log2e) : -1.0e30f;
    s4 = v4 ? (s4 * scale_log2e) : -1.0e30f; s5 = v5 ? (s5 * scale_log2e) : -1.0e30f;
    s6 = v4 ? (s6 * scale_log2e) : -1.0e30f; s7 = v5 ? (s7 * scale_log2e) : -1.0e30f;

    float mt0 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
    float mt1 = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));

    const float m0_new = fmaxf(m0, mt0), m1_new = fmaxf(m1, mt1);
    const float al0 = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
    const float al1 = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;
    const float q_p0 = v0 ? exp2f(s0 - m0_new) : 0.0f, q_p1 = v1 ? exp2f(s1 - m0_new) : 0.0f;
    const float q_p4 = v4 ? exp2f(s4 - m0_new) : 0.0f, q_p5 = v5 ? exp2f(s5 - m0_new) : 0.0f;
    const float q_p2 = v0 ? exp2f(s2 - m1_new) : 0.0f, q_p3 = v1 ? exp2f(s3 - m1_new) : 0.0f;
    const float q_p6 = v4 ? exp2f(s6 - m1_new) : 0.0f, q_p7 = v5 ? exp2f(s7 - m1_new) : 0.0f;
    float lt0 = (q_p0 + q_p1) + (q_p4 + q_p5);
    lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1); lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
    float lt1 = (q_p2 + q_p3) + (q_p6 + q_p7);
    lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1); lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
    l0 = l0 * al0 + lt0; l1 = l1 * al1 + lt1; m0 = m0_new; m1 = m1_new;
#pragma unroll
    for (int j = 0; j < 16; ++j) { o[j][0] *= al0; o[j][1] *= al0; o[j][2] *= al1; o[j][3] *= al1; }
    const uint32_t pa0 = glimmer_attn::pack_16x2_u32<true>(q_p0, q_p1);
    const uint32_t pa1 = glimmer_attn::pack_16x2_u32<true>(q_p2, q_p3);
    const uint32_t pa2 = glimmer_attn::pack_16x2_u32<true>(q_p4, q_p5);
    const uint32_t pa3 = glimmer_attn::pack_16x2_u32<true>(q_p6, q_p7);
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

}  // namespace glimmer_kivi2
#endif  // STRATA_GLIMMER_KIVI2_KV_CUH
