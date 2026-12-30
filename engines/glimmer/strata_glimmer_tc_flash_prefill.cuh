// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_glimmer_tc_flash_prefill.cuh -- Blackwell sm_121a Tensor-Core
// FlashAttention-2 Prefill Kernel for Meta Muse Glimmer 1.5 (30B NVFP4)
//
// Specialized for Glimmer 1.5's exact 16:1 GQA geometry across all 52 layers:
//   - 39 Local SWA-2048 BF16 Ring-Buffer layers (il % 4 != 3)
//   - 13 Global NoPE NVFP4-Unit-Global-KV layers (il % 4 == 3)
//   - H_q = 32, H_kv = 2 (G = 16 Q heads per KV head), head_dim = 128
//
// Key Blackwell sm_121a Microarchitecture Optimizations (0B register spills!):
//   1. Exact 16:1 GQA M-Mapping: 1 warp owns 1 Q token x all 16 GQA heads
//      (matching mma.sync.aligned.m16n8k16 M=16 1-to-1 with zero intra-tile
//      causal masking waste and contiguous 4 KiB Q loads).
//   2. 100% Register-Resident Q (32 regs/thr, zero s_Q SMEM, zero Q LDSM),
//      leaving only 32 KiB static SMEM (s_K[64][128] + s_V[64][128]) ->
//      3 active CTAs/SM (12 warps/SM) on GB10's 100 KiB SMEM / 48 SMs!
//   3. Bc = 64 KV tiling with XOR-swizzled 128-wide SMEM (0-way bank conflicts
//      on 16B cp.async, ldmatrix.m8n8.x4 for K, and ldmatrix.m8n8.x4.trans for V).
//   4. 2-Stage Overlapped cp.async.cg.L2::256B pipeline for BF16 SWA/Global KV:
//      V_cur transfers asynchronously behind Q*K_cur^T + softmax, and K_next
//      transfers asynchronously behind O += P*V_cur (only 2 barriers per 64 KV).
//   5. 4x-MLP Burst NVFP4 Dequant-on-Load for Global NoPE layers:
//      all 4x 128-bit ld.global.nc.L2::256B + 4x 16-bit FP8 scale loads issue
//      in parallel and decode via hardware cvt.rn.f16x2.e2m1x2 / e4m3x2 ->
//      direct FP16 MMA (100% bit-exact e2m1*e4m3, zero half->bf16 overhead),
//      plus seamless dual-source support for [0..pos0) NVFP4 prefix +
//      [pos0..pos0+M) BF16 current-chunk KV.
//   6. In-place s[8][4] -> pa[4][4] register reuse (-16 regs -> REG=168, 0B spill),
//      unscaled row-max + FMA exp2f(fmaf(s, scale_log2e, -m*scale_log2e)),
//      zero-divergence __all_sync skip of o *= al when running max is unchanged,
//      and reverse-order CTA scheduling (longest causal rows launch first).
//   7. Strictly 0.000000 KL exact FlashAttention-2 math with banded SWA-2048
//      zero-work skip, optional fused Sigmoid output gate, optional FP16
//      pre-convert output for downstream W_o GEMM, CUDA Graph d_pos0 safety,
//      and Programmatic Dependent Launch (PDL) support.
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "../common/strata_arch_macros.h"
#include "strata_glimmer_attn_kv.cuh"
#include "strata_glimmer_hyperprefill.cuh"

namespace glimmer_tc_prefill {

using glimmer_attn::kHq;
using glimmer_attn::kHkv;
using glimmer_attn::kGqaRatio;
using glimmer_attn::kHd;
using glimmer_attn::kAttnScale;
using glimmer_attn::kLog2E;
static constexpr int32_t kSwaWin = glimmer_attn::kSwaWindow;  // 2048

// =============================================================================
// 1. Blackwell sm_121a PTX Primitives (cp.async, L2::256B, ldmatrix.x4, XOR swizzle)
// =============================================================================

__device__ __forceinline__ void cp_async_cg_16_l2_256(void* dst_smem, const void* src_gmem) {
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

__device__ __forceinline__ void cp_async_cg_16_l2_256_z(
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

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

template <bool EVICT_L2_FIRST = true>
__device__ __forceinline__ uint4 ldg_l2_256_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (EVICT_L2_FIRST) {
    uint64_t pol = 0ull;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    uint4 r;
    asm volatile("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr), "l"(pol));
    return r;
  } else {
    uint4 r;
    asm volatile("ld.global.nc.L1::evict_first.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
  }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (EVICT_L2_FIRST) {
    uint64_t pol = 0ull;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    uint4 r;
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr), "l"(pol));
    return r;
  } else {
    uint4 r;
    asm volatile("ld.global.nc.L1::evict_first.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
  }
#else
  return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

// 16B-chunk XOR swizzle for [64][128] / [32][128] 16-bit SMEM tiles:
// Guarantees 0-way bank conflicts for cp.async (16B), ldmatrix.x4 (K), and ldmatrix.x4.trans (V).
__device__ __forceinline__ int32_t swz_col8(int32_t row, int32_t c8) {
  return (c8 ^ (row & 7)) << 3;
}

struct EmptySmemStage {};

struct alignas(16) NVFP4StageBC64 {
  uint8_t k_q[64][64];    // 4096 B (256 x 16B)
  uint8_t v_q[64][64];    // 4096 B (256 x 16B)
  uint8_t k_sc[64][8];    //  512 B ( 32 x 16B)
  uint8_t v_sc[64][8];    //  512 B ( 32 x 16B)
};

struct alignas(16) NVFP4StageBC32 {
  uint8_t k_q[32][64];    // 2048 B (128 x 16B)
  uint8_t v_q[32][64];    // 2048 B (128 x 16B)
  uint8_t k_sc[32][8];    //  256 B ( 16 x 16B)
  uint8_t v_sc[32][8];    //  256 B ( 16 x 16B)
};

template <int32_t NTHR>
__device__ __forceinline__ void cp_async_nvfp4_bc64(
    NVFP4StageBC64& s_nv,
    const glimmer_attn::NVFP4Block16KV* __restrict__ blks,
    int32_t h_kv,
    int32_t k0,
    int32_t tid) {
  static_assert(NTHR == 128 || NTHR == 256, "NTHR must divide 256");
  const int32_t sb_base = k0 >> 4;
#pragma unroll 1
  for (int32_t it = 0; it < (256 / NTHR); ++it) {
    const int32_t idx = tid + it * NTHR;
    const int32_t sb  = idx >> 6;         // 0..3
    const int32_t r   = (idx >> 2) & 15;  // 0..15
    const int32_t c   = idx & 3;          // 0..3
    cp_async_cg_16_l2_256(
        &s_nv.k_q[sb * 16 + r][c * 16],
        &blks[sb_base + sb].head[h_kv].k_q[r][c * 16]);
  }
#pragma unroll 1
  for (int32_t it = 0; it < (256 / NTHR); ++it) {
    const int32_t idx = tid + it * NTHR;
    const int32_t sb  = idx >> 6;
    const int32_t r   = (idx >> 2) & 15;
    const int32_t c   = idx & 3;
    cp_async_cg_16_l2_256(
        &s_nv.v_q[sb * 16 + r][c * 16],
        &blks[sb_base + sb].head[h_kv].v_q[r][c * 16]);
  }
  if (tid < 32) {
    const int32_t sb = tid >> 3;         // 0..3
    const int32_t r  = (tid & 7) * 2;    // 0,2..14
    const auto& ht = blks[sb_base + sb].head[h_kv];
    cp_async_cg_16_l2_256(&s_nv.k_sc[sb * 16 + r][0], &ht.k_sc[r][0]);
    cp_async_cg_16_l2_256(&s_nv.v_sc[sb * 16 + r][0], &ht.v_sc[r][0]);
  }
}

__device__ __forceinline__ void dequant_nvfp4_bc64_smem_to_kv(
    uint16_t (&s_K)[64][kHd],
    uint16_t (&s_V)[64][kHd],
    const NVFP4StageBC64& s_nv,
    int32_t tid) {
  const int32_t r0 = tid >> 2;  // 0..31
  const int32_t bp = tid & 3;   // 0..3
  const int32_t c0 = bp * 4;
#pragma unroll 1
  for (int32_t pass = 0; pass < 4; ++pass) {
    const int32_t r    = r0 + ((pass & 2) << 4);
    const bool    is_v = (pass & 1) != 0;
    const uint4 qv = *reinterpret_cast<const uint4*>(
        is_v ? &s_nv.v_q[r][bp * 16] : &s_nv.k_q[r][bp * 16]);
    const uint16_t sc = *reinterpret_cast<const uint16_t*>(
        is_v ? &s_nv.v_sc[r][bp * 2] : &s_nv.k_sc[r][bp * 2]);
    const __half2 sp = glimmer_attn::ue4m3x2_to_half2(sc);
    uint16_t (*dst)[kHd] = is_v ? s_V : s_K;
    __half2 d[8];
    glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(qv.x, qv.y), __low2half2(sp), d);
    *reinterpret_cast<uint4*>(&dst[r][swz_col8(r, c0 + 0)]) = *reinterpret_cast<const uint4*>(&d[0]);
    *reinterpret_cast<uint4*>(&dst[r][swz_col8(r, c0 + 1)]) = *reinterpret_cast<const uint4*>(&d[4]);
    glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(qv.z, qv.w), __high2half2(sp), d);
    *reinterpret_cast<uint4*>(&dst[r][swz_col8(r, c0 + 2)]) = *reinterpret_cast<const uint4*>(&d[0]);
    *reinterpret_cast<uint4*>(&dst[r][swz_col8(r, c0 + 3)]) = *reinterpret_cast<const uint4*>(&d[4]);
  }
}

__device__ __forceinline__ void cp_async_nvfp4_bc32(
    NVFP4StageBC32& s_nv,
    const glimmer_attn::NVFP4Block16KV* __restrict__ blks,
    int32_t h_kv,
    int32_t k0,
    int32_t tid) {
  const int32_t sb_base = k0 >> 4;
  if (tid < 128) {
    const int32_t sb = tid >> 6;         // 0..1
    const int32_t r  = (tid >> 2) & 15;  // 0..15
    const int32_t c  = tid & 3;          // 0..3
    cp_async_cg_16_l2_256(
        &s_nv.k_q[sb * 16 + r][c * 16],
        &blks[sb_base + sb].head[h_kv].k_q[r][c * 16]);
  } else if (tid < 256) {
    const int32_t idx = tid - 128;
    const int32_t sb  = idx >> 6;
    const int32_t r   = (idx >> 2) & 15;
    const int32_t c   = idx & 3;
    cp_async_cg_16_l2_256(
        &s_nv.v_q[sb * 16 + r][c * 16],
        &blks[sb_base + sb].head[h_kv].v_q[r][c * 16]);
  } else if (tid < 272) {
    const int32_t idx = tid - 256;
    const int32_t sb  = idx >> 3;        // 0..1
    const int32_t r   = (idx & 7) * 2;   // 0,2..14
    cp_async_cg_16_l2_256(
        &s_nv.k_sc[sb * 16 + r][0],
        &blks[sb_base + sb].head[h_kv].k_sc[r][0]);
  } else if (tid < 288) {
    const int32_t idx = tid - 272;
    const int32_t sb  = idx >> 3;
    const int32_t r   = (idx & 7) * 2;
    cp_async_cg_16_l2_256(
        &s_nv.v_sc[sb * 16 + r][0],
        &blks[sb_base + sb].head[h_kv].v_sc[r][0]);
  }
}

__device__ __forceinline__ void dequant_nvfp4_bc32_smem_to_kv(
    uint16_t (&s_K)[32][kHd],
    uint16_t (&s_V)[32][kHd],
    const NVFP4StageBC32& s_nv,
    int32_t tid) {
  if (tid < 256) {
    const bool    is_v = (tid >= 128);
    const int32_t idx  = tid & 127;
    const int32_t r    = idx >> 2;  // 0..31
    const int32_t bp   = idx & 3;   // 0..3
    const int32_t c0   = bp * 4;
    const int32_t sw0  = swz_col8(r, c0 + 0);
    const int32_t sw1  = swz_col8(r, c0 + 1);
    const int32_t sw2  = swz_col8(r, c0 + 2);
    const int32_t sw3  = swz_col8(r, c0 + 3);
    const uint4 qv = *reinterpret_cast<const uint4*>(
        is_v ? &s_nv.v_q[r][bp * 16] : &s_nv.k_q[r][bp * 16]);
    const uint16_t sc = *reinterpret_cast<const uint16_t*>(
        is_v ? &s_nv.v_sc[r][bp * 2] : &s_nv.k_sc[r][bp * 2]);
    __half2 d[8];
    const __half2 sp = glimmer_attn::ue4m3x2_to_half2(sc);
    uint16_t (*dst)[kHd] = is_v ? s_V : s_K;
    glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(qv.x, qv.y), __low2half2(sp), d);
    *reinterpret_cast<uint4*>(&dst[r][sw0]) = *reinterpret_cast<const uint4*>(&d[0]);
    *reinterpret_cast<uint4*>(&dst[r][sw1]) = *reinterpret_cast<const uint4*>(&d[4]);
    glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(qv.z, qv.w), __high2half2(sp), d);
    *reinterpret_cast<uint4*>(&dst[r][sw2]) = *reinterpret_cast<const uint4*>(&d[0]);
    *reinterpret_cast<uint4*>(&dst[r][sw3]) = *reinterpret_cast<const uint4*>(&d[4]);
  }
}

template <bool EVICT_L2_FIRST = true>
__device__ __forceinline__ void load_nvfp4_bc32_general(
    uint16_t (&s_K)[32][kHd],
    uint16_t (&s_V)[32][kHd],
    const glimmer_attn::NVFP4Block16KV* __restrict__ blks,
    const glimmer_attn::BF16TokenKV* __restrict__ cur_stage,
    int32_t h_kv,
    int32_t k0,
    int32_t pos0,
    int32_t cta_k_beg,
    int32_t cta_k_end,
    int32_t tid) {
  if (tid < 256) {
    const bool    is_v = (tid >= 128);
    const int32_t idx  = tid & 127;
    const int32_t r    = idx >> 2;  // 0..31
    const int32_t bp   = idx & 3;   // 0..3
    const int32_t tr   = r & 15;
    const int32_t c0   = bp * 4;
    const int32_t sw0  = swz_col8(r, c0 + 0);
    const int32_t sw1  = swz_col8(r, c0 + 1);
    const int32_t sw2  = swz_col8(r, c0 + 2);
    const int32_t sw3  = swz_col8(r, c0 + 3);
    const int32_t kp   = k0 + r;
    uint16_t (*dst)[kHd] = is_v ? s_V : s_K;
    if (kp >= cta_k_beg && kp < cta_k_end) {
      if (cur_stage != nullptr && kp >= pos0) {
        const glimmer_attn::BF16TokenKV* tok = cur_stage + (kp - pos0);
        const uint4* src = reinterpret_cast<const uint4*>((is_v ? tok->v[h_kv] : tok->k[h_kv]) + bp * 32);
#pragma unroll 1
        for (int32_t q = 0; q < 4; ++q) {
          const uint4 bv = __ldg(src + q);
          const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
          __half2 hv[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            hv[k] = glimmer_attn::bf16x2_to_f16x2_clamped(b2[k]);
          }
          *reinterpret_cast<uint4*>(&dst[r][swz_col8(r, c0 + q)]) = *reinterpret_cast<const uint4*>(hv);
        }
      } else {
        const auto& ht = blks[kp >> 4].head[h_kv];
        const uint4 qv = ldg_l2_256_u4<EVICT_L2_FIRST>(
            reinterpret_cast<const uint4*>(is_v ? ht.v_q[tr] : ht.k_q[tr]) + bp);
        const uint16_t sc = __ldg(
            reinterpret_cast<const uint16_t*>(is_v ? ht.v_sc[tr] : ht.k_sc[tr]) + bp);
        __half2 d[8];
        const __half2 sp = glimmer_attn::ue4m3x2_to_half2(sc);
        glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(qv.x, qv.y), __low2half2(sp), d);
        *reinterpret_cast<uint4*>(&dst[r][sw0]) = *reinterpret_cast<const uint4*>(&d[0]);
        *reinterpret_cast<uint4*>(&dst[r][sw1]) = *reinterpret_cast<const uint4*>(&d[4]);
        glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(qv.z, qv.w), __high2half2(sp), d);
        *reinterpret_cast<uint4*>(&dst[r][sw2]) = *reinterpret_cast<const uint4*>(&d[0]);
        *reinterpret_cast<uint4*>(&dst[r][sw3]) = *reinterpret_cast<const uint4*>(&d[4]);
      }
    } else {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&dst[r][sw0]) = z;
      *reinterpret_cast<uint4*>(&dst[r][sw1]) = z;
      *reinterpret_cast<uint4*>(&dst[r][sw2]) = z;
      *reinterpret_cast<uint4*>(&dst[r][sw3]) = z;
    }
  }
}

__device__ __forceinline__ void ldmatrix_x4(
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

__device__ __forceinline__ void ldmatrix_x4_trans(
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

template <bool IS_SWA, int32_t SWA_WIN>
__device__ __forceinline__ int32_t wrap_swa_block(int32_t blk) {
  if constexpr (!IS_SWA) {
    return blk;
  } else {
    static constexpr int32_t kNumBlocks = SWA_WIN >> 4;
    if constexpr ((kNumBlocks & (kNumBlocks - 1)) == 0) {
      return blk & (kNumBlocks - 1);
    } else {
      return blk % kNumBlocks;
    }
  }
}

// =============================================================================
// 2. Cooperative Bc=64 KV Tile Loaders (128 Threads = 4 Warps)
// =============================================================================

// BF16 K or V async tile loader (128 threads x 8 cp.async.cg.L2::256B = 16 KiB)
// Notice: r = (tid >> 4) + it*8 keeps (r & 7) invariant, so swz_col8 is computed once!
template <bool IS_SWA, int32_t SWA_WIN, bool IS_V>
__device__ __forceinline__ void load_bf16_bc64_async(
    uint16_t (&s_tile)[64][kHd],
    const glimmer_attn::BF16Block16KV* __restrict__ blks,
    const glimmer_attn::BF16TokenKV* __restrict__ cur_stage,
    int32_t h_kv,
    int32_t k0,
    int32_t pos0,
    int32_t cta_k_beg,
    int32_t cta_k_end,
    int32_t tid) {
  const int32_t r0 = tid >> 4;          // 0..7
  const int32_t c8 = tid & 15;          // 0..15 (x8 BF16s = 16B)
  const int32_t col_swz = swz_col8(r0, c8);

  const bool all_valid = (k0 >= cta_k_beg) && (k0 + 64 <= cta_k_end);
  if (all_valid && (cur_stage == nullptr || (k0 + 64 <= pos0))) {
    // Fast Path 1: 100% inside contiguous 16-token BF16Block16KV superblocks (ring or linear)
    const int32_t sb_base = k0 >> 4;
#pragma unroll
    for (int32_t sb = 0; sb < 4; ++sb) {
      const int32_t b_idx = wrap_swa_block<IS_SWA, SWA_WIN>(sb_base + sb);
      const auto& ht = blks[b_idx].head[h_kv];
      const __nv_bfloat16 (*mat)[kHd] = IS_V ? ht.v : ht.k;
      cp_async_cg_16_l2_256(&s_tile[sb * 16 + r0    ][col_swz], &mat[r0    ][c8 * 8]);
      cp_async_cg_16_l2_256(&s_tile[sb * 16 + r0 + 8][col_swz], &mat[r0 + 8][c8 * 8]);
    }
  } else if (all_valid && cur_stage != nullptr && k0 >= pos0) {
    // Fast Path 2: 100% inside linear current-chunk BF16TokenKV staging buffer
    const glimmer_attn::BF16TokenKV* base_tok = cur_stage + (k0 - pos0) + r0;
#pragma unroll
    for (int32_t it = 0; it < 8; ++it) {
      const glimmer_attn::BF16TokenKV* tok = base_tok + it * 8;
      cp_async_cg_16_l2_256(
          &s_tile[r0 + it * 8][col_swz],
          (IS_V ? tok->v[h_kv] : tok->k[h_kv]) + c8 * 8);
    }
  } else {
    // General Path: handles unaligned SWA start, causal tail, and pos0-straddling tiles with 0 OOB!
#pragma unroll 1
    for (int32_t it = 0; it < 8; ++it) {
      const int32_t r  = r0 + it * 8;
      const int32_t kp = k0 + r;
      const bool valid = (kp >= cta_k_beg && kp < cta_k_end);
      const int32_t ks = valid ? kp : cta_k_beg;
      const void* src_ptr;
      if (cur_stage != nullptr && ks >= pos0) {
        const glimmer_attn::BF16TokenKV* tok = cur_stage + (ks - pos0);
        src_ptr = (IS_V ? tok->v[h_kv] : tok->k[h_kv]) + c8 * 8;
      } else {
        const int32_t b_idx = wrap_swa_block<IS_SWA, SWA_WIN>(ks >> 4);
        const auto& ht = blks[b_idx].head[h_kv];
        src_ptr = (IS_V ? ht.v[ks & 15] : ht.k[ks & 15]) + c8 * 8;
      }
      cp_async_cg_16_l2_256_z(&s_tile[r][col_swz], src_ptr, valid ? 16 : 0);
    }
  }
}

// Global NoPE NVFP4 fused K+V loader (128 threads x 2 rows x 32 elems = 64x128 K + 64x128 V)
// - Fast Path: 4x-MLP parallel 128-bit LDG.L2::256B + hardware cvt.rn.f16x2.{e4m3x2,e2m1x2}
// - Dual-Source Support: reads [0..pos0) from NVFP4Block16KV and [pos0..pos0+M) from cur_stage
//   (when cur_stage != nullptr) or directly from NVFP4Block16KV (when cur_stage == nullptr).
template <bool EVICT_L2_FIRST = true>
__device__ __forceinline__ void load_nvfp4_bc64_mlp4(
    uint16_t (&s_K)[64][kHd],
    uint16_t (&s_V)[64][kHd],
    const glimmer_attn::NVFP4Block16KV* __restrict__ blks,
    const glimmer_attn::BF16TokenKV* __restrict__ cur_stage,
    int32_t h_kv,
    int32_t k0,
    int32_t pos0,
    int32_t cta_k_beg,
    int32_t cta_k_end,
    int32_t tid) {
  const int32_t r0  = tid >> 2;  // 0..31
  const int32_t r1  = r0 + 32;   // 32..63
  const int32_t bp  = tid & 3;   // 0..3 (32 elems = 2 blocks of 16)
  const int32_t tr  = r0 & 15;   // identical for r0 and r1 since 32 % 16 == 0!
  const int32_t c0  = bp * 4;
  // Since (r1 & 7) == (r0 & 7), all 4 XOR-swizzled column offsets are identical for r0 and r1!
  const int32_t sw0 = swz_col8(r0, c0 + 0);
  const int32_t sw1 = swz_col8(r0, c0 + 1);
  const int32_t sw2 = swz_col8(r0, c0 + 2);
  const int32_t sw3 = swz_col8(r0, c0 + 3);

  const bool fast_nvfp4 = (k0 >= cta_k_beg) && (k0 + 64 <= cta_k_end) &&
                          (cur_stage == nullptr || (k0 + 64 <= pos0));
  if (fast_nvfp4) {
    // Zero-branch 4x-MLP burst: issue all 4x uint4 + 4x uint16 loads before first dequant!
    const auto& ht0 = blks[(k0 + r0) >> 4].head[h_kv];
    const auto& ht1 = blks[(k0 + r1) >> 4].head[h_kv];
    const uint4 kq0 = ldg_l2_256_u4<EVICT_L2_FIRST>(reinterpret_cast<const uint4*>(ht0.k_q[tr]) + bp);
    const uint4 vq0 = ldg_l2_256_u4<EVICT_L2_FIRST>(reinterpret_cast<const uint4*>(ht0.v_q[tr]) + bp);
    const uint4 kq1 = ldg_l2_256_u4<EVICT_L2_FIRST>(reinterpret_cast<const uint4*>(ht1.k_q[tr]) + bp);
    const uint4 vq1 = ldg_l2_256_u4<EVICT_L2_FIRST>(reinterpret_cast<const uint4*>(ht1.v_q[tr]) + bp);
    const uint16_t ks0 = __ldg(reinterpret_cast<const uint16_t*>(ht0.k_sc[tr]) + bp);
    const uint16_t vs0 = __ldg(reinterpret_cast<const uint16_t*>(ht0.v_sc[tr]) + bp);
    const uint16_t ks1 = __ldg(reinterpret_cast<const uint16_t*>(ht1.k_sc[tr]) + bp);
    const uint16_t vs1 = __ldg(reinterpret_cast<const uint16_t*>(ht1.v_sc[tr]) + bp);

    __half2 d0[8], d1[8];
    const __half2 ksp0 = glimmer_attn::ue4m3x2_to_half2(ks0);
    glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(kq0.x, kq0.y), __low2half2(ksp0), d0);
    glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(kq0.z, kq0.w), __high2half2(ksp0), d1);
    *reinterpret_cast<uint4*>(&s_K[r0][sw0]) = *reinterpret_cast<const uint4*>(&d0[0]);
    *reinterpret_cast<uint4*>(&s_K[r0][sw1]) = *reinterpret_cast<const uint4*>(&d0[4]);
    *reinterpret_cast<uint4*>(&s_K[r0][sw2]) = *reinterpret_cast<const uint4*>(&d1[0]);
    *reinterpret_cast<uint4*>(&s_K[r0][sw3]) = *reinterpret_cast<const uint4*>(&d1[4]);

    const __half2 vsp0 = glimmer_attn::ue4m3x2_to_half2(vs0);
    glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(vq0.x, vq0.y), __low2half2(vsp0), d0);
    glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(vq0.z, vq0.w), __high2half2(vsp0), d1);
    *reinterpret_cast<uint4*>(&s_V[r0][sw0]) = *reinterpret_cast<const uint4*>(&d0[0]);
    *reinterpret_cast<uint4*>(&s_V[r0][sw1]) = *reinterpret_cast<const uint4*>(&d0[4]);
    *reinterpret_cast<uint4*>(&s_V[r0][sw2]) = *reinterpret_cast<const uint4*>(&d1[0]);
    *reinterpret_cast<uint4*>(&s_V[r0][sw3]) = *reinterpret_cast<const uint4*>(&d1[4]);

    const __half2 ksp1 = glimmer_attn::ue4m3x2_to_half2(ks1);
    glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(kq1.x, kq1.y), __low2half2(ksp1), d0);
    glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(kq1.z, kq1.w), __high2half2(ksp1), d1);
    *reinterpret_cast<uint4*>(&s_K[r1][sw0]) = *reinterpret_cast<const uint4*>(&d0[0]);
    *reinterpret_cast<uint4*>(&s_K[r1][sw1]) = *reinterpret_cast<const uint4*>(&d0[4]);
    *reinterpret_cast<uint4*>(&s_K[r1][sw2]) = *reinterpret_cast<const uint4*>(&d1[0]);
    *reinterpret_cast<uint4*>(&s_K[r1][sw3]) = *reinterpret_cast<const uint4*>(&d1[4]);

    const __half2 vsp1 = glimmer_attn::ue4m3x2_to_half2(vs1);
    glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(vq1.x, vq1.y), __low2half2(vsp1), d0);
    glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(vq1.z, vq1.w), __high2half2(vsp1), d1);
    *reinterpret_cast<uint4*>(&s_V[r1][sw0]) = *reinterpret_cast<const uint4*>(&d0[0]);
    *reinterpret_cast<uint4*>(&s_V[r1][sw1]) = *reinterpret_cast<const uint4*>(&d0[4]);
    *reinterpret_cast<uint4*>(&s_V[r1][sw2]) = *reinterpret_cast<const uint4*>(&d1[0]);
    *reinterpret_cast<uint4*>(&s_V[r1][sw3]) = *reinterpret_cast<const uint4*>(&d1[4]);
  } else {
    // Boundary / dual-source path (handles tail tokens AND optional BF16 cur_stage for kp >= pos0)
#pragma unroll 1
    for (int32_t it = 0; it < 2; ++it) {
      const int32_t r  = r0 + it * 32;
      const int32_t kp = k0 + r;
      if (kp >= cta_k_beg && kp < cta_k_end) {
        if (cur_stage != nullptr && kp >= pos0) {
          const glimmer_attn::BF16TokenKV* tok = cur_stage + (kp - pos0);
          const uint4* ks = reinterpret_cast<const uint4*>(tok->k[h_kv] + bp * 32);
          const uint4* vs = reinterpret_cast<const uint4*>(tok->v[h_kv] + bp * 32);
#pragma unroll 1
          for (int32_t q = 0; q < 4; ++q) {
            const uint4 kbv = __ldg(ks + q);
            const uint4 vbv = __ldg(vs + q);
            const __nv_bfloat162* kbp = reinterpret_cast<const __nv_bfloat162*>(&kbv);
            const __nv_bfloat162* vbp = reinterpret_cast<const __nv_bfloat162*>(&vbv);
            __half2 kh[4], vh[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              kh[k] = glimmer_attn::bf16x2_to_f16x2_clamped(kbp[k]);
              vh[k] = glimmer_attn::bf16x2_to_f16x2_clamped(vbp[k]);
            }
            const int32_t sw_q = swz_col8(r, c0 + q);
            *reinterpret_cast<uint4*>(&s_K[r][sw_q]) = *reinterpret_cast<const uint4*>(kh);
            *reinterpret_cast<uint4*>(&s_V[r][sw_q]) = *reinterpret_cast<const uint4*>(vh);
          }
        } else {
          const auto& ht = blks[kp >> 4].head[h_kv];
          const uint4 kq = ldg_l2_256_u4<EVICT_L2_FIRST>(reinterpret_cast<const uint4*>(ht.k_q[tr]) + bp);
          const uint4 vq = ldg_l2_256_u4<EVICT_L2_FIRST>(reinterpret_cast<const uint4*>(ht.v_q[tr]) + bp);
          const uint16_t ks = __ldg(reinterpret_cast<const uint16_t*>(ht.k_sc[tr]) + bp);
          const uint16_t vs = __ldg(reinterpret_cast<const uint16_t*>(ht.v_sc[tr]) + bp);
          __half2 d0[8], d1[8];
          const __half2 ksp = glimmer_attn::ue4m3x2_to_half2(ks);
          glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(kq.x, kq.y), __low2half2(ksp), d0);
          glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(kq.z, kq.w), __high2half2(ksp), d1);
          *reinterpret_cast<uint4*>(&s_K[r][sw0]) = *reinterpret_cast<const uint4*>(&d0[0]);
          *reinterpret_cast<uint4*>(&s_K[r][sw1]) = *reinterpret_cast<const uint4*>(&d0[4]);
          *reinterpret_cast<uint4*>(&s_K[r][sw2]) = *reinterpret_cast<const uint4*>(&d1[0]);
          *reinterpret_cast<uint4*>(&s_K[r][sw3]) = *reinterpret_cast<const uint4*>(&d1[4]);
          const __half2 vsp = glimmer_attn::ue4m3x2_to_half2(vs);
          glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(vq.x, vq.y), __low2half2(vsp), d0);
          glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(vq.z, vq.w), __high2half2(vsp), d1);
          *reinterpret_cast<uint4*>(&s_V[r][sw0]) = *reinterpret_cast<const uint4*>(&d0[0]);
          *reinterpret_cast<uint4*>(&s_V[r][sw1]) = *reinterpret_cast<const uint4*>(&d0[4]);
          *reinterpret_cast<uint4*>(&s_V[r][sw2]) = *reinterpret_cast<const uint4*>(&d1[0]);
          *reinterpret_cast<uint4*>(&s_V[r][sw3]) = *reinterpret_cast<const uint4*>(&d1[4]);
        }
      } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_K[r][sw0]) = z;
        *reinterpret_cast<uint4*>(&s_K[r][sw1]) = z;
        *reinterpret_cast<uint4*>(&s_K[r][sw2]) = z;
        *reinterpret_cast<uint4*>(&s_K[r][sw3]) = z;
        *reinterpret_cast<uint4*>(&s_V[r][sw0]) = z;
        *reinterpret_cast<uint4*>(&s_V[r][sw1]) = z;
        *reinterpret_cast<uint4*>(&s_V[r][sw2]) = z;
        *reinterpret_cast<uint4*>(&s_V[r][sw3]) = z;
      }
    }
  }
}

// =============================================================================
// 3. Blackwell sm_121a Tensor-Core FlashAttention-2 Prefill Kernel
// =============================================================================
// Grid:  dim3((M + 3) / 4, kHkv=2, 1)
// Block: dim3(128) = 4 warps (Br = 4 Q tokens x 16 GQA heads = 64 Q rows/CTA)
// SMEM:  32 KiB static (s_K[64][128] + s_V[64][128]) -> 3 CTAs/SM (12 warps/SM)
// Regs:  <= 168 regs/thread, 0B stack/local spills!
// =============================================================================

template <bool IS_SWA, int32_t SWA_WIN = kSwaWin, bool IS_NVFP4 = (!IS_SWA),
          bool EVICT_L2_FIRST = true, bool DBUF = true>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
__global__ __launch_bounds__(128, 2)
#else
__global__ __launch_bounds__(128, 3)
#endif
void k_glimmer_tc_flash_prefill(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    int32_t gate_stride,
    __nv_bfloat16* __restrict__ attn_out,
    const void* __restrict__ kv_base,
    const glimmer_attn::BF16TokenKV* __restrict__ cur_kv_stage,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    int32_t M,
    float attn_scale,
    __half* __restrict__ pre_f16_out = nullptr) {
  static_assert(!IS_SWA || (SWA_WIN >= 16 && (SWA_WIN % 16) == 0),
                "SWA_WIN must be a positive multiple of 16");
  static_assert(!(IS_SWA && IS_NVFP4),
                "SWA ring layers use BF16 KV (IS_NVFP4 must be false when IS_SWA is true)");

  static constexpr int32_t WARPS = 4;
  static constexpr int32_t BC    = 64;

  // Reverse CTA launch order along M so longest causal/prefill tiles launch first
  // (eliminates tail-wave stragglers and maximizes cross-SM L2 KV cache sharing).
  const int32_t num_t_tiles = (M + WARPS - 1) >> 2;
  const int32_t t_tile      = (num_t_tiles - 1) - static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv        = static_cast<int32_t>(blockIdx.y);
  const int32_t t_block     = t_tile * WARPS;

  const int32_t tid     = threadIdx.x;
  const int32_t warp    = tid >> 5;
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;  // 0..7
  const int32_t tid4    = lane & 3;   // 0..3
  const int32_t m_id    = lane >> 3;  // 0..3
  const int32_t r_in_8  = lane & 7;   // 0..7

  const int32_t t      = t_block + warp;
  const bool    active = (t < M);

  glimmer_attn::pdl_wait_prior();

  const int32_t pos0      = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
  const int32_t t_last    = min(t_block + WARPS, M) - 1;
  const int32_t cta_k_beg = IS_SWA ? max(0, (pos0 + t_block) - (SWA_WIN - 1)) : 0;
  const int32_t cta_k_end = pos0 + t_last + 1;
  // Round down to 16-token superblock boundary so every 16-row slice aligns 1-to-1 with Block16KV.
  const int32_t k_start   = cta_k_beg & ~15;

  __shared__ alignas(16) uint16_t s_K[BC][kHd];
  __shared__ alignas(16) uint16_t s_V[BC][kHd];
  using NvStageT = typename std::conditional<(IS_NVFP4 && DBUF), NVFP4StageBC64, EmptySmemStage>::type;
  __shared__ alignas(16) NvStageT s_nv;

  // Load each warp's 16 GQA query heads directly into MMA A-fragment registers (32 regs/thr).
  uint32_t q_reg[8][4];
  if (active) {
    const __nv_bfloat16* q_tok = q + (static_cast<int64_t>(t) * kHq + h_kv * kGqaRatio) * kHd;
    const __nv_bfloat16* qr0   = q_tok + groupID * kHd;
    const __nv_bfloat16* qr1   = q_tok + (groupID + 8) * kHd;
#pragma unroll
    for (int32_t ko = 0; ko < 8; ++ko) {
      const int32_t d0 = ko * 16 + tid4 * 2;
      const int32_t d1 = d0 + 8;
      if constexpr (IS_NVFP4) {
        const __half2 h0 = glimmer_attn::bf16x2_to_f16x2_clamped(
            __ldg(reinterpret_cast<const __nv_bfloat162*>(qr0 + d0)));
        const __half2 h1 = glimmer_attn::bf16x2_to_f16x2_clamped(
            __ldg(reinterpret_cast<const __nv_bfloat162*>(qr1 + d0)));
        const __half2 h2 = glimmer_attn::bf16x2_to_f16x2_clamped(
            __ldg(reinterpret_cast<const __nv_bfloat162*>(qr0 + d1)));
        const __half2 h3 = glimmer_attn::bf16x2_to_f16x2_clamped(
            __ldg(reinterpret_cast<const __nv_bfloat162*>(qr1 + d1)));
        memcpy(&q_reg[ko][0], &h0, 4);
        memcpy(&q_reg[ko][1], &h1, 4);
        memcpy(&q_reg[ko][2], &h2, 4);
        memcpy(&q_reg[ko][3], &h3, 4);
      } else {
        q_reg[ko][0] = __ldg(reinterpret_cast<const uint32_t*>(qr0 + d0));
        q_reg[ko][1] = __ldg(reinterpret_cast<const uint32_t*>(qr1 + d0));
        q_reg[ko][2] = __ldg(reinterpret_cast<const uint32_t*>(qr0 + d1));
        q_reg[ko][3] = __ldg(reinterpret_cast<const uint32_t*>(qr1 + d1));
      }
    }
  }

  // Prologue: preload first BF16 K tile or raw packed NVFP4 K+V tile asynchronously.
  if constexpr (!IS_NVFP4) {
    if (k_start < cta_k_end) {
      load_bf16_bc64_async<IS_SWA, SWA_WIN, false>(
          s_K, reinterpret_cast<const glimmer_attn::BF16Block16KV*>(kv_base), cur_kv_stage,
          h_kv, k_start, pos0, cta_k_beg, cta_k_end, tid);
      cp_async_commit();
      cp_async_wait_all();
    }
    __syncthreads();
  } else if constexpr (DBUF) {
    const bool k_start_fast =
        (k_start >= cta_k_beg) && (k_start + BC <= cta_k_end) &&
        (cur_kv_stage == nullptr || (k_start + BC <= pos0));
    if (k_start < cta_k_end) {
      if (k_start_fast) {
        cp_async_nvfp4_bc64<128>(
            s_nv, reinterpret_cast<const glimmer_attn::NVFP4Block16KV*>(kv_base),
            h_kv, k_start, tid);
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();
        dequant_nvfp4_bc64_smem_to_kv(s_K, s_V, s_nv, tid);
      } else {
        load_nvfp4_bc64_mlp4<EVICT_L2_FIRST>(
            s_K, s_V, reinterpret_cast<const glimmer_attn::NVFP4Block16KV*>(kv_base), cur_kv_stage,
            h_kv, k_start, pos0, cta_k_beg, cta_k_end, tid);
      }
    }
    __syncthreads();
  }

  const int32_t q_pos  = pos0 + t;
  const int32_t k_lo_w = IS_SWA ? max(0, q_pos - (SWA_WIN - 1)) : 0;
  const int32_t k_hi_w = q_pos + 1;
  const float   scale_log2e = attn_scale * kLog2E;

  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;
  float o[16][4];
#pragma unroll
  for (int32_t j = 0; j < 16; ++j) {
    o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
  }

  const int32_t k_row_base = ((m_id & 2) << 2) + r_in_8;
  const int32_t v_row_base = ((m_id & 1) << 3) + r_in_8;

  for (int32_t k0 = k_start; k0 < cta_k_end; k0 += BC) {
    const bool has_next = (k0 + BC < cta_k_end);
    const bool next_fast =
        IS_NVFP4 && DBUF && has_next &&
        (k0 + BC >= cta_k_beg) && (k0 + 2 * BC <= cta_k_end) &&
        (cur_kv_stage == nullptr || (k0 + 2 * BC <= pos0));

    if constexpr (IS_NVFP4) {
      if constexpr (DBUF) {
        if (next_fast) {
          cp_async_nvfp4_bc64<128>(
              s_nv, reinterpret_cast<const glimmer_attn::NVFP4Block16KV*>(kv_base),
              h_kv, k0 + BC, tid);
          cp_async_commit();
        }
      } else {
        load_nvfp4_bc64_mlp4<EVICT_L2_FIRST>(
            s_K, s_V, reinterpret_cast<const glimmer_attn::NVFP4Block16KV*>(kv_base), cur_kv_stage,
            h_kv, k0, pos0, cta_k_beg, cta_k_end, tid);
        __syncthreads();
      }
    } else {
      // Overlap V_cur async transfer completely behind Q * K_cur^T + softmax!
      load_bf16_bc64_async<IS_SWA, SWA_WIN, true>(
          s_V, reinterpret_cast<const glimmer_attn::BF16Block16KV*>(kv_base), cur_kv_stage,
          h_kv, k0, pos0, cta_k_beg, cta_k_end, tid);
      cp_async_commit();
    }

    const int32_t tile_hi        = min(k0 + BC, cta_k_end);
    const bool    warp_has_valid = active && (max(k0, k_lo_w) < min(tile_hi, k_hi_w));
    const bool    full_tile      = (k0 >= k_lo_w) && (k0 + BC <= k_hi_w);
    const int32_t k_lim          = min(tile_hi, k_hi_w);

    // s[8][4] holds [16, 64] FP32 scores, then in-place stores packed pa[4][4] in s[0..3][0..3].
    float s[8][4];
    if (warp_has_valid) {
#pragma unroll
      for (int32_t n = 0; n < 8; ++n) {
        s[n][0] = 0.0f; s[n][1] = 0.0f; s[n][2] = 0.0f; s[n][3] = 0.0f;
      }

      // 1. S = Q * K^T: 64 mma.m16n8k16 fed by 32 bank-free ldmatrix.m8n8.x4 (0 Q LDS!)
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
          ldmatrix_x4(b0_lo, b1_lo, b0_hi, b1_hi, &s_K[k_row][swz_col8(k_row, k_c8)]);
          glimmer_attn::mma_m16n8k16<IS_NVFP4>(
              s[np * 2 + 0][0], s[np * 2 + 0][1], s[np * 2 + 0][2], s[np * 2 + 0][3],
              a0, a1, a2, a3, b0_lo, b1_lo);
          glimmer_attn::mma_m16n8k16<IS_NVFP4>(
              s[np * 2 + 1][0], s[np * 2 + 1][1], s[np * 2 + 1][2], s[np * 2 + 1][3],
              a0, a1, a2, a3, b0_hi, b1_hi);
        }
      }

      // 2. Exact FP32 online softmax (unscaled row-max + FMA exp2f + __all_sync skip rescale)
      float mt0 = -1.0e30f;
      float mt1 = -1.0e30f;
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
          if (!(kp0 >= k_lo_w && kp0 < k_lim))         { s[n][0] = -1.0e30f; s[n][2] = -1.0e30f; }
          if (!(kp0 + 1 >= k_lo_w && kp0 + 1 < k_lim)) { s[n][1] = -1.0e30f; s[n][3] = -1.0e30f; }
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
      if (full_tile) {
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
          s[ks][0] = __uint_as_float(glimmer_attn::pack_16x2_u32<IS_NVFP4>(p0, p1));
          s[ks][1] = __uint_as_float(glimmer_attn::pack_16x2_u32<IS_NVFP4>(p2, p3));
          s[ks][2] = __uint_as_float(glimmer_attn::pack_16x2_u32<IS_NVFP4>(p4, p5));
          s[ks][3] = __uint_as_float(glimmer_attn::pack_16x2_u32<IS_NVFP4>(p6, p7));
        }
      } else {
#pragma unroll
        for (int32_t ks = 0; ks < 4; ++ks) {
          const int32_t kp0 = k0 + ks * 16 + tid4 * 2;
          const bool v0 = (kp0 >= k_lo_w && kp0 < k_lim);
          const bool v1 = (kp0 + 1 >= k_lo_w && kp0 + 1 < k_lim);
          const bool v4 = (kp0 + 8 >= k_lo_w && kp0 + 8 < k_lim);
          const bool v5 = (kp0 + 9 >= k_lo_w && kp0 + 9 < k_lim);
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
          s[ks][0] = __uint_as_float(glimmer_attn::pack_16x2_u32<IS_NVFP4>(p0, p1));
          s[ks][1] = __uint_as_float(glimmer_attn::pack_16x2_u32<IS_NVFP4>(p2, p3));
          s[ks][2] = __uint_as_float(glimmer_attn::pack_16x2_u32<IS_NVFP4>(p4, p5));
          s[ks][3] = __uint_as_float(glimmer_attn::pack_16x2_u32<IS_NVFP4>(p6, p7));
        }
      }

      lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
      lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
      lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
      lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
      l0 += lt0;
      l1 += lt1;
    }

    // For BF16: finalize V_cur and overlap K_next async load completely behind O += P * V_cur!
    if constexpr (!IS_NVFP4) {
      cp_async_wait_all();
      __syncthreads();
      if (has_next) {
        load_bf16_bc64_async<IS_SWA, SWA_WIN, false>(
            s_K, reinterpret_cast<const glimmer_attn::BF16Block16KV*>(kv_base), cur_kv_stage,
            h_kv, k0 + BC, pos0, cta_k_beg, cta_k_end, tid);
        cp_async_commit();
      }
    }

    // 3. O += P * V: 64 mma.m16n8k16 fed by 32 bank-free ldmatrix.m8n8.x4.trans
    if (warp_has_valid) {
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
          ldmatrix_x4_trans(bv0_lo, bv1_lo, bv0_hi, bv1_hi, &s_V[v_row][swz_col8(v_row, v_c8)]);
          glimmer_attn::mma_m16n8k16<IS_NVFP4>(
              o[jp * 2 + 0][0], o[jp * 2 + 0][1], o[jp * 2 + 0][2], o[jp * 2 + 0][3],
              pa0, pa1, pa2, pa3, bv0_lo, bv1_lo);
          glimmer_attn::mma_m16n8k16<IS_NVFP4>(
              o[jp * 2 + 1][0], o[jp * 2 + 1][1], o[jp * 2 + 1][2], o[jp * 2 + 1][3],
              pa0, pa1, pa2, pa3, bv0_hi, bv1_hi);
        }
      }
    }

    if (has_next) {
      if constexpr (IS_NVFP4 && DBUF) {
        if (next_fast) {
          cp_async_wait_all();
        }
        __syncthreads();
        if (next_fast) {
          dequant_nvfp4_bc64_smem_to_kv(s_K, s_V, s_nv, tid);
        } else {
          load_nvfp4_bc64_mlp4<EVICT_L2_FIRST>(
              s_K, s_V, reinterpret_cast<const glimmer_attn::NVFP4Block16KV*>(kv_base), cur_kv_stage,
              h_kv, k0 + BC, pos0, cta_k_beg, cta_k_end, tid);
        }
        __syncthreads();
      } else {
        if constexpr (!IS_NVFP4) {
          cp_async_wait_all();
        }
        __syncthreads();
      }
    }
  }

  // 4. Epilogue: FP32 normalization + optional Sigmoid output gate -> BF16 (+ optional FP16)
  if (active) {
    const int32_t h0     = h_kv * kGqaRatio + groupID;
    const int32_t h1     = h0 + 8;
    const float   inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float   inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    __nv_bfloat16* out_row0 = attn_out + (static_cast<int64_t>(t) * kHq + h0) * kHd;
    __nv_bfloat16* out_row1 = attn_out + (static_cast<int64_t>(t) * kHq + h1) * kHd;
    __half*        f16_row0 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(t) * kHq + h0) * kHd) : nullptr;
    __half*        f16_row1 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(t) * kHq + h1) * kHd) : nullptr;

    if (gate != nullptr) {
      const __nv_bfloat16* g_row0 = gate + static_cast<int64_t>(t) * gate_stride + h0 * kHd;
      const __nv_bfloat16* g_row1 = gate + static_cast<int64_t>(t) * gate_stride + h1 * kHd;
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        const int32_t d  = j * 8 + tid4 * 2;
        const float2  g0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(g_row0 + d)));
        const float2  g1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(g_row1 + d)));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(
            (o[j][0] * inv_l0) * glimmer_attn::fast_sigmoid(g0.x),
            (o[j][1] * inv_l0) * glimmer_attn::fast_sigmoid(g0.y));
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(
            (o[j][2] * inv_l1) * glimmer_attn::fast_sigmoid(g1.x),
            (o[j][3] * inv_l1) * glimmer_attn::fast_sigmoid(g1.y));
        *reinterpret_cast<__nv_bfloat162*>(out_row0 + d) = b0;
        *reinterpret_cast<__nv_bfloat162*>(out_row1 + d) = b1;
        if (pre_f16_out != nullptr) {
          *reinterpret_cast<__half2*>(f16_row0 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b0);
          *reinterpret_cast<__half2*>(f16_row1 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b1);
        }
      }
    } else {
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        const int32_t d = j * 8 + tid4 * 2;
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(o[j][0] * inv_l0, o[j][1] * inv_l0);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(o[j][2] * inv_l1, o[j][3] * inv_l1);
        *reinterpret_cast<__nv_bfloat162*>(out_row0 + d) = b0;
        *reinterpret_cast<__nv_bfloat162*>(out_row1 + d) = b1;
        if (pre_f16_out != nullptr) {
          *reinterpret_cast<__half2*>(f16_row0 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b0);
          *reinterpret_cast<__half2*>(f16_row1 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b1);
        }
      }
    }
  }

  glimmer_attn::pdl_launch_dependents();
}

// =============================================================================
// 3b. High-SM Global NoPE NVFP4 Br=16 Specialization (512 Threads = 16 Warps)
// =============================================================================
// Grid:  dim3((M + 15) / 16, kHkv, 1)
// Block: dim3(512) = 16 warps (Br = 16 Q tokens x 16 GQA heads = 256 Q rows/CTA)
// Tile:  BC = 32 KV tokens (cuts redundant NVFP4 KV reads & dequants 4x vs Br=4)
// SMEM:  16 KiB (s_K[32][128] + s_V[32][128]) + 4.5 KiB NVFP4StageBC32 = 20.5 KiB
//        (<= 48 KiB static, leaving 107 KiB L1 on RTX 5090!)
// Regs:  Q streamed via __ldg from L1 (4 KiB/warp) + s[4][4] + o[16][4] <= 128 regs,
//        strictly 0B stack/local spills!
// =============================================================================

template <bool EVICT_L2_FIRST = true, bool DBUF = true>
__global__ __launch_bounds__(512, 1)
void k_glimmer_tc_flash_prefill_nvfp4_br16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    int32_t gate_stride,
    __nv_bfloat16* __restrict__ attn_out,
    const void* __restrict__ kv_base,
    const glimmer_attn::BF16TokenKV* __restrict__ cur_kv_stage,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    int32_t M,
    float attn_scale,
    __half* __restrict__ pre_f16_out = nullptr) {
  static constexpr int32_t WARPS = 16;
  static constexpr int32_t BC    = 32;

  const int32_t num_t_tiles = (M + WARPS - 1) >> 4;
  const int32_t t_tile      = (num_t_tiles - 1) - static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv        = static_cast<int32_t>(blockIdx.y);
  const int32_t t_block     = t_tile * WARPS;

  const int32_t tid     = threadIdx.x;
  const int32_t warp    = tid >> 5;
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid4    = lane & 3;
  const int32_t m_id    = lane >> 3;
  const int32_t r_in_8  = lane & 7;

  const int32_t t      = t_block + warp;
  const bool    active = (t < M);

  glimmer_attn::pdl_wait_prior();

  const int32_t pos0      = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
  const int32_t t_last    = min(t_block + WARPS, M) - 1;
  const int32_t cta_k_end = pos0 + t_last + 1;

  __shared__ alignas(16) uint16_t s_K[BC][kHd];
  __shared__ alignas(16) uint16_t s_V[BC][kHd];
  using NvStageT = typename std::conditional<DBUF, NVFP4StageBC32, EmptySmemStage>::type;
  __shared__ alignas(16) NvStageT s_nv;

  const auto* nv_blks = reinterpret_cast<const glimmer_attn::NVFP4Block16KV*>(kv_base);

  if constexpr (DBUF) {
    const bool k_start_fast =
        (BC <= cta_k_end) && (cur_kv_stage == nullptr || (BC <= pos0));
    if (0 < cta_k_end) {
      if (k_start_fast) {
        cp_async_nvfp4_bc32(s_nv, nv_blks, h_kv, 0, tid);
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();
        dequant_nvfp4_bc32_smem_to_kv(s_K, s_V, s_nv, tid);
      } else {
        load_nvfp4_bc32_general<EVICT_L2_FIRST>(
            s_K, s_V, nv_blks, cur_kv_stage, h_kv, 0, pos0, 0, cta_k_end, tid);
      }
    }
    __syncthreads();
  }

  const int32_t q_pos       = pos0 + t;
  const int32_t k_hi_w      = q_pos + 1;
  const float   scale_log2e = attn_scale * kLog2E;

  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;
  float o[16][4];
#pragma unroll
  for (int32_t j = 0; j < 16; ++j) {
    o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
  }

  const int32_t k_row_base = ((m_id & 2) << 2) + r_in_8;
  const int32_t v_row_base = ((m_id & 1) << 3) + r_in_8;

  for (int32_t k0 = 0; k0 < cta_k_end; k0 += BC) {
    const bool has_next = (k0 + BC < cta_k_end);
    const bool next_fast =
        DBUF && has_next && (k0 + 2 * BC <= cta_k_end) &&
        (cur_kv_stage == nullptr || (k0 + 2 * BC <= pos0));

    if constexpr (DBUF) {
      if (next_fast) {
        cp_async_nvfp4_bc32(s_nv, nv_blks, h_kv, k0 + BC, tid);
        cp_async_commit();
      }
    } else {
      load_nvfp4_bc32_general<EVICT_L2_FIRST>(
          s_K, s_V, nv_blks, cur_kv_stage, h_kv, k0, pos0, 0, cta_k_end, tid);
      __syncthreads();
    }

    const int32_t tile_hi        = min(k0 + BC, cta_k_end);
    const int32_t k_lim          = min(tile_hi, k_hi_w);
    const bool    warp_has_valid = active && (k0 < k_lim);
    const bool    full_tile      = (k0 + BC <= k_hi_w);

    float s[4][4];
    if (warp_has_valid) {
#pragma unroll
      for (int32_t n = 0; n < 4; ++n) {
        s[n][0] = 0.0f; s[n][1] = 0.0f; s[n][2] = 0.0f; s[n][3] = 0.0f;
      }

      const __nv_bfloat16* q_tok = q + (static_cast<int64_t>(t) * kHq + h_kv * kGqaRatio) * kHd;
      const __nv_bfloat16* qr0   = q_tok + groupID * kHd;
      const __nv_bfloat16* qr1   = q_tok + (groupID + 8) * kHd;

      // 1. S = Q * K^T: Q streamed via __ldg from L1 (4 KiB/warp, 100% L1-resident!)
#pragma unroll 1
      for (int32_t ko = 0; ko < 8; ++ko) {
        const int32_t d0 = ko * 16 + tid4 * 2;
        const int32_t d1 = d0 + 8;
        const __half2 h0 = glimmer_attn::bf16x2_to_f16x2_clamped(
            __ldg(reinterpret_cast<const __nv_bfloat162*>(qr0 + d0)));
        const __half2 h1 = glimmer_attn::bf16x2_to_f16x2_clamped(
            __ldg(reinterpret_cast<const __nv_bfloat162*>(qr1 + d0)));
        const __half2 h2 = glimmer_attn::bf16x2_to_f16x2_clamped(
            __ldg(reinterpret_cast<const __nv_bfloat162*>(qr0 + d1)));
        const __half2 h3 = glimmer_attn::bf16x2_to_f16x2_clamped(
            __ldg(reinterpret_cast<const __nv_bfloat162*>(qr1 + d1)));
        uint32_t a0, a1, a2, a3;
        memcpy(&a0, &h0, 4);
        memcpy(&a1, &h1, 4);
        memcpy(&a2, &h2, 4);
        memcpy(&a3, &h3, 4);
        const int32_t k_c8 = ko * 2 + (m_id & 1);
#pragma unroll
        for (int32_t np = 0; np < 2; ++np) {
          const int32_t k_row = np * 16 + k_row_base;
          uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
          ldmatrix_x4(b0_lo, b1_lo, b0_hi, b1_hi, &s_K[k_row][swz_col8(k_row, k_c8)]);
          glimmer_attn::mma_m16n8k16<true>(
              s[np * 2 + 0][0], s[np * 2 + 0][1], s[np * 2 + 0][2], s[np * 2 + 0][3],
              a0, a1, a2, a3, b0_lo, b1_lo);
          glimmer_attn::mma_m16n8k16<true>(
              s[np * 2 + 1][0], s[np * 2 + 1][1], s[np * 2 + 1][2], s[np * 2 + 1][3],
              a0, a1, a2, a3, b0_hi, b1_hi);
        }
      }

      // 2. Exact FP32 online softmax (in-place s[0..1] <- pa[0..1])
      float mt0 = -1.0e30f;
      float mt1 = -1.0e30f;
      if (full_tile) {
#pragma unroll
        for (int32_t n = 0; n < 4; ++n) {
          mt0 = fmaxf(mt0, fmaxf(s[n][0], s[n][1]));
          mt1 = fmaxf(mt1, fmaxf(s[n][2], s[n][3]));
        }
      } else {
#pragma unroll
        for (int32_t n = 0; n < 4; ++n) {
          const int32_t kp0 = k0 + n * 8 + tid4 * 2;
          if (!(kp0 < k_lim))     { s[n][0] = -1.0e30f; s[n][2] = -1.0e30f; }
          if (!(kp0 + 1 < k_lim)) { s[n][1] = -1.0e30f; s[n][3] = -1.0e30f; }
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
      if (full_tile) {
#pragma unroll
        for (int32_t ks = 0; ks < 2; ++ks) {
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
        for (int32_t ks = 0; ks < 2; ++ks) {
          const int32_t kp0 = k0 + ks * 16 + tid4 * 2;
          const bool v0 = (kp0 < k_lim);
          const bool v1 = (kp0 + 1 < k_lim);
          const bool v4 = (kp0 + 8 < k_lim);
          const bool v5 = (kp0 + 9 < k_lim);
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

      // 3. O += P * V
#pragma unroll
      for (int32_t ks = 0; ks < 2; ++ks) {
        const uint32_t pa0   = __float_as_uint(s[ks][0]);
        const uint32_t pa1   = __float_as_uint(s[ks][1]);
        const uint32_t pa2   = __float_as_uint(s[ks][2]);
        const uint32_t pa3   = __float_as_uint(s[ks][3]);
        const int32_t  v_row = ks * 16 + v_row_base;
#pragma unroll
        for (int32_t jp = 0; jp < 8; ++jp) {
          const int32_t v_c8 = jp * 2 + (m_id >> 1);
          uint32_t bv0_lo, bv1_lo, bv0_hi, bv1_hi;
          ldmatrix_x4_trans(bv0_lo, bv1_lo, bv0_hi, bv1_hi, &s_V[v_row][swz_col8(v_row, v_c8)]);
          glimmer_attn::mma_m16n8k16<true>(
              o[jp * 2 + 0][0], o[jp * 2 + 0][1], o[jp * 2 + 0][2], o[jp * 2 + 0][3],
              pa0, pa1, pa2, pa3, bv0_lo, bv1_lo);
          glimmer_attn::mma_m16n8k16<true>(
              o[jp * 2 + 1][0], o[jp * 2 + 1][1], o[jp * 2 + 1][2], o[jp * 2 + 1][3],
              pa0, pa1, pa2, pa3, bv0_hi, bv1_hi);
        }
      }
    }

    if (has_next) {
      if constexpr (DBUF) {
        if (next_fast) {
          cp_async_wait_all();
        }
        __syncthreads();
        if (next_fast) {
          dequant_nvfp4_bc32_smem_to_kv(s_K, s_V, s_nv, tid);
        } else {
          load_nvfp4_bc32_general<EVICT_L2_FIRST>(
              s_K, s_V, nv_blks, cur_kv_stage, h_kv, k0 + BC, pos0, 0, cta_k_end, tid);
        }
        __syncthreads();
      } else {
        __syncthreads();
      }
    }
  }

  // 4. Epilogue: FP32 normalization + optional Sigmoid output gate -> BF16 (+ optional FP16)
  if (active) {
    const int32_t h0     = h_kv * kGqaRatio + groupID;
    const int32_t h1     = h0 + 8;
    const float   inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float   inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    __nv_bfloat16* out_row0 = attn_out + (static_cast<int64_t>(t) * kHq + h0) * kHd;
    __nv_bfloat16* out_row1 = attn_out + (static_cast<int64_t>(t) * kHq + h1) * kHd;
    __half*        f16_row0 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(t) * kHq + h0) * kHd) : nullptr;
    __half*        f16_row1 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(t) * kHq + h1) * kHd) : nullptr;

    if (gate != nullptr) {
      const __nv_bfloat16* g_row0 = gate + static_cast<int64_t>(t) * gate_stride + h0 * kHd;
      const __nv_bfloat16* g_row1 = gate + static_cast<int64_t>(t) * gate_stride + h1 * kHd;
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        const int32_t d  = j * 8 + tid4 * 2;
        const float2  g0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(g_row0 + d)));
        const float2  g1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(g_row1 + d)));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(
            (o[j][0] * inv_l0) * glimmer_attn::fast_sigmoid(g0.x),
            (o[j][1] * inv_l0) * glimmer_attn::fast_sigmoid(g0.y));
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(
            (o[j][2] * inv_l1) * glimmer_attn::fast_sigmoid(g1.x),
            (o[j][3] * inv_l1) * glimmer_attn::fast_sigmoid(g1.y));
        *reinterpret_cast<__nv_bfloat162*>(out_row0 + d) = b0;
        *reinterpret_cast<__nv_bfloat162*>(out_row1 + d) = b1;
        if (pre_f16_out != nullptr) {
          *reinterpret_cast<__half2*>(f16_row0 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b0);
          *reinterpret_cast<__half2*>(f16_row1 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b1);
        }
      }
    } else {
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        const int32_t d = j * 8 + tid4 * 2;
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(o[j][0] * inv_l0, o[j][1] * inv_l0);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(o[j][2] * inv_l1, o[j][3] * inv_l1);
        *reinterpret_cast<__nv_bfloat162*>(out_row0 + d) = b0;
        *reinterpret_cast<__nv_bfloat162*>(out_row1 + d) = b1;
        if (pre_f16_out != nullptr) {
          *reinterpret_cast<__half2*>(f16_row0 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b0);
          *reinterpret_cast<__half2*>(f16_row1 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b1);
        }
      }
    }
  }

  glimmer_attn::pdl_launch_dependents();
}

// =============================================================================
// 3c. Global NoPE NVFP4 Br=8, BC=32 SMEM-Q specialization (DBUF=false, 48 KiB SMEM)
// Grid:  dim3((M + 7) / 8, kHkv, 1)
// Block: dim3(256) = 8 warps (Br = 8 Q tokens x 16 GQA heads = 128 Q rows/CTA)
// Occ:   __launch_bounds__(256, 2) -> 2 CTAs/SM = 16 warps/SM, 96 KiB SMEM/SM, <=128 regs, 0B spill
// Q is pre-converted BF16->FP16 once into warp-private XOR-swizzled s_Q[8][16][128] (32 KiB)
// and fed via bank-free ldmatrix.m8n8.x4 (zero L1 reload, zero BF16->FP16 re-conversion, -32 regs).
// =============================================================================

template <bool EVICT_L2_FIRST = true>
__device__ __forceinline__ void load_nvfp4_bc32_fast(
    uint16_t (&s_K)[32][kHd],
    uint16_t (&s_V)[32][kHd],
    const glimmer_attn::NVFP4Block16KV* __restrict__ blks,
    int32_t h_kv,
    int32_t k0,
    int32_t tid) {
  const bool    is_v = (tid >= 128);
  const int32_t idx  = tid & 127;
  const int32_t r    = idx >> 2;  // 0..31
  const int32_t bp   = idx & 3;   // 0..3
  const int32_t tr   = r & 15;
  const int32_t c0   = bp * 4;
  const auto& ht = blks[(k0 + r) >> 4].head[h_kv];
  const uint4 qv = ldg_l2_256_u4<EVICT_L2_FIRST>(
      reinterpret_cast<const uint4*>(is_v ? ht.v_q[tr] : ht.k_q[tr]) + bp);
  const uint16_t sc = __ldg(
      reinterpret_cast<const uint16_t*>(is_v ? ht.v_sc[tr] : ht.k_sc[tr]) + bp);
  const __half2 sp = glimmer_attn::ue4m3x2_to_half2(sc);
  uint16_t (*dst)[kHd] = is_v ? s_V : s_K;
  __half2 d[8];
  glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(qv.x, qv.y), __low2half2(sp), d);
  *reinterpret_cast<uint4*>(&dst[r][swz_col8(r, c0 + 0)]) = *reinterpret_cast<const uint4*>(&d[0]);
  *reinterpret_cast<uint4*>(&dst[r][swz_col8(r, c0 + 1)]) = *reinterpret_cast<const uint4*>(&d[4]);
  glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(qv.z, qv.w), __high2half2(sp), d);
  *reinterpret_cast<uint4*>(&dst[r][swz_col8(r, c0 + 2)]) = *reinterpret_cast<const uint4*>(&d[0]);
  *reinterpret_cast<uint4*>(&dst[r][swz_col8(r, c0 + 3)]) = *reinterpret_cast<const uint4*>(&d[4]);
}

template <bool EVICT_L2_FIRST = true>
__global__ __launch_bounds__(256, 2)
void k_glimmer_tc_flash_prefill_nvfp4_br8(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    int32_t gate_stride,
    __nv_bfloat16* __restrict__ attn_out,
    const void* __restrict__ kv_base,
    const glimmer_attn::BF16TokenKV* __restrict__ cur_kv_stage,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    int32_t M,
    float attn_scale,
    __half* __restrict__ pre_f16_out = nullptr) {
  static constexpr int32_t WARPS = 8;
  static constexpr int32_t BC    = 32;

  const int32_t num_t_tiles = (M + WARPS - 1) >> 3;
  const int32_t t_tile      = (num_t_tiles - 1) - static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv        = static_cast<int32_t>(blockIdx.y);
  const int32_t t_block     = t_tile * WARPS;
  const int32_t tid         = static_cast<int32_t>(threadIdx.x);
  const int32_t warp        = tid >> 5;
  const int32_t lane        = tid & 31;
  const int32_t t           = t_block + warp;
  const bool    active      = (t < M);

  glimmer_attn::pdl_wait_prior();

  const int32_t pos0      = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
  const int32_t cta_k_end = pos0 + min(t_block + WARPS, M);

  // Exact 48 KiB static SMEM (fits 2 CTAs/SM = 96 KiB on sm_120a/sm_121a without opt-in).
  __shared__ alignas(16) uint16_t s_Q[WARPS][kGqaRatio][kHd];
  __shared__ alignas(16) uint16_t s_K[BC][kHd];
  __shared__ alignas(16) uint16_t s_V[BC][kHd];

  // Pre-convert Q [16, 128] BF16->FP16 once into warp-private XOR-swizzled s_Q (no cross-warp sync).
  if (active) {
    const __nv_bfloat16* q_tok = q + (static_cast<int64_t>(t) * kHq + h_kv * kGqaRatio) * kHd;
#pragma unroll
    for (int32_t it = 0; it < 8; ++it) {
      const int32_t idx = it * 32 + lane;
      const int32_t qh  = idx >> 4;
      const int32_t c8  = idx & 15;
      const uint4   bv  = __ldg(reinterpret_cast<const uint4*>(q_tok + qh * kHd + c8 * 8));
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
      __half2 h2[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        h2[k] = glimmer_attn::bf16x2_to_f16x2_clamped(b2[k]);
      }
      *reinterpret_cast<uint4*>(&s_Q[warp][qh][swz_col8(qh, c8)]) =
          *reinterpret_cast<const uint4*>(h2);
    }
  }

  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;
  float o[16][4];
#pragma unroll
  for (int32_t j = 0; j < 16; ++j) {
    o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
  }

  const auto* nv_blks = reinterpret_cast<const glimmer_attn::NVFP4Block16KV*>(kv_base);

#pragma unroll 1
  for (int32_t k0 = 0; k0 < cta_k_end; k0 += BC) {
    if ((k0 + BC <= cta_k_end) && (cur_kv_stage == nullptr || (k0 + BC <= pos0))) {
      load_nvfp4_bc32_fast<EVICT_L2_FIRST>(s_K, s_V, nv_blks, h_kv, k0, tid);
    } else {
      load_nvfp4_bc32_general<EVICT_L2_FIRST>(
          s_K, s_V, nv_blks, cur_kv_stage, h_kv, k0, pos0, 0, cta_k_end, tid);
    }
    __syncthreads();

    const int32_t l_id   = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t t4     = l_id & 3;
    const int32_t m_id   = l_id >> 3;
    const int32_t r_in_8 = l_id & 7;
    const int32_t k_hi_w = pos0 + t + 1;
    const int32_t k_lim  = min(min(k0 + BC, cta_k_end), k_hi_w);
    if (active && (k0 < k_lim)) {
      const float scale_log2e = attn_scale * kLog2E;
      const bool  full_tile   = (k0 + BC <= k_hi_w);
      const int32_t k_row_base = ((m_id & 2) << 2) + r_in_8;

      float s[4][4];
#pragma unroll
      for (int32_t n = 0; n < 4; ++n) {
        s[n][0] = 0.0f; s[n][1] = 0.0f; s[n][2] = 0.0f; s[n][3] = 0.0f;
      }

      // 1. S = Q * K^T: bank-free ldmatrix.x4 on pre-converted s_Q[warp] & s_K (0B spill!)
      const int32_t q_row = ((m_id & 1) << 3) + r_in_8;
#pragma unroll
      for (int32_t ko = 0; ko < 8; ++ko) {
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, &s_Q[warp][q_row][swz_col8(q_row, ko * 2 + (m_id >> 1))]);
        const int32_t k_c8 = ko * 2 + (m_id & 1);
#pragma unroll
        for (int32_t np = 0; np < 2; ++np) {
          const int32_t k_row = np * 16 + k_row_base;
          uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
          ldmatrix_x4(b0_lo, b1_lo, b0_hi, b1_hi, &s_K[k_row][swz_col8(k_row, k_c8)]);
          glimmer_attn::mma_m16n8k16<true>(
              s[np * 2 + 0][0], s[np * 2 + 0][1], s[np * 2 + 0][2], s[np * 2 + 0][3],
              a0, a1, a2, a3, b0_lo, b1_lo);
          glimmer_attn::mma_m16n8k16<true>(
              s[np * 2 + 1][0], s[np * 2 + 1][1], s[np * 2 + 1][2], s[np * 2 + 1][3],
              a0, a1, a2, a3, b0_hi, b1_hi);
        }
      }

      // 2. Exact FP32 online softmax (in-place s[0..1] <- pa[0..1])
      float mt0 = -1.0e30f;
      float mt1 = -1.0e30f;
      if (full_tile) {
#pragma unroll
        for (int32_t n = 0; n < 4; ++n) {
          mt0 = fmaxf(mt0, fmaxf(s[n][0], s[n][1]));
          mt1 = fmaxf(mt1, fmaxf(s[n][2], s[n][3]));
        }
      } else {
#pragma unroll
        for (int32_t n = 0; n < 4; ++n) {
          const int32_t kp0 = k0 + n * 8 + t4 * 2;
          if (!(kp0 < k_lim))     { s[n][0] = -1.0e30f; s[n][2] = -1.0e30f; }
          if (!(kp0 + 1 < k_lim)) { s[n][1] = -1.0e30f; s[n][3] = -1.0e30f; }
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
      if (full_tile) {
#pragma unroll
        for (int32_t ks = 0; ks < 2; ++ks) {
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
        for (int32_t ks = 0; ks < 2; ++ks) {
          const int32_t kp0 = k0 + ks * 16 + t4 * 2;
          const bool v0 = (kp0 < k_lim);
          const bool v1 = (kp0 + 1 < k_lim);
          const bool v4 = (kp0 + 8 < k_lim);
          const bool v5 = (kp0 + 9 < k_lim);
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

      // 3. O += P * V
      const int32_t v_row_base = ((m_id & 1) << 3) + r_in_8;
#pragma unroll
      for (int32_t ks = 0; ks < 2; ++ks) {
        const uint32_t pa0   = __float_as_uint(s[ks][0]);
        const uint32_t pa1   = __float_as_uint(s[ks][1]);
        const uint32_t pa2   = __float_as_uint(s[ks][2]);
        const uint32_t pa3   = __float_as_uint(s[ks][3]);
        const int32_t  v_row = ks * 16 + v_row_base;
#pragma unroll
        for (int32_t jp = 0; jp < 8; ++jp) {
          const int32_t v_c8 = jp * 2 + (m_id >> 1);
          uint32_t bv0_lo, bv1_lo, bv0_hi, bv1_hi;
          ldmatrix_x4_trans(bv0_lo, bv1_lo, bv0_hi, bv1_hi, &s_V[v_row][swz_col8(v_row, v_c8)]);
          glimmer_attn::mma_m16n8k16<true>(
              o[jp * 2 + 0][0], o[jp * 2 + 0][1], o[jp * 2 + 0][2], o[jp * 2 + 0][3],
              pa0, pa1, pa2, pa3, bv0_lo, bv1_lo);
          glimmer_attn::mma_m16n8k16<true>(
              o[jp * 2 + 1][0], o[jp * 2 + 1][1], o[jp * 2 + 1][2], o[jp * 2 + 1][3],
              pa0, pa1, pa2, pa3, bv0_hi, bv1_hi);
        }
      }
    }

    if (k0 + BC < cta_k_end) {
      __syncthreads();
    }
  }

  // 4. Epilogue: FP32 normalization + optional Sigmoid output gate -> BF16 (+ optional FP16)
  if (active) {
    const int32_t groupID = lane >> 2;
    const int32_t tid4    = lane & 3;
    const int32_t h0      = h_kv * kGqaRatio + groupID;
    const int32_t h1      = h0 + 8;
    const float   inv_l0  = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float   inv_l1  = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    __nv_bfloat16* out_row0 = attn_out + (static_cast<int64_t>(t) * kHq + h0) * kHd;
    __nv_bfloat16* out_row1 = attn_out + (static_cast<int64_t>(t) * kHq + h1) * kHd;
    __half*        f16_row0 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(t) * kHq + h0) * kHd) : nullptr;
    __half*        f16_row1 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(t) * kHq + h1) * kHd) : nullptr;

    if (gate != nullptr) {
      const __nv_bfloat16* g_row0 = gate + static_cast<int64_t>(t) * gate_stride + h0 * kHd;
      const __nv_bfloat16* g_row1 = gate + static_cast<int64_t>(t) * gate_stride + h1 * kHd;
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        const int32_t d  = j * 8 + tid4 * 2;
        const float2  g0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(g_row0 + d)));
        const float2  g1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(g_row1 + d)));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(
            (o[j][0] * inv_l0) * glimmer_attn::fast_sigmoid(g0.x),
            (o[j][1] * inv_l0) * glimmer_attn::fast_sigmoid(g0.y));
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(
            (o[j][2] * inv_l1) * glimmer_attn::fast_sigmoid(g1.x),
            (o[j][3] * inv_l1) * glimmer_attn::fast_sigmoid(g1.y));
        *reinterpret_cast<__nv_bfloat162*>(out_row0 + d) = b0;
        *reinterpret_cast<__nv_bfloat162*>(out_row1 + d) = b1;
        if (pre_f16_out != nullptr) {
          *reinterpret_cast<__half2*>(f16_row0 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b0);
          *reinterpret_cast<__half2*>(f16_row1 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b1);
        }
      }
    } else {
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        const int32_t d = j * 8 + tid4 * 2;
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(o[j][0] * inv_l0, o[j][1] * inv_l0);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(o[j][2] * inv_l1, o[j][3] * inv_l1);
        *reinterpret_cast<__nv_bfloat162*>(out_row0 + d) = b0;
        *reinterpret_cast<__nv_bfloat162*>(out_row1 + d) = b1;
        if (pre_f16_out != nullptr) {
          *reinterpret_cast<__half2*>(f16_row0 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b0);
          *reinterpret_cast<__half2*>(f16_row1 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b1);
        }
      }
    }
  }

  glimmer_attn::pdl_launch_dependents();
}

#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
// =============================================================================
// 3c-sparse. Global NoPE NVFP4 Br=8, BC=32 QSA-4M Block-Sparse Prefill (:8086 ONLY)
// Attends to: (1) QSA-4M selected 32-token L1 blocks strictly < (pos0 & ~31),
//             (2) exact causal intra-chunk tokens [pos0 & ~31, pos0 + t].
// Falls back to exact dense [0, pos0 + t] if d_cnt_32[h_kv] < 0!
// Exact 48 KiB static SMEM, 0B stack/spills, identical MMA & softmax math.
// =============================================================================

template <bool EVICT_L2_FIRST = true, bool PROV_ON = false>
__global__ __launch_bounds__(256, PROV_ON ? 1 : 2)
void k_glimmer_tc_flash_prefill_nvfp4_br8_sparse(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    int32_t gate_stride,
    __nv_bfloat16* __restrict__ attn_out,
    const void* __restrict__ kv_base,
    const glimmer_attn::BF16TokenKV* __restrict__ cur_kv_stage,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    int32_t M,
    float attn_scale,
    __half* __restrict__ pre_f16_out,
    const uint32_t* __restrict__ d_sel_32,
    const int32_t* __restrict__ d_cnt_32,
    int32_t cap32,
    const float* __restrict__ d_prov_layer_bias = nullptr,
    const uint8_t* __restrict__ d_kv_prov = nullptr,
    int32_t prov_n_tags = 0,
    int32_t prov_max_ctx = 0) {
  static constexpr int32_t WARPS = 8;
  static constexpr int32_t BC    = 32;

  const int32_t num_t_tiles = (M + WARPS - 1) >> 3;
  const int32_t t_tile      = (num_t_tiles - 1) - static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv        = static_cast<int32_t>(blockIdx.y);
  const int32_t t_block     = t_tile * WARPS;
  const int32_t tid         = static_cast<int32_t>(threadIdx.x);
  const int32_t warp        = tid >> 5;
  const int32_t lane        = tid & 31;
  const int32_t t           = t_block + warp;
  const bool    active      = (t < M);

  glimmer_attn::pdl_wait_prior();

  const int32_t pos0      = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
  const int32_t cta_k_end = pos0 + min(t_block + WARPS, M);
  const int32_t hist_end  = pos0 & ~31;

  const int32_t raw_c32    = (d_cnt_32 != nullptr && d_sel_32 != nullptr) ? __ldg(d_cnt_32 + h_kv) : -1;
  const bool    use_sparse = (raw_c32 >= 0) && (hist_end > 0);
  const int32_t n_sp       = use_sparse ? min(raw_c32, cap32) : 0;
  const int32_t loc_start  = use_sparse ? hist_end : 0;
  const int32_t n_loc      = (cta_k_end > loc_start) ? ((cta_k_end - loc_start + BC - 1) >> 5) : 0;
  const int32_t total_it   = n_sp + n_loc;
  const uint32_t* sel_row  = use_sparse ? (d_sel_32 + static_cast<size_t>(h_kv) * cap32) : nullptr;

  __shared__ alignas(16) uint16_t s_Q[WARPS][kGqaRatio][kHd];
  __shared__ alignas(16) uint16_t s_K[BC][kHd];
  __shared__ alignas(16) uint16_t s_V[BC][kHd];

  if (active) {
    const __nv_bfloat16* q_tok = q + (static_cast<int64_t>(t) * kHq + h_kv * kGqaRatio) * kHd;
#pragma unroll
    for (int32_t it = 0; it < 8; ++it) {
      const int32_t idx = it * 32 + lane;
      const int32_t qh  = idx >> 4;
      const int32_t c8  = idx & 15;
      const uint4   bv  = __ldg(reinterpret_cast<const uint4*>(q_tok + qh * kHd + c8 * 8));
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
      __half2 h2[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) h2[k] = glimmer_attn::bf16x2_to_f16x2_clamped(b2[k]);
      *reinterpret_cast<uint4*>(&s_Q[warp][qh][swz_col8(qh, c8)]) =
          *reinterpret_cast<const uint4*>(h2);
    }
  }

  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;
  float o[16][4];
#pragma unroll
  for (int32_t j = 0; j < 16; ++j) {
    o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
  }

  const auto* nv_blks = reinterpret_cast<const glimmer_attn::NVFP4Block16KV*>(kv_base);
  bool need_prev_sync = false;

#pragma unroll 1
  for (int32_t iter = 0; iter < total_it; ++iter) {
    int32_t k0;
    if (iter < n_sp) {
      // Bound the raw uint32 L1 id BEFORE shifting (no int32 overflow on corrupt/huge ids).
      const uint32_t sel_id = __ldg(sel_row + iter);
      if (sel_id >= static_cast<uint32_t>(hist_end >> 5)) continue;
      k0 = static_cast<int32_t>(sel_id) << 5;
    } else {
      k0 = loc_start + (iter - n_sp) * BC;
    }
    if (need_prev_sync) __syncthreads();
    if ((k0 + BC <= cta_k_end) && (cur_kv_stage == nullptr || (k0 + BC <= pos0))) {
      load_nvfp4_bc32_fast<EVICT_L2_FIRST>(s_K, s_V, nv_blks, h_kv, k0, tid);
    } else {
      load_nvfp4_bc32_general<EVICT_L2_FIRST>(
          s_K, s_V, nv_blks, cur_kv_stage, h_kv, k0, pos0, 0, cta_k_end, tid);
    }
    __syncthreads();
    need_prev_sync = true;

    const int32_t l_id   = tid & 31;
    const int32_t t4     = l_id & 3;
    const int32_t m_id   = l_id >> 3;
    const int32_t r_in_8 = l_id & 7;
    const int32_t k_hi_w = pos0 + t + 1;
    const int32_t k_lim  = min(min(k0 + BC, cta_k_end), k_hi_w);
    if (active && (k0 < k_lim)) {
      const float   scale_log2e = attn_scale * kLog2E;
      const bool    full_tile   = (k0 + BC <= k_hi_w);
      const int32_t k_row_base  = ((m_id & 2) << 2) + r_in_8;
      float s[4][4];
#pragma unroll
      for (int32_t n = 0; n < 4; ++n) { s[n][0] = 0.0f; s[n][1] = 0.0f; s[n][2] = 0.0f; s[n][3] = 0.0f; }

      const int32_t q_row = ((m_id & 1) << 3) + r_in_8;
#pragma unroll
      for (int32_t ko = 0; ko < 8; ++ko) {
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, &s_Q[warp][q_row][swz_col8(q_row, ko * 2 + (m_id >> 1))]);
        const int32_t k_c8 = ko * 2 + (m_id & 1);
#pragma unroll
        for (int32_t np = 0; np < 2; ++np) {
          const int32_t k_row = np * 16 + k_row_base;
          uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
          ldmatrix_x4(b0_lo, b1_lo, b0_hi, b1_hi, &s_K[k_row][swz_col8(k_row, k_c8)]);
          glimmer_attn::mma_m16n8k16<true>(
              s[np * 2 + 0][0], s[np * 2 + 0][1], s[np * 2 + 0][2], s[np * 2 + 0][3],
              a0, a1, a2, a3, b0_lo, b1_lo);
          glimmer_attn::mma_m16n8k16<true>(
              s[np * 2 + 1][0], s[np * 2 + 1][1], s[np * 2 + 1][2], s[np * 2 + 1][3],
              a0, a1, a2, a3, b0_hi, b1_hi);
        }
      }

      if constexpr (PROV_ON) {
        if (d_prov_layer_bias != nullptr && d_kv_prov != nullptr &&
            (prov_n_tags == 5 || prov_n_tags == 6)) {
          const int32_t h0_off = (h_kv * kGqaRatio + (l_id >> 2)) * prov_n_tags;
          const int32_t h1_off = h0_off + 8 * prov_n_tags;
          const float   inv_sc = 1.0f / attn_scale;
#pragma unroll
          for (int32_t n = 0; n < 4; ++n) {
            const int32_t kp0 = k0 + n * 8 + t4 * 2;
            if ((full_tile || kp0 < k_lim) && kp0 >= 0 && kp0 < prov_max_ctx) {
              const uint8_t tg = __ldg(d_kv_prov + kp0);
              if (tg < static_cast<uint8_t>(prov_n_tags)) {
                s[n][0] = fmaf(__ldg(d_prov_layer_bias + h0_off + tg), inv_sc, s[n][0]);
                s[n][2] = fmaf(__ldg(d_prov_layer_bias + h1_off + tg), inv_sc, s[n][2]);
              }
            }
            const int32_t kp1 = kp0 + 1;
            if ((full_tile || kp1 < k_lim) && kp1 >= 0 && kp1 < prov_max_ctx) {
              const uint8_t tg = __ldg(d_kv_prov + kp1);
              if (tg < static_cast<uint8_t>(prov_n_tags)) {
                s[n][1] = fmaf(__ldg(d_prov_layer_bias + h0_off + tg), inv_sc, s[n][1]);
                s[n][3] = fmaf(__ldg(d_prov_layer_bias + h1_off + tg), inv_sc, s[n][3]);
              }
            }
          }
        }
      }

      float mt0 = -1.0e30f;
      float mt1 = -1.0e30f;
      if (full_tile) {
#pragma unroll
        for (int32_t n = 0; n < 4; ++n) {
          mt0 = fmaxf(mt0, fmaxf(s[n][0], s[n][1]));
          mt1 = fmaxf(mt1, fmaxf(s[n][2], s[n][3]));
        }
      } else {
#pragma unroll
        for (int32_t n = 0; n < 4; ++n) {
          const int32_t kp0 = k0 + n * 8 + t4 * 2;
          if (!(kp0 < k_lim))     { s[n][0] = -1.0e30f; s[n][2] = -1.0e30f; }
          if (!(kp0 + 1 < k_lim)) { s[n][1] = -1.0e30f; s[n][3] = -1.0e30f; }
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
        l0 *= al0; l1 *= al1;
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) { o[j][0] *= al0; o[j][1] *= al0; o[j][2] *= al1; o[j][3] *= al1; }
      }
      m0 = m0_new; m1 = m1_new;

      float lt0 = 0.0f, lt1 = 0.0f;
      if (full_tile) {
#pragma unroll
        for (int32_t ks = 0; ks < 2; ++ks) {
          const float p0 = exp2f(fmaf(s[ks * 2 + 0][0], scale_log2e, neg_m0_sc));
          const float p1 = exp2f(fmaf(s[ks * 2 + 0][1], scale_log2e, neg_m0_sc));
          const float p2 = exp2f(fmaf(s[ks * 2 + 0][2], scale_log2e, neg_m1_sc));
          const float p3 = exp2f(fmaf(s[ks * 2 + 0][3], scale_log2e, neg_m1_sc));
          const float p4 = exp2f(fmaf(s[ks * 2 + 1][0], scale_log2e, neg_m0_sc));
          const float p5 = exp2f(fmaf(s[ks * 2 + 1][1], scale_log2e, neg_m0_sc));
          const float p6 = exp2f(fmaf(s[ks * 2 + 1][2], scale_log2e, neg_m1_sc));
          const float p7 = exp2f(fmaf(s[ks * 2 + 1][3], scale_log2e, neg_m1_sc));
          lt0 += (p0 + p1) + (p4 + p5); lt1 += (p2 + p3) + (p6 + p7);
          s[ks][0] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p0, p1));
          s[ks][1] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p2, p3));
          s[ks][2] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p4, p5));
          s[ks][3] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p6, p7));
        }
      } else {
#pragma unroll
        for (int32_t ks = 0; ks < 2; ++ks) {
          const int32_t kp0 = k0 + ks * 16 + t4 * 2;
          const bool v0 = (kp0 < k_lim), v1 = (kp0 + 1 < k_lim), v4 = (kp0 + 8 < k_lim), v5 = (kp0 + 9 < k_lim);
          const float p0 = v0 ? exp2f(fmaf(s[ks * 2 + 0][0], scale_log2e, neg_m0_sc)) : 0.0f;
          const float p1 = v1 ? exp2f(fmaf(s[ks * 2 + 0][1], scale_log2e, neg_m0_sc)) : 0.0f;
          const float p2 = v0 ? exp2f(fmaf(s[ks * 2 + 0][2], scale_log2e, neg_m1_sc)) : 0.0f;
          const float p3 = v1 ? exp2f(fmaf(s[ks * 2 + 0][3], scale_log2e, neg_m1_sc)) : 0.0f;
          const float p4 = v4 ? exp2f(fmaf(s[ks * 2 + 1][0], scale_log2e, neg_m0_sc)) : 0.0f;
          const float p5 = v5 ? exp2f(fmaf(s[ks * 2 + 1][1], scale_log2e, neg_m0_sc)) : 0.0f;
          const float p6 = v4 ? exp2f(fmaf(s[ks * 2 + 1][2], scale_log2e, neg_m1_sc)) : 0.0f;
          const float p7 = v5 ? exp2f(fmaf(s[ks * 2 + 1][3], scale_log2e, neg_m1_sc)) : 0.0f;
          lt0 += (p0 + p1) + (p4 + p5); lt1 += (p2 + p3) + (p6 + p7);
          s[ks][0] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p0, p1));
          s[ks][1] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p2, p3));
          s[ks][2] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p4, p5));
          s[ks][3] = __uint_as_float(glimmer_attn::pack_16x2_u32<true>(p6, p7));
        }
      }
      lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1); lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
      lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1); lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
      l0 += lt0; l1 += lt1;

      const int32_t v_row_base = ((m_id & 1) << 3) + r_in_8;
#pragma unroll
      for (int32_t ks = 0; ks < 2; ++ks) {
        const uint32_t pa0 = __float_as_uint(s[ks][0]), pa1 = __float_as_uint(s[ks][1]);
        const uint32_t pa2 = __float_as_uint(s[ks][2]), pa3 = __float_as_uint(s[ks][3]);
        const int32_t v_row = ks * 16 + v_row_base;
#pragma unroll
        for (int32_t jp = 0; jp < 8; ++jp) {
          const int32_t v_c8 = jp * 2 + (m_id >> 1);
          uint32_t bv0_lo, bv1_lo, bv0_hi, bv1_hi;
          ldmatrix_x4_trans(bv0_lo, bv1_lo, bv0_hi, bv1_hi, &s_V[v_row][swz_col8(v_row, v_c8)]);
          glimmer_attn::mma_m16n8k16<true>(
              o[jp * 2 + 0][0], o[jp * 2 + 0][1], o[jp * 2 + 0][2], o[jp * 2 + 0][3],
              pa0, pa1, pa2, pa3, bv0_lo, bv1_lo);
          glimmer_attn::mma_m16n8k16<true>(
              o[jp * 2 + 1][0], o[jp * 2 + 1][1], o[jp * 2 + 1][2], o[jp * 2 + 1][3],
              pa0, pa1, pa2, pa3, bv0_hi, bv1_hi);
        }
      }
    }
  }

  if (active) {
    const int32_t groupID = lane >> 2;
    const int32_t tid4    = lane & 3;
    const int32_t h0      = h_kv * kGqaRatio + groupID;
    const int32_t h1      = h0 + 8;
    const float   inv_l0  = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float   inv_l1  = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    __nv_bfloat16* out_row0 = attn_out + (static_cast<int64_t>(t) * kHq + h0) * kHd;
    __nv_bfloat16* out_row1 = attn_out + (static_cast<int64_t>(t) * kHq + h1) * kHd;
    __half*        f16_row0 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(t) * kHq + h0) * kHd) : nullptr;
    __half*        f16_row1 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(t) * kHq + h1) * kHd) : nullptr;
    if (gate != nullptr) {
      const __nv_bfloat16* g_row0 = gate + static_cast<int64_t>(t) * gate_stride + h0 * kHd;
      const __nv_bfloat16* g_row1 = gate + static_cast<int64_t>(t) * gate_stride + h1 * kHd;
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        const int32_t d = j * 8 + tid4 * 2;
        const float2 g0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(g_row0 + d)));
        const float2 g1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(g_row1 + d)));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn((o[j][0] * inv_l0) * glimmer_attn::fast_sigmoid(g0.x), (o[j][1] * inv_l0) * glimmer_attn::fast_sigmoid(g0.y));
        const __nv_bfloat162 b1 = __floats2bfloat162_rn((o[j][2] * inv_l1) * glimmer_attn::fast_sigmoid(g1.x), (o[j][3] * inv_l1) * glimmer_attn::fast_sigmoid(g1.y));
        *reinterpret_cast<__nv_bfloat162*>(out_row0 + d) = b0;
        *reinterpret_cast<__nv_bfloat162*>(out_row1 + d) = b1;
        if (pre_f16_out != nullptr) {
          *reinterpret_cast<__half2*>(f16_row0 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b0);
          *reinterpret_cast<__half2*>(f16_row1 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b1);
        }
      }
    } else {
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        const int32_t d = j * 8 + tid4 * 2;
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(o[j][0] * inv_l0, o[j][1] * inv_l0);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(o[j][2] * inv_l1, o[j][3] * inv_l1);
        *reinterpret_cast<__nv_bfloat162*>(out_row0 + d) = b0;
        *reinterpret_cast<__nv_bfloat162*>(out_row1 + d) = b1;
        if (pre_f16_out != nullptr) {
          *reinterpret_cast<__half2*>(f16_row0 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b0);
          *reinterpret_cast<__half2*>(f16_row1 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b1);
        }
      }
    }
  }
  glimmer_attn::pdl_launch_dependents();
}
#endif  // STRATA_ENABLE_SUPERLUMINAL_ENABLED

// =============================================================================
// 3d. High-SM SWA-2048 BF16 Br=8, BC=32 SMEM-Q Specialization (49,152 B SMEM)
// Grid:  dim3((M + 7) / 8, kHkv, 1)
// Block: dim3(256) = 8 warps (Br = 8 Q tokens x 16 GQA heads = 128 Q rows/CTA)
// SMEM:  s_Q[8][16][128](32,768 B) + s_K[32][128](8,192 B) + s_V[32][128](8,192 B)
//        = 49,152 B (48.0 KiB) -> 2 * 49,152 = 98,304 B <= 102,400 B (100 KiB SMEM/SM
//        on sm_120a/sm_121a, 4,096 B spare, 16 warps/SM = +33% warp occ vs Br=4!).
// =============================================================================

template <int32_t SWA_WIN, bool IS_V>
__device__ __forceinline__ void load_bf16_bc32_swa_async(
    uint16_t (&s_tile)[32][kHd],
    const glimmer_attn::BF16Block16KV* __restrict__ blks,
    const glimmer_attn::BF16TokenKV* __restrict__ cur_stage,
    int32_t h_kv,
    int32_t k0,
    int32_t pos0,
    int32_t cta_k_beg,
    int32_t cta_k_end,
    int32_t tid) {
  const int32_t r0 = tid >> 4;          // 0..15
  const int32_t c8 = tid & 15;          // 0..15 (x8 BF16s = 16B)
  const int32_t col_swz = swz_col8(r0, c8);

  const bool all_valid = (k0 >= cta_k_beg) && (k0 + 32 <= cta_k_end);
  if (all_valid && (cur_stage == nullptr || (k0 + 32 <= pos0))) {
    const int32_t sb_base = k0 >> 4;
#pragma unroll
    for (int32_t sb = 0; sb < 2; ++sb) {
      const int32_t b_idx = wrap_swa_block<true, SWA_WIN>(sb_base + sb);
      const auto& ht = blks[b_idx].head[h_kv];
      const __nv_bfloat16 (*mat)[kHd] = IS_V ? ht.v : ht.k;
      cp_async_cg_16_l2_256(&s_tile[sb * 16 + r0][col_swz], &mat[r0][c8 * 8]);
    }
  } else if (all_valid && cur_stage != nullptr && k0 >= pos0) {
    const glimmer_attn::BF16TokenKV* base_tok = cur_stage + (k0 - pos0) + r0;
#pragma unroll
    for (int32_t it = 0; it < 2; ++it) {
      const glimmer_attn::BF16TokenKV* tok = base_tok + it * 16;
      cp_async_cg_16_l2_256(
          &s_tile[r0 + it * 16][col_swz],
          (IS_V ? tok->v[h_kv] : tok->k[h_kv]) + c8 * 8);
    }
  } else {
#pragma unroll 1
    for (int32_t it = 0; it < 2; ++it) {
      const int32_t r  = r0 + it * 16;
      const int32_t kp = k0 + r;
      const bool valid = (kp >= cta_k_beg && kp < cta_k_end);
      const int32_t ks = valid ? kp : cta_k_beg;
      const void* src_ptr;
      if (cur_stage != nullptr && ks >= pos0) {
        const glimmer_attn::BF16TokenKV* tok = cur_stage + (ks - pos0);
        src_ptr = (IS_V ? tok->v[h_kv] : tok->k[h_kv]) + c8 * 8;
      } else {
        const int32_t b_idx = wrap_swa_block<true, SWA_WIN>(ks >> 4);
        const auto& ht = blks[b_idx].head[h_kv];
        src_ptr = (IS_V ? ht.v[ks & 15] : ht.k[ks & 15]) + c8 * 8;
      }
      cp_async_cg_16_l2_256_z(&s_tile[r][col_swz], src_ptr, valid ? 16 : 0);
    }
  }
}

__device__ __forceinline__ int32_t swa_br8_t_block(int32_t M) {
  return (((M + 7) >> 3) - 1 - static_cast<int32_t>(blockIdx.x)) * 8;
}

template <int32_t SWA_WIN = kSwaWin>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
__global__ __launch_bounds__(256, 1)
#else
__global__ __launch_bounds__(256, 2)
#endif
void k_glimmer_tc_flash_prefill_swa_br8(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    int32_t gate_stride,
    __nv_bfloat16* __restrict__ attn_out,
    const void* __restrict__ kv_base,
    const glimmer_attn::BF16TokenKV* __restrict__ cur_kv_stage,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    int32_t M,
    float attn_scale,
    __half* __restrict__ pre_f16_out = nullptr) {
  static_assert(SWA_WIN >= 16 && (SWA_WIN % 16) == 0,
                "SWA_WIN must be a positive multiple of 16");
  static constexpr int32_t WARPS = 8;
  static constexpr int32_t BC    = 32;
  static_assert((static_cast<size_t>(WARPS) * kGqaRatio * kHd + 2u * BC * kHd) * sizeof(uint16_t) == 49152u,
                "SWA Br=8 static SMEM must remain exactly 49,152 B");
  static_assert(49152u * 2u <= 102400u,
                "SWA Br=8 2 CTAs/SM must fit 100 KiB SMEM on sm_120a");

  glimmer_attn::pdl_wait_prior();

  const int32_t pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;

  __shared__ alignas(16) uint16_t s_Q[WARPS][kGqaRatio][kHd];
  __shared__ alignas(16) uint16_t s_K[BC][kHd];
  __shared__ alignas(16) uint16_t s_V[BC][kHd];

  // Issue prologue K_0 async transfer before copying Q into warp-private XOR-swizzled s_Q.
  // Keep loop-invariant scalars scoped tightly so only pos0/cta_k_end/k0 stay live in the loop.
  int32_t cta_k_end;
  int32_t k_start;
  {
    const int32_t t_block   = swa_br8_t_block(M);
    const int32_t t_last    = min(t_block + WARPS, M) - 1;
    const int32_t cta_k_beg = max(0, (pos0 + t_block) - (SWA_WIN - 1));
    cta_k_end = pos0 + t_last + 1;
    k_start   = cta_k_beg & ~15;
    if (k_start < cta_k_end) {
      load_bf16_bc32_swa_async<SWA_WIN, false>(
          s_K, reinterpret_cast<const glimmer_attn::BF16Block16KV*>(kv_base),
          cur_kv_stage, static_cast<int32_t>(blockIdx.y), k_start, pos0,
          cta_k_beg, cta_k_end, static_cast<int32_t>(threadIdx.x));
      cp_async_commit();
    }
  }

  {
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t t    = swa_br8_t_block(M) + warp;
    if (t < M) {
      const int32_t h_kv = static_cast<int32_t>(blockIdx.y);
      const __nv_bfloat16* q_tok = q + (static_cast<int64_t>(t) * kHq + h_kv * kGqaRatio) * kHd;
#pragma unroll
      for (int32_t it = 0; it < 8; ++it) {
        const int32_t idx = it * 32 + lane;
        const int32_t qh  = idx >> 4;
        const int32_t c8  = idx & 15;
        *reinterpret_cast<uint4*>(&s_Q[warp][qh][swz_col8(qh, c8)]) =
            __ldg(reinterpret_cast<const uint4*>(q_tok + qh * kHd + c8 * 8));
      }
    }
  }

  cp_async_wait_all();
  __syncthreads();

  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;
  float o[16][4];
#pragma unroll
  for (int32_t j = 0; j < 16; ++j) {
    o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
  }

#pragma unroll 1
  for (int32_t k0 = k_start; k0 < cta_k_end; k0 += BC) {
    {
      const int32_t cta_k_beg = max(0, (pos0 + swa_br8_t_block(M)) - (SWA_WIN - 1));
      load_bf16_bc32_swa_async<SWA_WIN, true>(
          s_V, reinterpret_cast<const glimmer_attn::BF16Block16KV*>(kv_base),
          cur_kv_stage, static_cast<int32_t>(blockIdx.y), k0, pos0,
          cta_k_beg, cta_k_end, static_cast<int32_t>(threadIdx.x));
      cp_async_commit();
    }

    bool warp_has_valid;
    bool full_tile;
    {
      const int32_t t_cur  = swa_br8_t_block(M) + (static_cast<int32_t>(threadIdx.x) >> 5);
      const int32_t q_pos  = pos0 + t_cur;
      const int32_t k_lo_w = max(0, q_pos - (SWA_WIN - 1));
      const int32_t k_hi_w = q_pos + 1;
      const int32_t k_lim  = min(min(k0 + BC, cta_k_end), k_hi_w);
      warp_has_valid = (t_cur < M) && (max(k0, k_lo_w) < k_lim);
      full_tile      = (k0 >= k_lo_w) && (k0 + BC <= k_hi_w);
    }

    // Only packed P (8 regs) crosses the barrier and K_next async load; s[4][4] stays strictly scoped.
    uint32_t pa[2][4];
    if (warp_has_valid) {
      float s[4][4];
#pragma unroll
      for (int32_t n = 0; n < 4; ++n) {
        s[n][0] = 0.0f; s[n][1] = 0.0f; s[n][2] = 0.0f; s[n][3] = 0.0f;
      }

      // 1. S = Q * K^T: bank-free ldmatrix.x4 on BF16 s_Q[warp] & s_K.
      //    Keep ko unroll=1 (np stays unrolled so s[4][4] remains in regs) to prevent
      //    hoisted swizzled SMEM address duplication from pushing past the 128-reg cap.
      {
        const int32_t tid        = static_cast<int32_t>(threadIdx.x);
        const int32_t warp       = tid >> 5;
        const int32_t l_id       = tid & 31;
        const int32_t m_id       = l_id >> 3;
        const int32_t r_in_8     = l_id & 7;
        const int32_t k_row_base = ((m_id & 2) << 2) + r_in_8;
        const int32_t q_row      = ((m_id & 1) << 3) + r_in_8;

#pragma unroll 1
        for (int32_t ko = 0; ko < 8; ++ko) {
          uint32_t a0, a1, a2, a3;
          ldmatrix_x4(a0, a1, a2, a3, &s_Q[warp][q_row][swz_col8(q_row, ko * 2 + (m_id >> 1))]);
          const int32_t k_c8 = ko * 2 + (m_id & 1);
#pragma unroll
          for (int32_t np = 0; np < 2; ++np) {
            const int32_t k_row = np * 16 + k_row_base;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            ldmatrix_x4(b0_lo, b1_lo, b0_hi, b1_hi, &s_K[k_row][swz_col8(k_row, k_c8)]);
            glimmer_attn::mma_m16n8k16<false>(
                s[np * 2 + 0][0], s[np * 2 + 0][1], s[np * 2 + 0][2], s[np * 2 + 0][3],
                a0, a1, a2, a3, b0_lo, b1_lo);
            glimmer_attn::mma_m16n8k16<false>(
                s[np * 2 + 1][0], s[np * 2 + 1][1], s[np * 2 + 1][2], s[np * 2 + 1][3],
                a0, a1, a2, a3, b0_hi, b1_hi);
          }
        }
      }

      // 2. Exact FP32 online softmax (in-place s[0..1] <- packed P, then export to pa[2][4])
      float mt0 = -1.0e30f;
      float mt1 = -1.0e30f;
      if (full_tile) {
#pragma unroll
        for (int32_t n = 0; n < 4; ++n) {
          mt0 = fmaxf(mt0, fmaxf(s[n][0], s[n][1]));
          mt1 = fmaxf(mt1, fmaxf(s[n][2], s[n][3]));
        }
      } else {
        const int32_t l_t4   = static_cast<int32_t>(threadIdx.x) & 3;
        const int32_t q_pos  = pos0 + swa_br8_t_block(M) + (static_cast<int32_t>(threadIdx.x) >> 5);
        const int32_t k_lo_w = max(0, q_pos - (SWA_WIN - 1));
        const int32_t k_lim  = min(min(k0 + BC, cta_k_end), q_pos + 1);
#pragma unroll
        for (int32_t n = 0; n < 4; ++n) {
          const int32_t kp0 = k0 + n * 8 + l_t4 * 2;
          if (!(kp0 >= k_lo_w && kp0 < k_lim))         { s[n][0] = -1.0e30f; s[n][2] = -1.0e30f; }
          if (!(kp0 + 1 >= k_lo_w && kp0 + 1 < k_lim)) { s[n][1] = -1.0e30f; s[n][3] = -1.0e30f; }
          mt0 = fmaxf(mt0, fmaxf(s[n][0], s[n][1]));
          mt1 = fmaxf(mt1, fmaxf(s[n][2], s[n][3]));
        }
      }

      mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
      mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));
      mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
      mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));

      const float scale_log2e = attn_scale * kLog2E;
      const float m0_new      = fmaxf(m0, mt0);
      const float m1_new      = fmaxf(m1, mt1);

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
      const float neg_m0_sc = -m0 * scale_log2e;
      const float neg_m1_sc = -m1 * scale_log2e;

      float lt0 = 0.0f;
      float lt1 = 0.0f;
      if (full_tile) {
#pragma unroll
        for (int32_t ks = 0; ks < 2; ++ks) {
          float p0 = exp2f(fmaf(s[ks * 2 + 0][0], scale_log2e, neg_m0_sc));
          float p1 = exp2f(fmaf(s[ks * 2 + 0][1], scale_log2e, neg_m0_sc));
          lt0 += (p0 + p1);
          const uint32_t pk0 = glimmer_attn::pack_16x2_u32<false>(p0, p1);
          p0 = exp2f(fmaf(s[ks * 2 + 0][2], scale_log2e, neg_m1_sc));
          p1 = exp2f(fmaf(s[ks * 2 + 0][3], scale_log2e, neg_m1_sc));
          lt1 += (p0 + p1);
          const uint32_t pk1 = glimmer_attn::pack_16x2_u32<false>(p0, p1);
          p0 = exp2f(fmaf(s[ks * 2 + 1][0], scale_log2e, neg_m0_sc));
          p1 = exp2f(fmaf(s[ks * 2 + 1][1], scale_log2e, neg_m0_sc));
          lt0 += (p0 + p1);
          const uint32_t pk2 = glimmer_attn::pack_16x2_u32<false>(p0, p1);
          p0 = exp2f(fmaf(s[ks * 2 + 1][2], scale_log2e, neg_m1_sc));
          p1 = exp2f(fmaf(s[ks * 2 + 1][3], scale_log2e, neg_m1_sc));
          lt1 += (p0 + p1);
          const uint32_t pk3 = glimmer_attn::pack_16x2_u32<false>(p0, p1);
          s[ks][0] = __uint_as_float(pk0);
          s[ks][1] = __uint_as_float(pk1);
          s[ks][2] = __uint_as_float(pk2);
          s[ks][3] = __uint_as_float(pk3);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          // Zero-instruction scheduler fence so ks=0/1 exp2f temporaries do not overlap.
          asm volatile("" : "+f"(s[ks][0]), "+f"(s[ks][1]), "+f"(s[ks][2]), "+f"(s[ks][3]));
#endif
        }
      } else {
        const int32_t l_t4   = static_cast<int32_t>(threadIdx.x) & 3;
        const int32_t q_pos  = pos0 + swa_br8_t_block(M) + (static_cast<int32_t>(threadIdx.x) >> 5);
        const int32_t k_lo_w = max(0, q_pos - (SWA_WIN - 1));
        const int32_t k_lim  = min(min(k0 + BC, cta_k_end), q_pos + 1);
#pragma unroll
        for (int32_t ks = 0; ks < 2; ++ks) {
          const int32_t kp0 = k0 + ks * 16 + l_t4 * 2;
          const bool v0 = (kp0 >= k_lo_w && kp0 < k_lim);
          const bool v1 = (kp0 + 1 >= k_lo_w && kp0 + 1 < k_lim);
          const bool v4 = (kp0 + 8 >= k_lo_w && kp0 + 8 < k_lim);
          const bool v5 = (kp0 + 9 >= k_lo_w && kp0 + 9 < k_lim);
          float p0 = v0 ? exp2f(fmaf(s[ks * 2 + 0][0], scale_log2e, neg_m0_sc)) : 0.0f;
          float p1 = v1 ? exp2f(fmaf(s[ks * 2 + 0][1], scale_log2e, neg_m0_sc)) : 0.0f;
          lt0 += (p0 + p1);
          const uint32_t pk0 = glimmer_attn::pack_16x2_u32<false>(p0, p1);
          p0 = v0 ? exp2f(fmaf(s[ks * 2 + 0][2], scale_log2e, neg_m1_sc)) : 0.0f;
          p1 = v1 ? exp2f(fmaf(s[ks * 2 + 0][3], scale_log2e, neg_m1_sc)) : 0.0f;
          lt1 += (p0 + p1);
          const uint32_t pk1 = glimmer_attn::pack_16x2_u32<false>(p0, p1);
          p0 = v4 ? exp2f(fmaf(s[ks * 2 + 1][0], scale_log2e, neg_m0_sc)) : 0.0f;
          p1 = v5 ? exp2f(fmaf(s[ks * 2 + 1][1], scale_log2e, neg_m0_sc)) : 0.0f;
          lt0 += (p0 + p1);
          const uint32_t pk2 = glimmer_attn::pack_16x2_u32<false>(p0, p1);
          p0 = v4 ? exp2f(fmaf(s[ks * 2 + 1][2], scale_log2e, neg_m1_sc)) : 0.0f;
          p1 = v5 ? exp2f(fmaf(s[ks * 2 + 1][3], scale_log2e, neg_m1_sc)) : 0.0f;
          lt1 += (p0 + p1);
          const uint32_t pk3 = glimmer_attn::pack_16x2_u32<false>(p0, p1);
          s[ks][0] = __uint_as_float(pk0);
          s[ks][1] = __uint_as_float(pk1);
          s[ks][2] = __uint_as_float(pk2);
          s[ks][3] = __uint_as_float(pk3);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          asm volatile("" : "+f"(s[ks][0]), "+f"(s[ks][1]), "+f"(s[ks][2]), "+f"(s[ks][3]));
#endif
        }
      }

      lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
      lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
      lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
      lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
      l0 += lt0;
      l1 += lt1;

      pa[0][0] = __float_as_uint(s[0][0]);
      pa[0][1] = __float_as_uint(s[0][1]);
      pa[0][2] = __float_as_uint(s[0][2]);
      pa[0][3] = __float_as_uint(s[0][3]);
      pa[1][0] = __float_as_uint(s[1][0]);
      pa[1][1] = __float_as_uint(s[1][1]);
      pa[1][2] = __float_as_uint(s[1][2]);
      pa[1][3] = __float_as_uint(s[1][3]);
    }

    // Finalize V_cur and overlap K_next async load completely behind O += P * V_cur!
    cp_async_wait_all();
    __syncthreads();
    if (k0 + BC < cta_k_end) {
      const int32_t cta_k_beg = max(0, (pos0 + swa_br8_t_block(M)) - (SWA_WIN - 1));
      load_bf16_bc32_swa_async<SWA_WIN, false>(
          s_K, reinterpret_cast<const glimmer_attn::BF16Block16KV*>(kv_base),
          cur_kv_stage, static_cast<int32_t>(blockIdx.y), k0 + BC, pos0,
          cta_k_beg, cta_k_end, static_cast<int32_t>(threadIdx.x));
      cp_async_commit();
    }

    // 3. O += P * V: bank-free ldmatrix.x4.trans on BF16 s_V
    if (warp_has_valid) {
      const int32_t l_id       = static_cast<int32_t>(threadIdx.x) & 31;
      const int32_t m_id       = l_id >> 3;
      const int32_t r_in_8     = l_id & 7;
      const int32_t v_row_base = ((m_id & 1) << 3) + r_in_8;
#pragma unroll
      for (int32_t ks = 0; ks < 2; ++ks) {
        const uint32_t pa0   = pa[ks][0];
        const uint32_t pa1   = pa[ks][1];
        const uint32_t pa2   = pa[ks][2];
        const uint32_t pa3   = pa[ks][3];
        const int32_t  v_row = ks * 16 + v_row_base;
#pragma unroll
        for (int32_t jp = 0; jp < 8; ++jp) {
          const int32_t v_c8 = jp * 2 + (m_id >> 1);
          uint32_t bv0_lo, bv1_lo, bv0_hi, bv1_hi;
          ldmatrix_x4_trans(bv0_lo, bv1_lo, bv0_hi, bv1_hi, &s_V[v_row][swz_col8(v_row, v_c8)]);
          glimmer_attn::mma_m16n8k16<false>(
              o[jp * 2 + 0][0], o[jp * 2 + 0][1], o[jp * 2 + 0][2], o[jp * 2 + 0][3],
              pa0, pa1, pa2, pa3, bv0_lo, bv1_lo);
          glimmer_attn::mma_m16n8k16<false>(
              o[jp * 2 + 1][0], o[jp * 2 + 1][1], o[jp * 2 + 1][2], o[jp * 2 + 1][3],
              pa0, pa1, pa2, pa3, bv0_hi, bv1_hi);
        }
      }
    }

    if (k0 + BC < cta_k_end) {
      cp_async_wait_all();
      __syncthreads();
    }
  }

  // 4. Epilogue: FP32 normalization + optional Sigmoid output gate -> BF16 (+ optional FP16)
  const int32_t t = swa_br8_t_block(M) + (static_cast<int32_t>(threadIdx.x) >> 5);
  if (t < M) {
    const int32_t lane    = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t h_kv    = static_cast<int32_t>(blockIdx.y);
    const int32_t groupID = lane >> 2;
    const int32_t tid4    = lane & 3;
    const int32_t h0      = h_kv * kGqaRatio + groupID;
    const int32_t h1      = h0 + 8;
    const float   inv_l0  = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float   inv_l1  = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

    __nv_bfloat16* out_row0 = attn_out + (static_cast<int64_t>(t) * kHq + h0) * kHd;
    __nv_bfloat16* out_row1 = attn_out + (static_cast<int64_t>(t) * kHq + h1) * kHd;
    __half*        f16_row0 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(t) * kHq + h0) * kHd) : nullptr;
    __half*        f16_row1 = pre_f16_out ? (pre_f16_out + (static_cast<int64_t>(t) * kHq + h1) * kHd) : nullptr;

    if (gate != nullptr) {
      const __nv_bfloat16* g_row0 = gate + static_cast<int64_t>(t) * gate_stride + h0 * kHd;
      const __nv_bfloat16* g_row1 = gate + static_cast<int64_t>(t) * gate_stride + h1 * kHd;
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        const int32_t d  = j * 8 + tid4 * 2;
        const float2  g0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(g_row0 + d)));
        const float2  g1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(g_row1 + d)));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(
            (o[j][0] * inv_l0) * glimmer_attn::fast_sigmoid(g0.x),
            (o[j][1] * inv_l0) * glimmer_attn::fast_sigmoid(g0.y));
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(
            (o[j][2] * inv_l1) * glimmer_attn::fast_sigmoid(g1.x),
            (o[j][3] * inv_l1) * glimmer_attn::fast_sigmoid(g1.y));
        *reinterpret_cast<__nv_bfloat162*>(out_row0 + d) = b0;
        *reinterpret_cast<__nv_bfloat162*>(out_row1 + d) = b1;
        if (pre_f16_out != nullptr) {
          *reinterpret_cast<__half2*>(f16_row0 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b0);
          *reinterpret_cast<__half2*>(f16_row1 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b1);
        }
      }
    } else {
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        const int32_t d = j * 8 + tid4 * 2;
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(o[j][0] * inv_l0, o[j][1] * inv_l0);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(o[j][2] * inv_l1, o[j][3] * inv_l1);
        *reinterpret_cast<__nv_bfloat162*>(out_row0 + d) = b0;
        *reinterpret_cast<__nv_bfloat162*>(out_row1 + d) = b1;
        if (pre_f16_out != nullptr) {
          *reinterpret_cast<__half2*>(f16_row0 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b0);
          *reinterpret_cast<__half2*>(f16_row1 + d) = glimmer_attn::bf16x2_to_f16x2_clamped(b1);
        }
      }
    }
  }

  glimmer_attn::pdl_launch_dependents();
}
// =============================================================================

static inline int32_t cached_device_num_sms() {
  static std::atomic<int32_t> s_sms[16]{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
    (void)cudaGetLastError();
    dev = 0;
  }
  int32_t cached = s_sms[dev].load(std::memory_order_acquire);
  if (cached <= 0) {
    int sms = 48;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
      (void)cudaGetLastError();
      sms = 48;
    }
    cached = (sms > 0) ? sms : 48;
    s_sms[dev].store(cached, std::memory_order_release);
  }
  return cached;
}

static inline void launch_glimmer_tc_flash_prefill_raw(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    int32_t gate_stride,
    __nv_bfloat16* attn_out,
    const void* kv_base,
    const glimmer_attn::BF16TokenKV* cur_kv_stage,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t M,
    bool is_swa,
    bool is_nvfp4,
    float attn_scale = kAttnScale,
    cudaStream_t stream = nullptr,
    __half* pre_f16_out = nullptr,
    bool keep_kv_in_l2 = false,
    bool enable_multiq32 = false) {
  if (M <= 0) return;
  if (is_swa) {
    static const bool use_swa_br8 = []() {
      const char* ev = std::getenv("NEUTR_TC_PF_SWA_BR8");
      return !(ev != nullptr && ev[0] == '0' && ev[1] == '\0');
    }();
    static const int32_t swa_br8_min_m = []() {
      const char* ev = std::getenv("NEUTR_TC_PF_SWA_BR8_MIN_M");
      return (ev != nullptr && std::atoi(ev) > 0) ? std::atoi(ev) : 1024;
    }();
    if (use_swa_br8 && cached_device_num_sms() > 128 && M >= swa_br8_min_m) {
      const dim3 grid((M + 7) / 8, kHkv, 1);
      const dim3 block(256);
      glimmer_attn::launch_kernel_pdl(
          k_glimmer_tc_flash_prefill_swa_br8<kSwaWin>, grid, block, 0, stream,
          q, gate, gate_stride, attn_out, kv_base, cur_kv_stage,
          d_pos0, pos0_host, M, attn_scale, pre_f16_out);
    } else {
      const dim3 grid((M + 3) / 4, kHkv, 1);
      const dim3 block(128);
      glimmer_attn::launch_kernel_pdl(
          k_glimmer_tc_flash_prefill<true, kSwaWin, false, true, false>, grid, block, 0, stream,
          q, gate, gate_stride, attn_out, kv_base, cur_kv_stage,
          d_pos0, pos0_host, M, attn_scale, pre_f16_out);
    }
  } else if (is_nvfp4) {
    // Hyper-Prefill Path 1 (opt-in GLIMMER_HYPERPREFILL_MULTIQ32=1, strict 0.000000 KL exact):
    // 4 Q/warp x 8 warps = 32 Q/CTA, 8x fewer Global NVFP4 KV loads & dequant ops, 32 KiB SMEM!
    if (enable_multiq32 && M >= 32) {
      glimmer_hyperprefill::launch_glimmer_tc_flash_prefill_global_multiq32(
          q, gate, gate_stride, attn_out, kv_base, cur_kv_stage,
          d_pos0, pos0_host, M, attn_scale, stream, pre_f16_out, keep_kv_in_l2);
      return;
    }
    static const bool use_br16 = []() {
      const char* ev = std::getenv("NEUTR_TC_PF_BR16");
      return (ev != nullptr && std::atoi(ev) != 0);
    }();
    static const bool use_dbuf = []() {
      const char* ev = std::getenv("NEUTR_TC_PF_DBUF");
      return (ev != nullptr && std::atoi(ev) != 0);
    }();
    static const int32_t br16_min_m = []() {
      const char* ev = std::getenv("NEUTR_TC_PF_BR16_MIN_M");
      return (ev != nullptr && std::atoi(ev) > 0) ? std::atoi(ev) : 16;
    }();
    static const bool use_br8 = []() {
      const char* ev = std::getenv("NEUTR_TC_PF_BR8");
      return (ev != nullptr && std::atoi(ev) != 0);
    }();
    static const int32_t br8_min_m = []() {
      const char* ev = std::getenv("NEUTR_TC_PF_BR8_MIN_M");
      return (ev != nullptr && std::atoi(ev) > 0) ? std::atoi(ev) : 8;
    }();
    const bool evict_l2 = !keep_kv_in_l2;
    if (use_br16 && cached_device_num_sms() > 64 && M >= br16_min_m) {
      const dim3 grid((M + 15) / 16, kHkv, 1);
      const dim3 block(512);
      if (evict_l2) {
        if (use_dbuf) {
          glimmer_attn::launch_kernel_pdl(
              k_glimmer_tc_flash_prefill_nvfp4_br16<true, true>, grid, block, 0, stream,
              q, gate, gate_stride, attn_out, kv_base, cur_kv_stage,
              d_pos0, pos0_host, M, attn_scale, pre_f16_out);
        } else {
          glimmer_attn::launch_kernel_pdl(
              k_glimmer_tc_flash_prefill_nvfp4_br16<true, false>, grid, block, 0, stream,
              q, gate, gate_stride, attn_out, kv_base, cur_kv_stage,
              d_pos0, pos0_host, M, attn_scale, pre_f16_out);
        }
      } else {
        if (use_dbuf) {
          glimmer_attn::launch_kernel_pdl(
              k_glimmer_tc_flash_prefill_nvfp4_br16<false, true>, grid, block, 0, stream,
              q, gate, gate_stride, attn_out, kv_base, cur_kv_stage,
              d_pos0, pos0_host, M, attn_scale, pre_f16_out);
        } else {
          glimmer_attn::launch_kernel_pdl(
              k_glimmer_tc_flash_prefill_nvfp4_br16<false, false>, grid, block, 0, stream,
              q, gate, gate_stride, attn_out, kv_base, cur_kv_stage,
              d_pos0, pos0_host, M, attn_scale, pre_f16_out);
        }
      }
    } else if (use_br8 && cached_device_num_sms() > 64 && M >= br8_min_m) {
      const dim3 grid((M + 7) / 8, kHkv, 1);
      const dim3 block(256);
      if (evict_l2) {
        glimmer_attn::launch_kernel_pdl(
            k_glimmer_tc_flash_prefill_nvfp4_br8<true>, grid, block, 0, stream,
            q, gate, gate_stride, attn_out, kv_base, cur_kv_stage,
            d_pos0, pos0_host, M, attn_scale, pre_f16_out);
      } else {
        glimmer_attn::launch_kernel_pdl(
            k_glimmer_tc_flash_prefill_nvfp4_br8<false>, grid, block, 0, stream,
            q, gate, gate_stride, attn_out, kv_base, cur_kv_stage,
            d_pos0, pos0_host, M, attn_scale, pre_f16_out);
      }
    } else {
      const dim3 grid((M + 3) / 4, kHkv, 1);
      const dim3 block(128);
      if (evict_l2) {
        if (use_dbuf) {
          glimmer_attn::launch_kernel_pdl(
              k_glimmer_tc_flash_prefill<false, 0, true, true, true>, grid, block, 0, stream,
              q, gate, gate_stride, attn_out, kv_base, cur_kv_stage,
              d_pos0, pos0_host, M, attn_scale, pre_f16_out);
        } else {
          glimmer_attn::launch_kernel_pdl(
              k_glimmer_tc_flash_prefill<false, 0, true, true, false>, grid, block, 0, stream,
              q, gate, gate_stride, attn_out, kv_base, cur_kv_stage,
              d_pos0, pos0_host, M, attn_scale, pre_f16_out);
        }
      } else {
        if (use_dbuf) {
          glimmer_attn::launch_kernel_pdl(
              k_glimmer_tc_flash_prefill<false, 0, true, false, true>, grid, block, 0, stream,
              q, gate, gate_stride, attn_out, kv_base, cur_kv_stage,
              d_pos0, pos0_host, M, attn_scale, pre_f16_out);
        } else {
          glimmer_attn::launch_kernel_pdl(
              k_glimmer_tc_flash_prefill<false, 0, true, false, false>, grid, block, 0, stream,
              q, gate, gate_stride, attn_out, kv_base, cur_kv_stage,
              d_pos0, pos0_host, M, attn_scale, pre_f16_out);
        }
      }
    }
  } else {
    const dim3 grid((M + 3) / 4, kHkv, 1);
    const dim3 block(128);
    glimmer_attn::launch_kernel_pdl(
        k_glimmer_tc_flash_prefill<false, 0, false, true, false>, grid, block, 0, stream,
        q, gate, gate_stride, attn_out, kv_base, cur_kv_stage,
        d_pos0, pos0_host, M, attn_scale, pre_f16_out);
  }
}

// Drop-in replacement launcher for GlimmerHybridKVCache prefill (M > 16)
static inline void launch_glimmer_tc_flash_prefill(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    int32_t gate_stride,
    __nv_bfloat16* attn_out,
    glimmer_attn::GlimmerHybridKVCache& kv,
    int32_t layer_id,
    int32_t slot_id,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t M,
    const glimmer_attn::BF16TokenKV* cur_kv_stage_opt = nullptr,
    bool commit_swa_after = true,
    float attn_scale = kAttnScale,
    cudaStream_t stream = nullptr,
    __half* pre_f16_out = nullptr,
    bool keep_kv_in_l2 = false,
    bool enable_multiq32 = false) {
  if (M <= 0) return;
  const bool is_glob  = glimmer_attn::is_global_layer(layer_id);
  const bool is_nvfp4 = is_glob && (kv.cfg.global_mode == glimmer_attn::GlobalKVMode::NVFP4_UNIT);
  const void* kv_ptr  = !is_glob
                            ? static_cast<const void*>(kv.swa_layer_ptr(slot_id, layer_id))
                            : (is_nvfp4
                                   ? static_cast<const void*>(kv.global_nvfp4_ptr(slot_id, layer_id))
                                   : static_cast<const void*>(kv.global_bf16_ptr(slot_id, layer_id)));

  launch_glimmer_tc_flash_prefill_raw(
      q, gate, gate_stride, attn_out, kv_ptr, cur_kv_stage_opt,
      d_pos0, pos0_host, M, !is_glob, is_nvfp4, attn_scale, stream, pre_f16_out,
      keep_kv_in_l2, enable_multiq32);

  if (!is_glob && commit_swa_after && cur_kv_stage_opt != nullptr) {
    glimmer_attn::launch_commit_swa_staged_kv(
        cur_kv_stage_opt, kv, layer_id, slot_id, d_pos0, pos0_host, nullptr, M, stream);
  }
}

// Opt-in (:8086 ONLY) Hyper-Prefill Path 2 certified 64-token block-sparse Global NoPE prefill
static inline void launch_glimmer_tc_flash_prefill_hyper_qsa4m(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    int32_t gate_stride,
    __nv_bfloat16* attn_out,
    glimmer_attn::GlimmerHybridKVCache& kv,
    int32_t layer_id,
    int32_t slot_id,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t M,
    const int32_t* d_sel_blk64,
    const int32_t* d_cnt_blk64,
    int32_t sel_cap,
    float attn_scale = kAttnScale,
    cudaStream_t stream = nullptr,
    __half* pre_f16_out = nullptr,
    bool keep_kv_in_l2 = false) {
  if (M <= 0) return;
  const void* kv_ptr = static_cast<const void*>(kv.global_nvfp4_ptr(slot_id, layer_id));
  glimmer_hyperprefill::launch_glimmer_tc_flash_prefill_global_qsa4m_certified(
      q, gate, gate_stride, attn_out, kv_ptr,
      static_cast<const glimmer_attn::BF16TokenKV*>(nullptr),
      d_pos0, pos0_host, M, attn_scale, d_sel_blk64, d_cnt_blk64, sel_cap,
      stream, pre_f16_out, keep_kv_in_l2);
}

#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
static inline void launch_glimmer_tc_flash_prefill_nvfp4_sparse(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    int32_t gate_stride,
    __nv_bfloat16* attn_out,
    glimmer_attn::GlimmerHybridKVCache& kv,
    int32_t layer_id,
    int32_t slot_id,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t M,
    const uint32_t* d_sel_32,
    const int32_t* d_cnt_32,
    int32_t cap32,
    float attn_scale = kAttnScale,
    cudaStream_t stream = nullptr,
    __half* pre_f16_out = nullptr,
    bool keep_kv_in_l2 = false,
    const float* d_prov_layer_bias = nullptr,
    const uint8_t* d_kv_prov = nullptr,
    int32_t prov_n_tags = 0,
    int32_t prov_max_ctx = 0) {
  if (M <= 0) return;
  const void* kv_ptr = static_cast<const void*>(kv.global_nvfp4_ptr(slot_id, layer_id));
  const dim3 grid((M + 7) / 8, kHkv, 1);
  const dim3 block(256);
  const bool prov_on = (d_prov_layer_bias != nullptr) && (d_kv_prov != nullptr) &&
                       (prov_n_tags == 5 || prov_n_tags == 6);
  if (!keep_kv_in_l2) {
    if (prov_on) {
      glimmer_attn::launch_kernel_pdl(
          k_glimmer_tc_flash_prefill_nvfp4_br8_sparse<true, true>, grid, block, 0, stream,
          q, gate, gate_stride, attn_out, kv_ptr, static_cast<const glimmer_attn::BF16TokenKV*>(nullptr),
          d_pos0, pos0_host, M, attn_scale, pre_f16_out, d_sel_32, d_cnt_32, cap32,
          d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
    } else {
      glimmer_attn::launch_kernel_pdl(
          k_glimmer_tc_flash_prefill_nvfp4_br8_sparse<true, false>, grid, block, 0, stream,
          q, gate, gate_stride, attn_out, kv_ptr, static_cast<const glimmer_attn::BF16TokenKV*>(nullptr),
          d_pos0, pos0_host, M, attn_scale, pre_f16_out, d_sel_32, d_cnt_32, cap32,
          static_cast<const float*>(nullptr), static_cast<const uint8_t*>(nullptr), 0, 0);
    }
  } else {
    if (prov_on) {
      glimmer_attn::launch_kernel_pdl(
          k_glimmer_tc_flash_prefill_nvfp4_br8_sparse<false, true>, grid, block, 0, stream,
          q, gate, gate_stride, attn_out, kv_ptr, static_cast<const glimmer_attn::BF16TokenKV*>(nullptr),
          d_pos0, pos0_host, M, attn_scale, pre_f16_out, d_sel_32, d_cnt_32, cap32,
          d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
    } else {
      glimmer_attn::launch_kernel_pdl(
          k_glimmer_tc_flash_prefill_nvfp4_br8_sparse<false, false>, grid, block, 0, stream,
          q, gate, gate_stride, attn_out, kv_ptr, static_cast<const glimmer_attn::BF16TokenKV*>(nullptr),
          d_pos0, pos0_host, M, attn_scale, pre_f16_out, d_sel_32, d_cnt_32, cap32,
          static_cast<const float*>(nullptr), static_cast<const uint8_t*>(nullptr), 0, 0);
    }
  }
}
#endif  // STRATA_ENABLE_SUPERLUMINAL_ENABLED

}  // namespace glimmer_tc_prefill
