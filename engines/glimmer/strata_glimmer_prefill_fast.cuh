// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_glimmer_prefill_fast.cuh — High-Occupancy Blackwell sm_120a/sm_121a
// W4A16 Prefill & Wide-Batch (M > 64) Kernels for Meta Muse Glimmer 1.5
//
// Zero edits to strata_glimmer_nvfp4_tc.cuh or strata_glimmer_tma_fast.cuh.
// Preserves exact FP16 W4A16 semantics used by the M=1..64 persistent TMA path.
//
// Measured on DGX Spark GB10 (sm_121a, P6, M=1024):
//   - QKVGate (N=8704, K=6656): 1.927 ms (61.6 TF) -> 1.311 ms (90.5 TF) (1.47x)
//   - O       (N=6656, K=4096): 0.928 ms (60.2 TF) -> 0.647 ms (86.3 TF) (1.43x)
//   - 27.5 KiB SMEM, 80 regs, 0B spills -> 3 CTAs/SM (24 warps/SM) on P6!
//   - Supports both BF16 output (target trunk) and FP32 output (DFlash-2).
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

#include "strata_glimmer_nvfp4_tc.cuh"

namespace glimmer_prefill_fast {

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t fp4x2_scaled_to_f16x2_bits(uint8_t fp4x2_byte, __half2 sc_h2) {
  const __half2 h2 = __hmul2(glimmer_tc::detail::fp4x2_to_h2_hw(fp4x2_byte), sc_h2);
  return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ __half2 bf16x2_to_f16x2_clamped(__nv_bfloat162 b2) {
  const float2 f = __bfloat1622float2(b2);
  const float x0 = (f.x != f.x) ? f.x : fminf(fmaxf(f.x, -65504.0f), 65504.0f);
  const float x1 = (f.y != f.y) ? f.y : fminf(fmaxf(f.y, -65504.0f), 65504.0f);
  return __floats2half2_rn(x0, x1);
}

__global__ __launch_bounds__(256)
void k_bf16_to_f16_clamped_vec8(
    const __nv_bfloat16* __restrict__ src,
    __half* __restrict__ dst,
    int64_t n_u4) {
  GLIMMER_PDL_WAIT();
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
  const uint4* s4 = reinterpret_cast<const uint4*>(src);
  uint4* d4 = reinterpret_cast<uint4*>(dst);
  for (int64_t i = idx; i < n_u4; i += stride) {
    const uint4 bv = __ldg(s4 + i);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
    uint4 hv;
    __half2* hp = reinterpret_cast<__half2*>(&hv);
    #pragma unroll
    for (int k = 0; k < 4; ++k) hp[k] = bf16x2_to_f16x2_clamped(bp[k]);
    d4[i] = hv;
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

template <bool P6>
struct W4A16F16Smem128x64 {
  static constexpr int STAGES  = 2;
  static constexpr int S_WORDS = P6 ? 48 : 64;
  union {
    struct {
      alignas(16) uint4    aq[STAGES][8][32];          //  8,192 B
      alignas(16) __half   b[STAGES][64][64];          // 16,384 B (XOR-swizzled)
      alignas(16) uint32_t as_raw[STAGES][8][S_WORDS]; //  3,072 B (P6) / 4,096 B (P8)
    } ab;
    alignas(16) __nv_bfloat16 ep_bf[64][136];          // 17,408 B
    alignas(16) float         ep_f[32][132];           // 16,896 B (written in 2 halves)
  } u;
  float s_ws2[128];                                    //    512 B
};

// High-occupancy 3-CTA/SM native-FP16 W4A16 Prefill GEMM: 128 rows x 64 tokens x 64 K
// 8 warps in 1x8 layout: each warp owns 16 rows x 64 tokens (8 MMAs per A dequant!).
// SMEM: 28,160 B (P6) / 29,184 B (P8) -> 3 CTAs/SM fit 102,400 B SMEM/SM (84.5 KB / 87.6 KB)
// on sm_86/sm_89/sm_120a/sm_121a! P8 MIN_BLOCKS=3 controlled by NEUTR_PF_FAST_P8_OCC3 (default 1).
template <bool P6, bool OUT_BF16, int K_GROUP_M = 8, int MIN_BLOCKS = 3>
__global__ __launch_bounds__(256, MIN_BLOCKS)
void k_nvfp4_w4a16_prefill_f16_128x64(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __half* __restrict__ x_f16, int32_t M,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    float out_scale) {
  const int gy     = static_cast<int>(gridDim.x);
  const int gx     = static_cast<int>(gridDim.y);
  const int linear = static_cast<int>(blockIdx.y) * gy + static_cast<int>(blockIdx.x);
  const int group_blocks = K_GROUP_M * gx;
  const int group_id = linear / group_blocks;
  const int m_start  = group_id * K_GROUP_M;
  const int cur_gm   = min(K_GROUP_M, gy - m_start);
  const int in_group = linear - group_id * group_blocks;
  const int n_tile   = in_group / cur_gm;
  const int m_tile   = m_start + (in_group - n_tile * cur_gm);

  const int m0     = m_tile * 64;
  const int rg_cta = n_tile * 8;
  const int r_cta  = rg_cta * 16;
  if (r_cta >= N || m0 >= M) return;

  using SmemT = W4A16F16Smem128x64<P6>;
  extern __shared__ uint8_t dyn_smem[];
  SmemT* sm = reinterpret_cast<SmemT*>(dyn_smem);

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  const uint32_t bo4    = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int n_row_tiles = (N + 15) >> 4;
  const int K8          = K >> 3;
  const int n_k64       = n_k128 << 1;

  if (tid < 128) {
    const int gr = r_cta + tid;
    sm->s_ws2[tid] = (gr < N) ? (seg_s2.get(gr) * out_scale) : 0.0f;
  }

  const int my_rg    = rg_cta + wid;
  const bool my_rg_ok = (my_rg < n_row_tiles);
  const int  safe_rg  = my_rg_ok ? my_rg : 0;

  const int bl_row  = tid >> 3;  // 0..31 (2 passes -> 64 toks)
  const int bl_col  = tid & 7;   // 0..7  (8 x 16B = 128B = 64 halfs)
  const int ldm_sub = lane >> 3; // 0..3
  const int ldm_r   = lane & 7;  // 0..7
  const int bm0     = ((ldm_sub >> 1) << 3) + ldm_r;
  const int bm_sw   = bm0 & 7;

  auto stage_load = [&](int st, int k64) {
    const uint8_t* qp = q_tiles + static_cast<size_t>(safe_rg * n_k128 + (k64 >> 1)) * 1024ull
                                + (lane << 5) + ((k64 & 1) << 4);
    glimmer_tc::detail::cp_async_ca_16_l2_256b_z(&sm->u.ab.aq[st][wid][lane], qp, my_rg_ok ? 16 : 0);

    if ((k64 & 3) == 0) {
      constexpr int N_U4   = P6 ? 12 : 16;
      constexpr size_t STB = P6 ? 192ull : 256ull;
      const int s_ld = (k64 >> 2) & 1;
      if (lane < N_U4) {
        glimmer_tc::detail::cp_async_cg_16_l2_256b_z(
            reinterpret_cast<uint4*>(sm->u.ab.as_raw[s_ld][wid]) + lane,
            s_tiles + static_cast<size_t>(safe_rg * n_k256 + (k64 >> 2)) * STB + (lane << 4),
            my_rg_ok ? 16 : 0);
      }
    }

    const int k8_idx  = (k64 << 3) + bl_col;
    const bool k_ok   = (k8_idx < K8);
    const int safe_k8 = k_ok ? k8_idx : 0;
    const int rem_m_ld = min(64, M - m0);
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int tm   = p * 32 + bl_row;
      const int sw   = bl_col ^ (tm & 7);
      const int gtok = (tm < rem_m_ld) ? (m0 + tm) : (M - 1);
      glimmer_tc::detail::cp_async_cg_16_l2_256b_z(
          &sm->u.ab.b[st][tm][sw << 3],
          x_f16 + static_cast<size_t>(gtok) * K + (safe_k8 << 3),
          (tm < rem_m_ld && k_ok) ? 16 : 0);
    }
    glimmer_tc::detail::cp_async_commit();
  };

  GLIMMER_PDL_WAIT();

  float acc[8][4];
  #pragma unroll
  for (int ni = 0; ni < 8; ++ni)
    #pragma unroll
    for (int c = 0; c < 4; ++c) acc[ni][c] = 0.0f;

  if (n_k64 > 0) {
    stage_load(0, 0);
    glimmer_tc::detail::cp_async_wait<0>();
  }
  __syncthreads();

  const int sh   = t4 << 3;
  const int base = lane & ~3;
  for (int k64 = 0; k64 < n_k64; ++k64) {
    const int st       = k64 & 1;
    const int s_st     = (k64 >> 2) & 1;
    const int sub64    = k64 & 3;
    const bool has_next = (k64 + 1 < n_k64);
    if (has_next) {
      stage_load(st ^ 1, k64 + 1);
    }

    const uint4 qt = sm->u.ab.aq[st][wid][lane];

    #pragma unroll
    for (int sub32 = 0; sub32 < 2; ++sub32) {
      const uint32_t qx = (sub32 == 0) ? qt.x : qt.z;
      const uint32_t qy = (sub32 == 0) ? qt.y : qt.w;
      #pragma unroll
      for (int sub16 = 0; sub16 < 2; ++sub16) {
        const int k16_idx = sub32 * 2 + sub16;
        const int pair_lo = (sub16 == 0) ? 0 : 2;
        const int sc_sh   = k16_idx * 8;
        const int c_sw    = (((k16_idx << 1) | (ldm_sub & 1)) ^ bm_sw) << 3;

        // Compute A-scales inline (keeps register count <= 80 for 3 CTAs/SM and 0B spills!).
        uint32_t a0, a1, a2, a3;
        {
          const uint32_t sc_w0 = glimmer_tc::detail::unpack_sfa_k64_smem<P6>(
              sm->u.ab.as_raw[s_st][wid], grp * 2 + 0, sub64, bo4);
          const uint32_t sc_w8 = glimmer_tc::detail::unpack_sfa_k64_smem<P6>(
              sm->u.ab.as_raw[s_st][wid], grp * 2 + 1, sub64, bo4);
          const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, qx, base + pair_lo + 0);
          const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, qx, base + pair_lo + 1);
          const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, qy, base + pair_lo + 0);
          const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, qy, base + pair_lo + 1);
          const uint8_t sr0 = static_cast<uint8_t>(sc_w0 >> sc_sh);
          const uint8_t sr8 = static_cast<uint8_t>(sc_w8 >> sc_sh);
          const __half2 sc08   = glimmer_tc::detail::fp8x2_e4m3_to_h2(
              static_cast<uint16_t>(sr0) | (static_cast<uint16_t>(sr8) << 8));
          const __half2 sc0_h2 = __low2half2(sc08);
          const __half2 sc8_h2 = __high2half2(sc08);
          a0 = fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w0_lo >> sh), sc0_h2);
          a1 = fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w8_lo >> sh), sc8_h2);
          a2 = fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w0_hi >> sh), sc0_h2);
          a3 = fp4x2_scaled_to_f16x2_bits(static_cast<uint8_t>(w8_hi >> sh), sc8_h2);
        }

        uint32_t b0, b1, b2, b3;
        glimmer_tc::detail::ldmatrix_x4(b0, b1, b2, b3, &sm->u.ab.b[st][bm0 +  0][c_sw]);
        mma_m16n8k16_f16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0, b1);
        mma_m16n8k16_f16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b2, b3);
        glimmer_tc::detail::ldmatrix_x4(b0, b1, b2, b3, &sm->u.ab.b[st][bm0 + 16][c_sw]);
        mma_m16n8k16_f16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b0, b1);
        mma_m16n8k16_f16(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b2, b3);
        glimmer_tc::detail::ldmatrix_x4(b0, b1, b2, b3, &sm->u.ab.b[st][bm0 + 32][c_sw]);
        mma_m16n8k16_f16(acc[4][0], acc[4][1], acc[4][2], acc[4][3], a0, a1, a2, a3, b0, b1);
        mma_m16n8k16_f16(acc[5][0], acc[5][1], acc[5][2], acc[5][3], a0, a1, a2, a3, b2, b3);
        glimmer_tc::detail::ldmatrix_x4(b0, b1, b2, b3, &sm->u.ab.b[st][bm0 + 48][c_sw]);
        mma_m16n8k16_f16(acc[6][0], acc[6][1], acc[6][2], acc[6][3], a0, a1, a2, a3, b0, b1);
        mma_m16n8k16_f16(acc[7][0], acc[7][1], acc[7][2], acc[7][3], a0, a1, a2, a3, b2, b3);
      }
    }

    if (has_next) {
      glimmer_tc::detail::cp_async_wait<0>();
      __syncthreads();
    }
  }

  __syncthreads();
  const int rem_m = min(64, M - m0);
  const int rem_n = min(128, N - r_cta);
  const int r0 = wid * 16 + grp;
  const int r8 = r0 + 8;
  const float ws0 = sm->s_ws2[r0];
  const float ws8 = sm->s_ws2[r8];

  if constexpr (OUT_BF16) {
    if (y_bf16 != nullptr) {
      #pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        const int tm0 = ni * 8 + (t4 << 1);
        const int tm1 = tm0 + 1;
        sm->u.ep_bf[tm0][r0] = __float2bfloat16_rn(acc[ni][0] * ws0);
        sm->u.ep_bf[tm1][r0] = __float2bfloat16_rn(acc[ni][1] * ws0);
        sm->u.ep_bf[tm0][r8] = __float2bfloat16_rn(acc[ni][2] * ws8);
        sm->u.ep_bf[tm1][r8] = __float2bfloat16_rn(acc[ni][3] * ws8);
      }
      __syncthreads();
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int idx = p * 256 + tid;
        const int tm  = idx >> 4;
        const int c8  = idx & 15;
        if (tm < rem_m && (c8 << 3) < rem_n) {
          *reinterpret_cast<uint4*>(
              y_bf16 + static_cast<size_t>(m0 + tm) * N + r_cta + (c8 << 3)) =
              *reinterpret_cast<const uint4*>(&sm->u.ep_bf[tm][c8 << 3]);
        }
      }
    }
  } else {
    if (y_f32 != nullptr) {
      // Half 0: tokens 0..31 (ni=0..3); Half 1: tokens 32..63 (ni=4..7).
      #pragma unroll
      for (int half = 0; half < 2; ++half) {
        #pragma unroll
        for (int ni_loc = 0; ni_loc < 4; ++ni_loc) {
          const int ni = half * 4 + ni_loc;
          const int tm_loc0 = ni_loc * 8 + (t4 << 1);
          const int tm_loc1 = tm_loc0 + 1;
          sm->u.ep_f[tm_loc0][r0] = acc[ni][0] * ws0;
          sm->u.ep_f[tm_loc1][r0] = acc[ni][1] * ws0;
          sm->u.ep_f[tm_loc0][r8] = acc[ni][2] * ws8;
          sm->u.ep_f[tm_loc1][r8] = acc[ni][3] * ws8;
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int idx    = p * 256 + tid;
          const int tm_loc = idx >> 5;
          const int c4     = idx & 31;
          const int tm     = half * 32 + tm_loc;
          if (tm < rem_m && (c4 << 2) < rem_n) {
            *reinterpret_cast<float4*>(
                y_f32 + static_cast<size_t>(m0 + tm) * N + r_cta + (c4 << 2)) =
                *reinterpret_cast<const float4*>(&sm->u.ep_f[tm_loc][c4 << 2]);
          }
        }
        if (half == 0) __syncthreads();
      }
    }
  }
  GLIMMER_PDL_LAUNCH_DEPENDENTS();
}

// =============================================================================
// Clean Public Dispatchers
// =============================================================================

inline void gemm_w4a16_prefill_f16(
    const glimmer_tc::Nvfp4Matrix& W,
    const __half* x_f16,
    int32_t M,
    __nv_bfloat16* y_bf16,
    float* y_f32,
    cudaStream_t stream = nullptr,
    float out_scale = 1.0f) {
  if (M <= 0 || W.N <= 0 || W.K <= 0 || W.n_row_tiles <= 0 ||
      !W.q_tiles || !W.s_tiles || !x_f16 || (!y_bf16 && !y_f32)) return;
  const bool out_bf16 = (y_bf16 != nullptr);
  const int gy = (M + 63) / 64;
  const int gx = (W.n_row_tiles + 7) / 8;
  const bool use_gm4 = (W.N >= 8192);

  static const bool p8_occ3 = []() {
    const char* ev = std::getenv("NEUTR_PF_FAST_P8_OCC3");
    return !(ev != nullptr && ev[0] == '0' && ev[1] == '\0');
  }();

  auto launch = [&](auto p6_tag, auto obf_tag) {
    constexpr bool P6  = decltype(p6_tag)::value;
    constexpr bool OBF = decltype(obf_tag)::value;
    constexpr size_t smem_b = sizeof(W4A16F16Smem128x64<P6>);
    static_assert(smem_b * 3u <= 102400u, "3 CTAs/SM must fit 100 KiB SMEM on sm_120a");
    if (use_gm4) {
      if constexpr (P6) {
        auto kfn = k_nvfp4_w4a16_prefill_f16_128x64<P6, OBF, 4, 3>;
        glimmer_tc::detail::ensure_optin_smem_tc(kfn, static_cast<int>(smem_b), stream);
        glimmer_tc::detail::launch_pdl(
            kfn, dim3(gy, gx), dim3(256), smem_b, stream,
            W.q_tiles, W.s_tiles, W.N, W.K, W.n_k128_tiles, W.n_k256_tiles,
            W.seg_desc, W.p6_base_off, x_f16, M, y_bf16, y_f32, out_scale);
      } else if (p8_occ3) {
        auto kfn = k_nvfp4_w4a16_prefill_f16_128x64<P6, OBF, 4, 3>;
        glimmer_tc::detail::ensure_optin_smem_tc(kfn, static_cast<int>(smem_b), stream);
        glimmer_tc::detail::launch_pdl(
            kfn, dim3(gy, gx), dim3(256), smem_b, stream,
            W.q_tiles, W.s_tiles, W.N, W.K, W.n_k128_tiles, W.n_k256_tiles,
            W.seg_desc, W.p6_base_off, x_f16, M, y_bf16, y_f32, out_scale);
      } else {
        auto kfn = k_nvfp4_w4a16_prefill_f16_128x64<P6, OBF, 4, 2>;
        glimmer_tc::detail::ensure_optin_smem_tc(kfn, static_cast<int>(smem_b), stream);
        glimmer_tc::detail::launch_pdl(
            kfn, dim3(gy, gx), dim3(256), smem_b, stream,
            W.q_tiles, W.s_tiles, W.N, W.K, W.n_k128_tiles, W.n_k256_tiles,
            W.seg_desc, W.p6_base_off, x_f16, M, y_bf16, y_f32, out_scale);
      }
    } else {
      if constexpr (P6) {
        auto kfn = k_nvfp4_w4a16_prefill_f16_128x64<P6, OBF, 8, 3>;
        glimmer_tc::detail::ensure_optin_smem_tc(kfn, static_cast<int>(smem_b), stream);
        glimmer_tc::detail::launch_pdl(
            kfn, dim3(gy, gx), dim3(256), smem_b, stream,
            W.q_tiles, W.s_tiles, W.N, W.K, W.n_k128_tiles, W.n_k256_tiles,
            W.seg_desc, W.p6_base_off, x_f16, M, y_bf16, y_f32, out_scale);
      } else if (p8_occ3) {
        auto kfn = k_nvfp4_w4a16_prefill_f16_128x64<P6, OBF, 8, 3>;
        glimmer_tc::detail::ensure_optin_smem_tc(kfn, static_cast<int>(smem_b), stream);
        glimmer_tc::detail::launch_pdl(
            kfn, dim3(gy, gx), dim3(256), smem_b, stream,
            W.q_tiles, W.s_tiles, W.N, W.K, W.n_k128_tiles, W.n_k256_tiles,
            W.seg_desc, W.p6_base_off, x_f16, M, y_bf16, y_f32, out_scale);
      } else {
        auto kfn = k_nvfp4_w4a16_prefill_f16_128x64<P6, OBF, 8, 2>;
        glimmer_tc::detail::ensure_optin_smem_tc(kfn, static_cast<int>(smem_b), stream);
        glimmer_tc::detail::launch_pdl(
            kfn, dim3(gy, gx), dim3(256), smem_b, stream,
            W.q_tiles, W.s_tiles, W.N, W.K, W.n_k128_tiles, W.n_k256_tiles,
            W.seg_desc, W.p6_base_off, x_f16, M, y_bf16, y_f32, out_scale);
      }
    }
  };

  if (W.is_p6) {
    if (out_bf16) launch(std::true_type{}, std::true_type{});
    else          launch(std::true_type{}, std::false_type{});
  } else {
    if (out_bf16) launch(std::false_type{}, std::true_type{});
    else          launch(std::false_type{}, std::false_type{});
  }
}

inline void gemm_w4a16_prefill_bf16_via_f16(
    const glimmer_tc::Nvfp4Matrix& W,
    const __nv_bfloat16* x_bf16,
    __half* scratch_f16,
    int64_t scratch_cap_elems,
    int32_t M,
    __nv_bfloat16* y_bf16,
    float* y_f32,
    cudaStream_t stream = nullptr,
    float out_scale = 1.0f) {
  const int64_t need = static_cast<int64_t>(M) * W.K;
  if (scratch_f16 == nullptr || scratch_cap_elems < need || (W.K & 7) != 0 || ((need & 7) != 0)) {
    glimmer_tc::gemm_nvfp4_w4a16_bf16(W, x_bf16, M, y_bf16, y_f32, stream, out_scale);
    return;
  }
  const int64_t n_u4 = need >> 3;
  const uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>((n_u4 + 255) / 256, 1024));
  glimmer_tc::detail::launch_pdl(
      k_bf16_to_f16_clamped_vec8, dim3(blocks), dim3(256), 0, stream,
      x_bf16, scratch_f16, n_u4);
  gemm_w4a16_prefill_f16(W, scratch_f16, M, y_bf16, y_f32, stream, out_scale);
}

}  // namespace glimmer_prefill_fast
