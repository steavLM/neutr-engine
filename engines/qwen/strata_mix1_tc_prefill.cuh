// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// [Galaxy Tier 4 / G4.1a] MIX1 Blackwell Tensor-Core Grouped Prefill Kernels
// (`k_mix1_moe_gu_tc_prefill`, `k_mix1_moe_down_tc_prefill`)
//
// Solves Wave 9's scalar BM=4 MIX1 prefill bottleneck (1.5s-19s TTFT at M>=256):
//   1. Pre-rotates input activations ONCE per token via exact orthogonal FWHT128
//      (`k_mix1_fwht128_f32_to_f16`: O(M * H * log 128), < 0.1 ms at M=2048!)
//      into FP16 `x_rot_h` (and `act_rot_h` for Down). Because (R w)^T (R x) == w^T x,
//      ZERO FWHT runs inside the MMA inner loop! (Falls back cleanly to in-CTA FWHT128
//      if `x_rot_h` / `act_rot_h` is nullptr.)
//   2. Streams compact 2.125 bpw (E8P) and 3.125 bpw (E8P+1b) K=128 weight tiles via
//      2-stage `cp.async.cg.shared.global.L2::256B` into bank-conflict-free 48B-strided
//      SMEM (`Q` 32B + optional `R` 16B) while overlapping Gate MMA <-> Up load and
//      Up MMA <-> next Gate load.
//   3. Decodes ONLY each lane's exact unscaled FP16x2 pair (`[-8, +8]`, 0 rounding error!)
//      directly into `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` A-fragments,
//      loads B-fragments with `ldmatrix.sync.aligned.m8n8.x4` (0 bank conflicts!),
//      and applies exact FP32 block-128 scale ONCE per K=128 tile (`fmaf(blk, sc, acc)`):
//        - ZERO `__hmul2` scale ops inside the inner k16 loop!
//        - Exact FP32 scale parity (`cos >= 0.999999`, `rel_rms < 1e-4` vs scalar MIX1)!
//   4. Dual optimal CTA tiling (both <= 33 KiB SMEM, 0 stack spills -> 3 CTAs/SM on GB10!):
//        - `WIDE_M = false`: BN=128 x BM=32 (8x1 warps) — peak efficiency for M <= 1024 (cnt <= 32).
//        - `WIDE_M = true` : BN=64  x BM=64 (4x2 warps) — reads weights ONCE at M=2048 (cnt ~ 64)!
//
// Compatible 1:1 with `strata_mix1_e8p_kernels.cuh` (`Mix1LayerDesc`, `d_e8p_h2`, `Mix1SignMask4`).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

#include "strata_mix1_e8p_kernels.cuh"

#if defined(STRATA_GPU)

namespace strata {
namespace mix1 {

// =============================================================================
// Dual-Target Tensor-Core / RDNA 3.5 Wave32 WMMA & ldmatrix Helpers
// =============================================================================

__device__ __forceinline__ void mix1_mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(STRATA_HIP_AMD)
  strata_hip_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Fused 16x16x16 MMA for paired N=8 tiles:
//   - CUDA: emits two back-to-back m16n8k16 instructions sharing A registers.
//   - AMD RDNA 3.5 (gfx1151): packs BOTH N=8 B-tiles into ONE single hardware
//     v_wmma_f32_16x16x16_f16_w32 instruction (2x WMMA throughput & half A-shuffles!).
__device__ __forceinline__ void mix1_mma_m16n16k16_f16_f32(
    float& d00, float& d01, float& d02, float& d03,
    float& d10, float& d11, float& d12, float& d13,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b00, uint32_t b10, uint32_t b01, uint32_t b11) {
#if defined(STRATA_HIP_AMD)
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = lane & 15;
  const int g_a = row & 7;
  const bool hi_a = (row >= 8);
  union { uint32_t u[8]; strata_hip_vec::f16x16 v; } ua, ub;
  #pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int src = (g_a << 2) | t;
    const uint32_t s_a0  = __shfl(a0,  src, 32);
    const uint32_t s_a1  = __shfl(a1,  src, 32);
    const uint32_t s_a2  = __shfl(a2,  src, 32);
    const uint32_t s_a3  = __shfl(a3,  src, 32);
    ua.u[t]     = hi_a ? s_a1 : s_a0;
    ua.u[t + 4] = hi_a ? s_a3 : s_a2;
    const uint32_t s_b00 = __shfl(b00, src, 32);
    const uint32_t s_b10 = __shfl(b10, src, 32);
    const uint32_t s_b01 = __shfl(b01, src, 32);
    const uint32_t s_b11 = __shfl(b11, src, 32);
    ub.u[t]     = hi_a ? s_b01 : s_b00;
    ub.u[t + 4] = hi_a ? s_b11 : s_b10;
  }
  strata_hip_vec::f32x8 c = {};
#if defined(__HIP_DEVICE_COMPILE__)
  c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ua.v, ub.v, c);
#else
  (void)ua; (void)ub;
#endif
  const int g = lane >> 2;
  const int t = lane & 3;
  const int half_r = (g & 1) << 4;
  const int k_lo = g >> 1;
  const int src_c0  = half_r | (2 * t);
  const int src_c1  = half_r | (2 * t + 1);
  const int src_c0h = half_r | (8 + 2 * t);
  const int src_c1h = half_r | (8 + 2 * t + 1);
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float ck0 = c[k];
    const float ck4 = c[k + 4];
    const float a_0 = __shfl(ck0, src_c0,  32);
    const float a_1 = __shfl(ck0, src_c1,  32);
    const float a_2 = __shfl(ck4, src_c0,  32);
    const float a_3 = __shfl(ck4, src_c1,  32);
    const float b_0 = __shfl(ck0, src_c0h, 32);
    const float b_1 = __shfl(ck0, src_c1h, 32);
    const float b_2 = __shfl(ck4, src_c0h, 32);
    const float b_3 = __shfl(ck4, src_c1h, 32);
    if (k == k_lo) {
      v0 = a_0; v1 = a_1; v2 = a_2; v3 = a_3;
      w0 = b_0; w1 = b_1; w2 = b_2; w3 = b_3;
    }
  }
  d00 += v0; d01 += v1; d02 += v2; d03 += v3;
  d10 += w0; d11 += w1; d12 += w2; d13 += w3;
#else
  mix1_mma_m16n8k16_f16_f32(d00, d01, d02, d03, a0, a1, a2, a3, b00, b10);
  mix1_mma_m16n8k16_f16_f32(d10, d11, d12, d13, a0, a1, a2, a3, b01, b11);
#endif
}

__device__ __forceinline__ void mix1_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(STRATA_HIP_AMD)
  strata_hip_ldmatrix_x4(r0, r1, r2, r3, smem_ptr);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
#else
  (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void mix1_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(STRATA_HIP_AMD)
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const uintptr_t p = reinterpret_cast<uintptr_t>(smem_ptr);
  const uint32_t plo = static_cast<uint32_t>(p);
  const uint32_t phi = static_cast<uint32_t>(p >> 32);
  auto load_mat = [&](int base_lane) -> uint32_t {
    const int src = base_lane + g;
    const uintptr_t sp = (static_cast<uintptr_t>(__shfl(phi, src, 32)) << 32) |
                          static_cast<uintptr_t>(__shfl(plo, src, 32));
    return reinterpret_cast<const uint32_t*>(sp)[t];
  };
  r0 = load_mat(0);
  r1 = load_mat(8);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
      : "=r"(r0), "=r"(r1)
      : "r"(addr));
#else
  (void)r0; (void)r1; (void)smem_ptr;
#endif
}

// Decode ONLY pair `t4` (elements 2*t4, 2*t4+1) of an 8-weight E8P / E8P+1b codeword
// directly into packed uint32_t (__half2) for `mma.m16n8k16`.
// Unscaled values are exact in FP16 ([-8.0, +8.0]), zero rounding error!
template <bool IS_1B>
__device__ __forceinline__ uint32_t mix1_decode_e8p_pair_u32(
    uint32_t code,
    uint32_t rbyte,
    int t4,
    const uint32_t* __restrict__ s_e8p_u32) {
  const uint32_t vh = s_e8p_u32[((code & 0xFFu) << 2) | static_cast<uint32_t>(t4)];
  const uint32_t s7 = (code >> 8) & 0x7Fu;
  const uint32_t s8 = s7 | ((static_cast<uint32_t>(__popc(s7)) & 1u) << 7);
  const uint32_t is_neg = (code >> 15) & 1u;
  const uint32_t se = s8 ^ (is_neg ? 0xFFu : 0u);
  const uint32_t p2 = (se >> (t4 << 1)) & 3u;
  const uint32_t m  = ((p2 & 1u) << 15) | ((p2 & 2u) << 30);

  if constexpr (!IS_1B) {
    const uint32_t neg_mask = is_neg ? 0x80008000u : 0u;
    const __half2 h_half = mix1_u32_to_h2(0x38003800u ^ neg_mask); // +/-0.5h
    return mix1_h2_to_u32(__hsub2(mix1_u32_to_h2(vh ^ m), h_half));
  } else {
    const uint32_t rb2 = (rbyte >> (t4 << 1)) & 3u;
    const uint32_t one_lo = is_neg ? 0x0000BC00u : 0x00003C00u;
    const uint32_t one_hi = is_neg ? 0xBC000000u : 0x3C000000u;
    const uint32_t sub = ((rb2 & 1u) ? one_lo : 0u) | ((rb2 & 2u) ? one_hi : 0u);
    return mix1_h2_to_u32(__hsub2(mix1_u32_to_h2(vh ^ m), mix1_u32_to_h2(sub)));
  }
}

// =============================================================================
// Kernel 1 (G4.1a): MIX1 Tensor-Core Grouped Prefill Gate||Up + Fused SwiGLU
//   - WIDE_M = false: BN=128 x BM=32 (8x1 warps), 33.0 KiB SMEM, 0 spills -> 3 CTAs/SM!
//   - WIDE_M = true : BN=64  x BM=64 (4x2 warps), 32.1 KiB SMEM, 0 spills -> 3 CTAs/SM!
//   - Exact post-K128 FP32 scaling: zero inner-loop __hmul2, rel_rms < 1e-4!
// =============================================================================
template <bool GATE_1B, bool UP_1B, bool WIDE_M = false, Mix1ActKind ACT_KIND = MIX1_ACT_SWIGLU>
__global__ MIX1_LAUNCH_BOUNDS(256, 2)
void k_mix1_moe_gu_tc_prefill(
    const uint8_t* __restrict__ gate_base, uint64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   uint64_t up_exp_bytes,
    const uint4*   __restrict__ d_e8p_h2,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t K_exp, int32_t inter, int32_t hidden,
    const float*  __restrict__ x_f32,     // fallback input [M, hidden] if x_rot_h == nullptr
    const __half* __restrict__ x_rot_h,   // pre-rotated FWHT128 FP16 [M, hidden] (ZERO inner FWHT!)
    float* __restrict__ act_f32,
    Mix1SignMask4 smask,
    int32_t min_cnt = 1,
    float* __restrict__ d_unsafe_excess = nullptr) {
  constexpr int BN = WIDE_M ? 64 : 128;
#ifdef STRATA_HIP_AMD
  constexpr int MAX_W_TOK = 16;
#else
  constexpr int MAX_W_TOK = 32;
#endif
  constexpr int BM = WIDE_M ? (2 * MAX_W_TOK) : MAX_W_TOK;

  const int g = static_cast<int>(blockIdx.y);
  if (g >= *d_n_unique) return;
  const int r_cta = static_cast<int>(blockIdx.x) * BN;
  if (r_cta >= inter) return;
  const int cnt = grp_cnt[g];
  if (cnt < min_cnt) return;

  alignas(16) __shared__ uint4    s_e8p_h2[256];      //  4,096 B
  alignas(16) __shared__ uint32_t s_qr[2][BN][12];    // 12,288 B (BN=128) or 6,144 B (BN=64)
  alignas(16) __shared__ __half   s_sc_g[BN][16];     //  4,096 B or 2,048 B
  alignas(16) __shared__ __half   s_sc_u[BN][16];     //  4,096 B or 2,048 B
  alignas(16) __shared__ __half   s_b[BM][136];       //  8,704 B (BM=32) or 17,408 B (BM=64)
  __shared__ int32_t s_e[BM];
  __shared__ int32_t s_tm[BM];

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;  // 0..7
  const int t4   = lane & 3;   // 0..3
  const int wn   = WIDE_M ? (wid & 3) : wid;
  const int wm   = WIDE_M ? (wid >> 2) : 0;
  const int tok_off = wm * MAX_W_TOK;
  const int ra0  = wn * 16 + grp;
  const int ra8  = ra0 + 8;
  const int r0   = r_cta + ra0;
  const int r8   = r0 + 8;

  s_e8p_h2[tid] = __ldg(d_e8p_h2 + tid);
  const uint32_t* s_e8p_u32 = reinterpret_cast<const uint32_t*>(s_e8p_h2);

  const int off_g = grp_off[g];
  const int eid   = grp_eid[g];
  const uint8_t* g_exp = gate_base + static_cast<uint64_t>(eid) * gate_exp_bytes;
  const uint8_t* u_exp = up_base   + static_cast<uint64_t>(eid) * up_exp_bytes;

  const int n_b128 = hidden >> 7;
  const int q_rb   = hidden >> 2;
  const int r_rb   = hidden >> 3;
  const int s_rb   = hidden >> 6;
  const uint64_t q_plane_b = static_cast<uint64_t>(inter) * static_cast<uint64_t>(q_rb);
  const uint64_t r_plane_g = GATE_1B ? (static_cast<uint64_t>(inter) * static_cast<uint64_t>(r_rb)) : 0ULL;
  const uint64_t r_plane_u = UP_1B   ? (static_cast<uint64_t>(inter) * static_cast<uint64_t>(r_rb)) : 0ULL;

  // Cooperative cp.async thread mapping for BN rows:
  //   BN=128: tid 0..255 load Q (128x2 uint4), tid 0..127 load R (128x1 uint4)
  //   BN=64 : tid 0..127 load Q (64x2 uint4),  tid 128..191 load R (64x1 uint4) in PARALLEL!
  const int q_row  = tid >> 1;
  const int q_col  = tid & 1;
  const int r_row  = WIDE_M ? (tid - 128) : tid;
  const int b_ti   = tid >> 4; // 0..15
  const int b_tj   = tid & 15; // 0..15

  const int q_rg = min(r_cta + (WIDE_M ? (q_row & 63) : q_row), inter - 1);
  const int r_rg = min(r_cta + (WIDE_M ? (tid & 63) : (tid & 127)), inter - 1);

  const uint8_t* g_q_row = g_exp + static_cast<uint64_t>(q_rg) * q_rb;
  const uint8_t* u_q_row = u_exp + static_cast<uint64_t>(q_rg) * q_rb;
  const uint8_t* g_r_row = GATE_1B ? (g_exp + q_plane_b + static_cast<uint64_t>(r_rg) * r_rb) : nullptr;
  const uint8_t* u_r_row = UP_1B   ? (u_exp + q_plane_b + static_cast<uint64_t>(r_rg) * r_rb) : nullptr;
  const uint8_t* g_s_row = g_exp + q_plane_b + r_plane_g + static_cast<uint64_t>(q_rg) * s_rb;
  const uint8_t* u_s_row = u_exp + q_plane_b + r_plane_u + static_cast<uint64_t>(q_rg) * s_rb;

  auto prefetch_gate = [&](int b) {
    if constexpr (!WIDE_M) {
      mix1_cp_async_cg_16_l2(&s_qr[0][q_row][q_col << 2], g_q_row + (b << 5) + (q_col << 4));
      if constexpr (GATE_1B) {
        if (tid < 128) mix1_cp_async_cg_16_l2(&s_qr[0][tid][8], g_r_row + (b << 4));
      }
    } else {
      if (tid < 128) {
        mix1_cp_async_cg_16_l2(&s_qr[0][q_row][q_col << 2], g_q_row + (b << 5) + (q_col << 4));
      } else if constexpr (GATE_1B) {
        if (tid < 192) mix1_cp_async_cg_16_l2(&s_qr[0][r_row][8], g_r_row + (b << 4));
      }
    }
    mix1_cp_async_commit();
  };

  auto prefetch_up = [&](int b) {
    if constexpr (!WIDE_M) {
      mix1_cp_async_cg_16_l2(&s_qr[1][q_row][q_col << 2], u_q_row + (b << 5) + (q_col << 4));
      if constexpr (UP_1B) {
        if (tid < 128) mix1_cp_async_cg_16_l2(&s_qr[1][tid][8], u_r_row + (b << 4));
      }
    } else {
      if (tid < 128) {
        mix1_cp_async_cg_16_l2(&s_qr[1][q_row][q_col << 2], u_q_row + (b << 5) + (q_col << 4));
      } else if constexpr (UP_1B) {
        if (tid < 192) mix1_cp_async_cg_16_l2(&s_qr[1][r_row][8], u_r_row + (b << 4));
      }
    }
    mix1_cp_async_commit();
  };

  auto load_scales_window = [&](int b_win) {
    const int rem_b = min(16, n_b128 - b_win);
    const bool aligned16 = ((s_rb & 15) == 0);
    if constexpr (!WIDE_M) {
      if (q_col == 0) {
        if (rem_b >= 8 && aligned16) {
          *reinterpret_cast<uint4*>(&s_sc_g[q_row][0]) = __ldg(reinterpret_cast<const uint4*>(g_s_row + (b_win << 1)));
          *reinterpret_cast<uint4*>(&s_sc_u[q_row][0]) = __ldg(reinterpret_cast<const uint4*>(u_s_row + (b_win << 1)));
        } else {
          const int lim = min(8, rem_b);
          for (int j = 0; j < lim; ++j) {
            s_sc_g[q_row][j] = __ldg(reinterpret_cast<const __half*>(g_s_row + ((b_win + j) << 1)));
            s_sc_u[q_row][j] = __ldg(reinterpret_cast<const __half*>(u_s_row + ((b_win + j) << 1)));
          }
        }
      } else if (rem_b > 8) {
        if (rem_b == 16 && aligned16) {
          *reinterpret_cast<uint4*>(&s_sc_g[q_row][8]) = __ldg(reinterpret_cast<const uint4*>(g_s_row + ((b_win + 8) << 1)));
          *reinterpret_cast<uint4*>(&s_sc_u[q_row][8]) = __ldg(reinterpret_cast<const uint4*>(u_s_row + ((b_win + 8) << 1)));
        } else {
          for (int j = 8; j < rem_b; ++j) {
            s_sc_g[q_row][j] = __ldg(reinterpret_cast<const __half*>(g_s_row + ((b_win + j) << 1)));
            s_sc_u[q_row][j] = __ldg(reinterpret_cast<const __half*>(u_s_row + ((b_win + j) << 1)));
          }
        }
      }
    } else {
      // BN=64: tid 0..127 load Gate scales, tid 128..255 load Up scales in parallel!
      const int sr = (tid & 127) >> 1; // 0..63
      const int sc = tid & 1;          // 0..1
      const bool is_u = (tid >= 128);
      const uint8_t* sp = is_u ? u_s_row : g_s_row;
      __half (*dst)[16] = is_u ? s_sc_u : s_sc_g;
      if (sc == 0) {
        if (rem_b >= 8 && aligned16) {
          *reinterpret_cast<uint4*>(&dst[sr][0]) = __ldg(reinterpret_cast<const uint4*>(sp + (b_win << 1)));
        } else {
          const int lim = min(8, rem_b);
          for (int j = 0; j < lim; ++j) dst[sr][j] = __ldg(reinterpret_cast<const __half*>(sp + ((b_win + j) << 1)));
        }
      } else if (rem_b > 8) {
        if (rem_b == 16 && aligned16) {
          *reinterpret_cast<uint4*>(&dst[sr][8]) = __ldg(reinterpret_cast<const uint4*>(sp + ((b_win + 8) << 1)));
        } else {
          for (int j = 8; j < rem_b; ++j) dst[sr][j] = __ldg(reinterpret_cast<const __half*>(sp + ((b_win + j) << 1)));
        }
      }
    }
  };

  if (n_b128 <= 16) load_scales_window(0);

  auto run_tiles = [&](auto nt_tag, int rem) {
    constexpr int NT = decltype(nt_tag)::value; // 1, 2, 3, 4 (per warp -> up to 32 toks/warp = 64 toks/CTA when WIDE_M!)
    const int rem_w = WIDE_M ? max(0, min(MAX_W_TOK, rem - tok_off)) : rem;
    const int load_m = WIDE_M ? ((rem <= MAX_W_TOK) ? (NT * 8) : BM) : (NT * 8);

    float fg[NT * 4];
    float fu[NT * 4];
    #pragma unroll
    for (int i = 0; i < NT * 4; ++i) { fg[i] = 0.0f; fu[i] = 0.0f; }

    if (n_b128 > 0) prefetch_gate(0);

    for (int b = 0; b < n_b128; ++b) {
      if (n_b128 > 16 && (b & 15) == 0) load_scales_window(b);

      if (x_rot_h != nullptr) {
        for (int to = 0; to < load_m; to += 16) {
          const int ti = to + b_ti;
          if (ti < BM) {
            if (ti < rem) {
              const __half* src = x_rot_h + static_cast<size_t>(s_tm[ti]) * hidden + (b << 7) + (b_tj << 3);
              mix1_cp_async_cg_16_l2(&s_b[ti][b_tj << 3], src);
            } else if (ti < load_m) {
              *reinterpret_cast<uint4*>(&s_b[ti][b_tj << 3]) = make_uint4(0u, 0u, 0u, 0u);
            }
          }
        }
        mix1_cp_async_commit();
      } else {
        const float4* x4 = reinterpret_cast<const float4*>(x_f32);
        const int cols4 = hidden >> 2;
        for (int to = 0; to < load_m; to += 8) {
          const int ti = to + wid;
          if (ti < rem) {
            const float4 xv = __ldg(x4 + static_cast<size_t>(s_tm[ti]) * cols4 + (b << 5) + lane);
            float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
            mix1_warp_fwht128_reg(v0, v1, v2, v3, lane, smask);
            __half2* dst_h2 = reinterpret_cast<__half2*>(&s_b[ti][lane << 2]);
            dst_h2[0] = mix1_f32x2_to_h2_clamped(v0, v1);
            dst_h2[1] = mix1_f32x2_to_h2_clamped(v2, v3);
          } else if (ti < load_m && ti < BM) {
            *reinterpret_cast<uint2*>(&s_b[ti][lane << 2]) = make_uint2(0u, 0u);
          }
        }
      }

      mix1_cp_async_wait<0>();
      __syncthreads();
      prefetch_up(b);

      const int b_loc = b & 15;

      // Gate MMA across K=128 with exact FP32 block-128 scaling
      if (rem_w > 0) {
        float blk[NT * 4];
        #pragma unroll
        for (int i = 0; i < NT * 4; ++i) blk[i] = 0.0f;

#ifdef STRATA_HIP_AMD
        #pragma nounroll
#else
        #pragma unroll
#endif
        for (int s = 0; s < 8; ++s) {
          const uint32_t q0 = s_qr[0][ra0][s];
          const uint32_t q8 = s_qr[0][ra8][s];
          uint32_t r0p = 0u, r8p = 0u;
          if constexpr (GATE_1B) {
            const uint32_t rw0 = s_qr[0][ra0][8 + (s >> 1)];
            const uint32_t rw8 = s_qr[0][ra8][8 + (s >> 1)];
            r0p = (s & 1) ? (rw0 >> 16) : (rw0 & 0xFFFFu);
            r8p = (s & 1) ? (rw8 >> 16) : (rw8 & 0xFFFFu);
          }
          const uint32_t a0 = mix1_decode_e8p_pair_u32<GATE_1B>(q0 & 0xFFFFu, r0p & 0xFFu, t4, s_e8p_u32);
          const uint32_t a1 = mix1_decode_e8p_pair_u32<GATE_1B>(q8 & 0xFFFFu, r8p & 0xFFu, t4, s_e8p_u32);
          const uint32_t a2 = mix1_decode_e8p_pair_u32<GATE_1B>(q0 >> 16,     r0p >> 8,    t4, s_e8p_u32);
          const uint32_t a3 = mix1_decode_e8p_pair_u32<GATE_1B>(q8 >> 16,     r8p >> 8,    t4, s_e8p_u32);

          if constexpr ((NT & 1) == 0) {
            #pragma unroll
            for (int t = 0; t < NT; t += 2) {
              const int lm_tok = tok_off + ((t + (lane >> 4)) << 3) + (lane & 7);
              const int lm_k   = (s << 4) + (((lane >> 3) & 1) << 3);
              uint32_t b00, b10, b01, b11;
              mix1_ldmatrix_x4(b00, b10, b01, b11, &s_b[lm_tok][lm_k]);
              mix1_mma_m16n16k16_f16_f32(
                  blk[4 * t + 0], blk[4 * t + 1], blk[4 * t + 2], blk[4 * t + 3],
                  blk[4 * t + 4], blk[4 * t + 5], blk[4 * t + 6], blk[4 * t + 7],
                  a0, a1, a2, a3, b00, b10, b01, b11);
            }
          } else {
            #pragma unroll
            for (int t = 0; t < NT - 1; t += 2) {
              const int lm_tok = tok_off + ((t + (lane >> 4)) << 3) + (lane & 7);
              const int lm_k   = (s << 4) + (((lane >> 3) & 1) << 3);
              uint32_t b00, b10, b01, b11;
              mix1_ldmatrix_x4(b00, b10, b01, b11, &s_b[lm_tok][lm_k]);
              mix1_mma_m16n16k16_f16_f32(
                  blk[4 * t + 0], blk[4 * t + 1], blk[4 * t + 2], blk[4 * t + 3],
                  blk[4 * t + 4], blk[4 * t + 5], blk[4 * t + 6], blk[4 * t + 7],
                  a0, a1, a2, a3, b00, b10, b01, b11);
            }
            constexpr int TL = NT - 1;
            const int lm_tok = tok_off + (TL << 3) + (lane & 7);
            const int lm_k   = (s << 4) + (((lane >> 3) & 1) << 3);
            uint32_t b0, b1;
            mix1_ldmatrix_x2(b0, b1, &s_b[lm_tok][lm_k]);
            mix1_mma_m16n8k16_f16_f32(blk[4 * TL + 0], blk[4 * TL + 1], blk[4 * TL + 2], blk[4 * TL + 3], a0, a1, a2, a3, b0, b1);
          }
        }
        const float scg0 = __half2float(s_sc_g[ra0][b_loc]);
        const float scg8 = __half2float(s_sc_g[ra8][b_loc]);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          fg[4 * t + 0] = fmaf(blk[4 * t + 0], scg0, fg[4 * t + 0]);
          fg[4 * t + 1] = fmaf(blk[4 * t + 1], scg0, fg[4 * t + 1]);
          fg[4 * t + 2] = fmaf(blk[4 * t + 2], scg8, fg[4 * t + 2]);
          fg[4 * t + 3] = fmaf(blk[4 * t + 3], scg8, fg[4 * t + 3]);
        }
      }

      mix1_cp_async_wait<0>();
      __syncthreads();
      if (b + 1 < n_b128) prefetch_gate(b + 1);

      // Up MMA across K=128 with exact FP32 block-128 scaling
      if (rem_w > 0) {
        float blk[NT * 4];
        #pragma unroll
        for (int i = 0; i < NT * 4; ++i) blk[i] = 0.0f;

#ifdef STRATA_HIP_AMD
        #pragma nounroll
#else
        #pragma unroll
#endif
        for (int s = 0; s < 8; ++s) {
          const uint32_t q0 = s_qr[1][ra0][s];
          const uint32_t q8 = s_qr[1][ra8][s];
          uint32_t r0p = 0u, r8p = 0u;
          if constexpr (UP_1B) {
            const uint32_t rw0 = s_qr[1][ra0][8 + (s >> 1)];
            const uint32_t rw8 = s_qr[1][ra8][8 + (s >> 1)];
            r0p = (s & 1) ? (rw0 >> 16) : (rw0 & 0xFFFFu);
            r8p = (s & 1) ? (rw8 >> 16) : (rw8 & 0xFFFFu);
          }
          const uint32_t a0 = mix1_decode_e8p_pair_u32<UP_1B>(q0 & 0xFFFFu, r0p & 0xFFu, t4, s_e8p_u32);
          const uint32_t a1 = mix1_decode_e8p_pair_u32<UP_1B>(q8 & 0xFFFFu, r8p & 0xFFu, t4, s_e8p_u32);
          const uint32_t a2 = mix1_decode_e8p_pair_u32<UP_1B>(q0 >> 16,     r0p >> 8,    t4, s_e8p_u32);
          const uint32_t a3 = mix1_decode_e8p_pair_u32<UP_1B>(q8 >> 16,     r8p >> 8,    t4, s_e8p_u32);

          if constexpr ((NT & 1) == 0) {
            #pragma unroll
            for (int t = 0; t < NT; t += 2) {
              const int lm_tok = tok_off + ((t + (lane >> 4)) << 3) + (lane & 7);
              const int lm_k   = (s << 4) + (((lane >> 3) & 1) << 3);
              uint32_t b00, b10, b01, b11;
              mix1_ldmatrix_x4(b00, b10, b01, b11, &s_b[lm_tok][lm_k]);
              mix1_mma_m16n16k16_f16_f32(
                  blk[4 * t + 0], blk[4 * t + 1], blk[4 * t + 2], blk[4 * t + 3],
                  blk[4 * t + 4], blk[4 * t + 5], blk[4 * t + 6], blk[4 * t + 7],
                  a0, a1, a2, a3, b00, b10, b01, b11);
            }
          } else {
            #pragma unroll
            for (int t = 0; t < NT - 1; t += 2) {
              const int lm_tok = tok_off + ((t + (lane >> 4)) << 3) + (lane & 7);
              const int lm_k   = (s << 4) + (((lane >> 3) & 1) << 3);
              uint32_t b00, b10, b01, b11;
              mix1_ldmatrix_x4(b00, b10, b01, b11, &s_b[lm_tok][lm_k]);
              mix1_mma_m16n16k16_f16_f32(
                  blk[4 * t + 0], blk[4 * t + 1], blk[4 * t + 2], blk[4 * t + 3],
                  blk[4 * t + 4], blk[4 * t + 5], blk[4 * t + 6], blk[4 * t + 7],
                  a0, a1, a2, a3, b00, b10, b01, b11);
            }
            constexpr int TL = NT - 1;
            const int lm_tok = tok_off + (TL << 3) + (lane & 7);
            const int lm_k   = (s << 4) + (((lane >> 3) & 1) << 3);
            uint32_t b0, b1;
            mix1_ldmatrix_x2(b0, b1, &s_b[lm_tok][lm_k]);
            mix1_mma_m16n8k16_f16_f32(blk[4 * TL + 0], blk[4 * TL + 1], blk[4 * TL + 2], blk[4 * TL + 3], a0, a1, a2, a3, b0, b1);
          }
        }
        const float scu0 = __half2float(s_sc_u[ra0][b_loc]);
        const float scu8 = __half2float(s_sc_u[ra8][b_loc]);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          fu[4 * t + 0] = fmaf(blk[4 * t + 0], scu0, fu[4 * t + 0]);
          fu[4 * t + 1] = fmaf(blk[4 * t + 1], scu0, fu[4 * t + 1]);
          fu[4 * t + 2] = fmaf(blk[4 * t + 2], scu8, fu[4 * t + 2]);
          fu[4 * t + 3] = fmaf(blk[4 * t + 3], scu8, fu[4 * t + 3]);
        }
      }

      if (b + 1 < n_b128) __syncthreads();
    }

    if (rem_w > 0) {
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok0 = (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        if (r0 < inter) {
          if (tok0 < rem_w) act_f32[static_cast<size_t>(s_e[tok_off + tok0]) * inter + r0] = mix1_activate_f32<ACT_KIND>(fg[4 * t + 0], fu[4 * t + 0], d_unsafe_excess);
          if (tok1 < rem_w) act_f32[static_cast<size_t>(s_e[tok_off + tok1]) * inter + r0] = mix1_activate_f32<ACT_KIND>(fg[4 * t + 1], fu[4 * t + 1], d_unsafe_excess);
        }
        if (r8 < inter) {
          if (tok0 < rem_w) act_f32[static_cast<size_t>(s_e[tok_off + tok0]) * inter + r8] = mix1_activate_f32<ACT_KIND>(fg[4 * t + 2], fu[4 * t + 2], d_unsafe_excess);
          if (tok1 < rem_w) act_f32[static_cast<size_t>(s_e[tok_off + tok1]) * inter + r8] = mix1_activate_f32<ACT_KIND>(fg[4 * t + 3], fu[4 * t + 3], d_unsafe_excess);
        }
      }
    }
  };

  for (int base = 0; base < cnt; base += BM) {
    const int rem = min(BM, cnt - base);
    if (tid < BM) {
      const int idx = (tid < rem) ? (base + tid) : base;
      const int ev  = sorted_entry[off_g + idx];
      s_e[tid]  = ev;
      s_tm[tid] = ev / K_exp;
    }
    __syncthreads();
    if constexpr (MAX_W_TOK == 16) {
      if (rem <= 8) run_tiles(std::integral_constant<int, 1>{}, rem);
      else          run_tiles(std::integral_constant<int, 2>{}, rem);
    } else {
      if (rem <= 8)       run_tiles(std::integral_constant<int, 1>{}, rem);
      else if (rem <= 16) run_tiles(std::integral_constant<int, 2>{}, rem);
      else if (rem <= 24) run_tiles(std::integral_constant<int, 3>{}, rem);
      else                run_tiles(std::integral_constant<int, 4>{}, rem);
    }
    if (base + BM < cnt) __syncthreads();
  }
}

// =============================================================================
// Kernel 2 (G4.1a): MIX1 Tensor-Core Grouped Prefill Down Projection (+ Weighted Scatter-Add)
//   - WIDE_M = false: BN=128 x BM=32 (8x1 warps), 29.5 KiB SMEM, 0 spills -> 3 CTAs/SM!
//   - WIDE_M = true : BN=64  x BM=64 (4x2 warps), 30.2 KiB SMEM, 0 spills -> 3 CTAs/SM!
//   - Exact post-K128 FP32 scaling: zero inner-loop __hmul2, rel_rms < 1e-4!
// =============================================================================
template <bool DOWN_1B, bool WIDE_M = false>
__global__ MIX1_LAUNCH_BOUNDS(256, 2)
void k_mix1_moe_down_tc_prefill(
    const uint8_t* __restrict__ down_base, uint64_t down_exp_bytes,
    const uint4*   __restrict__ d_e8p_h2,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const float*  __restrict__ act_f32,      // fallback [M*K_exp, inter] if act_rot_h == nullptr
    const __half* __restrict__ act_rot_h,    // pre-rotated FWHT128 FP16 [M*K_exp, inter] (ZERO inner FWHT!)
    float* __restrict__ moe_down_tmp,        // written iff moe_out_acc == nullptr
    const float* __restrict__ sel_weights,   // router weights [M*K_exp]
    int32_t K_exp,
    float* __restrict__ moe_out_acc,         // weighted scatter-add target [M, hidden]
    Mix1SignMask4 smask,
    int32_t min_cnt = 1) {
  constexpr int BN = WIDE_M ? 64 : 128;
#ifdef STRATA_HIP_AMD
  constexpr int MAX_W_TOK = 16;
#else
  constexpr int MAX_W_TOK = 32;
#endif
  constexpr int BM = WIDE_M ? (2 * MAX_W_TOK) : MAX_W_TOK;

  const int g = static_cast<int>(blockIdx.y);
  if (g >= *d_n_unique) return;
  const int r_cta = static_cast<int>(blockIdx.x) * BN;
  if (r_cta >= hidden) return;
  const int cnt = grp_cnt[g];
  if (cnt < min_cnt) return;

  alignas(16) __shared__ uint4    s_e8p_h2[256];      //  4,096 B
  alignas(16) __shared__ uint32_t s_qr[2][BN][12];    // 12,288 B or 6,144 B
  alignas(16) __shared__ __half   s_sc[BN][16];       //  4,096 B or 2,048 B
  alignas(16) __shared__ __half   s_b[BM][136];       //  8,704 B or 17,408 B
  __shared__ int32_t s_em[BM];
  __shared__ int32_t s_tok[BM];
  __shared__ float   s_sw[BM];

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int wn   = WIDE_M ? (wid & 3) : wid;
  const int wm   = WIDE_M ? (wid >> 2) : 0;
  const int tok_off = wm * MAX_W_TOK;
  const int ra0  = wn * 16 + grp;
  const int ra8  = ra0 + 8;
  const int r0   = r_cta + ra0;
  const int r8   = r0 + 8;

  s_e8p_h2[tid] = __ldg(d_e8p_h2 + tid);
  const uint32_t* s_e8p_u32 = reinterpret_cast<const uint32_t*>(s_e8p_h2);

  const int off_g = grp_off[g];
  const int eid   = grp_eid[g];
  const uint8_t* d_exp = down_base + static_cast<uint64_t>(eid) * down_exp_bytes;

  const int n_b128 = inter >> 7;
  const int q_rb   = inter >> 2;
  const int r_rb   = inter >> 3;
  const int s_rb   = inter >> 6;
  const uint64_t q_plane_b = static_cast<uint64_t>(hidden) * static_cast<uint64_t>(q_rb);
  const uint64_t r_plane_b = DOWN_1B ? (static_cast<uint64_t>(hidden) * static_cast<uint64_t>(r_rb)) : 0ULL;

  const int q_row  = tid >> 1;
  const int q_col  = tid & 1;
  const int r_row  = WIDE_M ? (tid - 128) : tid;
  const int b_ti   = tid >> 4;
  const int b_tj   = tid & 15;

  const int q_rg = min(r_cta + (WIDE_M ? (q_row & 63) : q_row), hidden - 1);
  const int r_rg = min(r_cta + (WIDE_M ? (tid & 63) : (tid & 127)), hidden - 1);

  const uint8_t* d_q_row = d_exp + static_cast<uint64_t>(q_rg) * q_rb;
  const uint8_t* d_r_row = DOWN_1B ? (d_exp + q_plane_b + static_cast<uint64_t>(r_rg) * r_rb) : nullptr;
  const uint8_t* d_s_row = d_exp + q_plane_b + r_plane_b + static_cast<uint64_t>(q_rg) * s_rb;

  auto prefetch_stage = [&](int stage, int b) {
    if constexpr (!WIDE_M) {
      mix1_cp_async_cg_16_l2(&s_qr[stage][q_row][q_col << 2], d_q_row + (b << 5) + (q_col << 4));
      if constexpr (DOWN_1B) {
        if (tid < 128) mix1_cp_async_cg_16_l2(&s_qr[stage][tid][8], d_r_row + (b << 4));
      }
    } else {
      if (tid < 128) {
        mix1_cp_async_cg_16_l2(&s_qr[stage][q_row][q_col << 2], d_q_row + (b << 5) + (q_col << 4));
      } else if constexpr (DOWN_1B) {
        if (tid < 192) mix1_cp_async_cg_16_l2(&s_qr[stage][r_row][8], d_r_row + (b << 4));
      }
    }
    mix1_cp_async_commit();
  };

  auto load_scales_window = [&](int b_win) {
    if constexpr (WIDE_M) {
      if (tid >= 128) return;
    }
    const int rem_b = min(16, n_b128 - b_win);
    const bool aligned16 = ((s_rb & 15) == 0);
    const bool aligned8  = ((s_rb & 7) == 0);
    if (q_col == 0) {
      if (rem_b >= 8 && aligned16) {
        *reinterpret_cast<uint4*>(&s_sc[q_row][0]) = __ldg(reinterpret_cast<const uint4*>(d_s_row + (b_win << 1)));
      } else if (rem_b == 4 && aligned8) {
        *reinterpret_cast<uint2*>(&s_sc[q_row][0]) = __ldg(reinterpret_cast<const uint2*>(d_s_row + (b_win << 1)));
      } else {
        const int lim = min(8, rem_b);
        for (int j = 0; j < lim; ++j) s_sc[q_row][j] = __ldg(reinterpret_cast<const __half*>(d_s_row + ((b_win + j) << 1)));
      }
    } else if (rem_b > 8) {
      if (rem_b == 16 && aligned16) {
        *reinterpret_cast<uint4*>(&s_sc[q_row][8]) = __ldg(reinterpret_cast<const uint4*>(d_s_row + ((b_win + 8) << 1)));
      } else {
        for (int j = 8; j < rem_b; ++j) s_sc[q_row][j] = __ldg(reinterpret_cast<const __half*>(d_s_row + ((b_win + j) << 1)));
      }
    }
  };

  if (n_b128 <= 16) load_scales_window(0);

  auto run_tiles = [&](auto nt_tag, int rem) {
    constexpr int NT = decltype(nt_tag)::value;
    const int rem_w = WIDE_M ? max(0, min(MAX_W_TOK, rem - tok_off)) : rem;
    const int load_m = WIDE_M ? ((rem <= MAX_W_TOK) ? (NT * 8) : BM) : (NT * 8);

    float fd[NT * 4];
    #pragma unroll
    for (int i = 0; i < NT * 4; ++i) fd[i] = 0.0f;

    if (n_b128 > 0) prefetch_stage(0, 0);

    for (int b = 0; b < n_b128; ++b) {
      const int stage = b & 1;
      const int next  = stage ^ 1;
      if (n_b128 > 16 && (b & 15) == 0) load_scales_window(b);

      if (act_rot_h != nullptr) {
        for (int to = 0; to < load_m; to += 16) {
          const int ti = to + b_ti;
          if (ti < BM) {
            if (ti < rem) {
              const __half* src = act_rot_h + static_cast<size_t>(s_em[ti]) * inter + (b << 7) + (b_tj << 3);
              mix1_cp_async_cg_16_l2(&s_b[ti][b_tj << 3], src);
            } else if (ti < load_m) {
              *reinterpret_cast<uint4*>(&s_b[ti][b_tj << 3]) = make_uint4(0u, 0u, 0u, 0u);
            }
          }
        }
        mix1_cp_async_commit();
      } else {
        const float4* a4 = reinterpret_cast<const float4*>(act_f32);
        const int inter4 = inter >> 2;
        for (int to = 0; to < load_m; to += 8) {
          const int ti = to + wid;
          if (ti < rem) {
            const float4 xv = __ldg(a4 + static_cast<size_t>(s_em[ti]) * inter4 + (b << 5) + lane);
            float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
            mix1_warp_fwht128_reg(v0, v1, v2, v3, lane, smask);
            __half2* dst_h2 = reinterpret_cast<__half2*>(&s_b[ti][lane << 2]);
            dst_h2[0] = mix1_f32x2_to_h2_clamped(v0, v1);
            dst_h2[1] = mix1_f32x2_to_h2_clamped(v2, v3);
          } else if (ti < load_m && ti < BM) {
            *reinterpret_cast<uint2*>(&s_b[ti][lane << 2]) = make_uint2(0u, 0u);
          }
        }
      }

      mix1_cp_async_wait<0>();
      __syncthreads();
      if (b + 1 < n_b128) prefetch_stage(next, b + 1);

      const int b_loc = b & 15;
      if (rem_w > 0) {
        float blk[NT * 4];
        #pragma unroll
        for (int i = 0; i < NT * 4; ++i) blk[i] = 0.0f;

#ifdef STRATA_HIP_AMD
        #pragma nounroll
#else
        #pragma unroll
#endif
        for (int s = 0; s < 8; ++s) {
          const uint32_t q0 = s_qr[stage][ra0][s];
          const uint32_t q8 = s_qr[stage][ra8][s];
          uint32_t r0p = 0u, r8p = 0u;
          if constexpr (DOWN_1B) {
            const uint32_t rw0 = s_qr[stage][ra0][8 + (s >> 1)];
            const uint32_t rw8 = s_qr[stage][ra8][8 + (s >> 1)];
            r0p = (s & 1) ? (rw0 >> 16) : (rw0 & 0xFFFFu);
            r8p = (s & 1) ? (rw8 >> 16) : (rw8 & 0xFFFFu);
          }
          const uint32_t a0 = mix1_decode_e8p_pair_u32<DOWN_1B>(q0 & 0xFFFFu, r0p & 0xFFu, t4, s_e8p_u32);
          const uint32_t a1 = mix1_decode_e8p_pair_u32<DOWN_1B>(q8 & 0xFFFFu, r8p & 0xFFu, t4, s_e8p_u32);
          const uint32_t a2 = mix1_decode_e8p_pair_u32<DOWN_1B>(q0 >> 16,     r0p >> 8,    t4, s_e8p_u32);
          const uint32_t a3 = mix1_decode_e8p_pair_u32<DOWN_1B>(q8 >> 16,     r8p >> 8,    t4, s_e8p_u32);

          if constexpr ((NT & 1) == 0) {
            #pragma unroll
            for (int t = 0; t < NT; t += 2) {
              const int lm_tok = tok_off + ((t + (lane >> 4)) << 3) + (lane & 7);
              const int lm_k   = (s << 4) + (((lane >> 3) & 1) << 3);
              uint32_t b00, b10, b01, b11;
              mix1_ldmatrix_x4(b00, b10, b01, b11, &s_b[lm_tok][lm_k]);
              mix1_mma_m16n16k16_f16_f32(
                  blk[4 * t + 0], blk[4 * t + 1], blk[4 * t + 2], blk[4 * t + 3],
                  blk[4 * t + 4], blk[4 * t + 5], blk[4 * t + 6], blk[4 * t + 7],
                  a0, a1, a2, a3, b00, b10, b01, b11);
            }
          } else {
            #pragma unroll
            for (int t = 0; t < NT - 1; t += 2) {
              const int lm_tok = tok_off + ((t + (lane >> 4)) << 3) + (lane & 7);
              const int lm_k   = (s << 4) + (((lane >> 3) & 1) << 3);
              uint32_t b00, b10, b01, b11;
              mix1_ldmatrix_x4(b00, b10, b01, b11, &s_b[lm_tok][lm_k]);
              mix1_mma_m16n16k16_f16_f32(
                  blk[4 * t + 0], blk[4 * t + 1], blk[4 * t + 2], blk[4 * t + 3],
                  blk[4 * t + 4], blk[4 * t + 5], blk[4 * t + 6], blk[4 * t + 7],
                  a0, a1, a2, a3, b00, b10, b01, b11);
            }
            constexpr int TL = NT - 1;
            const int lm_tok = tok_off + (TL << 3) + (lane & 7);
            const int lm_k   = (s << 4) + (((lane >> 3) & 1) << 3);
            uint32_t b0, b1;
            mix1_ldmatrix_x2(b0, b1, &s_b[lm_tok][lm_k]);
            mix1_mma_m16n8k16_f16_f32(blk[4 * TL + 0], blk[4 * TL + 1], blk[4 * TL + 2], blk[4 * TL + 3], a0, a1, a2, a3, b0, b1);
          }
        }
        const float sc0 = __half2float(s_sc[ra0][b_loc]);
        const float sc8 = __half2float(s_sc[ra8][b_loc]);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          fd[4 * t + 0] = fmaf(blk[4 * t + 0], sc0, fd[4 * t + 0]);
          fd[4 * t + 1] = fmaf(blk[4 * t + 1], sc0, fd[4 * t + 1]);
          fd[4 * t + 2] = fmaf(blk[4 * t + 2], sc8, fd[4 * t + 2]);
          fd[4 * t + 3] = fmaf(blk[4 * t + 3], sc8, fd[4 * t + 3]);
        }
      }

      if (b + 1 < n_b128) __syncthreads();
    }

    if (rem_w > 0) {
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok0 = (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        if (moe_out_acc != nullptr) {
          const float sw0 = s_sw[tok_off + tok0];
          const float sw1 = s_sw[tok_off + tok1];
          if (r0 < hidden) {
            if (tok0 < rem_w) atomicAdd(&moe_out_acc[static_cast<size_t>(s_tok[tok_off + tok0]) * hidden + r0], fd[4 * t + 0] * sw0);
            if (tok1 < rem_w) atomicAdd(&moe_out_acc[static_cast<size_t>(s_tok[tok_off + tok1]) * hidden + r0], fd[4 * t + 1] * sw1);
          }
          if (r8 < hidden) {
            if (tok0 < rem_w) atomicAdd(&moe_out_acc[static_cast<size_t>(s_tok[tok_off + tok0]) * hidden + r8], fd[4 * t + 2] * sw0);
            if (tok1 < rem_w) atomicAdd(&moe_out_acc[static_cast<size_t>(s_tok[tok_off + tok1]) * hidden + r8], fd[4 * t + 3] * sw1);
          }
        } else {
          if (r0 < hidden) {
            if (tok0 < rem_w) moe_down_tmp[static_cast<size_t>(s_em[tok_off + tok0]) * hidden + r0] = fd[4 * t + 0];
            if (tok1 < rem_w) moe_down_tmp[static_cast<size_t>(s_em[tok_off + tok1]) * hidden + r0] = fd[4 * t + 1];
          }
          if (r8 < hidden) {
            if (tok0 < rem_w) moe_down_tmp[static_cast<size_t>(s_em[tok_off + tok0]) * hidden + r8] = fd[4 * t + 2];
            if (tok1 < rem_w) moe_down_tmp[static_cast<size_t>(s_em[tok_off + tok1]) * hidden + r8] = fd[4 * t + 3];
          }
        }
      }
    }
  };

  for (int base = 0; base < cnt; base += BM) {
    const int rem = min(BM, cnt - base);
    if (tid < BM) {
      const int idx = (tid < rem) ? (base + tid) : base;
      const int ev  = sorted_entry[off_g + idx];
      s_em[tid]  = ev;
      s_tok[tid] = (K_exp > 0) ? (ev / K_exp) : 0;
      s_sw[tid]  = (sel_weights != nullptr) ? sel_weights[ev] : 1.0f;
    }
    __syncthreads();
    if constexpr (MAX_W_TOK == 16) {
      if (rem <= 8) run_tiles(std::integral_constant<int, 1>{}, rem);
      else          run_tiles(std::integral_constant<int, 2>{}, rem);
    } else {
      if (rem <= 8)       run_tiles(std::integral_constant<int, 1>{}, rem);
      else if (rem <= 16) run_tiles(std::integral_constant<int, 2>{}, rem);
      else if (rem <= 24) run_tiles(std::integral_constant<int, 3>{}, rem);
      else                run_tiles(std::integral_constant<int, 4>{}, rem);
    }
    if (base + BM < cnt) __syncthreads();
  }
}

// =============================================================================
// [Wave 12 / Lane W12-C] Zero-Host-Sync On-Device Dynamic Crossover Dispatcher
// =============================================================================
// Empirically calibrated on NVIDIA GB10 (sm_121a, 48 SMs, 5 cold-L2 MIX1-259-HD slabs,
// H=2048, I=512, E=256, K_exp=8, K_eff in {6, 8}, M in {8..128}, U in {16..128}):
//   - Gate||Up crossover: TC beats Scalar cleanly for avg_cnt = sum(grp_cnt) / U >= 4.2
//   - Down crossover    : TC beats Scalar cleanly for avg_cnt = sum(grp_cnt) / U >= 3.0
//   - Hybrid sweet spot : 3.0 <= avg_cnt < 4.2 -> GU=Scalar + Down=TC beats BOTH pure paths!
//   - FWHT128 crossover : in-CTA FWHT (`d_rot_h == nullptr`) beats pre-rotated FWHT by
//                         5-10 us/layer for M <= 48; pre-rotated FWHT wins for M >= 64.
//   - 100% CUDA-Graph safe (fixed 16B `d_dyn_nu4[4]`, zero host sync, zero LDGSTS, 0 spills).

__global__ MIX1_LAUNCH_BOUNDS(32, 1)
void k_mix1_dynamic_dispatch_nu(
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ d_grp_cnt,
    int32_t gu_min_avg_x10,    // e.g. 42 => avg_cnt >= 4.2
    int32_t dn_min_avg_x10,    // e.g. 30 => avg_cnt >= 3.0
    int32_t* __restrict__ d_out_nu4) { // [0]=tc_gu, [1]=sc_gu, [2]=tc_dn, [3]=sc_dn
  const int lane = static_cast<int>(threadIdx.x);
  const int32_t U = *d_n_unique;
  int32_t sum = 0;
  for (int32_t i = lane; i < U; i += 32) {
    sum += d_grp_cnt[i];
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
  }
  if (lane == 0) {
    const int64_t lhs = static_cast<int64_t>(sum) * 10LL;
    const int64_t u64 = static_cast<int64_t>(U);
    const bool use_tc_gu = (U > 0) && (sum > 0) && (lhs >= static_cast<int64_t>(gu_min_avg_x10) * u64);
    const bool use_tc_dn = (U > 0) && (sum > 0) && (lhs >= static_cast<int64_t>(dn_min_avg_x10) * u64);
    d_out_nu4[0] = use_tc_gu ? U : 0;
    d_out_nu4[1] = use_tc_gu ? 0 : U;
    d_out_nu4[2] = use_tc_dn ? U : 0;
    d_out_nu4[3] = use_tc_dn ? 0 : U;
  }
}

// Gated pre-rotation FWHT128: exits on instruction 1 (0 DRAM traffic) when `*d_gate_nu <= 0`.
__global__ MIX1_LAUNCH_BOUNDS(256, 4)
void k_mix1_fwht128_f32_to_f16_gated(
    const float* __restrict__ x_f32,
    __half* __restrict__ x_rot_h,
    int32_t M, int32_t K,
    Mix1SignMask4 smask,
    const int32_t* __restrict__ d_gate_nu) {
  if (d_gate_nu != nullptr && *d_gate_nu <= 0) return;
  const int wid  = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int blk_idx = static_cast<int>(blockIdx.x) * 8 + wid;
  const int n_blks_per_row = K >> 7;
  const int tot_blks = M * n_blks_per_row;
  if (blk_idx >= tot_blks) return;

  const size_t base4 = static_cast<size_t>(blk_idx) * 32u + static_cast<size_t>(lane);
  const float4 xv = __ldg(reinterpret_cast<const float4*>(x_f32) + base4);
  float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
  mix1_warp_fwht128_reg(v0, v1, v2, v3, lane, smask);

  const __half2 h01 = mix1_f32x2_to_h2_clamped(v0, v1);
  const __half2 h23 = mix1_f32x2_to_h2_clamped(v2, v3);
  uint2 out_u2;
  out_u2.x = mix1_h2_to_u32(h01);
  out_u2.y = mix1_h2_to_u32(h23);
  reinterpret_cast<uint2*>(x_rot_h)[base4] = out_u2;
}

// =============================================================================
// Lightweight Scratch Buffer, Calibrated Crossover Config & Clean Host Dispatchers
// =============================================================================

struct Mix1TcCrossoverConfig {
  bool    disabled            = false; // STRATA_NO_MIX1_TC=1
  int32_t min_m               = 8;     // STRATA_MIX1_TC_MIN_M (GB10: TC wins from M=8 @ U=16)
#ifdef STRATA_HIP_AMD
  float   min_avg_cnt_gu      = 6.0f;  // RDNA 3.5 wave32: direct-ldg scalar wins until avg_cnt >= 6
  float   min_avg_cnt_down    = 6.0f;
#else
  float   min_avg_cnt_gu      = 4.2f;  // STRATA_MIX1_TC_MIN_AVG_CNT / STRATA_MIX1_TC_MIN_AVG_CNT_GU
  float   min_avg_cnt_down    = 3.0f;  // STRATA_MIX1_TC_MIN_AVG_CNT_DOWN
#endif
  int32_t prerot_min_m        = 64;    // STRATA_MIX1_TC_PREROT_MIN_M (in-CTA FWHT faster for M<=48)
  bool    use_device_dispatch = true;  // STRATA_MIX1_TC_USE_DEVICE_DISPATCH (1=CUDA-graph-safe on-device)
  bool    min_avg_from_env    = false; // true iff user explicitly set STRATA_MIX1_TC_MIN_AVG_CNT[_GU]
};

static inline Mix1TcCrossoverConfig load_mix1_tc_crossover_config_from_env() {
  Mix1TcCrossoverConfig cfg{};
  if (const char* ev = std::getenv("STRATA_NO_MIX1_TC"); ev && ev[0] && std::atoi(ev) != 0) {
    cfg.disabled = true;
  }
  if (const char* ev = std::getenv("STRATA_MIX1_TC_MIN_M"); ev && ev[0]) {
    const int32_t v = std::atoi(ev);
    if (v >= 1) cfg.min_m = v;
  }
  if (const char* ev = std::getenv("STRATA_MIX1_TC_MIN_AVG_CNT"); ev && ev[0]) {
    const float v = static_cast<float>(std::atof(ev));
    if (v > 0.0f) {
      cfg.min_avg_cnt_gu   = v;
      cfg.min_avg_cnt_down = (v >= 100.0f) ? v : std::min<float>(v, 3.0f);
      cfg.min_avg_from_env = true;
    }
  }
  if (const char* ev = std::getenv("STRATA_MIX1_TC_MIN_AVG_CNT_GU"); ev && ev[0]) {
    const float v = static_cast<float>(std::atof(ev));
    if (v > 0.0f) {
      cfg.min_avg_cnt_gu   = v;
      cfg.min_avg_from_env = true;
    }
  }
  if (const char* ev = std::getenv("STRATA_MIX1_TC_MIN_AVG_CNT_DOWN"); ev && ev[0]) {
    const float v = static_cast<float>(std::atof(ev));
    if (v > 0.0f) cfg.min_avg_cnt_down = v;
  }
  if (const char* ev = std::getenv("STRATA_MIX1_TC_PREROT_MIN_M"); ev && ev[0]) {
    const int32_t v = std::atoi(ev);
    if (v >= 1) cfg.prerot_min_m = v;
  }
  if (const char* ev = std::getenv("STRATA_MIX1_TC_USE_DEVICE_DISPATCH"); ev && ev[0]) {
    cfg.use_device_dispatch = (std::atoi(ev) != 0);
  }
  return cfg;
}

static inline const Mix1TcCrossoverConfig& get_mix1_tc_crossover_config() {
  static const Mix1TcCrossoverConfig cfg = load_mix1_tc_crossover_config_from_env();
  return cfg;
}

enum class Mix1DispatchMode : int32_t {
  ScalarOnly     = 0, // Guaranteed Scalar wins (0 dispatch overhead)
  TcOnly         = 1, // Guaranteed TC wins for both GU & Down (0 dispatch overhead)
  HybridGuScDnTc = 2, // Guaranteed GU=Scalar + Down=TC wins (0 dispatch overhead)
  DeviceDynamic  = 3, // Ambiguous zone: 1-warp zero-host-sync CUDA-graph-safe on-device router
};

// Tighter expected unique-expert estimator for host-only fallback (when `d_dyn_nu4` is unavailable):
// Accounts for coupon-collector overlap and Union20 / Mass0.88 concentration where host `max_u`
// overestimates actual `n_unique` by ~1.5-2.0x.
static inline int32_t estimate_mix1_effective_unique(
    int32_t M,
    int32_t K_exp,
    int32_t max_u,
    int32_t n_experts = 256,
    float   k_eff_ratio = 1.0f,
    bool    union_cap_active = false) {
  const int32_t clamped_max_u = std::max<int32_t>(1, max_u);
  const float k_eff = std::max<float>(1.0f, static_cast<float>(K_exp) * std::max<float>(0.25f, std::min<float>(1.0f, k_eff_ratio)));
  const double E = static_cast<double>(std::max<int32_t>(clamped_max_u, n_experts));
  // Coupon-collector expected distinct experts with ~0.82 Zipf skew discount
  const double p_miss = std::pow(std::max<double>(0.0, 1.0 - static_cast<double>(k_eff) / E), static_cast<double>(std::max<int32_t>(1, M)));
  int32_t est = static_cast<int32_t>(std::lround(0.82 * E * (1.0 - p_miss)));
  if (union_cap_active) {
    // Under Union20+Mass0.88, host `max_u` is a conservative upper bound (e.g. 64 for B=4..16);
    // actual unique count averages ~0.60-0.75 * max_u when M*K_eff is moderate.
    const int32_t union_est = std::max<int32_t>(16, static_cast<int32_t>(std::lround(0.68 * static_cast<double>(clamped_max_u))));
    est = std::min<int32_t>(est, union_est);
  }
  const int32_t lo = std::min<int32_t>(clamped_max_u, std::max<int32_t>(1, static_cast<int32_t>(std::lround(k_eff))));
  return std::max<int32_t>(lo, std::min<int32_t>(clamped_max_u, est));
}

// Empirically calibrated GB10 crossover check for Gate||Up (and overall TC path).
static inline bool should_use_mix1_tc(
    int32_t M,
    int32_t est_unique,
    int32_t K_exp = 8,
    float   min_avg_cnt = 4.2f,
    int32_t min_m = 8,
    float   k_eff_ratio = 1.0f) {
  if (M < min_m || est_unique <= 0 || K_exp <= 0 || min_avg_cnt >= 100000.0f) return false;
  const float eff_entries = static_cast<float>(M) * static_cast<float>(K_exp) *
                            std::max<float>(0.25f, std::min<float>(1.0f, k_eff_ratio));
  return eff_entries >= min_avg_cnt * static_cast<float>(est_unique);
}

// Empirically calibrated GB10 crossover check for Down projection (crosses over earlier at avg_cnt >= 3.0).
static inline bool should_use_mix1_tc_down(
    int32_t M,
    int32_t est_unique,
    int32_t K_exp = 8,
    float   min_avg_cnt_down = 3.0f,
    int32_t min_m = 8,
    float   k_eff_ratio = 1.0f) {
  return should_use_mix1_tc(M, est_unique, K_exp, min_avg_cnt_down, min_m, k_eff_ratio);
}

static inline Mix1DispatchMode select_mix1_dispatch_mode(
    int32_t M,
    int32_t K_exp,
    int32_t max_groups,
    bool    has_dyn_nu4,
    const Mix1TcCrossoverConfig& cfg = get_mix1_tc_crossover_config(),
    float   k_eff_ratio = 1.0f,
    bool    union_cap_active = false) {
  if (cfg.disabled || M < cfg.min_m || max_groups <= 0 || K_exp <= 0 ||
      (cfg.min_avg_cnt_gu >= 100000.0f && cfg.min_avg_cnt_down >= 100000.0f)) {
    return Mix1DispatchMode::ScalarOnly;
  }
  const float eff_ratio = std::max<float>(0.25f, std::min<float>(1.0f, k_eff_ratio));
  const float worst_entries = static_cast<float>(M) * static_cast<float>(K_exp) * eff_ratio;
  const float max_g = static_cast<float>(max_groups);

  // 1. Even at worst-case U == max_groups, TC wins for BOTH GU and Down -> zero-overhead static TC!
  if (worst_entries >= cfg.min_avg_cnt_gu * max_g && worst_entries >= cfg.min_avg_cnt_down * max_g) {
    return Mix1DispatchMode::TcOnly;
  }
  // 2. Even at best-case U == K_exp (every token routes to identical experts, avg_cnt <= M),
  //    neither GU nor Down can reach threshold -> zero-overhead static Scalar!
  const float best_possible_avg = static_cast<float>(M);
  if (best_possible_avg < std::min<float>(cfg.min_avg_cnt_gu, cfg.min_avg_cnt_down)) {
    return Mix1DispatchMode::ScalarOnly;
  }
  // 3. Ambiguous crossover zone (e.g. B=4..32, M=8..128 where actual runtime U <= max_groups
  //    may lie on either side of 3.0 / 4.2): use zero-host-sync CUDA-graph-safe on-device router!
  if (cfg.use_device_dispatch && has_dyn_nu4) {
    return Mix1DispatchMode::DeviceDynamic;
  }
  // 4. Host-only fallback (when d_dyn_nu4 == nullptr or STRATA_MIX1_TC_USE_DEVICE_DISPATCH=0):
  //    use tighter effective-unique estimator rather than pessimistic max_u.
  const int32_t est_u = estimate_mix1_effective_unique(M, K_exp, max_groups, 256, eff_ratio, union_cap_active);
  const bool tc_gu = should_use_mix1_tc(M, est_u, K_exp, cfg.min_avg_cnt_gu, cfg.min_m, eff_ratio);
  const bool tc_dn = should_use_mix1_tc_down(M, est_u, K_exp, cfg.min_avg_cnt_down, cfg.min_m, eff_ratio);
  if (tc_gu && tc_dn) return Mix1DispatchMode::TcOnly;
  if (!tc_gu && tc_dn) return Mix1DispatchMode::HybridGuScDnTc;
  return Mix1DispatchMode::ScalarOnly;
}

struct Mix1TcPrefillWorkspace {
  __half*  d_rot_buf  = nullptr; // Reusable FP16 rotated-activation scratch: max(M*H, M*K_exp*inter) halfs
  size_t   cap_elems  = 0;
  int32_t* d_dyn_nu4  = nullptr; // Fixed-address [4] device buffer for CUDA-graph-safe dynamic dispatch

  cudaError_t ensure_dyn_nu4() {
    if (d_dyn_nu4 != nullptr) return cudaSuccess;
    return cudaMalloc(&d_dyn_nu4, 4 * sizeof(int32_t));
  }

  cudaError_t ensure(size_t need_elems) {
    cudaError_t err = ensure_dyn_nu4();
    if (err != cudaSuccess) return err;
    if (need_elems <= cap_elems && d_rot_buf != nullptr) return cudaSuccess;
    if (d_rot_buf) { (void)cudaFree(d_rot_buf); d_rot_buf = nullptr; cap_elems = 0; }
    if (need_elems == 0) return cudaSuccess;
    err = cudaMalloc(&d_rot_buf, need_elems * sizeof(__half));
    if (err == cudaSuccess) cap_elems = need_elems;
    return err;
  }

  void release() {
    if (d_rot_buf) { (void)cudaFree(d_rot_buf); d_rot_buf = nullptr; }
    if (d_dyn_nu4) { (void)cudaFree(d_dyn_nu4); d_dyn_nu4 = nullptr; }
    cap_elems = 0;
  }

  ~Mix1TcPrefillWorkspace() { release(); }
};

static inline void dispatch_mix1_fwht128_f32_to_f16(
    const float* d_x_f32,
    __half* d_x_rot_h,
    int32_t n_rows,
    int32_t cols,
    const Mix1SignMask4& smask,
    cudaStream_t stream,
    const int32_t* d_gate_nu = nullptr) {
  if (n_rows <= 0 || cols <= 0) return;
  const int32_t tot_blks = n_rows * (cols >> 7);
  const int32_t grid = (tot_blks + 7) >> 3;
  if (d_gate_nu != nullptr) {
    k_mix1_fwht128_f32_to_f16_gated<<<grid, 256, 0, stream>>>(d_x_f32, d_x_rot_h, n_rows, cols, smask, d_gate_nu);
  } else {
    k_mix1_fwht128_f32_to_f16<<<grid, 256, 0, stream>>>(d_x_f32, d_x_rot_h, n_rows, cols, smask);
  }
}

static inline void dispatch_mix1_moe_gu_tc_prefill(
    const Mix1LayerDesc& L,
    const uint4* d_e8p_h2,
    const Mix1SignMask4& smask,
    const int32_t* d_n_unique,
    int32_t max_groups,
    const int32_t* d_grp_eid,
    const int32_t* d_grp_off,
    const int32_t* d_grp_cnt,
    const int32_t* d_sorted_entry,
    int32_t M,
    int32_t K_exp,
    const float* d_x_f32,
    __half* d_x_rot_h,
    float* d_act_f32,
    cudaStream_t stream,
    bool prerotate_x = true,
    int32_t min_cnt = 1,
    int32_t wide_m_mode = -1, // -1=auto (wide when avg_cnt >= 36), 0=BM32, 1=BM64
    const int32_t* d_prerot_gate_nu = nullptr,
    Mix1ActKind act_kind = MIX1_ACT_SWIGLU,
    float* d_unsafe_excess = nullptr) {
  const int32_t inter  = L.gate.rows;
  const int32_t hidden = L.gate.cols;
  if (d_x_rot_h != nullptr && prerotate_x) {
    dispatch_mix1_fwht128_f32_to_f16(d_x_f32, d_x_rot_h, M, hidden, smask, stream, d_prerot_gate_nu);
  }
  const bool use_wide = (wide_m_mode >= 0) ? (wide_m_mode != 0)
                                           : (static_cast<int64_t>(M) * K_exp >= 36LL * std::max<int32_t>(1, max_groups));
  const bool g1b = (L.gate.fmt == MIX1_FMT_E8P1B_3125);
  const bool u1b = (L.up.fmt   == MIX1_FMT_E8P1B_3125);
  auto launch = [&](auto wide_tag, auto act_tag) {
    constexpr bool W = decltype(wide_tag)::value;
    constexpr Mix1ActKind AK = decltype(act_tag)::value;
    constexpr int BN = W ? 64 : 128;
    const dim3 grid((inter + BN - 1) / BN, max_groups);
    if (!g1b && !u1b) {
      k_mix1_moe_gu_tc_prefill<false, false, W, AK><<<grid, 256, 0, stream>>>(
          L.gate.ptr, L.gate.expert_bytes, L.up.ptr, L.up.expert_bytes, d_e8p_h2,
          d_n_unique, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
          K_exp, inter, hidden, d_x_f32, d_x_rot_h, d_act_f32, smask, min_cnt, d_unsafe_excess);
    } else if (g1b && !u1b) {
      k_mix1_moe_gu_tc_prefill<true, false, W, AK><<<grid, 256, 0, stream>>>(
          L.gate.ptr, L.gate.expert_bytes, L.up.ptr, L.up.expert_bytes, d_e8p_h2,
          d_n_unique, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
          K_exp, inter, hidden, d_x_f32, d_x_rot_h, d_act_f32, smask, min_cnt, d_unsafe_excess);
    } else if (!g1b && u1b) {
      k_mix1_moe_gu_tc_prefill<false, true, W, AK><<<grid, 256, 0, stream>>>(
          L.gate.ptr, L.gate.expert_bytes, L.up.ptr, L.up.expert_bytes, d_e8p_h2,
          d_n_unique, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
          K_exp, inter, hidden, d_x_f32, d_x_rot_h, d_act_f32, smask, min_cnt, d_unsafe_excess);
    } else {
      k_mix1_moe_gu_tc_prefill<true, true, W, AK><<<grid, 256, 0, stream>>>(
          L.gate.ptr, L.gate.expert_bytes, L.up.ptr, L.up.expert_bytes, d_e8p_h2,
          d_n_unique, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
          K_exp, inter, hidden, d_x_f32, d_x_rot_h, d_act_f32, smask, min_cnt, d_unsafe_excess);
    }
  };
  if (act_kind == MIX1_ACT_INKLING2_SOFTCAP) {
    if (use_wide) launch(std::true_type{},  std::integral_constant<Mix1ActKind, MIX1_ACT_INKLING2_SOFTCAP>{});
    else          launch(std::false_type{}, std::integral_constant<Mix1ActKind, MIX1_ACT_INKLING2_SOFTCAP>{});
  } else {
    if (use_wide) launch(std::true_type{},  std::integral_constant<Mix1ActKind, MIX1_ACT_SWIGLU>{});
    else          launch(std::false_type{}, std::integral_constant<Mix1ActKind, MIX1_ACT_SWIGLU>{});
  }
}

static inline void dispatch_mix1_moe_down_tc_prefill(
    const Mix1LayerDesc& L,
    const uint4* d_e8p_h2,
    const Mix1SignMask4& smask,
    const int32_t* d_n_unique,
    int32_t max_groups,
    const int32_t* d_grp_eid,
    const int32_t* d_grp_off,
    const int32_t* d_grp_cnt,
    const int32_t* d_sorted_entry,
    int32_t M,
    int32_t K_exp,
    const float* d_act_f32,
    __half* d_act_rot_h,
    float* d_moe_down_tmp,
    const float* d_sel_weights,
    float* d_moe_out_acc,
    cudaStream_t stream,
    bool prerotate_act = true,
    int32_t min_cnt = 1,
    int32_t wide_m_mode = -1,
    const int32_t* d_prerot_gate_nu = nullptr) {
  const int32_t hidden = L.down.rows;
  const int32_t inter  = L.down.cols;
  if (d_act_rot_h != nullptr && prerotate_act) {
    dispatch_mix1_fwht128_f32_to_f16(d_act_f32, d_act_rot_h, M * K_exp, inter, smask, stream, d_prerot_gate_nu);
  }
  const bool use_wide = (wide_m_mode >= 0) ? (wide_m_mode != 0)
                                           : (static_cast<int64_t>(M) * K_exp >= 36LL * std::max<int32_t>(1, max_groups));
  const bool d1b = (L.down.fmt == MIX1_FMT_E8P1B_3125);
  auto launch = [&](auto wide_tag) {
    constexpr bool W = decltype(wide_tag)::value;
    constexpr int BN = W ? 64 : 128;
    const dim3 grid((hidden + BN - 1) / BN, max_groups);
    if (d1b) {
      k_mix1_moe_down_tc_prefill<true, W><<<grid, 256, 0, stream>>>(
          L.down.ptr, L.down.expert_bytes, d_e8p_h2,
          d_n_unique, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
          hidden, inter, d_act_f32, d_act_rot_h, d_moe_down_tmp,
          d_sel_weights, K_exp, d_moe_out_acc, smask, min_cnt);
    } else {
      k_mix1_moe_down_tc_prefill<false, W><<<grid, 256, 0, stream>>>(
          L.down.ptr, L.down.expert_bytes, d_e8p_h2,
          d_n_unique, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
          hidden, inter, d_act_f32, d_act_rot_h, d_moe_down_tmp,
          d_sel_weights, K_exp, d_moe_out_acc, smask, min_cnt);
    }
  };
  if (use_wide) launch(std::true_type{});
  else          launch(std::false_type{});
}

// Empirically calibrated GB10 grouped entry point (100% CUDA-Graph safe, 0 host sync):
//   - Automatically chooses Static Scalar, Static TC, Hybrid (GU=Scalar + Down=TC), or
//     1-warp On-Device Dynamic Dispatch (`d_dyn_nu4 != nullptr`) based on GB10 crossover data.
//   - Automatically uses faster in-CTA FWHT128 for M < prerot_min_m (M <= 48) and pre-rotated
//     FWHT128 for M >= prerot_min_m (M >= 64) when `d_rot_scratch_h != nullptr`.
//   - Backwards-compatible with legacy callers (passing `tc_min_avg_cnt >= 100000` forces Scalar).
static inline Mix1DispatchMode dispatch_mix1_moe_grouped_auto(
    const Mix1LayerDesc& L,
    const uint4* d_e8p_h2,
    const Mix1SignMask4& smask,
    const int32_t* d_n_unique,
    int32_t max_groups,
    const int32_t* d_grp_eid,
    const int32_t* d_grp_off,
    const int32_t* d_grp_cnt,
    const int32_t* d_sorted_entry,
    int32_t M,
    int32_t K_exp,
    const float* d_x_f32,
    __half* d_rot_scratch_h,
    float* d_act_f32,
    const float* d_sel_weights,
    float* d_moe_out_acc,
    cudaStream_t stream,
    int32_t tc_min_avg_cnt = -1,
    int32_t* d_dyn_nu4 = nullptr,
    float k_eff_ratio = 1.0f,
    bool union_cap_active = false,
    const Mix1TcCrossoverConfig* cfg_override = nullptr,
    Mix1ActKind act_kind = MIX1_ACT_SWIGLU,
    float* d_unsafe_excess = nullptr) {
  Mix1TcCrossoverConfig cfg = (cfg_override != nullptr) ? *cfg_override : get_mix1_tc_crossover_config();
  if (tc_min_avg_cnt >= 100000) {
    cfg.disabled = true;
  } else if (tc_min_avg_cnt > 0 && !cfg.min_avg_from_env && cfg_override == nullptr && tc_min_avg_cnt != 4) {
    cfg.min_avg_cnt_gu   = static_cast<float>(tc_min_avg_cnt);
    cfg.min_avg_cnt_down = std::min<float>(cfg.min_avg_cnt_gu, cfg.min_avg_cnt_down);
  }

  const Mix1DispatchMode mode = select_mix1_dispatch_mode(
      M, K_exp, max_groups, d_dyn_nu4 != nullptr, cfg, k_eff_ratio, union_cap_active);
  __half* rot_ptr = (d_rot_scratch_h != nullptr && M >= cfg.prerot_min_m) ? d_rot_scratch_h : nullptr;
  const bool do_prerot = (rot_ptr != nullptr);

  if (mode == Mix1DispatchMode::TcOnly) {
    dispatch_mix1_moe_gu_tc_prefill(
        L, d_e8p_h2, smask, d_n_unique, max_groups, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
        M, K_exp, d_x_f32, rot_ptr, d_act_f32, stream, /*prerotate_x=*/do_prerot, /*min_cnt=*/1,
        /*wide_m_mode=*/-1, /*d_prerot_gate_nu=*/nullptr, act_kind, d_unsafe_excess);
    dispatch_mix1_moe_down_tc_prefill(
        L, d_e8p_h2, smask, d_n_unique, max_groups, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
        M, K_exp, d_act_f32, rot_ptr, nullptr, d_sel_weights, d_moe_out_acc, stream,
        /*prerotate_act=*/do_prerot, /*min_cnt=*/1);
  } else if (mode == Mix1DispatchMode::HybridGuScDnTc) {
    dispatch_mix1_moe_gate_up_grouped(
        L, d_e8p_h2, smask, d_n_unique, max_groups, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
        K_exp, d_x_f32, nullptr, d_act_f32, stream, act_kind, d_unsafe_excess);
    dispatch_mix1_moe_down_tc_prefill(
        L, d_e8p_h2, smask, d_n_unique, max_groups, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
        M, K_exp, d_act_f32, rot_ptr, nullptr, d_sel_weights, d_moe_out_acc, stream,
        /*prerotate_act=*/do_prerot, /*min_cnt=*/1);
  } else if (mode == Mix1DispatchMode::DeviceDynamic) {
    const int32_t gu_x10 = std::max<int32_t>(1, static_cast<int32_t>(std::lround(cfg.min_avg_cnt_gu * 10.0f)));
    const int32_t dn_x10 = std::max<int32_t>(1, static_cast<int32_t>(std::lround(cfg.min_avg_cnt_down * 10.0f)));
    k_mix1_dynamic_dispatch_nu<<<1, 32, 0, stream>>>(d_n_unique, d_grp_cnt, gu_x10, dn_x10, d_dyn_nu4);
    dispatch_mix1_moe_gu_tc_prefill(
        L, d_e8p_h2, smask, d_dyn_nu4 + 0, max_groups, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
        M, K_exp, d_x_f32, rot_ptr, d_act_f32, stream, /*prerotate_x=*/do_prerot, /*min_cnt=*/1,
        /*wide_m_mode=*/-1, /*d_prerot_gate_nu=*/d_dyn_nu4 + 0, act_kind, d_unsafe_excess);
    dispatch_mix1_moe_gate_up_grouped(
        L, d_e8p_h2, smask, d_dyn_nu4 + 1, max_groups, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
        K_exp, d_x_f32, nullptr, d_act_f32, stream, act_kind, d_unsafe_excess);
    dispatch_mix1_moe_down_tc_prefill(
        L, d_e8p_h2, smask, d_dyn_nu4 + 2, max_groups, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
        M, K_exp, d_act_f32, rot_ptr, nullptr, d_sel_weights, d_moe_out_acc, stream,
        /*prerotate_act=*/do_prerot, /*min_cnt=*/1, /*wide_m_mode=*/-1, /*d_prerot_gate_nu=*/d_dyn_nu4 + 2);
    dispatch_mix1_moe_down_grouped(
        L, d_e8p_h2, smask, d_dyn_nu4 + 3, max_groups, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
        K_exp, d_act_f32, nullptr, d_sel_weights, d_moe_out_acc, stream);
  } else {
    dispatch_mix1_moe_gate_up_grouped(
        L, d_e8p_h2, smask, d_n_unique, max_groups, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
        K_exp, d_x_f32, nullptr, d_act_f32, stream, act_kind, d_unsafe_excess);
    dispatch_mix1_moe_down_grouped(
        L, d_e8p_h2, smask, d_n_unique, max_groups, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
        K_exp, d_act_f32, nullptr, d_sel_weights, d_moe_out_acc, stream);
  }
  return mode;
}

// Convenience wrapper taking `Mix1TcPrefillWorkspace&` directly (preferred for strata_qwen38_flash.cu).
static inline Mix1DispatchMode dispatch_mix1_moe_grouped_dynamic(
    const Mix1LayerDesc& L,
    const uint4* d_e8p_h2,
    const Mix1SignMask4& smask,
    const int32_t* d_n_unique,
    int32_t max_groups,
    const int32_t* d_grp_eid,
    const int32_t* d_grp_off,
    const int32_t* d_grp_cnt,
    const int32_t* d_sorted_entry,
    int32_t M,
    int32_t K_exp,
    const float* d_x_f32,
    Mix1TcPrefillWorkspace& ws,
    float* d_act_f32,
    const float* d_sel_weights,
    float* d_moe_out_acc,
    cudaStream_t stream,
    float k_eff_ratio = 1.0f,
    bool union_cap_active = false,
    Mix1ActKind act_kind = MIX1_ACT_SWIGLU,
    float* d_unsafe_excess = nullptr) {
  const size_t rot_need = std::max<size_t>(
      static_cast<size_t>(M) * static_cast<size_t>(L.gate.cols),
      static_cast<size_t>(M) * static_cast<size_t>(K_exp) * static_cast<size_t>(L.down.cols));
  __half* rot_h = (ws.d_rot_buf != nullptr && rot_need <= ws.cap_elems) ? ws.d_rot_buf : nullptr;
  return dispatch_mix1_moe_grouped_auto(
      L, d_e8p_h2, smask, d_n_unique, max_groups, d_grp_eid, d_grp_off, d_grp_cnt, d_sorted_entry,
      M, K_exp, d_x_f32, rot_h, d_act_f32, d_sel_weights, d_moe_out_acc, stream,
      /*tc_min_avg_cnt=*/-1, ws.d_dyn_nu4, k_eff_ratio, union_cap_active,
      /*cfg_override=*/nullptr, act_kind, d_unsafe_excess);
}

} // namespace mix1
} // namespace strata

#endif // STRATA_GPU
