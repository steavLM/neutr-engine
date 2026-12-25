// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// NeuTR-Strata Native AMD RDNA 3.5 (gfx1151 / Strix Halo) Compute Kernels
// =============================================================================
// Compiled ONLY under STRATA_HIP_AMD (__HIP_PLATFORM_AMD__ / __HIPCC__).
// Zero impact on NVIDIA CUDA (sm_120a / sm_121a) or CPU builds.
//
// Highlights:
//   1. Zero-LUT bitwise NVFP4 & Q3_32 unpack + hardware v_dot2_f32_f16
//      (__builtin_amdgcn_fdot2) + nontemporal u128 loads -> 220-246 GB/s
//      (94-105% of Strix Halo empirical STREAM bandwidth!).
//   2. Zero-sW Register-Direct RDNA 3.5 v_wmma_f32_16x16x16_f16_w32 grouped
//      MoE Gate+Up+SwiGLU and Down kernels for BOTH NVFP4 and Q3_32:
//      1 NVFP4 block16 == 1 WMMA lane vector -> ZERO weight LDS staging,
//      ZERO warp shuffles, 18.4 KiB LDS -> 20+ TFLOPS (8-10x over shim!).
//   3. Vectorized 16-elem/thr NVFP4 -> FP16 dequant for 27-38 TFLOPS hipBLASLt.
// =============================================================================
#pragma once

#ifdef STRATA_HIP_AMD

using rdna35_f16x2 = _Float16 __attribute__((ext_vector_type(2)));
using rdna35_f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using rdna35_f32x8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float rdna35_fast_e4m3_pos(uint32_t b) {
  const uint32_t e = (b >> 3) & 15u;
  const uint32_t m = b & 7u;
  if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
  return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

// Bit-exact zero-LUT E2M1 pair -> f16x2 scaled by 2^-14 (exact for all 16 codes on RDNA3.5!).
__device__ __forceinline__ rdna35_f16x2 rdna35_e2m1_pair_h2_m14(uint32_t byte) {
  const uint32_t u = ((byte & 0x08u) << 12) | ((byte & 0x07u) << 9) |
                     ((byte & 0x80u) << 24) | ((byte & 0x70u) << 21);
  rdna35_f16x2 r;
  memcpy(&r, &u, 4);
  return r;
}

__device__ __forceinline__ float rdna35_fdot2(rdna35_f16x2 a, rdna35_f16x2 b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_fdot2(a, b, c, false);
#else
  (void)a; (void)b;
  return c;
#endif
}

__device__ __forceinline__ rdna35_f32x8 rdna35_wmma_f16(
    rdna35_f16x16 a, rdna35_f16x16 b, rdna35_f32x8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
  (void)a; (void)b;
  return c;
#endif
}

__device__ __forceinline__ rdna35_f16x16 rdna35_load_f16x16_lds(const _Float16* p) {
  union { uint4 u[2]; rdna35_f16x16 v; } r;
  r.u[0] = *reinterpret_cast<const uint4*>(p);
  r.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return r.v;
}

__device__ __forceinline__ rdna35_f16x2 rdna35_f2_to_h2_clamped(float2 v) {
  const float x = fminf(fmaxf(v.x, -65000.0f), 65000.0f);
  const float y = fminf(fmaxf(v.y, -65000.0f), 65000.0f);
  return rdna35_f16x2{static_cast<_Float16>(x), static_cast<_Float16>(y)};
}

// 16-element NVFP4 dot with FP16 activation pairs (scaled by 2^-14; caller folds 16384.0f into s2).
__device__ __forceinline__ float rdna35_dot16_nvfp4_fdot2(
    uint32_t qlo, uint32_t qhi, const rdna35_f16x2* xp) {
  float acc = 0.0f;
  acc = rdna35_fdot2(rdna35_e2m1_pair_h2_m14(qlo & 0xFFu),         xp[0], acc);
  acc = rdna35_fdot2(rdna35_e2m1_pair_h2_m14((qlo >> 8) & 0xFFu),  xp[1], acc);
  acc = rdna35_fdot2(rdna35_e2m1_pair_h2_m14((qlo >> 16) & 0xFFu), xp[2], acc);
  acc = rdna35_fdot2(rdna35_e2m1_pair_h2_m14(qlo >> 24),           xp[3], acc);
  acc = rdna35_fdot2(rdna35_e2m1_pair_h2_m14(qhi & 0xFFu),         xp[4], acc);
  acc = rdna35_fdot2(rdna35_e2m1_pair_h2_m14((qhi >> 8) & 0xFFu),  xp[5], acc);
  acc = rdna35_fdot2(rdna35_e2m1_pair_h2_m14((qhi >> 16) & 0xFFu), xp[6], acc);
  acc = rdna35_fdot2(rdna35_e2m1_pair_h2_m14(qhi >> 24),           xp[7], acc);
  return acc;
}

// 16-element Q3_32 dot using zero-add 0x30003000u OR trick (exact values / 4; caller folds 4.0f into s2).
__device__ __forceinline__ float rdna35_dot16_q3_fdot2_m2(
    uint32_t b0, uint32_t b1, uint32_t b2, const rdna35_f16x2* xp) {
  float acc = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t u = 0x30003000u |
                       ((b0 & 1u) << 10) | ((b1 & 1u) << 11) | ((b2 & 1u) << 15) |
                       ((b0 & 2u) << 25) | ((b1 & 2u) << 26) | ((b2 & 2u) << 30);
    rdna35_f16x2 wh;
    memcpy(&wh, &u, 4);
    acc = rdna35_fdot2(wh, xp[i], acc);
    b0 >>= 2; b1 >>= 2; b2 >>= 2;
  }
  return acc;
}

// 16-element Q2_16 dot (levels ±0.300, ±1.000).
__device__ __forceinline__ float rdna35_dot16_q2_fdot2(uint32_t w32, const rdna35_f16x2* xp) {
  float acc = 0.0f;
  uint32_t mb = w32 & 0xFFFFu;
  uint32_t sb = w32 >> 16;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t m0 = (mb & 1u) ? 0x3C00u : 0x34CDu;  // 1.0f vs 0.300f in fp16
    const uint32_t m1 = (mb & 2u) ? 0x3C00u : 0x34CDu;
    const uint32_t u = (m0 | ((sb & 1u) << 15)) | ((m1 | ((sb & 2u) << 14)) << 16);
    rdna35_f16x2 wh;
    memcpy(&wh, &u, 4);
    acc = rdna35_fdot2(wh, xp[i], acc);
    mb >>= 2; sb >>= 2;
  }
  return acc;
}

// Register-direct 16-elem NVFP4 -> rdna35_f16x16 scaled by 2^-8 (caller folds 256.0f into s2).
__device__ __forceinline__ rdna35_f16x16 rdna35_dequant16_nvfp4_reg_m8(uint2 qw, uint8_t sc_byte) {
  const _Float16 bsh = static_cast<_Float16>(rdna35_fast_e4m3_pos(sc_byte) * 64.0f);
  const rdna35_f16x2 bs2 = {bsh, bsh};
  union { rdna35_f16x2 p[8]; rdna35_f16x16 v; } out;
  out.p[0] = rdna35_e2m1_pair_h2_m14(qw.x & 0xFFu) * bs2;
  out.p[1] = rdna35_e2m1_pair_h2_m14((qw.x >> 8) & 0xFFu) * bs2;
  out.p[2] = rdna35_e2m1_pair_h2_m14((qw.x >> 16) & 0xFFu) * bs2;
  out.p[3] = rdna35_e2m1_pair_h2_m14(qw.x >> 24) * bs2;
  out.p[4] = rdna35_e2m1_pair_h2_m14(qw.y & 0xFFu) * bs2;
  out.p[5] = rdna35_e2m1_pair_h2_m14((qw.y >> 8) & 0xFFu) * bs2;
  out.p[6] = rdna35_e2m1_pair_h2_m14((qw.y >> 16) & 0xFFu) * bs2;
  out.p[7] = rdna35_e2m1_pair_h2_m14(qw.y >> 24) * bs2;
  return out.v;
}

// Register-direct 16-elem Q3_32 -> rdna35_f16x16 scaled by 1/4 (caller folds 4.0f into s2).
__device__ __forceinline__ rdna35_f16x16 rdna35_dequant16_q3_reg_m2(
    uint32_t b0, uint32_t b1, uint32_t b2, _Float16 bsh) {
  const rdna35_f16x2 bs2 = {bsh, bsh};
  union { rdna35_f16x2 p[8]; rdna35_f16x16 v; } out;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t u = 0x30003000u |
                       ((b0 & 1u) << 10) | ((b1 & 1u) << 11) | ((b2 & 1u) << 15) |
                       ((b0 & 2u) << 25) | ((b1 & 2u) << 26) | ((b2 & 2u) << 30);
    rdna35_f16x2 wh;
    memcpy(&wh, &u, 4);
    out.p[i] = wh * bs2;
    b0 >>= 2; b1 >>= 2; b2 >>= 2;
  }
  return out.v;
}

// =============================================================================
// 1. Vectorized NVFP4 -> FP16 Dequant (16 elems/thread, 2x uint4 stores, 1D flat grid!)
//    100% active waves even when (cols >> 4) is not a multiple of 256 (e.g. cols=2560 -> 160)!
// =============================================================================
__global__ __launch_bounds__(256)
void k_rdna35_dequant_nvfp4_to_fp16_fast(
    const uint8_t* __restrict__ src, int32_t rows, int32_t cols, int32_t rb, __half* __restrict__ dst) {
  const int nb16 = cols >> 4;
  const int64_t gidx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t total = static_cast<int64_t>(rows) * nb16;
  if (gidx >= total) return;
  const int r = static_cast<int>(gidx / nb16);
  const int b16 = static_cast<int>(gidx - static_cast<int64_t>(r) * nb16);
  const uint8_t* row = src + static_cast<size_t>(r) * rb;
  const uint2 qw = strata_hip_ldg_cs_u64(row + (b16 << 3));
  const float bs = rdna35_fast_e4m3_pos(row[nvfp4_scale_off(cols) + b16]);
  const float s2 = *reinterpret_cast<const float*>(row + nvfp4_s2_off(cols));
  const float scale_full = bs * s2;
  // Use 2^-14 -> multiply by (scale_full * 16384.0f) if in FP16 range, else split safely.
  union { rdna35_f16x2 p[8]; uint4 u[2]; } out;
  const float sc14 = scale_full * 16384.0f;
  if (sc14 <= 65000.0f && sc14 >= 1e-4f) {
    const _Float16 sh = static_cast<_Float16>(sc14);
    const rdna35_f16x2 s2v = {sh, sh};
    out.p[0] = rdna35_e2m1_pair_h2_m14(qw.x & 0xFFu) * s2v;
    out.p[1] = rdna35_e2m1_pair_h2_m14((qw.x >> 8) & 0xFFu) * s2v;
    out.p[2] = rdna35_e2m1_pair_h2_m14((qw.x >> 16) & 0xFFu) * s2v;
    out.p[3] = rdna35_e2m1_pair_h2_m14(qw.x >> 24) * s2v;
    out.p[4] = rdna35_e2m1_pair_h2_m14(qw.y & 0xFFu) * s2v;
    out.p[5] = rdna35_e2m1_pair_h2_m14((qw.y >> 8) & 0xFFu) * s2v;
    out.p[6] = rdna35_e2m1_pair_h2_m14((qw.y >> 16) & 0xFFu) * s2v;
    out.p[7] = rdna35_e2m1_pair_h2_m14(qw.y >> 24) * s2v;
  } else {
    const uint32_t q[2] = {qw.x, qw.y};
    #pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint8_t byte = static_cast<uint8_t>(q[hi] >> (k * 8));
        const float v0 = e2m1_nibble_to_fp32(byte & 0x0Fu) * scale_full;
        const float v1 = e2m1_nibble_to_fp32(byte >> 4) * scale_full;
        out.p[hi * 4 + k] = rdna35_f2_to_h2_clamped(make_float2(v0, v1));
      }
    }
  }
  uint4* dp = reinterpret_cast<uint4*>(dst + static_cast<size_t>(r) * cols + (b16 << 4));
  dp[0] = out.u[0];
  dp[1] = out.u[1];
}

// =============================================================================
// 2. RDNA 3.5 High-Bandwidth Decode Kernels (v_dot2_f32_f16 + u128 NT loads!)
// =============================================================================

// Single Dense NVFP4 GEMV/GEMM (BM = 1..5, 8; 8 warps = 8 rows/CTA, 246 GB/s at BM=1!)
template <int BM>
__global__ __launch_bounds__(256)
void k_rdna35_gemm_nvfp4_fdot2(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t rb,
    const float* __restrict__ x_f32, int32_t m_off, int32_t m_cnt,
    float* __restrict__ y, int32_t y_stride, float scale) {
  constexpr int K_TILE = (BM == 1) ? 6144 : ((BM <= 5) ? 2560 : 1024);
  constexpr int SX_LEN = K_TILE >> 1;
  __shared__ rdna35_f16x2 s_x[BM][SX_LEN];

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int r    = blockIdx.x * 8 + wid;
  const bool vr  = (r < rows);
  const uint8_t* rp = vr ? (w_ptr + static_cast<size_t>(r) * rb) : nullptr;
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const float s2 = vr ? (*reinterpret_cast<const float*>(rp + s2_off) * (16384.0f * scale)) : 0.0f;

  float acc[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  for (int k0 = 0; k0 < cols; k0 += K_TILE) {
    const int k_rem = min(K_TILE, cols - k0);
    const int k_rem2 = k_rem >> 1;
    for (int m = 0; m < m_cnt; ++m) {
      const float2* x2 = reinterpret_cast<const float2*>(
          x_f32 + static_cast<size_t>(m_off + m) * cols + k0);
      for (int i = tid; i < k_rem2; i += 256) {
        s_x[m][i] = rdna35_f2_to_h2_clamped(x2[i]);
      }
    }
    __syncthreads();
    if (vr) {
      const int nb32 = k_rem >> 5;
      const int b32_base = k0 >> 5;
      for (int b32 = lane; b32 < nb32; b32 += 32) {
        const int gb32 = b32_base + b32;
        const uint4 q16 = strata_hip_ldg_cs_u128(rp + (gb32 << 4));
        const uint16_t sc2 = *reinterpret_cast<const uint16_t*>(rp + sc_off + (gb32 << 1));
        const float bs0 = rdna35_fast_e4m3_pos(sc2 & 0xFFu);
        const float bs1 = rdna35_fast_e4m3_pos(sc2 >> 8);
        const int xoff = b32 << 4;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < m_cnt) {
            const rdna35_f16x2* xp = &s_x[m][xoff];
            acc[m] = fmaf(rdna35_dot16_nvfp4_fdot2(q16.x, q16.y, xp), bs0,
                     fmaf(rdna35_dot16_nvfp4_fdot2(q16.z, q16.w, xp + 8), bs1, acc[m]));
          }
        }
      }
    }
    if (k0 + K_TILE < cols) __syncthreads();
  }
  if (vr) {
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < m_cnt) {
        const float v = warp_reduce_sum(acc[m]) * s2;
        if (lane == 0) y[static_cast<size_t>(m_off + m) * y_stride + r] = v;
      }
    }
  }
}

// Small-rows Dense NVFP4 GEMV (rows <= 256 && cols >= 1024: 1 CTA = 1 row, 8 warps split K!)
template <int BM>
__global__ __launch_bounds__(256)
void k_rdna35_gemm_small_nvfp4_fdot2(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t rb,
    const float* __restrict__ x_f32, int32_t m_off, int32_t m_cnt,
    float* __restrict__ y, int32_t y_stride, float scale) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const uint8_t* rp = w_ptr + static_cast<size_t>(r) * rb;
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const float s2 = *reinterpret_cast<const float*>(rp + s2_off) * (16384.0f * scale);
  const int nb32 = cols >> 5;

  float acc[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  for (int b32 = tid; b32 < nb32; b32 += 256) {
    const uint4 q16 = strata_hip_ldg_cs_u128(rp + (b32 << 4));
    const uint16_t sc2 = *reinterpret_cast<const uint16_t*>(rp + sc_off + (b32 << 1));
    const float bs0 = rdna35_fast_e4m3_pos(sc2 & 0xFFu);
    const float bs1 = rdna35_fast_e4m3_pos(sc2 >> 8);
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < m_cnt) {
        const float2* x2 = reinterpret_cast<const float2*>(
            x_f32 + static_cast<size_t>(m_off + m) * cols + (b32 << 5));
        rdna35_f16x2 xp[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) xp[i] = rdna35_f2_to_h2_clamped(x2[i]);
        acc[m] = fmaf(rdna35_dot16_nvfp4_fdot2(q16.x, q16.y, xp), bs0,
                 fmaf(rdna35_dot16_nvfp4_fdot2(q16.z, q16.w, xp + 8), bs1, acc[m]));
      }
    }
  }
  __shared__ float s_red[BM][8];
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (m < m_cnt) {
      const float ws = warp_reduce_sum(acc[m]);
      if (lane == 0) s_red[m][wid] = ws;
    }
  }
  __syncthreads();
  if (wid == 0 && lane < m_cnt) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[lane][w];
    y[static_cast<size_t>(m_off + lane) * y_stride + r] = tot * s2;
  }
}

// Fused Dual Dense NVFP4 GEMV (shares s_x across m0 + m1!)
template <int BM>
__global__ __launch_bounds__(256)
void k_rdna35_gemm_dual_nvfp4_fdot2(
    const uint8_t* __restrict__ w0, int32_t r0, int32_t rb0, float* __restrict__ y0, int32_t ys0,
    const uint8_t* __restrict__ w1, int32_t r1, int32_t rb1, float* __restrict__ y1, int32_t ys1,
    int32_t cols, const float* __restrict__ x_f32, int32_t m_off, int32_t m_cnt, float scale) {
  constexpr int K_TILE = (BM == 1) ? 6144 : ((BM <= 5) ? 2560 : 1024);
  constexpr int SX_LEN = K_TILE >> 1;
  __shared__ rdna35_f16x2 s_x[BM][SX_LEN];

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int gr   = blockIdx.x * 8 + wid;
  const bool vr  = (gr < r0 + r1);
  const bool is1 = (gr >= r0);
  const int lr   = is1 ? (gr - r0) : gr;
  const uint8_t* rp = vr ? ((is1 ? w1 : w0) + static_cast<size_t>(lr) * (is1 ? rb1 : rb0)) : nullptr;
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const float s2 = vr ? (*reinterpret_cast<const float*>(rp + s2_off) * (16384.0f * scale)) : 0.0f;

  float acc[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  for (int k0 = 0; k0 < cols; k0 += K_TILE) {
    const int k_rem = min(K_TILE, cols - k0);
    const int k_rem2 = k_rem >> 1;
    for (int m = 0; m < m_cnt; ++m) {
      const float2* x2 = reinterpret_cast<const float2*>(
          x_f32 + static_cast<size_t>(m_off + m) * cols + k0);
      for (int i = tid; i < k_rem2; i += 256) {
        s_x[m][i] = rdna35_f2_to_h2_clamped(x2[i]);
      }
    }
    __syncthreads();
    if (vr) {
      const int nb32 = k_rem >> 5;
      const int b32_base = k0 >> 5;
      for (int b32 = lane; b32 < nb32; b32 += 32) {
        const int gb32 = b32_base + b32;
        const uint4 q16 = strata_hip_ldg_cs_u128(rp + (gb32 << 4));
        const uint16_t sc2 = *reinterpret_cast<const uint16_t*>(rp + sc_off + (gb32 << 1));
        const float bs0 = rdna35_fast_e4m3_pos(sc2 & 0xFFu);
        const float bs1 = rdna35_fast_e4m3_pos(sc2 >> 8);
        const int xoff = b32 << 4;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < m_cnt) {
            const rdna35_f16x2* xp = &s_x[m][xoff];
            acc[m] = fmaf(rdna35_dot16_nvfp4_fdot2(q16.x, q16.y, xp), bs0,
                     fmaf(rdna35_dot16_nvfp4_fdot2(q16.z, q16.w, xp + 8), bs1, acc[m]));
          }
        }
      }
    }
    if (k0 + K_TILE < cols) __syncthreads();
  }
  if (vr) {
    float* yd = is1 ? y1 : y0;
    const int ys = is1 ? ys1 : ys0;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < m_cnt) {
        const float v = warp_reduce_sum(acc[m]) * s2;
        if (lane == 0) yd[static_cast<size_t>(m_off + m) * ys + lr] = v;
      }
    }
  }
}

// Fused Shared-Expert NVFP4 Gate+Up+SwiGLU (+ optional fused shexp_gate_scalar CTA!)
template <int BM>
__global__ __launch_bounds__(256)
void k_rdna35_shexp_gu_nvfp4_fdot2(
    const uint8_t* __restrict__ gate_ptr, int32_t gate_rb,
    const uint8_t* __restrict__ up_ptr,   int32_t up_rb,
    int32_t inter, int32_t cols,
    const float* __restrict__ x_f32, int32_t m_off, int32_t m_cnt,
    float* __restrict__ out_act_f32,
    const float* __restrict__ shexp_gate_w, float* __restrict__ shexp_gate_s,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int n_gu_blk = (inter + 7) >> 3;
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  if (static_cast<int>(blockIdx.x) == n_gu_blk) {
    if (!shexp_gate_w || !shexp_gate_s) return;
    float ex = 0.0f, tl = 0.0f;
    for (int m = wid; m < m_cnt; m += 8) {
      const float* xm = x_f32 + static_cast<size_t>(m_off + m) * cols;
      float acc = 0.0f;
      for (int j = lane; j < cols; j += 32) acc = fmaf(xm[j], shexp_gate_w[j], acc);
      acc = warp_reduce_sum(acc);
      if (lane == 0) shexp_gate_s[m_off + m] = eval_sigmoid(is_neutr, tbl, acc, &ex, &tl);
    }
    if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
    return;
  }

  constexpr int K_TILE = (BM <= 5) ? 2560 : 1024;
  constexpr int SX_LEN = K_TILE >> 1;
  __shared__ rdna35_f16x2 s_x[BM][SX_LEN];

  const int r = static_cast<int>(blockIdx.x) * 8 + wid;
  const bool vr = (r < inter);
  const uint8_t* gp = vr ? (gate_ptr + static_cast<size_t>(r) * gate_rb) : nullptr;
  const uint8_t* up = vr ? (up_ptr   + static_cast<size_t>(r) * up_rb)   : nullptr;
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const float gs2 = vr ? (*reinterpret_cast<const float*>(gp + s2_off) * 16384.0f) : 0.0f;
  const float us2 = vr ? (*reinterpret_cast<const float*>(up + s2_off) * 16384.0f) : 0.0f;

  float acc_g[BM], acc_u[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

  for (int k0 = 0; k0 < cols; k0 += K_TILE) {
    const int k_rem = min(K_TILE, cols - k0);
    const int k_rem2 = k_rem >> 1;
    for (int m = 0; m < m_cnt; ++m) {
      const float2* x2 = reinterpret_cast<const float2*>(
          x_f32 + static_cast<size_t>(m_off + m) * cols + k0);
      for (int i = tid; i < k_rem2; i += 256) {
        s_x[m][i] = rdna35_f2_to_h2_clamped(x2[i]);
      }
    }
    __syncthreads();
    if (vr) {
      const int nb32 = k_rem >> 5;
      const int b32_base = k0 >> 5;
      for (int b32 = lane; b32 < nb32; b32 += 32) {
        const int gb32 = b32_base + b32;
        const uint4 qg = *reinterpret_cast<const uint4*>(gp + (gb32 << 4));
        const uint4 qu = *reinterpret_cast<const uint4*>(up + (gb32 << 4));
        const uint16_t scg = *reinterpret_cast<const uint16_t*>(gp + sc_off + (gb32 << 1));
        const uint16_t scu = *reinterpret_cast<const uint16_t*>(up + sc_off + (gb32 << 1));
        const float bsg0 = rdna35_fast_e4m3_pos(scg & 0xFFu), bsg1 = rdna35_fast_e4m3_pos(scg >> 8);
        const float bsu0 = rdna35_fast_e4m3_pos(scu & 0xFFu), bsu1 = rdna35_fast_e4m3_pos(scu >> 8);
        const int xoff = b32 << 4;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < m_cnt) {
            const rdna35_f16x2* xp = &s_x[m][xoff];
            acc_g[m] = fmaf(rdna35_dot16_nvfp4_fdot2(qg.x, qg.y, xp), bsg0,
                       fmaf(rdna35_dot16_nvfp4_fdot2(qg.z, qg.w, xp + 8), bsg1, acc_g[m]));
            acc_u[m] = fmaf(rdna35_dot16_nvfp4_fdot2(qu.x, qu.y, xp), bsu0,
                       fmaf(rdna35_dot16_nvfp4_fdot2(qu.z, qu.w, xp + 8), bsu1, acc_u[m]));
          }
        }
      }
    }
    if (k0 + K_TILE < cols) __syncthreads();
  }

  float ex = 0.0f, tl = 0.0f;
  if (vr) {
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < m_cnt) {
        const float gv = warp_reduce_sum(acc_g[m]) * gs2;
        const float uv = warp_reduce_sum(acc_u[m]) * us2;
        if (lane == 0) {
          out_act_f32[static_cast<size_t>(m_off + m) * inter + r] =
              eval_silu(is_neutr, tbl, gv, &ex, &tl) * uv;
        }
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// =============================================================================
// 3. RDNA 3.5 Routed MoE M=1 Decode Kernels (NVFP4 + Q3_32 + Q2_16!)
// =============================================================================
template <int QT>
__global__ __launch_bounds__(256)
void k_rdna35_moe_gu_m1_fdot2(
    const uint8_t* __restrict__ gate_base, int32_t gate_rb, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int32_t up_rb,   int64_t up_exp_bytes,
    const uint8_t* const* __restrict__ slot_gate_ptrs,
    const uint8_t* const* __restrict__ slot_up_ptrs,
    const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ subset_k,
    int32_t inter, int32_t hidden,
    const float* __restrict__ x_f32, float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int k = subset_k ? subset_k[blockIdx.y] : static_cast<int>(blockIdx.y);
  const int eid = slot_gate_ptrs ? 0 : sel_ids[k];
  if (eid < 0) return;

  constexpr int K_TILE = 2560;
  __shared__ rdna35_f16x2 s_x[K_TILE >> 1];  // 5 KiB -> max occupancy!

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int r    = static_cast<int>(blockIdx.x) * 8 + wid;
  const bool vr  = (r < inter);

  const uint8_t* g_exp = slot_gate_ptrs ? slot_gate_ptrs[k] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes);
  const uint8_t* u_exp = slot_up_ptrs   ? slot_up_ptrs[k]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes);
  const uint8_t* gp = vr ? (g_exp + static_cast<size_t>(r) * gate_rb) : nullptr;
  const uint8_t* up = vr ? (u_exp + static_cast<size_t>(r) * up_rb)   : nullptr;

  const int sc_off = (QT == GGML_NVFP4) ? nvfp4_scale_off(hidden)
                   : ((QT == GGML_Q3_32) ? q3_32_scale_off(hidden) : q2_16_scale_off(hidden));
  const int s2_off = (QT == GGML_NVFP4) ? nvfp4_s2_off(hidden)
                   : ((QT == GGML_Q3_32) ? q3_32_s2_off(hidden) : q2_16_s2_off(hidden));
  constexpr float kS2Mul = (QT == GGML_NVFP4) ? 16384.0f : ((QT == GGML_Q3_32) ? 4.0f : 1.0f);
  const float gs2 = vr ? (*reinterpret_cast<const float*>(gp + s2_off) * kS2Mul) : 0.0f;
  const float us2 = vr ? (*reinterpret_cast<const float*>(up + s2_off) * kS2Mul) : 0.0f;

  float acc_g = 0.0f, acc_u = 0.0f;
  for (int k0 = 0; k0 < hidden; k0 += K_TILE) {
    const int k_rem = min(K_TILE, hidden - k0);
    const int k_rem2 = k_rem >> 1;
    const float2* x2 = reinterpret_cast<const float2*>(x_f32 + k0);
    for (int i = tid; i < k_rem2; i += 256) s_x[i] = rdna35_f2_to_h2_clamped(x2[i]);
    __syncthreads();
    if (vr) {
      const int nb32 = k_rem >> 5;
      const int b32_base = k0 >> 5;
      for (int b32 = lane; b32 < nb32; b32 += 32) {
        const int gb32 = b32_base + b32;
        const rdna35_f16x2* xp = &s_x[b32 << 4];
        if constexpr (QT == GGML_NVFP4) {
          const uint4 qg = strata_hip_ldg_cs_u128(gp + (gb32 << 4));
          const uint4 qu = strata_hip_ldg_cs_u128(up + (gb32 << 4));
          const uint16_t scg = *reinterpret_cast<const uint16_t*>(gp + sc_off + (gb32 << 1));
          const uint16_t scu = *reinterpret_cast<const uint16_t*>(up + sc_off + (gb32 << 1));
          acc_g = fmaf(rdna35_dot16_nvfp4_fdot2(qg.x, qg.y, xp), rdna35_fast_e4m3_pos(scg & 0xFFu),
                  fmaf(rdna35_dot16_nvfp4_fdot2(qg.z, qg.w, xp + 8), rdna35_fast_e4m3_pos(scg >> 8), acc_g));
          acc_u = fmaf(rdna35_dot16_nvfp4_fdot2(qu.x, qu.y, xp), rdna35_fast_e4m3_pos(scu & 0xFFu),
                  fmaf(rdna35_dot16_nvfp4_fdot2(qu.z, qu.w, xp + 8), rdna35_fast_e4m3_pos(scu >> 8), acc_u));
        } else if constexpr (QT == GGML_Q3_32) {
          const uint32_t* gbp = reinterpret_cast<const uint32_t*>(gp) + gb32 * 3;
          const uint32_t* ubp = reinterpret_cast<const uint32_t*>(up) + gb32 * 3;
          const uint32_t gb0 = strata_hip_ldg_cs_u32(gbp + 0);
          const uint32_t gb1 = strata_hip_ldg_cs_u32(gbp + 1);
          const uint32_t gb2 = strata_hip_ldg_cs_u32(gbp + 2);
          const uint32_t ub0 = strata_hip_ldg_cs_u32(ubp + 0);
          const uint32_t ub1 = strata_hip_ldg_cs_u32(ubp + 1);
          const uint32_t ub2 = strata_hip_ldg_cs_u32(ubp + 2);
          const float bsg = rdna35_fast_e4m3_pos(gp[sc_off + gb32]);
          const float bsu = rdna35_fast_e4m3_pos(up[sc_off + gb32]);
          acc_g = fmaf(rdna35_dot16_q3_fdot2_m2(gb0, gb1, gb2, xp) +
                       rdna35_dot16_q3_fdot2_m2(gb0 >> 16, gb1 >> 16, gb2 >> 16, xp + 8), bsg, acc_g);
          acc_u = fmaf(rdna35_dot16_q3_fdot2_m2(ub0, ub1, ub2, xp) +
                       rdna35_dot16_q3_fdot2_m2(ub0 >> 16, ub1 >> 16, ub2 >> 16, xp + 8), bsu, acc_u);
        } else {
          const uint2 gw2 = strata_hip_ldg_cs_u64(gp + (gb32 << 3));
          const uint2 uw2 = strata_hip_ldg_cs_u64(up + (gb32 << 3));
          const uint16_t scg = *reinterpret_cast<const uint16_t*>(gp + sc_off + (gb32 << 1));
          const uint16_t scu = *reinterpret_cast<const uint16_t*>(up + sc_off + (gb32 << 1));
          acc_g = fmaf(rdna35_dot16_q2_fdot2(gw2.x, xp), rdna35_fast_e4m3_pos(scg & 0xFFu),
                  fmaf(rdna35_dot16_q2_fdot2(gw2.y, xp + 8), rdna35_fast_e4m3_pos(scg >> 8), acc_g));
          acc_u = fmaf(rdna35_dot16_q2_fdot2(uw2.x, xp), rdna35_fast_e4m3_pos(scu & 0xFFu),
                  fmaf(rdna35_dot16_q2_fdot2(uw2.y, xp + 8), rdna35_fast_e4m3_pos(scu >> 8), acc_u));
        }
      }
    }
    if (k0 + K_TILE < hidden) __syncthreads();
  }

  float ex = 0.0f, tl = 0.0f;
  if (vr) {
    const float gv = warp_reduce_sum(acc_g) * gs2;
    const float uv = warp_reduce_sum(acc_u) * us2;
    if (lane == 0) {
      act_f32[static_cast<size_t>(k) * inter + r] = eval_silu(is_neutr, tbl, gv, &ex, &tl) * uv;
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// Routed MoE Down M=1 (16 half-warps = 16 rows/CTA, 1.5 KiB LDS for inter=768!)
template <int QT>
__global__ __launch_bounds__(256)
void k_rdna35_moe_dn_m1_fdot2(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ slot_down_ptrs,
    const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ subset_k,
    int32_t hidden, int32_t inter,
    const float* __restrict__ act_f32, float* __restrict__ moe_down_tmp) {
  const int k = subset_k ? subset_k[blockIdx.y] : static_cast<int>(blockIdx.y);
  const int eid = slot_down_ptrs ? 0 : sel_ids[k];
  if (eid < 0) return;

  constexpr int K_TILE = 1024;
  __shared__ rdna35_f16x2 s_x[K_TILE >> 1];  // 2 KiB!

  const int tid    = threadIdx.x;
  const int hw     = tid >> 4;   // 0..15
  const int lane16 = tid & 15;   // 0..15
  const int r      = static_cast<int>(blockIdx.x) * 16 + hw;
  const bool vr    = (r < hidden);
  const uint8_t* d_exp = slot_down_ptrs ? slot_down_ptrs[k] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);
  const uint8_t* rp = vr ? (d_exp + static_cast<size_t>(r) * down_rb) : nullptr;

  const int sc_off = (QT == GGML_NVFP4) ? nvfp4_scale_off(inter)
                   : ((QT == GGML_Q3_32) ? q3_32_scale_off(inter) : q2_16_scale_off(inter));
  const int s2_off = (QT == GGML_NVFP4) ? nvfp4_s2_off(inter)
                   : ((QT == GGML_Q3_32) ? q3_32_s2_off(inter) : q2_16_s2_off(inter));
  constexpr float kS2Mul = (QT == GGML_NVFP4) ? 16384.0f : ((QT == GGML_Q3_32) ? 4.0f : 1.0f);
  const float s2 = vr ? (*reinterpret_cast<const float*>(rp + s2_off) * kS2Mul) : 0.0f;

  const float* xk = act_f32 + static_cast<size_t>(k) * inter;
  float acc = 0.0f;

  for (int k0 = 0; k0 < inter; k0 += K_TILE) {
    const int k_rem = min(K_TILE, inter - k0);
    const int k_rem2 = k_rem >> 1;
    const float2* x2 = reinterpret_cast<const float2*>(xk + k0);
    for (int i = tid; i < k_rem2; i += 256) s_x[i] = rdna35_f2_to_h2_clamped(x2[i]);
    __syncthreads();
    if (vr) {
      const int nb32 = k_rem >> 5;
      const int b32_base = k0 >> 5;
      for (int b32 = lane16; b32 < nb32; b32 += 16) {
        const int gb32 = b32_base + b32;
        const rdna35_f16x2* xp = &s_x[b32 << 4];
        if constexpr (QT == GGML_NVFP4) {
          const uint4 q16 = strata_hip_ldg_cs_u128(rp + (gb32 << 4));
          const uint16_t sc2 = *reinterpret_cast<const uint16_t*>(rp + sc_off + (gb32 << 1));
          acc = fmaf(rdna35_dot16_nvfp4_fdot2(q16.x, q16.y, xp), rdna35_fast_e4m3_pos(sc2 & 0xFFu),
                fmaf(rdna35_dot16_nvfp4_fdot2(q16.z, q16.w, xp + 8), rdna35_fast_e4m3_pos(sc2 >> 8), acc));
        } else if constexpr (QT == GGML_Q3_32) {
          const uint32_t* bp = reinterpret_cast<const uint32_t*>(rp) + gb32 * 3;
          const uint32_t b0 = strata_hip_ldg_cs_u32(bp + 0);
          const uint32_t b1 = strata_hip_ldg_cs_u32(bp + 1);
          const uint32_t b2 = strata_hip_ldg_cs_u32(bp + 2);
          const float bs = rdna35_fast_e4m3_pos(rp[sc_off + gb32]);
          acc = fmaf(rdna35_dot16_q3_fdot2_m2(b0, b1, b2, xp) +
                     rdna35_dot16_q3_fdot2_m2(b0 >> 16, b1 >> 16, b2 >> 16, xp + 8), bs, acc);
        } else {
          const uint2 w2 = strata_hip_ldg_cs_u64(rp + (gb32 << 3));
          const uint16_t sc2 = *reinterpret_cast<const uint16_t*>(rp + sc_off + (gb32 << 1));
          acc = fmaf(rdna35_dot16_q2_fdot2(w2.x, xp), rdna35_fast_e4m3_pos(sc2 & 0xFFu),
                fmaf(rdna35_dot16_q2_fdot2(w2.y, xp + 8), rdna35_fast_e4m3_pos(sc2 >> 8), acc));
        }
      }
    }
    if (k0 + K_TILE < inter) __syncthreads();
  }

  if (vr) {
    acc += __shfl_down(acc, 8, 16);
    acc += __shfl_down(acc, 4, 16);
    acc += __shfl_down(acc, 2, 16);
    acc += __shfl_down(acc, 1, 16);
    if (lane16 == 0) moe_down_tmp[static_cast<size_t>(k) * hidden + r] = acc * s2;
  }
}

// =============================================================================
// 4. RDNA 3.5 Grouped MoE Decode / Cold-Expert Kernels (NVFP4 + Q3_32 + Q2_16!)
//    Handles MTP verify (M=2..8), small-batch decode, and cold experts (cnt <= max_cnt).
// =============================================================================
template <int QT, bool ACT_F16 = false>
__global__ __launch_bounds__(256)
void k_rdna35_moe_gu_grouped_fdot2(
    const uint8_t* __restrict__ gate_base, int32_t gate_rb, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int32_t up_rb,   int64_t up_exp_bytes,
    const uint8_t* const* __restrict__ grp_gate_ptrs,
    const uint8_t* const* __restrict__ grp_up_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t K_exp, int32_t inter, int32_t hidden,
    const float* __restrict__ x_f32, float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t max_cnt = 0) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (max_cnt > 0 && cnt > max_cnt) return;

  constexpr int K_TILE = 2560;
  __shared__ rdna35_f16x2 s_x[4][K_TILE >> 1];  // 20 KiB -> 3 CTAs/WGP!
  __shared__ int32_t s_e[4];

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int r    = static_cast<int>(blockIdx.x) * 8 + wid;
  const bool vr  = (r < inter);
  const int off  = grp_off[g];
  const int eid  = grp_eid[g];

  const uint8_t* g_exp = grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes);
  const uint8_t* u_exp = grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes);
  const uint8_t* gp = vr ? (g_exp + static_cast<size_t>(r) * gate_rb) : nullptr;
  const uint8_t* up = vr ? (u_exp + static_cast<size_t>(r) * up_rb)   : nullptr;

  const int sc_off = (QT == GGML_NVFP4) ? nvfp4_scale_off(hidden)
                   : ((QT == GGML_Q3_32) ? q3_32_scale_off(hidden) : q2_16_scale_off(hidden));
  const int s2_off = (QT == GGML_NVFP4) ? nvfp4_s2_off(hidden)
                   : ((QT == GGML_Q3_32) ? q3_32_s2_off(hidden) : q2_16_s2_off(hidden));
  constexpr float kS2Mul = (QT == GGML_NVFP4) ? 16384.0f : ((QT == GGML_Q3_32) ? 4.0f : 1.0f);
  const float gs2 = vr ? (*reinterpret_cast<const float*>(gp + s2_off) * kS2Mul) : 0.0f;
  const float us2 = vr ? (*reinterpret_cast<const float*>(up + s2_off) * kS2Mul) : 0.0f;
  float ex = 0.0f, tl = 0.0f;

  for (int base = 0; base < cnt; base += 4) {
    const int rem = min(4, cnt - base);
    if (tid < rem) s_e[tid] = sorted_entry[off + base + tid];
    __syncthreads();

    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k0 = 0; k0 < hidden; k0 += K_TILE) {
      const int k_rem = min(K_TILE, hidden - k0);
      const int k_rem2 = k_rem >> 1;
      for (int t = 0; t < rem; ++t) {
        const int tok = s_e[t] / K_exp;
        const float2* x2 = reinterpret_cast<const float2*>(x_f32 + static_cast<size_t>(tok) * hidden + k0);
        for (int i = tid; i < k_rem2; i += 256) s_x[t][i] = rdna35_f2_to_h2_clamped(x2[i]);
      }
      __syncthreads();
      if (vr) {
        const int nb32 = k_rem >> 5;
        const int b32_base = k0 >> 5;
        for (int b32 = lane; b32 < nb32; b32 += 32) {
          const int gb32 = b32_base + b32;
          const int xoff = b32 << 4;
          if constexpr (QT == GGML_NVFP4) {
            const uint4 qg = strata_hip_ldg_cs_u128(gp + (gb32 << 4));
            const uint4 qu = strata_hip_ldg_cs_u128(up + (gb32 << 4));
            const uint16_t scg = *reinterpret_cast<const uint16_t*>(gp + sc_off + (gb32 << 1));
            const uint16_t scu = *reinterpret_cast<const uint16_t*>(up + sc_off + (gb32 << 1));
            const float bsg0 = rdna35_fast_e4m3_pos(scg & 0xFFu), bsg1 = rdna35_fast_e4m3_pos(scg >> 8);
            const float bsu0 = rdna35_fast_e4m3_pos(scu & 0xFFu), bsu1 = rdna35_fast_e4m3_pos(scu >> 8);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
              if (t < rem) {
                const rdna35_f16x2* xp = &s_x[t][xoff];
                acc_g[t] = fmaf(rdna35_dot16_nvfp4_fdot2(qg.x, qg.y, xp), bsg0,
                           fmaf(rdna35_dot16_nvfp4_fdot2(qg.z, qg.w, xp + 8), bsg1, acc_g[t]));
                acc_u[t] = fmaf(rdna35_dot16_nvfp4_fdot2(qu.x, qu.y, xp), bsu0,
                           fmaf(rdna35_dot16_nvfp4_fdot2(qu.z, qu.w, xp + 8), bsu1, acc_u[t]));
              }
            }
          } else if constexpr (QT == GGML_Q3_32) {
            const uint32_t* gbp = reinterpret_cast<const uint32_t*>(gp) + gb32 * 3;
            const uint32_t* ubp = reinterpret_cast<const uint32_t*>(up) + gb32 * 3;
            const uint32_t gb0 = strata_hip_ldg_cs_u32(gbp + 0);
            const uint32_t gb1 = strata_hip_ldg_cs_u32(gbp + 1);
            const uint32_t gb2 = strata_hip_ldg_cs_u32(gbp + 2);
            const uint32_t ub0 = strata_hip_ldg_cs_u32(ubp + 0);
            const uint32_t ub1 = strata_hip_ldg_cs_u32(ubp + 1);
            const uint32_t ub2 = strata_hip_ldg_cs_u32(ubp + 2);
            const float bsg = rdna35_fast_e4m3_pos(gp[sc_off + gb32]);
            const float bsu = rdna35_fast_e4m3_pos(up[sc_off + gb32]);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
              if (t < rem) {
                const rdna35_f16x2* xp = &s_x[t][xoff];
                acc_g[t] = fmaf(rdna35_dot16_q3_fdot2_m2(gb0, gb1, gb2, xp) +
                                rdna35_dot16_q3_fdot2_m2(gb0 >> 16, gb1 >> 16, gb2 >> 16, xp + 8), bsg, acc_g[t]);
                acc_u[t] = fmaf(rdna35_dot16_q3_fdot2_m2(ub0, ub1, ub2, xp) +
                                rdna35_dot16_q3_fdot2_m2(ub0 >> 16, ub1 >> 16, ub2 >> 16, xp + 8), bsu, acc_u[t]);
              }
            }
          } else {
            const uint2 gw2 = strata_hip_ldg_cs_u64(gp + (gb32 << 3));
            const uint2 uw2 = strata_hip_ldg_cs_u64(up + (gb32 << 3));
            const uint16_t scg = *reinterpret_cast<const uint16_t*>(gp + sc_off + (gb32 << 1));
            const uint16_t scu = *reinterpret_cast<const uint16_t*>(up + sc_off + (gb32 << 1));
            const float bsg0 = rdna35_fast_e4m3_pos(scg & 0xFFu), bsg1 = rdna35_fast_e4m3_pos(scg >> 8);
            const float bsu0 = rdna35_fast_e4m3_pos(scu & 0xFFu), bsu1 = rdna35_fast_e4m3_pos(scu >> 8);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
              if (t < rem) {
                const rdna35_f16x2* xp = &s_x[t][xoff];
                acc_g[t] = fmaf(rdna35_dot16_q2_fdot2(gw2.x, xp), bsg0,
                           fmaf(rdna35_dot16_q2_fdot2(gw2.y, xp + 8), bsg1, acc_g[t]));
                acc_u[t] = fmaf(rdna35_dot16_q2_fdot2(uw2.x, xp), bsu0,
                           fmaf(rdna35_dot16_q2_fdot2(uw2.y, xp + 8), bsu1, acc_u[t]));
              }
            }
          }
        }
      }
      if (k0 + K_TILE < hidden) __syncthreads();
    }
    if (vr) {
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < rem) {
          const float gv = warp_reduce_sum(acc_g[t]) * gs2;
          const float uv = warp_reduce_sum(acc_u[t]) * us2;
          if (lane == 0) {
            const float val = eval_silu(is_neutr, tbl, gv, &ex, &tl) * uv;
            if constexpr (ACT_F16) {
              reinterpret_cast<_Float16*>(act_f32)[static_cast<size_t>(off + base + t) * inter + r] =
                  static_cast<_Float16>(fminf(fmaxf(val, -65000.0f), 65000.0f));
            } else {
              act_f32[static_cast<size_t>(s_e[t]) * inter + r] = val;
            }
          }
        }
      }
    }
    if (base + 4 < cnt) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

template <int QT, bool ACT_F16 = false>
__global__ __launch_bounds__(256)
void k_rdna35_moe_dn_grouped_fdot2(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ grp_down_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const float* __restrict__ act_f32, float* __restrict__ moe_down_tmp,
    int32_t max_cnt = 0,
    const float* __restrict__ sel_weights = nullptr, int32_t K_exp = 0, float* __restrict__ moe_out_acc = nullptr) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (max_cnt > 0 && cnt > max_cnt) return;

  constexpr int K_TILE = 1024;
  __shared__ rdna35_f16x2 s_x[4][K_TILE >> 1];  // 8 KiB!
  __shared__ int32_t s_em[4];

  const int tid    = threadIdx.x;
  const int hw     = tid >> 4;   // 0..15
  const int lane16 = tid & 15;   // 0..15
  const int r      = static_cast<int>(blockIdx.x) * 16 + hw;
  const bool vr    = (r < hidden);
  const int off    = grp_off[g];
  const int eid    = grp_eid[g];

  const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);
  const uint8_t* rp = vr ? (d_exp + static_cast<size_t>(r) * down_rb) : nullptr;
  const int sc_off = (QT == GGML_NVFP4) ? nvfp4_scale_off(inter)
                   : ((QT == GGML_Q3_32) ? q3_32_scale_off(inter) : q2_16_scale_off(inter));
  const int s2_off = (QT == GGML_NVFP4) ? nvfp4_s2_off(inter)
                   : ((QT == GGML_Q3_32) ? q3_32_s2_off(inter) : q2_16_s2_off(inter));
  constexpr float kS2Mul = (QT == GGML_NVFP4) ? 16384.0f : ((QT == GGML_Q3_32) ? 4.0f : 1.0f);
  const float s2 = vr ? (*reinterpret_cast<const float*>(rp + s2_off) * kS2Mul) : 0.0f;

  for (int base = 0; base < cnt; base += 4) {
    const int rem = min(4, cnt - base);
    if (tid < rem) s_em[tid] = sorted_entry[off + base + tid];
    __syncthreads();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k0 = 0; k0 < inter; k0 += K_TILE) {
      const int k_rem = min(K_TILE, inter - k0);
      const int k_rem2 = k_rem >> 1;
      for (int t = 0; t < rem; ++t) {
        if constexpr (ACT_F16) {
          const rdna35_f16x2* x2h = reinterpret_cast<const rdna35_f16x2*>(
              reinterpret_cast<const _Float16*>(act_f32) + static_cast<size_t>(off + base + t) * inter + k0);
          for (int i = tid; i < k_rem2; i += 256) s_x[t][i] = x2h[i];
        } else {
          const float2* x2 = reinterpret_cast<const float2*>(
              act_f32 + static_cast<size_t>(s_em[t]) * inter + k0);
          for (int i = tid; i < k_rem2; i += 256) s_x[t][i] = rdna35_f2_to_h2_clamped(x2[i]);
        }
      }
      __syncthreads();
      if (vr) {
        const int nb32 = k_rem >> 5;
        const int b32_base = k0 >> 5;
        for (int b32 = lane16; b32 < nb32; b32 += 16) {
          const int gb32 = b32_base + b32;
          const int xoff = b32 << 4;
          if constexpr (QT == GGML_NVFP4) {
            const uint4 q16 = strata_hip_ldg_cs_u128(rp + (gb32 << 4));
            const uint16_t sc2 = *reinterpret_cast<const uint16_t*>(rp + sc_off + (gb32 << 1));
            const float bs0 = rdna35_fast_e4m3_pos(sc2 & 0xFFu), bs1 = rdna35_fast_e4m3_pos(sc2 >> 8);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
              if (t < rem) {
                const rdna35_f16x2* xp = &s_x[t][xoff];
                acc[t] = fmaf(rdna35_dot16_nvfp4_fdot2(q16.x, q16.y, xp), bs0,
                         fmaf(rdna35_dot16_nvfp4_fdot2(q16.z, q16.w, xp + 8), bs1, acc[t]));
              }
            }
          } else if constexpr (QT == GGML_Q3_32) {
            const uint32_t* bp = reinterpret_cast<const uint32_t*>(rp) + gb32 * 3;
            const uint32_t b0 = strata_hip_ldg_cs_u32(bp + 0);
            const uint32_t b1 = strata_hip_ldg_cs_u32(bp + 1);
            const uint32_t b2 = strata_hip_ldg_cs_u32(bp + 2);
            const float bs = rdna35_fast_e4m3_pos(rp[sc_off + gb32]);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
              if (t < rem) {
                const rdna35_f16x2* xp = &s_x[t][xoff];
                acc[t] = fmaf(rdna35_dot16_q3_fdot2_m2(b0, b1, b2, xp) +
                              rdna35_dot16_q3_fdot2_m2(b0 >> 16, b1 >> 16, b2 >> 16, xp + 8), bs, acc[t]);
              }
            }
          } else {
            const uint2 w2 = strata_hip_ldg_cs_u64(rp + (gb32 << 3));
            const uint16_t sc2 = *reinterpret_cast<const uint16_t*>(rp + sc_off + (gb32 << 1));
            const float bs0 = rdna35_fast_e4m3_pos(sc2 & 0xFFu), bs1 = rdna35_fast_e4m3_pos(sc2 >> 8);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
              if (t < rem) {
                const rdna35_f16x2* xp = &s_x[t][xoff];
                acc[t] = fmaf(rdna35_dot16_q2_fdot2(w2.x, xp), bs0,
                         fmaf(rdna35_dot16_q2_fdot2(w2.y, xp + 8), bs1, acc[t]));
              }
            }
          }
        }
      }
      if (k0 + K_TILE < inter) __syncthreads();
    }
    if (vr) {
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < rem) {
          float v = acc[t];
          v += __shfl_down(v, 8, 16);
          v += __shfl_down(v, 4, 16);
          v += __shfl_down(v, 2, 16);
          v += __shfl_down(v, 1, 16);
          if (lane16 == 0) {
            const int em = s_em[t];
            const float val = v * s2;
            if (moe_out_acc != nullptr) {
              const float sw = sel_weights ? sel_weights[em] : 1.0f;
              atomicAdd(&moe_out_acc[static_cast<size_t>(em / K_exp) * hidden + r], val * sw);
            } else {
              moe_down_tmp[static_cast<size_t>(em) * hidden + r] = val;
            }
          }
        }
      }
    }
    if (base + 4 < cnt) __syncthreads();
  }
}

// =============================================================================
// 5. ZERO-sW Register-Direct RDNA 3.5 v_wmma_f32_16x16x16_f16_w32 MoE Prefill
//    Supports BOTH GGML_NVFP4 and GGML_Q3_32 with MALL-cached FP16 x + FP16 act!
//    - Gate+Up+SwiGLU: Grid dim3((inter+63)/64, max_groups), 4x2 warps, BM=2*RM*16 (64 or 128),
//      split-tail dispatch ([min_cnt..64] -> RM=2, [65..inf) -> RM=4), <= 119 VGPRs, 0 spills!
//    - Down: Grid dim3((hidden+127)/128, max_groups), 8x1 warps (BN=128, BM=64),
//      uint4 FP16 act loads -> 2x fewer DRAM reads, 109 VGPRs, 0 spills!
// =============================================================================
template <int QT, int RM = 4, bool ACT_F16 = false>
__global__ __launch_bounds__(256)
void k_rdna35_moe_gate_up_swiglu_wmma(
    const uint8_t* __restrict__ gate_base, int32_t gate_rb, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int32_t up_rb,   int64_t up_exp_bytes,
    const uint8_t* const* __restrict__ grp_gate_ptrs,
    const uint8_t* const* __restrict__ grp_up_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t K_exp, int32_t inter, int32_t hidden,
    const float* __restrict__ x_f32, float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t min_cnt = 6, int32_t max_cnt = 0, const __half* __restrict__ x_f16 = nullptr) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  const int r0 = blockIdx.x * 64;
  if (r0 >= inter) return;
  const int cnt = grp_cnt[g];
  if (cnt < min_cnt) return;
  if (max_cnt > 0 && cnt > max_cnt) return;

  constexpr int BM     = 2 * RM * 16;  // 64 (RM=2) or 128 (RM=4)
  constexpr int K_TILE = 64;
  constexpr int K_STR  = K_TILE + 8;   // 16B aligned, bank-conflict-free!
  __shared__ _Float16 sX[BM][K_STR];   // 9.2 KiB (RM=2) or 18.4 KiB (RM=4)
  __shared__ int32_t s_e[BM];
  __shared__ int32_t s_tm[BM];

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int wn     = wid >> 1;         // 0..3 -> 4 x 16 = 64 rows
  const int wm     = wid & 1;          // 0..1 -> 2 x (RM*16) tokens
  const int row_l  = lane & 15;
  const int parity = lane >> 4;
  const int off    = grp_off[g];
  const int eid    = grp_eid[g];

  const uint8_t* g_exp = grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes);
  const uint8_t* u_exp = grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes);
  const int gr_w = min(r0 + wn * 16 + row_l, inter - 1);
  const uint8_t* grp_p = g_exp + static_cast<size_t>(gr_w) * gate_rb;
  const uint8_t* urp_p = u_exp + static_cast<size_t>(gr_w) * up_rb;

  const int sc_off = (QT == GGML_NVFP4) ? nvfp4_scale_off(hidden) : q3_32_scale_off(hidden);
  const int s2_off = (QT == GGML_NVFP4) ? nvfp4_s2_off(hidden)    : q3_32_s2_off(hidden);
  constexpr float kS2Mul = (QT == GGML_NVFP4) ? 256.0f : 4.0f;
  const float gs2_l = *reinterpret_cast<const float*>(grp_p + s2_off) * kS2Mul;
  const float us2_l = *reinterpret_cast<const float*>(urp_p + s2_off) * kS2Mul;
  float ex = 0.0f, tl = 0.0f;

  constexpr int x_f2_per_row = K_TILE >> 1;
  constexpr int x_tot_f2 = BM * x_f2_per_row;
  constexpr int x_u4_per_row = K_TILE >> 3;  // 8 uint4s (64 halfs) per row!
  constexpr int x_tot_u4 = BM * x_u4_per_row;
  const _Float16* x_h = reinterpret_cast<const _Float16*>(x_f16);

  for (int base = 0; base < cnt; base += BM) {
    const int rem = min(BM, cnt - base);
    if (tid < rem) {
      const int ev = sorted_entry[off + base + tid];
      s_e[tid] = ev;
      s_tm[tid] = ev / K_exp;
    }
    __syncthreads();

    rdna35_f32x8 acc_g[RM], acc_u[RM];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) { acc_g[mi] = {}; acc_u[mi] = {}; }

    for (int k0 = 0; k0 < hidden; k0 += K_TILE) {
      if (x_h != nullptr) {
        #pragma unroll 1
        for (int idx = tid; idx < x_tot_u4; idx += 256) {
          const int xm = idx >> 3;
          const int xk8 = idx & 7;
          uint4 v = make_uint4(0u, 0u, 0u, 0u);
          if (xm < rem) {
            v = *reinterpret_cast<const uint4*>(x_h + static_cast<size_t>(s_tm[xm]) * hidden + k0 + (xk8 << 3));
          }
          *reinterpret_cast<uint4*>(&sX[xm][xk8 << 3]) = v;
        }
      } else {
        #pragma unroll 1
        for (int idx = tid; idx < x_tot_f2; idx += 256) {
          const int xm = idx >> 5;
          const int xk2 = idx & 31;
          rdna35_f16x2 hv = {static_cast<_Float16>(0.0f), static_cast<_Float16>(0.0f)};
          if (xm < rem) {
            const float2 fv = *reinterpret_cast<const float2*>(
                x_f32 + static_cast<size_t>(s_tm[xm]) * hidden + k0 + (xk2 << 1));
            hv = rdna35_f2_to_h2_clamped(fv);
          }
          *reinterpret_cast<rdna35_f16x2*>(&sX[xm][xk2 << 1]) = hv;
        }
      }
      __syncthreads();

      // Straight-line zero-branch WMMA loop (no conditional PHI nodes -> 0 scratch spills!)
      #pragma unroll 1
      for (int ks = 0; ks < K_TILE; ks += 32) {
        const int b32 = (k0 + ks) >> 5;
        if constexpr (QT == GGML_NVFP4) {
          const uint4 qg = *reinterpret_cast<const uint4*>(grp_p + (b32 << 4));
          const uint16_t scg = *reinterpret_cast<const uint16_t*>(grp_p + sc_off + (b32 << 1));
          const uint4 qu = *reinterpret_cast<const uint4*>(urp_p + (b32 << 4));
          const uint16_t scu = *reinterpret_cast<const uint16_t*>(urp_p + sc_off + (b32 << 1));
          const rdna35_f16x16 vg0 = rdna35_dequant16_nvfp4_reg_m8(make_uint2(qg.x, qg.y), scg & 0xFFu);
          const rdna35_f16x16 vu0 = rdna35_dequant16_nvfp4_reg_m8(make_uint2(qu.x, qu.y), scu & 0xFFu);
          #pragma unroll
          for (int mi = 0; mi < RM; ++mi) {
            const rdna35_f16x16 vb = rdna35_load_f16x16_lds(&sX[(wm * RM + mi) * 16 + row_l][ks]);
            acc_g[mi] = rdna35_wmma_f16(vg0, vb, acc_g[mi]);
            acc_u[mi] = rdna35_wmma_f16(vu0, vb, acc_u[mi]);
          }
          const rdna35_f16x16 vg1 = rdna35_dequant16_nvfp4_reg_m8(make_uint2(qg.z, qg.w), scg >> 8);
          const rdna35_f16x16 vu1 = rdna35_dequant16_nvfp4_reg_m8(make_uint2(qu.z, qu.w), scu >> 8);
          #pragma unroll
          for (int mi = 0; mi < RM; ++mi) {
            const rdna35_f16x16 vb = rdna35_load_f16x16_lds(&sX[(wm * RM + mi) * 16 + row_l][ks + 16]);
            acc_g[mi] = rdna35_wmma_f16(vg1, vb, acc_g[mi]);
            acc_u[mi] = rdna35_wmma_f16(vu1, vb, acc_u[mi]);
          }
        } else {
          const uint32_t* gbp = reinterpret_cast<const uint32_t*>(grp_p) + b32 * 3;
          const uint32_t* ubp = reinterpret_cast<const uint32_t*>(urp_p) + b32 * 3;
          const _Float16 bsg = static_cast<_Float16>(rdna35_fast_e4m3_pos(grp_p[sc_off + b32]));
          const _Float16 bsu = static_cast<_Float16>(rdna35_fast_e4m3_pos(urp_p[sc_off + b32]));
          const uint32_t gb0 = gbp[0], gb1 = gbp[1], gb2 = gbp[2];
          const uint32_t ub0 = ubp[0], ub1 = ubp[1], ub2 = ubp[2];
          const rdna35_f16x16 vg0 = rdna35_dequant16_q3_reg_m2(gb0, gb1, gb2, bsg);
          const rdna35_f16x16 vu0 = rdna35_dequant16_q3_reg_m2(ub0, ub1, ub2, bsu);
          #pragma unroll
          for (int mi = 0; mi < RM; ++mi) {
            const rdna35_f16x16 vb = rdna35_load_f16x16_lds(&sX[(wm * RM + mi) * 16 + row_l][ks]);
            acc_g[mi] = rdna35_wmma_f16(vg0, vb, acc_g[mi]);
            acc_u[mi] = rdna35_wmma_f16(vu0, vb, acc_u[mi]);
          }
          const rdna35_f16x16 vg1 = rdna35_dequant16_q3_reg_m2(gb0 >> 16, gb1 >> 16, gb2 >> 16, bsg);
          const rdna35_f16x16 vu1 = rdna35_dequant16_q3_reg_m2(ub0 >> 16, ub1 >> 16, ub2 >> 16, bsu);
          #pragma unroll
          for (int mi = 0; mi < RM; ++mi) {
            const rdna35_f16x16 vb = rdna35_load_f16x16_lds(&sX[(wm * RM + mi) * 16 + row_l][ks + 16]);
            acc_g[mi] = rdna35_wmma_f16(vg1, vb, acc_g[mi]);
            acc_u[mi] = rdna35_wmma_f16(vu1, vb, acc_u[mi]);
          }
        }
      }
      if (k0 + K_TILE < hidden) __syncthreads();
    }

    // Must unroll statically so acc_g[mi][j] stays in VGPRs (0 scratch stack spills!)
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float gs2 = __shfl(gs2_l, j * 2 + parity, 32);
      const float us2 = __shfl(us2_l, j * 2 + parity, 32);
      const int gr = r0 + wn * 16 + j * 2 + parity;
      if (gr < inter) {
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          const int t_loc = (wm * RM + mi) * 16 + row_l;
          if (t_loc < rem) {
            const float gv = acc_g[mi][j] * gs2;
            const float uv = acc_u[mi][j] * us2;
            const float val = eval_silu(is_neutr, tbl, gv, &ex, &tl) * uv;
            if constexpr (ACT_F16) {
              reinterpret_cast<_Float16*>(act_f32)[static_cast<size_t>(off + base + t_loc) * inter + gr] =
                  static_cast<_Float16>(fminf(fmaxf(val, -65000.0f), 65000.0f));
            } else {
              act_f32[static_cast<size_t>(s_e[t_loc]) * inter + gr] = val;
            }
          }
        }
      }
    }
    if (base + BM < cnt) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// Down-Proj WMMA: 8x1 warps (BN=128 rows/CTA -> 2x fewer act reads!), BM=RM*16 (32 or 64), uint4 FP16 act loads, <= 109 VGPRs!
template <int QT, int RM = 4, bool ACT_F16 = false>
__global__ __launch_bounds__(256)
void k_rdna35_moe_down_proj_wmma(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ grp_down_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const float* __restrict__ act_f32, float* __restrict__ moe_down_tmp,
    int32_t min_cnt = 6,
    const float* __restrict__ sel_weights = nullptr, int32_t K_exp = 0, float* __restrict__ moe_out_acc = nullptr,
    int32_t max_cnt = 0) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  const int r0 = blockIdx.x * 128;
  if (r0 >= hidden) return;
  const int cnt = grp_cnt[g];
  if (cnt < min_cnt) return;
  if (max_cnt > 0 && cnt > max_cnt) return;

  constexpr int BM     = RM * 16;      // 32 (RM=2) or 64 (RM=4)
  constexpr int K_TILE = 64;
  constexpr int K_STR  = K_TILE + 8;
  __shared__ _Float16 sX[BM][K_STR];   // 4.6 KiB (RM=2) or 9.2 KiB (RM=4)!
  __shared__ int32_t s_em[BM];
  __shared__ int32_t s_tok[BM];
  __shared__ float   s_sw[BM];

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;         // 0..7 -> 8 x 16 = 128 rows!
  const int lane   = tid & 31;
  const int row_l  = lane & 15;
  const int parity = lane >> 4;
  const int off    = grp_off[g];
  const int eid    = grp_eid[g];

  const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);
  const int gr_w = min(r0 + wid * 16 + row_l, hidden - 1);
  const uint8_t* drp_p = d_exp + static_cast<size_t>(gr_w) * down_rb;

  const int sc_off = (QT == GGML_NVFP4) ? nvfp4_scale_off(inter) : q3_32_scale_off(inter);
  const int s2_off = (QT == GGML_NVFP4) ? nvfp4_s2_off(inter)    : q3_32_s2_off(inter);
  constexpr float kS2Mul = (QT == GGML_NVFP4) ? 256.0f : 4.0f;
  const float ds2_l = *reinterpret_cast<const float*>(drp_p + s2_off) * kS2Mul;

  constexpr int x_f2_per_row = K_TILE >> 1;
  constexpr int x_tot_f2 = BM * x_f2_per_row;
  constexpr int x_u4_per_row = K_TILE >> 3;
  constexpr int x_tot_u4 = BM * x_u4_per_row;
  const _Float16* act_h = reinterpret_cast<const _Float16*>(act_f32);

  for (int base = 0; base < cnt; base += BM) {
    const int rem = min(BM, cnt - base);
    if (tid < rem) {
      const int em = sorted_entry[off + base + tid];
      s_em[tid] = em;
      if (moe_out_acc != nullptr) {
        s_tok[tid] = em / K_exp;
        s_sw[tid] = sel_weights ? sel_weights[em] : 1.0f;
      }
    }
    __syncthreads();

    rdna35_f32x8 acc[RM];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) acc[mi] = {};

    for (int k0 = 0; k0 < inter; k0 += K_TILE) {
      if constexpr (ACT_F16) {
        #pragma unroll 1
        for (int idx = tid; idx < x_tot_u4; idx += 256) {
          const int xm = idx >> 3;
          const int xk8 = idx & 7;
          uint4 v = make_uint4(0u, 0u, 0u, 0u);
          if (xm < rem) {
            v = *reinterpret_cast<const uint4*>(act_h + static_cast<size_t>(off + base + xm) * inter + k0 + (xk8 << 3));
          }
          *reinterpret_cast<uint4*>(&sX[xm][xk8 << 3]) = v;
        }
      } else {
        #pragma unroll 1
        for (int idx = tid; idx < x_tot_f2; idx += 256) {
          const int xm = idx >> 5;
          const int xk2 = idx & 31;
          rdna35_f16x2 hv = {static_cast<_Float16>(0.0f), static_cast<_Float16>(0.0f)};
          if (xm < rem) {
            const float2 fv = *reinterpret_cast<const float2*>(
                act_f32 + static_cast<size_t>(s_em[xm]) * inter + k0 + (xk2 << 1));
            hv = rdna35_f2_to_h2_clamped(fv);
          }
          *reinterpret_cast<rdna35_f16x2*>(&sX[xm][xk2 << 1]) = hv;
        }
      }
      __syncthreads();

      #pragma unroll 1
      for (int ks = 0; ks < K_TILE; ks += 32) {
        const int b32 = (k0 + ks) >> 5;
        if constexpr (QT == GGML_NVFP4) {
          const uint4 q16 = *reinterpret_cast<const uint4*>(drp_p + (b32 << 4));
          const uint16_t sc2 = *reinterpret_cast<const uint16_t*>(drp_p + sc_off + (b32 << 1));
          const rdna35_f16x16 va0 = rdna35_dequant16_nvfp4_reg_m8(make_uint2(q16.x, q16.y), sc2 & 0xFFu);
          #pragma unroll
          for (int mi = 0; mi < RM; ++mi) {
            acc[mi] = rdna35_wmma_f16(va0, rdna35_load_f16x16_lds(&sX[mi * 16 + row_l][ks]), acc[mi]);
          }
          const rdna35_f16x16 va1 = rdna35_dequant16_nvfp4_reg_m8(make_uint2(q16.z, q16.w), sc2 >> 8);
          #pragma unroll
          for (int mi = 0; mi < RM; ++mi) {
            acc[mi] = rdna35_wmma_f16(va1, rdna35_load_f16x16_lds(&sX[mi * 16 + row_l][ks + 16]), acc[mi]);
          }
        } else {
          const uint32_t* bp = reinterpret_cast<const uint32_t*>(drp_p) + b32 * 3;
          const _Float16 bs = static_cast<_Float16>(rdna35_fast_e4m3_pos(drp_p[sc_off + b32]));
          const uint32_t b0 = bp[0], b1 = bp[1], b2 = bp[2];
          const rdna35_f16x16 va0 = rdna35_dequant16_q3_reg_m2(b0, b1, b2, bs);
          #pragma unroll
          for (int mi = 0; mi < RM; ++mi) {
            acc[mi] = rdna35_wmma_f16(va0, rdna35_load_f16x16_lds(&sX[mi * 16 + row_l][ks]), acc[mi]);
          }
          const rdna35_f16x16 va1 = rdna35_dequant16_q3_reg_m2(b0 >> 16, b1 >> 16, b2 >> 16, bs);
          #pragma unroll
          for (int mi = 0; mi < RM; ++mi) {
            acc[mi] = rdna35_wmma_f16(va1, rdna35_load_f16x16_lds(&sX[mi * 16 + row_l][ks + 16]), acc[mi]);
          }
        }
      }
      if (k0 + K_TILE < inter) __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float ds2 = __shfl(ds2_l, j * 2 + parity, 32);
      const int gr = r0 + wid * 16 + j * 2 + parity;
      if (gr < hidden) {
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          const int t_loc = mi * 16 + row_l;
          if (t_loc < rem) {
            if (moe_out_acc != nullptr) {
              atomicAdd(&moe_out_acc[static_cast<size_t>(s_tok[t_loc]) * hidden + gr],
                        acc[mi][j] * (ds2 * s_sw[t_loc]));
            } else {
              moe_down_tmp[static_cast<size_t>(s_em[t_loc]) * hidden + gr] = acc[mi][j] * ds2;
            }
          }
        }
      }
    }
    if (base + BM < cnt) __syncthreads();
  }
}

// =============================================================================
// 6. RDNA 3.5 QuaRot Block-Hadamard INT4 (GGML_I4_H) Kernels
//    Unlocks gfx1151 hardware 100.9 TOPS v_wmma_i32_16x16x16_iu4_w32 (2x FP16!)
//    - Format: blk = (cols % 256 == 0) ? 256 : 128; packed signed int4 [-7,+7]
//      [cols/2 B] + _Float16 block scales [(cols/blk)*2 B] + pad16 (4.10 bpw < NVFP4!)
//    - Orthogonality: (W * H) * (X * H)^T = W * X^T (crushes outlier channels ->
//      cos ~0.990-0.991, matching Blackwell NVFP4xNVFP4 SQNR!)
//    - M=1..15 decode stays W4A16 (FP16 rotated activations x 4.10 bpw weights ->
//      9% faster DRAM bandwidth than NVFP4!).
// =============================================================================
using rdna35_i32x2 = int32_t __attribute__((ext_vector_type(2)));
using rdna35_i32x4 = int32_t __attribute__((ext_vector_type(4)));
using rdna35_i32x8 = int32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ rdna35_i32x8 rdna35_wmma_iu4(
    rdna35_i32x2 a, rdna35_i32x2 b, rdna35_i32x8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c, false);
#else
  (void)a; (void)b;
  return c;
#endif
}

__device__ __forceinline__ rdna35_i32x8 rdna35_wmma_iu8(
    rdna35_i32x4 a, rdna35_i32x4 b, rdna35_i32x8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
  (void)a; (void)b;
  return c;
#endif
}

// Zero-LDS 256-point normalized Walsh-Hadamard Transform across 32 lanes (8 floats/lane)
__device__ __forceinline__ void rdna35_warp_fwht_256(float v[8], int lane) {
  float t0, t1;
  #pragma unroll
  for (int i = 0; i < 8; i += 2) { t0 = v[i] + v[i + 1]; t1 = v[i] - v[i + 1]; v[i] = t0; v[i + 1] = t1; }
  #pragma unroll
  for (int i = 0; i < 8; i += 4) {
    t0 = v[i]     + v[i + 2]; t1 = v[i]     - v[i + 2]; v[i]     = t0; v[i + 2] = t1;
    t0 = v[i + 1] + v[i + 3]; t1 = v[i + 1] - v[i + 3]; v[i + 1] = t0; v[i + 3] = t1;
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) { t0 = v[i] + v[i + 4]; t1 = v[i] - v[i + 4]; v[i] = t0; v[i + 4] = t1; }
  #pragma unroll
  for (int off = 1; off <= 16; off <<= 1) {
    const float sgn = (lane & off) ? -1.0f : 1.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float o = __shfl_xor(v[i], off, 32);
      v[i] = sgn * v[i] + o;
    }
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) v[i] *= 0.0625f;  // 1 / sqrt(256)
}

// Zero-LDS 128-point normalized Walsh-Hadamard Transform across 32 lanes (4 floats/lane)
__device__ __forceinline__ void rdna35_warp_fwht_128(float v[4], int lane) {
  const float a0 = v[0] + v[1], a1 = v[0] - v[1];
  const float a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2; v[1] = a1 + a3;
  v[2] = a0 - a2; v[3] = a1 - a3;
  #pragma unroll
  for (int off = 1; off <= 16; off <<= 1) {
    const float sgn = (lane & off) ? -1.0f : 1.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float o = __shfl_xor(v[i], off, 32);
      v[i] = sgn * v[i] + o;
    }
  }
  constexpr float kInvSqrt128 = 0.08838834764831845f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= kInvSqrt128;
}

// Zero-LDS 64-point normalized Walsh-Hadamard Transform across 32 lanes (2 floats/lane)
__device__ __forceinline__ void rdna35_warp_fwht_64(float v[2], int lane) {
  const float t0 = v[0] + v[1], t1 = v[0] - v[1];
  v[0] = t0; v[1] = t1;
  #pragma unroll
  for (int off = 1; off <= 16; off <<= 1) {
    const float sgn = (lane & off) ? -1.0f : 1.0f;
    const float o0 = __shfl_xor(v[0], off, 32);
    const float o1 = __shfl_xor(v[1], off, 32);
    v[0] = sgn * v[0] + o0;
    v[1] = sgn * v[1] + o1;
  }
  v[0] *= 0.125f;
  v[1] *= 0.125f;
}

// On-load 1-Scale-Per-Row GPU Converter: GGML_NVFP4 [rows, cols] (cols%128==0, cols<=1024, e.g. inter=640)
// -> GGML_I4_H where all H128 blocks share ONE row scale (replicated into all nblks slots so M=1 decode works untouched!)
__global__ __launch_bounds__(256)
void k_rdna35_convert_nvfp4_to_i4h_1sc(
    const uint8_t* __restrict__ src, int32_t src_rb,
    uint8_t* __restrict__ dst, int32_t dst_rb,
    int32_t rows, int32_t cols) {
  const int r = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const int nblks = cols >> 7;  // <= 8 (e.g. 5 for inter=640)
  const uint8_t* srow = src + static_cast<size_t>(r) * src_rb;
  uint8_t* drow = dst + static_cast<size_t>(r) * dst_rb;
  const int s_sc_off = nvfp4_scale_off(cols);
  const float s2 = *reinterpret_cast<const float*>(srow + nvfp4_s2_off(cols));
  const int d_sc_off = i4h_scale_off(cols);

  float v[8][4];
  float am = 0.0f;
  for (int b = 0; b < nblks; ++b) {
    const int b16 = (b << 3) + (lane >> 2);
    const float sc16 = rdna35_fast_e4m3_pos(srow[s_sc_off + b16]) * s2;
    const uint16_t qw = *reinterpret_cast<const uint16_t*>(srow + (b << 6) + (lane << 1));
    v[b][0] = e2m1_nibble_to_fp32(qw & 0x0Fu) * sc16;
    v[b][1] = e2m1_nibble_to_fp32((qw >> 4) & 0x0Fu) * sc16;
    v[b][2] = e2m1_nibble_to_fp32((qw >> 8) & 0x0Fu) * sc16;
    v[b][3] = e2m1_nibble_to_fp32((qw >> 12) & 0x0Fu) * sc16;
    rdna35_warp_fwht_128(v[b], lane);
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v[b][0]), fabsf(v[b][1])), fmaxf(fabsf(v[b][2]), fabsf(v[b][3]))));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
  const float sc = fmaxf((am * 0.90f) * (1.0f / 7.0f), 1e-8f);
  const float isc = 1.0f / sc;
  for (int b = 0; b < nblks; ++b) {
    uint32_t h16 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(v[b][i] * isc, -7.0f), 7.0f));
      h16 |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    const uint32_t hi16 = __shfl_xor(h16, 1, 32);
    if ((lane & 1) == 0) {
      reinterpret_cast<uint32_t*>(drow)[(b << 4) + (lane >> 1)] = h16 | (hi16 << 16);
    }
    if (lane == 0) reinterpret_cast<_Float16*>(drow + d_sc_off)[b] = static_cast<_Float16>(sc);
  }
}

// On-load Universal 1-Scale-Per-Row GPU Converter: GGML_NVFP4 [rows, cols] (cols%128==0) -> GGML_I4_H
// 1 CTA (256 thr = 8 warps) per row -> handles ANY cols (640, 2560, 4096, 10240) with 0 spills!
// Replicates row scale into all nblks slots so M=1 W4A16 decode works 100% untouched!
__global__ __launch_bounds__(256)
void k_rdna35_convert_nvfp4_to_i4h_1sc_all(
    const uint8_t* __restrict__ src, int32_t src_rb,
    uint8_t* __restrict__ dst, int32_t dst_rb,
    int32_t rows, int32_t cols) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) return;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const bool is256 = ((cols & 255) == 0);
  const int nblks = is256 ? (cols >> 8) : (cols >> 7);
  const uint8_t* srow = src + static_cast<size_t>(r) * src_rb;
  uint8_t* drow = dst + static_cast<size_t>(r) * dst_rb;
  const int s_sc_off = nvfp4_scale_off(cols);
  const float s2 = *reinterpret_cast<const float*>(srow + nvfp4_s2_off(cols));
  const int d_sc_off = i4h_scale_off(cols);

  __shared__ float s_am[8];
  float am = 0.0f;
  if (is256) {
    for (int b = wid; b < nblks; b += 8) {
      const int b16 = (b << 4) + (lane >> 1);
      const float sc16 = rdna35_fast_e4m3_pos(srow[s_sc_off + b16]) * s2;
      const uint32_t qw = *reinterpret_cast<const uint32_t*>(srow + (b << 7) + (lane << 2));
      float v[8];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint8_t byte = static_cast<uint8_t>(qw >> (i * 8));
        v[i * 2 + 0] = e2m1_nibble_to_fp32(byte & 0x0Fu) * sc16;
        v[i * 2 + 1] = e2m1_nibble_to_fp32(byte >> 4) * sc16;
      }
      rdna35_warp_fwht_256(v, lane);
      #pragma unroll
      for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
    }
  } else {
    for (int b = wid; b < nblks; b += 8) {
      const int b16 = (b << 3) + (lane >> 2);
      const float sc16 = rdna35_fast_e4m3_pos(srow[s_sc_off + b16]) * s2;
      const uint16_t qw = *reinterpret_cast<const uint16_t*>(srow + (b << 6) + (lane << 1));
      float v[4];
      v[0] = e2m1_nibble_to_fp32(qw & 0x0Fu) * sc16;
      v[1] = e2m1_nibble_to_fp32((qw >> 4) & 0x0Fu) * sc16;
      v[2] = e2m1_nibble_to_fp32((qw >> 8) & 0x0Fu) * sc16;
      v[3] = e2m1_nibble_to_fp32((qw >> 12) & 0x0Fu) * sc16;
      rdna35_warp_fwht_128(v, lane);
      am = fmaxf(am, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
  if (lane == 0) s_am[wid] = am;
  __syncthreads();
  float row_am = s_am[0];
  #pragma unroll
  for (int w = 1; w < 8; ++w) row_am = fmaxf(row_am, s_am[w]);
  const float clip = is256 ? 0.85f : 0.90f;
  const float sc = fmaxf((row_am * clip) * (1.0f / 7.0f), 1e-8f);
  const float isc = 1.0f / sc;

  if (is256) {
    for (int b = wid; b < nblks; b += 8) {
      const int b16 = (b << 4) + (lane >> 1);
      const float sc16 = rdna35_fast_e4m3_pos(srow[s_sc_off + b16]) * s2;
      const uint32_t qw = *reinterpret_cast<const uint32_t*>(srow + (b << 7) + (lane << 2));
      float v[8];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint8_t byte = static_cast<uint8_t>(qw >> (i * 8));
        v[i * 2 + 0] = e2m1_nibble_to_fp32(byte & 0x0Fu) * sc16;
        v[i * 2 + 1] = e2m1_nibble_to_fp32(byte >> 4) * sc16;
      }
      rdna35_warp_fwht_256(v, lane);
      uint32_t pk = 0u;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
        pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
      }
      reinterpret_cast<uint32_t*>(drow)[(b << 5) + lane] = pk;
      if (lane == 0) reinterpret_cast<_Float16*>(drow + d_sc_off)[b] = static_cast<_Float16>(sc);
    }
  } else {
    for (int b = wid; b < nblks; b += 8) {
      const int b16 = (b << 3) + (lane >> 2);
      const float sc16 = rdna35_fast_e4m3_pos(srow[s_sc_off + b16]) * s2;
      const uint16_t qw = *reinterpret_cast<const uint16_t*>(srow + (b << 6) + (lane << 1));
      float v[4];
      v[0] = e2m1_nibble_to_fp32(qw & 0x0Fu) * sc16;
      v[1] = e2m1_nibble_to_fp32((qw >> 4) & 0x0Fu) * sc16;
      v[2] = e2m1_nibble_to_fp32((qw >> 8) & 0x0Fu) * sc16;
      v[3] = e2m1_nibble_to_fp32((qw >> 12) & 0x0Fu) * sc16;
      rdna35_warp_fwht_128(v, lane);
      uint32_t h16 = 0u;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
        h16 |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
      }
      const uint32_t hi16 = __shfl_xor(h16, 1, 32);
      if ((lane & 1) == 0) {
        reinterpret_cast<uint32_t*>(drow)[(b << 4) + (lane >> 1)] = h16 | (hi16 << 16);
      }
      if (lane == 0) reinterpret_cast<_Float16*>(drow + d_sc_off)[b] = static_cast<_Float16>(sc);
    }
  }
}

// =============================================================================
// Wave 7D: GGML_Q3_H (3-bit Mid-Riser QuaRot Hadamard, 48B/128w, 0.47 VALU/wt!)
// =============================================================================
__device__ __forceinline__ uint4 rdna35_unpack_q3h_32(uint32_t p0, uint32_t p1, uint32_t s) {
  uint4 q;
  q.x = (((p0 << 1) & 0x66666666u) | 0x11111111u) | ( s       & 0x88888888u);
  q.y = (((p0 >> 1) & 0x66666666u) | 0x11111111u) | ((s << 1) & 0x88888888u);
  q.z = (((p1 << 1) & 0x66666666u) | 0x11111111u) | ((s << 2) & 0x88888888u);
  q.w = (((p1 >> 1) & 0x66666666u) | 0x11111111u) | ((s << 3) & 0x88888888u);
  return q;
}

__device__ __forceinline__ void rdna35_pack_q3h_32(const int8_t y[32], uint32_t& p0, uint32_t& p1, uint32_t& s) {
  p0 = 0u; p1 = 0u; s = 0u;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t n0 = static_cast<uint32_t>(y[i     ]) & 0xFu;
    const uint32_t n1 = static_cast<uint32_t>(y[i +  8]) & 0xFu;
    const uint32_t n2 = static_cast<uint32_t>(y[i + 16]) & 0xFu;
    const uint32_t n3 = static_cast<uint32_t>(y[i + 24]) & 0xFu;
    p0 |= (((n0 >> 1) & 3u) << (i * 4)) | (((n1 >> 1) & 3u) << (i * 4 + 2));
    p1 |= (((n2 >> 1) & 3u) << (i * 4)) | (((n3 >> 1) & 3u) << (i * 4 + 2));
    s  |= (((n0 >> 3) & 1u) << (i * 4 + 3))
        | (((n1 >> 3) & 1u) << (i * 4 + 2))
        | (((n2 >> 3) & 1u) << (i * 4 + 1))
        | (((n3 >> 3) & 1u) << (i * 4 + 0));
  }
}

__device__ __forceinline__ uint4 rdna35_load_w32_q3h_cs(const uint8_t* rp, int gb32) {
  const int tile = gb32 >> 2, sub = gb32 & 3;
  const uint8_t* tp = rp + tile * 48;
  const uint2 lo = strata_hip_ldg_cs_u64(tp + (sub << 3));
  const uint32_t s = __ldg(reinterpret_cast<const uint32_t*>(tp + 32 + (sub << 2)));
  return rdna35_unpack_q3h_32(lo.x, lo.y, s);
}

// Wave 9B: Normal cached Q3_H loader (no _cs bypass -> L1/L2 coalesced bursts, +20 GiB/s on gfx1151!)
__device__ __forceinline__ uint4 rdna35_load_w32_q3h(const uint8_t* rp, int gb32) {
  const int tile = gb32 >> 2, sub = gb32 & 3;
  const uint8_t* tp = rp + tile * 48;
  const uint2 lo = *reinterpret_cast<const uint2*>(tp + (sub << 3));
  const uint32_t s = *reinterpret_cast<const uint32_t*>(tp + 32 + (sub << 2));
  return rdna35_unpack_q3h_32(lo.x, lo.y, s);
}

// On-load Universal GPU Converter: GGML_NVFP4 [rows, cols<=2560, cols%128==0] -> GGML_Q3_H (minimum-MSE LS scale!)
__global__ __launch_bounds__(256)
void k_rdna35_convert_nvfp4_to_q3h_1sc_all(
    const uint8_t* __restrict__ src, int32_t src_rb,
    uint8_t* __restrict__ dst, int32_t dst_rb,
    int32_t rows, int32_t cols) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows || cols > 2560) return;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const bool is256 = ((cols & 255) == 0);
  const int nblks = is256 ? (cols >> 8) : (cols >> 7);
  const uint8_t* srow = src + static_cast<size_t>(r) * src_rb;
  uint8_t* drow = dst + static_cast<size_t>(r) * dst_rb;
  const int s_sc_off = nvfp4_scale_off(cols);
  const float s2 = *reinterpret_cast<const float*>(srow + nvfp4_s2_off(cols));

  __shared__ float s_rot[2560];
  __shared__ float s_buf[8], s_am[8], s_sc;
  float sq = 0.0f, am = 0.0f;
  if (is256) {
    for (int b = wid; b < nblks; b += 8) {
      const int b16 = (b << 4) + (lane >> 1);
      const float sc16 = rdna35_fast_e4m3_pos(srow[s_sc_off + b16]) * s2;
      const uint32_t qw = *reinterpret_cast<const uint32_t*>(srow + (b << 7) + (lane << 2));
      float v[8];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint8_t byte = static_cast<uint8_t>(qw >> (i * 8));
        v[i * 2 + 0] = e2m1_nibble_to_fp32(byte & 0x0Fu) * sc16;
        v[i * 2 + 1] = e2m1_nibble_to_fp32(byte >> 4) * sc16;
      }
      rdna35_warp_fwht_256(v, lane);
      const int base = (b << 8) + (lane << 3);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        s_rot[base + i] = v[i];
        sq = fmaf(v[i], v[i], sq);
        am = fmaxf(am, fabsf(v[i]));
      }
    }
  } else {
    for (int b = wid; b < nblks; b += 8) {
      const int b16 = (b << 3) + (lane >> 2);
      const float sc16 = rdna35_fast_e4m3_pos(srow[s_sc_off + b16]) * s2;
      const uint16_t qw = *reinterpret_cast<const uint16_t*>(srow + (b << 6) + (lane << 1));
      float v[4];
      v[0] = e2m1_nibble_to_fp32(qw & 0x0Fu) * sc16;
      v[1] = e2m1_nibble_to_fp32((qw >> 4) & 0x0Fu) * sc16;
      v[2] = e2m1_nibble_to_fp32((qw >> 8) & 0x0Fu) * sc16;
      v[3] = e2m1_nibble_to_fp32((qw >> 12) & 0x0Fu) * sc16;
      rdna35_warp_fwht_128(v, lane);
      const int base = (b << 7) + (lane << 2);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        s_rot[base + i] = v[i];
        sq = fmaf(v[i], v[i], sq);
        am = fmaxf(am, fabsf(v[i]));
      }
    }
  }
  sq = warp_reduce_sum(sq);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
  if (lane == 0) { s_buf[wid] = sq; s_am[wid] = am; }
  __syncthreads();
  if (tid == 0) {
    float tsq = 0.0f, tam = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { tsq += s_buf[w]; tam = fmaxf(tam, s_am[w]); }
    const float rms = sqrtf(tsq / static_cast<float>(cols));
    s_sc = fmaxf(fminf(0.2930f * rms, tam * (1.0f / 7.0f)), 1e-8f);
  }
  __syncthreads();

  // 1-step least-squares scale refinement (minimizes exact L2 MSE -> ~14.3-14.6 dB SQNR!)
  const float isc0 = 1.0f / s_sc;
  float num = 0.0f, den = 0.0f;
  for (int c = tid; c < cols; c += 256) {
    const float v = s_rot[c];
    const int idx = min(max(__float2int_rd((v * isc0 + 7.0f) * 0.5f + 0.5f), 0), 7);
    const float y = static_cast<float>(2 * idx - 7);
    num = fmaf(v, y, num);
    den = fmaf(y, y, den);
  }
  num = warp_reduce_sum(num);
  den = warp_reduce_sum(den);
  if (lane == 0) { s_buf[wid] = num; s_am[wid] = den; }
  __syncthreads();
  if (tid == 0) {
    float tnum = 0.0f, tden = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { tnum += s_buf[w]; tden += s_am[w]; }
    const float sc_opt = (tden > 0.0f) ? fmaxf(tnum / tden, 1e-8f) : s_sc;
    const _Float16 sc_h = static_cast<_Float16>(sc_opt);
    *reinterpret_cast<_Float16*>(drow + q3h_scale_off(cols)) = sc_h;
    s_sc = fmaxf(static_cast<float>(sc_h), 1e-8f);
  }
  __syncthreads();
  const float isc = 1.0f / s_sc;
  const int n32 = cols >> 5;
  for (int b32 = tid; b32 < n32; b32 += 256) {
    int8_t y[32];
    const int base = b32 << 5;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int idx = min(max(__float2int_rd((s_rot[base + i] * isc + 7.0f) * 0.5f + 0.5f), 0), 7);
      y[i] = static_cast<int8_t>(2 * idx - 7);
    }
    uint32_t p0, p1, s;
    rdna35_pack_q3h_32(y, p0, p1, s);
    const int tile = b32 >> 2, sub = b32 & 3;
    uint8_t* tp = drow + tile * 48;
    *reinterpret_cast<uint2*>(tp + (sub << 3)) = make_uint2(p0, p1);
    *reinterpret_cast<uint32_t*>(tp + 32 + (sub << 2)) = s;
  }
}

// =============================================================================
// Wave 8 Item 6: GGML_Q2_H (2-bit Mid-Riser QuaRot Hadamard, 32B/128w, ~2.05 bpw!)
// Levels {-3, -1, +1, +3} -> exact 4-bit two's complement {0xD, 0xF, 0x1, 0x3}:
//   bit0 = 1, bit1 = c0, bit2 = bit3 = c1 -> 4 ALU ops/8 weights, 0 LUT, 1 uint2/32w!
// =============================================================================
__device__ __forceinline__ uint4 rdna35_unpack_q2h_32(uint32_t p0, uint32_t p1) {
  auto u8 = [](uint32_t x) -> uint32_t {
    return (((x & 0x11111111u) << 1) | 0x11111111u)
         | (((x & 0x22222222u) << 1) | ((x & 0x22222222u) << 2));
  };
  uint4 q;
  q.x = u8(p0);
  q.y = u8(p0 >> 2);
  q.z = u8(p1);
  q.w = u8(p1 >> 2);
  return q;
}

__device__ __forceinline__ void rdna35_pack_q2h_32(const int8_t y[32], uint32_t& p0, uint32_t& p1) {
  p0 = 0u; p1 = 0u;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t n0 = static_cast<uint32_t>(y[i     ]) & 0xFu;
    const uint32_t n1 = static_cast<uint32_t>(y[i +  8]) & 0xFu;
    const uint32_t n2 = static_cast<uint32_t>(y[i + 16]) & 0xFu;
    const uint32_t n3 = static_cast<uint32_t>(y[i + 24]) & 0xFu;
    const uint32_t c0 = ((n0 >> 1) & 1u) | ((n0 >> 2) & 2u);
    const uint32_t c1 = ((n1 >> 1) & 1u) | ((n1 >> 2) & 2u);
    const uint32_t c2 = ((n2 >> 1) & 1u) | ((n2 >> 2) & 2u);
    const uint32_t c3 = ((n3 >> 1) & 1u) | ((n3 >> 2) & 2u);
    p0 |= (c0 << (i * 4)) | (c1 << (i * 4 + 2));
    p1 |= (c2 << (i * 4)) | (c3 << (i * 4 + 2));
  }
}

__device__ __forceinline__ uint4 rdna35_load_w32_q2h_cs(const uint8_t* rp, int gb32) {
  const uint2 p = strata_hip_ldg_cs_u64(rp + (gb32 << 3));
  return rdna35_unpack_q2h_32(p.x, p.y);
}

// Wave 9B: Normal cached Q2_H loader (no _cs bypass -> L1/L2 coalesced bursts!)
__device__ __forceinline__ uint4 rdna35_load_w32_q2h(const uint8_t* rp, int gb32) {
  const uint2 p = *reinterpret_cast<const uint2*>(rp + (gb32 << 3));
  return rdna35_unpack_q2h_32(p.x, p.y);
}

// Wave 9E: Direct Q2_H -> f16x2 fdot2 (bit-exact 2*(c^2)-3 via FP16 magic 0x6400 - 1027.0f, 0 i4 roundtrip!)
__device__ __forceinline__ float rdna35_dot32_q2h_fdot2(uint2 p, const rdna35_f16x2* x) {
  constexpr rdna35_f16x2 kB = {static_cast<_Float16>(-1027.0f), static_cast<_Float16>(-1027.0f)};
  const uint32_t q0 = p.x ^ 0xAAAAAAAAu;
  const uint32_t q1 = p.y ^ 0xAAAAAAAAu;
  float a = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t sh = i * 8;
    const uint32_t e = 0x64006400u | (((q0 >> sh) & 3u) << 1) | (((q0 >> (sh + 4)) & 3u) << 17);
    const uint32_t o = 0x64006400u | (((q0 >> (sh + 2)) & 3u) << 1) | (((q0 >> (sh + 6)) & 3u) << 17);
    a = rdna35_fdot2(*reinterpret_cast<const rdna35_f16x2*>(&e) + kB, x[i], a);
    a = rdna35_fdot2(*reinterpret_cast<const rdna35_f16x2*>(&o) + kB, x[4 + i], a);
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t sh = i * 8;
    const uint32_t e = 0x64006400u | (((q1 >> sh) & 3u) << 1) | (((q1 >> (sh + 4)) & 3u) << 17);
    const uint32_t o = 0x64006400u | (((q1 >> (sh + 2)) & 3u) << 1) | (((q1 >> (sh + 6)) & 3u) << 17);
    a = rdna35_fdot2(*reinterpret_cast<const rdna35_f16x2*>(&e) + kB, x[8 + i], a);
    a = rdna35_fdot2(*reinterpret_cast<const rdna35_f16x2*>(&o) + kB, x[12 + i], a);
  }
  return a;
}

// On-load Universal GPU Converter: GGML_NVFP4 [rows, cols<=2560, cols%128==0] -> GGML_Q2_H (minimum-MSE LS scale!)
__global__ __launch_bounds__(256)
void k_rdna35_convert_nvfp4_to_q2h_1sc_all(
    const uint8_t* __restrict__ src, int32_t src_rb,
    uint8_t* __restrict__ dst, int32_t dst_rb,
    int32_t rows, int32_t cols) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows || cols > 2560) return;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const bool is256 = ((cols & 255) == 0);
  const int nblks = is256 ? (cols >> 8) : (cols >> 7);
  const uint8_t* srow = src + static_cast<size_t>(r) * src_rb;
  uint8_t* drow = dst + static_cast<size_t>(r) * dst_rb;
  const int s_sc_off = nvfp4_scale_off(cols);
  const float s2 = *reinterpret_cast<const float*>(srow + nvfp4_s2_off(cols));

  __shared__ float s_rot[2560];
  __shared__ float s_buf[8], s_am[8], s_sc;
  float sq = 0.0f, am = 0.0f;
  if (is256) {
    for (int b = wid; b < nblks; b += 8) {
      const int b16 = (b << 4) + (lane >> 1);
      const float sc16 = rdna35_fast_e4m3_pos(srow[s_sc_off + b16]) * s2;
      const uint32_t qw = *reinterpret_cast<const uint32_t*>(srow + (b << 7) + (lane << 2));
      float v[8];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint8_t byte = static_cast<uint8_t>(qw >> (i * 8));
        v[i * 2 + 0] = e2m1_nibble_to_fp32(byte & 0x0Fu) * sc16;
        v[i * 2 + 1] = e2m1_nibble_to_fp32(byte >> 4) * sc16;
      }
      rdna35_warp_fwht_256(v, lane);
      const int base = (b << 8) + (lane << 3);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        s_rot[base + i] = v[i];
        sq = fmaf(v[i], v[i], sq);
        am = fmaxf(am, fabsf(v[i]));
      }
    }
  } else {
    for (int b = wid; b < nblks; b += 8) {
      const int b16 = (b << 3) + (lane >> 2);
      const float sc16 = rdna35_fast_e4m3_pos(srow[s_sc_off + b16]) * s2;
      const uint16_t qw = *reinterpret_cast<const uint16_t*>(srow + (b << 6) + (lane << 1));
      float v[4];
      v[0] = e2m1_nibble_to_fp32(qw & 0x0Fu) * sc16;
      v[1] = e2m1_nibble_to_fp32((qw >> 4) & 0x0Fu) * sc16;
      v[2] = e2m1_nibble_to_fp32((qw >> 8) & 0x0Fu) * sc16;
      v[3] = e2m1_nibble_to_fp32((qw >> 12) & 0x0Fu) * sc16;
      rdna35_warp_fwht_128(v, lane);
      const int base = (b << 7) + (lane << 2);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        s_rot[base + i] = v[i];
        sq = fmaf(v[i], v[i], sq);
        am = fmaxf(am, fabsf(v[i]));
      }
    }
  }
  sq = warp_reduce_sum(sq);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
  if (lane == 0) { s_buf[wid] = sq; s_am[wid] = am; }
  __syncthreads();
  if (tid == 0) {
    float tsq = 0.0f, tam = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { tsq += s_buf[w]; tam = fmaxf(tam, s_am[w]); }
    const float rms = sqrtf(tsq / static_cast<float>(cols));
    // Exact Lloyd-Max Gaussian optimal step for mid-riser {-3, -1, +1, +3}: 0.4978 * rms!
    s_sc = fmaxf(fminf(0.4978f * rms, tam * (1.0f / 3.0f)), 1e-8f);
  }
  __syncthreads();

  // 1-step least-squares scale refinement (minimizes exact L2 MSE -> ~9.25 dB Gaussian SQNR!)
  const float isc0 = 1.0f / s_sc;
  float num = 0.0f, den = 0.0f;
  for (int c = tid; c < cols; c += 256) {
    const float v = s_rot[c];
    const int idx = min(max(__float2int_rd((v * isc0 + 3.0f) * 0.5f + 0.5f), 0), 3);
    const float y = static_cast<float>(2 * idx - 3);
    num = fmaf(v, y, num);
    den = fmaf(y, y, den);
  }
  num = warp_reduce_sum(num);
  den = warp_reduce_sum(den);
  if (lane == 0) { s_buf[wid] = num; s_am[wid] = den; }
  __syncthreads();
  if (tid == 0) {
    float tnum = 0.0f, tden = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { tnum += s_buf[w]; tden += s_am[w]; }
    const float sc_opt = (tden > 0.0f) ? fmaxf(tnum / tden, 1e-8f) : s_sc;
    const _Float16 sc_h = static_cast<_Float16>(sc_opt);
    *reinterpret_cast<_Float16*>(drow + q2h_scale_off(cols)) = sc_h;
    s_sc = fmaxf(static_cast<float>(sc_h), 1e-8f);
  }
  __syncthreads();
  const float isc = 1.0f / s_sc;
  const int n32 = cols >> 5;
  for (int b32 = tid; b32 < n32; b32 += 256) {
    int8_t y[32];
    const int base = b32 << 5;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int idx = min(max(__float2int_rd((s_rot[base + i] * isc + 3.0f) * 0.5f + 0.5f), 0), 3);
      y[i] = static_cast<int8_t>(2 * idx - 3);
    }
    uint32_t p0, p1;
    rdna35_pack_q2h_32(y, p0, p1);
    *reinterpret_cast<uint2*>(drow + (b32 << 3)) = make_uint2(p0, p1);
  }
}


// On-load 1-Scale-Per-Row GPU Converter: GGML_Q8_P [rows, cols] (cols%256==0) -> GGML_I4_H 1-scale (for hc_down!)
__global__ __launch_bounds__(256)
void k_rdna35_convert_q8p_to_i4h_256_1sc(
    const uint8_t* __restrict__ src, int32_t src_rb,
    uint8_t* __restrict__ dst, int32_t dst_rb,
    int32_t rows, int32_t cols) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) return;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int nblks = cols >> 8;
  const uint8_t* srow = src + static_cast<size_t>(r) * src_rb;
  uint8_t* drow = dst + static_cast<size_t>(r) * dst_rb;
  const _Float16* ssc = reinterpret_cast<const _Float16*>(srow + q8p_scale_off(cols));
  const int d_sc_off = i4h_scale_off(cols);

  __shared__ float s_am[8];
  float am = 0.0f;
  for (int b = wid; b < nblks; b += 8) {
    const int b32 = (b << 3) + (lane >> 2);
    const float sc32 = static_cast<float>(ssc[b32]);
    union { uint2 u2; int8_t b8[8]; } qv;
    qv.u2 = *reinterpret_cast<const uint2*>(srow + (b << 8) + (lane << 3));
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = static_cast<float>(qv.b8[i]) * sc32;
    rdna35_warp_fwht_256(v, lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
  if (lane == 0) s_am[wid] = am;
  __syncthreads();
  float row_am = s_am[0];
  #pragma unroll
  for (int w = 1; w < 8; ++w) row_am = fmaxf(row_am, s_am[w]);
  const float sc = fmaxf((row_am * 0.85f) * (1.0f / 7.0f), 1e-8f);
  const float isc = 1.0f / sc;

  for (int b = wid; b < nblks; b += 8) {
    const int b32 = (b << 3) + (lane >> 2);
    const float sc32 = static_cast<float>(ssc[b32]);
    union { uint2 u2; int8_t b8[8]; } qv;
    qv.u2 = *reinterpret_cast<const uint2*>(srow + (b << 8) + (lane << 3));
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = static_cast<float>(qv.b8[i]) * sc32;
    rdna35_warp_fwht_256(v, lane);
    uint32_t pk = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
      pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    reinterpret_cast<uint32_t*>(drow)[(b << 5) + lane] = pk;
    if (lane == 0) reinterpret_cast<_Float16*>(drow + d_sc_off)[b] = static_cast<_Float16>(sc);
  }
}

// On-load 1-Scale-Per-Row GPU Converter: GGML_BF16 [rows, cols] (cols%256==0) -> GGML_I4_H 1-scale (for hc_inject!)
__global__ __launch_bounds__(256)
void k_rdna35_convert_bf16_to_i4h_256_1sc(
    const uint16_t* __restrict__ src,
    uint8_t* __restrict__ dst, int32_t dst_rb,
    int32_t rows, int32_t cols) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) return;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int nblks = cols >> 8;
  const uint16_t* srow = src + static_cast<size_t>(r) * cols;
  uint8_t* drow = dst + static_cast<size_t>(r) * dst_rb;
  const int d_sc_off = i4h_scale_off(cols);

  __shared__ float s_am[8];
  float am = 0.0f;
  for (int b = wid; b < nblks; b += 8) {
    const uint4 bu = *reinterpret_cast<const uint4*>(srow + (b << 8) + (lane << 3));
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.w));
    float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
    rdna35_warp_fwht_256(v, lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
  if (lane == 0) s_am[wid] = am;
  __syncthreads();
  float row_am = s_am[0];
  #pragma unroll
  for (int w = 1; w < 8; ++w) row_am = fmaxf(row_am, s_am[w]);
  const float sc = fmaxf((row_am * 0.85f) * (1.0f / 7.0f), 1e-8f);
  const float isc = 1.0f / sc;

  for (int b = wid; b < nblks; b += 8) {
    const uint4 bu = *reinterpret_cast<const uint4*>(srow + (b << 8) + (lane << 3));
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.w));
    float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
    rdna35_warp_fwht_256(v, lane);
    uint32_t pk = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
      pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    reinterpret_cast<uint32_t*>(drow)[(b << 5) + lane] = pk;
    if (lane == 0) reinterpret_cast<_Float16*>(drow + d_sc_off)[b] = static_cast<_Float16>(sc);
  }
}


// On-load GPU Converter: GGML_Q8_P [rows, cols] (cols%256==0) -> GGML_I4_H (H256, rb = i4h_row_bytes(cols))
__global__ __launch_bounds__(256)
void k_rdna35_convert_q8p_to_i4h_256(
    const uint8_t* __restrict__ src, int32_t src_rb,
    uint8_t* __restrict__ dst, int32_t dst_rb,
    int32_t rows, int32_t cols) {
  const int nblks = cols >> 8;
  const int64_t wid_g = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wid_g >= static_cast<int64_t>(rows) * nblks) return;
  const int r = static_cast<int>(wid_g / nblks);
  const int b = static_cast<int>(wid_g - static_cast<int64_t>(r) * nblks);
  const uint8_t* srow = src + static_cast<size_t>(r) * src_rb;
  uint8_t* drow = dst + static_cast<size_t>(r) * dst_rb;
  const int b32 = (b << 3) + (lane >> 2);
  const float sc32 = static_cast<float>(reinterpret_cast<const _Float16*>(srow + q8p_scale_off(cols))[b32]);
  union { uint2 u2; int8_t b8[8]; } qv;
  qv.u2 = *reinterpret_cast<const uint2*>(srow + (b << 8) + (lane << 3));
  float v[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = static_cast<float>(qv.b8[i]) * sc32;
  rdna35_warp_fwht_256(v, lane);
  float am = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
  const float sc = fmaxf((am * 0.85f) * (1.0f / 7.0f), 1e-8f);
  const float isc = 1.0f / sc;
  uint32_t pk = 0u;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
    pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
  }
  reinterpret_cast<uint32_t*>(drow)[(b << 5) + lane] = pk;
  if (lane == 0) reinterpret_cast<_Float16*>(drow + i4h_scale_off(cols))[b] = static_cast<_Float16>(sc);
}

// On-load GPU Converter: GGML_Q8_P [rows, 320] -> H64 1-scale-per-row I4_H (dst_rb = 176 B: 160B nibbles + 2B fp16 scale + pad)
__global__ __launch_bounds__(256)
void k_rdna35_convert_q8p_to_i4h_h64_1sc(
    const uint8_t* __restrict__ src, int32_t src_rb,
    uint8_t* __restrict__ dst, int32_t dst_rb,
    int32_t rows, int32_t cols) {
  const int r = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const int nblks = cols >> 6;  // 5 for cols=320
  const uint8_t* srow = src + static_cast<size_t>(r) * src_rb;
  uint8_t* drow = dst + static_cast<size_t>(r) * dst_rb;
  const _Float16* ssc = reinterpret_cast<const _Float16*>(srow + q8p_scale_off(cols));
  float v[8][2];
  float am = 0.0f;
  for (int b = 0; b < nblks; ++b) {
    const int b32 = (b << 1) + (lane >> 4);
    const float sc32 = static_cast<float>(ssc[b32]);
    const int8_t* qp = reinterpret_cast<const int8_t*>(srow + (b << 6) + (lane << 1));
    v[b][0] = static_cast<float>(qp[0]) * sc32;
    v[b][1] = static_cast<float>(qp[1]) * sc32;
    rdna35_warp_fwht_64(v[b], lane);
    am = fmaxf(am, fmaxf(fabsf(v[b][0]), fabsf(v[b][1])));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
  const float sc = fmaxf((am * 0.90f) * (1.0f / 7.0f), 1e-8f);
  const float isc = 1.0f / sc;
  for (int b = 0; b < nblks; ++b) {
    const int q0 = __float2int_rn(fminf(fmaxf(v[b][0] * isc, -7.0f), 7.0f));
    const int q1 = __float2int_rn(fminf(fmaxf(v[b][1] * isc, -7.0f), 7.0f));
    const uint32_t p8 = (static_cast<uint32_t>(q0) & 0xFu) | ((static_cast<uint32_t>(q1) & 0xFu) << 4);
    const uint32_t p16 = p8 | (__shfl_xor(p8, 1, 32) << 8);
    const uint32_t p32 = p16 | (__shfl_xor(p16, 2, 32) << 16);
    if ((lane & 3) == 0) reinterpret_cast<uint32_t*>(drow)[(b << 3) + (lane >> 2)] = p32;
  }
  if (lane == 0) reinterpret_cast<_Float16*>(drow + (cols >> 1))[0] = static_cast<_Float16>(sc);
}

// On-load GPU Converter: GGML_NVFP4 [rows, src_rb] -> GGML_I4_H [rows, dst_rb]
// 1 warp = 1 Hadamard block (256 if cols%256==0 else 128). Converts 5.35 GiB in <0.25s!
__global__ __launch_bounds__(256)
void k_rdna35_convert_nvfp4_to_i4h(
    const uint8_t* __restrict__ src, int32_t src_rb,
    uint8_t* __restrict__ dst, int32_t dst_rb,
    int32_t rows, int32_t cols) {
  const bool is256 = ((cols & 255) == 0);
  const int blk = is256 ? 256 : 128;
  const int nblks = cols / blk;
  const int64_t wid_g = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wid_g >= static_cast<int64_t>(rows) * nblks) return;
  const int r = static_cast<int>(wid_g / nblks);
  const int b = static_cast<int>(wid_g - static_cast<int64_t>(r) * nblks);

  const uint8_t* srow = src + static_cast<size_t>(r) * src_rb;
  uint8_t* drow = dst + static_cast<size_t>(r) * dst_rb;
  const int s_sc_off = nvfp4_scale_off(cols);
  const float s2 = *reinterpret_cast<const float*>(srow + nvfp4_s2_off(cols));
  const int d_sc_off = i4h_scale_off(cols);

  if (is256) {
    // 256 elems = 16 block16s -> lane owns 8 elems = half of one block16 (b16 = b*16 + (lane >> 1))
    const int b16 = (b << 4) + (lane >> 1);
    const float sc16 = rdna35_fast_e4m3_pos(srow[s_sc_off + b16]) * s2;
    const uint32_t qw = *reinterpret_cast<const uint32_t*>(srow + (b << 7) + (lane << 2));
    float v[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint8_t byte = static_cast<uint8_t>(qw >> (i * 8));
      v[i * 2 + 0] = e2m1_nibble_to_fp32(byte & 0x0Fu) * sc16;
      v[i * 2 + 1] = e2m1_nibble_to_fp32(byte >> 4) * sc16;
    }
    rdna35_warp_fwht_256(v, lane);
    float am = 0.0f, ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { am = fmaxf(am, fabsf(v[i])); ss = fmaf(v[i], v[i], ss); }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      am = fmaxf(am, __shfl_xor(am, off, 32));
      ss += __shfl_xor(ss, off, 32);
    }
    // V15: Best-of-2 LS-MSE per-block scale (Gaussian 0.3352*rms vs am*0.90/7 + exact LS refit)
    const float rms = sqrtf(ss * (1.0f / 256.0f));
    const float cand[2] = { fmaxf(rms * 0.3352f, 1e-8f), fmaxf((am * 0.90f) * (1.0f / 7.0f), 1e-8f) };
    float best_err = 1e38f, best_sc = cand[1];
    #pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
      const float ic = 1.0f / cand[ci];
      float num = 0.0f, den = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float qf = static_cast<float>(__float2int_rn(fminf(fmaxf(v[i] * ic, -7.0f), 7.0f)));
        num = fmaf(v[i], qf, num);
        den = fmaf(qf, qf, den);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) { num += __shfl_xor(num, off, 32); den += __shfl_xor(den, off, 32); }
      const float sc_ls = (den > 0.0f) ? fmaxf(num / den, 1e-8f) : cand[ci];
      const float isc_ls = 1.0f / sc_ls;
      float err = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float qf = static_cast<float>(__float2int_rn(fminf(fmaxf(v[i] * isc_ls, -7.0f), 7.0f)));
        const float d = v[i] - qf * sc_ls;
        err = fmaf(d, d, err);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) err += __shfl_xor(err, off, 32);
      if (err < best_err) { best_err = err; best_sc = sc_ls; }
    }
    const _Float16 sc_h = static_cast<_Float16>(best_sc);
    const float sc = fmaxf(static_cast<float>(sc_h), 1e-8f);
    const float isc = 1.0f / sc;
    uint32_t pk = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
      pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    reinterpret_cast<uint32_t*>(drow)[(b << 5) + lane] = pk;
    if (lane == 0) reinterpret_cast<_Float16*>(drow + d_sc_off)[b] = sc_h;
  } else {
    // 128 elems = 8 block16s -> lane owns 4 elems = quarter of one block16 (b16 = b*8 + (lane >> 2))
    const int b16 = (b << 3) + (lane >> 2);
    const float sc16 = rdna35_fast_e4m3_pos(srow[s_sc_off + b16]) * s2;
    const uint16_t qw = *reinterpret_cast<const uint16_t*>(srow + (b << 6) + (lane << 1));
    float v[4];
    v[0] = e2m1_nibble_to_fp32(qw & 0x0Fu) * sc16;
    v[1] = e2m1_nibble_to_fp32((qw >> 4) & 0x0Fu) * sc16;
    v[2] = e2m1_nibble_to_fp32((qw >> 8) & 0x0Fu) * sc16;
    v[3] = e2m1_nibble_to_fp32((qw >> 12) & 0x0Fu) * sc16;
    rdna35_warp_fwht_128(v, lane);
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      am = fmaxf(am, __shfl_xor(am, off, 32));
      ss += __shfl_xor(ss, off, 32);
    }
    // V15: Best-of-2 LS-MSE per-block scale (Gaussian 0.3352*rms vs am*0.90/7 + exact LS refit)
    const float rms = sqrtf(ss * (1.0f / 128.0f));
    const float cand[2] = { fmaxf(rms * 0.3352f, 1e-8f), fmaxf((am * 0.90f) * (1.0f / 7.0f), 1e-8f) };
    float best_err = 1e38f, best_sc = cand[1];
    #pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
      const float ic = 1.0f / cand[ci];
      float num = 0.0f, den = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float qf = static_cast<float>(__float2int_rn(fminf(fmaxf(v[i] * ic, -7.0f), 7.0f)));
        num = fmaf(v[i], qf, num);
        den = fmaf(qf, qf, den);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) { num += __shfl_xor(num, off, 32); den += __shfl_xor(den, off, 32); }
      const float sc_ls = (den > 0.0f) ? fmaxf(num / den, 1e-8f) : cand[ci];
      const float isc_ls = 1.0f / sc_ls;
      float err = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float qf = static_cast<float>(__float2int_rn(fminf(fmaxf(v[i] * isc_ls, -7.0f), 7.0f)));
        const float d = v[i] - qf * sc_ls;
        err = fmaf(d, d, err);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) err += __shfl_xor(err, off, 32);
      if (err < best_err) { best_err = err; best_sc = sc_ls; }
    }
    const _Float16 sc_h = static_cast<_Float16>(best_sc);
    const float sc = fmaxf(static_cast<float>(sc_h), 1e-8f);
    const float isc = 1.0f / sc;
    uint32_t h16 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
      h16 |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    const uint32_t hi16 = __shfl_xor(h16, 1, 32);
    if ((lane & 1) == 0) {
      reinterpret_cast<uint32_t*>(drow)[(b << 4) + (lane >> 1)] = h16 | (hi16 << 16);
    }
    if (lane == 0) reinterpret_cast<_Float16*>(drow + d_sc_off)[b] = sc_h;
  }
}

// Fast Zero-LDS Activation Quantizer: F32 or F16 [M, K] -> H256/H128 packed INT4 [M, K/2] + _Float16 scales [M, K/blk]
template <bool SRC_F16, int BLK, bool SRC_BF16 = false>
__global__ __launch_bounds__(256)
void k_rdna35_quant_act_to_i4h(
    const void* __restrict__ src,
    uint32_t* __restrict__ dst_q,
    _Float16* __restrict__ dst_s,
    int32_t M, int32_t K) {
  const int nblks = K / BLK;
  const int64_t wid_g = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wid_g >= static_cast<int64_t>(M) * nblks) return;
  const int m = static_cast<int>(wid_g / nblks);
  const int b = static_cast<int>(wid_g - static_cast<int64_t>(m) * nblks);

  if constexpr (BLK == 256) {
    float v[8];
    if constexpr (SRC_F16) {
      const uint4 hu = reinterpret_cast<const uint4*>(
          reinterpret_cast<const _Float16*>(src) + static_cast<size_t>(m) * K + (b << 8))[lane];
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hu.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&hu.w));
      v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
      v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
    } else if constexpr (SRC_BF16) {
      const uint4 hu = reinterpret_cast<const uint4*>(
          reinterpret_cast<const uint16_t*>(src) + static_cast<size_t>(m) * K + (b << 8))[lane];
      const uint32_t w[4] = {hu.x, hu.y, hu.z, hu.w};
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t u0 = (w[i] & 0xFFFFu) << 16, u1 = w[i] & 0xFFFF0000u;
        v[i * 2 + 0] = __uint_as_float(u0);
        v[i * 2 + 1] = __uint_as_float(u1);
      }
    } else {
      const float4* sp = reinterpret_cast<const float4*>(
          reinterpret_cast<const float*>(src) + static_cast<size_t>(m) * K + (b << 8));
      const float4 a = sp[lane * 2 + 0], c = sp[lane * 2 + 1];
      v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
      v[4] = c.x; v[5] = c.y; v[6] = c.z; v[7] = c.w;
    }
    rdna35_warp_fwht_256(v, lane);
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    const float sc = fmaxf((am * 0.85f) * (1.0f / 7.0f), 1e-8f);
    const float isc = 1.0f / sc;
    uint32_t pk = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
      pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    dst_q[static_cast<size_t>(m) * (K >> 3) + (b << 5) + lane] = pk;
    if (lane == 0) dst_s[static_cast<size_t>(m) * nblks + b] = static_cast<_Float16>(sc);
  } else {
    float v[4];
    if constexpr (SRC_F16) {
      const uint2 hu = reinterpret_cast<const uint2*>(
          reinterpret_cast<const _Float16*>(src) + static_cast<size_t>(m) * K + (b << 7))[lane];
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
      v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
    } else if constexpr (SRC_BF16) {
      const uint2 hu = reinterpret_cast<const uint2*>(
          reinterpret_cast<const uint16_t*>(src) + static_cast<size_t>(m) * K + (b << 7))[lane];
      v[0] = __uint_as_float((hu.x & 0xFFFFu) << 16);
      v[1] = __uint_as_float(hu.x & 0xFFFF0000u);
      v[2] = __uint_as_float((hu.y & 0xFFFFu) << 16);
      v[3] = __uint_as_float(hu.y & 0xFFFF0000u);
    } else {
      const float4 a = reinterpret_cast<const float4*>(
          reinterpret_cast<const float*>(src) + static_cast<size_t>(m) * K + (b << 7))[lane];
      v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    }
    rdna35_warp_fwht_128(v, lane);
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    const float sc = fmaxf((am * 0.90f) * (1.0f / 7.0f), 1e-8f);
    const float isc = 1.0f / sc;
    uint32_t h16 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
      h16 |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    const uint32_t hi16 = __shfl_xor(h16, 1, 32);
    if ((lane & 1) == 0) {
      dst_q[static_cast<size_t>(m) * (K >> 3) + (b << 4) + (lane >> 1)] = h16 | (hi16 << 16);
    }
    if (lane == 0) dst_s[static_cast<size_t>(m) * nblks + b] = static_cast<_Float16>(sc);
  }
}

// Fast 1-Scale-Per-Row H256 Activation Quantizer (1 CTA = 1 row; single-pass for K<=4096, 2-pass for K>4096!)
// Replicates row scale across all nblks slots so both 1-scale turbo WMMA and legacy per-block readers work identically!
template <bool SRC_F16, bool SRC_BF16 = false, bool SRC_I8 = false>
__global__ __launch_bounds__(256)
void k_rdna35_quant_act_to_i4h_256_1sc(
    const void* __restrict__ src,
    uint32_t* __restrict__ dst_q,
    _Float16* __restrict__ dst_s,
    int32_t M, int32_t K,
    int8_t* __restrict__ dst_i8 = nullptr,
    _Float16* __restrict__ dst_i8_s = nullptr,
    const float* __restrict__ sg_w = nullptr,
    float* __restrict__ sg_out = nullptr,
    int32_t is_neutr = 0,
    FastSplineTables tbl = {},
    float* __restrict__ d_ex = nullptr,
    float* __restrict__ d_tl = nullptr,
    const _Float16* __restrict__ src_i8_s = nullptr) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int nblks = K >> 8;
  __shared__ float s_am[8];
  __shared__ float s_sg[8];

  float sg_dot = 0.0f;
  auto load_fwht = [&](int b, float v[8]) {
    if constexpr (SRC_I8) {
      const float bs = static_cast<float>(src_i8_s[static_cast<size_t>(m) * (K >> 7) + (b << 1) + (lane >> 4)]);
      union { uint2 u2; int8_t q[8]; } iu;
      iu.u2 = reinterpret_cast<const uint2*>(
          reinterpret_cast<const int8_t*>(src) + static_cast<size_t>(m) * K + (b << 8))[lane];
      #pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = static_cast<float>(iu.q[i]) * bs;
    } else if constexpr (SRC_BF16) {
      const uint4 bu = reinterpret_cast<const uint4*>(
          reinterpret_cast<const __nv_bfloat16*>(src) + static_cast<size_t>(m) * K + (b << 8))[lane];
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.w));
      v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
      v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
    } else if constexpr (SRC_F16) {
      const uint4 hu = reinterpret_cast<const uint4*>(
          reinterpret_cast<const _Float16*>(src) + static_cast<size_t>(m) * K + (b << 8))[lane];
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hu.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&hu.w));
      v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
      v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
    } else {
      const float4* sp = reinterpret_cast<const float4*>(
          reinterpret_cast<const float*>(src) + static_cast<size_t>(m) * K + (b << 8));
      const float4 a = sp[lane * 2 + 0], c = sp[lane * 2 + 1];
      v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
      v[4] = c.x; v[5] = c.y; v[6] = c.z; v[7] = c.w;
    }
    if (sg_w != nullptr) {
      const float4* wp = reinterpret_cast<const float4*>(sg_w + (b << 8));
      const float4 w0 = __ldg(&wp[lane * 2 + 0]);
      const float4 w1 = __ldg(&wp[lane * 2 + 1]);
      sg_dot = fmaf(w0.x, v[0], fmaf(w0.y, v[1], fmaf(w0.z, v[2], fmaf(w0.w, v[3],
               fmaf(w1.x, v[4], fmaf(w1.y, v[5], fmaf(w1.z, v[6], fmaf(w1.w, v[7], sg_dot))))))));
    }
    rdna35_warp_fwht_256(v, lane);
  };

  if (nblks <= 16) {
    float v0[8], v1[8];
    float am = 0.0f;
    if (wid < nblks) {
      load_fwht(wid, v0);
      #pragma unroll
      for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v0[i]));
    }
    if (wid + 8 < nblks) {
      load_fwht(wid + 8, v1);
      #pragma unroll
      for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v1[i]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    if (sg_w != nullptr) {
      sg_dot = warp_reduce_sum(sg_dot);
      if (lane == 0) s_sg[wid] = sg_dot;
    }
    if (lane == 0) s_am[wid] = am;
    __syncthreads();
    if (sg_w != nullptr && sg_out != nullptr && tid == 0) {
      const float tot = (s_sg[0] + s_sg[1]) + (s_sg[2] + s_sg[3]) + (s_sg[4] + s_sg[5]) + (s_sg[6] + s_sg[7]);
      float ex = 0.0f, tl = 0.0f;
      const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
      sg_out[m] = eval1_sigmoid_bl_l1_nofb(is_neutr, tot, sig_r, tbl, &ex, &tl);
      if (is_neutr) {
        if (ex != 0.0f) atomicAdd(d_ex + CH_MOE_MLP, ex);
        if (tl != 0.0f) atomicAdd(d_tl + CH_MOE_MLP, tl);
      }
    }
    float row_am = s_am[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) row_am = fmaxf(row_am, s_am[w]);
    const float sc = fmaxf((row_am * 0.85f) * (1.0f / 7.0f), 1e-8f);
    const float isc = 1.0f / sc;
    if (wid < nblks) {
      uint32_t pk = 0u;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int q = __float2int_rn(fminf(fmaxf(v0[i] * isc, -7.0f), 7.0f));
        pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
      }
      dst_q[static_cast<size_t>(m) * (K >> 3) + (wid << 5) + lane] = pk;
      if (lane == 0) dst_s[static_cast<size_t>(m) * nblks + wid] = static_cast<_Float16>(sc);
    }
    if (wid + 8 < nblks) {
      uint32_t pk = 0u;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int q = __float2int_rn(fminf(fmaxf(v1[i] * isc, -7.0f), 7.0f));
        pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
      }
      dst_q[static_cast<size_t>(m) * (K >> 3) + ((wid + 8) << 5) + lane] = pk;
      if (lane == 0) dst_s[static_cast<size_t>(m) * nblks + wid + 8] = static_cast<_Float16>(sc);
    }
    if (dst_i8 != nullptr) {
      const float sc8 = fmaxf(row_am * (1.0f / 127.0f), 1e-8f);
      const float isc8 = 1.0f / sc8;
      auto emit_i8 = [&](int blk, const float vv[8]) {
        uint32_t lo32 = 0u, hi32 = 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int q0 = max(-127, min(127, __float2int_rn(vv[i] * isc8)));
          const int q1 = max(-127, min(127, __float2int_rn(vv[i + 4] * isc8)));
          lo32 |= (static_cast<uint32_t>(q0) & 0xFFu) << (i * 8);
          hi32 |= (static_cast<uint32_t>(q1) & 0xFFu) << (i * 8);
        }
        reinterpret_cast<uint2*>(dst_i8 + static_cast<size_t>(m) * K + (blk << 8))[lane] = make_uint2(lo32, hi32);
      };
      if (wid < nblks) emit_i8(wid, v0);
      if (wid + 8 < nblks) emit_i8(wid + 8, v1);
      if (tid == 0 && dst_i8_s != nullptr) dst_i8_s[m] = static_cast<_Float16>(sc8);
    }
  } else {
    float am = 0.0f;
    for (int b = wid; b < nblks; b += 8) {
      float v[8];
      load_fwht(b, v);
      #pragma unroll
      for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    if (lane == 0) s_am[wid] = am;
    __syncthreads();
    float row_am = s_am[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) row_am = fmaxf(row_am, s_am[w]);
    const float sc = fmaxf((row_am * 0.85f) * (1.0f / 7.0f), 1e-8f);
    const float isc = 1.0f / sc;
    for (int b = wid; b < nblks; b += 8) {
      float v[8];
      load_fwht(b, v);
      uint32_t pk = 0u;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
        pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
      }
      dst_q[static_cast<size_t>(m) * (K >> 3) + (b << 5) + lane] = pk;
      if (lane == 0) dst_s[static_cast<size_t>(m) * nblks + b] = static_cast<_Float16>(sc);
    }
  }
}

// Wave 7F: Convert BF16 matrix [N, K] (K % 256 == 0, K <= 4096) to H256 Hadamard INT8 (I8_H, cos > 0.99998!)
__global__ __launch_bounds__(256)
void k_rdna35_quant_rows_bf16_to_i8h_256(
    const void* __restrict__ src_bf16,
    int8_t* __restrict__ dst_i8,
    _Float16* __restrict__ dst_s,
    int32_t N, int32_t K) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= N) return;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int nblks = K >> 8;
  __shared__ float s_am[8];
  auto load_fwht = [&](int b, float v[8]) {
    const uint4 bu = reinterpret_cast<const uint4*>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16) + static_cast<size_t>(r) * K + (b << 8))[lane];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.w));
    v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
    v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
    rdna35_warp_fwht_256(v, lane);
  };
  float v0[8], v1[8];
  float am = 0.0f;
  if (wid < nblks) {
    load_fwht(wid, v0);
    #pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v0[i])); }
  if (wid + 8 < nblks) {
    load_fwht(wid + 8, v1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v1[i])); }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
  if (lane == 0) s_am[wid] = am;
  __syncthreads();
  float row_am = s_am[0];
  #pragma unroll
  for (int w = 1; w < 8; ++w) row_am = fmaxf(row_am, s_am[w]);
  const float sc8 = fmaxf(row_am * (1.0f / 127.0f), 1e-8f);
  const float isc8 = 1.0f / sc8;
  auto emit_i8 = [&](int blk, const float vv[8]) {
    uint32_t lo32 = 0u, hi32 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q0 = max(-127, min(127, __float2int_rn(vv[i] * isc8)));
      const int q1 = max(-127, min(127, __float2int_rn(vv[i + 4] * isc8)));
      lo32 |= (static_cast<uint32_t>(q0) & 0xFFu) << (i * 8);
      hi32 |= (static_cast<uint32_t>(q1) & 0xFFu) << (i * 8);
    }
    reinterpret_cast<uint2*>(dst_i8 + static_cast<size_t>(r) * K + (blk << 8))[lane] = make_uint2(lo32, hi32);
  };
  if (wid < nblks) emit_i8(wid, v0);
  if (wid + 8 < nblks) emit_i8(wid + 8, v1);
  if (tid == 0) dst_s[r] = static_cast<_Float16>(sc8);
}

// Fast 1-Scale-Per-Row Activation Quantizer (1 warp = 1 row of K<=1024, K%128==0, e.g. inter=640 or 768)
// Replicates row scale across all nblks slots so both 1-scale WMMA and legacy fdot2 readers work identically!
// Wave 7F + Wave 11: Supports SRC_I8=true (per-64-col INT8 input -> 2x less DRAM read!) AND IS_256=true (inter=768 H256!)
template <bool SRC_F16, bool SRC_I8 = false, bool I8_BLK64 = false, bool IS_256 = false>
__global__ __launch_bounds__(256)
void k_rdna35_quant_act_to_i4h_1sc(
    const void* __restrict__ src,
    uint32_t* __restrict__ dst_q,
    _Float16* __restrict__ dst_s,
    int32_t M, int32_t K,
    const _Float16* __restrict__ src_i8_s = nullptr) {
  const int m = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (m >= M) return;
  if constexpr (IS_256) {
    const int nblks = K >> 8;  // <= 4 (e.g. 3 for inter=768)
    float v[4][8];
    float am = 0.0f;
    for (int b = 0; b < nblks; ++b) {
      if constexpr (SRC_I8) {
        const float bs = I8_BLK64
            ? static_cast<float>(src_i8_s[static_cast<size_t>(m) * (K >> 6) + (b << 2) + (lane >> 3)])
            : static_cast<float>(src_i8_s[static_cast<size_t>(m) * (K >> 7) + (b << 1) + (lane >> 4)]);
        const uint2 iu = reinterpret_cast<const uint2*>(
            reinterpret_cast<const int8_t*>(src) + static_cast<size_t>(m) * K + (b << 8))[lane];
        v[b][0] = static_cast<float>(static_cast<int8_t>(iu.x & 0xFFu)) * bs;
        v[b][1] = static_cast<float>(static_cast<int8_t>((iu.x >> 8) & 0xFFu)) * bs;
        v[b][2] = static_cast<float>(static_cast<int8_t>((iu.x >> 16) & 0xFFu)) * bs;
        v[b][3] = static_cast<float>(static_cast<int8_t>(iu.x >> 24)) * bs;
        v[b][4] = static_cast<float>(static_cast<int8_t>(iu.y & 0xFFu)) * bs;
        v[b][5] = static_cast<float>(static_cast<int8_t>((iu.y >> 8) & 0xFFu)) * bs;
        v[b][6] = static_cast<float>(static_cast<int8_t>((iu.y >> 16) & 0xFFu)) * bs;
        v[b][7] = static_cast<float>(static_cast<int8_t>(iu.y >> 24)) * bs;
      } else if constexpr (SRC_F16) {
        const uint4 hu = reinterpret_cast<const uint4*>(
            reinterpret_cast<const _Float16*>(src) + static_cast<size_t>(m) * K + (b << 8))[lane];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hu.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&hu.w));
        v[b][0] = f0.x; v[b][1] = f0.y; v[b][2] = f1.x; v[b][3] = f1.y;
        v[b][4] = f2.x; v[b][5] = f2.y; v[b][6] = f3.x; v[b][7] = f3.y;
      } else {
        const float4* sp = reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(src) + static_cast<size_t>(m) * K + (b << 8));
        const float4 a = sp[(lane << 1) + 0];
        const float4 c = sp[(lane << 1) + 1];
        v[b][0] = a.x; v[b][1] = a.y; v[b][2] = a.z; v[b][3] = a.w;
        v[b][4] = c.x; v[b][5] = c.y; v[b][6] = c.z; v[b][7] = c.w;
      }
      rdna35_warp_fwht_256(v[b], lane);
      #pragma unroll
      for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[b][i]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    const float sc = fmaxf((am * 0.85f) * (1.0f / 7.0f), 1e-8f);
    const float isc = 1.0f / sc;
    for (int b = 0; b < nblks; ++b) {
      uint32_t pk = 0u;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int q = __float2int_rn(fminf(fmaxf(v[b][i] * isc, -7.0f), 7.0f));
        pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
      }
      dst_q[static_cast<size_t>(m) * (K >> 3) + (b << 5) + lane] = pk;
      if (lane == 0) dst_s[static_cast<size_t>(m) * nblks + b] = static_cast<_Float16>(sc);
    }
    return;
  }
  const int nblks = K >> 7;
  float v[8][4];
  float am = 0.0f;
  for (int b = 0; b < nblks; ++b) {
    if constexpr (SRC_I8) {
      const float bs = I8_BLK64
          ? static_cast<float>(src_i8_s[static_cast<size_t>(m) * (nblks << 1) + (b << 1) + (lane >> 4)])
          : static_cast<float>(src_i8_s[static_cast<size_t>(m) * nblks + b]);
      const uint32_t iu = reinterpret_cast<const uint32_t*>(
          reinterpret_cast<const int8_t*>(src) + static_cast<size_t>(m) * K + (b << 7))[lane];
      v[b][0] = static_cast<float>(static_cast<int8_t>(iu & 0xFFu)) * bs;
      v[b][1] = static_cast<float>(static_cast<int8_t>((iu >> 8) & 0xFFu)) * bs;
      v[b][2] = static_cast<float>(static_cast<int8_t>((iu >> 16) & 0xFFu)) * bs;
      v[b][3] = static_cast<float>(static_cast<int8_t>(iu >> 24)) * bs;
    } else if constexpr (SRC_F16) {
      const uint2 hu = reinterpret_cast<const uint2*>(
          reinterpret_cast<const _Float16*>(src) + static_cast<size_t>(m) * K + (b << 7))[lane];
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
      v[b][0] = f0.x; v[b][1] = f0.y; v[b][2] = f1.x; v[b][3] = f1.y;
    } else {
      const float4 a = reinterpret_cast<const float4*>(
          reinterpret_cast<const float*>(src) + static_cast<size_t>(m) * K + (b << 7))[lane];
      v[b][0] = a.x; v[b][1] = a.y; v[b][2] = a.z; v[b][3] = a.w;
    }
    rdna35_warp_fwht_128(v[b], lane);
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v[b][0]), fabsf(v[b][1])), fmaxf(fabsf(v[b][2]), fabsf(v[b][3]))));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
  const float sc = fmaxf((am * 0.90f) * (1.0f / 7.0f), 1e-8f);
  const float isc = 1.0f / sc;
  for (int b = 0; b < nblks; ++b) {
    uint32_t h16 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(v[b][i] * isc, -7.0f), 7.0f));
      h16 |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    const uint32_t hi16 = __shfl_xor(h16, 1, 32);
    if ((lane & 1) == 0) {
      dst_q[static_cast<size_t>(m) * (K >> 3) + (b << 4) + (lane >> 1)] = h16 | (hi16 << 16);
    }
    if (lane == 0) dst_s[static_cast<size_t>(m) * nblks + b] = static_cast<_Float16>(sc);
  }
}

// Fused NeuTR SiLU + H64 1-Scale-Per-Row Quantizer for hc_lo FP16 [M, 320] -> (lo_q [M, 40], lo_s [M])
__global__ __launch_bounds__(256)
void k_rdna35_silu_quant_f16_to_i4h_h64_1sc(
    const _Float16* __restrict__ src_h,
    uint32_t* __restrict__ dst_q,
    _Float16* __restrict__ dst_s,
    int32_t M, int32_t K,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
  const int m = static_cast<int>(blockIdx.x) * 8 + wid;
  float ex = 0.0f, tl = 0.0f;
  if (m < M) {
    const int nblks = K >> 6;  // 5 for K=320
    const _Float16* row = src_h + static_cast<size_t>(m) * K;
    float v[8][2];
    float am = 0.0f;
    if (nblks == 5) {
      float v8[8], v4[4];
      #pragma unroll
      for (int b = 0; b < 4; ++b) {
        const __half2 h2 = *reinterpret_cast<const __half2*>(row + (b << 6) + (lane << 1));
        const float2 f2 = __half22float2(h2);
        v8[b * 2 + 0] = f2.x; v8[b * 2 + 1] = f2.y;
      }
      {
        const __half2 h2 = *reinterpret_cast<const __half2*>(row + (4 << 6) + (lane << 1));
        const float2 f2 = __half22float2(h2);
        v4[0] = f2.x; v4[1] = f2.y; v4[2] = 0.0f; v4[3] = 0.0f;
      }
      eval8_silu_flat_l1_nofb(is_neutr, v8, silu_r, tbl, &ex, &tl);
      eval4_silu_flat_l1_nofb(is_neutr, v4, silu_r, tbl, &ex, &tl);
      #pragma unroll
      for (int b = 0; b < 4; ++b) {
        v[b][0] = v8[b * 2 + 0]; v[b][1] = v8[b * 2 + 1];
        rdna35_warp_fwht_64(v[b], lane);
        am = fmaxf(am, fmaxf(fabsf(v[b][0]), fabsf(v[b][1])));
      }
      v[4][0] = v4[0]; v[4][1] = v4[1];
      rdna35_warp_fwht_64(v[4], lane);
      am = fmaxf(am, fmaxf(fabsf(v[4][0]), fabsf(v[4][1])));
    } else {
      for (int b = 0; b < nblks; ++b) {
        const __half2 h2 = *reinterpret_cast<const __half2*>(row + (b << 6) + (lane << 1));
        const float2 f2 = __half22float2(h2);
        float v4[4] = {f2.x, f2.y, 0.0f, 0.0f};
        eval4_silu_flat_l1_nofb(is_neutr, v4, silu_r, tbl, &ex, &tl);
        v[b][0] = v4[0]; v[b][1] = v4[1];
        rdna35_warp_fwht_64(v[b], lane);
        am = fmaxf(am, fmaxf(fabsf(v[b][0]), fabsf(v[b][1])));
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    const float sc = fmaxf((am * 0.90f) * (1.0f / 7.0f), 1e-8f);
    const float isc = 1.0f / sc;
    uint32_t* dq = dst_q + static_cast<size_t>(m) * (K >> 3);
    for (int b = 0; b < nblks; ++b) {
      const int q0 = __float2int_rn(fminf(fmaxf(v[b][0] * isc, -7.0f), 7.0f));
      const int q1 = __float2int_rn(fminf(fmaxf(v[b][1] * isc, -7.0f), 7.0f));
      const uint32_t p8 = (static_cast<uint32_t>(q0) & 0xFu) | ((static_cast<uint32_t>(q1) & 0xFu) << 4);
      const uint32_t p16 = p8 | (__shfl_xor(p8, 1, 32) << 8);
      const uint32_t p32 = p16 | (__shfl_xor(p16, 2, 32) << 16);
      if ((lane & 3) == 0) dq[(b << 3) + (lane >> 2)] = p32;
    }
    if (lane == 0) dst_s[m] = static_cast<_Float16>(sc);
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SILU);
}

// Bit-exact 0x64006400u IEEE-FP16 magic-exponent unpack of 8 signed int4 weights -> 4 x f16x2!
__device__ __forceinline__ void rdna35_dequant_i4x8_f16x2(uint32_t q, rdna35_f16x2 out[4]) {
  const uint32_t u = q ^ 0x88888888u;
  constexpr rdna35_f16x2 kBias = {static_cast<_Float16>(-1032.0f), static_cast<_Float16>(-1032.0f)};
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t s = u >> (i * 8);
    const uint32_t bits = 0x64006400u | (s & 0x000Fu) | ((s & 0x00F0u) << 12);
    out[i] = (*reinterpret_cast<const rdna35_f16x2*>(&bits)) + kBias;
  }
}

__device__ __forceinline__ float rdna35_dot8_w_f16x2(const rdna35_f16x2 w[4], const rdna35_f16x2* xp) {
  float acc = rdna35_fdot2(w[0], xp[0], 0.0f);
  acc = rdna35_fdot2(w[1], xp[1], acc);
  acc = rdna35_fdot2(w[2], xp[2], acc);
  return rdna35_fdot2(w[3], xp[3], acc);
}

__device__ __forceinline__ float rdna35_dot8_i4_fdot2(uint32_t q, const rdna35_f16x2* xp) {
  rdna35_f16x2 w[4];
  rdna35_dequant_i4x8_f16x2(q, w);
  return rdna35_dot8_w_f16x2(w, xp);
}

// Wave 10B: Low-VGPR (4-VGPR w[4]) 0-LDS L1D-Cached Multi-Token I4_H Dot Helper (exact match to fdot2!)
template <int BM, bool HAS_SC = false>
__device__ __forceinline__ void rdna35_dot32_i4_fdot2_multi(
    uint4 q, const uint4* __restrict__ x4_base, int b32, size_t cols_u4, int m_cnt, float acc[BM], float w_sc = 1.0f) {
  const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
  const size_t x_off = static_cast<size_t>(b32) << 2;
  float d[BM];
  if constexpr (HAS_SC) {
    #pragma unroll
    for (int m = 0; m < BM; ++m) d[m] = 0.0f;
  }
  #pragma unroll
  for (int part = 0; part < 4; ++part) {
    rdna35_f16x2 w[4];
    rdna35_dequant_i4x8_f16x2(qw[part], w);
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < m_cnt) {
        const uint4 xv = x4_base[static_cast<size_t>(m) * cols_u4 + x_off + part];
        const float dot = rdna35_dot8_w_f16x2(w, reinterpret_cast<const rdna35_f16x2*>(&xv));
        if constexpr (HAS_SC) d[m] += dot;
        else                  acc[m] += dot;
      }
    }
  }
  if constexpr (HAS_SC) {
    #pragma unroll
    for (int m = 0; m < BM; ++m) if (m < m_cnt) acc[m] = fmaf(d[m], w_sc, acc[m]);
  }
}

// Wave 10B: Low-VGPR (4-VGPR w[4]) Indirect-Token I4_H/Q3_H Multi-Token Dot Helper (for MoE cnt > 1, 0 LDS!)
template <bool HAS_SC = false>
__device__ __forceinline__ void rdna35_dot32_i4_fdot2_toks(
    uint4 q, const uint4* __restrict__ x4_base, int b32, size_t cols_u4, const int tok[4], int rem, float acc[4], float w_sc = 1.0f) {
  const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
  const size_t x_off = static_cast<size_t>(b32) << 2;
  float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  #pragma unroll
  for (int part = 0; part < 4; ++part) {
    rdna35_f16x2 w[4];
    rdna35_dequant_i4x8_f16x2(qw[part], w);
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (t < rem) {
        const uint4 xv = x4_base[static_cast<size_t>(tok[t]) * cols_u4 + x_off + part];
        const float dot = rdna35_dot8_w_f16x2(w, reinterpret_cast<const rdna35_f16x2*>(&xv));
        if constexpr (HAS_SC) d[t] += dot;
        else                  acc[t] += dot;
      }
    }
  }
  if constexpr (HAS_SC) {
    #pragma unroll
    for (int t = 0; t < 4; ++t) if (t < rem) acc[t] = fmaf(d[t], w_sc, acc[t]);
  }
}

// Wave 10B: Low-VGPR (8-VGPR) Direct Q2_H Multi-Token Indirect Dot Helper (bit-exact to rdna35_dot32_q2h_fdot2, 0 i4 roundtrip!)
__device__ __forceinline__ void rdna35_dot32_q2h_fdot2_toks(
    uint2 p, const uint4* __restrict__ x4_base, int b32, size_t cols_u4, const int tok[4], int rem, float acc[4]) {
  constexpr rdna35_f16x2 kB = {static_cast<_Float16>(-1027.0f), static_cast<_Float16>(-1027.0f)};
  const uint32_t qh[2] = {p.x ^ 0xAAAAAAAAu, p.y ^ 0xAAAAAAAAu};
  const size_t x_off = static_cast<size_t>(b32) << 2;
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    const uint32_t qv = qh[half];
    rdna35_f16x2 we[4], wo[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t sh = i * 8;
      const uint32_t e = 0x64006400u | (((qv >> sh) & 3u) << 1) | (((qv >> (sh + 4)) & 3u) << 17);
      const uint32_t o = 0x64006400u | (((qv >> (sh + 2)) & 3u) << 1) | (((qv >> (sh + 6)) & 3u) << 17);
      we[i] = *reinterpret_cast<const rdna35_f16x2*>(&e) + kB;
      wo[i] = *reinterpret_cast<const rdna35_f16x2*>(&o) + kB;
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (t < rem) {
        const uint4* xp = x4_base + static_cast<size_t>(tok[t]) * cols_u4 + x_off + (half << 1);
        const uint4 xe = xp[0], xo = xp[1];
        acc[t] += rdna35_dot8_w_f16x2(we, reinterpret_cast<const rdna35_f16x2*>(&xe)) +
                  rdna35_dot8_w_f16x2(wo, reinterpret_cast<const rdna35_f16x2*>(&xo));
      }
    }
  }
}

// Wave 10B-v3: Exact compile-time BM (no runtime m<m_cnt branch!) 16B-uint4 L1D-cached multi-token I4_H dot helper
template <int BM, bool HAS_SC = false>
__device__ __forceinline__ void rdna35_dot32_i4_fdot2_exact(
    uint4 q, const uint4* __restrict__ x4_base, int b32, size_t cols_u4, float acc[BM], float w_sc = 1.0f) {
  const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
  const size_t x_off = static_cast<size_t>(b32) << 2;
  float d[BM];
  if constexpr (HAS_SC) {
    #pragma unroll
    for (int m = 0; m < BM; ++m) d[m] = 0.0f;
  }
  #pragma unroll
  for (int part = 0; part < 4; ++part) {
    rdna35_f16x2 w[4];
    rdna35_dequant_i4x8_f16x2(qw[part], w);
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const uint4 xv = x4_base[static_cast<size_t>(m) * cols_u4 + x_off + part];
      const float dot = rdna35_dot8_w_f16x2(w, reinterpret_cast<const rdna35_f16x2*>(&xv));
      if constexpr (HAS_SC) d[m] += dot;
      else                  acc[m] += dot;
    }
  }
  if constexpr (HAS_SC) {
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = fmaf(d[m], w_sc, acc[m]);
  }
}

__device__ __forceinline__ void rdna35_copy_f16_to_sx(
    const __half* __restrict__ src_h, rdna35_f16x2* __restrict__ dst_h2, int32_t cols, int tid) {
  const int n_u4 = cols >> 3;
  const uint4* sp = reinterpret_cast<const uint4*>(src_h);
  uint4* dp = reinterpret_cast<uint4*>(dst_h2);
  for (int i = tid; i < n_u4; i += 256) dp[i] = sp[i];
}

// Inline block Hadamard F32 -> s_x[m][K/2] FP16 helper (1 CTA cooperatively rotates [m_cnt, K] into LDS!)
__device__ __forceinline__ void rdna35_load_fwht_f32_to_sx(
    const float* __restrict__ row_f32, rdna35_f16x2* __restrict__ dst_h2,
    int32_t cols, int tid, bool use_h256) {
  const int wid = tid >> 5;
  const int lane = tid & 31;
  if (use_h256) {
    const int nb = cols >> 8;
    for (int b = wid; b < nb; b += 8) {
      const float4* sp = reinterpret_cast<const float4*>(row_f32 + (b << 8));
      const float4 a = sp[lane * 2 + 0], c = sp[lane * 2 + 1];
      float v[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
      rdna35_warp_fwht_256(v, lane);
      rdna35_f16x2* dp = dst_h2 + (b << 7) + (lane << 2);
      dp[0] = rdna35_f2_to_h2_clamped(make_float2(v[0], v[1]));
      dp[1] = rdna35_f2_to_h2_clamped(make_float2(v[2], v[3]));
      dp[2] = rdna35_f2_to_h2_clamped(make_float2(v[4], v[5]));
      dp[3] = rdna35_f2_to_h2_clamped(make_float2(v[6], v[7]));
    }
  } else {
    const int nb = cols >> 7;
    for (int b = wid; b < nb; b += 8) {
      const float4 a = reinterpret_cast<const float4*>(row_f32 + (b << 7))[lane];
      float v[4] = {a.x, a.y, a.z, a.w};
      rdna35_warp_fwht_128(v, lane);
      rdna35_f16x2* dp = dst_h2 + (b << 6) + (lane << 1);
      dp[0] = rdna35_f2_to_h2_clamped(make_float2(v[0], v[1]));
      dp[1] = rdna35_f2_to_h2_clamped(make_float2(v[2], v[3]));
    }
  }
}

// Wave 9B: 0-LDS Cached-L1D REGX M=1 Dense GGML_I4_H GEMV (202.5 GiB/s / 217.5 GB/s = 90% of wire peak!)
// 0 B LDS, 0 __syncthreads(), 8 rows/CTA x 32 lanes/row, normal cached uint4 loads, hoisted 1-scale!
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
#else
__global__ __launch_bounds__(256)
#endif
void k_rdna35_gemm_i4h_fdot2_m1_regx(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t rb,
    const __half* __restrict__ x_fwht_h, float* __restrict__ y, float scale) {
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int r = static_cast<int>(blockIdx.x) * 8 + wid;
  if (r >= rows) return;
  const uint8_t* rp = w_ptr + static_cast<size_t>(r) * rb;
  const uint4* x4_base = reinterpret_cast<const uint4*>(x_fwht_h);
  const int nb32 = cols >> 5;
  const int blk_sh32 = ((cols & 255) == 0) ? 3 : 2;
  const _Float16* sc_p = reinterpret_cast<const _Float16*>(rp + i4h_scale_off(cols));
  float acc = 0.0f;
  for (int b32 = lane; b32 < nb32; b32 += 32) {
    const uint4 q = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
    const uint4* x4 = x4_base + (b32 << 2);
    const uint4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
    const float d = rdna35_dot8_i4_fdot2(q.x, reinterpret_cast<const rdna35_f16x2*>(&x0)) +
                    rdna35_dot8_i4_fdot2(q.y, reinterpret_cast<const rdna35_f16x2*>(&x1)) +
                    rdna35_dot8_i4_fdot2(q.z, reinterpret_cast<const rdna35_f16x2*>(&x2)) +
                    rdna35_dot8_i4_fdot2(q.w, reinterpret_cast<const rdna35_f16x2*>(&x3));
    acc = fmaf(d, static_cast<float>(sc_p[b32 >> blk_sh32]), acc);
  }
  const float v = warp_reduce_sum(acc);
  if (lane == 0) y[r] = v * scale;
}

// Wave 10B-v3 (W10-V1): 16B-uint4 16w/SIMD 0-LDS Small-Batch (M=2..4) Dense GGML_I4_H GEMM (compile-time BM, 0 branch!)
template <int BM>
__global__
#ifdef STRATA_HIP_AMD
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(16, 16)))
#else
__launch_bounds__(256)
#endif
void k_rdna35_gemm_i4h_fdot2_small_regx(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t rb,
    const __half* __restrict__ x_fwht_h, int32_t m_off, int32_t m_cnt,
    float* __restrict__ y, int32_t y_stride, float scale) {
  (void)m_cnt;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int r = static_cast<int>(blockIdx.x) * 8 + wid;
  if (r >= rows) return;
  const uint8_t* rp = w_ptr + static_cast<size_t>(r) * rb;
  const uint4* x4_base = reinterpret_cast<const uint4*>(x_fwht_h + static_cast<size_t>(m_off) * cols);
  const size_t cols_u4 = static_cast<size_t>(cols) >> 3;
  const int nb32 = cols >> 5;
  const int blk_sh32 = ((cols & 255) == 0) ? 3 : 2;
  const _Float16* sc_p = reinterpret_cast<const _Float16*>(rp + i4h_scale_off(cols));
  float acc[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
  for (int b32 = lane; b32 < nb32; b32 += 32) {
    const uint4 q = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
    rdna35_dot32_i4_fdot2_exact<BM, true>(q, x4_base, b32, cols_u4, acc, static_cast<float>(sc_p[b32 >> blk_sh32]));
  }
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    const float v = warp_reduce_sum(acc[m]) * scale;
    if (lane == 0) y[static_cast<size_t>(m_off + m) * y_stride + r] = v;
  }
}

// W4A16 Dense GGML_I4_H GEMV/Small-GEMM (M = 1..8, cached loads + hoisted 1-scale!)
template <int BM>
__global__ __launch_bounds__(256)
void k_rdna35_gemm_i4h_fdot2(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t rb,
    const float* __restrict__ x_f32, int32_t m_off, int32_t m_cnt,
    float* __restrict__ y, int32_t y_stride, float scale,
    const __half* __restrict__ x_fwht_h = nullptr) {
  constexpr int K_TILE = (BM == 1) ? 6144 : ((BM <= 5) ? 2560 : 1024);
  __shared__ rdna35_f16x2 s_x[BM][K_TILE >> 1];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int r = blockIdx.x * 8 + wid;
  const bool vr = (r < rows);
  const uint8_t* rp = vr ? (w_ptr + static_cast<size_t>(r) * rb) : nullptr;
  const int sc_off = i4h_scale_off(cols);
  const int blk_shift = ((cols & 255) == 0) ? 8 : 7;
  const _Float16* sc_p = vr ? reinterpret_cast<const _Float16*>(rp + sc_off) : nullptr;

  float acc[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  for (int k0 = 0; k0 < cols; k0 += K_TILE) {
    const int k_rem = min(K_TILE, cols - k0);
    if (x_fwht_h != nullptr) {
      for (int m = 0; m < m_cnt; ++m) {
        rdna35_copy_f16_to_sx(x_fwht_h + static_cast<size_t>(m_off + m) * cols + k0, s_x[m], k_rem, tid);
      }
    } else {
      for (int m = 0; m < m_cnt; ++m) {
        rdna35_load_fwht_f32_to_sx(x_f32 + static_cast<size_t>(m_off + m) * cols + k0, s_x[m], k_rem, tid, blk_shift == 8);
      }
    }
    __syncthreads();
    if (vr) {
      const int nb32 = k_rem >> 5;
      const int b32_base = k0 >> 5;
      const int blk_sh32 = blk_shift - 5;
      if constexpr (BM == 1) {
        for (int b32 = lane; b32 < nb32; b32 += 32) {
          const int gb32 = b32_base + b32;
          const uint4 q32 = *reinterpret_cast<const uint4*>(rp + (gb32 << 4));
          const rdna35_f16x2* xp = &s_x[0][b32 << 4];
          const float d = rdna35_dot8_i4_fdot2(q32.x, xp) + rdna35_dot8_i4_fdot2(q32.y, xp + 4) +
                          rdna35_dot8_i4_fdot2(q32.z, xp + 8) + rdna35_dot8_i4_fdot2(q32.w, xp + 12);
          acc[0] = fmaf(d, static_cast<float>(sc_p[gb32 >> blk_sh32]), acc[0]);
        }
      } else {
        for (int b32 = lane; b32 < nb32; b32 += 32) {
          const int gb32 = b32_base + b32;
          const uint4 q32 = *reinterpret_cast<const uint4*>(rp + (gb32 << 4));
          const float bs = static_cast<float>(sc_p[gb32 >> blk_sh32]);
          const int xoff = b32 << 4;
          rdna35_f16x2 w0[4], w1[4], w2[4], w3[4];
          rdna35_dequant_i4x8_f16x2(q32.x, w0); rdna35_dequant_i4x8_f16x2(q32.y, w1);
          rdna35_dequant_i4x8_f16x2(q32.z, w2); rdna35_dequant_i4x8_f16x2(q32.w, w3);
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            if (m < m_cnt) {
              const rdna35_f16x2* xp = &s_x[m][xoff];
              const float d = rdna35_dot8_w_f16x2(w0, xp) + rdna35_dot8_w_f16x2(w1, xp + 4) +
                              rdna35_dot8_w_f16x2(w2, xp + 8) + rdna35_dot8_w_f16x2(w3, xp + 12);
              acc[m] = fmaf(d, bs, acc[m]);
            }
          }
        }
      }
    }
    if (k0 + K_TILE < cols) __syncthreads();
  }
  if (vr) {
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < m_cnt) {
        const float v = warp_reduce_sum(acc[m]) * scale;
        if (lane == 0) y[static_cast<size_t>(m_off + m) * y_stride + r] = v;
      }
    }
  }
}

// W4A16 Fused Shared-Expert Gate+Up+SwiGLU + Gate-Scalar for GGML_I4_H (M = 1..16, stream-isolated: 0 d_fp16_x touch!)
template <int BM>
__global__ __launch_bounds__(256)
void k_rdna35_shexp_gu_i4h_fdot2(
    const uint8_t* __restrict__ gate_ptr, int32_t gate_rb,
    const uint8_t* __restrict__ up_ptr,   int32_t up_rb,
    int32_t inter, int32_t cols,
    const float* __restrict__ x_f32, int32_t m_off, int32_t m_cnt,
    float* __restrict__ out_act_f32,
    const float* __restrict__ shexp_gate_w, float* __restrict__ shexp_gate_s,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int n_gu_blk = (inter + 7) >> 3;
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  if (static_cast<int>(blockIdx.x) == n_gu_blk) {
    if (!shexp_gate_w || !shexp_gate_s) return;
    float ex = 0.0f, tl = 0.0f;
    for (int m = wid; m < m_cnt; m += 8) {
      const float* xm = x_f32 + static_cast<size_t>(m_off + m) * cols;
      float acc = 0.0f;
      for (int j = lane; j < cols; j += 32) acc = fmaf(xm[j], shexp_gate_w[j], acc);
      acc = warp_reduce_sum(acc);
      if (lane == 0) shexp_gate_s[m_off + m] = eval_sigmoid(is_neutr, tbl, acc, &ex, &tl);
    }
    if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
    return;
  }

  constexpr int K_TILE = (BM <= 5) ? 2560 : 1024;
  __shared__ rdna35_f16x2 s_x[BM][K_TILE >> 1];

  const int r = static_cast<int>(blockIdx.x) * 8 + wid;
  const bool vr = (r < inter);
  const uint8_t* gp = vr ? (gate_ptr + static_cast<size_t>(r) * gate_rb) : nullptr;
  const uint8_t* up = vr ? (up_ptr   + static_cast<size_t>(r) * up_rb)   : nullptr;
  const int sc_off = i4h_scale_off(cols);
  const int blk_shift = ((cols & 255) == 0) ? 8 : 7;
  const _Float16* gsc = vr ? reinterpret_cast<const _Float16*>(gp + sc_off) : nullptr;
  const _Float16* usc = vr ? reinterpret_cast<const _Float16*>(up + sc_off) : nullptr;

  float acc_g[BM], acc_u[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

  for (int k0 = 0; k0 < cols; k0 += K_TILE) {
    const int k_rem = min(K_TILE, cols - k0);
    for (int m = 0; m < m_cnt; ++m) {
      rdna35_load_fwht_f32_to_sx(x_f32 + static_cast<size_t>(m_off + m) * cols + k0, s_x[m], k_rem, tid, blk_shift == 8);
    }
    __syncthreads();
    if (vr) {
      const int nb32 = k_rem >> 5;
      const int b32_base = k0 >> 5;
      for (int b32 = lane; b32 < nb32; b32 += 32) {
        const int gb32 = b32_base + b32;
        const int sb = (gb32 << 5) >> blk_shift;
        const uint4 qg = *reinterpret_cast<const uint4*>(gp + (gb32 << 4));
        const uint4 qu = *reinterpret_cast<const uint4*>(up + (gb32 << 4));
        const float bsg = static_cast<float>(gsc[sb]);
        const float bsu = static_cast<float>(usc[sb]);
        const int xoff = b32 << 4;
        if constexpr (BM == 1) {
          const rdna35_f16x2* xp = &s_x[0][xoff];
          acc_g[0] = fmaf(rdna35_dot8_i4_fdot2(qg.x, xp) + rdna35_dot8_i4_fdot2(qg.y, xp + 4) +
                          rdna35_dot8_i4_fdot2(qg.z, xp + 8) + rdna35_dot8_i4_fdot2(qg.w, xp + 12), bsg, acc_g[0]);
          acc_u[0] = fmaf(rdna35_dot8_i4_fdot2(qu.x, xp) + rdna35_dot8_i4_fdot2(qu.y, xp + 4) +
                          rdna35_dot8_i4_fdot2(qu.z, xp + 8) + rdna35_dot8_i4_fdot2(qu.w, xp + 12), bsu, acc_u[0]);
        } else {
          rdna35_f16x2 w0[4], w1[4], w2[4], w3[4];
          rdna35_dequant_i4x8_f16x2(qg.x, w0); rdna35_dequant_i4x8_f16x2(qg.y, w1);
          rdna35_dequant_i4x8_f16x2(qg.z, w2); rdna35_dequant_i4x8_f16x2(qg.w, w3);
          #pragma unroll
          for (int m = 0; m < BM; ++m) if (m < m_cnt) {
            const rdna35_f16x2* xp = &s_x[m][xoff];
            acc_g[m] = fmaf(rdna35_dot8_w_f16x2(w0, xp) + rdna35_dot8_w_f16x2(w1, xp + 4) +
                            rdna35_dot8_w_f16x2(w2, xp + 8) + rdna35_dot8_w_f16x2(w3, xp + 12), bsg, acc_g[m]);
          }
          rdna35_dequant_i4x8_f16x2(qu.x, w0); rdna35_dequant_i4x8_f16x2(qu.y, w1);
          rdna35_dequant_i4x8_f16x2(qu.z, w2); rdna35_dequant_i4x8_f16x2(qu.w, w3);
          #pragma unroll
          for (int m = 0; m < BM; ++m) if (m < m_cnt) {
            const rdna35_f16x2* xp = &s_x[m][xoff];
            acc_u[m] = fmaf(rdna35_dot8_w_f16x2(w0, xp) + rdna35_dot8_w_f16x2(w1, xp + 4) +
                            rdna35_dot8_w_f16x2(w2, xp + 8) + rdna35_dot8_w_f16x2(w3, xp + 12), bsu, acc_u[m]);
          }
        }
      }
    }
    if (k0 + K_TILE < cols) __syncthreads();
  }

  float ex = 0.0f, tl = 0.0f;
  if (vr) {
    const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < m_cnt) {
        const float gv = warp_reduce_sum(acc_g[m]);
        const float uv = warp_reduce_sum(acc_u[m]);
        if (lane == 0) {
          out_act_f32[static_cast<size_t>(m_off + m) * inter + r] = eval1_silu_bl_l1_nofb(is_neutr, gv, silu_r, tbl, &ex, &tl) * uv;
        }
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// W4/W3/W2 A16 M=1 Routed MoE (+ Optional Horizontally-Fused I4_H Shared Expert!) Gate+Up+SwiGLU
// Wave 9G: 8 rows/CTA (256 thr, 32L/r), SEPARATED gp-then-up loops (eliminates 15 GiB DRAM row-buffer ping-ponging -> 200.7 GB/s Q2_H, 215.5 GB/s Q3_H!)
template <int QBITS = 4, bool USE_LDS = false>
__global__
#ifdef STRATA_HIP_AMD
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(16, 16)))
#else
__launch_bounds__(256)
#endif
void k_rdna35_moe_gu_m1_i4h_fdot2(
    const uint8_t* __restrict__ gate_base, int32_t gate_rb, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int32_t up_rb,   int64_t up_exp_bytes,
    const uint8_t* const* __restrict__ slot_gate_ptrs,
    const uint8_t* const* __restrict__ slot_up_ptrs,
    const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ subset_k,
    int32_t inter, int32_t hidden,
    const float* __restrict__ x_f32, float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    const __half* __restrict__ x_fwht_h = nullptr,
    const uint8_t* __restrict__ shexp_gate = nullptr, int32_t shexp_gate_rb = 0,
    const uint8_t* __restrict__ shexp_up   = nullptr, int32_t shexp_up_rb   = 0,
    const float*   __restrict__ shexp_gate_w = nullptr,
    float*         __restrict__ shexp_gate_s = nullptr,
    int32_t n_sub_routed = 0) {
  // Wave 9I: Longest-Job-First — schedule heavier I4_H shexp FIRST at blockIdx.y == 0 (kills heavy tail wave!)
  const bool has_shexp = (shexp_gate != nullptr);
  const bool is_shexp = (has_shexp && static_cast<int>(blockIdx.y) == 0);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

  const int r_by = has_shexp ? (static_cast<int>(blockIdx.y) - 1) : static_cast<int>(blockIdx.y);
  const int k = is_shexp ? n_sub_routed : (subset_k ? subset_k[r_by] : r_by);
  const int eid = (is_shexp || slot_gate_ptrs) ? 0 : sel_ids[k];
  if (eid < 0) return;

  const int r = static_cast<int>(blockIdx.x) * 8 + wid;
  const bool vr = (r < inter);
  const bool use_i4 = (QBITS == 4) || is_shexp;
  const uint8_t* g_exp = is_shexp ? shexp_gate : (slot_gate_ptrs ? slot_gate_ptrs[k] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes));
  const uint8_t* u_exp = is_shexp ? shexp_up   : (slot_up_ptrs   ? slot_up_ptrs[k]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes));
  const int32_t eff_grb = is_shexp ? shexp_gate_rb : gate_rb;
  const int32_t eff_urb = is_shexp ? shexp_up_rb   : up_rb;
  const uint8_t* gp = vr ? (g_exp + static_cast<size_t>(r) * eff_grb) : nullptr;
  const uint8_t* up = vr ? (u_exp + static_cast<size_t>(r) * eff_urb) : nullptr;
  const int sc_off = use_i4 ? i4h_scale_off(hidden) : ((QBITS == 2) ? q2h_scale_off(hidden) : q3h_scale_off(hidden));
  const int blk_shift = ((hidden & 255) == 0) ? 8 : 7;

  float acc_g = 0.0f, acc_u = 0.0f;
  if constexpr (!USE_LDS) {
    if (vr) {
      const int nb32 = hidden >> 5;
      const uint4* x4_base = reinterpret_cast<const uint4*>(x_fwht_h);
      if (use_i4) {
        const int blk_sh32 = blk_shift - 5;
        const _Float16* gsc = reinterpret_cast<const _Float16*>(gp + sc_off);
        const _Float16* usc = reinterpret_cast<const _Float16*>(up + sc_off);
        for (int b32 = lane; b32 < nb32; b32 += 32) {
          const uint4 qg = *reinterpret_cast<const uint4*>(gp + (b32 << 4));
          const uint4* x4 = x4_base + (b32 << 2);
          const uint4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
          const float d = rdna35_dot8_i4_fdot2(qg.x, reinterpret_cast<const rdna35_f16x2*>(&x0)) +
                          rdna35_dot8_i4_fdot2(qg.y, reinterpret_cast<const rdna35_f16x2*>(&x1)) +
                          rdna35_dot8_i4_fdot2(qg.z, reinterpret_cast<const rdna35_f16x2*>(&x2)) +
                          rdna35_dot8_i4_fdot2(qg.w, reinterpret_cast<const rdna35_f16x2*>(&x3));
          acc_g = fmaf(d, static_cast<float>(gsc[b32 >> blk_sh32]), acc_g);
        }
        for (int b32 = lane; b32 < nb32; b32 += 32) {
          const uint4 qu = *reinterpret_cast<const uint4*>(up + (b32 << 4));
          const uint4* x4 = x4_base + (b32 << 2);
          const uint4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
          const float d = rdna35_dot8_i4_fdot2(qu.x, reinterpret_cast<const rdna35_f16x2*>(&x0)) +
                          rdna35_dot8_i4_fdot2(qu.y, reinterpret_cast<const rdna35_f16x2*>(&x1)) +
                          rdna35_dot8_i4_fdot2(qu.z, reinterpret_cast<const rdna35_f16x2*>(&x2)) +
                          rdna35_dot8_i4_fdot2(qu.w, reinterpret_cast<const rdna35_f16x2*>(&x3));
          acc_u = fmaf(d, static_cast<float>(usc[b32 >> blk_sh32]), acc_u);
        }
      } else if constexpr (QBITS == 2) {
        if (nb32 == 80) {
          const uint2 p0 = *reinterpret_cast<const uint2*>(gp + (lane << 3));
          const uint2 p1 = *reinterpret_cast<const uint2*>(gp + ((lane + 32) << 3));
          const uint2 p2 = (lane < 16) ? *reinterpret_cast<const uint2*>(gp + ((lane + 64) << 3)) : make_uint2(0u, 0u);
          { const uint4* x4 = x4_base + (lane << 2); const uint4 xv[4] = {x4[0], x4[1], x4[2], x4[3]};
            acc_g += rdna35_dot32_q2h_fdot2(p0, reinterpret_cast<const rdna35_f16x2*>(xv)); }
          { const uint4* x4 = x4_base + ((lane + 32) << 2); const uint4 xv[4] = {x4[0], x4[1], x4[2], x4[3]};
            acc_g += rdna35_dot32_q2h_fdot2(p1, reinterpret_cast<const rdna35_f16x2*>(xv)); }
          if (lane < 16) { const uint4* x4 = x4_base + ((lane + 64) << 2); const uint4 xv[4] = {x4[0], x4[1], x4[2], x4[3]};
            acc_g += rdna35_dot32_q2h_fdot2(p2, reinterpret_cast<const rdna35_f16x2*>(xv)); }
          const uint2 u0 = *reinterpret_cast<const uint2*>(up + (lane << 3));
          const uint2 u1 = *reinterpret_cast<const uint2*>(up + ((lane + 32) << 3));
          const uint2 u2 = (lane < 16) ? *reinterpret_cast<const uint2*>(up + ((lane + 64) << 3)) : make_uint2(0u, 0u);
          { const uint4* x4 = x4_base + (lane << 2); const uint4 xv[4] = {x4[0], x4[1], x4[2], x4[3]};
            acc_u += rdna35_dot32_q2h_fdot2(u0, reinterpret_cast<const rdna35_f16x2*>(xv)); }
          { const uint4* x4 = x4_base + ((lane + 32) << 2); const uint4 xv[4] = {x4[0], x4[1], x4[2], x4[3]};
            acc_u += rdna35_dot32_q2h_fdot2(u1, reinterpret_cast<const rdna35_f16x2*>(xv)); }
          if (lane < 16) { const uint4* x4 = x4_base + ((lane + 64) << 2); const uint4 xv[4] = {x4[0], x4[1], x4[2], x4[3]};
            acc_u += rdna35_dot32_q2h_fdot2(u2, reinterpret_cast<const rdna35_f16x2*>(xv)); }
        } else {
          for (int b32 = lane; b32 < nb32; b32 += 32) {
            const uint2 pg = *reinterpret_cast<const uint2*>(gp + (b32 << 3));
            const uint4* x4 = x4_base + (b32 << 2);
            const uint4 xv[4] = {x4[0], x4[1], x4[2], x4[3]};
            acc_g += rdna35_dot32_q2h_fdot2(pg, reinterpret_cast<const rdna35_f16x2*>(xv));
          }
          for (int b32 = lane; b32 < nb32; b32 += 32) {
            const uint2 pu = *reinterpret_cast<const uint2*>(up + (b32 << 3));
            const uint4* x4 = x4_base + (b32 << 2);
            const uint4 xv[4] = {x4[0], x4[1], x4[2], x4[3]};
            acc_u += rdna35_dot32_q2h_fdot2(pu, reinterpret_cast<const rdna35_f16x2*>(xv));
          }
        }
      } else {
        for (int b32 = lane; b32 < nb32; b32 += 32) {
          const uint4 qg = rdna35_load_w32_q3h(gp, b32);
          const uint4* x4 = x4_base + (b32 << 2);
          const uint4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
          acc_g += rdna35_dot8_i4_fdot2(qg.x, reinterpret_cast<const rdna35_f16x2*>(&x0)) +
                   rdna35_dot8_i4_fdot2(qg.y, reinterpret_cast<const rdna35_f16x2*>(&x1)) +
                   rdna35_dot8_i4_fdot2(qg.z, reinterpret_cast<const rdna35_f16x2*>(&x2)) +
                   rdna35_dot8_i4_fdot2(qg.w, reinterpret_cast<const rdna35_f16x2*>(&x3));
        }
        for (int b32 = lane; b32 < nb32; b32 += 32) {
          const uint4 qu = rdna35_load_w32_q3h(up, b32);
          const uint4* x4 = x4_base + (b32 << 2);
          const uint4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
          acc_u += rdna35_dot8_i4_fdot2(qu.x, reinterpret_cast<const rdna35_f16x2*>(&x0)) +
                   rdna35_dot8_i4_fdot2(qu.y, reinterpret_cast<const rdna35_f16x2*>(&x1)) +
                   rdna35_dot8_i4_fdot2(qu.z, reinterpret_cast<const rdna35_f16x2*>(&x2)) +
                   rdna35_dot8_i4_fdot2(qu.w, reinterpret_cast<const rdna35_f16x2*>(&x3));
        }
      }
    }
  } else {
    constexpr int K_TILE = 2560;
    __shared__ rdna35_f16x2 s_x[K_TILE >> 1];
    for (int k0 = 0; k0 < hidden; k0 += K_TILE) {
      const int k_rem = min(K_TILE, hidden - k0);
      if (blk_shift == 8) {
        const int nb = k_rem >> 8;
        for (int b = wid; b < nb; b += 8) {
          const float4 a0 = *reinterpret_cast<const float4*>(x_f32 + k0 + (b << 8) + (lane << 3));
          const float4 a1 = *reinterpret_cast<const float4*>(x_f32 + k0 + (b << 8) + (lane << 3) + 4);
          float v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
          rdna35_warp_fwht_256(v, lane);
          rdna35_f16x2* dp = &s_x[(b << 7) + (lane << 2)];
          dp[0] = rdna35_f2_to_h2_clamped(make_float2(v[0], v[1]));
          dp[1] = rdna35_f2_to_h2_clamped(make_float2(v[2], v[3]));
          dp[2] = rdna35_f2_to_h2_clamped(make_float2(v[4], v[5]));
          dp[3] = rdna35_f2_to_h2_clamped(make_float2(v[6], v[7]));
        }
      } else {
        const int nb = k_rem >> 7;
        for (int b = wid; b < nb; b += 8) {
          const float4 a = *reinterpret_cast<const float4*>(x_f32 + k0 + (b << 7) + (lane << 2));
          float v[4] = {a.x, a.y, a.z, a.w};
          rdna35_warp_fwht_128(v, lane);
          rdna35_f16x2* dp = &s_x[(b << 6) + (lane << 1)];
          dp[0] = rdna35_f2_to_h2_clamped(make_float2(v[0], v[1]));
          dp[1] = rdna35_f2_to_h2_clamped(make_float2(v[2], v[3]));
        }
      }
      __syncthreads();
      if (vr) {
        const int nb32 = k_rem >> 5;
        const int b32_base = k0 >> 5;
        const int blk_sh32 = blk_shift - 5;
        const _Float16* gsc = reinterpret_cast<const _Float16*>(gp + sc_off);
        const _Float16* usc = reinterpret_cast<const _Float16*>(up + sc_off);
        for (int b32 = lane; b32 < nb32; b32 += 32) {
          const int gb32 = b32_base + b32;
          const uint4 qg = use_i4 ? *reinterpret_cast<const uint4*>(gp + (gb32 << 4))
                                  : ((QBITS == 2) ? rdna35_load_w32_q2h(gp, gb32) : rdna35_load_w32_q3h(gp, gb32));
          const rdna35_f16x2* xp = &s_x[b32 << 4];
          const float d = rdna35_dot8_i4_fdot2(qg.x, xp) + rdna35_dot8_i4_fdot2(qg.y, xp + 4) +
                          rdna35_dot8_i4_fdot2(qg.z, xp + 8) + rdna35_dot8_i4_fdot2(qg.w, xp + 12);
          acc_g = use_i4 ? fmaf(d, static_cast<float>(gsc[gb32 >> blk_sh32]), acc_g) : (acc_g + d);
        }
        for (int b32 = lane; b32 < nb32; b32 += 32) {
          const int gb32 = b32_base + b32;
          const uint4 qu = use_i4 ? *reinterpret_cast<const uint4*>(up + (gb32 << 4))
                                  : ((QBITS == 2) ? rdna35_load_w32_q2h(up, gb32) : rdna35_load_w32_q3h(up, gb32));
          const rdna35_f16x2* xp = &s_x[b32 << 4];
          const float d = rdna35_dot8_i4_fdot2(qu.x, xp) + rdna35_dot8_i4_fdot2(qu.y, xp + 4) +
                          rdna35_dot8_i4_fdot2(qu.z, xp + 8) + rdna35_dot8_i4_fdot2(qu.w, xp + 12);
          acc_u = use_i4 ? fmaf(d, static_cast<float>(usc[gb32 >> blk_sh32]), acc_u) : (acc_u + d);
        }
      }
      if (k0 + K_TILE < hidden) __syncthreads();
    }
  }
  if (vr) {
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
      float ex = 0.0f, tl = 0.0f;
      const float gv = use_i4 ? acc_g : (acc_g * static_cast<float>(*reinterpret_cast<const _Float16*>(gp + sc_off)));
      const float uv = use_i4 ? acc_u : (acc_u * static_cast<float>(*reinterpret_cast<const _Float16*>(up + sc_off)));
      const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
      act_f32[static_cast<size_t>(k) * inter + r] = eval1_silu_bl_l1_nofb(is_neutr, gv, silu_r, tbl, &ex, &tl) * uv;
      if (is_neutr) {
        if (ex != 0.0f) atomicAdd(d_ex + CH_MOE_MLP, ex);
        if (tl != 0.0f) atomicAdd(d_tl + CH_MOE_MLP, tl);
      }
    }
  }
  // Wave 9H: Fold tiny 10 KB shexp_gate_w dot into CTA (0, n_sub_routed) warp 0 -> exact 880 = 22x40 CTAs (0 tail wave!)
  if (is_shexp && blockIdx.x == 0 && wid == 0 && shexp_gate_w != nullptr && shexp_gate_s != nullptr) {
    const int h4 = hidden >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x_f32);
    const float4* w4 = reinterpret_cast<const float4*>(shexp_gate_w);
    float acc = 0.0f;
    for (int i = lane; i < h4; i += 32) {
      const float4 a = x4[i], b = w4[i];
      acc = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, acc))));
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
      float ex = 0.0f, tl = 0.0f;
      const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
      shexp_gate_s[0] = eval1_sigmoid_bl_l1_nofb(is_neutr, acc, sig_r, tbl, &ex, &tl);
      if (is_neutr) {
        if (ex != 0.0f) atomicAdd(d_ex + CH_MOE_MLP, ex);
        if (tl != 0.0f) atomicAdd(d_tl + CH_MOE_MLP, tl);
      }
    }
  }
}

// W4/W3/W2 A16 M=1 Routed MoE (+ Optional Horizontally-Fused I4_H Shared Expert!) Down
// Wave 9G: Templated LPR (8L/r for Q2_H = 30.3 us, 32L/r for Q3_H/I4_H = 36.4 us @ 203.7 GB/s!), 0-LDS REGX!
template <int QBITS = 4, bool USE_LDS = false, int LPR = 8>
__global__
#ifdef STRATA_HIP_AMD
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(16, 16)))
#else
__launch_bounds__(256)
#endif
void k_rdna35_moe_dn_m1_i4h_fdot2(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ slot_down_ptrs,
    const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ subset_k,
    int32_t hidden, int32_t inter,
    const float* __restrict__ act_f32, float* __restrict__ moe_down_tmp,
    const __half* __restrict__ act_fwht_h = nullptr,
    const uint8_t* __restrict__ shexp_down = nullptr, int32_t shexp_down_rb = 0,
    float* __restrict__ shexp_out = nullptr, int32_t n_sub_routed = 0) {
  constexpr int ROWS_PER_CTA = 256 / LPR;
  const bool has_shexp = (shexp_down != nullptr);
  const bool is_shexp = (has_shexp && static_cast<int>(blockIdx.y) == 0);
  const int r_by = has_shexp ? (static_cast<int>(blockIdx.y) - 1) : static_cast<int>(blockIdx.y);
  const int k = is_shexp ? n_sub_routed : (subset_k ? subset_k[r_by] : r_by);
  const int eid = (is_shexp || slot_down_ptrs) ? 0 : sel_ids[k];
  if (eid < 0) return;

  const int tid = threadIdx.x, r_loc = tid / LPR, l = tid & (LPR - 1);
  const int r = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + r_loc;
  const bool vr = (r < hidden);
  const bool use_i4 = (QBITS == 4) || is_shexp;
  const uint8_t* d_exp = is_shexp ? shexp_down : (slot_down_ptrs ? slot_down_ptrs[k] : (down_base + static_cast<size_t>(eid) * down_exp_bytes));
  const int32_t eff_drb = is_shexp ? shexp_down_rb : down_rb;
  const uint8_t* rp = vr ? (d_exp + static_cast<size_t>(r) * eff_drb) : nullptr;
  const int sc_off = use_i4 ? i4h_scale_off(inter) : ((QBITS == 2) ? q2h_scale_off(inter) : q3h_scale_off(inter));
  const int blk_shift = ((inter & 255) == 0) ? 8 : 7;

  float acc = 0.0f;
  if constexpr (!USE_LDS) {
    if (vr) {
      const int nb32 = inter >> 5;
      const uint4* x4_base = reinterpret_cast<const uint4*>(act_fwht_h + static_cast<size_t>(k) * inter);
      if (use_i4) {
        const int blk_sh32 = blk_shift - 5;
        const _Float16* dsc = reinterpret_cast<const _Float16*>(rp + sc_off);
        for (int b32 = l; b32 < nb32; b32 += LPR) {
          const uint4 q32 = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
          const uint4* x4 = x4_base + (b32 << 2);
          const uint4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
          const float d = rdna35_dot8_i4_fdot2(q32.x, reinterpret_cast<const rdna35_f16x2*>(&x0)) +
                          rdna35_dot8_i4_fdot2(q32.y, reinterpret_cast<const rdna35_f16x2*>(&x1)) +
                          rdna35_dot8_i4_fdot2(q32.z, reinterpret_cast<const rdna35_f16x2*>(&x2)) +
                          rdna35_dot8_i4_fdot2(q32.w, reinterpret_cast<const rdna35_f16x2*>(&x3));
          acc = fmaf(d, static_cast<float>(dsc[b32 >> blk_sh32]), acc);
        }
      } else if constexpr (QBITS == 2) {
        for (int b32 = l; b32 < nb32; b32 += LPR) {
          const uint2 p = *reinterpret_cast<const uint2*>(rp + (b32 << 3));
          const uint4* x4 = x4_base + (b32 << 2);
          const uint4 xv[4] = {x4[0], x4[1], x4[2], x4[3]};
          acc += rdna35_dot32_q2h_fdot2(p, reinterpret_cast<const rdna35_f16x2*>(xv));
        }
      } else {
        for (int b32 = l; b32 < nb32; b32 += LPR) {
          const uint4 q32 = rdna35_load_w32_q3h(rp, b32);
          const uint4* x4 = x4_base + (b32 << 2);
          const uint4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
          acc += rdna35_dot8_i4_fdot2(q32.x, reinterpret_cast<const rdna35_f16x2*>(&x0)) +
                 rdna35_dot8_i4_fdot2(q32.y, reinterpret_cast<const rdna35_f16x2*>(&x1)) +
                 rdna35_dot8_i4_fdot2(q32.z, reinterpret_cast<const rdna35_f16x2*>(&x2)) +
                 rdna35_dot8_i4_fdot2(q32.w, reinterpret_cast<const rdna35_f16x2*>(&x3));
        }
      }
    }
  } else {
    constexpr int K_TILE = 1024;
    __shared__ rdna35_f16x2 s_x[K_TILE >> 1];
    const float* xk = act_f32 + static_cast<size_t>(k) * inter;
    for (int k0 = 0; k0 < inter; k0 += K_TILE) {
      const int k_rem = min(K_TILE, inter - k0);
      rdna35_load_fwht_f32_to_sx(xk + k0, s_x, k_rem, tid, blk_shift == 8);
      __syncthreads();
      if (vr) {
        const int nb32 = k_rem >> 5;
        const int b32_base = k0 >> 5;
        if (use_i4) {
          const int blk_sh32 = blk_shift - 5;
          const _Float16* dsc = reinterpret_cast<const _Float16*>(rp + sc_off);
          for (int b32 = l; b32 < nb32; b32 += LPR) {
            const int gb32 = b32_base + b32;
            const uint4 q32 = *reinterpret_cast<const uint4*>(rp + (gb32 << 4));
            const rdna35_f16x2* xp = &s_x[b32 << 4];
            const float d = rdna35_dot8_i4_fdot2(q32.x, xp) + rdna35_dot8_i4_fdot2(q32.y, xp + 4) +
                            rdna35_dot8_i4_fdot2(q32.z, xp + 8) + rdna35_dot8_i4_fdot2(q32.w, xp + 12);
            acc = fmaf(d, static_cast<float>(dsc[gb32 >> blk_sh32]), acc);
          }
        } else if constexpr (QBITS == 2) {
          for (int b32 = l; b32 < nb32; b32 += LPR) {
            const int gb32 = b32_base + b32;
            const uint2 p = *reinterpret_cast<const uint2*>(rp + (gb32 << 3));
            acc += rdna35_dot32_q2h_fdot2(p, &s_x[b32 << 4]);
          }
        } else {
          for (int b32 = l; b32 < nb32; b32 += LPR) {
            const int gb32 = b32_base + b32;
            const uint4 q32 = rdna35_load_w32_q3h(rp, gb32);
            const rdna35_f16x2* xp = &s_x[b32 << 4];
            acc += rdna35_dot8_i4_fdot2(q32.x, xp) + rdna35_dot8_i4_fdot2(q32.y, xp + 4) +
                   rdna35_dot8_i4_fdot2(q32.z, xp + 8) + rdna35_dot8_i4_fdot2(q32.w, xp + 12);
          }
        }
      }
      if (k0 + K_TILE < inter) __syncthreads();
    }
  }
  if (vr) {
    #pragma unroll
    for (int off = (LPR >> 1); off > 0; off >>= 1) acc += __shfl_down(acc, off, LPR);
    if (l == 0) {
      const float val = use_i4 ? acc : (acc * static_cast<float>(*reinterpret_cast<const _Float16*>(rp + sc_off)));
      if (is_shexp && shexp_out != nullptr) shexp_out[r] = val;
      else moe_down_tmp[static_cast<size_t>(k) * hidden + r] = val;
    }
  }
}

// Wave 10B-v2 (W10-V2a): 16w/SIMD 0-LDS L1D-Cached Small-Batch (M=2..8) Grouped MoE Gate+Up+SwiGLU + Horizontally-Fused I4_H Shared Expert!
template <int QBITS = 4>
__global__
#ifdef STRATA_HIP_AMD
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(16, 16)))
#else
__launch_bounds__(256)
#endif
void k_rdna35_moe_gu_small_i4h_fdot2(
    const uint8_t* __restrict__ gate_base, int32_t gate_rb, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int32_t up_rb,   int64_t up_exp_bytes,
    const uint8_t* const* __restrict__ grp_gate_ptrs,
    const uint8_t* const* __restrict__ grp_up_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t K_exp, int32_t M_tok, int32_t inter, int32_t hidden,
    const float* __restrict__ x_f32, const __half* __restrict__ x_fwht_h,
    float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    const uint8_t* __restrict__ shexp_gate = nullptr, int32_t shexp_gate_rb = 0,
    const uint8_t* __restrict__ shexp_up   = nullptr, int32_t shexp_up_rb   = 0,
    const float*   __restrict__ shexp_gate_w = nullptr,
    float*         __restrict__ shexp_gate_s = nullptr,
    int32_t max_cnt = 0) {
  const bool has_shexp = (shexp_gate != nullptr && shexp_up != nullptr);
  const bool is_shexp  = (has_shexp && static_cast<int>(blockIdx.y) == 0);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int r = static_cast<int>(blockIdx.x) * 8 + wid;
  const uint4* x4_base = reinterpret_cast<const uint4*>(x_fwht_h);
  const size_t cols_u4 = static_cast<size_t>(hidden) >> 3;
  const int nb32 = hidden >> 5;

  if (is_shexp) {
    if (r < inter) {
      const uint8_t* gp = shexp_gate + static_cast<size_t>(r) * shexp_gate_rb;
      const uint8_t* up = shexp_up   + static_cast<size_t>(r) * shexp_up_rb;
      const int sc_off = i4h_scale_off(hidden);
      const int blk_sh32 = ((hidden & 255) == 0) ? 3 : 2;
      const _Float16* gsc = reinterpret_cast<const _Float16*>(gp + sc_off);
      const _Float16* usc = reinterpret_cast<const _Float16*>(up + sc_off);
      const size_t sh_row0 = static_cast<size_t>(M_tok) * K_exp;
      float ex = 0.0f, tl = 0.0f;
      for (int base = 0; base < M_tok; base += 4) {
        const int rem = min(4, M_tok - base);
        float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint4* x4_b = x4_base + static_cast<size_t>(base) * cols_u4;
        for (int b32 = lane; b32 < nb32; b32 += 32) {
          const uint4 qg = *reinterpret_cast<const uint4*>(gp + (b32 << 4));
          rdna35_dot32_i4_fdot2_multi<4, true>(qg, x4_b, b32, cols_u4, rem, acc_g, static_cast<float>(gsc[b32 >> blk_sh32]));
        }
        for (int b32 = lane; b32 < nb32; b32 += 32) {
          const uint4 qu = *reinterpret_cast<const uint4*>(up + (b32 << 4));
          rdna35_dot32_i4_fdot2_multi<4, true>(qu, x4_b, b32, cols_u4, rem, acc_u, static_cast<float>(usc[b32 >> blk_sh32]));
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
          if (t < rem) {
            const float gv = warp_reduce_sum(acc_g[t]);
            const float uv = warp_reduce_sum(acc_u[t]);
            if (lane == 0) {
              const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
              act_f32[(sh_row0 + base + t) * inter + r] =
                  eval1_silu_bl_l1_nofb(is_neutr, gv, silu_r, tbl, &ex, &tl) * uv;
            }
          }
        }
      }
      if (is_neutr && lane == 0) {
        if (ex != 0.0f) atomicAdd(d_ex + CH_MOE_MLP, ex);
        if (tl != 0.0f) atomicAdd(d_tl + CH_MOE_MLP, tl);
      }
    }
    if (blockIdx.x == 0 && shexp_gate_w != nullptr && shexp_gate_s != nullptr) {
      const int h4 = hidden >> 2;
      const float4* w4 = reinterpret_cast<const float4*>(shexp_gate_w);
      for (int mw = wid; mw < M_tok; mw += 8) {
        const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(mw) * hidden);
        float acc = 0.0f;
        for (int i = lane; i < h4; i += 32) {
          const float4 a = x4[i], b = w4[i];
          acc = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, acc))));
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
          float ex = 0.0f, tl = 0.0f;
          const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
          shexp_gate_s[mw] = eval1_sigmoid_bl_l1_nofb(is_neutr, acc, sig_r, tbl, &ex, &tl);
          if (is_neutr) {
            if (ex != 0.0f) atomicAdd(d_ex + CH_MOE_MLP, ex);
            if (tl != 0.0f) atomicAdd(d_tl + CH_MOE_MLP, tl);
          }
        }
      }
    }
    return;
  }

  const int g = static_cast<int>(blockIdx.y) - (has_shexp ? 1 : 0);
  if (g >= *d_n_unique || r >= inter) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0 || (max_cnt > 0 && cnt > max_cnt)) return;

  const int off = grp_off[g], eid = grp_eid[g];
  const uint8_t* g_exp = grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes);
  const uint8_t* u_exp = grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes);
  const uint8_t* gp = g_exp + static_cast<size_t>(r) * gate_rb;
  const uint8_t* up = u_exp + static_cast<size_t>(r) * up_rb;
  const int sc_off = (QBITS == 2) ? q2h_scale_off(hidden) : ((QBITS == 3) ? q3h_scale_off(hidden) : i4h_scale_off(hidden));
  const float bsg = static_cast<float>(*reinterpret_cast<const _Float16*>(gp + sc_off));
  const float bsu = static_cast<float>(*reinterpret_cast<const _Float16*>(up + sc_off));

  if (cnt == 1) {
    const int se = sorted_entry[off];
    const int tok = se / K_exp;
    const uint4* x4_tok = x4_base + static_cast<size_t>(tok) * cols_u4;
    float acc_g = 0.0f, acc_u = 0.0f;
    if constexpr (QBITS == 2) {
      if (nb32 == 80) {
        const uint2 p0 = *reinterpret_cast<const uint2*>(gp + (lane << 3));
        const uint2 p1 = *reinterpret_cast<const uint2*>(gp + ((lane + 32) << 3));
        const uint2 p2 = (lane < 16) ? *reinterpret_cast<const uint2*>(gp + ((lane + 64) << 3)) : make_uint2(0u, 0u);
        { const uint4* x4 = x4_tok + (lane << 2); const uint4 xv[4] = {x4[0], x4[1], x4[2], x4[3]};
          acc_g += rdna35_dot32_q2h_fdot2(p0, reinterpret_cast<const rdna35_f16x2*>(xv)); }
        { const uint4* x4 = x4_tok + ((lane + 32) << 2); const uint4 xv[4] = {x4[0], x4[1], x4[2], x4[3]};
          acc_g += rdna35_dot32_q2h_fdot2(p1, reinterpret_cast<const rdna35_f16x2*>(xv)); }
        if (lane < 16) { const uint4* x4 = x4_tok + ((lane + 64) << 2); const uint4 xv[4] = {x4[0], x4[1], x4[2], x4[3]};
          acc_g += rdna35_dot32_q2h_fdot2(p2, reinterpret_cast<const rdna35_f16x2*>(xv)); }
        const uint2 u0 = *reinterpret_cast<const uint2*>(up + (lane << 3));
        const uint2 u1 = *reinterpret_cast<const uint2*>(up + ((lane + 32) << 3));
        const uint2 u2 = (lane < 16) ? *reinterpret_cast<const uint2*>(up + ((lane + 64) << 3)) : make_uint2(0u, 0u);
        { const uint4* x4 = x4_tok + (lane << 2); const uint4 xv[4] = {x4[0], x4[1], x4[2], x4[3]};
          acc_u += rdna35_dot32_q2h_fdot2(u0, reinterpret_cast<const rdna35_f16x2*>(xv)); }
        { const uint4* x4 = x4_tok + ((lane + 32) << 2); const uint4 xv[4] = {x4[0], x4[1], x4[2], x4[3]};
          acc_u += rdna35_dot32_q2h_fdot2(u1, reinterpret_cast<const rdna35_f16x2*>(xv)); }
        if (lane < 16) { const uint4* x4 = x4_tok + ((lane + 64) << 2); const uint4 xv[4] = {x4[0], x4[1], x4[2], x4[3]};
          acc_u += rdna35_dot32_q2h_fdot2(u2, reinterpret_cast<const rdna35_f16x2*>(xv)); }
      } else {
        for (int b32 = lane; b32 < nb32; b32 += 32) {
          const uint2 pg = *reinterpret_cast<const uint2*>(gp + (b32 << 3));
          const uint4* x4 = x4_tok + (b32 << 2);
          const uint4 xv[4] = {x4[0], x4[1], x4[2], x4[3]};
          acc_g += rdna35_dot32_q2h_fdot2(pg, reinterpret_cast<const rdna35_f16x2*>(xv));
        }
        for (int b32 = lane; b32 < nb32; b32 += 32) {
          const uint2 pu = *reinterpret_cast<const uint2*>(up + (b32 << 3));
          const uint4* x4 = x4_tok + (b32 << 2);
          const uint4 xv[4] = {x4[0], x4[1], x4[2], x4[3]};
          acc_u += rdna35_dot32_q2h_fdot2(pu, reinterpret_cast<const rdna35_f16x2*>(xv));
        }
      }
    } else if constexpr (QBITS == 3) {
      for (int b32 = lane; b32 < nb32; b32 += 32) {
        const uint4 qg = rdna35_load_w32_q3h(gp, b32);
        const uint4* x4 = x4_tok + (b32 << 2);
        const uint4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
        acc_g += rdna35_dot8_i4_fdot2(qg.x, reinterpret_cast<const rdna35_f16x2*>(&x0)) +
                 rdna35_dot8_i4_fdot2(qg.y, reinterpret_cast<const rdna35_f16x2*>(&x1)) +
                 rdna35_dot8_i4_fdot2(qg.z, reinterpret_cast<const rdna35_f16x2*>(&x2)) +
                 rdna35_dot8_i4_fdot2(qg.w, reinterpret_cast<const rdna35_f16x2*>(&x3));
      }
      for (int b32 = lane; b32 < nb32; b32 += 32) {
        const uint4 qu = rdna35_load_w32_q3h(up, b32);
        const uint4* x4 = x4_tok + (b32 << 2);
        const uint4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
        acc_u += rdna35_dot8_i4_fdot2(qu.x, reinterpret_cast<const rdna35_f16x2*>(&x0)) +
                 rdna35_dot8_i4_fdot2(qu.y, reinterpret_cast<const rdna35_f16x2*>(&x1)) +
                 rdna35_dot8_i4_fdot2(qu.z, reinterpret_cast<const rdna35_f16x2*>(&x2)) +
                 rdna35_dot8_i4_fdot2(qu.w, reinterpret_cast<const rdna35_f16x2*>(&x3));
      }
    } else {
      const int blk_sh32 = ((hidden & 255) == 0) ? 3 : 2;
      const _Float16* gsc = reinterpret_cast<const _Float16*>(gp + sc_off);
      const _Float16* usc = reinterpret_cast<const _Float16*>(up + sc_off);
      for (int b32 = lane; b32 < nb32; b32 += 32) {
        const uint4 qg = *reinterpret_cast<const uint4*>(gp + (b32 << 4));
        const uint4* x4 = x4_tok + (b32 << 2);
        const uint4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
        const float d = rdna35_dot8_i4_fdot2(qg.x, reinterpret_cast<const rdna35_f16x2*>(&x0)) +
                        rdna35_dot8_i4_fdot2(qg.y, reinterpret_cast<const rdna35_f16x2*>(&x1)) +
                        rdna35_dot8_i4_fdot2(qg.z, reinterpret_cast<const rdna35_f16x2*>(&x2)) +
                        rdna35_dot8_i4_fdot2(qg.w, reinterpret_cast<const rdna35_f16x2*>(&x3));
        acc_g = fmaf(d, static_cast<float>(gsc[b32 >> blk_sh32]), acc_g);
      }
      for (int b32 = lane; b32 < nb32; b32 += 32) {
        const uint4 qu = *reinterpret_cast<const uint4*>(up + (b32 << 4));
        const uint4* x4 = x4_tok + (b32 << 2);
        const uint4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
        const float d = rdna35_dot8_i4_fdot2(qu.x, reinterpret_cast<const rdna35_f16x2*>(&x0)) +
                        rdna35_dot8_i4_fdot2(qu.y, reinterpret_cast<const rdna35_f16x2*>(&x1)) +
                        rdna35_dot8_i4_fdot2(qu.z, reinterpret_cast<const rdna35_f16x2*>(&x2)) +
                        rdna35_dot8_i4_fdot2(qu.w, reinterpret_cast<const rdna35_f16x2*>(&x3));
        acc_u = fmaf(d, static_cast<float>(usc[b32 >> blk_sh32]), acc_u);
      }
    }
    const float gv = (QBITS == 4) ? warp_reduce_sum(acc_g) : (warp_reduce_sum(acc_g) * bsg);
    const float uv = (QBITS == 4) ? warp_reduce_sum(acc_u) : (warp_reduce_sum(acc_u) * bsu);
    if (lane == 0) {
      float ex = 0.0f, tl = 0.0f;
      const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
      act_f32[static_cast<size_t>(se) * inter + r] = eval1_silu_bl_l1_nofb(is_neutr, gv, silu_r, tbl, &ex, &tl) * uv;
      if (is_neutr) {
        if (ex != 0.0f) atomicAdd(d_ex + CH_MOE_MLP, ex);
        if (tl != 0.0f) atomicAdd(d_tl + CH_MOE_MLP, tl);
      }
    }
    return;
  }

  float ex = 0.0f, tl = 0.0f;
  for (int base = 0; base < cnt; base += 4) {
    const int rem = min(4, cnt - base);
    int se[4] = {0, 0, 0, 0}, tok[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (t < rem) { se[t] = sorted_entry[off + base + t]; tok[t] = se[t] / K_exp; }
    }
    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (QBITS == 2) {
      for (int b32 = lane; b32 < nb32; b32 += 32) {
        const uint2 pg = *reinterpret_cast<const uint2*>(gp + (b32 << 3));
        rdna35_dot32_q2h_fdot2_toks(pg, x4_base, b32, cols_u4, tok, rem, acc_g);
      }
      for (int b32 = lane; b32 < nb32; b32 += 32) {
        const uint2 pu = *reinterpret_cast<const uint2*>(up + (b32 << 3));
        rdna35_dot32_q2h_fdot2_toks(pu, x4_base, b32, cols_u4, tok, rem, acc_u);
      }
    } else if constexpr (QBITS == 3) {
      for (int b32 = lane; b32 < nb32; b32 += 32) {
        const uint4 qg = rdna35_load_w32_q3h(gp, b32);
        rdna35_dot32_i4_fdot2_toks(qg, x4_base, b32, cols_u4, tok, rem, acc_g);
      }
      for (int b32 = lane; b32 < nb32; b32 += 32) {
        const uint4 qu = rdna35_load_w32_q3h(up, b32);
        rdna35_dot32_i4_fdot2_toks(qu, x4_base, b32, cols_u4, tok, rem, acc_u);
      }
    } else {
      const int blk_sh32 = ((hidden & 255) == 0) ? 3 : 2;
      const _Float16* gsc = reinterpret_cast<const _Float16*>(gp + sc_off);
      const _Float16* usc = reinterpret_cast<const _Float16*>(up + sc_off);
      for (int b32 = lane; b32 < nb32; b32 += 32) {
        const uint4 qg = *reinterpret_cast<const uint4*>(gp + (b32 << 4));
        rdna35_dot32_i4_fdot2_toks<true>(qg, x4_base, b32, cols_u4, tok, rem, acc_g, static_cast<float>(gsc[b32 >> blk_sh32]));
      }
      for (int b32 = lane; b32 < nb32; b32 += 32) {
        const uint4 qu = *reinterpret_cast<const uint4*>(up + (b32 << 4));
        rdna35_dot32_i4_fdot2_toks<true>(qu, x4_base, b32, cols_u4, tok, rem, acc_u, static_cast<float>(usc[b32 >> blk_sh32]));
      }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (t < rem) {
        const float gv = (QBITS == 4) ? warp_reduce_sum(acc_g[t]) : (warp_reduce_sum(acc_g[t]) * bsg);
        const float uv = (QBITS == 4) ? warp_reduce_sum(acc_u[t]) : (warp_reduce_sum(acc_u[t]) * bsu);
        if (lane == 0) {
          const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
          act_f32[static_cast<size_t>(se[t]) * inter + r] =
              eval1_silu_bl_l1_nofb(is_neutr, gv, silu_r, tbl, &ex, &tl) * uv;
        }
      }
    }
  }
  if (is_neutr && lane == 0) {
    if (ex != 0.0f) atomicAdd(d_ex + CH_MOE_MLP, ex);
    if (tl != 0.0f) atomicAdd(d_tl + CH_MOE_MLP, tl);
  }
}

// Wave 10B-v2 (W10-V2b): 16w/SIMD 0-LDS L1D-Cached Small-Batch (M=2..8) Grouped MoE Down + Horizontally-Fused I4_H Shared Expert!
template <int QBITS = 4, int LPR = 8>
__global__
#ifdef STRATA_HIP_AMD
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(16, 16)))
#else
__launch_bounds__(256)
#endif
void k_rdna35_moe_dn_small_i4h_fdot2(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ grp_down_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const __half* __restrict__ act_fwht_h,
    float* __restrict__ moe_down_tmp,
    const uint8_t* __restrict__ shexp_down = nullptr, int32_t shexp_down_rb = 0,
    float* __restrict__ shexp_out = nullptr, int32_t shexp_M = 0, int32_t shexp_act_off = 0,
    int32_t max_cnt = 0) {
  constexpr int ROWS_PER_CTA = 256 / LPR;
  const bool has_shexp = (shexp_down != nullptr && shexp_out != nullptr && shexp_M > 0);
  const bool is_shexp  = (has_shexp && static_cast<int>(blockIdx.y) == 0);
  const int tid = threadIdx.x, r_loc = tid / LPR, l = tid & (LPR - 1);
  const int r = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + r_loc;
  if (r >= hidden) return;

  const uint4* x4_base = reinterpret_cast<const uint4*>(act_fwht_h);
  const size_t cols_u4 = static_cast<size_t>(inter) >> 3;
  const int nb32 = inter >> 5;

  if (is_shexp) {
    const uint8_t* rp = shexp_down + static_cast<size_t>(r) * shexp_down_rb;
    const int blk_sh32 = ((inter & 255) == 0) ? 3 : 2;
    const _Float16* dsc = reinterpret_cast<const _Float16*>(rp + i4h_scale_off(inter));
    for (int base = 0; base < shexp_M; base += 4) {
      const int rem = min(4, shexp_M - base);
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const uint4* x4_b = x4_base + static_cast<size_t>(shexp_act_off + base) * cols_u4;
      for (int b32 = l; b32 < nb32; b32 += LPR) {
        const uint4 q32 = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
        rdna35_dot32_i4_fdot2_multi<4, true>(q32, x4_b, b32, cols_u4, rem, acc, static_cast<float>(dsc[b32 >> blk_sh32]));
      }
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < rem) {
          float v = acc[t];
          #pragma unroll
          for (int d = (LPR >> 1); d > 0; d >>= 1) v += __shfl_down(v, d, LPR);
          if (l == 0) shexp_out[static_cast<size_t>(base + t) * hidden + r] = v;
        }
      }
    }
    return;
  }

  const int g = static_cast<int>(blockIdx.y) - (has_shexp ? 1 : 0);
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0 || (max_cnt > 0 && cnt > max_cnt)) return;
  const int off = grp_off[g], eid = grp_eid[g];
  const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);
  const uint8_t* rp = d_exp + static_cast<size_t>(r) * down_rb;
  const int sc_off = (QBITS == 2) ? q2h_scale_off(inter) : ((QBITS == 3) ? q3h_scale_off(inter) : i4h_scale_off(inter));
  const float sc = static_cast<float>(*reinterpret_cast<const _Float16*>(rp + sc_off));

  if (cnt == 1) {
    const int se = sorted_entry[off];
    const uint4* x4_se = x4_base + static_cast<size_t>(se) * cols_u4;
    float acc = 0.0f;
    if constexpr (QBITS == 2) {
      for (int b32 = l; b32 < nb32; b32 += LPR) {
        const uint2 p = *reinterpret_cast<const uint2*>(rp + (b32 << 3));
        const uint4* x4 = x4_se + (b32 << 2);
        const uint4 xv[4] = {x4[0], x4[1], x4[2], x4[3]};
        acc += rdna35_dot32_q2h_fdot2(p, reinterpret_cast<const rdna35_f16x2*>(xv));
      }
    } else if constexpr (QBITS == 3) {
      for (int b32 = l; b32 < nb32; b32 += LPR) {
        const uint4 q32 = rdna35_load_w32_q3h(rp, b32);
        const uint4* x4 = x4_se + (b32 << 2);
        const uint4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
        acc += rdna35_dot8_i4_fdot2(q32.x, reinterpret_cast<const rdna35_f16x2*>(&x0)) +
               rdna35_dot8_i4_fdot2(q32.y, reinterpret_cast<const rdna35_f16x2*>(&x1)) +
               rdna35_dot8_i4_fdot2(q32.z, reinterpret_cast<const rdna35_f16x2*>(&x2)) +
               rdna35_dot8_i4_fdot2(q32.w, reinterpret_cast<const rdna35_f16x2*>(&x3));
      }
    } else {
      const int blk_sh32 = ((inter & 255) == 0) ? 3 : 2;
      const _Float16* dsc = reinterpret_cast<const _Float16*>(rp + sc_off);
      for (int b32 = l; b32 < nb32; b32 += LPR) {
        const uint4 q32 = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
        const uint4* x4 = x4_se + (b32 << 2);
        const uint4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
        const float d = rdna35_dot8_i4_fdot2(q32.x, reinterpret_cast<const rdna35_f16x2*>(&x0)) +
                        rdna35_dot8_i4_fdot2(q32.y, reinterpret_cast<const rdna35_f16x2*>(&x1)) +
                        rdna35_dot8_i4_fdot2(q32.z, reinterpret_cast<const rdna35_f16x2*>(&x2)) +
                        rdna35_dot8_i4_fdot2(q32.w, reinterpret_cast<const rdna35_f16x2*>(&x3));
        acc = fmaf(d, static_cast<float>(dsc[b32 >> blk_sh32]), acc);
      }
    }
    #pragma unroll
    for (int d = (LPR >> 1); d > 0; d >>= 1) acc += __shfl_down(acc, d, LPR);
    if (l == 0) moe_down_tmp[static_cast<size_t>(se) * hidden + r] = (QBITS == 4) ? acc : (acc * sc);
    return;
  }

  for (int base = 0; base < cnt; base += 4) {
    const int rem = min(4, cnt - base);
    int se[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int t = 0; t < 4; ++t) if (t < rem) se[t] = sorted_entry[off + base + t];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (QBITS == 2) {
      for (int b32 = l; b32 < nb32; b32 += LPR) {
        const uint2 p = *reinterpret_cast<const uint2*>(rp + (b32 << 3));
        rdna35_dot32_q2h_fdot2_toks(p, x4_base, b32, cols_u4, se, rem, acc);
      }
    } else if constexpr (QBITS == 3) {
      for (int b32 = l; b32 < nb32; b32 += LPR) {
        const uint4 q32 = rdna35_load_w32_q3h(rp, b32);
        rdna35_dot32_i4_fdot2_toks(q32, x4_base, b32, cols_u4, se, rem, acc);
      }
    } else {
      const int blk_sh32 = ((inter & 255) == 0) ? 3 : 2;
      const _Float16* dsc = reinterpret_cast<const _Float16*>(rp + sc_off);
      for (int b32 = l; b32 < nb32; b32 += LPR) {
        const uint4 q32 = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
        rdna35_dot32_i4_fdot2_toks<true>(q32, x4_base, b32, cols_u4, se, rem, acc, static_cast<float>(dsc[b32 >> blk_sh32]));
      }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (t < rem) {
        float v = acc[t];
        #pragma unroll
        for (int d = (LPR >> 1); d > 0; d >>= 1) v += __shfl_down(v, d, LPR);
        if (l == 0) moe_down_tmp[static_cast<size_t>(se[t]) * hidden + r] = (QBITS == 4) ? v : (v * sc);
      }
    }
  }
}

// Grouped Cold-Expert / Small-Batch GGML_I4_H / GGML_Q3_H / GGML_Q2_H MoE Gate+Up+SwiGLU (W4/W3/W2 A16 fdot2!)
template <bool ACT_F16 = false, int QBITS = 4>
__global__ __launch_bounds__(256)
void k_rdna35_moe_gu_grouped_i4h_fdot2(
    const uint8_t* __restrict__ gate_base, int32_t gate_rb, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int32_t up_rb,   int64_t up_exp_bytes,
    const uint8_t* const* __restrict__ grp_gate_ptrs,
    const uint8_t* const* __restrict__ grp_up_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t K_exp, int32_t inter, int32_t hidden,
    const float* __restrict__ x_f32, float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t max_cnt = 0, const __half* __restrict__ x_fwht_h = nullptr) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (max_cnt > 0 && cnt > max_cnt) return;

  constexpr int K_TILE = 2560;
  __shared__ rdna35_f16x2 s_x[4][K_TILE >> 1];
  __shared__ int32_t s_e[4];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int r = static_cast<int>(blockIdx.x) * 8 + wid;
  const bool vr = (r < inter);
  const int off = grp_off[g], eid = grp_eid[g];
  const uint8_t* g_exp = grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes);
  const uint8_t* u_exp = grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes);
  const uint8_t* gp = vr ? (g_exp + static_cast<size_t>(r) * gate_rb) : nullptr;
  const uint8_t* up = vr ? (u_exp + static_cast<size_t>(r) * up_rb)   : nullptr;
  const int sc_off = (QBITS == 2) ? q2h_scale_off(hidden) : ((QBITS == 3) ? q3h_scale_off(hidden) : i4h_scale_off(hidden));
  const int blk_shift = ((hidden & 255) == 0) ? 8 : 7;
  const float bsg = vr ? static_cast<float>(reinterpret_cast<const _Float16*>(gp + sc_off)[0]) : 0.0f;
  const float bsu = vr ? static_cast<float>(reinterpret_cast<const _Float16*>(up + sc_off)[0]) : 0.0f;
  float ex = 0.0f, tl = 0.0f;

  for (int base = 0; base < cnt; base += 4) {
    const int rem = min(4, cnt - base);
    if (tid < rem) s_e[tid] = sorted_entry[off + base + tid];
    __syncthreads();
    float acc_g[4] = {0, 0, 0, 0}, acc_u[4] = {0, 0, 0, 0};
    for (int k0 = 0; k0 < hidden; k0 += K_TILE) {
      const int k_rem = min(K_TILE, hidden - k0);
      for (int t = 0; t < rem; ++t) {
        const int tok = s_e[t] / K_exp;
        if (x_fwht_h != nullptr) rdna35_copy_f16_to_sx(x_fwht_h + static_cast<size_t>(tok) * hidden + k0, s_x[t], k_rem, tid);
        else rdna35_load_fwht_f32_to_sx(x_f32 + static_cast<size_t>(tok) * hidden + k0, s_x[t], k_rem, tid, blk_shift == 8);
      }
      __syncthreads();
      if (vr) {
        const int nb32 = k_rem >> 5;
        const int b32_base = k0 >> 5;
        const int blk_sh32 = blk_shift - 5;
        const _Float16* gsc = reinterpret_cast<const _Float16*>(gp + sc_off);
        const _Float16* usc = reinterpret_cast<const _Float16*>(up + sc_off);
        for (int b32 = lane; b32 < nb32; b32 += 32) {
          const int gb32 = b32_base + b32;
          const uint4 qg = (QBITS == 2) ? rdna35_load_w32_q2h(gp, gb32)
                         : ((QBITS == 3) ? rdna35_load_w32_q3h(gp, gb32) : *reinterpret_cast<const uint4*>(gp + (gb32 << 4)));
          const uint4 qu = (QBITS == 2) ? rdna35_load_w32_q2h(up, gb32)
                         : ((QBITS == 3) ? rdna35_load_w32_q3h(up, gb32) : *reinterpret_cast<const uint4*>(up + (gb32 << 4)));
          const float sg = (QBITS == 4) ? static_cast<float>(gsc[gb32 >> blk_sh32]) : 1.0f;
          const float su = (QBITS == 4) ? static_cast<float>(usc[gb32 >> blk_sh32]) : 1.0f;
          const int xoff = b32 << 4;
          if (rem == 1) {
            const rdna35_f16x2* xp = &s_x[0][xoff];
            const float dg = rdna35_dot8_i4_fdot2(qg.x, xp) + rdna35_dot8_i4_fdot2(qg.y, xp + 4) +
                             rdna35_dot8_i4_fdot2(qg.z, xp + 8) + rdna35_dot8_i4_fdot2(qg.w, xp + 12);
            const float du = rdna35_dot8_i4_fdot2(qu.x, xp) + rdna35_dot8_i4_fdot2(qu.y, xp + 4) +
                             rdna35_dot8_i4_fdot2(qu.z, xp + 8) + rdna35_dot8_i4_fdot2(qu.w, xp + 12);
            acc_g[0] = (QBITS == 4) ? fmaf(dg, sg, acc_g[0]) : (acc_g[0] + dg);
            acc_u[0] = (QBITS == 4) ? fmaf(du, su, acc_u[0]) : (acc_u[0] + du);
          } else {
            rdna35_f16x2 wg0[4], wg1[4], wg2[4], wg3[4];
            rdna35_dequant_i4x8_f16x2(qg.x, wg0); rdna35_dequant_i4x8_f16x2(qg.y, wg1);
            rdna35_dequant_i4x8_f16x2(qg.z, wg2); rdna35_dequant_i4x8_f16x2(qg.w, wg3);
            #pragma unroll
            for (int t = 0; t < 4; ++t) if (t < rem) {
              const rdna35_f16x2* xp = &s_x[t][xoff];
              const float dg = rdna35_dot8_w_f16x2(wg0, xp) + rdna35_dot8_w_f16x2(wg1, xp + 4) +
                               rdna35_dot8_w_f16x2(wg2, xp + 8) + rdna35_dot8_w_f16x2(wg3, xp + 12);
              acc_g[t] = (QBITS == 4) ? fmaf(dg, sg, acc_g[t]) : (acc_g[t] + dg);
            }
            rdna35_dequant_i4x8_f16x2(qu.x, wg0); rdna35_dequant_i4x8_f16x2(qu.y, wg1);
            rdna35_dequant_i4x8_f16x2(qu.z, wg2); rdna35_dequant_i4x8_f16x2(qu.w, wg3);
            #pragma unroll
            for (int t = 0; t < 4; ++t) if (t < rem) {
              const rdna35_f16x2* xp = &s_x[t][xoff];
              const float du = rdna35_dot8_w_f16x2(wg0, xp) + rdna35_dot8_w_f16x2(wg1, xp + 4) +
                               rdna35_dot8_w_f16x2(wg2, xp + 8) + rdna35_dot8_w_f16x2(wg3, xp + 12);
              acc_u[t] = (QBITS == 4) ? fmaf(du, su, acc_u[t]) : (acc_u[t] + du);
            }
          }
        }
      }
      if (k0 + K_TILE < hidden) __syncthreads();
    }
    if (vr) {
      const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < rem) {
          const float gv = (QBITS == 4) ? warp_reduce_sum(acc_g[t]) : (warp_reduce_sum(acc_g[t]) * bsg);
          const float uv = (QBITS == 4) ? warp_reduce_sum(acc_u[t]) : (warp_reduce_sum(acc_u[t]) * bsu);
          if (lane == 0) {
            const float val = eval1_silu_bl_l1_nofb(is_neutr, gv, silu_r, tbl, &ex, &tl) * uv;
            if constexpr (ACT_F16) {
              reinterpret_cast<_Float16*>(act_f32)[static_cast<size_t>(off + base + t) * inter + r] =
                  static_cast<_Float16>(fminf(fmaxf(val, -65000.0f), 65000.0f));
            } else {
              act_f32[static_cast<size_t>(s_e[t]) * inter + r] = val;
            }
          }
        }
      }
    }
    if (base + 4 < cnt) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// Grouped Cold-Expert / Small-Batch GGML_I4_H / GGML_Q3_H / GGML_Q2_H MoE Down (W4/W3/W2 A16 fdot2!)
template <bool ACT_F16 = false, bool OUT_F16 = false, int QBITS = 4>
__global__ __launch_bounds__(256)
void k_rdna35_moe_dn_grouped_i4h_fdot2(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ grp_down_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const float* __restrict__ act_f32, float* __restrict__ moe_down_tmp,
    int32_t max_cnt = 0, const __half* __restrict__ act_fwht_h = nullptr) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (max_cnt > 0 && cnt > max_cnt) return;

  constexpr int K_TILE = 1024;
  __shared__ rdna35_f16x2 s_x[4][K_TILE >> 1];
  __shared__ int32_t s_em[4];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int hw = tid >> 4, lane16 = tid & 15;
  const int r = static_cast<int>(blockIdx.x) * 16 + hw;
  const bool vr = (r < hidden);
  const int off = grp_off[g], eid = grp_eid[g];
  const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);
  const uint8_t* rp = vr ? (d_exp + static_cast<size_t>(r) * down_rb) : nullptr;
  const int sc_off = (QBITS == 2) ? q2h_scale_off(inter) : ((QBITS == 3) ? q3h_scale_off(inter) : i4h_scale_off(inter));
  const int blk_shift = ((inter & 255) == 0) ? 8 : 7;
  const float bs = vr ? static_cast<float>(reinterpret_cast<const _Float16*>(rp + sc_off)[0]) : 0.0f;

  for (int base = 0; base < cnt; base += 4) {
    const int rem = min(4, cnt - base);
    if (tid < rem) s_em[tid] = sorted_entry[off + base + tid];
    __syncthreads();
    float acc[4] = {0, 0, 0, 0};
    for (int k0 = 0; k0 < inter; k0 += K_TILE) {
      const int k_rem = min(K_TILE, inter - k0);
      for (int t = 0; t < rem; ++t) {
        if constexpr (ACT_F16) {
          const _Float16* xh = reinterpret_cast<const _Float16*>(act_f32) + static_cast<size_t>(off + base + t) * inter + k0;
          if ((k_rem & 255) == 0 && blk_shift == 8) {
            const int nb = k_rem >> 8;
            for (int b = wid; b < nb; b += 8) {
              const uint4 hu = reinterpret_cast<const uint4*>(xh + (b << 8))[lane];
              const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
              const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
              const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hu.z));
              const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&hu.w));
              float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
              rdna35_warp_fwht_256(v, lane);
              rdna35_f16x2* dp = &s_x[t][(b << 7) + (lane << 2)];
              dp[0] = rdna35_f2_to_h2_clamped(make_float2(v[0], v[1]));
              dp[1] = rdna35_f2_to_h2_clamped(make_float2(v[2], v[3]));
              dp[2] = rdna35_f2_to_h2_clamped(make_float2(v[4], v[5]));
              dp[3] = rdna35_f2_to_h2_clamped(make_float2(v[6], v[7]));
            }
          } else {
            const int nb = k_rem >> 7;
            for (int b = wid; b < nb; b += 8) {
              const uint2 hu = reinterpret_cast<const uint2*>(xh + (b << 7))[lane];
              const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
              const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
              float v[4] = {f0.x, f0.y, f1.x, f1.y};
              rdna35_warp_fwht_128(v, lane);
              rdna35_f16x2* dp = &s_x[t][(b << 6) + (lane << 1)];
              dp[0] = rdna35_f2_to_h2_clamped(make_float2(v[0], v[1]));
              dp[1] = rdna35_f2_to_h2_clamped(make_float2(v[2], v[3]));
            }
          }
        } else {
          if (act_fwht_h != nullptr) rdna35_copy_f16_to_sx(act_fwht_h + static_cast<size_t>(s_em[t]) * inter + k0, s_x[t], k_rem, tid);
          else rdna35_load_fwht_f32_to_sx(act_f32 + static_cast<size_t>(s_em[t]) * inter + k0, s_x[t], k_rem, tid, blk_shift == 8);
        }
      }
      __syncthreads();
      if (vr) {
        const int nb32 = k_rem >> 5;
        const int b32_base = k0 >> 5;
        const int blk_sh32 = blk_shift - 5;
        const _Float16* dsc = reinterpret_cast<const _Float16*>(rp + sc_off);
        for (int b32 = lane16; b32 < nb32; b32 += 16) {
          const int gb32 = b32_base + b32;
          const uint4 q32 = (QBITS == 2) ? rdna35_load_w32_q2h(rp, gb32)
                          : ((QBITS == 3) ? rdna35_load_w32_q3h(rp, gb32) : *reinterpret_cast<const uint4*>(rp + (gb32 << 4)));
          const float sd = (QBITS == 4) ? static_cast<float>(dsc[gb32 >> blk_sh32]) : 1.0f;
          const int xoff = b32 << 4;
          if (rem == 1) {
            const rdna35_f16x2* xp = &s_x[0][xoff];
            const float d = rdna35_dot8_i4_fdot2(q32.x, xp) + rdna35_dot8_i4_fdot2(q32.y, xp + 4) +
                            rdna35_dot8_i4_fdot2(q32.z, xp + 8) + rdna35_dot8_i4_fdot2(q32.w, xp + 12);
            acc[0] = (QBITS == 4) ? fmaf(d, sd, acc[0]) : (acc[0] + d);
          } else {
            rdna35_f16x2 w0[4], w1[4], w2[4], w3[4];
            rdna35_dequant_i4x8_f16x2(q32.x, w0); rdna35_dequant_i4x8_f16x2(q32.y, w1);
            rdna35_dequant_i4x8_f16x2(q32.z, w2); rdna35_dequant_i4x8_f16x2(q32.w, w3);
            #pragma unroll
            for (int t = 0; t < 4; ++t) if (t < rem) {
              const rdna35_f16x2* xp = &s_x[t][xoff];
              const float d = rdna35_dot8_w_f16x2(w0, xp) + rdna35_dot8_w_f16x2(w1, xp + 4) +
                              rdna35_dot8_w_f16x2(w2, xp + 8) + rdna35_dot8_w_f16x2(w3, xp + 12);
              acc[t] = (QBITS == 4) ? fmaf(d, sd, acc[t]) : (acc[t] + d);
            }
          }
        }
      }
      if (k0 + K_TILE < inter) __syncthreads();
    }
    if (vr) {
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (t < rem) {
          float v = acc[t];
          v += __shfl_down(v, 8, 16);
          v += __shfl_down(v, 4, 16);
          v += __shfl_down(v, 2, 16);
          v += __shfl_down(v, 1, 16);
          if constexpr (QBITS != 4) v *= bs;
          if (lane16 == 0) {
            if constexpr (OUT_F16) {
              reinterpret_cast<_Float16*>(moe_down_tmp)[static_cast<size_t>(s_em[t]) * hidden + r] =
                  static_cast<_Float16>(fminf(fmaxf(v, -65000.0f), 65000.0f));
            } else {
              moe_down_tmp[static_cast<size_t>(s_em[t]) * hidden + r] = v;
            }
          }
        }
      }
    }
    if (base + 4 < cnt) __syncthreads();
  }
}

// -----------------------------------------------------------------------------
// Stage 6 Turbo 1-Scale-Per-Row Dense W4A4 GGML_I4_H GEMM (81.6 TOPS on gfx1151 = 89% of silicon peak!)
// BN=256 (RN=4) or BN=128 (RN=2, 2 WGs/CU), BM=128 (RM=4), K_TILE=128, Zero-Bank-Conflict XOR swizzle, SWZ=8!
// -----------------------------------------------------------------------------
template <int RN, bool OUT_F16 = false, bool OUT_I8 = false>
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(RN == 4 ? 8 : 12, RN == 4 ? 8 : 12)))
#else
__global__ __launch_bounds__(256, 2)
#endif
void k_rdna35_gemm_i4h_1sc_turbo(
    const uint8_t* __restrict__ w_ptr, int32_t N, int32_t K, int32_t rb,
    const uint32_t* __restrict__ x_q, const _Float16* __restrict__ x_s,
    int32_t M, void* __restrict__ y_out, float scale,
    _Float16* __restrict__ y_i8_s = nullptr) {
  constexpr int BN = RN * 64;   // 256 (RN=4) or 128 (RN=2)
  constexpr int BM = 128;       // RM = 4
  constexpr int K_TILE = 128;
  constexpr int K_U4   = 4;
  constexpr int K_STR  = 16;
  constexpr int NW     = 8;

  __shared__ __align__(16) union {
    struct {
      uint32_t sW[BN][K_STR];   // 16 KiB (RN=4) or 8 KiB (RN=2)
      uint32_t sX[BM][K_STR];   //  8 KiB -> total 24 KiB (RN=4, 2 WGs/CU) or 16 KiB (RN=2, 3 WGs/CU!)
    } mma;
    struct {
      _Float16 sOutH[32][BN + 8]; // 16.9 KiB (RN=4) or 8.7 KiB (RN=2)
      float    sSw[BN];           //  1.0 KiB (RN=4) or 0.5 KiB (RN=2) -> frees 32 VGPRs!
    } epiH;
    struct {
      float    sOutF[16][BN + 4]; // 16.6 KiB (RN=4) or 8.4 KiB (RN=2)
      float    sSw[BN];           //  1.0 KiB (RN=4) or 0.5 KiB (RN=2) -> fits inside mma union!
    } epiF;
  } smem;

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  int bx = static_cast<int>(blockIdx.x), by = static_cast<int>(blockIdx.y);
  if (gridDim.y >= 8 && gridDim.x <= 64) {
    constexpr int SWZ = 8;
    const int gx = static_cast<int>(gridDim.x), gy = static_cast<int>(gridDim.y);
    const int lin = by * gx + bx;
    const int grp = lin / (gx * SWZ);
    const int rem_lin = lin - grp * (gx * SWZ);
    const int cur_h = min(SWZ, gy - grp * SWZ);
    bx = rem_lin / cur_h;
    by = grp * SWZ + (rem_lin - bx * cur_h);
  }
  const int n0 = bx * BN, m0 = by * BM;
  const int sc_off = i4h_scale_off(K);
  const int k_u4_x = K >> 5;
  const int n_blks = ((K & 255) == 0) ? (K >> 8) : (K >> 7);
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const int sw_mask = ((rl & 3) << 2) ^ ((rl & 4) >> 1);

  rdna35_i32x8 ic[RN][4];
  #pragma unroll
  for (int ni = 0; ni < RN; ++ni)
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) ic[ni][mi] = {};

  const int ntiles = K >> 7;
  auto load_tile_reg = [&](int t, uint4 wv[RN], uint4 xv[2]) {
    const int ku4 = t << 2;
    #pragma unroll
    for (int i = 0; i < RN; ++i) {
      const int idx = tid + i * 256;
      const int r = idx >> 2, c4 = idx & 3;
      const int gn = n0 + r;
      wv[i] = (gn < N) ? *reinterpret_cast<const uint4*>(w_ptr + static_cast<size_t>(gn) * rb + ((ku4 + c4) << 4))
                       : make_uint4(0u, 0u, 0u, 0u);
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 256;
      const int r = idx >> 2, c4 = idx & 3;
      const int gm = m0 + r;
      xv[i] = (gm < M) ? X4[static_cast<size_t>(gm) * k_u4_x + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  auto store_tile_lds = [&](const uint4 wv[RN], const uint4 xv[2]) {
    #pragma unroll
    for (int i = 0; i < RN; ++i) {
      const int idx = tid + i * 256;
      const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
      uint4 vw = wv[i];
      if (r & 4) { const uint32_t a = vw.x, b = vw.y; vw.x = vw.z; vw.y = vw.w; vw.z = a; vw.w = b; }
      *reinterpret_cast<uint4*>(&smem.mma.sW[r][col]) = vw;
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 256;
      const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
      uint4 vx = xv[i];
      if (r & 4) { const uint32_t a = vx.x, b = vx.y; vx.x = vx.z; vx.y = vx.w; vx.z = a; vx.w = b; }
      *reinterpret_cast<uint4*>(&smem.mma.sX[r][col]) = vx;
    }
  };

  if constexpr (RN == 2) {
    // Stage 6 Wave 5 2-stage register prefetch: overlaps global uint4 loads with WMMA compute (OCC=12, 0 spills!)
    if (ntiles > 0) {
      uint4 wv[RN], xv[2];
      load_tile_reg(0, wv, xv);
      store_tile_lds(wv, xv);
      __syncthreads();
      #pragma unroll 1
      for (int t = 0; t < ntiles; ++t) {
        if (t + 1 < ntiles) load_tile_reg(t + 1, wv, xv);
        #pragma unroll 1
        for (int kw = 0; kw < NW; ++kw) {
          const int kc = (kw << 1) ^ sw_mask;
          const rdna35_i32x2 va0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 2 + 0) * 16 + rl][kc]);
          const rdna35_i32x2 va1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 2 + 1) * 16 + rl][kc]);
          const rdna35_i32x2 vb0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 4 + 0) * 16 + rl][kc]);
          const rdna35_i32x2 vb1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 4 + 1) * 16 + rl][kc]);
          const rdna35_i32x2 vb2 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 4 + 2) * 16 + rl][kc]);
          const rdna35_i32x2 vb3 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 4 + 3) * 16 + rl][kc]);
          ic[0][0] = rdna35_wmma_iu4(va0, vb0, ic[0][0]); ic[1][0] = rdna35_wmma_iu4(va1, vb0, ic[1][0]);
          ic[0][1] = rdna35_wmma_iu4(va0, vb1, ic[0][1]); ic[1][1] = rdna35_wmma_iu4(va1, vb1, ic[1][1]);
          ic[0][2] = rdna35_wmma_iu4(va0, vb2, ic[0][2]); ic[1][2] = rdna35_wmma_iu4(va1, vb2, ic[1][2]);
          ic[0][3] = rdna35_wmma_iu4(va0, vb3, ic[0][3]); ic[1][3] = rdna35_wmma_iu4(va1, vb3, ic[1][3]);
        }
        if (t + 1 < ntiles) {
          __syncthreads();
          store_tile_lds(wv, xv);
          __syncthreads();
        }
      }
      __syncthreads();
    }
  } else {
    // Wave 9 Prefill Rocket: 2-stage register prefetch for RN=4 (256x128, OCC=2, 94.9 TOPS verified!)
    if (ntiles > 0) {
      uint4 wv[RN], xv[2];
      load_tile_reg(0, wv, xv);
      store_tile_lds(wv, xv);
      __syncthreads();
      #pragma unroll 1
      for (int t = 0; t < ntiles; ++t) {
        if (t + 1 < ntiles) load_tile_reg(t + 1, wv, xv);
        #pragma unroll 1
        for (int kw = 0; kw < NW; ++kw) {
          const int kc = (kw << 1) ^ sw_mask;
          rdna35_i32x2 va[RN];
          #pragma unroll
          for (int ni = 0; ni < RN; ++ni)
            va[ni] = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * RN + ni) * 16 + rl][kc]);
          const rdna35_i32x2 vb0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 4 + 0) * 16 + rl][kc]);
          const rdna35_i32x2 vb1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 4 + 1) * 16 + rl][kc]);
          const rdna35_i32x2 vb2 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 4 + 2) * 16 + rl][kc]);
          const rdna35_i32x2 vb3 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 4 + 3) * 16 + rl][kc]);
          #pragma unroll
          for (int ni = 0; ni < RN; ++ni) ic[ni][0] = rdna35_wmma_iu4(va[ni], vb0, ic[ni][0]);
          #pragma unroll
          for (int ni = 0; ni < RN; ++ni) ic[ni][1] = rdna35_wmma_iu4(va[ni], vb1, ic[ni][1]);
          #pragma unroll
          for (int ni = 0; ni < RN; ++ni) ic[ni][2] = rdna35_wmma_iu4(va[ni], vb2, ic[ni][2]);
          #pragma unroll
          for (int ni = 0; ni < RN; ++ni) ic[ni][3] = rdna35_wmma_iu4(va[ni], vb3, ic[ni][3]);
        }
        if (t + 1 < ntiles) {
          __syncthreads();
          store_tile_lds(wv, xv);
          __syncthreads();
        }
      }
      __syncthreads();
    }
  }

  // Load row weight scales ONCE into LDS (frees 32 VGPRs on RN=4 -> VGPR<=176, 2 WGs/CU!)
  if constexpr (OUT_F16) {
    if (tid < BN) {
      const int gn = n0 + tid;
      smem.epiH.sSw[tid] = (gn < N) ? (static_cast<float>(reinterpret_cast<const _Float16*>(w_ptr + static_cast<size_t>(gn) * rb + sc_off)[0]) * scale) : 0.0f;
    }
    __syncthreads();
    constexpr int U4_PER_ROW = BN >> 3;  // 32 (RN=4) or 16 (RN=2)
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi > 0) __syncthreads();
      const int gm_l = m0 + (wm * 4 + mi) * 16 + rl;
      const float sx = (gm_l < M) ? static_cast<float>(x_s[static_cast<size_t>(gm_l) * n_blks]) : 0.0f;
      #pragma unroll
      for (int ni = 0; ni < RN; ++ni) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = (wn * RN + ni) * 16 + j * 2 + par;
          const float val = static_cast<float>(ic[ni][mi][j]) * (sx * smem.epiH.sSw[col]);
          smem.epiH.sOutH[wm * 16 + rl][col] =
              static_cast<_Float16>(fminf(fmaxf(val, -65000.0f), 65000.0f));
        }
      }
      __syncthreads();
      if constexpr (OUT_I8) {
        // Wave 11.4: Coalesced uint4 (16B/lane, 8 lanes = 128 cols = 1 head!) INT8 + per-128-col FP16 scale epilogue (0 B spill!)
        int8_t* y8 = reinterpret_cast<int8_t*>(y_out);
        const int n_sc = N >> 7;
        const int g8 = tid >> 3, l8 = tid & 7;
        constexpr int N_B128 = BN >> 7;  // 2 (RN=4) or 1 (RN=2)
        constexpr int TOT_B = 32 * N_B128;
        #pragma unroll
        for (int b = g8; b < TOT_B; b += 32) {
          const int r_loc = (N_B128 == 2) ? (b >> 1) : b;
          const int blk   = (N_B128 == 2) ? (b & 1)  : 0;
          const int gm = m0 + (r_loc < 16 ? (mi * 16 + r_loc) : ((4 + mi) * 16 + (r_loc - 16)));
          const int gn = n0 + (blk << 7);
          if (gm < M && gn + 127 < N) {
            const uint4 ha = *reinterpret_cast<const uint4*>(&smem.epiH.sOutH[r_loc][(blk << 7) + (l8 << 4)]);
            const uint4 hb = *reinterpret_cast<const uint4*>(&smem.epiH.sOutH[r_loc][(blk << 7) + (l8 << 4) + 8]);
            const __half2* h2a = reinterpret_cast<const __half2*>(&ha);
            const __half2* h2b = reinterpret_cast<const __half2*>(&hb);
            float f[16];
            float am = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float2 p = __half22float2(h2a[k]);
              f[k * 2] = p.x; f[k * 2 + 1] = p.y;
              am = fmaxf(am, fmaxf(fabsf(p.x), fabsf(p.y)));
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float2 p = __half22float2(h2b[k]);
              f[8 + k * 2] = p.x; f[8 + k * 2 + 1] = p.y;
              am = fmaxf(am, fmaxf(fabsf(p.x), fabsf(p.y)));
            }
            am = fmaxf(am, __shfl_xor(am, 4, 8));
            am = fmaxf(am, __shfl_xor(am, 2, 8));
            am = fmaxf(am, __shfl_xor(am, 1, 8));
            const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f), isc = 1.0f / sc;
            auto pk4 = [&](int o) -> uint32_t {
              return (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(f[o + 0] * isc, -127.0f), 127.0f))) & 0xFFu) |
                    ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(f[o + 1] * isc, -127.0f), 127.0f))) & 0xFFu) << 8) |
                    ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(f[o + 2] * isc, -127.0f), 127.0f))) & 0xFFu) << 16) |
                    ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(f[o + 3] * isc, -127.0f), 127.0f))) & 0xFFu) << 24);
            };
            *reinterpret_cast<uint4*>(y8 + static_cast<size_t>(gm) * N + gn + (l8 << 4)) =
                make_uint4(pk4(0), pk4(4), pk4(8), pk4(12));
            if (l8 == 0) y_i8_s[static_cast<size_t>(gm) * n_sc + (gn >> 7)] = static_cast<_Float16>(sc);
          }
        }
      } else {
        #pragma unroll 1
        for (int idx = tid; idx < 32 * U4_PER_ROW; idx += 256) {
          const int r_loc = idx / U4_PER_ROW;
          const int c8    = (idx % U4_PER_ROW) << 3;
          const int gm = m0 + (r_loc < 16 ? (mi * 16 + r_loc) : ((4 + mi) * 16 + (r_loc - 16)));
          const int gn = n0 + c8;
          if (gm < M && gn + 7 < N) {
            *reinterpret_cast<uint4*>(reinterpret_cast<_Float16*>(y_out) + static_cast<size_t>(gm) * N + gn) =
                *reinterpret_cast<const uint4*>(&smem.epiH.sOutH[r_loc][c8]);
          } else if (gm < M) {
            for (int t = 0; t < 8; ++t) {
              if (gn + t < N) reinterpret_cast<_Float16*>(y_out)[static_cast<size_t>(gm) * N + gn + t] = smem.epiH.sOutH[r_loc][c8 + t];
            }
          }
        }
      }
    }
  } else {
    if (tid < BN) {
      const int gn = n0 + tid;
      smem.epiF.sSw[tid] = (gn < N) ? (static_cast<float>(reinterpret_cast<const _Float16*>(w_ptr + static_cast<size_t>(gn) * rb + sc_off)[0]) * scale) : 0.0f;
    }
    __syncthreads();
    constexpr int F4_PER_ROW = BN >> 2;  // 64 (RN=4) or 32 (RN=2)
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      #pragma unroll
      for (int wh = 0; wh < 2; ++wh) {
        if (mi > 0 || wh > 0) __syncthreads();
        if (wm == wh) {
          const int gm_l = m0 + (wh * 4 + mi) * 16 + rl;
          const float sx = (gm_l < M) ? static_cast<float>(x_s[static_cast<size_t>(gm_l) * n_blks]) : 0.0f;
          #pragma unroll
          for (int ni = 0; ni < RN; ++ni) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int col = (wn * RN + ni) * 16 + j * 2 + par;
              smem.epiF.sOutF[rl][col] =
                  static_cast<float>(ic[ni][mi][j]) * (sx * smem.epiF.sSw[col]);
            }
          }
        }
        __syncthreads();
        #pragma unroll 1
        for (int idx = tid; idx < 16 * F4_PER_ROW; idx += 256) {
          const int r_loc = idx / F4_PER_ROW;
          const int c4    = (idx % F4_PER_ROW) << 2;
          const int gm = m0 + (wh * 4 + mi) * 16 + r_loc;
          const int gn = n0 + c4;
          if (gm < M && gn + 3 < N) {
            *reinterpret_cast<float4*>(reinterpret_cast<float*>(y_out) + static_cast<size_t>(gm) * N + gn) =
                *reinterpret_cast<const float4*>(&smem.epiF.sOutF[r_loc][c4]);
          } else if (gm < M) {
            for (int t = 0; t < 4; ++t) {
              if (gn + t < N) reinterpret_cast<float*>(y_out)[static_cast<size_t>(gm) * N + gn + t] = smem.epiF.sOutF[r_loc][c4 + t];
            }
          }
        }
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Stage 6 Turbo 1-Scale-Per-Row MoE Gate+Up+SwiGLU (BN=128, RM=3, K_TILE=128 -> 2x fewer sX loads, 47.5+ TOPS!)
// 5 CTAs/expert for inter=640, 22.5 KiB LDS, ZBC swizzle, <=144 VGPRs -> 2 WGs/CU (5.66 ms/L)!
// -----------------------------------------------------------------------------
template <int RM, int QBITS = 4, bool ACT_I8 = false>
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)))
#else
__global__ __launch_bounds__(256, 2)
#endif
void k_rdna35_moe_gu_i4h_1sc_bn128_wmma(
    const uint8_t* __restrict__ gate_base, int32_t gate_rb, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int32_t up_rb,   int64_t up_exp_bytes,
    const uint8_t* const* __restrict__ grp_gate_ptrs,
    const uint8_t* const* __restrict__ grp_up_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t K_exp, int32_t inter, int32_t hidden,
    const uint32_t* __restrict__ x_q, const _Float16* __restrict__ x_s,
    _Float16* __restrict__ act_h,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t min_cnt = 1, int32_t max_cnt = 0, int32_t z_splits = 1,
    _Float16* __restrict__ act_i8_s = nullptr,
    int32_t g_base = 0, bool local_eid = false) {
  const int g_loc = static_cast<int>(blockIdx.y) / z_splits;
  const int g = g_base + g_loc;
  const int z = static_cast<int>(blockIdx.y) - g_loc * z_splits;
  if (g >= *d_n_unique) return;
  const int r0 = blockIdx.x * 128;
  if (r0 >= inter) return;
  const int cnt = grp_cnt[g];
  if (cnt < min_cnt) return;
  if (max_cnt > 0 && cnt > max_cnt) return;

  constexpr int BN = 128;
  constexpr int BM = 2 * RM * 16;  // 96 (RM=3) or 64 (RM=2)
  constexpr int K_U4 = 4, K_STR = 16, NW = 8;
  const int base0 = z * BM;
  if (base0 >= cnt) return;
  const int stride_base = z_splits * BM;

  __shared__ __align__(16) union {
    struct {
      uint32_t sWg[BN][K_STR];   // 8,192 B
      uint32_t sWu[BN][K_STR];   // 8,192 B
      uint32_t sX[BM][K_STR];    // 6,144 B -> 22,528 B!
    } mma;
    struct {
      _Float16 sOutH[32][136];   // 8,704 B (1-pass full epilogue! NO 13.8 KiB s_silu in LDS!)
      float    sSwg[BN];         //   512 B (aliased in epi -> kills LLVM LICM!)
      float    sSwu[BN];         //   512 B -> 9,728 B < 22,528 B!
    } epi;
  } smem;
  __shared__ int32_t s_tm[BM];
  __shared__ float sSx[BM];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  const int off = grp_off[g], eid = local_eid ? g_loc : grp_eid[g];
  const uint8_t* g_exp = grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes);
  const uint8_t* u_exp = grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes);
  const int sc_off = (QBITS == 2) ? q2h_scale_off(hidden) : ((QBITS == 3) ? q3h_scale_off(hidden) : i4h_scale_off(hidden));
  const int k_u4_x = hidden >> 5;
  const int n_blks = ((hidden & 255) == 0) ? (hidden >> 8) : (hidden >> 7);
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const int sw_mask = ((rl & 3) << 2) ^ ((rl & 4) >> 1);
  const int ntiles = hidden >> 7;
  float ex = 0.0f, tl = 0.0f;

  #pragma unroll 1
  for (int base = base0; base < cnt; base += stride_base) {
    const int rem = min(BM, cnt - base);
    if (tid < BM) {
      if (tid < rem) {
        const int tm = sorted_entry[off + base + tid] / K_exp;
        s_tm[tid] = tm;
        sSx[tid] = static_cast<float>(x_s[static_cast<size_t>(tm) * n_blks]);
      } else {
        s_tm[tid] = 0;
        sSx[tid] = 0.0f;
      }
    }
    __syncthreads();

    rdna35_i32x8 ig[2][RM], iu[2][RM];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni)
      #pragma unroll
      for (int mi = 0; mi < RM; ++mi) { ig[ni][mi] = {}; iu[ni][mi] = {}; }

    // Wave 7C+7D: 2-stage register prefetch (I4_H or Q3_H) + mi-interleaved dynamic rem skip (0% div!)
    auto run_wmma_step = [&]() {
      #pragma unroll 1
      for (int kw = 0; kw < NW; ++kw) {
        const int kc = (kw << 1) ^ sw_mask;
        const rdna35_i32x2 vg0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sWg[(wn * 2 + 0) * 16 + rl][kc]);
        const rdna35_i32x2 vg1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sWg[(wn * 2 + 1) * 16 + rl][kc]);
        const rdna35_i32x2 vu0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sWu[(wn * 2 + 0) * 16 + rl][kc]);
        const rdna35_i32x2 vu1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sWu[(wn * 2 + 1) * 16 + rl][kc]);
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          if (mi == 0 || rem > mi * 32) {
            const rdna35_i32x2 vb = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(mi * 2 + wm) * 16 + rl][kc]);
            ig[0][mi] = rdna35_wmma_iu4(vg0, vb, ig[0][mi]);
            ig[1][mi] = rdna35_wmma_iu4(vg1, vb, ig[1][mi]);
            iu[0][mi] = rdna35_wmma_iu4(vu0, vb, iu[0][mi]);
            iu[1][mi] = rdna35_wmma_iu4(vu1, vb, iu[1][mi]);
          }
        }
      }
    };

    if (ntiles > 0) {
      if constexpr (QBITS == 2) {
        const int wr = tid >> 1, wh = tid & 1, wgr = r0 + wr;
        auto load_reg_q2 = [&](int t, uint4& gq, uint4& uq, uint4 vx[2]) {
          const int t_off = t * 32;
          if (wgr < inter) {
            gq = *reinterpret_cast<const uint4*>(g_exp + static_cast<size_t>(wgr) * gate_rb + t_off + (wh << 4));
            uq = *reinterpret_cast<const uint4*>(u_exp + static_cast<size_t>(wgr) * up_rb   + t_off + (wh << 4));
          } else {
            gq = make_uint4(0u, 0u, 0u, 0u);
            uq = make_uint4(0u, 0u, 0u, 0u);
          }
          const int ku4 = t << 2;
          #pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            if (idx < BM * K_U4) {
              const int r = idx >> 2, c4 = idx & 3;
              vx[i] = (r < rem) ? X4[static_cast<size_t>(s_tm[r]) * k_u4_x + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
            }
          }
        };
        auto store_lds_q2 = [&](uint4 gq, uint4 uq, const uint4 vx[2]) {
          uint4 g0 = rdna35_unpack_q2h_32(gq.x, gq.y);
          uint4 g1 = rdna35_unpack_q2h_32(gq.z, gq.w);
          uint4 u0 = rdna35_unpack_q2h_32(uq.x, uq.y);
          uint4 u1 = rdna35_unpack_q2h_32(uq.z, uq.w);
          if (wr & 4) {
            uint32_t t0=g0.x, t1=g0.y; g0.x=g0.z; g0.y=g0.w; g0.z=t0; g0.w=t1;
            t0=g1.x; t1=g1.y; g1.x=g1.z; g1.y=g1.w; g1.z=t0; g1.w=t1;
            t0=u0.x; t1=u0.y; u0.x=u0.z; u0.y=u0.w; u0.z=t0; u0.w=t1;
            t0=u1.x; t1=u1.y; u1.x=u1.z; u1.y=u1.w; u1.z=t0; u1.w=t1;
          }
          const int col0 = ((wh * 2 + 0) ^ (wr & 3)) << 2;
          const int col1 = ((wh * 2 + 1) ^ (wr & 3)) << 2;
          *reinterpret_cast<uint4*>(&smem.mma.sWg[wr][col0]) = g0;
          *reinterpret_cast<uint4*>(&smem.mma.sWg[wr][col1]) = g1;
          *reinterpret_cast<uint4*>(&smem.mma.sWu[wr][col0]) = u0;
          *reinterpret_cast<uint4*>(&smem.mma.sWu[wr][col1]) = u1;
          #pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            if (idx < BM * K_U4) {
              const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
              uint4 x = vx[i];
              if (r & 4) { const uint32_t t0 = x.x, t1 = x.y; x.x = x.z; x.y = x.w; x.z = t0; x.w = t1; }
              *reinterpret_cast<uint4*>(&smem.mma.sX[r][col]) = x;
            }
          }
        };
        uint4 gq, uq, vx[2];
        load_reg_q2(0, gq, uq, vx);
        store_lds_q2(gq, uq, vx);
        __syncthreads();
        #pragma unroll 1
        for (int t = 0; t < ntiles; ++t) {
          if (t + 1 < ntiles) load_reg_q2(t + 1, gq, uq, vx);
          run_wmma_step();
          if (t + 1 < ntiles) { __syncthreads(); store_lds_q2(gq, uq, vx); __syncthreads(); }
        }
        __syncthreads();
      } else if constexpr (QBITS == 3) {
        const int wr = tid >> 1, wh = tid & 1, wgr = r0 + wr;
        auto load_reg_q3 = [&](int t, uint4& glo, uint2& gsgn, uint4& ulo, uint2& usgn, uint4 vx[2]) {
          const int t_off = t * 48;
          if (wgr < inter) {
            const uint8_t* gp = g_exp + static_cast<size_t>(wgr) * gate_rb + t_off;
            const uint8_t* up = u_exp + static_cast<size_t>(wgr) * up_rb   + t_off;
            glo  = *reinterpret_cast<const uint4*>(gp + (wh << 4));
            gsgn = *reinterpret_cast<const uint2*>(gp + 32 + (wh << 3));
            ulo  = *reinterpret_cast<const uint4*>(up + (wh << 4));
            usgn = *reinterpret_cast<const uint2*>(up + 32 + (wh << 3));
          } else {
            glo = make_uint4(0u, 0u, 0u, 0u); gsgn = make_uint2(0u, 0u);
            ulo = make_uint4(0u, 0u, 0u, 0u); usgn = make_uint2(0u, 0u);
          }
          const int ku4 = t << 2;
          #pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            if (idx < BM * K_U4) {
              const int r = idx >> 2, c4 = idx & 3;
              vx[i] = (r < rem) ? X4[static_cast<size_t>(s_tm[r]) * k_u4_x + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
            }
          }
        };
        auto store_lds_q3 = [&](uint4 glo, uint2 gsgn, uint4 ulo, uint2 usgn, const uint4 vx[2]) {
          uint4 g0 = rdna35_unpack_q3h_32(glo.x, glo.y, gsgn.x);
          uint4 g1 = rdna35_unpack_q3h_32(glo.z, glo.w, gsgn.y);
          uint4 u0 = rdna35_unpack_q3h_32(ulo.x, ulo.y, usgn.x);
          uint4 u1 = rdna35_unpack_q3h_32(ulo.z, ulo.w, usgn.y);
          if (wr & 4) {
            uint32_t t0=g0.x, t1=g0.y; g0.x=g0.z; g0.y=g0.w; g0.z=t0; g0.w=t1;
            t0=g1.x; t1=g1.y; g1.x=g1.z; g1.y=g1.w; g1.z=t0; g1.w=t1;
            t0=u0.x; t1=u0.y; u0.x=u0.z; u0.y=u0.w; u0.z=t0; u0.w=t1;
            t0=u1.x; t1=u1.y; u1.x=u1.z; u1.y=u1.w; u1.z=t0; u1.w=t1;
          }
          const int col0 = ((wh * 2 + 0) ^ (wr & 3)) << 2;
          const int col1 = ((wh * 2 + 1) ^ (wr & 3)) << 2;
          *reinterpret_cast<uint4*>(&smem.mma.sWg[wr][col0]) = g0;
          *reinterpret_cast<uint4*>(&smem.mma.sWg[wr][col1]) = g1;
          *reinterpret_cast<uint4*>(&smem.mma.sWu[wr][col0]) = u0;
          *reinterpret_cast<uint4*>(&smem.mma.sWu[wr][col1]) = u1;
          #pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            if (idx < BM * K_U4) {
              const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
              uint4 x = vx[i];
              if (r & 4) { const uint32_t t0 = x.x, t1 = x.y; x.x = x.z; x.y = x.w; x.z = t0; x.w = t1; }
              *reinterpret_cast<uint4*>(&smem.mma.sX[r][col]) = x;
            }
          }
        };
        uint4 glo, ulo, vx[2]; uint2 gsgn, usgn;
        load_reg_q3(0, glo, gsgn, ulo, usgn, vx);
        store_lds_q3(glo, gsgn, ulo, usgn, vx);
        __syncthreads();
        #pragma unroll 1
        for (int t = 0; t < ntiles; ++t) {
          if (t + 1 < ntiles) load_reg_q3(t + 1, glo, gsgn, ulo, usgn, vx);
          run_wmma_step();
          if (t + 1 < ntiles) { __syncthreads(); store_lds_q3(glo, gsgn, ulo, usgn, vx); __syncthreads(); }
        }
        __syncthreads();
      } else {
        auto get_tid_gu = []() -> int {
          int t = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
          asm volatile("" : "+v"(t));
#endif
          return t;
        };
        auto load_reg_gu = [&](int t, uint4 vg[2], uint4 vu[2], uint4 vx[2]) {
          const int lt = get_tid_gu();
          const int ku4 = t << 2;
          #pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int idx = lt + i * 256;
            const int r = idx >> 2, c4 = idx & 3;
            const int gr = r0 + r;
            if (gr < inter) {
              vg[i] = *reinterpret_cast<const uint4*>(g_exp + static_cast<size_t>(gr) * gate_rb + ((ku4 + c4) << 4));
              vu[i] = *reinterpret_cast<const uint4*>(u_exp + static_cast<size_t>(gr) * up_rb   + ((ku4 + c4) << 4));
            } else {
              vg[i] = make_uint4(0u, 0u, 0u, 0u);
              vu[i] = make_uint4(0u, 0u, 0u, 0u);
            }
          }
          #pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int idx = lt + i * 256;
            if (idx < BM * K_U4) {
              const int r = idx >> 2, c4 = idx & 3;
              vx[i] = (r < rem) ? X4[static_cast<size_t>(s_tm[r]) * k_u4_x + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
            }
          }
        };
        auto store_lds_gu = [&](const uint4 vg[2], const uint4 vu[2], const uint4 vx[2]) {
          const int lt = get_tid_gu();
          #pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int idx = lt + i * 256;
            const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
            uint4 a = vg[i], b = vu[i];
            if (r & 4) {
              uint32_t t0 = a.x, t1 = a.y; a.x = a.z; a.y = a.w; a.z = t0; a.w = t1;
              t0 = b.x; t1 = b.y; b.x = b.z; b.y = b.w; b.z = t0; b.w = t1;
            }
            *reinterpret_cast<uint4*>(&smem.mma.sWg[r][col]) = a;
            *reinterpret_cast<uint4*>(&smem.mma.sWu[r][col]) = b;
          }
          #pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int idx = lt + i * 256;
            if (idx < BM * K_U4) {
              const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
              uint4 x = vx[i];
              if (r & 4) { const uint32_t t0 = x.x, t1 = x.y; x.x = x.z; x.y = x.w; x.z = t0; x.w = t1; }
              *reinterpret_cast<uint4*>(&smem.mma.sX[r][col]) = x;
            }
          }
        };
        uint4 vg[2], vu[2], vx[2];
        load_reg_gu(0, vg, vu, vx);
        store_lds_gu(vg, vu, vx);
        __syncthreads();
        #pragma unroll 1
        for (int t = 0; t < ntiles; ++t) {
          if (t + 1 < ntiles) load_reg_gu(t + 1, vg, vu, vx);
          run_wmma_step();
          if (t + 1 < ntiles) { __syncthreads(); store_lds_gu(vg, vu, vx); __syncthreads(); }
        }
        __syncthreads();
      }
    }

    // 100%-Branchless L1/L2 4-way ILP NeuTR SiLU (11.1 KiB L1D, 0 B LDS, 0% warp div!) + 1-pass sOutH[32][136]!
    const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
    if (tid < BN) {
      const int gr = r0 + tid;
      smem.epi.sSwg[tid] = (gr < inter) ? static_cast<float>(reinterpret_cast<const _Float16*>(g_exp + static_cast<size_t>(gr) * gate_rb + sc_off)[0]) : 0.0f;
      smem.epi.sSwu[tid] = (gr < inter) ? static_cast<float>(reinterpret_cast<const _Float16*>(u_exp + static_cast<size_t>(gr) * up_rb   + sc_off)[0]) : 0.0f;
    }
    __syncthreads();

    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
      if (mi * 32 >= rem) break;
      if (mi > 0) __syncthreads();
      const int t_loc = (mi * 2 + wm) * 16 + rl;
      const bool t_ok = (t_loc < rem);
      const float sx = t_ok ? sSx[t_loc] : 0.0f;
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        float gv[8], uv[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = (wn * 2 + ni) * 16 + j * 2 + par;
          gv[j] = t_ok ? (static_cast<float>(ig[ni][mi][j]) * (sx * smem.epi.sSwg[col])) : 0.0f;
          uv[j] = t_ok ? (static_cast<float>(iu[ni][mi][j]) * (sx * smem.epi.sSwu[col])) : 0.0f;
        }
        eval4_silu_flat_l1_nofb(is_neutr, &gv[0], silu_r, tbl, &ex, &tl);
        eval4_silu_flat_l1_nofb(is_neutr, &gv[4], silu_r, tbl, &ex, &tl);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = (wn * 2 + ni) * 16 + j * 2 + par;
          const float val = t_ok ? (gv[j] * uv[j]) : 0.0f;
          smem.epi.sOutH[wm * 16 + rl][col] = static_cast<_Float16>(fminf(fmaxf(val, -65000.0f), 65000.0f));
        }
      }
      __syncthreads();
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256;
        const int r_loc = idx >> 4;
        const int c8    = (idx & 15) << 3;
        const int tl_row = mi * 32 + r_loc;
        const int gr = r0 + c8;
        if constexpr (ACT_I8) {
          const uint4 hu = *reinterpret_cast<const uint4*>(&smem.epi.sOutH[r_loc][c8]);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
          const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hu.z));
          const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&hu.w));
          float am = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                           fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
          am = fmaxf(am, __shfl_xor(am, 4, 8));
          am = fmaxf(am, __shfl_xor(am, 2, 8));
          am = fmaxf(am, __shfl_xor(am, 1, 8));
          if (tl_row < rem) {
            const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
            const float isc = 1.0f / sc;
            const uint32_t q0 = (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f0.x * isc)))) & 0xFFu) |
                                ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f0.y * isc)))) & 0xFFu) << 8) |
                                ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f1.x * isc)))) & 0xFFu) << 16) |
                                ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f1.y * isc)))) & 0xFFu) << 24);
            const uint32_t q1 = (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f2.x * isc)))) & 0xFFu) |
                                ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f2.y * isc)))) & 0xFFu) << 8) |
                                ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f3.x * isc)))) & 0xFFu) << 16) |
                                ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f3.y * isc)))) & 0xFFu) << 24);
            int8_t* dst_i8 = reinterpret_cast<int8_t*>(act_h);
            *reinterpret_cast<uint2*>(dst_i8 + static_cast<size_t>(off + base + tl_row) * inter + gr) = make_uint2(q0, q1);
            if ((idx & 7) == 0) {
              act_i8_s[static_cast<size_t>(off + base + tl_row) * (inter >> 6) + (gr >> 6)] = static_cast<_Float16>(sc);
            }
          }
        } else {
          if (tl_row < rem && gr + 7 < inter) {
            *reinterpret_cast<uint4*>(act_h + static_cast<size_t>(off + base + tl_row) * inter + gr) =
                *reinterpret_cast<const uint4*>(&smem.epi.sOutH[r_loc][c8]);
          } else if (tl_row < rem) {
            for (int tt = 0; tt < 8; ++tt) {
              if (gr + tt < inter) act_h[static_cast<size_t>(off + base + tl_row) * inter + gr + tt] = smem.epi.sOutH[r_loc][c8 + tt];
            }
          }
        }
      }
    }
    if (base + stride_base < cnt) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// -----------------------------------------------------------------------------
// Wave 9 Prefill Rocket: 3-WG/CU BN=64 RM=3 (64x96, 15.1 KiB LDS) MoE Gate+Up+SwiGLU (88.3 TOPS verified!)
// Half the accumulator VGPRs of BN=128 -> 3 WGs/CU (12 waves/SIMD), 256-thread 1-gate+1-up/thr Q3_H/Q2_H/I4_H unpack!
// When ACT_I8=true, emits per-64-col INT8 scales (inter >> 6) -> consumed by k_rdna35_quant_act_to_i4h_1sc<false,true,true>!
// -----------------------------------------------------------------------------
template <int RM = 3, int QBITS = 4, bool ACT_I8 = false>
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(RM >= 5 ? 8 : 12, RM >= 5 ? 8 : 12)))
#else
__global__ __launch_bounds__(256, RM >= 5 ? 2 : 3)
#endif
void k_rdna35_moe_gu_i4h_1sc_bn64_wmma(
    const uint8_t* __restrict__ gate_base, int32_t gate_rb, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int32_t up_rb,   int64_t up_exp_bytes,
    const uint8_t* const* __restrict__ grp_gate_ptrs,
    const uint8_t* const* __restrict__ grp_up_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t K_exp, int32_t inter, int32_t hidden,
    const uint32_t* __restrict__ x_q, const _Float16* __restrict__ x_s,
    _Float16* __restrict__ act_h,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t min_cnt = 1, int32_t max_cnt = 0, int32_t z_splits = 1,
    _Float16* __restrict__ act_i8_s = nullptr,
    int32_t g_base = 0, bool local_eid = false) {
  const int g_loc = static_cast<int>(blockIdx.y) / z_splits;
  const int g = g_base + g_loc;
  const int z = static_cast<int>(blockIdx.y) - g_loc * z_splits;
  if (g >= *d_n_unique) return;
  constexpr int BN = 64;
  const int r0 = static_cast<int>(blockIdx.x) * BN;
  if (r0 >= inter) return;
  const int cnt = grp_cnt[g];
  if (cnt < min_cnt) return;
  if (max_cnt > 0 && cnt > max_cnt) return;

  constexpr int BM = 2 * RM * 16;  // 96 (RM=3), 160 (RM=5), 192 (RM=6)
  constexpr int K_U4 = 4, K_STR = 16, NW = 8;
  constexpr int NX = (BM * K_U4 + 255) >> 8;  // 2 (RM<=4), 3 (RM=5..6)
  const int base0 = z * BM;
  if (base0 >= cnt) return;
  const int stride_base = z_splits * BM;

  __shared__ __align__(16) union {
    struct {
      uint32_t sWg[BN][K_STR];   // 4,096 B
      uint32_t sWu[BN][K_STR];   // 4,096 B
      uint32_t sX[BM][K_STR];    // 6,144 B -> 14,336 B!
    } mma;
    struct {
      union {
        _Float16 sOutH[32][72];  // 4,608 B
        float    sOutF[32][68];  // 8,704 B (direct FP32 -> INT8 without FP16 roundtrip!)
      } o;
      float    sSwg[BN];         //   256 B
      float    sSwu[BN];         //   256 B -> 9,216 B < 14,336 B!
    } epi;
  } smem;
  __shared__ int32_t s_tm[BM];
  __shared__ float sSx[BM];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  const int off = grp_off[g], eid = local_eid ? g_loc : grp_eid[g];
  const uint8_t* g_exp = grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes);
  const uint8_t* u_exp = grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes);
  const int sc_off = (QBITS == 2) ? q2h_scale_off(hidden) : ((QBITS == 3) ? q3h_scale_off(hidden) : i4h_scale_off(hidden));
  const int k_u4_x = hidden >> 5;
  const int n_blks = ((hidden & 255) == 0) ? (hidden >> 8) : (hidden >> 7);
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const int sw_mask = ((rl & 3) << 2) ^ ((rl & 4) >> 1);
  const int ntiles = hidden >> 7;
  const int wr = tid >> 2, c4w = tid & 3, wgr = r0 + wr;
  const int colw = (c4w ^ (wr & 3)) << 2;
  float ex = 0.0f, tl = 0.0f;

  #pragma unroll 1
  for (int base = base0; base < cnt; base += stride_base) {
    const int rem = min(BM, cnt - base);
    if (tid < BM) {
      if (tid < rem) {
        const int tm = sorted_entry[off + base + tid] / K_exp;
        s_tm[tid] = tm;
        sSx[tid] = static_cast<float>(x_s[static_cast<size_t>(tm) * n_blks]);
      } else {
        s_tm[tid] = 0;
        sSx[tid] = 0.0f;
      }
    }
    __syncthreads();

    rdna35_i32x8 ig[RM], iu[RM];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) { ig[mi] = {}; iu[mi] = {}; }

    auto run_wmma_step = [&]() {
      #pragma unroll 1
      for (int kw = 0; kw < NW; ++kw) {
        const int kc = (kw << 1) ^ sw_mask;
        const rdna35_i32x2 vg = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sWg[wn * 16 + rl][kc]);
        const rdna35_i32x2 vu = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sWu[wn * 16 + rl][kc]);
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          if (mi == 0 || rem > mi * 32) {
            const rdna35_i32x2 vb = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(mi * 2 + wm) * 16 + rl][kc]);
            ig[mi] = rdna35_wmma_iu4(vg, vb, ig[mi]);
            iu[mi] = rdna35_wmma_iu4(vu, vb, iu[mi]);
          }
        }
      }
    };

    if (ntiles > 0) {
      if constexpr (QBITS == 2) {
        auto load_reg_q2 = [&](int t, uint2& gq, uint2& uq, uint4 vx[NX]) {
          const int t_off = t * 32 + (c4w << 3);
          if (wgr < inter) {
            gq = *reinterpret_cast<const uint2*>(g_exp + static_cast<size_t>(wgr) * gate_rb + t_off);
            uq = *reinterpret_cast<const uint2*>(u_exp + static_cast<size_t>(wgr) * up_rb   + t_off);
          } else {
            gq = make_uint2(0u, 0u); uq = make_uint2(0u, 0u);
          }
          const int ku4 = t << 2;
          #pragma unroll
          for (int i = 0; i < NX; ++i) {
            const int idx = tid + i * 256;
            if (idx < BM * K_U4) {
              const int r = idx >> 2, c4 = idx & 3;
              vx[i] = (r < rem) ? X4[static_cast<size_t>(s_tm[r]) * k_u4_x + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
            }
          }
        };
        auto store_lds_q2 = [&](uint2 gq, uint2 uq, const uint4 vx[NX]) {
          uint4 a = rdna35_unpack_q2h_32(gq.x, gq.y);
          uint4 b = rdna35_unpack_q2h_32(uq.x, uq.y);
          if (wr & 4) {
            uint32_t t0=a.x, t1=a.y; a.x=a.z; a.y=a.w; a.z=t0; a.w=t1;
            t0=b.x; t1=b.y; b.x=b.z; b.y=b.w; b.z=t0; b.w=t1;
          }
          *reinterpret_cast<uint4*>(&smem.mma.sWg[wr][colw]) = a;
          *reinterpret_cast<uint4*>(&smem.mma.sWu[wr][colw]) = b;
          #pragma unroll
          for (int i = 0; i < NX; ++i) {
            const int idx = tid + i * 256;
            if (idx < BM * K_U4) {
              const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
              uint4 x = vx[i];
              if (r & 4) { const uint32_t t0 = x.x, t1 = x.y; x.x = x.z; x.y = x.w; x.z = t0; x.w = t1; }
              *reinterpret_cast<uint4*>(&smem.mma.sX[r][col]) = x;
            }
          }
        };
        uint2 gq, uq; uint4 vx[NX];
        load_reg_q2(0, gq, uq, vx);
        store_lds_q2(gq, uq, vx);
        __syncthreads();
        #pragma unroll 1
        for (int t = 0; t < ntiles; ++t) {
          if (t + 1 < ntiles) load_reg_q2(t + 1, gq, uq, vx);
          run_wmma_step();
          if (t + 1 < ntiles) { __syncthreads(); store_lds_q2(gq, uq, vx); __syncthreads(); }
        }
        __syncthreads();
      } else if constexpr (QBITS == 3) {
        auto load_reg_q3 = [&](int t, uint2& glo, uint32_t& gs, uint2& ulo, uint32_t& us, uint4 vx[NX]) {
          const int t_off = t * 48;
          if (wgr < inter) {
            const uint8_t* gp = g_exp + static_cast<size_t>(wgr) * gate_rb + t_off;
            const uint8_t* up = u_exp + static_cast<size_t>(wgr) * up_rb   + t_off;
            glo = *reinterpret_cast<const uint2*>(gp + (c4w << 3));
            gs  = *reinterpret_cast<const uint32_t*>(gp + 32 + (c4w << 2));
            ulo = *reinterpret_cast<const uint2*>(up + (c4w << 3));
            us  = *reinterpret_cast<const uint32_t*>(up + 32 + (c4w << 2));
          } else {
            glo = make_uint2(0u, 0u); gs = 0u; ulo = make_uint2(0u, 0u); us = 0u;
          }
          const int ku4 = t << 2;
          #pragma unroll
          for (int i = 0; i < NX; ++i) {
            const int idx = tid + i * 256;
            if (idx < BM * K_U4) {
              const int r = idx >> 2, c4 = idx & 3;
              vx[i] = (r < rem) ? X4[static_cast<size_t>(s_tm[r]) * k_u4_x + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
            }
          }
        };
        auto store_lds_q3 = [&](uint2 glo, uint32_t gs, uint2 ulo, uint32_t us, const uint4 vx[NX]) {
          uint4 a = rdna35_unpack_q3h_32(glo.x, glo.y, gs);
          uint4 b = rdna35_unpack_q3h_32(ulo.x, ulo.y, us);
          if (wr & 4) {
            uint32_t t0=a.x, t1=a.y; a.x=a.z; a.y=a.w; a.z=t0; a.w=t1;
            t0=b.x; t1=b.y; b.x=b.z; b.y=b.w; b.z=t0; b.w=t1;
          }
          *reinterpret_cast<uint4*>(&smem.mma.sWg[wr][colw]) = a;
          *reinterpret_cast<uint4*>(&smem.mma.sWu[wr][colw]) = b;
          #pragma unroll
          for (int i = 0; i < NX; ++i) {
            const int idx = tid + i * 256;
            if (idx < BM * K_U4) {
              const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
              uint4 x = vx[i];
              if (r & 4) { const uint32_t t0 = x.x, t1 = x.y; x.x = x.z; x.y = x.w; x.z = t0; x.w = t1; }
              *reinterpret_cast<uint4*>(&smem.mma.sX[r][col]) = x;
            }
          }
        };
        uint2 glo, ulo; uint32_t gs, us; uint4 vx[NX];
        load_reg_q3(0, glo, gs, ulo, us, vx);
        store_lds_q3(glo, gs, ulo, us, vx);
        __syncthreads();
        #pragma unroll 1
        for (int t = 0; t < ntiles; ++t) {
          if (t + 1 < ntiles) load_reg_q3(t + 1, glo, gs, ulo, us, vx);
          run_wmma_step();
          if (t + 1 < ntiles) { __syncthreads(); store_lds_q3(glo, gs, ulo, us, vx); __syncthreads(); }
        }
        __syncthreads();
      } else {
        auto load_reg_i4 = [&](int t, uint4& vg, uint4& vu, uint4 vx[NX]) {
          const int ku4 = t << 2;
          if (wgr < inter) {
            vg = *reinterpret_cast<const uint4*>(g_exp + static_cast<size_t>(wgr) * gate_rb + ((ku4 + c4w) << 4));
            vu = *reinterpret_cast<const uint4*>(u_exp + static_cast<size_t>(wgr) * up_rb   + ((ku4 + c4w) << 4));
          } else {
            vg = make_uint4(0u, 0u, 0u, 0u); vu = make_uint4(0u, 0u, 0u, 0u);
          }
          #pragma unroll
          for (int i = 0; i < NX; ++i) {
            const int idx = tid + i * 256;
            if (idx < BM * K_U4) {
              const int r = idx >> 2, c4 = idx & 3;
              vx[i] = (r < rem) ? X4[static_cast<size_t>(s_tm[r]) * k_u4_x + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
            }
          }
        };
        auto store_lds_i4 = [&](uint4 a, uint4 b, const uint4 vx[NX]) {
          if (wr & 4) {
            uint32_t t0=a.x, t1=a.y; a.x=a.z; a.y=a.w; a.z=t0; a.w=t1;
            t0=b.x; t1=b.y; b.x=b.z; b.y=b.w; b.z=t0; b.w=t1;
          }
          *reinterpret_cast<uint4*>(&smem.mma.sWg[wr][colw]) = a;
          *reinterpret_cast<uint4*>(&smem.mma.sWu[wr][colw]) = b;
          #pragma unroll
          for (int i = 0; i < NX; ++i) {
            const int idx = tid + i * 256;
            if (idx < BM * K_U4) {
              const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
              uint4 x = vx[i];
              if (r & 4) { const uint32_t t0 = x.x, t1 = x.y; x.x = x.z; x.y = x.w; x.z = t0; x.w = t1; }
              *reinterpret_cast<uint4*>(&smem.mma.sX[r][col]) = x;
            }
          }
        };
        uint4 vg, vu, vx[NX];
        load_reg_i4(0, vg, vu, vx);
        store_lds_i4(vg, vu, vx);
        __syncthreads();
        #pragma unroll 1
        for (int t = 0; t < ntiles; ++t) {
          if (t + 1 < ntiles) load_reg_i4(t + 1, vg, vu, vx);
          run_wmma_step();
          if (t + 1 < ntiles) { __syncthreads(); store_lds_i4(vg, vu, vx); __syncthreads(); }
        }
        __syncthreads();
      }
    }

    const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
    if (tid < BN) {
      const int gr = r0 + tid;
      smem.epi.sSwg[tid] = (gr < inter) ? static_cast<float>(reinterpret_cast<const _Float16*>(g_exp + static_cast<size_t>(gr) * gate_rb + sc_off)[0]) : 0.0f;
      smem.epi.sSwu[tid] = (gr < inter) ? static_cast<float>(reinterpret_cast<const _Float16*>(u_exp + static_cast<size_t>(gr) * up_rb   + sc_off)[0]) : 0.0f;
    }
    __syncthreads();

    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
      if (mi * 32 >= rem) break;
      if (mi > 0) __syncthreads();
      const int t_loc = (mi * 2 + wm) * 16 + rl;
      const bool t_ok = (t_loc < rem);
      const float sx = t_ok ? sSx[t_loc] : 0.0f;
      float gv[8], uv[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = wn * 16 + j * 2 + par;
        gv[j] = t_ok ? (static_cast<float>(ig[mi][j]) * (sx * smem.epi.sSwg[col])) : 0.0f;
        uv[j] = t_ok ? (static_cast<float>(iu[mi][j]) * (sx * smem.epi.sSwu[col])) : 0.0f;
      }
      if constexpr (RM <= 3) {
        eval4_silu_flat_l1_nofb(is_neutr, &gv[0], silu_r, tbl, &ex, &tl);
        eval4_silu_flat_l1_nofb(is_neutr, &gv[4], silu_r, tbl, &ex, &tl);
      } else {
        eval8_silu_flat_l1_nofb(is_neutr, gv, silu_r, tbl, &ex, &tl);
      }
      if constexpr (ACT_I8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = wn * 16 + j * 2 + par;
          smem.epi.o.sOutF[wm * 16 + rl][col] = t_ok ? (gv[j] * uv[j]) : 0.0f;
        }
      } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = wn * 16 + j * 2 + par;
          const float val = t_ok ? (gv[j] * uv[j]) : 0.0f;
          smem.epi.o.sOutH[wm * 16 + rl][col] = static_cast<_Float16>(fminf(fmaxf(val, -65000.0f), 65000.0f));
        }
      }
      __syncthreads();
      // 32 rows x 64 cols -> 1 thread = 8 elems, 8 threads cover 1 full 64-col block!
      const int r_loc = tid >> 3;
      const int c8    = (tid & 7) << 3;
      const int tl_row = mi * 32 + r_loc;
      const int gr = r0 + c8;
      if constexpr (ACT_I8) {
        const float4 v0 = *reinterpret_cast<const float4*>(&smem.epi.o.sOutF[r_loc][c8]);
        const float4 v1 = *reinterpret_cast<const float4*>(&smem.epi.o.sOutF[r_loc][c8 + 4]);
        float am = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                         fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        am = fmaxf(am, __shfl_xor(am, 4, 8));
        am = fmaxf(am, __shfl_xor(am, 2, 8));
        am = fmaxf(am, __shfl_xor(am, 1, 8));
        if (tl_row < rem) {
          const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
          const float isc = 1.0f / sc;
          const uint32_t q0 = (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v0.x * isc)))) & 0xFFu) |
                              ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v0.y * isc)))) & 0xFFu) << 8) |
                              ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v0.z * isc)))) & 0xFFu) << 16) |
                              ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v0.w * isc)))) & 0xFFu) << 24);
          const uint32_t q1 = (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v1.x * isc)))) & 0xFFu) |
                              ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v1.y * isc)))) & 0xFFu) << 8) |
                              ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v1.z * isc)))) & 0xFFu) << 16) |
                              ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v1.w * isc)))) & 0xFFu) << 24);
          int8_t* dst_i8 = reinterpret_cast<int8_t*>(act_h);
          *reinterpret_cast<uint2*>(dst_i8 + static_cast<size_t>(off + base + tl_row) * inter + gr) = make_uint2(q0, q1);
          if ((tid & 7) == 0) {
            act_i8_s[static_cast<size_t>(off + base + tl_row) * (inter >> 6) + (r0 >> 6)] = static_cast<_Float16>(sc);
          }
        }
      } else {
        if (tl_row < rem && gr + 7 < inter) {
          *reinterpret_cast<uint4*>(act_h + static_cast<size_t>(off + base + tl_row) * inter + gr) =
              *reinterpret_cast<const uint4*>(&smem.epi.o.sOutH[r_loc][c8]);
        } else if (tl_row < rem) {
          for (int tt = 0; tt < 8; ++tt) {
            if (gr + tt < inter) act_h[static_cast<size_t>(off + base + tl_row) * inter + gr + tt] = smem.epi.o.sOutH[r_loc][c8 + tt];
          }
        }
      }
    }
    if (base + stride_base < cnt) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// -----------------------------------------------------------------------------
// Stage 6 Wave 6 Dedicated 3-WG/CU Co-Scheduled MoE Down 1-Scale Turbo (BN=128, RM=3, K_TILE=128 ZBC!)
// Supports zero-extra-sync per-32-col INT8 scatter (OUT_I8=true -> halves 839 MB -> 445 MB/4L, OCC=16, 3.63 ms/L!)
// -----------------------------------------------------------------------------
template <bool OUT_F16 = true, bool OUT_I8 = false, bool OUT_I4 = false, int QBITS = 4, int RM = 3>
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(RM >= 5 ? 8 : 12, RM >= 5 ? 8 : 12)))
#else
__global__ __launch_bounds__(256, RM >= 5 ? 2 : 3)
#endif
void k_rdna35_moe_dn_i4h_1sc_turbo(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ grp_down_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const uint32_t* __restrict__ act_q, const _Float16* __restrict__ act_s,
    float* __restrict__ moe_down_tmp,
    int32_t z_splits = 1,
    _Float16* __restrict__ moe_down_i8_s = nullptr,
    int32_t g_base = 0, bool local_eid = false) {
  const int g_loc = static_cast<int>(blockIdx.y) / z_splits;
  const int g = g_base + g_loc;
  const int z = static_cast<int>(blockIdx.y) - g_loc * z_splits;
  if (g >= *d_n_unique) return;
  const int r0 = blockIdx.x * 128;
  if (r0 >= hidden) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0) return;

  constexpr int BN = 128, BM = RM * 32;
  constexpr int K_TILE = 128, K_U4 = 4, K_STR = 16, NW = 8;
  constexpr int NX = (BM * K_U4 + 255) >> 8;  // 2 (RM<=4), 3 (RM=5..6)
  const int base0 = z * BM;
  if (base0 >= cnt) return;
  const int stride_base = z_splits * BM;

  __shared__ __align__(16) union {
    struct {
      uint32_t sW[BN][K_STR];   // 8,192 B
      uint32_t sA[BM][K_STR];   // 6,144 B (RM=3), 10,240 B (RM=5), 12,288 B (RM=6)
    } mma;
    struct {
      float sSw[BN];            //   512 B (aliased in epi -> kills LLVM LICM -> low VGPRs!)
      union {
        _Float16 sOutH[32][136]; // 8,704 B
        int8_t   sOutI8[32][136];// 4,352 B
        struct {
          uint8_t  sOutI4[BM][64]; // 12,288 B (RM=6) / 6,144 B (RM=3) -> ALL BM rows in 1 barrier!
          _Float16 sSc4[BM][4];    //  1,536 B (RM=6) /   768 B (RM=3) -> fits inside smem.mma!
        } i4;
        float    sOutF[16][132]; // 8,448 B -> 9,216 B < 14,336 B ALWAYS!
      } o;
    } epi;
  } smem;
  __shared__ int32_t s_em[BM];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  const int off = grp_off[g], eid = local_eid ? g_loc : grp_eid[g];
  const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);
  const int sc_off = (QBITS == 2) ? q2h_scale_off(inter) : ((QBITS == 3) ? q3h_scale_off(inter) : i4h_scale_off(inter));
  const int k_u4_a = inter >> 5;
  const int n_blks = ((inter & 255) == 0) ? (inter >> 8) : (inter >> 7);
  const uint4* A4 = reinterpret_cast<const uint4*>(act_q);
  const int sw_mask = ((rl & 3) << 2) ^ ((rl & 4) >> 1);
  const int ntiles = inter >> 7;

  #pragma unroll 1
  for (int base = base0; base < cnt; base += stride_base) {
    const int rem = min(BM, cnt - base);
    if (tid < rem) s_em[tid] = sorted_entry[off + base + tid];
    __syncthreads();

    rdna35_i32x8 ic0[RM], ic1[RM];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) { ic0[mi] = {}; ic1[mi] = {}; }
    auto run_dn_wmma = [&]() {
      #pragma unroll 1
      for (int kw = 0; kw < NW; ++kw) {
        const int kc = (kw << 1) ^ sw_mask;
        const rdna35_i32x2 va0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 2 + 0) * 16 + rl][kc]);
        const rdna35_i32x2 va1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 2 + 1) * 16 + rl][kc]);
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          if (mi == 0 || rem > mi * 32) {
            const rdna35_i32x2 vb = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sA[(mi * 2 + wm) * 16 + rl][kc]);
            ic0[mi] = rdna35_wmma_iu4(va0, vb, ic0[mi]);
            ic1[mi] = rdna35_wmma_iu4(va1, vb, ic1[mi]);
          }
        }
      }
    };
    if (ntiles > 0) {
      if constexpr (QBITS == 2) {
        const int wr = tid >> 1, wh = tid & 1, wgr = r0 + wr;
        auto load_reg_q2 = [&](int t, uint4& dq, uint4 va[NX]) {
          if (wgr < hidden) {
            dq = *reinterpret_cast<const uint4*>(d_exp + static_cast<size_t>(wgr) * down_rb + t * 32 + (wh << 4));
          } else {
            dq = make_uint4(0u, 0u, 0u, 0u);
          }
          const int ku4 = t << 2;
          #pragma unroll
          for (int i = 0; i < NX; ++i) {
            const int idx = tid + i * 256;
            if (idx < BM * K_U4) {
              const int r = idx >> 2, c4 = idx & 3;
              va[i] = (r < rem) ? A4[static_cast<size_t>(off + base + r) * k_u4_a + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
            }
          }
        };
        auto store_lds_q2 = [&](uint4 dq, const uint4 va[NX]) {
          uint4 v0 = rdna35_unpack_q2h_32(dq.x, dq.y);
          uint4 v1 = rdna35_unpack_q2h_32(dq.z, dq.w);
          if (wr & 4) {
            uint32_t a = v0.x, b = v0.y; v0.x = v0.z; v0.y = v0.w; v0.z = a; v0.w = b;
            a = v1.x; b = v1.y; v1.x = v1.z; v1.y = v1.w; v1.z = a; v1.w = b;
          }
          *reinterpret_cast<uint4*>(&smem.mma.sW[wr][((wh * 2 + 0) ^ (wr & 3)) << 2]) = v0;
          *reinterpret_cast<uint4*>(&smem.mma.sW[wr][((wh * 2 + 1) ^ (wr & 3)) << 2]) = v1;
          #pragma unroll
          for (int i = 0; i < NX; ++i) {
            const int idx = tid + i * 256;
            if (idx < BM * K_U4) {
              const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
              uint4 x = va[i];
              if (r & 4) { const uint32_t a = x.x, b = x.y; x.x = x.z; x.y = x.w; x.z = a; x.w = b; }
              *reinterpret_cast<uint4*>(&smem.mma.sA[r][col]) = x;
            }
          }
        };
        uint4 dq, va[NX];
        load_reg_q2(0, dq, va);
        store_lds_q2(dq, va);
        __syncthreads();
        #pragma unroll 1
        for (int t = 0; t < ntiles; ++t) {
          if (t + 1 < ntiles) load_reg_q2(t + 1, dq, va);
          run_dn_wmma();
          if (t + 1 < ntiles) { __syncthreads(); store_lds_q2(dq, va); __syncthreads(); }
        }
        __syncthreads();
      } else if constexpr (QBITS == 3) {
        const int wr = tid >> 1, wh = tid & 1, wgr = r0 + wr;
        auto load_reg_q3 = [&](int t, uint4& dlo, uint2& dsgn, uint4 va[NX]) {
          if (wgr < hidden) {
            const uint8_t* dp = d_exp + static_cast<size_t>(wgr) * down_rb + t * 48;
            dlo  = *reinterpret_cast<const uint4*>(dp + (wh << 4));
            dsgn = *reinterpret_cast<const uint2*>(dp + 32 + (wh << 3));
          } else {
            dlo = make_uint4(0u, 0u, 0u, 0u); dsgn = make_uint2(0u, 0u);
          }
          const int ku4 = t << 2;
          #pragma unroll
          for (int i = 0; i < NX; ++i) {
            const int idx = tid + i * 256;
            if (idx < BM * K_U4) {
              const int r = idx >> 2, c4 = idx & 3;
              va[i] = (r < rem) ? A4[static_cast<size_t>(off + base + r) * k_u4_a + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
            }
          }
        };
        auto store_lds_q3 = [&](uint4 dlo, uint2 dsgn, const uint4 va[NX]) {
          uint4 v0 = rdna35_unpack_q3h_32(dlo.x, dlo.y, dsgn.x);
          uint4 v1 = rdna35_unpack_q3h_32(dlo.z, dlo.w, dsgn.y);
          if (wr & 4) {
            uint32_t a = v0.x, b = v0.y; v0.x = v0.z; v0.y = v0.w; v0.z = a; v0.w = b;
            a = v1.x; b = v1.y; v1.x = v1.z; v1.y = v1.w; v1.z = a; v1.w = b;
          }
          *reinterpret_cast<uint4*>(&smem.mma.sW[wr][((wh * 2 + 0) ^ (wr & 3)) << 2]) = v0;
          *reinterpret_cast<uint4*>(&smem.mma.sW[wr][((wh * 2 + 1) ^ (wr & 3)) << 2]) = v1;
          #pragma unroll
          for (int i = 0; i < NX; ++i) {
            const int idx = tid + i * 256;
            if (idx < BM * K_U4) {
              const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
              uint4 x = va[i];
              if (r & 4) { const uint32_t a = x.x, b = x.y; x.x = x.z; x.y = x.w; x.z = a; x.w = b; }
              *reinterpret_cast<uint4*>(&smem.mma.sA[r][col]) = x;
            }
          }
        };
        uint4 dlo, va[NX]; uint2 dsgn;
        load_reg_q3(0, dlo, dsgn, va);
        store_lds_q3(dlo, dsgn, va);
        __syncthreads();
        #pragma unroll 1
        for (int t = 0; t < ntiles; ++t) {
          if (t + 1 < ntiles) load_reg_q3(t + 1, dlo, dsgn, va);
          run_dn_wmma();
          if (t + 1 < ntiles) { __syncthreads(); store_lds_q3(dlo, dsgn, va); __syncthreads(); }
        }
        __syncthreads();
      } else {
        auto load_reg_i4 = [&](int t, uint4 vw[2], uint4 va[NX]) {
          const int ku4 = t << 2;
          #pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256, r = idx >> 2, c4 = idx & 3, gr = r0 + r;
            vw[i] = (gr < hidden) ? *reinterpret_cast<const uint4*>(d_exp + static_cast<size_t>(gr) * down_rb + ((ku4 + c4) << 4))
                                  : make_uint4(0u, 0u, 0u, 0u);
          }
          #pragma unroll
          for (int i = 0; i < NX; ++i) {
            const int idx = tid + i * 256;
            if (idx < BM * K_U4) {
              const int r = idx >> 2, c4 = idx & 3;
              va[i] = (r < rem) ? A4[static_cast<size_t>(off + base + r) * k_u4_a + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
            }
          }
        };
        auto store_lds_i4 = [&](const uint4 vw[2], const uint4 va[NX]) {
          #pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256, r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
            uint4 v = vw[i];
            if (r & 4) { const uint32_t a = v.x, b = v.y; v.x = v.z; v.y = v.w; v.z = a; v.w = b; }
            *reinterpret_cast<uint4*>(&smem.mma.sW[r][col]) = v;
          }
          #pragma unroll
          for (int i = 0; i < NX; ++i) {
            const int idx = tid + i * 256;
            if (idx < BM * K_U4) {
              const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
              uint4 x = va[i];
              if (r & 4) { const uint32_t a = x.x, b = x.y; x.x = x.z; x.y = x.w; x.z = a; x.w = b; }
              *reinterpret_cast<uint4*>(&smem.mma.sA[r][col]) = x;
            }
          }
        };
        uint4 vw[2], va[NX];
        load_reg_i4(0, vw, va);
        store_lds_i4(vw, va);
        __syncthreads();
        #pragma unroll 1
        for (int t = 0; t < ntiles; ++t) {
          if (t + 1 < ntiles) load_reg_i4(t + 1, vw, va);
          run_dn_wmma();
          if (t + 1 < ntiles) { __syncthreads(); store_lds_i4(vw, va); __syncthreads(); }
        }
        __syncthreads();
      }
    }

    if (tid < BN) {
      const int gr = r0 + tid;
      smem.epi.sSw[tid] = (gr < hidden) ? static_cast<float>(reinterpret_cast<const _Float16*>(d_exp + static_cast<size_t>(gr) * down_rb + sc_off)[0]) : 0.0f;
    }
    __syncthreads();

    if constexpr (OUT_I4) {
      #pragma unroll
      for (int mi = 0; mi < RM; ++mi) {
        if (mi * 32 < rem) {
          const int tl_l = (mi * 2 + wm) * 16 + rl;
          const float sa = (tl_l < rem) ? static_cast<float>(act_s[static_cast<size_t>(off + base + tl_l) * n_blks]) : 0.0f;
          float v0[8], v1[8], am = 0.0f;
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int col0 = (wn * 2 + 0) * 16 + j * 2 + par;
            const int col1 = (wn * 2 + 1) * 16 + j * 2 + par;
            v0[j] = static_cast<float>(ic0[mi][j]) * (smem.epi.sSw[col0] * sa);
            v1[j] = static_cast<float>(ic1[mi][j]) * (smem.epi.sSw[col1] * sa);
            am = fmaxf(am, fmaxf(fabsf(v0[j]), fabsf(v1[j])));
          }
          am = fmaxf(am, __shfl_xor(am, 16, 32));
          const float sc4 = fmaxf(am * (1.0f / 7.0f), 1e-8f);
          const float isc4 = 1.0f / sc4;
          uint32_t e0l = 0u, e0h = 0u, e1l = 0u, e1h = 0u;
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            e0l |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v0[j    ] * isc4, -7.0f), 7.0f))) & 0xFu) << (j * 8);
            e0h |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v0[j + 4] * isc4, -7.0f), 7.0f))) & 0xFu) << (j * 8);
            e1l |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v1[j    ] * isc4, -7.0f), 7.0f))) & 0xFu) << (j * 8);
            e1h |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v1[j + 4] * isc4, -7.0f), 7.0f))) & 0xFu) << (j * 8);
          }
          const uint32_t w0 = e0l | (__shfl_xor(e0l, 16, 32) << 4);
          const uint32_t w1 = e0h | (__shfl_xor(e0h, 16, 32) << 4);
          const uint32_t w2 = e1l | (__shfl_xor(e1l, 16, 32) << 4);
          const uint32_t w3 = e1h | (__shfl_xor(e1h, 16, 32) << 4);
          if (par == 0 && tl_l < rem) {
            *reinterpret_cast<uint4*>(&smem.epi.o.i4.sOutI4[tl_l][wn * 16]) = make_uint4(w0, w1, w2, w3);
            smem.epi.o.i4.sSc4[tl_l][wn] = static_cast<_Float16>(sc4);
          }
        }
      }
      __syncthreads();
      #pragma unroll 1
      for (int idx = tid; idx < rem * 4; idx += 256) {
        const int r_loc = idx >> 2, c16 = (idx & 3) << 4;
        const int gr2 = (r0 >> 1) + c16;
        if (gr2 + 15 < (hidden >> 1)) {
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(moe_down_tmp) + static_cast<size_t>(s_em[r_loc]) * (hidden >> 1) + gr2) =
              *reinterpret_cast<const uint4*>(&smem.epi.o.i4.sOutI4[r_loc][c16]);
        } else {
          for (int tt = 0; tt < 16; ++tt) {
            if (gr2 + tt < (hidden >> 1)) reinterpret_cast<uint8_t*>(moe_down_tmp)[static_cast<size_t>(s_em[r_loc]) * (hidden >> 1) + gr2 + tt] = smem.epi.o.i4.sOutI4[r_loc][c16 + tt];
          }
        }
      }
      if (tid < rem) {
        const size_t sc_idx = static_cast<size_t>(s_em[tid]) * (hidden >> 5) + (r0 >> 5);
        if ((hidden & 127) == 0 && r0 + 127 < hidden) {
          *reinterpret_cast<uint2*>(moe_down_i8_s + sc_idx) = *reinterpret_cast<const uint2*>(&smem.epi.o.i4.sSc4[tid][0]);
        } else {
          for (int w = 0; w < 4; ++w) {
            if (r0 + (w << 5) < hidden) moe_down_i8_s[sc_idx + w] = smem.epi.o.i4.sSc4[tid][w];
          }
        }
      }
    } else {
    auto emit_mi = [&](int mi, rdna35_i32x8 c0, rdna35_i32x8 c1) {
      if (mi * 32 >= rem) return;
      const int tl_l = (mi * 2 + wm) * 16 + rl;
      const float sa = (tl_l < rem) ? static_cast<float>(act_s[static_cast<size_t>(off + base + tl_l) * n_blks]) : 0.0f;
      if constexpr (OUT_I8) {
        if (mi > 0) __syncthreads();
        float v0[8], v1[8], am = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col0 = (wn * 2 + 0) * 16 + j * 2 + par;
          const int col1 = (wn * 2 + 1) * 16 + j * 2 + par;
          v0[j] = static_cast<float>(c0[j]) * (smem.epi.sSw[col0] * sa);
          v1[j] = static_cast<float>(c1[j]) * (smem.epi.sSw[col1] * sa);
          am = fmaxf(am, fmaxf(fabsf(v0[j]), fabsf(v1[j])));
        }
        am = fmaxf(am, __shfl_xor(am, 16, 32)); // exact row-max over 32 consecutive cols [r0 + wn*32 .. +31]!
        const float sc8 = fmaxf(am * (1.0f / 127.0f), 1e-8f);
        const float isc8 = 1.0f / sc8;
        if (par == 0 && tl_l < rem && (r0 + (wn << 5)) < hidden) {
          moe_down_i8_s[static_cast<size_t>(s_em[tl_l]) * (hidden >> 5) + (r0 >> 5) + wn] = static_cast<_Float16>(sc8);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col0 = (wn * 2 + 0) * 16 + j * 2 + par;
          const int col1 = (wn * 2 + 1) * 16 + j * 2 + par;
          smem.epi.o.sOutI8[wm * 16 + rl][col0] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v0[j] * isc8, -127.0f), 127.0f)));
          smem.epi.o.sOutI8[wm * 16 + rl][col1] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v1[j] * isc8, -127.0f), 127.0f)));
        }
        __syncthreads();
        // 32 rows x 8 uint4 (128 bytes) = 256 uint4 -> 1 coalesced 16B store per thread!
        const int r_loc = tid >> 3, c16 = (tid & 7) << 4;
        const int tl_row = mi * 32 + r_loc;
        const int gr = r0 + c16;
        if (tl_row < rem && gr + 15 < hidden) {
          *reinterpret_cast<uint4*>(reinterpret_cast<int8_t*>(moe_down_tmp) + static_cast<size_t>(s_em[tl_row]) * hidden + gr) =
              *reinterpret_cast<const uint4*>(&smem.epi.o.sOutI8[r_loc][c16]);
        } else if (tl_row < rem) {
          for (int tt = 0; tt < 16; ++tt) {
            if (gr + tt < hidden) reinterpret_cast<int8_t*>(moe_down_tmp)[static_cast<size_t>(s_em[tl_row]) * hidden + gr + tt] = smem.epi.o.sOutI8[r_loc][c16 + tt];
          }
        }
      } else if constexpr (OUT_F16) {
        if (mi > 0) __syncthreads();
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col0 = (wn * 2 + 0) * 16 + j * 2 + par;
          const int col1 = (wn * 2 + 1) * 16 + j * 2 + par;
          const float v0 = static_cast<float>(c0[j]) * (smem.epi.sSw[col0] * sa);
          const float v1 = static_cast<float>(c1[j]) * (smem.epi.sSw[col1] * sa);
          smem.epi.o.sOutH[wm * 16 + rl][col0] = static_cast<_Float16>(fminf(fmaxf(v0, -65000.0f), 65000.0f));
          smem.epi.o.sOutH[wm * 16 + rl][col1] = static_cast<_Float16>(fminf(fmaxf(v1, -65000.0f), 65000.0f));
        }
        __syncthreads();
        #pragma unroll 1
        for (int idx = tid; idx < 32 * 16; idx += 256) {
          const int r_loc = idx >> 4, c8 = (idx & 15) << 3;
          const int tl_row = mi * 32 + r_loc;
          const int gr = r0 + c8;
          if (tl_row < rem && gr + 7 < hidden) {
            *reinterpret_cast<uint4*>(reinterpret_cast<_Float16*>(moe_down_tmp) + static_cast<size_t>(s_em[tl_row]) * hidden + gr) =
                *reinterpret_cast<const uint4*>(&smem.epi.o.sOutH[r_loc][c8]);
          } else if (tl_row < rem) {
            for (int tt = 0; tt < 8; ++tt) {
              if (gr + tt < hidden) reinterpret_cast<_Float16*>(moe_down_tmp)[static_cast<size_t>(s_em[tl_row]) * hidden + gr + tt] = smem.epi.o.sOutH[r_loc][c8 + tt];
            }
          }
        }
      } else {
        #pragma unroll
        for (int wh = 0; wh < 2; ++wh) {
          if (mi > 0 || wh > 0) __syncthreads();
          if (wm == wh) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int col0 = (wn * 2 + 0) * 16 + j * 2 + par;
              const int col1 = (wn * 2 + 1) * 16 + j * 2 + par;
              smem.epi.o.sOutF[rl][col0] = static_cast<float>(c0[j]) * (smem.epi.sSw[col0] * sa);
              smem.epi.o.sOutF[rl][col1] = static_cast<float>(c1[j]) * (smem.epi.sSw[col1] * sa);
            }
          }
          __syncthreads();
          #pragma unroll 1
          for (int idx = tid; idx < 16 * 32; idx += 256) {
            const int r_loc = idx >> 5, c4 = (idx & 31) << 2;
            const int tl_row = (mi * 2 + wh) * 16 + r_loc;
            const int gr = r0 + c4;
            if (tl_row < rem && gr + 3 < hidden) {
              *reinterpret_cast<float4*>(moe_down_tmp + static_cast<size_t>(s_em[tl_row]) * hidden + gr) =
                  *reinterpret_cast<const float4*>(&smem.epi.o.sOutF[r_loc][c4]);
            } else if (tl_row < rem) {
              for (int tt = 0; tt < 4; ++tt) {
                if (gr + tt < hidden) moe_down_tmp[static_cast<size_t>(s_em[tl_row]) * hidden + gr + tt] = smem.epi.o.sOutF[r_loc][c4 + tt];
              }
            }
          }
        }
      }
    };
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) emit_mi(mi, ic0[mi], ic1[mi]);
    }
    if (base + stride_base < cnt) __syncthreads();
  }
}

// -----------------------------------------------------------------------------
// Wave 9 Prefill Rocket: 3-WG/CU BN=64 RM=3 BM=96 2-Stage Prefetch Shared-Expert Gate+Up+SwiGLU (14.3 KiB LDS, ~88 TOPS!)
// Reads x_q ONCE, uses O(1) eval8_silu_flat_l1_nofb (0 B s_silu LDS), emits FP16 act_h [M, inter]!
// Grid: dim3((inter + 63) >> 6, (M + 95) / 96), Block: 256 (4 N-warps x 2 M-warps)
// -----------------------------------------------------------------------------
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(12, 12)))
#else
__global__ __launch_bounds__(256, 3)
#endif
void k_rdna35_shexp_gu_swiglu_i4h_1sc(
    const uint8_t* __restrict__ w_gate, int32_t gate_rb,
    const uint8_t* __restrict__ w_up,   int32_t up_rb,
    int32_t inter, int32_t hidden,
    const uint32_t* __restrict__ x_q, const _Float16* __restrict__ x_s,
    int32_t M, _Float16* __restrict__ act_h,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int BN = 64, RM = 3, BM = 96;
  constexpr int K_U4 = 4, K_STR = 16, NW = 8;

  __shared__ __align__(16) union {
    struct {
      uint32_t sWg[BN][K_STR];   // 4,096 B
      uint32_t sWu[BN][K_STR];   // 4,096 B
      uint32_t sX[BM][K_STR];    // 6,144 B -> 14,336 B <= 21.3 KiB (3 WGs/CU!)
    } mma;
    struct {
      _Float16 sOutH[32][72];    // 4,608 B
      float    sSwg[BN];         //   256 B
      float    sSwu[BN];         //   256 B -> 5,120 B < 14,336 B!
    } epi;
  } smem;

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  const int r0 = static_cast<int>(blockIdx.x) * BN;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int sc_off = i4h_scale_off(hidden);
  const int k_u4_x = hidden >> 5;
  const int n_blks = ((hidden & 255) == 0) ? (hidden >> 8) : (hidden >> 7);
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const int sw_mask = ((rl & 3) << 2) ^ ((rl & 4) >> 1);
  const int ntiles = hidden >> 7;
  const int wr = tid >> 2, c4w = tid & 3, wgr = r0 + wr;
  const int colw = (c4w ^ (wr & 3)) << 2;

  rdna35_i32x8 ig[RM], iu[RM];
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) { ig[mi] = {}; iu[mi] = {}; }

  auto load_reg = [&](int t, uint4& vg, uint4& vu, uint4 vx[2]) {
    const int ku4 = t << 2;
    if (wgr < inter) {
      vg = *reinterpret_cast<const uint4*>(w_gate + static_cast<size_t>(wgr) * gate_rb + ((ku4 + c4w) << 4));
      vu = *reinterpret_cast<const uint4*>(w_up   + static_cast<size_t>(wgr) * up_rb   + ((ku4 + c4w) << 4));
    } else {
      vg = make_uint4(0u, 0u, 0u, 0u);
      vu = make_uint4(0u, 0u, 0u, 0u);
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 256;
      if (idx < BM * K_U4) {
        const int r = idx >> 2, c4 = idx & 3, gm = m0 + r;
        vx[i] = (gm < M) ? X4[static_cast<size_t>(gm) * k_u4_x + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };
  auto store_lds = [&](uint4 vg, uint4 vu, const uint4 vx[2]) {
    if (wr & 4) {
      uint32_t a = vg.x, b = vg.y; vg.x = vg.z; vg.y = vg.w; vg.z = a; vg.w = b;
      a = vu.x; b = vu.y; vu.x = vu.z; vu.y = vu.w; vu.z = a; vu.w = b;
    }
    *reinterpret_cast<uint4*>(&smem.mma.sWg[wr][colw]) = vg;
    *reinterpret_cast<uint4*>(&smem.mma.sWu[wr][colw]) = vu;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 256;
      if (idx < BM * K_U4) {
        const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
        uint4 x = vx[i];
        if (r & 4) { const uint32_t a = x.x, b = x.y; x.x = x.z; x.y = x.w; x.z = a; x.w = b; }
        *reinterpret_cast<uint4*>(&smem.mma.sX[r][col]) = x;
      }
    }
  };

  if (ntiles > 0) {
    uint4 vg, vu, vx[2];
    load_reg(0, vg, vu, vx);
    store_lds(vg, vu, vx);
    __syncthreads();
    #pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      if (t + 1 < ntiles) load_reg(t + 1, vg, vu, vx);
      #pragma unroll 1
      for (int kw = 0; kw < NW; ++kw) {
        const int kc = (kw << 1) ^ sw_mask;
        const rdna35_i32x2 ag = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sWg[wn * 16 + rl][kc]);
        const rdna35_i32x2 au = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sWu[wn * 16 + rl][kc]);
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          const rdna35_i32x2 vb = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(mi * 2 + wm) * 16 + rl][kc]);
          ig[mi] = rdna35_wmma_iu4(ag, vb, ig[mi]);
          iu[mi] = rdna35_wmma_iu4(au, vb, iu[mi]);
        }
      }
      if (t + 1 < ntiles) { __syncthreads(); store_lds(vg, vu, vx); __syncthreads(); }
    }
    __syncthreads();
  }

  if (tid < BN) {
    const int gr = r0 + tid;
    smem.epi.sSwg[tid] = (gr < inter) ? static_cast<float>(reinterpret_cast<const _Float16*>(w_gate + static_cast<size_t>(gr) * gate_rb + sc_off)[0]) : 0.0f;
    smem.epi.sSwu[tid] = (gr < inter) ? static_cast<float>(reinterpret_cast<const _Float16*>(w_up   + static_cast<size_t>(gr) * up_rb   + sc_off)[0]) : 0.0f;
  }
  __syncthreads();
  const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
  float ex = 0.0f, tl = 0.0f;
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    if (mi > 0) __syncthreads();
    const int gm_l = m0 + (mi * 2 + wm) * 16 + rl;
    const bool m_ok = (gm_l < M);
    const float sx = m_ok ? static_cast<float>(x_s[static_cast<size_t>(gm_l) * n_blks]) : 0.0f;
    float gv[8], uv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = wn * 16 + j * 2 + par;
      gv[j] = static_cast<float>(ig[mi][j]) * (sx * smem.epi.sSwg[col]);
      uv[j] = static_cast<float>(iu[mi][j]) * (sx * smem.epi.sSwu[col]);
    }
    if (m_ok) {
      if constexpr (RM <= 3) {
        eval4_silu_flat_l1_nofb(is_neutr, &gv[0], silu_r, tbl, &ex, &tl);
        eval4_silu_flat_l1_nofb(is_neutr, &gv[4], silu_r, tbl, &ex, &tl);
      } else {
        eval8_silu_flat_l1_nofb(is_neutr, gv, silu_r, tbl, &ex, &tl);
      }
    } else {
      #pragma unroll
      for (int j = 0; j < 8; ++j) gv[j] = 0.0f;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float val = gv[j] * uv[j];
      smem.epi.sOutH[wm * 16 + rl][wn * 16 + j * 2 + par] =
          static_cast<_Float16>(fminf(fmaxf(val, -65000.0f), 65000.0f));
    }
    __syncthreads();
    const int r_loc = tid >> 3, c8 = (tid & 7) << 3;
    const int gm = m0 + mi * 32 + r_loc;
    const int gr = r0 + c8;
    if (gm < M && gr + 7 < inter) {
      *reinterpret_cast<uint4*>(act_h + static_cast<size_t>(gm) * inter + gr) =
          *reinterpret_cast<const uint4*>(&smem.epi.sOutH[r_loc][c8]);
    } else if (gm < M) {
      for (int tt = 0; tt < 8; ++tt) {
        if (gr + tt < inter) act_h[static_cast<size_t>(gm) * inter + gr + tt] = smem.epi.sOutH[r_loc][c8 + tt];
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// Fast 8-token/CTA LDS-cached Shared-Expert Gate Scalar (supports BF16 or FP32 x, branchless LDS NeuTR sigmoid!)
// 10 KiB s_w + 13.8 KiB s_sig = 23.8 KiB <= 32 KiB (2 WGs/CU, ~0.08 ms/L vs 0.35 ms/L!)
template <bool X_BF16 = true>
__global__ __launch_bounds__(256, 2)
void k_rdna35_shexp_gate_scalar(
    const float* __restrict__ shexp_gate_w,
    const void* __restrict__ x_in,
    int32_t hidden, int32_t M,
    float* __restrict__ shexp_gate_s,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  __shared__ __align__(16) FastOrBlSmemSplineBuf s_sig;  // 13,824 B
  __shared__ __align__(16) float s_w[2560];              // 10,240 B -> 24,064 B <= 32 KiB!
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
  if (is_neutr) load_fast_or_bl_smem_spline(sig_r, &s_sig, tbl, tid, 256);
  const int h4 = hidden >> 2;
  #pragma unroll 1
  for (int i = tid; i < h4; i += 256) {
    *reinterpret_cast<float4*>(s_w + (i << 2)) = __ldg(reinterpret_cast<const float4*>(shexp_gate_w) + i);
  }
  __syncthreads();

  const int m = static_cast<int>(blockIdx.x) * 8 + wid;
  float ex = 0.0f, tl = 0.0f;
  if (m < M) {
    float dot = 0.0f;
    if constexpr (X_BF16) {
      const uint4* xb = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(x_in) + static_cast<size_t>(m) * hidden);
      const float4* wf = reinterpret_cast<const float4*>(s_w);
      const int h8 = hidden >> 3;
      #pragma unroll 1
      for (int i = lane; i < h8; i += 32) {
        const uint4 xu = xb[i];
        const float4 w0 = wf[i * 2 + 0], w1 = wf[i * 2 + 1];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.w));
        dot = fmaf(w0.x, f0.x, fmaf(w0.y, f0.y, fmaf(w0.z, f1.x, fmaf(w0.w, f1.y,
              fmaf(w1.x, f2.x, fmaf(w1.y, f2.y, fmaf(w1.z, f3.x, fmaf(w1.w, f3.y, dot))))))));
      }
    } else {
      const float4* xf = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x_in) + static_cast<size_t>(m) * hidden);
      const float4* wf = reinterpret_cast<const float4*>(s_w);
      #pragma unroll 1
      for (int i = lane; i < h4; i += 32) {
        const float4 xv = xf[i], wv = wf[i];
        dot = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, dot))));
      }
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) {
      shexp_gate_s[m] = eval1_sigmoid_bl_smem_nofb(is_neutr, dot, sig_r, &s_sig, &ex, &tl);
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// -----------------------------------------------------------------------------
// Dense W4A4 QuaRot GGML_I4_H GEMM (61+ TOPS on gfx1151 = 1.72x+ over hipBLASLt!)
// Grid: dim3((N+127)/128, (M+BM-1)/BM), 256 threads (4x2 warps, RN=2, RM=2 or 4)
// Coalesced float4/uint4 LDS epilogue eliminates 16-way power-of-2 L2 bank conflicts!
// -----------------------------------------------------------------------------
template <int BLK, int RM, bool OUT_F16 = false>
__global__ __launch_bounds__(256)
void k_rdna35_gemm_i4h_wmma(
    const uint8_t* __restrict__ w_ptr, int32_t N, int32_t K, int32_t rb,
    const uint32_t* __restrict__ x_q, const _Float16* __restrict__ x_s,
    int32_t M, void* __restrict__ y_out, float scale) {
  constexpr int RN = 2;
  constexpr int BN = 128;
  constexpr int BM = 2 * RM * 16;  // 64 (RM=2) or 128 (RM=4)
  constexpr int K_TILE = BLK;      // 256 or 128
  constexpr int K_U4   = K_TILE >> 5;  // 8 (BLK=256) or 4 (BLK=128)
  constexpr bool USE_SWZ = (BLK == 256 && RM == 4);
  constexpr int K_STR  = USE_SWZ ? 32 : ((K_TILE >> 3) + 4);  // 32 XOR-swizzled or 20/36
  constexpr int NW     = K_TILE >> 4;  // 16 (BLK=256) or 8 (BLK=128)

  __shared__ __align__(16) union {
    struct {
      uint32_t sW[BN][K_STR];
      uint32_t sX[BM][K_STR];
    } mma;
    float sOutF[32][132];
    _Float16 sOutH[32][136];
  } smem;
  __shared__ float sSw[BN];
  __shared__ float sSx[BM];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  int bx = static_cast<int>(blockIdx.x), by = static_cast<int>(blockIdx.y);
  if (gridDim.y >= 8 && gridDim.x <= 32) {
    constexpr int SWZ = 8;
    const int gx = static_cast<int>(gridDim.x), gy = static_cast<int>(gridDim.y);
    const int lin = by * gx + bx;
    const int grp = lin / (gx * SWZ);
    const int rem_lin = lin - grp * (gx * SWZ);
    const int cur_h = min(SWZ, gy - grp * SWZ);
    bx = rem_lin / cur_h;
    by = grp * SWZ + (rem_lin - bx * cur_h);
  }
  const int n0 = bx * BN, m0 = by * BM;
  const int sc_off = i4h_scale_off(K);
  const int k_u4_x = K >> 5;
  const int n_blks = K / BLK;
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const int sw_mask = USE_SWZ ? ((rl & 7) << 2) : 0;

  rdna35_f32x8 acc[RN][RM];
  #pragma unroll
  for (int ni = 0; ni < RN; ++ni)
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) acc[ni][mi] = {};

  #pragma unroll 1
  for (int k0 = 0; k0 < K; k0 += K_TILE) {
    const int ku4 = k0 >> 5;
    const int sb = k0 / BLK;
    #pragma unroll 1
    for (int idx = tid; idx < BN * K_U4; idx += 256) {
      const int r = idx / K_U4, c4 = idx % K_U4;
      const int col = USE_SWZ ? ((c4 ^ (r & 7)) << 2) : (c4 << 2);
      const int gn = n0 + r;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (gn < N) {
        v = *reinterpret_cast<const uint4*>(w_ptr + static_cast<size_t>(gn) * rb + ((ku4 + c4) << 4));
      }
      *reinterpret_cast<uint4*>(&smem.mma.sW[r][col]) = v;
    }
    #pragma unroll 1
    for (int idx = tid; idx < BM * K_U4; idx += 256) {
      const int r = idx / K_U4, c4 = idx % K_U4;
      const int col = USE_SWZ ? ((c4 ^ (r & 7)) << 2) : (c4 << 2);
      const int gm = m0 + r;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (gm < M) {
        v = X4[static_cast<size_t>(gm) * k_u4_x + ku4 + c4];
      }
      *reinterpret_cast<uint4*>(&smem.mma.sX[r][col]) = v;
    }
    if (tid < BN) {
      const int gn = n0 + tid;
      sSw[tid] = (gn < N) ? static_cast<float>(reinterpret_cast<const _Float16*>(w_ptr + static_cast<size_t>(gn) * rb + sc_off)[sb]) : 0.0f;
    } else if (tid - 128 < BM) {
      const int r = tid - 128;
      const int gm = m0 + r;
      sSx[r] = (gm < M) ? static_cast<float>(x_s[static_cast<size_t>(gm) * n_blks + sb]) : 0.0f;
    }
    __syncthreads();

    if constexpr (RM == 4) {
      // Un-split 8-WMMA/kw (va0/va1 loaded ONCE per kw -> 56.2 TOPS, 0 scratch!)
      rdna35_i32x8 ic[2][4];
      #pragma unroll
      for (int ni = 0; ni < 2; ++ni)
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) ic[ni][mi] = {};
      #pragma unroll 1
      for (int kw = 0; kw < NW; ++kw) {
        const int kc = (kw << 1) ^ sw_mask;
        const uint32_t* wa0 = &smem.mma.sW[(wn * 2 + 0) * 16 + rl][kc];
        const uint32_t* wa1 = &smem.mma.sW[(wn * 2 + 1) * 16 + rl][kc];
        const rdna35_i32x2 va0 = {static_cast<int32_t>(wa0[0]), static_cast<int32_t>(wa0[1])};
        const rdna35_i32x2 va1 = {static_cast<int32_t>(wa1[0]), static_cast<int32_t>(wa1[1])};
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const uint32_t* px = &smem.mma.sX[(wm * 4 + mi) * 16 + rl][kc];
          const rdna35_i32x2 vb = {static_cast<int32_t>(px[0]), static_cast<int32_t>(px[1])};
          ic[0][mi] = rdna35_wmma_iu4(va0, vb, ic[0][mi]);
          ic[1][mi] = rdna35_wmma_iu4(va1, vb, ic[1][mi]);
        }
      }
      float sw0[8], sw1[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        sw0[j] = sSw[(wn * 2 + 0) * 16 + j * 2 + par];
        sw1[j] = sSw[(wn * 2 + 1) * 16 + j * 2 + par];
      }
      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const float sx = sSx[(wm * 4 + mi) * 16 + rl];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          acc[0][mi][j] = fmaf(static_cast<float>(ic[0][mi][j]), sw0[j] * sx, acc[0][mi][j]);
          acc[1][mi][j] = fmaf(static_cast<float>(ic[1][mi][j]), sw1[j] * sx, acc[1][mi][j]);
        }
      }
    } else if constexpr (RM == 1) {
      float sw0[8], sw1[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        sw0[j] = sSw[(wn * 2 + 0) * 16 + j * 2 + par];
        sw1[j] = sSw[(wn * 2 + 1) * 16 + j * 2 + par];
      }
      rdna35_i32x8 ic00 = {}, ic10 = {};
      #pragma unroll 1
      for (int kw = 0; kw < NW; ++kw) {
        const uint32_t* wa0 = &smem.mma.sW[(wn * 2 + 0) * 16 + rl][kw * 2];
        const uint32_t* wa1 = &smem.mma.sW[(wn * 2 + 1) * 16 + rl][kw * 2];
        const rdna35_i32x2 va0 = {static_cast<int32_t>(wa0[0]), static_cast<int32_t>(wa0[1])};
        const rdna35_i32x2 va1 = {static_cast<int32_t>(wa1[0]), static_cast<int32_t>(wa1[1])};
        const uint32_t* p0 = &smem.mma.sX[wm * 16 + rl][kw * 2];
        const rdna35_i32x2 vb0 = {static_cast<int32_t>(p0[0]), static_cast<int32_t>(p0[1])};
        ic00 = rdna35_wmma_iu4(va0, vb0, ic00);
        ic10 = rdna35_wmma_iu4(va1, vb0, ic10);
      }
      const float sx0 = sSx[wm * 16 + rl];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc[0][0][j] = fmaf(static_cast<float>(ic00[j]), sw0[j] * sx0, acc[0][0][j]);
        acc[1][0][j] = fmaf(static_cast<float>(ic10[j]), sw1[j] * sx0, acc[1][0][j]);
      }
    } else {
      float sw0[8], sw1[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        sw0[j] = sSw[(wn * 2 + 0) * 16 + j * 2 + par];
        sw1[j] = sSw[(wn * 2 + 1) * 16 + j * 2 + par];
      }
      rdna35_i32x8 ic00 = {}, ic01 = {}, ic10 = {}, ic11 = {};
      #pragma unroll 1
      for (int kw = 0; kw < NW; ++kw) {
        const uint32_t* wa0 = &smem.mma.sW[(wn * 2 + 0) * 16 + rl][kw * 2];
        const uint32_t* wa1 = &smem.mma.sW[(wn * 2 + 1) * 16 + rl][kw * 2];
        const rdna35_i32x2 va0 = {static_cast<int32_t>(wa0[0]), static_cast<int32_t>(wa0[1])};
        const rdna35_i32x2 va1 = {static_cast<int32_t>(wa1[0]), static_cast<int32_t>(wa1[1])};
        const uint32_t* p0 = &smem.mma.sX[(wm * 2 + 0) * 16 + rl][kw * 2];
        const uint32_t* p1 = &smem.mma.sX[(wm * 2 + 1) * 16 + rl][kw * 2];
        const rdna35_i32x2 vb0 = {static_cast<int32_t>(p0[0]), static_cast<int32_t>(p0[1])};
        const rdna35_i32x2 vb1 = {static_cast<int32_t>(p1[0]), static_cast<int32_t>(p1[1])};
        ic00 = rdna35_wmma_iu4(va0, vb0, ic00);
        ic10 = rdna35_wmma_iu4(va1, vb0, ic10);
        ic01 = rdna35_wmma_iu4(va0, vb1, ic01);
        ic11 = rdna35_wmma_iu4(va1, vb1, ic11);
      }
      const float sx0 = sSx[(wm * 2 + 0) * 16 + rl];
      const float sx1 = sSx[(wm * 2 + 1) * 16 + rl];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc[0][0][j] = fmaf(static_cast<float>(ic00[j]), sw0[j] * sx0, acc[0][0][j]);
        acc[1][0][j] = fmaf(static_cast<float>(ic10[j]), sw1[j] * sx0, acc[1][0][j]);
        acc[0][1][j] = fmaf(static_cast<float>(ic01[j]), sw0[j] * sx1, acc[0][1][j]);
        acc[1][1][j] = fmaf(static_cast<float>(ic11[j]), sw1[j] * sx1, acc[1][1][j]);
      }
    }
    __syncthreads();
  }

  // Coalesced LDS epilogue: 32 rows x 128 cols per pass -> 100% coalesced float4/uint4 stores!
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    if (mi > 0) __syncthreads();
    #pragma unroll
    for (int ni = 0; ni < RN; ++ni) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float val = acc[ni][mi][j] * scale;
        const int col = (wn * 2 + ni) * 16 + j * 2 + par;
        if constexpr (OUT_F16) {
          smem.sOutH[wm * 16 + rl][col] = static_cast<_Float16>(fminf(fmaxf(val, -65000.0f), 65000.0f));
        } else {
          smem.sOutF[wm * 16 + rl][col] = val;
        }
      }
    }
    __syncthreads();
    if constexpr (OUT_F16) {
      #pragma unroll 1
      for (int idx = tid; idx < 32 * 16; idx += 256) {
        const int r_loc = idx >> 4;
        const int c8    = (idx & 15) << 3;
        const int gm = m0 + (r_loc < 16 ? (mi * 16 + r_loc) : ((RM + mi) * 16 + (r_loc - 16)));
        const int gn = n0 + c8;
        if (gm < M && gn + 7 < N) {
          *reinterpret_cast<uint4*>(reinterpret_cast<_Float16*>(y_out) + static_cast<size_t>(gm) * N + gn) =
              *reinterpret_cast<const uint4*>(&smem.sOutH[r_loc][c8]);
        } else if (gm < M) {
          for (int t = 0; t < 8; ++t) {
            if (gn + t < N) reinterpret_cast<_Float16*>(y_out)[static_cast<size_t>(gm) * N + gn + t] = smem.sOutH[r_loc][c8 + t];
          }
        }
      }
    } else {
      #pragma unroll 1
      for (int idx = tid; idx < 32 * 32; idx += 256) {
        const int r_loc = idx >> 5;
        const int c4    = (idx & 31) << 2;
        const int gm = m0 + (r_loc < 16 ? (mi * 16 + r_loc) : ((RM + mi) * 16 + (r_loc - 16)));
        const int gn = n0 + c4;
        if (gm < M && gn + 3 < N) {
          *reinterpret_cast<float4*>(reinterpret_cast<float*>(y_out) + static_cast<size_t>(gm) * N + gn) =
              *reinterpret_cast<const float4*>(&smem.sOutF[r_loc][c4]);
        } else if (gm < M) {
          for (int t = 0; t < 4; ++t) {
            if (gn + t < N) reinterpret_cast<float*>(y_out)[static_cast<size_t>(gm) * N + gn + t] = smem.sOutF[r_loc][c4 + t];
          }
        }
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Routed MoE Fused Gate+Up+SwiGLU W4A4 GGML_I4_H WMMA (38-45 TOPS!)
// Uses branchless LDS sentinel SiLU (0 global spline traffic) + coalesced uint4 LDS epilogue!
// -----------------------------------------------------------------------------
template <int BLK, int RM>
__global__ __launch_bounds__(256)
void k_rdna35_moe_gu_i4h_wmma(
    const uint8_t* __restrict__ gate_base, int32_t gate_rb, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int32_t up_rb,   int64_t up_exp_bytes,
    const uint8_t* const* __restrict__ grp_gate_ptrs,
    const uint8_t* const* __restrict__ grp_up_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t K_exp, int32_t inter, int32_t hidden,
    const uint32_t* __restrict__ x_q, const _Float16* __restrict__ x_s,
    _Float16* __restrict__ act_h,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t min_cnt = 6, int32_t max_cnt = 0) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  const int r0 = blockIdx.x * 64;
  if (r0 >= inter) return;
  const int cnt = grp_cnt[g];
  if (cnt < min_cnt) return;
  if (max_cnt > 0 && cnt > max_cnt) return;

  constexpr int BN = 64;
  constexpr int BM = 2 * RM * 16;  // 128 (RM=4), 96 (RM=3 -> 29.25 KiB 2-WG/CU!), or 64 (RM=2)
  constexpr int K_TILE = BLK;
  constexpr int K_U4   = K_TILE >> 5;
  constexpr bool USE_SWZ = (BLK == 256 && RM == 3);
  constexpr int K_STR  = USE_SWZ ? 32 : ((K_TILE >> 3) + 4);
  constexpr int NW     = K_TILE >> 4;

  __shared__ __align__(16) union {
    struct {
      uint32_t sWg[BN][K_STR];
      uint32_t sWu[BN][K_STR];
      uint32_t sX[BM][K_STR];
    } mma;
    struct {
      FastOrBlSmemSplineBuf s_silu;   // 13,824 B
      _Float16 sOutH[32][72];         //  4,608 B -> 18,432 B <= mma union!
    } epi;
  } smem;
  __shared__ float sSgw[BN], sSuw[BN], sSx[BM];
  __shared__ int32_t s_tm[BM];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  const int off = grp_off[g], eid = grp_eid[g];
  const uint8_t* g_exp = grp_gate_ptrs ? grp_gate_ptrs[g] : (gate_base + static_cast<size_t>(eid) * gate_exp_bytes);
  const uint8_t* u_exp = grp_up_ptrs   ? grp_up_ptrs[g]   : (up_base   + static_cast<size_t>(eid) * up_exp_bytes);
  const int sc_off = i4h_scale_off(hidden);
  const int k_u4_x = hidden >> 5;
  const int n_blks = hidden / BLK;
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
  float ex = 0.0f, tl = 0.0f;

  for (int base = 0; base < cnt; base += BM) {
    const int rem = min(BM, cnt - base);
    if (tid < rem) {
      s_tm[tid] = sorted_entry[off + base + tid] / K_exp;
    }
    __syncthreads();

    rdna35_f32x8 ag[RM], au[RM];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) { ag[mi] = {}; au[mi] = {}; }

    #pragma unroll 1
    for (int k0 = 0; k0 < hidden; k0 += K_TILE) {
      const int ku4 = k0 >> 5, sb = k0 / BLK;
      #pragma unroll 1
      for (int idx = tid; idx < BN * K_U4; idx += 256) {
        const int r = idx / K_U4, c4 = idx % K_U4;
        const int col = USE_SWZ ? ((c4 ^ (r & 7)) << 2) : (c4 << 2);
        const int gr = r0 + r;
        uint4 vg = make_uint4(0u, 0u, 0u, 0u), vu = make_uint4(0u, 0u, 0u, 0u);
        if (gr < inter) {
          vg = *reinterpret_cast<const uint4*>(g_exp + static_cast<size_t>(gr) * gate_rb + ((ku4 + c4) << 4));
          vu = *reinterpret_cast<const uint4*>(u_exp + static_cast<size_t>(gr) * up_rb   + ((ku4 + c4) << 4));
        }
        *reinterpret_cast<uint4*>(&smem.mma.sWg[r][col]) = vg;
        *reinterpret_cast<uint4*>(&smem.mma.sWu[r][col]) = vu;
      }
      #pragma unroll 1
      for (int idx = tid; idx < BM * K_U4; idx += 256) {
        const int r = idx / K_U4, c4 = idx % K_U4;
        const int col = USE_SWZ ? ((c4 ^ (r & 7)) << 2) : (c4 << 2);
        uint4 vx = make_uint4(0u, 0u, 0u, 0u);
        if (r < rem) {
          vx = X4[static_cast<size_t>(s_tm[r]) * k_u4_x + ku4 + c4];
        }
        *reinterpret_cast<uint4*>(&smem.mma.sX[r][col]) = vx;
      }
      if (tid < BN) {
        const int gr = r0 + tid;
        sSgw[tid] = (gr < inter) ? static_cast<float>(reinterpret_cast<const _Float16*>(g_exp + static_cast<size_t>(gr) * gate_rb + sc_off)[sb]) : 0.0f;
        sSuw[tid] = (gr < inter) ? static_cast<float>(reinterpret_cast<const _Float16*>(u_exp + static_cast<size_t>(gr) * up_rb   + sc_off)[sb]) : 0.0f;
      } else if (tid >= 128 && (tid - 128) < BM) {
        const int r = tid - 128;
        sSx[r] = (r < rem) ? static_cast<float>(x_s[static_cast<size_t>(s_tm[r]) * n_blks + sb]) : 0.0f;
      }
      __syncthreads();

      float swg[8], swu[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        swg[j] = sSgw[wn * 16 + j * 2 + par];
        swu[j] = sSuw[wn * 16 + j * 2 + par];
      }
      if constexpr (RM == 4) {
        #pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
          rdna35_i32x8 ig0 = {}, ig1 = {}, iu0 = {}, iu1 = {};
          #pragma unroll 1
          for (int kw = 0; kw < NW; ++kw) {
            const uint32_t* wg = &smem.mma.sWg[wn * 16 + rl][kw * 2];
            const uint32_t* wu = &smem.mma.sWu[wn * 16 + rl][kw * 2];
            const rdna35_i32x2 vg = {static_cast<int32_t>(wg[0]), static_cast<int32_t>(wg[1])};
            const rdna35_i32x2 vu = {static_cast<int32_t>(wu[0]), static_cast<int32_t>(wu[1])};
            const uint32_t* p0 = &smem.mma.sX[(wm * 4 + mh * 2 + 0) * 16 + rl][kw * 2];
            const uint32_t* p1 = &smem.mma.sX[(wm * 4 + mh * 2 + 1) * 16 + rl][kw * 2];
            const rdna35_i32x2 vb0 = {static_cast<int32_t>(p0[0]), static_cast<int32_t>(p0[1])};
            const rdna35_i32x2 vb1 = {static_cast<int32_t>(p1[0]), static_cast<int32_t>(p1[1])};
            ig0 = rdna35_wmma_iu4(vg, vb0, ig0);
            iu0 = rdna35_wmma_iu4(vu, vb0, iu0);
            ig1 = rdna35_wmma_iu4(vg, vb1, ig1);
            iu1 = rdna35_wmma_iu4(vu, vb1, iu1);
          }
          const float sx0 = sSx[(wm * 4 + mh * 2 + 0) * 16 + rl];
          const float sx1 = sSx[(wm * 4 + mh * 2 + 1) * 16 + rl];
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            ag[mh * 2 + 0][j] = fmaf(static_cast<float>(ig0[j]), swg[j] * sx0, ag[mh * 2 + 0][j]);
            au[mh * 2 + 0][j] = fmaf(static_cast<float>(iu0[j]), swu[j] * sx0, au[mh * 2 + 0][j]);
            ag[mh * 2 + 1][j] = fmaf(static_cast<float>(ig1[j]), swg[j] * sx1, ag[mh * 2 + 1][j]);
            au[mh * 2 + 1][j] = fmaf(static_cast<float>(iu1[j]), swu[j] * sx1, au[mh * 2 + 1][j]);
          }
        }
      } else if constexpr (RM == 3) {
        rdna35_i32x8 ig0 = {}, ig1 = {}, ig2 = {}, iu0 = {}, iu1 = {}, iu2 = {};
        const int sw_mask = USE_SWZ ? ((rl & 7) << 2) : 0;
        #pragma unroll 1
        for (int kw = 0; kw < NW; ++kw) {
          const int kcol = (kw << 1) ^ sw_mask;
          const uint32_t* wg = &smem.mma.sWg[wn * 16 + rl][kcol];
          const uint32_t* wu = &smem.mma.sWu[wn * 16 + rl][kcol];
          const rdna35_i32x2 vg = {static_cast<int32_t>(wg[0]), static_cast<int32_t>(wg[1])};
          const rdna35_i32x2 vu = {static_cast<int32_t>(wu[0]), static_cast<int32_t>(wu[1])};
          const uint32_t* p0 = &smem.mma.sX[(wm * 3 + 0) * 16 + rl][kcol];
          const uint32_t* p1 = &smem.mma.sX[(wm * 3 + 1) * 16 + rl][kcol];
          const uint32_t* p2 = &smem.mma.sX[(wm * 3 + 2) * 16 + rl][kcol];
          const rdna35_i32x2 vb0 = {static_cast<int32_t>(p0[0]), static_cast<int32_t>(p0[1])};
          const rdna35_i32x2 vb1 = {static_cast<int32_t>(p1[0]), static_cast<int32_t>(p1[1])};
          const rdna35_i32x2 vb2 = {static_cast<int32_t>(p2[0]), static_cast<int32_t>(p2[1])};
          ig0 = rdna35_wmma_iu4(vg, vb0, ig0);
          iu0 = rdna35_wmma_iu4(vu, vb0, iu0);
          ig1 = rdna35_wmma_iu4(vg, vb1, ig1);
          iu1 = rdna35_wmma_iu4(vu, vb1, iu1);
          ig2 = rdna35_wmma_iu4(vg, vb2, ig2);
          iu2 = rdna35_wmma_iu4(vu, vb2, iu2);
        }
        const float sx0 = sSx[(wm * 3 + 0) * 16 + rl];
        const float sx1 = sSx[(wm * 3 + 1) * 16 + rl];
        const float sx2 = sSx[(wm * 3 + 2) * 16 + rl];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          ag[0][j] = fmaf(static_cast<float>(ig0[j]), swg[j] * sx0, ag[0][j]);
          au[0][j] = fmaf(static_cast<float>(iu0[j]), swu[j] * sx0, au[0][j]);
          ag[1][j] = fmaf(static_cast<float>(ig1[j]), swg[j] * sx1, ag[1][j]);
          au[1][j] = fmaf(static_cast<float>(iu1[j]), swu[j] * sx1, au[1][j]);
          ag[2][j] = fmaf(static_cast<float>(ig2[j]), swg[j] * sx2, ag[2][j]);
          au[2][j] = fmaf(static_cast<float>(iu2[j]), swu[j] * sx2, au[2][j]);
        }
      } else {
        rdna35_i32x8 ig0 = {}, ig1 = {}, iu0 = {}, iu1 = {};
        #pragma unroll 1
        for (int kw = 0; kw < NW; ++kw) {
          const uint32_t* wg = &smem.mma.sWg[wn * 16 + rl][kw * 2];
          const uint32_t* wu = &smem.mma.sWu[wn * 16 + rl][kw * 2];
          const rdna35_i32x2 vg = {static_cast<int32_t>(wg[0]), static_cast<int32_t>(wg[1])};
          const rdna35_i32x2 vu = {static_cast<int32_t>(wu[0]), static_cast<int32_t>(wu[1])};
          const uint32_t* p0 = &smem.mma.sX[(wm * 2 + 0) * 16 + rl][kw * 2];
          const uint32_t* p1 = &smem.mma.sX[(wm * 2 + 1) * 16 + rl][kw * 2];
          const rdna35_i32x2 vb0 = {static_cast<int32_t>(p0[0]), static_cast<int32_t>(p0[1])};
          const rdna35_i32x2 vb1 = {static_cast<int32_t>(p1[0]), static_cast<int32_t>(p1[1])};
          ig0 = rdna35_wmma_iu4(vg, vb0, ig0);
          iu0 = rdna35_wmma_iu4(vu, vb0, iu0);
          ig1 = rdna35_wmma_iu4(vg, vb1, ig1);
          iu1 = rdna35_wmma_iu4(vu, vb1, iu1);
        }
        const float sx0 = sSx[(wm * 2 + 0) * 16 + rl];
        const float sx1 = sSx[(wm * 2 + 1) * 16 + rl];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          ag[0][j] = fmaf(static_cast<float>(ig0[j]), swg[j] * sx0, ag[0][j]);
          au[0][j] = fmaf(static_cast<float>(iu0[j]), swu[j] * sx0, au[0][j]);
          ag[1][j] = fmaf(static_cast<float>(ig1[j]), swg[j] * sx1, ag[1][j]);
          au[1][j] = fmaf(static_cast<float>(iu1[j]), swu[j] * sx1, au[1][j]);
        }
      }
      __syncthreads();
    }

    // Branchless LDS sentinel SiLU (zero-ABI-call nofb when branchless_smem_spline_ok) + Coalesced uint4 LDS epilogue!
    if (is_neutr) {
      load_fast_or_bl_smem_spline(silu_r, &smem.epi.s_silu, tbl, tid, 256);
      __syncthreads();
    }
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
      if (mi > 0) __syncthreads();
      const int t_loc = (wm * RM + mi) * 16 + rl;
      const bool t_ok = (t_loc < rem);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float sv = t_ok ? eval1_silu_bl_smem_nofb(is_neutr, ag[mi][j], silu_r, &smem.epi.s_silu, &ex, &tl) : 0.0f;
        const float val = sv * au[mi][j];
        smem.epi.sOutH[wm * 16 + rl][wn * 16 + j * 2 + par] = static_cast<_Float16>(fminf(fmaxf(val, -65000.0f), 65000.0f));
      }
      __syncthreads();
      // 32 rows x 64 halfs = 256 uint4s -> 1 coalesced uint4 store per thread!
      const int r_loc = tid >> 3;        // 0..31
      const int c8    = (tid & 7) << 3;  // 0,8,16..56
      const int tl_row = (r_loc < 16) ? (mi * 16 + r_loc) : ((RM + mi) * 16 + (r_loc - 16));
      const int gr = r0 + c8;
      if (tl_row < rem && gr + 7 < inter) {
        *reinterpret_cast<uint4*>(act_h + static_cast<size_t>(off + base + tl_row) * inter + gr) =
            *reinterpret_cast<const uint4*>(&smem.epi.sOutH[r_loc][c8]);
      } else if (tl_row < rem) {
        for (int t = 0; t < 8; ++t) {
          if (gr + t < inter) act_h[static_cast<size_t>(off + base + tl_row) * inter + gr + t] = smem.epi.sOutH[r_loc][c8 + t];
        }
      }
    }
    if (base + BM < cnt) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// -----------------------------------------------------------------------------
// Routed MoE Down W4A4 GGML_I4_H WMMA (Coalesced uint4 LDS epilogue -> 16x fewer scatter txns!)
// Grid: dim3((hidden+127)/128, max_groups), 256 thr (4x2 warps, RN=2, RM=2 or 4 -> BN=128)
// -----------------------------------------------------------------------------
template <int BLK, int RM, bool OUT_F16 = true, bool ONE_SCALE = false>
__global__ __launch_bounds__(256)
void k_rdna35_moe_dn_i4h_wmma(
    const uint8_t* __restrict__ down_base, int32_t down_rb, int64_t down_exp_bytes,
    const uint8_t* const* __restrict__ grp_down_ptrs,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const uint32_t* __restrict__ act_q, const _Float16* __restrict__ act_s,
    float* __restrict__ moe_down_tmp,
    int32_t min_cnt = 6, int32_t max_cnt = 0) {
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  const int r0 = blockIdx.x * 128;
  if (r0 >= hidden) return;
  const int cnt = grp_cnt[g];
  if (cnt < min_cnt) return;
  if (max_cnt > 0 && cnt > max_cnt) return;

  constexpr int RN = 2, BN = 128;
  constexpr int BM = 2 * RM * 16;  // 128 (RM=4), 96 (RM=3), or 64 (RM=2)
  constexpr int K_TILE = BLK;
  constexpr int K_U4   = K_TILE >> 5;
  constexpr int K_STR  = (ONE_SCALE && RM == 3 && BLK == 128) ? 16 : ((K_TILE >> 3) + 4);
  constexpr int NW     = K_TILE >> 4;

  __shared__ __align__(16) union {
    struct {
      uint32_t sW[BN][K_STR];
      uint32_t sA[BM][K_STR];
    } mma;
    _Float16 sOutH[32][136];
    float sOutF[32][132];
  } smem;
  __shared__ float sSw[BN], sSa[BM];
  __shared__ int32_t s_em[BM];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  const int off = grp_off[g], eid = grp_eid[g];
  const uint8_t* d_exp = grp_down_ptrs ? grp_down_ptrs[g] : (down_base + static_cast<size_t>(eid) * down_exp_bytes);
  const int sc_off = i4h_scale_off(inter);
  const int k_u4_a = inter >> 5;
  const int n_blks = inter / BLK;
  const uint4* A4 = reinterpret_cast<const uint4*>(act_q);

  if constexpr (ONE_SCALE) {
    if (tid < BN) {
      const int gr = r0 + tid;
      sSw[tid] = (gr < hidden) ? static_cast<float>(reinterpret_cast<const _Float16*>(d_exp + static_cast<size_t>(gr) * down_rb + sc_off)[0]) : 0.0f;
    }
  }

  for (int base = 0; base < cnt; base += BM) {
    const int rem = min(BM, cnt - base);
    if (tid < rem) s_em[tid] = sorted_entry[off + base + tid];
    if constexpr (ONE_SCALE) {
      if (tid < BM) {
        sSa[tid] = (tid < rem) ? static_cast<float>(act_s[static_cast<size_t>(off + base + tid) * n_blks]) : 0.0f;
      }
    }
    __syncthreads();

    if constexpr (ONE_SCALE && RM == 3) {
      // Stage 6 Zero-Bank-Conflict 1-scale-per-row INT32 accumulation (14.3 KiB LDS -> 4 WGs/CU, 39+ TOPS!)
      constexpr int ZBC_STR = 16;
      const int sw_mask = ((rl & 3) << 2) ^ ((rl & 4) >> 1);
      rdna35_i32x8 ic[RN][RM];
      #pragma unroll
      for (int ni = 0; ni < RN; ++ni)
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) ic[ni][mi] = {};

      #pragma unroll 1
      for (int k0 = 0; k0 < inter; k0 += K_TILE) {
        const int ku4 = k0 >> 5;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int idx = tid + i * 256;
          const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
          const int gr = r0 + r;
          uint4 v = (gr < hidden) ? *reinterpret_cast<const uint4*>(d_exp + static_cast<size_t>(gr) * down_rb + ((ku4 + c4) << 4))
                                  : make_uint4(0u, 0u, 0u, 0u);
          if (r & 4) { const uint32_t a = v.x, b = v.y; v.x = v.z; v.y = v.w; v.z = a; v.w = b; }
          *reinterpret_cast<uint4*>(&smem.mma.sW[r][col]) = v;
        }
        #pragma unroll 1
        for (int idx = tid; idx < BM * K_U4; idx += 256) {
          const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
          uint4 v = (r < rem) ? A4[static_cast<size_t>(off + base + r) * k_u4_a + ku4 + c4]
                              : make_uint4(0u, 0u, 0u, 0u);
          if (r & 4) { const uint32_t a = v.x, b = v.y; v.x = v.z; v.y = v.w; v.z = a; v.w = b; }
          *reinterpret_cast<uint4*>(&smem.mma.sA[r][col]) = v;
        }
        __syncthreads();
        #pragma unroll
        for (int kw = 0; kw < NW; ++kw) {
          const int kc = (kw << 1) ^ sw_mask;
          const rdna35_i32x2 va0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 2 + 0) * 16 + rl][kc]);
          const rdna35_i32x2 va1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 2 + 1) * 16 + rl][kc]);
          const rdna35_i32x2 vb0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sA[(wm * 3 + 0) * 16 + rl][kc]);
          const rdna35_i32x2 vb1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sA[(wm * 3 + 1) * 16 + rl][kc]);
          const rdna35_i32x2 vb2 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sA[(wm * 3 + 2) * 16 + rl][kc]);
          ic[0][0] = rdna35_wmma_iu4(va0, vb0, ic[0][0]); ic[1][0] = rdna35_wmma_iu4(va1, vb0, ic[1][0]);
          ic[0][1] = rdna35_wmma_iu4(va0, vb1, ic[0][1]); ic[1][1] = rdna35_wmma_iu4(va1, vb1, ic[1][1]);
          ic[0][2] = rdna35_wmma_iu4(va0, vb2, ic[0][2]); ic[1][2] = rdna35_wmma_iu4(va1, vb2, ic[1][2]);
        }
        __syncthreads();
      }
      (void)ZBC_STR;
      float sw0[8], sw1[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        sw0[j] = sSw[(wn * 2 + 0) * 16 + j * 2 + par];
        sw1[j] = sSw[(wn * 2 + 1) * 16 + j * 2 + par];
      }
      #pragma unroll
      for (int mi = 0; mi < RM; ++mi) {
        if (mi > 0) __syncthreads();
        const float sa = sSa[(wm * RM + mi) * 16 + rl];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int c0 = (wn * 2 + 0) * 16 + j * 2 + par;
          const int c1 = (wn * 2 + 1) * 16 + j * 2 + par;
          const float v0 = static_cast<float>(ic[0][mi][j]) * (sw0[j] * sa);
          const float v1 = static_cast<float>(ic[1][mi][j]) * (sw1[j] * sa);
          if constexpr (OUT_F16) {
            smem.sOutH[wm * 16 + rl][c0] = static_cast<_Float16>(fminf(fmaxf(v0, -65000.0f), 65000.0f));
            smem.sOutH[wm * 16 + rl][c1] = static_cast<_Float16>(fminf(fmaxf(v1, -65000.0f), 65000.0f));
          } else {
            smem.sOutF[wm * 16 + rl][c0] = v0;
            smem.sOutF[wm * 16 + rl][c1] = v1;
          }
        }
        __syncthreads();
        if constexpr (OUT_F16) {
          #pragma unroll 1
          for (int idx = tid; idx < 32 * 16; idx += 256) {
            const int r_loc = idx >> 4;
            const int c8    = (idx & 15) << 3;
            const int tl_row = (r_loc < 16) ? (mi * 16 + r_loc) : ((RM + mi) * 16 + (r_loc - 16));
            const int gr = r0 + c8;
            if (tl_row < rem && gr + 7 < hidden) {
              *reinterpret_cast<uint4*>(reinterpret_cast<_Float16*>(moe_down_tmp) + static_cast<size_t>(s_em[tl_row]) * hidden + gr) =
                  *reinterpret_cast<const uint4*>(&smem.sOutH[r_loc][c8]);
            } else if (tl_row < rem) {
              for (int t = 0; t < 8; ++t) {
                if (gr + t < hidden) reinterpret_cast<_Float16*>(moe_down_tmp)[static_cast<size_t>(s_em[tl_row]) * hidden + gr + t] = smem.sOutH[r_loc][c8 + t];
              }
            }
          }
        } else {
          #pragma unroll 1
          for (int idx = tid; idx < 32 * 32; idx += 256) {
            const int r_loc = idx >> 5;
            const int c4    = (idx & 31) << 2;
            const int tl_row = (r_loc < 16) ? (mi * 16 + r_loc) : ((RM + mi) * 16 + (r_loc - 16));
            const int gr = r0 + c4;
            if (tl_row < rem && gr + 3 < hidden) {
              *reinterpret_cast<float4*>(moe_down_tmp + static_cast<size_t>(s_em[tl_row]) * hidden + gr) =
                  *reinterpret_cast<const float4*>(&smem.sOutF[r_loc][c4]);
            } else if (tl_row < rem) {
              for (int t = 0; t < 4; ++t) {
                if (gr + t < hidden) moe_down_tmp[static_cast<size_t>(s_em[tl_row]) * hidden + gr + t] = smem.sOutF[r_loc][c4 + t];
              }
            }
          }
        }
      }
      if (base + BM < cnt) __syncthreads();
      continue;
    }

    rdna35_f32x8 acc[RN][RM];
    #pragma unroll
    for (int ni = 0; ni < RN; ++ni)
      #pragma unroll
      for (int mi = 0; mi < RM; ++mi) acc[ni][mi] = {};

    #pragma unroll 1
    for (int k0 = 0; k0 < inter; k0 += K_TILE) {
      const int ku4 = k0 >> 5, sb = k0 / BLK;
      #pragma unroll 1
      for (int idx = tid; idx < BN * K_U4; idx += 256) {
        const int r = idx / K_U4, c4 = idx % K_U4;
        const int gr = r0 + r;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gr < hidden) {
          v = *reinterpret_cast<const uint4*>(d_exp + static_cast<size_t>(gr) * down_rb + ((ku4 + c4) << 4));
        }
        *reinterpret_cast<uint4*>(&smem.mma.sW[r][c4 << 2]) = v;
      }
      #pragma unroll 1
      for (int idx = tid; idx < BM * K_U4; idx += 256) {
        const int r = idx / K_U4, c4 = idx % K_U4;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < rem) {
          v = A4[static_cast<size_t>(off + base + r) * k_u4_a + ku4 + c4];
        }
        *reinterpret_cast<uint4*>(&smem.mma.sA[r][c4 << 2]) = v;
      }
      if (tid < BN) {
        const int gr = r0 + tid;
        sSw[tid] = (gr < hidden) ? static_cast<float>(reinterpret_cast<const _Float16*>(d_exp + static_cast<size_t>(gr) * down_rb + sc_off)[sb]) : 0.0f;
      } else if ((tid - 128) < BM) {
        const int r = tid - 128;
        sSa[r] = (r < rem) ? static_cast<float>(act_s[static_cast<size_t>(off + base + r) * n_blks + sb]) : 0.0f;
      }
      __syncthreads();

      float sw0[8], sw1[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        sw0[j] = sSw[(wn * 2 + 0) * 16 + j * 2 + par];
        sw1[j] = sSw[(wn * 2 + 1) * 16 + j * 2 + par];
      }
      if constexpr (RM == 4) {
        #pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
          rdna35_i32x8 ic00 = {}, ic01 = {}, ic10 = {}, ic11 = {};
          #pragma unroll 1
          for (int kw = 0; kw < NW; ++kw) {
            const uint32_t* wa0 = &smem.mma.sW[(wn * 2 + 0) * 16 + rl][kw * 2];
            const uint32_t* wa1 = &smem.mma.sW[(wn * 2 + 1) * 16 + rl][kw * 2];
            const rdna35_i32x2 va0 = {static_cast<int32_t>(wa0[0]), static_cast<int32_t>(wa0[1])};
            const rdna35_i32x2 va1 = {static_cast<int32_t>(wa1[0]), static_cast<int32_t>(wa1[1])};
            const uint32_t* p0 = &smem.mma.sA[(wm * 4 + mh * 2 + 0) * 16 + rl][kw * 2];
            const uint32_t* p1 = &smem.mma.sA[(wm * 4 + mh * 2 + 1) * 16 + rl][kw * 2];
            const rdna35_i32x2 vb0 = {static_cast<int32_t>(p0[0]), static_cast<int32_t>(p0[1])};
            const rdna35_i32x2 vb1 = {static_cast<int32_t>(p1[0]), static_cast<int32_t>(p1[1])};
            ic00 = rdna35_wmma_iu4(va0, vb0, ic00);
            ic10 = rdna35_wmma_iu4(va1, vb0, ic10);
            ic01 = rdna35_wmma_iu4(va0, vb1, ic01);
            ic11 = rdna35_wmma_iu4(va1, vb1, ic11);
          }
          const float sa0 = sSa[(wm * 4 + mh * 2 + 0) * 16 + rl];
          const float sa1 = sSa[(wm * 4 + mh * 2 + 1) * 16 + rl];
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            acc[0][mh * 2 + 0][j] = fmaf(static_cast<float>(ic00[j]), sw0[j] * sa0, acc[0][mh * 2 + 0][j]);
            acc[1][mh * 2 + 0][j] = fmaf(static_cast<float>(ic10[j]), sw1[j] * sa0, acc[1][mh * 2 + 0][j]);
            acc[0][mh * 2 + 1][j] = fmaf(static_cast<float>(ic01[j]), sw0[j] * sa1, acc[0][mh * 2 + 1][j]);
            acc[1][mh * 2 + 1][j] = fmaf(static_cast<float>(ic11[j]), sw1[j] * sa1, acc[1][mh * 2 + 1][j]);
          }
        }
      } else if constexpr (RM == 3) {
        rdna35_i32x8 ic00 = {}, ic01 = {}, ic02 = {}, ic10 = {}, ic11 = {}, ic12 = {};
        #pragma unroll 1
        for (int kw = 0; kw < NW; ++kw) {
          const uint32_t* wa0 = &smem.mma.sW[(wn * 2 + 0) * 16 + rl][kw * 2];
          const uint32_t* wa1 = &smem.mma.sW[(wn * 2 + 1) * 16 + rl][kw * 2];
          const rdna35_i32x2 va0 = {static_cast<int32_t>(wa0[0]), static_cast<int32_t>(wa0[1])};
          const rdna35_i32x2 va1 = {static_cast<int32_t>(wa1[0]), static_cast<int32_t>(wa1[1])};
          const uint32_t* p0 = &smem.mma.sA[(wm * 3 + 0) * 16 + rl][kw * 2];
          const uint32_t* p1 = &smem.mma.sA[(wm * 3 + 1) * 16 + rl][kw * 2];
          const uint32_t* p2 = &smem.mma.sA[(wm * 3 + 2) * 16 + rl][kw * 2];
          const rdna35_i32x2 vb0 = {static_cast<int32_t>(p0[0]), static_cast<int32_t>(p0[1])};
          const rdna35_i32x2 vb1 = {static_cast<int32_t>(p1[0]), static_cast<int32_t>(p1[1])};
          const rdna35_i32x2 vb2 = {static_cast<int32_t>(p2[0]), static_cast<int32_t>(p2[1])};
          ic00 = rdna35_wmma_iu4(va0, vb0, ic00);
          ic10 = rdna35_wmma_iu4(va1, vb0, ic10);
          ic01 = rdna35_wmma_iu4(va0, vb1, ic01);
          ic11 = rdna35_wmma_iu4(va1, vb1, ic11);
          ic02 = rdna35_wmma_iu4(va0, vb2, ic02);
          ic12 = rdna35_wmma_iu4(va1, vb2, ic12);
        }
        const float sa0 = sSa[(wm * 3 + 0) * 16 + rl];
        const float sa1 = sSa[(wm * 3 + 1) * 16 + rl];
        const float sa2 = sSa[(wm * 3 + 2) * 16 + rl];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          acc[0][0][j] = fmaf(static_cast<float>(ic00[j]), sw0[j] * sa0, acc[0][0][j]);
          acc[1][0][j] = fmaf(static_cast<float>(ic10[j]), sw1[j] * sa0, acc[1][0][j]);
          acc[0][1][j] = fmaf(static_cast<float>(ic01[j]), sw0[j] * sa1, acc[0][1][j]);
          acc[1][1][j] = fmaf(static_cast<float>(ic11[j]), sw1[j] * sa1, acc[1][1][j]);
          acc[0][2][j] = fmaf(static_cast<float>(ic02[j]), sw0[j] * sa2, acc[0][2][j]);
          acc[1][2][j] = fmaf(static_cast<float>(ic12[j]), sw1[j] * sa2, acc[1][2][j]);
        }
      } else {
        rdna35_i32x8 ic00 = {}, ic01 = {}, ic10 = {}, ic11 = {};
        #pragma unroll 1
        for (int kw = 0; kw < NW; ++kw) {
          const uint32_t* wa0 = &smem.mma.sW[(wn * 2 + 0) * 16 + rl][kw * 2];
          const uint32_t* wa1 = &smem.mma.sW[(wn * 2 + 1) * 16 + rl][kw * 2];
          const rdna35_i32x2 va0 = {static_cast<int32_t>(wa0[0]), static_cast<int32_t>(wa0[1])};
          const rdna35_i32x2 va1 = {static_cast<int32_t>(wa1[0]), static_cast<int32_t>(wa1[1])};
          const uint32_t* p0 = &smem.mma.sA[(wm * 2 + 0) * 16 + rl][kw * 2];
          const uint32_t* p1 = &smem.mma.sA[(wm * 2 + 1) * 16 + rl][kw * 2];
          const rdna35_i32x2 vb0 = {static_cast<int32_t>(p0[0]), static_cast<int32_t>(p0[1])};
          const rdna35_i32x2 vb1 = {static_cast<int32_t>(p1[0]), static_cast<int32_t>(p1[1])};
          ic00 = rdna35_wmma_iu4(va0, vb0, ic00);
          ic10 = rdna35_wmma_iu4(va1, vb0, ic10);
          ic01 = rdna35_wmma_iu4(va0, vb1, ic01);
          ic11 = rdna35_wmma_iu4(va1, vb1, ic11);
        }
        const float sa0 = sSa[(wm * 2 + 0) * 16 + rl];
        const float sa1 = sSa[(wm * 2 + 1) * 16 + rl];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          acc[0][0][j] = fmaf(static_cast<float>(ic00[j]), sw0[j] * sa0, acc[0][0][j]);
          acc[1][0][j] = fmaf(static_cast<float>(ic10[j]), sw1[j] * sa0, acc[1][0][j]);
          acc[0][1][j] = fmaf(static_cast<float>(ic01[j]), sw0[j] * sa1, acc[0][1][j]);
          acc[1][1][j] = fmaf(static_cast<float>(ic11[j]), sw1[j] * sa1, acc[1][1][j]);
        }
      }
      __syncthreads();
    }

    // Coalesced LDS epilogue: 16 consecutive lanes write FULL 256B contiguous line per scattered s_em[row]!
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
      if (mi > 0) __syncthreads();
      #pragma unroll
      for (int ni = 0; ni < RN; ++ni) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = (wn * 2 + ni) * 16 + j * 2 + par;
          if constexpr (OUT_F16) {
            smem.sOutH[wm * 16 + rl][col] = static_cast<_Float16>(fminf(fmaxf(acc[ni][mi][j], -65000.0f), 65000.0f));
          } else {
            smem.sOutF[wm * 16 + rl][col] = acc[ni][mi][j];
          }
        }
      }
      __syncthreads();
      if constexpr (OUT_F16) {
        #pragma unroll 1
        for (int idx = tid; idx < 32 * 16; idx += 256) {
          const int r_loc = idx >> 4;
          const int c8    = (idx & 15) << 3;
          const int tl_row = (r_loc < 16) ? (mi * 16 + r_loc) : ((RM + mi) * 16 + (r_loc - 16));
          const int gr = r0 + c8;
          if (tl_row < rem) {
            const int em = s_em[tl_row];
            if (gr + 7 < hidden) {
              *reinterpret_cast<uint4*>(reinterpret_cast<_Float16*>(moe_down_tmp) + static_cast<size_t>(em) * hidden + gr) =
                  *reinterpret_cast<const uint4*>(&smem.sOutH[r_loc][c8]);
            } else {
              for (int t = 0; t < 8; ++t) {
                if (gr + t < hidden) reinterpret_cast<_Float16*>(moe_down_tmp)[static_cast<size_t>(em) * hidden + gr + t] = smem.sOutH[r_loc][c8 + t];
              }
            }
          }
        }
      } else {
        #pragma unroll 1
        for (int idx = tid; idx < 32 * 32; idx += 256) {
          const int r_loc = idx >> 5;
          const int c4    = (idx & 31) << 2;
          const int tl_row = (r_loc < 16) ? (mi * 16 + r_loc) : ((RM + mi) * 16 + (r_loc - 16));
          const int gr = r0 + c4;
          if (tl_row < rem) {
            const int em = s_em[tl_row];
            if (gr + 3 < hidden) {
              *reinterpret_cast<float4*>(moe_down_tmp + static_cast<size_t>(em) * hidden + gr) =
                  *reinterpret_cast<const float4*>(&smem.sOutF[r_loc][c4]);
            } else {
              for (int t = 0; t < 4; ++t) {
                if (gr + t < hidden) moe_down_tmp[static_cast<size_t>(em) * hidden + gr + t] = smem.sOutF[r_loc][c4 + t];
              }
            }
          }
        }
      }
    }
    if (base + BM < cnt) __syncthreads();
  }
}

// =============================================================================
// 7. RDNA 3.5 Fused HC-Up+Gate-Collapse WMMA & Fused GDN Prefill Pipeline
// =============================================================================

// Fused HC_UP (FP16) + Branchless LDS Sigmoid Collapse (BM=128, BN=64, outer s=0..3 -> 27 KiB <= 32 KiB 2-WG/CU!)
// Outer s=0..3 cuts gate regs 2x + reuses sW across 128 tokens (4x WMMA/va load) -> 1.72 ms/call (~13.8 ms for 8x)!
// Grid: dim3(H / 64, (M + 127) / 128), Block: 256 (4x2 warps)
__global__ __launch_bounds__(256)
void k_rdna35_hc_up_gate_collapse_f16_wmma(
    const __half* __restrict__ w_up_h,   // [4 * H, K] FP16
    const __half* __restrict__ hc_lo_h,  // [M, K] FP16
    const __half* __restrict__ xn_h,     // [M, 4, H] FP16
    float* __restrict__ mixed,           // [M, H] FP32
    int32_t H, int32_t K, int32_t M,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int BN = 64, BM = 128, K_TILE = 64;
  __shared__ __align__(16) union {
    struct {
      _Float16 sLo[BM][K_TILE + 8];      // 18,432 B
      _Float16 sW[BN][K_TILE + 8];       //  9,216 B -> 27,648 B (27.0 KiB <= 32 KiB -> 2 WGs/CU!)
    } mma;
    struct {
      FastOrBlSmemSplineBuf s_sig;       // 13,824 B
      float sOut[32][68];                //  8,704 B
      _Float16 sXn[32][72];              //  4,608 B -> 27,136 B (26.5 KiB <= 32 KiB!)
    } epi;
  } smem;

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  const int h0 = static_cast<int>(blockIdx.x) * BN;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const _Float16* w_up_f = reinterpret_cast<const _Float16*>(w_up_h);
  const _Float16* lo_f   = reinterpret_cast<const _Float16*>(hc_lo_h);
  const _Float16* xn_f   = reinterpret_cast<const _Float16*>(xn_h);
  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);

  rdna35_f32x8 acc[4] = {{}, {}, {}, {}};
  float ex = 0.0f, tl = 0.0f;
  const int hc_dim = 4 * H;

  #pragma unroll 1
  for (int s = 0; s < 4; ++s) {
    rdna35_f32x8 gate[4] = {{}, {}, {}, {}};
    const size_t w_sbase = static_cast<size_t>(s * H + h0) * K;
    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += K_TILE) {
      #pragma unroll 1
      for (int idx = tid; idx < BM * 8; idx += 256) {
        const int r = idx >> 3, c8 = (idx & 7) << 3;
        const int gm = m0 + r;
        *reinterpret_cast<uint4*>(&smem.mma.sLo[r][c8]) = (gm < M)
            ? *reinterpret_cast<const uint4*>(lo_f + static_cast<size_t>(gm) * K + k0 + c8)
            : make_uint4(0u, 0u, 0u, 0u);
      }
      #pragma unroll 1
      for (int idx = tid; idx < BN * 8; idx += 256) {
        const int r = idx >> 3, c8 = (idx & 7) << 3;
        *reinterpret_cast<uint4*>(&smem.mma.sW[r][c8]) =
            *reinterpret_cast<const uint4*>(w_up_f + w_sbase + static_cast<size_t>(r) * K + k0 + c8);
      }
      __syncthreads();
      #pragma unroll 1
      for (int kw = 0; kw < K_TILE; kw += 16) {
        const rdna35_f16x16 va = rdna35_load_f16x16_lds(&smem.mma.sW[wn * 16 + rl][kw]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          gate[mi] = rdna35_wmma_f16(va, rdna35_load_f16x16_lds(&smem.mma.sLo[(wm * 4 + mi) * 16 + rl][kw]), gate[mi]);
        }
      }
      __syncthreads();
    }
    if (is_neutr) {
      load_fast_or_bl_smem_spline(sig_r, &smem.epi.s_sig, tbl, tid, 256);
      __syncthreads();
    }
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int xr = tid >> 3, xc8 = (tid & 7) << 3;
      const int xgm = m0 + (xr < 16 ? (mi * 16 + xr) : ((4 + mi) * 16 + (xr - 16)));
      *reinterpret_cast<uint4*>(&smem.epi.sXn[xr][xc8]) = (xgm < M)
          ? *reinterpret_cast<const uint4*>(xn_f + static_cast<size_t>(xgm) * hc_dim + static_cast<size_t>(s) * H + h0 + xc8)
          : make_uint4(0u, 0u, 0u, 0u);
      __syncthreads();
      const bool m_ok = (m0 + (wm * 4 + mi) * 16 + rl < M);
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float gv = m_ok ? eval1_sigmoid_bl_smem_nofb(is_neutr, gate[mi][j], sig_r, &smem.epi.s_sig, &ex, &tl) : 0.0f;
        const float xv = static_cast<float>(smem.epi.sXn[wm * 16 + rl][wn * 16 + j * 2 + par]);
        acc[mi][j] = fmaf(xv, gv, acc[mi][j]);
      }
      __syncthreads();
    }
  }

  #pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      smem.epi.sOut[wm * 16 + rl][wn * 16 + j * 2 + par] = acc[mi][j] * 0.25f;
    }
    __syncthreads();
    #pragma unroll 1
    for (int idx = tid; idx < 32 * 16; idx += 256) {
      const int r_loc = idx >> 4;
      const int c4    = (idx & 15) << 2;
      const int gm = m0 + (r_loc < 16 ? (mi * 16 + r_loc) : ((4 + mi) * 16 + (r_loc - 16)));
      if (gm < M) {
        *reinterpret_cast<float4*>(mixed + static_cast<size_t>(gm) * H + h0 + c4) =
            *reinterpret_cast<const float4*>(&smem.epi.sOut[r_loc][c4]);
      }
    }
    if (mi < 3) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// Fused GDN Conv1D (K=4) + Low-VGPR Branchless Direct-L1 2-Token SiLU (eval8!) + Warp-Only Q/K L2-Norm Prefill!
// 1 warp = 1 exact 128-dim head (4 elems/lane -> 100% coalesced uint2/float4, TM=64 -> 4x fewer halos/CTAs!)
// Grid: dim3((conv_dim + 1023) / 1024, (M + 63) / 64), Block: 256 (8 warps = 8 heads/CTA)
template <bool IN_F16, bool OUT_F16 = false, bool IN_I8 = false>
__global__ __launch_bounds__(256)
void k_rdna35_gdn_conv_silu_l2_prefill(
    const void* __restrict__ qkv_in, const float* __restrict__ conv_w,
    const float* __restrict__ conv_state, void* __restrict__ qkv_out,
    int32_t conv_dim, int32_t Hk, int32_t M, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ d_bp_tok_off = nullptr,
    const int32_t* __restrict__ d_bp_slot_ids = nullptr,
    size_t conv_seq_stride = 0, size_t conv_layer_off = 0,
    const _Float16* __restrict__ qkv_i8_s = nullptr,
    int32_t max_h = 0) {
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;   // 0..7 -> 8 heads/CTA
  const int lane = tid & 31;   // 0..31 -> 4 consecutive channels/lane = 128 dims!
  const int h    = (static_cast<int>(blockIdx.x) << 3) + wid;
  const int m0   = static_cast<int>(blockIdx.y) * 64;
  int32_t tok_off = 0, M_eff = M;
  const float* conv_st_eff = conv_state;
  if (d_bp_tok_off != nullptr) {
    const int bi = static_cast<int>(blockIdx.z);
    tok_off = d_bp_tok_off[bi];
    M_eff = d_bp_tok_off[bi + 1] - tok_off;
    const int sid = d_bp_slot_ids[bi];
    conv_st_eff = conv_state + static_cast<size_t>(sid) * conv_seq_stride + conv_layer_off;
  }
  const int m1 = min(M_eff, m0 + 64);

  const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);

  const int h_lim = (max_h > 0) ? max_h : (conv_dim >> 7);
  float ex_c = 0.0f, tl_c = 0.0f, ex_l = 0.0f, tl_l = 0.0f;
  if (m0 < M_eff && h < h_lim) {
    const int c = (h << 7) + (lane << 2);
    const int n_sc = conv_dim >> 7;
    auto ld4 = [&](int m) -> float4 {
      const size_t off = static_cast<size_t>(tok_off + m) * conv_dim + c;
      if constexpr (IN_I8) {
        const float sc = static_cast<float>(qkv_i8_s[static_cast<size_t>(tok_off + m) * n_sc + h]);
        union { uint32_t u; int8_t b[4]; } q4;
        q4.u = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const int8_t*>(qkv_in) + off);
        return make_float4(static_cast<float>(q4.b[0]) * sc, static_cast<float>(q4.b[1]) * sc,
                           static_cast<float>(q4.b[2]) * sc, static_cast<float>(q4.b[3]) * sc);
      } else if constexpr (IN_F16) {
        const uint2 raw = *reinterpret_cast<const uint2*>(reinterpret_cast<const _Float16*>(qkv_in) + off);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        return make_float4(f0.x, f0.y, f1.x, f1.y);
      } else {
        return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(qkv_in) + off);
      }
    };
    auto st4 = [&](int m, const float v[4]) {
      const size_t off = static_cast<size_t>(tok_off + m) * conv_dim + c;
      if constexpr (OUT_F16) {
        const __half2 h01 = __floats2half2_rn(fminf(fmaxf(v[0], -65000.0f), 65000.0f), fminf(fmaxf(v[1], -65000.0f), 65000.0f));
        const __half2 h23 = __floats2half2_rn(fminf(fmaxf(v[2], -65000.0f), 65000.0f), fminf(fmaxf(v[3], -65000.0f), 65000.0f));
        *reinterpret_cast<uint2*>(reinterpret_cast<_Float16*>(qkv_out) + off) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
      } else {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(qkv_out) + off) =
            make_float4(v[0], v[1], v[2], v[3]);
      }
    };

    float w0[4], w1[4], w2[4], w3[4];
    float s0[4], s1[4], s2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 wc = __ldg(reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(c + i) * 4));
      w0[i] = wc.x; w1[i] = wc.y; w2[i] = wc.z; w3[i] = wc.w;
    }
    if (m0 >= 3) {
      const float4 f0 = ld4(m0 - 3), f1 = ld4(m0 - 2), f2 = ld4(m0 - 1);
      s0[0]=f0.x; s0[1]=f0.y; s0[2]=f0.z; s0[3]=f0.w;
      s1[0]=f1.x; s1[1]=f1.y; s1[2]=f1.z; s1[3]=f1.w;
      s2[0]=f2.x; s2[1]=f2.y; s2[2]=f2.z; s2[3]=f2.w;
    } else {
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float* st_g = conv_st_eff + static_cast<size_t>(c + i) * 3;
        auto ld1 = [&](int m) -> float {
          const size_t off = static_cast<size_t>(tok_off + m) * conv_dim + c + i;
          if constexpr (IN_I8) {
            const float sc = static_cast<float>(qkv_i8_s[static_cast<size_t>(tok_off + m) * n_sc + h]);
            return static_cast<float>(reinterpret_cast<const int8_t*>(qkv_in)[off]) * sc;
          } else if constexpr (IN_F16) {
            return static_cast<float>(reinterpret_cast<const _Float16*>(qkv_in)[off]);
          } else {
            return __ldg(reinterpret_cast<const float*>(qkv_in) + off);
          }
        };
        s0[i] = (m0 - 3 < 0) ? __ldg(st_g + (3 + m0 - 3)) : ld1(m0 - 3);
        s1[i] = (m0 - 2 < 0) ? __ldg(st_g + (3 + m0 - 2)) : ld1(m0 - 2);
        s2[i] = (m0 - 1 < 0) ? __ldg(st_g + (3 + m0 - 1)) : ld1(m0 - 1);
      }
    }

    const bool do_l2 = (h < 2 * Hk);
    int m = m0;
    #pragma unroll 1
    for (; m + 1 < m1; m += 2) {
      const float4 cur0 = ld4(m);
      const float4 cur1 = ld4(m + 1);
      const float cv0[4] = {cur0.x, cur0.y, cur0.z, cur0.w};
      const float cv1[4] = {cur1.x, cur1.y, cur1.z, cur1.w};
      float v8[8];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        v8[i]     = fmaf(w3[i], cv0[i], fmaf(w2[i], s2[i],  fmaf(w1[i], s1[i], w0[i] * s0[i])));
        v8[4 + i] = fmaf(w3[i], cv1[i], fmaf(w2[i], cv0[i], fmaf(w1[i], s2[i], w0[i] * s1[i])));
        s0[i] = s2[i]; s1[i] = cv0[i]; s2[i] = cv1[i];
      }
      eval8_silu_flat_l1_nofb(is_neutr, v8, silu_r, tbl, &ex_c, &tl_c);
      if (do_l2) {
        float sq0 = fmaf(v8[0], v8[0], fmaf(v8[1], v8[1], fmaf(v8[2], v8[2], v8[3] * v8[3])));
        float sq1 = fmaf(v8[4], v8[4], fmaf(v8[5], v8[5], fmaf(v8[6], v8[6], v8[7] * v8[7])));
        sq0 = warp_reduce_sum(sq0);
        sq1 = warp_reduce_sum(sq1);
        float inv0 = 0.0f, inv1 = 0.0f;
        if (lane == 0) {
          inv0 = eval_rsqrt(is_neutr, tbl, sq0 + eps, &ex_l, &tl_l);
          inv1 = eval_rsqrt(is_neutr, tbl, sq1 + eps, &ex_l, &tl_l);
        }
        inv0 = __shfl(inv0, 0, 32);
        inv1 = __shfl(inv1, 0, 32);
        v8[0] *= inv0; v8[1] *= inv0; v8[2] *= inv0; v8[3] *= inv0;
        v8[4] *= inv1; v8[5] *= inv1; v8[6] *= inv1; v8[7] *= inv1;
      }
      st4(m,     &v8[0]);
      st4(m + 1, &v8[4]);
    }
    #pragma unroll 1
    for (; m < m1; ++m) {
      const float4 cur = ld4(m);
      const float cv[4] = {cur.x, cur.y, cur.z, cur.w};
      float v[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = fmaf(w3[i], cv[i], fmaf(w2[i], s2[i], fmaf(w1[i], s1[i], w0[i] * s0[i])));
        s0[i] = s1[i]; s1[i] = s2[i]; s2[i] = cv[i];
      }
      eval4_silu_flat_l1_nofb(is_neutr, v, silu_r, tbl, &ex_c, &tl_c);
      if (do_l2) {
        float sq = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
        sq = warp_reduce_sum(sq);
        float inv = 0.0f;
        if (lane == 0) inv = eval_rsqrt(is_neutr, tbl, sq + eps, &ex_l, &tl_l);
        inv = __shfl(inv, 0, 32);
        v[0] *= inv; v[1] *= inv; v[2] *= inv; v[3] *= inv;
      }
      st4(m, v);
    }
  }
  if (is_neutr) {
    cta_record_telemetry<8>(ex_c, tl_c, d_ex, d_tl, CH_GDN_SILU_CONV);
    cta_record_telemetry<8>(ex_l, tl_l, d_ex, d_tl, CH_GDN_L2_RSQRT);
  }
}

__global__ __launch_bounds__(256)
void k_rdna35_gdn_conv_state_save_f16(
    const _Float16* __restrict__ qkv_in, float* __restrict__ conv_state,
    int32_t conv_dim, int32_t K, int32_t M,
    const int32_t* __restrict__ d_bp_tok_off = nullptr,
    const int32_t* __restrict__ d_bp_slot_ids = nullptr,
    size_t conv_seq_stride = 0, size_t conv_layer_off = 0) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= conv_dim) return;
  const int hist = K - 1;
  int32_t end_m = M;
  float* st_base = conv_state;
  if (d_bp_tok_off != nullptr) {
    const int bi = static_cast<int>(blockIdx.y);
    end_m = d_bp_tok_off[bi + 1];
    const int sid = d_bp_slot_ids[bi];
    st_base = conv_state + static_cast<size_t>(sid) * conv_seq_stride + conv_layer_off;
  }
  float* st_g = st_base + static_cast<size_t>(c) * hist;
  for (int k = 0; k < hist; ++k) {
    st_g[k] = static_cast<float>(qkv_in[static_cast<size_t>(end_m - hist + k) * conv_dim + c]);
  }
}

__global__ __launch_bounds__(256)
void k_rdna35_gdn_conv_state_save_i8(
    const int8_t* __restrict__ qkv_in, const _Float16* __restrict__ qkv_i8_s,
    float* __restrict__ conv_state, int32_t conv_dim, int32_t K, int32_t M) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= conv_dim) return;
  const int hist = K - 1, h = c >> 7, n_sc = conv_dim >> 7;
  float* st_g = conv_state + static_cast<size_t>(c) * hist;
  for (int k = 0; k < hist; ++k) {
    const size_t m_idx = static_cast<size_t>(M - hist + k);
    const float sc = static_cast<float>(qkv_i8_s[m_idx * n_sc + h]);
    st_g[k] = static_cast<float>(qkv_in[m_idx * conv_dim + c]) * sc;
  }
}

// Stage 6 1-Scale-Per-Row Fused GDN per-head RMSNorm + Branchless LDS Sigmoid(z) + Direct H256 FWHT+INT4 Quant!
// Grid: M, Block: 256 (8 warps = 16 H256 blocks = 32 heads = 4096 dims per CTA in 1 single pass!)
template <bool Z_F16, bool RAW_F16 = false, bool Z_I8 = false, bool RAW_I8 = false>
__global__ __launch_bounds__(256)
void k_rdna35_gdn_norm_gate_i4h_1sc_prefill(
    const void* __restrict__ gdn_raw_out,   // [M, Hv * 128] INT8 (RAW_I8), FP16 (RAW_F16), or FP32
    const void* __restrict__ z_in,          // [M, Hv * 128] INT8 (Z_I8), FP16 (Z_F16), or FP32
    const float* __restrict__ ssm_norm,     // [128]
    uint32_t* __restrict__ dst_q,           // [M, (Hv * 128) / 8]
    _Float16* __restrict__ dst_s,           // [M, Hv / 2] (replicated row scale!)
    int32_t Hv, int32_t M, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    const _Float16* __restrict__ raw_i8_s = nullptr,
    const _Float16* __restrict__ z_i8_s = nullptr) {
  __shared__ float s_am[8];
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int m    = static_cast<int>(blockIdx.x);

  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);

  float ex_z = 0.0f, tl_z = 0.0f, ex_r = 0.0f, tl_r = 0.0f;
  if (m < M) {
    const int K = Hv * 128;
    const int nblks = Hv >> 1;  // 16 for Hv=32, 24 for Hv=48
    const int l16 = lane & 15;
    const float4 nw0 = __ldg(reinterpret_cast<const float4*>(ssm_norm) + (l16 << 1));
    const float4 nw1 = __ldg(reinterpret_cast<const float4*>(ssm_norm) + (l16 << 1) + 1);

    auto proc_blk = [&](int b, float v[8]) {
      const size_t base = static_cast<size_t>(m) * K + (b << 8) + (lane << 3);
      float4 o0, o1;
      if constexpr (RAW_I8) {
        const float rsc = static_cast<float>(raw_i8_s[static_cast<size_t>(m) * (Hv << 1) + (b << 2) + (lane >> 3)]);
        union { uint2 u2; int8_t b8[8]; } rq;
        rq.u2 = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(gdn_raw_out) + base);
        o0 = make_float4(static_cast<float>(rq.b8[0]) * rsc, static_cast<float>(rq.b8[1]) * rsc,
                         static_cast<float>(rq.b8[2]) * rsc, static_cast<float>(rq.b8[3]) * rsc);
        o1 = make_float4(static_cast<float>(rq.b8[4]) * rsc, static_cast<float>(rq.b8[5]) * rsc,
                         static_cast<float>(rq.b8[6]) * rsc, static_cast<float>(rq.b8[7]) * rsc);
      } else if constexpr (RAW_F16) {
        const uint4 ou = *reinterpret_cast<const uint4*>(reinterpret_cast<const _Float16*>(gdn_raw_out) + base);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&ou.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&ou.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&ou.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&ou.w));
        o0 = make_float4(f0.x, f0.y, f1.x, f1.y);
        o1 = make_float4(f2.x, f2.y, f3.x, f3.y);
      } else {
        o0 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(gdn_raw_out) + base);
        o1 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(gdn_raw_out) + base + 4);
      }
      float z0[4], z1[4];
      if constexpr (Z_I8) {
        const float zsc = static_cast<float>(z_i8_s[static_cast<size_t>(m) * Hv + (b << 1) + (lane >> 4)]);
        union { uint2 u2; int8_t b8[8]; } zq;
        zq.u2 = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(z_in) + base);
        z0[0] = static_cast<float>(zq.b8[0]) * zsc; z0[1] = static_cast<float>(zq.b8[1]) * zsc;
        z0[2] = static_cast<float>(zq.b8[2]) * zsc; z0[3] = static_cast<float>(zq.b8[3]) * zsc;
        z1[0] = static_cast<float>(zq.b8[4]) * zsc; z1[1] = static_cast<float>(zq.b8[5]) * zsc;
        z1[2] = static_cast<float>(zq.b8[6]) * zsc; z1[3] = static_cast<float>(zq.b8[7]) * zsc;
      } else if constexpr (Z_F16) {
        const uint4 zu = *reinterpret_cast<const uint4*>(reinterpret_cast<const _Float16*>(z_in) + base);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&zu.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&zu.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&zu.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&zu.w));
        z0[0] = f0.x; z0[1] = f0.y; z0[2] = f1.x; z0[3] = f1.y;
        z1[0] = f2.x; z1[1] = f2.y; z1[2] = f3.x; z1[3] = f3.y;
      } else {
        const float4 za = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(z_in) + base);
        const float4 zb = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(z_in) + base + 4);
        z0[0] = za.x; z0[1] = za.y; z0[2] = za.z; z0[3] = za.w;
        z1[0] = zb.x; z1[1] = zb.y; z1[2] = zb.z; z1[3] = zb.w;
      }
      float sq = fmaf(o0.x, o0.x, fmaf(o0.y, o0.y, fmaf(o0.z, o0.z, fmaf(o0.w, o0.w,
                 fmaf(o1.x, o1.x, fmaf(o1.y, o1.y, fmaf(o1.z, o1.z, o1.w * o1.w)))))));
      sq += __shfl_xor(sq, 8, 16);
      sq += __shfl_xor(sq, 4, 16);
      sq += __shfl_xor(sq, 2, 16);
      sq += __shfl_xor(sq, 1, 16);
      float inv = 0.0f;
      if (l16 == 0) inv = eval_rsqrt(is_neutr, tbl, sq * (1.0f / 128.0f) + eps, &ex_r, &tl_r);
      inv = __shfl(inv, lane & 16, 32);
      eval4_sigmoid_flat_l1_nofb(is_neutr, z0, sig_r, tbl, &ex_z, &tl_z);
      eval4_sigmoid_flat_l1_nofb(is_neutr, z1, sig_r, tbl, &ex_z, &tl_z);
      v[0] = (o0.x * inv * nw0.x) * z0[0]; v[1] = (o0.y * inv * nw0.y) * z0[1];
      v[2] = (o0.z * inv * nw0.z) * z0[2]; v[3] = (o0.w * inv * nw0.w) * z0[3];
      v[4] = (o1.x * inv * nw1.x) * z1[0]; v[5] = (o1.y * inv * nw1.y) * z1[1];
      v[6] = (o1.z * inv * nw1.z) * z1[2]; v[7] = (o1.w * inv * nw1.w) * z1[3];
      rdna35_warp_fwht_256(v, lane);
    };

    float v0[8], v1[8], v2[8];
    float am = 0.0f;
    if (wid < nblks) {
      proc_blk(wid, v0);
      #pragma unroll
      for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v0[i]));
    }
    if (wid + 8 < nblks) {
      proc_blk(wid + 8, v1);
      #pragma unroll
      for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v1[i]));
    }
    if (wid + 16 < nblks) {
      proc_blk(wid + 16, v2);
      #pragma unroll
      for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v2[i]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    if (lane == 0) s_am[wid] = am;
    __syncthreads();
    float row_am = s_am[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) row_am = fmaxf(row_am, s_am[w]);
    const float sc = fmaxf((row_am * 0.85f) * (1.0f / 7.0f), 1e-8f);
    const float isc = 1.0f / sc;

    if (wid < nblks) {
      uint32_t pk = 0u;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int q = __float2int_rn(fminf(fmaxf(v0[i] * isc, -7.0f), 7.0f));
        pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
      }
      dst_q[static_cast<size_t>(m) * (K >> 3) + (wid << 5) + lane] = pk;
      if (lane == 0) dst_s[static_cast<size_t>(m) * nblks + wid] = static_cast<_Float16>(sc);
    }
    if (wid + 8 < nblks) {
      uint32_t pk = 0u;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int q = __float2int_rn(fminf(fmaxf(v1[i] * isc, -7.0f), 7.0f));
        pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
      }
      dst_q[static_cast<size_t>(m) * (K >> 3) + ((wid + 8) << 5) + lane] = pk;
      if (lane == 0) dst_s[static_cast<size_t>(m) * nblks + wid + 8] = static_cast<_Float16>(sc);
    }
    if (wid + 16 < nblks) {
      uint32_t pk = 0u;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int q = __float2int_rn(fminf(fmaxf(v2[i] * isc, -7.0f), 7.0f));
        pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
      }
      dst_q[static_cast<size_t>(m) * (K >> 3) + ((wid + 16) << 5) + lane] = pk;
      if (lane == 0) dst_s[static_cast<size_t>(m) * nblks + wid + 16] = static_cast<_Float16>(sc);
    }
  }
  if (is_neutr) {
    cta_record_telemetry<8>(ex_z, tl_z, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
    cta_record_telemetry<8>(ex_r, tl_r, d_ex, d_tl, CH_ATTN_RMS_QK);
  }
}

// Fused GDN per-head RMSNorm + Branchless LDS Sigmoid(z) + Direct H256 FWHT+INT4 Quant into d_fp16_x!
// Grid: dim3(Hv / 2, (M + 7) / 8), 256 thr -> 1 warp = 2 heads (256 elems = 1 H256 block), 8 tokens/CTA!
// Eliminates d_gdn_out FP32 write (192 MiB) + k_rdna35_quant_act_to_i4h read (192 MiB)!
template <bool Z_F16>
__global__ __launch_bounds__(256)
void k_rdna35_gdn_norm_gate_i4h_prefill(
    const float* __restrict__ gdn_raw_out,  // [M, Hv * 128]
    const void* __restrict__ z_in,          // [M, Hv * 128] FP16 or FP32
    const float* __restrict__ ssm_norm,     // [128]
    uint32_t* __restrict__ dst_q,           // [M, (Hv * 128) / 8]
    _Float16* __restrict__ dst_s,           // [M, Hv / 2]
    int32_t Hv, int32_t M, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  __shared__ __align__(16) FastOrBlSmemSplineBuf s_sig;
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;   // 0..7 -> 8 tokens/CTA
  const int lane = tid & 31;   // 0..15 -> head 2*b; 16..31 -> head 2*b + 1 (8 elems/lane!)
  const int b    = static_cast<int>(blockIdx.x);
  const int m    = static_cast<int>(blockIdx.y) * 8 + wid;

  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
  if (is_neutr) {
    load_fast_or_bl_smem_spline(sig_r, &s_sig, tbl, tid, 256);
    __syncthreads();
  }

  float ex_z = 0.0f, tl_z = 0.0f, ex_r = 0.0f, tl_r = 0.0f;
  if (m < M) {
    const int K = Hv * 128;
    const int nblks = Hv >> 1;
    const int l16 = lane & 15;
    const size_t base = static_cast<size_t>(m) * K + (b << 8) + (lane << 3);
    const float4 o0 = *reinterpret_cast<const float4*>(gdn_raw_out + base);
    const float4 o1 = *reinterpret_cast<const float4*>(gdn_raw_out + base + 4);
    const float4 nw0 = __ldg(reinterpret_cast<const float4*>(ssm_norm) + (l16 << 1));
    const float4 nw1 = __ldg(reinterpret_cast<const float4*>(ssm_norm) + (l16 << 1) + 1);
    float z0[4], z1[4];
    if constexpr (Z_F16) {
      const uint4 zu = *reinterpret_cast<const uint4*>(reinterpret_cast<const _Float16*>(z_in) + base);
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&zu.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&zu.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&zu.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&zu.w));
      z0[0] = f0.x; z0[1] = f0.y; z0[2] = f1.x; z0[3] = f1.y;
      z1[0] = f2.x; z1[1] = f2.y; z1[2] = f3.x; z1[3] = f3.y;
    } else {
      const float4 za = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(z_in) + base);
      const float4 zb = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(z_in) + base + 4);
      z0[0] = za.x; z0[1] = za.y; z0[2] = za.z; z0[3] = za.w;
      z1[0] = zb.x; z1[1] = zb.y; z1[2] = zb.z; z1[3] = zb.w;
    }
    // Simultaneous half-warp RMS reduction for head 2*b (lanes 0..15) and head 2*b+1 (lanes 16..31)!
    float sq = fmaf(o0.x, o0.x, fmaf(o0.y, o0.y, fmaf(o0.z, o0.z, fmaf(o0.w, o0.w,
               fmaf(o1.x, o1.x, fmaf(o1.y, o1.y, fmaf(o1.z, o1.z, o1.w * o1.w)))))));
    sq += __shfl_xor(sq, 8, 16);
    sq += __shfl_xor(sq, 4, 16);
    sq += __shfl_xor(sq, 2, 16);
    sq += __shfl_xor(sq, 1, 16);
    float inv = 0.0f;
    if (l16 == 0) inv = eval_rsqrt(is_neutr, tbl, sq * (1.0f / 128.0f) + eps, &ex_r, &tl_r);
    inv = __shfl(inv, lane & 16, 32);

    eval4_sigmoid_bl_smem(is_neutr, z0, sig_r, &s_sig, tbl, &ex_z, &tl_z);
    eval4_sigmoid_bl_smem(is_neutr, z1, sig_r, &s_sig, tbl, &ex_z, &tl_z);
    float v[8] = {
      (o0.x * inv * nw0.x) * z0[0], (o0.y * inv * nw0.y) * z0[1],
      (o0.z * inv * nw0.z) * z0[2], (o0.w * inv * nw0.w) * z0[3],
      (o1.x * inv * nw1.x) * z1[0], (o1.y * inv * nw1.y) * z1[1],
      (o1.z * inv * nw1.z) * z1[2], (o1.w * inv * nw1.w) * z1[3]
    };
    rdna35_warp_fwht_256(v, lane);
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    const float sc = fmaxf((am * 0.85f) * (1.0f / 7.0f), 1e-8f);
    const float isc = 1.0f / sc;
    uint32_t pk = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
      pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    dst_q[static_cast<size_t>(m) * (K >> 3) + (b << 5) + lane] = pk;
    if (lane == 0) dst_s[static_cast<size_t>(m) * nblks + b] = static_cast<_Float16>(sc);
  }
  if (is_neutr) {
    cta_record_telemetry<8>(ex_z, tl_z, d_ex, d_tl, CH_GDN_SIG_BETA_Z);
    cta_record_telemetry<8>(ex_r, tl_r, d_ex, d_tl, CH_ATTN_RMS_QK);
  }
}

// =============================================================================
// 7. RDNA 3.5 Ultra-Fast I4_H Hyper-Connections (HC-Down BN=64 3WG + HC-Up 2WG + 320-Thr Fused Combine)
// =============================================================================

// Stage 6 Wave 4 Turbo 3-WG/CU HC-Down BN=64 BM=256 (2x4 warps -> 8 WMMAs/kw, 20.5 KiB LDS, VGPR=127, OCC=10!)
__global__ __launch_bounds__(256, 3)
void k_rdna35_hc_down_i4h_bm256(
    const uint8_t* __restrict__ w_ptr, int32_t N, int32_t K, int32_t rb,
    const uint32_t* __restrict__ x_q, const _Float16* __restrict__ x_s,
    int32_t M, _Float16* __restrict__ y_out, float scale) {
  constexpr int BN = 64, BM = 256, K_STR = 16, NW = 8;
  __shared__ __align__(16) union {
    struct {
      uint32_t sW[BN][K_STR];   //  4,096 B
      uint32_t sX[BM][K_STR];   // 16,384 B -> 20,480 B <= 21.8 KiB (3 WGs/CU!)
    } mma;
    _Float16 sOutH[64][72];     //  9,216 B
  } smem;

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid & 1;       // 0..1 -> 2 x 32 = 64 cols
  const int wm = wid >> 1;      // 0..3 -> 4 x 64 = 256 rows
  const int rl = lane & 15, par = lane >> 4;
  const int n0 = static_cast<int>(blockIdx.x) * BN;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int sc_off = i4h_scale_off(K);
  const int k_u4_x = K >> 5;
  const int n_blks = K >> 8;
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const int sw_mask = ((rl & 3) << 2) ^ ((rl & 4) >> 1);

  rdna35_i32x8 ic[2][4];
  #pragma unroll
  for (int ni = 0; ni < 2; ++ni)
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) ic[ni][mi] = {};

  const int ntiles = K >> 7;
  #pragma unroll 1
  for (int t = 0; t < ntiles; ++t) {
    const int ku4 = t << 2;
    {
      const int r = tid >> 2, c4 = tid & 3, col = (c4 ^ (r & 3)) << 2;
      const int gn = n0 + r;
      uint4 vw = (gn < N) ? *reinterpret_cast<const uint4*>(w_ptr + static_cast<size_t>(gn) * rb + ((ku4 + c4) << 4))
                          : make_uint4(0u, 0u, 0u, 0u);
      if (r & 4) { const uint32_t a = vw.x, b = vw.y; vw.x = vw.z; vw.y = vw.w; vw.z = a; vw.w = b; }
      *reinterpret_cast<uint4*>(&smem.mma.sW[r][col]) = vw;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * 256;
      const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
      const int gm = m0 + r;
      uint4 vx = (gm < M) ? X4[static_cast<size_t>(gm) * k_u4_x + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
      if (r & 4) { const uint32_t a = vx.x, b = vx.y; vx.x = vx.z; vx.y = vx.w; vx.z = a; vx.w = b; }
      *reinterpret_cast<uint4*>(&smem.mma.sX[r][col]) = vx;
    }
    __syncthreads();
    #pragma unroll
    for (int kw = 0; kw < NW; ++kw) {
      const int kc = (kw << 1) ^ sw_mask;
      const rdna35_i32x2 va0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 2 + 0) * 16 + rl][kc]);
      const rdna35_i32x2 va1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 2 + 1) * 16 + rl][kc]);
      const rdna35_i32x2 vb0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 4 + 0) * 16 + rl][kc]);
      const rdna35_i32x2 vb1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 4 + 1) * 16 + rl][kc]);
      const rdna35_i32x2 vb2 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 4 + 2) * 16 + rl][kc]);
      const rdna35_i32x2 vb3 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 4 + 3) * 16 + rl][kc]);
      ic[0][0] = rdna35_wmma_iu4(va0, vb0, ic[0][0]); ic[1][0] = rdna35_wmma_iu4(va1, vb0, ic[1][0]);
      ic[0][1] = rdna35_wmma_iu4(va0, vb1, ic[0][1]); ic[1][1] = rdna35_wmma_iu4(va1, vb1, ic[1][1]);
      ic[0][2] = rdna35_wmma_iu4(va0, vb2, ic[0][2]); ic[1][2] = rdna35_wmma_iu4(va1, vb2, ic[1][2]);
      ic[0][3] = rdna35_wmma_iu4(va0, vb3, ic[0][3]); ic[1][3] = rdna35_wmma_iu4(va1, vb3, ic[1][3]);
    }
    __syncthreads();
  }

  float sw0[8], sw1[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int g0 = n0 + (wn * 2 + 0) * 16 + j * 2 + par;
    const int g1 = n0 + (wn * 2 + 1) * 16 + j * 2 + par;
    sw0[j] = (g0 < N) ? (static_cast<float>(reinterpret_cast<const _Float16*>(w_ptr + static_cast<size_t>(g0) * rb + sc_off)[0]) * scale) : 0.0f;
    sw1[j] = (g1 < N) ? (static_cast<float>(reinterpret_cast<const _Float16*>(w_ptr + static_cast<size_t>(g1) * rb + sc_off)[0]) * scale) : 0.0f;
  }
  #pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi > 0) __syncthreads();
    const int gm_l = m0 + (wm * 4 + mi) * 16 + rl;
    const float sx = (gm_l < M) ? static_cast<float>(x_s[static_cast<size_t>(gm_l) * n_blks]) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float v0 = static_cast<float>(ic[0][mi][j]) * (sx * sw0[j]);
      const float v1 = static_cast<float>(ic[1][mi][j]) * (sx * sw1[j]);
      smem.sOutH[wm * 16 + rl][(wn * 2 + 0) * 16 + j * 2 + par] = static_cast<_Float16>(fminf(fmaxf(v0, -65000.0f), 65000.0f));
      smem.sOutH[wm * 16 + rl][(wn * 2 + 1) * 16 + j * 2 + par] = static_cast<_Float16>(fminf(fmaxf(v1, -65000.0f), 65000.0f));
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 256;
      const int r_loc = idx >> 3, c8 = (idx & 7) << 3;
      const int w_id = r_loc >> 4, r_in = r_loc & 15;
      const int gm = m0 + (w_id * 4 + mi) * 16 + r_in;
      if (gm < M && n0 + c8 + 7 < N) {
        *reinterpret_cast<uint4*>(y_out + static_cast<size_t>(gm) * N + n0 + c8) =
            *reinterpret_cast<const uint4*>(&smem.sOutH[r_loc][c8]);
      }
    }
  }
}

// Stage 6 Wave 6 / Wave 9F: Fast 320-Thread BN=320 BM=32 HC-Down + Optional 4-Row Inject + NeuTR SiLU + H64 1-Scale Quant!
// 256 CTAs @ M=8192 (0 tail wave imbalance!), VGPR<=112, PRIV=0 B, 2 WGs/CU!
// Grid: (M + 31) / 32, Block: 320 (requires N == 320, K % 128 == 0)
__global__ __launch_bounds__(320, 2)
void k_rdna35_hc_down_silu_quant_320(
    const uint8_t* __restrict__ w_ptr, int32_t K, int32_t rb,
    const uint32_t* __restrict__ x_q, const _Float16* __restrict__ x_s,
    int32_t M, uint32_t* __restrict__ lo_q, _Float16* __restrict__ lo_s, float scale,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    const uint8_t* __restrict__ w_inj_i4h = nullptr, float* __restrict__ inj_dst = nullptr) {
  constexpr int BN = 320, BM = 32, K_STR = 16, NW = 8;
  __shared__ __align__(16) union {
    struct {
      uint32_t sW[BN][K_STR];     // 20,480 B
      uint32_t sW_inj[16][K_STR]; //  1,024 B (optional 4 inject rows padded to 16 -> 0 extra xn_q DRAM!)
      uint32_t sX[BM][K_STR];     //  2,048 B -> 23,552 B <= 32 KiB (2 WGs/CU!)
    } mma;
    float sOutF[16][320];         // 20,480 B (16 tokens x 320 cols FP32 -> exact match for H64 FWHT!)
  } smem;
  __shared__ float s_am[2][5];        //     40 B (2 tokens x 5 H64 warps max reduction!)
  __shared__ int32_t s_inj[4][32][4]; //  2,048 B -> balanced wn=0..3 inject reduction (4x less stall!)

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1;      // 0..4 (5 warps x 64 cols = 320!)
  const int wm = wid & 1;       // 0..1 (2 warps x 16 rows = 32!)
  const int rl = lane & 15, par = lane >> 4;
  const int m0 = static_cast<int>(blockIdx.x) * BM;
  const int sc_off = i4h_scale_off(K);
  const int k_u4_x = K >> 5;
  const int n_blks = ((K & 255) == 0) ? (K >> 8) : (K >> 7);
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const int sw_mask = ((rl & 3) << 2) ^ ((rl & 4) >> 1);
  const int ntiles = K >> 7;

  const bool do_inj = (w_inj_i4h != nullptr && inj_dst != nullptr);
  if (do_inj && tid < 64 && tid >= 16) {
    const int r = tid >> 2, c4 = tid & 3, col = (c4 ^ (r & 3)) << 2;
    *reinterpret_cast<uint4*>(&smem.mma.sW_inj[r][col]) = make_uint4(0u, 0u, 0u, 0u);
  }
  rdna35_i32x8 ic0 = {}, ic1 = {}, ic2 = {}, ic3 = {}, ic_inj = {};
  auto load_reg = [&](int t, uint4 wv[4], uint4& xv, uint4& iv) {
    const int ku4 = t << 2;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * 320, r = idx >> 2, c4 = idx & 3;
      wv[i] = *reinterpret_cast<const uint4*>(w_ptr + static_cast<size_t>(r) * rb + ((ku4 + c4) << 4));
    }
    if (tid < BM * 4) {
      const int r = tid >> 2, c4 = tid & 3, gm = m0 + r;
      xv = (gm < M) ? X4[static_cast<size_t>(gm) * k_u4_x + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
    }
    if (do_inj && tid < 16) {
      const int r = tid >> 2, c4 = tid & 3;
      iv = *reinterpret_cast<const uint4*>(w_inj_i4h + static_cast<size_t>(r) * rb + ((ku4 + c4) << 4));
    }
  };
  auto store_lds = [&](const uint4 wv[4], uint4 xv, uint4 iv) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * 320, r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
      uint4 vw = wv[i];
      if (r & 4) { const uint32_t a = vw.x, b = vw.y; vw.x = vw.z; vw.y = vw.w; vw.z = a; vw.w = b; }
      *reinterpret_cast<uint4*>(&smem.mma.sW[r][col]) = vw;
    }
    if (tid < BM * 4) {
      const int r = tid >> 2, c4 = tid & 3, col = (c4 ^ (r & 3)) << 2;
      if (r & 4) { const uint32_t a = xv.x, b = xv.y; xv.x = xv.z; xv.y = xv.w; xv.z = a; xv.w = b; }
      *reinterpret_cast<uint4*>(&smem.mma.sX[r][col]) = xv;
    }
    if (do_inj && tid < 16) {
      const int r = tid >> 2, c4 = tid & 3, col = (c4 ^ (r & 3)) << 2;
      if (r & 4) { const uint32_t a = iv.x, b = iv.y; iv.x = iv.z; iv.y = iv.w; iv.z = a; iv.w = b; }
      *reinterpret_cast<uint4*>(&smem.mma.sW_inj[r][col]) = iv;
    }
  };

  if (ntiles > 0) {
    uint4 wv[4], xv = make_uint4(0u, 0u, 0u, 0u), iv = make_uint4(0u, 0u, 0u, 0u);
    load_reg(0, wv, xv, iv);
    store_lds(wv, xv, iv);
    __syncthreads();
    #pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      if (t + 1 < ntiles) load_reg(t + 1, wv, xv, iv);
      #pragma unroll 1
      for (int kw = 0; kw < NW; ++kw) {
        const int kc = (kw << 1) ^ sw_mask;
        const rdna35_i32x2 va0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 4 + 0) * 16 + rl][kc]);
        const rdna35_i32x2 va1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 4 + 1) * 16 + rl][kc]);
        const rdna35_i32x2 va2 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 4 + 2) * 16 + rl][kc]);
        const rdna35_i32x2 va3 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 4 + 3) * 16 + rl][kc]);
        const rdna35_i32x2 vb  = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[wm * 16 + rl][kc]);
        ic0 = rdna35_wmma_iu4(va0, vb, ic0);
        ic1 = rdna35_wmma_iu4(va1, vb, ic1);
        ic2 = rdna35_wmma_iu4(va2, vb, ic2);
        ic3 = rdna35_wmma_iu4(va3, vb, ic3);
      }
      if (do_inj && wn < 4) {
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
          const int kc = ((wn * 2 + ki) << 1) ^ sw_mask;
          const rdna35_i32x2 vai = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW_inj[rl][kc]);
          const rdna35_i32x2 vbi = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[wm * 16 + rl][kc]);
          ic_inj = rdna35_wmma_iu4(vai, vbi, ic_inj);
        }
      }
      if (t + 1 < ntiles) {
        __syncthreads();
        store_lds(wv, xv, iv);
        __syncthreads();
      }
    }
    if (do_inj && wn < 4) {
      #pragma unroll
      for (int j = 0; j < 2; ++j) s_inj[wn][wm * 16 + rl][j * 2 + par] = ic_inj[j];
    }
    __syncthreads();
  }

  float sw0[8], sw1[8], sw2[8], sw3[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int c0 = (wn * 4 + 0) * 16 + j * 2 + par;
    const int c1 = (wn * 4 + 1) * 16 + j * 2 + par;
    const int c2 = (wn * 4 + 2) * 16 + j * 2 + par;
    const int c3 = (wn * 4 + 3) * 16 + j * 2 + par;
    sw0[j] = static_cast<float>(reinterpret_cast<const _Float16*>(w_ptr + static_cast<size_t>(c0) * rb + sc_off)[0]) * scale;
    sw1[j] = static_cast<float>(reinterpret_cast<const _Float16*>(w_ptr + static_cast<size_t>(c1) * rb + sc_off)[0]) * scale;
    sw2[j] = static_cast<float>(reinterpret_cast<const _Float16*>(w_ptr + static_cast<size_t>(c2) * rb + sc_off)[0]) * scale;
    sw3[j] = static_cast<float>(reinterpret_cast<const _Float16*>(w_ptr + static_cast<size_t>(c3) * rb + sc_off)[0]) * scale;
  }
  const int gm_l = m0 + wm * 16 + rl;
  const float sx = (gm_l < M) ? static_cast<float>(x_s[static_cast<size_t>(gm_l) * n_blks]) : 0.0f;
  if (do_inj && wn == 0 && gm_l < M) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int col = j * 2 + par;
      const int32_t sum_i = s_inj[0][wm * 16 + rl][col] + s_inj[1][wm * 16 + rl][col] +
                            s_inj[2][wm * 16 + rl][col] + s_inj[3][wm * 16 + rl][col];
      const float swi = static_cast<float>(reinterpret_cast<const _Float16*>(w_inj_i4h + static_cast<size_t>(col) * rb + sc_off)[0]) * scale;
      inj_dst[static_cast<size_t>(gm_l) * 4 + col] = static_cast<float>(sum_i) * (sx * swi);
    }
  }
  const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
  float ex = 0.0f, tl = 0.0f;

  // Fused NeuTR SiLU + H64 FWHT + 1-scale-per-row INT4 quant (2 halves of 16 tokens; 10 warps = 2 tokens x 5 H64 blocks!)
  const int tok_slot = (wid >= 5) ? 1 : 0;
  const int blk_h64  = wid - tok_slot * 5; // 0..4 -> 5 x 64 = 320 cols!
  #pragma unroll 1
  for (int wh = 0; wh < 2; ++wh) {
    if (wh > 0) __syncthreads();
    if (wm == wh) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        smem.sOutF[rl][(wn * 4 + 0) * 16 + j * 2 + par] = static_cast<float>(ic0[j]) * (sx * sw0[j]);
        smem.sOutF[rl][(wn * 4 + 1) * 16 + j * 2 + par] = static_cast<float>(ic1[j]) * (sx * sw1[j]);
        smem.sOutF[rl][(wn * 4 + 2) * 16 + j * 2 + par] = static_cast<float>(ic2[j]) * (sx * sw2[j]);
        smem.sOutF[rl][(wn * 4 + 3) * 16 + j * 2 + par] = static_cast<float>(ic3[j]) * (sx * sw3[j]);
      }
    }
    __syncthreads();
    #pragma unroll 1
    for (int t2 = 0; t2 < 16; t2 += 2) {
      const int r_loc = t2 + tok_slot;
      const int gm = m0 + wh * 16 + r_loc;
      float v[2] = {0.0f, 0.0f};
      float am = 0.0f;
      if (gm < M) {
        const float x0 = smem.sOutF[r_loc][(blk_h64 << 6) + (lane << 1) + 0];
        const float x1 = smem.sOutF[r_loc][(blk_h64 << 6) + (lane << 1) + 1];
        v[0] = eval1_silu_bl_l1_nofb(is_neutr, x0, silu_r, tbl, &ex, &tl);
        v[1] = eval1_silu_bl_l1_nofb(is_neutr, x1, silu_r, tbl, &ex, &tl);
        rdna35_warp_fwht_64(v, lane);
        am = fmaxf(fabsf(v[0]), fabsf(v[1]));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
      }
      if (lane == 0) s_am[tok_slot][blk_h64] = am;
      __syncthreads();
      if (gm < M) {
        float row_am = s_am[tok_slot][0];
        #pragma unroll
        for (int b = 1; b < 5; ++b) row_am = fmaxf(row_am, s_am[tok_slot][b]);
        const float sc = fmaxf((row_am * 0.90f) * (1.0f / 7.0f), 1e-8f);
        const float isc = 1.0f / sc;
        const int q0 = __float2int_rn(fminf(fmaxf(v[0] * isc, -7.0f), 7.0f));
        const int q1 = __float2int_rn(fminf(fmaxf(v[1] * isc, -7.0f), 7.0f));
        const uint32_t p8 = (static_cast<uint32_t>(q0) & 0xFu) | ((static_cast<uint32_t>(q1) & 0xFu) << 4);
        const uint32_t p16 = p8 | (__shfl_xor(p8, 1, 32) << 8);
        const uint32_t p32 = p16 | (__shfl_xor(p16, 2, 32) << 16);
        if ((lane & 3) == 0) lo_q[static_cast<size_t>(gm) * 40 + (blk_h64 << 3) + (lane >> 2)] = p32;
        if (blk_h64 == 0 && lane == 0) lo_s[gm] = static_cast<_Float16>(sc);
      }
      if (t2 + 2 < 16) __syncthreads();
    }
  }
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_HC_SILU);
}

// Wave 11.2: 256-Thread (4x2 Warps) BN=320 BM=64 (RN=5, RM=2) HC-Down + Optional 4-Row Inject + NeuTR SiLU + H64 1-Scale Quant!
// 128 CTAs @ M=8192 (2x less w_down DRAM!), 10 WMMAs/kw (2.5x vb reuse!), balanced 4 waves/SIMD, 26.88 KiB LDS (2 WGs/CU),
// and ONLY 7 epilogue barriers total (vs 64 per 64 tokens in BM=32!) with 1 warp owning 1 full 320-col token in registers!
// Grid: (M + 63) / 64, Block: 256 (requires N == 320, K % 128 == 0)
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)))
#else
__global__ __launch_bounds__(256, 2)
#endif
void k_rdna35_hc_down_silu_quant_320_bm64(
    const uint8_t* __restrict__ w_ptr, int32_t K, int32_t rb,
    const uint32_t* __restrict__ x_q, const _Float16* __restrict__ x_s,
    int32_t M, uint32_t* __restrict__ lo_q, _Float16* __restrict__ lo_s, float scale,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    const uint8_t* __restrict__ w_inj_i4h = nullptr, float* __restrict__ inj_dst = nullptr) {
  constexpr int BN = 320, BM = 64, K_STR = 16, NW = 8;
  __shared__ __align__(16) union {
    struct {
      uint32_t sW[BN][K_STR];     // 20,480 B
      uint32_t sW_inj[16][K_STR]; //  1,024 B
      uint32_t sX[BM][K_STR];     //  4,096 B -> 25,600 B
    } mma;
    int32_t s_inj[4][BM][4];      //  4,096 B (live only between mma loop & epilogue!)
    float   sOutF[16][320];       // 20,480 B (16 tokens x 320 cols FP32)
  } smem;
  __shared__ float sSw[BN];       //  1,280 B -> total 26,880 B <= 32,768 B (2 WGs/CU!)

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1;        // 0..3 (4 warps x 80 cols = 320!)
  const int wm = wid & 1;         // 0..1 (2 warps x 32 rows = 64!)
  const int rl = lane & 15, par = lane >> 4;
  const int m0 = static_cast<int>(blockIdx.x) * BM;
  const int sc_off = i4h_scale_off(K);
  const int k_u4_x = K >> 5;
  const int n_blks = ((K & 255) == 0) ? (K >> 8) : (K >> 7);
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const int sw_mask = ((rl & 3) << 2) ^ ((rl & 4) >> 1);
  const int ntiles = K >> 7;

  const bool do_inj = (w_inj_i4h != nullptr && inj_dst != nullptr);
  if (do_inj && tid < 64 && tid >= 16) {
    const int r = tid >> 2, c4 = tid & 3, col = (c4 ^ (r & 3)) << 2;
    *reinterpret_cast<uint4*>(&smem.mma.sW_inj[r][col]) = make_uint4(0u, 0u, 0u, 0u);
  }
  // Load 320 weight scales once into LDS (0 VGPR cost across epilogue!)
  {
    const float sc0 = static_cast<float>(reinterpret_cast<const _Float16*>(w_ptr + static_cast<size_t>(tid) * rb + sc_off)[0]) * scale;
    sSw[tid] = sc0;
    if (tid < 64) {
      const int c = 256 + tid;
      sSw[c] = static_cast<float>(reinterpret_cast<const _Float16*>(w_ptr + static_cast<size_t>(c) * rb + sc_off)[0]) * scale;
    }
  }

  rdna35_i32x8 ic0_0 = {}, ic1_0 = {}, ic2_0 = {}, ic3_0 = {}, ic4_0 = {};
  rdna35_i32x8 ic0_1 = {}, ic1_1 = {}, ic2_1 = {}, ic3_1 = {}, ic4_1 = {};
  rdna35_i32x8 ij0 = {}, ij1 = {};

  auto load_reg = [&](int t, uint4& wv0, uint4& wv1, uint4& wv2, uint4& wv3, uint4& wv4, uint4& xv, uint4& iv) {
    const int ku4 = t << 2;
    { const int idx = tid +   0, r = idx >> 2, c4 = idx & 3; wv0 = *reinterpret_cast<const uint4*>(w_ptr + static_cast<size_t>(r) * rb + ((ku4 + c4) << 4)); }
    { const int idx = tid + 256, r = idx >> 2, c4 = idx & 3; wv1 = *reinterpret_cast<const uint4*>(w_ptr + static_cast<size_t>(r) * rb + ((ku4 + c4) << 4)); }
    { const int idx = tid + 512, r = idx >> 2, c4 = idx & 3; wv2 = *reinterpret_cast<const uint4*>(w_ptr + static_cast<size_t>(r) * rb + ((ku4 + c4) << 4)); }
    { const int idx = tid + 768, r = idx >> 2, c4 = idx & 3; wv3 = *reinterpret_cast<const uint4*>(w_ptr + static_cast<size_t>(r) * rb + ((ku4 + c4) << 4)); }
    { const int idx = tid +1024, r = idx >> 2, c4 = idx & 3; wv4 = *reinterpret_cast<const uint4*>(w_ptr + static_cast<size_t>(r) * rb + ((ku4 + c4) << 4)); }
    {
      const int r = tid >> 2, c4 = tid & 3, gm = m0 + r;
      xv = (gm < M) ? X4[static_cast<size_t>(gm) * k_u4_x + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
    }
    if (do_inj && tid < 16) {
      const int r = tid >> 2, c4 = tid & 3;
      iv = *reinterpret_cast<const uint4*>(w_inj_i4h + static_cast<size_t>(r) * rb + ((ku4 + c4) << 4));
    }
  };
  auto store_w_one = [&](int base_idx, uint4 vw) {
    const int idx = tid + base_idx, r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
    if (r & 4) { const uint32_t a = vw.x, b = vw.y; vw.x = vw.z; vw.y = vw.w; vw.z = a; vw.w = b; }
    *reinterpret_cast<uint4*>(&smem.mma.sW[r][col]) = vw;
  };
  auto store_lds = [&](uint4 wv0, uint4 wv1, uint4 wv2, uint4 wv3, uint4 wv4, uint4 xv, uint4 iv) {
    store_w_one(   0, wv0);
    store_w_one( 256, wv1);
    store_w_one( 512, wv2);
    store_w_one( 768, wv3);
    store_w_one(1024, wv4);
    {
      const int r = tid >> 2, c4 = tid & 3, col = (c4 ^ (r & 3)) << 2;
      if (r & 4) { const uint32_t a = xv.x, b = xv.y; xv.x = xv.z; xv.y = xv.w; xv.z = a; xv.w = b; }
      *reinterpret_cast<uint4*>(&smem.mma.sX[r][col]) = xv;
    }
    if (do_inj && tid < 16) {
      const int r = tid >> 2, c4 = tid & 3, col = (c4 ^ (r & 3)) << 2;
      if (r & 4) { const uint32_t a = iv.x, b = iv.y; iv.x = iv.z; iv.y = iv.w; iv.z = a; iv.w = b; }
      *reinterpret_cast<uint4*>(&smem.mma.sW_inj[r][col]) = iv;
    }
  };

  if (ntiles > 0) {
    uint4 wv0, wv1, wv2, wv3, wv4, xv = make_uint4(0u, 0u, 0u, 0u), iv = make_uint4(0u, 0u, 0u, 0u);
    load_reg(0, wv0, wv1, wv2, wv3, wv4, xv, iv);
    store_lds(wv0, wv1, wv2, wv3, wv4, xv, iv);
    __syncthreads();
    #pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      if (t + 1 < ntiles) load_reg(t + 1, wv0, wv1, wv2, wv3, wv4, xv, iv);
      #pragma unroll 1
      for (int kw = 0; kw < NW; ++kw) {
        const int kc = (kw << 1) ^ sw_mask;
        const rdna35_i32x2 vb0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 2 + 0) * 16 + rl][kc]);
        const rdna35_i32x2 vb1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 2 + 1) * 16 + rl][kc]);
        const rdna35_i32x2 va0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 5 + 0) * 16 + rl][kc]);
        ic0_0 = rdna35_wmma_iu4(va0, vb0, ic0_0); ic0_1 = rdna35_wmma_iu4(va0, vb1, ic0_1);
        const rdna35_i32x2 va1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 5 + 1) * 16 + rl][kc]);
        ic1_0 = rdna35_wmma_iu4(va1, vb0, ic1_0); ic1_1 = rdna35_wmma_iu4(va1, vb1, ic1_1);
        const rdna35_i32x2 va2 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 5 + 2) * 16 + rl][kc]);
        ic2_0 = rdna35_wmma_iu4(va2, vb0, ic2_0); ic2_1 = rdna35_wmma_iu4(va2, vb1, ic2_1);
        const rdna35_i32x2 va3 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 5 + 3) * 16 + rl][kc]);
        ic3_0 = rdna35_wmma_iu4(va3, vb0, ic3_0); ic3_1 = rdna35_wmma_iu4(va3, vb1, ic3_1);
        const rdna35_i32x2 va4 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 5 + 4) * 16 + rl][kc]);
        ic4_0 = rdna35_wmma_iu4(va4, vb0, ic4_0); ic4_1 = rdna35_wmma_iu4(va4, vb1, ic4_1);
      }
      if (do_inj) {
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
          const int kc = ((wn * 2 + ki) << 1) ^ sw_mask;
          const rdna35_i32x2 vai  = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW_inj[rl][kc]);
          const rdna35_i32x2 vbi0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 2 + 0) * 16 + rl][kc]);
          const rdna35_i32x2 vbi1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 2 + 1) * 16 + rl][kc]);
          ij0 = rdna35_wmma_iu4(vai, vbi0, ij0);
          ij1 = rdna35_wmma_iu4(vai, vbi1, ij1);
        }
      }
      if (t + 1 < ntiles) {
        __syncthreads();
        store_lds(wv0, wv1, wv2, wv3, wv4, xv, iv);
        __syncthreads();
      }
    }
    __syncthreads();
  }

  const int gm0 = m0 + (wm * 2 + 0) * 16 + rl;
  const int gm1 = m0 + (wm * 2 + 1) * 16 + rl;
  const float sx0 = (gm0 < M) ? static_cast<float>(x_s[static_cast<size_t>(gm0) * n_blks]) : 0.0f;
  const float sx1 = (gm1 < M) ? static_cast<float>(x_s[static_cast<size_t>(gm1) * n_blks]) : 0.0f;

  if (do_inj) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      smem.s_inj[wn][(wm * 2 + 0) * 16 + rl][j * 2 + par] = ij0[j];
      smem.s_inj[wn][(wm * 2 + 1) * 16 + rl][j * 2 + par] = ij1[j];
    }
    __syncthreads();
    if (wn == 0) {
      #pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int col = j * 2 + par;
        const float swi = static_cast<float>(reinterpret_cast<const _Float16*>(w_inj_i4h + static_cast<size_t>(col) * rb + sc_off)[0]) * scale;
        if (gm0 < M) {
          const int32_t s0 = smem.s_inj[0][(wm * 2 + 0) * 16 + rl][col] + smem.s_inj[1][(wm * 2 + 0) * 16 + rl][col] +
                             smem.s_inj[2][(wm * 2 + 0) * 16 + rl][col] + smem.s_inj[3][(wm * 2 + 0) * 16 + rl][col];
          inj_dst[static_cast<size_t>(gm0) * 4 + col] = static_cast<float>(s0) * (sx0 * swi);
        }
        if (gm1 < M) {
          const int32_t s1 = smem.s_inj[0][(wm * 2 + 1) * 16 + rl][col] + smem.s_inj[1][(wm * 2 + 1) * 16 + rl][col] +
                             smem.s_inj[2][(wm * 2 + 1) * 16 + rl][col] + smem.s_inj[3][(wm * 2 + 1) * 16 + rl][col];
          inj_dst[static_cast<size_t>(gm1) * 4 + col] = static_cast<float>(s1) * (sx1 * swi);
        }
      }
    }
    __syncthreads();
  }

  const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
  float ex = 0.0f, tl = 0.0f;

  // Epilogue: 4 halves of 16 tokens; named SSA accumulators -> 0 B scratch spill, ZERO s_am barriers!
  auto emit_half = [&](int wh, int tgt_wm, float sx,
                       rdna35_i32x8 c0, rdna35_i32x8 c1, rdna35_i32x8 c2, rdna35_i32x8 c3, rdna35_i32x8 c4) {
    if (wh > 0) __syncthreads();
    if (wm == tgt_wm) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int pcol = j * 2 + par;
        const int col0 = (wn * 5 + 0) * 16 + pcol; smem.sOutF[rl][col0] = static_cast<float>(c0[j]) * (sx * sSw[col0]);
        const int col1 = (wn * 5 + 1) * 16 + pcol; smem.sOutF[rl][col1] = static_cast<float>(c1[j]) * (sx * sSw[col1]);
        const int col2 = (wn * 5 + 2) * 16 + pcol; smem.sOutF[rl][col2] = static_cast<float>(c2[j]) * (sx * sSw[col2]);
        const int col3 = (wn * 5 + 3) * 16 + pcol; smem.sOutF[rl][col3] = static_cast<float>(c3[j]) * (sx * sSw[col3]);
        const int col4 = (wn * 5 + 4) * 16 + pcol; smem.sOutF[rl][col4] = static_cast<float>(c4[j]) * (sx * sSw[col4]);
      }
    }
    __syncthreads();
    #pragma unroll 1
    for (int tp = 0; tp < 2; ++tp) {
      const int r_loc = tp * 8 + wid;
      const int gm = m0 + wh * 16 + r_loc;
      if (gm < M) {
        float v8[8];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
          v8[b * 2 + 0] = smem.sOutF[r_loc][(b << 6) + (lane << 1) + 0];
          v8[b * 2 + 1] = smem.sOutF[r_loc][(b << 6) + (lane << 1) + 1];
        }
        float v4[4] = {
          smem.sOutF[r_loc][(4 << 6) + (lane << 1) + 0],
          smem.sOutF[r_loc][(4 << 6) + (lane << 1) + 1],
          0.0f, 0.0f
        };
        eval8_silu_flat_l1_nofb(is_neutr, v8, silu_r, tbl, &ex, &tl);
        eval4_silu_flat_l1_nofb(is_neutr, v4, silu_r, tbl, &ex, &tl);
        float b0[2] = {v8[0], v8[1]}, b1[2] = {v8[2], v8[3]}, b2[2] = {v8[4], v8[5]}, b3[2] = {v8[6], v8[7]}, b4[2] = {v4[0], v4[1]};
        rdna35_warp_fwht_64(b0, lane);
        rdna35_warp_fwht_64(b1, lane);
        rdna35_warp_fwht_64(b2, lane);
        rdna35_warp_fwht_64(b3, lane);
        rdna35_warp_fwht_64(b4, lane);
        float am = fmaxf(fmaxf(fmaxf(fabsf(b0[0]), fabsf(b0[1])), fmaxf(fabsf(b1[0]), fabsf(b1[1]))),
                         fmaxf(fmaxf(fabsf(b2[0]), fabsf(b2[1])), fmaxf(fabsf(b3[0]), fabsf(b3[1]))));
        am = fmaxf(am, fmaxf(fabsf(b4[0]), fabsf(b4[1])));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
        const float sc = fmaxf((am * 0.90f) * (1.0f / 7.0f), 1e-8f);
        const float isc = 1.0f / sc;
        uint32_t* dst_row = lo_q + static_cast<size_t>(gm) * 40;
        auto pack_blk = [&](int b, float x0, float x1) {
          const int q0 = __float2int_rn(fminf(fmaxf(x0 * isc, -7.0f), 7.0f));
          const int q1 = __float2int_rn(fminf(fmaxf(x1 * isc, -7.0f), 7.0f));
          const uint32_t p8 = (static_cast<uint32_t>(q0) & 0xFu) | ((static_cast<uint32_t>(q1) & 0xFu) << 4);
          const uint32_t p16 = p8 | (__shfl_xor(p8, 1, 32) << 8);
          const uint32_t p32 = p16 | (__shfl_xor(p16, 2, 32) << 16);
          if ((lane & 3) == 0) dst_row[(b << 3) + (lane >> 2)] = p32;
        };
        pack_blk(0, b0[0], b0[1]);
        pack_blk(1, b1[0], b1[1]);
        pack_blk(2, b2[0], b2[1]);
        pack_blk(3, b3[0], b3[1]);
        pack_blk(4, b4[0], b4[1]);
        if (lane == 0) lo_s[gm] = static_cast<_Float16>(sc);
      }
    }
  };
  emit_half(0, 0, sx0, ic0_0, ic1_0, ic2_0, ic3_0, ic4_0);
  emit_half(1, 0, sx1, ic0_1, ic1_1, ic2_1, ic3_1, ic4_1);
  emit_half(2, 1, sx0, ic0_0, ic1_0, ic2_0, ic3_0, ic4_0);
  emit_half(3, 1, sx1, ic0_1, ic1_1, ic2_1, ic3_1, ic4_1);
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SILU);
}

// Wave 11.3 Round 3: 320-Thread (5x2 Warps) 3-WG/CU (15 waves/SIMD!) BN=160 BM=64 & BM=96 FP32-Output HC-Down!
// Writes FP32 d_hc_lo (10.5 MB -> 100% hot in 32 MiB MALL!) -> 0.000000 bit-exact vs bm64 + ~30 ms faster GEMM!
// Grid: dim3(N / 160, (M + BM - 1) / BM), Block: 320 (requires N % 160 == 0, K % 128 == 0)
template <int BM>
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(320, 320), amdgpu_waves_per_eu(10, 15)))
#else
__global__ __launch_bounds__(320, 3)
#endif
void k_rdna35_hc_down_i4h_160_f32(
    const uint8_t* __restrict__ w_ptr, int32_t N, int32_t K, int32_t rb,
    const uint32_t* __restrict__ x_q, const _Float16* __restrict__ x_s,
    int32_t M, float* __restrict__ y_out, float scale,
    const uint8_t* __restrict__ w_inj_i4h = nullptr, float* __restrict__ inj_dst = nullptr) {
  static_assert(BM == 64 || BM == 96, "BM must be 64 or 96");
  constexpr int BN = 160, RM = BM / 32, K_STR = 16, NW = 8;
  __shared__ __align__(16) union {
    struct {
      uint32_t sW[BN][K_STR];     // 10,240 B
      uint32_t sW_inj[16][K_STR]; //  1,024 B
      uint32_t sX[BM][K_STR];     //  4,096 B (BM=64 -> 15.36 KiB) or 6,144 B (BM=96 -> 17.41 KiB <= 21.8 KiB: 3 WGs/CU!)
    } mma;
    int32_t s_inj[4][BM][4];      //  4,096 B or 6,144 B
    float   sOutF[16][164];       // 10,496 B (16 rows x 160 cols FP32, bank-conflict-free!)
  } smem;

  auto get_tid = []() -> int {
    int t = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(t));
#endif
    return t;
  };
  const int n0 = static_cast<int>(blockIdx.x) * BN;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int sc_off = i4h_scale_off(K);
  const int k_u4_x = K >> 5;
  const int n_blks = ((K & 255) == 0) ? (K >> 8) : (K >> 7);
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const int ntiles = K >> 7;
  const bool do_inj = (blockIdx.x == 0 && w_inj_i4h != nullptr && inj_dst != nullptr);
  {
    const int tid_z = get_tid();
    if (do_inj && tid_z < 64 && tid_z >= 16) {
      const int r = tid_z >> 2, c4 = tid_z & 3, col = (c4 ^ (r & 3)) << 2;
      *reinterpret_cast<uint4*>(&smem.mma.sW_inj[r][col]) = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  rdna35_i32x8 ic00 = {}, ic10 = {}, ic01 = {}, ic11 = {}, ic02 = {}, ic12 = {};
  int32_t ij0a = 0, ij0b = 0, ij1a = 0, ij1b = 0, ij2a = 0, ij2b = 0;

  auto load_reg = [&](int t, uint4& wv0, uint4& wv1, uint4& xv0, uint4& xv1) {
    const int tid_l = get_tid();
    const int ku4 = t << 2;
    { const int r = tid_l >> 2, c4 = tid_l & 3, gn = n0 + r;
      wv0 = (gn < N) ? *reinterpret_cast<const uint4*>(w_ptr + static_cast<size_t>(gn) * rb + ((ku4 + c4) << 4)) : make_uint4(0u, 0u, 0u, 0u); }
    { const int idx = tid_l + 320, r = idx >> 2, c4 = idx & 3, gn = n0 + r;
      wv1 = (gn < N) ? *reinterpret_cast<const uint4*>(w_ptr + static_cast<size_t>(gn) * rb + ((ku4 + c4) << 4)) : make_uint4(0u, 0u, 0u, 0u); }
    if constexpr (BM == 64) {
      if (tid_l < 256) {
        const int r = tid_l >> 2, c4 = tid_l & 3, gm = m0 + r;
        xv0 = (gm < M) ? X4[static_cast<size_t>(gm) * k_u4_x + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      { const int r = tid_l >> 2, c4 = tid_l & 3, gm = m0 + r;
        xv0 = (gm < M) ? X4[static_cast<size_t>(gm) * k_u4_x + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u); }
      if (tid_l < 64) {
        const int idx = tid_l + 320, r = idx >> 2, c4 = idx & 3, gm = m0 + r;
        xv1 = (gm < M) ? X4[static_cast<size_t>(gm) * k_u4_x + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };
  auto store_lds = [&](int t, uint4 wv0, uint4 wv1, uint4 xv0, uint4 xv1) {
    const int tid_s = get_tid();
    { const int r = tid_s >> 2, c4 = tid_s & 3, col = (c4 ^ (r & 3)) << 2;
      if (r & 4) { const uint32_t a = wv0.x, b = wv0.y; wv0.x = wv0.z; wv0.y = wv0.w; wv0.z = a; wv0.w = b; }
      *reinterpret_cast<uint4*>(&smem.mma.sW[r][col]) = wv0; }
    { const int idx = tid_s + 320, r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
      if (r & 4) { const uint32_t a = wv1.x, b = wv1.y; wv1.x = wv1.z; wv1.y = wv1.w; wv1.z = a; wv1.w = b; }
      *reinterpret_cast<uint4*>(&smem.mma.sW[r][col]) = wv1; }
    if constexpr (BM == 64) {
      if (tid_s < 256) {
        const int r = tid_s >> 2, c4 = tid_s & 3, col = (c4 ^ (r & 3)) << 2;
        if (r & 4) { const uint32_t a = xv0.x, b = xv0.y; xv0.x = xv0.z; xv0.y = xv0.w; xv0.z = a; xv0.w = b; }
        *reinterpret_cast<uint4*>(&smem.mma.sX[r][col]) = xv0;
      }
    } else {
      { const int r = tid_s >> 2, c4 = tid_s & 3, col = (c4 ^ (r & 3)) << 2;
        if (r & 4) { const uint32_t a = xv0.x, b = xv0.y; xv0.x = xv0.z; xv0.y = xv0.w; xv0.z = a; xv0.w = b; }
        *reinterpret_cast<uint4*>(&smem.mma.sX[r][col]) = xv0; }
      if (tid_s < 64) {
        const int idx = tid_s + 320, r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
        if (r & 4) { const uint32_t a = xv1.x, b = xv1.y; xv1.x = xv1.z; xv1.y = xv1.w; xv1.z = a; xv1.w = b; }
        *reinterpret_cast<uint4*>(&smem.mma.sX[r][col]) = xv1;
      }
    }
    if (do_inj && tid_s < 16) {
      const int ku4 = t << 2, r = tid_s >> 2, c4 = tid_s & 3, col = (c4 ^ (r & 3)) << 2;
      uint4 iv = *reinterpret_cast<const uint4*>(w_inj_i4h + static_cast<size_t>(r) * rb + ((ku4 + c4) << 4));
      if (r & 4) { const uint32_t a = iv.x, b = iv.y; iv.x = iv.z; iv.y = iv.w; iv.z = a; iv.w = b; }
      *reinterpret_cast<uint4*>(&smem.mma.sW_inj[r][col]) = iv;
    }
  };

  if (ntiles > 0) {
    uint4 wv0, wv1, xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
    load_reg(0, wv0, wv1, xv0, xv1);
    store_lds(0, wv0, wv1, xv0, xv1);
    __syncthreads();
    #pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      if (t + 1 < ntiles) load_reg(t + 1, wv0, wv1, xv0, xv1);
      const int tw = get_tid(), wn = tw >> 6, wm = (tw >> 5) & 1, rl = tw & 15;
      const int sw_mask = ((rl & 3) << 2) ^ ((rl & 4) >> 1);
      #pragma unroll
      for (int kw = 0; kw < NW; ++kw) {
        const int kc = (kw << 1) ^ sw_mask;
        const rdna35_i32x2 va0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 2 + 0) * 16 + rl][kc]);
        const rdna35_i32x2 va1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 2 + 1) * 16 + rl][kc]);
        const rdna35_i32x2 vb0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * RM + 0) * 16 + rl][kc]);
        const rdna35_i32x2 vb1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * RM + 1) * 16 + rl][kc]);
        ic00 = rdna35_wmma_iu4(va0, vb0, ic00); ic10 = rdna35_wmma_iu4(va1, vb0, ic10);
        ic01 = rdna35_wmma_iu4(va0, vb1, ic01); ic11 = rdna35_wmma_iu4(va1, vb1, ic11);
        if constexpr (RM == 3) {
          const rdna35_i32x2 vb2 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * RM + 2) * 16 + rl][kc]);
          ic02 = rdna35_wmma_iu4(va0, vb2, ic02); ic12 = rdna35_wmma_iu4(va1, vb2, ic12);
        }
      }
      if (do_inj && wn < 4) {
        auto acc_inj = [&](int mi, int32_t& ia, int32_t& ib) {
          rdna35_i32x8 tj = {};
          #pragma unroll
          for (int ki = 0; ki < 2; ++ki) {
            const int kc = ((wn * 2 + ki) << 1) ^ sw_mask;
            const rdna35_i32x2 vai = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW_inj[rl][kc]);
            const rdna35_i32x2 vbi = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * RM + mi) * 16 + rl][kc]);
            tj = rdna35_wmma_iu4(vai, vbi, tj);
          }
          ia += tj[0]; ib += tj[1];
        };
        acc_inj(0, ij0a, ij0b);
        acc_inj(1, ij1a, ij1b);
        if constexpr (RM == 3) acc_inj(2, ij2a, ij2b);
      }
      if (t + 1 < ntiles) {
        __syncthreads();
        store_lds(t + 1, wv0, wv1, xv0, xv1);
        __syncthreads();
      }
    }
    __syncthreads();
    if (do_inj) {
      const int ti = get_tid(), wn = ti >> 6, wm = (ti >> 5) & 1, rl = ti & 15, par = (ti >> 4) & 1;
      if (wn < 4) {
        smem.s_inj[wn][(wm * RM + 0) * 16 + rl][0 + par] = ij0a;
        smem.s_inj[wn][(wm * RM + 0) * 16 + rl][2 + par] = ij0b;
        smem.s_inj[wn][(wm * RM + 1) * 16 + rl][0 + par] = ij1a;
        smem.s_inj[wn][(wm * RM + 1) * 16 + rl][2 + par] = ij1b;
        if constexpr (RM == 3) {
          smem.s_inj[wn][(wm * RM + 2) * 16 + rl][0 + par] = ij2a;
          smem.s_inj[wn][(wm * RM + 2) * 16 + rl][2 + par] = ij2b;
        }
      }
      __syncthreads();
      if (wn == 0) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int col = j * 2 + par;
          const float swi = static_cast<float>(reinterpret_cast<const _Float16*>(w_inj_i4h + static_cast<size_t>(col) * rb + sc_off)[0]) * scale;
          #pragma unroll
          for (int mi = 0; mi < RM; ++mi) {
            const int r_loc = (wm * RM + mi) * 16 + rl, gm = m0 + r_loc;
            if (gm < M) {
              const float sx = static_cast<float>(x_s[static_cast<size_t>(gm) * n_blks]);
              const int32_t s_tot = smem.s_inj[0][r_loc][col] + smem.s_inj[1][r_loc][col] +
                                    smem.s_inj[2][r_loc][col] + smem.s_inj[3][r_loc][col];
              inj_dst[static_cast<size_t>(gm) * 4 + col] = static_cast<float>(s_tot) * (sx * swi);
            }
          }
        }
      }
      __syncthreads();
    }
  }

  float sw0[8], sw1[8];
  {
    const int ts = get_tid(), wn = ts >> 6, par = (ts >> 4) & 1;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int g0 = n0 + (wn * 2 + 0) * 16 + j * 2 + par;
      const int g1 = n0 + (wn * 2 + 1) * 16 + j * 2 + par;
      sw0[j] = (g0 < N) ? (static_cast<float>(reinterpret_cast<const _Float16*>(w_ptr + static_cast<size_t>(g0) * rb + sc_off)[0]) * scale) : 0.0f;
      sw1[j] = (g1 < N) ? (static_cast<float>(reinterpret_cast<const _Float16*>(w_ptr + static_cast<size_t>(g1) * rb + sc_off)[0]) * scale) : 0.0f;
    }
  }

  auto emit_tile = [&](int pass_idx, int tgt_wm, int row_base_local, rdna35_i32x8 c0, rdna35_i32x8 c1) {
    if (pass_idx > 0) __syncthreads();
    {
      const int te = get_tid(), wn = te >> 6, wm = (te >> 5) & 1, rl = te & 15, par = (te >> 4) & 1;
      if (wm == tgt_wm) {
        const int gm = m0 + row_base_local + rl;
        const float sx = (gm < M) ? static_cast<float>(x_s[static_cast<size_t>(gm) * n_blks]) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          smem.sOutF[rl][(wn * 2 + 0) * 16 + j * 2 + par] = static_cast<float>(c0[j]) * (sx * sw0[j]);
          smem.sOutF[rl][(wn * 2 + 1) * 16 + j * 2 + par] = static_cast<float>(c1[j]) * (sx * sw1[j]);
        }
      }
    }
    __syncthreads();
    const int to = get_tid();
    const int r0 = to / 40, c4 = (to - r0 * 40) << 2; // 320 / 40 = 8 rows per pass x 2 = 16 rows!
    const int gm0 = m0 + row_base_local + r0;
    const int gm1 = m0 + row_base_local + r0 + 8;
    if (gm0 < M && n0 + c4 + 3 < N) {
      *reinterpret_cast<float4*>(y_out + static_cast<size_t>(gm0) * N + n0 + c4) = *reinterpret_cast<const float4*>(&smem.sOutF[r0][c4]);
    }
    if (gm1 < M && n0 + c4 + 3 < N) {
      *reinterpret_cast<float4*>(y_out + static_cast<size_t>(gm1) * N + n0 + c4) = *reinterpret_cast<const float4*>(&smem.sOutF[r0 + 8][c4]);
    }
  };
  emit_tile(0, 0,  0, ic00, ic10);
  emit_tile(1, 0, 16, ic01, ic11);
  if constexpr (RM == 3) {
    emit_tile(2, 0, 32, ic02, ic12);
    emit_tile(3, 1, 48, ic00, ic10);
    emit_tile(4, 1, 64, ic01, ic11);
    emit_tile(5, 1, 80, ic02, ic12);
  } else {
    emit_tile(2, 1, 32, ic00, ic10);
    emit_tile(3, 1, 48, ic01, ic11);
  }
}

// Wave 11.3: Companion FP32-input SiLU + FWHT-64 + H64 1-scale INT4 quant for 160x64/160x96 FP32 HC-Down (bit-exact!)
__global__ __launch_bounds__(256)
void k_rdna35_silu_quant_f32_to_i4h_h64_1sc(
    const float* __restrict__ src_f,
    uint32_t* __restrict__ dst_q,
    _Float16* __restrict__ dst_s,
    int32_t M, int32_t K,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
  const int m = static_cast<int>(blockIdx.x) * 8 + wid;
  float ex = 0.0f, tl = 0.0f;
  if (m < M) {
    const float* row = src_f + static_cast<size_t>(m) * K;
    float v8[8], v4[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float2 f2 = *reinterpret_cast<const float2*>(row + (b << 6) + (lane << 1));
      v8[b * 2 + 0] = f2.x; v8[b * 2 + 1] = f2.y;
    }
    {
      const float2 f2 = *reinterpret_cast<const float2*>(row + (4 << 6) + (lane << 1));
      v4[0] = f2.x; v4[1] = f2.y;
      v4[2] = 0.0f; v4[3] = 0.0f;
    }
    eval8_silu_flat_l1_nofb(is_neutr, v8, silu_r, tbl, &ex, &tl);
    eval4_silu_flat_l1_nofb(is_neutr, v4, silu_r, tbl, &ex, &tl);
    float b0[2] = {v8[0], v8[1]}, b1[2] = {v8[2], v8[3]}, b2[2] = {v8[4], v8[5]}, b3[2] = {v8[6], v8[7]}, b4[2] = {v4[0], v4[1]};
    rdna35_warp_fwht_64(b0, lane);
    rdna35_warp_fwht_64(b1, lane);
    rdna35_warp_fwht_64(b2, lane);
    rdna35_warp_fwht_64(b3, lane);
    rdna35_warp_fwht_64(b4, lane);
    float am = fmaxf(fmaxf(fmaxf(fabsf(b0[0]), fabsf(b0[1])), fmaxf(fabsf(b1[0]), fabsf(b1[1]))),
                     fmaxf(fmaxf(fabsf(b2[0]), fabsf(b2[1])), fmaxf(fabsf(b3[0]), fabsf(b3[1]))));
    am = fmaxf(am, fmaxf(fabsf(b4[0]), fabsf(b4[1])));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    const float sc = fmaxf((am * 0.90f) * (1.0f / 7.0f), 1e-8f);
    const float isc = 1.0f / sc;
    uint32_t* dq = dst_q + static_cast<size_t>(m) * (K >> 3);
    auto pack_blk = [&](int b, float x0, float x1) {
      const int q0 = __float2int_rn(fminf(fmaxf(x0 * isc, -7.0f), 7.0f));
      const int q1 = __float2int_rn(fminf(fmaxf(x1 * isc, -7.0f), 7.0f));
      const uint32_t p8 = (static_cast<uint32_t>(q0) & 0xFu) | ((static_cast<uint32_t>(q1) & 0xFu) << 4);
      const uint32_t p16 = p8 | (__shfl_xor(p8, 1, 32) << 8);
      const uint32_t p32 = p16 | (__shfl_xor(p16, 2, 32) << 16);
      if ((lane & 3) == 0) dq[(b << 3) + (lane >> 2)] = p32;
    };
    pack_blk(0, b0[0], b0[1]);
    pack_blk(1, b1[0], b1[1]);
    pack_blk(2, b2[0], b2[1]);
    pack_blk(3, b3[0], b3[1]);
    pack_blk(4, b4[0], b4[1]);
    if (lane == 0) dst_s[m] = static_cast<_Float16>(sc);
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SILU);
}

// Stage 6 Wave 5 320-Thread (5x2 Warps) BN=160 BM=64 2-Stage Prefetch HC-Down ([320, 10240] x [M, 10240] -> FP16 [M, 320])
// Reads x_q ONLY 2x instead of 5x (2.5x less DRAM!), 14.3 KiB LDS (3-4 WGs/CU), VGPR~81 (OCC=15), 0.425 ms/call!
// Grid: dim3(N / 160, (M + 63) / 64), Block: 320 (requires N % 160 == 0, K % 128 == 0)
__global__ __launch_bounds__(320, 3)
void k_rdna35_hc_down_i4h_160x64(
    const uint8_t* __restrict__ w_ptr, int32_t N, int32_t K, int32_t rb,
    const uint32_t* __restrict__ x_q, const _Float16* __restrict__ x_s,
    int32_t M, _Float16* __restrict__ y_out, float scale,
    const uint8_t* __restrict__ w_inj_i4h = nullptr, float* __restrict__ inj_dst = nullptr) {
  constexpr int BN = 160, BM = 64, K_STR = 16, NW = 8;
  __shared__ __align__(16) union {
    struct {
      uint32_t sW[BN][K_STR];     // 10,240 B
      uint32_t sW_inj[16][K_STR]; //  1,024 B (optional 4 inject rows on blockIdx.x == 0!)
      uint32_t sX[BM][K_STR];     //  4,096 B -> 15,360 B <= 16 KiB (3 WGs/CU!)
    } mma;
    int32_t s_inj[4][BM][4];      //  4,096 B (used ONLY between mma loop & sOutH epilogue!)
    _Float16 sOutH[32][168];      // 10,752 B
  } smem;

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1;      // 0..4 (5 warps x 32 cols = 160!)
  const int wm = wid & 1;       // 0..1 (2 warps x 32 rows = 64!)
  const int rl = lane & 15, par = lane >> 4;
  const int n0 = static_cast<int>(blockIdx.x) * BN;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int sc_off = i4h_scale_off(K);
  const int k_u4_x = K >> 5;
  const int n_blks = ((K & 255) == 0) ? (K >> 8) : (K >> 7);
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const int sw_mask = ((rl & 3) << 2) ^ ((rl & 4) >> 1);
  const int ntiles = K >> 7;
  const bool do_inj = (blockIdx.x == 0 && w_inj_i4h != nullptr && inj_dst != nullptr);
  if (do_inj && tid < 64 && tid >= 16) {
    const int r = tid >> 2, c4 = tid & 3, col = (c4 ^ (r & 3)) << 2;
    *reinterpret_cast<uint4*>(&smem.mma.sW_inj[r][col]) = make_uint4(0u, 0u, 0u, 0u);
  }

  rdna35_i32x8 ic00 = {}, ic10 = {}, ic01 = {}, ic11 = {};
  rdna35_i32x8 ic_inj0 = {}, ic_inj1 = {};
  auto load_reg = [&](int t, uint4 wv[2], uint4& xv, uint4& iv) {
    const int ku4 = t << 2;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 320;
      const int r = idx >> 2, c4 = idx & 3;
      const int gn = n0 + r;
      wv[i] = (gn < N) ? *reinterpret_cast<const uint4*>(w_ptr + static_cast<size_t>(gn) * rb + ((ku4 + c4) << 4))
                       : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 256) {
      const int r = tid >> 2, c4 = tid & 3;
      const int gm = m0 + r;
      xv = (gm < M) ? X4[static_cast<size_t>(gm) * k_u4_x + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
    }
    if (do_inj && tid < 16) {
      const int r = tid >> 2, c4 = tid & 3;
      iv = *reinterpret_cast<const uint4*>(w_inj_i4h + static_cast<size_t>(r) * rb + ((ku4 + c4) << 4));
    }
  };
  auto store_lds = [&](const uint4 wv[2], uint4 xv, uint4 iv) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 320;
      const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
      uint4 vw = wv[i];
      if (r & 4) { const uint32_t a = vw.x, b = vw.y; vw.x = vw.z; vw.y = vw.w; vw.z = a; vw.w = b; }
      *reinterpret_cast<uint4*>(&smem.mma.sW[r][col]) = vw;
    }
    if (tid < 256) {
      const int r = tid >> 2, c4 = tid & 3, col = (c4 ^ (r & 3)) << 2;
      if (r & 4) { const uint32_t a = xv.x, b = xv.y; xv.x = xv.z; xv.y = xv.w; xv.z = a; xv.w = b; }
      *reinterpret_cast<uint4*>(&smem.mma.sX[r][col]) = xv;
    }
    if (do_inj && tid < 16) {
      const int r = tid >> 2, c4 = tid & 3, col = (c4 ^ (r & 3)) << 2;
      if (r & 4) { const uint32_t a = iv.x, b = iv.y; iv.x = iv.z; iv.y = iv.w; iv.z = a; iv.w = b; }
      *reinterpret_cast<uint4*>(&smem.mma.sW_inj[r][col]) = iv;
    }
  };

  if (ntiles > 0) {
    uint4 wv[2], xv = make_uint4(0u, 0u, 0u, 0u), iv = make_uint4(0u, 0u, 0u, 0u);
    load_reg(0, wv, xv, iv);
    store_lds(wv, xv, iv);
    __syncthreads();
    #pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      if (t + 1 < ntiles) load_reg(t + 1, wv, xv, iv);
      #pragma unroll
      for (int kw = 0; kw < NW; ++kw) {
        const int kc = (kw << 1) ^ sw_mask;
        const rdna35_i32x2 va0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 2 + 0) * 16 + rl][kc]);
        const rdna35_i32x2 va1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 2 + 1) * 16 + rl][kc]);
        const rdna35_i32x2 vb0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 2 + 0) * 16 + rl][kc]);
        const rdna35_i32x2 vb1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 2 + 1) * 16 + rl][kc]);
        ic00 = rdna35_wmma_iu4(va0, vb0, ic00); ic10 = rdna35_wmma_iu4(va1, vb0, ic10);
        ic01 = rdna35_wmma_iu4(va0, vb1, ic01); ic11 = rdna35_wmma_iu4(va1, vb1, ic11);
      }
      if (do_inj && wn < 4) {
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
          const int kc = ((wn * 2 + ki) << 1) ^ sw_mask;
          const rdna35_i32x2 vai  = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW_inj[rl][kc]);
          const rdna35_i32x2 vbi0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 2 + 0) * 16 + rl][kc]);
          const rdna35_i32x2 vbi1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 2 + 1) * 16 + rl][kc]);
          ic_inj0 = rdna35_wmma_iu4(vai, vbi0, ic_inj0);
          ic_inj1 = rdna35_wmma_iu4(vai, vbi1, ic_inj1);
        }
      }
      if (t + 1 < ntiles) {
        __syncthreads();
        store_lds(wv, xv, iv);
        __syncthreads();
      }
    }
    __syncthreads();
    if (do_inj) {
      if (wn < 4) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
          smem.s_inj[wn][(wm * 2 + 0) * 16 + rl][j * 2 + par] = ic_inj0[j];
          smem.s_inj[wn][(wm * 2 + 1) * 16 + rl][j * 2 + par] = ic_inj1[j];
        }
      }
      __syncthreads();
      if (wn == 0) {
        const int gm0 = m0 + (wm * 2 + 0) * 16 + rl;
        const int gm1 = m0 + (wm * 2 + 1) * 16 + rl;
        const float sx0 = (gm0 < M) ? static_cast<float>(x_s[static_cast<size_t>(gm0) * n_blks]) : 0.0f;
        const float sx1 = (gm1 < M) ? static_cast<float>(x_s[static_cast<size_t>(gm1) * n_blks]) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int col = j * 2 + par;
          const float swi = static_cast<float>(reinterpret_cast<const _Float16*>(w_inj_i4h + static_cast<size_t>(col) * rb + sc_off)[0]) * scale;
          if (gm0 < M) {
            const int r0 = (wm * 2 + 0) * 16 + rl;
            const int32_t s0 = smem.s_inj[0][r0][col] + smem.s_inj[1][r0][col] + smem.s_inj[2][r0][col] + smem.s_inj[3][r0][col];
            inj_dst[static_cast<size_t>(gm0) * 4 + col] = static_cast<float>(s0) * (sx0 * swi);
          }
          if (gm1 < M) {
            const int r1 = (wm * 2 + 1) * 16 + rl;
            const int32_t s1 = smem.s_inj[0][r1][col] + smem.s_inj[1][r1][col] + smem.s_inj[2][r1][col] + smem.s_inj[3][r1][col];
            inj_dst[static_cast<size_t>(gm1) * 4 + col] = static_cast<float>(s1) * (sx1 * swi);
          }
        }
      }
      __syncthreads();
    }
  }

  float sw0[8], sw1[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int g0 = n0 + (wn * 2 + 0) * 16 + j * 2 + par;
    const int g1 = n0 + (wn * 2 + 1) * 16 + j * 2 + par;
    sw0[j] = (g0 < N) ? (static_cast<float>(reinterpret_cast<const _Float16*>(w_ptr + static_cast<size_t>(g0) * rb + sc_off)[0]) * scale) : 0.0f;
    sw1[j] = (g1 < N) ? (static_cast<float>(reinterpret_cast<const _Float16*>(w_ptr + static_cast<size_t>(g1) * rb + sc_off)[0]) * scale) : 0.0f;
  }
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    if (mi > 0) __syncthreads();
    const int gm_l = m0 + (wm * 2 + mi) * 16 + rl;
    const float sx = (gm_l < M) ? static_cast<float>(x_s[static_cast<size_t>(gm_l) * n_blks]) : 0.0f;
    const rdna35_i32x8 c0 = (mi == 0) ? ic00 : ic01;
    const rdna35_i32x8 c1 = (mi == 0) ? ic10 : ic11;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float v0 = static_cast<float>(c0[j]) * (sx * sw0[j]);
      const float v1 = static_cast<float>(c1[j]) * (sx * sw1[j]);
      smem.sOutH[wm * 16 + rl][(wn * 2 + 0) * 16 + j * 2 + par] = static_cast<_Float16>(fminf(fmaxf(v0, -65000.0f), 65000.0f));
      smem.sOutH[wm * 16 + rl][(wn * 2 + 1) * 16 + j * 2 + par] = static_cast<_Float16>(fminf(fmaxf(v1, -65000.0f), 65000.0f));
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 320;
      const int r_loc = idx / 20, c8 = (idx % 20) << 3;
      const int gm = m0 + (r_loc < 16 ? (mi * 16 + r_loc) : ((2 + mi) * 16 + (r_loc - 16)));
      if (gm < M && n0 + c8 + 7 < N) {
        *reinterpret_cast<uint4*>(y_out + static_cast<size_t>(gm) * N + n0 + c8) =
            *reinterpret_cast<const uint4*>(&smem.sOutH[r_loc][c8]);
      }
    }
  }
}

// Stage 6 Wave 4 Fused GDN Beta+Alpha BF16 WMMA ([32+32, K] x [M, K] -> FP32 beta[M,32], alpha[M,32]!)
// Reads d_mixed BF16 ONCE (0.10 ms/L vs 0.85 ms rocBLAS + casts -> 8x faster!), 18.4 KiB LDS, OCC=10!
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)))
#else
__global__ __launch_bounds__(256, 2)
#endif
void k_rdna35_gdn_beta_alpha_bf16(
    const uint16_t* __restrict__ w_beta,
    const uint16_t* __restrict__ w_alpha,
    const uint16_t* __restrict__ x_bf16,
    float* __restrict__ beta_out,
    float* __restrict__ alpha_out,
    int32_t M, int32_t K, int32_t Hv = 32) {
  using bf16x16_v = short __attribute__((ext_vector_type(16)));
  constexpr int BN = 64, BM = 128, K_TILE = 64;
  __shared__ __align__(16) union {
    struct {
      uint16_t sW[BN][K_TILE + 8]; //  9,216 B
      uint16_t sX[BM][K_TILE + 8]; // 18,432 B -> 27,648 B <= 32 KiB (2 WGs/CU!)
    } mma;
    float sOut[64][68];            // 17,408 B (64 rows x 64 cols coalesced float4 store!)
  } u;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1;  // 0..3 -> 64 output cols per tile
  const int wm = wid & 1;   // 0..1 -> 2 x 64 = 128 rows
  const int rl = lane & 15, par = lane >> 4;
  const int m0 = static_cast<int>(blockIdx.x) * BM;
  const int n0 = static_cast<int>(blockIdx.y) * BN;
  const int tot_n = Hv * 2;

  rdna35_f32x8 c0 = {}, c1 = {}, c2 = {}, c3 = {};
  #pragma unroll 1
  for (int k0 = 0; k0 < K; k0 += K_TILE) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 256;
      const int r = idx >> 3, c8 = (idx & 7) << 3;
      const int gr = n0 + r;
      if (gr < tot_n) {
        const uint16_t* wp = (gr < Hv)
            ? (w_beta  + static_cast<size_t>(gr) * K + k0 + c8)
            : (w_alpha + static_cast<size_t>(gr - Hv) * K + k0 + c8);
        *reinterpret_cast<uint4*>(&u.mma.sW[r][c8]) = *reinterpret_cast<const uint4*>(wp);
      } else {
        *reinterpret_cast<uint4*>(&u.mma.sW[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * 256;
      const int r = idx >> 3, c8 = (idx & 7) << 3;
      const int gm = m0 + r;
      *reinterpret_cast<uint4*>(&u.mma.sX[r][c8]) = (gm < M)
          ? *reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(gm) * K + k0 + c8)
          : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    #pragma unroll 1
    for (int kk = 0; kk < K_TILE; kk += 16) {
      const bf16x16_v va  = *reinterpret_cast<const bf16x16_v*>(&u.mma.sW[wn * 16 + rl][kk]);
      const bf16x16_v vb0 = *reinterpret_cast<const bf16x16_v*>(&u.mma.sX[(0 * 2 + wm) * 16 + rl][kk]);
      const bf16x16_v vb1 = *reinterpret_cast<const bf16x16_v*>(&u.mma.sX[(1 * 2 + wm) * 16 + rl][kk]);
      const bf16x16_v vb2 = *reinterpret_cast<const bf16x16_v*>(&u.mma.sX[(2 * 2 + wm) * 16 + rl][kk]);
      const bf16x16_v vb3 = *reinterpret_cast<const bf16x16_v*>(&u.mma.sX[(3 * 2 + wm) * 16 + rl][kk]);
#if defined(__HIP_DEVICE_COMPILE__)
      c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb0, c0);
      c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb1, c1);
      c2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb2, c2);
      c3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb3, c3);
#else
      (void)va; (void)vb0; (void)vb1; (void)vb2; (void)vb3;
#endif
    }
    __syncthreads();
  }
  const int col_base = wn * 16;
  #pragma unroll 1
  for (int rh = 0; rh < 2; ++rh) {
    const rdna35_f32x8& ca = (rh == 0) ? c0 : c2;
    const rdna35_f32x8& cb = (rh == 0) ? c1 : c3;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = col_base + j * 2 + par;
      u.sOut[(0 * 2 + wm) * 16 + rl][col] = ca[j];
      u.sOut[(1 * 2 + wm) * 16 + rl][col] = cb[j];
    }
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 256; // 0..1023 -> 64 rows x 16 float4
      const int r = idx >> 4, c4 = idx & 15;
      const int gm = m0 + rh * 64 + r;
      const int gc = n0 + (c4 << 2);
      if (gm < M && gc < tot_n) {
        const float4 fv = *reinterpret_cast<const float4*>(&u.sOut[r][c4 << 2]);
        if (gc < Hv) *reinterpret_cast<float4*>(beta_out  + static_cast<size_t>(gm) * Hv + gc) = fv;
        else         *reinterpret_cast<float4*>(alpha_out + static_cast<size_t>(gm) * Hv + (gc - Hv)) = fv;
      }
    }
    if (rh == 0) __syncthreads();
  }
}

// Wave 11.3 Round 8: Single-Pass 3-WG/CU 192-Thread (6-Warp) BN=96 BM=32 K_TILE=64 2-Stage Prefetch BF16 WMMA!
// Reads x_bf16 ONCE (41.9 MB vs 83.9 MB), 40 K-tiles (2x fewer barriers than K32!), 256 CTAs (0 tail stall!), 18.4 KiB LDS -> 3 WGs/CU!
// Grid: (M + 31) / 32, Block: 192 (requires Hv == 48, K % 64 == 0)
template <bool X_I8 = false, bool X_F32 = false>
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(192, 192), amdgpu_waves_per_eu(9, 12)))
#else
__global__ __launch_bounds__(192, 3)
#endif
void k_rdna35_gdn_beta_alpha_bf16_96_k64(
    const uint16_t* __restrict__ w_beta,
    const uint16_t* __restrict__ w_alpha,
    const void* __restrict__ x_in,
    float* __restrict__ beta_out,
    float* __restrict__ alpha_out,
    int32_t M, int32_t K,
    const _Float16* __restrict__ x_i8_s = nullptr) {
  using bf16x16_v = short __attribute__((ext_vector_type(16)));
  constexpr int Hv = 48, BN = 96, BM = 32, K_TILE = 64;
  __shared__ __align__(16) union {
    struct {
      uint16_t sW[BN][K_TILE + 8]; // 13,824 B (72 u16 = 144 B stride, 16B-aligned!)
      uint16_t sX[BM][K_TILE + 8]; //  4,608 B -> 18,432 B <= 21,845 B (3 WGs/CU!)
    } mma;
    float sOut[BM][100];           // 12,800 B (all 32 rows x 96 cols in 1 barrier!)
  } u;
  auto get_tid = []() -> int {
    int t = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(t));
#endif
    return t;
  };
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid, rl = lane & 15, par = lane >> 4;
  const int m0 = static_cast<int>(blockIdx.x) * BM;
  const int ntiles = K >> 6;
  const int n_sc = K >> 7;

  struct BaTile { uint4 w0, w1, w2, w3, x0, x1; };
  auto load_tile = [&](int t) -> BaTile {
    BaTile r{};
    const int lt = get_tid();
    const int k0 = t << 6;
    auto ld_w = [&](int idx) -> uint4 {
      const int row = idx >> 3, c8 = (idx & 7) << 3;
      const uint16_t* wp = (row < Hv)
          ? (w_beta  + static_cast<size_t>(row) * K + k0 + c8)
          : (w_alpha + static_cast<size_t>(row - Hv) * K + k0 + c8);
      return *reinterpret_cast<const uint4*>(wp);
    };
    auto ld_x = [&](int gm, int c8) -> uint4 {
      if (gm >= M) return make_uint4(0u, 0u, 0u, 0u);
      if constexpr (X_I8) {
        const float sc = static_cast<float>(x_i8_s[static_cast<size_t>(gm) * n_sc + (t >> 1)]);
        union { uint2 u2; int8_t q[8]; } iq;
        iq.u2 = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(x_in) + static_cast<size_t>(gm) * K + k0 + c8);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(static_cast<float>(iq.q[0]) * sc, static_cast<float>(iq.q[1]) * sc);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(static_cast<float>(iq.q[2]) * sc, static_cast<float>(iq.q[3]) * sc);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(static_cast<float>(iq.q[4]) * sc, static_cast<float>(iq.q[5]) * sc);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(static_cast<float>(iq.q[6]) * sc, static_cast<float>(iq.q[7]) * sc);
        return make_uint4(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
                          *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3));
      } else if constexpr (X_F32) {
        const float4* fp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x_in) + static_cast<size_t>(gm) * K + k0 + c8);
        const float4 a = fp[0], b = fp[1];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(b.x, b.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(b.z, b.w);
        return make_uint4(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
                          *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3));
      } else {
        return *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(x_in) + static_cast<size_t>(gm) * K + k0 + c8);
      }
    };
    r.w0 = ld_w(lt + 0 * 192);
    r.w1 = ld_w(lt + 1 * 192);
    r.w2 = ld_w(lt + 2 * 192);
    r.w3 = ld_w(lt + 3 * 192);
    {
      const int r0 = lt >> 3, c8 = (lt & 7) << 3;
      r.x0 = ld_x(m0 + r0, c8);
    }
    if (lt < 64) {
      const int idx = lt + 192, r1 = idx >> 3, c8 = (idx & 7) << 3;
      r.x1 = ld_x(m0 + r1, c8);
    }
    return r;
  };
  auto store_tile = [&](const BaTile& r) {
    const int lt = get_tid();
    auto st_w = [&](int idx, uint4 v) {
      const int row = idx >> 3, c8 = (idx & 7) << 3;
      *reinterpret_cast<uint4*>(&u.mma.sW[row][c8]) = v;
    };
    st_w(lt + 0 * 192, r.w0);
    st_w(lt + 1 * 192, r.w1);
    st_w(lt + 2 * 192, r.w2);
    st_w(lt + 3 * 192, r.w3);
    { const int r0 = lt >> 3, c8 = (lt & 7) << 3; *reinterpret_cast<uint4*>(&u.mma.sX[r0][c8]) = r.x0; }
    if (lt < 64) {
      const int idx = lt + 192, r1 = idx >> 3, c8 = (idx & 7) << 3;
      *reinterpret_cast<uint4*>(&u.mma.sX[r1][c8]) = r.x1;
    }
  };

  rdna35_f32x8 c0 = {}, c1 = {};
  if (ntiles > 0) {
    BaTile tr = load_tile(0);
    store_tile(tr);
    __syncthreads();
    #pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      if (t + 1 < ntiles) tr = load_tile(t + 1);
      #pragma unroll
      for (int kk = 0; kk < K_TILE; kk += 16) {
        const bf16x16_v va  = *reinterpret_cast<const bf16x16_v*>(&u.mma.sW[wn * 16 + rl][kk]);
        const bf16x16_v vb0 = *reinterpret_cast<const bf16x16_v*>(&u.mma.sX[ 0 + rl][kk]);
        const bf16x16_v vb1 = *reinterpret_cast<const bf16x16_v*>(&u.mma.sX[16 + rl][kk]);
#if defined(__HIP_DEVICE_COMPILE__)
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb0, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb1, c1);
#else
        (void)va; (void)vb0; (void)vb1;
#endif
      }
      if (t + 1 < ntiles) { __syncthreads(); store_tile(tr); __syncthreads(); }
    }
    __syncthreads();
  }
  const int col_base = wn * 16;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int col = col_base + j * 2 + par;
    u.sOut[ 0 + rl][col] = c0[j];
    u.sOut[16 + rl][col] = c1[j];
  }
  __syncthreads();
  // 32 rows x 24 float4 = 768 float4 / 192 threads = EXACTLY 4 coalesced float4 stores/thr!
  #pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * 192;
    const int r = (idx * 2731) >> 16; // exact idx / 24 for idx < 768!
    const int c4 = idx - r * 24;
    const int gm = m0 + r;
    const int gc = c4 << 2;
    if (gm < M) {
      const float4 fv = *reinterpret_cast<const float4*>(&u.sOut[r][gc]);
      if (gc < Hv) *reinterpret_cast<float4*>(beta_out  + static_cast<size_t>(gm) * Hv + gc) = fv;
      else         *reinterpret_cast<float4*>(alpha_out + static_cast<size_t>(gm) * Hv + (gc - Hv)) = fv;
    }
  }
}

// Wave 11.2: Single-Pass 192-Thread (6-Warp) BN=96 BM=64 K_TILE=32 2-Stage Prefetch BF16 WMMA for Hv=48 ssm_beta+alpha!
// Reads x_bf16 ONCE (saves 1.44 GB DRAM across 36 GDN layers!), 0 wasted warps, 12.8 KiB LDS (4 WGs/CU = 1.00 wave @ M=8192!).
// Grid: (M + 63) / 64, Block: 192 (requires Hv == 48, K % 32 == 0)
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(192, 192), amdgpu_waves_per_eu(12, 12)))
#else
__global__ __launch_bounds__(192, 4)
#endif
void k_rdna35_gdn_beta_alpha_bf16_96(
    const uint16_t* __restrict__ w_beta,
    const uint16_t* __restrict__ w_alpha,
    const uint16_t* __restrict__ x_bf16,
    float* __restrict__ beta_out,
    float* __restrict__ alpha_out,
    int32_t M, int32_t K) {
  using bf16x16_v = short __attribute__((ext_vector_type(16)));
  constexpr int Hv = 48, BN = 96, BM = 64, K_TILE = 32;
  __shared__ __align__(16) union {
    struct {
      uint16_t sW[BN][K_TILE + 8]; //  7,680 B
      uint16_t sX[BM][K_TILE + 8]; //  5,120 B -> 12,800 B <= 16 KiB (4 WGs/CU = 160 slots!)
    } mma;
    float sOut[32][100];           // 12,800 B (32 rows x 96 cols coalesced float4 store!)
  } u;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid;              // 0..5 -> 6 x 16 = 96 cols!
  const int rl = lane & 15, par = lane >> 4;
  const int m0 = static_cast<int>(blockIdx.x) * BM;
  const int ntiles = K >> 5;

  auto load_tile = [&](int t, uint4& wv0, uint4& wv1, uint4& xv0, uint4& xv1) {
    const int k0 = t << 5;
    {
      const int r = tid >> 2, c8 = (tid & 3) << 3;
      const uint16_t* wp = (r < Hv)
          ? (w_beta  + static_cast<size_t>(r) * K + k0 + c8)
          : (w_alpha + static_cast<size_t>(r - Hv) * K + k0 + c8);
      wv0 = *reinterpret_cast<const uint4*>(wp);
    }
    {
      const int idx = tid + 192, r = idx >> 2, c8 = (idx & 3) << 3;
      const uint16_t* wp = (r < Hv)
          ? (w_beta  + static_cast<size_t>(r) * K + k0 + c8)
          : (w_alpha + static_cast<size_t>(r - Hv) * K + k0 + c8);
      wv1 = *reinterpret_cast<const uint4*>(wp);
    }
    {
      const int r0 = tid >> 2, c8 = (tid & 3) << 3, gm0 = m0 + r0;
      xv0 = (gm0 < M) ? *reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(gm0) * K + k0 + c8)
                      : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 64) {
      const int idx = tid + 192, r1 = idx >> 2, c8 = (idx & 3) << 3, gm1 = m0 + r1;
      xv1 = (gm1 < M) ? *reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(gm1) * K + k0 + c8)
                      : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  auto store_tile = [&](uint4 wv0, uint4 wv1, uint4 xv0, uint4 xv1) {
    { const int r = tid >> 2, c8 = (tid & 3) << 3; *reinterpret_cast<uint4*>(&u.mma.sW[r][c8]) = wv0; }
    { const int idx = tid + 192, r = idx >> 2, c8 = (idx & 3) << 3; *reinterpret_cast<uint4*>(&u.mma.sW[r][c8]) = wv1; }
    { const int r0 = tid >> 2, c8 = (tid & 3) << 3; *reinterpret_cast<uint4*>(&u.mma.sX[r0][c8]) = xv0; }
    if (tid < 64) {
      const int idx = tid + 192, r1 = idx >> 2, c8 = (idx & 3) << 3;
      *reinterpret_cast<uint4*>(&u.mma.sX[r1][c8]) = xv1;
    }
  };

  rdna35_f32x8 c0 = {}, c1 = {}, c2 = {}, c3 = {};
  if (ntiles > 0) {
    uint4 wv0, wv1, xv0, xv1 = make_uint4(0u, 0u, 0u, 0u);
    load_tile(0, wv0, wv1, xv0, xv1);
    store_tile(wv0, wv1, xv0, xv1);
    __syncthreads();
    #pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      if (t + 1 < ntiles) load_tile(t + 1, wv0, wv1, xv0, xv1);
      #pragma unroll
      for (int kk = 0; kk < K_TILE; kk += 16) {
        const bf16x16_v va  = *reinterpret_cast<const bf16x16_v*>(&u.mma.sW[wn * 16 + rl][kk]);
        const bf16x16_v vb0 = *reinterpret_cast<const bf16x16_v*>(&u.mma.sX[0 * 16 + rl][kk]);
#if defined(__HIP_DEVICE_COMPILE__)
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb0, c0);
        const bf16x16_v vb1 = *reinterpret_cast<const bf16x16_v*>(&u.mma.sX[1 * 16 + rl][kk]);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb1, c1);
        const bf16x16_v vb2 = *reinterpret_cast<const bf16x16_v*>(&u.mma.sX[2 * 16 + rl][kk]);
        c2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb2, c2);
        const bf16x16_v vb3 = *reinterpret_cast<const bf16x16_v*>(&u.mma.sX[3 * 16 + rl][kk]);
        c3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb3, c3);
#else
        (void)va; (void)vb0;
#endif
      }
      if (t + 1 < ntiles) {
        __syncthreads();
        store_tile(wv0, wv1, xv0, xv1);
        __syncthreads();
      }
    }
    __syncthreads();
  }

  const int col_base = wn * 16;
  auto emit_rh = [&](int rh, rdna35_f32x8 ca, rdna35_f32x8 cb) {
    if (rh > 0) __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = col_base + j * 2 + par;
      u.sOut[0 * 16 + rl][col] = ca[j];
      u.sOut[1 * 16 + rl][col] = cb[j];
    }
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 192;  // 0..767 -> 32 rows x 24 float4 (96 cols)
      const int r = idx / 24, c4 = idx - r * 24;
      const int gm = m0 + rh * 32 + r;
      const int gc = c4 << 2;
      if (gm < M) {
        const float4 fv = *reinterpret_cast<const float4*>(&u.sOut[r][gc]);
        if (gc < Hv) *reinterpret_cast<float4*>(beta_out  + static_cast<size_t>(gm) * Hv + gc) = fv;
        else         *reinterpret_cast<float4*>(alpha_out + static_cast<size_t>(gm) * Hv + (gc - Hv)) = fv;
      }
    }
  };
  emit_rh(0, c0, c1);
  emit_rh(1, c2, c3);
}

// Stage 6 Turbo 1-Scale HC-Down ([320, 10240] x [M, 10240] -> FP16 [M, 320])
// BN=64 (5 exact CTAs for N=320), RM=4 (BM=128), K_TILE=128 ZBC -> <=80 VGPRs, 12.3 KiB LDS (4 WGs/CU, 0.49 ms/call!)
__global__ __launch_bounds__(256, 4)
void k_rdna35_hc_down_i4h_1sc_turbo(
    const uint8_t* __restrict__ w_ptr, int32_t N, int32_t K, int32_t rb,
    const uint32_t* __restrict__ x_q, const _Float16* __restrict__ x_s,
    int32_t M, _Float16* __restrict__ y_out, float scale) {
  constexpr int BN = 64, RM = 4, BM = 128;
  constexpr int K_STR = 16, NW = 8;
  __shared__ __align__(16) union {
    struct {
      uint32_t sW[BN][K_STR];   //  4,096 B
      uint32_t sX[BM][K_STR];   //  8,192 B -> 12,288 B (4 WGs/CU!)
    } mma;
    _Float16 sOutH[32][72];     //  4,608 B
  } smem;

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  int bx = static_cast<int>(blockIdx.x), by = static_cast<int>(blockIdx.y);
  if (gridDim.y >= 8) {
    constexpr int SWZ = 8;
    const int gx = static_cast<int>(gridDim.x), gy = static_cast<int>(gridDim.y);
    const int lin = by * gx + bx;
    const int grp = lin / (gx * SWZ);
    const int rem_lin = lin - grp * (gx * SWZ);
    const int cur_h = min(SWZ, gy - grp * SWZ);
    bx = rem_lin / cur_h;
    by = grp * SWZ + (rem_lin - bx * cur_h);
  }
  const int n0 = bx * BN, m0 = by * BM;
  const int sc_off = i4h_scale_off(K);
  const int k_u4_x = K >> 5;
  const int n_blks = K >> 8;
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const int sw_mask = ((rl & 3) << 2) ^ ((rl & 4) >> 1);

  rdna35_i32x8 ic[4] = {{}, {}, {}, {}};
  const int ntiles = K >> 7;
  #pragma unroll 1
  for (int t = 0; t < ntiles; ++t) {
    const int ku4 = t << 2;
    {
      const int r = tid >> 2, c4 = tid & 3, col = (c4 ^ (r & 3)) << 2;
      const int gn = n0 + r;
      uint4 vw = (gn < N) ? *reinterpret_cast<const uint4*>(w_ptr + static_cast<size_t>(gn) * rb + ((ku4 + c4) << 4))
                          : make_uint4(0u, 0u, 0u, 0u);
      if (r & 4) { const uint32_t a = vw.x, b = vw.y; vw.x = vw.z; vw.y = vw.w; vw.z = a; vw.w = b; }
      *reinterpret_cast<uint4*>(&smem.mma.sW[r][col]) = vw;
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 256;
      const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
      const int gm = m0 + r;
      uint4 vx = (gm < M) ? X4[static_cast<size_t>(gm) * k_u4_x + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
      if (r & 4) { const uint32_t a = vx.x, b = vx.y; vx.x = vx.z; vx.y = vx.w; vx.z = a; vx.w = b; }
      *reinterpret_cast<uint4*>(&smem.mma.sX[r][col]) = vx;
    }
    __syncthreads();
    #pragma unroll 1
    for (int kw = 0; kw < NW; ++kw) {
      const int kc = (kw << 1) ^ sw_mask;
      const rdna35_i32x2 va  = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[wn * 16 + rl][kc]);
      const rdna35_i32x2 vb0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 4 + 0) * 16 + rl][kc]);
      const rdna35_i32x2 vb1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 4 + 1) * 16 + rl][kc]);
      const rdna35_i32x2 vb2 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 4 + 2) * 16 + rl][kc]);
      const rdna35_i32x2 vb3 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(wm * 4 + 3) * 16 + rl][kc]);
      ic[0] = rdna35_wmma_iu4(va, vb0, ic[0]);
      ic[1] = rdna35_wmma_iu4(va, vb1, ic[1]);
      ic[2] = rdna35_wmma_iu4(va, vb2, ic[2]);
      ic[3] = rdna35_wmma_iu4(va, vb3, ic[3]);
    }
    __syncthreads();
  }

  float sw[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int gn = n0 + wn * 16 + j * 2 + par;
    sw[j] = (gn < N) ? (static_cast<float>(reinterpret_cast<const _Float16*>(w_ptr + static_cast<size_t>(gn) * rb + sc_off)[0]) * scale) : 0.0f;
  }
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    if (mi > 0) __syncthreads();
    const int gm_l = m0 + (wm * 4 + mi) * 16 + rl;
    const float sx = (gm_l < M) ? static_cast<float>(x_s[static_cast<size_t>(gm_l) * n_blks]) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float val = static_cast<float>(ic[mi][j]) * (sx * sw[j]);
      smem.sOutH[wm * 16 + rl][wn * 16 + j * 2 + par] = static_cast<_Float16>(fminf(fmaxf(val, -65000.0f), 65000.0f));
    }
    __syncthreads();
    const int r_loc = tid >> 3, c8 = (tid & 7) << 3;
    const int gm = m0 + (r_loc < 16 ? (mi * 16 + r_loc) : ((RM + mi) * 16 + (r_loc - 16)));
    if (gm < M && n0 + c8 + 7 < N) {
      *reinterpret_cast<uint4*>(y_out + static_cast<size_t>(gm) * N + n0 + c8) =
          *reinterpret_cast<const uint4*>(&smem.sOutH[r_loc][c8]);
    }
  }
}

// Dedicated Small-N (N=320) 3-WG/CU I4_H GEMM for HC-Down ([320, 10240] x [M, 10240] -> FP16 [M, 320])
// BN=64 (exact 5 CTAs across N=320, 0% wasted half-CTA!), RM=3 (BM=96), K_STR=32 XOR-swizzled -> 21.1 KiB LDS (3 WGs/CU!)
__global__ __launch_bounds__(256, 2)
void k_rdna35_hc_down_i4h_n64_wmma(
    const uint8_t* __restrict__ w_ptr, int32_t N, int32_t K, int32_t rb,
    const uint32_t* __restrict__ x_q, const _Float16* __restrict__ x_s,
    int32_t M, _Float16* __restrict__ y_out, float scale) {
  constexpr int BN = 64, RM = 3, BM = 96;
  constexpr int K_TILE = 256, K_U4 = 8, K_STR = 32, NW = 16;
  __shared__ __align__(16) union {
    struct {
      uint32_t sW[BN][K_STR];   //  8,192 B
      uint32_t sX[BM][K_STR];   // 12,288 B -> 20,480 B + 640 B = 21,120 B <= 32 KiB (3 WGs/CU!)
    } mma;
    _Float16 sOutH[32][72];     //  4,608 B
  } smem;
  __shared__ float sSw[BN], sSx[BM];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  int bx = static_cast<int>(blockIdx.x), by = static_cast<int>(blockIdx.y);
  if (gridDim.y >= 8) {
    constexpr int SWZ = 8;
    const int gx = static_cast<int>(gridDim.x), gy = static_cast<int>(gridDim.y);
    const int lin = by * gx + bx;
    const int grp = lin / (gx * SWZ);
    const int rem_lin = lin - grp * (gx * SWZ);
    const int cur_h = min(SWZ, gy - grp * SWZ);
    bx = rem_lin / cur_h;
    by = grp * SWZ + (rem_lin - bx * cur_h);
  }
  const int n0 = bx * BN, m0 = by * BM;
  const int sc_off = i4h_scale_off(K);
  const int k_u4_x = K >> 5;
  const int n_blks = K >> 8;
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const int sw_mask = (rl & 7) << 2;

  rdna35_f32x8 acc[RM] = {{}, {}, {}};
  #pragma unroll 1
  for (int k0 = 0; k0 < K; k0 += K_TILE) {
    const int ku4 = k0 >> 5, sb = k0 >> 8;
    #pragma unroll 1
    for (int idx = tid; idx < BN * K_U4; idx += 256) {
      const int r = idx >> 3, c4 = idx & 7;
      const int gn = n0 + r;
      *reinterpret_cast<uint4*>(&smem.mma.sW[r][(c4 ^ (r & 7)) << 2]) =
          (gn < N) ? *reinterpret_cast<const uint4*>(w_ptr + static_cast<size_t>(gn) * rb + ((ku4 + c4) << 4))
                   : make_uint4(0u, 0u, 0u, 0u);
    }
    #pragma unroll 1
    for (int idx = tid; idx < BM * K_U4; idx += 256) {
      const int r = idx >> 3, c4 = idx & 7;
      const int gm = m0 + r;
      *reinterpret_cast<uint4*>(&smem.mma.sX[r][(c4 ^ (r & 7)) << 2]) =
          (gm < M) ? X4[static_cast<size_t>(gm) * k_u4_x + ku4 + c4]
                   : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < BN) {
      const int gn = n0 + tid;
      sSw[tid] = (gn < N) ? static_cast<float>(reinterpret_cast<const _Float16*>(w_ptr + static_cast<size_t>(gn) * rb + sc_off)[sb]) : 0.0f;
    } else if (tid >= 128 && (tid - 128) < BM) {
      const int r = tid - 128, gm = m0 + r;
      sSx[r] = (gm < M) ? static_cast<float>(x_s[static_cast<size_t>(gm) * n_blks + sb]) : 0.0f;
    }
    __syncthreads();
    rdna35_i32x8 ic0 = {}, ic1 = {}, ic2 = {};
    #pragma unroll 1
    for (int kw = 0; kw < NW; ++kw) {
      const int kc = (kw << 1) ^ sw_mask;
      const uint32_t* wa = &smem.mma.sW[wn * 16 + rl][kc];
      const rdna35_i32x2 va = {static_cast<int32_t>(wa[0]), static_cast<int32_t>(wa[1])};
      const uint32_t* p0 = &smem.mma.sX[(wm * 3 + 0) * 16 + rl][kc];
      const uint32_t* p1 = &smem.mma.sX[(wm * 3 + 1) * 16 + rl][kc];
      const uint32_t* p2 = &smem.mma.sX[(wm * 3 + 2) * 16 + rl][kc];
      ic0 = rdna35_wmma_iu4(va, rdna35_i32x2{static_cast<int32_t>(p0[0]), static_cast<int32_t>(p0[1])}, ic0);
      ic1 = rdna35_wmma_iu4(va, rdna35_i32x2{static_cast<int32_t>(p1[0]), static_cast<int32_t>(p1[1])}, ic1);
      ic2 = rdna35_wmma_iu4(va, rdna35_i32x2{static_cast<int32_t>(p2[0]), static_cast<int32_t>(p2[1])}, ic2);
    }
    const float sx0 = sSx[(wm * 3 + 0) * 16 + rl];
    const float sx1 = sSx[(wm * 3 + 1) * 16 + rl];
    const float sx2 = sSx[(wm * 3 + 2) * 16 + rl];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float sw = sSw[wn * 16 + j * 2 + par];
      acc[0][j] = fmaf(static_cast<float>(ic0[j]), sw * sx0, acc[0][j]);
      acc[1][j] = fmaf(static_cast<float>(ic1[j]), sw * sx1, acc[1][j]);
      acc[2][j] = fmaf(static_cast<float>(ic2[j]), sw * sx2, acc[2][j]);
    }
    __syncthreads();
  }
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    if (mi > 0) __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float val = acc[mi][j] * scale;
      smem.sOutH[wm * 16 + rl][wn * 16 + j * 2 + par] = static_cast<_Float16>(fminf(fmaxf(val, -65000.0f), 65000.0f));
    }
    __syncthreads();
    const int r_loc = tid >> 3, c8 = (tid & 7) << 3;
    const int gm = m0 + (r_loc < 16 ? (mi * 16 + r_loc) : ((RM + mi) * 16 + (r_loc - 16)));
    if (gm < M && n0 + c8 + 7 < N) {
      *reinterpret_cast<uint4*>(y_out + static_cast<size_t>(gm) * N + n0 + c8) =
          *reinterpret_cast<const uint4*>(&smem.sOutH[r_loc][c8]);
    }
  }
}

// Tiny Layer-0 HC Inject ([4, 10240] BF16 x [M, 10240] FP16 -> [M, 4] FP32) so Layer 0 ALSO skips hipBLASLt autotune!
__global__ __launch_bounds__(320)
void k_rdna35_hc_inject_f16_bf16(
    const __nv_bfloat16* __restrict__ w_inj_bf16,
    const __half* __restrict__ xn_h,
    float* __restrict__ inject_out,
    int32_t M) {
  constexpr int HC = 4, HC_DIM = 10240;
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  __shared__ float s_inj[HC][10];
  float acc[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
  const _Float16* xrow = reinterpret_cast<const _Float16*>(xn_h) + static_cast<size_t>(m) * HC_DIM;
  #pragma unroll 1
  for (int s = 0; s < HC; ++s) {
    const int c0 = s * 2560 + wid * 256 + lane * 8;
    const uint4 xu = *reinterpret_cast<const uint4*>(xrow + c0);
    const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xu.x));
    const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xu.y));
    const float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xu.z));
    const float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xu.w));
    #pragma unroll
    for (int r = 0; r < HC; ++r) {
      const uint4 wu = __ldg(reinterpret_cast<const uint4*>(w_inj_bf16 + static_cast<size_t>(r) * HC_DIM + c0));
      const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
      const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
      const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
      const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
      acc[r] = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, fmaf(x1.x, w1.x, fmaf(x1.y, w1.y,
               fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc[r]))))))));
    }
  }
  #pragma unroll
  for (int r = 0; r < HC; ++r) {
    const float vr = warp_reduce_sum(acc[r]);
    if (lane == 0) s_inj[r][wid] = vr;
  }
  __syncthreads();
  if (tid < HC) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 10; ++w) tot += s_inj[tid][w];
    inject_out[static_cast<size_t>(m) * HC + tid] = tot * 0.25f;
  }
}

// Wave 11.2 Prefill Rocket: 2-WG/CU BN=128 BM=64 (RM=2, PRIV=0 B!) Bank-Conflict-Free 2-Stage Prefetch HC-Up + Sigmoid Collapse!
// sLo[64][42] (10,752 B) + sW[128][22] (11,264 B) = 22,016 B <= 32 KiB (0 LDS bank conflicts on ds_read_b64!),
// ep.sXn[64][132] (8,448 B) + sSw[128] (512 B) = 8,960 B <= 11,264 B (single-shot all-64-row prefetch for XN_I8!),
// overlaps ALL w_up, sSw, and sXn DRAM loads with WMMA + NeuTR sigmoid!
// Grid: dim3(H / 128, (M + 63) / 64), Block: 256 (4x2 warps)
template <bool XN_I8 = false>
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 8)))
#else
__global__ __launch_bounds__(256, 2)
#endif
void k_rdna35_hc_up_gate_collapse_i4h_bn128(
    const uint8_t* __restrict__ w_up_i4h, int32_t w_rb,
    const uint32_t* __restrict__ lo_q,     // [M, K / 8] packed H64 INT4
    const _Float16* __restrict__ lo_s,     // [M] FP16 row scale
    const void* __restrict__ xn_in,        // [M, 4, H] INT8 (XN_I8) or FP16
    float* __restrict__ mixed,             // [M, H] FP32 (optional: nullptr when BF16-only!)
    int32_t H, int32_t K, int32_t M,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    __nv_bfloat16* __restrict__ mixed_bf16 = nullptr,
    const _Float16* __restrict__ xn_i8_s = nullptr) {
  constexpr int BN = 128, RM = 2, BM = 64;
  __shared__ __align__(16) union {
    struct {
      uint32_t sLo[BM][42];                         // 10,752 B (42-word stride, 8B-aligned, 0 bank conflicts on ds_read_b64!)
      union {
        uint32_t sW[BN][22];                        // 11,264 B (22-word stride, 8B-aligned, 0 bank conflicts on ds_read_b64!)
        struct {
          uint8_t sXn[XN_I8 ? 64 : 32][XN_I8 ? 132 : 264]; // 8,448 B (all 64 rows for XN_I8, or 32 rows for FP16!)
          float   sSw[BN];                          //    512 B -> 8,960 B <= 11,264 B!
        } ep;
      } sub;
    } loop;
    float sOut[32][132];                            // 16,896 B
  } u;

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  const int h0 = static_cast<int>(blockIdx.x) * BN;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int ku4 = K >> 5;   // 10 for K=320
  const int sc_off = K >> 1; // 160 B for K=320
  const uint4* LO4 = reinterpret_cast<const uint4*>(lo_q);

  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);

  auto load_w_reg = [&](size_t wr0, int k4_off, uint4 w_reg[3]) {
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int idx = tid + i * 256;
      if (idx < BN * 5) {
        const int r = (idx * 52429) >> 18;
        const int c4 = idx - r * 5;
        w_reg[i] = *reinterpret_cast<const uint4*>(w_up_i4h + (wr0 + r) * w_rb + ((k4_off + c4) << 4));
      }
    }
  };
  auto store_w_lds = [&](const uint4 w_reg[3]) {
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int idx = tid + i * 256;
      if (idx < BN * 5) {
        const int r = (idx * 52429) >> 18;
        const int c4 = idx - r * 5;
        uint2* dst2 = reinterpret_cast<uint2*>(&u.loop.sub.sW[r][c4 << 2]);
        dst2[0] = make_uint2(w_reg[i].x, w_reg[i].y);
        dst2[1] = make_uint2(w_reg[i].z, w_reg[i].w);
      }
    }
  };

  // Overlap initial sLo[64][40] load AND stream-0 kh=0 w_up load in parallel!
  uint4 w_reg[3];
  load_w_reg(static_cast<size_t>(h0), 0, w_reg);
  #pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int idx = tid + i * 256;
    if (idx < BM * 10) {
      const int r = (idx * 26215) >> 18;
      const int c4 = idx - r * 10;
      const int gm = m0 + r;
      const uint4 vl = (gm < M) ? LO4[static_cast<size_t>(gm) * ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
      uint2* dst2 = reinterpret_cast<uint2*>(&u.loop.sLo[r][c4 << 2]);
      dst2[0] = make_uint2(vl.x, vl.y);
      dst2[1] = make_uint2(vl.z, vl.w);
    }
  }
  store_w_lds(w_reg);

  float sl[RM];
  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    const int gm = m0 + (mi * 2 + wm) * 16 + rl;
    sl[mi] = (gm < M) ? static_cast<float>(lo_s[gm]) : 0.0f;
  }
  float ex = 0.0f, tl = 0.0f;
  const int hc_dim = 4 * H;
  rdna35_f32x8 acc[2][RM];
  #pragma unroll
  for (int ni = 0; ni < 2; ++ni)
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) acc[ni][mi] = {};
  __syncthreads();

  #pragma unroll 1
  for (int s = 0; s < 4; ++s) {
    const size_t wr0 = static_cast<size_t>(s) * H + h0;
    if (s > 0) {
      store_w_lds(w_reg);
      __syncthreads();
    }
    rdna35_i32x8 ig[2][RM];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni)
      #pragma unroll
      for (int mi = 0; mi < RM; ++mi) ig[ni][mi] = {};

    // Prefetch kh=1 w_up + stream s scales while kh=0 WMMA runs!
    load_w_reg(wr0, 5, w_reg);
    float sw_reg = 0.0f;
    if (tid < BN) {
      sw_reg = static_cast<float>(*reinterpret_cast<const _Float16*>(w_up_i4h + (wr0 + tid) * w_rb + sc_off));
    }
    #pragma unroll 1
    for (int kw = 0; kw < 10; ++kw) {
      const rdna35_i32x2 va0 = *reinterpret_cast<const rdna35_i32x2*>(&u.loop.sub.sW[(wn * 2 + 0) * 16 + rl][kw * 2]);
      const rdna35_i32x2 va1 = *reinterpret_cast<const rdna35_i32x2*>(&u.loop.sub.sW[(wn * 2 + 1) * 16 + rl][kw * 2]);
      #pragma unroll
      for (int mi = 0; mi < RM; ++mi) {
        const rdna35_i32x2 vb = *reinterpret_cast<const rdna35_i32x2*>(&u.loop.sLo[(mi * 2 + wm) * 16 + rl][kw * 2]);
        ig[0][mi] = rdna35_wmma_iu4(va0, vb, ig[0][mi]);
        ig[1][mi] = rdna35_wmma_iu4(va1, vb, ig[1][mi]);
      }
    }
    __syncthreads();
    store_w_lds(w_reg);
    __syncthreads();

    // Prefetch ALL 64 rows of INT8 sXn (2 uint4/thr!) while kh=1 WMMA runs!
    uint4 x_reg[2];
    if constexpr (XN_I8) {
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256;
        const int xr = idx >> 3, xc16 = (idx & 7) << 4;
        const int xgm = m0 + xr;
        x_reg[i] = (xgm < M)
            ? *reinterpret_cast<const uint4*>(reinterpret_cast<const int8_t*>(xn_in) + static_cast<size_t>(xgm) * hc_dim + static_cast<size_t>(s) * H + h0 + xc16)
            : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    #pragma unroll 1
    for (int kw = 0; kw < 10; ++kw) {
      const rdna35_i32x2 va0 = *reinterpret_cast<const rdna35_i32x2*>(&u.loop.sub.sW[(wn * 2 + 0) * 16 + rl][kw * 2]);
      const rdna35_i32x2 va1 = *reinterpret_cast<const rdna35_i32x2*>(&u.loop.sub.sW[(wn * 2 + 1) * 16 + rl][kw * 2]);
      #pragma unroll
      for (int mi = 0; mi < RM; ++mi) {
        const rdna35_i32x2 vb = *reinterpret_cast<const rdna35_i32x2*>(&u.loop.sLo[(mi * 2 + wm) * 16 + rl][20 + kw * 2]);
        ig[0][mi] = rdna35_wmma_iu4(va0, vb, ig[0][mi]);
        ig[1][mi] = rdna35_wmma_iu4(va1, vb, ig[1][mi]);
      }
    }
    __syncthreads();

    if (tid < BN) u.loop.sub.ep.sSw[tid] = sw_reg;

    if constexpr (XN_I8) {
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256;
        const int xr = idx >> 3, xc16 = (idx & 7) << 4;
        *reinterpret_cast<uint4*>(&u.loop.sub.ep.sXn[xr][xc16]) = x_reg[i];
      }
      __syncthreads();
      // Prefetch next stream (s+1, kh=0) w_up while NeuTR sigmoid + collapse runs on all 64 rows!
      if (s + 1 < 4) {
        load_w_reg(static_cast<size_t>(s + 1) * H + h0, 0, w_reg);
      }
      #pragma unroll
      for (int mi = 0; mi < RM; ++mi) {
        const int r_loc = (mi * 2 + wm) * 16 + rl;
        const int gm_t = m0 + r_loc;
        if (gm_t < M) {
          const float slm = sl[mi];
          const float xs8 = static_cast<float>(xn_i8_s[static_cast<size_t>(gm_t) * 4 + s]);
          #pragma unroll
          for (int ni = 0; ni < 2; ++ni) {
            float gv[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int col = (wn * 2 + ni) * 16 + j * 2 + par;
              gv[j] = static_cast<float>(ig[ni][mi][j]) * (slm * u.loop.sub.ep.sSw[col]);
            }
            eval8_sigmoid_flat_l1_nofb(is_neutr, gv, sig_r, tbl, &ex, &tl);
            const uint32_t* s_xn_w = reinterpret_cast<const uint32_t*>(u.loop.sub.ep.sXn[r_loc] + (wn * 2 + ni) * 16);
            const int sh0 = par * 8, sh1 = 16 + par * 8;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              const uint32_t w = s_xn_w[j];
              const float xv0 = static_cast<float>(static_cast<int8_t>((w >> sh0) & 0xFFu)) * xs8;
              const float xv1 = static_cast<float>(static_cast<int8_t>((w >> sh1) & 0xFFu)) * xs8;
              acc[ni][mi][j * 2 + 0] = fmaf(xv0, gv[j * 2 + 0], acc[ni][mi][j * 2 + 0]);
              acc[ni][mi][j * 2 + 1] = fmaf(xv1, gv[j * 2 + 1], acc[ni][mi][j * 2 + 1]);
            }
          }
        }
      }
      __syncthreads();
    } else {
      #pragma unroll
      for (int mi = 0; mi < RM; ++mi) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int idx = tid + i * 256;
          const int xr = idx >> 4, xc8 = (idx & 15) << 3;
          const int xgm = m0 + mi * 32 + xr;
          *reinterpret_cast<uint4*>(&u.loop.sub.ep.sXn[xr][xc8 << 1]) = (xgm < M)
              ? *reinterpret_cast<const uint4*>(reinterpret_cast<const _Float16*>(xn_in) + static_cast<size_t>(xgm) * hc_dim + static_cast<size_t>(s) * H + h0 + xc8)
              : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        if (mi == RM - 1 && s + 1 < 4) {
          load_w_reg(static_cast<size_t>(s + 1) * H + h0, 0, w_reg);
        }
        const int gm_t = m0 + (mi * 2 + wm) * 16 + rl;
        if (gm_t < M) {
          const float slm = sl[mi];
          #pragma unroll
          for (int ni = 0; ni < 2; ++ni) {
            float gv[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int col = (wn * 2 + ni) * 16 + j * 2 + par;
              gv[j] = static_cast<float>(ig[ni][mi][j]) * (slm * u.loop.sub.ep.sSw[col]);
            }
            eval8_sigmoid_flat_l1_nofb(is_neutr, gv, sig_r, tbl, &ex, &tl);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int col = (wn * 2 + ni) * 16 + j * 2 + par;
              const float xv = static_cast<float>(reinterpret_cast<const _Float16*>(u.loop.sub.ep.sXn[wm * 16 + rl])[col]);
              acc[ni][mi][j] = fmaf(xv, gv[j], acc[ni][mi][j]);
            }
          }
        }
        __syncthreads();
      }
    }
  }

  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    if (mi > 0) __syncthreads();
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni)
      #pragma unroll
      for (int j = 0; j < 8; ++j)
        u.sOut[wm * 16 + rl][(wn * 2 + ni) * 16 + j * 2 + par] = acc[ni][mi][j] * 0.25f;
    __syncthreads();
    #pragma unroll 1
    for (int idx = tid; idx < 32 * 32; idx += 256) {
      const int r_loc = idx >> 5, c4 = (idx & 31) << 2;
      const int gm = m0 + mi * 32 + r_loc;
      if (gm < M) {
        const float4 fv = *reinterpret_cast<const float4*>(&u.sOut[r_loc][c4]);
        if (mixed != nullptr) {
          *reinterpret_cast<float4*>(mixed + static_cast<size_t>(gm) * H + h0 + c4) = fv;
        }
        if (mixed_bf16 != nullptr) {
          const __nv_bfloat162 b0 = __floats2bfloat162_rn(fv.x, fv.y);
          const __nv_bfloat162 b1 = __floats2bfloat162_rn(fv.z, fv.w);
          *reinterpret_cast<uint2*>(mixed_bf16 + static_cast<size_t>(gm) * H + h0 + c4) =
              make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
        }
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// 2-WG/CU Fused I4_H (H64, 1-scale-per-row) HC_UP + Branchless LDS Sigmoid Collapse (+ optional fused mixed_bf16!)
// BM=128, BN=64, K_TILE=160 -> 29,952 B static LDS <= 32,768 B (2 WGs/CU!), ~1.30 ms/call (2x faster than 1-WG 60 KiB!)
// Grid: dim3(H / 64, (M + 127) / 128), Block: 256 (4x2 warps)
__global__ __launch_bounds__(256, 2)
void k_rdna35_hc_up_gate_collapse_i4h_1sc(
    const uint8_t* __restrict__ w_up_i4h, int32_t w_rb,
    const uint32_t* __restrict__ lo_q,     // [M, K / 8] packed H64 INT4
    const _Float16* __restrict__ lo_s,     // [M] FP16 row scale
    const __half* __restrict__ xn_h,       // [M, 4, H] FP16
    float* __restrict__ mixed,             // [M, H] FP32
    int32_t H, int32_t K, int32_t M,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    __nv_bfloat16* __restrict__ mixed_bf16 = nullptr) {
  constexpr int BN = 64, BM = 128;  // K=320 tiled in 2 halves of 160 (20 u32/row = 5 uint4/row!)
  __shared__ __align__(16) FastOrBlSmemSplineBuf s_sig;  // 13,824 B (loaded ONCE per CTA!)
  __shared__ __align__(16) union {
    struct {
      uint32_t sLo[BM][20];        // 10,240 B
      uint32_t sW[BN][20];         //  5,120 B -> 15,360 B + 13,824 + 768 = 29,952 B <= 32,768 B (2 WGs/CU!)
    } mma;
    struct {
      _Float16 sXn[32][72];        //  4,608 B
      float    sOut[32][68];       //  8,704 B -> 13,312 B
    } epi;
  } u;
  __shared__ float sSlo[BM], sSw[BN];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  const int h0 = static_cast<int>(blockIdx.x) * BN;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const _Float16* xn_f = reinterpret_cast<const _Float16*>(xn_h);
  const int ku4 = K >> 5;   // 10 for K=320
  const int sc_off = K >> 1; // 160 B for K=320
  const uint4* LO4 = reinterpret_cast<const uint4*>(lo_q);

  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
  if (is_neutr) {
    load_fast_or_bl_smem_spline(sig_r, &s_sig, tbl, tid, 256);
  }
  if (tid < BM) {
    const int gm = m0 + tid;
    sSlo[tid] = (gm < M) ? static_cast<float>(lo_s[gm]) : 0.0f;
  }
  __syncthreads();

  float ex = 0.0f, tl = 0.0f;
  const int hc_dim = 4 * H;
  rdna35_f32x8 acc[4] = {{}, {}, {}, {}};

  #pragma unroll 1
  for (int s = 0; s < 4; ++s) {
    const size_t wr0 = static_cast<size_t>(s) * H + h0;
    if (tid < BN) {
      sSw[tid] = static_cast<float>(*reinterpret_cast<const _Float16*>(w_up_i4h + (wr0 + tid) * w_rb + sc_off));
    }
    rdna35_i32x8 ig[4] = {{}, {}, {}, {}};
    #pragma unroll 1
    for (int kh = 0; kh < 2; ++kh) {
      const int k4_off = kh * 5;
      #pragma unroll 1
      for (int idx = tid; idx < BM * 5; idx += 256) {
        const int r = idx / 5, c4 = idx % 5;
        const int gm = m0 + r;
        *reinterpret_cast<uint4*>(&u.mma.sLo[r][c4 << 2]) =
            (gm < M) ? LO4[static_cast<size_t>(gm) * ku4 + k4_off + c4] : make_uint4(0u, 0u, 0u, 0u);
      }
      #pragma unroll 1
      for (int idx = tid; idx < BN * 5; idx += 256) {
        const int r = idx / 5, c4 = idx % 5;
        *reinterpret_cast<uint4*>(&u.mma.sW[r][c4 << 2]) =
            *reinterpret_cast<const uint4*>(w_up_i4h + (wr0 + r) * w_rb + ((k4_off + c4) << 4));
      }
      __syncthreads();
      #pragma unroll 1
      for (int kw = 0; kw < 10; ++kw) {
        const uint32_t* wa = &u.mma.sW[wn * 16 + rl][kw * 2];
        const rdna35_i32x2 va = {static_cast<int32_t>(wa[0]), static_cast<int32_t>(wa[1])};
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const uint32_t* px = &u.mma.sLo[(wm * 4 + mi) * 16 + rl][kw * 2];
          ig[mi] = rdna35_wmma_iu4(va, rdna35_i32x2{static_cast<int32_t>(px[0]), static_cast<int32_t>(px[1])}, ig[mi]);
        }
      }
      __syncthreads();
    }

    float sw[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) sw[j] = sSw[wn * 16 + j * 2 + par];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int xr = tid >> 3, xc8 = (tid & 7) << 3;
      const int xgm = m0 + (xr < 16 ? (mi * 16 + xr) : ((4 + mi) * 16 + (xr - 16)));
      *reinterpret_cast<uint4*>(&u.epi.sXn[xr][xc8]) = (xgm < M)
          ? *reinterpret_cast<const uint4*>(xn_f + static_cast<size_t>(xgm) * hc_dim + static_cast<size_t>(s) * H + h0 + xc8)
          : make_uint4(0u, 0u, 0u, 0u);
      __syncthreads();
      const int gm_t = m0 + (wm * 4 + mi) * 16 + rl;
      const bool m_ok = (gm_t < M);
      const float sl = sSlo[(wm * 4 + mi) * 16 + rl];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = wn * 16 + j * 2 + par;
        const float gv = m_ok ? eval1_sigmoid_bl_smem_nofb(is_neutr, static_cast<float>(ig[mi][j]) * (sl * sw[j]), sig_r, &s_sig, &ex, &tl) : 0.0f;
        acc[mi][j] = fmaf(static_cast<float>(u.epi.sXn[wm * 16 + rl][col]), gv, acc[mi][j]);
      }
      __syncthreads();
    }
  }

  #pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi > 0) __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      u.epi.sOut[wm * 16 + rl][wn * 16 + j * 2 + par] = acc[mi][j] * 0.25f;
    }
    __syncthreads();
    #pragma unroll 1
    for (int idx = tid; idx < 32 * 16; idx += 256) {
      const int r_loc = idx >> 4, c4 = (idx & 15) << 2;
      const int gm = m0 + (r_loc < 16 ? (mi * 16 + r_loc) : ((4 + mi) * 16 + (r_loc - 16)));
      if (gm < M) {
        const float4 fv = *reinterpret_cast<const float4*>(&u.epi.sOut[r_loc][c4]);
        *reinterpret_cast<float4*>(mixed + static_cast<size_t>(gm) * H + h0 + c4) = fv;
        if (mixed_bf16 != nullptr) {
          const __nv_bfloat162 b0 = __floats2bfloat162_rn(fv.x, fv.y);
          const __nv_bfloat162 b1 = __floats2bfloat162_rn(fv.z, fv.w);
          *reinterpret_cast<uint2*>(mixed_bf16 + static_cast<size_t>(gm) * H + h0 + c4) =
              make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
        }
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// Wave 11.4: Zero-spill 3-WG/CU (20,544 B LDS, 120 VGPRs, 0 B spill!) BN=128 BM=64 HC-Up for XN_I4 + Optional MIXED_I8!
// Reads per-32-col signed INT4 xn (47.1 MB vs 83.9 MB XN_I8!) and optionally emits coalesced uint4 per-128-col INT8 mixed (21.3 MB vs 41.9 MB BF16!).
// Grid: dim3(H / 128, (M + 63) / 64), Block: 256
template <bool OUT_I8 = false>
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(12, 12)))
#else
__global__ __launch_bounds__(256, 3)
#endif
void k_rdna35_hc_up_gate_collapse_i4h_bn128_xn_i4(
    const uint8_t* __restrict__ w_up_i4h, int32_t w_rb,
    const uint32_t* __restrict__ lo_q,     // [M, K / 8] packed H64 INT4
    const _Float16* __restrict__ lo_s,     // [M] FP16 row scale
    const uint8_t* __restrict__ xn_i4,     // [M, 4, H / 2] packed signed INT4
    const _Float16* __restrict__ xn_i4_s,  // [M, 4, H / 32] per-32-col FP16 scale
    void* __restrict__ mixed_out,          // [M, H] INT8 (OUT_I8) or BF16 (!OUT_I8)
    _Float16* __restrict__ mixed_i8_s,     // [M, H / 128] FP16 scale (when OUT_I8)
    int32_t H, int32_t K, int32_t M,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int BN = 128, RM = 2, BM = 64;
  __shared__ __align__(16) union {
    struct {
      uint32_t sLo[BM][40];   // 10,240 B
      union {
        uint32_t sW[BN][20];  // 10,240 B -> 20,480 B (+64 B telemetry = 20,544 B <= 21,760 B -> 3 WGs/CU!)
        struct {
          uint8_t  sXn[64][68];  // 4,352 B
          _Float16 sXs[64][4];   //   512 B (4 x 32-col scales per row!)
          float    sSw[BN];      //   512 B -> 5,376 B
        } ep;
      } sub;
    } loop;
    float sOut[32][132];      // 16,896 B
  } u;

  auto get_tid = []() -> int {
    int t = static_cast<int>(threadIdx.x);
#ifdef STRATA_HIP_AMD
    asm volatile("" : "+v"(t));
#endif
    return t;
  };
  const int tid0 = static_cast<int>(threadIdx.x), wid = tid0 >> 5, lane = tid0 & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  const int h0 = static_cast<int>(blockIdx.x) * BN;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int ku4 = K >> 5;
  const int sc_off = K >> 1;
  const uint4* LO4 = reinterpret_cast<const uint4*>(lo_q);
  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
  const float g_ex_lo = (sig_r.gmask & 1u) ? sig_r.g_ex_lo : -1e30f;
  const float g_ex_hi = (sig_r.gmask & 2u) ? sig_r.g_ex_hi :  1e30f;
  const float g_tl_lo = (sig_r.gmask & 4u) ? sig_r.g_tl_lo : -1e30f;
  const float g_tl_hi = (sig_r.gmask & 8u) ? sig_r.g_tl_hi :  1e30f;
  const FlatBlL1SplineBuf* __restrict__ fl =
      reinterpret_cast<const FlatBlL1SplineBuf*>(tbl.flat_l1) + sig_r.tbl_idx;
  const float inv_bw4 = sig_r.inv_bw * (static_cast<float>(kBlL1Buckets) / static_cast<float>(kFastHintBuckets));

  auto load_w_direct = [&](size_t wr0, int k4_off) {
    const int t = get_tid();
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int idx = t + i * 256;
      if (idx < BN * 5) {
        const int r = (idx * 52429) >> 18;
        const int c4 = idx - r * 5;
        *reinterpret_cast<uint4*>(&u.loop.sub.sW[r][c4 << 2]) =
            *reinterpret_cast<const uint4*>(w_up_i4h + (wr0 + r) * w_rb + ((k4_off + c4) << 4));
      }
    }
  };

  {
    const int t = get_tid();
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int idx = t + i * 256;
      if (idx < BM * 10) {
        const int r = (idx * 26215) >> 18;
        const int c4 = idx - r * 10;
        const int gm = m0 + r;
        *reinterpret_cast<uint4*>(&u.loop.sLo[r][c4 << 2]) =
            (gm < M) ? LO4[static_cast<size_t>(gm) * ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  const int gm0 = m0 + (0 * 2 + wm) * 16 + rl;
  const int gm1 = m0 + (1 * 2 + wm) * 16 + rl;
  const float sl0 = (gm0 < M) ? static_cast<float>(lo_s[gm0]) : 0.0f;
  const float sl1 = (gm1 < M) ? static_cast<float>(lo_s[gm1]) : 0.0f;
  float g_mn = 1e30f, g_mx = -1e30f;
  const int hc_dim2 = 2 * H;
  const int hc_sc = 4 * (H >> 5);
  rdna35_f32x8 acc[2][RM];
  #pragma unroll
  for (int ni = 0; ni < 2; ++ni)
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) acc[ni][mi] = {};

  #pragma unroll 1
  for (int s = 0; s < 4; ++s) {
    const size_t wr0 = static_cast<size_t>(s) * H + h0;
    load_w_direct(wr0, 0);
    __syncthreads();
    rdna35_i32x8 ig[2][RM];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni)
      #pragma unroll
      for (int mi = 0; mi < RM; ++mi) ig[ni][mi] = {};
    #pragma unroll 1
    for (int kw = 0; kw < 10; ++kw) {
      const rdna35_i32x2 va0 = *reinterpret_cast<const rdna35_i32x2*>(&u.loop.sub.sW[(wn * 2 + 0) * 16 + rl][kw * 2]);
      const rdna35_i32x2 va1 = *reinterpret_cast<const rdna35_i32x2*>(&u.loop.sub.sW[(wn * 2 + 1) * 16 + rl][kw * 2]);
      const rdna35_i32x2 vb0 = *reinterpret_cast<const rdna35_i32x2*>(&u.loop.sLo[(0 * 2 + wm) * 16 + rl][kw * 2]);
      const rdna35_i32x2 vb1 = *reinterpret_cast<const rdna35_i32x2*>(&u.loop.sLo[(1 * 2 + wm) * 16 + rl][kw * 2]);
      ig[0][0] = rdna35_wmma_iu4(va0, vb0, ig[0][0]); ig[1][0] = rdna35_wmma_iu4(va1, vb0, ig[1][0]);
      ig[0][1] = rdna35_wmma_iu4(va0, vb1, ig[0][1]); ig[1][1] = rdna35_wmma_iu4(va1, vb1, ig[1][1]);
    }
    __syncthreads();
    load_w_direct(wr0, 5);
    __syncthreads();
    #pragma unroll 1
    for (int kw = 0; kw < 10; ++kw) {
      const rdna35_i32x2 va0 = *reinterpret_cast<const rdna35_i32x2*>(&u.loop.sub.sW[(wn * 2 + 0) * 16 + rl][kw * 2]);
      const rdna35_i32x2 va1 = *reinterpret_cast<const rdna35_i32x2*>(&u.loop.sub.sW[(wn * 2 + 1) * 16 + rl][kw * 2]);
      const rdna35_i32x2 vb0 = *reinterpret_cast<const rdna35_i32x2*>(&u.loop.sLo[(0 * 2 + wm) * 16 + rl][20 + kw * 2]);
      const rdna35_i32x2 vb1 = *reinterpret_cast<const rdna35_i32x2*>(&u.loop.sLo[(1 * 2 + wm) * 16 + rl][20 + kw * 2]);
      ig[0][0] = rdna35_wmma_iu4(va0, vb0, ig[0][0]); ig[1][0] = rdna35_wmma_iu4(va1, vb0, ig[1][0]);
      ig[0][1] = rdna35_wmma_iu4(va0, vb1, ig[0][1]); ig[1][1] = rdna35_wmma_iu4(va1, vb1, ig[1][1]);
    }
    __syncthreads();
    {
      const int t = get_tid();
      if (t < BN) {
        u.loop.sub.ep.sSw[t] = static_cast<float>(*reinterpret_cast<const _Float16*>(w_up_i4h + (wr0 + t) * w_rb + sc_off));
      }
      {
        const int xr = t >> 2, xc16 = (t & 3) << 4, xgm = m0 + xr;
        *reinterpret_cast<uint4*>(&u.loop.sub.ep.sXn[xr][xc16]) = (xgm < M)
            ? *reinterpret_cast<const uint4*>(xn_i4 + static_cast<size_t>(xgm) * hc_dim2 + static_cast<size_t>(s) * (H >> 1) + (h0 >> 1) + xc16)
            : make_uint4(0u, 0u, 0u, 0u);
      }
      if (t < 64) {
        const int xgm = m0 + t;
        *reinterpret_cast<uint2*>(&u.loop.sub.ep.sXs[t][0]) = (xgm < M)
            ? *reinterpret_cast<const uint2*>(xn_i4_s + static_cast<size_t>(xgm) * hc_sc + static_cast<size_t>(s) * (H >> 5) + (h0 >> 5))
            : make_uint2(0u, 0u);
      }
    }
    __syncthreads();

    auto do_tile = [&](int mi, int ni, rdna35_i32x8 igv, rdna35_f32x8& ac, float slm) {
      const int r_loc = (mi * 2 + wm) * 16 + rl;
      const float xs = static_cast<float>(u.loop.sub.ep.sXs[r_loc][wn]);
      const uint32_t* xp = reinterpret_cast<const uint32_t*>(u.loop.sub.ep.sXn[r_loc] + (wn * 2 + ni) * 8);
      const int sh_p = par * 4;
      #pragma unroll 1
      for (int h2 = 0; h2 < 2; ++h2) {
        const uint32_t wx = xp[h2];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int jj = h2 * 4 + j;
          const int col = (wn * 2 + ni) * 16 + jj * 2 + par;
          const float g = static_cast<float>(igv[jj]) * (slm * u.loop.sub.ep.sSw[col]);
          g_mn = fminf(g_mn, g);
          g_mx = fmaxf(g_mx, g);
          const int br = __float2int_rz((g - sig_r.k_min) * inv_bw4) + 1;
          const int bv = (g <= sig_r.k_min) ? 0 : ((g >= sig_r.k_max) ? (kBlL1Buckets + 1) : min(max(br, 1), kBlL1Buckets));
          const float4 sb = __ldg(&fl->sb01[bv]);
          const float k1a = __ldg(&fl->k1[bv]);
          const bool hi = (g >= k1a);
          const float sg = fmaf(g, hi ? sb.z : sb.x, hi ? sb.w : sb.y);
          const int32_t q = static_cast<int32_t>(wx << (28 - (j * 8 + sh_p))) >> 28;
          ac[jj] = fmaf(static_cast<float>(q) * xs, sg, ac[jj]);
        }
      }
    };
    do_tile(0, 0, ig[0][0], acc[0][0], sl0);
    do_tile(0, 1, ig[1][0], acc[1][0], sl0);
    do_tile(1, 0, ig[0][1], acc[0][1], sl1);
    do_tile(1, 1, ig[1][1], acc[1][1], sl1);
    __syncthreads();
  }

  #pragma unroll
  for (int mi = 0; mi < RM; ++mi) {
    if (mi > 0) __syncthreads();
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni)
      #pragma unroll
      for (int j = 0; j < 8; ++j)
        u.sOut[wm * 16 + rl][(wn * 2 + ni) * 16 + j * 2 + par] = acc[ni][mi][j] * 0.25f;
    __syncthreads();
    const int t = get_tid();
    if constexpr (OUT_I8) {
      // 32 rows x 128 cols -> 32 groups of 8 lanes = 1 single pass, coalesced uint4 (16B/lane)!
      const int g8 = t >> 3, l8 = t & 7;
      const int gm = m0 + mi * 32 + g8;
      if (gm < M) {
        const float4 f0 = *reinterpret_cast<const float4*>(&u.sOut[g8][l8 * 16 +  0]);
        const float4 f1 = *reinterpret_cast<const float4*>(&u.sOut[g8][l8 * 16 +  4]);
        const float4 f2 = *reinterpret_cast<const float4*>(&u.sOut[g8][l8 * 16 +  8]);
        const float4 f3 = *reinterpret_cast<const float4*>(&u.sOut[g8][l8 * 16 + 12]);
        float am = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w))),
                         fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
        am = fmaxf(am, fmaxf(fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))),
                             fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w)))));
        am = fmaxf(am, __shfl_xor(am, 4, 8));
        am = fmaxf(am, __shfl_xor(am, 2, 8));
        am = fmaxf(am, __shfl_xor(am, 1, 8));
        const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f), isc = 1.0f / sc;
        auto pk4 = [&](const float4& fv) -> uint32_t {
          return (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(fv.x * isc, -127.0f), 127.0f))) & 0xFFu) |
                ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(fv.y * isc, -127.0f), 127.0f))) & 0xFFu) << 8) |
                ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(fv.z * isc, -127.0f), 127.0f))) & 0xFFu) << 16) |
                ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(fv.w * isc, -127.0f), 127.0f))) & 0xFFu) << 24);
        };
        *reinterpret_cast<uint4*>(reinterpret_cast<int8_t*>(mixed_out) + static_cast<size_t>(gm) * H + h0 + l8 * 16) =
            make_uint4(pk4(f0), pk4(f1), pk4(f2), pk4(f3));
        if (l8 == 0) mixed_i8_s[static_cast<size_t>(gm) * (H >> 7) + (h0 >> 7)] = static_cast<_Float16>(sc);
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = t + i * 256, rr = idx >> 4, cc = (idx & 15) << 3;
        const int gm = m0 + mi * 32 + rr;
        if (gm < M) {
          const float4 f0 = *reinterpret_cast<const float4*>(&u.sOut[rr][cc]);
          const float4 f1 = *reinterpret_cast<const float4*>(&u.sOut[rr][cc + 4]);
          const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
          const __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
          const __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
          const __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
          *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(mixed_out) + static_cast<size_t>(gm) * H + h0 + cc) =
              make_uint4(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
                         *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3));
        }
      }
    }
  }
  if (is_neutr) {
    const float ex = fmaxf(g_ex_lo - g_mn, 0.0f) + fmaxf(g_mx - g_ex_hi, 0.0f);
    const float tl = fmaxf(g_tl_lo - g_mn, 0.0f) + fmaxf(g_mx - g_tl_hi, 0.0f);
    cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
  }
}

// 320-Thread (10 Warps = 10 x H256 = 2560!) Fused HC Combine + RMSNorm + Optional Inject + INT8/INT4/FP16 xn + I4_H!
// Emits INT8 xn_i8 (42 MB vs 84 MB FP16!) or per-32-col INT4 xn_i4 (23.6 MB!) + FP16-packed h_o!
// Grid: M, Block: 320 (requires H == 2560, hc == 4)
template <bool XN_I4 = false>
__global__ __launch_bounds__(320)
void k_rdna35_hc_combine_rmsnorm_i4h_320(
    float* __restrict__ res_hc,
    __nv_bfloat16* __restrict__ res_hc_bf16,
    const float* __restrict__ block_out,
    const __half* __restrict__ block_out_h,
    const float* __restrict__ inject,
    const float* __restrict__ next_gamma,
    _Float16* __restrict__ xn_h,
    uint32_t* __restrict__ xn_q,
    _Float16* __restrict__ xn_s,
    const __nv_bfloat16* __restrict__ w_inj_bf16,
    float* __restrict__ inject_out,
    float eps, int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    int8_t* __restrict__ xn_i8 = nullptr,
    _Float16* __restrict__ xn_i8_s = nullptr) {
  constexpr int H = 2560, HC = 4, HC_DIM = 10240;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  __shared__ float s_ws[HC], s_sq[HC][10], s_am[HC][10], s_ir[HC], s_sc8[HC], s_inj[HC][10], s_am_row[10];

  if (tid < HC) {
    float ex_i = 0.0f, tl_i = 0.0f;
    const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
    s_ws[tid] = 2.0f * eval1_sigmoid_bl_l1_nofb(is_neutr, inject[static_cast<size_t>(m) * HC + tid], sig_r, tbl, &ex_i, &tl_i);
    if (is_neutr) {
      if (ex_i != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex_i);
      if (tl_i != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl_i);
    }
  }
  __syncthreads();

  const int c0 = wid * 256 + lane * 8;
  float b[8];
  if (block_out_h != nullptr) {
    const uint4 bu = *reinterpret_cast<const uint4*>(block_out_h + static_cast<size_t>(m) * H + c0);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&bu.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&bu.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&bu.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&bu.w));
    b[0] = f0.x; b[1] = f0.y; b[2] = f1.x; b[3] = f1.y;
    b[4] = f2.x; b[5] = f2.y; b[6] = f3.x; b[7] = f3.y;
  } else {
    const float4 b0 = *reinterpret_cast<const float4*>(block_out + static_cast<size_t>(m) * H + c0);
    const float4 b1 = *reinterpret_cast<const float4*>(block_out + static_cast<size_t>(m) * H + c0 + 4);
    b[0] = b0.x; b[1] = b0.y; b[2] = b0.z; b[3] = b0.w;
    b[4] = b1.x; b[5] = b1.y; b[6] = b1.z; b[7] = b1.w;
  }

  const bool do_inj = (w_inj_bf16 != nullptr && inject_out != nullptr);
  const bool do_i8  = (xn_i8 != nullptr && xn_i8_s != nullptr);
  float inj_acc[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
  float ex_r = 0.0f, tl_r = 0.0f;
  uint4 h_o0 = make_uint4(0u, 0u, 0u, 0u), h_o1 = h_o0, h_o2 = h_o0, h_o3 = h_o0;
  float am_row = 0.0f;

  if (res_hc_bf16 != nullptr) {
    // Wave 9/11.2 Prefill Rocket: 2-Barrier Parallel-Stream Combine + RMSNorm + INT8/FP16 + FWHT (named r_pk0..3 -> 0 LDS alloca!)
    uint4 r_pk0, r_pk1, r_pk2, r_pk3;
    auto stage1_s = [&](int s, uint4& r_out) {
      const float ws = s_ws[s];
      const size_t off = (static_cast<size_t>(m) * HC + s) * H + c0;
      const uint4 ru = *reinterpret_cast<const uint4*>(res_hc_bf16 + off);
      const float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
      const float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
      const float2 r2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.z));
      const float2 r3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.w));
      const float v0 = fmaf(b[0], ws, r0.x), v1 = fmaf(b[1], ws, r0.y);
      const float v2 = fmaf(b[2], ws, r1.x), v3 = fmaf(b[3], ws, r1.y);
      const float v4 = fmaf(b[4], ws, r2.x), v5 = fmaf(b[5], ws, r2.y);
      const float v6 = fmaf(b[6], ws, r3.x), v7 = fmaf(b[7], ws, r3.y);
      const __nv_bfloat162 o0 = __floats2bfloat162_rn(v0, v1);
      const __nv_bfloat162 o1 = __floats2bfloat162_rn(v2, v3);
      const __nv_bfloat162 o2 = __floats2bfloat162_rn(v4, v5);
      const __nv_bfloat162 o3 = __floats2bfloat162_rn(v6, v7);
      const uint4 opk = make_uint4(
          *reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1),
          *reinterpret_cast<const uint32_t*>(&o2), *reinterpret_cast<const uint32_t*>(&o3));
      *reinterpret_cast<uint4*>(res_hc_bf16 + off) = opk;
      r_out = opk;
      float sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
                 fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7)))))));
      sq = warp_reduce_sum(sq);
      float am_vg = 0.0f;
      if constexpr (!XN_I4) {
        if (do_i8) {
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * H + c0));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * H + c0 + 4));
          am_vg = fmaxf(fmaxf(fmaxf(fabsf(v0 * g0.x), fabsf(v1 * g0.y)), fmaxf(fabsf(v2 * g0.z), fabsf(v3 * g0.w))),
                        fmaxf(fmaxf(fabsf(v4 * g1.x), fabsf(v5 * g1.y)), fmaxf(fabsf(v6 * g1.z), fabsf(v7 * g1.w))));
          #pragma unroll
          for (int d = 16; d > 0; d >>= 1) am_vg = fmaxf(am_vg, __shfl_xor(am_vg, d, 32));
        }
      }
      if (lane == 0) { s_sq[s][wid] = sq; s_am[s][wid] = am_vg; }
    };
    stage1_s(0, r_pk0);
    stage1_s(1, r_pk1);
    stage1_s(2, r_pk2);
    stage1_s(3, r_pk3);
    __syncthreads();
    if (tid < HC) {
      float tot = 0.0f, ta = 0.0f;
      #pragma unroll
      for (int w = 0; w < 10; ++w) { tot += s_sq[tid][w]; if constexpr (!XN_I4) ta = fmaxf(ta, s_am[tid][w]); }
      float ex_l = 0.0f, tl_l = 0.0f;
      const float ir = eval_rsqrt(is_neutr, tbl, tot * (1.0f / static_cast<float>(H)) + eps, &ex_l, &tl_l);
      s_ir[tid] = ir;
      if constexpr (!XN_I4) {
        if (do_i8) {
          const float sc8 = fmaxf(ta * ir * (1.0f / 127.0f), 1e-8f);
          s_sc8[tid] = sc8;
          xn_i8_s[static_cast<size_t>(m) * HC + tid] = static_cast<_Float16>(sc8);
        }
      }
      if (is_neutr) {
        if (ex_l != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex_l);
        if (tl_l != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl_l);
      }
    }
    __syncthreads();
    auto stage2_s = [&](int s, uint4 ru, uint4& h_dst) {
      const size_t off = (static_cast<size_t>(m) * HC + s) * H + c0;
      const float ir = s_ir[s];
      const float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
      const float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
      const float2 r2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.z));
      const float2 r3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.w));
      const float4 g0 = __ldg(reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * H + c0));
      const float4 g1 = __ldg(reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * H + c0 + 4));
      float o[8] = {
        r0.x * ir * g0.x, r0.y * ir * g0.y, r1.x * ir * g0.z, r1.y * ir * g0.w,
        r2.x * ir * g1.x, r2.y * ir * g1.y, r3.x * ir * g1.z, r3.y * ir * g1.w
      };
      if constexpr (XN_I4) {
        // Wave 11.4: Per-32-col signed INT4 (4 consecutive lanes = 32 cols!) -> 47.1 MB vs 83.9 MB XN_I8!
        float am8 = fmaxf(fmaxf(fmaxf(fabsf(o[0]), fabsf(o[1])), fmaxf(fabsf(o[2]), fabsf(o[3]))),
                          fmaxf(fmaxf(fabsf(o[4]), fabsf(o[5])), fmaxf(fabsf(o[6]), fabsf(o[7]))));
        am8 = fmaxf(am8, __shfl_xor(am8, 1, 32));
        am8 = fmaxf(am8, __shfl_xor(am8, 2, 32));
        const float sc4 = fmaxf(am8 * (1.0f / 7.0f), 1e-8f), isc4 = 1.0f / sc4;
        uint32_t pk4 = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          pk4 |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[i] * isc4, -7.0f), 7.0f))) & 0xFu) << (i * 4);
        }
        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(xn_i8) + (off >> 1)) = pk4;
        if ((lane & 3) == 0) xn_i8_s[off >> 5] = static_cast<_Float16>(sc4);
      } else if (do_i8) {
        const float isc8 = 1.0f / s_sc8[s];
        const uint32_t q0 = (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[0] * isc8, -127.0f), 127.0f))) & 0xFFu) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[1] * isc8, -127.0f), 127.0f))) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[2] * isc8, -127.0f), 127.0f))) & 0xFFu) << 16) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[3] * isc8, -127.0f), 127.0f))) & 0xFFu) << 24);
        const uint32_t q1 = (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[4] * isc8, -127.0f), 127.0f))) & 0xFFu) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[5] * isc8, -127.0f), 127.0f))) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[6] * isc8, -127.0f), 127.0f))) & 0xFFu) << 16) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[7] * isc8, -127.0f), 127.0f))) & 0xFFu) << 24);
        *reinterpret_cast<uint2*>(xn_i8 + off) = make_uint2(q0, q1);
      } else {
        const __half2 h0 = __floats2half2_rn(fminf(fmaxf(o[0], -65000.0f), 65000.0f), fminf(fmaxf(o[1], -65000.0f), 65000.0f));
        const __half2 h1 = __floats2half2_rn(fminf(fmaxf(o[2], -65000.0f), 65000.0f), fminf(fmaxf(o[3], -65000.0f), 65000.0f));
        const __half2 h2 = __floats2half2_rn(fminf(fmaxf(o[4], -65000.0f), 65000.0f), fminf(fmaxf(o[5], -65000.0f), 65000.0f));
        const __half2 h3 = __floats2half2_rn(fminf(fmaxf(o[6], -65000.0f), 65000.0f), fminf(fmaxf(o[7], -65000.0f), 65000.0f));
        *reinterpret_cast<uint4*>(xn_h + off) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
      }
      if (do_inj) {
        #pragma unroll
        for (int r = 0; r < HC; ++r) {
          const uint4 wu = __ldg(reinterpret_cast<const uint4*>(
              w_inj_bf16 + static_cast<size_t>(r) * HC_DIM + static_cast<size_t>(s) * H + c0));
          const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
          const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
          const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
          const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
          inj_acc[r] = fmaf(o[0], w0.x, fmaf(o[1], w0.y, fmaf(o[2], w1.x, fmaf(o[3], w1.y,
                       fmaf(o[4], w2.x, fmaf(o[5], w2.y, fmaf(o[6], w3.x, fmaf(o[7], w3.y, inj_acc[r]))))))));
        }
      }
      rdna35_warp_fwht_256(o, lane);
      #pragma unroll
      for (int i = 0; i < 8; ++i) am_row = fmaxf(am_row, fabsf(o[i]));
      const __half2 p0 = __floats2half2_rn(fminf(fmaxf(o[0], -65000.0f), 65000.0f), fminf(fmaxf(o[1], -65000.0f), 65000.0f));
      const __half2 p1 = __floats2half2_rn(fminf(fmaxf(o[2], -65000.0f), 65000.0f), fminf(fmaxf(o[3], -65000.0f), 65000.0f));
      const __half2 p2 = __floats2half2_rn(fminf(fmaxf(o[4], -65000.0f), 65000.0f), fminf(fmaxf(o[5], -65000.0f), 65000.0f));
      const __half2 p3 = __floats2half2_rn(fminf(fmaxf(o[6], -65000.0f), 65000.0f), fminf(fmaxf(o[7], -65000.0f), 65000.0f));
      h_dst = make_uint4(
          *reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1),
          *reinterpret_cast<const uint32_t*>(&p2), *reinterpret_cast<const uint32_t*>(&p3));
    };
    stage2_s(0, r_pk0, h_o0);
    stage2_s(1, r_pk1, h_o1);
    stage2_s(2, r_pk2, h_o2);
    stage2_s(3, r_pk3, h_o3);
  } else {
    #pragma unroll 1
    for (int s = 0; s < HC; ++s) {
      const float ws = s_ws[s];
      const size_t off = (static_cast<size_t>(m) * HC + s) * H + c0;
      const float4 r0 = *reinterpret_cast<const float4*>(res_hc + off);
      const float4 r1 = *reinterpret_cast<const float4*>(res_hc + off + 4);
      float v[8] = {
        fmaf(b[0], ws, r0.x), fmaf(b[1], ws, r0.y), fmaf(b[2], ws, r0.z), fmaf(b[3], ws, r0.w),
        fmaf(b[4], ws, r1.x), fmaf(b[5], ws, r1.y), fmaf(b[6], ws, r1.z), fmaf(b[7], ws, r1.w)
      };
      *reinterpret_cast<float4*>(res_hc + off)     = make_float4(v[0], v[1], v[2], v[3]);
      *reinterpret_cast<float4*>(res_hc + off + 4) = make_float4(v[4], v[5], v[6], v[7]);
      float sq = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], fmaf(v[3], v[3],
                 fmaf(v[4], v[4], fmaf(v[5], v[5], fmaf(v[6], v[6], v[7] * v[7])))))));
      sq = warp_reduce_sum(sq);
      if (lane == 0) s_sq[s][wid] = sq;
      __syncthreads();
      if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 10; ++w) tot += s_sq[s][w];
        s_ir[s] = eval_rsqrt(is_neutr, tbl, tot * (1.0f / static_cast<float>(H)) + eps, &ex_r, &tl_r);
      }
      __syncthreads();
      const float ir = s_ir[s];
      const float4 g0 = __ldg(reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * H + c0));
      const float4 g1 = __ldg(reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * H + c0 + 4));
      float o[8] = {
        v[0] * ir * g0.x, v[1] * ir * g0.y, v[2] * ir * g0.z, v[3] * ir * g0.w,
        v[4] * ir * g1.x, v[5] * ir * g1.y, v[6] * ir * g1.z, v[7] * ir * g1.w
      };
      if (do_i8) {
        float am_s = fmaxf(fmaxf(fmaxf(fabsf(o[0]), fabsf(o[1])), fmaxf(fabsf(o[2]), fabsf(o[3]))),
                           fmaxf(fmaxf(fabsf(o[4]), fabsf(o[5])), fmaxf(fabsf(o[6]), fabsf(o[7]))));
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) am_s = fmaxf(am_s, __shfl_xor(am_s, d, 32));
        if (lane == 0) s_am[s][wid] = am_s;
        __syncthreads();
        float sm = s_am[s][0];
        #pragma unroll
        for (int w = 1; w < 10; ++w) sm = fmaxf(sm, s_am[s][w]);
        const float sc8 = fmaxf(sm * (1.0f / 127.0f), 1e-8f);
        const float isc8 = 1.0f / sc8;
        if (tid == 0) xn_i8_s[static_cast<size_t>(m) * HC + s] = static_cast<_Float16>(sc8);
        const uint32_t q0 = (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[0] * isc8, -127.0f), 127.0f))) & 0xFFu) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[1] * isc8, -127.0f), 127.0f))) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[2] * isc8, -127.0f), 127.0f))) & 0xFFu) << 16) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[3] * isc8, -127.0f), 127.0f))) & 0xFFu) << 24);
        const uint32_t q1 = (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[4] * isc8, -127.0f), 127.0f))) & 0xFFu) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[5] * isc8, -127.0f), 127.0f))) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[6] * isc8, -127.0f), 127.0f))) & 0xFFu) << 16) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[7] * isc8, -127.0f), 127.0f))) & 0xFFu) << 24);
        *reinterpret_cast<uint2*>(xn_i8 + off) = make_uint2(q0, q1);
      } else {
        const __half2 h0 = __floats2half2_rn(fminf(fmaxf(o[0], -65000.0f), 65000.0f), fminf(fmaxf(o[1], -65000.0f), 65000.0f));
        const __half2 h1 = __floats2half2_rn(fminf(fmaxf(o[2], -65000.0f), 65000.0f), fminf(fmaxf(o[3], -65000.0f), 65000.0f));
        const __half2 h2 = __floats2half2_rn(fminf(fmaxf(o[4], -65000.0f), 65000.0f), fminf(fmaxf(o[5], -65000.0f), 65000.0f));
        const __half2 h3 = __floats2half2_rn(fminf(fmaxf(o[6], -65000.0f), 65000.0f), fminf(fmaxf(o[7], -65000.0f), 65000.0f));
        *reinterpret_cast<uint4*>(xn_h + off) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
      }
      if (do_inj) {
        #pragma unroll
        for (int r = 0; r < HC; ++r) {
          const uint4 wu = __ldg(reinterpret_cast<const uint4*>(
              w_inj_bf16 + static_cast<size_t>(r) * HC_DIM + static_cast<size_t>(s) * H + c0));
          const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
          const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
          const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
          const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
          inj_acc[r] = fmaf(o[0], w0.x, fmaf(o[1], w0.y, fmaf(o[2], w1.x, fmaf(o[3], w1.y,
                       fmaf(o[4], w2.x, fmaf(o[5], w2.y, fmaf(o[6], w3.x, fmaf(o[7], w3.y, inj_acc[r]))))))));
        }
      }
      rdna35_warp_fwht_256(o, lane);
      #pragma unroll
      for (int i = 0; i < 8; ++i) am_row = fmaxf(am_row, fabsf(o[i]));
      const __half2 p0 = __floats2half2_rn(fminf(fmaxf(o[0], -65000.0f), 65000.0f), fminf(fmaxf(o[1], -65000.0f), 65000.0f));
      const __half2 p1 = __floats2half2_rn(fminf(fmaxf(o[2], -65000.0f), 65000.0f), fminf(fmaxf(o[3], -65000.0f), 65000.0f));
      const __half2 p2 = __floats2half2_rn(fminf(fmaxf(o[4], -65000.0f), 65000.0f), fminf(fmaxf(o[5], -65000.0f), 65000.0f));
      const __half2 p3 = __floats2half2_rn(fminf(fmaxf(o[6], -65000.0f), 65000.0f), fminf(fmaxf(o[7], -65000.0f), 65000.0f));
      const uint4 pk_h = make_uint4(
          *reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1),
          *reinterpret_cast<const uint32_t*>(&p2), *reinterpret_cast<const uint32_t*>(&p3));
      if (s == 0) h_o0 = pk_h;
      else if (s == 1) h_o1 = pk_h;
      else if (s == 2) h_o2 = pk_h;
      else h_o3 = pk_h;
    }
  }
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) am_row = fmaxf(am_row, __shfl_xor(am_row, d, 32));
  if (lane == 0) s_am_row[wid] = am_row;
  __syncthreads();
  float glob_am = s_am_row[0];
  #pragma unroll
  for (int w = 1; w < 10; ++w) glob_am = fmaxf(glob_am, s_am_row[w]);
  const float sc = fmaxf((glob_am * 0.85f) * (1.0f / 7.0f), 1e-8f);
  const float isc = 1.0f / sc;
  #pragma unroll
  for (int s = 0; s < HC; ++s) {
    const uint4 hp = (s == 0) ? h_o0 : ((s == 1) ? h_o1 : ((s == 2) ? h_o2 : h_o3));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hp.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hp.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hp.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&hp.w));
    const float ho[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
    uint32_t pk = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(ho[i] * isc, -7.0f), 7.0f));
      pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    xn_q[(static_cast<size_t>(m) * HC + s) * (H >> 3) + (wid << 5) + lane] = pk;
    if (lane == 0) xn_s[(static_cast<size_t>(m) * HC + s) * 10 + wid] = static_cast<_Float16>(sc);
  }

  if (do_inj) {
    #pragma unroll
    for (int r = 0; r < HC; ++r) {
      const float vr = warp_reduce_sum(inj_acc[r]);
      if (lane == 0) s_inj[r][wid] = vr;
    }
    __syncthreads();
    if (tid < HC) {
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < 10; ++w) tot += s_inj[tid][w];
      inject_out[static_cast<size_t>(m) * HC + tid] = tot * 0.25f;
    }
  }
  if (is_neutr && tid == 0) {
    if (ex_r != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex_r);
    if (tl_r != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl_r);
  }
}

// 320-Thread (10 Warps = 10 x H256 = 2560!) Fused MoE Weighted Reduce + Shexp + HC Combine + RMSNorm + Inject + INT8/INT4/FP16 + I4_H!
// Grid: M, Block: 320 (requires H == 2560, hc == 4, n_exp_used <= 16)
template <bool XN_I4 = false>
__global__ __launch_bounds__(320)
void k_rdna35_moe_shexp_hc_combine_rmsnorm_i4h_320(
    const float* __restrict__ moe_down_tmp,
    const float* __restrict__ sel_weights,
    const float* __restrict__ shexp_out,
    const __half* __restrict__ shexp_out_h,
    const float* __restrict__ shexp_gate_s,
    const float* __restrict__ inject,
    float* __restrict__ res_hc,
    __nv_bfloat16* __restrict__ res_hc_bf16,
    const float* __restrict__ next_gamma,
    _Float16* __restrict__ xn_h,
    uint32_t* __restrict__ xn_q,
    _Float16* __restrict__ xn_s,
    const __nv_bfloat16* __restrict__ w_inj_bf16,
    float* __restrict__ inject_out,
    int32_t n_exp_used, bool moe_down_is_f16,
    float eps, int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    int8_t* __restrict__ xn_i8 = nullptr,
    _Float16* __restrict__ xn_i8_s = nullptr,
    const _Float16* __restrict__ moe_down_i8_s = nullptr,
    bool moe_down_is_i4 = false) {
  constexpr int H = 2560, HC = 4, HC_DIM = 10240;
  const int m = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  __shared__ float s_w[16], s_ws[HC], s_sg, s_sq[HC][10], s_am[HC][10], s_ir[HC], s_sc8[HC], s_inj[HC][10], s_am_row[10];

  if (tid < n_exp_used) s_w[tid] = sel_weights ? sel_weights[static_cast<size_t>(m) * n_exp_used + tid] : 1.0f;
  if (tid < HC) {
    float ex_i = 0.0f, tl_i = 0.0f;
    const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
    s_ws[tid] = 2.0f * eval1_sigmoid_bl_l1_nofb(is_neutr, inject[static_cast<size_t>(m) * HC + tid], sig_r, tbl, &ex_i, &tl_i);
    if (is_neutr) {
      if (ex_i != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex_i);
      if (tl_i != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl_i);
    }
  }
  if (tid == 0) s_sg = shexp_gate_s[m];
  __syncthreads();

  const int c0 = wid * 256 + lane * 8;
  const float sg = s_sg;
  float b[8];
  if (shexp_out_h != nullptr) {
    const uint4 su = *reinterpret_cast<const uint4*>(shexp_out_h + static_cast<size_t>(m) * H + c0);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&su.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&su.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&su.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&su.w));
    b[0] = f0.x * sg; b[1] = f0.y * sg; b[2] = f1.x * sg; b[3] = f1.y * sg;
    b[4] = f2.x * sg; b[5] = f2.y * sg; b[6] = f3.x * sg; b[7] = f3.y * sg;
  } else {
    const float4 s0 = *reinterpret_cast<const float4*>(shexp_out + static_cast<size_t>(m) * H + c0);
    const float4 s1 = *reinterpret_cast<const float4*>(shexp_out + static_cast<size_t>(m) * H + c0 + 4);
    b[0] = s0.x * sg; b[1] = s0.y * sg; b[2] = s0.z * sg; b[3] = s0.w * sg;
    b[4] = s1.x * sg; b[5] = s1.y * sg; b[6] = s1.z * sg; b[7] = s1.w * sg;
  }

  if (moe_down_i8_s != nullptr && moe_down_is_i4) {
    const uint8_t* md_i4 = reinterpret_cast<const uint8_t*>(moe_down_tmp) + static_cast<size_t>(m * n_exp_used) * (H >> 1) + (c0 >> 1);
    const _Float16* ms_i4 = moe_down_i8_s + static_cast<size_t>(m * n_exp_used) * (H >> 5) + (c0 >> 5);
    int k = 0;
    #pragma unroll 1
    for (; k + 3 < n_exp_used; k += 4) {
      const float wk0 = s_w[k + 0], wk1 = s_w[k + 1], wk2 = s_w[k + 2], wk3 = s_w[k + 3];
      const float wsc0 = (wk0 != 0.0f) ? (wk0 * static_cast<float>(ms_i4[static_cast<size_t>(k + 0) * (H >> 5)])) : 0.0f;
      const float wsc1 = (wk1 != 0.0f) ? (wk1 * static_cast<float>(ms_i4[static_cast<size_t>(k + 1) * (H >> 5)])) : 0.0f;
      const float wsc2 = (wk2 != 0.0f) ? (wk2 * static_cast<float>(ms_i4[static_cast<size_t>(k + 2) * (H >> 5)])) : 0.0f;
      const float wsc3 = (wk3 != 0.0f) ? (wk3 * static_cast<float>(ms_i4[static_cast<size_t>(k + 3) * (H >> 5)])) : 0.0f;
      const uint32_t q0 = (wk0 != 0.0f) ? *reinterpret_cast<const uint32_t*>(md_i4 + static_cast<size_t>(k + 0) * (H >> 1)) : 0u;
      const uint32_t q1 = (wk1 != 0.0f) ? *reinterpret_cast<const uint32_t*>(md_i4 + static_cast<size_t>(k + 1) * (H >> 1)) : 0u;
      const uint32_t q2 = (wk2 != 0.0f) ? *reinterpret_cast<const uint32_t*>(md_i4 + static_cast<size_t>(k + 2) * (H >> 1)) : 0u;
      const uint32_t q3 = (wk3 != 0.0f) ? *reinterpret_cast<const uint32_t*>(md_i4 + static_cast<size_t>(k + 3) * (H >> 1)) : 0u;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int sh = 28 - i * 4;
        b[i] = fmaf(wsc0, static_cast<float>(static_cast<int32_t>(q0 << sh) >> 28),
               fmaf(wsc1, static_cast<float>(static_cast<int32_t>(q1 << sh) >> 28),
               fmaf(wsc2, static_cast<float>(static_cast<int32_t>(q2 << sh) >> 28),
               fmaf(wsc3, static_cast<float>(static_cast<int32_t>(q3 << sh) >> 28), b[i]))));
      }
    }
    #pragma unroll 1
    for (; k < n_exp_used; ++k) {
      const float wk = s_w[k];
      if (wk != 0.0f) {
        const float wsc = wk * static_cast<float>(ms_i4[static_cast<size_t>(k) * (H >> 5)]);
        const uint32_t q8 = *reinterpret_cast<const uint32_t*>(md_i4 + static_cast<size_t>(k) * (H >> 1));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          b[i] = fmaf(wsc, static_cast<float>(static_cast<int32_t>(q8 << (28 - i * 4)) >> 28), b[i]);
        }
      }
    }
  } else if (moe_down_i8_s != nullptr) {
    const int8_t* md_i8 = reinterpret_cast<const int8_t*>(moe_down_tmp) + static_cast<size_t>(m * n_exp_used) * H + c0;
    const _Float16* ms_i8 = moe_down_i8_s + static_cast<size_t>(m * n_exp_used) * (H >> 5) + (c0 >> 5);
    int k = 0;
    #pragma unroll 1
    for (; k + 3 < n_exp_used; k += 4) {
      const float wk0 = s_w[k + 0], wk1 = s_w[k + 1], wk2 = s_w[k + 2], wk3 = s_w[k + 3];
      const float wsc0 = (wk0 != 0.0f) ? (wk0 * static_cast<float>(ms_i8[static_cast<size_t>(k + 0) * (H >> 5)])) : 0.0f;
      const float wsc1 = (wk1 != 0.0f) ? (wk1 * static_cast<float>(ms_i8[static_cast<size_t>(k + 1) * (H >> 5)])) : 0.0f;
      const float wsc2 = (wk2 != 0.0f) ? (wk2 * static_cast<float>(ms_i8[static_cast<size_t>(k + 2) * (H >> 5)])) : 0.0f;
      const float wsc3 = (wk3 != 0.0f) ? (wk3 * static_cast<float>(ms_i8[static_cast<size_t>(k + 3) * (H >> 5)])) : 0.0f;
      union { uint2 u2; int8_t b8[8]; } d0, d1, d2, d3;
      d0.u2 = (wk0 != 0.0f) ? *reinterpret_cast<const uint2*>(md_i8 + static_cast<size_t>(k + 0) * H) : make_uint2(0u, 0u);
      d1.u2 = (wk1 != 0.0f) ? *reinterpret_cast<const uint2*>(md_i8 + static_cast<size_t>(k + 1) * H) : make_uint2(0u, 0u);
      d2.u2 = (wk2 != 0.0f) ? *reinterpret_cast<const uint2*>(md_i8 + static_cast<size_t>(k + 2) * H) : make_uint2(0u, 0u);
      d3.u2 = (wk3 != 0.0f) ? *reinterpret_cast<const uint2*>(md_i8 + static_cast<size_t>(k + 3) * H) : make_uint2(0u, 0u);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        b[i] = fmaf(wsc0, static_cast<float>(d0.b8[i]),
               fmaf(wsc1, static_cast<float>(d1.b8[i]),
               fmaf(wsc2, static_cast<float>(d2.b8[i]),
               fmaf(wsc3, static_cast<float>(d3.b8[i]), b[i]))));
      }
    }
    #pragma unroll 1
    for (; k < n_exp_used; ++k) {
      const float wk = s_w[k];
      if (wk != 0.0f) {
        const float wsc = wk * static_cast<float>(ms_i8[static_cast<size_t>(k) * (H >> 5)]);
        union { uint2 u2; int8_t b8[8]; } d8;
        d8.u2 = *reinterpret_cast<const uint2*>(md_i8 + static_cast<size_t>(k) * H);
        #pragma unroll
        for (int i = 0; i < 8; ++i) b[i] = fmaf(wsc, static_cast<float>(d8.b8[i]), b[i]);
      }
    }
  } else if (moe_down_is_f16) {
    const _Float16* md_h = reinterpret_cast<const _Float16*>(moe_down_tmp) + static_cast<size_t>(m * n_exp_used) * H + c0;
    #pragma unroll 1
    for (int k = 0; k < n_exp_used; ++k) {
      const float wk = s_w[k];
      if (wk != 0.0f) {
        const uint4 du = *reinterpret_cast<const uint4*>(md_h + static_cast<size_t>(k) * H);
        const float2 d0 = __half22float2(*reinterpret_cast<const __half2*>(&du.x));
        const float2 d1 = __half22float2(*reinterpret_cast<const __half2*>(&du.y));
        const float2 d2 = __half22float2(*reinterpret_cast<const __half2*>(&du.z));
        const float2 d3 = __half22float2(*reinterpret_cast<const __half2*>(&du.w));
        b[0] = fmaf(wk, d0.x, b[0]); b[1] = fmaf(wk, d0.y, b[1]);
        b[2] = fmaf(wk, d1.x, b[2]); b[3] = fmaf(wk, d1.y, b[3]);
        b[4] = fmaf(wk, d2.x, b[4]); b[5] = fmaf(wk, d2.y, b[5]);
        b[6] = fmaf(wk, d3.x, b[6]); b[7] = fmaf(wk, d3.y, b[7]);
      }
    }
  } else {
    const float* md_f = moe_down_tmp + static_cast<size_t>(m * n_exp_used) * H + c0;
    #pragma unroll 1
    for (int k = 0; k < n_exp_used; ++k) {
      const float wk = s_w[k];
      if (wk != 0.0f) {
        const float4 d0 = *reinterpret_cast<const float4*>(md_f + static_cast<size_t>(k) * H);
        const float4 d1 = *reinterpret_cast<const float4*>(md_f + static_cast<size_t>(k) * H + 4);
        b[0] = fmaf(wk, d0.x, b[0]); b[1] = fmaf(wk, d0.y, b[1]);
        b[2] = fmaf(wk, d0.z, b[2]); b[3] = fmaf(wk, d0.w, b[3]);
        b[4] = fmaf(wk, d1.x, b[4]); b[5] = fmaf(wk, d1.y, b[5]);
        b[6] = fmaf(wk, d1.z, b[6]); b[7] = fmaf(wk, d1.w, b[7]);
      }
    }
  }

  const bool do_inj = (w_inj_bf16 != nullptr && inject_out != nullptr);
  const bool do_i8  = (xn_i8 != nullptr && xn_i8_s != nullptr);
  float inj_acc[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
  float ex_r = 0.0f, tl_r = 0.0f;
  uint4 h_o0 = make_uint4(0u, 0u, 0u, 0u), h_o1 = h_o0, h_o2 = h_o0, h_o3 = h_o0;
  float am_row = 0.0f;

  if (res_hc_bf16 != nullptr) {
    uint4 r_pk0, r_pk1, r_pk2, r_pk3;
    auto stage1_s = [&](int s, uint4& r_out) {
      const float ws = s_ws[s];
      const size_t off = (static_cast<size_t>(m) * HC + s) * H + c0;
      const uint4 ru = *reinterpret_cast<const uint4*>(res_hc_bf16 + off);
      const float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
      const float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
      const float2 r2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.z));
      const float2 r3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.w));
      const float v0 = fmaf(b[0], ws, r0.x), v1 = fmaf(b[1], ws, r0.y);
      const float v2 = fmaf(b[2], ws, r1.x), v3 = fmaf(b[3], ws, r1.y);
      const float v4 = fmaf(b[4], ws, r2.x), v5 = fmaf(b[5], ws, r2.y);
      const float v6 = fmaf(b[6], ws, r3.x), v7 = fmaf(b[7], ws, r3.y);
      const __nv_bfloat162 o0 = __floats2bfloat162_rn(v0, v1);
      const __nv_bfloat162 o1 = __floats2bfloat162_rn(v2, v3);
      const __nv_bfloat162 o2 = __floats2bfloat162_rn(v4, v5);
      const __nv_bfloat162 o3 = __floats2bfloat162_rn(v6, v7);
      const uint4 opk = make_uint4(
          *reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1),
          *reinterpret_cast<const uint32_t*>(&o2), *reinterpret_cast<const uint32_t*>(&o3));
      *reinterpret_cast<uint4*>(res_hc_bf16 + off) = opk;
      r_out = opk;
      float sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
                 fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7)))))));
      sq = warp_reduce_sum(sq);
      float am_vg = 0.0f;
      if constexpr (!XN_I4) {
        if (do_i8) {
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * H + c0));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * H + c0 + 4));
          am_vg = fmaxf(fmaxf(fmaxf(fabsf(v0 * g0.x), fabsf(v1 * g0.y)), fmaxf(fabsf(v2 * g0.z), fabsf(v3 * g0.w))),
                        fmaxf(fmaxf(fabsf(v4 * g1.x), fabsf(v5 * g1.y)), fmaxf(fabsf(v6 * g1.z), fabsf(v7 * g1.w))));
          #pragma unroll
          for (int d = 16; d > 0; d >>= 1) am_vg = fmaxf(am_vg, __shfl_xor(am_vg, d, 32));
        }
      }
      if (lane == 0) { s_sq[s][wid] = sq; s_am[s][wid] = am_vg; }
    };
    stage1_s(0, r_pk0);
    stage1_s(1, r_pk1);
    stage1_s(2, r_pk2);
    stage1_s(3, r_pk3);
    __syncthreads();
    if (tid < HC) {
      float tot = 0.0f, ta = 0.0f;
      #pragma unroll
      for (int w = 0; w < 10; ++w) { tot += s_sq[tid][w]; if constexpr (!XN_I4) ta = fmaxf(ta, s_am[tid][w]); }
      float ex_l = 0.0f, tl_l = 0.0f;
      const float ir = eval_rsqrt(is_neutr, tbl, tot * (1.0f / static_cast<float>(H)) + eps, &ex_l, &tl_l);
      s_ir[tid] = ir;
      if constexpr (!XN_I4) {
        if (do_i8) {
          const float sc8 = fmaxf(ta * ir * (1.0f / 127.0f), 1e-8f);
          s_sc8[tid] = sc8;
          xn_i8_s[static_cast<size_t>(m) * HC + tid] = static_cast<_Float16>(sc8);
        }
      }
      if (is_neutr) {
        if (ex_l != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex_l);
        if (tl_l != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl_l);
      }
    }
    __syncthreads();
    auto stage2_s = [&](int s, uint4 ru, uint4& h_dst) {
      const size_t off = (static_cast<size_t>(m) * HC + s) * H + c0;
      const float ir = s_ir[s];
      const float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.x));
      const float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.y));
      const float2 r2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.z));
      const float2 r3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ru.w));
      const float4 g0 = __ldg(reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * H + c0));
      const float4 g1 = __ldg(reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * H + c0 + 4));
      float o[8] = {
        r0.x * ir * g0.x, r0.y * ir * g0.y, r1.x * ir * g0.z, r1.y * ir * g0.w,
        r2.x * ir * g1.x, r2.y * ir * g1.y, r3.x * ir * g1.z, r3.y * ir * g1.w
      };
      if constexpr (XN_I4) {
        // Wave 11.4: Per-32-col signed INT4 (4 consecutive lanes = 32 cols!) -> 47.1 MB vs 83.9 MB XN_I8!
        float am8 = fmaxf(fmaxf(fmaxf(fabsf(o[0]), fabsf(o[1])), fmaxf(fabsf(o[2]), fabsf(o[3]))),
                          fmaxf(fmaxf(fabsf(o[4]), fabsf(o[5])), fmaxf(fabsf(o[6]), fabsf(o[7]))));
        am8 = fmaxf(am8, __shfl_xor(am8, 1, 32));
        am8 = fmaxf(am8, __shfl_xor(am8, 2, 32));
        const float sc4 = fmaxf(am8 * (1.0f / 7.0f), 1e-8f), isc4 = 1.0f / sc4;
        uint32_t pk4 = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          pk4 |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[i] * isc4, -7.0f), 7.0f))) & 0xFu) << (i * 4);
        }
        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(xn_i8) + (off >> 1)) = pk4;
        if ((lane & 3) == 0) xn_i8_s[off >> 5] = static_cast<_Float16>(sc4);
      } else if (do_i8) {
        const float isc8 = 1.0f / s_sc8[s];
        const uint32_t q0 = (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[0] * isc8, -127.0f), 127.0f))) & 0xFFu) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[1] * isc8, -127.0f), 127.0f))) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[2] * isc8, -127.0f), 127.0f))) & 0xFFu) << 16) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[3] * isc8, -127.0f), 127.0f))) & 0xFFu) << 24);
        const uint32_t q1 = (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[4] * isc8, -127.0f), 127.0f))) & 0xFFu) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[5] * isc8, -127.0f), 127.0f))) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[6] * isc8, -127.0f), 127.0f))) & 0xFFu) << 16) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[7] * isc8, -127.0f), 127.0f))) & 0xFFu) << 24);
        *reinterpret_cast<uint2*>(xn_i8 + off) = make_uint2(q0, q1);
      } else {
        const __half2 h0 = __floats2half2_rn(fminf(fmaxf(o[0], -65000.0f), 65000.0f), fminf(fmaxf(o[1], -65000.0f), 65000.0f));
        const __half2 h1 = __floats2half2_rn(fminf(fmaxf(o[2], -65000.0f), 65000.0f), fminf(fmaxf(o[3], -65000.0f), 65000.0f));
        const __half2 h2 = __floats2half2_rn(fminf(fmaxf(o[4], -65000.0f), 65000.0f), fminf(fmaxf(o[5], -65000.0f), 65000.0f));
        const __half2 h3 = __floats2half2_rn(fminf(fmaxf(o[6], -65000.0f), 65000.0f), fminf(fmaxf(o[7], -65000.0f), 65000.0f));
        *reinterpret_cast<uint4*>(xn_h + off) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
      }
      if (do_inj) {
        #pragma unroll
        for (int r = 0; r < HC; ++r) {
          const uint4 wu = __ldg(reinterpret_cast<const uint4*>(
              w_inj_bf16 + static_cast<size_t>(r) * HC_DIM + static_cast<size_t>(s) * H + c0));
          const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
          const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
          const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
          const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
          inj_acc[r] = fmaf(o[0], w0.x, fmaf(o[1], w0.y, fmaf(o[2], w1.x, fmaf(o[3], w1.y,
                       fmaf(o[4], w2.x, fmaf(o[5], w2.y, fmaf(o[6], w3.x, fmaf(o[7], w3.y, inj_acc[r]))))))));
        }
      }
      rdna35_warp_fwht_256(o, lane);
      #pragma unroll
      for (int i = 0; i < 8; ++i) am_row = fmaxf(am_row, fabsf(o[i]));
      const __half2 p0 = __floats2half2_rn(fminf(fmaxf(o[0], -65000.0f), 65000.0f), fminf(fmaxf(o[1], -65000.0f), 65000.0f));
      const __half2 p1 = __floats2half2_rn(fminf(fmaxf(o[2], -65000.0f), 65000.0f), fminf(fmaxf(o[3], -65000.0f), 65000.0f));
      const __half2 p2 = __floats2half2_rn(fminf(fmaxf(o[4], -65000.0f), 65000.0f), fminf(fmaxf(o[5], -65000.0f), 65000.0f));
      const __half2 p3 = __floats2half2_rn(fminf(fmaxf(o[6], -65000.0f), 65000.0f), fminf(fmaxf(o[7], -65000.0f), 65000.0f));
      h_dst = make_uint4(
          *reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1),
          *reinterpret_cast<const uint32_t*>(&p2), *reinterpret_cast<const uint32_t*>(&p3));
    };
    stage2_s(0, r_pk0, h_o0);
    stage2_s(1, r_pk1, h_o1);
    stage2_s(2, r_pk2, h_o2);
    stage2_s(3, r_pk3, h_o3);
  } else {
    #pragma unroll 1
    for (int s = 0; s < HC; ++s) {
      const float ws = s_ws[s];
      const size_t off = (static_cast<size_t>(m) * HC + s) * H + c0;
      const float4 r0 = *reinterpret_cast<const float4*>(res_hc + off);
      const float4 r1 = *reinterpret_cast<const float4*>(res_hc + off + 4);
      float v[8] = {
        fmaf(b[0], ws, r0.x), fmaf(b[1], ws, r0.y), fmaf(b[2], ws, r0.z), fmaf(b[3], ws, r0.w),
        fmaf(b[4], ws, r1.x), fmaf(b[5], ws, r1.y), fmaf(b[6], ws, r1.z), fmaf(b[7], ws, r1.w)
      };
      *reinterpret_cast<float4*>(res_hc + off)     = make_float4(v[0], v[1], v[2], v[3]);
      *reinterpret_cast<float4*>(res_hc + off + 4) = make_float4(v[4], v[5], v[6], v[7]);
      float sq = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], fmaf(v[3], v[3],
                 fmaf(v[4], v[4], fmaf(v[5], v[5], fmaf(v[6], v[6], v[7] * v[7])))))));
      sq = warp_reduce_sum(sq);
      if (lane == 0) s_sq[s][wid] = sq;
      __syncthreads();
      if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 10; ++w) tot += s_sq[s][w];
        s_ir[s] = eval_rsqrt(is_neutr, tbl, tot * (1.0f / static_cast<float>(H)) + eps, &ex_r, &tl_r);
      }
      __syncthreads();
      const float ir = s_ir[s];
      const float4 g0 = __ldg(reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * H + c0));
      const float4 g1 = __ldg(reinterpret_cast<const float4*>(next_gamma + static_cast<size_t>(s) * H + c0 + 4));
      float o[8] = {
        v[0] * ir * g0.x, v[1] * ir * g0.y, v[2] * ir * g0.z, v[3] * ir * g0.w,
        v[4] * ir * g1.x, v[5] * ir * g1.y, v[6] * ir * g1.z, v[7] * ir * g1.w
      };
      if (do_i8) {
        float am_s = fmaxf(fmaxf(fmaxf(fabsf(o[0]), fabsf(o[1])), fmaxf(fabsf(o[2]), fabsf(o[3]))),
                           fmaxf(fmaxf(fabsf(o[4]), fabsf(o[5])), fmaxf(fabsf(o[6]), fabsf(o[7]))));
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) am_s = fmaxf(am_s, __shfl_xor(am_s, d, 32));
        if (lane == 0) s_am[s][wid] = am_s;
        __syncthreads();
        float sm = s_am[s][0];
        #pragma unroll
        for (int w = 1; w < 10; ++w) sm = fmaxf(sm, s_am[s][w]);
        const float sc8 = fmaxf(sm * (1.0f / 127.0f), 1e-8f);
        const float isc8 = 1.0f / sc8;
        if (tid == 0) xn_i8_s[static_cast<size_t>(m) * HC + s] = static_cast<_Float16>(sc8);
        const uint32_t q0 = (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[0] * isc8, -127.0f), 127.0f))) & 0xFFu) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[1] * isc8, -127.0f), 127.0f))) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[2] * isc8, -127.0f), 127.0f))) & 0xFFu) << 16) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[3] * isc8, -127.0f), 127.0f))) & 0xFFu) << 24);
        const uint32_t q1 = (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[4] * isc8, -127.0f), 127.0f))) & 0xFFu) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[5] * isc8, -127.0f), 127.0f))) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[6] * isc8, -127.0f), 127.0f))) & 0xFFu) << 16) |
                            ((static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(o[7] * isc8, -127.0f), 127.0f))) & 0xFFu) << 24);
        *reinterpret_cast<uint2*>(xn_i8 + off) = make_uint2(q0, q1);
      } else {
        const __half2 h0 = __floats2half2_rn(fminf(fmaxf(o[0], -65000.0f), 65000.0f), fminf(fmaxf(o[1], -65000.0f), 65000.0f));
        const __half2 h1 = __floats2half2_rn(fminf(fmaxf(o[2], -65000.0f), 65000.0f), fminf(fmaxf(o[3], -65000.0f), 65000.0f));
        const __half2 h2 = __floats2half2_rn(fminf(fmaxf(o[4], -65000.0f), 65000.0f), fminf(fmaxf(o[5], -65000.0f), 65000.0f));
        const __half2 h3 = __floats2half2_rn(fminf(fmaxf(o[6], -65000.0f), 65000.0f), fminf(fmaxf(o[7], -65000.0f), 65000.0f));
        *reinterpret_cast<uint4*>(xn_h + off) = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
      }
      if (do_inj) {
        #pragma unroll
        for (int r = 0; r < HC; ++r) {
          const uint4 wu = __ldg(reinterpret_cast<const uint4*>(
              w_inj_bf16 + static_cast<size_t>(r) * HC_DIM + static_cast<size_t>(s) * H + c0));
          const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
          const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
          const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
          const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
          inj_acc[r] = fmaf(o[0], w0.x, fmaf(o[1], w0.y, fmaf(o[2], w1.x, fmaf(o[3], w1.y,
                       fmaf(o[4], w2.x, fmaf(o[5], w2.y, fmaf(o[6], w3.x, fmaf(o[7], w3.y, inj_acc[r]))))))));
        }
      }
      rdna35_warp_fwht_256(o, lane);
      #pragma unroll
      for (int i = 0; i < 8; ++i) am_row = fmaxf(am_row, fabsf(o[i]));
      const __half2 p0 = __floats2half2_rn(fminf(fmaxf(o[0], -65000.0f), 65000.0f), fminf(fmaxf(o[1], -65000.0f), 65000.0f));
      const __half2 p1 = __floats2half2_rn(fminf(fmaxf(o[2], -65000.0f), 65000.0f), fminf(fmaxf(o[3], -65000.0f), 65000.0f));
      const __half2 p2 = __floats2half2_rn(fminf(fmaxf(o[4], -65000.0f), 65000.0f), fminf(fmaxf(o[5], -65000.0f), 65000.0f));
      const __half2 p3 = __floats2half2_rn(fminf(fmaxf(o[6], -65000.0f), 65000.0f), fminf(fmaxf(o[7], -65000.0f), 65000.0f));
      const uint4 pk_h = make_uint4(
          *reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1),
          *reinterpret_cast<const uint32_t*>(&p2), *reinterpret_cast<const uint32_t*>(&p3));
      if (s == 0) h_o0 = pk_h;
      else if (s == 1) h_o1 = pk_h;
      else if (s == 2) h_o2 = pk_h;
      else h_o3 = pk_h;
    }
  }
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) am_row = fmaxf(am_row, __shfl_xor(am_row, d, 32));
  if (lane == 0) s_am_row[wid] = am_row;
  __syncthreads();
  float glob_am = s_am_row[0];
  #pragma unroll
  for (int w = 1; w < 10; ++w) glob_am = fmaxf(glob_am, s_am_row[w]);
  const float sc = fmaxf((glob_am * 0.85f) * (1.0f / 7.0f), 1e-8f);
  const float isc = 1.0f / sc;
  #pragma unroll
  for (int s = 0; s < HC; ++s) {
    const uint4 hp = (s == 0) ? h_o0 : ((s == 1) ? h_o1 : ((s == 2) ? h_o2 : h_o3));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hp.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hp.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hp.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&hp.w));
    const float ho[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
    uint32_t pk = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(ho[i] * isc, -7.0f), 7.0f));
      pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    xn_q[(static_cast<size_t>(m) * HC + s) * (H >> 3) + (wid << 5) + lane] = pk;
    if (lane == 0) xn_s[(static_cast<size_t>(m) * HC + s) * 10 + wid] = static_cast<_Float16>(sc);
  }

  if (do_inj) {
    #pragma unroll
    for (int r = 0; r < HC; ++r) {
      const float vr = warp_reduce_sum(inj_acc[r]);
      if (lane == 0) s_inj[r][wid] = vr;
    }
    __syncthreads();
    if (tid < HC) {
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < 10; ++w) tot += s_inj[tid][w];
      inject_out[static_cast<size_t>(m) * HC + tid] = tot * 0.25f;
    }
  }
  if (is_neutr && tid == 0) {
    if (ex_r != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex_r);
    if (tl_r != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl_r);
  }
}

// =============================================================================
// Wave 7A: RDNA 3.5 Decode Rocket (Pre-FWHT + W4A16 I4_H HC Decode M=1..16!)
// =============================================================================

// One-shot block FWHT F32 [M, cols] -> FP16 [M, cols] (eliminates 180K redundant FWHTs/token!)
// Grid: ((M * nblks + 7) >> 3), Block: 256 (8 warps = 8 Hadamard blocks/CTA)
template <int BLK = 256>
__global__ __launch_bounds__(256)
void k_rdna35_fwht_f32_to_f16_blk(
    const float* __restrict__ src_f32, __half* __restrict__ dst_h,
    int32_t M, int32_t cols) {
  constexpr int SHIFT = (BLK == 256) ? 8 : 7;
  const int nblks = cols >> SHIFT;
  const int64_t wg = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wg >= static_cast<int64_t>(M) * nblks) return;
  const int m = static_cast<int>(wg / nblks);
  const int b = static_cast<int>(wg - static_cast<int64_t>(m) * nblks);
  const size_t off = static_cast<size_t>(m) * cols + (static_cast<size_t>(b) << SHIFT);
  if constexpr (BLK == 256) {
    const float4* sp = reinterpret_cast<const float4*>(src_f32 + off);
    const float4 a = sp[lane * 2 + 0], c = sp[lane * 2 + 1];
    float v[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
    rdna35_warp_fwht_256(v, lane);
    rdna35_f16x2* dp = reinterpret_cast<rdna35_f16x2*>(dst_h + off) + (lane << 2);
    dp[0] = rdna35_f2_to_h2_clamped(make_float2(v[0], v[1]));
    dp[1] = rdna35_f2_to_h2_clamped(make_float2(v[2], v[3]));
    dp[2] = rdna35_f2_to_h2_clamped(make_float2(v[4], v[5]));
    dp[3] = rdna35_f2_to_h2_clamped(make_float2(v[6], v[7]));
  } else {
    const float4 a = reinterpret_cast<const float4*>(src_f32 + off)[lane];
    float v[4] = {a.x, a.y, a.z, a.w};
    rdna35_warp_fwht_128(v, lane);
    rdna35_f16x2* dp = reinterpret_cast<rdna35_f16x2*>(dst_h + off) + (lane << 1);
    dp[0] = rdna35_f2_to_h2_clamped(make_float2(v[0], v[1]));
    dp[1] = rdna35_f2_to_h2_clamped(make_float2(v[2], v[3]));
  }
}

// W4A16 Fused HC_DOWN (I4_H H256 1-scale) + SiLU + HC_INJECT (BF16/F32) for M = 1..8!
// Grid: down_rows + inj_rows (324 CTAs = 8 waves/CU!), Block: 128 (4 warps)
// Reads pre-FWHT L1/L2-cached xn_h [M, 10240] (20 KiB at M=1) + 16B coalesced w_down_i4h!
template <int BM>
__global__ __launch_bounds__(128, 4)
void k_rdna35_hc_down_inject_silu_i4h_fdot2(
    const uint8_t* __restrict__ w_down_i4h, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols,
    const __half* __restrict__ xn_fwht_h,   // [M, cols] pre-FWHT FP16
    const float* __restrict__ xn_f32,       // [M, cols] raw FP32 (for 4 inject rows)
    int32_t m_off, int32_t m_cnt,
    float* __restrict__ y_lo, float* __restrict__ y_inj, float inv_hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int gr = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;
  float acc[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  const bool is_down = (gr < down_rows);
  if (is_down) {
    const uint8_t* rp = w_down_i4h + static_cast<size_t>(gr) * down_rb;
    const float w_sc = static_cast<float>(*reinterpret_cast<const _Float16*>(rp + i4h_scale_off(cols)));
    const int nb32 = cols >> 5;
    const rdna35_f16x2* xh2 = reinterpret_cast<const rdna35_f16x2*>(xn_fwht_h + static_cast<size_t>(m_off) * cols);
    const int stride_h2 = cols >> 1;
    for (int b32 = tid; b32 < nb32; b32 += 128) {
      const uint4 q32 = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
      const int xoff = b32 << 4;
      if constexpr (BM == 1) {
        union { uint4 u[4]; rdna35_f16x2 h[16]; } xb;
        const uint4* xp4 = reinterpret_cast<const uint4*>(xh2 + xoff);
        xb.u[0] = __ldg(xp4 + 0); xb.u[1] = __ldg(xp4 + 1);
        xb.u[2] = __ldg(xp4 + 2); xb.u[3] = __ldg(xp4 + 3);
        acc[0] += rdna35_dot8_i4_fdot2(q32.x, &xb.h[0]) + rdna35_dot8_i4_fdot2(q32.y, &xb.h[4]) +
                  rdna35_dot8_i4_fdot2(q32.z, &xb.h[8]) + rdna35_dot8_i4_fdot2(q32.w, &xb.h[12]);
      } else {
        rdna35_f16x2 w0[4], w1[4], w2[4], w3[4];
        rdna35_dequant_i4x8_f16x2(q32.x, w0); rdna35_dequant_i4x8_f16x2(q32.y, w1);
        rdna35_dequant_i4x8_f16x2(q32.z, w2); rdna35_dequant_i4x8_f16x2(q32.w, w3);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < m_cnt) {
            union { uint4 u[4]; rdna35_f16x2 h[16]; } xb;
            const uint4* xp4 = reinterpret_cast<const uint4*>(xh2 + static_cast<size_t>(m) * stride_h2 + xoff);
            xb.u[0] = __ldg(xp4 + 0); xb.u[1] = __ldg(xp4 + 1);
            xb.u[2] = __ldg(xp4 + 2); xb.u[3] = __ldg(xp4 + 3);
            acc[m] += rdna35_dot8_w_f16x2(w0, &xb.h[0]) + rdna35_dot8_w_f16x2(w1, &xb.h[4]) +
                      rdna35_dot8_w_f16x2(w2, &xb.h[8]) + rdna35_dot8_w_f16x2(w3, &xb.h[12]);
          }
        }
      }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] *= w_sc;
  } else {
    const int lr = gr - down_rows;
    if (lr >= inj_rows || w_inj_ptr == nullptr) return;
    const uint8_t* irp = w_inj_ptr + static_cast<size_t>(lr) * inj_rb;
    const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + static_cast<size_t>(m_off) * cols);
    const int cols4 = cols >> 2;
    if (inj_qtype == 30 /* GGML_BF16 */) {
      const uint2* wb = reinterpret_cast<const uint2*>(irp);
      for (int c4 = tid; c4 < cols4; c4 += 128) {
        const uint2 wu = __ldg(wb + c4);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < m_cnt) {
            const float4 a = __ldg(x4 + static_cast<size_t>(m) * cols4 + c4);
            acc[m] = fmaf(f0.x, a.x, fmaf(f0.y, a.y, fmaf(f1.x, a.z, fmaf(f1.y, a.w, acc[m]))));
          }
        }
      }
    } else {
      const float4* wf = reinterpret_cast<const float4*>(irp);
      for (int c4 = tid; c4 < cols4; c4 += 128) {
        const float4 w = __ldg(wf + c4);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < m_cnt) {
            const float4 a = __ldg(x4 + static_cast<size_t>(m) * cols4 + c4);
            acc[m] = fmaf(w.x, a.x, fmaf(w.y, a.y, fmaf(w.z, a.z, fmaf(w.w, a.w, acc[m]))));
          }
        }
      }
    }
  }

  __shared__ float s_red[BM][4];
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    const float v = warp_reduce_sum(acc[m]);
    if (lane == 0) s_red[m][wid] = v;
  }
  __syncthreads();
  if (tid < m_cnt) {
    const int m = tid;
    float tot = (s_red[m][0] + s_red[m][1] + s_red[m][2] + s_red[m][3]) * inv_hc;
    if (is_down) {
      float ex = 0.0f, tl = 0.0f;
      const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
      tot = eval1_silu_bl_l1_nofb(is_neutr, tot, silu_r, tbl, &ex, &tl);
      if (is_neutr) {
        if (ex != 0.0f) atomicAdd(d_ex + CH_HC_SILU, ex);
        if (tl != 0.0f) atomicAdd(d_tl + CH_HC_SILU, tl);
      }
      y_lo[static_cast<size_t>(m_off + m) * down_rows + gr] = tot;
    } else {
      y_inj[static_cast<size_t>(m_off + m) * inj_rows + (gr - down_rows)] = tot;
    }
  }
}

// W4A16 Fused HC_UP (I4_H H64 1-scale) + Sigmoid Gate + Collapse for M = 1..8!
// Grid: (H + 15) >> 4 (160 CTAs = 4 waves/CU!), Block: 256 (16 cols x 4 streams x 4 lanes/stream!)
template <int BM>
__global__ __launch_bounds__(256)
void k_rdna35_hc_up_gate_collapse_i4h_fdot2(
    const uint8_t* __restrict__ w_up_i4h, int32_t w_rb, int32_t cols,
    const float* __restrict__ hc_lo_f32, int32_t m_off, int32_t m_cnt,
    const float* __restrict__ xn, float* __restrict__ mixed,
    int32_t hidden, int32_t hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  __shared__ rdna35_f16x2 s_lo[BM][160];  // cols=320 -> 160 f16x2 = 640 B per token!
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int nblks64 = cols >> 6;          // 5 for cols=320
  // Cooperatively H64-FWHT hc_lo [m_cnt, cols] into s_lo (5 warps per token -> ~20 cycles!)
  const int tot_blk = m_cnt * nblks64;
  for (int wb = wid; wb < tot_blk; wb += 8) {
    const int m = wb / nblks64;
    const int b = wb - m * nblks64;
    const float* sp = hc_lo_f32 + static_cast<size_t>(m_off + m) * cols + (b << 6) + (lane << 1);
    float v[2] = {sp[0], sp[1]};
    rdna35_warp_fwht_64(v, lane);
    s_lo[m][(b << 5) + lane] = rdna35_f2_to_h2_clamped(make_float2(v[0], v[1]));
  }
  __syncthreads();

  const int hw     = tid >> 4;
  const int lane16 = tid & 15;
  const int s_id   = lane16 >> 2;
  const int l4     = lane16 & 3;
  const int i      = static_cast<int>(blockIdx.x) * 16 + hw;
  const float inv_hc = 1.0f / static_cast<float>(hc);
  const int nb32   = cols >> 5;           // 10 for cols=320
  const int sc_off = cols >> 1;           // 160 B for cols=320
  float ex = 0.0f, tl = 0.0f;

  if (i < hidden) {
    float p[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) p[m] = 0.0f;
    if (s_id < hc) {
      const int row = s_id * hidden + i;
      const uint8_t* rp = w_up_i4h + static_cast<size_t>(row) * w_rb;
      const float w_sc = static_cast<float>(*reinterpret_cast<const _Float16*>(rp + sc_off));
      for (int b32 = l4; b32 < nb32; b32 += 4) {
        const uint4 q32 = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
        const int xoff = b32 << 4;
        if constexpr (BM == 1) {
          const rdna35_f16x2* xp = &s_lo[0][xoff];
          p[0] += rdna35_dot8_i4_fdot2(q32.x, xp) + rdna35_dot8_i4_fdot2(q32.y, xp + 4) +
                  rdna35_dot8_i4_fdot2(q32.z, xp + 8) + rdna35_dot8_i4_fdot2(q32.w, xp + 12);
        } else {
          rdna35_f16x2 w0[4], w1[4], w2[4], w3[4];
          rdna35_dequant_i4x8_f16x2(q32.x, w0); rdna35_dequant_i4x8_f16x2(q32.y, w1);
          rdna35_dequant_i4x8_f16x2(q32.z, w2); rdna35_dequant_i4x8_f16x2(q32.w, w3);
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            if (m < m_cnt) {
              const rdna35_f16x2* xp = &s_lo[m][xoff];
              p[m] += rdna35_dot8_w_f16x2(w0, xp) + rdna35_dot8_w_f16x2(w1, xp + 4) +
                      rdna35_dot8_w_f16x2(w2, xp + 8) + rdna35_dot8_w_f16x2(w3, xp + 12);
            }
          }
        }
      }
      #pragma unroll
      for (int m = 0; m < BM; ++m) p[m] *= w_sc;
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      p[m] += __shfl_xor(p[m], 2, 32);
      p[m] += __shfl_xor(p[m], 1, 32);
    }
    const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      float contrib = 0.0f;
      if (l4 == 0 && s_id < hc && m < m_cnt) {
        const float sig = eval1_sigmoid_bl_l1_nofb(is_neutr, p[m], sig_r, tbl, &ex, &tl);
        contrib = __ldg(xn + static_cast<size_t>(m_off + m) * (hc * hidden) + s_id * hidden + i) * sig;
      }
      contrib += __shfl_xor(contrib, 8, 32);
      contrib += __shfl_xor(contrib, 4, 32);
      if (lane16 == 0 && m < m_cnt) {
        mixed[static_cast<size_t>(m_off + m) * hidden + i] = contrib * inv_hc;
      }
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}


// =============================================================================
// Wave 7C-2A: Fast Per-Row INT8 (iu8 WMMA) MoE Router (31+ TOPS, cos > 0.9999!)
// =============================================================================
template <bool X_IS_BF16>
__global__ __launch_bounds__(256)
void k_rdna35_quant_rows_to_i8(
    const void* __restrict__ src, int8_t* __restrict__ dst_q, _Float16* __restrict__ dst_s,
    int32_t rows, int32_t cols) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) return;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  __shared__ float s_am[8];
  float am = 0.0f;
  const int cols4 = cols >> 2;
  if constexpr (X_IS_BF16) {
    const uint2* sp = reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(src) + static_cast<size_t>(r) * cols);
    for (int i = tid; i < cols4; i += 256) {
      const uint2 u = sp[i];
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      am = fmaxf(am, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
  } else {
    const float4* sp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(src) + static_cast<size_t>(r) * cols);
    for (int i = tid; i < cols4; i += 256) {
      const float4 a = sp[i];
      am = fmaxf(am, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
  if (lane == 0) s_am[wid] = am;
  __syncthreads();
  float ram = s_am[0];
  #pragma unroll
  for (int w = 1; w < 8; ++w) ram = fmaxf(ram, s_am[w]);
  const float sc = fmaxf(ram * (1.0f / 127.0f), 1e-8f);
  const float isc = 1.0f / sc;
  if (tid == 0) dst_s[r] = static_cast<_Float16>(sc);

  uint32_t* dp = reinterpret_cast<uint32_t*>(dst_q + static_cast<size_t>(r) * cols);
  if constexpr (X_IS_BF16) {
    const uint2* sp = reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(src) + static_cast<size_t>(r) * cols);
    for (int i = tid; i < cols4; i += 256) {
      const uint2 u = sp[i];
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      union { uint32_t u32; int8_t b[4]; } pk;
      pk.b[0] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(f0.x * isc, -127.0f), 127.0f)));
      pk.b[1] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(f0.y * isc, -127.0f), 127.0f)));
      pk.b[2] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(f1.x * isc, -127.0f), 127.0f)));
      pk.b[3] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(f1.y * isc, -127.0f), 127.0f)));
      dp[i] = pk.u32;
    }
  } else {
    const float4* sp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(src) + static_cast<size_t>(r) * cols);
    for (int i = tid; i < cols4; i += 256) {
      const float4 a = sp[i];
      union { uint32_t u32; int8_t b[4]; } pk;
      pk.b[0] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(a.x * isc, -127.0f), 127.0f)));
      pk.b[1] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(a.y * isc, -127.0f), 127.0f)));
      pk.b[2] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(a.z * isc, -127.0f), 127.0f)));
      pk.b[3] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(a.w * isc, -127.0f), 127.0f)));
      dp[i] = pk.u32;
    }
  }
}

// Wave 11.2: 3-WG/CU (VGPR<=128, 0 spills!) Bank-Conflict-Free 128x128 BK=64 Coalesced float4 iu8 WMMA Router GEMM!
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(12, 12)))
#else
__global__ __launch_bounds__(256, 3)
#endif
void k_rdna35_router_gemm_iu8_wmma(
    const int8_t* __restrict__ W, const _Float16* __restrict__ Ws,
    const int8_t* __restrict__ X, const _Float16* __restrict__ Xs,
    float* __restrict__ Y, int32_t M, int32_t N, int32_t K) {
  // Wave V21: XOR-swizzled STR=16 (16,384 B LDS -> 4 WGs/CU, 0 bank conflicts on ds_load_b128!)
  constexpr int BN = 128, BM = 128, STR = 16;
  __shared__ __align__(16) union {
    struct {
      uint32_t sW[BN][STR];   //  8,192 B
      uint32_t sX[BM][STR];   //  8,192 B -> 16,384 B (4 WGs/CU!)
    } mma;
    struct {
      float sOut[16][BN + 4]; //  8,448 B (coalesced float4 writes!)
      float sSw[BN];          //    512 B ->  8,960 B <= 16,384 B
    } epi;
  } u;
  const int n0 = static_cast<int>(blockIdx.x) * BN, m0 = static_cast<int>(blockIdx.y) * BM;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1; // 4 N-warps (32 cols) x 2 M-warps (64 rows)
  const int rl = lane & 15, par = lane >> 4;
  const int rl_sw = rl & 3;
  const int k_u4 = K >> 4;
  const uint4* W4 = reinterpret_cast<const uint4*>(W);
  const uint4* X4 = reinterpret_cast<const uint4*>(X);
  const int ntiles = K >> 6;

  rdna35_i32x8 ic0_0 = {}, ic0_1 = {}, ic0_2 = {}, ic0_3 = {};
  rdna35_i32x8 ic1_0 = {}, ic1_1 = {}, ic1_2 = {}, ic1_3 = {};

  auto load_reg = [&](int t, uint4& wv0, uint4& wv1, uint4& xv0, uint4& xv1) {
    const int ku4 = t << 2;
    { const int r = tid >> 2, c4 = tid & 3;
      wv0 = (n0 + r < N) ? W4[static_cast<size_t>(n0 + r) * k_u4 + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
      xv0 = (m0 + r < M) ? X4[static_cast<size_t>(m0 + r) * k_u4 + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u); }
    { const int idx = tid + 256, r = idx >> 2, c4 = idx & 3;
      wv1 = (n0 + r < N) ? W4[static_cast<size_t>(n0 + r) * k_u4 + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
      xv1 = (m0 + r < M) ? X4[static_cast<size_t>(m0 + r) * k_u4 + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u); }
  };
  auto store_lds = [&](uint4 wv0, uint4 wv1, uint4 xv0, uint4 xv1) {
    { const int r = tid >> 2, c4 = tid & 3, col = (c4 ^ (r & 3)) << 2;
      *reinterpret_cast<uint4*>(&u.mma.sW[r][col]) = wv0;
      *reinterpret_cast<uint4*>(&u.mma.sX[r][col]) = xv0; }
    { const int idx = tid + 256, r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
      *reinterpret_cast<uint4*>(&u.mma.sW[r][col]) = wv1;
      *reinterpret_cast<uint4*>(&u.mma.sX[r][col]) = xv1; }
  };

  if (ntiles > 0) {
    uint4 wv0, wv1, xv0, xv1;
    load_reg(0, wv0, wv1, xv0, xv1);
    store_lds(wv0, wv1, xv0, xv1);
    __syncthreads();
    #pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      if (t + 1 < ntiles) load_reg(t + 1, wv0, wv1, xv0, xv1);
      #pragma unroll 1
      for (int kw = 0; kw < 4; ++kw) {
        const int kc = (kw ^ rl_sw) << 2;
        const rdna35_i32x4 va0 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sW[(wn * 2 + 0) * 16 + rl][kc]);
        const rdna35_i32x4 va1 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sW[(wn * 2 + 1) * 16 + rl][kc]);
        const rdna35_i32x4 vb0 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sX[(wm * 4 + 0) * 16 + rl][kc]);
        ic0_0 = rdna35_wmma_iu8(va0, vb0, ic0_0); ic1_0 = rdna35_wmma_iu8(va1, vb0, ic1_0);
        const rdna35_i32x4 vb1 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sX[(wm * 4 + 1) * 16 + rl][kc]);
        ic0_1 = rdna35_wmma_iu8(va0, vb1, ic0_1); ic1_1 = rdna35_wmma_iu8(va1, vb1, ic1_1);
        const rdna35_i32x4 vb2 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sX[(wm * 4 + 2) * 16 + rl][kc]);
        ic0_2 = rdna35_wmma_iu8(va0, vb2, ic0_2); ic1_2 = rdna35_wmma_iu8(va1, vb2, ic1_2);
        const rdna35_i32x4 vb3 = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sX[(wm * 4 + 3) * 16 + rl][kc]);
        ic0_3 = rdna35_wmma_iu8(va0, vb3, ic0_3); ic1_3 = rdna35_wmma_iu8(va1, vb3, ic1_3);
      }
      if (t + 1 < ntiles) {
        __syncthreads();
        store_lds(wv0, wv1, xv0, xv1);
        __syncthreads();
      }
    }
    __syncthreads();
  }
  if (tid < BN) {
    const int gn = n0 + tid;
    u.epi.sSw[tid] = (gn < N) ? static_cast<float>(Ws[gn]) : 0.0f;
  }
  __syncthreads();

  auto emit_mi = [&](int mi, rdna35_i32x8 c0, rdna35_i32x8 c1) {
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      if (mi > 0 || sub > 0) __syncthreads();
      if (wm == sub) {
        const int gm_l = m0 + (sub * 4 + mi) * 16 + rl;
        const float sx = (gm_l < M) ? static_cast<float>(Xs[gm_l]) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col0 = (wn * 2 + 0) * 16 + j * 2 + par;
          const int col1 = (wn * 2 + 1) * 16 + j * 2 + par;
          u.epi.sOut[rl][col0] = static_cast<float>(c0[j]) * (sx * u.epi.sSw[col0]);
          u.epi.sOut[rl][col1] = static_cast<float>(c1[j]) * (sx * u.epi.sSw[col1]);
        }
      }
      __syncthreads();
      // 16 rows x 32 float4 (128 cols) = 512 float4 -> 2 coalesced 16B stores/thread!
      #pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256;
        const int r_loc = idx >> 5, c4 = (idx & 31) << 2;
        const int gm = m0 + (sub * 4 + mi) * 16 + r_loc;
        const int gn = n0 + c4;
        if (gm < M && gn + 3 < N) {
          *reinterpret_cast<float4*>(Y + static_cast<size_t>(gm) * N + gn) =
              *reinterpret_cast<const float4*>(&u.epi.sOut[r_loc][c4]);
        } else if (gm < M) {
          for (int tt = 0; tt < 4; ++tt) {
            if (gn + tt < N) Y[static_cast<size_t>(gm) * N + gn + tt] = u.epi.sOut[r_loc][c4 + tt];
          }
        }
      }
    }
  };
  emit_mi(0, ic0_0, ic1_0);
  emit_mi(1, ic0_1, ic1_1);
  emit_mi(2, ic0_2, ic1_2);
  emit_mi(3, ic0_3, ic1_3);
}

// =============================================================================
// Wave 9: RDNA 3.5 Decode Rocket (M=1..16 H256 INT8 Router + Fused GDN/Attn/HC!)
// =============================================================================

// Bit-exact 0x64006400u IEEE-FP16 magic-exponent unpack of 4 signed int8 -> 2 x f16x2!
__device__ __forceinline__ void rdna35_dequant_i8x4_f16x2(uint32_t q, rdna35_f16x2 out[2]) {
  const uint32_t u = q ^ 0x80808080u;
  constexpr rdna35_f16x2 kBias = {static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f)};
  const uint32_t b0 = 0x64006400u | (u & 0x000000FFu) | ((u & 0x0000FF00u) << 8);
  const uint32_t b1 = 0x64006400u | ((u >> 16) & 0x000000FFu) | ((u >> 8) & 0x00FF0000u);
  out[0] = (*reinterpret_cast<const rdna35_f16x2*>(&b0)) + kBias;
  out[1] = (*reinterpret_cast<const rdna35_f16x2*>(&b1)) + kBias;
}

__device__ __forceinline__ float rdna35_dot4_i8_fdot2(uint32_t q, const rdna35_f16x2* xp) {
  rdna35_f16x2 w[2];
  rdna35_dequant_i8x4_f16x2(q, w);
  return rdna35_fdot2(w[1], xp[1], rdna35_fdot2(w[0], xp[0], 0.0f));
}

// W9-D2 / Wave 9G: M = 1..8 H256 INT8 Router GEMV/Small-GEMM + Optional Cooperative Last-CTA Fused Softmax+Top-K!
// When BM == 1 && d_coop_cnt != nullptr && sel_ids != nullptr && N <= 512: eliminates ALL 48 router_softmax launches (-0.60 ms)!
template <int BM, bool FUSE_SM = false, bool FLAT_EXP = false>
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(8, 16)))
#else
__global__ __launch_bounds__(256)
#endif
void k_rdna35_router_gemv_i8_h256(
    const int8_t* __restrict__ W, const _Float16* __restrict__ Ws,
    const __half* __restrict__ x_fwht_h, int32_t m_off, int32_t m_cnt,
    float* __restrict__ Y, int32_t N, int32_t K,
    uint32_t* __restrict__ d_coop_cnt = nullptr,
    int32_t* __restrict__ sel_ids = nullptr,
    float* __restrict__ sel_weights = nullptr,
    int32_t K_top = 0,
    int32_t is_neutr = 0, FastSplineTables tbl = {},
    float* __restrict__ d_ex = nullptr, float* __restrict__ d_tl = nullptr,
    float prune_mass_thresh = 0.0f, int32_t prune_min_k = 1, int32_t prune_max_k = 0) {
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int r = static_cast<int>(blockIdx.x) * 8 + wid;
  const bool vr = (r < N);
  const uint8_t* rp = vr ? (reinterpret_cast<const uint8_t*>(W) + static_cast<size_t>(r) * K) : nullptr;

  if constexpr (BM == 1) {
    if (vr) {
      const uint4* x4_base = reinterpret_cast<const uint4*>(x_fwht_h + static_cast<size_t>(m_off) * K);
      const int nb16 = K >> 4;
      float acc = 0.0f;
      for (int b16 = lane; b16 < nb16; b16 += 32) {
        const uint4 q16 = *reinterpret_cast<const uint4*>(rp + (b16 << 4));
        const uint4* x4 = x4_base + (b16 << 1);
        const uint4 x0 = x4[0], x1 = x4[1];
        const rdna35_f16x2* p0 = reinterpret_cast<const rdna35_f16x2*>(&x0);
        const rdna35_f16x2* p1 = reinterpret_cast<const rdna35_f16x2*>(&x1);
        acc += rdna35_dot4_i8_fdot2(q16.x, p0) + rdna35_dot4_i8_fdot2(q16.y, p0 + 2) +
               rdna35_dot4_i8_fdot2(q16.z, p1) + rdna35_dot4_i8_fdot2(q16.w, p1 + 2);
      }
      const float v = warp_reduce_sum(acc) * static_cast<float>(Ws[r]);
      if (lane == 0) Y[static_cast<size_t>(m_off) * N + r] = v;
    }
    if constexpr (FUSE_SM) {
    if (d_coop_cnt != nullptr && sel_ids != nullptr && N <= 512 && K_top > 0) {
      __shared__ int s_last;
      __shared__ float s_p[512];
      __shared__ float s_red[8];
      __shared__ float s_ex[8];
      __shared__ float s_tl[8];
      __shared__ float s_top_w[16];
      __shared__ int32_t s_top_i[16];
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        s_last = (atomicAdd(d_coop_cnt, 1u) == static_cast<uint32_t>(gridDim.x) - 1u) ? 1 : 0;
      }
      __syncthreads();
      // Wave 9I: 8-Warp Parallel Compact 15 KiB bl_l1 Exp (2 elems/thr, 8x MLP!) + 1-Warp 0-Barrier 10-Pass Top-K!
      if (s_last) {
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        const uint32_t* Yu = reinterpret_cast<const uint32_t*>(Y + static_cast<size_t>(m_off) * N);
        const int e0 = tid;
        const int e1 = tid + 256;
        const float l0 = (e0 < N) ? __uint_as_float(__atomic_load_n(Yu + e0, __ATOMIC_RELAXED)) : -1e30f;
        const float l1 = (e1 < N) ? __uint_as_float(__atomic_load_n(Yu + e1, __ATOMIC_RELAXED)) : -1e30f;
        float wm = fmaxf(l0, l1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor(wm, off, 32));
        if (lane == 0) s_red[wid] = wm;
        __syncthreads();
        float max_l = s_red[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) max_l = fmaxf(max_l, s_red[w]);

        float ex = 0.0f, tl = 0.0f;
        const FastSmemSplineRegs exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
        float w0 = (e0 < N) ? (l0 - max_l) : 0.0f;
        float w1 = (e1 < N) ? (l1 - max_l) : 0.0f;
        if constexpr (FLAT_EXP) {
          eval2_exp_flat_l1_nofb(is_neutr, w0, w1, exp_r, tbl, (e0 < N), (e1 < N), &ex, &tl);
        } else {
          eval2_exp_bl_l1_nofb(is_neutr, w0, w1, exp_r, tbl, (e0 < N), (e1 < N), &ex, &tl);
        }
        if (e0 >= N) w0 = -2.0f;
        if (e1 >= N) w1 = -2.0f;
        s_p[e0] = w0;
        s_p[e1] = w1;
        float ws = ((e0 < N) ? w0 : 0.0f) + ((e1 < N) ? w1 : 0.0f);
        ws = warp_reduce_sum(ws);
        if (is_neutr) {
          ex = warp_reduce_sum(ex);
          tl = warp_reduce_sum(tl);
        }
        if (lane == 0) {
          s_red[wid] = ws;
          if (is_neutr) { s_ex[wid] = ex; s_tl[wid] = tl; }
        }
        __syncthreads();

        if (wid == 0) {
          float wsum = 0.0f, ex_tot = 0.0f, tl_tot = 0.0f;
          #pragma unroll
          for (int w = 0; w < 8; ++w) {
            wsum += s_red[w];
            if (is_neutr) { ex_tot += s_ex[w]; tl_tot += s_tl[w]; }
          }
          float inv_den = 0.0f;
          if (lane == 0) {
            float ex_r = 0.0f, tl_r = 0.0f;
            inv_den = is_neutr ? eval_fast_softmax_recip(tbl, wsum, N, &ex_r, &tl_r) : (1.0f / wsum);
            ex_tot += ex_r; tl_tot += tl_r;
          }
          float v0 = -2.0f, v1 = -2.0f;
          int32_t i0 = 1000000, i1 = 1000000;
          #pragma unroll
          for (int i = 0; i < 16; ++i) {
            const int e = i * 32 + lane;
            const float w = s_p[e];
            if (w > v0 || (w == v0 && e < i0)) { v1 = v0; i1 = i0; v0 = w; i0 = e; }
            else if (w > v1 || (w == v1 && e < i1)) { v1 = w; i1 = e; }
          }
          #pragma unroll 1
          for (int k = 0; k < K_top; ++k) {
            float bv = v0; int32_t bi = i0;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
              const float ov = __shfl_down(bv, off, 32);
              const int32_t oi = __shfl_down(bi, off, 32);
              if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            const int32_t win = __shfl(bi, 0, 32);
            if (lane == 0) {
              float wv = bv * inv_den; int32_t wi = bi;
              if (wi < 0 || wi >= N) { wi = k % N; wv = 0.0f; }
              s_top_w[k] = wv; s_top_i[k] = wi;
              if (win >= 0 && win < N) s_p[win] = -2.0f;
            }
            __syncwarp();
            if (i0 == win) {
              if (v1 > -1.5f) {
                v0 = v1; i0 = i1; v1 = -2.0f; i1 = 1000000;
              } else {
                v0 = -2.0f; i0 = 1000000;
                #pragma unroll 1
                for (int i = 0; i < 16; ++i) {
                  const int e = i * 32 + lane;
                  const float pv = s_p[e];
                  if (pv > v0 || (pv == v0 && e < i0)) { v1 = v0; i1 = i0; v0 = pv; i0 = e; }
                  else if (pv > v1 || (pv == v1 && e < i1)) { v1 = pv; i1 = e; }
                }
              }
            }
          }
          if (lane == 0) {
            int keep = K_top;
            if (prune_max_k > 0 && prune_max_k < keep) keep = prune_max_k;
            const bool need_prune = (prune_mass_thresh > 0.0f && prune_mass_thresh < 1.0f);
            float sum_cur = 0.0f;
            for (int k = 0; k < K_top; ++k) sum_cur += s_top_w[k];
            float inv_cur = 1.0f;
            #pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
              const float clamped = fmaxf(sum_cur, 6.103515625e-5f);
              if (is_neutr) {
                const float rs = eval_rsqrt(1, tbl, clamped, &ex_tot, &tl_tot);
                inv_cur = rs * rs;
              } else {
                inv_cur = 1.0f / clamped;
              }
              if (pass == 0 && need_prune) {
                const int min_k = (prune_min_k >= 1) ? ((prune_min_k < keep) ? prune_min_k : keep) : 1;
                float cum = 0.0f; int k_need = keep;
                for (int k = 0; k < keep; ++k) {
                  cum += s_top_w[k] * inv_cur;
                  if (k + 1 >= min_k && cum >= prune_mass_thresh) { k_need = k + 1; break; }
                }
                keep = k_need;
              }
              if (pass == 0 && keep < K_top) {
                sum_cur = 0.0f;
                for (int k = 0; k < keep; ++k) sum_cur += s_top_w[k];
              } else {
                break;
              }
            }
            for (int k = 0; k < keep; ++k) { sel_ids[k] = s_top_i[k]; sel_weights[k] = s_top_w[k] * inv_cur; }
            for (int k = keep; k < K_top; ++k) { sel_ids[k] = -1; sel_weights[k] = 0.0f; }
            if (is_neutr) {
              if (ex_tot != 0.0f) atomicAdd(d_ex + CH_MOE_ROUTER, ex_tot);
              if (tl_tot != 0.0f) atomicAdd(d_tl + CH_MOE_ROUTER, tl_tot);
            }
            d_coop_cnt[0] = 0u;
          }
        }
      }
    }
    }  // if constexpr (FUSE_SM)
    return;
  } else {
    // Wave 10B-v3 (W10-V5): 16B-uint4 0-sX-LDS L1D-Cached Small-Batch INT8 Router GEMM (9.6 us @ M=4!)
    if (vr) {
      const uint4* x4_base = reinterpret_cast<const uint4*>(x_fwht_h + static_cast<size_t>(m_off) * K);
      const size_t cols_u4 = static_cast<size_t>(K) >> 3;
      const int nb16 = K >> 4;
      float acc[BM];
      #pragma unroll
      for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
      if (m_cnt == BM) {
        for (int b16 = lane; b16 < nb16; b16 += 32) {
          const uint4 q16 = *reinterpret_cast<const uint4*>(rp + (b16 << 4));
          const size_t x_off = static_cast<size_t>(b16) << 1;
          rdna35_f16x2 wa[2], wb[2];
          rdna35_dequant_i8x4_f16x2(q16.x, wa);
          rdna35_dequant_i8x4_f16x2(q16.y, wb);
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            const uint4 x0 = x4_base[static_cast<size_t>(m) * cols_u4 + x_off];
            const rdna35_f16x2* p0 = reinterpret_cast<const rdna35_f16x2*>(&x0);
            acc[m] = rdna35_fdot2(wb[1], p0[3], rdna35_fdot2(wb[0], p0[2],
                     rdna35_fdot2(wa[1], p0[1], rdna35_fdot2(wa[0], p0[0], acc[m]))));
          }
          rdna35_dequant_i8x4_f16x2(q16.z, wa);
          rdna35_dequant_i8x4_f16x2(q16.w, wb);
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            const uint4 x1 = x4_base[static_cast<size_t>(m) * cols_u4 + x_off + 1];
            const rdna35_f16x2* p1 = reinterpret_cast<const rdna35_f16x2*>(&x1);
            acc[m] = rdna35_fdot2(wb[1], p1[3], rdna35_fdot2(wb[0], p1[2],
                     rdna35_fdot2(wa[1], p1[1], rdna35_fdot2(wa[0], p1[0], acc[m]))));
          }
        }
      } else {
        for (int b16 = lane; b16 < nb16; b16 += 32) {
          const uint4 q16 = *reinterpret_cast<const uint4*>(rp + (b16 << 4));
          const size_t x_off = static_cast<size_t>(b16) << 1;
          rdna35_f16x2 wa[2], wb[2];
          rdna35_dequant_i8x4_f16x2(q16.x, wa);
          rdna35_dequant_i8x4_f16x2(q16.y, wb);
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            if (m < m_cnt) {
              const uint4 x0 = x4_base[static_cast<size_t>(m) * cols_u4 + x_off];
              const rdna35_f16x2* p0 = reinterpret_cast<const rdna35_f16x2*>(&x0);
              acc[m] = rdna35_fdot2(wb[1], p0[3], rdna35_fdot2(wb[0], p0[2],
                       rdna35_fdot2(wa[1], p0[1], rdna35_fdot2(wa[0], p0[0], acc[m]))));
            }
          }
          rdna35_dequant_i8x4_f16x2(q16.z, wa);
          rdna35_dequant_i8x4_f16x2(q16.w, wb);
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            if (m < m_cnt) {
              const uint4 x1 = x4_base[static_cast<size_t>(m) * cols_u4 + x_off + 1];
              const rdna35_f16x2* p1 = reinterpret_cast<const rdna35_f16x2*>(&x1);
              acc[m] = rdna35_fdot2(wb[1], p1[3], rdna35_fdot2(wb[0], p1[2],
                       rdna35_fdot2(wa[1], p1[1], rdna35_fdot2(wa[0], p1[0], acc[m]))));
            }
          }
        }
      }
      const float sc = static_cast<float>(Ws[r]);
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
          const float v = warp_reduce_sum(acc[m]) * sc;
          if (lane == 0) Y[static_cast<size_t>(m_off + m) * N + r] = v;
        }
      }
    }
    if constexpr (FUSE_SM) {
      if (d_coop_cnt != nullptr && sel_ids != nullptr && N <= 512 && K_top > 0) {
        __shared__ int s_last;
        __shared__ float s_p[BM][512];
        __shared__ float s_red[BM][8];
        __shared__ float s_ex[BM][8];
        __shared__ float s_tl[BM][8];
        __shared__ float s_top_w[BM][16];
        __shared__ int32_t s_top_i[BM][16];
        __syncthreads();
        if (tid == 0) {
          __threadfence();
          s_last = (atomicAdd(d_coop_cnt, 1u) == static_cast<uint32_t>(gridDim.x) - 1u) ? 1 : 0;
        }
        __syncthreads();
        if (s_last) {
          __atomic_thread_fence(__ATOMIC_ACQUIRE);
          const FastSmemSplineRegs exp_r = load_fast_smem_spline_regs(TBL_EXP_ATTN);
          const int e0 = tid;
          const int e1 = tid + 256;
          float l0_v[BM], l1_v[BM];
          #pragma unroll
          for (int mm = 0; mm < BM; ++mm) {
            if (mm < m_cnt) {
              const uint32_t* Yu = reinterpret_cast<const uint32_t*>(Y + static_cast<size_t>(m_off + mm) * N);
              l0_v[mm] = (e0 < N) ? __uint_as_float(__atomic_load_n(Yu + e0, __ATOMIC_RELAXED)) : -1e30f;
              l1_v[mm] = (e1 < N) ? __uint_as_float(__atomic_load_n(Yu + e1, __ATOMIC_RELAXED)) : -1e30f;
              float wm = fmaxf(l0_v[mm], l1_v[mm]);
              #pragma unroll
              for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor(wm, off, 32));
              if (lane == 0) s_red[mm][wid] = wm;
            }
          }
          __syncthreads();
          #pragma unroll
          for (int mm = 0; mm < BM; ++mm) {
            if (mm < m_cnt) {
              float max_l = s_red[mm][0];
              #pragma unroll
              for (int w = 1; w < 8; ++w) max_l = fmaxf(max_l, s_red[mm][w]);
              float ex = 0.0f, tl = 0.0f;
              float w0 = (e0 < N) ? (l0_v[mm] - max_l) : 0.0f;
              float w1 = (e1 < N) ? (l1_v[mm] - max_l) : 0.0f;
              if constexpr (FLAT_EXP) {
                eval2_exp_flat_l1_nofb(is_neutr, w0, w1, exp_r, tbl, (e0 < N), (e1 < N), &ex, &tl);
              } else {
                eval2_exp_bl_l1_nofb(is_neutr, w0, w1, exp_r, tbl, (e0 < N), (e1 < N), &ex, &tl);
              }
              if (e0 >= N) w0 = -2.0f;
              if (e1 >= N) w1 = -2.0f;
              s_p[mm][e0] = w0;
              s_p[mm][e1] = w1;
              float ws = ((e0 < N) ? w0 : 0.0f) + ((e1 < N) ? w1 : 0.0f);
              ws = warp_reduce_sum(ws);
              if (is_neutr) { ex = warp_reduce_sum(ex); tl = warp_reduce_sum(tl); }
              if (lane == 0) {
                s_red[mm][wid] = ws;
                if (is_neutr) { s_ex[mm][wid] = ex; s_tl[mm][wid] = tl; }
              }
            }
          }
          __syncthreads();

          // All M tokens run Top-K selection + pruning in 100% PARALLEL on warps wid = 0..m_cnt-1!
          if (wid < m_cnt) {
            const int mm = wid;
            float wsum = 0.0f, ex_tot = 0.0f, tl_tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
              wsum += s_red[mm][w];
              if (is_neutr) { ex_tot += s_ex[mm][w]; tl_tot += s_tl[mm][w]; }
            }
            float inv_den = 0.0f;
            if (lane == 0) {
              float ex_r = 0.0f, tl_r = 0.0f;
              inv_den = is_neutr ? eval_fast_softmax_recip(tbl, wsum, N, &ex_r, &tl_r) : (1.0f / wsum);
              ex_tot += ex_r; tl_tot += tl_r;
            }
            float v0 = -2.0f, v1 = -2.0f;
            int32_t i0 = 1000000, i1 = 1000000;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
              const int e = i * 32 + lane;
              const float w = s_p[mm][e];
              if (w > v0 || (w == v0 && e < i0)) { v1 = v0; i1 = i0; v0 = w; i0 = e; }
              else if (w > v1 || (w == v1 && e < i1)) { v1 = w; i1 = e; }
            }
            #pragma unroll 1
            for (int k = 0; k < K_top; ++k) {
              float bv = v0; int32_t bi = i0;
              #pragma unroll
              for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down(bv, off, 32);
                const int32_t oi = __shfl_down(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
              }
              const int32_t win = __shfl(bi, 0, 32);
              if (lane == 0) {
                float wv = bv * inv_den; int32_t wi = bi;
                if (wi < 0 || wi >= N) { wi = k % N; wv = 0.0f; }
                s_top_w[mm][k] = wv; s_top_i[mm][k] = wi;
                if (win >= 0 && win < N) s_p[mm][win] = -2.0f;
              }
              __syncwarp();
              if (i0 == win) {
                if (v1 > -1.5f) {
                  v0 = v1; i0 = i1; v1 = -2.0f; i1 = 1000000;
                } else {
                  v0 = -2.0f; i0 = 1000000;
                  #pragma unroll 1
                  for (int i = 0; i < 16; ++i) {
                    const int e = i * 32 + lane;
                    const float pv = s_p[mm][e];
                    if (pv > v0 || (pv == v0 && e < i0)) { v1 = v0; i1 = i0; v0 = pv; i0 = e; }
                    else if (pv > v1 || (pv == v1 && e < i1)) { v1 = pv; i1 = e; }
                  }
                }
              }
            }
            if (lane == 0) {
              int keep = K_top;
              if (prune_max_k > 0 && prune_max_k < keep) keep = prune_max_k;
              const bool need_prune = (prune_mass_thresh > 0.0f && prune_mass_thresh < 1.0f);
              float sum_cur = 0.0f;
              for (int k = 0; k < K_top; ++k) sum_cur += s_top_w[mm][k];
              float inv_cur = 1.0f;
              #pragma unroll 1
              for (int pass = 0; pass < 2; ++pass) {
                const float clamped = fmaxf(sum_cur, 6.103515625e-5f);
                if (is_neutr) {
                  const float rs = eval_rsqrt(1, tbl, clamped, &ex_tot, &tl_tot);
                  inv_cur = rs * rs;
                } else {
                  inv_cur = 1.0f / clamped;
                }
                if (pass == 0 && need_prune) {
                  const int min_k = (prune_min_k >= 1) ? ((prune_min_k < keep) ? prune_min_k : keep) : 1;
                  float cum = 0.0f; int k_need = keep;
                  for (int k = 0; k < keep; ++k) {
                    cum += s_top_w[mm][k] * inv_cur;
                    if (k + 1 >= min_k && cum >= prune_mass_thresh) { k_need = k + 1; break; }
                  }
                  keep = k_need;
                }
                if (pass == 0 && keep < K_top) {
                  sum_cur = 0.0f;
                  for (int k = 0; k < keep; ++k) sum_cur += s_top_w[mm][k];
                } else {
                  break;
                }
              }
              int32_t* sm_ids = sel_ids + static_cast<size_t>(m_off + mm) * K_top;
              float*   sm_w   = sel_weights + static_cast<size_t>(m_off + mm) * K_top;
              for (int k = 0; k < keep; ++k) { sm_ids[k] = s_top_i[mm][k]; sm_w[k] = s_top_w[mm][k] * inv_cur; }
              for (int k = keep; k < K_top; ++k) { sm_ids[k] = -1; sm_w[k] = 0.0f; }
              if (is_neutr) {
                if (ex_tot != 0.0f) atomicAdd(d_ex + CH_MOE_ROUTER, ex_tot);
                if (tl_tot != 0.0f) atomicAdd(d_tl + CH_MOE_ROUTER, tl_tot);
              }
            }
          }
          __syncthreads();
          if (tid == 0) d_coop_cnt[0] = 0u;
        }
      }
    }
  }
}

// W9-D3a: M=1 0-LDS Cached-L1D Horizontal-Grid Fused GDN Projections (I4_H qkv+z + BF16 beta+alpha!)
// Wave 9B: 0 B LDS, 0 __syncthreads(), 8 rows/CTA x 32L/r, cached uint4 loads + REGX (~49 us vs 84 us!)
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(16, 16)))
#else
__global__ __launch_bounds__(256)
#endif
void k_rdna35_gdn_qkvzba_m1_i4h(
    const uint8_t* __restrict__ qkv_ptr, int32_t qkv_rows, int32_t qkv_rb, float* __restrict__ y_qkv,
    const uint8_t* __restrict__ z_ptr,   int32_t z_rows,   int32_t z_rb,   float* __restrict__ y_z,
    const uint8_t* __restrict__ b_ptr,   int32_t b_rows,   int32_t b_rb,   float* __restrict__ y_b,
    const uint8_t* __restrict__ a_ptr,   int32_t a_rows,   int32_t a_rb,   float* __restrict__ y_a,
    int32_t cols, const float* __restrict__ x_f32, const __half* __restrict__ x_fwht_h) {
  const int bx = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int n_b   = (b_rows + 7) >> 3;
  const int n_a   = (a_rows + 7) >> 3;
  const int n_ba  = n_b + n_a;
  const int n_qkv = (qkv_rows + 7) >> 3;

  // Wave 11: Schedule heavier BF16 beta+alpha CTAs FIRST (longest-job-first -> eliminates 8-CTA BF16 tail wave!)
  if (bx < n_ba) {
    const bool is_b = (bx < n_b);
    const int r = (is_b ? bx : (bx - n_b)) * 8 + wid;
    const int rows = is_b ? b_rows : a_rows;
    if (r >= rows) return;
    const uint8_t* rp = (is_b ? b_ptr : a_ptr) + static_cast<size_t>(r) * (is_b ? b_rb : a_rb);
    float* y_out = is_b ? y_b : y_a;
    const float4* x4 = reinterpret_cast<const float4*>(x_f32);
    const int nb8 = cols >> 3;
    float acc = 0.0f;
    for (int b8 = lane; b8 < nb8; b8 += 32) {
      const uint4 wu = *reinterpret_cast<const uint4*>(rp + (b8 << 4));
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
      const float4 xa = x4[(b8 << 1) + 0];
      const float4 xb = x4[(b8 << 1) + 1];
      acc = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
            fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc))))))));
    }
    const float v = warp_reduce_sum(acc);
    if (lane == 0) y_out[r] = v;
  } else {
    const int lbx = bx - n_ba;
    const bool is_qkv = (lbx < n_qkv);
    const int r = (is_qkv ? lbx : (lbx - n_qkv)) * 8 + wid;
    const int rows = is_qkv ? qkv_rows : z_rows;
    if (r >= rows) return;
    const uint8_t* base = is_qkv ? qkv_ptr : z_ptr;
    const int32_t rb = is_qkv ? qkv_rb : z_rb;
    float* y_out = is_qkv ? y_qkv : y_z;
    const uint8_t* rp = base + static_cast<size_t>(r) * rb;
    const uint4* x4_base = reinterpret_cast<const uint4*>(x_fwht_h);
    const int nb32 = cols >> 5;
    float acc = 0.0f;
    for (int b32 = lane; b32 < nb32; b32 += 32) {
      const uint4 q32 = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
      const uint4* x4 = x4_base + (b32 << 2);
      const uint4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
      acc += rdna35_dot8_i4_fdot2(q32.x, reinterpret_cast<const rdna35_f16x2*>(&x0)) +
             rdna35_dot8_i4_fdot2(q32.y, reinterpret_cast<const rdna35_f16x2*>(&x1)) +
             rdna35_dot8_i4_fdot2(q32.z, reinterpret_cast<const rdna35_f16x2*>(&x2)) +
             rdna35_dot8_i4_fdot2(q32.w, reinterpret_cast<const rdna35_f16x2*>(&x3));
    }
    const float v = warp_reduce_sum(acc);
    if (lane == 0) {
      const float sc = static_cast<float>(*reinterpret_cast<const _Float16*>(rp + i4h_scale_off(cols)));
      y_out[r] = v * sc;
    }
  }
}

// W9-D3b: M=1 0-LDS Cached-L1D Horizontal-Grid Fused Full-Attn Projections (I4_H q+k+v + optional qsa_qk!)
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256)))
#else
__global__ __launch_bounds__(256)
#endif
void k_rdna35_attn_qkv_m1_i4h(
    const uint8_t* __restrict__ q_ptr,   int32_t q_rows,   int32_t q_rb,   float* __restrict__ y_q,
    const uint8_t* __restrict__ k_ptr,   int32_t k_rows,   int32_t k_rb,   float* __restrict__ y_k,
    const uint8_t* __restrict__ v_ptr,   int32_t v_rows,   int32_t v_rb,   float* __restrict__ y_v,
    const uint8_t* __restrict__ qsa_ptr, int32_t qsa_rows, int32_t qsa_rb, float* __restrict__ y_qsa,
    int32_t cols, const __half* __restrict__ x_fwht_h) {
  const int bx = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int n_q = (q_rows + 7) >> 3;
  const int n_k = (k_rows + 7) >> 3;
  const int n_v = (v_rows + 7) >> 3;

  const uint8_t* base = nullptr;
  int32_t rows = 0, rb = 0, r = 0;
  float* y_out = nullptr;
  if (bx < n_q) {
    base = q_ptr; rows = q_rows; rb = q_rb; r = bx * 8 + wid; y_out = y_q;
  } else if (bx < n_q + n_k) {
    base = k_ptr; rows = k_rows; rb = k_rb; r = (bx - n_q) * 8 + wid; y_out = y_k;
  } else if (bx < n_q + n_k + n_v) {
    base = v_ptr; rows = v_rows; rb = v_rb; r = (bx - n_q - n_k) * 8 + wid; y_out = y_v;
  } else {
    base = qsa_ptr; rows = qsa_rows; rb = qsa_rb; r = (bx - n_q - n_k - n_v) * 8 + wid; y_out = y_qsa;
  }
  if (r >= rows || base == nullptr) return;
  const uint8_t* rp = base + static_cast<size_t>(r) * rb;
  const uint4* x4_base = reinterpret_cast<const uint4*>(x_fwht_h);
  const int nb32 = cols >> 5;
  float acc = 0.0f;
  for (int b32 = lane; b32 < nb32; b32 += 32) {
    const uint4 q32 = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
    const uint4* x4 = x4_base + (b32 << 2);
    const uint4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
    acc += rdna35_dot8_i4_fdot2(q32.x, reinterpret_cast<const rdna35_f16x2*>(&x0)) +
           rdna35_dot8_i4_fdot2(q32.y, reinterpret_cast<const rdna35_f16x2*>(&x1)) +
           rdna35_dot8_i4_fdot2(q32.z, reinterpret_cast<const rdna35_f16x2*>(&x2)) +
           rdna35_dot8_i4_fdot2(q32.w, reinterpret_cast<const rdna35_f16x2*>(&x3));
  }
  const float v = warp_reduce_sum(acc);
  if (lane == 0) {
    const float sc = static_cast<float>(*reinterpret_cast<const _Float16*>(rp + i4h_scale_off(cols)));
    y_out[r] = v * sc;
  }
}

// Wave 10B-v3 (W10-V1b): 16B-uint4 16w/SIMD 0-LDS M=2..4 Horizontal-Grid Fused GDN Projections (beta+alpha FIRST, compile-time BM!)
template <int BM>
__global__
#ifdef STRATA_HIP_AMD
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(16, 16)))
#else
__launch_bounds__(256)
#endif
void k_rdna35_gdn_qkvzba_small_i4h(
    const uint8_t* __restrict__ qkv_ptr, int32_t qkv_rows, int32_t qkv_rb, float* __restrict__ y_qkv,
    const uint8_t* __restrict__ z_ptr,   int32_t z_rows,   int32_t z_rb,   float* __restrict__ y_z,
    const uint8_t* __restrict__ b_ptr,   int32_t b_rows,   int32_t b_rb,   float* __restrict__ y_b,
    const uint8_t* __restrict__ a_ptr,   int32_t a_rows,   int32_t a_rb,   float* __restrict__ y_a,
    int32_t cols, int32_t M, const float* __restrict__ x_f32, const __half* __restrict__ x_fwht_h) {
  (void)M;
  const int bx = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int n_b   = (b_rows + 7) >> 3;
  const int n_a   = (a_rows + 7) >> 3;
  const int n_qkv = (qkv_rows + 7) >> 3;

  if (bx < n_b + n_a) {
    const bool is_b = (bx < n_b);
    const int r = (is_b ? bx : (bx - n_b)) * 8 + wid;
    const int rows = is_b ? b_rows : a_rows;
    if (r >= rows) return;
    const uint8_t* rp = (is_b ? b_ptr : a_ptr) + static_cast<size_t>(r) * (is_b ? b_rb : a_rb);
    float* y_out = is_b ? y_b : y_a;
    const float4* x4 = reinterpret_cast<const float4*>(x_f32);
    const size_t cols_f4 = static_cast<size_t>(cols) >> 2;
    const int nb8 = cols >> 3;
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
    for (int b8 = lane; b8 < nb8; b8 += 32) {
      const uint4 wu = *reinterpret_cast<const uint4*>(rp + (b8 << 4));
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const float4* xm = x4 + static_cast<size_t>(m) * cols_f4 + (b8 << 1);
        const float4 xa = xm[0], xb = xm[1];
        acc[m] = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
                 fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc[m]))))))));
      }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float v = warp_reduce_sum(acc[m]);
      if (lane == 0) y_out[static_cast<size_t>(m) * rows + r] = v;
    }
  } else {
    const int lbx = bx - (n_b + n_a);
    const bool is_qkv = (lbx < n_qkv);
    const int r = (is_qkv ? lbx : (lbx - n_qkv)) * 8 + wid;
    const int rows = is_qkv ? qkv_rows : z_rows;
    if (r >= rows) return;
    const uint8_t* base = is_qkv ? qkv_ptr : z_ptr;
    const int32_t rb = is_qkv ? qkv_rb : z_rb;
    float* y_out = is_qkv ? y_qkv : y_z;
    const uint8_t* rp = base + static_cast<size_t>(r) * rb;
    const uint4* x4_base = reinterpret_cast<const uint4*>(x_fwht_h);
    const size_t cols_u4 = static_cast<size_t>(cols) >> 3;
    const int nb32 = cols >> 5;
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
    for (int b32 = lane; b32 < nb32; b32 += 32) {
      const uint4 q32 = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
      rdna35_dot32_i4_fdot2_exact<BM>(q32, x4_base, b32, cols_u4, acc);
    }
    const float sc = static_cast<float>(*reinterpret_cast<const _Float16*>(rp + i4h_scale_off(cols)));
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float v = warp_reduce_sum(acc[m]) * sc;
      if (lane == 0) y_out[static_cast<size_t>(m) * rows + r] = v;
    }
  }
}

// Wave 10B-v3 (W10-V1c): 16B-uint4 16w/SIMD 0-LDS M=2..4 Horizontal-Grid Fused Full-Attn Projections (compile-time BM!)
template <int BM>
__global__
#ifdef STRATA_HIP_AMD
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(16, 16)))
#else
__launch_bounds__(256)
#endif
void k_rdna35_attn_qkv_small_i4h(
    const uint8_t* __restrict__ q_ptr,   int32_t q_rows,   int32_t q_rb,   float* __restrict__ y_q,
    const uint8_t* __restrict__ k_ptr,   int32_t k_rows,   int32_t k_rb,   float* __restrict__ y_k,
    const uint8_t* __restrict__ v_ptr,   int32_t v_rows,   int32_t v_rb,   float* __restrict__ y_v,
    const uint8_t* __restrict__ qsa_ptr, int32_t qsa_rows, int32_t qsa_rb, float* __restrict__ y_qsa,
    int32_t cols, int32_t M, const __half* __restrict__ x_fwht_h) {
  (void)M;
  const int bx = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int n_q = (q_rows + 7) >> 3;
  const int n_k = (k_rows + 7) >> 3;
  const int n_v = (v_rows + 7) >> 3;

  const uint8_t* base = nullptr;
  int32_t rows = 0, rb = 0, r = 0;
  float* y_out = nullptr;
  if (bx < n_q) {
    base = q_ptr; rows = q_rows; rb = q_rb; r = bx * 8 + wid; y_out = y_q;
  } else if (bx < n_q + n_k) {
    base = k_ptr; rows = k_rows; rb = k_rb; r = (bx - n_q) * 8 + wid; y_out = y_k;
  } else if (bx < n_q + n_k + n_v) {
    base = v_ptr; rows = v_rows; rb = v_rb; r = (bx - n_q - n_k) * 8 + wid; y_out = y_v;
  } else {
    base = qsa_ptr; rows = qsa_rows; rb = qsa_rb; r = (bx - n_q - n_k - n_v) * 8 + wid; y_out = y_qsa;
  }
  if (r >= rows || base == nullptr) return;
  const uint8_t* rp = base + static_cast<size_t>(r) * rb;
  const uint4* x4_base = reinterpret_cast<const uint4*>(x_fwht_h);
  const size_t cols_u4 = static_cast<size_t>(cols) >> 3;
  const int nb32 = cols >> 5;
  float acc[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
  for (int b32 = lane; b32 < nb32; b32 += 32) {
    const uint4 q32 = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
    rdna35_dot32_i4_fdot2_exact<BM>(q32, x4_base, b32, cols_u4, acc);
  }
  const float sc = static_cast<float>(*reinterpret_cast<const _Float16*>(rp + i4h_scale_off(cols)));
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    const float v = warp_reduce_sum(acc[m]) * sc;
    if (lane == 0) y_out[static_cast<size_t>(m) * rows + r] = v;
  }
}

// W9-D3c / Wave 9F: M=1 64-CTA x 256-thr (uint32_t 2-BF16, 128B/row single-tx coalesced, 0 shuffles!) GDN Recurrence + Coop H256 FWHT!
// Moves s_beta/s_decay after initial state_S burst (0 startup stall) + 4 CTAs/H256 (== 3u)!
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(16, 16)))
#else
__global__ __launch_bounds__(256, 2)
#endif
void k_rdna35_gdn_rec_m1_v4(
    const float* __restrict__ qkv_act, const float* __restrict__ beta_raw, const float* __restrict__ alpha_raw,
    const float* __restrict__ ssm_dt, const float* __restrict__ ssm_a,
    __nv_bfloat16* __restrict__ state_S, float* __restrict__ gdn_raw_out,
    int32_t conv_dim, int32_t Hk, int32_t Hv,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    const float* __restrict__ z_in = nullptr,
    const float* __restrict__ ssm_norm = nullptr,
    __half* __restrict__ dst_fwht_h = nullptr,
    float rms_eps = 1e-6f,
    uint32_t* __restrict__ d_coop_cnt = nullptr) {
  (void)conv_dim;
  const int hv = static_cast<int>(blockIdx.x);
  const int ch = static_cast<int>(blockIdx.y);  // 0..1 -> 64 cols/CTA (32 x uint32_t = 128 B/row coalesced!)
  if (hv >= Hv) return;
  const int c0 = ch * 64;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int hk = hv % Hk;

  __shared__ float s_q[128], s_k[128];
  __shared__ __align__(8) float s_p[8][64];
  __shared__ float s_beta, s_decay;
  __shared__ int s_last;

  float beta_in = 0.0f, alpha_in = 0.0f, dt_in = 0.0f, a_in = 0.0f;
  if (tid < 128) s_q[tid] = __ldg(qkv_act + hk * 128 + tid);
  else           s_k[tid - 128] = __ldg(qkv_act + (Hk + hk) * 128 + (tid - 128));
  if (tid == 0) beta_in = __ldg(beta_raw + hv);
  if (tid == 32) {
    alpha_in = __ldg(alpha_raw + hv);
    dt_in    = __ldg(ssm_dt + hv);
    a_in     = __ldg(ssm_a + hv);
  }
  __syncthreads();

  const int c2 = lane << 1;  // 0, 2, ..., 62 -> 2 BF16/lane = 128B/row single coalesced cacheline!
  uint32_t* Sb_u32 = reinterpret_cast<uint32_t*>(state_S + static_cast<size_t>(hv) * 16384 + c0) + lane;

  float kv0 = 0.0f, kv1 = 0.0f;
  uint32_t reg[16];
  #pragma unroll
  for (int it = 0; it < 16; ++it) {
    const int r = wid * 16 + it;
    const uint32_t u = __ldg(Sb_u32 + static_cast<size_t>(r) * 64);
    reg[it] = u;
    const float rk = s_k[r];
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
    kv0 = fmaf(f.x, rk, kv0);
    kv1 = fmaf(f.y, rk, kv1);
  }
  *reinterpret_cast<float2*>(&s_p[wid][c2]) = make_float2(kv0, kv1);
  if (tid == 0) {
    float ex_b = 0.0f, tl_b = 0.0f;
    const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
    s_beta = eval1_sigmoid_flat_l1_nofb(is_neutr, beta_in, sig_r, tbl, &ex_b, &tl_b);
    if (is_neutr && ch == 0) {
      if (ex_b != 0.0f) atomicAdd(d_ex + CH_GDN_SIG_BETA_Z, ex_b);
      if (tl_b != 0.0f) atomicAdd(d_tl + CH_GDN_SIG_BETA_Z, tl_b);
    }
  }
  if (tid == 32) {
    float ex_g = 0.0f, tl_g = 0.0f;
    const FastSmemSplineRegs exp_r = load_fast_smem_spline_regs(TBL_EXP_DECAY);
    const float sp = eval_softplus(is_neutr, tbl, alpha_in + dt_in, &ex_g, &tl_g);
    s_decay = eval1_exp_flat_l1_nofb(is_neutr, sp * a_in, exp_r, tbl, &ex_g, &tl_g);
    if (is_neutr && ch == 0) {
      if (ex_g != 0.0f) atomicAdd(d_ex + CH_GDN_SOFTPLUS_EXP, ex_g);
      if (tl_g != 0.0f) atomicAdd(d_tl + CH_GDN_SOFTPLUS_EXP, tl_g);
    }
  }
  __syncthreads();

  const float g_val = s_decay;
  const float b_val = s_beta;
  const float2 vv = __ldg(reinterpret_cast<const float2*>(qkv_act + (2 * Hk * 128) + hv * 128 + c0 + c2));
  const float kc0 = s_p[0][c2    ] + s_p[1][c2    ] + s_p[2][c2    ] + s_p[3][c2    ]
                  + s_p[4][c2    ] + s_p[5][c2    ] + s_p[6][c2    ] + s_p[7][c2    ];
  const float kc1 = s_p[0][c2 + 1] + s_p[1][c2 + 1] + s_p[2][c2 + 1] + s_p[3][c2 + 1]
                  + s_p[4][c2 + 1] + s_p[5][c2 + 1] + s_p[6][c2 + 1] + s_p[7][c2 + 1];
  const float d0 = (vv.x - g_val * kc0) * b_val;
  const float d1 = (vv.y - g_val * kc1) * b_val;

  float oa0 = 0.0f, oa1 = 0.0f;
  #pragma unroll
  for (int it = 0; it < 16; ++it) {
    const int r = wid * 16 + it;
    const uint32_t u = reg[it];
    const float rk = s_k[r], rq = s_q[r];
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
    const float n0 = fmaf(g_val, f.x, rk * d0);
    const float n1 = fmaf(g_val, f.y, rk * d1);
    const __nv_bfloat162 b = __floats2bfloat162_rn(n0, n1);
    Sb_u32[static_cast<size_t>(r) * 64] = *reinterpret_cast<const uint32_t*>(&b);
    oa0 = fmaf(n0, rq, oa0);
    oa1 = fmaf(n1, rq, oa1);
  }
  __syncthreads();
  *reinterpret_cast<float2*>(&s_p[wid][c2]) = make_float2(oa0, oa1);
  __syncthreads();
  if (tid < 64) {
    const float oc = s_p[0][tid] + s_p[1][tid] + s_p[2][tid] + s_p[3][tid]
                   + s_p[4][tid] + s_p[5][tid] + s_p[6][tid] + s_p[7][tid];
    constexpr float q_scale = 0.08838834764831845f;
    gdn_raw_out[hv * 128 + c0 + tid] = oc * q_scale;
  }
  if (dst_fwht_h != nullptr && d_coop_cnt != nullptr) {
    const int b = hv >> 1;
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      s_last = (atomicAdd(&d_coop_cnt[b], 1u) == 3u) ? 1 : 0;
    }
    __syncthreads();
    if (s_last && wid == 0) {
      __atomic_thread_fence(__ATOMIC_ACQUIRE);
      const int l16 = lane & 15;
      const int base = (b << 8) + (lane << 3);
      const uint32_t* gp = reinterpret_cast<const uint32_t*>(gdn_raw_out + base);
      float o[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        o[i] = __uint_as_float(__atomic_load_n(gp + i, __ATOMIC_RELAXED));
      }
      const float4 z0 = *reinterpret_cast<const float4*>(z_in + base);
      const float4 z1 = *reinterpret_cast<const float4*>(z_in + base + 4);
      const float4 nw0 = __ldg(reinterpret_cast<const float4*>(ssm_norm) + (l16 << 1));
      const float4 nw1 = __ldg(reinterpret_cast<const float4*>(ssm_norm) + (l16 << 1) + 1);
      float sq = fmaf(o[0], o[0], fmaf(o[1], o[1], fmaf(o[2], o[2], fmaf(o[3], o[3],
                 fmaf(o[4], o[4], fmaf(o[5], o[5], fmaf(o[6], o[6], o[7] * o[7])))))));
      sq += __shfl_xor(sq, 8, 16);
      sq += __shfl_xor(sq, 4, 16);
      sq += __shfl_xor(sq, 2, 16);
      sq += __shfl_xor(sq, 1, 16);
      float ex_r = 0.0f, tl_r = 0.0f;
      float inv = 0.0f;
      if (l16 == 0) inv = eval_rsqrt(is_neutr, tbl, sq * (1.0f / 128.0f) + rms_eps, &ex_r, &tl_r);
      inv = __shfl(inv, lane & 16, 32);

      float ex_z = 0.0f, tl_z = 0.0f;
      float zv0[4] = {z0.x, z0.y, z0.z, z0.w};
      float zv1[4] = {z1.x, z1.y, z1.z, z1.w};
      const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
      eval4_sigmoid_flat_l1_nofb(is_neutr, zv0, sig_r, tbl, &ex_z, &tl_z);
      eval4_sigmoid_flat_l1_nofb(is_neutr, zv1, sig_r, tbl, &ex_z, &tl_z);
      float v[8] = {
        (o[0] * inv * nw0.x) * zv0[0], (o[1] * inv * nw0.y) * zv0[1],
        (o[2] * inv * nw0.z) * zv0[2], (o[3] * inv * nw0.w) * zv0[3],
        (o[4] * inv * nw1.x) * zv1[0], (o[5] * inv * nw1.y) * zv1[1],
        (o[6] * inv * nw1.z) * zv1[2], (o[7] * inv * nw1.w) * zv1[3]
      };
      rdna35_warp_fwht_256(v, lane);
      rdna35_f16x2* dp = reinterpret_cast<rdna35_f16x2*>(dst_fwht_h + (b << 8)) + (lane << 2);
      dp[0] = rdna35_f2_to_h2_clamped(make_float2(v[0], v[1]));
      dp[1] = rdna35_f2_to_h2_clamped(make_float2(v[2], v[3]));
      dp[2] = rdna35_f2_to_h2_clamped(make_float2(v[4], v[5]));
      dp[3] = rdna35_f2_to_h2_clamped(make_float2(v[6], v[7]));
      if (is_neutr) {
        ex_r = warp_reduce_sum(ex_r); tl_r = warp_reduce_sum(tl_r);
        ex_z = warp_reduce_sum(ex_z); tl_z = warp_reduce_sum(tl_z);
        if (lane == 0) {
          if (ex_r != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex_r);
          if (tl_r != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl_r);
          if (ex_z != 0.0f) atomicAdd(d_ex + CH_GDN_SIG_BETA_Z, ex_z);
          if (tl_z != 0.0f) atomicAdd(d_tl + CH_GDN_SIG_BETA_Z, tl_z);
        }
      }
      if (lane == 0) d_coop_cnt[b] = 0u;
    }
  }
}

// Wave 11: M=2..8 Single-Pass Fused GDN Conv1D (K=4) + SiLU + Q/K L2-Norm (+ optional pre-verify conv_state backup!)
// Keeps conv history (s0,s1,s2) in registers across all M tokens -> writes conv_state ONCE & kills 36 k_gdn_l2_norm_batch launches!
// Grid: conv_dim >> 7 (1 CTA = 128 channels = 1 head of dk=128), Block: 128
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(16, 16)))
#else
__global__ __launch_bounds__(128)
#endif
void k_rdna35_gdn_conv_silu_l2_small(
    const float* __restrict__ qkv_in, const float* __restrict__ conv_w,
    float* __restrict__ conv_state, float* __restrict__ qkv_out,
    int32_t conv_dim, int32_t Hk, int32_t M, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    float* __restrict__ conv_state_bak = nullptr,
    int32_t tree_alt_start = 0) {
  const int blk = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int c   = (blk << 7) + tid;
  if (c >= conv_dim) return;
  float* st_g = conv_state + static_cast<size_t>(c) * 3;
  const float4 w4 = *reinterpret_cast<const float4*>(conv_w + static_cast<size_t>(c) * 4);
  float s0 = st_g[0], s1 = st_g[1], s2 = st_g[2];
  if (conv_state_bak != nullptr) {
    float* sb = conv_state_bak + static_cast<size_t>(c) * 3;
    sb[0] = s0; sb[1] = s1; sb[2] = s2;
  }
  const float b0 = s0, b1 = s1, b2 = s2;
  const bool need_l2 = (blk < 2 * Hk);
  const int wid = tid >> 5, lane = tid & 31;
  __shared__ float smem[4];
  __shared__ float s_inv;
  float ex_c = 0.0f, tl_c = 0.0f;
  const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);

  #pragma unroll 1
  for (int m = 0; m < M; ++m) {
    if (tree_alt_start > 0 && m == tree_alt_start) {
      s0 = b0; s1 = b1; s2 = b2;
    }
    const float cur = __ldg(qkv_in + static_cast<size_t>(m) * conv_dim + c);
    const float acc = fmaf(w4.w, cur, fmaf(w4.z, s2, fmaf(w4.y, s1, w4.x * s0)));
    s0 = s1; s1 = s2; s2 = cur;
    float v = eval1_silu_bl_l1_nofb(is_neutr, acc, silu_r, tbl, &ex_c, &tl_c);
    if (need_l2) {
      float sq = warp_reduce_sum(v * v);
      if (lane == 0) smem[wid] = sq;
      __syncthreads();
      if (tid == 0) {
        const float tot = smem[0] + smem[1] + smem[2] + smem[3];
        float ex_l = 0.0f, tl_l = 0.0f;
        s_inv = eval_rsqrt(is_neutr, tbl, tot + eps, &ex_l, &tl_l);
        if (is_neutr) {
          if (ex_l != 0.0f) atomicAdd(d_ex + CH_GDN_L2_RSQRT, ex_l);
          if (tl_l != 0.0f) atomicAdd(d_tl + CH_GDN_L2_RSQRT, tl_l);
        }
      }
      __syncthreads();
      v *= s_inv;
    }
    qkv_out[static_cast<size_t>(m) * conv_dim + c] = v;
  }
  st_g[0] = s0; st_g[1] = s1; st_g[2] = s2;
  if (is_neutr) cta_record_telemetry<4>(ex_c, tl_c, d_ex, d_tl, CH_GDN_SILU_CONV);
}

// Wave 10B-v2: M=2..8 64-CTA x 256-thr Register-Resident Coalesced GDN Recurrence + Optional Backup + Parallel M-Warp Coop Norm+Gate+H256 FWHT!
// Reads & writes 1.05 MB state_S ONCE across all M tokens + fuses gdn_norm_gate + fwht (~0.55 ms vs 1.64 ms across 36 layers!)
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(16, 16)))
#else
__global__ __launch_bounds__(256, 2)
#endif
void k_rdna35_gdn_rec_small(
    const float* __restrict__ qkv_act, const float* __restrict__ beta_raw, const float* __restrict__ alpha_raw,
    const float* __restrict__ ssm_dt, const float* __restrict__ ssm_a,
    __nv_bfloat16* __restrict__ state_S, float* __restrict__ gdn_raw_out,
    int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t M,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    __nv_bfloat16* __restrict__ state_S_bak = nullptr,
    const float* __restrict__ z_in = nullptr,
    const float* __restrict__ ssm_norm = nullptr,
    __half* __restrict__ dst_fwht_h = nullptr,
    float rms_eps = 1e-6f,
    uint32_t* __restrict__ d_coop_cnt = nullptr) {
  const int hv = static_cast<int>(blockIdx.x);
  const int ch = static_cast<int>(blockIdx.y);
  if (hv >= Hv) return;
  const int c0 = ch * 64;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int hk = hv % Hk;
  const int c2 = lane << 1;

  __shared__ float s_q[128], s_k[128];
  __shared__ __align__(8) float s_p[8][64];
  __shared__ float s_beta, s_decay;
  __shared__ int s_last;

  uint32_t* Sb_u32 = reinterpret_cast<uint32_t*>(state_S + static_cast<size_t>(hv) * 16384 + c0) + lane;
  uint32_t* Bak_u32 = (state_S_bak != nullptr)
      ? (reinterpret_cast<uint32_t*>(state_S_bak + static_cast<size_t>(hv) * 16384 + c0) + lane)
      : nullptr;

  uint32_t reg[16];
  #pragma unroll
  for (int it = 0; it < 16; ++it) {
    const int r = wid * 16 + it;
    const uint32_t u = __ldg(Sb_u32 + static_cast<size_t>(r) * 64);
    reg[it] = u;
    if (Bak_u32 != nullptr) Bak_u32[static_cast<size_t>(r) * 64] = u;
  }

  float dt_in = 0.0f, a_in = 0.0f;
  if (tid == 32) {
    dt_in = __ldg(ssm_dt + hv);
    a_in  = __ldg(ssm_a + hv);
  }
  float ex_b = 0.0f, tl_b = 0.0f, ex_g = 0.0f, tl_g = 0.0f;

  #pragma unroll 1
  for (int m = 0; m < M; ++m) {
    const float* qm = qkv_act + static_cast<size_t>(m) * conv_dim;
    if (tid < 128) s_q[tid]       = __ldg(qm + hk * 128 + tid);
    else           s_k[tid - 128] = __ldg(qm + (Hk + hk) * 128 + (tid - 128));
    if (tid == 0) {
      const float beta_in = __ldg(beta_raw + static_cast<size_t>(m) * Hv + hv);
      const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
      s_beta = eval1_sigmoid_flat_l1_nofb(is_neutr, beta_in, sig_r, tbl, &ex_b, &tl_b);
    }
    if (tid == 32) {
      const float alpha_in = __ldg(alpha_raw + static_cast<size_t>(m) * Hv + hv);
      const FastSmemSplineRegs exp_r = load_fast_smem_spline_regs(TBL_EXP_DECAY);
      const float sp = eval_softplus(is_neutr, tbl, alpha_in + dt_in, &ex_g, &tl_g);
      s_decay = eval1_exp_flat_l1_nofb(is_neutr, sp * a_in, exp_r, tbl, &ex_g, &tl_g);
    }
    __syncthreads();

    float kv0 = 0.0f, kv1 = 0.0f;
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
      const int r = wid * 16 + it;
      const uint32_t u = reg[it];
      const float rk = s_k[r];
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
      kv0 = fmaf(f.x, rk, kv0);
      kv1 = fmaf(f.y, rk, kv1);
    }
    *reinterpret_cast<float2*>(&s_p[wid][c2]) = make_float2(kv0, kv1);
    __syncthreads();

    const float g_val = s_decay;
    const float b_val = s_beta;
    const float2 vv = __ldg(reinterpret_cast<const float2*>(qm + (2 * Hk * 128) + hv * 128 + c0 + c2));
    const float kc0 = s_p[0][c2    ] + s_p[1][c2    ] + s_p[2][c2    ] + s_p[3][c2    ]
                    + s_p[4][c2    ] + s_p[5][c2    ] + s_p[6][c2    ] + s_p[7][c2    ];
    const float kc1 = s_p[0][c2 + 1] + s_p[1][c2 + 1] + s_p[2][c2 + 1] + s_p[3][c2 + 1]
                    + s_p[4][c2 + 1] + s_p[5][c2 + 1] + s_p[6][c2 + 1] + s_p[7][c2 + 1];
    const float d0 = (vv.x - g_val * kc0) * b_val;
    const float d1 = (vv.y - g_val * kc1) * b_val;

    float oa0 = 0.0f, oa1 = 0.0f;
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
      const int r = wid * 16 + it;
      const uint32_t u = reg[it];
      const float rk = s_k[r], rq = s_q[r];
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
      const float n0 = fmaf(g_val, f.x, rk * d0);
      const float n1 = fmaf(g_val, f.y, rk * d1);
      const __nv_bfloat162 b = __floats2bfloat162_rn(n0, n1);
      reg[it] = *reinterpret_cast<const uint32_t*>(&b);
      oa0 = fmaf(n0, rq, oa0);
      oa1 = fmaf(n1, rq, oa1);
    }
    __syncthreads();
    *reinterpret_cast<float2*>(&s_p[wid][c2]) = make_float2(oa0, oa1);
    __syncthreads();
    if (tid < 64) {
      const float oc = s_p[0][tid] + s_p[1][tid] + s_p[2][tid] + s_p[3][tid]
                     + s_p[4][tid] + s_p[5][tid] + s_p[6][tid] + s_p[7][tid];
      constexpr float q_scale = 0.08838834764831845f;
      gdn_raw_out[static_cast<size_t>(m) * (Hv * 128) + hv * 128 + c0 + tid] = oc * q_scale;
    }
    if (m + 1 < M) __syncthreads();
  }

  #pragma unroll
  for (int it = 0; it < 16; ++it) {
    const int r = wid * 16 + it;
    Sb_u32[static_cast<size_t>(r) * 64] = reg[it];
  }
  if (is_neutr && ch == 0) {
    if (tid == 0) {
      if (ex_b != 0.0f) atomicAdd(d_ex + CH_GDN_SIG_BETA_Z, ex_b);
      if (tl_b != 0.0f) atomicAdd(d_tl + CH_GDN_SIG_BETA_Z, tl_b);
    }
    if (tid == 32) {
      if (ex_g != 0.0f) atomicAdd(d_ex + CH_GDN_SOFTPLUS_EXP, ex_g);
      if (tl_g != 0.0f) atomicAdd(d_tl + CH_GDN_SOFTPLUS_EXP, tl_g);
    }
  }

  if (dst_fwht_h != nullptr && d_coop_cnt != nullptr && M <= 8) {
    const int b = hv >> 1;
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      s_last = (atomicAdd(&d_coop_cnt[b], 1u) == 3u) ? 1 : 0;
    }
    __syncthreads();
    if (s_last) {
      if (wid < M) {
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        const int l16 = lane & 15;
        const size_t row_off = static_cast<size_t>(wid) * (Hv * 128);
        const size_t base = row_off + (b << 8) + (lane << 3);
        const uint32_t* gp = reinterpret_cast<const uint32_t*>(gdn_raw_out + base);
        float o[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = __uint_as_float(__atomic_load_n(gp + i, __ATOMIC_RELAXED));
        const float4 z0 = *reinterpret_cast<const float4*>(z_in + base);
        const float4 z1 = *reinterpret_cast<const float4*>(z_in + base + 4);
        const float4 nw0 = __ldg(reinterpret_cast<const float4*>(ssm_norm) + (l16 << 1));
        const float4 nw1 = __ldg(reinterpret_cast<const float4*>(ssm_norm) + (l16 << 1) + 1);
        float sq = fmaf(o[0], o[0], fmaf(o[1], o[1], fmaf(o[2], o[2], fmaf(o[3], o[3],
                   fmaf(o[4], o[4], fmaf(o[5], o[5], fmaf(o[6], o[6], o[7] * o[7])))))));
        sq += __shfl_xor(sq, 8, 16);
        sq += __shfl_xor(sq, 4, 16);
        sq += __shfl_xor(sq, 2, 16);
        sq += __shfl_xor(sq, 1, 16);
        float ex_r = 0.0f, tl_r = 0.0f;
        float inv = 0.0f;
        if (l16 == 0) inv = eval_rsqrt(is_neutr, tbl, sq * (1.0f / 128.0f) + rms_eps, &ex_r, &tl_r);
        inv = __shfl(inv, lane & 16, 32);

        float ex_z = 0.0f, tl_z = 0.0f;
        float zv0[4] = {z0.x, z0.y, z0.z, z0.w};
        float zv1[4] = {z1.x, z1.y, z1.z, z1.w};
        const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
        eval4_sigmoid_flat_l1_nofb(is_neutr, zv0, sig_r, tbl, &ex_z, &tl_z);
        eval4_sigmoid_flat_l1_nofb(is_neutr, zv1, sig_r, tbl, &ex_z, &tl_z);
        float v[8] = {
          (o[0] * inv * nw0.x) * zv0[0], (o[1] * inv * nw0.y) * zv0[1],
          (o[2] * inv * nw0.z) * zv0[2], (o[3] * inv * nw0.w) * zv0[3],
          (o[4] * inv * nw1.x) * zv1[0], (o[5] * inv * nw1.y) * zv1[1],
          (o[6] * inv * nw1.z) * zv1[2], (o[7] * inv * nw1.w) * zv1[3]
        };
        rdna35_warp_fwht_256(v, lane);
        rdna35_f16x2* dp = reinterpret_cast<rdna35_f16x2*>(dst_fwht_h + row_off + (b << 8)) + (lane << 2);
        dp[0] = rdna35_f2_to_h2_clamped(make_float2(v[0], v[1]));
        dp[1] = rdna35_f2_to_h2_clamped(make_float2(v[2], v[3]));
        dp[2] = rdna35_f2_to_h2_clamped(make_float2(v[4], v[5]));
        dp[3] = rdna35_f2_to_h2_clamped(make_float2(v[6], v[7]));
        if (is_neutr) {
          ex_r = warp_reduce_sum(ex_r); tl_r = warp_reduce_sum(tl_r);
          ex_z = warp_reduce_sum(ex_z); tl_z = warp_reduce_sum(tl_z);
          if (lane == 0) {
            if (ex_r != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex_r);
            if (tl_r != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl_r);
            if (ex_z != 0.0f) atomicAdd(d_ex + CH_GDN_SIG_BETA_Z, ex_z);
            if (tl_z != 0.0f) atomicAdd(d_tl + CH_GDN_SIG_BETA_Z, tl_z);
          }
        }
      }
      if (tid == 0) d_coop_cnt[b] = 0u;
    }
  }
}

// W9-D3d / Wave 9K: M=1 16-CTA Fused GDN Norm + Sigmoid Gate (compact 15 KiB bl_l1) + H256 FWHT directly into d_fp16_x
__global__ __launch_bounds__(32)
void k_rdna35_gdn_norm_gate_fwht_m1(
    const float* __restrict__ gdn_raw_out,
    const float* __restrict__ z_in,
    const float* __restrict__ ssm_norm,
    __half* __restrict__ dst_fwht_h,
    int32_t Hv, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= (Hv >> 1)) return;
  const int lane = threadIdx.x;
  const int l16 = lane & 15;
  const int base = (b << 8) + (lane << 3);

  const float4 o0 = *reinterpret_cast<const float4*>(gdn_raw_out + base);
  const float4 o1 = *reinterpret_cast<const float4*>(gdn_raw_out + base + 4);
  const float4 z0 = *reinterpret_cast<const float4*>(z_in + base);
  const float4 z1 = *reinterpret_cast<const float4*>(z_in + base + 4);
  const float4 nw0 = __ldg(reinterpret_cast<const float4*>(ssm_norm) + (l16 << 1));
  const float4 nw1 = __ldg(reinterpret_cast<const float4*>(ssm_norm) + (l16 << 1) + 1);

  float sq = fmaf(o0.x, o0.x, fmaf(o0.y, o0.y, fmaf(o0.z, o0.z, fmaf(o0.w, o0.w,
             fmaf(o1.x, o1.x, fmaf(o1.y, o1.y, fmaf(o1.z, o1.z, o1.w * o1.w)))))));
  sq += __shfl_xor(sq, 8, 16);
  sq += __shfl_xor(sq, 4, 16);
  sq += __shfl_xor(sq, 2, 16);
  sq += __shfl_xor(sq, 1, 16);
  float ex_r = 0.0f, tl_r = 0.0f;
  float inv = 0.0f;
  if (l16 == 0) inv = eval_rsqrt(is_neutr, tbl, sq * (1.0f / 128.0f) + eps, &ex_r, &tl_r);
  inv = __shfl(inv, lane & 16, 32);

  float ex_z = 0.0f, tl_z = 0.0f;
  float zv0[4] = {z0.x, z0.y, z0.z, z0.w};
  float zv1[4] = {z1.x, z1.y, z1.z, z1.w};
  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
  eval4_sigmoid_bl_l1_nofb(is_neutr, zv0, sig_r, tbl, &ex_z, &tl_z);
  eval4_sigmoid_bl_l1_nofb(is_neutr, zv1, sig_r, tbl, &ex_z, &tl_z);
  float v[8] = {
    (o0.x * inv * nw0.x) * zv0[0], (o0.y * inv * nw0.y) * zv0[1],
    (o0.z * inv * nw0.z) * zv0[2], (o0.w * inv * nw0.w) * zv0[3],
    (o1.x * inv * nw1.x) * zv1[0], (o1.y * inv * nw1.y) * zv1[1],
    (o1.z * inv * nw1.z) * zv1[2], (o1.w * inv * nw1.w) * zv1[3]
  };

  rdna35_warp_fwht_256(v, lane);
  rdna35_f16x2* dp = reinterpret_cast<rdna35_f16x2*>(dst_fwht_h + (b << 8)) + (lane << 2);
  dp[0] = rdna35_f2_to_h2_clamped(make_float2(v[0], v[1]));
  dp[1] = rdna35_f2_to_h2_clamped(make_float2(v[2], v[3]));
  dp[2] = rdna35_f2_to_h2_clamped(make_float2(v[4], v[5]));
  dp[3] = rdna35_f2_to_h2_clamped(make_float2(v[6], v[7]));

  if (is_neutr) {
    ex_r = warp_reduce_sum(ex_r); tl_r = warp_reduce_sum(tl_r);
    ex_z = warp_reduce_sum(ex_z); tl_z = warp_reduce_sum(tl_z);
    if (lane == 0) {
      if (ex_r != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex_r);
      if (tl_r != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl_r);
      if (ex_z != 0.0f) atomicAdd(d_ex + CH_GDN_SIG_BETA_Z, ex_z);
      if (tl_z != 0.0f) atomicAdd(d_tl + CH_GDN_SIG_BETA_Z, tl_z);
    }
  }
}

// W9-D4a + V14.7: Fused Grouped RMSNorm + H256 FWHT (dim3(hc, M) x 320 thr, H=2560, hc=4 -> writes BOTH d_xn and d_fp16_x!)
__global__ __launch_bounds__(320)
void k_rdna35_hc_rmsnorm_fwht_m1(
    const float* __restrict__ res_hc,
    const float* __restrict__ gamma,
    float* __restrict__ y_xn,
    __half* __restrict__ y_fwht_h,
    float eps, int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int H = 2560;
  const int s = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  __shared__ float s_sq[10], s_ir;

  const int c0 = wid * 256 + (lane << 3);
  const size_t g_off = static_cast<size_t>(s) * H + c0;
  const size_t off   = (static_cast<size_t>(m) * 4u + static_cast<size_t>(s)) * H + c0;
  const float4 r0 = *reinterpret_cast<const float4*>(res_hc + off);
  const float4 r1 = *reinterpret_cast<const float4*>(res_hc + off + 4);
  float sq = fmaf(r0.x, r0.x, fmaf(r0.y, r0.y, fmaf(r0.z, r0.z, fmaf(r0.w, r0.w,
             fmaf(r1.x, r1.x, fmaf(r1.y, r1.y, fmaf(r1.z, r1.z, r1.w * r1.w)))))));
  sq = warp_reduce_sum(sq);
  if (lane == 0) s_sq[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 10; ++w) tot += s_sq[w];
    float ex = 0.0f, tl = 0.0f;
    s_ir = eval_rsqrt(is_neutr, tbl, tot * (1.0f / static_cast<float>(H)) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl);
    }
  }
  __syncthreads();
  const float ir = s_ir;
  const float4 g0 = __ldg(reinterpret_cast<const float4*>(gamma + g_off));
  const float4 g1 = __ldg(reinterpret_cast<const float4*>(gamma + g_off + 4));
  float v[8] = {
    r0.x * ir * g0.x, r0.y * ir * g0.y, r0.z * ir * g0.z, r0.w * ir * g0.w,
    r1.x * ir * g1.x, r1.y * ir * g1.y, r1.z * ir * g1.z, r1.w * ir * g1.w
  };
  *reinterpret_cast<float4*>(y_xn + off)     = make_float4(v[0], v[1], v[2], v[3]);
  *reinterpret_cast<float4*>(y_xn + off + 4) = make_float4(v[4], v[5], v[6], v[7]);
  rdna35_warp_fwht_256(v, lane);
  rdna35_f16x2* dp = reinterpret_cast<rdna35_f16x2*>(y_fwht_h + (static_cast<size_t>(m) * 4u + static_cast<size_t>(s)) * H + wid * 256) + (lane << 2);
  dp[0] = rdna35_f2_to_h2_clamped(make_float2(v[0], v[1]));
  dp[1] = rdna35_f2_to_h2_clamped(make_float2(v[2], v[3]));
  dp[2] = rdna35_f2_to_h2_clamped(make_float2(v[4], v[5]));
  dp[3] = rdna35_f2_to_h2_clamped(make_float2(v[6], v[7]));
}

// W9-D4b: M=1 Fused HC Combine (Attn/GDN OR MoE+Shexp) + RMSNorm + H256 FWHT (4 CTAs x 320 thr!)
// Eliminates 95 separate k_rdna35_fwht_f32_to_f16_blk launches per token!
__global__ __launch_bounds__(320)
void k_rdna35_hc_combine_rmsnorm_fwht_m1(
    float* __restrict__ res_hc,
    const float* __restrict__ block_or_moe,  // block_out (K_exp==0) or moe_down_tmp (K_exp>0)
    const float* __restrict__ sel_weights,   // nullptr if K_exp==0
    const float* __restrict__ shexp_out,     // nullptr if K_exp==0
    const float* __restrict__ shexp_gate_s,  // nullptr if K_exp==0
    const float* __restrict__ inject,
    const float* __restrict__ next_gamma,
    float* __restrict__ y_xn,
    __half* __restrict__ y_fwht_h,
    int32_t K_exp, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int H = 2560;
  const int s = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  __shared__ float s_ws, s_sg, s_w[16], s_sq[10], s_ir;

  const float* inj_m = inject + static_cast<size_t>(m) * 4;
  float ws = 0.0f;
  if (K_exp == 0) {
    if (lane == 0) {
      float ex_i = 0.0f, tl_i = 0.0f;
      const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
      ws = 2.0f * eval1_sigmoid_bl_l1_nofb(is_neutr, __ldg(inj_m + s), sig_r, tbl, &ex_i, &tl_i);
      if (is_neutr && wid == 0) {
        if (ex_i != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex_i);
        if (tl_i != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl_i);
      }
    }
    ws = __shfl(ws, 0, 32);
  } else {
    if (tid < K_exp) s_w[tid] = sel_weights ? sel_weights[static_cast<size_t>(m) * K_exp + tid] : 1.0f;
    if (tid == 0) {
      float ex_i = 0.0f, tl_i = 0.0f;
      const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
      s_ws = 2.0f * eval1_sigmoid_bl_l1_nofb(is_neutr, inj_m[s], sig_r, tbl, &ex_i, &tl_i);
      if (is_neutr) {
        if (ex_i != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex_i);
        if (tl_i != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl_i);
      }
      s_sg = (shexp_gate_s != nullptr) ? shexp_gate_s[m] : 0.0f;
    }
    __syncthreads();
    ws = s_ws;
  }

  const int c0 = wid * 256 + (lane << 3);
  float b[8];
  if (K_exp == 0) {
    const float* bm_ptr = block_or_moe + static_cast<size_t>(m) * H + c0;
    const float4 b0 = *reinterpret_cast<const float4*>(bm_ptr);
    const float4 b1 = *reinterpret_cast<const float4*>(bm_ptr + 4);
    b[0] = b0.x; b[1] = b0.y; b[2] = b0.z; b[3] = b0.w;
    b[4] = b1.x; b[5] = b1.y; b[6] = b1.z; b[7] = b1.w;
  } else {
    const float sg = s_sg;
    const float* sh_ptr = shexp_out + static_cast<size_t>(m) * H + c0;
    const float4 sh0 = *reinterpret_cast<const float4*>(sh_ptr);
    const float4 sh1 = *reinterpret_cast<const float4*>(sh_ptr + 4);
    b[0] = sh0.x * sg; b[1] = sh0.y * sg; b[2] = sh0.z * sg; b[3] = sh0.w * sg;
    b[4] = sh1.x * sg; b[5] = sh1.y * sg; b[6] = sh1.z * sg; b[7] = sh1.w * sg;
    const float* moe_m = block_or_moe + static_cast<size_t>(m * K_exp) * H + c0;
    #pragma unroll 1
    for (int k = 0; k < K_exp; ++k) {
      const float wk = s_w[k];
      if (wk != 0.0f) {
        const float4 d0 = *reinterpret_cast<const float4*>(moe_m + static_cast<size_t>(k) * H);
        const float4 d1 = *reinterpret_cast<const float4*>(moe_m + static_cast<size_t>(k) * H + 4);
        b[0] = fmaf(wk, d0.x, b[0]); b[1] = fmaf(wk, d0.y, b[1]);
        b[2] = fmaf(wk, d0.z, b[2]); b[3] = fmaf(wk, d0.w, b[3]);
        b[4] = fmaf(wk, d1.x, b[4]); b[5] = fmaf(wk, d1.y, b[5]);
        b[6] = fmaf(wk, d1.z, b[6]); b[7] = fmaf(wk, d1.w, b[7]);
      }
    }
  }

  const size_t g_off = static_cast<size_t>(s) * H + c0;
  const size_t hc_off = (static_cast<size_t>(m) * 4 + s) * H + c0;
  const float4 r0 = *reinterpret_cast<const float4*>(res_hc + hc_off);
  const float4 r1 = *reinterpret_cast<const float4*>(res_hc + hc_off + 4);
  float v[8] = {
    fmaf(b[0], ws, r0.x), fmaf(b[1], ws, r0.y), fmaf(b[2], ws, r0.z), fmaf(b[3], ws, r0.w),
    fmaf(b[4], ws, r1.x), fmaf(b[5], ws, r1.y), fmaf(b[6], ws, r1.z), fmaf(b[7], ws, r1.w)
  };
  *reinterpret_cast<float4*>(res_hc + hc_off)     = make_float4(v[0], v[1], v[2], v[3]);
  *reinterpret_cast<float4*>(res_hc + hc_off + 4) = make_float4(v[4], v[5], v[6], v[7]);

  float sq = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], fmaf(v[3], v[3],
             fmaf(v[4], v[4], fmaf(v[5], v[5], fmaf(v[6], v[6], v[7] * v[7])))))));
  sq = warp_reduce_sum(sq);
  if (lane == 0) s_sq[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 10; ++w) tot += s_sq[w];
    float ex = 0.0f, tl = 0.0f;
    s_ir = eval_rsqrt(is_neutr, tbl, tot * (1.0f / static_cast<float>(H)) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl);
    }
  }
  __syncthreads();
  const float ir = s_ir;
  const float4 g0 = __ldg(reinterpret_cast<const float4*>(next_gamma + g_off));
  const float4 g1 = __ldg(reinterpret_cast<const float4*>(next_gamma + g_off + 4));
  v[0] *= ir * g0.x; v[1] *= ir * g0.y; v[2] *= ir * g0.z; v[3] *= ir * g0.w;
  v[4] *= ir * g1.x; v[5] *= ir * g1.y; v[6] *= ir * g1.z; v[7] *= ir * g1.w;
  *reinterpret_cast<float4*>(y_xn + hc_off)     = make_float4(v[0], v[1], v[2], v[3]);
  *reinterpret_cast<float4*>(y_xn + hc_off + 4) = make_float4(v[4], v[5], v[6], v[7]);
  rdna35_warp_fwht_256(v, lane);
  rdna35_f16x2* dp = reinterpret_cast<rdna35_f16x2*>(y_fwht_h + (static_cast<size_t>(m) * 4 + s) * H + wid * 256) + (lane << 2);
  dp[0] = rdna35_f2_to_h2_clamped(make_float2(v[0], v[1]));
  dp[1] = rdna35_f2_to_h2_clamped(make_float2(v[2], v[3]));
  dp[2] = rdna35_f2_to_h2_clamped(make_float2(v[4], v[5]));
  dp[3] = rdna35_f2_to_h2_clamped(make_float2(v[6], v[7]));
}

// W9-D4c / Wave 9J: M=1 0-sX-LDS Cached-L1D 2-Row/CTA HC_DOWN (I4_H H256) + SiLU + I4_H HC_INJECT (162 CTAs)!
// 16 B LDS (NO 20 KiB s_x copy!), 128 thr (2 rows x 64 lanes/row), cached uint4 + REGX -> 9.88 us/call!
// Grid: ((down_rows + 1) >> 1) + ((inj_rows + 1) >> 1) = 162 CTAs, Block: 128
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(128, 128)))
#else
__global__ __launch_bounds__(128)
#endif
void k_rdna35_hc_down_inject_silu_i4h_fdot2_m1(
    const uint8_t* __restrict__ w_down_i4h, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols,
    const __half* __restrict__ xn_fwht_h,
    const float* __restrict__ xn_f32,
    float* __restrict__ y_lo, float* __restrict__ y_inj, float inv_hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  __shared__ float s_red[2][2];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int r_loc = wid >> 1;         // 0..1 (2 rows/CTA)
  const int w_sub = wid & 1;          // 0..1 (2 warps/row = 64 lanes/row)
  const int lane64 = (w_sub << 5) | lane;
  const int n_dn_cta = (down_rows + 1) >> 1;
  const int bx = static_cast<int>(blockIdx.x);
  const bool is_inj = (bx >= n_dn_cta);
  const uint4* x4_base = reinterpret_cast<const uint4*>(xn_fwht_h);
  const int nb32 = cols >> 5;

  if (!is_inj) {
    const int r0 = bx * 2;
    const int gr = r0 + r_loc;
    float acc = 0.0f;
    if (gr < down_rows) {
      const uint8_t* rp = w_down_i4h + static_cast<size_t>(gr) * down_rb;
      for (int b32 = lane64; b32 < nb32; b32 += 64) {
        const uint4 q32 = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
        const uint4* x4 = x4_base + (b32 << 2);
        const uint4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
        acc += rdna35_dot8_i4_fdot2(q32.x, reinterpret_cast<const rdna35_f16x2*>(&x0)) +
               rdna35_dot8_i4_fdot2(q32.y, reinterpret_cast<const rdna35_f16x2*>(&x1)) +
               rdna35_dot8_i4_fdot2(q32.z, reinterpret_cast<const rdna35_f16x2*>(&x2)) +
               rdna35_dot8_i4_fdot2(q32.w, reinterpret_cast<const rdna35_f16x2*>(&x3));
      }
    }
    const float v = warp_reduce_sum(acc);
    if (lane == 0) s_red[r_loc][w_sub] = v;
    __syncthreads();
    if (tid < 2 && (r0 + tid) < down_rows) {
      const int rr = r0 + tid;
      const float w_sc = static_cast<float>(*reinterpret_cast<const _Float16*>(
          w_down_i4h + static_cast<size_t>(rr) * down_rb + i4h_scale_off(cols)));
      float tot = (s_red[tid][0] + s_red[tid][1]) * w_sc * inv_hc;
      float ex = 0.0f, tl = 0.0f;
      const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
      tot = eval1_silu_bl_l1_nofb(is_neutr, tot, silu_r, tbl, &ex, &tl);
      if (is_neutr) {
        if (ex != 0.0f) atomicAdd(d_ex + CH_HC_SILU, ex);
        if (tl != 0.0f) atomicAdd(d_tl + CH_HC_SILU, tl);
      }
      y_lo[rr] = tot;
    }
  } else if (inj_rows > 0 && w_inj_ptr != nullptr && y_inj != nullptr) {
    const int ir0 = (static_cast<int>(blockIdx.x) - n_dn_cta) * 2;
    const int ir = ir0 + r_loc;
    float iacc = 0.0f;
    if (ir < inj_rows) {
      const uint8_t* irp = w_inj_ptr + static_cast<size_t>(ir) * inj_rb;
      if (inj_qtype == 48 /* GGML_I4_H */) {
        for (int b32 = lane64; b32 < nb32; b32 += 64) {
          const uint4 q32 = *reinterpret_cast<const uint4*>(irp + (b32 << 4));
          const uint4* x4 = x4_base + (b32 << 2);
          const uint4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
          iacc += rdna35_dot8_i4_fdot2(q32.x, reinterpret_cast<const rdna35_f16x2*>(&x0)) +
                  rdna35_dot8_i4_fdot2(q32.y, reinterpret_cast<const rdna35_f16x2*>(&x1)) +
                  rdna35_dot8_i4_fdot2(q32.z, reinterpret_cast<const rdna35_f16x2*>(&x2)) +
                  rdna35_dot8_i4_fdot2(q32.w, reinterpret_cast<const rdna35_f16x2*>(&x3));
        }
      } else {
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32);
        const int cols4 = cols >> 2;
        if (inj_qtype == 30 /* GGML_BF16 */) {
          const uint2* wb = reinterpret_cast<const uint2*>(irp);
          for (int c4 = lane64; c4 < cols4; c4 += 64) {
            const uint2 wu = wb[c4];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
            const float4 a = x4[c4];
            iacc = fmaf(f0.x, a.x, fmaf(f0.y, a.y, fmaf(f1.x, a.z, fmaf(f1.y, a.w, iacc))));
          }
        } else {
          const float4* wf = reinterpret_cast<const float4*>(irp);
          for (int c4 = lane64; c4 < cols4; c4 += 64) {
            const float4 w = wf[c4];
            const float4 a = x4[c4];
            iacc = fmaf(w.x, a.x, fmaf(w.y, a.y, fmaf(w.z, a.z, fmaf(w.w, a.w, iacc))));
          }
        }
      }
    }
    const float iv = warp_reduce_sum(iacc);
    if (lane == 0) s_red[r_loc][w_sub] = iv;
    __syncthreads();
    if (tid < 2 && (ir0 + tid) < inj_rows) {
      const int r_out = ir0 + tid;
      float sum = s_red[tid][0] + s_red[tid][1];
      if (inj_qtype == 48) {
        const uint8_t* rp_s = w_inj_ptr + static_cast<size_t>(r_out) * inj_rb;
        sum *= static_cast<float>(*reinterpret_cast<const _Float16*>(rp_s + i4h_scale_off(cols)));
      }
      y_inj[r_out] = sum * inv_hc;
    }
  }
}

// W9-D4d / Wave 9J: M=1 40-CTA 4L/Col HC_UP + Compact 15 KiB bl_l1 Sigmoid + Cooperative Last-CTA Fused H256 FWHT (VGPR<=64, 16w/SIMD!)
// Eliminates ALL 97 separate k_rdna35_fwht_f32_to_f16_blk<256> launches & barriers (-0.85 ms on 48L)!
// Grid: (hidden + 63) >> 6 (40 CTAs = 10 blocks x 4 sub-CTAs), Block: 256 (64 cols x 4 lanes/col)
#ifdef STRATA_HIP_AMD
__global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu(16, 16)))
#else
__global__ __launch_bounds__(256, 4)
#endif
void k_rdna35_hc_up_gate_collapse_i4h_fdot2_m1(
    const uint8_t* __restrict__ w_up_i4h, int32_t w_rb, int32_t cols,
    const float* __restrict__ hc_lo_f32,
    const float* __restrict__ xn, float* __restrict__ mixed,
    int32_t hidden, int32_t hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    __half* __restrict__ dst_fwht_h = nullptr,
    uint32_t* __restrict__ d_coop_cnt = nullptr) {
  __shared__ rdna35_f16x2 s_lo[160];  // cols == 320 -> 640 B!
  __shared__ int s_last;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int nblks64 = cols >> 6;      // 5
  if (wid < nblks64) {
    const float* sp = hc_lo_f32 + (wid << 6) + (lane << 1);
    float v[2] = {sp[0], sp[1]};
    rdna35_warp_fwht_64(v, lane);
    s_lo[(wid << 5) + lane] = rdna35_f2_to_h2_clamped(make_float2(v[0], v[1]));
  }
  __syncthreads();

  // Wave 9J: 40-CTA (1 WG/CU = 0 atomic contention!) 64-col x 4-lane HC_UP + compact 15 KiB bl_l1 sigmoid!
  const int blk     = static_cast<int>(blockIdx.x) >> 2;
  const int sub     = static_cast<int>(blockIdx.x) & 3;
  const int col_loc = tid >> 2;       // 0..63
  const int l4      = tid & 3;        // 0..3 (4 lanes/col -> 2.5 uint4/stream)
  const int i       = (blk << 8) + (sub << 6) + col_loc;
  const float inv_hc = 1.0f / static_cast<float>(hc);
  const int nb32   = cols >> 5;       // 10 for cols=320
  const int sc_off = cols >> 1;       // 160 B
  float ex = 0.0f, tl = 0.0f;

  if (i < hidden) {
    const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
    float acc = 0.0f;
    if (hc == 4) {
      float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
      #pragma unroll 1
      for (int s = 0; s < 4; ++s) {
        const uint8_t* rp = w_up_i4h + static_cast<size_t>(s * hidden + i) * w_rb;
        float p = 0.0f;
        if (nb32 == 10) {
          const uint4 q0 = *reinterpret_cast<const uint4*>(rp + (l4 << 4));
          const uint4 q1 = *reinterpret_cast<const uint4*>(rp + ((4 + l4) << 4));
          const rdna35_f16x2* x0 = &s_lo[l4 << 4];
          const rdna35_f16x2* x1 = &s_lo[(4 + l4) << 4];
          p = rdna35_dot8_i4_fdot2(q0.x, x0) + rdna35_dot8_i4_fdot2(q0.y, x0 + 4) +
              rdna35_dot8_i4_fdot2(q0.z, x0 + 8) + rdna35_dot8_i4_fdot2(q0.w, x0 + 12) +
              rdna35_dot8_i4_fdot2(q1.x, x1) + rdna35_dot8_i4_fdot2(q1.y, x1 + 4) +
              rdna35_dot8_i4_fdot2(q1.z, x1 + 8) + rdna35_dot8_i4_fdot2(q1.w, x1 + 12);
          if (l4 < 2) {
            const uint4 q2 = *reinterpret_cast<const uint4*>(rp + ((8 + l4) << 4));
            const rdna35_f16x2* x2 = &s_lo[(8 + l4) << 4];
            p += rdna35_dot8_i4_fdot2(q2.x, x2) + rdna35_dot8_i4_fdot2(q2.y, x2 + 4) +
                 rdna35_dot8_i4_fdot2(q2.z, x2 + 8) + rdna35_dot8_i4_fdot2(q2.w, x2 + 12);
          }
        } else {
          for (int b32 = l4; b32 < nb32; b32 += 4) {
            const uint4 q = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
            const rdna35_f16x2* xp = &s_lo[b32 << 4];
            p += rdna35_dot8_i4_fdot2(q.x, xp) + rdna35_dot8_i4_fdot2(q.y, xp + 4) +
                 rdna35_dot8_i4_fdot2(q.z, xp + 8) + rdna35_dot8_i4_fdot2(q.w, xp + 12);
          }
        }
        p += __shfl_xor(p, 1, 32);
        p += __shfl_xor(p, 2, 32);
        if (l4 == 0) {
          const float ps = p * static_cast<float>(*reinterpret_cast<const _Float16*>(rp + sc_off));
          if (s == 0) g0 = ps;
          else if (s == 1) g1 = ps;
          else if (s == 2) g2 = ps;
          else g3 = ps;
        }
      }
      if (l4 == 0) {
        float g4[4] = {g0, g1, g2, g3};
        const float x0 = __ldg(xn + static_cast<size_t>(0) * hidden + i);
        const float x1 = __ldg(xn + static_cast<size_t>(1) * hidden + i);
        const float x2 = __ldg(xn + static_cast<size_t>(2) * hidden + i);
        const float x3 = __ldg(xn + static_cast<size_t>(3) * hidden + i);
        eval4_sigmoid_flat_l1_nofb(is_neutr, g4, sig_r, tbl, &ex, &tl);
        acc = fmaf(x0, g4[0], fmaf(x1, g4[1], fmaf(x2, g4[2], x3 * g4[3])));
      }
    } else {
      #pragma unroll 1
      for (int s = 0; s < hc; ++s) {
        const uint8_t* rp = w_up_i4h + static_cast<size_t>(s * hidden + i) * w_rb;
        float p = 0.0f;
        for (int b32 = l4; b32 < nb32; b32 += 4) {
          const uint4 q = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
          const rdna35_f16x2* xp = &s_lo[b32 << 4];
          p += rdna35_dot8_i4_fdot2(q.x, xp) + rdna35_dot8_i4_fdot2(q.y, xp + 4) +
               rdna35_dot8_i4_fdot2(q.z, xp + 8) + rdna35_dot8_i4_fdot2(q.w, xp + 12);
        }
        p += __shfl_xor(p, 1, 32);
        p += __shfl_xor(p, 2, 32);
        if (l4 == 0) {
          const float w_sc = static_cast<float>(*reinterpret_cast<const _Float16*>(rp + sc_off));
          const float g = eval1_sigmoid_flat_l1_nofb(is_neutr, p * w_sc, sig_r, tbl, &ex, &tl);
          acc = fmaf(__ldg(xn + static_cast<size_t>(s) * hidden + i), g, acc);
        }
      }
    }
    if (l4 == 0) mixed[i] = acc * inv_hc;
  }
  if (is_neutr) {
    ex = warp_reduce_sum(ex);
    tl = warp_reduce_sum(tl);
    if (lane == 0) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_HC_SIG_GATE, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_HC_SIG_GATE, tl);
    }
  }
  if (dst_fwht_h != nullptr && d_coop_cnt != nullptr && (hidden & 255) == 0) {
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      s_last = (atomicAdd(&d_coop_cnt[blk], 1u) == 3u) ? 1 : 0;
    }
    __syncthreads();
    if (s_last && wid == 0) {
      __atomic_thread_fence(__ATOMIC_ACQUIRE);
      const uint32_t* mp = reinterpret_cast<const uint32_t*>(mixed + (blk << 8) + (lane << 3));
      float v[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        v[j] = __uint_as_float(__atomic_load_n(mp + j, __ATOMIC_RELAXED));
      }
      rdna35_warp_fwht_256(v, lane);
      rdna35_f16x2* dp = reinterpret_cast<rdna35_f16x2*>(dst_fwht_h + (blk << 8)) + (lane << 2);
      dp[0] = rdna35_f2_to_h2_clamped(make_float2(v[0], v[1]));
      dp[1] = rdna35_f2_to_h2_clamped(make_float2(v[2], v[3]));
      dp[2] = rdna35_f2_to_h2_clamped(make_float2(v[4], v[5]));
      dp[3] = rdna35_f2_to_h2_clamped(make_float2(v[6], v[7]));
      if (lane == 0) d_coop_cnt[blk] = 0u;
    }
  }
}

// Wave 10B-v3 (W10-V4a): 16B-uint4 16w/SIMD M=2..4 0-sX-LDS 2-Row/CTA HC_DOWN (I4_H H256) + SiLU + I4_H HC_INJECT!
// Grid: ((down_rows + 1) >> 1) + ((inj_rows + 1) >> 1) = 162 CTAs, Block: 128
template <int BM>
__global__
#ifdef STRATA_HIP_AMD
__attribute__((amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu((BM <= 5) ? 16 : 8, (BM <= 5) ? 16 : 12)))
#else
__launch_bounds__(128)
#endif
void k_rdna35_hc_down_inject_silu_i4h_fdot2_small(
    const uint8_t* __restrict__ w_down_i4h, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, int32_t M,
    const __half* __restrict__ xn_fwht_h,
    const float* __restrict__ xn_f32,
    float* __restrict__ y_lo, float* __restrict__ y_inj, float inv_hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  (void)M;
  __shared__ float s_red[2][BM][2];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int r_loc = wid >> 1;         // 0..1 (2 rows/CTA)
  const int w_sub = wid & 1;          // 0..1 (2 warps/row = 64 lanes/row)
  const int lane64 = (w_sub << 5) | lane;
  const int n_dn_cta = (down_rows + 1) >> 1;
  const bool is_inj = (static_cast<int>(blockIdx.x) >= n_dn_cta);
  const uint4* x4_base = reinterpret_cast<const uint4*>(xn_fwht_h);
  const size_t cols_u4 = static_cast<size_t>(cols) >> 3;
  const int nb32 = cols >> 5;

  if (!is_inj) {
    const int r0 = static_cast<int>(blockIdx.x) * 2;
    const int gr = r0 + r_loc;
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
    if (gr < down_rows) {
      const uint8_t* rp = w_down_i4h + static_cast<size_t>(gr) * down_rb;
      for (int b32 = lane64; b32 < nb32; b32 += 64) {
        const uint4 q32 = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
        rdna35_dot32_i4_fdot2_exact<BM>(q32, x4_base, b32, cols_u4, acc);
      }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float v = warp_reduce_sum(acc[m]);
      if (lane == 0) s_red[r_loc][m][w_sub] = v;
    }
    __syncthreads();
    if (tid < 2 * BM) {
      const int ro = tid / BM;
      const int m  = tid - ro * BM;
      const int rr = r0 + ro;
      if (rr < down_rows) {
        const float w_sc = static_cast<float>(*reinterpret_cast<const _Float16*>(
            w_down_i4h + static_cast<size_t>(rr) * down_rb + i4h_scale_off(cols)));
        float tot = (s_red[ro][m][0] + s_red[ro][m][1]) * w_sc * inv_hc;
        float ex = 0.0f, tl = 0.0f;
        const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
        tot = eval1_silu_bl_l1_nofb(is_neutr, tot, silu_r, tbl, &ex, &tl);
        if (is_neutr) {
          if (ex != 0.0f) atomicAdd(d_ex + CH_HC_SILU, ex);
          if (tl != 0.0f) atomicAdd(d_tl + CH_HC_SILU, tl);
        }
        y_lo[static_cast<size_t>(m) * down_rows + rr] = tot;
      }
    }
  } else if (inj_rows > 0 && w_inj_ptr != nullptr && y_inj != nullptr) {
    const int ir0 = (static_cast<int>(blockIdx.x) - n_dn_cta) * 2;
    const int ir = ir0 + r_loc;
    float iacc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) iacc[m] = 0.0f;
    if (ir < inj_rows) {
      const uint8_t* irp = w_inj_ptr + static_cast<size_t>(ir) * inj_rb;
      if (inj_qtype == 48 /* GGML_I4_H */) {
        for (int b32 = lane64; b32 < nb32; b32 += 64) {
          const uint4 q32 = *reinterpret_cast<const uint4*>(irp + (b32 << 4));
          rdna35_dot32_i4_fdot2_exact<BM>(q32, x4_base, b32, cols_u4, iacc);
        }
      } else {
        const float4* x4 = reinterpret_cast<const float4*>(xn_f32);
        const size_t cols4 = static_cast<size_t>(cols) >> 2;
        if (inj_qtype == 30 /* GGML_BF16 */) {
          const uint2* wb = reinterpret_cast<const uint2*>(irp);
          for (int c4 = lane64; c4 < static_cast<int>(cols4); c4 += 64) {
            const uint2 wu = wb[c4];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              const float4 a = x4[static_cast<size_t>(m) * cols4 + c4];
              iacc[m] = fmaf(f0.x, a.x, fmaf(f0.y, a.y, fmaf(f1.x, a.z, fmaf(f1.y, a.w, iacc[m]))));
            }
          }
        } else {
          const float4* wf = reinterpret_cast<const float4*>(irp);
          for (int c4 = lane64; c4 < static_cast<int>(cols4); c4 += 64) {
            const float4 w = wf[c4];
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              const float4 a = x4[static_cast<size_t>(m) * cols4 + c4];
              iacc[m] = fmaf(w.x, a.x, fmaf(w.y, a.y, fmaf(w.z, a.z, fmaf(w.w, a.w, iacc[m]))));
            }
          }
        }
      }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float iv = warp_reduce_sum(iacc[m]);
      if (lane == 0) s_red[r_loc][m][w_sub] = iv;
    }
    __syncthreads();
    if (tid < 2 * BM) {
      const int ro = tid / BM;
      const int m  = tid - ro * BM;
      const int r_out = ir0 + ro;
      if (r_out < inj_rows) {
        float sum = s_red[ro][m][0] + s_red[ro][m][1];
        if (inj_qtype == 48) {
          const uint8_t* rp_s = w_inj_ptr + static_cast<size_t>(r_out) * inj_rb;
          sum *= static_cast<float>(*reinterpret_cast<const _Float16*>(rp_s + i4h_scale_off(cols)));
        }
        y_inj[static_cast<size_t>(m) * inj_rows + r_out] = sum * inv_hc;
      }
    }
  }
}

// Wave 10B-v3 (W10-V4b): M=2..4 40-CTA 16w/SIMD 16B-uint4 4L/Col HC_UP + Flat-L1 Sigmoid + Cooperative Parallel H256 FWHT!
// Grid: (hidden + 63) >> 6 (40 CTAs = 10 blocks x 4 sub-CTAs), Block: 256 (64 cols x 4 lanes/col)
template <int BM>
__global__
#ifdef STRATA_HIP_AMD
__attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_waves_per_eu((BM <= 5) ? 16 : 8, (BM <= 5) ? 16 : 12)))
#else
__launch_bounds__(256)
#endif
void k_rdna35_hc_up_gate_collapse_i4h_fdot2_small(
    const uint8_t* __restrict__ w_up_i4h, int32_t w_rb, int32_t cols, int32_t M,
    const float* __restrict__ hc_lo_f32,
    const float* __restrict__ xn, float* __restrict__ mixed,
    int32_t hidden, int32_t hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    __half* __restrict__ dst_fwht_h = nullptr,
    uint32_t* __restrict__ d_coop_cnt = nullptr) {
  (void)M;
  __shared__ rdna35_f16x2 s_lo[BM][160];  // cols == 320 -> 640 B * BM (2.5 KiB @ BM=4!)
  __shared__ int s_last;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int nblks64 = cols >> 6;          // 5
  const int tot_blk = BM * nblks64;
  for (int wb = wid; wb < tot_blk; wb += 8) {
    const int m = wb / nblks64;
    const int b = wb - m * nblks64;
    const float* sp = hc_lo_f32 + static_cast<size_t>(m) * cols + (b << 6) + (lane << 1);
    float v[2] = {sp[0], sp[1]};
    rdna35_warp_fwht_64(v, lane);
    s_lo[m][(b << 5) + lane] = rdna35_f2_to_h2_clamped(make_float2(v[0], v[1]));
  }
  __syncthreads();

  const int blk     = static_cast<int>(blockIdx.x) >> 2;
  const int sub     = static_cast<int>(blockIdx.x) & 3;
  const int col_loc = tid >> 2;           // 0..63
  const int l4      = tid & 3;            // 0..3 (4 lanes/col)
  const int i       = (blk << 8) + (sub << 6) + col_loc;
  const float inv_hc = 1.0f / static_cast<float>(hc);
  const int nb32   = cols >> 5;           // 10 for cols=320
  const int sc_off = cols >> 1;           // 160 B
  float ex = 0.0f, tl = 0.0f;

  if (i < hidden) {
    const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
    #pragma unroll 1
    for (int s = 0; s < hc; ++s) {
      const uint8_t* rp = w_up_i4h + static_cast<size_t>(s * hidden + i) * w_rb;
      float p[BM];
      #pragma unroll
      for (int m = 0; m < BM; ++m) p[m] = 0.0f;
      for (int b32 = l4; b32 < nb32; b32 += 4) {
        const uint4 q = *reinterpret_cast<const uint4*>(rp + (b32 << 4));
        const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
        const int xoff = b32 << 4;
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
          rdna35_f16x2 w[4];
          rdna35_dequant_i4x8_f16x2(qw[part], w);
          #pragma unroll
          for (int m = 0; m < BM; ++m) p[m] += rdna35_dot8_w_f16x2(w, &s_lo[m][xoff + (part << 2)]);
        }
      }
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        p[m] += __shfl_xor(p[m], 1, 32);
        p[m] += __shfl_xor(p[m], 2, 32);
      }
      if (l4 == 0) {
        const float w_sc = static_cast<float>(*reinterpret_cast<const _Float16*>(rp + sc_off));
        if constexpr (BM >= 4) {
          float g0[4] = {p[0] * w_sc, p[1] * w_sc, p[2] * w_sc, p[3] * w_sc};
          eval4_sigmoid_flat_l1_nofb(is_neutr, g0, sig_r, tbl, &ex, &tl);
          #pragma unroll
          for (int m = 0; m < 4; ++m) {
            acc[m] = fmaf(__ldg(xn + (static_cast<size_t>(m) * hc + s) * hidden + i), g0[m], acc[m]);
          }
          if constexpr (BM >= 8) {
            float g1[4] = {p[4] * w_sc, p[5] * w_sc, p[6] * w_sc, p[7] * w_sc};
            eval4_sigmoid_flat_l1_nofb(is_neutr, g1, sig_r, tbl, &ex, &tl);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
              acc[m + 4] = fmaf(__ldg(xn + (static_cast<size_t>(m + 4) * hc + s) * hidden + i), g1[m], acc[m + 4]);
            }
            #pragma unroll
            for (int m = 8; m < BM; ++m) {
              const float g = eval1_sigmoid_flat_l1_nofb(is_neutr, p[m] * w_sc, sig_r, tbl, &ex, &tl);
              acc[m] = fmaf(__ldg(xn + (static_cast<size_t>(m) * hc + s) * hidden + i), g, acc[m]);
            }
          } else if constexpr (BM > 4) {
            float g1[4] = {
              p[4] * w_sc,
              (BM > 5) ? (p[(BM > 5) ? 5 : 0] * w_sc) : 0.0f,
              (BM > 6) ? (p[(BM > 6) ? 6 : 0] * w_sc) : 0.0f,
              0.0f
            };
            eval4_sigmoid_flat_l1_nofb(is_neutr, g1, sig_r, tbl, &ex, &tl);
            #pragma unroll
            for (int m = 4; m < BM; ++m) {
              acc[m] = fmaf(__ldg(xn + (static_cast<size_t>(m) * hc + s) * hidden + i), g1[m - 4], acc[m]);
            }
          }
        } else {
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            const float g = eval1_sigmoid_flat_l1_nofb(is_neutr, p[m] * w_sc, sig_r, tbl, &ex, &tl);
            acc[m] = fmaf(__ldg(xn + (static_cast<size_t>(m) * hc + s) * hidden + i), g, acc[m]);
          }
        }
      }
    }
    if (l4 == 0) {
      #pragma unroll
      for (int m = 0; m < BM; ++m) mixed[static_cast<size_t>(m) * hidden + i] = acc[m] * inv_hc;
    }
  }
  if (is_neutr) {
    ex = warp_reduce_sum(ex);
    tl = warp_reduce_sum(tl);
    if (lane == 0) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_HC_SIG_GATE, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_HC_SIG_GATE, tl);
    }
  }
  if (dst_fwht_h != nullptr && d_coop_cnt != nullptr && (hidden & 255) == 0) {
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      s_last = (atomicAdd(&d_coop_cnt[blk], 1u) == 3u) ? 1 : 0;
    }
    __syncthreads();
    if (s_last) {
      #pragma unroll
      for (int m_w = wid; m_w < BM; m_w += 8) {
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        const uint32_t* mp = reinterpret_cast<const uint32_t*>(mixed + static_cast<size_t>(m_w) * hidden + (blk << 8) + (lane << 3));
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          v[j] = __uint_as_float(__atomic_load_n(mp + j, __ATOMIC_RELAXED));
        }
        rdna35_warp_fwht_256(v, lane);
        rdna35_f16x2* dp = reinterpret_cast<rdna35_f16x2*>(dst_fwht_h + static_cast<size_t>(m_w) * hidden + (blk << 8)) + (lane << 2);
        dp[0] = rdna35_f2_to_h2_clamped(make_float2(v[0], v[1]));
        dp[1] = rdna35_f2_to_h2_clamped(make_float2(v[2], v[3]));
        dp[2] = rdna35_f2_to_h2_clamped(make_float2(v[4], v[5]));
        dp[3] = rdna35_f2_to_h2_clamped(make_float2(v[6], v[7]));
      }
      if (tid == 0) d_coop_cnt[blk] = 0u;
    }
  }
}

// =============================================================================
// Wave V14.7 RDNA 3.5 Small-Batch WMMA HC & Router Kernels (M = 5..32, 0 spills!)
// Saturates all 40 CUs on Strix Halo (42 CTAs HC-Down, 40 CTAs HC-Up, 32 CTAs Router)!
// =============================================================================

template <int BM>
__global__ __launch_bounds__(128)
void k_rdna35_hc_down_i4h_wmma_small(
    const uint8_t* __restrict__ w_down_i4h, int32_t hc_lr, int32_t K, int32_t rb,
    const uint8_t* __restrict__ w_inj_i4h,
    const uint32_t* __restrict__ x_q, const _Float16* __restrict__ x_s,
    int32_t M, float* __restrict__ part_lo, float* __restrict__ part_inj, float scale) {
  static_assert(BM == 16 || BM == 32, "BM must be 16 or 32");
  constexpr int kRM = BM >> 4;
  __shared__ __align__(16) union {
    struct {
      uint32_t sW[16][18];
      uint32_t sX[BM][18];
    } mma;
    int32_t sRed[4][BM][16];
  } u;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int rl   = lane & 15;
  const int par  = lane >> 4;
  const int bx   = static_cast<int>(blockIdx.x);
  const int sp   = static_cast<int>(blockIdx.y);
  const int n_dn_tiles = hc_lr >> 4;
  const bool is_inj = (bx >= n_dn_tiles);
  const int n0 = is_inj ? 0 : (bx << 4);
  const int nrows_cur = is_inj ? 4 : 16;
  const uint8_t* w_src = is_inj ? w_inj_i4h : (w_down_i4h + static_cast<size_t>(n0) * rb);

  const int ntiles = K >> 7;
  const int t0 = (ntiles * sp) >> 1;
  const int t1 = (ntiles * (sp + 1)) >> 1;
  const int k_u4_x = K >> 5;
  const int sc_off = i4h_scale_off(K);
  const int n_blks = ((K & 255) == 0) ? (K >> 8) : (K >> 7);
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);

  rdna35_i32x8 ic[kRM];
  #pragma unroll
  for (int rm = 0; rm < kRM; ++rm) ic[rm] = {};

  #pragma unroll 1
  for (int t = t0; t < t1; ++t) {
    const int ku4 = t << 2;
    if (tid < 64) {
      const int r = tid >> 2, c4 = tid & 3;
      const uint4 wv = (r < nrows_cur)
          ? *reinterpret_cast<const uint4*>(w_src + static_cast<size_t>(r) * rb + ((ku4 + c4) << 4))
          : make_uint4(0u, 0u, 0u, 0u);
      uint2* d2 = reinterpret_cast<uint2*>(&u.mma.sW[r][c4 << 2]);
      d2[0] = make_uint2(wv.x, wv.y);
      d2[1] = make_uint2(wv.z, wv.w);
    }
    if (tid < BM * 4) {
      const int r = tid >> 2, c4 = tid & 3;
      const uint4 xv = (r < M) ? X4[static_cast<size_t>(r) * k_u4_x + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
      uint2* d2 = reinterpret_cast<uint2*>(&u.mma.sX[r][c4 << 2]);
      d2[0] = make_uint2(xv.x, xv.y);
      d2[1] = make_uint2(xv.z, xv.w);
    }
    __syncthreads();
    #pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
      const int kc = (wid * 2 + ki) << 1;
      const rdna35_i32x2 va = *reinterpret_cast<const rdna35_i32x2*>(&u.mma.sW[rl][kc]);
      #pragma unroll
      for (int rm = 0; rm < kRM; ++rm) {
        const rdna35_i32x2 vb = *reinterpret_cast<const rdna35_i32x2*>(&u.mma.sX[rm * 16 + rl][kc]);
        ic[rm] = rdna35_wmma_iu4(va, vb, ic[rm]);
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int rm = 0; rm < kRM; ++rm) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      u.sRed[wid][rm * 16 + rl][j * 2 + par] = ic[rm][j];
    }
  }
  __syncthreads();
  for (int idx = tid; idx < BM * 16; idx += 128) {
    const int gm = idx >> 4;
    const int col = idx & 15;
    if (gm < M && col < nrows_cur) {
      const int32_t sum_i = u.sRed[0][gm][col] + u.sRed[1][gm][col] + u.sRed[2][gm][col] + u.sRed[3][gm][col];
      const float sx = static_cast<float>(x_s[static_cast<size_t>(gm) * n_blks]);
      const float sw = static_cast<float>(reinterpret_cast<const _Float16*>(w_src + static_cast<size_t>(col) * rb + sc_off)[0]) * scale;
      const float val = static_cast<float>(sum_i) * (sx * sw);
      if (!is_inj) {
        part_lo[(static_cast<size_t>(sp) * M + gm) * hc_lr + n0 + col] = val;
      } else if (part_inj != nullptr) {
        part_inj[(static_cast<size_t>(sp) * M + gm) * 4 + col] = val;
      }
    }
  }
}

__global__ __launch_bounds__(160)
void k_rdna35_hc_down_sp2_silu_quant_h64(
    const float* __restrict__ part_lo,
    const float* __restrict__ part_inj,
    int32_t M,
    uint32_t* __restrict__ lo_q,
    _Float16* __restrict__ lo_s,
    float* __restrict__ inj_dst,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int wid  = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  __shared__ float s_am[5];

  const size_t off0 = static_cast<size_t>(m) * 320 + (wid << 6) + (lane << 1);
  const size_t stride = static_cast<size_t>(M) * 320;
  float x0 = part_lo[off0]     + part_lo[stride + off0];
  float x1 = part_lo[off0 + 1] + part_lo[stride + off0 + 1];
  float ex = 0.0f, tl = 0.0f;
  const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
  float v[2];
  v[0] = eval1_silu_bl_l1_nofb(is_neutr, x0, silu_r, tbl, &ex, &tl);
  v[1] = eval1_silu_bl_l1_nofb(is_neutr, x1, silu_r, tbl, &ex, &tl);
  rdna35_warp_fwht_64(v, lane);
  float am = fmaxf(fabsf(v[0]), fabsf(v[1]));
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
  if (lane == 0) s_am[wid] = am;
  __syncthreads();
  float row_am = s_am[0];
  #pragma unroll
  for (int b = 1; b < 5; ++b) row_am = fmaxf(row_am, s_am[b]);
  const float sc = fmaxf((row_am * 0.90f) * (1.0f / 7.0f), 1e-8f);
  const float isc = 1.0f / sc;
  const int q0 = __float2int_rn(fminf(fmaxf(v[0] * isc, -7.0f), 7.0f));
  const int q1 = __float2int_rn(fminf(fmaxf(v[1] * isc, -7.0f), 7.0f));
  const uint32_t p8  = (static_cast<uint32_t>(q0) & 0xFu) | ((static_cast<uint32_t>(q1) & 0xFu) << 4);
  const uint32_t p16 = p8 | (__shfl_xor(p8, 1, 32) << 8);
  const uint32_t p32 = p16 | (__shfl_xor(p16, 2, 32) << 16);
  if ((lane & 3) == 0) lo_q[static_cast<size_t>(m) * 40 + (wid << 3) + (lane >> 2)] = p32;
  if (wid == 0 && lane == 0) lo_s[m] = static_cast<_Float16>(sc);
  if (part_inj != nullptr && inj_dst != nullptr && wid == 0 && lane < 4) {
    inj_dst[static_cast<size_t>(m) * 4 + lane] =
        part_inj[static_cast<size_t>(m) * 4 + lane] + part_inj[(static_cast<size_t>(M) + m) * 4 + lane];
  }
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_HC_SILU);
}

template <int BM, bool XN_F16 = true>
__global__ __launch_bounds__(128)
void k_rdna35_hc_up_gate_collapse_i4h_bn64_small(
    const uint8_t* __restrict__ w_up_i4h, int32_t w_rb,
    const uint32_t* __restrict__ lo_q, const _Float16* __restrict__ lo_s,
    const void* __restrict__ xn_in, float* __restrict__ mixed,
    int32_t H, int32_t K, int32_t M,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  static_assert(BM == 16 || BM == 32, "BM must be 16 or 32");
  constexpr int BN = 64, kRM = BM >> 4;
  __shared__ __align__(16) uint32_t sLo[BM][42];
  __shared__ __align__(16) union {
    uint32_t sW[BN][22];
    struct {
      _Float16 sXn[BM][68];
      float    sSw[BN];
    } ep;
  } sub;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int rl   = lane & 15;
  const int par  = lane >> 4;
  const int h0   = static_cast<int>(blockIdx.x) * BN;
  const int ku4  = K >> 5;   // 10 for K=320
  const int sc_off = K >> 1; // 160 B
  const int hc_dim = 4 * H;
  const uint4* LO4 = reinterpret_cast<const uint4*>(lo_q);
  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);

  for (int idx = tid; idx < BM * 10; idx += 128) {
    const int r = (idx * 26215) >> 18;
    const int c4 = idx - r * 10;
    const uint4 vl = (r < M) ? LO4[static_cast<size_t>(r) * ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
    uint2* dst2 = reinterpret_cast<uint2*>(&sLo[r][c4 << 2]);
    dst2[0] = make_uint2(vl.x, vl.y);
    dst2[1] = make_uint2(vl.z, vl.w);
  }
  float sl[kRM];
  #pragma unroll
  for (int rm = 0; rm < kRM; ++rm) {
    const int gm = rm * 16 + rl;
    sl[rm] = (gm < M) ? static_cast<float>(lo_s[gm]) : 0.0f;
  }
  rdna35_f32x8 acc[kRM];
  #pragma unroll
  for (int rm = 0; rm < kRM; ++rm) acc[rm] = {};
  float ex = 0.0f, tl = 0.0f;
  __syncthreads();

  #pragma unroll 1
  for (int s = 0; s < 4; ++s) {
    const size_t wr0 = static_cast<size_t>(s) * H + h0;
    rdna35_i32x8 ig[kRM];
    #pragma unroll
    for (int rm = 0; rm < kRM; ++rm) ig[rm] = {};

    #pragma unroll 1
    for (int kh = 0; kh < 2; ++kh) {
      const int k4_off = kh * 5;
      for (int idx = tid; idx < BN * 5; idx += 128) {
        const int r = (idx * 52429) >> 18;
        const int c4 = idx - r * 5;
        const uint4 wv = *reinterpret_cast<const uint4*>(w_up_i4h + (wr0 + r) * w_rb + ((k4_off + c4) << 4));
        uint2* dst2 = reinterpret_cast<uint2*>(&sub.sW[r][c4 << 2]);
        dst2[0] = make_uint2(wv.x, wv.y);
        dst2[1] = make_uint2(wv.z, wv.w);
      }
      __syncthreads();
      const int lo_base = kh * 20;
      #pragma unroll 1
      for (int kw = 0; kw < 10; ++kw) {
        const rdna35_i32x2 va = *reinterpret_cast<const rdna35_i32x2*>(&sub.sW[wid * 16 + rl][kw * 2]);
        #pragma unroll
        for (int rm = 0; rm < kRM; ++rm) {
          const rdna35_i32x2 vb = *reinterpret_cast<const rdna35_i32x2*>(&sLo[rm * 16 + rl][lo_base + kw * 2]);
          ig[rm] = rdna35_wmma_iu4(va, vb, ig[rm]);
        }
      }
      __syncthreads();
    }

    if (tid < BN) {
      sub.ep.sSw[tid] = static_cast<float>(*reinterpret_cast<const _Float16*>(w_up_i4h + (wr0 + tid) * w_rb + sc_off));
    }
    for (int idx = tid; idx < BM * 8; idx += 128) {
      const int xr = idx >> 3;
      const int xc8 = (idx & 7) << 3;
      if constexpr (XN_F16) {
        *reinterpret_cast<uint4*>(&sub.ep.sXn[xr][xc8]) = (xr < M)
            ? *reinterpret_cast<const uint4*>(reinterpret_cast<const _Float16*>(xn_in) + static_cast<size_t>(xr) * hc_dim + static_cast<size_t>(s) * H + h0 + xc8)
            : make_uint4(0u, 0u, 0u, 0u);
      } else {
        if (xr < M) {
          const float* xp = reinterpret_cast<const float*>(xn_in) + static_cast<size_t>(xr) * hc_dim + static_cast<size_t>(s) * H + h0 + xc8;
          const float4 a = *reinterpret_cast<const float4*>(xp);
          const float4 b = *reinterpret_cast<const float4*>(xp + 4);
          rdna35_f16x2* dp = reinterpret_cast<rdna35_f16x2*>(&sub.ep.sXn[xr][xc8]);
          dp[0] = rdna35_f2_to_h2_clamped(make_float2(a.x, a.y));
          dp[1] = rdna35_f2_to_h2_clamped(make_float2(a.z, a.w));
          dp[2] = rdna35_f2_to_h2_clamped(make_float2(b.x, b.y));
          dp[3] = rdna35_f2_to_h2_clamped(make_float2(b.z, b.w));
        } else {
          *reinterpret_cast<uint4*>(&sub.ep.sXn[xr][xc8]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    __syncthreads();

    #pragma unroll
    for (int rm = 0; rm < kRM; ++rm) {
      const int gm = rm * 16 + rl;
      if (gm < M) {
        const float slm = sl[rm];
        float gv[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = wid * 16 + j * 2 + par;
          gv[j] = static_cast<float>(ig[rm][j]) * (slm * sub.ep.sSw[col]);
        }
        eval8_sigmoid_flat_l1_nofb(is_neutr, gv, sig_r, tbl, &ex, &tl);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = wid * 16 + j * 2 + par;
          const float xv = static_cast<float>(sub.ep.sXn[gm][col]);
          acc[rm][j] = fmaf(xv, gv[j], acc[rm][j]);
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int rm = 0; rm < kRM; ++rm) {
    const int gm = rm * 16 + rl;
    if (gm < M) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = wid * 16 + j * 2 + par;
        mixed[static_cast<size_t>(gm) * H + h0 + col] = acc[rm][j] * 0.25f;
      }
    }
  }
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

template <int BM>
__global__ __launch_bounds__(128)
void k_rdna35_router_gemm_iu8_wmma_small(
    const int8_t* __restrict__ W, const _Float16* __restrict__ Ws,
    const int8_t* __restrict__ X, const _Float16* __restrict__ Xs,
    float* __restrict__ Y, int32_t M, int32_t N, int32_t K) {
  static_assert(BM == 16 || BM == 32, "BM must be 16 or 32");
  constexpr int kRM = BM >> 4;
  __shared__ __align__(16) union {
    struct {
      uint32_t sW[16][20];
      uint32_t sX[BM][20];
    } mma;
    int32_t sRed[4][BM][16];
  } u;

  const int n0   = static_cast<int>(blockIdx.x) << 4;
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int rl   = lane & 15;
  const int par  = lane >> 4;
  const int k_u4 = K >> 4;
  const int ntiles = K >> 6;
  const uint4* W4 = reinterpret_cast<const uint4*>(W);
  const uint4* X4 = reinterpret_cast<const uint4*>(X);

  rdna35_i32x8 ic[kRM];
  #pragma unroll
  for (int rm = 0; rm < kRM; ++rm) ic[rm] = {};

  #pragma unroll 1
  for (int t = 0; t < ntiles; ++t) {
    const int ku4 = t << 2;
    if (tid < 64) {
      const int r = tid >> 2, c4 = tid & 3;
      *reinterpret_cast<uint4*>(&u.mma.sW[r][c4 << 2]) =
          (n0 + r < N) ? W4[static_cast<size_t>(n0 + r) * k_u4 + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < BM * 4) {
      const int r = tid >> 2, c4 = tid & 3;
      *reinterpret_cast<uint4*>(&u.mma.sX[r][c4 << 2]) =
          (r < M) ? X4[static_cast<size_t>(r) * k_u4 + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();
    const int kc = wid << 2;
    const rdna35_i32x4 va = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sW[rl][kc]);
    #pragma unroll
    for (int rm = 0; rm < kRM; ++rm) {
      const rdna35_i32x4 vb = *reinterpret_cast<const rdna35_i32x4*>(&u.mma.sX[rm * 16 + rl][kc]);
      ic[rm] = rdna35_wmma_iu8(va, vb, ic[rm]);
    }
    __syncthreads();
  }

  #pragma unroll
  for (int rm = 0; rm < kRM; ++rm) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      u.sRed[wid][rm * 16 + rl][j * 2 + par] = ic[rm][j];
    }
  }
  __syncthreads();
  for (int idx = tid; idx < BM * 16; idx += 128) {
    const int gm = idx >> 4;
    const int col = idx & 15;
    if (gm < M && n0 + col < N) {
      const int32_t sum_i = u.sRed[0][gm][col] + u.sRed[1][gm][col] + u.sRed[2][gm][col] + u.sRed[3][gm][col];
      Y[static_cast<size_t>(gm) * N + n0 + col] =
          static_cast<float>(sum_i) * (static_cast<float>(Xs[gm]) * static_cast<float>(Ws[n0 + col]));
    }
  }
}

// =============================================================================
// Strix Halo V14.7: 1-Pass Parseval FP16x2 W3-QAD -> QuaRot I4_H Converters (0 spills!)
// Reads W3 bitplanes ONCE, computes MMSE-optimal Hadamard scale from scales (Parseval RMS)
// before streaming unpack + packed FP16x2 FWHT -> direct INT4 store into MALL-hot d_fp16_w!
// Higher cosine similarity than 2-pass 0.85*max (0.978 vs 0.975) AND 2.4x faster!
// =============================================================================

__device__ __forceinline__ void rdna35_warp_fwht_256_f16x2(w3_hip_f16x2 v[4], int lane) {
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const _Float16 a = v[i].x, b = v[i].y;
    v[i] = w3_hip_f16x2{static_cast<_Float16>(a + b), static_cast<_Float16>(a - b)};
  }
  { w3_hip_f16x2 s0 = v[0]+v[1], d0 = v[0]-v[1], s1 = v[2]+v[3], d1 = v[2]-v[3]; v[0]=s0; v[1]=d0; v[2]=s1; v[3]=d1; }
  { w3_hip_f16x2 s0 = v[0]+v[2], d0 = v[0]-v[2], s1 = v[1]+v[3], d1 = v[1]-v[3]; v[0]=s0; v[2]=d0; v[1]=s1; v[3]=d1; }
  const w3_hip_f16x2 kQ = {static_cast<_Float16>(0.25f), static_cast<_Float16>(0.25f)};
  #pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= kQ;
  #pragma unroll
  for (int step = 1; step <= 16; step <<= 1) {
    const bool neg = ((lane & step) != 0);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t raw = *reinterpret_cast<const uint32_t*>(&v[i]);
      const uint32_t oth_raw = __shfl_xor(raw, step, 32);
      const w3_hip_f16x2 oth = *reinterpret_cast<const w3_hip_f16x2*>(&oth_raw);
      v[i] = neg ? (oth - v[i]) : (oth + v[i]);
    }
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= kQ;
}

__device__ __forceinline__ void rdna35_warp_fwht_128_f16x2(w3_hip_f16x2 v[2], int lane) {
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const _Float16 a = v[i].x, b = v[i].y;
    v[i] = w3_hip_f16x2{static_cast<_Float16>(a + b), static_cast<_Float16>(a - b)};
  }
  { w3_hip_f16x2 s0 = v[0]+v[1], d0 = v[0]-v[1]; v[0]=s0; v[1]=d0; }
  const w3_hip_f16x2 kS1 = {static_cast<_Float16>(0.25f), static_cast<_Float16>(0.25f)};
  v[0] *= kS1; v[1] *= kS1;
  #pragma unroll
  for (int step = 1; step <= 16; step <<= 1) {
    const bool neg = ((lane & step) != 0);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint32_t raw = *reinterpret_cast<const uint32_t*>(&v[i]);
      const uint32_t oth_raw = __shfl_xor(raw, step, 32);
      const w3_hip_f16x2 oth = *reinterpret_cast<const w3_hip_f16x2*>(&oth_raw);
      v[i] = neg ? (oth - v[i]) : (oth + v[i]);
    }
  }
  const w3_hip_f16x2 kS2 = {static_cast<_Float16>(0.35355339f), static_cast<_Float16>(0.35355339f)};
  v[0] *= kS2; v[1] *= kS2;
}

__device__ __forceinline__ uint32_t rdna35_pack_f16x8_to_i4(const w3_hip_f16x2 v[4], w3_hip_f16x2 isc2) {
  uint32_t pk = 0u;
  #pragma unroll
  for (int p = 0; p < 4; ++p) {
    const w3_hip_f16x2 q = v[p] * isc2;
    const int q0 = __float2int_rn(fminf(fmaxf(static_cast<float>(q.x), -7.0f), 7.0f));
    const int q1 = __float2int_rn(fminf(fmaxf(static_cast<float>(q.y), -7.0f), 7.0f));
    pk |= (static_cast<uint32_t>(q0 & 0xF) << (p * 8)) | (static_cast<uint32_t>(q1 & 0xF) << (p * 8 + 4));
  }
  return pk;
}

template <int FWHT_N>
__global__ __launch_bounds__(256, 3)
void k_rdna35_w3_to_i4h_1sc(
    const uint32_t* __restrict__ planes,     // [N/32, K/128, 3, 32, 4]
    const uint8_t*  __restrict__ scales,     // [N/32, K/128, 4, 32]
    const float*    __restrict__ row_scale,  // [N]
    uint8_t*        __restrict__ dst_i4h,    // [N, dst_rb]
    int32_t dst_rb, int32_t N, int32_t K,
    uint32_t lut_lo, float alpha_rms = 3.25f) {
  static_assert(FWHT_N == 128 || FWHT_N == 256, "FWHT_N must be 128 or 256");
  const int nb = static_cast<int>(blockIdx.x);
  if (nb * 32 >= N) return;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int kb_tot = K >> 7;
  const size_t tile_base = static_cast<size_t>(nb) * kb_tot;

  uint32_t hi_lo, hi_hi, lo_lo, lo_hi;
  w3_hip_f16_luts(lut_lo, hi_lo, hi_hi, lo_lo, lo_hi);

  // Bank-conflict-free padded LDS: 32 x 264 x 2B = 16,896 B (3 WGs/CU!)
  __shared__ __align__(16) _Float16 sBuf[32][264];
  __shared__ float s_isc[32];

  // Step 0: Parseval RMS scale from scales ONLY (zero bitplane read!)
  {
    const int r = tid >> 3, l8 = tid & 7;
    const int r_n8 = r >> 3, r_r8 = r & 7;
    const int sc_local = (r_r8 >> 1) * 32 + r_n8 * 8 + (r_r8 & 1);
    float ssq = 0.0f, smax = 0.0f;
    for (int kb = l8; kb < kb_tot; kb += 8) {
      const uint8_t* sb = scales + (tile_base + kb) * 128ULL + sc_local;
      #pragma unroll
      for (int kg = 0; kg < 4; ++kg) {
        const float sv = static_cast<float>(w3_hip_e4m3_pos_f16(sb[kg * 2]));
        ssq  = fmaf(sv, sv, ssq);
        smax = fmaxf(smax, sv);
      }
    }
    ssq  += __shfl_xor(ssq,  4, 32); smax = fmaxf(smax, __shfl_xor(smax, 4, 32));
    ssq  += __shfl_xor(ssq,  2, 32); smax = fmaxf(smax, __shfl_xor(smax, 2, 32));
    ssq  += __shfl_xor(ssq,  1, 32); smax = fmaxf(smax, __shfl_xor(smax, 1, 32));
    if (l8 == 0) {
      const float rms = sqrtf(ssq / static_cast<float>(kb_tot * 4));
      const float clip = fmaxf(rms * alpha_rms, smax * 0.75f);
      const float sc = fmaxf(clip * (1.0f / 7.0f), 1e-8f);
      s_isc[r] = 1.0f / sc;
      const int gr = nb * 32 + r;
      *reinterpret_cast<_Float16*>(dst_i4h + static_cast<size_t>(gr) * dst_rb + i4h_scale_off(K)) =
          static_cast<_Float16>(sc * row_scale[gr]);
    }
  }
  __syncthreads();

  const int u_kb_off = wid & 1;
  const int u_n8     = wid >> 1;
  const int u_r8     = lane >> 2;
  const int u_tin    = lane & 3;
  const int u_row    = u_n8 * 8 + u_r8;
  const int u_a      = u_r8 >> 1, u_pair = u_r8 & 1;
  const int c0 = (u_n8 * 3 + 0) >> 2, w0 = (u_n8 * 3 + 0) & 3;
  const int c1 = (u_n8 * 3 + 1) >> 2, w1 = (u_n8 * 3 + 1) & 3;
  const int c2 = (u_n8 * 3 + 2) >> 2, w2 = (u_n8 * 3 + 2) & 3;

  w3_hip_f16x2 isc2[4];
  #pragma unroll
  for (int rr = 0; rr < 4; ++rr) {
    const _Float16 ih = static_cast<_Float16>(s_isc[wid * 4 + rr]);
    isc2[rr] = {ih, ih};
  }

  for (int kb0 = 0; kb0 < kb_tot; kb0 += 2) {
    const int kb = kb0 + u_kb_off;
    if (kb < kb_tot) {
      const size_t tidx = tile_base + kb;
      const uint32_t* pb = planes + tidx * 384ULL;
      const uint32_t p0 = pb[(c0 * 32 + lane) * 4 + w0];
      const uint32_t p1 = pb[(c1 * 32 + lane) * 4 + w1];
      const uint32_t p2 = pb[(c2 * 32 + lane) * 4 + w2];
      const uint8_t* sb = scales + tidx * 128ULL + u_a * 32 + u_n8 * 8 + u_pair;
      constexpr uint32_t kR0[4] = {0u, 2u, 16u, 18u};
      #pragma unroll
      for (int kg = 0; kg < 4; ++kg) {
        const _Float16 ws = w3_hip_e4m3_pos_f16(sb[kg * 2]);
        const w3_hip_f16x2 ws2 = {ws, ws};
        const uint32_t idx0 = w3_hip_extract_idx16<3>(p0, p1, p2, kR0[kg]);
        const uint32_t idx1 = w3_hip_extract_idx16<3>(p0, p1, p2, kR0[kg] + 1u);
        w3_hip_f16x2 o0, o1, o2, o3;
        w3_hip_idx16_to_f16x4_scaled(idx0, ws2, hi_lo, hi_hi, lo_lo, lo_hi, o0, o1);
        w3_hip_idx16_to_f16x4_scaled(idx1, ws2, hi_lo, hi_hi, lo_lo, lo_hi, o2, o3);
        const int k_base = u_kb_off * 128 + kg * 32 + u_tin * 4;
        *reinterpret_cast<w3_hip_f16x2*>(&sBuf[u_row][k_base + 0])  = o0;
        *reinterpret_cast<w3_hip_f16x2*>(&sBuf[u_row][k_base + 2])  = o1;
        *reinterpret_cast<w3_hip_f16x2*>(&sBuf[u_row][k_base + 16]) = o2;
        *reinterpret_cast<w3_hip_f16x2*>(&sBuf[u_row][k_base + 18]) = o3;
      }
    }
    __syncthreads();
    if constexpr (FWHT_N == 256) {
      const int b = kb0 >> 1;
      #pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const int r = wid * 4 + rr;
        const int gr = nb * 32 + r;
        w3_hip_f16x2 v[4];
        *reinterpret_cast<uint4*>(v) = *reinterpret_cast<const uint4*>(&sBuf[r][lane * 8]);
        rdna35_warp_fwht_256_f16x2(v, lane);
        reinterpret_cast<uint32_t*>(dst_i4h + static_cast<size_t>(gr) * dst_rb)[b * 32 + lane] =
            rdna35_pack_f16x8_to_i4(v, isc2[rr]);
      }
    } else {
      const int n_pair = (kb0 + 1 < kb_tot) ? 2 : 1;
      for (int p = 0; p < n_pair; ++p) {
        const int kbi = kb0 + p;
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
          const int r = wid * 4 + rr;
          const int gr = nb * 32 + r;
          w3_hip_f16x2 v[2];
          *reinterpret_cast<uint2*>(v) = *reinterpret_cast<const uint2*>(&sBuf[r][p * 128 + lane * 4]);
          rdna35_warp_fwht_128_f16x2(v, lane);
          const w3_hip_f16x2 q01 = v[0] * isc2[rr];
          const w3_hip_f16x2 q23 = v[1] * isc2[rr];
          const int q0 = __float2int_rn(fminf(fmaxf(static_cast<float>(q01.x), -7.0f), 7.0f));
          const int q1 = __float2int_rn(fminf(fmaxf(static_cast<float>(q01.y), -7.0f), 7.0f));
          const int q2 = __float2int_rn(fminf(fmaxf(static_cast<float>(q23.x), -7.0f), 7.0f));
          const int q3 = __float2int_rn(fminf(fmaxf(static_cast<float>(q23.y), -7.0f), 7.0f));
          const uint32_t pk4 = static_cast<uint32_t>(q0 & 0xF) | (static_cast<uint32_t>(q1 & 0xF) << 4)
                             | (static_cast<uint32_t>(q2 & 0xF) << 8) | (static_cast<uint32_t>(q3 & 0xF) << 12);
          const uint32_t hi = __shfl_xor(pk4, 1);
          if ((lane & 1) == 0) {
            reinterpret_cast<uint32_t*>(dst_i4h + static_cast<size_t>(gr) * dst_rb)[kbi * 16 + (lane >> 1)] = pk4 | (hi << 16);
          }
        }
      }
    }
    __syncthreads();
  }
}

// 1-Pass Parseval FP16x2 Converter for active W3 MoE FC1 experts (16-Up / 16-Gate interleaved)
// Grid: dim3(inter >> 4, E_chunk), Block: 256 (3 WGs/CU, 0 spills, 1 DRAM pass!)
__global__ __launch_bounds__(256, 3)
void k_rdna35_w3_moe_fc1_chunk_to_i4h_256(
    const uint32_t* __restrict__ planes13,
    const uint8_t*  __restrict__ scales13,
    const float*    __restrict__ row_scale13,
    const int32_t*  __restrict__ d_n_unique,
    const int32_t*  __restrict__ grp_eid,
    int32_t g_base, int32_t inter, int32_t K,
    uint8_t*        __restrict__ gate_i4h,
    uint8_t*        __restrict__ up_i4h,
    int32_t dst_rb, int64_t exp_bytes,
    uint32_t lut_lo, float alpha_rms = 3.25f) {
  const int c = static_cast<int>(blockIdx.y);
  const int g = g_base + c;
  if (g >= *d_n_unique) return;
  const int nb = static_cast<int>(blockIdx.x);
  const int nb_per_exp = inter >> 4;
  if (nb >= nb_per_exp) return;

  const int eid = grp_eid[g];
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int kb_tot = K >> 7;
  const int n256   = K >> 8;
  const size_t tile_base = (static_cast<size_t>(eid) * nb_per_exp + static_cast<size_t>(nb)) * kb_tot;
  const float* exp_rs = row_scale13 + static_cast<size_t>(eid) * static_cast<size_t>(inter * 2);

  uint32_t hi_lo, hi_hi, lo_lo, lo_hi;
  w3_hip_f16_luts(lut_lo, hi_lo, hi_hi, lo_lo, lo_hi);

  __shared__ __align__(16) _Float16 sBuf[32][264];
  __shared__ float s_isc[32];

  // Step 0: Parseval RMS scale from scales13 ONLY
  {
    const int r = tid >> 3, l8 = tid & 7;
    const int r_n8 = r >> 3, r_r8 = r & 7;
    const int sc_local = (r_r8 >> 1) * 32 + r_n8 * 8 + (r_r8 & 1);
    float ssq = 0.0f, smax = 0.0f;
    for (int kb = l8; kb < kb_tot; kb += 8) {
      const uint8_t* sb = scales13 + (tile_base + kb) * 128ULL + sc_local;
      #pragma unroll
      for (int kg = 0; kg < 4; ++kg) {
        const float sv = static_cast<float>(w3_hip_e4m3_pos_f16(sb[kg * 2]));
        ssq  = fmaf(sv, sv, ssq);
        smax = fmaxf(smax, sv);
      }
    }
    ssq  += __shfl_xor(ssq,  4, 32); smax = fmaxf(smax, __shfl_xor(smax, 4, 32));
    ssq  += __shfl_xor(ssq,  2, 32); smax = fmaxf(smax, __shfl_xor(smax, 2, 32));
    ssq  += __shfl_xor(ssq,  1, 32); smax = fmaxf(smax, __shfl_xor(smax, 1, 32));
    if (l8 == 0) {
      const float rms = sqrtf(ssq / static_cast<float>(kb_tot * 4));
      const float clip = fmaxf(rms * alpha_rms, smax * 0.75f);
      const float sc = fmaxf(clip * (1.0f / 7.0f), 1e-8f);
      s_isc[r] = 1.0f / sc;
      uint8_t* dst_base = (r < 16) ? (up_i4h + static_cast<size_t>(c) * exp_bytes)
                                   : (gate_i4h + static_cast<size_t>(c) * exp_bytes);
      const int dst_r = nb * 16 + (r & 15);
      *reinterpret_cast<_Float16*>(dst_base + static_cast<size_t>(dst_r) * dst_rb + i4h_scale_off(K)) =
          static_cast<_Float16>(sc * exp_rs[nb * 32 + r]);
    }
  }
  __syncthreads();

  const int u_kb_off = wid & 1;
  const int u_n8     = wid >> 1;
  const int u_r8     = lane >> 2;
  const int u_tin    = lane & 3;
  const int u_row    = u_n8 * 8 + u_r8;
  const int u_a      = u_r8 >> 1, u_pair = u_r8 & 1;
  const int c0 = (u_n8 * 3 + 0) >> 2, w0 = (u_n8 * 3 + 0) & 3;
  const int c1 = (u_n8 * 3 + 1) >> 2, w1 = (u_n8 * 3 + 1) & 3;
  const int c2 = (u_n8 * 3 + 2) >> 2, w2 = (u_n8 * 3 + 2) & 3;

  w3_hip_f16x2 isc2[4];
  uint8_t* dst_base = (wid < 4) ? (up_i4h + static_cast<size_t>(c) * exp_bytes)
                                : (gate_i4h + static_cast<size_t>(c) * exp_bytes);
  const int dst_r0 = nb * 16 + (wid & 3) * 4;
  #pragma unroll
  for (int rr = 0; rr < 4; ++rr) {
    const _Float16 ih = static_cast<_Float16>(s_isc[wid * 4 + rr]);
    isc2[rr] = {ih, ih};
  }

  for (int b = 0; b < n256; ++b) {
    const int kb = b * 2 + u_kb_off;
    const size_t tidx = tile_base + kb;
    const uint32_t* pb = planes13 + tidx * 384ULL;
    const uint32_t p0 = pb[(c0 * 32 + lane) * 4 + w0];
    const uint32_t p1 = pb[(c1 * 32 + lane) * 4 + w1];
    const uint32_t p2 = pb[(c2 * 32 + lane) * 4 + w2];
    const uint8_t* sb = scales13 + tidx * 128ULL + u_a * 32 + u_n8 * 8 + u_pair;
    constexpr uint32_t kR0[4] = {0u, 2u, 16u, 18u};
    #pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
      const _Float16 ws = w3_hip_e4m3_pos_f16(sb[kg * 2]);
      const w3_hip_f16x2 ws2 = {ws, ws};
      const uint32_t idx0 = w3_hip_extract_idx16<3>(p0, p1, p2, kR0[kg]);
      const uint32_t idx1 = w3_hip_extract_idx16<3>(p0, p1, p2, kR0[kg] + 1u);
      w3_hip_f16x2 o0, o1, o2, o3;
      w3_hip_idx16_to_f16x4_scaled(idx0, ws2, hi_lo, hi_hi, lo_lo, lo_hi, o0, o1);
      w3_hip_idx16_to_f16x4_scaled(idx1, ws2, hi_lo, hi_hi, lo_lo, lo_hi, o2, o3);
      const int k_base = u_kb_off * 128 + kg * 32 + u_tin * 4;
      *reinterpret_cast<w3_hip_f16x2*>(&sBuf[u_row][k_base + 0])  = o0;
      *reinterpret_cast<w3_hip_f16x2*>(&sBuf[u_row][k_base + 2])  = o1;
      *reinterpret_cast<w3_hip_f16x2*>(&sBuf[u_row][k_base + 16]) = o2;
      *reinterpret_cast<w3_hip_f16x2*>(&sBuf[u_row][k_base + 18]) = o3;
    }
    __syncthreads();
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const int r = wid * 4 + rr;
      w3_hip_f16x2 v[4];
      *reinterpret_cast<uint4*>(v) = *reinterpret_cast<const uint4*>(&sBuf[r][lane * 8]);
      rdna35_warp_fwht_256_f16x2(v, lane);
      reinterpret_cast<uint32_t*>(dst_base + static_cast<size_t>(dst_r0 + rr) * dst_rb)[b * 32 + lane] =
          rdna35_pack_f16x8_to_i4(v, isc2[rr]);
    }
    __syncthreads();
  }
}

// 1-Pass Parseval FP16x2 Converter for active W3 MoE FC2 experts (H x inter, inter % 128 == 0)
// Grid: dim3(H >> 5, E_chunk), Block: 256 (3 WGs/CU, 0 spills, 2-block parallel unpack!)
__global__ __launch_bounds__(256, 3)
void k_rdna35_w3_moe_fc2_chunk_to_i4h_128(
    const uint32_t* __restrict__ planes2,
    const uint8_t*  __restrict__ scales2,
    const float*    __restrict__ row_scale2,
    const int32_t*  __restrict__ d_n_unique,
    const int32_t*  __restrict__ grp_eid,
    int32_t g_base, int32_t H, int32_t inter,
    uint8_t*        __restrict__ down_i4h,
    int32_t dst_rb, int64_t exp_bytes,
    uint32_t lut_lo, float alpha_rms = 3.25f) {
  const int c = static_cast<int>(blockIdx.y);
  const int g = g_base + c;
  if (g >= *d_n_unique) return;
  const int nb = static_cast<int>(blockIdx.x);
  const int nb_tot = H >> 5;
  if (nb >= nb_tot) return;

  const int eid = grp_eid[g];
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int kb_tot = inter >> 7;
  const size_t tile_base = (static_cast<size_t>(eid) * nb_tot + static_cast<size_t>(nb)) * kb_tot;
  const float* exp_rs = row_scale2 + static_cast<size_t>(eid) * static_cast<size_t>(H);

  uint32_t hi_lo, hi_hi, lo_lo, lo_hi;
  w3_hip_f16_luts(lut_lo, hi_lo, hi_hi, lo_lo, lo_hi);

  __shared__ __align__(16) _Float16 sBuf[32][264];
  __shared__ float s_isc[32];

  {
    const int r = tid >> 3, l8 = tid & 7;
    const int r_n8 = r >> 3, r_r8 = r & 7;
    const int sc_local = (r_r8 >> 1) * 32 + r_n8 * 8 + (r_r8 & 1);
    float ssq = 0.0f, smax = 0.0f;
    for (int kb = l8; kb < kb_tot; kb += 8) {
      const uint8_t* sb = scales2 + (tile_base + kb) * 128ULL + sc_local;
      #pragma unroll
      for (int kg = 0; kg < 4; ++kg) {
        const float sv = static_cast<float>(w3_hip_e4m3_pos_f16(sb[kg * 2]));
        ssq  = fmaf(sv, sv, ssq);
        smax = fmaxf(smax, sv);
      }
    }
    ssq  += __shfl_xor(ssq,  4, 32); smax = fmaxf(smax, __shfl_xor(smax, 4, 32));
    ssq  += __shfl_xor(ssq,  2, 32); smax = fmaxf(smax, __shfl_xor(smax, 2, 32));
    ssq  += __shfl_xor(ssq,  1, 32); smax = fmaxf(smax, __shfl_xor(smax, 1, 32));
    if (l8 == 0) {
      const float rms = sqrtf(ssq / static_cast<float>(kb_tot * 4));
      const float clip = fmaxf(rms * alpha_rms, smax * 0.75f);
      const float sc = fmaxf(clip * (1.0f / 7.0f), 1e-8f);
      s_isc[r] = 1.0f / sc;
      uint8_t* dst_base = down_i4h + static_cast<size_t>(c) * exp_bytes;
      const int gr = nb * 32 + r;
      *reinterpret_cast<_Float16*>(dst_base + static_cast<size_t>(gr) * dst_rb + i4h_scale_off(inter)) =
          static_cast<_Float16>(sc * exp_rs[gr]);
    }
  }
  __syncthreads();

  const int u_kb_off = wid & 1;
  const int u_n8     = wid >> 1;
  const int u_r8     = lane >> 2;
  const int u_tin    = lane & 3;
  const int u_row    = u_n8 * 8 + u_r8;
  const int u_a      = u_r8 >> 1, u_pair = u_r8 & 1;
  const int c0 = (u_n8 * 3 + 0) >> 2, w0 = (u_n8 * 3 + 0) & 3;
  const int c1 = (u_n8 * 3 + 1) >> 2, w1 = (u_n8 * 3 + 1) & 3;
  const int c2 = (u_n8 * 3 + 2) >> 2, w2 = (u_n8 * 3 + 2) & 3;

  w3_hip_f16x2 isc2[4];
  uint8_t* dst_base = down_i4h + static_cast<size_t>(c) * exp_bytes;
  #pragma unroll
  for (int rr = 0; rr < 4; ++rr) {
    const _Float16 ih = static_cast<_Float16>(s_isc[wid * 4 + rr]);
    isc2[rr] = {ih, ih};
  }

  for (int kb0 = 0; kb0 < kb_tot; kb0 += 2) {
    const int kb = kb0 + u_kb_off;
    if (kb < kb_tot) {
      const size_t tidx = tile_base + kb;
      const uint32_t* pb = planes2 + tidx * 384ULL;
      const uint32_t p0 = pb[(c0 * 32 + lane) * 4 + w0];
      const uint32_t p1 = pb[(c1 * 32 + lane) * 4 + w1];
      const uint32_t p2 = pb[(c2 * 32 + lane) * 4 + w2];
      const uint8_t* sb = scales2 + tidx * 128ULL + u_a * 32 + u_n8 * 8 + u_pair;
      constexpr uint32_t kR0[4] = {0u, 2u, 16u, 18u};
      #pragma unroll
      for (int kg = 0; kg < 4; ++kg) {
        const _Float16 ws = w3_hip_e4m3_pos_f16(sb[kg * 2]);
        const w3_hip_f16x2 ws2 = {ws, ws};
        const uint32_t idx0 = w3_hip_extract_idx16<3>(p0, p1, p2, kR0[kg]);
        const uint32_t idx1 = w3_hip_extract_idx16<3>(p0, p1, p2, kR0[kg] + 1u);
        w3_hip_f16x2 o0, o1, o2, o3;
        w3_hip_idx16_to_f16x4_scaled(idx0, ws2, hi_lo, hi_hi, lo_lo, lo_hi, o0, o1);
        w3_hip_idx16_to_f16x4_scaled(idx1, ws2, hi_lo, hi_hi, lo_lo, lo_hi, o2, o3);
        const int k_base = u_kb_off * 128 + kg * 32 + u_tin * 4;
        *reinterpret_cast<w3_hip_f16x2*>(&sBuf[u_row][k_base + 0])  = o0;
        *reinterpret_cast<w3_hip_f16x2*>(&sBuf[u_row][k_base + 2])  = o1;
        *reinterpret_cast<w3_hip_f16x2*>(&sBuf[u_row][k_base + 16]) = o2;
        *reinterpret_cast<w3_hip_f16x2*>(&sBuf[u_row][k_base + 18]) = o3;
      }
    }
    __syncthreads();
    const int n_pair = (kb0 + 1 < kb_tot) ? 2 : 1;
    for (int p = 0; p < n_pair; ++p) {
      const int kbi = kb0 + p;
      #pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const int r = wid * 4 + rr;
        const int gr = nb * 32 + r;
        w3_hip_f16x2 v[2];
        *reinterpret_cast<uint2*>(v) = *reinterpret_cast<const uint2*>(&sBuf[r][p * 128 + lane * 4]);
        rdna35_warp_fwht_128_f16x2(v, lane);
        const w3_hip_f16x2 q01 = v[0] * isc2[rr];
        const w3_hip_f16x2 q23 = v[1] * isc2[rr];
        const int q0 = __float2int_rn(fminf(fmaxf(static_cast<float>(q01.x), -7.0f), 7.0f));
        const int q1 = __float2int_rn(fminf(fmaxf(static_cast<float>(q01.y), -7.0f), 7.0f));
        const int q2 = __float2int_rn(fminf(fmaxf(static_cast<float>(q23.x), -7.0f), 7.0f));
        const int q3 = __float2int_rn(fminf(fmaxf(static_cast<float>(q23.y), -7.0f), 7.0f));
        const uint32_t pk4 = static_cast<uint32_t>(q0 & 0xF) | (static_cast<uint32_t>(q1 & 0xF) << 4)
                           | (static_cast<uint32_t>(q2 & 0xF) << 8) | (static_cast<uint32_t>(q3 & 0xF) << 12);
        const uint32_t hi = __shfl_xor(pk4, 1);
        if ((lane & 1) == 0) {
          reinterpret_cast<uint32_t*>(dst_base + static_cast<size_t>(gr) * dst_rb)[kbi * 16 + (lane >> 1)] = pk4 | (hi << 16);
        }
      }
    }
    __syncthreads();
  }
}

// =============================================================================
// Strix Halo V14.8: Direct In-Kernel 4-Tier Bitwise W3-QAD -> IU4 WMMA MoE
// Zero conversion kernel, zero I4_H scratch writes/reads, zero v_perm/LUT loads,
// 1 single DRAM pass over 46.05 GiB W3 weights, 0 VGPR spills!
// =============================================================================

__device__ __forceinline__ uint32_t w3_hip_bfi(uint32_t m, uint32_t a, uint32_t b) {
  return (m & a) | (~m & b);
}

// V14.8 Turbo Dual-K-Group Branchless W3 -> Signed INT4 Unpacker + Coalesced uint2 LDS Store!
// Uses v_bfi_b32 + v_perm_b32 (0 rotates for kg=0,2; 3 rotates for kg=1,3 -> 21 ops vs 60),
// lean base_neg + bfi tier mapping, and coalesced ds_store_b64 (0 bank conflicts, 0 EXEC divergence!)
template <bool TIER3 = false>
__device__ __forceinline__ void w3_hip_unpack_4kg_store(
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t s4, uint32_t smx,
    uint32_t* sDst_row, int wr, int u_tin) {
  const uint32_t e02 = w3_hip_bfi(0x11111111u, p0, w3_hip_bfi(0x22222222u, p1, p2)) & 0x77777777u;
  const uint32_t o02 = (w3_hip_bfi(0x22222222u, p0, w3_hip_bfi(0x44444444u, p1, p2)) >> 1) & 0x77777777u;
  const uint32_t q0 = w3_rotr32(p0, 2u), q1 = w3_rotr32(p1, 2u), q2 = w3_rotr32(p2, 2u);
  const uint32_t e13 = w3_hip_bfi(0x11111111u, q0, w3_hip_bfi(0x22222222u, q1, q2)) & 0x77777777u;
  const uint32_t o13 = (w3_hip_bfi(0x22222222u, q0, w3_hip_bfi(0x44444444u, q1, q2)) >> 1) & 0x77777777u;
  const uint32_t idx4[4] = {
    __builtin_amdgcn_perm(o02, e02, 0x05040100u),
    __builtin_amdgcn_perm(o13, e13, 0x05040100u),
    __builtin_amdgcn_perm(o02, e02, 0x07060302u),
    __builtin_amdgcn_perm(o13, e13, 0x07060302u),
  };
  const int r_swap = (wr & 4) ? 2 : 0;
  const int dst_c  = (((u_tin & 1) << 1) ^ r_swap) + (u_tin >> 1);
  const uint32_t perm_sel = (u_tin & 1) ? 0x03020706u : 0x05040100u;
  #pragma unroll
  for (int kg = 0; kg < 4; ++kg) {
    const uint32_t idx  = idx4[kg];
    const uint32_t diff = smx - ((s4 >> (kg * 8)) & 0xFFu);
    const uint32_t ix   = idx ^ 0x44444444u;
    const uint32_t sgn2 = (ix & 0x44444444u) << 1;
    const uint32_t pos  = (idx >> 2) & 0x11111111u;
    const uint32_t t0   = (ix << 1) | 0x11111111u;
    const uint32_t bn   = ix | sgn2;
    const uint32_t t2   = bn + pos;
    const uint32_t t3   = w3_hip_bfi(0x77777777u, bn >> 1, sgn2) + pos;
    uint32_t pk8;
    if constexpr (TIER3) {
      // Shifted-scale 3-tier (sref=mx-2 when mx>2): diff<=4 -> t0, 5..10 -> t2, >=11 -> t3
      const uint32_t hi_s = (diff <= 10u) ? t2 : t3;
      pk8 = (diff <= 4u) ? t0 : hi_s;
    } else {
      const uint32_t is_q0 = ((~idx) & (~idx >> 1) & (~idx >> 2)) & 0x11111111u;
      const uint32_t is_q7 = (idx & (idx >> 1) & (idx >> 2)) & 0x11111111u;
      const uint32_t t1    = t2 + is_q7 - is_q0;
      const uint32_t lo_s  = (diff <= 1u) ? t0 : t1;
      const uint32_t hi_s  = (diff <= 9u) ? t2 : t3;
      pk8 = (diff <= 4u) ? lo_s : hi_s;
    }
    const uint32_t oth8  = __shfl_xor(pk8, 1, 32);
    const uint32_t w_out = __builtin_amdgcn_perm(oth8, pk8, perm_sel);
    const int c4_sw = (kg ^ (wr & 3)) << 2;
    sDst_row[c4_sw + dst_c] = w_out;
  }
}

__device__ __forceinline__ float w3_hip_e4m3_pos_f32_exact(uint8_t b) {
  const uint32_t u = static_cast<uint32_t>(b) & 0x7Fu;
  return (u < 8u) ? (static_cast<float>(u) * (1.0f / 512.0f))
                  : __uint_as_float((u + 960u) << 20);
}

// Fast zero-FWHT per-row signed INT4 activation quantizer (1 WG = 1 row for K=2560)
// Single DRAM read for K <= 4096 (each thread caches <= 2 packs of 8 floats in registers!)
// clip_rms > 0: clip = min(absmax, clip_rms * rms); clip_rms < 0: clip = absmax * (-clip_rms); 0: exact absmax
template <bool SRC_F16 = false, bool SRC_BF16 = false, bool SRC_I8 = false>
__global__ __launch_bounds__(256, 3)
void k_rdna35_quant_act_direct_1sc_row(
    const void*     __restrict__ src,
    uint32_t*       __restrict__ dst_q,
    _Float16*       __restrict__ dst_s,
    int32_t M, int32_t K,
    const _Float16* __restrict__ src_i8_s = nullptr,
    float clip_rms = 0.0f) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int n8 = K >> 3; // number of 8-elem packs (320 for K=2560)
  __shared__ float s_am[8];
  __shared__ float s_sq[8];

  auto load8 = [&](int idx, float v[8]) {
    if constexpr (SRC_I8) {
      const float bs = static_cast<float>(src_i8_s[static_cast<size_t>(m) * (K >> 7) + (idx >> 4)]);
      const uint2 iu = reinterpret_cast<const uint2*>(
          reinterpret_cast<const int8_t*>(src) + static_cast<size_t>(m) * K)[idx];
      v[0] = static_cast<float>(static_cast<int8_t>(iu.x & 0xFFu)) * bs;
      v[1] = static_cast<float>(static_cast<int8_t>((iu.x >> 8) & 0xFFu)) * bs;
      v[2] = static_cast<float>(static_cast<int8_t>((iu.x >> 16) & 0xFFu)) * bs;
      v[3] = static_cast<float>(static_cast<int8_t>(iu.x >> 24)) * bs;
      v[4] = static_cast<float>(static_cast<int8_t>(iu.y & 0xFFu)) * bs;
      v[5] = static_cast<float>(static_cast<int8_t>((iu.y >> 8) & 0xFFu)) * bs;
      v[6] = static_cast<float>(static_cast<int8_t>((iu.y >> 16) & 0xFFu)) * bs;
      v[7] = static_cast<float>(static_cast<int8_t>(iu.y >> 24)) * bs;
    } else if constexpr (SRC_BF16) {
      const uint4 bu = reinterpret_cast<const uint4*>(
          reinterpret_cast<const __nv_bfloat16*>(src) + static_cast<size_t>(m) * K)[idx];
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.w));
      v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
      v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
    } else if constexpr (SRC_F16) {
      const uint4 hu = reinterpret_cast<const uint4*>(
          reinterpret_cast<const _Float16*>(src) + static_cast<size_t>(m) * K)[idx];
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hu.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&hu.w));
      v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
      v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
    } else {
      const float4* sp = reinterpret_cast<const float4*>(
          reinterpret_cast<const float*>(src) + static_cast<size_t>(m) * K);
      const float4 a = sp[idx * 2 + 0], c = sp[idx * 2 + 1];
      v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
      v[4] = c.x; v[5] = c.y; v[6] = c.z; v[7] = c.w;
    }
  };

  float r0[8], r1[8];
  float am = 0.0f, sq = 0.0f;
  if (n8 <= 512) {
    if (tid < n8) {
      load8(tid, r0);
      #pragma unroll
      for (int i = 0; i < 8; ++i) { am = fmaxf(am, fabsf(r0[i])); sq = fmaf(r0[i], r0[i], sq); }
    }
    if (tid + 256 < n8) {
      load8(tid + 256, r1);
      #pragma unroll
      for (int i = 0; i < 8; ++i) { am = fmaxf(am, fabsf(r1[i])); sq = fmaf(r1[i], r1[i], sq); }
    }
  } else {
    for (int idx = tid; idx < n8; idx += 256) {
      float v[8];
      load8(idx, v);
      #pragma unroll
      for (int i = 0; i < 8; ++i) { am = fmaxf(am, fabsf(v[i])); sq = fmaf(v[i], v[i], sq); }
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    am = fmaxf(am, __shfl_xor(am, off, 32));
    sq += __shfl_xor(sq, off, 32);
  }
  if (lane == 0) { s_am[wid] = am; s_sq[wid] = sq; }
  __syncthreads();
  if (wid == 0) {
    float a = (lane < 8) ? s_am[lane] : 0.0f;
    float s = (lane < 8) ? s_sq[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      a = fmaxf(a, __shfl_xor(a, off, 32));
      s += __shfl_xor(s, off, 32);
    }
    if (lane == 0) {
      float clip = a;
      if (clip_rms > 0.0f) {
        clip = fminf(a, clip_rms * sqrtf(s / static_cast<float>(K)));
      } else if (clip_rms < 0.0f) {
        clip = a * (-clip_rms);
      }
      const float sc = fmaxf(clip * (1.0f / 7.0f), 1e-8f);
      s_am[0] = sc;
      dst_s[m] = static_cast<_Float16>(sc);
    }
  }
  __syncthreads();
  const float isc = 1.0f / s_am[0];
  uint32_t* dq = dst_q + static_cast<size_t>(m) * n8;
  auto pack8 = [&](const float v[8]) -> uint32_t {
    uint32_t pk = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = __float2int_rn(fminf(fmaxf(v[i] * isc, -7.0f), 7.0f));
      pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    return pk;
  };
  if (n8 <= 512) {
    if (tid < n8) dq[tid] = pack8(r0);
    if (tid + 256 < n8) dq[tid + 256] = pack8(r1);
  } else {
    for (int idx = tid; idx < n8; idx += 256) {
      float v[8];
      load8(idx, v);
      dq[idx] = pack8(v);
    }
  }
}

// Fast zero-FWHT per-row signed INT4 activation quantizer (1 warp = 1 row for K=640 ACT_I8!)
// I8_BLK: 32 (BN=32 FC1), 64 (BN=64 FC1), or 128
template <bool SRC_I8 = true, int I8_BLK = 64>
__global__ __launch_bounds__(256, 4)
void k_rdna35_quant_act_direct_1sc_warp(
    const void*     __restrict__ src,
    uint32_t*       __restrict__ dst_q,
    _Float16*       __restrict__ dst_s,
    int32_t M, int32_t K,
    const _Float16* __restrict__ src_i8_s = nullptr,
    float clip_rms = 0.0f) {
  const int m = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (m >= M) return;
  const int nblks = K >> 7; // 5 for K=640
  float v[8][4];
  float am = 0.0f, sq = 0.0f;
  for (int b = 0; b < nblks; ++b) {
    if constexpr (SRC_I8) {
      const float bs = (I8_BLK == 32)
          ? static_cast<float>(src_i8_s[static_cast<size_t>(m) * (nblks << 2) + (b << 2) + (lane >> 3)])
          : ((I8_BLK == 64)
              ? static_cast<float>(src_i8_s[static_cast<size_t>(m) * (nblks << 1) + (b << 1) + (lane >> 4)])
              : static_cast<float>(src_i8_s[static_cast<size_t>(m) * nblks + b]));
      const uint32_t iu = reinterpret_cast<const uint32_t*>(
          reinterpret_cast<const int8_t*>(src) + static_cast<size_t>(m) * K + (b << 7))[lane];
      v[b][0] = static_cast<float>(static_cast<int8_t>(iu & 0xFFu)) * bs;
      v[b][1] = static_cast<float>(static_cast<int8_t>((iu >> 8) & 0xFFu)) * bs;
      v[b][2] = static_cast<float>(static_cast<int8_t>((iu >> 16) & 0xFFu)) * bs;
      v[b][3] = static_cast<float>(static_cast<int8_t>(iu >> 24)) * bs;
    } else {
      const uint2 hu = reinterpret_cast<const uint2*>(
          reinterpret_cast<const _Float16*>(src) + static_cast<size_t>(m) * K + (b << 7))[lane];
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
      v[b][0] = f0.x; v[b][1] = f0.y; v[b][2] = f1.x; v[b][3] = f1.y;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      am = fmaxf(am, fabsf(v[b][i]));
      sq = fmaf(v[b][i], v[b][i], sq);
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    am = fmaxf(am, __shfl_xor(am, off, 32));
    sq += __shfl_xor(sq, off, 32);
  }
  float clip = am;
  if (clip_rms > 0.0f) {
    clip = fminf(am, clip_rms * sqrtf(sq / static_cast<float>(K)));
  } else if (clip_rms < 0.0f) {
    clip = am * (-clip_rms);
  }
  const float sc = fmaxf(clip * (1.0f / 7.0f), 1e-8f);
  const float isc = 1.0f / sc;
  if (lane == 0) dst_s[m] = static_cast<_Float16>(sc);
  uint32_t* dq = dst_q + static_cast<size_t>(m) * (K >> 3);
  for (int b = 0; b < nblks; ++b) {
    const int q0 = __float2int_rn(fminf(fmaxf(v[b][0] * isc, -7.0f), 7.0f));
    const int q1 = __float2int_rn(fminf(fmaxf(v[b][1] * isc, -7.0f), 7.0f));
    const int q2 = __float2int_rn(fminf(fmaxf(v[b][2] * isc, -7.0f), 7.0f));
    const int q3 = __float2int_rn(fminf(fmaxf(v[b][3] * isc, -7.0f), 7.0f));
    const uint32_t pk4 = (static_cast<uint32_t>(q0) & 0xFu)
                       | ((static_cast<uint32_t>(q1) & 0xFu) << 4)
                       | ((static_cast<uint32_t>(q2) & 0xFu) << 8)
                       | ((static_cast<uint32_t>(q3) & 0xFu) << 12);
    const uint32_t hi = __shfl_xor(pk4, 1, 32);
    if ((lane & 1) == 0) {
      dq[b * 16 + (lane >> 1)] = pk4 | (hi << 16);
    }
  }
}

// =============================================================================
// Fused Direct W3 -> 4-Tier Bitwise IU4 MoE FC1 (Gate + Up + NeuTR SwiGLU)
// BN=64 (64 Gate + 64 Up = 4 interleaved nb blocks), BM=RM*32 (RM=6 -> 192), 0 spills!
// =============================================================================
template <int RM = 6, bool ACT_I8 = true, bool TIER3 = false>
__global__ __launch_bounds__(256, 2)
void k_rdna35_moe_gu_w3_iu4_allk(
    const uint32_t* __restrict__ planes13,
    const uint8_t*  __restrict__ scales13,
    const float*    __restrict__ row_scale13,
    const int32_t*  __restrict__ d_n_unique,
    const int32_t*  __restrict__ grp_eid,
    const int32_t*  __restrict__ grp_off,
    const int32_t*  __restrict__ grp_cnt,
    const int32_t*  __restrict__ sorted_entry,
    int32_t K_exp, int32_t inter, int32_t hidden,
    const uint32_t* __restrict__ x_q,
    const _Float16* __restrict__ x_s,
    _Float16*       __restrict__ act_h,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    _Float16*       __restrict__ act_i8_s = nullptr,
    float s0_codebook = 0.475074f) {
  const int g = static_cast<int>(blockIdx.y);
  if (g >= *d_n_unique) return;
  constexpr int BN = 64;
  const int bn_blk = static_cast<int>(blockIdx.x);
  const int r0 = bn_blk * BN;
  if (r0 >= inter) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0) return;

  constexpr int BM = RM * 32;
  constexpr int K_U4 = 4, K_STR = 16, NW = 8;
  constexpr int NX = (BM * K_U4 + 255) >> 8;

  __shared__ __align__(16) union {
    struct {
      uint32_t sWg[BN][K_STR];
      uint32_t sWu[BN][K_STR];
      uint32_t sX[BM][K_STR];
    } mma;
    struct {
      union {
        _Float16 sOutH[32][72];
        float    sOutF[32][68];
      } o;
    } epi;
  } smem;
  __shared__ int32_t s_tm[BM];
  __shared__ float   sSx[BM];
  __shared__ float   sSwg[BN];
  __shared__ float   sSwu[BN];
  __shared__ uint8_t sScMax[128];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  const int off = grp_off[g], eid = grp_eid[g];
  const int nb_per_exp = inter >> 4;
  const int kb_tot = hidden >> 7;
  const int nb0 = bn_blk * 4;
  const size_t exp_tile_base = (static_cast<size_t>(eid) * nb_per_exp + static_cast<size_t>(nb0)) * kb_tot;
  const float* exp_rs = row_scale13 + static_cast<size_t>(eid) * (inter * 2) + nb0 * 32;

  // Step 0 (ONCE per CTA): compute per-row max E4M3 scale byte (coalesced uint2!) + output row scale
  {
    const int r = tid >> 1, l2 = tid & 1;
    const int loc_nb = r >> 5, r32 = r & 31;
    const int sc_base8 = ((r32 & 7) >> 1) * 32 + (r32 >> 3) * 8;
    const uint32_t sc_perm = (r32 & 1) ? 0x07050301u : 0x06040200u;
    uint32_t mx = 0u;
    const size_t tb = exp_tile_base + static_cast<size_t>(loc_nb) * kb_tot;
    for (int kb = l2; kb < kb_tot; kb += 2) {
      const uint2 s2 = *reinterpret_cast<const uint2*>(scales13 + (tb + kb) * 128ULL + sc_base8);
      const uint32_t s4 = __builtin_amdgcn_perm(s2.y, s2.x, sc_perm) & 0x7F7F7F7Fu;
      const uint32_t m0 = max(s4 & 0xFFu, (s4 >> 8) & 0xFFu);
      const uint32_t m1 = max((s4 >> 16) & 0xFFu, s4 >> 24);
      mx = max(mx, max(m0, m1));
    }
    mx = max(mx, __shfl_xor(mx, 1, 32));
    if (l2 == 0) {
      sScMax[r] = static_cast<uint8_t>(mx);
      const uint32_t sref = (TIER3 && mx > 2u) ? (mx - 2u) : mx;
      const float sc = w3_hip_e4m3_pos_f32_exact(static_cast<uint8_t>(sref)) * s0_codebook * exp_rs[r];
      const int dr = loc_nb * 16 + (r32 & 15);
      if (r32 < 16) sSwu[dr] = sc;
      else          sSwg[dr] = sc;
    }
  }
  __syncthreads();

  const int u_nb_off = wid >> 2, u_n8 = wid & 3, u_r8 = lane >> 2, u_tin = lane & 3;
  const int pl_off0 = (((u_n8 * 3 + 0) >> 2) * 32 + lane) * 4 + ((u_n8 * 3 + 0) & 3);
  const int pl_off1 = (((u_n8 * 3 + 1) >> 2) * 32 + lane) * 4 + ((u_n8 * 3 + 1) & 3);
  const int pl_off2 = (((u_n8 * 3 + 2) >> 2) * 32 + lane) * 4 + ((u_n8 * 3 + 2) & 3);
  const int sc_base8_l = (u_r8 >> 1) * 32 + u_n8 * 8;
  const uint32_t sc_perm_l = (u_r8 & 1) ? 0x07050301u : 0x06040200u;
  const int k_u4_x = hidden >> 5;
  const uint4* X4 = reinterpret_cast<const uint4*>(x_q);
  const int sw_mask = ((rl & 3) << 2) ^ ((rl & 4) >> 1);
  const int row32 = u_n8 * 8 + u_r8;
  const int row_base = u_nb_off * 32 + row32;
  uint32_t (*sDst)[K_STR] = (u_n8 >= 2) ? smem.mma.sWg : smem.mma.sWu;
  const uint32_t scmx0 = sScMax[row_base];
  const uint32_t scmx1 = sScMax[row_base + 64];
  float ex = 0.0f, tl = 0.0f;

  struct PF { uint32_t p0[2], p1[2], p2[2], sc4[2]; uint4 vx[NX]; };

  #pragma unroll 1
  for (int base = 0; base < cnt; base += BM) {
    const int rem = min(BM, cnt - base);
    if (tid < BM) {
      if (tid < rem) {
        const int tm = sorted_entry[off + base + tid] / K_exp;
        s_tm[tid] = tm;
        sSx[tid] = static_cast<float>(x_s[tm]);
      } else {
        s_tm[tid] = 0;
        sSx[tid] = 0.0f;
      }
    }
    __syncthreads();

    rdna35_i32x8 ig[RM], iu[RM];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) { ig[mi] = {}; iu[mi] = {}; }

    auto prefetch_tile = [&](int t, PF& pf) {
      #pragma unroll
      for (int rep = 0; rep < 2; ++rep) {
        const size_t tidx = exp_tile_base + static_cast<size_t>(rep * 2 + u_nb_off) * kb_tot + t;
        const uint32_t* pb = planes13 + tidx * 384ULL;
        pf.p0[rep] = pb[pl_off0]; pf.p1[rep] = pb[pl_off1]; pf.p2[rep] = pb[pl_off2];
        const uint2 s2 = *reinterpret_cast<const uint2*>(scales13 + tidx * 128ULL + sc_base8_l);
        pf.sc4[rep] = __builtin_amdgcn_perm(s2.y, s2.x, sc_perm_l) & 0x7F7F7F7Fu;
      }
      const int ku4 = t << 2;
      #pragma unroll
      for (int i = 0; i < NX; ++i) {
        const int idx = tid + i * 256;
        if (idx < BM * K_U4) {
          const int r = idx >> 2, c4 = idx & 3;
          pf.vx[i] = (r < rem) ? X4[static_cast<size_t>(s_tm[r]) * k_u4_x + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
        }
      }
    };

    auto unpack_and_store = [&](const PF& pf) {
      #pragma unroll
      for (int rep = 0; rep < 2; ++rep) {
        const int wr = (rep * 2 + u_nb_off) * 16 + (row32 & 15);
        w3_hip_unpack_4kg_store<TIER3>(
            pf.p0[rep], pf.p1[rep], pf.p2[rep], pf.sc4[rep],
            (rep == 0) ? scmx0 : scmx1, sDst[wr], wr, u_tin);
      }
      #pragma unroll
      for (int i = 0; i < NX; ++i) {
        const int idx = tid + i * 256;
        if (idx < BM * K_U4) {
          const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
          uint4 x = pf.vx[i];
          if (r & 4) { const uint32_t a = x.x, b = x.y; x.x = x.z; x.y = x.w; x.z = a; x.w = b; }
          *reinterpret_cast<uint4*>(&smem.mma.sX[r][col]) = x;
        }
      }
    };

    PF pf;
    prefetch_tile(0, pf);
    unpack_and_store(pf);
    __syncthreads();

    #pragma unroll 1
    for (int t = 0; t < kb_tot; ++t) {
      if (t + 1 < kb_tot) prefetch_tile(t + 1, pf);
      #pragma unroll 1
      for (int kw = 0; kw < NW; ++kw) {
        const int kc = (kw << 1) ^ sw_mask;
        const rdna35_i32x2 vg = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sWg[wn * 16 + rl][kc]);
        const rdna35_i32x2 vu = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sWu[wn * 16 + rl][kc]);
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          if (mi == 0 || rem > mi * 32) {
            const rdna35_i32x2 vb = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sX[(mi * 2 + wm) * 16 + rl][kc]);
            ig[mi] = rdna35_wmma_iu4(vg, vb, ig[mi]);
            iu[mi] = rdna35_wmma_iu4(vu, vb, iu[mi]);
          }
        }
      }
      if (t + 1 < kb_tot) { __syncthreads(); unpack_and_store(pf); __syncthreads(); }
    }
    __syncthreads();

    const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
      if (mi * 32 >= rem) break;
      if (mi > 0) __syncthreads();
      const int t_loc = (mi * 2 + wm) * 16 + rl;
      const bool t_ok = (t_loc < rem);
      const float sx = t_ok ? sSx[t_loc] : 0.0f;
      float gv[8], uv[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = wn * 16 + j * 2 + par;
        gv[j] = t_ok ? (static_cast<float>(ig[mi][j]) * (sx * sSwg[col])) : 0.0f;
        uv[j] = t_ok ? (static_cast<float>(iu[mi][j]) * (sx * sSwu[col])) : 0.0f;
      }
      eval4_silu_flat_l1_nofb(is_neutr, &gv[0], silu_r, tbl, &ex, &tl);
      eval4_silu_flat_l1_nofb(is_neutr, &gv[4], silu_r, tbl, &ex, &tl);
      if constexpr (ACT_I8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = wn * 16 + j * 2 + par;
          smem.epi.o.sOutF[wm * 16 + rl][col] = t_ok ? (gv[j] * uv[j]) : 0.0f;
        }
      } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = wn * 16 + j * 2 + par;
          const float val = t_ok ? (gv[j] * uv[j]) : 0.0f;
          smem.epi.o.sOutH[wm * 16 + rl][col] = static_cast<_Float16>(fminf(fmaxf(val, -65000.0f), 65000.0f));
        }
      }
      __syncthreads();
      const int r_loc = tid >> 3, c8 = (tid & 7) << 3;
      const int tl_row = mi * 32 + r_loc, gr = r0 + c8;
      if constexpr (ACT_I8) {
        const float4 v0 = *reinterpret_cast<const float4*>(&smem.epi.o.sOutF[r_loc][c8]);
        const float4 v1 = *reinterpret_cast<const float4*>(&smem.epi.o.sOutF[r_loc][c8 + 4]);
        float am = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                         fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        am = fmaxf(am, __shfl_xor(am, 4, 8));
        am = fmaxf(am, __shfl_xor(am, 2, 8));
        am = fmaxf(am, __shfl_xor(am, 1, 8));
        if (tl_row < rem) {
          const float sc = fmaxf(am * (1.0f / 127.0f), 1e-8f);
          const float isc = 1.0f / sc;
          const uint32_t q0 = (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v0.x * isc)))) & 0xFFu) |
                              ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v0.y * isc)))) & 0xFFu) << 8) |
                              ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v0.z * isc)))) & 0xFFu) << 16) |
                              ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v0.w * isc)))) & 0xFFu) << 24);
          const uint32_t q1 = (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v1.x * isc)))) & 0xFFu) |
                              ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v1.y * isc)))) & 0xFFu) << 8) |
                              ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v1.z * isc)))) & 0xFFu) << 16) |
                              ((static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v1.w * isc)))) & 0xFFu) << 24);
          int8_t* dst_i8 = reinterpret_cast<int8_t*>(act_h);
          *reinterpret_cast<uint2*>(dst_i8 + static_cast<size_t>(off + base + tl_row) * inter + gr) = make_uint2(q0, q1);
          if ((tid & 7) == 0) {
            act_i8_s[static_cast<size_t>(off + base + tl_row) * (inter >> 6) + (r0 >> 6)] = static_cast<_Float16>(sc);
          }
        }
      } else {
        if (tl_row < rem && gr + 7 < inter) {
          *reinterpret_cast<uint4*>(act_h + static_cast<size_t>(off + base + tl_row) * inter + gr) =
              *reinterpret_cast<const uint4*>(&smem.epi.o.sOutH[r_loc][c8]);
        }
      }
    }
    if (base + BM < cnt) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// =============================================================================
// Fused Direct W3 -> 4-Tier Bitwise IU4 MoE FC2 (Down Proj, BN=128, RM=6, 0 spills!)
// Drop-in compatible with XN_I4 (OUT_I4), OUT_I8, and OUT_F16 combine epilogues!
// =============================================================================
template <bool OUT_F16 = true, bool OUT_I8 = false, bool OUT_I4 = false, int RM = 6, bool TIER3 = false>
__global__ __launch_bounds__(256, 2)
void k_rdna35_moe_dn_w3_iu4_allk(
    const uint32_t* __restrict__ planes2,
    const uint8_t*  __restrict__ scales2,
    const float*    __restrict__ row_scale2,
    const int32_t*  __restrict__ d_n_unique,
    const int32_t*  __restrict__ grp_eid,
    const int32_t*  __restrict__ grp_off,
    const int32_t*  __restrict__ grp_cnt,
    const int32_t*  __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const uint32_t* __restrict__ act_q,
    const _Float16* __restrict__ act_s,
    float*          __restrict__ moe_down_tmp,
    _Float16*       __restrict__ moe_down_i8_s = nullptr,
    float s0_codebook = 0.475074f) {
  const int g = static_cast<int>(blockIdx.y);
  if (g >= *d_n_unique) return;
  const int nb_blk = static_cast<int>(blockIdx.x);
  const int r0 = nb_blk * 128;
  if (r0 >= hidden) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0) return;

  constexpr int BN = 128, BM = RM * 32;
  constexpr int K_U4 = 4, K_STR = 16, NW = 8;
  constexpr int NX = (BM * K_U4 + 255) >> 8;

  __shared__ __align__(16) union {
    struct {
      uint32_t sW[BN][K_STR];
      uint32_t sA[BM][K_STR];
    } mma;
    struct {
      union {
        _Float16 sOutH[32][136];
        int8_t   sOutI8[32][136];
        struct {
          uint8_t  sOutI4[BM][64];
          _Float16 sSc4[BM][4];
        } i4;
        float    sOutF[16][132];
      } o;
    } epi;
  } smem;
  __shared__ int32_t s_em[BM];
  __shared__ float   sSw[BN];
  __shared__ uint8_t sScMax[BN];

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1, wm = wid & 1, rl = lane & 15, par = lane >> 4;
  const int off = grp_off[g], eid = grp_eid[g];
  const int nb_per_exp = hidden >> 5;
  const int kb_tot = inter >> 7;
  const int nb0 = nb_blk * 4;
  const size_t exp_tile_base = (static_cast<size_t>(eid) * nb_per_exp + static_cast<size_t>(nb0)) * kb_tot;
  const float* exp_rs = row_scale2 + static_cast<size_t>(eid) * hidden + r0;

  // Step 0 (ONCE per CTA): per-row max E4M3 scale byte (coalesced uint2!) + combined output row scale
  {
    const int r = tid >> 1, l2 = tid & 1;
    const int loc_nb = r >> 5, r32 = r & 31;
    const int sc_base8 = ((r32 & 7) >> 1) * 32 + (r32 >> 3) * 8;
    const uint32_t sc_perm = (r32 & 1) ? 0x07050301u : 0x06040200u;
    uint32_t mx = 0u;
    const size_t tb = exp_tile_base + static_cast<size_t>(loc_nb) * kb_tot;
    for (int kb = l2; kb < kb_tot; kb += 2) {
      const uint2 s2 = *reinterpret_cast<const uint2*>(scales2 + (tb + kb) * 128ULL + sc_base8);
      const uint32_t s4 = __builtin_amdgcn_perm(s2.y, s2.x, sc_perm) & 0x7F7F7F7Fu;
      const uint32_t m0 = max(s4 & 0xFFu, (s4 >> 8) & 0xFFu);
      const uint32_t m1 = max((s4 >> 16) & 0xFFu, s4 >> 24);
      mx = max(mx, max(m0, m1));
    }
    mx = max(mx, __shfl_xor(mx, 1, 32));
    if (l2 == 0) {
      sScMax[r] = static_cast<uint8_t>(mx);
      const uint32_t sref = (TIER3 && mx > 2u) ? (mx - 2u) : mx;
      sSw[r] = w3_hip_e4m3_pos_f32_exact(static_cast<uint8_t>(sref)) * s0_codebook * exp_rs[r];
    }
  }
  __syncthreads();

  const int u_nb_off = wid >> 2, u_n8 = wid & 3, u_r8 = lane >> 2, u_tin = lane & 3;
  const int pl_off0 = (((u_n8 * 3 + 0) >> 2) * 32 + lane) * 4 + ((u_n8 * 3 + 0) & 3);
  const int pl_off1 = (((u_n8 * 3 + 1) >> 2) * 32 + lane) * 4 + ((u_n8 * 3 + 1) & 3);
  const int pl_off2 = (((u_n8 * 3 + 2) >> 2) * 32 + lane) * 4 + ((u_n8 * 3 + 2) & 3);
  const int sc_base8_l = (u_r8 >> 1) * 32 + u_n8 * 8;
  const uint32_t sc_perm_l = (u_r8 & 1) ? 0x07050301u : 0x06040200u;
  const int k_u4_a = inter >> 5;
  const uint4* A4 = reinterpret_cast<const uint4*>(act_q);
  const int sw_mask = ((rl & 3) << 2) ^ ((rl & 4) >> 1);
  const int row_base = u_nb_off * 32 + u_n8 * 8 + u_r8;
  const uint32_t scmx0 = sScMax[row_base];
  const uint32_t scmx1 = sScMax[row_base + 64];

  struct PF { uint32_t p0[2], p1[2], p2[2], sc4[2]; uint4 va[NX]; };

  #pragma unroll 1
  for (int base = 0; base < cnt; base += BM) {
    const int rem = min(BM, cnt - base);
    if (tid < rem) s_em[tid] = sorted_entry[off + base + tid];
    __syncthreads();

    rdna35_i32x8 ic0[RM], ic1[RM];
    #pragma unroll
    for (int mi = 0; mi < RM; ++mi) { ic0[mi] = {}; ic1[mi] = {}; }

    auto prefetch_tile = [&](int t, PF& pf) {
      #pragma unroll
      for (int rep = 0; rep < 2; ++rep) {
        const size_t tidx = exp_tile_base + static_cast<size_t>(rep * 2 + u_nb_off) * kb_tot + t;
        const uint32_t* pb = planes2 + tidx * 384ULL;
        pf.p0[rep] = pb[pl_off0]; pf.p1[rep] = pb[pl_off1]; pf.p2[rep] = pb[pl_off2];
        const uint2 s2 = *reinterpret_cast<const uint2*>(scales2 + tidx * 128ULL + sc_base8_l);
        pf.sc4[rep] = __builtin_amdgcn_perm(s2.y, s2.x, sc_perm_l) & 0x7F7F7F7Fu;
      }
      const int ku4 = t << 2;
      #pragma unroll
      for (int i = 0; i < NX; ++i) {
        const int idx = tid + i * 256;
        if (idx < BM * K_U4) {
          const int r = idx >> 2, c4 = idx & 3;
          pf.va[i] = (r < rem) ? A4[static_cast<size_t>(off + base + r) * k_u4_a + ku4 + c4] : make_uint4(0u, 0u, 0u, 0u);
        }
      }
    };

    auto unpack_and_store = [&](const PF& pf) {
      #pragma unroll
      for (int rep = 0; rep < 2; ++rep) {
        const int wr = rep * 64 + row_base;
        w3_hip_unpack_4kg_store<TIER3>(
            pf.p0[rep], pf.p1[rep], pf.p2[rep], pf.sc4[rep],
            (rep == 0) ? scmx0 : scmx1, smem.mma.sW[wr], wr, u_tin);
      }
      #pragma unroll
      for (int i = 0; i < NX; ++i) {
        const int idx = tid + i * 256;
        if (idx < BM * K_U4) {
          const int r = idx >> 2, c4 = idx & 3, col = (c4 ^ (r & 3)) << 2;
          uint4 x = pf.va[i];
          if (r & 4) { const uint32_t a = x.x, b = x.y; x.x = x.z; x.y = x.w; x.z = a; x.w = b; }
          *reinterpret_cast<uint4*>(&smem.mma.sA[r][col]) = x;
        }
      }
    };

    PF pf;
    prefetch_tile(0, pf);
    unpack_and_store(pf);
    __syncthreads();

    #pragma unroll 1
    for (int t = 0; t < kb_tot; ++t) {
      if (t + 1 < kb_tot) prefetch_tile(t + 1, pf);
      #pragma unroll 1
      for (int kw = 0; kw < NW; ++kw) {
        const int kc = (kw << 1) ^ sw_mask;
        const rdna35_i32x2 va0 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 2 + 0) * 16 + rl][kc]);
        const rdna35_i32x2 va1 = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sW[(wn * 2 + 1) * 16 + rl][kc]);
        #pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
          if (mi == 0 || rem > mi * 32) {
            const rdna35_i32x2 vb = *reinterpret_cast<const rdna35_i32x2*>(&smem.mma.sA[(mi * 2 + wm) * 16 + rl][kc]);
            ic0[mi] = rdna35_wmma_iu4(va0, vb, ic0[mi]);
            ic1[mi] = rdna35_wmma_iu4(va1, vb, ic1[mi]);
          }
        }
      }
      if (t + 1 < kb_tot) { __syncthreads(); unpack_and_store(pf); __syncthreads(); }
    }
    __syncthreads();

    if constexpr (OUT_I4) {
      #pragma unroll
      for (int mi = 0; mi < RM; ++mi) {
        if (mi * 32 < rem) {
          const int tl_l = (mi * 2 + wm) * 16 + rl;
          const float sa = (tl_l < rem) ? static_cast<float>(act_s[off + base + tl_l]) : 0.0f;
          float v0[8], v1[8], am = 0.0f;
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int col0 = (wn * 2 + 0) * 16 + j * 2 + par;
            const int col1 = (wn * 2 + 1) * 16 + j * 2 + par;
            v0[j] = static_cast<float>(ic0[mi][j]) * (sSw[col0] * sa);
            v1[j] = static_cast<float>(ic1[mi][j]) * (sSw[col1] * sa);
            am = fmaxf(am, fmaxf(fabsf(v0[j]), fabsf(v1[j])));
          }
          am = fmaxf(am, __shfl_xor(am, 16, 32));
          const float sc4 = fmaxf(am * (1.0f / 7.0f), 1e-8f);
          const float isc4 = 1.0f / sc4;
          uint32_t e0l = 0u, e0h = 0u, e1l = 0u, e1h = 0u;
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            e0l |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v0[j    ] * isc4, -7.0f), 7.0f))) & 0xFu) << (j * 8);
            e0h |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v0[j + 4] * isc4, -7.0f), 7.0f))) & 0xFu) << (j * 8);
            e1l |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v1[j    ] * isc4, -7.0f), 7.0f))) & 0xFu) << (j * 8);
            e1h |= (static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(v1[j + 4] * isc4, -7.0f), 7.0f))) & 0xFu) << (j * 8);
          }
          const uint32_t w0 = e0l | (__shfl_xor(e0l, 16, 32) << 4);
          const uint32_t w1 = e0h | (__shfl_xor(e0h, 16, 32) << 4);
          const uint32_t w2 = e1l | (__shfl_xor(e1l, 16, 32) << 4);
          const uint32_t w3 = e1h | (__shfl_xor(e1h, 16, 32) << 4);
          if (par == 0 && tl_l < rem) {
            *reinterpret_cast<uint4*>(&smem.epi.o.i4.sOutI4[tl_l][wn * 16]) = make_uint4(w0, w1, w2, w3);
            smem.epi.o.i4.sSc4[tl_l][wn] = static_cast<_Float16>(sc4);
          }
        }
      }
      __syncthreads();
      #pragma unroll 1
      for (int idx = tid; idx < rem * 4; idx += 256) {
        const int r_loc = idx >> 2, c16 = (idx & 3) << 4;
        const int gr2 = (r0 >> 1) + c16;
        if (gr2 + 15 < (hidden >> 1)) {
          *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(moe_down_tmp) + static_cast<size_t>(s_em[r_loc]) * (hidden >> 1) + gr2) =
              *reinterpret_cast<const uint4*>(&smem.epi.o.i4.sOutI4[r_loc][c16]);
        }
      }
      if (tid < rem) {
        const size_t sc_idx = static_cast<size_t>(s_em[tid]) * (hidden >> 5) + (r0 >> 5);
        *reinterpret_cast<uint2*>(moe_down_i8_s + sc_idx) = *reinterpret_cast<const uint2*>(&smem.epi.o.i4.sSc4[tid][0]);
      }
    } else {
      auto emit_mi = [&](int mi, rdna35_i32x8 c0, rdna35_i32x8 c1) {
        if (mi * 32 >= rem) return;
        const int tl_l = (mi * 2 + wm) * 16 + rl;
        const float sa = (tl_l < rem) ? static_cast<float>(act_s[off + base + tl_l]) : 0.0f;
        if constexpr (OUT_I8) {
          if (mi > 0) __syncthreads();
          float v0[8], v1[8], am = 0.0f;
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int col0 = (wn * 2 + 0) * 16 + j * 2 + par;
            const int col1 = (wn * 2 + 1) * 16 + j * 2 + par;
            v0[j] = static_cast<float>(c0[j]) * (sSw[col0] * sa);
            v1[j] = static_cast<float>(c1[j]) * (sSw[col1] * sa);
            am = fmaxf(am, fmaxf(fabsf(v0[j]), fabsf(v1[j])));
          }
          am = fmaxf(am, __shfl_xor(am, 16, 32));
          const float sc8 = fmaxf(am * (1.0f / 127.0f), 1e-8f);
          const float isc8 = 1.0f / sc8;
          if (par == 0 && tl_l < rem && (r0 + (wn << 5)) < hidden) {
            moe_down_i8_s[static_cast<size_t>(s_em[tl_l]) * (hidden >> 5) + (r0 >> 5) + wn] = static_cast<_Float16>(sc8);
          }
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int col0 = (wn * 2 + 0) * 16 + j * 2 + par;
            const int col1 = (wn * 2 + 1) * 16 + j * 2 + par;
            smem.epi.o.sOutI8[wm * 16 + rl][col0] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v0[j] * isc8, -127.0f), 127.0f)));
            smem.epi.o.sOutI8[wm * 16 + rl][col1] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v1[j] * isc8, -127.0f), 127.0f)));
          }
          __syncthreads();
          const int r_loc = tid >> 3, c16 = (tid & 7) << 4;
          const int tl_row = mi * 32 + r_loc, gr = r0 + c16;
          if (tl_row < rem && gr + 15 < hidden) {
            *reinterpret_cast<uint4*>(reinterpret_cast<int8_t*>(moe_down_tmp) + static_cast<size_t>(s_em[tl_row]) * hidden + gr) =
                *reinterpret_cast<const uint4*>(&smem.epi.o.sOutI8[r_loc][c16]);
          }
        } else if constexpr (OUT_F16) {
          if (mi > 0) __syncthreads();
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int col0 = (wn * 2 + 0) * 16 + j * 2 + par;
            const int col1 = (wn * 2 + 1) * 16 + j * 2 + par;
            const float v0 = static_cast<float>(c0[j]) * (sSw[col0] * sa);
            const float v1 = static_cast<float>(c1[j]) * (sSw[col1] * sa);
            smem.epi.o.sOutH[wm * 16 + rl][col0] = static_cast<_Float16>(fminf(fmaxf(v0, -65000.0f), 65000.0f));
            smem.epi.o.sOutH[wm * 16 + rl][col1] = static_cast<_Float16>(fminf(fmaxf(v1, -65000.0f), 65000.0f));
          }
          __syncthreads();
          const int r_loc = tid >> 3, c16 = (tid & 7) << 4;
          const int tl_row = mi * 32 + r_loc, gr = r0 + c16;
          if (tl_row < rem && gr + 15 < hidden) {
            _Float16* dst = reinterpret_cast<_Float16*>(moe_down_tmp) + static_cast<size_t>(s_em[tl_row]) * hidden + gr;
            *reinterpret_cast<uint4*>(dst + 0) = *reinterpret_cast<const uint4*>(&smem.epi.o.sOutH[r_loc][c16 + 0]);
            *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(&smem.epi.o.sOutH[r_loc][c16 + 8]);
          }
        }
      };
      #pragma unroll
      for (int mi = 0; mi < RM; ++mi) emit_mi(mi, ic0[mi], ic1[mi]);
    }
    if (base + BM < cnt) __syncthreads();
  }
}

// =============================================================================
// Strix Halo V14.8: Native RDNA 3.5 FP16 / BF16 WMMA 128x128 GEMM (0 spills, 0 rocBLAS!)
// Eliminates the +325 ms rocBLAS cold-N penalty on arbitrary prompt lengths (e.g., MTP kv_cnt = M-1)!
// Computes Y_f32[M, N] = scale * (X_16[M, K] @ W_16[N, K]^T), K % 32 == 0, N % 128 == 0.
// =============================================================================
template <bool IS_FP16 = false>
__global__ __launch_bounds__(256, 2)
void k_rdna35_gemm_f16bf16_wmma_128x128(
    const uint16_t* __restrict__ W_16,
    const uint16_t* __restrict__ X_16,
    float*          __restrict__ Y_f32,
    int32_t M, int32_t N, int32_t K,
    float scale) {
  using bf16x16_v = short __attribute__((ext_vector_type(16)));
  using f16x16_v  = _Float16 __attribute__((ext_vector_type(16)));
  constexpr int BN = 128, BM = 128, K_TILE = 32;
  __shared__ __align__(16) union {
    struct {
      uint16_t sW[BN][K_TILE + 8]; // 10,240 B
      uint16_t sX[BM][K_TILE + 8]; // 10,240 B -> 20,480 B (2-3 WGs/CU!)
    } mma;
    float sOut[32][132];           // 16,896 B (coalesced float4 store!)
  } u;

  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  const int wn = wid >> 1;         // 0..3 -> 4 * 32 = 128 N cols (2x16 per warp)
  const int wm = wid & 1;          // 0..1 -> 2 * 64 = 128 M rows (4x16 per warp)
  const int rl = lane & 15, par = lane >> 4;
  const int n0 = static_cast<int>(blockIdx.x) * BN;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int ntiles = K >> 5;

  auto load_tile = [&](int t, uint4& wv0, uint4& wv1, uint4& xv0, uint4& xv1) {
    const int k0 = t << 5;
    {
      const int r = tid >> 2, c8 = (tid & 3) << 3, gn = n0 + r;
      wv0 = (gn < N) ? *reinterpret_cast<const uint4*>(W_16 + static_cast<size_t>(gn) * K + k0 + c8)
                     : make_uint4(0u, 0u, 0u, 0u);
    }
    {
      const int idx = tid + 256, r = idx >> 2, c8 = (idx & 3) << 3, gn = n0 + r;
      wv1 = (gn < N) ? *reinterpret_cast<const uint4*>(W_16 + static_cast<size_t>(gn) * K + k0 + c8)
                     : make_uint4(0u, 0u, 0u, 0u);
    }
    {
      const int r = tid >> 2, c8 = (tid & 3) << 3, gm = m0 + r;
      xv0 = (gm < M) ? *reinterpret_cast<const uint4*>(X_16 + static_cast<size_t>(gm) * K + k0 + c8)
                     : make_uint4(0u, 0u, 0u, 0u);
    }
    {
      const int idx = tid + 256, r = idx >> 2, c8 = (idx & 3) << 3, gm = m0 + r;
      xv1 = (gm < M) ? *reinterpret_cast<const uint4*>(X_16 + static_cast<size_t>(gm) * K + k0 + c8)
                     : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  auto store_tile = [&](uint4 wv0, uint4 wv1, uint4 xv0, uint4 xv1) {
    { const int r = tid >> 2, c8 = (tid & 3) << 3; *reinterpret_cast<uint4*>(&u.mma.sW[r][c8]) = wv0; }
    { const int idx = tid + 256, r = idx >> 2, c8 = (idx & 3) << 3; *reinterpret_cast<uint4*>(&u.mma.sW[r][c8]) = wv1; }
    { const int r = tid >> 2, c8 = (tid & 3) << 3; *reinterpret_cast<uint4*>(&u.mma.sX[r][c8]) = xv0; }
    { const int idx = tid + 256, r = idx >> 2, c8 = (idx & 3) << 3; *reinterpret_cast<uint4*>(&u.mma.sX[r][c8]) = xv1; }
  };

  rdna35_f32x8 c0[4], c1[4];
  #pragma unroll
  for (int mi = 0; mi < 4; ++mi) { c0[mi] = {}; c1[mi] = {}; }

  if (ntiles > 0) {
    uint4 wv0, wv1, xv0, xv1;
    load_tile(0, wv0, wv1, xv0, xv1);
    store_tile(wv0, wv1, xv0, xv1);
    __syncthreads();
    #pragma unroll 1
    for (int t = 0; t < ntiles; ++t) {
      if (t + 1 < ntiles) load_tile(t + 1, wv0, wv1, xv0, xv1);
      #pragma unroll
      for (int kk = 0; kk < K_TILE; kk += 16) {
        if constexpr (IS_FP16) {
          const f16x16_v va0 = *reinterpret_cast<const f16x16_v*>(&u.mma.sW[(wn * 2 + 0) * 16 + rl][kk]);
          const f16x16_v va1 = *reinterpret_cast<const f16x16_v*>(&u.mma.sW[(wn * 2 + 1) * 16 + rl][kk]);
          #pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            const f16x16_v vb = *reinterpret_cast<const f16x16_v*>(&u.mma.sX[(mi * 2 + wm) * 16 + rl][kk]);
#if defined(__HIP_DEVICE_COMPILE__)
            c0[mi] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va0, vb, c0[mi]);
            c1[mi] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va1, vb, c1[mi]);
#else
            (void)va0; (void)va1; (void)vb;
#endif
          }
        } else {
          const bf16x16_v va0 = *reinterpret_cast<const bf16x16_v*>(&u.mma.sW[(wn * 2 + 0) * 16 + rl][kk]);
          const bf16x16_v va1 = *reinterpret_cast<const bf16x16_v*>(&u.mma.sW[(wn * 2 + 1) * 16 + rl][kk]);
          #pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            const bf16x16_v vb = *reinterpret_cast<const bf16x16_v*>(&u.mma.sX[(mi * 2 + wm) * 16 + rl][kk]);
#if defined(__HIP_DEVICE_COMPILE__)
            c0[mi] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb, c0[mi]);
            c1[mi] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb, c1[mi]);
#else
            (void)va0; (void)va1; (void)vb;
#endif
          }
        }
      }
      if (t + 1 < ntiles) {
        __syncthreads();
        store_tile(wv0, wv1, xv0, xv1);
        __syncthreads();
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi > 0) __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col0 = (wn * 2 + 0) * 16 + j * 2 + par;
      const int col1 = (wn * 2 + 1) * 16 + j * 2 + par;
      u.sOut[wm * 16 + rl][col0] = c0[mi][j] * scale;
      u.sOut[wm * 16 + rl][col1] = c1[mi][j] * scale;
    }
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 256;   // 0..1023 -> 32 rows x 32 float4 (128 cols)
      const int r_loc = idx >> 5, c4 = (idx & 31) << 2;
      const int gm = m0 + mi * 32 + r_loc;
      if (gm < M && n0 + c4 + 3 < N) {
        *reinterpret_cast<float4*>(Y_f32 + static_cast<size_t>(gm) * N + n0 + c4) =
            *reinterpret_cast<const float4*>(&u.sOut[r_loc][c4]);
      }
    }
  }
}

#include "strata_rdna35_v15_kernels.cuh"

#endif  // STRATA_HIP_AMD
