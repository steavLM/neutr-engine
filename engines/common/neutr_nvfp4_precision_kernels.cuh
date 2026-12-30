// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// neutr_nvfp4_precision_kernels.cuh — Desktop Blackwell (sm_120a / sm_121a)
// Pure-Inference NVFP4 Precision Recovery CUDA Kernels (Zero-Spill, Header-Only)
// =============================================================================
// Implements three warp-efficient CUDA kernel families with bit-exact host
// reference parity (`neutr_nvfp4_precision.hpp`), zero constant-memory init
// boilerplate, and 0 B PTX register/local spills:
//   (a) ResServe (arXiv:2611.08713):
//       - `resserve_fused_quantize_base_residue_kernel` (Algorithm 1 pack8
//         in-register base + residue NVFP4 quantization)
//       - `resserve_fused_quantize_per_row_kernel` (CUDA-Graph-safe single-pass
//         per-row alpha + base/residue pack8 quantizer, zero host sync)
//       - `resserve_compensated_gemv_kernel` (planar NVFP4 M-Ext single-pass
//         weight read + on-chip FP32 Fold accumulation)
//       - `resserve_compensated_gemv_ggml_nvfp4_kernel` (direct raw GGML_NVFP4
//         row-stride M-Ext decode GEMV for zero-conversion live engine wiring)
//   (b) FlipQuant (arXiv:2611.18769):
//       - `flipquant_mixfp4_tile16x64_gemm_kernel` (per-16x64/8x64 tile E2M1 /
//         E0M3 GEMM reading per-block bit-7 UE4M3 tags on both X and W)
//   (c) SpliceGEMM (arXiv:2611.04887):
//       - `splice_gemm_kernel` (masked-bulk NVFP4 + decoupled unscaled BF16
//         hot-channel fused epilogue)
// =============================================================================
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "strata_arch_macros.h"

#if defined(__CUDACC__) && !STRATA_IS_HIP_AMD_ENABLED

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace neutr {
namespace nvfp4 {
namespace cuda {

static constexpr float kUE4M3Max = 448.0f;
static constexpr float kTensorScaleDenom = 6.0f * 448.0f;  // 2688.0f
static constexpr int   kGemvWarpsPerBlock = 4;
static constexpr int   kFqWarpsPerCta     = 4;  // 4 warps x 16 rows = 64 output rows/CTA
static constexpr int   kFqTileM           = 8;

__host__ __device__ __forceinline__ int pad_k16(int K) noexcept {
  return ((K + 15) / 16) * 16;
}

__host__ __device__ __forceinline__ bool hd_isnan(float x) noexcept {
#if defined(__CUDA_ARCH__)
  return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u;
#else
  uint32_t bits = 0u;
  std::memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7FFFFFFFu) > 0x7F800000u;
#endif
}

__host__ __device__ __forceinline__ bool hd_isfinite(float x) noexcept {
#if defined(__CUDA_ARCH__)
  return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
#else
  uint32_t bits = 0u;
  std::memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7F800000u) != 0x7F800000u;
#endif
}

// Register-only bit-exact UE4M3 decode (ignores bit-7 FlipQuant tag; zero LUT/cmem init).
__host__ __device__ __forceinline__ float hd_ue4m3_to_float(uint8_t byte_with_tag) noexcept {
  const uint32_t code = static_cast<uint32_t>(byte_with_tag & 0x7Fu);
  if (code >= 127u) return kUE4M3Max;
  const uint32_t e = (code >> 3) & 0xFu;
  const uint32_t m = code & 0x7u;
  if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
  const uint32_t fp32_bits = ((e + 120u) << 23) | (m << 20);
#if defined(__CUDA_ARCH__)
  return __uint_as_float(fp32_bits);
#else
  float out = 0.0f;
  std::memcpy(&out, &fp32_bits, sizeof(out));
  return out;
#endif
}

// Register-only bit-exact E2M1 decode (zero local-memory table, guaranteed 0 B local spill).
__host__ __device__ __forceinline__ float hd_e2m1_to_float(uint32_t code4) noexcept {
  const uint32_t m = code4 & 7u;
  const float mag = (m <= 4u)
                        ? (0.5f * static_cast<float>(m))
                        : ((m == 7u) ? 6.0f : static_cast<float>(m - 2u));
  return (code4 & 8u) ? -mag : mag;
}

// Register-only bit-exact E0M3 uniform decode {0..7}.
__host__ __device__ __forceinline__ float hd_e0m3_to_float(uint32_t code4) noexcept {
  const float mag = static_cast<float>(code4 & 7u);
  return (code4 & 8u) ? -mag : mag;
}

// Bit-exact tie-to-even UE4M3 encode (7-step register binary search, zero cmem/lmem).
__host__ __device__ __forceinline__ uint8_t hd_float_to_ue4m3(
    float v, bool clamp_min_subnormal = false) noexcept {
  if (!(v > 0.0f)) return clamp_min_subnormal ? 1u : 0u;
  if (v >= kUE4M3Max) return 126u;
  if (clamp_min_subnormal && v <= (1.0f / 512.0f)) return 1u;
  int lo = 0;
  int hi = 126;
#pragma unroll
  for (int it = 0; it < 7; ++it) {
    if (lo + 1 < hi) {
      const int mid = (lo + hi) >> 1;
      if (hd_ue4m3_to_float(static_cast<uint8_t>(mid)) <= v) lo = mid;
      else hi = mid;
    }
  }
  const float d_lo = v - hd_ue4m3_to_float(static_cast<uint8_t>(lo));
  const float d_hi = hd_ue4m3_to_float(static_cast<uint8_t>(hi)) - v;
  int best = (d_hi < d_lo || (d_hi == d_lo && (lo & 1))) ? hi : lo;
  if (clamp_min_subnormal && best == 0) best = 1;
  return static_cast<uint8_t>(best);
}

__host__ __device__ __forceinline__ uint8_t hd_float_to_e2m1(float x) noexcept {
  if (hd_isnan(x)) return 0u;  // NaN -> +0
  const uint8_t sign = (x < 0.0f) ? 0x8u : 0x0u;
  const float a = fabsf(x);
  uint8_t mag = 0;
  if (a <= 0.25f)      mag = 0u;
  else if (a < 0.75f)  mag = 1u;
  else if (a <= 1.25f) mag = 2u;
  else if (a < 1.75f)  mag = 3u;
  else if (a <= 2.50f) mag = 4u;
  else if (a < 3.50f)  mag = 5u;
  else if (a <= 5.00f) mag = 6u;
  else                 mag = 7u;
  return (mag == 0u) ? 0u : static_cast<uint8_t>(sign | mag);
}

__host__ __device__ __forceinline__ uint8_t hd_float_to_e0m3(float x) noexcept {
  if (hd_isnan(x)) return 0u;  // NaN -> +0
  const uint8_t sign = (x < 0.0f) ? 0x8u : 0x0u;
  const float a = fabsf(x);
  uint8_t mag = 0;
  if (a <= 0.5f)      mag = 0u;
  else if (a < 1.5f)  mag = 1u;
  else if (a <= 2.5f) mag = 2u;
  else if (a < 3.5f)  mag = 3u;
  else if (a <= 4.5f) mag = 4u;
  else if (a < 5.5f)  mag = 5u;
  else if (a <= 6.5f) mag = 6u;
  else                mag = 7u;
  return (mag == 0u) ? 0u : static_cast<uint8_t>(sign | mag);
}

#ifdef NEUTR_NVFP4_PRECISION_STANDALONE_KERNELS
// ============================================================================
// KERNEL 0: Plain NVFP4 W4A4 E2M1 GEMV / Small-M GEMM
// ============================================================================
static __global__ __launch_bounds__(128, 4)
void plain_nvfp4_gemv_kernel(
    const uint8_t* __restrict__ X_codes,   // [M, padded_K/2] (8-byte row stride)
    const uint8_t* __restrict__ X_scales,  // [M, padded_K/16]
    const uint8_t* __restrict__ W_codes,   // [N, padded_K/2] (8-byte row stride)
    const uint8_t* __restrict__ W_scales,  // [N, padded_K/16]
    float* __restrict__ Y,                 // [M, N]
    int M, int N, int K,
    float alpha_xw) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * kGemvWarpsPerBlock + warp_id;
  const int m = blockIdx.y;
  if (n >= N || m >= M) return;

  const int padded_K = pad_k16(K);
  const int num_blocks = padded_K >> 4;
  const size_t row_code_bytes = static_cast<size_t>(padded_K >> 1);
  const uint64_t* x_row64 = reinterpret_cast<const uint64_t*>(X_codes + static_cast<size_t>(m) * row_code_bytes);
  const uint64_t* w_row64 = reinterpret_cast<const uint64_t*>(W_codes + static_cast<size_t>(n) * row_code_bytes);
  const uint8_t* x_sf = X_scales + static_cast<size_t>(m) * num_blocks;
  const uint8_t* w_sf = W_scales + static_cast<size_t>(n) * num_blocks;

  float acc = 0.0f;
  for (int b = lane; b < num_blocks; b += 32) {
    const float sx = hd_ue4m3_to_float(x_sf[b]);
    const float sw = hd_ue4m3_to_float(w_sf[b]);
    const float s = sx * sw;
    if (s == 0.0f) continue;
    const uint64_t xw = x_row64[b];
    const uint64_t ww = w_row64[b];
    float dot16 = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const uint32_t xc = static_cast<uint32_t>((xw >> (i * 4)) & 0xFull);
      const uint32_t wc = static_cast<uint32_t>((ww >> (i * 4)) & 0xFull);
      dot16 = fmaf(hd_e2m1_to_float(xc), hd_e2m1_to_float(wc), dot16);
    }
    acc = fmaf(s, dot16, acc);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
  }
  if (lane == 0) {
    Y[static_cast<size_t>(m) * N + n] = acc * alpha_xw;
  }
}

// ============================================================================
// KERNEL 1a & 1b: ResServe (arXiv:2611.08713) Fused Pack8 Base+Residue Quantizer
//                 + M-Ext Single-Pass Weight Read & On-Chip FP32 Fold GEMV
// ============================================================================
static __global__ __launch_bounds__(128, 4)
void resserve_fused_quantize_base_residue_kernel(
    const float* __restrict__ X,             // [M, K]
    uint8_t* __restrict__ X_base_codes,      // [M, padded_K/2]
    uint8_t* __restrict__ X_base_scales,     // [M, padded_K/16]
    uint8_t* __restrict__ X_res_codes,       // [M, padded_K/2]
    uint8_t* __restrict__ X_res_scales,      // [M, padded_K/16]
    int M, int K,
    float alpha_x) {
  // Exact ResServe Appendix B.2 Algorithm 1: 8 elements/thread, 2 adjacent lanes = 16-block.
  // Zero early returns before __shfl_xor_sync so all 32 warp lanes always participate.
  const int m = blockIdx.y;
  const int half_blk = blockIdx.x * blockDim.x + threadIdx.x;
  const int padded_K = pad_k16(K);
  const int num_blks = padded_K >> 4;
  const int num_half_blks = padded_K >> 3;
  const int blk = half_blk >> 1;
  const int lane = threadIdx.x & 31;
  const bool valid = (m < M) && (half_blk < num_half_blks);
  const int col0 = half_blk << 3;
  const size_t row_code_bytes = static_cast<size_t>(padded_K >> 1);

  float xf[8];
  float local_amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float v = 0.0f;
    if (valid && (col0 + i) < K) {
      const float raw = X[static_cast<size_t>(m) * K + col0 + i];
      v = hd_isnan(raw) ? 0.0f : raw;
    }
    xf[i] = v;
    local_amax = fmaxf(local_amax, fabsf(v));
  }
  const float peer_amax = __shfl_xor_sync(0xFFFFFFFFu, local_amax, 1);
  const float blk_amax = fmaxf(local_amax, peer_amax);

  const uint8_t sf_base = (valid && alpha_x > 0.0f) ? hd_float_to_ue4m3((blk_amax / 6.0f) / alpha_x) : 0u;
  if (valid && (lane & 1) == 0 && blk < num_blks) {
    X_base_scales[static_cast<size_t>(m) * num_blks + blk] = sf_base;
  }
  const float eff_s_base = alpha_x * hd_ue4m3_to_float(sf_base);
  const float inv_s_base = (eff_s_base > 0.0f) ? (1.0f / eff_s_base) : 0.0f;
  const bool use_inv_base = (eff_s_base > 0.0f) && hd_isfinite(inv_s_base);

  uint32_t packed_base = 0u;
  float r[8];
  float local_r_amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint8_t c4 = 0u;
    if (eff_s_base > 0.0f && xf[i] != 0.0f) {
      c4 = hd_float_to_e2m1(use_inv_base ? (xf[i] * inv_s_base) : (xf[i] / eff_s_base));
    }
    packed_base |= (static_cast<uint32_t>(c4) << (i * 4));
    const float x_hat = eff_s_base * hd_e2m1_to_float(c4);
    r[i] = (valid && (col0 + i) < K) ? (xf[i] - x_hat) : 0.0f;
    local_r_amax = fmaxf(local_r_amax, fabsf(r[i]));
  }
  if (valid && blk < num_blks) {
    reinterpret_cast<uint32_t*>(X_base_codes + static_cast<size_t>(m) * row_code_bytes)[half_blk] = packed_base;
  }

  const float peer_r_amax = __shfl_xor_sync(0xFFFFFFFFu, local_r_amax, 1);
  const float blk_r_amax = fmaxf(local_r_amax, peer_r_amax);
  const uint8_t sf_res = (valid && alpha_x > 0.0f) ? hd_float_to_ue4m3((blk_r_amax / 6.0f) / alpha_x) : 0u;
  if (valid && (lane & 1) == 0 && blk < num_blks) {
    X_res_scales[static_cast<size_t>(m) * num_blks + blk] = sf_res;
  }
  const float eff_s_res = alpha_x * hd_ue4m3_to_float(sf_res);
  const float inv_s_res = (eff_s_res > 0.0f) ? (1.0f / eff_s_res) : 0.0f;
  const bool use_inv_res = (eff_s_res > 0.0f) && hd_isfinite(inv_s_res);

  uint32_t packed_res = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint8_t rc4 = 0u;
    if (eff_s_res > 0.0f && r[i] != 0.0f) {
      rc4 = hd_float_to_e2m1(use_inv_res ? (r[i] * inv_s_res) : (r[i] / eff_s_res));
    }
    packed_res |= (static_cast<uint32_t>(rc4) << (i * 4));
  }
  if (valid && blk < num_blks) {
    reinterpret_cast<uint32_t*>(X_res_codes + static_cast<size_t>(m) * row_code_bytes)[half_blk] = packed_res;
  }
}
#endif  // NEUTR_NVFP4_PRECISION_STANDALONE_KERNELS

// CUDA-Graph-safe single-pass per-row ResServe quantizer (computes row alpha on GPU, zero host sync).
// Launch: grid(M), block(128).
static __global__ __launch_bounds__(128, 4)
void resserve_fused_quantize_per_row_kernel(
    const float* __restrict__ X,             // [M, K]
    uint8_t* __restrict__ X_base_codes,      // [M, padded_K/2]
    uint8_t* __restrict__ X_base_scales,     // [M, padded_K/16]
    uint8_t* __restrict__ X_res_codes,       // [M, padded_K/2]
    uint8_t* __restrict__ X_res_scales,      // [M, padded_K/16]
    float* __restrict__ X_row_alphas,        // [M]
    int M, int K) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp_id = tid >> 5;
  const float* x_row = X + static_cast<size_t>(m) * K;

  // Pass 1: row amax -> alpha_x = amax / 2688.0f
  float t_amax = 0.0f;
  for (int k = tid; k < K; k += 128) {
    const float raw = x_row[k];
    if (!hd_isnan(raw)) t_amax = fmaxf(t_amax, fabsf(raw));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    t_amax = fmaxf(t_amax, __shfl_xor_sync(0xFFFFFFFFu, t_amax, off));
  }
  __shared__ float s_wmax[4];
  if (lane == 0) s_wmax[warp_id] = t_amax;
  __syncthreads();
  float row_amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
  const float alpha_x = (row_amax > 0.0f) ? (row_amax / kTensorScaleDenom) : 1.0f;
  if (tid == 0) X_row_alphas[m] = alpha_x;

  // Pass 2: fused base + residue quantization (2 adjacent lanes per 16-block)
  const int padded_K = pad_k16(K);
  const int num_blks = padded_K >> 4;
  const int num_half_blks = padded_K >> 3;
  const size_t row_code_bytes = static_cast<size_t>(padded_K >> 1);
  uint32_t* xb_row32 = reinterpret_cast<uint32_t*>(X_base_codes + static_cast<size_t>(m) * row_code_bytes);
  uint32_t* xr_row32 = reinterpret_cast<uint32_t*>(X_res_codes  + static_cast<size_t>(m) * row_code_bytes);
  uint8_t*  xb_sf    = X_base_scales + static_cast<size_t>(m) * num_blks;
  uint8_t*  xr_sf    = X_res_scales  + static_cast<size_t>(m) * num_blks;

  const int total_iters = (num_half_blks + 127) >> 7;
  for (int it = 0; it < total_iters; ++it) {
    const int half_blk = it * 128 + tid;
    const int blk = half_blk >> 1;
    const bool valid = (half_blk < num_half_blks);
    const int col0 = half_blk << 3;

    float xf[8];
    float local_amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = 0.0f;
      if (valid && (col0 + i) < K) {
        const float raw = x_row[col0 + i];
        v = hd_isnan(raw) ? 0.0f : raw;
      }
      xf[i] = v;
      local_amax = fmaxf(local_amax, fabsf(v));
    }
    const float blk_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, 1));
    const uint8_t sf_base = (valid && alpha_x > 0.0f) ? hd_float_to_ue4m3((blk_amax / 6.0f) / alpha_x) : 0u;
    if (valid && (lane & 1) == 0 && blk < num_blks) xb_sf[blk] = sf_base;
    const float eff_s_base = alpha_x * hd_ue4m3_to_float(sf_base);
    const float inv_s_base = (eff_s_base > 0.0f) ? (1.0f / eff_s_base) : 0.0f;
    const bool use_inv_base = (eff_s_base > 0.0f) && hd_isfinite(inv_s_base);

    uint32_t packed_base = 0u;
    float r[8];
    float local_r_amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint8_t c4 = 0u;
      if (eff_s_base > 0.0f && xf[i] != 0.0f) {
        c4 = hd_float_to_e2m1(use_inv_base ? (xf[i] * inv_s_base) : (xf[i] / eff_s_base));
      }
      packed_base |= (static_cast<uint32_t>(c4) << (i * 4));
      r[i] = (valid && (col0 + i) < K) ? (xf[i] - eff_s_base * hd_e2m1_to_float(c4)) : 0.0f;
      local_r_amax = fmaxf(local_r_amax, fabsf(r[i]));
    }
    if (valid && blk < num_blks) xb_row32[half_blk] = packed_base;

    const float blk_r_amax = fmaxf(local_r_amax, __shfl_xor_sync(0xFFFFFFFFu, local_r_amax, 1));
    const uint8_t sf_res = (valid && alpha_x > 0.0f) ? hd_float_to_ue4m3((blk_r_amax / 6.0f) / alpha_x) : 0u;
    if (valid && (lane & 1) == 0 && blk < num_blks) xr_sf[blk] = sf_res;
    const float eff_s_res = alpha_x * hd_ue4m3_to_float(sf_res);
    const float inv_s_res = (eff_s_res > 0.0f) ? (1.0f / eff_s_res) : 0.0f;
    const bool use_inv_res = (eff_s_res > 0.0f) && hd_isfinite(inv_s_res);

    uint32_t packed_res = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint8_t rc4 = 0u;
      if (eff_s_res > 0.0f && r[i] != 0.0f) {
        rc4 = hd_float_to_e2m1(use_inv_res ? (r[i] * inv_s_res) : (r[i] / eff_s_res));
      }
      packed_res |= (static_cast<uint32_t>(rc4) << (i * 4));
    }
    if (valid && blk < num_blks) xr_row32[half_blk] = packed_res;
  }
}

#ifdef NEUTR_NVFP4_PRECISION_STANDALONE_KERNELS
static __global__ __launch_bounds__(128, 4)
void resserve_compensated_gemv_kernel(
    const uint8_t* __restrict__ X_base_codes,   // [M, padded_K/2]
    const uint8_t* __restrict__ X_base_scales,  // [M, padded_K/16]
    const uint8_t* __restrict__ X_res_codes,    // [M, padded_K/2]
    const uint8_t* __restrict__ X_res_scales,   // [M, padded_K/16]
    const uint8_t* __restrict__ W_codes,        // [N, padded_K/2] (read once)
    const uint8_t* __restrict__ W_scales,       // [N, padded_K/16]
    float* __restrict__ Y,                      // [M, N]
    int M, int N, int K,
    float alpha_xw) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * kGemvWarpsPerBlock + warp_id;
  const int m = blockIdx.y;
  if (n >= N || m >= M) return;

  const int padded_K = pad_k16(K);
  const int num_blocks = padded_K >> 4;
  const size_t row_code_bytes = static_cast<size_t>(padded_K >> 1);
  const uint64_t* xb_row64 = reinterpret_cast<const uint64_t*>(X_base_codes + static_cast<size_t>(m) * row_code_bytes);
  const uint64_t* xr_row64 = reinterpret_cast<const uint64_t*>(X_res_codes + static_cast<size_t>(m) * row_code_bytes);
  const uint64_t* w_row64  = reinterpret_cast<const uint64_t*>(W_codes + static_cast<size_t>(n) * row_code_bytes);
  const uint8_t* xb_sf = X_base_scales + static_cast<size_t>(m) * num_blocks;
  const uint8_t* xr_sf = X_res_scales  + static_cast<size_t>(m) * num_blocks;
  const uint8_t* w_sf  = W_scales      + static_cast<size_t>(n) * num_blocks;

  float acc_base = 0.0f;
  float acc_res = 0.0f;
  for (int b = lane; b < num_blocks; b += 32) {
    const float sw = hd_ue4m3_to_float(w_sf[b]);
    if (sw == 0.0f) continue;
    const float sxb = hd_ue4m3_to_float(xb_sf[b]);
    const float sxr = hd_ue4m3_to_float(xr_sf[b]);
    const uint64_t ww = w_row64[b];
    const uint64_t xbw = xb_row64[b];
    const uint64_t xrw = xr_row64[b];
    float dot_b = 0.0f;
    float dot_r = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float wv  = hd_e2m1_to_float(static_cast<uint32_t>((ww  >> (i * 4)) & 0xFull));
      const float xbv = hd_e2m1_to_float(static_cast<uint32_t>((xbw >> (i * 4)) & 0xFull));
      const float xrv = hd_e2m1_to_float(static_cast<uint32_t>((xrw >> (i * 4)) & 0xFull));
      dot_b = fmaf(xbv, wv, dot_b);
      dot_r = fmaf(xrv, wv, dot_r);
    }
    acc_base = fmaf(sw * sxb, dot_b, acc_base);
    acc_res  = fmaf(sw * sxr, dot_r, acc_res);
  }
  float acc_folded = acc_base + acc_res;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc_folded += __shfl_down_sync(0xFFFFFFFFu, acc_folded, off);
  }
  if (lane == 0) {
    Y[static_cast<size_t>(m) * N + n] = acc_folded * alpha_xw;
  }
}
#endif  // NEUTR_NVFP4_PRECISION_STANDALONE_KERNELS

// Direct raw GGML_NVFP4 (qtype 40) row-stride M-Ext ResServe decode GEMV:
// Each row of W_raw holds [0..K/2) E2M1 nibbles, [K/2..K/2+K/16) UE4M3 scales,
// [align4(K/2+K/16)..) FP32 s2 (if uniform_s2 <= 0). Zero weight conversion.
static __global__ __launch_bounds__(128, 4)
void resserve_compensated_gemv_ggml_nvfp4_kernel(
    const uint8_t* __restrict__ X_base_codes,   // [M, K/2]
    const uint8_t* __restrict__ X_base_scales,  // [M, K/16]
    const uint8_t* __restrict__ X_res_codes,    // [M, K/2]
    const uint8_t* __restrict__ X_res_scales,   // [M, K/16]
    const float*   __restrict__ X_row_alphas,   // [M]
    const uint8_t* __restrict__ W_raw,          // [N, w_row_bytes] raw GGML_NVFP4
    int w_row_bytes,
    float w_uniform_s2,
    float* __restrict__ Y,                      // [M, N]
    int M, int N, int K,
    float out_scale) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * kGemvWarpsPerBlock + warp_id;
  const int m = blockIdx.y;
  if (n >= N || m >= M) return;

  const int num_blocks = K >> 4;
  const size_t row_code_bytes = static_cast<size_t>(K >> 1);
  const uint64_t* xb_row64 = reinterpret_cast<const uint64_t*>(X_base_codes + static_cast<size_t>(m) * row_code_bytes);
  const uint64_t* xr_row64 = reinterpret_cast<const uint64_t*>(X_res_codes + static_cast<size_t>(m) * row_code_bytes);
  const uint8_t*  xb_sf    = X_base_scales + static_cast<size_t>(m) * num_blocks;
  const uint8_t*  xr_sf    = X_res_scales  + static_cast<size_t>(m) * num_blocks;

  const uint8_t*  w_row    = W_raw + static_cast<size_t>(n) * static_cast<size_t>(w_row_bytes);
  const uint64_t* w_row64  = reinterpret_cast<const uint64_t*>(w_row);
  const uint8_t*  w_sf     = w_row + row_code_bytes;
  float alpha_w = w_uniform_s2;
  if (!(alpha_w > 0.0f)) {
    const size_t s2_off = (row_code_bytes + static_cast<size_t>(num_blocks) + 3u) & ~static_cast<size_t>(3u);
    alpha_w = *reinterpret_cast<const float*>(w_row + s2_off);
  }

  float acc_base = 0.0f;
  float acc_res = 0.0f;
  for (int b = lane; b < num_blocks; b += 32) {
    const float sw = hd_ue4m3_to_float(w_sf[b]);
    if (sw == 0.0f) continue;
    const float sxb = hd_ue4m3_to_float(xb_sf[b]);
    const float sxr = hd_ue4m3_to_float(xr_sf[b]);
    const uint64_t ww = w_row64[b];
    const uint64_t xbw = xb_row64[b];
    const uint64_t xrw = xr_row64[b];
    float dot_b = 0.0f;
    float dot_r = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float wv  = hd_e2m1_to_float(static_cast<uint32_t>((ww  >> (i * 4)) & 0xFull));
      const float xbv = hd_e2m1_to_float(static_cast<uint32_t>((xbw >> (i * 4)) & 0xFull));
      const float xrv = hd_e2m1_to_float(static_cast<uint32_t>((xrw >> (i * 4)) & 0xFull));
      dot_b = fmaf(xbv, wv, dot_b);
      dot_r = fmaf(xrv, wv, dot_r);
    }
    acc_base = fmaf(sw * sxb, dot_b, acc_base);
    acc_res  = fmaf(sw * sxr, dot_r, acc_res);
  }
  float acc_folded = acc_base + acc_res;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc_folded += __shfl_down_sync(0xFFFFFFFFu, acc_folded, off);
  }
  if (lane == 0) {
    Y[static_cast<size_t>(m) * N + n] = acc_folded * (X_row_alphas[m] * alpha_w * out_scale);
  }
}

#ifdef NEUTR_NVFP4_PRECISION_STANDALONE_KERNELS
// ============================================================================
// KERNEL 2: FlipQuant (arXiv:2611.18769) Per-Tile MixFP4 GEMM
// ============================================================================
static __global__ __launch_bounds__(128)
void flipquant_mixfp4_tile16x64_gemm_kernel(
    const uint8_t* __restrict__ X_codes,    // [M, padded_K/2] (E2M1 or E0M3 via X_scales bit-7)
    const uint8_t* __restrict__ X_scales,   // [M, padded_K/16] (UE4M3 + bit-7 format tag)
    const float* __restrict__ X_row_alphas, // [M]
    const uint8_t* __restrict__ W_codes,    // [N, padded_K/2] (E2M1 or E0M3 per tile/block)
    const uint8_t* __restrict__ W_scales,   // [N, padded_K/16] (UE4M3 + bit-7 format tag)
    float* __restrict__ Y,                  // [M, N]
    int M, int N, int K,
    float alpha_w) {
  if (blockDim.x != 128) return;

  // Inner stride 33 -> 0-way read & write bank conflicts
  __shared__ float smem_x[kFqTileM][2][33];

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row_in_tile = lane >> 1;  // 0..15
  const int k_half = lane & 1;        // 0 -> blocks 0,1; 1 -> blocks 2,3

  const int n_tile_base = (blockIdx.x * kFqWarpsPerCta + warp_id) * 16;
  const int n = n_tile_base + row_in_tile;
  const int m0 = blockIdx.y * kFqTileM;
  const int m_valid = min(kFqTileM, M - m0);

  const int padded_K = pad_k16(K);
  const int num_blocks = padded_K >> 4;
  const size_t row_code_bytes = static_cast<size_t>(padded_K >> 1);
  const int num_k_tiles = (num_blocks + 3) >> 2;

  float acc[kFqTileM];
#pragma unroll
  for (int tm = 0; tm < kFqTileM; ++tm) acc[tm] = 0.0f;

  const uint64_t* w_row64 = (n < N) ? reinterpret_cast<const uint64_t*>(
                                          W_codes + static_cast<size_t>(n) * row_code_bytes)
                                    : nullptr;
  const uint8_t* w_sf_row = (n < N) ? (W_scales + static_cast<size_t>(n) * num_blocks) : nullptr;

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int blk_base = kt * 4;
    const int tid = threadIdx.x;
    const int load_m = tid >> 4;
    const int load_grp = tid & 15;
    const int load_half = load_grp >> 3;
    const int load_idx = (load_grp & 7) * 4;
    if (load_m < m_valid) {
      const int gm = m0 + load_m;
      const int k_off = load_grp * 4;
      const int blk = blk_base + (k_off >> 4);
      if (blk < num_blocks) {
        const uint8_t x_sf_byte = X_scales[static_cast<size_t>(gm) * num_blocks + blk];
        const float sx = X_row_alphas[gm] * hd_ue4m3_to_float(x_sf_byte);
        const bool x_is_e0m3 = ((x_sf_byte & 0x80u) != 0u);
        const uint16_t packed4 = reinterpret_cast<const uint16_t*>(
            X_codes + static_cast<size_t>(gm) * row_code_bytes + static_cast<size_t>(blk) * 8)[(k_off & 15) >> 2];
        if (!x_is_e0m3) {
          smem_x[load_m][load_half][load_idx + 0] = sx * hd_e2m1_to_float((packed4 >> 0) & 0xFu);
          smem_x[load_m][load_half][load_idx + 1] = sx * hd_e2m1_to_float((packed4 >> 4) & 0xFu);
          smem_x[load_m][load_half][load_idx + 2] = sx * hd_e2m1_to_float((packed4 >> 8) & 0xFu);
          smem_x[load_m][load_half][load_idx + 3] = sx * hd_e2m1_to_float((packed4 >> 12) & 0xFu);
        } else {
          smem_x[load_m][load_half][load_idx + 0] = sx * hd_e0m3_to_float((packed4 >> 0) & 0xFu);
          smem_x[load_m][load_half][load_idx + 1] = sx * hd_e0m3_to_float((packed4 >> 4) & 0xFu);
          smem_x[load_m][load_half][load_idx + 2] = sx * hd_e0m3_to_float((packed4 >> 8) & 0xFu);
          smem_x[load_m][load_half][load_idx + 3] = sx * hd_e0m3_to_float((packed4 >> 12) & 0xFu);
        }
      } else {
        smem_x[load_m][load_half][load_idx + 0] = 0.0f;
        smem_x[load_m][load_half][load_idx + 1] = 0.0f;
        smem_x[load_m][load_half][load_idx + 2] = 0.0f;
        smem_x[load_m][load_half][load_idx + 3] = 0.0f;
      }
    }
    __syncthreads();

    if (n_tile_base < N) {
      const int b0 = blk_base + k_half * 2;
      const int b1 = b0 + 1;
      uint8_t sf0_byte = 0u, sf1_byte = 0u;
      uint64_t w0 = 0ull, w1 = 0ull;
      if (n < N) {
        if (b0 < num_blocks) {
          sf0_byte = w_sf_row[b0];
          w0 = w_row64[b0];
        }
        if (b1 < num_blocks) {
          sf1_byte = w_sf_row[b1];
          w1 = w_row64[b1];
        }
      }
      const bool b0_is_e0m3 = ((sf0_byte & 0x80u) != 0u);
      const bool b1_is_e0m3 = ((sf1_byte & 0x80u) != 0u);
      const float sw0 = hd_ue4m3_to_float(sf0_byte);
      const float sw1 = hd_ue4m3_to_float(sf1_byte);

      float wvals[32];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const uint32_t c0 = static_cast<uint32_t>((w0 >> (i * 4)) & 0xFull);
        const uint32_t c1 = static_cast<uint32_t>((w1 >> (i * 4)) & 0xFull);
        wvals[i]      = sw0 * (b0_is_e0m3 ? hd_e0m3_to_float(c0) : hd_e2m1_to_float(c0));
        wvals[16 + i] = sw1 * (b1_is_e0m3 ? hd_e0m3_to_float(c1) : hd_e2m1_to_float(c1));
      }
#pragma unroll
      for (int tm = 0; tm < kFqTileM; ++tm) {
        if (tm < m_valid) {
          float s = acc[tm];
#pragma unroll
          for (int i = 0; i < 32; ++i) {
            s = fmaf(smem_x[tm][k_half][i], wvals[i], s);
          }
          acc[tm] = s;
        }
      }
    }
    __syncthreads();
  }

  if (n_tile_base < N) {
#pragma unroll
    for (int tm = 0; tm < kFqTileM; ++tm) {
      const float peer = __shfl_xor_sync(0xFFFFFFFFu, acc[tm], 1);
      if (n < N && k_half == 0 && tm < m_valid) {
        Y[static_cast<size_t>(m0 + tm) * N + n] = (acc[tm] + peer) * alpha_w;
      }
    }
  }
}

// ============================================================================
// KERNEL 3: SpliceGEMM (arXiv:2611.04887) Bulk NVFP4 + Sparse BF16 Epilogue
// ============================================================================
static __global__ __launch_bounds__(128, 4)
void splice_gemm_kernel(
    const uint8_t* __restrict__ X_bulk_codes,     // [M, padded_K/2]
    const uint8_t* __restrict__ X_bulk_scales,    // [M, padded_K/16]
    const uint8_t* __restrict__ W_bulk_codes,     // [N, padded_K/2]
    const uint8_t* __restrict__ W_bulk_scales,    // [N, padded_K/16]
    const __nv_bfloat16* __restrict__ X_hot_bf16, // [M, S]
    const __nv_bfloat16* __restrict__ W_hot_bf16, // [N, S]
    float* __restrict__ Y,                        // [M, N]
    int M, int N, int K, int S,
    float alpha_xw) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * kGemvWarpsPerBlock + warp_id;
  const int m = blockIdx.y;
  if (n >= N || m >= M) return;

  const int padded_K = pad_k16(K);
  const int num_blocks = padded_K >> 4;
  const size_t row_code_bytes = static_cast<size_t>(padded_K >> 1);
  const uint64_t* x_row64 = reinterpret_cast<const uint64_t*>(X_bulk_codes + static_cast<size_t>(m) * row_code_bytes);
  const uint64_t* w_row64 = reinterpret_cast<const uint64_t*>(W_bulk_codes + static_cast<size_t>(n) * row_code_bytes);
  const uint8_t* x_sf = X_bulk_scales + static_cast<size_t>(m) * num_blocks;
  const uint8_t* w_sf = W_bulk_scales + static_cast<size_t>(n) * num_blocks;

  float acc_bulk = 0.0f;
  for (int b = lane; b < num_blocks; b += 32) {
    const float sx = hd_ue4m3_to_float(x_sf[b]);
    const float sw = hd_ue4m3_to_float(w_sf[b]);
    const float s = sx * sw;
    if (s == 0.0f) continue;
    const uint64_t xw = x_row64[b];
    const uint64_t ww = w_row64[b];
    float dot16 = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const uint32_t xc = static_cast<uint32_t>((xw >> (i * 4)) & 0xFull);
      const uint32_t wc = static_cast<uint32_t>((ww >> (i * 4)) & 0xFull);
      dot16 = fmaf(hd_e2m1_to_float(xc), hd_e2m1_to_float(wc), dot16);
    }
    acc_bulk = fmaf(s, dot16, acc_bulk);
  }

  float acc_hot = 0.0f;
  if (S > 0 && X_hot_bf16 != nullptr && W_hot_bf16 != nullptr) {
    const __nv_bfloat16* xs_row = X_hot_bf16 + static_cast<size_t>(m) * S;
    const __nv_bfloat16* ws_row = W_hot_bf16 + static_cast<size_t>(n) * S;
    for (int idx = lane; idx < S; idx += 32) {
      acc_hot = fmaf(__bfloat162float(xs_row[idx]), __bfloat162float(ws_row[idx]), acc_hot);
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc_bulk += __shfl_down_sync(0xFFFFFFFFu, acc_bulk, off);
    acc_hot  += __shfl_down_sync(0xFFFFFFFFu, acc_hot,  off);
  }
  if (lane == 0) {
    Y[static_cast<size_t>(m) * N + n] = fmaf(acc_bulk, alpha_xw, acc_hot);
  }
}

// ============================================================================
// Fail-Closed Host Launch Wrappers (Standalone Bench/Test Kernels)
// ============================================================================
inline cudaError_t launch_plain_nvfp4_gemv(
    const uint8_t* X_codes, const uint8_t* X_scales,
    const uint8_t* W_codes, const uint8_t* W_scales,
    float* Y, int M, int N, int K, float alpha_xw,
    bool strict_k16 = true, cudaStream_t stream = nullptr) noexcept {
  if (M <= 0 || N <= 0 || K <= 0 || !X_codes || !X_scales || !W_codes || !W_scales || !Y) {
    return cudaErrorInvalidValue;
  }
  if (((reinterpret_cast<uintptr_t>(X_codes) | reinterpret_cast<uintptr_t>(W_codes)) & 7u) != 0u) {
    return cudaErrorInvalidValue;
  }
  if (strict_k16 && (K % 16 != 0)) return cudaErrorInvalidValue;
  dim3 grid((N + kGemvWarpsPerBlock - 1) / kGemvWarpsPerBlock, M);
  dim3 blk(32 * kGemvWarpsPerBlock);
  plain_nvfp4_gemv_kernel<<<grid, blk, 0, stream>>>(
      X_codes, X_scales, W_codes, W_scales, Y, M, N, K, alpha_xw);
  return cudaGetLastError();
}

inline cudaError_t launch_resserve_quantize(
    const float* X, uint8_t* X_base_codes, uint8_t* X_base_scales,
    uint8_t* X_res_codes, uint8_t* X_res_scales,
    int M, int K, float alpha_x,
    bool strict_k16 = true, cudaStream_t stream = nullptr) noexcept {
  if (M <= 0 || K <= 0 || !X || !X_base_codes || !X_base_scales || !X_res_codes || !X_res_scales) {
    return cudaErrorInvalidValue;
  }
  if (((reinterpret_cast<uintptr_t>(X_base_codes) | reinterpret_cast<uintptr_t>(X_res_codes)) & 3u) != 0u) {
    return cudaErrorInvalidValue;
  }
  if (strict_k16 && (K % 16 != 0)) return cudaErrorInvalidValue;
  const int padded_K = pad_k16(K);
  const int num_half_blks = padded_K >> 3;
  dim3 blk(128);
  dim3 grid((num_half_blks + 127) / 128, M);
  resserve_fused_quantize_base_residue_kernel<<<grid, blk, 0, stream>>>(
      X, X_base_codes, X_base_scales, X_res_codes, X_res_scales, M, K, alpha_x);
  return cudaGetLastError();
}

inline cudaError_t launch_resserve_compensated_gemv(
    const uint8_t* X_base_codes, const uint8_t* X_base_scales,
    const uint8_t* X_res_codes, const uint8_t* X_res_scales,
    const uint8_t* W_codes, const uint8_t* W_scales,
    float* Y, int M, int N, int K, float alpha_xw,
    bool strict_k16 = true, cudaStream_t stream = nullptr) noexcept {
  if (M <= 0 || N <= 0 || K <= 0 || !X_base_codes || !X_base_scales ||
      !X_res_codes || !X_res_scales || !W_codes || !W_scales || !Y) {
    return cudaErrorInvalidValue;
  }
  if (((reinterpret_cast<uintptr_t>(X_base_codes) |
        reinterpret_cast<uintptr_t>(X_res_codes) |
        reinterpret_cast<uintptr_t>(W_codes)) & 7u) != 0u) {
    return cudaErrorInvalidValue;
  }
  if (strict_k16 && (K % 16 != 0)) return cudaErrorInvalidValue;
  dim3 grid((N + kGemvWarpsPerBlock - 1) / kGemvWarpsPerBlock, M);
  dim3 blk(32 * kGemvWarpsPerBlock);
  resserve_compensated_gemv_kernel<<<grid, blk, 0, stream>>>(
      X_base_codes, X_base_scales, X_res_codes, X_res_scales, W_codes, W_scales, Y, M, N, K, alpha_xw);
  return cudaGetLastError();
}

inline cudaError_t launch_flipquant_mixfp4_gemm(
    const uint8_t* X_codes, const uint8_t* X_scales, const float* X_row_alphas,
    const uint8_t* W_codes, const uint8_t* W_scales,
    float* Y, int M, int N, int K, float alpha_w,
    bool strict_k64 = true, cudaStream_t stream = nullptr) noexcept {
  if (M <= 0 || N <= 0 || K <= 0 || !X_codes || !X_scales || !X_row_alphas ||
      !W_codes || !W_scales || !Y) {
    return cudaErrorInvalidValue;
  }
  if ((reinterpret_cast<uintptr_t>(X_codes) & 1u) != 0u ||
      (reinterpret_cast<uintptr_t>(W_codes) & 7u) != 0u) {
    return cudaErrorInvalidValue;
  }
  if (strict_k64 && (K % 64 != 0)) return cudaErrorInvalidValue;
  dim3 grid((N + 63) / 64, (M + kFqTileM - 1) / kFqTileM);
  dim3 blk(32 * kFqWarpsPerCta);
  flipquant_mixfp4_tile16x64_gemm_kernel<<<grid, blk, 0, stream>>>(
      X_codes, X_scales, X_row_alphas, W_codes, W_scales, Y, M, N, K, alpha_w);
  return cudaGetLastError();
}

inline cudaError_t launch_splice_gemm(
    const uint8_t* X_bulk_codes, const uint8_t* X_bulk_scales,
    const uint8_t* W_bulk_codes, const uint8_t* W_bulk_scales,
    const __nv_bfloat16* X_hot_bf16, const __nv_bfloat16* W_hot_bf16,
    float* Y, int M, int N, int K, int S, float alpha_xw,
    bool strict_k16 = true, cudaStream_t stream = nullptr) noexcept {
  if (M <= 0 || N <= 0 || K <= 0 || S < 0 || !X_bulk_codes || !X_bulk_scales ||
      !W_bulk_codes || !W_bulk_scales || !Y) {
    return cudaErrorInvalidValue;
  }
  if (((reinterpret_cast<uintptr_t>(X_bulk_codes) | reinterpret_cast<uintptr_t>(W_bulk_codes)) & 7u) != 0u) {
    return cudaErrorInvalidValue;
  }
  if (S > 0 && (!X_hot_bf16 || !W_hot_bf16)) return cudaErrorInvalidValue;
  if (strict_k16 && (K % 16 != 0)) return cudaErrorInvalidValue;
  dim3 grid((N + kGemvWarpsPerBlock - 1) / kGemvWarpsPerBlock, M);
  dim3 blk(32 * kGemvWarpsPerBlock);
  splice_gemm_kernel<<<grid, blk, 0, stream>>>(
      X_bulk_codes, X_bulk_scales, W_bulk_codes, W_bulk_scales,
      X_hot_bf16, W_hot_bf16, Y, M, N, K, S, alpha_xw);
  return cudaGetLastError();
}
#endif  // NEUTR_NVFP4_PRECISION_STANDALONE_KERNELS

// Required scratch bytes for `launch_resserve_ggml_nvfp4_gemv` (16B aligned slices inside one buffer).
inline size_t resserve_ggml_scratch_bytes(int M, int K) noexcept {
  const size_t padded_K = static_cast<size_t>(pad_k16(K));
  const size_t codes_b  = ((static_cast<size_t>(M) * (padded_K >> 1)) + 15u) & ~static_cast<size_t>(15u);
  const size_t scales_b = ((static_cast<size_t>(M) * (padded_K >> 4)) + 15u) & ~static_cast<size_t>(15u);
  const size_t alphas_b = ((static_cast<size_t>(M) * sizeof(float)) + 15u) & ~static_cast<size_t>(15u);
  return 2u * codes_b + 2u * scales_b + alphas_b;
}

// Live-engine helper: fused per-row ResServe M-Ext quantize + direct raw GGML_NVFP4 GEMV.
// Zero host synchronization, 100% CUDA-Graphable, reuses caller scratch buffer (`scratch_bytes >= resserve_ggml_scratch_bytes(M, K)`).
inline cudaError_t launch_resserve_ggml_nvfp4_gemv(
    const float* X,
    const uint8_t* W_raw,
    int w_row_bytes,
    float w_uniform_s2,
    float* Y,
    void* scratch_ptr,
    size_t scratch_bytes,
    int M, int N, int K,
    float out_scale = 1.0f,
    cudaStream_t stream = nullptr) noexcept {
  if (M <= 0 || N <= 0 || K <= 0 || (K & 15) != 0 || !X || !W_raw || !Y || !scratch_ptr) {
    return cudaErrorInvalidValue;
  }
  if ((reinterpret_cast<uintptr_t>(W_raw) & 7u) != 0u ||
      (reinterpret_cast<uintptr_t>(scratch_ptr) & 7u) != 0u ||
      (w_row_bytes & 7) != 0) {
    return cudaErrorInvalidValue;
  }
  const size_t need = resserve_ggml_scratch_bytes(M, K);
  if (scratch_bytes < need) return cudaErrorInvalidValue;

  const size_t padded_K = static_cast<size_t>(K);
  const size_t codes_b  = ((static_cast<size_t>(M) * (padded_K >> 1)) + 15u) & ~static_cast<size_t>(15u);
  const size_t scales_b = ((static_cast<size_t>(M) * (padded_K >> 4)) + 15u) & ~static_cast<size_t>(15u);
  uint8_t* base = reinterpret_cast<uint8_t*>(scratch_ptr);
  uint8_t* d_xb_c = base;
  uint8_t* d_xr_c = d_xb_c + codes_b;
  uint8_t* d_xb_s = d_xr_c + codes_b;
  uint8_t* d_xr_s = d_xb_s + scales_b;
  float*   d_xa   = reinterpret_cast<float*>(d_xr_s + scales_b);

  resserve_fused_quantize_per_row_kernel<<<static_cast<uint32_t>(M), 128u, 0, stream>>>(
      X, d_xb_c, d_xb_s, d_xr_c, d_xr_s, d_xa, M, K);
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) return ce;

  dim3 grid((N + kGemvWarpsPerBlock - 1) / kGemvWarpsPerBlock, M);
  dim3 blk(32 * kGemvWarpsPerBlock);
  resserve_compensated_gemv_ggml_nvfp4_kernel<<<grid, blk, 0, stream>>>(
      d_xb_c, d_xb_s, d_xr_c, d_xr_s, d_xa, W_raw, w_row_bytes, w_uniform_s2, Y, M, N, K, out_scale);
  return cudaGetLastError();
}

}  // namespace cuda
}  // namespace nvfp4
}  // namespace neutr

#endif  // defined(__CUDACC__) && !STRATA_IS_HIP_AMD_ENABLED
