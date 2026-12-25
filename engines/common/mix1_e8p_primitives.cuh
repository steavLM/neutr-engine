// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// mix1_e8p_primitives.cuh — Shared MIX1/GMX1 E8P Decode & Half2/SiLU Primitives
// =============================================================================
// Extracts only the shared low-level primitives used by both:
//   - engines/qwen/strata_mix1_e8p_kernels.cuh   ("MIX1", PARITY_BIT7=false)
//   - engines/glimmer/strata_glimmer_mix1_e8p.cuh ("GMX1", PARITY_BIT7=true)
//
// Format rules (CRITICAL):
//   - PARITY_BIT7=false (Qwen "MIX1"):
//       s8 = s7 | ((__popc(s7) & 1u) << 7)
//       where s7 = (code >> 8) & 0x7Fu (always even parity across bits 0..7).
//   - PARITY_BIT7=true (Glimmer "GMX1"):
//       s8 = ((code >> 8) & 0x7Fu) | ((__popc(code & 0x7F80u) & 1u) << 7)
//       where bit 7 of `code` carries the D8+1/2 codebook parity bit.
//
// Format headers, WHT-128 vs WHT-64, LUT builders, encoders, and GEMMs stay
// strictly separate in their respective engine headers.
//
// Zero engine-specific includes; pure host-safe when neither __CUDACC__ nor
// __HIPCC__ is defined.
// =============================================================================
#pragma once

#include <cstdint>
#include <cstring>

namespace strata {
namespace mix1_core {

inline constexpr uint32_t popc_u32_host(uint32_t x) noexcept {
  x = x - ((x >> 1) & 0x55555555u);
  x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
  return (((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24;
}

template <bool PARITY_BIT7>
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline constexpr
#endif
uint32_t e8p_sign8(uint32_t code) noexcept {
  if constexpr (!PARITY_BIT7) {
    const uint32_t s7 = (code >> 8) & 0x7Fu;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return s7 | ((static_cast<uint32_t>(__popc(s7)) & 1u) << 7);
#else
    return s7 | ((popc_u32_host(s7) & 1u) << 7);
#endif
  } else {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return ((code >> 8) & 0x7Fu) |
           ((static_cast<uint32_t>(__popc(code & 0x7F80u)) & 1u) << 7);
#else
    return ((code >> 8) & 0x7Fu) | ((popc_u32_host(code & 0x7F80u) & 1u) << 7);
#endif
  }
}

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ float silu_f32(float x) noexcept {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ __half2 u32_to_h2(uint32_t u) noexcept {
  __half2 h;
  std::memcpy(&h, &u, sizeof(h));
  return h;
}

__device__ __forceinline__ uint32_t h2_to_u32(__half2 h) noexcept {
  uint32_t u;
  std::memcpy(&u, &h, sizeof(u));
  return u;
}

// Clamp FP32 to safe FP16 range before packing to __half2.
__device__ __forceinline__ __half2 f32x2_to_h2_clamped(float a, float b) noexcept {
  return __floats2half2_rn(
      fminf(fmaxf(a, -65000.0f), 65000.0f),
      fminf(fmaxf(b, -65000.0f), 65000.0f));
}

// Decode ONE 16-bit E8P codeword (+ optional 8-bit residual for E8P+1b) into
// 4 __half2 registers (8 weights) using one 128-bit SMEM/LDS load from
// `s_e8p_h2[256]`.
//   - PARITY_BIT7=false: Qwen "MIX1" even-parity sign byte.
//   - PARITY_BIT7=true : Glimmer "GMX1" bit-7-carrying D8+1/2 parity sign byte.
template <bool IS_1B, bool PARITY_BIT7>
__device__ __forceinline__ void decode_e8p_u16_h2(
    uint32_t code,
    uint32_t rbyte,
    const uint4* __restrict__ s_e8p_h2,
    __half2 out_wh[4]) noexcept {
  const uint4 vh = s_e8p_h2[code & 0xFFu];
  const uint32_t s8 = e8p_sign8<PARITY_BIT7>(code);
  const uint32_t is_neg = (code >> 15) & 1u;
  const uint32_t se = s8 ^ (is_neg ? 0xFFu : 0u);
  const uint32_t m0 = ((se & 0x01u) << 15) | ((se & 0x02u) << 30);
  const uint32_t m1 = ((se & 0x04u) << 13) | ((se & 0x08u) << 28);
  const uint32_t m2 = ((se & 0x10u) << 11) | ((se & 0x20u) << 26);
  const uint32_t m3 = ((se & 0x40u) <<  9) | ((se & 0x80u) << 24);

  if constexpr (!IS_1B) {
    // E8P (2.125 bpw): w = neg_sign * (s*a - 0.5) = (neg_sign*s)*a - (neg_sign*0.5)
    const uint32_t neg_mask = is_neg ? 0x80008000u : 0u;
    const __half2 h_half = u32_to_h2(0x38003800u ^ neg_mask);  // +/-0.5h
    out_wh[0] = __hsub2(u32_to_h2(vh.x ^ m0), h_half);
    out_wh[1] = __hsub2(u32_to_h2(vh.y ^ m1), h_half);
    out_wh[2] = __hsub2(u32_to_h2(vh.z ^ m2), h_half);
    out_wh[3] = __hsub2(u32_to_h2(vh.w ^ m3), h_half);
  } else {
    // E8P+1b (3.125 bpw): w = neg_sign * (s*a - r_bit) = (neg_sign*s)*a - (neg_sign*r_bit)
    // IEEE-754 FP16: +1.0h = 0x3C00, -1.0h = 0xBC00.
    const uint32_t one_lo = is_neg ? 0x0000BC00u : 0x00003C00u;
    const uint32_t one_hi = is_neg ? 0xBC000000u : 0x3C000000u;
    const uint32_t sub0 = ((rbyte & 0x01u) ? one_lo : 0u) | ((rbyte & 0x02u) ? one_hi : 0u);
    const uint32_t sub1 = ((rbyte & 0x04u) ? one_lo : 0u) | ((rbyte & 0x08u) ? one_hi : 0u);
    const uint32_t sub2 = ((rbyte & 0x10u) ? one_lo : 0u) | ((rbyte & 0x20u) ? one_hi : 0u);
    const uint32_t sub3 = ((rbyte & 0x40u) ? one_lo : 0u) | ((rbyte & 0x80u) ? one_hi : 0u);
    out_wh[0] = __hsub2(u32_to_h2(vh.x ^ m0), u32_to_h2(sub0));
    out_wh[1] = __hsub2(u32_to_h2(vh.y ^ m1), u32_to_h2(sub1));
    out_wh[2] = __hsub2(u32_to_h2(vh.z ^ m2), u32_to_h2(sub2));
    out_wh[3] = __hsub2(u32_to_h2(vh.w ^ m3), u32_to_h2(sub3));
  }
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

}  // namespace mix1_core
}  // namespace strata
