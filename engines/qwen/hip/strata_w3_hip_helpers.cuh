// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Extracted standalone STRATA_HIP_AMD block from engines/qwen/strata_w3_kernels.cuh (L208-L410).
#pragma once

#ifdef STRATA_HIP_AMD
// =============================================================================
// Native AMD RDNA 3.5 (gfx1151) W3/W2 Wave32 Primitives
//   - All 3 W3/W3_MTP/W2 codebooks x 32 are 100% exact signed int8_t AND 100%
//     exact IEEE-754 FP16 -> ZERO codebook approximation error!
//   - Activations (d_w3_xq, d_w3_xs) use per-32-K signed int8_t (7-bit mantissa,
//     16x finer than E4M3FN) -> shared across decode (sudot4) & prefill (FP16 WMMA).
// =============================================================================
using w3_hip_f16x2  = _Float16 __attribute__((ext_vector_type(2)));
using w3_hip_f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using w3_hip_f32x8  = float __attribute__((ext_vector_type(8)));
using w3_hip_i32x4  = int32_t __attribute__((ext_vector_type(4)));
using w3_hip_i32x8  = int32_t __attribute__((ext_vector_type(8)));

static constexpr uint32_t kW3HipI8LoMain    = 0xF3D8B890u; // {-112,-72,-40,-13}
static constexpr uint32_t kW3HipI8HiMain    = 0x7048280Du; // {+13,+40,+72,+112}
static constexpr uint32_t kW3HipI8LoMtp     = 0xF4DCC098u; // {-104,-64,-36,-12}
static constexpr uint32_t kW3HipI8HiMtp     = 0x6840240Cu; // {+12,+36,+64,+104}
static constexpr uint32_t kW3HipI8LoW2      = 0x3010F0D0u; // {-48,-16,+16,+48}

static constexpr uint32_t kW3HipF16HiLoMain = 0xB6BDC0C3u;
static constexpr uint32_t kW3HipF16HiHiMain = 0x43403D36u;
static constexpr uint32_t kW3HipF16LoLoMain = 0x80008000u;
static constexpr uint32_t kW3HipF16LoHiMain = 0x00800080u;

static constexpr uint32_t kW3HipF16HiLoMtp  = 0xB6BCC0C2u;
static constexpr uint32_t kW3HipF16HiHiMtp  = 0x42403C36u;
static constexpr uint32_t kW3HipF16LoLoMtp  = 0x00800080u;
static constexpr uint32_t kW3HipF16LoHiMtp  = 0x80008000u;

static constexpr uint32_t kW3HipF16HiLoW2   = 0x3E38B8BEu;
static constexpr uint32_t kW3HipF16LoLoW2   = 0x00000000u;

__device__ __forceinline__ void w3_hip_i8_luts(uint32_t lut_lo, uint32_t& i8_lo, uint32_t& i8_hi) {
  if (lut_lo == kW3LutLoMain) {
    i8_lo = kW3HipI8LoMain; i8_hi = kW3HipI8HiMain;
  } else if (lut_lo == kW3LutLoMtp) {
    i8_lo = kW3HipI8LoMtp;  i8_hi = kW3HipI8HiMtp;
  } else {
    i8_lo = kW3HipI8LoW2;   i8_hi = kW3HipI8LoW2;
  }
}

__device__ __forceinline__ void w3_hip_f16_luts(
    uint32_t lut_lo, uint32_t& hi_lo, uint32_t& hi_hi, uint32_t& lo_lo, uint32_t& lo_hi) {
  if (lut_lo == kW3LutLoMain) {
    hi_lo = kW3HipF16HiLoMain; hi_hi = kW3HipF16HiHiMain;
    lo_lo = kW3HipF16LoLoMain; lo_hi = kW3HipF16LoHiMain;
  } else if (lut_lo == kW3LutLoMtp) {
    hi_lo = kW3HipF16HiLoMtp;  hi_hi = kW3HipF16HiHiMtp;
    lo_lo = kW3HipF16LoLoMtp;  lo_hi = kW3HipF16LoHiMtp;
  } else {
    hi_lo = kW3HipF16HiLoW2;   hi_hi = kW3HipF16HiLoW2;
    lo_lo = kW3HipF16LoLoW2;   lo_hi = kW3HipF16LoLoW2;
  }
}

__device__ __forceinline__ uint32_t w3_hip_perm(uint32_t hi, uint32_t lo, uint32_t sel) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_perm(hi, lo, sel);
#else
  uint32_t out = 0u;
  for (int i = 0; i < 4; ++i) {
    uint32_t s = (sel >> (i * 8)) & 0xFFu;
    uint32_t b = (s < 4u) ? ((lo >> (s * 8)) & 0xFFu) : ((hi >> ((s - 4u) * 8)) & 0xFFu);
    out |= (b << (i * 8));
  }
  return out;
#endif
}

__device__ __forceinline__ w3_hip_f32x8 w3_hip_wmma_f16(
    w3_hip_f16x16 a, w3_hip_f16x16 b, w3_hip_f32x8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
  (void)a; (void)b;
  return c;
#endif
}

__device__ __forceinline__ w3_hip_i32x8 w3_hip_wmma_iu8(
    w3_hip_i32x4 a, w3_hip_i32x4 b, w3_hip_i32x8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
  (void)a; (void)b;
  return c;
#endif
}

__device__ __forceinline__ uint32_t w3_hip_bfi_u32(uint32_t m, uint32_t a, uint32_t b) {
  return (m & a) | (~m & b);
}

// V14.9 Turbo Hoisted W3/W2 Bitplane Unpack: extracts ALL 8 16-bit index halves (kg=0..3, h=0..1)
// in 12 bitwise ops total (vs 64 shifts+masks in w3_hip_extract_idx16!).
template <int P>
__device__ __forceinline__ void w3_hip_unpack_4pairs(
    uint32_t p0, uint32_t p1, uint32_t p2,
    uint32_t& e02, uint32_t& o02, uint32_t& e13, uint32_t& o13) {
  if constexpr (P == 3) {
    e02 = w3_hip_bfi_u32(0x11111111u, p0, w3_hip_bfi_u32(0x22222222u, p1, p2)) & 0x77777777u;
    o02 = (w3_hip_bfi_u32(0x22222222u, p0, w3_hip_bfi_u32(0x44444444u, p1, p2)) >> 1) & 0x77777777u;
    const uint32_t q0 = w3_rotr32(p0, 2u), q1 = w3_rotr32(p1, 2u), q2 = w3_rotr32(p2, 2u);
    e13 = w3_hip_bfi_u32(0x11111111u, q0, w3_hip_bfi_u32(0x22222222u, q1, q2)) & 0x77777777u;
    o13 = (w3_hip_bfi_u32(0x22222222u, q0, w3_hip_bfi_u32(0x44444444u, q1, q2)) >> 1) & 0x77777777u;
  } else {
    (void)p2;
    e02 = w3_hip_bfi_u32(0x11111111u, p0, p1) & 0x33333333u;
    o02 = (w3_hip_bfi_u32(0x22222222u, p0, p1) >> 1) & 0x33333333u;
    const uint32_t q0 = w3_rotr32(p0, 2u), q1 = w3_rotr32(p1, 2u);
    e13 = w3_hip_bfi_u32(0x11111111u, q0, q1) & 0x33333333u;
    o13 = (w3_hip_bfi_u32(0x22222222u, q0, q1) >> 1) & 0x33333333u;
  }
}

__device__ __forceinline__ uint32_t w3_hip_idx16_to_i8x4(
    uint32_t idx, uint32_t i8_lo, uint32_t i8_hi) {
  const uint32_t t   = (idx & 0x00FFu) | ((idx & 0xFF00u) << 8);
  const uint32_t sel = (t & 0x000F000Fu) | ((t & 0x00F000F0u) << 4);
  return w3_hip_perm(i8_hi, i8_lo, sel);
}

__device__ __forceinline__ w3_hip_i32x4 w3_hip_build_iu8_b(
    uint32_t pk, int src_base, int hi_sh, uint32_t i8_lo, uint32_t i8_hi) {
  w3_hip_i32x4 b;
  b[0] = static_cast<int32_t>(w3_hip_idx16_to_i8x4((__shfl(pk, src_base + 0) >> hi_sh) & 0xFFFFu, i8_lo, i8_hi));
  b[1] = static_cast<int32_t>(w3_hip_idx16_to_i8x4((__shfl(pk, src_base + 1) >> hi_sh) & 0xFFFFu, i8_lo, i8_hi));
  b[2] = static_cast<int32_t>(w3_hip_idx16_to_i8x4((__shfl(pk, src_base + 2) >> hi_sh) & 0xFFFFu, i8_lo, i8_hi));
  b[3] = static_cast<int32_t>(w3_hip_idx16_to_i8x4((__shfl(pk, src_base + 3) >> hi_sh) & 0xFFFFu, i8_lo, i8_hi));
  return b;
}

// 2-op exact decode of non-negative OCP E4M3FN scale divided by 32 (folds 1/32 from i8 codebook!)
__device__ __forceinline__ float w3_hip_e4m3_pos_f32_div32(uint8_t b) {
  const uint32_t u = static_cast<uint32_t>(b) & 0x7Fu;
  return (u < 8u) ? (static_cast<float>(u) * (1.0f / 16384.0f))
                  : __uint_as_float((u + 920u) << 20);
}

__device__ __forceinline__ _Float16 w3_hip_e4m3_pos_f16(uint8_t b) {
  const uint32_t u = static_cast<uint32_t>(b) & 0x7Fu;
  const float f = (u < 8u) ? (static_cast<float>(u) * (1.0f / 512.0f))
                           : __uint_as_float((u + 960u) << 20);
  return static_cast<_Float16>(f);
}

template <int P>
__device__ __forceinline__ uint32_t w3_hip_expand_i8x4(
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t r,
    uint32_t i8_lo, uint32_t i8_hi) {
  uint32_t idx = (w3_rotr32(p0, r) & 0x1111u) | (w3_rotr32(p1, r) & 0x2222u);
  if constexpr (P == 3) idx |= (w3_rotr32(p2, r) & 0x4444u);
  const uint32_t sel = (idx & 0x000Fu)
                     | ((idx & 0x00F0u) << 4)
                     | ((idx & 0x0F00u) << 8)
                     | ((idx & 0xF000u) << 12);
  return w3_hip_perm(i8_hi, i8_lo, sel);
}

template <int P>
__device__ __forceinline__ uint32_t w3_hip_extract_idx16(
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t r) {
  uint32_t idx = (w3_rotr32(p0, r) & 0x1111u) | (w3_rotr32(p1, r) & 0x2222u);
  if constexpr (P == 3) idx |= (w3_rotr32(p2, r) & 0x4444u);
  return idx;
}

__device__ __forceinline__ void w3_hip_idx16_to_f16x4_scaled(
    uint32_t idx, w3_hip_f16x2 ws2,
    uint32_t hi_lo, uint32_t hi_hi, uint32_t lo_lo, uint32_t lo_hi,
    w3_hip_f16x2& out0, w3_hip_f16x2& out1) {
  const uint32_t sel = (idx & 0x000Fu)
                     | ((idx & 0x00F0u) << 4)
                     | ((idx & 0x0F00u) << 8)
                     | ((idx & 0xF000u) << 12);
  const uint32_t hi4 = w3_hip_perm(hi_hi, hi_lo, sel);
  const uint32_t lo4 = w3_hip_perm(lo_hi, lo_lo, sel);
  const uint32_t u0  = w3_hip_perm(hi4, lo4, 0x05010400u);
  const uint32_t u1  = w3_hip_perm(hi4, lo4, 0x07030602u);
  out0 = (*reinterpret_cast<const w3_hip_f16x2*>(&u0)) * ws2;
  out1 = (*reinterpret_cast<const w3_hip_f16x2*>(&u1)) * ws2;
}

__device__ __forceinline__ uint8_t w3_hip_f32_to_i8(float v, float inv) {
  int q = __float2int_rn(v * inv);
  q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
  return static_cast<uint8_t>(static_cast<int8_t>(q));
}

__device__ __forceinline__ uint16_t w3_hip_f32x2_to_i8x2(float v0, float v1, float inv) {
  return static_cast<uint16_t>(w3_hip_f32_to_i8(v0, inv)) |
         (static_cast<uint16_t>(w3_hip_f32_to_i8(v1, inv)) << 8);
}

__device__ __forceinline__ uint32_t w3_hip_f32x4_to_i8x4(float v0, float v1, float v2, float v3, float inv) {
  return static_cast<uint32_t>(w3_hip_f32_to_i8(v0, inv)) |
         (static_cast<uint32_t>(w3_hip_f32_to_i8(v1, inv)) << 8) |
         (static_cast<uint32_t>(w3_hip_f32_to_i8(v2, inv)) << 16) |
         (static_cast<uint32_t>(w3_hip_f32_to_i8(v3, inv)) << 24);
}
#endif  // STRATA_HIP_AMD
