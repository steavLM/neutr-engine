// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// fp_host_math.h — Pure-Host IEEE-754 BF16 / FP16 / FP32 Converters
// =============================================================================
// Zero-dependency, header-only, C++17/C++20 host utilities with zero GPU/CUDA/
// HIP dependencies and no engine-specific includes.
//
// Overflow policy for f32_to_f16_u16_host<CLAMP_MAX_NORMAL>(float):
//   - CLAMP_MAX_NORMAL = false (default): finite overflow rounds to +/-inf
//     (0x7C00u / 0xFC00u). Matches lm_cert_skip error-bound / sketch semantics.
//   - CLAMP_MAX_NORMAL = true: finite overflow clamps to +/-max-normal
//     (0x7BFFu / 0xFBFFu). Matches mix1_e8p and ViT host packer semantics.
//   In both modes, input +/-inf maps to +/-inf and input NaN maps to quiet NaN.
// =============================================================================
#pragma once

#include <cstdint>
#include <cstring>

namespace strata {
namespace fp_host {

inline uint32_t f32_to_bits_host(float f) noexcept {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

inline float bits_to_f32_host(uint32_t u) noexcept {
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint32_t bf16_u16_to_f32_bits_host(uint16_t b) noexcept {
  return static_cast<uint32_t>(b) << 16;
}

inline float bf16_u16_to_f32_host(uint16_t b) noexcept {
  return bits_to_f32_host(bf16_u16_to_f32_bits_host(b));
}

// IEEE-754 FP32 -> BF16 round-to-nearest-even (preserves -0.0, +/-inf, quiet NaN).
inline uint16_t f32_to_bf16_u16_host(float f) noexcept {
  uint32_t bits = f32_to_bits_host(f);
  const uint32_t exp  = bits & 0x7F800000u;
  const uint32_t mant = bits & 0x007FFFFFu;
  if (exp == 0x7F800000u) {
    if (mant != 0u) {
      return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>(bits >> 16);
  }
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x00007FFFu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

inline uint32_t f16_u16_to_f32_bits_host(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
  if (exp == 0u) {
    if (mant == 0u) return sign;
    uint32_t m = mant;
    int32_t  e = -14;
    while ((m & 0x0400u) == 0u) {
      m <<= 1;
      --e;
    }
    m &= 0x03FFu;
    return sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
  }
  if (exp == 31u) {
    return sign | 0x7F800000u | (mant << 13);
  }
  return sign | ((exp + 112u) << 23) | (mant << 13);
}

// IEEE-754 binary16 -> FP32 host conversion (exact for all 65,536 bit patterns:
// +/-0, subnormals, normals, +/-inf, and NaN payloads).
inline float f16_u16_to_f32_host(uint16_t h) noexcept {
  return bits_to_f32_host(f16_u16_to_f32_bits_host(h));
}

// IEEE-754 FP32 -> binary16 round-to-nearest-even (exact across normals and
// subnormals, including subnormal->normal carry at 0x0400u).
//   CLAMP_MAX_NORMAL = false -> finite overflow returns sign | 0x7C00u (+/-inf)
//   CLAMP_MAX_NORMAL = true  -> finite overflow returns sign | 0x7BFFu (+/-max-normal)
template <bool CLAMP_MAX_NORMAL = false>
inline uint16_t f32_to_f16_u16_host(float f) noexcept {
  const uint32_t bits = f32_to_bits_host(f);
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  const uint32_t exp  = (bits >> 23) & 0xFFu;
  const uint32_t mant = bits & 0x007FFFFFu;
  constexpr uint16_t kOverflowMag = CLAMP_MAX_NORMAL ? 0x7BFFu : 0x7C00u;

  if (exp == 255u) {
    return static_cast<uint16_t>(sign | 0x7C00u | ((mant != 0u) ? 0x0200u : 0x0000u));
  }

  const int32_t unbiased = static_cast<int32_t>(exp) - 127;
  if (unbiased > 15) {
    return static_cast<uint16_t>(sign | kOverflowMag);
  }
  if (unbiased < -25) {
    return sign;
  }
  if (unbiased < -14) {
    const uint32_t sig      = mant | 0x00800000u;
    const int32_t  shift    = (-14 - unbiased) + 13;  // in [14, 24]
    const uint32_t half_bit = 1u << (shift - 1);
    uint32_t frac           = sig >> shift;
    const uint32_t rem      = sig & ((1u << shift) - 1u);
    if (rem > half_bit || (rem == half_bit && (frac & 1u) != 0u)) {
      ++frac;
    }
    return static_cast<uint16_t>(sign | frac);
  }

  uint32_t h_exp        = static_cast<uint32_t>(unbiased + 15);
  uint32_t h_mant       = mant >> 13;
  const uint32_t rem    = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
    ++h_mant;
    if (h_mant == 0x0400u) {
      h_mant = 0u;
      ++h_exp;
    }
  }
  if (h_exp >= 31u) {
    return static_cast<uint16_t>(sign | kOverflowMag);
  }
  return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

// Host BF16 -> FP16 RTNE conversion matching glimmer/strata_glimmer_vit.cuh:651-670
// (clamps exp > 15 to max-normal 0x7BFFu, flushes exp < -24 to signed zero).
inline uint16_t bf16_u16_to_f16_u16_host(uint16_t b) noexcept {
  const uint32_t f32_u = bf16_u16_to_f32_bits_host(b);
  const uint32_t sign  = (f32_u >> 16) & 0x8000u;
  const int32_t  exp   = static_cast<int32_t>((f32_u >> 23) & 0xFFu) - 127;
  const uint32_t mant  = f32_u & 0x007FFFFFu;
  if (exp > 15) return static_cast<uint16_t>(sign | 0x7BFFu);
  if (exp >= -14) {
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 15) << 10) | (mant >> 13));
  }
  if (exp >= -24) {
    const uint32_t sig      = 0x00800000u | mant;
    const int32_t  shift    = (-14 - exp) + 13;
    const uint32_t half_bit = 1u << (shift - 1);
    uint32_t frac           = sig >> shift;
    const uint32_t rem      = sig & ((1u << shift) - 1u);
    if (rem > half_bit || (rem == half_bit && (frac & 1u) != 0u)) ++frac;
    return static_cast<uint16_t>(sign | frac);
  }
  return static_cast<uint16_t>(sign);
}

}  // namespace fp_host
}  // namespace strata
