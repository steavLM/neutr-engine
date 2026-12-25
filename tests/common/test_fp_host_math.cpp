// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_fp_host_math.cpp — Pure-Host Unit Tests for fp_host_math.h
// =============================================================================

#include "fp_host_math.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

namespace {

int g_checks   = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
  ++g_checks;
  if (!cond) {
    ++g_failures;
    std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
  }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

using namespace strata::fp_host;

// Reference IEEE-754 binary16 -> binary32 via ldexp for independent cross-check.
uint32_t ref_f16_to_f32_bits(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
  if (exp == 0u) {
    if (mant == 0u) return sign;
    const float v = std::ldexp(static_cast<float>(mant), -24);
    const float sv = sign ? -v : v;
    return f32_to_bits_host(sv);
  }
  if (exp == 31u) {
    return sign | 0x7F800000u | (mant << 13);
  }
  const float v = std::ldexp(static_cast<float>(1024u + mant), static_cast<int>(exp) - 25);
  const float sv = sign ? -v : v;
  return f32_to_bits_host(sv);
}

// Reference glimmer/strata_glimmer_vit.cuh:651-670 semantics for BF16->FP16.
uint16_t ref_glimmer_vit_bf16_to_f16(uint16_t b) {
  const uint32_t f32_u = static_cast<uint32_t>(b) << 16;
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
    if (rem > half_bit || (rem == half_bit && (frac & 1u))) ++frac;
    return static_cast<uint16_t>(sign | frac);
  }
  return static_cast<uint16_t>(sign);
}

void test_exhaustive_f16_roundtrip() {
  for (uint32_t i = 0u; i <= 0xFFFFu; ++i) {
    const uint16_t h = static_cast<uint16_t>(i);
    const uint32_t got_bits = f16_u16_to_f32_bits_host(h);
    const uint32_t ref_bits = ref_f16_to_f32_bits(h);
    CHECK(got_bits == ref_bits);

    const float f = f16_u16_to_f32_host(h);
    CHECK(f32_to_bits_host(f) == ref_bits);

    const uint16_t rt_inf   = f32_to_f16_u16_host<false>(f);
    const uint16_t rt_clamp = f32_to_f16_u16_host<true>(f);
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (exp == 31u && mant != 0u) {
      // All NaN bit patterns map to quiet NaN preserving sign.
      const uint16_t expected_nan = static_cast<uint16_t>((h & 0x8000u) | 0x7E00u);
      CHECK(rt_inf == expected_nan);
      CHECK(rt_clamp == expected_nan);
      CHECK(std::isnan(f16_u16_to_f32_host(rt_inf)));
    } else {
      CHECK(rt_inf == h);
      CHECK(rt_clamp == h);
    }
  }
}

void test_f16_special_and_rounding() {
  // +/-0.0
  CHECK(f32_to_f16_u16_host<false>(0.0f) == 0x0000u);
  CHECK(f32_to_f16_u16_host<false>(-0.0f) == 0x8000u);
  CHECK(f32_to_f16_u16_host<true>(-0.0f) == 0x8000u);
  CHECK(f32_to_bits_host(f16_u16_to_f32_host(0x8000u)) == 0x80000000u);

  // Subnormals and boundary around 2^-25 (exact halfway to smallest subnormal 2^-24).
  const float min_sub = std::ldexp(1.0f, -24);
  const float half_min_sub = std::ldexp(1.0f, -25);
  CHECK(f32_to_f16_u16_host<false>(min_sub) == 0x0001u);
  CHECK(f32_to_f16_u16_host<false>(-min_sub) == 0x8001u);
  CHECK(f32_to_f16_u16_host<false>(half_min_sub) == 0x0000u);          // tie to even (0)
  CHECK(f32_to_f16_u16_host<false>(-half_min_sub) == 0x8000u);         // tie to even (-0)
  const float above_half = bits_to_f32_host(f32_to_bits_host(half_min_sub) + 1u);
  CHECK(f32_to_f16_u16_host<false>(above_half) == 0x0001u);            // rounds up to min subnormal
  CHECK(f32_to_f16_u16_host<false>(-above_half) == 0x8001u);
  const float below_half = bits_to_f32_host(f32_to_bits_host(half_min_sub) - 1u);
  CHECK(f32_to_f16_u16_host<false>(below_half) == 0x0000u);

  // Tie-to-even between subnormals 0x0001 (odd) and 0x0002 (even).
  CHECK(f32_to_f16_u16_host<false>(std::ldexp(1.5f, -24)) == 0x0002u);
  // Tie-to-even between subnormals 0x0002 (even) and 0x0003 (odd).
  CHECK(f32_to_f16_u16_host<false>(std::ldexp(2.5f, -24)) == 0x0002u);

  // Largest subnormal rounding up into smallest normal (0x03FF -> 0x0400, NOT wrap to 0x0000!).
  const float max_sub_plus_half = std::ldexp(1023.5f, -24);
  CHECK(f32_to_f16_u16_host<false>(max_sub_plus_half) == 0x0400u);
  CHECK(f32_to_f16_u16_host<false>(-max_sub_plus_half) == 0x8400u);
  CHECK(f32_to_f16_u16_host<true>(max_sub_plus_half) == 0x0400u);
  const float just_below_normal = bits_to_f32_host(f32_to_bits_host(std::ldexp(1.0f, -14)) - 1u);
  CHECK(f32_to_f16_u16_host<false>(just_below_normal) == 0x0400u);

  // Normal tie-to-even.
  CHECK(f32_to_f16_u16_host<false>(1.0f + std::ldexp(0.5f, -10)) == 0x3C00u);  // tie -> even (0x3C00)
  CHECK(f32_to_f16_u16_host<false>(1.0f + std::ldexp(1.5f, -10)) == 0x3C02u);  // tie -> even (0x3C02)

  // Overflow: 0x7C00u (CLAMP_MAX_NORMAL=false) vs 0x7BFFu (CLAMP_MAX_NORMAL=true).
  CHECK(f32_to_f16_u16_host<false>(65504.0f) == 0x7BFFu);
  CHECK(f32_to_f16_u16_host<true>(65504.0f) == 0x7BFFu);
  CHECK(f32_to_f16_u16_host<false>(65519.0f) == 0x7BFFu);
  CHECK(f32_to_f16_u16_host<true>(65519.0f) == 0x7BFFu);
  // 65520.0f is the exact midpoint between 65504 (odd mantissa 0x3FF) and 65536 (overflow to inf, mantissa 0 even).
  CHECK(f32_to_f16_u16_host<false>(65520.0f) == 0x7C00u);
  CHECK(f32_to_f16_u16_host<true>(65520.0f) == 0x7BFFu);
  CHECK(f32_to_f16_u16_host<false>(-65520.0f) == 0xFC00u);
  CHECK(f32_to_f16_u16_host<true>(-65520.0f) == 0xFBFFu);
  CHECK(f32_to_f16_u16_host<false>(100000.0f) == 0x7C00u);
  CHECK(f32_to_f16_u16_host<true>(100000.0f) == 0x7BFFu);
  CHECK(f32_to_f16_u16_host<false>(-100000.0f) == 0xFC00u);
  CHECK(f32_to_f16_u16_host<true>(-100000.0f) == 0xFBFFu);
  CHECK(f32_to_f16_u16_host<false>(std::numeric_limits<float>::max()) == 0x7C00u);
  CHECK(f32_to_f16_u16_host<true>(std::numeric_limits<float>::max()) == 0x7BFFu);

  // Inf and NaN preserve Inf/NaN in BOTH modes.
  const float pinf = std::numeric_limits<float>::infinity();
  const float ninf = -pinf;
  CHECK(f32_to_f16_u16_host<false>(pinf) == 0x7C00u);
  CHECK(f32_to_f16_u16_host<true>(pinf) == 0x7C00u);
  CHECK(f32_to_f16_u16_host<false>(ninf) == 0xFC00u);
  CHECK(f32_to_f16_u16_host<true>(ninf) == 0xFC00u);
  const float snan = bits_to_f32_host(0x7F800001u);  // only lowest mantissa bit set
  CHECK(f32_to_f16_u16_host<false>(snan) == 0x7E00u);
  CHECK(f32_to_f16_u16_host<true>(snan) == 0x7E00u);
  CHECK(std::isnan(f16_u16_to_f32_host(f32_to_f16_u16_host<true>(snan))));
  const float nnan = bits_to_f32_host(0xFFC00042u);
  CHECK(f32_to_f16_u16_host<false>(nnan) == 0xFE00u);
  CHECK(f32_to_f16_u16_host<true>(nnan) == 0xFE00u);
}

void test_exhaustive_bf16_roundtrip_and_to_f16() {
  for (uint32_t i = 0u; i <= 0xFFFFu; ++i) {
    const uint16_t b = static_cast<uint16_t>(i);
    const float f = bf16_u16_to_f32_host(b);
    CHECK(f32_to_bits_host(f) == (static_cast<uint32_t>(b) << 16));

    const uint16_t rt = f32_to_bf16_u16_host(f);
    if ((b & 0x7F80u) == 0x7F80u && (b & 0x007Fu) != 0u) {
      CHECK(rt == static_cast<uint16_t>(b | 0x0040u));
    } else {
      CHECK(rt == b);
    }

    // Exact match to glimmer/strata_glimmer_vit.cuh:651-670 across all 65,536 BF16 values.
    CHECK(bf16_u16_to_f16_u16_host(b) == ref_glimmer_vit_bf16_to_f16(b));
  }

  // BF16 rounding edge cases (tie-to-even, overflow to inf, -0.0, sNaN->qNaN).
  CHECK(f32_to_bf16_u16_host(bits_to_f32_host(0x3F808000u)) == 0x3F80u);
  CHECK(f32_to_bf16_u16_host(bits_to_f32_host(0x3F818000u)) == 0x3F82u);
  CHECK(f32_to_bf16_u16_host(bits_to_f32_host(0x3F808001u)) == 0x3F81u);
  CHECK(f32_to_bf16_u16_host(bits_to_f32_host(0x7F7FFFFFu)) == 0x7F80u);
  CHECK(f32_to_bf16_u16_host(-0.0f) == 0x8000u);
  CHECK(f32_to_bf16_u16_host(bits_to_f32_host(0x7F800001u)) == 0x7FC0u);
}

}  // namespace

int main() {
  test_exhaustive_f16_roundtrip();
  test_f16_special_and_rounding();
  test_exhaustive_bf16_roundtrip_and_to_f16();
  if (g_failures != 0) {
    std::fprintf(stderr, "[test_fp_host_math] FAILED: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
  }
  std::printf("[test_fp_host_math] PASS (%d checks)\n", g_checks);
  return 0;
}
