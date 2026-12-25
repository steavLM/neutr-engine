// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_mix1_e8p_primitives.cpp — Pure-Host Unit Tests for mix1_e8p_primitives.cuh
// =============================================================================

#include "mix1_e8p_primitives.cuh"

#include <cstdint>
#include <cstdio>

namespace {

uint64_t g_checks   = 0;
uint64_t g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
  ++g_checks;
  if (!cond) {
    ++g_failures;
    if (g_failures <= 16) {
      std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
  }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

uint32_t ref_popcount(uint32_t x) {
  uint32_t c = 0;
  while (x != 0u) {
    c += (x & 1u);
    x >>= 1;
  }
  return c;
}

uint32_t ref_qwen_mix1_s8(uint32_t code) {
  const uint32_t s7 = (code >> 8) & 0x7Fu;
  return s7 | ((ref_popcount(s7) & 1u) << 7);
}

uint32_t ref_glimmer_gmx1_s8(uint32_t code) {
  return ((code >> 8) & 0x7Fu) | ((ref_popcount(code & 0x7F80u) & 1u) << 7);
}

void test_popc_host() {
  for (uint32_t v = 0u; v < 65536u; ++v) {
    CHECK(strata::mix1_core::popc_u32_host(v) == ref_popcount(v));
  }
  static constexpr uint32_t kEdgeVals[] = {
      0x00000000u, 0x00000001u, 0x00007F80u, 0x00008000u,
      0x55555555u, 0xAAAAAAAAu, 0x80000000u, 0xFFFFFFFFu,
  };
  for (uint32_t v : kEdgeVals) {
    CHECK(strata::mix1_core::popc_u32_host(v) == ref_popcount(v));
  }
}

void test_exhaustive_e8p_parity_bit7() {
  uint32_t equal_count = 0u;
  uint32_t flip_count  = 0u;

  for (uint32_t c = 0u; c < 65536u; ++c) {
    const uint16_t code = static_cast<uint16_t>(c);
    const uint32_t got_qwen    = strata::mix1_core::e8p_sign8<false>(code);
    const uint32_t got_glimmer = strata::mix1_core::e8p_sign8<true>(code);
    const uint32_t ref_qwen    = ref_qwen_mix1_s8(code);
    const uint32_t ref_glimmer = ref_glimmer_gmx1_s8(code);

    // Exact formula agreement for both modes.
    CHECK(got_qwen == ref_qwen);
    CHECK(got_glimmer == ref_glimmer);

    // Parity invariants.
    CHECK((ref_popcount(got_qwen) & 1u) == 0u);
    CHECK((ref_popcount(got_glimmer) & 1u) == ((static_cast<uint32_t>(code) >> 7) & 1u));

    // Low 7 sign bits match bits 8..14 of code and result fits in 8 bits.
    const uint32_t s7 = (static_cast<uint32_t>(code) >> 8) & 0x7Fu;
    CHECK((got_qwen & 0x7Fu) == s7);
    CHECK((got_glimmer & 0x7Fu) == s7);
    CHECK(got_qwen <= 0xFFu);
    CHECK(got_glimmer <= 0xFFu);

    // Agreement iff code bit 7 == 0; exact bit-7 flip iff code bit 7 == 1.
    if ((code & 0x80u) == 0u) {
      CHECK(got_glimmer == got_qwen);
      ++equal_count;
    } else {
      CHECK(got_glimmer == (got_qwen ^ 0x80u));
      ++flip_count;
    }

    // Independence from bits 0..6 and bit 15.
    const uint16_t masked = static_cast<uint16_t>(code & 0x7F80u);
    CHECK(got_qwen == strata::mix1_core::e8p_sign8<false>(masked));
    CHECK(got_glimmer == strata::mix1_core::e8p_sign8<true>(masked));
  }

  CHECK(equal_count == 32768u);
  CHECK(flip_count == 32768u);
}

void test_constexpr_evaluation() {
  static_assert(strata::mix1_core::e8p_sign8<false>(0x0080u) == 0x00u,
                "MIX1 must ignore bit 7");
  static_assert(strata::mix1_core::e8p_sign8<true>(0x0080u) == 0x80u,
                "GMX1 must include bit 7 in parity");
  static_assert(strata::mix1_core::e8p_sign8<false>(0x0180u) == 0x81u,
                "MIX1 parity of s7=1 is 1");
  static_assert(strata::mix1_core::e8p_sign8<true>(0x0180u) == 0x01u,
                "GMX1 parity of s7=1 with bit7=1 is 0");
  CHECK(true);
}

}  // namespace

int main() {
  test_popc_host();
  test_exhaustive_e8p_parity_bit7();
  test_constexpr_evaluation();

  if (g_failures != 0) {
    std::fprintf(stderr, "[test_mix1_e8p_primitives] FAILED (%llu/%llu checks failed)\n",
                 static_cast<unsigned long long>(g_failures),
                 static_cast<unsigned long long>(g_checks));
    return 1;
  }
  std::printf("[test_mix1_e8p_primitives] PASS (%llu checks, 65536/65536 codes verified)\n",
              static_cast<unsigned long long>(g_checks));
  return 0;
}
