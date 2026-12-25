// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_p6_format.cpp — Host Unit Tests for Canonical Planar-P6 Format Helper
// =============================================================================

#include "strata_p6_format.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
  ++g_checks;
  if (!cond) {
    ++g_failures;
    std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
  }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

struct XorShift64 {
  uint64_t s = 0x9E3779B97F4A7C15ULL;
  uint64_t next() {
    uint64_t x = s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    s = x;
    return x;
  }
  uint8_t next_u8() { return static_cast<uint8_t>(next() & 0xFFu); }
};

std::vector<uint8_t> make_raw_row(
    const strata::p6::P6RowLayout& lay,
    XorShift64& rng,
    uint8_t sc_min,
    uint8_t sc_max,
    float s2) {
  std::vector<uint8_t> raw(static_cast<size_t>(lay.raw_row_bytes), 0u);
  for (int32_t i = 0; i < lay.q_row_bytes; ++i) {
    raw[static_cast<size_t>(i)] = rng.next_u8();
  }
  const uint32_t span = static_cast<uint32_t>(sc_max - sc_min) + 1u;
  for (int32_t k = 0; k < lay.n_blocks; ++k) {
    raw[static_cast<size_t>(lay.raw_scale_off + k)] =
        static_cast<uint8_t>(sc_min + (rng.next() % span));
  }
  // Ensure exact endpoints are hit whenever row has at least 2 blocks.
  if (lay.n_blocks >= 2) {
    raw[static_cast<size_t>(lay.raw_scale_off + 0)] = sc_min;
    raw[static_cast<size_t>(lay.raw_scale_off + lay.n_blocks - 1)] = sc_max;
  }
  strata::p6::p6_store_u32_le(raw.data() + lay.raw_s2_off, strata::p6::p6_f32_to_bits(s2));
  return raw;
}

void test_layout_and_alignment() {
  struct Expected {
    int32_t cols;
    int32_t q_rb;
    int32_t s6_rb;
    int32_t p6_rb;
    int32_t raw_s2;
    int32_t raw_rb;
    int32_t s6_align;
  };
  const Expected cases[] = {
      {256,   128,   12,   140,   144,   160,  4},
      {512,   256,   24,   280,   288,   304,  4},
      {1024,  512,   48,   560,   576,   592, 16},
      {2048, 1024,   96,  1120,  1152,  1168, 16},
      {2560, 1280,  120,  1400,  1440,  1456,  4},
      {4096, 2048,  192,  2240,  2304,  2320, 16},
      {8192, 4096,  384,  4480,  4608,  4624, 16},
  };

  for (const auto& c : cases) {
    const auto lay = strata::p6::compute_p6_layout(c.cols);
    CHECK(lay.valid);
    CHECK(lay.cols == c.cols);
    CHECK(lay.n_blocks == c.cols / 16);
    CHECK(lay.n_groups16 == c.cols / 256);
    CHECK(lay.q_row_bytes == c.q_rb);
    CHECK(lay.s6_row_bytes == c.s6_rb);
    CHECK(lay.p6_row_bytes == c.p6_rb);
    CHECK(lay.raw_scale_off == c.q_rb);
    CHECK(lay.raw_s2_off == c.raw_s2);
    CHECK(lay.raw_row_bytes == c.raw_rb);
    CHECK(lay.q_align_bytes == 128);
    CHECK(lay.s6_align_bytes == c.s6_align);

    // Exact alignment invariants
    CHECK((lay.q_row_bytes % 128) == 0);
    CHECK((lay.s6_row_bytes % 12) == 0);
    CHECK((lay.s6_row_bytes % 4) == 0);
    CHECK((lay.raw_s2_off % 4) == 0);
    CHECK((lay.raw_row_bytes % 16) == 0);
    CHECK(lay.p6_row_bytes < lay.raw_row_bytes);

    // Exact 4.375 bpw identity: p6_row_bytes * 8 == cols * 35 / 8  <=>  p6_row_bytes * 64 == cols * 35
    CHECK(static_cast<int64_t>(lay.p6_row_bytes) * 64 == static_cast<int64_t>(c.cols) * 35);
    CHECK(std::fabs(lay.bits_per_weight() - strata::p6::kP6BitsPerWeight) == 0.0);

    // Matrix plane alignment invariants for odd & even row counts
    for (int64_t rows : {int64_t{1}, int64_t{3}, int64_t{17}, int64_t{1024}}) {
      CHECK(lay.matrix_q_bytes(rows) == static_cast<size_t>(rows * c.q_rb));
      CHECK((lay.matrix_s6_offset(rows) % 128u) == 0u);
      CHECK(lay.matrix_s6_bytes(rows) == static_cast<size_t>(rows * c.s6_rb));
      CHECK(lay.matrix_total_bytes(rows) == lay.matrix_q_bytes(rows) + lay.matrix_s6_bytes(rows));
    }
    CHECK(lay.matrix_total_bytes(0) == 0u);
    CHECK(lay.matrix_total_bytes(-4) == 0u);
  }
}

void test_invalid_cols_rejection() {
  const int32_t bad_cols[] = {
      0, -1, -256, -4096, 1, 15, 16, 32, 64, 128, 240, 255, 257, 384, 511, 513,
      640, 1152, 2047, 2049, 4095, 8191,
      strata::p6::kP6MaxCols + 1,
      std::numeric_limits<int32_t>::max(),
      std::numeric_limits<int32_t>::min(),
  };
  for (int32_t cols : bad_cols) {
    CHECK(!strata::p6::is_valid_p6_cols(cols));
    const auto lay = strata::p6::compute_p6_layout(cols);
    CHECK(!lay.valid);
    CHECK(lay.p6_row_bytes == 0);
    CHECK(lay.q_align_bytes == 0);
    CHECK(lay.s6_align_bytes == 0);
    CHECK(lay.matrix_total_bytes(16) == 0u);
    CHECK(lay.bits_per_weight() == 0.0);
  }
}

void test_roundtrip_and_edge_scales() {
  XorShift64 rng;
  const int32_t test_cols[] = {256, 512, 2048, 4096, 8192};
  const float test_s2[] = {0.0625f, 1.0f, 0.00390625f, 2.5f, 1e-4f};

  struct ScaleWindow {
    uint8_t lo;
    uint8_t hi;
    bool    allow_nan;
  };
  const ScaleWindow windows[] = {
      {0x00u, 0x00u, false},  // all zero
      {0x01u, 0x01u, false},  // all min positive subnormal (2^-9)
      {0x7Eu, 0x7Eu, false},  // all 448.0 (max finite UE4M3)
      {0x00u, 0x3Fu, false},  // exact max span 63 starting at 0
      {0x01u, 0x40u, false},  // exact max span 63 starting at min subnormal
      {0x3Fu, 0x7Eu, false},  // exact max span 63 ending at 448.0
      {0x28u, 0x55u, false},  // interior typical window
      {0x40u, 0x7Fu, true},   // legacy Qwen span 63 ending at E4M3 NaN (0x7F)
  };

  for (size_t ci = 0; ci < sizeof(test_cols) / sizeof(test_cols[0]); ++ci) {
    const int32_t cols = test_cols[ci];
    const auto lay = strata::p6::compute_p6_layout(cols);
    const float s2 = test_s2[ci];
    CHECK(lay.valid);

    for (const auto& w : windows) {
      auto raw = make_raw_row(lay, rng, w.lo, w.hi, s2);
      uint8_t base_off = 0xFFu;
      CHECK(strata::p6::check_p6_scale_range_host(
          raw.data() + lay.raw_scale_off,
          static_cast<size_t>(lay.n_blocks),
          &base_off,
          w.allow_nan));
      CHECK(base_off == w.lo);

      // Test both aligned and intentionally +1B unaligned Q/S6 buffers.
      std::vector<uint8_t> q_buf(static_cast<size_t>(lay.q_row_bytes) + 1u, 0xAAu);
      std::vector<uint8_t> s6_buf(static_cast<size_t>(lay.s6_row_bytes) + 1u, 0x55u);
      std::vector<uint8_t> rt_raw(static_cast<size_t>(lay.raw_row_bytes), 0xCCu);
      uint8_t* q_ptr = q_buf.data() + (w.lo & 1u);
      uint8_t* s6_ptr = s6_buf.data() + (w.hi & 1u);

      CHECK(strata::p6::pack_p6_row_host(raw.data(), lay, base_off, q_ptr, s6_ptr, w.allow_nan));
      CHECK(strata::p6::verify_p6_bitexact(raw.data(), q_ptr, s6_ptr, lay, base_off, s2, w.allow_nan));
      CHECK(strata::p6::unpack_p6_row_host(q_ptr, s6_ptr, lay, base_off, s2, rt_raw.data(), w.allow_nan));
      CHECK(std::memcmp(raw.data(), rt_raw.data(), static_cast<size_t>(lay.raw_row_bytes)) == 0);

      // Verify single-row contiguous [Q | S6] packing with non-minimum legal base_off when span allows.
      if (w.lo > 0u && static_cast<int32_t>(w.hi) - static_cast<int32_t>(w.lo - 1u) <= 63) {
        const uint8_t alt_bo = static_cast<uint8_t>(w.lo - 1u);
        std::vector<uint8_t> p6_contig(static_cast<size_t>(lay.p6_row_bytes), 0u);
        uint8_t* cq = p6_contig.data();
        uint8_t* cs6 = p6_contig.data() + lay.q_row_bytes;
        CHECK(strata::p6::pack_p6_row_host(raw.data(), lay, alt_bo, cq, cs6, w.allow_nan));
        CHECK(strata::p6::verify_p6_bitexact(raw.data(), cq, cs6, lay, alt_bo, s2, w.allow_nan));
      }
    }
  }
}

void test_scale_and_corruption_rejections() {
  XorShift64 rng;
  const auto lay = strata::p6::compute_p6_layout(256);
  CHECK(lay.valid);
  const float s2 = 0.5f;

  // 1. Span 126 (0.0 + 448.0) must be rejected.
  {
    auto raw = make_raw_row(lay, rng, 0x00u, 0x7Eu, s2);
    uint8_t bo = 0u;
    CHECK(!strata::p6::check_p6_scale_range_host(
        raw.data() + lay.raw_scale_off, static_cast<size_t>(lay.n_blocks), &bo, false));
    CHECK(!strata::p6::check_p6_scale_range_host(
        raw.data() + lay.raw_scale_off, static_cast<size_t>(lay.n_blocks), &bo, true));
    std::vector<uint8_t> q(static_cast<size_t>(lay.q_row_bytes), 0u);
    std::vector<uint8_t> s6(static_cast<size_t>(lay.s6_row_bytes), 0u);
    CHECK(!strata::p6::pack_p6_row_host(raw.data(), lay, 0x00u, q.data(), s6.data(), false));
  }

  // 2. Span 64 (0x00 + 0x40) must be rejected.
  {
    auto raw = make_raw_row(lay, rng, 0x00u, 0x40u, s2);
    uint8_t bo = 0u;
    CHECK(!strata::p6::check_p6_scale_range_host(
        raw.data() + lay.raw_scale_off, static_cast<size_t>(lay.n_blocks), &bo, true));
  }

  // 3. E4M3 NaN (0x7F): rejected by default (strict Glimmer policy), allowed with flag (legacy Qwen).
  {
    auto raw = make_raw_row(lay, rng, 0x7Eu, 0x7Fu, s2);
    uint8_t bo = 0u;
    CHECK(!strata::p6::check_p6_scale_range_host(
        raw.data() + lay.raw_scale_off, static_cast<size_t>(lay.n_blocks), &bo, false));
    CHECK(strata::p6::check_p6_scale_range_host(
        raw.data() + lay.raw_scale_off, static_cast<size_t>(lay.n_blocks), &bo, true));
    CHECK(bo == 0x7Eu);
  }

  // 4. Negative E4M3 sign bit (0x80, 0xFF): always rejected.
  for (uint8_t neg_sc : {uint8_t{0x80u}, uint8_t{0xFFu}}) {
    auto raw = make_raw_row(lay, rng, 0x10u, 0x10u, s2);
    raw[static_cast<size_t>(lay.raw_scale_off + 3)] = neg_sc;
    uint8_t bo = 0u;
    CHECK(!strata::p6::check_p6_scale_range_host(
        raw.data() + lay.raw_scale_off, static_cast<size_t>(lay.n_blocks), &bo, false));
    CHECK(!strata::p6::check_p6_scale_range_host(
        raw.data() + lay.raw_scale_off, static_cast<size_t>(lay.n_blocks), &bo, true));
  }

  // 5. Invalid s2 values and single-bit corruption detection.
  {
    auto raw = make_raw_row(lay, rng, 0x10u, 0x4Fu, s2);
    uint8_t bo = 0u;
    CHECK(strata::p6::check_p6_scale_range_host(
        raw.data() + lay.raw_scale_off, static_cast<size_t>(lay.n_blocks), &bo, false));
    std::vector<uint8_t> q(static_cast<size_t>(lay.q_row_bytes), 0u);
    std::vector<uint8_t> s6(static_cast<size_t>(lay.s6_row_bytes), 0u);
    std::vector<uint8_t> rt(static_cast<size_t>(lay.raw_row_bytes), 0u);
    CHECK(strata::p6::pack_p6_row_host(raw.data(), lay, bo, q.data(), s6.data()));
    CHECK(strata::p6::verify_p6_bitexact(raw.data(), q.data(), s6.data(), lay, bo, s2));

    // Invalid s2 rejected
    CHECK(!strata::p6::verify_p6_bitexact(raw.data(), q.data(), s6.data(), lay, bo, 0.0f));
    CHECK(!strata::p6::verify_p6_bitexact(raw.data(), q.data(), s6.data(), lay, bo, -0.5f));
    CHECK(!strata::p6::verify_p6_bitexact(raw.data(), q.data(), s6.data(), lay, bo, std::numeric_limits<float>::quiet_NaN()));
    CHECK(!strata::p6::verify_p6_bitexact(raw.data(), q.data(), s6.data(), lay, bo, std::numeric_limits<float>::infinity()));
    CHECK(!strata::p6::unpack_p6_row_host(q.data(), s6.data(), lay, bo, 0.0f, rt.data()));
    CHECK(!strata::p6::unpack_p6_row_host(q.data(), s6.data(), lay, bo, std::numeric_limits<float>::infinity(), rt.data()));

    // 1-ULP s2 mismatch rejected
    CHECK(!strata::p6::verify_p6_bitexact(raw.data(), q.data(), s6.data(), lay, bo, std::nextafter(s2, 1.0f)));

    // Wrong base_off rejected
    CHECK(!strata::p6::verify_p6_bitexact(raw.data(), q.data(), s6.data(), lay, static_cast<uint8_t>(bo + 1u), s2));

    // 1-bit flip in Q rejected
    q[0] ^= 0x01u;
    CHECK(!strata::p6::verify_p6_bitexact(raw.data(), q.data(), s6.data(), lay, bo, s2));
    q[0] ^= 0x01u;

    // 1-bit flip in S6 rejected (check across every byte of the 12B group)
    for (int32_t b = 0; b < lay.s6_row_bytes; ++b) {
      s6[static_cast<size_t>(b)] ^= 0x01u;
      CHECK(!strata::p6::verify_p6_bitexact(raw.data(), q.data(), s6.data(), lay, bo, s2));
      s6[static_cast<size_t>(b)] ^= 0x01u;
    }

    // Null pointer and invalid layout rejections
    strata::p6::P6RowLayout bad_lay = strata::p6::compute_p6_layout(128);
    CHECK(!strata::p6::pack_p6_row_host(raw.data(), bad_lay, bo, q.data(), s6.data()));
    CHECK(!strata::p6::unpack_p6_row_host(q.data(), s6.data(), bad_lay, bo, s2, rt.data()));
    CHECK(!strata::p6::verify_p6_bitexact(raw.data(), q.data(), s6.data(), bad_lay, bo, s2));
    CHECK(!strata::p6::pack_p6_row_host(nullptr, lay, bo, q.data(), s6.data()));
    CHECK(!strata::p6::unpack_p6_row_host(q.data(), nullptr, lay, bo, s2, rt.data()));
    CHECK(!strata::p6::verify_p6_bitexact(raw.data(), q.data(), nullptr, lay, bo, s2));
  }
}

void test_multirow_slab_roundtrip() {
  XorShift64 rng;
  const int32_t rows = 17;
  const int32_t cols = 2048;
  const float s2 = 0.125f;
  const auto lay = strata::p6::compute_p6_layout(cols);
  CHECK(lay.valid);

  std::vector<uint8_t> raw_slab(static_cast<size_t>(rows) * static_cast<size_t>(lay.raw_row_bytes), 0u);
  std::vector<uint8_t> all_scales(static_cast<size_t>(rows) * static_cast<size_t>(lay.n_blocks), 0u);
  for (int32_t r = 0; r < rows; ++r) {
    const uint8_t r_lo = static_cast<uint8_t>(0x10u + (r % 5));
    const uint8_t r_hi = static_cast<uint8_t>(0x40u + (r % 7));
    auto rr = make_raw_row(lay, rng, r_lo, r_hi, s2);
    std::memcpy(raw_slab.data() + static_cast<size_t>(r) * static_cast<size_t>(lay.raw_row_bytes),
                rr.data(), static_cast<size_t>(lay.raw_row_bytes));
    std::memcpy(all_scales.data() + static_cast<size_t>(r) * static_cast<size_t>(lay.n_blocks),
                rr.data() + lay.raw_scale_off, static_cast<size_t>(lay.n_blocks));
  }

  uint8_t base_off = 0u;
  CHECK(strata::p6::check_p6_scale_range_host(all_scales.data(), all_scales.size(), &base_off, false));
  CHECK(base_off == 0x10u);

  const size_t q_bytes = lay.matrix_q_bytes(rows);
  const size_t s6_off = lay.matrix_s6_offset(rows);
  const size_t total_bytes = lay.matrix_total_bytes(rows);
  CHECK(s6_off == q_bytes);
  CHECK((s6_off % 128u) == 0u);

  std::vector<uint8_t> p6_slab(total_bytes, 0u);
  for (int32_t r = 0; r < rows; ++r) {
    const uint8_t* raw_r = raw_slab.data() + static_cast<size_t>(r) * static_cast<size_t>(lay.raw_row_bytes);
    uint8_t* q_r = p6_slab.data() + static_cast<size_t>(r) * static_cast<size_t>(lay.q_row_bytes);
    uint8_t* s6_r = p6_slab.data() + s6_off + static_cast<size_t>(r) * static_cast<size_t>(lay.s6_row_bytes);
    CHECK(strata::p6::pack_p6_row_host(raw_r, lay, base_off, q_r, s6_r));
  }

  for (int32_t r = 0; r < rows; ++r) {
    const uint8_t* raw_r = raw_slab.data() + static_cast<size_t>(r) * static_cast<size_t>(lay.raw_row_bytes);
    const uint8_t* q_r = p6_slab.data() + static_cast<size_t>(r) * static_cast<size_t>(lay.q_row_bytes);
    const uint8_t* s6_r = p6_slab.data() + s6_off + static_cast<size_t>(r) * static_cast<size_t>(lay.s6_row_bytes);
    CHECK(strata::p6::verify_p6_bitexact(raw_r, q_r, s6_r, lay, base_off, s2));

    std::vector<uint8_t> rt(static_cast<size_t>(lay.raw_row_bytes), 0u);
    CHECK(strata::p6::unpack_p6_row_host(q_r, s6_r, lay, base_off, s2, rt.data()));
    CHECK(std::memcmp(raw_r, rt.data(), static_cast<size_t>(lay.raw_row_bytes)) == 0);
  }
}

}  // namespace

int main() {
  test_layout_and_alignment();
  test_invalid_cols_rejection();
  test_roundtrip_and_edge_scales();
  test_scale_and_corruption_rejections();
  test_multirow_slab_roundtrip();

  if (g_failures != 0) {
    std::fprintf(stderr, "[FAILED] test_p6_format: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
  }
  std::printf("[PASS] test_p6_format: %d checks passed (0 failures)\n", g_checks);
  return 0;
}
