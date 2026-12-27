// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_lossless_kv_codec.cpp — Host C++20 Unit Tests for NTLK v1 Lossless Codec
// =============================================================================
// Validates:
//   1. IEEE 802.3 CRC32 standard vector ("123456789" -> 0xCBF43926) and GF(2)
//      `crc32_combine` across varied cut boundaries.
//   2. Granlund-Montgomery exact 32-bit unsigned division across all f in [1..4095].
//   3. Order-preserving zigzag bijections for FP32 special bit patterns and all
//      65,536 BF16 bit patterns.
//   4. 64-pivot low-rank FP32 128x128 matrix predictor: IEEE-754 edge cases
//      (+/-0.0, +/-Inf, subnormals, qNaN/sNaN/negative NaN payloads, exponent
//      boundary 76/77/177/178), low-rank compression (> 1.8x), and incompressible
//      CSPRNG literal fallback (`kFlagLiteral`).
//   5. 64-pivot low-rank BF16 128x128 matrix predictor: exhaustive 65,536 BF16
//      bit-pattern coverage + structured Qwen4 GDN decay matrices (> 1.5x).
//   6. Transforms & multi-span self-describing NTLK packets: Glimmer
//      BF16Block16KV (`ByteShuffle2`), Glimmer NVFP4Block16KV (`PageSplit`
//      block=2304, cols=2048, stride=2304, scale_w=1/2/4), Qwen multi-section
//      checkpoints, and empty payloads.
//   7. 32-way rANS32 modes 1 (RLE), 2 (sparse odd/even active), 3 (dense),
//      small raw chunks, and Hamilton tie-break determinism.
//   8. Fail-closed tamper suite covering header, stored CRC, orig CRC, bad
//      descriptors, bad rANS freq sum, non-monotonic sparse symbols, odd pad
//      nibble, bad initial/final rANS state, unconsumed words, width > 32 / > 16,
//      lane count mismatch, trailing pad bits, duplicate pivots, and truncation.
//   9. `GpuCodecWorkspace` host lifecycle, stats accounting, and OFF-mode
//      auto-decode of NTLK packets.
// =============================================================================

#include "neutr_lossless_kv_codec.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

static int g_failures = 0;

#define TEST_CHECK(cond)                                                          \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);      \
      ++g_failures;                                                               \
    }                                                                             \
  } while (0)

struct SplitMix64 {
  uint64_t s;
  explicit SplitMix64(uint64_t seed) : s(seed) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  uint32_t next_u32() { return static_cast<uint32_t>(next()); }
  float next_unit_f32() {
    // Deterministic uniform float in [-1.0, 1.0].
    const uint32_t u = next_u32() >> 8;
    return (static_cast<float>(u) * (1.0f / 8388608.0f)) - 1.0f;
  }
};

static void recompute_stored_crc(std::vector<uint8_t>& pkt) {
  TEST_CHECK(pkt.size() >= sizeof(neutr_kv_codec::NeutrLosslessHeader));
  const uint32_t crc = neutr_kv_codec::crc32_ieee(
      pkt.data() + sizeof(neutr_kv_codec::NeutrLosslessHeader),
      pkt.size() - sizeof(neutr_kv_codec::NeutrLosslessHeader));
  neutr_kv_codec::detail::write_u32_le(pkt.data() + 28u, crc);
}

static void test_crc32_and_combine() {
  const char* vec = "123456789";
  const uint32_t std_crc = neutr_kv_codec::crc32_ieee(
      reinterpret_cast<const uint8_t*>(vec), 9u);
  TEST_CHECK(std_crc == 0xCBF43926u);
  TEST_CHECK(neutr_kv_codec::crc32_ieee(nullptr, 0u) == 0u);
  TEST_CHECK(neutr_kv_codec::crc32_combine(std_crc, 0u, 0u) == std_crc);

  SplitMix64 rng(0x1122334455667788ull);
  std::vector<uint8_t> buf(200000u);
  for (size_t i = 0u; i < buf.size(); ++i) {
    buf[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
  }
  const uint32_t full_crc = neutr_kv_codec::crc32_ieee(buf.data(), buf.size());

  const size_t cuts[] = {
      0u, 1u, 2u, 7u, 8u, 9u, 15u, 16u, 31u, 63u, 64u, 255u, 256u,
      1023u, 65535u, 65536u, 65537u, 131072u, 199999u, 200000u
  };
  for (size_t cut : cuts) {
    const uint32_t c1 = neutr_kv_codec::crc32_ieee(buf.data(), cut);
    const uint32_t c2 = neutr_kv_codec::crc32_ieee(buf.data() + cut, buf.size() - cut);
    const uint32_t comb = neutr_kv_codec::crc32_combine(c1, c2, buf.size() - cut);
    TEST_CHECK(comb == full_crc);
  }
  // Test unaligned sub-slice consistency
  const uint32_t unaligned_crc = neutr_kv_codec::crc32_ieee(buf.data() + 3u, 1029u);
  const uint32_t c_a = neutr_kv_codec::crc32_ieee(buf.data() + 3u, 500u);
  const uint32_t c_b = neutr_kv_codec::crc32_ieee(buf.data() + 503u, 529u);
  TEST_CHECK(neutr_kv_codec::crc32_combine(c_a, c_b, 529u) == unaligned_crc);
}

static void test_granlund_montgomery_div() {
  for (uint32_t f = 1u; f < neutr_kv_codec::kProbScale; ++f) {
    const auto r = neutr_kv_codec::detail::make_rans_recip(f);
    const uint32_t tests[] = {
        0u, 1u, f - 1u, f, f + 1u, 65535u, 65536u,
        (f << 16) - 1u, (f << 16), (f << 20) - 1u, 0x7FFFFFFFu, 0xFFFFFFFFu
    };
    for (uint32_t n : tests) {
      const uint32_t q = neutr_kv_codec::detail::rans_div_u32(n, r);
      TEST_CHECK(q == (n / f));
      TEST_CHECK((n - q * f) == (n % f));
    }
  }
}

static void test_order_zigzag_bijections() {
  // Exhaustive check across all 65,536 BF16 bit patterns against diverse predictions.
  const uint16_t bf_preds[] = {
      0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x3F80u, 0xBF80u,
      0x7F80u, 0xFF80u, 0x7FC0u, 0xFFFFu
  };
  for (uint16_t p : bf_preds) {
    for (uint32_t a = 0u; a < 65536u; ++a) {
      const uint16_t au = static_cast<uint16_t>(a);
      const uint16_t res = neutr_kv_codec::residual_u16(au, p);
      const uint16_t rec = neutr_kv_codec::restore_u16(p, res);
      TEST_CHECK(rec == au);
    }
  }

  // FP32 special bit patterns.
  const uint32_t f32_vals[] = {
      0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
      0x007FFFFFu, 0x807FFFFFu, 0x00800000u, 0x80800000u,
      (76u << 23), (77u << 23), (177u << 23), (178u << 23),
      0x3F800000u, 0xBF800000u, 0x7F7FFFFFu, 0xFF7FFFFFu,
      0x7F800000u, 0xFF800000u, 0x7F800001u, 0x7FC00000u,
      0x7FC12345u, 0xFFC12345u, 0xFFFFFFFFu
  };
  for (uint32_t p : f32_vals) {
    for (uint32_t a : f32_vals) {
      const uint32_t res = neutr_kv_codec::residual_u32(a, p);
      const uint32_t rec = neutr_kv_codec::restore_u32(p, res);
      TEST_CHECK(rec == a);
    }
  }
}

static void test_fp32_matrix_128() {
  using namespace neutr_kv_codec;

  // 1. Adversarial IEEE-754 matrix (every special class + exponent boundaries 76/77/177/178).
  {
    std::vector<uint32_t> raw_u32(kMatElems, 0u);
    SplitMix64 rng(0xCAFEBABE12345678ull);
    const uint32_t specials[] = {
        0x00000000u,               // +0.0
        0x80000000u,               // -0.0
        0x7F800000u,               // +Inf
        0xFF800000u,               // -Inf
        0x7FC00000u,               // canonical qNaN
        0x7FC0ABCDu,               // payload qNaN
        0x7F800001u,               // sNaN
        0x7FBFFFFFu,               // sNaN high payload
        0xFFC12345u,               // negative qNaN payload
        0xFF800042u,               // negative sNaN payload
        0x00000001u,               // +min subnormal
        0x80000001u,               // -min subnormal
        0x007FFFFFu,               // +max subnormal
        (76u << 23) | 0x123456u,   // exp 76 (below clamp)
        (77u << 23) | 0x123456u,   // exp 77 (at clamp min)
        (177u << 23) | 0x654321u,  // exp 177 (at clamp max)
        (178u << 23) | 0x654321u,  // exp 178 (above clamp)
        0x80000000u | (76u << 23),
        0x80000000u | (77u << 23),
        0x80000000u | (177u << 23),
        0x80000000u | (178u << 23),
    };
    const size_t n_spec = sizeof(specials) / sizeof(specials[0]);
    for (uint32_t i = 0u; i < kMatElems; ++i) {
      if ((i % 7u) == 0u) {
        raw_u32[i] = specials[(i / 7u) % n_spec];
      } else {
        const float v = rng.next_unit_f32() * 0.5f;
        std::memcpy(&raw_u32[i], &v, 4u);
      }
    }
    const auto* raw_bytes_ptr = reinterpret_cast<const uint8_t*>(raw_u32.data());
    const size_t raw_len = raw_u32.size() * 4u;
    const NeutrSpanDesc desc{0u, raw_len, static_cast<uint8_t>(SpanKind::MatrixF32_128), 0u, 0u, 0u, 0u};

    std::vector<uint8_t> pkt(raw_len + max_packet_overhead_bytes(4u));
    size_t pkt_len = 0u;
    TEST_CHECK(encode_host(raw_bytes_ptr, raw_len, &desc, 1u, pkt.data(), pkt.size(), &pkt_len) == kOk);

    std::vector<uint8_t> dec(raw_len, 0xAAu);
    size_t dec_len = 0u;
    TEST_CHECK(decode_host(pkt.data(), pkt_len, dec.data(), dec.size(), &dec_len) == kOk);
    TEST_CHECK(dec_len == raw_len);
    TEST_CHECK(std::memcmp(dec.data(), raw_bytes_ptr, raw_len) == 0);
  }

  // 2. Low-rank structured FP32 128x128 matrix (rank-16 GDN-like spectrum) -> > 1.8x compression.
  {
    SplitMix64 rng(0x2025040100000001ull);
    std::vector<float> mat(kMatElems, 0.0f);
    for (int rank = 0; rank < 24; ++rank) {
      const float decay = std::pow(0.88f, static_cast<float>(rank));
      float u[kMatDim], v[kMatDim];
      for (uint32_t i = 0u; i < kMatDim; ++i) {
        u[i] = rng.next_unit_f32() * decay;
        v[i] = rng.next_unit_f32();
      }
      for (uint32_t r = 0u; r < kMatDim; ++r) {
        for (uint32_t c = 0u; c < kMatDim; ++c) {
          mat[r * kMatDim + c] += u[r] * v[c];
        }
      }
    }
    const auto* raw_ptr = reinterpret_cast<const uint8_t*>(mat.data());
    const size_t raw_len = mat.size() * 4u;
    const NeutrSpanDesc desc{0u, raw_len, static_cast<uint8_t>(SpanKind::MatrixF32_128), 0u, 0u, 0u, 0u};

    std::vector<uint8_t> pkt(raw_len + max_packet_overhead_bytes(4u));
    size_t pkt_len = 0u;
    bool was_lit = true;
    TEST_CHECK(encode_host(raw_ptr, raw_len, &desc, 1u, pkt.data(), pkt.size(), &pkt_len, &was_lit) == kOk);
    TEST_CHECK(!was_lit);
    const double ratio = static_cast<double>(raw_len) / static_cast<double>(pkt_len);
    std::fprintf(stderr, "[test_lossless_kv_codec] FP32 low-rank 128x128: %zu -> %zu B (%.2fx)\n",
                 raw_len, pkt_len, ratio);
    TEST_CHECK(ratio > 1.8);

    std::vector<uint8_t> dec(raw_len, 0u);
    size_t dec_len = 0u;
    TEST_CHECK(decode_host(pkt.data(), pkt_len, dec.data(), dec.size(), &dec_len) == kOk);
    TEST_CHECK(dec_len == raw_len);
    TEST_CHECK(std::memcmp(dec.data(), raw_ptr, raw_len) == 0);
  }

  // 3. All-zero FP32 128x128 matrix -> massive compression & bit-exact.
  {
    std::vector<uint8_t> zeros(kMatF32RawBytes, 0u);
    const NeutrSpanDesc desc{0u, zeros.size(), static_cast<uint8_t>(SpanKind::MatrixF32_128), 0u, 0u, 0u, 0u};
    std::vector<uint8_t> pkt(zeros.size() + max_packet_overhead_bytes(4u));
    size_t pkt_len = 0u;
    TEST_CHECK(encode_host(zeros.data(), zeros.size(), &desc, 1u, pkt.data(), pkt.size(), &pkt_len) == kOk);
    TEST_CHECK(pkt_len < 600u);
    std::vector<uint8_t> dec(zeros.size(), 0x55u);
    size_t dec_len = 0u;
    TEST_CHECK(decode_host(pkt.data(), pkt_len, dec.data(), dec.size(), &dec_len) == kOk);
    TEST_CHECK(dec_len == zeros.size() && std::memcmp(dec.data(), zeros.data(), zeros.size()) == 0);
  }

  // 4. Incompressible CSPRNG FP32 128x128 -> triggers kFlagLiteral fallback cleanly.
  {
    SplitMix64 rng(0xDEADBEEF99887766ull);
    std::vector<uint8_t> rnd(kMatF32RawBytes);
    for (size_t i = 0u; i < rnd.size(); ++i) {
      rnd[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
    }
    const NeutrSpanDesc desc{0u, rnd.size(), static_cast<uint8_t>(SpanKind::MatrixF32_128), 0u, 0u, 0u, 0u};
    std::vector<uint8_t> pkt(rnd.size() + max_packet_overhead_bytes(4u));
    size_t pkt_len = 0u;
    bool was_lit = false;
    TEST_CHECK(encode_host(rnd.data(), rnd.size(), &desc, 1u, pkt.data(), pkt.size(), &pkt_len, &was_lit) == kOk);
    TEST_CHECK(was_lit);
    TEST_CHECK(pkt_len == sizeof(NeutrLosslessHeader) + rnd.size());

    NeutrLosslessHeader hdr{};
    TEST_CHECK(inspect_ntlk_header(pkt.data(), pkt_len, &hdr) == kOk);
    TEST_CHECK((hdr.flags & kFlagLiteral) != 0u);
    TEST_CHECK(hdr.orig_crc32 == hdr.stored_crc32);

    std::vector<uint8_t> dec(rnd.size(), 0u);
    size_t dec_len = 0u;
    TEST_CHECK(decode_host(pkt.data(), pkt_len, dec.data(), dec.size(), &dec_len) == kOk);
    TEST_CHECK(dec_len == rnd.size() && std::memcmp(dec.data(), rnd.data(), rnd.size()) == 0);
  }
}

static void test_bf16_matrix_128() {
  using namespace neutr_kv_codec;

  // 1. Exhaustive coverage of ALL 65,536 BF16 bit patterns across 4 128x128 matrices.
  {
    std::vector<uint16_t> all_bf16(4u * kMatElems);
    for (uint32_t i = 0u; i < 65536u; ++i) {
      // Interleave bit patterns so every matrix contains normals, subnormals, +/-0, Inf, NaN.
      const uint32_t perm = (i * 257u + 13u) & 0xFFFFu;
      all_bf16[i] = static_cast<uint16_t>(perm);
    }
    const auto* raw_ptr = reinterpret_cast<const uint8_t*>(all_bf16.data());
    const size_t raw_len = all_bf16.size() * 2u;
    const NeutrSpanDesc desc{0u, raw_len, static_cast<uint8_t>(SpanKind::MatrixBF16_128), 0u, 0u, 0u, 0u};

    std::vector<uint8_t> pkt(raw_len + max_packet_overhead_bytes(4u));
    size_t pkt_len = 0u;
    TEST_CHECK(encode_host(raw_ptr, raw_len, &desc, 1u, pkt.data(), pkt.size(), &pkt_len) == kOk);

    std::vector<uint8_t> dec(raw_len, 0xCCu);
    size_t dec_len = 0u;
    TEST_CHECK(decode_host(pkt.data(), pkt_len, dec.data(), dec.size(), &dec_len) == kOk);
    TEST_CHECK(dec_len == raw_len && std::memcmp(dec.data(), raw_ptr, raw_len) == 0);
  }

  // 2. Structured Qwen4 GDN decay BF16 128x128 matrix -> > 1.5x compression & bit-exact.
  {
    SplitMix64 rng(0x5157454E3447444Eull);
    std::vector<float> acc(kMatElems, 0.0f);
    for (int t = 0; t < 48; ++t) {
      const float alpha = std::pow(0.90f, static_cast<float>(t));
      float k_vec[kMatDim], v_vec[kMatDim];
      for (uint32_t i = 0u; i < kMatDim; ++i) {
        k_vec[i] = rng.next_unit_f32() * alpha;
        v_vec[i] = rng.next_unit_f32();
      }
      for (uint32_t r = 0u; r < kMatDim; ++r) {
        for (uint32_t c = 0u; c < kMatDim; ++c) {
          acc[r * kMatDim + c] += k_vec[r] * v_vec[c];
        }
      }
    }
    std::vector<uint16_t> bf16_mat(kMatElems);
    for (uint32_t i = 0u; i < kMatElems; ++i) {
      bf16_mat[i] = f32_to_bf16_rn_bits(acc[i]);
    }
    const auto* raw_ptr = reinterpret_cast<const uint8_t*>(bf16_mat.data());
    const size_t raw_len = bf16_mat.size() * 2u;
    const NeutrSpanDesc desc{0u, raw_len, static_cast<uint8_t>(SpanKind::MatrixBF16_128), 0u, 0u, 0u, 0u};

    std::vector<uint8_t> pkt(raw_len + max_packet_overhead_bytes(4u));
    size_t pkt_len = 0u;
    bool was_lit = true;
    TEST_CHECK(encode_host(raw_ptr, raw_len, &desc, 1u, pkt.data(), pkt.size(), &pkt_len, &was_lit) == kOk);
    TEST_CHECK(!was_lit);
    NeutrLosslessHeader hdr{};
    TEST_CHECK(inspect_ntlk_header(pkt.data(), pkt_len, &hdr) == kOk);
    TEST_CHECK((hdr.flags & kFlagHasMatrices) != 0u);
    TEST_CHECK((hdr.flags & kFlagMatrixBf16) != 0u);

    const double ratio = static_cast<double>(raw_len) / static_cast<double>(pkt_len);
    std::fprintf(stderr, "[test_lossless_kv_codec] BF16 GDN decay 128x128: %zu -> %zu B (%.2fx)\n",
                 raw_len, pkt_len, ratio);
    TEST_CHECK(ratio > 1.5);

    std::vector<uint8_t> dec(raw_len, 0u);
    size_t dec_len = 0u;
    TEST_CHECK(decode_host(pkt.data(), pkt_len, dec.data(), dec.size(), &dec_len) == kOk);
    TEST_CHECK(dec_len == raw_len && std::memcmp(dec.data(), raw_ptr, raw_len) == 0);
  }
}

static void test_transforms_and_multispan() {
  using namespace neutr_kv_codec;
  SplitMix64 rng(0x0102030405060708ull);

  // 1. Glimmer BF16Block16KV (ByteShuffle2) + NVFP4Block16KV (PageSplit 2304/2048/2304/1)
  //    + PageSplit scale_w=2 & scale_w=4 with tail + Qwen F32/BF16 matrices in one NTLK packet.
  const size_t s0_hdr_len    = 192u;
  const size_t s1_bf16_len   = 4u * 16384u;          // 4 BF16Block16KV blocks
  const size_t s2_nvfp4_len  = 8u * 4608u + 17u;     // 16 NVFP4 HeadTiles (2304 B) + 17 B tail
  const size_t s3_ps2_len    = 12u * 512u + 5u;      // PageSplit scale_w=2
  const size_t s4_ps4_len    = 12u * 512u + 3u;      // PageSplit scale_w=4
  const size_t s5_f32_shuf   = 8192u + 3u;           // ByteShuffle4 with 3 B tail
  const size_t s6_mat_f32    = kMatF32RawBytes;      // 1 FP32 128x128 matrix
  const size_t s7_mat_bf16   = kMatBf16RawBytes;     // 1 BF16 128x128 matrix

  std::vector<NeutrSpanDesc> descs;
  uint64_t off = 0u;
  auto push_desc = [&](size_t len, SpanKind kind, uint8_t sw, uint16_t cols, uint16_t stride, uint16_t blk) {
    descs.push_back(NeutrSpanDesc{off, static_cast<uint64_t>(len), static_cast<uint8_t>(kind), sw, cols, stride, blk});
    off += len;
  };
  push_desc(s0_hdr_len,  SpanKind::Bytes,          0u, 0u,    0u,    0u);
  push_desc(s1_bf16_len, SpanKind::ByteShuffle2,   0u, 0u,    0u,    0u);
  push_desc(s2_nvfp4_len,SpanKind::PageSplit,      1u, 2048u, 2304u, 2304u);
  push_desc(s3_ps2_len,  SpanKind::PageSplit,      2u, 448u,  512u,  512u);
  push_desc(s4_ps4_len,  SpanKind::PageSplit,      4u, 448u,  512u,  512u);
  push_desc(s5_f32_shuf, SpanKind::ByteShuffle4,   0u, 0u,    0u,    0u);
  push_desc(s6_mat_f32,  SpanKind::MatrixF32_128,  0u, 0u,    0u,    0u);
  push_desc(s7_mat_bf16, SpanKind::MatrixBF16_128, 0u, 0u,    0u,    0u);

  std::vector<uint8_t> raw(static_cast<size_t>(off), 0u);

  // Fill realistic structured data per section.
  for (size_t i = 0u; i < s0_hdr_len; ++i) raw[i] = static_cast<uint8_t>(i & 0x1Fu);
  // BF16 KV: realistic exponent clustering around 0x3E..0x40 / 0xBE..0xC0.
  for (size_t i = 0u; i < s1_bf16_len; i += 2u) {
    const float v = rng.next_unit_f32() * 0.25f;
    const uint16_t b = f32_to_bf16_rn_bits(v);
    detail::write_u16_le(raw.data() + descs[1].byte_offset + i, b);
  }
  // NVFP4 HeadTiles: random nibbles [0..2048), clustered E4M3FN scales [2048..2304).
  for (size_t blk = 0u; blk < 16u; ++blk) {
    uint8_t* bp = raw.data() + descs[2].byte_offset + blk * 2304u;
    for (size_t i = 0u; i < 2048u; ++i) bp[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
    for (size_t i = 2048u; i < 2304u; ++i) bp[i] = static_cast<uint8_t>(0x38u + (rng.next_u32() & 0x07u));
  }
  for (size_t i = 16u * 2304u; i < s2_nvfp4_len; ++i) {
    raw[descs[2].byte_offset + i] = static_cast<uint8_t>(i ^ 0x5Au);
  }
  // PageSplit scale_w=2 and scale_w=4 sections.
  for (size_t i = 0u; i < s3_ps2_len; ++i) raw[descs[3].byte_offset + i] = static_cast<uint8_t>((i * 3u) & 0x3Fu);
  for (size_t i = 0u; i < s4_ps4_len; ++i) raw[descs[4].byte_offset + i] = static_cast<uint8_t>((i * 5u) & 0x3Fu);
  // FP32 ByteShuffle4 section.
  for (size_t i = 0u; i + 4u <= s5_f32_shuf; i += 4u) {
    const float v = rng.next_unit_f32() * 0.1f;
    detail::write_u32_le(raw.data() + descs[5].byte_offset + i, detail::f32_to_bits(v));
  }
  // Low-rank FP32 & BF16 matrices.
  std::vector<float> mf(kMatElems, 0.0f);
  for (int r = 0; r < 12; ++r) {
    float u[kMatDim], v[kMatDim];
    for (uint32_t i = 0u; i < kMatDim; ++i) {
      u[i] = rng.next_unit_f32();
      v[i] = rng.next_unit_f32();
    }
    for (uint32_t row = 0u; row < kMatDim; ++row) {
      for (uint32_t col = 0u; col < kMatDim; ++col) {
        mf[row * kMatDim + col] += u[row] * v[col];
      }
    }
  }
  std::memcpy(raw.data() + descs[6].byte_offset, mf.data(), s6_mat_f32);
  for (uint32_t i = 0u; i < kMatElems; ++i) {
    detail::write_u16_le(raw.data() + descs[7].byte_offset + i * 2u, f32_to_bf16_rn_bits(mf[i]));
  }

  std::vector<uint8_t> pkt(raw.size() + max_packet_overhead_bytes(static_cast<uint32_t>(descs.size())));
  size_t pkt_len = 0u;
  bool was_lit = true;
  TEST_CHECK(encode_host(raw.data(), raw.size(), descs.data(), static_cast<uint32_t>(descs.size()),
                         pkt.data(), pkt.size(), &pkt_len, &was_lit) == kOk);
  TEST_CHECK(!was_lit);
  TEST_CHECK(pkt_len < raw.size());

  std::vector<uint8_t> dec(raw.size(), 0u);
  size_t dec_len = 0u;
  TEST_CHECK(decode_host(pkt.data(), pkt_len, dec.data(), dec.size(), &dec_len) == kOk);
  TEST_CHECK(dec_len == raw.size() && std::memcmp(dec.data(), raw.data(), raw.size()) == 0);

  // Empty payload round-trip.
  std::vector<uint8_t> empty_pkt(64u, 0u);
  size_t empty_len = 0u;
  TEST_CHECK(encode_host(nullptr, 0u, nullptr, 0u, empty_pkt.data(), empty_pkt.size(), &empty_len) == kOk);
  TEST_CHECK(empty_len == sizeof(NeutrLosslessHeader));
  size_t empty_dec = 999u;
  TEST_CHECK(decode_host(empty_pkt.data(), empty_len, nullptr, 0u, &empty_dec) == kOk);
  TEST_CHECK(empty_dec == 0u);
}

static void test_rans32_modes_and_hamilton() {
  using namespace neutr_kv_codec;

  // 1. Mode 1 (2-byte RLE) across multi-chunk constant buffer (100 KiB).
  {
    std::vector<uint8_t> rle(100000u, 0x7Bu);
    std::vector<uint8_t> pkt(rle.size() + max_packet_overhead_bytes(2u));
    size_t pkt_len = 0u;
    TEST_CHECK(encode_host(rle.data(), rle.size(), nullptr, 0u, pkt.data(), pkt.size(), &pkt_len) == kOk);
    // 48 B hdr + 24 B desc + 8 B chunk_words + 4 B (two 2-byte RLE chunks) = 84 B.
    TEST_CHECK(pkt_len == 84u);
    std::vector<uint8_t> dec(rle.size(), 0u);
    size_t dec_len = 0u;
    TEST_CHECK(decode_host(pkt.data(), pkt_len, dec.data(), dec.size(), &dec_len) == kOk);
    TEST_CHECK(dec_len == rle.size() && std::memcmp(dec.data(), rle.data(), rle.size()) == 0);
  }

  // 2. Mode 2 sparse (even active=16, odd active=17, odd active=149) and Mode 3 dense (active=200, 256).
  const uint32_t active_counts[] = {2u, 16u, 17u, 149u, 150u, 151u, 200u, 256u};
  for (uint32_t act : active_counts) {
    std::vector<uint8_t> data(kChunkBytes + 777u);
    // Skewed geometric distribution so rANS32 compresses strongly in every mode.
    SplitMix64 rng(0xABCD0000ull + act);
    for (size_t i = 0u; i < data.size(); ++i) {
      if (i < act) {
        data[i] = static_cast<uint8_t>(i);  // guarantee every symbol in 0..act-1 appears
      } else {
        const uint32_t r = rng.next_u32();
        data[i] = ((r & 7u) != 0u) ? 0u : static_cast<uint8_t>((r >> 3) % act);
      }
    }
    std::vector<uint8_t> pkt(data.size() + max_packet_overhead_bytes(2u));
    size_t pkt_len = 0u;
    bool was_lit = true;
    TEST_CHECK(encode_host(data.data(), data.size(), nullptr, 0u, pkt.data(), pkt.size(), &pkt_len, &was_lit) == kOk);
    TEST_CHECK(!was_lit);

    // Inspect chunk 0 mode byte directly (48 hdr + 24 desc + 8 chunk_words = offset 80).
    const uint8_t mode_byte = pkt[sizeof(NeutrLosslessHeader) + sizeof(NeutrSpanDesc) + 8u];
    const uint8_t expected_mode = (act <= kSparseMaxActive) ? 2u : 3u;
    TEST_CHECK(mode_byte == expected_mode);

    std::vector<uint8_t> dec(data.size(), 0u);
    size_t dec_len = 0u;
    TEST_CHECK(decode_host(pkt.data(), pkt_len, dec.data(), dec.size(), &dec_len) == kOk);
    TEST_CHECK(dec_len == data.size() && std::memcmp(dec.data(), data.data(), data.size()) == 0);
  }

  // 3. Edge chunk lengths (small raw chunks + boundary around 65536).
  const size_t lengths[] = {1u, 2u, 3u, 31u, 32u, 33u, 127u, 128u, 129u, 132u, 133u, 512u, 65535u, 65536u, 65537u};
  for (size_t len : lengths) {
    std::vector<uint8_t> data(len);
    for (size_t i = 0u; i < len; ++i) {
      data[i] = static_cast<uint8_t>((i % 19u == 0u) ? (i & 0x1Fu) : 0u);
    }
    std::vector<uint8_t> pkt(len + max_packet_overhead_bytes(2u));
    size_t pkt_len = 0u;
    TEST_CHECK(encode_host(data.data(), len, nullptr, 0u, pkt.data(), pkt.size(), &pkt_len) == kOk);
    std::vector<uint8_t> dec(len, 0xEEu);
    size_t dec_len = 0u;
    TEST_CHECK(decode_host(pkt.data(), pkt_len, dec.data(), len, &dec_len) == kOk);
    TEST_CHECK(dec_len == len && std::memcmp(dec.data(), data.data(), len) == 0);
  }

  // 4. Hamilton tie-break determinism (3 symbols with equal count 100 -> rem = 4096*100 % 300 = 100 each).
  {
    uint32_t hist[256] = {};
    hist[10] = 100u;
    hist[20] = 100u;
    hist[30] = 100u;
    uint16_t freq[256] = {};
    uint32_t active = 0u;
    uint8_t single = 0u;
    detail::hamilton_normalize_12bit(hist, 300u, freq, active, single);
    TEST_CHECK(active == 3u);
    // 4096 / 3 = 1365 rem 1 -> ascending symbol tie-break awards +1 to symbol 10.
    TEST_CHECK(freq[10] == 1366u);
    TEST_CHECK(freq[20] == 1365u);
    TEST_CHECK(freq[30] == 1365u);
    TEST_CHECK(freq[10] + freq[20] + freq[30] == kProbScale);
  }
}

static void test_fail_closed_tamper_suite() {
  using namespace neutr_kv_codec;

  // Build a valid sparse-odd (active=5) compressed packet for rANS tamper checks.
  std::vector<uint8_t> raw_rans(16384u, 0u);
  for (size_t i = 0u; i < raw_rans.size(); ++i) {
    if (i < 5u) raw_rans[i] = static_cast<uint8_t>(i * 10u + 1u);
    else raw_rans[i] = ((i % 7u) == 0u) ? static_cast<uint8_t>(((i / 7u) % 5u) * 10u + 1u) : 1u;
  }
  std::vector<uint8_t> valid_rans(raw_rans.size() + max_packet_overhead_bytes(2u));
  size_t valid_rans_len = 0u;
  TEST_CHECK(encode_host(raw_rans.data(), raw_rans.size(), nullptr, 0u,
                         valid_rans.data(), valid_rans.size(), &valid_rans_len) == kOk);
  valid_rans.resize(valid_rans_len);

  std::vector<uint8_t> out(raw_rans.size() * 2u, 0u);
  size_t out_len = 0u;

  // 1. Magic flip
  {
    auto bad = valid_rans;
    bad[0] ^= 0x01u;
    TEST_CHECK(decode_host(bad.data(), bad.size(), out.data(), out.size(), &out_len) == kErrBadMagic);
  }
  // 2. Version mismatch
  {
    auto bad = valid_rans;
    detail::write_u16_le(bad.data() + 4u, 2u);
    TEST_CHECK(decode_host(bad.data(), bad.size(), out.data(), out.size(), &out_len) == kErrBadVersion);
  }
  // 3. Truncated header / payload
  TEST_CHECK(decode_host(valid_rans.data(), 16u, out.data(), out.size(), &out_len) == kErrTruncated);
  TEST_CHECK(decode_host(valid_rans.data(), valid_rans.size() - 1u, out.data(), out.size(), &out_len) == kErrTruncated);
  // 4. Stored CRC mismatch
  {
    auto bad = valid_rans;
    bad[28] ^= 0x80u;
    TEST_CHECK(decode_host(bad.data(), bad.size(), out.data(), out.size(), &out_len) == kErrStoredCrc);
  }
  // 5. Orig CRC mismatch (with valid stored CRC)
  {
    auto bad = valid_rans;
    bad[24] ^= 0x01u;
    TEST_CHECK(decode_host(bad.data(), bad.size(), out.data(), out.size(), &out_len) == kErrOrigCrc);
  }
  // 6. Descriptor coverage mismatch (recomputed stored CRC)
  {
    auto bad = valid_rans;
    // Shrink desc[0].byte_len by 1
    detail::write_u64_le(bad.data() + sizeof(NeutrLosslessHeader) + 8u, raw_rans.size() - 1u);
    recompute_stored_crc(bad);
    TEST_CHECK(decode_host(bad.data(), bad.size(), out.data(), out.size(), &out_len) == kErrBadDescs);
  }

  // Offset to chunk 0 data: 48 (hdr) + 24 (desc) + 4 (1 chunk_word) = 76.
  const size_t c0_off = sizeof(NeutrLosslessHeader) + sizeof(NeutrSpanDesc) + 4u;
  TEST_CHECK(valid_rans[c0_off] == 2u);      // mode 2 sparse
  TEST_CHECK(valid_rans[c0_off + 1u] == 5u); // active == 5 (odd)

  // 7. Non-monotonic sparse symbols (duplicate symbol)
  {
    auto bad = valid_rans;
    bad[c0_off + 3u] = bad[c0_off + 2u];
    recompute_stored_crc(bad);
    TEST_CHECK(decode_host(bad.data(), bad.size(), out.data(), out.size(), &out_len) == kErrBadRansTable);
  }
  // 8. Non-zero odd-padding nibble in mode 2 sparse table
  {
    auto bad = valid_rans;
    // active=5 -> syms at +2..+6, packed freqs at +7..+14 (8 bytes), last byte at +14 has high pad nibble
    bad[c0_off + 14u] |= 0x10u;
    recompute_stored_crc(bad);
    TEST_CHECK(decode_host(bad.data(), bad.size(), out.data(), out.size(), &out_len) == kErrBadRansTable);
  }
  // 9. Bad rANS freq sum (!= 4096)
  {
    auto bad = valid_rans;
    bad[c0_off + 7u] ^= 0x01u;
    recompute_stored_crc(bad);
    TEST_CHECK(decode_host(bad.data(), bad.size(), out.data(), out.size(), &out_len) == kErrBadRansTable);
  }
  // 10. Initial rANS state < RANS_L
  {
    auto bad = valid_rans;
    const size_t states_off = c0_off + 15u;
    detail::write_u32_le(bad.data() + states_off, kRansL - 1u);
    recompute_stored_crc(bad);
    TEST_CHECK(decode_host(bad.data(), bad.size(), out.data(), out.size(), &out_len) == kErrBadRansStream);
  }
  // 11. Bad final rANS state (flip bit in word stream) or extra trailing word (wpos != nw)
  {
    auto bad = valid_rans;
    bad.push_back(0u);
    bad.push_back(0u);
    detail::write_u64_le(bad.data() + 16u, bad.size() - sizeof(NeutrLosslessHeader));
    const uint32_t old_cw = detail::read_u32_le(bad.data() + sizeof(NeutrLosslessHeader) + sizeof(NeutrSpanDesc));
    detail::write_u32_le(bad.data() + sizeof(NeutrLosslessHeader) + sizeof(NeutrSpanDesc), old_cw + 2u);
    recompute_stored_crc(bad);
    TEST_CHECK(decode_host(bad.data(), bad.size(), out.data(), out.size(), &out_len) == kErrBadRansStream);
  }

  // Matrix tamper tests (both FP32 and BF16).
  // Build a valid packet with a RAW low_stream chunk holding [piv_r(64), piv_c(64), widths(16384)]
  // plus the exact 4-lane bitstream so we can directly tamper widths, pivots, lane counts, and pad bits.
  auto build_raw_meta_mat_pkt = [&](bool is_bf16,
                                    size_t& out_meta_off,
                                    size_t& out_lu_off,
                                    size_t& out_lanes_off) -> std::vector<uint8_t> {
    SplitMix64 rng(is_bf16 ? 0xBB16u : 0xFF32u);
    std::vector<float> mf(kMatElems, 0.0f);
    for (int r = 0; r < 8; ++r) {
      float u[kMatDim], v[kMatDim];
      for (uint32_t i = 0u; i < kMatDim; ++i) {
        u[i] = rng.next_unit_f32();
        v[i] = rng.next_unit_f32();
      }
      for (uint32_t row = 0u; row < kMatDim; ++row) {
        for (uint32_t col = 0u; col < kMatDim; ++col) {
          mf[row * kMatDim + col] += u[row] * v[col];
        }
      }
    }
    std::vector<uint8_t> raw_m(is_bf16 ? kMatBf16RawBytes : kMatF32RawBytes);
    if (is_bf16) {
      for (uint32_t i = 0u; i < kMatElems; ++i) {
        detail::write_u16_le(raw_m.data() + i * 2u, f32_to_bf16_rn_bits(mf[i]));
      }
    } else {
      std::memcpy(raw_m.data(), mf.data(), raw_m.size());
    }

    std::vector<uint8_t> meta(kMatMetaLowBytes, 0u);
    uint16_t lane_u32s[4] = {};
    std::vector<uint8_t> lane_bytes;
    std::vector<float> work;
    std::vector<uint32_t> seq_res;
    if (is_bf16) {
      detail::encode_matrix_128_host<true>(raw_m.data(), meta.data(), lane_u32s, lane_bytes, work, seq_res);
    } else {
      detail::encode_matrix_128_host<false>(raw_m.data(), meta.data(), lane_u32s, lane_bytes, work, seq_res);
    }

    const NeutrSpanDesc d{
        0u, raw_m.size(),
        static_cast<uint8_t>(is_bf16 ? SpanKind::MatrixBF16_128 : SpanKind::MatrixF32_128),
        0u, 0u, 0u, 0u};

    const size_t stored_bytes = sizeof(NeutrSpanDesc) + 4u + kMatMetaLowBytes + 8u + lane_bytes.size();
    std::vector<uint8_t> pkt(sizeof(NeutrLosslessHeader) + stored_bytes, 0u);
    size_t p = sizeof(NeutrLosslessHeader);
    detail::serialize_desc(pkt.data() + p, d);
    p += sizeof(NeutrSpanDesc);
    detail::write_u32_le(pkt.data() + p, kChunkRawFlag | kMatMetaLowBytes);
    p += 4u;
    out_meta_off = p;
    std::memcpy(pkt.data() + p, meta.data(), kMatMetaLowBytes);
    p += kMatMetaLowBytes;
    out_lu_off = p;
    for (uint32_t l = 0u; l < 4u; ++l) {
      detail::write_u16_le(pkt.data() + p + l * 2u, lane_u32s[l]);
    }
    p += 8u;
    out_lanes_off = p;
    std::memcpy(pkt.data() + p, lane_bytes.data(), lane_bytes.size());

    NeutrLosslessHeader hdr{};
    std::memcpy(hdr.magic, kMagic, 4u);
    hdr.version              = kVersion;
    hdr.flags                = static_cast<uint16_t>(kFlagHasMatrices | (is_bf16 ? kFlagMatrixBf16 : 0u));
    hdr.orig_bytes           = raw_m.size();
    hdr.stored_bytes         = stored_bytes;
    hdr.orig_crc32           = crc32_ieee(raw_m.data(), raw_m.size());
    hdr.stored_crc32         = crc32_ieee(pkt.data() + sizeof(NeutrLosslessHeader), stored_bytes);
    hdr.num_chunks           = 1u;
    hdr.num_mats             = 1u;
    hdr.low_bytes            = kMatMetaLowBytes;
    hdr.transform_desc_count = 1u;
    detail::serialize_header(pkt.data(), hdr);

    // Sanity check: unmodified synthetic packet decodes bit-exact.
    std::vector<uint8_t> chk(raw_m.size(), 0u);
    size_t chk_len = 0u;
    TEST_CHECK(decode_host(pkt.data(), pkt.size(), chk.data(), chk.size(), &chk_len) == kOk);
    TEST_CHECK(chk_len == raw_m.size() && std::memcmp(chk.data(), raw_m.data(), raw_m.size()) == 0);
    return pkt;
  };

  for (int pass = 0; pass < 2; ++pass) {
    const bool is_bf16 = (pass == 1);
    size_t meta_off = 0u, lu_off = 0u, lanes_off = 0u;
    auto valid_mat = build_raw_meta_mat_pkt(is_bf16, meta_off, lu_off, lanes_off);

    std::vector<uint8_t> mout(kMatF32RawBytes, 0u);
    size_t mlen = 0u;

    // 12. Width > max_w (33 for FP32, 17 for BF16)
    {
      auto bad = valid_mat;
      bad[meta_off + kMatPivots * 2u] = is_bf16 ? 17u : 33u;
      recompute_stored_crc(bad);
      TEST_CHECK(decode_host(bad.data(), bad.size(), mout.data(), mout.size(), &mlen) == kErrBadMatrix);
    }
    // 13. Duplicate pivot row
    {
      auto bad = valid_mat;
      bad[meta_off + 1u] = bad[meta_off + 0u];
      recompute_stored_crc(bad);
      TEST_CHECK(decode_host(bad.data(), bad.size(), mout.data(), mout.size(), &mlen) == kErrBadMatrix);
    }
    // 14. Out-of-range pivot col (>= 128)
    {
      auto bad = valid_mat;
      bad[meta_off + kMatPivots] = 128u;
      recompute_stored_crc(bad);
      TEST_CHECK(decode_host(bad.data(), bad.size(), mout.data(), mout.size(), &mlen) == kErrBadMatrix);
    }
    // 15. Lane word count mismatch (add 4 bytes to lane 0 and bump lane_u32s[0] by 1)
    {
      auto bad = valid_mat;
      const uint16_t lu0 = detail::read_u16_le(bad.data() + lu_off);
      detail::write_u16_le(bad.data() + lu_off, static_cast<uint16_t>(lu0 + 1u));
      bad.insert(bad.end(), 4u, 0u);
      detail::write_u64_le(bad.data() + 16u, bad.size() - sizeof(NeutrLosslessHeader));
      recompute_stored_crc(bad);
      TEST_CHECK(decode_host(bad.data(), bad.size(), mout.data(), mout.size(), &mlen) == kErrBadMatrix);
    }
    // 16. Lane word count exceeding MAX_LANE_U32S
    {
      auto bad = valid_mat;
      const uint16_t over = static_cast<uint16_t>((is_bf16 ? kMaxLaneU32sBf16 : kMaxLaneU32sF32) + 1u);
      const uint16_t old_lu0 = detail::read_u16_le(bad.data() + lu_off);
      const size_t extra = static_cast<size_t>(over - old_lu0) * 4u;
      detail::write_u16_le(bad.data() + lu_off, over);
      bad.insert(bad.end(), extra, 0u);
      detail::write_u64_le(bad.data() + 16u, bad.size() - sizeof(NeutrLosslessHeader));
      recompute_stored_crc(bad);
      TEST_CHECK(decode_host(bad.data(), bad.size(), mout.data(), mout.size(), &mlen) == kErrBadMatrix);
    }
    // 17. Trailing non-zero pad bits in lane 0
    {
      auto bad = valid_mat;
      uint32_t lane0_bits = 0u;
      for (uint32_t e = 0u; e < kMatLaneElems; ++e) {
        const uint8_t w = bad[meta_off + kMatPivots * 2u + e * 4u];
        if (w > 1u) lane0_bits += (w - 1u);
      }
      if ((lane0_bits & 31u) == 0u) {
        // Reduce one lane-0 width with w >= 3 by 1 so rem_bits becomes 31 while lane_u32s stays unchanged.
        for (uint32_t e = 0u; e < kMatLaneElems; ++e) {
          uint8_t& w = bad[meta_off + kMatPivots * 2u + e * 4u];
          if (w >= 3u) {
            w -= 1u;
            lane0_bits -= 1u;
            break;
          }
        }
      }
      const uint32_t rem_bits = lane0_bits & 31u;
      const uint16_t lu0 = detail::read_u16_le(bad.data() + lu_off);
      TEST_CHECK(rem_bits != 0u && lu0 > 0u);
      const size_t last_w_off = lanes_off + static_cast<size_t>(lu0 - 1u) * 4u;
      const uint32_t lw = detail::read_u32_le(bad.data() + last_w_off);
      detail::write_u32_le(bad.data() + last_w_off, lw | (1u << rem_bits));
      recompute_stored_crc(bad);
      TEST_CHECK(decode_host(bad.data(), bad.size(), mout.data(), mout.size(), &mlen) == kErrBadMatrix);
    }
    // 18. Truncated lane payload
    {
      auto bad = valid_mat;
      bad.pop_back();
      detail::write_u64_le(bad.data() + 16u, bad.size() - sizeof(NeutrLosslessHeader));
      recompute_stored_crc(bad);
      TEST_CHECK(decode_host(bad.data(), bad.size(), mout.data(), mout.size(), &mlen) == kErrTruncated);
    }
  }
}

static void test_workspace_api_and_stats() {
  using namespace neutr_kv_codec;

  GpuCodecWorkspace ws;
  TEST_CHECK(ws.mode() == CodecMode::OFF);
  TEST_CHECK(!ws.enable_green_ctx_);
  TEST_CHECK(ws.req_codec_sms_ == 8);
  TEST_CHECK(!ws.is_green_ctx_active());
  TEST_CHECK(ws.codec_sms() == 0);

  TEST_CHECK(ws.configure(CodecMode::CPU, false, 4, 0) == kOk);
  TEST_CHECK(ws.mode() == CodecMode::CPU);

  std::vector<uint8_t> raw(32768u, 0x3Cu);
  for (size_t i = 0u; i < raw.size(); i += 64u) raw[i] = static_cast<uint8_t>(i & 0xFFu);

  std::vector<uint8_t> pkt(raw.size() + max_packet_overhead_bytes(2u));
  size_t pkt_len = 0u;
  TEST_CHECK(ws.encode_bytes(raw.data(), raw.size(), nullptr, 0u, pkt.data(), pkt.size(), &pkt_len) == kOk);
  TEST_CHECK(is_ntlk_packet(pkt.data(), pkt_len));
  TEST_CHECK(pkt_len < raw.size());

  auto st = ws.stats();
  TEST_CHECK(st.encode_calls == 1u);
  TEST_CHECK(st.raw_bytes_total == raw.size());
  TEST_CHECK(st.compressed_bytes_total == pkt_len);
  TEST_CHECK(st.literal_fallbacks == 0u);
  TEST_CHECK(st.crc_errors == 0u);

  // Switch workspace to OFF and verify NTLK packets still auto-decode cleanly.
  TEST_CHECK(ws.configure(CodecMode::OFF, false, 4, 0) == kOk);
  TEST_CHECK(ws.mode() == CodecMode::OFF);
  std::vector<uint8_t> dec(raw.size(), 0u);
  size_t dec_len = 0u;
  TEST_CHECK(ws.decode_bytes(pkt.data(), pkt_len, dec.data(), dec.size(), &dec_len) == kOk);
  TEST_CHECK(dec_len == raw.size() && std::memcmp(dec.data(), raw.data(), raw.size()) == 0);
  TEST_CHECK(ws.stats().decode_calls == 1u);

  // Tampered packet must increment crc_errors.
  pkt[pkt_len - 1u] ^= 0xFFu;
  TEST_CHECK(ws.decode_bytes(pkt.data(), pkt_len, dec.data(), dec.size(), &dec_len) == kErrStoredCrc);
  TEST_CHECK(ws.stats().crc_errors == 1u);

  // Idempotent destroy.
  ws.destroy();
  ws.destroy();
  TEST_CHECK(ws.mode() == CodecMode::OFF);
  TEST_CHECK(mode_from_int(0) == CodecMode::OFF);
  TEST_CHECK(mode_from_int(1) == CodecMode::CPU);
  TEST_CHECK(mode_from_int(2) == CodecMode::GPU);
  TEST_CHECK(std::strcmp(mode_name(CodecMode::GPU), "gpu") == 0);
}

static void test_encode_gpu_gathered_host_contract() {
  using namespace neutr_kv_codec;

  GpuCodecWorkspace ws;
  TEST_CHECK(ws.configure(CodecMode::CPU, false, 8, 0) == kOk);

  uint8_t hdr64[64];
  for (size_t i = 0u; i < sizeof(hdr64); ++i) hdr64[i] = static_cast<uint8_t>(i * 3u + 1u);

  std::vector<uint8_t> out(4096u, 0u);
  size_t out_len = 0u;

  // 1. Pure CPU build must reject non-empty DeviceCopyOp with kErrInvalidArg.
  uint8_t dummy_buf[256] = {};
  const DeviceCopyOp dev_op{dummy_buf, 64u, 256u};
  TEST_CHECK(ws.encode_gpu_gathered(hdr64, sizeof(hdr64), &dev_op, 1u, 320u,
                                    nullptr, 0u, out.data(), out.size(), &out_len) == kErrInvalidArg);
  TEST_CHECK(out_len == 0u);

  // 2. Argument & bounds validation.
  TEST_CHECK(ws.encode_gpu_gathered(hdr64, sizeof(hdr64), nullptr, 1u, 320u,
                                    nullptr, 0u, out.data(), out.size(), &out_len) == kErrInvalidArg);
  TEST_CHECK(ws.encode_gpu_gathered(nullptr, sizeof(hdr64), nullptr, 0u, 64u,
                                    nullptr, 0u, out.data(), out.size(), &out_len) == kErrInvalidArg);
  TEST_CHECK(ws.encode_gpu_gathered(hdr64, 128u, nullptr, 0u, 64u,
                                    nullptr, 0u, out.data(), out.size(), &out_len) == kErrInvalidArg);
  TEST_CHECK(ws.encode_gpu_gathered(hdr64, sizeof(hdr64), nullptr, 0u, 64u,
                                    nullptr, 0u, nullptr, out.size(), &out_len) == kErrInvalidArg);
  const DeviceCopyOp overlap_op{dummy_buf, 32u, 64u};
  TEST_CHECK(ws.encode_gpu_gathered(hdr64, sizeof(hdr64), &overlap_op, 1u, 320u,
                                    nullptr, 0u, out.data(), out.size(), &out_len) == kErrInvalidArg);
  const DeviceCopyOp oob_op{dummy_buf, 200u, 200u};
  TEST_CHECK(ws.encode_gpu_gathered(hdr64, sizeof(hdr64), &oob_op, 1u, 320u,
                                    nullptr, 0u, out.data(), out.size(), &out_len) == kErrInvalidArg);

  // 3. Zero-device-op host header gather succeeds and round-trips bit-exact.
  const DeviceCopyOp empty_op{nullptr, 64u, 0u};
  std::vector<uint8_t> big_hdr(2048u, 0x22u);
  for (size_t i = 0u; i < big_hdr.size(); i += 19u) big_hdr[i] = static_cast<uint8_t>(i & 0xFFu);
  TEST_CHECK(ws.encode_gpu_gathered(big_hdr.data(), big_hdr.size(), &empty_op, 1u, big_hdr.size(),
                                    nullptr, 0u, out.data(), out.size(), &out_len) == kOk);
  TEST_CHECK(is_ntlk_packet(out.data(), out_len));
  std::vector<uint8_t> dec(big_hdr.size(), 0u);
  size_t dec_len = 0u;
  TEST_CHECK(decode_host(out.data(), out_len, dec.data(), dec.size(), &dec_len) == kOk);
  TEST_CHECK(dec_len == big_hdr.size() && std::memcmp(dec.data(), big_hdr.data(), big_hdr.size()) == 0);

  // 4. Multi-segment GF(2) CRC32 combine equivalence matching GPU stored_crc32 assembly.
  SplitMix64 rng(0x53544F5245444352ull);
  std::vector<uint8_t> seg_a(512u), seg_b(131072u + 73u), seg_c(128u), seg_d(98304u + 12u);
  for (auto& x : seg_a) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
  for (auto& x : seg_b) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
  for (auto& x : seg_c) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
  for (auto& x : seg_d) x = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
  std::vector<uint8_t> joined;
  joined.insert(joined.end(), seg_a.begin(), seg_a.end());
  joined.insert(joined.end(), seg_b.begin(), seg_b.end());
  joined.insert(joined.end(), seg_c.begin(), seg_c.end());
  joined.insert(joined.end(), seg_d.begin(), seg_d.end());
  const uint32_t full_crc = crc32_ieee(joined.data(), joined.size());
  uint32_t comb = crc32_ieee(seg_a.data(), seg_a.size());
  comb = crc32_combine(comb, crc32_ieee(seg_b.data(), seg_b.size()), seg_b.size());
  comb = crc32_combine(comb, crc32_ieee(seg_c.data(), seg_c.size()), seg_c.size());
  comb = crc32_combine(comb, crc32_ieee(seg_d.data(), seg_d.size()), seg_d.size());
  TEST_CHECK(comb == full_crc);

  ws.destroy();
}

static void test_validate_ntlk_envelope() {
  using namespace neutr_kv_codec;

  constexpr uint64_t kForged64GiB = 64ULL << 30;
  uint8_t dummy[sizeof(NeutrLosslessHeader)] = {};
  NeutrLosslessHeader hdr{};

  // Null / short buffer checks.
  TEST_CHECK(validate_ntlk_envelope(nullptr, sizeof(dummy), &hdr) == kErrInvalidArg);
  TEST_CHECK(validate_ntlk_envelope(dummy, sizeof(dummy), nullptr) == kErrInvalidArg);
  TEST_CHECK(validate_ntlk_envelope(dummy, sizeof(NeutrLosslessHeader) - 1u, &hdr) == kErrTruncated);

  // Build valid compressed and literal reference packets.
  std::vector<uint8_t> raw(16384u, 0x2Au);
  for (size_t i = 0u; i < raw.size(); i += 17u) raw[i] = static_cast<uint8_t>(i & 0xFFu);
  std::vector<uint8_t> valid_comp(raw.size() + max_packet_overhead_bytes(2u));
  size_t valid_comp_len = 0u;
  bool was_lit = true;
  TEST_CHECK(encode_host(raw.data(), raw.size(), nullptr, 0u,
                         valid_comp.data(), valid_comp.size(), &valid_comp_len, &was_lit) == kOk);
  TEST_CHECK(!was_lit);
  valid_comp.resize(valid_comp_len);

  TEST_CHECK(validate_ntlk_envelope(valid_comp.data(), valid_comp.size(), &hdr) == kOk);
  TEST_CHECK(hdr.orig_bytes == raw.size());
  TEST_CHECK(hdr.stored_bytes == valid_comp.size() - sizeof(NeutrLosslessHeader));

  // Valid empty literal packet (48 bytes).
  std::vector<uint8_t> empty_lit(sizeof(NeutrLosslessHeader), 0u);
  size_t empty_len = 0u;
  TEST_CHECK(encode_host(nullptr, 0u, nullptr, 0u,
                         empty_lit.data(), empty_lit.size(), &empty_len) == kOk);
  TEST_CHECK(empty_len == sizeof(NeutrLosslessHeader));
  TEST_CHECK(validate_ntlk_envelope(empty_lit.data(), empty_lit.size(), &hdr) == kOk);
  TEST_CHECK(hdr.orig_bytes == 0u && hdr.stored_bytes == 0u && (hdr.flags & kFlagLiteral) != 0u);

  // Forged 48-byte packet claiming orig_bytes = 64 GiB (literal, stored_bytes = 0, valid CRC 0).
  // Must reject with zero heap allocation and leave out_hdr untouched.
  {
    std::vector<uint8_t> forged(sizeof(NeutrLosslessHeader), 0u);
    NeutrLosslessHeader fh{};
    std::memcpy(fh.magic, kMagic, 4u);
    fh.version      = kVersion;
    fh.flags        = kFlagLiteral;
    fh.orig_bytes   = kForged64GiB;
    fh.stored_bytes = 0u;
    fh.orig_crc32   = 0u;
    fh.stored_crc32 = 0u;
    detail::serialize_header(forged.data(), fh);

    NeutrLosslessHeader out_h{};
    out_h.orig_bytes = 0x12345678ULL;
    TEST_CHECK(validate_ntlk_envelope(forged.data(), forged.size(), &out_h) == kErrBadHeader);
    TEST_CHECK(out_h.orig_bytes == 0x12345678ULL);

    size_t written = 99u;
    uint8_t small_sink = 0u;
    TEST_CHECK(decode_host(forged.data(), forged.size(), &small_sink,
                           static_cast<size_t>(kForged64GiB), &written) == kErrBadHeader);
    TEST_CHECK(written == 0u);
  }

  // Forged 48-byte packet claiming stored_bytes = 64 GiB and orig_bytes = 64 GiB.
  {
    std::vector<uint8_t> forged(sizeof(NeutrLosslessHeader), 0u);
    NeutrLosslessHeader fh{};
    std::memcpy(fh.magic, kMagic, 4u);
    fh.version      = kVersion;
    fh.flags        = kFlagLiteral;
    fh.orig_bytes   = kForged64GiB;
    fh.stored_bytes = kForged64GiB;
    detail::serialize_header(forged.data(), fh);
    TEST_CHECK(validate_ntlk_envelope(forged.data(), forged.size(), &hdr) == kErrTruncated);
    size_t written = 99u;
    uint8_t small_sink = 0u;
    TEST_CHECK(decode_host(forged.data(), forged.size(), &small_sink,
                           static_cast<size_t>(kForged64GiB), &written) == kErrTruncated);
    TEST_CHECK(written == 0u);
  }

  // Forged 48-byte non-literal packet claiming orig_bytes = 64 GiB with valid empty CRC.
  {
    std::vector<uint8_t> forged(sizeof(NeutrLosslessHeader), 0u);
    NeutrLosslessHeader fh{};
    std::memcpy(fh.magic, kMagic, 4u);
    fh.version              = kVersion;
    fh.flags                = 0u;
    fh.orig_bytes           = kForged64GiB;
    fh.stored_bytes         = 0u;
    fh.stored_crc32         = 0u;
    fh.num_chunks           = 1u;
    fh.low_bytes            = 65536u;
    fh.transform_desc_count = 1u;
    detail::serialize_header(forged.data(), fh);
    TEST_CHECK(validate_ntlk_envelope(forged.data(), forged.size(), &hdr) == kErrBadHeader);
  }

  // Forged small non-literal packet with valid CRC, orig_bytes = 64 GiB, low_bytes = 65536.
  {
    std::vector<uint8_t> forged(sizeof(NeutrLosslessHeader) + 32u, 0u);
    NeutrLosslessHeader fh{};
    std::memcpy(fh.magic, kMagic, 4u);
    fh.version              = kVersion;
    fh.flags                = 0u;
    fh.orig_bytes           = kForged64GiB;
    fh.stored_bytes         = 32u;
    fh.num_chunks           = 1u;
    fh.low_bytes            = 65536u;
    fh.transform_desc_count = 1u;
    detail::serialize_header(forged.data(), fh);
    recompute_stored_crc(forged);
    TEST_CHECK(validate_ntlk_envelope(forged.data(), forged.size(), &hdr) == kErrBadHeader);
  }

  // Forged non-literal packet whose transform_desc_count overflows stored_bytes.
  {
    std::vector<uint8_t> forged(sizeof(NeutrLosslessHeader) + 32u, 0u);
    NeutrLosslessHeader fh{};
    std::memcpy(fh.magic, kMagic, 4u);
    fh.version              = kVersion;
    fh.flags                = 0u;
    fh.orig_bytes           = 4096u;
    fh.stored_bytes         = 32u;
    fh.num_chunks           = 1u;
    fh.low_bytes            = 4096u;
    fh.transform_desc_count = 4u;  // 4 * 24 = 96 > 32
    detail::serialize_header(forged.data(), fh);
    recompute_stored_crc(forged);
    TEST_CHECK(validate_ntlk_envelope(forged.data(), forged.size(), &hdr) == kErrTruncated);
  }

  // Mismatched stored_bytes (packet truncated or padded by 1 byte).
  TEST_CHECK(validate_ntlk_envelope(valid_comp.data(), valid_comp.size() - 1u, &hdr) == kErrTruncated);
  {
    auto padded = valid_comp;
    padded.push_back(0u);
    TEST_CHECK(validate_ntlk_envelope(padded.data(), padded.size(), &hdr) == kErrTruncated);
  }
  {
    auto bad_sb = valid_comp;
    detail::write_u64_le(bad_sb.data() + 16u, (valid_comp.size() - sizeof(NeutrLosslessHeader)) - 1u);
    TEST_CHECK(validate_ntlk_envelope(bad_sb.data(), bad_sb.size(), &hdr) == kErrTruncated);
  }

  // Exact CRC failure (header stored_crc32 bit flip AND payload bit flip).
  {
    auto bad_crc_hdr = valid_comp;
    bad_crc_hdr[28] ^= 0x01u;
    TEST_CHECK(validate_ntlk_envelope(bad_crc_hdr.data(), bad_crc_hdr.size(), &hdr) == kErrStoredCrc);
  }
  {
    auto bad_crc_pay = valid_comp;
    bad_crc_pay.back() ^= 0x01u;
    TEST_CHECK(validate_ntlk_envelope(bad_crc_pay.data(), bad_crc_pay.size(), &hdr) == kErrStoredCrc);
  }

  // Magic, version, and unknown flags rejection.
  {
    auto bad_magic = valid_comp;
    bad_magic[3] ^= 0x01u;
    TEST_CHECK(validate_ntlk_envelope(bad_magic.data(), bad_magic.size(), &hdr) == kErrBadMagic);
  }
  {
    auto bad_ver = valid_comp;
    detail::write_u16_le(bad_ver.data() + 4u, 99u);
    TEST_CHECK(validate_ntlk_envelope(bad_ver.data(), bad_ver.size(), &hdr) == kErrBadVersion);
  }
  {
    auto bad_flags = valid_comp;
    detail::write_u16_le(bad_flags.data() + 6u, 0x8000u);
    TEST_CHECK(validate_ntlk_envelope(bad_flags.data(), bad_flags.size(), &hdr) == kErrBadHeader);
  }
}

}  // namespace

int main() {
  test_crc32_and_combine();
  test_granlund_montgomery_div();
  test_order_zigzag_bijections();
  test_fp32_matrix_128();
  test_bf16_matrix_128();
  test_transforms_and_multispan();
  test_rans32_modes_and_hamilton();
  test_fail_closed_tamper_suite();
  test_workspace_api_and_stats();
  test_encode_gpu_gathered_host_contract();
  test_validate_ntlk_envelope();

  if (g_failures != 0) {
    std::fprintf(stderr, "[test_lossless_kv_codec] FAILED (%d check(s) failed)\n", g_failures);
    return 1;
  }
  std::fprintf(stderr, "[test_lossless_kv_codec] PASS (all checks succeeded)\n");
  return 0;
}
