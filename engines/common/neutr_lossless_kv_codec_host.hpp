// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// neutr_lossless_kv_codec_host.hpp — Pure-Host Bit-Exact Lossless KV Codec
// =============================================================================
// Header-only C++17/C++20 host reference implementation of the native NeuTR
// `NTLK` v1 lossless KV checkpoint and state wire format.
//
// Zero CUDA, HIP, or engine-specific headers. Bit-for-bit identical to the
// CUDA GPU implementation (`neutr_lossless_kv_codec_gpu.cu`) across all
// IEEE-754 inputs (+/-0.0, +/-Inf, subnormals, qNaN/sNaN payloads, and all
// 65,536 BF16 bit patterns).
//
// Pipeline components:
//   - Self-describing `NeutrSpanDesc` table (`Bytes`, `ByteShuffle2`,
//     `ByteShuffle4`, `PageSplit`, `MatrixF32_128`, `MatrixBF16_128`).
//   - 64-pivot low-rank Schur-complement predictor for 128x128 FP32 and BF16
//     recurrent state matrices with order-preserving zigzag residuals,
//     per-element bit-widths (`0..32` F32 / `0..16` BF16) compressed in
//     `low_stream`, and implicit-MSB 4-lane bit-packing (`MAX_LANE_U32S = 3968`
//     for F32, `1920` for BF16).
//   - 32-way warp-interleaved 12-bit static rANS (`PROB_BITS=12`,
//     `RANS_L=65536`, 64 KiB chunks) with Hamilton largest-remainder
//     normalization and modes 1 (RLE), 2 (sparse), 3 (dense), and RAW.
//   - IEEE 802.3 CRC32 (slicing-by-8 + GF(2) `crc32_combine`) with fail-closed
//     verification of both `stored_crc32` and `orig_crc32`.
// =============================================================================
#pragma once

#if defined(__clang__) && !defined(__CUDA__)
#  pragma STDC FP_CONTRACT OFF
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace neutr_kv_codec {

// =============================================================================
// Wire Format Constants, Error Codes, and POD Structures
// =============================================================================

static constexpr uint8_t  kMagic[4]           = {'N', 'T', 'L', 'K'};
static constexpr uint16_t kVersion            = 1u;

static constexpr uint16_t kFlagLiteral        = 1u << 0;
static constexpr uint16_t kFlagHasMatrices    = 1u << 1;
static constexpr uint16_t kFlagMatrixBf16     = 1u << 2;
static constexpr uint16_t kFlagValidMask      = kFlagLiteral | kFlagHasMatrices | kFlagMatrixBf16;

static constexpr uint32_t kChunkBytes         = 65536u;
static constexpr uint32_t kProbBits           = 12u;
static constexpr uint32_t kProbScale          = 1u << kProbBits;  // 4096
static constexpr uint32_t kRansL              = 1u << 16;         // 65536
static constexpr uint32_t kRansLanes          = 32u;
static constexpr uint32_t kChunkRawFlag       = 0x80000000u;
static constexpr uint32_t kSparseMaxActive    = 150u;
static constexpr uint32_t kSmallChunkRawMax   = 132u;

static constexpr uint32_t kMatDim             = 128u;
static constexpr uint32_t kMatElems           = kMatDim * kMatDim;  // 16384
static constexpr uint32_t kMatLaneElems       = kMatElems / 4u;     // 4096
static constexpr uint32_t kMatPivots          = 64u;
static constexpr uint32_t kMatMetaLowBytes    = kMatPivots * 2u + kMatElems;  // 16512 B (piv_r + piv_c + widths)
static constexpr uint32_t kMatF32RawBytes     = kMatElems * 4u;     // 65536
static constexpr uint32_t kMatBf16RawBytes    = kMatElems * 2u;     // 32768
static constexpr uint32_t kMaxLaneU32sF32     = 3968u;              // 4096 * 31 / 32 exact
static constexpr uint32_t kMaxLaneU32sBf16    = 1920u;              // 4096 * 15 / 32 exact
static constexpr uint32_t kMaxSpanDescs       = 65536u;

static constexpr uint32_t kSanitizeExpMin     = 77u;
static constexpr uint32_t kSanitizeExpMax     = 177u;
static constexpr uint32_t kPivotExpMin        = 20u;
static constexpr uint32_t kPivotExpMax        = 220u;
static constexpr uint32_t kScaleExpMax        = 135u;  // biased exponent 135 covers [256.0, 512.0)

enum ErrorCode : int32_t {
  kOk                 =   0,
  kErrInvalidArg      =  -1,
  kErrBufSmall        =  -2,
  kErrBadMagic        =  -3,
  kErrBadVersion      =  -4,
  kErrBadHeader       =  -5,
  kErrTruncated       =  -6,
  kErrStoredCrc       =  -7,
  kErrOrigCrc         =  -8,
  kErrBadDescs        =  -9,
  kErrBadRansTable    = -10,
  kErrBadRansStream   = -11,
  kErrBadMatrix       = -12,
  kErrUnsupported     = -13,
  kErrGpuRuntime      = -14,
};

enum class SpanKind : uint8_t {
  Bytes          = 0,
  ByteShuffle2   = 1,
  ByteShuffle4   = 2,
  PageSplit      = 3,
  MatrixF32_128  = 4,
  MatrixBF16_128 = 5,
};

struct NeutrLosslessHeader {
  uint8_t  magic[4];
  uint16_t version;
  uint16_t flags;
  uint64_t orig_bytes;
  uint64_t stored_bytes;
  uint32_t orig_crc32;
  uint32_t stored_crc32;
  uint32_t num_chunks;
  uint32_t num_mats;
  uint32_t low_bytes;
  uint32_t transform_desc_count;
};
static_assert(sizeof(NeutrLosslessHeader) == 48, "NeutrLosslessHeader must be 48 bytes");

struct NeutrSpanDesc {
  uint64_t byte_offset;
  uint64_t byte_len;
  uint8_t  kind;
  uint8_t  scale_w;
  uint16_t cols;
  uint16_t stride;
  uint16_t block_bytes;
};
static_assert(sizeof(NeutrSpanDesc) == 24, "NeutrSpanDesc must be 24 bytes");

// =============================================================================
// Little-Endian Serialization Helpers (Alignment-Safe & Strict-Aliasing-Safe)
// =============================================================================

namespace detail {

static inline uint16_t read_u16_le(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                               (static_cast<uint16_t>(p[1]) << 8));
}

static inline uint32_t read_u32_le(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

static inline uint64_t read_u64_le(const uint8_t* p) noexcept {
  return static_cast<uint64_t>(read_u32_le(p)) |
         (static_cast<uint64_t>(read_u32_le(p + 4)) << 32);
}

static inline void write_u16_le(uint8_t* p, uint16_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

static inline void write_u32_le(uint8_t* p, uint32_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

static inline void write_u64_le(uint8_t* p, uint64_t v) noexcept {
  write_u32_le(p, static_cast<uint32_t>(v & 0xFFFFFFFFu));
  write_u32_le(p + 4, static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFu));
}

static inline void serialize_header(uint8_t* out, const NeutrLosslessHeader& h) noexcept {
  out[0] = h.magic[0];
  out[1] = h.magic[1];
  out[2] = h.magic[2];
  out[3] = h.magic[3];
  write_u16_le(out + 4,  h.version);
  write_u16_le(out + 6,  h.flags);
  write_u64_le(out + 8,  h.orig_bytes);
  write_u64_le(out + 16, h.stored_bytes);
  write_u32_le(out + 24, h.orig_crc32);
  write_u32_le(out + 28, h.stored_crc32);
  write_u32_le(out + 32, h.num_chunks);
  write_u32_le(out + 36, h.num_mats);
  write_u32_le(out + 40, h.low_bytes);
  write_u32_le(out + 44, h.transform_desc_count);
}

static inline void deserialize_header(const uint8_t* in, NeutrLosslessHeader& h) noexcept {
  h.magic[0]             = in[0];
  h.magic[1]             = in[1];
  h.magic[2]             = in[2];
  h.magic[3]             = in[3];
  h.version              = read_u16_le(in + 4);
  h.flags                = read_u16_le(in + 6);
  h.orig_bytes           = read_u64_le(in + 8);
  h.stored_bytes         = read_u64_le(in + 16);
  h.orig_crc32           = read_u32_le(in + 24);
  h.stored_crc32         = read_u32_le(in + 28);
  h.num_chunks           = read_u32_le(in + 32);
  h.num_mats             = read_u32_le(in + 36);
  h.low_bytes            = read_u32_le(in + 40);
  h.transform_desc_count = read_u32_le(in + 44);
}

static inline void serialize_desc(uint8_t* out, const NeutrSpanDesc& d) noexcept {
  write_u64_le(out + 0, d.byte_offset);
  write_u64_le(out + 8, d.byte_len);
  out[16] = d.kind;
  out[17] = d.scale_w;
  write_u16_le(out + 18, d.cols);
  write_u16_le(out + 20, d.stride);
  write_u16_le(out + 22, d.block_bytes);
}

static inline void deserialize_desc(const uint8_t* in, NeutrSpanDesc& d) noexcept {
  d.byte_offset = read_u64_le(in + 0);
  d.byte_len    = read_u64_le(in + 8);
  d.kind        = in[16];
  d.scale_w     = in[17];
  d.cols        = read_u16_le(in + 18);
  d.stride      = read_u16_le(in + 20);
  d.block_bytes = read_u16_le(in + 22);
}

static inline uint32_t f32_to_bits(float f) noexcept {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

static inline float bits_to_f32(uint32_t u) noexcept {
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static inline uint32_t clz_u32_nonzero(uint32_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  return static_cast<uint32_t>(__builtin_clz(x));
#else
  uint32_t n = 0u;
  if ((x & 0xFFFF0000u) == 0u) { n += 16u; x <<= 16; }
  if ((x & 0xFF000000u) == 0u) { n += 8u;  x <<= 8;  }
  if ((x & 0xF0000000u) == 0u) { n += 4u;  x <<= 4;  }
  if ((x & 0xC0000000u) == 0u) { n += 2u;  x <<= 2;  }
  if ((x & 0x80000000u) == 0u) { n += 1u; }
  return n;
#endif
}

static inline uint32_t bit_width_u32(uint32_t x) noexcept {
  return (x == 0u) ? 0u : (32u - clz_u32_nonzero(x));
}

// =============================================================================
// IEEE 802.3 CRC32 (Slicing-by-8 + GF(2) Matrix Combine)
// =============================================================================

struct Crc32Tables {
  uint32_t t[8][256];
};

static inline const Crc32Tables& crc32_tables() noexcept {
  static const Crc32Tables tbl = []() {
    Crc32Tables out{};
    for (uint32_t i = 0u; i < 256u; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      }
      out.t[0][i] = c;
    }
    for (int s = 1; s < 8; ++s) {
      for (uint32_t i = 0u; i < 256u; ++i) {
        const uint32_t prev = out.t[s - 1][i];
        out.t[s][i] = out.t[0][prev & 0xFFu] ^ (prev >> 8);
      }
    }
    return out;
  }();
  return tbl;
}

static inline uint32_t gf2_matrix_times(const uint32_t* mat, uint32_t vec) noexcept {
  uint32_t sum = 0u;
  int idx = 0;
  while (vec != 0u) {
    if (vec & 1u) sum ^= mat[idx];
    vec >>= 1;
    ++idx;
  }
  return sum;
}

static inline void gf2_matrix_square(uint32_t* square, const uint32_t* mat) noexcept {
  for (int n = 0; n < 32; ++n) {
    square[n] = gf2_matrix_times(mat, mat[n]);
  }
}

}  // namespace detail

// =============================================================================
// Public Header-Inspection & CRC32 Helpers
// =============================================================================

static inline bool is_ntlk_packet(const uint8_t* buf, size_t len) noexcept {
  return buf != nullptr && len >= sizeof(NeutrLosslessHeader) &&
         buf[0] == kMagic[0] && buf[1] == kMagic[1] &&
         buf[2] == kMagic[2] && buf[3] == kMagic[3];
}

static inline size_t max_packet_overhead_bytes(uint32_t max_descs = 64u) noexcept {
  return sizeof(NeutrLosslessHeader) +
         static_cast<size_t>(max_descs) * sizeof(NeutrSpanDesc) + 64u;
}

static inline int32_t inspect_ntlk_header(const uint8_t* buf, size_t len,
                                          NeutrLosslessHeader* out_hdr) noexcept {
  if (!buf || !out_hdr) return kErrInvalidArg;
  if (len < sizeof(NeutrLosslessHeader)) return kErrTruncated;
  detail::deserialize_header(buf, *out_hdr);
  if (out_hdr->magic[0] != kMagic[0] || out_hdr->magic[1] != kMagic[1] ||
      out_hdr->magic[2] != kMagic[2] || out_hdr->magic[3] != kMagic[3]) {
    return kErrBadMagic;
  }
  if (out_hdr->version != kVersion) return kErrBadVersion;
  if ((out_hdr->flags & ~kFlagValidMask) != 0u) return kErrBadHeader;
  return kOk;
}

static inline uint32_t crc32_ieee(const uint8_t* data, size_t len,
                                  uint32_t init_crc = 0u) noexcept {
  if (!data || len == 0u) return init_crc;
  const auto& tbl = detail::crc32_tables().t;
  uint32_t crc = init_crc ^ 0xFFFFFFFFu;
  size_t i = 0u;
  while (i + 8u <= len) {
    const uint32_t lo = detail::read_u32_le(data + i) ^ crc;
    const uint32_t hi = detail::read_u32_le(data + i + 4u);
    crc = tbl[7][lo & 0xFFu] ^
          tbl[6][(lo >> 8) & 0xFFu] ^
          tbl[5][(lo >> 16) & 0xFFu] ^
          tbl[4][(lo >> 24) & 0xFFu] ^
          tbl[3][hi & 0xFFu] ^
          tbl[2][(hi >> 8) & 0xFFu] ^
          tbl[1][(hi >> 16) & 0xFFu] ^
          tbl[0][(hi >> 24) & 0xFFu];
    i += 8u;
  }
  while (i < len) {
    crc = tbl[0][(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    ++i;
  }
  return crc ^ 0xFFFFFFFFu;
}

static inline uint32_t crc32_combine(uint32_t crc1, uint32_t crc2,
                                     uint64_t len2) noexcept {
  if (len2 == 0u) return crc1;
  uint32_t odd[32];
  uint32_t even[32];

  odd[0] = 0xEDB88320u;
  uint32_t row = 1u;
  for (int n = 1; n < 32; ++n) {
    odd[n] = row;
    row <<= 1;
  }
  detail::gf2_matrix_square(even, odd);
  detail::gf2_matrix_square(odd, even);

  uint64_t rem = len2;
  do {
    detail::gf2_matrix_square(even, odd);
    if (rem & 1u) {
      crc1 = detail::gf2_matrix_times(even, crc1);
    }
    rem >>= 1;
    if (rem == 0u) break;

    detail::gf2_matrix_square(odd, even);
    if (rem & 1u) {
      crc1 = detail::gf2_matrix_times(odd, crc1);
    }
    rem >>= 1;
  } while (rem != 0u);

  return crc1 ^ crc2;
}

// Pre-allocation envelope validation with zero heap allocations.
// Verifies header magic/version/flags, exact stored_bytes length match,
// stored_crc32 over the payload, literal invariants, and non-literal structural
// header bounds before callers allocate output buffers of size hdr.orig_bytes.
inline int32_t validate_ntlk_envelope(const uint8_t* in_buf, size_t in_bytes,
                                      NeutrLosslessHeader* out_hdr) noexcept {
  if (!in_buf || !out_hdr) return kErrInvalidArg;
  if (in_bytes < sizeof(NeutrLosslessHeader)) return kErrTruncated;

  NeutrLosslessHeader hdr{};
  const int32_t hrc = inspect_ntlk_header(in_buf, in_bytes, &hdr);
  if (hrc != kOk) return hrc;

  const size_t avail_payload = in_bytes - sizeof(NeutrLosslessHeader);
  if (hdr.stored_bytes != static_cast<uint64_t>(avail_payload)) {
    return kErrTruncated;
  }

  const uint8_t* payload = in_buf + sizeof(NeutrLosslessHeader);
  const size_t stored_bytes = static_cast<size_t>(hdr.stored_bytes);
  if (crc32_ieee(payload, stored_bytes) != hdr.stored_crc32) {
    return kErrStoredCrc;
  }

  if ((hdr.flags & kFlagLiteral) != 0u) {
    if (hdr.flags != kFlagLiteral ||
        hdr.orig_bytes != hdr.stored_bytes ||
        hdr.orig_crc32 != hdr.stored_crc32 ||
        hdr.num_chunks != 0u || hdr.num_mats != 0u ||
        hdr.low_bytes != 0u || hdr.transform_desc_count != 0u) {
      return kErrBadHeader;
    }
    *out_hdr = hdr;
    return kOk;
  }

  if (hdr.orig_bytes == 0u) return kErrBadHeader;
  if (hdr.transform_desc_count == 0u || hdr.transform_desc_count > kMaxSpanDescs) {
    return kErrBadDescs;
  }

  const uint32_t expected_chunks =
      (hdr.low_bytes == 0u)
          ? 0u
          : static_cast<uint32_t>(
                (static_cast<uint64_t>(hdr.low_bytes) + kChunkBytes - 1u) / kChunkBytes);
  if (hdr.num_chunks != expected_chunks) return kErrBadHeader;

  const bool flag_has_mats = (hdr.flags & kFlagHasMatrices) != 0u;
  const bool flag_bf16     = (hdr.flags & kFlagMatrixBf16) != 0u;
  if (flag_has_mats != (hdr.num_mats > 0u) || (flag_bf16 && hdr.num_mats == 0u)) {
    return kErrBadHeader;
  }

  const uint64_t mat_meta_bytes =
      static_cast<uint64_t>(hdr.num_mats) * static_cast<uint64_t>(kMatMetaLowBytes);
  if (mat_meta_bytes > static_cast<uint64_t>(hdr.low_bytes)) {
    return kErrBadHeader;
  }
  const uint64_t non_mat_low = static_cast<uint64_t>(hdr.low_bytes) - mat_meta_bytes;
  const uint64_t min_mat_raw =
      static_cast<uint64_t>(hdr.num_mats) *
      static_cast<uint64_t>(flag_bf16 ? kMatBf16RawBytes : kMatF32RawBytes);
  const uint64_t max_mat_raw =
      static_cast<uint64_t>(hdr.num_mats) * static_cast<uint64_t>(kMatF32RawBytes);
  if (hdr.orig_bytes < non_mat_low + min_mat_raw ||
      hdr.orig_bytes > non_mat_low + max_mat_raw) {
    return kErrBadHeader;
  }

  const uint64_t desc_bytes =
      static_cast<uint64_t>(hdr.transform_desc_count) * sizeof(NeutrSpanDesc);
  const uint64_t cw_bytes =
      static_cast<uint64_t>(hdr.num_chunks) * sizeof(uint32_t);
  const uint64_t ml_bytes =
      static_cast<uint64_t>(hdr.num_mats) * 4u * sizeof(uint16_t);
  const uint64_t min_chunk_blob = static_cast<uint64_t>(hdr.num_chunks);
  if (desc_bytes + cw_bytes + min_chunk_blob + ml_bytes > hdr.stored_bytes) {
    return kErrTruncated;
  }

  *out_hdr = hdr;
  return kOk;
}

// =============================================================================
// Bit-Exact Order-Preserving Zigzag Residuals & Float Math
// =============================================================================

static inline uint32_t order_u32(uint32_t u) noexcept {
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static inline uint32_t unorder_u32(uint32_t o) noexcept {
  return (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
}

static inline uint32_t residual_u32(uint32_t actual_bits, uint32_t pred_bits) noexcept {
  const uint32_t diff = order_u32(actual_bits) - order_u32(pred_bits);
  return (diff << 1) ^ (0u - (diff >> 31));
}

static inline uint32_t restore_u32(uint32_t pred_bits, uint32_t res) noexcept {
  const uint32_t diff = (res >> 1) ^ (0u - (res & 1u));
  return unorder_u32(order_u32(pred_bits) + diff);
}

static inline uint16_t order_u16(uint16_t u) noexcept {
  return (u & 0x8000u) ? static_cast<uint16_t>(~u) : static_cast<uint16_t>(u ^ 0x8000u);
}

static inline uint16_t unorder_u16(uint16_t o) noexcept {
  return (o & 0x8000u) ? static_cast<uint16_t>(o ^ 0x8000u) : static_cast<uint16_t>(~o);
}

static inline uint16_t residual_u16(uint16_t actual_bits, uint16_t pred_bits) noexcept {
  const uint16_t diff = static_cast<uint16_t>(order_u16(actual_bits) - order_u16(pred_bits));
  const uint32_t d = static_cast<uint32_t>(diff);
  const uint32_t s = (d & 0x8000u) ? 0xFFFFu : 0u;
  return static_cast<uint16_t>(((d << 1) ^ s) & 0xFFFFu);
}

static inline uint16_t restore_u16(uint16_t pred_bits, uint16_t res) noexcept {
  const uint32_t z = static_cast<uint32_t>(res);
  const uint32_t s = (z & 1u) ? 0xFFFFu : 0u;
  const uint16_t diff = static_cast<uint16_t>(((z >> 1) ^ s) & 0xFFFFu);
  return unorder_u16(static_cast<uint16_t>(order_u16(pred_bits) + diff));
}

static inline uint16_t f32_to_bf16_rn_bits(float f) noexcept {
  uint32_t bits = detail::f32_to_bits(f);
  if ((bits & 0x7F800000u) == 0x7F800000u) {
    if ((bits & 0x007FFFFFu) != 0u) {
      return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>(bits >> 16);
  }
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x00007FFFu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

static inline float sanitize_f32_bits(uint32_t u) noexcept {
  const uint32_t exp = (u >> 23) & 0xFFu;
  if (exp < kSanitizeExpMin || exp > kSanitizeExpMax) return 0.0f;
  return detail::bits_to_f32(u);
}

static inline float sanitize_bf16_bits(uint16_t b) noexcept {
  return sanitize_f32_bits(static_cast<uint32_t>(b) << 16);
}

namespace detail {

static inline bool is_valid_pivot(float d) noexcept {
  const uint32_t exp = (f32_to_bits(d) >> 23) & 0xFFu;
  return (exp >= kPivotExpMin && exp <= kPivotExpMax);
}

static inline float guard_vec_elem(float v) noexcept {
  const uint32_t exp = (f32_to_bits(v) >> 23) & 0xFFu;
  if (exp > kPivotExpMax) return 0.0f;
  return v;
}

static inline float safe_pivot_scale(float l_val, float d_val) noexcept {
  if (!is_valid_pivot(d_val)) return 0.0f;
  const uint32_t l_exp = (f32_to_bits(l_val) >> 23) & 0xFFu;
  if (l_exp == 0u || l_exp > kPivotExpMax) return 0.0f;
  const float sc = l_val / d_val;
  const uint32_t sc_exp = (f32_to_bits(sc) >> 23) & 0xFFu;
  if (sc_exp > kScaleExpMax) return 0.0f;
  return sc;
}

// =============================================================================
// Granlund-Montgomery Exact 32-Bit Unsigned Division by Frequency f in [1..4095]
// =============================================================================

struct RansDivRecip {
  uint32_t m;
  uint8_t  sh1;
  uint8_t  sh2;
};

static inline RansDivRecip make_rans_recip(uint32_t d) noexcept {
  if (d <= 1u) {
    return RansDivRecip{0u, 0u, 0u};
  }
  const uint32_t l = 32u - clz_u32_nonzero(d - 1u);
  const uint64_t num = (1ull << 32) * ((1ull << l) - static_cast<uint64_t>(d));
  const uint32_t m = static_cast<uint32_t>((num / static_cast<uint64_t>(d)) + 1ull);
  return RansDivRecip{m, 1u, static_cast<uint8_t>(l - 1u)};
}

static inline uint32_t umulhi_u32(uint32_t a, uint32_t b) noexcept {
  return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
}

static inline uint32_t rans_div_u32(uint32_t n, const RansDivRecip& r) noexcept {
  const uint32_t t = umulhi_u32(n, r.m);
  return (((n - t) >> r.sh1) + t) >> r.sh2;
}

// =============================================================================
// Descriptor Validation & Span Transforms
// =============================================================================

struct ValidatedLayout {
  uint64_t non_mat_low_bytes = 0u;
  uint64_t total_low_bytes   = 0u;
  uint32_t num_mats          = 0u;
  bool     has_mat_bf16      = false;
};

static inline int32_t validate_descs(const NeutrSpanDesc* descs, uint32_t ndescs,
                                     uint64_t orig_bytes, ValidatedLayout& out) noexcept {
  out = ValidatedLayout{};
  if (ndescs > kMaxSpanDescs) return kErrBadDescs;
  if (orig_bytes == 0u) {
    return (ndescs == 0u) ? kOk : kErrBadDescs;
  }
  if (!descs || ndescs == 0u) return kErrBadDescs;

  uint64_t cursor = 0u;
  for (uint32_t i = 0u; i < ndescs; ++i) {
    const NeutrSpanDesc& d = descs[i];
    if (d.byte_offset != cursor) return kErrBadDescs;
    if (d.byte_len > orig_bytes - cursor) return kErrBadDescs;
    cursor += d.byte_len;

    switch (static_cast<SpanKind>(d.kind)) {
      case SpanKind::Bytes:
      case SpanKind::ByteShuffle2:
      case SpanKind::ByteShuffle4:
        out.non_mat_low_bytes += d.byte_len;
        break;
      case SpanKind::PageSplit:
        if (d.block_bytes == 0u || d.cols == 0u || d.cols >= d.block_bytes) return kErrBadDescs;
        if (d.stride != 0u && d.stride != d.block_bytes) return kErrBadDescs;
        if (d.scale_w > 1u && d.scale_w != 2u && d.scale_w != 4u) return kErrBadDescs;
        out.non_mat_low_bytes += d.byte_len;
        break;
      case SpanKind::MatrixF32_128: {
        if (d.byte_len == 0u || (d.byte_len % kMatF32RawBytes) != 0u) return kErrBadDescs;
        const uint64_t cnt = d.byte_len / kMatF32RawBytes;
        if (cnt > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max() - out.num_mats)) {
          return kErrBadDescs;
        }
        out.num_mats += static_cast<uint32_t>(cnt);
        break;
      }
      case SpanKind::MatrixBF16_128: {
        if (d.byte_len == 0u || (d.byte_len % kMatBf16RawBytes) != 0u) return kErrBadDescs;
        const uint64_t cnt = d.byte_len / kMatBf16RawBytes;
        if (cnt > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max() - out.num_mats)) {
          return kErrBadDescs;
        }
        out.num_mats += static_cast<uint32_t>(cnt);
        out.has_mat_bf16 = true;
        break;
      }
      default:
        return kErrBadDescs;
    }
  }
  if (cursor != orig_bytes) return kErrBadDescs;
  const uint64_t mat_meta = static_cast<uint64_t>(out.num_mats) * kMatMetaLowBytes;
  if (mat_meta > std::numeric_limits<uint64_t>::max() - out.non_mat_low_bytes) {
    return kErrBadDescs;
  }
  out.total_low_bytes = out.non_mat_low_bytes + mat_meta;
  return kOk;
}

static inline void byte_shuffle_enc(const uint8_t* src, uint8_t* dst,
                                    size_t len, uint32_t width) noexcept {
  const size_t n_elems = len / width;
  const size_t rem_off = n_elems * width;
  for (size_t e = 0u; e < n_elems; ++e) {
    for (uint32_t b = 0u; b < width; ++b) {
      dst[static_cast<size_t>(b) * n_elems + e] = src[e * width + b];
    }
  }
  if (rem_off < len) {
    std::memcpy(dst + rem_off, src + rem_off, len - rem_off);
  }
}

static inline void byte_shuffle_dec(const uint8_t* src, uint8_t* dst,
                                    size_t len, uint32_t width) noexcept {
  const size_t n_elems = len / width;
  const size_t rem_off = n_elems * width;
  for (size_t e = 0u; e < n_elems; ++e) {
    for (uint32_t b = 0u; b < width; ++b) {
      dst[e * width + b] = src[static_cast<size_t>(b) * n_elems + e];
    }
  }
  if (rem_off < len) {
    std::memcpy(dst + rem_off, src + rem_off, len - rem_off);
  }
}

static inline void transform_span_enc(const uint8_t* src, uint8_t* dst,
                                      const NeutrSpanDesc& d) noexcept {
  const size_t len = static_cast<size_t>(d.byte_len);
  if (len == 0u) return;
  switch (static_cast<SpanKind>(d.kind)) {
    case SpanKind::Bytes:
      std::memcpy(dst, src, len);
      break;
    case SpanKind::ByteShuffle2:
      byte_shuffle_enc(src, dst, len, 2u);
      break;
    case SpanKind::ByteShuffle4:
      byte_shuffle_enc(src, dst, len, 4u);
      break;
    case SpanKind::PageSplit: {
      const size_t blk_b = d.block_bytes;
      const size_t cols  = d.cols;
      const size_t sc_b  = blk_b - cols;
      const size_t n_blk = len / blk_b;
      const size_t total_sc  = n_blk * sc_b;
      const size_t total_pay = n_blk * cols;
      const size_t rem_off   = total_sc + total_pay;

      if (d.scale_w == 2u || d.scale_w == 4u) {
        const size_t w = d.scale_w;
        const size_t n_sc_elems = total_sc / w;
        const size_t sc_shuf_end = n_sc_elems * w;
        for (size_t dst_idx = 0u; dst_idx < total_sc; ++dst_idx) {
          size_t flat_sc = dst_idx;
          if (dst_idx < sc_shuf_end) {
            const size_t plane = dst_idx / n_sc_elems;
            const size_t elem  = dst_idx % n_sc_elems;
            flat_sc = elem * w + plane;
          }
          const size_t blk = flat_sc / sc_b;
          const size_t off = flat_sc % sc_b;
          dst[dst_idx] = src[blk * blk_b + cols + off];
        }
      } else {
        for (size_t b = 0u; b < n_blk; ++b) {
          std::memcpy(dst + b * sc_b, src + b * blk_b + cols, sc_b);
        }
      }
      for (size_t b = 0u; b < n_blk; ++b) {
        std::memcpy(dst + total_sc + b * cols, src + b * blk_b, cols);
      }
      if (rem_off < len) {
        std::memcpy(dst + rem_off, src + rem_off, len - rem_off);
      }
      break;
    }
    default:
      break;
  }
}

static inline void transform_span_dec(const uint8_t* src, uint8_t* dst,
                                      const NeutrSpanDesc& d) noexcept {
  const size_t len = static_cast<size_t>(d.byte_len);
  if (len == 0u) return;
  switch (static_cast<SpanKind>(d.kind)) {
    case SpanKind::Bytes:
      std::memcpy(dst, src, len);
      break;
    case SpanKind::ByteShuffle2:
      byte_shuffle_dec(src, dst, len, 2u);
      break;
    case SpanKind::ByteShuffle4:
      byte_shuffle_dec(src, dst, len, 4u);
      break;
    case SpanKind::PageSplit: {
      const size_t blk_b = d.block_bytes;
      const size_t cols  = d.cols;
      const size_t sc_b  = blk_b - cols;
      const size_t n_blk = len / blk_b;
      const size_t total_sc  = n_blk * sc_b;
      const size_t total_pay = n_blk * cols;
      const size_t rem_off   = total_sc + total_pay;

      if (d.scale_w == 2u || d.scale_w == 4u) {
        const size_t w = d.scale_w;
        const size_t n_sc_elems = total_sc / w;
        const size_t sc_shuf_end = n_sc_elems * w;
        for (size_t b = 0u; b < n_blk; ++b) {
          for (size_t off = 0u; off < sc_b; ++off) {
            const size_t flat_sc = b * sc_b + off;
            size_t src_idx = flat_sc;
            if (flat_sc < sc_shuf_end) {
              const size_t elem  = flat_sc / w;
              const size_t plane = flat_sc % w;
              src_idx = plane * n_sc_elems + elem;
            }
            dst[b * blk_b + cols + off] = src[src_idx];
          }
        }
      } else {
        for (size_t b = 0u; b < n_blk; ++b) {
          std::memcpy(dst + b * blk_b + cols, src + b * sc_b, sc_b);
        }
      }
      for (size_t b = 0u; b < n_blk; ++b) {
        std::memcpy(dst + b * blk_b, src + total_sc + b * cols, cols);
      }
      if (rem_off < len) {
        std::memcpy(dst + rem_off, src + rem_off, len - rem_off);
      }
      break;
    }
    default:
      break;
  }
}

// =============================================================================
// 64-Pivot Low-Rank 128x128 Matrix Predictor + Implicit-MSB 4-Lane Packing
// =============================================================================

static inline void build_pivot_orders(const uint8_t* piv_r, const uint8_t* piv_c,
                                      uint8_t* row_ord, uint8_t* col_ord) noexcept {
  std::memset(row_ord, 0xFF, kMatDim);
  std::memset(col_ord, 0xFF, kMatDim);
  for (uint32_t k = 0u; k < kMatPivots; ++k) {
    row_ord[piv_r[k]] = static_cast<uint8_t>(k);
    col_ord[piv_c[k]] = static_cast<uint8_t>(k);
  }
  uint32_t nr = kMatPivots;
  uint32_t nc = kMatPivots;
  for (uint32_t i = 0u; i < kMatDim; ++i) {
    if (row_ord[i] == 0xFFu) row_ord[i] = static_cast<uint8_t>(nr++);
    if (col_ord[i] == 0xFFu) col_ord[i] = static_cast<uint8_t>(nc++);
  }
}

static inline bool validate_pivots(const uint8_t* piv_r, const uint8_t* piv_c) noexcept {
  uint8_t seen_r[kMatDim] = {};
  uint8_t seen_c[kMatDim] = {};
  for (uint32_t k = 0u; k < kMatPivots; ++k) {
    const uint8_t r = piv_r[k];
    const uint8_t c = piv_c[k];
    if (r >= kMatDim || c >= kMatDim) return false;
    if (seen_r[r] != 0u || seen_c[c] != 0u) return false;
    seen_r[r] = 1u;
    seen_c[c] = 1u;
  }
  return true;
}

static inline void select_pivots_f32_work(float* work, uint8_t* piv_r, uint8_t* piv_c) noexcept {
  uint8_t row_done[kMatDim] = {};
  uint8_t col_done[kMatDim] = {};
  float s_u[kMatDim];
  float s_l[kMatDim];

  for (uint32_t k = 0u; k < kMatPivots; ++k) {
    bool found = false;
    uint32_t best_abs = 0u;
    uint32_t best_idx = 0xFFFFFFFFu;
    for (uint32_t r = 0u; r < kMatDim; ++r) {
      if (row_done[r]) continue;
      const uint32_t row_base = r * kMatDim;
      for (uint32_t c = 0u; c < kMatDim; ++c) {
        if (col_done[c]) continue;
        const uint32_t idx = row_base + c;
        const uint32_t abs_u = f32_to_bits(work[idx]) & 0x7FFFFFFFu;
        if (!found || abs_u > best_abs || (abs_u == best_abs && idx < best_idx)) {
          found = true;
          best_abs = abs_u;
          best_idx = idx;
        }
      }
    }
    const uint32_t pr = best_idx >> 7;
    const uint32_t pc = best_idx & 127u;
    piv_r[k] = static_cast<uint8_t>(pr);
    piv_c[k] = static_cast<uint8_t>(pc);
    row_done[pr] = 1u;
    col_done[pc] = 1u;

    const float d = work[pr * kMatDim + pc];
    if (!is_valid_pivot(d)) continue;

    for (uint32_t c = 0u; c < kMatDim; ++c) {
      s_u[c] = col_done[c] ? 0.0f : guard_vec_elem(work[pr * kMatDim + c]);
    }
    for (uint32_t r = 0u; r < kMatDim; ++r) {
      s_l[r] = row_done[r] ? 0.0f : safe_pivot_scale(work[r * kMatDim + pc], d);
    }
    for (uint32_t r = 0u; r < kMatDim; ++r) {
      if (row_done[r]) continue;
      const float sr = -s_l[r];
      float* wrow = work + r * kMatDim;
      for (uint32_t c = 0u; c < kMatDim; ++c) {
        if (col_done[c]) continue;
        wrow[c] = std::fmaf(sr, s_u[c], wrow[c]);
      }
    }
  }
}

// Pack 4 interleaved lanes (lane l owns seq_res[e*4 + l], e in 0..4095) with
// implicit leading-1 bit:
//   w == 0 -> value = 0 (0 bits)
//   w == 1 -> value = 1 (0 bits)
//   w >= 2 -> value = (1 << (w - 1)) | read(w - 1 bits)
// Max lane words: F32 = 4096 * 31 / 32 = 3968 exact; BF16 = 4096 * 15 / 32 = 1920 exact.
template <bool IsBf16>
static inline void pack_4lane_host(const uint32_t* seq_res,
                                   uint8_t* out_widths,
                                   uint16_t out_lane_u32s[4],
                                   std::vector<uint8_t>& out_lane_bytes) {
  constexpr uint32_t kMaxW = IsBf16 ? 16u : 32u;

  uint32_t lane_bits[4] = {0u, 0u, 0u, 0u};
  for (uint32_t e = 0u; e < kMatLaneElems; ++e) {
    for (uint32_t l = 0u; l < 4u; ++l) {
      const uint32_t idx = e * 4u + l;
      uint32_t w = bit_width_u32(seq_res[idx]);
      if (w > kMaxW) w = kMaxW;
      out_widths[idx] = static_cast<uint8_t>(w);
      if (w > 1u) lane_bits[l] += (w - 1u);
    }
  }

  size_t total_u32s = 0u;
  for (uint32_t l = 0u; l < 4u; ++l) {
    const uint32_t lu = (lane_bits[l] + 31u) >> 5;
    out_lane_u32s[l] = static_cast<uint16_t>(lu);
    total_u32s += lu;
  }

  out_lane_bytes.assign(total_u32s * 4u, 0u);
  size_t byte_off = 0u;
  for (uint32_t l = 0u; l < 4u; ++l) {
    uint8_t* dst = out_lane_bytes.data() + byte_off;
    uint32_t word_idx = 0u;
    uint64_t acc = 0ull;
    uint32_t bits = 0u;
    for (uint32_t e = 0u; e < kMatLaneElems; ++e) {
      const uint32_t idx = e * 4u + l;
      const uint32_t w = out_widths[idx];
      if (w <= 1u) continue;
      const uint32_t pb = w - 1u;  // in [1..31]
      const uint32_t payload = seq_res[idx] & ((1u << pb) - 1u);
      acc |= (static_cast<uint64_t>(payload) << bits);
      bits += pb;
      if (bits >= 32u) {
        write_u32_le(dst + static_cast<size_t>(word_idx) * 4u,
                     static_cast<uint32_t>(acc & 0xFFFFFFFFull));
        ++word_idx;
        acc >>= 32;
        bits -= 32u;
      }
    }
    if (bits > 0u) {
      write_u32_le(dst + static_cast<size_t>(word_idx) * 4u,
                   static_cast<uint32_t>(acc & 0xFFFFFFFFull));
      ++word_idx;
    }
    byte_off += static_cast<size_t>(out_lane_u32s[l]) * 4u;
  }
}

template <bool IsBf16>
static inline int32_t unpack_4lane_host(const uint8_t* in_widths,
                                        const uint16_t lane_u32s[4],
                                        const uint8_t* lane_bytes,
                                        size_t lane_bytes_len,
                                        uint32_t* out_seq_res) noexcept {
  constexpr uint32_t kMaxW        = IsBf16 ? 16u : 32u;
  constexpr uint32_t kMaxLaneU32s = IsBf16 ? kMaxLaneU32sBf16 : kMaxLaneU32sF32;

  size_t expect_bytes = 0u;
  for (uint32_t l = 0u; l < 4u; ++l) {
    if (lane_u32s[l] > kMaxLaneU32s) return kErrBadMatrix;
    expect_bytes += static_cast<size_t>(lane_u32s[l]) * 4u;
  }
  if (lane_bytes_len != expect_bytes) return kErrBadMatrix;

  uint32_t lane_bits[4] = {0u, 0u, 0u, 0u};
  for (uint32_t e = 0u; e < kMatLaneElems; ++e) {
    for (uint32_t l = 0u; l < 4u; ++l) {
      const uint32_t w = in_widths[e * 4u + l];
      if (w > kMaxW) return kErrBadMatrix;
      if (w > 1u) lane_bits[l] += (w - 1u);
    }
  }
  for (uint32_t l = 0u; l < 4u; ++l) {
    if (((lane_bits[l] + 31u) >> 5) != static_cast<uint32_t>(lane_u32s[l])) {
      return kErrBadMatrix;
    }
  }

  size_t byte_off = 0u;
  for (uint32_t l = 0u; l < 4u; ++l) {
    const uint8_t* src = lane_bytes + byte_off;
    const uint32_t lu = lane_u32s[l];
    const uint32_t rem_bits = lane_bits[l] & 31u;
    if (rem_bits != 0u) {
      const uint32_t last_w = read_u32_le(src + static_cast<size_t>(lu - 1u) * 4u);
      if ((last_w >> rem_bits) != 0u) return kErrBadMatrix;  // fail-closed trailing pad bits
    }

    uint32_t bit_pos = 0u;
    for (uint32_t e = 0u; e < kMatLaneElems; ++e) {
      const uint32_t idx = e * 4u + l;
      const uint32_t w = in_widths[idx];
      if (w == 0u) {
        out_seq_res[idx] = 0u;
      } else if (w == 1u) {
        out_seq_res[idx] = 1u;
      } else {
        const uint32_t pb = w - 1u;
        const uint32_t wi = bit_pos >> 5;
        const uint32_t bo = bit_pos & 31u;
        uint64_t chunk = static_cast<uint64_t>(read_u32_le(src + static_cast<size_t>(wi) * 4u));
        if (bo + pb > 32u) {
          chunk |= (static_cast<uint64_t>(read_u32_le(src + static_cast<size_t>(wi + 1u) * 4u)) << 32);
        }
        const uint32_t low = static_cast<uint32_t>((chunk >> bo) & ((1ull << pb) - 1ull));
        out_seq_res[idx] = (1u << pb) | low;
        bit_pos += pb;
      }
    }
    byte_off += static_cast<size_t>(lu) * 4u;
  }
  return kOk;
}

template <bool IsBf16>
static inline void encode_matrix_128_host(const uint8_t* raw_mat,
                                          uint8_t* out_meta_low,  // [piv_r(64), piv_c(64), widths(16384)]
                                          uint16_t out_lane_u32s[4],
                                          std::vector<uint8_t>& out_lane_bytes,
                                          std::vector<float>& work,
                                          std::vector<uint32_t>& seq_res) {
  work.resize(kMatElems);
  seq_res.resize(kMatElems);

  for (uint32_t i = 0u; i < kMatElems; ++i) {
    if constexpr (IsBf16) {
      work[i] = sanitize_bf16_bits(read_u16_le(raw_mat + i * 2u));
    } else {
      work[i] = sanitize_f32_bits(read_u32_le(raw_mat + i * 4u));
    }
  }
  uint8_t* piv_r = out_meta_low;
  uint8_t* piv_c = out_meta_low + kMatPivots;
  uint8_t* widths = out_meta_low + kMatPivots * 2u;
  select_pivots_f32_work(work.data(), piv_r, piv_c);

  uint8_t row_ord[kMatDim];
  uint8_t col_ord[kMatDim];
  build_pivot_orders(piv_r, piv_c, row_ord, col_ord);

  std::fill(work.begin(), work.end(), 0.0f);
  uint8_t row_done[kMatDim] = {};
  uint8_t col_done[kMatDim] = {};
  float s_u[kMatDim];
  float s_l[kMatDim];

  for (uint32_t k = 0u; k < kMatPivots; ++k) {
    const uint32_t pr = piv_r[k];
    const uint32_t pc = piv_c[k];
    const uint32_t shell_base = k * (256u - k);

    for (uint32_t c = 0u; c < kMatDim; ++c) {
      if (col_done[c]) {
        s_u[c] = 0.0f;
        continue;
      }
      const uint32_t idx = pr * kMatDim + c;
      const float pred = work[idx];
      const uint32_t seq_idx = shell_base + (static_cast<uint32_t>(col_ord[c]) - k);
      float san = 0.0f;
      if constexpr (IsBf16) {
        const uint16_t raw_b = read_u16_le(raw_mat + idx * 2u);
        seq_res[seq_idx] = residual_u16(raw_b, f32_to_bf16_rn_bits(pred));
        san = sanitize_bf16_bits(raw_b);
      } else {
        const uint32_t raw_u = read_u32_le(raw_mat + idx * 4u);
        seq_res[seq_idx] = residual_u32(raw_u, f32_to_bits(pred));
        san = sanitize_f32_bits(raw_u);
      }
      s_u[c] = guard_vec_elem(san - pred);
    }

    for (uint32_t r = 0u; r < kMatDim; ++r) {
      if (row_done[r] || r == pr) {
        s_l[r] = 0.0f;
        continue;
      }
      const uint32_t idx = r * kMatDim + pc;
      const float pred = work[idx];
      const uint32_t seq_idx = shell_base + (128u - k) + (static_cast<uint32_t>(row_ord[r]) - k - 1u);
      float san = 0.0f;
      if constexpr (IsBf16) {
        const uint16_t raw_b = read_u16_le(raw_mat + idx * 2u);
        seq_res[seq_idx] = residual_u16(raw_b, f32_to_bf16_rn_bits(pred));
        san = sanitize_bf16_bits(raw_b);
      } else {
        const uint32_t raw_u = read_u32_le(raw_mat + idx * 4u);
        seq_res[seq_idx] = residual_u32(raw_u, f32_to_bits(pred));
        san = sanitize_f32_bits(raw_u);
      }
      s_l[r] = guard_vec_elem(san - pred);
    }

    const float d = s_u[pc];
    row_done[pr] = 1u;
    col_done[pc] = 1u;

    if (!is_valid_pivot(d)) continue;
    for (uint32_t r = 0u; r < kMatDim; ++r) {
      s_l[r] = row_done[r] ? 0.0f : safe_pivot_scale(s_l[r], d);
    }
    for (uint32_t r = 0u; r < kMatDim; ++r) {
      if (row_done[r]) continue;
      const float sr = s_l[r];
      float* wrow = work.data() + r * kMatDim;
      for (uint32_t c = 0u; c < kMatDim; ++c) {
        if (col_done[c]) continue;
        wrow[c] = std::fmaf(sr, s_u[c], wrow[c]);
      }
    }
  }

  for (uint32_t r = 0u; r < kMatDim; ++r) {
    if (row_done[r]) continue;
    const uint32_t ir = static_cast<uint32_t>(row_ord[r]) - kMatPivots;
    for (uint32_t c = 0u; c < kMatDim; ++c) {
      if (col_done[c]) continue;
      const uint32_t jc = static_cast<uint32_t>(col_ord[c]) - kMatPivots;
      const uint32_t idx = r * kMatDim + c;
      const uint32_t seq_idx = 12288u + ir * 64u + jc;
      const float pred = work[idx];
      if constexpr (IsBf16) {
        const uint16_t raw_b = read_u16_le(raw_mat + idx * 2u);
        seq_res[seq_idx] = residual_u16(raw_b, f32_to_bf16_rn_bits(pred));
      } else {
        const uint32_t raw_u = read_u32_le(raw_mat + idx * 4u);
        seq_res[seq_idx] = residual_u32(raw_u, f32_to_bits(pred));
      }
    }
  }

  pack_4lane_host<IsBf16>(seq_res.data(), widths, out_lane_u32s, out_lane_bytes);
}

template <bool IsBf16>
static inline int32_t decode_matrix_128_host(const uint8_t* in_meta_low,
                                             const uint16_t lane_u32s[4],
                                             const uint8_t* lane_bytes,
                                             size_t lane_bytes_len,
                                             uint8_t* out_raw,
                                             std::vector<float>& work,
                                             std::vector<uint32_t>& seq_res) {
  work.resize(kMatElems);
  seq_res.resize(kMatElems);

  const uint8_t* piv_r  = in_meta_low;
  const uint8_t* piv_c  = in_meta_low + kMatPivots;
  const uint8_t* widths = in_meta_low + kMatPivots * 2u;
  if (!validate_pivots(piv_r, piv_c)) return kErrBadMatrix;

  const int32_t rc = unpack_4lane_host<IsBf16>(
      widths, lane_u32s, lane_bytes, lane_bytes_len, seq_res.data());
  if (rc != kOk) return rc;

  uint8_t row_ord[kMatDim];
  uint8_t col_ord[kMatDim];
  build_pivot_orders(piv_r, piv_c, row_ord, col_ord);

  std::fill(work.begin(), work.end(), 0.0f);
  uint8_t row_done[kMatDim] = {};
  uint8_t col_done[kMatDim] = {};
  float s_u[kMatDim];
  float s_l[kMatDim];

  for (uint32_t k = 0u; k < kMatPivots; ++k) {
    const uint32_t pr = piv_r[k];
    const uint32_t pc = piv_c[k];
    const uint32_t shell_base = k * (256u - k);

    for (uint32_t c = 0u; c < kMatDim; ++c) {
      if (col_done[c]) {
        s_u[c] = 0.0f;
        continue;
      }
      const uint32_t idx = pr * kMatDim + c;
      const float pred = work[idx];
      const uint32_t seq_idx = shell_base + (static_cast<uint32_t>(col_ord[c]) - k);
      float san = 0.0f;
      if constexpr (IsBf16) {
        const uint16_t raw_b = restore_u16(f32_to_bf16_rn_bits(pred),
                                           static_cast<uint16_t>(seq_res[seq_idx]));
        write_u16_le(out_raw + idx * 2u, raw_b);
        san = sanitize_bf16_bits(raw_b);
      } else {
        const uint32_t raw_u = restore_u32(f32_to_bits(pred), seq_res[seq_idx]);
        write_u32_le(out_raw + idx * 4u, raw_u);
        san = sanitize_f32_bits(raw_u);
      }
      s_u[c] = guard_vec_elem(san - pred);
    }

    for (uint32_t r = 0u; r < kMatDim; ++r) {
      if (row_done[r] || r == pr) {
        s_l[r] = 0.0f;
        continue;
      }
      const uint32_t idx = r * kMatDim + pc;
      const float pred = work[idx];
      const uint32_t seq_idx = shell_base + (128u - k) + (static_cast<uint32_t>(row_ord[r]) - k - 1u);
      float san = 0.0f;
      if constexpr (IsBf16) {
        const uint16_t raw_b = restore_u16(f32_to_bf16_rn_bits(pred),
                                           static_cast<uint16_t>(seq_res[seq_idx]));
        write_u16_le(out_raw + idx * 2u, raw_b);
        san = sanitize_bf16_bits(raw_b);
      } else {
        const uint32_t raw_u = restore_u32(f32_to_bits(pred), seq_res[seq_idx]);
        write_u32_le(out_raw + idx * 4u, raw_u);
        san = sanitize_f32_bits(raw_u);
      }
      s_l[r] = guard_vec_elem(san - pred);
    }

    const float d = s_u[pc];
    row_done[pr] = 1u;
    col_done[pc] = 1u;

    if (!is_valid_pivot(d)) continue;
    for (uint32_t r = 0u; r < kMatDim; ++r) {
      s_l[r] = row_done[r] ? 0.0f : safe_pivot_scale(s_l[r], d);
    }
    for (uint32_t r = 0u; r < kMatDim; ++r) {
      if (row_done[r]) continue;
      const float sr = s_l[r];
      float* wrow = work.data() + r * kMatDim;
      for (uint32_t c = 0u; c < kMatDim; ++c) {
        if (col_done[c]) continue;
        wrow[c] = std::fmaf(sr, s_u[c], wrow[c]);
      }
    }
  }

  for (uint32_t r = 0u; r < kMatDim; ++r) {
    if (row_done[r]) continue;
    const uint32_t ir = static_cast<uint32_t>(row_ord[r]) - kMatPivots;
    for (uint32_t c = 0u; c < kMatDim; ++c) {
      if (col_done[c]) continue;
      const uint32_t jc = static_cast<uint32_t>(col_ord[c]) - kMatPivots;
      const uint32_t idx = r * kMatDim + c;
      const uint32_t seq_idx = 12288u + ir * 64u + jc;
      const float pred = work[idx];
      if constexpr (IsBf16) {
        const uint16_t raw_b = restore_u16(f32_to_bf16_rn_bits(pred),
                                           static_cast<uint16_t>(seq_res[seq_idx]));
        write_u16_le(out_raw + idx * 2u, raw_b);
      } else {
        const uint32_t raw_u = restore_u32(f32_to_bits(pred), seq_res[seq_idx]);
        write_u32_le(out_raw + idx * 4u, raw_u);
      }
    }
  }
  return kOk;
}

// =============================================================================
// 32-Way Warp-Interleaved 12-Bit Static rANS (Hamilton Normalization)
// =============================================================================

static inline void hamilton_normalize_12bit(const uint32_t hist[256], uint32_t total,
                                            uint16_t freq[256], uint32_t& out_active,
                                            uint8_t& out_single_sym) noexcept {
  out_active = 0u;
  out_single_sym = 0u;
  int32_t deficit[256];
  uint32_t sum_f = 0u;

  for (uint32_t s = 0u; s < 256u; ++s) {
    const uint32_t h = hist[s];
    if (h == 0u) {
      freq[s] = 0u;
      deficit[s] = 0;
      continue;
    }
    ++out_active;
    out_single_sym = static_cast<uint8_t>(s);
    const uint32_t num = h * kProbScale;
    uint32_t q = num / total;
    if (q == 0u) q = 1u;
    freq[s] = static_cast<uint16_t>(q);
    deficit[s] = static_cast<int32_t>(num) - static_cast<int32_t>(q * total);
    sum_f += q;
  }

  if (out_active <= 1u) {
    if (out_active == 1u) freq[out_single_sym] = static_cast<uint16_t>(kProbScale);
    return;
  }

  while (sum_f < kProbScale) {
    int32_t best_def = std::numeric_limits<int32_t>::min();
    uint32_t best_s = 0u;
    bool found = false;
    for (uint32_t s = 0u; s < 256u; ++s) {
      if (freq[s] == 0u) continue;
      if (!found || deficit[s] > best_def) {
        found = true;
        best_def = deficit[s];
        best_s = s;
      }
    }
    ++freq[best_s];
    deficit[best_s] -= static_cast<int32_t>(total);
    ++sum_f;
  }

  while (sum_f > kProbScale) {
    int32_t best_def = std::numeric_limits<int32_t>::max();
    uint32_t best_s = 0u;
    bool found = false;
    for (uint32_t s = 0u; s < 256u; ++s) {
      if (freq[s] <= 1u) continue;
      if (!found || deficit[s] < best_def) {
        found = true;
        best_def = deficit[s];
        best_s = s;
      }
    }
    --freq[best_s];
    deficit[best_s] += static_cast<int32_t>(total);
    --sum_f;
  }
}

static inline size_t write_rans_table(uint8_t* dst, const uint16_t freq[256],
                                      uint32_t active) noexcept {
  if (active <= kSparseMaxActive) {
    dst[0] = 2u;
    dst[1] = static_cast<uint8_t>(active);
    uint8_t syms[256];
    uint16_t af[256];
    uint32_t k = 0u;
    for (uint32_t s = 0u; s < 256u; ++s) {
      if (freq[s] > 0u) {
        syms[k] = static_cast<uint8_t>(s);
        af[k] = freq[s];
        ++k;
      }
    }
    std::memcpy(dst + 2u, syms, active);
    size_t pos = 2u + active;
    uint32_t i = 0u;
    while (i + 1u < active) {
      const uint16_t f0 = af[i];
      const uint16_t f1 = af[i + 1u];
      dst[pos + 0u] = static_cast<uint8_t>(f0 & 0xFFu);
      dst[pos + 1u] = static_cast<uint8_t>(((f0 >> 8) & 0x0Fu) | ((f1 & 0x0Fu) << 4));
      dst[pos + 2u] = static_cast<uint8_t>((f1 >> 4) & 0xFFu);
      pos += 3u;
      i += 2u;
    }
    if (i < active) {
      const uint16_t fl = af[i];
      dst[pos + 0u] = static_cast<uint8_t>(fl & 0xFFu);
      dst[pos + 1u] = static_cast<uint8_t>((fl >> 8) & 0x0Fu);
      pos += 2u;
    }
    return pos;
  }

  dst[0] = 3u;
  size_t pos = 1u;
  for (uint32_t i = 0u; i < 256u; i += 2u) {
    const uint16_t f0 = freq[i];
    const uint16_t f1 = freq[i + 1u];
    dst[pos + 0u] = static_cast<uint8_t>(f0 & 0xFFu);
    dst[pos + 1u] = static_cast<uint8_t>(((f0 >> 8) & 0x0Fu) | ((f1 & 0x0Fu) << 4));
    dst[pos + 2u] = static_cast<uint8_t>((f1 >> 4) & 0xFFu);
    pos += 3u;
  }
  return pos;
}

static inline int32_t parse_rans_table(const uint8_t* src, size_t len,
                                       uint16_t freq[256], uint16_t cdf[257],
                                       size_t& out_table_bytes) noexcept {
  if (len < 2u) return kErrBadRansTable;
  std::memset(freq, 0, sizeof(uint16_t) * 256u);
  const uint8_t mode = src[0];
  if (mode == 2u) {
    const uint32_t active = src[1];
    if (active < 2u || active > kSparseMaxActive) return kErrBadRansTable;
    const size_t packed_f_bytes = (active * 3u + 1u) / 2u;
    const size_t table_bytes = 2u + active + packed_f_bytes;
    if (len < table_bytes) return kErrBadRansTable;

    const uint8_t* syms = src + 2u;
    for (uint32_t i = 1u; i < active; ++i) {
      if (syms[i] <= syms[i - 1u]) return kErrBadRansTable;
    }
    const uint8_t* fptr = src + 2u + active;
    size_t pos = 0u;
    uint32_t i = 0u;
    while (i + 1u < active) {
      const uint8_t b0 = fptr[pos + 0u];
      const uint8_t b1 = fptr[pos + 1u];
      const uint8_t b2 = fptr[pos + 2u];
      const uint16_t f0 = static_cast<uint16_t>(b0 | ((b1 & 0x0Fu) << 8));
      const uint16_t f1 = static_cast<uint16_t>((b1 >> 4) | (static_cast<uint16_t>(b2) << 4));
      if (f0 == 0u || f1 == 0u) return kErrBadRansTable;
      freq[syms[i]]      = f0;
      freq[syms[i + 1u]] = f1;
      pos += 3u;
      i += 2u;
    }
    if (i < active) {
      const uint8_t b0 = fptr[pos + 0u];
      const uint8_t b1 = fptr[pos + 1u];
      if ((b1 & 0xF0u) != 0u) return kErrBadRansTable;
      const uint16_t fl = static_cast<uint16_t>(b0 | ((b1 & 0x0Fu) << 8));
      if (fl == 0u) return kErrBadRansTable;
      freq[syms[i]] = fl;
    }
    out_table_bytes = table_bytes;
  } else if (mode == 3u) {
    constexpr size_t kDenseBytes = 385u;
    if (len < kDenseBytes) return kErrBadRansTable;
    size_t pos = 1u;
    for (uint32_t i = 0u; i < 256u; i += 2u) {
      const uint8_t b0 = src[pos + 0u];
      const uint8_t b1 = src[pos + 1u];
      const uint8_t b2 = src[pos + 2u];
      freq[i]      = static_cast<uint16_t>(b0 | ((b1 & 0x0Fu) << 8));
      freq[i + 1u] = static_cast<uint16_t>((b1 >> 4) | (static_cast<uint16_t>(b2) << 4));
      pos += 3u;
    }
    out_table_bytes = kDenseBytes;
  } else {
    return kErrBadRansTable;
  }

  uint32_t sum = 0u;
  for (uint32_t s = 0u; s < 256u; ++s) {
    cdf[s] = static_cast<uint16_t>(sum);
    sum += freq[s];
  }
  cdf[256] = static_cast<uint16_t>(sum);
  if (sum != kProbScale) return kErrBadRansTable;
  return kOk;
}

static inline void encode_rans32_chunk_host(const uint8_t* in, uint32_t chunk_len,
                                            std::vector<uint8_t>& out_chunk,
                                            uint32_t& out_chunk_word,
                                            std::vector<uint16_t>& rev_words) {
  uint32_t hist[256] = {};
  for (uint32_t i = 0u; i < chunk_len; ++i) {
    ++hist[in[i]];
  }
  uint16_t freq[256];
  uint32_t active = 0u;
  uint8_t single_sym = 0u;
  hamilton_normalize_12bit(hist, chunk_len, freq, active, single_sym);

  if (active == 1u && chunk_len > 2u) {
    out_chunk.resize(2u);
    out_chunk[0] = 1u;
    out_chunk[1] = single_sym;
    out_chunk_word = 2u;
    return;
  }
  if (chunk_len <= kSmallChunkRawMax) {
    out_chunk.assign(in, in + chunk_len);
    out_chunk_word = kChunkRawFlag | chunk_len;
    return;
  }

  uint16_t cdf[256];
  RansDivRecip recip[256];
  uint32_t c_acc = 0u;
  for (uint32_t s = 0u; s < 256u; ++s) {
    cdf[s] = static_cast<uint16_t>(c_acc);
    c_acc += freq[s];
    recip[s] = (freq[s] > 0u) ? make_rans_recip(freq[s]) : RansDivRecip{0u, 0u, 0u};
  }

  const size_t table_bytes = (active <= kSparseMaxActive)
                                 ? (2u + active + (active * 3u + 1u) / 2u)
                                 : 385u;
  const size_t fixed_overhead = table_bytes + kRansLanes * 4u;
  if (fixed_overhead >= chunk_len) {
    out_chunk.assign(in, in + chunk_len);
    out_chunk_word = kChunkRawFlag | chunk_len;
    return;
  }
  const size_t max_words = (chunk_len - 1u - fixed_overhead) / 2u;

  rev_words.resize(max_words);
  size_t w_cursor = max_words;

  uint32_t states[kRansLanes];
  for (uint32_t l = 0u; l < kRansLanes; ++l) {
    states[l] = kRansL;
  }

  const uint32_t n_steps = (chunk_len + kRansLanes - 1u) / kRansLanes;
  bool overflow = false;
  for (uint32_t step_rev = n_steps; step_rev > 0u; --step_rev) {
    const uint32_t step = step_rev - 1u;
    const uint32_t base_pos = step * kRansLanes;

    uint16_t step_words[kRansLanes];
    uint32_t n_emit = 0u;
    for (uint32_t l = 0u; l < kRansLanes; ++l) {
      const uint32_t pos = base_pos + l;
      if (pos >= chunk_len) continue;
      const uint8_t sym = in[pos];
      const uint32_t f = freq[sym];
      const uint32_t x_max = f << 20;
      if (states[l] >= x_max) {
        step_words[n_emit++] = static_cast<uint16_t>(states[l] & 0xFFFFu);
        states[l] >>= 16;
      }
      const uint32_t q = rans_div_u32(states[l], recip[sym]);
      const uint32_t r = states[l] - q * f;
      states[l] = (q << kProbBits) + r + cdf[sym];
    }
    if (n_emit > w_cursor) {
      overflow = true;
      break;
    }
    if (n_emit > 0u) {
      w_cursor -= n_emit;
      for (uint32_t e = 0u; e < n_emit; ++e) {
        rev_words[w_cursor + e] = step_words[e];
      }
    }
  }

  if (overflow) {
    out_chunk.assign(in, in + chunk_len);
    out_chunk_word = kChunkRawFlag | chunk_len;
    return;
  }

  const size_t nw = max_words - w_cursor;
  const size_t total_chunk_bytes = fixed_overhead + nw * 2u;
  if (total_chunk_bytes >= chunk_len) {
    out_chunk.assign(in, in + chunk_len);
    out_chunk_word = kChunkRawFlag | chunk_len;
    return;
  }

  out_chunk.resize(total_chunk_bytes);
  const size_t written_tbl = write_rans_table(out_chunk.data(), freq, active);
  for (uint32_t l = 0u; l < kRansLanes; ++l) {
    write_u32_le(out_chunk.data() + written_tbl + l * 4u, states[l]);
  }
  uint8_t* w_dst = out_chunk.data() + written_tbl + kRansLanes * 4u;
  for (size_t i = 0u; i < nw; ++i) {
    write_u16_le(w_dst + i * 2u, rev_words[w_cursor + i]);
  }
  out_chunk_word = static_cast<uint32_t>(total_chunk_bytes);
}

static inline int32_t decode_rans32_chunk_host(const uint8_t* in, uint32_t chunk_word,
                                               uint8_t* out, uint32_t chunk_len) noexcept {
  const bool is_raw = (chunk_word & kChunkRawFlag) != 0u;
  const uint32_t stored_len = chunk_word & 0x7FFFFFFFu;
  if (is_raw) {
    if (stored_len != chunk_len) return kErrBadRansStream;
    std::memcpy(out, in, chunk_len);
    return kOk;
  }
  if (stored_len < 2u) return kErrBadRansTable;
  if (in[0] == 1u) {
    if (stored_len != 2u) return kErrBadRansTable;
    std::memset(out, in[1], chunk_len);
    return kOk;
  }

  uint16_t freq[256];
  uint16_t cdf[257];
  size_t table_bytes = 0u;
  const int32_t trc = parse_rans_table(in, stored_len, freq, cdf, table_bytes);
  if (trc != kOk) return trc;

  const size_t min_bytes = table_bytes + kRansLanes * 4u;
  if (stored_len < min_bytes) return kErrBadRansStream;
  const size_t rem_bytes = static_cast<size_t>(stored_len) - min_bytes;
  if ((rem_bytes & 1u) != 0u) return kErrBadRansStream;
  const size_t nw = rem_bytes >> 1;

  uint8_t lut[kProbScale];
  for (uint32_t s = 0u; s < 256u; ++s) {
    const uint32_t lo = cdf[s];
    const uint32_t hi = cdf[s + 1u];
    for (uint32_t slot = lo; slot < hi; ++slot) {
      lut[slot] = static_cast<uint8_t>(s);
    }
  }

  uint32_t states[kRansLanes];
  for (uint32_t l = 0u; l < kRansLanes; ++l) {
    states[l] = read_u32_le(in + table_bytes + l * 4u);
    if (states[l] < kRansL) return kErrBadRansStream;
  }

  const uint8_t* w_src = in + min_bytes;
  size_t wpos = 0u;
  const uint32_t n_steps = (chunk_len + kRansLanes - 1u) / kRansLanes;

  for (uint32_t step = 0u; step < n_steps; ++step) {
    const uint32_t base_pos = step * kRansLanes;
    for (uint32_t l = 0u; l < kRansLanes; ++l) {
      const uint32_t pos = base_pos + l;
      if (pos >= chunk_len) continue;
      const uint32_t slot = states[l] & (kProbScale - 1u);
      const uint8_t sym = lut[slot];
      out[pos] = sym;
      states[l] = static_cast<uint32_t>(freq[sym]) * (states[l] >> kProbBits) +
                  slot - static_cast<uint32_t>(cdf[sym]);
      if (states[l] < kRansL) {
        if (wpos >= nw) return kErrBadRansStream;
        const uint16_t w = read_u16_le(w_src + wpos * 2u);
        ++wpos;
        states[l] = (states[l] << 16) | static_cast<uint32_t>(w);
      }
    }
  }

  if (wpos != nw) return kErrBadRansStream;
  for (uint32_t l = 0u; l < kRansLanes; ++l) {
    if (states[l] != kRansL) return kErrBadRansStream;
  }
  return kOk;
}

static inline int32_t emit_literal_packet(const uint8_t* raw, size_t raw_bytes,
                                          uint32_t orig_crc,
                                          uint8_t* out_buf, size_t out_cap,
                                          size_t* out_written) noexcept {
  const size_t total = sizeof(NeutrLosslessHeader) + raw_bytes;
  if (out_cap < total) return kErrBufSmall;

  NeutrLosslessHeader hdr{};
  std::memcpy(hdr.magic, kMagic, 4u);
  hdr.version              = kVersion;
  hdr.flags                = kFlagLiteral;
  hdr.orig_bytes           = static_cast<uint64_t>(raw_bytes);
  hdr.stored_bytes         = static_cast<uint64_t>(raw_bytes);
  hdr.orig_crc32           = orig_crc;
  hdr.stored_crc32         = orig_crc;
  hdr.num_chunks           = 0u;
  hdr.num_mats             = 0u;
  hdr.low_bytes            = 0u;
  hdr.transform_desc_count = 0u;

  serialize_header(out_buf, hdr);
  if (raw_bytes > 0u) {
    std::memcpy(out_buf + sizeof(NeutrLosslessHeader), raw, raw_bytes);
  }
  if (out_written) *out_written = total;
  return kOk;
}

}  // namespace detail

// =============================================================================
// Public Host Encode & Fail-Closed Decode Entry Points
// =============================================================================

static inline int32_t encode_host(const uint8_t* raw, size_t raw_bytes,
                                  const NeutrSpanDesc* descs, uint32_t ndescs,
                                  uint8_t* out_buf, size_t out_cap,
                                  size_t* out_written,
                                  bool* out_was_literal = nullptr) {
  if (out_was_literal) *out_was_literal = false;
  if (out_written) *out_written = 0u;
  if (!out_buf || (raw_bytes > 0u && !raw)) return kErrInvalidArg;

  const uint32_t orig_crc = crc32_ieee(raw, raw_bytes);
  if (raw_bytes == 0u) {
    if (ndescs != 0u) return kErrBadDescs;
    if (out_was_literal) *out_was_literal = true;
    return detail::emit_literal_packet(raw, 0u, orig_crc, out_buf, out_cap, out_written);
  }

  NeutrSpanDesc default_desc{};
  if (!descs || ndescs == 0u) {
    default_desc.byte_offset = 0u;
    default_desc.byte_len    = static_cast<uint64_t>(raw_bytes);
    default_desc.kind        = static_cast<uint8_t>(SpanKind::Bytes);
    descs  = &default_desc;
    ndescs = 1u;
  }

  detail::ValidatedLayout layout{};
  const int32_t vrc = detail::validate_descs(descs, ndescs, static_cast<uint64_t>(raw_bytes), layout);
  if (vrc != kOk) return vrc;

  if (layout.total_low_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    if (out_was_literal) *out_was_literal = true;
    return detail::emit_literal_packet(raw, raw_bytes, orig_crc, out_buf, out_cap, out_written);
  }

  const uint32_t low_bytes = static_cast<uint32_t>(layout.total_low_bytes);
  const uint32_t num_chunks =
      (low_bytes == 0u) ? 0u : static_cast<uint32_t>((static_cast<uint64_t>(low_bytes) + kChunkBytes - 1u) / kChunkBytes);

  // 1. Build unified low_stream: [non-matrix transformed spans] || [per-matrix piv_r, piv_c, widths].
  std::vector<uint8_t> low_stream(low_bytes);
  size_t low_off = 0u;
  for (uint32_t i = 0u; i < ndescs; ++i) {
    const SpanKind k = static_cast<SpanKind>(descs[i].kind);
    if (k == SpanKind::MatrixF32_128 || k == SpanKind::MatrixBF16_128) continue;
    detail::transform_span_enc(raw + descs[i].byte_offset, low_stream.data() + low_off, descs[i]);
    low_off += static_cast<size_t>(descs[i].byte_len);
  }

  // 2. Encode 128x128 FP32 / BF16 matrices: metadata into low_stream, 4-lane payloads into mat_blob.
  std::vector<uint16_t> mat_lane_u32s(static_cast<size_t>(layout.num_mats) * 4u, 0u);
  std::vector<uint8_t> mat_blob;
  std::vector<uint8_t> mat_tmp;
  std::vector<float> work;
  std::vector<uint32_t> seq_res;

  uint32_t mat_idx = 0u;
  for (uint32_t i = 0u; i < ndescs; ++i) {
    const SpanKind k = static_cast<SpanKind>(descs[i].kind);
    if (k == SpanKind::MatrixF32_128) {
      const size_t cnt = static_cast<size_t>(descs[i].byte_len / kMatF32RawBytes);
      for (size_t m = 0u; m < cnt; ++m) {
        const uint8_t* mptr = raw + descs[i].byte_offset + m * kMatF32RawBytes;
        uint8_t* meta_ptr = low_stream.data() + static_cast<size_t>(layout.non_mat_low_bytes)
                            + static_cast<size_t>(mat_idx) * kMatMetaLowBytes;
        detail::encode_matrix_128_host<false>(
            mptr, meta_ptr, &mat_lane_u32s[static_cast<size_t>(mat_idx) * 4u],
            mat_tmp, work, seq_res);
        mat_blob.insert(mat_blob.end(), mat_tmp.begin(), mat_tmp.end());
        ++mat_idx;
      }
    } else if (k == SpanKind::MatrixBF16_128) {
      const size_t cnt = static_cast<size_t>(descs[i].byte_len / kMatBf16RawBytes);
      for (size_t m = 0u; m < cnt; ++m) {
        const uint8_t* mptr = raw + descs[i].byte_offset + m * kMatBf16RawBytes;
        uint8_t* meta_ptr = low_stream.data() + static_cast<size_t>(layout.non_mat_low_bytes)
                            + static_cast<size_t>(mat_idx) * kMatMetaLowBytes;
        detail::encode_matrix_128_host<true>(
            mptr, meta_ptr, &mat_lane_u32s[static_cast<size_t>(mat_idx) * 4u],
            mat_tmp, work, seq_res);
        mat_blob.insert(mat_blob.end(), mat_tmp.begin(), mat_tmp.end());
        ++mat_idx;
      }
    }
  }

  // 3. rANS32 encode 64 KiB chunks of unified low_stream.
  std::vector<uint32_t> chunk_words(num_chunks, 0u);
  std::vector<uint8_t> chunk_blob;
  chunk_blob.reserve(low_bytes);
  std::vector<uint8_t> chunk_tmp;
  std::vector<uint16_t> rev_words;

  for (uint32_t c = 0u; c < num_chunks; ++c) {
    const size_t c_off = static_cast<size_t>(c) * kChunkBytes;
    const uint32_t c_len = static_cast<uint32_t>(
        std::min<size_t>(kChunkBytes, static_cast<size_t>(low_bytes) - c_off));
    detail::encode_rans32_chunk_host(
        low_stream.data() + c_off, c_len, chunk_tmp, chunk_words[c], rev_words);
    chunk_blob.insert(chunk_blob.end(), chunk_tmp.begin(), chunk_tmp.end());
  }

  // 4. Assemble payload & apply incompressible literal fallback.
  const size_t desc_bytes = static_cast<size_t>(ndescs) * sizeof(NeutrSpanDesc);
  const size_t cw_bytes   = static_cast<size_t>(num_chunks) * sizeof(uint32_t);
  const size_t ml_bytes   = static_cast<size_t>(layout.num_mats) * 4u * sizeof(uint16_t);
  const size_t stored_bytes = desc_bytes + cw_bytes + chunk_blob.size() + ml_bytes + mat_blob.size();

  if (stored_bytes >= raw_bytes) {
    if (out_was_literal) *out_was_literal = true;
    return detail::emit_literal_packet(raw, raw_bytes, orig_crc, out_buf, out_cap, out_written);
  }

  const size_t total_packet = sizeof(NeutrLosslessHeader) + stored_bytes;
  if (out_cap < total_packet) return kErrBufSmall;

  uint8_t* payload = out_buf + sizeof(NeutrLosslessHeader);
  size_t off = 0u;
  for (uint32_t i = 0u; i < ndescs; ++i) {
    detail::serialize_desc(payload + off, descs[i]);
    off += sizeof(NeutrSpanDesc);
  }
  for (uint32_t c = 0u; c < num_chunks; ++c) {
    detail::write_u32_le(payload + off, chunk_words[c]);
    off += 4u;
  }
  if (!chunk_blob.empty()) {
    std::memcpy(payload + off, chunk_blob.data(), chunk_blob.size());
    off += chunk_blob.size();
  }
  for (size_t i = 0u; i < mat_lane_u32s.size(); ++i) {
    detail::write_u16_le(payload + off, mat_lane_u32s[i]);
    off += 2u;
  }
  if (!mat_blob.empty()) {
    std::memcpy(payload + off, mat_blob.data(), mat_blob.size());
    off += mat_blob.size();
  }

  const uint32_t stored_crc = crc32_ieee(payload, stored_bytes);
  NeutrLosslessHeader hdr{};
  std::memcpy(hdr.magic, kMagic, 4u);
  hdr.version = kVersion;
  hdr.flags = 0u;
  if (layout.num_mats > 0u) hdr.flags |= kFlagHasMatrices;
  if (layout.has_mat_bf16)  hdr.flags |= kFlagMatrixBf16;
  hdr.orig_bytes           = static_cast<uint64_t>(raw_bytes);
  hdr.stored_bytes         = static_cast<uint64_t>(stored_bytes);
  hdr.orig_crc32           = orig_crc;
  hdr.stored_crc32         = stored_crc;
  hdr.num_chunks           = num_chunks;
  hdr.num_mats             = layout.num_mats;
  hdr.low_bytes            = low_bytes;
  hdr.transform_desc_count = ndescs;
  detail::serialize_header(out_buf, hdr);

  if (out_written) *out_written = total_packet;
  return kOk;
}

static inline int32_t decode_host(const uint8_t* in_buf, size_t in_bytes,
                                  uint8_t* out_raw, size_t out_cap,
                                  size_t* out_written) {
  if (out_written) *out_written = 0u;
  if (!in_buf) return kErrInvalidArg;

  NeutrLosslessHeader hdr{};
  const int32_t env_rc = validate_ntlk_envelope(in_buf, in_bytes, &hdr);
  if (env_rc != kOk) return env_rc;

  if (hdr.orig_bytes > static_cast<uint64_t>(out_cap)) return kErrBufSmall;
  if (hdr.orig_bytes > 0u && !out_raw) return kErrInvalidArg;

  const uint8_t* payload = in_buf + sizeof(NeutrLosslessHeader);
  const size_t stored_bytes = static_cast<size_t>(hdr.stored_bytes);

  if ((hdr.flags & kFlagLiteral) != 0u) {
    if (hdr.orig_bytes > 0u) {
      std::memcpy(out_raw, payload, static_cast<size_t>(hdr.orig_bytes));
    }
    if (out_written) *out_written = static_cast<size_t>(hdr.orig_bytes);
    return kOk;
  }

  const size_t desc_bytes = static_cast<size_t>(hdr.transform_desc_count) * sizeof(NeutrSpanDesc);
  if (desc_bytes > stored_bytes) return kErrTruncated;

  std::vector<NeutrSpanDesc> descs(hdr.transform_desc_count);
  for (uint32_t i = 0u; i < hdr.transform_desc_count; ++i) {
    detail::deserialize_desc(payload + static_cast<size_t>(i) * sizeof(NeutrSpanDesc), descs[i]);
  }

  detail::ValidatedLayout layout{};
  const int32_t vrc = detail::validate_descs(
      descs.data(), hdr.transform_desc_count, hdr.orig_bytes, layout);
  if (vrc != kOk) return vrc;

  if (layout.total_low_bytes != static_cast<uint64_t>(hdr.low_bytes) ||
      layout.num_mats != hdr.num_mats) {
    return kErrBadHeader;
  }
  const uint32_t expected_chunks =
      (layout.total_low_bytes == 0u)
          ? 0u
          : static_cast<uint32_t>((layout.total_low_bytes + kChunkBytes - 1u) / kChunkBytes);
  if (expected_chunks != hdr.num_chunks) {
    return kErrBadHeader;
  }
  const bool flag_has_mats = (hdr.flags & kFlagHasMatrices) != 0u;
  const bool flag_bf16     = (hdr.flags & kFlagMatrixBf16) != 0u;
  if (flag_has_mats != (layout.num_mats > 0u) || flag_bf16 != layout.has_mat_bf16) {
    return kErrBadHeader;
  }

  size_t off = desc_bytes;
  const size_t cw_bytes = static_cast<size_t>(hdr.num_chunks) * sizeof(uint32_t);
  if (cw_bytes > stored_bytes - off) return kErrTruncated;
  std::vector<uint32_t> chunk_words(hdr.num_chunks);
  uint64_t total_chunk_blob = 0u;
  for (uint32_t c = 0u; c < hdr.num_chunks; ++c) {
    chunk_words[c] = detail::read_u32_le(payload + off + static_cast<size_t>(c) * 4u);
    total_chunk_blob += static_cast<uint64_t>(chunk_words[c] & 0x7FFFFFFFu);
  }
  off += cw_bytes;
  if (total_chunk_blob > static_cast<uint64_t>(stored_bytes - off)) return kErrTruncated;
  const size_t chunk_blob_off = off;
  off += static_cast<size_t>(total_chunk_blob);

  const size_t ml_bytes = static_cast<size_t>(hdr.num_mats) * 4u * sizeof(uint16_t);
  if (ml_bytes > stored_bytes - off) return kErrTruncated;
  std::vector<uint16_t> mat_lane_u32s(static_cast<size_t>(hdr.num_mats) * 4u, 0u);
  uint64_t total_mat_blob = 0u;
  for (size_t i = 0u; i < mat_lane_u32s.size(); ++i) {
    mat_lane_u32s[i] = detail::read_u16_le(payload + off + i * 2u);
    total_mat_blob += static_cast<uint64_t>(mat_lane_u32s[i]) * 4u;
  }
  off += ml_bytes;
  if (total_mat_blob != static_cast<uint64_t>(stored_bytes - off)) return kErrTruncated;
  const size_t mat_blob_off = off;

  std::vector<uint8_t> decoded(static_cast<size_t>(hdr.orig_bytes));

  // Decode unified low_stream.
  std::vector<uint8_t> low_stream(hdr.low_bytes);
  if (hdr.low_bytes > 0u) {
    size_t c_in_off = chunk_blob_off;
    for (uint32_t c = 0u; c < hdr.num_chunks; ++c) {
      const size_t c_out_off = static_cast<size_t>(c) * kChunkBytes;
      const uint32_t c_len = static_cast<uint32_t>(
          std::min<size_t>(kChunkBytes, static_cast<size_t>(hdr.low_bytes) - c_out_off));
      const int32_t rrc = detail::decode_rans32_chunk_host(
          payload + c_in_off, chunk_words[c], low_stream.data() + c_out_off, c_len);
      if (rrc != kOk) return rrc;
      c_in_off += static_cast<size_t>(chunk_words[c] & 0x7FFFFFFFu);
    }

    size_t low_off = 0u;
    for (uint32_t i = 0u; i < hdr.transform_desc_count; ++i) {
      const SpanKind k = static_cast<SpanKind>(descs[i].kind);
      if (k == SpanKind::MatrixF32_128 || k == SpanKind::MatrixBF16_128) continue;
      detail::transform_span_dec(
          low_stream.data() + low_off, decoded.data() + descs[i].byte_offset, descs[i]);
      low_off += static_cast<size_t>(descs[i].byte_len);
    }
  }

  // Decode 128x128 matrices.
  if (hdr.num_mats > 0u) {
    std::vector<float> work;
    std::vector<uint32_t> seq_res;
    size_t m_in_off = mat_blob_off;
    uint32_t m_idx = 0u;
    for (uint32_t i = 0u; i < hdr.transform_desc_count; ++i) {
      const SpanKind k = static_cast<SpanKind>(descs[i].kind);
      if (k == SpanKind::MatrixF32_128 || k == SpanKind::MatrixBF16_128) {
        const bool is_bf16 = (k == SpanKind::MatrixBF16_128);
        const size_t raw_m_bytes = is_bf16 ? kMatBf16RawBytes : kMatF32RawBytes;
        const size_t cnt = static_cast<size_t>(descs[i].byte_len / raw_m_bytes);
        for (size_t m = 0u; m < cnt; ++m) {
          const uint16_t* lu = &mat_lane_u32s[static_cast<size_t>(m_idx) * 4u];
          const size_t lane_bytes_len =
              (static_cast<size_t>(lu[0]) + lu[1] + lu[2] + lu[3]) * 4u;
          const uint8_t* meta_ptr = low_stream.data() + static_cast<size_t>(layout.non_mat_low_bytes)
                                    + static_cast<size_t>(m_idx) * kMatMetaLowBytes;
          const int32_t mrc = is_bf16
              ? detail::decode_matrix_128_host<true>(
                    meta_ptr, lu, payload + m_in_off, lane_bytes_len,
                    decoded.data() + descs[i].byte_offset + m * raw_m_bytes, work, seq_res)
              : detail::decode_matrix_128_host<false>(
                    meta_ptr, lu, payload + m_in_off, lane_bytes_len,
                    decoded.data() + descs[i].byte_offset + m * raw_m_bytes, work, seq_res);
          if (mrc != kOk) return mrc;
          m_in_off += lane_bytes_len;
          ++m_idx;
        }
      }
    }
  }

  const uint32_t calc_orig_crc = crc32_ieee(decoded.data(), decoded.size());
  if (calc_orig_crc != hdr.orig_crc32) return kErrOrigCrc;

  if (!decoded.empty()) {
    std::memcpy(out_raw, decoded.data(), decoded.size());
  }
  if (out_written) *out_written = decoded.size();
  return kOk;
}

}  // namespace neutr_kv_codec
