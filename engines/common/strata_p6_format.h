// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_p6_format.h — Canonical Planar-P6 NVFP4 (4.375 bpw) Layout & Codec
// =============================================================================
// Zero-dependency, header-only C++17 (CUDA/HIP __host__ __device__ safe) helper
// capturing the exact shared bit layout used across Qwen and Glimmer backends:
//
//   Raw GGML_NVFP4 (qtype 40) row layout (cols % 16 == 0):
//     [0 .. cols/2)                       E2M1 packed nibbles (lo=2*j, hi=2*j+1)
//     [cols/2 .. cols/2 + cols/16)        UE4M3 block-16 scales (1 byte / 16 wts)
//     [.. s2_off)                         zero padding to 4B boundary
//     [s2_off .. s2_off + 4)              FP32 weight_scale_2 (little-endian)
//     [s2_off + 4 .. raw_row_bytes)       zero padding to 16B boundary
//     where s2_off = ((cols >> 1) + (cols >> 4) + 3) & ~3
//           raw_row_bytes = (s2_off + 4 + 15) & ~15
//
//   Canonical Row-Major Planar-P6 layout (4.375 bpw, cols > 0 && cols % 256 == 0):
//     Per-row geometry:
//       q_row_bytes  = cols >> 1                  (multiple of 128 B)
//       s6_row_bytes = ((cols >> 4) * 3) >> 2     (multiple of 12 B; 4B aligned;
//                                                  16B aligned when cols % 1024 == 0)
//       p6_row_bytes = q_row_bytes + s6_row_bytes (exact 35/8 bits/wt = 4.375 bpw)
//     Matrix / slab planes for `rows` rows:
//       Q_plane  [rows, q_row_bytes]  at byte offset 0
//       S6_plane [rows, s6_row_bytes] at byte offset rows * q_row_bytes
//         (always 128B-aligned relative to slab base since q_row_bytes % 128 == 0)
//
//   6-bit offset-exponent scale packing (16 UE4M3 bytes -> 3 x uint32_t LE = 12 B):
//     Identical across:
//       - engines/common/ggml_quant_kernels.cuh (nvfp4_p6_unpack4/16, k_pack_nvfp4_to_planar_p6)
//       - engines/qwen/strata_hyperdrive_lmhead.cuh (k_hd_pack_nvfp4_subset_to_p6)
//       - engines/glimmer/strata_glimmer_nvfp4_tc.cuh (nvfp4_p6_unpack4/16, k_repack_s_tiles)
//
//     Actual `base_off` semantics: raw minimum unsigned UE4M3 byte `min_sc` across the
//     slab/matrix (NOT `min_exp << 3`; note stale comment in ggml_quant_kernels.cuh:126).
//     Each scale byte satisfies:
//       base_off <= sc[i] <= base_off + 63   and   sc[i] <= max_allowed
//       code6[i] = (sc[i] - base_off) & 0x3F
//       decode:    sc[i] = code6[i] + base_off  (<= 127 => 0 cross-byte carry in unpack4!)
//
//     Policy note on UE4M3 byte 0x7F (127, FP8 E4M3 NaN):
//       - Glimmer (strata_glimmer_nvfp4_tc.cuh:5134) rejects 0x7F (max_sc <= 126, 448.0).
//       - Qwen (ggml_quant_kernels.cuh:12405) checks (b & 0x80) == 0 (allows 0..127).
//       Helpers default to `allow_e4m3_nan = false` (strictly finite UE4M3 <= 0x7E)
//       and accept `allow_e4m3_nan = true` to match legacy Qwen slab validation.
//
//     Packing of c[0..15] (each in [0, 63]) into 3 x uint32_t little-endian words:
//       w0 =  c[0]        | (c[1]  << 6)  | (c[2]  << 12) | (c[3]  << 18) | (c[4]  << 24) | ((c[5]  & 0x3u) << 30)
//       w1 = (c[5]  >> 2) | (c[6]  << 4)  | (c[7]  << 10) | (c[8]  << 16) | (c[9]  << 22) | ((c[10] & 0xFu) << 28)
//       w2 = (c[10] >> 4) | (c[11] << 2)  | (c[12] << 8)  | (c[13] << 14) | (c[14] << 20) | (c[15] << 26)
// =============================================================================
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_P6_HD __host__ __device__ __forceinline__
#else
#define STRATA_P6_HD inline
#endif

namespace strata {
namespace p6 {

static constexpr double  kP6BitsPerWeight      = 4.375;
static constexpr int32_t kP6ColsAlign          = 256;
static constexpr int32_t kP6BlockElems         = 16;
static constexpr int32_t kP6ScalesPerGroup     = 16;
static constexpr int32_t kP6GroupBytes         = 12;
static constexpr int32_t kP6MaxCols            = 0x3FFFFFFF;  // avoids signed 32-bit overflow in (cols >> 1) + s6
static constexpr uint8_t kP6MaxCode            = 63u;
static constexpr uint8_t kP6MinSubnormalScale  = 0x01u;       // UE4M3 2^-9 = 1/512
static constexpr uint8_t kP6MaxFiniteScaleByte = 0x7Eu;       // UE4M3 448.0 (126)
static constexpr uint8_t kP6MaxQwenScaleByte   = 0x7Fu;       // UE4M3 NaN encoding (127), legacy Qwen check

struct P6RowLayout {
  int32_t cols           = 0;
  int32_t n_blocks       = 0;  // cols / 16
  int32_t n_groups16     = 0;  // cols / 256 (each group packs 16 scales -> 12 B)
  int32_t q_row_bytes    = 0;  // cols / 2 (multiple of 128 B when valid)
  int32_t s6_row_bytes   = 0;  // n_groups16 * 12 (multiple of 12 B when valid)
  int32_t p6_row_bytes   = 0;  // q_row_bytes + s6_row_bytes (4.375 bpw)
  int32_t raw_scale_off  = 0;  // cols / 2
  int32_t raw_s2_off     = 0;  // align4(cols/2 + cols/16)
  int32_t raw_row_bytes  = 0;  // align16(raw_s2_off + 4)
  int32_t q_align_bytes  = 0;  // 128 when valid
  int32_t s6_align_bytes = 0;  // 16 when cols % 1024 == 0, else 4 when valid
  bool    valid          = false;

  STRATA_P6_HD size_t matrix_q_bytes(int64_t rows) const noexcept {
    if (!valid || rows <= 0) return 0u;
    return static_cast<size_t>(rows) * static_cast<size_t>(q_row_bytes);
  }

  STRATA_P6_HD size_t matrix_s6_offset(int64_t rows) const noexcept {
    return matrix_q_bytes(rows);
  }

  STRATA_P6_HD size_t matrix_s6_bytes(int64_t rows) const noexcept {
    if (!valid || rows <= 0) return 0u;
    return static_cast<size_t>(rows) * static_cast<size_t>(s6_row_bytes);
  }

  STRATA_P6_HD size_t matrix_total_bytes(int64_t rows) const noexcept {
    if (!valid || rows <= 0) return 0u;
    return static_cast<size_t>(rows) * static_cast<size_t>(p6_row_bytes);
  }

  STRATA_P6_HD double bits_per_weight() const noexcept {
    if (!valid || cols <= 0) return 0.0;
    return (static_cast<double>(p6_row_bytes) * 8.0) / static_cast<double>(cols);
  }
};

STRATA_P6_HD bool is_valid_p6_cols(int32_t cols) noexcept {
  return cols > 0 && cols <= kP6MaxCols && (cols & (kP6ColsAlign - 1)) == 0;
}

STRATA_P6_HD P6RowLayout compute_p6_layout(int32_t cols) noexcept {
  P6RowLayout out;
  if (!is_valid_p6_cols(cols)) return out;

  const int32_t n_blocks      = cols >> 4;
  const int32_t n_groups16    = cols >> 8;
  const int32_t q_row_bytes   = cols >> 1;
  const int32_t s6_row_bytes  = n_groups16 * kP6GroupBytes;  // == ((cols >> 4) * 3) >> 2
  const int32_t raw_scale_off = q_row_bytes;
  const int32_t raw_s2_off    = (q_row_bytes + n_blocks + 3) & ~3;
  const int32_t raw_row_bytes = (raw_s2_off + 4 + 15) & ~15;

  out.cols           = cols;
  out.n_blocks       = n_blocks;
  out.n_groups16     = n_groups16;
  out.q_row_bytes    = q_row_bytes;
  out.s6_row_bytes   = s6_row_bytes;
  out.p6_row_bytes   = q_row_bytes + s6_row_bytes;
  out.raw_scale_off  = raw_scale_off;
  out.raw_s2_off     = raw_s2_off;
  out.raw_row_bytes  = raw_row_bytes;
  out.q_align_bytes  = 128;
  out.s6_align_bytes = ((s6_row_bytes & 15) == 0) ? 16 : 4;
  out.valid          = true;
  return out;
}

// Endian-safe, alignment-safe 32-bit little-endian load/store helpers.
STRATA_P6_HD uint32_t p6_load_u32_le(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

STRATA_P6_HD void p6_store_u32_le(uint8_t* p, uint32_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

// Pack 16 unsigned scale bytes relative to `base_off` into 3 x uint32_t (96 bits).
// Caller guarantees base_off <= sc[i] <= base_off + 63 and sc[i] <= 127.
STRATA_P6_HD void p6_pack16_codes(
    const uint8_t sc[16],
    uint8_t base_off,
    uint32_t& w0,
    uint32_t& w1,
    uint32_t& w2) noexcept {
  uint32_t c[16];
  for (int i = 0; i < 16; ++i) {
    c[i] = static_cast<uint32_t>(static_cast<uint32_t>(sc[i]) - static_cast<uint32_t>(base_off)) & 0x3Fu;
  }
  w0 =  c[0]        | (c[1]  << 6)  | (c[2]  << 12) | (c[3]  << 18) | (c[4]  << 24) | ((c[5]  & 0x3u) << 30);
  w1 = (c[5]  >> 2) | (c[6]  << 4)  | (c[7]  << 10) | (c[8]  << 16) | (c[9]  << 22) | ((c[10] & 0xFu) << 28);
  w2 = (c[10] >> 4) | (c[11] << 2)  | (c[12] << 8)  | (c[13] << 14) | (c[14] << 20) | (c[15] << 26);
}

// Unpack 4 x 6-bit codes from low 24 bits of w24 into 4 UE4M3 bytes (0 cross-byte carry for sc <= 127).
STRATA_P6_HD uint32_t p6_unpack4(uint32_t w24, uint32_t base_off_x4) noexcept {
  const uint32_t c4 = (w24 & 0x3Fu) |
                      ((w24 & 0xFC0u) << 2) |
                      ((w24 & 0x3F000u) << 4) |
                      ((w24 & 0xFC0000u) << 6);
  return c4 + base_off_x4;
}

// Unpack 16 x 6-bit codes (96 bits in w0, w1, w2) into 4 x uint32_t (16 UE4M3 bytes LE).
STRATA_P6_HD void p6_unpack16(
    uint32_t w0,
    uint32_t w1,
    uint32_t w2,
    uint32_t base_off_x4,
    uint32_t out[4]) noexcept {
  out[0] = p6_unpack4(w0, base_off_x4);
  out[1] = p6_unpack4((w0 >> 24) | (w1 << 8), base_off_x4);
  out[2] = p6_unpack4((w1 >> 16) | (w2 << 16), base_off_x4);
  out[3] = p6_unpack4(w2 >> 8, base_off_x4);
}

// Extract a single UE4M3 scale byte for block `k_blk` from a Planar-P6 S6 row buffer.
// Portable equivalent of nvfp4_p6_get_u8 using byte-safe LE word loads (zero UB).
STRATA_P6_HD uint8_t p6_get_scale_u8(
    const uint8_t* s6_row,
    int32_t k_blk,
    uint8_t base_off) noexcept {
  const int32_t bit   = k_blk * 6;
  const int32_t w_idx = bit >> 5;
  const int32_t sh    = bit & 31;
  const uint32_t lo   = p6_load_u32_le(s6_row + static_cast<size_t>(w_idx) * 4u);
  const uint32_t hi   = (sh > 26) ? p6_load_u32_le(s6_row + static_cast<size_t>(w_idx + 1) * 4u) : 0u;
  const uint32_t code6 = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & 0x3Fu;
  return static_cast<uint8_t>(code6 + static_cast<uint32_t>(base_off));
}

inline bool is_valid_p6_s2(float s2) noexcept {
  return (s2 > 0.0f) && std::isfinite(s2);
}

inline uint8_t p6_max_scale_byte(bool allow_e4m3_nan) noexcept {
  return allow_e4m3_nan ? kP6MaxQwenScaleByte : kP6MaxFiniteScaleByte;
}

inline float p6_load_f32_le(const uint8_t* p) noexcept {
  const uint32_t u = p6_load_u32_le(p);
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint32_t p6_f32_to_bits(float f) noexcept {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

// Compute the canonical `base_off = min_sc` for a UE4M3 scale array and verify
// that all scales are non-negative, within max_allowed (0x7E finite or 0x7F Qwen
// legacy), and fit inside a single 6-bit window [min_sc, min_sc + 63].
inline bool check_p6_scale_range_host(
    const uint8_t* scales,
    size_t count,
    uint8_t* out_base_off,
    bool allow_e4m3_nan = false) noexcept {
  if (!scales || count == 0u || !out_base_off) return false;
  const uint8_t max_allowed = p6_max_scale_byte(allow_e4m3_nan);
  uint8_t min_sc = 0xFFu;
  uint8_t max_sc = 0x00u;
  for (size_t i = 0; i < count; ++i) {
    const uint8_t b = scales[i];
    if (b > max_allowed) return false;
    if (b < min_sc) min_sc = b;
    if (b > max_sc) max_sc = b;
  }
  if (min_sc > max_sc) return false;
  if (static_cast<int32_t>(max_sc) - static_cast<int32_t>(min_sc) > static_cast<int32_t>(kP6MaxCode)) {
    return false;
  }
  *out_base_off = min_sc;
  return true;
}

// Pack one raw GGML_NVFP4 row into separate Planar-P6 Q and S6 row buffers.
// Returns false without partial contract guarantees if layout, pointers, or scale range are invalid.
inline bool pack_p6_row_host(
    const uint8_t* raw_row,
    const P6RowLayout& layout,
    uint8_t base_off,
    uint8_t* dst_q,
    uint8_t* dst_s6,
    bool allow_e4m3_nan = false) noexcept {
  if (!layout.valid || !raw_row || !dst_q || !dst_s6) return false;

  const uint8_t max_allowed = p6_max_scale_byte(allow_e4m3_nan);
  if (base_off > max_allowed) return false;

  const uint8_t* sc_row = raw_row + layout.raw_scale_off;
  for (int32_t k = 0; k < layout.n_blocks; ++k) {
    const uint8_t b = sc_row[k];
    if (b > max_allowed || b < base_off) return false;
    if (static_cast<int32_t>(b) - static_cast<int32_t>(base_off) > static_cast<int32_t>(kP6MaxCode)) {
      return false;
    }
  }

  std::memcpy(dst_q, raw_row, static_cast<size_t>(layout.q_row_bytes));

  for (int32_t g = 0; g < layout.n_groups16; ++g) {
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
    p6_pack16_codes(sc_row + static_cast<size_t>(g) * kP6ScalesPerGroup, base_off, w0, w1, w2);
    uint8_t* out = dst_s6 + static_cast<size_t>(g) * kP6GroupBytes;
    p6_store_u32_le(out + 0, w0);
    p6_store_u32_le(out + 4, w1);
    p6_store_u32_le(out + 8, w2);
  }
  return true;
}

// Unpack one Planar-P6 row (Q + S6 + base_off + s2) back into a zero-padded raw GGML_NVFP4 row.
inline bool unpack_p6_row_host(
    const uint8_t* src_q,
    const uint8_t* src_s6,
    const P6RowLayout& layout,
    uint8_t base_off,
    float s2,
    uint8_t* dst_raw_row,
    bool allow_e4m3_nan = false) noexcept {
  if (!layout.valid || !src_q || !src_s6 || !dst_raw_row) return false;
  if (!is_valid_p6_s2(s2)) return false;

  const uint8_t max_allowed = p6_max_scale_byte(allow_e4m3_nan);
  if (base_off > max_allowed) return false;

  std::memset(dst_raw_row, 0, static_cast<size_t>(layout.raw_row_bytes));
  std::memcpy(dst_raw_row, src_q, static_cast<size_t>(layout.q_row_bytes));

  const uint32_t bo4 = static_cast<uint32_t>(base_off) * 0x01010101u;
  uint8_t* sc_dst = dst_raw_row + layout.raw_scale_off;
  for (int32_t g = 0; g < layout.n_groups16; ++g) {
    const uint8_t* in = src_s6 + static_cast<size_t>(g) * kP6GroupBytes;
    const uint32_t w0 = p6_load_u32_le(in + 0);
    const uint32_t w1 = p6_load_u32_le(in + 4);
    const uint32_t w2 = p6_load_u32_le(in + 8);
    uint32_t u[4] = {0u, 0u, 0u, 0u};
    p6_unpack16(w0, w1, w2, bo4, u);
    uint8_t* gd = sc_dst + static_cast<size_t>(g) * kP6ScalesPerGroup;
    p6_store_u32_le(gd + 0,  u[0]);
    p6_store_u32_le(gd + 4,  u[1]);
    p6_store_u32_le(gd + 8,  u[2]);
    p6_store_u32_le(gd + 12, u[3]);
    for (int i = 0; i < 16; ++i) {
      if (gd[i] > max_allowed) return false;
    }
  }

  p6_store_u32_le(dst_raw_row + layout.raw_s2_off, p6_f32_to_bits(s2));
  return true;
}

// Verify that Planar-P6 (src_q, src_s6, base_off, expected_s2) matches `raw_row` bit-for-bit:
//   - valid layout, finite positive expected_s2, exact uint32 bit match with raw s2
//   - exact Q-plane nibble byte match
//   - exact UE4M3 scale byte match via both p6_unpack16 and single-scale p6_get_scale_u8
//   - all scale bytes obey base_off <= sc[k] <= min(max_allowed, base_off + 63)
inline bool verify_p6_bitexact(
    const uint8_t* raw_row,
    const uint8_t* src_q,
    const uint8_t* src_s6,
    const P6RowLayout& layout,
    uint8_t base_off,
    float expected_s2,
    bool allow_e4m3_nan = false) noexcept {
  if (!layout.valid || !raw_row || !src_q || !src_s6) return false;
  if (!is_valid_p6_s2(expected_s2)) return false;

  const uint8_t max_allowed = p6_max_scale_byte(allow_e4m3_nan);
  if (base_off > max_allowed) return false;

  const uint32_t raw_s2_bits = p6_load_u32_le(raw_row + layout.raw_s2_off);
  const uint32_t exp_s2_bits = p6_f32_to_bits(expected_s2);
  if (raw_s2_bits != exp_s2_bits) return false;

  if (std::memcmp(raw_row, src_q, static_cast<size_t>(layout.q_row_bytes)) != 0) return false;

  const uint8_t* raw_sc = raw_row + layout.raw_scale_off;
  const uint32_t bo4 = static_cast<uint32_t>(base_off) * 0x01010101u;
  for (int32_t g = 0; g < layout.n_groups16; ++g) {
    const uint8_t* in = src_s6 + static_cast<size_t>(g) * kP6GroupBytes;
    const uint32_t w0 = p6_load_u32_le(in + 0);
    const uint32_t w1 = p6_load_u32_le(in + 4);
    const uint32_t w2 = p6_load_u32_le(in + 8);
    uint32_t u[4] = {0u, 0u, 0u, 0u};
    p6_unpack16(w0, w1, w2, bo4, u);
    uint8_t dec[16];
    p6_store_u32_le(dec + 0,  u[0]);
    p6_store_u32_le(dec + 4,  u[1]);
    p6_store_u32_le(dec + 8,  u[2]);
    p6_store_u32_le(dec + 12, u[3]);

    const int32_t k0 = g * kP6ScalesPerGroup;
    for (int32_t i = 0; i < kP6ScalesPerGroup; ++i) {
      const uint8_t orig = raw_sc[k0 + i];
      if (orig > max_allowed || orig < base_off) return false;
      if (static_cast<int32_t>(orig) - static_cast<int32_t>(base_off) > static_cast<int32_t>(kP6MaxCode)) {
        return false;
      }
      if (dec[i] != orig) return false;
      if (p6_get_scale_u8(src_s6, k0 + i, base_off) != orig) return false;
    }
  }
  return true;
}

}  // namespace p6
}  // namespace strata
