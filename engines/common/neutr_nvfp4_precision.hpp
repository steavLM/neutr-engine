// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// neutr_nvfp4_precision.hpp — Blackwell Desktop (sm_120a / sm_121a) NVFP4
// Pure-Inference Precision Recovery & Mixed-Format Calibration Suite
// =============================================================================
// Zero-dependency C++20 pure-inference reference & calibration primitives:
//   1. Exact OCP/Blackwell NVFP4 Codec: E2M1 + uniform E0M3 + Block-16 UE4M3
//      (with sm_120a/sm_121a bit-7 format tag) + FourOverSix (4/6) adaptive
//      block scaling + IEEE BF16 round-to-nearest-even.
//   2. SpliceGEMM (arXiv:2611.04887):
//      - Top-variance sparse BF16 hot-channel selection (Proposition 1 /
//        Theorem 1 bound constant C ~ 3.68, Corollary 1 mean-gap check)
//        + decoupled masked-bulk NVFP4 + unscaled BF16 sparse compensation.
//   3. ResServe (arXiv:2611.08713):
//      - Full-residue decode compensation (M-Ext: base + residue NVFP4 with
//        on-chip FP32 Fold).
//      - Selective prefill compensation (K-Ext: 8-channel block-local top-k
//        selection for rho in {0, 0.125, 0.25, 0.5, 1.0}, K_eff = K*(1+rho)).
//      - Residue-compensated decode attention (ResAttn: pre-softmax folded
//        query base + residue scores).
//   4. FlipQuant (arXiv:2611.18769):
//      - Per-(r x 64) hardware MMA tile E2M1/E0M3 binary format map optimizer
//        (default 16x64 on sm_120a/sm_121a): exact top-K + tail bucketed KL
//        distillation loss, exact tile gradient g_u = sum_{tile} G_tilde * Delta,
//        Adam + STE calibration, zero-overhead UE4M3 bit-7 tag packing, mixed-
//        format GEMM, and Appendix D.7 identity-matrix weight read-back check.
// =============================================================================
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace neutr {
namespace nvfp4 {

// ============================================================================
// 1. Exact IEEE BF16, UE4M3 (FP8 Block Scale), E2M1, and E0M3 Codec
// ============================================================================

inline constexpr size_t kNVFP4BlockSize = 16;
inline constexpr float kE2M1Max = 6.0f;
inline constexpr float kE0M3Max = 7.0f;
inline constexpr float kUE4M3Max = 448.0f;
inline constexpr float kUE4M3MinSubnormal = 1.0f / 512.0f;  // 2^-9
inline constexpr float kNVFP4TensorScaleDenom = kE2M1Max * kUE4M3Max;  // 2688.0f

// Exact IEEE/OCP FP4 E2M1 magnitude codebook (bits [2:0] -> magnitude; bit 3 = sign)
inline constexpr std::array<float, 8> kE2M1Mag = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

// Exact Blackwell hardware-native E0M3 uniform magnitude codebook
// (FlipQuant arXiv:2611.18769 §2.3, §3.1, Appendix D.1-D.2):
// magnitudes {0, 1, 2, 3, 4, 5, 6, 7} with block scale max|v|/7.
inline constexpr std::array<float, 8> kE0M3Mag = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f};

enum class FP4Format : uint8_t {
  E2M1 = 0,  // OCP / NVFP4 log-spaced {0, 0.5, 1, 1.5, 2, 3, 4, 6}
  E0M3 = 1,  // Blackwell uniform {0, 1, 2, 3, 4, 5, 6, 7}
};

// IEEE BF16 round-to-nearest-even
inline uint16_t float_to_bf16_bits(float x) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16) & 1u;
  const uint32_t rounding_bias = 0x7FFFu + lsb;
  return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float bf16_bits_to_float(uint16_t b) noexcept {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float x = 0.0f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

inline float round_bf16(float x) noexcept {
  return bf16_bits_to_float(float_to_bf16_bits(x));
}

// Compile-time exact UE4M3 (unsigned FP8 E4M3FN, 7-bit magnitude codes 0..126; 127 = NaN)
inline constexpr std::array<float, 127> build_ue4m3_lut() noexcept {
  std::array<float, 127> lut{};
  for (uint32_t code = 0; code < 127; ++code) {
    const uint32_t e = (code >> 3) & 0xFu;
    const uint32_t m = code & 0x7u;
    if (e == 0) {
      lut[code] = static_cast<float>(m) * (1.0f / 512.0f);  // m * 2^-9
    } else {
      const float mant = 1.0f + static_cast<float>(m) * 0.125f;
      const int exp_unbiased = static_cast<int>(e) - 7;
      float pow2 = 1.0f;
      if (exp_unbiased > 0) {
        pow2 = static_cast<float>(1u << exp_unbiased);
      } else if (exp_unbiased < 0) {
        pow2 = 1.0f / static_cast<float>(1u << (-exp_unbiased));
      }
      lut[code] = mant * pow2;
    }
  }
  return lut;
}

inline constexpr std::array<float, 127> kUE4M3Lut = build_ue4m3_lut();

// Hardware-exact UE4M3 decode (ignores sm_120a/sm_121a bit-7 FlipQuant format tag)
inline float ue4m3_to_float(uint8_t byte_with_tag) noexcept {
  const uint8_t code = byte_with_tag & 0x7Fu;
  if (code >= 127u) return kUE4M3Max;  // guard NaN slot
  return kUE4M3Lut[code];
}

inline FP4Format ue4m3_format_tag(uint8_t byte_with_tag) noexcept {
  return (byte_with_tag & 0x80u) ? FP4Format::E0M3 : FP4Format::E2M1;
}

inline uint8_t ue4m3_set_format_tag(uint8_t byte_val, FP4Format fmt) noexcept {
  return static_cast<uint8_t>((byte_val & 0x7Fu) | (fmt == FP4Format::E0M3 ? 0x80u : 0x00u));
}

// Round non-negative float to 7-bit UE4M3 (ties-to-even).
// If clamp_min_subnormal is true, clamps positive inputs to [2^-9, 448].
inline uint8_t float_to_ue4m3(float v, bool clamp_min_subnormal = false) noexcept {
  if (!(v > 0.0f)) {
    return clamp_min_subnormal ? 1u : 0u;
  }
  if (v >= kUE4M3Max) {
    return 126u;  // 0x7E = 448.0f
  }
  if (clamp_min_subnormal && v <= kUE4M3MinSubnormal) {
    return 1u;  // 2^-9
  }
  size_t lo = 0;
  size_t hi = 126;
  while (lo + 1 < hi) {
    const size_t mid = (lo + hi) >> 1;
    if (kUE4M3Lut[mid] <= v) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const float d_lo = v - kUE4M3Lut[lo];
  const float d_hi = kUE4M3Lut[hi] - v;
  size_t best = lo;
  if (d_hi < d_lo) {
    best = hi;
  } else if (d_hi == d_lo) {
    best = ((lo & 1u) == 0u) ? lo : hi;  // tie-to-even
  }
  if (clamp_min_subnormal && best == 0u) best = 1u;
  return static_cast<uint8_t>(best);
}

// Exact FP4 E2M1 encode (4-bit sign-magnitude, IEEE tie-to-even; NaN -> +0)
inline uint8_t float_to_e2m1(float x) noexcept {
  if (std::isnan(x)) return 0u;
  const uint8_t sign = std::signbit(x) ? 0x8u : 0x0u;
  const float a = std::fabs(x);
  uint8_t mag = 0;
  if (a <= 0.25f) {
    mag = 0u;
  } else if (a < 0.75f) {
    mag = 1u;
  } else if (a <= 1.25f) {
    mag = 2u;
  } else if (a < 1.75f) {
    mag = 3u;
  } else if (a <= 2.50f) {
    mag = 4u;
  } else if (a < 3.50f) {
    mag = 5u;
  } else if (a <= 5.00f) {
    mag = 6u;
  } else {
    mag = 7u;
  }
  if (mag == 0u) return 0u;  // canonical +0
  return static_cast<uint8_t>(sign | mag);
}

inline float e2m1_to_float(uint8_t code4) noexcept {
  const float mag = kE2M1Mag[code4 & 0x7u];
  return (code4 & 0x8u) ? -mag : mag;
}

// Exact FP4 E0M3 encode (4-bit sign-magnitude uniform {0..7}, tie-to-even; NaN -> +0)
inline uint8_t float_to_e0m3(float x) noexcept {
  if (std::isnan(x)) return 0u;
  const uint8_t sign = std::signbit(x) ? 0x8u : 0x0u;
  const float a = std::fabs(x);
  uint8_t mag = 0;
  if (a <= 0.5f) {
    mag = 0u;
  } else if (a < 1.5f) {
    mag = 1u;
  } else if (a <= 2.5f) {
    mag = 2u;
  } else if (a < 3.5f) {
    mag = 3u;
  } else if (a <= 4.5f) {
    mag = 4u;
  } else if (a < 5.5f) {
    mag = 5u;
  } else if (a <= 6.5f) {
    mag = 6u;
  } else {
    mag = 7u;
  }
  if (mag == 0u) return 0u;
  return static_cast<uint8_t>(sign | mag);
}

inline float e0m3_to_float(uint8_t code4) noexcept {
  const float mag = kE0M3Mag[code4 & 0x7u];
  return (code4 & 0x8u) ? -mag : mag;
}

inline float fp4_to_float(uint8_t code4, FP4Format fmt) noexcept {
  return (fmt == FP4Format::E0M3) ? e0m3_to_float(code4) : e2m1_to_float(code4);
}

inline uint8_t float_to_fp4(float x, FP4Format fmt) noexcept {
  return (fmt == FP4Format::E0M3) ? float_to_e0m3(x) : float_to_e2m1(x);
}

// ============================================================================
// Block-16 NVFP4 Packed Tensor (4.5 bits/elem, sm_120a/sm_121a layout-compatible)
// ============================================================================

struct NVFP4Tensor {
  size_t rows = 0;
  size_t cols = 0;           // logical columns
  size_t padded_cols = 0;    // rounded up to multiple of 16
  size_t blocks_per_row = 0; // padded_cols / 16
  bool per_row_scale = false;
  float global_scale = 1.0f;           // alpha when !per_row_scale
  std::vector<float> row_scales;       // alpha_r when per_row_scale (causal activations)
  std::vector<uint8_t> packed_codes;   // rows * (padded_cols / 2), low nibble = even col
  std::vector<uint8_t> block_scales;   // rows * blocks_per_row, UE4M3 + bit-7 format tag

  float scale_for_row(size_t r) const noexcept {
    return per_row_scale ? row_scales[r] : global_scale;
  }

  uint8_t get_code(size_t r, size_t c) const noexcept {
    const size_t byte_idx = r * (padded_cols / 2) + (c >> 1);
    return (c & 1u) ? static_cast<uint8_t>((packed_codes[byte_idx] >> 4) & 0xFu)
                    : static_cast<uint8_t>(packed_codes[byte_idx] & 0xFu);
  }

  void set_code(size_t r, size_t c, uint8_t code4) noexcept {
    const size_t byte_idx = r * (padded_cols / 2) + (c >> 1);
    if (c & 1u) {
      packed_codes[byte_idx] = static_cast<uint8_t>(
          (packed_codes[byte_idx] & 0x0Fu) | ((code4 & 0x0Fu) << 4));
    } else {
      packed_codes[byte_idx] = static_cast<uint8_t>(
          (packed_codes[byte_idx] & 0xF0u) | (code4 & 0x0Fu));
    }
  }

  uint8_t get_block_scale_byte(size_t r, size_t blk) const noexcept {
    return block_scales[r * blocks_per_row + blk];
  }

  float effective_block_scale(size_t r, size_t blk) const noexcept {
    return scale_for_row(r) * ue4m3_to_float(get_block_scale_byte(r, blk));
  }
};

enum class NVFP4QuantMode : uint8_t {
  StandardE2M1 = 0,  // block scale = max|v| / 6
  FourOverSix = 1,   // adaptive block scale in {max|v|/6, max|v|/4} minimizing block MSE
  UniformE0M3 = 2,   // FlipQuant E0M3 grid {0..7}, block scale = max|v| / 7, bit-7 tag = 1
};

inline float compute_nvfp4_tensor_scale(const float* data, size_t n) noexcept {
  float amax = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    const float v = data[i];
    if (std::isnan(v)) continue;
    const float a = std::fabs(v);
    if (a > amax) amax = a;
  }
  return (amax > 0.0f) ? (amax / kNVFP4TensorScaleDenom) : 1.0f;
}

inline uint8_t quantize_block16(
    const float* blk_vals,
    size_t valid_len,
    float alpha,
    NVFP4QuantMode mode,
    uint8_t* out_packed8,
    bool clamp_min_subnormal = false) noexcept {
  float buf[kNVFP4BlockSize];
  float amax = 0.0f;
  for (size_t i = 0; i < kNVFP4BlockSize; ++i) {
    const float raw = (i < valid_len) ? blk_vals[i] : 0.0f;
    const float v = std::isnan(raw) ? 0.0f : raw;
    buf[i] = v;
    const float a = std::fabs(v);
    if (a > amax) amax = a;
  }

  auto pack_with_scale = [&](float raw_s_norm, FP4Format fmt, uint8_t* dst8,
                             uint8_t& out_sf_byte) -> double {
    const uint8_t sf7 = float_to_ue4m3(raw_s_norm, clamp_min_subnormal);
    out_sf_byte = ue4m3_set_format_tag(sf7, fmt);
    const float eff_s = alpha * ue4m3_to_float(sf7);
    const float inv_s = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;
    const bool use_inv = (eff_s > 0.0f) && std::isfinite(inv_s);
    auto q_elem = [&](float val) -> uint8_t {
      if (!(eff_s > 0.0f) || val == 0.0f) return 0u;
      return float_to_fp4(use_inv ? (val * inv_s) : (val / eff_s), fmt);
    };
    double sq_err = 0.0;
    for (size_t i = 0; i < kNVFP4BlockSize; i += 2) {
      const uint8_t c0 = q_elem(buf[i]);
      const uint8_t c1 = q_elem(buf[i + 1]);
      dst8[i >> 1] = static_cast<uint8_t>((c0 & 0xFu) | ((c1 & 0xFu) << 4));
      const float r0 = eff_s * fp4_to_float(c0, fmt);
      const float r1 = eff_s * fp4_to_float(c1, fmt);
      const double e0 = static_cast<double>(buf[i] - r0);
      const double e1 = static_cast<double>(buf[i + 1] - r1);
      sq_err += e0 * e0 + e1 * e1;
    }
    return sq_err;
  };

  if (amax == 0.0f || !(alpha > 0.0f)) {
    std::memset(out_packed8, 0, kNVFP4BlockSize / 2);
    const FP4Format fmt = (mode == NVFP4QuantMode::UniformE0M3) ? FP4Format::E0M3 : FP4Format::E2M1;
    return ue4m3_set_format_tag(clamp_min_subnormal ? 1u : 0u, fmt);
  }

  const float max_v = amax / alpha;
  if (mode == NVFP4QuantMode::UniformE0M3) {
    uint8_t sf = 0;
    pack_with_scale(max_v / kE0M3Max, FP4Format::E0M3, out_packed8, sf);
    return sf;
  }
  if (mode == NVFP4QuantMode::StandardE2M1) {
    uint8_t sf = 0;
    pack_with_scale(max_v / kE2M1Max, FP4Format::E2M1, out_packed8, sf);
    return sf;
  }
  // FourOverSix: pick max|v|/4 iff block MSE is strictly lower than max|v|/6.
  uint8_t packed6[8];
  uint8_t packed4[8];
  uint8_t sf6 = 0;
  uint8_t sf4 = 0;
  const double err6 = pack_with_scale(max_v / 6.0f, FP4Format::E2M1, packed6, sf6);
  const double err4 = pack_with_scale(max_v / 4.0f, FP4Format::E2M1, packed4, sf4);
  if (err4 < err6) {
    std::memcpy(out_packed8, packed4, 8);
    return sf4;
  }
  std::memcpy(out_packed8, packed6, 8);
  return sf6;
}

inline NVFP4Tensor quantize_nvfp4(
    const float* data,
    size_t rows,
    size_t cols,
    NVFP4QuantMode mode = NVFP4QuantMode::StandardE2M1,
    bool per_row_scale = false,
    float override_global_scale = 0.0f,
    bool clamp_min_subnormal = false) {
  NVFP4Tensor t;
  t.rows = rows;
  t.cols = cols;
  t.padded_cols = ((cols + kNVFP4BlockSize - 1) / kNVFP4BlockSize) * kNVFP4BlockSize;
  t.blocks_per_row = t.padded_cols / kNVFP4BlockSize;
  t.per_row_scale = per_row_scale;
  t.packed_codes.assign(rows * (t.padded_cols / 2), 0u);
  t.block_scales.assign(rows * t.blocks_per_row, 0u);

  if (per_row_scale) {
    t.row_scales.resize(rows, 1.0f);
    for (size_t r = 0; r < rows; ++r) {
      t.row_scales[r] = (override_global_scale > 0.0f)
                            ? override_global_scale
                            : compute_nvfp4_tensor_scale(data + r * cols, cols);
    }
    t.global_scale = 1.0f;
  } else {
    t.global_scale = (override_global_scale > 0.0f)
                         ? override_global_scale
                         : compute_nvfp4_tensor_scale(data, rows * cols);
  }

  for (size_t r = 0; r < rows; ++r) {
    const float alpha = t.scale_for_row(r);
    const float* row_ptr = data + r * cols;
    for (size_t b = 0; b < t.blocks_per_row; ++b) {
      const size_t col0 = b * kNVFP4BlockSize;
      const size_t valid = (col0 < cols) ? std::min(kNVFP4BlockSize, cols - col0) : 0;
      uint8_t* dst8 = t.packed_codes.data() + r * (t.padded_cols / 2) + b * (kNVFP4BlockSize / 2);
      t.block_scales[r * t.blocks_per_row + b] =
          quantize_block16(row_ptr + col0, valid, alpha, mode, dst8, clamp_min_subnormal);
    }
  }
  return t;
}

inline std::vector<float> dequantize_nvfp4(const NVFP4Tensor& t) {
  std::vector<float> out(t.rows * t.cols, 0.0f);
  for (size_t r = 0; r < t.rows; ++r) {
    const float alpha = t.scale_for_row(r);
    for (size_t b = 0; b < t.blocks_per_row; ++b) {
      const uint8_t sf_byte = t.block_scales[r * t.blocks_per_row + b];
      const FP4Format fmt = ue4m3_format_tag(sf_byte);
      const float eff_s = alpha * ue4m3_to_float(sf_byte);
      const uint8_t* src8 =
          t.packed_codes.data() + r * (t.padded_cols / 2) + b * (kNVFP4BlockSize / 2);
      const size_t col0 = b * kNVFP4BlockSize;
      for (size_t i = 0; i < kNVFP4BlockSize; ++i) {
        const size_t c = col0 + i;
        if (c >= t.cols) break;
        const uint8_t byte_v = src8[i >> 1];
        const uint8_t code4 = (i & 1u) ? static_cast<uint8_t>((byte_v >> 4) & 0xFu)
                                       : static_cast<uint8_t>(byte_v & 0xFu);
        out[r * t.cols + c] = eff_s * fp4_to_float(code4, fmt);
      }
    }
  }
  return out;
}

// Reference FP32 GEMM: Y = X * W^T, X in [M, K], W in [N, K], Y in [M, N]
inline std::vector<float> gemm_fp32_nt(
    const float* X, const float* W, size_t M, size_t N, size_t K) {
  std::vector<float> Y(M * N, 0.0f);
  for (size_t m = 0; m < M; ++m) {
    const float* xm = X + m * K;
    for (size_t n = 0; n < N; ++n) {
      const float* wn = W + n * K;
      float acc = 0.0f;
      for (size_t k = 0; k < K; ++k) {
        acc += xm[k] * wn[k];
      }
      Y[m * N + n] = acc;
    }
  }
  return Y;
}

// Exact NVFP4 GEMM supporting per-block E2M1/E0M3 tags: Y = deq(X) * deq(W)^T (FP32 accumulate)
inline std::vector<float> nvfp4_gemm_nt(const NVFP4Tensor& X, const NVFP4Tensor& W) {
  if (X.cols != W.cols) {
    throw std::invalid_argument("nvfp4_gemm_nt: K dimension mismatch");
  }
  const size_t M = X.rows;
  const size_t N = W.rows;
  const size_t blocks = X.blocks_per_row;
  std::vector<float> Y(M * N, 0.0f);

  for (size_t m = 0; m < M; ++m) {
    const float ax = X.scale_for_row(m);
    const uint8_t* x_row_codes = X.packed_codes.data() + m * (X.padded_cols / 2);
    const uint8_t* x_row_sf = X.block_scales.data() + m * blocks;
    for (size_t n = 0; n < N; ++n) {
      const float aw = W.scale_for_row(n);
      const uint8_t* w_row_codes = W.packed_codes.data() + n * (W.padded_cols / 2);
      const uint8_t* w_row_sf = W.block_scales.data() + n * blocks;
      float acc = 0.0f;
      for (size_t b = 0; b < blocks; ++b) {
        const uint8_t sfx = x_row_sf[b];
        const uint8_t sfw = w_row_sf[b];
        const FP4Format fmtx = ue4m3_format_tag(sfx);
        const FP4Format fmtw = ue4m3_format_tag(sfw);
        const float block_scale = (ax * ue4m3_to_float(sfx)) * (aw * ue4m3_to_float(sfw));
        if (block_scale == 0.0f) continue;
        const uint8_t* xc8 = x_row_codes + b * 8;
        const uint8_t* wc8 = w_row_codes + b * 8;
        float dot16 = 0.0f;
        for (size_t i = 0; i < 8; ++i) {
          const uint8_t xb = xc8[i];
          const uint8_t wb = wc8[i];
          dot16 += fp4_to_float(xb & 0xFu, fmtx) * fp4_to_float(wb & 0xFu, fmtw);
          dot16 += fp4_to_float((xb >> 4) & 0xFu, fmtx) * fp4_to_float((wb >> 4) & 0xFu, fmtw);
        }
        acc += block_scale * dot16;
      }
      Y[m * N + n] = acc;
    }
  }
  return Y;
}

struct PrecisionMetrics {
  double mse = 0.0;
  double nmse = 0.0;
  double snr_db = 0.0;
  double cosine = 0.0;
  double max_abs_err = 0.0;
};

inline PrecisionMetrics compute_precision_metrics(
    const float* ref, const float* approx, size_t n) noexcept {
  double sq_err = 0.0;
  double ref_energy = 0.0;
  double app_energy = 0.0;
  double dot = 0.0;
  double max_err = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double r = static_cast<double>(ref[i]);
    const double a = static_cast<double>(approx[i]);
    const double d = a - r;
    const double ad = std::fabs(d);
    if (ad > max_err) max_err = ad;
    sq_err += d * d;
    ref_energy += r * r;
    app_energy += a * a;
    dot += r * a;
  }
  PrecisionMetrics m;
  m.mse = (n > 0) ? (sq_err / static_cast<double>(n)) : 0.0;
  m.nmse = (ref_energy > 0.0) ? (sq_err / ref_energy) : 0.0;
  m.snr_db = (sq_err > 0.0 && ref_energy > 0.0)
                 ? (10.0 * std::log10(ref_energy / sq_err))
                 : (sq_err == 0.0 ? 120.0 : -120.0);
  const double denom = std::sqrt(ref_energy * app_energy);
  m.cosine = (denom > 0.0) ? (dot / denom) : 1.0;
  m.max_abs_err = max_err;
  return m;
}

// ============================================================================
// 2. SpliceGEMM (arXiv:2611.04887): Top-Variance Sparse BF16 Hot Channels
// ============================================================================

struct SparseChannelSelection {
  std::vector<uint32_t> hot_channels;     // sorted protected channel indices S, |S| = s
  std::vector<uint8_t> is_hot_mask;       // size K: 1 if j in S else 0
  std::vector<double> channel_means;      // mu_j
  std::vector<double> channel_variances;  // v_j = Var(x_j)
  std::vector<double> channel_moments;    // m_j = E[x_j^2] = v_j + mu_j^2
  double constant_C = 0.0;                // [sqrt(B)*c_W + sqrt(B)*c_A*(1 + sqrt(B)*c_W)]^2 (~3.6803)
  double residual_second_moment_sum = 0.0;
  double total_second_moment_sum = 0.0;
  double error_upper_bound_coeff = 0.0;   // C * sum_{j not in S} m_j
  bool corollary1_mean_gap_holds = false; // max_j mu_j^2 < v_(s) - v_(s+1)
};

inline SparseChannelSelection select_sparse_bf16_channels(
    const float* X,
    size_t M,
    size_t K,
    size_t s_budget,
    bool use_second_moment = false) {
  SparseChannelSelection sel;
  const size_t s = std::min(s_budget, K);
  sel.is_hot_mask.assign(K, 0u);
  sel.channel_means.assign(K, 0.0);
  sel.channel_variances.assign(K, 0.0);
  sel.channel_moments.assign(K, 0.0);

  if (M > 0) {
    for (size_t m = 0; m < M; ++m) {
      const float* row = X + m * K;
      for (size_t j = 0; j < K; ++j) {
        const double x = static_cast<double>(row[j]);
        sel.channel_means[j] += x;
        sel.channel_moments[j] += x * x;
      }
    }
    const double inv_m = 1.0 / static_cast<double>(M);
    for (size_t j = 0; j < K; ++j) {
      sel.channel_means[j] *= inv_m;
      sel.channel_moments[j] *= inv_m;
      const double mu = sel.channel_means[j];
      sel.channel_variances[j] = std::max(0.0, sel.channel_moments[j] - mu * mu);
    }
  }

  std::vector<uint32_t> order(K);
  std::iota(order.begin(), order.end(), 0u);
  const auto& metric = use_second_moment ? sel.channel_moments : sel.channel_variances;
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    return metric[a] > metric[b];
  });

  sel.hot_channels.assign(order.begin(), order.begin() + static_cast<ptrdiff_t>(s));
  std::sort(sel.hot_channels.begin(), sel.hot_channels.end());
  for (uint32_t j : sel.hot_channels) sel.is_hot_mask[j] = 1u;

  if (s > 0 && s < K) {
    std::vector<double> sorted_v = sel.channel_variances;
    std::sort(sorted_v.begin(), sorted_v.end(), std::greater<double>());
    double max_mu_sq = 0.0;
    for (double mu : sel.channel_means) {
      if (mu * mu > max_mu_sq) max_mu_sq = mu * mu;
    }
    sel.corollary1_mean_gap_holds = (max_mu_sq < (sorted_v[s - 1] - sorted_v[s]));
  } else {
    sel.corollary1_mean_gap_holds = true;
  }

  constexpr double kSqrtB = 4.0;
  constexpr double kCA = 17.0 / 96.0;
  constexpr double kCW = 17.0 / 96.0;
  const double root_c = kSqrtB * kCW + kSqrtB * kCA * (1.0 + kSqrtB * kCW);
  sel.constant_C = root_c * root_c;  // (1105/576)^2 ~= 3.680269

  for (size_t j = 0; j < K; ++j) {
    sel.total_second_moment_sum += sel.channel_moments[j];
    if (!sel.is_hot_mask[j]) sel.residual_second_moment_sum += sel.channel_moments[j];
  }
  sel.error_upper_bound_coeff = sel.constant_C * sel.residual_second_moment_sum;
  return sel;
}

struct SpliceGemmOutput {
  std::vector<float> Y;         // [M, N]
  bool used_decode_path = true; // M <= 32 low-latency decode vs M > 32 prefill
  float alpha_x = 1.0f;
  float alpha_w = 1.0f;
};

// Exact SpliceGEMM reference (arXiv:2611.04887 Eq. 5, §5.1):
//   1. Deduplicate & bounds-check protected channels S; mask S -> 0 in X and W
//      before block-16 scale computation (eliminating outlier scale inflation on
//      neighboring channels in the same 16-element block).
//   2. Quantize masked X_bulk and W_bulk to NVFP4 (E2M1, block-16 UE4M3).
//   3. Extract compact unscaled BF16 side operands X_hot [M, |S|] and offline
//      W_hot [N, |S|], decoupled from dynamic per-batch alpha_x (no 1/alpha overflow).
//   4. Compute Y = alpha_bulk * (X_bulk_q @ W_bulk_q^T) + X_hot_bf16 @ W_hot_bf16^T.
inline SpliceGemmOutput splice_gemm(
    const float* X,
    const float* W,
    size_t M,
    size_t N,
    size_t K,
    const std::vector<uint32_t>& hot_channels,
    bool per_row_act_scale = false) {
  std::vector<uint8_t> is_hot(K, 0u);
  std::vector<uint32_t> clean_hot;
  clean_hot.reserve(std::min(hot_channels.size(), K));
  for (uint32_t j : hot_channels) {
    if (j < K && !is_hot[j]) {
      is_hot[j] = 1u;
      clean_hot.push_back(j);
    }
  }
  std::sort(clean_hot.begin(), clean_hot.end());
  const size_t S = clean_hot.size();

  std::vector<float> X_bulk(M * K, 0.0f);
  std::vector<float> W_bulk(N * K, 0.0f);
  std::vector<float> X_hot_bf16(M * S, 0.0f);
  std::vector<float> W_hot_bf16(N * S, 0.0f);

  for (size_t m = 0; m < M; ++m) {
    for (size_t j = 0; j < K; ++j) {
      if (!is_hot[j]) X_bulk[m * K + j] = X[m * K + j];
    }
    for (size_t idx = 0; idx < S; ++idx) {
      X_hot_bf16[m * S + idx] = round_bf16(X[m * K + clean_hot[idx]]);
    }
  }
  for (size_t n = 0; n < N; ++n) {
    for (size_t j = 0; j < K; ++j) {
      if (!is_hot[j]) W_bulk[n * K + j] = W[n * K + j];
    }
    for (size_t idx = 0; idx < S; ++idx) {
      W_hot_bf16[n * S + idx] = round_bf16(W[n * K + clean_hot[idx]]);
    }
  }

  const NVFP4Tensor X_q = quantize_nvfp4(X_bulk.data(), M, K, NVFP4QuantMode::StandardE2M1, per_row_act_scale);
  const NVFP4Tensor W_q = quantize_nvfp4(W_bulk.data(), N, K, NVFP4QuantMode::StandardE2M1, false);

  SpliceGemmOutput out;
  out.used_decode_path = (M <= 32);
  out.alpha_x = X_q.global_scale;
  out.alpha_w = W_q.global_scale;
  out.Y = nvfp4_gemm_nt(X_q, W_q);

  for (size_t m = 0; m < M; ++m) {
    const float* xs = X_hot_bf16.data() + m * S;
    for (size_t n = 0; n < N; ++n) {
      const float* ws = W_hot_bf16.data() + n * S;
      float corr = 0.0f;
      for (size_t idx = 0; idx < S; ++idx) {
        corr += xs[idx] * ws[idx];
      }
      out.Y[m * N + n] += corr;
    }
  }
  return out;
}

// ============================================================================
// 3. ResServe (arXiv:2611.08713): Dual-Pass FP4 Residue Compensation
// ============================================================================

struct ResServeConfig {
  size_t m_ext_max_rows = 64;          // M <= m_ext_max_rows uses full-residue M-Ext decode
  float prefill_rho = 0.25f;           // Selective prefill ratio in {0.0, 0.125, 0.25, 0.5, 1.0}
  bool share_base_tensor_scale = true; // Residue shares base tensor scale alpha
};

// Block-local 8-channel selective prefill mask (ResServe §5.3 & Appendix B.1 Eq. 7)
struct ResServePrefillPlan {
  size_t K = 0;
  size_t k_per_group8 = 0;             // 8 * rho in {0, 1, 2, 4, 8}
  size_t K_selected = 0;               // K * rho
  std::vector<uint8_t> group8_masks;   // 1 byte per 8-channel group, popcount == k_per_group8
  std::vector<uint32_t> selected_cols; // ordered selected channel indices S
};

inline ResServePrefillPlan calibrate_resserve_prefill_plan(
    const float* X_calib, size_t M_calib, size_t K, float rho) {
  if (K % 8 != 0) {
    throw std::invalid_argument("calibrate_resserve_prefill_plan: K must be multiple of 8");
  }
  if (std::isnan(rho) || rho < 0.0f || rho > 1.0f) {
    throw std::invalid_argument("calibrate_resserve_prefill_plan: rho must be in [0, 1]");
  }
  const size_t k_per_g = static_cast<size_t>(std::llround(rho * 8.0f));
  const bool valid_k = (k_per_g == 0u || k_per_g == 1u || k_per_g == 2u ||
                        k_per_g == 4u || k_per_g == 8u);
  if (!valid_k || std::fabs(rho * 8.0f - static_cast<float>(k_per_g)) > 1e-4f) {
    throw std::invalid_argument(
        "calibrate_resserve_prefill_plan: k_per_g must be in {0, 1, 2, 4, 8}");
  }
  ResServePrefillPlan plan;
  plan.K = K;
  plan.k_per_group8 = k_per_g;
  const size_t num_groups = K / 8;
  plan.group8_masks.assign(num_groups, 0u);
  plan.K_selected = num_groups * k_per_g;
  plan.selected_cols.reserve(plan.K_selected);

  std::vector<double> mean_abs(K, 0.0);
  if (M_calib > 0) {
    for (size_t m = 0; m < M_calib; ++m) {
      const float* row = X_calib + m * K;
      for (size_t j = 0; j < K; ++j) {
        mean_abs[j] += std::fabs(static_cast<double>(row[j]));
      }
    }
    const double inv_m = 1.0 / static_cast<double>(M_calib);
    for (double& v : mean_abs) v *= inv_m;
  }

  for (size_t g = 0; g < num_groups; ++g) {
    std::array<uint8_t, 8> ord = {0, 1, 2, 3, 4, 5, 6, 7};
    std::stable_sort(ord.begin(), ord.end(), [&](uint8_t a, uint8_t b) {
      return mean_abs[g * 8 + a] > mean_abs[g * 8 + b];
    });
    uint8_t mask = 0u;
    for (size_t i = 0; i < k_per_g; ++i) {
      mask |= static_cast<uint8_t>(1u << ord[i]);
    }
    plan.group8_masks[g] = mask;
    for (uint8_t bit = 0; bit < 8; ++bit) {
      if (mask & (1u << bit)) {
        plan.selected_cols.push_back(static_cast<uint32_t>(g * 8 + bit));
      }
    }
  }
  return plan;
}

struct ResServeQuantizedPair {
  NVFP4Tensor base;     // Q_1(X)
  NVFP4Tensor residue;  // Q_2(X - Q_1(X)) (full K for M-Ext, or K_selected for K-Ext)
};

inline ResServeQuantizedPair resserve_quantize_base_and_residue(
    const float* X,
    size_t M,
    size_t K,
    const ResServePrefillPlan* selective_plan = nullptr,
    bool share_base_tensor_scale = true) {
  ResServeQuantizedPair pair;
  pair.base = quantize_nvfp4(X, M, K, NVFP4QuantMode::StandardE2M1, false);
  const std::vector<float> X_hat = dequantize_nvfp4(pair.base);

  if (selective_plan == nullptr || selective_plan->k_per_group8 == 8) {
    std::vector<float> R(M * K, 0.0f);
    for (size_t i = 0; i < M * K; ++i) {
      R[i] = X[i] - X_hat[i];
    }
    const float res_alpha = share_base_tensor_scale ? pair.base.global_scale : 0.0f;
    pair.residue = quantize_nvfp4(R.data(), M, K, NVFP4QuantMode::StandardE2M1, false, res_alpha);
  } else {
    const size_t Ks = selective_plan->K_selected;
    std::vector<float> R_sel(M * Ks, 0.0f);
    for (size_t m = 0; m < M; ++m) {
      for (size_t idx = 0; idx < Ks; ++idx) {
        const uint32_t col = selective_plan->selected_cols[idx];
        R_sel[m * Ks + idx] = X[m * K + col] - X_hat[m * K + col];
      }
    }
    const float res_alpha = share_base_tensor_scale ? pair.base.global_scale : 0.0f;
    pair.residue = quantize_nvfp4(R_sel.data(), M, Ks, NVFP4QuantMode::StandardE2M1, false, res_alpha);
  }
  return pair;
}

struct ResServeLinearOutput {
  std::vector<float> Y;      // [M, N]
  bool used_m_ext = true;    // true = M-Ext full decode Fold, false = selective K-Ext prefill
  size_t k_eff = 0;
};

inline ResServeLinearOutput resserve_linear_forward(
    const float* X,
    const float* W,
    size_t M,
    size_t N,
    size_t K,
    const ResServeConfig& cfg = {},
    const ResServePrefillPlan* prefill_plan = nullptr) {
  ResServeLinearOutput out;
  const NVFP4Tensor W_base = quantize_nvfp4(W, N, K, NVFP4QuantMode::StandardE2M1, false);

  if (M <= cfg.m_ext_max_rows) {
    out.used_m_ext = true;
    out.k_eff = K;
    const ResServeQuantizedPair xr =
        resserve_quantize_base_and_residue(X, M, K, nullptr, cfg.share_base_tensor_scale);
    const std::vector<float> y_base = nvfp4_gemm_nt(xr.base, W_base);
    const std::vector<float> y_res = nvfp4_gemm_nt(xr.residue, W_base);
    out.Y.resize(M * N, 0.0f);
    for (size_t i = 0; i < M * N; ++i) {
      out.Y[i] = y_base[i] + y_res[i];
    }
    return out;
  }

  out.used_m_ext = false;
  ResServePrefillPlan local_plan;
  const ResServePrefillPlan* plan = prefill_plan;
  if (!plan) {
    local_plan = calibrate_resserve_prefill_plan(X, M, K, cfg.prefill_rho);
    plan = &local_plan;
  }
  out.k_eff = K + plan->K_selected;
  if (plan->K_selected == 0) {
    const NVFP4Tensor X_q = quantize_nvfp4(X, M, K, NVFP4QuantMode::StandardE2M1, false);
    out.Y = nvfp4_gemm_nt(X_q, W_base);
    return out;
  }

  const ResServeQuantizedPair xr =
      resserve_quantize_base_and_residue(X, M, K, plan, cfg.share_base_tensor_scale);
  std::vector<float> W_sel_fp32(N * plan->K_selected, 0.0f);
  for (size_t n = 0; n < N; ++n) {
    for (size_t idx = 0; idx < plan->K_selected; ++idx) {
      W_sel_fp32[n * plan->K_selected + idx] = W[n * K + plan->selected_cols[idx]];
    }
  }
  const NVFP4Tensor W_sel_q = quantize_nvfp4(
      W_sel_fp32.data(), N, plan->K_selected, NVFP4QuantMode::StandardE2M1, false,
      W_base.global_scale);

  const std::vector<float> y_base = nvfp4_gemm_nt(xr.base, W_base);
  const std::vector<float> y_res = nvfp4_gemm_nt(xr.residue, W_sel_q);
  out.Y.resize(M * N, 0.0f);
  for (size_t i = 0; i < M * N; ++i) {
    out.Y[i] = y_base[i] + y_res[i];
  }
  return out;
}

// Exact ResServe Decode Attention (ResAttn, Eq. 3):
// Q in [H_q, D], K_cache in [L, D], V_cache in [L, D] -> O in [H_q, D]
inline std::vector<float> resserve_resattn_decode(
    const float* Q,
    const NVFP4Tensor& K_nvfp4,
    const NVFP4Tensor& V_nvfp4,
    size_t H_q,
    size_t L,
    size_t D,
    bool enable_residue = true) {
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
  const ResServeQuantizedPair qr = resserve_quantize_base_and_residue(Q, H_q, D, nullptr, true);
  std::vector<float> scores = nvfp4_gemm_nt(qr.base, K_nvfp4);
  if (enable_residue) {
    const std::vector<float> res_scores = nvfp4_gemm_nt(qr.residue, K_nvfp4);
    for (size_t i = 0; i < H_q * L; ++i) {
      scores[i] += res_scores[i];
    }
  }
  const std::vector<float> V_deq = dequantize_nvfp4(V_nvfp4);
  std::vector<float> O(H_q * D, 0.0f);
  std::vector<float> probs(L, 0.0f);

  for (size_t h = 0; h < H_q; ++h) {
    float max_s = -std::numeric_limits<float>::infinity();
    for (size_t l = 0; l < L; ++l) {
      scores[h * L + l] *= inv_sqrt_d;
      if (scores[h * L + l] > max_s) max_s = scores[h * L + l];
    }
    float sum_e = 0.0f;
    for (size_t l = 0; l < L; ++l) {
      probs[l] = std::exp(scores[h * L + l] - max_s);
      sum_e += probs[l];
    }
    const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    for (size_t l = 0; l < L; ++l) {
      const float p = probs[l] * inv_sum;
      const float* vl = V_deq.data() + l * D;
      for (size_t d = 0; d < D; ++d) {
        O[h * D + d] += p * vl[d];
      }
    }
  }
  return O;
}

// ============================================================================
// 4. FlipQuant (arXiv:2611.18769): Per-(r x 64) Tile E2M1/E0M3 Format Map
// ============================================================================

struct FlipQuantConfig {
  size_t tile_r = 16;          // sm_120a/sm_121a default 16x64 (also supports 8 or 256)
  size_t tile_k = 64;          // Blackwell block-scaled MMA K width = 64 (4 x 16-blocks)
  size_t top_k_buckets = 1000; // Top-1000 teacher tokens + 1 tail bucket
  size_t epochs = 10;          // Shuffled calibration epochs
  size_t batch_size = 8;       // Mini-batch size per Adam STE step
  uint32_t seed = 0;           // Deterministic batch shuffle seed
  float lr = 0.02f;            // Adam learning rate
  float beta1 = 0.9f;
  float beta2 = 0.999f;
  float eps = 1e-12f;
  float theta_init = -1.0f;    // All-E2M1 (FourOverSix) initial map
  bool ste_duty_settle = true; // Duty-cycle tie-breaking strictly within |theta_u| <= 2 * lr
};

struct BucketedKLResult {
  double mean_kl = 0.0;
  std::vector<float> d_student_logits;  // [M, V], averaged over M tokens
};

inline BucketedKLResult compute_bucketed_kl_and_grad(
    const float* teacher_logits,
    const float* student_logits,
    size_t M,
    size_t V,
    size_t top_k_buckets = 1000) {
  BucketedKLResult res;
  res.d_student_logits.assign(M * V, 0.0f);
  if (M == 0 || V == 0) return res;

  const size_t K_top = std::min(top_k_buckets, V);
  std::vector<double> p(V), q(V);
  std::vector<uint32_t> ord(V);
  std::vector<uint8_t> is_top(V, 0u);
  double total_kl = 0.0;
  const double inv_m = 1.0 / static_cast<double>(M);

  for (size_t m = 0; m < M; ++m) {
    const float* zt = teacher_logits + m * V;
    const float* zs = student_logits + m * V;
    float max_t = -std::numeric_limits<float>::infinity();
    float max_s = -std::numeric_limits<float>::infinity();
    for (size_t j = 0; j < V; ++j) {
      if (zt[j] > max_t) max_t = zt[j];
      if (zs[j] > max_s) max_s = zs[j];
    }
    double sum_t = 0.0, sum_s = 0.0;
    for (size_t j = 0; j < V; ++j) {
      p[j] = std::exp(static_cast<double>(zt[j] - max_t));
      q[j] = std::exp(static_cast<double>(zs[j] - max_s));
      sum_t += p[j];
      sum_s += q[j];
    }
    for (size_t j = 0; j < V; ++j) {
      p[j] /= sum_t;
      q[j] /= sum_s;
    }

    std::iota(ord.begin(), ord.end(), 0u);
    if (K_top < V) {
      std::partial_sort(ord.begin(), ord.begin() + static_cast<ptrdiff_t>(K_top), ord.end(),
                        [&](uint32_t a, uint32_t b) { return zt[a] > zt[b]; });
    }
    std::fill(is_top.begin(), is_top.end(), 0u);

    const double log_z_s = static_cast<double>(max_s) + std::log(sum_s);
    double kl = 0.0;
    for (size_t i = 0; i < K_top; ++i) {
      const uint32_t j = ord[i];
      is_top[j] = 1u;
      if (p[j] > 1e-300) {
        const double log_qj = static_cast<double>(zs[j]) - log_z_s;
        kl += p[j] * (std::log(p[j]) - log_qj);
      }
    }

    double p_tail = 0.0;
    double q_tail = 0.0;
    double max_tail_s = -std::numeric_limits<double>::infinity();
    double sum_tail_exp = 0.0;
    if (K_top < V) {
      for (size_t j = 0; j < V; ++j) {
        if (!is_top[j]) {
          p_tail += p[j];
          q_tail += q[j];
          const double z = static_cast<double>(zs[j]);
          if (z > max_tail_s) max_tail_s = z;
        }
      }
      for (size_t j = 0; j < V; ++j) {
        if (!is_top[j]) {
          sum_tail_exp += std::exp(static_cast<double>(zs[j]) - max_tail_s);
        }
      }
      const double lse_tail = max_tail_s + std::log(sum_tail_exp);
      const double log_q_tail = lse_tail - log_z_s;
      if (p_tail > 1e-300) {
        kl += p_tail * (std::log(p_tail) - log_q_tail);
      }
    }
    total_kl += kl;

    const double inv_sum_tail = (sum_tail_exp > 0.0) ? (1.0 / sum_tail_exp) : 0.0;
    float* g_out = res.d_student_logits.data() + m * V;
    for (size_t j = 0; j < V; ++j) {
      if (is_top[j]) {
        g_out[j] = static_cast<float>((q[j] - p[j]) * inv_m);
      } else {
        const double q_cond =
            (q_tail > 1e-300) ? (q[j] / q_tail)
                              : (std::exp(static_cast<double>(zs[j]) - max_tail_s) * inv_sum_tail);
        g_out[j] = static_cast<float>((q[j] - p_tail * q_cond) * inv_m);
      }
    }
  }

  res.mean_kl = total_kl * inv_m;
  return res;
}

struct FlipQuantMapResult {
  size_t N = 0;
  size_t K = 0;
  size_t tile_r = 16;
  size_t tile_k = 64;
  size_t num_row_tiles = 0;
  size_t num_k_tiles = 0;
  std::vector<uint8_t> flip_map;
  std::vector<float> theta;
  NVFP4Tensor packed_weight;
  std::vector<uint32_t> tile_bitmap;
  double initial_loss = 0.0;
  double final_loss = 0.0;
  double flipped_fraction = 0.0;
};

inline NVFP4Tensor pack_flipquant_weight(
    const NVFP4Tensor& W0_e2m1,
    const NVFP4Tensor& W1_e0m3,
    const std::vector<uint8_t>& flip_map,
    size_t tile_r = 16,
    size_t tile_k = 64) {
  if (W0_e2m1.rows != W1_e0m3.rows || W0_e2m1.cols != W1_e0m3.cols ||
      W0_e2m1.blocks_per_row != W1_e0m3.blocks_per_row) {
    throw std::invalid_argument("pack_flipquant_weight: candidate shape mismatch");
  }
  const size_t N = W0_e2m1.rows;
  const size_t K = W0_e2m1.cols;
  if (K % tile_k != 0 || tile_k % kNVFP4BlockSize != 0) {
    throw std::invalid_argument("pack_flipquant_weight: K must be multiple of tile_k (64)");
  }
  const size_t num_k_tiles = K / tile_k;
  const size_t blocks_per_ktile = tile_k / kNVFP4BlockSize;

  NVFP4Tensor out = W0_e2m1;
  for (size_t n = 0; n < N; ++n) {
    const size_t rt = n / tile_r;
    for (size_t kt = 0; kt < num_k_tiles; ++kt) {
      const bool use_e0m3 = (flip_map[rt * num_k_tiles + kt] != 0u);
      const NVFP4Tensor& src = use_e0m3 ? W1_e0m3 : W0_e2m1;
      const FP4Format fmt = use_e0m3 ? FP4Format::E0M3 : FP4Format::E2M1;
      for (size_t b_off = 0; b_off < blocks_per_ktile; ++b_off) {
        const size_t b = kt * blocks_per_ktile + b_off;
        const uint8_t raw_sf = src.block_scales[n * out.blocks_per_row + b];
        out.block_scales[n * out.blocks_per_row + b] = ue4m3_set_format_tag(raw_sf, fmt);
        const size_t byte_off = n * (out.padded_cols / 2) + b * 8;
        std::memcpy(out.packed_codes.data() + byte_off,
                    src.packed_codes.data() + byte_off, 8);
      }
    }
  }
  return out;
}

inline std::vector<uint32_t> build_tile_bitmap(const std::vector<uint8_t>& flip_map) {
  const size_t words = (flip_map.size() + 31) / 32;
  std::vector<uint32_t> bm(words, 0u);
  for (size_t i = 0; i < flip_map.size(); ++i) {
    if (flip_map[i]) bm[i >> 5] |= (1u << (i & 31u));
  }
  return bm;
}

inline std::vector<float> compute_flipquant_tile_gradients(
    const float* G_Y,
    const float* X_tilde,
    const float* Delta,
    size_t M,
    size_t N,
    size_t K,
    size_t tile_r = 16,
    size_t tile_k = 64) {
  const size_t num_row_tiles = (N + tile_r - 1) / tile_r;
  const size_t num_k_tiles = K / tile_k;
  std::vector<float> g_tiles(num_row_tiles * num_k_tiles, 0.0f);

  for (size_t n = 0; n < N; ++n) {
    const size_t rt = n / tile_r;
    const float* d_row = Delta + n * K;
    for (size_t kt = 0; kt < num_k_tiles; ++kt) {
      double acc = 0.0;
      const size_t k0 = kt * tile_k;
      for (size_t m = 0; m < M; ++m) {
        const double g_mn = static_cast<double>(G_Y[m * N + n]);
        if (g_mn == 0.0) continue;
        const float* xm = X_tilde + m * K + k0;
        double inner = 0.0;
        for (size_t dk = 0; dk < tile_k; ++dk) {
          inner += static_cast<double>(xm[dk]) * static_cast<double>(d_row[k0 + dk]);
        }
        acc += g_mn * inner;
      }
      g_tiles[rt * num_k_tiles + kt] += static_cast<float>(acc);
    }
  }
  return g_tiles;
}

inline FlipQuantMapResult optimize_flipquant_map(
    const float* W,
    const float* X_calib,
    size_t M,
    size_t N,
    size_t K,
    const FlipQuantConfig& cfg = {},
    bool use_bucketed_kl = true) {
  if (K % cfg.tile_k != 0) {
    throw std::invalid_argument("optimize_flipquant_map: K must be multiple of tile_k (64)");
  }

  const float alpha_w = compute_nvfp4_tensor_scale(W, N * K);
  const NVFP4Tensor W0_q = quantize_nvfp4(
      W, N, K, NVFP4QuantMode::FourOverSix, false, alpha_w, true);
  const NVFP4Tensor W1_q = quantize_nvfp4(
      W, N, K, NVFP4QuantMode::UniformE0M3, false, alpha_w, true);
  const std::vector<float> W0 = dequantize_nvfp4(W0_q);
  const std::vector<float> W1 = dequantize_nvfp4(W1_q);

  std::vector<float> Delta(N * K, 0.0f);
  for (size_t i = 0; i < N * K; ++i) Delta[i] = W1[i] - W0[i];

  const NVFP4Tensor X_q = quantize_nvfp4(
      X_calib, M, K, NVFP4QuantMode::FourOverSix, true, 0.0f, true);
  const std::vector<float> X_tilde = dequantize_nvfp4(X_q);

  const std::vector<float> Y_teacher = gemm_fp32_nt(X_calib, W, M, N, K);

  const size_t num_row_tiles = (N + cfg.tile_r - 1) / cfg.tile_r;
  const size_t num_k_tiles = K / cfg.tile_k;
  const size_t num_tiles = num_row_tiles * num_k_tiles;

  FlipQuantMapResult res;
  res.N = N;
  res.K = K;
  res.tile_r = cfg.tile_r;
  res.tile_k = cfg.tile_k;
  res.num_row_tiles = num_row_tiles;
  res.num_k_tiles = num_k_tiles;
  res.flip_map.assign(num_tiles, 0u);
  res.theta.assign(num_tiles, cfg.theta_init);

  std::vector<float> W_eff(W0);
  std::vector<double> m_adam(num_tiles, 0.0);
  std::vector<double> v_adam(num_tiles, 0.0);

  auto eval_loss_and_grad = [&](const float* y_t, const float* y_c, size_t bm,
                                std::vector<float>& g_out) -> double {
    if (use_bucketed_kl) {
      const BucketedKLResult kl =
          compute_bucketed_kl_and_grad(y_t, y_c, bm, N, cfg.top_k_buckets);
      g_out = kl.d_student_logits;
      return kl.mean_kl;
    }
    g_out.resize(bm * N);
    double mse = 0.0;
    const double scale = 2.0 / static_cast<double>(bm * N);
    for (size_t i = 0; i < bm * N; ++i) {
      const double diff = static_cast<double>(y_c[i] - y_t[i]);
      mse += diff * diff;
      g_out[i] = static_cast<float>(scale * diff);
    }
    return mse / static_cast<double>(bm * N);
  };

  auto rebuild_w_eff = [&]() {
    for (size_t n = 0; n < N; ++n) {
      const size_t rt = n / cfg.tile_r;
      for (size_t kt = 0; kt < num_k_tiles; ++kt) {
        const bool flipped = (res.flip_map[rt * num_k_tiles + kt] != 0u);
        const size_t k0 = kt * cfg.tile_k;
        const float* src = (flipped ? W1.data() : W0.data()) + n * K + k0;
        std::memcpy(W_eff.data() + n * K + k0, src, cfg.tile_k * sizeof(float));
      }
    }
  };

  std::vector<float> G_tmp;
  {
    const std::vector<float> Y_init = gemm_fp32_nt(X_tilde.data(), W0.data(), M, N, K);
    res.initial_loss = eval_loss_and_grad(Y_teacher.data(), Y_init.data(), M, G_tmp);
  }

  const size_t bs = std::max<size_t>(1, std::min(cfg.batch_size, M));
  std::vector<size_t> row_order(M);
  std::iota(row_order.begin(), row_order.end(), 0);
  uint64_t lcg = static_cast<uint64_t>(cfg.seed) + 0x9E3779B97F4A7C15ull;
  auto next_rand = [&]() -> uint64_t {
    lcg = lcg * 6364136223846793005ull + 1442695040888963407ull;
    return lcg >> 32;
  };

  std::vector<float> X_batch, Y_t_batch, G_Y_batch;
  std::vector<uint8_t> has_crossed(num_tiles, 0u);
  std::vector<size_t> post_cross_steps(num_tiles, 0);
  std::vector<size_t> post_cross_hits(num_tiles, 0);
  double beta1_pow = 1.0;
  double beta2_pow = 1.0;

  for (size_t ep = 0; ep < cfg.epochs; ++ep) {
    for (size_t i = M; i > 1; --i) {
      const size_t j = static_cast<size_t>(next_rand() % i);
      std::swap(row_order[i - 1], row_order[j]);
    }
    for (size_t b0 = 0; b0 < M; b0 += bs) {
      const size_t bm = std::min(bs, M - b0);
      X_batch.resize(bm * K);
      Y_t_batch.resize(bm * N);
      for (size_t bi = 0; bi < bm; ++bi) {
        const size_t r = row_order[b0 + bi];
        std::memcpy(X_batch.data() + bi * K, X_tilde.data() + r * K, K * sizeof(float));
        std::memcpy(Y_t_batch.data() + bi * N, Y_teacher.data() + r * N, N * sizeof(float));
      }

      for (size_t u = 0; u < num_tiles; ++u) {
        res.flip_map[u] = (res.theta[u] > 0.0f) ? 1u : 0u;
        if (res.flip_map[u]) has_crossed[u] = 1u;
        if (has_crossed[u]) {
          ++post_cross_steps[u];
          if (res.flip_map[u]) ++post_cross_hits[u];
        }
      }
      rebuild_w_eff();
      const std::vector<float> Y_cur = gemm_fp32_nt(X_batch.data(), W_eff.data(), bm, N, K);
      (void)eval_loss_and_grad(Y_t_batch.data(), Y_cur.data(), bm, G_Y_batch);

      const std::vector<float> g_tiles = compute_flipquant_tile_gradients(
          G_Y_batch.data(), X_batch.data(), Delta.data(), bm, N, K, cfg.tile_r, cfg.tile_k);

      beta1_pow *= static_cast<double>(cfg.beta1);
      beta2_pow *= static_cast<double>(cfg.beta2);
      const double bc1 = 1.0 - beta1_pow;
      const double bc2 = 1.0 - beta2_pow;
      for (size_t u = 0; u < num_tiles; ++u) {
        const double g = static_cast<double>(g_tiles[u]);
        m_adam[u] = cfg.beta1 * m_adam[u] + (1.0 - cfg.beta1) * g;
        v_adam[u] = cfg.beta2 * v_adam[u] + (1.0 - cfg.beta2) * g * g;
        const double m_hat = m_adam[u] / bc1;
        const double v_hat = v_adam[u] / bc2;
        res.theta[u] -= static_cast<float>(cfg.lr * m_hat / (std::sqrt(v_hat) + cfg.eps));
      }
    }
  }

  const float chatter_band = 2.0f * cfg.lr;
  size_t flipped_cnt = 0;
  for (size_t u = 0; u < num_tiles; ++u) {
    if (has_crossed[u]) {
      ++post_cross_steps[u];
      if (res.theta[u] > 0.0f) ++post_cross_hits[u];
    }
    if (cfg.ste_duty_settle && has_crossed[u] && post_cross_steps[u] > 0 &&
        std::fabs(res.theta[u]) <= chatter_band) {
      res.flip_map[u] = (post_cross_hits[u] * 2 > post_cross_steps[u]) ? 1u : 0u;
    } else {
      res.flip_map[u] = (res.theta[u] > 0.0f) ? 1u : 0u;
    }
    if (res.flip_map[u]) ++flipped_cnt;
  }
  rebuild_w_eff();
  const std::vector<float> Y_final = gemm_fp32_nt(X_tilde.data(), W_eff.data(), M, N, K);
  res.final_loss = eval_loss_and_grad(Y_teacher.data(), Y_final.data(), M, G_tmp);
  res.flipped_fraction =
      (num_tiles > 0) ? (static_cast<double>(flipped_cnt) / static_cast<double>(num_tiles)) : 0.0;
  res.packed_weight = pack_flipquant_weight(W0_q, W1_q, res.flip_map, cfg.tile_r, cfg.tile_k);
  res.tile_bitmap = build_tile_bitmap(res.flip_map);
  return res;
}

inline size_t flipquant_verify_identity_readback(
    const NVFP4Tensor& packed_w,
    const std::vector<uint8_t>& expected_flip_map,
    size_t tile_r = 16,
    size_t tile_k = 64,
    float tol = 1e-6f) {
  const size_t N = packed_w.rows;
  const size_t K = packed_w.cols;
  const size_t num_k_tiles = K / tile_k;
  const size_t blocks_per_ktile = tile_k / kNVFP4BlockSize;

  size_t mismatches = 0;
  for (size_t n = 0; n < N; ++n) {
    const size_t rt = n / tile_r;
    for (size_t kt = 0; kt < num_k_tiles; ++kt) {
      const FP4Format expected_fmt =
          expected_flip_map[rt * num_k_tiles + kt] ? FP4Format::E0M3 : FP4Format::E2M1;
      for (size_t bo = 0; bo < blocks_per_ktile; ++bo) {
        const uint8_t sf = packed_w.get_block_scale_byte(n, kt * blocks_per_ktile + bo);
        if (ue4m3_format_tag(sf) != expected_fmt) ++mismatches;
      }
    }
  }

  std::vector<float> eye(K * K, 0.0f);
  for (size_t k = 0; k < K; ++k) eye[k * K + k] = 1.0f;
  const NVFP4Tensor I_q = quantize_nvfp4(
      eye.data(), K, K, NVFP4QuantMode::StandardE2M1, false, 1.0f / kE2M1Max);
  const std::vector<float> readback = nvfp4_gemm_nt(I_q, packed_w);  // [K, N] = W^T
  const std::vector<float> expected = dequantize_nvfp4(packed_w);   // [N, K] = W
  for (size_t n = 0; n < N; ++n) {
    for (size_t k = 0; k < K; ++k) {
      if (std::fabs(readback[k * N + n] - expected[n * K + k]) > tol) {
        ++mismatches;
      }
    }
  }
  return mismatches;
}

}  // namespace nvfp4
}  // namespace neutr
