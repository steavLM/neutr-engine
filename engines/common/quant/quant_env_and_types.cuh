// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Exact raw-GGML block dequantizers and template-specialized sm_80 GEMV / sparse MoE kernels.
// Supports every GGML type in Qwen3.8-Flash-Next UD-IQ4_XS (and standard K-quants):
//   F32(0), F16(1), Q4_0(2), Q5_0(6), Q8_0(8), Q4_K(12), Q5_K(13), Q6_K(14),
//   IQ3_XXS(18), IQ4_NL(20), IQ2_S(22), IQ4_XS(23), BF16(30), Q2_0(42).
// Exact raw GGUF bytes are used in-place (zero repack overhead; bit-identical across
// full_vram_experts and strata_tiered_cache!).
// Included in order by engines/common/ggml_quant_kernels.cuh.
#pragma once

#include <atomic>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../strata_gpu_compat.cuh"

#ifdef STRATA_CUDA_ONLY
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#include <cuda_fp4.h>
#endif
#include <cuda_runtime.h>
#endif

#include "../ggml_iq_tables.h"
#include "../neutr_splines.cuh"
#include "../strata_p6_format.h"
#if defined(STRATA_W3_KERNELS_HEADER)
#include STRATA_W3_KERNELS_HEADER
#elif __has_include("strata_w3_kernels.cuh")
// Legacy fallback when compiling qwen_device_tu.cu without -DSTRATA_W3_KERNELS_HEADER.
// Pure-common builds without -Iengines/qwen skip this include cleanly.
#include "strata_w3_kernels.cuh"
#endif

namespace strata {

enum GgmlType : int32_t {
  GGML_F32     = 0,
  GGML_F16     = 1,
  GGML_Q4_0    = 2,
  GGML_Q5_0    = 6,
  GGML_Q8_0    = 8,
  GGML_Q4_K    = 12,
  GGML_Q5_K    = 13,
  GGML_Q6_K    = 14,
  GGML_IQ3_XXS = 18,
  GGML_IQ4_NL  = 20,
  GGML_IQ3_S   = 21,
  GGML_IQ2_S   = 22,
  GGML_IQ4_XS  = 23,
  GGML_BF16    = 30,
  GGML_NVFP4   = 40,  // Packed E2M1[cols/2] + F8_E4M3[cols/16] + pad4 + F32 scale_2 + pad16
  GGML_Q2_0    = 42,
  GGML_Q8_P    = 45,  // Internal 16B-aligned planar Q8 (int8[cols] + fp16[cols/32] + pad16) for CUDA HC weights
  GGML_Q3_32   = 46,  // Internal 16B-aligned 3-bit Lloyd-Max bitplane block-32 (3.30 bpw @ 2560, 1.38x < NVFP4)
  GGML_Q2_16   = 47,  // Internal 16B-aligned 2-bit Lloyd-Max bitplane block-16 (2.55 bpw @ 2560, 1.78x < NVFP4)
  GGML_I4_H    = 48,  // Internal 16B-aligned QuaRot Hadamard INT4 (blk=256/128, 4.10 bpw < NVFP4, 100.9 TOPS RDNA3.5 iu4 WMMA!)
  GGML_Q3_H    = 49,  // Internal 16B-aligned QuaRot Hadamard 3-bit Mid-Riser (128-wt=48B, 3.05 bpw -> iu4 WMMA & fdot2!)
  GGML_Q2_H    = 50,  // Internal 16B-aligned QuaRot Hadamard 2-bit Mid-Riser (128-wt=32B, 2.05 bpw -> iu4 WMMA & fdot2!)
  GGML_W3      = 51,  // Wave V14: Blackwell sm_121a MMA-fragment 3-bit QAD/GPTQ bit-plane (P=3, 3.25+32/K bpw, m16n8k32.e4m3)
  GGML_W2      = 52,  // Wave V14: Blackwell sm_121a MMA-fragment 2-bit bit-plane (P=2, 2.25+32/K bpw, 98K draft shortlist)
  GGML_W3_MTP  = 53,  // Wave V14: Blackwell sm_121a MMA-fragment 3-bit distilled MTP experts (P=3, -3.25..+3.25 codebook)
  GGML_FP8_MMA = 54,  // Wave V14.2: Blackwell sm_121a per-32-group E4M3 MMA layout [N/16, K/32, 32] uint4 + gs + row_scale[N]
  GGML_FP8_HC_UP = 55, // Wave V14.2: Blackwell sm_121a per-32-group E4M3 HC_UP layout [H/32, 4, K/32, 2, 32] uint4 + gs + row_scale[4, H]
};

ST_HD int32_t w3_row_bytes(int32_t cols, int32_t P = 3) { return ((cols * P) >> 3) + (cols >> 5) + 4; }
ST_HD bool is_w3_qtype(int32_t qtype) { return qtype == GGML_W3 || qtype == GGML_W2 || qtype == GGML_W3_MTP; }
ST_HD int32_t fp8_mma_row_bytes(int32_t cols) { return cols + (cols >> 5) + 4; }
ST_HD bool is_fp8_mma_qtype(int32_t qtype) { return qtype == GGML_FP8_MMA || qtype == GGML_FP8_HC_UP; }

ST_HD int32_t nvfp4_scale_off(int32_t cols) { return cols >> 1; }
ST_HD int32_t nvfp4_s2_off(int32_t cols)    { return ((cols >> 1) + (cols >> 4) + 3) & ~3; }
ST_HD int32_t nvfp4_row_bytes(int32_t cols) { return (nvfp4_s2_off(cols) + 4 + 15) & ~15; }
// Wave 2E: 100% Bit-Exact Planar 6-Bit Offset-Exponent Scale NVFP4 (4.375 bpw, cols % 256 == 0)
// Canonical layout & codec live in engines/common/strata_p6_format.h (strata::p6).
static_assert(p6::kP6GroupBytes == 12 &&
              p6::kP6ScalesPerGroup == 16 &&
              p6::kP6MaxCode == 63u &&
              p6::kP6MaxQwenScaleByte == 0x7Fu,
              "strata_p6_format.h invariant mismatch");
ST_HD int32_t nvfp4_p6_s6_row_bytes(int32_t cols) { return ((cols >> 4) * 3) >> 2; }
ST_HD int32_t nvfp4_p6_row_bytes(int32_t cols)    { return (cols >> 1) + nvfp4_p6_s6_row_bytes(cols); }
ST_HD int32_t q8p_scale_off(int32_t cols)   { return cols; }
ST_HD int32_t q8p_row_bytes(int32_t cols)   { return (cols + ((cols >> 5) << 1) + 15) & ~15; }
ST_HD int32_t q3_32_scale_off(int32_t cols) { return (cols >> 5) * 12; }
ST_HD int32_t q3_32_s2_off(int32_t cols)    { return ((cols >> 5) * 13 + 3) & ~3; }
ST_HD int32_t q3_32_row_bytes(int32_t cols) { return (q3_32_s2_off(cols) + 4 + 15) & ~15; }
ST_HD int32_t q2_16_scale_off(int32_t cols) { return (cols >> 4) * 4; }
ST_HD int32_t q2_16_s2_off(int32_t cols)    { return ((cols >> 4) * 5 + 3) & ~3; }
ST_HD int32_t q2_16_row_bytes(int32_t cols) { return (q2_16_s2_off(cols) + 4 + 15) & ~15; }
ST_HD int32_t i4h_blk(int32_t cols)         { return ((cols & 255) == 0) ? 256 : 128; }
ST_HD int32_t i4h_nblks(int32_t cols)       { return cols / i4h_blk(cols); }
ST_HD int32_t i4h_scale_off(int32_t cols)   { return cols >> 1; }
ST_HD int32_t i4h_row_bytes(int32_t cols)   { return ((cols >> 1) + i4h_nblks(cols) * 2 + 15) & ~15; }
ST_HD int32_t q3h_scale_off(int32_t cols)   { return (cols >> 7) * 48; }
ST_HD int32_t q3h_row_bytes(int32_t cols)   { return ((cols >> 7) * 48) + 16; }
ST_HD int32_t q2h_scale_off(int32_t cols)   { return cols >> 2; }
ST_HD int32_t q2h_row_bytes(int32_t cols)   { return (cols >> 2) + 16; }

ST_HD float fp8_e4m3_to_fp32(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  return __half2float(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
#else
  const uint32_t s = (b >> 7) & 1u;
  const int e = (b >> 3) & 0x0F;
  const int m = b & 0x07;
  if (e == 15 && m == 7) return 0.0f;
  const float v = (e == 0) ? ldexpf(static_cast<float>(m), -9)
                           : ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7);
  return s ? -v : v;
#endif
}

ST_HD float e2m1_nibble_to_fp32(uint8_t nib) {
  static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float v = kMag[nib & 7u];
  return (nib & 8u) ? -v : v;
}

struct RawMatrixDesc {
  int32_t qtype;
  int32_t rows;
  int32_t cols;
  int32_t row_bytes;
  const uint8_t* ptr;  // device pointer in CUDA mode, host pointer in CPU mode
  float uniform_s2 = 0.0f;  // Wave V13.5: >0 iff GGML_NVFP4 with constant weight_scale_2 across all rows
  const uint8_t* q8_prefill_ptr = nullptr;  // Wave V15/V16 HIP: optional on-load Q8_256/128 or I4_H_PB256/128 dense prefill sidecar
  int32_t q8_prefill_rb = 0;
  int32_t q8_prefill_i4h_blk = 0;           // Wave V16 HIP: 0 = Q8_256/128 (IU8), 128/256 = I4_H_PB128/256 (IU4 ~80 TOPS!)
  // Wave 2E: 100% Bit-Exact Planar 6-Bit Offset-Exponent Scale NVFP4 (4.375 bpw)
  // Per expert e: Q_plane [rows, cols/2] (256B-aligned rows) followed by S6_plane [rows, (cols/16)*3/4].
  const float*   p6_exp_s2       = nullptr; // [n_experts] exact per-expert float s2 (non-null => Planar-P6!)
  const uint8_t* p6_exp_base_off = nullptr; // [n_experts] exact per-expert raw min_sc (UE4M3 byte; NOT min_exp << 3)
  // Wave 3A: Single-matrix Planar-P6 (lm_head: uses uniform_s2 + scalar p6_dense_base_off, 0.0 bit error!)
  uint8_t        p6_dense_base_off = 0u;
  uint8_t        p6_dense_active   = 0u;
  // [LANE-B] 100% Bit-Exact Structured Planar-BF16 (P5-BF16, 13 bpw = 8b SM_plane + 5b E5_plane)
  // Layout inside existing [rows * cols * 2] allocation:
  //   SM_plane [rows, cols] at offset 0 (row stride = cols, byte = (sign<<7)|mant7)
  //   E5_plane [rows, (cols*5)>>3] at offset rows*cols (8x5b -> 5B LE, code 31 = exact exp==0)
  //   optional row_base_exp [rows] at offset rows*(cols + ((cols*5)>>3)) when p5_bf16_per_row != 0
  uint8_t        p5_bf16_active    = 0u;
  uint8_t        p5_bf16_per_row   = 0u;
  uint8_t        p5_bf16_base_exp  = 0u;
};

static inline int32_t ggml_block_elems(int32_t qtype) {
  switch (qtype) {
    case GGML_F32:
    case GGML_F16:
    case GGML_BF16: return 1;
    case GGML_Q4_0:
    case GGML_Q5_0:
    case GGML_Q8_0:
    case GGML_IQ4_NL: return 32;
    case GGML_Q2_0: return 64;
    case GGML_Q4_K:
    case GGML_Q5_K:
    case GGML_Q6_K:
    case GGML_IQ3_XXS:
    case GGML_IQ3_S:
    case GGML_IQ2_S:
    case GGML_IQ4_XS: return 256;
    default: return 0;
  }
}

static inline int32_t ggml_type_bytes(int32_t qtype) {
  switch (qtype) {
    case GGML_F32: return 4;
    case GGML_F16:
    case GGML_BF16: return 2;
    case GGML_Q4_0: return 18;
    case GGML_Q5_0: return 22;
    case GGML_Q8_0: return 34;
    case GGML_Q2_0: return 18;
    case GGML_Q4_K: return 144;
    case GGML_Q5_K: return 176;
    case GGML_Q6_K: return 210;
    case GGML_IQ3_XXS: return 98;
    case GGML_IQ4_NL: return 18;
    case GGML_IQ3_S: return 110;
    case GGML_IQ2_S: return 82;
    case GGML_IQ4_XS: return 136;
    default: return 0;
  }
}

static inline int32_t ggml_calc_row_bytes(int32_t qtype, int32_t cols) {
  if (qtype == GGML_NVFP4) return nvfp4_row_bytes(cols);
  if (qtype == GGML_Q8_P) return q8p_row_bytes(cols);
  if (qtype == GGML_Q3_32) return q3_32_row_bytes(cols);
  if (qtype == GGML_Q2_16) return q2_16_row_bytes(cols);
  if (qtype == GGML_I4_H) return i4h_row_bytes(cols);
  if (qtype == GGML_Q3_H) return ((cols >> 7) * 48) + 16;
  if (qtype == GGML_Q2_H) return q2h_row_bytes(cols);
  if (qtype == GGML_W3 || qtype == GGML_W3_MTP) return w3_row_bytes(cols, 3);
  if (qtype == GGML_W2) return w3_row_bytes(cols, 2);
  if (qtype == GGML_FP8_MMA || qtype == GGML_FP8_HC_UP) return fp8_mma_row_bytes(cols);
  const int32_t bs = ggml_block_elems(qtype);
  const int32_t tb = ggml_type_bytes(qtype);
  return (bs > 0) ? ((cols / bs) * tb) : 0;
}

ST_HD float fp16_bits_to_fp32(uint16_t h) {
#ifdef __CUDA_ARCH__
  __half hh;
  memcpy(&hh, &h, sizeof(hh));
  return __half2float(hh);
#else
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t bits;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      float f = static_cast<float>(mant) * (1.0f / 16777216.0f);
      uint32_t fb;
      memcpy(&fb, &f, sizeof(fb));
      bits = sign | fb;
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out;
  memcpy(&out, &bits, sizeof(out));
  return out;
#endif
}

ST_HD float bf16_bits_to_fp32(uint16_t h) {
  uint32_t bits = static_cast<uint32_t>(h) << 16;
  float out;
  memcpy(&out, &bits, sizeof(out));
  return out;
}

ST_HD uint16_t load_u16(const uint8_t* p) {
  uint16_t v;
  memcpy(&v, p, sizeof(v));
  return v;
}

ST_HD uint32_t load_u32(const uint8_t* p) {
  uint32_t v;
  memcpy(&v, p, sizeof(v));
  return v;
}

ST_HD void decode_kquant_scales(const uint8_t* s, float* sc, float* mn) {
  for (int j = 0; j < 4; ++j) {
    sc[j] = static_cast<float>(s[j] & 63u);
    mn[j] = static_cast<float>(s[j + 4] & 63u);
  }
  for (int k = 0; k < 4; ++k) {
    sc[k + 4] = static_cast<float>((s[k + 8] & 15u) | ((s[k] >> 2) & 48u));
    mn[k + 4] = static_cast<float>((s[k + 8] >> 4) | ((s[k + 4] >> 2) & 48u));
  }
}

// -----------------------------------------------------------------------------
// Host exact row dequantizer (also used by Host-RAM IQ4_NL N-gram engine!)
// -----------------------------------------------------------------------------

static inline void cpu_dequant_row(int32_t qtype, const uint8_t* src, float* dst, int32_t cols) {
  switch (qtype) {
    case GGML_F32:
      memcpy(dst, src, static_cast<size_t>(cols) * sizeof(float));
      return;
    case GGML_F16:
      for (int i = 0; i < cols; ++i) dst[i] = fp16_bits_to_fp32(load_u16(src + i * 2));
      return;
    case GGML_BF16:
      for (int i = 0; i < cols; ++i) dst[i] = bf16_bits_to_fp32(load_u16(src + i * 2));
      return;
    case GGML_Q4_0: {
      const int nb = cols / 32;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + b * 18;
        const float d = fp16_bits_to_fp32(load_u16(bp));
        const uint8_t* qs = bp + 2;
        float* o = dst + b * 32;
        for (int j = 0; j < 16; ++j) {
          o[j]      = static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8) * d;
          o[j + 16] = static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * d;
        }
      }
      return;
    }
    case GGML_Q5_0: {
      const int nb = cols / 32;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + b * 22;
        const float d = fp16_bits_to_fp32(load_u16(bp));
        const uint32_t qh = load_u32(bp + 2);
        const uint8_t* qs = bp + 6;
        float* o = dst + b * 32;
        for (int j = 0; j < 16; ++j) {
          const int xh0 = static_cast<int>(((qh >> j) & 1u) << 4);
          const int xh1 = static_cast<int>(((qh >> (j + 16)) & 1u) << 4);
          o[j]      = static_cast<float>((static_cast<int>(qs[j] & 0x0Fu) | xh0) - 16) * d;
          o[j + 16] = static_cast<float>((static_cast<int>(qs[j] >> 4)    | xh1) - 16) * d;
        }
      }
      return;
    }
    case GGML_Q8_0: {
      const int nb = cols / 32;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + b * 34;
        const float d = fp16_bits_to_fp32(load_u16(bp));
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
        float* o = dst + b * 32;
        for (int j = 0; j < 32; ++j) o[j] = static_cast<float>(qs[j]) * d;
      }
      return;
    }
    case GGML_Q2_0: {
      const int nb = cols / 64;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + b * 18;
        const float d = fp16_bits_to_fp32(load_u16(bp));
        const uint8_t* qs = bp + 2;
        float* o = dst + b * 64;
        for (int j = 0; j < 64; ++j) {
          const int q = static_cast<int>((qs[j >> 2] >> ((j & 3) * 2)) & 3u);
          o[j] = static_cast<float>(q - 1) * d;
        }
      }
      return;
    }
    case GGML_IQ4_NL: {
      const int nb = cols / 32;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + b * 18;
        const float d = fp16_bits_to_fp32(load_u16(bp));
        const uint8_t* qs = bp + 2;
        float* o = dst + b * 32;
        for (int j = 0; j < 16; ++j) {
          o[j]      = d * static_cast<float>(k_kvalues_iq4nl[qs[j] & 0x0Fu]);
          o[j + 16] = d * static_cast<float>(k_kvalues_iq4nl[qs[j] >> 4]);
        }
      }
      return;
    }
    case GGML_IQ4_XS: {
      const int nb = cols / 256;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + b * 136;
        const float d = fp16_bits_to_fp32(load_u16(bp));
        const uint16_t scales_h = load_u16(bp + 2);
        const uint8_t* scales_l = bp + 4;
        const uint8_t* qs = bp + 8;
        float* o = dst + b * 256;
        for (int ib = 0; ib < 8; ++ib) {
          const int ls = ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                         (((scales_h >> (2 * ib)) & 3u) << 4);
          const float dl = d * static_cast<float>(ls - 32);
          const uint8_t* qb = qs + ib * 16;
          float* ob = o + ib * 32;
          for (int j = 0; j < 16; ++j) {
            ob[j]      = dl * static_cast<float>(k_kvalues_iq4nl[qb[j] & 0x0Fu]);
            ob[j + 16] = dl * static_cast<float>(k_kvalues_iq4nl[qb[j] >> 4]);
          }
        }
      }
      return;
    }
    case GGML_IQ3_XXS: {
      const int nb = cols / 256;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + b * 98;
        const float d = fp16_bits_to_fp32(load_u16(bp));
        const uint8_t* qs = bp + 2;
        const uint8_t* sc_sgn = bp + 2 + 64;
        float* o = dst + b * 256;
        for (int ib = 0; ib < 8; ++ib) {
          const uint32_t aux32 = load_u32(sc_sgn + 4 * ib);
          const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
          for (int l = 0; l < 4; ++l) {
            const uint8_t signs = k_ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            const uint32_t g1 = k_iq3xxs_grid[qs[ib * 8 + 2 * l + 0]];
            const uint32_t g2 = k_iq3xxs_grid[qs[ib * 8 + 2 * l + 1]];
            float* ol = o + ib * 32 + l * 8;
            for (int j = 0; j < 4; ++j) {
              const uint8_t v1 = static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu);
              const uint8_t v2 = static_cast<uint8_t>((g2 >> (8 * j)) & 0xFFu);
              ol[j + 0] = db * static_cast<float>(v1) * ((signs & k_kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
              ol[j + 4] = db * static_cast<float>(v2) * ((signs & k_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
            }
          }
        }
      }
      return;
    }
    case GGML_IQ3_S: {
      const int nb = cols / 256;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + b * 110;
        const float d = fp16_bits_to_fp32(load_u16(bp));
        const uint8_t* qs = bp + 2;
        const uint8_t* qh = bp + 66;
        const uint8_t* signs = bp + 74;
        const uint8_t* scales = bp + 106;
        float* o = dst + b * 256;
        for (int ib = 0; ib < 8; ++ib) {
          const int sc = (ib & 1) ? (scales[ib >> 1] >> 4) : (scales[ib >> 1] & 0x0Fu);
          const float db = d * static_cast<float>(1 + 2 * sc);
          const uint32_t qh_b = qh[ib];
          for (int l = 0; l < 4; ++l) {
            const uint32_t idx1 = static_cast<uint32_t>(qs[ib * 8 + 2 * l + 0]) | ((qh_b << (8 - 2 * l)) & 0x100u);
            const uint32_t idx2 = static_cast<uint32_t>(qs[ib * 8 + 2 * l + 1]) | ((qh_b << (7 - 2 * l)) & 0x100u);
            const uint32_t g1 = k_iq3s_grid[idx1];
            const uint32_t g2 = k_iq3s_grid[idx2];
            const uint8_t sg = signs[ib * 4 + l];
            float* ol = o + ib * 32 + l * 8;
            for (int j = 0; j < 4; ++j) {
              const uint8_t v1 = static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu);
              const uint8_t v2 = static_cast<uint8_t>((g2 >> (8 * j)) & 0xFFu);
              ol[j + 0] = db * static_cast<float>(v1) * ((sg & k_kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
              ol[j + 4] = db * static_cast<float>(v2) * ((sg & k_kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
            }
          }
        }
      }
      return;
    }
    case GGML_IQ2_S: {
      const int nb = cols / 256;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + b * 82;
        const float d = fp16_bits_to_fp32(load_u16(bp));
        const uint8_t* qs = bp + 2;
        const uint8_t* signs = bp + 2 + 32;
        const uint8_t* qh = bp + 2 + 64;
        const uint8_t* scales = bp + 2 + 72;
        float* o = dst + b * 256;
        for (int ib = 0; ib < 8; ++ib) {
          const float db0 = d * (0.5f + static_cast<float>(scales[ib] & 0x0Fu)) * 0.25f;
          const float db1 = d * (0.5f + static_cast<float>(scales[ib] >> 4)) * 0.25f;
          for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? db0 : db1;
            const uint32_t gidx = static_cast<uint32_t>(qs[ib * 4 + l]) |
                                  ((static_cast<uint32_t>(qh[ib]) << (8 - 2 * l)) & 0x300u);
            const uint64_t g = k_iq2s_grid[gidx];
            const uint8_t sg = signs[ib * 4 + l];
            float* ol = o + ib * 32 + l * 8;
            for (int j = 0; j < 8; ++j) {
              const uint8_t gv = static_cast<uint8_t>((g >> (8 * j)) & 0xFFu);
              ol[j] = dl * static_cast<float>(gv) * ((sg & k_kmask_iq2xs[j]) ? -1.0f : 1.0f);
            }
          }
        }
      }
      return;
    }
    case GGML_Q4_K: {
      const int nb = cols / 256;
      float sc[8], mn[8];
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + b * 144;
        const float d = fp16_bits_to_fp32(load_u16(bp));
        const float dmin = fp16_bits_to_fp32(load_u16(bp + 2));
        decode_kquant_scales(bp + 4, sc, mn);
        const uint8_t* qs = bp + 16;
        for (int pair = 0; pair < 4; ++pair) {
          const uint8_t* qp = qs + pair * 32;
          const int j0 = 2 * pair, j1 = 2 * pair + 1;
          const float dl0 = d * sc[j0], ml0 = dmin * mn[j0];
          const float dl1 = d * sc[j1], ml1 = dmin * mn[j1];
          float* o0 = dst + b * 256 + j0 * 32;
          float* o1 = dst + b * 256 + j1 * 32;
          for (int l = 0; l < 32; ++l) {
            o0[l] = static_cast<float>(qp[l] & 0x0Fu) * dl0 - ml0;
            o1[l] = static_cast<float>(qp[l] >> 4) * dl1 - ml1;
          }
        }
      }
      return;
    }
    case GGML_Q5_K: {
      const int nb = cols / 256;
      float sc[8], mn[8];
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + b * 176;
        const float d = fp16_bits_to_fp32(load_u16(bp));
        const float dmin = fp16_bits_to_fp32(load_u16(bp + 2));
        decode_kquant_scales(bp + 4, sc, mn);
        const uint8_t* qh = bp + 16;
        const uint8_t* qs = bp + 48;
        for (int pair = 0; pair < 4; ++pair) {
          const uint8_t* qp = qs + pair * 32;
          const int j0 = 2 * pair, j1 = 2 * pair + 1;
          const float dl0 = d * sc[j0], ml0 = dmin * mn[j0];
          const float dl1 = d * sc[j1], ml1 = dmin * mn[j1];
          float* o0 = dst + b * 256 + j0 * 32;
          float* o1 = dst + b * 256 + j1 * 32;
          for (int l = 0; l < 32; ++l) {
            const uint32_t q0 = (qp[l] & 0x0Fu) | (((qh[l] >> j0) & 1u) << 4);
            const uint32_t q1 = (qp[l] >> 4) | (((qh[l] >> j1) & 1u) << 4);
            o0[l] = static_cast<float>(q0) * dl0 - ml0;
            o1[l] = static_cast<float>(q1) * dl1 - ml1;
          }
        }
      }
      return;
    }
    case GGML_Q6_K: {
      const int nb = cols / 256;
      for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = src + b * 210;
        const uint8_t* ql = bp;
        const uint8_t* qh = bp + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192);
        const float d = fp16_bits_to_fp32(load_u16(bp + 208));
        for (int h = 0; h < 2; ++h) {
          for (int l = 0; l < 32; ++l) {
            const uint8_t hb = qh[32 * h + l];
            const uint8_t b0 = ql[64 * h + l];
            const uint8_t b1 = ql[64 * h + 32 + l];
            const int is_hi = l >> 4;
            const int q0 = static_cast<int>((b0 & 0x0Fu) | (((hb >> 0) & 3u) << 4)) - 32;
            const int q1 = static_cast<int>((b1 & 0x0Fu) | (((hb >> 2) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((b0 >> 4) | (((hb >> 4) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((b1 >> 4) | (((hb >> 6) & 3u) << 4)) - 32;
            dst[b * 256 + 128 * h + l + 0]  = d * static_cast<float>(sc[8 * h + is_hi + 0]) * static_cast<float>(q0);
            dst[b * 256 + 128 * h + l + 32] = d * static_cast<float>(sc[8 * h + is_hi + 2]) * static_cast<float>(q1);
            dst[b * 256 + 128 * h + l + 64] = d * static_cast<float>(sc[8 * h + is_hi + 4]) * static_cast<float>(q2);
            dst[b * 256 + 128 * h + l + 96] = d * static_cast<float>(sc[8 * h + is_hi + 6]) * static_cast<float>(q3);
          }
        }
      }
      return;
    }
    case GGML_NVFP4: {
      const uint8_t* qs = src;
      const uint8_t* sc = src + nvfp4_scale_off(cols);
      float s2 = 0.0f;
      memcpy(&s2, src + nvfp4_s2_off(cols), sizeof(float));
      const int nb16 = cols >> 4;
      for (int b = 0; b < nb16; ++b) {
        const float d = fp8_e4m3_to_fp32(sc[b]) * s2;
        const uint8_t* qb = qs + (b << 3);
        float* o = dst + (b << 4);
        for (int j = 0; j < 8; ++j) {
          const uint8_t byte = qb[j];
          o[2 * j]     = e2m1_nibble_to_fp32(byte & 0x0Fu) * d;
          o[2 * j + 1] = e2m1_nibble_to_fp32(byte >> 4) * d;
        }
      }
      return;
    }
    case GGML_Q8_P: {
      const int8_t* qs = reinterpret_cast<const int8_t*>(src);
      const uint16_t* sc = reinterpret_cast<const uint16_t*>(src + q8p_scale_off(cols));
      const int nb = cols >> 5;
      for (int b = 0; b < nb; ++b) {
        const float d = fp16_bits_to_fp32(sc[b]);
        for (int j = 0; j < 32; ++j) dst[(b << 5) + j] = static_cast<float>(qs[(b << 5) + j]) * d;
      }
      return;
    }
    default:
      memset(dst, 0, static_cast<size_t>(cols) * sizeof(float));
      return;
  }
}

static inline void cpu_gemv_raw(const RawMatrixDesc& m, const float* x, float* y, float* scratch_row) {
  for (int r = 0; r < m.rows; ++r) {
    cpu_dequant_row(m.qtype, m.ptr + static_cast<size_t>(r) * m.row_bytes, scratch_row, m.cols);
    float acc = 0.0f;
    for (int c = 0; c < m.cols; ++c) acc += x[c] * scratch_row[c];
    y[r] = acc;
  }
}

// -----------------------------------------------------------------------------
// 15-Bit Dual-Byte Q8x2 Activation Quantization (16-elem blocks, ~3e-5 rel err)
// Exact shared math between CPU test mirror and CUDA sm_80 __dp4a kernels!
// -----------------------------------------------------------------------------

static constexpr float kQ8x2LoScale = 252.0f;
static constexpr float kQ8x2InvLo   = 1.0f / 252.0f;

static inline void cpu_q8x2_quant16(const float* x, int32_t cols,
                                    int8_t* q_hi, int8_t* q_lo, float* s_hi_out, float* sum16_out) {
  const int nb16 = cols >> 4;
  for (int b = 0; b < nb16; ++b) {
    const float* xb = x + (b << 4);
    float amax = 0.0f, s16 = 0.0f;
    for (int j = 0; j < 16; ++j) {
      const float v = xb[j];
      const float av = fabsf(v);
      if (av > amax) amax = av;
      s16 += v;
    }
    float s_hi = 0.0f;
    if (amax > 0.0f) {
      s_hi = amax * (1.0f / 127.0f);
      const float inv_hi = 127.0f / amax;
      for (int j = 0; j < 16; ++j) {
        const float v = xb[j];
        int ih = static_cast<int>(rintf(v * inv_hi));
        if (ih > 127) ih = 127;
        if (ih < -127) ih = -127;
        q_hi[(b << 4) + j] = static_cast<int8_t>(ih);
        const float rem = fmaf(-static_cast<float>(ih), s_hi, v);
        int il = static_cast<int>(rintf(rem * (kQ8x2LoScale * inv_hi)));
        if (il > 127) il = 127;
        if (il < -127) il = -127;
        q_lo[(b << 4) + j] = static_cast<int8_t>(il);
      }
    } else {
      memset(q_hi + (b << 4), 0, 16);
      memset(q_lo + (b << 4), 0, 16);
    }
    s_hi_out[b] = s_hi;
    if (sum16_out) sum16_out[b] = s16;
  }
}

static inline void cpu_q8x2_dequant16(const int8_t* q_hi, const int8_t* q_lo,
                                      const float* s_hi, int32_t cols, float* dst) {
  const int nb16 = cols >> 4;
  for (int b = 0; b < nb16; ++b) {
    const float s = s_hi[b];
    for (int j = 0; j < 16; ++j) {
      const int idx = (b << 4) + j;
      dst[idx] = s * fmaf(static_cast<float>(q_lo[idx]), kQ8x2InvLo, static_cast<float>(q_hi[idx]));
    }
  }
}


}  // namespace strata
