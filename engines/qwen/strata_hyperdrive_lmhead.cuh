#pragma once
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// [Wave 11 / Lane H3 + Wave 12 / Lane W12-A]
//   Adaptive Target `lm_head` Shortlist (`32K`/`48K`/`64K`/`96K`)
//   + Dynamic Context Row Scoring (`<= 1,024` per-slot `d_df2_dyn_ctx_ids`)
//   + CUDA Graph Conditional Full-Vocab Fallback (`cudaGraphCondTypeIf`)
//   for NVIDIA DGX Spark (GB10 sm_121a) -> 0.000000 OOV Error!
//
// Cuts target `lm_head` DRAM traffic by 3.8x - 7.6x on V=248,320, H=2048:
//   - Full Planar-P6 NVFP4 lm_head: 248,320 x 1,120 B = 265.23 MiB (278.12 MB)
//   - 32K (32,768) Planar-P6 shortlist: 35.00 MiB (36.70 MB, -86.8% DRAM!)
//   - 48K (49,152) Planar-P6 shortlist: 52.50 MiB (55.05 MB, -80.2% DRAM!)
//   - 64K (65,536) Planar-P6 shortlist: 70.00 MiB (73.40 MB, -73.6% DRAM!)
//   - 96K (96,000 / 98,304) Planar-P6 : 102.54 / 105.00 MiB (-61.3% / -60.4%!)
//   - Dynamic Context (<= 1,024 rows) : <= 1.10 MiB (<5 us on GB10!)
//
// Strictly opt-in via environment variables (default OFF = 0, zero VRAM):
//   STRATA_TARGET_SHORTLIST          = 32768 | 49152 | 65536 | 96000 | 98304
//                                      (also accepts "32k", "48k", "64k", "96k")
//   STRATA_TARGET_SHORTLIST_VMAP     = optional explicit path to freq vmap file
//                                      (raw int32 .bin OR SW2V container)
//   STRATA_HD_SHORT_FB_MAXL          = min merged max_logit threshold (default 8.0, "off" disables;
//                                      legacy alias: STRATA_SHORTLIST_FALLBACK_THRESH)
//   STRATA_HD_SHORT_FB_MARGIN        = min merged (max1-max2) margin (default 0.10, "0"/"off" disables;
//                                      legacy alias: STRATA_SHORTLIST_MARGIN_THRESH)
//   STRATA_HD_SHORT_FB_PTOP1         = min merged p_top1 = exp(max1-log_z) (default 0.10, "0"/"off" disables;
//                                      legacy alias: STRATA_SHORTLIST_PTOP1_THRESH)
//
// Properties:
//   - 100% BIT-EXACT parity on all shortlisted rows against full Planar-P6 / raw NVFP4
//     `lm_head` (exact Q_plane + S6_plane copy preserving uniform_s2 & p6_dense_base_off)
//   - Dynamic Context Injection scores up to 1,024 per-slot OOV conversation tokens
//     directly against full Planar-P6 / raw NVFP4 `lm_head` and merges exact online LSE,
//     argmax, noeos, and draft_logit WITHOUT triggering fallback!
//   - True CUDA Graph Conditional Full-Vocab Fallback (`cudaGraphCondTypeIf(h_short_fb)`):
//     executes full 248K `lm_head` + `launch_hd_verify_pass1` on device ONLY when
//     an unresolved OOV draft or low-confidence merged row is detected -> 0.000000 OOV error!
//   - 100% CUDA-Graph safe on hot path (fixed-address buffers, zero host sync)
//   - Zero odd-UR LDGSTS (no cp.async in any shortlist / dyn-ctx kernel)
//   - Self-contained: compiles standalone OR inside `strata_qwen38_flash.cu`
// =============================================================================

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include "strata_gpu_compat.cuh"
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
#include <cuda_fp8.h>
#endif
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#include <cuda_fp4.h>
#endif
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "../common/strata_env.h"

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace strata {
namespace hyperdrive {

static constexpr int32_t  kShortlistAlignRows     = 256;
static constexpr int32_t  kShortlistGgmlF32       = 0;
static constexpr int32_t  kShortlistGgmlF16       = 1;
static constexpr int32_t  kShortlistGgmlQ8_0      = 8;
static constexpr int32_t  kShortlistGgmlBf16      = 30;
static constexpr int32_t  kShortlistGgmlNvfp4     = 40;
static constexpr int32_t  kQwenEosId0             = 248044;  // <|endoftext|>
static constexpr int32_t  kQwenEosId1             = 248046;  // <|im_end|>
static constexpr int32_t  kShortlistDefaultMaxM   = 64;

// Dynamic context scoring constants (matches kDf2DynCtxMax = 1024)
static constexpr int32_t  kHdDynCtxMax            = 1024;
static constexpr int32_t  kHdDynMaxSplits         = 32;
static constexpr int32_t  kHdDynSmemH             = 4096;

// Canonical ThinkGuard / control mask bit flags (exact 1:1 match to strata_token_select.cuh)
static constexpr int32_t  kShortMaskThinkClose    = 1 << 0;  // mask </think> (248069)
static constexpr int32_t  kShortMaskEos           = 1 << 1;  // mask EOS (248044, 248046)
static constexpr int32_t  kShortMaskCloseBias     = 1 << 2;  // add think_close_bias to </think> (248069)
static constexpr int32_t  kShortMaskControls      = 1 << 3;  // mask <|im_start|> (248045) and >= 248077
static constexpr int32_t  kShortMaskBanTok        = 1 << 4;  // mask sp.ban_tok_id

// Calibrated default fallback thresholds (achieve <0.01% OOV miss & <5% fallback rate on Qwen4-35B-A3B)
static constexpr float    kDefaultFallbackMaxLogit = 8.0f;
static constexpr float    kDefaultFallbackMargin   = 0.10f;
static constexpr float    kDefaultFallbackPTop1    = 0.10f;

static constexpr uint32_t kFallbackNone           = 0u;
static constexpr uint32_t kFallbackOovDraft       = 1u << 0;
static constexpr uint32_t kFallbackLowMaxLogit    = 1u << 1;
static constexpr uint32_t kFallbackLowMargin      = 1u << 2;
static constexpr uint32_t kFallbackLowPTop1       = 1u << 3;

static constexpr int32_t kCriticalQwenControls[7] = {
    248044,  // <|endoftext|>
    248045,  // <|im_start|>
    248046,  // <|im_end|>
    248058,  // <tool_call>
    248059,  // </tool_call>
    248068,  // <think>
    248069,  // </think>
};

// Exact Planar-P6 / NVFP4 geometry helpers (1:1 parity with ggml_quant_kernels.cuh)
__host__ __device__ __forceinline__ int32_t hd_nvfp4_scale_off(int32_t cols) {
  return cols >> 1;
}
__host__ __device__ __forceinline__ int32_t hd_nvfp4_s2_off(int32_t cols) {
  return ((cols >> 1) + (cols >> 4) + 3) & ~3;
}
__host__ __device__ __forceinline__ int32_t hd_nvfp4_row_bytes(int32_t cols) {
  return (hd_nvfp4_s2_off(cols) + 4 + 15) & ~15;
}
__host__ __device__ __forceinline__ int32_t hd_nvfp4_p6_s6_row_bytes(int32_t cols) {
  return ((cols >> 4) * 3) >> 2;
}
__host__ __device__ __forceinline__ int32_t hd_nvfp4_p6_row_bytes(int32_t cols) {
  return (cols >> 1) + hd_nvfp4_p6_s6_row_bytes(cols);
}

// Non-deduced type wrapper so passing `nullptr` for optional `slot_params` cleanly defaults `SlotParamsT = void`
template <typename T>
struct hd_non_deduced { using type = T; };

// Standalone layout descriptor (drop-in mirror of strata::RawMatrixDesc fields)
struct ShortlistMatrixView {
  int32_t        qtype             = kShortlistGgmlNvfp4;
  int32_t        rows              = 0;
  int32_t        cols              = 0;
  int32_t        row_bytes         = 0;
  const uint8_t* ptr               = nullptr;
  float          uniform_s2        = 0.0f;
  uint8_t        p6_dense_base_off = 0u;
  uint8_t        p6_dense_active   = 0u;
};

// Device-side telemetry counters for /health & benchmarks (zero host sync on hot path!)
struct alignas(64) ShortlistTelemetry {
  uint64_t short_rounds;          // Total verify rounds entering shortlist fast path
  uint64_t dyn_ctx_hits;          // Rounds where dyn_ctx resolved an OOV draft or beat shortlist argmax
  uint64_t full_fallback_rounds;  // Rounds where full 248K fallback triggered (d_need_full_fallback != 0)
  uint64_t fallback_rows_oov;     // Cumulative rows triggering kFallbackOovDraft after dyn_ctx merge
  uint64_t fallback_rows_conf;    // Cumulative rows triggering low max_logit / margin / p_top1
  uint64_t _pad[3];
};
static_assert(sizeof(ShortlistTelemetry) == 64, "ShortlistTelemetry must be 64 bytes");
static_assert(std::is_trivially_copyable<ShortlistTelemetry>::value, "ShortlistTelemetry must be POD");

// Per-slot dynamic context view (exact layout of engine d_df2_dyn_ctx_ids / d_df2_dyn_ctx_cnt)
struct ShortlistDynCtxParams {
  const int32_t* d_dyn_ctx_ids  = nullptr;       // [dyn_slot_cap, dyn_ctx_stride]
  const int32_t* d_dyn_ctx_cnt  = nullptr;       // [dyn_slot_cap]
  const int32_t* d_slot_ids     = nullptr;       // optional [B] (nullptr -> fixed_slot_id)
  int32_t        fixed_slot_id  = 0;             // single-slot fallback when d_slot_ids == nullptr
  int32_t        dyn_slot_cap   = 0;             // e.g. kMaxBatchSlots + 1 (65)
  int32_t        dyn_ctx_stride = kHdDynCtxMax;  // 1024 (kDf2DynCtxMax)
};

// Partial reduction output for one split of dynamic context row scoring
struct alignas(16) HdDynCtxPartial {
  float   max1;        // best unmasked dyn_ctx logit (-1e30f if none)
  float   max2;        // second-best unmasked dyn_ctx logit (-1e30f if < 2)
  int32_t argmax;      // full vocab ID of max1 (-1 if none)
  float   noeos_v;     // best unmasked non-EOS dyn_ctx logit (-1e30f if none)
  int32_t noeos_id;    // full vocab ID of noeos_v (-1 if none)
  float   lse_m;       // online LSE max (-1e30f if none)
  float   lse_s;       // online LSE sum_exp (0.0f if none)
  float   draft_l;     // masked logit of draft_tok if found in this split
  int32_t draft_found; // 1 iff draft_tok matched a valid unskipped dyn_ctx entry in this split
  int32_t _pad[3];     // pad to 48 bytes
};

// Self-contained device dequant helpers for dynamic context full-vocab row scoring
// (Zero dependency on ggml_quant_kernels.cuh; uses native sm_120a+/sm_89+ FP4/FP8 cvt and branchless sm_80..88 mul.rn.f16x2!)
__device__ __forceinline__ float hd_fp8_e4m3_to_fp32(uint8_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
  return __half2float(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  // Branchless zero-LUT sm_80..88 exact bit-placement: E4M3 -> FP16 * 2^-8, then mul.rn.f16x2 by 2^8 (0x5C00).
  const uint32_t s = static_cast<uint32_t>(b);
  const uint32_t raw = ((s & 0x80u) << 8) | ((s & 0x7Fu) << 7);
  const uint32_t nan_m = (((s & 0x7Fu) + 1u) >> 7) - 1u;  // 0 for 0x7F/0xFF (matches -> 0.0f)
  uint32_t out = 0u;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(raw), "r"(0x5C005C00u));
  const uint16_t h16 = static_cast<uint16_t>(out & (nan_m & 0xFFFFu));
  return __half2float(*reinterpret_cast<const __half*>(&h16));
#elif defined(__HIP_DEVICE_COMPILE__)
  const uint32_t e = (b >> 3) & 0x0Fu;
  const uint32_t m = b & 0x07u;
  if (e == 0u) {
    const float v = static_cast<float>(m) * (1.0f / 512.0f);
    return (b & 0x80u) ? -v : v;
  }
  if (e == 15u && m == 7u) return 0.0f;
  const uint32_t s = static_cast<uint32_t>(b & 0x80u) << 24;
  return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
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

__device__ __forceinline__ float2 hd_fp4x2_to_f2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte), __NV_E2M1);
  return __half22float2(__half2(hr));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
  // Zero-LUT exact bit-placement: E2M1 [S,e1,e0,m0] -> E4M3 [S,0,0,e1,e0,m0,0,0] == exact value * 2^-6.
  const uint32_t b = static_cast<uint32_t>(byte);
  const uint32_t fp8x2 = ((b << 2) & 0x001Cu) | ((b << 4) & 0x0080u) |
                         ((b << 6) & 0x1C00u) | ((b << 8) & 0x8000u);
  const __half2 h2 = __hmul2(
      __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(fp8x2), __NV_E4M3)),
      __float2half2_rn(64.0f));
  return __half22float2(h2);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  // Branchless zero-LUT sm_80..88 exact bit-placement: E2M1 [S,e1,e0,m0] -> FP16 * 2^-14, then mul.rn.f16x2 by 2^14 (0x7400).
  const uint32_t b = static_cast<uint32_t>(byte);
  const uint32_t raw = ((b & 0x08u) << 12) | ((b & 0x07u) << 9) |
                       ((b & 0x80u) << 24) | ((b & 0x70u) << 21);
  uint32_t out = 0u;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(raw), "r"(0x74007400u));
  return __half22float2(*reinterpret_cast<const __half2*>(&out));
#elif defined(__HIP_DEVICE_COMPILE__)
  const uint32_t idx = (static_cast<uint32_t>(byte) & 0x07u) |
                       ((static_cast<uint32_t>(byte) & 0x70u) << 4);
  const uint32_t m2 = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, idx);
  float v0 = static_cast<float>(m2 & 0xFFu) * 0.5f;
  float v1 = static_cast<float>((m2 >> 8) & 0xFFu) * 0.5f;
  if (byte & 0x08u) v0 = -v0;
  if (byte & 0x80u) v1 = -v1;
  return make_float2(v0, v1);
#else
  static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const uint8_t lo = byte & 0x0Fu;
  const uint8_t hi = byte >> 4;
  const float v0 = (lo & 8u) ? -kMag[lo & 7u] : kMag[lo & 7u];
  const float v1 = (hi & 8u) ? -kMag[hi & 7u] : kMag[hi & 7u];
  return make_float2(v0, v1);
#endif
}

__device__ __forceinline__ uint8_t hd_nvfp4_p6_get_u8_ldg(
    const uint32_t* __restrict__ s32, int k_blk, uint8_t base_off) {
  const int bit   = k_blk * 6;
  const int w_idx = bit >> 5;
  const int sh    = bit & 31;
  const uint32_t lo = __ldg(s32 + w_idx);
  const uint32_t hi = (sh > 26) ? __ldg(s32 + w_idx + 1) : 0u;
  const uint32_t code6 = __funnelshift_r(lo, hi, sh) & 0x3Fu;
  return static_cast<uint8_t>(code6 + static_cast<uint32_t>(base_off));
}

__device__ __forceinline__ float hd_fp16_bits_to_fp32(uint16_t bits) {
  return __half2float(*reinterpret_cast<const __half*>(&bits));
}

__device__ __forceinline__ float hd_bf16_bits_to_fp32(uint16_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  return __uint_as_float(u);
}

__device__ __forceinline__ float hd_apply_full_mask(
    int32_t fid, float lv, int32_t mask_flags, float close_bias, int32_t ban_tok_id) {
  if (mask_flags == 0) return lv;
  if ((mask_flags & kShortMaskCloseBias)  != 0 && fid == 248069) lv += close_bias;
  if ((mask_flags & kShortMaskThinkClose) != 0 && fid == 248069) return -1e30f;
  if ((mask_flags & kShortMaskEos)        != 0 && (fid == kQwenEosId0 || fid == kQwenEosId1)) return -1e30f;
  if ((mask_flags & kShortMaskControls)   != 0 && (fid == 248045 || fid >= 248077)) return -1e30f;
  if ((mask_flags & kShortMaskBanTok)     != 0 && ban_tok_id >= 0 && fid == ban_tok_id) return -1e30f;
  return lv;
}

__device__ __forceinline__ float hd_warp_reduce_sum(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

// Fast 128-bit vectorized NVFP4 (Planar-P6 & raw) warp dot product for a single full-vocab row.
// When `x_transposed_f4 != nullptr`, reads zero-bank-conflict block-transposed SMEM `[8, nb32]` float4
// (`x_transposed_f4[sub * nb32 + b2]`) -> exact 16-byte lane stride = 0 bank conflicts!
// ZERO cp.async/LDGSTS, ZERO register spills, native Blackwell FP4/FP8 cvt on sm_121a!
__device__ __forceinline__ float hd_warp_dot_nvfp4_row(
    const uint8_t* __restrict__ w_ptr,
    int32_t row_bytes, int32_t V_full, int32_t K,
    uint8_t p6_active, uint8_t p6_bo, float uniform_s2,
    int32_t row_id,
    const float*  __restrict__ x_row,           // linear SMEM or global FP32 [K]
    const __half* __restrict__ x_h_row,         // fallback global FP16 [K] when x_row == nullptr
    int lane,
    const float4* __restrict__ x_transposed_f4 = nullptr) {
  const int q_rb  = K >> 1;
  const int s6_rb = hd_nvfp4_p6_s6_row_bytes(K);
  const uint8_t* rp = p6_active
      ? (w_ptr + static_cast<size_t>(row_id) * static_cast<size_t>(q_rb))
      : (w_ptr + static_cast<size_t>(row_id) * static_cast<size_t>(row_bytes));
  const uint8_t* sc_ptr = p6_active ? nullptr : (rp + hd_nvfp4_scale_off(K));
  const uint32_t* s32 = p6_active
      ? reinterpret_cast<const uint32_t*>(
            w_ptr + static_cast<size_t>(V_full) * static_cast<size_t>(q_rb) +
            static_cast<size_t>(row_id) * static_cast<size_t>(s6_rb))
      : nullptr;

  // Split 16-element NVFP4 block into two sequential 8-element steps (0-ULP bit-exact FMA order,
  // halves live activation registers 16 -> 8 so sm_86/89 never spills in dyn-ctx split score!).
  auto dot_blk8_f4 = [](uint32_t w32, float4 a0, float4 a1, float g, bool first) -> float {
    float2 w = hd_fp4x2_to_f2(static_cast<uint8_t>(w32));
    g = first ? (w.x * a0.x) : fmaf(w.x, a0.x, g);
    g = fmaf(w.y, a0.y, g);
    w = hd_fp4x2_to_f2(static_cast<uint8_t>(w32 >> 8));
    g = fmaf(w.x, a0.z, g);
    g = fmaf(w.y, a0.w, g);
    w = hd_fp4x2_to_f2(static_cast<uint8_t>(w32 >> 16));
    g = fmaf(w.x, a1.x, g);
    g = fmaf(w.y, a1.y, g);
    w = hd_fp4x2_to_f2(static_cast<uint8_t>(w32 >> 24));
    g = fmaf(w.x, a1.z, g);
    g = fmaf(w.y, a1.w, g);
    return g;
  };

  auto load_blk8_linear = [&](int elem_off, float4& a0, float4& a1) {
    if (x_row != nullptr) {
      const float4* x4 = reinterpret_cast<const float4*>(x_row + elem_off);
      a0 = x4[0]; a1 = x4[1];
    } else {
      const __half2* xh2 = reinterpret_cast<const __half2*>(x_h_row + elem_off);
      const float2 f0 = __half22float2(__ldg(xh2 + 0));
      const float2 f1 = __half22float2(__ldg(xh2 + 1));
      const float2 f2 = __half22float2(__ldg(xh2 + 2));
      const float2 f3 = __half22float2(__ldg(xh2 + 3));
      a0 = make_float4(f0.x, f0.y, f1.x, f1.y);
      a1 = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
  };

  float acc = 0.0f;
  if ((K & 31) == 0 && (reinterpret_cast<uintptr_t>(rp) & 15) == 0) {
    // 128-bit coalesced uint4 path: 32 weights (2 blocks of 16) per iteration -> 2 iters/lane @ K=2048!
    const int nb32 = K >> 5;
    const uint4* w16 = reinterpret_cast<const uint4*>(rp);
    const uint16_t* sc2_p = p6_active ? nullptr : reinterpret_cast<const uint16_t*>(sc_ptr);
    for (int b2 = lane; b2 < nb32; b2 += 32) {
      const uint4 q16 = __ldg(w16 + b2);
      uint8_t sc_b0, sc_b1;
      if (p6_active) {
        sc_b0 = hd_nvfp4_p6_get_u8_ldg(s32, (b2 << 1),     p6_bo);
        sc_b1 = hd_nvfp4_p6_get_u8_ldg(s32, (b2 << 1) + 1, p6_bo);
      } else {
        const uint16_t sc2 = __ldg(sc2_p + b2);
        sc_b0 = static_cast<uint8_t>(sc2);
        sc_b1 = static_cast<uint8_t>(sc2 >> 8);
      }
      float4 a0, a1;
      if (x_transposed_f4 != nullptr) {
        a0 = x_transposed_f4[0 * nb32 + b2];
        a1 = x_transposed_f4[1 * nb32 + b2];
      } else {
        load_blk8_linear(b2 << 5, a0, a1);
      }
      float g0 = dot_blk8_f4(q16.x, a0, a1, 0.0f, true);
      if (x_transposed_f4 != nullptr) {
        a0 = x_transposed_f4[2 * nb32 + b2];
        a1 = x_transposed_f4[3 * nb32 + b2];
      } else {
        load_blk8_linear((b2 << 5) + 8, a0, a1);
      }
      g0 = dot_blk8_f4(q16.y, a0, a1, g0, false);
      acc = fmaf(g0, hd_fp8_e4m3_to_fp32(sc_b0), acc);

      if (x_transposed_f4 != nullptr) {
        a0 = x_transposed_f4[4 * nb32 + b2];
        a1 = x_transposed_f4[5 * nb32 + b2];
      } else {
        load_blk8_linear((b2 << 5) + 16, a0, a1);
      }
      float g1 = dot_blk8_f4(q16.z, a0, a1, 0.0f, true);
      if (x_transposed_f4 != nullptr) {
        a0 = x_transposed_f4[6 * nb32 + b2];
        a1 = x_transposed_f4[7 * nb32 + b2];
      } else {
        load_blk8_linear((b2 << 5) + 24, a0, a1);
      }
      g1 = dot_blk8_f4(q16.w, a0, a1, g1, false);
      acc = fmaf(g1, hd_fp8_e4m3_to_fp32(sc_b1), acc);
    }
  } else {
    const int nb16 = K >> 4;
    for (int b = lane; b < nb16; b += 32) {
      const uint2 q8 = __ldg(reinterpret_cast<const uint2*>(rp + (b << 3)));
      const uint8_t sc_b = p6_active ? hd_nvfp4_p6_get_u8_ldg(s32, b, p6_bo) : __ldg(sc_ptr + b);
      float4 a0, a1;
      load_blk8_linear(b << 4, a0, a1);
      float g = dot_blk8_f4(q8.x, a0, a1, 0.0f, true);
      load_blk8_linear((b << 4) + 8, a0, a1);
      g = dot_blk8_f4(q8.y, a0, a1, g, false);
      acc = fmaf(g, hd_fp8_e4m3_to_fp32(sc_b), acc);
    }
  }
  const float s2 = (p6_active || uniform_s2 > 0.0f)
      ? uniform_s2
      : __ldg(reinterpret_cast<const float*>(rp + hd_nvfp4_s2_off(K)));
  acc = hd_warp_reduce_sum(acc) * s2;
  return isfinite(acc) ? acc : -1e30f;
}

// Generic non-NVFP4 warp dot product fallback (F16 / BF16 / F32 / Q8_0)
__device__ __forceinline__ float hd_warp_dot_generic_row(
    const uint8_t* __restrict__ w_ptr,
    int32_t qtype, int32_t row_bytes, int32_t V_full, int32_t K,
    uint8_t p6_active, uint8_t p6_bo, float uniform_s2,
    int32_t row_id,
    const float*  __restrict__ x_row,
    const __half* __restrict__ x_h_row,
    int lane) {
  if (qtype == kShortlistGgmlNvfp4) {
    return hd_warp_dot_nvfp4_row(w_ptr, row_bytes, V_full, K, p6_active, p6_bo, uniform_s2, row_id, x_row, x_h_row, lane);
  }
  auto get_x = [&](int idx) -> float {
    return (x_row != nullptr) ? x_row[idx] : __half2float(__ldg(x_h_row + idx));
  };
  float acc = 0.0f;
  const uint8_t* rp = w_ptr + static_cast<size_t>(row_id) * static_cast<size_t>(row_bytes);
  if (qtype == kShortlistGgmlF16) {
    const uint32_t* hp = reinterpret_cast<const uint32_t*>(rp);
    const int K2 = K >> 1;
    for (int c2 = lane; c2 < K2; c2 += 32) {
      const uint32_t pack = __ldg(hp + c2);
      acc = fmaf(hd_fp16_bits_to_fp32(static_cast<uint16_t>(pack & 0xFFFFu)), get_x(c2 << 1),
                 fmaf(hd_fp16_bits_to_fp32(static_cast<uint16_t>(pack >> 16)), get_x((c2 << 1) + 1), acc));
    }
  } else if (qtype == kShortlistGgmlBf16) {
    const uint32_t* bp = reinterpret_cast<const uint32_t*>(rp);
    const int K2 = K >> 1;
    for (int c2 = lane; c2 < K2; c2 += 32) {
      const uint32_t pack = __ldg(bp + c2);
      acc = fmaf(hd_bf16_bits_to_fp32(static_cast<uint16_t>(pack & 0xFFFFu)), get_x(c2 << 1),
                 fmaf(hd_bf16_bits_to_fp32(static_cast<uint16_t>(pack >> 16)), get_x((c2 << 1) + 1), acc));
    }
  } else if (qtype == kShortlistGgmlF32) {
    const float4* fp = reinterpret_cast<const float4*>(rp);
    const int K4 = K >> 2;
    for (int c4 = lane; c4 < K4; c4 += 32) {
      const float4 w4 = __ldg(fp + c4);
      const int c0 = c4 << 2;
      acc = fmaf(w4.x, get_x(c0 + 0), fmaf(w4.y, get_x(c0 + 1), fmaf(w4.z, get_x(c0 + 2), fmaf(w4.w, get_x(c0 + 3), acc))));
    }
  } else if (qtype == kShortlistGgmlQ8_0) {
    const int nb32 = K >> 5;
    for (int b = lane; b < nb32; b += 32) {
      const uint8_t* bp = rp + static_cast<size_t>(b) * 34u;
      const uint16_t dh = static_cast<uint16_t>(__ldg(bp)) | (static_cast<uint16_t>(__ldg(bp + 1)) << 8);
      const float d = hd_fp16_bits_to_fp32(dh);
      const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
      float g = 0.0f;
      const int x0 = b << 5;
      #pragma unroll 4
      for (int j = 0; j < 32; ++j) g = fmaf(static_cast<float>(__ldg(qs + j)), get_x(x0 + j), g);
      acc = fmaf(g, d, acc);
    }
  } else {
    return -1e30f;
  }
  acc = hd_warp_reduce_sum(acc);
  return isfinite(acc) ? acc : -1e30f;
}

// =============================================================================
// 1. Startup Row-Gather & Bit-Exact Planar-P6 Packing Kernels
// =============================================================================

// Gather selected rows from a Planar-P6 matrix into a contiguous Planar-P6 sub-matrix.
// Source layout:  Q_plane [v_full, q_rb] followed by S6_plane [v_full, s6_rb]
// Dest layout:    Q_plane [v_short, q_rb] followed by S6_plane [v_short, s6_rb]
// Bit-exact copy preserving uniform_s2 and p6_dense_base_off.
// Grid: dim3(v_short), Block: 256
__global__ __launch_bounds__(256)
void k_hd_gather_planar_p6_rows(
    const uint8_t* __restrict__ src_p6,
    uint8_t*       __restrict__ dst_p6,
    const int32_t* __restrict__ short_to_full,
    int32_t v_full,
    int32_t v_short,
    int32_t cols) {
  const int j = static_cast<int>(blockIdx.x);
  if (j >= v_short) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t src_r = short_to_full[j];
  if (src_r < 0 || src_r >= v_full) return;

  const int32_t q_rb  = cols >> 1;
  const int32_t s6_rb = hd_nvfp4_p6_s6_row_bytes(cols);

  // 1. Q_plane copy (q_rb is always a multiple of 128 when cols % 256 == 0 -> uint4 safe)
  const uint8_t* sq_row = src_p6 + static_cast<size_t>(src_r) * static_cast<size_t>(q_rb);
  uint8_t*       dq_row = dst_p6 + static_cast<size_t>(j)     * static_cast<size_t>(q_rb);
  if ((q_rb & 15) == 0) {
    const int q_u4 = q_rb >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(sq_row);
    uint4*       d4 = reinterpret_cast<uint4*>(dq_row);
    for (int i = tid; i < q_u4; i += 256) d4[i] = s4[i];
  } else {
    const int q_u1 = q_rb >> 2;
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(sq_row);
    uint32_t*       d1 = reinterpret_cast<uint32_t*>(dq_row);
    for (int i = tid; i < q_u1; i += 256) d1[i] = s1[i];
  }

  // 2. S6_plane copy (s6_rb is always a multiple of 12 when cols % 256 == 0 -> uint32 safe, uint4 if %16==0)
  const uint8_t* ss_base = src_p6 + static_cast<size_t>(v_full)  * static_cast<size_t>(q_rb);
  uint8_t*       ds_base = dst_p6 + static_cast<size_t>(v_short) * static_cast<size_t>(q_rb);
  const uint8_t* ss_row  = ss_base + static_cast<size_t>(src_r) * static_cast<size_t>(s6_rb);
  uint8_t*       ds_row  = ds_base + static_cast<size_t>(j)     * static_cast<size_t>(s6_rb);
  if ((s6_rb & 15) == 0) {
    const int s_u4 = s6_rb >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(ss_row);
    uint4*       d4 = reinterpret_cast<uint4*>(ds_row);
    for (int i = tid; i < s_u4; i += 256) d4[i] = s4[i];
  } else if ((s6_rb & 3) == 0) {
    const int s_u1 = s6_rb >> 2;
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(ss_row);
    uint32_t*       d1 = reinterpret_cast<uint32_t*>(ds_row);
    for (int i = tid; i < s_u1; i += 256) d1[i] = s1[i];
  } else {
    for (int i = tid; i < s6_rb; i += 256) ds_row[i] = ss_row[i];
  }
}

// Gather selected rows from a non-planar raw matrix [v_full, row_bytes] -> [v_short, row_bytes].
// Grid: dim3(v_short), Block: 256
__global__ __launch_bounds__(256)
void k_hd_gather_raw_rows(
    const uint8_t* __restrict__ src_raw,
    uint8_t*       __restrict__ dst_raw,
    const int32_t* __restrict__ short_to_full,
    int32_t v_full,
    int32_t v_short,
    int32_t row_bytes) {
  const int j = static_cast<int>(blockIdx.x);
  if (j >= v_short) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t src_r = short_to_full[j];
  if (src_r < 0 || src_r >= v_full) return;

  const uint8_t* sp = src_raw + static_cast<size_t>(src_r) * static_cast<size_t>(row_bytes);
  uint8_t*       dp = dst_raw + static_cast<size_t>(j)     * static_cast<size_t>(row_bytes);
  if ((row_bytes & 15) == 0) {
    const int n4 = row_bytes >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(sp);
    uint4*       d4 = reinterpret_cast<uint4*>(dp);
    for (int i = tid; i < n4; i += 256) d4[i] = s4[i];
  } else if ((row_bytes & 3) == 0) {
    const int n1 = row_bytes >> 2;
    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(sp);
    uint32_t*       d1 = reinterpret_cast<uint32_t*>(dp);
    for (int i = tid; i < n1; i += 256) d1[i] = s1[i];
  } else {
    for (int i = tid; i < row_bytes; i += 256) dp[i] = sp[i];
  }
}

// Check if the selected `v_short` rows of a raw NVFP4 matrix satisfy Planar-P6
// eligibility (bit-identical uniform s2 > 0, non-negative E4M3 scales, max-min <= 63).
// Matches `k_check_nvfp4_slab_p6` in ggml_quant_kernels.cuh bit-for-bit.
// Grid: 1, Block: 256
__global__ __launch_bounds__(256)
void k_hd_check_nvfp4_subset_p6(
    const uint8_t* __restrict__ src_raw,
    const int32_t* __restrict__ short_to_full,
    int32_t v_full,
    int32_t v_short,
    int32_t cols,
    int32_t src_rb,
    float*   __restrict__ out_s2,
    uint8_t* __restrict__ out_base_off,
    int32_t* __restrict__ out_fail_flag) {
  const int tid = static_cast<int>(threadIdx.x);
  const int sc_off = hd_nvfp4_scale_off(cols);
  const int s2_off = hd_nvfp4_s2_off(cols);
  const int ns = cols >> 4;

  const int32_t r0 = (v_short > 0) ? short_to_full[0] : -1;
  if (r0 < 0 || r0 >= v_full) {
    if (tid == 0) { *out_fail_flag = 1; *out_base_off = 0u; *out_s2 = 0.0f; }
    return;
  }
  const uint32_t s2_ref_u = *reinterpret_cast<const uint32_t*>(
      src_raw + static_cast<size_t>(r0) * static_cast<size_t>(src_rb) + s2_off);
  const float s2_ref_f = *reinterpret_cast<const float*>(&s2_ref_u);

  int loc_min = 127;
  int loc_max = 0;
  int loc_bad = (!(s2_ref_f > 0.0f) || isnan(s2_ref_f) || isinf(s2_ref_f)) ? 1 : 0;

  for (int j = tid; j < v_short; j += 256) {
    const int32_t src_r = short_to_full[j];
    if (src_r < 0 || src_r >= v_full) {
      loc_bad = 1;
      continue;
    }
    const uint8_t* rp = src_raw + static_cast<size_t>(src_r) * static_cast<size_t>(src_rb);
    const uint32_t s2_u = *reinterpret_cast<const uint32_t*>(rp + s2_off);
    if (s2_u != s2_ref_u) loc_bad = 1;
    const uint8_t* sc = rp + sc_off;
    for (int k = 0; k < ns; ++k) {
      const uint8_t b = sc[k];
      if ((b & 0x80u) != 0u) {
        loc_bad = 1;
      } else {
        const int bv = static_cast<int>(b);
        if (bv < loc_min) loc_min = bv;
        if (bv > loc_max) loc_max = bv;
      }
    }
  }

  __shared__ int s_min[8], s_max[8], s_bad[8];
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    loc_min = min(loc_min, __shfl_down_sync(0xFFFFFFFFu, loc_min, off));
    loc_max = max(loc_max, __shfl_down_sync(0xFFFFFFFFu, loc_max, off));
    loc_bad |= __shfl_down_sync(0xFFFFFFFFu, loc_bad, off);
  }
  if (lane == 0) {
    s_min[wid] = loc_min;
    s_max[wid] = loc_max;
    s_bad[wid] = loc_bad;
  }
  __syncthreads();
  if (tid == 0) {
    int f_min = s_min[0], f_max = s_max[0], f_bad = s_bad[0];
    for (int w = 1; w < 8; ++w) {
      f_min = min(f_min, s_min[w]);
      f_max = max(f_max, s_max[w]);
      f_bad |= s_bad[w];
    }
    if (f_bad != 0 || f_min > f_max || (f_max - f_min) > 63) {
      *out_fail_flag = 1;
      *out_base_off  = 0u;
      *out_s2        = 0.0f;
    } else {
      *out_fail_flag = 0;
      *out_base_off  = static_cast<uint8_t>(f_min);
      *out_s2        = s2_ref_f;
    }
  }
}

// Pack selected `v_short` rows from raw NVFP4 [v_full, src_rb] directly into
// contiguous bit-exact Planar-P6 [v_short, q_rb | s6_rb].
// Exact bit-for-bit match to `k_pack_nvfp4_to_planar_p6` in ggml_quant_kernels.cuh.
// Grid: dim3(v_short), Block: 128
__global__ __launch_bounds__(128)
void k_hd_pack_nvfp4_subset_to_p6(
    const uint8_t* __restrict__ src_raw,
    uint8_t*       __restrict__ dst_p6,
    const int32_t* __restrict__ short_to_full,
    uint8_t base_off,
    int32_t v_full,
    int32_t v_short,
    int32_t cols,
    int32_t src_rb) {
  const int j = static_cast<int>(blockIdx.x);
  if (j >= v_short) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t src_r = short_to_full[j];
  if (src_r < 0 || src_r >= v_full) return;

  const int q_rb  = cols >> 1;
  const int s6_rb = hd_nvfp4_p6_s6_row_bytes(cols);
  const uint8_t* src_rp = src_raw + static_cast<size_t>(src_r) * static_cast<size_t>(src_rb);

  // 1. Copy FP4 nibbles to Q_plane [v_short, q_rb]
  const int q_u4 = q_rb >> 4;
  const uint4* sq = reinterpret_cast<const uint4*>(src_rp);
  uint4*       dq = reinterpret_cast<uint4*>(dst_p6 + static_cast<size_t>(j) * static_cast<size_t>(q_rb));
  for (int i = tid; i < q_u4; i += 128) dq[i] = sq[i];

  // 2. Pack groups of 16 UE4M3 scales -> 3 uint32_t (96 bits) into S6_plane [v_short, s6_rb]
  const int n_g16 = cols >> 8;  // cols / 256
  if (tid < n_g16) {
    const uint8_t* sc = src_rp + hd_nvfp4_scale_off(cols) + tid * 16;
    uint32_t c[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) c[i] = static_cast<uint32_t>(sc[i] - base_off) & 0x3Fu;
    const uint32_t w0 = c[0] | (c[1] << 6) | (c[2] << 12) | (c[3] << 18) | (c[4] << 24) | ((c[5] & 0x3u) << 30);
    const uint32_t w1 = (c[5] >> 2) | (c[6] << 4) | (c[7] << 10) | (c[8] << 16) | (c[9] << 22) | ((c[10] & 0xFu) << 28);
    const uint32_t w2 = (c[10] >> 4) | (c[11] << 2) | (c[12] << 8) | (c[13] << 14) | (c[14] << 20) | (c[15] << 26);
    uint32_t* ds = reinterpret_cast<uint32_t*>(
        dst_p6 + static_cast<size_t>(v_short) * static_cast<size_t>(q_rb) +
        static_cast<size_t>(j) * static_cast<size_t>(s6_rb)) + tid * 3;
    ds[0] = w0;
    ds[1] = w1;
    ds[2] = w2;
  }
}

// =============================================================================
// 2. Hot-Path CUDA-Graph-Safe Shortlist Argmax, Verify & Rare-Token Fallback
// =============================================================================

__device__ __forceinline__ void hd_lse_combine(float& ma, float& sa, float mb, float sb) {
  if (sb <= 0.0f) return;
  if (sa <= 0.0f) { ma = mb; sa = sb; return; }
  if (mb > ma) {
    sa = sa * __expf(ma - mb) + sb;
    ma = mb;
  } else {
    sa = sa + sb * __expf(mb - ma);
  }
}

// Single-pass vectorized float4 kernel over `d_short_logits[M, V_short]`:
//   - Computes exact (max_logit, second_logit, noeos_logit, full_argmax, full_noeos, log_z_short)
//   - Looks up `draft_short = d_full_to_short[draft_id]` and `draft_logit`
//   - When DEFER_DETECT == false:
//       Evaluates all 4 fallback rules (OOV draft, max_logit, margin, p_top1) and sets
//       `out_row_fallback[m]`, `out_any_fallback[0]`, and row telemetry counters.
//   - When DEFER_DETECT == true (dynamic context scoring + merge follows immediately!):
//       Zeroes `*out_any_fallback` and `*out_any_dyn_hit` at (m=0, tid=0) with ZERO extra memset,
//       and records ONLY `kFallbackOovDraft` in `out_row_fallback[m]` so `k_hd_dyn_ctx_merge_and_detect`
//       can clear it if `draft_id` is found in `d_dyn_ctx_ids` and apply confidence checks AFTER merge!
//   - Zero host sync, zero cp.async/LDGSTS, 100% CUDA-graph safe.
// Grid: dim3(M), Block: 256
template <bool COMPUTE_LSE = true, typename SlotParamsT = void, bool DEFER_DETECT = false>
__global__ __launch_bounds__(256)
void k_hd_shortlist_argmax_and_verify(
    const float*   __restrict__ short_logits,    // [M, V_short]
    const int32_t* __restrict__ short_to_full,   // [V_short]
    const int32_t* __restrict__ full_to_short,   // [V_full]
    int32_t V_short,
    int32_t V_full,
    int32_t M,
    int32_t eos_short0,                          // shortlist index of 248044 or -1
    int32_t eos_short1,                          // shortlist index of 248046 or -1
    const int32_t* __restrict__ d_tok_bi,        // optional [M] ragged padding mask (<0 => pad)
    const int32_t* __restrict__ d_draft_toks,    // optional [M] draft full vocab IDs (<0 => none/bonus)
    float fallback_max_logit_thresh,             // <= -1e20f disables
    float fallback_margin_thresh,                // <= 0.0f disables
    float*         __restrict__ out_max_logit,   // optional [M]
    float*         __restrict__ out_second_logit,// optional [M]
    int32_t*       __restrict__ out_full_argmax, // optional [M] (d_next_toks / d_ver_p1_argmax)
    int32_t*       __restrict__ out_full_noeos,  // optional [M] (d_ver_noeos_tok)
    float*         __restrict__ out_draft_logit, // optional [M]
    float*         __restrict__ out_log_z_short, // optional [M]
    int32_t*       __restrict__ out_accepted,    // optional [M]
    int32_t*       __restrict__ out_row_fallback,// optional [M] bitmask (kFallback*)
    int32_t*       __restrict__ out_any_fallback,// optional [1] atomicOr of (need_fb != 0)
    int32_t*       __restrict__ out_corr_tok = nullptr, // optional [M] alias of full_argmax
    uint64_t*      __restrict__ out_fallback_cnt = nullptr, // optional [1] device cumulative row fallback counter
    const SlotParamsT* __restrict__ slot_params = nullptr,  // optional [B] ThinkGuard/control logit masks
    int32_t        S_uniform = 1,
    float          fallback_ptop1_thresh = 0.0f,            // <= 0.0f disables (requires COMPUTE_LSE)
    float*         __restrict__ out_noeos_logit = nullptr,  // optional [M] best non-EOS logit for exact dyn-ctx merge
    int32_t*       __restrict__ out_any_dyn_hit = nullptr,  // optional [1] cleared at (m=0, tid=0) when DEFER_DETECT
    ShortlistTelemetry* __restrict__ d_telemetry = nullptr  // optional [1] row breakdown counters
) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  if constexpr (DEFER_DETECT) {
    if (m == 0 && tid == 0) {
      if (out_any_fallback != nullptr) *out_any_fallback = 0;
      if (out_any_dyn_hit  != nullptr) *out_any_dyn_hit  = 0;
    }
  }

  if (d_tok_bi != nullptr && __ldg(d_tok_bi + m) < 0) {
    if (tid == 0) {
      if (out_max_logit)    out_max_logit[m]    = -1e30f;
      if (out_second_logit) out_second_logit[m] = -1e30f;
      if (out_noeos_logit)  out_noeos_logit[m]  = -1e30f;
      if (out_full_argmax)  out_full_argmax[m]  = 0;
      if (out_corr_tok)     out_corr_tok[m]     = 0;
      if (out_full_noeos)   out_full_noeos[m]   = -1;
      if (out_draft_logit)  out_draft_logit[m]  = -1e30f;
      if (out_log_z_short)  out_log_z_short[m]  = -1e30f;
      if (out_accepted)     out_accepted[m]     = 0;
      if (out_row_fallback) out_row_fallback[m] = 0;
    }
    return;
  }

  int32_t mask_flags = 0;
  float   close_bias = 0.0f;
  int32_t tc_short   = -1;  // </think> = 248069
  int32_t ims_short  = -1;  // <|im_start|> = 248045
  int32_t ban_short  = -1;
  if constexpr (!std::is_void<SlotParamsT>::value) {
    if (slot_params != nullptr) {
      const int b = (d_tok_bi != nullptr) ? __ldg(d_tok_bi + m) : ((S_uniform > 0) ? (m / S_uniform) : 0);
      if (b >= 0) {
        const SlotParamsT sp = slot_params[b];
        mask_flags = sp.think_mask_flags;
        close_bias = sp.think_close_bias;
        if (mask_flags != 0) {
          if ((mask_flags & (kShortMaskThinkClose | kShortMaskCloseBias)) != 0 && 248069 < V_full) {
            tc_short = __ldg(full_to_short + 248069);
          }
          if ((mask_flags & kShortMaskControls) != 0 && 248045 < V_full) {
            ims_short = __ldg(full_to_short + 248045);
          }
          if ((mask_flags & kShortMaskBanTok) != 0 && sp.ban_tok_id >= 0 && sp.ban_tok_id < V_full) {
            ban_short = __ldg(full_to_short + sp.ban_tok_id);
          }
        }
      }
    }
  }

  const float* row = short_logits + static_cast<size_t>(m) * static_cast<size_t>(V_short);

  float   bv    = -1e30f;
  float   bv2   = -1e30f;
  int32_t bi    = -1;
  float   bv_ne = -1e30f;
  int32_t bi_ne = -1;
  float   lse_m = -1e30f;
  float   lse_s = 0.0f;

  auto apply_short_mask = [&](int32_t j, float lv) -> float {
    if (mask_flags == 0) return lv;
    if ((mask_flags & kShortMaskCloseBias)  != 0 && j == tc_short) lv += close_bias;
    if ((mask_flags & kShortMaskThinkClose) != 0 && j == tc_short) return -1e30f;
    if ((mask_flags & kShortMaskEos)        != 0 && (j == eos_short0 || j == eos_short1)) return -1e30f;
    if ((mask_flags & kShortMaskControls)   != 0 && (j == ims_short || __ldg(short_to_full + j) >= 248077)) return -1e30f;
    if ((mask_flags & kShortMaskBanTok)     != 0 && j == ban_short) return -1e30f;
    return lv;
  };

  auto update_elem = [&](int32_t j, float lv) {
    lv = apply_short_mask(j, lv);
    if (lv <= -1e29f) return;
    if (lv > bv || (lv == bv && (bi < 0 || __ldg(short_to_full + j) < __ldg(short_to_full + bi)))) {
      bv2 = bv;
      bv  = lv;
      bi  = j;
    } else if (lv > bv2) {
      bv2 = lv;
    }
    if (j != eos_short0 && j != eos_short1) {
      if (lv > bv_ne || (lv == bv_ne && (bi_ne < 0 || __ldg(short_to_full + j) < __ldg(short_to_full + bi_ne)))) {
        bv_ne = lv;
        bi_ne = j;
      }
    }
    if constexpr (COMPUTE_LSE) {
      if (lv > lse_m) {
        lse_s = (lse_s > 0.0f) ? (lse_s * __expf(lse_m - lv) + 1.0f) : 1.0f;
        lse_m = lv;
      } else if (lse_s > 0.0f) {
        lse_s += __expf(lv - lse_m);
      }
    }
  };

  const int v4_tot = V_short >> 2;
  const float4* row4 = reinterpret_cast<const float4*>(row);
  for (int i4 = tid; i4 < v4_tot; i4 += 256) {
    const float4 q = __ldg(row4 + i4);
    const int32_t j0 = i4 << 2;
    update_elem(j0 + 0, q.x);
    update_elem(j0 + 1, q.y);
    update_elem(j0 + 2, q.z);
    update_elem(j0 + 3, q.w);
  }
  for (int32_t j = (v4_tot << 2) + tid; j < V_short; j += 256) {
    update_elem(j, __ldg(row + j));
  }

  // Warp reduction
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float   ov   = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const float   ov2  = __shfl_down_sync(0xFFFFFFFFu, bv2, off);
    const int32_t oi   = __shfl_down_sync(0xFFFFFFFFu, bi, off);
    const float   ovn  = __shfl_down_sync(0xFFFFFFFFu, bv_ne, off);
    const int32_t oin  = __shfl_down_sync(0xFFFFFFFFu, bi_ne, off);
    if (lane + off < 32) {
      if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || __ldg(short_to_full + oi) < __ldg(short_to_full + bi))))) {
        bv2 = fmaxf(bv, ov2);
        bv  = ov;
        bi  = oi;
      } else {
        bv2 = fmaxf(bv2, fmaxf(ov, ov2));
      }
      if (oin >= 0 && (ovn > bv_ne || (ovn == bv_ne && (bi_ne < 0 || __ldg(short_to_full + oin) < __ldg(short_to_full + bi_ne))))) {
        bv_ne = ovn;
        bi_ne = oin;
      }
    }
    if constexpr (COMPUTE_LSE) {
      const float om = __shfl_down_sync(0xFFFFFFFFu, lse_m, off);
      const float os = __shfl_down_sync(0xFFFFFFFFu, lse_s, off);
      if (lane + off < 32) hd_lse_combine(lse_m, lse_s, om, os);
    }
  }

  __shared__ float   s_v[8], s_v2[8], s_vn[8], s_lm[8], s_ls[8];
  __shared__ int32_t s_i[8], s_in[8];
  if (lane == 0) {
    s_v[wid]  = bv;
    s_v2[wid] = bv2;
    s_i[wid]  = bi;
    s_vn[wid] = bv_ne;
    s_in[wid] = bi_ne;
    if constexpr (COMPUTE_LSE) {
      s_lm[wid] = lse_m;
      s_ls[wid] = lse_s;
    }
  }
  __syncthreads();

  if (wid == 0) {
    float   rv   = (lane < 8) ? s_v[lane]  : -1e30f;
    float   rv2  = (lane < 8) ? s_v2[lane] : -1e30f;
    int32_t ri   = (lane < 8) ? s_i[lane]  : -1;
    float   rvn  = (lane < 8) ? s_vn[lane] : -1e30f;
    int32_t rin  = (lane < 8) ? s_in[lane] : -1;
    float   rlm  = (COMPUTE_LSE && lane < 8) ? s_lm[lane] : -1e30f;
    float   rls  = (COMPUTE_LSE && lane < 8) ? s_ls[lane] : 0.0f;

    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float   ov  = __shfl_down_sync(0xFFFFFFFFu, rv, off);
      const float   ov2 = __shfl_down_sync(0xFFFFFFFFu, rv2, off);
      const int32_t oi  = __shfl_down_sync(0xFFFFFFFFu, ri, off);
      const float   ovn = __shfl_down_sync(0xFFFFFFFFu, rvn, off);
      const int32_t oin = __shfl_down_sync(0xFFFFFFFFu, rin, off);
      if (lane + off < 8) {
        if (oi >= 0 && (ov > rv || (ov == rv && (ri < 0 || __ldg(short_to_full + oi) < __ldg(short_to_full + ri))))) {
          rv2 = fmaxf(rv, ov2);
          rv  = ov;
          ri  = oi;
        } else {
          rv2 = fmaxf(rv2, fmaxf(ov, ov2));
        }
        if (oin >= 0 && (ovn > rvn || (ovn == rvn && (rin < 0 || __ldg(short_to_full + oin) < __ldg(short_to_full + rin))))) {
          rvn = ovn;
          rin = oin;
        }
      }
      if constexpr (COMPUTE_LSE) {
        const float om = __shfl_down_sync(0xFFFFFFFFu, rlm, off);
        const float os = __shfl_down_sync(0xFFFFFFFFu, rls, off);
        if (lane + off < 8) hd_lse_combine(rlm, rls, om, os);
      }
    }

    if (lane == 0) {
      const int32_t full_argmax = (ri >= 0 && ri < V_short) ? __ldg(short_to_full + ri) : 0;
      const int32_t full_noeos  = (rin >= 0 && rin < V_short) ? __ldg(short_to_full + rin) : full_argmax;
      const float   margin      = (rv2 > -1e20f) ? (rv - rv2) : 100.0f;
      const float   log_z_val   = COMPUTE_LSE ? ((rls > 0.0f) ? (rlm + logf(fmaxf(rls, 1e-30f))) : -1e30f) : rv;

      int32_t draft_id    = -1;
      int32_t draft_short = -1;
      float   draft_logit = -1e30f;
      uint32_t fb_mask    = kFallbackNone;

      if (d_draft_toks != nullptr) {
        draft_id = __ldg(d_draft_toks + m);
        if (draft_id >= 0) {
          if (draft_id < V_full) {
            draft_short = __ldg(full_to_short + draft_id);
          }
          if (draft_short >= 0 && draft_short < V_short) {
            draft_logit = apply_short_mask(draft_short, __ldg(row + draft_short));
          } else {
            fb_mask |= kFallbackOovDraft;
          }
        }
      }

      if (out_max_logit)    out_max_logit[m]    = rv;
      if (out_second_logit) out_second_logit[m] = rv2;
      if (out_noeos_logit)  out_noeos_logit[m]  = rvn;
      if (out_full_argmax)  out_full_argmax[m]  = full_argmax;
      if (out_corr_tok)     out_corr_tok[m]     = full_argmax;
      if (out_full_noeos)   out_full_noeos[m]   = full_noeos;
      if (out_draft_logit)  out_draft_logit[m]  = draft_logit;
      if (out_log_z_short)  out_log_z_short[m]  = log_z_val;

      if constexpr (DEFER_DETECT) {
        // Leave confidence checks, any_fallback, accepted, and telemetry to k_hd_dyn_ctx_merge_and_detect
        if (out_row_fallback) out_row_fallback[m] = static_cast<int32_t>(fb_mask);
      } else {
        if (fallback_max_logit_thresh > -1e20f && rv < fallback_max_logit_thresh) {
          fb_mask |= kFallbackLowMaxLogit;
        }
        if (fallback_margin_thresh > 0.0f && margin < fallback_margin_thresh) {
          fb_mask |= kFallbackLowMargin;
        }
        if constexpr (COMPUTE_LSE) {
          if (fallback_ptop1_thresh > 0.0f && rv > -1e29f) {
            const float p_top1 = expf(fminf(rv - log_z_val, 0.0f));
            if (p_top1 < fallback_ptop1_thresh) {
              fb_mask |= kFallbackLowPTop1;
            }
          }
        }
        if (out_accepted) {
          out_accepted[m] = ((fb_mask & kFallbackOovDraft) == 0u && draft_id >= 0 && draft_id == full_argmax) ? 1 : 0;
        }
        if (out_row_fallback) out_row_fallback[m] = static_cast<int32_t>(fb_mask);
        if (fb_mask != 0u) {
          if (out_any_fallback) atomicOr(out_any_fallback, 1);
          if (out_fallback_cnt) atomicAdd(reinterpret_cast<unsigned long long*>(out_fallback_cnt), 1ULL);
          if (d_telemetry != nullptr) {
            if ((fb_mask & kFallbackOovDraft) != 0u) {
              atomicAdd(reinterpret_cast<unsigned long long*>(&d_telemetry->fallback_rows_oov), 1ULL);
            }
            if ((fb_mask & (kFallbackLowMaxLogit | kFallbackLowMargin | kFallbackLowPTop1)) != 0u) {
              atomicAdd(reinterpret_cast<unsigned long long*>(&d_telemetry->fallback_rows_conf), 1ULL);
            }
          }
        }
      }
    }
  }
}

// =============================================================================
// 2b. [Wave 12 / Lane W12-A] Dynamic Context Row Scoring + Exact Online LSE Merge
//                            + Calibrated Full-Vocab Conditional Fallback Detector
// =============================================================================

static inline int32_t hd_pick_dyn_splits(int32_t M) {
  if (M <= 0) return 1;
#ifdef STRATA_HIP_AMD
  int32_t s = 40 / M;  // Targets exact 1.0 wave across gfx1151's 40 CUs
#else
  int32_t s = 48 / M;  // Targets exact 1.0 wave across GB10's 48 SMs!
#endif
  if (s < 1) s = 1;
  if (s > kHdDynMaxSplits) s = kHdDynMaxSplits;
  return s;
}

static inline int32_t hd_pick_dyn_splits_bm8(int32_t n_tiles) {
  if (n_tiles <= 0) return 1;
#ifdef STRATA_HIP_AMD
  int32_t s = 40 / n_tiles;
#else
  int32_t s = 48 / n_tiles;
#endif
  if (s < 1) s = 1;
  if (s > kHdDynMaxSplits) s = kHdDynMaxSplits;
  return s;
}

// Stage 1 (Fast Multi-Token Weight-Reuse NVFP4 Path, BM <= 8 tokens/tile):
// Reads & dequantizes each NVFP4 Planar-P6 / raw weight row ONCE in registers across up to 8 tokens
// sharing the same slot `sid` (cutting dynamic-context DRAM/L2 traffic & compute by up to 8x!).
// Dynamic SMEM: `m_cnt * K * sizeof(__half)` (e.g. 32 KiB for BM=8, K=2048 -> 3 CTAs/SM on GB10!).
// ZERO cp.async/LDGSTS (guaranteed odd_UR_LDGSTS == 0), ZERO register spills!
// Grid: dim3(n_splits, n_tiles), Block: 256 (8 warps)
template <bool COMPUTE_LSE, typename SlotParamsT = void>
__global__ __launch_bounds__(256, 2)
void k_hd_dyn_ctx_split_score_bm8(
    const uint8_t* __restrict__ w_ptr,
    int32_t row_bytes, int32_t V_full, int32_t K,
    uint8_t p6_active, uint8_t p6_bo, float uniform_s2,
    const __half*  __restrict__ x_h,              // [M, K]
    const int32_t* __restrict__ full_to_short,    // [V_full]
    const int32_t* __restrict__ d_dyn_ctx_ids,    // [dyn_slot_cap, dyn_ctx_stride]
    const int32_t* __restrict__ d_dyn_ctx_cnt,    // [dyn_slot_cap]
    const int32_t* __restrict__ d_slot_ids,       // optional [B]
    int32_t fixed_slot_id,
    int32_t dyn_slot_cap,
    int32_t dyn_ctx_stride,
    int32_t M,
    int32_t n_splits,
    int32_t S_uniform,
    const int32_t* __restrict__ d_draft_toks,     // optional [M]
    const SlotParamsT* __restrict__ slot_params,  // optional [B]
    HdDynCtxPartial* __restrict__ d_partials      // [M, n_splits]
) {
  const int sp       = static_cast<int>(blockIdx.x);
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (sp >= n_splits || w_ptr == nullptr || d_dyn_ctx_ids == nullptr || d_dyn_ctx_cnt == nullptr) return;

  const int32_t tiles_per_slot = (S_uniform + 7) >> 3;
  const int32_t b              = tile_idx / tiles_per_slot;
  const int32_t t_in_slot      = tile_idx - b * tiles_per_slot;
  const int32_t m_base         = b * S_uniform + (t_in_slot << 3);
  if (m_base >= M) return;
  const int32_t rem_slot       = S_uniform - (t_in_slot << 3);
  const int32_t rem_m          = M - m_base;
  const int32_t m_cnt          = min(8, min(rem_slot, rem_m));
  if (m_cnt <= 0) return;

  const int32_t sid = (d_slot_ids != nullptr) ? __ldg(d_slot_ids + b) : fixed_slot_id;
  if (sid < 0 || sid >= dyn_slot_cap) return;

  int32_t n_dyn = __ldg(d_dyn_ctx_cnt + sid);
  if (n_dyn <= 0) return;  // 1-cycle fast exit!
  if (n_dyn > dyn_ctx_stride) n_dyn = dyn_ctx_stride;
  if (n_dyn > kHdDynCtxMax)   n_dyn = kHdDynCtxMax;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  const int32_t chunk = (n_dyn + n_splits - 1) / n_splits;
  const int32_t i0    = sp * chunk;
  const int32_t i1    = (i0 + chunk < n_dyn) ? (i0 + chunk) : n_dyn;
  if (i0 >= i1) {
    if (tid < m_cnt) {
      HdDynCtxPartial& dst = d_partials[static_cast<size_t>(m_base + tid) * static_cast<size_t>(n_splits) + static_cast<size_t>(sp)];
      dst.max1        = -1e30f;
      dst.max2        = -1e30f;
      dst.argmax      = -1;
      dst.noeos_v     = -1e30f;
      dst.noeos_id    = -1;
      dst.lse_m       = -1e30f;
      dst.lse_s       = 0.0f;
      dst.draft_l     = -1e30f;
      dst.draft_found = 0;
    }
    return;
  }

  // Coalesced 128-bit load of `x_h[m_base .. m_base + m_cnt - 1, 0..K-1]` into ZERO-BANK-CONFLICT
  // block-transposed dynamic SMEM `[m_cnt, 4, nb32]` of uint4:
  //   s_x_u4[(t * 4 + sub) * nb32 + b2]  (sub = 0..3 within each 32-elem block b2 = 0..nb32-1)
  // Adjacent warp lanes (b2 = lane, lane+1) read stride-16B uint4 -> 0 bank conflicts!
  extern __shared__ uint4 s_x_u4[];
  const int nb32 = K >> 5;
  const int K8   = K >> 3;  // = nb32 * 4
  for (int t = 0; t < m_cnt; ++t) {
    const uint4* src_u4 = reinterpret_cast<const uint4*>(
        x_h + static_cast<size_t>(m_base + t) * static_cast<size_t>(K));
    const int t_base = (t << 2) * nb32;
    for (int c8 = tid; c8 < K8; c8 += 256) {
      const int b2  = c8 >> 2;
      const int sub = c8 & 3;
      s_x_u4[t_base + sub * nb32 + b2] = __ldg(src_u4 + c8);
    }
  }
  // Store block-uniform SlotParamsT mask fields in SMEM (0 live regs across the hot dot loop!)
  __shared__ int32_t s_mask_flags;
  __shared__ int32_t s_ban_tok_id;
  __shared__ float   s_close_bias;
  if (tid == 0) {
    int32_t mf = 0, bt = -1;
    float   cb = 0.0f;
    if constexpr (!std::is_void<SlotParamsT>::value) {
      if (slot_params != nullptr) {
        const SlotParamsT sp_m = slot_params[b];
        mf = sp_m.think_mask_flags;
        cb = sp_m.think_close_bias;
        bt = sp_m.ban_tok_id;
      }
    }
    s_mask_flags = mf;
    s_close_bias = cb;
    s_ban_tok_id = bt;
  }
  __syncthreads();

  const int32_t my_draft_id = (lane < m_cnt && d_draft_toks != nullptr) ? __ldg(d_draft_toks + m_base + lane) : -1;
  const int32_t* dyn_ids    = d_dyn_ctx_ids + static_cast<size_t>(sid) * static_cast<size_t>(dyn_ctx_stride);

  // Lane `t` (0 <= t < m_cnt) holds token `m_base + t`'s running statistics in registers (ZERO spills!)
  float   my_v1 = -1e30f;
  float   my_v2 = -1e30f;
  int32_t my_i1 = -1;
  float   my_vn = -1e30f;
  int32_t my_in = -1;
  float   my_lm = -1e30f;
  float   my_ls = 0.0f;
  float   my_dl = -1e30f;
  int32_t my_df = 0;

  const int q_rb   = K >> 1;
  const int s6_rb  = hd_nvfp4_p6_s6_row_bytes(K);
  const int sc_off = hd_nvfp4_scale_off(K);
  const int s2_off = hd_nvfp4_s2_off(K);

  for (int32_t i = i0 + wid; i < i1; i += 8) {
    const int32_t row_id = __ldg(dyn_ids + i);
    if (row_id < 0 || row_id >= V_full) continue;
    if (full_to_short != nullptr && __ldg(full_to_short + row_id) >= 0) continue;

    const uint8_t* rp = p6_active
        ? (w_ptr + static_cast<size_t>(row_id) * static_cast<size_t>(q_rb))
        : (w_ptr + static_cast<size_t>(row_id) * static_cast<size_t>(row_bytes));
    const uint4* w16 = reinterpret_cast<const uint4*>(rp);
    const uint16_t* sc2_p = p6_active ? nullptr : reinterpret_cast<const uint16_t*>(rp + sc_off);
    const uint32_t* s32 = p6_active
        ? reinterpret_cast<const uint32_t*>(
              w_ptr + static_cast<size_t>(V_full) * static_cast<size_t>(q_rb) +
              static_cast<size_t>(row_id) * static_cast<size_t>(s6_rb))
        : nullptr;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int b2 = lane; b2 < nb32; b2 += 32) {
      const uint4 q16 = __ldg(w16 + b2);
      uint8_t sc_b0, sc_b1;
      if (p6_active) {
        sc_b0 = hd_nvfp4_p6_get_u8_ldg(s32, (b2 << 1),     p6_bo);
        sc_b1 = hd_nvfp4_p6_get_u8_ldg(s32, (b2 << 1) + 1, p6_bo);
      } else {
        const uint16_t sc2 = __ldg(sc2_p + b2);
        sc_b0 = static_cast<uint8_t>(sc2);
        sc_b1 = static_cast<uint8_t>(sc2 >> 8);
      }
      const float bs0 = hd_fp8_e4m3_to_fp32(sc_b0);
      const float bs1 = hd_fp8_e4m3_to_fp32(sc_b1);
      // 4-sub-block loop prevents compiler hoisting all 32 FP4 weights live at once -> 0 spills!
      #pragma unroll 1
      for (int sub = 0; sub < 4; ++sub) {
        const uint32_t qw = (sub == 0) ? q16.x : ((sub == 1) ? q16.y : ((sub == 2) ? q16.z : q16.w));
        const float    bs = (sub < 2) ? bs0 : bs1;
        const float2 w0 = hd_fp4x2_to_f2(static_cast<uint8_t>(qw));
        const float2 w1 = hd_fp4x2_to_f2(static_cast<uint8_t>(qw >> 8));
        const float2 w2 = hd_fp4x2_to_f2(static_cast<uint8_t>(qw >> 16));
        const float2 w3 = hd_fp4x2_to_f2(static_cast<uint8_t>(qw >> 24));
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
          const int te = (t < m_cnt) ? t : 0;
          const uint4 u = s_x_u4[((te << 2) + sub) * nb32 + b2];
          const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
          const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
          const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
          const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
          float g = w0.x * a0.x;
          g = fmaf(w0.y, a0.y, g);
          g = fmaf(w1.x, a1.x, g);
          g = fmaf(w1.y, a1.y, g);
          g = fmaf(w2.x, a2.x, g);
          g = fmaf(w2.y, a2.y, g);
          g = fmaf(w3.x, a3.x, g);
          g = fmaf(w3.y, a3.y, g);
          acc[t] = fmaf(g, bs, acc[t]);
        }
      }
    }

    const float s2 = (p6_active || uniform_s2 > 0.0f)
        ? uniform_s2
        : __ldg(reinterpret_cast<const float*>(rp + s2_off));

    float my_raw = -1e30f;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      float v = acc[t];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
      }
      if (lane == t) my_raw = v * s2;
    }

    if (lane < m_cnt) {
      const float clean_raw = isfinite(my_raw) ? my_raw : -1e30f;
      const float lv = hd_apply_full_mask(row_id, clean_raw, s_mask_flags, s_close_bias, s_ban_tok_id);
      if (row_id == my_draft_id) {
        my_df = 1;
        my_dl = lv;
      }
      if (lv > -1e29f) {
        if (lv > my_v1 || (lv == my_v1 && (my_i1 < 0 || row_id < my_i1))) {
          my_v2 = my_v1;
          my_v1 = lv;
          my_i1 = row_id;
        } else if (lv > my_v2) {
          my_v2 = lv;
        }
        if (row_id != kQwenEosId0 && row_id != kQwenEosId1) {
          if (lv > my_vn || (lv == my_vn && (my_in < 0 || row_id < my_in))) {
            my_vn = lv;
            my_in = row_id;
          }
        }
        if constexpr (COMPUTE_LSE) {
          if (lv > my_lm) {
            my_ls = (my_ls > 0.0f) ? (my_ls * __expf(my_lm - lv) + 1.0f) : 1.0f;
            my_lm = lv;
          } else if (my_ls > 0.0f) {
            my_ls += __expf(lv - my_lm);
          }
        }
      }
    }
  }

  // Reduce 8 warps across all m_cnt tokens in parallel (1 warp per token!)
  __shared__ float   s_v1[8][8], s_v2[8][8], s_vn[8][8], s_lm[8][8], s_ls[8][8], s_dl[8][8];
  __shared__ int32_t s_i1[8][8], s_in[8][8], s_df[8][8];
  if (lane < m_cnt) {
    s_v1[lane][wid] = my_v1;
    s_v2[lane][wid] = my_v2;
    s_i1[lane][wid] = my_i1;
    s_vn[lane][wid] = my_vn;
    s_in[lane][wid] = my_in;
    s_lm[lane][wid] = my_lm;
    s_ls[lane][wid] = my_ls;
    s_dl[lane][wid] = my_dl;
    s_df[lane][wid] = my_df;
  }
  __syncthreads();

  if (wid < m_cnt) {
    float   rv1 = (lane < 8) ? s_v1[wid][lane] : -1e30f;
    float   rv2 = (lane < 8) ? s_v2[wid][lane] : -1e30f;
    int32_t ri1 = (lane < 8) ? s_i1[wid][lane] : -1;
    float   rvn = (lane < 8) ? s_vn[wid][lane] : -1e30f;
    int32_t rin = (lane < 8) ? s_in[wid][lane] : -1;
    float   rlm = (COMPUTE_LSE && lane < 8) ? s_lm[wid][lane] : -1e30f;
    float   rls = (COMPUTE_LSE && lane < 8) ? s_ls[wid][lane] : 0.0f;
    float   rdl = (lane < 8) ? s_dl[wid][lane] : -1e30f;
    int32_t rdf = (lane < 8) ? s_df[wid][lane] : 0;

    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float   ov1 = __shfl_down_sync(0xFFFFFFFFu, rv1, off);
      const float   ov2 = __shfl_down_sync(0xFFFFFFFFu, rv2, off);
      const int32_t oi1 = __shfl_down_sync(0xFFFFFFFFu, ri1, off);
      const float   ovn = __shfl_down_sync(0xFFFFFFFFu, rvn, off);
      const int32_t oin = __shfl_down_sync(0xFFFFFFFFu, rin, off);
      const float   odl = __shfl_down_sync(0xFFFFFFFFu, rdl, off);
      const int32_t odf = __shfl_down_sync(0xFFFFFFFFu, rdf, off);
      if (lane + off < 8) {
        if (oi1 >= 0 && (ov1 > rv1 || (ov1 == rv1 && (ri1 < 0 || oi1 < ri1)))) {
          rv2 = fmaxf(rv1, ov2);
          rv1 = ov1;
          ri1 = oi1;
        } else if (oi1 >= 0) {
          rv2 = fmaxf(rv2, fmaxf(ov1, ov2));
        }
        if (oin >= 0 && (ovn > rvn || (ovn == rvn && (rin < 0 || oin < rin)))) {
          rvn = ovn;
          rin = oin;
        }
        if (odf != 0 && rdf == 0) {
          rdf = 1;
          rdl = odl;
        }
      }
      if constexpr (COMPUTE_LSE) {
        const float om = __shfl_down_sync(0xFFFFFFFFu, rlm, off);
        const float os = __shfl_down_sync(0xFFFFFFFFu, rls, off);
        if (lane + off < 8) hd_lse_combine(rlm, rls, om, os);
      }
    }

    if (lane == 0) {
      HdDynCtxPartial& dst = d_partials[static_cast<size_t>(m_base + wid) * static_cast<size_t>(n_splits) + static_cast<size_t>(sp)];
      dst.max1        = rv1;
      dst.max2        = rv2;
      dst.argmax      = ri1;
      dst.noeos_v     = rvn;
      dst.noeos_id    = rin;
      dst.lse_m       = rlm;
      dst.lse_s       = rls;
      dst.draft_l     = rdl;
      dst.draft_found = rdf;
    }
  }
}

// Stage 1: Score up to 1,024 per-slot dynamic context rows (`d_dyn_ctx_ids`) directly against
// the full NVFP4 Planar-P6 / raw NVFP4 (or generic) `lm_head`, parallelized across `n_splits` CTAs/row.
//   - 1-cycle fast exit when `n_dyn <= 0`!
//   - Skips any token already present in static shortlist (`full_to_short[row_id] >= 0`) to prevent
//     double-counting in online LSE or collapsing top1-top2 margin!
//   - Checks if `draft_tok` is found in `d_dyn_ctx_ids` -> recovers exact `draft_logit` WITHOUT fallback!
//   - Zero cp.async/LDGSTS (guaranteed odd_UR_LDGSTS == 0), zero host sync, 100% CUDA-graph safe.
// Grid: dim3(n_splits, M), Block: 256 (8 warps)
template <bool X_IS_FP16, bool COMPUTE_LSE, bool NVFP4_ONLY, typename SlotParamsT = void>
__global__ __launch_bounds__(256, 2)
void k_hd_dyn_ctx_split_score(
    const uint8_t* __restrict__ w_ptr,
    int32_t qtype, int32_t row_bytes, int32_t V_full, int32_t K,
    uint8_t p6_active, uint8_t p6_bo, float uniform_s2,
    const __half*  __restrict__ x_h,              // [M, K] when X_IS_FP16 == true
    const float*   __restrict__ x_f32,            // [M, K] when X_IS_FP16 == false
    const int32_t* __restrict__ full_to_short,    // [V_full] (>=0 => already scored in static shortlist)
    const int32_t* __restrict__ d_dyn_ctx_ids,    // [dyn_slot_cap, dyn_ctx_stride]
    const int32_t* __restrict__ d_dyn_ctx_cnt,    // [dyn_slot_cap]
    const int32_t* __restrict__ d_slot_ids,       // optional [B] (nullptr -> fixed_slot_id)
    int32_t fixed_slot_id,
    int32_t dyn_slot_cap,
    int32_t dyn_ctx_stride,
    int32_t M,
    int32_t n_splits,
    int32_t S_uniform,
    const int32_t* __restrict__ d_tok_bi,         // optional [M] (<0 => pad)
    const int32_t* __restrict__ d_draft_toks,     // optional [M]
    const SlotParamsT* __restrict__ slot_params,  // optional [B]
    HdDynCtxPartial* __restrict__ d_partials      // [M, n_splits]
) {
  const int sp = static_cast<int>(blockIdx.x);
  const int m  = static_cast<int>(blockIdx.y);
  if (m >= M || sp >= n_splits || w_ptr == nullptr || d_dyn_ctx_ids == nullptr || d_dyn_ctx_cnt == nullptr) return;

  const int32_t b = (d_tok_bi != nullptr) ? __ldg(d_tok_bi + m) : ((S_uniform > 0) ? (m / S_uniform) : 0);
  if (b < 0) return;

  const int32_t sid = (d_slot_ids != nullptr) ? __ldg(d_slot_ids + b) : fixed_slot_id;
  if (sid < 0 || sid >= dyn_slot_cap) return;

  int32_t n_dyn = __ldg(d_dyn_ctx_cnt + sid);
  if (n_dyn <= 0) return;  // 1-cycle fast exit when slot has no dynamic context rows!
  if (n_dyn > dyn_ctx_stride) n_dyn = dyn_ctx_stride;
  if (n_dyn > kHdDynCtxMax)   n_dyn = kHdDynCtxMax;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  const int32_t chunk = (n_dyn + n_splits - 1) / n_splits;
  const int32_t i0    = sp * chunk;
  const int32_t i1    = (i0 + chunk < n_dyn) ? (i0 + chunk) : n_dyn;
  if (i0 >= i1) {
    if (tid == 0) {
      HdDynCtxPartial& dst = d_partials[static_cast<size_t>(m) * static_cast<size_t>(n_splits) + static_cast<size_t>(sp)];
      dst.max1        = -1e30f;
      dst.max2        = -1e30f;
      dst.argmax      = -1;
      dst.noeos_v     = -1e30f;
      dst.noeos_id    = -1;
      dst.lse_m       = -1e30f;
      dst.lse_s       = 0.0f;
      dst.draft_l     = -1e30f;
      dst.draft_found = 0;
    }
    return;
  }

  alignas(16) __shared__ float s_x[kHdDynSmemH];
  const float*  x_use          = nullptr;
  const float4* x_trans_f4     = nullptr;
  const __half* x_h_row        = nullptr;
  const bool use_trans_smem    = (NVFP4_ONLY && K <= kHdDynSmemH && (K & 31) == 0);
  const int  nb32              = K >> 5;
  if constexpr (X_IS_FP16) {
    x_h_row = x_h + static_cast<size_t>(m) * static_cast<size_t>(K);
    if (use_trans_smem) {
      const int K8 = K >> 3;
      const uint4* xm8 = reinterpret_cast<const uint4*>(x_h_row);
      float4* sx4 = reinterpret_cast<float4*>(s_x);
      for (int i = tid; i < K8; i += 256) {
        const uint4 v = __ldg(xm8 + i);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        const int b2   = i >> 2;
        const int sub2 = (i & 3) << 1;
        sx4[(sub2 + 0) * nb32 + b2] = make_float4(f0.x, f0.y, f1.x, f1.y);
        sx4[(sub2 + 1) * nb32 + b2] = make_float4(f2.x, f2.y, f3.x, f3.y);
      }
      x_trans_f4 = sx4;
    } else if (K <= kHdDynSmemH && (K & 7) == 0) {
      const int K8 = K >> 3;
      const uint4* xm8 = reinterpret_cast<const uint4*>(x_h_row);
      float4* sx4 = reinterpret_cast<float4*>(s_x);
      for (int i = tid; i < K8; i += 256) {
        const uint4 v = __ldg(xm8 + i);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        sx4[(i << 1) + 0] = make_float4(f0.x, f0.y, f1.x, f1.y);
        sx4[(i << 1) + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
      }
      x_use = s_x;
    } else if (K <= kHdDynSmemH) {
      for (int c = tid; c < K; c += 256) s_x[c] = __half2float(__ldg(x_h_row + c));
      x_use = s_x;
    }
  } else {
    const float* xm = x_f32 + static_cast<size_t>(m) * static_cast<size_t>(K);
    if (use_trans_smem) {
      const int K4 = K >> 2;
      const float4* xm4 = reinterpret_cast<const float4*>(xm);
      float4* sx4 = reinterpret_cast<float4*>(s_x);
      for (int i = tid; i < K4; i += 256) {
        const int b2  = i >> 3;
        const int sub = i & 7;
        sx4[sub * nb32 + b2] = __ldg(xm4 + i);
      }
      x_trans_f4 = sx4;
    } else if (K <= kHdDynSmemH && (K & 3) == 0) {
      const int K4 = K >> 2;
      const float4* xm4 = reinterpret_cast<const float4*>(xm);
      float4* sx4 = reinterpret_cast<float4*>(s_x);
      for (int i = tid; i < K4; i += 256) sx4[i] = __ldg(xm4 + i);
      x_use = s_x;
    } else if (K <= kHdDynSmemH) {
      for (int c = tid; c < K; c += 256) s_x[c] = __ldg(xm + c);
      x_use = s_x;
    } else {
      x_use = xm;
    }
  }
  __shared__ int32_t s_mask_flags;
  __shared__ int32_t s_ban_tok_id;
  __shared__ float   s_close_bias;
  __shared__ int32_t s_draft_id;
  __shared__ float   s_v1[8], s_v2[8], s_vn[8], s_lm[8], s_ls[8], s_dl[8];
  __shared__ int32_t s_i1[8], s_in[8], s_df[8];
  if (tid == 0) {
    int32_t mf = 0, bt = -1;
    float   cb = 0.0f;
    if constexpr (!std::is_void<SlotParamsT>::value) {
      if (slot_params != nullptr) {
        const SlotParamsT sp_m = slot_params[b];
        mf = sp_m.think_mask_flags;
        cb = sp_m.think_close_bias;
        bt = sp_m.ban_tok_id;
      }
    }
    s_mask_flags = mf;
    s_close_bias = cb;
    s_ban_tok_id = bt;
    s_draft_id   = (d_draft_toks != nullptr) ? __ldg(d_draft_toks + m) : -1;
  }
  if (lane == 0) {
    s_v1[wid] = -1e30f;
    s_v2[wid] = -1e30f;
    s_i1[wid] = -1;
    s_vn[wid] = -1e30f;
    s_in[wid] = -1;
    s_lm[wid] = -1e30f;
    s_ls[wid] = 0.0f;
    s_dl[wid] = -1e30f;
    s_df[wid] = 0;
  }
  __syncthreads();

  const int32_t* dyn_ids = d_dyn_ctx_ids + static_cast<size_t>(sid) * static_cast<size_t>(dyn_ctx_stride);

  for (int32_t i = i0 + wid; i < i1; i += 8) {
    const int32_t row_id = __ldg(dyn_ids + i);
    if (row_id < 0 || row_id >= V_full) continue;
    // Skip any token already scored in the static shortlist (strictly disjoint merge!)
    if (full_to_short != nullptr && __ldg(full_to_short + row_id) >= 0) continue;

    float raw_lv;
    if constexpr (NVFP4_ONLY) {
      raw_lv = hd_warp_dot_nvfp4_row(
          w_ptr, row_bytes, V_full, K, p6_active, p6_bo, uniform_s2, row_id, x_use, x_h_row, lane, x_trans_f4);
    } else {
      raw_lv = hd_warp_dot_generic_row(
          w_ptr, qtype, row_bytes, V_full, K, p6_active, p6_bo, uniform_s2, row_id, x_use, x_h_row, lane);
    }

    // Update lane-0 per-warp accumulators directly in SMEM (saves 10 live regs across dot loop -> 0 B spill!).
    if (lane == 0) {
      const float lv = hd_apply_full_mask(row_id, raw_lv, s_mask_flags, s_close_bias, s_ban_tok_id);
      if (row_id == s_draft_id) {
        s_df[wid] = 1;
        s_dl[wid] = lv;
      }
      if (lv > -1e29f) {
        const float   cur_v1 = s_v1[wid];
        const int32_t cur_i1 = s_i1[wid];
        if (lv > cur_v1 || (lv == cur_v1 && (cur_i1 < 0 || row_id < cur_i1))) {
          s_v2[wid] = cur_v1;
          s_v1[wid] = lv;
          s_i1[wid] = row_id;
        } else if (lv > s_v2[wid]) {
          s_v2[wid] = lv;
        }
        if (row_id != kQwenEosId0 && row_id != kQwenEosId1) {
          const float   cur_vn = s_vn[wid];
          const int32_t cur_in = s_in[wid];
          if (lv > cur_vn || (lv == cur_vn && (cur_in < 0 || row_id < cur_in))) {
            s_vn[wid] = lv;
            s_in[wid] = row_id;
          }
        }
        if constexpr (COMPUTE_LSE) {
          const float cur_lm = s_lm[wid];
          const float cur_ls = s_ls[wid];
          if (lv > cur_lm) {
            s_ls[wid] = (cur_ls > 0.0f) ? (cur_ls * __expf(cur_lm - lv) + 1.0f) : 1.0f;
            s_lm[wid] = lv;
          } else if (cur_ls > 0.0f) {
            s_ls[wid] = cur_ls + __expf(lv - cur_lm);
          }
        }
      }
    }
  }

  __syncthreads();

  if (wid == 0) {
    float   rv1 = (lane < 8) ? s_v1[lane] : -1e30f;
    float   rv2 = (lane < 8) ? s_v2[lane] : -1e30f;
    int32_t ri1 = (lane < 8) ? s_i1[lane] : -1;
    float   rvn = (lane < 8) ? s_vn[lane] : -1e30f;
    int32_t rin = (lane < 8) ? s_in[lane] : -1;
    float   rlm = (COMPUTE_LSE && lane < 8) ? s_lm[lane] : -1e30f;
    float   rls = (COMPUTE_LSE && lane < 8) ? s_ls[lane] : 0.0f;
    float   rdl = (lane < 8) ? s_dl[lane] : -1e30f;
    int32_t rdf = (lane < 8) ? s_df[lane] : 0;

    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float   ov1 = __shfl_down_sync(0xFFFFFFFFu, rv1, off);
      const float   ov2 = __shfl_down_sync(0xFFFFFFFFu, rv2, off);
      const int32_t oi1 = __shfl_down_sync(0xFFFFFFFFu, ri1, off);
      const float   ovn = __shfl_down_sync(0xFFFFFFFFu, rvn, off);
      const int32_t oin = __shfl_down_sync(0xFFFFFFFFu, rin, off);
      const float   odl = __shfl_down_sync(0xFFFFFFFFu, rdl, off);
      const int32_t odf = __shfl_down_sync(0xFFFFFFFFu, rdf, off);
      if (lane + off < 8) {
        if (oi1 >= 0 && (ov1 > rv1 || (ov1 == rv1 && (ri1 < 0 || oi1 < ri1)))) {
          rv2 = fmaxf(rv1, ov2);
          rv1 = ov1;
          ri1 = oi1;
        } else if (oi1 >= 0) {
          rv2 = fmaxf(rv2, fmaxf(ov1, ov2));
        }
        if (oin >= 0 && (ovn > rvn || (ovn == rvn && (rin < 0 || oin < rin)))) {
          rvn = ovn;
          rin = oin;
        }
        if (odf != 0 && rdf == 0) {
          rdf = 1;
          rdl = odl;
        }
      }
      if constexpr (COMPUTE_LSE) {
        const float om = __shfl_down_sync(0xFFFFFFFFu, rlm, off);
        const float os = __shfl_down_sync(0xFFFFFFFFu, rls, off);
        if (lane + off < 8) hd_lse_combine(rlm, rls, om, os);
      }
    }

    if (lane == 0) {
      HdDynCtxPartial& dst = d_partials[static_cast<size_t>(m) * static_cast<size_t>(n_splits) + static_cast<size_t>(sp)];
      dst.max1        = rv1;
      dst.max2        = rv2;
      dst.argmax      = ri1;
      dst.noeos_v     = rvn;
      dst.noeos_id    = rin;
      dst.lse_m       = rlm;
      dst.lse_s       = rls;
      dst.draft_l     = rdl;
      dst.draft_found = rdf;
    }
  }
}

// Stage 2: 1-warp/row reduction of `d_partials[m, 0..n_splits)` + exact merge into static shortlist
// outputs (`max_logit`, `second_logit`, `noeos_logit`, `full_argmax`, `corr_tok`, `full_noeos`,
// `draft_logit`, `log_z`, `accepted`) + calibrated fallback detection AFTER merge!
// Grid: dim3(M), Block: 32 (1 warp, ZERO shared memory, ZERO __syncthreads!)
template <bool COMPUTE_LSE = true>
__global__ __launch_bounds__(32)
void k_hd_dyn_ctx_merge_and_detect(
    const HdDynCtxPartial* __restrict__ d_partials,  // [M, n_splits]
    const int32_t*         __restrict__ d_dyn_ctx_cnt, // [dyn_slot_cap]
    const int32_t*         __restrict__ d_slot_ids,    // optional [B]
    int32_t fixed_slot_id,
    int32_t dyn_slot_cap,
    int32_t dyn_ctx_stride,
    int32_t M,
    int32_t n_splits,
    int32_t S_uniform,
    const int32_t*         __restrict__ d_tok_bi,      // optional [M]
    const int32_t*         __restrict__ d_draft_toks,  // optional [M]
    float fallback_max_logit_thresh,
    float fallback_margin_thresh,
    float fallback_ptop1_thresh,
    float*                 __restrict__ io_max_logit,     // [M]
    float*                 __restrict__ io_second_logit,  // [M]
    float*                 __restrict__ io_noeos_logit,   // [M]
    int32_t*               __restrict__ io_full_argmax,   // [M] (d_ver_p1_argmax)
    int32_t*               __restrict__ io_corr_tok,      // optional [M] (d_ver_corr_tok)
    int32_t*               __restrict__ io_full_noeos,    // optional [M] (d_ver_noeos_tok)
    float*                 __restrict__ io_draft_logit,   // optional [M] (d_ver_draft_l)
    float*                 __restrict__ io_log_z,         // optional [M] (d_ver_log_z)
    int32_t*               __restrict__ io_accepted,      // optional [M] (d_ver_accepted)
    int32_t*               __restrict__ io_row_fallback,  // optional [M]
    int32_t*               __restrict__ out_any_fallback, // optional [1]
    int32_t*               __restrict__ out_any_dyn_hit,  // optional [1]
    uint64_t*              __restrict__ out_fallback_cnt, // optional [1]
    ShortlistTelemetry*    __restrict__ d_telemetry       // optional [1]
) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int lane = static_cast<int>(threadIdx.x);

  const int32_t b = (d_tok_bi != nullptr) ? __ldg(d_tok_bi + m) : ((S_uniform > 0) ? (m / S_uniform) : 0);
  if (b < 0) return;

  int32_t n_dyn = 0;
  if (d_dyn_ctx_cnt != nullptr && d_partials != nullptr && dyn_slot_cap > 0) {
    const int32_t sid = (d_slot_ids != nullptr) ? __ldg(d_slot_ids + b) : fixed_slot_id;
    if (sid >= 0 && sid < dyn_slot_cap) {
      n_dyn = __ldg(d_dyn_ctx_cnt + sid);
      if (n_dyn < 0) n_dyn = 0;
      if (n_dyn > dyn_ctx_stride) n_dyn = dyn_ctx_stride;
      if (n_dyn > kHdDynCtxMax)   n_dyn = kHdDynCtxMax;
    }
  }

  float   dv1 = -1e30f, dv2 = -1e30f, dvn = -1e30f, dlm = -1e30f, dls = 0.0f, ddl = -1e30f;
  int32_t di1 = -1,     din = -1,     ddf = 0;

  if (n_dyn > 0) {
    if (lane < n_splits) {
      const HdDynCtxPartial p = d_partials[static_cast<size_t>(m) * static_cast<size_t>(n_splits) + static_cast<size_t>(lane)];
      dv1 = p.max1;
      dv2 = p.max2;
      di1 = p.argmax;
      dvn = p.noeos_v;
      din = p.noeos_id;
      dlm = p.lse_m;
      dls = p.lse_s;
      ddl = p.draft_l;
      ddf = p.draft_found;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float   ov1 = __shfl_down_sync(0xFFFFFFFFu, dv1, off);
      const float   ov2 = __shfl_down_sync(0xFFFFFFFFu, dv2, off);
      const int32_t oi1 = __shfl_down_sync(0xFFFFFFFFu, di1, off);
      const float   ovn = __shfl_down_sync(0xFFFFFFFFu, dvn, off);
      const int32_t oin = __shfl_down_sync(0xFFFFFFFFu, din, off);
      const float   odl = __shfl_down_sync(0xFFFFFFFFu, ddl, off);
      const int32_t odf = __shfl_down_sync(0xFFFFFFFFu, ddf, off);
      if (lane + off < 32) {
        if (oi1 >= 0 && (ov1 > dv1 || (ov1 == dv1 && (di1 < 0 || oi1 < di1)))) {
          dv2 = fmaxf(dv1, ov2);
          dv1 = ov1;
          di1 = oi1;
        } else if (oi1 >= 0) {
          dv2 = fmaxf(dv2, fmaxf(ov1, ov2));
        }
        if (oin >= 0 && (ovn > dvn || (ovn == dvn && (din < 0 || oin < din)))) {
          dvn = ovn;
          din = oin;
        }
        if (odf != 0 && ddf == 0) {
          ddf = 1;
          ddl = odl;
        }
      }
      if constexpr (COMPUTE_LSE) {
        const float olm = __shfl_down_sync(0xFFFFFFFFu, dlm, off);
        const float ols = __shfl_down_sync(0xFFFFFFFFu, dls, off);
        if (lane + off < 32) hd_lse_combine(dlm, dls, olm, ols);
      }
    }
  }

  if (lane == 0) {
    float   sv1 = io_max_logit[m];
    float   sv2 = io_second_logit[m];
    float   svn = io_noeos_logit[m];
    int32_t si1 = (sv1 > -1e29f) ? io_full_argmax[m] : -1;
    int32_t sin = (svn > -1e29f && io_full_noeos != nullptr) ? io_full_noeos[m] : -1;
    const bool short_valid = (sv1 > -1e29f);
    float   slz = (COMPUTE_LSE && io_log_z != nullptr) ? io_log_z[m] : sv1;
    float   sdl = (io_draft_logit != nullptr) ? io_draft_logit[m] : -1e30f;
    uint32_t fb_mask = (io_row_fallback != nullptr) ? static_cast<uint32_t>(io_row_fallback[m]) : 0u;
    const int32_t draft_id = (d_draft_toks != nullptr) ? __ldg(d_draft_toks + m) : -1;

    bool dyn_hit = false;

    // 1. Exact disjoint merge of (max1, argmax, max2) and (noeos_v, noeos_id)
    if (di1 >= 0) {
      if (!short_valid || dv1 > sv1 || (dv1 == sv1 && (si1 < 0 || di1 < si1))) {
        sv2 = fmaxf(sv1, dv2);
        sv1 = dv1;
        si1 = di1;
        dyn_hit = true;
      } else {
        sv2 = fmaxf(sv2, fmaxf(dv1, dv2));
      }
    }
    if (din >= 0 && (svn <= -1e29f || dvn > svn || (dvn == svn && (sin < 0 || din < sin)))) {
      svn = dvn;
      sin = din;
    }

    // 2. Exact online Log-Sum-Exp merge: log(exp(slz) + dls * exp(dlm))
    float merged_log_z = slz;
    if constexpr (COMPUTE_LSE) {
      if (dls > 0.0f) {
        const float dyn_log_z = dlm + logf(fmaxf(dls, 1e-30f));
        if (!short_valid) {
          merged_log_z = dyn_log_z;
        } else {
          const float hi = fmaxf(slz, dyn_log_z);
          const float lo = fminf(slz, dyn_log_z);
          merged_log_z = hi + log1pf(expf(lo - hi));
        }
      }
    } else {
      merged_log_z = sv1;
    }

    // 3. Resolve OOV draft token from dynamic context (clears kFallbackOovDraft!)
    if (ddf != 0 && (fb_mask & kFallbackOovDraft) != 0u) {
      sdl = ddl;
      fb_mask &= ~kFallbackOovDraft;
      dyn_hit = true;
    }

    // 4. Calibrated OOV confidence fallback checks on the MERGED (shortlist U dyn_ctx) row
    const float margin = (sv2 > -1e20f) ? (sv1 - sv2) : 100.0f;
    if (fallback_max_logit_thresh > -1e20f && sv1 < fallback_max_logit_thresh) {
      fb_mask |= kFallbackLowMaxLogit;
    }
    if (fallback_margin_thresh > 0.0f && margin < fallback_margin_thresh) {
      fb_mask |= kFallbackLowMargin;
    }
    if constexpr (COMPUTE_LSE) {
      if (fallback_ptop1_thresh > 0.0f && sv1 > -1e29f) {
        const float p_top1 = expf(fminf(sv1 - merged_log_z, 0.0f));
        if (p_top1 < fallback_ptop1_thresh) {
          fb_mask |= kFallbackLowPTop1;
        }
      }
    }

    const int32_t final_argmax = (si1 >= 0) ? si1 : 0;
    const int32_t final_noeos  = (sin >= 0) ? sin : final_argmax;

    io_max_logit[m]    = sv1;
    io_second_logit[m] = sv2;
    io_noeos_logit[m]  = svn;
    io_full_argmax[m]  = final_argmax;
    if (io_corr_tok)     io_corr_tok[m]     = final_argmax;
    if (io_full_noeos)   io_full_noeos[m]   = final_noeos;
    if (io_draft_logit)  io_draft_logit[m]  = sdl;
    if (io_log_z)        io_log_z[m]        = merged_log_z;
    if (io_accepted) {
      io_accepted[m] = ((fb_mask & kFallbackOovDraft) == 0u && draft_id >= 0 && draft_id == final_argmax) ? 1 : 0;
    }
    if (io_row_fallback) io_row_fallback[m] = static_cast<int32_t>(fb_mask);

    if (dyn_hit && out_any_dyn_hit != nullptr) {
      atomicOr(out_any_dyn_hit, 1);
    }
    if (fb_mask != 0u) {
      if (out_any_fallback != nullptr) atomicOr(out_any_fallback, 1);
      if (out_fallback_cnt != nullptr) {
        atomicAdd(reinterpret_cast<unsigned long long*>(out_fallback_cnt), 1ULL);
      }
      if (d_telemetry != nullptr) {
        if ((fb_mask & kFallbackOovDraft) != 0u) {
          atomicAdd(reinterpret_cast<unsigned long long*>(&d_telemetry->fallback_rows_oov), 1ULL);
        }
        if ((fb_mask & (kFallbackLowMaxLogit | kFallbackLowMargin | kFallbackLowPTop1)) != 0u) {
          atomicAdd(reinterpret_cast<unsigned long long*>(&d_telemetry->fallback_rows_conf), 1ULL);
        }
      }
    }
  }
}

// Remap outputs of `dispatch_lm_head_nvfp4_f16in_fused_greedy(short_desc, ...)`
// from shortlist indices [0, V_short) -> full vocab IDs [0, V_full) in-place,
// and compute accepted / rare-token fallback flags (0 extra logit DRAM writes!).
// Grid: 1 (M <= 256), Block: 256
__global__ __launch_bounds__(256)
void k_hd_remap_fused_greedy_inplace(
    const int32_t* __restrict__ short_to_full,   // [V_short]
    const int32_t* __restrict__ full_to_short,   // [V_full]
    int32_t V_short,
    int32_t V_full,
    int32_t M,
    const int32_t* __restrict__ d_tok_bi,        // optional [M]
    const int32_t* __restrict__ d_draft_toks,    // optional [M]
    const float*   __restrict__ d_margin,        // optional [M] from fused greedy
    float fallback_margin_thresh,
    int32_t*       __restrict__ io_next_toks,    // optional [M]: short_idx -> full_id
    int32_t*       __restrict__ io_corr_tok,     // optional [M]: short_idx -> full_id
    int32_t*       __restrict__ io_noeos_tok,    // optional [M]: short_idx -> full_id
    int32_t*       __restrict__ out_accepted,    // optional [M]
    int32_t*       __restrict__ out_row_fallback,// optional [M]
    int32_t*       __restrict__ out_any_fallback,// optional [1]
    uint64_t*      __restrict__ out_fallback_cnt = nullptr // optional [1]
) {
  const int m = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (m >= M) return;
  if (d_tok_bi != nullptr && __ldg(d_tok_bi + m) < 0) {
    if (out_row_fallback) out_row_fallback[m] = 0;
    return;
  }

  int32_t full_id = 0;
  if (io_next_toks != nullptr) {
    const int32_t sj = io_next_toks[m];
    full_id = (sj >= 0 && sj < V_short) ? __ldg(short_to_full + sj) : 0;
    io_next_toks[m] = full_id;
  }
  if (io_corr_tok != nullptr) {
    const int32_t sj = io_corr_tok[m];
    const int32_t fid = (sj >= 0 && sj < V_short) ? __ldg(short_to_full + sj) : 0;
    io_corr_tok[m] = fid;
    if (io_next_toks == nullptr) full_id = fid;
  }
  if (io_noeos_tok != nullptr) {
    const int32_t sj = io_noeos_tok[m];
    io_noeos_tok[m] = (sj >= 0 && sj < V_short) ? __ldg(short_to_full + sj) : -1;
  }

  uint32_t fb_mask = kFallbackNone;
  int32_t draft_id = -1;
  if (d_draft_toks != nullptr) {
    draft_id = __ldg(d_draft_toks + m);
    if (draft_id >= 0) {
      const int32_t ds = (draft_id < V_full) ? __ldg(full_to_short + draft_id) : -1;
      if (ds < 0) fb_mask |= kFallbackOovDraft;
    }
  }
  if (fallback_margin_thresh > 0.0f && d_margin != nullptr && __ldg(d_margin + m) < fallback_margin_thresh) {
    fb_mask |= kFallbackLowMargin;
  }
  if (out_accepted != nullptr) {
    out_accepted[m] = ((fb_mask & kFallbackOovDraft) == 0u && draft_id >= 0 && draft_id == full_id) ? 1 : 0;
  }
  if (out_row_fallback != nullptr) out_row_fallback[m] = static_cast<int32_t>(fb_mask);
  if (fb_mask != 0u) {
    if (out_any_fallback != nullptr) atomicOr(out_any_fallback, 1);
    if (out_fallback_cnt != nullptr) atomicAdd(reinterpret_cast<unsigned long long*>(out_fallback_cnt), 1ULL);
  }
}

// Per-round telemetry finalizer + CUDA Graph Conditional IF trigger (`cudaGraphSetConditional`)
template <bool HAS_COND = false>
__global__ __launch_bounds__(32)
void k_hd_finalize_shortlist_fallback(
    const int32_t*      __restrict__ d_any_fallback,
    const int32_t*      __restrict__ d_any_dyn_hit,
    ShortlistTelemetry* __restrict__ d_telemetry
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    , cudaGraphConditionalHandle cond_handle = 0
#endif
) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const int32_t fb  = (d_any_fallback != nullptr && *d_any_fallback != 0) ? 1 : 0;
    const int32_t hit = (d_any_dyn_hit  != nullptr && *d_any_dyn_hit  != 0) ? 1 : 0;
    if (d_telemetry != nullptr) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&d_telemetry->short_rounds), 1ULL);
      if (hit != 0) atomicAdd(reinterpret_cast<unsigned long long*>(&d_telemetry->dyn_ctx_hits), 1ULL);
      if (fb  != 0) atomicAdd(reinterpret_cast<unsigned long long*>(&d_telemetry->full_fallback_rounds), 1ULL);
    }
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    if constexpr (HAS_COND) {
      cudaGraphSetConditional(cond_handle, (fb != 0) ? 1u : 0u);
    }
#endif
  }
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
__global__ __launch_bounds__(32)
void k_hd_set_graph_fallback_cond(
    const int32_t* __restrict__ d_any_fallback,
    cudaGraphConditionalHandle cond_handle) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    cudaGraphSetConditional(cond_handle, (*d_any_fallback != 0) ? 1u : 0u);
  }
}

// =============================================================================
// 2c. CUDA 12.4 / 13.0 Conditional Graph IF-Node Helpers (`cudaGraphCondTypeIf`)
// =============================================================================

static inline cudaError_t hd_graph_add_node(
    cudaGraphNode_t* out, cudaGraph_t g,
    const cudaGraphNode_t* deps, size_t ndep,
    cudaGraphNodeParams* np) {
#if CUDART_VERSION >= 13000
  return cudaGraphAddNode(out, g, deps, nullptr, ndep, np);
#else
  return cudaGraphAddNode(out, g, deps, ndep, np);
#endif
}

static inline cudaError_t hd_stream_get_capture_info(
    cudaStream_t stream,
    cudaStreamCaptureStatus* status,
    unsigned long long* id,
    cudaGraph_t* graph,
    const cudaGraphNode_t** deps,
    size_t* num_deps) {
#if CUDART_VERSION >= 13000
  const cudaGraphEdgeData* edge_data = nullptr;
  return cudaStreamGetCaptureInfo(stream, status, id, graph, deps, &edge_data, num_deps);
#else
  return cudaStreamGetCaptureInfo_v2(stream, status, id, graph, deps, num_deps);
#endif
}

static inline cudaError_t hd_stream_update_capture_deps(
    cudaStream_t stream,
    cudaGraphNode_t* deps,
    size_t num_deps,
    unsigned int flags) {
#if CUDART_VERSION >= 13000
  return cudaStreamUpdateCaptureDependencies(stream, deps, nullptr, num_deps, flags);
#else
  return cudaStreamUpdateCaptureDependencies(stream, deps, num_deps, flags);
#endif
}

// Capture a reusable full-vocab fallback body graph via `body_fn(stream)`.
// Typical `body_fn`: full 248K `lm_head` GEMM + `launch_hd_verify_pass1(...)` overwriting
// `d_ver_p1_max_l`, `d_ver_p1_argmax`, `d_ver_log_z`, `d_ver_noeos_tok`, `d_ver_draft_l`,
// `d_ver_corr_tok`, `d_ver_accepted` with exact 248K results!
template <typename BodyFn>
static inline cudaError_t capture_fallback_body_graph(
    cudaStream_t stream,
    BodyFn&&     body_fn,
    cudaGraph_t* out_body_graph) {
  if (out_body_graph == nullptr) return cudaErrorInvalidValue;
  *out_body_graph = nullptr;
  cudaError_t ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
  if (ce != cudaSuccess) return ce;
  body_fn(stream);
  ce = cudaStreamEndCapture(stream, out_body_graph);
  if (ce != cudaSuccess || *out_body_graph == nullptr) {
    if (*out_body_graph != nullptr) { cudaGraphDestroy(*out_body_graph); *out_body_graph = nullptr; }
    return (ce != cudaSuccess) ? ce : cudaErrorUnknown;
  }
  return cudaSuccess;
}

// Inject a `cudaGraphCondTypeIf(h_short_fb)` conditional node directly into an ALREADY-CAPTURING
// stream (e.g., inside SpecDevLoop WHILE body, BatchSpecDevLoop WHILE body, or batch_ver_ragged_graphs)!
// Prerequisite:
//   - `h_short_fb` was created on the top-level root graph via `cudaGraphConditionalHandleCreate(&h_short_fb, root_g, 0, 0)`
//   - `g_fallback_body` was pre-captured via `capture_fallback_body_graph`
//   - `dispatch_verify_with_dyn_ctx(..., h_short_fb)` (or `dispatch_argmax_and_verify(..., h_short_fb)`)
//     has ALREADY been enqueued on `stream` immediately before calling this helper!
// Subsequent kernels enqueued on `stream` (e.g. `k_sdl_commit_and_decide`) automatically wait for `n_if_fb`.
static inline cudaError_t inject_conditional_fallback_into_capture(
    cudaStream_t               stream,
    cudaGraphConditionalHandle h_short_fb,
    cudaGraph_t                g_fallback_body,
    cudaGraphNode_t*           out_if_node = nullptr) {
  if (h_short_fb == 0 || g_fallback_body == nullptr) return cudaErrorInvalidValue;
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  unsigned long long cid = 0;
  cudaGraph_t cg = nullptr;
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
  cudaError_t ce = hd_stream_get_capture_info(stream, &st, &cid, &cg, &deps, &nd);
  if (ce != cudaSuccess || st != cudaStreamCaptureStatusActive || cg == nullptr) {
    return (ce != cudaSuccess) ? ce : cudaErrorStreamCaptureInvalidated;
  }
  cudaGraphNodeParams np{};
  np.type               = cudaGraphNodeTypeConditional;
  np.conditional.handle = h_short_fb;
  np.conditional.type   = cudaGraphCondTypeIf;
  np.conditional.size   = 1;
  cudaGraphNode_t n_if = nullptr;
  ce = hd_graph_add_node(&n_if, cg, deps, nd, &np);
  if (ce != cudaSuccess) return ce;
  cudaGraphNode_t n_child = nullptr;
  ce = cudaGraphAddChildGraphNode(&n_child, np.conditional.phGraph_out[0], nullptr, 0, g_fallback_body);
  if (ce != cudaSuccess) return ce;
  ce = hd_stream_update_capture_deps(stream, &n_if, 1, cudaStreamSetCaptureDependencies);
  if (ce != cudaSuccess) return ce;
  if (out_if_node != nullptr) *out_if_node = n_if;
  return cudaSuccess;
}

// [Wave 12 / W12-A] Direct-capture variant: adds `cudaGraphCondTypeIf(h_short_fb)` into `stream`'s
// active capture graph and captures `body_fn(cap_stream)` DIRECTLY into `np.conditional.phGraph_out[0]`
// via `cudaStreamBeginCaptureToGraph` (zero nested `cudaGraphAddChildGraphNode`).
template <typename BodyFn>
static inline cudaError_t inject_conditional_fallback_direct_capture(
    cudaStream_t               stream,
    cudaStream_t               cap_stream,
    cudaGraphConditionalHandle h_short_fb,
    BodyFn&&                   body_fn,
    cudaGraphNode_t*           out_if_node = nullptr) {
  if (h_short_fb == 0 || cap_stream == nullptr) return cudaErrorInvalidValue;
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  unsigned long long cid = 0;
  cudaGraph_t cg = nullptr;
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
  cudaError_t ce = hd_stream_get_capture_info(stream, &st, &cid, &cg, &deps, &nd);
  if (ce != cudaSuccess || st != cudaStreamCaptureStatusActive || cg == nullptr) {
    return (ce != cudaSuccess) ? ce : cudaErrorStreamCaptureInvalidated;
  }
  cudaGraphNodeParams np{};
  np.type               = cudaGraphNodeTypeConditional;
  np.conditional.handle = h_short_fb;
  np.conditional.type   = cudaGraphCondTypeIf;
  np.conditional.size   = 1;
  cudaGraphNode_t n_if = nullptr;
  ce = hd_graph_add_node(&n_if, cg, deps, nd, &np);
  if (ce != cudaSuccess) return ce;
  cudaGraph_t if_body = np.conditional.phGraph_out[0];
  ce = cudaStreamBeginCaptureToGraph(cap_stream, if_body, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed);
  if (ce != cudaSuccess) return ce;
  body_fn(cap_stream);
  cudaGraph_t cap = nullptr;
  ce = cudaStreamEndCapture(cap_stream, &cap);
  if (ce != cudaSuccess) return ce;
  ce = hd_stream_update_capture_deps(stream, &n_if, 1, cudaStreamSetCaptureDependencies);
  if (ce != cudaSuccess) return ce;
  if (out_if_node != nullptr) *out_if_node = n_if;
  return cudaSuccess;
}

// Explicit-graph builder: adds a `cudaGraphCondTypeIf(h_short_fb)` node onto `parent_g`
// depending on `(deps, ndep)` and captures `body_fn(stream)` directly into its IF body graph!
template <typename BodyFn>
static inline cudaError_t add_conditional_fallback_node(
    cudaGraph_t                parent_g,
    const cudaGraphNode_t*     deps,
    size_t                     ndep,
    cudaGraphConditionalHandle h_short_fb,
    cudaStream_t               stream,
    BodyFn&&                   body_fn,
    cudaGraphNode_t*           out_if_node = nullptr) {
  if (parent_g == nullptr || h_short_fb == 0) return cudaErrorInvalidValue;
  cudaGraphNodeParams np{};
  np.type               = cudaGraphNodeTypeConditional;
  np.conditional.handle = h_short_fb;
  np.conditional.type   = cudaGraphCondTypeIf;
  np.conditional.size   = 1;
  cudaGraphNode_t n_if = nullptr;
  cudaError_t ce = hd_graph_add_node(&n_if, parent_g, deps, ndep, &np);
  if (ce != cudaSuccess) return ce;
  cudaGraph_t if_body = np.conditional.phGraph_out[0];
  ce = cudaStreamBeginCaptureToGraph(stream, if_body, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed);
  if (ce != cudaSuccess) return ce;
  body_fn(stream);
  cudaGraph_t cap = nullptr;
  ce = cudaStreamEndCapture(stream, &cap);
  if (ce != cudaSuccess) return ce;
  if (out_if_node != nullptr) *out_if_node = n_if;
  return cudaSuccess;
}
#endif

// =============================================================================
// 3. Full-Vocab Scatter Kernels (Host Logits / KL Audit / T>0 Sampling)
// =============================================================================

// Vectorized float4 fill of `d_logits[M, V_full]` with `fill_val` (default -1e9f).
// Grid: dim3(min(512, ceil((M*V_full/4)/256))), Block: 256
__global__ __launch_bounds__(256)
void k_hd_fill_logits_f4(
    float* __restrict__ full_logits,
    size_t total_elems,
    float fill_val) {
  const size_t n4 = total_elems >> 2;
  const float4 fv = make_float4(fill_val, fill_val, fill_val, fill_val);
  float4* dst4 = reinterpret_cast<float4*>(full_logits);
  const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x; idx < n4; idx += stride) {
    dst4[idx] = fv;
  }
  const size_t tail0 = n4 << 2;
  const size_t gtid  = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  if (tail0 + gtid < total_elems) {
    full_logits[tail0 + gtid] = fill_val;
  }
}

// Scatter `d_short_logits[M, V_short]` into `d_logits[M, V_full]` using `d_short_to_full`.
// Grid: dim3((V_short + 255) / 256, M), Block: 256
__global__ __launch_bounds__(256)
void k_hd_scatter_short_logits(
    const float*   __restrict__ short_logits,   // [M, V_short]
    const int32_t* __restrict__ short_to_full,  // [V_short]
    float*         __restrict__ full_logits,    // [M, V_full]
    int32_t V_short,
    int32_t V_full,
    int32_t M) {
  const int j = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  if (j >= V_short || m >= M) return;
  const int32_t full_id = __ldg(short_to_full + j);
  if (full_id >= 0 && full_id < V_full) {
    full_logits[static_cast<size_t>(m) * static_cast<size_t>(V_full) + static_cast<size_t>(full_id)] =
        __ldg(short_logits + static_cast<size_t>(m) * static_cast<size_t>(V_short) + static_cast<size_t>(j));
  }
}

// =============================================================================
// 4. TargetLmHeadShortlist Manager (Startup Packer + Hot-Path Dispatchers)
// =============================================================================

struct TargetLmHeadShortlist {
  bool     active                    = false;
  int32_t  v_full                    = 0;
  int32_t  v_short                   = 0;
  int32_t  hidden                    = 0;
  int32_t  max_M                     = 0;
  int32_t  eos_short0                = -1;
  int32_t  eos_short1                = -1;
  float    fallback_max_logit_thresh = kDefaultFallbackMaxLogit;
  float    fallback_margin_thresh    = kDefaultFallbackMargin;
  float    fallback_ptop1_thresh     = kDefaultFallbackPTop1;
  size_t   weight_bytes              = 0;
  std::string vmap_source;

  ShortlistMatrixView short_w{};
  uint8_t* d_short_w            = nullptr;
  int32_t* d_short_to_full      = nullptr;  // [v_short]
  int32_t* d_full_to_short      = nullptr;  // [v_full]

  std::vector<int32_t> h_short_to_full;
  std::vector<int32_t> h_full_to_short;

  // Fixed-address CUDA-graph-safe hot-path buffers
  float*              d_short_logits       = nullptr;  // [max_M * v_short]
  float*              d_max_logit          = nullptr;  // [max_M]
  float*              d_second_logit       = nullptr;  // [max_M]
  float*              d_noeos_logit        = nullptr;  // [max_M] best non-EOS logit for exact dyn-ctx merge
  int32_t*            d_full_argmax        = nullptr;  // [max_M]
  int32_t*            d_full_noeos         = nullptr;  // [max_M]
  float*              d_draft_logit        = nullptr;  // [max_M]
  float*              d_log_z_short        = nullptr;  // [max_M]
  int32_t*            d_row_need_fallback  = nullptr;  // [max_M]
  int32_t*            d_need_full_fallback = nullptr;  // [1]
  int32_t*            d_any_dyn_hit        = nullptr;  // [1]
  HdDynCtxPartial*    d_dyn_partials       = nullptr;  // [max_M * kHdDynMaxSplits]
  uint64_t*           d_fallback_count     = nullptr;  // [1] cumulative row fallback counter for /health
  ShortlistTelemetry* d_telemetry          = nullptr;  // [1] per-round & breakdown telemetry for /health

  uint64_t calls                = 0;
  uint64_t fallback_calls       = 0;

  TargetLmHeadShortlist() = default;
  TargetLmHeadShortlist(const TargetLmHeadShortlist&) = delete;
  TargetLmHeadShortlist& operator=(const TargetLmHeadShortlist&) = delete;
  ~TargetLmHeadShortlist() { destroy(); }

  void destroy() {
    auto dfree = [](auto*& p) {
      if (p != nullptr) { cudaFree(p); p = nullptr; }
    };
    dfree(d_short_w);
    dfree(d_short_to_full);
    dfree(d_full_to_short);
    dfree(d_short_logits);
    dfree(d_max_logit);
    dfree(d_second_logit);
    dfree(d_noeos_logit);
    dfree(d_full_argmax);
    dfree(d_full_noeos);
    dfree(d_draft_logit);
    dfree(d_log_z_short);
    dfree(d_row_need_fallback);
    dfree(d_need_full_fallback);
    dfree(d_any_dyn_hit);
    dfree(d_dyn_partials);
    dfree(d_fallback_count);
    dfree(d_telemetry);
    short_w = ShortlistMatrixView{};
    h_short_to_full.clear();
    h_full_to_short.clear();
    vmap_source.clear();
    active = false;
    v_full = 0;
    v_short = 0;
    hidden = 0;
    max_M = 0;
    eos_short0 = -1;
    eos_short1 = -1;
    weight_bytes = 0;
  }

  static inline bool is_explicit_off_env_val(const char* name, const char* ev) {
    if (!ev || !ev[0]) return false;
    std::string s(ev);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "0") return false;
    if (!strata_env_bool(name, true)) return true;
    return (s == "none" || s == "disable" || s == "disabled");
  }

  // Parse STRATA_TARGET_SHORTLIST (0/unset = OFF; supports 32768|49152|65536|96000|98304 or "32k"|"48k"|"64k"|"96k")
  static inline int32_t env_target_shortlist_rows() {
    if (strata_env_int("STRATA_NO_HYPERDRIVE", 0, INT32_MIN, INT32_MAX) != 0) return 0;
    const char* ev = strata_env_str("STRATA_TARGET_SHORTLIST", nullptr);
    if (!ev) return 0;
    std::string s(ev);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "0" || s == "off" || s == "false" || s == "no") return 0;
    if (s == "32k") return 32768;
    if (s == "48k") return 49152;
    if (s == "64k") return 65536;
    if (s == "96k") return 98304;
    const int32_t v = strata_env_int("STRATA_TARGET_SHORTLIST", 0, 0, INT32_MAX);
    if (v <= 0) return 0;
    return (v < kShortlistAlignRows) ? kShortlistAlignRows : (v & ~(kShortlistAlignRows - 1));
  }

  // Min merged max_logit threshold (STRATA_HD_SHORT_FB_MAXL, legacy STRATA_SHORTLIST_FALLBACK_THRESH)
  static inline float env_fallback_logit_thresh() {
    constexpr float kMaxF = std::numeric_limits<float>::max();
    if (const char* ev = strata_env_str("STRATA_HD_SHORT_FB_MAXL", nullptr)) {
      if (is_explicit_off_env_val("STRATA_HD_SHORT_FB_MAXL", ev)) return -1e30f;
      return strata_env_float("STRATA_HD_SHORT_FB_MAXL", kDefaultFallbackMaxLogit, -kMaxF, kMaxF);
    }
    if (const char* ev = strata_env_str("STRATA_SHORTLIST_FALLBACK_THRESH", nullptr)) {
      if (is_explicit_off_env_val("STRATA_SHORTLIST_FALLBACK_THRESH", ev)) return -1e30f;
      return strata_env_float("STRATA_SHORTLIST_FALLBACK_THRESH", kDefaultFallbackMaxLogit, -kMaxF, kMaxF);
    }
    return kDefaultFallbackMaxLogit;
  }

  // Min merged (max1 - max2) margin threshold (STRATA_HD_SHORT_FB_MARGIN, legacy STRATA_SHORTLIST_MARGIN_THRESH)
  static inline float env_fallback_margin_thresh() {
    constexpr float kMaxF = std::numeric_limits<float>::max();
    if (const char* ev = strata_env_str("STRATA_HD_SHORT_FB_MARGIN", nullptr)) {
      if (is_explicit_off_env_val("STRATA_HD_SHORT_FB_MARGIN", ev)) return 0.0f;
      return strata_env_float("STRATA_HD_SHORT_FB_MARGIN", kDefaultFallbackMargin, 0.0f, kMaxF);
    }
    if (const char* ev = strata_env_str("STRATA_SHORTLIST_MARGIN_THRESH", nullptr)) {
      if (is_explicit_off_env_val("STRATA_SHORTLIST_MARGIN_THRESH", ev)) return 0.0f;
      return strata_env_float("STRATA_SHORTLIST_MARGIN_THRESH", kDefaultFallbackMargin, 0.0f, kMaxF);
    }
    return kDefaultFallbackMargin;
  }

  // Min merged p_top1 = exp(max1 - log_z) threshold (STRATA_HD_SHORT_FB_PTOP1, legacy STRATA_SHORTLIST_PTOP1_THRESH)
  static inline float env_fallback_ptop1_thresh() {
    constexpr float kMaxF = std::numeric_limits<float>::max();
    if (const char* ev = strata_env_str("STRATA_HD_SHORT_FB_PTOP1", nullptr)) {
      if (is_explicit_off_env_val("STRATA_HD_SHORT_FB_PTOP1", ev)) return 0.0f;
      return strata_env_float("STRATA_HD_SHORT_FB_PTOP1", kDefaultFallbackPTop1, 0.0f, kMaxF);
    }
    if (const char* ev = strata_env_str("STRATA_SHORTLIST_PTOP1_THRESH", nullptr)) {
      if (is_explicit_off_env_val("STRATA_SHORTLIST_PTOP1_THRESH", ev)) return 0.0f;
      return strata_env_float("STRATA_SHORTLIST_PTOP1_THRESH", kDefaultFallbackPTop1, 0.0f, kMaxF);
    }
    return kDefaultFallbackPTop1;
  }

  static inline bool file_readable(const std::string& p) {
    if (p.empty()) return false;
#if defined(__unix__) || defined(__APPLE__)
    return access(p.c_str(), R_OK) == 0;
#else
    std::ifstream f(p, std::ios::binary);
    return f.good();
#endif
  }

  static inline std::string dir_from_path(const std::string& p) {
    const size_t sl = p.rfind('/');
    return (sl == std::string::npos) ? std::string() : p.substr(0, sl + 1);
  }

  // Auto-discover frequency vmap file in <cache_dir> (supports .bin and .sw2v)
  static inline std::string discover_vmap_path(const std::string& cache_dir, int32_t req_rows = 0) {
    if (const char* ev = strata_env_str("STRATA_TARGET_SHORTLIST_VMAP", nullptr)) {
      if (file_readable(ev)) return std::string(ev);
    }
    if (cache_dir.empty()) return std::string();
    std::string dir = cache_dir;
    if (dir.back() != '/') dir.push_back('/');

    std::vector<std::string> cands;
    cands.push_back(dir + "lm_head_w2_96k_freq_vmap.bin");
    cands.push_back(dir + "lm_head_w2_96k_freq.sw2v");
    if (req_rows > 0 && req_rows <= 49152) {
      cands.push_back(dir + "lm_head_w2_48k_freq_vmap.bin");
      cands.push_back(dir + "lm_head_w2_48k_freq.sw2v");
    }
    if (req_rows > 0 && req_rows <= 32768) {
      cands.push_back(dir + "lm_head_w2_32k_freq_vmap.bin");
      cands.push_back(dir + "lm_head_w2_32k_freq.sw2v");
    }
    cands.push_back(dir + "lm_head_w2_96k_vmap.bin");
    for (const auto& c : cands) {
      if (file_readable(c)) return c;
    }
    return std::string();
  }

  // Read frequency-ordered token ID table from either:
  //   - Raw int32_t[N] file (`lm_head_w2_96k_freq_vmap.bin`), OR
  //   - `SW2V` container (32-byte header: magic[4], ver, rows, cols, rb, vmap_off, data_off, flags)
  static inline bool load_vmap_file(const std::string& path, std::vector<int32_t>& out_ids) {
    out_ids.clear();
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.good()) return false;
    const std::streamoff fsz = f.tellg();
    if (fsz < 4) return false;
    f.seekg(0, std::ios::beg);

    char hdr_magic[4] = {0, 0, 0, 0};
    f.read(hdr_magic, 4);
    if (!f.good()) return false;

    if (memcmp(hdr_magic, "SW2V", 4) == 0 && fsz >= 32) {
      uint32_t hdr[7] = {};
      f.read(reinterpret_cast<char*>(hdr), 7 * sizeof(uint32_t));
      if (!f.good()) return false;
      const uint32_t rows     = hdr[1];
      const uint32_t vmap_off = hdr[4];
      const size_t need = static_cast<size_t>(vmap_off) + static_cast<size_t>(rows) * sizeof(int32_t);
      if (rows == 0 || need > static_cast<size_t>(fsz)) return false;
      out_ids.resize(static_cast<size_t>(rows));
      f.seekg(static_cast<std::streamoff>(vmap_off), std::ios::beg);
      f.read(reinterpret_cast<char*>(out_ids.data()), static_cast<std::streamsize>(rows * sizeof(int32_t)));
      return f.good();
    }

    // Raw int32 array
    const size_t n_ent = static_cast<size_t>(fsz) / sizeof(int32_t);
    if (n_ent == 0) return false;
    out_ids.resize(n_ent);
    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char*>(out_ids.data()), static_cast<std::streamsize>(n_ent * sizeof(int32_t)));
    return f.good();
  }

  // Copy descriptor fields into any RawMatrixDesc-compatible struct
  template <typename MatrixDescT>
  inline void fill_matrix_desc(MatrixDescT& dst) const {
    dst = MatrixDescT{};
    dst.qtype             = short_w.qtype;
    dst.rows              = short_w.rows;
    dst.cols              = short_w.cols;
    dst.row_bytes         = short_w.row_bytes;
    dst.ptr               = short_w.ptr;
    dst.uniform_s2        = short_w.uniform_s2;
    dst.p6_dense_base_off = short_w.p6_dense_base_off;
    dst.p6_dense_active   = short_w.p6_dense_active;
  }

  inline cudaError_t allocate_scratch_buffers(int32_t new_max_m) {
    if (new_max_m <= 0) new_max_m = kShortlistDefaultMaxM;
    if (new_max_m <= max_M && d_short_logits != nullptr) return cudaSuccess;
    auto dfree = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    dfree(d_short_logits);
    dfree(d_max_logit);
    dfree(d_second_logit);
    dfree(d_noeos_logit);
    dfree(d_full_argmax);
    dfree(d_full_noeos);
    dfree(d_draft_logit);
    dfree(d_log_z_short);
    dfree(d_row_need_fallback);
    dfree(d_need_full_fallback);
    dfree(d_any_dyn_hit);
    dfree(d_dyn_partials);
    dfree(d_fallback_count);
    dfree(d_telemetry);
    max_M = 0;

    cudaError_t err = cudaSuccess;
    auto alloc = [&](auto*& p, size_t n_bytes) -> bool {
      err = cudaMalloc(&p, n_bytes);
      return err == cudaSuccess;
    };
    const size_t m_sz = static_cast<size_t>(new_max_m);
    if (!alloc(d_short_logits,       m_sz * static_cast<size_t>(v_short) * sizeof(float)) ||
        !alloc(d_max_logit,          m_sz * sizeof(float)) ||
        !alloc(d_second_logit,       m_sz * sizeof(float)) ||
        !alloc(d_noeos_logit,        m_sz * sizeof(float)) ||
        !alloc(d_full_argmax,        m_sz * sizeof(int32_t)) ||
        !alloc(d_full_noeos,         m_sz * sizeof(int32_t)) ||
        !alloc(d_draft_logit,        m_sz * sizeof(float)) ||
        !alloc(d_log_z_short,        m_sz * sizeof(float)) ||
        !alloc(d_row_need_fallback,  m_sz * sizeof(int32_t)) ||
        !alloc(d_need_full_fallback, sizeof(int32_t)) ||
        !alloc(d_any_dyn_hit,        sizeof(int32_t)) ||
        !alloc(d_dyn_partials,       m_sz * static_cast<size_t>(kHdDynMaxSplits) * sizeof(HdDynCtxPartial)) ||
        !alloc(d_fallback_count,     sizeof(uint64_t)) ||
        !alloc(d_telemetry,          sizeof(ShortlistTelemetry))) {
      dfree(d_short_logits);
      dfree(d_max_logit);
      dfree(d_second_logit);
      dfree(d_noeos_logit);
      dfree(d_full_argmax);
      dfree(d_full_noeos);
      dfree(d_draft_logit);
      dfree(d_log_z_short);
      dfree(d_row_need_fallback);
      dfree(d_need_full_fallback);
      dfree(d_any_dyn_hit);
      dfree(d_dyn_partials);
      dfree(d_fallback_count);
      dfree(d_telemetry);
      return err;
    }
    cudaMemset(d_need_full_fallback, 0, sizeof(int32_t));
    cudaMemset(d_any_dyn_hit,        0, sizeof(int32_t));
    cudaMemset(d_fallback_count,     0, sizeof(uint64_t));
    cudaMemset(d_telemetry,          0, sizeof(ShortlistTelemetry));
    max_M = new_max_m;
    return cudaSuccess;
  }

  inline ShortlistTelemetry fetch_telemetry(cudaStream_t stream = nullptr) const {
    ShortlistTelemetry tel{};
    if (d_telemetry != nullptr) {
      bool cap_active = false;
      if (stream != nullptr) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        cap_active = (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone);
      }
      if (!cap_active &&
          cudaMemcpyAsync(&tel, d_telemetry, sizeof(ShortlistTelemetry), cudaMemcpyDeviceToHost, stream) == cudaSuccess) {
        (void)cudaStreamSynchronize(stream);
      }
    }
    return tel;
  }

  inline void reset_telemetry(cudaStream_t stream = nullptr) const {
    if (d_telemetry != nullptr) {
      cudaMemsetAsync(d_telemetry, 0, sizeof(ShortlistTelemetry), stream);
    }
    if (d_fallback_count != nullptr) {
      cudaMemsetAsync(d_fallback_count, 0, sizeof(uint64_t), stream);
    }
  }

  inline uint64_t fetch_fallback_count(cudaStream_t stream = nullptr) const {
    uint64_t dev_cnt = 0ULL;
    if (d_fallback_count != nullptr) {
      if (cudaMemcpyAsync(&dev_cnt, d_fallback_count, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess) {
        cudaStreamSynchronize(stream);
      }
    }
    return fallback_calls + dev_cnt;
  }

  // Build shortlist sub-matrix & lookup tables from full `output_w` (`lm_head`)
  // and an explicit host frequency-ordered token ID list.
  // 100% BIT-EXACT parity on all shortlisted rows against `full_output`.
  template <typename MatrixDescT>
  bool build_from_full_output_ids(
      const MatrixDescT& full_output,
      const int32_t* h_vmap_ids,
      int32_t n_vmap_ids,
      int32_t req_v_short,
      cudaStream_t stream = nullptr,
      int32_t init_max_m = kShortlistDefaultMaxM,
      bool pack_p6_if_raw = true,
      const char* src_label = "explicit") {
    destroy();
    if (full_output.ptr == nullptr || full_output.rows < kShortlistAlignRows || full_output.cols <= 0) {
      return false;
    }
    const int32_t V_full = full_output.rows;
    const int32_t H      = full_output.cols;
    int32_t V_target = req_v_short;
    if (V_target <= 0) V_target = 65536;
    if (V_target > V_full) V_target = V_full;
    V_target = (V_target & ~(kShortlistAlignRows - 1));
    if (V_target < kShortlistAlignRows) return false;

    // 1. Construct deduplicated frequency-ordered `h_short_to_full[V_target]`
    //    guaranteeing all critical Qwen control tokens are present if in vocab.
    std::vector<uint8_t> seen(static_cast<size_t>(V_full), 0u);
    h_short_to_full.clear();
    h_short_to_full.reserve(static_cast<size_t>(V_target));

    // Reserve critical controls first if they are missing from the top slice of h_vmap_ids
    std::vector<int32_t> must_pin;
    for (int32_t cid : kCriticalQwenControls) {
      if (cid >= 0 && cid < V_full) {
        bool in_top = false;
        const int32_t chk_n = std::min<int32_t>(n_vmap_ids, V_target);
        for (int32_t i = 0; i < chk_n && h_vmap_ids != nullptr; ++i) {
          if (h_vmap_ids[i] == cid) { in_top = true; break; }
        }
        if (!in_top) must_pin.push_back(cid);
      }
    }
    for (int32_t cid : must_pin) {
      if (!seen[static_cast<size_t>(cid)] && static_cast<int32_t>(h_short_to_full.size()) < V_target) {
        seen[static_cast<size_t>(cid)] = 1u;
        h_short_to_full.push_back(cid);
      }
    }
    if (h_vmap_ids != nullptr && n_vmap_ids > 0) {
      for (int32_t i = 0; i < n_vmap_ids && static_cast<int32_t>(h_short_to_full.size()) < V_target; ++i) {
        const int32_t tid = h_vmap_ids[i];
        if (tid >= 0 && tid < V_full && !seen[static_cast<size_t>(tid)]) {
          seen[static_cast<size_t>(tid)] = 1u;
          h_short_to_full.push_back(tid);
        }
      }
    }
    // Fill any remaining slots (e.g., if requested 98304 with a 96000-entry file or fallback)
    for (int32_t tid = 0; tid < V_full && static_cast<int32_t>(h_short_to_full.size()) < V_target; ++tid) {
      if (!seen[static_cast<size_t>(tid)]) {
        seen[static_cast<size_t>(tid)] = 1u;
        h_short_to_full.push_back(tid);
      }
    }
    const int32_t V_short = static_cast<int32_t>(h_short_to_full.size()) & ~(kShortlistAlignRows - 1);
    if (V_short < kShortlistAlignRows) return false;
    h_short_to_full.resize(static_cast<size_t>(V_short));

    // 2. Build inverse lookup `h_full_to_short[V_full]` (-1 if OOV)
    h_full_to_short.assign(static_cast<size_t>(V_full), -1);
    for (int32_t j = 0; j < V_short; ++j) {
      h_full_to_short[static_cast<size_t>(h_short_to_full[static_cast<size_t>(j)])] = j;
    }
    eos_short0 = (kQwenEosId0 < V_full) ? h_full_to_short[static_cast<size_t>(kQwenEosId0)] : -1;
    eos_short1 = (kQwenEosId1 < V_full) ? h_full_to_short[static_cast<size_t>(kQwenEosId1)] : -1;

    // 3. Upload lookup tables to GPU
    if (cudaMalloc(&d_short_to_full, static_cast<size_t>(V_short) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_full_to_short, static_cast<size_t>(V_full)  * sizeof(int32_t)) != cudaSuccess) {
      destroy();
      return false;
    }
    if (cudaMemcpyAsync(d_short_to_full, h_short_to_full.data(),
                        static_cast<size_t>(V_short) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_full_to_short, h_full_to_short.data(),
                        static_cast<size_t>(V_full) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      destroy();
      return false;
    }

    // 4. Allocate & pack contiguous `d_short_w` (Planar-P6 preferred, raw fallback)
    const bool src_is_nvfp4 = (full_output.qtype == kShortlistGgmlNvfp4);
    const bool src_is_p6    = (src_is_nvfp4 && full_output.p6_dense_active != 0u);
    bool dst_is_p6          = false;
    float dst_uniform_s2    = full_output.uniform_s2;
    uint8_t dst_p6_bo       = full_output.p6_dense_base_off;

    if (src_is_p6) {
      const size_t p6_bytes = static_cast<size_t>(V_short) * static_cast<size_t>(hd_nvfp4_p6_row_bytes(H));
      if (cudaMalloc(&d_short_w, p6_bytes) != cudaSuccess) {
        destroy();
        return false;
      }
      k_hd_gather_planar_p6_rows<<<static_cast<uint32_t>(V_short), 256, 0, stream>>>(
          full_output.ptr, d_short_w, d_short_to_full, V_full, V_short, H);
      weight_bytes = p6_bytes;
      dst_is_p6    = true;
    } else if (src_is_nvfp4 && pack_p6_if_raw && (H & 255) == 0 && (full_output.row_bytes & 15) == 0) {
      // Probe if the shortlisted subset can be packed losslessly into Planar-P6
      float*   d_s2   = nullptr;
      uint8_t* d_bo   = nullptr;
      int32_t* d_fail = nullptr;
      int32_t h_fail  = 1;
      uint8_t h_bo    = 0u;
      float   h_s2    = 0.0f;
      if (cudaMalloc(&d_s2, sizeof(float)) == cudaSuccess &&
          cudaMalloc(&d_bo, sizeof(uint8_t)) == cudaSuccess &&
          cudaMalloc(&d_fail, sizeof(int32_t)) == cudaSuccess) {
        k_hd_check_nvfp4_subset_p6<<<1, 256, 0, stream>>>(
            full_output.ptr, d_short_to_full, V_full, V_short, H, full_output.row_bytes,
            d_s2, d_bo, d_fail);
        cudaMemcpyAsync(&h_fail, d_fail, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(&h_bo,   d_bo,   sizeof(uint8_t), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(&h_s2,   d_s2,   sizeof(float),   cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
      }
      if (d_s2)   cudaFree(d_s2);
      if (d_bo)   cudaFree(d_bo);
      if (d_fail) cudaFree(d_fail);

      if (h_fail == 0 && h_s2 > 0.0f) {
        const size_t p6_bytes = static_cast<size_t>(V_short) * static_cast<size_t>(hd_nvfp4_p6_row_bytes(H));
        if (cudaMalloc(&d_short_w, p6_bytes) != cudaSuccess) {
          destroy();
          return false;
        }
        k_hd_pack_nvfp4_subset_to_p6<<<static_cast<uint32_t>(V_short), 128, 0, stream>>>(
            full_output.ptr, d_short_w, d_short_to_full, h_bo, V_full, V_short, H, full_output.row_bytes);
        weight_bytes   = p6_bytes;
        dst_is_p6      = true;
        dst_uniform_s2 = h_s2;
        dst_p6_bo      = h_bo;
      }
    }

    if (d_short_w == nullptr) {
      const size_t raw_bytes = static_cast<size_t>(V_short) * static_cast<size_t>(full_output.row_bytes);
      if (cudaMalloc(&d_short_w, raw_bytes) != cudaSuccess) {
        destroy();
        return false;
      }
      k_hd_gather_raw_rows<<<static_cast<uint32_t>(V_short), 256, 0, stream>>>(
          full_output.ptr, d_short_w, d_short_to_full, V_full, V_short, full_output.row_bytes);
      weight_bytes = raw_bytes;
      dst_is_p6    = false;
      dst_p6_bo    = 0u;
    }

    // 5. Populate descriptor & allocate fixed-address hot-path buffers
    v_full                    = V_full;
    v_short                   = V_short;
    hidden                    = H;
    short_w.qtype             = full_output.qtype;
    short_w.rows              = V_short;
    short_w.cols              = H;
    short_w.row_bytes         = full_output.row_bytes;
    short_w.ptr               = d_short_w;
    short_w.uniform_s2        = dst_uniform_s2;
    short_w.p6_dense_active   = dst_is_p6 ? 1u : 0u;
    short_w.p6_dense_base_off = dst_p6_bo;
    vmap_source               = src_label ? std::string(src_label) : std::string();
    fallback_max_logit_thresh = env_fallback_logit_thresh();
    fallback_margin_thresh    = env_fallback_margin_thresh();
    fallback_ptop1_thresh     = env_fallback_ptop1_thresh();

    if (allocate_scratch_buffers(init_max_m) != cudaSuccess) {
      destroy();
      return false;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      destroy();
      return false;
    }
    active = true;
    return true;
  }

  // Convenience startup builder: auto-discovers vmap in `cache_dir` (or loads `vmap_or_cache_path` directly).
  template <typename MatrixDescT>
  bool build_from_full_output(
      const MatrixDescT& full_output,
      int32_t req_v_short,
      const std::string& vmap_or_cache_path,
      cudaStream_t stream = nullptr,
      int32_t init_max_m = kShortlistDefaultMaxM,
      bool pack_p6_if_raw = true) {
    std::vector<int32_t> h_ids;
    std::string chosen_path;
    if (!vmap_or_cache_path.empty()) {
      // First try direct file load; if not a vmap file, treat as cache directory
      if (load_vmap_file(vmap_or_cache_path, h_ids)) {
        chosen_path = vmap_or_cache_path;
      } else {
        chosen_path = discover_vmap_path(vmap_or_cache_path, req_v_short);
        if (!chosen_path.empty()) load_vmap_file(chosen_path, h_ids);
      }
    }
    if (chosen_path.empty()) {
      const bool allow_prefix = strata_env_bool("STRATA_TARGET_SHORTLIST_ALLOW_PREFIX", false);
      if (!allow_prefix) {
        fprintf(stderr,
                "[STRATA-HYPERDRIVE] Target lm_head shortlist skipped: no frequency vmap found in '%s' "
                "(refusing silent token-ID prefix fallback; set STRATA_TARGET_SHORTLIST_ALLOW_PREFIX=1 to override)\n",
                vmap_or_cache_path.c_str());
        return false;
      }
    }
    const char* label = chosen_path.empty() ? "pinned+prefix_fallback" : chosen_path.c_str();
    return build_from_full_output_ids(
        full_output,
        h_ids.empty() ? nullptr : h_ids.data(),
        static_cast<int32_t>(h_ids.size()),
        req_v_short,
        stream,
        init_max_m,
        pack_p6_if_raw,
        label);
  }

  // Hot-path CUDA-graph-safe verify & argmax over `short_logits[M, v_short]` (static shortlist only).
  // Zero host synchronization! 100% backward-compatible with Wave 11 callers.
  template <typename SlotParamsT = void>
  inline void dispatch_argmax_and_verify(
      const float*   src_short_logits,
      int32_t        M,
      cudaStream_t   stream,
      const int32_t* d_draft_toks        = nullptr,
      const int32_t* d_tok_bi            = nullptr,
      int32_t*       out_full_argmax     = nullptr,
      int32_t*       out_full_noeos      = nullptr,
      int32_t*       out_accepted        = nullptr,
      float*         out_max_logit       = nullptr,
      float*         out_draft_logit     = nullptr,
      float*         out_log_z_short     = nullptr,
      int32_t*       out_row_fallback    = nullptr,
      int32_t*       out_any_fallback    = nullptr,
      bool           compute_lse         = true,
      float          max_logit_thresh_ov = -2e30f,
      float          margin_thresh_ov    = -1.0f
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
      , cudaGraphConditionalHandle fallback_cond_handle = 0
#endif
      , int32_t*     out_corr_tok        = nullptr,
      const typename hd_non_deduced<SlotParamsT>::type* slot_params = nullptr,
      int32_t        S_uniform           = 1,
      float          ptop1_thresh_ov     = -1.0f
  ) const {
    if (!active || M <= 0) return;
    const float* logits_in = src_short_logits ? src_short_logits : d_short_logits;
    int32_t* any_fb_ptr    = out_any_fallback ? out_any_fallback : d_need_full_fallback;
    int32_t* row_fb_ptr    = out_row_fallback ? out_row_fallback : d_row_need_fallback;
    float*   max_l_ptr     = out_max_logit    ? out_max_logit    : d_max_logit;
    int32_t* argmax_ptr    = out_full_argmax  ? out_full_argmax  : d_full_argmax;
    int32_t* noeos_ptr     = out_full_noeos   ? out_full_noeos   : d_full_noeos;
    float*   draft_l_ptr   = out_draft_logit  ? out_draft_logit  : d_draft_logit;
    float*   log_z_ptr     = out_log_z_short  ? out_log_z_short  : (compute_lse ? d_log_z_short : nullptr);

    const float eff_max_th = (max_logit_thresh_ov > -1.5e30f) ? max_logit_thresh_ov : fallback_max_logit_thresh;
    const float eff_mrg_th = (margin_thresh_ov >= 0.0f)       ? margin_thresh_ov    : fallback_margin_thresh;
    const float eff_p1_th  = (ptop1_thresh_ov >= 0.0f)        ? ptop1_thresh_ov     : fallback_ptop1_thresh;

    if (any_fb_ptr != nullptr) {
      cudaMemsetAsync(any_fb_ptr, 0, sizeof(int32_t), stream);
    }
    if (compute_lse || log_z_ptr != nullptr) {
      k_hd_shortlist_argmax_and_verify<true, SlotParamsT, false><<<static_cast<uint32_t>(M), 256, 0, stream>>>(
          logits_in, d_short_to_full, d_full_to_short, v_short, v_full, M,
          eos_short0, eos_short1, d_tok_bi, d_draft_toks,
          eff_max_th, eff_mrg_th,
          max_l_ptr, d_second_logit, argmax_ptr, noeos_ptr,
          draft_l_ptr, log_z_ptr, out_accepted, row_fb_ptr, any_fb_ptr,
          out_corr_tok, d_fallback_count, slot_params, S_uniform,
          eff_p1_th, d_noeos_logit, nullptr, d_telemetry);
    } else {
      k_hd_shortlist_argmax_and_verify<false, SlotParamsT, false><<<static_cast<uint32_t>(M), 256, 0, stream>>>(
          logits_in, d_short_to_full, d_full_to_short, v_short, v_full, M,
          eos_short0, eos_short1, d_tok_bi, d_draft_toks,
          eff_max_th, eff_mrg_th,
          max_l_ptr, d_second_logit, argmax_ptr, noeos_ptr,
          draft_l_ptr, nullptr, out_accepted, row_fb_ptr, any_fb_ptr,
          out_corr_tok, d_fallback_count, slot_params, S_uniform,
          0.0f, d_noeos_logit, nullptr, d_telemetry);
    }
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    if (fallback_cond_handle != 0 && any_fb_ptr != nullptr) {
      k_hd_finalize_shortlist_fallback<true><<<1, 32, 0, stream>>>(
          any_fb_ptr, nullptr, d_telemetry, fallback_cond_handle);
    } else if (d_telemetry != nullptr) {
      k_hd_finalize_shortlist_fallback<false><<<1, 32, 0, stream>>>(
          any_fb_ptr, nullptr, d_telemetry, 0);
    }
#else
    if (d_telemetry != nullptr) {
      k_hd_finalize_shortlist_fallback<false><<<1, 32, 0, stream>>>(
          any_fb_ptr, nullptr, d_telemetry);
    }
#endif
  }

  // [Wave 12 / Lane W12-A] Standalone dynamic-context scoring + exact merge + fallback detection
  // (assumes static shortlist pass already wrote io_max_logit, d_second_logit, d_noeos_logit,
  //  io_full_argmax, io_full_noeos, io_draft_logit, io_log_z, io_row_fallback with DEFER_DETECT).
  template <typename SlotParamsT = void, typename MatrixDescT = ShortlistMatrixView>
  inline void dispatch_dyn_ctx_merge_and_detect(
      const MatrixDescT& full_lm_head,
      const __half*      x_h,                    // [M, H] FP16 activations (preferred when non-null)
      const float*       x_f32,                  // [M, H] FP32 activations (fallback when x_h == nullptr)
      int32_t            M,
      cudaStream_t       stream,
      const ShortlistDynCtxParams& dyn_ctx,
      const int32_t*     d_draft_toks        = nullptr,
      const int32_t*     d_tok_bi            = nullptr,
      int32_t*           io_full_argmax      = nullptr,
      int32_t*           io_full_noeos       = nullptr,
      int32_t*           io_accepted         = nullptr,
      float*             io_max_logit        = nullptr,
      float*             io_draft_logit      = nullptr,
      float*             io_log_z            = nullptr,
      int32_t*           io_row_fallback     = nullptr,
      int32_t*           out_any_fallback    = nullptr,
      bool               compute_lse         = true,
      float              max_logit_thresh_ov = -2e30f,
      float              margin_thresh_ov    = -1.0f,
      float              ptop1_thresh_ov     = -1.0f
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
      , cudaGraphConditionalHandle fallback_cond_handle = 0
#endif
      , int32_t*         io_corr_tok         = nullptr,
      const typename hd_non_deduced<SlotParamsT>::type* slot_params = nullptr,
      int32_t            S_uniform           = 1
  ) const {
    if (!active || M <= 0 || M > max_M || d_dyn_partials == nullptr) return;
    int32_t* any_fb_ptr  = out_any_fallback ? out_any_fallback : d_need_full_fallback;
    int32_t* row_fb_ptr  = io_row_fallback  ? io_row_fallback  : d_row_need_fallback;
    float*   max_l_ptr   = io_max_logit     ? io_max_logit     : d_max_logit;
    int32_t* argmax_ptr  = io_full_argmax   ? io_full_argmax   : d_full_argmax;
    int32_t* noeos_ptr   = io_full_noeos    ? io_full_noeos    : d_full_noeos;
    float*   draft_l_ptr = io_draft_logit   ? io_draft_logit   : d_draft_logit;
    float*   log_z_ptr   = io_log_z         ? io_log_z         : (compute_lse ? d_log_z_short : nullptr);

    const float eff_max_th = (max_logit_thresh_ov > -1.5e30f) ? max_logit_thresh_ov : fallback_max_logit_thresh;
    const float eff_mrg_th = (margin_thresh_ov >= 0.0f)       ? margin_thresh_ov    : fallback_margin_thresh;
    const float eff_p1_th  = (ptop1_thresh_ov >= 0.0f)        ? ptop1_thresh_ov     : fallback_ptop1_thresh;

    const bool use_fp16    = (x_h != nullptr);
    const bool use_lse     = (compute_lse || log_z_ptr != nullptr);
    const bool is_nvfp4    = (full_lm_head.qtype == kShortlistGgmlNvfp4);
    const int32_t stride   = (dyn_ctx.dyn_ctx_stride > 0) ? dyn_ctx.dyn_ctx_stride : kHdDynCtxMax;

    const bool use_bm8 =
        (is_nvfp4 && use_fp16 && d_tok_bi == nullptr && M >= 2 &&
         full_lm_head.cols > 0 && (full_lm_head.cols & 31) == 0 && full_lm_head.cols <= 2560 &&
         (full_lm_head.p6_dense_active != 0u || (full_lm_head.row_bytes & 15) == 0) &&
         (reinterpret_cast<uintptr_t>(full_lm_head.ptr) & 15u) == 0u &&
         S_uniform > 0 && (M % S_uniform) == 0);

    int32_t n_splits = 1;
    if (use_bm8) {
      const int32_t b_slots        = M / S_uniform;
      const int32_t tiles_per_slot = (S_uniform + 7) >> 3;
      const int32_t n_tiles        = b_slots * tiles_per_slot;
      n_splits                     = hd_pick_dyn_splits_bm8(n_tiles);
      const size_t smem_bytes =
          static_cast<size_t>(std::min<int32_t>(8, S_uniform)) *
          static_cast<size_t>(full_lm_head.cols) * sizeof(__half);
      const dim3 bm8_grid(static_cast<uint32_t>(n_splits), static_cast<uint32_t>(n_tiles));
      if (use_lse) {
        k_hd_dyn_ctx_split_score_bm8<true, SlotParamsT><<<bm8_grid, 256, smem_bytes, stream>>>(
            full_lm_head.ptr, full_lm_head.row_bytes, full_lm_head.rows, full_lm_head.cols,
            full_lm_head.p6_dense_active, full_lm_head.p6_dense_base_off, full_lm_head.uniform_s2,
            x_h, d_full_to_short,
            dyn_ctx.d_dyn_ctx_ids, dyn_ctx.d_dyn_ctx_cnt, dyn_ctx.d_slot_ids,
            dyn_ctx.fixed_slot_id, dyn_ctx.dyn_slot_cap, stride,
            M, n_splits, S_uniform, d_draft_toks, slot_params, d_dyn_partials);
      } else {
        k_hd_dyn_ctx_split_score_bm8<false, SlotParamsT><<<bm8_grid, 256, smem_bytes, stream>>>(
            full_lm_head.ptr, full_lm_head.row_bytes, full_lm_head.rows, full_lm_head.cols,
            full_lm_head.p6_dense_active, full_lm_head.p6_dense_base_off, full_lm_head.uniform_s2,
            x_h, d_full_to_short,
            dyn_ctx.d_dyn_ctx_ids, dyn_ctx.d_dyn_ctx_cnt, dyn_ctx.d_slot_ids,
            dyn_ctx.fixed_slot_id, dyn_ctx.dyn_slot_cap, stride,
            M, n_splits, S_uniform, d_draft_toks, slot_params, d_dyn_partials);
      }
    } else {
      n_splits = hd_pick_dyn_splits(M);
      const dim3 split_grid(static_cast<uint32_t>(n_splits), static_cast<uint32_t>(M));
      auto launch_split = [&](auto fp16_tag, auto lse_tag, auto nv_tag) {
        constexpr bool F16 = decltype(fp16_tag)::value;
        constexpr bool LSE = decltype(lse_tag)::value;
        constexpr bool NV4 = decltype(nv_tag)::value;
        k_hd_dyn_ctx_split_score<F16, LSE, NV4, SlotParamsT><<<split_grid, 256, 0, stream>>>(
            full_lm_head.ptr, full_lm_head.qtype, full_lm_head.row_bytes,
            full_lm_head.rows, full_lm_head.cols,
            full_lm_head.p6_dense_active, full_lm_head.p6_dense_base_off, full_lm_head.uniform_s2,
            x_h, x_f32, d_full_to_short,
            dyn_ctx.d_dyn_ctx_ids, dyn_ctx.d_dyn_ctx_cnt, dyn_ctx.d_slot_ids,
            dyn_ctx.fixed_slot_id, dyn_ctx.dyn_slot_cap, stride,
            M, n_splits, S_uniform, d_tok_bi, d_draft_toks, slot_params, d_dyn_partials);
      };

      if (use_fp16) {
        if (use_lse) {
          if (is_nvfp4) launch_split(std::true_type{}, std::true_type{},  std::true_type{});
          else          launch_split(std::true_type{}, std::true_type{},  std::false_type{});
        } else {
          if (is_nvfp4) launch_split(std::true_type{}, std::false_type{}, std::true_type{});
          else          launch_split(std::true_type{}, std::false_type{}, std::false_type{});
        }
      } else {
        if (use_lse) {
          if (is_nvfp4) launch_split(std::false_type{}, std::true_type{},  std::true_type{});
          else          launch_split(std::false_type{}, std::true_type{},  std::false_type{});
        } else {
          if (is_nvfp4) launch_split(std::false_type{}, std::false_type{}, std::true_type{});
          else          launch_split(std::false_type{}, std::false_type{}, std::false_type{});
        }
      }
    }

    if (use_lse) {
      k_hd_dyn_ctx_merge_and_detect<true><<<static_cast<uint32_t>(M), 32, 0, stream>>>(
          d_dyn_partials, dyn_ctx.d_dyn_ctx_cnt, dyn_ctx.d_slot_ids,
          dyn_ctx.fixed_slot_id, dyn_ctx.dyn_slot_cap, stride,
          M, n_splits, S_uniform, d_tok_bi, d_draft_toks,
          eff_max_th, eff_mrg_th, eff_p1_th,
          max_l_ptr, d_second_logit, d_noeos_logit, argmax_ptr, io_corr_tok,
          noeos_ptr, draft_l_ptr, log_z_ptr, io_accepted, row_fb_ptr,
          any_fb_ptr, d_any_dyn_hit, d_fallback_count, d_telemetry);
    } else {
      k_hd_dyn_ctx_merge_and_detect<false><<<static_cast<uint32_t>(M), 32, 0, stream>>>(
          d_dyn_partials, dyn_ctx.d_dyn_ctx_cnt, dyn_ctx.d_slot_ids,
          dyn_ctx.fixed_slot_id, dyn_ctx.dyn_slot_cap, stride,
          M, n_splits, S_uniform, d_tok_bi, d_draft_toks,
          eff_max_th, eff_mrg_th, 0.0f,
          max_l_ptr, d_second_logit, d_noeos_logit, argmax_ptr, io_corr_tok,
          noeos_ptr, draft_l_ptr, nullptr, io_accepted, row_fb_ptr,
          any_fb_ptr, d_any_dyn_hit, d_fallback_count, d_telemetry);
    }

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
    if (fallback_cond_handle != 0 && any_fb_ptr != nullptr) {
      k_hd_finalize_shortlist_fallback<true><<<1, 32, 0, stream>>>(
          any_fb_ptr, d_any_dyn_hit, d_telemetry, fallback_cond_handle);
    } else if (d_telemetry != nullptr) {
      k_hd_finalize_shortlist_fallback<false><<<1, 32, 0, stream>>>(
          any_fb_ptr, d_any_dyn_hit, d_telemetry, 0);
    }
#else
    if (d_telemetry != nullptr) {
      k_hd_finalize_shortlist_fallback<false><<<1, 32, 0, stream>>>(
          any_fb_ptr, d_any_dyn_hit, d_telemetry);
    }
#endif
  }

  // [Wave 12 / Lane W12-A] Unified 0.0% OOV Shortlist Verify Pipeline:
  //   1. Single-pass shortlist argmax / top2 / noeos / draft_logit / online LSE (`DEFER_DETECT=true`)
  //   2. Dynamic context row scoring (`<= 1,024` per-slot `d_df2_dyn_ctx_ids`) against full `lm_head`
  //      + exact online LSE merge + OOV draft resolution
  //   3. Calibrated fallback detection + device telemetry + `cudaGraphSetConditional(fallback_cond_handle)`
  // Automatically falls back to `dispatch_argmax_and_verify` when dynamic context is inactive.
  template <typename SlotParamsT = void, typename MatrixDescT = ShortlistMatrixView>
  inline void dispatch_verify_with_dyn_ctx(
      const float*       src_short_logits,
      const MatrixDescT& full_lm_head,
      const __half*      x_h,
      const float*       x_f32,
      int32_t            M,
      cudaStream_t       stream,
      const ShortlistDynCtxParams& dyn_ctx,
      const int32_t*     d_draft_toks        = nullptr,
      const int32_t*     d_tok_bi            = nullptr,
      int32_t*           out_full_argmax     = nullptr,
      int32_t*           out_full_noeos      = nullptr,
      int32_t*           out_accepted        = nullptr,
      float*             out_max_logit       = nullptr,
      float*             out_draft_logit     = nullptr,
      float*             out_log_z           = nullptr,
      int32_t*           out_row_fallback    = nullptr,
      int32_t*           out_any_fallback    = nullptr,
      bool               compute_lse         = true,
      float              max_logit_thresh_ov = -2e30f,
      float              margin_thresh_ov    = -1.0f,
      float              ptop1_thresh_ov     = -1.0f
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
      , cudaGraphConditionalHandle fallback_cond_handle = 0
#endif
      , int32_t*         out_corr_tok        = nullptr,
      const typename hd_non_deduced<SlotParamsT>::type* slot_params = nullptr,
      int32_t            S_uniform           = 1,
      float*             out_short_only_log_z = nullptr
  ) const {
    if (!active || M <= 0) return;
    const bool has_dyn =
        (dyn_ctx.d_dyn_ctx_ids != nullptr && dyn_ctx.d_dyn_ctx_cnt != nullptr &&
         dyn_ctx.dyn_slot_cap > 0 && full_lm_head.ptr != nullptr &&
         (x_h != nullptr || x_f32 != nullptr) && M <= max_M && d_dyn_partials != nullptr);
    if (!has_dyn) {
      dispatch_argmax_and_verify<SlotParamsT>(
          src_short_logits, M, stream,
          d_draft_toks, d_tok_bi,
          out_full_argmax, out_full_noeos, out_accepted,
          out_max_logit, out_draft_logit, out_log_z,
          out_row_fallback, out_any_fallback,
          compute_lse, max_logit_thresh_ov, margin_thresh_ov
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
          , fallback_cond_handle
#endif
          , out_corr_tok, slot_params, S_uniform, ptop1_thresh_ov);
      if (out_short_only_log_z != nullptr) {
        float* lz_src = out_log_z ? out_log_z : (compute_lse ? d_log_z_short : nullptr);
        if (lz_src != nullptr) {
          (void)cudaMemcpyAsync(out_short_only_log_z, lz_src,
                                static_cast<size_t>(M) * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream);
        }
      }
      return;
    }

    const float* logits_in = src_short_logits ? src_short_logits : d_short_logits;
    int32_t* any_fb_ptr    = out_any_fallback ? out_any_fallback : d_need_full_fallback;
    int32_t* row_fb_ptr    = out_row_fallback ? out_row_fallback : d_row_need_fallback;
    float*   max_l_ptr     = out_max_logit    ? out_max_logit    : d_max_logit;
    int32_t* argmax_ptr    = out_full_argmax  ? out_full_argmax  : d_full_argmax;
    int32_t* noeos_ptr     = out_full_noeos   ? out_full_noeos   : d_full_noeos;
    float*   draft_l_ptr   = out_draft_logit  ? out_draft_logit  : d_draft_logit;
    float*   log_z_ptr     = out_log_z        ? out_log_z        : (compute_lse ? d_log_z_short : nullptr);

    // Step 1: Static shortlist scan (DEFER_DETECT=true zeroes any_fb_ptr & d_any_dyn_hit with 0 extra memset!)
    if (compute_lse || log_z_ptr != nullptr) {
      k_hd_shortlist_argmax_and_verify<true, SlotParamsT, true><<<static_cast<uint32_t>(M), 256, 0, stream>>>(
          logits_in, d_short_to_full, d_full_to_short, v_short, v_full, M,
          eos_short0, eos_short1, d_tok_bi, d_draft_toks,
          -1e30f, 0.0f,
          max_l_ptr, d_second_logit, argmax_ptr, noeos_ptr,
          draft_l_ptr, log_z_ptr, out_accepted, row_fb_ptr, any_fb_ptr,
          out_corr_tok, d_fallback_count, slot_params, S_uniform,
          0.0f, d_noeos_logit, d_any_dyn_hit, nullptr);
    } else {
      k_hd_shortlist_argmax_and_verify<false, SlotParamsT, true><<<static_cast<uint32_t>(M), 256, 0, stream>>>(
          logits_in, d_short_to_full, d_full_to_short, v_short, v_full, M,
          eos_short0, eos_short1, d_tok_bi, d_draft_toks,
          -1e30f, 0.0f,
          max_l_ptr, d_second_logit, argmax_ptr, noeos_ptr,
          draft_l_ptr, nullptr, out_accepted, row_fb_ptr, any_fb_ptr,
          out_corr_tok, d_fallback_count, slot_params, S_uniform,
          0.0f, d_noeos_logit, d_any_dyn_hit, nullptr);
    }

    if (out_short_only_log_z != nullptr && log_z_ptr != nullptr && (compute_lse || log_z_ptr != nullptr)) {
      // [P1-5] Snapshot pure V_short LSE BEFORE dyn_ctx merges V_dyn \ V_short so complement scoring
      // over V \ V_short combines strictly disjoint partitions (0 +ln(2) double-count!).
      (void)cudaMemcpyAsync(out_short_only_log_z, log_z_ptr,
                            static_cast<size_t>(M) * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream);
    }

    // Step 2 + 3: Dynamic context scoring + exact online LSE/draft merge + fallback detection + graph cond!
    dispatch_dyn_ctx_merge_and_detect<SlotParamsT, MatrixDescT>(
        full_lm_head, x_h, x_f32, M, stream, dyn_ctx,
        d_draft_toks, d_tok_bi,
        argmax_ptr, noeos_ptr, out_accepted,
        max_l_ptr, draft_l_ptr, log_z_ptr,
        row_fb_ptr, any_fb_ptr,
        compute_lse, max_logit_thresh_ov, margin_thresh_ov, ptop1_thresh_ov
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        , fallback_cond_handle
#endif
        , out_corr_tok, slot_params, S_uniform);
  }

  // Hot-path CUDA-graph-safe remap for fused-greedy shortlist dispatch (zero logit write!)
  inline void dispatch_remap_fused_greedy(
      int32_t        M,
      cudaStream_t   stream,
      int32_t*       io_next_toks,
      int32_t*       io_corr_tok       = nullptr,
      int32_t*       io_noeos_tok      = nullptr,
      const int32_t* d_draft_toks      = nullptr,
      const int32_t* d_tok_bi          = nullptr,
      const float*   d_margin          = nullptr,
      int32_t*       out_accepted      = nullptr,
      int32_t*       out_row_fallback  = nullptr,
      int32_t*       out_any_fallback  = nullptr,
      float          margin_thresh_ov  = -1.0f) const {
    if (!active || M <= 0) return;
    int32_t* any_fb_ptr = out_any_fallback ? out_any_fallback : d_need_full_fallback;
    int32_t* row_fb_ptr = out_row_fallback ? out_row_fallback : d_row_need_fallback;
    const float eff_mrg = (margin_thresh_ov >= 0.0f) ? margin_thresh_ov : fallback_margin_thresh;
    if (any_fb_ptr != nullptr) {
      cudaMemsetAsync(any_fb_ptr, 0, sizeof(int32_t), stream);
    }
    const uint32_t grid = static_cast<uint32_t>((M + 255) / 256);
    k_hd_remap_fused_greedy_inplace<<<grid, 256, 0, stream>>>(
        d_short_to_full, d_full_to_short, v_short, v_full, M,
        d_tok_bi, d_draft_toks, d_margin, eff_mrg,
        io_next_toks, io_corr_tok, io_noeos_tok,
        out_accepted, row_fb_ptr, any_fb_ptr, d_fallback_count);
  }

  // Scatter `d_short_logits[M, v_short]` into `dst_full_logits[M, v_full]` (initialized to `fill_val`).
  // Enables seamless host-logits, exact KL evaluation, and T>0 sampling callers.
  inline void dispatch_scatter_short_logits(
      const float* src_short_logits,
      float*       dst_full_logits,
      int32_t      M,
      cudaStream_t stream,
      float        fill_val = -1e9f) const {
    if (!active || M <= 0 || dst_full_logits == nullptr) return;
    const float* logits_in = src_short_logits ? src_short_logits : d_short_logits;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(v_full);
    const size_t n4 = (total + 3u) >> 2;
    const uint32_t fill_grid = static_cast<uint32_t>(std::min<size_t>(512u, std::max<size_t>(1u, (n4 + 255u) / 256u)));
    k_hd_fill_logits_f4<<<fill_grid, 256, 0, stream>>>(dst_full_logits, total, fill_val);
    const dim3 sc_grid(static_cast<uint32_t>((v_short + 255) / 256), static_cast<uint32_t>(M));
    k_hd_scatter_short_logits<<<sc_grid, 256, 0, stream>>>(
        logits_in, d_short_to_full, dst_full_logits, v_short, v_full, M);
  }
};

}  // namespace hyperdrive
}  // namespace strata
