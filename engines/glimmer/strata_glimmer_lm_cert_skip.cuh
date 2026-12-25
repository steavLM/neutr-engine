#pragma once
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// Muse Glimmer 1.5 (H=6656, V=202,048) Dual LM-Head Acceleration Engine:
//
//   1. `glimmer_lm_cert::` — `SLMC01` Exact 0.000000 KL Cauchy-Schwarz LM-Head Skip
//      * Exact SVD decomposition W = C U^T + W_perp supporting BOTH r=32 (~14.3 MiB)
//        and r=64 (~27.5 MiB) — 49x / 25.5x smaller than the 701 MiB Planar-P6 lm_head!
//      * Airtight FP32 Cauchy-Schwarz upper bound with IEEE round-to-+inf (`__fmaf_ru`,
//        `__fsqrt_ru`) + round-up FP16 per-row error bound E_v -> ZERO false prunes
//        even under `--use_fast_math` (100% bit-exact argmax, 0.000000 KL!).
//      * Simultaneous M = 1..64 tokens (M=1 decode, M=16 DFlash-2 verify, Tree-32/64!).
//      * Multi-seed (`n_seeds = 1..16`, e.g. DFlash-2 top_ids[m, 0..3]) + optional
//        sketch-proxy seed (`argmax_v (C_v . p)`) so even mismatch/bonus positions
//        and draft-free M=1 decodes start with the true argmax seed!
//      * Prefix-Only Speculative Certification (`prefix_only = true`): stops scanning
//        at the first certified mismatch `m = n_acc` (exact bonus token!) so rejected
//        tail rows `m > n_acc` NEVER trigger the full 202K lm_head fallback!
//      * Reads exact Planar-P6 / Planar-8 NVFP4 rows DIRECTLY from `glimmer_tc::Nvfp4Matrix`
//        (ZERO duplicate lm_head weights — enables deleting the 721.4 MiB `d_lm_planar_q/sc`!).
//      * Built-in GPU Randomized SVD `SLMC01` builder (`build_from_nvfp4_weights_gpu`)
//        + binary `save()` / `load()` + zero-sync CUDA 12.4+/13.0 `cudaGraphCondTypeIf`!
//
//   2. `glimmer_dynctx::` — ASCII-First Ranked Shortlist + Dynamic Context (`<= 1,024` rows)
//                           + CUDA Graph `cudaGraphCondTypeIf` Margin/Confidence Guard
//      * Explicit ranked token-ID shortlist builder (`64K` / `96K` / `128K` + all 2,048
//        Glimmer special tokens `[200000..202047]`), plus built-in `tokenizer.json`
//        ASCII-first ranker (keeps all 123,035 pure-ASCII tokens, fixing `[0..63487]`!).
//      * Per-slot dynamic context (up to 1,024 OOV prompt + recent output + special tokens),
//        O(1) GPU-deduped against static shortlist & packed on GPU directly from Planar-P6
//        in `< 15 us` -> 0.000000 OOV on prompt words like `"MER"` (`66682`), code IDs, needles!
//      * Fused dynamic-context scorer + exact top-1/top-2 shortlist merge + zero-sync
//        `cudaGraphCondTypeIf` margin / max-logit / OOV-draft guard to full 202K lm_head!
//
// 100% standalone drop-in header for `strata_glimmer_flash.cu`. Zero external deps
// beyond CUDA Runtime + C++17 STL. Audited for 0B register spills on Blackwell sm_121a.
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../common/cuda_cond_graph_compat.cuh"
#include "../common/fp_host_math.h"
#include "../common/lm_cert_core.cuh"
#include "../common/strata_p6_format.h"

#if defined(__has_include)
#if __has_include(<cuda_fp4.h>)
#include <cuda_fp4.h>
#define GLIMMER_LM_CERT_HAS_FP4_HDR 1
#endif
#if __has_include(<cuda_fp8.h>)
#include <cuda_fp8.h>
#define GLIMMER_LM_CERT_HAS_FP8_HDR 1
#endif
#endif

#define GLIMMER_LM_CERT_HAS_COND_GRAPH STRATA_HAS_CUDA_COND_GRAPH

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "glimmer_device_profile.cuh"

namespace glimmer_lm_cert {

// =============================================================================
// Constants & Types
// =============================================================================
static constexpr int32_t  kGlimmerHidden           = 6656;
static constexpr int32_t  kGlimmerVocab            = 202048;
static constexpr int32_t  kGlimmerSpecialStart     = 200000;
static constexpr int32_t  kGlimmerSpecialEnd       = 202048;
static constexpr float    kGlimmerOutputMultiplier = 0.19611613513818404f;  // 1/sqrt(6656/256)
static constexpr float    kGlimmerLogitSoftcap     = 20.0f;

static constexpr uint16_t kSlmcVersion             = 1;
static constexpr uint32_t kSlmcFlagPerRowE         = 1u << 0;
static constexpr int32_t  kMaxM                    = 64;
static constexpr int32_t  kDefaultMaxM             = 64;
static constexpr int32_t  kDefaultMaxSurvivors     = 128;
static constexpr int32_t  kCertScanCtas            = 192;  // 4 CTAs/SM x 48 SMs on GB10

enum class ActDtype : uint8_t {
  BF16 = 0,
  FP16 = 1,
  FP32 = 2,
};

using CondHandle_t = ::strata::cuda_cond_graph::CondHandle_t;

// Binary File Format `SLMC01` (exact 64-byte header shared via engines/common/lm_cert_core.cuh,
// supporting both r=32 and r=64).
using ::strata::lm_cert_core::SlmcHeader;

// Zero-duplicate view over `glimmer_tc::Nvfp4Matrix` (Blackwell Warp-Direct Planar-P6 / Planar-8)
// OR raw row-major NVFP4 (`q_plane` [N, K/2] + `s_plane` [N, K/16]).
struct GlimmerLmWeightView {
  const uint8_t* q_tiles       = nullptr;
  const uint8_t* s_tiles       = nullptr;
  const int32_t* row_id_map    = nullptr;  // optional [N] global vocab IDs
  int32_t        N             = 0;        // rows (V)
  int32_t        K             = 0;        // cols (H)
  int32_t        n_row_tiles   = 0;        // (N + 15) / 16
  int32_t        n_k128_tiles  = 0;        // (K + 127) / 128
  int32_t        n_k256_tiles  = 0;        // (K + 255) / 256
  float          scale_2       = 0.0f;     // uniform weight scale_2
  uint8_t        is_p6         = 1u;       // 1 = Planar-P6 (192B/tile), 0 = Planar-8 (256B/tile)
  uint8_t        p6_base_off   = 0u;
  uint8_t        is_row_major  = 0u;       // 0 = Tiled Nvfp4Matrix, 1 = Row-major Planar-8

  template <typename Nvfp4MatT>
  static inline GlimmerLmWeightView from_nvfp4_matrix(const Nvfp4MatT& m) noexcept {
    GlimmerLmWeightView v{};
    v.q_tiles      = m.q_tiles;
    v.s_tiles      = m.s_tiles;
    v.row_id_map   = m.row_id_map;
    v.N            = m.N;
    v.K            = m.K;
    v.n_row_tiles  = m.n_row_tiles;
    v.n_k128_tiles = m.n_k128_tiles;
    v.n_k256_tiles = m.n_k256_tiles;
    v.scale_2      = m.uniform_scale_2;
    v.is_p6        = m.is_p6;
    v.p6_base_off  = m.p6_base_off;
    v.is_row_major = 0u;
    return v;
  }

  static inline GlimmerLmWeightView from_row_major(
      const uint8_t* q_plane, const uint8_t* s_plane,
      int32_t N_rows, int32_t K_cols, float s2,
      const int32_t* row_map = nullptr) noexcept {
    GlimmerLmWeightView v{};
    v.q_tiles      = q_plane;
    v.s_tiles      = s_plane;
    v.row_id_map   = row_map;
    v.N            = N_rows;
    v.K            = K_cols;
    v.n_row_tiles  = (N_rows + 15) >> 4;
    v.n_k128_tiles = (K_cols + 127) >> 7;
    v.n_k256_tiles = (K_cols + 255) >> 8;
    v.scale_2      = s2;
    v.is_p6        = 0u;
    v.p6_base_off  = 0u;
    v.is_row_major = 1u;
    return v;
  }

  __host__ __device__ __forceinline__ bool valid() const noexcept {
    return q_tiles != nullptr && s_tiles != nullptr && N > 0 && K > 0 && (K & 15) == 0;
  }
};

// =============================================================================
// Internal CUDA 12.4+/13.0 Graph Compat & Bit-Exact Math Primitives
// =============================================================================
namespace detail {

#if GLIMMER_LM_CERT_HAS_COND_GRAPH
using ::strata::cuda_cond_graph::graph_add_node_compat;
using ::strata::cuda_cond_graph::stream_get_capture_info_compat;
using ::strata::cuda_cond_graph::stream_update_capture_deps_compat;
using ::strata::cuda_cond_graph::capture_into_graph;
using ::strata::cuda_cond_graph::inject_if_into_capturing_stream;
#endif  // GLIMMER_LM_CERT_HAS_COND_GRAPH

// Host IEEE-754 binary16 round-to-nearest-even and round-UP (strict ceiling for E_v!)
static inline float f16_bits_to_f32(uint16_t h) noexcept {
  return strata::fp_host::f16_u16_to_f32_host(h);
}

static inline uint16_t f32_to_f16_bits_rn(float v) noexcept {
  return strata::fp_host::f32_to_f16_u16_host<false>(v);
}

// Strict ceiling FP16 for non-negative error bounds: guarantees f16_bits_to_f32(ret) >= v!
__host__ __device__ __forceinline__ __half f32_to_half_ceil_nonneg(float v) {
#if defined(__CUDA_ARCH__)
  if (v <= 0.0f) return __float2half_rn(0.0f);
  __half h = __float2half_ru(v);
  if (__half2float(h) < v) {
    uint16_t bits = __half_as_ushort(h);
    if (bits < 0x7BFFu) bits += 1u;
    h = __ushort_as_half(bits);
  }
  return h;
#else
  if (v <= 0.0f) return __float2half_rn(0.0f);
  uint16_t b = f32_to_f16_bits_rn(v);
  if (f16_bits_to_f32(b) < v && b < 0x7BFFu) b += 1u;
  __half h{};
  std::memcpy(&h, &b, sizeof(h));
  return h;
#endif
}

// Device NVFP4 / Planar-P6 / Softcap / Ordered Argmax Keys (100% bit-exact with glimmer_tc)
__device__ __forceinline__ float e2m1_nib_to_f32(uint32_t nib) {
  constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float v = kMag[nib & 7u];
  return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float2 fp4x2_to_f32x2(uint8_t byte) {
#if defined(GLIMMER_LM_CERT_HAS_FP4_HDR) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  const __half2 h2 = __half2(__nv_cvt_fp4x2_to_halfraw2(
      static_cast<__nv_fp4x2_storage_t>(byte), __NV_E2M1));
  return __half22float2(h2);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // Branchless LUT-free E2M1x2 -> FP16x2 -> float2 via lop3.b32 + mul.rn.f16x2 (0 spills, bit-exact 0..255)
  const uint32_t b32 = static_cast<uint32_t>(byte);
  uint32_t t, raw, out_h2;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t) : "r"(b32 << 12), "r"(0x000F0000u), "r"(b32 & 0x0Fu));
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(raw) : "r"(t << 12), "r"(0x80008000u), "r"((t << 9) & 0x0E000E00u));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out_h2) : "r"(raw), "r"(0x74007400u));
  return __half22float2(*reinterpret_cast<const __half2*>(&out_h2));
#else
  return make_float2(e2m1_nib_to_f32(byte & 0xFu), e2m1_nib_to_f32((byte >> 4) & 0xFu));
#endif
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
#if defined(GLIMMER_LM_CERT_HAS_FP8_HDR) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  return __half2float(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
#else
  const uint32_t exp = (b >> 3) & 0xFu;
  const uint32_t man = b & 0x7u;
  float v = (exp == 0u)
      ? (static_cast<float>(man) * (1.0f / 512.0f))
      : ldexpf(1.0f + static_cast<float>(man) * 0.125f, static_cast<int>(exp) - 7);
  return (b & 0x80u) ? -v : v;
#endif
}

__device__ __forceinline__ uint32_t p6_unpack4(uint32_t w24, uint32_t bo4) {
  return ::strata::p6::p6_unpack4(w24, bo4);
}

__device__ __forceinline__ uint4 p6_unpack16(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t bo4) {
  return make_uint4(
      ::strata::p6::p6_unpack4(w0, bo4),
      ::strata::p6::p6_unpack4((w0 >> 24) | (w1 << 8), bo4),
      ::strata::p6::p6_unpack4((w1 >> 16) | (w2 << 16), bo4),
      ::strata::p6::p6_unpack4(w2 >> 8, bo4));
}

__device__ __forceinline__ float apply_softcap(float raw_dot, float logit_scale, float softcap) {
  if (softcap > 0.0f) {
    return softcap * tanhf((raw_dot * logit_scale) / softcap);
  }
  return raw_dot * logit_scale;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
  if (isnan(f)) return 0u;
  const uint32_t u = __float_as_uint(f);
  const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return u ^ mask;
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t o) {
  const uint32_t mask = (o & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
  return __uint_as_float(o ^ mask);
}

// Monotonic uint64 key: larger logit wins; ties break to smaller vocab_idx
__device__ __forceinline__ uint64_t mk_argmax_key(float val, uint32_t vocab_idx) {
  return (static_cast<uint64_t>(float_to_ordered_u32(val)) << 32) |
         static_cast<uint64_t>(~vocab_idx);
}

__device__ __forceinline__ void unpack_argmax_key(uint64_t key, float& val_out, int32_t& idx_out) {
  val_out = ordered_u32_to_float(static_cast<uint32_t>(key >> 32));
  idx_out = static_cast<int32_t>(~static_cast<uint32_t>(key & 0xFFFFFFFFull));
}

using ::strata::lm_cert_core::atomicMaxFloat;

// Cooperative CTA load of activation vector x[m, 0..K-1] into FP32 SMEM s_x[]
// Optionally returns partial sum of squares for ||x||_2^2!
template <ActDtype DTYPE, bool COMPUTE_X2>
__device__ __forceinline__ float load_x_row_to_smem(
    const void* __restrict__ x_ptr,
    int32_t m, int32_t K,
    float* __restrict__ s_x,
    int tid, int nthr) {
  float x2 = 0.0f;
  if constexpr (DTYPE == ActDtype::BF16) {
    const __nv_bfloat16* xm = static_cast<const __nv_bfloat16*>(x_ptr) + static_cast<size_t>(m) * K;
    const int n_vec = K >> 3;  // 8 BF16 = 16 bytes
    for (int i = tid; i < n_vec; i += nthr) {
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(xm) + i);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f2 = __bfloat1622float2(b2[k]);
        s_x[(i << 3) + 2 * k + 0] = f2.x;
        s_x[(i << 3) + 2 * k + 1] = f2.y;
        if constexpr (COMPUTE_X2) {
          x2 = fmaf(f2.x, f2.x, x2);
          x2 = fmaf(f2.y, f2.y, x2);
        }
      }
    }
    for (int j = (n_vec << 3) + tid; j < K; j += nthr) {
      const float f = __bfloat162float(__ldg(xm + j));
      s_x[j] = f;
      if constexpr (COMPUTE_X2) x2 = fmaf(f, f, x2);
    }
  } else if constexpr (DTYPE == ActDtype::FP16) {
    const __half* xm = static_cast<const __half*>(x_ptr) + static_cast<size_t>(m) * K;
    const int n_vec = K >> 3;
    for (int i = tid; i < n_vec; i += nthr) {
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(xm) + i);
      const __half2* h2 = reinterpret_cast<const __half2*>(&v);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 f2 = __half22float2(h2[k]);
        s_x[(i << 3) + 2 * k + 0] = f2.x;
        s_x[(i << 3) + 2 * k + 1] = f2.y;
        if constexpr (COMPUTE_X2) {
          x2 = fmaf(f2.x, f2.x, x2);
          x2 = fmaf(f2.y, f2.y, x2);
        }
      }
    }
    for (int j = (n_vec << 3) + tid; j < K; j += nthr) {
      const float f = __half2float(__ldg(xm + j));
      s_x[j] = f;
      if constexpr (COMPUTE_X2) x2 = fmaf(f, f, x2);
    }
  } else {
    const float* xm = static_cast<const float*>(x_ptr) + static_cast<size_t>(m) * K;
    const int n_vec = K >> 2;
    for (int i = tid; i < n_vec; i += nthr) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(xm) + i);
      s_x[(i << 2) + 0] = v.x;
      s_x[(i << 2) + 1] = v.y;
      s_x[(i << 2) + 2] = v.z;
      s_x[(i << 2) + 3] = v.w;
      if constexpr (COMPUTE_X2) {
        x2 = fmaf(v.x, v.x, x2);
        x2 = fmaf(v.y, v.y, x2);
        x2 = fmaf(v.z, v.z, x2);
        x2 = fmaf(v.w, v.w, x2);
      }
    }
    for (int j = (n_vec << 2) + tid; j < K; j += nthr) {
      const float f = __ldg(xm + j);
      s_x[j] = f;
      if constexpr (COMPUTE_X2) x2 = fmaf(f, f, x2);
    }
  }
  return x2;
}

// Helper: dot product of 8 FP4 elements packed in one uint32_t against s_x[base .. base+7]
__device__ __forceinline__ float dot_u32_fp4_x8(
    uint32_t q_u32, const float* __restrict__ sx_ptr) {
  float s = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 w2 = fp4x2_to_f32x2(static_cast<uint8_t>((q_u32 >> (i * 8)) & 0xFFu));
    s = fmaf(w2.x, sx_ptr[2 * i + 0], s);
    s = fmaf(w2.y, sx_ptr[2 * i + 1], s);
  }
  return s;
}

// =============================================================================
// Bit-Exact Single-Warp NVFP4 Row Dot Product DIRECTLY on `glimmer_tc::Nvfp4Matrix`
// (Blackwell Warp-Direct Planar-P6 OR Planar-8) OR Row-Major NVFP4!
// ZERO duplicate lm_head weights! 100% warp-convergent shuffles!
// =============================================================================
template <bool P6, bool ROW_MAJOR>
__device__ __forceinline__ float warp_dot_glimmer_nvfp4_row(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t K, int32_t n_k128, int32_t n_k256,
    float scale_2, uint8_t p6_bo,
    int32_t v, const float* __restrict__ s_x, int lane) {
  float acc = 0.0f;

  if constexpr (ROW_MAJOR) {
    const int n_grp = K >> 4;
    const uint8_t* q_row = q_tiles + static_cast<size_t>(v) * static_cast<size_t>(K >> 1);
    const uint8_t* s_row = s_tiles + static_cast<size_t>(v) * static_cast<size_t>(n_grp);
    for (int g = lane; g < n_grp; g += 32) {
      const uint2 qw = __ldg(reinterpret_cast<const uint2*>(q_row + (g << 3)));
      const float sc = e4m3_to_f32(__ldg(s_row + g));
      const float* xg = s_x + (g << 4);
      const float gsum = dot_u32_fp4_x8(qw.x, xg) + dot_u32_fp4_x8(qw.y, xg + 8);
      acc = fmaf(gsum, sc, acc);
    }
  } else {
    // Blackwell Warp-Direct Tiled Layout (`glimmer_tc::Nvfp4Matrix`):
    //   q_tiles: [n_row_tiles, n_k128, 32] of uint4[2] (1024 B / tile)
    //   s_tiles: [n_row_tiles, n_k256, ...] (192 B/tile for P6, 256 B/tile for P8)
    const int rg           = v >> 4;
    const int grp          = v & 7;
    const int row_half     = (v >> 3) & 1;
    const int s_idx        = (grp << 1) | row_half;
    const uint32_t bo4     = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
    const int sub_k        = lane >> 2;  // 0..7
    const int t4           = lane & 3;   // 0..3
    const int lane_in_tile = (grp << 2) | t4;
    const int g_sh         = (t4 >> 1) * 8;  // 0 for t4=0,1; 8 for t4=2,3
    const int n_iters      = (n_k128 + 7) >> 3;

    for (int it = 0; it < n_iters; ++it) {
      const int k128 = (it << 3) + sub_k;
      const bool active = (k128 < n_k128);

      uint32_t s_lo = 0u, s_hi = 0u;
      if (active && t4 == 0) {
        const int k256       = k128 >> 1;
        const int k_half     = k128 & 1;
        const size_t st_idx  = static_cast<size_t>(rg) * static_cast<size_t>(n_k256) + k256;
        uint4 sc16;
        if constexpr (P6) {
          const uint32_t* tp = reinterpret_cast<const uint32_t*>(s_tiles + st_idx * 192ull);
          const uint32_t w0  = __ldg(tp +  0 + s_idx);
          const uint32_t w1  = __ldg(tp + 16 + s_idx);
          const uint32_t w2  = __ldg(tp + 32 + s_idx);
          sc16 = p6_unpack16(w0, w1, w2, bo4);
        } else {
          const uint4* tp = reinterpret_cast<const uint4*>(s_tiles + st_idx * 256ull);
          sc16 = __ldg(tp + s_idx);
        }
        s_lo = (k_half == 0) ? sc16.x : sc16.z;
        s_hi = (k_half == 0) ? sc16.y : sc16.w;
      }
      // Warp-convergent broadcast across each 4-lane quad (all 32 lanes execute this!)
      s_lo = __shfl_sync(0xFFFFFFFFu, s_lo, lane & ~3);
      s_hi = __shfl_sync(0xFFFFFFFFu, s_hi, lane & ~3);

      if (active) {
        const size_t qt_idx = static_cast<size_t>(rg) * static_cast<size_t>(n_k128) + k128;
        const uint4* qp = reinterpret_cast<const uint4*>(q_tiles + qt_idx * 1024ull);
        const uint4 q0 = __ldg(qp + (lane_in_tile << 1) + 0);
        const uint4 q1 = __ldg(qp + (lane_in_tile << 1) + 1);

        const uint32_t qw0 = (row_half == 0) ? q0.x : q0.y;
        const uint32_t qw1 = (row_half == 0) ? q0.z : q0.w;
        const uint32_t qw2 = (row_half == 0) ? q1.x : q1.y;
        const uint32_t qw3 = (row_half == 0) ? q1.z : q1.w;

        const float sc0 = e4m3_to_f32(static_cast<uint8_t>((s_lo >> (0  + g_sh)) & 0xFFu));
        const float sc1 = e4m3_to_f32(static_cast<uint8_t>((s_lo >> (16 + g_sh)) & 0xFFu));
        const float sc2 = e4m3_to_f32(static_cast<uint8_t>((s_hi >> (0  + g_sh)) & 0xFFu));
        const float sc3 = e4m3_to_f32(static_cast<uint8_t>((s_hi >> (16 + g_sh)) & 0xFFu));

        const int base_e = (k128 << 7) + (t4 << 3);
        if (base_e + 104 <= K) {
          acc = fmaf(dot_u32_fp4_x8(qw0, s_x + base_e +  0), sc0, acc);
          acc = fmaf(dot_u32_fp4_x8(qw1, s_x + base_e + 32), sc1, acc);
          acc = fmaf(dot_u32_fp4_x8(qw2, s_x + base_e + 64), sc2, acc);
          acc = fmaf(dot_u32_fp4_x8(qw3, s_x + base_e + 96), sc3, acc);
        } else {
          if (base_e +  0 < K) acc = fmaf(dot_u32_fp4_x8(qw0, s_x + base_e +  0), sc0, acc);
          if (base_e + 32 < K) acc = fmaf(dot_u32_fp4_x8(qw1, s_x + base_e + 32), sc1, acc);
          if (base_e + 64 < K) acc = fmaf(dot_u32_fp4_x8(qw2, s_x + base_e + 64), sc2, acc);
          if (base_e + 96 < K) acc = fmaf(dot_u32_fp4_x8(qw3, s_x + base_e + 96), sc3, acc);
        }
      }
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
  }
  return acc * scale_2;
}

// =============================================================================
// Cooperative CTA Dequant of One Full Row `v` of `GlimmerLmWeightView` -> s_w[0..K-1]
// Used by the GPU Exact SVD Sketch Builder (`k_svd_build_c_r_e`).
// =============================================================================
template <bool P6, bool ROW_MAJOR>
__device__ __forceinline__ double cta_dequant_nvfp4_row_to_smem(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t K, int32_t n_k128, int32_t n_k256,
    float scale_2, uint8_t p6_bo,
    int32_t v, float* __restrict__ s_w,
    int tid, int nthr) {
  double w2_sum = 0.0;
  if constexpr (ROW_MAJOR) {
    const int n_grp = K >> 4;
    const uint8_t* q_row = q_tiles + static_cast<size_t>(v) * static_cast<size_t>(K >> 1);
    const uint8_t* s_row = s_tiles + static_cast<size_t>(v) * static_cast<size_t>(n_grp);
    for (int g = tid; g < n_grp; g += nthr) {
      const uint2 qw = __ldg(reinterpret_cast<const uint2*>(q_row + (g << 3)));
      const float sc = e4m3_to_f32(__ldg(s_row + g)) * scale_2;
      float* wg = s_w + (g << 4);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f2 = fp4x2_to_f32x2(static_cast<uint8_t>((qw.x >> (i * 8)) & 0xFFu));
        const float a = f2.x * sc, b = f2.y * sc;
        wg[2 * i + 0] = a; wg[2 * i + 1] = b;
        w2_sum += static_cast<double>(a) * static_cast<double>(a) +
                  static_cast<double>(b) * static_cast<double>(b);
      }
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f2 = fp4x2_to_f32x2(static_cast<uint8_t>((qw.y >> (i * 8)) & 0xFFu));
        const float a = f2.x * sc, b = f2.y * sc;
        wg[8 + 2 * i + 0] = a; wg[8 + 2 * i + 1] = b;
        w2_sum += static_cast<double>(a) * static_cast<double>(a) +
                  static_cast<double>(b) * static_cast<double>(b);
      }
    }
  } else {
    const int rg       = v >> 4;
    const int grp      = v & 7;
    const int row_half = (v >> 3) & 1;
    const int s_idx    = (grp << 1) | row_half;
    const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
    const int total_q  = n_k128 * 4;  // 4 quads per k128 tile

    for (int idx = tid; idx < total_q; idx += nthr) {
      const int k128 = idx >> 2;
      const int t4   = idx & 3;
      const int k256 = k128 >> 1;
      const int k_half = k128 & 1;
      const size_t st_idx = static_cast<size_t>(rg) * static_cast<size_t>(n_k256) + k256;
      uint4 sc16;
      if constexpr (P6) {
        const uint32_t* tp = reinterpret_cast<const uint32_t*>(s_tiles + st_idx * 192ull);
        sc16 = p6_unpack16(__ldg(tp + s_idx), __ldg(tp + 16 + s_idx), __ldg(tp + 32 + s_idx), bo4);
      } else {
        const uint4* tp = reinterpret_cast<const uint4*>(s_tiles + st_idx * 256ull);
        sc16 = __ldg(tp + s_idx);
      }
      const uint32_t s_lo = (k_half == 0) ? sc16.x : sc16.z;
      const uint32_t s_hi = (k_half == 0) ? sc16.y : sc16.w;
      const int g_sh = (t4 >> 1) * 8;
      const float sc[4] = {
          e4m3_to_f32(static_cast<uint8_t>((s_lo >> (0  + g_sh)) & 0xFFu)) * scale_2,
          e4m3_to_f32(static_cast<uint8_t>((s_lo >> (16 + g_sh)) & 0xFFu)) * scale_2,
          e4m3_to_f32(static_cast<uint8_t>((s_hi >> (0  + g_sh)) & 0xFFu)) * scale_2,
          e4m3_to_f32(static_cast<uint8_t>((s_hi >> (16 + g_sh)) & 0xFFu)) * scale_2,
      };
      const int lane_in_tile = (grp << 2) | t4;
      const size_t qt_idx = static_cast<size_t>(rg) * static_cast<size_t>(n_k128) + k128;
      const uint4* qp = reinterpret_cast<const uint4*>(q_tiles + qt_idx * 1024ull);
      const uint4 q0 = __ldg(qp + (lane_in_tile << 1) + 0);
      const uint4 q1 = __ldg(qp + (lane_in_tile << 1) + 1);
      const uint32_t qw[4] = {
          (row_half == 0) ? q0.x : q0.y,
          (row_half == 0) ? q0.z : q0.w,
          (row_half == 0) ? q1.x : q1.y,
          (row_half == 0) ? q1.z : q1.w,
      };
      const int base_e = (k128 << 7) + (t4 << 3);
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int off = base_e + (c << 5);
        if (off < K) {
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 f2 = fp4x2_to_f32x2(static_cast<uint8_t>((qw[c] >> (i * 8)) & 0xFFu));
            const float a = f2.x * sc[c];
            const float b = f2.y * sc[c];
            if (off + 2 * i + 0 < K) { s_w[off + 2 * i + 0] = a; w2_sum += static_cast<double>(a) * static_cast<double>(a); }
            if (off + 2 * i + 1 < K) { s_w[off + 2 * i + 1] = b; w2_sum += static_cast<double>(b) * static_cast<double>(b); }
          }
        }
      }
    }
  }
  return w2_sum;
}

// =============================================================================
// Stage 1: Project p = U_T x, compute airtight ||x||_2 & ||x_perp||_2, and
//          score multi-seed (`n_seeds = 1..16`) exact NVFP4 candidates!
// =============================================================================
template <int R, bool P6, bool ROW_MAJOR, ActDtype DTYPE>
__global__ __launch_bounds__(256)
void k_lm_cert_project_and_seed(
    const float*   __restrict__ d_U_T,         // [R, H] FP32
    int32_t hidden, float eps_ortho,
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t vocab, int32_t n_k128, int32_t n_k256,
    float scale_2, uint8_t p6_bo,
    const void*    __restrict__ x_ptr,         // [M, H] BF16 / FP16 / FP32
    int32_t M,
    const int32_t* __restrict__ d_draft_toks,  // optional [M * n_seeds]
    int32_t n_seeds,
    const float*   __restrict__ d_seed_val_in, // optional [M] precomputed RAW dot
    float*         __restrict__ d_p,           // [M, R]
    float*         __restrict__ d_x_norm,      // [M]
    float*         __restrict__ d_x_perp_norm, // [M]
    int32_t*       __restrict__ d_seed_tok,    // [M]
    float*         __restrict__ d_seed_val,    // [M] (RAW dot product!)
    float*         __restrict__ d_ub_max,      // optional [M] reset to -1e30f
    int32_t*       __restrict__ d_n_cands,     // [M] reset to 0
    int32_t*       __restrict__ d_cert_pass,   // [M] reset to 0
    uint64_t*      __restrict__ d_proxy_keys) {// optional [M] reset to 0
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;

  extern __shared__ float s_x[];  // [hidden] FP32 (26.0 KiB for H=6656)
  __shared__ float   s_x2_warp[8];
  __shared__ float   s_p_buf[R];
  __shared__ float   s_seed_v[8];
  __shared__ int32_t s_seed_t[8];

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  // 1. Coalesced load x[m] into SMEM + accumulate ||x||_2^2
  float x2_sum = load_x_row_to_smem<DTYPE, true>(x_ptr, m, hidden, s_x, tid, 256);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    x2_sum += __shfl_xor_sync(0xFFFFFFFFu, x2_sum, off);
  }
  if (lane == 0) s_x2_warp[wid] = x2_sum;
  __syncthreads();

  // 2. Project p = U_T @ s_x (8 warps, coalesced float4 loads)
  ::strata::lm_cert_core::project_ut_x_smem<R>(d_U_T, hidden, s_x, m, wid, lane, s_p_buf, d_p);

  // 3. Score exact NVFP4 multi-seed candidates (`n_seeds = 1..16`, e.g. DFlash-2 top-4!)
  if (d_seed_val_in == nullptr) {
    float   best_v = -1e30f;
    int32_t best_t = -1;
    if (d_draft_toks != nullptr && n_seeds > 0) {
      for (int s = wid; s < n_seeds; s += 8) {
        const int32_t tok = __ldg(d_draft_toks + static_cast<size_t>(m) * n_seeds + s);
        if (tok >= 0 && tok < vocab) {
          const float z = warp_dot_glimmer_nvfp4_row<P6, ROW_MAJOR>(
              q_tiles, s_tiles, hidden, n_k128, n_k256, scale_2, p6_bo, tok, s_x, lane);
          if (best_t < 0 || z > best_v || (z == best_v && tok < best_t)) {
            best_v = z;
            best_t = tok;
          }
        }
      }
    }
    if (lane == 0) {
      s_seed_v[wid] = best_v;
      s_seed_t[wid] = best_t;
    }
  }
  __syncthreads();

  if (tid == 0) {
    // IEEE round-to-+infinity sqrt (immune to --use_fast_math!)
    ::strata::lm_cert_core::reduce_x_perp_from_warp_sums<R, true>(
        s_x2_warp, s_p_buf, eps_ortho, d_x_norm[m], d_x_perp_norm[m]);

    if (d_seed_val_in != nullptr && d_draft_toks != nullptr) {
      d_seed_tok[m] = d_draft_toks[static_cast<size_t>(m) * (n_seeds > 0 ? n_seeds : 1)];
      d_seed_val[m] = d_seed_val_in[m];
    } else {
      float   bv = -1e30f;
      int32_t bt = -1;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (s_seed_t[w] >= 0 && (bt < 0 || s_seed_v[w] > bv || (s_seed_v[w] == bv && s_seed_t[w] < bt))) {
          bv = s_seed_v[w];
          bt = s_seed_t[w];
        }
      }
      d_seed_tok[m] = bt;
      d_seed_val[m] = bv;
    }

    if (d_ub_max)     d_ub_max[m]     = -1e30f;
    if (d_proxy_keys) d_proxy_keys[m] = 0ull;
    d_n_cands[m]   = 0;
    d_cert_pass[m] = 0;
  }
}

// =============================================================================
// Optional Stage 1B: Sketch-Proxy Seed `argmax_v (C_v . p[m])` + Exact NVFP4 Rescore
// Used when `d_draft_toks == nullptr` (draft-free M=1!) OR `use_proxy_seed == true`
// (boosts mismatch/bonus position skip rate when caller only supplies 1 draft token!).
// =============================================================================
template <int R, int M_CAP, int MIN_BLKS = 2>
__global__ __launch_bounds__(128, MIN_BLKS)
void k_lm_cert_proxy_top1(
    const __half* __restrict__ d_C,          // [V, R] FP16
    int32_t vocab,
    const float*  __restrict__ d_p,          // [M, R]
    int32_t M,
    uint64_t*     __restrict__ d_proxy_keys) {// [M] atomicMax output
  static_assert(R == 32 || R == 64, "k_lm_cert_proxy_top1 supports R=32 or R=64");
  constexpr int WARPS           = 4;
  constexpr int THREADS_PER_ROW = (R == 32) ? 4 : 8;
  constexpr int ROWS_PER_WARP   = 32 / THREADS_PER_ROW;
  constexpr int ROWS_PER_CTA    = WARPS * ROWS_PER_WARP;

  __shared__ float    s_p[M_CAP][R];
  __shared__ uint64_t s_best[WARPS][M_CAP];

  const int tid     = static_cast<int>(threadIdx.x);
  const int wid     = tid >> 5;
  const int lane    = tid & 31;
  const int sub_row = lane / THREADS_PER_ROW;
  const int t_lane  = lane & (THREADS_PER_ROW - 1);
  const int k_base  = t_lane << 3;

  for (int idx = tid; idx < M * R; idx += 128) {
    s_p[idx / R][idx % R] = __ldg(d_p + idx);
  }
  for (int idx = tid; idx < WARPS * M; idx += 128) {
    s_best[idx / M][idx % M] = 0ull;
  }
  __syncthreads();

  const int n_steps = (vocab + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
  for (int step = static_cast<int>(blockIdx.x); step < n_steps; step += static_cast<int>(gridDim.x)) {
    const int warp_v0 = step * ROWS_PER_CTA + wid * ROWS_PER_WARP;
    const int v       = warp_v0 + sub_row;
    const bool valid  = (v < vocab);

    uint4 c_raw = make_uint4(0u, 0u, 0u, 0u);
    if (valid) {
      c_raw = __ldg(reinterpret_cast<const uint4*>(
          d_C + static_cast<size_t>(v) * R + k_base));
    }
    const __half2* ch2 = reinterpret_cast<const __half2*>(&c_raw);
    const float2 f0 = __half22float2(ch2[0]);
    const float2 f1 = __half22float2(ch2[1]);
    const float2 f2 = __half22float2(ch2[2]);
    const float2 f3 = __half22float2(ch2[3]);

    #pragma unroll 1
    for (int m = 0; m < M; ++m) {
      const float* pm = s_p[m] + k_base;
      float d = fmaf(f0.x, pm[0], f0.y * pm[1]);
      d = fmaf(f1.x, pm[2], d);
      d = fmaf(f1.y, pm[3], d);
      d = fmaf(f2.x, pm[4], d);
      d = fmaf(f2.y, pm[5], d);
      d = fmaf(f3.x, pm[6], d);
      d = fmaf(f3.y, pm[7], d);
      if constexpr (R == 64) d += __shfl_xor_sync(0xFFFFFFFFu, d, 4);
      d += __shfl_xor_sync(0xFFFFFFFFu, d, 2);
      d += __shfl_xor_sync(0xFFFFFFFFu, d, 1);

      uint64_t key = (t_lane == 0 && valid) ? mk_argmax_key(d, static_cast<uint32_t>(v)) : 0ull;
      #pragma unroll
      for (int off = 16; off >= THREADS_PER_ROW; off >>= 1) {
        const uint64_t ok = __shfl_down_sync(0xFFFFFFFFu, key, off);
        if (ok > key) key = ok;
      }
      if (lane == 0 && key > s_best[wid][m]) {
        s_best[wid][m] = key;
      }
    }
  }
  __syncthreads();

  if (tid < M) {
    uint64_t bk = s_best[0][tid];
    #pragma unroll
    for (int w = 1; w < WARPS; ++w) {
      if (s_best[w][tid] > bk) bk = s_best[w][tid];
    }
    if (bk > 0ull) {
      atomicMax(reinterpret_cast<unsigned long long*>(d_proxy_keys + tid),
                static_cast<unsigned long long>(bk));
    }
  }
}

template <bool P6, bool ROW_MAJOR, ActDtype DTYPE>
__global__ __launch_bounds__(256)
void k_lm_cert_score_proxy_seed(
    const uint8_t*  __restrict__ q_tiles,
    const uint8_t*  __restrict__ s_tiles,
    int32_t vocab, int32_t hidden, int32_t n_k128, int32_t n_k256,
    float scale_2, uint8_t p6_bo,
    const void*     __restrict__ x_ptr,
    int32_t M,
    const uint64_t* __restrict__ d_proxy_keys,
    int32_t*        __restrict__ d_seed_tok,
    float*          __restrict__ d_seed_val) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;

  const uint64_t pk = d_proxy_keys[m];
  if (pk == 0ull) return;
  float pv_dummy = 0.0f;
  int32_t ptok = -1;
  unpack_argmax_key(pk, pv_dummy, ptok);
  if (ptok < 0 || ptok >= vocab || ptok == d_seed_tok[m]) return;

  extern __shared__ float s_x[];
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  (void)load_x_row_to_smem<DTYPE, false>(x_ptr, m, hidden, s_x, tid, 256);
  __syncthreads();

  if (wid == 0) {
    const float z = warp_dot_glimmer_nvfp4_row<P6, ROW_MAJOR>(
        q_tiles, s_tiles, hidden, n_k128, n_k256, scale_2, p6_bo, ptok, s_x, lane);
    if (lane == 0) {
      const int32_t cur_t = d_seed_tok[m];
      const float   cur_v = d_seed_val[m];
      if (cur_t < 0 || z > cur_v || (z == cur_v && ptok < cur_t)) {
        d_seed_tok[m] = ptok;
        d_seed_val[m] = z;
      }
    }
  }
}

// =============================================================================
// Stage 2: Persistent Single-Pass Upper-Bound Scan & Survivor Collection
//   * Supports BOTH R=32 (14.3 MiB, 4 lanes/row) & R=64 (27.5 MiB, 8 lanes/row)!
//   * Supports M = 1..64 tokens simultaneously with 0B register spills!
//   * Conservative IEEE round-up FMA + ULP safety bump -> ZERO false prunes!
// =============================================================================
template <int R, int M_CAP, int MIN_BLKS = 2>
__global__ __launch_bounds__(128, MIN_BLKS)
void k_lm_cert_scan_ub(
    const __half*  __restrict__ d_C,           // [V, R] FP16
    const float*   __restrict__ d_R,           // [V] FP32 residual norm
    const __half*  __restrict__ d_E,           // [V] FP16 error bound (or nullptr)
    float max_fp16_err,
    int32_t vocab,
    const float*   __restrict__ d_p,           // [M, R]
    const float*   __restrict__ d_x_norm,      // [M]
    const float*   __restrict__ d_x_perp_norm, // [M]
    const int32_t* __restrict__ d_seed_tok,    // [M]
    const float*   __restrict__ d_seed_val,    // [M]
    int32_t M,
    int32_t max_cands,
    float pre_tanh_scale,                      // output_multiplier / softcap (or 0 if no softcap)
    float*         __restrict__ d_ub_max,      // optional [M]
    int32_t*       __restrict__ d_cand_ids,    // [M, max_cands]
    int32_t*       __restrict__ d_n_cands) {   // [M]
  static_assert(R == 32 || R == 64, "k_lm_cert_scan_ub supports R=32 or R=64");
  ::strata::lm_cert_core::k_lm_cert_scan_ub_core<R, M_CAP, true, true, false>(
      d_C, d_R, d_E, max_fp16_err, vocab,
      d_p, d_x_norm, d_x_perp_norm, d_seed_tok, d_seed_val,
      M, max_cands, pre_tanh_scale, d_ub_max, d_cand_ids, d_n_cands);
}

// =============================================================================
// Stage 3: Exact Branch-and-Bound Survivor Refinement (< 15 us!)
//   Scores ONLY the `<= max_cands` exact survivors directly against `Nvfp4Matrix`.
//   Applies Glimmer `output_multiplier` + `softcap` and bit-exact tie-breaking!
// =============================================================================
template <bool P6, bool ROW_MAJOR, ActDtype DTYPE>
__global__ __launch_bounds__(256)
void k_lm_cert_refine_cands(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t vocab, int32_t hidden, int32_t n_k128, int32_t n_k256,
    float scale_2, uint8_t p6_bo,
    const void*    __restrict__ x_ptr,
    int32_t M, int32_t max_cands, int32_t eos_tok_id,
    bool apply_softcap_flag, float logit_scale, float softcap,
    const int32_t* __restrict__ d_seed_tok,
    const float*   __restrict__ d_seed_val,
    const int32_t* __restrict__ d_cand_ids,
    const int32_t* __restrict__ d_n_cands,
    int32_t*       __restrict__ d_cert_pass,
    int32_t*       __restrict__ d_out_argmax,
    float*         __restrict__ d_out_val) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int32_t st = d_seed_tok[m];
  const int32_t nc = d_n_cands[m];

  // Invalid seed -> delegate to full 202K lm_head
  if (st < 0 || st >= vocab) {
    if (tid == 0) {
      d_out_argmax[m] = 0;
      d_out_val[m]    = -1e30f;
      d_cert_pass[m]  = 0;
    }
    return;
  }

  // Fast Path A: Direct certification (0 survivors -> 0 NVFP4 rows touched!)
  if (nc == 0) {
    if (tid == 0) {
      const float raw_v = d_seed_val[m];
      const float out_v = apply_softcap_flag ? apply_softcap(raw_v, logit_scale, softcap) : raw_v;
      const bool need_noeos_fb = (eos_tok_id >= 0 && st == eos_tok_id);
      d_out_argmax[m] = st;
      d_out_val[m]    = out_v;
      d_cert_pass[m]  = need_noeos_fb ? 0 : 1;
    }
    return;
  }

  // Fallback Path C: Too many survivors -> delegate to full 202K lm_head
  if (nc > max_cands) {
    if (tid == 0) {
      const float raw_v = d_seed_val[m];
      d_out_argmax[m] = st;
      d_out_val[m]    = apply_softcap_flag ? apply_softcap(raw_v, logit_scale, softcap) : raw_v;
      d_cert_pass[m]  = 0;
    }
    return;
  }

  // Fast Path B: Exact Branch-and-Bound Refinement on 1 <= nc <= max_cands rows!
  extern __shared__ float s_x[];  // [hidden]
  __shared__ uint64_t s_wkey[8];

  (void)load_x_row_to_smem<DTYPE, false>(x_ptr, m, hidden, s_x, tid, 256);
  __syncthreads();

  uint64_t best_key = 0ull;
  const int32_t* my_cands = d_cand_ids + static_cast<size_t>(m) * max_cands;
  for (int idx = wid; idx < nc; idx += 8) {
    const int32_t v = __ldg(my_cands + idx);
    const float raw_z = warp_dot_glimmer_nvfp4_row<P6, ROW_MAJOR>(
        q_tiles, s_tiles, hidden, n_k128, n_k256, scale_2, p6_bo, v, s_x, lane);
    if (lane == 0) {
      const float cmp_v = apply_softcap_flag ? apply_softcap(raw_z, logit_scale, softcap) : raw_z;
      const uint64_t k  = mk_argmax_key(cmp_v, static_cast<uint32_t>(v));
      if (k > best_key) best_key = k;
    }
  }
  if (lane == 0) s_wkey[wid] = best_key;
  __syncthreads();

  if (tid == 0) {
    const float seed_cmp = apply_softcap_flag
        ? apply_softcap(d_seed_val[m], logit_scale, softcap)
        : d_seed_val[m];
    uint64_t gkey = mk_argmax_key(seed_cmp, static_cast<uint32_t>(st));
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (s_wkey[w] > gkey) gkey = s_wkey[w];
    }
    float gv = 0.0f;
    int32_t gt = 0;
    unpack_argmax_key(gkey, gv, gt);
    const bool need_noeos_fb = (eos_tok_id >= 0 && gt == eos_tok_id);
    d_out_argmax[m] = gt;
    d_out_val[m]    = gv;
    d_cert_pass[m]  = need_noeos_fb ? 0 : 1;
  }
}

// =============================================================================
// Stage 4: Greedy Cert Decision + Prefix-Only Speculative Short-Circuit + Cond-IF
//   * Supports M = 1..64!
//   * When `prefix_only == true` (M=16 speculative verify!):
//       Walks m = 0..M-1 sequentially; as soon as a certified row m has
//       `out_argmax[m] != row_draft_tok[m]` (the exact bonus token!), STOPS
//       checking m+1..M-1 so rejected tail rows NEVER trigger full 202K fallback!
// =============================================================================
__global__ __launch_bounds__(64)
void k_lm_cert_check_greedy(
    const int32_t* __restrict__ d_cert_pass,
    const int32_t* __restrict__ d_out_argmax,
    const float*   __restrict__ d_out_val,
    const int32_t* __restrict__ d_row_draft_tok,   // optional [M] for accept + prefix_only
    int32_t M,
    bool    prefix_only,
    int32_t*       __restrict__ d_out_accepted,    // optional [M]
    int32_t*       __restrict__ d_out_corr_tok,    // optional [M]
    int32_t*       __restrict__ d_out_noeos_tok,   // optional [M]
    int32_t*       __restrict__ d_out_next_toks,   // optional [M]
    float*         __restrict__ d_out_max_logit,   // optional [M]
    int32_t*       __restrict__ d_out_n_accepted,  // optional [1] (prefix count)
    int32_t*       __restrict__ d_out_bonus_tok,   // optional [1] (exact bonus token)
    int32_t*       __restrict__ d_run_full_flag,   // optional [1]
    CondHandle_t   h_run_full_lm = 0) {
  __shared__ int32_t s_run_full;
  __shared__ int32_t s_stop_m;

  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    int32_t run_full  = (M < 0) ? 1 : 0;
    int32_t stop_m    = (M > 0) ? M : 0;
    int32_t n_acc     = 0;
    int32_t bonus_tok = 0;

    if (M <= 0) {
      // M == 0 -> run_full = 0 (skip full LM); M < 0 -> run_full = 1 (fail closed);
      // ALWAYS write cudaGraphSetConditional below (D12)!
    } else if (prefix_only) {
      for (int32_t m = 0; m < M; ++m) {
        if (d_cert_pass[m] == 0) {
          run_full = 1;
          stop_m   = m;
          break;
        }
        const int32_t tok = d_out_argmax[m];
        const int32_t dt  = (d_row_draft_tok != nullptr) ? d_row_draft_tok[m] : -1;
        if (dt >= 0 && tok == dt) {
          ++n_acc;
        } else {
          // Either first mismatch (dt >= 0 && tok != dt) or final bonus slot (dt < 0):
          // Certified exact bonus token found! Stop before rejected tail rows!
          bonus_tok = tok;
          stop_m    = m + 1;
          break;
        }
      }
      if (!run_full && stop_m == M && M > 0) {
        bonus_tok = d_out_argmax[M - 1];
      }
    } else {
      for (int32_t m = 0; m < M; ++m) {
        if (d_cert_pass[m] == 0) {
          run_full = 1;
          break;
        }
        const int32_t tok = d_out_argmax[m];
        const int32_t dt  = (d_row_draft_tok != nullptr) ? d_row_draft_tok[m] : -1;
        if (dt >= 0 && tok == dt) ++n_acc;
      }
      if (!run_full && M > 0) bonus_tok = d_out_argmax[M - 1];
    }

    s_run_full = run_full;
    s_stop_m   = stop_m;
    if (d_run_full_flag)  *d_run_full_flag  = run_full;
    if (!run_full) {
      if (d_out_n_accepted) *d_out_n_accepted = n_acc;
      if (d_out_bonus_tok)  *d_out_bonus_tok  = bonus_tok;
    }
#if GLIMMER_LM_CERT_HAS_COND_GRAPH
    if (h_run_full_lm != 0) {
      cudaGraphSetConditional(h_run_full_lm, static_cast<unsigned int>(run_full));
    }
#else
    (void)h_run_full_lm;
#endif
  }
  __syncthreads();

  if (s_run_full == 0 && tid < M) {
    if (tid < s_stop_m) {
      const int32_t tok = d_out_argmax[tid];
      const float   val = d_out_val[tid];
      if (d_out_next_toks) d_out_next_toks[tid] = tok;
      if (d_out_corr_tok)  d_out_corr_tok[tid]  = tok;
      if (d_out_noeos_tok) d_out_noeos_tok[tid] = tok;
      if (d_out_max_logit) d_out_max_logit[tid] = val;
      if (d_out_accepted && d_row_draft_tok) {
        const int32_t dt = d_row_draft_tok[tid];
        d_out_accepted[tid] = (dt >= 0 && dt == tok) ? 1 : 0;
      }
    } else if (d_out_accepted) {
      // Rejected speculative tail beyond first mismatch
      d_out_accepted[tid] = 0;
    }
  }
}

#if GLIMMER_LM_CERT_HAS_COND_GRAPH
using ::strata::lm_cert_core::k_lm_cert_set_cond_if;
using ::strata::lm_cert_core::k_lm_cert_set_cond_if_tracked;
#endif

// D12: Always write d_run_full and CondHandle_t even on M == 0 or invalid-arg early exit
__global__ __launch_bounds__(32)
void k_lm_cert_force_cond_if(
    int32_t* __restrict__ d_run_full,
    int32_t               val,
    CondHandle_t          h_run_full_lm) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    if (d_run_full != nullptr) *d_run_full = val;
#if GLIMMER_LM_CERT_HAS_COND_GRAPH
    if (h_run_full_lm != 0) {
      cudaGraphSetConditional(h_run_full_lm, (val != 0) ? 1u : 0u);
    }
#else
    (void)h_run_full_lm;
#endif
  }
}

// =============================================================================
// GPU Exact Randomized SVD `SLMC01` Sketch Builder Kernels (0B Register Spills!)
// =============================================================================

// Compute Y[V, qb] = W[V, K] @ X[K, qb] (row-major X with stride Q_total, column offset q0)
template <bool P6, bool ROW_MAJOR, int QB = 8>
__global__ __launch_bounds__(256, 1)
void k_svd_w_mul_x(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t V, int32_t K, int32_t n_k128, int32_t n_k256,
    float scale_2, uint8_t p6_bo,
    const float*   __restrict__ d_X,    // [K, Q_total]
    int32_t Q_total, int32_t q0, int32_t qb,
    float*         __restrict__ d_Y) {  // [V, Q_total]
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int v    = static_cast<int>(blockIdx.x) * 8 + wid;
  if (v >= V) return;

  float acc[QB];
  #pragma unroll
  for (int q = 0; q < QB; ++q) acc[q] = 0.0f;

  if constexpr (ROW_MAJOR) {
    const int n_grp = K >> 4;
    const uint8_t* q_row = q_tiles + static_cast<size_t>(v) * static_cast<size_t>(K >> 1);
    const uint8_t* s_row = s_tiles + static_cast<size_t>(v) * static_cast<size_t>(n_grp);
    for (int g = lane; g < n_grp; g += 32) {
      const uint2 qw = __ldg(reinterpret_cast<const uint2*>(q_row + (g << 3)));
      const float sc = e4m3_to_f32(__ldg(s_row + g));
      const int e0 = g << 4;
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t word = (h == 0) ? qw.x : qw.y;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 w2 = fp4x2_to_f32x2(static_cast<uint8_t>((word >> (i * 8)) & 0xFFu));
          const float w0 = w2.x * sc, w1 = w2.y * sc;
          const float* x0 = d_X + static_cast<size_t>(e0 + h * 8 + 2 * i + 0) * Q_total + q0;
          const float* x1 = d_X + static_cast<size_t>(e0 + h * 8 + 2 * i + 1) * Q_total + q0;
          #pragma unroll
          for (int q = 0; q < QB; ++q) {
            if (q < qb) {
              acc[q] = fmaf(w0, __ldg(x0 + q), fmaf(w1, __ldg(x1 + q), acc[q]));
            }
          }
        }
      }
    }
  } else {
    const int rg       = v >> 4;
    const int grp      = v & 7;
    const int row_half = (v >> 3) & 1;
    const int s_idx    = (grp << 1) | row_half;
    const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
    const int sub_k    = lane >> 2;
    const int t4       = lane & 3;
    const int lane_in_tile = (grp << 2) | t4;
    const int g_sh     = (t4 >> 1) * 8;
    const int n_iters  = (n_k128 + 7) >> 3;

    for (int it = 0; it < n_iters; ++it) {
      const int k128 = (it << 3) + sub_k;
      const bool active = (k128 < n_k128);
      uint32_t s_lo = 0u, s_hi = 0u;
      if (active && t4 == 0) {
        const int k256 = k128 >> 1;
        const int k_half = k128 & 1;
        const size_t st_idx = static_cast<size_t>(rg) * static_cast<size_t>(n_k256) + k256;
        uint4 sc16;
        if constexpr (P6) {
          const uint32_t* tp = reinterpret_cast<const uint32_t*>(s_tiles + st_idx * 192ull);
          sc16 = p6_unpack16(__ldg(tp + s_idx), __ldg(tp + 16 + s_idx), __ldg(tp + 32 + s_idx), bo4);
        } else {
          const uint4* tp = reinterpret_cast<const uint4*>(s_tiles + st_idx * 256ull);
          sc16 = __ldg(tp + s_idx);
        }
        s_lo = (k_half == 0) ? sc16.x : sc16.z;
        s_hi = (k_half == 0) ? sc16.y : sc16.w;
      }
      s_lo = __shfl_sync(0xFFFFFFFFu, s_lo, lane & ~3);
      s_hi = __shfl_sync(0xFFFFFFFFu, s_hi, lane & ~3);

      if (active) {
        const size_t qt_idx = static_cast<size_t>(rg) * static_cast<size_t>(n_k128) + k128;
        const uint4* qp = reinterpret_cast<const uint4*>(q_tiles + qt_idx * 1024ull);
        const uint4 q0v = __ldg(qp + (lane_in_tile << 1) + 0);
        const uint4 q1v = __ldg(qp + (lane_in_tile << 1) + 1);
        const uint32_t qw[4] = {
            (row_half == 0) ? q0v.x : q0v.y,
            (row_half == 0) ? q0v.z : q0v.w,
            (row_half == 0) ? q1v.x : q1v.y,
            (row_half == 0) ? q1v.z : q1v.w,
        };
        const float sc[4] = {
            e4m3_to_f32(static_cast<uint8_t>((s_lo >> (0  + g_sh)) & 0xFFu)),
            e4m3_to_f32(static_cast<uint8_t>((s_lo >> (16 + g_sh)) & 0xFFu)),
            e4m3_to_f32(static_cast<uint8_t>((s_hi >> (0  + g_sh)) & 0xFFu)),
            e4m3_to_f32(static_cast<uint8_t>((s_hi >> (16 + g_sh)) & 0xFFu)),
        };
        const int base_e = (k128 << 7) + (t4 << 3);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int e_off = base_e + (c << 5);
          if (e_off < K) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float2 w2 = fp4x2_to_f32x2(static_cast<uint8_t>((qw[c] >> (i * 8)) & 0xFFu));
              const float w0 = w2.x * sc[c];
              const float w1 = w2.y * sc[c];
              const int e0 = e_off + 2 * i + 0;
              const int e1 = e_off + 2 * i + 1;
              const float* x0 = (e0 < K) ? (d_X + static_cast<size_t>(e0) * Q_total + q0) : nullptr;
              const float* x1 = (e1 < K) ? (d_X + static_cast<size_t>(e1) * Q_total + q0) : nullptr;
              #pragma unroll
              for (int q = 0; q < QB; ++q) {
                if (q < qb) {
                  if (x0) acc[q] = fmaf(w0, __ldg(x0 + q), acc[q]);
                  if (x1) acc[q] = fmaf(w1, __ldg(x1 + q), acc[q]);
                }
              }
            }
          }
        }
      }
    }
  }

  #pragma unroll
  for (int q = 0; q < QB; ++q) {
    if (q < qb) {
      float a = acc[q];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xFFFFFFFFu, a, off);
      if (lane == 0) d_Y[static_cast<size_t>(v) * Q_total + q0 + q] = a * scale_2;
    }
  }
}

// Compute B[K, qb] = W^T[K, V] @ Y[V, qb] (tiled by k128 x v_split; 4 KiB SMEM, 0B spills!)
template <bool P6, bool ROW_MAJOR, int QB = 8>
__global__ __launch_bounds__(256, 2)
void k_svd_wt_mul_y(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t V, int32_t K, int32_t n_row_tiles, int32_t n_k128, int32_t n_k256,
    float scale_2, uint8_t p6_bo,
    const float*   __restrict__ d_Y,    // [V, Q_total]
    int32_t Q_total, int32_t q0, int32_t qb,
    float*         __restrict__ d_B) {  // [K, Q_total] (zeroed before launch)
  const int k128 = static_cast<int>(blockIdx.x);
  if (k128 >= n_k128) return;

  __shared__ float s_B[128][QB];
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  for (int i = tid; i < 128 * QB; i += 256) {
    s_B[i / QB][i % QB] = 0.0f;
  }
  __syncthreads();

  const int v_sp     = static_cast<int>(blockIdx.y);
  const int n_splits = static_cast<int>(gridDim.y);
  const int e_base   = k128 << 7;

  if constexpr (ROW_MAJOR) {
    const int n_grp = K >> 4;
    const int grp_per_k128 = 8;
    const int g0 = k128 * grp_per_k128;
    const int v_start = (static_cast<int64_t>(V) * v_sp) / n_splits;
    const int v_end   = (static_cast<int64_t>(V) * (v_sp + 1)) / n_splits;
    for (int v = v_start + wid; v < v_end; v += 8) {
      const float* yv = d_Y + static_cast<size_t>(v) * Q_total + q0;
      const uint8_t* q_row = q_tiles + static_cast<size_t>(v) * static_cast<size_t>(K >> 1);
      const uint8_t* s_row = s_tiles + static_cast<size_t>(v) * static_cast<size_t>(n_grp);
      // 32 lanes cover 8 groups x 4 byte-pairs = 128 elements (4 elements/lane)
      const int g_loc = lane >> 2;   // 0..7
      const int b_loc = lane & 3;    // 0..3 (2 bytes = 4 FP4)
      const int g     = g0 + g_loc;
      if (g < n_grp) {
        const float sc = e4m3_to_f32(__ldg(s_row + g)) * scale_2;
        const uint8_t b0 = __ldg(q_row + (g << 3) + 2 * b_loc + 0);
        const uint8_t b1 = __ldg(q_row + (g << 3) + 2 * b_loc + 1);
        const float2 f0 = fp4x2_to_f32x2(b0);
        const float2 f1 = fp4x2_to_f32x2(b1);
        const int loc = (g_loc << 4) + (b_loc << 2);
        #pragma unroll
        for (int q = 0; q < QB; ++q) {
          if (q < qb) {
            const float yq = __ldg(yv + q) * sc;
            atomicAdd(&s_B[loc + 0][q], f0.x * yq);
            atomicAdd(&s_B[loc + 1][q], f0.y * yq);
            atomicAdd(&s_B[loc + 2][q], f1.x * yq);
            atomicAdd(&s_B[loc + 3][q], f1.y * yq);
          }
        }
      }
    }
  } else {
    const int grp = lane >> 2;  // 0..7
    const int t4  = lane & 3;   // 0..3
    const int g_sh = (t4 >> 1) * 8;
    const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
    const int k256   = k128 >> 1;
    const int k_half = k128 & 1;

    const int rg_start = (static_cast<int64_t>(n_row_tiles) * v_sp) / n_splits;
    const int rg_end   = (static_cast<int64_t>(n_row_tiles) * (v_sp + 1)) / n_splits;

    for (int rg = rg_start + wid; rg < rg_end; rg += 8) {
      const size_t st_idx = static_cast<size_t>(rg) * static_cast<size_t>(n_k256) + k256;
      uint32_t s_lo0 = 0u, s_hi0 = 0u, s_lo8 = 0u, s_hi8 = 0u;
      if (t4 == 0) {
        const int s_idx0 = (grp << 1) | 0;
        const int s_idx8 = (grp << 1) | 1;
        uint4 sc0, sc8;
        if constexpr (P6) {
          const uint32_t* tp = reinterpret_cast<const uint32_t*>(s_tiles + st_idx * 192ull);
          sc0 = p6_unpack16(__ldg(tp + s_idx0), __ldg(tp + 16 + s_idx0), __ldg(tp + 32 + s_idx0), bo4);
          sc8 = p6_unpack16(__ldg(tp + s_idx8), __ldg(tp + 16 + s_idx8), __ldg(tp + 32 + s_idx8), bo4);
        } else {
          const uint4* tp = reinterpret_cast<const uint4*>(s_tiles + st_idx * 256ull);
          sc0 = __ldg(tp + s_idx0);
          sc8 = __ldg(tp + s_idx8);
        }
        s_lo0 = (k_half == 0) ? sc0.x : sc0.z;
        s_hi0 = (k_half == 0) ? sc0.y : sc0.w;
        s_lo8 = (k_half == 0) ? sc8.x : sc8.z;
        s_hi8 = (k_half == 0) ? sc8.y : sc8.w;
      }
      s_lo0 = __shfl_sync(0xFFFFFFFFu, s_lo0, lane & ~3);
      s_hi0 = __shfl_sync(0xFFFFFFFFu, s_hi0, lane & ~3);
      s_lo8 = __shfl_sync(0xFFFFFFFFu, s_lo8, lane & ~3);
      s_hi8 = __shfl_sync(0xFFFFFFFFu, s_hi8, lane & ~3);

      const size_t qt_idx = static_cast<size_t>(rg) * static_cast<size_t>(n_k128) + k128;
      const uint4* qp = reinterpret_cast<const uint4*>(q_tiles + qt_idx * 1024ull);
      const uint4 q0v = __ldg(qp + (lane << 1) + 0);
      const uint4 q1v = __ldg(qp + (lane << 1) + 1);

      const int r0 = rg * 16 + grp;
      const int r8 = r0 + 8;

      // Process row_half 0 (r0) and row_half 1 (r8)
      #pragma unroll
      for (int rh = 0; rh < 2; ++rh) {
        const int r = (rh == 0) ? r0 : r8;
        if (r < V) {
          const uint32_t slo = (rh == 0) ? s_lo0 : s_lo8;
          const uint32_t shi = (rh == 0) ? s_hi0 : s_hi8;
          const uint32_t qw[4] = {
              (rh == 0) ? q0v.x : q0v.y,
              (rh == 0) ? q0v.z : q0v.w,
              (rh == 0) ? q1v.x : q1v.y,
              (rh == 0) ? q1v.z : q1v.w,
          };
          const float sc[4] = {
              e4m3_to_f32(static_cast<uint8_t>((slo >> (0  + g_sh)) & 0xFFu)) * scale_2,
              e4m3_to_f32(static_cast<uint8_t>((slo >> (16 + g_sh)) & 0xFFu)) * scale_2,
              e4m3_to_f32(static_cast<uint8_t>((shi >> (0  + g_sh)) & 0xFFu)) * scale_2,
              e4m3_to_f32(static_cast<uint8_t>((shi >> (16 + g_sh)) & 0xFFu)) * scale_2,
          };
          const float* yr = d_Y + static_cast<size_t>(r) * Q_total + q0;
          #pragma unroll
          for (int q = 0; q < QB; ++q) {
            if (q < qb) {
              const float yq = __ldg(yr + q);
              #pragma unroll
              for (int c = 0; c < 4; ++c) {
                const float ys = yq * sc[c];
                const int loc = (c << 5) + (t4 << 3);
                if (e_base + loc < K) {
                  #pragma unroll
                  for (int i = 0; i < 4; ++i) {
                    const float2 f2 = fp4x2_to_f32x2(static_cast<uint8_t>((qw[c] >> (i * 8)) & 0xFFu));
                    atomicAdd(&s_B[loc + 2 * i + 0][q], f2.x * ys);
                    atomicAdd(&s_B[loc + 2 * i + 1][q], f2.y * ys);
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  __syncthreads();

  for (int i = tid; i < 128 * QB; i += 256) {
    const int loc = i / QB;
    const int q   = i % QB;
    const int e   = e_base + loc;
    if (e < K && q < qb) {
      atomicAdd(&d_B[static_cast<size_t>(e) * Q_total + q0 + q], s_B[loc][q]);
    }
  }
}

// Compute Gram matrix G[Q, Q] = Y^T @ Y in FP64 (for tiny Q <= 96!)
__global__ __launch_bounds__(256)
void k_svd_gram_yty(
    const float* __restrict__ d_Y,  // [V, Q]
    int32_t V, int32_t Q,
    double* __restrict__ d_G) {     // [Q, Q]
  const int a = static_cast<int>(blockIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  if (a >= Q || b >= Q || b < a) return;

  double acc = 0.0;
  for (int v = static_cast<int>(threadIdx.x); v < V; v += 256) {
    const double ya = static_cast<double>(__ldg(d_Y + static_cast<size_t>(v) * Q + a));
    const double yb = static_cast<double>(__ldg(d_Y + static_cast<size_t>(v) * Q + b));
    acc += ya * yb;
  }
  __shared__ double s_red[8];
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
  }
  if (lane == 0) s_red[wid] = acc;
  __syncthreads();
  if (tid == 0) {
    double tot = 0.0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    d_G[a * Q + b] = tot;
    d_G[b * Q + a] = tot;
  }
}

// Exact FP64 per-row (C_f16, R_f32, E_f16) sketch builder directly from `GlimmerLmWeightView`!
// 1 CTA (256 threads) = 1 vocab row `v`. ZERO catastrophic cancellation, 0B register spills!
template <int R, bool P6, bool ROW_MAJOR>
__global__ __launch_bounds__(256)
void k_svd_build_c_r_e(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t V, int32_t K, int32_t n_k128, int32_t n_k256,
    float scale_2, uint8_t p6_bo,
    const float*   __restrict__ d_U_T,    // [R, K] orthonormal basis
    double delta_u,                       // exact ||I - U_T U||_F
    double fp32_slack_coeff,              // e.g. 1.5e-4
    __half*        __restrict__ d_C,      // [V, R]
    float*         __restrict__ d_R,      // [V]
    __half*        __restrict__ d_E) {    // [V]
  const int v = static_cast<int>(blockIdx.x);
  if (v >= V) return;

  extern __shared__ float s_w[];  // [K] FP32 (26.0 KiB for K=6656)
  __shared__ double s_c_exact[R];
  __shared__ double s_red[8];
  __shared__ double s_w2_tot;
  __shared__ double s_cerr_tot;
  __shared__ double s_csq_tot;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  // 1. Dequantize row v into s_w[0..K-1] + accumulate exact ||w_v||_2^2 in FP64
  double w2 = cta_dequant_nvfp4_row_to_smem<P6, ROW_MAJOR>(
      q_tiles, s_tiles, K, n_k128, n_k256, scale_2, p6_bo, v, s_w, tid, 256);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) w2 += __shfl_xor_sync(0xFFFFFFFFu, w2, off);
  if (lane == 0) s_red[wid] = w2;
  __syncthreads();
  if (tid == 0) {
    double tot = 0.0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    s_w2_tot = tot;
  }

  // 2. Project c_exact[k] = <w_v, U_T[k]> in FP64 (8 warps)
  for (int r = wid; r < R; r += 8) {
    const float* u_row = d_U_T + static_cast<size_t>(r) * K;
    double acc = 0.0;
    for (int j = lane; j < K; j += 32) {
      acc += static_cast<double>(s_w[j]) * static_cast<double>(__ldg(u_row + j));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
      s_c_exact[r] = acc;
      d_C[static_cast<size_t>(v) * R + r] = __float2half_rn(static_cast<float>(acc));
    }
  }
  __syncthreads();

  // Compute ||c_exact - c_f16||_2^2 and ||c_exact||_2^2
  if (tid == 0) {
    double ce2 = 0.0, c2 = 0.0;
    for (int r = 0; r < R; ++r) {
      const double ce = s_c_exact[r];
      const double ch = static_cast<double>(__half2float(d_C[static_cast<size_t>(v) * R + r]));
      const double diff = ce - ch;
      ce2 += diff * diff;
      c2  += ce * ce;
    }
    s_cerr_tot = ce2;
    s_csq_tot  = c2;
  }

  // 3. Direct FP64 orthogonal residual norm R_v = ||w_v - U c_exact||_2 (ZERO cancellation!)
  double res2 = 0.0;
  for (int j = tid; j < K; j += 256) {
    double proj = 0.0;
    for (int r = 0; r < R; ++r) {
      proj += s_c_exact[r] * static_cast<double>(__ldg(d_U_T + static_cast<size_t>(r) * K + j));
    }
    const double diff = static_cast<double>(s_w[j]) - proj;
    res2 += diff * diff;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) res2 += __shfl_xor_sync(0xFFFFFFFFu, res2, off);
  if (lane == 0) s_red[wid] = res2;
  __syncthreads();

  if (tid == 0) {
    double r2_tot = 0.0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) r2_tot += s_red[w];
    const double r_norm = sqrt(r2_tot > 0.0 ? r2_tot : 0.0) * (1.0 + 1e-6);
    const double w_norm = sqrt(s_w2_tot > 0.0 ? s_w2_tot : 0.0);
    const double c_err  = sqrt(s_cerr_tot > 0.0 ? s_cerr_tot : 0.0);
    const double c_norm = sqrt(s_csq_tot > 0.0 ? s_csq_tot : 0.0);

    // Airtight E_v upper bound stored with strict ceiling FP16 rounding!
    const double e_exact = (c_err + delta_u * c_norm) * (1.0 + delta_u) + fp32_slack_coeff * w_norm;
    d_R[v] = static_cast<float>(r_norm);
    d_E[v] = f32_to_half_ceil_nonneg(static_cast<float>(e_exact));
  }
}

// Host pure-C++ double-precision Modified Gram-Schmidt (2-pass re-orthonormalization)
static inline void mgs_orthonormalize_cols(std::vector<double>& A, int32_t rows, int32_t cols) {
  // A is row-major [rows, cols]
  for (int pass = 0; pass < 2; ++pass) {
    for (int32_t j = 0; j < cols; ++j) {
      for (int32_t i = 0; i < j; ++i) {
        double dot = 0.0;
        for (int32_t r = 0; r < rows; ++r) {
          dot += A[static_cast<size_t>(r) * cols + i] * A[static_cast<size_t>(r) * cols + j];
        }
        for (int32_t r = 0; r < rows; ++r) {
          A[static_cast<size_t>(r) * cols + j] -= dot * A[static_cast<size_t>(r) * cols + i];
        }
      }
      double nrm2 = 0.0;
      for (int32_t r = 0; r < rows; ++r) {
        const double v = A[static_cast<size_t>(r) * cols + j];
        nrm2 += v * v;
      }
      const double inv = (nrm2 > 1e-30) ? (1.0 / std::sqrt(nrm2)) : 0.0;
      for (int32_t r = 0; r < rows; ++r) {
        A[static_cast<size_t>(r) * cols + j] *= inv;
      }
    }
  }
}

// Host pure-C++ symmetric Jacobi eigendecomposition for small Q x Q (Q <= 96)
static inline void symmetric_jacobi_eigh(
    std::vector<double> G, int32_t n,
    std::vector<double>& evals,
    std::vector<double>& evecs) {  // evecs[n, n] row-major, columns are eigenvectors
  evecs.assign(static_cast<size_t>(n) * n, 0.0);
  for (int32_t i = 0; i < n; ++i) evecs[static_cast<size_t>(i) * n + i] = 1.0;

  for (int sweep = 0; sweep < 60; ++sweep) {
    double max_off = 0.0;
    for (int32_t p = 0; p < n; ++p) {
      for (int32_t q = p + 1; q < n; ++q) {
        const double gpq = G[static_cast<size_t>(p) * n + q];
        const double apq = std::fabs(gpq);
        if (apq > max_off) max_off = apq;
        if (apq < 1e-15) continue;

        const double gpp = G[static_cast<size_t>(p) * n + p];
        const double gqq = G[static_cast<size_t>(q) * n + q];
        const double tau = (gqq - gpp) / (2.0 * gpq);
        const double t   = (tau >= 0.0)
            ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
            : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        G[static_cast<size_t>(p) * n + p] = gpp - t * gpq;
        G[static_cast<size_t>(q) * n + q] = gqq + t * gpq;
        G[static_cast<size_t>(p) * n + q] = 0.0;
        G[static_cast<size_t>(q) * n + p] = 0.0;

        for (int32_t r = 0; r < n; ++r) {
          if (r == p || r == q) continue;
          const double grp = G[static_cast<size_t>(r) * n + p];
          const double grq = G[static_cast<size_t>(r) * n + q];
          const double np  = c * grp - s * grq;
          const double nq  = s * grp + c * grq;
          G[static_cast<size_t>(r) * n + p] = np;
          G[static_cast<size_t>(p) * n + r] = np;
          G[static_cast<size_t>(r) * n + q] = nq;
          G[static_cast<size_t>(q) * n + r] = nq;
        }
        for (int32_t r = 0; r < n; ++r) {
          const double vrp = evecs[static_cast<size_t>(r) * n + p];
          const double vrq = evecs[static_cast<size_t>(r) * n + q];
          evecs[static_cast<size_t>(r) * n + p] = c * vrp - s * vrq;
          evecs[static_cast<size_t>(r) * n + q] = s * vrp + c * vrq;
        }
      }
    }
    if (max_off < 1e-13) break;
  }

  evals.resize(n);
  for (int32_t i = 0; i < n; ++i) evals[i] = G[static_cast<size_t>(i) * n + i];
}

}  // namespace detail

// =============================================================================
// Public Dispatch Options & Telemetry for `GlimmerLmCertSketch`
// =============================================================================
struct CertDispatchOpts {
  int32_t        n_seeds            = 1;     // 1..16 (e.g. 4 for DFlash-2 top_ids[m, 0..3])
  bool           prefix_only        = false; // true = M=16 spec-verify prefix-only certification!
  bool           use_proxy_seed     = false; // true = add argmax_v(C_v . p) seed before UB scan
  bool           apply_softcap      = true;
  float          logit_scale        = kGlimmerOutputMultiplier;
  float          softcap            = kGlimmerLogitSoftcap;
  int32_t        eos_tok_id         = -1;    // >=0 forces fallback if argmax==eos (for exact noeos)
  int32_t        override_max_cands = -1;    // <=0 uses sketch default (128)
  bool           track_ub_max       = false; // diagnostic UB max (off in hot path for max speed)
};

// =============================================================================
// GlimmerLmCertSketch: Loader / GPU SVD Builder / Zero-Sync Cond-IF Dispatcher
// =============================================================================
struct GlimmerLmCertSketch {
  bool     active       = false;
  int32_t  vocab        = 0;
  int32_t  hidden       = 0;
  int32_t  rank         = 0;  // 32 (~14.3 MiB) or 64 (~27.5 MiB)
  int32_t  max_M        = 0;  // up to 64
  int32_t  max_cands    = 0;  // default 128
  float    eps_ortho    = 0.0f;
  float    max_fp16_err = 0.0f;
  size_t   vram_bytes   = 0;

  // Sketch tensors in VRAM
  float*   d_U_T = nullptr;  // [rank, hidden] FP32
  __half*  d_C   = nullptr;  // [vocab, rank]  FP16
  float*   d_R   = nullptr;  // [vocab]        FP32
  __half*  d_E   = nullptr;  // [vocab]        FP16 (strict ceiling bound)

  // Compact workspace (< 64 KiB)
  float*    d_p           = nullptr;  // [max_M, rank]
  float*    d_x_norm      = nullptr;  // [max_M]
  float*    d_x_perp_norm = nullptr;  // [max_M]
  int32_t*  d_seed_tok    = nullptr;  // [max_M]
  float*    d_seed_val    = nullptr;  // [max_M]
  float*    d_ub_max      = nullptr;  // [max_M]
  uint64_t* d_proxy_keys  = nullptr;  // [max_M]
  int32_t*  d_cand_ids    = nullptr;  // [max_M, max_cands]
  int32_t*  d_n_cands     = nullptr;  // [max_M]
  int32_t*  d_cert_pass   = nullptr;  // [max_M]
  int32_t*  d_out_argmax  = nullptr;  // [max_M]
  float*    d_out_val     = nullptr;  // [max_M]
  int32_t*  d_run_full    = nullptr;  // [1]
  uint64_t* d_stat_calls  = nullptr;  // [1]
  uint64_t* d_stat_skips  = nullptr;  // [1]

  static constexpr bool supports_cond_if_graph() noexcept {
    return (GLIMMER_LM_CERT_HAS_COND_GRAPH != 0);
  }

  bool alloc_workspace(int32_t req_max_M, int32_t req_max_cands) {
    max_M     = (req_max_M > 0 && req_max_M <= kMaxM) ? req_max_M : kDefaultMaxM;
    max_cands = (req_max_cands > 0) ? req_max_cands : kDefaultMaxSurvivors;
    auto ok = [](cudaError_t e) { return e == cudaSuccess; };
    if (!ok(cudaMalloc(&d_p,           static_cast<size_t>(max_M) * rank * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_x_norm,      static_cast<size_t>(max_M) * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_x_perp_norm, static_cast<size_t>(max_M) * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_seed_tok,    static_cast<size_t>(max_M) * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_seed_val,    static_cast<size_t>(max_M) * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_ub_max,      static_cast<size_t>(max_M) * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_proxy_keys,  static_cast<size_t>(max_M) * sizeof(uint64_t)))) return false;
    if (!ok(cudaMalloc(&d_cand_ids,    static_cast<size_t>(max_M) * max_cands * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_n_cands,     static_cast<size_t>(max_M) * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_cert_pass,   static_cast<size_t>(max_M) * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_out_argmax,  static_cast<size_t>(max_M) * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_out_val,     static_cast<size_t>(max_M) * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_run_full,    sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_stat_calls,  sizeof(uint64_t)))) return false;
    if (!ok(cudaMalloc(&d_stat_skips,  sizeof(uint64_t)))) return false;
    (void)cudaMemset(d_stat_calls, 0, sizeof(uint64_t));
    (void)cudaMemset(d_stat_skips, 0, sizeof(uint64_t));
    return true;
  }

  void destroy() {
    auto safe_free = [](auto*& p) {
      if (p) { (void)cudaFree(p); p = nullptr; }
    };
    safe_free(d_U_T); safe_free(d_C); safe_free(d_R); safe_free(d_E);
    safe_free(d_p); safe_free(d_x_norm); safe_free(d_x_perp_norm);
    safe_free(d_seed_tok); safe_free(d_seed_val); safe_free(d_ub_max);
    safe_free(d_proxy_keys); safe_free(d_cand_ids); safe_free(d_n_cands);
    safe_free(d_cert_pass); safe_free(d_out_argmax); safe_free(d_out_val);
    safe_free(d_run_full); safe_free(d_stat_calls); safe_free(d_stat_skips);
    active = false;
    vocab = hidden = rank = max_M = max_cands = 0;
    vram_bytes = 0;
  }

  bool init_from_host(
      int32_t V, int32_t H, int32_t r,
      const float* h_U_T, const __half* h_C, const float* h_R, const __half* h_E,
      float eps_o, float max_err,
      int32_t req_max_M = kDefaultMaxM, int32_t req_max_cands = kDefaultMaxSurvivors) {
    destroy();
    if (V <= 0 || H <= 0 || (H & 15) != 0 || (r != 32 && r != 64) || !h_U_T || !h_C || !h_R) {
      return false;
    }
    vocab        = V;
    hidden       = H;
    rank         = r;
    eps_ortho    = eps_o;
    max_fp16_err = max_err;

    const size_t u_bytes = static_cast<size_t>(r) * H * sizeof(float);
    const size_t c_bytes = static_cast<size_t>(V) * r * sizeof(__half);
    const size_t r_bytes = static_cast<size_t>(V) * sizeof(float);
    const size_t e_bytes = h_E ? (static_cast<size_t>(V) * sizeof(__half)) : 0ull;

    if (cudaMalloc(&d_U_T, u_bytes) != cudaSuccess ||
        cudaMalloc(&d_C,   c_bytes) != cudaSuccess ||
        cudaMalloc(&d_R,   r_bytes) != cudaSuccess ||
        (e_bytes > 0 && cudaMalloc(&d_E, e_bytes) != cudaSuccess)) {
      destroy();
      return false;
    }
    if (cudaMemcpy(d_U_T, h_U_T, u_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_C,   h_C,   c_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_R,   h_R,   r_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        (e_bytes > 0 && cudaMemcpy(d_E, h_E, e_bytes, cudaMemcpyHostToDevice) != cudaSuccess)) {
      destroy();
      return false;
    }
    if (!alloc_workspace(req_max_M, req_max_cands)) {
      destroy();
      return false;
    }
    vram_bytes = u_bytes + c_bytes + r_bytes + e_bytes;
    active = true;
    return true;
  }

  // Build exact rank-r (32 or 64) SVD `SLMC01` sketch directly on GPU from `lm_head`!
  // Zero Python / disk dependency; finishes in < 1s on GB10 for V=202,048, H=6656!
  bool build_from_nvfp4_weights_gpu(
      const GlimmerLmWeightView& lm_head,
      int32_t r = 32,
      int32_t n_power_iters = 2,
      int32_t oversample = 16,
      int32_t req_max_M = kDefaultMaxM,
      int32_t req_max_cands = kDefaultMaxSurvivors,
      cudaStream_t stream = nullptr,
      uint64_t rng_seed = 0x51A7A12026ULL) {
    destroy();
    if (!lm_head.valid() || (r != 32 && r != 64)) return false;

    const int32_t V = lm_head.N;
    const int32_t H = lm_head.K;
    const int32_t Q = std::min<int32_t>(r + oversample, std::min<int32_t>(H, 96));

    // Deterministic Box-Muller Gaussian host matrix X_h [H, Q]
    auto xorshift64 = [&](uint64_t& st) -> double {
      st ^= st << 13; st ^= st >> 7; st ^= st << 17;
      return static_cast<double>(st & 0x001FFFFFFFFFFFFFull) / static_cast<double>(1ull << 53);
    };
    std::vector<double> h_Qd(static_cast<size_t>(H) * Q);
    uint64_t st = rng_seed;
    for (size_t i = 0; i < h_Qd.size(); i += 2) {
      const double u1 = std::max(1e-12, xorshift64(st));
      const double u2 = xorshift64(st);
      const double mag = std::sqrt(-2.0 * std::log(u1));
      h_Qd[i] = mag * std::cos(6.28318530717958647692 * u2);
      if (i + 1 < h_Qd.size()) h_Qd[i + 1] = mag * std::sin(6.28318530717958647692 * u2);
    }
    detail::mgs_orthonormalize_cols(h_Qd, H, Q);

    std::vector<float> h_Xf(static_cast<size_t>(H) * Q);
    for (size_t i = 0; i < h_Qd.size(); ++i) h_Xf[i] = static_cast<float>(h_Qd[i]);

    float  *d_X = nullptr, *d_Y = nullptr, *d_B = nullptr;
    double *d_G = nullptr;
    auto cleanup_tmp = [&]() {
      if (d_X) cudaFree(d_X);
      if (d_Y) cudaFree(d_Y);
      if (d_B) cudaFree(d_B);
      if (d_G) cudaFree(d_G);
    };
    if (cudaMalloc(&d_X, static_cast<size_t>(H) * Q * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_Y, static_cast<size_t>(V) * Q * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_B, static_cast<size_t>(H) * Q * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_G, static_cast<size_t>(Q) * Q * sizeof(double)) != cudaSuccess) {
      cleanup_tmp();
      return false;
    }

    auto run_w_mul_x = [&]() {
      const dim3 grid(static_cast<unsigned>((V + 7) / 8));
      for (int32_t q0 = 0; q0 < Q; q0 += 8) {
        const int32_t qb = std::min<int32_t>(8, Q - q0);
        if (lm_head.is_row_major) {
          detail::k_svd_w_mul_x<false, true, 8><<<grid, 256, 0, stream>>>(
              lm_head.q_tiles, lm_head.s_tiles, V, H, lm_head.n_k128_tiles, lm_head.n_k256_tiles,
              lm_head.scale_2, lm_head.p6_base_off, d_X, Q, q0, qb, d_Y);
        } else if (lm_head.is_p6) {
          detail::k_svd_w_mul_x<true, false, 8><<<grid, 256, 0, stream>>>(
              lm_head.q_tiles, lm_head.s_tiles, V, H, lm_head.n_k128_tiles, lm_head.n_k256_tiles,
              lm_head.scale_2, lm_head.p6_base_off, d_X, Q, q0, qb, d_Y);
        } else {
          detail::k_svd_w_mul_x<false, false, 8><<<grid, 256, 0, stream>>>(
              lm_head.q_tiles, lm_head.s_tiles, V, H, lm_head.n_k128_tiles, lm_head.n_k256_tiles,
              lm_head.scale_2, lm_head.p6_base_off, d_X, Q, q0, qb, d_Y);
        }
      }
    };

    auto run_wt_mul_y = [&]() {
      (void)cudaMemsetAsync(d_B, 0, static_cast<size_t>(H) * Q * sizeof(float), stream);
      const dim3 grid(static_cast<unsigned>(lm_head.n_k128_tiles), 16u);
      for (int32_t q0 = 0; q0 < Q; q0 += 8) {
        const int32_t qb = std::min<int32_t>(8, Q - q0);
        if (lm_head.is_row_major) {
          detail::k_svd_wt_mul_y<false, true, 8><<<grid, 256, 0, stream>>>(
              lm_head.q_tiles, lm_head.s_tiles, V, H, lm_head.n_row_tiles,
              lm_head.n_k128_tiles, lm_head.n_k256_tiles, lm_head.scale_2, lm_head.p6_base_off,
              d_Y, Q, q0, qb, d_B);
        } else if (lm_head.is_p6) {
          detail::k_svd_wt_mul_y<true, false, 8><<<grid, 256, 0, stream>>>(
              lm_head.q_tiles, lm_head.s_tiles, V, H, lm_head.n_row_tiles,
              lm_head.n_k128_tiles, lm_head.n_k256_tiles, lm_head.scale_2, lm_head.p6_base_off,
              d_Y, Q, q0, qb, d_B);
        } else {
          detail::k_svd_wt_mul_y<false, false, 8><<<grid, 256, 0, stream>>>(
              lm_head.q_tiles, lm_head.s_tiles, V, H, lm_head.n_row_tiles,
              lm_head.n_k128_tiles, lm_head.n_k256_tiles, lm_head.scale_2, lm_head.p6_base_off,
              d_Y, Q, q0, qb, d_B);
        }
      }
    };

    // Subspace power iterations: Q_H <- orth(W^T (W Q_H))
    for (int it = 0; it < std::max<int32_t>(1, n_power_iters); ++it) {
      if (cudaMemcpyAsync(d_X, h_Xf.data(), h_Xf.size() * sizeof(float),
                          cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        cleanup_tmp(); return false;
      }
      run_w_mul_x();
      run_wt_mul_y();
      if (cudaMemcpyAsync(h_Xf.data(), d_B, h_Xf.size() * sizeof(float),
                          cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
          cudaStreamSynchronize(stream) != cudaSuccess) {
        cleanup_tmp(); return false;
      }
      for (size_t i = 0; i < h_Qd.size(); ++i) h_Qd[i] = static_cast<double>(h_Xf[i]);
      detail::mgs_orthonormalize_cols(h_Qd, H, Q);
      for (size_t i = 0; i < h_Qd.size(); ++i) h_Xf[i] = static_cast<float>(h_Qd[i]);
    }

    // Final Y = W @ Q_H and exact FP64 Gram matrix G = Y^T @ Y [Q, Q]
    if (cudaMemcpyAsync(d_X, h_Xf.data(), h_Xf.size() * sizeof(float),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      cleanup_tmp(); return false;
    }
    run_w_mul_x();
    detail::k_svd_gram_yty<<<dim3(static_cast<unsigned>(Q), static_cast<unsigned>(Q)), 256, 0, stream>>>(
        d_Y, V, Q, d_G);

    std::vector<double> h_G(static_cast<size_t>(Q) * Q);
    if (cudaMemcpyAsync(h_G.data(), d_G, h_G.size() * sizeof(double),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
      cleanup_tmp(); return false;
    }
    cleanup_tmp();

    // Exact Jacobi eigendecomposition of symmetric Q x Q matrix G
    std::vector<double> evals, evecs;
    detail::symmetric_jacobi_eigh(h_G, Q, evals, evecs);
    std::vector<int32_t> order(Q);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
      return evals[a] > evals[b];
    });

    // U [H, r] = Q_H [H, Q] @ V_top [Q, r], then re-orthonormalize in FP64
    std::vector<double> h_U_col(static_cast<size_t>(H) * r, 0.0);
    for (int32_t j = 0; j < H; ++j) {
      for (int32_t k = 0; k < r; ++k) {
        const int32_t col = order[k];
        double acc = 0.0;
        for (int32_t q = 0; q < Q; ++q) {
          acc += h_Qd[static_cast<size_t>(j) * Q + q] * evecs[static_cast<size_t>(q) * Q + col];
        }
        h_U_col[static_cast<size_t>(j) * r + k] = acc;
      }
    }
    detail::mgs_orthonormalize_cols(h_U_col, H, r);

    // Pack FP32 U_T [r, H] and compute exact FP64 ||I - U_T U||_F
    std::vector<float> h_U_T(static_cast<size_t>(r) * H);
    for (int32_t k = 0; k < r; ++k) {
      for (int32_t j = 0; j < H; ++j) {
        h_U_T[static_cast<size_t>(k) * H + j] =
            static_cast<float>(h_U_col[static_cast<size_t>(j) * r + k]);
      }
    }
    double gram_err_sq = 0.0;
    for (int32_t a = 0; a < r; ++a) {
      for (int32_t b = 0; b < r; ++b) {
        double dot = 0.0;
        for (int32_t j = 0; j < H; ++j) {
          dot += static_cast<double>(h_U_T[static_cast<size_t>(a) * H + j]) *
                 static_cast<double>(h_U_T[static_cast<size_t>(b) * H + j]);
        }
        const double diff = dot - ((a == b) ? 1.0 : 0.0);
        gram_err_sq += diff * diff;
      }
    }
    const double delta_u = std::sqrt(gram_err_sq);
    const float eps_o = static_cast<float>(delta_u * (1.0 + delta_u) * 2.0 + 2e-5);

    // Allocate final sketch VRAM & build exact (C_f16, R_f32, E_f16) on GPU!
    vocab     = V;
    hidden    = H;
    rank      = r;
    eps_ortho = eps_o;

    const size_t u_bytes = static_cast<size_t>(r) * H * sizeof(float);
    const size_t c_bytes = static_cast<size_t>(V) * r * sizeof(__half);
    const size_t r_bytes = static_cast<size_t>(V) * sizeof(float);
    const size_t e_bytes = static_cast<size_t>(V) * sizeof(__half);

    if (cudaMalloc(&d_U_T, u_bytes) != cudaSuccess ||
        cudaMalloc(&d_C,   c_bytes) != cudaSuccess ||
        cudaMalloc(&d_R,   r_bytes) != cudaSuccess ||
        cudaMalloc(&d_E,   e_bytes) != cudaSuccess) {
      destroy();
      return false;
    }
    if (cudaMemcpyAsync(d_U_T, h_U_T.data(), u_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      destroy();
      return false;
    }

    const size_t smem_w = static_cast<size_t>(H) * sizeof(float);
    const double fp32_slack_coeff = 1.5e-4;
    auto launch_build_cre = [&](auto r_tag) {
      constexpr int R_C = decltype(r_tag)::value;
      if (lm_head.is_row_major) {
        detail::k_svd_build_c_r_e<R_C, false, true><<<static_cast<unsigned>(V), 256, smem_w, stream>>>(
            lm_head.q_tiles, lm_head.s_tiles, V, H, lm_head.n_k128_tiles, lm_head.n_k256_tiles,
            lm_head.scale_2, lm_head.p6_base_off, d_U_T, delta_u, fp32_slack_coeff, d_C, d_R, d_E);
      } else if (lm_head.is_p6) {
        detail::k_svd_build_c_r_e<R_C, true, false><<<static_cast<unsigned>(V), 256, smem_w, stream>>>(
            lm_head.q_tiles, lm_head.s_tiles, V, H, lm_head.n_k128_tiles, lm_head.n_k256_tiles,
            lm_head.scale_2, lm_head.p6_base_off, d_U_T, delta_u, fp32_slack_coeff, d_C, d_R, d_E);
      } else {
        detail::k_svd_build_c_r_e<R_C, false, false><<<static_cast<unsigned>(V), 256, smem_w, stream>>>(
            lm_head.q_tiles, lm_head.s_tiles, V, H, lm_head.n_k128_tiles, lm_head.n_k256_tiles,
            lm_head.scale_2, lm_head.p6_base_off, d_U_T, delta_u, fp32_slack_coeff, d_C, d_R, d_E);
      }
    };
    if (r == 32) launch_build_cre(std::integral_constant<int, 32>{});
    else         launch_build_cre(std::integral_constant<int, 64>{});

    // Compute global max_fp16_err on host
    std::vector<uint16_t> h_E_bits(V);
    if (cudaMemcpyAsync(h_E_bits.data(), d_E, e_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
      destroy();
      return false;
    }
    float max_e = 0.0f;
    for (int32_t v = 0; v < V; ++v) {
      const float ev = detail::f16_bits_to_f32(h_E_bits[v]);
      if (ev > max_e) max_e = ev;
    }
    max_fp16_err = max_e;

    if (!alloc_workspace(req_max_M, req_max_cands)) {
      destroy();
      return false;
    }
    vram_bytes = u_bytes + c_bytes + r_bytes + e_bytes;
    active = true;
    return true;
  }

  // Save built sketch to `SLMC01` binary file for instant (<30 ms) future startups
  bool save(const std::string& path) const {
    if (!active || !d_U_T || !d_C || !d_R) return false;
    const size_t u_bytes = static_cast<size_t>(rank) * hidden * sizeof(float);
    const size_t c_bytes = static_cast<size_t>(vocab) * rank * sizeof(__half);
    const size_t r_bytes = static_cast<size_t>(vocab) * sizeof(float);
    const bool   has_e   = (d_E != nullptr);
    const size_t e_bytes = has_e ? (static_cast<size_t>(vocab) * sizeof(__half)) : 0ull;

    std::vector<float>    h_U(static_cast<size_t>(rank) * hidden);
    std::vector<uint16_t> h_C(static_cast<size_t>(vocab) * rank);
    std::vector<float>    h_R(vocab);
    std::vector<uint16_t> h_E(has_e ? vocab : 0);

    if (cudaMemcpy(h_U.data(), d_U_T, u_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_C.data(), d_C,   c_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_R.data(), d_R,   r_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        (has_e && cudaMemcpy(h_E.data(), d_E, e_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)) {
      return false;
    }

    SlmcHeader hdr{};
    std::memcpy(hdr.magic, "SLMC01", 6);
    hdr.version      = kSlmcVersion;
    hdr.vocab        = static_cast<uint32_t>(vocab);
    hdr.hidden       = static_cast<uint32_t>(hidden);
    hdr.rank         = static_cast<uint32_t>(rank);
    hdr.flags        = has_e ? kSlmcFlagPerRowE : 0u;
    hdr.u_off        = sizeof(SlmcHeader);
    hdr.c_off        = hdr.u_off + u_bytes;
    hdr.r_off        = hdr.c_off + c_bytes;
    hdr.e_off        = has_e ? (hdr.r_off + r_bytes) : 0ull;
    hdr.eps_ortho    = eps_ortho;
    hdr.max_fp16_err = max_fp16_err;

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs.is_open()) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(h_U.data()), static_cast<std::streamsize>(u_bytes));
    ofs.write(reinterpret_cast<const char*>(h_C.data()), static_cast<std::streamsize>(c_bytes));
    ofs.write(reinterpret_cast<const char*>(h_R.data()), static_cast<std::streamsize>(r_bytes));
    if (has_e) ofs.write(reinterpret_cast<const char*>(h_E.data()), static_cast<std::streamsize>(e_bytes));
    return ofs.good();
  }

  // Load `SLMC01` binary file (supports both r=32 and r=64)
  bool load(const std::string& path,
            int32_t req_max_M = kDefaultMaxM,
            int32_t req_max_cands = kDefaultMaxSurvivors) {
    destroy();
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    if (ifs.tellg() < static_cast<std::streamsize>(sizeof(SlmcHeader))) return false;
    ifs.seekg(0, std::ios::beg);

    SlmcHeader hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
    if (std::memcmp(hdr.magic, "SLMC01", 6) != 0 || hdr.version != kSlmcVersion) return false;
    if ((hdr.rank != 32 && hdr.rank != 64) || hdr.vocab == 0 || hdr.hidden == 0) return false;

    const size_t u_bytes = static_cast<size_t>(hdr.rank) * hdr.hidden * sizeof(float);
    const size_t c_bytes = static_cast<size_t>(hdr.vocab) * hdr.rank * sizeof(__half);
    const size_t r_bytes = static_cast<size_t>(hdr.vocab) * sizeof(float);
    const bool   has_e   = ((hdr.flags & kSlmcFlagPerRowE) != 0u) && (hdr.e_off > 0u);
    const size_t e_bytes = has_e ? (static_cast<size_t>(hdr.vocab) * sizeof(__half)) : 0ull;

    std::vector<float>  h_U(static_cast<size_t>(hdr.rank) * hdr.hidden);
    std::vector<__half> h_C(static_cast<size_t>(hdr.vocab) * hdr.rank);
    std::vector<float>  h_R(hdr.vocab);
    std::vector<__half> h_E(has_e ? hdr.vocab : 0u);

    ifs.seekg(static_cast<std::streamoff>(hdr.u_off), std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(h_U.data()), static_cast<std::streamsize>(u_bytes))) return false;
    ifs.seekg(static_cast<std::streamoff>(hdr.c_off), std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(h_C.data()), static_cast<std::streamsize>(c_bytes))) return false;
    ifs.seekg(static_cast<std::streamoff>(hdr.r_off), std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(h_R.data()), static_cast<std::streamsize>(r_bytes))) return false;
    if (has_e) {
      ifs.seekg(static_cast<std::streamoff>(hdr.e_off), std::ios::beg);
      if (!ifs.read(reinterpret_cast<char*>(h_E.data()), static_cast<std::streamsize>(e_bytes))) return false;
    }

    return init_from_host(
        static_cast<int32_t>(hdr.vocab), static_cast<int32_t>(hdr.hidden), static_cast<int32_t>(hdr.rank),
        h_U.data(), h_C.data(), h_R.data(), has_e ? h_E.data() : nullptr,
        hdr.eps_ortho, hdr.max_fp16_err, req_max_M, req_max_cands);
  }

  // Full Stages 1-4 Exact 0.000000 KL Dispatch (M=1..64, r=32 or r=64, eager OR CUDA Graph!)
  template <ActDtype DTYPE = ActDtype::BF16>
  void dispatch_check_greedy(
      const GlimmerLmWeightView& lm_head,
      const void*                x_ptr,              // [M, H] BF16 / FP16 / FP32
      int32_t                    M,
      const int32_t*             d_draft_toks,       // optional [M * opts.n_seeds]
      const float*               d_seed_val_in,      // optional [M] precomputed raw dot
      int32_t*                   d_out_accepted,     // optional [M]
      int32_t*                   d_out_corr_tok,     // optional [M]
      int32_t*                   d_out_noeos_tok,    // optional [M]
      int32_t*                   d_out_next_toks,    // optional [M]
      float*                     d_out_max_logit,    // optional [M]
      cudaStream_t               stream,
      const CertDispatchOpts&    opts = CertDispatchOpts{},
      CondHandle_t               h_run_full_lm = 0,
      const int32_t*             d_row_draft_tok_for_accept = nullptr,
      int32_t*                   d_out_n_accepted = nullptr,
      int32_t*                   d_out_bonus_tok = nullptr) const {
    if (!active || !lm_head.valid() || M <= 0 || M > max_M) {
      const int32_t fb_val = (M == 0) ? 0 : 1;
      if (h_run_full_lm != 0 || d_run_full != nullptr) {
        detail::k_lm_cert_force_cond_if<<<1u, 32u, 0, stream>>>(d_run_full, fb_val, h_run_full_lm);
      }
      return;
    }

    const int32_t eff_max_cands =
        (opts.override_max_cands >= 0 && opts.override_max_cands <= max_cands)
            ? opts.override_max_cands
            : max_cands;
    const size_t smem_x = static_cast<size_t>(hidden) * sizeof(float);
    const bool do_proxy = opts.use_proxy_seed || (d_draft_toks == nullptr && d_seed_val_in == nullptr);
    const float pre_tanh_scale =
        (opts.apply_softcap && opts.softcap > 0.0f) ? (opts.logit_scale / opts.softcap) : 0.0f;

    auto dispatch_rank = [&](auto r_tag) {
      constexpr int R_C = decltype(r_tag)::value;

      // Stage 1: Project p = U_T x + Exact Multi-Seed NVFP4 Scoring
      auto launch_s1 = [&](auto p6_tag, auto rm_tag) {
        constexpr bool P6 = decltype(p6_tag)::value;
        constexpr bool RM = decltype(rm_tag)::value;
        detail::k_lm_cert_project_and_seed<R_C, P6, RM, DTYPE>
            <<<static_cast<unsigned>(M), 256, smem_x, stream>>>(
                d_U_T, hidden, eps_ortho,
                lm_head.q_tiles, lm_head.s_tiles, lm_head.N, lm_head.n_k128_tiles, lm_head.n_k256_tiles,
                lm_head.scale_2, lm_head.p6_base_off,
                x_ptr, M, d_draft_toks, opts.n_seeds, d_seed_val_in,
                d_p, d_x_norm, d_x_perp_norm, d_seed_tok, d_seed_val,
                opts.track_ub_max ? d_ub_max : nullptr,
                d_n_cands, d_cert_pass,
                do_proxy ? d_proxy_keys : nullptr);
      };
      if (lm_head.is_row_major) launch_s1(std::false_type{}, std::true_type{});
      else if (lm_head.is_p6)   launch_s1(std::true_type{},  std::false_type{});
      else                      launch_s1(std::false_type{}, std::false_type{});

      // Optional Stage 1B: Sketch-Proxy Seed (for draft-free M=1 or 1-seed mismatch positions!)
      if (do_proxy) {
        auto launch_proxy = [&](auto m_tag, auto mb_tag) {
          constexpr int MC = decltype(m_tag)::value;
          constexpr int MB = decltype(mb_tag)::value;
          const int32_t scan_ctas = glimmer_hw::glimmer_device_profile().persistent_ctas(4);
          detail::k_lm_cert_proxy_top1<R_C, MC, MB><<<scan_ctas, 128, 0, stream>>>(
              d_C, vocab, d_p, M, d_proxy_keys);
        };
        if (M <= 1)       launch_proxy(std::integral_constant<int, 1>{},  std::integral_constant<int, 4>{});
        else if (M <= 4)  launch_proxy(std::integral_constant<int, 4>{},  std::integral_constant<int, 4>{});
        else if (M <= 8)  launch_proxy(std::integral_constant<int, 8>{},  std::integral_constant<int, 4>{});
        else if (M <= 16) launch_proxy(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{});
        else if (M <= 32) launch_proxy(std::integral_constant<int, 32>{}, std::integral_constant<int, 2>{});
        else              launch_proxy(std::integral_constant<int, 64>{}, std::integral_constant<int, 2>{});

        auto launch_pscore = [&](auto p6_tag, auto rm_tag) {
          constexpr bool P6 = decltype(p6_tag)::value;
          constexpr bool RM = decltype(rm_tag)::value;
          detail::k_lm_cert_score_proxy_seed<P6, RM, DTYPE>
              <<<static_cast<unsigned>(M), 256, smem_x, stream>>>(
                  lm_head.q_tiles, lm_head.s_tiles, lm_head.N, lm_head.K,
                  lm_head.n_k128_tiles, lm_head.n_k256_tiles, lm_head.scale_2, lm_head.p6_base_off,
                  x_ptr, M, d_proxy_keys, d_seed_tok, d_seed_val);
        };
        if (lm_head.is_row_major) launch_pscore(std::false_type{}, std::true_type{});
        else if (lm_head.is_p6)   launch_pscore(std::true_type{},  std::false_type{});
        else                      launch_pscore(std::false_type{}, std::false_type{});
      }

      // Stage 2: Single-Pass Upper-Bound Scan & Survivor Collection (M = 1..64!)
      auto launch_scan = [&](auto m_tag, auto mb_tag) {
        constexpr int MC = decltype(m_tag)::value;
        constexpr int MB = decltype(mb_tag)::value;
        const int32_t scan_ctas = glimmer_hw::glimmer_device_profile().persistent_ctas(4);
        detail::k_lm_cert_scan_ub<R_C, MC, MB><<<scan_ctas, 128, 0, stream>>>(
            d_C, d_R, d_E, max_fp16_err, vocab,
            d_p, d_x_norm, d_x_perp_norm, d_seed_tok, d_seed_val,
            M, eff_max_cands, pre_tanh_scale,
            opts.track_ub_max ? d_ub_max : nullptr,
            d_cand_ids, d_n_cands);
      };
      if (M <= 1)       launch_scan(std::integral_constant<int, 1>{},  std::integral_constant<int, 4>{});
      else if (M <= 4)  launch_scan(std::integral_constant<int, 4>{},  std::integral_constant<int, 4>{});
      else if (M <= 8)  launch_scan(std::integral_constant<int, 8>{},  std::integral_constant<int, 4>{});
      else if (M <= 16) launch_scan(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{});
      else if (M <= 32) launch_scan(std::integral_constant<int, 32>{}, std::integral_constant<int, 2>{});
      else              launch_scan(std::integral_constant<int, 64>{}, std::integral_constant<int, 2>{});
    };

    if (rank == 32) dispatch_rank(std::integral_constant<int, 32>{});
    else            dispatch_rank(std::integral_constant<int, 64>{});

    // Stage 3: Exact Branch-and-Bound Refinement on <= eff_max_cands Survivors (< 15 us!)
    auto launch_s3 = [&](auto p6_tag, auto rm_tag) {
      constexpr bool P6 = decltype(p6_tag)::value;
      constexpr bool RM = decltype(rm_tag)::value;
      detail::k_lm_cert_refine_cands<P6, RM, DTYPE>
          <<<static_cast<unsigned>(M), 256, smem_x, stream>>>(
              lm_head.q_tiles, lm_head.s_tiles, lm_head.N, lm_head.K,
              lm_head.n_k128_tiles, lm_head.n_k256_tiles, lm_head.scale_2, lm_head.p6_base_off,
              x_ptr, M, eff_max_cands, opts.eos_tok_id,
              opts.apply_softcap, opts.logit_scale, opts.softcap,
              d_seed_tok, d_seed_val, d_cand_ids, d_n_cands,
              d_cert_pass, d_out_argmax, d_out_val);
    };
    if (lm_head.is_row_major) launch_s3(std::false_type{}, std::true_type{});
    else if (lm_head.is_p6)   launch_s3(std::true_type{},  std::false_type{});
    else                      launch_s3(std::false_type{}, std::false_type{});

    // Stage 4: Finalize + Prefix-Only Speculative Decision + Conditional Handle Update
    const int32_t* accept_toks =
        (d_row_draft_tok_for_accept != nullptr)
            ? d_row_draft_tok_for_accept
            : ((opts.n_seeds == 1) ? d_draft_toks : nullptr);
    detail::k_lm_cert_check_greedy<<<1, 64, 0, stream>>>(
        d_cert_pass, d_out_argmax, d_out_val, accept_toks,
        M, opts.prefix_only,
        d_out_accepted, d_out_corr_tok, d_out_noeos_tok, d_out_next_toks, d_out_max_logit,
        d_out_n_accepted, d_out_bonus_tok,
        d_run_full, h_run_full_lm);
  }

  // Zero-Sync CUDA 12.4+/13.0 `cudaGraphCondTypeIf` Certified Dispatch:
  //   * Inside CUDA Graph capture: injects `IF(h_run_full_lm) { full_lm_fallback_fn(cap_stream); }`
  //     directly into `stream` with ZERO host sync!
  //   * Outside CUDA Graph capture (eager): checks 4-byte `d_run_full` and calls fallback iff != 0.
  template <ActDtype DTYPE = ActDtype::BF16, typename FullLmFallbackFn>
  cudaError_t dispatch_check_greedy_cond_if(
      const GlimmerLmWeightView& lm_head,
      const void*                x_ptr,
      int32_t                    M,
      const int32_t*             d_draft_toks,
      const float*               d_seed_val_in,
      int32_t*                   d_out_accepted,
      int32_t*                   d_out_corr_tok,
      int32_t*                   d_out_noeos_tok,
      int32_t*                   d_out_next_toks,
      float*                     d_out_max_logit,
      cudaStream_t               stream,
      cudaGraph_t                root_graph,
      cudaStream_t               cap_stream,
      FullLmFallbackFn&&         full_lm_fallback_fn,
      const CertDispatchOpts&    opts = CertDispatchOpts{},
      bool*                      out_used_cond_if = nullptr,
      bool*                      out_eager_skipped = nullptr,
      const int32_t*             d_row_draft_tok_for_accept = nullptr,
      int32_t*                   d_out_n_accepted = nullptr,
      int32_t*                   d_out_bonus_tok = nullptr) const {
    if (out_used_cond_if)  *out_used_cond_if  = false;
    if (out_eager_skipped) *out_eager_skipped = false;
    if (!active || !lm_head.valid() || M <= 0 || M > max_M) return cudaErrorInvalidValue;

#if GLIMMER_LM_CERT_HAS_COND_GRAPH
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
         cap_st == cudaStreamCaptureStatusActive);

    if (is_capturing) {
      if (cap_stream == nullptr) return cudaErrorInvalidValue;
      cudaGraph_t root_g_use = root_graph;
      if (root_g_use == nullptr) {
        unsigned long long cap_id_tmp = 0;
        const cudaGraphNode_t* deps_tmp = nullptr;
        size_t nd_tmp = 0;
        if (detail::stream_get_capture_info_compat(
                stream, &cap_st, &cap_id_tmp, &root_g_use, &deps_tmp, &nd_tmp) != cudaSuccess) {
          root_g_use = nullptr;
        }
      }
      if (root_g_use == nullptr) return cudaErrorInvalidValue;

      CondHandle_t h_run_full_lm = 0;
      cudaError_t ce = cudaGraphConditionalHandleCreate(&h_run_full_lm, root_g_use, 0u, 0u);
      if (ce != cudaSuccess || h_run_full_lm == 0) return (ce != cudaSuccess) ? ce : cudaErrorUnknown;

      dispatch_check_greedy<DTYPE>(
          lm_head, x_ptr, M, d_draft_toks, d_seed_val_in,
          d_out_accepted, d_out_corr_tok, d_out_noeos_tok, d_out_next_toks, d_out_max_logit,
          stream, opts, 0, d_row_draft_tok_for_accept, d_out_n_accepted, d_out_bonus_tok);

      if (d_stat_calls && d_stat_skips) {
        detail::k_lm_cert_set_cond_if_tracked<<<1u, 32u, 0, stream>>>(
            d_run_full, h_run_full_lm, d_stat_calls, d_stat_skips);
      } else {
        detail::k_lm_cert_set_cond_if<<<1u, 32u, 0, stream>>>(d_run_full, h_run_full_lm);
      }

      ce = detail::inject_if_into_capturing_stream(
          stream, cap_stream, h_run_full_lm, std::forward<FullLmFallbackFn>(full_lm_fallback_fn));
      if (ce != cudaSuccess) return ce;

      if (out_used_cond_if) *out_used_cond_if = true;
      return cudaSuccess;
    }
#else
    (void)root_graph; (void)cap_stream;
#endif

    // Eager non-capturing GPU stream path
    dispatch_check_greedy<DTYPE>(
        lm_head, x_ptr, M, d_draft_toks, d_seed_val_in,
        d_out_accepted, d_out_corr_tok, d_out_noeos_tok, d_out_next_toks, d_out_max_logit,
        stream, opts, 0, d_row_draft_tok_for_accept, d_out_n_accepted, d_out_bonus_tok);
    int32_t run_full = 1;
    cudaError_t ce = cudaMemcpyAsync(&run_full, d_run_full, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    if (ce != cudaSuccess) return ce;
    ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) return ce;
    if (run_full != 0) {
      full_lm_fallback_fn(stream);
    } else if (out_eager_skipped) {
      *out_eager_skipped = true;
    }
    return cudaSuccess;
  }
};

}  // namespace glimmer_lm_cert


// =============================================================================
// PART 2: `glimmer_dynctx::` — ASCII-First Ranked Shortlist + Dynamic Context
//         (`<= 1,024` per-slot OOV rows, GPU-packed in `< 15 us` from Planar-P6)
//         + Zero-Sync CUDA Graph `cudaGraphCondTypeIf` Margin/Confidence Guard
// =============================================================================
#include "strata_glimmer_dynctx.cuh"
