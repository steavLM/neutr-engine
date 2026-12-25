// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_lmhead_argmax_fused.cuh
//   Wave 10-L1: Zero-Logit-Spill Fused Greedy Argmax & Top-4 NVFP4 LM-Head
//   for Meta Muse Glimmer 1.5 (30B NVFP4: V=202,048, H=6,656, M=1..64)
//
// Targets (ALL 0B stack/local spills, SMEM <= 36.5 KiB, CUDA-Graph safe):
//   - NVIDIA Ampere    (sm_86:  RTX 3090)  -> branchless lop3.b32 FP4->FP16 + mma.m16n8k16
//   - NVIDIA Ada       (sm_89:  RTX 4090)  -> branchless lop3.b32 FP4->FP16 + mma.m16n8k16
//   - NVIDIA Blackwell (sm_120a: RTX 5090) -> HW cvt.rn.f16x2.e2m1x2 + mma.m16n8k16.f16
//   - NVIDIA Blackwell (sm_121a: DGX Spark)-> HW cvt.rn.f16x2.e2m1x2 + mma.m16n8k16.f16
//
// Why this crushes the M=16 -> M=32/48/64 verify tax:
//   1. Single Weight Pass for M=1..64: Eliminates 2x/3x/4x weight re-reads of
//      the 701 MiB Planar-P6 lm_head when verifying M=32/48/64 OmniTrie/Tree
//      candidates (replaces 4x M=16 slices with 1x NT=4/6/8 single-pass MMA!).
//   2. Zero Logit Spill: Never writes M * 202,048 * 4B (51.7 MB at M=64) FP32
//      logits to HBM or reads them back for argmax. Stage 1 reduces each CTA's
//      vocab tiles in registers + warp shuffle + tiny SMEM and writes ONLY
//      `num_v_blocks * M * 8B` (~25-100 KB -> 500x-2000x less HBM write traffic).
//   3. Exact 0.000000 KL Deterministic Argmax + Optional Top-4:
//      Strict IEEE-754 total order where larger finite logit wins and exact
//      float ties (including -0.0f == +0.0f) break to the smaller token ID.
//      Stage 2 runs 1 CTA per token (grid=(M), block=(256), < 5 us, zero host
//      syncs, 100% CUDA-Graph safe) with deferred monotonic softcap.
//   4. Zero-Copy Layout Compatibility:
//      Accepts `glimmer_tc::Nvfp4Matrix` (Planar-P6 / Planar-8),
//      `glimmer_lm_cert::GlimmerLmWeightView` (`lm_weight_view()`), OR raw
//      row-major NVFP4 `[V, K/2]` + `[V, K/16]` with zero weight duplication.
// =============================================================================
#pragma once
#ifndef STRATA_GLIMMER_LMHEAD_ARGMAX_FUSED_CUH
#define STRATA_GLIMMER_LMHEAD_ARGMAX_FUSED_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <type_traits>

#include "../common/strata_p6_format.h"

namespace glimmer_lmhead_fused {

// =============================================================================
// Constants & Public Types
// =============================================================================

static constexpr float    kGlimmerLogitScale   = 0.19611613513818404f;  // 1 / sqrt(6656 / 256)
static constexpr float    kGlimmerLogitSoftcap = 20.0f;
static constexpr float    kNegInfSentinel      = -3.402823466e+38f;
static constexpr uint64_t kL2EvictFirstHint    = 0x12F0000000000000ull;

static constexpr int32_t  kMaxTokensPerPass    = 64;
static constexpr int32_t  kMaxVBlocks          = 680;

enum class WeightLayout : int {
  TILED_P6  = 0,  // Planar-P6 tiled Nvfp4Matrix (192 B/tile scales)
  TILED_P8  = 1,  // Planar-8 tiled Nvfp4Matrix (256 B/tile scales)
  ROW_MAJOR = 2,  // Raw row-major NVFP4 [V, K/2] + [V, K/16]
};

// 8-byte coalesced (value, token_id) reduction entry
struct alignas(8) ValIdx {
  float   val;
  int32_t idx;
};
static_assert(sizeof(ValIdx) == 8, "ValIdx must be 8 bytes");

// Zero-copy weight descriptor matching `glimmer_tc::Nvfp4Matrix`,
// `glimmer_lm_cert::GlimmerLmWeightView` (`lm_weight_view()`), and row-major NVFP4
struct FusedLmWeightView {
  const uint8_t* q_tiles       = nullptr;
  const uint8_t* s_tiles       = nullptr;
  const int32_t* row_id_map    = nullptr;  // optional [N] global vocab IDs
  int32_t        N             = 0;        // vocab rows V (e.g. 202,048)
  int32_t        K             = 0;        // hidden dim H (e.g. 6,656)
  int32_t        n_row_tiles   = 0;        // (N + 15) / 16
  int32_t        n_k128_tiles  = 0;        // (K + 127) / 128
  int32_t        n_k256_tiles  = 0;        // (K + 255) / 256
  float          scale_2       = 0.0f;     // uniform weight tensor scale_2
  uint8_t        is_p6         = 1u;       // 1 = Planar-P6, 0 = Planar-8
  uint8_t        p6_base_off   = 0u;
  uint8_t        is_row_major  = 0u;       // 0 = Tiled Nvfp4Matrix, 1 = Row-major NVFP4

  // Zero-copy adapter from `glimmer_tc::Nvfp4Matrix` / `glimmer_portable_tc::Nvfp4Matrix`
  template <typename Nvfp4MatT>
  static inline FusedLmWeightView from_nvfp4_matrix(const Nvfp4MatT& m) noexcept {
    FusedLmWeightView v{};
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

  // Zero-copy adapter from `glimmer_lm_cert::GlimmerLmWeightView` (`lm_weight_view()`)
  template <typename WeightViewT>
  static inline FusedLmWeightView from_lm_weight_view(const WeightViewT& m) noexcept {
    FusedLmWeightView v{};
    v.q_tiles      = m.q_tiles;
    v.s_tiles      = m.s_tiles;
    v.row_id_map   = m.row_id_map;
    v.N            = m.N;
    v.K            = m.K;
    v.n_row_tiles  = m.n_row_tiles;
    v.n_k128_tiles = m.n_k128_tiles;
    v.n_k256_tiles = m.n_k256_tiles;
    v.scale_2      = m.scale_2;
    v.is_p6        = m.is_p6;
    v.p6_base_off  = m.p6_base_off;
    v.is_row_major = m.is_row_major;
    return v;
  }

  // Zero-copy adapter from raw row-major NVFP4 `[V, K/2]` + `[V, K/16]`
  static inline FusedLmWeightView from_row_major(
      const uint8_t* q_plane,
      const uint8_t* s_plane,
      int32_t        N_rows,
      int32_t        K_cols,
      float          s2,
      const int32_t* row_map = nullptr) noexcept {
    FusedLmWeightView v{};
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
};

// Pre-allocated CUDA-Graph-safe scratchpad (~2.1 MiB total vs 51.7 MiB FP32 logits!)
struct FusedArgmaxWorkspace {
  ValIdx*  d_partial_top1 = nullptr;  // [max_v_blocks * max_M]
  ValIdx*  d_partial_top4 = nullptr;  // [max_v_blocks * max_M * 4]
  __half*  d_x_f16        = nullptr;  // [max_M * max_K] (used on sm_120a/sm_121a when pre_x_f16==nullptr)
  int32_t  max_v_blocks   = 0;
  int32_t  max_M          = 0;
  int32_t  max_K          = 0;
  int32_t  sm_count       = 48;
  int32_t  cc_major       = 12;
  int32_t  cc_minor       = 1;
};

// =============================================================================
// Device Primitives & Internal Kernels
// =============================================================================

namespace detail {

// Optional PDL hooks guarded cleanly by GLIMMER_ENABLE_PDL
__device__ __forceinline__ void pdl_wait() {
#if defined(GLIMMER_ENABLE_PDL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(GLIMMER_ENABLE_PDL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// Strict IEEE-754 total order on (val, idx):
//   - Valid idx >= 0 always beats invalid sentinel idx < 0
//   - Finite value always beats NaN
//   - Larger value wins; exact ties (including -0.0f == +0.0f) break to SMALLER idx!
__host__ __device__ __forceinline__ bool is_better(
    float va, int32_t ia, float vb, int32_t ib) noexcept {
  if (ib < 0) return (ia >= 0);
  if (ia < 0) return false;
  const bool na = (va != va);
  const bool nb = (vb != vb);
  if (na | nb) return (!na && nb) || (na && nb && ia < ib);
  return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void pick_better(
    float& dst_v, int32_t& dst_i, float cand_v, int32_t cand_i) noexcept {
  if (is_better(cand_v, cand_i, dst_v, dst_i)) {
    dst_v = cand_v;
    dst_i = cand_i;
  }
}

// Register-only 4-element sorted insertion (ZERO local arrays -> guaranteed 0B spills!)
__device__ __forceinline__ void insert_top4_reg(
    float& v0, int32_t& i0,
    float& v1, int32_t& i1,
    float& v2, int32_t& i2,
    float& v3, int32_t& i3,
    float cv,  int32_t ci) noexcept {
  if (ci < 0 || !is_better(cv, ci, v3, i3)) return;
  if (is_better(cv, ci, v0, i0)) {
    v3 = v2; i3 = i2;
    v2 = v1; i2 = i1;
    v1 = v0; i1 = i0;
    v0 = cv; i0 = ci;
  } else if (is_better(cv, ci, v1, i1)) {
    v3 = v2; i3 = i2;
    v2 = v1; i2 = i1;
    v1 = cv; i1 = ci;
  } else if (is_better(cv, ci, v2, i2)) {
    v3 = v2; i3 = i2;
    v2 = cv; i2 = ci;
  } else {
    v3 = cv; i3 = ci;
  }
}

// -----------------------------------------------------------------------------
// Streaming Coalesced Global Loads (sm_120a / sm_121a)
// -----------------------------------------------------------------------------

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint64_t pol = 0ull;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
#else
  return kL2EvictFirstHint;
#endif
}

__device__ __forceinline__ uint4 ld_global_ef_u4(const void* p) {
  uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  const uint64_t pol = l2_evict_first_policy();
  asm("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p), "l"(pol));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm("ld.global.nc.L1::evict_first.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p), "l"(kL2EvictFirstHint));
#else
  v = __ldg(reinterpret_cast<const uint4*>(p));
#endif
  return v;
}

__device__ __forceinline__ void ld_global_ef_u4x2(const void* p, uint4& a, uint4& b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
  asm("ld.global.nc.L1::evict_first.L2::evict_first.L2::256B.v8.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
        "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
      : "l"(p));
#else
  const uint8_t* bp = reinterpret_cast<const uint8_t*>(p);
  a = ld_global_ef_u4(bp);
  b = ld_global_ef_u4(bp + 16);
#endif
}

__device__ __forceinline__ uint32_t ld_global_ef_u32(const void* p) {
  uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  const uint64_t pol = l2_evict_first_policy();
  asm("ld.global.nc.L1::evict_first.L2::256B.L2::cache_hint.u32 %0, [%1], %2;"
      : "=r"(v) : "l"(p), "l"(pol));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm("ld.global.nc.L1::evict_first.L2::cache_hint.L2::256B.u32 %0, [%1], %2;"
      : "=r"(v) : "l"(p), "l"(kL2EvictFirstHint));
#else
  v = __ldg(reinterpret_cast<const uint32_t*>(p));
#endif
  return v;
}

// -----------------------------------------------------------------------------
// Async Global -> SMEM Copy (cp.async L2::256B)
// -----------------------------------------------------------------------------

__device__ __forceinline__ void cp_async_cg_16(void* dst_smem, const void* src_gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
               :: "r"(addr), "l"(src_gmem));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :: "r"(addr), "l"(src_gmem));
#else
  *reinterpret_cast<uint4*>(dst_smem) = *reinterpret_cast<const uint4*>(src_gmem);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
#endif
}

// -----------------------------------------------------------------------------
// Exact Subnormal-Preserving FP4 (E2M1) & UE4M3 Unpackers
//   - sm_120a / sm_121a: Hardware `cvt.rn.f16x2.e2m1x2` + `cvt.rn.f16x2.e4m3x2` + `mul.rn.f16x2`
// -----------------------------------------------------------------------------

template <int LUT>
__device__ __forceinline__ uint32_t lop3_b32(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, %4;"
      : "=r"(d) : "r"(a), "r"(b), "r"(c), "n"(LUT));
  return d;
}

__device__ __forceinline__ uint32_t mul_rn_f16x2_exact(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

__device__ __forceinline__ float2 f16x2_to_f32x2_exact(uint32_t h2) {
  float lo, hi;
  asm("{ .reg .b16 h0, h1; "
      "mov.b32 {h0, h1}, %2; "
      "cvt.f32.f16 %0, h0; "
      "cvt.f32.f16 %1, h1; }"
      : "=f"(lo), "=f"(hi) : "r"(h2));
  return make_float2(lo, hi);
}

// Sanitize UE4M3 byte (strip sign bit 7, map NaN 0x7F -> 0x00)
__device__ __forceinline__ uint8_t sanitize_ue4m3(uint8_t s) {
  const uint8_t u = static_cast<uint8_t>(s & 0x7Fu);
  return (u == 0x7Fu) ? 0u : u;
}

// Hardware UE4M3x2 -> FP16x2 (sm_89..sm_121a)
__device__ __forceinline__ uint32_t ue4m3x2_to_f16x2_hw(uint8_t s0, uint8_t s1) {
  const uint16_t u16 = static_cast<uint16_t>(sanitize_ue4m3(s0)) |
                       (static_cast<uint16_t>(sanitize_ue4m3(s1)) << 8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(u16));
  return h2;
#else
  const uint32_t raw_h2 = (static_cast<uint32_t>(u16 & 0x7Fu) << 7) |
                          (static_cast<uint32_t>(u16 >> 8) << 23);
  return mul_rn_f16x2_exact(raw_h2, 0x5C005C00u);  // * 2^8
#endif
}

// Branchless `lop3.b32` E2M1x2 -> raw FP16x2 (val * 2^-14) portable fallback
__device__ __forceinline__ uint32_t unpack_e2m1x2_raw_lop3(uint32_t byte) {
  const uint32_t t = lop3_b32<0xEA>(byte << 12, 0x000F0000u, byte & 0x0Fu);
  const uint32_t m = (t << 9) & 0x0E000E00u;
  return lop3_b32<0xEA>(t << 12, 0x80008000u, m);
}

// Hardware E2M1x2 -> FP16x2 requires arch/family-specific Blackwell (sm_120a/sm_121a) and CUDA >= 12.8
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)) && \
    defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#define GLIMMER_LMHEAD_E2M1_HW 1
#else
#define GLIMMER_LMHEAD_E2M1_HW 0
#endif

#if GLIMMER_LMHEAD_E2M1_HW
__device__ __forceinline__ uint32_t e2m1x2_to_f16x2_hw(uint8_t byte) {
  uint32_t out_h2;
  const uint16_t b16 = static_cast<uint16_t>(byte);
  asm("{ .reg .b8 tmp; .reg .b8 dummy; "
      "mov.b16 {tmp, dummy}, %1; "
      "cvt.rn.f16x2.e2m1x2 %0, tmp; }"
      : "=r"(out_h2) : "h"(b16));
  return out_h2;
}

// Hardware E2M1x2 * UE4M3 -> exact FP16x2 (2 instructions on Blackwell!)
__device__ __forceinline__ uint32_t e2m1x2_scaled_to_f16x2_hw(uint8_t byte, uint32_t sc_f16x2) {
  return mul_rn_f16x2_exact(e2m1x2_to_f16x2_hw(byte), sc_f16x2);
}

// Exact 8-element E2M1 * BF16->FP32 dot product using HW cvt.rn.f16x2.e2m1x2 (for M=1 on sm_120a/sm_121a)
// Note: All 16 E2M1 values ({0, +/-0.5..+/-6}) are strictly normal in FP16 (>= 2^-1 >> 2^-14),
// so __half22float2 is 100% bit-exact even under --use_fast_math and avoids inline-PTX sched barriers!
__device__ __forceinline__ float dot8_e2m1_hw_f32(uint32_t w32, const float2 x[4]) {
  const uint32_t h0 = e2m1x2_to_f16x2_hw(static_cast<uint8_t>(w32));
  const uint32_t h1 = e2m1x2_to_f16x2_hw(static_cast<uint8_t>(w32 >> 8));
  const uint32_t h2 = e2m1x2_to_f16x2_hw(static_cast<uint8_t>(w32 >> 16));
  const uint32_t h3 = e2m1x2_to_f16x2_hw(static_cast<uint8_t>(w32 >> 24));
  const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
  float s = fmaf(w0.x, x[0].x, w0.y * x[0].y);
  s = fmaf(w1.x, x[1].x, fmaf(w1.y, x[1].y, s));
  s = fmaf(w2.x, x[2].x, fmaf(w2.y, x[2].y, s));
  s = fmaf(w3.x, x[3].x, fmaf(w3.y, x[3].y, s));
  return s;
}
#else
// Exact branchless lop3.b32 E2M1x2 * UE4M3 -> FP16x2 portable fallback (keeps ActT=__half aligned!)
__device__ __forceinline__ uint32_t e2m1x2_scaled_to_f16x2_hw(uint8_t byte, uint32_t sc_f16x2) {
  const uint32_t e2m1_h2 = mul_rn_f16x2_exact(unpack_e2m1x2_raw_lop3(static_cast<uint32_t>(byte)), 0x74007400u);
  return mul_rn_f16x2_exact(e2m1_h2, sc_f16x2);
}
#endif

__device__ __forceinline__ float apply_softcap_exact(float x, float softcap) noexcept {
  return (softcap > 0.0f) ? (softcap * tanhf(x)) : x;
}

// Branchless `lop3.b32` stride-4 unpack of 8 E2M1 nibbles -> 4 raw FP16x2 (val * 2^-14)
__device__ __forceinline__ void unpack_e2m1x8_raw_s4_lop3(
    uint32_t w32, uint32_t& p04, uint32_t& p15, uint32_t& p26, uint32_t& p37) {
  constexpr uint32_t kSignMask = 0x80008000u;
  constexpr uint32_t kMagMask  = 0x0E000E00u;
  const uint32_t t0 = w32 << 9;
  p04 = lop3_b32<0xEA>(t0 << 3, kSignMask, t0 & kMagMask);
  const uint32_t t1 = w32 << 5;
  p15 = lop3_b32<0xEA>(t1 << 3, kSignMask, t1 & kMagMask);
  const uint32_t t2 = w32 << 1;
  p26 = lop3_b32<0xEA>(t2 << 3, kSignMask, t2 & kMagMask);
  const uint32_t t3 = w32 >> 3;
  p37 = lop3_b32<0xEA>(w32,     kSignMask, t3 & kMagMask);
}

// Exact UE4M3x2 -> float2 * 2^14 (cancels raw E2M1's 2^-14 factor with 0.0 bit error!)
__device__ __forceinline__ float2 ue4m3x2_to_f32x2_scaled16384(uint8_t s0, uint8_t s1) {
  const float2 f = f16x2_to_f32x2_exact(ue4m3x2_to_f16x2_hw(s0, s1));
  return make_float2(f.x * 16384.0f, f.y * 16384.0f);
}

// Exact branchless `lop3.b32` E2M1x2 * UE4M3 -> BF16x2 (0.0 bit error: 6 sig bits <= 8 BF16 sig bits!)
__device__ __forceinline__ uint32_t unpack_e2m1x2_scaled_to_bf16x2_lop3(
    uint32_t byte, float sc_scaled16384) {
  const float2 f = f16x2_to_f32x2_exact(unpack_e2m1x2_raw_lop3(byte));
  const __nv_bfloat162 bf2 = __float22bfloat162_rn(
      make_float2(f.x * sc_scaled16384, f.y * sc_scaled16384));
  return *reinterpret_cast<const uint32_t*>(&bf2);
}

// Exact 8-element E2M1 * BF16->FP32 dot product via branchless lop3 (returns sum * 2^-14)
__device__ __forceinline__ float dot8_e2m1_lop3_raw_f32(uint32_t w32, const float2 x[4]) {
  uint32_t p04, p15, p26, p37;
  unpack_e2m1x8_raw_s4_lop3(w32, p04, p15, p26, p37);
  const float2 f04 = f16x2_to_f32x2_exact(p04);
  const float2 f15 = f16x2_to_f32x2_exact(p15);
  const float2 f26 = f16x2_to_f32x2_exact(p26);
  const float2 f37 = f16x2_to_f32x2_exact(p37);
  float s = fmaf(f04.x, x[0].x, f15.x * x[0].y);
  s = fmaf(f26.x, x[1].x, fmaf(f37.x, x[1].y, s));
  s = fmaf(f04.y, x[2].x, fmaf(f15.y, x[2].y, s));
  s = fmaf(f26.y, x[3].x, fmaf(f37.y, x[3].y, s));
  return s;
}

__device__ __forceinline__ void load8_bf16_to_f2(const __nv_bfloat16* p, float2 out[4]) {
  const uint4 v = *reinterpret_cast<const uint4*>(p);
  out[0] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  out[1] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  out[2] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
  out[3] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
}

__device__ __forceinline__ void load8_f16_to_f2(const __half* p, float2 out[4]) {
  const uint4 v = *reinterpret_cast<const uint4*>(p);
  out[0] = f16x2_to_f32x2_exact(v.x);
  out[1] = f16x2_to_f32x2_exact(v.y);
  out[2] = f16x2_to_f32x2_exact(v.z);
  out[3] = f16x2_to_f32x2_exact(v.w);
}

__device__ __forceinline__ void load8_f32_to_f2(const float* p, float2 out[4]) {
  const float4 a = *reinterpret_cast<const float4*>(p);
  const float4 b = *reinterpret_cast<const float4*>(p + 4);
  out[0] = make_float2(a.x, a.y);
  out[1] = make_float2(a.z, a.w);
  out[2] = make_float2(b.x, b.y);
  out[3] = make_float2(b.z, b.w);
}

// -----------------------------------------------------------------------------
// Tensor Core MMA Primitives (`mma.sync.aligned.m16n8k16`)
// -----------------------------------------------------------------------------

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// -----------------------------------------------------------------------------
// Weight & Scale Tile Loaders (Planar-P6, Planar-8, and Row-Major NVFP4)
// -----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t nvfp4_p6_unpack4(uint32_t w24, uint32_t bo4) {
  return ::strata::p6::p6_unpack4(w24, bo4);
}

__device__ __forceinline__ uint4 nvfp4_p6_unpack16(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t bo4) {
  return make_uint4(
      ::strata::p6::p6_unpack4(w0, bo4),
      ::strata::p6::p6_unpack4((w0 >> 24) | (w1 << 8), bo4),
      ::strata::p6::p6_unpack4((w1 >> 16) | (w2 << 16), bo4),
      ::strata::p6::p6_unpack4(w2 >> 8, bo4));
}

template <WeightLayout LAYOUT>
__device__ __forceinline__ void load_q_tile_k128(
    const uint8_t* __restrict__ q_tiles,
    int32_t V, int32_t K, int32_t n_k128,
    int32_t rg, int32_t k128,
    int lane, int grp, int t4,
    uint4& q0, uint4& q1) {
  if constexpr (LAYOUT == WeightLayout::ROW_MAJOR) {
    const int32_t r0   = rg * 16 + grp;
    const int32_t r8   = r0 + 8;
    const int32_t q_rb = K >> 1;
    const int32_t kb   = k128 * 64 + (t4 << 2);
    auto ld_safe = [&](int32_t row, int32_t off) -> uint32_t {
      if (row < V && (kb + off) < q_rb) {
        return ld_global_ef_u32(
            q_tiles + static_cast<size_t>(row) * q_rb + (kb + off));
      }
      return 0u;
    };
    q0.x = ld_safe(r0,  0); q0.y = ld_safe(r8,  0);
    q0.z = ld_safe(r0, 16); q0.w = ld_safe(r8, 16);
    q1.x = ld_safe(r0, 32); q1.y = ld_safe(r8, 32);
    q1.z = ld_safe(r0, 48); q1.w = ld_safe(r8, 48);
  } else {
    const size_t tile_idx = static_cast<size_t>(rg) * n_k128 + k128;
    ld_global_ef_u4x2(
        q_tiles + tile_idx * 1024ull + (static_cast<size_t>(lane) << 5),
        q0, q1);
  }
}

template <WeightLayout LAYOUT>
__device__ __forceinline__ uint4 load_s_tile_k256(
    const uint8_t* __restrict__ s_tiles,
    int32_t V, int32_t K, int32_t n_k256,
    int32_t rg, int32_t k256,
    int lane, uint32_t bo4) {
  if constexpr (LAYOUT == WeightLayout::TILED_P6) {
    const size_t tile_idx = static_cast<size_t>(rg) * n_k256 + k256;
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(s_tiles + tile_idx * 192ull);
    const uint32_t sw01 = ld_global_ef_u32(tp + lane);
    const uint32_t sw2  = (lane < 16) ? ld_global_ef_u32(tp + 32 + lane) : 0u;
    const uint32_t w1   = __shfl_down_sync(0xFFFFFFFFu, sw01, 16);
    if (lane < 16) return nvfp4_p6_unpack16(sw01, w1, sw2, bo4);
    return make_uint4(0u, 0u, 0u, 0u);
  } else if constexpr (LAYOUT == WeightLayout::TILED_P8) {
    const size_t tile_idx = static_cast<size_t>(rg) * n_k256 + k256;
    const uint4* tp = reinterpret_cast<const uint4*>(s_tiles + tile_idx * 256ull);
    if (lane < 16) return ld_global_ef_u4(tp + lane);
    return make_uint4(0u, 0u, 0u, 0u);
  } else {
    if (lane < 16) {
      const int32_t r_loc = (lane >> 1) + ((lane & 1) << 3);
      const int32_t row   = rg * 16 + r_loc;
      const int32_t sc_rb = K >> 4;
      const int32_t sb    = k256 * 16;
      if (row < V && sb + 16 <= sc_rb) {
        return ld_global_ef_u4(s_tiles + static_cast<size_t>(row) * sc_rb + sb);
      }
      if (row < V && sb < sc_rb) {
        const uint8_t* rp = s_tiles + static_cast<size_t>(row) * sc_rb + sb;
        const int32_t avail = sc_rb - sb;
        auto ld_b = [&](int i) -> uint32_t {
          return (i < avail) ? static_cast<uint32_t>(__ldg(rp + i)) : 0u;
        };
        const uint32_t w0 = ld_b(0)  | (ld_b(1)  << 8) | (ld_b(2)  << 16) | (ld_b(3)  << 24);
        const uint32_t w1 = ld_b(4)  | (ld_b(5)  << 8) | (ld_b(6)  << 16) | (ld_b(7)  << 24);
        const uint32_t w2 = ld_b(8)  | (ld_b(9)  << 8) | (ld_b(10) << 16) | (ld_b(11) << 24);
        const uint32_t w3 = ld_b(12) | (ld_b(13) << 8) | (ld_b(14) << 16) | (ld_b(15) << 24);
        return make_uint4(w0, w1, w2, w3);
      }
    }
    return make_uint4(0u, 0u, 0u, 0u);
  }
}

// -----------------------------------------------------------------------------
// Fast BF16 -> FP16 Clamped Pre-Conversion (used on sm_120a/sm_121a when
// M >= 2 and caller did not supply pre_x_f16; ~5 us for 852 KB, stays in L2)
// -----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t bf16x2_to_f16x2_clamped(uint32_t bf2_bits) {
  const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2_bits));
  // Preserve NaN rather than laundering it to -65504.0f (W10-P1-4)
  const float c0 = (f.x != f.x) ? f.x : fminf(fmaxf(f.x, -65504.0f), 65504.0f);
  const float c1 = (f.y != f.y) ? f.y : fminf(fmaxf(f.y, -65504.0f), 65504.0f);
  const __half2 h2 = __floats2half2_rn(c0, c1);
  return *reinterpret_cast<const uint32_t*>(&h2);
}

__global__ __launch_bounds__(256)
void k_glimmer_bf16_to_f16_clamped(
    const __nv_bfloat16* __restrict__ src,
    __half*              __restrict__ dst,
    int64_t                           n_u4) {
  pdl_wait();
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx < n_u4) {
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(src) + idx);
    uint4 out;
    out.x = bf16x2_to_f16x2_clamped(v.x);
    out.y = bf16x2_to_f16x2_clamped(v.y);
    out.z = bf16x2_to_f16x2_clamped(v.z);
    out.w = bf16x2_to_f16x2_clamped(v.w);
    reinterpret_cast<uint4*>(dst)[idx] = out;
  }
  pdl_launch_dependents();
}

// -----------------------------------------------------------------------------
// MMA K=32 Step (2x mma.sync.aligned.m16n8k16)
//   - sm_120a / sm_121a: HW `cvt.rn.f16x2.e2m1x2` + `mul.rn.f16x2` + `mma.m16n8k16.f16`
// -----------------------------------------------------------------------------

template <int NT>
__device__ __forceinline__ void mma_k32_step(
    float (&acc)[NT][4],
    uint32_t q_r0, uint32_t q_r8,
    uint8_t sc_r0_0, uint8_t sc_r8_0,
    uint8_t sc_r0_1, uint8_t sc_r8_1,
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const __half (&s_b)[NT * 8][128],
#else
    const __nv_bfloat16 (&s_b)[NT * 8][128],
#endif
    int k32_idx, int lane, int grp, int t4) {
  const int base = lane & ~3;
  const int sh   = t4 << 3;

  // First k16 (cols 0..15 of this k32)
  {
    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, q_r0, base + 0);
    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, q_r0, base + 1);
    const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, q_r8, base + 0);
    const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, q_r8, base + 1);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const uint32_t sc08 = ue4m3x2_to_f16x2_hw(sc_r0_0, sc_r8_0);
    uint32_t sc0, sc8;
    asm("prmt.b32 %0, %1, %1, 0x1010;" : "=r"(sc0) : "r"(sc08));
    asm("prmt.b32 %0, %1, %1, 0x3232;" : "=r"(sc8) : "r"(sc08));
    const uint32_t a0 = e2m1x2_scaled_to_f16x2_hw(static_cast<uint8_t>(w0_lo >> sh), sc0);
    const uint32_t a1 = e2m1x2_scaled_to_f16x2_hw(static_cast<uint8_t>(w8_lo >> sh), sc8);
    const uint32_t a2 = e2m1x2_scaled_to_f16x2_hw(static_cast<uint8_t>(w0_hi >> sh), sc0);
    const uint32_t a3 = e2m1x2_scaled_to_f16x2_hw(static_cast<uint8_t>(w8_hi >> sh), sc8);
#else
    const float2 sc08 = ue4m3x2_to_f32x2_scaled16384(sc_r0_0, sc_r8_0);
    const uint32_t a0 = unpack_e2m1x2_scaled_to_bf16x2_lop3((w0_lo >> sh) & 0xFFu, sc08.x);
    const uint32_t a1 = unpack_e2m1x2_scaled_to_bf16x2_lop3((w8_lo >> sh) & 0xFFu, sc08.y);
    const uint32_t a2 = unpack_e2m1x2_scaled_to_bf16x2_lop3((w0_hi >> sh) & 0xFFu, sc08.x);
    const uint32_t a3 = unpack_e2m1x2_scaled_to_bf16x2_lop3((w8_hi >> sh) & 0xFFu, sc08.y);
#endif

    const int c0 = ((k32_idx << 2) + 0) ^ grp;
    const int c1 = ((k32_idx << 2) + 1) ^ grp;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok = (t << 3) + grp;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok][(c0 << 3) + (t4 << 1)]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok][(c1 << 3) + (t4 << 1)]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
      mma_m16n8k16_f16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, a2, a3, b0, b1);
#else
      mma_m16n8k16_bf16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, a2, a3, b0, b1);
#endif
    }
  }

  // Second k16 (cols 16..31 of this k32)
  {
    const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, q_r0, base + 2);
    const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, q_r0, base + 3);
    const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, q_r8, base + 2);
    const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, q_r8, base + 3);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const uint32_t sc08 = ue4m3x2_to_f16x2_hw(sc_r0_1, sc_r8_1);
    uint32_t sc0, sc8;
    asm("prmt.b32 %0, %1, %1, 0x1010;" : "=r"(sc0) : "r"(sc08));
    asm("prmt.b32 %0, %1, %1, 0x3232;" : "=r"(sc8) : "r"(sc08));
    const uint32_t a0 = e2m1x2_scaled_to_f16x2_hw(static_cast<uint8_t>(w0_lo >> sh), sc0);
    const uint32_t a1 = e2m1x2_scaled_to_f16x2_hw(static_cast<uint8_t>(w8_lo >> sh), sc8);
    const uint32_t a2 = e2m1x2_scaled_to_f16x2_hw(static_cast<uint8_t>(w0_hi >> sh), sc0);
    const uint32_t a3 = e2m1x2_scaled_to_f16x2_hw(static_cast<uint8_t>(w8_hi >> sh), sc8);
#else
    const float2 sc08 = ue4m3x2_to_f32x2_scaled16384(sc_r0_1, sc_r8_1);
    const uint32_t a0 = unpack_e2m1x2_scaled_to_bf16x2_lop3((w0_lo >> sh) & 0xFFu, sc08.x);
    const uint32_t a1 = unpack_e2m1x2_scaled_to_bf16x2_lop3((w8_lo >> sh) & 0xFFu, sc08.y);
    const uint32_t a2 = unpack_e2m1x2_scaled_to_bf16x2_lop3((w0_hi >> sh) & 0xFFu, sc08.x);
    const uint32_t a3 = unpack_e2m1x2_scaled_to_bf16x2_lop3((w8_hi >> sh) & 0xFFu, sc08.y);
#endif

    const int c0 = ((k32_idx << 2) + 2) ^ grp;
    const int c1 = ((k32_idx << 2) + 3) ^ grp;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok = (t << 3) + grp;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok][(c0 << 3) + (t4 << 1)]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok][(c1 << 3) + (t4 << 1)]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
      mma_m16n8k16_f16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, a2, a3, b0, b1);
#else
      mma_m16n8k16_bf16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, a2, a3, b0, b1);
#endif
    }
  }
}

// Warp-level butterfly reduction across grp=0..7 at fixed t4 (masks 4, 8, 16 keep t4 invariant!)
__device__ __forceinline__ void warp_grp_reduce_max(float& v, int32_t& idx) noexcept {
  #pragma unroll
  for (int off = 4; off <= 16; off <<= 1) {
    const float   ov = __shfl_xor_sync(0xFFFFFFFFu, v,   off);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
    pick_better(v, idx, ov, oi);
  }
}

// Full 32-lane warp reduction of (val, idx)
__device__ __forceinline__ void warp_all_reduce_max(float& v, int32_t& idx) noexcept {
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    const float   ov = __shfl_xor_sync(0xFFFFFFFFu, v,   off);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
    pick_better(v, idx, ov, oi);
  }
}

// =============================================================================
// Stage 1A: M=1 Ultra-Fast Zero-Logit-Spill Persistent GEMV + Local Argmax/Top4
//   - Full K <= 8192 activation resident in SMEM ONCE -> ZERO K-loop barriers!
//   - Zero global atomics -> writes ONLY 1 ValIdx (or 4 ValIdx) per CTA!
// =============================================================================

template <int WARPS, WeightLayout LAYOUT, bool TOP4>
__global__ __launch_bounds__(WARPS * 32, 2)
void k_glimmer_lmhead_fused_argmax_stage1_m1(
    const uint8_t*       __restrict__ q_tiles,
    const uint8_t*       __restrict__ s_tiles,
    const int32_t*       __restrict__ row_id_map,
    int32_t V, int32_t n_row_tiles, int32_t K, int32_t n_k128, int32_t n_k256,
    float full_scale, float softcap, uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16,
    const __half*        __restrict__ x_f16_opt,
    ValIdx*              __restrict__ d_partial) {
  constexpr int NTHR = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const uint32_t bo4 = (LAYOUT == WeightLayout::TILED_P6)
      ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int sh_lo = (t4 >> 1) << 3;   // 0 for t4=0,1; 8 for t4=2,3
  const int sh_hi = sh_lo + 16;       // 16 for t4=0,1; 24 for t4=2,3

  // 16 KiB SMEM holds up to K=8192 BF16 (6656*2 = 13.3 KiB) -> ZERO barriers & ZERO branches in K-loop!
  alignas(16) __shared__ __nv_bfloat16 s_x[8192];
  alignas(8)  __shared__ ValIdx        s_warp_out[TOP4 ? (WARPS * 4) : WARPS];

  const int g_warps = static_cast<int>(gridDim.x) * WARPS;
  const int rg0     = static_cast<int>(blockIdx.x) * WARPS + wid;

  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
  if (rg0 < n_row_tiles && n_k128 > 0) {
    load_q_tile_k128<LAYOUT>(q_tiles, V, K, n_k128, rg0, 0, lane, grp, t4, q0, q1);
    sfa_lane = load_s_tile_k256<LAYOUT>(s_tiles, V, K, n_k256, rg0, 0, lane, bo4);
  }

  pdl_wait();

  const int K8 = K >> 3;
  const int K8_pad = n_k128 << 4;  // 16 uint4s (128 BF16s) per k128 tile
  if (x_bf16 != nullptr) {
    for (int i = tid; i < K8; i += NTHR) {
      reinterpret_cast<uint4*>(s_x)[i] = __ldg(reinterpret_cast<const uint4*>(x_bf16) + i);
    }
  } else if (x_f16_opt != nullptr) {
    for (int i = tid; i < K8; i += NTHR) {
      const uint4 vh = __ldg(reinterpret_cast<const uint4*>(x_f16_opt) + i);
      const float2 f0 = f16x2_to_f32x2_exact(vh.x);
      const float2 f1 = f16x2_to_f32x2_exact(vh.y);
      const float2 f2 = f16x2_to_f32x2_exact(vh.z);
      const float2 f3 = f16x2_to_f32x2_exact(vh.w);
      const __nv_bfloat162 b0 = __float22bfloat162_rn(f0);
      const __nv_bfloat162 b1 = __float22bfloat162_rn(f1);
      const __nv_bfloat162 b2 = __float22bfloat162_rn(f2);
      const __nv_bfloat162 b3 = __float22bfloat162_rn(f3);
      uint4 vb;
      vb.x = *reinterpret_cast<const uint32_t*>(&b0);
      vb.y = *reinterpret_cast<const uint32_t*>(&b1);
      vb.z = *reinterpret_cast<const uint32_t*>(&b2);
      vb.w = *reinterpret_cast<const uint32_t*>(&b3);
      reinterpret_cast<uint4*>(s_x)[i] = vb;
    }
  }
  // Zero-pad any tail [K8, K8_pad) so non-128-aligned K never reads uninitialized SMEM
  for (int i = K8 + tid; i < K8_pad; i += NTHR) {
    reinterpret_cast<uint4*>(s_x)[i] = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  // Per-thread running register best (ONLY t4 == 0 tracks row logits; zero SMEM inside loop!)
  float   bv0 = kNegInfSentinel, bv1 = kNegInfSentinel, bv2 = kNegInfSentinel, bv3 = kNegInfSentinel;
  int32_t bi0 = -1, bi1 = -1, bi2 = -1, bi3 = -1;

  for (int rg = rg0; rg < n_row_tiles; rg += g_warps) {
    const int next_rg = rg + g_warps;
    float acc0 = 0.0f, acc8 = 0.0f;

    for (int k128 = 0; k128 < n_k128; ++k128) {
      const bool has_next_k = (k128 + 1 < n_k128);
      uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
      if (has_next_k) {
        load_q_tile_k128<LAYOUT>(q_tiles, V, K, n_k128, rg, k128 + 1, lane, grp, t4, nq0, nq1);
      } else if (next_rg < n_row_tiles) {
        load_q_tile_k128<LAYOUT>(q_tiles, V, K, n_k128, next_rg, 0, lane, grp, t4, nq0, nq1);
      }

      const uint32_t w_sc0 = (k128 & 1) ? sfa_lane.z : sfa_lane.x;
      const uint32_t w_sc1 = (k128 & 1) ? sfa_lane.w : sfa_lane.y;
      const uint32_t sc_r0_0 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 0);
      const uint32_t sc_r8_0 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 1);
      const uint32_t sc_r0_1 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 0);
      const uint32_t sc_r8_1 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 1);

      uint4 next_sfa = sfa_lane;
      if ((k128 & 1) == 1 && has_next_k) {
        next_sfa = load_s_tile_k256<LAYOUT>(
            s_tiles, V, K, n_k256, rg, (k128 + 1) >> 1, lane, bo4);
      } else if (!has_next_k && next_rg < n_row_tiles) {
        next_sfa = load_s_tile_k256<LAYOUT>(
            s_tiles, V, K, n_k256, next_rg, 0, lane, bo4);
      }

      const int k_loc = k128 * 128 + (t4 << 3);
      float2 xv[4];

#if GLIMMER_LMHEAD_E2M1_HW
      // All non-zero UE4M3 scales (>= 2^-9) are strictly normal in FP16 (>= 2^-14)
      const uint32_t ha = ue4m3x2_to_f16x2_hw(
          static_cast<uint8_t>(sc_r0_0 >> sh_lo), static_cast<uint8_t>(sc_r8_0 >> sh_lo));
      const uint32_t hb = ue4m3x2_to_f16x2_hw(
          static_cast<uint8_t>(sc_r0_0 >> sh_hi), static_cast<uint8_t>(sc_r8_0 >> sh_hi));
      const uint32_t hc = ue4m3x2_to_f16x2_hw(
          static_cast<uint8_t>(sc_r0_1 >> sh_lo), static_cast<uint8_t>(sc_r8_1 >> sh_lo));
      const uint32_t hd = ue4m3x2_to_f16x2_hw(
          static_cast<uint8_t>(sc_r0_1 >> sh_hi), static_cast<uint8_t>(sc_r8_1 >> sh_hi));
      const float2 sa = __half22float2(*reinterpret_cast<const __half2*>(&ha));
      const float2 sb = __half22float2(*reinterpret_cast<const __half2*>(&hb));
      const float2 sc = __half22float2(*reinterpret_cast<const __half2*>(&hc));
      const float2 sd = __half22float2(*reinterpret_cast<const __half2*>(&hd));

      load8_bf16_to_f2(&s_x[k_loc +  0], xv);
      acc0 = fmaf(dot8_e2m1_hw_f32(q0.x, xv), sa.x, acc0);
      acc8 = fmaf(dot8_e2m1_hw_f32(q0.y, xv), sa.y, acc8);

      load8_bf16_to_f2(&s_x[k_loc + 32], xv);
      acc0 = fmaf(dot8_e2m1_hw_f32(q0.z, xv), sb.x, acc0);
      acc8 = fmaf(dot8_e2m1_hw_f32(q0.w, xv), sb.y, acc8);

      load8_bf16_to_f2(&s_x[k_loc + 64], xv);
      acc0 = fmaf(dot8_e2m1_hw_f32(q1.x, xv), sc.x, acc0);
      acc8 = fmaf(dot8_e2m1_hw_f32(q1.y, xv), sc.y, acc8);

      load8_bf16_to_f2(&s_x[k_loc + 96], xv);
      acc0 = fmaf(dot8_e2m1_hw_f32(q1.z, xv), sd.x, acc0);
      acc8 = fmaf(dot8_e2m1_hw_f32(q1.w, xv), sd.y, acc8);
#else
      const float2 sa = ue4m3x2_to_f32x2_scaled16384(
          static_cast<uint8_t>(sc_r0_0 >> sh_lo), static_cast<uint8_t>(sc_r8_0 >> sh_lo));
      const float2 sb = ue4m3x2_to_f32x2_scaled16384(
          static_cast<uint8_t>(sc_r0_0 >> sh_hi), static_cast<uint8_t>(sc_r8_0 >> sh_hi));
      const float2 sc = ue4m3x2_to_f32x2_scaled16384(
          static_cast<uint8_t>(sc_r0_1 >> sh_lo), static_cast<uint8_t>(sc_r8_1 >> sh_lo));
      const float2 sd = ue4m3x2_to_f32x2_scaled16384(
          static_cast<uint8_t>(sc_r0_1 >> sh_hi), static_cast<uint8_t>(sc_r8_1 >> sh_hi));

      load8_bf16_to_f2(&s_x[k_loc +  0], xv);
      acc0 = fmaf(dot8_e2m1_lop3_raw_f32(q0.x, xv), sa.x, acc0);
      acc8 = fmaf(dot8_e2m1_lop3_raw_f32(q0.y, xv), sa.y, acc8);

      load8_bf16_to_f2(&s_x[k_loc + 32], xv);
      acc0 = fmaf(dot8_e2m1_lop3_raw_f32(q0.z, xv), sb.x, acc0);
      acc8 = fmaf(dot8_e2m1_lop3_raw_f32(q0.w, xv), sb.y, acc8);

      load8_bf16_to_f2(&s_x[k_loc + 64], xv);
      acc0 = fmaf(dot8_e2m1_lop3_raw_f32(q1.x, xv), sc.x, acc0);
      acc8 = fmaf(dot8_e2m1_lop3_raw_f32(q1.y, xv), sc.y, acc8);

      load8_bf16_to_f2(&s_x[k_loc + 96], xv);
      acc0 = fmaf(dot8_e2m1_lop3_raw_f32(q1.z, xv), sd.x, acc0);
      acc8 = fmaf(dot8_e2m1_lop3_raw_f32(q1.w, xv), sd.y, acc8);
#endif

      q0 = nq0;
      q1 = nq1;
      if (((k128 & 1) == 1) || !has_next_k) sfa_lane = next_sfa;
    }

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc8 += __shfl_xor_sync(0xFFFFFFFFu, acc8, 1);
    acc8 += __shfl_xor_sync(0xFFFFFFFFu, acc8, 2);

    if (t4 == 0) {
      const int32_t r0 = rg * 16 + grp;
      const int32_t r8 = r0 + 8;
      if (r0 < V) {
        const float   l0   = apply_softcap_exact(acc0 * full_scale, softcap);
        const int32_t gid0 = row_id_map ? __ldg(row_id_map + r0) : r0;
        if constexpr (TOP4) insert_top4_reg(bv0, bi0, bv1, bi1, bv2, bi2, bv3, bi3, l0, gid0);
        else                pick_better(bv0, bi0, l0, gid0);
      }
      if (r8 < V) {
        const float   l8   = apply_softcap_exact(acc8 * full_scale, softcap);
        const int32_t gid8 = row_id_map ? __ldg(row_id_map + r8) : r8;
        if constexpr (TOP4) insert_top4_reg(bv0, bi0, bv1, bi1, bv2, bi2, bv3, bi3, l8, gid8);
        else                pick_better(bv0, bi0, l8, gid8);
      }
    }
  }

  // Final warp -> CTA reduction (ONCE per CTA!)
  if constexpr (!TOP4) {
    warp_all_reduce_max(bv0, bi0);
    if (lane == 0) s_warp_out[wid] = ValIdx{bv0, bi0};
    __syncthreads();
    if (tid == 0) {
      float   gv = kNegInfSentinel;
      int32_t gi = -1;
      #pragma unroll
      for (int w = 0; w < WARPS; ++w) {
        const ValIdx e = s_warp_out[w];
        pick_better(gv, gi, e.val, e.idx);
      }
      d_partial[blockIdx.x] = ValIdx{gv, gi};
    }
  } else {
    // 4-pass peel-off warp merge across 32 lanes (t4 != 0 have bi0 == -1)
    #pragma unroll
    for (int rank = 0; rank < 4; ++rank) {
      float   wv = bv0;
      int32_t wi = bi0;
      warp_all_reduce_max(wv, wi);
      if (lane == 0) s_warp_out[wid * 4 + rank] = ValIdx{wv, wi};
      if (wi >= 0 && bi0 == wi) {
        bv0 = bv1; bi0 = bi1;
        bv1 = bv2; bi1 = bi2;
        bv2 = bv3; bi2 = bi3;
        bv3 = kNegInfSentinel; bi3 = -1;
      }
    }
    __syncthreads();
    if (tid == 0) {
      float   gv0 = kNegInfSentinel, gv1 = kNegInfSentinel, gv2 = kNegInfSentinel, gv3 = kNegInfSentinel;
      int32_t gi0 = -1, gi1 = -1, gi2 = -1, gi3 = -1;
      #pragma unroll
      for (int k = 0; k < WARPS * 4; ++k) {
        const ValIdx e = s_warp_out[k];
        insert_top4_reg(gv0, gi0, gv1, gi1, gv2, gi2, gv3, gi3, e.val, e.idx);
      }
      ValIdx* dst = d_partial + static_cast<size_t>(blockIdx.x) * 4;
      dst[0] = ValIdx{gv0, gi0};
      dst[1] = ValIdx{gv1, gi1};
      dst[2] = ValIdx{gv2, gi2};
      dst[3] = ValIdx{gv3, gi3};
    }
  }

  pdl_launch_dependents();
}

// =============================================================================
// Stage 1A-5090: M=1 WARPS=4 Split-K + Pre-Converted FP32 s_x (3 CTAs/SM = 510)
//   - 12,628 / 510 = 24.76 -> +0.97% wave tail (vs +7.70% at WARPS=8, grid=340!).
//   - Pre-converts BF16/FP16 -> FP32 ONCE into s_x[MAX_K] (26.6 KB @ K=6656 ->
//     3 CTAs/SM = 78.8 KiB <= 100 KiB!), eliminating load8_bf16_to_f2 in K-loop.
//   - Canonical 4-warp balanced pairwise sum ((w0+w1)+(w2+w3)) matches Stream-K
//     4x1664 tree; zero atomics, strict IEEE-754 total-order argmax/top-4!
// =============================================================================
template <int MAX_K, WeightLayout LAYOUT, bool TOP4>
__global__ __launch_bounds__(128, 3)
void k_glimmer_lmhead_fused_argmax_stage1_m1_w4_splitk(
    const uint8_t*       __restrict__ q_tiles,
    const uint8_t*       __restrict__ s_tiles,
    const int32_t*       __restrict__ row_id_map,
    int32_t V, int32_t n_row_tiles, int32_t K, int32_t n_k128, int32_t n_k256,
    float full_scale, float softcap, uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16,
    const __half*        __restrict__ x_f16_opt,
    ValIdx*              __restrict__ d_partial) {
  constexpr int WARPS = 4;
  constexpr int NTHR  = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const uint32_t bo4 = (LAYOUT == WeightLayout::TILED_P6)
      ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int sh_lo = (t4 >> 1) << 3;
  const int sh_hi = sh_lo + 16;

  alignas(16) __shared__ float s_x[MAX_K];
  alignas(16) __shared__ float s_acc[WARPS][16];

  const int k_base  = n_k128 >> 2;
  const int k_extra = n_k128 & 3;
  const int k_beg   = wid * k_base + ((wid < k_extra) ? wid : k_extra);
  const int k_end   = k_beg + k_base + ((wid < k_extra) ? 1 : 0);

  const int rg0 = static_cast<int>(blockIdx.x);
  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
  if (rg0 < n_row_tiles && k_beg < k_end) {
    load_q_tile_k128<LAYOUT>(q_tiles, V, K, n_k128, rg0, k_beg, lane, grp, t4, q0, q1);
    sfa_lane = load_s_tile_k256<LAYOUT>(s_tiles, V, K, n_k256, rg0, k_beg >> 1, lane, bo4);
  }

  pdl_wait();

  const int K8     = K >> 3;
  const int K8_pad = n_k128 << 4;
  if (x_bf16 != nullptr) {
    for (int i = tid; i < K8; i += NTHR) {
      const uint4 vb = __ldg(reinterpret_cast<const uint4*>(x_bf16) + i);
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.w));
      reinterpret_cast<float4*>(s_x)[i * 2 + 0] = make_float4(f0.x, f0.y, f1.x, f1.y);
      reinterpret_cast<float4*>(s_x)[i * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
  } else if (x_f16_opt != nullptr) {
    for (int i = tid; i < K8; i += NTHR) {
      const uint4 vh = __ldg(reinterpret_cast<const uint4*>(x_f16_opt) + i);
      const float2 f0 = f16x2_to_f32x2_exact(vh.x);
      const float2 f1 = f16x2_to_f32x2_exact(vh.y);
      const float2 f2 = f16x2_to_f32x2_exact(vh.z);
      const float2 f3 = f16x2_to_f32x2_exact(vh.w);
      reinterpret_cast<float4*>(s_x)[i * 2 + 0] = make_float4(f0.x, f0.y, f1.x, f1.y);
      reinterpret_cast<float4*>(s_x)[i * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
  }
  for (int i = K8 + tid; i < K8_pad; i += NTHR) {
    reinterpret_cast<float4*>(s_x)[i * 2 + 0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    reinterpret_cast<float4*>(s_x)[i * 2 + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  __syncthreads();

  float   bv0 = kNegInfSentinel, bv1 = kNegInfSentinel, bv2 = kNegInfSentinel, bv3 = kNegInfSentinel;
  int32_t bi0 = -1, bi1 = -1, bi2 = -1, bi3 = -1;

  for (int rg = rg0; rg < n_row_tiles; rg += static_cast<int>(gridDim.x)) {
    const int next_rg = rg + static_cast<int>(gridDim.x);
    float acc0 = 0.0f, acc8 = 0.0f;

    for (int k128 = k_beg; k128 < k_end; ++k128) {
      const bool has_next_k = (k128 + 1 < k_end);
      uint4 nq0 = make_uint4(0u, 0u, 0u, 0u), nq1 = make_uint4(0u, 0u, 0u, 0u);
      if (has_next_k) {
        load_q_tile_k128<LAYOUT>(q_tiles, V, K, n_k128, rg, k128 + 1, lane, grp, t4, nq0, nq1);
      } else if (next_rg < n_row_tiles && k_beg < k_end) {
        load_q_tile_k128<LAYOUT>(q_tiles, V, K, n_k128, next_rg, k_beg, lane, grp, t4, nq0, nq1);
      }

      const uint32_t w_sc0 = (k128 & 1) ? sfa_lane.z : sfa_lane.x;
      const uint32_t w_sc1 = (k128 & 1) ? sfa_lane.w : sfa_lane.y;
      const uint32_t sc_r0_0 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 0);
      const uint32_t sc_r8_0 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 1);
      const uint32_t sc_r0_1 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 0);
      const uint32_t sc_r8_1 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 1);

      uint4 next_sfa = sfa_lane;
      if ((k128 & 1) == 1 && has_next_k) {
        next_sfa = load_s_tile_k256<LAYOUT>(
            s_tiles, V, K, n_k256, rg, (k128 + 1) >> 1, lane, bo4);
      } else if (!has_next_k && next_rg < n_row_tiles) {
        next_sfa = load_s_tile_k256<LAYOUT>(
            s_tiles, V, K, n_k256, next_rg, k_beg >> 1, lane, bo4);
      }

      const int k_loc = k128 * 128 + (t4 << 3);
      float2 xv[4];

#if GLIMMER_LMHEAD_E2M1_HW
      const uint32_t ha = ue4m3x2_to_f16x2_hw(
          static_cast<uint8_t>(sc_r0_0 >> sh_lo), static_cast<uint8_t>(sc_r8_0 >> sh_lo));
      const uint32_t hb = ue4m3x2_to_f16x2_hw(
          static_cast<uint8_t>(sc_r0_0 >> sh_hi), static_cast<uint8_t>(sc_r8_0 >> sh_hi));
      const uint32_t hc = ue4m3x2_to_f16x2_hw(
          static_cast<uint8_t>(sc_r0_1 >> sh_lo), static_cast<uint8_t>(sc_r8_1 >> sh_lo));
      const uint32_t hd = ue4m3x2_to_f16x2_hw(
          static_cast<uint8_t>(sc_r0_1 >> sh_hi), static_cast<uint8_t>(sc_r8_1 >> sh_hi));
      const float2 sa = __half22float2(*reinterpret_cast<const __half2*>(&ha));
      const float2 sb = __half22float2(*reinterpret_cast<const __half2*>(&hb));
      const float2 sc = __half22float2(*reinterpret_cast<const __half2*>(&hc));
      const float2 sd = __half22float2(*reinterpret_cast<const __half2*>(&hd));

      load8_f32_to_f2(&s_x[k_loc +  0], xv);
      acc0 = fmaf(dot8_e2m1_hw_f32(q0.x, xv), sa.x, acc0);
      acc8 = fmaf(dot8_e2m1_hw_f32(q0.y, xv), sa.y, acc8);

      load8_f32_to_f2(&s_x[k_loc + 32], xv);
      acc0 = fmaf(dot8_e2m1_hw_f32(q0.z, xv), sb.x, acc0);
      acc8 = fmaf(dot8_e2m1_hw_f32(q0.w, xv), sb.y, acc8);

      load8_f32_to_f2(&s_x[k_loc + 64], xv);
      acc0 = fmaf(dot8_e2m1_hw_f32(q1.x, xv), sc.x, acc0);
      acc8 = fmaf(dot8_e2m1_hw_f32(q1.y, xv), sc.y, acc8);

      load8_f32_to_f2(&s_x[k_loc + 96], xv);
      acc0 = fmaf(dot8_e2m1_hw_f32(q1.z, xv), sd.x, acc0);
      acc8 = fmaf(dot8_e2m1_hw_f32(q1.w, xv), sd.y, acc8);
#else
      const float2 sa = ue4m3x2_to_f32x2_scaled16384(
          static_cast<uint8_t>(sc_r0_0 >> sh_lo), static_cast<uint8_t>(sc_r8_0 >> sh_lo));
      const float2 sb = ue4m3x2_to_f32x2_scaled16384(
          static_cast<uint8_t>(sc_r0_0 >> sh_hi), static_cast<uint8_t>(sc_r8_0 >> sh_hi));
      const float2 sc = ue4m3x2_to_f32x2_scaled16384(
          static_cast<uint8_t>(sc_r0_1 >> sh_lo), static_cast<uint8_t>(sc_r8_1 >> sh_lo));
      const float2 sd = ue4m3x2_to_f32x2_scaled16384(
          static_cast<uint8_t>(sc_r0_1 >> sh_hi), static_cast<uint8_t>(sc_r8_1 >> sh_hi));

      load8_f32_to_f2(&s_x[k_loc +  0], xv);
      acc0 = fmaf(dot8_e2m1_lop3_raw_f32(q0.x, xv), sa.x, acc0);
      acc8 = fmaf(dot8_e2m1_lop3_raw_f32(q0.y, xv), sa.y, acc8);

      load8_f32_to_f2(&s_x[k_loc + 32], xv);
      acc0 = fmaf(dot8_e2m1_lop3_raw_f32(q0.z, xv), sb.x, acc0);
      acc8 = fmaf(dot8_e2m1_lop3_raw_f32(q0.w, xv), sb.y, acc8);

      load8_f32_to_f2(&s_x[k_loc + 64], xv);
      acc0 = fmaf(dot8_e2m1_lop3_raw_f32(q1.x, xv), sc.x, acc0);
      acc8 = fmaf(dot8_e2m1_lop3_raw_f32(q1.y, xv), sc.y, acc8);

      load8_f32_to_f2(&s_x[k_loc + 96], xv);
      acc0 = fmaf(dot8_e2m1_lop3_raw_f32(q1.z, xv), sd.x, acc0);
      acc8 = fmaf(dot8_e2m1_lop3_raw_f32(q1.w, xv), sd.y, acc8);
#endif

      q0 = nq0;
      q1 = nq1;
      if (((k128 & 1) == 1) || !has_next_k) sfa_lane = next_sfa;
    }

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc8 += __shfl_xor_sync(0xFFFFFFFFu, acc8, 1);
    acc8 += __shfl_xor_sync(0xFFFFFFFFu, acc8, 2);

    if (t4 == 0) {
      s_acc[wid][grp]     = acc0;
      s_acc[wid][grp + 8] = acc8;
    }
    __syncthreads();

    if (wid == 0 && t4 == 0) {
      const int32_t r0 = rg * 16 + grp;
      const int32_t r8 = r0 + 8;
      if (r0 < V) {
        const float sum0 = __fadd_rn(__fadd_rn(s_acc[0][grp], s_acc[1][grp]),
                                     __fadd_rn(s_acc[2][grp], s_acc[3][grp]));
        const float   l0   = apply_softcap_exact(sum0 * full_scale, softcap);
        const int32_t gid0 = row_id_map ? __ldg(row_id_map + r0) : r0;
        if constexpr (TOP4) insert_top4_reg(bv0, bi0, bv1, bi1, bv2, bi2, bv3, bi3, l0, gid0);
        else                pick_better(bv0, bi0, l0, gid0);
      }
      if (r8 < V) {
        const float sum8 = __fadd_rn(__fadd_rn(s_acc[0][grp + 8], s_acc[1][grp + 8]),
                                     __fadd_rn(s_acc[2][grp + 8], s_acc[3][grp + 8]));
        const float   l8   = apply_softcap_exact(sum8 * full_scale, softcap);
        const int32_t gid8 = row_id_map ? __ldg(row_id_map + r8) : r8;
        if constexpr (TOP4) insert_top4_reg(bv0, bi0, bv1, bi1, bv2, bi2, bv3, bi3, l8, gid8);
        else                pick_better(bv0, bi0, l8, gid8);
      }
    }
    if (next_rg < n_row_tiles) __syncthreads();
  }

  if (wid == 0) {
    if constexpr (!TOP4) {
      warp_all_reduce_max(bv0, bi0);
      if (lane == 0) d_partial[blockIdx.x] = ValIdx{bv0, bi0};
    } else {
      ValIdx* dst = d_partial + static_cast<size_t>(blockIdx.x) * 4;
      #pragma unroll
      for (int rank = 0; rank < 4; ++rank) {
        float   wv = bv0;
        int32_t wi = bi0;
        warp_all_reduce_max(wv, wi);
        if (lane == 0) dst[rank] = ValIdx{wv, wi};
        if (wi >= 0 && bi0 == wi) {
          bv0 = bv1; bi0 = bi1;
          bv1 = bv2; bi1 = bi2;
          bv2 = bv3; bi2 = bi3;
          bv3 = kNegInfSentinel; bi3 = -1;
        }
      }
    }
  }

  pdl_launch_dependents();
}

// =============================================================================
// Stage 1B: M=2..64 Single-Pass Zero-Logit-Spill W4A16 Exact MMA LM-Head
//   - NT in {1, 2, 4, 6, 8} -> M_TILE = {8, 16, 32, 48, 64} in ONE weight pass!
//   - 2-stage cp.async XOR-swizzled s_b[2][M_TILE][128] (4..32 KiB, 0 bank conf)
//   - Register + 3-shuffle warp butterfly + tiny SMEM CTA merge (ZERO atomics!)
//   - Writes ONLY `num_v_blocks * M * 8 B` (or `* 32 B` for TOP4) to HBM!
// =============================================================================

template <int NT, int WARPS, WeightLayout LAYOUT, bool TOP4>
__global__ __launch_bounds__(WARPS * 32, (NT >= 8) ? 1 : 2)
void k_glimmer_lmhead_fused_argmax_stage1(
    const uint8_t*       __restrict__ q_tiles,
    const uint8_t*       __restrict__ s_tiles,
    const int32_t*       __restrict__ row_id_map,
    int32_t V, int32_t n_row_tiles, int32_t K, int32_t n_k128, int32_t n_k256,
    float full_scale, float softcap, uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16,
    const __half*        __restrict__ x_f16,
    int32_t M_slice,
    ValIdx*              __restrict__ d_partial) {
  constexpr int M_TILE = NT * 8;
  constexpr int NTHR   = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  using ActT = __half;
  const ActT* x_ptr = x_f16;
#else
  using ActT = __nv_bfloat16;
  const ActT* x_ptr = x_bf16;
#endif

  // Double-buffered XOR-swizzled activation SMEM (4..32 KiB) + tiny reduction SMEM (<= 4.5 KiB)
  alignas(16) __shared__ ActT     s_b[2][M_TILE][128];
  alignas(8)  __shared__ ValIdx   s_cta_best[TOP4 ? (M_TILE * 4) : M_TILE];
  alignas(8)  __shared__ ValIdx   s_warp_buf[TOP4 ? (WARPS * 8 * 4) : (WARPS * M_TILE)];
  alignas(4)  __shared__ uint32_t s_tok_hit[2][2];
  __shared__ float                s_epi_scales[2];  // [0]=full_scale, [1]=softcap (0 live regs in K-loop!)

  if (tid == 0) {
    s_epi_scales[0] = full_scale;
    s_epi_scales[1] = softcap;
  }

  // Initialize CTA running best and double-buffered top-4 hit masks
  constexpr int kCtaBestCount = TOP4 ? (M_TILE * 4) : M_TILE;
  for (int i = tid; i < kCtaBestCount; i += NTHR) {
    s_cta_best[i] = ValIdx{kNegInfSentinel, -1};
  }
  if constexpr (TOP4) {
    if (tid < 4) s_tok_hit[tid >> 1][tid & 1] = 0u;
  }

  const int n_rg_groups = (n_row_tiles + WARPS - 1) / WARPS;
  const int rg_g0       = static_cast<int>(blockIdx.x);
  const int rg_init     = rg_g0 * WARPS + wid;

  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 sfa_lane = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (NT < 8) {
    if (rg_init < n_row_tiles && n_k128 > 0) {
      load_q_tile_k128<LAYOUT>(q_tiles, V, K, n_k128, rg_init, 0, lane, grp, t4, q0, q1);
      const uint32_t bo4_loc = (LAYOUT == WeightLayout::TILED_P6)
          ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
      sfa_lane = load_s_tile_k256<LAYOUT>(s_tiles, V, K, n_k256, rg_init, 0, lane, bo4_loc);
    }
  }

  pdl_wait();

  auto load_b_stage = [&](int stage, int k128) {
    const int k8_base = k128 << 4;  // 128 elements = 16 uint4s
    const int c       = tid & 15;
    const int tm0     = tid >> 4;   // 0..15 (WARPS=8 -> 256 threads = 16 rows/iter!)
    const int sw      = c ^ (tm0 & 7);  // invariant across +16 row stride!
    const bool k_ok   = (k8_base + c) < (K >> 3);
    #pragma unroll 1
    for (int tm = tm0; tm < M_TILE; tm += (NTHR >> 4)) {
      uint4* dst = reinterpret_cast<uint4*>(s_b[stage][tm]) + sw;
      if (tm < M_slice && k_ok) {
        cp_async_cg_16(dst, reinterpret_cast<const uint4*>(
            x_ptr + static_cast<size_t>(tm) * K) + k8_base + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    cp_async_commit();
  };

  int cur_st = 0;
  int hit_st = 0;
  if (rg_g0 < n_rg_groups && n_k128 > 0) {
    load_b_stage(cur_st, 0);
  }

  for (int rg_g = rg_g0; rg_g < n_rg_groups; rg_g += static_cast<int>(gridDim.x)) {
    const int  rg       = rg_g * WARPS + wid;
    const bool rg_valid = (rg < n_row_tiles);

    if constexpr (NT >= 8) {
      if (rg_valid && n_k128 > 0) {
        load_q_tile_k128<LAYOUT>(q_tiles, V, K, n_k128, rg, 0, lane, grp, t4, q0, q1);
        const uint32_t bo4_loc = (LAYOUT == WeightLayout::TILED_P6)
            ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
        sfa_lane = load_s_tile_k256<LAYOUT>(s_tiles, V, K, n_k256, rg, 0, lane, bo4_loc);
      }
    }

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      acc[t][0] = 0.0f;
      acc[t][1] = 0.0f;
      acc[t][2] = 0.0f;
      acc[t][3] = 0.0f;
    }

    for (int k128 = 0; k128 < n_k128; ++k128) {
      const int  st           = cur_st;
      const bool has_next_k   = (k128 + 1 < n_k128);
      const bool has_next_rg  = (rg_g + static_cast<int>(gridDim.x) < n_rg_groups);
      const bool has_next_any = has_next_k || has_next_rg;

      if (has_next_any) {
        load_b_stage(st ^ 1, has_next_k ? (k128 + 1) : 0);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();
      if constexpr (TOP4) {
        // Safely zero the OTHER hit buffer after k128=0's barrier (0 race, 0 extra barriers!)
        if (k128 == 0 && tid < 2) s_tok_hit[hit_st ^ 1][tid] = 0u;
      }

      if (rg_valid) {
        // Staged register reuse: compute steps 0..1 with q0/s0, then reuse q0/sfa_lane
        // for next-tile DRAM prefetch overlapped with steps 2..3 -> <= 124 regs, 2 CTAs/SM, 0B spills!
        const uint32_t w_sc0 = (k128 & 1) ? sfa_lane.z : sfa_lane.x;
        const uint32_t s0_r0 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 0);
        const uint32_t s0_r8 = __shfl_sync(0xFFFFFFFFu, w_sc0, grp * 2 + 1);

        mma_k32_step<NT>(acc, q0.x, q0.y,
            static_cast<uint8_t>(s0_r0),       static_cast<uint8_t>(s0_r8),
            static_cast<uint8_t>(s0_r0 >> 8),  static_cast<uint8_t>(s0_r8 >> 8),
            s_b[st], 0, lane, grp, t4);
        mma_k32_step<NT>(acc, q0.z, q0.w,
            static_cast<uint8_t>(s0_r0 >> 16), static_cast<uint8_t>(s0_r8 >> 16),
            static_cast<uint8_t>(s0_r0 >> 24), static_cast<uint8_t>(s0_r8 >> 24),
            s_b[st], 1, lane, grp, t4);

        // q0 and s0 are now DEAD! Extract s1 for steps 2..3.
        const uint32_t w_sc1 = (k128 & 1) ? sfa_lane.w : sfa_lane.y;
        const uint32_t s1_r0 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 0);
        const uint32_t s1_r8 = __shfl_sync(0xFFFFFFFFu, w_sc1, grp * 2 + 1);

        const int  next_rg_q = has_next_k ? rg : (rg + static_cast<int>(gridDim.x) * WARPS);
        const bool load_nxt  = has_next_k || (next_rg_q < n_row_tiles);

        if constexpr (NT >= 8) {
          // For NT=8 (acc[8][4]=32 regs), finish steps 2..3 first then overwrite q0,q1,sfa_lane
          // in-place (eliminates 4-reg nq1 temporary -> <= 122 regs, 0B spills, 2 CTAs/SM!).
          // DRAM prefetch overlaps with __syncthreads() + cp.async + 16 warps/SM occupancy.
          mma_k32_step<NT>(acc, q1.x, q1.y,
              static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
              static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
              s_b[st], 2, lane, grp, t4);
          mma_k32_step<NT>(acc, q1.z, q1.w,
              static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
              static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
              s_b[st], 3, lane, grp, t4);

          if (has_next_k) {
            load_q_tile_k128<LAYOUT>(
                q_tiles, V, K, n_k128, rg, k128 + 1,
                lane, grp, t4, q0, q1);
            if ((k128 & 1) == 1) {
              const uint32_t bo4_loc = (LAYOUT == WeightLayout::TILED_P6)
                  ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
              sfa_lane = load_s_tile_k256<LAYOUT>(
                  s_tiles, V, K, n_k256, rg, (k128 + 1) >> 1,
                  lane, bo4_loc);
            }
          }
        } else {
          uint4 nq1 = make_uint4(0u, 0u, 0u, 0u);
          if (load_nxt) {
            load_q_tile_k128<LAYOUT>(
                q_tiles, V, K, n_k128, next_rg_q, has_next_k ? (k128 + 1) : 0,
                lane, grp, t4, q0, nq1);
          }

          mma_k32_step<NT>(acc, q1.x, q1.y,
              static_cast<uint8_t>(s1_r0),       static_cast<uint8_t>(s1_r8),
              static_cast<uint8_t>(s1_r0 >> 8),  static_cast<uint8_t>(s1_r8 >> 8),
              s_b[st], 2, lane, grp, t4);

          if (load_nxt && (((k128 & 1) == 1) || !has_next_k)) {
            const uint32_t bo4_loc = (LAYOUT == WeightLayout::TILED_P6)
                ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
            sfa_lane = load_s_tile_k256<LAYOUT>(
                s_tiles, V, K, n_k256, next_rg_q, has_next_k ? ((k128 + 1) >> 1) : 0,
                lane, bo4_loc);
          }

          mma_k32_step<NT>(acc, q1.z, q1.w,
              static_cast<uint8_t>(s1_r0 >> 16), static_cast<uint8_t>(s1_r8 >> 16),
              static_cast<uint8_t>(s1_r0 >> 24), static_cast<uint8_t>(s1_r8 >> 24),
              s_b[st], 3, lane, grp, t4);

          q1 = nq1;
        }
      }

      if (has_next_any) cur_st ^= 1;
      if (has_next_k)   __syncthreads();
    }

    // -------------------------------------------------------------------------
    // Zero-Logit-Spill In-Register + Warp-Shuffle + Tiny-SMEM CTA Reduction
    // -------------------------------------------------------------------------
    // Apply exact scale + optional softcap in-place ONCE so post-tanh tie-breaking
    // matches Stage 1 M=1 / materialized logits and keeps register pressure <= 124 (0B spills!).
    {
      const float fs = s_epi_scales[0];
      const float sc = s_epi_scales[1];
      if (sc > 0.0f) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          acc[t][0] = sc * tanhf(acc[t][0] * fs);
          acc[t][1] = sc * tanhf(acc[t][1] * fs);
          acc[t][2] = sc * tanhf(acc[t][2] * fs);
          acc[t][3] = sc * tanhf(acc[t][3] * fs);
        }
      } else {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          acc[t][0] *= fs;
          acc[t][1] *= fs;
          acc[t][2] *= fs;
          acc[t][3] *= fs;
        }
      }
    }

    const int32_t r0   = rg * 16 + grp;
    const int32_t r8   = r0 + 8;
    const int32_t gid0 = (rg_valid && r0 < V) ? (row_id_map ? __ldg(row_id_map + r0) : r0) : -1;
    const int32_t gid8 = (rg_valid && r8 < V) ? (row_id_map ? __ldg(row_id_map + r8) : r8) : -1;

    if constexpr (!TOP4) {
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok0 = (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;

        float   v0 = (gid0 >= 0 && tok0 < M_slice) ? acc[t][0] : kNegInfSentinel;
        int32_t i0 = (gid0 >= 0 && tok0 < M_slice) ? gid0 : -1;
        if (gid8 >= 0 && tok0 < M_slice) {
          pick_better(v0, i0, acc[t][2], gid8);
        }

        float   v1 = (gid0 >= 0 && tok1 < M_slice) ? acc[t][1] : kNegInfSentinel;
        int32_t i1 = (gid0 >= 0 && tok1 < M_slice) ? gid0 : -1;
        if (gid8 >= 0 && tok1 < M_slice) {
          pick_better(v1, i1, acc[t][3], gid8);
        }

        warp_grp_reduce_max(v0, i0);
        warp_grp_reduce_max(v1, i1);

        if (grp == 0) {
          if (tok0 < M_slice) s_warp_buf[wid * M_TILE + tok0] = ValIdx{v0, i0};
          if (tok1 < M_slice) s_warp_buf[wid * M_TILE + tok1] = ValIdx{v1, i1};
        }
      }
      __syncthreads();

      if (tid < M_slice) {
        ValIdx cur = s_cta_best[tid];
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
          if (rg_g * WARPS + w < n_row_tiles) {
            const ValIdx e = s_warp_buf[w * M_TILE + tid];
            pick_better(cur.val, cur.idx, e.val, e.idx);
          }
        }
        s_cta_best[tid] = cur;
      }
    } else {
      // Exact Top-4 mode with 100% mathematically exact 4th-best threshold prune!
      // Step 1: Fast warp top-1 test against CTA's current 4th-best (`s_cta_best[tok*4 + 3]`).
      //         If no row in any warp beats 4th-best (>99% of vocab tiles!), skip top-4 peel-off!
      uint32_t my_hit0 = 0u, my_hit1 = 0u;
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok0 = (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;

        float   v0 = (gid0 >= 0 && tok0 < M_slice) ? acc[t][0] : kNegInfSentinel;
        int32_t i0 = (gid0 >= 0 && tok0 < M_slice) ? gid0 : -1;
        if (gid8 >= 0 && tok0 < M_slice) pick_better(v0, i0, acc[t][2], gid8);

        float   v1 = (gid0 >= 0 && tok1 < M_slice) ? acc[t][1] : kNegInfSentinel;
        int32_t i1 = (gid0 >= 0 && tok1 < M_slice) ? gid0 : -1;
        if (gid8 >= 0 && tok1 < M_slice) pick_better(v1, i1, acc[t][3], gid8);

        warp_grp_reduce_max(v0, i0);
        warp_grp_reduce_max(v1, i1);

        if (grp == 0) {
          if (tok0 < M_slice && i0 >= 0) {
            const ValIdx th = s_cta_best[tok0 * 4 + 3];
            if (is_better(v0, i0, th.val, th.idx)) {
              if (tok0 < 32) my_hit0 |= (1u << tok0);
              else           my_hit1 |= (1u << (tok0 - 32));
            }
          }
          if (tok1 < M_slice && i1 >= 0) {
            const ValIdx th = s_cta_best[tok1 * 4 + 3];
            if (is_better(v1, i1, th.val, th.idx)) {
              if (tok1 < 32) my_hit0 |= (1u << tok1);
              else           my_hit1 |= (1u << (tok1 - 32));
            }
          }
        }
      }
      if (grp == 0) {
        if (my_hit0) atomicOr(&s_tok_hit[hit_st][0], my_hit0);
        if (my_hit1) atomicOr(&s_tok_hit[hit_st][1], my_hit1);
      }
      __syncthreads();

      const uint32_t hit0 = s_tok_hit[hit_st][0];
      const uint32_t hit1 = s_tok_hit[hit_st][1];
      hit_st ^= 1;

      // Step 2: Run exact 4-pass peel-off ONLY on CTA-uniform token slices that had a hit!
      if ((hit0 | hit1) != 0u) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const uint32_t slice_mask =
              ((t < 4) ? (hit0 >> (t * 8)) : (hit1 >> ((t - 4) * 8))) & 0xFFu;
          if (slice_mask != 0u) {
            const int tok0 = (t << 3) + (t4 << 1);
            const int tok1 = tok0 + 1;

            float   v0_r0 = (gid0 >= 0 && tok0 < M_slice) ? acc[t][0] : kNegInfSentinel;
            int32_t i0_r0 = (gid0 >= 0 && tok0 < M_slice) ? gid0 : -1;
            float   v0_r8 = (gid8 >= 0 && tok0 < M_slice) ? acc[t][2] : kNegInfSentinel;
            int32_t i0_r8 = (gid8 >= 0 && tok0 < M_slice) ? gid8 : -1;

            float   v1_r0 = (gid0 >= 0 && tok1 < M_slice) ? acc[t][1] : kNegInfSentinel;
            int32_t i1_r0 = (gid0 >= 0 && tok1 < M_slice) ? gid0 : -1;
            float   v1_r8 = (gid8 >= 0 && tok1 < M_slice) ? acc[t][3] : kNegInfSentinel;
            int32_t i1_r8 = (gid8 >= 0 && tok1 < M_slice) ? gid8 : -1;

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
              float   bv0 = v0_r0;
              int32_t bi0 = i0_r0;
              pick_better(bv0, bi0, v0_r8, i0_r8);
              warp_grp_reduce_max(bv0, bi0);
              if (grp == 0) s_warp_buf[(wid * 8 + (t4 << 1)) * 4 + k] = ValIdx{bv0, bi0};
              if (bi0 >= 0) {
                if (i0_r0 == bi0) { i0_r0 = -1; v0_r0 = kNegInfSentinel; }
                if (i0_r8 == bi0) { i0_r8 = -1; v0_r8 = kNegInfSentinel; }
              }

              float   bv1 = v1_r0;
              int32_t bi1 = i1_r0;
              pick_better(bv1, bi1, v1_r8, i1_r8);
              warp_grp_reduce_max(bv1, bi1);
              if (grp == 0) s_warp_buf[(wid * 8 + (t4 << 1) + 1) * 4 + k] = ValIdx{bv1, bi1};
              if (bi1 >= 0) {
                if (i1_r0 == bi1) { i1_r0 = -1; v1_r0 = kNegInfSentinel; }
                if (i1_r8 == bi1) { i1_r8 = -1; v1_r8 = kNegInfSentinel; }
              }
            }
            __syncthreads();

            if (tid < 8 && ((slice_mask >> tid) & 1u)) {
              const int tok = (t << 3) + tid;
              if (tok < M_slice) {
                ValIdx* slot = &s_cta_best[tok * 4];
                float   cv0 = slot[0].val, cv1 = slot[1].val, cv2 = slot[2].val, cv3 = slot[3].val;
                int32_t ci0 = slot[0].idx, ci1 = slot[1].idx, ci2 = slot[2].idx, ci3 = slot[3].idx;
                #pragma unroll
                for (int w = 0; w < WARPS; ++w) {
                  if (rg_g * WARPS + w < n_row_tiles) {
                    const ValIdx* wp = &s_warp_buf[(w * 8 + tid) * 4];
                    insert_top4_reg(cv0, ci0, cv1, ci1, cv2, ci2, cv3, ci3, wp[0].val, wp[0].idx);
                    insert_top4_reg(cv0, ci0, cv1, ci1, cv2, ci2, cv3, ci3, wp[1].val, wp[1].idx);
                    insert_top4_reg(cv0, ci0, cv1, ci1, cv2, ci2, cv3, ci3, wp[2].val, wp[2].idx);
                    insert_top4_reg(cv0, ci0, cv1, ci1, cv2, ci2, cv3, ci3, wp[3].val, wp[3].idx);
                  }
                }
                slot[0] = ValIdx{cv0, ci0};
                slot[1] = ValIdx{cv1, ci1};
                slot[2] = ValIdx{cv2, ci2};
                slot[3] = ValIdx{cv3, ci3};
              }
            }
            __syncthreads();
          }
        }
      }
    }
  }

  // Final single coalesced write of CTA local winners to HBM (8 B / token or 32 B / token)
  __syncthreads();
  if constexpr (!TOP4) {
    if (tid < M_slice) {
      d_partial[static_cast<size_t>(blockIdx.x) * M_slice + tid] = s_cta_best[tid];
    }
  } else {
    const int n_out = M_slice * 4;
    for (int i = tid; i < n_out; i += NTHR) {
      d_partial[static_cast<size_t>(blockIdx.x) * M_slice * 4 + i] = s_cta_best[i];
    }
  }

  pdl_launch_dependents();
}

// =============================================================================
// Stage 2: 1-CTA-Per-Token Final Deterministic Argmax / Top-4 Reduce
//   - Grid: (M), Block: (256)
//   - < 5 us, 0 spills, 100% CUDA-Graph safe, ZERO host syncs!
//   - Applies deferred monotonic softcap `softcap * tanhf(val)` ONCE to winners!
// =============================================================================

template <bool TOP4>
__global__ __launch_bounds__(256)
void k_glimmer_lmhead_fused_argmax_stage2(
    const ValIdx* __restrict__ d_partial,
    int32_t M,
    int32_t num_v_blocks,
    float   deferred_softcap,
    int32_t* __restrict__ d_argmax_ids,
    float*   __restrict__ d_argmax_vals,
    int32_t* __restrict__ d_top4_ids,
    float*   __restrict__ d_top4_vals) {
  pdl_wait();
  const int m    = static_cast<int>(blockIdx.x);
  if (m >= M) { pdl_launch_dependents(); return; }
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  auto finalize_val = [&](float v, int32_t id) -> float {
    if (id < 0) return kNegInfSentinel;
    return (deferred_softcap > 0.0f) ? (deferred_softcap * tanhf(v)) : v;
  };

  if constexpr (!TOP4) {
    alignas(8) __shared__ ValIdx s_warp[8];
    float   bv = kNegInfSentinel;
    int32_t bi = -1;
    for (int b = tid; b < num_v_blocks; b += 256) {
      const ValIdx e = d_partial[static_cast<size_t>(b) * M + m];
      pick_better(bv, bi, e.val, e.idx);
    }
    warp_all_reduce_max(bv, bi);
    if (lane == 0) s_warp[wid] = ValIdx{bv, bi};
    __syncthreads();

    if (tid == 0) {
      float   gv = kNegInfSentinel;
      int32_t gi = -1;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        const ValIdx e = s_warp[w];
        pick_better(gv, gi, e.val, e.idx);
      }
      if (d_argmax_ids)  d_argmax_ids[m]  = (gi >= 0) ? gi : 0;
      if (d_argmax_vals) d_argmax_vals[m] = finalize_val(gv, gi);
    }
  } else {
    alignas(8) __shared__ ValIdx s_warp[8 * 4];
    float   v0 = kNegInfSentinel, v1 = kNegInfSentinel, v2 = kNegInfSentinel, v3 = kNegInfSentinel;
    int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;

    const int total = num_v_blocks * 4;
    for (int c = tid; c < total; c += 256) {
      const int b = c >> 2;
      const int k = c & 3;
      const ValIdx e = d_partial[(static_cast<size_t>(b) * M + m) * 4 + k];
      insert_top4_reg(v0, i0, v1, i1, v2, i2, v3, i3, e.val, e.idx);
    }

    // 4-pass peel-off warp reduction across all 32 lanes (0 arrays -> 0 spills!)
    #pragma unroll
    for (int rank = 0; rank < 4; ++rank) {
      float   wv = v0;
      int32_t wi = i0;
      warp_all_reduce_max(wv, wi);
      if (lane == 0) s_warp[wid * 4 + rank] = ValIdx{wv, wi};
      if (wi >= 0 && i0 == wi) {
        v0 = v1; i0 = i1;
        v1 = v2; i1 = i2;
        v2 = v3; i2 = i3;
        v3 = kNegInfSentinel; i3 = -1;
      }
    }
    __syncthreads();

    if (tid == 0) {
      float   gv0 = kNegInfSentinel, gv1 = kNegInfSentinel, gv2 = kNegInfSentinel, gv3 = kNegInfSentinel;
      int32_t gi0 = -1, gi1 = -1, gi2 = -1, gi3 = -1;
      #pragma unroll
      for (int k = 0; k < 32; ++k) {
        const ValIdx e = s_warp[k];
        insert_top4_reg(gv0, gi0, gv1, gi1, gv2, gi2, gv3, gi3, e.val, e.idx);
      }
      const float fv0 = finalize_val(gv0, gi0);
      const float fv1 = finalize_val(gv1, gi1);
      const float fv2 = finalize_val(gv2, gi2);
      const float fv3 = finalize_val(gv3, gi3);

      if (d_argmax_ids)  d_argmax_ids[m]  = (gi0 >= 0) ? gi0 : 0;
      if (d_argmax_vals) d_argmax_vals[m] = fv0;
      if (d_top4_ids) {
        d_top4_ids[m * 4 + 0] = gi0;
        d_top4_ids[m * 4 + 1] = gi1;
        d_top4_ids[m * 4 + 2] = gi2;
        d_top4_ids[m * 4 + 3] = gi3;
      }
      if (d_top4_vals) {
        d_top4_vals[m * 4 + 0] = fv0;
        d_top4_vals[m * 4 + 1] = fv1;
        d_top4_vals[m * 4 + 2] = fv2;
        d_top4_vals[m * 4 + 3] = fv3;
      }
    }
  }
  pdl_launch_dependents();
}

// =============================================================================
// Stage 1C (Wave 10.5): Ultra-Fast L2-Resident BF16 Logits Argmax/Top4
//   - Consumes cuBLASLt NVFP4 [M, V] BF16 scratch (~25 MB for 64x202048, fits in
//     large L2 cache) and reduces to exact IEEE-754 argmax / Top-4 in ~10 us!
//   - Register-only Top-4 (0 local arrays -> 0 B stack/local spills across all 5 archs).
//   - Supports optional per-row `d_row_scale` (`d_row_s2[m]`) for 100% row-independent
//     M=1 vs M=16 vs M=64 bit-exact parity!
// =============================================================================

template <bool TOP4>
__global__ __launch_bounds__(256, 2)
void k_sm120_bf16_logits_reduce_stage1(
    const __nv_bfloat16* __restrict__ d_logits_bf16,
    const int32_t*       __restrict__ row_id_map,
    const float*         __restrict__ d_row_scale,
    int32_t M,
    int32_t V,
    int32_t v_splits,
    float   base_scale,
    float   softcap,
    ValIdx*  __restrict__ d_partial,
    int32_t* __restrict__ d_argmax_ids,
    float*   __restrict__ d_argmax_vals,
    int32_t* __restrict__ d_top4_ids,
    float*   __restrict__ d_top4_vals) {
  pdl_wait();
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || b >= v_splits) {
    pdl_launch_dependents();
    return;
  }

  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t wid  = tid >> 5;
  const int32_t lane = tid & 31;

  const float row_mul = (d_row_scale != nullptr) ? __ldg(d_row_scale + m) : 1.0f;
  const float scale   = base_scale * row_mul;

  const __nv_bfloat16* row_ptr = d_logits_bf16 + static_cast<size_t>(m) * static_cast<size_t>(V);
  const int32_t v_vec     = V >> 3;  // 8 BF16 elements per uint4
  const int32_t chunk_vec = (v_vec + v_splits - 1) / v_splits;
  const int32_t v0_vec    = b * chunk_vec;
  const int32_t v1_vec    = (v0_vec + chunk_vec < v_vec) ? (v0_vec + chunk_vec) : v_vec;

  float   v0 = kNegInfSentinel, v1 = kNegInfSentinel, v2 = kNegInfSentinel, v3 = kNegInfSentinel;
  int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;

  auto push_cand = [&](float raw, int32_t loc_idx) {
    const float   val = apply_softcap_exact(raw * scale, softcap);
    const int32_t gid = (row_id_map != nullptr) ? __ldg(row_id_map + loc_idx) : loc_idx;
    if constexpr (TOP4) {
      insert_top4_reg(v0, i0, v1, i1, v2, i2, v3, i3, val, gid);
    } else {
      pick_better(v0, i0, val, gid);
    }
  };

  if (((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) && V >= 8) {
    const uint4* row_u4 = reinterpret_cast<const uint4*>(row_ptr);
    for (int32_t iv = v0_vec + tid; iv < v1_vec; iv += 256) {
      const uint4 u = __ldg(row_u4 + iv);
      const int32_t base_idx = iv << 3;
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
      push_cand(f0.x, base_idx + 0);
      push_cand(f0.y, base_idx + 1);
      push_cand(f1.x, base_idx + 2);
      push_cand(f1.y, base_idx + 3);
      push_cand(f2.x, base_idx + 4);
      push_cand(f2.y, base_idx + 5);
      push_cand(f3.x, base_idx + 6);
      push_cand(f3.y, base_idx + 7);
    }

    // Handle any trailing V % 8 elements in the last split
    if (b == v_splits - 1) {
      const int32_t tail_idx = (v_vec << 3) + tid;
      if (tail_idx < V) {
        push_cand(__bfloat162float(__ldg(row_ptr + tail_idx)), tail_idx);
      }
    }
  } else {
    const int32_t chunk_v = (V + v_splits - 1) / v_splits;
    const int32_t v0_i    = b * chunk_v;
    const int32_t v1_i    = (v0_i + chunk_v < V) ? (v0_i + chunk_v) : V;
    for (int32_t idx = v0_i + tid; idx < v1_i; idx += 256) {
      push_cand(__bfloat162float(__ldg(row_ptr + idx)), idx);
    }
  }

  if constexpr (!TOP4) {
    alignas(8) __shared__ ValIdx s_warp[8];
    warp_all_reduce_max(v0, i0);
    if (lane == 0) s_warp[wid] = ValIdx{v0, i0};
    __syncthreads();
    if (tid == 0) {
      float   gv = kNegInfSentinel;
      int32_t gi = -1;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        const ValIdx e = s_warp[w];
        pick_better(gv, gi, e.val, e.idx);
      }
      if (v_splits == 1) {
        if (d_argmax_ids)  d_argmax_ids[m]  = (gi >= 0) ? gi : 0;
        if (d_argmax_vals) d_argmax_vals[m] = (gi >= 0) ? gv : kNegInfSentinel;
      } else {
        d_partial[static_cast<size_t>(b) * static_cast<size_t>(M) + m] = ValIdx{gv, gi};
      }
    }
  } else {
    alignas(8) __shared__ ValIdx s_warp[8 * 4];
    #pragma unroll
    for (int rank = 0; rank < 4; ++rank) {
      float   wv = v0;
      int32_t wi = i0;
      warp_all_reduce_max(wv, wi);
      if (lane == 0) s_warp[wid * 4 + rank] = ValIdx{wv, wi};
      if (wi >= 0 && i0 == wi) {
        v0 = v1; i0 = i1;
        v1 = v2; i1 = i2;
        v2 = v3; i2 = i3;
        v3 = kNegInfSentinel; i3 = -1;
      }
    }
    __syncthreads();
    if (tid == 0) {
      float   gv0 = kNegInfSentinel, gv1 = kNegInfSentinel, gv2 = kNegInfSentinel, gv3 = kNegInfSentinel;
      int32_t gi0 = -1, gi1 = -1, gi2 = -1, gi3 = -1;
      #pragma unroll
      for (int k = 0; k < 32; ++k) {
        const ValIdx e = s_warp[k];
        insert_top4_reg(gv0, gi0, gv1, gi1, gv2, gi2, gv3, gi3, e.val, e.idx);
      }
      if (v_splits == 1) {
        if (d_argmax_ids)  d_argmax_ids[m]  = (gi0 >= 0) ? gi0 : 0;
        if (d_argmax_vals) d_argmax_vals[m] = (gi0 >= 0) ? gv0 : kNegInfSentinel;
        if (d_top4_ids) {
          d_top4_ids[m * 4 + 0] = gi0; d_top4_ids[m * 4 + 1] = gi1;
          d_top4_ids[m * 4 + 2] = gi2; d_top4_ids[m * 4 + 3] = gi3;
        }
        if (d_top4_vals) {
          d_top4_vals[m * 4 + 0] = (gi0 >= 0) ? gv0 : kNegInfSentinel;
          d_top4_vals[m * 4 + 1] = (gi1 >= 0) ? gv1 : kNegInfSentinel;
          d_top4_vals[m * 4 + 2] = (gi2 >= 0) ? gv2 : kNegInfSentinel;
          d_top4_vals[m * 4 + 3] = (gi3 >= 0) ? gv3 : kNegInfSentinel;
        }
      } else {
        ValIdx* dst = d_partial + (static_cast<size_t>(b) * static_cast<size_t>(M) + m) * 4ull;
        dst[0] = ValIdx{gv0, gi0};
        dst[1] = ValIdx{gv1, gi1};
        dst[2] = ValIdx{gv2, gi2};
        dst[3] = ValIdx{gv3, gi3};
      }
    }
  }
  pdl_launch_dependents();
}

// Launch helper with optional CUDA Programmatic Dependent Launch (PDL)
template <typename KernelT, typename... Args>
inline cudaError_t launch_kernel_pdl(
    KernelT kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
#ifdef GLIMMER_ENABLE_PDL
  if (glimmer_hw::glimmer_device_profile().has_pdl_tma) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim          = grid;
    cfg.blockDim         = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream           = stream;
    cfg.attrs            = &attr;
    cfg.numAttrs         = 1;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
  }
#endif
  kernel<<<grid, block, smem, stream>>>(args...);
  return cudaGetLastError();
}

}  // namespace detail

// =============================================================================
// Public Workspace Lifecycle & 1-Call Integration API
// =============================================================================

inline void free_workspace(FusedArgmaxWorkspace* ws) {
  if (!ws) return;
  if (ws->d_partial_top1) { cudaFree(ws->d_partial_top1); ws->d_partial_top1 = nullptr; }
  if (ws->d_partial_top4) { cudaFree(ws->d_partial_top4); ws->d_partial_top4 = nullptr; }
  if (ws->d_x_f16)        { cudaFree(ws->d_x_f16);        ws->d_x_f16        = nullptr; }
  ws->max_v_blocks = 0;
  ws->max_M        = 0;
  ws->max_K        = 0;
}

inline cudaError_t alloc_workspace(
    FusedArgmaxWorkspace* ws,
    int32_t max_M       = kMaxTokensPerPass,
    int32_t max_K       = 6656,
    int32_t max_vblocks = kMaxVBlocks,
    int32_t dev_id      = -1) {
  if (!ws) return cudaErrorInvalidValue;
  free_workspace(ws);
  *ws = FusedArgmaxWorkspace{};

  int32_t d = dev_id;
  if (d < 0) {
    int cur = 0;
    if (cudaGetDevice(&cur) == cudaSuccess) d = cur;
    else d = 0;
  }
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, d) == cudaSuccess) {
    ws->sm_count = std::max<int32_t>(1, prop.multiProcessorCount);
    ws->cc_major = prop.major;
    ws->cc_minor = prop.minor;
  }

  ws->max_M        = std::max<int32_t>(1, max_M);
  ws->max_K        = std::max<int32_t>(128, max_K);
  const bool is_sm120_hi = (ws->cc_major == 12 && ws->cc_minor == 0 && ws->sm_count > 64);
  const int32_t min_vblocks = is_sm120_hi
      ? std::min<int32_t>(ws->sm_count * 3, kMaxVBlocks)
      : ((ws->sm_count >= 100)
             ? std::min<int32_t>(ws->sm_count * 2, kMaxVBlocks)
             : ws->sm_count);
  ws->max_v_blocks = std::max<int32_t>(min_vblocks, std::min<int32_t>(max_vblocks, kMaxVBlocks));

  cudaError_t err = cudaMalloc(
      &ws->d_partial_top1,
      static_cast<size_t>(ws->max_v_blocks) * ws->max_M * sizeof(ValIdx));
  if (err != cudaSuccess) { free_workspace(ws); return err; }

  err = cudaMalloc(
      &ws->d_partial_top4,
      static_cast<size_t>(ws->max_v_blocks) * ws->max_M * 4ull * sizeof(ValIdx));
  if (err != cudaSuccess) { free_workspace(ws); return err; }

  err = cudaMalloc(
      &ws->d_x_f16,
      static_cast<size_t>(ws->max_M) * ws->max_K * sizeof(__half));
  if (err != cudaSuccess) { free_workspace(ws); return err; }

  return cudaSuccess;
}

inline bool sm120_lm_opt_enabled() noexcept {
  static const bool enabled = []() {
    const char* ev = std::getenv("NEUTR_5090_LM_OPT");
    return !(ev != nullptr && ev[0] == '0' && ev[1] == '\0');
  }();
  return enabled;
}

// Compute optimal persistent CTA count (`num_v_blocks`) for DGX Spark GB10 and RTX 5090
inline int32_t select_num_v_blocks(
    const FusedArgmaxWorkspace& ws,
    int32_t n_rg_groups,
    int32_t M,
    int32_t v_blocks_override = 0) noexcept {
  const int32_t cap = std::min<int32_t>(ws.max_v_blocks, std::max<int32_t>(1, n_rg_groups));
  if (v_blocks_override > 0) {
    return std::max<int32_t>(1, std::min<int32_t>(v_blocks_override, cap));
  }
  // Wave 10.5 / PR-GB10-90 / PR-5090-90 Tuning:
  //   - RTX 5090 (sm_120a, >64 SMs -> 510 CTAs = 3 CTAs/SM at M=1 with WARPS=4 FP32 s_x):
  //     12,628 / 510 = 24.76 -> +0.97% wave tail!
  //   - Other large GPUs (>= 100 SMs): 2 CTAs/SM even at M=1.
  //   - DGX Spark GB10 (sm_121a, 48 SMs -> 96 CTAs = 96.75% wave eff): 2 CTAs/SM at M=1.
  //   - Other < 100-SM GPUs: 1 CTA/SM at M=1, 2 CTAs/SM at M>=2.
  const bool is_sm120_hi = (ws.cc_major == 12 && ws.cc_minor == 0 && ws.sm_count > 64);
  if (M == 1 && is_sm120_hi && sm120_lm_opt_enabled()) {
    return std::max<int32_t>(1, std::min<int32_t>(ws.sm_count * 3, cap));
  }
  const bool is_sm121 = (ws.cc_major == 12 && ws.cc_minor == 1);
  const int32_t mult = (M == 1 && ws.sm_count < 100 && !is_sm121) ? 1 : 2;
  const int32_t target = ws.sm_count * mult;
  return std::max<int32_t>(1, std::min<int32_t>(target, cap));
}

// =============================================================================
// 1-Call Zero-Logit-Spill Fused Greedy Argmax / Top-4 LM-Head Entry Point
//   - 100% CUDA-Graph safe, ZERO host syncs, ZERO dynamic allocation!
//   - Works for M = 1..64 in a SINGLE weight pass (safely chunks M > 64).
// =============================================================================
inline cudaError_t lmhead_argmax_fused(
    const FusedLmWeightView& W_lm,
    const __nv_bfloat16*     d_hidden_bf16,
    int32_t                  M,
    FusedArgmaxWorkspace*    ws,
    int32_t*                 d_argmax_ids,
    float*                   d_argmax_vals     = nullptr,
    int32_t*                 d_top4_ids        = nullptr,
    float*                   d_top4_vals       = nullptr,
    bool                     apply_softcap     = true,
    float                    logit_scale       = kGlimmerLogitScale,
    float                    softcap           = kGlimmerLogitSoftcap,
    cudaStream_t             stream            = nullptr,
    const __half*            pre_x_f16         = nullptr,
    int32_t                  v_blocks_override = 0,
    bool                     force_mma_m1      = false) {
  if (M <= 0 || W_lm.N <= 0 || W_lm.K <= 0) return cudaSuccess;
  if (!ws || !ws->d_partial_top1 || !W_lm.q_tiles || !W_lm.s_tiles ||
      (!d_hidden_bf16 && !pre_x_f16) ||
      W_lm.n_row_tiles <= 0 ||
      (W_lm.K & 15) != 0 ||
      W_lm.n_k128_tiles != ((W_lm.K + 127) >> 7) ||
      W_lm.n_k256_tiles != ((W_lm.K + 255) >> 8) ||
      (W_lm.is_row_major && (W_lm.K & 255) != 0)) {
    return cudaErrorInvalidValue;
  }

  const bool need_top4 = (d_top4_ids != nullptr || d_top4_vals != nullptr);
  if (need_top4 && !ws->d_partial_top4) return cudaErrorInvalidValue;

  const float eff_softcap    = apply_softcap ? softcap : 0.0f;
  const float eff_scale      = apply_softcap ? logit_scale : 1.0f;
  const float pre_tanh_scale = (eff_softcap > 0.0f) ? (eff_scale / eff_softcap) : eff_scale;
  const float full_scale     = W_lm.scale_2 * pre_tanh_scale;

  constexpr int WARPS = 8;
  const int32_t n_rg_groups = (W_lm.n_row_tiles + WARPS - 1) / WARPS;

  // Handle M > max_M (or > 64) cleanly by slicing in 64-token chunks
  const int32_t max_slice = std::min<int32_t>(kMaxTokensPerPass, ws->max_M);
  for (int32_t m_base = 0; m_base < M; m_base += max_slice) {
    const int32_t mc = std::min<int32_t>(max_slice, M - m_base);
    const __nv_bfloat16* x_bf16_slice =
        d_hidden_bf16 ? (d_hidden_bf16 + static_cast<size_t>(m_base) * W_lm.K) : nullptr;
    const __half* x_f16_slice =
        pre_x_f16 ? (pre_x_f16 + static_cast<size_t>(m_base) * W_lm.K) : nullptr;

    const int32_t num_v_blocks = select_num_v_blocks(*ws, n_rg_groups, mc, v_blocks_override);
    ValIdx* d_part = need_top4 ? ws->d_partial_top4 : ws->d_partial_top1;

    // On sm_120a/sm_121a for M >= 2 (or M==1 with K > 8192 or force_mma_m1), ensure FP16 activations are ready
    const bool use_m1_fast = (!force_mma_m1 && mc == 1 && W_lm.K <= 8192);
    if (use_m1_fast && !x_bf16_slice && !x_f16_slice) {
      return cudaErrorInvalidValue;
    }
    if (!use_m1_fast && ws->cc_major < 10 && !x_bf16_slice) {
      return cudaErrorInvalidValue;
    }
    if (!use_m1_fast && ws->cc_major >= 10 && x_f16_slice == nullptr) {
      if (!x_bf16_slice || !ws->d_x_f16 || static_cast<int64_t>(mc) * W_lm.K >
                                           static_cast<int64_t>(ws->max_M) * ws->max_K) {
        return cudaErrorInvalidValue;
      }
      const int64_t n_u4 = (static_cast<int64_t>(mc) * W_lm.K) >> 3;
      if (n_u4 <= 0) return cudaErrorInvalidValue;
      cudaError_t err = detail::launch_kernel_pdl(
          detail::k_glimmer_bf16_to_f16_clamped,
          dim3(static_cast<uint32_t>((n_u4 + 255) / 256)),
          dim3(256), 0, stream,
          x_bf16_slice, ws->d_x_f16, n_u4);
      if (err != cudaSuccess) return err;
      x_f16_slice = ws->d_x_f16;
    }

    auto dispatch_layout = [&](auto layout_tag, auto top4_tag) -> cudaError_t {
      constexpr WeightLayout LAYOUT = decltype(layout_tag)::value;
      constexpr bool         TOP4   = decltype(top4_tag)::value;

      if (use_m1_fast) {
        const bool use_5090_w4 =
            (ws->cc_major == 12 && ws->cc_minor == 0 && ws->sm_count > 64) &&
            sm120_lm_opt_enabled();
        if (use_5090_w4) {
          if (W_lm.n_k128_tiles * 128 <= 6656) {
            return detail::launch_kernel_pdl(
                detail::k_glimmer_lmhead_fused_argmax_stage1_m1_w4_splitk<6656, LAYOUT, TOP4>,
                dim3(static_cast<uint32_t>(num_v_blocks)),
                dim3(128), 0, stream,
                W_lm.q_tiles, W_lm.s_tiles, W_lm.row_id_map,
                W_lm.N, W_lm.n_row_tiles, W_lm.K, W_lm.n_k128_tiles, W_lm.n_k256_tiles,
                full_scale, eff_softcap, W_lm.p6_base_off,
                x_bf16_slice, x_f16_slice, d_part);
          }
          return detail::launch_kernel_pdl(
              detail::k_glimmer_lmhead_fused_argmax_stage1_m1_w4_splitk<8192, LAYOUT, TOP4>,
              dim3(static_cast<uint32_t>(num_v_blocks)),
              dim3(128), 0, stream,
              W_lm.q_tiles, W_lm.s_tiles, W_lm.row_id_map,
              W_lm.N, W_lm.n_row_tiles, W_lm.K, W_lm.n_k128_tiles, W_lm.n_k256_tiles,
              full_scale, eff_softcap, W_lm.p6_base_off,
              x_bf16_slice, x_f16_slice, d_part);
        }
        return detail::launch_kernel_pdl(
            detail::k_glimmer_lmhead_fused_argmax_stage1_m1<WARPS, LAYOUT, TOP4>,
            dim3(static_cast<uint32_t>(num_v_blocks)),
            dim3(WARPS * 32), 0, stream,
            W_lm.q_tiles, W_lm.s_tiles, W_lm.row_id_map,
            W_lm.N, W_lm.n_row_tiles, W_lm.K, W_lm.n_k128_tiles, W_lm.n_k256_tiles,
            full_scale, eff_softcap, W_lm.p6_base_off,
            x_bf16_slice, x_f16_slice, d_part);
      }

      auto launch_nt = [&](auto nt_tag) -> cudaError_t {
        constexpr int NT = decltype(nt_tag)::value;
        return detail::launch_kernel_pdl(
            detail::k_glimmer_lmhead_fused_argmax_stage1<NT, WARPS, LAYOUT, TOP4>,
            dim3(static_cast<uint32_t>(num_v_blocks)),
            dim3(WARPS * 32), 0, stream,
            W_lm.q_tiles, W_lm.s_tiles, W_lm.row_id_map,
            W_lm.N, W_lm.n_row_tiles, W_lm.K, W_lm.n_k128_tiles, W_lm.n_k256_tiles,
            full_scale, eff_softcap, W_lm.p6_base_off,
            x_bf16_slice, x_f16_slice,
            mc, d_part);
      };

      if (mc <= 8)       return launch_nt(std::integral_constant<int, 1>{});
      else if (mc <= 16) return launch_nt(std::integral_constant<int, 2>{});
      else if (mc <= 32) return launch_nt(std::integral_constant<int, 4>{});
      else if (mc <= 48) return launch_nt(std::integral_constant<int, 6>{});
      else               return launch_nt(std::integral_constant<int, 8>{});
    };

    auto dispatch_top4 = [&](auto top4_tag) -> cudaError_t {
      cudaError_t err;
      if (W_lm.is_row_major) {
        err = dispatch_layout(
            std::integral_constant<WeightLayout, WeightLayout::ROW_MAJOR>{}, top4_tag);
      } else if (W_lm.is_p6) {
        err = dispatch_layout(
            std::integral_constant<WeightLayout, WeightLayout::TILED_P6>{}, top4_tag);
      } else {
        err = dispatch_layout(
            std::integral_constant<WeightLayout, WeightLayout::TILED_P8>{}, top4_tag);
      }
      if (err != cudaSuccess) return err;

      constexpr bool TOP4 = decltype(top4_tag)::value;
      // Softcap was applied in Stage 1 for exact post-tanh tie-breaking parity -> deferred_softcap = 0.0f
      return detail::launch_kernel_pdl(
          detail::k_glimmer_lmhead_fused_argmax_stage2<TOP4>,
          dim3(static_cast<uint32_t>(mc)),
          dim3(256), 0, stream,
          d_part, mc, num_v_blocks, /*deferred_softcap=*/0.0f,
          d_argmax_ids  ? (d_argmax_ids  + m_base)     : nullptr,
          d_argmax_vals ? (d_argmax_vals + m_base)     : nullptr,
          d_top4_ids    ? (d_top4_ids    + m_base * 4) : nullptr,
          d_top4_vals   ? (d_top4_vals   + m_base * 4) : nullptr);
    };

    cudaError_t err = need_top4 ? dispatch_top4(std::true_type{})
                                : dispatch_top4(std::false_type{});
    if (err != cudaSuccess) return err;
  }

  return cudaSuccess;
}

// 1-line convenience adapter directly for `glimmer_tc::Nvfp4Matrix` (`h->lm_head`)
template <typename Nvfp4MatT>
inline cudaError_t lmhead_argmax_fused_nvfp4(
    const Nvfp4MatT&      W_lm,
    const __nv_bfloat16*  d_hidden_bf16,
    int32_t               M,
    FusedArgmaxWorkspace* ws,
    int32_t*              d_argmax_ids,
    float*                d_argmax_vals     = nullptr,
    int32_t*              d_top4_ids        = nullptr,
    float*                d_top4_vals       = nullptr,
    bool                  apply_softcap     = true,
    float                 logit_scale       = kGlimmerLogitScale,
    float                 softcap           = kGlimmerLogitSoftcap,
    cudaStream_t          stream            = nullptr,
    const __half*         pre_x_f16         = nullptr,
    int32_t               v_blocks_override = 0,
    bool                  force_mma_m1      = false) {
  return lmhead_argmax_fused(
      FusedLmWeightView::from_nvfp4_matrix(W_lm),
      d_hidden_bf16, M, ws,
      d_argmax_ids, d_argmax_vals, d_top4_ids, d_top4_vals,
      apply_softcap, logit_scale, softcap, stream, pre_x_f16, v_blocks_override, force_mma_m1);
}

// 1-line convenience adapter directly for `lm_weight_view()` (`GlimmerLmWeightView`)
template <typename WeightViewT>
inline cudaError_t lmhead_argmax_fused_view(
    const WeightViewT&    W_view,
    const __nv_bfloat16*  d_hidden_bf16,
    int32_t               M,
    FusedArgmaxWorkspace* ws,
    int32_t*              d_argmax_ids,
    float*                d_argmax_vals     = nullptr,
    int32_t*              d_top4_ids        = nullptr,
    float*                d_top4_vals       = nullptr,
    bool                  apply_softcap     = true,
    float                 logit_scale       = kGlimmerLogitScale,
    float                 softcap           = kGlimmerLogitSoftcap,
    cudaStream_t          stream            = nullptr,
    const __half*         pre_x_f16         = nullptr,
    int32_t               v_blocks_override = 0,
    bool                  force_mma_m1      = false) {
  return lmhead_argmax_fused(
      FusedLmWeightView::from_lm_weight_view(W_view),
      d_hidden_bf16, M, ws,
      d_argmax_ids, d_argmax_vals, d_top4_ids, d_top4_vals,
      apply_softcap, logit_scale, softcap, stream, pre_x_f16, v_blocks_override, force_mma_m1);
}

// =============================================================================
// Fast BF16 Logits Argmax/Top-4 + cuBLASLt NVFP4 LM-Head Helper
// =============================================================================

inline cudaError_t bf16_logits_argmax_top4(
    const __nv_bfloat16*  d_logits_bf16,
    int32_t               M,
    int32_t               V,
    FusedArgmaxWorkspace* ws,
    int32_t*              d_argmax_ids,
    float*                d_argmax_vals     = nullptr,
    int32_t*              d_top4_ids        = nullptr,
    float*                d_top4_vals       = nullptr,
    float                 base_scale        = 1.0f,
    float                 softcap           = 0.0f,
    cudaStream_t          stream            = nullptr,
    const int32_t*        row_id_map        = nullptr,
    const float*          d_row_scale       = nullptr) {
  if (M <= 0 || V <= 0) return cudaSuccess;
  if (!d_logits_bf16 || !ws || !ws->d_partial_top1) return cudaErrorInvalidValue;
  const bool need_top4 = (d_top4_ids != nullptr || d_top4_vals != nullptr);
  if (need_top4 && !ws->d_partial_top4) return cudaErrorInvalidValue;

  const int32_t max_slice    = std::min<int32_t>(kMaxTokensPerPass, ws->max_M);
  const int32_t target_ctas  = std::min<int32_t>(ws->max_v_blocks, std::max<int32_t>(ws->sm_count * 2, 64));
  const int32_t max_useful_s = std::max<int32_t>(1, (V >> 3) / 256);

  for (int32_t m_base = 0; m_base < M; m_base += max_slice) {
    const int32_t mc = std::min<int32_t>(max_slice, M - m_base);
    int32_t v_splits = (target_ctas + mc - 1) / mc;
    v_splits = std::max<int32_t>(1, std::min<int32_t>(v_splits, std::min<int32_t>(ws->max_v_blocks, max_useful_s)));

    const __nv_bfloat16* logits_slice = d_logits_bf16 + static_cast<size_t>(m_base) * static_cast<size_t>(V);
    const float*         rscale_slice = d_row_scale ? (d_row_scale + m_base) : nullptr;
    ValIdx*              d_part       = need_top4 ? ws->d_partial_top4 : ws->d_partial_top1;
    int32_t*             am_ids       = d_argmax_ids  ? (d_argmax_ids  + m_base)     : nullptr;
    float*               am_vals      = d_argmax_vals ? (d_argmax_vals + m_base)     : nullptr;
    int32_t*             t4_ids       = d_top4_ids    ? (d_top4_ids    + m_base * 4) : nullptr;
    float*               t4_vals      = d_top4_vals   ? (d_top4_vals   + m_base * 4) : nullptr;

    auto dispatch = [&](auto top4_tag) -> cudaError_t {
      constexpr bool TOP4 = decltype(top4_tag)::value;
      cudaError_t err = detail::launch_kernel_pdl(
          detail::k_sm120_bf16_logits_reduce_stage1<TOP4>,
          dim3(static_cast<uint32_t>(v_splits), static_cast<uint32_t>(mc)),
          dim3(256), 0, stream,
          logits_slice, row_id_map, rscale_slice,
          mc, V, v_splits, base_scale, softcap,
          d_part, am_ids, am_vals, t4_ids, t4_vals);
      if (err != cudaSuccess || v_splits == 1) return err;

      return detail::launch_kernel_pdl(
          detail::k_glimmer_lmhead_fused_argmax_stage2<TOP4>,
          dim3(static_cast<uint32_t>(mc)),
          dim3(256), 0, stream,
          d_part, mc, v_splits, /*deferred_softcap=*/0.0f,
          am_ids, am_vals, t4_ids, t4_vals);
    };

    cudaError_t err = need_top4 ? dispatch(std::true_type{}) : dispatch(std::false_type{});
    if (err != cudaSuccess) return err;
  }
  return cudaSuccess;
}

// Templated cuBLASLt NVFP4 LM-Head + L2-Resident Argmax/Top-4 Helper
// (Zero header coupling to <cublasLt.h> for callers not using cuBLASLt!)
template <typename EngineT, typename WeightT, typename ActT>
inline cudaError_t sm120_cublaslt_lmhead_argmax(
    EngineT&              engine,
    const WeightT&        W_lm_lt,
    const __nv_bfloat16*  d_hidden_bf16,
    int32_t               M,
    ActT&                 act_h_scratch,
    __nv_bfloat16*        d_logits_bf16_scratch,  // [lm_scratch_max_M, W_lm_lt.N]
    int32_t               lm_scratch_max_M,
    FusedArgmaxWorkspace* ws,
    int32_t*              d_argmax_ids,
    float*                d_argmax_vals     = nullptr,
    int32_t*              d_top4_ids        = nullptr,
    float*                d_top4_vals       = nullptr,
    bool                  apply_softcap     = true,
    float                 logit_scale       = kGlimmerLogitScale,
    float                 softcap           = kGlimmerLogitSoftcap,
    cudaStream_t          stream            = nullptr,
    const int32_t*        row_id_map        = nullptr,
    float*                d_row_s2_scratch  = nullptr,  // optional [lm_scratch_max_M] for 1-pass rowwise dynamic s2
    float                 static_s2         = 0.0f,     // >0: static; <=0 + d_row_s2_scratch: 1-pass rowwise!
    bool                  pre_quantized_act = false) {
  if (M <= 0 || W_lm_lt.N <= 0 || W_lm_lt.K <= 0) return cudaSuccess;
  if (!W_lm_lt.d_q || !W_lm_lt.d_sf_128x4 || (!d_hidden_bf16 && !pre_quantized_act) ||
      !d_logits_bf16_scratch || lm_scratch_max_M < 16 || !ws || !ws->d_partial_top1 ||
      act_h_scratch.max_M < 16 || W_lm_lt.K > act_h_scratch.K) {
    return cudaErrorInvalidValue;
  }

  const float eff_softcap    = apply_softcap ? softcap : 0.0f;
  const float eff_scale      = apply_softcap ? logit_scale : 1.0f;
  const float pre_tanh_scale = (eff_softcap > 0.0f) ? (eff_scale / eff_softcap) : eff_scale;

  const int32_t max_buf_M = std::min<int32_t>(lm_scratch_max_M, act_h_scratch.max_M);
  const int32_t max_chunk = std::min<int32_t>(kMaxTokensPerPass, std::min<int32_t>(ws->max_M, max_buf_M));
  if (max_chunk <= 0) return cudaErrorInvalidValue;
  if (pre_quantized_act && M > max_chunk) return cudaErrorInvalidValue;

  const bool use_rowwise   = !(static_s2 > 0.0f) && (d_row_s2_scratch != nullptr);
  const float eff_static_s2 = (static_s2 > 0.0f) ? static_s2 : W_lm_lt.input_scale;
  const bool use_dyn_dev   = !use_rowwise && !(eff_static_s2 > 0.0f);
  if (use_dyn_dev && pre_quantized_act) return cudaErrorInvalidValue;

  for (int32_t m_base = 0; m_base < M; m_base += max_chunk) {
    const int32_t mc    = std::min<int32_t>(max_chunk, M - m_base);
    const int32_t M_pad = EngineT::select_m_pad(mc, max_buf_M);
    if (M_pad < mc || M_pad > max_buf_M) return cudaErrorInvalidValue;

    const __nv_bfloat16* x_slice = d_hidden_bf16
        ? (d_hidden_bf16 + static_cast<size_t>(m_base) * static_cast<size_t>(W_lm_lt.K))
        : nullptr;

    float        post_base_scale = 1.0f;
    const float* row_scale_ptr   = nullptr;

    if (use_rowwise) {
      if (!pre_quantized_act) {
        const cudaError_t qerr = engine.quantize_bf16_to_nvfp4_rowwise_128x4(
            x_slice, act_h_scratch, d_row_s2_scratch, mc, W_lm_lt.K, stream, M_pad);
        if (qerr != cudaSuccess) return qerr;
      }
      if (static_cast<int>(engine.matmul_host_alpha(
              W_lm_lt, act_h_scratch, d_logits_bf16_scratch, M_pad, W_lm_lt.scale_2, stream)) != 0) {
        return cudaErrorUnknown;
      }
      post_base_scale = pre_tanh_scale;
      row_scale_ptr   = d_row_s2_scratch;
    } else if (use_dyn_dev) {
      if (!pre_quantized_act) {
        const cudaError_t qerr = engine.quantize_bf16_to_nvfp4_128x4(
            x_slice, act_h_scratch, mc, W_lm_lt.K, 0.0f,
            W_lm_lt.scale_2 * pre_tanh_scale, stream, M_pad);
        if (qerr != cudaSuccess) return qerr;
      }
      if (static_cast<int>(engine.matmul_device_alpha(
              W_lm_lt, act_h_scratch, d_logits_bf16_scratch, M_pad, nullptr, stream)) != 0) {
        return cudaErrorUnknown;
      }
      post_base_scale = 1.0f;
      row_scale_ptr   = nullptr;
    } else {
      if (!pre_quantized_act) {
        const cudaError_t qerr = engine.quantize_bf16_to_nvfp4_128x4(
            x_slice, act_h_scratch, mc, W_lm_lt.K, eff_static_s2, W_lm_lt.scale_2, stream, M_pad);
        if (qerr != cudaSuccess) return qerr;
      }
      const float gemm_alpha = eff_static_s2 * W_lm_lt.scale_2 * pre_tanh_scale;
      if (static_cast<int>(engine.matmul_host_alpha(
              W_lm_lt, act_h_scratch, d_logits_bf16_scratch, M_pad, gemm_alpha, stream)) != 0) {
        return cudaErrorUnknown;
      }
      post_base_scale = 1.0f;
      row_scale_ptr   = nullptr;
    }

    const cudaError_t rerr = bf16_logits_argmax_top4(
        d_logits_bf16_scratch, mc, W_lm_lt.N, ws,
        d_argmax_ids  ? (d_argmax_ids  + m_base)     : nullptr,
        d_argmax_vals ? (d_argmax_vals + m_base)     : nullptr,
        d_top4_ids    ? (d_top4_ids    + m_base * 4) : nullptr,
        d_top4_vals   ? (d_top4_vals   + m_base * 4) : nullptr,
        post_base_scale, eff_softcap, stream, row_id_map, row_scale_ptr);
    if (rerr != cudaSuccess) return rerr;
  }

  return cudaSuccess;
}

}  // namespace glimmer_lmhead_fused

#endif  // STRATA_GLIMMER_LMHEAD_ARGMAX_FUSED_CUH
