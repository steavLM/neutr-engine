// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_glimmer_sm8x_peak.cuh -- Peak Ampere/Ada (sm_86 / sm_89) W4A16 Kernels
//
// Strictly isolated from Blackwell (sm_120a/121a):
//   - All device code bodies are guarded by __CUDA_ARCH__ >= 800 && < 900.
//   - All host dispatchers are called ONLY when !has_pdl_tma.
//
// Key optimizations (0B spills across sm_86 and sm_89):
//   1. M=1 zero-barrier GEMV (lop3 stride-4 + exact bitshift/HW E4M3, BF16 X direct,
//      L1::evict_first/L2::cache_hint weight streaming, opt-in in-CTA deterministic
//      Split-K for O/QKVGate/Down via NEUTR_SM8X_INCTA_SK=1).
//   2. M=1 fused GateUp + SwiGLU (opt-in WARPS=4 in-CTA Split-K with sequential
//      Gate-then-Up per k256 for 0B spills at reg=64; eliminates [1, 39936] DRAM round-trip).
//   3. M=2..32 Tensor Core verify GEMM (ldmatrix.x4 + 1-mul sc*128 + FP16-accum
//      mma.m16n8k16.f16.f16.f16.f16 unlocking 2x TC on GeForce GA102/AD102! +
//      deterministic Split-K + fused GateUp+SwiGLU + fused LM-Head argmax).
//   4. M>32 wide prefill GEMM (128x128x64, WM=8xWN=1 = 1x A dequant / ZERO redundancy,
//      1-mul sc*128, FP16-accum promoted to FP32 per k64, STAGES=2 [44.5 KiB -> 2 CTA/SM!]
//      or STAGES=3 via NEUTR_SM8X_PF_STAGES, plus fused GateUp+SwiGLU epilogue).
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <type_traits>

#include "strata_glimmer_nvfp4_tc.cuh"

namespace glimmer_sm8x {

namespace detail {
inline void prewarm_sm8x_carveout_for_device(int dev);
}  // namespace detail

struct Sm8xWorkspace {
  __half* d_x_f16    = nullptr;
  int64_t cap_f16    = 0;
  float*  d_part_f32 = nullptr;
  int64_t cap_part   = 0;
  int     dev        = -1;

  inline cudaError_t ensure(int64_t need_f16, int64_t need_part) {
    cudaError_t err = cudaSuccess;
    if (dev < 0) cudaGetDevice(&dev);
    detail::prewarm_sm8x_carveout_for_device(dev);
    if (need_f16 > cap_f16) {
      if (d_x_f16) { cudaFree(d_x_f16); d_x_f16 = nullptr; cap_f16 = 0; }
      const int64_t alloc_e = std::max<int64_t>(need_f16, 4096ll * 20480ll);
      err = cudaMalloc(&d_x_f16, static_cast<size_t>(alloc_e) * sizeof(__half));
      if (err != cudaSuccess) return err;
      cap_f16 = alloc_e;
    }
    if (need_part > cap_part) {
      if (d_part_f32) { cudaFree(d_part_f32); d_part_f32 = nullptr; cap_part = 0; }
      const int64_t alloc_p = std::max<int64_t>(need_part, 4ll * 32ll * 20000ll);
      err = cudaMalloc(&d_part_f32, static_cast<size_t>(alloc_p) * sizeof(float));
      if (err != cudaSuccess) return err;
      cap_part = alloc_p;
    }
    return cudaSuccess;
  }

  inline void free_all() {
    if (d_x_f16)    { cudaFree(d_x_f16);    d_x_f16 = nullptr; }
    if (d_part_f32) { cudaFree(d_part_f32); d_part_f32 = nullptr; }
    cap_f16 = 0;
    cap_part = 0;
    dev = -1;
  }
};

// Thread-safe per-device workspace (supports multiple GlimmerHandles cleanly;
// callers never race across streams on the same device during CUDA Graph capture
// when using the graph's device workspace or synchronous single-stream engine).
static inline Sm8xWorkspace& device_ws() {
  static std::mutex s_mu;
  static Sm8xWorkspace s_ws[16];
  int d = 0;
  cudaGetDevice(&d);
  if (d < 0 || d >= 16) d = 0;
  std::lock_guard<std::mutex> lk(s_mu);
  return s_ws[d];
}

namespace detail {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
#define GLIMMER_SM8X_ACTIVE 1
#else
#define GLIMMER_SM8X_ACTIVE 0
#endif

template <int LUT>
__device__ __forceinline__ uint32_t lop3(uint32_t a, uint32_t b, uint32_t c) {
#if GLIMMER_SM8X_ACTIVE
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(d) : "r"(a), "r"(b), "r"(c), "n"(LUT));
  return d;
#else
  (void)a; (void)b; (void)c; return 0u;
#endif
}

__device__ __forceinline__ uint32_t mul_rn_h2(uint32_t a, uint32_t b) {
#if GLIMMER_SM8X_ACTIVE
  uint32_t d;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
#else
  (void)a; (void)b; return 0u;
#endif
}

__device__ __forceinline__ float2 h2_to_f2(uint32_t h2) {
#if GLIMMER_SM8X_ACTIVE
  float lo, hi;
  asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2; cvt.f32.f16 %0, h0; cvt.f32.f16 %1, h1; }"
      : "=f"(lo), "=f"(hi) : "r"(h2));
  return make_float2(lo, hi);
#else
  (void)h2; return make_float2(0.0f, 0.0f);
#endif
}

__device__ __forceinline__ float2 bf2_to_f2_fast(uint32_t b2) {
  return make_float2(__uint_as_float(b2 << 16), __uint_as_float(b2 & 0xFFFF0000u));
}

// 1-mul exact FP4xUE4M3 -> FP16x2 scaled by 2^-7 (0/2032 mismatch, epilogue *= 128.0f)
__device__ __forceinline__ uint32_t ue4m3x2_to_h2_sc128(uint8_t s0, uint8_t s1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  const uint16_t u16 = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(u16));
  return mul_rn_h2(h2, 0x58005800u);  // * 128.0
#elif GLIMMER_SM8X_ACTIVE
  const uint32_t u0 = s0 & 0x7Fu, u1 = s1 & 0x7Fu;
  const uint32_t b0 = (u0 == 0x7Fu) ? 0u : u0;
  const uint32_t b1 = (u1 == 0x7Fu) ? 0u : u1;
  return mul_rn_h2((b0 << 7) | (b1 << 23), 0x78007800u);  // * 2^15 => sc * 2^7
#else
  (void)s0; (void)s1; return 0u;
#endif
}

__device__ __forceinline__ uint32_t e2m1x2_scaled128(uint8_t byte, uint32_t sc128_h2) {
  const uint32_t b32 = static_cast<uint32_t>(byte);
  const uint32_t t   = lop3<0xEA>(b32 << 12, 0x000F0000u, b32 & 0x0Fu);
  const uint32_t raw = lop3<0xEA>(t << 12, 0x80008000u, (t << 9) & 0x0E000E00u);
  return mul_rn_h2(raw, sc128_h2);
}

// Fast exact UE4M3x2 -> float2 * 2^14 (absorbs raw E2M1 2^-14 factor at M=1!)
__device__ __forceinline__ float2 ue4m3x2_to_f2_16384(uint8_t s0, uint8_t s1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  const uint16_t u16 = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(u16));
  const float2 f = h2_to_f2(h2);
  return make_float2(f.x * 16384.0f, f.y * 16384.0f);
#elif GLIMMER_SM8X_ACTIVE
  const uint32_t u0 = s0 & 0x7Fu, u1 = s1 & 0x7Fu;
  const uint32_t b0 = (u0 == 0x7Fu) ? 0u : u0;
  const uint32_t b1 = (u1 == 0x7Fu) ? 0u : u1;
  const float2 f = h2_to_f2((b0 << 7) | (b1 << 23));
  return make_float2(f.x * 4194304.0f, f.y * 4194304.0f);
#else
  (void)s0; (void)s1; return make_float2(0.0f, 0.0f);
#endif
}

// Fast exact UE4M3x2 -> float2 * 2^14 for pre-sanitized scales (0x7F -> 0, bit 7 == 0 at load).
__device__ __forceinline__ float2 ue4m3x2_to_f2_16384_san(uint8_t s0, uint8_t s1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  const uint16_t u16 = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(u16));
  const float2 f = h2_to_f2(h2);
  return make_float2(f.x * 16384.0f, f.y * 16384.0f);
#elif GLIMMER_SM8X_ACTIVE
  const float2 f = h2_to_f2((static_cast<uint32_t>(s0) << 7) | (static_cast<uint32_t>(s1) << 23));
  return make_float2(f.x * 4194304.0f, f.y * 4194304.0f);
#else
  (void)s0; (void)s1; return make_float2(0.0f, 0.0f);
#endif
}

// 2-op pre-sanitized UE4M3x2 -> FP16x2 * 2^7 (zero 0x7F compare/select, zero PRMT).
template <int SC_SH>
__device__ __forceinline__ uint32_t ue4m3x2_to_h2_sc128_san(uint32_t sr0_w, uint32_t sr8_w) {
#if GLIMMER_SM8X_ACTIVE
  const uint32_t s0 = (SC_SH < 7)  ? ((sr0_w << (7 - SC_SH)) & 0x3F80u)
                                   : ((sr0_w >> (SC_SH - 7)) & 0x3F80u);
  const uint32_t s8 = (SC_SH < 23) ? ((sr8_w << (23 - SC_SH)) & 0x3F800000u)
                                   : ((sr8_w >> (SC_SH - 23)) & 0x3F800000u);
  return mul_rn_h2(s0 | s8, 0x78007800u);
#else
  (void)sr0_w; (void)sr8_w; return 0u;
#endif
}

__device__ __forceinline__ uint32_t ue4m3x2_to_h2_sc128_san_idx(
    uint32_t sr0_w, uint32_t sr8_w, int idx) {
  switch (idx & 3) {
    case 0:  return ue4m3x2_to_h2_sc128_san<0>(sr0_w, sr8_w);
    case 1:  return ue4m3x2_to_h2_sc128_san<8>(sr0_w, sr8_w);
    case 2:  return ue4m3x2_to_h2_sc128_san<16>(sr0_w, sr8_w);
    default: return ue4m3x2_to_h2_sc128_san<24>(sr0_w, sr8_w);
  }
}

// Zero-shuffle Marlin-stride-4 E2M1 unpack: 15 INT32 ops yielding all 4 raw f16x2 pairs
// (e2m1 * 2^-14) for both k16=0 (h04, h15) and k16=1 (h26, h37). 0 shfl, 0 byte-extract, 0 PRMT.
__device__ __forceinline__ void unpack_e2m1_s4_4h2(
    uint32_t w32, uint32_t& h04, uint32_t& h15, uint32_t& h26, uint32_t& h37) {
#if GLIMMER_SM8X_ACTIVE
  constexpr uint32_t kS = 0x80008000u, kM = 0x0E000E00u;
  const uint32_t t0 = w32 << 9;
  const uint32_t t1 = w32 << 5;
  const uint32_t t2 = w32 << 1;
  const uint32_t t3 = w32 >> 3;
  h04 = lop3<0xEA>(t0 << 3, kS, t0 & kM);
  h15 = lop3<0xEA>(t1 << 3, kS, t1 & kM);
  h26 = lop3<0xEA>(t2 << 3, kS, t2 & kM);
  h37 = lop3<0xEA>(w32,     kS, t3 & kM);
#else
  (void)w32; h04 = h15 = h26 = h37 = 0u;
#endif
}

// Stride-4 M=1 dot8 matching mma.m16n8k16 A-frag layout (cols 2*t4..+1, +8..+9, +16..+17, +24..+25).
__device__ __forceinline__ float dot8_e2m1_s4_mma_bf16(
    uint32_t w32, uint32_t xu0, uint32_t xu1, uint32_t xu2, uint32_t xu3, float s0, float s1) {
#if GLIMMER_SM8X_ACTIVE
  uint32_t h04, h15, h26, h37;
  unpack_e2m1_s4_4h2(w32, h04, h15, h26, h37);
  const float2 f04 = h2_to_f2(h04);
  const float2 f15 = h2_to_f2(h15);
  const float2 f26 = h2_to_f2(h26);
  const float2 f37 = h2_to_f2(h37);
  const float2 x0 = bf2_to_f2_fast(xu0);
  const float2 x1 = bf2_to_f2_fast(xu1);
  const float2 x2 = bf2_to_f2_fast(xu2);
  const float2 x3 = bf2_to_f2_fast(xu3);
  const float d0 = fmaf(f15.y, x1.y, fmaf(f15.x, x1.x, fmaf(f04.y, x0.y, f04.x * x0.x)));
  const float d1 = fmaf(f37.y, x3.y, fmaf(f37.x, x3.x, fmaf(f26.y, x2.y, f26.x * x2.x)));
  return fmaf(d1, s1, d0 * s0);
#else
  (void)w32; (void)xu0; (void)xu1; (void)xu2; (void)xu3; (void)s0; (void)s1; return 0.0f;
#endif
}

__device__ __forceinline__ float dot8_e2m1_s4_mma_f16(
    uint32_t w32, uint32_t xu0, uint32_t xu1, uint32_t xu2, uint32_t xu3, float s0, float s1) {
#if GLIMMER_SM8X_ACTIVE
  uint32_t h04, h15, h26, h37;
  unpack_e2m1_s4_4h2(w32, h04, h15, h26, h37);
  const float2 f04 = h2_to_f2(h04);
  const float2 f15 = h2_to_f2(h15);
  const float2 f26 = h2_to_f2(h26);
  const float2 f37 = h2_to_f2(h37);
  const float2 x0 = h2_to_f2(xu0);
  const float2 x1 = h2_to_f2(xu1);
  const float2 x2 = h2_to_f2(xu2);
  const float2 x3 = h2_to_f2(xu3);
  const float d0 = fmaf(f15.y, x1.y, fmaf(f15.x, x1.x, fmaf(f04.y, x0.y, f04.x * x0.x)));
  const float d1 = fmaf(f37.y, x3.y, fmaf(f37.x, x3.x, fmaf(f26.y, x2.y, f26.x * x2.x)));
  return fmaf(d1, s1, d0 * s0);
#else
  (void)w32; (void)xu0; (void)xu1; (void)xu2; (void)xu3; (void)s0; (void)s1; return 0.0f;
#endif
}

__device__ __forceinline__ float dot8_e2m1_s4_bf16(uint32_t w32, const uint4 x_u4) {
#if GLIMMER_SM8X_ACTIVE
  constexpr uint32_t kS = 0x80008000u, kM = 0x0E000E00u;
  const uint32_t t0 = w32 << 9, t1 = w32 << 5, t2 = w32 << 1, t3 = w32 >> 3;
  const float2 f04 = h2_to_f2(lop3<0xEA>(t0 << 3, kS, t0 & kM));
  const float2 f15 = h2_to_f2(lop3<0xEA>(t1 << 3, kS, t1 & kM));
  const float2 f26 = h2_to_f2(lop3<0xEA>(t2 << 3, kS, t2 & kM));
  const float2 f37 = h2_to_f2(lop3<0xEA>(w32,     kS, t3 & kM));
  const float2 x0 = bf2_to_f2_fast(x_u4.x);
  const float2 x1 = bf2_to_f2_fast(x_u4.y);
  const float2 x2 = bf2_to_f2_fast(x_u4.z);
  const float2 x3 = bf2_to_f2_fast(x_u4.w);
  float s = f04.x * x0.x;
  s = fmaf(f04.y, x2.x, s);
  s = fmaf(f15.x, x0.y, s);
  s = fmaf(f15.y, x2.y, s);
  s = fmaf(f26.x, x1.x, s);
  s = fmaf(f26.y, x3.x, s);
  s = fmaf(f37.x, x1.y, s);
  s = fmaf(f37.y, x3.y, s);
  return s;
#else
  (void)w32; (void)x_u4; return 0.0f;
#endif
}

__device__ __forceinline__ float dot8_e2m1_s4_f16(uint32_t w32, const uint4 x_u4) {
#if GLIMMER_SM8X_ACTIVE
  constexpr uint32_t kS = 0x80008000u, kM = 0x0E000E00u;
  const uint32_t t0 = w32 << 9, t1 = w32 << 5, t2 = w32 << 1, t3 = w32 >> 3;
  const float2 f04 = h2_to_f2(lop3<0xEA>(t0 << 3, kS, t0 & kM));
  const float2 f15 = h2_to_f2(lop3<0xEA>(t1 << 3, kS, t1 & kM));
  const float2 f26 = h2_to_f2(lop3<0xEA>(t2 << 3, kS, t2 & kM));
  const float2 f37 = h2_to_f2(lop3<0xEA>(w32,     kS, t3 & kM));
  const float2 x0 = h2_to_f2(x_u4.x);
  const float2 x1 = h2_to_f2(x_u4.y);
  const float2 x2 = h2_to_f2(x_u4.z);
  const float2 x3 = h2_to_f2(x_u4.w);
  float s = f04.x * x0.x;
  s = fmaf(f04.y, x2.x, s);
  s = fmaf(f15.x, x0.y, s);
  s = fmaf(f15.y, x2.y, s);
  s = fmaf(f26.x, x1.x, s);
  s = fmaf(f26.y, x3.x, s);
  s = fmaf(f37.x, x1.y, s);
  s = fmaf(f37.y, x3.y, s);
  return s;
#else
  (void)w32; (void)x_u4; return 0.0f;
#endif
}

__device__ __forceinline__ void mma_f16_f16acc(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if GLIMMER_SM8X_ACTIVE
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint4 ld_ef_u4(const void* p) {
#if GLIMMER_SM8X_ACTIVE
  uint4 v;
  // Compile-time L2::evict_first cache hint avoids runtime createpolicy overhead and extra regs on sm_86/sm_89.
  constexpr uint64_t kEf = glimmer_tc::kL2EvictFirstHint;  // 0x12F0000000000000ull
  asm("ld.global.nc.L1::evict_first.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(kEf));
  return v;
#else
  return *reinterpret_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ uint4 load_scale_k256_ldg(
    const uint8_t* __restrict__ s_tiles, int32_t tile_idx, int lane, uint32_t bo4,
    bool is_p6) {
  if (is_p6) {
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(
        s_tiles + static_cast<size_t>(tile_idx) * 192ull);
    const uint32_t sw01 = __ldg(tp + lane);
    const uint32_t sw2  = (lane < 16) ? __ldg(tp + 32 + lane) : 0u;
    const uint32_t w1   = __shfl_down_sync(0xFFFFFFFFu, sw01, 16);
    return (lane < 16) ? glimmer_tc::detail::nvfp4_p6_unpack16(sw01, w1, sw2, bo4)
                       : make_uint4(0u, 0u, 0u, 0u);
  }
  const uint4* tp = reinterpret_cast<const uint4*>(
      s_tiles + static_cast<size_t>(tile_idx) * 256ull);
  return (lane < 16) ? __ldg(tp + lane) : make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ float silu_mul_f32(float g, float u) {
  return (g / (1.0f + __expf(-g))) * u;
}

__global__ __launch_bounds__(256)
void k_bf16_to_f16_clamped_sm8x(
    const __nv_bfloat16* __restrict__ src,
    __half* __restrict__ dst,
    int64_t n_u4) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_u4) return;
  const uint4 v = reinterpret_cast<const uint4*>(src)[idx];
  reinterpret_cast<uint4*>(dst)[idx] = glimmer_tc::detail::bf16x8_to_f16x8_clamped(v);
}

// =============================================================================
// 1. M=1 Zero-Barrier Peak GEMV (optional Split-K, optional LM-Head argmax!)
// =============================================================================
template <int WARPS, bool P6, bool OUT_BF16, bool IS_LM_HEAD, bool X_IS_BF16, bool SPLIT_K, bool STRIDE4 = false>
__global__ __launch_bounds__(WARPS * 32, (WARPS == 1 ? 8 : 4))
void k_sm8x_peak_m1(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    const int32_t* __restrict__ row_id_map,
    int32_t N, int32_t rg_beg, int32_t rg_end, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, float uniform_s2, uint8_t p6_bo,
    const void* __restrict__ x_ptr,
    float pre_tanh_scale, float softcap,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    float* __restrict__ y_part_f32,
    uint64_t* __restrict__ d_argmax_keys,
    float out_scale) {
#if GLIMMER_SM8X_ACTIVE
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rg   = rg_beg + static_cast<int>(blockIdx.x) * WARPS + wid;
  if (rg >= rg_end || rg * 16 >= N) return;

  const int sk   = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int n_sk = SPLIT_K ? static_cast<int>(gridDim.y) : 1;
  const int k256_beg = (n_k256 * sk) / n_sk;
  const int k256_end = (n_k256 * (sk + 1)) / n_sk;

  const int b16_hi = t4 >> 1;
  const int sh_lo  = b16_hi * 8;
  const int sh_hi  = (b16_hi + 2) * 8;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const uint4* xv4 = reinterpret_cast<const uint4*>(x_ptr);
  const int K8 = K >> 3;

  float acc0 = 0.0f, acc8 = 0.0f;
  for (int k256 = k256_beg; k256 < k256_end; ++k256) {
    const uint4 sfa = load_scale_k256_ldg(s_tiles, rg * n_k256 + k256, lane, bo4, P6);
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int k128 = (k256 << 1) + sub;
      if (k128 >= n_k128) break;
      const int k8 = (k128 << 4) + t4;
      uint4 xa = make_uint4(0u, 0u, 0u, 0u), xb = xa, xc = xa, xd = xa;
      if constexpr (!STRIDE4) {
        xa = (k8 +  0 < K8) ? __ldg(xv4 + k8 +  0) : make_uint4(0u, 0u, 0u, 0u);
        xb = (k8 +  4 < K8) ? __ldg(xv4 + k8 +  4) : make_uint4(0u, 0u, 0u, 0u);
        xc = (k8 +  8 < K8) ? __ldg(xv4 + k8 +  8) : make_uint4(0u, 0u, 0u, 0u);
        xd = (k8 + 12 < K8) ? __ldg(xv4 + k8 + 12) : make_uint4(0u, 0u, 0u, 0u);
      }
      const uint8_t* qp = q_tiles + static_cast<size_t>(rg * n_k128 + k128) * 1024ull +
                          (static_cast<size_t>(lane) << 5);
      const uint4 q0 = ld_ef_u4(qp);
      const uint4 q1 = ld_ef_u4(qp + 16);
      const uint32_t s_r0_0 = __shfl_sync(0xFFFFFFFFu, sub ? sfa.z : sfa.x, grp * 2 + 0);
      const uint32_t s_r8_0 = __shfl_sync(0xFFFFFFFFu, sub ? sfa.z : sfa.x, grp * 2 + 1);
      const uint32_t s_r0_1 = __shfl_sync(0xFFFFFFFFu, sub ? sfa.w : sfa.y, grp * 2 + 0);
      const uint32_t s_r8_1 = __shfl_sync(0xFFFFFFFFu, sub ? sfa.w : sfa.y, grp * 2 + 1);
      if constexpr (STRIDE4) {
        const uint32_t* xp32 = reinterpret_cast<const uint32_t*>(x_ptr);
        const int K2 = K >> 1;
        const int bp = (k128 << 6) + t4;
        auto ldx = [&](int off) -> uint32_t { return (bp + off < K2) ? __ldg(xp32 + bp + off) : 0u; };
        const float2 sa0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0),       static_cast<uint8_t>(s_r8_0));
        const float2 sa1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0 >> 8),  static_cast<uint8_t>(s_r8_0 >> 8));
        const float2 sb0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0 >> 16), static_cast<uint8_t>(s_r8_0 >> 16));
        const float2 sb1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0 >> 24), static_cast<uint8_t>(s_r8_0 >> 24));
        const float2 sc0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1),       static_cast<uint8_t>(s_r8_1));
        const float2 sc1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1 >> 8),  static_cast<uint8_t>(s_r8_1 >> 8));
        const float2 sd0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1 >> 16), static_cast<uint8_t>(s_r8_1 >> 16));
        const float2 sd1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1 >> 24), static_cast<uint8_t>(s_r8_1 >> 24));
        if constexpr (X_IS_BF16) {
          { const uint32_t x0=ldx(0),  x1=ldx(4),  x2=ldx(8),  x3=ldx(12); acc0 += dot8_e2m1_s4_mma_bf16(q0.x,x0,x1,x2,x3,sa0.x,sa1.x); acc8 += dot8_e2m1_s4_mma_bf16(q0.y,x0,x1,x2,x3,sa0.y,sa1.y); }
          { const uint32_t x0=ldx(16), x1=ldx(20), x2=ldx(24), x3=ldx(28); acc0 += dot8_e2m1_s4_mma_bf16(q0.z,x0,x1,x2,x3,sb0.x,sb1.x); acc8 += dot8_e2m1_s4_mma_bf16(q0.w,x0,x1,x2,x3,sb0.y,sb1.y); }
          { const uint32_t x0=ldx(32), x1=ldx(36), x2=ldx(40), x3=ldx(44); acc0 += dot8_e2m1_s4_mma_bf16(q1.x,x0,x1,x2,x3,sc0.x,sc1.x); acc8 += dot8_e2m1_s4_mma_bf16(q1.y,x0,x1,x2,x3,sc0.y,sc1.y); }
          { const uint32_t x0=ldx(48), x1=ldx(52), x2=ldx(56), x3=ldx(60); acc0 += dot8_e2m1_s4_mma_bf16(q1.z,x0,x1,x2,x3,sd0.x,sd1.x); acc8 += dot8_e2m1_s4_mma_bf16(q1.w,x0,x1,x2,x3,sd0.y,sd1.y); }
        } else {
          { const uint32_t x0=ldx(0),  x1=ldx(4),  x2=ldx(8),  x3=ldx(12); acc0 += dot8_e2m1_s4_mma_f16(q0.x,x0,x1,x2,x3,sa0.x,sa1.x); acc8 += dot8_e2m1_s4_mma_f16(q0.y,x0,x1,x2,x3,sa0.y,sa1.y); }
          { const uint32_t x0=ldx(16), x1=ldx(20), x2=ldx(24), x3=ldx(28); acc0 += dot8_e2m1_s4_mma_f16(q0.z,x0,x1,x2,x3,sb0.x,sb1.x); acc8 += dot8_e2m1_s4_mma_f16(q0.w,x0,x1,x2,x3,sb0.y,sb1.y); }
          { const uint32_t x0=ldx(32), x1=ldx(36), x2=ldx(40), x3=ldx(44); acc0 += dot8_e2m1_s4_mma_f16(q1.x,x0,x1,x2,x3,sc0.x,sc1.x); acc8 += dot8_e2m1_s4_mma_f16(q1.y,x0,x1,x2,x3,sc0.y,sc1.y); }
          { const uint32_t x0=ldx(48), x1=ldx(52), x2=ldx(56), x3=ldx(60); acc0 += dot8_e2m1_s4_mma_f16(q1.z,x0,x1,x2,x3,sd0.x,sd1.x); acc8 += dot8_e2m1_s4_mma_f16(q1.w,x0,x1,x2,x3,sd0.y,sd1.y); }
        }
      } else {
        const float2 sa = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0_0 >> sh_lo), static_cast<uint8_t>(s_r8_0 >> sh_lo));
        const float2 sb = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0_0 >> sh_hi), static_cast<uint8_t>(s_r8_0 >> sh_hi));
        const float2 sc = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0_1 >> sh_lo), static_cast<uint8_t>(s_r8_1 >> sh_lo));
        const float2 sd = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0_1 >> sh_hi), static_cast<uint8_t>(s_r8_1 >> sh_hi));
        if constexpr (X_IS_BF16) {
          acc0 = fmaf(dot8_e2m1_s4_bf16(q0.x, xa), sa.x, acc0);
          acc8 = fmaf(dot8_e2m1_s4_bf16(q0.y, xa), sa.y, acc8);
          acc0 = fmaf(dot8_e2m1_s4_bf16(q0.z, xb), sb.x, acc0);
          acc8 = fmaf(dot8_e2m1_s4_bf16(q0.w, xb), sb.y, acc8);
          acc0 = fmaf(dot8_e2m1_s4_bf16(q1.x, xc), sc.x, acc0);
          acc8 = fmaf(dot8_e2m1_s4_bf16(q1.y, xc), sc.y, acc8);
          acc0 = fmaf(dot8_e2m1_s4_bf16(q1.z, xd), sd.x, acc0);
          acc8 = fmaf(dot8_e2m1_s4_bf16(q1.w, xd), sd.y, acc8);
        } else {
          acc0 = fmaf(dot8_e2m1_s4_f16(q0.x, xa), sa.x, acc0);
          acc8 = fmaf(dot8_e2m1_s4_f16(q0.y, xa), sa.y, acc8);
          acc0 = fmaf(dot8_e2m1_s4_f16(q0.z, xb), sb.x, acc0);
          acc8 = fmaf(dot8_e2m1_s4_f16(q0.w, xb), sb.y, acc8);
          acc0 = fmaf(dot8_e2m1_s4_f16(q1.x, xc), sc.x, acc0);
          acc8 = fmaf(dot8_e2m1_s4_f16(q1.y, xc), sc.y, acc8);
          acc0 = fmaf(dot8_e2m1_s4_f16(q1.z, xd), sd.x, acc0);
          acc8 = fmaf(dot8_e2m1_s4_f16(q1.w, xd), sd.y, acc8);
        }
      }
    }
  }
  acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
  acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
  acc8 += __shfl_xor_sync(0xFFFFFFFFu, acc8, 1);
  acc8 += __shfl_xor_sync(0xFFFFFFFFu, acc8, 2);

  if constexpr (SPLIT_K) {
    if (t4 == 0) {
      const int r0 = rg * 16 + grp;
      const int r8 = r0 + 8;
      if (r0 < N) y_part_f32[static_cast<size_t>(sk) * N + r0] = acc0;
      if (r8 < N) y_part_f32[static_cast<size_t>(sk) * N + r8] = acc8;
    }
  } else if constexpr (!IS_LM_HEAD) {
    if (t4 == 0) {
      const int r0 = rg * 16 + grp;
      const int r8 = r0 + 8;
      if (r0 < N) {
        const float v0 = acc0 * (seg_s2.get(r0) * out_scale);
        if constexpr (OUT_BF16) { if (y_bf16) y_bf16[r0] = __float2bfloat16_rn(v0); }
        if (y_f32) y_f32[r0] = v0;
      }
      if (r8 < N) {
        const float v8 = acc8 * (seg_s2.get(r8) * out_scale);
        if constexpr (OUT_BF16) { if (y_bf16) y_bf16[r8] = __float2bfloat16_rn(v8); }
        if (y_f32) y_f32[r8] = v8;
      }
    }
  } else {
    uint64_t best = 0ull;
    if (t4 == 0) {
      const float full_lm_scale = uniform_s2 * pre_tanh_scale;
      const int r0 = rg * 16 + grp;
      const int r8 = r0 + 8;
      if (r0 < N) {
        const float l0 = glimmer_tc::detail::apply_softcap(acc0 * full_lm_scale, softcap);
        if (y_f32) y_f32[r0] = l0;
        if (d_argmax_keys) {
          const uint32_t gid = static_cast<uint32_t>(row_id_map ? __ldg(row_id_map + r0) : r0);
          const uint64_t k = glimmer_tc::detail::mk_argmax_key(l0, gid);
          if (k > best) best = k;
        }
      }
      if (r8 < N) {
        const float l8 = glimmer_tc::detail::apply_softcap(acc8 * full_lm_scale, softcap);
        if (y_f32) y_f32[r8] = l8;
        if (d_argmax_keys) {
          const uint32_t gid = static_cast<uint32_t>(row_id_map ? __ldg(row_id_map + r8) : r8);
          const uint64_t k = glimmer_tc::detail::mk_argmax_key(l8, gid);
          if (k > best) best = k;
        }
      }
    }
    if (d_argmax_keys) {
      best = glimmer_tc::detail::warp_reduce_max_u64(best);
      if (lane == 0 && best > 0ull && best > __ldg(d_argmax_keys)) {
        atomicMax(reinterpret_cast<unsigned long long*>(d_argmax_keys),
                  static_cast<unsigned long long>(best));
      }
    }
  }
#else
  (void)q_tiles; (void)s_tiles; (void)row_id_map; (void)N; (void)rg_beg; (void)rg_end;
  (void)K; (void)n_k128; (void)n_k256; (void)seg_s2; (void)uniform_s2; (void)p6_bo;
  (void)x_ptr; (void)pre_tanh_scale; (void)softcap; (void)y_bf16; (void)y_f32;
  (void)y_part_f32; (void)d_argmax_keys; (void)out_scale;
#endif
}

template <int SK, bool OUT_BF16>
__global__ __launch_bounds__(256)
void k_sm8x_red_sk(
    const float* __restrict__ part,
    glimmer_tc::SegmentScale2Desc s2,
    int32_t M, int32_t N, float scale_mul,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32) {
  const int64_t total = static_cast<int64_t>(M) * N;
  const int64_t idx   = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int col = static_cast<int>(idx % N);
  float sum = 0.0f;
  #pragma unroll
  for (int k = 0; k < SK; ++k) {
    sum += part[static_cast<size_t>(k) * total + idx];
  }
  const float out = sum * (s2.get(col) * scale_mul);
  if constexpr (OUT_BF16) { if (y_bf16) y_bf16[idx] = __float2bfloat16_rn(out); }
  if (y_f32) y_f32[idx] = out;
}

template <int SK, bool OUT_BF16>
__global__ __launch_bounds__(128)
void k_sm8x_red_sk_vec4(
    const float* __restrict__ part,
    glimmer_tc::SegmentScale2Desc s2,
    int32_t M, int32_t N, float scale_mul,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32) {
  const int N4   = N >> 2;
  const int col4 = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  const int row  = static_cast<int>(blockIdx.y);
  if (col4 >= N4 || row >= M) return;
  const int64_t tot4 = static_cast<int64_t>(M) * N4;
  const int64_t idx4 = static_cast<int64_t>(row) * N4 + col4;
  const float4* p4   = reinterpret_cast<const float4*>(part);
  float s0 = 0.0f, s1 = 0.0f, s2v = 0.0f, s3 = 0.0f;
  #pragma unroll
  for (int k = 0; k < SK; ++k) {
    const float4 v = p4[static_cast<size_t>(k) * tot4 + idx4];
    s0  += v.x;
    s1  += v.y;
    s2v += v.z;
    s3  += v.w;
  }
  const int col = col4 << 2;
  const float o0 = s0  * (s2.get(col + 0) * scale_mul);
  const float o1 = s1  * (s2.get(col + 1) * scale_mul);
  const float o2 = s2v * (s2.get(col + 2) * scale_mul);
  const float o3 = s3  * (s2.get(col + 3) * scale_mul);
  if constexpr (OUT_BF16) {
    if (y_bf16) {
      uint2 out_u2;
      __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_u2);
      ob[0] = __floats2bfloat162_rn(o0, o1);
      ob[1] = __floats2bfloat162_rn(o2, o3);
      reinterpret_cast<uint2*>(y_bf16)[idx4] = out_u2;
    }
  }
  if (y_f32) {
    reinterpret_cast<float4*>(y_f32)[idx4] = make_float4(o0, o1, o2, o3);
  }
}

template <int SK, bool OUT_BF16>
static inline void launch_red_sk(
    const float* part,
    glimmer_tc::SegmentScale2Desc s2,
    int32_t M, int32_t N, float scale_mul,
    __nv_bfloat16* y_bf16,
    float* y_f32,
    cudaStream_t stream) {
  const bool vec4_ok = ((N & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(part) & 15u) == 0u) &&
                       (!OUT_BF16 || y_bf16 == nullptr || (reinterpret_cast<uintptr_t>(y_bf16) & 7u) == 0u) &&
                       (y_f32 == nullptr || (reinterpret_cast<uintptr_t>(y_f32) & 15u) == 0u);
  if (vec4_ok) {
    const uint32_t n4 = static_cast<uint32_t>(N >> 2);
    k_sm8x_red_sk_vec4<SK, OUT_BF16><<<dim3((n4 + 127u) / 128u, static_cast<uint32_t>(M)), dim3(128), 0, stream>>>(
        part, s2, M, N, scale_mul, y_bf16, y_f32);
  } else {
    const int64_t tot = static_cast<int64_t>(M) * N;
    k_sm8x_red_sk<SK, OUT_BF16><<<dim3(static_cast<uint32_t>((tot + 255) / 256)), dim3(256), 0, stream>>>(
        part, s2, M, N, scale_mul, y_bf16, y_f32);
  }
}

// =============================================================================
// 1b. M=1 In-CTA Deterministic Split-K GEMV (replaces k_sm8x_red_sk<4>!)
//     - Eliminates 156 kernel launches/tok and 18.3 MB/tok partial round-trips.
//     - 2-stage ld_ef_u4 weight software prefetch overlapped with xa/xb & xc/xd dots.
//     - No s_x SMEM cache: x[6656] (13.3 KiB) hits 128 KiB L1 via __ldg broadcast
//       with zero barrier stall; caching s_x would exceed 100 KiB/SM at 8-10 CTAs/SM
//       (48 KiB default -> 3 CTAs/SM) and cut occupancy on QKVGate/GateUp/Down.
//     - Strictly deterministic fixed-order SMEM reduction across warps 0..WARPS-1.
// =============================================================================
template <int WARPS, bool P6, bool OUT_BF16, bool X_IS_BF16, bool STRIDE4 = false>
__global__ __launch_bounds__(WARPS * 32, (WARPS == 4 ? 8 : 4))
void k_sm8x_peak_m1_incta(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t rg_beg, int32_t rg_end, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const void* __restrict__ x_ptr,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    float out_scale) {
#if GLIMMER_SM8X_ACTIVE
  const int rg = rg_beg + static_cast<int>(blockIdx.x);
  if (rg >= rg_end || rg * 16 >= N) return;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  const int k256_beg = (n_k256 * wid) / WARPS;
  const int k256_end = (n_k256 * (wid + 1)) / WARPS;

  const int b16_hi = t4 >> 1;
  const int sh_lo  = b16_hi * 8;
  const int sh_hi  = (b16_hi + 2) * 8;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const uint4* xv4 = reinterpret_cast<const uint4*>(x_ptr);
  const int K8 = K >> 3;

  const int k128_first = k256_beg << 1;
  const uint8_t* qp = q_tiles + static_cast<size_t>(rg * n_k128 + k128_first) * 1024ull +
                      (static_cast<size_t>(lane) << 5);

  uint4 cur_q0 = make_uint4(0u, 0u, 0u, 0u), cur_q1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 cur_sfa = make_uint4(0u, 0u, 0u, 0u);
  if (k256_beg < k256_end && k128_first < n_k128) {
    cur_sfa = load_scale_k256_ldg(s_tiles, rg * n_k256 + k256_beg, lane, bo4, P6);
    cur_q0  = ld_ef_u4(qp);
    cur_q1  = ld_ef_u4(qp + 16);
  }

  float acc0 = 0.0f, acc8 = 0.0f;
  for (int k256 = k256_beg; k256 < k256_end; ++k256) {
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int k128 = (k256 << 1) + sub;
      if (k128 >= n_k128) break;
      const bool has_next_k128 = (k128 + 1 < n_k128) && (sub == 0 || (k256 + 1 < k256_end));
      qp += 1024;
      uint4 nxt_q0 = make_uint4(0u, 0u, 0u, 0u), nxt_q1 = make_uint4(0u, 0u, 0u, 0u);
      if (has_next_k128) {
        nxt_q0 = ld_ef_u4(qp);
        nxt_q1 = ld_ef_u4(qp + 16);
      }
      const uint32_t s_r0_0 = __shfl_sync(0xFFFFFFFFu, sub ? cur_sfa.z : cur_sfa.x, grp * 2 + 0);
      const uint32_t s_r8_0 = __shfl_sync(0xFFFFFFFFu, sub ? cur_sfa.z : cur_sfa.x, grp * 2 + 1);
      const uint32_t s_r0_1 = __shfl_sync(0xFFFFFFFFu, sub ? cur_sfa.w : cur_sfa.y, grp * 2 + 0);
      const uint32_t s_r8_1 = __shfl_sync(0xFFFFFFFFu, sub ? cur_sfa.w : cur_sfa.y, grp * 2 + 1);
      if (sub == 1 && (k256 + 1 < k256_end)) {
        cur_sfa = load_scale_k256_ldg(s_tiles, rg * n_k256 + k256 + 1, lane, bo4, P6);
      }
      const int k8 = (k128 << 4) + t4;
      if constexpr (STRIDE4) {
        const uint32_t* xp32 = reinterpret_cast<const uint32_t*>(x_ptr);
        const int K2 = K >> 1;
        const int bp = (k128 << 6) + t4;
        auto ldx = [&](int off) -> uint32_t { return (bp + off < K2) ? __ldg(xp32 + bp + off) : 0u; };
        const float2 sa0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0),       static_cast<uint8_t>(s_r8_0));
        const float2 sa1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0 >> 8),  static_cast<uint8_t>(s_r8_0 >> 8));
        const float2 sb0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0 >> 16), static_cast<uint8_t>(s_r8_0 >> 16));
        const float2 sb1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0 >> 24), static_cast<uint8_t>(s_r8_0 >> 24));
        const float2 sc0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1),       static_cast<uint8_t>(s_r8_1));
        const float2 sc1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1 >> 8),  static_cast<uint8_t>(s_r8_1 >> 8));
        const float2 sd0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1 >> 16), static_cast<uint8_t>(s_r8_1 >> 16));
        const float2 sd1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1 >> 24), static_cast<uint8_t>(s_r8_1 >> 24));
        if constexpr (X_IS_BF16) {
          { const uint32_t x0=ldx(0),  x1=ldx(4),  x2=ldx(8),  x3=ldx(12); acc0 += dot8_e2m1_s4_mma_bf16(cur_q0.x,x0,x1,x2,x3,sa0.x,sa1.x); acc8 += dot8_e2m1_s4_mma_bf16(cur_q0.y,x0,x1,x2,x3,sa0.y,sa1.y); }
          { const uint32_t x0=ldx(16), x1=ldx(20), x2=ldx(24), x3=ldx(28); acc0 += dot8_e2m1_s4_mma_bf16(cur_q0.z,x0,x1,x2,x3,sb0.x,sb1.x); acc8 += dot8_e2m1_s4_mma_bf16(cur_q0.w,x0,x1,x2,x3,sb0.y,sb1.y); }
          { const uint32_t x0=ldx(32), x1=ldx(36), x2=ldx(40), x3=ldx(44); acc0 += dot8_e2m1_s4_mma_bf16(cur_q1.x,x0,x1,x2,x3,sc0.x,sc1.x); acc8 += dot8_e2m1_s4_mma_bf16(cur_q1.y,x0,x1,x2,x3,sc0.y,sc1.y); }
          { const uint32_t x0=ldx(48), x1=ldx(52), x2=ldx(56), x3=ldx(60); acc0 += dot8_e2m1_s4_mma_bf16(cur_q1.z,x0,x1,x2,x3,sd0.x,sd1.x); acc8 += dot8_e2m1_s4_mma_bf16(cur_q1.w,x0,x1,x2,x3,sd0.y,sd1.y); }
        } else {
          { const uint32_t x0=ldx(0),  x1=ldx(4),  x2=ldx(8),  x3=ldx(12); acc0 += dot8_e2m1_s4_mma_f16(cur_q0.x,x0,x1,x2,x3,sa0.x,sa1.x); acc8 += dot8_e2m1_s4_mma_f16(cur_q0.y,x0,x1,x2,x3,sa0.y,sa1.y); }
          { const uint32_t x0=ldx(16), x1=ldx(20), x2=ldx(24), x3=ldx(28); acc0 += dot8_e2m1_s4_mma_f16(cur_q0.z,x0,x1,x2,x3,sb0.x,sb1.x); acc8 += dot8_e2m1_s4_mma_f16(cur_q0.w,x0,x1,x2,x3,sb0.y,sb1.y); }
          { const uint32_t x0=ldx(32), x1=ldx(36), x2=ldx(40), x3=ldx(44); acc0 += dot8_e2m1_s4_mma_f16(cur_q1.x,x0,x1,x2,x3,sc0.x,sc1.x); acc8 += dot8_e2m1_s4_mma_f16(cur_q1.y,x0,x1,x2,x3,sc0.y,sc1.y); }
          { const uint32_t x0=ldx(48), x1=ldx(52), x2=ldx(56), x3=ldx(60); acc0 += dot8_e2m1_s4_mma_f16(cur_q1.z,x0,x1,x2,x3,sd0.x,sd1.x); acc8 += dot8_e2m1_s4_mma_f16(cur_q1.w,x0,x1,x2,x3,sd0.y,sd1.y); }
        }
      } else {
        {
          const uint4 xa = (k8 + 0 < K8) ? __ldg(xv4 + k8 + 0) : make_uint4(0u, 0u, 0u, 0u);
          const uint4 xb = (k8 + 4 < K8) ? __ldg(xv4 + k8 + 4) : make_uint4(0u, 0u, 0u, 0u);
          const float2 sa = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0_0 >> sh_lo), static_cast<uint8_t>(s_r8_0 >> sh_lo));
          const float2 sb = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0_0 >> sh_hi), static_cast<uint8_t>(s_r8_0 >> sh_hi));
          if constexpr (X_IS_BF16) {
            acc0 = fmaf(dot8_e2m1_s4_bf16(cur_q0.x, xa), sa.x, acc0);
            acc8 = fmaf(dot8_e2m1_s4_bf16(cur_q0.y, xa), sa.y, acc8);
            acc0 = fmaf(dot8_e2m1_s4_bf16(cur_q0.z, xb), sb.x, acc0);
            acc8 = fmaf(dot8_e2m1_s4_bf16(cur_q0.w, xb), sb.y, acc8);
          } else {
            acc0 = fmaf(dot8_e2m1_s4_f16(cur_q0.x, xa), sa.x, acc0);
            acc8 = fmaf(dot8_e2m1_s4_f16(cur_q0.y, xa), sa.y, acc8);
            acc0 = fmaf(dot8_e2m1_s4_f16(cur_q0.z, xb), sb.x, acc0);
            acc8 = fmaf(dot8_e2m1_s4_f16(cur_q0.w, xb), sb.y, acc8);
          }
        }
        {
          const uint4 xc = (k8 +  8 < K8) ? __ldg(xv4 + k8 +  8) : make_uint4(0u, 0u, 0u, 0u);
          const uint4 xd = (k8 + 12 < K8) ? __ldg(xv4 + k8 + 12) : make_uint4(0u, 0u, 0u, 0u);
          const float2 sc = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0_1 >> sh_lo), static_cast<uint8_t>(s_r8_1 >> sh_lo));
          const float2 sd = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0_1 >> sh_hi), static_cast<uint8_t>(s_r8_1 >> sh_hi));
          if constexpr (X_IS_BF16) {
            acc0 = fmaf(dot8_e2m1_s4_bf16(cur_q1.x, xc), sc.x, acc0);
            acc8 = fmaf(dot8_e2m1_s4_bf16(cur_q1.y, xc), sc.y, acc8);
            acc0 = fmaf(dot8_e2m1_s4_bf16(cur_q1.z, xd), sd.x, acc0);
            acc8 = fmaf(dot8_e2m1_s4_bf16(cur_q1.w, xd), sd.y, acc8);
          } else {
            acc0 = fmaf(dot8_e2m1_s4_f16(cur_q1.x, xc), sc.x, acc0);
            acc8 = fmaf(dot8_e2m1_s4_f16(cur_q1.y, xc), sc.y, acc8);
            acc0 = fmaf(dot8_e2m1_s4_f16(cur_q1.z, xd), sd.x, acc0);
            acc8 = fmaf(dot8_e2m1_s4_f16(cur_q1.w, xd), sd.y, acc8);
          }
        }
      }
      cur_q0 = nxt_q0;
      cur_q1 = nxt_q1;
    }
  }
  acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
  acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
  acc8 += __shfl_xor_sync(0xFFFFFFFFu, acc8, 1);
  acc8 += __shfl_xor_sync(0xFFFFFFFFu, acc8, 2);

  __shared__ float s_red[WARPS][16];
  if (t4 == 0) {
    s_red[wid][grp]     = acc0;
    s_red[wid][grp + 8] = acc8;
  }
  __syncthreads();
  if (wid == 0 && lane < 16) {
    float sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      sum += s_red[w][lane];
    }
    const int row = rg * 16 + lane;
    if (row < N) {
      const float v = sum * (seg_s2.get(row) * out_scale);
      if constexpr (OUT_BF16) { if (y_bf16) y_bf16[row] = __float2bfloat16_rn(v); }
      if (y_f32) y_f32[row] = v;
    }
  }
#else
  (void)q_tiles; (void)s_tiles; (void)N; (void)rg_beg; (void)rg_end;
  (void)K; (void)n_k128; (void)n_k256; (void)seg_s2; (void)p6_bo;
  (void)x_ptr; (void)y_bf16; (void)y_f32; (void)out_scale;
#endif
}

// =============================================================================
// 2. M=1 Fused GateUp + SwiGLU (shares x_bf16 loads, zero [1, 39936] DRAM trip!)
// =============================================================================
template <int WARPS, bool P6, bool STRIDE4 = false>
__global__ __launch_bounds__(WARPS * 32, (WARPS == 1 ? 8 : 4))
void k_sm8x_gateup_swiglu_m1(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t inter_N, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16,
    __nv_bfloat16* __restrict__ h_bf16_out) {
#if GLIMMER_SM8X_ACTIVE
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rg   = static_cast<int>(blockIdx.x) * WARPS + wid;
  const int n_ig = (inter_N + 15) >> 4;
  if (rg >= n_ig) return;
  const int rg_u = rg + n_ig;  // GateUp row tiles: [0..n_ig-1] Gate, [n_ig..2*n_ig-1] Up

  const int b16_hi = t4 >> 1;
  const int sh_lo  = b16_hi * 8;
  const int sh_hi  = (b16_hi + 2) * 8;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const uint4* xv4 = reinterpret_cast<const uint4*>(x_bf16);
  const int K8 = K >> 3;

  float g0 = 0.0f, g8 = 0.0f, u0 = 0.0f, u8 = 0.0f;
  for (int k256 = 0; k256 < n_k256; ++k256) {
    const uint4 sfg = load_scale_k256_ldg(s_tiles, rg   * n_k256 + k256, lane, bo4, P6);
    const uint4 sfu = load_scale_k256_ldg(s_tiles, rg_u * n_k256 + k256, lane, bo4, P6);
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int k128 = (k256 << 1) + sub;
      if (k128 >= n_k128) break;
      const int k8 = (k128 << 4) + t4;
      uint4 xa = make_uint4(0u, 0u, 0u, 0u), xb = xa, xc = xa, xd = xa;
      if constexpr (!STRIDE4) {
        xa = (k8 +  0 < K8) ? __ldg(xv4 + k8 +  0) : make_uint4(0u, 0u, 0u, 0u);
        xb = (k8 +  4 < K8) ? __ldg(xv4 + k8 +  4) : make_uint4(0u, 0u, 0u, 0u);
        xc = (k8 +  8 < K8) ? __ldg(xv4 + k8 +  8) : make_uint4(0u, 0u, 0u, 0u);
        xd = (k8 + 12 < K8) ? __ldg(xv4 + k8 + 12) : make_uint4(0u, 0u, 0u, 0u);
      }

      // Gate
      {
        const uint8_t* qp = q_tiles + static_cast<size_t>(rg * n_k128 + k128) * 1024ull +
                            (static_cast<size_t>(lane) << 5);
        const uint4 q0 = ld_ef_u4(qp);
        const uint4 q1 = ld_ef_u4(qp + 16);
        const uint32_t s_r0_0 = __shfl_sync(0xFFFFFFFFu, sub ? sfg.z : sfg.x, grp * 2 + 0);
        const uint32_t s_r8_0 = __shfl_sync(0xFFFFFFFFu, sub ? sfg.z : sfg.x, grp * 2 + 1);
        const uint32_t s_r0_1 = __shfl_sync(0xFFFFFFFFu, sub ? sfg.w : sfg.y, grp * 2 + 0);
        const uint32_t s_r8_1 = __shfl_sync(0xFFFFFFFFu, sub ? sfg.w : sfg.y, grp * 2 + 1);
        if constexpr (STRIDE4) {
          const uint32_t* xp32 = reinterpret_cast<const uint32_t*>(x_bf16);
          const int K2 = K >> 1;
          const int bp = (k128 << 6) + t4;
          auto ldx = [&](int off) -> uint32_t { return (bp + off < K2) ? __ldg(xp32 + bp + off) : 0u; };
          const float2 sa0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0),       static_cast<uint8_t>(s_r8_0));
          const float2 sa1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0 >> 8),  static_cast<uint8_t>(s_r8_0 >> 8));
          const float2 sb0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0 >> 16), static_cast<uint8_t>(s_r8_0 >> 16));
          const float2 sb1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0 >> 24), static_cast<uint8_t>(s_r8_0 >> 24));
          const float2 sc0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1),       static_cast<uint8_t>(s_r8_1));
          const float2 sc1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1 >> 8),  static_cast<uint8_t>(s_r8_1 >> 8));
          const float2 sd0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1 >> 16), static_cast<uint8_t>(s_r8_1 >> 16));
          const float2 sd1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1 >> 24), static_cast<uint8_t>(s_r8_1 >> 24));
          { const uint32_t x0=ldx(0),  x1=ldx(4),  x2=ldx(8),  x3=ldx(12); g0 += dot8_e2m1_s4_mma_bf16(q0.x,x0,x1,x2,x3,sa0.x,sa1.x); g8 += dot8_e2m1_s4_mma_bf16(q0.y,x0,x1,x2,x3,sa0.y,sa1.y); }
          { const uint32_t x0=ldx(16), x1=ldx(20), x2=ldx(24), x3=ldx(28); g0 += dot8_e2m1_s4_mma_bf16(q0.z,x0,x1,x2,x3,sb0.x,sb1.x); g8 += dot8_e2m1_s4_mma_bf16(q0.w,x0,x1,x2,x3,sb0.y,sb1.y); }
          { const uint32_t x0=ldx(32), x1=ldx(36), x2=ldx(40), x3=ldx(44); g0 += dot8_e2m1_s4_mma_bf16(q1.x,x0,x1,x2,x3,sc0.x,sc1.x); g8 += dot8_e2m1_s4_mma_bf16(q1.y,x0,x1,x2,x3,sc0.y,sc1.y); }
          { const uint32_t x0=ldx(48), x1=ldx(52), x2=ldx(56), x3=ldx(60); g0 += dot8_e2m1_s4_mma_bf16(q1.z,x0,x1,x2,x3,sd0.x,sd1.x); g8 += dot8_e2m1_s4_mma_bf16(q1.w,x0,x1,x2,x3,sd0.y,sd1.y); }
        } else {
          const float2 sa = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0_0 >> sh_lo), static_cast<uint8_t>(s_r8_0 >> sh_lo));
          const float2 sb = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0_0 >> sh_hi), static_cast<uint8_t>(s_r8_0 >> sh_hi));
          const float2 sc = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0_1 >> sh_lo), static_cast<uint8_t>(s_r8_1 >> sh_lo));
          const float2 sd = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0_1 >> sh_hi), static_cast<uint8_t>(s_r8_1 >> sh_hi));
          g0 = fmaf(dot8_e2m1_s4_bf16(q0.x, xa), sa.x, g0);
          g8 = fmaf(dot8_e2m1_s4_bf16(q0.y, xa), sa.y, g8);
          g0 = fmaf(dot8_e2m1_s4_bf16(q0.z, xb), sb.x, g0);
          g8 = fmaf(dot8_e2m1_s4_bf16(q0.w, xb), sb.y, g8);
          g0 = fmaf(dot8_e2m1_s4_bf16(q1.x, xc), sc.x, g0);
          g8 = fmaf(dot8_e2m1_s4_bf16(q1.y, xc), sc.y, g8);
          g0 = fmaf(dot8_e2m1_s4_bf16(q1.z, xd), sd.x, g0);
          g8 = fmaf(dot8_e2m1_s4_bf16(q1.w, xd), sd.y, g8);
        }
      }
      // Up
      {
        const uint8_t* qp = q_tiles + static_cast<size_t>(rg_u * n_k128 + k128) * 1024ull +
                            (static_cast<size_t>(lane) << 5);
        const uint4 q0 = ld_ef_u4(qp);
        const uint4 q1 = ld_ef_u4(qp + 16);
        const uint32_t s_r0_0 = __shfl_sync(0xFFFFFFFFu, sub ? sfu.z : sfu.x, grp * 2 + 0);
        const uint32_t s_r8_0 = __shfl_sync(0xFFFFFFFFu, sub ? sfu.z : sfu.x, grp * 2 + 1);
        const uint32_t s_r0_1 = __shfl_sync(0xFFFFFFFFu, sub ? sfu.w : sfu.y, grp * 2 + 0);
        const uint32_t s_r8_1 = __shfl_sync(0xFFFFFFFFu, sub ? sfu.w : sfu.y, grp * 2 + 1);
        if constexpr (STRIDE4) {
          const uint32_t* xp32 = reinterpret_cast<const uint32_t*>(x_bf16);
          const int K2 = K >> 1;
          const int bp = (k128 << 6) + t4;
          auto ldx = [&](int off) -> uint32_t { return (bp + off < K2) ? __ldg(xp32 + bp + off) : 0u; };
          const float2 sa0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0),       static_cast<uint8_t>(s_r8_0));
          const float2 sa1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0 >> 8),  static_cast<uint8_t>(s_r8_0 >> 8));
          const float2 sb0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0 >> 16), static_cast<uint8_t>(s_r8_0 >> 16));
          const float2 sb1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0 >> 24), static_cast<uint8_t>(s_r8_0 >> 24));
          const float2 sc0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1),       static_cast<uint8_t>(s_r8_1));
          const float2 sc1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1 >> 8),  static_cast<uint8_t>(s_r8_1 >> 8));
          const float2 sd0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1 >> 16), static_cast<uint8_t>(s_r8_1 >> 16));
          const float2 sd1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1 >> 24), static_cast<uint8_t>(s_r8_1 >> 24));
          { const uint32_t x0=ldx(0),  x1=ldx(4),  x2=ldx(8),  x3=ldx(12); u0 += dot8_e2m1_s4_mma_bf16(q0.x,x0,x1,x2,x3,sa0.x,sa1.x); u8 += dot8_e2m1_s4_mma_bf16(q0.y,x0,x1,x2,x3,sa0.y,sa1.y); }
          { const uint32_t x0=ldx(16), x1=ldx(20), x2=ldx(24), x3=ldx(28); u0 += dot8_e2m1_s4_mma_bf16(q0.z,x0,x1,x2,x3,sb0.x,sb1.x); u8 += dot8_e2m1_s4_mma_bf16(q0.w,x0,x1,x2,x3,sb0.y,sb1.y); }
          { const uint32_t x0=ldx(32), x1=ldx(36), x2=ldx(40), x3=ldx(44); u0 += dot8_e2m1_s4_mma_bf16(q1.x,x0,x1,x2,x3,sc0.x,sc1.x); u8 += dot8_e2m1_s4_mma_bf16(q1.y,x0,x1,x2,x3,sc0.y,sc1.y); }
          { const uint32_t x0=ldx(48), x1=ldx(52), x2=ldx(56), x3=ldx(60); u0 += dot8_e2m1_s4_mma_bf16(q1.z,x0,x1,x2,x3,sd0.x,sd1.x); u8 += dot8_e2m1_s4_mma_bf16(q1.w,x0,x1,x2,x3,sd0.y,sd1.y); }
        } else {
          const float2 sa = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0_0 >> sh_lo), static_cast<uint8_t>(s_r8_0 >> sh_lo));
          const float2 sb = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0_0 >> sh_hi), static_cast<uint8_t>(s_r8_0 >> sh_hi));
          const float2 sc = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0_1 >> sh_lo), static_cast<uint8_t>(s_r8_1 >> sh_lo));
          const float2 sd = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0_1 >> sh_hi), static_cast<uint8_t>(s_r8_1 >> sh_hi));
          u0 = fmaf(dot8_e2m1_s4_bf16(q0.x, xa), sa.x, u0);
          u8 = fmaf(dot8_e2m1_s4_bf16(q0.y, xa), sa.y, u8);
          u0 = fmaf(dot8_e2m1_s4_bf16(q0.z, xb), sb.x, u0);
          u8 = fmaf(dot8_e2m1_s4_bf16(q0.w, xb), sb.y, u8);
          u0 = fmaf(dot8_e2m1_s4_bf16(q1.x, xc), sc.x, u0);
          u8 = fmaf(dot8_e2m1_s4_bf16(q1.y, xc), sc.y, u8);
          u0 = fmaf(dot8_e2m1_s4_bf16(q1.z, xd), sd.x, u0);
          u8 = fmaf(dot8_e2m1_s4_bf16(q1.w, xd), sd.y, u8);
        }
      }
    }
  }
  g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, 1); g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, 2);
  g8 += __shfl_xor_sync(0xFFFFFFFFu, g8, 1); g8 += __shfl_xor_sync(0xFFFFFFFFu, g8, 2);
  u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 1); u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 2);
  u8 += __shfl_xor_sync(0xFFFFFFFFu, u8, 1); u8 += __shfl_xor_sync(0xFFFFFFFFu, u8, 2);
  if (t4 == 0) {
    const int r0 = rg * 16 + grp;
    const int r8 = r0 + 8;
    if (r0 < inter_N) {
      h_bf16_out[r0] = __float2bfloat16_rn(silu_mul_f32(g0 * seg_s2.get(r0), u0 * seg_s2.get(inter_N + r0)));
    }
    if (r8 < inter_N) {
      h_bf16_out[r8] = __float2bfloat16_rn(silu_mul_f32(g8 * seg_s2.get(r8), u8 * seg_s2.get(inter_N + r8)));
    }
  }
#else
  (void)q_tiles; (void)s_tiles; (void)inter_N; (void)K; (void)n_k128; (void)n_k256;
  (void)seg_s2; (void)p6_bo; (void)x_bf16; (void)h_bf16_out;
#endif
}

// =============================================================================
// 2b. M=1 In-CTA Split-K Fused GateUp + SwiGLU (WARPS=4 -> 1,248 CTAs!)
//     - Raises warp occupancy 9.75 -> 32 warps/SM on RTX 4090 and 15.2 -> 32 warps/SM
//       on RTX 3090 (8 CTAs/SM at 64 regs/thr).
//     - Sequential Gate-then-Up per k256 removes simultaneous qg/qu, sfg/sfu, and
//       sg/su live overlap (8 fewer loop regs than k_sm8x_peak_m1_incta -> 0B spills
//       at reg=64 on sm_86/sm_89). x[k256] (512 B) stays hot in 128 KiB L1 via __ldg.
//     - Deterministic fixed-order SMEM reduction across warps 0..WARPS-1 (512 B).
// =============================================================================
template <int WARPS, bool P6, bool STRIDE4 = false>
__global__ __launch_bounds__(WARPS * 32, (WARPS == 4 ? 8 : 4))
void k_sm8x_gateup_swiglu_m1_incta(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t inter_N, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __nv_bfloat16* __restrict__ x_bf16,
    __nv_bfloat16* __restrict__ h_bf16_out) {
#if GLIMMER_SM8X_ACTIVE
  const int n_ig = (inter_N + 15) >> 4;
  const int rg   = static_cast<int>(blockIdx.x);
  if (rg >= n_ig) return;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;

  const int k256_beg = (n_k256 * wid) / WARPS;
  const int k256_end = (n_k256 * (wid + 1)) / WARPS;

  const int b16_hi = t4 >> 1;
  const int sh_lo  = b16_hi * 8;
  const int sh_hi  = (b16_hi + 2) * 8;
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const uint4* xv4 = reinterpret_cast<const uint4*>(x_bf16);
  const int K8 = K >> 3;

  float g0 = 0.0f, g8 = 0.0f, u0 = 0.0f, u8 = 0.0f;
  for (int k256 = k256_beg; k256 < k256_end; ++k256) {
    // Gate phase: sf and q0/q1 die before Up begins (zero qg/qu or sfg/sfu live overlap).
    {
      const uint4 sf = load_scale_k256_ldg(s_tiles, rg * n_k256 + k256, lane, bo4, P6);
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int k128 = (k256 << 1) + sub;
        if (k128 >= n_k128) break;
        const uint8_t* qp = q_tiles + static_cast<size_t>(rg * n_k128 + k128) * 1024ull +
                            (static_cast<size_t>(lane) << 5);
        const uint4 q0 = ld_ef_u4(qp);
        const uint4 q1 = ld_ef_u4(qp + 16);
        const int k8 = (k128 << 4) + t4;
        if constexpr (STRIDE4) {
          const uint32_t s_r0_0 = __shfl_sync(0xFFFFFFFFu, sub ? sf.z : sf.x, grp * 2 + 0);
          const uint32_t s_r8_0 = __shfl_sync(0xFFFFFFFFu, sub ? sf.z : sf.x, grp * 2 + 1);
          const uint32_t s_r0_1 = __shfl_sync(0xFFFFFFFFu, sub ? sf.w : sf.y, grp * 2 + 0);
          const uint32_t s_r8_1 = __shfl_sync(0xFFFFFFFFu, sub ? sf.w : sf.y, grp * 2 + 1);
          const uint32_t* xp32 = reinterpret_cast<const uint32_t*>(x_bf16);
          const int K2 = K >> 1;
          const int bp = (k128 << 6) + t4;
          auto ldx = [&](int off) -> uint32_t { return (bp + off < K2) ? __ldg(xp32 + bp + off) : 0u; };
          const float2 sa0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0),       static_cast<uint8_t>(s_r8_0));
          const float2 sa1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0 >> 8),  static_cast<uint8_t>(s_r8_0 >> 8));
          const float2 sb0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0 >> 16), static_cast<uint8_t>(s_r8_0 >> 16));
          const float2 sb1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0 >> 24), static_cast<uint8_t>(s_r8_0 >> 24));
          const float2 sc0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1),       static_cast<uint8_t>(s_r8_1));
          const float2 sc1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1 >> 8),  static_cast<uint8_t>(s_r8_1 >> 8));
          const float2 sd0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1 >> 16), static_cast<uint8_t>(s_r8_1 >> 16));
          const float2 sd1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1 >> 24), static_cast<uint8_t>(s_r8_1 >> 24));
          { const uint32_t x0=ldx(0),  x1=ldx(4),  x2=ldx(8),  x3=ldx(12); g0 += dot8_e2m1_s4_mma_bf16(q0.x,x0,x1,x2,x3,sa0.x,sa1.x); g8 += dot8_e2m1_s4_mma_bf16(q0.y,x0,x1,x2,x3,sa0.y,sa1.y); }
          { const uint32_t x0=ldx(16), x1=ldx(20), x2=ldx(24), x3=ldx(28); g0 += dot8_e2m1_s4_mma_bf16(q0.z,x0,x1,x2,x3,sb0.x,sb1.x); g8 += dot8_e2m1_s4_mma_bf16(q0.w,x0,x1,x2,x3,sb0.y,sb1.y); }
          { const uint32_t x0=ldx(32), x1=ldx(36), x2=ldx(40), x3=ldx(44); g0 += dot8_e2m1_s4_mma_bf16(q1.x,x0,x1,x2,x3,sc0.x,sc1.x); g8 += dot8_e2m1_s4_mma_bf16(q1.y,x0,x1,x2,x3,sc0.y,sc1.y); }
          { const uint32_t x0=ldx(48), x1=ldx(52), x2=ldx(56), x3=ldx(60); g0 += dot8_e2m1_s4_mma_bf16(q1.z,x0,x1,x2,x3,sd0.x,sd1.x); g8 += dot8_e2m1_s4_mma_bf16(q1.w,x0,x1,x2,x3,sd0.y,sd1.y); }
        } else {
          {
            const uint32_t s_r0 = __shfl_sync(0xFFFFFFFFu, sub ? sf.z : sf.x, grp * 2 + 0);
            const uint32_t s_r8 = __shfl_sync(0xFFFFFFFFu, sub ? sf.z : sf.x, grp * 2 + 1);
            const uint4 xa = (k8 + 0 < K8) ? __ldg(xv4 + k8 + 0) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 xb = (k8 + 4 < K8) ? __ldg(xv4 + k8 + 4) : make_uint4(0u, 0u, 0u, 0u);
            const float2 sa = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0 >> sh_lo), static_cast<uint8_t>(s_r8 >> sh_lo));
            const float2 sb = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0 >> sh_hi), static_cast<uint8_t>(s_r8 >> sh_hi));
            g0 = fmaf(dot8_e2m1_s4_bf16(q0.x, xa), sa.x, g0);
            g8 = fmaf(dot8_e2m1_s4_bf16(q0.y, xa), sa.y, g8);
            g0 = fmaf(dot8_e2m1_s4_bf16(q0.z, xb), sb.x, g0);
            g8 = fmaf(dot8_e2m1_s4_bf16(q0.w, xb), sb.y, g8);
          }
          {
            const uint32_t s_r0 = __shfl_sync(0xFFFFFFFFu, sub ? sf.w : sf.y, grp * 2 + 0);
            const uint32_t s_r8 = __shfl_sync(0xFFFFFFFFu, sub ? sf.w : sf.y, grp * 2 + 1);
            const uint4 xc = (k8 +  8 < K8) ? __ldg(xv4 + k8 +  8) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 xd = (k8 + 12 < K8) ? __ldg(xv4 + k8 + 12) : make_uint4(0u, 0u, 0u, 0u);
            const float2 sc = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0 >> sh_lo), static_cast<uint8_t>(s_r8 >> sh_lo));
            const float2 sd = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0 >> sh_hi), static_cast<uint8_t>(s_r8 >> sh_hi));
            g0 = fmaf(dot8_e2m1_s4_bf16(q1.x, xc), sc.x, g0);
            g8 = fmaf(dot8_e2m1_s4_bf16(q1.y, xc), sc.y, g8);
            g0 = fmaf(dot8_e2m1_s4_bf16(q1.z, xd), sd.x, g0);
            g8 = fmaf(dot8_e2m1_s4_bf16(q1.w, xd), sd.y, g8);
          }
        }
      }
    }
    // Up phase: x[k256] (512 B) remains hot in L1 cache via __ldg broadcast.
    {
      const uint4 sf = load_scale_k256_ldg(s_tiles, (rg + n_ig) * n_k256 + k256, lane, bo4, P6);
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int k128 = (k256 << 1) + sub;
        if (k128 >= n_k128) break;
        const uint8_t* qp = q_tiles + static_cast<size_t>((rg + n_ig) * n_k128 + k128) * 1024ull +
                            (static_cast<size_t>(lane) << 5);
        const uint4 q0 = ld_ef_u4(qp);
        const uint4 q1 = ld_ef_u4(qp + 16);
        const int k8 = (k128 << 4) + t4;
        if constexpr (STRIDE4) {
          const uint32_t s_r0_0 = __shfl_sync(0xFFFFFFFFu, sub ? sf.z : sf.x, grp * 2 + 0);
          const uint32_t s_r8_0 = __shfl_sync(0xFFFFFFFFu, sub ? sf.z : sf.x, grp * 2 + 1);
          const uint32_t s_r0_1 = __shfl_sync(0xFFFFFFFFu, sub ? sf.w : sf.y, grp * 2 + 0);
          const uint32_t s_r8_1 = __shfl_sync(0xFFFFFFFFu, sub ? sf.w : sf.y, grp * 2 + 1);
          const uint32_t* xp32 = reinterpret_cast<const uint32_t*>(x_bf16);
          const int K2 = K >> 1;
          const int bp = (k128 << 6) + t4;
          auto ldx = [&](int off) -> uint32_t { return (bp + off < K2) ? __ldg(xp32 + bp + off) : 0u; };
          const float2 sa0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0),       static_cast<uint8_t>(s_r8_0));
          const float2 sa1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0 >> 8),  static_cast<uint8_t>(s_r8_0 >> 8));
          const float2 sb0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0 >> 16), static_cast<uint8_t>(s_r8_0 >> 16));
          const float2 sb1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_0 >> 24), static_cast<uint8_t>(s_r8_0 >> 24));
          const float2 sc0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1),       static_cast<uint8_t>(s_r8_1));
          const float2 sc1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1 >> 8),  static_cast<uint8_t>(s_r8_1 >> 8));
          const float2 sd0 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1 >> 16), static_cast<uint8_t>(s_r8_1 >> 16));
          const float2 sd1 = ue4m3x2_to_f2_16384_san(static_cast<uint8_t>(s_r0_1 >> 24), static_cast<uint8_t>(s_r8_1 >> 24));
          { const uint32_t x0=ldx(0),  x1=ldx(4),  x2=ldx(8),  x3=ldx(12); u0 += dot8_e2m1_s4_mma_bf16(q0.x,x0,x1,x2,x3,sa0.x,sa1.x); u8 += dot8_e2m1_s4_mma_bf16(q0.y,x0,x1,x2,x3,sa0.y,sa1.y); }
          { const uint32_t x0=ldx(16), x1=ldx(20), x2=ldx(24), x3=ldx(28); u0 += dot8_e2m1_s4_mma_bf16(q0.z,x0,x1,x2,x3,sb0.x,sb1.x); u8 += dot8_e2m1_s4_mma_bf16(q0.w,x0,x1,x2,x3,sb0.y,sb1.y); }
          { const uint32_t x0=ldx(32), x1=ldx(36), x2=ldx(40), x3=ldx(44); u0 += dot8_e2m1_s4_mma_bf16(q1.x,x0,x1,x2,x3,sc0.x,sc1.x); u8 += dot8_e2m1_s4_mma_bf16(q1.y,x0,x1,x2,x3,sc0.y,sc1.y); }
          { const uint32_t x0=ldx(48), x1=ldx(52), x2=ldx(56), x3=ldx(60); u0 += dot8_e2m1_s4_mma_bf16(q1.z,x0,x1,x2,x3,sd0.x,sd1.x); u8 += dot8_e2m1_s4_mma_bf16(q1.w,x0,x1,x2,x3,sd0.y,sd1.y); }
        } else {
          {
            const uint32_t s_r0 = __shfl_sync(0xFFFFFFFFu, sub ? sf.z : sf.x, grp * 2 + 0);
            const uint32_t s_r8 = __shfl_sync(0xFFFFFFFFu, sub ? sf.z : sf.x, grp * 2 + 1);
            const uint4 xa = (k8 + 0 < K8) ? __ldg(xv4 + k8 + 0) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 xb = (k8 + 4 < K8) ? __ldg(xv4 + k8 + 4) : make_uint4(0u, 0u, 0u, 0u);
            const float2 sa = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0 >> sh_lo), static_cast<uint8_t>(s_r8 >> sh_lo));
            const float2 sb = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0 >> sh_hi), static_cast<uint8_t>(s_r8 >> sh_hi));
            u0 = fmaf(dot8_e2m1_s4_bf16(q0.x, xa), sa.x, u0);
            u8 = fmaf(dot8_e2m1_s4_bf16(q0.y, xa), sa.y, u8);
            u0 = fmaf(dot8_e2m1_s4_bf16(q0.z, xb), sb.x, u0);
            u8 = fmaf(dot8_e2m1_s4_bf16(q0.w, xb), sb.y, u8);
          }
          {
            const uint32_t s_r0 = __shfl_sync(0xFFFFFFFFu, sub ? sf.w : sf.y, grp * 2 + 0);
            const uint32_t s_r8 = __shfl_sync(0xFFFFFFFFu, sub ? sf.w : sf.y, grp * 2 + 1);
            const uint4 xc = (k8 +  8 < K8) ? __ldg(xv4 + k8 +  8) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 xd = (k8 + 12 < K8) ? __ldg(xv4 + k8 + 12) : make_uint4(0u, 0u, 0u, 0u);
            const float2 sc = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0 >> sh_lo), static_cast<uint8_t>(s_r8 >> sh_lo));
            const float2 sd = ue4m3x2_to_f2_16384(static_cast<uint8_t>(s_r0 >> sh_hi), static_cast<uint8_t>(s_r8 >> sh_hi));
            u0 = fmaf(dot8_e2m1_s4_bf16(q1.x, xc), sc.x, u0);
            u8 = fmaf(dot8_e2m1_s4_bf16(q1.y, xc), sc.y, u8);
            u0 = fmaf(dot8_e2m1_s4_bf16(q1.z, xd), sd.x, u0);
            u8 = fmaf(dot8_e2m1_s4_bf16(q1.w, xd), sd.y, u8);
          }
        }
      }
    }
  }
  g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, 1); g0 += __shfl_xor_sync(0xFFFFFFFFu, g0, 2);
  g8 += __shfl_xor_sync(0xFFFFFFFFu, g8, 1); g8 += __shfl_xor_sync(0xFFFFFFFFu, g8, 2);
  u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 1); u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, 2);
  u8 += __shfl_xor_sync(0xFFFFFFFFu, u8, 1); u8 += __shfl_xor_sync(0xFFFFFFFFu, u8, 2);

  __shared__ float s_g[WARPS][16];
  __shared__ float s_u[WARPS][16];
  if (t4 == 0) {
    s_g[wid][grp]     = g0;
    s_g[wid][grp + 8] = g8;
    s_u[wid][grp]     = u0;
    s_u[wid][grp + 8] = u8;
  }
  __syncthreads();
  if (wid == 0 && lane < 16) {
    float gs = 0.0f, us = 0.0f;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      gs += s_g[w][lane];
      us += s_u[w][lane];
    }
    const int row = rg * 16 + lane;
    if (row < inter_N) {
      h_bf16_out[row] = __float2bfloat16_rn(
          silu_mul_f32(gs * seg_s2.get(row), us * seg_s2.get(inter_N + row)));
    }
  }
#else
  (void)q_tiles; (void)s_tiles; (void)inter_N; (void)K; (void)n_k128; (void)n_k256;
  (void)seg_s2; (void)p6_bo; (void)x_bf16; (void)h_bf16_out;
#endif
}

// =============================================================================
// 3. M=2..32 Peak Tensor Core Verify (ldmatrix.x4 + 1-mul sc*128 + f16-acc!)
// =============================================================================
template <int NT, int WARPS, bool P6, bool OUT_BF16, bool IS_LM_HEAD, bool SPLIT_K, bool STRIDE4 = false>
__global__ __launch_bounds__(WARPS * 32, (NT <= 2 && WARPS <= 4) ? 4 : 3)
void k_sm8x_mb_ldm(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    const int32_t* __restrict__ row_id_map,
    int32_t N, int32_t rg_beg, int32_t rg_end, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, float uniform_s2, uint8_t p6_bo,
    const __half* __restrict__ x_f16, int32_t M,
    float pre_tanh_scale, float softcap,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    float* __restrict__ y_part_f32,
    uint64_t* __restrict__ d_argmax_keys,
    float out_scale) {
#if GLIMMER_SM8X_ACTIVE
  constexpr int M_TILE = NT * 8;
  constexpr int NTHR   = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rg   = rg_beg + static_cast<int>(blockIdx.x) * WARPS + wid;
  const int m0   = SPLIT_K ? (static_cast<int>(blockIdx.z) * M_TILE) : (static_cast<int>(blockIdx.y) * M_TILE);
  if (m0 >= M) return;
  const int rem  = min(M_TILE, M - m0);
  const int sk   = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int n_sk = SPLIT_K ? static_cast<int>(gridDim.y) : 1;
  const int k256_beg = (n_k256 * sk) / n_sk;
  const int k256_end = (n_k256 * (sk + 1)) / n_sk;
  const bool rg_ok = (rg < rg_end && rg * 16 < N);

  struct LmSmem {
    float    out[WARPS][M_TILE][17];
    uint64_t wmax[WARPS][M_TILE];
  };
  union alignas(16) SmemT {
    __half b[2][M_TILE][256];
    float  out[WARPS][M_TILE][17];
    LmSmem lm;
  };
  __shared__ SmemT sm;

  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int K8 = K >> 3;
  const int ldm_sub = lane >> 3, ldm_r = lane & 7;
  const int bm_01 = ((ldm_sub >> 1) << 3) + ldm_r;

  auto load_b = [&](int st, int k256) {
    const int k8_b = k256 << 5;
    for (int idx = tid; idx < M_TILE * 32; idx += NTHR) {
      const int tm = idx >> 5, c = idx & 31, sw = c ^ (tm & 7);
      uint4* dst = reinterpret_cast<uint4*>(sm.b[st][tm]) + sw;
      if (tm < rem && (k8_b + c) < K8) {
        glimmer_tc::detail::cp_async_cg_16(
            dst, reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(m0 + tm) * K) + k8_b + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    glimmer_tc::detail::cp_async_commit();
  };

  float acc[NT][4];
  #pragma unroll
  for (int t = 0; t < NT; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f; }

  // 2-stage prefetch: issue initial sfa and first k128 q0,q1 before first __syncthreads().
  uint4 cur_sfa = make_uint4(0u, 0u, 0u, 0u);
  uint4 cur_q0  = make_uint4(0u, 0u, 0u, 0u);
  uint4 cur_q1  = make_uint4(0u, 0u, 0u, 0u);
  if (k256_beg < k256_end) {
    load_b(0, k256_beg);
    if (rg_ok) {
      cur_sfa = load_scale_k256_ldg(s_tiles, rg * n_k256 + k256_beg, lane, bo4, P6);
      const int k128_0 = k256_beg << 1;
      if (k128_0 < n_k128) {
        const uint8_t* qp0 = q_tiles + static_cast<size_t>(rg * n_k128 + k128_0) * 1024ull +
                             (static_cast<size_t>(lane) << 5);
        cur_q0 = ld_ef_u4(qp0);
        cur_q1 = ld_ef_u4(qp0 + 16);
      }
    }
  }

  const int sh = t4 << 3, base = lane & ~3;
  for (int k256 = k256_beg; k256 < k256_end; ++k256) {
    const int st = (k256 - k256_beg) & 1;
    const bool has_next = (k256 + 1 < k256_end);
    if (has_next) {
      load_b(st ^ 1, k256 + 1);
      glimmer_tc::detail::cp_async_wait<1>();
    } else {
      glimmer_tc::detail::cp_async_wait<0>();
    }
    __syncthreads();

    if (rg_ok) {
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int k128 = (k256 << 1) + sub;
        if (k128 >= n_k128) break;
        const bool has_next_k128 = (k128 + 1 < n_k128) && (sub == 0 || has_next);
        const uint8_t* next_qp = q_tiles + static_cast<size_t>(rg * n_k128 + k128 + 1) * 1024ull +
                                 (static_cast<size_t>(lane) << 5);
        const uint32_t sr0_0 = __shfl_sync(0xFFFFFFFFu, sub ? cur_sfa.z : cur_sfa.x, grp * 2 + 0);
        const uint32_t sr8_0 = __shfl_sync(0xFFFFFFFFu, sub ? cur_sfa.z : cur_sfa.x, grp * 2 + 1);
        const uint32_t sr0_1 = __shfl_sync(0xFFFFFFFFu, sub ? cur_sfa.w : cur_sfa.y, grp * 2 + 0);
        const uint32_t sr8_1 = __shfl_sync(0xFFFFFFFFu, sub ? cur_sfa.w : cur_sfa.y, grp * 2 + 1);
        // cur_sfa is dead after sub==1 shuffles: overlap next k256 sfa load with sub==1 compute.
        if (sub == 1 && has_next) {
          cur_sfa = load_scale_k256_ldg(s_tiles, rg * n_k256 + k256 + 1, lane, bo4, P6);
        }
        uint32_t hacc[NT][2];
        #pragma unroll
        for (int t = 0; t < NT; ++t) { hacc[t][0] = 0u; hacc[t][1] = 0u; }
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          const uint32_t qx = (k32 == 0) ? cur_q0.x : ((k32 == 1) ? cur_q0.z : ((k32 == 2) ? cur_q1.x : cur_q1.z));
          const uint32_t qy = (k32 == 0) ? cur_q0.y : ((k32 == 1) ? cur_q0.w : ((k32 == 2) ? cur_q1.y : cur_q1.w));
          // Overwrite dead cur_q0 / cur_q1 with next k128 prefetch (zero extra live regs).
          if (k32 == 1 && has_next_k128) cur_q0 = ld_ef_u4(next_qp);
          if (k32 == 3 && has_next_k128) cur_q1 = ld_ef_u4(next_qp + 16);
          const uint32_t sr0_w = (k32 < 2) ? sr0_0 : sr0_1;
          const uint32_t sr8_w = (k32 < 2) ? sr8_0 : sr8_1;
          if constexpr (STRIDE4) {
            uint32_t r0_04, r0_15, r0_26, r0_37;
            uint32_t r8_04, r8_15, r8_26, r8_37;
            unpack_e2m1_s4_4h2(qx, r0_04, r0_15, r0_26, r0_37);
            unpack_e2m1_s4_4h2(qy, r8_04, r8_15, r8_26, r8_37);
            #pragma unroll
            for (int k16 = 0; k16 < 2; ++k16) {
              const uint32_t sc08 = ue4m3x2_to_h2_sc128_san_idx(sr0_w, sr8_w, (k32 & 1) * 2 + k16);
              const uint32_t sc0 = (sc08 & 0xFFFFu) | (sc08 << 16);
              const uint32_t sc8 = (sc08 >> 16) | (sc08 & 0xFFFF0000u);
              const uint32_t a0 = mul_rn_h2(k16 ? r0_26 : r0_04, sc0);
              const uint32_t a1 = mul_rn_h2(k16 ? r8_26 : r8_04, sc8);
              const uint32_t a2 = mul_rn_h2(k16 ? r0_37 : r0_15, sc0);
              const uint32_t a3 = mul_rn_h2(k16 ? r8_37 : r8_15, sc8);
              const int col = (sub * 16) + (k32 * 4) + (k16 * 2) + (ldm_sub & 1);
              #pragma unroll
              for (int g = 0; g < NT / 2; ++g) {
                const int bm = bm_01 + g * 16;
                uint32_t b0_0, b1_0, b0_1, b1_1;
                glimmer_tc::detail::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.b[st][bm][(col ^ (bm & 7)) << 3]);
                mma_f16_f16acc(hacc[g * 2 + 0][0], hacc[g * 2 + 0][1], a0, a1, a2, a3, b0_0, b1_0);
                mma_f16_f16acc(hacc[g * 2 + 1][0], hacc[g * 2 + 1][1], a0, a1, a2, a3, b0_1, b1_1);
              }
            }
          } else {
            #pragma unroll
            for (int k16 = 0; k16 < 2; ++k16) {
              const int sc_sh = ((k32 & 1) * 2 + k16) * 8;
              const uint32_t sc08 = ue4m3x2_to_h2_sc128(
                  static_cast<uint8_t>(sr0_w >> sc_sh), static_cast<uint8_t>(sr8_w >> sc_sh));
              const uint32_t sc0 = (sc08 & 0xFFFFu) | (sc08 << 16);
              const uint32_t sc8 = (sc08 >> 16) | (sc08 & 0xFFFF0000u);
              const int p0 = k16 ? 2 : 0;
              const uint32_t a0 = e2m1x2_scaled128(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, qx, base + p0) >> sh), sc0);
              const uint32_t a1 = e2m1x2_scaled128(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, qy, base + p0) >> sh), sc8);
              const uint32_t a2 = e2m1x2_scaled128(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, qx, base + p0 + 1) >> sh), sc0);
              const uint32_t a3 = e2m1x2_scaled128(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, qy, base + p0 + 1) >> sh), sc8);
              const int col = (sub * 16) + (k32 * 4) + (k16 * 2) + (ldm_sub & 1);
              #pragma unroll
              for (int g = 0; g < NT / 2; ++g) {
                const int bm = bm_01 + g * 16;
                uint32_t b0_0, b1_0, b0_1, b1_1;
                glimmer_tc::detail::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.b[st][bm][(col ^ (bm & 7)) << 3]);
                mma_f16_f16acc(hacc[g * 2 + 0][0], hacc[g * 2 + 0][1], a0, a1, a2, a3, b0_0, b1_0);
                mma_f16_f16acc(hacc[g * 2 + 1][0], hacc[g * 2 + 1][1], a0, a1, a2, a3, b0_1, b1_1);
              }
            }
          }
          // Promote per k64 (k32==1 and k32==3) to guard against outlier overflow in FP16 accum
          if ((k32 & 1) == 1) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
              const float2 f0 = h2_to_f2(hacc[t][0]);
              const float2 f1 = h2_to_f2(hacc[t][1]);
              acc[t][0] += f0.x; acc[t][1] += f0.y; acc[t][2] += f1.x; acc[t][3] += f1.y;
              hacc[t][0] = 0u; hacc[t][1] = 0u;
            }
          }
        }
      }
    }
    if (has_next) {
      __syncthreads();
    }
  }

  if constexpr (SPLIT_K) {
    if (!rg_ok) return;
    const int r0 = rg * 16 + grp;
    const int r8 = r0 + 8;
    const size_t sk_off = static_cast<size_t>(sk) * M * N;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tm0 = (t << 3) + (t4 << 1);
      if (tm0     < rem && r0 < N) y_part_f32[sk_off + static_cast<size_t>(m0 + tm0)     * N + r0] = acc[t][0];
      if (tm0 + 1 < rem && r0 < N) y_part_f32[sk_off + static_cast<size_t>(m0 + tm0 + 1) * N + r0] = acc[t][1];
      if (tm0     < rem && r8 < N) y_part_f32[sk_off + static_cast<size_t>(m0 + tm0)     * N + r8] = acc[t][2];
      if (tm0 + 1 < rem && r8 < N) y_part_f32[sk_off + static_cast<size_t>(m0 + tm0 + 1) * N + r8] = acc[t][3];
    }
    return;
  }

  __syncthreads();
  if constexpr (!IS_LM_HEAD) {
    if (!rg_ok) return;
    const int r0 = rg * 16 + grp;
    const int r8 = r0 + 8;
    const float ws0 = 128.0f * ((r0 < N) ? (seg_s2.get(r0) * out_scale) : 0.0f);
    const float ws8 = 128.0f * ((r8 < N) ? (seg_s2.get(r8) * out_scale) : 0.0f);
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      sm.out[wid][tok0 + 0][grp]     = acc[t][0] * ws0;
      sm.out[wid][tok0 + 1][grp]     = acc[t][1] * ws0;
      sm.out[wid][tok0 + 0][grp + 8] = acc[t][2] * ws8;
      sm.out[wid][tok0 + 1][grp + 8] = acc[t][3] * ws8;
    }
    __syncwarp();
    const int r_loc = lane & 15;
    const int col   = rg * 16 + r_loc;
    if (col < N) {
      for (int tok = (lane >> 4); tok < rem; tok += 2) {
        const float v = sm.out[wid][tok][r_loc];
        if constexpr (OUT_BF16) { if (y_bf16) y_bf16[static_cast<size_t>(m0 + tok) * N + col] = __float2bfloat16_rn(v); }
        if (y_f32) y_f32[static_cast<size_t>(m0 + tok) * N + col] = v;
      }
    }
  } else {
    if (rg_ok) {
      const float ws = 128.0f * (uniform_s2 * pre_tanh_scale);
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok0 = (t << 3) + (t4 << 1);
        sm.lm.out[wid][tok0 + 0][grp]     = acc[t][0] * ws;
        sm.lm.out[wid][tok0 + 1][grp]     = acc[t][1] * ws;
        sm.lm.out[wid][tok0 + 0][grp + 8] = acc[t][2] * ws;
        sm.lm.out[wid][tok0 + 1][grp + 8] = acc[t][3] * ws;
      }
      __syncwarp();
      const int col = rg * 16 + lane;
      const bool col_ok = (lane < 16 && col < N);
      const uint32_t gid = col_ok ? static_cast<uint32_t>(row_id_map ? __ldg(row_id_map + col) : col) : 0u;
      for (int tok = 0; tok < rem; ++tok) {
        uint64_t k = 0ull;
        if (col_ok) {
          const float l = glimmer_tc::detail::apply_softcap(sm.lm.out[wid][tok][lane], softcap);
          if (y_f32) y_f32[static_cast<size_t>(m0 + tok) * N + col] = l;
          if (d_argmax_keys) k = glimmer_tc::detail::mk_argmax_key(l, gid);
        }
        if (d_argmax_keys) {
          k = glimmer_tc::detail::warp_reduce_max_u64(k);
          if (lane == 0) sm.lm.wmax[wid][tok] = k;
        }
      }
    } else if (d_argmax_keys && lane == 0) {
      for (int tok = 0; tok < rem; ++tok) {
        sm.lm.wmax[wid][tok] = 0ull;
      }
    }
    if (d_argmax_keys) {
      __syncthreads();
      if (tid < rem) {
        const int tok = tid;
        uint64_t best = sm.lm.wmax[0][tok];
        #pragma unroll
        for (int w = 1; w < WARPS; ++w) {
          const uint64_t wk = sm.lm.wmax[w][tok];
          if (wk > best) best = wk;
        }
        if (best > 0ull && best > __ldg(d_argmax_keys + m0 + tok)) {
          atomicMax(reinterpret_cast<unsigned long long*>(d_argmax_keys + m0 + tok),
                    static_cast<unsigned long long>(best));
        }
      }
    }
  }
#else
  (void)q_tiles; (void)s_tiles; (void)row_id_map; (void)N; (void)rg_beg; (void)rg_end;
  (void)K; (void)n_k128; (void)n_k256; (void)seg_s2; (void)uniform_s2; (void)p6_bo;
  (void)x_f16; (void)M; (void)pre_tanh_scale; (void)softcap; (void)y_bf16; (void)y_f32;
  (void)y_part_f32; (void)d_argmax_keys; (void)out_scale;
#endif
}

// =============================================================================
// 3b. M=2..64 Deterministic In-CTA Split-K=2 TC Verify (zero y_part_f32 traffic,
//     zero k_sm8x_red_sk<2> launches, 0-ULP bit-exact parity with SPLIT_K=2!).
//     Warps 0,1 = sk=0 (k256 in [0, n_k256/2)); Warps 2,3 = sk=1 (k256 in [n_k256/2, n_k256)).
//     Per-stage K128 SMEM: 16 KiB (NT=2 -> 4 CTAs/SM) / 32 KiB (NT=4 -> 3 CTAs/SM).
// =============================================================================
template <int NT, bool P6, bool OUT_BF16, bool STRIDE4>
__global__ __launch_bounds__(128, (NT <= 2 ? 4 : 3))
void k_sm8x_mb_ldm_incta_sk2(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N, int32_t rg_beg, int32_t rg_end, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __half* __restrict__ x_f16, int32_t M,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    float out_scale) {
#if GLIMMER_SM8X_ACTIVE
  constexpr int M_TILE = NT * 8;
  constexpr int NTHR   = 128;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int pair = wid & 1;
  const int sk   = wid >> 1;
  const int rg   = rg_beg + static_cast<int>(blockIdx.x) * 2 + pair;
  const int m0   = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M) return;
  const int rem  = min(M_TILE, M - m0);
  const bool rg_ok = (rg < rg_end && rg * 16 < N);

  const int mid_k256    = n_k256 >> 1;
  const int mid_k128    = min(mid_k256 << 1, n_k128);
  const int cnt0        = mid_k128;
  const int cnt1        = n_k128 - mid_k128;
  const int step_max    = max(cnt0, cnt1);
  const int my_k128_beg = sk ? mid_k128 : 0;
  const int my_cnt      = sk ? cnt1 : cnt0;

  union alignas(16) SmemSk2 {
    __half b[2][2][M_TILE][128];   // [sk][stage][tok][k128]
    float  out[2][2][M_TILE][17];  // [sk][pair][tok][r_loc]
  };
  __shared__ SmemSk2 sm;

  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int K8 = K >> 3;
  const int ldm_sub = lane >> 3, ldm_r = lane & 7;
  const int bm_01 = ((ldm_sub >> 1) << 3) + ldm_r;

  auto load_b_both = [&](int st, int step) {
    constexpr int HALF_U4 = M_TILE * 16;
    for (int idx = tid; idx < 2 * HALF_U4; idx += NTHR) {
      const int lsk   = (idx >= HALF_U4) ? 1 : 0;
      const int rem_i = lsk ? (idx - HALF_U4) : idx;
      const int tm    = rem_i >> 4, c = rem_i & 15, sw = c ^ (tm & 7);
      const int lk128 = lsk ? (mid_k128 + step) : step;
      const int lend  = lsk ? n_k128 : mid_k128;
      uint4* dst = reinterpret_cast<uint4*>(sm.b[lsk][st][tm]) + sw;
      if (tm < rem && lk128 < lend && ((lk128 << 4) + c) < K8) {
        glimmer_tc::detail::cp_async_cg_16(
            dst, reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(m0 + tm) * K) + (lk128 << 4) + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    glimmer_tc::detail::cp_async_commit();
  };

  float acc[NT][4];
  #pragma unroll
  for (int t = 0; t < NT; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f; }

  uint4 cur_sfa = make_uint4(0u, 0u, 0u, 0u);
  uint4 cur_q0  = make_uint4(0u, 0u, 0u, 0u);
  uint4 cur_q1  = make_uint4(0u, 0u, 0u, 0u);
  if (step_max > 0) {
    load_b_both(0, 0);
    if (rg_ok && my_cnt > 0) {
      cur_sfa = load_scale_k256_ldg(s_tiles, rg * n_k256 + (my_k128_beg >> 1), lane, bo4, P6);
      const uint8_t* qp0 = q_tiles + static_cast<size_t>(rg * n_k128 + my_k128_beg) * 1024ull +
                           (static_cast<size_t>(lane) << 5);
      cur_q0 = ld_ef_u4(qp0);
      cur_q1 = ld_ef_u4(qp0 + 16);
    }
  }

  const int sh = t4 << 3, base = lane & ~3;
  for (int step = 0; step < step_max; ++step) {
    const int st = step & 1;
    const bool has_next_step = (step + 1 < step_max);
    if (has_next_step) {
      load_b_both(st ^ 1, step + 1);
      glimmer_tc::detail::cp_async_wait<1>();
    } else {
      glimmer_tc::detail::cp_async_wait<0>();
    }
    __syncthreads();

    if (rg_ok && step < my_cnt) {
      const int k128 = my_k128_beg + step;
      const bool sub = (k128 & 1) != 0;
      const bool has_next_k128 = (step + 1 < my_cnt);
      const uint8_t* next_qp = q_tiles + static_cast<size_t>(rg * n_k128 + k128 + 1) * 1024ull +
                               (static_cast<size_t>(lane) << 5);
      const uint32_t sr0_0 = __shfl_sync(0xFFFFFFFFu, sub ? cur_sfa.z : cur_sfa.x, grp * 2 + 0);
      const uint32_t sr8_0 = __shfl_sync(0xFFFFFFFFu, sub ? cur_sfa.z : cur_sfa.x, grp * 2 + 1);
      const uint32_t sr0_1 = __shfl_sync(0xFFFFFFFFu, sub ? cur_sfa.w : cur_sfa.y, grp * 2 + 0);
      const uint32_t sr8_1 = __shfl_sync(0xFFFFFFFFu, sub ? cur_sfa.w : cur_sfa.y, grp * 2 + 1);
      if (sub && has_next_k128) {
        cur_sfa = load_scale_k256_ldg(s_tiles, rg * n_k256 + ((k128 + 1) >> 1), lane, bo4, P6);
      }
      uint32_t hacc[NT][2];
      #pragma unroll
      for (int t = 0; t < NT; ++t) { hacc[t][0] = 0u; hacc[t][1] = 0u; }
      #pragma unroll
      for (int k32 = 0; k32 < 4; ++k32) {
        const uint32_t qx = (k32 == 0) ? cur_q0.x : ((k32 == 1) ? cur_q0.z : ((k32 == 2) ? cur_q1.x : cur_q1.z));
        const uint32_t qy = (k32 == 0) ? cur_q0.y : ((k32 == 1) ? cur_q0.w : ((k32 == 2) ? cur_q1.y : cur_q1.w));
        if (k32 == 1 && has_next_k128) cur_q0 = ld_ef_u4(next_qp);
        if (k32 == 3 && has_next_k128) cur_q1 = ld_ef_u4(next_qp + 16);
        const uint32_t sr0_w = (k32 < 2) ? sr0_0 : sr0_1;
        const uint32_t sr8_w = (k32 < 2) ? sr8_0 : sr8_1;
        if constexpr (STRIDE4) {
          uint32_t r0_04, r0_15, r0_26, r0_37;
          uint32_t r8_04, r8_15, r8_26, r8_37;
          unpack_e2m1_s4_4h2(qx, r0_04, r0_15, r0_26, r0_37);
          unpack_e2m1_s4_4h2(qy, r8_04, r8_15, r8_26, r8_37);
          #pragma unroll
          for (int k16 = 0; k16 < 2; ++k16) {
            const uint32_t sc08 = ue4m3x2_to_h2_sc128_san_idx(sr0_w, sr8_w, (k32 & 1) * 2 + k16);
            const uint32_t sc0 = (sc08 & 0xFFFFu) | (sc08 << 16);
            const uint32_t sc8 = (sc08 >> 16) | (sc08 & 0xFFFF0000u);
            const uint32_t a0 = mul_rn_h2(k16 ? r0_26 : r0_04, sc0);
            const uint32_t a1 = mul_rn_h2(k16 ? r8_26 : r8_04, sc8);
            const uint32_t a2 = mul_rn_h2(k16 ? r0_37 : r0_15, sc0);
            const uint32_t a3 = mul_rn_h2(k16 ? r8_37 : r8_15, sc8);
            const int col = (k32 * 4) + (k16 * 2) + (ldm_sub & 1);
            #pragma unroll
            for (int g = 0; g < NT / 2; ++g) {
              const int bm = bm_01 + g * 16;
              uint32_t b0_0, b1_0, b0_1, b1_1;
              glimmer_tc::detail::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.b[sk][st][bm][(col ^ (bm & 7)) << 3]);
              mma_f16_f16acc(hacc[g * 2 + 0][0], hacc[g * 2 + 0][1], a0, a1, a2, a3, b0_0, b1_0);
              mma_f16_f16acc(hacc[g * 2 + 1][0], hacc[g * 2 + 1][1], a0, a1, a2, a3, b0_1, b1_1);
            }
          }
        } else {
          #pragma unroll
          for (int k16 = 0; k16 < 2; ++k16) {
            const int sc_sh = ((k32 & 1) * 2 + k16) * 8;
            const uint32_t sc08 = ue4m3x2_to_h2_sc128(
                static_cast<uint8_t>(sr0_w >> sc_sh), static_cast<uint8_t>(sr8_w >> sc_sh));
            const uint32_t sc0 = (sc08 & 0xFFFFu) | (sc08 << 16);
            const uint32_t sc8 = (sc08 >> 16) | (sc08 & 0xFFFF0000u);
            const int p0 = k16 ? 2 : 0;
            const uint32_t a0 = e2m1x2_scaled128(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, qx, base + p0) >> sh), sc0);
            const uint32_t a1 = e2m1x2_scaled128(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, qy, base + p0) >> sh), sc8);
            const uint32_t a2 = e2m1x2_scaled128(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, qx, base + p0 + 1) >> sh), sc0);
            const uint32_t a3 = e2m1x2_scaled128(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, qy, base + p0 + 1) >> sh), sc8);
            const int col = (k32 * 4) + (k16 * 2) + (ldm_sub & 1);
            #pragma unroll
            for (int g = 0; g < NT / 2; ++g) {
              const int bm = bm_01 + g * 16;
              uint32_t b0_0, b1_0, b0_1, b1_1;
              glimmer_tc::detail::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.b[sk][st][bm][(col ^ (bm & 7)) << 3]);
              mma_f16_f16acc(hacc[g * 2 + 0][0], hacc[g * 2 + 0][1], a0, a1, a2, a3, b0_0, b1_0);
              mma_f16_f16acc(hacc[g * 2 + 1][0], hacc[g * 2 + 1][1], a0, a1, a2, a3, b0_1, b1_1);
            }
          }
        }
        if ((k32 & 1) == 1) {
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const float2 f0 = h2_to_f2(hacc[t][0]);
            const float2 f1 = h2_to_f2(hacc[t][1]);
            acc[t][0] += f0.x; acc[t][1] += f0.y; acc[t][2] += f1.x; acc[t][3] += f1.y;
            hacc[t][0] = 0u; hacc[t][1] = 0u;
          }
        }
      }
    }
    if (has_next_step) __syncthreads();
  }

  // Deterministic in-CTA sum matching k_sm8x_red_sk<2> (0-ULP bit-exact!).
  __syncthreads();
  if (rg_ok) {
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      sm.out[sk][pair][tok0 + 0][grp]     = acc[t][0];
      sm.out[sk][pair][tok0 + 1][grp]     = acc[t][1];
      sm.out[sk][pair][tok0 + 0][grp + 8] = acc[t][2];
      sm.out[sk][pair][tok0 + 1][grp + 8] = acc[t][3];
    }
  }
  __syncthreads();
  if (!rg_ok) return;

  const int r_loc = lane & 15;
  const int col   = rg * 16 + r_loc;
  if (col < N) {
    const float sc_mul = seg_s2.get(col) * (128.0f * out_scale);
    for (int tok = (sk * 2) + (lane >> 4); tok < rem; tok += 4) {
      const float sum = sm.out[0][pair][tok][r_loc] + sm.out[1][pair][tok][r_loc];
      const float v   = sum * sc_mul;
      const size_t off = static_cast<size_t>(m0 + tok) * N + col;
      if constexpr (OUT_BF16) { if (y_bf16) y_bf16[off] = __float2bfloat16_rn(v); }
      if (y_f32) y_f32[off] = v;
    }
  }
#else
  (void)q_tiles; (void)s_tiles; (void)N; (void)rg_beg; (void)rg_end;
  (void)K; (void)n_k128; (void)n_k256; (void)seg_s2; (void)p6_bo;
  (void)x_f16; (void)M; (void)y_bf16; (void)y_f32; (void)out_scale;
#endif
}

// M=2..32 Fused GateUp + SwiGLU (shared s_b & ldmatrix.x4, zero [M, 39936] DRAM trip!)
// Legacy single-warp-per-tile path (preserved for sm_89 / kill-switch; Up dequant hoisted out of g loop).
template <int NT, int WARPS, bool P6>
__global__ __launch_bounds__(WARPS * 32, (NT <= 2 && WARPS <= 4) ? 2 : 2)
void k_sm8x_gateup_swiglu_mb_ldm(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t inter_N, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __half* __restrict__ x_f16, int32_t M,
    __nv_bfloat16* __restrict__ h_bf16_out,
    __half* __restrict__ h_f16_out = nullptr) {
#if GLIMMER_SM8X_ACTIVE
  constexpr int M_TILE = NT * 8;
  constexpr int NTHR   = WARPS * 32;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int n_ig = (inter_N + 15) >> 4;
  const int rg   = static_cast<int>(blockIdx.x) * WARPS + wid;
  const int m0   = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M) return;
  const int rem  = min(M_TILE, M - m0);
  const bool rg_ok = (rg < n_ig);
  const int rg_u = rg + n_ig;

  union alignas(16) SmemT {
    __half b[2][M_TILE][256];
    float  out[WARPS][M_TILE][17];
  };
  __shared__ SmemT sm;

  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int K8 = K >> 3;
  const int ldm_sub = lane >> 3, ldm_r = lane & 7;
  const int bm_01 = ((ldm_sub >> 1) << 3) + ldm_r;

  auto load_b = [&](int st, int k256) {
    const int k8_b = k256 << 5;
    for (int idx = tid; idx < M_TILE * 32; idx += NTHR) {
      const int tm = idx >> 5, c = idx & 31, sw = c ^ (tm & 7);
      uint4* dst = reinterpret_cast<uint4*>(sm.b[st][tm]) + sw;
      if (tm < rem && (k8_b + c) < K8) {
        glimmer_tc::detail::cp_async_cg_16(
            dst, reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(m0 + tm) * K) + k8_b + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    glimmer_tc::detail::cp_async_commit();
  };

  float g_acc[NT][4], u_acc[NT][4];
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    g_acc[t][0] = g_acc[t][1] = g_acc[t][2] = g_acc[t][3] = 0.0f;
    u_acc[t][0] = u_acc[t][1] = u_acc[t][2] = u_acc[t][3] = 0.0f;
  }
  if (n_k256 > 0) load_b(0, 0);

  const int sh = t4 << 3, base = lane & ~3;
  for (int k256 = 0; k256 < n_k256; ++k256) {
    const int st = k256 & 1;
    const bool has_next = (k256 + 1 < n_k256);
    if (has_next) {
      load_b(st ^ 1, k256 + 1);
      glimmer_tc::detail::cp_async_wait<1>();
    } else {
      glimmer_tc::detail::cp_async_wait<0>();
    }
    __syncthreads();

    if (rg_ok) {
      const uint4 sfg = load_scale_k256_ldg(s_tiles, rg   * n_k256 + k256, lane, bo4, P6);
      const uint4 sfu = load_scale_k256_ldg(s_tiles, rg_u * n_k256 + k256, lane, bo4, P6);
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int k128 = (k256 << 1) + sub;
        if (k128 >= n_k128) break;
        const uint8_t* qgp = q_tiles + static_cast<size_t>(rg   * n_k128 + k128) * 1024ull + (static_cast<size_t>(lane) << 5);
        const uint8_t* qup = q_tiles + static_cast<size_t>(rg_u * n_k128 + k128) * 1024ull + (static_cast<size_t>(lane) << 5);
        const uint4 qg0 = ld_ef_u4(qgp), qg1 = ld_ef_u4(qgp + 16);
        const uint4 qu0 = ld_ef_u4(qup), qu1 = ld_ef_u4(qup + 16);
        const uint32_t sg0_0 = __shfl_sync(0xFFFFFFFFu, sub ? sfg.z : sfg.x, grp * 2 + 0);
        const uint32_t sg8_0 = __shfl_sync(0xFFFFFFFFu, sub ? sfg.z : sfg.x, grp * 2 + 1);
        const uint32_t sg0_1 = __shfl_sync(0xFFFFFFFFu, sub ? sfg.w : sfg.y, grp * 2 + 0);
        const uint32_t sg8_1 = __shfl_sync(0xFFFFFFFFu, sub ? sfg.w : sfg.y, grp * 2 + 1);
        const uint32_t su0_0 = __shfl_sync(0xFFFFFFFFu, sub ? sfu.z : sfu.x, grp * 2 + 0);
        const uint32_t su8_0 = __shfl_sync(0xFFFFFFFFu, sub ? sfu.z : sfu.x, grp * 2 + 1);
        const uint32_t su0_1 = __shfl_sync(0xFFFFFFFFu, sub ? sfu.w : sfu.y, grp * 2 + 0);
        const uint32_t su8_1 = __shfl_sync(0xFFFFFFFFu, sub ? sfu.w : sfu.y, grp * 2 + 1);

        uint32_t hg[NT][2], hu[NT][2];
        #pragma unroll
        for (int t = 0; t < NT; ++t) { hg[t][0] = hg[t][1] = 0u; hu[t][0] = hu[t][1] = 0u; }
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          const uint32_t qgx = (k32 == 0) ? qg0.x : ((k32 == 1) ? qg0.z : ((k32 == 2) ? qg1.x : qg1.z));
          const uint32_t qgy = (k32 == 0) ? qg0.y : ((k32 == 1) ? qg0.w : ((k32 == 2) ? qg1.y : qg1.w));
          const uint32_t qux = (k32 == 0) ? qu0.x : ((k32 == 1) ? qu0.z : ((k32 == 2) ? qu1.x : qu1.z));
          const uint32_t quy = (k32 == 0) ? qu0.y : ((k32 == 1) ? qu0.w : ((k32 == 2) ? qu1.y : qu1.w));
          const uint32_t sg0_w = (k32 < 2) ? sg0_0 : sg0_1;
          const uint32_t sg8_w = (k32 < 2) ? sg8_0 : sg8_1;
          const uint32_t su0_w = (k32 < 2) ? su0_0 : su0_1;
          const uint32_t su8_w = (k32 < 2) ? su8_0 : su8_1;
          #pragma unroll
          for (int k16 = 0; k16 < 2; ++k16) {
            const int sc_sh = ((k32 & 1) * 2 + k16) * 8;
            const int p0 = k16 ? 2 : 0;
            const int col = (sub * 16) + (k32 * 4) + (k16 * 2) + (ldm_sub & 1);
            const uint32_t scg08 = ue4m3x2_to_h2_sc128(static_cast<uint8_t>(sg0_w >> sc_sh), static_cast<uint8_t>(sg8_w >> sc_sh));
            const uint32_t scg0 = (scg08 & 0xFFFFu) | (scg08 << 16);
            const uint32_t scg8 = (scg08 >> 16) | (scg08 & 0xFFFF0000u);
            const uint32_t ag0 = e2m1x2_scaled128(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, qgx, base + p0) >> sh), scg0);
            const uint32_t ag1 = e2m1x2_scaled128(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, qgy, base + p0) >> sh), scg8);
            const uint32_t ag2 = e2m1x2_scaled128(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, qgx, base + p0 + 1) >> sh), scg0);
            const uint32_t ag3 = e2m1x2_scaled128(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, qgy, base + p0 + 1) >> sh), scg8);
            const uint32_t scu08 = ue4m3x2_to_h2_sc128(static_cast<uint8_t>(su0_w >> sc_sh), static_cast<uint8_t>(su8_w >> sc_sh));
            const uint32_t scu0 = (scu08 & 0xFFFFu) | (scu08 << 16);
            const uint32_t scu8 = (scu08 >> 16) | (scu08 & 0xFFFF0000u);
            const uint32_t au0 = e2m1x2_scaled128(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, qux, base + p0) >> sh), scu0);
            const uint32_t au1 = e2m1x2_scaled128(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, quy, base + p0) >> sh), scu8);
            const uint32_t au2 = e2m1x2_scaled128(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, qux, base + p0 + 1) >> sh), scu0);
            const uint32_t au3 = e2m1x2_scaled128(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, quy, base + p0 + 1) >> sh), scu8);
            #pragma unroll
            for (int g = 0; g < NT / 2; ++g) {
              const int bm = bm_01 + g * 16;
              uint32_t b0_0, b1_0, b0_1, b1_1;
              glimmer_tc::detail::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.b[st][bm][(col ^ (bm & 7)) << 3]);
              mma_f16_f16acc(hg[g * 2 + 0][0], hg[g * 2 + 0][1], ag0, ag1, ag2, ag3, b0_0, b1_0);
              mma_f16_f16acc(hg[g * 2 + 1][0], hg[g * 2 + 1][1], ag0, ag1, ag2, ag3, b0_1, b1_1);
              mma_f16_f16acc(hu[g * 2 + 0][0], hu[g * 2 + 0][1], au0, au1, au2, au3, b0_0, b1_0);
              mma_f16_f16acc(hu[g * 2 + 1][0], hu[g * 2 + 1][1], au0, au1, au2, au3, b0_1, b1_1);
            }
          }
          if ((k32 & 1) == 1) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
              const float2 fg0 = h2_to_f2(hg[t][0]), fg1 = h2_to_f2(hg[t][1]);
              const float2 fu0 = h2_to_f2(hu[t][0]), fu1 = h2_to_f2(hu[t][1]);
              g_acc[t][0] += fg0.x; g_acc[t][1] += fg0.y; g_acc[t][2] += fg1.x; g_acc[t][3] += fg1.y;
              u_acc[t][0] += fu0.x; u_acc[t][1] += fu0.y; u_acc[t][2] += fu1.x; u_acc[t][3] += fu1.y;
              hg[t][0] = hg[t][1] = 0u;
              hu[t][0] = hu[t][1] = 0u;
            }
          }
        }
      }
    }
    if (has_next) {
      __syncthreads();
    }
  }

  __syncthreads();
  if (!rg_ok) return;

  const int r0 = rg * 16 + grp;
  const int r8 = r0 + 8;
  const float wsg0 = (r0 < inter_N) ? (128.0f * seg_s2.get(r0)) : 0.0f;
  const float wsg8 = (r8 < inter_N) ? (128.0f * seg_s2.get(r8)) : 0.0f;
  const float wsu0 = (r0 < inter_N) ? (128.0f * seg_s2.get(inter_N + r0)) : 0.0f;
  const float wsu8 = (r8 < inter_N) ? (128.0f * seg_s2.get(inter_N + r8)) : 0.0f;
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    sm.out[wid][tok0 + 0][grp]     = silu_mul_f32(g_acc[t][0] * wsg0, u_acc[t][0] * wsu0);
    sm.out[wid][tok0 + 1][grp]     = silu_mul_f32(g_acc[t][1] * wsg0, u_acc[t][1] * wsu0);
    sm.out[wid][tok0 + 0][grp + 8] = silu_mul_f32(g_acc[t][2] * wsg8, u_acc[t][2] * wsu8);
    sm.out[wid][tok0 + 1][grp + 8] = silu_mul_f32(g_acc[t][3] * wsg8, u_acc[t][3] * wsu8);
  }
  __syncwarp();
  const int r_loc = lane & 15;
  const int col   = rg * 16 + r_loc;
  if (col < inter_N) {
    for (int tok = (lane >> 4); tok < rem; tok += 2) {
      const size_t out_off = static_cast<size_t>(m0 + tok) * inter_N + col;
      const __nv_bfloat16 bf = __float2bfloat16_rn(sm.out[wid][tok][r_loc]);
      h_bf16_out[out_off] = bf;
      if (h_f16_out != nullptr) {
        const float vf = __bfloat162float(bf);
        h_f16_out[out_off] = __float2half_rn((vf != vf) ? vf : fminf(fmaxf(vf, -65504.0f), 65504.0f));
      }
    }
  }
#else
  (void)q_tiles; (void)s_tiles; (void)inter_N; (void)K; (void)n_k128; (void)n_k256;
  (void)seg_s2; (void)p6_bo; (void)x_f16; (void)M; (void)h_bf16_out; (void)h_f16_out;
#endif
}

// =============================================================================
// 3c. M=2..64 Split Gate/Up Fused GateUp + SwiGLU (wid 0..1 = Gate, wid 2..3 = Up)
//     Halves live accumulators/weights per warp -> 4 CTAs/SM (16 warps/SM) at NT=2,
//     3 CTAs/SM (12 warps/SM) at NT=4 (32 KiB SMEM on 100 KiB sm_86 SM)!
//     SKIP_BF16_WHEN_F16 skips dead 33.2 MB/rd h_bf16_out store when h_f16_out != nullptr
//     while preserving exact f32 -> bf16 -> f32 -> clamp -> f16 rounding!
// =============================================================================
template <int NT, bool P6, bool STRIDE4, bool SKIP_BF16_WHEN_F16>
__global__ __launch_bounds__(128, (NT <= 2 ? 4 : 3))
void k_sm8x_gateup_swiglu_mb_split(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t inter_N, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __half* __restrict__ x_f16, int32_t M,
    __nv_bfloat16* __restrict__ h_bf16_out,
    __half* __restrict__ h_f16_out = nullptr) {
#if GLIMMER_SM8X_ACTIVE
  constexpr int M_TILE = NT * 8;
  constexpr int NTHR   = 128;
  const int tid      = static_cast<int>(threadIdx.x);
  const int wid      = tid >> 5;
  const int lane     = tid & 31;
  const int grp      = lane >> 2;
  const int t4       = lane & 3;
  const int pair     = wid & 1;
  const int is_up    = wid >> 1;  // 0: Gate (wid 0..1), 1: Up (wid 2..3)
  const int n_ig     = (inter_N + 15) >> 4;
  const int rg_local = static_cast<int>(blockIdx.x) * 2 + pair;
  const int rg_mat   = is_up ? (n_ig + rg_local) : rg_local;
  const int m0       = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M) return;
  const int rem      = min(M_TILE, M - m0);
  const bool rg_ok   = (rg_local < n_ig);

  union alignas(16) SmemSplitT {
    __half b[2][M_TILE][256];
    float  out[4][M_TILE][17];  // [wid = (is_up << 1) | pair][tok][r_loc]
  };
  __shared__ SmemSplitT sm;

  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int K8 = K >> 3;
  const int ldm_sub = lane >> 3, ldm_r = lane & 7;
  const int bm_01 = ((ldm_sub >> 1) << 3) + ldm_r;

  auto load_b = [&](int st, int k256) {
    const int k8_b = k256 << 5;
    for (int idx = tid; idx < M_TILE * 32; idx += NTHR) {
      const int tm = idx >> 5, c = idx & 31, sw = c ^ (tm & 7);
      uint4* dst = reinterpret_cast<uint4*>(sm.b[st][tm]) + sw;
      if (tm < rem && (k8_b + c) < K8) {
        glimmer_tc::detail::cp_async_cg_16(
            dst, reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(m0 + tm) * K) + k8_b + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    glimmer_tc::detail::cp_async_commit();
  };

  float acc[NT][4];
  #pragma unroll
  for (int t = 0; t < NT; ++t) { acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f; }

  uint4 cur_sfa = make_uint4(0u, 0u, 0u, 0u);
  uint4 cur_q0  = make_uint4(0u, 0u, 0u, 0u);
  uint4 cur_q1  = make_uint4(0u, 0u, 0u, 0u);
  if (n_k256 > 0) {
    load_b(0, 0);
    if (rg_ok && n_k128 > 0) {
      cur_sfa = load_scale_k256_ldg(s_tiles, rg_mat * n_k256, lane, bo4, P6);
      const uint8_t* qp0 = q_tiles + static_cast<size_t>(rg_mat * n_k128) * 1024ull +
                           (static_cast<size_t>(lane) << 5);
      cur_q0 = ld_ef_u4(qp0);
      cur_q1 = ld_ef_u4(qp0 + 16);
    }
  }

  const int sh = t4 << 3, base = lane & ~3;
  for (int k256 = 0; k256 < n_k256; ++k256) {
    const int st = k256 & 1;
    const bool has_next = (k256 + 1 < n_k256);
    if (has_next) {
      load_b(st ^ 1, k256 + 1);
      glimmer_tc::detail::cp_async_wait<1>();
    } else {
      glimmer_tc::detail::cp_async_wait<0>();
    }
    __syncthreads();

    if (rg_ok) {
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int k128 = (k256 << 1) + sub;
        if (k128 >= n_k128) break;
        const bool has_next_k128 = (k128 + 1 < n_k128) && (sub == 0 || has_next);
        const uint8_t* next_qp = q_tiles + static_cast<size_t>(rg_mat * n_k128 + k128 + 1) * 1024ull +
                                 (static_cast<size_t>(lane) << 5);
        const uint32_t sr0_0 = __shfl_sync(0xFFFFFFFFu, sub ? cur_sfa.z : cur_sfa.x, grp * 2 + 0);
        const uint32_t sr8_0 = __shfl_sync(0xFFFFFFFFu, sub ? cur_sfa.z : cur_sfa.x, grp * 2 + 1);
        const uint32_t sr0_1 = __shfl_sync(0xFFFFFFFFu, sub ? cur_sfa.w : cur_sfa.y, grp * 2 + 0);
        const uint32_t sr8_1 = __shfl_sync(0xFFFFFFFFu, sub ? cur_sfa.w : cur_sfa.y, grp * 2 + 1);
        if (sub == 1 && has_next) {
          cur_sfa = load_scale_k256_ldg(s_tiles, rg_mat * n_k256 + k256 + 1, lane, bo4, P6);
        }
        uint32_t hacc[NT][2];
        #pragma unroll
        for (int t = 0; t < NT; ++t) { hacc[t][0] = 0u; hacc[t][1] = 0u; }
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
          const uint32_t qx = (k32 == 0) ? cur_q0.x : ((k32 == 1) ? cur_q0.z : ((k32 == 2) ? cur_q1.x : cur_q1.z));
          const uint32_t qy = (k32 == 0) ? cur_q0.y : ((k32 == 1) ? cur_q0.w : ((k32 == 2) ? cur_q1.y : cur_q1.w));
          if (k32 == 1 && has_next_k128) cur_q0 = ld_ef_u4(next_qp);
          if (k32 == 3 && has_next_k128) cur_q1 = ld_ef_u4(next_qp + 16);
          const uint32_t sr0_w = (k32 < 2) ? sr0_0 : sr0_1;
          const uint32_t sr8_w = (k32 < 2) ? sr8_0 : sr8_1;
          if constexpr (STRIDE4) {
            uint32_t r0_04, r0_15, r0_26, r0_37;
            uint32_t r8_04, r8_15, r8_26, r8_37;
            unpack_e2m1_s4_4h2(qx, r0_04, r0_15, r0_26, r0_37);
            unpack_e2m1_s4_4h2(qy, r8_04, r8_15, r8_26, r8_37);
            #pragma unroll
            for (int k16 = 0; k16 < 2; ++k16) {
              const uint32_t sc08 = ue4m3x2_to_h2_sc128_san_idx(sr0_w, sr8_w, (k32 & 1) * 2 + k16);
              const uint32_t sc0 = (sc08 & 0xFFFFu) | (sc08 << 16);
              const uint32_t sc8 = (sc08 >> 16) | (sc08 & 0xFFFF0000u);
              const uint32_t a0 = mul_rn_h2(k16 ? r0_26 : r0_04, sc0);
              const uint32_t a1 = mul_rn_h2(k16 ? r8_26 : r8_04, sc8);
              const uint32_t a2 = mul_rn_h2(k16 ? r0_37 : r0_15, sc0);
              const uint32_t a3 = mul_rn_h2(k16 ? r8_37 : r8_15, sc8);
              const int col = (sub * 16) + (k32 * 4) + (k16 * 2) + (ldm_sub & 1);
              #pragma unroll
              for (int g = 0; g < NT / 2; ++g) {
                const int bm = bm_01 + g * 16;
                uint32_t b0_0, b1_0, b0_1, b1_1;
                glimmer_tc::detail::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.b[st][bm][(col ^ (bm & 7)) << 3]);
                mma_f16_f16acc(hacc[g * 2 + 0][0], hacc[g * 2 + 0][1], a0, a1, a2, a3, b0_0, b1_0);
                mma_f16_f16acc(hacc[g * 2 + 1][0], hacc[g * 2 + 1][1], a0, a1, a2, a3, b0_1, b1_1);
              }
            }
          } else {
            #pragma unroll
            for (int k16 = 0; k16 < 2; ++k16) {
              const int sc_sh = ((k32 & 1) * 2 + k16) * 8;
              const uint32_t sc08 = ue4m3x2_to_h2_sc128(
                  static_cast<uint8_t>(sr0_w >> sc_sh), static_cast<uint8_t>(sr8_w >> sc_sh));
              const uint32_t sc0 = (sc08 & 0xFFFFu) | (sc08 << 16);
              const uint32_t sc8 = (sc08 >> 16) | (sc08 & 0xFFFF0000u);
              const int p0 = k16 ? 2 : 0;
              const uint32_t a0 = e2m1x2_scaled128(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, qx, base + p0) >> sh), sc0);
              const uint32_t a1 = e2m1x2_scaled128(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, qy, base + p0) >> sh), sc8);
              const uint32_t a2 = e2m1x2_scaled128(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, qx, base + p0 + 1) >> sh), sc0);
              const uint32_t a3 = e2m1x2_scaled128(static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, qy, base + p0 + 1) >> sh), sc8);
              const int col = (sub * 16) + (k32 * 4) + (k16 * 2) + (ldm_sub & 1);
              #pragma unroll
              for (int g = 0; g < NT / 2; ++g) {
                const int bm = bm_01 + g * 16;
                uint32_t b0_0, b1_0, b0_1, b1_1;
                glimmer_tc::detail::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.b[st][bm][(col ^ (bm & 7)) << 3]);
                mma_f16_f16acc(hacc[g * 2 + 0][0], hacc[g * 2 + 0][1], a0, a1, a2, a3, b0_0, b1_0);
                mma_f16_f16acc(hacc[g * 2 + 1][0], hacc[g * 2 + 1][1], a0, a1, a2, a3, b0_1, b1_1);
              }
            }
          }
          if ((k32 & 1) == 1) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
              const float2 f0 = h2_to_f2(hacc[t][0]);
              const float2 f1 = h2_to_f2(hacc[t][1]);
              acc[t][0] += f0.x; acc[t][1] += f0.y; acc[t][2] += f1.x; acc[t][3] += f1.y;
              hacc[t][0] = 0u; hacc[t][1] = 0u;
            }
          }
        }
      }
    }
    if (has_next) __syncthreads();
  }

  __syncthreads();
  if (rg_ok) {
    const int r0 = rg_local * 16 + grp;
    const int r8 = r0 + 8;
    const int s_off = is_up ? inter_N : 0;
    const float ws0 = (r0 < inter_N) ? (128.0f * seg_s2.get(s_off + r0)) : 0.0f;
    const float ws8 = (r8 < inter_N) ? (128.0f * seg_s2.get(s_off + r8)) : 0.0f;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      sm.out[wid][tok0 + 0][grp]     = acc[t][0] * ws0;
      sm.out[wid][tok0 + 1][grp]     = acc[t][1] * ws0;
      sm.out[wid][tok0 + 0][grp + 8] = acc[t][2] * ws8;
      sm.out[wid][tok0 + 1][grp + 8] = acc[t][3] * ws8;
    }
  }
  __syncthreads();
  if (!rg_ok) return;

  const int r_loc = lane & 15;
  const int col   = rg_local * 16 + r_loc;
  if (col < inter_N) {
    for (int tok = (is_up * 2) + (lane >> 4); tok < rem; tok += 4) {
      const size_t out_off = static_cast<size_t>(m0 + tok) * inter_N + col;
      const float sv = silu_mul_f32(sm.out[pair][tok][r_loc], sm.out[2 + pair][tok][r_loc]);
      const __nv_bfloat16 bf = __float2bfloat16_rn(sv);
      if (h_f16_out != nullptr) {
        const float vf = __bfloat162float(bf);
        h_f16_out[out_off] = __float2half_rn((vf != vf) ? vf : fminf(fmaxf(vf, -65504.0f), 65504.0f));
        if constexpr (!SKIP_BF16_WHEN_F16) {
          h_bf16_out[out_off] = bf;
        }
      } else {
        h_bf16_out[out_off] = bf;
      }
    }
  }
#else
  (void)q_tiles; (void)s_tiles; (void)inter_N; (void)K; (void)n_k128; (void)n_k256;
  (void)seg_s2; (void)p6_bo; (void)x_f16; (void)M; (void)h_bf16_out; (void)h_f16_out;
#endif
}

// =============================================================================
// 4. M>32 Wide Prefill (128x128x64, WM=8xWN=1 = 1x A dequant! f16-acc per k64)
//    STAGES=2 => 44,544 B <= 48 KiB (2 CTAs/SM!) | STAGES=3 => 66,560 B (1 CTA/SM)
//    IS_GATEUP_SWIGLU=true => wid 0..3 own 64 Gate rows, wid 4..7 own 64 Up rows,
//    fused SwiGLU in epilogue -> ZERO [M, 39936] DRAM round-trip!
// =============================================================================
template <bool P6, int STAGES>
struct Sm8xPrefillSmem {
  static constexpr int S_WORDS = P6 ? 48 : 64;
  union {
    struct {
      alignas(16) uint4    aq[STAGES][8][32];
      alignas(16) __half   b[STAGES][128][64];
      alignas(16) uint32_t as_raw[STAGES][8][S_WORDS];
    } ab;
    alignas(16) __nv_bfloat16 ep_bf[128][136];
    alignas(16) float         ep_f[64][132];
  } u;
  float s_ws2[128];
};

template <bool P6, bool OUT_BF16, bool IS_GATEUP_SWIGLU, int STAGES, bool STRIDE4 = false>
__global__ __launch_bounds__(256, (STAGES <= 2 ? 2 : 1))
void k_sm8x_prefill_f16_wg8x1(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t N_out, int32_t K, int32_t n_k128, int32_t n_k256,
    glimmer_tc::SegmentScale2Desc seg_s2, uint8_t p6_bo,
    const __half* __restrict__ x_f16, int32_t M,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    float out_scale,
    __half* __restrict__ y_f16_out = nullptr) {
#if GLIMMER_SM8X_ACTIVE
  // For normal GEMM: N_out = N, n_tile covers 8 row-tiles (128 rows).
  // For fused GateUp: N_out = inter_N, n_tile covers 4 inter row-tiles (64 Gate + 64 Up!).
  const int gy     = static_cast<int>(gridDim.x);
  const int gx     = static_cast<int>(gridDim.y);
  const int linear = static_cast<int>(blockIdx.y) * gy + static_cast<int>(blockIdx.x);
  constexpr int kGroupM = 8;
  const int gb     = kGroupM * gx;
  const int gid    = linear / gb;
  const int m_start = gid * kGroupM;
  const int cur_gm  = min(kGroupM, gy - m_start);
  const int in_g    = linear - gid * gb;
  const int n_tile  = in_g / cur_gm;
  const int m_tile  = m_start + (in_g - n_tile * cur_gm);

  const int m0 = m_tile * 128;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int rem_m = min(128, M - m0);
  if (m0 >= M) return;

  const int n_ig = (N_out + 15) >> 4;
  int r_cta_out_init = IS_GATEUP_SWIGLU ? (n_tile * 64) : (n_tile * 128);
  if (r_cta_out_init >= N_out) return;

  const int my_rg = IS_GATEUP_SWIGLU
      ? ((wid < 4) ? (n_tile * 4 + wid) : (n_ig + n_tile * 4 + (wid - 4)))
      : (n_tile * 8 + wid);
  const int my_rg_local_out = IS_GATEUP_SWIGLU ? (n_tile * 4 + (wid & 3)) : (n_tile * 8 + wid);
  const bool my_rg_ok = (my_rg_local_out < n_ig);
  const int safe_rg = my_rg_ok ? my_rg : 0;

  extern __shared__ uint8_t dyn_smem[];
  auto* sm = reinterpret_cast<Sm8xPrefillSmem<P6, STAGES>*>(dyn_smem);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const int K8 = K >> 3;
  const int n_k64 = n_k128 << 1;

  if (tid < 128) {
    if constexpr (IS_GATEUP_SWIGLU) {
      const int c_loc = tid & 63;
      const int gr = (tid < 64) ? (r_cta_out_init + c_loc) : (N_out + r_cta_out_init + c_loc);
      sm->s_ws2[tid] = (r_cta_out_init + c_loc < N_out) ? (128.0f * seg_s2.get(gr)) : 0.0f;
    } else {
      const int gr = r_cta_out_init + tid;
      sm->s_ws2[tid] = (gr < N_out) ? (128.0f * seg_s2.get(gr) * out_scale) : 0.0f;
    }
  }

  const int bl_row = tid >> 3, bl_col = tid & 7;
  const int ldm_sub = lane >> 3, ldm_r = lane & 7;
  const int bm_base = ((ldm_sub >> 1) << 3) + ldm_r;

  auto stage_load = [&](int st, int s_ld_st, int k64) {
    const uint8_t* qp = q_tiles + static_cast<size_t>(safe_rg * n_k128 + (k64 >> 1)) * 1024ull +
                        (lane << 5) + ((k64 & 1) << 4);
    glimmer_tc::detail::cp_async_ca_16_l2_256b_z(&sm->u.ab.aq[st][wid][lane], qp, my_rg_ok ? 16 : 0);
    const int k8_idx = (k64 << 3) + bl_col;
    const bool k_ok = (k8_idx < K8);
    const int sk8 = k_ok ? k8_idx : 0;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int tm = p * 32 + bl_row;
      const int sw = bl_col ^ (tm & 7);
      const int gtok = (tm < rem_m) ? (m0 + tm) : (M - 1);
      glimmer_tc::detail::cp_async_cg_16_l2_256b_z(
          &sm->u.ab.b[st][tm][sw << 3],
          x_f16 + static_cast<size_t>(gtok) * K + (sk8 << 3),
          (tm < rem_m && k_ok) ? 16 : 0);
    }
    if ((k64 & 3) == 0) {
      constexpr int N_U4 = P6 ? 12 : 16;
      constexpr size_t STB = P6 ? 192ull : 256ull;
      if (lane < N_U4) {
        glimmer_tc::detail::cp_async_cg_16_l2_256b_z(
            reinterpret_cast<uint4*>(sm->u.ab.as_raw[s_ld_st][wid]) + lane,
            s_tiles + static_cast<size_t>(safe_rg * n_k256 + (k64 >> 2)) * STB + (lane << 4),
            my_rg_ok ? 16 : 0);
      }
    }
    glimmer_tc::detail::cp_async_commit();
  };

  float acc[16][4];
  #pragma unroll
  for (int ni = 0; ni < 16; ++ni) {
    acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
  }

  constexpr int PREFETCH = (STAGES >= 3) ? 2 : 1;
  if (n_k64 > 0) stage_load(0, 0, 0);
  if constexpr (PREFETCH == 2) {
    if (n_k64 > 1) { stage_load(1, 0, 1); glimmer_tc::detail::cp_async_wait<1>(); }
    else if (n_k64 > 0) glimmer_tc::detail::cp_async_wait<0>();
  } else {
    if (n_k64 > 0) glimmer_tc::detail::cp_async_wait<0>();
  }
  __syncthreads();

  const int sh = t4 << 3, base = lane & ~3;
  int st = 0, ld_st = (STAGES >= 3) ? 2 : 1;
  int s_st = 0, s_ld_st = 1;
  for (int k64 = 0; k64 < n_k64; ++k64) {
    const int k_ld = k64 + PREFETCH;
    const bool has_ld = (k_ld < n_k64);
    const int cur_st   = (STAGES == 2) ? (k64 & 1)        : st;
    const int cur_s_st = (STAGES == 2) ? ((k64 >> 2) & 1) : s_st;
    if (has_ld) {
      const int next_ld_st   = (STAGES == 2) ? (cur_st ^ 1)       : ld_st;
      const int next_s_ld_st = (STAGES == 2) ? ((k_ld >> 2) & 1)  : s_ld_st;
      stage_load(next_ld_st, next_s_ld_st, k_ld);
      if constexpr (STAGES >= 3) {
        if ((k_ld & 3) == 0 && ++s_ld_st == STAGES) s_ld_st = 0;
      }
    }
    const int sub64 = k64 & 3;
    const uint32_t* aq_ptr = reinterpret_cast<const uint32_t*>(&sm->u.ab.aq[cur_st][wid][lane]);
    const uint32_t sc_w0 = glimmer_tc::detail::unpack_sfa_k64_smem<P6>(sm->u.ab.as_raw[cur_s_st][wid], grp * 2 + 0, sub64, bo4);
    const uint32_t sc_w8 = glimmer_tc::detail::unpack_sfa_k64_smem<P6>(sm->u.ab.as_raw[cur_s_st][wid], grp * 2 + 1, sub64, bo4);

    // Per-k64 FP16-accum promotion for BOTH STAGES=2 and STAGES=3 (4x fewer cvt.f32.f16 + fadd).
    // Scoped after stage_load and paired with uint2 aq loads + derived STAGES=2 indices to keep 0B spills.
    {
      uint32_t hacc[16][2];
      #pragma unroll
      for (int ni = 0; ni < 16; ++ni) { hacc[ni][0] = 0u; hacc[ni][1] = 0u; }

      #pragma unroll
      for (int sub32 = 0; sub32 < 2; ++sub32) {
        const uint2 qh = *reinterpret_cast<const uint2*>(aq_ptr + sub32 * 2);
        const uint32_t qx = qh.x;
        const uint32_t qy = qh.y;
        if constexpr (STRIDE4) {
          uint32_t r0_04, r0_15, r0_26, r0_37;
          uint32_t r8_04, r8_15, r8_26, r8_37;
          unpack_e2m1_s4_4h2(qx, r0_04, r0_15, r0_26, r0_37);
          unpack_e2m1_s4_4h2(qy, r8_04, r8_15, r8_26, r8_37);
          #pragma unroll
          for (int sub16 = 0; sub16 < 2; ++sub16) {
            const int k16_idx = sub32 * 2 + sub16;
            const uint32_t sc08 = ue4m3x2_to_h2_sc128_san_idx(sc_w0, sc_w8, k16_idx);
            const uint32_t sc0 = (sc08 & 0xFFFFu) | (sc08 << 16);
            const uint32_t sc8 = (sc08 >> 16) | (sc08 & 0xFFFF0000u);
            const uint32_t a0 = mul_rn_h2(sub16 ? r0_26 : r0_04, sc0);
            const uint32_t a1 = mul_rn_h2(sub16 ? r8_26 : r8_04, sc8);
            const uint32_t a2 = mul_rn_h2(sub16 ? r0_37 : r0_15, sc0);
            const uint32_t a3 = mul_rn_h2(sub16 ? r8_37 : r8_15, sc8);
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
              const int bm = bm_base + g * 16;
              const int col = ((k16_idx << 1) | (ldm_sub & 1)) ^ (bm & 7);
              uint32_t b0_0, b1_0, b0_1, b1_1;
              glimmer_tc::detail::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm->u.ab.b[cur_st][bm][col << 3]);
              mma_f16_f16acc(hacc[g * 2 + 0][0], hacc[g * 2 + 0][1], a0, a1, a2, a3, b0_0, b1_0);
              mma_f16_f16acc(hacc[g * 2 + 1][0], hacc[g * 2 + 1][1], a0, a1, a2, a3, b0_1, b1_1);
            }
          }
        } else {
          #pragma unroll
          for (int sub16 = 0; sub16 < 2; ++sub16) {
            const int k16_idx = sub32 * 2 + sub16;
            const int pair_lo = sub16 ? 2 : 0;
            const int sc_sh   = k16_idx * 8;
            const uint32_t w0_lo = __shfl_sync(0xFFFFFFFFu, qx, base + pair_lo + 0);
            const uint32_t w0_hi = __shfl_sync(0xFFFFFFFFu, qx, base + pair_lo + 1);
            const uint32_t w8_lo = __shfl_sync(0xFFFFFFFFu, qy, base + pair_lo + 0);
            const uint32_t w8_hi = __shfl_sync(0xFFFFFFFFu, qy, base + pair_lo + 1);
            const uint32_t sc08 = ue4m3x2_to_h2_sc128(
                static_cast<uint8_t>(sc_w0 >> sc_sh), static_cast<uint8_t>(sc_w8 >> sc_sh));
            const uint32_t sc0 = (sc08 & 0xFFFFu) | (sc08 << 16);
            const uint32_t sc8 = (sc08 >> 16) | (sc08 & 0xFFFF0000u);
            const uint32_t a0 = e2m1x2_scaled128(static_cast<uint8_t>(w0_lo >> sh), sc0);
            const uint32_t a1 = e2m1x2_scaled128(static_cast<uint8_t>(w8_lo >> sh), sc8);
            const uint32_t a2 = e2m1x2_scaled128(static_cast<uint8_t>(w0_hi >> sh), sc0);
            const uint32_t a3 = e2m1x2_scaled128(static_cast<uint8_t>(w8_hi >> sh), sc8);
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
              const int bm = bm_base + g * 16;
              const int col = ((k16_idx << 1) | (ldm_sub & 1)) ^ (bm & 7);
              uint32_t b0_0, b1_0, b0_1, b1_1;
              glimmer_tc::detail::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm->u.ab.b[cur_st][bm][col << 3]);
              mma_f16_f16acc(hacc[g * 2 + 0][0], hacc[g * 2 + 0][1], a0, a1, a2, a3, b0_0, b1_0);
              mma_f16_f16acc(hacc[g * 2 + 1][0], hacc[g * 2 + 1][1], a0, a1, a2, a3, b0_1, b1_1);
            }
          }
        }
      }
      #pragma unroll
      for (int ni = 0; ni < 16; ++ni) {
        const float2 f0 = h2_to_f2(hacc[ni][0]);
        const float2 f1 = h2_to_f2(hacc[ni][1]);
        acc[ni][0] += f0.x; acc[ni][1] += f0.y; acc[ni][2] += f1.x; acc[ni][3] += f1.y;
      }
    }

    if constexpr (STAGES >= 3) {
      if (++st == STAGES) st = 0;
      if (++ld_st == STAGES) ld_st = 0;
      if (sub64 == 3 && ++s_st == STAGES) s_st = 0;
    }
    if (k64 + 1 < n_k64) {
      if constexpr (PREFETCH == 2) {
        if (has_ld) glimmer_tc::detail::cp_async_wait<1>();
        else        glimmer_tc::detail::cp_async_wait<0>();
      } else {
        glimmer_tc::detail::cp_async_wait<0>();
      }
      __syncthreads();
    }
  }

  // Recompute epilogue N-tile bounds from blockIdx/gridDim to keep mainloop registers tight.
  const int r_cta_out = IS_GATEUP_SWIGLU ? (n_tile * 64) : (n_tile * 128);
  const int rem_n_out = min(IS_GATEUP_SWIGLU ? 64 : 128, N_out - r_cta_out);

  __syncthreads();
  if constexpr (IS_GATEUP_SWIGLU) {
    const int r0 = wid * 16 + grp;
    const int r8 = r0 + 8;
    const float ws0 = sm->s_ws2[r0];
    const float ws8 = sm->s_ws2[r8];
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
      const int tm0 = ni * 8 + (t4 << 1);
      sm->u.ep_bf[tm0][r0]     = __float2bfloat16_rn(acc[ni][0] * ws0);
      sm->u.ep_bf[tm0 + 1][r0] = __float2bfloat16_rn(acc[ni][1] * ws0);
      sm->u.ep_bf[tm0][r8]     = __float2bfloat16_rn(acc[ni][2] * ws8);
      sm->u.ep_bf[tm0 + 1][r8] = __float2bfloat16_rn(acc[ni][3] * ws8);
    }
    __syncthreads();
    // 128 tokens x 64 inter cols = 8192 elems / 256 thr = 32 elems = 4 x uint4/thr!
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int idx = p * 256 + tid;
      const int tm  = idx >> 3;   // 0..127
      const int c8  = idx & 7;    // 0..7 (8 bf16 = 16 B)
      if (tm < rem_m && (c8 << 3) < rem_n_out) {
        const uint4 vg = *reinterpret_cast<const uint4*>(&sm->u.ep_bf[tm][c8 << 3]);
        const uint4 vu = *reinterpret_cast<const uint4*>(&sm->u.ep_bf[tm][64 + (c8 << 3)]);
        auto sw4 = [](uint32_t g2, uint32_t u2) -> uint32_t {
          const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g2));
          const float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2));
          const __nv_bfloat162 o = __floats2bfloat162_rn(silu_mul_f32(gf.x, uf.x), silu_mul_f32(gf.y, uf.y));
          return *reinterpret_cast<const uint32_t*>(&o);
        };
        const uint4 vo = make_uint4(sw4(vg.x, vu.x), sw4(vg.y, vu.y), sw4(vg.z, vu.z), sw4(vg.w, vu.w));
        const size_t out_off = static_cast<size_t>(m0 + tm) * N_out + r_cta_out + (c8 << 3);
        *reinterpret_cast<uint4*>(y_bf16 + out_off) = vo;
        if (y_f16_out != nullptr) {
          *reinterpret_cast<uint4*>(y_f16_out + out_off) = glimmer_tc::detail::bf16x8_to_f16x8_clamped(vo);
        }
      }
    }
    return;
  }
  (void)y_f16_out;

  if constexpr (OUT_BF16) {
    if (y_bf16 != nullptr) {
      const int r0 = wid * 16 + grp;
      const int r8 = r0 + 8;
      const float ws0 = sm->s_ws2[r0];
      const float ws8 = sm->s_ws2[r8];
      #pragma unroll
      for (int ni = 0; ni < 16; ++ni) {
        const int tm0 = ni * 8 + (t4 << 1);
        sm->u.ep_bf[tm0][r0]     = __float2bfloat16_rn(acc[ni][0] * ws0);
        sm->u.ep_bf[tm0 + 1][r0] = __float2bfloat16_rn(acc[ni][1] * ws0);
        sm->u.ep_bf[tm0][r8]     = __float2bfloat16_rn(acc[ni][2] * ws8);
        sm->u.ep_bf[tm0 + 1][r8] = __float2bfloat16_rn(acc[ni][3] * ws8);
      }
      __syncthreads();
      #pragma unroll
      for (int p = 0; p < 8; ++p) {
        const int idx = p * 256 + tid;
        const int tm  = idx >> 4;
        const int c8  = idx & 15;
        if (tm < rem_m && (c8 << 3) < rem_n_out) {
          *reinterpret_cast<uint4*>(
              y_bf16 + static_cast<size_t>(m0 + tm) * N_out + r_cta_out + (c8 << 3)) =
              *reinterpret_cast<const uint4*>(&sm->u.ep_bf[tm][c8 << 3]);
        }
      }
    }
  } else if (y_f32 != nullptr) {
    const int r0 = wid * 16 + grp;
    const int r8 = r0 + 8;
    const float ws0 = sm->s_ws2[r0];
    const float ws8 = sm->s_ws2[r8];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int tm_loc0 = ni * 8 + (t4 << 1);
      sm->u.ep_f[tm_loc0][r0]     = acc[ni][0] * ws0;
      sm->u.ep_f[tm_loc0 + 1][r0] = acc[ni][1] * ws0;
      sm->u.ep_f[tm_loc0][r8]     = acc[ni][2] * ws8;
      sm->u.ep_f[tm_loc0 + 1][r8] = acc[ni][3] * ws8;
    }
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
      const int idx    = p * 256 + tid;
      const int tm_loc = idx >> 5;
      const int c4     = idx & 31;
      if (tm_loc < rem_m && (c4 << 2) < rem_n_out) {
        *reinterpret_cast<float4*>(
            y_f32 + static_cast<size_t>(m0 + tm_loc) * N_out + r_cta_out + (c4 << 2)) =
            *reinterpret_cast<const float4*>(&sm->u.ep_f[tm_loc][c4 << 2]);
      }
    }
    __syncthreads();
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int tm_loc0 = ni * 8 + (t4 << 1);
      sm->u.ep_f[tm_loc0][r0]     = acc[8 + ni][0] * ws0;
      sm->u.ep_f[tm_loc0 + 1][r0] = acc[8 + ni][1] * ws0;
      sm->u.ep_f[tm_loc0][r8]     = acc[8 + ni][2] * ws8;
      sm->u.ep_f[tm_loc0 + 1][r8] = acc[8 + ni][3] * ws8;
    }
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
      const int idx    = p * 256 + tid;
      const int tm_loc = idx >> 5;
      const int c4     = idx & 31;
      const int tm     = 64 + tm_loc;
      if (tm < rem_m && (c4 << 2) < rem_n_out) {
        *reinterpret_cast<float4*>(
            y_f32 + static_cast<size_t>(m0 + tm) * N_out + r_cta_out + (c4 << 2)) =
            *reinterpret_cast<const float4*>(&sm->u.ep_f[tm_loc][c4 << 2]);
      }
    }
  }
#else
  (void)q_tiles; (void)s_tiles; (void)N_out; (void)K; (void)n_k128; (void)n_k256;
  (void)seg_s2; (void)p6_bo; (void)x_f16; (void)M; (void)y_bf16; (void)y_f32; (void)out_scale;
  (void)y_f16_out;
#endif
}

static inline bool use_sm86_incta_sk_mb() noexcept {
  static int s_cached[16] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
  int maj_min = s_cached[dev];
  if (maj_min == 0) {
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
      maj_min = maj * 10 + min;
      s_cached[dev] = maj_min;
    } else {
      (void)cudaGetLastError();
      return false;
    }
  }
  const int maj = maj_min / 10;
  if (maj != 8) return false;
  static const int env_mode = []() -> int {
    const char* ev = std::getenv("NEUTR_SM86_INCTA_SK_MB");
    if (ev == nullptr || ev[0] == '\0') return -1;
    return (std::atoi(ev) != 0) ? 1 : 0;
  }();
  if (env_mode >= 0) return env_mode != 0;
  // Default off: SPLIT_K=2/3 k_sm8x_mb_ldm + vectorized k_sm8x_red_sk_vec4 is 3.3-11.5 ms/rd faster
  // on sm_86 once s_ctx passes an isolated d_ctx_part_f32 workspace. Opt in with =1 for A/B.
  return false;
}

static inline bool use_sm86_wave_opt() noexcept {
  static const bool env_on = []() {
    // Default on (1) on sms <= 90 (sm_86 RTX 3090 82 SMs):
    //   - W_o (N=6656, K=4096): WARPS=2, sk_n=2 -> 416 CTAs in 1 single wave @ 6 CTAs/SM (vs 208 CTAs = 2.54/SM)
    //   - W_qkvg (N=8704, K=6656): WARPS=2, SPLIT_K=false -> 272 CTAs, 0 partial traffic & 0 red_sk launches
    // Opt out with NEUTR_SM86_WAVE_OPT=0.
    const char* ev = std::getenv("NEUTR_SM86_WAVE_OPT");
    if (ev != nullptr && ev[0] != '\0') return std::atoi(ev) != 0;
    return true;
  }();
  return env_on && (glimmer_hw::glimmer_device_profile().num_sms <= 90);
}

static inline bool use_sm86_down_sk3() noexcept {
  static const bool v = []() {
    // Default on (1): SPLIT_K=3 on W_down (416 rg / 4 * 3 = 312 CTAs = 95% full single wave on 82 SMs,
    // exact 26 k256 tiles/split). Verified ALL TESTS PASSED, 0 B spills, 142.8 tok/s #1 on 3090. Opt out with =0.
    const char* ev = std::getenv("NEUTR_SM86_DOWN_SK3");
    if (ev != nullptr && ev[0] != '\0') return std::atoi(ev) != 0;
    return true;
  }();
  return v;
}

static inline bool use_incta_sk() noexcept {
  static const bool v = []() {
    // Default off (0) on sm_86/sm_89 until live silicon confirms the spill-free
    // sequential Gate-then-Up kernel beats 5f2122c (49.45 / 50.13 tok/s). Opt in with =1.
    const char* ev = std::getenv("NEUTR_SM8X_INCTA_SK");
    return (ev != nullptr && std::atoi(ev) != 0);
  }();
  return v;
}

static inline bool unify_splitk() noexcept {
  static const bool v = []() {
    // Default on (1): unify SPLIT_K=2 across M=2..16, M=17..32, and M=33..64 for Gate A2 parity.
    const char* ev = std::getenv("NEUTR_SM8X_UNIFY_SPLITK");
    return !(ev != nullptr && ev[0] == '0' && ev[1] == '\0');
  }();
  return v;
}

static inline int resolve_prefill_stages() {
  static const int s = []() {
    if (const char* ev = std::getenv("NEUTR_SM8X_PF_STAGES")) {
      const int v = std::atoi(ev);
      if (v == 2 || v == 3) return v;
    }
    return 2;  // STAGES=2: 44,544 B (P6) / 45,568 B (P8) <= 48 KiB -> 2 CTAs/SM!
  }();
  return s;
}

template <typename KernelT>
static inline cudaError_t ensure_smem_sm8x(KernelT fn, int bytes, cudaStream_t stream = nullptr) {
  if (bytes <= 49152) return cudaSuccess;
  return glimmer_tc::detail::ensure_optin_smem_tc(fn, bytes, stream);
}

// Configure 100 KiB SMEM carveout on sm_86 (enables 3 CTAs/SM @ 32 KiB NT=4 and 6 CTAs/SM @ 16 KiB WARPS=2 NT=2).
// Strictly CUDA-Graph-capture safe (never calls cudaFuncSetAttribute while stream is capturing; prewarmed once/dev).
template <typename KernelT>
static inline void ensure_carveout_sm8x(KernelT kernel, cudaStream_t stream) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return;
  struct CarveKey { int dev; const void* fn; };
  static std::mutex s_mu;
  static CarveKey   keys[256] = {};
  static int        cnt       = 0;
  const void* fn = reinterpret_cast<const void*>(kernel);
  {
    std::lock_guard<std::mutex> lk(s_mu);
    for (int i = 0; i < cnt; ++i) {
      if (keys[i].dev == dev && keys[i].fn == fn) return;
    }
  }
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
    return;
  }
  cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return;
  }
  std::lock_guard<std::mutex> lk(s_mu);
  for (int i = 0; i < cnt; ++i) {
    if (keys[i].dev == dev && keys[i].fn == fn) return;
  }
  if (cnt < 256) keys[cnt++] = CarveKey{dev, fn};
}

inline void prewarm_sm8x_carveout_for_device(int dev) {
  static std::mutex s_mu;
  static bool s_done[16] = {};
  if (dev < 0 || dev >= 16) return;
  {
    std::lock_guard<std::mutex> lk(s_mu);
    if (s_done[dev]) return;
    s_done[dev] = true;
  }
  auto warm_p6_s4 = [](auto p6_tag, auto s4_tag) {
    constexpr bool P6 = decltype(p6_tag)::value;
    constexpr bool S4 = decltype(s4_tag)::value;
    auto warm_obf = [](auto obf_tag) {
      constexpr bool OBF = decltype(obf_tag)::value;
      ensure_carveout_sm8x(k_sm8x_mb_ldm<4, 4, P6, OBF, false, false, S4>, static_cast<cudaStream_t>(0));
      ensure_carveout_sm8x(k_sm8x_mb_ldm<4, 4, P6, OBF, false, true,  S4>, static_cast<cudaStream_t>(0));
      ensure_carveout_sm8x(k_sm8x_mb_ldm<4, 2, P6, OBF, false, false, S4>, static_cast<cudaStream_t>(0));
      ensure_carveout_sm8x(k_sm8x_mb_ldm<2, 2, P6, OBF, false, false, S4>, static_cast<cudaStream_t>(0));
      ensure_carveout_sm8x(k_sm8x_mb_ldm<2, 2, P6, OBF, false, true,  S4>, static_cast<cudaStream_t>(0));
    };
    warm_obf(std::true_type{});
    warm_obf(std::false_type{});
    ensure_carveout_sm8x(k_sm8x_mb_ldm<4, 4, P6, false, true, false, S4>, static_cast<cudaStream_t>(0));
    ensure_carveout_sm8x(k_sm8x_gateup_swiglu_mb_split<4, P6, S4, true>, static_cast<cudaStream_t>(0));
  };
  warm_p6_s4(std::true_type{},  std::true_type{});
  warm_p6_s4(std::true_type{},  std::false_type{});
  warm_p6_s4(std::false_type{}, std::true_type{});
  warm_p6_s4(std::false_type{}, std::false_type{});
}

}  // namespace detail

// =============================================================================
// Public Host Dispatchers (called ONLY when !has_pdl_tma!)
// =============================================================================

template <bool IS_LM_HEAD>
inline void dispatch_w4a16_peak(
    const glimmer_tc::Nvfp4Matrix& W,
    const __nv_bfloat16* x_bf16,
    const __half* pre_x_f16,
    int32_t M,
    int32_t rg_beg,
    int32_t rg_end,
    float pre_tanh_scale,
    float softcap,
    __nv_bfloat16* y_bf16,
    float* y_f32,
    uint64_t* d_argmax_keys,
    float out_scale,
    cudaStream_t stream,
    float* part_f32_override = nullptr,
    int64_t part_f32_cap = 0) {
  const int32_t rg_span = rg_end - rg_beg;
  if (rg_span <= 0 || M <= 0 || (!x_bf16 && !pre_x_f16)) return;
  const bool out_bf16 = (!IS_LM_HEAD && y_bf16 != nullptr);

  auto acquire_part = [&](int64_t need_p) -> float* {
    if (part_f32_override != nullptr) {
      return (need_p <= part_f32_cap) ? part_f32_override : nullptr;
    }
    auto& ws = device_ws();
    return (ws.ensure(0, need_p) == cudaSuccess) ? ws.d_part_f32 : nullptr;
  };

  auto launch_p6_obf_s4 = [&](auto p6_tag, auto obf_tag, auto s4_tag) {
    constexpr bool P6  = decltype(p6_tag)::value;
    constexpr bool OBF = decltype(obf_tag)::value;
    constexpr bool S4  = decltype(s4_tag)::value;

    // 1. M=1: Zero-barrier BF16 direct (or pre_x_f16) + in-CTA deterministic Split-K=4!
    if (M == 1) {
      const bool use_sk = (!IS_LM_HEAD && rg_beg == 0 && rg_end == W.n_row_tiles &&
                           W.n_row_tiles <= 768 && W.n_k256_tiles >= 16);
      if (use_sk) {
        if (detail::use_incta_sk()) {
          constexpr int WARPS = 4;
          if (x_bf16 != nullptr) {
            detail::k_sm8x_peak_m1_incta<WARPS, P6, OBF, true, S4>
                <<<dim3(rg_span), dim3(WARPS * 32), 0, stream>>>(
                    W.q_tiles, W.s_tiles,
                    W.N, rg_beg, rg_end, W.K, W.n_k128_tiles, W.n_k256_tiles,
                    W.seg_desc, W.p6_base_off,
                    x_bf16, y_bf16, y_f32, out_scale);
          } else {
            detail::k_sm8x_peak_m1_incta<WARPS, P6, OBF, false, S4>
                <<<dim3(rg_span), dim3(WARPS * 32), 0, stream>>>(
                    W.q_tiles, W.s_tiles,
                    W.N, rg_beg, rg_end, W.K, W.n_k128_tiles, W.n_k256_tiles,
                    W.seg_desc, W.p6_base_off,
                    pre_x_f16, y_bf16, y_f32, out_scale);
          }
          return;
        }
        const int64_t need_p = 4ll * W.N;
        if (float* part_ptr = acquire_part(need_p)) {
          constexpr int WARPS = 2;
          const int gx = (rg_span + WARPS - 1) / WARPS;
          const bool use_bf = (x_bf16 != nullptr);
          if (use_bf) {
            detail::k_sm8x_peak_m1<WARPS, P6, OBF, false, true, true, S4>
                <<<dim3(gx, 4), dim3(WARPS * 32), 0, stream>>>(
                    W.q_tiles, W.s_tiles, W.row_id_map,
                    W.N, rg_beg, rg_end, W.K, W.n_k128_tiles, W.n_k256_tiles,
                    W.seg_desc, W.uniform_scale_2, W.p6_base_off,
                    x_bf16, pre_tanh_scale, softcap, y_bf16, y_f32, part_ptr, d_argmax_keys, out_scale);
          } else {
            detail::k_sm8x_peak_m1<WARPS, P6, OBF, false, false, true, S4>
                <<<dim3(gx, 4), dim3(WARPS * 32), 0, stream>>>(
                    W.q_tiles, W.s_tiles, W.row_id_map,
                    W.N, rg_beg, rg_end, W.K, W.n_k128_tiles, W.n_k256_tiles,
                    W.seg_desc, W.uniform_scale_2, W.p6_base_off,
                    pre_x_f16, pre_tanh_scale, softcap, y_bf16, y_f32, part_ptr, d_argmax_keys, out_scale);
          }
          detail::launch_red_sk<4, OBF>(part_ptr, W.seg_desc, 1, W.N, out_scale, y_bf16, y_f32, stream);
          return;
        }
      }
      constexpr int WARPS = IS_LM_HEAD ? 2 : 1;
      const int gx = (rg_span + WARPS - 1) / WARPS;
      if (x_bf16 != nullptr) {
        detail::k_sm8x_peak_m1<WARPS, P6, OBF, IS_LM_HEAD, true, false, S4>
            <<<dim3(gx), dim3(WARPS * 32), 0, stream>>>(
                W.q_tiles, W.s_tiles, W.row_id_map,
                W.N, rg_beg, rg_end, W.K, W.n_k128_tiles, W.n_k256_tiles,
                W.seg_desc, W.uniform_scale_2, W.p6_base_off,
                x_bf16, pre_tanh_scale, softcap, y_bf16, y_f32, nullptr, d_argmax_keys, out_scale);
      } else {
        detail::k_sm8x_peak_m1<WARPS, P6, OBF, IS_LM_HEAD, false, false, S4>
            <<<dim3(gx), dim3(WARPS * 32), 0, stream>>>(
                W.q_tiles, W.s_tiles, W.row_id_map,
                W.N, rg_beg, rg_end, W.K, W.n_k128_tiles, W.n_k256_tiles,
                W.seg_desc, W.uniform_scale_2, W.p6_base_off,
                pre_x_f16, pre_tanh_scale, softcap, y_bf16, y_f32, nullptr, d_argmax_keys, out_scale);
      }
      return;
    }

    // Ensure FP16 activation pointer for M >= 2 Tensor Core paths
    const __half* xf = pre_x_f16;
    if (xf == nullptr) {
      auto& ws = device_ws();
      const int64_t need_e = static_cast<int64_t>(M) * W.K;
      if ((W.K & 7) != 0 || ws.ensure(need_e, 0) != cudaSuccess) {
        if constexpr (!IS_LM_HEAD) {
          if constexpr (!S4) {
            glimmer_tc::gemm_nvfp4_w4a16_bf16(W, x_bf16, M, y_bf16, y_f32, stream, out_scale);
          }
        }
        return;
      }
      const int64_t n_u4 = need_e >> 3;
      detail::k_bf16_to_f16_clamped_sm8x<<<dim3(static_cast<uint32_t>((n_u4 + 255) / 256)), dim3(256), 0, stream>>>(
          x_bf16, ws.d_x_f16, n_u4);
      xf = ws.d_x_f16;
    }

    // 2. M=2..64: ldmatrix.x4 + 1-mul sc*128 + f16-acc TC + Split-K=2/3 (default) or in-CTA SK=2 (=1)!
    const bool use_sk = (!IS_LM_HEAD && rg_beg == 0 && rg_end == W.n_row_tiles &&
                         W.n_row_tiles <= 768 && W.n_k256_tiles >= 16);
    const int sk_n = (detail::use_sm86_down_sk3() && rg_span <= 512 &&
                      W.n_k256_tiles >= 24 && (W.n_k256_tiles % 3) == 0) ? 3 : 2;
    const bool do_unify_sk = detail::unify_splitk();
    [[maybe_unused]] const bool do_incta_sk_mb = (!IS_LM_HEAD) && detail::use_sm86_incta_sk_mb();
    const bool wave_opt = (!IS_LM_HEAD) && detail::use_sm86_wave_opt();
    // On sms <= 90 (sm_86 82 SMs):
    //   - W_o (rg_span=416 <= 512, sk_n=2): WARPS=2, sk_n=2 at M<=16 -> 416 CTAs in 1 single wave (-0.92 ms/rd!).
    [[maybe_unused]] const bool wave_opt_wo_m16 = wave_opt && use_sk && (rg_span <= 512) && (sk_n == 2);
    if (M <= 32) {
      constexpr int WARPS = 4;
      const int gx = (rg_span + WARPS - 1) / WARPS;
      [[maybe_unused]] const int gx_w2 = (rg_span + 1) / 2;
      if (M <= 16) {
        if constexpr (!IS_LM_HEAD) {
          if (use_sk && do_incta_sk_mb) {
            detail::k_sm8x_mb_ldm_incta_sk2<2, P6, OBF, S4>
                <<<dim3((rg_span + 1) / 2, 1), dim3(128), 0, stream>>>(
                    W.q_tiles, W.s_tiles,
                    W.N, rg_beg, rg_end, W.K, W.n_k128_tiles, W.n_k256_tiles,
                    W.seg_desc, W.p6_base_off,
                    xf, M, y_bf16, y_f32, out_scale);
            return;
          }
          if (wave_opt_wo_m16) {
            if (float* part_ptr = acquire_part(static_cast<int64_t>(2) * M * W.N)) {
              auto kfn = detail::k_sm8x_mb_ldm<2, 2, P6, OBF, false, true, S4>;
              detail::ensure_carveout_sm8x(kfn, stream);
              kfn<<<dim3(gx_w2, 2, 1), dim3(64), 0, stream>>>(
                  W.q_tiles, W.s_tiles, W.row_id_map,
                  W.N, rg_beg, rg_end, W.K, W.n_k128_tiles, W.n_k256_tiles,
                  W.seg_desc, W.uniform_scale_2, W.p6_base_off,
                  xf, M, pre_tanh_scale, softcap, y_bf16, y_f32, part_ptr, d_argmax_keys, out_scale);
              detail::launch_red_sk<2, OBF>(part_ptr, W.seg_desc, M, W.N, 128.0f * out_scale, y_bf16, y_f32, stream);
              return;
            }
          }
        }
        if (use_sk) {
          if (float* part_ptr = acquire_part(static_cast<int64_t>(sk_n) * M * W.N)) {
            detail::k_sm8x_mb_ldm<2, WARPS, P6, OBF, false, true, S4>
                <<<dim3(gx, sk_n, 1), dim3(WARPS * 32), 0, stream>>>(
                    W.q_tiles, W.s_tiles, W.row_id_map,
                    W.N, rg_beg, rg_end, W.K, W.n_k128_tiles, W.n_k256_tiles,
                    W.seg_desc, W.uniform_scale_2, W.p6_base_off,
                    xf, M, pre_tanh_scale, softcap, y_bf16, y_f32, part_ptr, d_argmax_keys, out_scale);
            if (sk_n == 3) {
              detail::launch_red_sk<3, OBF>(part_ptr, W.seg_desc, M, W.N, 128.0f * out_scale, y_bf16, y_f32, stream);
            } else {
              detail::launch_red_sk<2, OBF>(part_ptr, W.seg_desc, M, W.N, 128.0f * out_scale, y_bf16, y_f32, stream);
            }
            return;
          }
        }
        detail::k_sm8x_mb_ldm<2, WARPS, P6, OBF, IS_LM_HEAD, false, S4>
            <<<dim3(gx, 1), dim3(WARPS * 32), 0, stream>>>(
                W.q_tiles, W.s_tiles, W.row_id_map,
                W.N, rg_beg, rg_end, W.K, W.n_k128_tiles, W.n_k256_tiles,
                W.seg_desc, W.uniform_scale_2, W.p6_base_off,
                xf, M, pre_tanh_scale, softcap, y_bf16, y_f32, nullptr, d_argmax_keys, out_scale);
      } else {
        if constexpr (!IS_LM_HEAD) {
          if (do_unify_sk && use_sk && do_incta_sk_mb) {
            detail::k_sm8x_mb_ldm_incta_sk2<4, P6, OBF, S4>
                <<<dim3((rg_span + 1) / 2, 1), dim3(128), 0, stream>>>(
                    W.q_tiles, W.s_tiles,
                    W.N, rg_beg, rg_end, W.K, W.n_k128_tiles, W.n_k256_tiles,
                    W.seg_desc, W.p6_base_off,
                    xf, M, y_bf16, y_f32, out_scale);
            return;
          }
        }
        if (do_unify_sk && use_sk) {
          if (float* part_ptr = acquire_part(static_cast<int64_t>(sk_n) * M * W.N)) {
            auto kfn = detail::k_sm8x_mb_ldm<4, WARPS, P6, OBF, false, true, S4>;
            detail::ensure_carveout_sm8x(kfn, stream);
            kfn<<<dim3(gx, sk_n, 1), dim3(WARPS * 32), 0, stream>>>(
                W.q_tiles, W.s_tiles, W.row_id_map,
                W.N, rg_beg, rg_end, W.K, W.n_k128_tiles, W.n_k256_tiles,
                W.seg_desc, W.uniform_scale_2, W.p6_base_off,
                xf, M, pre_tanh_scale, softcap, y_bf16, y_f32, part_ptr, d_argmax_keys, out_scale);
            if (sk_n == 3) {
              detail::launch_red_sk<3, OBF>(part_ptr, W.seg_desc, M, W.N, 128.0f * out_scale, y_bf16, y_f32, stream);
            } else {
              detail::launch_red_sk<2, OBF>(part_ptr, W.seg_desc, M, W.N, 128.0f * out_scale, y_bf16, y_f32, stream);
            }
            return;
          }
        }
        auto kfn = detail::k_sm8x_mb_ldm<4, WARPS, P6, OBF, IS_LM_HEAD, false, S4>;
        detail::ensure_carveout_sm8x(kfn, stream);
        kfn<<<dim3(gx, 1), dim3(WARPS * 32), 0, stream>>>(
            W.q_tiles, W.s_tiles, W.row_id_map,
            W.N, rg_beg, rg_end, W.K, W.n_k128_tiles, W.n_k256_tiles,
            W.seg_desc, W.uniform_scale_2, W.p6_base_off,
            xf, M, pre_tanh_scale, softcap, y_bf16, y_f32, nullptr, d_argmax_keys, out_scale);
      }
      return;
    }

    // 3. M=33..64 unified SPLIT_K=2/3 (identical K-split & k64 promotion order to M=2..32; =0 reverts to wg8x1!)
    if constexpr (!IS_LM_HEAD) {
      if (do_unify_sk && M <= 64 && use_sk) {
        const int gz = (M + 31) / 32;
        if (do_incta_sk_mb) {
          detail::k_sm8x_mb_ldm_incta_sk2<4, P6, OBF, S4>
              <<<dim3((rg_span + 1) / 2, gz), dim3(128), 0, stream>>>(
                  W.q_tiles, W.s_tiles,
                  W.N, rg_beg, rg_end, W.K, W.n_k128_tiles, W.n_k256_tiles,
                  W.seg_desc, W.p6_base_off,
                  xf, M, y_bf16, y_f32, out_scale);
          return;
        }
        if (float* part_ptr = acquire_part(static_cast<int64_t>(sk_n) * M * W.N)) {
          constexpr int WARPS = 4;
          const int gx = (rg_span + WARPS - 1) / WARPS;
          auto kfn = detail::k_sm8x_mb_ldm<4, WARPS, P6, OBF, false, true, S4>;
          detail::ensure_carveout_sm8x(kfn, stream);
          kfn<<<dim3(gx, sk_n, gz), dim3(WARPS * 32), 0, stream>>>(
              W.q_tiles, W.s_tiles, W.row_id_map,
              W.N, rg_beg, rg_end, W.K, W.n_k128_tiles, W.n_k256_tiles,
              W.seg_desc, W.uniform_scale_2, W.p6_base_off,
              xf, M, pre_tanh_scale, softcap, y_bf16, y_f32, part_ptr, d_argmax_keys, out_scale);
          if (sk_n == 3) {
            detail::launch_red_sk<3, OBF>(part_ptr, W.seg_desc, M, W.N, 128.0f * out_scale, y_bf16, y_f32, stream);
          } else {
            detail::launch_red_sk<2, OBF>(part_ptr, W.seg_desc, M, W.N, 128.0f * out_scale, y_bf16, y_f32, stream);
          }
          return;
        }
      }
    }

    // 4. M > 32 (or M > 64 when unified SPLIT_K=2 is active): 128x128x64 WM=8xWN=1 (1x A dequant, f16-acc per k64!)
    if constexpr (!IS_LM_HEAD) {
      const int gx = (W.n_row_tiles + 7) / 8;
      const int gy = (M + 127) / 128;
      if (detail::resolve_prefill_stages() == 3) {
        constexpr size_t smem_b = sizeof(detail::Sm8xPrefillSmem<P6, 3>);
        auto kfn = detail::k_sm8x_prefill_f16_wg8x1<P6, OBF, false, 3, S4>;
        detail::ensure_smem_sm8x(kfn, static_cast<int>(smem_b), stream);
        kfn<<<dim3(gy, gx), dim3(256), smem_b, stream>>>(
            W.q_tiles, W.s_tiles, W.N, W.K, W.n_k128_tiles, W.n_k256_tiles,
            W.seg_desc, W.p6_base_off, xf, M, y_bf16, y_f32, out_scale, nullptr);
      } else {
        constexpr size_t smem_b = sizeof(detail::Sm8xPrefillSmem<P6, 2>);
        auto kfn = detail::k_sm8x_prefill_f16_wg8x1<P6, OBF, false, 2, S4>;
        detail::ensure_smem_sm8x(kfn, static_cast<int>(smem_b), stream);
        kfn<<<dim3(gy, gx), dim3(256), smem_b, stream>>>(
            W.q_tiles, W.s_tiles, W.N, W.K, W.n_k128_tiles, W.n_k256_tiles,
            W.seg_desc, W.p6_base_off, xf, M, y_bf16, y_f32, out_scale, nullptr);
      }
    } else {
      constexpr int WARPS = 4;
      const int gx = (rg_span + WARPS - 1) / WARPS;
      auto kfn = detail::k_sm8x_mb_ldm<4, WARPS, P6, false, true, false, S4>;
      detail::ensure_carveout_sm8x(kfn, stream);
      kfn<<<dim3(gx, (M + 31) / 32), dim3(WARPS * 32), 0, stream>>>(
          W.q_tiles, W.s_tiles, W.row_id_map,
          W.N, rg_beg, rg_end, W.K, W.n_k128_tiles, W.n_k256_tiles,
          W.seg_desc, W.uniform_scale_2, W.p6_base_off,
          xf, M, pre_tanh_scale, softcap, nullptr, y_f32, nullptr, d_argmax_keys, out_scale);
    }
  };

  auto launch_p6_obf = [&](auto p6_tag, auto obf_tag) {
    if (W.is_sm86_stride4 != 0u) launch_p6_obf_s4(p6_tag, obf_tag, std::true_type{});
    else                         launch_p6_obf_s4(p6_tag, obf_tag, std::false_type{});
  };

  if (W.is_p6) {
    if (out_bf16) launch_p6_obf(std::true_type{}, std::true_type{});
    else          launch_p6_obf(std::true_type{}, std::false_type{});
  } else {
    if (out_bf16) launch_p6_obf(std::false_type{}, std::true_type{});
    else          launch_p6_obf(std::false_type{}, std::false_type{});
  }
}

// Fused GateUp + SwiGLU for sm_86 / sm_89 across M=1, M=2..32, AND M>32 Prefill!
inline void dispatch_fused_gate_up_swiglu_peak(
    const glimmer_tc::Nvfp4Matrix& W_gate_up,
    const __nv_bfloat16* x_bf16,
    const __half* pre_x_f16,
    int32_t M,
    __nv_bfloat16* h_bf16_out,
    cudaStream_t stream,
    __half* h_f16_out = nullptr,
    bool* wrote_h_f16_out = nullptr) {
  if (wrote_h_f16_out) *wrote_h_f16_out = false;
  if (M <= 0 || W_gate_up.N <= 0 || (W_gate_up.N & 1) != 0 ||
      !W_gate_up.q_tiles || !W_gate_up.s_tiles || (!x_bf16 && !pre_x_f16) || !h_bf16_out) return;
  const int32_t inter_N = W_gate_up.N >> 1;
  const int32_t n_ig    = (inter_N + 15) >> 4;
  if (inter_N <= 0 || n_ig <= 0 || (W_gate_up.n_row_tiles != 2 * n_ig)) return;

  auto launch_s4 = [&](auto p6_tag, auto s4_tag) {
    constexpr bool P6 = decltype(p6_tag)::value;
    constexpr bool S4 = decltype(s4_tag)::value;
    if (M == 1 && x_bf16 != nullptr) {
      if (detail::use_incta_sk() && W_gate_up.n_k256_tiles >= 4) {
        constexpr int WARPS = 4;
        detail::k_sm8x_gateup_swiglu_m1_incta<WARPS, P6, S4>
            <<<dim3(n_ig), dim3(WARPS * 32), 0, stream>>>(
                W_gate_up.q_tiles, W_gate_up.s_tiles, inter_N, W_gate_up.K,
                W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
                W_gate_up.seg_desc, W_gate_up.p6_base_off, x_bf16, h_bf16_out);
        return;
      }
      constexpr int WARPS = 1;
      detail::k_sm8x_gateup_swiglu_m1<WARPS, P6, S4>
          <<<dim3((n_ig + WARPS - 1) / WARPS), dim3(WARPS * 32), 0, stream>>>(
              W_gate_up.q_tiles, W_gate_up.s_tiles, inter_N, W_gate_up.K,
              W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
              W_gate_up.seg_desc, W_gate_up.p6_base_off, x_bf16, h_bf16_out);
      return;
    }

    const __half* xf = pre_x_f16;
    auto& ws = device_ws();
    if (xf == nullptr) {
      const int64_t need_e = static_cast<int64_t>(M) * W_gate_up.K;
      if ((W_gate_up.K & 7) != 0 || ws.ensure(need_e, 0) != cudaSuccess) return;
      const int64_t n_u4 = need_e >> 3;
      detail::k_bf16_to_f16_clamped_sm8x<<<dim3(static_cast<uint32_t>((n_u4 + 255) / 256)), dim3(256), 0, stream>>>(
          x_bf16, ws.d_x_f16, n_u4);
      xf = ws.d_x_f16;
    }

    __half* const out_f16 = (M >= 2 && h_f16_out != nullptr && h_f16_out != xf && (inter_N & 7) == 0)
                                ? h_f16_out
                                : nullptr;
    const bool use_split_gu = S4 || detail::use_sm86_incta_sk_mb();

    if (M <= 16) {
      if (use_split_gu) {
        // Skip dead h_bf16_out write whenever out_f16 != nullptr (W_down reads h_f16_out directly).
        detail::k_sm8x_gateup_swiglu_mb_split<2, P6, S4, true>
            <<<dim3((n_ig + 1) >> 1, 1), dim3(128), 0, stream>>>(
                W_gate_up.q_tiles, W_gate_up.s_tiles, inter_N, W_gate_up.K,
                W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
                W_gate_up.seg_desc, W_gate_up.p6_base_off, xf, M, h_bf16_out, out_f16);
      } else {
        constexpr int WARPS = 4;
        detail::k_sm8x_gateup_swiglu_mb_ldm<2, WARPS, P6>
            <<<dim3((n_ig + WARPS - 1) / WARPS, 1), dim3(WARPS * 32), 0, stream>>>(
                W_gate_up.q_tiles, W_gate_up.s_tiles, inter_N, W_gate_up.K,
                W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
                W_gate_up.seg_desc, W_gate_up.p6_base_off, xf, M, h_bf16_out, out_f16);
      }
    } else if (M <= 32 || (detail::unify_splitk() && M <= 64)) {
      if (use_split_gu) {
        auto kfn = detail::k_sm8x_gateup_swiglu_mb_split<4, P6, S4, true>;
        detail::ensure_carveout_sm8x(kfn, stream);
        kfn<<<dim3((n_ig + 1) >> 1, (M + 31) / 32), dim3(128), 0, stream>>>(
            W_gate_up.q_tiles, W_gate_up.s_tiles, inter_N, W_gate_up.K,
            W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
            W_gate_up.seg_desc, W_gate_up.p6_base_off, xf, M, h_bf16_out, out_f16);
      } else {
        constexpr int WARPS = 4;
        detail::k_sm8x_gateup_swiglu_mb_ldm<4, WARPS, P6>
            <<<dim3((n_ig + WARPS - 1) / WARPS, (M + 31) / 32), dim3(WARPS * 32), 0, stream>>>(
                W_gate_up.q_tiles, W_gate_up.s_tiles, inter_N, W_gate_up.K,
                W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
                W_gate_up.seg_desc, W_gate_up.p6_base_off, xf, M, h_bf16_out, out_f16);
      }
    } else {
      const int gx = (n_ig + 3) / 4;
      const int gy = (M + 127) / 128;
      if (detail::resolve_prefill_stages() == 3) {
        constexpr size_t smem_b = sizeof(detail::Sm8xPrefillSmem<P6, 3>);
        auto kfn = detail::k_sm8x_prefill_f16_wg8x1<P6, true, true, 3, S4>;
        detail::ensure_smem_sm8x(kfn, static_cast<int>(smem_b), stream);
        kfn<<<dim3(gy, gx), dim3(256), smem_b, stream>>>(
            W_gate_up.q_tiles, W_gate_up.s_tiles, inter_N, W_gate_up.K,
            W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
            W_gate_up.seg_desc, W_gate_up.p6_base_off, xf, M, h_bf16_out, nullptr, 1.0f, out_f16);
      } else {
        constexpr size_t smem_b = sizeof(detail::Sm8xPrefillSmem<P6, 2>);
        auto kfn = detail::k_sm8x_prefill_f16_wg8x1<P6, true, true, 2, S4>;
        detail::ensure_smem_sm8x(kfn, static_cast<int>(smem_b), stream);
        kfn<<<dim3(gy, gx), dim3(256), smem_b, stream>>>(
            W_gate_up.q_tiles, W_gate_up.s_tiles, inter_N, W_gate_up.K,
            W_gate_up.n_k128_tiles, W_gate_up.n_k256_tiles,
            W_gate_up.seg_desc, W_gate_up.p6_base_off, xf, M, h_bf16_out, nullptr, 1.0f, out_f16);
      }
    }
    if (wrote_h_f16_out && out_f16 != nullptr) *wrote_h_f16_out = true;
  };

  auto launch = [&](auto p6_tag) {
    if (W_gate_up.is_sm86_stride4 != 0u) launch_s4(p6_tag, std::true_type{});
    else                                 launch_s4(p6_tag, std::false_type{});
  };

  if (W_gate_up.is_p6) launch(std::true_type{});
  else                 launch(std::false_type{});
}

}  // namespace glimmer_sm8x
