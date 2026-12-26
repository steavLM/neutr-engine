// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/common/ggml_quant_kernels.cuh.
#pragma once

#include "../strata_env.h"

// -----------------------------------------------------------------------------
// CUDA sm_80 L1-Cached IQ LUTs + Wave-10 v3 Ultra-Fast Q8_1 __dp4a Kernels +
// cuBLAS FP16 Tensor Core Batched Prefill (M >= 8)
// Supports M=1 decode, M=2..5 MTP verify (100% bit-exact vs M=1!), and M=8..32
// Tensor-Core batched prefill with 100% bit-exact Strata cache transparency!
// -----------------------------------------------------------------------------

#ifdef STRATA_GPU
namespace strata {

// Multi-TU opt-in: define STRATA_QUANT_GLOBALS_EXTERN in secondary .cu TUs and
// STRATA_QUANT_GLOBALS_DEFINE in exactly one .cu TU to share one definition of
// d_kvalues_iq4nl, d_iq3xxs_grid, d_iq3s_grid, d_iq2s_grid, and g_strata_ws_ctr.
// When neither macro is defined, defaults to single-TU definitions (legacy behavior).
// Note: init_cuda_iq_tables() uses `static bool initialized`, which is single-instance
// process-wide under STRATA_QUANT_GLOBALS_DEFINE and per-TU in legacy single-TU mode.
#if defined(STRATA_QUANT_GLOBALS_EXTERN) && defined(STRATA_QUANT_GLOBALS_DEFINE)
#  error "Define at most one of STRATA_QUANT_GLOBALS_EXTERN or STRATA_QUANT_GLOBALS_DEFINE."
#elif defined(STRATA_QUANT_GLOBALS_EXTERN)
extern __device__ int8_t   d_kvalues_iq4nl[16];
extern __device__ uint32_t d_iq3xxs_grid[256];
extern __device__ uint32_t d_iq3s_grid[512];
extern __device__ uint64_t d_iq2s_grid[1024];

extern void init_cuda_iq_tables();
#elif defined(STRATA_QUANT_GLOBALS_DEFINE)
__device__ int8_t   d_kvalues_iq4nl[16];
__device__ uint32_t d_iq3xxs_grid[256];
__device__ uint32_t d_iq3s_grid[512];
__device__ uint64_t d_iq2s_grid[1024];

void init_cuda_iq_tables();
void init_cuda_iq_tables() {
  static bool initialized = false;
  if (initialized) return;
  cudaMemcpyToSymbol(d_kvalues_iq4nl, k_kvalues_iq4nl, sizeof(k_kvalues_iq4nl));
  cudaMemcpyToSymbol(d_iq3xxs_grid, k_iq3xxs_grid, sizeof(k_iq3xxs_grid));
  cudaMemcpyToSymbol(d_iq3s_grid, k_iq3s_grid, sizeof(k_iq3s_grid));
  cudaMemcpyToSymbol(d_iq2s_grid, k_iq2s_grid, sizeof(k_iq2s_grid));
  initialized = true;
}
#else
__device__ int8_t   d_kvalues_iq4nl[16];
__device__ uint32_t d_iq3xxs_grid[256];
__device__ uint32_t d_iq3s_grid[512];
__device__ uint64_t d_iq2s_grid[1024];

static inline void init_cuda_iq_tables() {
  static bool initialized = false;
  if (initialized) return;
  cudaMemcpyToSymbol(d_kvalues_iq4nl, k_kvalues_iq4nl, sizeof(k_kvalues_iq4nl));
  cudaMemcpyToSymbol(d_iq3xxs_grid, k_iq3xxs_grid, sizeof(k_iq3xxs_grid));
  cudaMemcpyToSymbol(d_iq3s_grid, k_iq3s_grid, sizeof(k_iq3s_grid));
  cudaMemcpyToSymbol(d_iq2s_grid, k_iq2s_grid, sizeof(k_iq2s_grid));
  initialized = true;
}
#endif

// Fast 1-byte Q8_1 OR 15-bit dual-byte Q8x2 activation matrix (32-elem blocks: d = amax/127, s = exact FP32 sum32)
// When q_lo == nullptr: standard 8-bit Q8_1 (exact llama.cpp / Strata activation precision).
// When q_lo != nullptr: 15-bit dual-byte Q8x2 (252x tighter, proved in SpeculativeStrata.lean!).
struct Q8_1Mat {
  int8_t* q;       // [M, cols] (high byte q_hi)
  int8_t* q_lo;    // [M, cols] (low residual byte q_lo; nullptr => 8-bit Q8_1)
  float2* ds32;    // [M, cols / 32] (.x = d, .y = exact FP32 sum32)
  int32_t cols;
};

// Dynamic NVFP4 activation matrix (16-elem E2M1 blocks + UE4M3 block scales + per-row FP32 scale_2)
struct NVFP4Mat {
  uint8_t* q;      // [M, cols / 2] packed E2M1 nibbles (low nibble = even col)
  uint8_t* sc;     // [M, cols / 16] UE4M3 block-16 scales
  float*   s2;     // [M] per-row global scale_2 = amax / (6.0 * 448.0)
  int32_t  cols;
};

__device__ __forceinline__ uint8_t float_to_fp8_e4m3_dev(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
#else
  if (!(v > 0.0f)) return 0u;
  if (v >= 448.0f) return 0x7Eu;
  if (v < 0.015625f) {
    int m = __float2int_rn(v * 512.0f);
    if (m < 0) m = 0;
    if (m > 7) m = 7;
    return static_cast<uint8_t>(m);
  }
  uint32_t bits = __float_as_uint(v);
  int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 7;
  uint32_t mant = (bits >> 19) & 0xFu;  // 3 bits + 1 round bit
  uint32_t m3 = (mant + 1u) >> 1;
  if (m3 >= 8u) { m3 = 0u; exp += 1; }
  if (exp <= 0) return 0u;
  if (exp >= 15) return 0x7Eu;
  return static_cast<uint8_t>((exp << 3) | (m3 & 7u));
#endif
}

__device__ __forceinline__ uint8_t float_to_e2m1_nib_sw(float v) {
  const uint8_t sgn = (v < 0.0f) ? 8u : 0u;
  const float a = fabsf(v);
  uint8_t code;
  if (a < 0.25f)      code = 0u;
  else if (a < 0.75f) code = 1u;
  else if (a < 1.25f) code = 2u;
  else if (a < 1.75f) code = 3u;
  else if (a < 2.50f) code = 4u;
  else if (a < 3.50f) code = 5u;
  else if (a < 5.00f) code = 6u;
  else                code = 7u;
  return sgn | code;
}

__device__ __forceinline__ uint8_t float2_to_fp4x2_dev(float v_lo, float v_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  return static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v_lo, v_hi), __NV_E2M1, cudaRoundNearest));
#else
  return static_cast<uint8_t>(float_to_e2m1_nib_sw(v_lo) | (float_to_e2m1_nib_sw(v_hi) << 4));
#endif
}

__device__ __forceinline__ __half fp8_e4m3_to_half_sm80(uint8_t b) {
  const uint32_t s = b;
  const uint32_t raw = ((s & 0x80u) << 8) | ((s & 0x7Fu) << 7);
  const uint32_t nan_m = (((s & 0x7Fu) + 1u) >> 7) - 1u;  // 0 for 0x7F/0xFF (matches fp8_e4m3_to_fp32 -> 0.0f)
  uint32_t out = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(raw), "r"(0x5C005C00u));
#else
  const __half h = __float2half_rn(fp8_e4m3_to_fp32(b));
  out = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h));
#endif
  const uint16_t h16 = static_cast<uint16_t>(out & (nan_m & 0xFFFFu));
  return *reinterpret_cast<const __half*>(&h16);
}

__device__ __forceinline__ __half2 fp8x2_e4m3_to_h2_sm80(uint16_t sc2) {
  const uint32_t s = static_cast<uint32_t>(sc2);
  const uint32_t raw = ((s & 0x0080u) << 8)  | ((s & 0x007Fu) << 7) |
                       ((s & 0x8000u) << 16) | ((s & 0x7F00u) << 15);
  const uint32_t n0 = (((s & 0x7Fu) + 1u) >> 7) - 1u;
  const uint32_t n1 = ((((s >> 8) & 0x7Fu) + 1u) >> 7) - 1u;
  const uint32_t mask = (n0 & 0x0000FFFFu) | (n1 & 0xFFFF0000u);
  uint32_t out = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(raw), "r"(0x5C005C00u));
#else
  const __half2 h2 = __floats2half2_rn(
      fp8_e4m3_to_fp32(static_cast<uint8_t>(s & 0xFFu)),
      fp8_e4m3_to_fp32(static_cast<uint8_t>(s >> 8)));
  out = *reinterpret_cast<const uint32_t*>(&h2);
#endif
  out &= mask;
  return *reinterpret_cast<const __half2*>(&out);
}

__device__ __forceinline__ __half fp8_e4m3_to_half_dev(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  return __half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return fp8_e4m3_to_half_sm80(b);
#else
  return __float2half_rn(fp8_e4m3_to_fp32(b));
#endif
}

__device__ __forceinline__ __half2 fp4x2_to_h2_dev(uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  return __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte), __NV_E2M1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  // Zero-LUT fallback exact bit-placement: E2M1 [S,e1,e0,m0] -> E4M3 [S,0,0,e1,e0,m0,0,0] == exact value * 2^-6!
  const uint32_t b = byte;
  const uint32_t fp8x2 = ((b << 2) & 0x001Cu) | ((b << 4) & 0x0080u) |
                         ((b << 6) & 0x1C00u) | ((b << 8) & 0x8000u);
  const __half2 h2 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(fp8x2), __NV_E4M3));
  return __hmul2(h2, __float2half2_rn(64.0f));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // Zero-LUT branchless sm_80..88 exact bit-placement: E2M1 [S,e1,e0,m0] -> FP16 [S,0,0,0,e1,e0,m0,0..0] == exact value * 2^-14!
  const uint32_t b = byte;
  const uint32_t raw = ((b & 0x08u) << 12) | ((b & 0x07u) << 9) |
                       ((b & 0x80u) << 24) | ((b & 0x70u) << 21);
  uint32_t out = 0u;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(raw), "r"(0x74007400u));
  return *reinterpret_cast<const __half2*>(&out);
#else
  return __floats2half2_rn(e2m1_nibble_to_fp32(byte & 0x0Fu), e2m1_nibble_to_fp32(byte >> 4));
#endif
}

__device__ __forceinline__ float2 fp4x2_to_f2_dev(uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte), __NV_E2M1);
  return __half22float2(__half2(hr));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  return __half22float2(fp4x2_to_h2_dev(byte));
#else
  return make_float2(e2m1_nibble_to_fp32(byte & 0x0Fu), e2m1_nibble_to_fp32(byte >> 4));
#endif
}

// Paired scale-folded zero-LUT portable fallback helpers:
// Folds the 2^6 E4M3 subnormal shift ONCE into the per-16-elem block scale (<= 448*64 = 28672 <= 65504 FP16 max, exact!),
// eliminating ALL constant-cache LUT stalls AND all per-byte *64 multiplies. Native HW path active on sm_120a/sm_121a (Blackwell).
__device__ __forceinline__ __half2 fp8_scale_to_h2_for_fp4(uint8_t sc_byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && __CUDA_ARCH__ < 1000
  return __hmul2(__half2half2(fp8_e4m3_to_half_dev(sc_byte)), __float2half2_rn(64.0f));
#else
  return __half2half2(fp8_e4m3_to_half_dev(sc_byte));
#endif
}

// Packed 2-block FP8 E4M3 -> 2x __half2 scale broadcast (1 CVT.F16x2.E4M3x2 on sm_89+/sm_120a+,
// branchless zero-LUT bitwise mul.rn.f16x2 on sm_80..88, scalar fallback on <sm_80 / HIP).
__device__ __forceinline__ void b32_fp8x2_scale_to_h2_pair(
    uint16_t sc2, __half2& hs_even, __half2& hs_odd) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  const __half2 pair = __half2(__nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(sc2), __NV_E4M3));
  hs_even = __low2half2(pair);
  hs_odd  = __high2half2(pair);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const __half2 pair = __hmul2(
      __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(sc2), __NV_E4M3)),
      __float2half2_rn(64.0f));
  hs_even = __low2half2(pair);
  hs_odd  = __high2half2(pair);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const __half2 pair = fp8x2_e4m3_to_h2_sm80(sc2);
  hs_even = __low2half2(pair);
  hs_odd  = __high2half2(pair);
#else
  hs_even = fp8_scale_to_h2_for_fp4(static_cast<uint8_t>(sc2 & 0xFFu));
  hs_odd  = fp8_scale_to_h2_for_fp4(static_cast<uint8_t>(sc2 >> 8));
#endif
}

__device__ __forceinline__ __half2 fp4x2_to_h2_for_scale(uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && __CUDA_ARCH__ < 1000
  const uint32_t b = byte;
  const uint32_t fp8x2 = ((b << 2) & 0x001Cu) | ((b << 4) & 0x0080u) |
                         ((b << 6) & 0x1C00u) | ((b << 8) & 0x8000u);
  return __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(fp8x2), __NV_E4M3));
#else
  return fp4x2_to_h2_dev(byte);
#endif
}

__device__ __forceinline__ float fp8_scale_to_f32_for_fp4(uint8_t sc_byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && __CUDA_ARCH__ < 1000
  return fp8_e4m3_to_fp32(sc_byte) * 64.0f;
#else
  return fp8_e4m3_to_fp32(sc_byte);
#endif
}

// 4-byte SIMD unpack of 8 NVFP4 nibbles -> 4x __half2 (scaled by 2^-6 on sm_89..sm_99, 1.5 ops/weight, ZERO LUT!)
__device__ __forceinline__ void dequant_nvfp4_u32_to_h2x4_for_scale(
    uint32_t q, __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && __CUDA_ARCH__ < 1000
  const uint32_t fe  = ((q << 2) & 0x1C1C1C1Cu) | ((q << 4) & 0x80808080u);
  const uint32_t fo  = ((q >> 2) & 0x1C1C1C1Cu) | (q & 0x80808080u);
  const uint32_t p01 = __byte_perm(fe, fo, 0x5140u);
  const uint32_t p23 = __byte_perm(fe, fo, 0x7362u);
  h0 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p01), __NV_E4M3));
  h1 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p01 >> 16), __NV_E4M3));
  h2 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p23), __NV_E4M3));
  h3 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p23 >> 16), __NV_E4M3));
#else
  h0 = fp4x2_to_h2_dev(static_cast<uint8_t>(q));
  h1 = fp4x2_to_h2_dev(static_cast<uint8_t>(q >> 8));
  h2 = fp4x2_to_h2_dev(static_cast<uint8_t>(q >> 16));
  h3 = fp4x2_to_h2_dev(static_cast<uint8_t>(q >> 24));
#endif
}

__device__ __forceinline__ void dequant_nvfp4_u2_h2_fast(uint2 qw, __half2 w[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && __CUDA_ARCH__ < 1000
  const __half2 c64 = __float2half2_rn(64.0f);
  dequant_nvfp4_u32_to_h2x4_for_scale(qw.x, w[0], w[1], w[2], w[3]);
  dequant_nvfp4_u32_to_h2x4_for_scale(qw.y, w[4], w[5], w[6], w[7]);
  w[0] = __hmul2(w[0], c64); w[1] = __hmul2(w[1], c64); w[2] = __hmul2(w[2], c64); w[3] = __hmul2(w[3], c64);
  w[4] = __hmul2(w[4], c64); w[5] = __hmul2(w[5], c64); w[6] = __hmul2(w[6], c64); w[7] = __hmul2(w[7], c64);
#else
  w[0] = fp4x2_to_h2_dev(static_cast<uint8_t>(qw.x));
  w[1] = fp4x2_to_h2_dev(static_cast<uint8_t>(qw.x >> 8));
  w[2] = fp4x2_to_h2_dev(static_cast<uint8_t>(qw.x >> 16));
  w[3] = fp4x2_to_h2_dev(static_cast<uint8_t>(qw.x >> 24));
  w[4] = fp4x2_to_h2_dev(static_cast<uint8_t>(qw.y));
  w[5] = fp4x2_to_h2_dev(static_cast<uint8_t>(qw.y >> 8));
  w[6] = fp4x2_to_h2_dev(static_cast<uint8_t>(qw.y >> 16));
  w[7] = fp4x2_to_h2_dev(static_cast<uint8_t>(qw.y >> 24));
#endif
}

// Native Blackwell GeForce/GB10 (sm_120a/sm_121a) Block-Scaled NVFP4 Tensor Core MMA:
// D[16,8] += (A[16,64] * SFA) @ (B[64,8] * SFB) in ONE single instruction!
// Warp-level mma.sync.kind::mxf4nvf4 active on sm_120a (RTX 5090) and sm_121a (DGX Spark GB10).
__device__ __forceinline__ void mma_m16n8k64_nvfp4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ int dp4a_s8(uint32_t a, uint32_t b, int c) {
  return __dp4a(static_cast<int>(a), static_cast<int>(b), c);
}

__device__ __forceinline__ float combine_q8x2_i32(int si_hi, int si_lo) {
  return fmaf(static_cast<float>(si_lo), kQ8x2InvLo, static_cast<float>(si_hi));
}

__device__ __forceinline__ uint16_t ldg_u16(const uint8_t* p) {
  return __ldg(reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ uint32_t ldg_u32(const uint8_t* p) {
  const uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(p));
  const uint16_t hi = __ldg(reinterpret_cast<const uint16_t*>(p + 2));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint32_t ldg_u32_4a(const uint8_t* p) {
  return __ldg(reinterpret_cast<const uint32_t*>(p));
}

// V9 Portable Streaming Weight-Load Helpers (sm_80+ L1::evict_first + L2::256B prefetch; RDNA 3.5 nontemporal!)
__device__ __forceinline__ uint4 ldg_cs_u4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint4 v;
  asm("ld.global.nc.L1::evict_first.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
#elif defined(__HIP_DEVICE_COMPILE__)
  return strata_hip_ldg_cs_u128(p);
#else
  return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}

__device__ __forceinline__ float4 ldg_cs_f4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  float4 v;
  asm("ld.global.nc.L1::evict_first.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
#elif defined(__HIP_DEVICE_COMPILE__)
  uint4 u = strata_hip_ldg_cs_u128(p);
  float4 f;
  memcpy(&f, &u, sizeof(f));
  return f;
#else
  return __ldg(reinterpret_cast<const float4*>(p));
#endif
}

__device__ __forceinline__ uint2 ldg_cs_u2(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint2 v;
  asm("ld.global.nc.L1::evict_first.v2.u32 {%0,%1}, [%2];"
      : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
#elif defined(__HIP_DEVICE_COMPILE__)
  return strata_hip_ldg_cs_u64(p);
#else
  return __ldg(reinterpret_cast<const uint2*>(p));
#endif
}

__device__ __forceinline__ uint16_t ldg_cs_u16(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint16_t v;
  asm("ld.global.nc.L1::evict_first.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
#else
  return __ldg(reinterpret_cast<const uint16_t*>(p));
#endif
}

__device__ __forceinline__ uint8_t ldg_cs_u8(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t v;
  asm("ld.global.nc.L1::evict_first.u8 %0, [%1];" : "=r"(v) : "l"(p));
  return static_cast<uint8_t>(v);
#else
  return __ldg(reinterpret_cast<const uint8_t*>(p));
#endif
}

// V9 Asynchronous 16B Contiguous SMEM Staging (L2::256B burst prefetch, bypasses L1 -> 95-100% empirical STREAM!)
__device__ __forceinline__ void cp_async_cg_16_l2(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(s_addr), "l"(gmem_ptr));
#else
  *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

// Asynchronous 16B L1-cached SMEM load with hardware zero-fill when src_bytes == 0 (for hot x_h tiles).
__device__ __forceinline__ void cp_async_ca_16_z(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(s_addr), "l"(gmem_ptr), "r"(src_bytes));
#else
  if (src_bytes > 0) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
  else               *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async_commit_v9() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_v9() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// V9 Self-Resetting Persistent Work-Stealing Tile Counter (100% CUDA-Graph safe, 0 extra launches, 0 SM tail waves!)
// Per-rank 8-int stride (8 ranks x 8 ints = 64 ints) so concurrent multi-rank EP=2/4/8 streams on one GPU never race!
#if defined(STRATA_QUANT_GLOBALS_EXTERN)
extern __device__ int32_t g_strata_ws_ctr[64];
#else
__device__ int32_t g_strata_ws_ctr[64] = {0};
#endif

// Opt-in CTA cap for k_shexp_gu_p6_f16in_r8_ks4 (0 = legacy full grid; 1..128 = grid-stride row-tile cap).
#if defined(STRATA_QUANT_GLOBALS_EXTERN)
extern __device__ int32_t g_shexp_cta_cap;
#else
__device__ int32_t g_shexp_cta_cap = 0;
#endif

static inline int32_t strata_shexp_cta_cap() {
  static const int32_t v = []() {
    const char* ev = getenv("STRATA_SHEXP_CTA_CAP");
    if (ev && ev[0]) {
      const int32_t x = atoi(ev);
      if (x <= 0) return 0;
      return (x > 128) ? 128 : x;
    }
    return 0;
  }();
  return v;
}

static inline void strata_sync_shexp_cta_cap(cudaStream_t stream = nullptr) {
#ifndef STRATA_HIP_AMD
  const int32_t cap = strata_shexp_cta_cap();
  if (cap <= 0) return;
  static int s_synced_dev = -1;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return;
  if (s_synced_dev == dev) return;
  static int32_t s_cap_val = 0;
  s_cap_val = cap;
  if (stream != nullptr) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) return;
    if (cudaMemcpyToSymbolAsync(g_shexp_cta_cap, &s_cap_val, sizeof(s_cap_val), 0,
                                cudaMemcpyHostToDevice, stream) == cudaSuccess) {
      s_synced_dev = dev;
    } else {
      (void)cudaGetLastError();
    }
    return;
  }
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool exchanged = (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
  const cudaError_t err = cudaMemcpyToSymbol(g_shexp_cta_cap, &s_cap_val, sizeof(s_cap_val), 0,
                                             cudaMemcpyHostToDevice);
  if (exchanged) (void)cudaThreadExchangeStreamCaptureMode(&mode);
  if (err == cudaSuccess) s_synced_dev = dev;
  else (void)cudaGetLastError();
#else
  (void)stream;
#endif
}

static inline int32_t& strata_ws_rank_slot() {
  thread_local int32_t slot = 0;
  return slot;
}

__device__ __forceinline__ int grab_ws_tile(int32_t* ctr, int* s_tile) {
  __syncthreads();
  if (threadIdx.x == 0) *s_tile = atomicAdd(&ctr[0], 1);
  __syncthreads();
  return *s_tile;
}

__device__ __forceinline__ void finish_ws_tile(int32_t* ctr) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(&ctr[1], 1) == static_cast<int32_t>(gridDim.x) - 1) {
      ctr[0] = 0;
      ctr[1] = 0;
    }
  }
}

static inline int32_t strata_cuda_num_sms() {
  static int32_t cached = 0;
  if (cached <= 0) {
    int dev = 0, sms = 48;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    }
    cached = (sms > 0) ? sms : 48;
    strata_sync_shexp_cta_cap(nullptr);
  }
  return cached;
}

static inline int strata_balanced_grid(int tot_tiles, int target_ctas) {
  if (tot_tiles <= target_ctas) return tot_tiles;
  const int waves = (tot_tiles + target_ctas - 1) / target_ctas;
  return (tot_tiles + waves - 1) / waves;
}

static inline int32_t strata_cuda_l2_cache_bytes() {
#ifndef STRATA_HIP_AMD
  static int32_t cached = -1;
  if (cached < 0) {
    int dev = 0, l2 = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) == cudaSuccess &&
        l2 > 0) {
      cached = l2;
    } else {
      cached = 0;
    }
  }
  return cached;
#else
  return 0;
#endif
}

static inline int32_t strata_cuda_max_optin_smem() {
  static int32_t cached = 0;
  if (cached <= 0) {
    int dev = 0, optin = 49152;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    }
    cached = (optin > 0) ? optin : 49152;
  }
  return cached;
}

static inline int32_t strata_cuda_cc_major_minor() {
#ifndef STRATA_HIP_AMD
  static int32_t cached = -1;
  if (cached < 0) {
    int dev = 0, maj = 0, minv = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&minv, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
      cached = maj * 10 + minv;
    } else {
      cached = 0;
    }
  }
  return cached;
#else
  return 0;
#endif
}

// Fuse k_moe_group_entries into M=2..8 router softmax+topk (-40 launches/rd).
// Auto-ON on sm_120a (RTX 5090), sm_89 (RTX 4090), and sm_86 (RTX 3090);
// kill-switch STRATA_NO_FUSE_ROUTER_GROUP=1; override STRATA_FUSE_ROUTER_GROUP=0|1.
static inline bool strata_fuse_router_group_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* no = getenv("STRATA_NO_FUSE_ROUTER_GROUP"); no && atoi(no) != 0) return false;
    if (const char* ev = getenv("STRATA_FUSE_ROUTER_GROUP"); ev && ev[0]) return atoi(ev) != 0;
    const int32_t cc = strata_cuda_cc_major_minor();
    return cc == 120 || cc == 89 || cc == 86;
  }();
  return on;
#else
  return false;
#endif
}

// Batched M=2..16 fused BF16/Planar-P5 router GEMM + softmax + top-K + group epilogue.
// v12 5090: default ON strictly gates the 64-CTA R=4 coop d64 kernel (7.53 us, 0ULP_EXACT, -0.274 ms/r) for Qwen4 P5 M=2..8 do_grp.
// Kill-switch STRATA_NO_ROUTER_FUSE_GEMM_BATCH=1; override STRATA_ROUTER_FUSE_GEMM_BATCH=0|1 (legacy fallback requires explicit =1).
static inline bool strata_router_fuse_gemm_batch_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* no = getenv("STRATA_NO_ROUTER_FUSE_GEMM_BATCH"); no && atoi(no) != 0) return false;
    if (const char* ev = getenv("STRATA_ROUTER_FUSE_GEMM_BATCH"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return on;
#else
  return false;
#endif
}

static inline bool strata_router_fuse_gemm_batch_explicit_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* no = getenv("STRATA_NO_ROUTER_FUSE_GEMM_BATCH"); no && atoi(no) != 0) return false;
    if (const char* ev = getenv("STRATA_ROUTER_FUSE_GEMM_BATCH"); ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return on;
#else
  return false;
#endif
}

// v13 5090: piggyback ssm_beta+alpha BF16 rows onto dr_p6_r32_ks1_ef wave-3 idle SM slots (-0.160 ms/r).
// Override STRATA_GDN_FUSE_BA_DR=0|1.
static inline bool strata_gdn_fuse_ba_dr_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_GDN_FUSE_BA_DR"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return on;
#else
  return false;
#endif
}

// v12 5090: b=512 on k_moe_shexp_hc_combine_rmsnorm_f4 (4.63 -> 2.91 us, 1.59x, KL=0).
// Override STRATA_SHEXP_HC_COMB_B512=0|1.
static inline bool strata_shexp_hc_comb_b512_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_SHEXP_HC_COMB_B512"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return on;
#else
  return false;
#endif
}

// Wave-capped persistent grid_cp.y for cp2_direct GU/Down (M=2..16).
// Eliminates empty CTAs & 1.5-wave tails on sm_120a (170 SMs), sm_89 (128 SMs), and sm_86 (82 SMs);
// kill-switch STRATA_NO_CP2_CAP=1, overrides STRATA_CP2_GU_MULT / STRATA_CP2_DN_MULT (0 = uncapped).
static inline int32_t strata_cp2_grid_y_cap(int32_t max_groups, int32_t r_tiles, bool is_down, int32_t m_tok) {
  if (max_groups <= 1 || r_tiles <= 0) return max_groups;
#ifndef STRATA_HIP_AMD
  static const bool disabled = (getenv("STRATA_NO_CP2_CAP") && atoi(getenv("STRATA_NO_CP2_CAP")) != 0);
  if (disabled) return max_groups;
  static const int32_t gu_mult_env = []() {
    const char* ev = getenv("STRATA_CP2_GU_MULT");
    return (ev && ev[0]) ? atoi(ev) : -1;
  }();
  static const int32_t dn_mult_env = []() {
    const char* ev = getenv("STRATA_CP2_DN_MULT");
    return (ev && ev[0]) ? atoi(ev) : -1;
  }();
  const int32_t env_mult = is_down ? dn_mult_env : gu_mult_env;
  int32_t mult = 0;
  if (env_mult >= 0) {
    mult = env_mult;
  } else if (m_tok >= 2 && m_tok <= 16) {
    const int32_t cc = strata_cuda_cc_major_minor();
    if (cc == 120 || cc == 89 || cc == 86) {
      mult = is_down ? 3 : 2;
    }
  }
  if (mult <= 0) return max_groups;
  const int32_t target_ctas = mult * strata_cuda_num_sms();
  int32_t cap = target_ctas / r_tiles;
  if (cap < 1) cap = 1;
  return (cap < max_groups) ? cap : max_groups;
#else
  (void)m_tok;
  return max_groups;
#endif
}

// Fine-grained 8-row/CTA dense NVFP4 GEMV SM fill for M<=8 on sm_86+ >=80-SM GPUs (3090/4090/5090).
// Default ON for sms >= 80 && cc >= 86; override STRATA_DENSE_8ROW=0|1.
static inline bool strata_dense_8row_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_DENSE_8ROW"); ev && ev[0]) return atoi(ev) != 0;
    const int32_t cc = strata_cuda_cc_major_minor();
    return strata_cuda_num_sms() >= 80 && cc >= 86;
  }();
  return on;
#else
  return false;
#endif
}

// 4-warp cooperative K-split R=8 Planar-P6 dense GEMV for M<=8 (ssm_out, attn_o) & R=16 multi-matrix (qkv+gate, q+k+v).
// Default ON for sms >= 80 && cc >= 86; override STRATA_DENSE_KS4=0|1.
static inline bool strata_dense_ks4_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_DENSE_KS4"); ev && ev[0]) return atoi(ev) != 0;
    const int32_t cc = strata_cuda_cc_major_minor();
    return strata_cuda_num_sms() >= 80 && cc >= 86;
  }();
  return on;
#else
  return false;
#endif
}

// Balanced exact-row grid for k_gemm_nvfp4_p6_f16in_r8_ks4 (e.g. 340 CTAs on 170 SMs, 328 on 82 SMs, 256 on 128 SMs).
// Default ON; override STRATA_DENSE_KS4_BAL=0|1.
static inline bool strata_dense_ks4_bal_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_DENSE_KS4_BAL"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return on;
#else
  return false;
#endif
}

// Extend balanced exact-row grid for k_gemm_nvfp4_f16in_r8_ks4_t down to r0 >= 256 (conv_proj 512, sel_hid_w 256).
// Default ON (1); override STRATA_DR_BAL_SMALL=0|1.
static inline bool strata_dr_bal_small_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_DR_BAL_SMALL"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return on;
#else
  return false;
#endif
}

// 4-warp cooperative K-split R=16 multi-matrix Planar-P6 dense GEMV for M<=8 (ssm_qkv+gate, attn_q+k+v).
// Default ON (when STRATA_DENSE_KS4=1); override STRATA_DENSE_MULTI_KS4=0|1.
static inline bool strata_dense_multi_ks4_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_DENSE_MULTI_KS4"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return on;
#else
  return false;
#endif
}

// V7 dense ks4 extensions: non-P6 ks4 (DF2 per-row s2), cols>=512 ks4 (shexp_down), and NT=2 (M=9..16) ks4/HALF_R/WARPS=2.
// Default ON (when STRATA_DENSE_KS4=1); override STRATA_V7_DENSE_KS4=0|1.
static inline bool strata_v7_dense_ks4_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_V7_DENSE_KS4"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return on;
#else
  return false;
#endif
}

// Dense GDN/Attn L2::evict_first policy: default OFF (plain cp.async.cg.L2::256B avoids premature
// eviction across concurrent resident waves); opt-in STRATA_DENSE_EVICT_FIRST=1.
static inline bool strata_dense_evict_first_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* no = getenv("STRATA_NO_DENSE_EVICT_FIRST"); no && atoi(no) != 0) return false;
    if (const char* ev = getenv("STRATA_DENSE_EVICT_FIRST"); ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return on;
#else
  return false;
#endif
}

// Direct-register row-parallel exact W4A16 m16n8k16 dense NVFP4 kernels (R=64 KS=8 for 4096->2048,
// R=32 KS=1 EF for 2048->8192..16384; keeps shexp_down 512->2048 on r8_ks4).
// Default ON for sms >= 80 && cc >= 86 (includes 82-SM RTX 3090 + fused ssm_beta+alpha piggyback); override STRATA_DENSE_DR_P6=0|1.
static inline bool strata_dense_dr_p6_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_DENSE_DR_P6"); ev && ev[0]) return atoi(ev) != 0;
    const int32_t cc = strata_cuda_cc_major_minor();
    return strata_cuda_num_sms() >= 80 && cc >= 86;
  }();
  return on;
#else
  return false;
#endif
}

// V14-B / v14.1: Opt-in R=16, b=32 KS=1 path for k_gemm_multi_nvfp4_dr_p6_r32_ks1_ef (768 CTAs / 832 w/ HAS_BA).
// Default OFF (R=32, b=64 2-warp/CTA default); opt-in via STRATA_DENSE_DR_P6_R16=1.
static inline bool strata_dense_dr_p6_r16_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_DENSE_DR_P6_R16"); ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return on;
#else
  return false;
#endif
}

// V15: DR-P6 R64/R32/R16 KS configuration selector (STRATA_DR_P6_R64_CFG=0..5).
//   0: R=64, KS=8, b=128 (256 CTAs @ rows=2048)
//   1: R=32, KS=8, b=64  (512 CTAs @ rows=2048, 3.01 CTAs/SM, 6 warps/SM) [DEFAULT]
//   2: R=16, KS=4, b=32  (512 CTAs @ rows=2048, 3.01 CTAs/SM, 0 __syncthreads())
//   3: R=16, KS=2, b=32  (256 CTAs @ rows=2048)
//   4: R=16, KS=1, b=32  (128 CTAs @ rows=2048, zero y_tmp / zero atomics)
//   5: R=12, KS=2, b=32  (342 CTAs @ rows=2048, 2.01 waves on 170 SMs; non-HC-fused only)
static inline int strata_dr_p6_r64_cfg() {
#ifndef STRATA_HIP_AMD
  static const int v = []() {
    if (const char* ev = getenv("STRATA_DR_P6_R64_CFG"); ev && ev[0]) {
      const int c = atoi(ev);
      if (c >= 0 && c <= 5) return c;
    }
    return 1;
  }();
  return v;
#else
  return 0;
#endif
}

// V15: Opt-in red.relaxed.gpu.global.add.f32 + plain 0.0f store in DR-P6 (STRATA_DR_P6_R64_RED=1).
// Default OFF (0) uses non-atomic deterministic y_tmp[ks] with ascending ks=0..KS-1 sum (0.000000 KL, 0 zeroing).
static inline bool strata_dr_p6_r64_red_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_DR_P6_R64_RED"); ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return on;
#else
  return false;
#endif
}

// V15: Fuse k_hc_combine_rmsnorm_f4_batch into DR-P6 s_last epilogue.
// Default OFF (0): single-straggler-CTA Pass 2 serialized all M*hc rows onto 1x 64-thr SM (114.29 us vs 12.66 us unfused).
// Override STRATA_NO_DR_P6_HC_FUSE=1 / STRATA_DR_P6_HC_FUSE=0|1.
static inline bool strata_dr_p6_hc_fuse_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* no = getenv("STRATA_NO_DR_P6_HC_FUSE"); no && atoi(no) != 0) return false;
    if (const char* ev = getenv("STRATA_DR_P6_HC_FUSE"); ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return on;
#else
  return false;
#endif
}

// V15: k_gemm_multi_nvfp4_dr_p6_r32_ks1_ef V2 (HAS_BA at bx=0..31 + single-pass acc_b[NT*8] + k_abs+128 q0/q8 prefetch).
// Default OFF (0); override STRATA_DR_P6_R32_V2=0|1.
static inline bool strata_dr_p6_r32_v2_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_DR_P6_R32_V2"); ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return on;
#else
  return false;
#endif
}

// Opt-in V2=true (k_abs+128 q0_n/q8_n prefetch) strictly for !HAS_BA in k_gemm_multi_nvfp4_dr_p6_r32_ks1_ef.
// Default OFF (0); override STRATA_DR_P6_V2_NOBA=0|1.
static inline bool strata_dr_p6_v2_noba_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_DR_P6_V2_NOBA"); ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return on;
#else
  return false;
#endif
}

// v15.4: Independent Wave-1 HAS_BA placement (bx < b_ba) without V2's acc_b[16]/q0_n reg bloat.
// Default OFF (0); override STRATA_DR_P6_W1_BA=0|1.
static inline bool strata_dr_p6_w1_ba_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_DR_P6_W1_BA"); ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return on;
#else
  return false;
#endif
}

// V15: Widen DR-P6 R32/R16 KS=1 dispatcher to tot_rows>16384 (shortlist/full lm_head), NT<=4 (M<=32), M==1, and DF2 shapes (cols>=2048).
// Default ON (1); override STRATA_DR_P6_R32_WIDE=0|1.
static inline bool strata_dr_p6_r32_wide_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_DR_P6_R32_WIDE"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return on;
#else
  return false;
#endif
}

// V15: Default OFF for wide HC combine (V15.1: <512> 4.14 us beats wide_batch 4.97 us); kill-switch STRATA_NO_WIDE_HC_COMBINE=1, override STRATA_WIDE_HC_COMBINE=0|1.
static inline bool strata_wide_hc_combine_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* no = getenv("STRATA_NO_WIDE_HC_COMBINE"); no && atoi(no) != 0) return false;
    if (const char* ev = getenv("STRATA_WIDE_HC_COMBINE"); ev && ev[0]) return atoi(ev) != 0;
    return false;  // V15.1: live nsys showed <512> 4.14 us beats wide_batch 4.97 us (-17%)
  }();
  return on;
#else
  return false;
#endif
}

// V15: b=512 on k_hc_combine_rmsnorm_f4_batch_t (matches STRATA_SHEXP_HC_COMB_B512); override STRATA_HC_COMB_B512=0|1.
static inline bool strata_hc_comb_b512_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_HC_COMB_B512"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return on;
#else
  return false;
#endif
}

// V15.5: Wide KS=8/4/2 routing for DR-P6 (cols >= 2048, (cols & 511) == 0, non-HC-fused) and
// r16_ks4/r8_ks4 routing for non-BA tot_rows <= 3072 (e.g. wk0/wv0/wk1/wv1).
// Default ON (1); override STRATA_DR_P6_WIDE_KS=0|1.
static inline bool strata_dr_p6_wide_ks_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_DR_P6_WIDE_KS"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return on;
#else
  return false;
#endif
}

// V16: In-CTA 8-warp K-split DR-P6 (balanced 12-13 rows/CTA on 170 SMs, 0 g_strata_dr_yk, 0 atomics, 0-ULP exact).
// Default OFF (0) (measured flat -1 us/r on 5090); opt-in via STRATA_DR_P6_INCTA_KS=1.
static inline bool strata_dr_p6_incta_ks_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_DR_P6_INCTA_KS"); ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return on;
#else
  return false;
#endif
}

// V17: Wave-balanced (2*SM on 5090, 4*SM on 3090, 2*SM on 4090) In-CTA 4-warp K-split DR-P6 for N=1024..2048, K>=3072 (ssm_out / attn_o / DF2, M<=16).
// 128 thr/CTA, <=8 rows/CTA (0% wave tail), 0 g_strata_dr_yk, 0 global atomics, 0-ULP deterministic.
// Default ON on sm_120a+ (cc >= 90) and sm_86+ >=80-SM GPUs (3090/4090); override STRATA_DR_P6_INCTA_KS4=0|1.
static inline bool strata_dr_p6_incta_ks4_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_DR_P6_INCTA_KS4"); ev && ev[0]) return atoi(ev) != 0;
    const int32_t cc = strata_cuda_cc_major_minor();
    return cc >= 90 || (strata_cuda_num_sms() >= 80 && cc >= 86);
  }();
  return on;
#else
  return false;
#endif
}

// V17.1: Wave-balanced in-CTA K-split multi-matrix DR-P6 (wb_ks2 R<=16 b=64 for tot_rows in (3072, 16384],
// wb_ks4 R<=8 b=128 for multi-matrix tot_rows in [512, 3072]): exact mult*sms CTAs (0% wave tail),
// Wave-1 HAS_BA with pre-PDL weight loads, split-issue non-blocking scale prefetch, 0 global atomics.
// Default OFF (opt-in STRATA_DR_P6_MULTI_WB=1); targets sm_120a+ and sm_86+ >=80-SM GPUs (3090/4090).
static inline bool strata_dr_p6_multi_wb_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_DR_P6_MULTI_WB"); ev && ev[0]) return atoi(ev) != 0;
    return false;  // [V17.2] opt-in =1 (5090 A/B regressed code 699 -> 632 & changed greedy sha)
  }();
  return on;
#else
  return false;
#endif
}

// V16: Enable R_CTA=16 (B_DIM=32) + W1_BA=true (4.89 waves = 2.1% tail vs 18.4%) + 1-step sliding 128-col
// q0/q8 + s16 register double-buffer + 2x b32_fp8x2_scale_to_h2_pair in k_gemm_multi_nvfp4_dr_p6_r32_ks1_ef.
// Default OFF (0) (measured +73 us/r slower on 5090); opt-in via STRATA_DR_P6_R16_SLIDE=1.
static inline bool strata_dr_p6_r16_slide_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_DR_P6_R16_SLIDE"); ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return on;
#else
  return false;
#endif
}

// V16: Skip P5-BF16 packing on L.ffn_gate_inp (256x2048, +7.5 MiB VRAM, 0-ULP exact) and launch
// zero-dynamic-SMEM 128x256 raw-BF16 coop router (1.00-wave on 5090, 2 rows/CTA, 4 warps/row, direct FP32 x __ldg).
// Default OFF (opt-in STRATA_ROUTER_RAW_BF16=1; p5_coop_r4_d64 wins overall on 5090).
static inline bool strata_router_raw_bf16_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_ROUTER_RAW_BF16"); ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return on;
#else
  return false;
#endif
}

// V15: Extend k_moe_router_p5_coop_r4_d64 to BM=9..16 (single weight pass, 65 KiB SMEM 2-chunk staging); override STRATA_ROUTER_P5_COOP_M16=0|1.
static inline bool strata_router_p5_coop_r4_m16_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_ROUTER_P5_COOP_M16"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return on;
#else
  return false;
#endif
}

// Fine-grained row tiling for cp2_direct MoE GU/Down at M=1..4 on sm_86+ >=80-SM GPUs (3090/4090/5090).
// Default ON for sms >= 80 && cc >= 86; override STRATA_CP2_FINE_TILE=0|1.
static inline bool strata_cp2_fine_tile_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_CP2_FINE_TILE"); ev && ev[0]) return atoi(ev) != 0;
    const int32_t cc = strata_cuda_cc_major_minor();
    return strata_cuda_num_sms() >= 80 && cc >= 86;
  }();
  return on;
#else
  return false;
#endif
}

// Minimum token count M to enter STRATA_B32_MOE_TC (default 4 on sm_120 when FUSE_SHEXP active, 8 elsewhere; testable override).
static inline int32_t strata_moe_tc_min_m() {
  static const int32_t v = []() {
    const char* ev = getenv("STRATA_MOE_TC_MIN_M");
    if (ev && ev[0]) {
      const int32_t x = atoi(ev);
      if (x >= 2 && x <= 256) return x;
    }
#ifndef STRATA_HIP_AMD
    if (strata_cuda_cc_major_minor() == 120) {
      const char* no_ev = getenv("STRATA_NO_B32_FUSE_SHEXP");
      const bool no_fuse = (no_ev && no_ev[0] && atoi(no_ev) != 0);
      const char* f_ev = getenv("STRATA_B32_FUSE_SHEXP");
      const bool exp_off = (f_ev && f_ev[0] && atoi(f_ev) == 0);
      if (!no_fuse && !exp_off) return 4;
    }
#endif
    return 8;
  }();
  return v;
}

// Fused lm_head / SLMC kill-switch: default OFF below desktop Blackwell (0 < cc < 120)
// after live sm_89 Qwen4-TURBO run showed STRATA_NO_FUSED_LM=1 cleared rep_guard loops (2 -> 0).
// Note: k_lm_head_nvfp4_f16in_fused_greedy / vec_m13 / fused_topk use pure sm_80+ PTX (no sm_120a+ PTX),
// so sm_86/sm_89 can cleanly A/B via STRATA_FUSED_LM_SM8X=1 or STRATA_FORCE_FUSED_LM=1.
// Explicit STRATA_NO_FUSED_LM=0|1 always wins; STRATA_FORCE_FUSED_LM=1 overrides <sm_120 default-OFF.
static inline bool strata_fused_lm_disabled() {
#ifndef STRATA_HIP_AMD
  static const bool off = []() {
    if (const char* ev = getenv("STRATA_NO_FUSED_LM"); ev && ev[0]) return atoi(ev) != 0;
    if (const char* f = getenv("STRATA_FORCE_FUSED_LM"); f && atoi(f) != 0) return false;
    const int32_t cc = strata_cuda_cc_major_minor();
    if (cc >= 86 && cc < 120) {
      if (const char* sm8x = getenv("STRATA_FUSED_LM_SM8X"); sm8x && sm8x[0]) return atoi(sm8x) == 0;
    }
    return (cc > 0 && cc < 120);
  }();
  return off;
#else
  static const bool off = (getenv("STRATA_NO_FUSED_LM") && atoi(getenv("STRATA_NO_FUSED_LM")) != 0);
  return off;
#endif
}

// =============================================================================
// Blackwell sm_121a FP4/FP8 PTX Primitives (0.0 KL Strictly Lossless)
// - Streaming L2::evict_first PTX loads (256-bit v8.b32 + 128-bit/64-bit cache_hint + cp.async.cg)
// - Hardware PDL (cudaLaunchAttributeProgrammaticStreamSerialization + griddepcontrol)
// - Clean env kill-switches: STRATA_NO_PDL, STRATA_NO_MOE_EVICT_FIRST,
//   STRATA_NO_FP4_PREFILL, STRATA_FP4_ACT_PREFILL (opt-in)
// =============================================================================
static inline bool strata_no_pdl() {
  // Empirical GB10 (sm_121a) ablation saw a live prefill/decode race hazard -> opt-in STRATA_PDL=1 (default OFF).
  // Early-metadata-read-before-strata_pdl_wait() hazards in m1_cp2_w8, m1_cp2_w8_r8, and grouped_cp2_direct (down)
  // are fixed; keep default OFF until re-validated via live sm_120a / sm_121a A/B.
  static const bool v = []() {
    if (const char* no_ev = getenv("STRATA_NO_PDL"); no_ev && atoi(no_ev) != 0) return true;
    const char* on_ev = getenv("STRATA_PDL");
    return !(on_ev && atoi(on_ev) != 0);
  }();
  return v;
}

static inline bool strata_no_moe_evict_first() {
  // Empirical GB10 (24 MiB L2) ablation: L2::evict_first on MoE regressed conv/code -1.3% E2E -> default OFF on <48 MiB L2.
  // Large-L2 GPUs (>=48 MiB: RTX 5090 96 MiB) auto-enable L2::evict_first so cold weights never
  // evict hot GDN state S / dense activations / KV. Override: STRATA_MOE_EVICT_FIRST=0|1 or STRATA_NO_MOE_EVICT_FIRST=1.
  static const bool v = []() {
    if (const char* no_ev = getenv("STRATA_NO_MOE_EVICT_FIRST"); no_ev && atoi(no_ev) != 0) return true;
    if (const char* on_ev = getenv("STRATA_MOE_EVICT_FIRST"); on_ev && on_ev[0]) return atoi(on_ev) == 0;
#ifndef STRATA_HIP_AMD
    return strata_cuda_l2_cache_bytes() < (48 << 20);
#else
    return true;
#endif
  }();
  return v;
}

static inline bool strata_no_fp4_prefill() {
  static const bool v = (getenv("STRATA_NO_FP4_PREFILL") && atoi(getenv("STRATA_NO_FP4_PREFILL")) != 0);
  return v;
}

static inline bool strata_fp4_act_prefill() {
  static const bool v = (getenv("STRATA_FP4_ACT_PREFILL") && atoi(getenv("STRATA_FP4_ACT_PREFILL")) != 0);
  return v;
}

static inline uint8_t strata_moe_ef_flag() {
  return strata_no_moe_evict_first() ? 0u : 1u;
}

static inline bool strata_pdl_hw_supported() {
#if !defined(STRATA_HIP_AMD) && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
  static int cached = -1;
  if (cached < 0) {
    int dev = 0, maj = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
      cached = (maj >= 9) ? 1 : 0;
    } else {
      cached = 0;
    }
  }
  return cached == 1;
#else
  return false;
#endif
}

__device__ __forceinline__ uint64_t strata_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint64_t pol = 0;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
#else
  return 0ULL;
#endif
}

__device__ __forceinline__ void ld_global_evict_first_256b(const void* p, uint4& a, uint4& b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm("ld.global.nc.L1::evict_first.L2::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
        "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w) : "l"(p));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint64_t pol = strata_l2_evict_first_policy();
  const uint8_t* bp = reinterpret_cast<const uint8_t*>(p);
  asm("ld.global.nc.L1::evict_first.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
      : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "l"(bp), "l"(pol));
  asm("ld.global.nc.L1::evict_first.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
      : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w) : "l"(bp + 16), "l"(pol));
#else
  const uint4* u = reinterpret_cast<const uint4*>(p);
  a = ldg_cs_u4(u);
  b = ldg_cs_u4(u + 1);
#endif
}

__device__ __forceinline__ uint4 ld_global_evict_first_u4(const void* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint4 v;
  asm("ld.global.nc.L1::evict_first.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
#else
  (void)pol;
  return ldg_cs_u4(p);
#endif
}

__device__ __forceinline__ uint2 ld_global_evict_first_u2(const void* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint2 v;
  asm("ld.global.nc.L1::evict_first.L2::cache_hint.L2::256B.v2.u32 {%0,%1}, [%2], %3;"
      : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
  return v;
#else
  (void)pol;
  return ldg_cs_u2(p);
#endif
}

__device__ __forceinline__ uint32_t strata_rt_ld_ef_u32(const void* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t v;
  asm("ld.global.nc.L1::evict_first.L2::cache_hint.L2::256B.u32 %0, [%1], %2;"
      : "=r"(v) : "l"(p), "l"(pol));
  return v;
#else
  (void)pol;
  return __ldg(reinterpret_cast<const uint32_t*>(p));
#endif
}

__device__ __forceinline__ void cp_async_cg_evict_first_16(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  // Workaround CUDA 13.0 sm_121a ptxas codegen bug: folding a uniform SMEM stage offset into
  // LDGSTS [R+UR], desc[UR] corrupts the 64-bit cache descriptor to an odd UR (desc[UR1] ->
  // illegal instruction on Blackwell). A 1-cycle volatile LOP3 identity (0xf0 = %1) with
  // threadIdx.x breaks uniform-offset folding and guarantees legal LDGSTS [R], desc[UR_even].
  uint32_t s_nu;
  asm volatile("lop3.b32 %0, %1, %2, 0, 0xf0;\n"
               : "=r"(s_nu) : "r"(s_addr), "r"(static_cast<uint32_t>(threadIdx.x)));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2;\n"
               :: "r"(s_nu), "l"(gmem_ptr), "l"(pol));
#else
  (void)pol;
  cp_async_cg_16_l2(smem_ptr, gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_cg_16_moe_ef(void* smem_ptr, const void* gmem_ptr, uint64_t ef_pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (ef_pol != 0ULL) {
    cp_async_cg_evict_first_16(smem_ptr, gmem_ptr, ef_pol);
  } else {
    cp_async_cg_16_l2(smem_ptr, gmem_ptr);
  }
#else
  (void)ef_pol;
  cp_async_cg_16_l2(smem_ptr, gmem_ptr);
#endif
}

__device__ __forceinline__ void strata_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void strata_pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

template <typename... KernelArgs, typename... CallArgs>
static inline void strata_launch_pdl(
    void (*kernel)(KernelArgs...),
    dim3 grid, dim3 block, size_t dyn_smem, cudaStream_t stream,
    CallArgs&&... args) {
  static_assert(sizeof...(KernelArgs) == sizeof...(CallArgs),
                "strata_launch_pdl requires all explicit kernel arguments");
  if (grid.x == 0 || grid.y == 0 || grid.z == 0) return;
#if !defined(STRATA_HIP_AMD) && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
  if (!strata_no_pdl() && strata_pdl_hw_supported()) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = dyn_smem;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    const cudaError_t ex_err = cudaLaunchKernelEx(
        &cfg, kernel, static_cast<KernelArgs>(std::forward<CallArgs>(args))...);
    if (ex_err == cudaSuccess) return;
    static bool s_logged_pdl_err = false;
    if (!s_logged_pdl_err) {
      s_logged_pdl_err = true;
      fprintf(stderr, "[STRATA-PDL] cudaLaunchKernelEx failed (%s); falling back to <<<>>>\n",
              cudaGetErrorString(ex_err));
    }
  }
#endif
  kernel<<<grid, block, dyn_smem, stream>>>(static_cast<KernelArgs>(std::forward<CallArgs>(args))...);
}

static inline bool strata_pdl_env_on(const char* name) {
  return strata_env_bool(name, true);
}
static inline bool strata_pdl_gdn_enabled()  { static const bool v = strata_pdl_env_on("STRATA_PDL_GDN");  return v; }
static inline bool strata_pdl_attn_enabled() { static const bool v = strata_pdl_env_on("STRATA_PDL_ATTN"); return v; }
static inline bool strata_pdl_comb_enabled() { static const bool v = strata_pdl_env_on("STRATA_PDL_COMB"); return v; }
static inline bool strata_pdl_rt_enabled()   { static const bool v = strata_pdl_env_on("STRATA_PDL_RT");   return v; }

template <typename... KernelArgs, typename... CallArgs>
static inline void strata_launch_pdl_if(
    bool en,
    void (*kernel)(KernelArgs...),
    dim3 grid, dim3 block, size_t dyn_smem, cudaStream_t stream,
    CallArgs&&... args) {
  if (en) {
    strata_launch_pdl(kernel, grid, block, dyn_smem, stream, std::forward<CallArgs>(args)...);
    return;
  }
  if (grid.x == 0 || grid.y == 0 || grid.z == 0) return;
  kernel<<<grid, block, dyn_smem, stream>>>(static_cast<KernelArgs>(std::forward<CallArgs>(args))...);
}

// =============================================================================
// [V17] Decoupled Decode-Only PDL Helpers & V17 2-Stage Router Toggle
// Safe from GB10/5090 prefill race because global STRATA_PDL stays 0 for prefill.
// Global kill-switch STRATA_NO_PDL=1 disables all PDL; otherwise default ON on sm_120a+ (cc >= 90).
// =============================================================================
static inline bool strata_dr_p6_pdl_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* no_ev = getenv("STRATA_NO_PDL"); no_ev && atoi(no_ev) != 0) return false;
    if (!strata_pdl_hw_supported()) return false;
    if (const char* ev = getenv("STRATA_DR_P6_PDL"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return on;
#else
  return false;
#endif
}

static inline bool strata_moe_pdl_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* no_ev = getenv("STRATA_NO_PDL"); no_ev && atoi(no_ev) != 0) return false;
    if (!strata_pdl_hw_supported()) return false;
    if (const char* ev = getenv("STRATA_MOE_PDL"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return on;
#else
  return false;
#endif
}

// V17 2-Stage PDL L2-Resident Raw-BF16 MoE Router: default ON on sm_120a+ (cc >= 90) and
// sm_86+ >=80-SM GPUs (3090/4090, with USE_PDL=false when cc < 90); override STRATA_ROUTER_V17_2S=0|1.
static inline bool strata_router_v17_2s_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* ev = getenv("STRATA_ROUTER_V17_2S"); ev && ev[0]) return atoi(ev) != 0;
    const int32_t cc = strata_cuda_cc_major_minor();
    return strata_pdl_hw_supported() || (strata_cuda_num_sms() >= 80 && cc >= 86);
  }();
  return on;
#else
  return false;
#endif
}

template <typename... KernelArgs, typename... CallArgs>
static inline void strata_launch_pdl_direct(
    bool use_pdl,
    void (*kernel)(KernelArgs...),
    dim3 grid, dim3 block, size_t dyn_smem, cudaStream_t stream,
    CallArgs&&... args) {
  static_assert(sizeof...(KernelArgs) == sizeof...(CallArgs),
                "strata_launch_pdl_direct requires all explicit kernel arguments");
  if (grid.x == 0 || grid.y == 0 || grid.z == 0) return;
#if !defined(STRATA_HIP_AMD) && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
  if (use_pdl && strata_pdl_hw_supported()) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = dyn_smem;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    const cudaError_t ex_err = cudaLaunchKernelEx(
        &cfg, kernel, static_cast<KernelArgs>(std::forward<CallArgs>(args))...);
    if (ex_err == cudaSuccess) return;
    static bool s_logged_v17_pdl_err = false;
    if (!s_logged_v17_pdl_err) {
      s_logged_v17_pdl_err = true;
      fprintf(stderr, "[strata:pdl] cudaLaunchKernelEx failed (%s); falling back to <<<>>>\n",
              cudaGetErrorString(ex_err));
    }
  }
#else
  (void)use_pdl;
#endif
  kernel<<<grid, block, dyn_smem, stream>>>(static_cast<KernelArgs>(std::forward<CallArgs>(args))...);
}

template <typename... KernelArgs, typename... CallArgs>
static inline void strata_dr_p6_launch_pdl(
    void (*kernel)(KernelArgs...),
    dim3 grid, dim3 block, size_t dyn_smem, cudaStream_t stream,
    CallArgs&&... args) {
  strata_launch_pdl_direct(strata_dr_p6_pdl_enabled(), kernel, grid, block, dyn_smem, stream,
                           std::forward<CallArgs>(args)...);
}

template <typename... KernelArgs, typename... CallArgs>
static inline void strata_moe_launch_pdl(
    void (*kernel)(KernelArgs...),
    dim3 grid, dim3 block, size_t dyn_smem, cudaStream_t stream,
    CallArgs&&... args) {
  strata_launch_pdl_direct(strata_moe_pdl_enabled(), kernel, grid, block, dyn_smem, stream,
                           std::forward<CallArgs>(args)...);
}

// Zero-LUT 5-cycle 4-byte sign negation
__device__ __forceinline__ uint32_t apply_sign4_u8x4(uint32_t g4, uint32_t s4) {
  const uint32_t m = (s4 * 0x00204081u) & 0x01010101u;
  const uint32_t sm = __vsub4(0u, m);
  return __vsub4(g4 ^ sm, sm);
}

// Full-warp 32-element Q8_1 / 15-bit Q8x2 quantizer (1 warp = 1 exact 32-elem block -> ~12 cycles!)
__device__ __forceinline__ void quant32_warp(float v, int lane, int8_t* q_blk, int8_t* q_lo_blk, float2* ds_blk) {
  float amax = fabsf(v);
  float s32 = v;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    s32 += __shfl_xor_sync(0xFFFFFFFFu, s32, off);
  }
  float d = 0.0f;
  int8_t qv = 0;
  int8_t ql = 0;
  if (amax > 0.0f) {
    d = amax * (1.0f / 127.0f);
    const float inv_d = 127.0f * __frcp_rn(amax);
    const int ih = min(max(__float2int_rn(v * inv_d), -127), 127);
    qv = static_cast<int8_t>(ih);
    if (q_lo_blk != nullptr) {
      const float rem = fmaf(-static_cast<float>(ih), d, v);
      const int il = min(max(__float2int_rn(rem * (kQ8x2LoScale * inv_d)), -126), 126);
      ql = static_cast<int8_t>(il);
    }
  }
  q_blk[lane] = qv;
  if (q_lo_blk != nullptr) q_lo_blk[lane] = ql;
  if (lane == 0) *ds_blk = make_float2(d, s32);
}

#if defined(STRATA_QUANT_GLOBALS_EXTERN)
extern __global__ void k_quant_q8_1_mat(
    const float* __restrict__ src, Q8_1Mat dst, int32_t cols, int32_t M);
#else
__global__ __launch_bounds__(256)
void k_quant_q8_1_mat(const float* __restrict__ src, Q8_1Mat dst, int32_t cols, int32_t M) {
  const int m = blockIdx.y;
  if (m >= M) return;
  const int tid = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  const int b32 = tid >> 5;
  const int lane = tid & 31;
  const int nb32 = cols >> 5;
  if (b32 >= nb32) return;
  const size_t row_off = static_cast<size_t>(m) * cols + (b32 << 5);
  quant32_warp(src[row_off + lane], lane, dst.q + row_off,
               dst.q_lo ? (dst.q_lo + row_off) : nullptr,
               dst.ds32 + static_cast<size_t>(m) * nb32 + b32);
}
#endif

// Pack 4 IQ4_NL nibbles via L1-resident __ldg LUT (proven faster than 64-bit ALU shifts on sm_80!)
__device__ __forceinline__ uint32_t unpack_iq4_lo4(uint32_t qs4) {
  const uint32_t v0 = static_cast<uint8_t>(__ldg(d_kvalues_iq4nl + (qs4 & 0xFu)));
  const uint32_t v1 = static_cast<uint8_t>(__ldg(d_kvalues_iq4nl + ((qs4 >> 8) & 0xFu)));
  const uint32_t v2 = static_cast<uint8_t>(__ldg(d_kvalues_iq4nl + ((qs4 >> 16) & 0xFu)));
  const uint32_t v3 = static_cast<uint8_t>(__ldg(d_kvalues_iq4nl + ((qs4 >> 24) & 0xFu)));
  return v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
}

__device__ __forceinline__ uint32_t unpack_iq4_hi4(uint32_t qs4) {
  const uint32_t v0 = static_cast<uint8_t>(__ldg(d_kvalues_iq4nl + ((qs4 >> 4) & 0xFu)));
  const uint32_t v1 = static_cast<uint8_t>(__ldg(d_kvalues_iq4nl + ((qs4 >> 12) & 0xFu)));
  const uint32_t v2 = static_cast<uint8_t>(__ldg(d_kvalues_iq4nl + ((qs4 >> 20) & 0xFu)));
  const uint32_t v3 = static_cast<uint8_t>(__ldg(d_kvalues_iq4nl + ((qs4 >> 28) & 0xFu)));
  return v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
}

__device__ __forceinline__ uint32_t unpack_q5_4(uint32_t nib4, uint32_t qh_4bits) {
  const uint32_t hb = ((qh_4bits * 0x00204081u) & 0x01010101u) << 4;
  return __vsub4(nib4 | hb, 0x10101010u);
}


}  // namespace strata
#endif  // STRATA_GPU
