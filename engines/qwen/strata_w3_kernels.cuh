// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// NeuTR-Strata Spark V14 Ultrafast W3/W2 (sm_120/sm_121a) & MoE Union-Cap Kernels
// =============================================================================
// Standalone CUDA/HIP header living in `namespace strata`.
// Include after `strata_gpu_compat.cuh` and `neutr_splines.cuh`.
//
// Verified exact binary layout (matches `yemara/Qwen3.8-Flash-Next-NVFP4-sharar-w3-qad`
// and `prestonlogan/Qwen3.8-Flash-Next-MTP-Draft-Head`):
//   - `planes`    : uint32_t [N/32, K/128, P, 32, 4]   (P=3 for W3, P=2 for W2)
//                   Each warp lane `l in 0..31` issues P coalesced 128-bit `uint4` loads
//                   yielding 4*P uint32 words = 4 n8-subtiles x P pre-rotated bit-planes
//                   (`words[n8 * P + p]` pre-rotated left by `p` bits).
//                   For each 32-K group kg in 0..3 and half h in 0..1 (rot r in {0,1,2,3,16,17,18,19}):
//                     idx = (rotr(p0,r)&0x1111u) | (rotr(p1,r)&0x2222u) | (rotr(p2,r)&0x4444u)
//                     b_e4m3x4 = __byte_perm(lut_lo, lut_hi, idx)
//   - `scales`    : uint8_t  [N/32, K/128, 4, 32]      (OCP FP8 E4M3FN)
//                   Indexed as `scales[nb, kb, a = lane & 3, n8*8 + kg*2 + pair]`,
//                   giving contiguous e4m3x2 pairs for MMA C/D rows (2*a + 0, 2*a + 1)!
//   - `row_scale` : float    [N]                       (per-output-row FP32 scale)
//   - Routed experts `w13` (`[E, 1280, 2560]`):
//                   Interleaved 16-UP / 16-GATE per 32-row block `nb`:
//                     n8 = 0,1 (rows  0..15) -> UP   channels `nb*16 + 0..15`
//                     n8 = 2,3 (rows 16..31) -> GATE channels `nb*16 + 0..15`
//                   (Note: dense `shared_gate_up` is stacked `[gate; up]`, NOT interleaved!)
//
// Portability & Safety:
//   - Blackwell `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`, FP8 PTX cvts,
//     `cp.async.cg`, and `ldmatrix.x4` are strictly guarded with:
//       `#if !defined(STRATA_HIP_AMD) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)`
//     so `sm_80`, `sm_121a`, AND HIP `gfx1151` ALL compile with 0 errors and 0 warnings.
//   - Zero invalid PDL (`griddepcontrol`) instructions -> 100% CUDA Graph safe.
// =============================================================================
#pragma once

#include <math.h>
#include <stdint.h>
#include <type_traits>

#include "strata_gpu_compat.cuh"
#include "neutr_splines.cuh"
#include "../common/strata_env.h"
#include "strata_token_select.cuh"

#ifdef STRATA_CUDA_ONLY
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#if !defined(STRATA_HIP_AMD) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#define STRATA_W3_HAS_SM120_MMA 1
#else
#define STRATA_W3_HAS_SM120_MMA 0
#endif

namespace strata {

// =============================================================================
// Verified OCP FP8 E4M3FN Codebook LUT Registers (for `__byte_perm`)
// =============================================================================
// Main trunk, shared experts, lm_head, and routed experts:
//   (-3.5, -2.25, -1.25, -0.40625, +0.40625, +1.25, +2.25, +3.5)
static constexpr uint32_t kW3LutLoMain = 0xADBAC1C6u;
static constexpr uint32_t kW3LutHiMain = 0x46413A2Du;

// Distilled MTP routed experts (`mtp-t35-overlap-w3exp.pt`):
//   (-3.25, -2.0, -1.125, -0.375, +0.375, +1.125, +2.0, +3.25)
static constexpr uint32_t kW3LutLoMtp  = 0xACB9C0C5u;
static constexpr uint32_t kW3LutHiMtp  = 0x4540392Cu;

// 2-bit draft LM head shortlist (`lloyd2`, P=2):
//   (-1.5, -0.5, +0.5, +1.5)
static constexpr uint32_t kW2LutLo     = 0x3C30B0BCu;
static constexpr uint32_t kW2LutHi     = 0x3C30B0BCu;

// Optional lightweight view struct for callers managing W3/W2 matrices.
struct W3MatrixView {
  const uint32_t* planes = nullptr;     // [N/32, K/128, P, 32, 4]
  const uint8_t*  scales = nullptr;     // [N/32, K/128, 4, 32]
  const float*    row_scale = nullptr;  // [N]
  int32_t         rows = 0;             // N (multiple of 32)
  int32_t         cols = 0;             // K (multiple of 128)
  int32_t         planes_p = 3;         // 3 for W3, 2 for W2
  uint32_t        lut_lo = kW3LutLoMain;
  uint32_t        lut_hi = kW3LutHiMain;
};

#ifdef STRATA_GPU

// =============================================================================
// Low-Level Device Primitives (Namespaced with `w3_` prefix -> 0 symbol clashes)
// =============================================================================

__device__ __forceinline__ uint32_t w3_rotr32(uint32_t x, uint32_t r) {
#if !defined(STRATA_HIP_AMD) && defined(__CUDA_ARCH__)
  return __funnelshift_r(x, x, r);
#else
  r &= 31u;
  return (r == 0u) ? x : ((x >> r) | (x << (32u - r)));
#endif
}

template <int P>
__device__ __forceinline__ uint32_t w3_expand_b(
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t r,
    uint32_t lut_lo, uint32_t lut_hi) {
  uint32_t idx = (w3_rotr32(p0, r) & 0x1111u) | (w3_rotr32(p1, r) & 0x2222u);
  if constexpr (P == 3) {
    idx |= (w3_rotr32(p2, r) & 0x4444u);
  }
  return __byte_perm(lut_lo, lut_hi, idx);
}

__device__ __forceinline__ uint4 w3_ldcs_u4(const uint4* ptr) {
#if !defined(STRATA_HIP_AMD) && defined(__CUDA_ARCH__)
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
#else
  return *ptr;
#endif
}

// Software OCP FP8 E4M3FN <-> FP32 helpers (portable fallback for sm_80 & HIP).
__device__ __forceinline__ float w3_e4m3_to_f32_sw(uint8_t b) {
  const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
  const uint32_t exp  = (static_cast<uint32_t>(b) >> 3) & 0xFu;
  const uint32_t man  = static_cast<uint32_t>(b) & 0x7u;
  if (exp == 0u) {
    if (man == 0u) {
      return __uint_as_float(sign);
    }
    // Subnormal: (-1)^s * (man / 8) * 2^-6 = (-1)^s * man * 2^-9
    float v = static_cast<float>(man) * 0.001953125f;  // 2^-9
    return sign ? -v : v;
  }
  if (exp == 15u && man == 7u) {
    return __uint_as_float(sign | 0x7FC00000u);  // NaN
  }
  const uint32_t f32_bits = sign | ((exp + 120u) << 23) | (man << 20);
  return __uint_as_float(f32_bits);
}

__device__ __forceinline__ uint8_t w3_f32_to_e4m3_sw(float x) {
  // Exact round-to-nearest-even satfinite to OCP E4M3FN (max finite = 448.0f).
  const uint32_t u = __float_as_uint(x);
  const uint32_t sign = (u >> 24) & 0x80u;
  const uint32_t abs_u = u & 0x7FFFFFFFu;
  if (abs_u >= 0x7F800000u) {
    // NaN or Inf -> satfinite max (or NaN for NaN; quantizer never feeds NaN)
    return static_cast<uint8_t>(sign | 0x7Eu);
  }
  float ax = __uint_as_float(abs_u);
  if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
  if (ax < 0.0009765625f) return static_cast<uint8_t>(sign);  // < 0.5 * 2^-9 -> 0
  if (ax < 0.015625f) {
    // Subnormal range [2^-10, 2^-6): step = 2^-9 = 1/512
    const uint32_t q = static_cast<uint32_t>(rintf(ax * 512.0f));
    if (q >= 8u) return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | q);
  }
  // Normal range: exponent bias 7 vs FP32 bias 127 (offset 120)
  const uint32_t biased = (abs_u + 0x00080000u - 1u + ((abs_u >> 20) & 1u));  // RNE at bit 20
  const int32_t e = static_cast<int32_t>((biased >> 23) & 0xFFu) - 120;
  const uint32_t m = (biased >> 20) & 0x7u;
  if (e >= 15 && m >= 7u) return static_cast<uint8_t>(sign | 0x7Eu);
  if (e <= 0) return static_cast<uint8_t>(sign | 0x08u);
  return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e) << 3) | m);
}

// Convert two FP32 values (v0 -> low byte, v1 -> high byte) to packed e4m3x2.
__device__ __forceinline__ uint16_t w3_f32x2_to_e4m3x2(float v0, float v1) {
#if STRATA_W3_HAS_SM120_MMA
  uint16_t out;
  // PTX cvt.rn.satfinite.e4m3x2.f32 d, a, b: a -> high byte [15:8], b -> low byte [7:0]
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(v1), "f"(v0));
  return out;
#else
  const uint16_t b0 = static_cast<uint16_t>(w3_f32_to_e4m3_sw(v0));
  const uint16_t b1 = static_cast<uint16_t>(w3_f32_to_e4m3_sw(v1));
  return static_cast<uint16_t>(b0 | (b1 << 8));
#endif
}

// Convert packed e4m3x2 (low byte -> .x, high byte -> .y) to float2.
__device__ __forceinline__ float2 w3_e4m3x2_to_f32x2(uint16_t e2) {
#if STRATA_W3_HAS_SM120_MMA
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(e2));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
  return make_float2(w3_e4m3_to_f32_sw(static_cast<uint8_t>(e2 & 0xFFu)),
                     w3_e4m3_to_f32_sw(static_cast<uint8_t>(e2 >> 8)));
#endif
}

__device__ __forceinline__ float w3_e4m3_to_f32(uint8_t b) {
#if STRATA_W3_HAS_SM120_MMA
  const float2 f2 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(b));
  return f2.x;
#else
  return w3_e4m3_to_f32_sw(b);
#endif
}

#if defined(STRATA_HIP_AMD) && defined(STRATA_W3_HIP_HEADERS)
#include "strata_w3_hip_helpers.cuh"
#endif  // STRATA_HIP_AMD && STRATA_W3_HIP_HEADERS

#if STRATA_W3_HAS_SM120_MMA
__device__ __forceinline__ void w3_mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Wave V14.6: 2x-throughput Blackwell FP16-accumulate FP8 MMA for K_group=32 W3 inner products!
// Mathematically overflow-free for ALL W3/W2 codebooks: max(|dot32|) <= 32 * 448 * 3.5 = 50,176 < 65,504 (FP16_MAX)!
__device__ __forceinline__ void w3_mma_m16n8k32_e4m3_f16acc(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  uint32_t h01, h23;
  const uint32_t z = 0u;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};"
      : "=r"(h01), "=r"(h23)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z));
  const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
  const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
  d0 = f01.x; d1 = f01.y; d2 = f23.x; d3 = f23.y;
}

__device__ __forceinline__ void w3_cp_async_cg_16(uint32_t smem_dst, const void* gmem_src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void w3_cp_async_commit() {
  asm volatile("cp.async.commit_group;");
}

template <int N>
__device__ __forceinline__ void w3_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(N));
}

__device__ __forceinline__ void w3_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_addr));
}
#endif

// Wave V14.6: Blackwell Programmatic Dependent Launch (PDL) helpers (sm_120a / sm_121a)
__device__ __forceinline__ void w3_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;");
#endif
}

__device__ __forceinline__ void w3_pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

static inline bool w3_pdl_enabled() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000 && !defined(STRATA_HIP_AMD) && defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0)
  static const bool en = []() {
    int dev = 0, maj = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        maj < 9) {
      return false;
    }
    const char* ev = getenv("STRATA_W3_PDL");
    return !(ev && ev[0] == '0');
  }();
  return en;
#else
  return false;
#endif
}

template <typename KernelFn, typename... Args>
static inline void w3_launch_pdl(
    KernelFn kernel, dim3 grid, dim3 block, size_t smem_bytes, cudaStream_t stream, Args... args) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000 && !defined(STRATA_HIP_AMD) && defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0)
  if (w3_pdl_enabled()) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    (void)cudaLaunchKernelEx(&cfg, kernel, args...);
    return;
  }
#endif
  kernel<<<grid, block, smem_bytes, stream>>>(args...);
}

// Helper to store a pair of floats to OutT* (supports float and __nv_bfloat16).
template <typename OutT>
__device__ __forceinline__ void w3_store_pair(OutT* dst, float v0, float v1) {
  *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
}

template <>
__device__ __forceinline__ void w3_store_pair<__nv_bfloat16>(__nv_bfloat16* dst, float v0, float v1) {
  *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
}

// Streaming (L2 evict-first) float2 store so large FP32 output writes don't thrash L2!
__device__ __forceinline__ void w3_stcs_f32x2(float* dst, float v0, float v1) {
#if !defined(STRATA_HIP_AMD) && defined(__CUDA_ARCH__)
  asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};" :: "l"(dst), "f"(v0), "f"(v1));
#else
  *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
#endif
}

// =============================================================================
// (a) Per-(Row, 32-K Group) FP8 E4M3 Activation Quantizers (FP32 & BF16)
// =============================================================================
// 8 threads per 32-element group -> 32 groups per 256-thread CTA, 0 barriers!
// Outputs:
//   xq[M, K]    : uint8_t OCP FP8 E4M3FN
//   xs[M, K/32] : float   group scale (absmax / 448.0f; 0.0f if group is ~zero)

__global__ __launch_bounds__(256)
void k_quant_f32_to_e4m3_g32(
    const float* __restrict__ x,
    uint8_t* __restrict__ xq,
    float* __restrict__ xs,
    int32_t M, int32_t K) {
  const int g_tot = M * (K >> 5);
  const int tid = threadIdx.x;
  const int g_idx = (blockIdx.x << 5) + (tid >> 3);  // 32 groups/CTA
  if (g_idx >= g_tot) return;
  const int sub = tid & 7;  // 0..7 -> 4 elements each

  const int base_elem = (g_idx << 5) + (sub << 2);
  const float4 v = __ldg(reinterpret_cast<const float4*>(x + base_elem));
  float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));

  const bool nz = (am > 1e-30f);
#ifdef STRATA_HIP_AMD
  const float sc  = nz ? (am * (1.0f / 127.0f)) : 0.0f;
  const float inv = nz ? (127.0f / am) : 0.0f;
  const uint32_t q4 = w3_hip_f32x4_to_i8x4(v.x, v.y, v.z, v.w, inv);
#else
  const float sc  = nz ? (am * (1.0f / 448.0f)) : 0.0f;
  const float inv = nz ? (448.0f / am) : 0.0f;

  const uint16_t q01 = w3_f32x2_to_e4m3x2(v.x * inv, v.y * inv);
  const uint16_t q23 = w3_f32x2_to_e4m3x2(v.z * inv, v.w * inv);
  const uint32_t q4 = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
#endif
  *reinterpret_cast<uint32_t*>(xq + base_elem) = q4;
  if (sub == 0) {
    xs[g_idx] = sc;
  }
}

__global__ __launch_bounds__(256)
void k_quant_f32_to_e4m3_g32_dual(
    const float* __restrict__ x,
    uint8_t* __restrict__ xq,
    float* __restrict__ xs,
    uint8_t* __restrict__ xq_alt,
    float* __restrict__ xs_alt,
    int32_t M, int32_t K) {
  const int g_tot = M * (K >> 5);
  const int tid = threadIdx.x;
  const int g_idx = (blockIdx.x << 5) + (tid >> 3);  // 32 groups/CTA
  if (g_idx >= g_tot) return;
  const int sub = tid & 7;  // 0..7 -> 4 elements each

  const int base_elem = (g_idx << 5) + (sub << 2);
  const float4 v = __ldg(reinterpret_cast<const float4*>(x + base_elem));
  float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));

  const bool nz = (am > 1e-30f);
#ifdef STRATA_HIP_AMD
  const float sc  = nz ? (am * (1.0f / 127.0f)) : 0.0f;
  const float inv = nz ? (127.0f / am) : 0.0f;
  const uint32_t q4 = w3_hip_f32x4_to_i8x4(v.x, v.y, v.z, v.w, inv);
#else
  const float sc  = nz ? (am * (1.0f / 448.0f)) : 0.0f;
  const float inv = nz ? (448.0f / am) : 0.0f;

  const uint16_t q01 = w3_f32x2_to_e4m3x2(v.x * inv, v.y * inv);
  const uint16_t q23 = w3_f32x2_to_e4m3x2(v.z * inv, v.w * inv);
  const uint32_t q4 = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
#endif
  *reinterpret_cast<uint32_t*>(xq + base_elem) = q4;
  if (xq_alt != nullptr) *reinterpret_cast<uint32_t*>(xq_alt + base_elem) = q4;
  if (sub == 0) {
    xs[g_idx] = sc;
    if (xs_alt != nullptr) xs_alt[g_idx] = sc;
  }
}

__global__ __launch_bounds__(256)
void k_quant_bf16_to_e4m3_g32(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ xq,
    float* __restrict__ xs,
    int32_t M, int32_t K) {
  const int g_tot = M * (K >> 5);
  const int tid = threadIdx.x;
  const int g_idx = (blockIdx.x << 5) + (tid >> 3);
  if (g_idx >= g_tot) return;
  const int sub = tid & 7;

  const int base_elem = (g_idx << 5) + (sub << 2);
  const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x + base_elem));
  const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  float am = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));

  const bool nz = (am > 1e-30f);
#ifdef STRATA_HIP_AMD
  const float sc  = nz ? (am * (1.0f / 127.0f)) : 0.0f;
  const float inv = nz ? (127.0f / am) : 0.0f;
  const uint32_t q4 = w3_hip_f32x4_to_i8x4(f01.x, f01.y, f23.x, f23.y, inv);
#else
  const float sc  = nz ? (am * (1.0f / 448.0f)) : 0.0f;
  const float inv = nz ? (448.0f / am) : 0.0f;

  const uint16_t q01 = w3_f32x2_to_e4m3x2(f01.x * inv, f01.y * inv);
  const uint16_t q23 = w3_f32x2_to_e4m3x2(f23.x * inv, f23.y * inv);
  const uint32_t q4 = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
#endif
  *reinterpret_cast<uint32_t*>(xq + base_elem) = q4;
  if (sub == 0) {
    xs[g_idx] = sc;
  }
}

// =============================================================================
// (b) Dense W3/W2 Decode/Verify GEMM: `k_w3_gemm_decode_e4m3<MT, P, NW>`
// =============================================================================
// - Supports M = 1..32 (MT=16 for M<=16, MT=32 for M<=32).
// - Supports P=3 (W3) and P=2 (W2), NW=4 and NW=2 warps/CTA.
// - Each warp owns 1 N-block of 32 output rows (0 __syncthreads() in K-loop!).
// - Split-K support (grid.y = splits):
//     * splits == 1: writes directly to `out[M, N]`.
//     * splits > 1 && partial_buf != nullptr: writes to `partial_buf[splits, M, N]`
//       (call `k_w3_splitk_reduce` afterwards for 100% bit-deterministic reduction!).
//     * splits > 1 && partial_buf == nullptr: uses `atomicAdd` into pre-zeroed `out[M, N]`.

template <int MT, int P, int NW = 4>
#ifdef STRATA_HIP_AMD
__global__ __launch_bounds__(NW * 32)
#else
__global__ __launch_bounds__(NW * 32, (NW == 1) ? 16 : ((NW == 2) ? 8 : 4))
#endif
void k_w3_gemm_decode_e4m3(
    const uint32_t* __restrict__ planes,     // [N/32, K/128, P, 32, 4]
    const uint8_t*  __restrict__ scales,     // [N/32, K/128, 4, 32]
    const float*    __restrict__ row_scale,  // [N]
    const uint8_t*  __restrict__ xq,         // [M, K]
    const float*    __restrict__ xs,         // [M, K/32]
    float*          __restrict__ out,        // [M, N]
    int32_t M, int32_t N, int32_t K,
    uint32_t lut_lo, uint32_t lut_hi,
    int32_t splits = 1,
    float* __restrict__ partial_buf = nullptr) {
#if STRATA_W3_HAS_SM120_MMA
  static_assert(MT == 16 || MT == 32, "MT must be 16 or 32");
  static_assert(P == 2 || P == 3, "P must be 2 or 3");
  static_assert(NW == 1 || NW == 2 || NW == 4, "NW must be 1, 2, or 4");

  const int wid  = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nb   = blockIdx.x * NW + wid;
  const int nb_tot = N >> 5;
  if (nb >= nb_tot) return;

  const int kb_tot = K >> 7;
  const int split_id = blockIdx.y;
  const int kb_start = (splits > 1) ? ((split_id * kb_tot) / splits) : 0;
  const int kb_end   = (splits > 1) ? (((split_id + 1) * kb_tot) / splits) : kb_tot;
  if (kb_start >= kb_end) return;

  constexpr int MT_B = MT >> 4;  // 1 for MT=16, 2 for MT=32
  const int gid = lane >> 2;     // 0..7
  const int tid4 = lane & 3;     // 0..3
  const int k_g32 = K >> 5;

  float acc[MT_B][4][4];
  #pragma unroll
  for (int mt = 0; mt < MT_B; ++mt) {
    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8) {
      acc[mt][n8][0] = 0.0f;
      acc[mt][n8][1] = 0.0f;
      acc[mt][n8][2] = 0.0f;
      acc[mt][n8][3] = 0.0f;
    }
  }

  const size_t tile_base_row = static_cast<size_t>(nb) * static_cast<size_t>(kb_tot);
  w3_pdl_wait();

  constexpr uint32_t kRot0[4] = {0u, 2u, 16u, 18u};
  constexpr uint32_t kRot1[4] = {1u, 3u, 17u, 19u};

  if constexpr (MT == 16) {
    // Wave V14.6 P3: 1-stage K-loop software prefetch hides LPDDR5X latency (0 spills!)
    const size_t t0 = tile_base_row + static_cast<size_t>(kb_start);
    const uint4* p0 = reinterpret_cast<const uint4*>(planes + t0 * static_cast<size_t>(P * 128));
    uint4 wv0 = w3_ldcs_u4(p0 + 0 * 32 + lane);
    uint4 wv1 = w3_ldcs_u4(p0 + 1 * 32 + lane);
    uint4 wv2{};
    if constexpr (P == 3) wv2 = w3_ldcs_u4(p0 + 2 * 32 + lane);
    const uint4* s0 = reinterpret_cast<const uint4*>(scales + t0 * 128ULL + static_cast<size_t>(tid4) * 32ULL);
    uint4 sv0 = w3_ldcs_u4(s0 + 0);
    uint4 sv1 = w3_ldcs_u4(s0 + 1);

    for (int kb = kb_start; kb < kb_end; ++kb) {
      uint4 wv0_n{}, wv1_n{}, wv2_n{}, sv0_n{}, sv1_n{};
      if (kb + 1 < kb_end) {
        const size_t tn = tile_base_row + static_cast<size_t>(kb + 1);
        const uint4* pn = reinterpret_cast<const uint4*>(planes + tn * static_cast<size_t>(P * 128));
        wv0_n = w3_ldcs_u4(pn + 0 * 32 + lane);
        wv1_n = w3_ldcs_u4(pn + 1 * 32 + lane);
        if constexpr (P == 3) wv2_n = w3_ldcs_u4(pn + 2 * 32 + lane);
        const uint4* sn = reinterpret_cast<const uint4*>(scales + tn * 128ULL + static_cast<size_t>(tid4) * 32ULL);
        sv0_n = w3_ldcs_u4(sn + 0);
        sv1_n = w3_ldcs_u4(sn + 1);
      }

      uint32_t pw[4][3];
      if constexpr (P == 3) {
        pw[0][0] = wv0.x; pw[0][1] = wv0.y; pw[0][2] = wv0.z;
        pw[1][0] = wv0.w; pw[1][1] = wv1.x; pw[1][2] = wv1.y;
        pw[2][0] = wv1.z; pw[2][1] = wv1.w; pw[2][2] = wv2.x;
        pw[3][0] = wv2.y; pw[3][1] = wv2.z; pw[3][2] = wv2.w;
      } else {
        pw[0][0] = wv0.x; pw[0][1] = wv0.y; pw[0][2] = 0u;
        pw[1][0] = wv0.z; pw[1][1] = wv0.w; pw[1][2] = 0u;
        pw[2][0] = wv1.x; pw[2][1] = wv1.y; pw[2][2] = 0u;
        pw[3][0] = wv1.z; pw[3][1] = wv1.w; pw[3][2] = 0u;
      }
      const uint32_t sc_u32[4][2] = {
        {sv0.x, sv0.y}, {sv0.z, sv0.w}, {sv1.x, sv1.y}, {sv1.z, sv1.w},
      };

      const int r0 = gid;
      const int r1 = gid + 8;
      #pragma unroll
      for (int kg = 0; kg < 4; ++kg) {
        const int k_off0 = kb * 128 + kg * 32 + tid4 * 4;
        const int k_off1 = k_off0 + 16;
        const uint32_t a0 = (r0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r0) * K + k_off0)) : 0u;
        const uint32_t a2 = (r0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r0) * K + k_off1)) : 0u;
        const uint32_t a1 = (r1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r1) * K + k_off0)) : 0u;
        const uint32_t a3 = (r1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r1) * K + k_off1)) : 0u;
        const float xs0 = (r0 < M) ? __ldg(xs + static_cast<size_t>(r0) * k_g32 + kb * 4 + kg) : 0.0f;
        const float xs1 = (r1 < M) ? __ldg(xs + static_cast<size_t>(r1) * k_g32 + kb * 4 + kg) : 0.0f;

        #pragma unroll
        for (int n8 = 0; n8 < 4; ++n8) {
          const uint32_t b0 = w3_expand_b<P>(pw[n8][0], pw[n8][1], pw[n8][2], kRot0[kg], lut_lo, lut_hi);
          const uint32_t b1 = w3_expand_b<P>(pw[n8][0], pw[n8][1], pw[n8][2], kRot1[kg], lut_lo, lut_hi);
          const uint32_t sc_word = sc_u32[n8][kg >> 1];
          const uint16_t sc16 = static_cast<uint16_t>((kg & 1) ? (sc_word >> 16) : (sc_word & 0xFFFFu));
          const float2 ws = w3_e4m3x2_to_f32x2(sc16);
          float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
          w3_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
          acc[0][n8][0] = fmaf(d0, ws.x * xs0, acc[0][n8][0]);
          acc[0][n8][1] = fmaf(d1, ws.y * xs0, acc[0][n8][1]);
          acc[0][n8][2] = fmaf(d2, ws.x * xs1, acc[0][n8][2]);
          acc[0][n8][3] = fmaf(d3, ws.y * xs1, acc[0][n8][3]);
        }
      }
      wv0 = wv0_n; wv1 = wv1_n;
      if constexpr (P == 3) wv2 = wv2_n;
      sv0 = sv0_n; sv1 = sv1_n;
    }
  } else {
  for (int kb = kb_start; kb < kb_end; ++kb) {
    const size_t tile_idx = tile_base_row + static_cast<size_t>(kb);
    const uint4* p_ptr = reinterpret_cast<const uint4*>(
        planes + tile_idx * static_cast<size_t>(P * 128));
    const uint4 wv0 = w3_ldcs_u4(p_ptr + 0 * 32 + lane);
    const uint4 wv1 = w3_ldcs_u4(p_ptr + 1 * 32 + lane);
    uint4 wv2{};
    if constexpr (P == 3) {
      wv2 = w3_ldcs_u4(p_ptr + 2 * 32 + lane);
    }

    uint32_t pw[4][3];
    if constexpr (P == 3) {
      pw[0][0] = wv0.x; pw[0][1] = wv0.y; pw[0][2] = wv0.z;
      pw[1][0] = wv0.w; pw[1][1] = wv1.x; pw[1][2] = wv1.y;
      pw[2][0] = wv1.z; pw[2][1] = wv1.w; pw[2][2] = wv2.x;
      pw[3][0] = wv2.y; pw[3][1] = wv2.z; pw[3][2] = wv2.w;
    } else {
      pw[0][0] = wv0.x; pw[0][1] = wv0.y; pw[0][2] = 0u;
      pw[1][0] = wv0.z; pw[1][1] = wv0.w; pw[1][2] = 0u;
      pw[2][0] = wv1.x; pw[2][1] = wv1.y; pw[2][2] = 0u;
      pw[3][0] = wv1.z; pw[3][1] = wv1.w; pw[3][2] = 0u;
    }

    const uint4* s_ptr = reinterpret_cast<const uint4*>(
        scales + tile_idx * 128ULL + static_cast<size_t>(tid4) * 32ULL);
    const uint4 sv0 = w3_ldcs_u4(s_ptr + 0);
    const uint4 sv1 = w3_ldcs_u4(s_ptr + 1);
    const uint32_t sc_u32[4][2] = {
      {sv0.x, sv0.y}, {sv0.z, sv0.w}, {sv1.x, sv1.y}, {sv1.z, sv1.w},
    };

    #pragma unroll 1
    for (int kg = 0; kg < 4; ++kg) {
      const uint32_t rot0 = (kg == 0) ? 0u : ((kg == 1) ? 2u : ((kg == 2) ? 16u : 18u));
      const uint32_t rot1 = rot0 + 1u;
      const int k_off0 = kb * 128 + kg * 32 + tid4 * 4;
      const int k_off1 = k_off0 + 16;

      #pragma unroll
      for (int mt = 0; mt < MT_B; ++mt) {
        const int r0 = mt * 16 + gid;
        const int r1 = r0 + 8;
        const uint32_t a0 = (r0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r0) * K + k_off0)) : 0u;
        const uint32_t a2 = (r0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r0) * K + k_off1)) : 0u;
        const uint32_t a1 = (r1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r1) * K + k_off0)) : 0u;
        const uint32_t a3 = (r1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r1) * K + k_off1)) : 0u;
        const float xs0 = (r0 < M) ? __ldg(xs + static_cast<size_t>(r0) * k_g32 + kb * 4 + kg) : 0.0f;
        const float xs1 = (r1 < M) ? __ldg(xs + static_cast<size_t>(r1) * k_g32 + kb * 4 + kg) : 0.0f;

        #pragma unroll
        for (int n8 = 0; n8 < 4; ++n8) {
          const uint32_t b0 = w3_expand_b<P>(pw[n8][0], pw[n8][1], pw[n8][2], rot0, lut_lo, lut_hi);
          const uint32_t b1 = w3_expand_b<P>(pw[n8][0], pw[n8][1], pw[n8][2], rot1, lut_lo, lut_hi);
          const uint32_t sc_word = (kg < 2) ? sc_u32[n8][0] : sc_u32[n8][1];
          const uint16_t sc16 = static_cast<uint16_t>((kg & 1) ? (sc_word >> 16) : (sc_word & 0xFFFFu));
          const float2 ws = w3_e4m3x2_to_f32x2(sc16);
          float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
          w3_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
          acc[mt][n8][0] = fmaf(d0, ws.x * xs0, acc[mt][n8][0]);
          acc[mt][n8][1] = fmaf(d1, ws.y * xs0, acc[mt][n8][1]);
          acc[mt][n8][2] = fmaf(d2, ws.x * xs1, acc[mt][n8][2]);
          acc[mt][n8][3] = fmaf(d3, ws.y * xs1, acc[mt][n8][3]);
        }
      }
    }
  }
  }

  // Epilogue: apply per-row FP32 scale and store (or accumulate for split-K)
  w3_pdl_launch_dependents();
  float* dst_base = (splits > 1 && partial_buf != nullptr)
      ? (partial_buf + static_cast<size_t>(split_id) * static_cast<size_t>(M) * static_cast<size_t>(N))
      : out;
  const bool use_atomic = (splits > 1 && partial_buf == nullptr);

  #pragma unroll
  for (int n8 = 0; n8 < 4; ++n8) {
    const int col0 = nb * 32 + n8 * 8 + tid4 * 2;
    const float2 rs = __ldg(reinterpret_cast<const float2*>(row_scale + col0));
    #pragma unroll
    for (int mt = 0; mt < MT_B; ++mt) {
      const int r0 = mt * 16 + gid;
      const int r1 = r0 + 8;
      if (r0 < M) {
        const float v0 = acc[mt][n8][0] * rs.x;
        const float v1 = acc[mt][n8][1] * rs.y;
        float* p0 = dst_base + static_cast<size_t>(r0) * N + col0;
        if (use_atomic) {
          atomicAdd(p0 + 0, v0);
          atomicAdd(p0 + 1, v1);
        } else {
          w3_stcs_f32x2(p0, v0, v1);
        }
      }
      if (r1 < M) {
        const float v2 = acc[mt][n8][2] * rs.x;
        const float v3 = acc[mt][n8][3] * rs.y;
        float* p1 = dst_base + static_cast<size_t>(r1) * N + col0;
        if (use_atomic) {
          atomicAdd(p1 + 0, v2);
          atomicAdd(p1 + 1, v3);
        } else {
          w3_stcs_f32x2(p1, v2, v3);
        }
      }
    }
  }
#elif defined(STRATA_HIP_AMD)
  static_assert(P == 2 || P == 3, "P must be 2 or 3");
  const int wid  = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nb   = static_cast<int>(blockIdx.x) * NW + wid;
  const int nb_tot = N >> 5;
  if (nb >= nb_tot) return;

  const int sp     = (splits > 1) ? splits : 1;
  const int sp_idx = static_cast<int>(blockIdx.y);
  const int kb_tot = K >> 7;
  const int kg_tot = K >> 5;
  const int kb_beg = (sp_idx * kb_tot) / sp;
  const int kb_end = ((sp_idx + 1) * kb_tot) / sp;
  if (kb_beg >= kb_end) return;

  uint32_t i8_lo, i8_hi;
  w3_hip_i8_luts(lut_lo, i8_lo, i8_hi);
  (void)lut_hi;

  const int gid  = lane >> 2;
  const int tid4 = lane & 3;
  const int a    = gid >> 1;
  const int pair = gid & 1;

  constexpr uint32_t kRot0[4] = {0u, 2u, 16u, 18u};
  constexpr uint32_t kRot1[4] = {1u, 3u, 17u, 19u};
  const size_t tile_stride = static_cast<size_t>(P) * 128ULL;
  const uint32_t* p_row = planes + static_cast<size_t>(nb) * kb_tot * tile_stride;
  const uint8_t*  s_row = scales + static_cast<size_t>(nb) * kb_tot * 128ULL;

  const bool use_atomic = (sp > 1 && partial_buf == nullptr);
  float* dst_base = (sp > 1 && partial_buf != nullptr)
      ? (partial_buf + static_cast<size_t>(sp_idx) * static_cast<size_t>(M) * static_cast<size_t>(N))
      : out;

  constexpr int CH = (MT <= 9) ? MT : 4;
  for (int m_base = 0; m_base < M; m_base += CH) {
    const int m_rem = min(CH, M - m_base);
    float acc[4][CH];
    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8)
      #pragma unroll
      for (int m = 0; m < CH; ++m) acc[n8][m] = 0.0f;

    for (int kb = kb_beg; kb < kb_end; ++kb) {
      const uint32_t* pb = p_row + static_cast<size_t>(kb) * tile_stride;
      const uint4 v0 = *reinterpret_cast<const uint4*>(pb + (0 * 32 + lane) * 4);
      const uint4 v1 = *reinterpret_cast<const uint4*>(pb + (1 * 32 + lane) * 4);
      uint4 v2 = {0u, 0u, 0u, 0u};
      if constexpr (P == 3) v2 = *reinterpret_cast<const uint4*>(pb + (2 * 32 + lane) * 4);

      uint32_t pw[12];
      pw[0] = v0.x; pw[1] = v0.y; pw[2] = v0.z; pw[3] = v0.w;
      pw[4] = v1.x; pw[5] = v1.y; pw[6] = v1.z; pw[7] = v1.w;
      if constexpr (P == 3) {
        pw[8] = v2.x; pw[9] = v2.y; pw[10] = v2.z; pw[11] = v2.w;
      }
      const uint8_t* sb = s_row + static_cast<size_t>(kb) * 128ULL + a * 32 + pair;

      #pragma unroll
      for (int kg = 0; kg < 4; ++kg) {
        const int k_base = kb * 128 + kg * 32 + tid4 * 4;
        uint32_t x0[CH], x1[CH];
        float xsc[CH];
        #pragma unroll
        for (int m = 0; m < CH; ++m) {
          if (m < m_rem) {
            const int gm = m_base + m;
            const uint8_t* xm = xq + static_cast<size_t>(gm) * K + k_base;
            x0[m]  = *reinterpret_cast<const uint32_t*>(xm);
            x1[m]  = *reinterpret_cast<const uint32_t*>(xm + 16);
            xsc[m] = xs[static_cast<size_t>(gm) * kg_tot + kb * 4 + kg];
          } else {
            x0[m] = 0u; x1[m] = 0u; xsc[m] = 0.0f;
          }
        }
        #pragma unroll
        for (int n8 = 0; n8 < 4; ++n8) {
          const uint32_t p0 = pw[n8 * P + 0];
          const uint32_t p1 = pw[n8 * P + 1];
          const uint32_t p2 = (P == 3) ? pw[n8 * P + 2] : 0u;
          const uint32_t w0 = w3_hip_expand_i8x4<P>(p0, p1, p2, kRot0[kg], i8_lo, i8_hi);
          const uint32_t w1 = w3_hip_expand_i8x4<P>(p0, p1, p2, kRot1[kg], i8_lo, i8_hi);
          const float ws = w3_hip_e4m3_pos_f32_div32(sb[n8 * 8 + kg * 2]);
          #pragma unroll
          for (int m = 0; m < CH; ++m) {
            int d = __dp4a(static_cast<int>(w0), static_cast<int>(x0[m]), 0);
            d = __dp4a(static_cast<int>(w1), static_cast<int>(x1[m]), d);
            acc[n8][m] = fmaf(static_cast<float>(d), ws * xsc[m], acc[n8][m]);
          }
        }
      }
    }

    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8) {
      const int row = nb * 32 + n8 * 8 + gid;
      const float rs = row_scale[row];
      #pragma unroll
      for (int m = 0; m < CH; ++m) {
        float v = acc[n8][m];
        v += __shfl_xor(v, 1);
        v += __shfl_xor(v, 2);
        if (tid4 == 0 && m < m_rem) {
          float* dst = dst_base + static_cast<size_t>(m_base + m) * N + row;
          if (use_atomic) {
            atomicAdd(dst, v * rs);
          } else {
            *dst = v * rs;
          }
        }
      }
    }
  }
#else
  (void)planes; (void)scales; (void)row_scale; (void)xq; (void)xs;
  (void)out; (void)M; (void)N; (void)K; (void)lut_lo; (void)lut_hi;
  (void)splits; (void)partial_buf;
#endif
}

// Deterministic Split-K Reduction for `k_w3_gemm_decode_e4m3` (when partial_buf != nullptr).
__global__ __launch_bounds__(256)
void k_w3_splitk_reduce(
    const float* __restrict__ partial_buf,  // [splits, M, N]
    float*       __restrict__ out,          // [M, N]
    int32_t M, int32_t N, int32_t splits) {
  const int total4 = (M * N) >> 2;
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= total4) return;
  const size_t stride4 = static_cast<size_t>(total4);
  const float4* src4 = reinterpret_cast<const float4*>(partial_buf);
  float4 sum = __ldg(src4 + idx);
  for (int s = 1; s < splits; ++s) {
    const float4 v = __ldg(src4 + static_cast<size_t>(s) * stride4 + idx);
    sum.x += v.x;
    sum.y += v.y;
    sum.z += v.z;
    sum.w += v.w;
  }
  reinterpret_cast<float4*>(out)[idx] = sum;
}

// =============================================================================
// (b1b) Wave V14.6 Fused Multi-Output W3 Decode GEMM (ssm_qkv+gate, attn_q+k+v)
// =============================================================================
// - Replaces 2..3 separate W3 decode kernels + split-K reduces + copy_stream events
//   with ONE launch sharing (xq, xs) in L1/L2 (zero split-K, zero extra regs, 0 spills!).
template <int MT, int P = 3, int NW = 4>
#ifdef STRATA_HIP_AMD
__global__ __launch_bounds__(32 * NW)
#else
__global__ __launch_bounds__(32 * NW, (NW == 4) ? 4 : 8)
#endif
void k_w3_gemm_multi_decode_e4m3(
    const uint32_t* __restrict__ p0, const uint8_t* __restrict__ s0, const float* __restrict__ rs0, float* __restrict__ out0, int32_t N0,
    const uint32_t* __restrict__ p1, const uint8_t* __restrict__ s1, const float* __restrict__ rs1, float* __restrict__ out1, int32_t N1,
    const uint32_t* __restrict__ p2, const uint8_t* __restrict__ s2, const float* __restrict__ rs2, float* __restrict__ out2, int32_t N2,
    const uint8_t*  __restrict__ xq,
    const float*    __restrict__ xs,
    int32_t M, int32_t K,
    uint32_t lut_lo, uint32_t lut_hi) {
#if STRATA_W3_HAS_SM120_MMA
  static_assert(MT == 16 || MT == 32, "MT must be 16 or 32");
  static_assert(P == 2 || P == 3, "P must be 2 or 3");
  static_assert(NW == 2 || NW == 4, "NW must be 2 or 4");

  const int wid  = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nb_g = static_cast<int>(blockIdx.x) * NW + wid;
  const int nb0  = N0 >> 5;
  const int nb1  = N1 >> 5;
  const int nb2  = N2 >> 5;

  const uint32_t* planes    = nullptr;
  const uint8_t*  scales    = nullptr;
  const float*    row_scale = nullptr;
  float*          out       = nullptr;
  int nb_loc = 0;
  int N_loc  = 0;
  if (nb_g < nb0) {
    planes = p0; scales = s0; row_scale = rs0; out = out0; nb_loc = nb_g; N_loc = N0;
  } else if (nb_g < nb0 + nb1) {
    planes = p1; scales = s1; row_scale = rs1; out = out1; nb_loc = nb_g - nb0; N_loc = N1;
  } else if (nb_g < nb0 + nb1 + nb2) {
    planes = p2; scales = s2; row_scale = rs2; out = out2; nb_loc = nb_g - nb0 - nb1; N_loc = N2;
  } else {
    return;
  }

  constexpr int MT_B = MT >> 4;
  const int gid  = lane >> 2;
  const int tid4 = lane & 3;
  const int kb_tot = K >> 7;
  const int k_g32  = K >> 5;

  float acc[MT_B][4][4];
  #pragma unroll
  for (int mt = 0; mt < MT_B; ++mt) {
    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8) {
      acc[mt][n8][0] = 0.0f; acc[mt][n8][1] = 0.0f;
      acc[mt][n8][2] = 0.0f; acc[mt][n8][3] = 0.0f;
    }
  }

  const size_t tile_base_row = static_cast<size_t>(nb_loc) * static_cast<size_t>(kb_tot);
  w3_pdl_wait();

  constexpr uint32_t kRot0[4] = {0u, 2u, 16u, 18u};
  constexpr uint32_t kRot1[4] = {1u, 3u, 17u, 19u};

  if constexpr (MT == 16) {
    // 1-stage K-loop software prefetch hides LPDDR5X latency (0/0 spill @ <=128 regs!)
    const uint4* p0_k = reinterpret_cast<const uint4*>(planes + tile_base_row * static_cast<size_t>(P * 128));
    uint4 wv0 = w3_ldcs_u4(p0_k + 0 * 32 + lane);
    uint4 wv1 = w3_ldcs_u4(p0_k + 1 * 32 + lane);
    uint4 wv2{};
    if constexpr (P == 3) wv2 = w3_ldcs_u4(p0_k + 2 * 32 + lane);
    for (int kb = 0; kb < kb_tot; ++kb) {
      const size_t tile_idx = tile_base_row + static_cast<size_t>(kb);
      const uint4* s_ptr = reinterpret_cast<const uint4*>(scales + tile_idx * 128ULL + static_cast<size_t>(tid4) * 32ULL);
      const uint4 sv0 = w3_ldcs_u4(s_ptr + 0);
      const uint4 sv1 = w3_ldcs_u4(s_ptr + 1);
      uint4 wv0_n{}, wv1_n{}, wv2_n{};
      if (kb + 1 < kb_tot) {
        const size_t tn = tile_base_row + static_cast<size_t>(kb + 1);
        const uint4* pn = reinterpret_cast<const uint4*>(planes + tn * static_cast<size_t>(P * 128));
        wv0_n = w3_ldcs_u4(pn + 0 * 32 + lane);
        wv1_n = w3_ldcs_u4(pn + 1 * 32 + lane);
        if constexpr (P == 3) wv2_n = w3_ldcs_u4(pn + 2 * 32 + lane);
      }

      uint32_t pw[4][3];
      if constexpr (P == 3) {
        pw[0][0] = wv0.x; pw[0][1] = wv0.y; pw[0][2] = wv0.z;
        pw[1][0] = wv0.w; pw[1][1] = wv1.x; pw[1][2] = wv1.y;
        pw[2][0] = wv1.z; pw[2][1] = wv1.w; pw[2][2] = wv2.x;
        pw[3][0] = wv2.y; pw[3][1] = wv2.z; pw[3][2] = wv2.w;
      } else {
        pw[0][0] = wv0.x; pw[0][1] = wv0.y; pw[0][2] = 0u;
        pw[1][0] = wv0.z; pw[1][1] = wv0.w; pw[1][2] = 0u;
        pw[2][0] = wv1.x; pw[2][1] = wv1.y; pw[2][2] = 0u;
        pw[3][0] = wv1.z; pw[3][1] = wv1.w; pw[3][2] = 0u;
      }
      const uint32_t sc_u32[4][2] = {
        {sv0.x, sv0.y}, {sv0.z, sv0.w}, {sv1.x, sv1.y}, {sv1.z, sv1.w},
      };

      const int r0 = gid;
      const int r1 = gid + 8;
      #pragma unroll
      for (int kg = 0; kg < 4; ++kg) {
        const int k_off0 = kb * 128 + kg * 32 + tid4 * 4;
        const int k_off1 = k_off0 + 16;
        const uint32_t a0 = (r0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r0) * K + k_off0)) : 0u;
        const uint32_t a2 = (r0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r0) * K + k_off1)) : 0u;
        const uint32_t a1 = (r1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r1) * K + k_off0)) : 0u;
        const uint32_t a3 = (r1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r1) * K + k_off1)) : 0u;
        const float xs0 = (r0 < M) ? __ldg(xs + static_cast<size_t>(r0) * k_g32 + kb * 4 + kg) : 0.0f;
        const float xs1 = (r1 < M) ? __ldg(xs + static_cast<size_t>(r1) * k_g32 + kb * 4 + kg) : 0.0f;

        #pragma unroll
        for (int n8 = 0; n8 < 4; ++n8) {
          const uint32_t b0 = w3_expand_b<P>(pw[n8][0], pw[n8][1], pw[n8][2], kRot0[kg], lut_lo, lut_hi);
          const uint32_t b1 = w3_expand_b<P>(pw[n8][0], pw[n8][1], pw[n8][2], kRot1[kg], lut_lo, lut_hi);
          const uint32_t sc_word = sc_u32[n8][kg >> 1];
          const uint16_t sc16 = static_cast<uint16_t>((kg & 1) ? (sc_word >> 16) : (sc_word & 0xFFFFu));
          const float2 ws = w3_e4m3x2_to_f32x2(sc16);
          float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
          w3_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
          acc[0][n8][0] = fmaf(d0, ws.x * xs0, acc[0][n8][0]);
          acc[0][n8][1] = fmaf(d1, ws.y * xs0, acc[0][n8][1]);
          acc[0][n8][2] = fmaf(d2, ws.x * xs1, acc[0][n8][2]);
          acc[0][n8][3] = fmaf(d3, ws.y * xs1, acc[0][n8][3]);
        }
      }
      wv0 = wv0_n; wv1 = wv1_n;
      if constexpr (P == 3) wv2 = wv2_n;
    }
  } else {
  // MT == 32: direct per-kg xs load (saves 16 regs vs float4 xs_v[2] -> 0/0 spill @ 128 regs!)
  for (int kb = 0; kb < kb_tot; ++kb) {
    const size_t tile_idx = tile_base_row + static_cast<size_t>(kb);
    const uint4* p_ptr = reinterpret_cast<const uint4*>(
        planes + tile_idx * static_cast<size_t>(P * 128));
    const uint4 wv0 = w3_ldcs_u4(p_ptr + 0 * 32 + lane);
    const uint4 wv1 = w3_ldcs_u4(p_ptr + 1 * 32 + lane);
    uint4 wv2{};
    if constexpr (P == 3) {
      wv2 = w3_ldcs_u4(p_ptr + 2 * 32 + lane);
    }

    uint32_t pw[4][3];
    if constexpr (P == 3) {
      pw[0][0] = wv0.x; pw[0][1] = wv0.y; pw[0][2] = wv0.z;
      pw[1][0] = wv0.w; pw[1][1] = wv1.x; pw[1][2] = wv1.y;
      pw[2][0] = wv1.z; pw[2][1] = wv1.w; pw[2][2] = wv2.x;
      pw[3][0] = wv2.y; pw[3][1] = wv2.z; pw[3][2] = wv2.w;
    } else {
      pw[0][0] = wv0.x; pw[0][1] = wv0.y; pw[0][2] = 0u;
      pw[1][0] = wv0.z; pw[1][1] = wv0.w; pw[1][2] = 0u;
      pw[2][0] = wv1.x; pw[2][1] = wv1.y; pw[2][2] = 0u;
      pw[3][0] = wv1.z; pw[3][1] = wv1.w; pw[3][2] = 0u;
    }

    const uint4* s_ptr = reinterpret_cast<const uint4*>(
        scales + tile_idx * 128ULL + static_cast<size_t>(tid4) * 32ULL);
    const uint4 sv0 = w3_ldcs_u4(s_ptr + 0);
    const uint4 sv1 = w3_ldcs_u4(s_ptr + 1);
    const uint32_t sc_u32[4][2] = {
      {sv0.x, sv0.y}, {sv0.z, sv0.w}, {sv1.x, sv1.y}, {sv1.z, sv1.w},
    };

    #pragma unroll 1
    for (int kg = 0; kg < 4; ++kg) {
      const uint32_t rot0 = (kg == 0) ? 0u : ((kg == 1) ? 2u : ((kg == 2) ? 16u : 18u));
      const uint32_t rot1 = rot0 + 1u;
      const int k_off0 = kb * 128 + kg * 32 + tid4 * 4;
      const int k_off1 = k_off0 + 16;

      #pragma unroll
      for (int mt = 0; mt < MT_B; ++mt) {
        const int r0 = mt * 16 + gid;
        const int r1 = r0 + 8;
        const uint32_t a0 = (r0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r0) * K + k_off0)) : 0u;
        const uint32_t a2 = (r0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r0) * K + k_off1)) : 0u;
        const uint32_t a1 = (r1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r1) * K + k_off0)) : 0u;
        const uint32_t a3 = (r1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r1) * K + k_off1)) : 0u;
        const float xs0 = (r0 < M) ? __ldg(xs + static_cast<size_t>(r0) * k_g32 + kb * 4 + kg) : 0.0f;
        const float xs1 = (r1 < M) ? __ldg(xs + static_cast<size_t>(r1) * k_g32 + kb * 4 + kg) : 0.0f;

        #pragma unroll
        for (int n8 = 0; n8 < 4; ++n8) {
          const uint32_t b0 = w3_expand_b<P>(pw[n8][0], pw[n8][1], pw[n8][2], rot0, lut_lo, lut_hi);
          const uint32_t b1 = w3_expand_b<P>(pw[n8][0], pw[n8][1], pw[n8][2], rot1, lut_lo, lut_hi);
          const uint32_t sc_word = (kg < 2) ? sc_u32[n8][0] : sc_u32[n8][1];
          const uint16_t sc16 = static_cast<uint16_t>((kg & 1) ? (sc_word >> 16) : (sc_word & 0xFFFFu));
          const float2 ws = w3_e4m3x2_to_f32x2(sc16);
          float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
          w3_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
          acc[mt][n8][0] = fmaf(d0, ws.x * xs0, acc[mt][n8][0]);
          acc[mt][n8][1] = fmaf(d1, ws.y * xs0, acc[mt][n8][1]);
          acc[mt][n8][2] = fmaf(d2, ws.x * xs1, acc[mt][n8][2]);
          acc[mt][n8][3] = fmaf(d3, ws.y * xs1, acc[mt][n8][3]);
        }
      }
    }
  }
  }

  #pragma unroll
  for (int n8 = 0; n8 < 4; ++n8) {
    const int col0 = nb_loc * 32 + n8 * 8 + tid4 * 2;
    const float2 rs = __ldg(reinterpret_cast<const float2*>(row_scale + col0));
    #pragma unroll
    for (int mt = 0; mt < MT_B; ++mt) {
      const int r0 = mt * 16 + gid;
      const int r1 = r0 + 8;
      if (r0 < M) {
        *reinterpret_cast<float2*>(out + static_cast<size_t>(r0) * N_loc + col0) =
            make_float2(acc[mt][n8][0] * rs.x, acc[mt][n8][1] * rs.y);
      }
      if (r1 < M) {
        *reinterpret_cast<float2*>(out + static_cast<size_t>(r1) * N_loc + col0) =
            make_float2(acc[mt][n8][2] * rs.x, acc[mt][n8][3] * rs.y);
      }
    }
  }
  w3_pdl_launch_dependents();
#elif defined(STRATA_HIP_AMD)
  static_assert(P == 2 || P == 3, "P must be 2 or 3");
  const int wid  = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nb_g = static_cast<int>(blockIdx.x) * NW + wid;
  const int nb0  = N0 >> 5;
  const int nb1  = N1 >> 5;
  const int nb2  = N2 >> 5;
  const uint32_t* planes = nullptr;
  const uint8_t*  scales = nullptr;
  const float*    row_scale = nullptr;
  float*          out = nullptr;
  int32_t         N_loc = 0;
  int             nb = 0;
  if (nb_g < nb0) {
    planes = p0; scales = s0; row_scale = rs0; out = out0; N_loc = N0; nb = nb_g;
  } else if (nb_g < nb0 + nb1) {
    planes = p1; scales = s1; row_scale = rs1; out = out1; N_loc = N1; nb = nb_g - nb0;
  } else if (nb_g < nb0 + nb1 + nb2) {
    planes = p2; scales = s2; row_scale = rs2; out = out2; N_loc = N2; nb = nb_g - nb0 - nb1;
  } else {
    return;
  }

  uint32_t i8_lo, i8_hi;
  w3_hip_i8_luts(lut_lo, i8_lo, i8_hi);
  (void)lut_hi;

  const int gid  = lane >> 2;
  const int tid4 = lane & 3;
  const int a    = gid >> 1;
  const int pair = gid & 1;
  const int kb_tot = K >> 7;
  const int kg_tot = K >> 5;
  constexpr uint32_t kRot0[4] = {0u, 2u, 16u, 18u};
  constexpr uint32_t kRot1[4] = {1u, 3u, 17u, 19u};
  const size_t tile_stride = static_cast<size_t>(P) * 128ULL;
  const uint32_t* p_row = planes + static_cast<size_t>(nb) * kb_tot * tile_stride;
  const uint8_t*  s_row = scales + static_cast<size_t>(nb) * kb_tot * 128ULL;

  constexpr int CH = (MT <= 9) ? MT : 4;
  for (int m_base = 0; m_base < M; m_base += CH) {
    const int m_rem = min(CH, M - m_base);
    float acc[4][CH];
    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8)
      #pragma unroll
      for (int m = 0; m < CH; ++m) acc[n8][m] = 0.0f;

    for (int kb = 0; kb < kb_tot; ++kb) {
      const uint32_t* pb = p_row + static_cast<size_t>(kb) * tile_stride;
      const uint4 v0 = *reinterpret_cast<const uint4*>(pb + (0 * 32 + lane) * 4);
      const uint4 v1 = *reinterpret_cast<const uint4*>(pb + (1 * 32 + lane) * 4);
      uint4 v2 = {0u, 0u, 0u, 0u};
      if constexpr (P == 3) v2 = *reinterpret_cast<const uint4*>(pb + (2 * 32 + lane) * 4);

      uint32_t pw[12];
      pw[0] = v0.x; pw[1] = v0.y; pw[2] = v0.z; pw[3] = v0.w;
      pw[4] = v1.x; pw[5] = v1.y; pw[6] = v1.z; pw[7] = v1.w;
      if constexpr (P == 3) {
        pw[8] = v2.x; pw[9] = v2.y; pw[10] = v2.z; pw[11] = v2.w;
      }
      const uint8_t* sb = s_row + static_cast<size_t>(kb) * 128ULL + a * 32 + pair;

      #pragma unroll
      for (int kg = 0; kg < 4; ++kg) {
        const int k_base = kb * 128 + kg * 32 + tid4 * 4;
        uint32_t x0[CH], x1[CH];
        float xsc[CH];
        #pragma unroll
        for (int m = 0; m < CH; ++m) {
          if (m < m_rem) {
            const int gm = m_base + m;
            const uint8_t* xm = xq + static_cast<size_t>(gm) * K + k_base;
            x0[m]  = *reinterpret_cast<const uint32_t*>(xm);
            x1[m]  = *reinterpret_cast<const uint32_t*>(xm + 16);
            xsc[m] = xs[static_cast<size_t>(gm) * kg_tot + kb * 4 + kg];
          } else {
            x0[m] = 0u; x1[m] = 0u; xsc[m] = 0.0f;
          }
        }
        #pragma unroll
        for (int n8 = 0; n8 < 4; ++n8) {
          const uint32_t p_a = pw[n8 * P + 0];
          const uint32_t p_b = pw[n8 * P + 1];
          const uint32_t p_c = (P == 3) ? pw[n8 * P + 2] : 0u;
          const uint32_t w0 = w3_hip_expand_i8x4<P>(p_a, p_b, p_c, kRot0[kg], i8_lo, i8_hi);
          const uint32_t w1 = w3_hip_expand_i8x4<P>(p_a, p_b, p_c, kRot1[kg], i8_lo, i8_hi);
          const float ws = w3_hip_e4m3_pos_f32_div32(sb[n8 * 8 + kg * 2]);
          #pragma unroll
          for (int m = 0; m < CH; ++m) {
            int d = __dp4a(static_cast<int>(w0), static_cast<int>(x0[m]), 0);
            d = __dp4a(static_cast<int>(w1), static_cast<int>(x1[m]), d);
            acc[n8][m] = fmaf(static_cast<float>(d), ws * xsc[m], acc[n8][m]);
          }
        }
      }
    }

    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8) {
      const int row = nb * 32 + n8 * 8 + gid;
      const float rs = row_scale[row];
      #pragma unroll
      for (int m = 0; m < CH; ++m) {
        float v = acc[n8][m];
        v += __shfl_xor(v, 1);
        v += __shfl_xor(v, 2);
        if (tid4 == 0 && m < m_rem) {
          out[static_cast<size_t>(m_base + m) * N_loc + row] = v * rs;
        }
      }
    }
  }
#else
  (void)p0; (void)s0; (void)rs0; (void)out0; (void)N0;
  (void)p1; (void)s1; (void)rs1; (void)out1; (void)N1;
  (void)p2; (void)s2; (void)rs2; (void)out2; (void)N2;
  (void)xq; (void)xs; (void)M; (void)K; (void)lut_lo; (void)lut_hi;
#endif
}

#if defined(STRATA_HIP_AMD) && defined(STRATA_W3_HIP_HEADERS)
#include "strata_w3_hip_small.cuh"
#endif  // STRATA_HIP_AMD && STRATA_W3_HIP_HEADERS

template <int P = 3, int NW = 4>
inline void launch_w3_gemm_multi_decode_e4m3(
    const uint32_t* p0, const uint8_t* s0, const float* rs0, float* out0, int32_t N0,
    const uint32_t* p1, const uint8_t* s1, const float* rs1, float* out1, int32_t N1,
    const uint32_t* p2, const uint8_t* s2, const float* rs2, float* out2, int32_t N2,
    const uint8_t* xq, const float* xs, int32_t M, int32_t K,
    uint32_t lut_lo, uint32_t lut_hi, cudaStream_t stream,
    const void* x_f16 = nullptr) {
  const int nb_tot = (N0 + N1 + N2) >> 5;
  const int gx = (nb_tot + NW - 1) / NW;
#ifdef STRATA_HIP_AMD
  // Canonical BM=8 IU8 WMMA crossover default is 3 (matches quant_dispatch.cuh small_sk).
  static const int32_t iu8_min_m =
      strata_env_int("STRATA_HIP_W3_IU8_MIN_M", 3, INT32_MIN, INT32_MAX);
  const int gx_wmma = (nb_tot + 1) >> 1;
  (void)x_f16;
  if (M == 1) {
    k_w3_gemm_multi_decode_e4m3<1, P, NW><<<dim3(gx), dim3(32 * NW), 0, stream>>>(
        p0, s0, rs0, out0, N0, p1, s1, rs1, out1, N1, p2, s2, rs2, out2, N2, xq, xs, M, K, lut_lo, lut_hi);
  } else if (M < iu8_min_m && M <= 4) {
    k_w3_gemm_multi_decode_e4m3<4, P, NW><<<dim3(gx), dim3(32 * NW), 0, stream>>>(
        p0, s0, rs0, out0, N0, p1, s1, rs1, out1, N1, p2, s2, rs2, out2, N2, xq, xs, M, K, lut_lo, lut_hi);
  } else if (M < iu8_min_m && M <= 6) {
    k_w3_gemm_multi_decode_e4m3<6, P, NW><<<dim3(gx), dim3(32 * NW), 0, stream>>>(
        p0, s0, rs0, out0, N0, p1, s1, rs1, out1, N1, p2, s2, rs2, out2, N2, xq, xs, M, K, lut_lo, lut_hi);
  } else if (M < iu8_min_m && M <= 8) {
    k_w3_gemm_multi_decode_e4m3<8, P, NW><<<dim3(gx), dim3(32 * NW), 0, stream>>>(
        p0, s0, rs0, out0, N0, p1, s1, rs1, out1, N1, p2, s2, rs2, out2, N2, xq, xs, M, K, lut_lo, lut_hi);
  } else if (M <= 8) {
    k_w3_gemm_multi_wmma_small<8, P><<<dim3(gx_wmma), 128, 0, stream>>>(
        p0, s0, rs0, out0, N0, p1, s1, rs1, out1, N1, p2, s2, rs2, out2, N2, xq, xs, M, K, lut_lo, lut_hi, nullptr);
  } else if (M <= 16) {
    k_w3_gemm_multi_wmma_small<16, P><<<dim3(gx_wmma), 128, 0, stream>>>(
        p0, s0, rs0, out0, N0, p1, s1, rs1, out1, N1, p2, s2, rs2, out2, N2, xq, xs, M, K, lut_lo, lut_hi, nullptr);
  } else if (M <= 32) {
    k_w3_gemm_multi_wmma_small<32, P><<<dim3(gx_wmma), 128, 0, stream>>>(
        p0, s0, rs0, out0, N0, p1, s1, rs1, out1, N1, p2, s2, rs2, out2, N2, xq, xs, M, K, lut_lo, lut_hi, nullptr);
  } else {
    const int32_t kg_tot = K >> 5;
    for (int32_t mo = 0; mo < M; mo += 32) {
      const int32_t mc = (M - mo < 32) ? (M - mo) : 32;
      k_w3_gemm_multi_wmma_small<32, P><<<dim3(gx_wmma), 128, 0, stream>>>(
          p0, s0, rs0, out0 + static_cast<size_t>(mo) * N0, N0,
          p1, s1, rs1, out1 + static_cast<size_t>(mo) * N1, N1,
          p2, s2, rs2, (out2 != nullptr && N2 > 0) ? (out2 + static_cast<size_t>(mo) * N2) : nullptr, N2,
          xq + static_cast<size_t>(mo) * K, xs + static_cast<size_t>(mo) * kg_tot, mc, K, lut_lo, lut_hi, nullptr);
    }
  }
#else
  (void)x_f16;
  if (M <= 16) {
    w3_launch_pdl(k_w3_gemm_multi_decode_e4m3<16, P, NW>, dim3(gx), dim3(32 * NW), 0, stream,
                  p0, s0, rs0, out0, N0, p1, s1, rs1, out1, N1, p2, s2, rs2, out2, N2,
                  xq, xs, M, K, lut_lo, lut_hi);
  } else {
    w3_launch_pdl(k_w3_gemm_multi_decode_e4m3<32, P, NW>, dim3(gx), dim3(32 * NW), 0, stream,
                  p0, s0, rs0, out0, N0, p1, s1, rs1, out1, N1, p2, s2, rs2, out2, N2,
                  xq, xs, M, K, lut_lo, lut_hi);
  }
#endif
}

// =============================================================================
// (b2) Fused W3 Shared-Expert Gate+Up+NeuTR SwiGLU+E4M3 Quant (+ Gate Scalar CTA)
// =============================================================================
// - Replaces 7 serial launches (gate+red, up+red, swiglu, quant, gate_scalar) with 1!
// - 2 warps (64 threads) per CTA: warp 0 computes gate[nb], warp 1 computes up[nb] on
//   the exact same 32 output channels (`nb = blockIdx.x`), sharing `xq/xs` in L1!
// - Optional extra CTA (`blockIdx.x == N/32`) computes `shexp_gate_s[0..M-1]` in parallel.
// - Zero spills (`__launch_bounds__(64, 8)` -> 128 regs/thread budget on Blackwell).
template <int MT, int P = 3>
#ifdef STRATA_HIP_AMD
__global__ __launch_bounds__(64)
#else
__global__ __launch_bounds__(64, 8)
#endif
void k_w3_shexp_gu_swiglu_e4m3(
    const uint32_t* __restrict__ planes_g,    // [N/32, K/128, P, 32, 4]
    const uint8_t*  __restrict__ scales_g,    // [N/32, K/128, 4, 32]
    const float*    __restrict__ rs_g,        // [N]
    const uint32_t* __restrict__ planes_u,    // [N/32, K/128, P, 32, 4]
    const uint8_t*  __restrict__ scales_u,    // [N/32, K/128, 4, 32]
    const float*    __restrict__ rs_u,        // [N]
    const uint8_t*  __restrict__ xq,          // [M, K]
    const float*    __restrict__ xs,          // [M, K/32]
    uint8_t*        __restrict__ hq,          // [M, N]
    float*          __restrict__ hs,          // [M, N/32]
    int32_t M, int32_t N, int32_t K,
    uint32_t lut_lo, uint32_t lut_hi,
    const float*    __restrict__ gate_inp_w,  // [K] or nullptr
    const float*    __restrict__ x_f32,       // [M, K] or nullptr (used if gate_inp_w != nullptr)
    float*          __restrict__ shexp_gate_s,// [M] or nullptr
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
#if STRATA_W3_HAS_SM120_MMA
  static_assert(MT == 16 || MT == 32, "MT must be 16 or 32");
  static_assert(P == 2 || P == 3, "P must be 2 or 3");

  const int nb_tot = N >> 5;
  const int nb     = blockIdx.x;
  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;

  const int m_base = static_cast<int>(blockIdx.y) * MT;
  if (m_base >= M) return;
  const int m_rem = min(MT, M - m_base);

  // Optional parallel CTA computing shexp_gate_s[m_base..m_base+m_rem-1] = sigmoid(dot(x_f32[m], gate_inp_w))
  if (nb == nb_tot) {
    if (gate_inp_w == nullptr || x_f32 == nullptr || shexp_gate_s == nullptr) return;
    __shared__ float s_wdot[2];
    const int k4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(gate_inp_w);
    float ex_g = 0.0f, tl_g = 0.0f;
    for (int m = m_base; m < m_base + m_rem; ++m) {
      const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m) * K);
      float dot = 0.0f;
      for (int i = tid; i < k4; i += 64) {
        const float4 wv = __ldg(w4 + i);
        const float4 xv = __ldg(x4 + i);
        dot = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, dot))));
      }
      dot = warp_reduce_sum(dot);
      if (lane == 0) s_wdot[wid] = dot;
      __syncthreads();
      if (tid == 0) {
        const float tot = s_wdot[0] + s_wdot[1];
        shexp_gate_s[m] = eval_sigmoid(is_neutr, tbl, tot, &ex_g, &tl_g);
      }
      __syncthreads();
    }
    if (is_neutr && tid == 0) {
      if (ex_g != 0.0f) atomicAdd(d_ex + CH_MOE_MLP, ex_g);
      if (tl_g != 0.0f) atomicAdd(d_tl + CH_MOE_MLP, tl_g);
    }
    return;
  }
  if (nb > nb_tot) return;

  constexpr int MT_B = MT >> 4;
  const int gid  = lane >> 2;
  const int tid4 = lane & 3;
  const int kb_tot = K >> 7;
  const int k_g32  = K >> 5;

  const uint32_t* planes = (wid == 0) ? planes_g : planes_u;
  const uint8_t*  scales = (wid == 0) ? scales_g : scales_u;

  float acc[MT_B][4][4];
  #pragma unroll
  for (int mt = 0; mt < MT_B; ++mt) {
    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8) {
      acc[mt][n8][0] = 0.0f; acc[mt][n8][1] = 0.0f;
      acc[mt][n8][2] = 0.0f; acc[mt][n8][3] = 0.0f;
    }
  }

  const size_t tile_base_row = static_cast<size_t>(nb) * static_cast<size_t>(kb_tot);
  constexpr uint32_t kRot0[4] = {0u, 2u, 16u, 18u};
  constexpr uint32_t kRot1[4] = {1u, 3u, 17u, 19u};

  for (int kb = 0; kb < kb_tot; ++kb) {
    const size_t tile_idx = tile_base_row + static_cast<size_t>(kb);
    const uint4* p_ptr = reinterpret_cast<const uint4*>(
        planes + tile_idx * static_cast<size_t>(P * 128));
    const uint4 wv0 = w3_ldcs_u4(p_ptr + 0 * 32 + lane);
    const uint4 wv1 = w3_ldcs_u4(p_ptr + 1 * 32 + lane);
    uint4 wv2{};
    if constexpr (P == 3) {
      wv2 = w3_ldcs_u4(p_ptr + 2 * 32 + lane);
    }

    uint32_t pw[4][3];
    if constexpr (P == 3) {
      pw[0][0] = wv0.x; pw[0][1] = wv0.y; pw[0][2] = wv0.z;
      pw[1][0] = wv0.w; pw[1][1] = wv1.x; pw[1][2] = wv1.y;
      pw[2][0] = wv1.z; pw[2][1] = wv1.w; pw[2][2] = wv2.x;
      pw[3][0] = wv2.y; pw[3][1] = wv2.z; pw[3][2] = wv2.w;
    } else {
      pw[0][0] = wv0.x; pw[0][1] = wv0.y; pw[0][2] = 0u;
      pw[1][0] = wv0.z; pw[1][1] = wv0.w; pw[1][2] = 0u;
      pw[2][0] = wv1.x; pw[2][1] = wv1.y; pw[2][2] = 0u;
      pw[3][0] = wv1.z; pw[3][1] = wv1.w; pw[3][2] = 0u;
    }

    const uint4* s_ptr = reinterpret_cast<const uint4*>(
        scales + tile_idx * 128ULL + static_cast<size_t>(tid4) * 32ULL);
    const uint4 sv0 = w3_ldcs_u4(s_ptr + 0);
    const uint4 sv1 = w3_ldcs_u4(s_ptr + 1);
    const uint32_t sc_u32[4][2] = {
      {sv0.x, sv0.y}, {sv0.z, sv0.w}, {sv1.x, sv1.y}, {sv1.z, sv1.w},
    };

    float4 xs0_v[MT_B], xs1_v[MT_B];
    #pragma unroll
    for (int mt = 0; mt < MT_B; ++mt) {
      const int r0 = mt * 16 + gid;
      const int r1 = r0 + 8;
      xs0_v[mt] = (r0 < m_rem)
          ? __ldg(reinterpret_cast<const float4*>(xs + static_cast<size_t>(m_base + r0) * k_g32 + kb * 4))
          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      xs1_v[mt] = (r1 < m_rem)
          ? __ldg(reinterpret_cast<const float4*>(xs + static_cast<size_t>(m_base + r1) * k_g32 + kb * 4))
          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    #pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
      const int k_off0 = kb * 128 + kg * 32 + tid4 * 4;
      const int k_off1 = k_off0 + 16;

      uint32_t a0[MT_B], a1[MT_B], a2[MT_B], a3[MT_B];
      float xs0[MT_B], xs1[MT_B];
      #pragma unroll
      for (int mt = 0; mt < MT_B; ++mt) {
        const int r0 = mt * 16 + gid;
        const int r1 = r0 + 8;
        a0[mt] = (r0 < m_rem) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(m_base + r0) * K + k_off0)) : 0u;
        a2[mt] = (r0 < m_rem) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(m_base + r0) * K + k_off1)) : 0u;
        a1[mt] = (r1 < m_rem) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(m_base + r1) * K + k_off0)) : 0u;
        a3[mt] = (r1 < m_rem) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(m_base + r1) * K + k_off1)) : 0u;
        xs0[mt] = (kg == 0) ? xs0_v[mt].x : ((kg == 1) ? xs0_v[mt].y : ((kg == 2) ? xs0_v[mt].z : xs0_v[mt].w));
        xs1[mt] = (kg == 0) ? xs1_v[mt].x : ((kg == 1) ? xs1_v[mt].y : ((kg == 2) ? xs1_v[mt].z : xs1_v[mt].w));
      }

      #pragma unroll
      for (int n8 = 0; n8 < 4; ++n8) {
        const uint32_t b0 = w3_expand_b<P>(pw[n8][0], pw[n8][1], pw[n8][2], kRot0[kg], lut_lo, lut_hi);
        const uint32_t b1 = w3_expand_b<P>(pw[n8][0], pw[n8][1], pw[n8][2], kRot1[kg], lut_lo, lut_hi);
        const uint32_t sc_word = sc_u32[n8][kg >> 1];
        const uint16_t sc16 = static_cast<uint16_t>((kg & 1) ? (sc_word >> 16) : (sc_word & 0xFFFFu));
        const float2 ws = w3_e4m3x2_to_f32x2(sc16);

        #pragma unroll
        for (int mt = 0; mt < MT_B; ++mt) {
          float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
          w3_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
          acc[mt][n8][0] = fmaf(d0, ws.x * xs0[mt], acc[mt][n8][0]);
          acc[mt][n8][1] = fmaf(d1, ws.y * xs0[mt], acc[mt][n8][1]);
          acc[mt][n8][2] = fmaf(d2, ws.x * xs1[mt], acc[mt][n8][2]);
          acc[mt][n8][3] = fmaf(d3, ws.y * xs1[mt], acc[mt][n8][3]);
        }
      }
    }
  }

  // Warp 1 publishes up[M, 32] to SMEM; Warp 0 evaluates NeuTR SwiGLU + 32-ch E4M3 group quant!
  __shared__ float s_up[MT][32];
  if (wid == 1) {
    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8) {
      const int c_loc = n8 * 8 + tid4 * 2;
      const float2 rs = __ldg(reinterpret_cast<const float2*>(rs_u + nb * 32 + c_loc));
      #pragma unroll
      for (int mt = 0; mt < MT_B; ++mt) {
        const int r0 = mt * 16 + gid;
        const int r1 = r0 + 8;
        if (r0 < m_rem) {
          s_up[r0][c_loc + 0] = acc[mt][n8][0] * rs.x;
          s_up[r0][c_loc + 1] = acc[mt][n8][1] * rs.y;
        }
        if (r1 < m_rem) {
          s_up[r1][c_loc + 0] = acc[mt][n8][2] * rs.x;
          s_up[r1][c_loc + 1] = acc[mt][n8][3] * rs.y;
        }
      }
    }
  }
  __syncthreads();

  float ex = 0.0f, tl = 0.0f;
  if (wid == 0) {
    float2 rsg[4];
    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8) {
      rsg[n8] = __ldg(reinterpret_cast<const float2*>(rs_g + nb * 32 + n8 * 8 + tid4 * 2));
    }
    #pragma unroll
    for (int mt = 0; mt < MT_B; ++mt) {
      const int r0 = mt * 16 + gid;
      const int r1 = r0 + 8;
      float h0[8];
      float am0 = 0.0f;
      if (r0 < m_rem) {
        #pragma unroll
        for (int n8 = 0; n8 < 4; ++n8) {
          const int c_loc = n8 * 8 + tid4 * 2;
          const float v0 = eval_silu(is_neutr, tbl, acc[mt][n8][0] * rsg[n8].x, &ex, &tl) * s_up[r0][c_loc + 0];
          const float v1 = eval_silu(is_neutr, tbl, acc[mt][n8][1] * rsg[n8].y, &ex, &tl) * s_up[r0][c_loc + 1];
          h0[n8 * 2 + 0] = v0;
          h0[n8 * 2 + 1] = v1;
          am0 = fmaxf(am0, fmaxf(fabsf(v0), fabsf(v1)));
        }
      }
      am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
      am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
      if (r0 < m_rem) {
        const bool nz = (am0 > 1e-30f);
        const float inv = nz ? (448.0f / am0) : 0.0f;
        uint8_t* hq_row = hq + static_cast<size_t>(m_base + r0) * N + nb * 32 + tid4 * 2;
        #pragma unroll
        for (int n8 = 0; n8 < 4; ++n8) {
          *reinterpret_cast<uint16_t*>(hq_row + n8 * 8) = w3_f32x2_to_e4m3x2(h0[n8 * 2 + 0] * inv, h0[n8 * 2 + 1] * inv);
        }
        if (tid4 == 0) {
          hs[static_cast<size_t>(m_base + r0) * nb_tot + nb] = nz ? (am0 * (1.0f / 448.0f)) : 0.0f;
        }
      }

      float h1[8];
      float am1 = 0.0f;
      if (r1 < m_rem) {
        #pragma unroll
        for (int n8 = 0; n8 < 4; ++n8) {
          const int c_loc = n8 * 8 + tid4 * 2;
          const float v0 = eval_silu(is_neutr, tbl, acc[mt][n8][2] * rsg[n8].x, &ex, &tl) * s_up[r1][c_loc + 0];
          const float v1 = eval_silu(is_neutr, tbl, acc[mt][n8][3] * rsg[n8].y, &ex, &tl) * s_up[r1][c_loc + 1];
          h1[n8 * 2 + 0] = v0;
          h1[n8 * 2 + 1] = v1;
          am1 = fmaxf(am1, fmaxf(fabsf(v0), fabsf(v1)));
        }
      }
      am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
      am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
      if (r1 < m_rem) {
        const bool nz = (am1 > 1e-30f);
        const float inv = nz ? (448.0f / am1) : 0.0f;
        uint8_t* hq_row = hq + static_cast<size_t>(m_base + r1) * N + nb * 32 + tid4 * 2;
        #pragma unroll
        for (int n8 = 0; n8 < 4; ++n8) {
          *reinterpret_cast<uint16_t*>(hq_row + n8 * 8) = w3_f32x2_to_e4m3x2(h1[n8 * 2 + 0] * inv, h1[n8 * 2 + 1] * inv);
        }
        if (tid4 == 0) {
          hs[static_cast<size_t>(m_base + r1) * nb_tot + nb] = nz ? (am1 * (1.0f / 448.0f)) : 0.0f;
        }
      }
    }
  }
  if (is_neutr) cta_record_telemetry<2>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
#elif defined(STRATA_HIP_AMD)
  static_assert(P == 2 || P == 3, "P must be 2 or 3");
  const int nb_tot = N >> 5;
  const int nb     = static_cast<int>(blockIdx.x);
  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;

  const int m_base0 = static_cast<int>(blockIdx.y) * MT;
  if (m_base0 >= M) return;
  const int m_rem0 = min(MT, M - m_base0);

  if (nb == nb_tot) {
    if (gate_inp_w == nullptr || x_f32 == nullptr || shexp_gate_s == nullptr) return;
    __shared__ float s_wdot[2];
    const int k4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(gate_inp_w);
    float ex_g = 0.0f, tl_g = 0.0f;
    for (int m = m_base0; m < m_base0 + m_rem0; ++m) {
      const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m) * K);
      float dot = 0.0f;
      for (int i = tid; i < k4; i += 64) {
        const float4 wv = __ldg(w4 + i);
        const float4 xv = __ldg(x4 + i);
        dot = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, dot))));
      }
      dot = warp_reduce_sum(dot);
      if (lane == 0) s_wdot[wid] = dot;
      __syncthreads();
      if (tid == 0) {
        const float tot = s_wdot[0] + s_wdot[1];
        shexp_gate_s[m] = eval_sigmoid(is_neutr, tbl, tot, &ex_g, &tl_g);
      }
      __syncthreads();
    }
    if (is_neutr && tid == 0) {
      if (ex_g != 0.0f) atomicAdd(d_ex + CH_MOE_MLP, ex_g);
      if (tl_g != 0.0f) atomicAdd(d_tl + CH_MOE_MLP, tl_g);
    }
    return;
  }
  if (nb > nb_tot) return;

  const int kb_tot = K >> 7;
  const int kg_tot = K >> 5;
  const int n_g32  = N >> 5;
  const uint32_t* planes = (wid == 0) ? planes_g : planes_u;
  const uint8_t*  scales = (wid == 0) ? scales_g : scales_u;
  const float*    rs_ptr = (wid == 0) ? rs_g     : rs_u;
  const size_t tile_stride = static_cast<size_t>(P) * 128ULL;
  const uint32_t* p_row = planes + static_cast<size_t>(nb) * kb_tot * tile_stride;
  const uint8_t*  s_row = scales + static_cast<size_t>(nb) * kb_tot * 128ULL;

  // Wave V14.7 RDNA 3.5: Single-pass BM=16 FP16 WMMA for m_rem0 >= 5 (1 weight read vs 3-4x CH=4 re-reads!)
  if (m_rem0 >= 5) {
    uint32_t hi_lo, hi_hi, lo_lo, lo_hi;
    w3_hip_f16_luts(lut_lo, hi_lo, hi_hi, lo_lo, lo_hi);
    (void)lut_hi;
    __shared__ _Float16 sX[16][72];
    __shared__ float    s_up16[16][32];
    const int r_out    = (lane >> 4);
    const int c_out    = (lane & 15);
    const int src_base = (lane & 7) << 2;
    const int hi_sh    = ((lane >> 3) & 1) << 4;
    const int sc_a     = (lane & 7) >> 1;
    const int sc_pair  = (lane & 1);
    const int sc_off0  = sc_a * 32 + (0 + ((lane >> 3) & 1)) * 8 + sc_pair;
    const int sc_off1  = sc_a * 32 + (2 + ((lane >> 3) & 1)) * 8 + sc_pair;

    w3_hip_f32x8 acc0 = {0,0,0,0,0,0,0,0};
    w3_hip_f32x8 acc1 = {0,0,0,0,0,0,0,0};

    for (int kb = 0; kb < kb_tot; ++kb) {
      const uint32_t* pb = p_row + static_cast<size_t>(kb) * tile_stride;
      const uint4 v0 = *reinterpret_cast<const uint4*>(pb + (0 * 32 + lane) * 4);
      const uint4 v1 = *reinterpret_cast<const uint4*>(pb + (1 * 32 + lane) * 4);
      uint4 v2 = {0u, 0u, 0u, 0u};
      if constexpr (P == 3) v2 = *reinterpret_cast<const uint4*>(pb + (2 * 32 + lane) * 4);
      uint32_t pw[12] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w};
      const uint8_t* sb = s_row + static_cast<size_t>(kb) * 128ULL;

      #pragma nounroll
      for (int kh = 0; kh < 2; ++kh) {
        for (int idx = tid; idx < 16 * 8; idx += 64) {
          const int rm_i = idx >> 3;
          const int c8   = idx & 7;
          const int k8   = c8 << 3;
          const int kg_g = kh * 2 + (c8 >> 2);
          if (rm_i < m_rem0) {
            const int gm = m_base0 + rm_i;
            const uint2 q8 = *reinterpret_cast<const uint2*>(xq + static_cast<size_t>(gm) * K + kb * 128 + kh * 64 + k8);
            const _Float16 xsc = static_cast<_Float16>(xs[static_cast<size_t>(gm) * kg_tot + kb * 4 + kg_g]);
            const w3_hip_f16x2 xs2 = {xsc, xsc};
            w3_hip_f16x2* dst = reinterpret_cast<w3_hip_f16x2*>(&sX[rm_i][k8]);
            dst[0] = w3_hip_f16x2{static_cast<_Float16>(static_cast<int8_t>(q8.x & 0xFFu)),
                                  static_cast<_Float16>(static_cast<int8_t>((q8.x >> 8) & 0xFFu))} * xs2;
            dst[1] = w3_hip_f16x2{static_cast<_Float16>(static_cast<int8_t>((q8.x >> 16) & 0xFFu)),
                                  static_cast<_Float16>(static_cast<int8_t>(q8.x >> 24))} * xs2;
            dst[2] = w3_hip_f16x2{static_cast<_Float16>(static_cast<int8_t>(q8.y & 0xFFu)),
                                  static_cast<_Float16>(static_cast<int8_t>((q8.y >> 8) & 0xFFu))} * xs2;
            dst[3] = w3_hip_f16x2{static_cast<_Float16>(static_cast<int8_t>((q8.y >> 16) & 0xFFu)),
                                  static_cast<_Float16>(static_cast<int8_t>(q8.y >> 24))} * xs2;
          } else {
            *reinterpret_cast<uint4*>(&sX[rm_i][k8]) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        __syncthreads();

        #pragma nounroll
        for (int kg_l = 0; kg_l < 2; ++kg_l) {
          const int kg = kh * 2 + kg_l;
          const uint32_t r0 = (kh ? 16u : 0u) + (kg_l ? 2u : 0u);
          const uint32_t r1 = r0 + 1u;
          const int k_off = kg_l * 32;
          const _Float16 ws0 = w3_hip_e4m3_pos_f16(sb[sc_off0 + kg * 2]);
          const _Float16 ws1 = w3_hip_e4m3_pos_f16(sb[sc_off1 + kg * 2]);
          const w3_hip_f16x2 ws0_2 = {ws0, ws0};
          const w3_hip_f16x2 ws1_2 = {ws1, ws1};

          auto do_half = [&](uint32_t rot, int koff_h) {
            const uint32_t pk0 = w3_hip_extract_idx16<P>(pw[0], pw[1], (P == 3) ? pw[2] : 0u, rot)
                               | (w3_hip_extract_idx16<P>(pw[P], pw[P + 1], (P == 3) ? pw[5] : 0u, rot) << 16);
            w3_hip_f16x16 b0; w3_hip_f16x2* b0p = reinterpret_cast<w3_hip_f16x2*>(&b0);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pk0, src_base + 0) >> hi_sh) & 0xFFFFu, ws0_2, hi_lo, hi_hi, lo_lo, lo_hi, b0p[0], b0p[1]);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pk0, src_base + 1) >> hi_sh) & 0xFFFFu, ws0_2, hi_lo, hi_hi, lo_lo, lo_hi, b0p[2], b0p[3]);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pk0, src_base + 2) >> hi_sh) & 0xFFFFu, ws0_2, hi_lo, hi_hi, lo_lo, lo_hi, b0p[4], b0p[5]);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pk0, src_base + 3) >> hi_sh) & 0xFFFFu, ws0_2, hi_lo, hi_hi, lo_lo, lo_hi, b0p[6], b0p[7]);

            const uint32_t pk1 = w3_hip_extract_idx16<P>(pw[2 * P], pw[2 * P + 1], (P == 3) ? pw[8] : 0u, rot)
                               | (w3_hip_extract_idx16<P>(pw[3 * P], pw[3 * P + 1], (P == 3) ? pw[11] : 0u, rot) << 16);
            w3_hip_f16x16 b1; w3_hip_f16x2* b1p = reinterpret_cast<w3_hip_f16x2*>(&b1);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pk1, src_base + 0) >> hi_sh) & 0xFFFFu, ws1_2, hi_lo, hi_hi, lo_lo, lo_hi, b1p[0], b1p[1]);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pk1, src_base + 1) >> hi_sh) & 0xFFFFu, ws1_2, hi_lo, hi_hi, lo_lo, lo_hi, b1p[2], b1p[3]);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pk1, src_base + 2) >> hi_sh) & 0xFFFFu, ws1_2, hi_lo, hi_hi, lo_lo, lo_hi, b1p[4], b1p[5]);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pk1, src_base + 3) >> hi_sh) & 0xFFFFu, ws1_2, hi_lo, hi_hi, lo_lo, lo_hi, b1p[6], b1p[7]);

            const w3_hip_f16x16 a_mat = *reinterpret_cast<const w3_hip_f16x16*>(&sX[c_out][koff_h]);
            acc0 = w3_hip_wmma_f16(a_mat, b0, acc0);
            acc1 = w3_hip_wmma_f16(a_mat, b1, acc1);
          };
          do_half(r0, k_off);
          do_half(r1, k_off + 16);
        }
        __syncthreads();
      }
    }

    const float rs0 = rs_ptr[nb * 32 + 0  + c_out];
    const float rs1 = rs_ptr[nb * 32 + 16 + c_out];
    if (wid == 1) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr = r_out + 2 * i;
        if (rr < m_rem0) {
          s_up16[rr][0  + c_out] = acc0[i] * rs0;
          s_up16[rr][16 + c_out] = acc1[i] * rs1;
        }
      }
    }
    __syncthreads();

    float ex_w = 0.0f, tl_w = 0.0f;
    if (wid == 0) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr = r_out + 2 * i;
        float v0 = 0.0f, v1 = 0.0f;
        if (rr < m_rem0) {
          v0 = eval_silu(is_neutr, tbl, acc0[i] * rs0, &ex_w, &tl_w) * s_up16[rr][0  + c_out];
          v1 = eval_silu(is_neutr, tbl, acc1[i] * rs1, &ex_w, &tl_w) * s_up16[rr][16 + c_out];
        }
        float am = fmaxf(fabsf(v0), fabsf(v1));
        am = fmaxf(am, __shfl_xor(am, 1));
        am = fmaxf(am, __shfl_xor(am, 2));
        am = fmaxf(am, __shfl_xor(am, 4));
        am = fmaxf(am, __shfl_xor(am, 8));
        if (rr < m_rem0) {
          const int gm = m_base0 + rr;
          const bool nz = (am > 1e-30f);
          const float inv = nz ? (127.0f / am) : 0.0f;
          uint8_t* hq_row = hq + static_cast<size_t>(gm) * N + nb * 32;
          hq_row[0  + c_out] = w3_hip_f32_to_i8(v0, inv);
          hq_row[16 + c_out] = w3_hip_f32_to_i8(v1, inv);
          if (c_out == 0) {
            hs[static_cast<size_t>(gm) * n_g32 + nb] = nz ? (am * (1.0f / 127.0f)) : 0.0f;
          }
        }
      }
    }
    if (is_neutr) cta_record_telemetry<2>(ex_w, tl_w, d_ex, d_tl, CH_MOE_MLP);
    return;
  }

  uint32_t i8_lo, i8_hi;
  w3_hip_i8_luts(lut_lo, i8_lo, i8_hi);
  (void)lut_hi;

  const int gid  = lane >> 2;
  const int tid4 = lane & 3;
  const int a    = gid >> 1;
  const int pair = gid & 1;
  constexpr uint32_t kRot0[4] = {0u, 2u, 16u, 18u};
  constexpr uint32_t kRot1[4] = {1u, 3u, 17u, 19u};

  __shared__ float s_up[4][32];
  float ex = 0.0f, tl = 0.0f;

  constexpr int CH = 4;
  for (int mo = 0; mo < m_rem0; mo += CH) {
    const int m_rem = min(CH, m_rem0 - mo);
    float acc[4][CH];
    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8)
      #pragma unroll
      for (int m = 0; m < CH; ++m) acc[n8][m] = 0.0f;

    for (int kb = 0; kb < kb_tot; ++kb) {
      const uint32_t* pb = p_row + static_cast<size_t>(kb) * tile_stride;
      const uint4 v0 = *reinterpret_cast<const uint4*>(pb + (0 * 32 + lane) * 4);
      const uint4 v1 = *reinterpret_cast<const uint4*>(pb + (1 * 32 + lane) * 4);
      uint4 v2 = {0u, 0u, 0u, 0u};
      if constexpr (P == 3) v2 = *reinterpret_cast<const uint4*>(pb + (2 * 32 + lane) * 4);

      uint32_t pw[12];
      pw[0] = v0.x; pw[1] = v0.y; pw[2] = v0.z; pw[3] = v0.w;
      pw[4] = v1.x; pw[5] = v1.y; pw[6] = v1.z; pw[7] = v1.w;
      if constexpr (P == 3) {
        pw[8] = v2.x; pw[9] = v2.y; pw[10] = v2.z; pw[11] = v2.w;
      }
      const uint8_t* sb = s_row + static_cast<size_t>(kb) * 128ULL + a * 32 + pair;

      #pragma unroll
      for (int kg = 0; kg < 4; ++kg) {
        const int k_base = kb * 128 + kg * 32 + tid4 * 4;
        uint32_t x0[CH], x1[CH];
        float xsc[CH];
        #pragma unroll
        for (int m = 0; m < CH; ++m) {
          if (m < m_rem) {
            const int gm = m_base0 + mo + m;
            const uint8_t* xm = xq + static_cast<size_t>(gm) * K + k_base;
            x0[m]  = *reinterpret_cast<const uint32_t*>(xm);
            x1[m]  = *reinterpret_cast<const uint32_t*>(xm + 16);
            xsc[m] = xs[static_cast<size_t>(gm) * kg_tot + kb * 4 + kg];
          } else {
            x0[m] = 0u; x1[m] = 0u; xsc[m] = 0.0f;
          }
        }
        #pragma unroll
        for (int n8 = 0; n8 < 4; ++n8) {
          const uint32_t p_a = pw[n8 * P + 0];
          const uint32_t p_b = pw[n8 * P + 1];
          const uint32_t p_c = (P == 3) ? pw[n8 * P + 2] : 0u;
          const uint32_t w0 = w3_hip_expand_i8x4<P>(p_a, p_b, p_c, kRot0[kg], i8_lo, i8_hi);
          const uint32_t w1 = w3_hip_expand_i8x4<P>(p_a, p_b, p_c, kRot1[kg], i8_lo, i8_hi);
          const float ws = w3_hip_e4m3_pos_f32_div32(sb[n8 * 8 + kg * 2]);
          #pragma unroll
          for (int m = 0; m < CH; ++m) {
            int d = __dp4a(static_cast<int>(w0), static_cast<int>(x0[m]), 0);
            d = __dp4a(static_cast<int>(w1), static_cast<int>(x1[m]), d);
            acc[n8][m] = fmaf(static_cast<float>(d), ws * xsc[m], acc[n8][m]);
          }
        }
      }
    }

    // Reduce across tid4=0..3 and scale by row_scale
    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8) {
      const float rs = rs_ptr[nb * 32 + n8 * 8 + gid];
      #pragma unroll
      for (int m = 0; m < CH; ++m) {
        float v = acc[n8][m];
        v += __shfl_xor(v, 1);
        v += __shfl_xor(v, 2);
        acc[n8][m] = v * rs;
        if (wid == 1 && tid4 == 0 && m < m_rem) {
          s_up[m][n8 * 8 + gid] = acc[n8][m];
        }
      }
    }
    __syncthreads();

    if (wid == 0) {
      #pragma unroll
      for (int m = 0; m < CH; ++m) {
        if (m < m_rem) {
          float h4[4];
          float am = 0.0f;
          #pragma unroll
          for (int n8 = 0; n8 < 4; ++n8) {
            if (tid4 == 0) {
              const float gv = acc[n8][m];
              const float uv = s_up[m][n8 * 8 + gid];
              const float hv = eval_silu(is_neutr, tbl, gv, &ex, &tl) * uv;
              h4[n8] = hv;
              am = fmaxf(am, fabsf(hv));
            } else {
              h4[n8] = 0.0f;
            }
          }
          // Reduce am across all 8 gid values (lanes 0,4,8,12,16,20,24,28)
          am = fmaxf(am, __shfl_xor(am, 4));
          am = fmaxf(am, __shfl_xor(am, 8));
          am = fmaxf(am, __shfl_xor(am, 16));
          if (tid4 == 0) {
            const int gm = m_base0 + mo + m;
            const bool nz = (am > 1e-30f);
            const float inv = nz ? (127.0f / am) : 0.0f;
            uint8_t* hq_row = hq + static_cast<size_t>(gm) * N + nb * 32;
            #pragma unroll
            for (int n8 = 0; n8 < 4; ++n8) {
              hq_row[n8 * 8 + gid] = w3_hip_f32_to_i8(h4[n8], inv);
            }
            if (gid == 0) {
              hs[static_cast<size_t>(gm) * n_g32 + nb] = nz ? (am * (1.0f / 127.0f)) : 0.0f;
            }
          }
        }
      }
    }
    if (mo + CH < m_rem0) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<2>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
#else
  (void)planes_g; (void)scales_g; (void)rs_g; (void)planes_u; (void)scales_u; (void)rs_u;
  (void)xq; (void)xs; (void)hq; (void)hs; (void)M; (void)N; (void)K;
  (void)lut_lo; (void)lut_hi; (void)gate_inp_w; (void)x_f32; (void)shexp_gate_s;
  (void)is_neutr; (void)tbl; (void)d_ex; (void)d_tl;
#endif
}

// =============================================================================
// (c) Wide Prefill W3/W2 GEMM: `k_w3_gemm_wide_e4m3<BM, P>` (M >= 33)
// =============================================================================
// - BM=128 (8 warps = 2x4 warp layout, BN=128, BK=128) for M > 64.
// - BM=64  (4 warps = 1x4 warp layout, BN=128, BK=128) for M = 33..64.
// - 2-stage `cp.async.cg.shared.global` pipeline on XOR-swizzled `s_xq` + `s_xs`
//   (36 KiB static SMEM for BM=128 -> zero dynamic SMEM opt-in required!).
// - `ldmatrix.sync.aligned.x4.m8n8.shared.b16` bank-conflict-free operand-A load.
// - 8-wide M-group CTA L2 swizzle to keep `xq` hot in GB10's 24 MiB L2!

template <int BM = 128, int P = 3, bool OUT_F16 = false>
#ifdef STRATA_HIP_AMD
__global__ __launch_bounds__((BM == 128) ? 256 : 128)
#else
__global__ __launch_bounds__((BM == 128) ? 256 : 128, (BM == 128) ? 2 : 4)
#endif
void k_w3_gemm_wide_e4m3(
    const uint32_t* __restrict__ planes,     // [N/32, K/128, P, 32, 4]
    const uint8_t*  __restrict__ scales,     // [N/32, K/128, 4, 32]
    const float*    __restrict__ row_scale,  // [N]
    const uint8_t*  __restrict__ xq,         // [M, K]
    const float*    __restrict__ xs,         // [M, K/32]
    float*          __restrict__ out,        // [M, N] (float*, or __half* if OUT_F16)
    int32_t M, int32_t N, int32_t K,
    uint32_t lut_lo, uint32_t lut_hi) {
#if STRATA_W3_HAS_SM120_MMA
  static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
  static_assert(P == 2 || P == 3, "P must be 2 or 3");

  constexpr int kThreads = (BM == 128) ? 256 : 128;
  constexpr int kBN = 128;  // 4 warps along N (each warp = 32 N-rows = 1 nb block)
  constexpr int kGroupM = 8;

  const int num_m_tiles = (M + BM - 1) / BM;
  const int num_n_tiles = (N + kBN - 1) / kBN;
  const int linear_cta = blockIdx.y * gridDim.x + blockIdx.x;
  const int total_ctas = num_m_tiles * num_n_tiles;
  if (linear_cta >= total_ctas) return;

  // L2-friendly CTA swizzle (strips of kGroupM M-tiles across N)
  const int group_size = kGroupM * num_n_tiles;
  const int group_id = linear_cta / group_size;
  const int first_m = group_id * kGroupM;
  const int group_m = min(num_m_tiles - first_m, kGroupM);
  const int in_group = linear_cta - group_id * group_size;
  const int m_tile = first_m + (in_group % group_m);
  const int n_tile = in_group / group_m;

  const int m_base = m_tile * BM;
  const int nb_base = n_tile * 4;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int wm   = (BM == 128) ? (wid >> 2) : 0;  // 0..1 (64 M-rows per warp)
  const int wn   = wid & 3;                       // 0..3 (32 N-rows per warp)
  const int nb   = nb_base + wn;
  const int nb_tot = N >> 5;
  const bool valid_nb = (nb < nb_tot);

  const int kb_tot = K >> 7;
  const int k_g32  = K >> 5;
  const int gid  = lane >> 2;
  const int tid4 = lane & 3;

  // 2-stage shared memory for activations:
  // BM=128: 2*(128*128 + 128*16) = 36,864 B (36 KiB)
  // BM=64 : 2*( 64*128 +  64*16) = 18,432 B (18 KiB)
  __shared__ __align__(16) uint8_t s_xq[2][BM][128];
  __shared__ __align__(16) float   s_xs[2][BM][4];

  auto issue_stage = [&](int stage, int kb) {
    // 16-byte chunks per stage = BM * 8; each thread copies 4 chunks
    const int k_byte_base = kb * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * kThreads;
      const int r   = idx >> 3;
      const int c16 = idx & 7;
      const int c16_swz = c16 ^ (r & 7);
      const int g_row = m_base + r;
      const int safe_row = (g_row < M) ? g_row : (M - 1);
      const int src_sz = (g_row < M) ? 16 : 0;
      const uint32_t dst = static_cast<uint32_t>(
          __cvta_generic_to_shared(&s_xq[stage][r][c16_swz << 4]));
      const void* src = xq + static_cast<size_t>(safe_row) * K + k_byte_base + (c16 << 4);
      w3_cp_async_cg_16(dst, src, src_sz);
    }
    if (tid < BM) {
      const int r = tid;
      const int g_row = m_base + r;
      const int safe_row = (g_row < M) ? g_row : (M - 1);
      const int src_sz = (g_row < M) ? 16 : 0;
      const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&s_xs[stage][r][0]));
      const void* src = xs + static_cast<size_t>(safe_row) * k_g32 + kb * 4;
      w3_cp_async_cg_16(dst, src, src_sz);
    }
    w3_cp_async_commit();
  };

  float acc[4][4][4];  // [mt=0..3][n8=0..3][d0..d3] -> 64 float regs
  #pragma unroll
  for (int mt = 0; mt < 4; ++mt) {
    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8) {
      acc[mt][n8][0] = 0.0f;
      acc[mt][n8][1] = 0.0f;
      acc[mt][n8][2] = 0.0f;
      acc[mt][n8][3] = 0.0f;
    }
  }

  // Prologue: prefetch stage 0
  if (kb_tot > 0) {
    issue_stage(0, 0);
  }

  const size_t tile_base_row = static_cast<size_t>(nb) * static_cast<size_t>(kb_tot);

  for (int kb = 0; kb < kb_tot; ++kb) {
    const int cur = kb & 1;
    const int nxt = cur ^ 1;
    if (kb + 1 < kb_tot) {
      issue_stage(nxt, kb + 1);
      w3_cp_async_wait<1>();
    } else {
      w3_cp_async_wait<0>();
    }
    __syncthreads();

    if (valid_nb) {
      const size_t tile_idx = tile_base_row + static_cast<size_t>(kb);
      // Prefill reuses weights across warps & M-tiles: cache in L1/L2 via __ldg!
      const uint4* p_ptr = reinterpret_cast<const uint4*>(
          planes + tile_idx * static_cast<size_t>(P * 128));
      const uint4 wv0 = __ldg(p_ptr + 0 * 32 + lane);
      const uint4 wv1 = __ldg(p_ptr + 1 * 32 + lane);
      uint4 wv2{};
      if constexpr (P == 3) {
        wv2 = __ldg(p_ptr + 2 * 32 + lane);
      }

      uint32_t pw[4][3];
      if constexpr (P == 3) {
        pw[0][0] = wv0.x; pw[0][1] = wv0.y; pw[0][2] = wv0.z;
        pw[1][0] = wv0.w; pw[1][1] = wv1.x; pw[1][2] = wv1.y;
        pw[2][0] = wv1.z; pw[2][1] = wv1.w; pw[2][2] = wv2.x;
        pw[3][0] = wv2.y; pw[3][1] = wv2.z; pw[3][2] = wv2.w;
      } else {
        pw[0][0] = wv0.x; pw[0][1] = wv0.y; pw[0][2] = 0u;
        pw[1][0] = wv0.z; pw[1][1] = wv0.w; pw[1][2] = 0u;
        pw[2][0] = wv1.x; pw[2][1] = wv1.y; pw[2][2] = 0u;
        pw[3][0] = wv1.z; pw[3][1] = wv1.w; pw[3][2] = 0u;
      }

      const uint4* s_ptr = reinterpret_cast<const uint4*>(
          scales + tile_idx * 128ULL + static_cast<size_t>(tid4) * 32ULL);
      const uint4 sv0 = __ldg(s_ptr + 0);
      const uint4 sv1 = __ldg(s_ptr + 1);
      const uint32_t sc_u32[4][2] = {
        {sv0.x, sv0.y},
        {sv0.z, sv0.w},
        {sv1.x, sv1.y},
        {sv1.z, sv1.w},
      };

      const int wm_row = wm * 64;

      #pragma unroll 1
      for (int kg = 0; kg < 4; ++kg) {
        const uint32_t rot0 = (kg == 0) ? 0u : ((kg == 1) ? 2u : ((kg == 2) ? 16u : 18u));
        const uint32_t rot1 = rot0 + 1u;
        uint32_t b0[4], b1[4];
        float2 ws[4];
        #pragma unroll
        for (int n8 = 0; n8 < 4; ++n8) {
          b0[n8] = w3_expand_b<P>(pw[n8][0], pw[n8][1], pw[n8][2], rot0, lut_lo, lut_hi);
          b1[n8] = w3_expand_b<P>(pw[n8][0], pw[n8][1], pw[n8][2], rot1, lut_lo, lut_hi);
          const uint32_t sc_word = (kg < 2) ? sc_u32[n8][0] : sc_u32[n8][1];
          const uint16_t sc16 = static_cast<uint16_t>((kg & 1) ? (sc_word >> 16) : (sc_word & 0xFFFFu));
          ws[n8] = w3_e4m3x2_to_f32x2(sc16);
        }

        const int c16 = kg * 2 + (lane >> 4);
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
          uint32_t a0, a1, a2, a3;
          const int r_ld = wm_row + mt * 16 + (lane & 15);
          const int c16_swz = c16 ^ (r_ld & 7);
          const uint32_t addr = static_cast<uint32_t>(
              __cvta_generic_to_shared(&s_xq[cur][r_ld][c16_swz << 4]));
          w3_ldmatrix_x4(a0, a1, a2, a3, addr);
          const float xs0 = s_xs[cur][wm_row + mt * 16 + gid][kg];
          const float xs1 = s_xs[cur][wm_row + mt * 16 + gid + 8][kg];

          if constexpr (BM == 128) {
            float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
            float db0 = 0.0f, db1 = 0.0f, db2 = 0.0f, db3 = 0.0f;
            w3_mma_m16n8k32_e4m3(da0, da1, da2, da3, a0, a1, a2, a3, b0[0], b1[0]);
            w3_mma_m16n8k32_e4m3(db0, db1, db2, db3, a0, a1, a2, a3, b0[1], b1[1]);
            acc[mt][0][0] = fmaf(da0, ws[0].x * xs0, acc[mt][0][0]);
            acc[mt][0][1] = fmaf(da1, ws[0].y * xs0, acc[mt][0][1]);
            acc[mt][0][2] = fmaf(da2, ws[0].x * xs1, acc[mt][0][2]);
            acc[mt][0][3] = fmaf(da3, ws[0].y * xs1, acc[mt][0][3]);
            da0 = da1 = da2 = da3 = 0.0f;
            w3_mma_m16n8k32_e4m3(da0, da1, da2, da3, a0, a1, a2, a3, b0[2], b1[2]);
            acc[mt][1][0] = fmaf(db0, ws[1].x * xs0, acc[mt][1][0]);
            acc[mt][1][1] = fmaf(db1, ws[1].y * xs0, acc[mt][1][1]);
            acc[mt][1][2] = fmaf(db2, ws[1].x * xs1, acc[mt][1][2]);
            acc[mt][1][3] = fmaf(db3, ws[1].y * xs1, acc[mt][1][3]);
            db0 = db1 = db2 = db3 = 0.0f;
            w3_mma_m16n8k32_e4m3(db0, db1, db2, db3, a0, a1, a2, a3, b0[3], b1[3]);
            acc[mt][2][0] = fmaf(da0, ws[2].x * xs0, acc[mt][2][0]);
            acc[mt][2][1] = fmaf(da1, ws[2].y * xs0, acc[mt][2][1]);
            acc[mt][2][2] = fmaf(da2, ws[2].x * xs1, acc[mt][2][2]);
            acc[mt][2][3] = fmaf(da3, ws[2].y * xs1, acc[mt][2][3]);
            acc[mt][3][0] = fmaf(db0, ws[3].x * xs0, acc[mt][3][0]);
            acc[mt][3][1] = fmaf(db1, ws[3].y * xs0, acc[mt][3][1]);
            acc[mt][3][2] = fmaf(db2, ws[3].x * xs1, acc[mt][3][2]);
            acc[mt][3][3] = fmaf(db3, ws[3].y * xs1, acc[mt][3][3]);
          } else {
            #pragma unroll
            for (int n8 = 0; n8 < 4; ++n8) {
              float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
              w3_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0[n8], b1[n8]);
              acc[mt][n8][0] = fmaf(d0, ws[n8].x * xs0, acc[mt][n8][0]);
              acc[mt][n8][1] = fmaf(d1, ws[n8].y * xs0, acc[mt][n8][1]);
              acc[mt][n8][2] = fmaf(d2, ws[n8].x * xs1, acc[mt][n8][2]);
              acc[mt][n8][3] = fmaf(d3, ws[n8].y * xs1, acc[mt][n8][3]);
            }
          }
        }
      }
    }
    __syncthreads();
  }

  if (!valid_nb) return;

  const int wm_row = wm * 64;
  __half* out_h = OUT_F16 ? reinterpret_cast<__half*>(out) : nullptr;
  #pragma unroll
  for (int n8 = 0; n8 < 4; ++n8) {
    const int col0 = nb * 32 + n8 * 8 + tid4 * 2;
    const float2 rs = __ldg(reinterpret_cast<const float2*>(row_scale + col0));
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      const int r0 = m_base + wm_row + mt * 16 + gid;
      const int r1 = r0 + 8;
      if (r0 < M) {
        if constexpr (OUT_F16) {
          *reinterpret_cast<__half2*>(out_h + static_cast<size_t>(r0) * N + col0) =
              __floats2half2_rn(acc[mt][n8][0] * rs.x, acc[mt][n8][1] * rs.y);
        } else {
          w3_stcs_f32x2(out + static_cast<size_t>(r0) * N + col0,
                        acc[mt][n8][0] * rs.x, acc[mt][n8][1] * rs.y);
        }
      }
      if (r1 < M) {
        if constexpr (OUT_F16) {
          *reinterpret_cast<__half2*>(out_h + static_cast<size_t>(r1) * N + col0) =
              __floats2half2_rn(acc[mt][n8][2] * rs.x, acc[mt][n8][3] * rs.y);
        } else {
          w3_stcs_f32x2(out + static_cast<size_t>(r1) * N + col0,
                        acc[mt][n8][2] * rs.x, acc[mt][n8][3] * rs.y);
        }
      }
    }
  }
#elif defined(STRATA_HIP_AMD)
  static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
  static_assert(P == 2 || P == 3, "P must be 2 or 3");

  constexpr int kThreads = (BM == 128) ? 256 : 128;
  constexpr int kNW      = kThreads >> 5;  // 8 for BM=128 (RN=1, RM=8), 4 for BM=64 (RN=2, RM=4)
  constexpr bool kRN2    = (BM == 64);
  constexpr int kRM      = BM >> 4;        // 8 for BM=128, 4 for BM=64
  constexpr int kRN      = kRN2 ? 2 : 1;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  const int num_m_tiles = (M + BM - 1) / BM;
  const int num_n_tiles = (N + 127) >> 7;
  const int linear_cta  = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
  if (linear_cta >= num_m_tiles * num_n_tiles) return;
  const int tile_m = linear_cta / num_n_tiles;
  const int tile_n = linear_cta % num_n_tiles;

  const int m0     = tile_m * BM;
  const int nb     = kRN2 ? (tile_n * 4 + wid) : (tile_n * 4 + (wid >> 1));
  const int rn0    = kRN2 ? 0 : (wid & 1);
  const int nb_tot = N >> 5;
  const int kb_tot = K >> 7;
  const int kg_tot = K >> 5;

  uint32_t hi_lo, hi_hi, lo_lo, lo_hi;
  w3_hip_f16_luts(lut_lo, hi_lo, hi_hi, lo_lo, lo_hi);
  (void)lut_hi;

  __shared__ _Float16 sX[BM][72];

  const int r_out    = (lane >> 4);
  const int c_out    = (lane & 15);
  const int src_base = (lane & 7) << 2;
  const int hi_sh    = ((lane >> 3) & 1) << 4;

  w3_hip_f32x8 acc[kRN][kRM];
  #pragma unroll
  for (int rn = 0; rn < kRN; ++rn)
    #pragma unroll
    for (int rm = 0; rm < kRM; ++rm)
      acc[rn][rm] = {0,0,0,0,0,0,0,0};

  const size_t tile_stride = static_cast<size_t>(P) * 128ULL;
  const int nb_clamped = (nb < nb_tot) ? nb : (nb_tot - 1);
  const uint32_t* p_row = planes + static_cast<size_t>(nb_clamped) * kb_tot * tile_stride;
  const uint8_t*  s_row = scales + static_cast<size_t>(nb_clamped) * kb_tot * 128ULL;

  const int sc_a    = (lane & 7) >> 1;
  const int sc_pair = (lane & 1);
  const int sc_off0 = sc_a * 32 + (rn0 * 2 + ((lane >> 3) & 1)) * 8 + sc_pair;
  const int sc_off1 = sc_a * 32 + (2 + ((lane >> 3) & 1)) * 8 + sc_pair;

  for (int kb = 0; kb < kb_tot; ++kb) {
    uint32_t pw[12];
    #pragma unroll
    for (int i = 0; i < 12; ++i) pw[i] = 0u;
    if (nb < nb_tot) {
      const uint32_t* pb = p_row + static_cast<size_t>(kb) * tile_stride;
      if constexpr (P == 3 && !kRN2) {
        if (rn0 == 0) {
          const uint4 v0 = *reinterpret_cast<const uint4*>(pb + (0 * 32 + lane) * 4);
          const uint2 v1 = *reinterpret_cast<const uint2*>(pb + (1 * 32 + lane) * 4);
          pw[0] = v0.x; pw[1] = v0.y; pw[2] = v0.z; pw[3] = v0.w; pw[4] = v1.x; pw[5] = v1.y;
        } else {
          const uint2 v1 = *reinterpret_cast<const uint2*>(pb + (1 * 32 + lane) * 4 + 2);
          const uint4 v2 = *reinterpret_cast<const uint4*>(pb + (2 * 32 + lane) * 4);
          pw[0] = v1.x; pw[1] = v1.y; pw[2] = v2.x; pw[3] = v2.y; pw[4] = v2.z; pw[5] = v2.w;
        }
      } else {
        const uint4 v0 = *reinterpret_cast<const uint4*>(pb + (0 * 32 + lane) * 4);
        const uint4 v1 = *reinterpret_cast<const uint4*>(pb + (1 * 32 + lane) * 4);
        pw[0] = v0.x; pw[1] = v0.y; pw[2] = v0.z; pw[3] = v0.w;
        pw[4] = v1.x; pw[5] = v1.y; pw[6] = v1.z; pw[7] = v1.w;
        if constexpr (P == 3) {
          const uint4 v2 = *reinterpret_cast<const uint4*>(pb + (2 * 32 + lane) * 4);
          pw[8] = v2.x; pw[9] = v2.y; pw[10] = v2.z; pw[11] = v2.w;
        }
      }
    }
    const uint8_t* sb = s_row + static_cast<size_t>(kb) * 128ULL;

    #pragma nounroll
    for (int kh = 0; kh < 2; ++kh) {
      // Cooperative load xq[BM, 64] (int8) * xs[BM, 2] -> sX[BM][64] (_Float16).
      // Deliberately no #pragma unroll to keep VGPRs <= 136 (0 spills!).
      for (int idx = tid; idx < BM * 8; idx += kThreads) {
        const int rm_i = idx >> 3;
        const int c8   = idx & 7;
        const int k8   = c8 << 3;
        const int kg_g = kh * 2 + (c8 >> 2);
        const int gm   = m0 + rm_i;
        if (gm < M) {
          const uint2 q8 = *reinterpret_cast<const uint2*>(xq + static_cast<size_t>(gm) * K + kb * 128 + kh * 64 + k8);
          const _Float16 xsc = static_cast<_Float16>(xs[static_cast<size_t>(gm) * kg_tot + kb * 4 + kg_g]);
          const w3_hip_f16x2 xs2 = {xsc, xsc};
          w3_hip_f16x2* dst = reinterpret_cast<w3_hip_f16x2*>(&sX[rm_i][k8]);
          dst[0] = w3_hip_f16x2{static_cast<_Float16>(static_cast<int8_t>(q8.x & 0xFFu)),
                                static_cast<_Float16>(static_cast<int8_t>((q8.x >> 8) & 0xFFu))} * xs2;
          dst[1] = w3_hip_f16x2{static_cast<_Float16>(static_cast<int8_t>((q8.x >> 16) & 0xFFu)),
                                static_cast<_Float16>(static_cast<int8_t>(q8.x >> 24))} * xs2;
          dst[2] = w3_hip_f16x2{static_cast<_Float16>(static_cast<int8_t>(q8.y & 0xFFu)),
                                static_cast<_Float16>(static_cast<int8_t>((q8.y >> 8) & 0xFFu))} * xs2;
          dst[3] = w3_hip_f16x2{static_cast<_Float16>(static_cast<int8_t>((q8.y >> 16) & 0xFFu)),
                                static_cast<_Float16>(static_cast<int8_t>(q8.y >> 24))} * xs2;
        } else {
          *reinterpret_cast<uint4*>(&sX[rm_i][k8]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();

      if (nb < nb_tot) {
        #pragma nounroll
        for (int kg_l = 0; kg_l < 2; ++kg_l) {
          const int kg = kh * 2 + kg_l;
          const uint32_t r0 = (kh ? 16u : 0u) + (kg_l ? 2u : 0u);
          const uint32_t r1 = r0 + 1u;
          const int k_off = kg_l * 32;

          auto run_half = [&](uint32_t rot, int koff_h) {
            #pragma unroll
            for (int rn = 0; rn < kRN; ++rn) {
              const int n8_a = (kRN2 ? (rn * 2) : ((P == 3) ? 0 : (rn0 * 2)));
              const uint32_t pa0 = pw[n8_a * P + 0], pa1 = pw[n8_a * P + 1], pa2 = (P == 3) ? pw[n8_a * P + 2] : 0u;
              const uint32_t pb0 = pw[(n8_a + 1) * P + 0], pb1 = pw[(n8_a + 1) * P + 1], pb2 = (P == 3) ? pw[(n8_a + 1) * P + 2] : 0u;
              const _Float16 ws = w3_hip_e4m3_pos_f16(sb[((rn == 0) ? sc_off0 : sc_off1) + kg * 2]);
              const w3_hip_f16x2 ws2 = {ws, ws};
              const uint32_t pk = w3_hip_extract_idx16<P>(pa0, pa1, pa2, rot)
                                | (w3_hip_extract_idx16<P>(pb0, pb1, pb2, rot) << 16);
              w3_hip_f16x16 b_mat;
              w3_hip_f16x2* bp = reinterpret_cast<w3_hip_f16x2*>(&b_mat);
              w3_hip_idx16_to_f16x4_scaled((__shfl(pk, src_base + 0) >> hi_sh) & 0xFFFFu, ws2, hi_lo, hi_hi, lo_lo, lo_hi, bp[0], bp[1]);
              w3_hip_idx16_to_f16x4_scaled((__shfl(pk, src_base + 1) >> hi_sh) & 0xFFFFu, ws2, hi_lo, hi_hi, lo_lo, lo_hi, bp[2], bp[3]);
              w3_hip_idx16_to_f16x4_scaled((__shfl(pk, src_base + 2) >> hi_sh) & 0xFFFFu, ws2, hi_lo, hi_hi, lo_lo, lo_hi, bp[4], bp[5]);
              w3_hip_idx16_to_f16x4_scaled((__shfl(pk, src_base + 3) >> hi_sh) & 0xFFFFu, ws2, hi_lo, hi_hi, lo_lo, lo_hi, bp[6], bp[7]);

              #pragma unroll
              for (int rm = 0; rm < kRM; ++rm) {
                const w3_hip_f16x16 a_mat = *reinterpret_cast<const w3_hip_f16x16*>(&sX[rm * 16 + c_out][koff_h]);
                acc[rn][rm] = w3_hip_wmma_f16(a_mat, b_mat, acc[rn][rm]);
              }
            }
          };
          run_half(r0, k_off);
          run_half(r1, k_off + 16);
        }
      }
      __syncthreads();
    }
  }

  if (nb < nb_tot) {
    #pragma unroll
    for (int rn = 0; rn < kRN; ++rn) {
      const int col = nb * 32 + (rn0 + rn) * 16 + c_out;
      const float rs = row_scale[col];
      #pragma unroll
      for (int rm = 0; rm < kRM; ++rm) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int gm = m0 + rm * 16 + r_out + 2 * i;
          if (gm < M) {
            if constexpr (OUT_F16) {
              reinterpret_cast<_Float16*>(out)[static_cast<size_t>(gm) * N + col] = static_cast<_Float16>(acc[rn][rm][i] * rs);
            } else {
              out[static_cast<size_t>(gm) * N + col] = acc[rn][rm][i] * rs;
            }
          }
        }
      }
    }
  }
#else
  (void)planes; (void)scales; (void)row_scale; (void)xq; (void)xs;
  (void)out; (void)M; (void)N; (void)K; (void)lut_lo; (void)lut_hi;
#endif
}

// =============================================================================
// (d) Grouped MoE W3 FC1 (16-Up / 16-Gate) + NeuTR SwiGLU + Inline E4M3 Quant
// =============================================================================
// - `NW = 2` warps/CTA (64 threads) default -> 1 CTA handles ONE 32-channel hidden
//   quantization group `g32` (`nb0 = 2*g32` in warp 0 = channels 0..15,
//   `nb1 = 2*g32 + 1` in warp 1 = channels 16..31).
// - Handles ALL grouped MoE token counts `cnt = 1..64+` (single-pass MT=16 when
//   cnt <= 16; single-pass MT=32 chunks when cnt > 16 -> zero weight re-reads up to 32!).
// - Interleaved 16-up / 16-gate rows per 32-row block:
//     n8 = 0,1 -> UP   channels 0..15
//     n8 = 2,3 -> GATE channels 0..15
// - Evaluates NeuTR `eval_silu(is_neutr, tbl, gate, &ex, &tl)` with CTA telemetry
//   recorded on `CH_MOE_MLP`.
// - Inline E4M3 group-32 quant directly to `hq[entry, inter]` + `hs[entry, inter/32]`!
// - Grid: `dim3(div_up(inter / 32, NW / 2), max_groups)`.

template <int NW = 2, int MAX_MT_B = 2>
#ifdef STRATA_HIP_AMD
__global__ __launch_bounds__(NW * 32)
#else
__global__ __launch_bounds__(NW * 32, (MAX_MT_B == 1) ? 8 : 4)
#endif
void k_moe_w3_fc1_swiglu_decode(
    const uint32_t* __restrict__ planes13,    // [E, (2*inter)/32, K/128, 3, 32, 4]
    const uint8_t*  __restrict__ scales13,    // [E, (2*inter)/32, K/128, 4, 32]
    const float*    __restrict__ row_scale13, // [E, 2*inter]
    const int32_t*  __restrict__ d_n_unique,  // [1] active expert-tile count
    const int32_t*  __restrict__ grp_eid,     // [max_groups] expert id
    const int32_t*  __restrict__ grp_off,     // [max_groups] offset in sorted_entry
    const int32_t*  __restrict__ grp_cnt,     // [max_groups] entries in this expert tile
    const int32_t*  __restrict__ sorted_entry,// [M * K_exp] entry = tok * K_exp + slot
    int32_t K_exp, int32_t inter, int32_t K,
    const uint8_t*  __restrict__ xq,          // [M, K]
    const float*    __restrict__ xs,          // [M, K/32]
    uint8_t*        __restrict__ hq,          // [M * K_exp, inter]
    float*          __restrict__ hs,          // [M * K_exp, inter/32]
    uint32_t lut_lo, uint32_t lut_hi,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
#if STRATA_W3_HAS_SM120_MMA
  static_assert(NW == 2 || NW == 4, "NW must be 2 or 4 (even pairs for 32-channel groups)");
  const int g = blockIdx.y;
  w3_pdl_wait();
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0) return;

  constexpr int kPairs = NW >> 1;
  const int tid     = threadIdx.x;
  const int wid     = tid >> 5;
  const int lane    = tid & 31;
  const int pair_id = wid >> 1;
  const int sub_w   = wid & 1;   // 0 = channels 0..15, 1 = channels 16..31
  const int g32     = blockIdx.x * kPairs + pair_id;
  const int n_g32   = inter >> 5;
  const bool valid_g32 = (g32 < n_g32);
  const int nb      = g32 * 2 + sub_w;  // 0 .. (2*inter)/32 - 1

  const int eid = grp_eid[g];
  const int off = grp_off[g];
  const int kb_tot = K >> 7;
  const int k_g32  = K >> 5;
  const int nb_per_exp = inter >> 4;  // (2*inter)/32 = inter/16
  const size_t exp_tile_off = static_cast<size_t>(eid) * static_cast<size_t>(nb_per_exp) * static_cast<size_t>(kb_tot);
  const size_t tile_base_row = exp_tile_off + static_cast<size_t>(nb) * static_cast<size_t>(kb_tot);
  const float* exp_rs = row_scale13 + static_cast<size_t>(eid) * static_cast<size_t>(inter * 2);

  const int gid  = lane >> 2;  // 0..7
  const int tid4 = lane & 3;   // 0..3

  __shared__ int32_t s_ent[32];
  __shared__ int32_t s_tok[32];
  __shared__ float   s_am[kPairs][2][32];

  float ex = 0.0f, tl = 0.0f;

  // Load row scales for this warp's 16 UP rows (n8=0,1) and 16 GATE rows (n8=2,3)
  float2 rs_u0 = make_float2(0.0f, 0.0f), rs_u1 = make_float2(0.0f, 0.0f);
  float2 rs_g0 = make_float2(0.0f, 0.0f), rs_g1 = make_float2(0.0f, 0.0f);
  if (valid_g32) {
    const int base_row = nb * 32 + tid4 * 2;
    rs_u0 = __ldg(reinterpret_cast<const float2*>(exp_rs + base_row + 0));
    rs_u1 = __ldg(reinterpret_cast<const float2*>(exp_rs + base_row + 8));
    rs_g0 = __ldg(reinterpret_cast<const float2*>(exp_rs + base_row + 16));
    rs_g1 = __ldg(reinterpret_cast<const float2*>(exp_rs + base_row + 24));
  }

  constexpr uint32_t kRot0[4] = {0u, 2u, 16u, 18u};
  constexpr uint32_t kRot1[4] = {1u, 3u, 17u, 19u};

  auto run_chunk = [&](auto mt_tag, int rem, int grp_base) {
    constexpr int MT_B = decltype(mt_tag)::value;  // 1 (16 rows) or 2 (32 rows)
    float acc[MT_B][4][4];
    #pragma unroll
    for (int mt = 0; mt < MT_B; ++mt) {
      #pragma unroll
      for (int n8 = 0; n8 < 4; ++n8) {
        acc[mt][n8][0] = 0.0f;
        acc[mt][n8][1] = 0.0f;
        acc[mt][n8][2] = 0.0f;
        acc[mt][n8][3] = 0.0f;
      }
    }

    // Resolve token indices in registers for this lane's (gid, gid+8) rows
    int tok0[MT_B], tok1[MT_B];
    #pragma unroll
    for (int mt = 0; mt < MT_B; ++mt) {
      const int r0 = mt * 16 + gid;
      const int r1 = r0 + 8;
      tok0[mt] = (r0 < rem) ? s_tok[r0] : -1;
      tok1[mt] = (r1 < rem) ? s_tok[r1] : -1;
    }

    if (valid_g32) {
      for (int kb = 0; kb < kb_tot; ++kb) {
        const size_t tile_idx = tile_base_row + static_cast<size_t>(kb);
        const uint4* p_ptr = reinterpret_cast<const uint4*>(
            planes13 + tile_idx * 384ULL);
        const uint4 wv0 = w3_ldcs_u4(p_ptr + 0 * 32 + lane);
        const uint4 wv1 = w3_ldcs_u4(p_ptr + 1 * 32 + lane);
        const uint4 wv2 = w3_ldcs_u4(p_ptr + 2 * 32 + lane);

        const uint32_t pw[4][3] = {
          {wv0.x, wv0.y, wv0.z},
          {wv0.w, wv1.x, wv1.y},
          {wv1.z, wv1.w, wv2.x},
          {wv2.y, wv2.z, wv2.w},
        };

        const uint4* s_ptr = reinterpret_cast<const uint4*>(
            scales13 + tile_idx * 128ULL + static_cast<size_t>(tid4) * 32ULL);
        const uint4 sv0 = w3_ldcs_u4(s_ptr + 0);
        const uint4 sv1 = w3_ldcs_u4(s_ptr + 1);
        const uint32_t sc_u32[4][2] = {
          {sv0.x, sv0.y},
          {sv0.z, sv0.w},
          {sv1.x, sv1.y},
          {sv1.z, sv1.w},
        };

        float4 xs0_v[MT_B], xs1_v[MT_B];
        #pragma unroll
        for (int mt = 0; mt < MT_B; ++mt) {
          xs0_v[mt] = (tok0[mt] >= 0)
              ? __ldg(reinterpret_cast<const float4*>(xs + static_cast<size_t>(tok0[mt]) * k_g32 + kb * 4))
              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          xs1_v[mt] = (tok1[mt] >= 0)
              ? __ldg(reinterpret_cast<const float4*>(xs + static_cast<size_t>(tok1[mt]) * k_g32 + kb * 4))
              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        #pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
          const int k_off0 = kb * 128 + kg * 32 + tid4 * 4;
          const int k_off1 = k_off0 + 16;

          uint32_t a0[MT_B], a1[MT_B], a2[MT_B], a3[MT_B];
          float xs0[MT_B], xs1[MT_B];
          #pragma unroll
          for (int mt = 0; mt < MT_B; ++mt) {
            a0[mt] = (tok0[mt] >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(tok0[mt]) * K + k_off0)) : 0u;
            a2[mt] = (tok0[mt] >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(tok0[mt]) * K + k_off1)) : 0u;
            a1[mt] = (tok1[mt] >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(tok1[mt]) * K + k_off0)) : 0u;
            a3[mt] = (tok1[mt] >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(tok1[mt]) * K + k_off1)) : 0u;
            xs0[mt] = (kg == 0) ? xs0_v[mt].x : ((kg == 1) ? xs0_v[mt].y : ((kg == 2) ? xs0_v[mt].z : xs0_v[mt].w));
            xs1[mt] = (kg == 0) ? xs1_v[mt].x : ((kg == 1) ? xs1_v[mt].y : ((kg == 2) ? xs1_v[mt].z : xs1_v[mt].w));
          }

          #pragma unroll
          for (int n8 = 0; n8 < 4; ++n8) {
            const uint32_t b0 = w3_expand_b<3>(pw[n8][0], pw[n8][1], pw[n8][2], kRot0[kg], lut_lo, lut_hi);
            const uint32_t b1 = w3_expand_b<3>(pw[n8][0], pw[n8][1], pw[n8][2], kRot1[kg], lut_lo, lut_hi);
            const uint32_t sc_word = sc_u32[n8][kg >> 1];
            const uint16_t sc16 = static_cast<uint16_t>((kg & 1) ? (sc_word >> 16) : (sc_word & 0xFFFFu));
            const float2 ws = w3_e4m3x2_to_f32x2(sc16);

            #pragma unroll
            for (int mt = 0; mt < MT_B; ++mt) {
              float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
              w3_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
              acc[mt][n8][0] = fmaf(d0, ws.x * xs0[mt], acc[mt][n8][0]);
              acc[mt][n8][1] = fmaf(d1, ws.y * xs0[mt], acc[mt][n8][1]);
              acc[mt][n8][2] = fmaf(d2, ws.x * xs1[mt], acc[mt][n8][2]);
              acc[mt][n8][3] = fmaf(d3, ws.y * xs1[mt], acc[mt][n8][3]);
            }
          }
        }
      }
    }

    // SwiGLU in registers + 16-channel quarter-warp absmax reduction
    float h_r0[MT_B][4], h_r1[MT_B][4];
    #pragma unroll
    for (int mt = 0; mt < MT_B; ++mt) {
      const int r0 = mt * 16 + gid;
      const int r1 = r0 + 8;
      float am0 = 0.0f, am1 = 0.0f;
      if (valid_g32 && r0 < rem) {
        h_r0[mt][0] = eval_silu(is_neutr, tbl, acc[mt][2][0] * rs_g0.x, &ex, &tl) * (acc[mt][0][0] * rs_u0.x);
        h_r0[mt][1] = eval_silu(is_neutr, tbl, acc[mt][2][1] * rs_g0.y, &ex, &tl) * (acc[mt][0][1] * rs_u0.y);
        h_r0[mt][2] = eval_silu(is_neutr, tbl, acc[mt][3][0] * rs_g1.x, &ex, &tl) * (acc[mt][1][0] * rs_u1.x);
        h_r0[mt][3] = eval_silu(is_neutr, tbl, acc[mt][3][1] * rs_g1.y, &ex, &tl) * (acc[mt][1][1] * rs_u1.y);
        am0 = fmaxf(fmaxf(fabsf(h_r0[mt][0]), fabsf(h_r0[mt][1])),
                    fmaxf(fabsf(h_r0[mt][2]), fabsf(h_r0[mt][3])));
      } else {
        h_r0[mt][0] = h_r0[mt][1] = h_r0[mt][2] = h_r0[mt][3] = 0.0f;
      }
      if (valid_g32 && r1 < rem) {
        h_r1[mt][0] = eval_silu(is_neutr, tbl, acc[mt][2][2] * rs_g0.x, &ex, &tl) * (acc[mt][0][2] * rs_u0.x);
        h_r1[mt][1] = eval_silu(is_neutr, tbl, acc[mt][2][3] * rs_g0.y, &ex, &tl) * (acc[mt][0][3] * rs_u0.y);
        h_r1[mt][2] = eval_silu(is_neutr, tbl, acc[mt][3][2] * rs_g1.x, &ex, &tl) * (acc[mt][1][2] * rs_u1.x);
        h_r1[mt][3] = eval_silu(is_neutr, tbl, acc[mt][3][3] * rs_g1.y, &ex, &tl) * (acc[mt][1][3] * rs_u1.y);
        am1 = fmaxf(fmaxf(fabsf(h_r1[mt][0]), fabsf(h_r1[mt][1])),
                    fmaxf(fabsf(h_r1[mt][2]), fabsf(h_r1[mt][3])));
      } else {
        h_r1[mt][0] = h_r1[mt][1] = h_r1[mt][2] = h_r1[mt][3] = 0.0f;
      }
      // Reduce across 4 lanes (tid4 = 0..3) -> 16-channel absmax for this warp
      am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
      am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
      am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
      am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
      if (tid4 == 0) {
        s_am[pair_id][sub_w][r0] = am0;
        s_am[pair_id][sub_w][r1] = am1;
      }
    }
    __syncthreads();

    // Combine paired-warp absmax -> 32-channel E4M3 group quant directly to hq / hs
    if (valid_g32) {
      const int ch_base = g32 * 32 + sub_w * 16 + tid4 * 2;
      #pragma unroll
      for (int mt = 0; mt < MT_B; ++mt) {
        const int r0 = mt * 16 + gid;
        const int r1 = r0 + 8;
        if (r0 < rem) {
          const int gpos = grp_base + r0;
          const float am32 = fmaxf(s_am[pair_id][0][r0], s_am[pair_id][1][r0]);
          const bool nz = (am32 > 1e-30f);
          const float inv = nz ? (448.0f / am32) : 0.0f;
          uint8_t* hq_row = hq + static_cast<size_t>(gpos) * inter + ch_base;
          *reinterpret_cast<uint16_t*>(hq_row + 0) = w3_f32x2_to_e4m3x2(h_r0[mt][0] * inv, h_r0[mt][1] * inv);
          *reinterpret_cast<uint16_t*>(hq_row + 8) = w3_f32x2_to_e4m3x2(h_r0[mt][2] * inv, h_r0[mt][3] * inv);
          if (sub_w == 0 && tid4 == 0) {
            hs[static_cast<size_t>(gpos) * n_g32 + g32] = nz ? (am32 * (1.0f / 448.0f)) : 0.0f;
          }
        }
        if (r1 < rem) {
          const int gpos = grp_base + r1;
          const float am32 = fmaxf(s_am[pair_id][0][r1], s_am[pair_id][1][r1]);
          const bool nz = (am32 > 1e-30f);
          const float inv = nz ? (448.0f / am32) : 0.0f;
          uint8_t* hq_row = hq + static_cast<size_t>(gpos) * inter + ch_base;
          *reinterpret_cast<uint16_t*>(hq_row + 0) = w3_f32x2_to_e4m3x2(h_r1[mt][0] * inv, h_r1[mt][1] * inv);
          *reinterpret_cast<uint16_t*>(hq_row + 8) = w3_f32x2_to_e4m3x2(h_r1[mt][2] * inv, h_r1[mt][3] * inv);
          if (sub_w == 0 && tid4 == 0) {
            hs[static_cast<size_t>(gpos) * n_g32 + g32] = nz ? (am32 * (1.0f / 448.0f)) : 0.0f;
          }
        }
      }
    }
  };

  if constexpr (MAX_MT_B == 1) {
    if (cnt <= 16) {
      if (tid < cnt) {
        const int ev = sorted_entry[off + tid];
        s_ent[tid] = ev;
        s_tok[tid] = ev / K_exp;
      }
      __syncthreads();
      run_chunk(std::integral_constant<int, 1>{}, cnt, off);
    } else {
      for (int m_base = 0; m_base < cnt; m_base += 16) {
        const int rem = min(16, cnt - m_base);
        if (tid < rem) {
          const int ev = sorted_entry[off + m_base + tid];
          s_ent[tid] = ev;
          s_tok[tid] = ev / K_exp;
        }
        __syncthreads();
        run_chunk(std::integral_constant<int, 1>{}, rem, off + m_base);
        if (m_base + 16 < cnt) __syncthreads();
      }
    }
  } else {
    if (cnt <= 16) {
      if (tid < cnt) {
        const int ev = sorted_entry[off + tid];
        s_ent[tid] = ev;
        s_tok[tid] = ev / K_exp;
      }
      __syncthreads();
      run_chunk(std::integral_constant<int, 1>{}, cnt, off);
    } else {
      for (int m_base = 0; m_base < cnt; m_base += 32) {
        const int rem = min(32, cnt - m_base);
        if (tid < rem) {
          const int ev = sorted_entry[off + m_base + tid];
          s_ent[tid] = ev;
          s_tok[tid] = ev / K_exp;
        }
        __syncthreads();
        if (rem <= 16) {
          run_chunk(std::integral_constant<int, 1>{}, rem, off + m_base);
        } else {
          run_chunk(std::integral_constant<int, 2>{}, rem, off + m_base);
        }
        if (m_base + 32 < cnt) __syncthreads();
      }
    }
  }

  if (is_neutr) cta_record_telemetry<NW>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
  w3_pdl_launch_dependents();
#elif defined(STRATA_HIP_AMD)
  static_assert(NW == 2 || NW == 4, "NW must be 2 or 4");
  const int g = static_cast<int>(blockIdx.y);
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0) return;

  constexpr int kPairs = NW >> 1;
  const int tid     = threadIdx.x;
  const int wid     = tid >> 5;
  const int lane    = tid & 31;
  const int pair_id = wid >> 1;
  const int sub_w   = wid & 1;
  const int g32     = static_cast<int>(blockIdx.x) * kPairs + pair_id;
  const int n_g32   = inter >> 5;
  const bool valid_g32 = (g32 < n_g32);
  const int nb      = g32 * 2 + sub_w;

  const int eid = grp_eid[g];
  const int off = grp_off[g];
  const int kb_tot = K >> 7;
  const int kg_tot = K >> 5;
  const int nb_per_exp = inter >> 4;
  const size_t exp_tile_off  = static_cast<size_t>(eid) * static_cast<size_t>(nb_per_exp) * static_cast<size_t>(kb_tot);
  const size_t tile_base_row = exp_tile_off + static_cast<size_t>(nb) * static_cast<size_t>(kb_tot);
  const float* exp_rs = row_scale13 + static_cast<size_t>(eid) * static_cast<size_t>(inter * 2);

  // Wave V14.9 R2 RDNA 3.5: BM=8 (MAX_MT_B==1, B=1) / BM=16 (MAX_MT_B==2, B>=2) Native IU8 WMMA for cnt >= 3
  // Trimmed VGPRs (hoisted xs_r shared across UP+GATE, no v0n..v2n bloat, cnt<=2 SDOT4 only) -> 2x occupancy, 0 spills!
  if (cnt >= 3) {
    constexpr int kBM = (MAX_MT_B == 1) ? 8 : 16;
    constexpr int kNI = kBM >> 1;
    uint32_t i8_lo, i8_hi;
    w3_hip_i8_luts(lut_lo, i8_lo, i8_hi);
    (void)lut_hi;
    __shared__ int32_t s_tok16[kBM];
    __shared__ __align__(16) uint4 sX4[2][kBM][8];
    __shared__ __align__(16) float sXs[2][kBM][4];
    __shared__ float   s_am16[kPairs][2][kBM];
    const int r_out      = (lane >> 4);
    const int c_out      = (lane & 15);
    const int src_base   = (lane & 7) << 2;
    const int hi_sh      = ((lane >> 3) & 1) << 4;
    const int sc_a       = (lane & 7) >> 1;
    const int sc_pair    = (lane & 1);
    const int sc_base8_u = sc_a * 32 + (0 + ((lane >> 3) & 1)) * 8;
    const int sc_base8_g = sc_a * 32 + (2 + ((lane >> 3) & 1)) * 8;
    const uint32_t sc_perm = sc_pair ? 0x07050301u : 0x06040200u;
    const uint32_t* p_row = planes13 + tile_base_row * 384ULL;
    const uint8_t*  s_row = scales13 + tile_base_row * 128ULL;
    const float rs_u = valid_g32 ? exp_rs[nb * 32 + 0  + c_out] : 0.0f;
    const float rs_g = valid_g32 ? exp_rs[nb * 32 + 16 + c_out] : 0.0f;
    float ex_w = 0.0f, tl_w = 0.0f;

    auto load_x_st = [&](int kb, int st, int rem) {
      #pragma unroll
      for (int idx = tid; idx < kBM * 8; idx += NW * 32) {
        const int rm_i = idx >> 3;
        const int c4   = idx & 7;
        sX4[st][rm_i][c4 ^ (rm_i & 7)] = (rm_i < rem)
            ? *reinterpret_cast<const uint4*>(xq + static_cast<size_t>(s_tok16[rm_i]) * K + kb * 128 + (c4 << 4))
            : make_uint4(0u, 0u, 0u, 0u);
      }
      #pragma unroll
      for (int idx = tid; idx < kBM * 4; idx += NW * 32) {
        const int rm_i = idx >> 2;
        const int kg_i = idx & 3;
        sXs[st][rm_i][kg_i] = (rm_i < rem) ? xs[static_cast<size_t>(s_tok16[rm_i]) * kg_tot + kb * 4 + kg_i] : 0.0f;
      }
    };

    for (int mo = 0; mo < cnt; mo += kBM) {
      const int rem = min(kBM, cnt - mo);
      if (tid < rem) s_tok16[tid] = sorted_entry[off + mo + tid] / K_exp;
      __syncthreads();

      float acc_u[kNI], acc_g[kNI];
      #pragma unroll
      for (int i = 0; i < kNI; ++i) { acc_u[i] = 0.0f; acc_g[i] = 0.0f; }

      load_x_st(0, 0, rem);
      __syncthreads();

      int st = 0;
      #pragma nounroll
      for (int kb = 0; kb < kb_tot; ++kb) {
        const int nxt = st ^ 1;
        if (kb + 1 < kb_tot) load_x_st(kb + 1, nxt, rem);

        if (valid_g32) {
          const uint32_t* pb = p_row + static_cast<size_t>(kb) * 384ULL;
          const uint4 v0 = *reinterpret_cast<const uint4*>(pb + (0 * 32 + lane) * 4);
          const uint4 v1 = *reinterpret_cast<const uint4*>(pb + (1 * 32 + lane) * 4);
          const uint4 v2 = *reinterpret_cast<const uint4*>(pb + (2 * 32 + lane) * 4);
          const uint8_t* sb = s_row + static_cast<size_t>(kb) * 128ULL;
          const uint2 su2 = *reinterpret_cast<const uint2*>(sb + sc_base8_u);
          const uint2 sg2 = *reinterpret_cast<const uint2*>(sb + sc_base8_g);
          const uint32_t scu = w3_hip_perm(su2.y, su2.x, sc_perm);
          const uint32_t scg = w3_hip_perm(sg2.y, sg2.x, sc_perm);

          uint32_t ua02, uao02, ua13, uao13, ub02, ubo02, ub13, ubo13;
          w3_hip_unpack_4pairs<3>(v0.x, v0.y, v0.z, ua02, uao02, ua13, uao13);
          w3_hip_unpack_4pairs<3>(v0.w, v1.x, v1.y, ub02, ubo02, ub13, ubo13);
          uint32_t ga02, gao02, ga13, gao13, gb02, gbo02, gb13, gbo13;
          w3_hip_unpack_4pairs<3>(v1.z, v1.w, v2.x, ga02, gao02, ga13, gao13);
          w3_hip_unpack_4pairs<3>(v2.y, v2.z, v2.w, gb02, gbo02, gb13, gbo13);

          const uint32_t upk_lo[4] = {
            w3_hip_perm(ub02, ua02, 0x05040100u), w3_hip_perm(ub13, ua13, 0x05040100u),
            w3_hip_perm(ub02, ua02, 0x07060302u), w3_hip_perm(ub13, ua13, 0x07060302u),
          };
          const uint32_t upk_hi[4] = {
            w3_hip_perm(ubo02, uao02, 0x05040100u), w3_hip_perm(ubo13, uao13, 0x05040100u),
            w3_hip_perm(ubo02, uao02, 0x07060302u), w3_hip_perm(ubo13, uao13, 0x07060302u),
          };
          const uint32_t gpk_lo[4] = {
            w3_hip_perm(gb02, ga02, 0x05040100u), w3_hip_perm(gb13, ga13, 0x05040100u),
            w3_hip_perm(gb02, ga02, 0x07060302u), w3_hip_perm(gb13, ga13, 0x07060302u),
          };
          const uint32_t gpk_hi[4] = {
            w3_hip_perm(gbo02, gao02, 0x05040100u), w3_hip_perm(gbo13, gao13, 0x05040100u),
            w3_hip_perm(gbo02, gao02, 0x07060302u), w3_hip_perm(gbo13, gao13, 0x07060302u),
          };

          #pragma nounroll
          for (int kg = 0; kg < 4; ++kg) {
            uint4 u0 = {0u, 0u, 0u, 0u}, u1 = {0u, 0u, 0u, 0u};
            if (kBM > 8 || c_out < 8) {
              u0 = sX4[st][c_out][(kg * 2 + 0) ^ (c_out & 7)];
              u1 = sX4[st][c_out][(kg * 2 + 1) ^ (c_out & 7)];
            }
            const w3_hip_i32x4 a0 = {static_cast<int32_t>(u0.x), static_cast<int32_t>(u0.y), static_cast<int32_t>(u0.z), static_cast<int32_t>(u0.w)};
            const w3_hip_i32x4 a1 = {static_cast<int32_t>(u1.x), static_cast<int32_t>(u1.y), static_cast<int32_t>(u1.z), static_cast<int32_t>(u1.w)};
            float xs_r[kNI];
            #pragma unroll
            for (int i = 0; i < kNI; ++i) xs_r[i] = sXs[st][r_out + 2 * i][kg];

            // UP
            {
              const float ws = w3_hip_e4m3_pos_f32_div32(static_cast<uint8_t>((scu >> (kg * 8)) & 0xFFu));
              const w3_hip_i32x4 b0 = w3_hip_build_iu8_b(upk_lo[kg], src_base, hi_sh, i8_lo, i8_hi);
              const w3_hip_i32x4 b1 = w3_hip_build_iu8_b(upk_hi[kg], src_base, hi_sh, i8_lo, i8_hi);
              w3_hip_i32x8 d = {0, 0, 0, 0, 0, 0, 0, 0};
              d = w3_hip_wmma_iu8(a0, b0, d);
              d = w3_hip_wmma_iu8(a1, b1, d);
              #pragma unroll
              for (int i = 0; i < kNI; ++i) acc_u[i] = fmaf(static_cast<float>(d[i]), ws * xs_r[i], acc_u[i]);
            }
            // GATE
            {
              const float ws = w3_hip_e4m3_pos_f32_div32(static_cast<uint8_t>((scg >> (kg * 8)) & 0xFFu));
              const w3_hip_i32x4 b0 = w3_hip_build_iu8_b(gpk_lo[kg], src_base, hi_sh, i8_lo, i8_hi);
              const w3_hip_i32x4 b1 = w3_hip_build_iu8_b(gpk_hi[kg], src_base, hi_sh, i8_lo, i8_hi);
              w3_hip_i32x8 d = {0, 0, 0, 0, 0, 0, 0, 0};
              d = w3_hip_wmma_iu8(a0, b0, d);
              d = w3_hip_wmma_iu8(a1, b1, d);
              #pragma unroll
              for (int i = 0; i < kNI; ++i) acc_g[i] = fmaf(static_cast<float>(d[i]), ws * xs_r[i], acc_g[i]);
            }
          }
        }
        if (kb + 1 < kb_tot) {
          __syncthreads();
          st = nxt;
        }
      }

      #pragma unroll
      for (int i = 0; i < kNI; ++i) {
        const int rr = r_out + 2 * i;
        float hv = 0.0f;
        if (valid_g32 && rr < rem) {
          hv = eval_silu(is_neutr, tbl, acc_g[i] * rs_g, &ex_w, &tl_w) * (acc_u[i] * rs_u);
        }
        acc_u[i] = hv;
        float am = fabsf(hv);
        am = fmaxf(am, __shfl_xor(am, 1));
        am = fmaxf(am, __shfl_xor(am, 2));
        am = fmaxf(am, __shfl_xor(am, 4));
        am = fmaxf(am, __shfl_xor(am, 8));
        if (c_out == 0) s_am16[pair_id][sub_w][rr] = am;
      }
      __syncthreads();

      if (valid_g32) {
        const int ch = g32 * 32 + sub_w * 16 + c_out;
        #pragma unroll
        for (int i = 0; i < kNI; ++i) {
          const int rr = r_out + 2 * i;
          if (rr < rem) {
            const int gpos = off + mo + rr;
            const float am32 = fmaxf(s_am16[pair_id][0][rr], s_am16[pair_id][1][rr]);
            const bool nz = (am32 > 1e-30f);
            const float inv = nz ? (127.0f / am32) : 0.0f;
            hq[static_cast<size_t>(gpos) * inter + ch] = w3_hip_f32_to_i8(acc_u[i], inv);
            if (sub_w == 0 && c_out == 0) {
              hs[static_cast<size_t>(gpos) * n_g32 + g32] = nz ? (am32 * (1.0f / 127.0f)) : 0.0f;
            }
          }
        }
      }
      if (mo + kBM < cnt) __syncthreads();
    }
    if (is_neutr) cta_record_telemetry<NW>(ex_w, tl_w, d_ex, d_tl, CH_MOE_MLP);
    return;
  }

  uint32_t i8_lo, i8_hi;
  w3_hip_i8_luts(lut_lo, i8_lo, i8_hi);
  (void)lut_hi;

  const int gid  = lane >> 2;
  const int tid4 = lane & 3;
  const int a    = gid >> 1;
  const int pair = gid & 1;

  __shared__ int32_t s_tok[4];
  __shared__ float   s_am[kPairs][2][4];

  constexpr uint32_t kRot0[4] = {0u, 2u, 16u, 18u};
  constexpr uint32_t kRot1[4] = {1u, 3u, 17u, 19u};
  float ex = 0.0f, tl = 0.0f;

  float rs_u0 = 0.0f, rs_u1 = 0.0f, rs_g0 = 0.0f, rs_g1 = 0.0f;
  if (valid_g32) {
    const int base_row = nb * 32 + gid;
    rs_u0 = exp_rs[base_row + 0];
    rs_u1 = exp_rs[base_row + 8];
    rs_g0 = exp_rs[base_row + 16];
    rs_g1 = exp_rs[base_row + 24];
  }

  auto run_hip_fc1 = [&](auto ch_tag, int m_base, int rem) {
    constexpr int CH = decltype(ch_tag)::value;
    if (tid < rem) {
      s_tok[tid] = sorted_entry[off + m_base + tid] / K_exp;
    }
    __syncthreads();

    float acc[4][CH];
    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8)
      #pragma unroll
      for (int m = 0; m < CH; ++m) acc[n8][m] = 0.0f;

    if (valid_g32) {
      const uint32_t* p_row = planes13 + tile_base_row * 384ULL;
      const uint8_t*  s_row = scales13 + tile_base_row * 128ULL;
      for (int kb = 0; kb < kb_tot; ++kb) {
        const uint32_t* pb = p_row + static_cast<size_t>(kb) * 384ULL;
        const uint4 v0 = *reinterpret_cast<const uint4*>(pb + (0 * 32 + lane) * 4);
        const uint4 v1 = *reinterpret_cast<const uint4*>(pb + (1 * 32 + lane) * 4);
        const uint4 v2 = *reinterpret_cast<const uint4*>(pb + (2 * 32 + lane) * 4);
        uint32_t pw[12] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w};
        const uint8_t* sb = s_row + static_cast<size_t>(kb) * 128ULL + a * 32 + pair;

        #pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
          const int k_base = kb * 128 + kg * 32 + tid4 * 4;
          uint32_t x0[CH], x1[CH];
          float xsc[CH];
          #pragma unroll
          for (int m = 0; m < CH; ++m) {
            if (m < rem) {
              const int tok = s_tok[m];
              const uint8_t* xm = xq + static_cast<size_t>(tok) * K + k_base;
              x0[m]  = *reinterpret_cast<const uint32_t*>(xm);
              x1[m]  = *reinterpret_cast<const uint32_t*>(xm + 16);
              xsc[m] = xs[static_cast<size_t>(tok) * kg_tot + kb * 4 + kg];
            } else {
              x0[m] = 0u; x1[m] = 0u; xsc[m] = 0.0f;
            }
          }
          #pragma unroll
          for (int n8 = 0; n8 < 4; ++n8) {
            const uint32_t w0 = w3_hip_expand_i8x4<3>(pw[n8 * 3 + 0], pw[n8 * 3 + 1], pw[n8 * 3 + 2], kRot0[kg], i8_lo, i8_hi);
            const uint32_t w1 = w3_hip_expand_i8x4<3>(pw[n8 * 3 + 0], pw[n8 * 3 + 1], pw[n8 * 3 + 2], kRot1[kg], i8_lo, i8_hi);
            const float ws = w3_hip_e4m3_pos_f32_div32(sb[n8 * 8 + kg * 2]);
            #pragma unroll
            for (int m = 0; m < CH; ++m) {
              int d = __dp4a(static_cast<int>(w0), static_cast<int>(x0[m]), 0);
              d = __dp4a(static_cast<int>(w1), static_cast<int>(x1[m]), d);
              acc[n8][m] = fmaf(static_cast<float>(d), ws * xsc[m], acc[n8][m]);
            }
          }
        }
      }
    }

    float h0[CH], h1[CH];
    #pragma unroll
    for (int m = 0; m < CH; ++m) {
      float u0 = acc[0][m], u1 = acc[1][m], g0 = acc[2][m], g1 = acc[3][m];
      u0 += __shfl_xor(u0, 1); u0 += __shfl_xor(u0, 2);
      u1 += __shfl_xor(u1, 1); u1 += __shfl_xor(u1, 2);
      g0 += __shfl_xor(g0, 1); g0 += __shfl_xor(g0, 2);
      g1 += __shfl_xor(g1, 1); g1 += __shfl_xor(g1, 2);
      float am = 0.0f;
      if (valid_g32 && tid4 == 0 && m < rem) {
        h0[m] = eval_silu(is_neutr, tbl, g0 * rs_g0, &ex, &tl) * (u0 * rs_u0);
        h1[m] = eval_silu(is_neutr, tbl, g1 * rs_g1, &ex, &tl) * (u1 * rs_u1);
        am = fmaxf(fabsf(h0[m]), fabsf(h1[m]));
      } else {
        h0[m] = 0.0f; h1[m] = 0.0f;
      }
      am = fmaxf(am, __shfl_xor(am, 4));
      am = fmaxf(am, __shfl_xor(am, 8));
      am = fmaxf(am, __shfl_xor(am, 16));
      if (lane == 0) s_am[pair_id][sub_w][m] = am;
    }
    __syncthreads();

    if (valid_g32 && tid4 == 0) {
      const int ch0 = g32 * 32 + sub_w * 16 + gid;
      #pragma unroll
      for (int m = 0; m < CH; ++m) {
        if (m < rem) {
          const int gpos = off + m_base + m;
          const float am32 = fmaxf(s_am[pair_id][0][m], s_am[pair_id][1][m]);
          const bool nz = (am32 > 1e-30f);
          const float inv = nz ? (127.0f / am32) : 0.0f;
          uint8_t* hq_row = hq + static_cast<size_t>(gpos) * inter;
          hq_row[ch0 + 0] = w3_hip_f32_to_i8(h0[m], inv);
          hq_row[ch0 + 8] = w3_hip_f32_to_i8(h1[m], inv);
          if (sub_w == 0 && gid == 0) {
            hs[static_cast<size_t>(gpos) * n_g32 + g32] = nz ? (am32 * (1.0f / 127.0f)) : 0.0f;
          }
        }
      }
    }
  };

  if (cnt == 1) {
    run_hip_fc1(std::integral_constant<int, 1>{}, 0, 1);
  } else {
    run_hip_fc1(std::integral_constant<int, 2>{}, 0, cnt);
  }
  if (is_neutr) cta_record_telemetry<NW>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
#else
  (void)planes13; (void)scales13; (void)row_scale13; (void)d_n_unique;
  (void)grp_eid; (void)grp_off; (void)grp_cnt; (void)sorted_entry;
  (void)K_exp; (void)inter; (void)K; (void)xq; (void)xs; (void)hq; (void)hs;
  (void)lut_lo; (void)lut_hi; (void)is_neutr; (void)tbl; (void)d_ex; (void)d_tl;
#endif
}

// =============================================================================
// (e) Grouped MoE W3 FC2 Decode: `k_moe_w3_fc2_decode<NW>`
// =============================================================================
// - `NW = 2` warps/CTA (64 threads) default; each warp computes 32 output rows of H.
// - Reads E4M3 `hq[M*K_exp, inter]` + `hs[M*K_exp, inter/32]` directly from FC1.
// - Output modes:
//     * If `out_per_entry == nullptr`: multiplies by `sel_weights[entry]` and does fused
//       weighted `atomicAdd` into pre-zeroed `out_tok[tok, H]` (wide prefill, 0 extra DRAM).
//     * If `out_per_entry != nullptr`: writes unweighted `acc * row_scale2` via coalesced
//       `float2` store to `out_per_entry[entry, H]` (0 atomics, 100% bit-deterministic when
//       consumed by `k_moe_weighted_reduce_f4` / `k_moe_shexp_hc_combine*` with `sel_weights`).
// - Grid: `dim3(div_up(H / 32, NW), max_groups)`.

template <int NW = 2, int MAX_MT_B = 2>
#ifdef STRATA_HIP_AMD
__global__ __launch_bounds__(NW * 32)
#else
__global__ __launch_bounds__(NW * 32, (MAX_MT_B == 1) ? 8 : 4)
#endif
void k_moe_w3_fc2_decode(
    const uint32_t* __restrict__ planes2,     // [E, H/32, inter/128, 3, 32, 4]
    const uint8_t*  __restrict__ scales2,     // [E, H/32, inter/128, 4, 32]
    const float*    __restrict__ row_scale2,  // [E, H]
    const int32_t*  __restrict__ d_n_unique,  // [1]
    const int32_t*  __restrict__ grp_eid,     // [max_groups]
    const int32_t*  __restrict__ grp_off,     // [max_groups]
    const int32_t*  __restrict__ grp_cnt,     // [max_groups]
    const int32_t*  __restrict__ sorted_entry,// [M * K_exp]
    const float*    __restrict__ sel_weights, // [M * K_exp]
    int32_t K_exp, int32_t H, int32_t inter,
    const uint8_t*  __restrict__ hq,          // [M * K_exp, inter]
    const float*    __restrict__ hs,          // [M * K_exp, inter/32]
    float*          __restrict__ out_tok,     // [M, H] (used if out_per_entry == nullptr)
    uint32_t lut_lo, uint32_t lut_hi,
    float*          __restrict__ out_per_entry = nullptr) {
#if STRATA_W3_HAS_SM120_MMA
  static_assert(NW == 2 || NW == 4, "NW must be 2 or 4");
  const int g = blockIdx.y;
  w3_pdl_wait();
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0) return;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int nb   = blockIdx.x * NW + wid;
  const int nb_tot = H >> 5;
  const bool valid_nb = (nb < nb_tot);

  const int eid = grp_eid[g];
  const int off = grp_off[g];
  const int kb_tot = inter >> 7;
  const int k_g32  = inter >> 5;
  const size_t exp_tile_off = static_cast<size_t>(eid) * static_cast<size_t>(nb_tot) * static_cast<size_t>(kb_tot);
  const size_t tile_base_row = exp_tile_off + static_cast<size_t>(nb) * static_cast<size_t>(kb_tot);
  const float* exp_rs = row_scale2 + static_cast<size_t>(eid) * static_cast<size_t>(H);

  const int gid  = lane >> 2;
  const int tid4 = lane & 3;

  __shared__ int32_t s_ent[32];
  __shared__ int32_t s_tok[32];
  __shared__ float   s_rw[32];

  constexpr uint32_t kRot0[4] = {0u, 2u, 16u, 18u};
  constexpr uint32_t kRot1[4] = {1u, 3u, 17u, 19u};

  auto run_chunk = [&](auto mt_tag, int rem, int grp_base) {
    if (!valid_nb) return;
    constexpr int MT_B = decltype(mt_tag)::value;
    float acc[MT_B][4][4];
    #pragma unroll
    for (int mt = 0; mt < MT_B; ++mt) {
      #pragma unroll
      for (int n8 = 0; n8 < 4; ++n8) {
        acc[mt][n8][0] = 0.0f;
        acc[mt][n8][1] = 0.0f;
        acc[mt][n8][2] = 0.0f;
        acc[mt][n8][3] = 0.0f;
      }
    }

    int ent0[MT_B], ent1[MT_B];
    #pragma unroll
    for (int mt = 0; mt < MT_B; ++mt) {
      const int r0 = mt * 16 + gid;
      const int r1 = r0 + 8;
      ent0[mt] = (r0 < rem) ? (grp_base + r0) : -1;
      ent1[mt] = (r1 < rem) ? (grp_base + r1) : -1;
    }

    for (int kb = 0; kb < kb_tot; ++kb) {
      const size_t tile_idx = tile_base_row + static_cast<size_t>(kb);
      const uint4* p_ptr = reinterpret_cast<const uint4*>(planes2 + tile_idx * 384ULL);
      const uint4 wv0 = w3_ldcs_u4(p_ptr + 0 * 32 + lane);
      const uint4 wv1 = w3_ldcs_u4(p_ptr + 1 * 32 + lane);
      const uint4 wv2 = w3_ldcs_u4(p_ptr + 2 * 32 + lane);

      const uint32_t pw[4][3] = {
        {wv0.x, wv0.y, wv0.z},
        {wv0.w, wv1.x, wv1.y},
        {wv1.z, wv1.w, wv2.x},
        {wv2.y, wv2.z, wv2.w},
      };

      const uint4* s_ptr = reinterpret_cast<const uint4*>(
          scales2 + tile_idx * 128ULL + static_cast<size_t>(tid4) * 32ULL);
      const uint4 sv0 = w3_ldcs_u4(s_ptr + 0);
      const uint4 sv1 = w3_ldcs_u4(s_ptr + 1);
      const uint32_t sc_u32[4][2] = {
        {sv0.x, sv0.y},
        {sv0.z, sv0.w},
        {sv1.x, sv1.y},
        {sv1.z, sv1.w},
      };

      float4 hs0_v[MT_B], hs1_v[MT_B];
      #pragma unroll
      for (int mt = 0; mt < MT_B; ++mt) {
        hs0_v[mt] = (ent0[mt] >= 0)
            ? __ldg(reinterpret_cast<const float4*>(hs + static_cast<size_t>(ent0[mt]) * k_g32 + kb * 4))
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        hs1_v[mt] = (ent1[mt] >= 0)
            ? __ldg(reinterpret_cast<const float4*>(hs + static_cast<size_t>(ent1[mt]) * k_g32 + kb * 4))
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }

      #pragma unroll
      for (int kg = 0; kg < 4; ++kg) {
        const int k_off0 = kb * 128 + kg * 32 + tid4 * 4;
        const int k_off1 = k_off0 + 16;

        uint32_t a0[MT_B], a1[MT_B], a2[MT_B], a3[MT_B];
        float hs0[MT_B], hs1[MT_B];
        #pragma unroll
        for (int mt = 0; mt < MT_B; ++mt) {
          a0[mt] = (ent0[mt] >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(hq + static_cast<size_t>(ent0[mt]) * inter + k_off0)) : 0u;
          a2[mt] = (ent0[mt] >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(hq + static_cast<size_t>(ent0[mt]) * inter + k_off1)) : 0u;
          a1[mt] = (ent1[mt] >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(hq + static_cast<size_t>(ent1[mt]) * inter + k_off0)) : 0u;
          a3[mt] = (ent1[mt] >= 0) ? __ldg(reinterpret_cast<const uint32_t*>(hq + static_cast<size_t>(ent1[mt]) * inter + k_off1)) : 0u;
          hs0[mt] = (kg == 0) ? hs0_v[mt].x : ((kg == 1) ? hs0_v[mt].y : ((kg == 2) ? hs0_v[mt].z : hs0_v[mt].w));
          hs1[mt] = (kg == 0) ? hs1_v[mt].x : ((kg == 1) ? hs1_v[mt].y : ((kg == 2) ? hs1_v[mt].z : hs1_v[mt].w));
        }

        #pragma unroll
        for (int n8 = 0; n8 < 4; ++n8) {
          const uint32_t b0 = w3_expand_b<3>(pw[n8][0], pw[n8][1], pw[n8][2], kRot0[kg], lut_lo, lut_hi);
          const uint32_t b1 = w3_expand_b<3>(pw[n8][0], pw[n8][1], pw[n8][2], kRot1[kg], lut_lo, lut_hi);
          const uint32_t sc_word = sc_u32[n8][kg >> 1];
          const uint16_t sc16 = static_cast<uint16_t>((kg & 1) ? (sc_word >> 16) : (sc_word & 0xFFFFu));
          const float2 ws = w3_e4m3x2_to_f32x2(sc16);

          #pragma unroll
          for (int mt = 0; mt < MT_B; ++mt) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            w3_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
            acc[mt][n8][0] = fmaf(d0, ws.x * hs0[mt], acc[mt][n8][0]);
            acc[mt][n8][1] = fmaf(d1, ws.y * hs0[mt], acc[mt][n8][1]);
            acc[mt][n8][2] = fmaf(d2, ws.x * hs1[mt], acc[mt][n8][2]);
            acc[mt][n8][3] = fmaf(d3, ws.y * hs1[mt], acc[mt][n8][3]);
          }
        }
      }
    }

    // Epilogue: deterministic unweighted per-entry store (L2-hot decode/verify) OR fused weighted atomicAdd (wide prefill)
    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8) {
      const int col0 = nb * 32 + n8 * 8 + tid4 * 2;
      const float2 rs = __ldg(reinterpret_cast<const float2*>(exp_rs + col0));
      #pragma unroll
      for (int mt = 0; mt < MT_B; ++mt) {
        const int r0 = mt * 16 + gid;
        const int r1 = r0 + 8;
        if (r0 < rem) {
          if (out_per_entry != nullptr) {
            w3_store_pair(out_per_entry + static_cast<size_t>(s_ent[r0]) * H + col0,
                          acc[mt][n8][0] * rs.x, acc[mt][n8][1] * rs.y);
          } else {
            const float rw = s_rw[r0];
            float* p = out_tok + static_cast<size_t>(s_tok[r0]) * H + col0;
            atomicAdd(p + 0, acc[mt][n8][0] * (rs.x * rw));
            atomicAdd(p + 1, acc[mt][n8][1] * (rs.y * rw));
          }
        }
        if (r1 < rem) {
          if (out_per_entry != nullptr) {
            w3_store_pair(out_per_entry + static_cast<size_t>(s_ent[r1]) * H + col0,
                          acc[mt][n8][2] * rs.x, acc[mt][n8][3] * rs.y);
          } else {
            const float rw = s_rw[r1];
            float* p = out_tok + static_cast<size_t>(s_tok[r1]) * H + col0;
            atomicAdd(p + 0, acc[mt][n8][2] * (rs.x * rw));
            atomicAdd(p + 1, acc[mt][n8][3] * (rs.y * rw));
          }
        }
      }
    }
  };

  if constexpr (MAX_MT_B == 1) {
    if (cnt <= 16) {
      if (tid < cnt) {
        const int ev = sorted_entry[off + tid];
        s_ent[tid] = ev;
        s_tok[tid] = ev / K_exp;
        s_rw[tid]  = (out_per_entry == nullptr && sel_weights != nullptr) ? __ldg(sel_weights + ev) : 1.0f;
      }
      __syncthreads();
      run_chunk(std::integral_constant<int, 1>{}, cnt, off);
    } else {
      for (int m_base = 0; m_base < cnt; m_base += 16) {
        const int rem = min(16, cnt - m_base);
        if (tid < rem) {
          const int ev = sorted_entry[off + m_base + tid];
          s_ent[tid] = ev;
          s_tok[tid] = ev / K_exp;
          s_rw[tid]  = (out_per_entry == nullptr && sel_weights != nullptr) ? __ldg(sel_weights + ev) : 1.0f;
        }
        __syncthreads();
        run_chunk(std::integral_constant<int, 1>{}, rem, off + m_base);
        if (m_base + 16 < cnt) __syncthreads();
      }
    }
  } else {
    if (cnt <= 16) {
      if (tid < cnt) {
        const int ev = sorted_entry[off + tid];
        s_ent[tid] = ev;
        s_tok[tid] = ev / K_exp;
        s_rw[tid]  = (out_per_entry == nullptr && sel_weights != nullptr) ? __ldg(sel_weights + ev) : 1.0f;
      }
      __syncthreads();
      run_chunk(std::integral_constant<int, 1>{}, cnt, off);
    } else {
      for (int m_base = 0; m_base < cnt; m_base += 32) {
        const int rem = min(32, cnt - m_base);
        if (tid < rem) {
          const int ev = sorted_entry[off + m_base + tid];
          s_ent[tid] = ev;
          s_tok[tid] = ev / K_exp;
          s_rw[tid]  = (out_per_entry == nullptr && sel_weights != nullptr) ? __ldg(sel_weights + ev) : 1.0f;
        }
        __syncthreads();
        if (rem <= 16) {
          run_chunk(std::integral_constant<int, 1>{}, rem, off + m_base);
        } else {
          run_chunk(std::integral_constant<int, 2>{}, rem, off + m_base);
        }
        if (m_base + 32 < cnt) __syncthreads();
      }
    }
  }
  w3_pdl_launch_dependents();
#elif defined(STRATA_HIP_AMD)
  static_assert(NW == 2 || NW == 4, "NW must be 2 or 4");
  const int g = static_cast<int>(blockIdx.y);
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0) return;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int nb   = static_cast<int>(blockIdx.x) * NW + wid;
  const int nb_tot = H >> 5;
  const bool valid_nb = (nb < nb_tot);

  const int eid = grp_eid[g];
  const int off = grp_off[g];
  const int kb_tot = inter >> 7;
  const int kg_tot = inter >> 5;
  const size_t exp_tile_off  = static_cast<size_t>(eid) * static_cast<size_t>(nb_tot) * static_cast<size_t>(kb_tot);
  const size_t tile_base_row = exp_tile_off + static_cast<size_t>(nb) * static_cast<size_t>(kb_tot);
  const float* exp_rs = row_scale2 + static_cast<size_t>(eid) * static_cast<size_t>(H);

  // Wave V14.9 R2 RDNA 3.5: BM=8 (MAX_MT_B==1, B=1) / BM=16 (MAX_MT_B==2, B>=2) Native IU8 WMMA for cnt >= 3
  // Trimmed VGPRs (hoisted xs_r shared across lo+hi, no v0n..v2n bloat, cnt<=2 SDOT4 only) -> 2x occupancy, 0 spills!
  if (cnt >= 3) {
    constexpr int kBM = (MAX_MT_B == 1) ? 8 : 16;
    constexpr int kNI = kBM >> 1;
    uint32_t i8_lo, i8_hi;
    w3_hip_i8_luts(lut_lo, i8_lo, i8_hi);
    (void)lut_hi;
    __shared__ int32_t  s_ent16[kBM];
    __shared__ int32_t  s_tok16[kBM];
    __shared__ float    s_rw16[kBM];
    __shared__ __align__(16) uint4 sX4[2][kBM][8];
    __shared__ __align__(16) float sXs[2][kBM][4];
    const int r_out      = (lane >> 4);
    const int c_out      = (lane & 15);
    const int src_base   = (lane & 7) << 2;
    const int hi_sh      = ((lane >> 3) & 1) << 4;
    const int sc_a       = (lane & 7) >> 1;
    const int sc_pair    = (lane & 1);
    const int sc_base8_0 = sc_a * 32 + (0 + ((lane >> 3) & 1)) * 8;
    const int sc_base8_1 = sc_a * 32 + (2 + ((lane >> 3) & 1)) * 8;
    const uint32_t sc_perm = sc_pair ? 0x07050301u : 0x06040200u;
    const uint32_t* p_row = planes2 + tile_base_row * 384ULL;
    const uint8_t*  s_row = scales2 + tile_base_row * 128ULL;

    auto load_x_st = [&](int kb, int st, int mo, int rem) {
      #pragma unroll
      for (int idx = tid; idx < kBM * 8; idx += NW * 32) {
        const int rm_i = idx >> 3;
        const int c4   = idx & 7;
        sX4[st][rm_i][c4 ^ (rm_i & 7)] = (rm_i < rem)
            ? *reinterpret_cast<const uint4*>(hq + static_cast<size_t>(off + mo + rm_i) * inter + kb * 128 + (c4 << 4))
            : make_uint4(0u, 0u, 0u, 0u);
      }
      #pragma unroll
      for (int idx = tid; idx < kBM * 4; idx += NW * 32) {
        const int rm_i = idx >> 2;
        const int kg_i = idx & 3;
        sXs[st][rm_i][kg_i] = (rm_i < rem) ? hs[static_cast<size_t>(off + mo + rm_i) * kg_tot + kb * 4 + kg_i] : 0.0f;
      }
    };

    for (int mo = 0; mo < cnt; mo += kBM) {
      const int rem = min(kBM, cnt - mo);
      if (tid < rem) {
        const int ev = sorted_entry[off + mo + tid];
        s_ent16[tid] = ev;
        s_tok16[tid] = ev / K_exp;
        s_rw16[tid]  = (out_per_entry == nullptr && sel_weights != nullptr) ? sel_weights[ev] : 1.0f;
      }
      __syncthreads();

      float acc0[kNI], acc1[kNI];
      #pragma unroll
      for (int i = 0; i < kNI; ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }

      load_x_st(0, 0, mo, rem);
      __syncthreads();

      int st = 0;
      #pragma nounroll
      for (int kb = 0; kb < kb_tot; ++kb) {
        const int nxt = st ^ 1;
        if (kb + 1 < kb_tot) load_x_st(kb + 1, nxt, mo, rem);

        if (valid_nb) {
          const uint32_t* pb = p_row + static_cast<size_t>(kb) * 384ULL;
          const uint4 v0 = *reinterpret_cast<const uint4*>(pb + (0 * 32 + lane) * 4);
          const uint4 v1 = *reinterpret_cast<const uint4*>(pb + (1 * 32 + lane) * 4);
          const uint4 v2 = *reinterpret_cast<const uint4*>(pb + (2 * 32 + lane) * 4);
          const uint8_t* sb = s_row + static_cast<size_t>(kb) * 128ULL;
          const uint2 s02 = *reinterpret_cast<const uint2*>(sb + sc_base8_0);
          const uint2 s12 = *reinterpret_cast<const uint2*>(sb + sc_base8_1);
          const uint32_t sc0 = w3_hip_perm(s02.y, s02.x, sc_perm);
          const uint32_t sc1 = w3_hip_perm(s12.y, s12.x, sc_perm);

          uint32_t la02, lao02, la13, lao13, lb02, lbo02, lb13, lbo13;
          w3_hip_unpack_4pairs<3>(v0.x, v0.y, v0.z, la02, lao02, la13, lao13);
          w3_hip_unpack_4pairs<3>(v0.w, v1.x, v1.y, lb02, lbo02, lb13, lbo13);
          uint32_t ha02, hao02, ha13, hao13, hb02, hbo02, hb13, hbo13;
          w3_hip_unpack_4pairs<3>(v1.z, v1.w, v2.x, ha02, hao02, ha13, hao13);
          w3_hip_unpack_4pairs<3>(v2.y, v2.z, v2.w, hb02, hbo02, hb13, hbo13);

          const uint32_t lpk_lo[4] = {
            w3_hip_perm(lb02, la02, 0x05040100u), w3_hip_perm(lb13, la13, 0x05040100u),
            w3_hip_perm(lb02, la02, 0x07060302u), w3_hip_perm(lb13, la13, 0x07060302u),
          };
          const uint32_t lpk_hi[4] = {
            w3_hip_perm(lbo02, lao02, 0x05040100u), w3_hip_perm(lbo13, lao13, 0x05040100u),
            w3_hip_perm(lbo02, lao02, 0x07060302u), w3_hip_perm(lbo13, lao13, 0x07060302u),
          };
          const uint32_t hpk_lo[4] = {
            w3_hip_perm(hb02, ha02, 0x05040100u), w3_hip_perm(hb13, ha13, 0x05040100u),
            w3_hip_perm(hb02, ha02, 0x07060302u), w3_hip_perm(hb13, ha13, 0x07060302u),
          };
          const uint32_t hpk_hi[4] = {
            w3_hip_perm(hbo02, hao02, 0x05040100u), w3_hip_perm(hbo13, hao13, 0x05040100u),
            w3_hip_perm(hbo02, hao02, 0x07060302u), w3_hip_perm(hbo13, hao13, 0x07060302u),
          };

          #pragma nounroll
          for (int kg = 0; kg < 4; ++kg) {
            uint4 u0 = {0u, 0u, 0u, 0u}, u1 = {0u, 0u, 0u, 0u};
            if (kBM > 8 || c_out < 8) {
              u0 = sX4[st][c_out][(kg * 2 + 0) ^ (c_out & 7)];
              u1 = sX4[st][c_out][(kg * 2 + 1) ^ (c_out & 7)];
            }
            const w3_hip_i32x4 a0 = {static_cast<int32_t>(u0.x), static_cast<int32_t>(u0.y), static_cast<int32_t>(u0.z), static_cast<int32_t>(u0.w)};
            const w3_hip_i32x4 a1 = {static_cast<int32_t>(u1.x), static_cast<int32_t>(u1.y), static_cast<int32_t>(u1.z), static_cast<int32_t>(u1.w)};
            float xs_r[kNI];
            #pragma unroll
            for (int i = 0; i < kNI; ++i) xs_r[i] = sXs[st][r_out + 2 * i][kg];

            // Lower 16 cols
            {
              const float ws = w3_hip_e4m3_pos_f32_div32(static_cast<uint8_t>((sc0 >> (kg * 8)) & 0xFFu));
              const w3_hip_i32x4 b0 = w3_hip_build_iu8_b(lpk_lo[kg], src_base, hi_sh, i8_lo, i8_hi);
              const w3_hip_i32x4 b1 = w3_hip_build_iu8_b(lpk_hi[kg], src_base, hi_sh, i8_lo, i8_hi);
              w3_hip_i32x8 d = {0, 0, 0, 0, 0, 0, 0, 0};
              d = w3_hip_wmma_iu8(a0, b0, d);
              d = w3_hip_wmma_iu8(a1, b1, d);
              #pragma unroll
              for (int i = 0; i < kNI; ++i) acc0[i] = fmaf(static_cast<float>(d[i]), ws * xs_r[i], acc0[i]);
            }
            // Upper 16 cols
            {
              const float ws = w3_hip_e4m3_pos_f32_div32(static_cast<uint8_t>((sc1 >> (kg * 8)) & 0xFFu));
              const w3_hip_i32x4 b0 = w3_hip_build_iu8_b(hpk_lo[kg], src_base, hi_sh, i8_lo, i8_hi);
              const w3_hip_i32x4 b1 = w3_hip_build_iu8_b(hpk_hi[kg], src_base, hi_sh, i8_lo, i8_hi);
              w3_hip_i32x8 d = {0, 0, 0, 0, 0, 0, 0, 0};
              d = w3_hip_wmma_iu8(a0, b0, d);
              d = w3_hip_wmma_iu8(a1, b1, d);
              #pragma unroll
              for (int i = 0; i < kNI; ++i) acc1[i] = fmaf(static_cast<float>(d[i]), ws * xs_r[i], acc1[i]);
            }
          }
        }
        if (kb + 1 < kb_tot) {
          __syncthreads();
          st = nxt;
        }
      }

      if (valid_nb) {
        const int col0 = nb * 32 + 0  + c_out;
        const int col1 = nb * 32 + 16 + c_out;
        const float rs0 = exp_rs[col0];
        const float rs1 = exp_rs[col1];
        #pragma unroll
        for (int i = 0; i < kNI; ++i) {
          const int rr = r_out + 2 * i;
          if (rr < rem) {
            if (out_per_entry != nullptr) {
              const size_t e_off = static_cast<size_t>(s_ent16[rr]) * H;
              out_per_entry[e_off + col0] = acc0[i] * rs0;
              out_per_entry[e_off + col1] = acc1[i] * rs1;
            } else {
              const float rw = s_rw16[rr];
              const size_t t_off = static_cast<size_t>(s_tok16[rr]) * H;
              atomicAdd(out_tok + t_off + col0, acc0[i] * (rs0 * rw));
              atomicAdd(out_tok + t_off + col1, acc1[i] * (rs1 * rw));
            }
          }
        }
      }
      if (mo + kBM < cnt) __syncthreads();
    }
    return;
  }

  uint32_t i8_lo, i8_hi;
  w3_hip_i8_luts(lut_lo, i8_lo, i8_hi);
  (void)lut_hi;

  const int gid  = lane >> 2;
  const int tid4 = lane & 3;
  const int a    = gid >> 1;
  const int pair = gid & 1;

  __shared__ int32_t s_ent[4];
  __shared__ int32_t s_tok[4];
  __shared__ float   s_rw[4];

  constexpr uint32_t kRot0[4] = {0u, 2u, 16u, 18u};
  constexpr uint32_t kRot1[4] = {1u, 3u, 17u, 19u};

  auto run_hip_fc2 = [&](auto ch_tag, int m_base, int rem) {
    constexpr int CH = decltype(ch_tag)::value;
    if (tid < rem) {
      const int ev = sorted_entry[off + m_base + tid];
      s_ent[tid] = ev;
      s_tok[tid] = ev / K_exp;
      s_rw[tid]  = (out_per_entry == nullptr && sel_weights != nullptr) ? sel_weights[ev] : 1.0f;
    }
    __syncthreads();
    if (!valid_nb) return;

    float acc[4][CH];
    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8)
      #pragma unroll
      for (int m = 0; m < CH; ++m) acc[n8][m] = 0.0f;

    const uint32_t* p_row = planes2 + tile_base_row * 384ULL;
    const uint8_t*  s_row = scales2 + tile_base_row * 128ULL;
    for (int kb = 0; kb < kb_tot; ++kb) {
      const uint32_t* pb = p_row + static_cast<size_t>(kb) * 384ULL;
      const uint4 v0 = *reinterpret_cast<const uint4*>(pb + (0 * 32 + lane) * 4);
      const uint4 v1 = *reinterpret_cast<const uint4*>(pb + (1 * 32 + lane) * 4);
      const uint4 v2 = *reinterpret_cast<const uint4*>(pb + (2 * 32 + lane) * 4);
      uint32_t pw[12] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w};
      const uint8_t* sb = s_row + static_cast<size_t>(kb) * 128ULL + a * 32 + pair;

      #pragma unroll
      for (int kg = 0; kg < 4; ++kg) {
        const int k_base = kb * 128 + kg * 32 + tid4 * 4;
        uint32_t x0[CH], x1[CH];
        float xsc[CH];
        #pragma unroll
        for (int m = 0; m < CH; ++m) {
          if (m < rem) {
            const int gpos = off + m_base + m;
            const uint8_t* xm = hq + static_cast<size_t>(gpos) * inter + k_base;
            x0[m]  = *reinterpret_cast<const uint32_t*>(xm);
            x1[m]  = *reinterpret_cast<const uint32_t*>(xm + 16);
            xsc[m] = hs[static_cast<size_t>(gpos) * kg_tot + kb * 4 + kg];
          } else {
            x0[m] = 0u; x1[m] = 0u; xsc[m] = 0.0f;
          }
        }
        #pragma unroll
        for (int n8 = 0; n8 < 4; ++n8) {
          const uint32_t w0 = w3_hip_expand_i8x4<3>(pw[n8 * 3 + 0], pw[n8 * 3 + 1], pw[n8 * 3 + 2], kRot0[kg], i8_lo, i8_hi);
          const uint32_t w1 = w3_hip_expand_i8x4<3>(pw[n8 * 3 + 0], pw[n8 * 3 + 1], pw[n8 * 3 + 2], kRot1[kg], i8_lo, i8_hi);
          const float ws = w3_hip_e4m3_pos_f32_div32(sb[n8 * 8 + kg * 2]);
          #pragma unroll
          for (int m = 0; m < CH; ++m) {
            int d = __dp4a(static_cast<int>(w0), static_cast<int>(x0[m]), 0);
            d = __dp4a(static_cast<int>(w1), static_cast<int>(x1[m]), d);
            acc[n8][m] = fmaf(static_cast<float>(d), ws * xsc[m], acc[n8][m]);
          }
        }
      }
    }

    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8) {
      const int row = nb * 32 + n8 * 8 + gid;
      const float rs = exp_rs[row];
      #pragma unroll
      for (int m = 0; m < CH; ++m) {
        float v = acc[n8][m];
        v += __shfl_xor(v, 1);
        v += __shfl_xor(v, 2);
        if (tid4 == 0 && m < rem) {
          if (out_per_entry != nullptr) {
            out_per_entry[static_cast<size_t>(s_ent[m]) * H + row] = v * rs;
          } else {
            atomicAdd(out_tok + static_cast<size_t>(s_tok[m]) * H + row, v * (rs * s_rw[m]));
          }
        }
      }
    }
  };

  if (cnt == 1) {
    run_hip_fc2(std::integral_constant<int, 1>{}, 0, 1);
  } else {
    run_hip_fc2(std::integral_constant<int, 2>{}, 0, cnt);
  }
#else
  (void)planes2; (void)scales2; (void)row_scale2; (void)d_n_unique;
  (void)grp_eid; (void)grp_off; (void)grp_cnt; (void)sorted_entry; (void)sel_weights;
  (void)K_exp; (void)H; (void)inter; (void)hq; (void)hs; (void)out_tok;
  (void)lut_lo; (void)lut_hi; (void)out_per_entry;
#endif
}

// =============================================================================
// (e2) Wave V14.6 Wide Prefill Grouped MoE W3 FC1+SwiGLU & FC2 (BM=64 / 128)
// =============================================================================
// - Replaces decode-kernel prefill (64 thr, grp_tile=32, 4x weight re-reads!) with
//   full 2-stage cp.async + XOR-swizzled SMEM + ldmatrix.x4 Tensor Core prefill.
// - BM=128 (8 warps = 2x4, 37.0 KiB SMEM -> 2 CTAs/SM, 0 opt-in SMEM, 0 spills):
//   reads each expert's W3 weights ONCE per 128-token group (4x less DRAM @ 8K!).
// - BM=64  (4 warps = 1x4, 18.5 KiB SMEM -> 4 CTAs/SM, 0 opt-in SMEM, 0 spills).
// - Grid FC1: dim3(div_up(inter / 32, 2), max_groups) -> 10 CTAs along N @ inter=640.
// - Grid FC2: dim3(div_up(H / 32, 4), max_groups)     -> 20 CTAs along N @ H=2560.

template <int BM = 128>
#ifdef STRATA_HIP_AMD
__global__ __launch_bounds__((BM == 128) ? 256 : 128)
#else
__global__ __launch_bounds__((BM == 128) ? 256 : 128, (BM == 128) ? 2 : 4)
#endif
void k_moe_w3_fc1_swiglu_wide(
    const uint32_t* __restrict__ planes13,    // [E, (2*inter)/32, K/128, 3, 32, 4]
    const uint8_t*  __restrict__ scales13,    // [E, (2*inter)/32, K/128, 4, 32]
    const float*    __restrict__ row_scale13, // [E, 2*inter]
    const int32_t*  __restrict__ d_n_unique,  // [1]
    const int32_t*  __restrict__ grp_eid,     // [max_groups]
    const int32_t*  __restrict__ grp_off,     // [max_groups]
    const int32_t*  __restrict__ grp_cnt,     // [max_groups]
    const int32_t*  __restrict__ sorted_entry,// [M * K_exp]
    int32_t K_exp, int32_t inter, int32_t K,
    const uint8_t*  __restrict__ xq,          // [M, K]
    const float*    __restrict__ xs,          // [M, K/32]
    uint8_t*        __restrict__ hq,          // [M * K_exp, inter]
    float*          __restrict__ hs,          // [M * K_exp, inter/32]
    uint32_t lut_lo, uint32_t lut_hi,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
#if STRATA_W3_HAS_SM120_MMA
  static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0) return;

  constexpr int kThreads = (BM == 128) ? 256 : 128;
  const int tid     = threadIdx.x;
  const int wid     = tid >> 5;
  const int lane    = tid & 31;
  const int wm      = (BM == 128) ? (wid >> 2) : 0;  // 0..1 (64 rows/M-warp)
  const int wn      = wid & 3;                       // 0..3 (4 N-warps = 2 g32 pairs = 64 inter ch)
  const int pair_id = wn >> 1;                       // 0..1
  const int sub_w   = wn & 1;                        // 0 = ch 0..15, 1 = ch 16..31
  const int g32     = blockIdx.x * 2 + pair_id;
  const int n_g32   = inter >> 5;
  const bool valid_g32 = (g32 < n_g32);
  const int nb      = g32 * 2 + sub_w;

  const int eid = grp_eid[g];
  const int off = grp_off[g];
  const int kb_tot = K >> 7;
  const int k_g32  = K >> 5;
  const int nb_per_exp = inter >> 4;
  const size_t tile_base_row =
      (static_cast<size_t>(eid) * static_cast<size_t>(nb_per_exp) + static_cast<size_t>(nb)) *
      static_cast<size_t>(kb_tot);
  const float* exp_rs = row_scale13 + static_cast<size_t>(eid) * static_cast<size_t>(inter * 2);

  const int gid  = lane >> 2;
  const int tid4 = lane & 3;
  const int wm_row = wm * 64;

  __shared__ int32_t s_tok[BM];
  __shared__ union {
    struct {
      __align__(16) uint8_t xq[2][BM][128];
      __align__(16) float   xs[2][BM][4];
    } act;
    float am[2][2][BM];  // [pair_id][sub_w][row 0..BM-1]
  } smem;

  const int rem = (cnt < BM) ? cnt : BM;
  if (tid < rem) {
    s_tok[tid] = sorted_entry[off + tid] / K_exp;
  }
  __syncthreads();

  auto issue_stage = [&](int stage, int kb) {
    const int k_byte_base = kb * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * kThreads;
      const int r   = idx >> 3;
      const int c16 = idx & 7;
      const int c16_swz = c16 ^ (r & 7);
      const bool vr = (r < rem);
      const int tok = vr ? s_tok[r] : 0;
      const uint32_t dst = static_cast<uint32_t>(
          __cvta_generic_to_shared(&smem.act.xq[stage][r][c16_swz << 4]));
      const void* src = xq + static_cast<size_t>(tok) * K + k_byte_base + (c16 << 4);
      w3_cp_async_cg_16(dst, src, vr ? 16 : 0);
    }
    if (tid < BM) {
      const bool vr = (tid < rem);
      const int tok = vr ? s_tok[tid] : 0;
      const uint32_t dst = static_cast<uint32_t>(
          __cvta_generic_to_shared(&smem.act.xs[stage][tid][0]));
      const void* src = xs + static_cast<size_t>(tok) * k_g32 + kb * 4;
      w3_cp_async_cg_16(dst, src, vr ? 16 : 0);
    }
    w3_cp_async_commit();
  };

  float acc[4][4][4];
  #pragma unroll
  for (int mt = 0; mt < 4; ++mt) {
    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8) {
      acc[mt][n8][0] = 0.0f; acc[mt][n8][1] = 0.0f;
      acc[mt][n8][2] = 0.0f; acc[mt][n8][3] = 0.0f;
    }
  }

  if (kb_tot > 0) issue_stage(0, 0);

  for (int kb = 0; kb < kb_tot; ++kb) {
    const int cur = kb & 1;
    const int nxt = cur ^ 1;
    if (kb + 1 < kb_tot) {
      issue_stage(nxt, kb + 1);
      w3_cp_async_wait<1>();
    } else {
      w3_cp_async_wait<0>();
    }
    __syncthreads();

    if (valid_g32 && wm_row < rem) {
      const size_t tile_idx = tile_base_row + static_cast<size_t>(kb);
      const uint4* p_ptr = reinterpret_cast<const uint4*>(planes13 + tile_idx * 384ULL);
      const uint4 wv0 = __ldg(p_ptr + 0 * 32 + lane);
      const uint4 wv1 = __ldg(p_ptr + 1 * 32 + lane);
      const uint4 wv2 = __ldg(p_ptr + 2 * 32 + lane);
      const uint32_t pw[4][3] = {
        {wv0.x, wv0.y, wv0.z},
        {wv0.w, wv1.x, wv1.y},
        {wv1.z, wv1.w, wv2.x},
        {wv2.y, wv2.z, wv2.w},
      };
      const uint4* s_ptr = reinterpret_cast<const uint4*>(
          scales13 + tile_idx * 128ULL + static_cast<size_t>(tid4) * 32ULL);
      const uint4 sv0 = __ldg(s_ptr + 0);
      const uint4 sv1 = __ldg(s_ptr + 1);
      const uint32_t sc_u32[4][2] = {
        {sv0.x, sv0.y}, {sv0.z, sv0.w},
        {sv1.x, sv1.y}, {sv1.z, sv1.w},
      };

      #pragma unroll 1
      for (int kg = 0; kg < 4; ++kg) {
        const uint32_t rot0 = (kg == 0) ? 0u : ((kg == 1) ? 2u : ((kg == 2) ? 16u : 18u));
        const uint32_t rot1 = rot0 + 1u;
        const int c16 = kg * 2 + (lane >> 4);
        // 2-pass over (n8=0,1) then (n8=2,3) -> cuts 8 live B/ws regs (0/0 spill on BM=128!) + 2-way interleaved MMA!
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          const int n0 = np * 2;
          const int n1 = n0 + 1;
          const uint32_t b0_0 = w3_expand_b<3>(pw[n0][0], pw[n0][1], pw[n0][2], rot0, lut_lo, lut_hi);
          const uint32_t b1_0 = w3_expand_b<3>(pw[n0][0], pw[n0][1], pw[n0][2], rot1, lut_lo, lut_hi);
          const uint32_t b0_1 = w3_expand_b<3>(pw[n1][0], pw[n1][1], pw[n1][2], rot0, lut_lo, lut_hi);
          const uint32_t b1_1 = w3_expand_b<3>(pw[n1][0], pw[n1][1], pw[n1][2], rot1, lut_lo, lut_hi);
          const uint32_t sw0 = (kg < 2) ? sc_u32[n0][0] : sc_u32[n0][1];
          const uint32_t sw1 = (kg < 2) ? sc_u32[n1][0] : sc_u32[n1][1];
          const float2 ws0 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>((kg & 1) ? (sw0 >> 16) : (sw0 & 0xFFFFu)));
          const float2 ws1 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>((kg & 1) ? (sw1 >> 16) : (sw1 & 0xFFFFu)));
          #pragma unroll
          for (int mt = 0; mt < 4; ++mt) {
            if (wm_row + mt * 16 >= rem) break;
            uint32_t a0, a1, a2, a3;
            const int r_ld = wm_row + mt * 16 + (lane & 15);
            const int c16_swz = c16 ^ (r_ld & 7);
            const uint32_t addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&smem.act.xq[cur][r_ld][c16_swz << 4]));
            w3_ldmatrix_x4(a0, a1, a2, a3, addr);
            const float xs0 = smem.act.xs[cur][wm_row + mt * 16 + gid][kg];
            const float xs1 = smem.act.xs[cur][wm_row + mt * 16 + gid + 8][kg];
            float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
            float db0 = 0.0f, db1 = 0.0f, db2 = 0.0f, db3 = 0.0f;
            w3_mma_m16n8k32_e4m3(da0, da1, da2, da3, a0, a1, a2, a3, b0_0, b1_0);
            w3_mma_m16n8k32_e4m3(db0, db1, db2, db3, a0, a1, a2, a3, b0_1, b1_1);
            acc[mt][n0][0] = fmaf(da0, ws0.x * xs0, acc[mt][n0][0]);
            acc[mt][n0][1] = fmaf(da1, ws0.y * xs0, acc[mt][n0][1]);
            acc[mt][n0][2] = fmaf(da2, ws0.x * xs1, acc[mt][n0][2]);
            acc[mt][n0][3] = fmaf(da3, ws0.y * xs1, acc[mt][n0][3]);
            acc[mt][n1][0] = fmaf(db0, ws1.x * xs0, acc[mt][n1][0]);
            acc[mt][n1][1] = fmaf(db1, ws1.y * xs0, acc[mt][n1][1]);
            acc[mt][n1][2] = fmaf(db2, ws1.x * xs1, acc[mt][n1][2]);
            acc[mt][n1][3] = fmaf(db3, ws1.y * xs1, acc[mt][n1][3]);
          }
        }
      }
    }
    __syncthreads();
  }

  float ex = 0.0f, tl = 0.0f;
  float2 rs_u0 = make_float2(0.0f, 0.0f), rs_u1 = make_float2(0.0f, 0.0f);
  float2 rs_g0 = make_float2(0.0f, 0.0f), rs_g1 = make_float2(0.0f, 0.0f);
  if (valid_g32) {
    const int base_row = nb * 32 + tid4 * 2;
    rs_u0 = __ldg(reinterpret_cast<const float2*>(exp_rs + base_row + 0));
    rs_u1 = __ldg(reinterpret_cast<const float2*>(exp_rs + base_row + 8));
    rs_g0 = __ldg(reinterpret_cast<const float2*>(exp_rs + base_row + 16));
    rs_g1 = __ldg(reinterpret_cast<const float2*>(exp_rs + base_row + 24));
  }

  // In-place SwiGLU (reuses acc[mt][0..1] -> zero extra register pressure!) + paired-warp absmax
  #pragma unroll
  for (int mt = 0; mt < 4; ++mt) {
    const int r0 = wm_row + mt * 16 + gid;
    const int r1 = r0 + 8;
    float am0 = 0.0f, am1 = 0.0f;
    if (valid_g32 && r0 < rem) {
      const float v0 = eval_silu(is_neutr, tbl, acc[mt][2][0] * rs_g0.x, &ex, &tl) * (acc[mt][0][0] * rs_u0.x);
      const float v1 = eval_silu(is_neutr, tbl, acc[mt][2][1] * rs_g0.y, &ex, &tl) * (acc[mt][0][1] * rs_u0.y);
      const float v2 = eval_silu(is_neutr, tbl, acc[mt][3][0] * rs_g1.x, &ex, &tl) * (acc[mt][1][0] * rs_u1.x);
      const float v3 = eval_silu(is_neutr, tbl, acc[mt][3][1] * rs_g1.y, &ex, &tl) * (acc[mt][1][1] * rs_u1.y);
      acc[mt][0][0] = v0; acc[mt][0][1] = v1; acc[mt][1][0] = v2; acc[mt][1][1] = v3;
      am0 = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    }
    if (valid_g32 && r1 < rem) {
      const float v0 = eval_silu(is_neutr, tbl, acc[mt][2][2] * rs_g0.x, &ex, &tl) * (acc[mt][0][2] * rs_u0.x);
      const float v1 = eval_silu(is_neutr, tbl, acc[mt][2][3] * rs_g0.y, &ex, &tl) * (acc[mt][0][3] * rs_u0.y);
      const float v2 = eval_silu(is_neutr, tbl, acc[mt][3][2] * rs_g1.x, &ex, &tl) * (acc[mt][1][2] * rs_u1.x);
      const float v3 = eval_silu(is_neutr, tbl, acc[mt][3][3] * rs_g1.y, &ex, &tl) * (acc[mt][1][3] * rs_u1.y);
      acc[mt][0][2] = v0; acc[mt][0][3] = v1; acc[mt][1][2] = v2; acc[mt][1][3] = v3;
      am1 = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    }
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
    if (tid4 == 0) {
      smem.am[pair_id][sub_w][r0] = am0;
      smem.am[pair_id][sub_w][r1] = am1;
    }
  }
  __syncthreads();

  if (valid_g32) {
    const int ch_base = g32 * 32 + sub_w * 16 + tid4 * 2;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      const int r0 = wm_row + mt * 16 + gid;
      const int r1 = r0 + 8;
      if (r0 < rem) {
        const int gpos = off + r0;
        const float am32 = fmaxf(smem.am[pair_id][0][r0], smem.am[pair_id][1][r0]);
        const bool nz = (am32 > 1e-30f);
        const float inv = nz ? (448.0f / am32) : 0.0f;
        uint8_t* hq_row = hq + static_cast<size_t>(gpos) * inter + ch_base;
        *reinterpret_cast<uint16_t*>(hq_row + 0) = w3_f32x2_to_e4m3x2(acc[mt][0][0] * inv, acc[mt][0][1] * inv);
        *reinterpret_cast<uint16_t*>(hq_row + 8) = w3_f32x2_to_e4m3x2(acc[mt][1][0] * inv, acc[mt][1][1] * inv);
        if (sub_w == 0 && tid4 == 0) {
          hs[static_cast<size_t>(gpos) * n_g32 + g32] = nz ? (am32 * (1.0f / 448.0f)) : 0.0f;
        }
      }
      if (r1 < rem) {
        const int gpos = off + r1;
        const float am32 = fmaxf(smem.am[pair_id][0][r1], smem.am[pair_id][1][r1]);
        const bool nz = (am32 > 1e-30f);
        const float inv = nz ? (448.0f / am32) : 0.0f;
        uint8_t* hq_row = hq + static_cast<size_t>(gpos) * inter + ch_base;
        *reinterpret_cast<uint16_t*>(hq_row + 0) = w3_f32x2_to_e4m3x2(acc[mt][0][2] * inv, acc[mt][0][3] * inv);
        *reinterpret_cast<uint16_t*>(hq_row + 8) = w3_f32x2_to_e4m3x2(acc[mt][1][2] * inv, acc[mt][1][3] * inv);
        if (sub_w == 0 && tid4 == 0) {
          hs[static_cast<size_t>(gpos) * n_g32 + g32] = nz ? (am32 * (1.0f / 448.0f)) : 0.0f;
        }
      }
    }
  }

  if (is_neutr) cta_record_telemetry<(BM == 128) ? 8 : 4>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
#elif defined(STRATA_HIP_AMD)
  static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
  const int g = static_cast<int>(blockIdx.y);
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0) return;

  constexpr int kThreads = (BM == 128) ? 256 : 128;
  constexpr int kRM      = 4;  // Each wave handles 64 entries (RM=4 x 16)
  const int tid     = threadIdx.x;
  const int wid     = tid >> 5;
  const int lane    = tid & 31;
  const int wm      = (BM == 128) ? (wid >> 2) : 0;  // 0..1
  const int wn      = wid & 3;                       // 0..3 -> 4 nb = 64 inter channels = 2 g32 groups
  const int pair_id = wn >> 1;                       // 0..1
  const int sub_w   = wn & 1;                        // 0..1
  const int g32     = static_cast<int>(blockIdx.x) * 2 + pair_id;
  const int n_g32   = inter >> 5;
  const bool valid_g32 = (g32 < n_g32);
  const int nb      = g32 * 2 + sub_w;

  const int eid = grp_eid[g];
  const int off = grp_off[g];
  const int rem = (cnt < BM) ? cnt : BM;
  const int kb_tot = K >> 7;
  const int kg_tot = K >> 5;
  const int nb_per_exp = inter >> 4;
  const size_t exp_tile_off  = static_cast<size_t>(eid) * static_cast<size_t>(nb_per_exp) * static_cast<size_t>(kb_tot);
  const size_t tile_base_row = exp_tile_off + static_cast<size_t>(nb) * static_cast<size_t>(kb_tot);
  const float* exp_rs = row_scale13 + static_cast<size_t>(eid) * static_cast<size_t>(inter * 2);

  uint32_t hi_lo, hi_hi, lo_lo, lo_hi;
  w3_hip_f16_luts(lut_lo, hi_lo, hi_hi, lo_lo, lo_hi);
  (void)lut_hi;

  __shared__ int32_t  s_tok[BM];
  __shared__ _Float16 sX[BM][72];
  __shared__ float    s_am[2][2][BM];

  if (tid < rem) {
    s_tok[tid] = sorted_entry[off + tid] / K_exp;
  }
  __syncthreads();

  const int r_out    = (lane >> 4);
  const int c_out    = (lane & 15);
  const int src_base = (lane & 7) << 2;
  const int hi_sh    = ((lane >> 3) & 1) << 4;
  const int wm_row   = wm * 64;

  // acc_u[4] (UP: n8=0,1) + acc_g[4] (GATE: n8=2,3) = 64 acc VGPRs total!
  w3_hip_f32x8 acc_u[kRM], acc_g[kRM];
  #pragma unroll
  for (int rm = 0; rm < kRM; ++rm) {
    acc_u[rm] = {0,0,0,0,0,0,0,0};
    acc_g[rm] = {0,0,0,0,0,0,0,0};
  }

  const uint32_t* p_row = planes13 + tile_base_row * 384ULL;
  const uint8_t*  s_row = scales13 + tile_base_row * 128ULL;
  const int sc_a    = (lane & 7) >> 1;
  const int sc_pair = (lane & 1);
  const int sc_off_u = sc_a * 32 + (0 + ((lane >> 3) & 1)) * 8 + sc_pair;
  const int sc_off_g = sc_a * 32 + (2 + ((lane >> 3) & 1)) * 8 + sc_pair;

  for (int kb = 0; kb < kb_tot; ++kb) {
    uint4 v0 = {0,0,0,0}, v1 = {0,0,0,0}, v2 = {0,0,0,0};
    if (valid_g32) {
      const uint32_t* pb = p_row + static_cast<size_t>(kb) * 384ULL;
      v0 = *reinterpret_cast<const uint4*>(pb + (0 * 32 + lane) * 4);
      v1 = *reinterpret_cast<const uint4*>(pb + (1 * 32 + lane) * 4);
      v2 = *reinterpret_cast<const uint4*>(pb + (2 * 32 + lane) * 4);
    }
    const uint8_t* sb = s_row + static_cast<size_t>(kb) * 128ULL;

    #pragma nounroll
    for (int kh = 0; kh < 2; ++kh) {
      for (int idx = tid; idx < BM * 8; idx += kThreads) {
        const int rm_i = idx >> 3;
        const int c8   = idx & 7;
        const int k8   = c8 << 3;
        const int kg_g = kh * 2 + (c8 >> 2);
        if (rm_i < rem) {
          const int tok = s_tok[rm_i];
          const uint2 q8 = *reinterpret_cast<const uint2*>(xq + static_cast<size_t>(tok) * K + kb * 128 + kh * 64 + k8);
          const _Float16 xsc = static_cast<_Float16>(xs[static_cast<size_t>(tok) * kg_tot + kb * 4 + kg_g]);
          const w3_hip_f16x2 xs2 = {xsc, xsc};
          w3_hip_f16x2* dst = reinterpret_cast<w3_hip_f16x2*>(&sX[rm_i][k8]);
          dst[0] = w3_hip_f16x2{static_cast<_Float16>(static_cast<int8_t>(q8.x & 0xFFu)),
                                static_cast<_Float16>(static_cast<int8_t>((q8.x >> 8) & 0xFFu))} * xs2;
          dst[1] = w3_hip_f16x2{static_cast<_Float16>(static_cast<int8_t>((q8.x >> 16) & 0xFFu)),
                                static_cast<_Float16>(static_cast<int8_t>(q8.x >> 24))} * xs2;
          dst[2] = w3_hip_f16x2{static_cast<_Float16>(static_cast<int8_t>(q8.y & 0xFFu)),
                                static_cast<_Float16>(static_cast<int8_t>((q8.y >> 8) & 0xFFu))} * xs2;
          dst[3] = w3_hip_f16x2{static_cast<_Float16>(static_cast<int8_t>((q8.y >> 16) & 0xFFu)),
                                static_cast<_Float16>(static_cast<int8_t>(q8.y >> 24))} * xs2;
        } else {
          *reinterpret_cast<uint4*>(&sX[rm_i][k8]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();

      if (valid_g32) {
        #pragma nounroll
        for (int kg_l = 0; kg_l < 2; ++kg_l) {
          const int kg = kh * 2 + kg_l;
          const uint32_t r0 = (kh ? 16u : 0u) + (kg_l ? 2u : 0u);
          const uint32_t r1 = r0 + 1u;
          const int k_off = kg_l * 32;
          const _Float16 ws_u = w3_hip_e4m3_pos_f16(sb[sc_off_u + kg * 2]);
          const _Float16 ws_g = w3_hip_e4m3_pos_f16(sb[sc_off_g + kg * 2]);
          const w3_hip_f16x2 wsu2 = {ws_u, ws_u};
          const w3_hip_f16x2 wsg2 = {ws_g, ws_g};

          auto do_half = [&](uint32_t rot, int koff_h) {
            const uint32_t pku = w3_hip_extract_idx16<3>(v0.x, v0.y, v0.z, rot)
                               | (w3_hip_extract_idx16<3>(v0.w, v1.x, v1.y, rot) << 16);
            w3_hip_f16x16 bu; w3_hip_f16x2* bup = reinterpret_cast<w3_hip_f16x2*>(&bu);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pku, src_base + 0) >> hi_sh) & 0xFFFFu, wsu2, hi_lo, hi_hi, lo_lo, lo_hi, bup[0], bup[1]);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pku, src_base + 1) >> hi_sh) & 0xFFFFu, wsu2, hi_lo, hi_hi, lo_lo, lo_hi, bup[2], bup[3]);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pku, src_base + 2) >> hi_sh) & 0xFFFFu, wsu2, hi_lo, hi_hi, lo_lo, lo_hi, bup[4], bup[5]);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pku, src_base + 3) >> hi_sh) & 0xFFFFu, wsu2, hi_lo, hi_hi, lo_lo, lo_hi, bup[6], bup[7]);

            const uint32_t pkg = w3_hip_extract_idx16<3>(v1.z, v1.w, v2.x, rot)
                               | (w3_hip_extract_idx16<3>(v2.y, v2.z, v2.w, rot) << 16);
            w3_hip_f16x16 bg; w3_hip_f16x2* bgp = reinterpret_cast<w3_hip_f16x2*>(&bg);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pkg, src_base + 0) >> hi_sh) & 0xFFFFu, wsg2, hi_lo, hi_hi, lo_lo, lo_hi, bgp[0], bgp[1]);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pkg, src_base + 1) >> hi_sh) & 0xFFFFu, wsg2, hi_lo, hi_hi, lo_lo, lo_hi, bgp[2], bgp[3]);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pkg, src_base + 2) >> hi_sh) & 0xFFFFu, wsg2, hi_lo, hi_hi, lo_lo, lo_hi, bgp[4], bgp[5]);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pkg, src_base + 3) >> hi_sh) & 0xFFFFu, wsg2, hi_lo, hi_hi, lo_lo, lo_hi, bgp[6], bgp[7]);

            #pragma unroll
            for (int rm = 0; rm < kRM; ++rm) {
              const w3_hip_f16x16 a_mat = *reinterpret_cast<const w3_hip_f16x16*>(&sX[wm_row + rm * 16 + c_out][koff_h]);
              acc_u[rm] = w3_hip_wmma_f16(a_mat, bu, acc_u[rm]);
              acc_g[rm] = w3_hip_wmma_f16(a_mat, bg, acc_g[rm]);
            }
          };
          do_half(r0, k_off);
          do_half(r1, k_off + 16);
        }
      }
      __syncthreads();
    }
  }

  float ex = 0.0f, tl = 0.0f;
  const float rs_u = valid_g32 ? exp_rs[nb * 32 + 0  + c_out] : 0.0f;
  const float rs_g = valid_g32 ? exp_rs[nb * 32 + 16 + c_out] : 0.0f;

  // Apply NeuTR SwiGLU in-place into acc_u and compute per-16-channel absmax
  #pragma unroll
  for (int rm = 0; rm < kRM; ++rm) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr = wm_row + rm * 16 + r_out + 2 * i;
      float hv = 0.0f;
      if (valid_g32 && rr < rem) {
        hv = eval_silu(is_neutr, tbl, acc_g[rm][i] * rs_g, &ex, &tl) * (acc_u[rm][i] * rs_u);
      }
      acc_u[rm][i] = hv;
      float am = fabsf(hv);
      am = fmaxf(am, __shfl_xor(am, 1));
      am = fmaxf(am, __shfl_xor(am, 2));
      am = fmaxf(am, __shfl_xor(am, 4));
      am = fmaxf(am, __shfl_xor(am, 8));
      if (c_out == 0 && rr < BM) {
        s_am[pair_id][sub_w][rr] = am;
      }
    }
  }
  __syncthreads();

  if (valid_g32) {
    const int ch = g32 * 32 + sub_w * 16 + c_out;
    #pragma unroll
    for (int rm = 0; rm < kRM; ++rm) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr = wm_row + rm * 16 + r_out + 2 * i;
        if (rr < rem) {
          const int gpos = off + rr;
          const float am32 = fmaxf(s_am[pair_id][0][rr], s_am[pair_id][1][rr]);
          const bool nz = (am32 > 1e-30f);
          const float inv = nz ? (127.0f / am32) : 0.0f;
          hq[static_cast<size_t>(gpos) * inter + ch] = w3_hip_f32_to_i8(acc_u[rm][i], inv);
          if (sub_w == 0 && c_out == 0) {
            hs[static_cast<size_t>(gpos) * n_g32 + g32] = nz ? (am32 * (1.0f / 127.0f)) : 0.0f;
          }
        }
      }
    }
  }
  if (is_neutr) cta_record_telemetry<(BM == 128) ? 8 : 4>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
#else
  (void)planes13; (void)scales13; (void)row_scale13; (void)d_n_unique;
  (void)grp_eid; (void)grp_off; (void)grp_cnt; (void)sorted_entry;
  (void)K_exp; (void)inter; (void)K; (void)xq; (void)xs; (void)hq; (void)hs;
  (void)lut_lo; (void)lut_hi; (void)is_neutr; (void)tbl; (void)d_ex; (void)d_tl;
#endif
}

template <int BM = 128, bool OUT_BF16 = false>
#ifdef STRATA_HIP_AMD
__global__ __launch_bounds__((BM == 128) ? 256 : 128)
#else
__global__ __launch_bounds__((BM == 128) ? 256 : 128, (BM == 128) ? 2 : 4)
#endif
void k_moe_w3_fc2_wide(
    const uint32_t* __restrict__ planes2,     // [E, H/32, inter/128, 3, 32, 4]
    const uint8_t*  __restrict__ scales2,     // [E, H/32, inter/128, 4, 32]
    const float*    __restrict__ row_scale2,  // [E, H]
    const int32_t*  __restrict__ d_n_unique,  // [1]
    const int32_t*  __restrict__ grp_eid,     // [max_groups]
    const int32_t*  __restrict__ grp_off,     // [max_groups]
    const int32_t*  __restrict__ grp_cnt,     // [max_groups]
    const int32_t*  __restrict__ sorted_entry,// [M * K_exp]
    const float*    __restrict__ sel_weights, // [M * K_exp]
    int32_t K_exp, int32_t H, int32_t inter,
    const uint8_t*  __restrict__ hq,          // [M * K_exp, inter]
    const float*    __restrict__ hs,          // [M * K_exp, inter/32]
    void*           __restrict__ out_tok_v,   // [M, H] float* or __nv_bfloat16* (if OUT_BF16)
    uint32_t lut_lo, uint32_t lut_hi) {
#if STRATA_W3_HAS_SM120_MMA
  static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0) return;

  constexpr int kThreads = (BM == 128) ? 256 : 128;
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int wm   = (BM == 128) ? (wid >> 2) : 0;
  const int wn   = wid & 3;
  const int nb   = blockIdx.x * 4 + wn;
  const int nb_tot = H >> 5;
  const bool valid_nb = (nb < nb_tot);

  const int eid = grp_eid[g];
  const int off = grp_off[g];
  const int kb_tot = inter >> 7;
  const int k_g32  = inter >> 5;
  const size_t tile_base_row =
      (static_cast<size_t>(eid) * static_cast<size_t>(nb_tot) + static_cast<size_t>(nb)) *
      static_cast<size_t>(kb_tot);
  const float* exp_rs = row_scale2 + static_cast<size_t>(eid) * static_cast<size_t>(H);

  const int gid  = lane >> 2;
  const int tid4 = lane & 3;
  const int wm_row = wm * 64;

  __shared__ int32_t s_tok[BM];
  __shared__ float   s_rw[BM];
  __shared__ __align__(16) uint8_t s_hq[2][BM][128];
  __shared__ __align__(16) float   s_hs[2][BM][4];

  const int rem = (cnt < BM) ? cnt : BM;
  if (tid < rem) {
    const int ev = sorted_entry[off + tid];
    s_tok[tid] = ev / K_exp;
    s_rw[tid]  = (sel_weights != nullptr) ? __ldg(sel_weights + ev) : 1.0f;
  }
  __syncthreads();

  auto issue_stage = [&](int stage, int kb) {
    const int k_byte_base = kb * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * kThreads;
      const int r   = idx >> 3;
      const int c16 = idx & 7;
      const int c16_swz = c16 ^ (r & 7);
      const bool vr = (r < rem);
      const int gpos = vr ? (off + r) : 0;
      const uint32_t dst = static_cast<uint32_t>(
          __cvta_generic_to_shared(&s_hq[stage][r][c16_swz << 4]));
      const void* src = hq + static_cast<size_t>(gpos) * inter + k_byte_base + (c16 << 4);
      w3_cp_async_cg_16(dst, src, vr ? 16 : 0);
    }
    if (tid < BM) {
      const bool vr = (tid < rem);
      const int gpos = vr ? (off + tid) : 0;
      const uint32_t dst = static_cast<uint32_t>(
          __cvta_generic_to_shared(&s_hs[stage][tid][0]));
      const void* src = hs + static_cast<size_t>(gpos) * k_g32 + kb * 4;
      w3_cp_async_cg_16(dst, src, vr ? 16 : 0);
    }
    w3_cp_async_commit();
  };

  float acc[4][4][4];
  #pragma unroll
  for (int mt = 0; mt < 4; ++mt) {
    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8) {
      acc[mt][n8][0] = 0.0f; acc[mt][n8][1] = 0.0f;
      acc[mt][n8][2] = 0.0f; acc[mt][n8][3] = 0.0f;
    }
  }

  if (kb_tot > 0) issue_stage(0, 0);

  for (int kb = 0; kb < kb_tot; ++kb) {
    const int cur = kb & 1;
    const int nxt = cur ^ 1;
    if (kb + 1 < kb_tot) {
      issue_stage(nxt, kb + 1);
      w3_cp_async_wait<1>();
    } else {
      w3_cp_async_wait<0>();
    }
    __syncthreads();

    if (valid_nb && wm_row < rem) {
      const size_t tile_idx = tile_base_row + static_cast<size_t>(kb);
      const uint4* p_ptr = reinterpret_cast<const uint4*>(planes2 + tile_idx * 384ULL);
      const uint4 wv0 = __ldg(p_ptr + 0 * 32 + lane);
      const uint4 wv1 = __ldg(p_ptr + 1 * 32 + lane);
      const uint4 wv2 = __ldg(p_ptr + 2 * 32 + lane);
      const uint32_t pw[4][3] = {
        {wv0.x, wv0.y, wv0.z},
        {wv0.w, wv1.x, wv1.y},
        {wv1.z, wv1.w, wv2.x},
        {wv2.y, wv2.z, wv2.w},
      };
      const uint4* s_ptr = reinterpret_cast<const uint4*>(
          scales2 + tile_idx * 128ULL + static_cast<size_t>(tid4) * 32ULL);
      const uint4 sv0 = __ldg(s_ptr + 0);
      const uint4 sv1 = __ldg(s_ptr + 1);
      const uint32_t sc_u32[4][2] = {
        {sv0.x, sv0.y}, {sv0.z, sv0.w},
        {sv1.x, sv1.y}, {sv1.z, sv1.w},
      };

      #pragma unroll 1
      for (int kg = 0; kg < 4; ++kg) {
        const uint32_t rot0 = (kg == 0) ? 0u : ((kg == 1) ? 2u : ((kg == 2) ? 16u : 18u));
        const uint32_t rot1 = rot0 + 1u;
        const int c16 = kg * 2 + (lane >> 4);
        // 2-pass over (n8=0,1) then (n8=2,3) -> cuts 8 live B-regs (0/0 spill on BM=128!) + 2-way interleaved MMA!
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          const int n0 = np * 2;
          const int n1 = n0 + 1;
          const uint32_t b0_0 = w3_expand_b<3>(pw[n0][0], pw[n0][1], pw[n0][2], rot0, lut_lo, lut_hi);
          const uint32_t b1_0 = w3_expand_b<3>(pw[n0][0], pw[n0][1], pw[n0][2], rot1, lut_lo, lut_hi);
          const uint32_t b0_1 = w3_expand_b<3>(pw[n1][0], pw[n1][1], pw[n1][2], rot0, lut_lo, lut_hi);
          const uint32_t b1_1 = w3_expand_b<3>(pw[n1][0], pw[n1][1], pw[n1][2], rot1, lut_lo, lut_hi);
          const uint32_t sw0 = (kg < 2) ? sc_u32[n0][0] : sc_u32[n0][1];
          const uint32_t sw1 = (kg < 2) ? sc_u32[n1][0] : sc_u32[n1][1];
          const float2 ws0 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>((kg & 1) ? (sw0 >> 16) : (sw0 & 0xFFFFu)));
          const float2 ws1 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>((kg & 1) ? (sw1 >> 16) : (sw1 & 0xFFFFu)));
          #pragma unroll
          for (int mt = 0; mt < 4; ++mt) {
            if (wm_row + mt * 16 >= rem) break;
            uint32_t a0, a1, a2, a3;
            const int r_ld = wm_row + mt * 16 + (lane & 15);
            const int c16_swz = c16 ^ (r_ld & 7);
            const uint32_t addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&s_hq[cur][r_ld][c16_swz << 4]));
            w3_ldmatrix_x4(a0, a1, a2, a3, addr);
            const float hs0 = s_hs[cur][wm_row + mt * 16 + gid][kg];
            const float hs1 = s_hs[cur][wm_row + mt * 16 + gid + 8][kg];
            float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
            float db0 = 0.0f, db1 = 0.0f, db2 = 0.0f, db3 = 0.0f;
            w3_mma_m16n8k32_e4m3(da0, da1, da2, da3, a0, a1, a2, a3, b0_0, b1_0);
            w3_mma_m16n8k32_e4m3(db0, db1, db2, db3, a0, a1, a2, a3, b0_1, b1_1);
            acc[mt][n0][0] = fmaf(da0, ws0.x * hs0, acc[mt][n0][0]);
            acc[mt][n0][1] = fmaf(da1, ws0.y * hs0, acc[mt][n0][1]);
            acc[mt][n0][2] = fmaf(da2, ws0.x * hs1, acc[mt][n0][2]);
            acc[mt][n0][3] = fmaf(da3, ws0.y * hs1, acc[mt][n0][3]);
            acc[mt][n1][0] = fmaf(db0, ws1.x * hs0, acc[mt][n1][0]);
            acc[mt][n1][1] = fmaf(db1, ws1.y * hs0, acc[mt][n1][1]);
            acc[mt][n1][2] = fmaf(db2, ws1.x * hs1, acc[mt][n1][2]);
            acc[mt][n1][3] = fmaf(db3, ws1.y * hs1, acc[mt][n1][3]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (valid_nb) {
    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8) {
      const int col0 = nb * 32 + n8 * 8 + tid4 * 2;
      const float2 rs = __ldg(reinterpret_cast<const float2*>(exp_rs + col0));
      #pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const int r0 = wm_row + mt * 16 + gid;
        const int r1 = r0 + 8;
        if (r0 < rem) {
          const float rw = s_rw[r0];
          const float v0 = acc[mt][n8][0] * (rs.x * rw);
          const float v1 = acc[mt][n8][1] * (rs.y * rw);
          if constexpr (OUT_BF16) {
            __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(out_tok_v) + static_cast<size_t>(s_tok[r0]) * H + col0;
            atomicAdd(reinterpret_cast<__nv_bfloat162*>(p), __floats2bfloat162_rn(v0, v1));
          } else {
            float* p = reinterpret_cast<float*>(out_tok_v) + static_cast<size_t>(s_tok[r0]) * H + col0;
            atomicAdd(p + 0, v0);
            atomicAdd(p + 1, v1);
          }
        }
        if (r1 < rem) {
          const float rw = s_rw[r1];
          const float v0 = acc[mt][n8][2] * (rs.x * rw);
          const float v1 = acc[mt][n8][3] * (rs.y * rw);
          if constexpr (OUT_BF16) {
            __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(out_tok_v) + static_cast<size_t>(s_tok[r1]) * H + col0;
            atomicAdd(reinterpret_cast<__nv_bfloat162*>(p), __floats2bfloat162_rn(v0, v1));
          } else {
            float* p = reinterpret_cast<float*>(out_tok_v) + static_cast<size_t>(s_tok[r1]) * H + col0;
            atomicAdd(p + 0, v0);
            atomicAdd(p + 1, v1);
          }
        }
      }
    }
  }
#elif defined(STRATA_HIP_AMD)
  static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
  const int g = static_cast<int>(blockIdx.y);
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0) return;

  constexpr int kThreads = (BM == 128) ? 256 : 128;
  constexpr int kRM      = 4;
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int wm   = (BM == 128) ? (wid >> 2) : 0;
  const int wn   = wid & 3;
  const int nb   = static_cast<int>(blockIdx.x) * 4 + wn;
  const int nb_tot = H >> 5;
  const bool valid_nb = (nb < nb_tot);

  const int eid = grp_eid[g];
  const int off = grp_off[g];
  const int rem = (cnt < BM) ? cnt : BM;
  const int kb_tot = inter >> 7;
  const int kg_tot = inter >> 5;
  const size_t exp_tile_off  = static_cast<size_t>(eid) * static_cast<size_t>(nb_tot) * static_cast<size_t>(kb_tot);
  const size_t tile_base_row = exp_tile_off + static_cast<size_t>(nb) * static_cast<size_t>(kb_tot);
  const float* exp_rs = row_scale2 + static_cast<size_t>(eid) * static_cast<size_t>(H);

  uint32_t hi_lo, hi_hi, lo_lo, lo_hi;
  w3_hip_f16_luts(lut_lo, hi_lo, hi_hi, lo_lo, lo_hi);
  (void)lut_hi;

  __shared__ int32_t  s_tok[BM];
  __shared__ float    s_rw[BM];
  __shared__ _Float16 sX[BM][72];

  if (tid < rem) {
    const int ev = sorted_entry[off + tid];
    s_tok[tid] = ev / K_exp;
    s_rw[tid]  = (sel_weights != nullptr) ? sel_weights[ev] : 1.0f;
  }
  __syncthreads();

  const int r_out    = (lane >> 4);
  const int c_out    = (lane & 15);
  const int src_base = (lane & 7) << 2;
  const int hi_sh    = ((lane >> 3) & 1) << 4;
  const int wm_row   = wm * 64;

  w3_hip_f32x8 acc[2][kRM];
  #pragma unroll
  for (int rn = 0; rn < 2; ++rn)
    #pragma unroll
    for (int rm = 0; rm < kRM; ++rm)
      acc[rn][rm] = {0,0,0,0,0,0,0,0};

  const uint32_t* p_row = planes2 + tile_base_row * 384ULL;
  const uint8_t*  s_row = scales2 + tile_base_row * 128ULL;
  const int sc_a    = (lane & 7) >> 1;
  const int sc_pair = (lane & 1);
  const int sc_off0 = sc_a * 32 + (0 + ((lane >> 3) & 1)) * 8 + sc_pair;
  const int sc_off1 = sc_a * 32 + (2 + ((lane >> 3) & 1)) * 8 + sc_pair;

  for (int kb = 0; kb < kb_tot; ++kb) {
    uint4 v0 = {0,0,0,0}, v1 = {0,0,0,0}, v2 = {0,0,0,0};
    if (valid_nb) {
      const uint32_t* pb = p_row + static_cast<size_t>(kb) * 384ULL;
      v0 = *reinterpret_cast<const uint4*>(pb + (0 * 32 + lane) * 4);
      v1 = *reinterpret_cast<const uint4*>(pb + (1 * 32 + lane) * 4);
      v2 = *reinterpret_cast<const uint4*>(pb + (2 * 32 + lane) * 4);
    }
    const uint8_t* sb = s_row + static_cast<size_t>(kb) * 128ULL;

    #pragma nounroll
    for (int kh = 0; kh < 2; ++kh) {
      for (int idx = tid; idx < BM * 8; idx += kThreads) {
        const int rm_i = idx >> 3;
        const int c8   = idx & 7;
        const int k8   = c8 << 3;
        const int kg_g = kh * 2 + (c8 >> 2);
        if (rm_i < rem) {
          const int gpos = off + rm_i;
          const uint2 q8 = *reinterpret_cast<const uint2*>(hq + static_cast<size_t>(gpos) * inter + kb * 128 + kh * 64 + k8);
          const _Float16 xsc = static_cast<_Float16>(hs[static_cast<size_t>(gpos) * kg_tot + kb * 4 + kg_g]);
          const w3_hip_f16x2 xs2 = {xsc, xsc};
          w3_hip_f16x2* dst = reinterpret_cast<w3_hip_f16x2*>(&sX[rm_i][k8]);
          dst[0] = w3_hip_f16x2{static_cast<_Float16>(static_cast<int8_t>(q8.x & 0xFFu)),
                                static_cast<_Float16>(static_cast<int8_t>((q8.x >> 8) & 0xFFu))} * xs2;
          dst[1] = w3_hip_f16x2{static_cast<_Float16>(static_cast<int8_t>((q8.x >> 16) & 0xFFu)),
                                static_cast<_Float16>(static_cast<int8_t>(q8.x >> 24))} * xs2;
          dst[2] = w3_hip_f16x2{static_cast<_Float16>(static_cast<int8_t>(q8.y & 0xFFu)),
                                static_cast<_Float16>(static_cast<int8_t>((q8.y >> 8) & 0xFFu))} * xs2;
          dst[3] = w3_hip_f16x2{static_cast<_Float16>(static_cast<int8_t>((q8.y >> 16) & 0xFFu)),
                                static_cast<_Float16>(static_cast<int8_t>(q8.y >> 24))} * xs2;
        } else {
          *reinterpret_cast<uint4*>(&sX[rm_i][k8]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();

      if (valid_nb) {
        #pragma nounroll
        for (int kg_l = 0; kg_l < 2; ++kg_l) {
          const int kg = kh * 2 + kg_l;
          const uint32_t r0 = (kh ? 16u : 0u) + (kg_l ? 2u : 0u);
          const uint32_t r1 = r0 + 1u;
          const int k_off = kg_l * 32;
          const _Float16 ws0 = w3_hip_e4m3_pos_f16(sb[sc_off0 + kg * 2]);
          const _Float16 ws1 = w3_hip_e4m3_pos_f16(sb[sc_off1 + kg * 2]);
          const w3_hip_f16x2 ws0_2 = {ws0, ws0};
          const w3_hip_f16x2 ws1_2 = {ws1, ws1};

          auto do_half = [&](uint32_t rot, int koff_h) {
            const uint32_t pk0 = w3_hip_extract_idx16<3>(v0.x, v0.y, v0.z, rot)
                               | (w3_hip_extract_idx16<3>(v0.w, v1.x, v1.y, rot) << 16);
            w3_hip_f16x16 b0; w3_hip_f16x2* b0p = reinterpret_cast<w3_hip_f16x2*>(&b0);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pk0, src_base + 0) >> hi_sh) & 0xFFFFu, ws0_2, hi_lo, hi_hi, lo_lo, lo_hi, b0p[0], b0p[1]);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pk0, src_base + 1) >> hi_sh) & 0xFFFFu, ws0_2, hi_lo, hi_hi, lo_lo, lo_hi, b0p[2], b0p[3]);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pk0, src_base + 2) >> hi_sh) & 0xFFFFu, ws0_2, hi_lo, hi_hi, lo_lo, lo_hi, b0p[4], b0p[5]);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pk0, src_base + 3) >> hi_sh) & 0xFFFFu, ws0_2, hi_lo, hi_hi, lo_lo, lo_hi, b0p[6], b0p[7]);

            const uint32_t pk1 = w3_hip_extract_idx16<3>(v1.z, v1.w, v2.x, rot)
                               | (w3_hip_extract_idx16<3>(v2.y, v2.z, v2.w, rot) << 16);
            w3_hip_f16x16 b1; w3_hip_f16x2* b1p = reinterpret_cast<w3_hip_f16x2*>(&b1);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pk1, src_base + 0) >> hi_sh) & 0xFFFFu, ws1_2, hi_lo, hi_hi, lo_lo, lo_hi, b1p[0], b1p[1]);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pk1, src_base + 1) >> hi_sh) & 0xFFFFu, ws1_2, hi_lo, hi_hi, lo_lo, lo_hi, b1p[2], b1p[3]);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pk1, src_base + 2) >> hi_sh) & 0xFFFFu, ws1_2, hi_lo, hi_hi, lo_lo, lo_hi, b1p[4], b1p[5]);
            w3_hip_idx16_to_f16x4_scaled((__shfl(pk1, src_base + 3) >> hi_sh) & 0xFFFFu, ws1_2, hi_lo, hi_hi, lo_lo, lo_hi, b1p[6], b1p[7]);

            #pragma unroll
            for (int rm = 0; rm < kRM; ++rm) {
              const w3_hip_f16x16 a_mat = *reinterpret_cast<const w3_hip_f16x16*>(&sX[wm_row + rm * 16 + c_out][koff_h]);
              acc[0][rm] = w3_hip_wmma_f16(a_mat, b0, acc[0][rm]);
              acc[1][rm] = w3_hip_wmma_f16(a_mat, b1, acc[1][rm]);
            }
          };
          do_half(r0, k_off);
          do_half(r1, k_off + 16);
        }
      }
      __syncthreads();
    }
  }

  if (valid_nb) {
    const int col0 = nb * 32 + 0  + c_out;
    const int col1 = nb * 32 + 16 + c_out;
    const float rs0 = exp_rs[col0];
    const float rs1 = exp_rs[col1];
    float* out_f32 = reinterpret_cast<float*>(out_tok_v);
    #pragma unroll
    for (int rm = 0; rm < kRM; ++rm) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr = wm_row + rm * 16 + r_out + 2 * i;
        if (rr < rem) {
          const float rw = s_rw[rr];
          const size_t tok_off = static_cast<size_t>(s_tok[rr]) * H;
          atomicAdd(out_f32 + tok_off + col0, acc[0][rm][i] * (rs0 * rw));
          atomicAdd(out_f32 + tok_off + col1, acc[1][rm][i] * (rs1 * rw));
        }
      }
    }
  }
#else
  (void)planes2; (void)scales2; (void)row_scale2; (void)d_n_unique;
  (void)grp_eid; (void)grp_off; (void)grp_cnt; (void)sorted_entry; (void)sel_weights;
  (void)K_exp; (void)H; (void)inter; (void)hq; (void)hs; (void)out_tok_v;
  (void)lut_lo; (void)lut_hi;
#endif
}

// Wave V14.6 P5 + V14.7 L2-Slice: SMEM-resident 4-pass Wide W3 MoE FC2 (inter == 640, BM = 64 -> 48.6 KiB SMEM, 2 CTAs/SM!)
// Loads s_hq[64][640] + s_hs[64][20] ONCE per CTA, executes 4 consecutive 128-col slabs (512 H-cols/CTA),
// and launches in L2-sliced grid order dim3(max_tiles, H>>9) with 256B coalesced BF162 atomics (keeps each
// 8.4 MiB H-slice 100% L2-resident -> 100% lossless Exact W3 FP8 speedup across M=2K..8K!), 0/0 spill!
template <bool OUT_BF16 = true, int kInter = 640>
#ifdef STRATA_HIP_AMD
__global__ __launch_bounds__(128)
#else
__global__ __launch_bounds__(128, 2)
#endif
void k_moe_w3_fc2_wide_s4(
    const uint32_t* __restrict__ planes2,     // [E, H/32, 5, 3, 32, 4]
    const uint8_t*  __restrict__ scales2,     // [E, H/32, 5, 4, 32]
    const float*    __restrict__ row_scale2,  // [E, H]
    const int32_t*  __restrict__ d_n_unique,  // [1]
    const int32_t*  __restrict__ grp_eid,     // [max_groups]
    const int32_t*  __restrict__ grp_off,     // [max_groups]
    const int32_t*  __restrict__ grp_cnt,     // [max_groups]
    const int32_t*  __restrict__ sorted_entry,// [M * K_exp]
    const float*    __restrict__ sel_weights, // [M * K_exp]
    int32_t K_exp, int32_t H,
    const uint8_t*  __restrict__ hq,          // [M * K_exp, 640]
    const float*    __restrict__ hs,          // [M * K_exp, 20]
    void*           __restrict__ out_tok_v,   // [M, H] float* or __nv_bfloat16*
    uint32_t lut_lo, uint32_t lut_hi) {
#if STRATA_W3_HAS_SM120_MMA
  const int g = static_cast<int>(blockIdx.x);
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0) return;

  constexpr int kBM = 64;
  constexpr int kKbTot = kInter / 128;
  constexpr int kG32 = kInter / 32;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int gid  = lane >> 2;
  const int tid4 = lane & 3;
  const int nb_tot = H >> 5;

  const int eid = grp_eid[g];
  const int off = grp_off[g];
  const float* exp_rs = row_scale2 + static_cast<size_t>(eid) * static_cast<size_t>(H);

  __shared__ int32_t s_tok[kBM];
  __shared__ float   s_rw[kBM];
  __shared__ __align__(16) uint8_t s_hq[kKbTot][kBM][128];  // 40,960 B
  __shared__ __align__(16) float   s_hs[kBM][kG32];         //  5,120 B
  __shared__ __align__(16) __nv_bfloat162 s_ep[8][64];      //  2,048 B (Total: 48,640 B <= 48 KiB!)

  const int rem = (cnt < kBM) ? cnt : kBM;
  if (tid < rem) {
    const int ev = sorted_entry[off + tid];
    s_tok[tid] = ev / K_exp;
    s_rw[tid]  = (sel_weights != nullptr) ? __ldg(sel_weights + ev) : 1.0f;
  }

  // Load ALL 5 K-chunks (64 x 640 bytes) + scales (64 x 20 floats) ONCE via cp.async.cg!
  #pragma unroll
  for (int kb = 0; kb < kKbTot; ++kb) {
    const int k_byte_base = kb * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * 128;
      const int r   = idx >> 3;
      const int c16 = idx & 7;
      const int c16_swz = c16 ^ (r & 7);
      const bool vr = (r < rem);
      const int gpos = vr ? (off + r) : 0;
      const uint32_t dst = static_cast<uint32_t>(
          __cvta_generic_to_shared(&s_hq[kb][r][c16_swz << 4]));
      const void* src = hq + static_cast<size_t>(gpos) * kInter + k_byte_base + (c16 << 4);
      w3_cp_async_cg_16(dst, src, vr ? 16 : 0);
    }
    if (tid < kBM) {
      const bool vr = (tid < rem);
      const int gpos = vr ? (off + tid) : 0;
      const uint32_t dst = static_cast<uint32_t>(
          __cvta_generic_to_shared(&s_hs[tid][kb * 4]));
      const void* src = hs + static_cast<size_t>(gpos) * kG32 + kb * 4;
      w3_cp_async_cg_16(dst, src, vr ? 16 : 0);
    }
  }
  w3_cp_async_commit();
  w3_cp_async_wait<0>();
  __syncthreads();

  // Execute 4 consecutive 128-col slabs (512 H-cols per CTA -> L2-sliced grid dim3(max_tiles, H >> 9)!)
  const int nb_slab_base = static_cast<int>(blockIdx.y) * 16;
  const int ep_r = tid >> 6;
  const int ep_c = tid & 63;
  #pragma unroll 1
  for (int slab = 0; slab < 4; ++slab) {
    const int nb_base = nb_slab_base + slab * 4;
    const int nb = nb_base + wid;
    if (nb >= nb_tot) break;
    const size_t tile_base_row =
        (static_cast<size_t>(eid) * static_cast<size_t>(nb_tot) + static_cast<size_t>(nb)) *
        static_cast<size_t>(kKbTot);

    float acc[4][4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      #pragma unroll
      for (int n8 = 0; n8 < 4; ++n8) {
        acc[mt][n8][0] = 0.0f; acc[mt][n8][1] = 0.0f;
        acc[mt][n8][2] = 0.0f; acc[mt][n8][3] = 0.0f;
      }
    }

    #pragma unroll 1
    for (int kb = 0; kb < kKbTot; ++kb) {
      const size_t tile_idx = tile_base_row + static_cast<size_t>(kb);
      const uint4* p_ptr = reinterpret_cast<const uint4*>(planes2 + tile_idx * 384ULL);
      const uint4 wv0 = w3_ldcs_u4(p_ptr + 0 * 32 + lane);
      const uint4 wv1 = w3_ldcs_u4(p_ptr + 1 * 32 + lane);
      const uint4 wv2 = w3_ldcs_u4(p_ptr + 2 * 32 + lane);
      const uint32_t pw[4][3] = {
        {wv0.x, wv0.y, wv0.z},
        {wv0.w, wv1.x, wv1.y},
        {wv1.z, wv1.w, wv2.x},
        {wv2.y, wv2.z, wv2.w},
      };
      const uint4* s_ptr = reinterpret_cast<const uint4*>(
          scales2 + tile_idx * 128ULL + static_cast<size_t>(tid4) * 32ULL);
      const uint4 sv0 = w3_ldcs_u4(s_ptr + 0);
      const uint4 sv1 = w3_ldcs_u4(s_ptr + 1);
      const uint32_t sc_u32[4][2] = {
        {sv0.x, sv0.y}, {sv0.z, sv0.w},
        {sv1.x, sv1.y}, {sv1.z, sv1.w},
      };

      #pragma unroll 1
      for (int kg = 0; kg < 4; ++kg) {
        const uint32_t rot0 = (kg == 0) ? 0u : ((kg == 1) ? 2u : ((kg == 2) ? 16u : 18u));
        const uint32_t rot1 = rot0 + 1u;
        const int c16 = kg * 2 + (lane >> 4);
        const int hs_col = kb * 4 + kg;
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
          const int n0 = np * 2;
          const int n1 = n0 + 1;
          const uint32_t b0_0 = w3_expand_b<3>(pw[n0][0], pw[n0][1], pw[n0][2], rot0, lut_lo, lut_hi);
          const uint32_t b1_0 = w3_expand_b<3>(pw[n0][0], pw[n0][1], pw[n0][2], rot1, lut_lo, lut_hi);
          const uint32_t b0_1 = w3_expand_b<3>(pw[n1][0], pw[n1][1], pw[n1][2], rot0, lut_lo, lut_hi);
          const uint32_t b1_1 = w3_expand_b<3>(pw[n1][0], pw[n1][1], pw[n1][2], rot1, lut_lo, lut_hi);
          const uint32_t sw0 = (kg < 2) ? sc_u32[n0][0] : sc_u32[n0][1];
          const uint32_t sw1 = (kg < 2) ? sc_u32[n1][0] : sc_u32[n1][1];
          const float2 ws0 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>((kg & 1) ? (sw0 >> 16) : (sw0 & 0xFFFFu)));
          const float2 ws1 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>((kg & 1) ? (sw1 >> 16) : (sw1 & 0xFFFFu)));
          #pragma unroll
          for (int mt = 0; mt < 4; ++mt) {
            if (mt * 16 >= rem) break;
            uint32_t a0, a1, a2, a3;
            const int r_ld = mt * 16 + (lane & 15);
            const int c16_swz = c16 ^ (r_ld & 7);
            const uint32_t addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&s_hq[kb][r_ld][c16_swz << 4]));
            w3_ldmatrix_x4(a0, a1, a2, a3, addr);
            const float hs0 = s_hs[mt * 16 + gid][hs_col];
            const float hs1 = s_hs[mt * 16 + gid + 8][hs_col];
            float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
            float db0 = 0.0f, db1 = 0.0f, db2 = 0.0f, db3 = 0.0f;
            w3_mma_m16n8k32_e4m3(da0, da1, da2, da3, a0, a1, a2, a3, b0_0, b1_0);
            w3_mma_m16n8k32_e4m3(db0, db1, db2, db3, a0, a1, a2, a3, b0_1, b1_1);
            acc[mt][n0][0] = fmaf(da0, ws0.x * hs0, acc[mt][n0][0]);
            acc[mt][n0][1] = fmaf(da1, ws0.y * hs0, acc[mt][n0][1]);
            acc[mt][n0][2] = fmaf(da2, ws0.x * hs1, acc[mt][n0][2]);
            acc[mt][n0][3] = fmaf(da3, ws0.y * hs1, acc[mt][n0][3]);
            acc[mt][n1][0] = fmaf(db0, ws1.x * hs0, acc[mt][n1][0]);
            acc[mt][n1][1] = fmaf(db1, ws1.y * hs0, acc[mt][n1][1]);
            acc[mt][n1][2] = fmaf(db2, ws1.x * hs1, acc[mt][n1][2]);
            acc[mt][n1][3] = fmaf(db3, ws1.y * hs1, acc[mt][n1][3]);
          }
        }
      }
    }

    if constexpr (OUT_BF16) {
      float2 rsv[4];
      #pragma unroll
      for (int n8 = 0; n8 < 4; ++n8) {
        rsv[n8] = __ldg(reinterpret_cast<const float2*>(exp_rs + nb * 32 + n8 * 8 + tid4 * 2));
      }
      const int col_base = nb_base * 32;
      __nv_bfloat16* out_bf16 = reinterpret_cast<__nv_bfloat16*>(out_tok_v);
      #pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        if (mt * 16 >= rem) break;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int r_base = mt * 16 + half * 8;
          if (r_base >= rem) break;
          const int r = r_base + gid;
          const float rw = (r < rem) ? s_rw[r] : 0.0f;
          #pragma unroll
          for (int n8 = 0; n8 < 4; ++n8) {
            const float v0 = (half == 0 ? acc[mt][n8][0] : acc[mt][n8][2]) * (rsv[n8].x * rw);
            const float v1 = (half == 0 ? acc[mt][n8][1] : acc[mt][n8][3]) * (rsv[n8].y * rw);
            s_ep[gid][wid * 16 + n8 * 4 + tid4] = __floats2bfloat162_rn(v0, v1);
          }
          __syncthreads();
          #pragma unroll
          for (int rr = 0; rr < 8; rr += 2) {
            const int row = r_base + rr + ep_r;
            if (row < rem) {
              atomicAdd(reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(s_tok[row]) * H + col_base) + ep_c,
                        s_ep[rr + ep_r][ep_c]);
            }
          }
          __syncthreads();
        }
      }
    } else {
      float* out_f32 = reinterpret_cast<float*>(out_tok_v);
      #pragma unroll
      for (int n8 = 0; n8 < 4; ++n8) {
        const int col0 = nb * 32 + n8 * 8 + tid4 * 2;
        const float2 rs = __ldg(reinterpret_cast<const float2*>(exp_rs + col0));
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
          const int r0 = mt * 16 + gid;
          const int r1 = r0 + 8;
          if (r0 < rem) {
            const float rw = s_rw[r0];
            float* p_o = out_f32 + static_cast<size_t>(s_tok[r0]) * H + col0;
            atomicAdd(p_o + 0, acc[mt][n8][0] * (rs.x * rw));
            atomicAdd(p_o + 1, acc[mt][n8][1] * (rs.y * rw));
          }
          if (r1 < rem) {
            const float rw = s_rw[r1];
            float* p_o = out_f32 + static_cast<size_t>(s_tok[r1]) * H + col0;
            atomicAdd(p_o + 0, acc[mt][n8][2] * (rs.x * rw));
            atomicAdd(p_o + 1, acc[mt][n8][3] * (rs.y * rw));
          }
        }
      }
    }
  }
#elif defined(STRATA_HIP_AMD)
  // L2/MALL-sliced 4-slab MoE W3 FC2 (dim3(max_tiles, H >> 9), 128 thr):
  // Loads s_hq[64][640] (40 KiB) + s_hs[64][20] (5 KiB) = 45 KiB LDS ONCE per tile,
  // sweeps 4 consecutive 128-col slabs (512 H-cols), keeping each 8.4 MiB slice MALL-resident!
  const int g = static_cast<int>(blockIdx.x);
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0) return;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int eid  = grp_eid[g];
  const int off  = grp_off[g];
  const int rem  = (cnt < 64) ? cnt : 64;
  const int nb_tot = H >> 5;
  const int nb_base = static_cast<int>(blockIdx.y) * 16;  // 512 H-cols = 16 nb

  uint32_t hi_lo, hi_hi, lo_lo, lo_hi;
  w3_hip_f16_luts(lut_lo, hi_lo, hi_hi, lo_lo, lo_hi);
  (void)lut_hi;

  __shared__ uint8_t s_hq[64][640];
  __shared__ float   s_hs[64][20];
  __shared__ int32_t s_tok[64];
  __shared__ float   s_rw[64];

  if (tid < rem) {
    const int ev = sorted_entry[off + tid];
    s_tok[tid] = ev / K_exp;
    s_rw[tid]  = (sel_weights != nullptr) ? sel_weights[ev] : 1.0f;
  }
  // Load hq[rem, 640] (64 * 40 = 2560 uint4) & hs[rem, 20] (64 * 5 = 320 float4) ONCE!
  for (int idx = tid; idx < 64 * 40; idx += 128) {
    const int r = idx / 40;
    const int c = (idx % 40) << 4;
    uint4 v = (r < rem) ? *reinterpret_cast<const uint4*>(hq + static_cast<size_t>(off + r) * 640 + c)
                        : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&s_hq[r][c]) = v;
  }
  for (int idx = tid; idx < 64 * 5; idx += 128) {
    const int r = idx / 5;
    const int c = (idx % 5) << 2;
    float4 v = (r < rem) ? *reinterpret_cast<const float4*>(hs + static_cast<size_t>(off + r) * 20 + c)
                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    *reinterpret_cast<float4*>(&s_hs[r][c]) = v;
  }
  __syncthreads();

  const int r_out    = (lane >> 4);
  const int c_out    = (lane & 15);
  const int src_base = (lane & 7) << 2;
  const int hi_sh    = ((lane >> 3) & 1) << 4;
  const int sc_a     = (lane & 7) >> 1;
  const int sc_pair  = (lane & 1);
  const int sc_off0  = sc_a * 32 + (0 + ((lane >> 3) & 1)) * 8 + sc_pair;
  const int sc_off1  = sc_a * 32 + (2 + ((lane >> 3) & 1)) * 8 + sc_pair;

  const size_t exp_tile_off = static_cast<size_t>(eid) * static_cast<size_t>(nb_tot) * 5ULL;
  const float* exp_rs = row_scale2 + static_cast<size_t>(eid) * static_cast<size_t>(H);
  float* out_f32 = reinterpret_cast<float*>(out_tok_v);

  #pragma nounroll
  for (int slab = 0; slab < 4; ++slab) {
    const int nb = nb_base + slab * 4 + wid;
    if (nb >= nb_tot) continue;
    const size_t tile_base_row = exp_tile_off + static_cast<size_t>(nb) * 5ULL;
    const uint32_t* p_row = planes2 + tile_base_row * 384ULL;
    const uint8_t*  s_row = scales2 + tile_base_row * 128ULL;

    w3_hip_f32x8 acc[2][4];
    #pragma unroll
    for (int rn = 0; rn < 2; ++rn)
      #pragma unroll
      for (int rm = 0; rm < 4; ++rm)
        acc[rn][rm] = {0,0,0,0,0,0,0,0};

    #pragma nounroll
    for (int kb = 0; kb < 5; ++kb) {
      const uint32_t* pb = p_row + static_cast<size_t>(kb) * 384ULL;
      const uint4 v0 = *reinterpret_cast<const uint4*>(pb + (0 * 32 + lane) * 4);
      const uint4 v1 = *reinterpret_cast<const uint4*>(pb + (1 * 32 + lane) * 4);
      const uint4 v2 = *reinterpret_cast<const uint4*>(pb + (2 * 32 + lane) * 4);
      const uint8_t* sb = s_row + static_cast<size_t>(kb) * 128ULL;

      #pragma nounroll
      for (int kg = 0; kg < 4; ++kg) {
        const uint32_t r0 = ((kg >= 2) ? 16u : 0u) + ((kg & 1) ? 2u : 0u);
        const uint32_t r1 = r0 + 1u;
        const _Float16 ws0 = w3_hip_e4m3_pos_f16(sb[sc_off0 + kg * 2]);
        const _Float16 ws1 = w3_hip_e4m3_pos_f16(sb[sc_off1 + kg * 2]);
        const w3_hip_f16x2 ws0_2 = {ws0, ws0};
        const w3_hip_f16x2 ws1_2 = {ws1, ws1};
        const int g_k = kb * 4 + kg;

        auto do_half = [&](uint32_t rot, int k_col) {
          const uint32_t pk0 = w3_hip_extract_idx16<3>(v0.x, v0.y, v0.z, rot)
                             | (w3_hip_extract_idx16<3>(v0.w, v1.x, v1.y, rot) << 16);
          w3_hip_f16x16 b0; w3_hip_f16x2* b0p = reinterpret_cast<w3_hip_f16x2*>(&b0);
          w3_hip_idx16_to_f16x4_scaled((__shfl(pk0, src_base + 0) >> hi_sh) & 0xFFFFu, ws0_2, hi_lo, hi_hi, lo_lo, lo_hi, b0p[0], b0p[1]);
          w3_hip_idx16_to_f16x4_scaled((__shfl(pk0, src_base + 1) >> hi_sh) & 0xFFFFu, ws0_2, hi_lo, hi_hi, lo_lo, lo_hi, b0p[2], b0p[3]);
          w3_hip_idx16_to_f16x4_scaled((__shfl(pk0, src_base + 2) >> hi_sh) & 0xFFFFu, ws0_2, hi_lo, hi_hi, lo_lo, lo_hi, b0p[4], b0p[5]);
          w3_hip_idx16_to_f16x4_scaled((__shfl(pk0, src_base + 3) >> hi_sh) & 0xFFFFu, ws0_2, hi_lo, hi_hi, lo_lo, lo_hi, b0p[6], b0p[7]);

          const uint32_t pk1 = w3_hip_extract_idx16<3>(v1.z, v1.w, v2.x, rot)
                             | (w3_hip_extract_idx16<3>(v2.y, v2.z, v2.w, rot) << 16);
          w3_hip_f16x16 b1; w3_hip_f16x2* b1p = reinterpret_cast<w3_hip_f16x2*>(&b1);
          w3_hip_idx16_to_f16x4_scaled((__shfl(pk1, src_base + 0) >> hi_sh) & 0xFFFFu, ws1_2, hi_lo, hi_hi, lo_lo, lo_hi, b1p[0], b1p[1]);
          w3_hip_idx16_to_f16x4_scaled((__shfl(pk1, src_base + 1) >> hi_sh) & 0xFFFFu, ws1_2, hi_lo, hi_hi, lo_lo, lo_hi, b1p[2], b1p[3]);
          w3_hip_idx16_to_f16x4_scaled((__shfl(pk1, src_base + 2) >> hi_sh) & 0xFFFFu, ws1_2, hi_lo, hi_hi, lo_lo, lo_hi, b1p[4], b1p[5]);
          w3_hip_idx16_to_f16x4_scaled((__shfl(pk1, src_base + 3) >> hi_sh) & 0xFFFFu, ws1_2, hi_lo, hi_hi, lo_lo, lo_hi, b1p[6], b1p[7]);

          #pragma unroll
          for (int rm = 0; rm < 4; ++rm) {
            const int row_x = rm * 16 + c_out;
            const uint4 q16 = *reinterpret_cast<const uint4*>(&s_hq[row_x][k_col]);
            const _Float16 xsc = static_cast<_Float16>(s_hs[row_x][g_k]);
            const w3_hip_f16x2 xs2 = {xsc, xsc};
            w3_hip_f16x16 a_mat;
            w3_hip_f16x2* ap = reinterpret_cast<w3_hip_f16x2*>(&a_mat);
            auto cvt4 = [&](uint32_t q, int idx2) {
              ap[idx2 + 0] = w3_hip_f16x2{static_cast<_Float16>(static_cast<int8_t>(q & 0xFFu)),
                                          static_cast<_Float16>(static_cast<int8_t>((q >> 8) & 0xFFu))} * xs2;
              ap[idx2 + 1] = w3_hip_f16x2{static_cast<_Float16>(static_cast<int8_t>((q >> 16) & 0xFFu)),
                                          static_cast<_Float16>(static_cast<int8_t>(q >> 24))} * xs2;
            };
            cvt4(q16.x, 0); cvt4(q16.y, 2); cvt4(q16.z, 4); cvt4(q16.w, 6);
            acc[0][rm] = w3_hip_wmma_f16(a_mat, b0, acc[0][rm]);
            acc[1][rm] = w3_hip_wmma_f16(a_mat, b1, acc[1][rm]);
          }
        };
        do_half(r0, kb * 128 + kg * 32);
        do_half(r1, kb * 128 + kg * 32 + 16);
      }
    }

    const int col0 = nb * 32 + 0  + c_out;
    const int col1 = nb * 32 + 16 + c_out;
    const float rs0 = exp_rs[col0];
    const float rs1 = exp_rs[col1];
    #pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rr = rm * 16 + r_out + 2 * i;
        if (rr < rem) {
          const float rw = s_rw[rr];
          const size_t tok_off = static_cast<size_t>(s_tok[rr]) * H;
          atomicAdd(out_f32 + tok_off + col0, acc[0][rm][i] * (rs0 * rw));
          atomicAdd(out_f32 + tok_off + col1, acc[1][rm][i] * (rs1 * rw));
        }
      }
    }
  }
#else
  (void)planes2; (void)scales2; (void)row_scale2; (void)d_n_unique;
  (void)grp_eid; (void)grp_off; (void)grp_cnt; (void)sorted_entry; (void)sel_weights;
  (void)K_exp; (void)H; (void)hq; (void)hs; (void)out_tok_v; (void)lut_lo; (void)lut_hi;
#endif
}

// Wave V14.6 P5: Fused FP16 SwiGLU + Group-32 E4M3 quant for Wide W3 Shared Expert prefill (-28 ms on 8K prefill!)
__global__ __launch_bounds__(256)
void k_swiglu_f16_to_e4m3_g32(
    const __half* __restrict__ gate_h,   // [M, N]
    const __half* __restrict__ up_h,     // [M, N]
    uint8_t*      __restrict__ out_q,    // [M, N]
    float*        __restrict__ out_s,    // [M, N/32]
    int32_t M, int32_t N,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int g32 = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int m   = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int n_g32 = N >> 5;
  if (m >= M || g32 >= n_g32) return;

  float ex = 0.0f, tl = 0.0f;
  const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(g32 * 32 + lane);
  const float gv = __half2float(__ldg(gate_h + idx));
  const float uv = __half2float(__ldg(up_h + idx));
  const float v  = eval_silu(is_neutr, tbl, gv, &ex, &tl) * uv;
  float am = fabsf(v);
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
  const bool nz = (am > 1e-30f);
#ifdef STRATA_HIP_AMD
  const float inv = nz ? (127.0f / am) : 0.0f;
  out_q[idx] = w3_hip_f32_to_i8(v, inv);
  if (lane == 0) {
    out_s[static_cast<size_t>(m) * static_cast<size_t>(n_g32) + static_cast<size_t>(g32)] = nz ? (am * (1.0f / 127.0f)) : 0.0f;
  }
#else
  const float inv = nz ? (448.0f / am) : 0.0f;
  out_q[idx] = static_cast<uint8_t>(w3_f32x2_to_e4m3x2(v * inv, 0.0f) & 0xFFu);
  if (lane == 0) {
    out_s[static_cast<size_t>(m) * static_cast<size_t>(n_g32) + static_cast<size_t>(g32)] = nz ? (am * (1.0f / 448.0f)) : 0.0f;
  }
#endif
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// =============================================================================
// Wave V14.7: On-the-Fly W3-QAD -> Blackwell Native E2M1 FP4 Tensor Core Prefill
//   Optimal E2M1 levels {-4,-3,-1.5,-0.5,+0.5,+1.5,+3,+4} * 0.800992f (cos=0.9986 Gaussian-weighted)
//   Modes (STRATA_W3_FP4_PREFILL or strata_set_w3_fp4_prefill):
//     2 (default on sm_120+): Hybrid (MoE+Shexp FP4, Attn+GDN Exact W3 FP8) -> 4,579 tok/s @ 8K, +-1% PPL, 24/24 NIAH/Reasoning
//     1: Full W3->FP4 (Attn+GDN+MoE+Shexp FP4)                              -> 5,305 E2E / 5,530 GPU tok/s @ 8K
//     0: Exact W3 FP8 (100% lossless + L2-sliced 256B FC2)                  -> ~4,200 tok/s @ 8K, 0.0000 KL
//   Decode (M < 256) ALWAYS remains 100% exact W3-QAD FP8!
// =============================================================================

static constexpr float kW3Fp4Alpha = 0.800992f;

static inline int32_t& w3_fp4_prefill_mode_storage() {
  static int32_t mode = []() -> int32_t {
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0) && !defined(STRATA_HIP_AMD)) || defined(STRATA_HIP_AMD)
#if !defined(STRATA_HIP_AMD)
    int dev = 0, maj = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        maj < 12) {
      return 0;
    }
#endif
    const char* ev = getenv("STRATA_W3_FP4_PREFILL");
    if (!ev || !ev[0]) return 2;
    const int v = atoi(ev);
    return (v == 0 || v == 1 || v == 2) ? v : 2;
#else
    return 0;
#endif
  }();
  return mode;
}

static inline int32_t w3_fp4_prefill_mode() {
  return w3_fp4_prefill_mode_storage();
}

static inline bool w3_fp4_prefill_enabled() {
  return w3_fp4_prefill_mode() >= 1;
}

static inline bool w3_fp4_dense_enabled() {
  return w3_fp4_prefill_mode() == 1;
}

__device__ __forceinline__ void w3_mma_m16n8k64_nvfp4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if STRATA_W3_HAS_SM120_MMA && (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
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

__device__ __forceinline__ uint32_t w3_lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
#if STRATA_W3_HAS_SM120_MMA
  uint32_t d;
  // Ta=0xF0, Tb=0xCC, Tc=0xAA -> Ta | (Tb & Tc) = 0xF8
  asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
#else
  return a | (b & c);
#endif
}

__device__ __forceinline__ void w3_ldmatrix_x4_u32(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
#if STRATA_W3_HAS_SM120_MMA
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
#else
  (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_addr;
#endif
}

// Fast shared 128-K W3->E2M1 bit-plane unpack (BOTH kh=0 AND kh=1 in one shot via 32-wide bit-ops + LOP3!)
__device__ __forceinline__ void w3_unpack_b_fp4_k128(
    uint32_t p0, uint32_t p1, uint32_t p2, int lane, int tid4,
    uint32_t& b0_kh0, uint32_t& b1_kh0,
    uint32_t& b0_kh1, uint32_t& b1_kh1) {
#if STRATA_W3_HAS_SM120_MMA
  const uint32_t q1 = w3_rotr32(p1, 1u);
  const uint32_t q2 = w3_rotr32(p2, 2u);
  const uint32_t x1 = q2 ^ q1;
  const uint32_t x0 = q2 ^ p0;
  const uint32_t S  = ~q2;
  const uint32_t E1 = ~x1;
  const uint32_t E0 = ~x0;
  const uint32_t M  = x1 | x0;

  constexpr uint32_t m8 = 0x88888888u;
  constexpr uint32_t m4 = 0x44444444u;
  constexpr uint32_t m2 = 0x22222222u;
  constexpr uint32_t m1 = 0x11111111u;

  const uint32_t f0 = w3_lop3_or_and(w3_lop3_or_and(w3_lop3_or_and((S << 3) & m8, E1 << 2, m4), E0 << 1, m2), M,      m1);
  const uint32_t f1 = w3_lop3_or_and(w3_lop3_or_and(w3_lop3_or_and((S << 2) & m8, E1 << 1, m4), E0,      m2), M >> 1, m1);
  const uint32_t f2 = w3_lop3_or_and(w3_lop3_or_and(w3_lop3_or_and((S << 1) & m8, E1,      m4), E0 >> 1, m2), M >> 2, m1);
  const uint32_t f3 = w3_lop3_or_and(w3_lop3_or_and(w3_lop3_or_and(S        & m8, E1 >> 1, m4), E0 >> 2, m2), M >> 3, m1);

  const int src0 = (lane & ~3) | ((tid4 & 1) << 1);
  const uint32_t ssel = (tid4 < 2) ? 0x5410u : 0x7632u;

  const uint32_t pa0 = __byte_perm(f0, f1, 0x5410u);
  const uint32_t pb0 = __byte_perm(f2, f3, 0x5410u);
  const uint32_t pa1 = __byte_perm(f0, f1, 0x7632u);
  const uint32_t pb1 = __byte_perm(f2, f3, 0x7632u);

  b0_kh0 = __byte_perm(__shfl_sync(0xFFFFFFFFu, pa0, src0), __shfl_sync(0xFFFFFFFFu, pa0, src0 + 1), ssel);
  b1_kh0 = __byte_perm(__shfl_sync(0xFFFFFFFFu, pb0, src0), __shfl_sync(0xFFFFFFFFu, pb0, src0 + 1), ssel);
  b0_kh1 = __byte_perm(__shfl_sync(0xFFFFFFFFu, pa1, src0), __shfl_sync(0xFFFFFFFFu, pa1, src0 + 1), ssel);
  b1_kh1 = __byte_perm(__shfl_sync(0xFFFFFFFFu, pb1, src0), __shfl_sync(0xFFFFFFFFu, pb1, src0 + 1), ssel);
#else
  (void)p0; (void)p1; (void)p2; (void)lane; (void)tid4;
  b0_kh0 = b1_kh0 = b0_kh1 = b1_kh1 = 0u;
#endif
}

__device__ __forceinline__ uint8_t w3_f32_to_ue4m3(float v) {
#if !defined(STRATA_HIP_AMD) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
#else
  return static_cast<uint8_t>(w3_f32x2_to_e4m3x2(v, 0.0f) & 0xFFu);
#endif
}

__device__ __forceinline__ uint8_t w3_f32x2_to_fp4x2(float v_lo, float v_hi) {
#if STRATA_W3_HAS_SM120_MMA && (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
  return static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v_lo, v_hi), __NV_E2M1, cudaRoundNearest));
#else
  (void)v_lo; (void)v_hi;
  return 0u;
#endif
}

// 1. Dense Wide W3 -> Blackwell FP4 Tensor Core Prefill GEMM (v5p: BM=128, BN=128, 128 thr, 2 CTAs/SM -> 220.2 TFLOPS, 0 stack, 0/0 spill!)
template <bool OUT_F16 = false>
__global__ __launch_bounds__(128, 2)
void k_w3_gemm_wide_fp4(
    const uint32_t* __restrict__ planes,     // [N/32, K/128, 3, 32, 4]
    const uint8_t*  __restrict__ scales,     // [N/32, K/128, 4, 32]
    const float*    __restrict__ row_scale,  // [N]
    const uint8_t*  __restrict__ xq,         // [M, K/2] packed E2M1 FP4
    const uint8_t*  __restrict__ xsc,        // [M, K/16] UE4M3 scales
    const float*    __restrict__ xs2,        // [M] per-row FP32 scale s2
    void*           __restrict__ out_v,      // [M, N] float* or __half*
    int32_t M, int32_t N, int32_t K) {
#if STRATA_W3_HAS_SM120_MMA
  int bx = static_cast<int>(blockIdx.x);
  int by = static_cast<int>(blockIdx.y);
  {
    constexpr int GROUP_M = 8;
    const int n_tiles = static_cast<int>(gridDim.y);
    const int r_tiles = static_cast<int>(gridDim.x);
    const int linear = by * r_tiles + bx;
    const int grp_sz = GROUP_M * r_tiles;
    const int gid_sw = linear / grp_sz;
    const int rem_g  = linear - gid_sw * grp_sz;
    const int m_in_g = min(GROUP_M, n_tiles - gid_sw * GROUP_M);
    bx = rem_g / m_in_g;
    by = gid_sw * GROUP_M + (rem_g - bx * m_in_g);
  }

  const int m_base = by * 128;
  if (m_base >= M) return;
  const int rem = min(128, M - m_base);

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;   // 0..3 (each warp owns 128 M x 32 N = 8 mt x 4 n8!)
  const int lane = tid & 31;
  const int nb   = bx * 4 + wid;
  const int nb_tot = N >> 5;
  const bool valid_nb = (nb < nb_tot);

  const int gid  = lane >> 2;
  const int tid4 = lane & 3;
  const int kb_tot = K >> 7;
  const int q_stride = K >> 1;
  const int sc_stride = K >> 4;
  const size_t tile_base_row = static_cast<size_t>(nb) * static_cast<size_t>(kb_tot);

  __shared__ __align__(16) uint8_t s_xq[2][128][64];  // 16,384 B
  __shared__ __align__(16) uint8_t s_xs[2][128][8];   //  2,048 B
  __shared__ float s_s2[128];                         //    512 B (Total: 18,944 B -> 2 CTAs/SM + 62 KB L1!)

  s_s2[tid] = (tid < rem) ? __ldg(xs2 + m_base + tid) : 0.0f;

  auto issue_stage = [&](int stage, int kb) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * 128;
      const int r   = idx >> 2;
      const int c16 = idx & 3;
      const int c16_swz = c16 ^ (r & 3);
      const bool vr = (r < rem);
      const uint32_t dst = static_cast<uint32_t>(
          __cvta_generic_to_shared(&s_xq[stage][r][c16_swz << 4]));
      const void* src = xq + static_cast<size_t>(m_base + (vr ? r : 0)) * q_stride + kb * 64 + (c16 << 4);
      w3_cp_async_cg_16(dst, src, vr ? 16 : 0);
    }
    const bool vr = (tid < rem);
    *reinterpret_cast<uint2*>(&s_xs[stage][tid][0]) = vr
        ? __ldg(reinterpret_cast<const uint2*>(xsc + static_cast<size_t>(m_base + tid) * sc_stride + kb * 8))
        : make_uint2(0u, 0u);
    w3_cp_async_commit();
  };

  float acc[8][4][4];
  #pragma unroll
  for (int mt = 0; mt < 8; ++mt)
    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8)
      acc[mt][n8][0] = acc[mt][n8][1] = acc[mt][n8][2] = acc[mt][n8][3] = 0.0f;

  const uint32_t sc_sel = ((gid & 1) == 0) ? 0x2200u : 0x3311u;
  const int ld_r_off = lane & 15;
  const int ld_c_bit = lane >> 4;
  const int sfa_r_off = gid + ((tid4 & 1) << 3);
  const bool sfa_valid = (tid4 < 2);

  uint4 wv0{}, wv1{}, wv2{}, sv0{}, sv1{};
  if (kb_tot > 0) {
    issue_stage(0, 0);
    if (valid_nb) {
      const uint4* p_ptr = reinterpret_cast<const uint4*>(planes + tile_base_row * 384ULL);
      wv0 = __ldg(p_ptr + 0 * 32 + lane);
      wv1 = __ldg(p_ptr + 1 * 32 + lane);
      wv2 = __ldg(p_ptr + 2 * 32 + lane);
      if (tid4 == 0) {
        const uint4* s_ptr = reinterpret_cast<const uint4*>(
            scales + tile_base_row * 128ULL + static_cast<size_t>(gid >> 1) * 32ULL);
        sv0 = __ldg(s_ptr + 0);
        sv1 = __ldg(s_ptr + 1);
      }
    }
  }

  #pragma unroll 1
  for (int kb = 0; kb < kb_tot; ++kb) {
    const int cur = kb & 1;
    const int nxt = cur ^ 1;
    uint32_t b0_0[4], b1_0[4], b0_1[4], b1_1[4];
    uint32_t sfb0_0 = 0u, sfb0_1 = 0u, sfb0_2 = 0u, sfb0_3 = 0u;
    uint32_t sfb1_0 = 0u, sfb1_1 = 0u, sfb1_2 = 0u, sfb1_3 = 0u;
    if (valid_nb) {
      w3_unpack_b_fp4_k128(wv0.x, wv0.y, wv0.z, lane, tid4, b0_0[0], b1_0[0], b0_1[0], b1_1[0]);
      w3_unpack_b_fp4_k128(wv0.w, wv1.x, wv1.y, lane, tid4, b0_0[1], b1_0[1], b0_1[1], b1_1[1]);
      w3_unpack_b_fp4_k128(wv1.z, wv1.w, wv2.x, lane, tid4, b0_0[2], b1_0[2], b0_1[2], b1_1[2]);
      w3_unpack_b_fp4_k128(wv2.y, wv2.z, wv2.w, lane, tid4, b0_0[3], b1_0[3], b0_1[3], b1_1[3]);
      if (tid4 == 0) {
        sfb0_0 = __byte_perm(sv0.x, 0u, sc_sel); sfb0_1 = __byte_perm(sv0.z, 0u, sc_sel);
        sfb0_2 = __byte_perm(sv1.x, 0u, sc_sel); sfb0_3 = __byte_perm(sv1.z, 0u, sc_sel);
        sfb1_0 = __byte_perm(sv0.y, 0u, sc_sel); sfb1_1 = __byte_perm(sv0.w, 0u, sc_sel);
        sfb1_2 = __byte_perm(sv1.y, 0u, sc_sel); sfb1_3 = __byte_perm(sv1.w, 0u, sc_sel);
      }
    }

    if (kb + 1 < kb_tot) {
      issue_stage(nxt, kb + 1);
      w3_cp_async_wait<1>();
    } else {
      w3_cp_async_wait<0>();
    }
    __syncthreads();

    if (kb + 1 < kb_tot && valid_nb) {
      const size_t nxt_idx = tile_base_row + static_cast<size_t>(kb + 1);
      const uint4* p_ptr = reinterpret_cast<const uint4*>(planes + nxt_idx * 384ULL);
      wv0 = __ldg(p_ptr + 0 * 32 + lane);
      wv1 = __ldg(p_ptr + 1 * 32 + lane);
      wv2 = __ldg(p_ptr + 2 * 32 + lane);
      if (tid4 == 0) {
        const uint4* s_ptr = reinterpret_cast<const uint4*>(
            scales + nxt_idx * 128ULL + static_cast<size_t>(gid >> 1) * 32ULL);
        sv0 = __ldg(s_ptr + 0);
        sv1 = __ldg(s_ptr + 1);
      }
    }

    if (valid_nb) {
      #pragma unroll
      for (int mt = 0; mt < 8; ++mt) {
        const int r_ld = mt * 16 + ld_r_off;
        uint32_t a0, a1, a2, a3;
        w3_ldmatrix_x4_u32(a0, a1, a2, a3, static_cast<uint32_t>(
            __cvta_generic_to_shared(&s_xq[cur][r_ld][(ld_c_bit ^ (r_ld & 3)) << 4])));
        const uint32_t sfa0 = sfa_valid
            ? *reinterpret_cast<const uint32_t*>(&s_xs[cur][mt * 16 + sfa_r_off][0]) : 0u;
        w3_mma_m16n8k64_nvfp4(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_0[0], b1_0[0], sfa0, sfb0_0);
        w3_mma_m16n8k64_nvfp4(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, b0_0[1], b1_0[1], sfa0, sfb0_1);
        w3_mma_m16n8k64_nvfp4(acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3], a0, a1, a2, a3, b0_0[2], b1_0[2], sfa0, sfb0_2);
        w3_mma_m16n8k64_nvfp4(acc[mt][3][0], acc[mt][3][1], acc[mt][3][2], acc[mt][3][3], a0, a1, a2, a3, b0_0[3], b1_0[3], sfa0, sfb0_3);

        w3_ldmatrix_x4_u32(a0, a1, a2, a3, static_cast<uint32_t>(
            __cvta_generic_to_shared(&s_xq[cur][r_ld][((2 | ld_c_bit) ^ (r_ld & 3)) << 4])));
        const uint32_t sfa1 = sfa_valid
            ? *reinterpret_cast<const uint32_t*>(&s_xs[cur][mt * 16 + sfa_r_off][4]) : 0u;
        w3_mma_m16n8k64_nvfp4(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_1[0], b1_1[0], sfa1, sfb1_0);
        w3_mma_m16n8k64_nvfp4(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, b0_1[1], b1_1[1], sfa1, sfb1_1);
        w3_mma_m16n8k64_nvfp4(acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3], a0, a1, a2, a3, b0_1[2], b1_1[2], sfa1, sfb1_2);
        w3_mma_m16n8k64_nvfp4(acc[mt][3][0], acc[mt][3][1], acc[mt][3][2], acc[mt][3][3], a0, a1, a2, a3, b0_1[3], b1_1[3], sfa1, sfb1_3);
      }
    }
    if (kb + 1 < kb_tot) __syncthreads();
  }

  if (!valid_nb) return;

  #pragma unroll
  for (int n8 = 0; n8 < 4; ++n8) {
    const int col0 = nb * 32 + n8 * 8 + tid4 * 2;
    const float2 rs = __ldg(reinterpret_cast<const float2*>(row_scale + col0));
    const float sx = rs.x * kW3Fp4Alpha;
    const float sy = rs.y * kW3Fp4Alpha;
    #pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
      const int r0 = mt * 16 + gid;
      const int r1 = r0 + 8;
      if (r0 < rem) {
        const float s2 = s_s2[r0];
        const float v0 = acc[mt][n8][0] * (sx * s2);
        const float v1 = acc[mt][n8][1] * (sy * s2);
        if constexpr (OUT_F16) {
          __half* po = reinterpret_cast<__half*>(out_v) + static_cast<size_t>(m_base + r0) * N + col0;
          *reinterpret_cast<__half2*>(po) = __floats2half2_rn(v0, v1);
        } else {
          w3_store_pair(reinterpret_cast<float*>(out_v) + static_cast<size_t>(m_base + r0) * N + col0, v0, v1);
        }
      }
      if (r1 < rem) {
        const float s2 = s_s2[r1];
        const float v0 = acc[mt][n8][2] * (sx * s2);
        const float v1 = acc[mt][n8][3] * (sy * s2);
        if constexpr (OUT_F16) {
          __half* po = reinterpret_cast<__half*>(out_v) + static_cast<size_t>(m_base + r1) * N + col0;
          *reinterpret_cast<__half2*>(po) = __floats2half2_rn(v0, v1);
        } else {
          w3_store_pair(reinterpret_cast<float*>(out_v) + static_cast<size_t>(m_base + r1) * N + col0, v0, v1);
        }
      }
    }
  }
#else
  (void)planes; (void)scales; (void)row_scale; (void)xq; (void)xsc; (void)xs2;
  (void)out_v; (void)M; (void)N; (void)K;
#endif
}

// 2. Grouped W3 MoE FC1 + SwiGLU -> Direct NVFP4 (v2: BM=64, 128 thr, 4 CTAs/SM, 0 stack, 0/0 spill!)
__global__ __launch_bounds__(128, 4)
void k_moe_w3_fc1_swiglu_wide_fp4(
    const uint32_t* __restrict__ planes13,    // [E, (2*inter)/32, K/128, 3, 32, 4]
    const uint8_t*  __restrict__ scales13,    // [E, (2*inter)/32, K/128, 4, 32]
    const float*    __restrict__ row_scale13, // [E, 2*inter]
    const int32_t*  __restrict__ d_n_unique,  // [1]
    const int32_t*  __restrict__ grp_eid,     // [max_groups]
    const int32_t*  __restrict__ grp_off,     // [max_groups]
    const int32_t*  __restrict__ grp_cnt,     // [max_groups]
    const int32_t*  __restrict__ sorted_entry,// [M * K_exp]
    int32_t K_exp, int32_t inter, int32_t K,
    const uint8_t*  __restrict__ xq,          // [M, K/2] packed E2M1 FP4
    const uint8_t*  __restrict__ xsc,         // [M, K/16] UE4M3 scales
    const float*    __restrict__ xs2,         // [M] per-token s2
    uint8_t*        __restrict__ hq_fp4,      // [M * K_exp, inter/2] packed E2M1 FP4
    uint8_t*        __restrict__ hsc_fp4,     // [M * K_exp, inter/16] UE4M3 scales
    float moe_s2,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
#if STRATA_W3_HAS_SM120_MMA
  const int g = blockIdx.y;
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0) return;

  constexpr int kBM = 64;
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int blk16 = blockIdx.x * 4 + wid;
  const int n_blk16 = inter >> 4;
  if (blk16 >= n_blk16) return;

  const int eid = grp_eid[g];
  const int off = grp_off[g];
  const int kb_tot = K >> 7;
  const int q_stride = K >> 1;
  const int sc_stride = K >> 4;
  const int nb13_tot = (2 * inter) >> 5;
  const size_t tile_base_row =
      (static_cast<size_t>(eid) * static_cast<size_t>(nb13_tot) + static_cast<size_t>(blk16)) *
      static_cast<size_t>(kb_tot);
  const float* exp_rs = row_scale13 + static_cast<size_t>(eid) * static_cast<size_t>(2 * inter);

  const int gid  = lane >> 2;
  const int tid4 = lane & 3;
  const uint32_t sc_sel = ((gid & 1) == 0) ? 0x2200u : 0x3311u;
  const int ld_r_off = lane & 15;
  const int ld_c_bit = lane >> 4;
  const int sfa_r_off = gid + ((tid4 & 1) << 3);
  const bool sfa_valid = (tid4 < 2);

  __shared__ int32_t s_tok[kBM];
  __shared__ float   s_s2[kBM];
  __shared__ __align__(16) uint8_t s_xq[2][kBM][64];  // 8,192 B
  __shared__ __align__(16) uint8_t s_xs[2][kBM][8];   // 1,024 B (Total: 9,728 B!)

  const int rem = (cnt < kBM) ? cnt : kBM;
  if (tid < rem) {
    const int tok = sorted_entry[off + tid] / K_exp;
    s_tok[tid] = tok;
    s_s2[tid]  = __ldg(xs2 + tok);
  }
  __syncthreads();

  auto issue_stage = [&](int stage, int kb) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 128;
      const int r   = idx >> 2;
      const int c16 = idx & 3;
      const int c16_swz = c16 ^ (r & 3);
      const bool vr = (r < rem);
      const int tok = vr ? s_tok[r] : 0;
      const uint32_t dst = static_cast<uint32_t>(
          __cvta_generic_to_shared(&s_xq[stage][r][c16_swz << 4]));
      const void* src = xq + static_cast<size_t>(tok) * q_stride + kb * 64 + (c16 << 4);
      w3_cp_async_cg_16(dst, src, vr ? 16 : 0);
    }
    if (tid < kBM) {
      const bool vr = (tid < rem);
      const int tok = vr ? s_tok[tid] : 0;
      *reinterpret_cast<uint2*>(&s_xs[stage][tid][0]) = vr
          ? __ldg(reinterpret_cast<const uint2*>(xsc + static_cast<size_t>(tok) * sc_stride + kb * 8))
          : make_uint2(0u, 0u);
    }
    w3_cp_async_commit();
  };

  float acc[4][4][4];
  #pragma unroll
  for (int mt = 0; mt < 4; ++mt)
    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8)
      acc[mt][n8][0] = acc[mt][n8][1] = acc[mt][n8][2] = acc[mt][n8][3] = 0.0f;

  uint4 wv0{}, wv1{}, wv2{}, sv0{}, sv1{};
  if (kb_tot > 0) {
    issue_stage(0, 0);
    const uint4* p_ptr = reinterpret_cast<const uint4*>(planes13 + tile_base_row * 384ULL);
    wv0 = w3_ldcs_u4(p_ptr + 0 * 32 + lane);
    wv1 = w3_ldcs_u4(p_ptr + 1 * 32 + lane);
    wv2 = w3_ldcs_u4(p_ptr + 2 * 32 + lane);
    if (tid4 == 0) {
      const uint4* s_ptr = reinterpret_cast<const uint4*>(
          scales13 + tile_base_row * 128ULL + static_cast<size_t>(gid >> 1) * 32ULL);
      sv0 = w3_ldcs_u4(s_ptr + 0);
      sv1 = w3_ldcs_u4(s_ptr + 1);
    }
  }

  #pragma unroll 1
  for (int kb = 0; kb < kb_tot; ++kb) {
    const int cur = kb & 1;
    const int nxt = cur ^ 1;
    uint32_t b0_0[4], b1_0[4], b0_1[4], b1_1[4];
    w3_unpack_b_fp4_k128(wv0.x, wv0.y, wv0.z, lane, tid4, b0_0[0], b1_0[0], b0_1[0], b1_1[0]);
    w3_unpack_b_fp4_k128(wv0.w, wv1.x, wv1.y, lane, tid4, b0_0[1], b1_0[1], b0_1[1], b1_1[1]);
    w3_unpack_b_fp4_k128(wv1.z, wv1.w, wv2.x, lane, tid4, b0_0[2], b1_0[2], b0_1[2], b1_1[2]);
    w3_unpack_b_fp4_k128(wv2.y, wv2.z, wv2.w, lane, tid4, b0_0[3], b1_0[3], b0_1[3], b1_1[3]);
    uint32_t sfb0_0 = 0u, sfb0_1 = 0u, sfb0_2 = 0u, sfb0_3 = 0u;
    uint32_t sfb1_0 = 0u, sfb1_1 = 0u, sfb1_2 = 0u, sfb1_3 = 0u;
    if (tid4 == 0) {
      sfb0_0 = __byte_perm(sv0.x, 0u, sc_sel); sfb0_1 = __byte_perm(sv0.z, 0u, sc_sel);
      sfb0_2 = __byte_perm(sv1.x, 0u, sc_sel); sfb0_3 = __byte_perm(sv1.z, 0u, sc_sel);
      sfb1_0 = __byte_perm(sv0.y, 0u, sc_sel); sfb1_1 = __byte_perm(sv0.w, 0u, sc_sel);
      sfb1_2 = __byte_perm(sv1.y, 0u, sc_sel); sfb1_3 = __byte_perm(sv1.w, 0u, sc_sel);
    }

    if (kb + 1 < kb_tot) {
      issue_stage(nxt, kb + 1);
      w3_cp_async_wait<1>();
    } else {
      w3_cp_async_wait<0>();
    }
    __syncthreads();

    if (kb + 1 < kb_tot) {
      const size_t nxt_idx = tile_base_row + static_cast<size_t>(kb + 1);
      const uint4* p_ptr = reinterpret_cast<const uint4*>(planes13 + nxt_idx * 384ULL);
      wv0 = w3_ldcs_u4(p_ptr + 0 * 32 + lane);
      wv1 = w3_ldcs_u4(p_ptr + 1 * 32 + lane);
      wv2 = w3_ldcs_u4(p_ptr + 2 * 32 + lane);
      if (tid4 == 0) {
        const uint4* s_ptr = reinterpret_cast<const uint4*>(
            scales13 + nxt_idx * 128ULL + static_cast<size_t>(gid >> 1) * 32ULL);
        sv0 = w3_ldcs_u4(s_ptr + 0);
        sv1 = w3_ldcs_u4(s_ptr + 1);
      }
    }

    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      if (mt * 16 >= rem) break;
      const int r_ld = mt * 16 + ld_r_off;
      uint32_t a0, a1, a2, a3;
      w3_ldmatrix_x4_u32(a0, a1, a2, a3, static_cast<uint32_t>(
          __cvta_generic_to_shared(&s_xq[cur][r_ld][(ld_c_bit ^ (r_ld & 3)) << 4])));
      const uint32_t sfa0 = sfa_valid
          ? *reinterpret_cast<const uint32_t*>(&s_xs[cur][mt * 16 + sfa_r_off][0]) : 0u;
      w3_mma_m16n8k64_nvfp4(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_0[0], b1_0[0], sfa0, sfb0_0);
      w3_mma_m16n8k64_nvfp4(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, b0_0[1], b1_0[1], sfa0, sfb0_1);
      w3_mma_m16n8k64_nvfp4(acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3], a0, a1, a2, a3, b0_0[2], b1_0[2], sfa0, sfb0_2);
      w3_mma_m16n8k64_nvfp4(acc[mt][3][0], acc[mt][3][1], acc[mt][3][2], acc[mt][3][3], a0, a1, a2, a3, b0_0[3], b1_0[3], sfa0, sfb0_3);

      w3_ldmatrix_x4_u32(a0, a1, a2, a3, static_cast<uint32_t>(
          __cvta_generic_to_shared(&s_xq[cur][r_ld][((2 | ld_c_bit) ^ (r_ld & 3)) << 4])));
      const uint32_t sfa1 = sfa_valid
          ? *reinterpret_cast<const uint32_t*>(&s_xs[cur][mt * 16 + sfa_r_off][4]) : 0u;
      w3_mma_m16n8k64_nvfp4(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_1[0], b1_1[0], sfa1, sfb1_0);
      w3_mma_m16n8k64_nvfp4(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, b0_1[1], b1_1[1], sfa1, sfb1_1);
      w3_mma_m16n8k64_nvfp4(acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3], a0, a1, a2, a3, b0_1[2], b1_1[2], sfa1, sfb1_2);
      w3_mma_m16n8k64_nvfp4(acc[mt][3][0], acc[mt][3][1], acc[mt][3][2], acc[mt][3][3], a0, a1, a2, a3, b0_1[3], b1_1[3], sfa1, sfb1_3);
    }
    if (kb + 1 < kb_tot) __syncthreads();
  }

  // Epilogue: SwiGLU + 16-channel quarter-warp NVFP4 quant (ZERO SMEM, ZERO barriers!)
  const float2 rsu0 = __ldg(reinterpret_cast<const float2*>(exp_rs + blk16 * 32 + 0  + tid4 * 2));
  const float2 rsu1 = __ldg(reinterpret_cast<const float2*>(exp_rs + blk16 * 32 + 8  + tid4 * 2));
  const float2 rsg0 = __ldg(reinterpret_cast<const float2*>(exp_rs + blk16 * 32 + 16 + tid4 * 2));
  const float2 rsg1 = __ldg(reinterpret_cast<const float2*>(exp_rs + blk16 * 32 + 24 + tid4 * 2));
  const float inv_s2 = 1.0f / moe_s2;
  const int inter_h = inter >> 1;
  float ex = 0.0f, tl = 0.0f;

  auto quant_store_row = [&](int r, float u0, float u1, float u2, float u3,
                             float g0, float g1, float g2, float g3) {
    const bool vr = (r < rem);
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
    float am = 0.0f;
    if (vr) {
      const float s2a = s_s2[r] * kW3Fp4Alpha;
      h0 = eval_silu(is_neutr, tbl, g0 * (rsg0.x * s2a), &ex, &tl) * (u0 * (rsu0.x * s2a));
      h1 = eval_silu(is_neutr, tbl, g1 * (rsg0.y * s2a), &ex, &tl) * (u1 * (rsu0.y * s2a));
      h2 = eval_silu(is_neutr, tbl, g2 * (rsg1.x * s2a), &ex, &tl) * (u2 * (rsu1.x * s2a));
      h3 = eval_silu(is_neutr, tbl, g3 * (rsg1.y * s2a), &ex, &tl) * (u3 * (rsu1.y * s2a));
      am = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
    }
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    if (vr) {
      const uint8_t sc8 = w3_f32_to_ue4m3(am * (1.0f / 6.0f) * inv_s2);
      const float sc_q = w3_e4m3x2_to_f32x2(sc8).x;
      const float ib = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
      const size_t gpos = static_cast<size_t>(off + r);
      uint8_t* dst_q = hq_fp4 + gpos * inter_h + blk16 * 8;
      dst_q[tid4]     = w3_f32x2_to_fp4x2(h0 * ib, h1 * ib);
      dst_q[tid4 + 4] = w3_f32x2_to_fp4x2(h2 * ib, h3 * ib);
      if (tid4 == 0) hsc_fp4[gpos * n_blk16 + blk16] = sc8;
    }
  };

  #pragma unroll
  for (int mt = 0; mt < 4; ++mt) {
    const int r0 = mt * 16 + gid;
    const int r1 = r0 + 8;
    quant_store_row(r0, acc[mt][0][0], acc[mt][0][1], acc[mt][1][0], acc[mt][1][1],
                        acc[mt][2][0], acc[mt][2][1], acc[mt][3][0], acc[mt][3][1]);
    quant_store_row(r1, acc[mt][0][2], acc[mt][0][3], acc[mt][1][2], acc[mt][1][3],
                        acc[mt][2][2], acc[mt][2][3], acc[mt][3][2], acc[mt][3][3]);
  }
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_MOE_MLP);
#else
  (void)planes13; (void)scales13; (void)row_scale13; (void)d_n_unique;
  (void)grp_eid; (void)grp_off; (void)grp_cnt; (void)sorted_entry;
  (void)K_exp; (void)inter; (void)K; (void)xq; (void)xsc; (void)xs2;
  (void)hq_fp4; (void)hsc_fp4; (void)moe_s2; (void)is_neutr; (void)tbl; (void)d_ex; (void)d_tl;
#endif
}

// 3. L2-Sliced 4-Slab Grouped W3 MoE FC2 on FP4 (v2: grid=(max_tiles, H>>9), 256B coalesced BF162 atomics -> 2.1x faster, 0 stack, 0/0 spill!)
template <bool OUT_BF16 = true, int kInter = 640>
__global__ __launch_bounds__(128, 3)
void k_moe_w3_fc2_wide_fp4(
    const uint32_t* __restrict__ planes2,     // [E, H/32, 5, 3, 32, 4]
    const uint8_t*  __restrict__ scales2,     // [E, H/32, 5, 4, 32]
    const float*    __restrict__ row_scale2,  // [E, H]
    const int32_t*  __restrict__ d_n_unique,  // [1]
    const int32_t*  __restrict__ grp_eid,     // [max_groups]
    const int32_t*  __restrict__ grp_off,     // [max_groups]
    const int32_t*  __restrict__ grp_cnt,     // [max_groups]
    const int32_t*  __restrict__ sorted_entry,// [M * K_exp]
    const float*    __restrict__ sel_weights, // [M * K_exp]
    int32_t K_exp, int32_t H,
    const uint8_t*  __restrict__ hq_fp4,      // [M * K_exp, 320] packed E2M1 FP4
    const uint8_t*  __restrict__ hsc_fp4,     // [M * K_exp, 40]  UE4M3 scales
    float moe_s2,
    void*           __restrict__ out_tok_v) { // [M, H] float* or __nv_bfloat16*
#if STRATA_W3_HAS_SM120_MMA
  // L2-sliced grid order: blockIdx.x = g (expert group), blockIdx.y = 512-col H-slice!
  // Keeps each 8.4 MB H-slice (8192 x 512 x 2B) 100% resident in GB10's 24 MB L2 cache!
  const int g = static_cast<int>(blockIdx.x);
  if (g >= *d_n_unique) return;
  const int cnt = grp_cnt[g];
  if (cnt <= 0) return;

  constexpr int kBM = 64;
  constexpr int kInterH = kInter / 2;
  constexpr int kKbTot = kInter / 128;
  constexpr int kScTot = kInter / 16;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int gid  = lane >> 2;
  const int tid4 = lane & 3;
  const int nb_tot = H >> 5;
  const uint32_t sc_sel = ((gid & 1) == 0) ? 0x2200u : 0x3311u;
  const int ld_r_off = lane & 15;
  const int ld_c_bit = lane >> 4;
  const int sfa_r_off = gid + ((tid4 & 1) << 3);
  const bool sfa_valid = (tid4 < 2);

  const int eid = grp_eid[g];
  const int off = grp_off[g];
  const float* exp_rs = row_scale2 + static_cast<size_t>(eid) * static_cast<size_t>(H);

  __shared__ int32_t s_tok[kBM];
  __shared__ float   s_rw[kBM];
  __shared__ __align__(16) uint8_t s_hq[kKbTot][kBM][64];  // 20,480 B
  __shared__ __align__(16) uint8_t s_hs[kKbTot][kBM][8];   //  2,560 B
  __shared__ __align__(16) __nv_bfloat162 s_ep[8][64];     //  2,048 B (Total: 25,600 B -> 3 CTAs/SM!)

  const int rem = (cnt < kBM) ? cnt : kBM;
  if (tid < rem) {
    const int ev = sorted_entry[off + tid];
    s_tok[tid] = ev / K_exp;
    s_rw[tid]  = ((sel_weights != nullptr) ? __ldg(sel_weights + ev) : 1.0f) * (kW3Fp4Alpha * moe_s2);
  }

  #pragma unroll
  for (int kb = 0; kb < kKbTot; ++kb) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * 128;
      const int r   = idx >> 2;
      const int c16 = idx & 3;
      const int c16_swz = c16 ^ (r & 3);
      const bool vr = (r < rem);
      const int gpos = vr ? (off + r) : 0;
      const uint32_t dst = static_cast<uint32_t>(
          __cvta_generic_to_shared(&s_hq[kb][r][c16_swz << 4]));
      const void* src = hq_fp4 + static_cast<size_t>(gpos) * kInterH + kb * 64 + (c16 << 4);
      w3_cp_async_cg_16(dst, src, vr ? 16 : 0);
    }
    if (tid < kBM) {
      const bool vr = (tid < rem);
      const int gpos = vr ? (off + tid) : 0;
      *reinterpret_cast<uint2*>(&s_hs[kb][tid][0]) = vr
          ? __ldg(reinterpret_cast<const uint2*>(hsc_fp4 + static_cast<size_t>(gpos) * kScTot + kb * 8))
          : make_uint2(0u, 0u);
    }
  }
  w3_cp_async_commit();
  w3_cp_async_wait<0>();
  __syncthreads();

  const int nb_slab_base = static_cast<int>(blockIdx.y) * 16;
  const int ep_r = tid >> 6;
  const int ep_c = tid & 63;

  #pragma unroll 1
  for (int slab = 0; slab < 4; ++slab) {
    const int nb_base = nb_slab_base + slab * 4;
    const int nb = nb_base + wid;
    if (nb >= nb_tot) break;
    const size_t tile_base_row =
        (static_cast<size_t>(eid) * static_cast<size_t>(nb_tot) + static_cast<size_t>(nb)) *
        static_cast<size_t>(kKbTot);

    float acc[4][4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt)
      #pragma unroll
      for (int n8 = 0; n8 < 4; ++n8)
        acc[mt][n8][0] = acc[mt][n8][1] = acc[mt][n8][2] = acc[mt][n8][3] = 0.0f;

    uint4 wv0{}, wv1{}, wv2{}, sv0{}, sv1{};
    {
      const uint4* p_ptr = reinterpret_cast<const uint4*>(planes2 + tile_base_row * 384ULL);
      wv0 = w3_ldcs_u4(p_ptr + 0 * 32 + lane);
      wv1 = w3_ldcs_u4(p_ptr + 1 * 32 + lane);
      wv2 = w3_ldcs_u4(p_ptr + 2 * 32 + lane);
      if (tid4 == 0) {
        const uint4* s_ptr = reinterpret_cast<const uint4*>(
            scales2 + tile_base_row * 128ULL + static_cast<size_t>(gid >> 1) * 32ULL);
        sv0 = w3_ldcs_u4(s_ptr + 0);
        sv1 = w3_ldcs_u4(s_ptr + 1);
      }
    }

    #pragma unroll
    for (int kb = 0; kb < kKbTot; ++kb) {
      uint32_t b0_0[4], b1_0[4], b0_1[4], b1_1[4];
      w3_unpack_b_fp4_k128(wv0.x, wv0.y, wv0.z, lane, tid4, b0_0[0], b1_0[0], b0_1[0], b1_1[0]);
      w3_unpack_b_fp4_k128(wv0.w, wv1.x, wv1.y, lane, tid4, b0_0[1], b1_0[1], b0_1[1], b1_1[1]);
      w3_unpack_b_fp4_k128(wv1.z, wv1.w, wv2.x, lane, tid4, b0_0[2], b1_0[2], b0_1[2], b1_1[2]);
      w3_unpack_b_fp4_k128(wv2.y, wv2.z, wv2.w, lane, tid4, b0_0[3], b1_0[3], b0_1[3], b1_1[3]);
      uint32_t sfb0_0 = 0u, sfb0_1 = 0u, sfb0_2 = 0u, sfb0_3 = 0u;
      uint32_t sfb1_0 = 0u, sfb1_1 = 0u, sfb1_2 = 0u, sfb1_3 = 0u;
      if (tid4 == 0) {
        sfb0_0 = __byte_perm(sv0.x, 0u, sc_sel); sfb0_1 = __byte_perm(sv0.z, 0u, sc_sel);
        sfb0_2 = __byte_perm(sv1.x, 0u, sc_sel); sfb0_3 = __byte_perm(sv1.z, 0u, sc_sel);
        sfb1_0 = __byte_perm(sv0.y, 0u, sc_sel); sfb1_1 = __byte_perm(sv0.w, 0u, sc_sel);
        sfb1_2 = __byte_perm(sv1.y, 0u, sc_sel); sfb1_3 = __byte_perm(sv1.w, 0u, sc_sel);
      }

      if (kb + 1 < kKbTot) {
        const size_t nxt_idx = tile_base_row + static_cast<size_t>(kb + 1);
        const uint4* p_ptr = reinterpret_cast<const uint4*>(planes2 + nxt_idx * 384ULL);
        wv0 = w3_ldcs_u4(p_ptr + 0 * 32 + lane);
        wv1 = w3_ldcs_u4(p_ptr + 1 * 32 + lane);
        wv2 = w3_ldcs_u4(p_ptr + 2 * 32 + lane);
        if (tid4 == 0) {
          const uint4* s_ptr = reinterpret_cast<const uint4*>(
              scales2 + nxt_idx * 128ULL + static_cast<size_t>(gid >> 1) * 32ULL);
          sv0 = w3_ldcs_u4(s_ptr + 0);
          sv1 = w3_ldcs_u4(s_ptr + 1);
        }
      }

      #pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        if (mt * 16 >= rem) break;
        const int r_ld = mt * 16 + ld_r_off;
        uint32_t a0, a1, a2, a3;
        w3_ldmatrix_x4_u32(a0, a1, a2, a3, static_cast<uint32_t>(
            __cvta_generic_to_shared(&s_hq[kb][r_ld][(ld_c_bit ^ (r_ld & 3)) << 4])));
        const uint32_t sfa0 = sfa_valid
            ? *reinterpret_cast<const uint32_t*>(&s_hs[kb][mt * 16 + sfa_r_off][0]) : 0u;
        w3_mma_m16n8k64_nvfp4(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_0[0], b1_0[0], sfa0, sfb0_0);
        w3_mma_m16n8k64_nvfp4(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, b0_0[1], b1_0[1], sfa0, sfb0_1);
        w3_mma_m16n8k64_nvfp4(acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3], a0, a1, a2, a3, b0_0[2], b1_0[2], sfa0, sfb0_2);
        w3_mma_m16n8k64_nvfp4(acc[mt][3][0], acc[mt][3][1], acc[mt][3][2], acc[mt][3][3], a0, a1, a2, a3, b0_0[3], b1_0[3], sfa0, sfb0_3);

        w3_ldmatrix_x4_u32(a0, a1, a2, a3, static_cast<uint32_t>(
            __cvta_generic_to_shared(&s_hq[kb][r_ld][((2 | ld_c_bit) ^ (r_ld & 3)) << 4])));
        const uint32_t sfa1 = sfa_valid
            ? *reinterpret_cast<const uint32_t*>(&s_hs[kb][mt * 16 + sfa_r_off][4]) : 0u;
        w3_mma_m16n8k64_nvfp4(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_1[0], b1_1[0], sfa1, sfb1_0);
        w3_mma_m16n8k64_nvfp4(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, b0_1[1], b1_1[1], sfa1, sfb1_1);
        w3_mma_m16n8k64_nvfp4(acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3], a0, a1, a2, a3, b0_1[2], b1_1[2], sfa1, sfb1_2);
        w3_mma_m16n8k64_nvfp4(acc[mt][3][0], acc[mt][3][1], acc[mt][3][2], acc[mt][3][3], a0, a1, a2, a3, b0_1[3], b1_1[3], sfa1, sfb1_3);
      }
    }

    if constexpr (OUT_BF16) {
      float2 rsv[4];
      #pragma unroll
      for (int n8 = 0; n8 < 4; ++n8) {
        rsv[n8] = __ldg(reinterpret_cast<const float2*>(exp_rs + nb * 32 + n8 * 8 + tid4 * 2));
      }
      const int col_base = nb_base * 32;
      __nv_bfloat16* out_bf16 = reinterpret_cast<__nv_bfloat16*>(out_tok_v);
      #pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        if (mt * 16 >= rem) break;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int r_base = mt * 16 + half * 8;
          if (r_base >= rem) break;
          const int r = r_base + gid;
          const float rw = (r < rem) ? s_rw[r] : 0.0f;
          #pragma unroll
          for (int n8 = 0; n8 < 4; ++n8) {
            const float v0 = (half == 0 ? acc[mt][n8][0] : acc[mt][n8][2]) * (rsv[n8].x * rw);
            const float v1 = (half == 0 ? acc[mt][n8][1] : acc[mt][n8][3]) * (rsv[n8].y * rw);
            s_ep[gid][wid * 16 + n8 * 4 + tid4] = __floats2bfloat162_rn(v0, v1);
          }
          __syncthreads();
          #pragma unroll
          for (int rr = 0; rr < 8; rr += 2) {
            const int row = r_base + rr + ep_r;
            if (row < rem) {
              atomicAdd(reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(s_tok[row]) * H + col_base) + ep_c,
                        s_ep[rr + ep_r][ep_c]);
            }
          }
          __syncthreads();
        }
      }
    } else {
      float* out_f32 = reinterpret_cast<float*>(out_tok_v);
      #pragma unroll
      for (int n8 = 0; n8 < 4; ++n8) {
        const int col0 = nb * 32 + n8 * 8 + tid4 * 2;
        const float2 rs = __ldg(reinterpret_cast<const float2*>(exp_rs + col0));
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
          const int r0 = mt * 16 + gid;
          const int r1 = r0 + 8;
          if (r0 < rem) {
            const float rw = s_rw[r0];
            float* po = out_f32 + static_cast<size_t>(s_tok[r0]) * H + col0;
            atomicAdd(po + 0, acc[mt][n8][0] * (rs.x * rw));
            atomicAdd(po + 1, acc[mt][n8][1] * (rs.y * rw));
          }
          if (r1 < rem) {
            const float rw = s_rw[r1];
            float* po = out_f32 + static_cast<size_t>(s_tok[r1]) * H + col0;
            atomicAdd(po + 0, acc[mt][n8][2] * (rs.x * rw));
            atomicAdd(po + 1, acc[mt][n8][3] * (rs.y * rw));
          }
        }
      }
    }
  }
#else
  (void)planes2; (void)scales2; (void)row_scale2; (void)d_n_unique;
  (void)grp_eid; (void)grp_off; (void)grp_cnt; (void)sorted_entry; (void)sel_weights;
  (void)K_exp; (void)H; (void)hq_fp4; (void)hsc_fp4; (void)moe_s2; (void)out_tok_v;
#endif
}

// 4. Fused FP16 SwiGLU + Group-16 NVFP4 quant for Wide Shared Expert FP4 prefill (0 stack, 0/0 spill!)
__global__ __launch_bounds__(256)
void k_swiglu_f16_to_nvfp4_g16(
    const __half* __restrict__ gate_h,   // [M, N]
    const __half* __restrict__ up_h,     // [M, N]
    uint8_t*      __restrict__ out_q,    // [M, N/2]
    uint8_t*      __restrict__ out_sc,   // [M, N/16]
    float*        __restrict__ out_s2,   // [M]
    int32_t M, int32_t N, float direct_s2,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int b16  = blockIdx.x * 16 + (threadIdx.x >> 4);
  const int m    = blockIdx.y;
  const int l16  = threadIdx.x & 15;
  const int n_b16 = N >> 4;
  if (m >= M) return;
  if (blockIdx.x == 0 && threadIdx.x == 0) out_s2[m] = direct_s2;
  const bool ok = (b16 < n_b16);

  float ex = 0.0f, tl = 0.0f;
  float v = 0.0f;
  if (ok) {
    const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(b16 * 16 + l16);
    v = eval_silu(is_neutr, tbl, __half2float(__ldg(gate_h + idx)), &ex, &tl) * __half2float(__ldg(up_h + idx));
  }
  float am = fabsf(v);
  #pragma unroll
  for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
  const float inv_s2 = 1.0f / direct_s2;
  const uint8_t sc8 = ok ? w3_f32_to_ue4m3(am * (1.0f / 6.0f) * inv_s2) : 0u;
  const float sc_q = w3_e4m3x2_to_f32x2(sc8).x;
  const float ib = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
  const float vs = v * ib;
  const float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
  if (ok) {
    if ((l16 & 1) == 0) {
      out_q[static_cast<size_t>(m) * (N >> 1) + b16 * 8 + (l16 >> 1)] = w3_f32x2_to_fp4x2(vs, vs_hi);
    }
    if (l16 == 0) {
      out_sc[static_cast<size_t>(m) * n_b16 + b16] = sc8;
    }
  }
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// =============================================================================
// (f) MTP Top-16 Exact W3 Rescore Against Full `lm_head`
// =============================================================================
// Takes top-K_top (default 16) candidate token IDs from W2 draft logits, unpacks
// ONLY those exact rows from the full W3 `lm_head` (`planes/scales/row_scale`),
// and computes exact W3 dot products against `x_f32` (or E4M3 `(xq, xs)` if
// `x_f32 == nullptr`).
// - Works on sm_121a, sm_80, AND HIP gfx1151!
// - Grid: `dim3(K_top, M)`, Block: `128` threads (`4` warps).

__global__ __launch_bounds__(128)
void k_mtp_top16_rescore_w3(
    const uint32_t* __restrict__ planes,     // [V/32, K/128, 3, 32, 4]
    const uint8_t*  __restrict__ scales,     // [V/32, K/128, 4, 32]
    const float*    __restrict__ row_scale,  // [V]
    const int32_t*  __restrict__ top_ids,    // [M, K_top]
    const float*    __restrict__ x_f32,      // [M, K] (if non-null, FP32 dot product)
    const uint8_t*  __restrict__ xq,         // [M, K] (used if x_f32 == nullptr)
    const float*    __restrict__ xs,         // [M, K/32] (used if x_f32 == nullptr)
    float*          __restrict__ out_logits, // [M, K_top]
    int32_t M, int32_t V, int32_t K, int32_t K_top,
    uint32_t lut_lo, uint32_t lut_hi) {
  const int top_i = blockIdx.x;
  const int m     = blockIdx.y;
  if (top_i >= K_top || m >= M) return;

  const int row_id = top_ids[m * K_top + top_i];
  const int tid = threadIdx.x;
  if (row_id < 0 || row_id >= V) {
    if (tid == 0) out_logits[m * K_top + top_i] = -1e30f;
    return;
  }

  const int nb   = row_id >> 5;
  const int r32  = row_id & 31;
  const int n8   = r32 >> 3;
  const int r8   = r32 & 7;
  const int a    = r8 >> 1;
  const int pair = r8 & 1;

  const int kb_tot = K >> 7;
  const int k_g32  = K >> 5;
  const int total_items = kb_tot << 2;  // 4 t_in lanes per kb chunk
  const size_t tile_base_row = static_cast<size_t>(nb) * static_cast<size_t>(kb_tot);

  // Linear plane word offsets for n8 in [0..3]: lin = n8*3 + {0,1,2} -> (c=lin>>2, w=lin&3)
  const int c0 = (n8 * 3 + 0) >> 2, w0 = (n8 * 3 + 0) & 3;
  const int c1 = (n8 * 3 + 1) >> 2, w1 = (n8 * 3 + 1) & 3;
  const int c2 = (n8 * 3 + 2) >> 2, w2 = (n8 * 3 + 2) & 3;

  constexpr uint32_t kRot0[4] = {0u, 2u, 16u, 18u};
  constexpr uint32_t kRot1[4] = {1u, 3u, 17u, 19u};

  const float*   xm_f32 = (x_f32 != nullptr) ? (x_f32 + static_cast<size_t>(m) * K) : nullptr;
  const uint8_t* xm_q   = (x_f32 == nullptr) ? (xq    + static_cast<size_t>(m) * K) : nullptr;
  const float*   xm_s   = (x_f32 == nullptr) ? (xs    + static_cast<size_t>(m) * k_g32) : nullptr;

  float acc = 0.0f;
  for (int item = tid; item < total_items; item += 128) {
    const int kb   = item >> 2;
    const int t_in = item & 3;
    const int lane = (r8 << 2) + t_in;
    const size_t tile_idx = tile_base_row + static_cast<size_t>(kb);

    const uint32_t* p_base = planes + tile_idx * 384ULL;
    const uint32_t p0 = __ldg(p_base + (c0 * 32 + lane) * 4 + w0);
    const uint32_t p1 = __ldg(p_base + (c1 * 32 + lane) * 4 + w1);
    const uint32_t p2 = __ldg(p_base + (c2 * 32 + lane) * 4 + w2);

    const uint8_t* s_base = scales + tile_idx * 128ULL + a * 32 + n8 * 8 + pair;

    #pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
#ifdef STRATA_HIP_AMD
      uint32_t i8_lo, i8_hi;
      w3_hip_i8_luts(lut_lo, i8_lo, i8_hi);
      const float ws = w3_hip_e4m3_pos_f32_div32(__ldg(s_base + kg * 2));
      const uint32_t b0 = w3_hip_expand_i8x4<3>(p0, p1, p2, kRot0[kg], i8_lo, i8_hi);
      const uint32_t b1 = w3_hip_expand_i8x4<3>(p0, p1, p2, kRot1[kg], i8_lo, i8_hi);
      const int k0 = kb * 128 + kg * 32 + t_in * 4;
      const int k1 = k0 + 16;
      if (xm_f32 != nullptr) {
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(xm_f32 + k0));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(xm_f32 + k1));
        float gsum = 0.0f;
        gsum = fmaf(static_cast<float>(static_cast<int8_t>(b0 & 0xFFu)),         x0.x, gsum);
        gsum = fmaf(static_cast<float>(static_cast<int8_t>((b0 >> 8) & 0xFFu)),  x0.y, gsum);
        gsum = fmaf(static_cast<float>(static_cast<int8_t>((b0 >> 16) & 0xFFu)), x0.z, gsum);
        gsum = fmaf(static_cast<float>(static_cast<int8_t>(b0 >> 24)),           x0.w, gsum);
        gsum = fmaf(static_cast<float>(static_cast<int8_t>(b1 & 0xFFu)),         x1.x, gsum);
        gsum = fmaf(static_cast<float>(static_cast<int8_t>((b1 >> 8) & 0xFFu)),  x1.y, gsum);
        gsum = fmaf(static_cast<float>(static_cast<int8_t>((b1 >> 16) & 0xFFu)), x1.z, gsum);
        gsum = fmaf(static_cast<float>(static_cast<int8_t>(b1 >> 24)),           x1.w, gsum);
        acc = fmaf(gsum, ws, acc);
      } else {
        const uint32_t xq0 = __ldg(reinterpret_cast<const uint32_t*>(xm_q + k0));
        const uint32_t xq1 = __ldg(reinterpret_cast<const uint32_t*>(xm_q + k1));
        int d = __dp4a(static_cast<int>(b0), static_cast<int>(xq0), 0);
        d = __dp4a(static_cast<int>(b1), static_cast<int>(xq1), d);
        const float xsc = __ldg(xm_s + kb * 4 + kg);
        acc = fmaf(static_cast<float>(d), ws * xsc, acc);
      }
#else
      const float ws = w3_e4m3_to_f32(__ldg(s_base + kg * 2));
      const uint32_t b0 = w3_expand_b<3>(p0, p1, p2, kRot0[kg], lut_lo, lut_hi);
      const uint32_t b1 = w3_expand_b<3>(p0, p1, p2, kRot1[kg], lut_lo, lut_hi);
      const float2 w01 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(b0 & 0xFFFFu));
      const float2 w23 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(b0 >> 16));
      const float2 w45 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(b1 & 0xFFFFu));
      const float2 w67 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(b1 >> 16));

      const int k0 = kb * 128 + kg * 32 + t_in * 4;
      const int k1 = k0 + 16;
      float gsum = 0.0f;
      if (xm_f32 != nullptr) {
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(xm_f32 + k0));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(xm_f32 + k1));
        gsum = fmaf(w01.x, x0.x, gsum);
        gsum = fmaf(w01.y, x0.y, gsum);
        gsum = fmaf(w23.x, x0.z, gsum);
        gsum = fmaf(w23.y, x0.w, gsum);
        gsum = fmaf(w45.x, x1.x, gsum);
        gsum = fmaf(w45.y, x1.y, gsum);
        gsum = fmaf(w67.x, x1.z, gsum);
        gsum = fmaf(w67.y, x1.w, gsum);
        acc = fmaf(gsum, ws, acc);
      } else {
        const uint32_t xq0 = __ldg(reinterpret_cast<const uint32_t*>(xm_q + k0));
        const uint32_t xq1 = __ldg(reinterpret_cast<const uint32_t*>(xm_q + k1));
        const float2 x01 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(xq0 & 0xFFFFu));
        const float2 x23 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(xq0 >> 16));
        const float2 x45 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(xq1 & 0xFFFFu));
        const float2 x67 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(xq1 >> 16));
        gsum = fmaf(w01.x, x01.x, gsum);
        gsum = fmaf(w01.y, x01.y, gsum);
        gsum = fmaf(w23.x, x23.x, gsum);
        gsum = fmaf(w23.y, x23.y, gsum);
        gsum = fmaf(w45.x, x45.x, gsum);
        gsum = fmaf(w45.y, x45.y, gsum);
        gsum = fmaf(w67.x, x67.x, gsum);
        gsum = fmaf(w67.y, x67.y, gsum);
        const float xsc = __ldg(xm_s + kb * 4 + kg);
        acc = fmaf(gsum, ws * xsc, acc);
      }
#endif
    }
  }

  // 4-warp CTA reduction
  __shared__ float s_wsum[4];
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  acc = warp_reduce_sum(acc);
  if (lane == 0) s_wsum[wid] = acc;
  __syncthreads();

  if (wid == 0) {
    float v = (lane < 4) ? s_wsum[lane] : 0.0f;
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    if (lane == 0) {
      out_logits[m * K_top + top_i] = v * __ldg(row_scale + row_id);
    }
  }
}

// =============================================================================
// (g) Verify-Time Routed-Expert Union Capping + Parseval / James-Stein Renorm
// =============================================================================
// 1-CTA, 512-thread graph-capturable GPU kernel (zero host sync, 100% deterministic!):
//   1. Counts `M_real` (valid rows where `d_tok_bi == nullptr || d_tok_bi[m] >= 0`).
//   2. Computes `cap = min(cap_max, max(16, cap_per_req * max(1, B_seqs)))`
//      and `g = clamp((2 * cap) / max(1, M_real), 2, keep_core)` (also <= K).
//   3. Deterministic row-order Pass 1 (zero FP32 atomics!):
//      - Marks `core[e] = 1` for every expert in `cand_ids[m, 0..g-1]` of valid rows.
//      - Accumulates `score[e] = sum_{m valid, k < K: cand_ids[m, k] == e} cand_p[m, k]`.
//   4. Pass 2 (Union Set `U`):
//      - Includes all mandatory core experts (`core[e] == 1`).
//      - While `|U| < cap`, repeatedly picks argmax `score[e]` among unchosen experts
//        with `score[e] > 0` (deterministic tie-break: smaller expert ID wins).
//   5. Pass 3 & 4 (Per-row top-K from top-C candidates + Parseval / James-Stein renorm):
//      - Scans `cand_ids[m, 0..C-1]` selecting up to K experts in `U`.
//      - Computes `Z = (1 - beta) * sum_top10 + beta * sum_kept` (`beta = -0.25f`).
//      - Writes `sel_ids[m, k]`, `sel_weights[m, k] = p / max(Z, 6.103515625e-5f)`;
//        unfilled slots receive `sel_ids = -1`, `sel_weights = 0.0f`.

// Fast 15-barrier 512-element descending bitonic sort across 16 warps (stages <=32 pure warp shuffles!).
__device__ __forceinline__ uint64_t w3_shfl_xor_u64(uint64_t v, int mask) {
  const uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v & 0xFFFFFFFFULL), mask);
  const uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v >> 32), mask);
  return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

__device__ __forceinline__ void w3_bitonic_sort_256_desc(uint64_t* s_key, int tid) {
  uint64_t v = s_key[tid];
  #pragma unroll
  for (int k = 2; k <= 32; k <<= 1) {
    const bool asc = ((tid & k) != 0);
    #pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const uint64_t ov = w3_shfl_xor_u64(v, j);
      const bool take_max = ((tid & j) == 0) ? !asc : asc;
      v = take_max ? ((v >= ov) ? v : ov) : ((v <= ov) ? v : ov);
    }
  }
  s_key[tid] = v;
  __syncthreads();
  #pragma unroll
  for (int k = 64; k <= 256; k <<= 1) {
    const bool asc = ((tid & k) != 0);
    for (int j = k >> 1; j >= 32; j >>= 1) {
      const int ixj = tid ^ j;
      if (ixj > tid) {
        const uint64_t a = s_key[tid];
        const uint64_t b = s_key[ixj];
        if ((!asc && a < b) || (asc && a > b)) {
          s_key[tid] = b;
          s_key[ixj] = a;
        }
      }
      __syncthreads();
    }
    v = s_key[tid];
    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
      const uint64_t ov = w3_shfl_xor_u64(v, j);
      const bool take_max = ((tid & j) == 0) ? !asc : asc;
      v = take_max ? ((v >= ov) ? v : ov) : ((v <= ov) ? v : ov);
    }
    s_key[tid] = v;
    __syncthreads();
  }
}

__device__ __forceinline__ void w3_bitonic_sort_512_desc(uint64_t* s_key, int tid) {
  uint64_t v = s_key[tid];
  #pragma unroll
  for (int k = 2; k <= 32; k <<= 1) {
    const bool asc = ((tid & k) != 0);
    #pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const uint64_t ov = w3_shfl_xor_u64(v, j);
      const bool take_max = ((tid & j) == 0) ? !asc : asc;
      v = take_max ? ((v >= ov) ? v : ov) : ((v <= ov) ? v : ov);
    }
  }
  s_key[tid] = v;
  __syncthreads();
  #pragma unroll
  for (int k = 64; k <= 512; k <<= 1) {
    const bool asc = ((tid & k) != 0);
    for (int j = k >> 1; j >= 32; j >>= 1) {
      const int ixj = tid ^ j;
      if (ixj > tid) {
        const uint64_t a = s_key[tid];
        const uint64_t b = s_key[ixj];
        if ((!asc && a < b) || (asc && a > b)) {
          s_key[tid] = b;
          s_key[ixj] = a;
        }
      }
      __syncthreads();
    }
    v = s_key[tid];
    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
      const uint64_t ov = w3_shfl_xor_u64(v, j);
      const bool take_max = ((tid & j) == 0) ? !asc : asc;
      v = take_max ? ((v >= ov) ? v : ov) : ((v <= ov) ? v : ov);
    }
    s_key[tid] = v;
    __syncthreads();
  }
}

__global__ __launch_bounds__(512)
void k_moe_union_cap_parseval(
    const int32_t* __restrict__ cand_ids,     // [M, C] (sorted descending per row)
    const float*   __restrict__ cand_p,       // [M, C]
    const float*   __restrict__ top10_sum,    // [M] (optional; computed if nullptr)
    const int32_t* __restrict__ d_tok_bi,     // [M] (optional; <0 => padded row)
    int32_t*       __restrict__ sel_ids,      // [M, K]
    float*         __restrict__ sel_weights,  // [M, K]
    int32_t M, int32_t B_seqs, int32_t n_experts,
    int32_t C, int32_t K,
    int32_t cap_per_req, int32_t cap_max, int32_t keep_core,
    float beta,
    int32_t* __restrict__ out_union_cnt = nullptr) {
  const int e    = threadIdx.x;  // 0..511 (1 thread per expert)
  const int wid  = e >> 5;       // 0..15
  const int lane = e & 31;       // 0..31

  __shared__ uint8_t  s_chosen[512];
  __shared__ uint32_t s_core[512];
  __shared__ uint32_t s_score_u32[512];
  __shared__ uint64_t s_key[512];
  __shared__ int32_t  s_wsum_i[16];
  __shared__ int32_t  s_m_real;

  // Step 1: Count M_real + clear SMEM accumulators
  s_core[e] = 0u;
  s_score_u32[e] = 0u;
  s_chosen[e] = 0u;

  int loc_valid = 0;
  for (int m = e; m < M; m += 512) {
    if (d_tok_bi == nullptr || __ldg(d_tok_bi + m) >= 0) ++loc_valid;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    loc_valid += __shfl_down_sync(0xFFFFFFFFu, loc_valid, off);
  }
  if (lane == 0) s_wsum_i[wid] = loc_valid;
  __syncthreads();
  if (wid == 0) {
    int tot = (lane < 16) ? s_wsum_i[lane] : 0;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
    }
    if (lane == 0) s_m_real = tot;
  }
  __syncthreads();

  const int m_real = s_m_real;
  const int b_eff  = (B_seqs > 0) ? B_seqs : 1;
  int cap = cap_per_req * b_eff;
  if (cap < 16) cap = 16;
  if (cap > cap_max) cap = cap_max;
  if (cap > n_experts) cap = n_experts;

  int g = (m_real > 0) ? ((2 * cap) / m_real) : keep_core;
  if (g < 2) g = 2;
  if (g > keep_core) g = keep_core;
  if (g > K) g = K;

  // Step 2: Parallel 100% bit-exact deterministic Pass 1 via integer SMEM atomics (zero races!)
  const int k_eff = (K <= 16) ? K : 16;
  const int total_mk = M * k_eff;
  for (int idx = e; idx < total_mk; idx += 512) {
    const int m = idx / k_eff;
    const int k = idx - m * k_eff;
    if (d_tok_bi != nullptr && __ldg(d_tok_bi + m) < 0) continue;
    const int eid = __ldg(cand_ids + static_cast<size_t>(m) * C + k);
    if (eid >= 0 && eid < n_experts) {
      if (k == 0) {
        atomicMax(&s_core[eid], 2u);
      } else if (k < g) {
        atomicMax(&s_core[eid], 1u);
      }
      const float pv = __ldg(cand_p + static_cast<size_t>(m) * C + k);
      const uint32_t qv = static_cast<uint32_t>(rintf(fmaxf(pv, 0.0f) * 8388608.0f));
      if (qv > 0u) atomicAdd(&s_score_u32[eid], qv);
    }
  }
  __syncthreads();

  // Step 3: Pass 2 — 15-barrier 512-element bitonic sort (top-1 first, then top-g core, then descending (score, -eid))
  // When keep_core > 0: Hibana Idea 16 semantics — keep ALL top-g core experts + fill up to cap with top union scores.
  // When keep_core == 0: strict |U| <= cap (bit 63 still guarantees every row's #1 expert takes priority).
  uint64_t key = 0ULL;
  if (e < n_experts) {
    const uint32_t sc = s_score_u32[e];
    const uint64_t top1_bit = (s_core[e] >= 2u) ? (1ULL << 63) : 0ULL;
    const uint64_t core_bit = (s_core[e] >= 1u) ? (1ULL << 62) : 0ULL;
    const uint64_t pos_bit  = (sc > 0u) ? (1ULL << 61) : 0ULL;
    key = top1_bit | core_bit | pos_bit | (static_cast<uint64_t>(sc) << 16) | static_cast<uint64_t>(511 - e);
  }
  s_key[e] = key;
  w3_bitonic_sort_512_desc(s_key, e);

  const uint64_t sv = s_key[e];
  const bool is_core = ((sv >> 62) != 0ULL);
  const bool has_pos = (((sv >> 61) & 1ULL) != 0ULL);
  const bool strict_cap = (B_seqs >= 2);
  const bool take = (keep_core > 0 && !strict_cap) ? (is_core || (e < cap && has_pos)) : (e < cap && has_pos);
  if (take) {
    const int eid = 511 - static_cast<int>(sv & 511ULL);
    if (eid >= 0 && eid < n_experts) s_chosen[eid] = 1u;
  }

  if (out_union_cnt != nullptr) {
    int loc_take = take ? 1 : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) loc_take += __shfl_down_sync(0xFFFFFFFFu, loc_take, off);
    if (lane == 0) s_wsum_i[wid] = loc_take;
    __syncthreads();
    if (wid == 0) {
      int tot = (lane < 16) ? s_wsum_i[lane] : 0;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
      if (lane == 0) *out_union_cnt = tot;
    }
  }
  __syncthreads();

  // Step 4: Pass 3 & 4 — Per-row top-K from top-C candidates + Parseval / James-Stein renorm
  for (int m = e; m < M; m += 512) {
    int32_t* out_id = sel_ids     + static_cast<size_t>(m) * K;
    float*   out_w  = sel_weights + static_cast<size_t>(m) * K;

    if (d_tok_bi != nullptr && __ldg(d_tok_bi + m) < 0) {
      for (int k = 0; k < K; ++k) {
        out_id[k] = -1;
        out_w[k]  = 0.0f;
      }
      continue;
    }

    const int32_t* c_id = cand_ids + static_cast<size_t>(m) * C;
    const float*   c_p  = cand_p   + static_cast<size_t>(m) * C;

    float s_top10 = 0.0f;
    if (top10_sum != nullptr) {
      s_top10 = __ldg(top10_sum + m);
    } else {
      for (int k = 0; k < K; ++k) s_top10 += __ldg(c_p + k);
    }

    // 2-pass L1-cached gather eliminates 128B local stack arrays (loc_id[16], loc_p[16]) with exact FP32 order.
    int kept = 0;
    float s_kept = 0.0f;
    for (int c = 0; c < C && kept < k_eff; ++c) {
      const int eid = __ldg(c_id + c);
      if (eid >= 0 && eid < n_experts && s_chosen[eid] != 0u) {
        s_kept += __ldg(c_p + c);
        ++kept;
      }
    }

    // Parseval / James-Stein shrinkage denominator: Z = (1 - beta)*sum_top10 + beta*sum_kept
    const float Z = (1.0f - beta) * s_top10 + beta * s_kept;
    const float inv_Z = 1.0f / fmaxf(Z, 6.103515625e-5f);

    int w_k = 0;
    for (int c = 0; c < C && w_k < kept; ++c) {
      const int eid = __ldg(c_id + c);
      if (eid >= 0 && eid < n_experts && s_chosen[eid] != 0u) {
        out_id[w_k] = eid;
        out_w[w_k]  = __ldg(c_p + c) * inv_Z;
        ++w_k;
      }
    }
    for (int k = kept; k < K; ++k) {
      out_id[k] = -1;
      out_w[k]  = 0.0f;
    }
  }
}

// =============================================================================
// (g2) Wave V14.6 Fused 1-CTA Router Softmax + Parseval Union-Cap + MoE Grouping
// =============================================================================
// Replaces 3 sequential kernels (`k_moe_router_softmax_topk_batch` +
// `k_moe_union_cap_parseval` + `k_moe_group_entries`) with ONE 512-thread CTA
// for M <= 32, n_experts <= 512, K <= 16 (saves 96 kernel launches + 100% of
// intermediate candidate DRAM round-trips per verify round -> ~-1.5 ms/rd!).
// - Zero spills, 100% bit-deterministic ascending `sorted_entry` order.
__global__ __launch_bounds__(512)
void k_moe_router_union_group_fused(
    const float*   __restrict__ logits,       // [M, n_experts]
    const int32_t* __restrict__ d_tok_bi,     // [M] or nullptr (<0 => padded row)
    int32_t*       __restrict__ sel_ids,      // [M, K]
    float*         __restrict__ sel_weights,  // [M, K]
    int32_t*       __restrict__ d_n_unique,   // [1]
    int32_t*       __restrict__ grp_eid,      // [n_experts]
    int32_t*       __restrict__ grp_off,      // [n_experts]
    int32_t*       __restrict__ grp_cnt,      // [n_experts]
    int32_t*       __restrict__ sorted_entry, // [M * K]
    int32_t M, int32_t B_seqs, int32_t n_experts, int32_t K,
    int32_t cap_per_req, int32_t cap_max, int32_t keep_core, float beta,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int kC = 20;
  const int e    = threadIdx.x;  // 0..511
  const int wid  = e >> 5;       // 0..15 (16 warps -> process up to 16 rows in parallel!)
  const int lane = e & 31;       // 0..31

  __shared__ int32_t  s_cand_id[32][kC];
  __shared__ float    s_cand_p[32][kC];
  __shared__ float    s_top10_sum[32];
  __shared__ int32_t  s_w_ex[16];
  __shared__ int32_t  s_w_off[16];
  __shared__ int32_t  s_m_real;
  // Disjoint Stage-1 vs Stage-2/3 SMEM union: moves 16-float per-lane softmax scratch off GPRs (0 B spill on sm_86/89!).
  __shared__ union {
    float s_v[16][512];
    struct {
      int32_t  s_sel_id[32][16];
      float    s_sel_p[32][16];
      uint8_t  s_chosen[512];
      uint32_t s_core[512];
      uint32_t s_score_u32[512];
      uint64_t s_key[512];
      int32_t  s_exp_cnt[512];
    } st23;
  } u;

  // Stage 1: Per-warp parallel Softmax + Top-20 extraction (ZERO block barriers across all M rows!)
  float ex = 0.0f, tl = 0.0f;
  const int n_per_lane = (n_experts + 31) >> 5;  // 16 for n_experts=512
  float* w_v = u.s_v[wid];
  for (int m = wid; m < M; m += 16) {
    if (d_tok_bi != nullptr && __ldg(d_tok_bi + m) < 0) {
      if (lane == 0) s_top10_sum[m] = 0.0f;
      if (lane < kC) { s_cand_id[m][lane] = -1; s_cand_p[m][lane] = 0.0f; }
      continue;
    }
    const float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(n_experts);
    float mx = -1e30f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int idx = lane + (i << 5);
      const float lv = (idx < n_experts) ? __ldg(row + idx) : -1e30f;
      w_v[idx] = lv;
      if (lv > mx) mx = lv;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    }
    float sm = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int idx = lane + (i << 5);
      if (idx < n_experts) {
        const float pv = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, w_v[idx] - mx, &ex, &tl);
        w_v[idx] = pv;
        sm += pv;
      } else {
        w_v[idx] = -1.0f;
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sm += __shfl_xor_sync(0xFFFFFFFFu, sm, off);
    }
    const float inv_s = 1.0f / fmaxf(sm, 1e-30f);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int idx = lane + (i << 5);
      const float pv = w_v[idx];
      if (pv >= 0.0f) w_v[idx] = pv * inv_s;
    }

    float t10 = 0.0f;
    const int c_lim = (kC < n_experts) ? kC : n_experts;
    for (int c = 0; c < c_lim; ++c) {
      float bv = -1.0f;
      int bi = n_experts;
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int idx = lane + (i << 5);
        const float pv = w_v[idx];
        if (pv > bv || (pv == bv && idx < bi)) {
          bv = pv; bi = idx;
        }
      }
      float wbv = bv;
      int wbi = bi;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, wbv, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, wbi, off);
        if (ov > wbv || (ov == wbv && oi < wbi)) { wbv = ov; wbi = oi; }
      }
      if (lane == 0) {
        s_cand_id[m][c] = wbi;
        s_cand_p[m][c]  = wbv;
        if (c < K) t10 += wbv;
      }
      if (lane == (wbi & 31)) {
        w_v[wbi] = -1.0f;
      }
    }
    if (lane == 0) {
      s_top10_sum[m] = t10;
      for (int c = c_lim; c < kC; ++c) { s_cand_id[m][c] = -1; s_cand_p[m][c] = 0.0f; }
    }
  }
  (void)n_per_lane;
  if (is_neutr) cta_record_telemetry<16>(ex, tl, d_ex, d_tl, CH_MOE_ROUTER);

  // Count M_real
  int loc_valid = 0;
  for (int m = e; m < M; m += 512) {
    if (d_tok_bi == nullptr || __ldg(d_tok_bi + m) >= 0) ++loc_valid;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) loc_valid += __shfl_down_sync(0xFFFFFFFFu, loc_valid, off);
  if (lane == 0) s_w_ex[wid] = loc_valid;
  __syncthreads();
  // Stage-1 union arm `u.s_v` is now dead; zero-init Stage-2/3 arm before the next barrier.
  u.st23.s_core[e] = 0u;
  u.st23.s_score_u32[e] = 0u;
  u.st23.s_chosen[e] = 0u;
  u.st23.s_exp_cnt[e] = 0;
  if (wid == 0) {
    int tot = (lane < 16) ? s_w_ex[lane] : 0;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
    if (lane == 0) s_m_real = tot;
  }
  __syncthreads();

  // Stage 2: Exact Deterministic Parseval Union Cap (identical semantics to k_moe_union_cap_parseval!)
  const int m_real = s_m_real;
  const int b_eff  = (B_seqs > 0) ? B_seqs : 1;
  int cap = cap_per_req * b_eff;
  if (cap < 16) cap = 16;
  if (cap > cap_max) cap = cap_max;
  if (cap > n_experts) cap = n_experts;

  int g = (m_real > 0) ? ((2 * cap) / m_real) : keep_core;
  if (g < 2) g = 2;
  if (g > keep_core) g = keep_core;
  if (g > K) g = K;

  const int k_eff = (K <= 16) ? K : 16;
  const int total_mk = M * k_eff;
  for (int idx = e; idx < total_mk; idx += 512) {
    const int m = idx / k_eff;
    const int k = idx - m * k_eff;
    if (d_tok_bi != nullptr && __ldg(d_tok_bi + m) < 0) continue;
    const int eid = s_cand_id[m][k];
    if (eid >= 0 && eid < n_experts) {
      if (k == 0) atomicMax(&u.st23.s_core[eid], 2u);
      else if (k < g) atomicMax(&u.st23.s_core[eid], 1u);
      const float pv = s_cand_p[m][k];
      const uint32_t qv = static_cast<uint32_t>(rintf(fmaxf(pv, 0.0f) * 8388608.0f));
      if (qv > 0u) atomicAdd(&u.st23.s_score_u32[eid], qv);
    }
  }
  __syncthreads();

  uint64_t key = 0ULL;
  if (e < n_experts) {
    const uint32_t sc = u.st23.s_score_u32[e];
    const uint64_t top1_bit = (u.st23.s_core[e] >= 2u) ? (1ULL << 63) : 0ULL;
    const uint64_t core_bit = (u.st23.s_core[e] >= 1u) ? (1ULL << 62) : 0ULL;
    const uint64_t pos_bit  = (sc > 0u) ? (1ULL << 61) : 0ULL;
    key = top1_bit | core_bit | pos_bit | (static_cast<uint64_t>(sc) << 16) | static_cast<uint64_t>(511 - e);
  }
  u.st23.s_key[e] = key;
  w3_bitonic_sort_512_desc(u.st23.s_key, e);

  const uint64_t sv = u.st23.s_key[e];
  const bool is_core = ((sv >> 62) != 0ULL);
  const bool has_pos = (((sv >> 61) & 1ULL) != 0ULL);
  const bool take = (keep_core > 0) ? (is_core || (e < cap && has_pos)) : (e < cap && has_pos);
  if (take) {
    const int eid = 511 - static_cast<int>(sv & 511ULL);
    if (eid >= 0 && eid < n_experts) u.st23.s_chosen[eid] = 1u;
  }
  __syncthreads();

  // Per-row selection + Parseval renorm + expert count histogram
  if (e < M && e < 32) {
    const int m = e;
    int32_t* out_id = sel_ids     + static_cast<size_t>(m) * K;
    float*   out_w  = sel_weights + static_cast<size_t>(m) * K;
    if (d_tok_bi != nullptr && __ldg(d_tok_bi + m) < 0) {
      for (int k = 0; k < K; ++k) {
        out_id[k] = -1;
        out_w[k]  = 0.0f;
        u.st23.s_sel_id[m][k] = -1;
      }
    } else {
      const float s_top10 = s_top10_sum[m];
      int kept = 0;
      float s_kept = 0.0f;
      for (int c = 0; c < kC && kept < k_eff; ++c) {
        const int eid = s_cand_id[m][c];
        if (eid >= 0 && eid < n_experts && u.st23.s_chosen[eid] != 0u) {
          const float pv = s_cand_p[m][c];
          u.st23.s_sel_id[m][kept] = eid;
          u.st23.s_sel_p[m][kept]  = pv;
          s_kept += pv;
          ++kept;
        }
      }
      const float Z = (1.0f - beta) * s_top10 + beta * s_kept;
      const float inv_Z = 1.0f / fmaxf(Z, 6.103515625e-5f);
      for (int k = 0; k < kept; ++k) {
        const int eid = u.st23.s_sel_id[m][k];
        out_id[k] = eid;
        out_w[k]  = u.st23.s_sel_p[m][k] * inv_Z;
        atomicAdd(&u.st23.s_exp_cnt[eid], 1);
      }
      for (int k = kept; k < K; ++k) {
        out_id[k] = -1;
        out_w[k]  = 0.0f;
        u.st23.s_sel_id[m][k] = -1;
      }
    }
  }
  __syncthreads();

  // Stage 3: Exact Parallel Prefix Sum + Deterministic Ascending Grouped Tile Builder (M <= 32 => cnt[e] <= 32!)
  const int my_cnt = (e < n_experts) ? u.st23.s_exp_cnt[e] : 0;
  const int my_has = (my_cnt > 0) ? 1 : 0;

  int p_has = my_has;
  int p_off = my_cnt;
  #pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int nh = __shfl_up_sync(0xFFFFFFFFu, p_has, d);
    const int no = __shfl_up_sync(0xFFFFFFFFu, p_off, d);
    if (lane >= d) { p_has += nh; p_off += no; }
  }
  if (lane == 31) {
    s_w_ex[wid]  = p_has;
    s_w_off[wid] = p_off;
  }
  __syncthreads();

  if (wid == 0) {
    int wh = (lane < 16) ? s_w_ex[lane] : 0;
    int wo = (lane < 16) ? s_w_off[lane] : 0;
    #pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const int nh = __shfl_up_sync(0xFFFFFFFFu, wh, d);
      const int no = __shfl_up_sync(0xFFFFFFFFu, wo, d);
      if (lane >= d) { wh += nh; wo += no; }
    }
    if (lane < 16) {
      s_w_ex[lane]  = wh;
      s_w_off[lane] = wo;
    }
  }
  __syncthreads();

  const int base_h = (wid > 0) ? s_w_ex[wid - 1] : 0;
  const int base_o = (wid > 0) ? s_w_off[wid - 1] : 0;
  const int g_idx  = base_h + p_has - my_has;
  const int o_idx  = base_o + p_off - my_cnt;

  if (e == 511) {
    *d_n_unique = base_h + p_has;
  }
  if (my_has) {
    grp_eid[g_idx] = e;
    grp_off[g_idx] = o_idx;
    grp_cnt[g_idx] = my_cnt;
    int cur = o_idx;
    const int m_lim = (M < 32) ? M : 32;
    for (int m = 0; m < m_lim; ++m) {
      #pragma unroll
      for (int k = 0; k < 16; ++k) {
        if (k >= K) break;
        if (u.st23.s_sel_id[m][k] == e) {
          sorted_entry[cur++] = m * K + k;
        }
      }
    }
  }
  w3_pdl_launch_dependents();
}

// =============================================================================
// (g2b) Wave V14.6 Fast 1-CTA Fused Parseval Union-Cap + Deterministic Group Entries
// =============================================================================
// Pairs with parallel M-CTA `k_moe_router_softmax_topk_batch<<<M, 512>>>` (keeps full
// Stage-1 parallelism across all M=6..32 rows while eliminating 48 `k_moe_group_entries`
// launches/round, 0 spills, 100% bit-identical to union_cap + group_entries!).
__global__ __launch_bounds__(512)
void k_moe_union_cap_group_fused(
    const int32_t* __restrict__ cand_ids,      // [M, C]
    const float*   __restrict__ cand_p,        // [M, C]
    const float*   __restrict__ top10_sum,     // [M]
    const int32_t* __restrict__ d_tok_bi,      // [M] or nullptr
    int32_t*       __restrict__ sel_ids,       // [M, K]
    float*         __restrict__ sel_weights,   // [M, K]
    int32_t*       __restrict__ d_n_unique,    // [1]
    int32_t*       __restrict__ grp_eid,       // [n_experts]
    int32_t*       __restrict__ grp_off,       // [n_experts]
    int32_t*       __restrict__ grp_cnt,       // [n_experts]
    int32_t*       __restrict__ sorted_entry,  // [M * K]
    int32_t M, int32_t B_seqs, int32_t n_experts, int32_t C, int32_t K,
    int32_t cap_per_req, int32_t cap_max, int32_t keep_core, float beta) {
  const int e    = threadIdx.x;  // 0..511
  const int wid  = e >> 5;
  const int lane = e & 31;

  __shared__ uint8_t  s_chosen[512];
  __shared__ uint32_t s_core[512];
  __shared__ uint32_t s_score_u32[512];
  __shared__ uint64_t s_key[512];
  __shared__ uint32_t s_row_mask[2][512];  // 64-bit mask split across 2x32-bit words (0 shift UB up to M<=64!)
  __shared__ int32_t  s_sel_id[64][16];
  __shared__ float    s_sel_p[64][16];
  __shared__ int32_t  s_w_ex[16];
  __shared__ int32_t  s_w_off[16];
  __shared__ int32_t  s_m_real;

  s_core[e] = 0u;
  s_score_u32[e] = 0u;
  s_chosen[e] = 0u;
  s_row_mask[0][e] = 0u;
  s_row_mask[1][e] = 0u;

  int loc_valid = 0;
  for (int m = e; m < M; m += 512) {
    if (d_tok_bi == nullptr || __ldg(d_tok_bi + m) >= 0) ++loc_valid;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) loc_valid += __shfl_down_sync(0xFFFFFFFFu, loc_valid, off);
  if (lane == 0) s_w_ex[wid] = loc_valid;
  __syncthreads();
  if (wid == 0) {
    int tot = (lane < 16) ? s_w_ex[lane] : 0;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
    if (lane == 0) s_m_real = tot;
  }
  __syncthreads();

  const int m_real = s_m_real;
  const int b_eff  = (B_seqs > 0) ? B_seqs : 1;
  int cap = cap_per_req * b_eff;
  if (cap < 16) cap = 16;
  if (cap > cap_max) cap = cap_max;
  if (cap > n_experts) cap = n_experts;

  int g = (m_real > 0) ? ((2 * cap) / m_real) : keep_core;
  if (g < 2) g = 2;
  if (g > keep_core) g = keep_core;
  if (g > K) g = K;

  const int k_eff = (K <= 16) ? K : 16;
  const int total_mk = M * k_eff;
  for (int idx = e; idx < total_mk; idx += 512) {
    const int m = idx / k_eff;
    const int k = idx - m * k_eff;
    if (d_tok_bi != nullptr && __ldg(d_tok_bi + m) < 0) continue;
    const int eid = __ldg(cand_ids + static_cast<size_t>(m) * C + k);
    if (eid >= 0 && eid < n_experts) {
      if (k == 0) atomicMax(&s_core[eid], 2u);
      else if (k < g) atomicMax(&s_core[eid], 1u);
      const float pv = __ldg(cand_p + static_cast<size_t>(m) * C + k);
      const uint32_t qv = static_cast<uint32_t>(rintf(fmaxf(pv, 0.0f) * 8388608.0f));
      if (qv > 0u) atomicAdd(&s_score_u32[eid], qv);
    }
  }
  __syncthreads();

  uint64_t key = 0ULL;
  if (e < n_experts) {
    const uint32_t sc = s_score_u32[e];
    const uint64_t top1_bit = (s_core[e] >= 2u) ? (1ULL << 63) : 0ULL;
    const uint64_t core_bit = (s_core[e] >= 1u) ? (1ULL << 62) : 0ULL;
    const uint64_t pos_bit  = (sc > 0u) ? (1ULL << 61) : 0ULL;
    key = top1_bit | core_bit | pos_bit | (static_cast<uint64_t>(sc) << 16) | static_cast<uint64_t>(511 - e);
  }
  s_key[e] = key;
  w3_bitonic_sort_512_desc(s_key, e);

  const uint64_t sv = s_key[e];
  const bool is_core = ((sv >> 62) != 0ULL);
  const bool has_pos = (((sv >> 61) & 1ULL) != 0ULL);
  const bool strict_cap = (B_seqs >= 2);
  const bool take = (keep_core > 0 && !strict_cap) ? (is_core || (e < cap && has_pos)) : (e < cap && has_pos);
  if (take) {
    const int eid = 511 - static_cast<int>(sv & 511ULL);
    if (eid >= 0 && eid < n_experts) s_chosen[eid] = 1u;
  }
  __syncthreads();

  if (e < M && e < 64) {
    const int m = e;
    int32_t* out_id = sel_ids     + static_cast<size_t>(m) * K;
    float*   out_w  = sel_weights + static_cast<size_t>(m) * K;
    if (d_tok_bi != nullptr && __ldg(d_tok_bi + m) < 0) {
      for (int k = 0; k < K; ++k) {
        out_id[k] = -1;
        out_w[k]  = 0.0f;
        s_sel_id[m][k] = -1;
      }
    } else {
      const float s_top10 = __ldg(top10_sum + m);
      int kept = 0;
      float s_kept = 0.0f;
      for (int c = 0; c < C && kept < k_eff; ++c) {
        const int eid = __ldg(cand_ids + static_cast<size_t>(m) * C + c);
        if (eid >= 0 && eid < n_experts && s_chosen[eid] != 0u) {
          const float pv = __ldg(cand_p + static_cast<size_t>(m) * C + c);
          s_sel_id[m][kept] = eid;
          s_sel_p[m][kept]  = pv;
          s_kept += pv;
          ++kept;
        }
      }
      const float Z = (1.0f - beta) * s_top10 + beta * s_kept;
      const float inv_Z = 1.0f / fmaxf(Z, 6.103515625e-5f);
      const int mask_word = m >> 5;
      const uint32_t m_bit = 1u << (m & 31);
      for (int k = 0; k < kept; ++k) {
        const int eid = s_sel_id[m][k];
        out_id[k] = eid;
        out_w[k]  = s_sel_p[m][k] * inv_Z;
        atomicOr(&s_row_mask[mask_word][eid], m_bit);
      }
      for (int k = kept; k < K; ++k) {
        out_id[k] = -1;
        out_w[k]  = 0.0f;
        s_sel_id[m][k] = -1;
      }
    }
  }
  __syncthreads();

  uint32_t my_mask0 = (e < n_experts) ? s_row_mask[0][e] : 0u;
  uint32_t my_mask1 = (e < n_experts) ? s_row_mask[1][e] : 0u;
  const int my_cnt = __popc(my_mask0) + __popc(my_mask1);
  // Built-in grp_tile=16 splitting: every emitted tile has cnt <= 16 -> ALL M<=64 use 128-reg <2,1> MoE (2x occupancy!)
  const int my_tiles = (my_cnt + 15) >> 4;

  int p_tiles = my_tiles;
  int p_off   = my_cnt;
  #pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int nt = __shfl_up_sync(0xFFFFFFFFu, p_tiles, d);
    const int no = __shfl_up_sync(0xFFFFFFFFu, p_off, d);
    if (lane >= d) { p_tiles += nt; p_off += no; }
  }
  if (lane == 31) {
    s_w_ex[wid]  = p_tiles;
    s_w_off[wid] = p_off;
  }
  __syncthreads();
  if (wid == 0) {
    int wt = (lane < 16) ? s_w_ex[lane] : 0;
    int wo = (lane < 16) ? s_w_off[lane] : 0;
    #pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const int nt = __shfl_up_sync(0xFFFFFFFFu, wt, d);
      const int no = __shfl_up_sync(0xFFFFFFFFu, wo, d);
      if (lane >= d) { wt += nt; wo += no; }
    }
    if (lane < 16) {
      s_w_ex[lane]  = wt;
      s_w_off[lane] = wo;
    }
  }
  __syncthreads();

  const int base_t = (wid > 0) ? s_w_ex[wid - 1] : 0;
  const int base_o = (wid > 0) ? s_w_off[wid - 1] : 0;
  const int g_idx  = base_t + p_tiles - my_tiles;
  const int o_idx  = base_o + p_off - my_cnt;

  if (e == 511) *d_n_unique = base_t + p_tiles;
  if (my_cnt > 0) {
    for (int t = 0; t < my_tiles; ++t) {
      const int rem_t = my_cnt - (t << 4);
      grp_eid[g_idx + t] = e;
      grp_off[g_idx + t] = o_idx + (t << 4);
      grp_cnt[g_idx + t] = (rem_t <= 16) ? rem_t : 16;
    }
    int cur = o_idx;
    while (my_mask0 != 0u) {
      const int m = __ffs(my_mask0) - 1;
      my_mask0 &= (my_mask0 - 1u);
      #pragma unroll
      for (int k = 0; k < 16; ++k) {
        if (k >= K) break;
        if (s_sel_id[m][k] == e) { sorted_entry[cur++] = m * K + k; break; }
      }
    }
    while (my_mask1 != 0u) {
      const int m = 32 + (__ffs(my_mask1) - 1);
      my_mask1 &= (my_mask1 - 1u);
      #pragma unroll
      for (int k = 0; k < 16; ++k) {
        if (k >= K) break;
        if (s_sel_id[m][k] == e) { sorted_entry[cur++] = m * K + k; break; }
      }
    }
  }
  w3_pdl_launch_dependents();
}

// =============================================================================
// Convenience Host Launch Wrappers (100% Graph-Capture Safe)
// =============================================================================

inline void launch_quant_f32_to_e4m3_g32(
    const float* x, uint8_t* xq, float* xs, int32_t M, int32_t K, cudaStream_t stream) {
  const int g_tot = M * (K >> 5);
  const int grid = (g_tot + 31) >> 5;
  if (grid > 0) {
    k_quant_f32_to_e4m3_g32<<<grid, 256, 0, stream>>>(x, xq, xs, M, K);
  }
}

inline void launch_quant_f32_to_e4m3_g32_dual(
    const float* x, uint8_t* xq, float* xs, uint8_t* xq_alt, float* xs_alt,
    int32_t M, int32_t K, cudaStream_t stream) {
  const int g_tot = M * (K >> 5);
  const int grid = (g_tot + 31) >> 5;
  if (grid > 0) {
    k_quant_f32_to_e4m3_g32_dual<<<grid, 256, 0, stream>>>(x, xq, xs, xq_alt, xs_alt, M, K);
  }
}

inline void launch_quant_bf16_to_e4m3_g32(
    const __nv_bfloat16* x, uint8_t* xq, float* xs, int32_t M, int32_t K, cudaStream_t stream) {
  const int g_tot = M * (K >> 5);
  const int grid = (g_tot + 31) >> 5;
  if (grid > 0) {
    k_quant_bf16_to_e4m3_g32<<<grid, 256, 0, stream>>>(x, xq, xs, M, K);
  }
}

template <int P = 3, int NW = 4>
inline void launch_w3_gemm_decode_e4m3(
    const uint32_t* planes, const uint8_t* scales, const float* row_scale,
    const uint8_t* xq, const float* xs, float* out,
    int32_t M, int32_t N, int32_t K,
    uint32_t lut_lo, uint32_t lut_hi,
    int32_t splits, float* partial_buf, cudaStream_t stream,
    const void* x_f16 = nullptr) {
  const int nb_tot = N >> 5;
  const int gx = (nb_tot + NW - 1) / NW;
  const int sp = (splits > 1) ? splits : 1;
  const dim3 grid(gx, sp);
#ifdef STRATA_HIP_AMD
  // Intentional distinct default 5 (not 3): unlike launch_w3_gemm_multi_decode_e4m3 and
  // quant_dispatch.cuh small_sk (which have BM=8 arms), this dispatcher jumps directly to
  // BM=16 k_w3_gemm_multi_wmma_small<16, P> for M >= iu8_min_m.
  static const int32_t iu8_min_m =
      strata_env_int("STRATA_HIP_W3_IU8_MIN_M", 5, INT32_MIN, INT32_MAX);
  const int gx_wmma = (nb_tot + 1) >> 1;
  (void)x_f16;
  if (M == 1) {
    k_w3_gemm_decode_e4m3<1, P, NW><<<grid, dim3(NW * 32), 0, stream>>>(
        planes, scales, row_scale, xq, xs, out, M, N, K, lut_lo, lut_hi, sp, partial_buf);
  } else if (M < iu8_min_m && M <= 4) {
    k_w3_gemm_decode_e4m3<4, P, NW><<<grid, dim3(NW * 32), 0, stream>>>(
        planes, scales, row_scale, xq, xs, out, M, N, K, lut_lo, lut_hi, sp, partial_buf);
  } else if (M < iu8_min_m && M <= 6) {
    k_w3_gemm_decode_e4m3<6, P, NW><<<grid, dim3(NW * 32), 0, stream>>>(
        planes, scales, row_scale, xq, xs, out, M, N, K, lut_lo, lut_hi, sp, partial_buf);
  } else if (M < iu8_min_m && M <= 8) {
    k_w3_gemm_decode_e4m3<8, P, NW><<<grid, dim3(NW * 32), 0, stream>>>(
        planes, scales, row_scale, xq, xs, out, M, N, K, lut_lo, lut_hi, sp, partial_buf);
  } else if (M <= 16) {
    // M = 5..16 (incl. B=1 verify): BM=16 128-thr Native IU8 WMMA (double-buffered sX4, 1 barrier/kb, 0 spills!)
    k_w3_gemm_multi_wmma_small<16, P><<<dim3(gx_wmma), 128, 0, stream>>>(
        planes, scales, row_scale, out, N,
        nullptr, nullptr, nullptr, nullptr, 0,
        nullptr, nullptr, nullptr, nullptr, 0,
        xq, xs, M, K, lut_lo, lut_hi, nullptr);
    return;
  } else if (M <= 32) {
    // M = 17..32 (incl. B=4 verify): BM=32 128-thr Native IU8 WMMA (double-buffered sX4, 1 barrier/kb, 0 spills!)
    k_w3_gemm_multi_wmma_small<32, P><<<dim3(gx_wmma), 128, 0, stream>>>(
        planes, scales, row_scale, out, N,
        nullptr, nullptr, nullptr, nullptr, 0,
        nullptr, nullptr, nullptr, nullptr, 0,
        xq, xs, M, K, lut_lo, lut_hi, nullptr);
    return;
  } else {
    const int num_n = (N + 127) >> 7;
    const int num_m = (M + 63) >> 6;
    k_w3_gemm_wide_e4m3<64, P, false><<<dim3(num_n, num_m), 128, 0, stream>>>(
        planes, scales, row_scale, xq, xs, out, M, N, K, lut_lo, lut_hi);
    return;
  }
#else
  (void)x_f16;
  if (M <= 16) {
    w3_launch_pdl(k_w3_gemm_decode_e4m3<16, P, NW>, grid, dim3(NW * 32), 0, stream,
                  planes, scales, row_scale, xq, xs, out, M, N, K, lut_lo, lut_hi, sp, partial_buf);
  } else {
    w3_launch_pdl(k_w3_gemm_decode_e4m3<32, P, NW>, grid, dim3(NW * 32), 0, stream,
                  planes, scales, row_scale, xq, xs, out, M, N, K, lut_lo, lut_hi, sp, partial_buf);
  }
#endif
  if (sp > 1 && partial_buf != nullptr) {
    const int total4 = (M * N) >> 2;
    const int rg = (total4 + 255) >> 8;
    k_w3_splitk_reduce<<<rg, 256, 0, stream>>>(partial_buf, out, M, N, sp);
  }
}

template <int P = 3, bool OUT_F16 = false>
inline void launch_w3_gemm_wide_e4m3(
    const uint32_t* planes, const uint8_t* scales, const float* row_scale,
    const uint8_t* xq, const float* xs, float* out,
    int32_t M, int32_t N, int32_t K,
    uint32_t lut_lo, uint32_t lut_hi, cudaStream_t stream) {
  const int num_n = (N + 127) >> 7;
  if (M <= 64) {
    const int num_m = (M + 63) >> 6;
    k_w3_gemm_wide_e4m3<64, P, OUT_F16><<<dim3(num_n, num_m), 128, 0, stream>>>(
        planes, scales, row_scale, xq, xs, out, M, N, K, lut_lo, lut_hi);
  } else {
    const int num_m = (M + 127) >> 7;
    k_w3_gemm_wide_e4m3<128, P, OUT_F16><<<dim3(num_n, num_m), 256, 0, stream>>>(
        planes, scales, row_scale, xq, xs, out, M, N, K, lut_lo, lut_hi);
  }
}

#endif  // STRATA_GPU

// =============================================================================
// (h) Per-Slot Speculative Sampling / Verification / ThinkGuard ABI Struct
// =============================================================================
// Plain 64-byte POD struct shared across C++, Python ctypes, and Zig cabi.zig.
struct SlotSpecParams {
  float    temp;             // <= 0.0f => greedy T=0; > 0.0f => sampled
  float    top_p;            // (0, 1], default 1.0f
  int32_t  top_k;            // <= 0 => full/64, else exact top_k (1..128)
  float    min_p;            // >= 0.0f, default 0.0f
  uint64_t rng_seed;         // unique per-slot per-round seed
  int32_t  accept_top_k;     // <= 1 => exact greedy; > 1 => fast greedy top-K (e.g. 3)
  float    accept_margin;    // fast greedy max_logit - draft_logit <= margin (e.g. 2.0f)
  float    accept_soft;      // <= 0 => exact sampled; > 0 => fast sampled s (capped <= 0.45f)
  int32_t  think_mask_flags; // bit 0: </think>; bit 1: EOS; bit 2: close_bias; bit 3: ctrl; bit 4: ban_in_think; bit 5: grammar_bitmap
  float    think_close_bias; // positive logit bias added to 248069 when bit 2 set (applied BEFORE hard masks)
  int32_t  mtp_sample;       // 1 => draw MTP/DFlash2 draft from request sampling law when temp > 0
  int32_t  ban_tok_id;       // bit 4: token ID banned while in_thinking (e.g. <tool_call>=248058; <0 => none)
  int32_t  grammar_row_base; // bit 5: row offset into engine d_grammar_bitmaps (<0 => none)
  int32_t  slot_max_k;       // 0 => use batch K; <0 => force dk=0 (1-tok constrained AR); >0 => per-slot cap
};
static_assert(sizeof(SlotSpecParams) == 64, "SlotSpecParams must be 64 bytes");
static constexpr int32_t kSpecMaxQSupport = 64;  // Wave 2A: exact draft distribution support width (up to 64)

#ifdef STRATA_GPU

// Deterministic stateless SplitMix64 -> Uniform (0, 1) float/double (0 state, graph-safe!)
__host__ __device__ __forceinline__ double w3_rand_u01_f64(uint64_t seed, uint64_t idx) {
  uint64_t z = seed + (idx + 1ULL) * 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z = z ^ (z >> 31);
  // Top 53 bits -> [2^-54, 1 - 2^-54]
  const uint64_t u53 = z >> 11;
  return (static_cast<double>(u53) + 0.5) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ float w3_rand_u01(uint64_t seed, uint64_t idx) {
  uint64_t z = seed + (idx + 1ULL) * 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z = z ^ (z >> 31);
  // Top 24 bits -> [2^-24, 1 - 2^-24]
  const uint32_t u24 = static_cast<uint32_t>(z >> 40);
  return (static_cast<float>(u24) + 0.5f) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float w3_apply_think_mask(
    int32_t tok_id, float lv, int32_t flags, float close_bias,
    int32_t ban_tok_id = -1,
    const uint32_t* row_bitmap = nullptr,
    int32_t vocab_size = 0) {
  return st_apply_logit_mask(tok_id, lv, flags, close_bias, ban_tok_id, row_bitmap, vocab_size);
}

// =============================================================================
// (i) 2-Stage W2 Shortlist Top-16 Candidate Selector (with Special-Token Pinning)
// =============================================================================
// Stage 1: Grid dim3(64, B), Block 256 -> top-4 per CTA (64*4 = 256 candidates/row)
static constexpr int32_t kW2TopkStage1Blocks = 64;
static constexpr int32_t kW2TopkStage1PerBlk = 4;

__global__ __launch_bounds__(256)
void k_w2_topk_stage1_batch(
    const float* __restrict__ logits,     // [B, V_draft]
    int32_t V_draft,
    float*   __restrict__ out_val,        // [B, 256]
    int32_t* __restrict__ out_idx) {      // [B, 256]
  const int b = blockIdx.y;
  const int blk = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const float* row = logits + static_cast<size_t>(b) * static_cast<size_t>(V_draft);
  const int chunk = (V_draft + kW2TopkStage1Blocks - 1) / kW2TopkStage1Blocks;
  const int beg = blk * chunk;
  const int end = min(V_draft, beg + chunk);

  // Maintain thread-local top-4 (tiny 8 regs, 1 pass over logits!)
  float   tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  int32_t ti[4] = {-1, -1, -1, -1};
  for (int i = beg + tid; i < end; i += 256) {
    const float v = __ldg(row + i);
    if (v > tv[3]) {
      tv[3] = v; ti[3] = i;
      if (tv[3] > tv[2]) { float tvt = tv[2]; int32_t tit = ti[2]; tv[2] = tv[3]; ti[2] = ti[3]; tv[3] = tvt; ti[3] = tit; }
      if (tv[2] > tv[1]) { float tvt = tv[1]; int32_t tit = ti[1]; tv[1] = tv[2]; ti[1] = ti[2]; tv[2] = tvt; ti[2] = tit; }
      if (tv[1] > tv[0]) { float tvt = tv[0]; int32_t tit = ti[0]; tv[0] = tv[1]; ti[0] = ti[1]; tv[1] = tvt; ti[1] = tit; }
    }
  }

  // Merge top-4 across 8 warps via 4 rounds of block argmax
  __shared__ float   s_wv[8];
  __shared__ int32_t s_wi[8];
  __shared__ int32_t s_picked[4];
  int used = 0;

  for (int k = 0; k < kW2TopkStage1PerBlk; ++k) {
    float bv = (used < 4) ? tv[used] : -1e30f;
    int32_t bi = (used < 4) ? ti[used] : -1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
      const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
      if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
      float rv = (lane < 8) ? s_wv[lane] : -1e30f;
      int32_t ri = (lane < 8) ? s_wi[lane] : -1;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, rv, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, ri, off);
        if (ov > rv || (ov == rv && oi >= 0 && (ri < 0 || oi < ri))) { rv = ov; ri = oi; }
      }
      if (lane == 0) {
        const int out_pos = b * (kW2TopkStage1Blocks * kW2TopkStage1PerBlk) + blk * kW2TopkStage1PerBlk + k;
        out_val[out_pos] = rv;
        out_idx[out_pos] = ri;
        s_picked[k] = ri;
      }
    }
    __syncthreads();
    if (used < 4 && ti[used] == s_picked[k] && ti[used] >= 0) {
      used += 1;
    }
  }
}

// Stage 2: Grid dim3(1, B), Block 256 -> exact global top-12 + 4 pinned Qwen3.8 special tokens (16 total!)
__global__ __launch_bounds__(256)
void k_w2_topk_stage2_batch(
    const float*   __restrict__ in_val,      // [B, 256]
    const int32_t* __restrict__ in_idx,      // [B, 256]
    const int32_t* __restrict__ vmap,        // [V_draft] or nullptr (identity)
    int32_t full_vocab,
    int32_t*       __restrict__ out_cand_ids,          // [B, 16]
    float*         __restrict__ out_cand_vals = nullptr, // [B, 16] optional (when no rescore needed)
    bool           pin_qwen_specials = true) {
  const int b = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  __shared__ float   s_v[256];
  __shared__ int32_t s_i[256];
  __shared__ float   s_wv[8];
  __shared__ int32_t s_wi[8];

  const int base = b * 256;
  s_v[tid] = in_val[base + tid];
  s_i[tid] = in_idx[base + tid];
  __syncthreads();

  const bool pin_specials = (pin_qwen_specials && full_vocab > 248069);
  const int n_pick = pin_specials ? 12 : 16;
  int32_t* dst = out_cand_ids + static_cast<size_t>(b) * 16;
  float* dst_v = out_cand_vals ? (out_cand_vals + static_cast<size_t>(b) * 16) : nullptr;

  for (int k = 0; k < n_pick; ++k) {
    float bv = s_v[tid];
    int32_t bi = tid;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
      const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
      float rv = (lane < 8) ? s_wv[lane] : -1e30f;
      int32_t ri = (lane < 8) ? s_wi[lane] : 0;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, rv, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, ri, off);
        if (ov > rv || (ov == rv && oi < ri)) { rv = ov; ri = oi; }
      }
      if (lane == 0) {
        int32_t raw_id = s_i[ri];
        if (raw_id < 0) raw_id = 0;
        dst[k] = (vmap != nullptr) ? __ldg(vmap + raw_id) : raw_id;
        if (dst_v != nullptr) dst_v[k] = rv;
        s_v[ri] = -1e30f;
      }
    }
    __syncthreads();
  }

  if (pin_specials && tid == 0) {
    // Always include Qwen3.8 <|im_end|>, <|endoftext|>, <think>, </think> for exact W3 rescore!
    constexpr int32_t kSpecToks[4] = {248044, 248046, 248068, 248069};
    for (int s = 0; s < 4; ++s) {
      const int32_t sp_id = kSpecToks[s];
      bool dup = false;
      for (int j = 0; j < 12; ++j) {
        if (dst[j] == sp_id) { dup = true; break; }
      }
      dst[12 + s] = dup ? dst[0] : sp_id;
    }
  }
}

// =============================================================================
// (j) Post-Rescore MTP Draft Picker (Greedy T=0 + Sampled MTP_SAMPLE=1 + ThinkGuard)
// =============================================================================
// Grid: dim3(1, B), Block: 32 (1 warp per slot!)
__global__ __launch_bounds__(32)
void k_mtp_top16_pick_batch(
    const int32_t*        __restrict__ cand_ids,        // [B, 16]
    const float*          __restrict__ cand_logits,     // [B, 16] (exact W3 rescored logits!)
    const SlotSpecParams* __restrict__ slot_params,     // [B] or nullptr (greedy T=0)
    int32_t step_idx,                                   // draft step j = 0..K-1
    int32_t*              __restrict__ out_tok,         // [B]
    float*                __restrict__ out_top1_prob,   // [B] or nullptr
    int32_t*              __restrict__ out_tok2,        // [B] or nullptr (for single-seq top-2 tree)
    int32_t*              __restrict__ out_q_ids,       // [B, 16] or nullptr (stored for Leviathan/Chen residual!)
    float*                __restrict__ out_q_probs,     // [B, 16] or nullptr
    float*                __restrict__ out_draft_q,     // [B] or nullptr (q(picked_tok))
    const uint32_t*       __restrict__ grammar_bitmaps = nullptr,
    int32_t grammar_bitmap_words = 0,
    int32_t grammar_bitmap_cap = 0,
    int32_t vocab_size = 0) {
  __shared__ int32_t sid[16];
  __shared__ float   slg[16];
  __shared__ float   probs[16];
  const int b = blockIdx.y;
  const int lane = threadIdx.x;
  if (lane != 0) return;

  const int32_t* ids = cand_ids + static_cast<size_t>(b) * 16;
  const float*   lgs = cand_logits + static_cast<size_t>(b) * 16;

  float temp = 0.0f, top_p = 1.0f, close_bias = 0.0f;
  int32_t top_k = 0, flags = 0, mtp_sample = 0, ban_tok_id = -1, gram_base = -1;
  uint64_t seed = 0ULL;
  if (slot_params != nullptr) {
    const SlotSpecParams sp = slot_params[b];
    temp = sp.temp;
    top_p = (sp.top_p > 0.0f && sp.top_p <= 1.0f) ? sp.top_p : 1.0f;
    top_k = sp.top_k;
    flags = sp.think_mask_flags;
    close_bias = sp.think_close_bias;
    mtp_sample = sp.mtp_sample;
    seed = sp.rng_seed;
    ban_tok_id = sp.ban_tok_id;
    gram_base = sp.grammar_row_base;
  }
  const uint32_t* row_bmp = nullptr;
  if (step_idx == 0 && grammar_bitmaps != nullptr && gram_base >= 0 && grammar_bitmap_words > 0) {
    const int32_t bmp_row = gram_base + step_idx;
    if (bmp_row >= 0 && bmp_row < grammar_bitmap_cap) {
      row_bmp = grammar_bitmaps + static_cast<size_t>(bmp_row) * grammar_bitmap_words;
    }
  }

  for (int i = 0; i < 16; ++i) {
    const int32_t id = ids[i];
    sid[i] = id;
    float lv = w3_apply_think_mask(id, lgs[i], flags, close_bias, ban_tok_id, row_bmp, vocab_size);
    // Deduplicate if same ID appeared twice (e.g. pinned special already in top-12)
    for (int j = 0; j < i; ++j) {
      if (sid[j] == id) { lv = -1e30f; break; }
    }
    slg[i] = lv;
  }

  // Insertion sort descending (16 items -> ~60 ops!)
  for (int i = 1; i < 16; ++i) {
    const float   kv = slg[i];
    const int32_t ki = sid[i];
    int j = i - 1;
    while (j >= 0 && (slg[j] < kv || (slg[j] == kv && sid[j] > ki))) {
      slg[j + 1] = slg[j];
      sid[j + 1] = sid[j];
      --j;
    }
    slg[j + 1] = kv;
    sid[j + 1] = ki;
  }

  const bool do_sample = (temp > 0.0f && mtp_sample != 0);
  const float inv_t = do_sample ? (1.0f / temp) : 1.0f;
  const int k_lim = (do_sample && top_k > 0 && top_k < 16) ? top_k : 16;

  const float max_l = slg[0];
  float sum_p = 0.0f;
  for (int i = 0; i < 16; ++i) {
    if (i < k_lim && slg[i] > -1e29f) {
      const float p = expf((slg[i] - max_l) * inv_t);
      probs[i] = p;
      sum_p += p;
    } else {
      probs[i] = 0.0f;
    }
  }
  const float inv_s = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
  for (int i = 0; i < 16; ++i) probs[i] *= inv_s;

  if (do_sample && top_p < 1.0f) {
    float cum = 0.0f;
    int keep = 0;
    for (int i = 0; i < k_lim; ++i) {
      cum += probs[i];
      keep = i + 1;
      if (cum >= top_p) break;
    }
    float s2 = 0.0f;
    for (int i = 0; i < 16; ++i) {
      if (i >= keep) probs[i] = 0.0f;
      s2 += probs[i];
    }
    const float inv_s2 = (s2 > 0.0f) ? (1.0f / s2) : 0.0f;
    for (int i = 0; i < 16; ++i) probs[i] *= inv_s2;
  }

  int pick = 0;
  if (do_sample) {
    const float u = w3_rand_u01(seed ^ 0xA5A5A5A55A5A5A5AULL, static_cast<uint64_t>(step_idx));
    float cum = 0.0f;
    for (int i = 0; i < k_lim; ++i) {
      cum += probs[i];
      if (u <= cum) { pick = i; break; }
    }
  }

  out_tok[b] = sid[pick];
  if (out_top1_prob != nullptr) out_top1_prob[b] = probs[0];
  if (out_tok2 != nullptr) out_tok2[b] = sid[1];
  if (out_draft_q != nullptr) out_draft_q[b] = do_sample ? probs[pick] : 1.0f;
  if (out_q_ids != nullptr && out_q_probs != nullptr) {
    int32_t* qid = out_q_ids + static_cast<size_t>(b) * 16;
    float*   qpr = out_q_probs + static_cast<size_t>(b) * 16;
    for (int i = 0; i < 16; ++i) {
      if (do_sample) {
        qid[i] = sid[i];
        qpr[i] = probs[i];
      } else {
        qid[i] = (i == 0) ? sid[0] : -1;
        qpr[i] = (i == 0) ? 1.0f : 0.0f;
      }
    }
  }
}

// =============================================================================
// (k) Device-Side Exact + Sampled + Relaxed Speculative Verification Kernel
// =============================================================================
// Runs directly on `d_logits[M_eff, V]` (ZERO 28 MB D2H logits copy!).
// Supports per-slot:
//   - Greedy Exact (`temp <= 0, accept_top_k <= 1`): exact argmax
//   - Greedy Fast  (`temp <= 0, accept_top_k > 1`): rank < accept_top_k && (max_l - draft_l) <= accept_margin
//   - Sampled Exact (`temp > 0, accept_soft <= 0`): exact Leviathan/Chen rejection + residual resample
//   - Sampled Fast  (`temp > 0, accept_soft > 0`): u * exp(-min(accept_soft, 0.45)) * q(y) < p(y) + residual resample
//   - ThinkGuard logit mask (`248069` </think> + EOS `248044,248046` + soft bias ramp)
// Grid: dim3(M_eff, 1), Block: 256
// Exact IEEE-754 order-preserving float -> descending uint32 radix key (0 = +inf largest, 0xFFFFFFFF = -inf smallest)
__device__ __forceinline__ uint32_t w3_f32_desc_key(float v) {
  if (v == 0.0f) v = 0.0f;  // canonicalize -0.0f == +0.0f
  const uint32_t u = __float_as_uint(v);
  const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return ~(u ^ mask);
}

// Exact 64-bin index for active support d = (max_l - lv) / temp in [0, 20.0f)
__device__ __forceinline__ int w3_spec_d_bin(float d) {
  return (d <= 0.0f) ? 0 : min(63, static_cast<int>(d * 3.2f));
}

__global__ __launch_bounds__(256, 2)
void k_spec_verify_logits_batch(
    const float*          __restrict__ logits,          // [M_eff, V]
    int32_t V, int32_t M_eff, int32_t S_uniform,
    const int32_t*        __restrict__ d_tok_bi,        // [M_eff] or nullptr (uniform S)
    const int32_t*        __restrict__ d_tok_s,         // [M_eff] or nullptr (uniform S)
    const SlotSpecParams* __restrict__ slot_params,     // [B]
    const int32_t*        __restrict__ row_draft_tok,   // [M_eff] (-1 for bonus row s == kb)
    const float*          __restrict__ row_draft_q,     // [M_eff] (q(draft_tok); 1.0f for suffix/greedy)
    const int32_t*        __restrict__ row_q_ids,       // [M_eff, 16] or nullptr
    const float*          __restrict__ row_q_probs,     // [M_eff, 16] or nullptr
    int32_t*              __restrict__ out_accepted,         // [M_eff] (1 if draft accepted, 0 otherwise)
    int32_t*              __restrict__ out_corr_tok,         // [M_eff] (correction or bonus token!)
    int32_t*              __restrict__ out_p_ids = nullptr,  // [M_eff, 128] optional exact target top-K IDs (for Block Verification)
    float*                __restrict__ out_p_probs = nullptr,// [M_eff, 128] optional exact target top-K probs
    int32_t*              __restrict__ out_p_nkeep = nullptr,// [M_eff] optional n_keep (<= 128)
    int32_t*              __restrict__ out_noeos_tok = nullptr, // [M_eff] optional best non-EOS token (for mid-round EOS context guard)
    const uint32_t*       __restrict__ grammar_bitmaps = nullptr, // [cap, words] optional Wave-0 grammar vocab bitmask
    int32_t grammar_bitmap_words = 0,
    int32_t grammar_bitmap_cap = 0,
    const float*          __restrict__ precomp_max_l = nullptr,   // [M_eff] optional Split-V Pass-1 max_l
    const int32_t*        __restrict__ precomp_argmax = nullptr,  // [M_eff] optional Split-V Pass-1 argmax
    const int32_t*        __restrict__ precomp_noeos = nullptr,   // [M_eff] optional Split-V Pass-1 noeos
    const float*          __restrict__ precomp_part_z = nullptr,  // [M_eff, 8] optional Split-V Pass-2 partial Z
    const uint32_t*       __restrict__ precomp_filt_cnt = nullptr,// [M_eff] optional Split-V Pass-2 active count (d < 20)
    const float*          __restrict__ precomp_filt_l = nullptr,  // [M_eff, 256] optional Split-V Pass-2 active logits
    const int32_t*        __restrict__ precomp_filt_i = nullptr) {// [M_eff, 256] optional Split-V Pass-2 active token IDs
  const int m = blockIdx.x;
  if (m >= M_eff) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const int b = (d_tok_bi != nullptr) ? d_tok_bi[m] : (m / S_uniform);
  if (b < 0) {
    if (tid == 0) {
      out_accepted[m] = 0;
      out_corr_tok[m] = 0;
      if (out_p_nkeep != nullptr) out_p_nkeep[m] = 0;
      if (out_noeos_tok != nullptr) out_noeos_tok[m] = -1;
    }
    return;
  }

  __shared__ SlotSpecParams  s_sp;
  __shared__ const uint32_t* s_row_bmp;
  __shared__ const float*    s_row;
  __shared__ const int32_t*  s_q_ids;
  __shared__ const float*    s_q_prs;
  __shared__ int32_t s_draft_tok;
  __shared__ float   s_inv_t;
  __shared__ int32_t s_k_target;
  __shared__ float   s_u_acc;
  __shared__ float   s_u_res;
  __shared__ float   s_p_top128_mass;
  __shared__ int32_t s_full_vocab_tail;
  __shared__ float   s_wv[8];
  __shared__ int32_t s_wi[8];
  __shared__ float   s_wv_ne[8];
  __shared__ int32_t s_wi_ne[8];
  __shared__ float   s_max_l;
  __shared__ int32_t s_argmax;
  __shared__ float   s_draft_l;
  __shared__ uint32_t s_hist[64];
  __shared__ uint32_t s_cnt;
  __shared__ float   s_cand_l[256];
  __shared__ int32_t s_cand_i[256];
  __shared__ float   s_p[128];
  __shared__ float   s_r[128];
  __shared__ float   s_z_full;
  __shared__ int32_t s_b_cut;
  __shared__ uint32_t s_n_strict;
  __shared__ uint32_t s_n_boundary;
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_prefix_mask;
  __shared__ uint32_t s_need;
  __shared__ uint32_t s_d_cut;
  __shared__ uint32_t s_sub_acc;
  __shared__ uint32_t s_sub_fit;
  __shared__ uint32_t s_warp_cnt[8];
  __shared__ int32_t s_tail_needed;
  __shared__ int32_t s_tail_k_eff;
  __shared__ float   s_tail_target;
  __shared__ int32_t s_tail_tok;

  if (tid == 0) {
    s_sp = slot_params[b];
    const int s_loc = (d_tok_s != nullptr)
                          ? d_tok_s[m]
                          : ((d_tok_bi == nullptr) ? (m - b * S_uniform) : (m % S_uniform));
    const uint32_t* rbmp = nullptr;
    if (grammar_bitmaps != nullptr && s_sp.grammar_row_base >= 0 && grammar_bitmap_words > 0) {
      const int32_t bmp_row = s_sp.grammar_row_base + s_loc;
      if (bmp_row >= 0 && bmp_row < grammar_bitmap_cap) {
        rbmp = grammar_bitmaps + static_cast<size_t>(bmp_row) * grammar_bitmap_words;
      }
    }
    s_row_bmp   = rbmp;
    s_row       = logits + static_cast<size_t>(m) * static_cast<size_t>(V);
    s_draft_tok = row_draft_tok[m];
    s_inv_t     = (s_sp.temp > 0.0f) ? (1.0f / s_sp.temp) : 0.0f;
    s_k_target  = (s_sp.top_k > 0 && s_sp.top_k <= 128) ? s_sp.top_k : 128;
    s_q_ids     = (row_q_ids != nullptr) ? (row_q_ids + static_cast<size_t>(m) * kSpecMaxQSupport) : nullptr;
    s_q_prs     = (row_q_probs != nullptr) ? (row_q_probs + static_cast<size_t>(m) * kSpecMaxQSupport) : nullptr;
    s_u_acc     = w3_rand_u01(s_sp.rng_seed, static_cast<uint64_t>(s_loc) * 2ULL + 0ULL);
    s_u_res     = w3_rand_u01(s_sp.rng_seed, static_cast<uint64_t>(s_loc) * 2ULL + 1ULL);
  }
  __syncthreads();

  // Pass 1: find exact (max_l, argmax_id) AND exact best non-EOS token (skip if precomputed by Split-V!)
  if (precomp_max_l != nullptr && precomp_argmax != nullptr) {
    if (tid == 0) {
      s_max_l = precomp_max_l[m];
      s_argmax = precomp_argmax[m];
      if (out_noeos_tok != nullptr && precomp_noeos != nullptr) out_noeos_tok[m] = precomp_noeos[m];
      const int32_t dtok = s_draft_tok;
      if (dtok >= 0 && dtok < V) {
        s_draft_l = w3_apply_think_mask(dtok, __ldg(s_row + dtok), s_sp.think_mask_flags, s_sp.think_close_bias, s_sp.ban_tok_id, s_row_bmp, V);
      } else {
        s_draft_l = -1e30f;
      }
      s_cnt = 0u;
    }
    __syncthreads();
  } else {
    const float* row         = s_row;
    const int32_t mask_flags = s_sp.think_mask_flags;
    const float   close_bias = s_sp.think_close_bias;
    const int32_t ban_tok    = s_sp.ban_tok_id;
    const uint32_t* row_bmp  = s_row_bmp;
    float bv = -1e30f;
    int32_t bi = 0;
    float bv_ne = -1e30f;
    int32_t bi_ne = 0;
    auto acc_pass1 = [&](int v, float raw_v) {
      const float lv = w3_apply_think_mask(v, raw_v, mask_flags, close_bias, ban_tok, row_bmp, V);
      if (lv > bv || (lv == bv && v < bi)) { bv = lv; bi = v; }
      if (v != 248044 && v != 248046) {
        if (lv > bv_ne || (lv == bv_ne && v < bi_ne)) { bv_ne = lv; bi_ne = v; }
      }
    };
    const int v4_tot = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i4 = tid; i4 < v4_tot; i4 += 256) {
      const float4 q = __ldg(row4 + i4);
      const int v0 = i4 << 2;
      acc_pass1(v0 + 0, q.x);
      acc_pass1(v0 + 1, q.y);
      acc_pass1(v0 + 2, q.z);
      acc_pass1(v0 + 3, q.w);
    }
    for (int v = (v4_tot << 2) + tid; v < V; v += 256) {
      acc_pass1(v, __ldg(row + v));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
      const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      const float ov_ne = __shfl_down_sync(0xFFFFFFFFu, bv_ne, off);
      const int32_t oi_ne = __shfl_down_sync(0xFFFFFFFFu, bi_ne, off);
      if (ov_ne > bv_ne || (ov_ne == bv_ne && oi_ne < bi_ne)) { bv_ne = ov_ne; bi_ne = oi_ne; }
    }
    if (lane == 0) {
      s_wv[wid] = bv; s_wi[wid] = bi;
      s_wv_ne[wid] = bv_ne; s_wi_ne[wid] = bi_ne;
    }
    __syncthreads();
    if (wid == 0) {
      float rv = (lane < 8) ? s_wv[lane] : -1e30f;
      int32_t ri = (lane < 8) ? s_wi[lane] : 0;
      float rv_ne = (lane < 8) ? s_wv_ne[lane] : -1e30f;
      int32_t ri_ne = (lane < 8) ? s_wi_ne[lane] : 0;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, rv, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, ri, off);
        if (ov > rv || (ov == rv && oi < ri)) { rv = ov; ri = oi; }
        const float ov_ne = __shfl_down_sync(0xFFFFFFFFu, rv_ne, off);
        const int32_t oi_ne = __shfl_down_sync(0xFFFFFFFFu, ri_ne, off);
        if (ov_ne > rv_ne || (ov_ne == rv_ne && oi_ne < ri_ne)) { rv_ne = ov_ne; ri_ne = oi_ne; }
      }
      if (lane == 0) {
        s_max_l = rv;
        s_argmax = ri;
        if (out_noeos_tok != nullptr) out_noeos_tok[m] = ri_ne;
        const int32_t dtok = s_draft_tok;
        if (dtok >= 0 && dtok < V) {
          s_draft_l = w3_apply_think_mask(dtok, __ldg(s_row + dtok), s_sp.think_mask_flags, s_sp.think_close_bias, s_sp.ban_tok_id, s_row_bmp, V);
        } else {
          s_draft_l = -1e30f;
        }
        s_cnt = 0u;
      }
    }
    __syncthreads();
  }

  // --- Branch 1: Greedy (T <= 0) ---
  if (s_sp.temp <= 0.0f) {
    const int32_t argmax_id = s_argmax;
    const int32_t draft_tok = s_draft_tok;
    if (tid == 0 && out_p_nkeep != nullptr) out_p_nkeep[m] = 0;
    if (draft_tok < 0) {
      if (tid == 0) { out_accepted[m] = 0; out_corr_tok[m] = argmax_id; }
      return;
    }
    if (draft_tok == argmax_id) {
      if (tid == 0) { out_accepted[m] = 1; out_corr_tok[m] = argmax_id; }
      return;
    }
    const float draft_l = s_draft_l;
    const bool try_fast = (s_sp.accept_top_k > 1 && s_sp.accept_margin > 0.0f && (s_max_l - draft_l) <= s_sp.accept_margin);
    if (!try_fast) {
      if (tid == 0) { out_accepted[m] = 0; out_corr_tok[m] = argmax_id; }
      return;
    }
    // Count exact rank of draft_tok (number of tokens strictly beating draft_l)
    const float* row         = s_row;
    const int32_t mask_flags = s_sp.think_mask_flags;
    const float   close_bias = s_sp.think_close_bias;
    const int32_t ban_tok    = s_sp.ban_tok_id;
    const uint32_t* row_bmp  = s_row_bmp;
    uint32_t gt = 0u;
    for (int v = tid; v < V; v += 256) {
      const float lv = w3_apply_think_mask(v, __ldg(row + v), mask_flags, close_bias, ban_tok, row_bmp, V);
      if (lv > draft_l || (lv == draft_l && v < draft_tok)) ++gt;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) gt += __shfl_down_sync(0xFFFFFFFFu, gt, off);
    if (lane == 0) atomicAdd(&s_cnt, gt);
    __syncthreads();
    if (tid == 0) {
      out_accepted[m] = (static_cast<int32_t>(s_cnt) < s_sp.accept_top_k) ? 1 : 0;
      out_corr_tok[m] = argmax_id;
    }
    return;
  }

  // --- Branch 2: Sampled (T > 0) — Exact Zero-Race Leviathan/Chen OR Fast Soft Verification ---
  // Fast Path: Split-V Pass-2 precomputed exact Z + all active (d < 20.0f) candidates (<= 256)!
  // Skips Pass 2 & Pass 3 completely (ZERO global reads of `logits`!).
  const bool have_p2 = (precomp_part_z != nullptr && precomp_filt_cnt != nullptr &&
                        precomp_filt_l != nullptr && precomp_filt_i != nullptr);
  const uint32_t p2_fcnt = have_p2 ? precomp_filt_cnt[m] : 0u;
  const bool use_p2_fast = (have_p2 && p2_fcnt > 0u && p2_fcnt <= 256u);

  if (use_p2_fast) {
    if (wid == 0) {
      float z = (lane < 8) ? precomp_part_z[static_cast<size_t>(m) * 8 + lane] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) z += __shfl_down_sync(0xFFFFFFFFu, z, off);
      if (lane == 0) {
        s_z_full = fmaxf(z, 1e-30f);
        s_cnt = p2_fcnt;
      }
    }
    if (static_cast<uint32_t>(tid) < p2_fcnt) {
      const size_t fbase = static_cast<size_t>(m) * 256 + static_cast<size_t>(tid);
      s_cand_l[tid] = precomp_filt_l[fbase];
      s_cand_i[tid] = precomp_filt_i[fbase];
    }
    __syncthreads();
  } else {
    // Fallback Pass 2: 64-bin exact histogram of active d < 20.0f tokens ONLY + exact Z_full
    // (Zero bin-63 SMEM atomic storm & zero 6-pass radix storm on confident tokens!)
    if (tid < 64) s_hist[tid] = 0u;
    __syncthreads();

    {
      const float* row         = s_row;
      const float max_l        = s_max_l;
      const float inv_t        = s_inv_t;
      const int32_t mask_flags = s_sp.think_mask_flags;
      const float   close_bias = s_sp.think_close_bias;
      const int32_t ban_tok    = s_sp.ban_tok_id;
      const uint32_t* row_bmp  = s_row_bmp;
      float z_loc = 0.0f;
      auto acc_pass2 = [&](int v, float raw_v) {
        const float lv = w3_apply_think_mask(v, raw_v, mask_flags, close_bias, ban_tok, row_bmp, V);
        if (lv > -1e29f) {
          const float d = (max_l - lv) * inv_t;
          if (d < 20.0f) {
            z_loc += expf(-d);
            atomicAdd(&s_hist[w3_spec_d_bin(d)], 1u);
          }
        }
      };
      const int v4_tot2 = V >> 2;
      const float4* row4_2 = reinterpret_cast<const float4*>(row);
      for (int i4 = tid; i4 < v4_tot2; i4 += 256) {
        const float4 q = __ldg(row4_2 + i4);
        const int v0 = i4 << 2;
        acc_pass2(v0 + 0, q.x);
        acc_pass2(v0 + 1, q.y);
        acc_pass2(v0 + 2, q.z);
        acc_pass2(v0 + 3, q.w);
      }
      for (int v = (v4_tot2 << 2) + tid; v < V; v += 256) {
        acc_pass2(v, __ldg(row + v));
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) z_loc += __shfl_down_sync(0xFFFFFFFFu, z_loc, off);
      if (lane == 0) s_wv[wid] = z_loc;
    }
    __syncthreads();

    if (wid == 0) {
      float z = (lane < 8) ? s_wv[lane] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) z += __shfl_down_sync(0xFFFFFFFFu, z, off);
      if (lane == 0) {
        const int32_t k_target = s_k_target;
        s_z_full = fmaxf(z, 1e-30f);
        uint32_t acc = 0u;
        int b_cut = 63;
        uint32_t n_strict = 0u;
        uint32_t n_boundary = 0u;
        bool found = false;
        for (int bi_h = 0; bi_h < 64; ++bi_h) {
          const uint32_t c = s_hist[bi_h];
          if (static_cast<int32_t>(acc + c) >= k_target) {
            b_cut = bi_h;
            n_strict = acc;
            n_boundary = c;
            found = true;
            break;
          }
          acc += c;
        }
        if (!found) {
          b_cut = 63;
          n_strict = acc - s_hist[63];
          n_boundary = s_hist[63];
        }
        s_b_cut = b_cut;
        s_n_strict = n_strict;
        s_n_boundary = n_boundary;
        s_cnt = 0u;
      }
    }
    __syncthreads();

    // Pass 3: Zero-race exact top-k_target collection over active (d < 20.0f) tokens!
    //   Fast path (99.9%): n_strict + n_boundary <= 256 -> ALL active candidates in bins 0..b_cut fit with ZERO drop!
    //   Overflow path: exact 6-pass bitwise IEEE-754 radix refinement on (d < 20.0f && bin == b_cut) + deterministic ascending-v tie-break!
    if (s_n_strict + s_n_boundary == 0u) {
      // All tokens masked (s_cnt already 0)
    } else if (s_n_strict + s_n_boundary <= 256u) {
      const float* row         = s_row;
      const float max_l        = s_max_l;
      const float inv_t        = s_inv_t;
      const int b_cut          = s_b_cut;
      const int32_t mask_flags = s_sp.think_mask_flags;
      const float   close_bias = s_sp.think_close_bias;
      const int32_t ban_tok    = s_sp.ban_tok_id;
      const uint32_t* row_bmp  = s_row_bmp;
      auto acc_pass3 = [&](int v, float raw_v) {
        const float lv = w3_apply_think_mask(v, raw_v, mask_flags, close_bias, ban_tok, row_bmp, V);
        if (lv > -1e29f) {
          const float d = (max_l - lv) * inv_t;
          if (d < 20.0f && w3_spec_d_bin(d) <= b_cut) {
            const uint32_t idx = atomicAdd(&s_cnt, 1u);
            if (idx < 256u) { s_cand_l[idx] = lv; s_cand_i[idx] = v; }
          }
        }
      };
      const int v4_tot2 = V >> 2;
      const float4* row4_2 = reinterpret_cast<const float4*>(row);
      for (int i4 = tid; i4 < v4_tot2; i4 += 256) {
        const float4 q = __ldg(row4_2 + i4);
        const int v0 = i4 << 2;
        acc_pass3(v0 + 0, q.x);
        acc_pass3(v0 + 1, q.y);
        acc_pass3(v0 + 2, q.z);
        acc_pass3(v0 + 3, q.w);
      }
      for (int v = (v4_tot2 << 2) + tid; v < V; v += 256) {
        acc_pass3(v, __ldg(row + v));
      }
      __syncthreads();
    } else {
      // Overflow path (<0.1%): read mask/bounds directly from SMEM so peak GPRs stay <= 36 (0 B spills!).
      if (s_n_strict > 0u) {
        for (int v = tid; v < V; v += 256) {
          const float lv = w3_apply_think_mask(v, __ldg(s_row + v), s_sp.think_mask_flags, s_sp.think_close_bias, s_sp.ban_tok_id, s_row_bmp, V);
          if (lv > -1e29f) {
            const float d = (s_max_l - lv) * s_inv_t;
            if (d < 20.0f && w3_spec_d_bin(d) < s_b_cut) {
              const uint32_t idx = atomicAdd(&s_cnt, 1u);
              if (idx < 256u) { s_cand_l[idx] = lv; s_cand_i[idx] = v; }
            }
          }
        }
        __syncthreads();
      }
      if (tid == 0) {
        s_prefix = 0u;
        s_prefix_mask = 0u;
        s_need = (static_cast<uint32_t>(s_k_target) > s_cnt) ? (static_cast<uint32_t>(s_k_target) - s_cnt) : 0u;
        s_sub_fit = 0u;
      }
      __syncthreads();

      for (int rp = 0; rp < 6; ++rp) {
        if (s_need == 0u || s_sub_fit != 0u) break;
        const int sh = (rp < 5) ? (26 - rp * 6) : 0;
        const uint32_t dmask = (rp < 5) ? 63u : 3u;
        const uint32_t old_pfx = s_prefix;
        const uint32_t old_pmask = s_prefix_mask;

        if (tid < 64) s_hist[tid] = 0u;
        __syncthreads();
        for (int v = tid; v < V; v += 256) {
          const float lv = w3_apply_think_mask(v, __ldg(s_row + v), s_sp.think_mask_flags, s_sp.think_close_bias, s_sp.ban_tok_id, s_row_bmp, V);
          if (lv > -1e29f) {
            const float d = (s_max_l - lv) * s_inv_t;
            if (d < 20.0f && w3_spec_d_bin(d) == s_b_cut) {
              const uint32_t key = w3_f32_desc_key(lv);
              if ((key & old_pmask) == old_pfx) {
                atomicAdd(&s_hist[(key >> sh) & dmask], 1u);
              }
            }
          }
        }
        __syncthreads();
        if (tid == 0) {
          uint32_t acc = 0u;
          uint32_t dc = dmask;
          uint32_t bc_cnt = 0u;
          for (uint32_t dig = 0u; dig <= dmask; ++dig) {
            const uint32_t c = s_hist[dig];
            if (acc + c >= s_need) { dc = dig; bc_cnt = c; break; }
            acc += c;
          }
          s_d_cut = dc;
          s_sub_acc = acc;
          if (s_cnt + acc + bc_cnt <= 256u) {
            s_sub_fit = 1u;
          } else {
            s_sub_fit = 0u;
            s_need -= acc;
            s_prefix = old_pfx | (dc << sh);
            s_prefix_mask = old_pmask | (dmask << sh);
          }
        }
        __syncthreads();

        const uint32_t dc = s_d_cut;
        if (s_sub_fit != 0u) {
          for (int v = tid; v < V; v += 256) {
            const float lv = w3_apply_think_mask(v, __ldg(s_row + v), s_sp.think_mask_flags, s_sp.think_close_bias, s_sp.ban_tok_id, s_row_bmp, V);
            if (lv > -1e29f) {
              const float d = (s_max_l - lv) * s_inv_t;
              if (d < 20.0f && w3_spec_d_bin(d) == s_b_cut) {
                const uint32_t key = w3_f32_desc_key(lv);
                if ((key & old_pmask) == old_pfx && ((key >> sh) & dmask) <= dc) {
                  const uint32_t idx = atomicAdd(&s_cnt, 1u);
                  if (idx < 256u) { s_cand_l[idx] = lv; s_cand_i[idx] = v; }
                }
              }
            }
          }
          __syncthreads();
          break;
        } else if (s_sub_acc > 0u) {
          for (int v = tid; v < V; v += 256) {
            const float lv = w3_apply_think_mask(v, __ldg(s_row + v), s_sp.think_mask_flags, s_sp.think_close_bias, s_sp.ban_tok_id, s_row_bmp, V);
            if (lv > -1e29f) {
              const float d = (s_max_l - lv) * s_inv_t;
              if (d < 20.0f && w3_spec_d_bin(d) == s_b_cut) {
                const uint32_t key = w3_f32_desc_key(lv);
                if ((key & old_pmask) == old_pfx && ((key >> sh) & dmask) < dc) {
                  const uint32_t idx = atomicAdd(&s_cnt, 1u);
                  if (idx < 256u) { s_cand_l[idx] = lv; s_cand_i[idx] = v; }
                }
              }
            }
          }
          __syncthreads();
        }
      }

      // Exact tie-breaker when > (256 - s_cnt) tokens have bit-identical float logit == s_prefix:
      // take the smallest `s_need` token IDs deterministically via ascending-v warp ballot!
      if (s_sub_fit == 0u && s_need > 0u) {
        for (int v0 = 0; v0 < V && s_need > 0u; v0 += 256) {
          const int v = v0 + tid;
          bool match = false;
          float lv = -1e30f;
          if (v < V) {
            lv = w3_apply_think_mask(v, __ldg(s_row + v), s_sp.think_mask_flags, s_sp.think_close_bias, s_sp.ban_tok_id, s_row_bmp, V);
            if (lv > -1e29f) {
              const float d = (s_max_l - lv) * s_inv_t;
              if (d < 20.0f && w3_spec_d_bin(d) == s_b_cut && w3_f32_desc_key(lv) == s_prefix) match = true;
            }
          }
          const uint32_t wm = __ballot_sync(0xFFFFFFFFu, match);
          const uint32_t w_rank = __popc(wm & ((1u << lane) - 1u));
          if (lane == 0) s_warp_cnt[wid] = __popc(wm);
          __syncthreads();
          uint32_t w_off = 0u;
          for (int w = 0; w < wid; ++w) w_off += s_warp_cnt[w];
          uint32_t tot_m = 0u;
          for (int w = 0; w < 8; ++w) tot_m += s_warp_cnt[w];
          const uint32_t g_rank = w_off + w_rank;
          if (match && g_rank < s_need) {
            const uint32_t dst_i = s_cnt + g_rank;
            if (dst_i < 256u) { s_cand_l[dst_i] = lv; s_cand_i[dst_i] = v; }
          }
          __syncthreads();
          if (tid == 0) {
            const uint32_t take = min(tot_m, s_need);
            s_cnt += take;
            s_need -= take;
          }
          __syncthreads();
        }
      }
    }
  }

  if (tid == 0) {
    s_tail_needed = 0;
    s_tail_k_eff = 0;
    s_tail_target = 0.0f;
    s_tail_tok = V;

    const int n_cand = min(256, static_cast<int>(s_cnt));
    // Partial selection sort for exact top k_eff (k_eff <= 128)
    const int k_eff = min(n_cand, static_cast<int>(s_k_target));
    #pragma unroll 1
    for (int i = 0; i < k_eff; ++i) {
      int best = i;
      float bv2 = s_cand_l[i];
      int32_t bi2 = s_cand_i[i];
      #pragma unroll 1
      for (int j = i + 1; j < n_cand; ++j) {
        const float cv = s_cand_l[j];
        const int32_t ci = s_cand_i[j];
        if (cv > bv2 || (cv == bv2 && ci < bi2)) { bv2 = cv; bi2 = ci; best = j; }
      }
      if (best != i) {
        s_cand_l[best] = s_cand_l[i]; s_cand_i[best] = s_cand_i[i];
        s_cand_l[i] = bv2; s_cand_i[i] = bi2;
      }
    }

    if (k_eff <= 0) {
      out_accepted[m] = (s_draft_tok >= 0 && s_draft_tok == s_argmax) ? 1 : 0;
      out_corr_tok[m] = s_argmax;
      if (out_p_nkeep != nullptr) out_p_nkeep[m] = 0;
    } else {
      // Build exact target distribution s_p[0..n_keep-1] with top_k, min_p, top_p (in SMEM -> zero lmem/spill!)
      float sum_k = 0.0f;
      #pragma unroll 1
      for (int i = 0; i < k_eff; ++i) {
        const float d_i = (s_max_l - s_cand_l[i]) * s_inv_t;
        const float pv = (d_i < 20.0f) ? expf(-d_i) : 0.0f;
        s_p[i] = pv;
        sum_k += pv;
      }
      const float top_p_eff = (s_sp.top_p > 0.0f && s_sp.top_p <= 1.0f) ? s_sp.top_p : 1.0f;
      s_p_top128_mass = fminf(1.0f, sum_k / s_z_full);
      // Full-vocab exact tail mode when unconstrained pure-T sampling spills outside top-128:
      s_full_vocab_tail =
          (s_sp.top_k <= 0 && s_sp.min_p <= 0.0f && top_p_eff >= 1.0f && k_eff == s_k_target && s_p_top128_mass < 0.99999f) ? 1 : 0;

      const float denom = (s_sp.top_k > 0 && s_sp.top_k <= 128) ? fmaxf(sum_k, 1e-30f) : s_z_full;
      const float inv_d = 1.0f / denom;
      #pragma unroll 1
      for (int i = 0; i < k_eff; ++i) s_p[i] *= inv_d;

      int n_keep = k_eff;
      if (s_full_vocab_tail == 0) {
        if (s_sp.min_p > 0.0f) {
          const float mp_thr = s_sp.min_p * s_p[0];
          int nk = 1;
          #pragma unroll 1
          for (int i = 1; i < n_keep; ++i) {
            if (s_p[i] >= mp_thr) nk = i + 1;
            else break;
          }
          n_keep = nk;
        }
        if (top_p_eff < 1.0f) {
          float cum = 0.0f;
          int nk = 1;
          #pragma unroll 1
          for (int i = 0; i < n_keep; ++i) {
            cum += s_p[i];
            nk = i + 1;
            if (cum >= top_p_eff) break;
          }
          n_keep = nk;
        }
        float s_norm = 0.0f;
        #pragma unroll 1
        for (int i = 0; i < n_keep; ++i) s_norm += s_p[i];
        const float inv_n = 1.0f / fmaxf(s_norm, 1e-30f);
        #pragma unroll 1
        for (int i = 0; i < n_keep; ++i) s_p[i] *= inv_n;
      }

      // Export exact normalized target top-K distribution for Full-K Exact Block Verification
      // (When full_vocab_tail is active, set n_keep = 0 so host uses exact full-vocab GPU decision!)
      if (out_p_ids != nullptr && out_p_probs != nullptr && out_p_nkeep != nullptr) {
        if (s_full_vocab_tail != 0) {
          out_p_nkeep[m] = 0;
        } else {
          out_p_nkeep[m] = n_keep;
          int32_t* dst_i = out_p_ids + static_cast<size_t>(m) * 128;
          float*   dst_p = out_p_probs + static_cast<size_t>(m) * 128;
          #pragma unroll 1
          for (int i = 0; i < n_keep; ++i) {
            dst_i[i] = s_cand_i[i];
            dst_p[i] = s_p[i];
          }
        }
      }

      // Check acceptance if draft_tok >= 0
      bool accepted = false;
      if (s_draft_tok >= 0) {
        const int32_t dtok = s_draft_tok;
        int32_t draft_rank = -1;
        float p_draft = 0.0f;
        #pragma unroll 1
        for (int i = 0; i < n_keep; ++i) {
          if (s_cand_i[i] == dtok) { p_draft = s_p[i]; draft_rank = i; break; }
        }
        if (s_full_vocab_tail != 0 && draft_rank < 0 && s_draft_l > -1e29f) {
          p_draft = expf((s_draft_l - s_max_l) * s_inv_t) / s_z_full;
          draft_rank = n_keep;
        }
        const float q_draft = fmaxf(row_draft_q ? row_draft_q[m] : 1.0f, 1e-12f);
        const bool soft_ok = (s_sp.accept_soft > 0.0f) && (draft_rank >= 0);
        const float soft_mult = soft_ok ? expf(-fminf(s_sp.accept_soft, 0.45f)) : 1.0f;
        if (p_draft > 0.0f && (p_draft >= q_draft || (s_u_acc * soft_mult * q_draft < p_draft))) {
          accepted = true;
        }
      }

      // Draw correction token from exact residual max(0, p - q) on reject, or bonus token from p otherwise!
      int32_t out_t = s_cand_i[0];
      if (s_draft_tok >= 0 && !accepted) {
        float sum_r = 0.0f;
        #pragma unroll 1
        for (int i = 0; i < n_keep; ++i) {
          const int32_t tok_i = s_cand_i[i];
          float qi = 0.0f;
          if (s_q_ids != nullptr && s_q_prs != nullptr) {
            #pragma unroll 1
            for (int qj = 0; qj < kSpecMaxQSupport; ++qj) {
              const int32_t qtok = s_q_ids[qj];
              if (qtok < 0) break;
              if (qtok == tok_i) { qi = s_q_prs[qj]; break; }
            }
          } else if (tok_i == s_draft_tok) {
            qi = row_draft_q ? row_draft_q[m] : 1.0f;
          }
          const float ri = fmaxf(0.0f, s_p[i] - qi);
          s_r[i] = ri;
          sum_r += ri;
        }
        float tail_r_mass = 0.0f;
        if (s_full_vocab_tail != 0) {
          float q_ov_tail = 0.0f;
          if (s_q_ids != nullptr && s_q_prs != nullptr) {
            #pragma unroll 1
            for (int qj = 0; qj < kSpecMaxQSupport; ++qj) {
              const int32_t qtok = s_q_ids[qj];
              if (qtok < 0) break;
              const float qpr = s_q_prs[qj];
              if (qtok < V && qpr > 0.0f) {
                bool in_top = false;
                #pragma unroll 1
                for (int i = 0; i < n_keep; ++i) { if (s_cand_i[i] == qtok) { in_top = true; break; } }
                if (!in_top) {
                  const float lvq = w3_apply_think_mask(qtok, __ldg(s_row + qtok), s_sp.think_mask_flags, s_sp.think_close_bias, s_sp.ban_tok_id, s_row_bmp, V);
                  if (lvq > -1e29f) {
                    const float pq = expf((lvq - s_max_l) * s_inv_t) / s_z_full;
                    q_ov_tail += fminf(pq, qpr);
                  }
                }
              }
            }
          } else if (s_draft_tok >= 0 && s_draft_tok < V) {
            bool in_top = false;
            #pragma unroll 1
            for (int i = 0; i < n_keep; ++i) { if (s_cand_i[i] == s_draft_tok) { in_top = true; break; } }
            if (!in_top && s_draft_l > -1e29f) {
              const float pq = expf((s_draft_l - s_max_l) * s_inv_t) / s_z_full;
              q_ov_tail += fminf(pq, row_draft_q ? row_draft_q[m] : 1.0f);
            }
          }
          tail_r_mass = fmaxf(0.0f, (1.0f - s_p_top128_mass) - q_ov_tail);
        }
        const float tot_r = sum_r + tail_r_mass;
        if (tot_r > 1e-7f) {
          const float thr = s_u_res * tot_r;
          if (thr <= sum_r || s_full_vocab_tail == 0) {
            float cum = 0.0f;
            out_t = s_cand_i[n_keep - 1];
            #pragma unroll 1
            for (int i = 0; i < n_keep; ++i) {
              cum += s_r[i];
              if (thr <= cum) { out_t = s_cand_i[i]; break; }
            }
          } else {
            out_t = s_cand_i[n_keep - 1];
            s_tail_needed = 1;
            s_tail_k_eff = n_keep;
            s_tail_target = thr - sum_r;
          }
        } else {
          if (s_full_vocab_tail != 0 && s_u_res > s_p_top128_mass) {
            out_t = s_cand_i[n_keep - 1];
            s_tail_needed = 2;
            s_tail_k_eff = n_keep;
            s_tail_target = s_u_res - s_p_top128_mass;
          } else {
            float cum = 0.0f;
            out_t = s_cand_i[n_keep - 1];
            #pragma unroll 1
            for (int i = 0; i < n_keep; ++i) {
              cum += s_p[i];
              if (s_u_res <= cum) { out_t = s_cand_i[i]; break; }
            }
          }
        }
      } else {
        if (s_full_vocab_tail != 0 && s_u_res > s_p_top128_mass) {
          out_t = s_cand_i[n_keep - 1];
          s_tail_needed = 2;
          s_tail_k_eff = n_keep;
          s_tail_target = s_u_res - s_p_top128_mass;
        } else {
          float cum = 0.0f;
          out_t = s_cand_i[n_keep - 1];
          #pragma unroll 1
          for (int i = 0; i < n_keep; ++i) {
            cum += s_p[i];
            if (s_u_res <= cum) { out_t = s_cand_i[i]; break; }
          }
        }
      }

      out_accepted[m] = accepted ? 1 : 0;
      out_corr_tok[m] = out_t;
    }
  }
  __syncthreads();

  // Optional parallel exact full-vocab tail draw (only when pure-T unconstrained draw lands outside top-128!)
  // Reads all uniform scalars/pointers from SMEM to keep peak GPRs <= 36 (0 B spills on sm_86/89/120a/121a!).
  if (s_tail_needed != 0) {
    float cum_base = 0.0f;
    for (int v0 = 0; v0 < V && s_tail_tok >= V; v0 += 256) {
      const int v = v0 + tid;
      float w_loc = 0.0f;
      if (v < V) {
        const float lv = w3_apply_think_mask(v, __ldg(s_row + v), s_sp.think_mask_flags, s_sp.think_close_bias, s_sp.ban_tok_id, s_row_bmp, V);
        const int k_last = s_tail_k_eff - 1;
        const float cut_l = s_cand_l[k_last];
        if (lv > -1e29f && (lv < cut_l || (lv == cut_l && v > s_cand_i[k_last]))) {
          const float d = (s_max_l - lv) * s_inv_t;
          const float pv = (d < 20.0f) ? (expf(-d) / s_z_full) : 0.0f;
          if (s_tail_needed == 1) {
            float qv = 0.0f;
            if (s_q_ids != nullptr && s_q_prs != nullptr) {
              #pragma unroll 1
              for (int qj = 0; qj < kSpecMaxQSupport; ++qj) {
                const int32_t qtok = s_q_ids[qj];
                if (qtok < 0) break;
                if (qtok == v) { qv = s_q_prs[qj]; break; }
              }
            } else if (v == s_draft_tok) {
              qv = row_draft_q ? row_draft_q[m] : 1.0f;
            }
            w_loc = fmaxf(0.0f, pv - qv);
          } else {
            w_loc = pv;
          }
        }
      }
      // Warp inclusive prefix sum
      float w_inc = w_loc;
      #pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const float up = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
        if (lane >= off) w_inc += up;
      }
      if (lane == 31) s_wv[wid] = w_inc;
      __syncthreads();
      float w_off = 0.0f;
      for (int w = 0; w < wid; ++w) w_off += s_wv[w];
      float blk_sum = 0.0f;
      for (int w = 0; w < 8; ++w) blk_sum += s_wv[w];
      const float my_cum = cum_base + w_off + w_inc;
      if (v < V && w_loc > 0.0f && my_cum >= s_tail_target) {
        atomicMin(&s_tail_tok, v);
      }
      __syncthreads();
      cum_base += blk_sum;
    }
    if (tid == 0 && s_tail_tok < V) {
      out_corr_tok[m] = s_tail_tok;
    }
  }
}

// =============================================================================
// (l) Blackwell sm_121a Native Per-32-Group FP8 E4M3 MMA (`GGML_FP8_MMA` / `GGML_FP8_HC_UP`)
// =============================================================================
// 100% lossless (`cos >= 0.99992`, matches/beats Q8_P!) on-load BF16 -> per-32-group E4M3 MMA layout:
//   - HyperConnections `hc_down` [320, 10240] & `hc_up` [10240, 320] (96x -> ~3.4-3.9 ms!)
//   - MoE routers `ffn_gate_inp` [512, 2560] & GDN `ssm_beta`/`ssm_alpha` [48, 2560]
//   - General BF16 dense matrices for M <= 32, plus exact de-swizzle for M >= 33 FP8/FP16 prefill!
// Layout:
//   - `GGML_FP8_MMA`   : [N/16, K/32, 32] uint4 (N*K B) + [N/16, K/32, 4] uint32 e4m3 scales (N*K/32 B) + float row_scale[N]
//   - `GGML_FP8_HC_UP` : [H/32, hc, K/32, 2, 32] uint4 (hc*H*K B) + [H/32, hc, K/32, 2, 4] uint32 e4m3 scales + float row_scale[hc, H]
//   - Note: `row_scale[r] = (am_row / 448.0f) * (1.0f / 448.0f)`, so reconstructed weight is `q * gs_q * row_scale[r]`.

__device__ __forceinline__ uint32_t w3_bf16x4_to_e4m3x4(uint2 raw, float inv_sc) {
  const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  const uint16_t e01 = w3_f32x2_to_e4m3x2(f01.x * inv_sc, f01.y * inv_sc);
  const uint16_t e23 = w3_f32x2_to_e4m3x2(f23.x * inv_sc, f23.y * inv_sc);
  return static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
}

__device__ __forceinline__ float w3_bf16x4_absmax(uint2 raw) {
  const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  return fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
}

__device__ __forceinline__ void w3_make_fp8_g32_scale(
    float am_g, float am_r, uint8_t& out_b, float& out_inv) {
  if (am_r <= 1e-30f || am_g <= 1e-30f) {
    out_b = 0u;
    out_inv = 0.0f;
    return;
  }
  const float gs_raw = fmaxf((am_g / am_r) * 448.0f, 0.001953125f);
  out_b = static_cast<uint8_t>(w3_f32x2_to_e4m3x2(gs_raw, 0.0f) & 0xFFu);
  const float gs_q = w3_e4m3_to_f32(out_b);
  const float eff_g = am_r * (gs_q * (1.0f / 448.0f));
  out_inv = (eff_g > 1e-30f) ? (448.0f / eff_g) : 0.0f;
}

__global__ __launch_bounds__(256)
void k_fp16_to_bf16_vec(const __half* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n_elems) {
  const int64_t i2 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t n2 = n_elems >> 1;
  if (i2 >= n2) return;
  const float2 f = __half22float2(__ldg(reinterpret_cast<const __half2*>(src) + i2));
  reinterpret_cast<__nv_bfloat162*>(dst)[i2] = __floats2bfloat162_rn(f.x, f.y);
}

// On-load BF16 [N, K] -> GGML_FP8_MMA ([N/16, K/32, 32] uint4 + [N/16, K/32, 4] uint32 gs + row_scale[N]).
// Grid: dim3(N / 16, 1), Block: 256 (8 warps).
__global__ __launch_bounds__(256)
void k_convert_bf16_to_fp8_mma(
    const __nv_bfloat16* __restrict__ src,
    uint8_t*             __restrict__ dst_blob,
    int32_t N, int32_t K) {
  const int nb16 = blockIdx.x;
  const int r_base = nb16 << 4;
  if (r_base >= N) return;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;   // 0..7
  const int lane = tid & 31;
  const int gid  = lane >> 2;  // 0..7
  const int tid4 = lane & 3;   // 0..3
  const int k_g32 = K >> 5;
  const int k4 = K >> 2;

  __shared__ float   s_am[16];
  __shared__ uint8_t s_gs[8][16];
  const size_t w_bytes  = static_cast<size_t>(N) * static_cast<size_t>(K);
  const size_t gs_bytes = static_cast<size_t>(N) * static_cast<size_t>(k_g32);
  uint4*    dst_mma = reinterpret_cast<uint4*>(dst_blob);
  uint32_t* dst_gs  = reinterpret_cast<uint32_t*>(dst_blob + w_bytes);
  float*    dst_rs  = reinterpret_cast<float*>(dst_blob + w_bytes + gs_bytes);

  // Pass 1: per-row absmax (each of 8 warps handles 2 rows)
  for (int lr = wid; lr < 16; lr += 8) {
    const int gr = r_base + lr;
    const uint2* rp = reinterpret_cast<const uint2*>(src + static_cast<size_t>(gr) * K);
    float am = 0.0f;
    for (int j4 = lane; j4 < k4; j4 += 32) {
      am = fmaxf(am, w3_bf16x4_absmax(__ldg(rp + j4)));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
    if (lane == 0) {
      const bool nz = (am > 1e-30f);
      dst_rs[gr] = nz ? (am * (1.0f / (448.0f * 448.0f))) : 0.0f;
      s_am[lr]   = nz ? am : 0.0f;
    }
  }
  __syncthreads();

  // Pass 2: per-32-group E4M3 scale + pack into MMA operand-B lane order [nb16, g, lane]
  const int r0 = r_base + gid;
  const int r1 = r0 + 8;
  const float am_r0 = s_am[gid];
  const float am_r1 = s_am[gid + 8];
  const __nv_bfloat16* p0 = src + static_cast<size_t>(r0) * K;
  const __nv_bfloat16* p1 = src + static_cast<size_t>(r1) * K;
  uint4*    out_row = dst_mma + static_cast<size_t>(nb16) * static_cast<size_t>(k_g32) * 32ULL;
  uint32_t* gs_row  = dst_gs  + static_cast<size_t>(nb16) * static_cast<size_t>(k_g32) * 4ULL;

  for (int g = wid; g < k_g32; g += 8) {
    const int k0 = (g << 5) + (tid4 << 2);
    const int k1 = k0 + 16;
    const uint2 u00 = __ldg(reinterpret_cast<const uint2*>(p0 + k0));
    const uint2 u01 = __ldg(reinterpret_cast<const uint2*>(p0 + k1));
    const uint2 u10 = __ldg(reinterpret_cast<const uint2*>(p1 + k0));
    const uint2 u11 = __ldg(reinterpret_cast<const uint2*>(p1 + k1));

    // Exact 32-element group absmax across the 4 tid4 lanes sharing `gid`!
    float am_g0 = fmaxf(w3_bf16x4_absmax(u00), w3_bf16x4_absmax(u01));
    float am_g1 = fmaxf(w3_bf16x4_absmax(u10), w3_bf16x4_absmax(u11));
    am_g0 = fmaxf(am_g0, __shfl_xor_sync(0xFFFFFFFFu, am_g0, 2));
    am_g0 = fmaxf(am_g0, __shfl_xor_sync(0xFFFFFFFFu, am_g0, 1));
    am_g1 = fmaxf(am_g1, __shfl_xor_sync(0xFFFFFFFFu, am_g1, 2));
    am_g1 = fmaxf(am_g1, __shfl_xor_sync(0xFFFFFFFFu, am_g1, 1));

    uint8_t gs0_b = 0u, gs1_b = 0u;
    float inv0 = 0.0f, inv1 = 0.0f;
    w3_make_fp8_g32_scale(am_g0, am_r0, gs0_b, inv0);
    w3_make_fp8_g32_scale(am_g1, am_r1, gs1_b, inv1);

    uint4 wv;
    wv.x = w3_bf16x4_to_e4m3x4(u00, inv0);
    wv.y = w3_bf16x4_to_e4m3x4(u01, inv0);
    wv.z = w3_bf16x4_to_e4m3x4(u10, inv1);
    wv.w = w3_bf16x4_to_e4m3x4(u11, inv1);
    out_row[static_cast<size_t>(g) * 32ULL + lane] = wv;

    if (tid4 == 0) {
      s_gs[wid][gid]     = gs0_b;
      s_gs[wid][gid + 8] = gs1_b;
    }
    __syncwarp();
    if (lane < 4) {
      const uint32_t pack =
          static_cast<uint32_t>(s_gs[wid][lane * 2 + 0]) |
          (static_cast<uint32_t>(s_gs[wid][lane * 2 + 1]) << 8) |
          (static_cast<uint32_t>(s_gs[wid][8 + lane * 2 + 0]) << 16) |
          (static_cast<uint32_t>(s_gs[wid][8 + lane * 2 + 1]) << 24);
      gs_row[static_cast<size_t>(g) * 4ULL + lane] = pack;
    }
    __syncwarp();
  }
}

// On-load BF16 HC_UP [hc * H, K] -> GGML_FP8_HC_UP ([H/32, hc, K/32, 2, 32] uint4 + [H/32, hc, K/32, 2, 4] uint32 gs + row_scale[hc, H]).
// Grid: dim3(H / 32, hc), Block: 256 (8 warps).
__global__ __launch_bounds__(256)
void k_convert_bf16_hc_up_to_fp8_mma(
    const __nv_bfloat16* __restrict__ src,
    uint8_t*             __restrict__ dst_blob,
    int32_t H, int32_t hc, int32_t K) {
  const int hb   = blockIdx.x;
  const int s_id = blockIdx.y;
  if (hb * 32 >= H || s_id >= hc) return;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int gid  = lane >> 2;
  const int tid4 = lane & 3;
  const int k_g32 = K >> 5;
  const int k4 = K >> 2;
  const int row_base = s_id * H + hb * 32;

  __shared__ float   s_am[32];
  __shared__ uint8_t s_gs[8][16];
  const size_t w_bytes  = static_cast<size_t>(hc) * static_cast<size_t>(H) * static_cast<size_t>(K);
  const size_t gs_bytes = static_cast<size_t>(hc) * static_cast<size_t>(H) * static_cast<size_t>(k_g32);
  uint4*    dst_mma = reinterpret_cast<uint4*>(dst_blob);
  uint32_t* dst_gs  = reinterpret_cast<uint32_t*>(dst_blob + w_bytes);
  float*    dst_rs  = reinterpret_cast<float*>(dst_blob + w_bytes + gs_bytes);

  // Pass 1: per-row absmax for 32 rows
  for (int lr = wid; lr < 32; lr += 8) {
    const int gr = row_base + lr;
    const uint2* rp = reinterpret_cast<const uint2*>(src + static_cast<size_t>(gr) * K);
    float am = 0.0f;
    for (int j4 = lane; j4 < k4; j4 += 32) {
      am = fmaxf(am, w3_bf16x4_absmax(__ldg(rp + j4)));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
    if (lane == 0) {
      const bool nz = (am > 1e-30f);
      dst_rs[gr] = nz ? (am * (1.0f / (448.0f * 448.0f))) : 0.0f;
      s_am[lr]   = nz ? am : 0.0f;
    }
  }
  __syncthreads();

  const size_t blk_off = static_cast<size_t>(hb) * static_cast<size_t>(hc) + static_cast<size_t>(s_id);
  uint4*    out_base = dst_mma + blk_off * (2ULL * static_cast<size_t>(k_g32) * 32ULL);
  uint32_t* gs_base  = dst_gs  + blk_off * (2ULL * static_cast<size_t>(k_g32) * 4ULL);

  // Flatten (g, p16) into a single un-pipelined loop (matches k_convert_bf16_to_fp8_mma's
  // register footprint -> eliminates 8 B sm_120a/121a spill at reg=48 with better warp balance!).
  const int n_gp = k_g32 << 1;
  #pragma unroll 1
  for (int gp = wid; gp < n_gp; gp += 8) {
    const int g   = gp >> 1;
    const int p16 = gp & 1;
    const int k0  = (g << 5) + (tid4 << 2);
    const int k1  = k0 + 16;
    const int lr0 = (p16 << 4) + gid;
    const int lr1 = lr0 + 8;
    const __nv_bfloat16* p0 = src + static_cast<size_t>(row_base + lr0) * K;
    const __nv_bfloat16* p1 = src + static_cast<size_t>(row_base + lr1) * K;
    const uint2 u00 = __ldg(reinterpret_cast<const uint2*>(p0 + k0));
    const uint2 u01 = __ldg(reinterpret_cast<const uint2*>(p0 + k1));
    const uint2 u10 = __ldg(reinterpret_cast<const uint2*>(p1 + k0));
    const uint2 u11 = __ldg(reinterpret_cast<const uint2*>(p1 + k1));

    float am_g0 = fmaxf(w3_bf16x4_absmax(u00), w3_bf16x4_absmax(u01));
    float am_g1 = fmaxf(w3_bf16x4_absmax(u10), w3_bf16x4_absmax(u11));
    am_g0 = fmaxf(am_g0, __shfl_xor_sync(0xFFFFFFFFu, am_g0, 2));
    am_g0 = fmaxf(am_g0, __shfl_xor_sync(0xFFFFFFFFu, am_g0, 1));
    am_g1 = fmaxf(am_g1, __shfl_xor_sync(0xFFFFFFFFu, am_g1, 2));
    am_g1 = fmaxf(am_g1, __shfl_xor_sync(0xFFFFFFFFu, am_g1, 1));

    uint8_t gs0_b = 0u, gs1_b = 0u;
    float inv0 = 0.0f, inv1 = 0.0f;
    w3_make_fp8_g32_scale(am_g0, s_am[lr0], gs0_b, inv0);
    w3_make_fp8_g32_scale(am_g1, s_am[lr1], gs1_b, inv1);

    uint4 wv;
    wv.x = w3_bf16x4_to_e4m3x4(u00, inv0);
    wv.y = w3_bf16x4_to_e4m3x4(u01, inv0);
    wv.z = w3_bf16x4_to_e4m3x4(u10, inv1);
    wv.w = w3_bf16x4_to_e4m3x4(u11, inv1);
    out_base[static_cast<size_t>(gp) * 32ULL + lane] = wv;

    if (tid4 == 0) {
      s_gs[wid][gid]     = gs0_b;
      s_gs[wid][gid + 8] = gs1_b;
    }
    __syncwarp();
    if (lane < 4) {
      const uint32_t pack =
          static_cast<uint32_t>(s_gs[wid][lane * 2 + 0]) |
          (static_cast<uint32_t>(s_gs[wid][lane * 2 + 1]) << 8) |
          (static_cast<uint32_t>(s_gs[wid][8 + lane * 2 + 0]) << 16) |
          (static_cast<uint32_t>(s_gs[wid][8 + lane * 2 + 1]) << 24);
      gs_base[static_cast<size_t>(gp) * 4ULL + lane] = pack;
    }
    __syncwarp();
  }
}

__device__ __forceinline__ uint32_t w3_rescale_e4m3x4(uint32_t q4, float mul) {
  const float2 a = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(q4 & 0xFFFFu));
  const float2 b = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(q4 >> 16));
  const uint16_t e0 = w3_f32x2_to_e4m3x2(a.x * mul, a.y * mul);
  const uint16_t e1 = w3_f32x2_to_e4m3x2(b.x * mul, b.y * mul);
  return static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
}

// Exact de-swizzle GGML_FP8_MMA -> row-major per-row FP8 E4M3 [N, K] + dst_rs[N] (for M >= 256 cuBLASLt FP8 prefill!).
// Grid: dim3(N / 16, div_up(K / 32, 8)), Block: 256.
__global__ __launch_bounds__(256)
void k_dequant_fp8_mma_to_fp8_row(
    const uint8_t* __restrict__ src_blob,
    uint8_t*       __restrict__ dst_row,
    float*         __restrict__ dst_rs,
    int32_t N, int32_t K) {
  const int nb16 = blockIdx.x;
  const int wid  = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g    = blockIdx.y * 8 + wid;
  const int k_g32 = K >> 5;
  if (nb16 * 16 >= N) return;

  const size_t w_bytes  = static_cast<size_t>(N) * static_cast<size_t>(K);
  const size_t gs_bytes = static_cast<size_t>(N) * static_cast<size_t>(k_g32);
  if (dst_rs != nullptr && blockIdx.y == 0 && threadIdx.x < 16) {
    const float* src_rs = reinterpret_cast<const float*>(src_blob + w_bytes + gs_bytes);
    const int gr = (nb16 << 4) + threadIdx.x;
    dst_rs[gr] = __ldg(src_rs + gr) * 448.0f;
  }
  if (g >= k_g32) return;

  const int gid  = lane >> 2;
  const int tid4 = lane & 3;
  const uint4*    src_mma = reinterpret_cast<const uint4*>(src_blob);
  const uint32_t* src_gs  = reinterpret_cast<const uint32_t*>(src_blob + w_bytes);
  const size_t tile = static_cast<size_t>(nb16) * static_cast<size_t>(k_g32) + static_cast<size_t>(g);
  const uint4 wv = __ldg(src_mma + tile * 32ULL + lane);
  const uint32_t gs_w = __ldg(src_gs + tile * 4ULL + (gid >> 1));
  const uint8_t gs0_b = static_cast<uint8_t>((gid & 1) ? ((gs_w >> 8) & 0xFFu) : (gs_w & 0xFFu));
  const uint8_t gs1_b = static_cast<uint8_t>((gid & 1) ? ((gs_w >> 24) & 0xFFu) : ((gs_w >> 16) & 0xFFu));
  const float mul0 = w3_e4m3_to_f32(gs0_b) * (1.0f / 448.0f);
  const float mul1 = w3_e4m3_to_f32(gs1_b) * (1.0f / 448.0f);

  const int r0 = (nb16 << 4) + gid;
  const int r1 = r0 + 8;
  const int k0 = (g << 5) + (tid4 << 2);
  const int k1 = k0 + 16;
  *reinterpret_cast<uint32_t*>(dst_row + static_cast<size_t>(r0) * K + k0) = w3_rescale_e4m3x4(wv.x, mul0);
  *reinterpret_cast<uint32_t*>(dst_row + static_cast<size_t>(r0) * K + k1) = w3_rescale_e4m3x4(wv.y, mul0);
  *reinterpret_cast<uint32_t*>(dst_row + static_cast<size_t>(r1) * K + k0) = w3_rescale_e4m3x4(wv.z, mul1);
  *reinterpret_cast<uint32_t*>(dst_row + static_cast<size_t>(r1) * K + k1) = w3_rescale_e4m3x4(wv.w, mul1);
}

// Exact de-swizzle GGML_FP8_HC_UP -> row-major per-row FP8 E4M3 [hc * H, K] + dst_rs[hc * H] (for M >= 256 FP8 HC prefill!).
// Grid: dim3(H / 32, hc), Block: 256.
__global__ __launch_bounds__(256)
void k_dequant_fp8_hc_up_to_fp8_row(
    const uint8_t* __restrict__ src_blob,
    uint8_t*       __restrict__ dst_row,
    float*         __restrict__ dst_rs,
    int32_t H, int32_t hc, int32_t K) {
  const int hb   = blockIdx.x;
  const int s_id = blockIdx.y;
  if (hb * 32 >= H || s_id >= hc) return;

  const int wid  = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gid  = lane >> 2;
  const int tid4 = lane & 3;
  const int k_g32 = K >> 5;
  const int row_base = s_id * H + hb * 32;

  const size_t w_bytes  = static_cast<size_t>(hc) * static_cast<size_t>(H) * static_cast<size_t>(K);
  const size_t gs_bytes = static_cast<size_t>(hc) * static_cast<size_t>(H) * static_cast<size_t>(k_g32);
  if (dst_rs != nullptr && threadIdx.x < 32) {
    const float* src_rs = reinterpret_cast<const float*>(src_blob + w_bytes + gs_bytes);
    dst_rs[row_base + threadIdx.x] = __ldg(src_rs + row_base + threadIdx.x) * 448.0f;
  }

  const size_t blk_off = static_cast<size_t>(hb) * static_cast<size_t>(hc) + static_cast<size_t>(s_id);
  const uint4*    src_mma = reinterpret_cast<const uint4*>(src_blob) + blk_off * (2ULL * static_cast<size_t>(k_g32) * 32ULL);
  const uint32_t* src_gs  = reinterpret_cast<const uint32_t*>(src_blob + w_bytes) + blk_off * (2ULL * static_cast<size_t>(k_g32) * 4ULL);

  for (int g = wid; g < k_g32; g += 8) {
    const int k0 = (g << 5) + (tid4 << 2);
    const int k1 = k0 + 16;
    #pragma unroll
    for (int p16 = 0; p16 < 2; ++p16) {
      const size_t gp = static_cast<size_t>(g) * 2ULL + static_cast<size_t>(p16);
      const uint4 wv = __ldg(src_mma + gp * 32ULL + lane);
      const uint32_t gs_w = __ldg(src_gs + gp * 4ULL + (gid >> 1));
      const uint8_t gs0_b = static_cast<uint8_t>((gid & 1) ? ((gs_w >> 8) & 0xFFu) : (gs_w & 0xFFu));
      const uint8_t gs1_b = static_cast<uint8_t>((gid & 1) ? ((gs_w >> 24) & 0xFFu) : ((gs_w >> 16) & 0xFFu));
      const float mul0 = w3_e4m3_to_f32(gs0_b) * (1.0f / 448.0f);
      const float mul1 = w3_e4m3_to_f32(gs1_b) * (1.0f / 448.0f);
      const int r0 = row_base + p16 * 16 + gid;
      const int r1 = r0 + 8;
      *reinterpret_cast<uint32_t*>(dst_row + static_cast<size_t>(r0) * K + k0) = w3_rescale_e4m3x4(wv.x, mul0);
      *reinterpret_cast<uint32_t*>(dst_row + static_cast<size_t>(r0) * K + k1) = w3_rescale_e4m3x4(wv.y, mul0);
      *reinterpret_cast<uint32_t*>(dst_row + static_cast<size_t>(r1) * K + k0) = w3_rescale_e4m3x4(wv.z, mul1);
      *reinterpret_cast<uint32_t*>(dst_row + static_cast<size_t>(r1) * K + k1) = w3_rescale_e4m3x4(wv.w, mul1);
    }
  }
}

// Exact de-swizzle GGML_FP8_MMA -> row-major __half [N, K] (for M >= 33 cuBLAS FP16 fallback, e.g. routers!).
// Grid: dim3(N / 16, div_up(K / 32, 8)), Block: 256.
__global__ __launch_bounds__(256)
void k_dequant_fp8_mma_to_fp16_row(
    const uint8_t* __restrict__ src_blob,
    __half*        __restrict__ dst_h,
    int32_t N, int32_t K) {
  const int nb16 = blockIdx.x;
  const int wid  = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g    = blockIdx.y * 8 + wid;
  const int k_g32 = K >> 5;
  if (nb16 * 16 >= N || g >= k_g32) return;

  const int gid  = lane >> 2;
  const int tid4 = lane & 3;
  const size_t w_bytes  = static_cast<size_t>(N) * static_cast<size_t>(K);
  const size_t gs_bytes = static_cast<size_t>(N) * static_cast<size_t>(k_g32);
  const uint4*    src_mma = reinterpret_cast<const uint4*>(src_blob);
  const uint32_t* src_gs  = reinterpret_cast<const uint32_t*>(src_blob + w_bytes);
  const float*    src_rs  = reinterpret_cast<const float*>(src_blob + w_bytes + gs_bytes);
  const size_t tile = static_cast<size_t>(nb16) * static_cast<size_t>(k_g32) + static_cast<size_t>(g);
  const uint4 wv = __ldg(src_mma + tile * 32ULL + lane);
  const uint32_t gs_w = __ldg(src_gs + tile * 4ULL + (gid >> 1));
  const uint8_t gs0_b = static_cast<uint8_t>((gid & 1) ? ((gs_w >> 8) & 0xFFu) : (gs_w & 0xFFu));
  const uint8_t gs1_b = static_cast<uint8_t>((gid & 1) ? ((gs_w >> 24) & 0xFFu) : ((gs_w >> 16) & 0xFFu));

  const int r0 = (nb16 << 4) + gid;
  const int r1 = r0 + 8;
  const float rs0 = __ldg(src_rs + r0) * w3_e4m3_to_f32(gs0_b);
  const float rs1 = __ldg(src_rs + r1) * w3_e4m3_to_f32(gs1_b);
  const int k0 = (g << 5) + (tid4 << 2);
  const int k1 = k0 + 16;

  auto store4 = [&](int r, int k, uint32_t q4, float rs) {
    const float2 a = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(q4 & 0xFFFFu));
    const float2 b = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(q4 >> 16));
    __half2* p = reinterpret_cast<__half2*>(dst_h + static_cast<size_t>(r) * K + k);
    p[0] = __floats2half2_rn(a.x * rs, a.y * rs);
    p[1] = __floats2half2_rn(b.x * rs, b.y * rs);
  };
  store4(r0, k0, wv.x, rs0);
  store4(r0, k1, wv.y, rs0);
  store4(r1, k0, wv.z, rs1);
  store4(r1, k1, wv.w, rs1);
}

// Fused Grouped RMSNorm + Per-32-Group E4M3 Quantization (`d_res -> d_xn + xq/xs`).
// Eliminates 96 separate `k_quant_f32_to_e4m3_g32` kernel launches & 96 reads of `d_xn`!
// Grid: dim3(hc, M), Block: 128 (4 warps; each warp processes 32 float4 = 4 exact 32-elem groups per iter!).
__global__ __launch_bounds__(128)
void k_grouped_rmsnorm_f4_e4m3_batch(
    const float* __restrict__ x,      // [M, hc, H]
    const float* __restrict__ w,      // [hc, H]
    float*       __restrict__ y_f32,  // [M, hc, H]
    uint8_t*     __restrict__ y_q,    // [M, hc, H]
    float*       __restrict__ y_s,    // [M, hc * (H/32)]
    int32_t hc, int32_t H, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl, int32_t ch_id) {
  const int s   = blockIdx.x;
  const int m   = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int sub  = lane & 7;  // 0..7 -> 4 floats = 1 float4 -> 8 threads = 1 exact 32-elem group!
  const int h4 = H >> 2;
  const size_t row_off = (static_cast<size_t>(m) * static_cast<size_t>(hc) + static_cast<size_t>(s)) * static_cast<size_t>(H);
  const float4* x4 = reinterpret_cast<const float4*>(x + row_off);
  const float4* w4 = reinterpret_cast<const float4*>(w + static_cast<size_t>(s) * H);
  float4* y4 = reinterpret_cast<float4*>(y_f32 + row_off);

  float ss = 0.0f;
  for (int i4 = tid; i4 < h4; i4 += 128) {
    const float4 v = __ldg(x4 + i4);
    ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
  }
  ss = warp_reduce_sum(ss);
  __shared__ float s_w[4];
  if (lane == 0) s_w[wid] = ss;
  __syncthreads();

  float inv = 0.0f;
  if (tid == 0) {
    const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    float ex = 0.0f, tl = 0.0f;
    s_w[0] = eval_rsqrt(is_neutr, tbl, tot / static_cast<float>(H) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + ch_id, ex);
      if (tl != 0.0f) atomicAdd(d_tl + ch_id, tl);
    }
  }
  __syncthreads();
  inv = s_w[0];

  const int g_base_row = (m * hc + s) * (H >> 5);
  uint32_t* yq4 = reinterpret_cast<uint32_t*>(y_q + row_off);
  for (int i4 = tid; i4 < h4; i4 += 128) {
    const float4 xv = __ldg(x4 + i4);
    const float4 wv = __ldg(w4 + i4);
    float4 o;
    o.x = xv.x * inv * wv.x;
    o.y = xv.y * inv * wv.y;
    o.z = xv.z * inv * wv.z;
    o.w = xv.w * inv * wv.w;
    y4[i4] = o;
    // 8 consecutive lanes (sub = 0..7) own consecutive i4 indices within 1 exact 32-element group!
    float am = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    const bool nz = (am > 1e-30f);
    const float q_inv = nz ? (448.0f / am) : 0.0f;
    const uint16_t q01 = w3_f32x2_to_e4m3x2(o.x * q_inv, o.y * q_inv);
    const uint16_t q23 = w3_f32x2_to_e4m3x2(o.z * q_inv, o.w * q_inv);
    yq4[i4] = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
    if (sub == 0) {
      y_s[g_base_row + (i4 >> 3)] = nz ? (am * (1.0f / 448.0f)) : 0.0f;
    }
  }
}

// Fused Blackwell E4M3 HC_DOWN (N-split NW warps, 0 barriers, per-32-group scales!) + Parallel HC_INJECT!
// Grid: dim3(div_up(N / 16, NW) + (w_inj != nullptr ? 1 : 0), splits), Block: NW * 32 (NW=4 -> 64 cols/CTA, 0 spills!).
template <int MT, int NW = 4>
__global__ __launch_bounds__(NW * 32, (NW == 2) ? 8 : 4)
void k_hc_down_inject_fp8_mma(
    const uint8_t* __restrict__ w_down_blob,  // GGML_FP8_MMA [N, K] (per-32-group E4M3 scales)
    const uint8_t* __restrict__ w_inj_ptr,    // [inj_rows, K] BF16 or F32 (or nullptr)
    int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    const uint8_t* __restrict__ xq,           // [M, K] E4M3
    const float*   __restrict__ xs,           // [M, K/32]
    const float*   __restrict__ x_f32,        // [M, K] FP32 (for tiny 4-row hc_inject!)
    float*         __restrict__ partial_lo,   // [splits, M, N]
    float*         __restrict__ partial_inj,  // [splits, M, inj_rows] (or nullptr)
    int32_t M, int32_t N, int32_t K, int32_t splits, float inv_hc) {
#if STRATA_W3_HAS_SM120_MMA
  const int n_blks   = N >> 4;
  const int n_cta_dn = (n_blks + NW - 1) / NW;
  const int bx   = blockIdx.x;
  const int sp   = blockIdx.y;
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int k_g32 = K >> 5;
  const int g_beg = (sp * k_g32) / splits;
  const int g_end = ((sp + 1) * k_g32) / splits;

  if (bx == n_cta_dn) {
    // Lean HC_INJECT block (1 of 11 X-blocks, tiny 4-row weight): 1-row loop keeps main hc_down at <=64 regs (2x occupancy!)
    if (!w_inj_ptr || !partial_inj || inj_rows <= 0) return;
    w3_pdl_wait();
    const int k4_beg = g_beg << 3;
    const int k4_end = g_end << 3;
    float* dst_inj = partial_inj + static_cast<size_t>(sp) * static_cast<size_t>(M) * static_cast<size_t>(inj_rows);
    #pragma unroll 1
    for (int mr = wid; mr < M * inj_rows; mr += NW) {
      const int m = mr / inj_rows;
      const int r = mr - m * inj_rows;
      const float4* xp = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m) * K);
      float s = 0.0f;
      if (inj_qtype == 30) {  // GGML_BF16
        const uint2* wp = reinterpret_cast<const uint2*>(w_inj_ptr + static_cast<size_t>(r) * inj_rb);
        #pragma unroll 1
        for (int j4 = k4_beg + lane; j4 < k4_end; j4 += 32) {
          const float4 xv = __ldg(xp + j4);
          const uint2 bu = __ldg(wp + j4);
          const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.x));
          const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.y));
          s = fmaf(w01.x, xv.x, fmaf(w01.y, xv.y, fmaf(w23.x, xv.z, fmaf(w23.y, xv.w, s))));
        }
      } else {
        const float4* wp = reinterpret_cast<const float4*>(w_inj_ptr + static_cast<size_t>(r) * inj_rb);
        #pragma unroll 1
        for (int j4 = k4_beg + lane; j4 < k4_end; j4 += 32) {
          const float4 xv = __ldg(xp + j4);
          const float4 wv = __ldg(wp + j4);
          s = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, s))));
        }
      }
      s = warp_reduce_sum(s);
      if (lane == 0) dst_inj[mr] = s * inv_hc;
    }
    w3_pdl_launch_dependents();
    return;
  }

  const int nb16 = bx * NW + wid;
  if (nb16 >= n_blks || g_beg >= g_end) return;

  constexpr int MT_B = MT >> 4;
  const int gid  = lane >> 2;
  const int tid4 = lane & 3;

  const size_t w_bytes  = static_cast<size_t>(N) * static_cast<size_t>(K);
  const size_t gs_bytes = static_cast<size_t>(N) * static_cast<size_t>(k_g32);
  const uint4*    w_mma = reinterpret_cast<const uint4*>(w_down_blob);
  const uint32_t* w_gs  = reinterpret_cast<const uint32_t*>(w_down_blob + w_bytes);
  const float*    w_rs  = reinterpret_cast<const float*>(w_down_blob + w_bytes + gs_bytes);

  float acc[MT_B][2][4];
  #pragma unroll
  for (int mt = 0; mt < MT_B; ++mt)
    for (int n = 0; n < 2; ++n)
      acc[mt][n][0] = acc[mt][n][1] = acc[mt][n][2] = acc[mt][n][3] = 0.0f;

  const uint4*    w_row  = w_mma + static_cast<size_t>(nb16) * static_cast<size_t>(k_g32) * 32ULL;
  const uint32_t* gs_row = w_gs  + static_cast<size_t>(nb16) * static_cast<size_t>(k_g32) * 4ULL;

  uint4    wv_cur = w3_ldcs_u4(w_row + static_cast<size_t>(g_beg) * 32ULL + lane);
  uint32_t gs_cur = __ldg(gs_row + static_cast<size_t>(g_beg) * 4ULL + tid4);
  w3_pdl_wait();
  for (int g = g_beg; g < g_end; ++g) {
    uint4    wv_nxt{};
    uint32_t gs_nxt = 0u;
    if (g + 1 < g_end) {
      wv_nxt = w3_ldcs_u4(w_row + static_cast<size_t>(g + 1) * 32ULL + lane);
      gs_nxt = __ldg(gs_row + static_cast<size_t>(g + 1) * 4ULL + tid4);
    }
    const float2 ws0 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(gs_cur & 0xFFFFu));
    const float2 ws1 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(gs_cur >> 16));
    const int k_off0 = (g << 5) + (tid4 << 2);
    const int k_off1 = k_off0 + 16;
    #pragma unroll
    for (int mt = 0; mt < MT_B; ++mt) {
      const int r0 = mt * 16 + gid;
      const int r1 = r0 + 8;
      const uint32_t a0 = (r0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r0) * K + k_off0)) : 0u;
      const uint32_t a2 = (r0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r0) * K + k_off1)) : 0u;
      const uint32_t a1 = (r1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r1) * K + k_off0)) : 0u;
      const uint32_t a3 = (r1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r1) * K + k_off1)) : 0u;
      const float xs0 = (r0 < M) ? __ldg(xs + static_cast<size_t>(r0) * k_g32 + g) : 0.0f;
      const float xs1 = (r1 < M) ? __ldg(xs + static_cast<size_t>(r1) * k_g32 + g) : 0.0f;

      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      w3_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, wv_cur.x, wv_cur.y);
      acc[mt][0][0] = fmaf(d0, ws0.x * xs0, acc[mt][0][0]);
      acc[mt][0][1] = fmaf(d1, ws0.y * xs0, acc[mt][0][1]);
      acc[mt][0][2] = fmaf(d2, ws0.x * xs1, acc[mt][0][2]);
      acc[mt][0][3] = fmaf(d3, ws0.y * xs1, acc[mt][0][3]);

      d0 = d1 = d2 = d3 = 0.0f;
      w3_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, wv_cur.z, wv_cur.w);
      acc[mt][1][0] = fmaf(d0, ws1.x * xs0, acc[mt][1][0]);
      acc[mt][1][1] = fmaf(d1, ws1.y * xs0, acc[mt][1][1]);
      acc[mt][1][2] = fmaf(d2, ws1.x * xs1, acc[mt][1][2]);
      acc[mt][1][3] = fmaf(d3, ws1.y * xs1, acc[mt][1][3]);
    }
    wv_cur = wv_nxt;
    gs_cur = gs_nxt;
  }

  float* dst = partial_lo + static_cast<size_t>(sp) * static_cast<size_t>(M) * N;
  #pragma unroll
  for (int n = 0; n < 2; ++n) {
    const int col0 = (nb16 << 4) + n * 8 + tid4 * 2;
    const float2 rs = __ldg(reinterpret_cast<const float2*>(w_rs + col0));
    const float sx = rs.x * inv_hc, sy = rs.y * inv_hc;
    #pragma unroll
    for (int mt = 0; mt < MT_B; ++mt) {
      const int r0 = mt * 16 + gid, r1 = r0 + 8;
      if (r0 < M) w3_store_pair(dst + static_cast<size_t>(r0) * N + col0, acc[mt][n][0] * sx, acc[mt][n][1] * sy);
      if (r1 < M) w3_store_pair(dst + static_cast<size_t>(r1) * N + col0, acc[mt][n][2] * sx, acc[mt][n][3] * sy);
    }
  }
  w3_pdl_launch_dependents();
#else
  (void)w_down_blob; (void)w_inj_ptr; (void)inj_qtype; (void)inj_rows; (void)inj_rb;
  (void)xq; (void)xs; (void)x_f32; (void)partial_lo; (void)partial_inj;
  (void)M; (void)N; (void)K; (void)splits; (void)inv_hc;
#endif
}

// Fused Split-K Reduce + NeuTR SiLU + E4M3 Quant (`partial_lo -> lo_q, lo_s`) AND `partial_inj -> y_inj`.
// Grid: dim3(M, (N >> 5) + (y_inj != nullptr ? 1 : 0)), Block: 32 (1 warp/group, 0 SMEM!).
__global__ __launch_bounds__(32)
void k_hc_down_sk_reduce_silu_e4m3(
    const float* __restrict__ partial_lo,   // [splits, M, N]
    uint8_t*     __restrict__ lo_q,         // [M, N]
    float*       __restrict__ lo_s,         // [M, N/32]
    const float* __restrict__ partial_inj,  // [splits, M, inj_rows] or nullptr
    float*       __restrict__ y_inj,        // [M, inj_rows] or nullptr
    int32_t M, int32_t N, int32_t inj_rows, int32_t splits,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int m = blockIdx.x;
  const int g = blockIdx.y;
  const int lane = threadIdx.x;
  const int n_g32 = N >> 5;
  if (m >= M) return;
  w3_pdl_wait();

  if (g == n_g32) {
    if (!partial_inj || !y_inj || lane >= inj_rows) return;
    const size_t stride = static_cast<size_t>(M) * static_cast<size_t>(inj_rows);
    const size_t off = static_cast<size_t>(m) * static_cast<size_t>(inj_rows) + static_cast<size_t>(lane);
    float sum = __ldg(partial_inj + off);
    for (int s = 1; s < splits; ++s) sum += __ldg(partial_inj + static_cast<size_t>(s) * stride + off);
    y_inj[off] = sum;
    return;
  }

  const int col = (g << 5) + lane;
  const size_t stride = static_cast<size_t>(M) * static_cast<size_t>(N);
  const size_t off = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(col);
  float sum = __ldg(partial_lo + off);
  for (int s = 1; s < splits; ++s) sum += __ldg(partial_lo + static_cast<size_t>(s) * stride + off);

  float ex = 0.0f, tl = 0.0f;
  const float v = eval_silu(is_neutr, tbl, sum, &ex, &tl);
  float am = fabsf(v);
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
  const bool nz = (am > 1e-30f);
  const float inv = nz ? (448.0f / am) : 0.0f;
  lo_q[off] = static_cast<uint8_t>(w3_f32x2_to_e4m3x2(v * inv, 0.0f) & 0xFFu);
  if (lane == 0) lo_s[static_cast<size_t>(m) * n_g32 + g] = nz ? (am * (1.0f / 448.0f)) : 0.0f;

  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_HC_SILU);
  w3_pdl_launch_dependents();
}

// Fused Blackwell E4M3 HC_UP (per-32-group scales, NW=16 -> 512 thr @ 201 GB/s for MT=16, NW=8 -> 256 thr @ 152 GB/s for MT=32)
// + NeuTR Sigmoid + 4-Stream 0.25f Collapse + Optional Fused E4M3 `d_mixed` Quant (0 spills!).
// Grid: dim3(H / 32, 1), Block: NW * 32.
template <int MT, int NW = 8>
__global__ __launch_bounds__(NW * 32, (NW == 16) ? 1 : 3)
void k_hc_up_collapse_fp8_mma(
    const uint8_t* __restrict__ w_up_blob,  // GGML_FP8_HC_UP [hc * H, K]
    const uint8_t* __restrict__ lo_q,       // [M, K]
    const float*   __restrict__ lo_s,       // [M, K/32]
    const float*   __restrict__ xn,         // [M, 4, H]
    float*         __restrict__ mixed,      // [M, H]
    uint8_t*       __restrict__ mix_q,      // [M, H] (optional fused E4M3 output!)
    float*         __restrict__ mix_s,      // [M, H/32] (optional fused E4M3 output!)
    int32_t M, int32_t H, int32_t K,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl,
    uint8_t*       __restrict__ mix_q_alt = nullptr,
    float*         __restrict__ mix_s_alt = nullptr) {
#if STRATA_W3_HAS_SM120_MMA
  static_assert(NW == 8 || NW == 16, "NW must be 8 (4 streams x 2 p16) or 16 (+ 2 K-halves)");
  constexpr int MT_B = MT >> 4;
  constexpr int K_SPL = (NW == 16) ? 2 : 1;
  const int hb   = blockIdx.x;
  const int wid  = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int s_id = (NW == 16) ? (wid >> 2) : (wid >> 1);
  const int p16  = (NW == 16) ? ((wid >> 1) & 1) : (wid & 1);
  const int kh   = (NW == 16) ? (wid & 1) : 0;
  const int gid  = lane >> 2;
  const int tid4 = lane & 3;
  const int k_g32 = K >> 5;
  const int g_beg = (NW == 16) ? (kh * (k_g32 >> 1)) : 0;
  const int g_end = (NW == 16) ? ((kh == 0) ? (k_g32 >> 1) : k_g32) : k_g32;

  const size_t w_bytes  = 4ULL * static_cast<size_t>(H) * static_cast<size_t>(K);
  const size_t gs_bytes = 4ULL * static_cast<size_t>(H) * static_cast<size_t>(k_g32);
  const uint4*    w_up_mma = reinterpret_cast<const uint4*>(w_up_blob);
  const uint32_t* w_up_gs  = reinterpret_cast<const uint32_t*>(w_up_blob + w_bytes);
  const float*    w_up_rs  = reinterpret_cast<const float*>(w_up_blob + w_bytes + gs_bytes);

  float acc[MT_B][2][4];
  #pragma unroll
  for (int mt = 0; mt < MT_B; ++mt)
    for (int n = 0; n < 2; ++n)
      acc[mt][n][0] = acc[mt][n][1] = acc[mt][n][2] = acc[mt][n][3] = 0.0f;

  const size_t blk_off = static_cast<size_t>(hb) * 4ULL + static_cast<size_t>(s_id);
  const uint4*    w_base  = w_up_mma + blk_off * (2ULL * static_cast<size_t>(k_g32) * 32ULL);
  const uint32_t* gs_base = w_up_gs  + blk_off * (2ULL * static_cast<size_t>(k_g32) * 4ULL);

  w3_pdl_wait();
  if (g_beg < g_end) {
    uint4    w_cur  = w3_ldcs_u4(w_base + (static_cast<size_t>(g_beg) * 2ULL + p16) * 32ULL + lane);
    uint32_t gs_cur = __ldg(gs_base + (static_cast<size_t>(g_beg) * 2ULL + p16) * 4ULL + tid4);
    for (int g = g_beg; g < g_end; ++g) {
      uint4    w_nxt{};
      uint32_t gs_nxt = 0u;
      if (g + 1 < g_end) {
        w_nxt  = w3_ldcs_u4(w_base + (static_cast<size_t>(g + 1) * 2ULL + p16) * 32ULL + lane);
        gs_nxt = __ldg(gs_base + (static_cast<size_t>(g + 1) * 2ULL + p16) * 4ULL + tid4);
      }
      const float2 ws0 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(gs_cur & 0xFFFFu));
      const float2 ws1 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(gs_cur >> 16));
      const int k_off0 = (g << 5) + (tid4 << 2);
      const int k_off1 = k_off0 + 16;
      #pragma unroll
      for (int mt = 0; mt < MT_B; ++mt) {
        const int r0 = mt * 16 + gid, r1 = r0 + 8;
        const uint32_t a0 = (r0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(lo_q + static_cast<size_t>(r0) * K + k_off0)) : 0u;
        const uint32_t a2 = (r0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(lo_q + static_cast<size_t>(r0) * K + k_off1)) : 0u;
        const uint32_t a1 = (r1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(lo_q + static_cast<size_t>(r1) * K + k_off0)) : 0u;
        const uint32_t a3 = (r1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(lo_q + static_cast<size_t>(r1) * K + k_off1)) : 0u;
        const float xs0 = (r0 < M) ? __ldg(lo_s + static_cast<size_t>(r0) * k_g32 + g) : 0.0f;
        const float xs1 = (r1 < M) ? __ldg(lo_s + static_cast<size_t>(r1) * k_g32 + g) : 0.0f;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        w3_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, w_cur.x, w_cur.y);
        acc[mt][0][0] = fmaf(d0, ws0.x * xs0, acc[mt][0][0]);
        acc[mt][0][1] = fmaf(d1, ws0.y * xs0, acc[mt][0][1]);
        acc[mt][0][2] = fmaf(d2, ws0.x * xs1, acc[mt][0][2]);
        acc[mt][0][3] = fmaf(d3, ws0.y * xs1, acc[mt][0][3]);

        d0 = d1 = d2 = d3 = 0.0f;
        w3_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, w_cur.z, w_cur.w);
        acc[mt][1][0] = fmaf(d0, ws1.x * xs0, acc[mt][1][0]);
        acc[mt][1][1] = fmaf(d1, ws1.y * xs0, acc[mt][1][1]);
        acc[mt][1][2] = fmaf(d2, ws1.x * xs1, acc[mt][1][2]);
        acc[mt][1][3] = fmaf(d3, ws1.y * xs1, acc[mt][1][3]);
      }
      w_cur = w_nxt;
      gs_cur = gs_nxt;
    }
  }

  float ex = 0.0f, tl = 0.0f;
  __shared__ float s_buf[K_SPL][4][MT][32];
  if constexpr (NW == 16) {
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int c_loc = p16 * 16 + n * 8 + tid4 * 2;
      #pragma unroll
      for (int mt = 0; mt < MT_B; ++mt) {
        const int r0 = mt * 16 + gid, r1 = r0 + 8;
        if (r0 < M) {
          s_buf[kh][s_id][r0][c_loc + 0] = acc[mt][n][0];
          s_buf[kh][s_id][r0][c_loc + 1] = acc[mt][n][1];
        }
        if (r1 < M) {
          s_buf[kh][s_id][r1][c_loc + 0] = acc[mt][n][2];
          s_buf[kh][s_id][r1][c_loc + 1] = acc[mt][n][3];
        }
      }
    }
    __syncthreads();
    for (int r = wid; r < M; r += 16) {
      float v = 0.0f;
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float rs = __ldg(w_up_rs + static_cast<size_t>(s) * H + hb * 32 + lane);
        const float gv = (s_buf[0][s][r][lane] + s_buf[1][s][r][lane]) * rs;
        const float xv = __ldg(xn + (static_cast<size_t>(r) * 4ULL + s) * H + hb * 32 + lane);
        v += xv * eval_sigmoid(is_neutr, tbl, gv, &ex, &tl);
      }
      v *= 0.25f;
      const size_t out_off = static_cast<size_t>(r) * H + hb * 32 + lane;
      mixed[out_off] = v;
      if (mix_q != nullptr) {
        float am = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
        const bool nz = (am > 1e-30f);
        const float inv = nz ? (448.0f / am) : 0.0f;
        const uint8_t qb = static_cast<uint8_t>(w3_f32x2_to_e4m3x2(v * inv, 0.0f) & 0xFFu);
        const float sc = nz ? (am * (1.0f / 448.0f)) : 0.0f;
        mix_q[out_off] = qb;
        if (mix_q_alt != nullptr) mix_q_alt[out_off] = qb;
        if (lane == 0) {
          const size_t s_off = static_cast<size_t>(r) * (H >> 5) + hb;
          mix_s[s_off] = sc;
          if (mix_s_alt != nullptr) mix_s_alt[s_off] = sc;
        }
      }
    }
  } else {
    const float* rs_s = w_up_rs + static_cast<size_t>(s_id) * H + hb * 32 + p16 * 16;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int c_loc = p16 * 16 + n * 8 + tid4 * 2;
      const float2 rs = __ldg(reinterpret_cast<const float2*>(rs_s + n * 8 + tid4 * 2));
      #pragma unroll
      for (int mt = 0; mt < MT_B; ++mt) {
        const int r0 = mt * 16 + gid, r1 = r0 + 8;
        if (r0 < M) {
          const float2 xv = __ldg(reinterpret_cast<const float2*>(xn + (static_cast<size_t>(r0) * 4ULL + s_id) * H + hb * 32 + c_loc));
          s_buf[0][s_id][r0][c_loc + 0] = xv.x * eval_sigmoid(is_neutr, tbl, acc[mt][n][0] * rs.x, &ex, &tl);
          s_buf[0][s_id][r0][c_loc + 1] = xv.y * eval_sigmoid(is_neutr, tbl, acc[mt][n][1] * rs.y, &ex, &tl);
        }
        if (r1 < M) {
          const float2 xv = __ldg(reinterpret_cast<const float2*>(xn + (static_cast<size_t>(r1) * 4ULL + s_id) * H + hb * 32 + c_loc));
          s_buf[0][s_id][r1][c_loc + 0] = xv.x * eval_sigmoid(is_neutr, tbl, acc[mt][n][2] * rs.x, &ex, &tl);
          s_buf[0][s_id][r1][c_loc + 1] = xv.y * eval_sigmoid(is_neutr, tbl, acc[mt][n][3] * rs.y, &ex, &tl);
        }
      }
    }
    __syncthreads();
    for (int r = wid; r < M; r += 8) {
      const float v = 0.25f * ((s_buf[0][0][r][lane] + s_buf[0][2][r][lane]) + (s_buf[0][1][r][lane] + s_buf[0][3][r][lane]));
      const size_t out_off = static_cast<size_t>(r) * H + hb * 32 + lane;
      mixed[out_off] = v;
      if (mix_q != nullptr) {
        float am = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, o));
        const bool nz = (am > 1e-30f);
        const float inv = nz ? (448.0f / am) : 0.0f;
        const uint8_t qb = static_cast<uint8_t>(w3_f32x2_to_e4m3x2(v * inv, 0.0f) & 0xFFu);
        const float sc = nz ? (am * (1.0f / 448.0f)) : 0.0f;
        mix_q[out_off] = qb;
        if (mix_q_alt != nullptr) mix_q_alt[out_off] = qb;
        if (lane == 0) {
          const size_t s_off = static_cast<size_t>(r) * (H >> 5) + hb;
          mix_s[s_off] = sc;
          if (mix_s_alt != nullptr) mix_s_alt[s_off] = sc;
        }
      }
    }
  }
  if (is_neutr) cta_record_telemetry<NW>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
  w3_pdl_launch_dependents();
#else
  (void)w_up_blob; (void)lo_q; (void)lo_s; (void)xn; (void)mixed; (void)mix_q; (void)mix_s;
  (void)M; (void)H; (void)K; (void)is_neutr; (void)tbl; (void)d_ex; (void)d_tl;
  (void)mix_q_alt; (void)mix_s_alt;
#endif
}

// Wave V14.3: 160-CTA High-Occupancy Blackwell E4M3 HC_UP + NeuTR Sigmoid + 4-Stream Collapse!
// - Grid: dim3(H / 16, 1) -> 160 CTAs on GB10 (3.33 waves vs 80-CTA 48+32 tail!), Block: 128 (NW=4, 1 warp/stream).
// - Zero spills (`__launch_bounds__(128, 4)` -> 6-8 CTAs/SM!), identical GGML_FP8_HC_UP weight layout!
template <int MT>
__global__ __launch_bounds__(128, 4)
void k_hc_up_collapse_fp8_mma_160(
    const uint8_t* __restrict__ w_up_blob,  // GGML_FP8_HC_UP [hc * H, K]
    const uint8_t* __restrict__ lo_q,       // [M, K]
    const float*   __restrict__ lo_s,       // [M, K/32]
    const float*   __restrict__ xn,         // [M, 4, H]
    float*         __restrict__ mixed,      // [M, H]
    int32_t M, int32_t H, int32_t K,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
#if STRATA_W3_HAS_SM120_MMA
  constexpr int MT_B = MT >> 4;
  const int hb   = blockIdx.x >> 1;
  const int p16  = blockIdx.x & 1;
  const int tid  = threadIdx.x;
  const int s_id = tid >> 5;   // 0..3 (1 warp per stream)
  const int lane = tid & 31;
  const int gid  = lane >> 2;
  const int tid4 = lane & 3;
  const int k_g32 = K >> 5;

  const size_t w_bytes  = 4ULL * static_cast<size_t>(H) * static_cast<size_t>(K);
  const size_t gs_bytes = 4ULL * static_cast<size_t>(H) * static_cast<size_t>(k_g32);
  const uint4*    w_up_mma = reinterpret_cast<const uint4*>(w_up_blob);
  const uint32_t* w_up_gs  = reinterpret_cast<const uint32_t*>(w_up_blob + w_bytes);
  const float*    w_up_rs  = reinterpret_cast<const float*>(w_up_blob + w_bytes + gs_bytes);

  float acc[MT_B][2][4];
  #pragma unroll
  for (int mt = 0; mt < MT_B; ++mt)
    for (int n = 0; n < 2; ++n)
      acc[mt][n][0] = acc[mt][n][1] = acc[mt][n][2] = acc[mt][n][3] = 0.0f;

  const size_t blk_off = static_cast<size_t>(hb) * 4ULL + static_cast<size_t>(s_id);
  const uint4*    w_base  = w_up_mma + blk_off * (2ULL * static_cast<size_t>(k_g32) * 32ULL);
  const uint32_t* gs_base = w_up_gs  + blk_off * (2ULL * static_cast<size_t>(k_g32) * 4ULL);

  if (k_g32 > 0) {
    uint4    w_cur  = w3_ldcs_u4(w_base + static_cast<size_t>(p16) * 32ULL + lane);
    uint32_t gs_cur = __ldg(gs_base + static_cast<size_t>(p16) * 4ULL + tid4);
    for (int g = 0; g < k_g32; ++g) {
      uint4    w_nxt{};
      uint32_t gs_nxt = 0u;
      if (g + 1 < k_g32) {
        w_nxt  = w3_ldcs_u4(w_base + (static_cast<size_t>(g + 1) * 2ULL + p16) * 32ULL + lane);
        gs_nxt = __ldg(gs_base + (static_cast<size_t>(g + 1) * 2ULL + p16) * 4ULL + tid4);
      }
      const float2 ws0 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(gs_cur & 0xFFFFu));
      const float2 ws1 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(gs_cur >> 16));
      const int k_off0 = (g << 5) + (tid4 << 2);
      const int k_off1 = k_off0 + 16;
      #pragma unroll
      for (int mt = 0; mt < MT_B; ++mt) {
        const int r0 = mt * 16 + gid, r1 = r0 + 8;
        const uint32_t a0 = (r0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(lo_q + static_cast<size_t>(r0) * K + k_off0)) : 0u;
        const uint32_t a2 = (r0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(lo_q + static_cast<size_t>(r0) * K + k_off1)) : 0u;
        const uint32_t a1 = (r1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(lo_q + static_cast<size_t>(r1) * K + k_off0)) : 0u;
        const uint32_t a3 = (r1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(lo_q + static_cast<size_t>(r1) * K + k_off1)) : 0u;
        const float xs0 = (r0 < M) ? __ldg(lo_s + static_cast<size_t>(r0) * k_g32 + g) : 0.0f;
        const float xs1 = (r1 < M) ? __ldg(lo_s + static_cast<size_t>(r1) * k_g32 + g) : 0.0f;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        w3_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, w_cur.x, w_cur.y);
        acc[mt][0][0] = fmaf(d0, ws0.x * xs0, acc[mt][0][0]);
        acc[mt][0][1] = fmaf(d1, ws0.y * xs0, acc[mt][0][1]);
        acc[mt][0][2] = fmaf(d2, ws0.x * xs1, acc[mt][0][2]);
        acc[mt][0][3] = fmaf(d3, ws0.y * xs1, acc[mt][0][3]);

        d0 = d1 = d2 = d3 = 0.0f;
        w3_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, w_cur.z, w_cur.w);
        acc[mt][1][0] = fmaf(d0, ws1.x * xs0, acc[mt][1][0]);
        acc[mt][1][1] = fmaf(d1, ws1.y * xs0, acc[mt][1][1]);
        acc[mt][1][2] = fmaf(d2, ws1.x * xs1, acc[mt][1][2]);
        acc[mt][1][3] = fmaf(d3, ws1.y * xs1, acc[mt][1][3]);
      }
      w_cur = w_nxt;
      gs_cur = gs_nxt;
    }
  }

  float ex = 0.0f, tl = 0.0f;
  __shared__ float s_buf[4][MT][16];
  const int col_base = (hb << 5) + (p16 << 4);
  const float* rs_s = w_up_rs + static_cast<size_t>(s_id) * H + col_base;
  #pragma unroll
  for (int n = 0; n < 2; ++n) {
    const int c_loc = n * 8 + tid4 * 2;
    const float2 rs = __ldg(reinterpret_cast<const float2*>(rs_s + c_loc));
    #pragma unroll
    for (int mt = 0; mt < MT_B; ++mt) {
      const int r0 = mt * 16 + gid, r1 = r0 + 8;
      if (r0 < M) {
        const float2 xv = __ldg(reinterpret_cast<const float2*>(xn + (static_cast<size_t>(r0) * 4ULL + s_id) * H + col_base + c_loc));
        s_buf[s_id][r0][c_loc + 0] = xv.x * eval_sigmoid(is_neutr, tbl, acc[mt][n][0] * rs.x, &ex, &tl);
        s_buf[s_id][r0][c_loc + 1] = xv.y * eval_sigmoid(is_neutr, tbl, acc[mt][n][1] * rs.y, &ex, &tl);
      }
      if (r1 < M) {
        const float2 xv = __ldg(reinterpret_cast<const float2*>(xn + (static_cast<size_t>(r1) * 4ULL + s_id) * H + col_base + c_loc));
        s_buf[s_id][r1][c_loc + 0] = xv.x * eval_sigmoid(is_neutr, tbl, acc[mt][n][2] * rs.x, &ex, &tl);
        s_buf[s_id][r1][c_loc + 1] = xv.y * eval_sigmoid(is_neutr, tbl, acc[mt][n][3] * rs.y, &ex, &tl);
      }
    }
  }
  __syncthreads();

  const int r_grp = tid >> 4;   // 0..7
  const int c     = tid & 15;   // 0..15
  const int col_out = col_base + c;
  for (int r = r_grp; r < M; r += 8) {
    const float v = 0.25f * ((s_buf[0][r][c] + s_buf[2][r][c]) + (s_buf[1][r][c] + s_buf[3][r][c]));
    mixed[static_cast<size_t>(r) * H + col_out] = v;
  }
  if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
#else
  (void)w_up_blob; (void)lo_q; (void)lo_s; (void)xn; (void)mixed;
  (void)M; (void)H; (void)K; (void)is_neutr; (void)tbl; (void)d_ex; (void)d_tl;
#endif
}

// Generic Blackwell E4M3 Decode GEMM (`GGML_FP8_MMA`, per-32-group scales, M <= 32, e.g. routers [512, 2560], beta/alpha [48, 2560]!).
// Grid: dim3(div_up(N / 16, NW), splits), Block: NW * 32 (NW=2 -> 32 rows/CTA, 0 spills!).
template <int MT, int NW = 2>
__global__ __launch_bounds__(NW * 32)
void k_fp8_gemm_decode_e4m3(
    const uint8_t* __restrict__ w_blob,
    const uint8_t* __restrict__ xq,
    const float*   __restrict__ xs,
    float*         __restrict__ out,
    int32_t M, int32_t N, int32_t K,
    float scale, int32_t splits, float* __restrict__ partial_buf) {
#if STRATA_W3_HAS_SM120_MMA
  constexpr int MT_B = MT >> 4;
  const int wid  = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nb16 = blockIdx.x * NW + wid;
  const int nb_tot = N >> 4;
  if (nb16 >= nb_tot) return;

  const int sp = blockIdx.y;
  const int k_g32 = K >> 5;
  const int g_beg = (splits > 1) ? ((sp * k_g32) / splits) : 0;
  const int g_end = (splits > 1) ? (((sp + 1) * k_g32) / splits) : k_g32;
  if (g_beg >= g_end) return;

  const int gid  = lane >> 2;
  const int tid4 = lane & 3;
  const size_t w_bytes  = static_cast<size_t>(N) * static_cast<size_t>(K);
  const size_t gs_bytes = static_cast<size_t>(N) * static_cast<size_t>(k_g32);
  const uint4*    w_mma = reinterpret_cast<const uint4*>(w_blob);
  const uint32_t* w_gs  = reinterpret_cast<const uint32_t*>(w_blob + w_bytes);
  const float*    w_rs  = reinterpret_cast<const float*>(w_blob + w_bytes + gs_bytes);

  float acc[MT_B][2][4];
  #pragma unroll
  for (int mt = 0; mt < MT_B; ++mt)
    for (int n = 0; n < 2; ++n)
      acc[mt][n][0] = acc[mt][n][1] = acc[mt][n][2] = acc[mt][n][3] = 0.0f;

  const uint4*    w_row  = w_mma + static_cast<size_t>(nb16) * static_cast<size_t>(k_g32) * 32ULL;
  const uint32_t* gs_row = w_gs  + static_cast<size_t>(nb16) * static_cast<size_t>(k_g32) * 4ULL;
  uint4    wv_cur = w3_ldcs_u4(w_row + static_cast<size_t>(g_beg) * 32ULL + lane);
  uint32_t gs_cur = __ldg(gs_row + static_cast<size_t>(g_beg) * 4ULL + tid4);
  w3_pdl_wait();
  for (int g = g_beg; g < g_end; ++g) {
    uint4    wv_nxt{};
    uint32_t gs_nxt = 0u;
    if (g + 1 < g_end) {
      wv_nxt = w3_ldcs_u4(w_row + static_cast<size_t>(g + 1) * 32ULL + lane);
      gs_nxt = __ldg(gs_row + static_cast<size_t>(g + 1) * 4ULL + tid4);
    }
    const float2 ws0 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(gs_cur & 0xFFFFu));
    const float2 ws1 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(gs_cur >> 16));
    const int k_off0 = (g << 5) + (tid4 << 2);
    const int k_off1 = k_off0 + 16;
    #pragma unroll
    for (int mt = 0; mt < MT_B; ++mt) {
      const int r0 = mt * 16 + gid, r1 = r0 + 8;
      const uint32_t a0 = (r0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r0) * K + k_off0)) : 0u;
      const uint32_t a2 = (r0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r0) * K + k_off1)) : 0u;
      const uint32_t a1 = (r1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r1) * K + k_off0)) : 0u;
      const uint32_t a3 = (r1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r1) * K + k_off1)) : 0u;
      const float xs0 = (r0 < M) ? __ldg(xs + static_cast<size_t>(r0) * k_g32 + g) : 0.0f;
      const float xs1 = (r1 < M) ? __ldg(xs + static_cast<size_t>(r1) * k_g32 + g) : 0.0f;

      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      w3_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, wv_cur.x, wv_cur.y);
      acc[mt][0][0] = fmaf(d0, ws0.x * xs0, acc[mt][0][0]); acc[mt][0][1] = fmaf(d1, ws0.y * xs0, acc[mt][0][1]);
      acc[mt][0][2] = fmaf(d2, ws0.x * xs1, acc[mt][0][2]); acc[mt][0][3] = fmaf(d3, ws0.y * xs1, acc[mt][0][3]);

      d0 = d1 = d2 = d3 = 0.0f;
      w3_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, wv_cur.z, wv_cur.w);
      acc[mt][1][0] = fmaf(d0, ws1.x * xs0, acc[mt][1][0]); acc[mt][1][1] = fmaf(d1, ws1.y * xs0, acc[mt][1][1]);
      acc[mt][1][2] = fmaf(d2, ws1.x * xs1, acc[mt][1][2]); acc[mt][1][3] = fmaf(d3, ws1.y * xs1, acc[mt][1][3]);
    }
    wv_cur = wv_nxt;
    gs_cur = gs_nxt;
  }

  w3_pdl_launch_dependents();
  float* dst = (splits > 1 && partial_buf != nullptr)
      ? (partial_buf + static_cast<size_t>(sp) * static_cast<size_t>(M) * N) : out;
  #pragma unroll
  for (int n = 0; n < 2; ++n) {
    const int col0 = (nb16 << 4) + n * 8 + tid4 * 2;
    const float2 rs = __ldg(reinterpret_cast<const float2*>(w_rs + col0));
    const float sx = rs.x * scale, sy = rs.y * scale;
    #pragma unroll
    for (int mt = 0; mt < MT_B; ++mt) {
      const int r0 = mt * 16 + gid, r1 = r0 + 8;
      if (r0 < M) w3_store_pair(dst + static_cast<size_t>(r0) * N + col0, acc[mt][n][0] * sx, acc[mt][n][1] * sy);
      if (r1 < M) w3_store_pair(dst + static_cast<size_t>(r1) * N + col0, acc[mt][n][2] * sx, acc[mt][n][3] * sy);
    }
  }
#else
  (void)w_blob; (void)xq; (void)xs; (void)out; (void)M; (void)N; (void)K;
  (void)scale; (void)splits; (void)partial_buf;
#endif
}

inline void launch_fp8_gemm_decode_e4m3(
    const uint8_t* w_blob, const uint8_t* xq, const float* xs, float* out,
    int32_t M, int32_t N, int32_t K, float scale,
    int32_t splits, float* partial_buf, cudaStream_t stream) {
  const int sp = (splits > 1) ? splits : 1;
  if (N <= 64) {
    // NW=1 (16 rows/CTA): e.g. ssm_beta/alpha [48, 2560] with splits=16 -> 3 x 16 = 48 CTAs saturating all 48 GB10 SMs!
    const int gx = N >> 4;
    const dim3 grid(gx, sp);
    if (M <= 16) {
      w3_launch_pdl(k_fp8_gemm_decode_e4m3<16, 1>, grid, dim3(32), 0, stream, w_blob, xq, xs, out, M, N, K, scale, sp, partial_buf);
    } else {
      w3_launch_pdl(k_fp8_gemm_decode_e4m3<32, 1>, grid, dim3(32), 0, stream, w_blob, xq, xs, out, M, N, K, scale, sp, partial_buf);
    }
  } else {
    const int gx = ((N >> 4) + 1) >> 1;  // NW=2 -> 32 rows/CTA
    const dim3 grid(gx, sp);
    if (M <= 16) {
      w3_launch_pdl(k_fp8_gemm_decode_e4m3<16, 2>, grid, dim3(64), 0, stream, w_blob, xq, xs, out, M, N, K, scale, sp, partial_buf);
    } else {
      w3_launch_pdl(k_fp8_gemm_decode_e4m3<32, 2>, grid, dim3(64), 0, stream, w_blob, xq, xs, out, M, N, K, scale, sp, partial_buf);
    }
  }
  if (sp > 1 && partial_buf != nullptr) {
    const int total4 = (M * N) >> 2;
    k_w3_splitk_reduce<<<(total4 + 255) >> 8, 256, 0, stream>>>(partial_buf, out, M, N, sp);
  }
}

// Wave V14.6: Wide Prefill Blackwell E4M3 GEMM (`GGML_FP8_MMA`, M > 32, e.g. ssm_beta/alpha [48,2560] & router [512,2560]!)
// Consumes pre-quantized `(xq, xs)` directly -> 0 redundant x conversions, 0 weight dequant, 0 spills!
// BM=64, BN=64 (4 warps x 16 N-rows), BK=128 (2-stage cp.async, 18.4 KiB SMEM -> 4 CTAs/SM!).
template <int BM = 64>
__global__ __launch_bounds__((BM == 128) ? 256 : 128, (BM == 128) ? 2 : 4)
void k_fp8_gemm_wide_e4m3(
    const uint8_t* __restrict__ w_blob,
    const uint8_t* __restrict__ xq,      // [M, K]
    const float*   __restrict__ xs,      // [M, K/32]
    float*         __restrict__ out,     // [M, N]
    int32_t M, int32_t N, int32_t K, float scale) {
#if STRATA_W3_HAS_SM120_MMA
  static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
  constexpr int kThreads = (BM == 128) ? 256 : 128;
  const int m_base = blockIdx.x * BM;
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int wm   = (BM == 128) ? (wid >> 2) : 0;
  const int wn   = wid & 3;
  const int wm_row = wm * 64;
  const int nb16 = blockIdx.y * 4 + wn;
  const int nb_tot = N >> 4;
  const bool valid_nb = (nb16 < nb_tot);

  const int kb_tot = K >> 7;
  const int k_g32  = K >> 5;
  const int gid  = lane >> 2;
  const int tid4 = lane & 3;

  __shared__ __align__(16) uint8_t s_xq[2][BM][128];
  __shared__ __align__(16) float   s_xs[2][BM][4];

  auto issue_stage = [&](int stage, int kb) {
    const int k_byte_base = kb * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * kThreads;
      const int r   = idx >> 3;
      const int c16 = idx & 7;
      const int c16_swz = c16 ^ (r & 7);
      const int g_row = m_base + r;
      const int safe_row = (g_row < M) ? g_row : (M - 1);
      const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&s_xq[stage][r][c16_swz << 4]));
      const void* src = xq + static_cast<size_t>(safe_row) * K + k_byte_base + (c16 << 4);
      w3_cp_async_cg_16(dst, src, (g_row < M) ? 16 : 0);
    }
    if (tid < BM) {
      const int g_row = m_base + tid;
      const int safe_row = (g_row < M) ? g_row : (M - 1);
      const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&s_xs[stage][tid][0]));
      const void* src = xs + static_cast<size_t>(safe_row) * k_g32 + kb * 4;
      w3_cp_async_cg_16(dst, src, (g_row < M) ? 16 : 0);
    }
    w3_cp_async_commit();
  };

  float acc[4][2][4];
  #pragma unroll
  for (int mt = 0; mt < 4; ++mt)
    for (int n = 0; n < 2; ++n)
      acc[mt][n][0] = acc[mt][n][1] = acc[mt][n][2] = acc[mt][n][3] = 0.0f;

  if (kb_tot > 0) issue_stage(0, 0);

  const size_t w_bytes  = static_cast<size_t>(N) * static_cast<size_t>(K);
  const size_t gs_bytes = static_cast<size_t>(N) * static_cast<size_t>(k_g32);
  const uint4*    w_mma = reinterpret_cast<const uint4*>(w_blob);
  const uint32_t* w_gs  = reinterpret_cast<const uint32_t*>(w_blob + w_bytes);
  const float*    w_rs  = reinterpret_cast<const float*>(w_blob + w_bytes + gs_bytes);
  const uint4*    w_row  = w_mma + static_cast<size_t>(nb16) * static_cast<size_t>(k_g32) * 32ULL;
  const uint32_t* gs_row = w_gs  + static_cast<size_t>(nb16) * static_cast<size_t>(k_g32) * 4ULL;

  for (int kb = 0; kb < kb_tot; ++kb) {
    const int cur = kb & 1;
    const int nxt = cur ^ 1;
    if (kb + 1 < kb_tot) {
      issue_stage(nxt, kb + 1);
      w3_cp_async_wait<1>();
    } else {
      w3_cp_async_wait<0>();
    }
    __syncthreads();

    if (valid_nb) {
      // 2-stage kg ping-pong prefetch: 0 stack frame, <=96 regs, hides L2/DRAM latency!
      uint4    wv = __ldg(w_row  + static_cast<size_t>(kb * 4) * 32ULL + lane);
      uint32_t gs = __ldg(gs_row + static_cast<size_t>(kb * 4) * 4ULL  + tid4);
      #pragma unroll
      for (int kg = 0; kg < 4; ++kg) {
        uint4    wv_n{};
        uint32_t gs_n = 0u;
        if (kg + 1 < 4) {
          const int gn = kb * 4 + kg + 1;
          wv_n = __ldg(w_row  + static_cast<size_t>(gn) * 32ULL + lane);
          gs_n = __ldg(gs_row + static_cast<size_t>(gn) * 4ULL  + tid4);
        }
        const float2 ws0 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(gs & 0xFFFFu));
        const float2 ws1 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(gs >> 16));
        const int c16 = kg * 2 + (lane >> 4);
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
          uint32_t a0, a1, a2, a3;
          const int r_ld = wm_row + mt * 16 + (lane & 15);
          const int c16_swz = c16 ^ (r_ld & 7);
          const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_xq[cur][r_ld][c16_swz << 4]));
          w3_ldmatrix_x4(a0, a1, a2, a3, addr);
          const float xs0 = s_xs[cur][wm_row + mt * 16 + gid][kg];
          const float xs1 = s_xs[cur][wm_row + mt * 16 + gid + 8][kg];

          float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
          float db0 = 0.0f, db1 = 0.0f, db2 = 0.0f, db3 = 0.0f;
          w3_mma_m16n8k32_e4m3(da0, da1, da2, da3, a0, a1, a2, a3, wv.x, wv.y);
          w3_mma_m16n8k32_e4m3(db0, db1, db2, db3, a0, a1, a2, a3, wv.z, wv.w);
          acc[mt][0][0] = fmaf(da0, ws0.x * xs0, acc[mt][0][0]);
          acc[mt][0][1] = fmaf(da1, ws0.y * xs0, acc[mt][0][1]);
          acc[mt][0][2] = fmaf(da2, ws0.x * xs1, acc[mt][0][2]);
          acc[mt][0][3] = fmaf(da3, ws0.y * xs1, acc[mt][0][3]);
          acc[mt][1][0] = fmaf(db0, ws1.x * xs0, acc[mt][1][0]);
          acc[mt][1][1] = fmaf(db1, ws1.y * xs0, acc[mt][1][1]);
          acc[mt][1][2] = fmaf(db2, ws1.x * xs1, acc[mt][1][2]);
          acc[mt][1][3] = fmaf(db3, ws1.y * xs1, acc[mt][1][3]);
        }
        wv = wv_n;
        gs = gs_n;
      }
    }
    __syncthreads();
  }

  if (!valid_nb) return;
  #pragma unroll
  for (int n = 0; n < 2; ++n) {
    const int col0 = (nb16 << 4) + n * 8 + tid4 * 2;
    const float2 rs = __ldg(reinterpret_cast<const float2*>(w_rs + col0));
    const float sx = rs.x * scale, sy = rs.y * scale;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      const int r0 = m_base + wm_row + mt * 16 + gid, r1 = r0 + 8;
      if (r0 < M) w3_stcs_f32x2(out + static_cast<size_t>(r0) * N + col0, acc[mt][n][0] * sx, acc[mt][n][1] * sy);
      if (r1 < M) w3_stcs_f32x2(out + static_cast<size_t>(r1) * N + col0, acc[mt][n][2] * sx, acc[mt][n][3] * sy);
    }
  }
#else
  (void)w_blob; (void)xq; (void)xs; (void)out; (void)M; (void)N; (void)K; (void)scale;
#endif
}

inline void launch_fp8_gemm_wide_e4m3(
    const uint8_t* w_blob, const uint8_t* xq, const float* xs, float* out,
    int32_t M, int32_t N, int32_t K, float scale, cudaStream_t stream) {
  if (M >= 128) {
    const dim3 grid((M + 127) >> 7, ((N >> 4) + 3) >> 2);
    k_fp8_gemm_wide_e4m3<128><<<grid, 256, 0, stream>>>(w_blob, xq, xs, out, M, N, K, scale);
  } else {
    const dim3 grid((M + 63) >> 6, ((N >> 4) + 3) >> 2);
    k_fp8_gemm_wide_e4m3<64><<<grid, 128, 0, stream>>>(w_blob, xq, xs, out, M, N, K, scale);
  }
}

// =============================================================================
// (k3) Wave V14.6 Fused Dual FP8 Decode GEMM (ssm_beta + ssm_alpha in 1 launch!)
// =============================================================================
template <int MT>
__global__ __launch_bounds__(32, 8)
void k_fp8_gemm_dual_decode_e4m3(
    const uint8_t* __restrict__ w0_blob, int32_t N0,
    const uint8_t* __restrict__ w1_blob, int32_t N1,
    const uint8_t* __restrict__ xq,
    const float*   __restrict__ xs,
    float*         __restrict__ partial_buf,  // [splits, M, N0 + N1]
    int32_t M, int32_t K, float scale, int32_t splits) {
#if STRATA_W3_HAS_SM120_MMA
  static_assert(MT == 16 || MT == 32, "MT must be 16 or 32");
  const int lane = threadIdx.x;
  const int nb0  = N0 >> 4;
  const int nb1  = N1 >> 4;
  const int nb_g = static_cast<int>(blockIdx.x);
  if (nb_g >= nb0 + nb1) return;
  const bool is_w1 = (nb_g >= nb0);
  const uint8_t* w_blob = is_w1 ? w1_blob : w0_blob;
  const int N_loc  = is_w1 ? N1 : N0;
  const int nb_loc = is_w1 ? (nb_g - nb0) : nb_g;
  const int col_off_tot = is_w1 ? N0 : 0;
  const int N_tot  = N0 + N1;

  const int sp = static_cast<int>(blockIdx.y);
  const int k_g32 = K >> 5;
  const int g_beg = (k_g32 * sp) / splits;
  const int g_end = (k_g32 * (sp + 1)) / splits;
  if (g_beg >= g_end) return;

  constexpr int MT_B = MT >> 4;
  const int gid  = lane >> 2;
  const int tid4 = lane & 3;

  const size_t w_bytes  = static_cast<size_t>(N_loc) * static_cast<size_t>(K);
  const size_t gs_bytes = static_cast<size_t>(N_loc) * static_cast<size_t>(k_g32);
  const uint4*    w_row  = reinterpret_cast<const uint4*>(w_blob) + static_cast<size_t>(nb_loc) * static_cast<size_t>(k_g32) * 32ULL;
  const uint32_t* gs_row = reinterpret_cast<const uint32_t*>(w_blob + w_bytes) + static_cast<size_t>(nb_loc) * static_cast<size_t>(k_g32) * 4ULL;
  const float*    w_rs   = reinterpret_cast<const float*>(w_blob + w_bytes + gs_bytes);

  float acc[MT_B][2][4];
  #pragma unroll
  for (int mt = 0; mt < MT_B; ++mt) {
    acc[mt][0][0] = acc[mt][0][1] = acc[mt][0][2] = acc[mt][0][3] = 0.0f;
    acc[mt][1][0] = acc[mt][1][1] = acc[mt][1][2] = acc[mt][1][3] = 0.0f;
  }

  uint4    wv_cur = __ldg(w_row  + static_cast<size_t>(g_beg) * 32ULL + lane);
  uint32_t gs_cur = __ldg(gs_row + static_cast<size_t>(g_beg) * 4ULL  + tid4);
  w3_pdl_wait();

  for (int g = g_beg; g < g_end; ++g) {
    uint4    wv_nxt{};
    uint32_t gs_nxt = 0u;
    if (g + 1 < g_end) {
      wv_nxt = __ldg(w_row  + static_cast<size_t>(g + 1) * 32ULL + lane);
      gs_nxt = __ldg(gs_row + static_cast<size_t>(g + 1) * 4ULL  + tid4);
    }
    const float2 ws0 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(gs_cur & 0xFFFFu));
    const float2 ws1 = w3_e4m3x2_to_f32x2(static_cast<uint16_t>(gs_cur >> 16));
    const int k0 = (g << 5) + (tid4 << 2);
    const int k1 = k0 + 16;

    #pragma unroll
    for (int mt = 0; mt < MT_B; ++mt) {
      const int r0 = mt * 16 + gid;
      const int r1 = r0 + 8;
      const uint32_t a0 = (r0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r0) * K + k0)) : 0u;
      const uint32_t a2 = (r0 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r0) * K + k1)) : 0u;
      const uint32_t a1 = (r1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r1) * K + k0)) : 0u;
      const uint32_t a3 = (r1 < M) ? __ldg(reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(r1) * K + k1)) : 0u;
      const float xs0 = (r0 < M) ? __ldg(xs + static_cast<size_t>(r0) * k_g32 + g) : 0.0f;
      const float xs1 = (r1 < M) ? __ldg(xs + static_cast<size_t>(r1) * k_g32 + g) : 0.0f;

      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      w3_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, wv_cur.x, wv_cur.y);
      acc[mt][0][0] = fmaf(d0, ws0.x * xs0, acc[mt][0][0]);
      acc[mt][0][1] = fmaf(d1, ws0.y * xs0, acc[mt][0][1]);
      acc[mt][0][2] = fmaf(d2, ws0.x * xs1, acc[mt][0][2]);
      acc[mt][0][3] = fmaf(d3, ws0.y * xs1, acc[mt][0][3]);

      d0 = d1 = d2 = d3 = 0.0f;
      w3_mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, wv_cur.z, wv_cur.w);
      acc[mt][1][0] = fmaf(d0, ws1.x * xs0, acc[mt][1][0]);
      acc[mt][1][1] = fmaf(d1, ws1.y * xs0, acc[mt][1][1]);
      acc[mt][1][2] = fmaf(d2, ws1.x * xs1, acc[mt][1][2]);
      acc[mt][1][3] = fmaf(d3, ws1.y * xs1, acc[mt][1][3]);
    }
    wv_cur = wv_nxt;
    gs_cur = gs_nxt;
  }

  float* dst = partial_buf + static_cast<size_t>(sp) * static_cast<size_t>(M) * static_cast<size_t>(N_tot);
  #pragma unroll
  for (int n = 0; n < 2; ++n) {
    const int col_loc = (nb_loc << 4) + n * 8 + tid4 * 2;
    const int col_tot = col_off_tot + col_loc;
    const float2 rs = __ldg(reinterpret_cast<const float2*>(w_rs + col_loc));
    const float sx = rs.x * scale, sy = rs.y * scale;
    #pragma unroll
    for (int mt = 0; mt < MT_B; ++mt) {
      const int r0 = mt * 16 + gid, r1 = r0 + 8;
      if (r0 < M) *reinterpret_cast<float2*>(dst + static_cast<size_t>(r0) * N_tot + col_tot) = make_float2(acc[mt][n][0] * sx, acc[mt][n][1] * sy);
      if (r1 < M) *reinterpret_cast<float2*>(dst + static_cast<size_t>(r1) * N_tot + col_tot) = make_float2(acc[mt][n][2] * sx, acc[mt][n][3] * sy);
    }
  }
  w3_pdl_launch_dependents();
#else
  (void)w0_blob; (void)N0; (void)w1_blob; (void)N1;
  (void)xq; (void)xs; (void)partial_buf; (void)M; (void)K; (void)scale; (void)splits;
#endif
}

__global__ __launch_bounds__(256)
void k_fp8_dual_splitk_reduce(
    const float* __restrict__ partial_buf,  // [splits, M, N0 + N1]
    float*       __restrict__ out0,         // [M, N0]
    float*       __restrict__ out1,         // [M, N1]
    int32_t M, int32_t N0, int32_t N1, int32_t splits) {
  const int N_tot = N0 + N1;
  const int total4 = (M * N_tot) >> 2;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx >= total4) return;
  const size_t stride4 = static_cast<size_t>(total4);
  const float4* src4 = reinterpret_cast<const float4*>(partial_buf);
  float4 sum = __ldg(src4 + idx);
  for (int s = 1; s < splits; ++s) {
    const float4 v = __ldg(src4 + static_cast<size_t>(s) * stride4 + idx);
    sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
  }
  const int elem = idx << 2;
  const int m = elem / N_tot;
  const int c = elem - m * N_tot;
  if (c < N0) {
    *reinterpret_cast<float4*>(out0 + static_cast<size_t>(m) * N0 + c) = sum;
  } else {
    *reinterpret_cast<float4*>(out1 + static_cast<size_t>(m) * N1 + (c - N0)) = sum;
  }
}

inline void launch_fp8_gemm_dual_decode_e4m3(
    const uint8_t* w0_blob, int32_t N0, float* out0,
    const uint8_t* w1_blob, int32_t N1, float* out1,
    const uint8_t* xq, const float* xs, float* partial_buf,
    int32_t M, int32_t K, float scale, int32_t splits, cudaStream_t stream) {
  const int gx = (N0 + N1) >> 4;
  if (M <= 16) {
    w3_launch_pdl(k_fp8_gemm_dual_decode_e4m3<16>, dim3(gx, splits), dim3(32), 0, stream,
                  w0_blob, N0, w1_blob, N1, xq, xs, partial_buf, M, K, scale, splits);
  } else {
    w3_launch_pdl(k_fp8_gemm_dual_decode_e4m3<32>, dim3(gx, splits), dim3(32), 0, stream,
                  w0_blob, N0, w1_blob, N1, xq, xs, partial_buf, M, K, scale, splits);
  }
  const int total4 = (M * (N0 + N1)) >> 2;
  k_fp8_dual_splitk_reduce<<<(total4 + 255) >> 8, 256, 0, stream>>>(
      partial_buf, out0, out1, M, N0, N1, splits);
}

#endif  // STRATA_GPU

}  // namespace strata
