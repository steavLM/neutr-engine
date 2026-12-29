// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_blackwell_tma_splitk.cuh — Blackwell sm_120a/sm_121a
//   1-Wave Split-K + 2-D Hardware TMA Reduce-Store (`cp.reduce.async.bulk.tensor.2d`)
//   Low-M (M in [1..16]) BF16/FP16 Decode GEMM Primitive
//
// Computes: Y[M, N] = X[M, K] @ W[N, K]^T   (row-major X, W, Y)
//
// Desktop targets:
//   - NVIDIA DGX Spark GB10   (Blackwell sm_121a:  48 SMs, 24 MiB L2)
//   - NVIDIA GeForce RTX 5090 (Blackwell sm_120a: 170 SMs, 96 MiB L2)
//   - NVIDIA GeForce RTX 4090 / RTX 3090 (sm_89 / sm_86): deterministic
//     two-stage Split-K path.
//
// Safety & KL0 Determinism Contract:
//   - Backend 1 (`DETERMINISTIC_TWO_STAGE`):
//       Stage 1 writes partial FP32 tiles `[split_k, M, N]`.
//       Stage 2 reduces across `0..split_k-1` in strict ascending order via
//       `__fadd_rn` -> exact 0-ULP bit-identical output across runs.
//   - Backend 2 (`TMA_2D_REDUCE_ADD`):
//       Hardware 2-D TMA atomic FP32 reduce-add (`cp.reduce.async.bulk.tensor.2d
//       .global.shared::cta.add.tile.bulk_group`) directly into pre-zeroed FP32
//       output `[M, N]` (0 B intermediate `[split_k, M, N]` workspace, hardware
//       OOB boundary clipping on both M and N axes, 100% CUDA-Graphable).
//       Because cross-CTA atomic FP32 add order is non-deterministic,
//       `SplitKDispatchPolicy::resolve_mode()` enforces the hard invariant:
//         if (kl0_deterministic) -> always returns DETERMINISTIC_TWO_STAGE.
//       Opt-in via `kl0_deterministic = false` AND `STRATA_TMA_SPLITK_REDUCE=1`
//       (default OFF; desktop Blackwell `sm_120a` / `sm_121a` fast paths only).
//
// Register & SMEM Discipline:
//   - Tile: BM=16, BN=64, BK=64, 128 threads/CTA (4 warps), 2-stage cp.async
//     double buffer -> 20 KiB static SMEM (reused via union for 128B-aligned
//     4 KiB epilogue `out_tile[16][64]`), 0 B register/lmem/stack spills.
// =============================================================================
#pragma once
#ifndef STRATA_COMMON_BLACKWELL_TMA_SPLITK_CUH
#define STRATA_COMMON_BLACKWELL_TMA_SPLITK_CUH

#include "strata_arch_macros.h"

#if defined(__CUDACC__) && !STRATA_IS_HIP_AMD_ENABLED

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#if defined(__unix__) || defined(__APPLE__)
#  include <dlfcn.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>

#include "ptx_primitives.cuh"
#include "strata_env.h"

namespace strata {
namespace blackwell_tma_splitk {

// =============================================================================
// Tile Geometry Constants
// =============================================================================
static constexpr int32_t kBM      = 16;   // Low-M decode tile (M in [1..16] = 1 M-tile)
static constexpr int32_t kBN      = 64;   // 4 warps x 16 cols/warp (2x m16n8k16 per warp)
static constexpr int32_t kBK      = 64;   // 128B per row (exact cache line; 8 uint4 chunks)
static constexpr int32_t kStages  = 2;    // 20 KiB static SMEM -> 4-5 CTAs/SM on GB10/5090
static constexpr int32_t kThreads = 128;  // 4 warps/CTA

// =============================================================================
// Reduction Backend Mode & Strict KL0 Dispatch Policy
// =============================================================================
enum class SplitKReduceMode : int32_t {
  DETERMINISTIC_TWO_STAGE = 0,
  TMA_2D_REDUCE_ADD       = 1,
};

struct SplitKDispatchPolicy {
  bool kl0_deterministic    = true;
  bool allow_tma_reduce_env = false;  // Opt-in via STRATA_TMA_SPLITK_REDUCE=1 (default OFF)
  bool force_two_stage_env  = false;  // Opt-in via STRATA_TMA_SPLITK_REDUCE=2 (deterministic two-stage)

  inline bool is_enabled_via_env() const noexcept {
    return allow_tma_reduce_env || force_two_stage_env;
  }

  static inline SplitKDispatchPolicy from_env(bool kl0_det = true) noexcept {
    SplitKDispatchPolicy p{};
    p.kl0_deterministic = kl0_det;
    const int32_t raw_i = strata_env_int("STRATA_TMA_SPLITK_REDUCE", -1, -1, 2);
    if (raw_i == 2) {
      p.force_two_stage_env  = true;
      p.allow_tma_reduce_env = false;
    } else {
      p.allow_tma_reduce_env = strata_env_bool("STRATA_TMA_SPLITK_REDUCE", false);
      p.force_two_stage_env  = false;
    }
    return p;
  }

  // Hard invariant: when kl0_deterministic or force_two_stage_env is true,
  // always return DETERMINISTIC_TWO_STAGE regardless of hardware.
  inline SplitKReduceMode resolve_mode(bool device_supports_tma = true) const noexcept {
    if (kl0_deterministic || force_two_stage_env) {
      return SplitKReduceMode::DETERMINISTIC_TWO_STAGE;
    }
    if (allow_tma_reduce_env && device_supports_tma) {
      return SplitKReduceMode::TMA_2D_REDUCE_ADD;
    }
    return SplitKReduceMode::DETERMINISTIC_TWO_STAGE;
  }
};

struct SplitKLaunchPlan {
  int32_t          M               = 0;
  int32_t          N               = 0;
  int32_t          K               = 0;
  int32_t          sm_count        = 0;
  int32_t          n_tiles_m       = 0;
  int32_t          n_tiles_n       = 0;
  int32_t          k_tiles         = 0;
  int32_t          split_k         = 1;
  int32_t          total_ctas      = 0;
  float            wave_efficiency = 0.0f;
  SplitKReduceMode mode            = SplitKReduceMode::DETERMINISTIC_TWO_STAGE;
  size_t           workspace_bytes = 0;
};

// =============================================================================
// Low-Level PTX Primitives (Blackwell TMA 2-D Reduce-Store + L2-Prefetch cp.async)
// =============================================================================
namespace ptx {

// Order prior generic-proxy SMEM writes before TMA async-proxy SMEM reads.
__device__ __forceinline__ void fence_proxy_async_shared_cta() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}

// Hardware 2-D TMA atomic FP32 reduce-add: global[tmap, {col, row}] += smem_tile
// OOB coordinates beyond globalDim are hardware-clipped automatically.
__device__ __forceinline__ void cp_reduce_async_bulk_tensor_2d_add(
    const CUtensorMap* tmap,
    int32_t col,
    int32_t row,
    const void* smem_src) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_src));
  asm volatile(
      "cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group "
      "[%0, {%1, %2}], [%3];\n"
      :: "l"(tmap), "r"(col), "r"(row), "r"(smem_addr)
      : "memory");
#else
  (void)tmap; (void)col; (void)row; (void)smem_src;
#if defined(__CUDA_ARCH__)
  asm volatile("trap;\n");
#endif
#endif
}

__device__ __forceinline__ void cp_async_bulk_commit_group() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_bulk_wait_group_read() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

// Predicated 16B cp.async.cg with L2::256B streaming prefetch (bypasses L1 for weights)
__device__ __forceinline__ void cp_async_cg_16_l2_pred(
    void* smem_ptr, const void* gmem_ptr, bool pred) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const int src_size = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
               :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
#else
  if (pred) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
  else      *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

// Unified BF16/FP16 m16n8k16 Tensor Core MMA wrapper
template <typename ElemT>
__device__ __forceinline__ void mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) noexcept {
  if constexpr (std::is_same_v<ElemT, __nv_bfloat16>) {
    strata::ptx::mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
  } else {
    static_assert(std::is_same_v<ElemT, __half>, "ElemT must be __nv_bfloat16 or __half");
    strata::ptx::mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
  }
}

template <typename ElemT>
__device__ __forceinline__ ElemT float_to_elem(float v) noexcept {
  if constexpr (std::is_same_v<ElemT, __nv_bfloat16>) {
    return __float2bfloat16_rn(v);
  } else {
    return __float2half_rn(v);
  }
}

template <typename ElemT>
__device__ __forceinline__ uint32_t float2_to_elem2_packed(float a, float b) noexcept {
  if constexpr (std::is_same_v<ElemT, __nv_bfloat16>) {
    const __nv_bfloat162 h2 = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
  } else {
    const __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
  }
}

}  // namespace ptx

// =============================================================================
// Dynamic Driver API Resolution (`cuTensorMapEncodeTiled`) & Device Queries
// =============================================================================
namespace detail {

using PfnCuTensorMapEncodeTiled = decltype(&cuTensorMapEncodeTiled);

static inline PfnCuTensorMapEncodeTiled resolve_cuTensorMapEncodeTiled() noexcept {
  static PfnCuTensorMapEncodeTiled s_fn = []() -> PfnCuTensorMapEncodeTiled {
#if defined(__unix__) || defined(__APPLE__)
    void* sym = dlsym(RTLD_DEFAULT, "cuTensorMapEncodeTiled");
    if (sym != nullptr) {
      return reinterpret_cast<PfnCuTensorMapEncodeTiled>(sym);
    }
    void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (lib == nullptr) {
      lib = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    }
    if (lib != nullptr) {
      sym = dlsym(lib, "cuTensorMapEncodeTiled");
      if (sym != nullptr) {
        return reinterpret_cast<PfnCuTensorMapEncodeTiled>(sym);
      }
    }
    return nullptr;
#else
    return &cuTensorMapEncodeTiled;
#endif
  }();
  return s_fn;
}

struct DeviceCapsCache {
  static constexpr int32_t kMaxDevs = 16;
  std::mutex mu;
  bool    valid[kMaxDevs]      = {};
  int32_t sm_count[kMaxDevs]   = {};
  int32_t cc_major[kMaxDevs]   = {};
  int32_t cc_minor[kMaxDevs]   = {};

  inline void get(int32_t dev, int32_t& out_sm, int32_t& out_maj, int32_t& out_min) noexcept {
    if (dev < 0) {
      if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        dev = 0;
      }
    }
    if (dev >= 0 && dev < kMaxDevs && valid[dev]) {
      out_sm  = sm_count[dev];
      out_maj = cc_major[dev];
      out_min = cc_minor[dev];
      return;
    }
    std::lock_guard<std::mutex> lk(mu);
    if (dev >= 0 && dev < kMaxDevs && valid[dev]) {
      out_sm  = sm_count[dev];
      out_maj = cc_major[dev];
      out_min = cc_minor[dev];
      return;
    }
    int sm = 48, maj = 8, min = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
      (void)cudaGetLastError();
      sm = 48;
    }
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
      (void)cudaGetLastError();
      maj = 8;
    }
    if (cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
      (void)cudaGetLastError();
      min = 0;
    }
    if (dev >= 0 && dev < kMaxDevs) {
      sm_count[dev] = sm;
      cc_major[dev] = maj;
      cc_minor[dev] = min;
      valid[dev]    = true;
    }
    out_sm  = sm;
    out_maj = maj;
    out_min = min;
  }
};

static inline DeviceCapsCache& device_caps_cache() noexcept {
  static DeviceCapsCache s_cache;
  return s_cache;
}

}  // namespace detail

inline int32_t query_device_sm_count(int32_t device_id = -1) noexcept {
  int32_t sm = 48, maj = 8, min = 0;
  detail::device_caps_cache().get(device_id, sm, maj, min);
  return sm;
}

// Forward declaration for binaryVersion check in device_supports_tma_reduce().
template <typename ElemT, bool K_ALIGNED8>
__global__ __launch_bounds__(kThreads, 4)
void k_splitk_gemm_tma_reduce(
    const ElemT* __restrict__ d_x,
    const ElemT* __restrict__ d_w,
    const __grid_constant__ CUtensorMap tmap_out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t split_k);

inline bool device_supports_tma_reduce(int32_t device_id = -1) noexcept {
  int32_t sm = 48, maj = 8, min = 0;
  detail::device_caps_cache().get(device_id, sm, maj, min);
  if (maj < 12 || detail::resolve_cuTensorMapEncodeTiled() == nullptr) {
    return false;
  }
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, k_splitk_gemm_tma_reduce<__nv_bfloat16, true>) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return (attr.binaryVersion >= 120);
}

// Build 2-D TMA descriptor for FP32 output matrix Y[M, N] (row-major).
// Hardware OOB clipping handles partial M (< BM) and partial N (% BN != 0) tiles.
// Constraints: global_ptr 16B aligned, row stride (N * 4B) multiple of 16B (N % 4 == 0).
inline bool make_tma2d_f32_reduce_desc(
    CUtensorMap* out,
    float*       global_ptr,
    int32_t      M,
    int32_t      N) noexcept {
  if (out == nullptr || global_ptr == nullptr || M <= 0 || N <= 0) return false;
  if ((N & 3) != 0) return false;
  if ((reinterpret_cast<uintptr_t>(global_ptr) & 15u) != 0u) return false;

  auto encode_fn = detail::resolve_cuTensorMapEncodeTiled();
  if (encode_fn == nullptr) return false;

  const cuuint64_t global_dim[2]     = {static_cast<cuuint64_t>(N), static_cast<cuuint64_t>(M)};
  const cuuint64_t global_strides[1] = {static_cast<cuuint64_t>(N) * sizeof(float)};
  const cuuint32_t box_dim[2]        = {static_cast<cuuint32_t>(kBN), static_cast<cuuint32_t>(kBM)};
  const cuuint32_t elem_strides[2]   = {1u, 1u};

  const CUresult res = encode_fn(
      out,
      CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
      2u,
      reinterpret_cast<void*>(global_ptr),
      global_dim,
      global_strides,
      box_dim,
      elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return (res == CUDA_SUCCESS);
}

// =============================================================================
// 1-Wave Split-K Scheduler
// =============================================================================
// Targets 1 full occupancy wave across GPU SMs:
//   - 48-SM GB10 (<=64 SMs): targets 2-4 CTAs/SM (96-192 CTAs) maximizing wave
//     efficiency to eliminate tail waves on shapes like N=6656 (104 tiles) / N=4096 (64 tiles).
//   - 170-SM RTX 5090 / 128-SM RTX 4090 (>64 SMs): targets ~2*SM CTAs (e.g. 340 CTAs).
inline int32_t choose_1wave_split_k(
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t sm_count,
    int32_t max_split_k = 16) noexcept {
  if (M <= 0 || N <= 0 || K <= 0 || sm_count <= 0) return 1;
  const int32_t n_tiles_m = (M + kBM - 1) / kBM;
  const int32_t n_tiles_n = (N + kBN - 1) / kBN;
  const int32_t k_tiles   = (K + kBK - 1) / kBK;
  const int32_t base_ctas = n_tiles_m * n_tiles_n;
  if (k_tiles <= 1 || base_ctas <= 0) return 1;

  // Keep >= 512 K elements (8 BK-tiles) per split so prologue/epilogue stays amortized.
  const int32_t k_cap = std::max<int32_t>(1, K / 512);
  const int32_t s_max = std::min<int32_t>(max_split_k, std::min<int32_t>(k_tiles, k_cap));
  if (s_max <= 1) return 1;

  const int32_t target_wave_ctas = (sm_count <= 64) ? (sm_count * 4) : (sm_count * 2);
  const int32_t min_wave_ctas    = (sm_count <= 64) ? (sm_count * 2) : sm_count;

  const int32_t s_hi = std::min<int32_t>(
      s_max,
      std::max<int32_t>(3, (target_wave_ctas + base_ctas - 1) / base_ctas));

  int32_t best_s     = 1;
  float   best_score = -1.0f;

  for (int32_t s = 1; s <= s_hi; ++s) {
    const int32_t ctas = base_ctas * s;
    if (s > 1 && ctas > target_wave_ctas + sm_count) break;
    const int32_t waves = (ctas + sm_count - 1) / sm_count;
    const float   eff   = static_cast<float>(ctas) / static_cast<float>(waves * sm_count);
    const float   sat   = (ctas >= min_wave_ctas)
                              ? 1.0f
                              : (static_cast<float>(ctas) / static_cast<float>(min_wave_ctas));
    const float   score = eff * 0.65f + sat * 0.35f - 0.015f * static_cast<float>(s - 1);
    if (score > best_score) {
      best_score = score;
      best_s     = s;
    }
  }
  return best_s;
}

// =============================================================================
// Shared Memory Layout (20 KiB Total; 128B Aligned Union)
// =============================================================================
union alignas(128) SplitKSmem {
  struct {
    alignas(128) uint4 x[kStages][kBM][kBK / 8];  // [2][16][8] uint4 =  4,096 B
    alignas(128) uint4 w[kStages][kBN][kBK / 8];  // [2][64][8] uint4 = 16,384 B
  } pipe;
  alignas(128) float out_tile[kBM][kBN];          // [16][64]   float =  4,096 B
};

static_assert(sizeof(SplitKSmem) == 20480, "SplitKSmem must stay 20 KiB for 4-5 CTAs/SM");
static_assert(alignof(SplitKSmem) == 128, "SplitKSmem must be 128B aligned for TMA");

// =============================================================================
// Device Core: Shared 2-Stage Pipelined Tensor Core Tile Accumulator
// =============================================================================
namespace detail {

// Issue one K-tile (BK=64) of X[16,64] and W[64,64] into SMEM stage `st`
// with XOR-swizzled 16B chunk column index `c ^ (row & 7)` -> 0 bank conflicts.
template <typename ElemT, bool K_ALIGNED8>
__device__ __forceinline__ void load_k_tile_async(
    SplitKSmem& smem,
    int32_t st,
    const ElemT* __restrict__ d_x,
    const ElemT* __restrict__ d_w,
    int32_t m_base,
    int32_t n_base,
    int32_t k_base,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t tid) noexcept {
  const int32_t lane_row = tid >> 3;  // 0..15
  const int32_t col_c    = tid & 7;   // 0..7 (each chunk = 8 ElemT = 16B)
  const int32_t k_col    = k_base + (col_c << 3);
  const int32_t sw_c_x   = col_c ^ (lane_row & 7);

  // Load X[16, 64]: 1 uint4 per thread (cached in L1 + L2 via cp.async.ca)
  {
    const int32_t m_row  = m_base + lane_row;
    const bool    row_ok = (m_row < M);
    uint4* dst = &smem.pipe.x[st][lane_row][sw_c_x];
    if constexpr (K_ALIGNED8) {
      const bool pred = row_ok && (k_col < K);
      const int32_t safe_m = row_ok ? m_row : 0;
      const int32_t safe_k = (k_col < K) ? k_col : 0;
      const ElemT* src = d_x + static_cast<size_t>(safe_m) * static_cast<size_t>(K) + safe_k;
      strata::ptx::cp_async_ca_16_pred(dst, src, pred);
    } else {
      ElemT* dst_e = reinterpret_cast<ElemT*>(dst);
      *dst = make_uint4(0u, 0u, 0u, 0u);
      if (row_ok && k_col < K) {
        const ElemT* src = d_x + static_cast<size_t>(m_row) * static_cast<size_t>(K) + k_col;
        const int32_t rem = min(8, K - k_col);
        for (int32_t e = 0; e < rem; ++e) dst_e[e] = src[e];
      }
    }
  }

  // Load W[64, 64]: 4 uint4 per thread (L1-bypass streaming L2::256B via cp.async.cg)
  #pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const int32_t w_local = (i << 4) + lane_row;  // 0..63
    const int32_t n_row   = n_base + w_local;
    const bool    row_ok  = (n_row < N);
    const int32_t sw_c_w  = col_c ^ (w_local & 7);
    uint4* dst = &smem.pipe.w[st][w_local][sw_c_w];
    if constexpr (K_ALIGNED8) {
      const bool pred = row_ok && (k_col < K);
      const int32_t safe_n = row_ok ? n_row : 0;
      const int32_t safe_k = (k_col < K) ? k_col : 0;
      const ElemT* src = d_w + static_cast<size_t>(safe_n) * static_cast<size_t>(K) + safe_k;
      ptx::cp_async_cg_16_l2_pred(dst, src, pred);
    } else {
      ElemT* dst_e = reinterpret_cast<ElemT*>(dst);
      *dst = make_uint4(0u, 0u, 0u, 0u);
      if (row_ok && k_col < K) {
        const ElemT* src = d_w + static_cast<size_t>(n_row) * static_cast<size_t>(K) + k_col;
        const int32_t rem = min(8, K - k_col);
        for (int32_t e = 0; e < rem; ++e) dst_e[e] = src[e];
      }
    }
  }
}

// Compute 2 m16n8k16 tiles (16 rows x 16 cols per warp -> 16 x 64 per CTA) across [tile_begin, tile_end).
// Guaranteed 8 FP32 accumulator registers per thread (0 spills).
template <typename ElemT, bool K_ALIGNED8>
__device__ __forceinline__ void compute_splitk_tile(
    SplitKSmem& smem,
    const ElemT* __restrict__ d_x,
    const ElemT* __restrict__ d_w,
    int32_t m_base,
    int32_t n_base,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t tile_begin,
    int32_t tile_end,
    float (&c0)[4],
    float (&c1)[4]) noexcept {
  const int32_t tid     = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane    = tid & 31;

  c0[0] = c0[1] = c0[2] = c0[3] = 0.0f;
  c1[0] = c1[1] = c1[2] = c1[3] = 0.0f;

  const int32_t n_k_tiles = tile_end - tile_begin;
  if (n_k_tiles <= 0) return;

  // Precompute ldmatrix.x4 static row/col offsets for A (X) and B (W)
  const int32_t a_row      = lane & 15;
  const int32_t a_c_off    = lane >> 4;                              // 0 or 1
  const int32_t w_base     = warp_id << 4;                           // 0, 16, 32, 48
  const int32_t b_row      = w_base + (lane & 7) + ((lane >> 4) << 3);
  const int32_t b_c_off    = (lane >> 3) & 1;                        // 0 or 1

  // Prologue: load first K-tile into stage 0
  load_k_tile_async<ElemT, K_ALIGNED8>(
      smem, 0, d_x, d_w, m_base, n_base, tile_begin * kBK, M, N, K, tid);
  if constexpr (K_ALIGNED8) {
    strata::ptx::cp_async_commit();
  }

  // Mainloop: 2-stage software pipeline (overlap global loads of t+1 with MMA of t)
  for (int32_t t = 0; t < n_k_tiles; ++t) {
    const int32_t cur = t & 1;
    const int32_t nxt = cur ^ 1;

    if (t + 1 < n_k_tiles) {
      load_k_tile_async<ElemT, K_ALIGNED8>(
          smem, nxt, d_x, d_w, m_base, n_base, (tile_begin + t + 1) * kBK, M, N, K, tid);
      if constexpr (K_ALIGNED8) {
        strata::ptx::cp_async_commit();
        strata::ptx::cp_async_wait<1>();
      }
    } else {
      if constexpr (K_ALIGNED8) {
        strata::ptx::cp_async_wait<0>();
      }
    }
    __syncthreads();

    // 4 x m16n8k16 steps covering BK = 64
    #pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) {
      const int32_t k_chunk = ks << 1;
      const int32_t a_sw_c  = (k_chunk + a_c_off) ^ (a_row & 7);
      const int32_t b_sw_c  = (k_chunk + b_c_off) ^ (b_row & 7);

      uint32_t a0, a1, a2, a3;
      uint32_t b0_0, b1_0, b0_1, b1_1;
      strata::ptx::ldmatrix_x4(a0, a1, a2, a3, &smem.pipe.x[cur][a_row][a_sw_c]);
      strata::ptx::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &smem.pipe.w[cur][b_row][b_sw_c]);

      ptx::mma_m16n8k16<ElemT>(c0[0], c0[1], c0[2], c0[3], a0, a1, a2, a3, b0_0, b1_0);
      ptx::mma_m16n8k16<ElemT>(c1[0], c1[1], c1[2], c1[3], a0, a1, a2, a3, b0_1, b1_1);
    }

    __syncthreads();
  }
}

}  // namespace detail

// =============================================================================
// Kernel 1a: Direct Split-K=1 Baseline (Zero Workspace, Single Kernel Launch)
// =============================================================================
template <typename ElemT, bool K_ALIGNED8>
__global__ __launch_bounds__(kThreads, 4)
void k_splitk_gemm_direct(
    const ElemT* __restrict__ d_x,
    const ElemT* __restrict__ d_w,
    ElemT*       __restrict__ d_y_elem,
    float*       __restrict__ d_y_f32,
    int32_t M,
    int32_t N,
    int32_t K) {
  __shared__ SplitKSmem smem;

  const int32_t n_base  = static_cast<int32_t>(blockIdx.x) * kBN;
  const int32_t m_base  = static_cast<int32_t>(blockIdx.z) * kBM;
  const int32_t k_tiles = (K + kBK - 1) / kBK;

  float c0[4], c1[4];
  detail::compute_splitk_tile<ElemT, K_ALIGNED8>(
      smem, d_x, d_w, m_base, n_base, M, N, K, 0, k_tiles, c0, c1);

  const int32_t tid     = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane    = tid & 31;
  const int32_t g       = lane >> 2;
  const int32_t t       = lane & 3;

  const int32_t r0      = m_base + g;
  const int32_t r1      = m_base + g + 8;
  const int32_t col0    = n_base + (warp_id << 4) + (t << 1);
  const int32_t col1    = col0 + 8;

  auto store_pair = [&](int32_t row, int32_t col, float v0, float v1) {
    if (row >= M) return;
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(N) + static_cast<size_t>(col);
    if (col + 1 < N) {
      if (d_y_f32 != nullptr) {
        if ((base & 1u) == 0u) {
          *reinterpret_cast<float2*>(d_y_f32 + base) = make_float2(v0, v1);
        } else {
          d_y_f32[base]     = v0;
          d_y_f32[base + 1] = v1;
        }
      }
      if (d_y_elem != nullptr) {
        if ((base & 1u) == 0u) {
          *reinterpret_cast<uint32_t*>(d_y_elem + base) = ptx::float2_to_elem2_packed<ElemT>(v0, v1);
        } else {
          d_y_elem[base]     = ptx::float_to_elem<ElemT>(v0);
          d_y_elem[base + 1] = ptx::float_to_elem<ElemT>(v1);
        }
      }
    } else if (col < N) {
      if (d_y_f32  != nullptr) d_y_f32[base]  = v0;
      if (d_y_elem != nullptr) d_y_elem[base] = ptx::float_to_elem<ElemT>(v0);
    }
  };

  store_pair(r0, col0, c0[0], c0[1]);
  store_pair(r1, col0, c0[2], c0[3]);
  store_pair(r0, col1, c1[0], c1[1]);
  store_pair(r1, col1, c1[2], c1[3]);
}

// =============================================================================
// Kernel 1b: Backend 1 (`DETERMINISTIC_TWO_STAGE`) Stage 1 -> FP32 Partials
//   Writes partial FP32 tiles `[split_k, M, N]` cleanly.
// =============================================================================
template <typename ElemT, bool K_ALIGNED8>
__global__ __launch_bounds__(kThreads, 4)
void k_splitk_gemm_stage1_partials(
    const ElemT* __restrict__ d_x,
    const ElemT* __restrict__ d_w,
    float*       __restrict__ d_partials,  // [split_k, M, N] FP32
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t split_k) {
  __shared__ SplitKSmem smem;

  const int32_t n_base     = static_cast<int32_t>(blockIdx.x) * kBN;
  const int32_t split_idx  = static_cast<int32_t>(blockIdx.y);
  const int32_t m_base     = static_cast<int32_t>(blockIdx.z) * kBM;
  const int32_t k_tiles    = (K + kBK - 1) / kBK;
  const int32_t tile_begin = (split_idx * k_tiles) / split_k;
  const int32_t tile_end   = ((split_idx + 1) * k_tiles) / split_k;

  float c0[4], c1[4];
  detail::compute_splitk_tile<ElemT, K_ALIGNED8>(
      smem, d_x, d_w, m_base, n_base, M, N, K, tile_begin, tile_end, c0, c1);

  const int32_t tid     = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane    = tid & 31;
  const int32_t g       = lane >> 2;
  const int32_t t       = lane & 3;

  const int32_t r0      = m_base + g;
  const int32_t r1      = m_base + g + 8;
  const int32_t col0    = n_base + (warp_id << 4) + (t << 1);
  const int32_t col1    = col0 + 8;
  const size_t  s_off   = static_cast<size_t>(split_idx) * static_cast<size_t>(M) * static_cast<size_t>(N);

  auto store_partial = [&](int32_t row, int32_t col, float v0, float v1) {
    if (row >= M) return;
    const size_t base = s_off + static_cast<size_t>(row) * static_cast<size_t>(N) + static_cast<size_t>(col);
    if (col + 1 < N) {
      if ((base & 1u) == 0u) {
        *reinterpret_cast<float2*>(d_partials + base) = make_float2(v0, v1);
      } else {
        d_partials[base]     = v0;
        d_partials[base + 1] = v1;
      }
    } else if (col < N) {
      d_partials[base] = v0;
    }
  };

  store_partial(r0, col0, c0[0], c0[1]);
  store_partial(r1, col0, c0[2], c0[3]);
  store_partial(r0, col1, c1[0], c1[1]);
  store_partial(r1, col1, c1[2], c1[3]);
}

// =============================================================================
// Kernel 1c: Backend 1 (`DETERMINISTIC_TWO_STAGE`) Stage 2 Strict Reduction
//   Reduces `[split_k, M, N]` across s = 0..split_k-1 via strict `__fadd_rn`
//   -> exact 0-ULP bit-identical determinism across runs.
// =============================================================================
template <typename ElemT>
__global__ __launch_bounds__(256, 4)
void k_splitk_det_reduce_stage2(
    const float* __restrict__ d_partials,  // [split_k, M, N]
    ElemT*       __restrict__ d_y_elem,    // [M, N] optional
    float*       __restrict__ d_y_f32,     // [M, N] optional
    size_t mn,
    int32_t split_k) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= mn) return;

  // Strict ascending accumulation order 0..split_k-1 with explicit IEEE-754 RN add
  float acc = d_partials[idx];
  for (int32_t s = 1; s < split_k; ++s) {
    acc = __fadd_rn(acc, d_partials[static_cast<size_t>(s) * mn + idx]);
  }
  if (d_y_f32  != nullptr) d_y_f32[idx]  = acc;
  if (d_y_elem != nullptr) d_y_elem[idx] = ptx::float_to_elem<ElemT>(acc);
}

// =============================================================================
// Kernel 2a: Backend 2 (`TMA_2D_REDUCE_ADD`) — Blackwell sm_120a/sm_121a
//   Computes [BM=16, BN=64] FP32 accumulator tile in registers, stages to
//   128B-aligned `__shared__ float out_tile[16][64]`, issues
//   `fence.proxy.async.shared::cta`, and Thread 0 fires hardware 2-D TMA
//   `cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group`
//   directly into pre-zeroed FP32 output (0 B workspace, automatic OOB clipping).
// =============================================================================
template <typename ElemT, bool K_ALIGNED8>
__global__ __launch_bounds__(kThreads, 4)
void k_splitk_gemm_tma_reduce(
    const ElemT* __restrict__ d_x,
    const ElemT* __restrict__ d_w,
    const __grid_constant__ CUtensorMap tmap_out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t split_k) {
  __shared__ SplitKSmem smem;

  const int32_t n_base     = static_cast<int32_t>(blockIdx.x) * kBN;
  const int32_t split_idx  = static_cast<int32_t>(blockIdx.y);
  const int32_t m_base     = static_cast<int32_t>(blockIdx.z) * kBM;
  const int32_t k_tiles    = (K + kBK - 1) / kBK;
  const int32_t tile_begin = (split_idx * k_tiles) / split_k;
  const int32_t tile_end   = ((split_idx + 1) * k_tiles) / split_k;

  float c0[4], c1[4];
  detail::compute_splitk_tile<ElemT, K_ALIGNED8>(
      smem, d_x, d_w, m_base, n_base, M, N, K, tile_begin, tile_end, c0, c1);

  // compute_splitk_tile ends with __syncthreads(), so pipe SMEM is free to
  // reuse as 128B-aligned `smem.out_tile[16][64]`.
  const int32_t tid     = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane    = tid & 31;
  const int32_t g       = lane >> 2;
  const int32_t t       = lane & 3;
  const int32_t col0    = (warp_id << 4) + (t << 1);
  const int32_t col1    = col0 + 8;

  *reinterpret_cast<float2*>(&smem.out_tile[g][col0])     = make_float2(c0[0], c0[1]);
  *reinterpret_cast<float2*>(&smem.out_tile[g + 8][col0]) = make_float2(c0[2], c0[3]);
  *reinterpret_cast<float2*>(&smem.out_tile[g][col1])     = make_float2(c1[0], c1[1]);
  *reinterpret_cast<float2*>(&smem.out_tile[g + 8][col1]) = make_float2(c1[2], c1[3]);

  // Make generic-proxy SMEM writes visible to async-proxy TMA engine across CTA
  ptx::fence_proxy_async_shared_cta();
  __syncthreads();

  // Thread 0 fires 2-D TMA hardware atomic FP32 add directly to global/L2 output
  if (tid == 0) {
    ptx::cp_reduce_async_bulk_tensor_2d_add(&tmap_out, n_base, m_base, smem.out_tile);
    ptx::cp_async_bulk_commit_group();
    ptx::cp_async_bulk_wait_group_read<0>();
  }
  __syncthreads();
}

// =============================================================================
// Kernel 2b: Lightweight Vectorized FP32 -> BF16/FP16 Cast Kernel
//   (Omitted completely when caller consumes FP32 directly in fused RMSNorm/res)
// =============================================================================
template <typename ElemT>
__global__ __launch_bounds__(256, 4)
void k_cast_f32_to_elem(
    const float* __restrict__ d_in_f32,
    ElemT*       __restrict__ d_out_elem,
    size_t mn) {
  const size_t vec_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t base    = vec_idx << 2;
  if (base + 3 < mn) {
    const float4 v = *reinterpret_cast<const float4*>(d_in_f32 + base);
    uint2 packed;
    packed.x = ptx::float2_to_elem2_packed<ElemT>(v.x, v.y);
    packed.y = ptx::float2_to_elem2_packed<ElemT>(v.z, v.w);
    *reinterpret_cast<uint2*>(d_out_elem + base) = packed;
  } else {
    for (size_t i = base; i < mn; ++i) {
      d_out_elem[i] = ptx::float_to_elem<ElemT>(d_in_f32[i]);
    }
  }
}

// =============================================================================
// Workspace Sizing Helper
// =============================================================================
inline size_t required_workspace_bytes(
    int32_t M,
    int32_t N,
    int32_t split_k,
    SplitKReduceMode mode) noexcept {
  if (mode == SplitKReduceMode::TMA_2D_REDUCE_ADD || split_k <= 1 || M <= 0 || N <= 0) {
    return 0u;
  }
  return static_cast<size_t>(split_k) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
}

// =============================================================================
// Host Dispatcher: 1-Wave Split-K Decode GEMM (100% CUDA-Graphable)
// =============================================================================
template <typename ElemT>
inline cudaError_t launch_splitk_gemm(
    const ElemT* d_x,
    const ElemT* d_w,
    ElemT*       d_y_elem,
    float*       d_y_f32,
    float*       d_partials_ws,
    int32_t      M,
    int32_t      N,
    int32_t      K,
    const SplitKDispatchPolicy& policy,
    cudaStream_t stream           = nullptr,
    int32_t      split_k_override = 0,
    SplitKLaunchPlan* out_plan    = nullptr) noexcept {
  static_assert(std::is_same_v<ElemT, __nv_bfloat16> || std::is_same_v<ElemT, __half>,
                "launch_splitk_gemm supports __nv_bfloat16 and __half");
  if (d_x == nullptr || d_w == nullptr || M <= 0 || N <= 0 || K <= 0) {
    return cudaErrorInvalidValue;
  }
  if (d_y_elem == nullptr && d_y_f32 == nullptr) {
    return cudaErrorInvalidValue;
  }

  const int32_t sm_count  = query_device_sm_count();
  const bool    tma_hw    = device_supports_tma_reduce();
  SplitKReduceMode mode   = policy.resolve_mode(tma_hw);

  const int32_t n_tiles_m = (M + kBM - 1) / kBM;
  const int32_t n_tiles_n = (N + kBN - 1) / kBN;
  const int32_t k_tiles   = (K + kBK - 1) / kBK;

  int32_t split_k = (split_k_override > 0)
                        ? std::min<int32_t>(split_k_override, std::max<int32_t>(1, k_tiles))
                        : choose_1wave_split_k(M, N, K, sm_count);
  split_k = std::max<int32_t>(1, split_k);

  const int32_t total_ctas = n_tiles_m * n_tiles_n * split_k;
  const int32_t waves      = (total_ctas + sm_count - 1) / sm_count;
  const float   wave_eff   = static_cast<float>(total_ctas) / static_cast<float>(waves * sm_count);
  const bool    k_aligned8 = ((K & 7) == 0) &&
                             ((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(d_w) & 15u) == 0u);

  const size_t mn = static_cast<size_t>(M) * static_cast<size_t>(N);

  if (mode == SplitKReduceMode::TMA_2D_REDUCE_ADD) {
    CUtensorMap tmap_out{};
    const bool desc_ok = (d_y_f32 != nullptr) && make_tma2d_f32_reduce_desc(&tmap_out, d_y_f32, M, N);
    if (desc_ok) {
      // 1. Pre-zero FP32 output buffer (100% CUDA-Graphable)
      cudaError_t err = cudaMemsetAsync(d_y_f32, 0, mn * sizeof(float), stream);
      if (err != cudaSuccess) return err;

      // 2. Launch 1-wave Split-K TMA 2-D Reduce-Add kernel (0 B intermediate workspace)
      const dim3 grid(static_cast<uint32_t>(n_tiles_n),
                      static_cast<uint32_t>(split_k),
                      static_cast<uint32_t>(n_tiles_m));
      if (k_aligned8) {
        k_splitk_gemm_tma_reduce<ElemT, true><<<grid, kThreads, 0, stream>>>(
            d_x, d_w, tmap_out, M, N, K, split_k);
      } else {
        k_splitk_gemm_tma_reduce<ElemT, false><<<grid, kThreads, 0, stream>>>(
            d_x, d_w, tmap_out, M, N, K, split_k);
      }
      err = cudaGetLastError();
      if (err != cudaSuccess) return err;

      // 3. Optional lightweight BF16/FP16 cast (skipped when fusing FP32 into RMSNorm/res)
      if (d_y_elem != nullptr) {
        const size_t n_vec = (mn + 3u) >> 2;
        const uint32_t grid_cast = static_cast<uint32_t>((n_vec + 255u) >> 8);
        k_cast_f32_to_elem<ElemT><<<grid_cast, 256, 0, stream>>>(d_y_f32, d_y_elem, mn);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
      }

      if (out_plan != nullptr) {
        out_plan->M               = M;
        out_plan->N               = N;
        out_plan->K               = K;
        out_plan->sm_count        = sm_count;
        out_plan->n_tiles_m       = n_tiles_m;
        out_plan->n_tiles_n       = n_tiles_n;
        out_plan->k_tiles         = k_tiles;
        out_plan->split_k         = split_k;
        out_plan->total_ctas      = total_ctas;
        out_plan->wave_efficiency = wave_eff;
        out_plan->mode            = SplitKReduceMode::TMA_2D_REDUCE_ADD;
        out_plan->workspace_bytes = 0u;
      }
      return cudaSuccess;
    }

    // If TMA descriptor preconditions failed (e.g. N % 4 != 0), fall back to
    // DETERMINISTIC_TWO_STAGE only if workspace is available (or split_k == 1).
    if (split_k > 1 && d_partials_ws == nullptr) {
      return cudaErrorInvalidValue;
    }
    mode = SplitKReduceMode::DETERMINISTIC_TWO_STAGE;
  }

  // Backend 1: DETERMINISTIC_TWO_STAGE (strict KL0-safe path)
  if (split_k == 1) {
    const dim3 grid(static_cast<uint32_t>(n_tiles_n), 1u, static_cast<uint32_t>(n_tiles_m));
    if (k_aligned8) {
      k_splitk_gemm_direct<ElemT, true><<<grid, kThreads, 0, stream>>>(
          d_x, d_w, d_y_elem, d_y_f32, M, N, K);
    } else {
      k_splitk_gemm_direct<ElemT, false><<<grid, kThreads, 0, stream>>>(
          d_x, d_w, d_y_elem, d_y_f32, M, N, K);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  } else {
    if (d_partials_ws == nullptr) {
      return cudaErrorInvalidValue;
    }
    const dim3 grid(static_cast<uint32_t>(n_tiles_n),
                    static_cast<uint32_t>(split_k),
                    static_cast<uint32_t>(n_tiles_m));
    if (k_aligned8) {
      k_splitk_gemm_stage1_partials<ElemT, true><<<grid, kThreads, 0, stream>>>(
          d_x, d_w, d_partials_ws, M, N, K, split_k);
    } else {
      k_splitk_gemm_stage1_partials<ElemT, false><<<grid, kThreads, 0, stream>>>(
          d_x, d_w, d_partials_ws, M, N, K, split_k);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    const uint32_t grid_red = static_cast<uint32_t>((mn + 255u) >> 8);
    k_splitk_det_reduce_stage2<ElemT><<<grid_red, 256, 0, stream>>>(
        d_partials_ws, d_y_elem, d_y_f32, mn, split_k);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  }

  if (out_plan != nullptr) {
    out_plan->M               = M;
    out_plan->N               = N;
    out_plan->K               = K;
    out_plan->sm_count        = sm_count;
    out_plan->n_tiles_m       = n_tiles_m;
    out_plan->n_tiles_n       = n_tiles_n;
    out_plan->k_tiles         = k_tiles;
    out_plan->split_k         = split_k;
    out_plan->total_ctas      = total_ctas;
    out_plan->wave_efficiency = wave_eff;
    out_plan->mode            = SplitKReduceMode::DETERMINISTIC_TWO_STAGE;
    out_plan->workspace_bytes = required_workspace_bytes(M, N, split_k, mode);
  }
  return cudaSuccess;
}

}  // namespace blackwell_tma_splitk
}  // namespace strata

#endif  // defined(__CUDACC__) && !STRATA_IS_HIP_AMD_ENABLED
#endif  // STRATA_COMMON_BLACKWELL_TMA_SPLITK_CUH
