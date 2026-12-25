// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// ptx_primitives.cuh — Shared CUDA/PTX Inline Primitives (Zero-SASS-Change)
// =============================================================================
// Exact verbatim PTX strings, __CUDA_ARCH__ guards, and fallback branches
// unified across:
//   - engines/glimmer/dflash2/dflash2_core_ptx.cuh
//   - engines/glimmer/strata_glimmer_vit.cuh
//   - engines/glimmer/strata_glimmer_mix1_e8p.cuh
//   - engines/qwen/strata_mix1_e8p_kernels.cuh
//
// Zero engine-specific includes; pure host-safe when neither __CUDACC__ nor
// __HIPCC__ is defined.
// =============================================================================
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)

namespace strata {
namespace ptx {

// -----------------------------------------------------------------------------
// cp.async 16-byte global -> shared memory helpers
// -----------------------------------------------------------------------------

__device__ __forceinline__ void cp_async_cg_16_l2(void* smem_ptr, const void* glob_ptr) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(addr), "l"(glob_ptr));
#else
  *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(glob_ptr);
#endif
}

__device__ __forceinline__ void cp_async_ca_16_pred(
    void* smem_ptr, const void* gmem_ptr, bool pred) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const int src_size = pred ? 16 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
#else
  if (pred) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
  else      *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async_cg_16_pred(
    void* smem_ptr, const void* gmem_ptr, bool pred) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const int src_size = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
#else
  if (pred) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
  else      *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async_commit() noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

// -----------------------------------------------------------------------------
// ldmatrix.x4 shared -> register helpers
// -----------------------------------------------------------------------------

// sm_80+ variant (engines/glimmer/strata_glimmer_mix1_e8p.cuh)
__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
#else
  (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

// sm_75+ variant with zero-init fallback (engines/glimmer/strata_glimmer_vit.cuh)
__device__ __forceinline__ void ldmatrix_x4_sm75(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  const uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
  asm volatile(
      "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem));
#else
  (void)ptr;
  r0 = r1 = r2 = r3 = 0u;
#endif
}

// -----------------------------------------------------------------------------
// Tensor Core MMA helpers
// -----------------------------------------------------------------------------

// Native Blackwell sm_120a/sm_121a Block-Scaled NVFP4 Tensor Core MMA:
// D[16,8] += (A[16,64] * SFA) @ (B[64,8] * SFB)
__device__ __forceinline__ void mma_m16n8k64_nvfp4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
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

// Native FP16 Tensor Core MMA: D[16,8] += A[16,16] @ B[16,8]
__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Native BF16 Tensor Core MMA: D[16,8] += A[16,16] @ B[16,8]
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// -----------------------------------------------------------------------------
// Warp / Half-Warp Butterfly Reduction Helpers
// -----------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum(float v) noexcept {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float warp_max(float v) noexcept {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  }
  return v;
}

__device__ __forceinline__ float halfwarp_reduce_sum(float v) noexcept {
  #pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

}  // namespace ptx
}  // namespace strata

#endif  // defined(__CUDACC__) || defined(__HIPCC__)
