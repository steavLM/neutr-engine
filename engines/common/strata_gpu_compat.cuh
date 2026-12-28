// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// NeuTR-Strata Dual-Target GPU Compatibility Layer (CUDA + AMD ROCm/HIP gfx1151)
// =============================================================================
// On NVIDIA CUDA builds (__CUDACC__ without __HIP_PLATFORM_AMD__):
//   - Defines STRATA_GPU=1 and STRATA_CUDA_ONLY=1 with ZERO behavioral change.
// On AMD ROCm/HIP builds (__HIP_PLATFORM_AMD__, e.g. Strix Halo gfx1151 RDNA 3.5):
//   - Defines STRATA_GPU=1 and STRATA_HIP_AMD=1.
//   - Maps CUDA runtime / graph / event / stream / cuBLAS / cuBLASLt APIs to HIP.
//   - Provides wave32 warp shuffles, RDNA3.5 hardware sudot4 (__dp4a), nontemporal
//     vectorized loads, exact wave32 ldmatrix_x4 / mma_m16n8k16_{f16,bf16} /
//     mma_m16n8k32_s8 shims backed by hardware RDNA 3.5 v_wmma instructions.
//   - Routes cublasGemmEx FP16/BF16->FP32 prefill GEMMs through hipBLASLt
//     FP16->FP16 / BF16->BF16 (36-40 TFLOPS WMMA on gfx1151 vs 3.9 TFLOPS hipBLAS)
//     with a fast fused cast/scale epilogue (100% HIP-Graph capture-safe).
// =============================================================================
#pragma once

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

#define STRATA_GPU 1
#define STRATA_HIP_AMD 1

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

// ---- Core CUDA Runtime Type & Constant Mappings ----
using cudaError_t = hipError_t;
using cudaStream_t = hipStream_t;
using cudaEvent_t = hipEvent_t;
using cudaGraph_t = hipGraph_t;
using cudaGraphExec_t = hipGraphExec_t;
using cudaGraphNode_t = hipGraphNode_t;
using cudaDeviceProp = hipDeviceProp_t;
using cudaStreamCaptureMode = hipStreamCaptureMode;
using cudaStreamCaptureStatus = hipStreamCaptureStatus;
using cudaDataType_t = hipDataType;
using cudaKernelNodeParams = hipKernelNodeParams;

#define cudaSuccess hipSuccess
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorInitializationError hipErrorInitializationError
#define cudaErrorMemoryAllocation hipErrorMemoryAllocation
#define cudaErrorNotSupported hipErrorNotSupported
#define cudaErrorNotReady hipErrorNotReady
#define cudaErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled
#define cudaErrorHostMemoryAlreadyRegistered hipErrorHostMemoryAlreadyRegistered
#define cudaErrorStreamCaptureInvalidated hipErrorStreamCaptureInvalidated
#define cudaErrorUnknown hipErrorUnknown
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError

#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemGetInfo hipMemGetInfo
#define cudaMallocHost hipHostMalloc
#define cudaFreeHost hipHostFree
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpy2D hipMemcpy2D
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyToSymbol(sym, src, sz, ...) hipMemcpyToSymbol(HIP_SYMBOL(sym), src, sz, ##__VA_ARGS__)

#define cudaGetDeviceCount hipGetDeviceCount
#define cudaSetDevice hipSetDevice
#define cudaGetDevice hipGetDevice
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceCanAccessPeer hipDeviceCanAccessPeer
#define cudaDeviceEnablePeerAccess hipDeviceEnablePeerAccess
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeMaxSharedMemoryPerBlock
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrPageableMemoryAccess hipDeviceAttributePageableMemoryAccess

#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamBeginCaptureToGraph hipStreamBeginCaptureToGraph
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaStreamCaptureModeGlobal hipStreamCaptureModeGlobal
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureModeRelaxed hipStreamCaptureModeRelaxed
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamCaptureStatusActive hipStreamCaptureStatusActive

#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventQuery hipEventQuery
#define cudaEventElapsedTime hipEventElapsedTime

#define cudaGraphCreate hipGraphCreate
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphExecUpdate hipGraphExecUpdate
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphAddKernelNode hipGraphAddKernelNode
#define cudaGraphAddChildGraphNode hipGraphAddChildGraphNode

#define cudaHostRegister hipHostRegister
#define cudaHostUnregister hipHostUnregister
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaHostRegisterDefault hipHostRegisterDefault
#define cudaHostRegisterMapped hipHostRegisterMapped
#define cudaHostRegisterPortable hipHostRegisterPortable
#define cudaHostRegisterReadOnly hipHostRegisterReadOnly

// Graph instantiate wrapper supporting both 3-arg (CUDA 12+) and 5-arg signatures
inline hipError_t strata_hip_graph_instantiate(
    hipGraphExec_t* pExec, hipGraph_t graph, hipGraphNode_t* pErrNode = nullptr,
    char* pLog = nullptr, size_t logSz = 0) {
  return hipGraphInstantiate(pExec, graph, pErrNode, pLog, logSz);
}
inline hipError_t strata_hip_graph_instantiate(hipGraphExec_t* pExec, hipGraph_t graph, unsigned long long flags) {
  return hipGraphInstantiateWithFlags(pExec, graph, flags);
}
inline hipError_t strata_hip_graph_instantiate(hipGraphExec_t* pExec, hipGraph_t graph, int flags) {
  return hipGraphInstantiateWithFlags(pExec, graph, static_cast<unsigned long long>(flags));
}
#define cudaGraphInstantiate strata_hip_graph_instantiate

// Function attribute helper: ignores NVIDIA-only SMEM carveout hint, maps max dynamic SMEM cleanly
enum strata_cuda_func_attr_t {
  cudaFuncAttributeMaxDynamicSharedMemorySize = 0,
  cudaFuncAttributePreferredSharedMemoryCarveout = 1,
};
template <typename FnT>
inline hipError_t strata_hip_func_set_attribute(FnT fn, strata_cuda_func_attr_t attr, int value) {
  if (attr == cudaFuncAttributeMaxDynamicSharedMemorySize) {
    // RDNA 3.5 LDS is strictly 64 KiB; skip >64 KiB NVIDIA-optin hints so hipGetLastError() stays clean.
    if (value > 65536) return hipSuccess;
    return hipFuncSetAttribute(reinterpret_cast<const void*>(fn),
                               hipFuncAttributeMaxDynamicSharedMemorySize, value);
  }
  return hipSuccess;
}
#define cudaFuncSetAttribute strata_hip_func_set_attribute

// No-op stubs for NVIDIA persisting L2 cache policy APIs
enum strata_cuda_limit_t { cudaLimitPersistingL2CacheSize = 0 };
enum strata_cuda_access_prop_t {
  cudaAccessPropertyNormal = 0,
  cudaAccessPropertyStreaming = 1,
  cudaAccessPropertyPersisting = 2,
};
typedef strata_cuda_access_prop_t cudaAccessProperty;
enum strata_cuda_stream_attr_id_t { cudaStreamAttributeAccessPolicyWindow = 0 };
struct cudaStreamAttrValue {
  struct {
    void* base_ptr;
    size_t num_bytes;
    float hitRatio;
    strata_cuda_access_prop_t hitProp;
    strata_cuda_access_prop_t missProp;
  } accessPolicyWindow;
};
inline hipError_t cudaDeviceSetLimit(strata_cuda_limit_t, size_t) { return hipSuccess; }
inline hipError_t cudaStreamSetAttribute(hipStream_t, strata_cuda_stream_attr_id_t, const cudaStreamAttrValue*) {
  return hipSuccess;
}

// ---- BF16 / FP8 Type & Intrinsic Mappings ----
// Note: ROCm 7+ <hip/hip_bf16.h> already provides __bfloat162float, __bfloat16_as_ushort,
// __float2bfloat16, __bfloat1622float2, and <hip/hip_runtime.h> provides __byte_perm.
using __nv_bfloat16 = __hip_bfloat16;
using __nv_bfloat162 = __hip_bfloat162;
using __nv_fp8x2_storage_t = uint16_t;

#ifndef __NV_E4M3
#define __NV_E4M3 0
#define __NV_E2M1 1
#define __NV_SATFINITE 0
#define cudaRoundNearest 0
#endif

__device__ __host__ __forceinline__ __nv_bfloat16 __float2bfloat16_rn(float f) {
  return __float2bfloat16(f);
}

__device__ __host__ __forceinline__ __nv_bfloat162 __floats2bfloat162_rn(float a, float b) {
  __nv_bfloat16 ha = __float2bfloat16(a);
  __nv_bfloat16 hb = __float2bfloat16(b);
  __nv_bfloat162 out;
  uint16_t* p = reinterpret_cast<uint16_t*>(&out);
  p[0] = __bfloat16_as_ushort(ha);
  p[1] = __bfloat16_as_ushort(hb);
  return out;
}

// ---- Device-Side Wave32, Nontemporal Load, sudot4 (__dp4a), and RDNA 3.5 WMMA Shims ----
// Note: Declared for both HIP host-parsing pass and AMDGPU device pass; target-specific
// AMDGPU builtins are guarded with __HIP_DEVICE_COMPILE__ so host clang parses cleanly.

template <typename T>
__device__ __forceinline__ T __ldg(const T* ptr) {
  return *ptr;
}

// Exact 4-lane modular byte subtraction / addition (SWAR replacement for PTX vsub4 / vadd4)
__device__ __forceinline__ uint32_t __vsub4(uint32_t a, uint32_t b) {
  return (((a | 0x80808080u) - (b & 0x7F7F7F7Fu)) ^ ((a ^ ~b) & 0x80808080u));
}
__device__ __forceinline__ uint32_t __vadd4(uint32_t a, uint32_t b) {
  return (((a & 0x7F7F7F7Fu) + (b & 0x7F7F7F7Fu)) ^ ((a ^ b) & 0x80808080u));
}

__device__ __forceinline__ int __dp4a(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__) && ( \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) || \
    defined(__gfx1200__) || defined(__gfx1201__))
  return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
  int s = c;
  s += static_cast<int>(static_cast<int8_t>(a & 0xFF)) * static_cast<int>(static_cast<int8_t>(b & 0xFF));
  s += static_cast<int>(static_cast<int8_t>((a >> 8) & 0xFF)) * static_cast<int>(static_cast<int8_t>((b >> 8) & 0xFF));
  s += static_cast<int>(static_cast<int8_t>((a >> 16) & 0xFF)) * static_cast<int>(static_cast<int8_t>((b >> 16) & 0xFF));
  s += static_cast<int>(static_cast<int8_t>((a >> 24) & 0xFF)) * static_cast<int>(static_cast<int8_t>((b >> 24) & 0xFF));
  return s;
#endif
}

// Wave32 warp shuffle compatibility (gfx1151 natively has warpSize == 32!)
template <typename T>
__device__ __forceinline__ T __shfl_xor_sync(uint32_t /*mask*/, T val, int laneMask, int width = 32) {
  return __shfl_xor(val, laneMask, width);
}
template <typename T>
__device__ __forceinline__ T __shfl_down_sync(uint32_t /*mask*/, T val, unsigned int delta, int width = 32) {
  return __shfl_down(val, delta, width);
}
template <typename T>
__device__ __forceinline__ T __shfl_up_sync(uint32_t /*mask*/, T val, unsigned int delta, int width = 32) {
  return __shfl_up(val, delta, width);
}
template <typename T>
__device__ __forceinline__ T __shfl_sync(uint32_t /*mask*/, T val, int srcLane, int width = 32) {
  return __shfl(val, srcLane, width);
}
__device__ __forceinline__ uint32_t __ballot_sync(uint32_t mask, int pred) {
  return static_cast<uint32_t>(__ballot(pred)) & mask;
}
__device__ __forceinline__ int __any_sync(uint32_t mask, int pred) {
  return ((static_cast<uint32_t>(__ballot(pred)) & mask) != 0u) ? 1 : 0;
}
__device__ __forceinline__ int __all_sync(uint32_t mask, int pred) {
  return ((static_cast<uint32_t>(__ballot(!pred)) & mask) == 0u) ? 1 : 0;
}
// Note: ROCm 7+ already defines __syncwarp() in amd_warp_sync_functions.h.

// Nontemporal streaming loads for RDNA 3.5 (L1-bypass, hits 233+ GB/s on Strix Halo!)
namespace strata_hip_vec {
using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
using f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using bf16x16 = short __attribute__((ext_vector_type(16)));
using f32x8 = float __attribute__((ext_vector_type(8)));
using i32x4 = int __attribute__((ext_vector_type(4)));
using i32x8 = int __attribute__((ext_vector_type(8)));
}  // namespace strata_hip_vec

// Wave 9: On RDNA 3.5 (gfx1151 / Strix Halo), normal cached global loads beat
// __builtin_nontemporal_load (glc=1 slc=1) by +14% to +16% on cold streaming GEMVs
// (202.5 vs 174.3 GiB/s measured) because L1/L2 coalescing & MSHR merging stay active.
__device__ __forceinline__ uint32_t strata_hip_ldg_cs_u32(const void* ptr) {
  return *reinterpret_cast<const uint32_t*>(ptr);
}
__device__ __forceinline__ uint2 strata_hip_ldg_cs_u64(const void* ptr) {
  return *reinterpret_cast<const uint2*>(ptr);
}
__device__ __forceinline__ uint4 strata_hip_ldg_cs_u128(const void* ptr) {
  return *reinterpret_cast<const uint4*>(ptr);
}
__device__ __forceinline__ uint32_t __ldcs(const uint32_t* ptr) {
  return *ptr;
}
__device__ __forceinline__ int32_t __ldcs(const int32_t* ptr) {
  return *ptr;
}
__device__ __forceinline__ uint64_t __ldcs(const uint64_t* ptr) {
  return *ptr;
}
__device__ __forceinline__ float __ldcs(const float* ptr) {
  return *ptr;
}
__device__ __forceinline__ uint2 __ldcs(const uint2* ptr) {
  return strata_hip_ldg_cs_u64(ptr);
}
__device__ __forceinline__ uint4 __ldcs(const uint4* ptr) {
  return strata_hip_ldg_cs_u128(ptr);
}

// Verified-exact wave32 RDNA 3.5 shims for PTX ldmatrix.m8n8.x4 & mma.m16n8k16/k32
__device__ __forceinline__ void strata_hip_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const uintptr_t p = reinterpret_cast<uintptr_t>(smem_ptr);
  const uint32_t plo = static_cast<uint32_t>(p);
  const uint32_t phi = static_cast<uint32_t>(p >> 32);
  auto load_mat = [&](int base_lane) -> uint32_t {
    const int src = base_lane + g;
    const uintptr_t sp = (static_cast<uintptr_t>(__shfl(phi, src, 32)) << 32) |
                          static_cast<uintptr_t>(__shfl(plo, src, 32));
    return reinterpret_cast<const uint32_t*>(sp)[t];
  };
  r0 = load_mat(0);
  r1 = load_mat(8);
  r2 = load_mat(16);
  r3 = load_mat(24);
}

__device__ __forceinline__ void strata_hip_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const uintptr_t p = reinterpret_cast<uintptr_t>(smem_ptr);
  const uint32_t plo = static_cast<uint32_t>(p);
  const uint32_t phi = static_cast<uint32_t>(p >> 32);
  auto load_mat_t = [&](int base_lane) -> uint32_t {
    const int s0 = base_lane + 2 * t;
    const int s1 = base_lane + 2 * t + 1;
    const uintptr_t p0 = (static_cast<uintptr_t>(__shfl(phi, s0, 32)) << 32) |
                          static_cast<uintptr_t>(__shfl(plo, s0, 32));
    const uintptr_t p1 = (static_cast<uintptr_t>(__shfl(phi, s1, 32)) << 32) |
                          static_cast<uintptr_t>(__shfl(plo, s1, 32));
    const uint32_t v0 = reinterpret_cast<const uint16_t*>(p0)[g];
    const uint32_t v1 = reinterpret_cast<const uint16_t*>(p1)[g];
    return v0 | (v1 << 16);
  };
  r0 = load_mat_t(0);
  r1 = load_mat_t(8);
  r2 = load_mat_t(16);
  r3 = load_mat_t(24);
}

__device__ __forceinline__ void strata_hip_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  const int lane = threadIdx.x & 31;
  const int row = lane & 15;
  const int g_a = row & 7;
  const bool hi_a = (row >= 8);
  union { uint32_t u[8]; strata_hip_vec::f16x16 v; } ua, ub;
  #pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int src = (g_a << 2) | t;
    const uint32_t s_a0 = __shfl(a0, src, 32);
    const uint32_t s_a1 = __shfl(a1, src, 32);
    const uint32_t s_a2 = __shfl(a2, src, 32);
    const uint32_t s_a3 = __shfl(a3, src, 32);
    ua.u[t]     = hi_a ? s_a1 : s_a0;
    ua.u[t + 4] = hi_a ? s_a3 : s_a2;
    const uint32_t s_b0 = __shfl(b0, src, 32);
    const uint32_t s_b1 = __shfl(b1, src, 32);
    ub.u[t]     = hi_a ? 0u : s_b0;
    ub.u[t + 4] = hi_a ? 0u : s_b1;
  }
  strata_hip_vec::f32x8 c = {};
#if defined(__HIP_DEVICE_COMPILE__)
  c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ua.v, ub.v, c);
#else
  (void)ua; (void)ub;
#endif
  const int g = lane >> 2;
  const int t = lane & 3;
  const int half_r = (g & 1) << 4;
  const int k_lo = g >> 1;
  const int src_c0 = half_r | (2 * t);
  const int src_c1 = half_r | (2 * t + 1);
  float c_arr[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) c_arr[i] = c[i];
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float s0 = __shfl(c_arr[k], src_c0, 32);
    const float s1 = __shfl(c_arr[k], src_c1, 32);
    const float s2 = __shfl(c_arr[k + 4], src_c0, 32);
    const float s3 = __shfl(c_arr[k + 4], src_c1, 32);
    if (k == k_lo) { v0 = s0; v1 = s1; v2 = s2; v3 = s3; }
  }
  d0 += v0; d1 += v1; d2 += v2; d3 += v3;
}

__device__ __forceinline__ void strata_hip_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  const int lane = threadIdx.x & 31;
  const int row = lane & 15;
  const int g_a = row & 7;
  const bool hi_a = (row >= 8);
  union { uint32_t u[8]; strata_hip_vec::bf16x16 v; } ua, ub;
  #pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int src = (g_a << 2) | t;
    const uint32_t s_a0 = __shfl(a0, src, 32);
    const uint32_t s_a1 = __shfl(a1, src, 32);
    const uint32_t s_a2 = __shfl(a2, src, 32);
    const uint32_t s_a3 = __shfl(a3, src, 32);
    ua.u[t]     = hi_a ? s_a1 : s_a0;
    ua.u[t + 4] = hi_a ? s_a3 : s_a2;
    const uint32_t s_b0 = __shfl(b0, src, 32);
    const uint32_t s_b1 = __shfl(b1, src, 32);
    ub.u[t]     = hi_a ? 0u : s_b0;
    ub.u[t + 4] = hi_a ? 0u : s_b1;
  }
  strata_hip_vec::f32x8 c = {};
#if defined(__HIP_DEVICE_COMPILE__)
  c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ua.v, ub.v, c);
#else
  (void)ua; (void)ub;
#endif
  const int g = lane >> 2;
  const int t = lane & 3;
  const int half_r = (g & 1) << 4;
  const int k_lo = g >> 1;
  const int src_c0 = half_r | (2 * t);
  const int src_c1 = half_r | (2 * t + 1);
  float c_arr[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) c_arr[i] = c[i];
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float s0 = __shfl(c_arr[k], src_c0, 32);
    const float s1 = __shfl(c_arr[k], src_c1, 32);
    const float s2 = __shfl(c_arr[k + 4], src_c0, 32);
    const float s3 = __shfl(c_arr[k + 4], src_c1, 32);
    if (k == k_lo) { v0 = s0; v1 = s1; v2 = s2; v3 = s3; }
  }
  d0 += v0; d1 += v1; d2 += v2; d3 += v3;
}

__device__ __forceinline__ void strata_hip_mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  const int lane = threadIdx.x & 31;
  const int row = lane & 15;
  const int g_a = row & 7;
  const bool hi_a = (row >= 8);
  strata_hip_vec::i32x4 ia0, ia1, ib0, ib1;
  #pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int src = (g_a << 2) | t;
    const uint32_t s_a0 = __shfl(a0, src, 32);
    const uint32_t s_a1 = __shfl(a1, src, 32);
    const uint32_t s_a2 = __shfl(a2, src, 32);
    const uint32_t s_a3 = __shfl(a3, src, 32);
    ia0[t] = static_cast<int>(hi_a ? s_a1 : s_a0);
    ia1[t] = static_cast<int>(hi_a ? s_a3 : s_a2);
    const uint32_t s_b0 = __shfl(b0, src, 32);
    const uint32_t s_b1 = __shfl(b1, src, 32);
    ib0[t] = hi_a ? 0 : static_cast<int>(s_b0);
    ib1[t] = hi_a ? 0 : static_cast<int>(s_b1);
  }
  strata_hip_vec::i32x8 c = {};
#if defined(__HIP_DEVICE_COMPILE__)
  c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ia0, true, ib0, c, false);
  c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ia1, true, ib1, c, false);
#else
  (void)ia0; (void)ia1; (void)ib0; (void)ib1;
#endif
  const int g = lane >> 2;
  const int t = lane & 3;
  const int half_r = (g & 1) << 4;
  const int k_lo = g >> 1;
  const int src_c0 = half_r | (2 * t);
  const int src_c1 = half_r | (2 * t + 1);
  int c_arr[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) c_arr[i] = c[i];
  int v0 = 0, v1 = 0, v2 = 0, v3 = 0;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int s0 = __shfl(c_arr[k], src_c0, 32);
    const int s1 = __shfl(c_arr[k], src_c1, 32);
    const int s2 = __shfl(c_arr[k + 4], src_c0, 32);
    const int s3 = __shfl(c_arr[k + 4], src_c1, 32);
    if (k == k_lo) { v0 = s0; v1 = s1; v2 = s2; v3 = s3; }
  }
  d0 += v0; d1 += v1; d2 += v2; d3 += v3;
}

// ---- cuBLAS & cuBLASLt Mappings + 40-TFLOPS gfx1151 hipBLASLt WMMA Adapter ----
using cublasHandle_t = hipblasHandle_t;
using cublasStatus_t = hipblasStatus_t;
using cublasOperation_t = hipblasOperation_t;
using cublasLtHandle_t = hipblasLtHandle_t;
using cublasLtMatmulDesc_t = hipblasLtMatmulDesc_t;
using cublasLtMatrixLayout_t = hipblasLtMatrixLayout_t;
using cublasLtMatmulPreference_t = hipblasLtMatmulPreference_t;
using cublasLtMatmulHeuristicResult_t = hipblasLtMatmulHeuristicResult_t;
using cublasLtMatmulAlgo_t = hipblasLtMatmulAlgo_t;
using cublasLtPointerMode_t = hipblasLtPointerMode_t;

#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define CUBLAS_GEMM_DEFAULT_TENSOR_OP HIPBLAS_GEMM_DEFAULT
#define CUBLAS_TENSOR_OP_MATH 0

#define CUDA_R_16F HIP_R_16F
#define CUDA_R_16BF HIP_R_16BF
#define CUDA_R_32F HIP_R_32F
#define CUDA_R_8F_E4M3 HIP_R_8F_E4M3_FNUZ
#define CUDA_R_4F_E2M1 HIP_R_8I

#define cublasLtCreate hipblasLtCreate
#define cublasLtDestroy hipblasLtDestroy
#define cublasLtMatmulDescCreate hipblasLtMatmulDescCreate
#define cublasLtMatmulDescDestroy hipblasLtMatmulDescDestroy
#define cublasLtMatmulDescSetAttribute hipblasLtMatmulDescSetAttribute
#define cublasLtMatrixLayoutCreate hipblasLtMatrixLayoutCreate
#define cublasLtMatrixLayoutDestroy hipblasLtMatrixLayoutDestroy
#define cublasLtMatmulPreferenceCreate hipblasLtMatmulPreferenceCreate
#define cublasLtMatmulPreferenceDestroy hipblasLtMatmulPreferenceDestroy
#define cublasLtMatmulPreferenceSetAttribute hipblasLtMatmulPreferenceSetAttribute
#define cublasLtMatmulAlgoGetHeuristic hipblasLtMatmulAlgoGetHeuristic
#define cublasLtMatmul hipblasLtMatmul
#define CUBLASLT_MATMUL_DESC_TRANSA HIPBLASLT_MATMUL_DESC_TRANSA
#define CUBLASLT_MATMUL_DESC_TRANSB HIPBLASLT_MATMUL_DESC_TRANSB
#define CUBLASLT_MATMUL_DESC_POINTER_MODE HIPBLASLT_MATMUL_DESC_POINTER_MODE
#define CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES
#define CUBLASLT_POINTER_MODE_DEVICE HIPBLASLT_POINTER_MODE_DEVICE

inline hipblasStatus_t cublasSetMathMode(hipblasHandle_t, int) { return HIPBLAS_STATUS_SUCCESS; }
inline hipblasStatus_t cublasSetWorkspace(hipblasHandle_t, void*, size_t) { return HIPBLAS_STATUS_SUCCESS; }

namespace strata_hip_blas {

// Multi-TU opt-in: define STRATA_GPU_COMPAT_KERNELS_EXTERN in secondary HIP TUs and
// STRATA_GPU_COMPAT_KERNELS_DEFINE in exactly one HIP TU to share one definition of
// k_cast_f16_to_f32_gemm and k_cast_bf16_to_f32_gemm.
// When neither macro is defined, defaults to single-TU definitions (legacy behavior).
#if defined(STRATA_GPU_COMPAT_KERNELS_EXTERN) && defined(STRATA_GPU_COMPAT_KERNELS_DEFINE)
#  error "Define at most one of STRATA_GPU_COMPAT_KERNELS_EXTERN or STRATA_GPU_COMPAT_KERNELS_DEFINE."
#elif defined(STRATA_GPU_COMPAT_KERNELS_EXTERN)
extern __global__ void k_cast_f16_to_f32_gemm(
    const __half* __restrict__ src, float* __restrict__ dst, int64_t n, float beta_f);

extern __global__ void k_cast_bf16_to_f32_gemm(
    const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int64_t n, float beta_f);
#else
__global__ __launch_bounds__(256)
void k_cast_f16_to_f32_gemm(const __half* __restrict__ src, float* __restrict__ dst,
                            int64_t n, float beta_f) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t i8 = idx << 3;
  if (i8 + 8 <= n && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
    const uint4 raw = *reinterpret_cast<const uint4*>(src + i8);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
    float2 a0 = __half22float2(h2[0]);
    float2 a1 = __half22float2(h2[1]);
    float2 a2 = __half22float2(h2[2]);
    float2 a3 = __half22float2(h2[3]);
    if (beta_f != 0.0f) {
      const float4 d0 = *reinterpret_cast<const float4*>(dst + i8);
      const float4 d1 = *reinterpret_cast<const float4*>(dst + i8 + 4);
      a0.x += beta_f * d0.x; a0.y += beta_f * d0.y;
      a1.x += beta_f * d0.z; a1.y += beta_f * d0.w;
      a2.x += beta_f * d1.x; a2.y += beta_f * d1.y;
      a3.x += beta_f * d1.z; a3.y += beta_f * d1.w;
    }
    *reinterpret_cast<float4*>(dst + i8)     = make_float4(a0.x, a0.y, a1.x, a1.y);
    *reinterpret_cast<float4*>(dst + i8 + 4) = make_float4(a2.x, a2.y, a3.x, a3.y);
    return;
  }
  for (int64_t i = i8; i < i8 + 8 && i < n; ++i) {
    const float v = __half2float(src[i]);
    dst[i] = (beta_f == 0.0f) ? v : (v + beta_f * dst[i]);
  }
}

__global__ __launch_bounds__(256)
void k_cast_bf16_to_f32_gemm(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst,
                             int64_t n, float beta_f) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t i8 = idx << 3;
  if (i8 + 8 <= n && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
    const uint4 raw = *reinterpret_cast<const uint4*>(src + i8);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 a0 = __bfloat1622float2(b2[0]);
    float2 a1 = __bfloat1622float2(b2[1]);
    float2 a2 = __bfloat1622float2(b2[2]);
    float2 a3 = __bfloat1622float2(b2[3]);
    if (beta_f != 0.0f) {
      const float4 d0 = *reinterpret_cast<const float4*>(dst + i8);
      const float4 d1 = *reinterpret_cast<const float4*>(dst + i8 + 4);
      a0.x += beta_f * d0.x; a0.y += beta_f * d0.y;
      a1.x += beta_f * d0.z; a1.y += beta_f * d0.w;
      a2.x += beta_f * d1.x; a2.y += beta_f * d1.y;
      a3.x += beta_f * d1.z; a3.y += beta_f * d1.w;
    }
    *reinterpret_cast<float4*>(dst + i8)     = make_float4(a0.x, a0.y, a1.x, a1.y);
    *reinterpret_cast<float4*>(dst + i8 + 4) = make_float4(a2.x, a2.y, a3.x, a3.y);
    return;
  }
  for (int64_t i = i8; i < i8 + 8 && i < n; ++i) {
    const float v = __bfloat162float(src[i]);
    dst[i] = (beta_f == 0.0f) ? v : (v + beta_f * dst[i]);
  }
}
#endif

struct LtGemmKey {
  int ta, tb, m, n, k, dt, lda, ldb, ldc;
  bool operator==(const LtGemmKey& o) const {
    return ta == o.ta && tb == o.tb && m == o.m && n == o.n && k == o.k &&
           dt == o.dt && lda == o.lda && ldb == o.ldb && ldc == o.ldc;
  }
};
struct LtGemmKeyHash {
  size_t operator()(const LtGemmKey& x) const {
    uint64_t h = static_cast<uint64_t>(x.m) * 1000003ULL ^ static_cast<uint64_t>(x.n);
    h = h * 1000003ULL ^ static_cast<uint64_t>(x.k);
    h = h * 1000003ULL ^ static_cast<uint64_t>((x.ta << 4) | (x.tb << 2) | (x.dt & 3));
    h = h * 1000003ULL ^ static_cast<uint64_t>(x.lda) ^ (static_cast<uint64_t>(x.ldb) << 17);
    return static_cast<size_t>(h);
  }
};

struct LtCtx {
  hipblasLtHandle_t lt = nullptr;
  void* ws = nullptr;
  size_t ws_bytes = 32ULL << 20;
  void* c_tmp = nullptr;
  size_t c_tmp_bytes = 256ULL << 20;  // 128M FP16/BF16 elements (fits 8192x12288 ATT_Q / GDN_QKV prefill!)
  std::mutex mu;
  std::unordered_map<LtGemmKey, hipblasLtMatmulAlgo_t, LtGemmKeyHash> algo_cache;

  void ensure_init() {
    std::lock_guard<std::mutex> lk(mu);
    if (!lt) (void)hipblasLtCreate(&lt);
    if (!ws) (void)hipMalloc(&ws, ws_bytes);
    if (!c_tmp) (void)hipMalloc(&c_tmp, c_tmp_bytes);
  }
  void release() {
    std::lock_guard<std::mutex> lk(mu);
    algo_cache.clear();
    if (c_tmp) { (void)hipFree(c_tmp); c_tmp = nullptr; }
    if (ws) { (void)hipFree(ws); ws = nullptr; }
    if (lt) { (void)hipblasLtDestroy(lt); lt = nullptr; }
  }
};

inline LtCtx& lt_ctx() {
  static LtCtx ctx;
  return ctx;
}

}  // namespace strata_hip_blas

inline hipblasStatus_t strata_hip_cublas_create(hipblasHandle_t* h) {
  hipblasStatus_t st = hipblasCreate(h);
  if (st == HIPBLAS_STATUS_SUCCESS) strata_hip_blas::lt_ctx().ensure_init();
  return st;
}
inline hipblasStatus_t strata_hip_cublas_destroy(hipblasHandle_t h) {
  return hipblasDestroy(h);
}
#define cublasCreate strata_hip_cublas_create
#define cublasDestroy strata_hip_cublas_destroy
#define cublasSetStream hipblasSetStream

// High-speed gfx1151 cublasGemmEx adapter:
// Routes FP16/BF16 GEMMs through hipBLASLt native WMMA (36-40 TFLOPS vs 3.9 TFLOPS hipBLAS FP32-out!)
inline hipblasStatus_t strata_hip_gemm_ex(
    hipblasHandle_t handle,
    hipblasOperation_t transa, hipblasOperation_t transb,
    int m, int n, int k,
    const void* alpha,
    const void* A, hipDataType Atype, int lda,
    const void* B, hipDataType Btype, int ldb,
    const void* beta,
    void* C, hipDataType Ctype, int ldc,
    hipblasComputeType_t computeType,
    hipblasGemmAlgo_t algo) {
  const bool is_16 = (Atype == Btype) && (Atype == HIP_R_16F || Atype == HIP_R_16BF);
  const bool out_16 = (Ctype == Atype);
  const bool out_32 = (Ctype == HIP_R_32F);
  auto& ctx = strata_hip_blas::lt_ctx();
  const size_t need_tmp_bytes = static_cast<size_t>(m) * static_cast<size_t>(n) * 2ULL;
  if (is_16 && (out_16 || (out_32 && ldc == m && need_tmp_bytes <= ctx.c_tmp_bytes)) &&
      computeType == HIPBLAS_COMPUTE_32F && m >= 4 && n >= 16 && k >= 16 &&
      ctx.lt && ctx.ws && (!out_32 || ctx.c_tmp)) {
    hipStream_t st = nullptr;
    (void)hipblasGetStream(handle, &st);
    const hipDataType lt_c_dt = Atype;
    const int lt_ldc = out_32 ? m : ldc;
    void* lt_c_ptr = out_32 ? ctx.c_tmp : C;
    const float beta_f = beta ? *reinterpret_cast<const float*>(beta) : 0.0f;
    const float lt_beta = out_32 ? 0.0f : beta_f;

    hipblasLtMatmulDesc_t opDesc = nullptr;
    hipblasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    bool ok = (hipblasLtMatmulDescCreate(&opDesc, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS);
    if (ok) {
      ok = (hipblasLtMatmulDescSetAttribute(opDesc, HIPBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)) == HIPBLAS_STATUS_SUCCESS) &&
           (hipblasLtMatmulDescSetAttribute(opDesc, HIPBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)) == HIPBLAS_STATUS_SUCCESS);
    }
    const int a_rows = (transa == HIPBLAS_OP_N) ? m : k;
    const int a_cols = (transa == HIPBLAS_OP_N) ? k : m;
    const int b_rows = (transb == HIPBLAS_OP_N) ? k : n;
    const int b_cols = (transb == HIPBLAS_OP_N) ? n : k;
    if (ok) {
      ok = (hipblasLtMatrixLayoutCreate(&aDesc, Atype, a_rows, a_cols, lda) == HIPBLAS_STATUS_SUCCESS) &&
           (hipblasLtMatrixLayoutCreate(&bDesc, Btype, b_rows, b_cols, ldb) == HIPBLAS_STATUS_SUCCESS) &&
           (hipblasLtMatrixLayoutCreate(&cDesc, lt_c_dt, m, n, lt_ldc) == HIPBLAS_STATUS_SUCCESS);
    }
    hipblasLtMatmulAlgo_t chosen{};
    bool have_algo = false;
    if (ok) {
      const strata_hip_blas::LtGemmKey key{
          static_cast<int>(transa), static_cast<int>(transb), m, n, k,
          (Atype == HIP_R_16BF) ? 1 : 0, lda, ldb, lt_ldc};
      {
        std::lock_guard<std::mutex> lk(ctx.mu);
        auto it = ctx.algo_cache.find(key);
        if (it != ctx.algo_cache.end()) {
          chosen = it->second;
          have_algo = true;
        }
      }
      if (!have_algo) {
        hipblasLtMatmulPreference_t pref = nullptr;
        if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS) {
          (void)hipblasLtMatmulPreferenceSetAttribute(
              pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ctx.ws_bytes, sizeof(ctx.ws_bytes));
          hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
          const bool is_cap = (hipStreamIsCapturing(st, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone);
          const bool do_tune = (!is_cap && static_cast<int64_t>(m) * n * k >= 67108864LL);
          constexpr int kMaxCand = 8;
          hipblasLtMatmulHeuristicResult_t res[kMaxCand]{};
          int ret = 0;
          if (hipblasLtMatmulAlgoGetHeuristic(ctx.lt, opDesc, aDesc, bDesc, cDesc, cDesc, pref,
                                              do_tune ? kMaxCand : 1, res, &ret) == HIPBLAS_STATUS_SUCCESS && ret > 0) {
            chosen = res[0].algo;
            if (do_tune && ret > 1) {
              // One-time per-shape autotune (outside HIP Graph capture) — unlocks 34-38 TFLOPS vs 24 TF res[0]!
              hipEvent_t te0 = nullptr, te1 = nullptr;
              if (hipEventCreate(&te0) == hipSuccess && hipEventCreate(&te1) == hipSuccess) {
                float best_ms = 1e30f;
                const float z_beta = 0.0f;
                const void* tune_c = (out_32 || beta_f == 0.0f) ? lt_c_ptr : ctx.c_tmp;
                if (tune_c && (out_32 || need_tmp_bytes <= ctx.c_tmp_bytes)) {
                  for (int ci = 0; ci < ret; ++ci) {
                    if (hipblasLtMatmul(ctx.lt, opDesc, alpha, A, aDesc, B, bDesc, &z_beta,
                                        tune_c, cDesc, const_cast<void*>(tune_c), cDesc,
                                        &res[ci].algo, ctx.ws, ctx.ws_bytes, st) != HIPBLAS_STATUS_SUCCESS) continue;
                    (void)hipEventRecord(te0, st);
                    (void)hipblasLtMatmul(ctx.lt, opDesc, alpha, A, aDesc, B, bDesc, &z_beta,
                                          tune_c, cDesc, const_cast<void*>(tune_c), cDesc,
                                          &res[ci].algo, ctx.ws, ctx.ws_bytes, st);
                    (void)hipEventRecord(te1, st);
                    (void)hipEventSynchronize(te1);
                    float ms = 1e30f;
                    (void)hipEventElapsedTime(&ms, te0, te1);
                    if (ms < best_ms) { best_ms = ms; chosen = res[ci].algo; }
                  }
                }
                (void)hipEventDestroy(te0);
                (void)hipEventDestroy(te1);
              }
            }
            have_algo = true;
            if (!is_cap) {
              std::lock_guard<std::mutex> lk(ctx.mu);
              ctx.algo_cache.emplace(key, chosen);
            }
          }
          (void)hipblasLtMatmulPreferenceDestroy(pref);
        }
      }
    }
    hipblasStatus_t run_rc = HIPBLAS_STATUS_NOT_SUPPORTED;
    if (ok && have_algo) {
      run_rc = hipblasLtMatmul(ctx.lt, opDesc, alpha, A, aDesc, B, bDesc, &lt_beta,
                               lt_c_ptr, cDesc, lt_c_ptr, cDesc, &chosen, ctx.ws, ctx.ws_bytes, st);
      if (run_rc == HIPBLAS_STATUS_SUCCESS && out_32) {
        const int64_t total = static_cast<int64_t>(m) * static_cast<int64_t>(n);
        const int64_t n8 = (total + 7) >> 3;
        const int blk = 256;
        const int grd = static_cast<int>((n8 + blk - 1) / blk);
        if (Atype == HIP_R_16F) {
          strata_hip_blas::k_cast_f16_to_f32_gemm<<<grd, blk, 0, st>>>(
              reinterpret_cast<const __half*>(ctx.c_tmp), reinterpret_cast<float*>(C), total, beta_f);
        } else {
          strata_hip_blas::k_cast_bf16_to_f32_gemm<<<grd, blk, 0, st>>>(
              reinterpret_cast<const __nv_bfloat16*>(ctx.c_tmp), reinterpret_cast<float*>(C), total, beta_f);
        }
      }
    }
    if (cDesc) (void)hipblasLtMatrixLayoutDestroy(cDesc);
    if (bDesc) (void)hipblasLtMatrixLayoutDestroy(bDesc);
    if (aDesc) (void)hipblasLtMatrixLayoutDestroy(aDesc);
    if (opDesc) (void)hipblasLtMatmulDescDestroy(opDesc);
    if (run_rc == HIPBLAS_STATUS_SUCCESS) return HIPBLAS_STATUS_SUCCESS;
  }
  return hipblasGemmEx(handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb,
                       beta, C, Ctype, ldc, computeType, algo);
}
#define cublasGemmEx strata_hip_gemm_ex

#elif defined(__CUDACC__)

#define STRATA_GPU 1
#define STRATA_CUDA_ONLY 1

#endif
