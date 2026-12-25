#pragma once
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// [Galaxy G1.4] GB10 Coherent NVLink-C2C Zero-Copy Host-Memory Helper
//
// Probes DGX Spark GB10 unified coherent memory hardware attributes at init:
//   - cudaDevAttrPageableMemoryAccess                  (direct GPU access to malloc/mmap!)
//   - cudaDevAttrPageableMemoryAccessUsesHostPageTables (ATS/HMM host page table walk)
//   - cudaDevAttrHostNativeAtomicSupported             (true CPU<->GPU coherent atomics!)
//   - cudaDevAttrConcurrentManagedAccess
//
// Strictly lossless (0.0 KL — zero-copy data movement only!).
// Opt-in gated via `STRATA_C2C_ZEROCOPY=1` (default OFF until live ablation!).
//
// Provides clean zero-copy wrappers & Blackwell kernels for:
//   1) `CoherentHostView<T>`: zero-copy GPU access to existing host `malloc`/`mmap`
//      buffers (`ple.bin` 12 GiB mmap, RAM PrefixCache snapshots) with graceful
//      bounce-buffer fallback on discrete non-ATS GPUs.
//   2) `k_c2c_ple_gather_bf16_to_f32`: direct GPU warp-coalesced BF16->FP32 gather
//      from host `mmap` `ple.bin` (eliminating CPU gather + H2D staging!).
//   3) `k_c2c_prefix_restore_vec16`: vectorized 16B direct GPU read from pageable
//      host `PrefixSnapshot` RAM into GPU KV/GDN state.
//   4) `CoherentSuffixMailbox`: lock-free CPU<->GPU coherent atomic mailbox for
//      CPU Suffix Automaton hints (`HOST_NATIVE_ATOMIC=1`, 0 cudaMemcpy!).
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata {
namespace c2c {

struct C2CCaps {
  int32_t device_id                     = 0;
  int32_t pageable_memory_access        = 0;
  int32_t pageable_uses_host_pt         = 0;
  int32_t host_native_atomic            = 0;
  int32_t concurrent_managed_access     = 0;
  int32_t direct_managed_from_host      = 0;
  int32_t unified_addressing            = 0;
  int32_t integrated_soc                = 0;
  int32_t sm_count                      = 0;

  bool supports_zerocopy() const { return pageable_memory_access != 0; }
  bool supports_coherent_atomics() const {
    return (pageable_memory_access != 0) && (host_native_atomic != 0);
  }
};

static inline C2CCaps probe_c2c_caps(int dev_id = 0) {
  C2CCaps c{};
  c.device_id = dev_id;
  (void)cudaDeviceGetAttribute(&c.pageable_memory_access,    cudaDevAttrPageableMemoryAccess, dev_id);
  (void)cudaDeviceGetAttribute(&c.pageable_uses_host_pt,     cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev_id);
  (void)cudaDeviceGetAttribute(&c.host_native_atomic,        cudaDevAttrHostNativeAtomicSupported, dev_id);
  (void)cudaDeviceGetAttribute(&c.concurrent_managed_access, cudaDevAttrConcurrentManagedAccess, dev_id);
  (void)cudaDeviceGetAttribute(&c.direct_managed_from_host,  cudaDevAttrDirectManagedMemAccessFromHost, dev_id);
  (void)cudaDeviceGetAttribute(&c.unified_addressing,        cudaDevAttrUnifiedAddressing, dev_id);
  (void)cudaDeviceGetAttribute(&c.integrated_soc,            cudaDevAttrIntegrated, dev_id);
  (void)cudaDeviceGetAttribute(&c.sm_count,                  cudaDevAttrMultiProcessorCount, dev_id);
  return c;
}

static inline bool env_c2c_zerocopy_enabled() {
  const char* ev = std::getenv("STRATA_C2C_ZEROCOPY");
  return (ev != nullptr && std::atoi(ev) != 0);
}

static inline bool c2c_zerocopy_active(const C2CCaps& caps) {
  return env_c2c_zerocopy_enabled() && caps.supports_zerocopy();
}

static inline void log_c2c_caps(const C2CCaps& c, bool active) {
  fprintf(stderr,
          "[GALAXY-G1.4-C2C] dev=%d sm=%d integrated=%d pageableAccess=%d hostPT=%d "
          "hostNativeAtomic=%d concurrentManaged=%d unifiedAddr=%d -> zerocopy=%s\n",
          c.device_id, c.sm_count, c.integrated_soc, c.pageable_memory_access,
          c.pageable_uses_host_pt, c.host_native_atomic, c.concurrent_managed_access,
          c.unified_addressing, active ? "ACTIVE" : "OFF");
}

// -----------------------------------------------------------------------------
// CoherentHostView<T>: Zero-Copy Wrapper Around Existing malloc/mmap Host Buffer
// -----------------------------------------------------------------------------
template <typename T>
struct CoherentHostView {
  const T* host_ptr   = nullptr;
  size_t   count      = 0;
  bool     zero_copy  = false;
  T*       d_bounce   = nullptr;  // only allocated on non-ATS fallback GPUs!

  bool attach(const T* h_ptr, size_t n_elems, const C2CCaps& caps, bool enable_zc) {
    release();
    if (!h_ptr || n_elems == 0) return false;
    host_ptr = h_ptr;
    count    = n_elems;
    if (enable_zc && caps.supports_zerocopy()) {
      zero_copy = true;
      return true;
    }
    zero_copy = false;
    if (cudaMalloc(&d_bounce, n_elems * sizeof(T)) != cudaSuccess) {
      d_bounce = nullptr;
      return false;
    }
    return true;
  }

  // Ensures data is visible to GPU on `stream`: NO-OP (0 us!) in zero-copy mode!
  cudaError_t prepare_for_gpu(cudaStream_t stream) const {
    if (zero_copy) return cudaSuccess;
    if (!d_bounce || !host_ptr) return cudaErrorInvalidValue;
    return cudaMemcpyAsync(d_bounce, host_ptr, count * sizeof(T), cudaMemcpyHostToDevice, stream);
  }

  const T* gpu_ptr() const { return zero_copy ? host_ptr : d_bounce; }

  void release() {
    if (d_bounce) { (void)cudaFree(d_bounce); d_bounce = nullptr; }
    host_ptr  = nullptr;
    count     = 0;
    zero_copy = false;
  }

  ~CoherentHostView() { release(); }
};

// -----------------------------------------------------------------------------
// CoherentSuffixMailbox: Lock-Free CPU<->GPU Coherent Atomic Hint Mailbox
// -----------------------------------------------------------------------------
struct alignas(64) CoherentSuffixMailbox {
  static constexpr int32_t kMaxHints = 32;
  alignas(64) uint32_t seq_ready;     // Written by CPU (release), polled by GPU (atomicAdd_system)
  int32_t              n_hints;
  int32_t              hints[kMaxHints];
  alignas(64) uint32_t seq_consumed;  // Written by GPU (atomicExch_system), polled by CPU (acquire)

  static CoherentSuffixMailbox* allocate(const C2CCaps& caps, bool* out_is_pageable_c2c) {
    CoherentSuffixMailbox* p = nullptr;
    if (caps.supports_coherent_atomics()) {
      void* raw = nullptr;
      if (posix_memalign(&raw, 64, sizeof(CoherentSuffixMailbox)) == 0 && raw) {
        p = static_cast<CoherentSuffixMailbox*>(raw);
        std::memset(p, 0, sizeof(CoherentSuffixMailbox));
        if (out_is_pageable_c2c) *out_is_pageable_c2c = true;
        return p;
      }
    }
    // Portable fallback for non-ATS GPUs: mapped pinned host memory
    if (cudaHostAlloc(&p, sizeof(CoherentSuffixMailbox), cudaHostAllocMapped) == cudaSuccess && p) {
      std::memset(p, 0, sizeof(CoherentSuffixMailbox));
      if (out_is_pageable_c2c) *out_is_pageable_c2c = false;
      return p;
    }
    return nullptr;
  }

  static void deallocate(CoherentSuffixMailbox* p, bool was_pageable_c2c) {
    if (!p) return;
    if (was_pageable_c2c) std::free(p);
    else (void)cudaFreeHost(p);
  }

  // Host publishes speculative suffix hints with ZERO cudaMemcpy!
  inline void host_publish(uint32_t seq, const int32_t* tok_ids, int32_t count) {
    const int32_t n = (count > kMaxHints) ? kMaxHints : ((count < 0) ? 0 : count);
    n_hints = n;
    for (int32_t i = 0; i < n; ++i) hints[i] = tok_ids[i];
    __atomic_store_n(&seq_ready, seq, __ATOMIC_RELEASE);
  }

  inline uint32_t host_load_consumed() const {
    return __atomic_load_n(&seq_consumed, __ATOMIC_ACQUIRE);
  }
};

// -----------------------------------------------------------------------------
// GPU Zero-Copy Kernels for GB10 NVLink-C2C
// -----------------------------------------------------------------------------

// 1. Direct GPU Gather from Host mmap'd `ple.bin` (BF16 -> FP32)
//    1 warp per (m, h) row -> 32 lanes x 8B (4 BF16) = 256B coalesced C2C read!
//    Matches Qwen4-35B PLE: n_heads=16, head_dim=128 (row_bytes=256B BF16).
__global__ __launch_bounds__(256)
void k_c2c_ple_gather_bf16_to_f32(
    const uint8_t*  __restrict__ ple_host_ptr,  // Direct mmap/malloc host pointer over C2C!
    size_t          row_bytes,
    const uint64_t* __restrict__ d_row_ids,     // [M * n_heads] row indices
    int32_t         M,
    int32_t         n_heads,
    int32_t         head_dim,                   // e.g. 128 (multiple of 4)
    float*          __restrict__ d_ple_out) {   // [M, n_heads * head_dim] FP32
  const int warp_id = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane    = threadIdx.x & 31;
  const int total_rows = M * n_heads;
  if (warp_id >= total_rows) return;

  const uint64_t row_idx = d_row_ids[warp_id];
  const uint8_t* src_row = ple_host_ptr + static_cast<size_t>(row_idx) * row_bytes;
  float*         dst_row = d_ple_out + static_cast<size_t>(warp_id) * head_dim;

  const int n_vec4 = head_dim >> 2;  // 32 for head_dim=128 -> 1 uint2 per lane!
  for (int i = lane; i < n_vec4; i += 32) {
    const uint2 raw = *reinterpret_cast<const uint2*>(src_row + (i << 3));
    const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    *reinterpret_cast<float4*>(dst_row + (i << 2)) = make_float4(f0.x, f0.y, f1.x, f1.y);
  }
}

// 2. Vectorized 16B Direct GPU Copy from Pageable Host PrefixCache RAM -> GPU KV/GDN
__global__ __launch_bounds__(256)
void k_c2c_prefix_restore_vec16(
    const uint4* __restrict__ host_src,
    uint4*       __restrict__ dev_dst,
    size_t n_u4) {
  const size_t gid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = gid; i < n_u4; i += stride) {
    dev_dst[i] = host_src[i];
  }
}

// 3. Direct Zero-Copy GPU Read Consumer (0-copy direct attention/KV scan of host RAM!)
__global__ __launch_bounds__(256)
void k_c2c_direct_read_checksum(
    const uint4* __restrict__ src,
    size_t n_u4,
    uint64_t*    __restrict__ out_sum) {
  const size_t gid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint64_t acc = 0;
  for (size_t i = gid; i < n_u4; i += stride) {
    const uint4 v = src[i];
    acc += static_cast<uint64_t>(v.x) + v.y + v.z + v.w;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
  }
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(reinterpret_cast<unsigned long long*>(out_sum), static_cast<unsigned long long>(acc));
  }
}

// 4. Coherent System-Scope Atomic Consumer for CPU Suffix Hints (`HOST_NATIVE_ATOMIC=1`)
__global__ __launch_bounds__(32)
void k_c2c_consume_suffix_mailbox(
    CoherentSuffixMailbox* __restrict__ mbox,
    uint32_t expected_seq,
    int32_t* __restrict__ d_out_hints,
    int32_t* __restrict__ d_out_n) {
  if (threadIdx.x == 0) {
    // Poll system-coherent seq_ready written by CPU without any cudaMemcpy!
    while (atomicAdd_system(&mbox->seq_ready, 0u) < expected_seq) {
      // spin coherently on C2C
    }
    __threadfence_system();
    const int32_t n = mbox->n_hints;
    if (d_out_n) *d_out_n = n;
    for (int32_t i = 0; i < n; ++i) {
      if (d_out_hints) d_out_hints[i] = mbox->hints[i];
    }
    __threadfence_system();
    atomicExch_system(&mbox->seq_consumed, expected_seq);
    __threadfence_system();
  }
}

// 5. Convenience Dispatcher for Zero-Copy PLE Gather
static inline void dispatch_c2c_ple_gather_bf16_to_f32(
    const uint8_t* ple_host_ptr,
    size_t row_bytes,
    const uint64_t* d_row_ids,
    int32_t M,
    int32_t n_heads,
    int32_t head_dim,
    float* d_ple_out,
    cudaStream_t stream) {
  const int total_rows = M * n_heads;
  if (total_rows <= 0) return;
  const int warps_per_blk = 8;  // 256 threads
  const int grid = (total_rows + warps_per_blk - 1) / warps_per_blk;
  k_c2c_ple_gather_bf16_to_f32<<<grid, 256, 0, stream>>>(
      ple_host_ptr, row_bytes, d_row_ids, M, n_heads, head_dim, d_ple_out);
}

}  // namespace c2c
}  // namespace strata
