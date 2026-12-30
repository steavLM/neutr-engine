// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Portable Multi-GPU Collective Abstraction for NeuTR (TP=2/4/8 & EP=2/4/8):
//   1. DIST_INPROC_HOST: multi-rank CPU threads or single-GPU multi-stream emulation
//      using a deterministic rank-ordered reduction (sum_{r=0}^{W-1} partial[r][i]).
//   2. DIST_CUDA_P2P:    direct multi-GPU NVLink / PCIe P2P deterministic rank-ordered
//      AllReduce kernel (zero NCCL build dep!).
//      - On distinct physical GPUs with P2P (e.g., 2x/4x RTX 5090 P2P), uses double-buffered
//        ping-pong GPU-side monotonic spin-barriers (zero host sync, 100% CUDA-Graphable!).
//      - On single-GPU multi-stream emulation, uses safe CUDA event + host barrier.
//   3. DIST_NCCL_DLOPEN: optional runtime dlopen("libnccl.so.2") backend when available
//      on multi-GPU clusters (NEUTR_USE_NCCL=1) with automatic fallback to CUDA P2P.
#pragma once

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "neutr_orbital_tp_sync.cuh"

#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

#if defined(__CUDACC__) && !defined(__HIP_PLATFORM_AMD__)
#include <cuda_runtime.h>
#endif

namespace neutr_dist {

static constexpr int32_t kMaxWorldSize = 8;

enum DistBackend : int32_t {
  DIST_NONE = 0,
  DIST_INPROC_HOST = 1,
  DIST_CUDA_P2P = 2,
  DIST_NCCL_DLOPEN = 3,
};

#if defined(__CUDACC__) || defined(STRATA_GPU)

// Deterministic rank-ordered AllReduce sum kernel:
//   dst[i] = (((p[0][i] + p[1][i]) + p[2][i]) + ... + p[W-1][i])
// Strict rank order guarantees bit-identical results across every rank!
struct P2PPtrs {
  const float* ptr[kMaxWorldSize];
};

struct P2PFlagPtrs {
  uint32_t* ptr[kMaxWorldSize];
};

__device__ __forceinline__ void st_release_sys_u32(uint32_t* addr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
#else
  __threadfence_system();
  *reinterpret_cast<volatile uint32_t*>(addr) = val;
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
  return v;
#else
  uint32_t v = *reinterpret_cast<const volatile uint32_t*>(addr);
  __threadfence_system();
  return v;
#endif
}

__global__ __launch_bounds__(256)
void k_dist_allreduce_det_f32(float* __restrict__ dst, P2PPtrs src, int32_t world_size, size_t n) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= n) return;
  float acc = src.ptr[0][idx];
  #pragma unroll
  for (int32_t r = 1; r < kMaxWorldSize; ++r) {
    if (r < world_size) {
      acc += src.ptr[r][idx];
    }
  }
  dst[idx] = acc;
}

// --- Zero-Host-Barrier Double-Buffered Ping-Pong NVLink P2P AllReduce (100% CUDA-Graphable!) ---

// 1. Wait until all peers finished reading our previous use of slot ((seq + 1) & 1), i.e. done >= seq - 1.
__global__ __launch_bounds__(32)
void k_dist_p2p_wait_slot(const uint32_t* __restrict__ d_my_seq, P2PFlagPtrs done_flags,
                          int32_t my_rank, int32_t world_size) {
  if (threadIdx.x != 0) return;
  const uint32_t next_s = *d_my_seq + 1u;
  const uint32_t need_done = next_s - 1u;
  #pragma unroll
  for (int32_t r = 0; r < kMaxWorldSize; ++r) {
    if (r < world_size && r != my_rank) {
      while (static_cast<int32_t>(ld_acquire_sys_u32(done_flags.ptr[r]) - need_done) < 0) {}
    }
  }
}

// 2. Stage local buffer into ping-pong slot ((seq + 1) & 1) of our own GPU memory.
__global__ __launch_bounds__(256)
void k_dist_p2p_stage_pp(const float* __restrict__ src, float* __restrict__ stg0, float* __restrict__ stg1,
                         const uint32_t* __restrict__ d_my_seq, size_t n) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= n) return;
  const uint32_t next_s = *d_my_seq + 1u;
  float* dst = (next_s & 1u) ? stg1 : stg0;
  dst[idx] = src[idx];
}

// Constant-offset param selector for P2PFlagPtrs: prevents LLVM/cicc from re-folding a
// switch/select over f.ptr[0..7] back into dynamic f.ptr[rank] (which forces a 64 B .local copy!).
__device__ __forceinline__ uint32_t* p2p_select_flag_ptr(const P2PFlagPtrs& f, int32_t rank) {
  uint64_t p0 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(f.ptr[0]));
  uint64_t p1 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(f.ptr[1]));
  uint64_t p2 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(f.ptr[2]));
  uint64_t p3 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(f.ptr[3]));
  uint64_t p4 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(f.ptr[4]));
  uint64_t p5 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(f.ptr[5]));
  uint64_t p6 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(f.ptr[6]));
  uint64_t p7 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(f.ptr[7]));
#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
  asm("" : "+l"(p0), "+l"(p1), "+l"(p2), "+l"(p3));
  asm("" : "+l"(p4), "+l"(p5), "+l"(p6), "+l"(p7));
#endif
  uint64_t out = (rank == 0) ? p0 : 0ULL;
  if (rank == 1) out = p1;
  if (rank == 2) out = p2;
  if (rank == 3) out = p3;
  if (rank == 4) out = p4;
  if (rank == 5) out = p5;
  if (rank == 6) out = p6;
  if (rank == 7) out = p7;
  return reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(out));
}

// 3. Publish monotonic seq to our ready_flag and wait until all peers have published >= seq.
__global__ __launch_bounds__(32)
void k_dist_p2p_sync_ready(uint32_t* __restrict__ d_my_seq, P2PFlagPtrs ready_flags,
                           int32_t my_rank, int32_t world_size) {
  if (threadIdx.x != 0) return;
  const uint32_t s = *d_my_seq + 1u;
  *d_my_seq = s;
  __threadfence_system();
  uint32_t* my_flag = p2p_select_flag_ptr(ready_flags, my_rank);
  if (my_flag != nullptr) {
    st_release_sys_u32(my_flag, s);
  }
  #pragma unroll
  for (int32_t r = 0; r < kMaxWorldSize; ++r) {
    if (r < world_size && r != my_rank) {
      while (static_cast<int32_t>(ld_acquire_sys_u32(ready_flags.ptr[r]) - s) < 0) {}
    }
  }
}

// 4. Deterministic rank-ordered sum across all peers' ping-pong slot (seq & 1).
__global__ __launch_bounds__(256)
void k_dist_allreduce_det_f32_pp(float* __restrict__ dst, P2PPtrs src0, P2PPtrs src1,
                                 const uint32_t* __restrict__ d_my_seq, int32_t world_size, size_t n) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= n) return;
  const bool use1 = ((*d_my_seq) & 1u) != 0u;
  float acc;
  if (use1) {
    acc = src1.ptr[0][idx];
    #pragma unroll
    for (int32_t r = 1; r < kMaxWorldSize; ++r) {
      if (r < world_size) {
        acc += src1.ptr[r][idx];
      }
    }
  } else {
    acc = src0.ptr[0][idx];
    #pragma unroll
    for (int32_t r = 1; r < kMaxWorldSize; ++r) {
      if (r < world_size) {
        acc += src0.ptr[r][idx];
      }
    }
  }
  dst[idx] = acc;
}

// 5. Publish done_flag = seq so peers know we finished reading slot (seq & 1).
__global__ __launch_bounds__(32)
void k_dist_p2p_signal_done(const uint32_t* __restrict__ d_my_seq, P2PFlagPtrs done_flags, int32_t my_rank) {
  if (threadIdx.x != 0) return;
  const uint32_t s = *d_my_seq;
  __threadfence_system();
  uint32_t* my_flag = p2p_select_flag_ptr(done_flags, my_rank);
  if (my_flag != nullptr) {
    st_release_sys_u32(my_flag, s);
  }
}

// Optional runtime-dlopen NCCL symbols (zero compile-time dependency!)
struct NcclDynApi {
  void* lib = nullptr;
  typedef int (*fn_comm_init_all)(void**, int, const int*);
  typedef int (*fn_comm_destroy)(void*);
  typedef int (*fn_all_reduce)(const void*, void*, size_t, int, int, void*, cudaStream_t);
  fn_comm_init_all comm_init_all = nullptr;
  fn_comm_destroy comm_destroy = nullptr;
  fn_all_reduce all_reduce = nullptr;

  bool load_once() {
    if (lib != nullptr) return (comm_init_all && comm_destroy && all_reduce);
#if defined(__linux__)
    lib = dlopen("libnccl.so.2", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) lib = dlopen("libnccl.so", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return false;
    comm_init_all = reinterpret_cast<fn_comm_init_all>(dlsym(lib, "ncclCommInitAll"));
    comm_destroy  = reinterpret_cast<fn_comm_destroy>(dlsym(lib, "ncclCommDestroy"));
    all_reduce    = reinterpret_cast<fn_all_reduce>(dlsym(lib, "ncclAllReduce"));
    return (comm_init_all && comm_destroy && all_reduce);
#else
    return false;
#endif
  }
};

static inline NcclDynApi& get_nccl_api() {
  static NcclDynApi api;
  return api;
}

#endif  // __CUDACC__

// In-process reusable sense-reversing barrier
struct SpinBarrier {
  int32_t total = 1;
  std::atomic<int32_t> arrived{0};
  std::atomic<uint64_t> epoch{0};

  void reset(int32_t n) {
    total = std::max<int32_t>(1, n);
    arrived.store(0, std::memory_order_relaxed);
    epoch.store(0, std::memory_order_relaxed);
  }

  void wait() {
    if (total <= 1) return;
    const uint64_t e = epoch.load(std::memory_order_acquire);
    if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == total) {
      arrived.store(0, std::memory_order_relaxed);
      epoch.store(e + 1, std::memory_order_release);
    } else {
      while (epoch.load(std::memory_order_acquire) == e) {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#elif defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#endif
      }
    }
  }
};

struct DistGroup {
  int32_t group_id = 0;
  int32_t world_size = 1;
  int32_t backend = DIST_INPROC_HOST;
  std::atomic<int32_t> ref_count{0};

  // Per-rank registered state
  int32_t dev_ids[kMaxWorldSize]{};
  float* rank_bufs[kMaxWorldSize]{};            // Current call's buffer pointer
  float* rank_staging[kMaxWorldSize]{};         // Ping-pong slot 0
  float* rank_staging_b[kMaxWorldSize]{};       // Ping-pong slot 1 (for GPU-side P2P sync)
  size_t rank_staging_elems[kMaxWorldSize]{};   // Capacity in floats (per slot)
  std::vector<float> host_partials[kMaxWorldSize];

#if defined(__CUDACC__) || defined(STRATA_GPU)
  uint32_t* d_rank_seq[kMaxWorldSize]{};
  uint32_t* d_ready_flag[kMaxWorldSize]{};
  uint32_t* d_done_flag[kMaxWorldSize]{};
  cudaEvent_t ev_ready[kMaxWorldSize]{};
  cudaEvent_t ev_done[kMaxWorldSize]{};
  void* nccl_comms[kMaxWorldSize]{};
  bool p2p_checked = false;
  bool p2p_direct_ok = false;
  bool p2p_gpu_sync_ok = false;
  bool all_distinct_devs = false;
  bool nccl_ready = false;
#endif

  // Immutable host-side orbital snapshot broadcast slots (0 B GPU VRAM).
  neutr::orbital_tp::OrbitalStepSnapshot orbital_rank_snaps[kMaxWorldSize]{};
  uint8_t orbital_rank_valid[kMaxWorldSize]{};
  uint32_t orbital_rank_seq_gens[kMaxWorldSize]{};
  uint32_t orbital_rank_checksums[kMaxWorldSize]{};
  uint32_t orbital_rank_span_checksums[kMaxWorldSize]{};

  SpinBarrier barrier_a;
  SpinBarrier barrier_b;
  std::mutex setup_mu;

  explicit DistGroup(int32_t gid, int32_t ws)
      : group_id(gid),
        world_size(std::max<int32_t>(1, std::min<int32_t>(ws, kMaxWorldSize))) {
    for (int i = 0; i < kMaxWorldSize; ++i) {
      dev_ids[i] = -1;
      rank_bufs[i] = nullptr;
      rank_staging[i] = nullptr;
      rank_staging_b[i] = nullptr;
      rank_staging_elems[i] = 0;
    }
    barrier_a.reset(world_size);
    barrier_b.reset(world_size);
  }

  ~DistGroup() {
#if defined(__CUDACC__) || defined(STRATA_GPU)
    for (int r = 0; r < kMaxWorldSize; ++r) {
      if (dev_ids[r] >= 0) {
        (void)cudaSetDevice(dev_ids[r]);
      }
      if (rank_staging[r]) { cudaFree(rank_staging[r]); rank_staging[r] = nullptr; }
      if (rank_staging_b[r]) { cudaFree(rank_staging_b[r]); rank_staging_b[r] = nullptr; }
      if (d_rank_seq[r]) { cudaFree(d_rank_seq[r]); d_rank_seq[r] = nullptr; }
      if (d_ready_flag[r]) { cudaFree(d_ready_flag[r]); d_ready_flag[r] = nullptr; }
      if (d_done_flag[r]) { cudaFree(d_done_flag[r]); d_done_flag[r] = nullptr; }
      if (ev_ready[r]) { cudaEventDestroy(ev_ready[r]); ev_ready[r] = nullptr; }
      if (ev_done[r]) { cudaEventDestroy(ev_done[r]); ev_done[r] = nullptr; }
      if (nccl_comms[r] && get_nccl_api().comm_destroy) {
        get_nccl_api().comm_destroy(nccl_comms[r]);
        nccl_comms[r] = nullptr;
      }
    }
#endif
  }

  bool gpu_graph_safe() const {
    if (world_size <= 1) return true;
#if defined(__CUDACC__) || defined(STRATA_GPU)
    return p2p_gpu_sync_ok || nccl_ready;
#else
    return false;
#endif
  }

  void register_rank_cpu(int32_t rank) {
    std::lock_guard<std::mutex> lk(setup_mu);
    if (rank >= 0 && rank < kMaxWorldSize) {
      dev_ids[rank] = -1;
    }
    backend = DIST_INPROC_HOST;
  }

#if defined(__CUDACC__) || defined(STRATA_GPU)
  bool register_rank_cuda(int32_t rank, int32_t device_id, size_t init_elems) {
    std::lock_guard<std::mutex> lk(setup_mu);
    if (rank < 0 || rank >= world_size || rank >= kMaxWorldSize) return false;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) return false;
    const int32_t eff_dev = (device_id >= 0 && device_id < ndev) ? device_id : (rank % ndev);
    dev_ids[rank] = eff_dev;
    if (cudaSetDevice(eff_dev) != cudaSuccess) return false;

    // Pre-allocate generous staging capacity (>= 4M floats = 16 MiB) so CUDA Graph replay never reallocates!
    const size_t cap = std::max<size_t>(init_elems, 4u * 1024u * 1024u);
    if (!rank_staging[rank] || rank_staging_elems[rank] < cap) {
      if (rank_staging[rank]) cudaFree(rank_staging[rank]);
      if (rank_staging_b[rank]) cudaFree(rank_staging_b[rank]);
      if (cudaMalloc(&rank_staging[rank], cap * sizeof(float)) != cudaSuccess) return false;
      if (cudaMalloc(&rank_staging_b[rank], cap * sizeof(float)) != cudaSuccess) return false;
      rank_staging_elems[rank] = cap;
    }
    if (!d_rank_seq[rank]) {
      if (cudaMalloc(&d_rank_seq[rank], 64) != cudaSuccess) return false;
      if (cudaMemset(d_rank_seq[rank], 0, 64) != cudaSuccess) return false;
    }
    if (!d_ready_flag[rank]) {
      if (cudaMalloc(&d_ready_flag[rank], 64) != cudaSuccess) return false;
      if (cudaMemset(d_ready_flag[rank], 0, 64) != cudaSuccess) return false;
    }
    if (!d_done_flag[rank]) {
      if (cudaMalloc(&d_done_flag[rank], 64) != cudaSuccess) return false;
      if (cudaMemset(d_done_flag[rank], 0, 64) != cudaSuccess) return false;
    }
    if (!ev_ready[rank]) {
      if (cudaEventCreateWithFlags(&ev_ready[rank], cudaEventDisableTiming) != cudaSuccess) return false;
    }
    if (!ev_done[rank]) {
      if (cudaEventCreateWithFlags(&ev_done[rank], cudaEventDisableTiming) != cudaSuccess) return false;
    }

    // Once all ranks have registered, probe P2P access & optional NCCL!
    bool all_reg = true;
    for (int r = 0; r < world_size; ++r) {
      if (dev_ids[r] < 0) all_reg = false;
    }
    if (all_reg && !p2p_checked) {
      p2p_checked = true;
      bool all_same_or_p2p = true;
      bool all_distinct = true;
      for (int i = 0; i < world_size; ++i) {
        for (int j = 0; j < world_size; ++j) {
          if (i == j) continue;
          if (dev_ids[i] == dev_ids[j]) {
            all_distinct = false;
            continue;
          }
          int can = 0;
          (void)cudaDeviceCanAccessPeer(&can, dev_ids[i], dev_ids[j]);
          if (can) {
            (void)cudaSetDevice(dev_ids[i]);
            cudaError_t pe = cudaDeviceEnablePeerAccess(dev_ids[j], 0);
            if (pe == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
            else if (pe != cudaSuccess) { (void)cudaGetLastError(); all_same_or_p2p = false; }
          } else {
            all_same_or_p2p = false;
          }
        }
      }
      (void)cudaSetDevice(eff_dev);
      all_distinct_devs = all_distinct;
      p2p_direct_ok = all_same_or_p2p;
      const char* env_gpu_sync = getenv("NEUTR_P2P_GPU_SYNC");
      const bool allow_gpu_sync = (!env_gpu_sync || env_gpu_sync[0] != '0');
      p2p_gpu_sync_ok = (p2p_direct_ok && all_distinct_devs && allow_gpu_sync);
      backend = p2p_direct_ok ? DIST_CUDA_P2P : DIST_INPROC_HOST;

      // Optional runtime NCCL when explicitly requested & all ranks on distinct GPUs
      const char* env_nccl = getenv("NEUTR_USE_NCCL");
      if (env_nccl && env_nccl[0] == '1' && all_distinct && get_nccl_api().load_once()) {
        int rc = get_nccl_api().comm_init_all(nccl_comms, world_size, dev_ids);
        if (rc == 0) {
          nccl_ready = true;
          backend = DIST_NCCL_DLOPEN;
        }
      }
    }
    return true;
  }

  bool ensure_staging_cuda(int32_t rank, size_t n) {
    if (rank_staging_elems[rank] >= n && rank_staging[rank] != nullptr && rank_staging_b[rank] != nullptr) return true;
    std::lock_guard<std::mutex> lk(setup_mu);
    if (rank_staging_elems[rank] >= n && rank_staging[rank] != nullptr && rank_staging_b[rank] != nullptr) return true;
    (void)cudaSetDevice(dev_ids[rank]);
    if (rank_staging[rank]) cudaFree(rank_staging[rank]);
    if (rank_staging_b[rank]) cudaFree(rank_staging_b[rank]);
    const size_t cap = std::max<size_t>(n, rank_staging_elems[rank] * 2);
    if (cudaMalloc(&rank_staging[rank], cap * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&rank_staging_b[rank], cap * sizeof(float)) != cudaSuccess) return false;
    rank_staging_elems[rank] = cap;
    return true;
  }
#endif

  // CPU deterministic rank-ordered AllReduce sum in-place on `buf[0..n-1]`.
  void allreduce_sum_cpu(int32_t rank, float* buf, size_t n) {
    if (world_size <= 1 || n == 0) return;
    host_partials[rank].assign(buf, buf + n);
    barrier_a.wait();
    for (size_t i = 0; i < n; ++i) {
      float acc = host_partials[0][i];
      for (int32_t r = 1; r < world_size; ++r) {
        acc += host_partials[r][i];
      }
      buf[i] = acc;
    }
    barrier_b.wait();
  }

  // Rank-0 -> Rank-(W-1) immutable 1664 B ORBS snapshot broadcast with
  // strict epoch/hash/slot/checksum validation and cross-rank agreement check.
  bool broadcast_orbital_snapshot_host(
      int32_t                                      rank,
      const neutr::orbital_tp::OrbitalStepSnapshot* r0_snap_opt,
      int32_t                                      expected_slot_id,
      uint64_t                                     expected_tier_hash,
      uint64_t                                     expected_epoch,
      neutr::orbital_tp::OrbitalStepSnapshot*      out_snap) {
    if (world_size < 1 || world_size > kMaxWorldSize ||
        rank < 0 || rank >= world_size || !out_snap) {
      if (out_snap) std::memset(out_snap, 0, sizeof(*out_snap));
      return false;
    }
    if (world_size == 1) {
      if (!r0_snap_opt) {
        std::memset(out_snap, 0, sizeof(*out_snap));
        return false;
      }
      if (!neutr::orbital_tp::validate_broadcast_snapshot(
              *r0_snap_opt, expected_slot_id, expected_tier_hash, expected_epoch)) {
        std::memset(out_snap, 0, sizeof(*out_snap));
        return false;
      }
      *out_snap = *r0_snap_opt;
      return true;
    }
    if (rank == 0) {
      if (!r0_snap_opt) {
        std::memset(&orbital_rank_snaps[0], 0, sizeof(orbital_rank_snaps[0]));
      } else {
        orbital_rank_snaps[0] = *r0_snap_opt;
      }
    }
    barrier_a.wait();
    const bool valid = neutr::orbital_tp::validate_broadcast_snapshot(
        orbital_rank_snaps[0], expected_slot_id, expected_tier_hash, expected_epoch);
    if (rank != 0) {
      orbital_rank_snaps[rank] = orbital_rank_snaps[0];
    }
    orbital_rank_valid[rank] = valid ? 1u : 0u;
    orbital_rank_seq_gens[rank] = valid
        ? orbital_rank_snaps[0].rank0_seq_gen
        : neutr::orbital_tp::kInvalidSeqGen;
    orbital_rank_checksums[rank] = valid
        ? orbital_rank_snaps[0].frame.checksum_xor
        : neutr::orbital_tp::kInvalidChecksum;
    orbital_rank_span_checksums[rank] = valid
        ? orbital_rank_snaps[0].span_checksum_xor
        : neutr::orbital_tp::kInvalidSpanChecksum;
    barrier_b.wait();
    bool all_valid = valid;
    for (int32_t r = 0; r < world_size; ++r) {
      if (orbital_rank_valid[r] != 1u) {
        all_valid = false;
        break;
      }
    }
    const bool agree = all_valid && neutr::orbital_tp::verify_rank_agreement(
        orbital_rank_seq_gens, orbital_rank_checksums, orbital_rank_span_checksums, world_size);
    if (!agree) {
      std::memset(out_snap, 0, sizeof(*out_snap));
      return false;
    }
    *out_snap = orbital_rank_snaps[rank];
    return true;
  }

#if defined(__CUDACC__) || defined(STRATA_GPU)
  // CUDA deterministic rank-ordered AllReduce sum in-place on `d_buf[0..n-1]`.
  bool allreduce_sum_cuda(int32_t rank, float* d_buf, size_t n, cudaStream_t stream) {
    if (world_size <= 1 || n == 0) return true;
    (void)cudaSetDevice(dev_ids[rank]);

    if (backend == DIST_NCCL_DLOPEN && nccl_ready && nccl_comms[rank]) {
      static constexpr int kNcclFloat32 = 7;
      static constexpr int kNcclSum = 0;
      const int rc = get_nccl_api().all_reduce(d_buf, d_buf, n, kNcclFloat32, kNcclSum, nccl_comms[rank], stream);
      return (rc == 0);
    }

    if (p2p_gpu_sync_ok && rank_staging_elems[rank] >= n) {
      // Zero-host-barrier GPU-side ping-pong NVLink P2P AllReduce (100% CUDA-Graphable!).
      P2PFlagPtrs rflags{}, dflags{};
      P2PPtrs ptrs0{}, ptrs1{};
      for (int32_t r = 0; r < world_size; ++r) {
        rflags.ptr[r] = d_ready_flag[r];
        dflags.ptr[r] = d_done_flag[r];
        ptrs0.ptr[r] = rank_staging[r];
        ptrs1.ptr[r] = rank_staging_b[r];
      }
      const unsigned grid = static_cast<unsigned>((n + 255) / 256);
      k_dist_p2p_wait_slot<<<1, 32, 0, stream>>>(d_rank_seq[rank], dflags, rank, world_size);
      k_dist_p2p_stage_pp<<<grid, 256, 0, stream>>>(d_buf, rank_staging[rank], rank_staging_b[rank], d_rank_seq[rank], n);
      k_dist_p2p_sync_ready<<<1, 32, 0, stream>>>(d_rank_seq[rank], rflags, rank, world_size);
      k_dist_allreduce_det_f32_pp<<<grid, 256, 0, stream>>>(d_buf, ptrs0, ptrs1, d_rank_seq[rank], world_size, n);
      k_dist_p2p_signal_done<<<1, 32, 0, stream>>>(d_rank_seq[rank], dflags, rank);
      return true;
    }

    if (p2p_direct_ok) {
      if (!ensure_staging_cuda(rank, n)) return false;
      if (cudaMemcpyAsync(rank_staging[rank], d_buf, n * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        return false;
      }
      if (cudaEventRecord(ev_ready[rank], stream) != cudaSuccess) return false;
      barrier_a.wait();

      P2PPtrs ptrs{};
      for (int32_t r = 0; r < world_size; ++r) {
        ptrs.ptr[r] = rank_staging[r];
        if (r != rank) {
          if (cudaStreamWaitEvent(stream, ev_ready[r], 0) != cudaSuccess) return false;
        }
      }
      const unsigned grid = static_cast<unsigned>((n + 255) / 256);
      k_dist_allreduce_det_f32<<<grid, 256, 0, stream>>>(d_buf, ptrs, world_size, n);
      if (cudaEventRecord(ev_done[rank], stream) != cudaSuccess) return false;
      barrier_b.wait();
      for (int32_t r = 0; r < world_size; ++r) {
        if (r != rank) {
          if (cudaStreamWaitEvent(stream, ev_done[r], 0) != cudaSuccess) return false;
        }
      }
      return true;
    }

    // Host-staged fallback for non-P2P multi-GPU topologies
    host_partials[rank].resize(n);
    if (cudaMemcpyAsync(host_partials[rank].data(), d_buf, n * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
    barrier_a.wait();
    std::vector<float> reduced(n);
    for (size_t i = 0; i < n; ++i) {
      float acc = host_partials[0][i];
      for (int32_t r = 1; r < world_size; ++r) acc += host_partials[r][i];
      reduced[i] = acc;
    }
    if (cudaMemcpyAsync(d_buf, reduced.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
    barrier_b.wait();
    return true;
  }
#endif
};

// Process-global registry of active distributed groups keyed by group_id
class GroupRegistry {
 public:
  static GroupRegistry& instance() {
    static GroupRegistry reg;
    return reg;
  }

  std::shared_ptr<DistGroup> acquire(int32_t group_id, int32_t world_size) {
    if (world_size < 1 || world_size > kMaxWorldSize) return nullptr;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = groups_.find(group_id);
    if (it != groups_.end()) {
      auto sp = it->second.lock();
      if (sp && sp->world_size == world_size) {
        sp->ref_count.fetch_add(1, std::memory_order_acq_rel);
        return sp;
      }
    }
    auto sp = std::make_shared<DistGroup>(group_id, world_size);
    sp->ref_count.store(1, std::memory_order_release);
    groups_[group_id] = sp;
    return sp;
  }

 private:
  std::mutex mu_;
  std::unordered_map<int32_t, std::weak_ptr<DistGroup>> groups_;
};

}  // namespace neutr_dist
