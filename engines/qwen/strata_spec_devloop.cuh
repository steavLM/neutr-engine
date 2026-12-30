// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// On-Device CUDA 13.0 Conditional Graph Speculative Loop:
//   - B=1 Greedy DFlash2 + Fused Greedy lm_head (lm_mode=5) + Multi-Depth StairCut Trees (tap in {0,1,2})
//   - B=1 Sampled & Dual-Temperature (0.9 -> 0.6) Exact Full-K Block Verification (Sun et al., ICLR 2025 Alg. 2)
//   - B=2..8 Batched Greedy DFlash2 + Fused Greedy lm_head (0 intra-round & 75% fewer inter-round host syncs!)
//   - Shared Cross-Turn Online Suffix Automaton (SAM) handoff for K<=15 verbatim bursts.
//
// Included by strata_qwen38_flash.cu right after strata_ondevice_loop.cuh.
#pragma once

#if defined(STRATA_HIP_AMD) || (defined(__CUDACC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040)

#include <cstddef>
#include <type_traits>
#include <unordered_map>
#include <vector>
#ifdef STRATA_HIP_AMD
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/amd_hsa_queue.h>
#include <hsa/amd_hsa_signal.h>
#else
#include "strata_galaxy_spec.cuh"
#endif
#include "../common/cuda_cond_graph_compat.cuh"
#include "strata_sampled_spec_turbo.cuh"
#include "strata_qwen_hypermoe.cuh"

namespace strata {

#ifndef STRATA_QWEN_EFFECTIVE_NUM_SMS_DEFINED
#define STRATA_QWEN_EFFECTIVE_NUM_SMS_DEFINED 1
static inline int32_t strata_qwen_effective_num_sms() noexcept {
  int dev = 0, sms = 48;
  if (cudaGetDevice(&dev) == cudaSuccess) {
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  }
  return (sms > 0) ? sms : 48;
}
#endif

#ifdef STRATA_HIP_AMD
// Lightweight HIP compatibility types for Galaxy G2.2 dynamic p_min (CUDA-only opt-in module)
static constexpr float kGalaxyPMinDefault = 0.25f;
static constexpr float kGalaxyPMinMin     = 0.05f;
static constexpr float kGalaxyPMinMax     = 0.65f;
struct GalaxyDynPMinSlot {
  uint32_t enabled;
  float    eff_p_min;
};
struct GalaxyDynPMinState {
  bool               enabled   = false;
  int32_t            max_slots = 0;
  GalaxyDynPMinSlot* d_slots   = nullptr;
  cudaError_t init(int32_t, float, bool, bool, int32_t, cudaStream_t) { return cudaSuccess; }
  void destroy() { d_slots = nullptr; max_slots = 0; enabled = false; }
};
static inline bool galaxy_dyn_pmin_enabled() { return false; }
__global__ inline void k_galaxy_reset_pmin_slots(
    GalaxyDynPMinSlot*, const int32_t*, int32_t, float, int32_t, int32_t) {}
__global__ inline void k_galaxy_update_pmin(
    GalaxyDynPMinSlot*, const int32_t*, const int32_t*,
    const int32_t*, const int32_t*, const float*,
    float*, int32_t, int32_t, int32_t) {}

using SdlCondHandle = uint32_t*;
__device__ __forceinline__ void sdl_set_cond(SdlCondHandle h, unsigned int val) {
  if (h != nullptr) {
    __atomic_store_n(h, static_cast<uint32_t>(val), __ATOMIC_RELEASE);
  }
}

template <typename T>
__device__ __forceinline__ T sdl_hip_to_vgpr(T v) {
#if defined(__HIP_DEVICE_COMPILE__)
  static_assert(sizeof(T) == 4 || sizeof(T) == 8);
  if constexpr (sizeof(T) == 8) {
    uint64_t u = 0;
    __builtin_memcpy(&u, &v, 8);
    asm volatile("" : "+v"(u));
    __builtin_memcpy(&v, &u, 8);
  } else {
    uint32_t u = 0;
    __builtin_memcpy(&u, &v, 4);
    asm volatile("" : "+v"(u));
    __builtin_memcpy(&v, &u, 4);
  }
#endif
  return v;
}

__host__ __device__ __forceinline__ int32_t sdl_tree_pack_tas4(
    int32_t tas0, int32_t tap0,
    int32_t tas1 = 0, int32_t tap1 = 0,
    int32_t tas2 = 0, int32_t tap2 = 0) {
  if (tas0 <= 0 || tas0 > 15 || tap0 < 0 || tap0 >= tas0) return 0;
  int32_t v = (tas0 & 0xF) | ((tap0 & 0xF) << 16);
  if (tas1 > tas0 && tas1 <= 15 && tap1 >= tap0 && tap1 < tas0) {
    v |= ((tas1 & 0xF) << 8) | ((tap1 & 0xF) << 24);
    if (tas2 > tas1 && tas2 <= 15 && tap2 >= tap1 && tap2 < tas0) {
      v |= ((tas2 & 0xF) << 4) | ((tap2 & 0xF) << 12);
    }
  }
  return v;
}

__host__ __device__ __forceinline__ void sdl_tree_unpack_tas4(
    int32_t tas_raw, int32_t sb,
    int32_t* tas0_out, int32_t* tap0_out,
    int32_t* tas1_out, int32_t* tap1_out,
    int32_t* tas2_out, int32_t* tap2_out) {
  const int32_t t0 = tas_raw & 0xF;
  const int32_t p0 = (tas_raw >> 16) & 0xF;
  if (t0 > 0 && t0 < sb && p0 < t0) {
    *tas0_out = t0;
    *tap0_out = p0;
    const int32_t t1 = (tas_raw >> 8) & 0xF;
    const int32_t p1 = (tas_raw >> 24) & 0xF;
    if (t1 > t0 && t1 < sb && p1 >= p0 && p1 < t0) {
      *tas1_out = t1;
      *tap1_out = p1;
      const int32_t t2 = (tas_raw >> 4) & 0xF;
      const int32_t p2 = (tas_raw >> 12) & 0xF;
      if (t2 > t1 && t2 < sb && p2 >= p1 && p2 < t0) {
        *tas2_out = t2;
        *tap2_out = p2;
      } else {
        *tas2_out = 0;
        *tap2_out = 0;
      }
    } else {
      *tas1_out = 0;
      *tap1_out = 0;
      *tas2_out = 0;
      *tap2_out = 0;
    }
  } else {
    *tas0_out = 0;
    *tap0_out = 0;
    *tas1_out = 0;
    *tap1_out = 0;
    *tas2_out = 0;
    *tap2_out = 0;
  }
}

__host__ __device__ __forceinline__ bool sdl_tree_slot_branch4(
    int32_t tas_raw, int32_t s,
    int32_t* out_tas, int32_t* out_tap,
    int32_t* out_branch_id = nullptr) {
  const int32_t t0 = tas_raw & 0xF;
  const int32_t p0 = (tas_raw >> 16) & 0xF;
  if (t0 > 0 && p0 < t0 && s >= t0) {
    const int32_t t1 = (tas_raw >> 8) & 0xF;
    const int32_t p1 = (tas_raw >> 24) & 0xF;
    if (t1 > t0 && p1 >= p0 && p1 < t0 && s >= t1) {
      const int32_t t2 = (tas_raw >> 4) & 0xF;
      const int32_t p2 = (tas_raw >> 12) & 0xF;
      if (t2 > t1 && p2 >= p1 && p2 < t0 && s >= t2) {
        *out_tas = t2;
        *out_tap = p2;
        if (out_branch_id) *out_branch_id = 3;
        return true;
      }
      *out_tas = t1;
      *out_tap = p1;
      if (out_branch_id) *out_branch_id = 2;
      return true;
    }
    *out_tas = t0;
    *out_tap = p0;
    if (out_branch_id) *out_branch_id = 1;
    return true;
  }
  *out_tas = 0;
  *out_tap = 0;
  if (out_branch_id) *out_branch_id = 0;
  return false;
}

// =============================================================================
// AMD ROCm/HIP gfx1151 Persistent HSA-AQL Speculative Device Loop
//   Eliminates per-round host dispatch bubbles on RDNA 3.5 by capturing a
//   speculative round's AQL kernel packet chain once (neutralizing the stream
//   queue slots with no-op BARRIER_AND packets so live KV/GDN state is NEVER
//   mutated during lazy capture) and self-dispatching rounds directly on GPU
//   via hardware doorbell until k_sdl_commit_and_decide writes *d_cond == 0.
//   Gracefully falls back to captured hipGraphExec_t if any non-kernel packet
//   with dependencies or unavailable hipStreamWaitValue32 is encountered.
// =============================================================================
struct SdlAqlLoopCtx {
  hsa_kernel_dispatch_packet_t* tmpl_pkts;
  int32_t                       n_pkts;
  uint32_t                      target_seq;
  amd_queue_v2_t*               loop_q;
  uint64_t                      doorbell_ptr;
  uint32_t*                     d_cond;
  uint32_t*                     d_done_seq;
  int32_t                       capturing;
  int32_t                       pad;
};

__global__ inline void k_sdl_aql_get_queue(amd_queue_v2_t** out_q) {
#ifdef __HIP_DEVICE_COMPILE__
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *out_q = reinterpret_cast<amd_queue_v2_t*>(
        reinterpret_cast<uintptr_t>(__builtin_amdgcn_queue_ptr()));
  }
#else
  (void)out_q;
#endif
}

__device__ __forceinline__ void sdl_aql_enqueue_body(SdlAqlLoopCtx* ctx) {
  __shared__ uint64_t s_base_idx;
  amd_queue_v2_t* q = ctx->loop_q;
  const int n = ctx->n_pkts;
  if (threadIdx.x == 0) {
    s_base_idx = __atomic_fetch_add(
        const_cast<uint64_t*>(&q->write_dispatch_id), static_cast<uint64_t>(n), __ATOMIC_ACQ_REL);
  }
  __syncthreads();
  const uint64_t base_idx = s_base_idx;
  const uint32_t mask = q->hsa_queue.size - 1u;
  auto* ring = reinterpret_cast<hsa_kernel_dispatch_packet_t*>(q->hsa_queue.base_address);

  // Coalesced 4-thread-per-packet uint4 copy (deferring packet 0 header word to publish atomically last)
  for (int idx = static_cast<int>(threadIdx.x); idx < n * 4; idx += static_cast<int>(blockDim.x)) {
    const int p = idx >> 2;
    const int q4 = idx & 3;
    const uint4* src4 = reinterpret_cast<const uint4*>(&ctx->tmpl_pkts[p]);
    uint4* dst4 = reinterpret_cast<uint4*>(&ring[(base_idx + static_cast<uint64_t>(p)) & mask]);
    if (p == 0 && q4 == 0) {
      const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src4);
      uint32_t* d32 = reinterpret_cast<uint32_t*>(dst4);
      d32[1] = s32[1];
      d32[2] = s32[2];
      d32[3] = s32[3];
    } else {
      dst4[q4] = src4[q4];
    }
  }
  __syncthreads();
  __threadfence_system();
  if (threadIdx.x == 0) {
    const uint32_t hdr0 = *reinterpret_cast<const uint32_t*>(&ctx->tmpl_pkts[0]);
    uint32_t* dst0 = reinterpret_cast<uint32_t*>(&ring[base_idx & mask]);
    __atomic_store_n(dst0, hdr0, __ATOMIC_RELEASE);
    __threadfence_system();
    volatile uint64_t* db = reinterpret_cast<volatile uint64_t*>(ctx->doorbell_ptr);
    __atomic_store_n(const_cast<uint64_t*>(db), base_idx + static_cast<uint64_t>(n - 1), __ATOMIC_RELEASE);
  }
}

__global__ __launch_bounds__(256)
inline void k_sdl_aql_start(SdlAqlLoopCtx* ctx, uint32_t target_seq) {
  __shared__ uint32_t s_go;
  if (threadIdx.x == 0) {
    ctx->target_seq = target_seq;
    s_go = __atomic_load_n(ctx->d_cond, __ATOMIC_ACQUIRE);
  }
  __syncthreads();
  if (s_go != 0u) {
    sdl_aql_enqueue_body(ctx);
  } else if (threadIdx.x == 0) {
    __threadfence_system();
    __atomic_store_n(ctx->d_done_seq, target_seq, __ATOMIC_RELEASE);
  }
}

__global__ __launch_bounds__(256)
inline void k_sdl_aql_step(SdlAqlLoopCtx* ctx) {
  if (ctx->capturing != 0) return;
  __shared__ uint32_t s_go;
  if (threadIdx.x == 0) {
    s_go = __atomic_load_n(ctx->d_cond, __ATOMIC_ACQUIRE);
  }
  __syncthreads();
  if (s_go != 0u) {
    sdl_aql_enqueue_body(ctx);
  } else if (threadIdx.x == 0) {
    __threadfence_system();
    __atomic_store_n(ctx->d_done_seq, ctx->target_seq, __ATOMIC_RELEASE);
  }
}

static inline hsa_status_t sdl_find_hsa_gpu_cb(hsa_agent_t agent, void* data) {
  hsa_device_type_t dev_type{};
  if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &dev_type) == HSA_STATUS_SUCCESS &&
      dev_type == HSA_DEVICE_TYPE_GPU) {
    struct Target { int want_idx; int cur_idx; hsa_agent_t found; }* t =
        reinterpret_cast<Target*>(data);
    if (t->cur_idx == t->want_idx) {
      t->found = agent;
      return HSA_STATUS_INFO_BREAK;
    }
    t->cur_idx += 1;
  }
  return HSA_STATUS_SUCCESS;
}

struct SdlAqlLoop {
  hsa_queue_t*                  loop_q      = nullptr;
  SdlAqlLoopCtx*                d_ctx       = nullptr;
  hsa_kernel_dispatch_packet_t* d_tmpl_pkts = nullptr;
  uint8_t*                      ka_arena    = nullptr;
  bool                          ka_is_dev   = false;
  uint32_t*                     d_cond      = nullptr;
  uint32_t*                     d_done_seq  = nullptr;
  uint32_t                      next_seq    = 0;
  int32_t                       n_pkts      = 0;
  bool                          aql_active  = false;
  hipGraphExec_t                fb_exec     = nullptr;

  void destroy() {
    if (fb_exec)     { (void)hipGraphExecDestroy(fb_exec); fb_exec = nullptr; }
    if (d_tmpl_pkts) { (void)hipFree(d_tmpl_pkts); d_tmpl_pkts = nullptr; }
    if (ka_arena) {
      if (ka_is_dev) (void)hipFree(ka_arena);
      else           (void)hipHostFree(ka_arena);
      ka_arena = nullptr;
      ka_is_dev = false;
    }
    if (loop_q)     { (void)hsa_queue_destroy(loop_q); loop_q = nullptr; }
    if (d_ctx)      { (void)hipHostFree(d_ctx); d_ctx = nullptr; }
    if (d_cond)     { (void)hipHostFree(d_cond); d_cond = nullptr; }
    if (d_done_seq) { (void)hipHostFree(d_done_seq); d_done_seq = nullptr; }
    n_pkts = 0;
    next_seq = 0;
    aql_active = false;
  }

  ~SdlAqlLoop() { destroy(); }

  bool alloc_sync_state() {
    if (d_cond == nullptr) {
      if (hipHostMalloc(&d_cond, sizeof(uint32_t), hipHostMallocCoherent) != hipSuccess) return false;
      *d_cond = 0u;
    }
    if (d_done_seq == nullptr) {
      if (hipHostMalloc(&d_done_seq, sizeof(uint32_t), hipHostMallocCoherent) != hipSuccess) return false;
      *d_done_seq = 0u;
    }
    if (d_ctx == nullptr) {
      if (hipHostMalloc(&d_ctx, sizeof(SdlAqlLoopCtx), hipHostMallocCoherent) != hipSuccess) return false;
      memset(d_ctx, 0, sizeof(SdlAqlLoopCtx));
    }
    return true;
  }

  // Captures one speculative round emitted by `body_fn(stream)` into a hardware HSA-AQL
  // self-dispatching ring (neutralizing stream_q slots with no-op BARRIER_AND packets so live
  // state is NEVER mutated!). Falls back to hipGraphExec_t if AQL capture cannot capture all ops.
  template <typename BodyFn>
  bool capture(hipStream_t stream, int dev, BodyFn&& body_fn, bool force_graph_fallback = false) {
    destroy();
    if (!alloc_sync_state()) return false;

    int can_wait = 0;
    (void)hipDeviceGetAttribute(&can_wait, hipDeviceAttributeCanUseStreamWaitValue, dev);
    const char* no_aql_ev = getenv("STRATA_NO_HIP_AQL_SPEC");
    const bool allow_aql = (!force_graph_fallback && can_wait != 0 && !(no_aql_ev && atoi(no_aql_ev) != 0));

    if (allow_aql) {
      if (hipStreamSynchronize(stream) == hipSuccess) {
        amd_queue_v2_t** d_qptr = nullptr;
        if (hipHostMalloc(&d_qptr, sizeof(amd_queue_v2_t*), hipHostMallocCoherent) == hipSuccess) {
          *d_qptr = nullptr;
          k_sdl_aql_get_queue<<<1, 32, 0, stream>>>(d_qptr);
          const hipError_t qe = hipStreamSynchronize(stream);
          amd_queue_v2_t* stream_q = (qe == hipSuccess) ? *d_qptr : nullptr;
          (void)hipHostFree(d_qptr);

          if (stream_q && stream_q->hsa_queue.base_address && stream_q->hsa_queue.size >= 256u) {
            d_ctx->d_cond     = d_cond;
            d_ctx->d_done_seq = d_done_seq;
            d_ctx->capturing  = 1;

            auto* sring = reinterpret_cast<hsa_kernel_dispatch_packet_t*>(stream_q->hsa_queue.base_address);
            const uint32_t smask = stream_q->hsa_queue.size - 1u;

            // Reserve 1 hardware-INVALID gate slot in the empty stream_q: the AMDGPU CP
            // CANNOT advance past an HSA_PACKET_TYPE_INVALID header, guaranteeing 100%
            // zero-race, zero-execution capture with ZERO mutation of live KV/GDN state!
            const uint64_t gate_idx = __atomic_fetch_add(
                const_cast<uint64_t*>(&stream_q->write_dispatch_id), 1ULL, __ATOMIC_ACQ_REL);
            __atomic_store_n(&sring[gate_idx & smask].header,
                             static_cast<uint16_t>(HSA_PACKET_TYPE_INVALID), __ATOMIC_RELEASE);

            const uint64_t idx_begin = gate_idx + 1ULL;
            body_fn(stream);
            k_sdl_aql_step<<<1, 256, 0, stream>>>(d_ctx);
            const uint64_t idx_end = __atomic_load_n(&stream_q->write_dispatch_id, __ATOMIC_ACQUIRE);
            const uint64_t raw_cnt = (idx_end >= idx_begin) ? (idx_end - idx_begin) : 0ULL;

            constexpr size_t kKaStride  = 2048;
            constexpr size_t kKaCopyMax = 1536;
            std::vector<hsa_kernel_dispatch_packet_t> captured_pkts;
            std::vector<uint8_t> h_ka_stage;
            int32_t unsupported_non_kd = 0;
            bool ring_ok = (raw_cnt > 0 && raw_cnt < static_cast<uint64_t>(stream_q->hsa_queue.size - 16));

            if (ring_ok) {
              captured_pkts.reserve(static_cast<size_t>(raw_cnt));
              const size_t ka_bytes = static_cast<size_t>(raw_cnt) * kKaStride;
              if (hipMalloc(&ka_arena, ka_bytes) == hipSuccess) {
                ka_is_dev = true;
                h_ka_stage.assign(ka_bytes, 0u);
              } else {
                (void)hipGetLastError();
                ka_arena = nullptr;
                ka_is_dev = false;
                if (hipHostMalloc(&ka_arena, ka_bytes, hipHostMallocCoherent) == hipSuccess) {
                  memset(ka_arena, 0, ka_bytes);
                } else {
                  ring_ok = false;
                }
              }
            }

            if (ring_ok) {
              for (uint64_t i = idx_begin; i < idx_end; ++i) {
                hsa_kernel_dispatch_packet_t pkt = sring[i & smask];
                const uint8_t ptype = static_cast<uint8_t>(pkt.header & 0xFFu);
                if (ptype == HSA_PACKET_TYPE_KERNEL_DISPATCH) {
                  const size_t ka_off = captured_pkts.size() * kKaStride;
                  uint8_t* dst_ka_cpu = ka_is_dev ? (h_ka_stage.data() + ka_off) : (ka_arena + ka_off);
                  if (pkt.kernarg_address != nullptr) {
                    const uintptr_t ka_addr = reinterpret_cast<uintptr_t>(pkt.kernarg_address);
                    const size_t to_2m = (1ULL << 21) - (ka_addr & ((1ULL << 21) - 1ULL));
                    const size_t cp_sz = std::min<size_t>(kKaCopyMax, to_2m);
                    memcpy(dst_ka_cpu, pkt.kernarg_address, cp_sz);
                    pkt.kernarg_address = ka_arena + ka_off;
                  }
                  pkt.completion_signal.handle = 0;
                  const uint16_t acq = static_cast<uint16_t>(
                      (captured_pkts.empty()) ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT);
                  const uint16_t rel = static_cast<uint16_t>(
                      (i + 1 == idx_end) ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT);
                  pkt.header = static_cast<uint16_t>(
                      HSA_PACKET_TYPE_KERNEL_DISPATCH |
                      (1u << HSA_PACKET_HEADER_BARRIER) |
                      (acq << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                      (rel << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
                  captured_pkts.push_back(pkt);
                } else if (ptype == HSA_PACKET_TYPE_BARRIER_AND) {
                  const auto* bp = reinterpret_cast<const hsa_barrier_and_packet_t*>(&pkt);
                  for (int d = 0; d < 5; ++d) {
                    if (bp->dep_signal[d].handle != 0) ++unsupported_non_kd;
                  }
                } else {
                  ++unsupported_non_kd;
                }
              }
            }

            // Neutralize ALL queued slots [idx_begin, idx_end) into instant no-op BARRIER_AND
            // packets (preserving original completion_signal at byte offset 56) BEFORE releasing gate_idx!
            const uint16_t nop_hdr = static_cast<uint16_t>(
                HSA_PACKET_TYPE_BARRIER_AND | (1u << HSA_PACKET_HEADER_BARRIER));
            for (uint64_t i = idx_begin; i < idx_end; ++i) {
              auto* bp = reinterpret_cast<hsa_barrier_and_packet_t*>(&sring[i & smask]);
              const hsa_signal_t saved_sig = bp->completion_signal;
              bp->reserved0 = 0;
              bp->reserved1 = 0;
              for (int d = 0; d < 5; ++d) bp->dep_signal[d].handle = 0;
              bp->reserved2 = 0;
              bp->completion_signal = saved_sig;
              __atomic_store_n(&bp->header, nop_hdr, __ATOMIC_RELEASE);
            }
            // Now release the hardware CP gate by turning gate_idx itself into a no-op BARRIER_AND!
            {
              auto* gbp = reinterpret_cast<hsa_barrier_and_packet_t*>(&sring[gate_idx & smask]);
              gbp->reserved0 = 0;
              gbp->reserved1 = 0;
              for (int d = 0; d < 5; ++d) gbp->dep_signal[d].handle = 0;
              gbp->reserved2 = 0;
              gbp->completion_signal.handle = 0;
              __atomic_store_n(&gbp->header, nop_hdr, __ATOMIC_RELEASE);
              hsa_signal_store_screlease(
                  stream_q->hsa_queue.doorbell_signal,
                  static_cast<hsa_signal_value_t>((idx_end > gate_idx) ? (idx_end - 1ULL) : gate_idx));
            }
            const hipError_t rel_e = hipStreamSynchronize(stream);
            d_ctx->capturing = 0;

            if (ring_ok && rel_e == hipSuccess && unsupported_non_kd == 0 && !captured_pkts.empty()) {
              bool upload_ok = true;
              if (ka_is_dev) {
                if (hipMemcpy(ka_arena, h_ka_stage.data(), captured_pkts.size() * kKaStride,
                              hipMemcpyHostToDevice) != hipSuccess) {
                  upload_ok = false;
                }
              }
              struct GpuFind { int want_idx; int cur_idx; hsa_agent_t found; } gf{dev, 0, {0}};
              (void)hsa_iterate_agents(sdl_find_hsa_gpu_cb, &gf);
              if (upload_ok && gf.found.handle != 0) {
                uint32_t ring_sz = 4096u;
                const uint32_t min_ring = static_cast<uint32_t>(captured_pkts.size() * 4u);
                while (ring_sz < min_ring && ring_sz < 131072u) ring_sz <<= 1;
                if (hsa_queue_create(gf.found, ring_sz, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr,
                                     UINT32_MAX, UINT32_MAX, &loop_q) == HSA_STATUS_SUCCESS && loop_q) {
                  if (hipMalloc(&d_tmpl_pkts, captured_pkts.size() * sizeof(hsa_kernel_dispatch_packet_t)) == hipSuccess &&
                      hipMemcpy(d_tmpl_pkts, captured_pkts.data(),
                                captured_pkts.size() * sizeof(hsa_kernel_dispatch_packet_t),
                                hipMemcpyHostToDevice) == hipSuccess) {
                    const auto* db_sig = reinterpret_cast<const amd_signal_t*>(loop_q->doorbell_signal.handle);
                    d_ctx->tmpl_pkts    = d_tmpl_pkts;
                    d_ctx->n_pkts       = static_cast<int32_t>(captured_pkts.size());
                    d_ctx->loop_q       = reinterpret_cast<amd_queue_v2_t*>(loop_q);
                    d_ctx->doorbell_ptr = reinterpret_cast<uint64_t>(db_sig->hardware_doorbell_ptr);
                    n_pkts              = static_cast<int32_t>(captured_pkts.size());
                    aql_active          = true;
                    return true;
                  }
                }
              }
            }
            // Clean partial AQL allocations before falling back to hipGraphExec_t
            if (d_tmpl_pkts) { (void)hipFree(d_tmpl_pkts); d_tmpl_pkts = nullptr; }
            if (ka_arena) {
              if (ka_is_dev) (void)hipFree(ka_arena);
              else           (void)hipHostFree(ka_arena);
              ka_arena = nullptr;
              ka_is_dev = false;
            }
            if (loop_q) { (void)hsa_queue_destroy(loop_q); loop_q = nullptr; }
          }
        }
      }
    }

    // Fallback: single-round captured hipGraphExec_t (zero capture-time side effects!)
    hipGraph_t g_fb = nullptr;
    if (hipStreamSynchronize(stream) != hipSuccess) return false;
    if (hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed) != hipSuccess) return false;
    body_fn(stream);
    if (hipStreamEndCapture(stream, &g_fb) != hipSuccess || g_fb == nullptr) return false;
    const hipError_t ie = hipGraphInstantiate(&fb_exec, g_fb, nullptr, nullptr, 0);
    (void)hipGraphDestroy(g_fb);
    if (ie != hipSuccess || fb_exec == nullptr) return false;
    aql_active = false;
    return true;
  }

  template <typename SeedFn>
  hipError_t launch(SeedFn&& seed_fn, hipStream_t stream, int32_t max_rounds_guard = 64) {
    seed_fn(stream);
    if (aql_active) {
      next_seq += 1u;
      if (next_seq == 0u) next_seq = 1u;
      k_sdl_aql_start<<<1, 256, 0, stream>>>(d_ctx, next_seq);
      return hipStreamWaitValue32(stream, d_done_seq, next_seq, hipStreamWaitValueGte, 0xffffffffu);
    }
    if (!fb_exec) return hipErrorInvalidValue;
    for (int32_t r = 0; r < max_rounds_guard; ++r) {
      const hipError_t se = hipStreamSynchronize(stream);
      if (se != hipSuccess) return se;
      if (__atomic_load_n(d_cond, __ATOMIC_ACQUIRE) == 0u) break;
      const hipError_t le = hipGraphLaunch(fb_exec, stream);
      if (le != hipSuccess) return le;
    }
    return hipSuccess;
  }
};
#else
using SdlCondHandle = cudaGraphConditionalHandle;
__device__ __forceinline__ void sdl_set_cond(SdlCondHandle h, unsigned int val) {
  if (h != 0) cudaGraphSetConditional(h, val);
}
#define sdl_tree_pack_tas4    st_tree_pack_tas4
#define sdl_tree_unpack_tas4  st_tree_unpack_tas4
#define sdl_tree_slot_branch4 st_tree_slot_branch4
#endif

// [W7-A] On-device GPU ring-buffer suffix extension constants & kill-switch (STRATA_NO_GPU_SUFFIX=1 disables)
static constexpr int32_t kSdlMaxExtK      = 15;  // Max extended draft tokens (S_max = 16, linear verify)
static constexpr int32_t kSdlMaxQ         = 8;   // Max query suffix length (up to 8 tokens)
static constexpr int32_t kSdlMaxHintSlots = 64;  // [M9-A3] Per-slot CPU suffix hint buffer slots (Lane A2 SAM hook)

static inline bool gpu_suffix_enabled() {
  static const bool en = []() {
    const char* ev = getenv("STRATA_NO_GPU_SUFFIX");
    return !(ev && atoi(ev) != 0);
  }();
  return en;
}

// Mid-size S=12 (K=11) verification bucket gate (STRATA_SDL_S12=0|1, default 1).
static inline bool sdl_s12_enabled() {
  static const bool en = []() {
    const char* ev = getenv("STRATA_SDL_S12");
    if (ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return en;
}

// [v16] Gate OVL launches by exact joint top-1 probability `p_joint_top1 = prod_{j=0..k_eff-1} p_top1(j) >= tau`
// (STRATA_OVL_PJOINT=0|1, default 1; strictly F_{-1}-measurable, zero host sync, 0.000000 KL).
static inline bool sdl_ovl_pjoint_enabled() {
  static const bool en = []() {
    const char* ev = getenv("STRATA_OVL_PJOINT");
    if (!ev || !ev[0]) return true;
    return atoi(ev) != 0;
  }();
  return en;
}

// [v16.1] Overlapped DF2 draft on tree rounds (STRATA_OVL_TREE=0|1, default 0 when STRATA_OVL_MAP=0, 1 when STRATA_OVL_MAP=1).
// Protected by higher `STRATA_OVL_TREE_TAU` (default 0.45f) or `STRATA_OVL_MAP_TAU` (default 0.36f).
static inline int32_t sdl_ovl_tree_explicit() {
  static const int32_t v = []() {
    const char* ev = getenv("STRATA_OVL_TREE");
    if (ev && ev[0]) return (atoi(ev) != 0) ? 1 : 0;
    return -1;
  }();
  return v;
}

static inline bool sdl_ovl_tree_enabled() {
  return sdl_ovl_tree_explicit() == 1;
}

// [v17 C1] MAP Landing-Point (full-main / single-reject r2_j / alt0) single-hypothesis OVL
// (STRATA_OVL_MAP=0|1, default 0; opt-in STRATA_OVL_MAP=1).
static inline bool sdl_ovl_map_enabled() {
  static const bool en = []() {
    const char* ev = getenv("STRATA_OVL_MAP");
    if (ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return en;
}

// [v17 C1] Minimum MAP landing probability to launch single-hypothesis OVL (STRATA_OVL_MAP_TAU, default 0.36f).
static inline float sdl_ovl_map_tau() {
  static const float t = []() {
    const char* ev = getenv("STRATA_OVL_MAP_TAU");
    if (!ev || !ev[0]) return 0.36f;
    const float v = static_cast<float>(atof(ev));
    if (!(v >= 0.0f && v <= 1.0f)) return 0.36f;
    return v;
  }();
  return t;
}

// [v17 A1] Glimmer-Style RoPE-Offset Hop-2 Cascade (B_df=8 + B_df=8 -> K=14 in S=12/S=16, strict 0.000000 KL!).
// Default 0 (opt-in STRATA_DF2_HOP2_CASCADE=1 when K <= 7 && block_size == 8).
static inline bool sdl_df2_hop2_cascade_enabled() {
  static const bool en = []() {
    const char* ev = getenv("STRATA_DF2_HOP2_CASCADE");
    if (ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return en;
}

// [v17 A1] Hop-1 joint top-1 probability threshold to trigger Hop-2 Cascade (STRATA_DF2_HOP2_TAU, default 0.45f).
static inline float sdl_df2_hop2_tau() {
  static const float t = []() {
    const char* ev = getenv("STRATA_DF2_HOP2_TAU");
    if (!ev || !ev[0]) return 0.45f;
    const float v = static_cast<float>(atof(ev));
    if (!(v >= 0.0f && v <= 1.0f)) return 0.45f;
    return v;
  }();
  return t;
}

// [v17 A1] Copy Hop-1 intra-layer FP16 K/V into d_ovl_kc/vc so Hop-2 attends to ovl_len=K (STRATA_DF2_HOP2_SELFKV, default 0).
static inline bool sdl_df2_hop2_selfkv_enabled() {
  static const bool en = []() {
    const char* ev = getenv("STRATA_DF2_HOP2_SELFKV");
    if (ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return en;
}

// [v17 B1] Zero-GDN-change K=7 Wide Tree in S=12/S=16 (STRATA_WIDE_TREE_S16=0|1, default 0; opt-in STRATA_WIDE_TREE_S16=1).
static inline bool sdl_wide_tree_s16_enabled() {
  static const bool en = []() {
    const char* ev = getenv("STRATA_WIDE_TREE_S16");
    if (ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return en;
}

// [v16] Overlapped DF2 draft joint top-1 probability threshold (STRATA_OVL_TAU, default 0.40f when STRATA_OVL_PJOINT=1, else 0.0f).
static inline float sdl_ovl_tau() {
  static const float t = []() {
    const char* ev = getenv("STRATA_OVL_TAU");
    if (!ev || !ev[0]) return sdl_ovl_pjoint_enabled() ? 0.40f : 0.0f;
    const float v = static_cast<float>(atof(ev));
    if (!(v >= 0.0f && v <= 1.0f)) return sdl_ovl_pjoint_enabled() ? 0.40f : 0.0f;
    return v;
  }();
  return t;
}

// [v16] Higher joint top-1 threshold for tree rounds and k_eff > 7 OVL launches (STRATA_OVL_TREE_TAU, default max(ovl_tau, 0.45f)).
static inline float sdl_ovl_tree_tau() {
  static const float t = []() {
    const float base_def = std::max<float>(sdl_ovl_tau(), 0.45f);
    const char* ev = getenv("STRATA_OVL_TREE_TAU");
    if (!ev || !ev[0]) return base_def;
    const float v = static_cast<float>(atof(ev));
    if (!(v >= 0.0f && v <= 1.0f)) return base_def;
    return v;
  }();
  return t;
}

// [v16] Emit & preserve disjoint alt0 tree branch during OVL draft so post-OVL-hit rounds retain tree rescue (STRATA_OVL_ALT0=0|1, default 1).
static inline bool sdl_ovl_alt0_enabled() {
  static const bool en = []() {
    const char* ev = getenv("STRATA_OVL_ALT0");
    if (!ev || !ev[0]) return true;
    return atoi(ev) != 0;
  }();
  return en;
}

// [v15 + v17] Dynamic overlapped draft width cap (STRATA_OVL_MAX_K).
// Unset = dynamic default: 7 (B_df <= 8) when k_big <= 7 to avoid NT=2 GEMM & 2x KV read cliff,
// and min(k_big, kDf2MaxBlock - 1) (up to 15, B_df = 16) when k_big > 7 (e.g. K=15 dflash2_dymoo)!
static inline int32_t sdl_ovl_max_k_env() {
  static const int32_t k = []() {
    const char* ev = getenv("STRATA_OVL_MAX_K");
    if (!ev || !ev[0]) return 0;  // 0 sentinel = dynamic default from k_big
    return std::max<int32_t>(3, std::min<int32_t>(kDf2MaxBlock - 1, atoi(ev)));
  }();
  return k;
}

static inline int32_t sdl_ovl_max_k(int32_t k_big = 7) {
  const int32_t env_k = sdl_ovl_max_k_env();
  if (env_k > 0) return env_k;
  const int32_t dyn_k = (k_big > 7) ? k_big : 7;
  return std::max<int32_t>(3, std::min<int32_t>(kDf2MaxBlock - 1, dyn_k));
}

// [v14.2] Overlapped DF2 draft EMA acceptance threshold fraction of k_eff (STRATA_OVL_EMA_FRAC, default 0.40f).
static inline float sdl_ovl_ema_frac() {
  static const float f = []() {
    const char* ev = getenv("STRATA_OVL_EMA_FRAC");
    if (!ev || !ev[0]) return 0.40f;
    const float v = static_cast<float>(atof(ev));
    if (!(v >= 0.0f && v <= 1.0f)) return 0.40f;
    return v;
  }();
  return f;
}

// [v14.2] Allow full Sequoia tree branches up to S - 1 - nv (STRATA_ALLOW_FULL_TREE=0|1, default 1).
static inline bool sdl_allow_full_tree_enabled() {
  static const bool en = []() {
    const char* ev = getenv("STRATA_ALLOW_FULL_TREE");
    if (ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return en;
}

// [v17.3] Smart EMA-aware S=4 throttling inside adapt2 (0.000000 KL: strictly F_{-1}-measurable in sampled;
// greedy also preserves nv >= 6 bursts & suffix matches!). Default ON (STRATA_ADAPT2_LOW_EMA_S4=0|1).
static inline bool sdl_adapt2_low_ema_s4_enabled() {
  static const bool en = []() {
    const char* ev = getenv("STRATA_ADAPT2_LOW_EMA_S4");
    if (ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return en;
}

static inline float sdl_adapt2_s4_ema_thresh() {
  static const float thr = []() {
    const char* ev = getenv("STRATA_ADAPT2_S4_EMA");
    if (!ev || !ev[0]) return 2.05f;
    const float v = static_cast<float>(atof(ev));
    if (!(v >= 0.0f && v <= 8.0f)) return 2.05f;
    return v;
  }();
  return thr;
}

// [M9-A3] CPU suffix hint consumer kill-switch (STRATA_NO_CPU_SUFFIX_HINTS=1 disables)
static inline bool cpu_suffix_hints_enabled() {
  static const bool en = []() {
    const char* ev = getenv("STRATA_NO_CPU_SUFFIX_HINTS");
    return !(ev && atoi(ev) != 0);
  }();
  return en;
}

// [M9-A3] Device-side per-slot CPU suffix hint struct (populated asynchronously by Lane A2's 256K Grace SAM
// via StrataSpecDevLoop::set_cpu_suffix_hints() and merged precision-safely inside k_sdl_gpu_suffix_extend!).
struct SdlCpuSuffixHint {
  int32_t n_valid;        // 0..kSdlMaxExtK (0 = empty / consumed)
  int32_t anchor_tok;     // expected anchor token (-1 = wildcard)
  int32_t expected_pos0;  // expected pos0 (-1 = wildcard)
  int32_t match_len;      // suffix match length (>= 4 with n_valid >= 4, or >= 5 with n_valid >= 2, for S=8/12/16 promotion)
  int32_t ids[16];        // proposed continuation token IDs [0..n_valid-1]
};

#if STRATA_HAS_CUDA_COND_GRAPH
static inline cudaError_t sdl_stream_get_capture_info(
    cudaStream_t stream,
    cudaStreamCaptureStatus* status,
    unsigned long long* id,
    cudaGraph_t* graph,
    const cudaGraphNode_t** deps,
    size_t* num_deps) {
  return ::strata::cuda_cond_graph::stream_get_capture_info_compat(
      stream, status, id, graph, deps, num_deps);
}

static inline cudaError_t sdl_stream_update_capture_deps(
    cudaStream_t stream,
    cudaGraphNode_t* deps,
    size_t num_deps,
    unsigned int flags) {
  return ::strata::cuda_cond_graph::stream_update_capture_deps_compat(
      stream, deps, num_deps, flags);
}
#endif

// [W8-B] Per-slot batched GPU ring-buffer suffix extension kill-switch (STRATA_NO_BATCH_GPU_SUFFIX=1 disables)
static inline bool batch_gpu_suffix_enabled() {
  static const bool en = []() {
    if (!gpu_suffix_enabled()) return false;
    const char* ev = getenv("STRATA_NO_BATCH_GPU_SUFFIX");
    return !(ev && atoi(ev) != 0);
  }();
  return en;
}

// [v16] Planar-P6 DF2 shortlist vocabulary (e.g. STRATA_DF2_SHORT_VOCAB=98304 / 65536 / 0).
// Default ON (98304) on >=80-SM CUDA GPUs (override STRATA_DF2_SHORT_VOCAB=0 to disable);
// activates E.lm_head_mtp_short + E.d_mtp_draft_vocab_map + DynCtx for BOTH greedy and sampled DF2!
static inline bool df2_short_vocab_enabled() {
  static const int env_ov = []() {
    const char* ev = getenv("STRATA_DF2_SHORT_VOCAB");
    return (ev && ev[0]) ? ((atoi(ev) > 0) ? 1 : 0) : -1;
  }();
  if (env_ov >= 0) return env_ov != 0;
#ifndef STRATA_HIP_AMD
  return strata_qwen_effective_num_sms() >= 80;
#else
  return false;
#endif
}

static inline bool df2_short_vocab_explicit() {
  static const bool ex = []() {
    const char* ev = getenv("STRATA_DF2_SHORT_VOCAB");
    return (ev != nullptr && ev[0] != '\0');
  }();
  return ex;
}

struct SpecDevLoopCtl {
  int32_t slot_id;
  int32_t cur_tok;
  int32_t pos0;
  int32_t draft_k;
  int32_t S;
  int32_t max_rounds;
  int32_t budget;
  int32_t max_context;
  int32_t ignore_eos;
  int32_t block_premature_eos;
  int32_t think_mask_flags;
  int32_t n_eos;
  int32_t eos[kDevLoopMaxEos];
  float   p_min;

  // Sampled / Dual-Temperature support (exact Block Verification on device!)
  int32_t is_sampled;
  int32_t block_verify;
  float   accept_soft;
  uint64_t final_rng_seed;

  // [Wave 13-A / Wave 14-B] Sampled Spec Turbo calibrated per-round p_min state
  int32_t sampled_turbo_en;
  int32_t sampled_pmin_explicit;
  int32_t sampled_hd_lenient_en;
  float   sampled_greedy_p_min;
  float   sampled_pmin_base;
  float   sampled_think_pmin;

  // Dynamic per-round / cumulative outputs written on GPU
  int32_t gen_cnt;
  int32_t rounds_done;
  int32_t drafts_offered;
  int32_t drafts_accepted;
  int32_t eos_guard_saves;
  int32_t stop_reason;    // 0=rounds, 1=eos, 2=budget, 3=think_close, 4=ctx
  int32_t cur_k_eff;
  int32_t cur_pos0;
  int32_t last_tok;
  int32_t final_pos;

  // Phase 4 + Wave-A + [W8-B] + [M9-A3] 4-Branch Sequoia verification tree (main + alt0 + alt1 + alt2!)
  // cur_tree_alt_start bit-pack: st_tree_pack_tas4(tas0, tap0, tas1, tap1, tas2, tap2);
  // rb_alt_start: winning branch ONLY (win_tas | (win_tap << 16)) -> rollback kernels unchanged!
  int32_t tree_spec;
  int32_t max_tree_branches;
  int32_t cur_tree_alt_start;
  int32_t cur_alt_k;
  int32_t cur_alt_parent;
  int32_t cur_alt_toks[4];
  int32_t cur_alt1_k;
  int32_t cur_alt1_parent;
  int32_t cur_alt1_toks[4];
  int32_t cur_alt2_k;
  int32_t cur_alt2_parent;
  int32_t cur_alt2_toks[4];
  int32_t rb_alt_start;
  int32_t rb_alt_cnt;
  int32_t tree_alt_wins;
  int32_t tree_alt1_wins;
  int32_t tree_alt2_wins;

  // Wave-C Idea #3: Strictly Lossless GPU-Native Adaptive K in {3, 7..15} CUDA IF/ELSE state
  int32_t k_big;
  int32_t tree_spec_big;
  int32_t adaptive_k_en;
  int32_t use_small_k;
  int32_t small_k_rounds;
  float   ema_acc;

  // [LANE-C] 2C+2E + [M9-A3]: Online W2 Z-Cal + Multi-Stage Layer-12 & Layer-20 Suffix Compaction stats
  float   z_ratio_ema;
  int32_t zcal_en;
  int32_t l12_compacted_rounds;
  int32_t l12_rows_saved;
  int32_t l20_compacted_rounds;
  int32_t l20_rows_saved;
  int32_t cur_m_eff;

  // [M9-A3] Zero-Bubble Overlapped Speculative Next-Round Draft stats/state (Draft || Target L36..L39+lm_head)
  int32_t ovl_en;
  int32_t ovl_hit;
  int32_t ovl_launched;
  int32_t ovl_hits;
  int32_t ovl_misses;

  // [W7-A] + [M9-A3] On-device GPU ring-buffer + CPU 256K SAM hint suffix extension + S=16 linear verify state
  int32_t gpu_suffix_en;
  int32_t ext_active;
  int32_t ext_n_valid;
  int32_t ext_clear_alt;
  int32_t ext_drafts[16];
  int32_t s16_rounds;
  int32_t sfx_ext_rounds;
  int32_t cpu_sfx_hint_hits;

  // [Wave 11 / H1] On-device K=15 Trust-Burst state (0 overhead when trust_burst_p <= 0!)
  int32_t hd_trust_burst_en;
  int32_t hd_burst_k;
  int32_t hd_burst_rounds;

  // Rolling PLE history [0]=most recent prior token forwarded into target model
  int32_t ple_hist_len;
  int32_t ple_hist[8];

  // [v17 C1] MAP Landing-Point single-hypothesis OVL state (0=full-main, 1=r2_j skip-bonus, 2=alt0 full-accept)
  int32_t ovl_mode;
  int32_t ovl_target_m_acc;
  int32_t ovl_target_tok;
  int32_t ovl_alt_pack;
  int32_t ovl_map_hits;

  // [v17 A1 + B1] Glimmer-Style RoPE-Offset Hop-2 Cascade + Wide Tree S=12/S=16 state
  int32_t hop2_cascade_en;
  int32_t hop2_selfkv_en;
  int32_t hop2_h1_k;
  int32_t hop2_anchor_tok;
  int32_t hop2_rope_pos0;
  int32_t hop2_attn_pos0;
  int32_t hop2_ovl_len;
  int32_t hop2_rounds;
  int32_t wide_tree_s16_en;
  float   hop1_draft_q[16];
  int32_t hop1_r2_tok[16];
  float   hop1_r2_prob[16];
  float   adapt2_s4_ema;  // [v17.3] >0: adapt2 low-EMA S=4 threshold (0=off); keeps ts_mark_ns 8-byte aligned

  // Opt-in on-device %globaltimer phase breakdown (STRATA_DEVLOOP_TIMING=1; 0 overhead when OFF)
  uint64_t ts_mark_ns;
  uint64_t ts_draft_ns;
  uint64_t ts_ple_ns;
  uint64_t ts_verify_ns;
  uint64_t ts_inject_ns;
};
static_assert(offsetof(SpecDevLoopCtl, final_rng_seed) % 8 == 0,
              "SpecDevLoopCtl::final_rng_seed must be 8-byte aligned");
static_assert(offsetof(SpecDevLoopCtl, ts_mark_ns) % 8 == 0,
              "SpecDevLoopCtl::ts_mark_ns must be 8-byte aligned");
static_assert(sizeof(SpecDevLoopCtl) % 8 == 0,
              "SpecDevLoopCtl size must be a multiple of 8 bytes");

// Batched B=2..32 on-device conditional loop control struct (~4 KB @ B=32)
struct BatchSpecDevLoopCtl {
  static constexpr int32_t kMaxB = kDf2MaxBatchB;
  static constexpr int32_t kMaxToksPerSlot = 64;

  int32_t B;
  int32_t draft_k;
  int32_t S;
  int32_t max_rounds;
  int32_t max_context;
  int32_t n_eos;
  int32_t eos[kDevLoopMaxEos];

  int32_t slot_id[kMaxB];
  int32_t cur_tok[kMaxB];
  int32_t pos0[kMaxB];
  int32_t budget[kMaxB];
  int32_t ignore_eos[kMaxB];
  int32_t block_premature_eos[kMaxB];
  int32_t think_mask_flags[kMaxB];
  float   p_min[kMaxB];

  int32_t gen_cnt[kMaxB];
  int32_t cur_k_eff[kMaxB];
  int32_t verify_s[kMaxB];  // [Galaxy G2.2] per-slot verify bucket S for k_galaxy_update_pmin
  int32_t cur_pos0[kMaxB];
  int32_t last_tok[kMaxB];
  int32_t final_pos[kMaxB];
  int32_t eos_guard_saves[kMaxB];
  int32_t ple_hist_len[kMaxB];
  int32_t ple_hist[kMaxB][8];

  int32_t rounds_done;
  int32_t drafts_offered;
  int32_t drafts_accepted;
  // [W8-B] Per-slot on-device GPU suffix extension inside BatchSpecDevLoop (strictly per-slot, 0.0 KL)
  int32_t batch_gpu_suffix_en;
  int32_t sfx_ext_slots;
};

__device__ __forceinline__ bool sdl_is_eos_arr(const int32_t* eos, int32_t n_eos, int32_t t) {
  if (t == 248044 || t == 248046) return true;
  for (int32_t i = 0; i < n_eos && i < kDevLoopMaxEos; ++i) {
    if (eos[i] == t) return true;
  }
  return false;
}

__device__ __forceinline__ bool sdl_is_eos(const SpecDevLoopCtl* c, int32_t t) {
  return sdl_is_eos_arr(c->eos, c->n_eos, t);
}

__global__ __launch_bounds__(32)
void k_sdl_seed(
    SpecDevLoopCtl* __restrict__ ctl,
    int32_t* __restrict__ eng_b_slot_ids,
    int32_t* __restrict__ df2_b_slot_ids,
    int32_t* __restrict__ df2_b_anchor_tok,
    int32_t* __restrict__ df2_b_pos0,
    float*   __restrict__ df2_b_p_min,
    float*   __restrict__ df2_b_z_ratio_ema,
    float*   __restrict__ df2_b_ema_acc,
    SdlCondHandle h_loop,
    const uint8_t* __restrict__ w2_in_shortlist,
    int32_t                     vocab_size,
    int32_t                     dyn_slot_cap,
    int32_t*       __restrict__ d_dyn_ctx_ids,
    int32_t*       __restrict__ d_dyn_ctx_cnt,
    int32_t*       __restrict__ d_dyn_ctx_cursor,
    int32_t*       __restrict__ d_sdl_hist_toks,
    int32_t*       __restrict__ d_sdl_hist_len,
    const GalaxyDynPMinSlot* __restrict__ d_dyn_pmin_slots = nullptr,
    int32_t        dyn_pmin_cap = 0) {
  if (threadIdx.x == 0) {
    eng_b_slot_ids[0]   = ctl->slot_id;
    df2_b_slot_ids[0]   = ctl->slot_id;
    df2_b_anchor_tok[0] = ctl->cur_tok;
    df2_b_pos0[0]       = ctl->pos0;
    if (d_dyn_pmin_slots != nullptr && ctl->slot_id >= 0 && ctl->slot_id < dyn_pmin_cap &&
        d_dyn_pmin_slots[ctl->slot_id].enabled != 0u) {
      df2_b_p_min[0] = d_dyn_pmin_slots[ctl->slot_id].eff_p_min;
    } else {
      df2_b_p_min[0] = ctl->p_min;
    }
    if (df2_b_z_ratio_ema != nullptr) {
      df2_b_z_ratio_ema[0] = (ctl->zcal_en != 0 && ctl->z_ratio_ema >= 1.0f) ? ctl->z_ratio_ema : 1.0f;
    }
    if (df2_b_ema_acc != nullptr) {
      df2_b_ema_acc[0] = (ctl->ema_acc > 0.0f) ? ctl->ema_acc : 4.0f;
    }
    ctl->gen_cnt        = 0;
    ctl->rounds_done    = 0;
    ctl->drafts_offered = 0;
    ctl->drafts_accepted = 0;
    ctl->eos_guard_saves = 0;
    ctl->stop_reason    = 0;
    ctl->last_tok       = ctl->cur_tok;
    ctl->final_pos      = ctl->pos0;
    ctl->cur_tree_alt_start = 0;
    ctl->cur_alt_k      = 0;
    ctl->cur_alt_parent = 0;
    ctl->cur_alt1_k     = 0;
    ctl->cur_alt1_parent = 0;
    ctl->cur_alt2_k     = 0;
    ctl->cur_alt2_parent = 0;
    ctl->rb_alt_start   = 0;
    ctl->rb_alt_cnt     = 0;
    ctl->tree_alt_wins  = 0;
    ctl->tree_alt1_wins = 0;
    ctl->tree_alt2_wins = 0;
    ctl->small_k_rounds = 0;
    ctl->l12_compacted_rounds = 0;
    ctl->l12_rows_saved = 0;
    ctl->l20_compacted_rounds = 0;
    ctl->l20_rows_saved = 0;
    ctl->cur_m_eff      = ctl->S;
    ctl->ovl_hit        = 0;
    ctl->ovl_launched   = 0;
    ctl->ovl_hits       = 0;
    ctl->ovl_misses     = 0;
    ctl->ext_active     = 0;
    ctl->ext_n_valid    = 0;
    ctl->ext_clear_alt  = 0;
    ctl->s16_rounds     = 0;
    ctl->sfx_ext_rounds = 0;
    ctl->cpu_sfx_hint_hits = 0;
    ctl->hd_burst_k     = 0;
    ctl->hd_burst_rounds = 0;
    ctl->ovl_mode       = 0;
    ctl->ovl_target_m_acc = 0;
    ctl->ovl_target_tok = -1;
    ctl->ovl_alt_pack   = 0;
    ctl->ovl_map_hits   = 0;
    ctl->hop2_h1_k      = 0;
    ctl->hop2_anchor_tok = 0;
    ctl->hop2_rope_pos0 = 0;
    ctl->hop2_attn_pos0 = 0;
    ctl->hop2_ovl_len   = 0;
    ctl->hop2_rounds    = 0;
    ctl->ts_mark_ns     = 0ULL;
    ctl->ts_draft_ns    = 0ULL;
    ctl->ts_ple_ns      = 0ULL;
    ctl->ts_verify_ns   = 0ULL;
    ctl->ts_inject_ns   = 0ULL;
    // [W7-A] Ensure initial seed anchor is at ring[(hlen - 1) & kSdlHistMask] (strictly per-slot, zero duplicates!)
    if (d_sdl_hist_toks != nullptr && d_sdl_hist_len != nullptr) {
      const int32_t sid = ctl->slot_id;
      if (sid >= 0 && sid < dyn_slot_cap && ctl->cur_tok >= 0) {
        int32_t* hring = d_sdl_hist_toks + static_cast<size_t>(sid) * kSdlHistCap;
        int32_t hlen = d_sdl_hist_len[sid];
        if (hlen < 0) hlen = 0;
        if (hlen <= ctl->pos0) {
          hring[hlen & kSdlHistMask] = ctl->cur_tok;
          d_sdl_hist_len[sid] = hlen + 1;
        } else if (hlen == ctl->pos0 + 1) {
          hring[(hlen - 1) & kSdlHistMask] = ctl->cur_tok;
        }
      }
    }
    const bool go = (ctl->max_rounds > 0 && ctl->budget > 0 && (ctl->pos0 + ctl->S + 2 < ctl->max_context));
    sdl_set_cond(h_loop, go ? 1u : 0u);
  }
  // [W6-A] Seed initial anchor token into per-slot dynamic conversation shortlist (1 warp, 0 host sync!)
  __syncwarp();
  if (w2_in_shortlist != nullptr && d_dyn_ctx_ids != nullptr &&
      d_dyn_ctx_cnt != nullptr && d_dyn_ctx_cursor != nullptr) {
    const int32_t sid = ctl->slot_id;
    if (sid >= 0 && sid < dyn_slot_cap) {
      df2_dyn_ctx_insert_warp(
          d_dyn_ctx_ids + static_cast<size_t>(sid) * kDf2DynCtxMax,
          d_dyn_ctx_cnt + sid,
          d_dyn_ctx_cursor + sid,
          w2_in_shortlist, vocab_size, ctl->cur_tok, kDf2DynCtxMax);
    }
  }
}

// [M9-A3] Initialize overlapped-draft conditional state before entering WHILE loop (Round 0 always runs draft!)
__global__ __launch_bounds__(32)
void k_sdl_seed_ovl(
    int32_t* __restrict__ d_ovl_active,
    int32_t* __restrict__ d_ovl_n_valid,
    SdlCondHandle h_need_draft) {
  if (threadIdx.x != 0) return;
  if (d_ovl_active != nullptr)  *d_ovl_active = 0;
  if (d_ovl_n_valid != nullptr) *d_ovl_n_valid = 0;
  sdl_set_cond(h_need_draft, 1u);
}

static inline bool devloop_timing_enabled() {
  static const bool en = []() {
    const char* ev = getenv("STRATA_DEVLOOP_TIMING");
    return (ev && atoi(ev) != 0);
  }();
  return en;
}

static inline bool devloop_direct_cap_enabled() {
  static const bool en = []() {
    const char* ev = getenv("STRATA_DEVLOOP_DIRECT_CAP");
    if (ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return en;
}

__device__ __forceinline__ uint64_t sdl_globaltimer_ns() {
#if defined(__CUDA_ARCH__)
  uint64_t t = 0ULL;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
#else
  return 0ULL;
#endif
}

__global__ __launch_bounds__(32)
void k_sdl_ts_mark(SpecDevLoopCtl* __restrict__ ctl, int32_t phase) {
  if (threadIdx.x != 0) return;
  const uint64_t now = sdl_globaltimer_ns();
  if (phase == 0) {
    ctl->ts_mark_ns = now;
  } else if (phase == 1) {
    if (now >= ctl->ts_mark_ns && ctl->ts_mark_ns != 0ULL) ctl->ts_draft_ns += (now - ctl->ts_mark_ns);
    ctl->ts_mark_ns = now;
  } else if (phase == 2) {
    if (now >= ctl->ts_mark_ns && ctl->ts_mark_ns != 0ULL) ctl->ts_ple_ns += (now - ctl->ts_mark_ns);
    ctl->ts_mark_ns = now;
  } else if (phase == 3) {
    if (now >= ctl->ts_mark_ns && ctl->ts_mark_ns != 0ULL) ctl->ts_verify_ns += (now - ctl->ts_mark_ns);
    ctl->ts_mark_ns = now;
  } else if (phase == 4) {
    if (now >= ctl->ts_mark_ns && ctl->ts_mark_ns != 0ULL) ctl->ts_inject_ns += (now - ctl->ts_mark_ns);
    ctl->ts_mark_ns = now;
  }
}

// Wave-C Idea #3: On-device hysteresis K selector (drives CUDA 12.8+/13.0 conditional IF/ELSE inside WHILE!)
//   - Drops K=7 (S=8) -> K=3 (S=4, ~30% fewer MoE expert reads) when ema_acc < 2.20 or rem <= 4
//   - Promotes back K=3 -> K=7 when ema_acc >= 2.75 and rem > 4 (100% strictly lossless!)
__global__ __launch_bounds__(32)
void k_sdl_choose_k(
    SpecDevLoopCtl* __restrict__ ctl,
    SdlCondHandle h_small) {
  if (threadIdx.x != 0) return;
  const int32_t rem = ctl->budget - ctl->gen_cnt;
  int32_t use_s = ctl->use_small_k;
  if (rem <= 4) {
    use_s = 1;
  } else if (use_s == 0 && ctl->ema_acc < 2.20f) {
    use_s = 1;
  } else if (use_s != 0 && ctl->ema_acc >= 2.75f) {
    use_s = 0;
  }
  ctl->use_small_k = use_s;
  if (use_s != 0) {
    ctl->draft_k   = 3;
    ctl->S         = 4;
    ctl->tree_spec = (ctl->tree_spec_big > 0) ? 1 : 0;
  } else {
    ctl->draft_k   = ctl->k_big;
    ctl->S         = ctl->k_big + 1;
    ctl->tree_spec = ctl->tree_spec_big;
  }
  sdl_set_cond(h_small, use_s ? 1u : 0u);
}

// On-device GPU ring-buffer + CPU 256K SAM hint suffix matcher (1 CTA x 256 threads = ~5 us, greedy-only 0.000000 KL).
// Scans the request's own per-slot 4096-token history ring in parallel right after DFlash2 drafting AND merges
// optional asynchronous Grace X925 CPU suffix hints (`d_cpu_hints[slot_id]`) with identical precision & d0 guards:
//   1. Tail Extension (nv >= 2): matches up to 8-token tail ending at draft[nv-1] (ml >= 5, or ml >= 4 in Qwen4 tool/XML context), extending up to 15 drafts (S=16).
//   2. Anchor-Direct (nv <= 3): matches >=5-token suffix (or >=4-token in Qwen4 tool/XML context) ending at anchor with >=6 continuation tokens & d0 guard -> promotes into S=8/S=12/S=16!
//   3. CPU Suffix Hint Merge (Lane A2 hook): consumes `d_cpu_hints[sid]` when anchor/pos0/d0_guard match & (ml >= 4 && n_valid >= 4) or (ml >= 5 && n_valid >= 2)!
__global__ __launch_bounds__(256)
void k_sdl_gpu_suffix_extend(
    SpecDevLoopCtl* __restrict__ ctl,
    const int32_t*  __restrict__ df2_b_anchor_tok,
    const int32_t*  __restrict__ df2_b_drafts_out,
    const int32_t*  __restrict__ df2_b_n_valid,
    const int32_t*  __restrict__ df2_b_alt_k,
    const int32_t*  __restrict__ d_sdl_hist_toks,
    const int32_t*  __restrict__ d_sdl_hist_len,
    int32_t         slot_cap,
    const int32_t*    __restrict__ df2_b_alt1_k = nullptr,
    const int32_t*    __restrict__ df2_b_alt2_k = nullptr,
    SdlCpuSuffixHint* __restrict__ d_cpu_hints = nullptr,
    const int32_t*    __restrict__ df2_b_pos0 = nullptr,
    int32_t                        cpu_hint_en = 0) {
  __shared__ int32_t s_hist[kSdlHistCap];  // 16 KiB linearized chronological history window
  __shared__ int32_t s_drafts[kDf2MaxBlock];
  __shared__ int32_t s_aq[kSdlMaxQ];
  __shared__ int32_t s_tq[kSdlMaxQ];
  __shared__ int32_t s_can_run;
  __shared__ int32_t s_win_len;
  __shared__ int32_t s_base;
  __shared__ int32_t s_nv;
  __shared__ int32_t s_k_big;
  __shared__ int32_t s_cur_ak;
  __shared__ int32_t s_anchor;
  __shared__ int32_t s_aq_len;
  __shared__ int32_t s_tq_len;
  __shared__ int32_t s_tool_ctx;
  __shared__ unsigned long long s_warp_t[8];
  __shared__ unsigned long long s_warp_a[8];

  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    ctl->ext_active    = 0;
    ctl->ext_clear_alt = 0;
    const int32_t sid    = ctl->slot_id;
    const int32_t anchor = df2_b_anchor_tok[0];
    int32_t k_big = ctl->k_big;
    if (k_big < 0) k_big = 0;
    if (k_big >= kDf2MaxBlock) k_big = kDf2MaxBlock - 1;
    int32_t nv = (df2_b_n_valid != nullptr) ? df2_b_n_valid[0] : k_big;
    if (nv < 0) nv = 0;
    if (nv > k_big) nv = k_big;
    int32_t cur_ak = (ctl->tree_spec_big > 0 && df2_b_alt_k != nullptr) ? df2_b_alt_k[0] : 0;
    if (cur_ak < 0) cur_ak = 0;
    if (cur_ak > 3) cur_ak = 3;
    int32_t cur_ak1 = (ctl->tree_spec_big > 0 && cur_ak > 0 && df2_b_alt1_k != nullptr) ? df2_b_alt1_k[0] : 0;
    if (cur_ak1 < 0) cur_ak1 = 0;
    if (cur_ak1 > 3) cur_ak1 = 3;
    int32_t cur_ak2 = (ctl->tree_spec_big > 0 && cur_ak1 > 0 && df2_b_alt2_k != nullptr) ? df2_b_alt2_k[0] : 0;
    if (cur_ak2 < 0) cur_ak2 = 0;
    if (cur_ak2 > 3) cur_ak2 = 3;
    cur_ak += cur_ak1 + cur_ak2;

    // Always copy base DFlash2 drafts (at least 1 when k_big >= 1) so ext_drafts is always valid
    const int32_t copy_n = (nv > 0) ? nv : ((k_big >= 1) ? 1 : 0);
    for (int32_t j = 0; j < copy_n; ++j) {
      const int32_t dt = df2_b_drafts_out[j];
      ctl->ext_drafts[j] = dt;
      s_drafts[j] = dt;
    }
    ctl->ext_n_valid = nv;

    int32_t hlen = 0;
    if (ctl->gpu_suffix_en != 0 && ctl->is_sampled == 0 &&
        d_sdl_hist_toks != nullptr && d_sdl_hist_len != nullptr &&
        sid >= 0 && sid < slot_cap) {
      hlen = d_sdl_hist_len[sid];
    }
    if (hlen < 0) hlen = 0;
    const int32_t win_len = (hlen > kSdlHistCap) ? kSdlHistCap : hlen;
    s_can_run = (win_len >= 8) ? 1 : 0;
    s_win_len = win_len;
    s_base    = hlen - win_len;
    s_nv       = nv;
    s_k_big    = k_big;
    s_cur_ak   = cur_ak;
    s_anchor   = anchor;
    s_tool_ctx = 0;
  }
  __syncthreads();

  const int32_t sid     = ctl->slot_id;
  const int32_t nv      = s_nv;
  const int32_t k_big   = s_k_big;
  const int32_t s16_min_reach = (k_big >= 11) ? ((k_big < kSdlMaxExtK) ? (k_big + 1) : kSdlMaxExtK) : 11;
  const int32_t d0_guard = (nv > 0) ? s_drafts[0] : -1;

  if (s_can_run != 0) {
    const int32_t win_len = s_win_len;
    const int32_t base    = s_base;
    const int32_t* ring   = d_sdl_hist_toks + static_cast<size_t>(sid) * kSdlHistCap;
    for (int32_t i = tid; i < win_len; i += 256) {
      s_hist[i] = ring[(base + i) & kSdlHistMask];
    }
    __syncthreads();

    if (tid == 0) {
      if (s_hist[win_len - 1] != s_anchor) {
        s_can_run = 0;
      } else {
        const int32_t aq_len = (win_len < kSdlMaxQ) ? win_len : kSdlMaxQ;
        s_aq_len = aq_len;
        for (int32_t j = 0; j < aq_len; ++j) {
          s_aq[j] = s_hist[win_len - aq_len + j];
        }
        // [v17] Detect Qwen4 tool/XML context (`<tool_call>`=248058 / `</tool_call>`=248059 in s_aq,
        // or inside an unclosed `<tool_call>` block within the last 64 tokens of s_hist).
        // Strictly 0 on natural prose/math/code/thinking -> zero false positives on prose!
        int32_t tool_ctx = 0;
        for (int32_t j = 0; j < aq_len; ++j) {
          if (s_aq[j] == 248058 || s_aq[j] == 248059) {
            tool_ctx = 1;
            break;
          }
        }
        if (tool_ctx == 0) {
          const int32_t lo_tc = (win_len > 64) ? (win_len - 64) : 0;
          for (int32_t j = win_len - 1; j >= lo_tc; --j) {
            const int32_t tj = s_hist[j];
            if (tj == 248058) {
              tool_ctx = 1;
              break;
            }
            if (tj == 248059 || tj == 248046 || tj == 248045 || tj == 248068 || tj == 248069) {
              break;
            }
          }
        }
        s_tool_ctx = tool_ctx;
        if (nv >= 1 && nv < kSdlMaxExtK) {
          const int32_t tot_q = win_len + nv;
          const int32_t tq_len = (tot_q < kSdlMaxQ) ? tot_q : kSdlMaxQ;
          s_tq_len = tq_len;
          const int32_t n_from_hist = (tq_len > nv) ? (tq_len - nv) : 0;
          for (int32_t j = 0; j < n_from_hist; ++j) {
            s_tq[j] = s_hist[win_len - n_from_hist + j];
          }
          const int32_t d_off = nv - (tq_len - n_from_hist);
          for (int32_t j = 0; j < tq_len - n_from_hist; ++j) {
            s_tq[n_from_hist + j] = s_drafts[d_off + j];
          }
        } else {
          s_tq_len = 0;
        }
      }
    }
    __syncthreads();

    if (s_can_run != 0) {
      const int32_t aq_len        = s_aq_len;
      const int32_t tq_len        = s_tq_len;
      const int32_t aq_last       = s_aq[aq_len - 1];
      const int32_t tq_last       = (tq_len > 0) ? s_tq[tq_len - 1] : -1;
      const int32_t tool_ctx      = s_tool_ctx;
      const int32_t tail_min_ml   = (tool_ctx != 0) ? 4 : 5;
      const int32_t anchor_min_ml = (tool_ctx != 0) ? 4 : 5;
      const int32_t anchor_min_av = 6;
      // Precision-gated structural suffix matching: require >=5-token verbatim match so
      // natural prose/conv/code boilerplate (3-4 tok) NEVER triggers false-positive S=8/S=16 promotions;
      // unlock >=4-token matches inside Qwen4 `<tool_call>`/`</tool_call>` XML context, and allow Mode-2
      // anchor-direct matches with >=6 continuation tokens + d0_guard into S=8/S=12/S=16!
      const bool do_tail     = (nv >= 2 && nv < kSdlMaxExtK && tq_len >= tail_min_ml);
      const bool do_anchor   = (nv <= 3 && aq_len >= anchor_min_ml);

      unsigned long long best_t_sc = 0ULL;
      unsigned long long best_a_sc = 0ULL;
      const int32_t scan_lim = win_len - 1;  // strictly < win_len - 1 => avail >= 1, never self-matches anchor!
      for (int32_t e = tid; e < scan_lim; e += 256) {
        const int32_t tok_e = s_hist[e];
        const int32_t avail = scan_lim - e;

        // Mode 1: Tail Extension (extends right past DFlash2's nv-token chain up to 15 drafts!)
        if (do_tail && tok_e == tq_last) {
          int32_t ml = 1;
          const int32_t ml_lim = (tq_len < (e + 1)) ? tq_len : (e + 1);
          while (ml < ml_lim && s_hist[e - ml] == s_tq[tq_len - 1 - ml]) {
            ++ml;
          }
          if (ml >= tail_min_ml) {
            const int32_t reach = nv + avail;
            // Only jump to S=16 when total chain reaches >=s16_min_reach drafts;
            // otherwise fill strictly within the current bucket (<=3, <=7, or <=k_big) with zero bucket bump!
            const int32_t cap_new_nv = (reach >= s16_min_reach)
                                           ? kSdlMaxExtK
                                           : ((nv <= 3) ? 3 : ((nv <= 7) ? 7 : k_big));
            const int32_t max_add = cap_new_nv - nv;
            const int32_t add = (avail < max_add) ? avail : max_add;
            if (add > 0) {
              const unsigned long long sc =
                  (static_cast<unsigned long long>(ml) << 24) |
                  (static_cast<unsigned long long>(add) << 16) |
                  static_cast<unsigned long long>(e);
              if (sc > best_t_sc) best_t_sc = sc;
            }
          }
        }

        // Mode 2: Anchor-Direct High-Confidence Suffix (rescues early DFlash2 cutoff nv <= 3 with
        // >=5-tok match (or >=4-tok in tool/XML context), >=6 cont, and d0_guard -> S=8/S=12/S=16!)
        if (do_anchor && avail >= anchor_min_av && tok_e == aq_last) {
          int32_t aml = 1;
          const int32_t aml_lim = (aq_len < (e + 1)) ? aq_len : (e + 1);
          while (aml < aml_lim && s_hist[e - aml] == s_aq[aq_len - 1 - aml]) {
            ++aml;
          }
          if (aml >= anchor_min_ml) {
            const int32_t a_new_nv = (avail < kSdlMaxExtK) ? avail : kSdlMaxExtK;
            // Counter/varying-field guard: when nv > 0, require first continuation token to agree with DFlash2's d[0]!
            if (a_new_nv >= anchor_min_av && a_new_nv > nv && (nv == 0 || s_hist[e + 1] == d0_guard)) {
              const unsigned long long asc =
                  (static_cast<unsigned long long>(aml) << 24) |
                  (static_cast<unsigned long long>(a_new_nv) << 16) |
                  static_cast<unsigned long long>(e);
              if (asc > best_a_sc) best_a_sc = asc;
            }
          }
        }
      }

      // Deterministic 256-thread max reduction (8 warps -> thread 0)
      for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long ot = __shfl_down_sync(0xFFFFFFFFu, best_t_sc, off);
        const unsigned long long oa = __shfl_down_sync(0xFFFFFFFFu, best_a_sc, off);
        if (ot > best_t_sc) best_t_sc = ot;
        if (oa > best_a_sc) best_a_sc = oa;
      }
      const int wid = tid >> 5;
      const int lane = tid & 31;
      if (lane == 0) {
        s_warp_t[wid] = best_t_sc;
        s_warp_a[wid] = best_a_sc;
      }
      __syncthreads();
    }
  }

  if (tid == 0) {
    unsigned long long g_t = 0ULL;
    unsigned long long g_a = 0ULL;
    if (s_can_run != 0) {
      for (int w = 0; w < 8; ++w) {
        if (s_warp_t[w] > g_t) g_t = s_warp_t[w];
        if (s_warp_a[w] > g_a) g_a = s_warp_a[w];
      }
    }

    const int32_t cur_ak = s_cur_ak;
    bool t_valid = (g_t != 0ULL);
    const int32_t t_e   = static_cast<int32_t>(g_t & 0xFFFFULL);
    const int32_t t_add = static_cast<int32_t>((g_t >> 16) & 0xFFULL);
    const int32_t t_ml  = static_cast<int32_t>((g_t >> 24) & 0xFFULL);
    const int32_t t_new_nv = t_valid ? (nv + t_add) : nv;
    if (t_valid && t_ml == 3 && cur_ak > 0 && t_new_nv <= nv + cur_ak) {
      t_valid = false;
    }

    const bool a_valid = (g_a != 0ULL);
    const int32_t a_e      = static_cast<int32_t>(g_a & 0xFFFFULL);
    const int32_t a_ml     = static_cast<int32_t>((g_a >> 24) & 0xFFULL);
    const int32_t a_new_nv = a_valid ? static_cast<int32_t>((g_a >> 16) & 0xFFULL) : nv;

    const bool gpu_take_t = (t_valid && (!a_valid || t_new_nv >= a_new_nv));
    const bool gpu_valid  = (gpu_take_t || a_valid);
    const int32_t gpu_nv  = gpu_take_t ? t_new_nv : (a_valid ? a_new_nv : nv);
    const int32_t gpu_ml  = gpu_take_t ? t_ml     : (a_valid ? a_ml     : 0);

    // [M9-A3 + v17] Lane A2 CPU 256K Grace SAM / full-prompt hint merge (greedy-only 0.000000 KL,
    // precision- & d0-guarded, auto-consumed on use; accepts match_len >= 4 with n_valid >= 4,
    // promoting into S=8 / S=12 / S=16 whenever n_valid > nv!)
    bool cpu_valid = false;
    int32_t cpu_nv = 0;
    int32_t cpu_ml = 0;
    SdlCpuSuffixHint* ch =
        (cpu_hint_en != 0 && ctl->is_sampled == 0 && d_cpu_hints != nullptr &&
         sid >= 0 && sid < kSdlMaxHintSlots)
            ? (d_cpu_hints + sid)
            : nullptr;
    if (ch != nullptr && ch->n_valid > 0) {
      int32_t h_nv = ch->n_valid;
      if (h_nv > kSdlMaxExtK) h_nv = kSdlMaxExtK;
      const int32_t cur_p0 = (df2_b_pos0 != nullptr) ? df2_b_pos0[0] : ctl->final_pos;
      const bool anc_ok = (ch->anchor_tok < 0 || ch->anchor_tok == s_anchor);
      const bool pos_ok = (ch->expected_pos0 < 0 || ch->expected_pos0 == cur_p0);
      const bool d0_ok  = (nv == 0 || ch->ids[0] == d0_guard);
      const bool ml_nv_ok =
          (ch->match_len >= 4 && h_nv >= 4 && h_nv > nv) ||
          (ch->match_len >= 5 && h_nv >= 2 && h_nv > nv);
      if (anc_ok && pos_ok && d0_ok && ml_nv_ok) {
        cpu_valid = true;
        cpu_nv = h_nv;
        cpu_ml = ch->match_len;
      } else if ((ch->expected_pos0 >= 0 && cur_p0 > ch->expected_pos0) ||
                 (ch->anchor_tok < 0 && ch->expected_pos0 < 0)) {
        // Retire stale or wildcard one-shot hint so subsequent rounds in a multi-round burst never replay it!
        ch->n_valid = 0;
      }
    }

    if (cpu_valid && (!gpu_valid || cpu_nv > gpu_nv || (cpu_nv == gpu_nv && cpu_ml > gpu_ml))) {
      for (int32_t j = 0; j < cpu_nv; ++j) {
        ctl->ext_drafts[j] = ch->ids[j];
      }
      ch->n_valid            = 0;  // auto-consume so Round 1+ never replays Round-0 hint!
      ctl->ext_n_valid       = cpu_nv;
      ctl->ext_active        = 1;
      ctl->ext_clear_alt     = 1;
      ctl->sfx_ext_rounds   += 1;
      ctl->cpu_sfx_hint_hits += 1;
    } else if (gpu_take_t) {
      for (int32_t j = 0; j < t_add; ++j) {
        ctl->ext_drafts[nv + j] = s_hist[t_e + 1 + j];
      }
      ctl->ext_n_valid = t_new_nv;
      ctl->ext_active  = 1;
      const int32_t lin_no_tree = (k_big > 7) ? (k_big - 1) : 6;
      ctl->ext_clear_alt =
          (t_new_nv >= lin_no_tree || t_new_nv > nv + cur_ak ||
           (t_new_nv <= 3 && (1 + t_new_nv + cur_ak) > 4) ||
           (t_new_nv <= 7 && (1 + t_new_nv + cur_ak) > 8) ||
           (t_new_nv <= k_big && (1 + t_new_nv + cur_ak) > (k_big + 1)))
              ? 1
              : 0;
      ctl->sfx_ext_rounds += 1;
    } else if (a_valid) {
      for (int32_t j = 0; j < a_new_nv; ++j) {
        ctl->ext_drafts[j] = s_hist[a_e + 1 + j];
      }
      ctl->ext_n_valid   = a_new_nv;
      ctl->ext_active    = 1;
      ctl->ext_clear_alt = 1;
      ctl->sfx_ext_rounds += 1;
    }
  }
}

// [Wave 13-A] Dynamic-slot_id CUDA-Graph wrapper of `k_sampled_gpu_suffix_extend<SdlCpuSuffixHint>` (0.0 KL!).
// Reads `ctl->slot_id` dynamically at launch so a single cached WHILE graph safely serves all slots 0..63
// with ZERO cross-slot leakage, strict F_{-1}/F_{nv-1} filtration measurability, ml >= min_ml_in (default 6),
// untouched base DFlash2 q on [0..dirac_start), and coalesced 256-thread Dirac q fill on [dirac_start..ext_nv)!
__global__ __launch_bounds__(256)
void k_sdl_sampled_gpu_suffix_extend(
    SpecDevLoopCtl*   __restrict__ ctl,
    int32_t                        min_ml_in,
    const int32_t*    __restrict__ df2_b_anchor_tok,
    const int32_t*    __restrict__ df2_b_drafts_out,
    const int32_t*    __restrict__ df2_b_n_valid,
    const int32_t*    __restrict__ df2_b_alt_k,
    const int32_t*    __restrict__ d_sdl_hist_toks,
    const int32_t*    __restrict__ d_sdl_hist_len,
    int32_t                        slot_cap,
    const int32_t*    __restrict__ df2_b_alt1_k,
    const int32_t*    __restrict__ df2_b_alt2_k,
    SdlCpuSuffixHint* __restrict__ d_cpu_hints,
    const int32_t*    __restrict__ df2_b_pos0,
    int32_t                        cpu_hint_en,
    float*            __restrict__ df2_b_draft_q,
    int32_t*          __restrict__ df2_b_q_ids,
    float*            __restrict__ df2_b_q_probs,
    int32_t                        s16_min_ml_in = kSstSampledDefaultS16MinMl,
    int32_t                        allow_full_tree = 1) {
  __shared__ int32_t s_hist[kSstHistCap];
  __shared__ int32_t s_drafts[kSstMaxBlock];
  __shared__ int32_t s_ext_toks[kSstMaxBlock];
  __shared__ int32_t s_aq[kSstMaxQ];
  __shared__ int32_t s_tq[kSstMaxQ];
  __shared__ int32_t s_can_run;
  __shared__ int32_t s_win_len;
  __shared__ int32_t s_base;
  __shared__ int32_t s_nv;
  __shared__ int32_t s_k_big;
  __shared__ int32_t s_cur_ak;
  __shared__ int32_t s_anchor;
  __shared__ int32_t s_aq_len;
  __shared__ int32_t s_tq_len;
  __shared__ int32_t s_min_ml;
  __shared__ int32_t s_s16_min_ml;
  __shared__ int32_t s_ext_active;
  __shared__ int32_t s_dirac_start;
  __shared__ int32_t s_ext_nv;
  __shared__ unsigned long long s_warp_t[8];
  __shared__ unsigned long long s_warp_a[8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid == 0) {
    ctl->ext_active    = 0;
    ctl->ext_clear_alt = 0;
    s_ext_active       = 0;
    s_dirac_start      = 0;
    s_ext_nv           = 0;

    const int32_t sid    = ctl->slot_id;
    const int32_t anchor = (df2_b_anchor_tok != nullptr) ? df2_b_anchor_tok[0] : -1;
    int32_t k_big = ctl->k_big;
    if (k_big < 0) k_big = 0;
    if (k_big >= kSstMaxBlock) k_big = kSstMaxBlock - 1;
    int32_t nv = (df2_b_n_valid != nullptr) ? df2_b_n_valid[0] : k_big;
    if (nv < 0) nv = 0;
    if (nv > k_big) nv = k_big;

    int32_t cur_ak = (ctl->tree_spec_big > 0 && df2_b_alt_k != nullptr) ? df2_b_alt_k[0] : 0;
    if (cur_ak < 0) cur_ak = 0;
    if (cur_ak > 3) cur_ak = 3;
    int32_t cur_ak1 = (ctl->tree_spec_big > 0 && cur_ak > 0 && df2_b_alt1_k != nullptr) ? df2_b_alt1_k[0] : 0;
    if (cur_ak1 < 0) cur_ak1 = 0;
    if (cur_ak1 > 3) cur_ak1 = 3;
    int32_t cur_ak2 = (ctl->tree_spec_big > 0 && cur_ak1 > 0 && df2_b_alt2_k != nullptr) ? df2_b_alt2_k[0] : 0;
    if (cur_ak2 < 0) cur_ak2 = 0;
    if (cur_ak2 > 3) cur_ak2 = 3;
    cur_ak += cur_ak1 + cur_ak2;

    const int32_t copy_n = (nv > 0) ? nv : ((k_big >= 1) ? 1 : 0);
    for (int32_t j = 0; j < copy_n; ++j) {
      const int32_t dt = (df2_b_drafts_out != nullptr) ? df2_b_drafts_out[j] : 0;
      ctl->ext_drafts[j] = dt;
      s_drafts[j]        = dt;
      s_ext_toks[j]      = dt;
    }
    ctl->ext_n_valid = nv;

    int32_t min_ml = min_ml_in;
    if (min_ml < 4) min_ml = 4;
    if (min_ml > kSstMaxQ) min_ml = kSstMaxQ;
    int32_t s16_min_ml = (s16_min_ml_in > 0) ? s16_min_ml_in : kSstSampledDefaultS16MinMl;
    if (s16_min_ml < min_ml) s16_min_ml = min_ml;
    if (s16_min_ml > kSstMaxQ) s16_min_ml = kSstMaxQ;

    int32_t hlen = 0;
    if (ctl->gpu_suffix_en != 0 && d_sdl_hist_toks != nullptr && d_sdl_hist_len != nullptr &&
        sid >= 0 && sid < slot_cap) {
      hlen = d_sdl_hist_len[sid];
    }
    if (hlen < 0) hlen = 0;
    const int32_t win_len = (hlen > kSstHistCap) ? kSstHistCap : hlen;
    s_can_run = (win_len >= min_ml + 2) ? 1 : 0;
    s_win_len = win_len;
    s_base    = hlen - win_len;
    s_nv      = nv;
    s_k_big   = k_big;
    s_cur_ak  = cur_ak;
    s_anchor  = anchor;
    s_min_ml  = min_ml;
    s_s16_min_ml = s16_min_ml;
  }
  __syncthreads();

  const int32_t sid        = ctl->slot_id;
  const int32_t nv         = s_nv;
  const int32_t k_big      = s_k_big;
  const int32_t min_ml     = s_min_ml;
  const int32_t s16_min_ml = s_s16_min_ml;
  const int32_t anchor_base_ml =
      (min_ml + kSstSampledAnchorMlMargin <= kSstMaxQ)
          ? (min_ml + kSstSampledAnchorMlMargin)
          : kSstMaxQ;
  const int32_t anchor_min_ml = (s16_min_ml > anchor_base_ml) ? s16_min_ml : anchor_base_ml;
  const int32_t s16_min_reach = (k_big >= 12) ? (k_big + 1) : 12;
  const int32_t s8_cap        = (k_big >= 7) ? 7 : k_big;

  if (s_can_run != 0) {
    const int32_t win_len = s_win_len;
    const int32_t base    = s_base;
    const int32_t* ring   = d_sdl_hist_toks + static_cast<size_t>(sid) * kSstHistCap;
    for (int32_t i = tid; i < win_len; i += 256) {
      s_hist[i] = ring[(base + i) & kSstHistMask];
    }
    __syncthreads();

    if (tid == 0) {
      if (s_hist[win_len - 1] != s_anchor) {
        s_can_run = 0;
      } else {
        const int32_t aq_len = (win_len < kSstMaxQ) ? win_len : kSstMaxQ;
        s_aq_len = aq_len;
        for (int32_t j = 0; j < aq_len; ++j) {
          s_aq[j] = s_hist[win_len - aq_len + j];
        }
        if (nv >= 1 && nv < kSstMaxExtK) {
          const int32_t tot_q  = win_len + nv;
          const int32_t tq_len = (tot_q < kSstMaxQ) ? tot_q : kSstMaxQ;
          s_tq_len = tq_len;
          const int32_t n_from_hist = (tq_len > nv) ? (tq_len - nv) : 0;
          for (int32_t j = 0; j < n_from_hist; ++j) {
            s_tq[j] = s_hist[win_len - n_from_hist + j];
          }
          const int32_t d_off = nv - (tq_len - n_from_hist);
          for (int32_t j = 0; j < tq_len - n_from_hist; ++j) {
            s_tq[n_from_hist + j] = s_drafts[d_off + j];
          }
        } else {
          s_tq_len = 0;
        }
      }
    }
    __syncthreads();

    if (s_can_run != 0) {
      const int32_t aq_len  = s_aq_len;
      const int32_t tq_len  = s_tq_len;
      const int32_t aq_last = s_aq[aq_len - 1];
      const int32_t tq_last = (tq_len > 0) ? s_tq[tq_len - 1] : -1;

      const bool do_tail    = (nv >= 2 && nv < kSstMaxExtK && tq_len >= min_ml);
      const int32_t req_aml = (nv == 0) ? min_ml : anchor_min_ml;
      const bool do_anchor  = (aq_len >= req_aml);

      unsigned long long best_t_sc = 0ULL;
      unsigned long long best_a_sc = 0ULL;
      const int32_t scan_lim = win_len - 1;
      for (int32_t e = tid; e < scan_lim; e += 256) {
        const int32_t tok_e = s_hist[e];
        const int32_t avail = scan_lim - e;

        if (do_tail && tok_e == tq_last) {
          int32_t ml = 1;
          const int32_t ml_lim = (tq_len < (e + 1)) ? tq_len : (e + 1);
          while (ml < ml_lim && s_hist[e - ml] == s_tq[tq_len - 1 - ml]) {
            ++ml;
          }
          if (ml >= min_ml) {
            const int32_t reach = nv + avail;
            const bool can_promote_s16 = (ml >= s16_min_ml && reach >= s16_min_reach);
            const int32_t cap_new_nv =
                can_promote_s16
                    ? kSstMaxExtK
                    : ((nv <= 3)
                           ? ((reach >= 6 && s8_cap >= 6) ? s8_cap : 3)
                           : ((nv <= 7) ? s8_cap : k_big));
            const int32_t max_add = cap_new_nv - nv;
            const int32_t add = (avail < max_add) ? avail : max_add;
            if (add > 0) {
              const unsigned long long sc =
                  (static_cast<unsigned long long>(ml) << 24) |
                  (static_cast<unsigned long long>(add) << 16) |
                  static_cast<unsigned long long>(e);
              if (sc > best_t_sc) best_t_sc = sc;
            }
          }
        }

        if (do_anchor && tok_e == aq_last) {
          const int32_t min_anc_avail = (nv == 0) ? 4 : s16_min_reach;
          if (avail >= min_anc_avail) {
            int32_t aml = 1;
            const int32_t aml_lim = (aq_len < (e + 1)) ? aq_len : (e + 1);
            while (aml < aml_lim && s_hist[e - aml] == s_aq[aq_len - 1 - aml]) {
              ++aml;
            }
            if (aml >= req_aml) {
              const bool anc_can_s16 = (aml >= s16_min_ml && avail >= s16_min_reach);
              if (anc_can_s16) {
                const int32_t a_new_nv = (avail < kSstMaxExtK) ? avail : kSstMaxExtK;
                const unsigned long long asc =
                    (static_cast<unsigned long long>(aml) << 24) |
                    (static_cast<unsigned long long>(a_new_nv) << 16) |
                    static_cast<unsigned long long>(e);
                if (asc > best_a_sc) best_a_sc = asc;
              } else if (nv == 0) {
                const int32_t a_new_nv = (avail < s8_cap) ? avail : s8_cap;
                if (a_new_nv >= 4) {
                  const unsigned long long asc =
                      (static_cast<unsigned long long>(aml) << 24) |
                      (static_cast<unsigned long long>(a_new_nv) << 16) |
                      static_cast<unsigned long long>(e);
                  if (asc > best_a_sc) best_a_sc = asc;
                }
              }
            }
          }
        }
      }

      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long ot = __shfl_down_sync(0xFFFFFFFFu, best_t_sc, off);
        const unsigned long long oa = __shfl_down_sync(0xFFFFFFFFu, best_a_sc, off);
        if (ot > best_t_sc) best_t_sc = ot;
        if (oa > best_a_sc) best_a_sc = oa;
      }
      const int wid  = tid >> 5;
      const int lane = tid & 31;
      if (lane == 0) {
        s_warp_t[wid] = best_t_sc;
        s_warp_a[wid] = best_a_sc;
      }
      __syncthreads();
    }
  }

  if (tid == 0) {
    unsigned long long g_t = 0ULL;
    unsigned long long g_a = 0ULL;
    if (s_can_run != 0) {
      for (int w = 0; w < 8; ++w) {
        if (s_warp_t[w] > g_t) g_t = s_warp_t[w];
        if (s_warp_a[w] > g_a) g_a = s_warp_a[w];
      }
    }

    SdlCpuSuffixHint* ch =
        (cpu_hint_en != 0 && ctl->gpu_suffix_en != 0 && d_cpu_hints != nullptr &&
         sid >= 0 && sid < kSstMaxHintSlots)
            ? (d_cpu_hints + sid)
            : nullptr;
    bool cpu_f_minus1_valid = false;
    bool cpu_tail_valid     = false;
    int32_t cpu_nv = 0;
    int32_t cpu_ml = 0;
    if (ch != nullptr && ch->n_valid > 0) {
      int32_t h_nv = ch->n_valid;
      if (h_nv > kSstMaxExtK) h_nv = kSstMaxExtK;
      const int32_t cur_p0 = (df2_b_pos0 != nullptr) ? df2_b_pos0[0] : ctl->final_pos;
      const bool anc_ok = (ch->anchor_tok < 0 || ch->anchor_tok == s_anchor);
      const bool pos_ok = (ch->expected_pos0 < 0 || cur_p0 < 0 || ch->expected_pos0 == cur_p0);
      if (anc_ok && pos_ok && h_nv >= s16_min_reach &&
          ch->match_len >= anchor_min_ml) {
        cpu_f_minus1_valid = true;
        cpu_nv = h_nv;
        cpu_ml = ch->match_len;
      } else if (anc_ok && pos_ok && nv == 0 && h_nv >= 4 && ch->match_len >= min_ml) {
        cpu_f_minus1_valid = true;
        cpu_nv = (h_nv < s8_cap) ? h_nv : s8_cap;
        cpu_ml = ch->match_len;
      } else if (anc_ok && pos_ok && nv >= 1 && ch->match_len >= min_ml) {
        const bool cpu_can_s16 = (ch->match_len >= s16_min_ml && h_nv >= s16_min_reach);
        const int32_t cpu_cap =
            cpu_can_s16
                ? kSstMaxExtK
                : ((nv <= 3)
                       ? ((h_nv >= 6 && s8_cap >= 6) ? s8_cap : 3)
                       : ((nv <= 7) ? s8_cap : k_big));
        const int32_t eff_h_nv = (h_nv < cpu_cap) ? h_nv : cpu_cap;
        if (eff_h_nv > nv) {
          bool pfx_match = true;
          for (int32_t j = 0; j < nv; ++j) {
            if (ch->ids[j] != s_drafts[j]) { pfx_match = false; break; }
          }
          if (pfx_match) {
            cpu_tail_valid = true;
            cpu_nv = eff_h_nv;
            cpu_ml = ch->match_len;
          }
        }
      } else if ((ch->expected_pos0 >= 0 && cur_p0 >= 0 && cur_p0 > ch->expected_pos0) ||
                 (ch->anchor_tok < 0 && ch->expected_pos0 < 0)) {
        ch->n_valid = 0;
      }
    }

    const bool a_valid     = (g_a != 0ULL);
    const int32_t a_e      = static_cast<int32_t>(g_a & 0xFFFFULL);
    const int32_t a_new_nv = a_valid ? static_cast<int32_t>((g_a >> 16) & 0xFFULL) : 0;
    const int32_t a_ml     = a_valid ? static_cast<int32_t>((g_a >> 24) & 0xFFULL) : 0;

    if (cpu_f_minus1_valid && (!a_valid || cpu_nv > a_new_nv || (cpu_nv == a_new_nv && cpu_ml >= a_ml))) {
      for (int32_t j = 0; j < cpu_nv; ++j) {
        const int32_t tok = ch->ids[j];
        ctl->ext_drafts[j] = tok;
        s_ext_toks[j]      = tok;
      }
      ch->n_valid            = 0;
      ctl->ext_n_valid       = cpu_nv;
      ctl->ext_active        = 1;
      ctl->ext_clear_alt     = 1;
      s_ext_active           = 1;
      s_dirac_start          = 0;
      s_ext_nv               = cpu_nv;
      ctl->sfx_ext_rounds   += 1;
      ctl->cpu_sfx_hint_hits += 1;
    } else if (a_valid) {
      for (int32_t j = 0; j < a_new_nv; ++j) {
        const int32_t tok = s_hist[a_e + 1 + j];
        ctl->ext_drafts[j] = tok;
        s_ext_toks[j]      = tok;
      }
      ctl->ext_n_valid    = a_new_nv;
      ctl->ext_active     = 1;
      ctl->ext_clear_alt  = 1;
      s_ext_active        = 1;
      s_dirac_start       = 0;
      s_ext_nv            = a_new_nv;
      ctl->sfx_ext_rounds += 1;
    } else {
      const bool t_valid     = (g_t != 0ULL);
      const int32_t t_e      = static_cast<int32_t>(g_t & 0xFFFFULL);
      const int32_t t_add    = t_valid ? static_cast<int32_t>((g_t >> 16) & 0xFFULL) : 0;
      const int32_t t_ml     = t_valid ? static_cast<int32_t>((g_t >> 24) & 0xFFULL) : 0;
      const int32_t t_new_nv = t_valid ? (nv + t_add) : nv;
      const int32_t cur_ak   = s_cur_ak;
      const int32_t lin_no_tree = (allow_full_tree != 0) ? (k_big + 1) : ((k_big > 7) ? (k_big - 1) : 6);

      if (cpu_tail_valid && (!t_valid || cpu_nv > t_new_nv || (cpu_nv == t_new_nv && cpu_ml >= t_ml))) {
        for (int32_t j = nv; j < cpu_nv; ++j) {
          const int32_t tok = ch->ids[j];
          ctl->ext_drafts[j] = tok;
          s_ext_toks[j]      = tok;
        }
        ch->n_valid            = 0;
        ctl->ext_n_valid       = cpu_nv;
        ctl->ext_active        = 1;
        ctl->ext_clear_alt     = 1;
        s_ext_active           = 1;
        s_dirac_start          = nv;
        s_ext_nv               = cpu_nv;
        ctl->sfx_ext_rounds   += 1;
        ctl->cpu_sfx_hint_hits += 1;
      } else if (t_valid && t_add > 0) {
        for (int32_t j = 0; j < t_add; ++j) {
          const int32_t tok = s_hist[t_e + 1 + j];
          ctl->ext_drafts[nv + j] = tok;
          s_ext_toks[nv + j]      = tok;
        }
        ctl->ext_n_valid = t_new_nv;
        ctl->ext_active  = 1;
        ctl->ext_clear_alt =
            (t_new_nv >= lin_no_tree || t_new_nv > nv + cur_ak ||
             (t_new_nv <= 3 && (1 + t_new_nv + cur_ak) > 4) ||
             (t_new_nv <= 7 && (1 + t_new_nv + cur_ak) > 8) ||
             (t_new_nv <= k_big && (1 + t_new_nv + cur_ak) > (k_big + 1)))
                ? 1
                : 0;
        s_ext_active  = 1;
        s_dirac_start = nv;
        s_ext_nv      = t_new_nv;
        ctl->sfx_ext_rounds += 1;
      }
    }
  }
  __syncthreads();

  // Coalesced 256-thread Dirac q fill strictly on [s_dirac_start, s_ext_nv); preserves base DFlash2 q on [0, s_dirac_start)!
  if (s_ext_active != 0 && df2_b_draft_q != nullptr &&
      df2_b_q_ids != nullptr && df2_b_q_probs != nullptr) {
    const int32_t d_start = s_dirac_start;
    const int32_t d_end   = s_ext_nv;
    const int32_t n_rows  = d_end - d_start;
    if (n_rows > 0) {
      const int32_t total = n_rows * kSstMaxQSupport;
      for (int32_t idx = tid; idx < total; idx += 256) {
        const int32_t rel_r = idx >> 6;  // kSstMaxQSupport == 64
        const int32_t c     = idx & 63;
        const int32_t row   = d_start + rel_r;
        const int32_t tok   = s_ext_toks[row];
        if (c == 0) {
          df2_b_draft_q[row] = 1.0f;
          df2_b_q_ids[static_cast<size_t>(row) * kSstMaxQSupport]   = tok;
          df2_b_q_probs[static_cast<size_t>(row) * kSstMaxQSupport] = 1.0f;
        } else {
          df2_b_q_ids[static_cast<size_t>(row) * kSstMaxQSupport + c]   = -1;
          df2_b_q_probs[static_cast<size_t>(row) * kSstMaxQSupport + c] = 0.0f;
        }
      }
    }
  }
}

// [Wave 11 / H1] + [Wave 13-A] On-device K=15 Trust-Burst conditional gate + 2-pass chained draft helpers (0 host sync!)
__global__ __launch_bounds__(32)
void k_sdl_eval_trust_burst_cond(
    SpecDevLoopCtl* __restrict__ ctl,
    const float*    __restrict__ df2_b_draft_q,
    const int32_t*  __restrict__ df2_b_n_valid,
    int32_t                      base_k,
    int32_t                      gpu_sfx_ran,
    strata::hyperdrive::HyperdriveSpecConfig     hd_cfg,
    strata::hyperdrive::HyperdriveStreakState*   __restrict__ hd_streak,
    strata::hyperdrive::HyperdriveSpecTelemetry* __restrict__ hd_tel,
    SdlCondHandle   h_burst,
    const float*          __restrict__ df2_b_q_probs = nullptr,
    const SlotSpecParams* __restrict__ d_slot_spec_params = nullptr) {
  if (threadIdx.x != 0) return;
  if (gpu_sfx_ran == 0) {
    ctl->ext_active    = 0;
    ctl->ext_n_valid   = 0;
    ctl->ext_clear_alt = 0;
  }
  const int32_t sid = (ctl->slot_id >= 0 && ctl->slot_id < strata::hyperdrive::kHdMaxSlots)
                          ? ctl->slot_id : 0;
  int32_t trig = 0;
  int32_t act_k = base_k;
  const int32_t s16_min_nv = (base_k > 7) ? (base_k + 1) : 11;
  const bool already_s16_sfx = (gpu_sfx_ran != 0 && ctl->ext_active != 0 && ctl->ext_n_valid >= s16_min_nv);
  if (!already_s16_sfx && ctl->hd_trust_burst_en != 0 && df2_b_draft_q != nullptr) {
    const int32_t nv = (df2_b_n_valid != nullptr) ? df2_b_n_valid[0] : base_k;
    const int32_t rem_bud = ctl->budget - ctl->gen_cnt;
    const int32_t rem_ctx = ctl->max_context - ctl->final_pos;
    if (ctl->is_sampled != 0) {
      const float cur_temp = (d_slot_spec_params != nullptr) ? d_slot_spec_params[0].temp : 0.6f;
      trig = should_trigger_sampled_trust_burst(
                 df2_b_draft_q, df2_b_q_probs, nv, base_k, hd_cfg.trust_burst_k,
                 ctl->ema_acc, cur_temp, hd_cfg.trust_burst_p,
                 hd_cfg.is_trust_burst_active(), rem_bud, rem_ctx, &act_k, kDf2MaxTopK)
                 ? 1 : 0;
    } else {
      const float min_ema = 0.65f * static_cast<float>(base_k);
      trig = strata::hyperdrive::hd_eval_trust_burst_slot(
          df2_b_draft_q, nv, base_k, ctl->ema_acc, min_ema,
          /*last_m_acc=*/0, /*min_last_m_acc=*/0, rem_bud, rem_ctx, hd_cfg, act_k);
    }
  }
  if (hd_streak != nullptr) {
    hd_streak->trigger_k15_burst[sid] = trig;
    hd_streak->active_k[sid] = act_k;
  }
  ctl->hd_burst_k = act_k;
  if (trig != 0) {
    ctl->hd_burst_rounds += 1;
    strata::hyperdrive::hd_telemetry_record_trust_burst(hd_tel, 1ULL);
  }
  sdl_set_cond(h_burst, trig ? 1u : 0u);
}

__global__ __launch_bounds__(32)
void k_sdl_trust_burst_prep_pass2(
    SpecDevLoopCtl* __restrict__ ctl,
    const int32_t*  __restrict__ df2_b_drafts_out,
    int32_t                      base_k) {
  if (threadIdx.x != 0) return;
  for (int32_t j = 0; j < base_k && j < kSdlMaxExtK; ++j) {
    ctl->ext_drafts[j] = df2_b_drafts_out[j];
  }
}

__global__ __launch_bounds__(32)
void k_sdl_trust_burst_merge_pass2(
    SpecDevLoopCtl* __restrict__ ctl,
    int32_t*        __restrict__ df2_b_drafts_out,
    int32_t*        __restrict__ df2_b_n_valid,
    const float*    __restrict__ df2_b_draft_q,
    int32_t                      base_k,
    int32_t                      burst_k) {
  if (threadIdx.x != 0) return;
  const int32_t cap = (burst_k > kSdlMaxExtK) ? kSdlMaxExtK : burst_k;
  const int32_t s16_min_nv = (base_k > 7) ? (base_k + 1) : 11;
  const float p_min_tail = (ctl->p_min > 0.04f) ? ctl->p_min : 0.35f;
  int32_t tot_nv = base_k;
  for (int32_t j = base_k; j < cap; ++j) {
    if (df2_b_draft_q != nullptr && df2_b_draft_q[j] < p_min_tail) break;
    ctl->ext_drafts[tot_nv++] = df2_b_drafts_out[j];
  }
  for (int32_t j = 0; j < base_k && j < kSdlMaxExtK; ++j) {
    df2_b_drafts_out[j] = ctl->ext_drafts[j];
  }
  df2_b_n_valid[0] = base_k;
  if (tot_nv >= s16_min_nv) {
    ctl->ext_n_valid   = tot_nv;
    ctl->ext_active    = 1;
    ctl->ext_clear_alt = 1;
  }
}

// [v17 A1] Glimmer-Style RoPE-Offset Hop-2 Cascade (B_df=8 + B_df=8 -> K=14, strict 0.000000 KL in Greedy & Sampled!).
// Evaluates strictly F_{nv-1}-measurable p_joint_hop1 = prod_{j=0..nv-1} p_top1(j) >= tau_h2
// (runs on both fresh Pass-1 nv==base_k and post-OVL-hit rounds nv in {base_k-1, base_k}!).
__global__ __launch_bounds__(32)
void k_sdl_eval_hop2_cascade_cond(
    SpecDevLoopCtl* __restrict__ ctl,
    const float*    __restrict__ df2_b_draft_q,
    const float*    __restrict__ df2_b_q_probs,
    const int32_t*  __restrict__ df2_b_n_valid,
    int32_t                      base_k,
    int32_t                      gpu_sfx_ran,
    float                        tau_h2,
    SdlCondHandle                h_burst) {
  if (threadIdx.x != 0) return;
  if (gpu_sfx_ran == 0) {
    ctl->ext_active    = 0;
    ctl->ext_n_valid   = 0;
    ctl->ext_clear_alt = 0;
  }
  const bool already_ext = (gpu_sfx_ran != 0 && ctl->ext_active != 0 && ctl->ext_n_valid > base_k);
  const int32_t nv = (df2_b_n_valid != nullptr) ? df2_b_n_valid[0] : 0;
  const bool h1_ok = (nv == base_k) || (ctl->ovl_hit != 0 && base_k >= 6 && nv == (base_k - 1));
  const bool has_prob = (ctl->is_sampled != 0) ? (df2_b_q_probs != nullptr) : (df2_b_draft_q != nullptr);
  const int32_t rem_bud = ctl->budget - ctl->gen_cnt;
  const int32_t rem_ctx = ctl->max_context - ctl->final_pos;
  int32_t trig = 0;
  if (!already_ext && ctl->hop2_cascade_en != 0 && h1_ok && has_prob &&
      nv >= 4 && nv < kSdlMaxExtK && rem_bud >= (nv + 2) && rem_ctx >= 20) {
    float p_joint = 1.0f;
    for (int32_t j = 0; j < nv; ++j) {
      const float pj = (ctl->is_sampled != 0)
                           ? df2_b_q_probs[static_cast<size_t>(j) * kSpecMaxQSupport]
                           : df2_b_draft_q[j];
      p_joint *= fminf(fmaxf(pj, 0.0f), 1.0f);
    }
    if (p_joint >= tau_h2) {
      trig = 1;
      ctl->hop2_h1_k = nv;
      ctl->hop2_rounds += 1;
    }
  }
  sdl_set_cond(h_burst, trig ? 1u : 0u);
}

// [v17 A1] Saves Hop-1 prefix state & prepares RoPE-offset / optional self-KV / independent sampled RNG seed for Hop-2!
__global__ __launch_bounds__(32)
void k_sdl_hop2_prep_pass2(
    SpecDevLoopCtl*       __restrict__ ctl,
    const int32_t*        __restrict__ df2_b_drafts_out,
    const int32_t*        __restrict__ df2_b_pos0,
    const float*          __restrict__ df2_b_draft_q,
    const int32_t*        __restrict__ df2_b_q_ids,
    const float*          __restrict__ df2_b_q_probs,
    int32_t                            base_k,
    const SlotSpecParams* __restrict__ src_slot_params,
    SlotSpecParams*       __restrict__ hop2_slot_params) {
  if (threadIdx.x != 0) return;
  int32_t h1_k = ctl->hop2_h1_k;
  if (h1_k < 1) h1_k = 1;
  if (h1_k >= kSdlMaxExtK) h1_k = kSdlMaxExtK - 1;
  for (int32_t j = 0; j < h1_k; ++j) {
    ctl->ext_drafts[j]   = df2_b_drafts_out[j];
    ctl->hop1_draft_q[j] = (df2_b_draft_q != nullptr) ? df2_b_draft_q[j] : 1.0f;
    if (ctl->is_sampled == 0 && df2_b_q_ids != nullptr && df2_b_q_probs != nullptr) {
      const size_t qb = static_cast<size_t>(j) * kSpecMaxQSupport;
      ctl->hop1_r2_tok[j]  = df2_b_q_ids[qb + 1];
      ctl->hop1_r2_prob[j] = df2_b_q_probs[qb + 1];
    } else {
      ctl->hop1_r2_tok[j]  = -1;
      ctl->hop1_r2_prob[j] = 0.0f;
    }
  }
  const int32_t true_pos0 = (df2_b_pos0 != nullptr) ? df2_b_pos0[0] : ctl->final_pos;
  // Self-KV is ONLY valid when Pass-1 ran on this round (ctl->ovl_hit == 0 && h1_k == base_k).
  const int32_t h2_ovl = (ctl->hop2_selfkv_en != 0 && ctl->ovl_hit == 0 && h1_k == base_k) ? h1_k : 0;
  ctl->hop2_anchor_tok = df2_b_drafts_out[h1_k - 1];
  ctl->hop2_rope_pos0  = true_pos0 + h1_k;
  ctl->hop2_ovl_len    = h2_ovl;
  ctl->hop2_attn_pos0  = true_pos0 + h2_ovl;  // cache_end = attn_pos0 - ovl_len = true_pos0 ALWAYS!
  if (ctl->is_sampled != 0 && src_slot_params != nullptr && hop2_slot_params != nullptr) {
    SlotSpecParams sp2 = *src_slot_params;
    sp2.rng_seed = sampled_step_rng_seed(src_slot_params->rng_seed ^ 0x484F503253454544ULL);
    *hop2_slot_params = sp2;
  }
}

// [v17 A1] Greedy merge of Hop-1 [0..h1_k-1] + Hop-2 [0..k_hop2-1] -> ext_drafts [0..tot_nv-1].
// Keeps ANY tot_nv > h1_k (8..11 -> S=12, 12..14 -> S=16; NEVER discards 8..10!).
__global__ __launch_bounds__(32)
void k_sdl_hop2_merge_pass2(
    SpecDevLoopCtl* __restrict__ ctl,
    int32_t*        __restrict__ df2_b_drafts_out,
    int32_t*        __restrict__ df2_b_n_valid,
    float*          __restrict__ df2_b_draft_q,
    int32_t*        __restrict__ df2_b_q_ids,
    float*          __restrict__ df2_b_q_probs,
    int32_t                      k_hop2) {
  if (threadIdx.x != 0) return;
  int32_t h1_k = ctl->hop2_h1_k;
  if (h1_k < 1 || h1_k >= kSdlMaxExtK) return;
  const int32_t h2_nv_raw = (df2_b_n_valid != nullptr) ? df2_b_n_valid[0] : k_hop2;
  int32_t h2_lim = (h2_nv_raw < k_hop2) ? h2_nv_raw : k_hop2;
  if (h2_lim > (kSdlMaxExtK - h1_k)) h2_lim = kSdlMaxExtK - h1_k;
  if (h2_lim < 0) h2_lim = 0;
  const float p_min_tail = (ctl->p_min > 0.10f) ? ctl->p_min : 0.10f;
  int32_t tot_nv = h1_k;
  for (int32_t j = 0; j < h2_lim; ++j) {
    if (df2_b_draft_q != nullptr && df2_b_draft_q[j] < p_min_tail) break;
    ctl->ext_drafts[tot_nv++] = df2_b_drafts_out[j];
  }
  // Restore Hop-1 prefix drafts & greedy top-2 probabilities in-place so S=8 fallback / OVL gate remain exact!
  for (int32_t j = 0; j < h1_k; ++j) {
    df2_b_drafts_out[j] = ctl->ext_drafts[j];
    if (df2_b_draft_q != nullptr) df2_b_draft_q[j] = ctl->hop1_draft_q[j];
    if (df2_b_q_ids != nullptr && df2_b_q_probs != nullptr) {
      const size_t qb = static_cast<size_t>(j) * kSpecMaxQSupport;
      df2_b_q_ids[qb + 0]   = ctl->ext_drafts[j];
      df2_b_q_probs[qb + 0] = ctl->hop1_draft_q[j];
      df2_b_q_ids[qb + 1]   = ctl->hop1_r2_tok[j];
      df2_b_q_probs[qb + 1] = ctl->hop1_r2_prob[j];
    }
  }
  if (df2_b_n_valid != nullptr) df2_b_n_valid[0] = h1_k;
  if (tot_nv > h1_k) {
    ctl->ext_n_valid   = tot_nv;
    ctl->ext_active    = 1;
    ctl->ext_clear_alt = 1;
  }
}

// [v17 A1] Strictly 0.000000 KL Sampled merge of Hop-1 [0..h1_k-1] + Hop-2 [0..k_hop2-1]:
//   1. Shifts Hop-2 q tables [0..h2_lim-1] -> [h1_k..h1_k+h2_lim-1] in descending order (100% race-free even when h1_k < h2_lim).
//   2. Restores exact Hop-1 [0..h1_k-1] drafts & q tables from sampled_tb_buf.
//   3. Prunes Hop-2 tail strictly on F_{row-1}-measurable q_top1 = df2_b_q_probs[row * qs + 0] >= tail_p_min!
__global__ __launch_bounds__(64)
void k_sdl_sampled_hop2_merge_pass2(
    SpecDevLoopCtl*            __restrict__ ctl,
    SampledTrustBurstPrefixBuf              pfx,
    int32_t*                   __restrict__ df2_b_drafts_out,
    int32_t*                   __restrict__ df2_b_n_valid,
    float*                     __restrict__ df2_b_draft_q,
    int32_t*                   __restrict__ df2_b_q_ids,
    float*                     __restrict__ df2_b_q_probs,
    int32_t                                 k_hop2,
    float                                   tail_p_min) {
  __shared__ int32_t s_h1_k;
  __shared__ int32_t s_h2_lim;
  __shared__ int32_t s_h2_toks[16];
  __shared__ float   s_h2_dq[16];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid == 0) {
    int32_t h1 = ctl->hop2_h1_k;
    if (h1 < 1) h1 = 1;
    if (h1 >= kSdlMaxExtK) h1 = kSdlMaxExtK - 1;
    const int32_t h2_raw = (df2_b_n_valid != nullptr) ? df2_b_n_valid[0] : k_hop2;
    int32_t h2 = (h2_raw < k_hop2) ? h2_raw : k_hop2;
    if (h2 > (kSdlMaxExtK - h1)) h2 = kSdlMaxExtK - h1;
    if (h2 < 0) h2 = 0;
    s_h1_k   = h1;
    s_h2_lim = h2;
  }
  __syncthreads();
  const int32_t h1_k   = s_h1_k;
  const int32_t h2_lim = s_h2_lim;
  if (!pfx.is_ready()) return;
  const int32_t qs = pfx.q_support;

  if (tid < h2_lim) {
    s_h2_toks[tid] = df2_b_drafts_out[tid];
    s_h2_dq[tid]   = df2_b_draft_q[tid];
  }
  __syncthreads();

  // Step 1: Move Hop-2 q tables [0..h2_lim-1] -> [h1_k..h1_k+h2_lim-1] in descending row order (race-free!)
  for (int32_t j = h2_lim - 1; j >= 0; --j) {
    const size_t src_off = static_cast<size_t>(j) * static_cast<size_t>(qs);
    const size_t dst_off = static_cast<size_t>(h1_k + j) * static_cast<size_t>(qs);
    for (int32_t c = tid; c < qs; c += 64) {
      df2_b_q_ids[dst_off + static_cast<size_t>(c)]   = df2_b_q_ids[src_off + static_cast<size_t>(c)];
      df2_b_q_probs[dst_off + static_cast<size_t>(c)] = df2_b_q_probs[src_off + static_cast<size_t>(c)];
    }
    __syncthreads();
  }
  if (tid < h2_lim) {
    df2_b_drafts_out[h1_k + tid] = s_h2_toks[tid];
    df2_b_draft_q[h1_k + tid]    = s_h2_dq[tid];
  }
  __syncthreads();

  // Step 2: Restore exact Hop-1 [0..h1_k-1] drafts & q tables from prefix backup
  if (tid < h1_k) {
    const int32_t dt = pfx.d_pfx_drafts[tid];
    df2_b_drafts_out[tid] = dt;
    df2_b_draft_q[tid]    = pfx.d_pfx_draft_q[tid];
    ctl->ext_drafts[tid]  = dt;
  }
  for (int32_t j = 0; j < h1_k; ++j) {
    const size_t off = static_cast<size_t>(j) * static_cast<size_t>(qs);
    for (int32_t c = tid; c < qs; c += 64) {
      df2_b_q_ids[off + static_cast<size_t>(c)]   = pfx.d_pfx_q_ids[off + static_cast<size_t>(c)];
      df2_b_q_probs[off + static_cast<size_t>(c)] = pfx.d_pfx_q_probs[off + static_cast<size_t>(c)];
    }
  }
  __syncthreads();

  // Step 3: Strictly F_{row-1}-measurable tail pruning on q_top1 (NOT q(chosen)!) -> 0.000000 KL!
  if (tid == 0) {
    int32_t tot_nv = h1_k;
    for (int32_t j = 0; j < h2_lim; ++j) {
      const float q_top1 = df2_b_q_probs[static_cast<size_t>(h1_k + j) * static_cast<size_t>(qs)];
      if (q_top1 < tail_p_min) break;
      ctl->ext_drafts[tot_nv++] = s_h2_toks[j];
    }
    if (df2_b_n_valid != nullptr) df2_b_n_valid[0] = h1_k;
    if (tot_nv > h1_k) {
      ctl->ext_n_valid   = tot_nv;
      ctl->ext_active    = 1;
      ctl->ext_clear_alt = 1;
    }
  }
}

// Per-round zero-lag dynamic S-bucket selector driven directly by DFlash2's live `n_valid` + GPU/CPU suffix extension:
//   When k_big <= 7 (e.g. K=7, S=8):
//     [0]=S=1, [1]=S=2, [2]=S=4 (tree), [3]=S=K+1 (tree), [4]=S=12 (if ext_cap_en && s12_en), [4|5]=S=16 linear suffix
//   When k_big > 7 (e.g. K=12, S=13 or K=15, S=16 — [M9-A3] native K=12..15 runtime readiness!):
//     [0]=S=1, [1]=S=2, [2]=S=4 (tree), [3]=S=8 (tree), [4]=S=12 (if k_big>11 && s12_en), [4|5]=S=K+1 (native tree!), [5|6]=S=16 linear suffix (if ext_cap_en && K<15)
// Strictly 100% lossless for both Greedy and Sampled (Block Verification) decoding!
__global__ __launch_bounds__(32)
void k_sdl_choose_ver_bucket(
    SpecDevLoopCtl* __restrict__ ctl,
    const int32_t*  __restrict__ df2_b_n_valid,
    const int32_t*  __restrict__ df2_b_alt_k,
    const int32_t*  __restrict__ df2_b_alt1_k,
    SdlCondHandle h_switch,
    const int32_t*  __restrict__ df2_b_alt2_k = nullptr,
    int32_t         s12_en = 0,
    int32_t         allow_full_tree = 1) {
  if (threadIdx.x != 0) return;
  const int32_t rem = ctl->budget - ctl->gen_cnt;
  const bool ext_cap_en = (ctl->gpu_suffix_en != 0 || ctl->hd_trust_burst_en != 0 || ctl->hop2_cascade_en != 0);
  const bool use_ext = (ext_cap_en && ctl->ext_active != 0);
  const int32_t k_big = (ctl->k_big > 0 && ctl->k_big < kDf2MaxBlock) ? ctl->k_big : 7;
  const bool wide_tree_on = (ctl->wide_tree_s16_en != 0 && k_big <= 7 && ctl->tree_spec_big > 0);
  const bool has_s16_cap = (ext_cap_en || wide_tree_on);
  const int32_t max_k = ext_cap_en ? kSdlMaxExtK : k_big;
  const bool has_mid_s12 = (s12_en != 0) && (k_big > 11 || (k_big <= 7 && has_s16_cap));
  int32_t nv = use_ext
                   ? ctl->ext_n_valid
                   : ((df2_b_n_valid != nullptr) ? df2_b_n_valid[0] : k_big);
  if (nv < 0) nv = 0;
  if (nv > max_k) nv = max_k;
  int32_t ak0 = (ctl->tree_spec_big > 0 && df2_b_alt_k != nullptr)
                    ? df2_b_alt_k[0]
                    : 0;
  if (ak0 < 0) ak0 = 0;
  if (ak0 > 3) ak0 = 3;
  const bool allow_ak1 = (ctl->is_sampled == 0 || ctl->max_tree_branches >= 3);
  const bool allow_ak2 = (ctl->is_sampled == 0 || ctl->max_tree_branches >= 4);
  int32_t ak1 = (ctl->tree_spec_big > 0 && allow_ak1 && ak0 > 0 && df2_b_alt1_k != nullptr)
                    ? df2_b_alt1_k[0]
                    : 0;
  if (ak1 < 0) ak1 = 0;
  if (ak1 > 3) ak1 = 3;
  int32_t ak2 = (ctl->tree_spec_big > 0 && allow_ak2 && ak1 > 0 && df2_b_alt2_k != nullptr)
                    ? df2_b_alt2_k[0]
                    : 0;
  if (ak2 < 0) ak2 = 0;
  if (ak2 > 3) ak2 = 3;
  int32_t ak = ak0 + ak1 + ak2;
  const int32_t lin_no_tree = (allow_full_tree != 0 || wide_tree_on) ? (k_big + 1) : ((k_big > 7) ? (k_big - 1) : 6);
  // [W7-A] High-confidence linear spans or suffix-extended linear spans use ZERO wasted tree branches!
  if ((use_ext && ctl->ext_clear_alt != 0) || nv >= lin_no_tree) {
    ak = 0;
  }
  const int32_t need_s = 1 + nv + ak;
  const int32_t s16_min_nv = (k_big > 7)
                                 ? (k_big + 1)
                                 : (has_mid_s12 ? 12 : ((ctl->hop2_cascade_en != 0) ? 9 : 11));
  const bool can_s16 = (ext_cap_en && rem >= s16_min_nv && nv >= s16_min_nv &&
                        (ctl->final_pos + 18 < ctl->max_context));
  const bool can_s12_sfx = (k_big <= 7 && ext_cap_en && has_mid_s12 && rem >= 8 && nv >= 8 &&
                            (nv <= 11 || !can_s16) && (ctl->final_pos + 14 < ctl->max_context));
  const bool can_s12_tree = (wide_tree_on && has_mid_s12 && ak > 0 && nv <= k_big &&
                             need_s > (k_big + 1) && need_s <= 12 &&
                             (ctl->final_pos + 14 < ctl->max_context));
  const bool can_s16_tree = (wide_tree_on && ak > 0 && nv <= k_big &&
                             need_s > (has_mid_s12 ? 12 : (k_big + 1)) && need_s <= 16 &&
                             (ctl->final_pos + 18 < ctl->max_context));
  // [v17.3] Smart EMA-aware S=4 throttling (strictly 0.000000 KL):
  //   - Sampled: strictly F_{-1}-measurable (depends ONLY on rounds_done & ema_acc from prior rounds,
  //     never inspects d[0..6], nv > 3, or Phase-B ext!).
  //   - Greedy: deterministic argmax verification is lossless for any K <= nv, so also preserves
  //     high-confidence nv >= 6 bursts and suffix/hop2 extensions!
  const float s4_ema_thresh = ctl->adapt2_s4_ema;
  const bool low_ema_s4 =
      (s4_ema_thresh > 0.0f && ctl->rounds_done >= 2 && ctl->ema_acc < s4_ema_thresh &&
       (ctl->is_sampled != 0 || (!use_ext && nv <= 5)));

  int32_t bkt = 3;
  if (rem <= 1 || (nv == 0 && ak == 0)) {
    bkt = 0;
  } else if (rem <= 2 || (nv <= 1 && ak == 0)) {
    bkt = 1;
  } else if (rem <= 4 || (nv <= 3 && need_s <= 4) || low_ema_s4) {
    bkt = 2;
  } else if (k_big > 7) {
    if (rem <= 8 || (nv <= 7 && need_s <= 8)) {
      bkt = 3;
    } else if (has_mid_s12 && (rem <= 12 || (nv <= 11 && need_s <= 12))) {
      bkt = 4;
    } else if (k_big < kSdlMaxExtK && can_s16) {
      bkt = has_mid_s12 ? 6 : 5;
    } else {
      bkt = has_mid_s12 ? 5 : 4;
    }
  } else if (can_s12_sfx || can_s12_tree) {
    bkt = 4;
  } else if (can_s16 || can_s16_tree) {
    bkt = has_mid_s12 ? 5 : 4;
  } else {
    bkt = 3;
  }

  const int32_t s16_bkt = (k_big <= 7) ? (has_mid_s12 ? 5 : 4) : (has_mid_s12 ? 6 : 5);
  if (bkt == 0) {
    ctl->draft_k   = 0;
    ctl->S         = 1;
    ctl->tree_spec = 0;
    ctl->small_k_rounds += 1;
  } else if (bkt == 1) {
    ctl->draft_k   = 1;
    ctl->S         = 2;
    ctl->tree_spec = 0;
    ctl->small_k_rounds += 1;
  } else if (bkt == 2) {
    const int32_t nv_s4 = (nv > 3) ? 3 : nv;
    ctl->draft_k   = 3;
    ctl->S         = 4;
    ctl->tree_spec = (ak > 0 && nv_s4 < 3) ? ctl->tree_spec_big : 0;
    ctl->small_k_rounds += 1;
  } else if (k_big > 7 && bkt == 3) {
    ctl->draft_k   = 7;
    ctl->S         = 8;
    ctl->tree_spec = (ak > 0 && need_s <= 8) ? ctl->tree_spec_big : 0;
    ctl->small_k_rounds += 1;
  } else if (has_mid_s12 && bkt == 4) {
    ctl->draft_k   = 11;
    ctl->S         = 12;
    ctl->tree_spec = ((k_big > 11 || can_s12_tree) && ak > 0 && need_s <= 12) ? ctl->tree_spec_big : 0;
    if (k_big <= 7) ctl->s16_rounds += 1;
    else ctl->small_k_rounds += 1;
  } else if (bkt == s16_bkt) {
    ctl->draft_k   = kSdlMaxExtK;
    ctl->S         = kSdlMaxExtK + 1;
    ctl->tree_spec = (can_s16_tree && ak > 0 && need_s <= 16) ? ctl->tree_spec_big : 0;
    ctl->s16_rounds += 1;
  } else {
    ctl->draft_k   = k_big;
    ctl->S         = k_big + 1;
    ctl->tree_spec = (ak > 0 && nv < lin_no_tree) ? ctl->tree_spec_big : 0;
  }
  sdl_set_cond(h_switch, static_cast<unsigned int>(bkt));
}

__global__ __launch_bounds__(32)
void k_sdl_prep_verify(
    SpecDevLoopCtl* __restrict__ ctl,
    const int32_t*  __restrict__ df2_b_anchor_tok,
    const int32_t*  __restrict__ df2_b_pos0,
    const int32_t*  __restrict__ df2_b_drafts_out,
    const int32_t*  __restrict__ df2_b_n_valid,
    const int32_t*  __restrict__ df2_b_alt_drafts,
    const int32_t*  __restrict__ df2_b_alt_k,
    const float*    __restrict__ df2_b_draft_q,
    const int32_t*  __restrict__ df2_b_q_ids,
    const float*    __restrict__ df2_b_q_probs,
    const float*    __restrict__ df2_b_alt_draft_q,
    const int32_t*  __restrict__ df2_b_alt_q_ids,
    const float*    __restrict__ df2_b_alt_q_probs,
    int32_t*        __restrict__ eng_b_pos,
    int32_t*        __restrict__ eng_step_toks,
    int32_t*        __restrict__ eng_ver_row_draft_tok,
    float*          __restrict__ eng_ver_row_draft_q,
    int32_t*        __restrict__ eng_ver_row_q_ids,
    float*          __restrict__ eng_ver_row_q_probs,
    const int32_t*  __restrict__ df2_b_alt1_drafts = nullptr,
    const int32_t*  __restrict__ df2_b_alt1_k = nullptr,
    const int32_t*  __restrict__ df2_b_alt2_drafts = nullptr,
    const int32_t*  __restrict__ df2_b_alt2_k = nullptr,
    SampledTreeAltQBuf           sampled_alt_q_buf = {}) {
  if (threadIdx.x == 0) {
    const int32_t K = ctl->draft_k;
    const int32_t S = ctl->S;
    const int32_t anchor = df2_b_anchor_tok[0];
    const int32_t pos = df2_b_pos0[0];
    const bool use_ext = ((ctl->gpu_suffix_en != 0 || ctl->hd_trust_burst_en != 0 || ctl->hop2_cascade_en != 0) && ctl->ext_active != 0);
    int32_t nv = use_ext ? ctl->ext_n_valid : df2_b_n_valid[0];
    if (nv < 0) nv = 0;
    if (ctl->adaptive_k_en == 2 && K >= 1 && nv == 0) nv = 1;
    if (nv > K) nv = K;
    const bool allow_alt = (ctl->tree_spec > 0 && !(use_ext && ctl->ext_clear_alt != 0));
    int32_t ak = (allow_alt && df2_b_alt_k != nullptr && df2_b_alt_drafts != nullptr)
                     ? df2_b_alt_k[0]
                     : 0;
    int32_t tap = (ctl->tree_spec >= 3 && ak > 0 && df2_b_alt_drafts != nullptr) ? df2_b_alt_drafts[2] : 0;
    if (ak < 0) ak = 0;
    if (ak > 3) ak = 3;
    if (tap < 0 || tap >= K) { ak = 0; tap = 0; }
    if (nv <= tap || (1 + nv + 1) > S) { ak = 0; tap = 0; }
    else if ((1 + nv + ak) > S) { ak = S - 1 - nv; }

    // [W8-B] 2nd independent sibling branch (sampled requires max_tree_branches >= 3 via STRATA_SAMPLED_TREE4=1)
    const bool allow_alt1_br = (ctl->is_sampled == 0 || ctl->max_tree_branches >= 3);
    const bool allow_alt2_br = (ctl->is_sampled == 0 || ctl->max_tree_branches >= 4);
    int32_t ak1 = (allow_alt && allow_alt1_br && ak > 0 &&
                   df2_b_alt1_k != nullptr && df2_b_alt1_drafts != nullptr)
                      ? df2_b_alt1_k[0]
                      : 0;
    int32_t tap1 = (ctl->tree_spec >= 3 && ak1 > 0 && df2_b_alt1_drafts != nullptr) ? df2_b_alt1_drafts[2] : 0;
    if (ak1 < 0) ak1 = 0;
    if (ak1 > 3) ak1 = 3;
    if (ctl->is_sampled != 0 && ak1 > 1 && !sampled_alt_q_buf.is_ready()) ak1 = 1;
    if (ak1 > 0) {
      if (tap1 < tap || tap1 >= nv || tap1 >= K || (1 + nv + ak + 1) > S ||
          (tap1 == tap && df2_b_alt1_drafts[0] == df2_b_alt_drafts[0])) {
        ak1 = 0; tap1 = 0;
      } else if ((1 + nv + ak + ak1) > S) {
        ak1 = S - 1 - nv - ak;
      }
    }

    // [M9-A3] 3rd independent sibling branch (4th total branch: main + alt0 + alt1 + alt2, tap2 >= tap1!)
    int32_t ak2 = (allow_alt && allow_alt2_br && ak1 > 0 &&
                   df2_b_alt2_k != nullptr && df2_b_alt2_drafts != nullptr)
                      ? df2_b_alt2_k[0]
                      : 0;
    int32_t tap2 = (ctl->tree_spec >= 3 && ak2 > 0 && df2_b_alt2_drafts != nullptr) ? df2_b_alt2_drafts[2] : 0;
    if (ak2 < 0) ak2 = 0;
    if (ak2 > 3) ak2 = 3;
    if (ctl->is_sampled != 0 && ak2 > 1 && !sampled_alt_q_buf.is_ready()) ak2 = 1;
    if (ak2 > 0) {
      const bool dup0 = (tap2 == tap  && df2_b_alt2_drafts[0] == df2_b_alt_drafts[0]);
      const bool dup1 = (tap2 == tap1 && df2_b_alt2_drafts[0] == df2_b_alt1_drafts[0]);
      if (tap2 < tap1 || tap2 >= nv || tap2 >= K || (1 + nv + ak + ak1 + 1) > S || dup0 || dup1) {
        ak2 = 0; tap2 = 0;
      } else if ((1 + nv + ak + ak1 + ak2) > S) {
        ak2 = S - 1 - nv - ak - ak1;
      }
    }

    eng_b_pos[0] = pos;
    eng_step_toks[0] = anchor;
    for (int32_t j = 0; j < S; ++j) {
      eng_ver_row_draft_tok[j] = -1;
      if (eng_ver_row_draft_q) eng_ver_row_draft_q[j] = 1.0f;
    }
    for (int32_t j = 0; j < K; ++j) {
      const int32_t dt = (j < nv) ? (use_ext ? ctl->ext_drafts[j] : df2_b_drafts_out[j]) : anchor;
      eng_step_toks[1 + j] = dt;
      if (j < nv) {
        eng_ver_row_draft_tok[j] = dt;
        if (ctl->is_sampled && eng_ver_row_draft_q && df2_b_draft_q) {
          eng_ver_row_draft_q[j] = df2_b_draft_q[j];
        }
      }
    }
    int32_t tas = 0;
    int32_t tas1 = 0;
    int32_t tas2 = 0;
    if (ak > 0) {
      tas = 1 + nv;
      // [LANE-C] 2F: df2_b_alt_drafts layout = {tok0, tok1, tap, tok2} for ak in {1, 2, 3}
      const int32_t alt_src_idx[3] = {0, 1, 3};
      for (int32_t j = 0; j < ak; ++j) {
        const int32_t at = df2_b_alt_drafts[alt_src_idx[j]];
        ctl->cur_alt_toks[j] = at;
        eng_step_toks[tas + j] = at;
      }
      for (int32_t j = 0; j < ak - 1; ++j) {
        eng_ver_row_draft_tok[tas + j] = ctl->cur_alt_toks[j + 1];
        if (ctl->is_sampled && eng_ver_row_draft_q && df2_b_alt_draft_q) {
          eng_ver_row_draft_q[tas + j] = df2_b_alt_draft_q[j];
        }
      }
      if (ak1 > 0) {
        tas1 = tas + ak;
        for (int32_t j = 0; j < ak1; ++j) {
          const int32_t at1 = df2_b_alt1_drafts[alt_src_idx[j]];
          ctl->cur_alt1_toks[j] = at1;
          eng_step_toks[tas1 + j] = at1;
        }
        for (int32_t j = 0; j < ak1 - 1; ++j) {
          eng_ver_row_draft_tok[tas1 + j] = ctl->cur_alt1_toks[j + 1];
          if (ctl->is_sampled && eng_ver_row_draft_q && sampled_alt_q_buf.is_ready()) {
            eng_ver_row_draft_q[tas1 + j] =
                sampled_alt_q_buf.d_alt_draft_q[sampled_alt_q_buf.slot_index(1, j)];
          }
        }
        if (ak2 > 0) {
          tas2 = tas1 + ak1;
          for (int32_t j = 0; j < ak2; ++j) {
            const int32_t at2 = df2_b_alt2_drafts[alt_src_idx[j]];
            ctl->cur_alt2_toks[j] = at2;
            eng_step_toks[tas2 + j] = at2;
          }
          for (int32_t j = 0; j < ak2 - 1; ++j) {
            eng_ver_row_draft_tok[tas2 + j] = ctl->cur_alt2_toks[j + 1];
            if (ctl->is_sampled && eng_ver_row_draft_q && sampled_alt_q_buf.is_ready()) {
              eng_ver_row_draft_q[tas2 + j] =
                  sampled_alt_q_buf.d_alt_draft_q[sampled_alt_q_buf.slot_index(2, j)];
            }
          }
        }
      }
    }
    ctl->cur_k_eff          = nv;
    ctl->cur_pos0           = pos;
    ctl->cur_tree_alt_start = sdl_tree_pack_tas4(tas, tap, tas1, tap1, tas2, tap2);
    ctl->cur_alt_k          = ak;
    ctl->cur_alt_parent     = (tas > 0) ? tap : 0;
    ctl->cur_alt1_k         = ak1;
    ctl->cur_alt1_parent    = (tas1 > 0) ? tap1 : 0;
    ctl->cur_alt2_k         = ak2;
    ctl->cur_alt2_parent    = (tas2 > 0) ? tap2 : 0;
    ctl->cur_m_eff          = S;
  }
  __syncwarp();
  // [Wave 13-A] Coalesced 32-lane copy of ALL active sampled q tables (main [0..nv) up to kSdlMaxExtK=15 + alt0)!
  if (ctl->is_sampled && eng_ver_row_q_ids && eng_ver_row_q_probs) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t nv_copy = ctl->cur_k_eff;
    if (df2_b_q_ids && df2_b_q_probs) {
      for (int32_t j = 0; j < nv_copy && j < kSdlMaxExtK; ++j) {
        const size_t base = static_cast<size_t>(j) * kDf2MaxTopK;
        for (int32_t c = lane; c < kDf2MaxTopK; c += 32) {
          eng_ver_row_q_ids[base + static_cast<size_t>(c)]   = df2_b_q_ids[base + static_cast<size_t>(c)];
          eng_ver_row_q_probs[base + static_cast<size_t>(c)] = df2_b_q_probs[base + static_cast<size_t>(c)];
        }
      }
    }
    int32_t tas0_copy = 0, tap0_copy = 0, tas1_copy = 0, tap1_copy = 0, tas2_copy = 0, tap2_copy = 0;
    sdl_tree_unpack_tas4(ctl->cur_tree_alt_start, ctl->S,
                         &tas0_copy, &tap0_copy, &tas1_copy, &tap1_copy, &tas2_copy, &tap2_copy);
    const int32_t ak0_copy = ctl->cur_alt_k;
    if (tas0_copy > 0 && ak0_copy > 1 && df2_b_alt_q_ids && df2_b_alt_q_probs) {
      for (int32_t j = 0; j < ak0_copy - 1 && (tas0_copy + j) < kDf2MaxBlock; ++j) {
        const size_t src_base = static_cast<size_t>(j) * kDf2MaxTopK;
        const size_t dst_base = static_cast<size_t>(tas0_copy + j) * kDf2MaxTopK;
        for (int32_t c = lane; c < kDf2MaxTopK; c += 32) {
          eng_ver_row_q_ids[dst_base + static_cast<size_t>(c)]   = df2_b_alt_q_ids[src_base + static_cast<size_t>(c)];
          eng_ver_row_q_probs[dst_base + static_cast<size_t>(c)] = df2_b_alt_q_probs[src_base + static_cast<size_t>(c)];
        }
      }
    }
    if (sampled_alt_q_buf.is_ready()) {
      const int32_t alt_tas[2] = {tas1_copy, tas2_copy};
      const int32_t alt_ak[2]  = {ctl->cur_alt1_k, ctl->cur_alt2_k};
      for (int32_t bi = 0; bi < 2; ++bi) {
        const int32_t t_a = alt_tas[bi];
        const int32_t k_a = alt_ak[bi];
        if (t_a <= 0 || k_a <= 1) continue;
        const int32_t n_ch = (k_a - 1 < sampled_alt_q_buf.max_child_slots) ? (k_a - 1) : sampled_alt_q_buf.max_child_slots;
        const int32_t qs   = sampled_alt_q_buf.q_support;
        for (int32_t j = 0; j < n_ch && (t_a + j) < kDf2MaxBlock; ++j) {
          const int32_t slot = sampled_alt_q_buf.slot_index(bi + 1, j);
          const size_t src_base = static_cast<size_t>(slot) * static_cast<size_t>(qs);
          const size_t dst_base = static_cast<size_t>(t_a + j) * kDf2MaxTopK;
          for (int32_t c = lane; c < qs && c < kDf2MaxTopK; c += 32) {
            eng_ver_row_q_ids[dst_base + static_cast<size_t>(c)]   = sampled_alt_q_buf.d_alt_q_ids[src_base + static_cast<size_t>(c)];
            eng_ver_row_q_probs[dst_base + static_cast<size_t>(c)] = sampled_alt_q_buf.d_alt_q_probs[src_base + static_cast<size_t>(c)];
          }
        }
      }
    }
  }
}

// [M9-A3] Stage-1 Lossless Layer-12 Early Suffix Compaction SWITCH controller (< 1 us).
// Compacts flat-chain verify rows M_full -> M_eff = j* + 1 after Layer 11 (saving L12..L39 = 70% of remaining layers!).
// Strictly enforces Wave 8 S=16 suffix-round guard (NEVER compacts tree, suffix-ext, or M_full >= 16 rounds).
// Strictly 0.000000 KL: even on a false rejection, row (m_eff - 1) is verified as exact bonus row!
__global__ __launch_bounds__(32)
void k_sdl_l12_switch_ctrl(
    SpecDevLoopCtl* __restrict__ ctl,
    const float*    __restrict__ d_p_rej,
    int32_t M_full,
    float   tau,
    int32_t* __restrict__ eng_ver_row_draft_tok,
    SdlCondHandle h_l12_sw) {
  if (threadIdx.x != 0) return;
  int32_t m_eff = M_full;
  if (ctl->cur_tree_alt_start == 0 && ctl->ext_active == 0 && d_p_rej != nullptr && M_full >= 6 && M_full <= 15) {
    const int32_t max_j = (ctl->cur_k_eff < M_full) ? ctl->cur_k_eff : (M_full - 1);
    m_eff = max_j + 1;
    for (int32_t j = 1; j < max_j; ++j) {
      if (d_p_rej[j] > tau) {
        // [W15-C] For sampled mode (opt-in STRATA_SAMPLED_L20_COMPACT=1), keep d_j verified
        // (bonus row at j+1 -> m_eff = j+2) so truncation stays F_j-measurable!
        m_eff = (ctl->is_sampled != 0) ? (j + 2) : (j + 1);
        break;
      }
    }
    if (m_eff < 2) m_eff = 2;
    if (m_eff > M_full) m_eff = M_full;
    if (m_eff < M_full) {
      const int32_t new_k = m_eff - 1;
      if (new_k < ctl->cur_k_eff) {
        ctl->cur_k_eff = new_k;
        eng_ver_row_draft_tok[new_k] = -1;
      }
      ctl->l12_compacted_rounds += 1;
      ctl->l12_rows_saved += (M_full - m_eff);
    }
  }
  ctl->cur_m_eff = m_eff;
  sdl_set_cond(h_l12_sw, static_cast<unsigned int>(m_eff - 2));
}

// [LANE-C] 2E + [M9-A3]: Stage-2 Lossless Layer-20 Mid-Layer Suffix Compaction SWITCH controller (< 1 us).
// Monotonically starts from M_in = ctl->cur_m_eff (supports both SL20-only and sequential SL12 -> SL20 cascade!).
// Strictly enforces Wave 8 S=16 suffix-round guard (NEVER compacts tree, suffix-ext, or M_full >= 16 rounds).
// Invariant: if j* unexpectedly accepts at Layer 39, row (m_eff - 1) is ALREADY verified as the exact
// bonus row (cur_k_eff = m_eff - 1, ver_row_draft_tok[m_eff - 1] = -1) -> 0.000000 KL mathematically!
__global__ __launch_bounds__(32)
void k_sdl_l20_switch_ctrl(
    SpecDevLoopCtl* __restrict__ ctl,
    const float*    __restrict__ d_p_rej,
    int32_t M_full,
    float   tau,
    int32_t* __restrict__ eng_ver_row_draft_tok,
    SdlCondHandle h_l20_sw) {
  if (threadIdx.x != 0) return;
  const int32_t M_in = (ctl->cur_m_eff >= 2 && ctl->cur_m_eff <= M_full) ? ctl->cur_m_eff : M_full;
  int32_t m_eff = M_in;
  // [W8-B] + [M9-A3] Strictly restrict SL20 compaction to flat DFlash2 rounds (M_full in [6..15]; NEVER S=16 suffix!)
  if (ctl->cur_tree_alt_start == 0 && ctl->ext_active == 0 && d_p_rej != nullptr && M_full >= 6 && M_full <= 15) {
    const int32_t max_j = (ctl->cur_k_eff < M_in) ? ctl->cur_k_eff : (M_in - 1);
    m_eff = max_j + 1;
    for (int32_t j = 1; j < max_j; ++j) {
      if (d_p_rej[j] > tau) {
        // [W15-C] For sampled mode (opt-in STRATA_SAMPLED_L20_COMPACT=1), keep d_j verified
        // (bonus row at j+1 -> m_eff = j+2) so truncation stays F_j-measurable!
        m_eff = (ctl->is_sampled != 0) ? (j + 2) : (j + 1);
        break;
      }
    }
    if (m_eff < 2) m_eff = 2;
    if (m_eff > M_in) m_eff = M_in;
    if (m_eff < M_in) {
      const int32_t new_k = m_eff - 1;
      if (new_k < ctl->cur_k_eff) {
        ctl->cur_k_eff = new_k;
        eng_ver_row_draft_tok[new_k] = -1;
      }
      ctl->l20_compacted_rounds += 1;
      ctl->l20_rows_saved += (M_in - m_eff);
    }
  }
  ctl->cur_m_eff = m_eff;
  sdl_set_cond(h_l20_sw, static_cast<unsigned int>(m_eff - 2));
}

// [M9-A3] + [v14.2] Overlapped Speculative Next-Round Draft Gate (runs on df2_proj_stream right after enqueue_preproject_kv!).
// Launches DFlash2 speculatively concurrently with Target L36..L39 + lm_head on uncompacted rounds
// (including tree rounds when ovl_tree_en != 0, reading strictly main-branch rows 0..k_eff-1; commit verifies !alt_won && m_acc == k_eff+1 && next_pos == ovl_p0+1 && d_ovl_drafts_out[0] == next_tok -> 0.000000 KL!).
__global__ __launch_bounds__(32)
void k_sdl_ovl_gate(
    SpecDevLoopCtl* __restrict__ ctl,
    const int32_t*  __restrict__ eng_step_toks,
    int32_t*        __restrict__ d_ovl_anchor_tok,
    int32_t*        __restrict__ d_ovl_pos0,
    int32_t*        __restrict__ d_ovl_start_pos,
    int32_t*        __restrict__ d_ovl_len,
    int32_t*        __restrict__ d_ovl_spec_k_eff,
    int32_t*        __restrict__ d_ovl_active,
    float*          __restrict__ d_ovl_p_min,
    int32_t         M_full,
    SdlCondHandle h_ovl,
    int32_t         ovl_tree_en = 1,
    float           ovl_ema_frac = 0.40f,
    const float*    __restrict__ df2_b_draft_q = nullptr,
    float           ovl_tau = 0.40f,
    const float*    __restrict__ df2_b_q_probs = nullptr,
    int32_t         ovl_pjoint_en = 1,
    float           ovl_tree_tau = 0.45f,
    const int32_t*  __restrict__ df2_b_q_ids = nullptr,
    int32_t         ovl_map_en = 0,
    float           ovl_map_tau = 0.36f,
    int32_t*        __restrict__ d_ovl_alt_pack = nullptr) {
  __shared__ float surv[kDf2MaxBlock + 1];
  if (threadIdx.x != 0) return;
  const int32_t k_eff = ctl->cur_k_eff;
  const bool has_prob_src =
      (ctl->is_sampled != 0) ? (df2_b_q_probs != nullptr) : (df2_b_draft_q != nullptr);

  // [v17 C1] MAP Landing-Point Single-Hypothesis OVL (strictly F_{-1}-measurable, 0.000000 KL!):
  // Evaluates (a) full-main accept P_full = surv[k_eff] * p_bonus_est (mode=0, shift=1),
  //           (b) uncovered single-reject rank-2 landing P_rej(j) = surv[j] * p2[j] (mode=1, shift=0 -> ALL 7 survive!),
  //           (c) active alt0 full-accept P_alt0 (mode=2, shift=1),
  // and launches B=1 OVL on the single highest-probability MAP landing iff P_best >= ovl_map_tau!
  if (ovl_map_en != 0 && has_prob_src) {
    const bool is_tree = (ctl->cur_tree_alt_start != 0);
    const bool tree_ok = (!is_tree) || (ovl_tree_en != 0);
    const bool base_ok =
        (ctl->ovl_en != 0 &&
         tree_ok &&
         ctl->ext_active == 0 &&
         ctl->cur_m_eff == M_full &&
         k_eff >= 3 && k_eff < M_full && k_eff < kDf2MaxBlock &&
         (ctl->rounds_done + 1 < ctl->max_rounds) &&
         (ctl->gen_cnt + k_eff + 2 < ctl->budget) &&
         (ctl->cur_pos0 + k_eff + 2 < ctl->max_context));
    if (!base_ok) {
      *d_ovl_active = 0;
      ctl->ovl_mode = 0;
      ctl->ovl_target_m_acc = 0;
      ctl->ovl_target_tok = -1;
      if (d_ovl_alt_pack != nullptr) *d_ovl_alt_pack = 0;
      sdl_set_cond(h_ovl, 0u);
      return;
    }

    surv[0] = 1.0f;
    float sum_p1 = 0.0f;
    for (int32_t j = 0; j < k_eff; ++j) {
      const float p1_j = fminf(fmaxf(
          (ctl->is_sampled != 0) ? df2_b_q_probs[static_cast<size_t>(j) * kSpecMaxQSupport]
                                 : df2_b_draft_q[j],
          0.0f), 1.0f);
      surv[j + 1] = surv[j] * p1_j;
      sum_p1 += p1_j;
    }
    const float avg_p1 = sum_p1 / static_cast<float>(k_eff);
    const float p_bonus_est = fminf(fmaxf(avg_p1, 0.50f), 0.92f);

    // (a) Full-main accept (Mode 0, requires bonus match -> shift=1)
    int32_t best_mode = 0;
    float   best_p    = surv[k_eff] * p_bonus_est;
    int32_t best_j    = k_eff;
    int32_t best_tok  = -1;

    int32_t tas0 = 0, tap0 = 0, tas1 = 0, tap1 = 0, tas2 = 0, tap2 = 0;
    sdl_tree_unpack_tas4(ctl->cur_tree_alt_start, ctl->S, &tas0, &tap0, &tas1, &tap1, &tas2, &tap2);

    // (b) Single-reject rank-2 landing at j in [0..k_eff-1] (Mode 1, exact anchor=r2_j -> shift=0, ALL 7 survive!)
    if (df2_b_q_ids != nullptr && df2_b_q_probs != nullptr) {
      for (int32_t j = 0; j < k_eff; ++j) {
        const int32_t d_j = eng_step_toks[1 + j];
        const size_t qb = static_cast<size_t>(j) * kSpecMaxQSupport;
        const int32_t q0 = df2_b_q_ids[qb + 0];
        const int32_t q1 = df2_b_q_ids[qb + 1];
        int32_t r2_tok = -1;
        float   p2_j   = 0.0f;
        if (q0 >= 0 && q0 != d_j) {
          r2_tok = q0;
          p2_j   = fminf(fmaxf(df2_b_q_probs[qb + 0], 0.0f), 1.0f);
        } else if (q1 >= 0 && q1 != d_j) {
          r2_tok = q1;
          p2_j   = fminf(fmaxf(df2_b_q_probs[qb + 1], 0.0f), 1.0f);
        }
        if (r2_tok < 0 || !(p2_j > 0.0f)) continue;
        // Skip any (j, r2_tok) already covered by an active tree branch (that landing triggers alt_won -> Mode 2!).
        const bool cov0 = (tas0 > 0 && ctl->cur_alt_k  > 0 && tap0 == j && ctl->cur_alt_toks[0]  == r2_tok);
        const bool cov1 = (tas1 > 0 && ctl->cur_alt1_k > 0 && tap1 == j && ctl->cur_alt1_toks[0] == r2_tok);
        const bool cov2 = (tas2 > 0 && ctl->cur_alt2_k > 0 && tap2 == j && ctl->cur_alt2_toks[0] == r2_tok);
        if (cov0 || cov1 || cov2) continue;
        const float p_rej = surv[j] * p2_j;
        if (p_rej > best_p) {
          best_p    = p_rej;
          best_mode = 1;
          best_j    = j;
          best_tok  = r2_tok;
        }
      }

      // (c) Active alt0 full-accept (Mode 2, non-contiguous pre-projected KV rows via d_ovl_alt_pack, shift=1)
      const int32_t ak0 = ctl->cur_alt_k;
      if (tas0 > 0 && ak0 >= 1 && ak0 <= 3 && tap0 >= 0 && tap0 < k_eff &&
          (tap0 + ak0) < kDf2MaxBlock &&
          (ctl->gen_cnt + tap0 + ak0 + 2 < ctl->budget) &&
          (ctl->cur_pos0 + tap0 + ak0 + 2 < ctl->max_context)) {
        const int32_t a0_tok = ctl->cur_alt_toks[0];
        const size_t qb = static_cast<size_t>(tap0) * kSpecMaxQSupport;
        const int32_t scan_c = (ctl->is_sampled != 0) ? 16 : 2;
        float p_alt_root = 0.0f;
        for (int32_t c = 0; c < scan_c && c < kSpecMaxQSupport; ++c) {
          const int32_t tid_q = df2_b_q_ids[qb + static_cast<size_t>(c)];
          if (tid_q < 0) break;
          if (tid_q == a0_tok) {
            p_alt_root = fminf(fmaxf(df2_b_q_probs[qb + static_cast<size_t>(c)], 0.0f), 1.0f);
            break;
          }
        }
        if (p_alt_root > 0.0f) {
          float child_surv = 1.0f;
          for (int32_t ci = 1; ci < ak0; ++ci) child_surv *= 0.65f;
          const float p_alt0 = surv[tap0] * p_alt_root * child_surv * p_bonus_est;
          if (p_alt0 > best_p) {
            best_p    = p_alt0;
            best_mode = 2;
            best_j    = tap0;
            best_tok  = tas0;
          }
        }
      }
    }

    float req_tau = ovl_map_tau;
    if (k_eff > 7) req_tau = fmaxf(req_tau, 0.45f);
    const bool go_map = (best_p >= req_tau);
    if (go_map) {
      if (best_mode == 0) {
        *d_ovl_anchor_tok     = eng_step_toks[k_eff];
        *d_ovl_pos0           = ctl->cur_pos0 + k_eff;
        *d_ovl_start_pos      = ctl->cur_pos0;
        *d_ovl_len            = k_eff;
        *d_ovl_spec_k_eff     = k_eff;
        ctl->ovl_mode         = 0;
        ctl->ovl_target_m_acc = k_eff + 1;
        ctl->ovl_target_tok   = -1;
        if (d_ovl_alt_pack != nullptr) *d_ovl_alt_pack = 0;
      } else if (best_mode == 1) {
        *d_ovl_anchor_tok     = best_tok;
        *d_ovl_pos0           = ctl->cur_pos0 + best_j + 1;
        *d_ovl_start_pos      = ctl->cur_pos0;
        *d_ovl_len            = best_j + 1;
        *d_ovl_spec_k_eff     = best_j + 1;
        ctl->ovl_mode         = 1;
        ctl->ovl_target_m_acc = best_j + 1;
        ctl->ovl_target_tok   = best_tok;
        if (d_ovl_alt_pack != nullptr) *d_ovl_alt_pack = 0;
      } else {
        const int32_t ak0     = ctl->cur_alt_k;
        *d_ovl_anchor_tok     = ctl->cur_alt_toks[ak0 - 1];
        *d_ovl_pos0           = ctl->cur_pos0 + tap0 + ak0;
        *d_ovl_start_pos      = ctl->cur_pos0;
        *d_ovl_len            = tap0 + ak0;
        *d_ovl_spec_k_eff     = tap0 + ak0;
        ctl->ovl_mode         = 2;
        ctl->ovl_target_m_acc = tap0 + ak0 + 1;
        ctl->ovl_target_tok   = tas0;
        if (d_ovl_alt_pack != nullptr) {
          *d_ovl_alt_pack = (ak0 > 1) ? ((tas0 & 0xFFFF) | ((tap0 & 0xFF) << 16)) : 0;
        }
      }
      *d_ovl_p_min      = ctl->p_min;
      *d_ovl_active     = 1;
      ctl->ovl_launched += 1;
    } else {
      *d_ovl_active         = 0;
      ctl->ovl_mode         = 0;
      ctl->ovl_target_m_acc = 0;
      ctl->ovl_target_tok   = -1;
      if (d_ovl_alt_pack != nullptr) *d_ovl_alt_pack = 0;
    }
    sdl_set_cond(h_ovl, go_map ? 1u : 0u);
    return;
  }

  // Legacy v16.2 full-accept-only OVL path (STRATA_OVL_MAP=0)
  ctl->ovl_mode         = 0;
  ctl->ovl_target_m_acc = 0;
  ctl->ovl_target_tok   = -1;
  if (d_ovl_alt_pack != nullptr) *d_ovl_alt_pack = 0;
  const int32_t eff_pjoint_en = (ovl_pjoint_en != 0 && has_prob_src) ? 1 : 0;

  // [v16] Compute exact p_joint_top1 = prod_{j=0..k_eff-1} p_top1(j):
  //   - Sampled: exact df2_b_q_probs[j * kSpecMaxQSupport + 0] (top-1 proposal probability).
  //   - Greedy:  exact df2_b_draft_q[j] (top-1 proposal probability; df2_b_q_probs[j*64] is Dirac 1.0f in greedy).
  float p_joint_top1 = 1.0f;
  if (has_prob_src && k_eff >= 1 && k_eff < kDf2MaxBlock) {
    for (int32_t j = 0; j < k_eff; ++j) {
      const float pj = (ctl->is_sampled != 0)
                           ? df2_b_q_probs[static_cast<size_t>(j) * kSpecMaxQSupport]
                           : df2_b_draft_q[j];
      p_joint_top1 *= fminf(fmaxf(pj, 0.0f), 1.0f);
    }
  } else {
    p_joint_top1 = 0.0f;
  }

  bool go = false;
  if (ctl->is_sampled != 0) {
    go = sampled_ovl_can_launch(
        ctl->ovl_en, 1, ctl->cur_tree_alt_start, ctl->ext_active,
        ctl->cur_m_eff, M_full, k_eff, ctl->rounds_done, ctl->max_rounds,
        ctl->gen_cnt, ctl->budget, ctl->ema_acc, ovl_tree_en, ovl_ema_frac,
        eff_pjoint_en, p_joint_top1, ovl_tau, ovl_tree_tau);
  } else {
    const float eff_ema_frac = (ovl_ema_frac >= 0.0f && ovl_ema_frac <= 1.0f) ? ovl_ema_frac : 0.40f;
    const bool is_tree = (ctl->cur_tree_alt_start != 0);
    const bool tree_ok = (!is_tree) || (ovl_tree_en != 0);
    bool high_conf = false;
    if (eff_pjoint_en != 0) {
      float req_tau = is_tree ? fmaxf(ovl_tau, ovl_tree_tau) : ovl_tau;
      if (k_eff > 7) req_tau = fmaxf(req_tau, fmaxf(ovl_tree_tau, 0.45f));
      high_conf = (p_joint_top1 >= req_tau);
    } else {
      high_conf = (k_eff <= 7) && (ctl->ema_acc >= eff_ema_frac * static_cast<float>(k_eff));
    }
    go = (ctl->ovl_en != 0 &&
          tree_ok &&
          ctl->ext_active == 0 &&
          ctl->cur_m_eff == M_full &&
          k_eff >= 3 && k_eff < M_full && k_eff < kDf2MaxBlock &&
          (ctl->rounds_done + 1 < ctl->max_rounds) &&
          (ctl->gen_cnt + k_eff + 2 < ctl->budget) &&
          high_conf);
  }
  if (go && eff_pjoint_en == 0 && ovl_tau > 0.0f && has_prob_src) {
    const bool is_tree = (ctl->cur_tree_alt_start != 0);
    float req_tau = is_tree ? fmaxf(ovl_tau, ovl_tree_tau) : ovl_tau;
    if (p_joint_top1 < req_tau) go = false;
  }
  if (go) {
    *d_ovl_anchor_tok = eng_step_toks[k_eff];
    *d_ovl_pos0       = ctl->cur_pos0 + k_eff;
    *d_ovl_start_pos  = ctl->cur_pos0;
    *d_ovl_len        = k_eff;
    *d_ovl_spec_k_eff = k_eff;
    *d_ovl_p_min      = ctl->p_min;
    *d_ovl_active     = 1;
    ctl->ovl_launched += 1;
  } else {
    *d_ovl_active = 0;
  }
  sdl_set_cond(h_ovl, go ? 1u : 0u);
}

// Batched device-side Layer-1 PLE N-gram lookup for S speculative verify tokens (supports tap in {0, 1, 2}!)
__global__ __launch_bounds__(512, 2)
void k_sdl_ple_lookup_batch(
    const int32_t*        __restrict__ d_step_toks,
    const SpecDevLoopCtl* __restrict__ ctl,
    const DevLoopPleCfg*  __restrict__ pcfg,
    const uint8_t*        __restrict__ d_ple_table,
    float*                __restrict__ d_ple_emb) {
  if (static_cast<int>(blockIdx.x) >= ctl->S) return;
  __shared__ uint64_t s_rows[32];
  __shared__ uint64_t s_mixed[8];

  // Pass 1 (lane 0): incremental N-gram XOR hash directly into s_mixed[] (zero ctx[8] local array!).
  if (threadIdx.x == 0) {
    const int s_tok = static_cast<int>(blockIdx.x);
    const int n_gram = (pcfg->ngram_size <= 8) ? pcfg->ngram_size : 8;
    const int64_t eos = static_cast<int64_t>(pcfg->eos_token_id);
    uint64_t mixed = static_cast<uint64_t>(static_cast<int64_t>(d_step_toks[s_tok])) * pcfg->multipliers[0];
    bool cut = false;
    const int hlen = ctl->ple_hist_len;
    int32_t tas = 0, tap = 0;  // [W8-B] + [M9-A3] 4-branch PLE N-gram ancestor walk
    const bool is_alt = sdl_tree_slot_branch4(ctl->cur_tree_alt_start, s_tok, &tas, &tap);
    const int log_pos = is_alt ? ((tap + 1) + (s_tok - tas)) : s_tok;
    #pragma unroll 1
    for (int d = 1; d < n_gram; ++d) {
      int32_t prev_t = -1;
      if (!cut) {
        if (d <= log_pos) {
          const int p_in_blk = log_pos - d;
          prev_t = (!is_alt || p_in_blk <= tap)
                       ? d_step_toks[p_in_blk]
                       : d_step_toks[tas + p_in_blk - (tap + 1)];
        } else {
          const int h_idx = d - log_pos - 1;
          prev_t = (h_idx < hlen) ? ctl->ple_hist[h_idx] : -1;
        }
      }
      cut = cut || (prev_t < 0) || (prev_t == eos);
      const int64_t ctx_d = cut ? eos : static_cast<int64_t>(prev_t);
      mixed ^= static_cast<uint64_t>(ctx_d) * pcfg->multipliers[d];
      s_mixed[d - 1] = mixed;
    }
  }
  __syncthreads();

  // Pass 2: parallel per-head low-reg 64-by-32 modulo across first (n_gram - 1) * per_gram lanes (0 B spill!).
  {
    const int n_gram = (pcfg->ngram_size <= 8) ? pcfg->ngram_size : 8;
    const int per_gram = pcfg->heads_per_ngram;
    const int raw_total_h = (n_gram > 1 && per_gram > 0) ? ((n_gram - 1) * per_gram) : 0;
    const int n_total_h = (raw_total_h < 32) ? raw_total_h : 32;
    const int h_i = static_cast<int>(threadIdx.x);
    if (h_i < n_total_h) {
      int idx_m = 0;
      int rem_h = h_i;
      #pragma unroll 1
      while (rem_h >= per_gram) {
        rem_h -= per_gram;
        ++idx_m;
      }
      s_rows[h_i] = dl_mod_u64_u32(s_mixed[idx_m], pcfg->head_vocab_sizes[h_i]) +
                    static_cast<uint64_t>(pcfg->head_offsets[h_i]);
    }
  }
  __syncthreads();

  const int s_tok = static_cast<int>(blockIdx.x);
  const int n_heads = pcfg->n_heads;
  const int hd = pcfg->head_dim;
  const int ple_dim = n_heads * hd;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n_warps = blockDim.x >> 5;
  const int32_t qtype = pcfg->qtype;
  const uint32_t row_bytes = static_cast<uint32_t>(pcfg->row_bytes);
  float* dst_tok = d_ple_emb + static_cast<size_t>(s_tok) * ple_dim;
  #pragma unroll 1
  for (int h_i = wid; h_i < n_heads; h_i += n_warps) {
    const uint8_t* row = d_ple_table + static_cast<size_t>(s_rows[h_i]) * static_cast<size_t>(row_bytes);
    float* dst = dst_tok + h_i * hd;
    dl_dequant_row(qtype, row, dst, hd, lane, 32);
  }
}

// Portable 32-lane warp sum reduction in FP64 (CUDA + HIP wave32 safe via 32-bit uint32_t shuffle).
__device__ __forceinline__ double sdl_warp_reduce_sum_f64(double v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
#if defined(__CUDA_ARCH__) && !defined(STRATA_HIP_AMD)
    const int lo = __shfl_down_sync(0xFFFFFFFFu, __double2loint(v), off);
    const int hi = __shfl_down_sync(0xFFFFFFFFu, __double2hiint(v), off);
    v += __hiloint2double(hi, lo);
#else
    union { double d; uint32_t u[2]; } cur, peer;
    cur.d = v;
    peer.u[0] = __shfl_down_sync(0xFFFFFFFFu, cur.u[0], off);
    peer.u[1] = __shfl_down_sync(0xFFFFFFFFu, cur.u[1], off);
    v += peer.d;
#endif
  }
  return v;
}

__device__ __forceinline__ double sdl_warp_bcast_f64(double v, int src_lane) {
#if defined(__CUDA_ARCH__) && !defined(STRATA_HIP_AMD)
  const int lo = __shfl_sync(0xFFFFFFFFu, __double2loint(v), src_lane);
  const int hi = __shfl_sync(0xFFFFFFFFu, __double2hiint(v), src_lane);
  return __hiloint2double(hi, lo);
#else
  union { double d; uint32_t u[2]; } cur, out;
  cur.d = v;
  out.u[0] = __shfl_sync(0xFFFFFFFFu, cur.u[0], src_lane);
  out.u[1] = __shfl_sync(0xFFFFFFFFu, cur.u[1], src_lane);
  return out.d;
#endif
}

// Warp-cooperative copy of overlapped q tables with configurable shift (0 or 1).
__device__ __forceinline__ void sdl_sampled_ovl_commit_q_warp(
    int32_t        nv_next,
    int32_t        shift,
    const float*   __restrict__ d_ovl_draft_q,
    const int32_t* __restrict__ d_ovl_q_ids,
    const float*   __restrict__ d_ovl_q_probs,
    float*         __restrict__ df2_b_draft_q,
    int32_t*       __restrict__ df2_b_q_ids,
    float*         __restrict__ df2_b_q_probs,
    int32_t        q_support = kSstMaxQSupport) {
  if (nv_next <= 0 || q_support <= 0) return;
  if (nv_next > kSstMaxExtK) nv_next = kSstMaxExtK;
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  if (lane < nv_next && d_ovl_draft_q != nullptr && df2_b_draft_q != nullptr) {
    df2_b_draft_q[lane] = d_ovl_draft_q[shift + lane];
  }
  if (d_ovl_q_ids != nullptr && d_ovl_q_probs != nullptr &&
      df2_b_q_ids != nullptr && df2_b_q_probs != nullptr) {
    for (int32_t j = 0; j < nv_next; ++j) {
      const size_t src_off = static_cast<size_t>(shift + j) * static_cast<size_t>(q_support);
      const size_t dst_off = static_cast<size_t>(j) * static_cast<size_t>(q_support);
      for (int32_t c = lane; c < q_support; c += 32) {
        df2_b_q_ids[dst_off + static_cast<size_t>(c)]   = d_ovl_q_ids[src_off + static_cast<size_t>(c)];
        df2_b_q_probs[dst_off + static_cast<size_t>(c)] = d_ovl_q_probs[src_off + static_cast<size_t>(c)];
      }
    }
  }
}

// [v16] Warp-parallel (32-lane) commit & decide: parallelizes Block Verify lookup_q across 32 lanes
// (~32x faster residual & sum_res), uses sampled_ovl_commit_q_warp, and preserves disjoint OVL alt0 on HIT!
__global__ __launch_bounds__(32)
void k_sdl_commit_and_decide(
    SpecDevLoopCtl* __restrict__ ctl,
    SlotSpecParams* __restrict__ d_slot_spec_params,
    const int32_t*  __restrict__ eng_step_toks,
    const int32_t*  __restrict__ eng_ver_accepted,
    const int32_t*  __restrict__ eng_ver_corr_tok,
    const int32_t*  __restrict__ eng_ver_noeos_tok,
    const int32_t*  __restrict__ eng_ver_p_ids,
    const float*    __restrict__ eng_ver_p_probs,
    const int32_t*  __restrict__ eng_ver_p_nkeep,
    const float*    __restrict__ eng_ver_row_draft_q,
    const int32_t*  __restrict__ eng_ver_row_q_ids,
    const float*    __restrict__ eng_ver_row_q_probs,
    int32_t*        __restrict__ eng_b_m_acc,
    int32_t*        __restrict__ df2_b_anchor_tok,
    int32_t*        __restrict__ df2_b_pos0,
    int32_t*        __restrict__ df2_b_inj_src_idx,
    int32_t*        __restrict__ df2_b_inj_slot_id,
    int32_t*        __restrict__ df2_b_inj_pos,
    int32_t*        __restrict__ d_gen_ids,
    int32_t         inj_pad,
    float*          __restrict__ df2_b_z_ratio_ema,
    float*          __restrict__ df2_b_ema_acc,
    SdlCondHandle h_loop,
    int32_t*        __restrict__ d_sdl_hist_toks,
    int32_t*        __restrict__ d_sdl_hist_len,
    int32_t         dyn_slot_cap,
    int32_t*        __restrict__ d_ovl_active = nullptr,
    const int32_t*  __restrict__ d_ovl_pos0 = nullptr,
    const int32_t*  __restrict__ d_ovl_spec_k_eff = nullptr,
    const int32_t*  __restrict__ d_ovl_drafts_out = nullptr,
    const int32_t*  __restrict__ d_ovl_n_valid = nullptr,
    int32_t*        __restrict__ df2_b_drafts_out = nullptr,
    int32_t*        __restrict__ df2_b_n_valid = nullptr,
    int32_t*        __restrict__ df2_b_alt_k = nullptr,
    int32_t*        __restrict__ df2_b_alt1_k = nullptr,
    int32_t*        __restrict__ df2_b_alt2_k = nullptr,
    int32_t                      has_ovl_handle = 0,
    SdlCondHandle                h_need_draft = {},
    strata::hyperdrive::HyperdriveSpecConfig     hd_cfg = {},
    const float*    __restrict__ hd_row_max_l = nullptr,
    const int32_t*  __restrict__ hd_row_argmax = nullptr,
    const float*    __restrict__ hd_row_log_z = nullptr,
    const float*    __restrict__ hd_row_draft_l = nullptr,
    const float*    __restrict__ hd_alt_logits = nullptr,
    int32_t         hd_vocab = 0,
    const int32_t*  __restrict__ hd_full_to_short = nullptr,
    int32_t         hd_v_short = 0,
    strata::hyperdrive::HyperdriveStreakState*   __restrict__ hd_streak = nullptr,
    strata::hyperdrive::HyperdriveSpecTelemetry* __restrict__ hd_tel = nullptr,
    float*          __restrict__ df2_b_draft_q = nullptr,
    const float*    __restrict__ d_ovl_draft_q = nullptr,
    const int32_t*  __restrict__ d_ovl_q_ids = nullptr,
    const float*    __restrict__ d_ovl_q_probs = nullptr,
    int32_t*        __restrict__ df2_b_q_ids = nullptr,
    float*          __restrict__ df2_b_q_probs = nullptr,
    float*          __restrict__ df2_b_p_min = nullptr,
    int32_t                      hd_sampled_boost_en = 0,
    const int32_t*  __restrict__ d_ovl_alt_drafts = nullptr,
    const int32_t*  __restrict__ d_ovl_alt_k = nullptr,
    int32_t*        __restrict__ df2_b_alt_drafts = nullptr,
    const float*    __restrict__ d_ovl_alt_draft_q = nullptr,
    const int32_t*  __restrict__ d_ovl_alt_q_ids = nullptr,
    const float*    __restrict__ d_ovl_alt_q_probs = nullptr,
    float*          __restrict__ df2_b_alt_draft_q = nullptr,
    int32_t*        __restrict__ df2_b_alt_q_ids = nullptr,
    float*          __restrict__ df2_b_alt_q_probs = nullptr) {
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);

#ifdef STRATA_HIP_AMD
  // Offload cold/optional pointer args from the 106-SGPR file into ample free VGPRs -> 0 SGPR spills!
  d_ovl_active       = sdl_hip_to_vgpr(d_ovl_active);
  d_ovl_pos0         = sdl_hip_to_vgpr(d_ovl_pos0);
  d_ovl_spec_k_eff   = sdl_hip_to_vgpr(d_ovl_spec_k_eff);
  d_ovl_drafts_out   = sdl_hip_to_vgpr(d_ovl_drafts_out);
  d_ovl_n_valid      = sdl_hip_to_vgpr(d_ovl_n_valid);
  df2_b_drafts_out   = sdl_hip_to_vgpr(df2_b_drafts_out);
  df2_b_n_valid      = sdl_hip_to_vgpr(df2_b_n_valid);
  df2_b_alt_k        = sdl_hip_to_vgpr(df2_b_alt_k);
  df2_b_alt1_k       = sdl_hip_to_vgpr(df2_b_alt1_k);
  df2_b_alt2_k       = sdl_hip_to_vgpr(df2_b_alt2_k);
  h_need_draft       = sdl_hip_to_vgpr(h_need_draft);
  df2_b_draft_q      = sdl_hip_to_vgpr(df2_b_draft_q);
  d_ovl_draft_q      = sdl_hip_to_vgpr(d_ovl_draft_q);
  d_ovl_q_ids        = sdl_hip_to_vgpr(d_ovl_q_ids);
  d_ovl_q_probs      = sdl_hip_to_vgpr(d_ovl_q_probs);
  df2_b_q_ids        = sdl_hip_to_vgpr(df2_b_q_ids);
  df2_b_q_probs      = sdl_hip_to_vgpr(df2_b_q_probs);
  df2_b_p_min        = sdl_hip_to_vgpr(df2_b_p_min);
  d_ovl_alt_drafts   = sdl_hip_to_vgpr(d_ovl_alt_drafts);
  d_ovl_alt_k        = sdl_hip_to_vgpr(d_ovl_alt_k);
  df2_b_alt_drafts   = sdl_hip_to_vgpr(df2_b_alt_drafts);
  d_ovl_alt_draft_q  = sdl_hip_to_vgpr(d_ovl_alt_draft_q);
  d_ovl_alt_q_ids    = sdl_hip_to_vgpr(d_ovl_alt_q_ids);
  d_ovl_alt_q_probs  = sdl_hip_to_vgpr(d_ovl_alt_q_probs);
  df2_b_alt_draft_q  = sdl_hip_to_vgpr(df2_b_alt_draft_q);
  df2_b_alt_q_ids    = sdl_hip_to_vgpr(df2_b_alt_q_ids);
  df2_b_alt_q_probs  = sdl_hip_to_vgpr(df2_b_alt_q_probs);
  hd_row_max_l       = sdl_hip_to_vgpr(hd_row_max_l);
  hd_row_argmax      = sdl_hip_to_vgpr(hd_row_argmax);
  hd_row_log_z       = sdl_hip_to_vgpr(hd_row_log_z);
  hd_row_draft_l     = sdl_hip_to_vgpr(hd_row_draft_l);
  hd_alt_logits      = sdl_hip_to_vgpr(hd_alt_logits);
  hd_full_to_short   = sdl_hip_to_vgpr(hd_full_to_short);
  hd_streak          = sdl_hip_to_vgpr(hd_streak);
  hd_tel             = sdl_hip_to_vgpr(hd_tel);
  d_sdl_hist_toks    = sdl_hip_to_vgpr(d_sdl_hist_toks);
  d_sdl_hist_len     = sdl_hip_to_vgpr(d_sdl_hist_len);
  df2_b_inj_src_idx  = sdl_hip_to_vgpr(df2_b_inj_src_idx);
  df2_b_inj_slot_id  = sdl_hip_to_vgpr(df2_b_inj_slot_id);
  df2_b_inj_pos      = sdl_hip_to_vgpr(df2_b_inj_pos);
  d_gen_ids          = sdl_hip_to_vgpr(d_gen_ids);
  df2_b_z_ratio_ema  = sdl_hip_to_vgpr(df2_b_z_ratio_ema);
  df2_b_ema_acc      = sdl_hip_to_vgpr(df2_b_ema_acc);
#endif

  const int32_t k_eff = ctl->cur_k_eff;

  __shared__ int32_t  emitted[16];
  __shared__ double   gamma[16];
  __shared__ int32_t  s_qid[kSpecMaxQSupport];
  __shared__ float    s_qpr[kSpecMaxQSupport];
  __shared__ double   s_res[128];
  __shared__ int32_t  s_ovl_hit;
  __shared__ int32_t  s_ovl_nv_next;
  __shared__ int32_t  s_ovl_alt_nch;
  __shared__ int32_t  s_ovl_shift;
  __shared__ uint64_t s_round_seed;
  __shared__ uint32_t s_more;
  int32_t m_acc = 1;
  bool alt_won = false;
  int32_t win_tas = 0;
  int32_t win_tap = 0;

  // 1. Exact Greedy (with Multi-Depth StairCut tap in {0,1,2}) OR Exact Full-K Block Verification (Sampled / Dual-Temp!)
  bool use_blk_ver =
      (ctl->is_sampled != 0 && ctl->block_verify != 0 && k_eff >= 2 &&
       eng_ver_p_ids != nullptr && eng_ver_p_probs != nullptr && eng_ver_p_nkeep != nullptr &&
       eng_ver_row_draft_q != nullptr && eng_ver_row_q_ids != nullptr && eng_ver_row_q_probs != nullptr &&
       d_slot_spec_params != nullptr);
  if (use_blk_ver) {
    // Require exact truncated p-support on ALL rows 0..k_eff; any full_vocab_tail row (nkeep==0) falls back to exact per-row verify.
    for (int32_t i = 0; i <= k_eff; ++i) {
      if (eng_ver_p_nkeep[i] <= 0) { use_blk_ver = false; break; }
    }
  }

  if (use_blk_ver) {
    const uint64_t seed = d_slot_spec_params[0].rng_seed;
    // [Wave 13-A] Strictly 1.0 (0.0 KL) in :8085 Lossless (!hd_cfg.is_lenient_active());
    // bounded Superluminal (:8086) boost only when hd_sampled_boost_en != 0 && hd_cfg.is_lenient_active().
    const bool hd_sb_active = (hd_sampled_boost_en != 0 && hd_cfg.is_lenient_active());
    if (lane == 0) gamma[0] = 1.0;
    __syncwarp();
    for (int32_t i = 0; i < k_eff; ++i) {
      const int32_t nk = eng_ver_p_nkeep[i];
      const int32_t* pids = eng_ver_p_ids + static_cast<size_t>(i) * 128;
      const float*   pprs = eng_ver_p_probs + static_cast<size_t>(i) * 128;
      const int32_t dtok = eng_step_toks[1 + i];
      double pd_l = 0.0;
      for (int32_t k = lane; k < nk; k += 32) {
        if (pids[k] == dtok) pd_l = static_cast<double>(pprs[k]);
      }
      const double pd = sdl_warp_reduce_sum_f64(pd_l);
      if (lane == 0) {
        const double qd = fmax(static_cast<double>(eng_ver_row_draft_q[i]), 1e-12);
        const double p_top1 = (nk > 0) ? static_cast<double>(pprs[0]) : 0.0;
        const double step_boost = compute_sampled_combined_soft_boost(
            pd, qd, p_top1, ctl->accept_soft, hd_sb_active,
            hd_cfg.lenient_eps, hd_cfg.lenient_pfloor,
            hd_cfg.lenient_hi_ent_p_top1, hd_cfg.lenient_hi_ent_pfloor,
            hd_cfg.lenient_hi_ent_eps, hd_cfg.lenient_p_top1_ceil);
        gamma[i + 1] = (pd > 0.0) ? fmin(1.0, gamma[i] * ((pd * step_boost) / qd)) : 0.0;
      }
      __syncwarp();
    }

    auto load_q_smem_warp = [&](int32_t mr) {
      const int32_t* qids = eng_ver_row_q_ids + static_cast<size_t>(mr) * kSpecMaxQSupport;
      const float*   qprs = eng_ver_row_q_probs + static_cast<size_t>(mr) * kSpecMaxQSupport;
      for (int32_t c = lane; c < kSpecMaxQSupport; c += 32) {
        s_qid[c] = qids[c];
        s_qpr[c] = qprs[c];
      }
      __syncwarp();
    };
    auto lookup_q_smem = [&](int32_t tok_id) -> double {
      for (int32_t qj = 0; qj < kSpecMaxQSupport; ++qj) {
        const int32_t qtok = s_qid[qj];
        if (qtok < 0) break;
        if (qtok == tok_id) return static_cast<double>(s_qpr[qj]);
      }
      return 0.0;
    };

    const double u_blk = w3_rand_u01_f64(seed, 99991ULL);
    const double u_tok = w3_rand_u01_f64(seed, 99992ULL);
    int32_t chosen_L = 0;
    double chosen_gamma = 1.0;
    const double gamma_k = gamma[k_eff];
    if (u_blk < gamma_k) {
      chosen_L = k_eff;
      chosen_gamma = gamma_k;
    } else {
      double rem = 1.0 - gamma_k;
      double cum = gamma_k;
      for (int32_t i = k_eff - 1; i >= 0; --i) {
        const int32_t nk = eng_ver_p_nkeep[i];
        const int32_t* pids = eng_ver_p_ids + static_cast<size_t>(i) * 128;
        const float*   pprs = eng_ver_p_probs + static_cast<size_t>(i) * 128;
        const double gamma_i = gamma[i];
        load_q_smem_warp(i);
        // 32-lane parallel lookup_q + sum_res (exact match, ~32x fewer serial iterations!)
        double sum_res_l = 0.0;
        for (int32_t k = lane; k < nk; k += 32) {
          const double ri = gamma_i * static_cast<double>(pprs[k]) - lookup_q_smem(pids[k]);
          if (ri > 0.0) sum_res_l += ri;
        }
        const double sum_res = sdl_warp_reduce_sum_f64(sum_res_l);
        int32_t stop_here = 0;
        if (lane == 0) {
          const double alive_i = gamma_i - sum_res;
          const double denom = 1.0 - alive_i;
          const double stop_prob = (denom > 1e-15 && sum_res > 0.0 && rem > 0.0) ? (rem * (sum_res / denom)) : 0.0;
          if (i == 0 || u_blk < cum + stop_prob) {
            chosen_L = i;
            chosen_gamma = gamma_i;
            stop_here = 1;
          } else {
            cum += stop_prob;
            rem -= stop_prob;
          }
        }
        if (__shfl_sync(0xFFFFFFFFu, stop_here, 0) != 0) break;
      }
      chosen_L = __shfl_sync(0xFFFFFFFFu, chosen_L, 0);
      chosen_gamma = sdl_warp_bcast_f64(chosen_gamma, 0);
    }

    const int32_t nk_c = eng_ver_p_nkeep[chosen_L];
    const int32_t* pids_c = eng_ver_p_ids + static_cast<size_t>(chosen_L) * 128;
    const float*   pprs_c = eng_ver_p_probs + static_cast<size_t>(chosen_L) * 128;
    if (chosen_L < k_eff && nk_c > 0) {
      // 32-lane parallel residual table computation in SMEM (0 global lookup_q in lane 0!)
      load_q_smem_warp(chosen_L);
      for (int32_t k = lane; k < nk_c; k += 32) {
        const double ri = chosen_gamma * static_cast<double>(pprs_c[k]) - lookup_q_smem(pids_c[k]);
        s_res[k] = (ri > 0.0) ? ri : 0.0;
      }
      __syncwarp();
    }

    if (lane == 0) {
      for (int32_t j = 0; j < chosen_L; ++j) emitted[j] = eng_step_toks[1 + j];
      int32_t samp_tok = (nk_c > 0) ? pids_c[0] : eng_ver_corr_tok[chosen_L];
      if (chosen_L == k_eff) {
        double cum_p = 0.0;
        if (nk_c > 0) samp_tok = pids_c[nk_c - 1];
        for (int32_t k = 0; k < nk_c; ++k) {
          cum_p += static_cast<double>(pprs_c[k]);
          if (u_tok <= cum_p) { samp_tok = pids_c[k]; break; }
        }
      } else if (nk_c > 0) {
        double sum_r = 0.0;
        int32_t last_pos_tok = pids_c[0];
        for (int32_t k = 0; k < nk_c; ++k) {
          const double ri = s_res[k];
          if (ri > 0.0) {
            sum_r += ri;
            last_pos_tok = pids_c[k];
          }
        }
        if (sum_r > 1e-12) {
          const double thr = u_tok * sum_r;
          double cum_r = 0.0;
          samp_tok = last_pos_tok;
          for (int32_t k = 0; k < nk_c; ++k) {
            const double ri = s_res[k];
            if (ri <= 0.0) continue;
            cum_r += ri;
            if (thr <= cum_r) { samp_tok = pids_c[k]; break; }
          }
        } else {
          double cum_p = 0.0;
          int32_t last_pos_p = pids_c[0];
          for (int32_t k = 0; k < nk_c; ++k) {
            if (pprs_c[k] > 0.0f) last_pos_p = pids_c[k];
          }
          samp_tok = last_pos_p;
          for (int32_t k = 0; k < nk_c; ++k) {
            if (pprs_c[k] <= 0.0f) continue;
            cum_p += static_cast<double>(pprs_c[k]);
            if (u_tok <= cum_p) { samp_tok = pids_c[k]; break; }
          }
        }
      }
      emitted[chosen_L] = samp_tok;
      m_acc = chosen_L + 1;
      // Exact 0.000000 KL Multi-Branch Sampled Tree Verification (main + alt0..alt2):
      int32_t tas0 = 0, tap0 = 0, tas1 = 0, tap1 = 0, tas2 = 0, tap2 = 0;
      sdl_tree_unpack_tas4(ctl->cur_tree_alt_start, ctl->S, &tas0, &tap0, &tas1, &tap1, &tas2, &tap2);
      __shared__ SampledTreeAltBranchDesc s_alts[3];
      s_alts[0].tas = tas0; s_alts[0].tap = tap0; s_alts[0].ak = ctl->cur_alt_k;
      s_alts[1].tas = tas1; s_alts[1].tap = tap1; s_alts[1].ak = ctl->cur_alt1_k;
      s_alts[2].tas = tas2; s_alts[2].tap = tap2; s_alts[2].ak = ctl->cur_alt2_k;
      for (int32_t q = 0; q < 4; ++q) {
        s_alts[0].toks[q] = ctl->cur_alt_toks[q];
        s_alts[1].toks[q] = ctl->cur_alt1_toks[q];
        s_alts[2].toks[q] = ctl->cur_alt2_toks[q];
      }
      const int32_t s_alt_win = sampled_tree_resolve_alt_win(
          chosen_L, 3, s_alts, eng_ver_accepted, eng_ver_corr_tok,
          emitted, m_acc, win_tas, win_tap);
      if (s_alt_win >= 0) {
        alt_won = true;
        ctl->tree_alt_wins += 1;
        if (s_alt_win == 1) ctl->tree_alt1_wins += 1;
        else if (s_alt_win == 2) ctl->tree_alt2_wins += 1;
      }
    }
  } else if (lane == 0 && hd_cfg.is_lenient_active() && hd_row_max_l != nullptr && hd_row_argmax != nullptr &&
             hd_row_log_z != nullptr && hd_row_draft_l != nullptr) {
    // [Wave 11 / H1] SpecDec++ KL-Budget Lenient Verify + 4-Branch Sequoia Tree (supports H3 direct shortlist!)
    int32_t tas0 = 0, tap0 = 0, tas1 = 0, tap1 = 0, tas2 = 0, tap2 = 0;
    sdl_tree_unpack_tas4(ctl->cur_tree_alt_start, ctl->S, &tas0, &tap0, &tas1, &tap1, &tas2, &tap2);
    const int32_t ak = ctl->cur_alt_k, ak1 = ctl->cur_alt1_k, ak2 = ctl->cur_alt2_k;
    __shared__ strata::hyperdrive::HdTreeBranchDesc alts[3];
    {
      uint32_t* pa = reinterpret_cast<uint32_t*>(alts);
      for (int32_t i = 0; i < static_cast<int32_t>(sizeof(alts) / sizeof(uint32_t)); ++i) pa[i] = 0u;
    }
    int32_t n_alts = 0;
    if (tas0 > 0 && ak > 0) {
      alts[n_alts].tas = tas0;
      alts[n_alts].tap = tap0;
      alts[n_alts].ak  = ak;
      for (int32_t q = 0; q < 4; ++q) alts[n_alts].toks[q] = ctl->cur_alt_toks[q];
      ++n_alts;
    }
    if (tas1 > 0 && ak1 > 0) {
      alts[n_alts].tas = tas1;
      alts[n_alts].tap = tap1;
      alts[n_alts].ak  = ak1;
      for (int32_t q = 0; q < 4; ++q) alts[n_alts].toks[q] = ctl->cur_alt1_toks[q];
      ++n_alts;
    }
    if (tas2 > 0 && ak2 > 0) {
      alts[n_alts].tas = tas2;
      alts[n_alts].tap = tap2;
      alts[n_alts].ak  = ak2;
      for (int32_t q = 0; q < 4; ++q) alts[n_alts].toks[q] = ctl->cur_alt2_toks[q];
      ++n_alts;
    }
    const int32_t sid_hd = ctl->slot_id;
    const int32_t hd_sid = (sid_hd >= 0 && sid_hd < strata::hyperdrive::kHdMaxSlots) ? sid_hd : 0;
    int32_t cur_streak = (hd_streak != nullptr) ? hd_streak->streak[hd_sid] : 0;
    const int32_t m_flags = (d_slot_spec_params != nullptr) ? d_slot_spec_params[0].think_mask_flags : 0;
    const float   c_bias  = (d_slot_spec_params != nullptr) ? d_slot_spec_params[0].think_close_bias : 0.0f;
    const int32_t ban_id  = (d_slot_spec_params != nullptr) ? d_slot_spec_params[0].ban_tok_id : -1;
    __shared__ strata::hyperdrive::HdCommitResult hd_res;
    {
      uint32_t* pr = reinterpret_cast<uint32_t*>(&hd_res);
      for (int32_t i = 0; i < static_cast<int32_t>(sizeof(hd_res) / sizeof(uint32_t)); ++i) pr[i] = 0u;
    }
    strata::hyperdrive::hd_verify_commit_single_tree(
        k_eff, eng_step_toks, hd_row_max_l, hd_row_argmax, hd_row_log_z, hd_row_draft_l,
        alts, n_alts, hd_alt_logits, hd_vocab,
        m_flags, c_bias, ban_id, nullptr, 0, 0, -1,
        hd_cfg, cur_streak, hd_tel, hd_res, hd_full_to_short, hd_v_short);
    if (hd_streak != nullptr) hd_streak->streak[hd_sid] = cur_streak;
    m_acc = hd_res.m_acc;
    for (int32_t j = 0; j < m_acc && j < 16; ++j) emitted[j] = hd_res.emitted[j];
    if (hd_res.alt_won != 0) {
      alt_won = true;
      win_tas = hd_res.win_tas;
      win_tap = hd_res.win_tap;
      ctl->tree_alt_wins += 1;
      if (win_tas == tas1 && tas1 > 0) ctl->tree_alt1_wins += 1;
      else if (win_tas == tas2 && tas2 > 0) ctl->tree_alt2_wins += 1;
    }
  } else if (lane == 0) {
    bool all_acc = true;
    for (int32_t j = 0; j < k_eff; ++j) {
      if (eng_ver_accepted[j] != 0) {
        emitted[j] = eng_step_toks[1 + j];
      } else {
        emitted[j] = eng_ver_corr_tok[j];
        m_acc = j + 1;
        all_acc = false;
        break;
      }
    }
    if (all_acc) {
      emitted[k_eff] = eng_ver_corr_tok[k_eff];
      m_acc = k_eff + 1;
    }
    // [LANE-C] 2F + [W8-B]: Exact Multi-Branch Sequoia Tree-DP Alt-Branch Win check (alt0 or alt1, 0.0 KL)!
    int32_t tas0 = 0, tap0 = 0, tas1 = 0, tap1 = 0, tas2 = 0, tap2 = 0;
    sdl_tree_unpack_tas4(ctl->cur_tree_alt_start, ctl->S, &tas0, &tap0, &tas1, &tap1, &tas2, &tap2);
    const int32_t ak = ctl->cur_alt_k, ak1 = ctl->cur_alt1_k, ak2 = ctl->cur_alt2_k;
    if (tas0 > 0 && ak > 0 && m_acc == (tap0 + 1) && emitted[tap0] == ctl->cur_alt_toks[0]) {
      alt_won = true;
      win_tas = tas0;
      win_tap = tap0;
      ctl->tree_alt_wins += 1;
      int32_t alt_acc = 0;
      while (alt_acc < ak - 1 && eng_ver_accepted[tas0 + alt_acc] != 0) {
        emitted[tap0 + 1 + alt_acc] = ctl->cur_alt_toks[alt_acc + 1];
        ++alt_acc;
      }
      emitted[tap0 + 1 + alt_acc] = eng_ver_corr_tok[tas0 + alt_acc];
      m_acc = tap0 + 2 + alt_acc;
    } else if (tas1 > 0 && ak1 > 0 && m_acc == (tap1 + 1) && emitted[tap1] == ctl->cur_alt1_toks[0]) {
      alt_won = true;
      win_tas = tas1;
      win_tap = tap1;
      ctl->tree_alt_wins  += 1;
      ctl->tree_alt1_wins += 1;
      int32_t alt_acc = 0;
      while (alt_acc < ak1 - 1 && eng_ver_accepted[tas1 + alt_acc] != 0) {
        emitted[tap1 + 1 + alt_acc] = ctl->cur_alt1_toks[alt_acc + 1];
        ++alt_acc;
      }
      emitted[tap1 + 1 + alt_acc] = eng_ver_corr_tok[tas1 + alt_acc];
      m_acc = tap1 + 2 + alt_acc;
    } else if (tas2 > 0 && ak2 > 0 && m_acc == (tap2 + 1) && emitted[tap2] == ctl->cur_alt2_toks[0]) {
      alt_won = true;
      win_tas = tas2;
      win_tap = tap2;
      ctl->tree_alt_wins  += 1;
      ctl->tree_alt2_wins += 1;
      int32_t alt_acc = 0;
      while (alt_acc < ak2 - 1 && eng_ver_accepted[tas2 + alt_acc] != 0) {
        emitted[tap2 + 1 + alt_acc] = ctl->cur_alt2_toks[alt_acc + 1];
        ++alt_acc;
      }
      emitted[tap2 + 1 + alt_acc] = eng_ver_corr_tok[tas2 + alt_acc];
      m_acc = tap2 + 2 + alt_acc;
    }
  }

  // Scalar state commit in lane 0 (zero divergence, __syncwarp() before warp-parallel OVL commit!)
  if (lane == 0) {
  // Advance deterministic per-round RNG seed on GPU for sampled loops!
  if (ctl->is_sampled != 0 && d_slot_spec_params != nullptr) {
    const uint64_t rseed = d_slot_spec_params[0].rng_seed;
    s_round_seed = rseed;
    const uint64_t next_seed = sampled_step_rng_seed(rseed);
    d_slot_spec_params[0].rng_seed = next_seed;
    ctl->final_rng_seed = next_seed;
  } else {
    s_round_seed = 0ULL;
  }

  // 2. Truncate on mid-round EOS, </think> (248069 when ban_in_think / stop_on_think_close armed), or remaining budget!
  const bool stop_on_think_close = ((ctl->think_mask_flags & (4 | 16)) != 0);
  bool hit_eos = false;
  bool hit_think_close = false;
  for (int32_t j = 0; j < m_acc; ++j) {
    const int32_t et = emitted[j];
    if (sdl_is_eos(ctl, et)) {
      m_acc = j + 1;
      hit_eos = true;
      break;
    }
    if (stop_on_think_close && et == 248069) {
      m_acc = j + 1;
      hit_think_close = true;
      break;
    }
  }

  // Premature-EOS guard substitution (100% bit-exact on round 0; later rounds stop burst so host re-checks!)
  if (hit_eos && !ctl->ignore_eos && ctl->block_premature_eos && ctl->rounds_done == 0) {
    const int32_t src_row = (alt_won && m_acc > win_tap + 1) ? (win_tas + m_acc - (win_tap + 2)) : (m_acc - 1);
    int32_t alt = eng_ver_noeos_tok[src_row];
    if (use_blk_ver && eng_ver_p_nkeep[src_row] > 0) {
      const int32_t nk_l = eng_ver_p_nkeep[src_row];
      const int32_t* pids_l = eng_ver_p_ids + static_cast<size_t>(src_row) * 128;
      for (int32_t k = 0; k < nk_l; ++k) {
        if (!sdl_is_eos(ctl, pids_l[k])) { alt = pids_l[k]; break; }
      }
    }
    if (alt >= 0) {
      emitted[m_acc - 1] = alt;
      hit_eos = false;
      ctl->eos_guard_saves += 1;
    }
  }

  const int32_t rem = ctl->budget - ctl->gen_cnt;
  bool hit_budget = false;
  if (m_acc >= rem) {
    m_acc = (rem > 0) ? rem : 1;
    hit_budget = true;
  }

  // [W8-B] Pack ONLY the single winning branch into rb_alt_start -> ALL rollback/deferred-GDN kernels work unchanged!
  const bool use_alt_rb = (alt_won && m_acc > (win_tap + 1));
  ctl->rb_alt_start = use_alt_rb ? ((win_tas & 0xFFFF) | ((win_tap & 0xFF) << 16)) : 0;
  ctl->rb_alt_cnt   = use_alt_rb ? (m_acc - (win_tap + 1)) : 0;

  // 3. Append committed tokens & advance rolling PLE history by the m_acc forwarded input tokens!
  for (int32_t j = 0; j < m_acc; ++j) {
    d_gen_ids[ctl->gen_cnt + j] = emitted[j];
    const int32_t src_idx = (use_alt_rb && j > win_tap) ? (win_tas + j - (win_tap + 1)) : j;
    const int32_t fwd_tok = eng_step_toks[src_idx];
    for (int k = 7; k >= 1; --k) ctl->ple_hist[k] = ctl->ple_hist[k - 1];
    ctl->ple_hist[0] = fwd_tok;
    if (ctl->ple_hist_len < 8) ctl->ple_hist_len += 1;
  }
  // [W7-A] Push every newly committed token (accepted drafts + bonus/correction) into per-slot GPU history ring (0 host sync!)
  const int32_t sid = ctl->slot_id;
  if (d_sdl_hist_toks != nullptr && d_sdl_hist_len != nullptr && sid >= 0 && sid < dyn_slot_cap) {
    int32_t* hring = d_sdl_hist_toks + static_cast<size_t>(sid) * kSdlHistCap;
    int32_t hlen = d_sdl_hist_len[sid];
    if (hlen < 0) hlen = 0;
    for (int32_t j = 0; j < m_acc; ++j) {
      hring[(hlen + j) & kSdlHistMask] = emitted[j];
    }
    d_sdl_hist_len[sid] = hlen + m_acc;
  }
  ctl->gen_cnt         += m_acc;
  ctl->rounds_done     += 1;
  ctl->drafts_offered  += (k_eff + ctl->cur_alt_k + ctl->cur_alt1_k + ctl->cur_alt2_k);
  ctl->drafts_accepted += (m_acc - 1);
  // [LANE-C] 2F: Always update live EMA acceptance & publish to DFlash2 Sequoia Tree-DP!
  {
    const float obs_acc = static_cast<float>(m_acc - 1);
    ctl->ema_acc = (ctl->adaptive_k_en == 1)
                       ? (0.65f * ctl->ema_acc + 0.35f * obs_acc)
                       : (0.80f * ctl->ema_acc + 0.20f * obs_acc);
    if (ctl->adaptive_k_en == 1 && ctl->use_small_k != 0) {
      ctl->small_k_rounds += 1;
      // Full 4/4 accept in K=3 mode immediately probes back up to K=7 on next round!
      if (m_acc >= 4) ctl->ema_acc = fmaxf(ctl->ema_acc + 0.70f, 2.85f);
    } else if (ctl->adaptive_k_en == 2 && ctl->adapt2_s4_ema > 0.0f &&
               ctl->S == 4 && ctl->draft_k == 3 && m_acc >= 4) {
      // [v17.3] Full 4/4 accept in adapt2 S=4 mode probes S=8 on next round (drops back in 1 round if obs <= 1)!
      ctl->ema_acc = fmaxf(ctl->ema_acc, ctl->adapt2_s4_ema + 0.18f);
    }
    if (df2_b_ema_acc != nullptr) df2_b_ema_acc[0] = ctl->ema_acc;
    // [Wave 13-A / Wave 14-B] Live per-round calibrated sampled p_min update driven by F_{-1}-measurable ema_acc & in_thinking (0.0 KL!)
    if (ctl->is_sampled != 0 && ctl->sampled_turbo_en != 0 &&
        df2_b_p_min != nullptr && d_slot_spec_params != nullptr) {
      const float new_pm = compute_sampled_p_min(
          ctl->sampled_greedy_p_min, d_slot_spec_params[0].temp, ctl->ema_acc,
          (ctl->k_big > 0) ? ctl->k_big : ctl->draft_k,
          ctl->sampled_pmin_base, ctl->sampled_pmin_explicit != 0,
          ctl->sampled_hd_lenient_en != 0,
          (ctl->think_mask_flags & 16) != 0,
          ctl->sampled_think_pmin,
          ctl->sampled_pmin_explicit == 2);
      ctl->p_min = new_pm;
      df2_b_p_min[0] = new_pm;
    }
  }

  // [LANE-C] 2C: Online W2 Z-Calibration (exact shortlist coverage vs verified full-vocab target p_i!)
  // Strictly 0.0 KL: only adjusts next round's drafter proposal temperature/top-p; target verify is exact.
  if (ctl->is_sampled != 0 && ctl->zcal_en != 0 &&
      eng_ver_p_ids != nullptr && eng_ver_p_probs != nullptr &&
      eng_ver_p_nkeep != nullptr && eng_ver_row_q_ids != nullptr) {
    const int32_t n_obs_rows = (m_acc < k_eff) ? m_acc : k_eff;
    float rho_sum = 0.0f;
    int32_t rho_cnt = 0;
    for (int32_t ri = 0; ri < n_obs_rows; ++ri) {
      const int32_t nk = eng_ver_p_nkeep[ri];
      if (nk <= 0) continue;
      const int32_t* pids = eng_ver_p_ids + static_cast<size_t>(ri) * 128;
      const float*   pprs = eng_ver_p_probs + static_cast<size_t>(ri) * 128;
      const int32_t* qids = eng_ver_row_q_ids + static_cast<size_t>(ri) * kSpecMaxQSupport;
      float p_in_q = 0.0f;
      for (int32_t pk = 0; pk < nk; ++pk) {
        const int32_t tid_p = pids[pk];
        for (int32_t qk = 0; qk < kSpecMaxQSupport; ++qk) {
          const int32_t tid_q = qids[qk];
          if (tid_q < 0) break;
          if (tid_q == tid_p) { p_in_q += pprs[pk]; break; }
        }
      }
      const float m_short = fminf(fmaxf(p_in_q, 0.25f), 1.0f);
      rho_sum += (1.0f / m_short);
      rho_cnt += 1;
    }
    if (rho_cnt > 0) {
      const float rho_obs = fminf(fmaxf(rho_sum / static_cast<float>(rho_cnt), 1.0f), 4.0f);
      ctl->z_ratio_ema = 0.85f * ctl->z_ratio_ema + 0.15f * rho_obs;
    }
    if (df2_b_z_ratio_ema != nullptr) df2_b_z_ratio_ema[0] = ctl->z_ratio_ema;
  }

  const int32_t pos0     = ctl->cur_pos0;
  const int32_t next_tok = emitted[m_acc - 1];
  const int32_t next_pos = pos0 + m_acc;
  ctl->last_tok  = next_tok;
  ctl->final_pos = next_pos;

  // 4. Populate GDN rollback count & masked DFlash2 KV-inject indices
  eng_b_m_acc[0] = m_acc;
  for (int32_t j = 0; j < inj_pad; ++j) {
    if (j < m_acc) {
      df2_b_inj_src_idx[j] = (use_alt_rb && j > win_tap) ? (win_tas + j - (win_tap + 1)) : j;
      df2_b_inj_slot_id[j] = sid;
      df2_b_inj_pos[j]     = pos0 + j;
    } else {
      df2_b_inj_src_idx[j] = 0;
      df2_b_inj_slot_id[j] = -1;
      df2_b_inj_pos[j]     = 0;
    }
  }
  df2_b_anchor_tok[0] = next_tok;
  df2_b_pos0[0]       = next_pos;

  // 5. Decide whether to continue the on-device WHILE loop
  const bool stop_eos = (hit_eos && !ctl->ignore_eos);
  const int32_t max_s = (ctl->k_big > 0) ? (ctl->k_big + 1) : ctl->S;
  const bool stop_ctx = (next_pos + max_s + 2 >= ctl->max_context);
  const bool more = (!stop_eos && !hit_think_close && !hit_budget && !stop_ctx &&
                     ctl->rounds_done < ctl->max_rounds && ctl->gen_cnt < ctl->budget);
  if (!more) {
    if (stop_eos)             ctl->stop_reason = 1;
    else if (hit_budget)      ctl->stop_reason = 2;
    else if (hit_think_close) ctl->stop_reason = 3;
    else if (stop_ctx)        ctl->stop_reason = 4;
    else                      ctl->stop_reason = 0;
  }
  s_more = more ? 1u : 0u;

  // [M9-A3] + [Wave 13-A] + [v16] + [v17 C1] Warp-Parallel Overlapped Speculative Next-Round Draft Resolution
  // Supports Mode 0 (full-main accept, shift=1), Mode 1 (r2_j landing, shift=0 -> ALL 7 survive!),
  // and Mode 2 (alt0 full-accept, shift=1), strictly 0.000000 KL!
  s_ovl_hit = 0;
  s_ovl_nv_next = 0;
  s_ovl_alt_nch = 0;
  s_ovl_shift = 1;
  if (d_ovl_active != nullptr) {
    const int32_t was_active = *d_ovl_active;
    *d_ovl_active = 0;  // ALWAYS clear so stale active flag can NEVER carry into next round!
    if (was_active != 0) {
      const int32_t spec_k   = (d_ovl_spec_k_eff != nullptr) ? *d_ovl_spec_k_eff : -1;
      const int32_t ovl_p0   = (d_ovl_pos0 != nullptr) ? *d_ovl_pos0 : -1;
      int32_t       ovl_nv   = (d_ovl_n_valid != nullptr) ? *d_ovl_n_valid : 0;
      if (ovl_nv > kDf2MaxBlock - 1) ovl_nv = kDf2MaxBlock - 1;
      const int32_t ovl_mode = ctl->ovl_mode;
      const bool ovl_q_ready =
          (ctl->is_sampled == 0) ||
          (d_ovl_draft_q != nullptr && d_ovl_q_ids != nullptr && d_ovl_q_probs != nullptr &&
           df2_b_draft_q != nullptr && df2_b_q_ids != nullptr && df2_b_q_probs != nullptr);
      bool matched = false;
      int32_t ovl_shift = 1;
      if (more && ovl_q_ready && d_ovl_drafts_out != nullptr &&
          df2_b_drafts_out != nullptr && df2_b_n_valid != nullptr) {
        if (ovl_mode == 0) {
          matched = (!alt_won && spec_k >= 3 && m_acc == (spec_k + 1) &&
                     next_pos == (ovl_p0 + 1) && ovl_nv >= 3 && d_ovl_drafts_out[0] == next_tok);
          ovl_shift = 1;
        } else if (ovl_mode == 1) {
          // Exact rank-2 landing hit: anchor == r2_j == next_tok at exact next_pos == ovl_p0 -> shift=0 (ALL 7 survive!)
          matched = (!alt_won && ctl->ovl_target_m_acc >= 1 && m_acc == ctl->ovl_target_m_acc &&
                     next_tok == ctl->ovl_target_tok && next_pos == ovl_p0 && ovl_nv >= 2);
          ovl_shift = 0;
        } else if (ovl_mode == 2) {
          // Exact alt0 full-accept hit: win_tas == tas0, bonus match d_ovl_drafts_out[0] == next_tok -> shift=1
          matched = (alt_won && win_tas == ctl->ovl_target_tok && ctl->ovl_target_m_acc >= 2 &&
                     m_acc == ctl->ovl_target_m_acc && next_pos == (ovl_p0 + 1) &&
                     ovl_nv >= 3 && d_ovl_drafts_out[0] == next_tok);
          ovl_shift = 1;
        }
      }
      if (matched) {
        int32_t nv_next = ovl_nv - ovl_shift;
        const int32_t k_cap = (ctl->k_big > 0 && ctl->k_big < kDf2MaxBlock) ? ctl->k_big : (kDf2MaxBlock - 1);
        const int32_t max_src_nv = (kDf2MaxBlock - 1) - ovl_shift;
        if (nv_next > k_cap) nv_next = k_cap;
        if (nv_next > max_src_nv) nv_next = max_src_nv;
        s_ovl_hit = 1;
        s_ovl_nv_next = nv_next;
        s_ovl_shift = ovl_shift;
        if (ctl->is_sampled != 0 && d_slot_spec_params != nullptr) {
          // Sync to the exact domain-separated seed prepared by k_sampled_ovl_prep_slot_params(cur_round_seed, r)
          // (verifier indices 0..31 / 99991 / 99992 are strictly disjoint from drafter indices 1024..1073 -> 0.0 KL!).
          const uint64_t ovl_seed_sync = sampled_ovl_next_seed(s_round_seed, ctl->rounds_done - 1);
          d_slot_spec_params[0].rng_seed = ovl_seed_sync;
          ctl->final_rng_seed = ovl_seed_sync;
        }
        df2_b_n_valid[0] = nv_next;
        // [v16 + v17 C1] Preserve disjoint OVL alt0 branch (shifted tap_ovl - ovl_shift -> next_tap)!
        int32_t keep_ak = 0;
        if (d_ovl_alt_drafts != nullptr && d_ovl_alt_k != nullptr &&
            df2_b_alt_drafts != nullptr && df2_b_alt_k != nullptr) {
          const int32_t raw_ak   = d_ovl_alt_k[0];
          const int32_t raw_tap  = d_ovl_alt_drafts[2];
          const int32_t next_tap = raw_tap - ovl_shift;
          const int32_t tree_k_cap = (ctl->wide_tree_s16_en != 0) ? kSdlMaxExtK : k_cap;
          const bool tap_mode_ok = (next_tap == 0) || (ctl->tree_spec_big >= 3);
          const bool alt_q_ok =
              (ctl->is_sampled == 0) || (raw_ak <= 1) ||
              (d_ovl_alt_draft_q != nullptr && d_ovl_alt_q_ids != nullptr && d_ovl_alt_q_probs != nullptr &&
               df2_b_alt_draft_q != nullptr && df2_b_alt_q_ids != nullptr && df2_b_alt_q_probs != nullptr);
          if (raw_ak >= 1 && raw_ak <= 3 && next_tap >= 0 && next_tap < nv_next &&
              (nv_next + raw_ak) <= tree_k_cap && tap_mode_ok && alt_q_ok &&
              d_ovl_alt_drafts[0] != d_ovl_drafts_out[ovl_shift + next_tap]) {
            df2_b_alt_drafts[0] = d_ovl_alt_drafts[0];
            df2_b_alt_drafts[1] = d_ovl_alt_drafts[1];
            df2_b_alt_drafts[2] = next_tap;
            df2_b_alt_drafts[3] = d_ovl_alt_drafts[3];
            keep_ak = raw_ak;
            s_ovl_alt_nch = (raw_ak > 1) ? (raw_ak - 1) : 0;
          }
        }
        if (df2_b_alt_k  != nullptr) df2_b_alt_k[0]  = keep_ak;
        if (df2_b_alt1_k != nullptr) df2_b_alt1_k[0] = 0;
        if (df2_b_alt2_k != nullptr) df2_b_alt2_k[0] = 0;
        ctl->ovl_hits += 1;
        if (ovl_mode != 0) ctl->ovl_map_hits += 1;
      } else {
        ctl->ovl_misses += 1;
      }
    }
  }
  ctl->ovl_hit = s_ovl_hit;
  }  // end if (lane == 0)
  __syncwarp();

  // Warp-parallel OVL HIT draft & q table commit (supports shift=1 for Mode 0/2 and shift=0 for Mode 1!)
  if (s_ovl_hit != 0) {
    const int32_t nv_next = s_ovl_nv_next;
    const int32_t shift   = s_ovl_shift;
    if (lane < nv_next && df2_b_drafts_out != nullptr && d_ovl_drafts_out != nullptr) {
      df2_b_drafts_out[lane] = d_ovl_drafts_out[shift + lane];
    }
    if (ctl->is_sampled == 0) {
      if (shift != 0) {
        if (df2_b_draft_q != nullptr) {
          // Race-free in-place shift across 32 lanes via dead SMEM s_qpr (0 extra live regs).
          if (lane < nv_next) s_qpr[lane] = df2_b_draft_q[1 + lane];
          __syncwarp();
          if (lane < nv_next) df2_b_draft_q[lane] = s_qpr[lane];
        }
        if (df2_b_q_ids != nullptr && df2_b_q_probs != nullptr) {
          // Shift greedy top-2 metadata (cols 0..1) in-place via dead SMEM s_qid/s_qpr (nv_next <= 15 -> 2*nv_next <= 30 < 64).
          if (lane < nv_next) {
            const size_t sb = static_cast<size_t>(1 + lane) * kDf2MaxTopK;
            s_qid[2 * lane + 0] = df2_b_q_ids[sb + 0];
            s_qid[2 * lane + 1] = df2_b_q_ids[sb + 1];
            s_qpr[2 * lane + 0] = df2_b_q_probs[sb + 0];
            s_qpr[2 * lane + 1] = df2_b_q_probs[sb + 1];
          }
          __syncwarp();
          if (lane < nv_next) {
            const size_t db = static_cast<size_t>(lane) * kDf2MaxTopK;
            df2_b_q_ids[db + 0]   = s_qid[2 * lane + 0];
            df2_b_q_ids[db + 1]   = s_qid[2 * lane + 1];
            df2_b_q_probs[db + 0] = s_qpr[2 * lane + 0];
            df2_b_q_probs[db + 1] = s_qpr[2 * lane + 1];
          }
        }
      }
    } else {
      sdl_sampled_ovl_commit_q_warp(
          nv_next, shift, d_ovl_draft_q, d_ovl_q_ids, d_ovl_q_probs,
          df2_b_draft_q, df2_b_q_ids, df2_b_q_probs, kDf2MaxTopK);
      const int32_t alt_nch = s_ovl_alt_nch;
      if (alt_nch > 0) {
        sampled_ovl_commit_alt_q_warp(
            alt_nch, d_ovl_alt_draft_q, d_ovl_alt_q_ids, d_ovl_alt_q_probs,
            df2_b_alt_draft_q, df2_b_alt_q_ids, df2_b_alt_q_probs, kDf2MaxTopK);
      }
    }
  }
  // Publish graph conditional handles as disjoint pure tail calls (zero caller-save stack frame!).
  __syncwarp();
  if (lane == 0) {
    sdl_set_cond(h_loop, s_more);
  } else if (lane == 1 && has_ovl_handle != 0) {
    sdl_set_cond(h_need_draft, (s_ovl_hit != 0) ? 0u : 1u);
  }
}

// =============================================================================
// Wave-A Idea #3B: Batched B=2..8 On-Device Conditional Graph Speculative Loop
// =============================================================================
__global__ __launch_bounds__(32)
void k_bsdl_seed(
    BatchSpecDevLoopCtl* __restrict__ ctl,
    int32_t* __restrict__ eng_b_slot_ids,
    int32_t* __restrict__ df2_b_slot_ids,
    int32_t* __restrict__ df2_b_anchor_tok,
    int32_t* __restrict__ df2_b_pos0,
    float*   __restrict__ df2_b_p_min,
    SdlCondHandle h_loop,
    const uint8_t* __restrict__ w2_in_shortlist,
    int32_t                     vocab_size,
    int32_t                     dyn_slot_cap,
    int32_t*       __restrict__ d_dyn_ctx_ids,
    int32_t*       __restrict__ d_dyn_ctx_cnt,
    int32_t*       __restrict__ d_dyn_ctx_cursor,
    int32_t*       __restrict__ d_sdl_hist_toks,
    int32_t*       __restrict__ d_sdl_hist_len,
    const GalaxyDynPMinSlot* __restrict__ d_dyn_pmin_slots = nullptr,
    int32_t        dyn_pmin_cap = 0) {
  const int32_t B = ctl->B;
  if (threadIdx.x == 0) {
    bool go = (ctl->max_rounds > 0 && B >= 2);
    ctl->rounds_done = 0;
    ctl->drafts_offered = 0;
    ctl->drafts_accepted = 0;
    ctl->sfx_ext_slots = 0;
    for (int32_t b = 0; b < B; ++b) {
      eng_b_slot_ids[b]   = ctl->slot_id[b];
      df2_b_slot_ids[b]   = ctl->slot_id[b];
      df2_b_anchor_tok[b] = ctl->cur_tok[b];
      df2_b_pos0[b]       = ctl->pos0[b];
      ctl->verify_s[b]    = ctl->S;
      if (d_dyn_pmin_slots != nullptr && ctl->slot_id[b] >= 0 && ctl->slot_id[b] < dyn_pmin_cap &&
          d_dyn_pmin_slots[ctl->slot_id[b]].enabled != 0u) {
        df2_b_p_min[b] = d_dyn_pmin_slots[ctl->slot_id[b]].eff_p_min;
      } else {
        df2_b_p_min[b] = ctl->p_min[b];
      }
      ctl->gen_cnt[b]         = 0;
      ctl->eos_guard_saves[b] = 0;
      ctl->last_tok[b]        = ctl->cur_tok[b];
      ctl->final_pos[b]       = ctl->pos0[b];
      if (d_sdl_hist_toks != nullptr && d_sdl_hist_len != nullptr) {
        const int32_t sid = ctl->slot_id[b];
        if (sid >= 0 && sid < dyn_slot_cap && ctl->cur_tok[b] >= 0) {
          int32_t* hring = d_sdl_hist_toks + static_cast<size_t>(sid) * kSdlHistCap;
          int32_t hlen = d_sdl_hist_len[sid];
          if (hlen < 0) hlen = 0;
          if (hlen <= ctl->pos0[b]) {
            hring[hlen & kSdlHistMask] = ctl->cur_tok[b];
            d_sdl_hist_len[sid] = hlen + 1;
          } else if (hlen == ctl->pos0[b] + 1) {
            hring[(hlen - 1) & kSdlHistMask] = ctl->cur_tok[b];
          }
        }
      }
      if (ctl->budget[b] <= 0 || (ctl->pos0[b] + ctl->S + 2 >= ctl->max_context)) go = false;
    }
    sdl_set_cond(h_loop, go ? 1u : 0u);
  }
  // [W6-A] Seed initial anchor tokens into per-slot dynamic conversation shortlists (1 warp, 0 host sync!)
  __syncwarp();
  if (w2_in_shortlist != nullptr && d_dyn_ctx_ids != nullptr &&
      d_dyn_ctx_cnt != nullptr && d_dyn_ctx_cursor != nullptr) {
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = ctl->slot_id[b];
      if (sid >= 0 && sid < dyn_slot_cap) {
        df2_dyn_ctx_insert_warp(
            d_dyn_ctx_ids + static_cast<size_t>(sid) * kDf2DynCtxMax,
            d_dyn_ctx_cnt + sid,
            d_dyn_ctx_cursor + sid,
            w2_in_shortlist, vocab_size, ctl->cur_tok[b], kDf2DynCtxMax);
      }
    }
  }
}

// [W8-B] Per-Slot Batched On-Device GPU Ring-Buffer Suffix Extension (B CTAs x 256 threads, ~5 us!)
// Strictly per-slot: CTA b reads ONLY slot_id[b]'s own 4,096-token ring buffer -> ZERO cross-slot leakage, 0.0 KL!
// Extends DFlash2 drafts up to ctl->draft_k (already-paid uniform verify bucket S = draft_k + 1) on >=5-tok matches.
__global__ __launch_bounds__(256)
void k_bsdl_gpu_suffix_extend(
    BatchSpecDevLoopCtl* __restrict__ ctl,
    const int32_t*       __restrict__ df2_b_anchor_tok,
    int32_t*             __restrict__ df2_b_drafts_out,
    int32_t*             __restrict__ df2_b_n_valid,
    const int32_t*       __restrict__ d_sdl_hist_toks,
    const int32_t*       __restrict__ d_sdl_hist_len,
    int32_t              slot_cap) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= ctl->B || ctl->batch_gpu_suffix_en == 0) return;

  __shared__ int32_t s_hist[kSdlHistCap];  // 16 KiB per-slot linearized chronological history
  __shared__ int32_t s_drafts[kDf2MaxBlock];
  __shared__ int32_t s_aq[kSdlMaxQ];
  __shared__ int32_t s_tq[kSdlMaxQ];
  __shared__ int32_t s_can_run;
  __shared__ int32_t s_win_len;
  __shared__ int32_t s_base;
  __shared__ int32_t s_nv;
  __shared__ int32_t s_cap_k;
  __shared__ int32_t s_anchor;
  __shared__ int32_t s_aq_len;
  __shared__ int32_t s_tq_len;
  __shared__ unsigned long long s_warp_t[8];
  __shared__ unsigned long long s_warp_a[8];

  const int tid = static_cast<int>(threadIdx.x);
  const int32_t sid = ctl->slot_id[b];
  if (tid == 0) {
    int32_t cap_k = ctl->draft_k;
    if (cap_k >= kDf2MaxBlock) cap_k = kDf2MaxBlock - 1;
    if (cap_k < 0) cap_k = 0;
    int32_t nv = (df2_b_n_valid != nullptr) ? df2_b_n_valid[b] : cap_k;
    if (nv < 0) nv = 0;
    if (nv > cap_k) nv = cap_k;
    const int32_t anchor = df2_b_anchor_tok[b];
    const int32_t d0 = b * kDf2MaxBlock;
    for (int32_t j = 0; j < nv; ++j) s_drafts[j] = df2_b_drafts_out[d0 + j];

    int32_t hlen = 0;
    if (nv < cap_k && d_sdl_hist_toks != nullptr && d_sdl_hist_len != nullptr &&
        sid >= 0 && sid < slot_cap) {
      hlen = d_sdl_hist_len[sid];
    }
    if (hlen < 0) hlen = 0;
    const int32_t win_len = (hlen > kSdlHistCap) ? kSdlHistCap : hlen;
    s_can_run = (nv < cap_k && win_len >= 8) ? 1 : 0;
    s_win_len = win_len;
    s_base    = hlen - win_len;
    s_nv      = nv;
    s_cap_k   = cap_k;
    s_anchor  = anchor;
  }
  __syncthreads();
  if (s_can_run == 0) return;

  const int32_t win_len = s_win_len;
  const int32_t base    = s_base;
  const int32_t* ring   = d_sdl_hist_toks + static_cast<size_t>(sid) * kSdlHistCap;
  for (int32_t i = tid; i < win_len; i += 256) {
    s_hist[i] = ring[(base + i) & kSdlHistMask];
  }
  __syncthreads();

  if (tid == 0) {
    if (s_hist[win_len - 1] != s_anchor) {
      s_can_run = 0;
    } else {
      const int32_t aq_len = (win_len < kSdlMaxQ) ? win_len : kSdlMaxQ;
      s_aq_len = aq_len;
      for (int32_t j = 0; j < aq_len; ++j) s_aq[j] = s_hist[win_len - aq_len + j];
      const int32_t nv = s_nv;
      if (nv >= 1 && nv < s_cap_k) {
        const int32_t tot_q = win_len + nv;
        const int32_t tq_len = (tot_q < kSdlMaxQ) ? tot_q : kSdlMaxQ;
        s_tq_len = tq_len;
        const int32_t n_from_hist = (tq_len > nv) ? (tq_len - nv) : 0;
        for (int32_t j = 0; j < n_from_hist; ++j) s_tq[j] = s_hist[win_len - n_from_hist + j];
        const int32_t d_off = nv - (tq_len - n_from_hist);
        for (int32_t j = 0; j < tq_len - n_from_hist; ++j) s_tq[n_from_hist + j] = s_drafts[d_off + j];
      } else {
        s_tq_len = 0;
      }
    }
  }
  __syncthreads();
  if (s_can_run == 0) return;

  const int32_t nv       = s_nv;
  const int32_t cap_k    = s_cap_k;
  const int32_t aq_len   = s_aq_len;
  const int32_t tq_len   = s_tq_len;
  const int32_t aq_last  = s_aq[aq_len - 1];
  const int32_t tq_last  = (tq_len > 0) ? s_tq[tq_len - 1] : -1;
  const bool do_tail     = (nv >= 1 && nv < cap_k && tq_len >= 5);
  const bool do_anchor   = (nv <= 3 && aq_len >= 5);
  const int32_t d0_guard = (nv > 0) ? s_drafts[0] : -1;

  unsigned long long best_t_sc = 0ULL;
  unsigned long long best_a_sc = 0ULL;
  const int32_t scan_lim = win_len - 1;  // strictly < win_len - 1 => avail >= 1, never self-matches anchor!
  for (int32_t e = tid; e < scan_lim; e += 256) {
    const int32_t tok_e = s_hist[e];
    const int32_t avail = scan_lim - e;

    // Mode 1: Tail Extension (extends past DFlash2's nv-token chain up to cap_k on >=5-tok verbatim match!)
    if (do_tail && tok_e == tq_last) {
      int32_t ml = 1;
      const int32_t ml_lim = (tq_len < (e + 1)) ? tq_len : (e + 1);
      while (ml < ml_lim && s_hist[e - ml] == s_tq[tq_len - 1 - ml]) ++ml;
      if (ml >= 5) {
        const int32_t max_add = cap_k - nv;
        const int32_t add = (avail < max_add) ? avail : max_add;
        if (add > 0) {
          const unsigned long long sc =
              (static_cast<unsigned long long>(ml) << 24) |
              (static_cast<unsigned long long>(add) << 16) |
              static_cast<unsigned long long>(e);
          if (sc > best_t_sc) best_t_sc = sc;
        }
      }
    }

    // Mode 2: Anchor-Direct Rescue (rescues early DFlash2 cutoff nv <= 3 on >=5-tok match with d0_guard!)
    if (do_anchor && avail > nv && tok_e == aq_last) {
      int32_t aml = 1;
      const int32_t aml_lim = (aq_len < (e + 1)) ? aq_len : (e + 1);
      while (aml < aml_lim && s_hist[e - aml] == s_aq[aq_len - 1 - aml]) ++aml;
      if (aml >= 5) {
        const int32_t a_new_nv = (avail < cap_k) ? avail : cap_k;
        if (a_new_nv > nv && (nv == 0 || s_hist[e + 1] == d0_guard)) {
          const unsigned long long asc =
              (static_cast<unsigned long long>(aml) << 24) |
              (static_cast<unsigned long long>(a_new_nv) << 16) |
              static_cast<unsigned long long>(e);
          if (asc > best_a_sc) best_a_sc = asc;
        }
      }
    }
  }

  for (int off = 16; off > 0; off >>= 1) {
    const unsigned long long ot = __shfl_down_sync(0xFFFFFFFFu, best_t_sc, off);
    const unsigned long long oa = __shfl_down_sync(0xFFFFFFFFu, best_a_sc, off);
    if (ot > best_t_sc) best_t_sc = ot;
    if (oa > best_a_sc) best_a_sc = oa;
  }
  const int wid = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
    s_warp_t[wid] = best_t_sc;
    s_warp_a[wid] = best_a_sc;
  }
  __syncthreads();

  if (tid == 0) {
    unsigned long long g_t = 0ULL;
    unsigned long long g_a = 0ULL;
    for (int w = 0; w < 8; ++w) {
      if (s_warp_t[w] > g_t) g_t = s_warp_t[w];
      if (s_warp_a[w] > g_a) g_a = s_warp_a[w];
    }
    const bool t_valid = (g_t != 0ULL);
    const int32_t t_e      = static_cast<int32_t>(g_t & 0xFFFFULL);
    const int32_t t_add    = static_cast<int32_t>((g_t >> 16) & 0xFFULL);
    const int32_t t_new_nv = t_valid ? (nv + t_add) : nv;

    const bool a_valid = (g_a != 0ULL);
    const int32_t a_e      = static_cast<int32_t>(g_a & 0xFFFFULL);
    const int32_t a_new_nv = a_valid ? static_cast<int32_t>((g_a >> 16) & 0xFFULL) : nv;

    const int32_t d0 = b * kDf2MaxBlock;
    if (t_valid && (!a_valid || t_new_nv >= a_new_nv)) {
      for (int32_t j = 0; j < t_add; ++j) df2_b_drafts_out[d0 + nv + j] = s_hist[t_e + 1 + j];
      df2_b_n_valid[b] = t_new_nv;
      atomicAdd(&ctl->sfx_ext_slots, 1);
    } else if (a_valid) {
      for (int32_t j = 0; j < a_new_nv; ++j) df2_b_drafts_out[d0 + j] = s_hist[a_e + 1 + j];
      df2_b_n_valid[b] = a_new_nv;
      atomicAdd(&ctl->sfx_ext_slots, 1);
    }
  }
}

__global__ __launch_bounds__(32)
void k_bsdl_prep_verify(
    BatchSpecDevLoopCtl* __restrict__ ctl,
    const int32_t* __restrict__ df2_b_anchor_tok,
    const int32_t* __restrict__ df2_b_pos0,
    const int32_t* __restrict__ df2_b_drafts_out,
    const int32_t* __restrict__ df2_b_n_valid,
    int32_t*       __restrict__ eng_b_pos,
    int32_t*       __restrict__ eng_step_toks,
    int32_t*       __restrict__ eng_ver_row_draft_tok) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (threadIdx.x != 0 || b >= ctl->B) return;
  const int32_t K = ctl->draft_k;
  const int32_t S = ctl->S;
  const int32_t anchor = df2_b_anchor_tok[b];
  const int32_t pos    = df2_b_pos0[b];
  int32_t nv = df2_b_n_valid[b];
  if (nv < 0) nv = 0;
  if (nv > K) nv = K;
  const int32_t m0 = b * S;
  const int32_t d0 = b * kDf2MaxBlock;
  eng_b_pos[b] = pos;
  eng_step_toks[m0] = anchor;
  for (int32_t j = 0; j < S; ++j) eng_ver_row_draft_tok[m0 + j] = -1;
  for (int32_t j = 0; j < K; ++j) {
    const int32_t dt = (j < nv) ? df2_b_drafts_out[d0 + j] : anchor;
    eng_step_toks[m0 + 1 + j] = dt;
    if (j < nv) eng_ver_row_draft_tok[m0 + j] = dt;
  }
  ctl->cur_k_eff[b] = nv;
  ctl->cur_pos0[b]  = pos;
}

__global__ __launch_bounds__(512, 2)
void k_bsdl_ple_lookup_batch(
    const int32_t*             __restrict__ d_step_toks,
    const BatchSpecDevLoopCtl* __restrict__ ctl,
    const DevLoopPleCfg*       __restrict__ pcfg,
    const uint8_t*             __restrict__ d_ple_table,
    float*                     __restrict__ d_ple_emb) {
  const int S_chk = ctl->S;
  if (S_chk <= 0 || static_cast<int>(blockIdx.x) >= ctl->B * S_chk) return;
  __shared__ uint64_t s_rows[32];
  __shared__ uint64_t s_mixed[8];

  // Pass 1 (lane 0): incremental N-gram XOR hash directly into s_mixed[] (zero ctx[8] local array!).
  if (threadIdx.x == 0) {
    const int m = static_cast<int>(blockIdx.x);
    const int S = ctl->S;
    int bi = 0;
    int s_tok = m;
    #pragma unroll 1
    while (s_tok >= S) {
      s_tok -= S;
      ++bi;
    }
    const int n_gram = (pcfg->ngram_size <= 8) ? pcfg->ngram_size : 8;
    const int64_t eos = static_cast<int64_t>(pcfg->eos_token_id);
    const int m0 = bi * S;
    uint64_t mixed = static_cast<uint64_t>(static_cast<int64_t>(d_step_toks[m])) * pcfg->multipliers[0];
    bool cut = false;
    const int hlen = ctl->ple_hist_len[bi];
    #pragma unroll 1
    for (int d = 1; d < n_gram; ++d) {
      int32_t prev_t = -1;
      if (!cut) {
        if (d <= s_tok) {
          prev_t = d_step_toks[m0 + (s_tok - d)];
        } else {
          const int h_idx = d - s_tok - 1;
          prev_t = (h_idx < hlen) ? ctl->ple_hist[bi][h_idx] : -1;
        }
      }
      cut = cut || (prev_t < 0) || (prev_t == eos);
      const int64_t ctx_d = cut ? eos : static_cast<int64_t>(prev_t);
      mixed ^= static_cast<uint64_t>(ctx_d) * pcfg->multipliers[d];
      s_mixed[d - 1] = mixed;
    }
  }
  __syncthreads();

  // Pass 2: parallel per-head low-reg 64-by-32 modulo across first (n_gram - 1) * per_gram lanes (0 B spill!).
  {
    const int n_gram = (pcfg->ngram_size <= 8) ? pcfg->ngram_size : 8;
    const int per_gram = pcfg->heads_per_ngram;
    const int raw_total_h = (n_gram > 1 && per_gram > 0) ? ((n_gram - 1) * per_gram) : 0;
    const int n_total_h = (raw_total_h < 32) ? raw_total_h : 32;
    const int h_i = static_cast<int>(threadIdx.x);
    if (h_i < n_total_h) {
      int idx_m = 0;
      int rem_h = h_i;
      #pragma unroll 1
      while (rem_h >= per_gram) {
        rem_h -= per_gram;
        ++idx_m;
      }
      s_rows[h_i] = dl_mod_u64_u32(s_mixed[idx_m], pcfg->head_vocab_sizes[h_i]) +
                    static_cast<uint64_t>(pcfg->head_offsets[h_i]);
    }
  }
  __syncthreads();

  const int m = static_cast<int>(blockIdx.x);
  const int n_heads = pcfg->n_heads;
  const int hd = pcfg->head_dim;
  const int ple_dim = n_heads * hd;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n_warps = blockDim.x >> 5;
  const int32_t qtype = pcfg->qtype;
  const uint32_t row_bytes = static_cast<uint32_t>(pcfg->row_bytes);
  float* dst_tok = d_ple_emb + static_cast<size_t>(m) * ple_dim;
  #pragma unroll 1
  for (int h_i = wid; h_i < n_heads; h_i += n_warps) {
    const uint8_t* row = d_ple_table + static_cast<size_t>(s_rows[h_i]) * static_cast<size_t>(row_bytes);
    float* dst = dst_tok + h_i * hd;
    dl_dequant_row(qtype, row, dst, hd, lane, 32);
  }
}

__global__ __launch_bounds__(32)
void k_bsdl_commit_and_decide(
    BatchSpecDevLoopCtl* __restrict__ ctl,
    const int32_t*       __restrict__ eng_step_toks,
    const int32_t*       __restrict__ eng_ver_accepted,
    const int32_t*       __restrict__ eng_ver_corr_tok,
    const int32_t*       __restrict__ eng_ver_noeos_tok,
    int32_t*             __restrict__ eng_b_m_acc,
    int32_t*             __restrict__ df2_b_anchor_tok,
    int32_t*             __restrict__ df2_b_pos0,
    int32_t*             __restrict__ df2_b_inj_src_idx,
    int32_t*             __restrict__ df2_b_inj_slot_id,
    int32_t*             __restrict__ df2_b_inj_pos,
    int32_t*             __restrict__ d_b_gen_ids,
    SdlCondHandle h_loop,
    int32_t*             __restrict__ d_sdl_hist_toks,
    int32_t*             __restrict__ d_sdl_hist_len,
    int32_t              dyn_slot_cap,
    strata::hyperdrive::HyperdriveSpecConfig     hd_cfg = {},
    const float*         __restrict__ hd_row_max_l = nullptr,
    const int32_t*       __restrict__ hd_row_argmax = nullptr,
    const float*         __restrict__ hd_row_log_z = nullptr,
    const float*         __restrict__ hd_row_draft_l = nullptr,
    strata::hyperdrive::HyperdriveStreakState*   __restrict__ hd_streak = nullptr,
    strata::hyperdrive::HyperdriveSpecTelemetry* __restrict__ hd_tel = nullptr) {
  if (threadIdx.x != 0) return;
#ifdef STRATA_HIP_AMD
  // Offload cold/optional pointers from SGPRs to free VGPRs -> 0 SGPR spills on gfx1151!
  hd_row_max_l      = sdl_hip_to_vgpr(hd_row_max_l);
  hd_row_argmax     = sdl_hip_to_vgpr(hd_row_argmax);
  hd_row_log_z      = sdl_hip_to_vgpr(hd_row_log_z);
  hd_row_draft_l    = sdl_hip_to_vgpr(hd_row_draft_l);
  hd_streak         = sdl_hip_to_vgpr(hd_streak);
  hd_tel            = sdl_hip_to_vgpr(hd_tel);
  d_sdl_hist_toks   = sdl_hip_to_vgpr(d_sdl_hist_toks);
  d_sdl_hist_len    = sdl_hip_to_vgpr(d_sdl_hist_len);
  df2_b_inj_src_idx = sdl_hip_to_vgpr(df2_b_inj_src_idx);
  df2_b_inj_slot_id = sdl_hip_to_vgpr(df2_b_inj_slot_id);
  df2_b_inj_pos     = sdl_hip_to_vgpr(df2_b_inj_pos);
  d_b_gen_ids       = sdl_hip_to_vgpr(d_b_gen_ids);
#endif
  const int32_t B = ctl->B;
  const int32_t S = ctl->S;
  bool any_stop = false;

  __shared__ int32_t emitted[16];
  #pragma unroll 1
  for (int32_t b = 0; b < B; ++b) {
    const int32_t sid   = ctl->slot_id[b];
    const int32_t pos0  = ctl->cur_pos0[b];
    const int32_t k_eff = ctl->cur_k_eff[b];
    const int32_t m0    = b * S;

    int32_t m_acc = 1;
    if (hd_cfg.is_lenient_active() && hd_row_max_l != nullptr && hd_row_argmax != nullptr &&
        hd_row_log_z != nullptr && hd_row_draft_l != nullptr) {
      const int32_t hd_sid = (sid >= 0 && sid < strata::hyperdrive::kHdMaxSlots)
                                 ? sid
                                 : (b & (strata::hyperdrive::kHdMaxSlots - 1));
      int32_t cur_streak = (hd_streak != nullptr) ? hd_streak->streak[hd_sid] : 0;
      m_acc = strata::hyperdrive::hd_verify_commit_batch_slot(
          k_eff, eng_step_toks + m0,
          hd_row_max_l + m0, hd_row_argmax + m0, hd_row_log_z + m0, hd_row_draft_l + m0,
          hd_cfg, cur_streak, hd_tel, emitted);
      if (hd_streak != nullptr) hd_streak->streak[hd_sid] = cur_streak;
    } else {
      bool all_acc = true;
      for (int32_t j = 0; j < k_eff; ++j) {
        if (eng_ver_accepted[m0 + j] != 0) {
          emitted[j] = eng_step_toks[m0 + 1 + j];
        } else {
          emitted[j] = eng_ver_corr_tok[m0 + j];
          m_acc = j + 1;
          all_acc = false;
          break;
        }
      }
      if (all_acc) {
        emitted[k_eff] = eng_ver_corr_tok[m0 + k_eff];
        m_acc = k_eff + 1;
      }
    }

    const bool stop_on_think_close = ((ctl->think_mask_flags[b] & (4 | 16)) != 0);
    bool hit_eos = false;
    bool hit_think_close = false;
    for (int32_t j = 0; j < m_acc; ++j) {
      const int32_t et = emitted[j];
      if (sdl_is_eos_arr(ctl->eos, ctl->n_eos, et)) {
        m_acc = j + 1;
        hit_eos = true;
        break;
      }
      if (stop_on_think_close && et == 248069) {
        m_acc = j + 1;
        hit_think_close = true;
        break;
      }
    }

    if (hit_eos && !ctl->ignore_eos[b] && ctl->block_premature_eos[b] && ctl->rounds_done == 0) {
      const int32_t alt = eng_ver_noeos_tok[m0 + m_acc - 1];
      if (alt >= 0) {
        emitted[m_acc - 1] = alt;
        hit_eos = false;
        ctl->eos_guard_saves[b] += 1;
      }
    }

    const int32_t rem = ctl->budget[b] - ctl->gen_cnt[b];
    bool hit_budget = false;
    if (m_acc >= rem) {
      m_acc = (rem > 0) ? rem : 1;
      hit_budget = true;
    }

    int32_t* gdst = d_b_gen_ids + b * BatchSpecDevLoopCtl::kMaxToksPerSlot;
    for (int32_t j = 0; j < m_acc; ++j) {
      gdst[ctl->gen_cnt[b] + j] = emitted[j];
      const int32_t fwd_tok = eng_step_toks[m0 + j];
      for (int k = 7; k >= 1; --k) ctl->ple_hist[b][k] = ctl->ple_hist[b][k - 1];
      ctl->ple_hist[b][0] = fwd_tok;
      if (ctl->ple_hist_len[b] < 8) ctl->ple_hist_len[b] += 1;
    }
    if (d_sdl_hist_toks != nullptr && d_sdl_hist_len != nullptr && sid >= 0 && sid < dyn_slot_cap) {
      int32_t* hring = d_sdl_hist_toks + static_cast<size_t>(sid) * kSdlHistCap;
      int32_t hlen = d_sdl_hist_len[sid];
      if (hlen < 0) hlen = 0;
      for (int32_t j = 0; j < m_acc; ++j) {
        hring[(hlen + j) & kSdlHistMask] = emitted[j];
      }
      d_sdl_hist_len[sid] = hlen + m_acc;
    }
    ctl->gen_cnt[b]      += m_acc;
    ctl->drafts_offered  += k_eff;
    ctl->drafts_accepted += (m_acc - 1);

    const int32_t next_tok = emitted[m_acc - 1];
    const int32_t next_pos = pos0 + m_acc;
    ctl->last_tok[b]  = next_tok;
    ctl->final_pos[b] = next_pos;

    eng_b_m_acc[b] = m_acc;
    for (int32_t j = 0; j < S; ++j) {
      if (j < m_acc) {
        df2_b_inj_src_idx[m0 + j] = m0 + j;
        df2_b_inj_slot_id[m0 + j] = sid;
        df2_b_inj_pos[m0 + j]     = pos0 + j;
      } else {
        df2_b_inj_src_idx[m0 + j] = 0;
        df2_b_inj_slot_id[m0 + j] = -1;
        df2_b_inj_pos[m0 + j]     = 0;
      }
    }
    df2_b_anchor_tok[b] = next_tok;
    df2_b_pos0[b]       = next_pos;

    if ((hit_eos && !ctl->ignore_eos[b]) || hit_think_close || hit_budget ||
        (next_pos + S + 2 >= ctl->max_context) || ctl->gen_cnt[b] >= ctl->budget[b]) {
      any_stop = true;
    }
  }
  ctl->rounds_done += 1;
  const bool more = (!any_stop && ctl->rounds_done < ctl->max_rounds);
  sdl_set_cond(h_loop, more ? 1u : 0u);
}

#ifndef STRATA_SPEC_DEVLOOP_STANDALONE
#ifndef STRATA_SDL_PLE_PIN_HELPER_DEFINED
#define STRATA_SDL_PLE_PIN_HELPER_DEFINED
// [v17.3] One-shot GPU PLE 4 KiB page prefault kernel (touches EVERY 4 KiB page once at init -> 0 HMM faults even when Linux THP is fragmented!)
__global__ __launch_bounds__(256)
void k_sdl_ple_gpu_prefault(
    const uint8_t* __restrict__ ptr,
    size_t nbytes,
    uint32_t* __restrict__ d_sink) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint32_t acc = 0u;
  for (size_t off = tid << 12; off < nbytes; off += (stride << 12)) {
    acc ^= static_cast<uint32_t>(__ldg(ptr + off));
  }
  for (int m = 16; m > 0; m >>= 1) acc ^= __shfl_down_sync(0xFFFFFFFFu, acc, m);
  if ((threadIdx.x & 31) == 0 && d_sink != nullptr) atomicXor(d_sink, acc);
}

static inline int sdl_query_gpu_numa_node(int dev) {
#if defined(__linux__) && !defined(STRATA_HIP_AMD)
  char bus_id[64] = {};
  if (cudaDeviceGetPCIBusId(bus_id, static_cast<int>(sizeof(bus_id)), dev) == cudaSuccess && bus_id[0]) {
    for (char* p = bus_id; *p; ++p) {
      if (*p >= 'A' && *p <= 'Z') *p = static_cast<char>(*p - 'A' + 'a');
    }
    char path[128] = {};
    snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/numa_node", bus_id);
    FILE* f = fopen(path, "r");
    if (f != nullptr) {
      int node = -1;
      const int got = fscanf(f, "%d", &node);
      fclose(f);
      if (got == 1 && node >= 0) return node;
    }
  }
#else
  (void)dev;
#endif
  return -1;
}

static inline cudaError_t sdl_register_ple_host_pinned(
    const uint8_t* ple_host_ptr,
    size_t nbytes,
    const uint8_t* shard_ptr,
    size_t shard_size,
    cudaStream_t stream,
    bool allow_unpinned_uma,
    const uint8_t*& out_d_ple_table,
    void*& out_ple_reg_ptr,
    std::vector<void*>& out_ple_reg_chunks,
    uint32_t*& out_d_prefault_sink) {
  out_d_ple_table = nullptr;
  out_ple_reg_ptr = nullptr;
  out_ple_reg_chunks.clear();
  if (!ple_host_ptr || nbytes == 0) return cudaErrorInvalidValue;

  int dev = 0;
  (void)cudaGetDevice(&dev);
  int pageable = 0;
  (void)cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, dev);
#ifndef STRATA_HIP_AMD
  int integ = 0, host_pt = 0;
  (void)cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev);
  (void)cudaDeviceGetAttribute(&host_pt, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev);
  const bool is_discrete_pcie = (integ == 0 && host_pt == 0);
#else
  const bool is_discrete_pcie = false;
#endif
  const int gpu_numa = sdl_query_gpu_numa_node(dev);

  const uintptr_t raw_addr  = reinterpret_cast<uintptr_t>(ple_host_ptr);
  const uintptr_t base_addr = raw_addr & ~uintptr_t(4095);
  const size_t    delta     = static_cast<size_t>(raw_addr - base_addr);
  size_t          reg_bytes = (nbytes + delta + 4095u) & ~size_t(4095u);
  if (shard_ptr != nullptr && shard_size > 0) {
    const uintptr_t sh_beg = reinterpret_cast<uintptr_t>(shard_ptr);
    const uintptr_t sh_end = sh_beg + shard_size;
    if (base_addr >= sh_beg && base_addr < sh_end && base_addr + reg_bytes > sh_end) {
      reg_bytes = static_cast<size_t>(sh_end - base_addr);
    }
  }
  void* const reg_ptr = reinterpret_cast<void*>(base_addr);

  auto advise_and_prefault = [&](const uint8_t* dev_ptr, const char* path_name, bool is_pinned_reg) {
    out_d_ple_table = dev_ptr;
    const bool already_reg = (strcmp(path_name, "already_reg") == 0);
    const bool need_hmm_advise = !is_pinned_reg;
    cudaError_t adv_pref_rc = cudaSuccess;
    cudaError_t adv_acc_rc  = cudaSuccess;
    const char* pref_loc_kind = need_hmm_advise ? "host" : "pinned_skip";
    bool prefault_launched = false;
    if (need_hmm_advise && !already_reg) {
#ifndef STRATA_HIP_AMD
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
      if (gpu_numa >= 0) {
        cudaMemLocation numa_loc{};
        numa_loc.type = cudaMemLocationTypeHostNuma;
        numa_loc.id   = gpu_numa;
        adv_pref_rc = cudaMemAdvise(reg_ptr, reg_bytes, cudaMemAdviseSetPreferredLocation, numa_loc);
        if (adv_pref_rc == cudaSuccess) pref_loc_kind = "host_numa";
      } else {
        adv_pref_rc = cudaErrorNotSupported;
      }
      if (adv_pref_rc != cudaSuccess) {
        (void)cudaGetLastError();
        cudaMemLocation cpu_loc{};
        cpu_loc.type = cudaMemLocationTypeHost;
        cpu_loc.id   = 0;
        adv_pref_rc = cudaMemAdvise(reg_ptr, reg_bytes, cudaMemAdviseSetPreferredLocation, cpu_loc);
        pref_loc_kind = "host";
      }
      cudaMemLocation gpu_loc{};
      gpu_loc.type = cudaMemLocationTypeDevice;
      gpu_loc.id   = dev;
      adv_acc_rc = cudaMemAdvise(reg_ptr, reg_bytes, cudaMemAdviseSetAccessedBy, gpu_loc);
#else
      adv_pref_rc = cudaMemAdvise(reg_ptr, reg_bytes, cudaMemAdviseSetPreferredLocation, cudaCpuDeviceId);
      adv_acc_rc  = cudaMemAdvise(reg_ptr, reg_bytes, cudaMemAdviseSetAccessedBy, dev);
#endif
      (void)cudaGetLastError();
#endif
      static const bool no_prefault = []() {
        const char* ev = getenv("STRATA_PLE_NO_PREFAULT");
        return (ev && atoi(ev) != 0);
      }();
      if (!no_prefault) {
        if (out_d_prefault_sink == nullptr) {
          if (cudaMalloc(&out_d_prefault_sink, sizeof(uint32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            out_d_prefault_sink = nullptr;
          }
        }
        if (out_d_prefault_sink != nullptr && dev_ptr != nullptr && nbytes > 0) {
          k_sdl_ple_gpu_prefault<<<256, 256, 0, stream>>>(dev_ptr, nbytes, out_d_prefault_sink);
          prefault_launched = true;
        }
      }
    }
    fprintf(stderr,
            "[STRATA-PLE-PIN] path=%s bytes=%.2fGiB dev=%d pageable=%d numa=%d pref_loc=%s advise_pref=%d advise_acc=%d prefault=%d\n",
            path_name, static_cast<double>(reg_bytes) / (1024.0 * 1024.0 * 1024.0),
            dev, pageable, gpu_numa, pref_loc_kind,
            static_cast<int>(adv_pref_rc), static_cast<int>(adv_acc_rc),
            prefault_launched ? 1 : 0);
  };

  auto finish_registered = [&](const uint8_t* dev_ptr, const char* path_name) {
    advise_and_prefault(dev_ptr, path_name, /*is_pinned_reg=*/true);
  };

  auto finish_unregistered_uma = [&](const uint8_t* host_ptr) {
    advise_and_prefault(host_ptr, "uma", /*is_pinned_reg=*/false);
  };

  if (allow_unpinned_uma) {
    const char* force_reg = getenv("STRATA_DEVLOOP_REGISTER_PLE");
    const bool want_reg = (force_reg && force_reg[0]) ? (atoi(force_reg) != 0) : (pageable == 0 || is_discrete_pcie);
    if (!want_reg) {
      finish_unregistered_uma(ple_host_ptr);
      return cudaSuccess;
    }
  }

  void* dp = nullptr;
  bool genuinely_registered = false;
#ifndef STRATA_HIP_AMD
  {
    cudaPointerAttributes ptr_attr{};
    if (cudaPointerGetAttributes(&ptr_attr, ple_host_ptr) == cudaSuccess) {
      genuinely_registered = (ptr_attr.type == cudaMemoryTypeHost);
    } else {
      (void)cudaGetLastError();
    }
  }
#else
  genuinely_registered = true;
#endif
  cudaError_t r = cudaErrorInvalidValue;
  if (genuinely_registered) {
    r = cudaHostGetDevicePointer(&dp, const_cast<uint8_t*>(ple_host_ptr), 0);
    if (r == cudaSuccess && dp != nullptr) {
      finish_registered(static_cast<const uint8_t*>(dp), "already_reg");
      return cudaSuccess;
    }
    (void)cudaGetLastError();
  }

#if defined(cudaHostRegisterReadOnly) || (defined(CUDART_VERSION) && CUDART_VERSION >= 11010)
  const unsigned int flags_primary =
      is_discrete_pcie ? static_cast<unsigned int>(cudaHostRegisterMapped)
                       : static_cast<unsigned int>(cudaHostRegisterMapped | cudaHostRegisterReadOnly);
  const unsigned int flags_fallback =
      is_discrete_pcie ? static_cast<unsigned int>(cudaHostRegisterMapped | cudaHostRegisterReadOnly)
                       : static_cast<unsigned int>(cudaHostRegisterMapped);
#else
  const unsigned int flags_primary  = static_cast<unsigned int>(cudaHostRegisterMapped);
  const unsigned int flags_fallback = static_cast<unsigned int>(cudaHostRegisterMapped);
#endif

  r = cudaHostRegister(reg_ptr, reg_bytes, flags_primary);
  if (r != cudaSuccess && r != cudaErrorHostMemoryAlreadyRegistered && flags_fallback != flags_primary) {
    (void)cudaGetLastError();
    r = cudaHostRegister(reg_ptr, reg_bytes, flags_fallback);
  }
  if (r == cudaSuccess) {
    out_ple_reg_ptr = reg_ptr;
    r = cudaHostGetDevicePointer(&dp, reg_ptr, 0);
    if (r == cudaSuccess && dp != nullptr) {
      finish_registered(static_cast<const uint8_t*>(dp) + delta, "whole");
      return cudaSuccess;
    }
    (void)cudaHostUnregister(out_ple_reg_ptr);
    out_ple_reg_ptr = nullptr;
    return (r != cudaSuccess) ? r : cudaErrorInvalidValue;
  }
  if (r == cudaErrorHostMemoryAlreadyRegistered) {
    (void)cudaGetLastError();
    r = cudaHostGetDevicePointer(&dp, const_cast<uint8_t*>(ple_host_ptr), 0);
    if (r == cudaSuccess && dp != nullptr) {
      finish_registered(static_cast<const uint8_t*>(dp), "already_reg");
      return cudaSuccess;
    }
    return (r != cudaSuccess) ? r : cudaErrorInvalidValue;
  }

  if (reg_bytes > (512ULL << 20)) {
    (void)cudaGetLastError();
    constexpr size_t kPleChunkBytes = 512ULL << 20;
    void* base_dp = nullptr;
    bool chunks_ok = true;
    for (size_t off = 0; off < reg_bytes; off += kPleChunkBytes) {
      void* const cptr = reinterpret_cast<void*>(base_addr + off);
      const size_t csz = std::min<size_t>(kPleChunkBytes, reg_bytes - off);
      cudaError_t cr = cudaHostRegister(cptr, csz, flags_primary);
      if (cr != cudaSuccess && cr != cudaErrorHostMemoryAlreadyRegistered && flags_fallback != flags_primary) {
        (void)cudaGetLastError();
        cr = cudaHostRegister(cptr, csz, flags_fallback);
      }
      if (cr == cudaSuccess) {
        out_ple_reg_chunks.push_back(cptr);
      } else if (cr == cudaErrorHostMemoryAlreadyRegistered) {
        (void)cudaGetLastError();
      } else {
        (void)cudaGetLastError();
        chunks_ok = false;
        r = cr;
        break;
      }
      void* cdp = nullptr;
      cr = cudaHostGetDevicePointer(&cdp, cptr, 0);
      if (cr != cudaSuccess || cdp == nullptr) {
        (void)cudaGetLastError();
        chunks_ok = false;
        r = (cr != cudaSuccess) ? cr : cudaErrorInvalidValue;
        break;
      }
      if (off == 0) {
        base_dp = cdp;
      } else if (reinterpret_cast<uintptr_t>(cdp) != reinterpret_cast<uintptr_t>(base_dp) + off) {
        chunks_ok = false;
        r = cudaErrorInvalidValue;
        break;
      }
    }
    if (chunks_ok && base_dp != nullptr) {
      finish_registered(static_cast<const uint8_t*>(base_dp) + delta, "chunked");
      return cudaSuccess;
    }
    for (void* cp : out_ple_reg_chunks) (void)cudaHostUnregister(cp);
    out_ple_reg_chunks.clear();
  }
  return r;
}
#endif  // STRATA_SDL_PLE_PIN_HELPER_DEFINED

// Zero-spill device bridge kernels for async MappedHost grammar mailbox inside SpecDevLoop.
__global__ __launch_bounds__(64, 1)
void k_sdl_gm_prep_tree_parents(
    const SpecDevLoopCtl* __restrict__ ctl,
    int32_t                            s_br,
    int8_t* __restrict__               d_tree_parent) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid >= neutr_grammar::NEUTR_GM_MAX_PROPOSED_TOKS) return;
  const int32_t S  = (s_br > 0) ? s_br : ctl->S;
  const int32_t nv = ctl->cur_k_eff;
  int32_t tas0 = 0, tap0 = 0, tas1 = 0, tap1 = 0, tas2 = 0, tap2 = 0;
  sdl_tree_unpack_tas4(ctl->cur_tree_alt_start, S, &tas0, &tap0, &tas1, &tap1, &tas2, &tap2);
  int8_t p = static_cast<int8_t>(-1);
  if (tid == 0) {
    p = static_cast<int8_t>(-1);
  } else if (tid <= nv && tid < S) {
    p = static_cast<int8_t>(tid - 1);
  } else if (tas0 > 0 && ctl->cur_alt_k > 0 && tid >= tas0 && tid < tas0 + ctl->cur_alt_k && tid < S) {
    p = (tid == tas0) ? static_cast<int8_t>(tap0) : static_cast<int8_t>(tid - 1);
  } else if (tas1 > 0 && ctl->cur_alt1_k > 0 && tid >= tas1 && tid < tas1 + ctl->cur_alt1_k && tid < S) {
    p = (tid == tas1) ? static_cast<int8_t>(tap1) : static_cast<int8_t>(tid - 1);
  } else if (tas2 > 0 && ctl->cur_alt2_k > 0 && tid >= tas2 && tid < tas2 + ctl->cur_alt2_k && tid < S) {
    p = (tid == tas2) ? static_cast<int8_t>(tap2) : static_cast<int8_t>(tid - 1);
  }
  d_tree_parent[tid] = p;
}

__global__ __launch_bounds__(64, 1)
void k_sdl_gm_finalize_round_single(
    SpecDevLoopCtl* __restrict__  ctl,
    int32_t* __restrict__         d_b_m_acc,
    const int32_t* __restrict__   d_gen_ids,
    const uint32_t* __restrict__  d_fail_closed,
    int32_t* __restrict__         d_gm_force_stop,
    SdlCondHandle                 h_loop,
    int32_t* __restrict__         out_round_n,
    int32_t* __restrict__         out_round_toks,
    int32_t* __restrict__         df2_b_pos0,
    int32_t* __restrict__         df2_b_inj_slot_id,
    int32_t                       inj_pad,
    int32_t* __restrict__         d_sdl_hist_len,
    int32_t                       dyn_slot_cap) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const bool failed =
      (d_fail_closed != nullptr && d_fail_closed[0] != 0u) ||
      (d_gm_force_stop != nullptr && d_gm_force_stop[0] != 0);
  if (failed) {
    if (tid < inj_pad && df2_b_inj_slot_id != nullptr) {
      df2_b_inj_slot_id[tid] = -1;
    }
    if (tid < neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS) {
      out_round_toks[tid] = 0;
    }
    if (tid == 0) {
      int32_t bad_m = (d_b_m_acc != nullptr) ? d_b_m_acc[0] : 0;
      if (bad_m < 0) bad_m = 0;
      if (bad_m > ctl->gen_cnt) bad_m = ctl->gen_cnt;
      ctl->gen_cnt      -= bad_m;
      ctl->final_pos     = ctl->cur_pos0;
      ctl->rb_alt_start  = 0;
      ctl->rb_alt_cnt    = 0;
      if (ctl->rounds_done > 0) ctl->rounds_done -= 1;
      if (d_b_m_acc != nullptr) d_b_m_acc[0] = 0;
      if (df2_b_pos0 != nullptr) df2_b_pos0[0] = ctl->cur_pos0;
      const int32_t sid = ctl->slot_id;
      if (d_sdl_hist_len != nullptr && sid >= 0 && sid < dyn_slot_cap) {
        const int32_t hl = d_sdl_hist_len[sid] - bad_m;
        d_sdl_hist_len[sid] = (hl > 0) ? hl : 0;
      }
      if (d_gm_force_stop != nullptr) d_gm_force_stop[0] = 1;
      out_round_n[0] = 0;
      sdl_set_cond(h_loop, 0u);
    }
    return;
  }
  int32_t m_acc = (d_b_m_acc != nullptr) ? d_b_m_acc[0] : 0;
  const int32_t gcnt = ctl->gen_cnt;
  if (m_acc < 0) m_acc = 0;
  if (m_acc > gcnt) m_acc = gcnt;
  if (m_acc > neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS) {
    m_acc = neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS;
  }
  const int32_t base = gcnt - m_acc;
  if (tid < neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS) {
    out_round_toks[tid] = (tid < m_acc) ? d_gen_ids[base + tid] : 0;
  }
  if (tid == 0) {
    out_round_n[0] = m_acc;
  }
}

__global__ __launch_bounds__(64, 1)
void k_bsdl_gm_prep_batch(
    const BatchSpecDevLoopCtl* __restrict__ ctl,
    int32_t                                 S,
    int32_t* __restrict__                   d_row_offsets,
    int32_t* __restrict__                   d_row_counts,
    uint32_t* __restrict__                  d_lane_is_tree,
    int8_t* __restrict__                    d_tree_parent_packed) {
  const int32_t b   = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (b >= ctl->B || b >= neutr_grammar::NEUTR_GM_MAX_LANES) return;
  const int32_t roff = b * S;
  const int32_t nv   = ctl->cur_k_eff[b];
  if (tid == 0) {
    d_row_offsets[b]  = roff;
    d_row_counts[b]   = S;
    d_lane_is_tree[b] = 1u;
  }
  if (tid < S && (roff + tid) < neutr_grammar::NEUTR_GM_DEFAULT_MAX_PACKED_ROWS) {
    d_tree_parent_packed[roff + tid] =
        (tid >= 1 && tid <= nv) ? static_cast<int8_t>(tid - 1) : static_cast<int8_t>(-1);
  }
}

__global__ __launch_bounds__(64, 1)
void k_bsdl_gm_finalize_round_batch(
    BatchSpecDevLoopCtl* __restrict__ ctl,
    int32_t* __restrict__             d_b_m_acc,
    const int32_t* __restrict__       d_b_gen_ids,
    const uint32_t* __restrict__      d_fail_closed,
    int32_t* __restrict__             d_gm_force_stop,
    SdlCondHandle                     h_loop,
    int32_t* __restrict__             out_b_round_n,
    int32_t* __restrict__             out_b_round_toks,
    int32_t* __restrict__             df2_b_pos0,
    int32_t* __restrict__             df2_b_inj_slot_id,
    int32_t                           S,
    int32_t* __restrict__             d_sdl_hist_len,
    int32_t                           dyn_slot_cap) {
  const int32_t b   = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (b >= ctl->B || b >= neutr_grammar::NEUTR_GM_MAX_LANES) return;
  const bool failed =
      (d_fail_closed != nullptr && d_fail_closed[0] != 0u) ||
      (d_gm_force_stop != nullptr && d_gm_force_stop[0] != 0);
  int32_t* dst = out_b_round_toks + b * neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS;
  if (failed) {
    if (tid < S && df2_b_inj_slot_id != nullptr) {
      df2_b_inj_slot_id[b * S + tid] = -1;
    }
    if (tid < neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS) {
      dst[tid] = 0;
    }
    if (tid == 0) {
      int32_t bad_m = (d_b_m_acc != nullptr) ? d_b_m_acc[b] : 0;
      if (bad_m < 0) bad_m = 0;
      if (bad_m > ctl->gen_cnt[b]) bad_m = ctl->gen_cnt[b];
      ctl->gen_cnt[b]  -= bad_m;
      ctl->final_pos[b] = ctl->cur_pos0[b];
      if (d_b_m_acc != nullptr) d_b_m_acc[b] = 0;
      if (df2_b_pos0 != nullptr) df2_b_pos0[b] = ctl->cur_pos0[b];
      const int32_t sid = ctl->slot_id[b];
      if (d_sdl_hist_len != nullptr && sid >= 0 && sid < dyn_slot_cap) {
        const int32_t hl = d_sdl_hist_len[sid] - bad_m;
        d_sdl_hist_len[sid] = (hl > 0) ? hl : 0;
      }
      out_b_round_n[b] = 0;
      if (b == 0) {
        if (ctl->rounds_done > 0) ctl->rounds_done -= 1;
        if (d_gm_force_stop != nullptr) d_gm_force_stop[0] = 1;
        sdl_set_cond(h_loop, 0u);
      }
    }
    return;
  }
  int32_t m_acc = (d_b_m_acc != nullptr) ? d_b_m_acc[b] : 0;
  const int32_t gcnt = ctl->gen_cnt[b];
  if (m_acc < 0) m_acc = 0;
  if (m_acc > gcnt) m_acc = gcnt;
  if (m_acc > neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS) {
    m_acc = neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS;
  }
  const int32_t base = gcnt - m_acc;
  const int32_t* gsrc = d_b_gen_ids + b * BatchSpecDevLoopCtl::kMaxToksPerSlot;
  if (tid < neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS) {
    dst[tid] = (tid < m_acc) ? gsrc[base + tid] : 0;
  }
  if (tid == 0) {
    out_b_round_n[b] = m_acc;
  }
}

struct StrataSpecDevLoop {
  static constexpr int32_t kMaxBurstToks = 256;

  struct GraphEntry {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    const uint8_t* df_lm_ptr = nullptr;
    const float* df2_feat_ptr = nullptr;
    int32_t df2_feat_cap = 0;
    const void* loop_work_ptr = nullptr;
    int32_t loop_scratch_cap = 0;
    int32_t loop_s2_cap = 0;
    const void* l20_wh_ptr = nullptr;
    const void* l12_wh_ptr = nullptr;            // [M9-A3]
    const uint64_t* l0_sig_ptr = nullptr;
    const int32_t* dyn_ctx_ids_ptr = nullptr;    // [W6-A]
    const uint8_t* w2_shortlist_ptr = nullptr;   // [W6-A]
    const int32_t* sdl_hist_ptr = nullptr;       // [W7-A]
    const uint8_t* hd_short_lm_ptr = nullptr;    // [Wave 11 / H3]
    const void* mix1_rot_ptr = nullptr;          // [Wave 11] prevent stale MIX1-TC workspace pointer in graph
    const float* sampled_ovl_q_ptr = nullptr;    // [Wave 13-A] disjoint sampled OVL q buffer
    const float* sampled_tb_q_ptr = nullptr;     // [Wave 13-A] disjoint sampled Trust-Burst prefix buffer
    const float* sampled_alt_q_ptr = nullptr;    // disjoint sampled alt1/alt2 child q buffer (STRATA_SAMPLED_TREE4=1)
    float hd_lenient_eps = 0.0f;                 // [Wave 13-A] invalidate if runtime HD lenient eps changes
    float hd_trust_burst_p = 0.0f;               // [Wave 13-A] invalidate if runtime HD trust-burst threshold changes
    uint64_t lru_tick = 0;                       // [W15-C] LRU timestamp for conditional-graph cap eviction
    const void* gm_arena_ptr = nullptr;          // invalidate if async grammar mailbox arena pointer changes
#ifdef STRATA_HIP_AMD
    SdlAqlLoop* aql_loop = nullptr;              // [W16] AMD gfx1151 persistent HSA-AQL / hipGraph round loop
#endif
  };

  static inline void destroy_graph_entry(GraphEntry& e) {
#ifdef STRATA_HIP_AMD
    if (e.aql_loop) {
      delete e.aql_loop;
      e.aql_loop = nullptr;
    }
#endif
    if (e.exec)  { cudaGraphExecDestroy(e.exec); e.exec = nullptr; }
    if (e.graph) { cudaGraphDestroy(e.graph);    e.graph = nullptr; }
  }

  static inline bool entry_ready(const GraphEntry& e) {
#ifdef STRATA_HIP_AMD
    return (e.aql_loop != nullptr && (e.aql_loop->aql_active || e.aql_loop->fb_exec != nullptr));
#else
    return (e.exec != nullptr);
#endif
  }

  Qwen38Engine* eng = nullptr;
  SpecDevLoopCtl* d_ctl = nullptr;
  SpecDevLoopCtl* h_ctl = nullptr;
  int32_t* d_gen_ids = nullptr;
  int32_t* h_gen_ids = nullptr;
  BatchSpecDevLoopCtl* d_b_ctl = nullptr;
  BatchSpecDevLoopCtl* h_b_ctl = nullptr;
  int32_t* d_b_gen_ids = nullptr;
  int32_t* h_b_gen_ids = nullptr;
  SdlCpuSuffixHint* d_cpu_hints = nullptr;       // [M9-A3] Per-slot CPU suffix hints (Lane A2 Grace SAM hook)
  SdlCpuSuffixHint* h_cpu_hints = nullptr;       // [M9-A3] Pinned host staging [kSdlMaxHintSlots]
  GalaxyDynPMinState dyn_pmin_state{};           // [Galaxy G2.2] Opt-in on-device dynamic p_min bandit (STRATA_DYN_PMIN=1)
  SampledOvlDraftBuf sampled_ovl_buf{};          // [Wave 13-A] ~8.2 KiB disjoint sampled OVL draft q/params buf
  SampledTrustBurstPrefixBuf sampled_tb_buf{};   // [Wave 13-A] ~4.2 KiB disjoint sampled K=15 Trust-Burst prefix buf
  SampledTreeAltQBuf sampled_tree_alt_q_buf{};   // ~3.1 KiB disjoint sampled alt1/alt2 child q buf (STRATA_SAMPLED_TREE4=1)
  DevLoopPleCfg* d_ple_cfg = nullptr;
  const uint8_t* d_ple_table = nullptr;
  void* ple_reg_ptr = nullptr;
  std::vector<void*> ple_reg_chunks;
  uint32_t* d_ple_prefault_sink = nullptr;
  SlotSpecParams* d_hop2_slot_params = nullptr;  // [v17 A1] disjoint RNG seed for sampled Hop-2 Cascade
  // Lazily allocated async grammar mailbox devloop staging buffers (0 B when unused)
  int8_t*   d_gm_tree_parent    = nullptr;
  int32_t*  d_gm_force_stop     = nullptr;
  int32_t*  d_gm_round_n        = nullptr;
  int32_t*  d_gm_round_toks     = nullptr;
  int32_t*  d_gm_b_row_offsets  = nullptr;
  int32_t*  d_gm_b_row_counts   = nullptr;
  uint32_t* d_gm_b_lane_is_tree = nullptr;
  int8_t*   d_gm_b_tree_parent  = nullptr;
  int32_t*  d_gm_b_round_n      = nullptr;
  int32_t*  d_gm_b_round_toks   = nullptr;
  bool ple_enabled = false;

  bool ensure_gm_devloop_bufs() {
    if (d_gm_tree_parent != nullptr) return true;
    const size_t lanes_i32 = static_cast<size_t>(neutr_grammar::NEUTR_GM_MAX_LANES) * sizeof(int32_t);
    const size_t lanes_u32 = static_cast<size_t>(neutr_grammar::NEUTR_GM_MAX_LANES) * sizeof(uint32_t);
    const size_t tok1_b    = static_cast<size_t>(neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS) * sizeof(int32_t);
    const size_t tokb_b    = static_cast<size_t>(neutr_grammar::NEUTR_GM_MAX_LANES) * tok1_b;
    const bool ok =
        (cudaMalloc(&d_gm_tree_parent, static_cast<size_t>(neutr_grammar::NEUTR_GM_MAX_PROPOSED_TOKS)) == cudaSuccess) &&
        (cudaMalloc(&d_gm_force_stop, sizeof(int32_t)) == cudaSuccess) &&
        (cudaMalloc(&d_gm_round_n, sizeof(int32_t)) == cudaSuccess) &&
        (cudaMalloc(&d_gm_round_toks, tok1_b) == cudaSuccess) &&
        (cudaMalloc(&d_gm_b_row_offsets, lanes_i32) == cudaSuccess) &&
        (cudaMalloc(&d_gm_b_row_counts, lanes_i32) == cudaSuccess) &&
        (cudaMalloc(&d_gm_b_lane_is_tree, lanes_u32) == cudaSuccess) &&
        (cudaMalloc(&d_gm_b_tree_parent, static_cast<size_t>(neutr_grammar::NEUTR_GM_DEFAULT_MAX_PACKED_ROWS)) == cudaSuccess) &&
        (cudaMalloc(&d_gm_b_round_n, lanes_i32) == cudaSuccess) &&
        (cudaMalloc(&d_gm_b_round_toks, tokb_b) == cudaSuccess);
    if (!ok) {
      (void)cudaGetLastError();
      auto df = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
      df(d_gm_tree_parent);
      df(d_gm_force_stop);
      df(d_gm_round_n);
      df(d_gm_round_toks);
      df(d_gm_b_row_offsets);
      df(d_gm_b_row_counts);
      df(d_gm_b_lane_is_tree);
      df(d_gm_b_tree_parent);
      df(d_gm_b_round_n);
      df(d_gm_b_round_toks);
      return false;
    }
    (void)cudaMemset(d_gm_force_stop, 0, sizeof(int32_t));
    return true;
  }
  std::unordered_map<uint64_t, GraphEntry> graphs;        // 64-bit key incl. v17 bits 31..34 (hop2, selfkv, wide_tree_s16, ovl_map)
  std::unordered_map<uint32_t, GraphEntry> batch_graphs;  // key: (sfx<<18)|(B<<12)|((T-1)<<8)|K
  std::unordered_map<uint64_t, uint8_t> failed_tb_keys;   // memoize burst=1 keys that failed even on empty cache
  uint64_t lru_clock = 0;                                 // monotonic LRU clock across graphs + batch_graphs
  const int32_t* short_bitmap_vmap_checked = nullptr;     // [v16] tracks E.d_mtp_draft_vocab_map aligned to d_w2_in_shortlist
  float   slot_ema_acc[64]{};
  float   slot_z_ratio_ema[64]{};
  int32_t slot_use_small[64]{};
  int32_t slot_last_pos[64]{};
  int32_t slot_last_k[64]{};  // [P1-4] Tracks previous round K for unbiased truncated EMA inversion

  // [M9-A3] Asynchronous CPU Suffix Automaton (Lane A2 Grace X925 256K SAM) hint injection hook!
  // Zero-overhead async H2D copy into per-slot device buffer; merged with GPU 4K ring inside k_sdl_gpu_suffix_extend!
  void set_cpu_suffix_hints(
      int slot_id, const int* ids, int n,
      int anchor_tok = -1, int expected_pos0 = -1, int match_len = 8,
      cudaStream_t stream = nullptr) {
    if (!d_cpu_hints || !h_cpu_hints || slot_id < 0 || slot_id >= kSdlMaxHintSlots) return;
    SdlCpuSuffixHint& h = h_cpu_hints[slot_id];
    h.n_valid       = 0;
    h.anchor_tok    = anchor_tok;
    h.expected_pos0 = expected_pos0;
    h.match_len     = match_len;
    if (ids != nullptr && n > 0) {
      const int lim = (n > kSdlMaxExtK) ? kSdlMaxExtK : n;
      h.n_valid = lim;
      for (int i = 0; i < lim; ++i) h.ids[i] = ids[i];
    }
    cudaStream_t st = (stream != nullptr) ? stream : (eng ? eng->stream : nullptr);
    cudaMemcpyAsync(d_cpu_hints + slot_id, &h, sizeof(SdlCpuSuffixHint), cudaMemcpyHostToDevice, st);
  }

  void clear_cpu_suffix_hints(int slot_id, cudaStream_t stream = nullptr) {
    set_cpu_suffix_hints(slot_id, nullptr, 0, -1, -1, 0, stream);
  }

  bool init(Qwen38Engine* e) {
    eng = e;
    if (!eng || !eng->cfg.use_cuda || !eng->cfg.use_cuda_graph ||
        eng->cfg.exec_mode != 0 || !eng->ep_graph_safe() || !eng->df2.loaded) {
      return false;
    }
    if (eng->dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(eng->dist_device_id));
    const size_t b_gen_sz = static_cast<size_t>(BatchSpecDevLoopCtl::kMaxB) * BatchSpecDevLoopCtl::kMaxToksPerSlot * sizeof(int32_t);
    const size_t hint_sz  = static_cast<size_t>(kSdlMaxHintSlots) * sizeof(SdlCpuSuffixHint);
    if (cudaMalloc(&d_ctl, sizeof(SpecDevLoopCtl)) != cudaSuccess ||
        cudaMallocHost(&h_ctl, sizeof(SpecDevLoopCtl)) != cudaSuccess ||
        cudaMalloc(&d_gen_ids, static_cast<size_t>(kMaxBurstToks) * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_gen_ids, static_cast<size_t>(kMaxBurstToks) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_b_ctl, sizeof(BatchSpecDevLoopCtl)) != cudaSuccess ||
        cudaMallocHost(&h_b_ctl, sizeof(BatchSpecDevLoopCtl)) != cudaSuccess ||
        cudaMalloc(&d_b_gen_ids, b_gen_sz) != cudaSuccess ||
        cudaMallocHost(&h_b_gen_ids, b_gen_sz) != cudaSuccess ||
        cudaMalloc(&d_cpu_hints, hint_sz) != cudaSuccess ||
        cudaMallocHost(&h_cpu_hints, hint_sz) != cudaSuccess ||
        cudaMalloc(&d_hop2_slot_params, sizeof(SlotSpecParams)) != cudaSuccess) {
      cleanup();
      return false;
    }
    memset(h_cpu_hints, 0, hint_sz);
    cudaMemset(d_cpu_hints, 0, hint_sz);
    if (eng->cfg.ple_layer_id >= 0) {
      static const bool devloop_ple_cpu = []() {
        const char* ev = getenv("STRATA_DEVLOOP_PLE_CPU");
        return (ev && atoi(ev) != 0);
      }();
      if (devloop_ple_cpu || eng->ple_io_nvme || !eng->ple_host_ptr) {
        if (devloop_ple_cpu) {
          fprintf(stderr, "[STRATA-SPEC-DEVLOOP] STRATA_DEVLOOP_PLE_CPU=1 -> falling back to CPU-staged PLE path\n");
        }
        cleanup();
        return false;
      }
      DevLoopPleCfg pc{};
      pc.enabled = 1;
      pc.ngram_size = eng->cfg.ple_ngram_size;
      pc.heads_per_ngram = eng->cfg.ple_heads_per_ngram;
      pc.n_heads = eng->cfg.ple_n_heads;
      pc.head_dim = eng->cfg.ple_head_dim;
      pc.eos_token_id = eng->cfg.ple_eos_token_id;
      pc.qtype = eng->ple_qtype;
      pc.row_bytes = eng->ple_row_bytes;
      for (int i = 0; i < 8; ++i) pc.multipliers[i] = eng->cfg.ple_multipliers[i];
      for (int i = 0; i < 32; ++i) {
        pc.head_offsets[i] = eng->cfg.ple_head_offsets[i];
        pc.head_vocab_sizes[i] = eng->cfg.ple_head_vocab_sizes[i];
      }
      if (cudaMalloc(&d_ple_cfg, sizeof(DevLoopPleCfg)) != cudaSuccess ||
          cudaMemcpy(d_ple_cfg, &pc, sizeof(DevLoopPleCfg), cudaMemcpyHostToDevice) != cudaSuccess) {
        cleanup();
        return false;
      }
      const size_t nbytes = static_cast<size_t>(eng->cfg.ple_table.nbytes);
      const uint8_t* sh_ptr = nullptr;
      size_t sh_sz = 0;
      const int32_t sh_idx = eng->cfg.ple_table.shard_idx;
      if (sh_idx >= 0 && static_cast<size_t>(sh_idx) < eng->shards.size()) {
        sh_ptr = eng->shards[static_cast<size_t>(sh_idx)].ptr;
        sh_sz  = eng->shards[static_cast<size_t>(sh_idx)].size;
      }
      const cudaError_t r = sdl_register_ple_host_pinned(
          eng->ple_host_ptr, nbytes, sh_ptr, sh_sz, eng->stream,
          /*allow_unpinned_uma=*/false,
          d_ple_table, ple_reg_ptr, ple_reg_chunks, d_ple_prefault_sink);
      if (r != cudaSuccess || !d_ple_table) {
        cleanup();
        return false;
      }
      ple_enabled = true;
    }
    for (int i = 0; i < 64; ++i) {
      slot_ema_acc[i] = 4.0f;
      slot_z_ratio_ema[i] = 1.0f;
      slot_use_small[i] = 0;
      slot_last_pos[i] = -1;
      slot_last_k[i] = 15;
    }
    if (galaxy_dyn_pmin_enabled()) {
      if (dyn_pmin_state.init(kMaxBatchSlots + 1, kGalaxyPMinDefault,
                              /*force_enable=*/true, /*force_disable=*/false,
                              /*window_len=*/6, eng->stream) == cudaSuccess) {
        fprintf(stderr, "[GALAXY-G2.2-DYN-PMIN] Enabled on-device dynamic p_min bandit (%d slots, range [%.2f, %.2f])\n",
                dyn_pmin_state.max_slots, kGalaxyPMinMin, kGalaxyPMinMax);
      }
    }
    // [Wave 13-A] Allocate ~12.4 KiB total disjoint buffers for sampled OVL draft & Superluminal sampled Trust-Burst
    (void)sampled_ovl_buf.init(sizeof(SlotSpecParams), kSstMaxBlock, kSstMaxQSupport);
    (void)sampled_tb_buf.init(kSstMaxQSupport);
    (void)sampled_tree_alt_q_buf.init(kSstMaxAltBranches, kSstMaxAltChildSlots, kSstMaxQSupport);
    fprintf(stderr, "[STRATA-SPEC-DEVLOOP] Initialized on-device CUDA conditional DFlash2 loop (ple_gpu=%d, sampled=1, batch=1, dyn_pmin=%d, sst_ovl=%d, sst_tb=%d, sst_t4=%d)\n",
            ple_enabled ? 1 : 0, dyn_pmin_state.enabled ? 1 : 0,
            sampled_ovl_buf.is_ready() ? 1 : 0, sampled_tb_buf.is_ready() ? 1 : 0,
            sampled_tree_alt_q_buf.is_ready() ? 1 : 0);
    return true;
  }

  static inline size_t devloop_max_graphs_cap() {
    static const size_t cap = []() {
      const char* ev = getenv("STRATA_DEVLOOP_MAX_GRAPHS");
      if (!ev || !ev[0]) return static_cast<size_t>(4);
      const int v = atoi(ev);
      return static_cast<size_t>(v < 1 ? 1 : (v > 64 ? 64 : v));
    }();
    return cap;
  }

  // [W15-C] Destroy oldest conditional WHILE graph across `graphs` + `batch_graphs` (never evicting the keep key).
  bool evict_lru_conditional_graph(uint64_t keep_single_key, bool has_keep_single,
                                   uint32_t keep_batch_key, bool has_keep_batch) {
    bool found_single = false;
    bool found_batch = false;
    uint64_t best_tick = 0;
    auto best_s = graphs.end();
    auto best_b = batch_graphs.end();
    for (auto it = graphs.begin(); it != graphs.end(); ++it) {
      if (has_keep_single && it->first == keep_single_key) continue;
      if ((!found_single && !found_batch) || it->second.lru_tick < best_tick) {
        best_tick = it->second.lru_tick;
        best_s = it;
        found_single = true;
        found_batch = false;
      }
    }
    for (auto it = batch_graphs.begin(); it != batch_graphs.end(); ++it) {
      if (has_keep_batch && it->first == keep_batch_key) continue;
      if ((!found_single && !found_batch) || it->second.lru_tick < best_tick) {
        best_tick = it->second.lru_tick;
        best_b = it;
        found_batch = true;
        found_single = false;
      }
    }
    if (!found_single && !found_batch) return false;
    if (eng && eng->stream) (void)cudaStreamSynchronize(eng->stream);
    if (found_single) {
      const uint64_t ek = best_s->first;
      destroy_graph_entry(best_s->second);
      graphs.erase(best_s);
      fprintf(stderr, "[STRATA-SPEC-DEVLOOP] LRU-evicted single conditional graph (key=0x%016llx, remaining=%zu)\n",
              static_cast<unsigned long long>(ek), graphs.size() + batch_graphs.size());
    } else {
      const uint32_t ek = best_b->first;
      destroy_graph_entry(best_b->second);
      batch_graphs.erase(best_b);
      fprintf(stderr, "[STRATA-SPEC-DEVLOOP] LRU-evicted batch conditional graph (key=0x%08x, remaining=%zu)\n",
              ek, graphs.size() + batch_graphs.size());
    }
    return true;
  }

  void invalidate_graphs() {
    for (auto& kv : graphs) {
      destroy_graph_entry(kv.second);
    }
    graphs.clear();
    for (auto& kv : batch_graphs) {
      destroy_graph_entry(kv.second);
    }
    batch_graphs.clear();
  }

  void cleanup() {
    invalidate_graphs();
    failed_tb_keys.clear();
    lru_clock = 0;
    short_bitmap_vmap_checked = nullptr;
    if (ple_reg_ptr != nullptr) {
      (void)cudaHostUnregister(ple_reg_ptr);
      ple_reg_ptr = nullptr;
    }
    for (void* cp : ple_reg_chunks) {
      if (cp != nullptr) (void)cudaHostUnregister(cp);
    }
    ple_reg_chunks.clear();
    auto df = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto hf = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    df(d_ple_prefault_sink);
    df(d_hop2_slot_params);
    df(d_gm_tree_parent);
    df(d_gm_force_stop);
    df(d_gm_round_n);
    df(d_gm_round_toks);
    df(d_gm_b_row_offsets);
    df(d_gm_b_row_counts);
    df(d_gm_b_lane_is_tree);
    df(d_gm_b_tree_parent);
    df(d_gm_b_round_n);
    df(d_gm_b_round_toks);
    df(d_ctl); hf(h_ctl); df(d_gen_ids); hf(h_gen_ids);
    df(d_b_ctl); hf(h_b_ctl); df(d_b_gen_ids); hf(h_b_gen_ids);
    df(d_cpu_hints); hf(h_cpu_hints);
    sampled_ovl_buf.cleanup();
    sampled_tb_buf.cleanup();
    sampled_tree_alt_q_buf.cleanup();
    dyn_pmin_state.destroy();
    df(d_ple_cfg);
    d_ple_table = nullptr;
    ple_enabled = false;
    eng = nullptr;
  }

  ~StrataSpecDevLoop() { cleanup(); }

  // [v16] Guarantee E.d_w2_in_shortlist / E.h_w2_in_shortlist covers no tokens outside E.d_mtp_draft_vocab_map
  // when Planar-P6 shortlist + DynCtx is active. Preserves prefill dyn_ctx if loader already built the bitmap;
  // otherwise lazily builds it once (outside CUDA graph capture) and backfills active slots from prompt history.
  void ensure_short_vocab_dyn_bitmap() {
    if (!eng || !df2_dyn_ctx_enabled()) return;
    Qwen38Engine& E = *eng;
    if (!E.d_mtp_draft_vocab_map || E.lm_head_mtp_short.rows <= 0 || E.cfg.vocab <= 0) return;
    if (short_bitmap_vmap_checked == E.d_mtp_draft_vocab_map && E.d_w2_in_shortlist != nullptr) return;

    const int32_t v_short = E.lm_head_mtp_short.rows;
    const int32_t V = E.cfg.vocab;
    std::vector<int32_t> h_vmap(static_cast<size_t>(v_short));
    if (cudaMemcpyAsync(h_vmap.data(), E.d_mtp_draft_vocab_map,
                        static_cast<size_t>(v_short) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, E.stream) != cudaSuccess ||
        cudaStreamSynchronize(E.stream) != cudaSuccess) {
      (void)cudaGetLastError();
      return;
    }

    bool need_rebuild = (E.d_w2_in_shortlist == nullptr || static_cast<int32_t>(E.h_w2_in_shortlist.size()) != V);
    if (!need_rebuild) {
      std::vector<uint8_t> in_short(static_cast<size_t>(V), 0u);
      for (int32_t r = 0; r < v_short; ++r) {
        const int32_t tid = h_vmap[static_cast<size_t>(r)];
        if (tid >= 0 && tid < V) in_short[static_cast<size_t>(tid)] = 1u;
      }
      if (V > 248069) {
        static constexpr int32_t kSpec6[6] = {248044, 248046, 248058, 248059, 248068, 248069};
        for (int32_t id : kSpec6) in_short[static_cast<size_t>(id)] = 1u;
      }
      for (int32_t t = 0; t < V; ++t) {
        if (E.h_w2_in_shortlist[static_cast<size_t>(t)] != 0u && in_short[static_cast<size_t>(t)] == 0u) {
          need_rebuild = true;
          break;
        }
      }
    }
    if (need_rebuild) {
      E.rebuild_w2_shortlist_bitmap(h_vmap.data(), v_short);
      const int32_t max_sid = std::min<int32_t>(E.batch_pool_cap, Qwen38Engine::kDf2DynSlots);
      for (int32_t sid = 0; sid < max_sid; ++sid) {
        if (static_cast<size_t>(sid) < E.slot_suffix_caches.size() &&
            !E.slot_suffix_caches[static_cast<size_t>(sid)].cur_toks.empty()) {
          const auto& toks = E.slot_suffix_caches[static_cast<size_t>(sid)].cur_toks;
          E.df2_dyn_ctx_ingest_prefill(sid, toks.data(), static_cast<int32_t>(toks.size()), 0);
        } else if (static_cast<size_t>(sid) < E.slot_tok_hists.size() &&
                   !E.slot_tok_hists[static_cast<size_t>(sid)].empty()) {
          const auto& toks = E.slot_tok_hists[static_cast<size_t>(sid)];
          E.df2_dyn_ctx_ingest_prefill(sid, toks.data(), static_cast<int32_t>(toks.size()), 0);
        }
      }
    }
    short_bitmap_vmap_checked = E.d_mtp_draft_vocab_map;
  }

  GraphEntry* get_or_build(int32_t K, int32_t T, int32_t tree_mode, bool is_sampled, int32_t adapt_mode,
                           const RawMatrixDesc& df_lm, const int32_t* df_vmap,
                           const RawMatrixDesc* rescore_lm,
                           bool allow_short_direct = false,
                           bool force_no_tb = false,
                           int32_t fused_topk_mode = 0,
                           bool async_gram_on = false,
                           int32_t gm_slot_id = 0) {
    Qwen38Engine& E = *eng;
#if !(defined(CUDART_VERSION) && CUDART_VERSION >= 12080)
    adapt_mode = 0;
#endif
    if (K < 6) adapt_mode = 0;
    if (async_gram_on) {
      if (!E.gm_rt.initialized || !ensure_gm_devloop_bufs()) return nullptr;
      fused_topk_mode = 0;
    }
    const bool hd_lenient_on =
        (!async_gram_on && !is_sampled && E.hd_spec_rt.cfg.is_lenient_active() &&
         E.hd_spec_rt.d_ver_log_z != nullptr && E.hd_spec_rt.d_ver_draft_l != nullptr &&
         E.d_ver_p1_max_l != nullptr && E.d_ver_p1_argmax != nullptr &&
         (kSdlMaxExtK + 1) <= E.hd_spec_rt.max_ver_m);
    // [Wave 13-A] Superluminal-ONLY (:8086) sampled lenient soft boost; strictly FALSE on :8085 Lossless!
    const bool hd_sampled_boost_on =
        (!async_gram_on && is_sampled && E.hd_spec_rt.cfg.is_lenient_active() && sampled_hd_soft_boost_enabled());
    const bool hd_short_direct =
        (!async_gram_on && !is_sampled && allow_short_direct &&
         E.target_lm_shortlist.active && E.lm_head_target_short.ptr != nullptr &&
         (kSdlMaxExtK + 1) <= E.target_lm_shortlist.max_M &&
         E.hd_spec_rt.d_ver_log_z != nullptr && E.hd_spec_rt.d_ver_draft_l != nullptr &&
         E.d_ver_p1_max_l != nullptr && E.d_ver_p1_argmax != nullptr &&
         E.d_logits != nullptr &&
         E.grammar_bitmap_cap == 0);
    // [v17 A1] Lossless Glimmer-Style RoPE-Offset Hop-2 Cascade (B_df=8 + B_df=8 -> K=14, greedy & sampled, 0.000000 KL!)
    const bool hop2_cascade_on =
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
        (!force_no_tb && adapt_mode == 2 && T == 1 &&
         K >= 4 && K <= 7 && E.df2.cfg.block_size == 8 &&
         sdl_df2_hop2_cascade_enabled() &&
         E.df2.d_b_draft_q != nullptr &&
         (!is_sampled || (sampled_tb_buf.is_ready() &&
                          d_hop2_slot_params != nullptr &&
                          E.df2.d_b_q_ids != nullptr && E.df2.d_b_q_probs != nullptr &&
                          E.d_slot_spec_params != nullptr)));
#else
        false;
#endif
    const bool hop2_selfkv_on =
        (hop2_cascade_on && sdl_df2_hop2_selfkv_enabled() &&
         E.df2.d_ovl_kc != nullptr && E.df2.d_ovl_vc != nullptr);
    const bool wide_tree_s16_on =
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
        (adapt_mode == 2 && T == 1 && K >= 4 && K <= 7 && tree_mode > 0 && sdl_wide_tree_s16_enabled());
#else
        false;
#endif
    const bool hd_trust_burst_on =
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
        (!hop2_cascade_on && !force_no_tb && adapt_mode == 2 && K >= 7 && K < kSdlMaxExtK && T == 1 &&
         E.hd_spec_rt.cfg.is_trust_burst_active() &&
         E.hd_spec_rt.cfg.trust_burst_k > K &&
         E.df2.d_b_draft_q != nullptr &&
         (!is_sampled || (E.hd_spec_rt.cfg.is_lenient_active() &&
                          sampled_hd_trust_burst_enabled() &&
                          sampled_tb_buf.is_ready() &&
                          E.df2.d_b_q_ids != nullptr && E.df2.d_b_q_probs != nullptr &&
                          E.d_slot_spec_params != nullptr)));
#else
        false;
#endif
    const bool any_burst_on = (hop2_cascade_on || hd_trust_burst_on);
    static const bool no_l20_probe = []() {
      const char* ev = getenv("STRATA_NO_L20_PROBE");
      return (ev && atoi(ev) != 0);
    }();
    static const bool no_hd_l20 = []() {
      const char* ev = getenv("STRATA_NO_HD_L20");
      return (ev && atoi(ev) != 0);
    }();
    static const bool hd_allow_sl12 = []() {
      const char* ev = getenv("STRATA_HD_ALLOW_SL12");
      return (ev && atoi(ev) != 0);
    }();
    static const float hd_l20_tau_boost = []() {
      const char* ev = getenv("STRATA_HD_L20_TAU_BOOST");
      if (!ev || !ev[0]) return 0.08f;
      return std::max<float>(0.0f, std::min<float>(0.25f, static_cast<float>(atof(ev))));
    }();
    static const bool no_hd_ovl_with_tb = []() {
      const char* ev = getenv("STRATA_NO_HD_OVL_WITH_TB");
      return (ev && atoi(ev) != 0);
    }();
    const bool l12_on =
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
        (!async_gram_on && (!hd_lenient_on || hd_allow_sl12) && df2_sl12_enabled() && !is_sampled && T == 1 &&
         E.df2.l12_split_supported &&
         E.df2.l12_probe.loaded && E.df2.l12_probe.enabled &&
         E.df2.l12_probe.d_wh != nullptr && E.df2.l12_probe.d_p_rej != nullptr &&
         E.d_res_hc != nullptr && E.d_emb != nullptr && E.cfg.n_layers >= 24);
#else
        false;
#endif
    static const bool force_hd_l20 = []() {
      const char* ev = getenv("STRATA_FORCE_HD_L20");
      return (ev && atoi(ev) != 0);
    }();
    static const bool sampled_l20_compact = []() {
      const char* ev = getenv("STRATA_SAMPLED_L20_COMPACT");
      return (ev && atoi(ev) != 0);
    }();
    const bool skip_before_l20 =
        ((E.hd_sparsity.moe_skip_mask & ((1ULL << 20) - 1ULL)) != 0ULL);
    const bool l20_on =
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
        (!async_gram_on && (!hd_lenient_on || (!no_hd_l20 && (!skip_before_l20 || force_hd_l20))) &&
         !no_l20_probe && (!is_sampled || sampled_l20_compact) && T == 1 &&
         E.l20_probe.loaded && E.l20_probe.enabled &&
         E.l20_probe.d_wh != nullptr && E.l20_probe.d_p_rej != nullptr &&
         E.d_res_hc != nullptr && E.d_emb != nullptr && E.cfg.n_layers >= 24 &&
         (!E.df2.loaded || E.df2.max_tap_layer >= 20));
#else
        false;
#endif
    const bool gpu_sfx_on =
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
        (gpu_suffix_enabled() && (!is_sampled || sampled_gpu_suffix_enabled()) &&
         adapt_mode == 2 && K >= 7 && T == 1 &&
         E.d_sdl_hist_toks != nullptr && E.d_sdl_hist_len != nullptr &&
         (!is_sampled || (E.df2.d_b_draft_q != nullptr && E.df2.d_b_q_ids != nullptr &&
                          E.df2.d_b_q_probs != nullptr)));
#else
        false;
#endif
    const bool cpu_hint_on =
        (gpu_sfx_on &&
         (is_sampled ? sampled_cpu_suffix_hints_enabled() : cpu_suffix_hints_enabled()) &&
         d_cpu_hints != nullptr);
    const int32_t eff_max_tree_br = compute_eff_max_tree_branches(is_sampled, tree_mode, df2_tree_max_branches());
    const bool sampled_ovl_ok =
        (!is_sampled || (sampled_ovl_draft_enabled(df2_overlap_draft_enabled()) &&
                         sampled_ovl_buf.is_ready() &&
                         sampled_ovl_buf.d_ovl_slot_params != nullptr &&
                         E.df2.d_b_draft_q != nullptr && E.df2.d_b_q_ids != nullptr &&
                         E.df2.d_b_q_probs != nullptr));
    const bool ovl_draft_on =
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
        (!async_gram_on && (!hd_trust_burst_on || !no_hd_ovl_with_tb) && df2_overlap_draft_enabled() &&
         sampled_ovl_ok && adapt_mode == 2 && T == 1 && K >= 6 &&
         E.df2_proj_stream != nullptr &&
         E.df2.d_b_pre_k != nullptr && E.df2.d_b_pre_v != nullptr &&
         E.df2.d_ovl_kc != nullptr && E.df2.d_ovl_vc != nullptr &&
         E.df2.d_ovl_active != nullptr && E.df2.d_ovl_drafts_out != nullptr &&
         (df_lm.qtype == GGML_W2 || df_lm.qtype == GGML_NVFP4) &&
         E.can_df2_preproj(K + 1, true, true, false));
#else
        false;
#endif
    const bool ovl_map_on = (ovl_draft_on && sdl_ovl_map_enabled());
    const int32_t ovl_tree_expl = sdl_ovl_tree_explicit();
    const bool eff_ovl_tree_en = (ovl_tree_expl >= 0) ? (ovl_tree_expl != 0) : ovl_map_on;
    // Slot ID is read dynamically from &d_ctl->slot_id inside the graph so one
    // captured single-slot graph serves all 64 slots under async grammar.
    (void)gm_slot_id;
    const uint64_t key = (static_cast<uint64_t>(async_gram_on ? 1ULL : 0ULL) << 35) |
                         (static_cast<uint64_t>(ovl_map_on ? 1ULL : 0ULL) << 34) |
                         (static_cast<uint64_t>(wide_tree_s16_on ? 1ULL : 0ULL) << 33) |
                         (static_cast<uint64_t>(hop2_selfkv_on ? 1ULL : 0ULL) << 32) |
                         (static_cast<uint64_t>(hop2_cascade_on ? 1ULL : 0ULL) << 31) |
                         (static_cast<uint64_t>(fused_topk_mode & 0x3) << 29) |
                         (static_cast<uint64_t>(cpu_hint_on ? 1u : 0u) << 28) |
                         (static_cast<uint64_t>(hd_sampled_boost_on ? 1u : 0u) << 27) |
                         (static_cast<uint64_t>(hd_trust_burst_on ? 1u : 0u) << 26) |
                         (static_cast<uint64_t>(hd_short_direct ? 1u : 0u) << 25) |
                         (static_cast<uint64_t>(hd_lenient_on ? 1u : 0u) << 24) |
                         (static_cast<uint64_t>(eff_max_tree_br & 0x7) << 21) |
                         (static_cast<uint64_t>(ovl_draft_on ? 1u : 0u) << 20) |
                         (static_cast<uint64_t>(l12_on ? 1u : 0u) << 19) |
                         (static_cast<uint64_t>(gpu_sfx_on ? 1u : 0u) << 18) |
                         (static_cast<uint64_t>(l20_on ? 1u : 0u) << 17) |
                         (static_cast<uint64_t>(adapt_mode & 0x3) << 15) |
                         (static_cast<uint64_t>(is_sampled ? 1u : 0u) << 14) |
                         (static_cast<uint64_t>(tree_mode & 0x3) << 12) |
                         (static_cast<uint64_t>(std::max<int32_t>(0, T - 1)) << 8) |
                         static_cast<uint64_t>(K & 0xFF);
    const float* cur_df2_feat = E.df2.d_feat_buf;
    const int32_t cur_df2_cap = E.df2.feat_cap;
    const void* cur_lp_work = E.loop_pack.loaded ? E.loop_pack.d_work_buf : nullptr;
    const int32_t cur_lp_cap = E.loop_pack.loaded ? E.loop_pack.scratch_cap_m : 0;
    const int32_t cur_lp_s2_cap = E.loop_pack.loaded ? E.loop_pack.s2_scratch_cap_m : 0;
    const void* cur_l20_wh = l20_on ? static_cast<const void*>(E.l20_probe.d_wh) : nullptr;
    const void* cur_l12_wh = l12_on ? static_cast<const void*>(E.df2.l12_probe.d_wh) : nullptr;
    const uint64_t* cur_l0_sig = E.df2.d_l0_router_sig;
    const bool dyn_on = (df2_dyn_ctx_enabled() && E.d_w2_in_shortlist != nullptr &&
                         E.d_df2_dyn_ctx_ids != nullptr && E.d_df2_dyn_ctx_cnt != nullptr &&
                         E.d_df2_dyn_ctx_cursor != nullptr);
    const int32_t* cur_dyn_ids = dyn_on ? E.d_df2_dyn_ctx_ids : nullptr;
    const uint8_t* cur_w2_sl   = dyn_on ? E.d_w2_in_shortlist : nullptr;
    const int32_t* cur_sdl_hist = E.d_sdl_hist_toks;
    const uint8_t* cur_hd_short_lm = hd_short_direct ? E.lm_head_target_short.ptr : nullptr;
#ifdef STRATA_HIP_AMD
    const void* cur_mix1_rot = nullptr;
#else
    const void* cur_mix1_rot = E.mix1_tc_ws.d_rot_buf;
#endif
    const float* cur_sampled_ovl_q = (is_sampled && ovl_draft_on) ? sampled_ovl_buf.d_ovl_draft_q : nullptr;
    const float* cur_sampled_tb_q  = (is_sampled && any_burst_on) ? sampled_tb_buf.d_pfx_draft_q : nullptr;
    const float* cur_sampled_alt_q = (is_sampled && eff_max_tree_br >= 3) ? sampled_tree_alt_q_buf.d_alt_draft_q : nullptr;
    const float  cur_hd_eps        = (hd_lenient_on || hd_sampled_boost_on) ? E.hd_spec_rt.cfg.lenient_eps : 0.0f;
    const float  cur_hd_tbp        = hd_trust_burst_on ? E.hd_spec_rt.cfg.trust_burst_p : 0.0f;
    const void*  cur_gm_arena      = async_gram_on ? E.gm_rt.arena_dev_ptr() : nullptr;
    if (any_burst_on && failed_tb_keys.find(key) != failed_tb_keys.end()) {
      return nullptr;
    }
    auto it = graphs.find(key);
    if (it != graphs.end() && entry_ready(it->second) &&
        it->second.df_lm_ptr == df_lm.ptr &&
        it->second.df2_feat_ptr == cur_df2_feat &&
        it->second.df2_feat_cap == cur_df2_cap &&
        it->second.loop_work_ptr == cur_lp_work &&
        it->second.loop_scratch_cap == cur_lp_cap &&
        it->second.loop_s2_cap == cur_lp_s2_cap &&
        it->second.l20_wh_ptr == cur_l20_wh &&
        it->second.l12_wh_ptr == cur_l12_wh &&
        it->second.l0_sig_ptr == cur_l0_sig &&
        it->second.dyn_ctx_ids_ptr == cur_dyn_ids &&
        it->second.w2_shortlist_ptr == cur_w2_sl &&
        it->second.sdl_hist_ptr == cur_sdl_hist &&
        it->second.hd_short_lm_ptr == cur_hd_short_lm &&
        it->second.mix1_rot_ptr == cur_mix1_rot &&
        it->second.sampled_ovl_q_ptr == cur_sampled_ovl_q &&
        it->second.sampled_tb_q_ptr == cur_sampled_tb_q &&
        it->second.sampled_alt_q_ptr == cur_sampled_alt_q &&
        it->second.hd_lenient_eps == cur_hd_eps &&
        it->second.hd_trust_burst_p == cur_hd_tbp &&
        it->second.gm_arena_ptr == cur_gm_arena) {
      it->second.lru_tick = ++lru_clock;
      return &it->second;
    }
    if (it != graphs.end()) {
      destroy_graph_entry(it->second);
      graphs.erase(it);
    }
    // [W15-C] Enforce concurrent conditional WHILE graph LRU cap before creating/instantiating a new graph.
    {
      const size_t max_graphs = devloop_max_graphs_cap();
      while (graphs.size() + batch_graphs.size() >= max_graphs) {
        if (!evict_lru_conditional_graph(key, true, 0u, false)) break;
      }
    }

    const int32_t S = K + 1;
    const int32_t inj_pad = (S <= 4) ? 4 : ((S <= 8) ? 8 : 16);
#ifdef STRATA_HIP_AMD
    SdlAqlLoop* loop = new SdlAqlLoop();
    if (!loop->alloc_sync_state()) {
      delete loop;
      return nullptr;
    }
    SdlCondHandle h_loop = loop->d_cond;
    const int32_t* d_tas   = (tree_mode > 0) ? &d_ctl->cur_tree_alt_start : nullptr;
    const int32_t* d_rb_as = (tree_mode > 0) ? &d_ctl->rb_alt_start : nullptr;
    const int32_t* d_rb_ac = (tree_mode > 0) ? &d_ctl->rb_alt_cnt   : nullptr;
    const bool use_defer_dl = (E.gdn_defer_ready(T) && S <= kGdnMaxPendS);
    const bool want_alt1    = (tree_mode > 0 && eff_max_tree_br >= 3);
    const bool want_alt2    = (tree_mode > 0 && eff_max_tree_br >= 4);
    static const bool no_w2_zcal_hip = []() {
      const char* ev = getenv("STRATA_NO_W2_ZCAL");
      return (ev && atoi(ev) != 0);
    }();
    int dev_id = 0;
    (void)hipGetDevice(&dev_id);
    cudaStream_t saved_copy_stream = E.copy_stream;
    E.copy_stream = nullptr;
    E.sdl_aql_capturing = true;
    const bool hip_cap_ok = loop->capture(E.stream, dev_id, [&](hipStream_t st) {
      E.df2.enqueue_draft_batch(
          E.cublas, 1, K, E.tok_embd, df_lm, df_vmap,
          E.d_slot_spec_params, nullptr, 0, 0,
          E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, st, rescore_lm,
          tree_mode, false, nullptr, nullptr, (tree_mode > 0 && eff_max_tree_br >= 3), false, eff_max_tree_br,
          nullptr, 0, (is_sampled && want_alt1) ? &sampled_tree_alt_q_buf : nullptr);
      k_sdl_prep_verify<<<1, 32, 0, st>>>(
          d_ctl, E.df2.d_b_anchor_tok, E.df2.d_b_pos0, E.df2.d_b_drafts_out, E.df2.d_b_n_valid,
          (tree_mode > 0) ? E.df2.d_b_alt_drafts : nullptr,
          (tree_mode > 0) ? E.df2.d_b_alt_k : nullptr,
          is_sampled ? E.df2.d_b_draft_q : nullptr,
          is_sampled ? E.df2.d_b_q_ids : nullptr,
          is_sampled ? E.df2.d_b_q_probs : nullptr,
          (is_sampled && tree_mode > 0) ? E.df2.d_b_alt_draft_q : nullptr,
          (is_sampled && tree_mode > 0) ? E.df2.d_b_alt_q_ids : nullptr,
          (is_sampled && tree_mode > 0) ? E.df2.d_b_alt_q_probs : nullptr,
          E.d_b_pos, E.d_step_toks, E.d_ver_row_draft_tok,
          is_sampled ? E.d_ver_row_draft_q : nullptr,
          is_sampled ? E.d_ver_row_q_ids : nullptr,
          is_sampled ? E.d_ver_row_q_probs : nullptr,
          want_alt1 ? E.df2.d_b_alt1_drafts : nullptr,
          want_alt1 ? E.df2.d_b_alt1_k : nullptr,
          want_alt2 ? E.df2.d_b_alt2_drafts : nullptr,
          want_alt2 ? E.df2.d_b_alt2_k : nullptr,
          (is_sampled && want_alt1) ? sampled_tree_alt_q_buf : SampledTreeAltQBuf{});
      if (async_gram_on) {
        k_sdl_gm_prep_tree_parents<<<1, 64, 0, st>>>(d_ctl, S, d_gm_tree_parent);
        neutr_grammar::k_neutr_grammar_publish_single<<<1, 64, 0, st>>>(
            E.gm_rt.arena_dev_ptr(), E.gm_rt.d_cur_epoch,
            E.gm_rt.d_slot_commit_seq, E.gm_rt.d_slot_emitted_count, E.gm_rt.d_slot_emitted_toks,
            E.gm_rt.d_slot_active, E.gm_rt.d_slot_gen,
            0, 0ULL, E.d_step_toks, S, nullptr, d_gm_tree_parent, 1, &d_ctl->slot_id);
      }
      if (ple_enabled) {
        k_sdl_ple_lookup_batch<<<static_cast<unsigned>(S), 512, 0, st>>>(
            E.d_step_toks, d_ctl, d_ple_cfg, d_ple_table, E.d_ple_emb);
      }
      const int32_t ver_lm_mode = (async_gram_on || is_sampled || hd_lenient_on) ? 4 : 5;
      E.enqueue_cuda_forward_batch(S, ver_lm_mode, true, false, true, S, 0, false, 0,
                                   nullptr, nullptr, -1, nullptr, nullptr, nullptr, T, d_tas);
      if (async_gram_on) {
        neutr_grammar::k_neutr_grammar_wait_ready<<<1, 32, 0, st>>>(
            E.gm_rt.arena_dev_ptr(), E.gm_rt.d_cur_epoch, E.gm_rt.d_fail_closed, d_gm_force_stop,
            E.gm_rt.wall_clock_khz);
        neutr_grammar::k_neutr_grammar_apply_compact_masks_f32<<<dim3(static_cast<unsigned>((E.cfg.vocab + 255) / 256), static_cast<unsigned>(S)), 256, 0, st>>>(
            E.d_logits, E.cfg.vocab, E.cfg.vocab, 0,
            E.gm_rt.arena_dev_ptr(), E.gm_rt.d_cur_epoch, E.gm_rt.d_fail_closed, -1.0e30f, d_gm_force_stop);
      }
      if (async_gram_on || is_sampled) {
        const bool use_splitv_p1 = (S <= 64 && E.d_flm_val != nullptr && E.d_ver_p1_max_l != nullptr);
        const bool use_splitv_p2 = (is_sampled && use_splitv_p1 && Qwen38Engine::splitv_pass2_enabled() && E.has_splitv_p2_bufs());
        if (use_splitv_p1) {
          k_spec_verify_pass1_splitv<<<dim3(kSpecSplitV, static_cast<unsigned>(S)), 256, 0, st>>>(
              E.d_logits, E.cfg.vocab, S, S, nullptr, nullptr,
              E.d_slot_spec_params, nullptr, 0, 0,
              E.d_flm_val, E.d_flm_idx, E.d_flm_ne_val, E.d_flm_ne_idx);
          k_spec_verify_pass1_reduce<<<static_cast<unsigned>(S), 32, 0, st>>>(
              E.d_flm_val, E.d_flm_idx, E.d_flm_ne_val, E.d_flm_ne_idx, S,
              E.d_ver_p1_max_l, E.d_ver_p1_argmax, E.d_ver_p1_noeos,
              use_splitv_p2 ? E.d_ver_p2_filt_cnt : nullptr);
          if (use_splitv_p2) {
            k_spec_verify_pass2_splitv<<<dim3(kSpecSplitV, static_cast<unsigned>(S)), 256, 0, st>>>(
                E.d_logits, E.cfg.vocab, S, S, nullptr, nullptr,
                E.d_slot_spec_params, nullptr, 0, 0,
                E.d_ver_p1_max_l,
                E.d_ver_p2_part_z, E.d_ver_p2_filt_cnt, E.d_ver_p2_filt_l, E.d_ver_p2_filt_i);
          }
        }
        const bool want_p_export = (is_sampled && (E.block_verify_enabled || !no_w2_zcal_hip) &&
                                    E.d_ver_p_ids && E.d_ver_p_probs && E.d_ver_p_nkeep);
        k_spec_verify_logits_batch<<<static_cast<unsigned>(S), 256, 0, st>>>(
            E.d_logits, E.cfg.vocab, S, S, nullptr, nullptr,
            E.d_slot_spec_params, E.d_ver_row_draft_tok,
            is_sampled ? E.d_ver_row_draft_q : nullptr,
            is_sampled ? E.d_ver_row_q_ids : nullptr,
            is_sampled ? E.d_ver_row_q_probs : nullptr,
            E.d_ver_accepted, E.d_ver_corr_tok,
            want_p_export ? E.d_ver_p_ids : nullptr,
            want_p_export ? E.d_ver_p_probs : nullptr,
            want_p_export ? E.d_ver_p_nkeep : nullptr,
            E.d_ver_noeos_tok, nullptr, 0, 0,
            use_splitv_p1 ? E.d_ver_p1_max_l : nullptr,
            use_splitv_p1 ? E.d_ver_p1_argmax : nullptr,
            use_splitv_p1 ? E.d_ver_p1_noeos : nullptr,
            use_splitv_p2 ? E.d_ver_p2_part_z : nullptr,
            use_splitv_p2 ? E.d_ver_p2_filt_cnt : nullptr,
            use_splitv_p2 ? E.d_ver_p2_filt_l : nullptr,
            use_splitv_p2 ? E.d_ver_p2_filt_i : nullptr);
      } else if (hd_lenient_on) {
        strata::hyperdrive::launch_hd_verify_pass1<SlotSpecParams>(
            E.d_logits, E.cfg.vocab, S, S, nullptr, nullptr,
            E.d_slot_spec_params, nullptr, 0, 0,
            E.d_ver_row_draft_tok,
            E.d_flm_val, E.d_flm_idx, E.d_flm_val2, E.d_flm_ne_val, E.d_flm_ne_idx,
            E.d_ver_p1_max_l, E.d_ver_p1_argmax, E.hd_spec_rt.d_ver_log_z,
            E.d_ver_noeos_tok, E.hd_spec_rt.d_ver_draft_l,
            E.d_ver_corr_tok, E.d_ver_accepted, E.hd_spec_rt.cfg, st);
      }
      k_sdl_commit_and_decide<<<1, 32, 0, st>>>(
          d_ctl, E.d_slot_spec_params, E.d_step_toks, E.d_ver_accepted, E.d_ver_corr_tok, E.d_ver_noeos_tok,
          is_sampled ? E.d_ver_p_ids : nullptr,
          is_sampled ? E.d_ver_p_probs : nullptr,
          is_sampled ? E.d_ver_p_nkeep : nullptr,
          is_sampled ? E.d_ver_row_draft_q : nullptr,
          is_sampled ? E.d_ver_row_q_ids : nullptr,
          is_sampled ? E.d_ver_row_q_probs : nullptr,
          E.d_b_m_acc, E.df2.d_b_anchor_tok, E.df2.d_b_pos0,
          E.df2.d_b_inj_src_idx, E.df2.d_b_inj_slot_id, E.df2.d_b_inj_pos,
          d_gen_ids, inj_pad, E.df2.d_b_z_ratio_ema, E.df2.d_b_ema_acc, h_loop,
          E.d_sdl_hist_toks, E.d_sdl_hist_len, kMaxBatchSlots + 1,
          nullptr, nullptr, nullptr, nullptr, nullptr,
          nullptr, nullptr, nullptr, nullptr, nullptr,
          0, nullptr,
          (hd_lenient_on || hd_sampled_boost_on) ? E.hd_spec_rt.cfg : strata::hyperdrive::HyperdriveSpecConfig{},
          hd_lenient_on ? E.d_ver_p1_max_l : nullptr,
          hd_lenient_on ? E.d_ver_p1_argmax : nullptr,
          hd_lenient_on ? E.hd_spec_rt.d_ver_log_z : nullptr,
          hd_lenient_on ? E.hd_spec_rt.d_ver_draft_l : nullptr,
          hd_lenient_on ? E.d_logits : nullptr,
          hd_lenient_on ? E.cfg.vocab : 0,
          nullptr, 0,
          hd_lenient_on ? E.hd_spec_rt.d_streak : nullptr,
          hd_lenient_on ? E.hd_spec_rt.d_tel : nullptr,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          is_sampled ? E.df2.d_b_p_min : nullptr,
          hd_sampled_boost_on ? 1 : 0);
      if (async_gram_on) {
        k_sdl_gm_finalize_round_single<<<1, 64, 0, st>>>(
            d_ctl, E.d_b_m_acc, d_gen_ids, E.gm_rt.d_fail_closed, d_gm_force_stop, h_loop,
            d_gm_round_n, d_gm_round_toks,
            E.df2.d_b_pos0, E.df2.d_b_inj_slot_id, inj_pad,
            E.d_sdl_hist_len, kMaxBatchSlots + 1);
        neutr_grammar::k_neutr_grammar_record_commit_single<<<1, 64, 0, st>>>(
            E.gm_rt.d_cur_epoch, 0, d_gm_round_n, d_gm_round_toks,
            E.gm_rt.d_slot_commit_seq, E.gm_rt.d_slot_emitted_count, E.gm_rt.d_slot_emitted_toks,
            0, E.gm_rt.d_fail_closed, &d_ctl->slot_id);
      }
      if (dyn_on) {
        k_df2_dyn_ctx_append_toks<<<1, 256, 0, st>>>(
            d_gen_ids, kMaxBurstToks, E.d_b_m_acc, 0, &d_ctl->gen_cnt,
            E.df2.d_b_slot_ids, 0, 1, kMaxBatchSlots + 1,
            E.d_w2_in_shortlist, E.cfg.vocab, kDf2DynCtxMax,
            E.d_df2_dyn_ctx_ids, E.d_df2_dyn_ctx_cnt, E.d_df2_dyn_ctx_cursor);
      }
      E.cuda_rollback_batch_seqs(1, S, false, T, d_rb_as, d_rb_ac, use_defer_dl);
      if (use_defer_dl) {
        E.cuda_commit_deferred_gdn(1, S, false, T, 0, 0, d_rb_as, d_rb_ac);
      } else {
        if (E.gdn_defer_ready(T)) {
          E.cuda_commit_deferred_gdn(1, S, false, T, 0, 0, d_rb_as, d_rb_ac);
        }
        if (E.d_b_gdn_S_buf_idx && E.d_b_gdn_S_bak) {
          k_gdn_flip_accepted_buf_idx<<<1, 64, 0, st>>>(
              E.d_b_gdn_S_buf_idx, E.d_b_slot_ids, E.d_b_m_acc, 1, S, nullptr, d_rb_as);
        }
      }
      if (E.can_df2_preproj(S, true, true, false)) {
        E.df2.enqueue_scatter_preproj_kv_batch_ragged(
            inj_pad, E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, st);
      } else {
        E.df2.enqueue_inject_batch_ragged(
            E.cublas, inj_pad, E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, st);
      }
    });
    E.sdl_aql_capturing = false;
    E.copy_stream = saved_copy_stream;
    if (!hip_cap_ok) {
      delete loop;
      return nullptr;
    }
    GraphEntry ge_hip{};
    ge_hip.df_lm_ptr        = df_lm.ptr;
    ge_hip.df2_feat_ptr     = cur_df2_feat;
    ge_hip.df2_feat_cap     = cur_df2_cap;
    ge_hip.loop_work_ptr    = cur_lp_work;
    ge_hip.loop_scratch_cap = cur_lp_cap;
    ge_hip.loop_s2_cap      = cur_lp_s2_cap;
    ge_hip.l0_sig_ptr       = cur_l0_sig;
    ge_hip.dyn_ctx_ids_ptr  = cur_dyn_ids;
    ge_hip.w2_shortlist_ptr = cur_w2_sl;
    ge_hip.sdl_hist_ptr     = cur_sdl_hist;
    ge_hip.hd_short_lm_ptr  = cur_hd_short_lm;
    ge_hip.mix1_rot_ptr     = cur_mix1_rot;
    ge_hip.hd_lenient_eps   = cur_hd_eps;
    ge_hip.hd_trust_burst_p = cur_hd_tbp;
    ge_hip.lru_tick         = ++lru_clock;
    ge_hip.gm_arena_ptr     = cur_gm_arena;
    ge_hip.aql_loop         = loop;
    auto res_hip = graphs.emplace(key, ge_hip);
    fprintf(stderr, "[STRATA-SPEC-DEVLOOP-HIP] Captured persistent %s loop (K=%d, S=%d, T=%d, tree=%d, sampled=%d, hd_len=%d, pkts=%d)\n",
            loop->aql_active ? "HSA-AQL" : "HIP-Graph", K, S, T, tree_mode, is_sampled ? 1 : 0,
            hd_lenient_on ? 1 : 0, loop->n_pkts);
    return &res_hip.first->second;
#else
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ex = nullptr;
    cudaGraphConditionalHandle h_loop = 0;
    cudaGraphConditionalHandle h_need_draft = 0;
    if (cudaGraphCreate(&g, 0) != cudaSuccess) return nullptr;
    if (cudaGraphConditionalHandleCreate(&h_loop, g, 0, 0) != cudaSuccess) {
      cudaGraphDestroy(g);
      return nullptr;
    }
    if (ovl_draft_on && cudaGraphConditionalHandleCreate(&h_need_draft, g, 0, 0) != cudaSuccess) {
      cudaGraphDestroy(g);
      return nullptr;
    }

    // Node 1: Seed device scalars & WHILE condition
    SpecDevLoopCtl* a_ctl = d_ctl;
    int32_t* a_eb_sid = E.d_b_slot_ids;
    int32_t* a_db_sid = E.df2.d_b_slot_ids;
    int32_t* a_anchor = E.df2.d_b_anchor_tok;
    int32_t* a_pos0   = E.df2.d_b_pos0;
    float*   a_pmin   = E.df2.d_b_p_min;
    float*   a_zema   = E.df2.d_b_z_ratio_ema;
    float*   a_aema   = E.df2.d_b_ema_acc;
    cudaGraphConditionalHandle a_h = h_loop;
    const uint8_t* a_w2_sl = cur_w2_sl;
    int32_t a_vocab = E.cfg.vocab;
    int32_t a_dcap  = kMaxBatchSlots + 1;
    int32_t* a_dids = dyn_on ? E.d_df2_dyn_ctx_ids : nullptr;
    int32_t* a_dcnt = dyn_on ? E.d_df2_dyn_ctx_cnt : nullptr;
    int32_t* a_dcur = dyn_on ? E.d_df2_dyn_ctx_cursor : nullptr;
    int32_t* a_htok = E.d_sdl_hist_toks;
    int32_t* a_hlen = E.d_sdl_hist_len;
    const GalaxyDynPMinSlot* a_dp_slots = dyn_pmin_state.enabled ? dyn_pmin_state.d_slots : nullptr;
    int32_t a_dp_cap = dyn_pmin_state.enabled ? dyn_pmin_state.max_slots : 0;
    void* seed_args[] = {&a_ctl, &a_eb_sid, &a_db_sid, &a_anchor, &a_pos0, &a_pmin, &a_zema, &a_aema, &a_h,
                         &a_w2_sl, &a_vocab, &a_dcap, &a_dids, &a_dcnt, &a_dcur, &a_htok, &a_hlen,
                         &a_dp_slots, &a_dp_cap};
    cudaKernelNodeParams kp{};
    kp.func = reinterpret_cast<void*>(k_sdl_seed);
    kp.gridDim = dim3(1, 1, 1);
    kp.blockDim = dim3(32, 1, 1);
    kp.kernelParams = seed_args;
    cudaGraphNode_t n_seed = nullptr;
    if (cudaGraphAddKernelNode(&n_seed, g, nullptr, 0, &kp) != cudaSuccess) {
      cudaGraphDestroy(g);
      return nullptr;
    }
    cudaGraphNode_t n_while_dep = n_seed;
    if (ovl_draft_on) {
      int32_t* oa_arg = E.df2.d_ovl_active;
      int32_t* on_arg = E.df2.d_ovl_n_valid;
      cudaGraphConditionalHandle hnd_arg = h_need_draft;
      void* sovl_args[] = {&oa_arg, &on_arg, &hnd_arg};
      cudaKernelNodeParams kp_ovl{};
      kp_ovl.func = reinterpret_cast<void*>(k_sdl_seed_ovl);
      kp_ovl.gridDim = dim3(1, 1, 1);
      kp_ovl.blockDim = dim3(32, 1, 1);
      kp_ovl.kernelParams = sovl_args;
      cudaGraphNode_t n_seed_ovl = nullptr;
      if (cudaGraphAddKernelNode(&n_seed_ovl, g, &n_seed, 1, &kp_ovl) != cudaSuccess) {
        cudaGraphDestroy(g);
        return nullptr;
      }
      n_while_dep = n_seed_ovl;
    }

    // Node 2: WHILE(h_loop) conditional body
    cudaGraphNodeParams np{};
    np.type = cudaGraphNodeTypeConditional;
    np.conditional.handle = h_loop;
    np.conditional.type = cudaGraphCondTypeWhile;
    np.conditional.size = 1;
    cudaGraphNode_t n_while = nullptr;
    if (dl_graph_add_node(&n_while, g, &n_while_dep, 1, &np) != cudaSuccess) {
      cudaGraphDestroy(g);
      return nullptr;
    }
    cudaGraph_t body = np.conditional.phGraph_out[0];

    static const bool no_w2_zcal_cap = []() {
      const char* ev = getenv("STRATA_NO_W2_ZCAL");
      if (ev && ev[0]) return atoi(ev) != 0;
      return true;  // V15: proven +16.23 tok/s (499.98) on full-vocab DF2
    }();

    // [M9-A3] + [v17 C1] RAII Overlapped Speculative Draft Hook (Draft || Target L36..L39+lm_head)
    struct OvlHookCtx {
      SpecDevLoopCtl* d_ctl;
      const int32_t*  d_step_toks;
      DFlash2State*   df2;
      int32_t         M_full;
      int32_t         ovl_map_en;
      int32_t         ovl_tree_en;
      float           ovl_map_tau;
      cudaGraphConditionalHandle h_ovl;
      cudaGraph_t     g_ovl_body;
      bool            ok;
    };
    auto ovl_hook_cb = [](void* ctx_v, int32_t /*M*/, cudaStream_t proj_stream) {
      OvlHookCtx* c = static_cast<OvlHookCtx*>(ctx_v);
      if (!c || !c->ok || !c->df2 || !c->g_ovl_body) return;
      k_sdl_ovl_gate<<<1, 32, 0, proj_stream>>>(
          c->d_ctl, c->d_step_toks,
          c->df2->d_ovl_anchor_tok, c->df2->d_ovl_pos0,
          c->df2->d_ovl_start_pos, c->df2->d_ovl_len,
          c->df2->d_ovl_spec_k_eff, c->df2->d_ovl_active,
          c->df2->d_ovl_p_min, c->M_full, c->h_ovl,
          c->ovl_tree_en, sdl_ovl_ema_frac(),
          c->df2->d_b_draft_q, sdl_ovl_tau(),
          c->df2->d_b_q_probs, sdl_ovl_pjoint_enabled() ? 1 : 0, sdl_ovl_tree_tau(),
          c->df2->d_b_q_ids, c->ovl_map_en, c->ovl_map_tau, &c->d_ctl->ovl_alt_pack);
      cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
      unsigned long long cid = 0;
      cudaGraph_t cg = nullptr;
      const cudaGraphNode_t* deps = nullptr;
      size_t nd = 0;
      if (sdl_stream_get_capture_info(proj_stream, &st, &cid, &cg, &deps, &nd) != cudaSuccess ||
          st != cudaStreamCaptureStatusActive || cg == nullptr) {
        c->ok = false;
        return;
      }
      cudaGraphNodeParams np_ovl{};
      np_ovl.type = cudaGraphNodeTypeConditional;
      np_ovl.conditional.handle = c->h_ovl;
      np_ovl.conditional.type = cudaGraphCondTypeIf;
      np_ovl.conditional.size = 1;
      cudaGraphNode_t n_if_ovl = nullptr;
      if (dl_graph_add_node(&n_if_ovl, cg, deps, nd, &np_ovl) != cudaSuccess) {
        c->ok = false;
        return;
      }
      cudaGraphNode_t n_child = nullptr;
      if (cudaGraphAddChildGraphNode(&n_child, np_ovl.conditional.phGraph_out[0], nullptr, 0, c->g_ovl_body) != cudaSuccess) {
        c->ok = false;
        return;
      }
      if (sdl_stream_update_capture_deps(proj_stream, &n_if_ovl, 1, cudaStreamSetCaptureDependencies) != cudaSuccess) {
        c->ok = false;
        return;
      }
    };

    struct OvlHookArm {
      DFlash2State* df2 = nullptr;
      OvlHookCtx ctx{};
      bool armed = false;
      bool arm(Qwen38Engine& E_, SpecDevLoopCtl* d_ctl_, cudaGraph_t root_g, int32_t M_full, int32_t ovl_k,
               const RawMatrixDesc& df_lm_, const int32_t* df_vmap_, const RawMatrixDesc* rescore_lm_,
               DFlash2State::OvlDraftHookFn cb,
               bool is_sampled_ = false,
               const SampledOvlDraftBuf* sampled_ovl_ = nullptr,
               int32_t ovl_tree_mode_ = 0,
               int32_t ovl_map_en_ = 0,
               int32_t ovl_tree_en_ = 0,
               float ovl_map_tau_ = 0.36f) {
        df2 = &E_.df2;
        ctx = OvlHookCtx{d_ctl_, E_.d_step_toks, &E_.df2, M_full, ovl_map_en_, ovl_tree_en_, ovl_map_tau_, 0, nullptr, true};
        if (cudaGraphConditionalHandleCreate(&ctx.h_ovl, root_g, 0, 0) != cudaSuccess) return false;
        CUDA_CHECK(cudaStreamSynchronize(E_.df2_proj_stream));
        CudaCaptureScopeGuard ovl_cap_guard(E_.df2_proj_stream);
        if (cudaStreamBeginCapture(E_.df2_proj_stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
        ovl_cap_guard.active = true;
        const SlotSpecParams* ovl_sp = nullptr;
        float*   ovl_dq = nullptr;
        int32_t* ovl_qi = nullptr;
        float*   ovl_qp = nullptr;
        float*   ovl_adq = nullptr;
        int32_t* ovl_aqi = nullptr;
        float*   ovl_aqp = nullptr;
        if (is_sampled_ && sampled_ovl_ != nullptr && sampled_ovl_->is_ready() &&
            sampled_ovl_->d_ovl_slot_params != nullptr) {
          SlotSpecParams* sp_dst = sampled_ovl_->slot_params_ptr<SlotSpecParams>();
          k_sampled_ovl_prep_slot_params<SlotSpecParams><<<1, 32, 0, E_.df2_proj_stream>>>(
              E_.d_slot_spec_params, sp_dst, &d_ctl_->rounds_done);
          ovl_sp = sp_dst;
          ovl_dq = sampled_ovl_->d_ovl_draft_q;
          ovl_qi = sampled_ovl_->d_ovl_q_ids;
          ovl_qp = sampled_ovl_->d_ovl_q_probs;
          if (sampled_ovl_->alt_is_ready()) {
            ovl_adq = sampled_ovl_->d_ovl_alt_draft_q;
            ovl_aqi = sampled_ovl_->d_ovl_alt_q_ids;
            ovl_aqp = sampled_ovl_->d_ovl_alt_q_probs;
          }
        }
        const int32_t eff_ovl_tree =
            (ovl_tree_mode_ > 0 && (!is_sampled_ || (ovl_adq != nullptr && ovl_aqi != nullptr && ovl_aqp != nullptr)))
                ? ovl_tree_mode_
                : 0;
        E_.df2.enqueue_overlapped_draft_single(
            ovl_k, E_.tok_embd, df_lm_, df_vmap_, E_.d_slot_spec_params,
            E_.cfg.is_neutr, E_.d_tbl, E_.d_excess, E_.d_tail, E_.df2_proj_stream, rescore_lm_,
            nullptr, nullptr, ovl_sp, ovl_dq, ovl_qi, ovl_qp,
            eff_ovl_tree, ovl_adq, ovl_aqi, ovl_aqp,
            (ovl_map_en_ != 0) ? &d_ctl_->ovl_alt_pack : nullptr);
        const cudaError_t ovl_end = cudaStreamEndCapture(E_.df2_proj_stream, &ctx.g_ovl_body);
        ovl_cap_guard.active = false;
        if (ovl_end != cudaSuccess || detail_cap::capture_err_tls() != cudaSuccess || ctx.g_ovl_body == nullptr) {
          if (ctx.g_ovl_body) { cudaGraphDestroy(ctx.g_ovl_body); ctx.g_ovl_body = nullptr; }
          (void)cudaGetLastError();
          return false;
        }
        E_.df2.ovl_draft_hook = cb;
        E_.df2.ovl_draft_ctx  = &ctx;
        armed = true;
        return true;
      }
      void disarm() {
        if (df2 && armed) {
          df2->ovl_draft_hook = nullptr;
          df2->ovl_draft_ctx  = nullptr;
        }
        armed = false;
      }
      ~OvlHookArm() {
        disarm();
        if (ctx.g_ovl_body) { cudaGraphDestroy(ctx.g_ovl_body); ctx.g_ovl_body = nullptr; }
      }
    };

    struct Df2OvlWaitGuard {
      Qwen38Engine& E_;
      bool active = true;
      explicit Df2OvlWaitGuard(Qwen38Engine& e) : E_(e) {
        E_.defer_df2_ovl_wait = true;
        E_.df2_preproj_wait_pending = false;
        E_.df2_ovl_wait_pending = false;
      }
      void wait_now() {
        if (active) {
          E_.wait_df2_ovl_done(E_.stream);
          E_.defer_df2_ovl_wait = false;
          active = false;
        }
      }
      ~Df2OvlWaitGuard() { wait_now(); }
    };

    const int32_t ovl_k = std::max<int32_t>(
        3, std::min<int32_t>(std::min<int32_t>(K + 1, sdl_ovl_max_k(K)),
                             std::min<int32_t>(E.df2.cfg.block_size - 1, kDf2MaxBlock - 1)));
    const bool devloop_tm_on = devloop_timing_enabled();
    const bool direct_cap = devloop_direct_cap_enabled();
    static const int32_t ovl_min_s = []() {
      const char* ev = getenv("STRATA_OVL_MIN_S");
      if (!ev || !ev[0]) return 4;
      return std::max<int32_t>(4, std::min<int32_t>(16, atoi(ev)));
    }();

    auto capture_one_round = [&](cudaGraph_t target_g, int32_t k_br, int32_t tree_br,
                                 bool include_draft = true, bool is_suffix_s16 = false) -> bool {
      const int32_t s_br = k_br + 1;
      const int32_t pad_br = (s_br <= 1) ? 1 : ((s_br <= 2) ? 2 : ((s_br <= 4) ? 4 : ((s_br <= 8) ? 8 : 16)));
      const int32_t* d_tas = (tree_br > 0) ? &d_ctl->cur_tree_alt_start : nullptr;
      const int32_t* d_rb_as = (tree_br > 0) ? &d_ctl->rb_alt_start : nullptr;
      const int32_t* d_rb_ac = (tree_br > 0) ? &d_ctl->rb_alt_cnt   : nullptr;
      const bool use_defer_dl = (E.gdn_defer_ready(T) && s_br <= kGdnMaxPendS);
      const bool want_alt1 = (tree_br > 0 && eff_max_tree_br >= 3);
      const bool want_alt2 = (tree_br > 0 && eff_max_tree_br >= 4);
      const bool can_ovl_br = (ovl_draft_on && (!is_suffix_s16 || (wide_tree_s16_on && ovl_map_on)) &&
                               s_br >= ovl_min_s &&
                               E.can_df2_preproj(s_br, true, true, false));
      const int32_t ovl_tree_mode_cap = (sdl_ovl_alt0_enabled() && tree_mode > 0) ? tree_mode : 0;
      const bool use_fused_topk = (is_sampled && fused_topk_mode > 0 && s_br <= 16);
      const int32_t sampled_lm_mode = use_fused_topk ? ((fused_topk_mode == 1) ? 8 : 9) : 4;

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
      // [LANE-C] 2E + [W8-B] + [M9-A3] + [W12-A/B]: Multi-Stage Early Pruning (SL12 -> SL20 sequential SWITCH cascade!)
      // Strictly enforces Wave 8 S=16 suffix-round guard (!is_suffix_s16 && s_br <= 15)!
      const int32_t ver_lm_mode_sw = is_sampled ? sampled_lm_mode : (hd_short_direct ? 7 : (hd_lenient_on ? 4 : 5));
      const bool l12_act = (l12_on && !is_suffix_s16 && s_br >= 6 && s_br <= 15);
      const bool l20_act = (l20_on && !is_suffix_s16 && s_br >= 6 && s_br <= 15);
      if (l12_act || l20_act) {
        auto emit_pre = [&]() {
          if (include_draft) {
            if (devloop_tm_on) k_sdl_ts_mark<<<1, 32, 0, E.stream>>>(d_ctl, 0);
            E.df2.enqueue_draft_batch(
                E.cublas, 1, k_br, E.tok_embd, df_lm, df_vmap,
                E.d_slot_spec_params, nullptr, 0, 0,
                E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, E.stream, rescore_lm,
                tree_br, adapt_mode == 2, nullptr, nullptr, (tree_br > 0 && eff_max_tree_br >= 3), false, eff_max_tree_br,
                nullptr, 0, (is_sampled && want_alt1) ? &sampled_tree_alt_q_buf : nullptr);
            if (devloop_tm_on) k_sdl_ts_mark<<<1, 32, 0, E.stream>>>(d_ctl, 1);
          }
          k_sdl_prep_verify<<<1, 32, 0, E.stream>>>(
              d_ctl, E.df2.d_b_anchor_tok, E.df2.d_b_pos0, E.df2.d_b_drafts_out, E.df2.d_b_n_valid,
              (tree_br > 0) ? E.df2.d_b_alt_drafts : nullptr,
              (tree_br > 0) ? E.df2.d_b_alt_k : nullptr,
              is_sampled ? E.df2.d_b_draft_q : nullptr,
              is_sampled ? E.df2.d_b_q_ids : nullptr,
              is_sampled ? E.df2.d_b_q_probs : nullptr,
              (is_sampled && tree_br > 0) ? E.df2.d_b_alt_draft_q : nullptr,
              (is_sampled && tree_br > 0) ? E.df2.d_b_alt_q_ids : nullptr,
              (is_sampled && tree_br > 0) ? E.df2.d_b_alt_q_probs : nullptr,
              E.d_b_pos, E.d_step_toks, E.d_ver_row_draft_tok,
              is_sampled ? E.d_ver_row_draft_q : nullptr,
              is_sampled ? E.d_ver_row_q_ids : nullptr,
              is_sampled ? E.d_ver_row_q_probs : nullptr,
              want_alt1 ? E.df2.d_b_alt1_drafts : nullptr,
              want_alt1 ? E.df2.d_b_alt1_k : nullptr,
              want_alt2 ? E.df2.d_b_alt2_drafts : nullptr,
              want_alt2 ? E.df2.d_b_alt2_k : nullptr,
              (is_sampled && want_alt1) ? sampled_tree_alt_q_buf : SampledTreeAltQBuf{});
          if (ple_enabled) {
            if (devloop_tm_on) k_sdl_ts_mark<<<1, 32, 0, E.stream>>>(d_ctl, 0);
            k_sdl_ple_lookup_batch<<<static_cast<unsigned>(s_br), 512, 0, E.stream>>>(
                E.d_step_toks, d_ctl, d_ple_cfg, d_ple_table, E.d_ple_emb);
            if (devloop_tm_on) k_sdl_ts_mark<<<1, 32, 0, E.stream>>>(d_ctl, 2);
          } else if (devloop_tm_on) {
            k_sdl_ts_mark<<<1, 32, 0, E.stream>>>(d_ctl, 0);
          }
          if (l12_act) {
            // Stage 1: Layers 0..11 on full s_br rows (l20_split_mode=3 -> FP32 d_res_hc!)
            E.enqueue_cuda_forward_batch(s_br, 5, true, false, true, s_br, 0, false, 0,
                                         nullptr, nullptr, -1, nullptr, nullptr, nullptr, T, d_tas, 0, nullptr, 3);
            k_l20_score_drafts_fp16<<<static_cast<unsigned>(s_br - 1), 256, 0, E.stream>>>(
                E.d_res_hc, nullptr, E.d_emb,
                E.df2.l12_probe.d_wh, E.df2.l12_probe.d_we, E.df2.l12_probe.d_bh, E.df2.l12_probe.d_be,
                E.df2.l12_probe.d_wout, E.df2.l12_probe.b_out,
                s_br, E.cfg.hidden, E.cfg.hc_count, E.df2.l12_probe.rank,
                E.df2.l12_probe.d_p_rej, E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail,
                &d_ctl->cur_tree_alt_start, &d_ctl->ext_active);
          } else {
            // SL20-only: Layers 0..19 on full s_br rows (l20_split_mode=1 -> FP32 d_res_hc!)
            E.enqueue_cuda_forward_batch(s_br, 5, true, false, true, s_br, 0, false, 0,
                                         nullptr, nullptr, -1, nullptr, nullptr, nullptr, T, d_tas, 0, nullptr, 1);
            k_l20_score_drafts_fp16<<<static_cast<unsigned>(s_br - 1), 256, 0, E.stream>>>(
                E.d_res_hc, nullptr, E.d_emb,
                E.l20_probe.d_wh, E.l20_probe.d_we, E.l20_probe.d_bh, E.l20_probe.d_be,
                E.l20_probe.d_wout, E.l20_probe.b_out,
                s_br, E.cfg.hidden, E.cfg.hc_count, E.l20_probe.rank,
                E.l20_probe.d_p_rej, E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail,
                &d_ctl->cur_tree_alt_start, &d_ctl->ext_active);
          }
        };

        std::vector<cudaGraphNode_t> cur_deps;
        if (direct_cap) {
          // Capture directly into target_g to avoid nested child-graph wrapper overhead inside SWITCH/WHILE.
          CUDA_CHECK(cudaStreamSynchronize(E.stream));
          CudaCaptureScopeGuard pre_cap_guard(E.stream);
          if (cudaStreamBeginCaptureToGraph(E.stream, target_g, nullptr, nullptr, 0,
                                            cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
          }
          pre_cap_guard.active = true;
          emit_pre();
          cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
          unsigned long long cid = 0;
          cudaGraph_t cg = nullptr;
          const cudaGraphNode_t* cd = nullptr;
          size_t cnd = 0;
          const cudaError_t ci = sdl_stream_get_capture_info(E.stream, &cs, &cid, &cg, &cd, &cnd);
          if (ci == cudaSuccess && cs == cudaStreamCaptureStatusActive && cd != nullptr && cnd > 0) {
            cur_deps.assign(cd, cd + cnd);
          }
          cudaGraph_t cap_pre = nullptr;
          const cudaError_t pre_end = cudaStreamEndCapture(E.stream, &cap_pre);
          pre_cap_guard.active = false;
          if (pre_end != cudaSuccess || detail_cap::capture_err_tls() != cudaSuccess || cur_deps.empty()) {
            (void)cudaGetLastError();
            return false;
          }
        } else {
          cudaGraph_t g_pre = nullptr;
          CUDA_CHECK(cudaStreamSynchronize(E.stream));
          CudaCaptureScopeGuard pre_cap_guard(E.stream);
          if (cudaStreamBeginCapture(E.stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
          }
          pre_cap_guard.active = true;
          emit_pre();
          const cudaError_t pre_end = cudaStreamEndCapture(E.stream, &g_pre);
          pre_cap_guard.active = false;
          if (pre_end != cudaSuccess || detail_cap::capture_err_tls() != cudaSuccess || g_pre == nullptr) {
            if (g_pre) cudaGraphDestroy(g_pre);
            (void)cudaGetLastError();
            return false;
          }

          cudaGraphNode_t n_pre = nullptr;
          if (cudaGraphAddChildGraphNode(&n_pre, target_g, nullptr, 0, g_pre) != cudaSuccess) {
            cudaGraphDestroy(g_pre);
            return false;
          }
          cudaGraphDestroy(g_pre);
          cur_deps.push_back(n_pre);
        }

        if (l12_act) {
          cudaGraphConditionalHandle h_l12_sw = 0;
          if (cudaGraphConditionalHandleCreate(&h_l12_sw, g, 0, 0) != cudaSuccess) return false;
          SpecDevLoopCtl* l12_ctl = d_ctl;
          const float* l12_prej = E.df2.l12_probe.d_p_rej;
          int32_t l12_mfull = s_br;
          float l12_tau = hd_lenient_on
                              ? fminf(0.95f, E.df2.l12_probe.tau + hd_l20_tau_boost)
                              : E.df2.l12_probe.tau;
          int32_t* l12_vdt = E.d_ver_row_draft_tok;
          cudaGraphConditionalHandle l12_hsw = h_l12_sw;
          void* l12_args[] = {&l12_ctl, &l12_prej, &l12_mfull, &l12_tau, &l12_vdt, &l12_hsw};
          cudaKernelNodeParams kp_l12{};
          kp_l12.func = reinterpret_cast<void*>(k_sdl_l12_switch_ctrl);
          kp_l12.gridDim = dim3(1, 1, 1);
          kp_l12.blockDim = dim3(32, 1, 1);
          kp_l12.kernelParams = l12_args;
          cudaGraphNode_t n_l12_dec = nullptr;
          if (cudaGraphAddKernelNode(&n_l12_dec, target_g, cur_deps.data(), cur_deps.size(), &kp_l12) != cudaSuccess) return false;

          cudaGraphNodeParams np_l12{};
          np_l12.type = cudaGraphNodeTypeConditional;
          np_l12.conditional.handle = h_l12_sw;
          np_l12.conditional.type = cudaGraphCondTypeSwitch;
          np_l12.conditional.size = static_cast<unsigned int>(s_br - 1);  // [bi] -> m_eff = bi + 2 in [2..s_br]
          cudaGraphNode_t n_l12_sw = nullptr;
          if (dl_graph_add_node(&n_l12_sw, target_g, &n_l12_dec, 1, &np_l12) != cudaSuccess) return false;

          for (int32_t bi = 0; bi < s_br - 1; ++bi) {
            const int32_t m_eff = bi + 2;
            OvlHookArm ovl_arm;
            const bool arm_ovl = (!l20_act && can_ovl_br && m_eff == s_br);
            if (arm_ovl && !ovl_arm.arm(E, d_ctl, g, s_br, ovl_k, df_lm, df_vmap, rescore_lm, ovl_hook_cb,
                                        false, nullptr, ovl_tree_mode_cap,
                                        ovl_map_on ? 1 : 0, eff_ovl_tree_en ? 1 : 0, sdl_ovl_map_tau())) {
              return false;
            }
            Qwen38Engine::HdShortFbGraphGuard fb_guard(E, g);  // [Wave 12 / W12-A+B] arms cudaGraphCondTypeIf(h_short_fb) on root graph g!
            CUDA_CHECK(cudaStreamSynchronize(E.stream));
            CudaCaptureScopeGuard l12_cap_guard(E.stream);
            if (cudaStreamBeginCaptureToGraph(E.stream, np_l12.conditional.phGraph_out[bi],
                                              nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
              (void)cudaGetLastError();
              return false;
            }
            l12_cap_guard.active = true;
            if (l20_act) {
              // Layers 12..19 on compacted m_eff rows (l20_split_mode=4) + L20 probe!
              E.enqueue_cuda_forward_batch(m_eff, 5, true, false, true, m_eff, 0, false, 0,
                                           nullptr, nullptr, -1, nullptr, nullptr, nullptr, T,
                                           (m_eff == s_br) ? d_tas : nullptr, 0, nullptr, 4);
              if (m_eff >= 3) {
                k_l20_score_drafts_fp16<<<static_cast<unsigned>(m_eff - 1), 256, 0, E.stream>>>(
                    E.d_res_hc, nullptr, E.d_emb,
                    E.l20_probe.d_wh, E.l20_probe.d_we, E.l20_probe.d_bh, E.l20_probe.d_be,
                    E.l20_probe.d_wout, E.l20_probe.b_out,
                    m_eff, E.cfg.hidden, E.cfg.hc_count, E.l20_probe.rank,
                    E.l20_probe.d_p_rej, E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail,
                    &d_ctl->cur_tree_alt_start, &d_ctl->ext_active);
              }
            } else {
              // SL12-only: Layers 12..39 + lm_head on compacted m_eff rows (l20_split_mode=5)!
              E.enqueue_cuda_forward_batch(m_eff, ver_lm_mode_sw, true, false, true, m_eff, 0, false, 0,
                                           nullptr, nullptr, -1, nullptr, nullptr, nullptr, T,
                                           (m_eff == s_br) ? d_tas : nullptr, 0, nullptr, 5);
              if (hd_lenient_on && !hd_short_direct) {
                strata::hyperdrive::launch_hd_verify_pass1<SlotSpecParams>(
                    E.d_logits, E.cfg.vocab, m_eff, m_eff, nullptr, nullptr,
                    E.d_slot_spec_params, nullptr, 0, 0,
                    E.d_ver_row_draft_tok,
                    E.d_flm_val, E.d_flm_idx, E.d_flm_val2, E.d_flm_ne_val, E.d_flm_ne_idx,
                    E.d_ver_p1_max_l, E.d_ver_p1_argmax, E.hd_spec_rt.d_ver_log_z,
                    E.d_ver_noeos_tok, E.hd_spec_rt.d_ver_draft_l,
                    E.d_ver_corr_tok, E.d_ver_accepted, E.hd_spec_rt.cfg, E.stream);
              }
            }
            cudaGraph_t cap_sw = nullptr;
            const cudaError_t ce = cudaStreamEndCapture(E.stream, &cap_sw);
            l12_cap_guard.active = false;
            ovl_arm.disarm();
            if (ce != cudaSuccess || detail_cap::capture_err_tls() != cudaSuccess || (arm_ovl && !ovl_arm.ctx.ok)) {
              (void)cudaGetLastError();
              return false;
            }
          }
          cur_deps.assign(1, n_l12_sw);
        }

        if (l20_act) {
          cudaGraphConditionalHandle h_l20_sw = 0;
          if (cudaGraphConditionalHandleCreate(&h_l20_sw, g, 0, 0) != cudaSuccess) return false;
          SpecDevLoopCtl* l20_ctl = d_ctl;
          const float* l20_prej = E.l20_probe.d_p_rej;
          int32_t l20_mfull = s_br;
          float l20_tau = hd_lenient_on
                              ? fminf(0.95f, E.l20_probe.tau + hd_l20_tau_boost)
                              : E.l20_probe.tau;
          int32_t* l20_vdt = E.d_ver_row_draft_tok;
          cudaGraphConditionalHandle l20_hsw = h_l20_sw;
          void* l20_args[] = {&l20_ctl, &l20_prej, &l20_mfull, &l20_tau, &l20_vdt, &l20_hsw};
          cudaKernelNodeParams kp_l20{};
          kp_l20.func = reinterpret_cast<void*>(k_sdl_l20_switch_ctrl);
          kp_l20.gridDim = dim3(1, 1, 1);
          kp_l20.blockDim = dim3(32, 1, 1);
          kp_l20.kernelParams = l20_args;
          cudaGraphNode_t n_l20_dec = nullptr;
          if (cudaGraphAddKernelNode(&n_l20_dec, target_g, cur_deps.data(), cur_deps.size(), &kp_l20) != cudaSuccess) return false;

          cudaGraphNodeParams np_l20{};
          np_l20.type = cudaGraphNodeTypeConditional;
          np_l20.conditional.handle = h_l20_sw;
          np_l20.conditional.type = cudaGraphCondTypeSwitch;
          np_l20.conditional.size = static_cast<unsigned int>(s_br - 1);  // [bi] -> m_eff = bi + 2 in [2..s_br]
          cudaGraphNode_t n_l20_sw = nullptr;
          if (dl_graph_add_node(&n_l20_sw, target_g, &n_l20_dec, 1, &np_l20) != cudaSuccess) return false;

          for (int32_t bi = 0; bi < s_br - 1; ++bi) {
            const int32_t m_eff = bi + 2;
            OvlHookArm ovl_arm;
            const bool arm_ovl = (can_ovl_br && m_eff == s_br);
            if (arm_ovl && !ovl_arm.arm(E, d_ctl, g, s_br, ovl_k, df_lm, df_vmap, rescore_lm, ovl_hook_cb,
                                        is_sampled, is_sampled ? &sampled_ovl_buf : nullptr, ovl_tree_mode_cap,
                                        ovl_map_on ? 1 : 0, eff_ovl_tree_en ? 1 : 0, sdl_ovl_map_tau())) {
              return false;
            }
            Qwen38Engine::HdShortFbGraphGuard fb_guard(E, g);  // [Wave 12 / W12-A+B] arms cudaGraphCondTypeIf(h_short_fb) on root graph g!
            CUDA_CHECK(cudaStreamSynchronize(E.stream));
            CudaCaptureScopeGuard l20_cap_guard(E.stream);
            if (cudaStreamBeginCaptureToGraph(E.stream, np_l20.conditional.phGraph_out[bi],
                                              nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
              (void)cudaGetLastError();
              return false;
            }
            l20_cap_guard.active = true;
            // Layers 20..39 + lm_head (7=shortlist-direct, 8/9=fused-sampled-topk, 4=full+HD-pass1/sampled, 5=fused-greedy) on ONLY compacted m_eff rows!
            Df2OvlWaitGuard ovl_wait_g(E);
            E.enqueue_cuda_forward_batch(m_eff, ver_lm_mode_sw, true, false, true, m_eff, 0, false, 0,
                                         nullptr, nullptr, -1, nullptr, nullptr, nullptr, T,
                                         (m_eff == s_br) ? d_tas : nullptr, 0, nullptr, 2);
            if (is_sampled && !use_fused_topk) {
              const bool use_splitv_p1 = (m_eff <= 64 && E.d_flm_val != nullptr && E.d_ver_p1_max_l != nullptr);
              const bool use_splitv_p2 = (use_splitv_p1 && Qwen38Engine::splitv_pass2_enabled() && E.has_splitv_p2_bufs());
              if (use_splitv_p1) {
                k_spec_verify_pass1_splitv<<<dim3(kSpecSplitV, static_cast<unsigned>(m_eff)), 256, 0, E.stream>>>(
                    E.d_logits, E.cfg.vocab, m_eff, m_eff, nullptr, nullptr,
                    E.d_slot_spec_params, nullptr, 0, 0,
                    E.d_flm_val, E.d_flm_idx, E.d_flm_ne_val, E.d_flm_ne_idx);
                k_spec_verify_pass1_reduce<<<static_cast<unsigned>(m_eff), 32, 0, E.stream>>>(
                    E.d_flm_val, E.d_flm_idx, E.d_flm_ne_val, E.d_flm_ne_idx, m_eff,
                    E.d_ver_p1_max_l, E.d_ver_p1_argmax, E.d_ver_p1_noeos,
                    use_splitv_p2 ? E.d_ver_p2_filt_cnt : nullptr);
                if (use_splitv_p2) {
                  k_spec_verify_pass2_splitv<<<dim3(kSpecSplitV, static_cast<unsigned>(m_eff)), 256, 0, E.stream>>>(
                      E.d_logits, E.cfg.vocab, m_eff, m_eff, nullptr, nullptr,
                      E.d_slot_spec_params, nullptr, 0, 0,
                      E.d_ver_p1_max_l,
                      E.d_ver_p2_part_z, E.d_ver_p2_filt_cnt, E.d_ver_p2_filt_l, E.d_ver_p2_filt_i);
                }
              }
              const bool want_p_export = ((E.block_verify_enabled || !no_w2_zcal_cap) &&
                                          E.d_ver_p_ids && E.d_ver_p_probs && E.d_ver_p_nkeep);
              k_spec_verify_logits_batch<<<static_cast<unsigned>(m_eff), 256, 0, E.stream>>>(
                  E.d_logits, E.cfg.vocab, m_eff, m_eff, nullptr, nullptr,
                  E.d_slot_spec_params, E.d_ver_row_draft_tok, E.d_ver_row_draft_q,
                  E.d_ver_row_q_ids, E.d_ver_row_q_probs,
                  E.d_ver_accepted, E.d_ver_corr_tok,
                  want_p_export ? E.d_ver_p_ids : nullptr,
                  want_p_export ? E.d_ver_p_probs : nullptr,
                  want_p_export ? E.d_ver_p_nkeep : nullptr,
                  E.d_ver_noeos_tok, nullptr, 0, 0,
                  use_splitv_p1 ? E.d_ver_p1_max_l : nullptr,
                  use_splitv_p1 ? E.d_ver_p1_argmax : nullptr,
                  use_splitv_p1 ? E.d_ver_p1_noeos : nullptr,
                  use_splitv_p2 ? E.d_ver_p2_part_z : nullptr,
                  use_splitv_p2 ? E.d_ver_p2_filt_cnt : nullptr,
                  use_splitv_p2 ? E.d_ver_p2_filt_l : nullptr,
                  use_splitv_p2 ? E.d_ver_p2_filt_i : nullptr);
            } else if (hd_lenient_on && !hd_short_direct) {
              strata::hyperdrive::launch_hd_verify_pass1<SlotSpecParams>(
                  E.d_logits, E.cfg.vocab, m_eff, m_eff, nullptr, nullptr,
                  E.d_slot_spec_params, nullptr, 0, 0,
                  E.d_ver_row_draft_tok,
                  E.d_flm_val, E.d_flm_idx, E.d_flm_val2, E.d_flm_ne_val, E.d_flm_ne_idx,
                  E.d_ver_p1_max_l, E.d_ver_p1_argmax, E.hd_spec_rt.d_ver_log_z,
                  E.d_ver_noeos_tok, E.hd_spec_rt.d_ver_draft_l,
                  E.d_ver_corr_tok, E.d_ver_accepted, E.hd_spec_rt.cfg, E.stream);
            }
            // Wait for ev_df2_ovl_done (or ev_df2_preproj_done) strictly after lm_head + k_spec_verify_* and before ending branch graph (prior to k_sdl_commit_and_decide).
            ovl_wait_g.wait_now();
            cudaGraph_t cap_sw = nullptr;
            const cudaError_t ce = cudaStreamEndCapture(E.stream, &cap_sw);
            l20_cap_guard.active = false;
            ovl_arm.disarm();
            if (ce != cudaSuccess || detail_cap::capture_err_tls() != cudaSuccess || (arm_ovl && !ovl_arm.ctx.ok)) {
              (void)cudaGetLastError();
              return false;
            }
          }
          cur_deps.assign(1, n_l20_sw);
        }

        auto emit_post = [&]() {
          if (devloop_tm_on) k_sdl_ts_mark<<<1, 32, 0, E.stream>>>(d_ctl, 3);
          k_sdl_commit_and_decide<<<1, 32, 0, E.stream>>>(
              d_ctl, E.d_slot_spec_params, E.d_step_toks, E.d_ver_accepted, E.d_ver_corr_tok, E.d_ver_noeos_tok,
              is_sampled ? E.d_ver_p_ids : nullptr,
              is_sampled ? E.d_ver_p_probs : nullptr,
              is_sampled ? E.d_ver_p_nkeep : nullptr,
              is_sampled ? E.d_ver_row_draft_q : nullptr,
              is_sampled ? E.d_ver_row_q_ids : nullptr,
              is_sampled ? E.d_ver_row_q_probs : nullptr,
              E.d_b_m_acc, E.df2.d_b_anchor_tok, E.df2.d_b_pos0,
              E.df2.d_b_inj_src_idx, E.df2.d_b_inj_slot_id, E.df2.d_b_inj_pos,
              d_gen_ids, pad_br, E.df2.d_b_z_ratio_ema, E.df2.d_b_ema_acc, h_loop,
              E.d_sdl_hist_toks, E.d_sdl_hist_len, kMaxBatchSlots + 1,
              ovl_draft_on ? E.df2.d_ovl_active : nullptr,
              ovl_draft_on ? E.df2.d_ovl_pos0 : nullptr,
              ovl_draft_on ? E.df2.d_ovl_spec_k_eff : nullptr,
              ovl_draft_on ? E.df2.d_ovl_drafts_out : nullptr,
              ovl_draft_on ? E.df2.d_ovl_n_valid : nullptr,
              ovl_draft_on ? E.df2.d_b_drafts_out : nullptr,
              ovl_draft_on ? E.df2.d_b_n_valid : nullptr,
              ovl_draft_on ? E.df2.d_b_alt_k : nullptr,
              ovl_draft_on ? E.df2.d_b_alt1_k : nullptr,
              ovl_draft_on ? E.df2.d_b_alt2_k : nullptr,
              ovl_draft_on ? 1 : 0, h_need_draft,
              (hd_lenient_on || hd_sampled_boost_on) ? E.hd_spec_rt.cfg : strata::hyperdrive::HyperdriveSpecConfig{},
              hd_lenient_on ? E.d_ver_p1_max_l : nullptr,
              hd_lenient_on ? E.d_ver_p1_argmax : nullptr,
              hd_lenient_on ? E.hd_spec_rt.d_ver_log_z : nullptr,
              hd_lenient_on ? E.hd_spec_rt.d_ver_draft_l : nullptr,
              hd_lenient_on ? (hd_short_direct ? E.target_lm_shortlist.d_short_logits : E.d_logits) : nullptr,
              hd_lenient_on ? E.cfg.vocab : 0,
              hd_short_direct ? E.target_lm_shortlist.d_full_to_short : nullptr,
              hd_short_direct ? E.target_lm_shortlist.v_short : 0,
              hd_lenient_on ? E.hd_spec_rt.d_streak : nullptr,
              hd_lenient_on ? E.hd_spec_rt.d_tel : nullptr,
              ovl_draft_on ? E.df2.d_b_draft_q : nullptr,
              (ovl_draft_on && is_sampled) ? sampled_ovl_buf.d_ovl_draft_q : nullptr,
              (ovl_draft_on && is_sampled) ? sampled_ovl_buf.d_ovl_q_ids : nullptr,
              (ovl_draft_on && is_sampled) ? sampled_ovl_buf.d_ovl_q_probs : nullptr,
              ovl_draft_on ? E.df2.d_b_q_ids : nullptr,
              ovl_draft_on ? E.df2.d_b_q_probs : nullptr,
              (is_sampled && !dyn_pmin_state.enabled) ? E.df2.d_b_p_min : nullptr,
              hd_sampled_boost_on ? 1 : 0,
              (ovl_draft_on && ovl_tree_mode_cap > 0) ? E.df2.d_ovl_alt_drafts : nullptr,
              (ovl_draft_on && ovl_tree_mode_cap > 0) ? E.df2.d_ovl_alt_k : nullptr,
              (ovl_draft_on && ovl_tree_mode_cap > 0) ? E.df2.d_b_alt_drafts : nullptr,
              (ovl_draft_on && ovl_tree_mode_cap > 0 && is_sampled) ? sampled_ovl_buf.d_ovl_alt_draft_q : nullptr,
              (ovl_draft_on && ovl_tree_mode_cap > 0 && is_sampled) ? sampled_ovl_buf.d_ovl_alt_q_ids : nullptr,
              (ovl_draft_on && ovl_tree_mode_cap > 0 && is_sampled) ? sampled_ovl_buf.d_ovl_alt_q_probs : nullptr,
              (ovl_draft_on && ovl_tree_mode_cap > 0 && is_sampled) ? E.df2.d_b_alt_draft_q : nullptr,
              (ovl_draft_on && ovl_tree_mode_cap > 0 && is_sampled) ? E.df2.d_b_alt_q_ids : nullptr,
              (ovl_draft_on && ovl_tree_mode_cap > 0 && is_sampled) ? E.df2.d_b_alt_q_probs : nullptr);
          // [Galaxy G2.2] On-device dynamic p_min emit/ms bandit update (0 host sync, opt-in STRATA_DYN_PMIN=1)
          if (dyn_pmin_state.enabled && dyn_pmin_state.d_slots != nullptr) {
            k_galaxy_update_pmin<<<1, 64, 0, E.stream>>>(
                dyn_pmin_state.d_slots, E.df2.d_b_slot_ids, E.d_b_m_acc,
                &d_ctl->cur_k_eff, &d_ctl->cur_m_eff, nullptr,
                E.df2.d_b_p_min, 1, dyn_pmin_state.max_slots, k_br);
          }
          // [W6-A] Append newly accepted out-of-shortlist tokens on-device (0 host sync!)
          if (dyn_on) {
            k_df2_dyn_ctx_append_toks<<<1, 256, 0, E.stream>>>(
                d_gen_ids, kMaxBurstToks, E.d_b_m_acc, 0, &d_ctl->gen_cnt,
                E.df2.d_b_slot_ids, 0, 1, kMaxBatchSlots + 1,
                E.d_w2_in_shortlist, E.cfg.vocab, kDf2DynCtxMax,
                E.d_df2_dyn_ctx_ids, E.d_df2_dyn_ctx_cnt, E.d_df2_dyn_ctx_cursor);
          }
          // Rollback uses full s_br so L0..11 & L12..19 conv/GDN states are ALWAYS bit-exact when m_acc <= m_eff < s_br!
          E.cuda_rollback_batch_seqs(1, s_br, false, T, d_rb_as, d_rb_ac, use_defer_dl);
          if (use_defer_dl) {
            E.cuda_commit_deferred_gdn(1, s_br, false, T, 0, 0, d_rb_as, d_rb_ac);
          } else {
            if (E.gdn_defer_ready(T)) {
              E.cuda_commit_deferred_gdn(1, s_br, false, T, 0, 0, d_rb_as, d_rb_ac);
            }
            if (E.d_b_gdn_S_buf_idx && E.d_b_gdn_S_bak) {
              k_gdn_flip_accepted_buf_idx<<<1, 64, 0, E.stream>>>(
                  E.d_b_gdn_S_buf_idx, E.d_b_slot_ids, E.d_b_m_acc, 1, s_br, nullptr, d_rb_as);
            }
          }
          if (devloop_tm_on) k_sdl_ts_mark<<<1, 32, 0, E.stream>>>(d_ctl, 0);
          if (E.can_df2_preproj(s_br, true, true, false)) {
            E.df2.enqueue_scatter_preproj_kv_batch_ragged(
                pad_br, E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, E.stream);
          } else {
            E.df2.enqueue_inject_batch_ragged(
                E.cublas, pad_br, E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, E.stream);
          }
          if (devloop_tm_on) k_sdl_ts_mark<<<1, 32, 0, E.stream>>>(d_ctl, 4);
        };

        if (direct_cap) {
          // Capture directly into target_g to avoid nested child-graph wrapper overhead inside SWITCH/WHILE.
          CUDA_CHECK(cudaStreamSynchronize(E.stream));
          CudaCaptureScopeGuard post_cap_guard(E.stream);
          if (cudaStreamBeginCaptureToGraph(E.stream, target_g, cur_deps.data(), nullptr, cur_deps.size(),
                                            cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
          }
          post_cap_guard.active = true;
          emit_post();
          cudaGraph_t cap_post = nullptr;
          const cudaError_t post_end = cudaStreamEndCapture(E.stream, &cap_post);
          post_cap_guard.active = false;
          if (post_end != cudaSuccess || detail_cap::capture_err_tls() != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
          }
          return true;
        } else {
          cudaGraph_t g_post = nullptr;
          CUDA_CHECK(cudaStreamSynchronize(E.stream));
          CudaCaptureScopeGuard post_cap_guard(E.stream);
          if (cudaStreamBeginCapture(E.stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
          }
          post_cap_guard.active = true;
          emit_post();
          const cudaError_t post_end = cudaStreamEndCapture(E.stream, &g_post);
          post_cap_guard.active = false;
          if (post_end != cudaSuccess || detail_cap::capture_err_tls() != cudaSuccess || g_post == nullptr) {
            if (g_post) cudaGraphDestroy(g_post);
            (void)cudaGetLastError();
            return false;
          }
          cudaGraphNode_t n_post = nullptr;
          const bool ok_post = (cudaGraphAddChildGraphNode(&n_post, target_g, cur_deps.data(), cur_deps.size(), g_post) == cudaSuccess);
          cudaGraphDestroy(g_post);
          return ok_post;
        }
      }
#endif

      OvlHookArm ovl_arm;
      if (can_ovl_br && !ovl_arm.arm(E, d_ctl, g, s_br, ovl_k, df_lm, df_vmap, rescore_lm, ovl_hook_cb,
                                     is_sampled, is_sampled ? &sampled_ovl_buf : nullptr, ovl_tree_mode_cap,
                                     ovl_map_on ? 1 : 0, eff_ovl_tree_en ? 1 : 0, sdl_ovl_map_tau())) {
        return false;
      }
      Qwen38Engine::HdShortFbGraphGuard fb_guard(E, g);  // [Wave 12 / W12-A] arms cudaGraphCondTypeIf(h_short_fb) on root graph g!
      CUDA_CHECK(cudaStreamSynchronize(E.stream));
      CudaCaptureScopeGuard br_cap_guard(E.stream);
      if (cudaStreamBeginCaptureToGraph(E.stream, target_g, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      br_cap_guard.active = true;

      // 2a. DFlash2 parallel block-diffusion draft (W2 96K + exact NVFP4 rescore + 4-branch Sequoia/CoactTree!)
      if (include_draft) {
        if (devloop_tm_on) k_sdl_ts_mark<<<1, 32, 0, E.stream>>>(d_ctl, 0);
        E.df2.enqueue_draft_batch(
            E.cublas, 1, k_br, E.tok_embd, df_lm, df_vmap,
            E.d_slot_spec_params, nullptr, 0, 0,
            E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, E.stream, rescore_lm,
            tree_br, adapt_mode == 2, nullptr, nullptr, (tree_br > 0 && eff_max_tree_br >= 3), false, eff_max_tree_br,
            nullptr, 0, (is_sampled && want_alt1) ? &sampled_tree_alt_q_buf : nullptr);
        if (devloop_tm_on) k_sdl_ts_mark<<<1, 32, 0, E.stream>>>(d_ctl, 1);
      }

      // 2b. Zero-sync bridge + GPU PLE lookup
      k_sdl_prep_verify<<<1, 32, 0, E.stream>>>(
          d_ctl, E.df2.d_b_anchor_tok, E.df2.d_b_pos0, E.df2.d_b_drafts_out, E.df2.d_b_n_valid,
          (tree_br > 0) ? E.df2.d_b_alt_drafts : nullptr,
          (tree_br > 0) ? E.df2.d_b_alt_k : nullptr,
          is_sampled ? E.df2.d_b_draft_q : nullptr,
          is_sampled ? E.df2.d_b_q_ids : nullptr,
          is_sampled ? E.df2.d_b_q_probs : nullptr,
          (is_sampled && tree_br > 0) ? E.df2.d_b_alt_draft_q : nullptr,
          (is_sampled && tree_br > 0) ? E.df2.d_b_alt_q_ids : nullptr,
          (is_sampled && tree_br > 0) ? E.df2.d_b_alt_q_probs : nullptr,
          E.d_b_pos, E.d_step_toks, E.d_ver_row_draft_tok,
          is_sampled ? E.d_ver_row_draft_q : nullptr,
          is_sampled ? E.d_ver_row_q_ids : nullptr,
          is_sampled ? E.d_ver_row_q_probs : nullptr,
          want_alt1 ? E.df2.d_b_alt1_drafts : nullptr,
          want_alt1 ? E.df2.d_b_alt1_k : nullptr,
          want_alt2 ? E.df2.d_b_alt2_drafts : nullptr,
          want_alt2 ? E.df2.d_b_alt2_k : nullptr,
          (is_sampled && want_alt1) ? sampled_tree_alt_q_buf : SampledTreeAltQBuf{});
      if (async_gram_on) {
        k_sdl_gm_prep_tree_parents<<<1, 64, 0, E.stream>>>(d_ctl, s_br, d_gm_tree_parent);
        neutr_grammar::k_neutr_grammar_publish_single<<<1, 64, 0, E.stream>>>(
            E.gm_rt.arena_dev_ptr(), E.gm_rt.d_cur_epoch,
            E.gm_rt.d_slot_commit_seq, E.gm_rt.d_slot_emitted_count, E.gm_rt.d_slot_emitted_toks,
            E.gm_rt.d_slot_active, E.gm_rt.d_slot_gen,
            0, 0ULL, E.d_step_toks, s_br, nullptr, d_gm_tree_parent, 1, &d_ctl->slot_id);
      }
      if (ple_enabled) {
        if (devloop_tm_on) k_sdl_ts_mark<<<1, 32, 0, E.stream>>>(d_ctl, 0);
        k_sdl_ple_lookup_batch<<<static_cast<unsigned>(s_br), 512, 0, E.stream>>>(
            E.d_step_toks, d_ctl, d_ple_cfg, d_ple_table, E.d_ple_emb);
        if (devloop_tm_on) k_sdl_ts_mark<<<1, 32, 0, E.stream>>>(d_ctl, 2);
      } else if (devloop_tm_on) {
        k_sdl_ts_mark<<<1, 32, 0, E.stream>>>(d_ctl, 0);
      }

      // 2c. Target forward (T=1/2/3; if can_ovl_br, ovl_hook_cb injects speculative next-round draft onto df2_proj_stream!)
      Df2OvlWaitGuard ovl_wait_g(E);
      const int32_t ver_lm_mode = async_gram_on ? 4 : (is_sampled ? sampled_lm_mode : (hd_short_direct ? 7 : (hd_lenient_on ? 4 : 5)));
      E.enqueue_cuda_forward_batch(s_br, ver_lm_mode, true, false, true, s_br, 0, false, 0,
                                   nullptr, nullptr, -1, nullptr, nullptr, nullptr, T, d_tas);
      if (async_gram_on) {
        neutr_grammar::k_neutr_grammar_wait_ready<<<1, 32, 0, E.stream>>>(
            E.gm_rt.arena_dev_ptr(), E.gm_rt.d_cur_epoch, E.gm_rt.d_fail_closed, d_gm_force_stop,
            E.gm_rt.wall_clock_khz);
        neutr_grammar::k_neutr_grammar_apply_compact_masks_f32<<<dim3(static_cast<unsigned>((E.cfg.vocab + 255) / 256), static_cast<unsigned>(s_br)), 256, 0, E.stream>>>(
            E.d_logits, E.cfg.vocab, E.cfg.vocab, 0,
            E.gm_rt.arena_dev_ptr(), E.gm_rt.d_cur_epoch, E.gm_rt.d_fail_closed, -1.0e30f, d_gm_force_stop);
      }
      if (async_gram_on || (is_sampled && !use_fused_topk)) {
        const bool use_splitv_p1 = (s_br <= 64 && E.d_flm_val != nullptr && E.d_ver_p1_max_l != nullptr);
        const bool use_splitv_p2 = (is_sampled && use_splitv_p1 && Qwen38Engine::splitv_pass2_enabled() && E.has_splitv_p2_bufs());
        if (use_splitv_p1) {
          k_spec_verify_pass1_splitv<<<dim3(kSpecSplitV, static_cast<unsigned>(s_br)), 256, 0, E.stream>>>(
              E.d_logits, E.cfg.vocab, s_br, s_br, nullptr, nullptr,
              E.d_slot_spec_params, nullptr, 0, 0,
              E.d_flm_val, E.d_flm_idx, E.d_flm_ne_val, E.d_flm_ne_idx);
          k_spec_verify_pass1_reduce<<<static_cast<unsigned>(s_br), 32, 0, E.stream>>>(
              E.d_flm_val, E.d_flm_idx, E.d_flm_ne_val, E.d_flm_ne_idx, s_br,
              E.d_ver_p1_max_l, E.d_ver_p1_argmax, E.d_ver_p1_noeos,
              use_splitv_p2 ? E.d_ver_p2_filt_cnt : nullptr);
          if (use_splitv_p2) {
            k_spec_verify_pass2_splitv<<<dim3(kSpecSplitV, static_cast<unsigned>(s_br)), 256, 0, E.stream>>>(
                E.d_logits, E.cfg.vocab, s_br, s_br, nullptr, nullptr,
                E.d_slot_spec_params, nullptr, 0, 0,
                E.d_ver_p1_max_l,
                E.d_ver_p2_part_z, E.d_ver_p2_filt_cnt, E.d_ver_p2_filt_l, E.d_ver_p2_filt_i);
          }
        }
        const bool want_p_export = (is_sampled && (E.block_verify_enabled || !no_w2_zcal_cap) &&
                                    E.d_ver_p_ids && E.d_ver_p_probs && E.d_ver_p_nkeep);
        k_spec_verify_logits_batch<<<static_cast<unsigned>(s_br), 256, 0, E.stream>>>(
            E.d_logits, E.cfg.vocab, s_br, s_br, nullptr, nullptr,
            E.d_slot_spec_params, E.d_ver_row_draft_tok,
            is_sampled ? E.d_ver_row_draft_q : nullptr,
            is_sampled ? E.d_ver_row_q_ids : nullptr,
            is_sampled ? E.d_ver_row_q_probs : nullptr,
            E.d_ver_accepted, E.d_ver_corr_tok,
            want_p_export ? E.d_ver_p_ids : nullptr,
            want_p_export ? E.d_ver_p_probs : nullptr,
            want_p_export ? E.d_ver_p_nkeep : nullptr,
            E.d_ver_noeos_tok, nullptr, 0, 0,
            use_splitv_p1 ? E.d_ver_p1_max_l : nullptr,
            use_splitv_p1 ? E.d_ver_p1_argmax : nullptr,
            use_splitv_p1 ? E.d_ver_p1_noeos : nullptr,
            use_splitv_p2 ? E.d_ver_p2_part_z : nullptr,
            use_splitv_p2 ? E.d_ver_p2_filt_cnt : nullptr,
            use_splitv_p2 ? E.d_ver_p2_filt_l : nullptr,
            use_splitv_p2 ? E.d_ver_p2_filt_i : nullptr);
      } else if (hd_lenient_on && !hd_short_direct) {
        strata::hyperdrive::launch_hd_verify_pass1<SlotSpecParams>(
            E.d_logits, E.cfg.vocab, s_br, s_br, nullptr, nullptr,
            E.d_slot_spec_params, nullptr, 0, 0,
            E.d_ver_row_draft_tok,
            E.d_flm_val, E.d_flm_idx, E.d_flm_val2, E.d_flm_ne_val, E.d_flm_ne_idx,
            E.d_ver_p1_max_l, E.d_ver_p1_argmax, E.hd_spec_rt.d_ver_log_z,
            E.d_ver_noeos_tok, E.hd_spec_rt.d_ver_draft_l,
            E.d_ver_corr_tok, E.d_ver_accepted, E.hd_spec_rt.cfg, E.stream);
      }

      // 2d. Device-side verify commit + Online W2 Z-Cal + Overlapped draft resolution + WHILE condition update
      if (devloop_tm_on) k_sdl_ts_mark<<<1, 32, 0, E.stream>>>(d_ctl, 3);
      ovl_wait_g.wait_now();
      k_sdl_commit_and_decide<<<1, 32, 0, E.stream>>>(
          d_ctl, E.d_slot_spec_params, E.d_step_toks, E.d_ver_accepted, E.d_ver_corr_tok, E.d_ver_noeos_tok,
          is_sampled ? E.d_ver_p_ids : nullptr,
          is_sampled ? E.d_ver_p_probs : nullptr,
          is_sampled ? E.d_ver_p_nkeep : nullptr,
          is_sampled ? E.d_ver_row_draft_q : nullptr,
          is_sampled ? E.d_ver_row_q_ids : nullptr,
          is_sampled ? E.d_ver_row_q_probs : nullptr,
          E.d_b_m_acc, E.df2.d_b_anchor_tok, E.df2.d_b_pos0,
          E.df2.d_b_inj_src_idx, E.df2.d_b_inj_slot_id, E.df2.d_b_inj_pos,
          d_gen_ids, pad_br, E.df2.d_b_z_ratio_ema, E.df2.d_b_ema_acc, h_loop,
          E.d_sdl_hist_toks, E.d_sdl_hist_len, kMaxBatchSlots + 1,
          ovl_draft_on ? E.df2.d_ovl_active : nullptr,
          ovl_draft_on ? E.df2.d_ovl_pos0 : nullptr,
          ovl_draft_on ? E.df2.d_ovl_spec_k_eff : nullptr,
          ovl_draft_on ? E.df2.d_ovl_drafts_out : nullptr,
          ovl_draft_on ? E.df2.d_ovl_n_valid : nullptr,
          ovl_draft_on ? E.df2.d_b_drafts_out : nullptr,
          ovl_draft_on ? E.df2.d_b_n_valid : nullptr,
          ovl_draft_on ? E.df2.d_b_alt_k : nullptr,
          ovl_draft_on ? E.df2.d_b_alt1_k : nullptr,
          ovl_draft_on ? E.df2.d_b_alt2_k : nullptr,
          ovl_draft_on ? 1 : 0, h_need_draft,
          (hd_lenient_on || hd_sampled_boost_on) ? E.hd_spec_rt.cfg : strata::hyperdrive::HyperdriveSpecConfig{},
          hd_lenient_on ? E.d_ver_p1_max_l : nullptr,
          hd_lenient_on ? E.d_ver_p1_argmax : nullptr,
          hd_lenient_on ? E.hd_spec_rt.d_ver_log_z : nullptr,
          hd_lenient_on ? E.hd_spec_rt.d_ver_draft_l : nullptr,
          hd_lenient_on ? (hd_short_direct ? E.target_lm_shortlist.d_short_logits : E.d_logits) : nullptr,
          hd_lenient_on ? E.cfg.vocab : 0,
          hd_short_direct ? E.target_lm_shortlist.d_full_to_short : nullptr,
          hd_short_direct ? E.target_lm_shortlist.v_short : 0,
          hd_lenient_on ? E.hd_spec_rt.d_streak : nullptr,
          hd_lenient_on ? E.hd_spec_rt.d_tel : nullptr,
          ovl_draft_on ? E.df2.d_b_draft_q : nullptr,
          (ovl_draft_on && is_sampled) ? sampled_ovl_buf.d_ovl_draft_q : nullptr,
          (ovl_draft_on && is_sampled) ? sampled_ovl_buf.d_ovl_q_ids : nullptr,
          (ovl_draft_on && is_sampled) ? sampled_ovl_buf.d_ovl_q_probs : nullptr,
          ovl_draft_on ? E.df2.d_b_q_ids : nullptr,
          ovl_draft_on ? E.df2.d_b_q_probs : nullptr,
          (is_sampled && !dyn_pmin_state.enabled) ? E.df2.d_b_p_min : nullptr,
          hd_sampled_boost_on ? 1 : 0,
          (ovl_draft_on && ovl_tree_mode_cap > 0) ? E.df2.d_ovl_alt_drafts : nullptr,
          (ovl_draft_on && ovl_tree_mode_cap > 0) ? E.df2.d_ovl_alt_k : nullptr,
          (ovl_draft_on && ovl_tree_mode_cap > 0) ? E.df2.d_b_alt_drafts : nullptr,
          (ovl_draft_on && ovl_tree_mode_cap > 0 && is_sampled) ? sampled_ovl_buf.d_ovl_alt_draft_q : nullptr,
          (ovl_draft_on && ovl_tree_mode_cap > 0 && is_sampled) ? sampled_ovl_buf.d_ovl_alt_q_ids : nullptr,
          (ovl_draft_on && ovl_tree_mode_cap > 0 && is_sampled) ? sampled_ovl_buf.d_ovl_alt_q_probs : nullptr,
          (ovl_draft_on && ovl_tree_mode_cap > 0 && is_sampled) ? E.df2.d_b_alt_draft_q : nullptr,
          (ovl_draft_on && ovl_tree_mode_cap > 0 && is_sampled) ? E.df2.d_b_alt_q_ids : nullptr,
          (ovl_draft_on && ovl_tree_mode_cap > 0 && is_sampled) ? E.df2.d_b_alt_q_probs : nullptr);
      if (async_gram_on) {
        k_sdl_gm_finalize_round_single<<<1, 64, 0, E.stream>>>(
            d_ctl, E.d_b_m_acc, d_gen_ids, E.gm_rt.d_fail_closed, d_gm_force_stop, h_loop,
            d_gm_round_n, d_gm_round_toks,
            E.df2.d_b_pos0, E.df2.d_b_inj_slot_id, pad_br,
            E.d_sdl_hist_len, kMaxBatchSlots + 1);
        neutr_grammar::k_neutr_grammar_record_commit_single<<<1, 64, 0, E.stream>>>(
            E.gm_rt.d_cur_epoch, 0, d_gm_round_n, d_gm_round_toks,
            E.gm_rt.d_slot_commit_seq, E.gm_rt.d_slot_emitted_count, E.gm_rt.d_slot_emitted_toks,
            0, E.gm_rt.d_fail_closed, &d_ctl->slot_id);
      }
      // [Galaxy G2.2] On-device dynamic p_min emit/ms bandit update (0 host sync, opt-in STRATA_DYN_PMIN=1)
      if (dyn_pmin_state.enabled && dyn_pmin_state.d_slots != nullptr) {
        k_galaxy_update_pmin<<<1, 64, 0, E.stream>>>(
            dyn_pmin_state.d_slots, E.df2.d_b_slot_ids, E.d_b_m_acc,
            &d_ctl->cur_k_eff, &d_ctl->cur_m_eff, nullptr,
            E.df2.d_b_p_min, 1, dyn_pmin_state.max_slots, k_br);
      }
      // [W6-A] Append newly accepted out-of-shortlist tokens on-device (0 host sync!)
      if (dyn_on) {
        k_df2_dyn_ctx_append_toks<<<1, 256, 0, E.stream>>>(
            d_gen_ids, kMaxBurstToks, E.d_b_m_acc, 0, &d_ctl->gen_cnt,
            E.df2.d_b_slot_ids, 0, 1, kMaxBatchSlots + 1,
            E.d_w2_in_shortlist, E.cfg.vocab, kDf2DynCtxMax,
            E.d_df2_dyn_ctx_ids, E.d_df2_dyn_ctx_cnt, E.d_df2_dyn_ctx_cursor);
      }

      // 2e. Device-driven GDN/PLE/KV rollback + Wave 2B Deferred GDN commit (0 GDN S rollback launches!)
      E.cuda_rollback_batch_seqs(1, s_br, false, T, d_rb_as, d_rb_ac, use_defer_dl);
      if (use_defer_dl) {
        E.cuda_commit_deferred_gdn(1, s_br, false, T, 0, 0, d_rb_as, d_rb_ac);
      } else {
        if (E.gdn_defer_ready(T)) {
          // [W7-A] Clear pending deferred GDN count from prior S<=8 round (already replayed in Phase 0!)
          E.cuda_commit_deferred_gdn(1, s_br, false, T, 0, 0, d_rb_as, d_rb_ac);
        }
        if (E.d_b_gdn_S_buf_idx && E.d_b_gdn_S_bak) {
          k_gdn_flip_accepted_buf_idx<<<1, 64, 0, E.stream>>>(
              E.d_b_gdn_S_buf_idx, E.d_b_slot_ids, E.d_b_m_acc, 1, s_br, nullptr, d_rb_as);
        }
      }

      // 2f. Masked DFlash2 KV injection
      if (devloop_tm_on) k_sdl_ts_mark<<<1, 32, 0, E.stream>>>(d_ctl, 0);
      if (E.can_df2_preproj(s_br, true, true, false)) {
        E.df2.enqueue_scatter_preproj_kv_batch_ragged(
            pad_br, E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, E.stream);
      } else {
        E.df2.enqueue_inject_batch_ragged(
            E.cublas, pad_br, E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, E.stream);
      }
      if (devloop_tm_on) k_sdl_ts_mark<<<1, 32, 0, E.stream>>>(d_ctl, 4);

      cudaGraph_t cap = nullptr;
      const cudaError_t ce = cudaStreamEndCapture(E.stream, &cap);
      br_cap_guard.active = false;
      ovl_arm.disarm();
      if (ce != cudaSuccess || detail_cap::capture_err_tls() != cudaSuccess || (can_ovl_br && !ovl_arm.ctx.ok)) {
        (void)cudaGetLastError();
        return false;
      }
      return true;
    };

    bool cap_ok = false;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (adapt_mode == 2) {
      // Per-round zero-lag dynamic SWITCH (K<=7: S in {1,2,4,K+1[,12][,16]}; K>7: S in {1,2,4,8[,12],K+1[,16]})!
      const bool want_a1_top = (tree_mode > 0 && eff_max_tree_br >= 3);
      const bool want_a2_top = (tree_mode > 0 && eff_max_tree_br >= 4);
      cudaGraphNode_t n_pre_choose = nullptr;
      std::vector<cudaGraphNode_t> pre_choose_deps;
      bool top_ok = false;

      if (ovl_draft_on) {
        // [M9-A3] Overlapped Draft mode: wrap DFlash2 draft in IF(h_need_draft) so overlapped HIT skips draft (0 ms)!
        cudaGraphNode_t n_draft_dep = nullptr;
        if (devloop_tm_on) {
          SpecDevLoopCtl* tm_ctl = d_ctl;
          int32_t tm_p0 = 0;
          void* tm0_args[] = {&tm_ctl, &tm_p0};
          cudaKernelNodeParams kp_tm0{};
          kp_tm0.func = reinterpret_cast<void*>(k_sdl_ts_mark);
          kp_tm0.gridDim = dim3(1, 1, 1);
          kp_tm0.blockDim = dim3(32, 1, 1);
          kp_tm0.kernelParams = tm0_args;
          if (cudaGraphAddKernelNode(&n_draft_dep, body, nullptr, 0, &kp_tm0) != cudaSuccess) {
            n_draft_dep = nullptr;
          }
        }
        cudaGraphNodeParams np_id{};
        np_id.type = cudaGraphNodeTypeConditional;
        np_id.conditional.handle = h_need_draft;
        np_id.conditional.type = cudaGraphCondTypeIf;
        np_id.conditional.size = 1;
        cudaGraphNode_t n_if_draft = nullptr;
        if (dl_graph_add_node(&n_if_draft, body, n_draft_dep ? &n_draft_dep : nullptr, n_draft_dep ? 1 : 0, &np_id) == cudaSuccess) {
          CUDA_CHECK(cudaStreamSynchronize(E.stream));
          CudaCaptureScopeGuard id_cap_guard(E.stream);
          if (cudaStreamBeginCaptureToGraph(E.stream, np_id.conditional.phGraph_out[0],
                                            nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
            id_cap_guard.active = true;
            E.df2.enqueue_draft_batch(
                E.cublas, 1, K, E.tok_embd, df_lm, df_vmap,
                E.d_slot_spec_params, nullptr, 0, 0,
                E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, E.stream, rescore_lm,
                tree_mode, true, nullptr, nullptr, (tree_mode > 0 && eff_max_tree_br >= 3), false, eff_max_tree_br,
                nullptr, 0, (is_sampled && want_a1_top) ? &sampled_tree_alt_q_buf : nullptr,
                nullptr, hop2_selfkv_on, nullptr, nullptr, nullptr,
                wide_tree_s16_on, sdl_s12_enabled());
            cudaGraph_t cap_d = nullptr;
            const cudaError_t id_end = cudaStreamEndCapture(E.stream, &cap_d);
            id_cap_guard.active = false;
            if (id_end == cudaSuccess && detail_cap::capture_err_tls() == cudaSuccess) {
              n_pre_choose = n_if_draft;
              top_ok = true;
            } else {
              (void)cudaGetLastError();
            }
          } else {
            (void)cudaGetLastError();
          }
        }
        if (top_ok && gpu_sfx_on) {
          SpecDevLoopCtl* s_ctl = d_ctl;
          int32_t s_min_ml      = sampled_suffix_min_match_len();
          int32_t s_s16_min_ml  = sampled_s16_min_match_len();
          int32_t s_full_tree   = sdl_allow_full_tree_enabled() ? 1 : 0;
          const int32_t* s_anc  = E.df2.d_b_anchor_tok;
          const int32_t* s_dout = E.df2.d_b_drafts_out;
          const int32_t* s_nv   = E.df2.d_b_n_valid;
          const int32_t* s_ak   = (tree_mode > 0) ? E.df2.d_b_alt_k : nullptr;
          const int32_t* s_ht   = E.d_sdl_hist_toks;
          const int32_t* s_hl   = E.d_sdl_hist_len;
          int32_t s_scap        = kMaxBatchSlots + 1;
          const int32_t* s_ak1  = want_a1_top ? E.df2.d_b_alt1_k : nullptr;
          const int32_t* s_ak2  = want_a2_top ? E.df2.d_b_alt2_k : nullptr;
          SdlCpuSuffixHint* s_ch = cpu_hint_on ? d_cpu_hints : nullptr;
          const int32_t* s_p0   = E.df2.d_b_pos0;
          int32_t s_chen        = cpu_hint_on ? 1 : 0;
          float*   s_dq         = E.df2.d_b_draft_q;
          int32_t* s_qi         = E.df2.d_b_q_ids;
          float*   s_qp         = E.df2.d_b_q_probs;
          cudaKernelNodeParams kp_sfx{};
          kp_sfx.gridDim = dim3(1, 1, 1);
          kp_sfx.blockDim = dim3(256, 1, 1);
          cudaGraphNode_t n_sfx = nullptr;
          if (is_sampled) {
            void* sfx_args_s[] = {&s_ctl, &s_min_ml, &s_anc, &s_dout, &s_nv, &s_ak, &s_ht, &s_hl,
                                  &s_scap, &s_ak1, &s_ak2, &s_ch, &s_p0, &s_chen,
                                  &s_dq, &s_qi, &s_qp, &s_s16_min_ml, &s_full_tree};
            kp_sfx.func = reinterpret_cast<void*>(k_sdl_sampled_gpu_suffix_extend);
            kp_sfx.kernelParams = sfx_args_s;
            if (cudaGraphAddKernelNode(&n_sfx, body, &n_pre_choose, 1, &kp_sfx) == cudaSuccess) {
              n_pre_choose = n_sfx;
            } else {
              top_ok = false;
            }
          } else {
            void* sfx_args[] = {&s_ctl, &s_anc, &s_dout, &s_nv, &s_ak, &s_ht, &s_hl, &s_scap,
                                &s_ak1, &s_ak2, &s_ch, &s_p0, &s_chen};
            kp_sfx.func = reinterpret_cast<void*>(k_sdl_gpu_suffix_extend);
            kp_sfx.kernelParams = sfx_args;
            if (cudaGraphAddKernelNode(&n_sfx, body, &n_pre_choose, 1, &kp_sfx) == cudaSuccess) {
              n_pre_choose = n_sfx;
            } else {
              top_ok = false;
            }
          }
        }
        if (top_ok && n_pre_choose != nullptr) pre_choose_deps.assign(1, n_pre_choose);
      } else {
        auto emit_draft = [&]() {
          if (devloop_tm_on) k_sdl_ts_mark<<<1, 32, 0, E.stream>>>(d_ctl, 0);
          E.df2.enqueue_draft_batch(
              E.cublas, 1, K, E.tok_embd, df_lm, df_vmap,
              E.d_slot_spec_params, nullptr, 0, 0,
              E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, E.stream, rescore_lm,
              tree_mode, true, nullptr, nullptr, (tree_mode > 0 && eff_max_tree_br >= 3), false, eff_max_tree_br,
              nullptr, 0, (is_sampled && want_a1_top) ? &sampled_tree_alt_q_buf : nullptr,
              nullptr, hop2_selfkv_on, nullptr, nullptr, nullptr,
              wide_tree_s16_on, sdl_s12_enabled());
          if (gpu_sfx_on) {
            if (is_sampled) {
              k_sdl_sampled_gpu_suffix_extend<<<1, 256, 0, E.stream>>>(
                  d_ctl, sampled_suffix_min_match_len(),
                  E.df2.d_b_anchor_tok, E.df2.d_b_drafts_out, E.df2.d_b_n_valid,
                  (tree_mode > 0) ? E.df2.d_b_alt_k : nullptr,
                  E.d_sdl_hist_toks, E.d_sdl_hist_len, kMaxBatchSlots + 1,
                  want_a1_top ? E.df2.d_b_alt1_k : nullptr,
                  want_a2_top ? E.df2.d_b_alt2_k : nullptr,
                  cpu_hint_on ? d_cpu_hints : nullptr,
                  E.df2.d_b_pos0, cpu_hint_on ? 1 : 0,
                  E.df2.d_b_draft_q, E.df2.d_b_q_ids, E.df2.d_b_q_probs,
                  sampled_s16_min_match_len(), sdl_allow_full_tree_enabled() ? 1 : 0);
            } else {
              k_sdl_gpu_suffix_extend<<<1, 256, 0, E.stream>>>(
                  d_ctl, E.df2.d_b_anchor_tok, E.df2.d_b_drafts_out, E.df2.d_b_n_valid,
                  (tree_mode > 0) ? E.df2.d_b_alt_k : nullptr,
                  E.d_sdl_hist_toks, E.d_sdl_hist_len, kMaxBatchSlots + 1,
                  want_a1_top ? E.df2.d_b_alt1_k : nullptr,
                  want_a2_top ? E.df2.d_b_alt2_k : nullptr,
                  cpu_hint_on ? d_cpu_hints : nullptr,
                  E.df2.d_b_pos0, cpu_hint_on ? 1 : 0);
            }
          }
        };
        if (direct_cap) {
          // Capture directly into WHILE body graph to avoid child-graph wrapper overhead across iterations.
          CUDA_CHECK(cudaStreamSynchronize(E.stream));
          CudaCaptureScopeGuard dr_cap_guard(E.stream);
          if (cudaStreamBeginCaptureToGraph(E.stream, body, nullptr, nullptr, 0,
                                            cudaStreamCaptureModeRelaxed) == cudaSuccess) {
            dr_cap_guard.active = true;
            emit_draft();
            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
            unsigned long long cid = 0;
            cudaGraph_t cg = nullptr;
            const cudaGraphNode_t* cd = nullptr;
            size_t cnd = 0;
            const cudaError_t ci = sdl_stream_get_capture_info(E.stream, &cs, &cid, &cg, &cd, &cnd);
            if (ci == cudaSuccess && cs == cudaStreamCaptureStatusActive && cd != nullptr && cnd > 0) {
              pre_choose_deps.assign(cd, cd + cnd);
            }
            cudaGraph_t cap_d = nullptr;
            const cudaError_t dr_end = cudaStreamEndCapture(E.stream, &cap_d);
            dr_cap_guard.active = false;
            if (dr_end == cudaSuccess && detail_cap::capture_err_tls() == cudaSuccess && !pre_choose_deps.empty()) {
              top_ok = true;
            } else {
              (void)cudaGetLastError();
            }
          } else {
            (void)cudaGetLastError();
          }
        } else {
          cudaGraph_t g_draft = nullptr;
          CUDA_CHECK(cudaStreamSynchronize(E.stream));
          CudaCaptureScopeGuard dr_cap_guard(E.stream);
          if (cudaStreamBeginCapture(E.stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
            dr_cap_guard.active = true;
            emit_draft();
            const cudaError_t dr_end = cudaStreamEndCapture(E.stream, &g_draft);
            dr_cap_guard.active = false;
            if (dr_end == cudaSuccess && detail_cap::capture_err_tls() == cudaSuccess && g_draft != nullptr) {
              cudaGraphNode_t n_draft = nullptr;
              if (cudaGraphAddChildGraphNode(&n_draft, body, nullptr, 0, g_draft) == cudaSuccess) {
                pre_choose_deps.assign(1, n_draft);
                top_ok = true;
              }
              cudaGraphDestroy(g_draft);
            } else {
              if (g_draft) cudaGraphDestroy(g_draft);
              (void)cudaGetLastError();
            }
          } else {
            (void)cudaGetLastError();
          }
        }
      }

      if (top_ok && any_burst_on) {
        // [v17 A1] Lossless RoPE-Offset Hop-2 Cascade (B_df=8 + B_df=8 -> K=14) OR legacy Superluminal K=15 Trust-Burst!
        cudaGraphConditionalHandle h_burst = 0;
        if (cudaGraphConditionalHandleCreate(&h_burst, g, 0, 0) != cudaSuccess) {
          top_ok = false;
        } else if (hop2_cascade_on) {
          SpecDevLoopCtl* h2_ctl = d_ctl;
          const float*    h2_dq  = E.df2.d_b_draft_q;
          const float*    h2_qp  = E.df2.d_b_q_probs;
          const int32_t*  h2_nv  = E.df2.d_b_n_valid;
          int32_t         h2_bk  = K;
          int32_t         h2_sfx = gpu_sfx_on ? 1 : 0;
          float           h2_tau = sdl_df2_hop2_tau();
          cudaGraphConditionalHandle h2_hb = h_burst;
          void* h2_args[] = {&h2_ctl, &h2_dq, &h2_qp, &h2_nv, &h2_bk, &h2_sfx, &h2_tau, &h2_hb};
          cudaKernelNodeParams kp_h2{};
          kp_h2.func = reinterpret_cast<void*>(k_sdl_eval_hop2_cascade_cond);
          kp_h2.gridDim = dim3(1, 1, 1);
          kp_h2.blockDim = dim3(32, 1, 1);
          kp_h2.kernelParams = h2_args;
          cudaGraphNode_t n_h2_eval = nullptr;
          cudaGraphNodeParams np_h2{};
          np_h2.type = cudaGraphNodeTypeConditional;
          np_h2.conditional.handle = h_burst;
          np_h2.conditional.type = cudaGraphCondTypeIf;
          np_h2.conditional.size = 1;
          cudaGraphNode_t n_if_h2 = nullptr;
          if (cudaGraphAddKernelNode(&n_h2_eval, body, pre_choose_deps.data(), pre_choose_deps.size(), &kp_h2) == cudaSuccess &&
              dl_graph_add_node(&n_if_h2, body, &n_h2_eval, 1, &np_h2) == cudaSuccess) {
            const int32_t k_hop2 = std::max<int32_t>(1, std::min<int32_t>(7, E.df2.cfg.block_size - 1));
            CUDA_CHECK(cudaStreamSynchronize(E.stream));
            CudaCaptureScopeGuard h2_cap_guard(E.stream);
            if (cudaStreamBeginCaptureToGraph(E.stream, np_h2.conditional.phGraph_out[0],
                                              nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
              h2_cap_guard.active = true;
              if (is_sampled) {
                k_sampled_trust_burst_save_prefix<<<1, 64, 0, E.stream>>>(
                    E.df2.d_b_drafts_out, E.df2.d_b_draft_q, E.df2.d_b_q_ids, E.df2.d_b_q_probs,
                    d_ctl->ext_drafts, sampled_tb_buf, K);
                k_sdl_hop2_prep_pass2<<<1, 32, 0, E.stream>>>(
                    d_ctl, E.df2.d_b_drafts_out, E.df2.d_b_pos0,
                    E.df2.d_b_draft_q, E.df2.d_b_q_ids, E.df2.d_b_q_probs, K,
                    E.d_slot_spec_params, d_hop2_slot_params);
                E.df2.enqueue_draft_batch(
                    E.cublas, 1, k_hop2, E.tok_embd, df_lm, df_vmap,
                    d_hop2_slot_params, nullptr, 0, 0,
                    E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, E.stream, rescore_lm,
                    0, false, nullptr, nullptr, false, false, 1, nullptr, 0, nullptr,
                    &d_ctl->hop2_rope_pos0, false,
                    &d_ctl->hop2_anchor_tok, &d_ctl->hop2_attn_pos0,
                    hop2_selfkv_on ? &d_ctl->hop2_ovl_len : nullptr,
                    false, false);
                const float tail_p_min = fmaxf(0.04f, sampled_pmin_base_from_env() * 0.70f);
                k_sdl_sampled_hop2_merge_pass2<<<1, 64, 0, E.stream>>>(
                    d_ctl, sampled_tb_buf,
                    E.df2.d_b_drafts_out, E.df2.d_b_n_valid,
                    E.df2.d_b_draft_q, E.df2.d_b_q_ids, E.df2.d_b_q_probs,
                    k_hop2, tail_p_min);
              } else {
                k_sdl_hop2_prep_pass2<<<1, 32, 0, E.stream>>>(
                    d_ctl, E.df2.d_b_drafts_out, E.df2.d_b_pos0,
                    E.df2.d_b_draft_q, E.df2.d_b_q_ids, E.df2.d_b_q_probs, K,
                    nullptr, nullptr);
                E.df2.enqueue_draft_batch(
                    E.cublas, 1, k_hop2, E.tok_embd, df_lm, df_vmap,
                    E.d_slot_spec_params, nullptr, 0, 0,
                    E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, E.stream, rescore_lm,
                    0, false, nullptr, nullptr, false, false, 1, nullptr, 0, nullptr,
                    &d_ctl->hop2_rope_pos0, false,
                    &d_ctl->hop2_anchor_tok, &d_ctl->hop2_attn_pos0,
                    hop2_selfkv_on ? &d_ctl->hop2_ovl_len : nullptr,
                    false, false);
                k_sdl_hop2_merge_pass2<<<1, 32, 0, E.stream>>>(
                    d_ctl, E.df2.d_b_drafts_out, E.df2.d_b_n_valid,
                    E.df2.d_b_draft_q, E.df2.d_b_q_ids, E.df2.d_b_q_probs, k_hop2);
              }
              cudaGraph_t cap_h2 = nullptr;
              const cudaError_t h2_end = cudaStreamEndCapture(E.stream, &cap_h2);
              h2_cap_guard.active = false;
              if (h2_end == cudaSuccess && detail_cap::capture_err_tls() == cudaSuccess) {
                pre_choose_deps.assign(1, n_if_h2);
              } else {
                (void)cudaGetLastError();
                top_ok = false;
              }
            } else {
              (void)cudaGetLastError();
              top_ok = false;
            }
          } else {
            top_ok = false;
          }
        } else {
          SpecDevLoopCtl* tb_ctl = d_ctl;
          const float*    tb_q   = E.df2.d_b_draft_q;
          const int32_t*  tb_nv  = E.df2.d_b_n_valid;
          int32_t         tb_bk  = K;
          int32_t         tb_sfx = gpu_sfx_on ? 1 : 0;
          strata::hyperdrive::HyperdriveSpecConfig     tb_cfg = E.hd_spec_rt.cfg;
          strata::hyperdrive::HyperdriveStreakState*   tb_str = E.hd_spec_rt.d_streak;
          strata::hyperdrive::HyperdriveSpecTelemetry* tb_tel = E.hd_spec_rt.d_tel;
          cudaGraphConditionalHandle tb_hb = h_burst;
          const float*          tb_qp = is_sampled ? E.df2.d_b_q_probs : nullptr;
          const SlotSpecParams* tb_sp = is_sampled ? E.d_slot_spec_params : nullptr;
          void* tb_args[] = {&tb_ctl, &tb_q, &tb_nv, &tb_bk, &tb_sfx, &tb_cfg, &tb_str, &tb_tel, &tb_hb, &tb_qp, &tb_sp};
          cudaKernelNodeParams kp_tb{};
          kp_tb.func = reinterpret_cast<void*>(k_sdl_eval_trust_burst_cond);
          kp_tb.gridDim = dim3(1, 1, 1);
          kp_tb.blockDim = dim3(32, 1, 1);
          kp_tb.kernelParams = tb_args;
          cudaGraphNode_t n_tb_eval = nullptr;
          cudaGraphNodeParams np_tb{};
          np_tb.type = cudaGraphNodeTypeConditional;
          np_tb.conditional.handle = h_burst;
          np_tb.conditional.type = cudaGraphCondTypeIf;
          np_tb.conditional.size = 1;
          cudaGraphNode_t n_if_tb = nullptr;
          if (cudaGraphAddKernelNode(&n_tb_eval, body, pre_choose_deps.data(), pre_choose_deps.size(), &kp_tb) == cudaSuccess &&
              dl_graph_add_node(&n_if_tb, body, &n_tb_eval, 1, &np_tb) == cudaSuccess) {
            const int32_t tb_k = std::max<int32_t>(K + 1, std::min<int32_t>(kSdlMaxExtK, E.hd_spec_rt.cfg.trust_burst_k));
            CUDA_CHECK(cudaStreamSynchronize(E.stream));
            CudaCaptureScopeGuard tb_cap_guard(E.stream);
            if (cudaStreamBeginCaptureToGraph(E.stream, np_tb.conditional.phGraph_out[0],
                                              nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
              tb_cap_guard.active = true;
              if (is_sampled) {
                k_sampled_trust_burst_save_prefix<<<1, 64, 0, E.stream>>>(
                    E.df2.d_b_drafts_out, E.df2.d_b_draft_q, E.df2.d_b_q_ids, E.df2.d_b_q_probs,
                    d_ctl->ext_drafts, sampled_tb_buf, K);
                E.df2.enqueue_draft_batch(
                    E.cublas, 1, tb_k, E.tok_embd, df_lm, df_vmap,
                    E.d_slot_spec_params, nullptr, 0, 0,
                    E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, E.stream, rescore_lm,
                    0, false, nullptr, nullptr, false, false, 2, d_ctl->ext_drafts, K);
                const float tail_p_min = fmaxf(0.04f, sampled_pmin_base_from_env() * 0.70f);
                k_sampled_trust_burst_merge_pass2<<<1, 64, 0, E.stream>>>(
                    sampled_tb_buf, d_ctl->ext_drafts, &d_ctl->ext_n_valid, &d_ctl->ext_active,
                    &d_ctl->ext_clear_alt, E.df2.d_b_drafts_out, E.df2.d_b_n_valid,
                    E.df2.d_b_draft_q, E.df2.d_b_q_ids, E.df2.d_b_q_probs, K, tb_k, tail_p_min);
              } else {
                k_sdl_trust_burst_prep_pass2<<<1, 32, 0, E.stream>>>(d_ctl, E.df2.d_b_drafts_out, K);
                E.df2.enqueue_draft_batch(
                    E.cublas, 1, tb_k, E.tok_embd, df_lm, df_vmap,
                    E.d_slot_spec_params, nullptr, 0, 0,
                    E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, E.stream, rescore_lm,
                    0, false, nullptr, nullptr, false, false, 2, d_ctl->ext_drafts, K);
                k_sdl_trust_burst_merge_pass2<<<1, 32, 0, E.stream>>>(
                    d_ctl, E.df2.d_b_drafts_out, E.df2.d_b_n_valid, E.df2.d_b_draft_q, K, tb_k);
              }
              cudaGraph_t cap_tb = nullptr;
              const cudaError_t tb_end = cudaStreamEndCapture(E.stream, &cap_tb);
              tb_cap_guard.active = false;
              if (tb_end == cudaSuccess && detail_cap::capture_err_tls() == cudaSuccess) {
                pre_choose_deps.assign(1, n_if_tb);
              } else {
                (void)cudaGetLastError();
                top_ok = false;
              }
            } else {
              (void)cudaGetLastError();
              top_ok = false;
            }
          } else {
            top_ok = false;
          }
        }
      }

      if (top_ok && devloop_tm_on) {
        SpecDevLoopCtl* tm_ctl = d_ctl;
        int32_t tm_p1 = 1;
        void* tm1_args[] = {&tm_ctl, &tm_p1};
        cudaKernelNodeParams kp_tm1{};
        kp_tm1.func = reinterpret_cast<void*>(k_sdl_ts_mark);
        kp_tm1.gridDim = dim3(1, 1, 1);
        kp_tm1.blockDim = dim3(32, 1, 1);
        kp_tm1.kernelParams = tm1_args;
        cudaGraphNode_t n_tm1 = nullptr;
        if (cudaGraphAddKernelNode(&n_tm1, body, pre_choose_deps.data(), pre_choose_deps.size(), &kp_tm1) == cudaSuccess) {
          pre_choose_deps.assign(1, n_tm1);
        } else {
          top_ok = false;
        }
      }

      if (top_ok) {
        cudaGraphConditionalHandle h_switch = 0;
        if (cudaGraphConditionalHandleCreate(&h_switch, g, 0, 0) == cudaSuccess) {
          SpecDevLoopCtl* c_arg = d_ctl;
          int32_t* nv_arg = E.df2.d_b_n_valid;
          int32_t* ak_arg = (tree_mode > 0) ? E.df2.d_b_alt_k : nullptr;
          int32_t* ak1_arg = want_a1_top ? E.df2.d_b_alt1_k : nullptr;
          cudaGraphConditionalHandle hsw_arg = h_switch;
          int32_t* ak2_arg = want_a2_top ? E.df2.d_b_alt2_k : nullptr;
          const bool has_mid_s8  = (K > 7);
          const bool has_sfx_s16 = ((gpu_sfx_on || any_burst_on || wide_tree_s16_on) && (!has_mid_s8 || K < kSdlMaxExtK));
          const bool has_mid_s12 = (sdl_s12_enabled() && (K > 11 || (!has_mid_s8 && has_sfx_s16)));
          const int32_t s12_s16_tree_br = wide_tree_s16_on ? tree_mode : 0;
          int32_t s12_arg = has_mid_s12 ? 1 : 0;
          int32_t full_tree_arg = sdl_allow_full_tree_enabled() ? 1 : 0;
          void* choose_args[] = {&c_arg, &nv_arg, &ak_arg, &ak1_arg, &hsw_arg, &ak2_arg, &s12_arg, &full_tree_arg};
          cudaKernelNodeParams kp_ch{};
          kp_ch.func = reinterpret_cast<void*>(k_sdl_choose_ver_bucket);
          kp_ch.gridDim = dim3(1, 1, 1);
          kp_ch.blockDim = dim3(32, 1, 1);
          kp_ch.kernelParams = choose_args;
          cudaGraphNode_t n_choose = nullptr;
          const unsigned int sw_sz = (has_mid_s8 ? 5u : 4u) + (has_mid_s12 ? 1u : 0u) + (has_sfx_s16 ? 1u : 0u);
          cudaGraphNodeParams np_sw{};
          np_sw.type = cudaGraphNodeTypeConditional;
          np_sw.conditional.handle = h_switch;
          np_sw.conditional.type = cudaGraphCondTypeSwitch;
          np_sw.conditional.size = sw_sz;
          cudaGraphNode_t n_sw = nullptr;
          if (cudaGraphAddKernelNode(&n_choose, body, pre_choose_deps.data(), pre_choose_deps.size(), &kp_ch) == cudaSuccess &&
              dl_graph_add_node(&n_sw, body, &n_choose, 1, &np_sw) == cudaSuccess) {
            cap_ok = capture_one_round(np_sw.conditional.phGraph_out[0], 0, 0, false, false) &&
                     capture_one_round(np_sw.conditional.phGraph_out[1], 1, 0, false, false) &&
                     capture_one_round(np_sw.conditional.phGraph_out[2], 3, tree_mode, false, false);
            if (cap_ok && !has_mid_s8) {
              cap_ok = capture_one_round(np_sw.conditional.phGraph_out[3], K, tree_mode, false, false);
              if (cap_ok && has_mid_s12) {
                cap_ok = capture_one_round(np_sw.conditional.phGraph_out[4], 11, s12_s16_tree_br, false, true) &&
                         capture_one_round(np_sw.conditional.phGraph_out[5], kSdlMaxExtK, s12_s16_tree_br, false, true);
              } else if (cap_ok && has_sfx_s16) {
                cap_ok = capture_one_round(np_sw.conditional.phGraph_out[4], kSdlMaxExtK, s12_s16_tree_br, false, true);
              }
            } else if (cap_ok) {
              cap_ok = capture_one_round(np_sw.conditional.phGraph_out[3], 7, tree_mode, false, false);
              int32_t nxt = 4;
              if (cap_ok && has_mid_s12) {
                cap_ok = capture_one_round(np_sw.conditional.phGraph_out[nxt++], 11, tree_mode, false, false);
              }
              if (cap_ok) {
                cap_ok = capture_one_round(np_sw.conditional.phGraph_out[nxt++], K, tree_mode, false, false);
              }
              if (cap_ok && has_sfx_s16) {
                cap_ok = capture_one_round(np_sw.conditional.phGraph_out[nxt++], kSdlMaxExtK, 0, false, true);
              }
            }
          }
        }
      }
    } else if (adapt_mode == 1) {
      cudaGraphConditionalHandle h_small = 0;
      if (cudaGraphConditionalHandleCreate(&h_small, g, 0, 0) == cudaSuccess) {
        SpecDevLoopCtl* c_arg = d_ctl;
        cudaGraphConditionalHandle hs_arg = h_small;
        void* choose_args[] = {&c_arg, &hs_arg};
        cudaKernelNodeParams kp_ch{};
        kp_ch.func = reinterpret_cast<void*>(k_sdl_choose_k);
        kp_ch.gridDim = dim3(1, 1, 1);
        kp_ch.blockDim = dim3(32, 1, 1);
        kp_ch.kernelParams = choose_args;
        cudaGraphNode_t n_choose = nullptr;
        cudaGraphNodeParams np_if{};
        np_if.type = cudaGraphNodeTypeConditional;
        np_if.conditional.handle = h_small;
        np_if.conditional.type = cudaGraphCondTypeIf;
        np_if.conditional.size = 2;  // [0]=THEN (K=3, S=4), [1]=ELSE (K=K_big, S=K_big+1)
        cudaGraphNode_t n_if = nullptr;
        if (cudaGraphAddKernelNode(&n_choose, body, nullptr, 0, &kp_ch) == cudaSuccess &&
            dl_graph_add_node(&n_if, body, &n_choose, 1, &np_if) == cudaSuccess) {
          const int32_t tree_small = (tree_mode > 0) ? 1 : 0;
          cap_ok = capture_one_round(np_if.conditional.phGraph_out[0], 3, tree_small, true, false) &&
                   capture_one_round(np_if.conditional.phGraph_out[1], K, tree_mode, true, false);
        }
      }
    } else
#endif
    {
      cap_ok = capture_one_round(body, K, tree_mode, true, false);
    }

    cudaError_t inst_err = cudaSuccess;
    int32_t inst_res_out = 0;
    cudaGraphNode_t inst_err_node = nullptr;
    if (cap_ok) {
      const size_t max_graphs = devloop_max_graphs_cap();
      while (graphs.size() + batch_graphs.size() >= max_graphs) {
        if (!evict_lru_conditional_graph(key, true, 0u, false)) break;
      }
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
      cudaGraphInstantiateParams ip{};
      inst_err = cudaGraphInstantiateWithParams(&ex, g, &ip);
      inst_res_out = static_cast<int32_t>(ip.result_out);
      inst_err_node = ip.errNode_out;
      if (inst_err != cudaSuccess && (graphs.size() + batch_graphs.size()) > 0) {
        (void)cudaGetLastError();
        if (ex) { cudaGraphExecDestroy(ex); ex = nullptr; }
        fprintf(stderr,
                "[STRATA-SPEC-DEVLOOP] get_or_build instantiate err=%d[%s] res=%d with %zu cached graphs -> flushing cache & retrying once\n",
                static_cast<int>(inst_err), cudaGetErrorString(inst_err), inst_res_out,
                graphs.size() + batch_graphs.size());
        (void)cudaStreamSynchronize(E.stream);
        invalidate_graphs();
        (void)cudaStreamSynchronize(E.stream);
        cudaGraphInstantiateParams ip_retry{};
        inst_err = cudaGraphInstantiateWithParams(&ex, g, &ip_retry);
        inst_res_out = static_cast<int32_t>(ip_retry.result_out);
        inst_err_node = ip_retry.errNode_out;
      }
#else
      inst_err = cudaGraphInstantiate(&ex, g, 0);
      if (inst_err != cudaSuccess && (graphs.size() + batch_graphs.size()) > 0) {
        (void)cudaGetLastError();
        if (ex) { cudaGraphExecDestroy(ex); ex = nullptr; }
        (void)cudaStreamSynchronize(E.stream);
        invalidate_graphs();
        (void)cudaStreamSynchronize(E.stream);
        inst_err = cudaGraphInstantiate(&ex, g, 0);
      }
#endif
    }
    if (!cap_ok || inst_err != cudaSuccess) {
      int err_node_type = -1;
      if (inst_err_node != nullptr) {
        cudaGraphNodeType nt{};
        if (cudaGraphNodeGetType(inst_err_node, &nt) == cudaSuccess) err_node_type = static_cast<int>(nt);
      }
      fprintf(stderr,
              "[STRATA-SPEC-DEVLOOP] WARNING: get_or_build failed (cap_ok=%d inst_err=%d[%s] result_out=%d err_node_type=%d | K=%d sampled=%d l20=%d ovl=%d ovl_map=%d sfx=%d hop2=%d selfkv=%d wtree=%d hd_len=%d hd_sb=%d hd_short=%d hd_tb=%d)\n",
              cap_ok ? 1 : 0, static_cast<int>(inst_err), cudaGetErrorString(inst_err),
              inst_res_out, err_node_type, K, is_sampled ? 1 : 0, l20_on ? 1 : 0, ovl_draft_on ? 1 : 0,
              ovl_map_on ? 1 : 0, gpu_sfx_on ? 1 : 0, hop2_cascade_on ? 1 : 0, hop2_selfkv_on ? 1 : 0,
              wide_tree_s16_on ? 1 : 0, hd_lenient_on ? 1 : 0, hd_sampled_boost_on ? 1 : 0,
              hd_short_direct ? 1 : 0, hd_trust_burst_on ? 1 : 0);
      if (any_burst_on) {
        failed_tb_keys[key] = 1;
        fprintf(stderr,
                "[STRATA-SPEC-DEVLOOP] Memoizing burst=1 failure for key=0x%016llx -> falling back to burst=0\n",
                static_cast<unsigned long long>(key));
      }
      (void)cudaGetLastError();
      if (ex) cudaGraphExecDestroy(ex);
      cudaGraphDestroy(g);
      return nullptr;
    }
    // [W12-C] Release cudaGraph_t template immediately after instantiate (-24% host RAM; never updated!)
    cudaGraphDestroy(g);
    g = nullptr;

    auto res = graphs.emplace(key, GraphEntry{nullptr, ex, df_lm.ptr, cur_df2_feat, cur_df2_cap, cur_lp_work, cur_lp_cap, cur_lp_s2_cap, cur_l20_wh, cur_l12_wh, cur_l0_sig, cur_dyn_ids, cur_w2_sl, cur_sdl_hist, cur_hd_short_lm, cur_mix1_rot, cur_sampled_ovl_q, cur_sampled_tb_q, cur_sampled_alt_q, cur_hd_eps, cur_hd_tbp, ++lru_clock, cur_gm_arena});
    fprintf(stderr, "[STRATA-SPEC-DEVLOOP] Captured conditional WHILE graph (K=%d, S=%d, T=%d, lm_qt=%d, tree=%d, max_br=%d, sampled=%d, fused_topk=%d, adapt_k=%d, s12=%d, l12=%d, l20=%d, ovl=%d, ovl_map=%d, hop2=%d, selfkv=%d, wtree=%d, inj_pad=%d, df_v=%d, dyn_ctx=%d, gpu_sfx=%d, cpu_hint=%d, hd_len=%d, hd_sb=%d, hd_short=%d, hd_tb=%d, direct_cap=%d)\n",
            K, S, T, E.lm_head.qtype, tree_mode, eff_max_tree_br, is_sampled ? 1 : 0, fused_topk_mode, adapt_mode, sdl_s12_enabled() ? 1 : 0, l12_on ? 1 : 0, l20_on ? 1 : 0, ovl_draft_on ? 1 : 0, ovl_map_on ? 1 : 0, hop2_cascade_on ? 1 : 0, hop2_selfkv_on ? 1 : 0, wide_tree_s16_on ? 1 : 0, inj_pad, df_lm.rows, dyn_on ? 1 : 0, gpu_sfx_on ? 1 : 0, cpu_hint_on ? 1 : 0, hd_lenient_on ? 1 : 0, hd_sampled_boost_on ? 1 : 0, hd_short_direct ? 1 : 0, hd_trust_burst_on ? 1 : 0, direct_cap ? 1 : 0);
    return &res.first->second;
#endif
  }

  GraphEntry* get_or_build_batch(int32_t B, int32_t K, int32_t T,
                                 const RawMatrixDesc& df_lm, const int32_t* df_vmap,
                                 const RawMatrixDesc* rescore_lm,
                                 bool allow_short_direct = false,
                                 bool async_gram_on = false) {
    Qwen38Engine& E = *eng;
    const int32_t S = K + 1;
    const int32_t M_tot = B * S;
    if (async_gram_on) {
      if (!E.gm_rt.initialized || !ensure_gm_devloop_bufs() ||
          B > neutr_grammar::NEUTR_GM_MAX_LANES ||
          M_tot > neutr_grammar::NEUTR_GM_DEFAULT_MAX_PACKED_ROWS ||
          M_tot > E.gm_rt.layout.max_packed_rows) {
        return nullptr;
      }
    }
    const bool batch_sfx_on = (batch_gpu_suffix_enabled() &&
                               E.d_sdl_hist_toks != nullptr && E.d_sdl_hist_len != nullptr);
    const bool hd_lenient_on =
        (!async_gram_on && E.hd_spec_rt.cfg.is_lenient_active() &&
         E.hd_spec_rt.d_ver_log_z != nullptr && E.hd_spec_rt.d_ver_draft_l != nullptr &&
         E.d_ver_p1_max_l != nullptr && E.d_ver_p1_argmax != nullptr &&
         M_tot <= E.hd_spec_rt.max_ver_m);
    const bool hd_short_direct =
        (!async_gram_on && allow_short_direct &&
         E.target_lm_shortlist.active && E.lm_head_target_short.ptr != nullptr &&
         M_tot <= E.target_lm_shortlist.max_M &&
         E.hd_spec_rt.d_ver_log_z != nullptr && E.hd_spec_rt.d_ver_draft_l != nullptr &&
         E.d_ver_p1_max_l != nullptr && E.d_ver_p1_argmax != nullptr &&
         E.d_logits != nullptr &&
         E.grammar_bitmap_cap == 0);
    bool slmc_think_ok_b = true;
    if (E.h_slot_spec_params != nullptr) {
      for (int32_t b_sl = 0; b_sl < B; ++b_sl) {
        if (!strata::lm_cert::slot_spec_allows_unmasked_cert(
                E.h_slot_spec_params[b_sl].think_mask_flags, E.h_slot_spec_params[b_sl].ban_tok_id)) {
          slmc_think_ok_b = false;
          break;
        }
      }
    }
    const uint32_t key = (static_cast<uint32_t>(async_gram_on ? 1u : 0u) << 22) |
                         (static_cast<uint32_t>(slmc_think_ok_b ? 1u : 0u) << 21) |
                         (static_cast<uint32_t>(hd_short_direct ? 1u : 0u) << 20) |
                         (static_cast<uint32_t>(hd_lenient_on ? 1u : 0u) << 19) |
                         (static_cast<uint32_t>(batch_sfx_on ? 1u : 0u) << 18) |
                         (static_cast<uint32_t>(B & 0x3F) << 12) |
                         (static_cast<uint32_t>(std::max<int32_t>(0, T - 1)) << 8) |
                         static_cast<uint32_t>(K);
    const float* cur_df2_feat = E.df2.d_feat_buf;
    const int32_t cur_df2_cap = E.df2.feat_cap;
    const void* cur_lp_work = E.loop_pack.loaded ? E.loop_pack.d_work_buf : nullptr;
    const int32_t cur_lp_cap = E.loop_pack.loaded ? E.loop_pack.scratch_cap_m : 0;
    const int32_t cur_lp_s2_cap = E.loop_pack.loaded ? E.loop_pack.s2_scratch_cap_m : 0;
    const bool dyn_on = (df2_dyn_ctx_enabled() && E.d_w2_in_shortlist != nullptr &&
                         E.d_df2_dyn_ctx_ids != nullptr && E.d_df2_dyn_ctx_cnt != nullptr &&
                         E.d_df2_dyn_ctx_cursor != nullptr);
    const int32_t* cur_dyn_ids = dyn_on ? E.d_df2_dyn_ctx_ids : nullptr;
    const uint8_t* cur_w2_sl   = dyn_on ? E.d_w2_in_shortlist : nullptr;
    const int32_t* cur_sdl_hist = E.d_sdl_hist_toks;
    const uint8_t* cur_hd_short_lm = hd_short_direct ? E.lm_head_target_short.ptr : nullptr;
#ifdef STRATA_HIP_AMD
    const void* cur_mix1_rot = nullptr;
#else
    const void* cur_mix1_rot = E.mix1_tc_ws.d_rot_buf;
#endif
    const void* cur_gm_arena = async_gram_on ? E.gm_rt.arena_dev_ptr() : nullptr;
    auto it = batch_graphs.find(key);
    if (it != batch_graphs.end() && entry_ready(it->second) &&
        it->second.df_lm_ptr == df_lm.ptr &&
        it->second.df2_feat_ptr == cur_df2_feat &&
        it->second.df2_feat_cap == cur_df2_cap &&
        it->second.loop_work_ptr == cur_lp_work &&
        it->second.loop_scratch_cap == cur_lp_cap &&
        it->second.loop_s2_cap == cur_lp_s2_cap &&
        it->second.dyn_ctx_ids_ptr == cur_dyn_ids &&
        it->second.w2_shortlist_ptr == cur_w2_sl &&
        it->second.sdl_hist_ptr == cur_sdl_hist &&
        it->second.hd_short_lm_ptr == cur_hd_short_lm &&
        it->second.mix1_rot_ptr == cur_mix1_rot &&
        it->second.gm_arena_ptr == cur_gm_arena) {
      it->second.lru_tick = ++lru_clock;
      return &it->second;
    }
    if (it != batch_graphs.end()) {
      destroy_graph_entry(it->second);
      batch_graphs.erase(it);
    }
    // [W15-C] Enforce concurrent conditional WHILE graph LRU cap before creating/instantiating a new batch graph.
    {
      const size_t max_graphs = devloop_max_graphs_cap();
      while (graphs.size() + batch_graphs.size() >= max_graphs) {
        if (!evict_lru_conditional_graph(0u, false, key, true)) break;
      }
    }

#ifdef STRATA_HIP_AMD
    SdlAqlLoop* loop = new SdlAqlLoop();
    if (!loop->alloc_sync_state()) {
      delete loop;
      return nullptr;
    }
    SdlCondHandle h_loop = loop->d_cond;
    int dev_id = 0;
    (void)hipGetDevice(&dev_id);
    cudaStream_t saved_copy_stream = E.copy_stream;
    E.copy_stream = nullptr;
    E.sdl_aql_capturing = true;
    const bool hip_b_ok = loop->capture(E.stream, dev_id, [&](hipStream_t st) {
      E.df2.enqueue_draft_batch(
          E.cublas, B, K, E.tok_embd, df_lm, df_vmap,
          E.d_slot_spec_params, nullptr, 0, 0,
          E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, st, rescore_lm, 0);
      if (batch_sfx_on) {
        k_bsdl_gpu_suffix_extend<<<static_cast<unsigned>(B), 256, 0, st>>>(
            d_b_ctl, E.df2.d_b_anchor_tok, E.df2.d_b_drafts_out, E.df2.d_b_n_valid,
            E.d_sdl_hist_toks, E.d_sdl_hist_len, kMaxBatchSlots + 1);
      }
      k_bsdl_prep_verify<<<static_cast<unsigned>(B), 32, 0, st>>>(
          d_b_ctl, E.df2.d_b_anchor_tok, E.df2.d_b_pos0, E.df2.d_b_drafts_out, E.df2.d_b_n_valid,
          E.d_b_pos, E.d_step_toks, E.d_ver_row_draft_tok);
      if (async_gram_on) {
        k_bsdl_gm_prep_batch<<<static_cast<unsigned>(B), 64, 0, st>>>(
            d_b_ctl, S, d_gm_b_row_offsets, d_gm_b_row_counts, d_gm_b_lane_is_tree, d_gm_b_tree_parent);
        neutr_grammar::k_neutr_grammar_publish_batch<<<static_cast<unsigned>(B), 64, 0, st>>>(
            E.gm_rt.arena_dev_ptr(), B, E.d_b_slot_ids,
            E.gm_rt.d_slot_active, E.gm_rt.d_slot_gen,
            d_gm_b_row_offsets, d_gm_b_row_counts,
            E.d_step_toks, d_gm_b_tree_parent, d_gm_b_lane_is_tree,
            E.gm_rt.d_slot_commit_seq, E.gm_rt.d_slot_emitted_count, E.gm_rt.d_slot_emitted_toks);
        neutr_grammar::k_neutr_grammar_publish_release<<<1, 32, 0, st>>>(
            E.gm_rt.arena_dev_ptr(), E.gm_rt.d_cur_epoch, B, M_tot, nullptr);
      }
      if (ple_enabled) {
        k_bsdl_ple_lookup_batch<<<static_cast<unsigned>(M_tot), 512, 0, st>>>(
            E.d_step_toks, d_b_ctl, d_ple_cfg, d_ple_table, E.d_ple_emb);
      }
      const int32_t ver_lm_mode_b = (async_gram_on || hd_lenient_on) ? 4 : 5;
      E.enqueue_cuda_forward_batch(M_tot, ver_lm_mode_b, true, false, true, S, 0, false, 0,
                                   nullptr, nullptr, -1, nullptr, nullptr, nullptr, T, nullptr);
      if (async_gram_on) {
        neutr_grammar::k_neutr_grammar_wait_ready<<<1, 32, 0, st>>>(
            E.gm_rt.arena_dev_ptr(), E.gm_rt.d_cur_epoch, E.gm_rt.d_fail_closed, d_gm_force_stop,
            E.gm_rt.wall_clock_khz);
        neutr_grammar::k_neutr_grammar_apply_compact_masks_f32<<<dim3(static_cast<unsigned>((E.cfg.vocab + 255) / 256), static_cast<unsigned>(M_tot)), 256, 0, st>>>(
            E.d_logits, E.cfg.vocab, E.cfg.vocab, 0,
            E.gm_rt.arena_dev_ptr(), E.gm_rt.d_cur_epoch, E.gm_rt.d_fail_closed, -1.0e30f, d_gm_force_stop);
        const bool use_splitv_p1_b = (M_tot <= 64 && E.d_flm_val != nullptr && E.d_ver_p1_max_l != nullptr);
        if (use_splitv_p1_b) {
          k_spec_verify_pass1_splitv<<<dim3(kSpecSplitV, static_cast<unsigned>(M_tot)), 256, 0, st>>>(
              E.d_logits, E.cfg.vocab, M_tot, S, nullptr, nullptr,
              E.d_slot_spec_params, nullptr, 0, 0,
              E.d_flm_val, E.d_flm_idx, E.d_flm_ne_val, E.d_flm_ne_idx);
          k_spec_verify_pass1_reduce<<<static_cast<unsigned>(M_tot), 32, 0, st>>>(
              E.d_flm_val, E.d_flm_idx, E.d_flm_ne_val, E.d_flm_ne_idx, M_tot,
              E.d_ver_p1_max_l, E.d_ver_p1_argmax, E.d_ver_p1_noeos, nullptr);
        }
        k_spec_verify_logits_batch<<<static_cast<unsigned>(M_tot), 256, 0, st>>>(
            E.d_logits, E.cfg.vocab, M_tot, S, nullptr, nullptr,
            E.d_slot_spec_params, E.d_ver_row_draft_tok, nullptr,
            nullptr, nullptr,
            E.d_ver_accepted, E.d_ver_corr_tok,
            nullptr, nullptr, nullptr,
            E.d_ver_noeos_tok, nullptr, 0, 0,
            use_splitv_p1_b ? E.d_ver_p1_max_l : nullptr,
            use_splitv_p1_b ? E.d_ver_p1_argmax : nullptr,
            use_splitv_p1_b ? E.d_ver_p1_noeos : nullptr,
            nullptr, nullptr, nullptr, nullptr);
      } else if (hd_lenient_on) {
        strata::hyperdrive::launch_hd_verify_pass1<SlotSpecParams>(
            E.d_logits, E.cfg.vocab, M_tot, S, nullptr, nullptr,
            E.d_slot_spec_params, nullptr, 0, 0,
            E.d_ver_row_draft_tok,
            E.d_flm_val, E.d_flm_idx, E.d_flm_val2, E.d_flm_ne_val, E.d_flm_ne_idx,
            E.d_ver_p1_max_l, E.d_ver_p1_argmax, E.hd_spec_rt.d_ver_log_z,
            E.d_ver_noeos_tok, E.hd_spec_rt.d_ver_draft_l,
            E.d_ver_corr_tok, E.d_ver_accepted, E.hd_spec_rt.cfg, st);
      }
      k_bsdl_commit_and_decide<<<1, 32, 0, st>>>(
          d_b_ctl, E.d_step_toks, E.d_ver_accepted, E.d_ver_corr_tok, E.d_ver_noeos_tok,
          E.d_b_m_acc, E.df2.d_b_anchor_tok, E.df2.d_b_pos0,
          E.df2.d_b_inj_src_idx, E.df2.d_b_inj_slot_id, E.df2.d_b_inj_pos,
          d_b_gen_ids, h_loop, E.d_sdl_hist_toks, E.d_sdl_hist_len, kMaxBatchSlots + 1,
          hd_lenient_on ? E.hd_spec_rt.cfg : strata::hyperdrive::HyperdriveSpecConfig{},
          hd_lenient_on ? E.d_ver_p1_max_l : nullptr,
          hd_lenient_on ? E.d_ver_p1_argmax : nullptr,
          hd_lenient_on ? E.hd_spec_rt.d_ver_log_z : nullptr,
          hd_lenient_on ? E.hd_spec_rt.d_ver_draft_l : nullptr,
          hd_lenient_on ? E.hd_spec_rt.d_streak : nullptr,
          hd_lenient_on ? E.hd_spec_rt.d_tel : nullptr);
      if (async_gram_on) {
        k_bsdl_gm_finalize_round_batch<<<static_cast<unsigned>(B), 64, 0, st>>>(
            d_b_ctl, E.d_b_m_acc, d_b_gen_ids, E.gm_rt.d_fail_closed, d_gm_force_stop, h_loop,
            d_gm_b_round_n, d_gm_b_round_toks,
            E.df2.d_b_pos0, E.df2.d_b_inj_slot_id, S,
            E.d_sdl_hist_len, kMaxBatchSlots + 1);
        neutr_grammar::k_neutr_grammar_record_commit_batch<<<static_cast<unsigned>(B), 64, 0, st>>>(
            E.gm_rt.d_cur_epoch, B, E.d_b_slot_ids,
            d_gm_b_round_n, d_gm_b_round_toks, neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS,
            E.gm_rt.d_slot_commit_seq, E.gm_rt.d_slot_emitted_count, E.gm_rt.d_slot_emitted_toks,
            0, E.gm_rt.d_fail_closed);
      }
      if (dyn_on) {
        k_df2_dyn_ctx_append_toks<<<static_cast<unsigned>(B), 256, 0, st>>>(
            d_b_gen_ids, BatchSpecDevLoopCtl::kMaxToksPerSlot, E.d_b_m_acc, 0, &d_b_ctl->gen_cnt[0],
            E.df2.d_b_slot_ids, 0, B, kMaxBatchSlots + 1,
            E.d_w2_in_shortlist, E.cfg.vocab, kDf2DynCtxMax,
            E.d_df2_dyn_ctx_ids, E.d_df2_dyn_ctx_cnt, E.d_df2_dyn_ctx_cursor);
      }
      const bool use_defer_bdl = (E.gdn_defer_ready(T) && S <= kGdnMaxPendS);
      E.cuda_rollback_batch_seqs(B, S, false, T, nullptr, nullptr, use_defer_bdl);
      if (use_defer_bdl) {
        E.cuda_commit_deferred_gdn(B, S, false, T);
      } else if (E.d_b_gdn_S_buf_idx && E.d_b_gdn_S_bak) {
        k_gdn_flip_accepted_buf_idx<<<1, 64, 0, st>>>(
            E.d_b_gdn_S_buf_idx, E.d_b_slot_ids, E.d_b_m_acc, B, S, nullptr, nullptr);
      }
      if (E.can_df2_preproj(M_tot, true, true, false)) {
        E.df2.enqueue_scatter_preproj_kv_batch_ragged(
            M_tot, E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, st);
      } else {
        E.df2.enqueue_inject_batch_ragged(
            E.cublas, M_tot, E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, st);
      }
    });
    E.sdl_aql_capturing = false;
    E.copy_stream = saved_copy_stream;
    if (!hip_b_ok) {
      delete loop;
      return nullptr;
    }
    GraphEntry ge_bhip{};
    ge_bhip.df_lm_ptr        = df_lm.ptr;
    ge_bhip.df2_feat_ptr     = cur_df2_feat;
    ge_bhip.df2_feat_cap     = cur_df2_cap;
    ge_bhip.loop_work_ptr    = cur_lp_work;
    ge_bhip.loop_scratch_cap = cur_lp_cap;
    ge_bhip.loop_s2_cap      = cur_lp_s2_cap;
    ge_bhip.dyn_ctx_ids_ptr  = cur_dyn_ids;
    ge_bhip.w2_shortlist_ptr = cur_w2_sl;
    ge_bhip.sdl_hist_ptr     = cur_sdl_hist;
    ge_bhip.hd_short_lm_ptr  = cur_hd_short_lm;
    ge_bhip.mix1_rot_ptr     = cur_mix1_rot;
    ge_bhip.lru_tick         = ++lru_clock;
    ge_bhip.gm_arena_ptr     = cur_gm_arena;
    ge_bhip.aql_loop         = loop;
    auto res_bhip = batch_graphs.emplace(key, ge_bhip);
    fprintf(stderr, "[STRATA-SPEC-DEVLOOP-HIP] Captured BATCHED persistent %s loop (B=%d, K=%d, S=%d, M=%d, T=%d, batch_sfx=%d, hd_len=%d, pkts=%d)\n",
            loop->aql_active ? "HSA-AQL" : "HIP-Graph", B, K, S, M_tot, T, batch_sfx_on ? 1 : 0,
            hd_lenient_on ? 1 : 0, loop->n_pkts);
    return &res_bhip.first->second;
#else
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ex = nullptr;
    cudaGraphConditionalHandle h_loop = 0;
    if (cudaGraphCreate(&g, 0) != cudaSuccess) return nullptr;
    if (cudaGraphConditionalHandleCreate(&h_loop, g, 0, 0) != cudaSuccess) {
      cudaGraphDestroy(g);
      return nullptr;
    }

    BatchSpecDevLoopCtl* a_ctl = d_b_ctl;
    int32_t* a_eb_sid = E.d_b_slot_ids;
    int32_t* a_db_sid = E.df2.d_b_slot_ids;
    int32_t* a_anchor = E.df2.d_b_anchor_tok;
    int32_t* a_pos0   = E.df2.d_b_pos0;
    float*   a_pmin   = E.df2.d_b_p_min;
    cudaGraphConditionalHandle a_h = h_loop;
    const uint8_t* a_w2_sl = cur_w2_sl;
    int32_t a_vocab = E.cfg.vocab;
    int32_t a_dcap  = kMaxBatchSlots + 1;
    int32_t* a_dids = dyn_on ? E.d_df2_dyn_ctx_ids : nullptr;
    int32_t* a_dcnt = dyn_on ? E.d_df2_dyn_ctx_cnt : nullptr;
    int32_t* a_dcur = dyn_on ? E.d_df2_dyn_ctx_cursor : nullptr;
    int32_t* a_htok = E.d_sdl_hist_toks;
    int32_t* a_hlen = E.d_sdl_hist_len;
    const GalaxyDynPMinSlot* a_dp_slots = dyn_pmin_state.enabled ? dyn_pmin_state.d_slots : nullptr;
    int32_t a_dp_cap = dyn_pmin_state.enabled ? dyn_pmin_state.max_slots : 0;
    void* seed_args[] = {&a_ctl, &a_eb_sid, &a_db_sid, &a_anchor, &a_pos0, &a_pmin, &a_h,
                         &a_w2_sl, &a_vocab, &a_dcap, &a_dids, &a_dcnt, &a_dcur, &a_htok, &a_hlen,
                         &a_dp_slots, &a_dp_cap};
    cudaKernelNodeParams kp{};
    kp.func = reinterpret_cast<void*>(k_bsdl_seed);
    kp.gridDim = dim3(1, 1, 1);
    kp.blockDim = dim3(32, 1, 1);
    kp.kernelParams = seed_args;
    cudaGraphNode_t n_seed = nullptr;
    if (cudaGraphAddKernelNode(&n_seed, g, nullptr, 0, &kp) != cudaSuccess) {
      cudaGraphDestroy(g);
      return nullptr;
    }

    cudaGraphNodeParams np{};
    np.type = cudaGraphNodeTypeConditional;
    np.conditional.handle = h_loop;
    np.conditional.type = cudaGraphCondTypeWhile;
    np.conditional.size = 1;
    cudaGraphNode_t n_while = nullptr;
    if (dl_graph_add_node(&n_while, g, &n_seed, 1, &np) != cudaSuccess) {
      cudaGraphDestroy(g);
      return nullptr;
    }
    cudaGraph_t body = np.conditional.phGraph_out[0];

    cudaError_t cap_end_err = cudaSuccess;
    {
      Qwen38Engine::HdShortFbGraphGuard fb_guard(E, g);  // [Wave 12 / W12-A] arms cudaGraphCondTypeIf(h_short_fb) on root graph g!
      CUDA_CHECK(cudaStreamSynchronize(E.stream));
      CudaCaptureScopeGuard batch_cap_guard(E.stream);
      if (cudaStreamBeginCaptureToGraph(E.stream, body, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaGraphDestroy(g);
        return nullptr;
      }
      batch_cap_guard.active = true;

      E.df2.enqueue_draft_batch(
          E.cublas, B, K, E.tok_embd, df_lm, df_vmap,
          E.d_slot_spec_params, nullptr, 0, 0,
          E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, E.stream, rescore_lm, 0);
      if (batch_sfx_on) {
        k_bsdl_gpu_suffix_extend<<<static_cast<unsigned>(B), 256, 0, E.stream>>>(
            d_b_ctl, E.df2.d_b_anchor_tok, E.df2.d_b_drafts_out, E.df2.d_b_n_valid,
            E.d_sdl_hist_toks, E.d_sdl_hist_len, kMaxBatchSlots + 1);
      }
      k_bsdl_prep_verify<<<static_cast<unsigned>(B), 32, 0, E.stream>>>(
          d_b_ctl, E.df2.d_b_anchor_tok, E.df2.d_b_pos0, E.df2.d_b_drafts_out, E.df2.d_b_n_valid,
          E.d_b_pos, E.d_step_toks, E.d_ver_row_draft_tok);
      if (async_gram_on) {
        k_bsdl_gm_prep_batch<<<static_cast<unsigned>(B), 64, 0, E.stream>>>(
            d_b_ctl, S, d_gm_b_row_offsets, d_gm_b_row_counts, d_gm_b_lane_is_tree, d_gm_b_tree_parent);
        neutr_grammar::k_neutr_grammar_publish_batch<<<static_cast<unsigned>(B), 64, 0, E.stream>>>(
            E.gm_rt.arena_dev_ptr(), B, E.d_b_slot_ids,
            E.gm_rt.d_slot_active, E.gm_rt.d_slot_gen,
            d_gm_b_row_offsets, d_gm_b_row_counts,
            E.d_step_toks, d_gm_b_tree_parent, d_gm_b_lane_is_tree,
            E.gm_rt.d_slot_commit_seq, E.gm_rt.d_slot_emitted_count, E.gm_rt.d_slot_emitted_toks);
        neutr_grammar::k_neutr_grammar_publish_release<<<1, 32, 0, E.stream>>>(
            E.gm_rt.arena_dev_ptr(), E.gm_rt.d_cur_epoch, B, M_tot, nullptr);
      }
      if (ple_enabled) {
        k_bsdl_ple_lookup_batch<<<static_cast<unsigned>(M_tot), 512, 0, E.stream>>>(
            E.d_step_toks, d_b_ctl, d_ple_cfg, d_ple_table, E.d_ple_emb);
      }
      const int32_t ver_lm_mode_b = async_gram_on ? 4 : (hd_short_direct ? 7 : (hd_lenient_on ? 4 : 5));
      E.enqueue_cuda_forward_batch(M_tot, ver_lm_mode_b, true, false, true, S, 0, false, 0,
                                   nullptr, nullptr, -1, nullptr, nullptr, nullptr, T, nullptr);
      if (async_gram_on) {
        neutr_grammar::k_neutr_grammar_wait_ready<<<1, 32, 0, E.stream>>>(
            E.gm_rt.arena_dev_ptr(), E.gm_rt.d_cur_epoch, E.gm_rt.d_fail_closed, d_gm_force_stop,
            E.gm_rt.wall_clock_khz);
        neutr_grammar::k_neutr_grammar_apply_compact_masks_f32<<<dim3(static_cast<unsigned>((E.cfg.vocab + 255) / 256), static_cast<unsigned>(M_tot)), 256, 0, E.stream>>>(
            E.d_logits, E.cfg.vocab, E.cfg.vocab, 0,
            E.gm_rt.arena_dev_ptr(), E.gm_rt.d_cur_epoch, E.gm_rt.d_fail_closed, -1.0e30f, d_gm_force_stop);
        const bool use_splitv_p1_b = (M_tot <= 64 && E.d_flm_val != nullptr && E.d_ver_p1_max_l != nullptr);
        if (use_splitv_p1_b) {
          k_spec_verify_pass1_splitv<<<dim3(kSpecSplitV, static_cast<unsigned>(M_tot)), 256, 0, E.stream>>>(
              E.d_logits, E.cfg.vocab, M_tot, S, nullptr, nullptr,
              E.d_slot_spec_params, nullptr, 0, 0,
              E.d_flm_val, E.d_flm_idx, E.d_flm_ne_val, E.d_flm_ne_idx);
          k_spec_verify_pass1_reduce<<<static_cast<unsigned>(M_tot), 32, 0, E.stream>>>(
              E.d_flm_val, E.d_flm_idx, E.d_flm_ne_val, E.d_flm_ne_idx, M_tot,
              E.d_ver_p1_max_l, E.d_ver_p1_argmax, E.d_ver_p1_noeos, nullptr);
        }
        k_spec_verify_logits_batch<<<static_cast<unsigned>(M_tot), 256, 0, E.stream>>>(
            E.d_logits, E.cfg.vocab, M_tot, S, nullptr, nullptr,
            E.d_slot_spec_params, E.d_ver_row_draft_tok, nullptr,
            nullptr, nullptr,
            E.d_ver_accepted, E.d_ver_corr_tok,
            nullptr, nullptr, nullptr,
            E.d_ver_noeos_tok, nullptr, 0, 0,
            use_splitv_p1_b ? E.d_ver_p1_max_l : nullptr,
            use_splitv_p1_b ? E.d_ver_p1_argmax : nullptr,
            use_splitv_p1_b ? E.d_ver_p1_noeos : nullptr,
            nullptr, nullptr, nullptr, nullptr);
      } else if (hd_lenient_on && !hd_short_direct) {
        strata::hyperdrive::launch_hd_verify_pass1<SlotSpecParams>(
            E.d_logits, E.cfg.vocab, M_tot, S, nullptr, nullptr,
            E.d_slot_spec_params, nullptr, 0, 0,
            E.d_ver_row_draft_tok,
            E.d_flm_val, E.d_flm_idx, E.d_flm_val2, E.d_flm_ne_val, E.d_flm_ne_idx,
            E.d_ver_p1_max_l, E.d_ver_p1_argmax, E.hd_spec_rt.d_ver_log_z,
            E.d_ver_noeos_tok, E.hd_spec_rt.d_ver_draft_l,
            E.d_ver_corr_tok, E.d_ver_accepted, E.hd_spec_rt.cfg, E.stream);
      }
      k_bsdl_commit_and_decide<<<1, 32, 0, E.stream>>>(
          d_b_ctl, E.d_step_toks, E.d_ver_accepted, E.d_ver_corr_tok, E.d_ver_noeos_tok,
          E.d_b_m_acc, E.df2.d_b_anchor_tok, E.df2.d_b_pos0,
          E.df2.d_b_inj_src_idx, E.df2.d_b_inj_slot_id, E.df2.d_b_inj_pos,
          d_b_gen_ids, h_loop, E.d_sdl_hist_toks, E.d_sdl_hist_len, kMaxBatchSlots + 1,
          hd_lenient_on ? E.hd_spec_rt.cfg : strata::hyperdrive::HyperdriveSpecConfig{},
          hd_lenient_on ? E.d_ver_p1_max_l : nullptr,
          hd_lenient_on ? E.d_ver_p1_argmax : nullptr,
          hd_lenient_on ? E.hd_spec_rt.d_ver_log_z : nullptr,
          hd_lenient_on ? E.hd_spec_rt.d_ver_draft_l : nullptr,
          hd_lenient_on ? E.hd_spec_rt.d_streak : nullptr,
          hd_lenient_on ? E.hd_spec_rt.d_tel : nullptr);
      if (async_gram_on) {
        k_bsdl_gm_finalize_round_batch<<<static_cast<unsigned>(B), 64, 0, E.stream>>>(
            d_b_ctl, E.d_b_m_acc, d_b_gen_ids, E.gm_rt.d_fail_closed, d_gm_force_stop, h_loop,
            d_gm_b_round_n, d_gm_b_round_toks,
            E.df2.d_b_pos0, E.df2.d_b_inj_slot_id, S,
            E.d_sdl_hist_len, kMaxBatchSlots + 1);
        neutr_grammar::k_neutr_grammar_record_commit_batch<<<static_cast<unsigned>(B), 64, 0, E.stream>>>(
            E.gm_rt.d_cur_epoch, B, E.d_b_slot_ids,
            d_gm_b_round_n, d_gm_b_round_toks, neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS,
            E.gm_rt.d_slot_commit_seq, E.gm_rt.d_slot_emitted_count, E.gm_rt.d_slot_emitted_toks,
            0, E.gm_rt.d_fail_closed);
      }
      // [Galaxy G2.2] Per-slot on-device dynamic p_min emit/ms bandit update (opt-in STRATA_DYN_PMIN=1)
      if (dyn_pmin_state.enabled && dyn_pmin_state.d_slots != nullptr) {
        k_galaxy_update_pmin<<<1, 64, 0, E.stream>>>(
            dyn_pmin_state.d_slots, E.df2.d_b_slot_ids, E.d_b_m_acc,
            &d_b_ctl->cur_k_eff[0], &d_b_ctl->verify_s[0], nullptr,
            E.df2.d_b_p_min, B, dyn_pmin_state.max_slots, K);
      }
      // [W6-A] Append newly accepted out-of-shortlist tokens across all B slots on-device (0 host sync!)
      if (dyn_on) {
        k_df2_dyn_ctx_append_toks<<<static_cast<unsigned>(B), 256, 0, E.stream>>>(
            d_b_gen_ids, BatchSpecDevLoopCtl::kMaxToksPerSlot, E.d_b_m_acc, 0, &d_b_ctl->gen_cnt[0],
            E.df2.d_b_slot_ids, 0, B, kMaxBatchSlots + 1,
            E.d_w2_in_shortlist, E.cfg.vocab, kDf2DynCtxMax,
            E.d_df2_dyn_ctx_ids, E.d_df2_dyn_ctx_cnt, E.d_df2_dyn_ctx_cursor);
      }
      const bool use_defer_bdl = (E.gdn_defer_ready(T) && S <= kGdnMaxPendS);
      E.cuda_rollback_batch_seqs(B, S, false, T, nullptr, nullptr, use_defer_bdl);
      if (use_defer_bdl) {
        E.cuda_commit_deferred_gdn(B, S, false, T);
      } else if (E.d_b_gdn_S_buf_idx && E.d_b_gdn_S_bak) {
        k_gdn_flip_accepted_buf_idx<<<1, 64, 0, E.stream>>>(
            E.d_b_gdn_S_buf_idx, E.d_b_slot_ids, E.d_b_m_acc, B, S, nullptr, nullptr);
      }
      if (E.can_df2_preproj(M_tot, true, true, false)) {
        E.df2.enqueue_scatter_preproj_kv_batch_ragged(
            M_tot, E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, E.stream);
      } else {
        E.df2.enqueue_inject_batch_ragged(
            E.cublas, M_tot, E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, E.stream);
      }

      cudaGraph_t captured = nullptr;
      cap_end_err = cudaStreamEndCapture(E.stream, &captured);
      batch_cap_guard.active = false;
      if (detail_cap::capture_err_tls() != cudaSuccess) {
        cap_end_err = detail_cap::capture_err_tls();
      }
      if (cap_end_err != cudaSuccess) {
        (void)cudaGetLastError();
      }
    }
    cudaError_t inst_err_b = cudaSuccess;
    int32_t inst_res_b = 0;
    if (cap_end_err == cudaSuccess) {
      const size_t max_graphs = devloop_max_graphs_cap();
      while (graphs.size() + batch_graphs.size() >= max_graphs) {
        if (!evict_lru_conditional_graph(0u, false, key, true)) break;
      }
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
      cudaGraphInstantiateParams ip_b{};
      inst_err_b = cudaGraphInstantiateWithParams(&ex, g, &ip_b);
      inst_res_b = static_cast<int32_t>(ip_b.result_out);
      if (inst_err_b != cudaSuccess && (graphs.size() + batch_graphs.size()) > 0) {
        (void)cudaGetLastError();
        if (ex) { cudaGraphExecDestroy(ex); ex = nullptr; }
        fprintf(stderr,
                "[STRATA-SPEC-DEVLOOP] get_or_build_batch instantiate err=%d[%s] res=%d with %zu cached graphs -> flushing cache & retrying once\n",
                static_cast<int>(inst_err_b), cudaGetErrorString(inst_err_b), inst_res_b,
                graphs.size() + batch_graphs.size());
        (void)cudaStreamSynchronize(E.stream);
        invalidate_graphs();
        (void)cudaStreamSynchronize(E.stream);
        cudaGraphInstantiateParams ip_b_retry{};
        inst_err_b = cudaGraphInstantiateWithParams(&ex, g, &ip_b_retry);
        inst_res_b = static_cast<int32_t>(ip_b_retry.result_out);
      }
#else
      inst_err_b = cudaGraphInstantiate(&ex, g, 0);
      if (inst_err_b != cudaSuccess && (graphs.size() + batch_graphs.size()) > 0) {
        (void)cudaGetLastError();
        if (ex) { cudaGraphExecDestroy(ex); ex = nullptr; }
        (void)cudaStreamSynchronize(E.stream);
        invalidate_graphs();
        (void)cudaStreamSynchronize(E.stream);
        inst_err_b = cudaGraphInstantiate(&ex, g, 0);
      }
#endif
    }
    if (cap_end_err != cudaSuccess || inst_err_b != cudaSuccess) {
      fprintf(stderr,
              "[STRATA-SPEC-DEVLOOP] WARNING: get_or_build_batch failed (cap_end=%d inst_err=%d[%s] result_out=%d | B=%d K=%d hd_len=%d hd_short=%d)\n",
              static_cast<int>(cap_end_err), static_cast<int>(inst_err_b), cudaGetErrorString(inst_err_b),
              inst_res_b, B, K, hd_lenient_on ? 1 : 0, hd_short_direct ? 1 : 0);
      (void)cudaGetLastError();
      if (ex) cudaGraphExecDestroy(ex);
      cudaGraphDestroy(g);
      return nullptr;
    }
    // [W12-C] Release cudaGraph_t template immediately after instantiate (-24% host RAM; never updated!)
    cudaGraphDestroy(g);
    g = nullptr;
    auto res = batch_graphs.emplace(key, GraphEntry{nullptr, ex, df_lm.ptr, cur_df2_feat, cur_df2_cap, cur_lp_work, cur_lp_cap, cur_lp_s2_cap, nullptr, nullptr, nullptr, cur_dyn_ids, cur_w2_sl, cur_sdl_hist, cur_hd_short_lm, cur_mix1_rot, nullptr, nullptr, nullptr, 0.0f, 0.0f, ++lru_clock, cur_gm_arena});
    fprintf(stderr, "[STRATA-SPEC-DEVLOOP] Captured BATCHED conditional WHILE graph (B=%d, K=%d, S=%d, M=%d, T=%d, lm_qt=%d, df_v=%d, dyn_ctx=%d, batch_sfx=%d, hd_len=%d, hd_short=%d)\n",
            B, K, S, M_tot, T, E.lm_head.qtype, df_lm.rows, dyn_on ? 1 : 0, batch_sfx_on ? 1 : 0, hd_lenient_on ? 1 : 0, hd_short_direct ? 1 : 0);
    return &res.first->second;
#endif
  }

  static inline bool lm_head_supports_fused_greedy(const Qwen38Engine& E) {
    if (!E.d_flm_val || !E.d_hc_gate) return false;
    if (E.lm_head.qtype == GGML_NVFP4) return true;
#ifndef STRATA_HIP_AMD
    if (E.lm_head.qtype == GGML_BF16 && E.lm_head.p5_bf16_active == 0u &&
        E.lm_head.cols == E.cfg.hidden &&
        E.lm_head.row_bytes == E.lm_head.cols * 2 &&
        (E.lm_head.cols & 63) == 0 &&
        (reinterpret_cast<uintptr_t>(E.lm_head.ptr) & 15) == 0) {
      return true;
    }
#endif
    return false;
  }

  static inline bool lm_head_supports_devloop_greedy(const Qwen38Engine& E) {
    if (lm_head_supports_fused_greedy(E)) return true;
    return (E.lm_head.qtype == GGML_BF16 && E.d_logits != nullptr);
  }

  // Returns >0 tokens emitted, 0 if SAM hit / fallback requested, <0 on error/ineligible.
  int32_t run_burst(
      int32_t slot_id, int32_t cur_tok, int32_t pos0, int32_t draft_k,
      int32_t max_rounds, int32_t token_budget,
      const SlotSpecParams& sp, const int32_t* eos_ids, int32_t n_eos,
      int32_t ignore_eos, int32_t block_premature_eos,
      int32_t* out_toks, int32_t* out_eos_guard_saves) {
    Qwen38Engine& E = *eng;
    if (!eng || slot_id < 0 || slot_id >= E.batch_pool_cap) return -1;
    if (draft_k < 3 || draft_k >= kDf2MaxBlock || max_rounds < 1 || token_budget < 1) return -1;
    if (sp.accept_top_k > 1 || sp.grammar_row_base >= 0 || sp.slot_max_k < 0) return -1;
    const bool async_gram_req = ((sp.think_mask_flags & kMaskBitAsyncGrammar) != 0);
    if (async_gram_req && (!E.gm_rt.initialized || !E.d_logits || !ensure_gm_devloop_bufs())) return -1;
    const bool async_gram_on = (async_gram_req && E.gm_rt.initialized);
    static const bool sampled_devloop_en = []() {
      const char* ev = getenv("STRATA_SAMPLED_DEVLOOP");
      return !(ev && atoi(ev) == 0);
    }();
    const bool is_sampled = (sp.temp > 0.0f);
    if (is_sampled && (!sampled_devloop_en || !E.d_logits || !E.d_ver_row_draft_q ||
                       !E.d_ver_row_q_ids || !E.d_ver_row_q_probs)) {
      return -1;
    }
    if (!is_sampled && !async_gram_on && !lm_head_supports_devloop_greedy(E)) return -1;
    const bool hd_lenient_rb =
        (!async_gram_on && !is_sampled && E.hd_spec_rt.cfg.is_lenient_active() &&
         E.hd_spec_rt.d_ver_log_z != nullptr && E.hd_spec_rt.d_ver_draft_l != nullptr &&
         E.d_ver_p1_max_l != nullptr && E.d_ver_p1_argmax != nullptr &&
         (kSdlMaxExtK + 1) <= E.hd_spec_rt.max_ver_m);
    const bool hd_sampled_boost_rb =
        (!async_gram_on && is_sampled && E.hd_spec_rt.cfg.is_lenient_active() && sampled_hd_soft_boost_enabled());
    const bool allow_short_direct_rb =
#ifdef STRATA_HIP_AMD
        false;
#else
        (!async_gram_on && !is_sampled && E.target_lm_shortlist.active && E.lm_head_target_short.ptr != nullptr &&
         (kSdlMaxExtK + 1) <= E.target_lm_shortlist.max_M &&
         E.hd_spec_rt.d_ver_log_z != nullptr && E.hd_spec_rt.d_ver_draft_l != nullptr &&
         E.d_ver_p1_max_l != nullptr && E.d_ver_p1_argmax != nullptr &&
         E.d_logits != nullptr &&
         E.grammar_bitmap_cap == 0);
#endif
    if (hd_lenient_rb && !allow_short_direct_rb && !E.d_logits) return -1;
    if (!async_gram_on && !is_sampled && !hd_lenient_rb && !allow_short_direct_rb && E.target_lm_shortlist.active &&
        (sp.think_mask_flags != 0 || sp.ban_tok_id >= 0)) return -1;
    if (!E.d_slot_spec_params || !E.df2.loaded || !E.df2.enabled || !E.df2.d_b_kc) return -1;
    if (static_cast<size_t>(slot_id) >= E.df2.slot_kv_len.size() || E.df2.slot_kv_len[slot_id] != pos0) return -1;

    const bool slot_cont = (slot_id >= 0 && slot_id < 64 && slot_last_pos[slot_id] == pos0 && pos0 > 0);
    const float init_ema = (slot_cont && slot_ema_acc[slot_id] > 0.0f) ? slot_ema_acc[slot_id] : 4.0f;

    const int32_t base_K = (sp.slot_max_k > 0) ? std::min<int32_t>(draft_k, sp.slot_max_k) : draft_k;
    int32_t K = base_K;
    if (E.hypermoe_cfg.tree_ctrl_enabled && base_K >= 3) {
      // [P1-4] Hyper-MoE Mode A (0.000000 KL): Coupon-Collector Bellman verify width controller.
      // Cold start probes at M* = min(base_K + 1, 16); continuing rounds invert right-truncated
      // slot_ema_acc (which tracks obs_acc = m_acc - 1 <= prev_K) so high-q slots never deadlock at K=3!
      const int32_t m_cap = std::min<int32_t>(base_K + 1, strata::kGdnMaxPendS);
      int32_t m_star = std::min<int32_t>(m_cap, 16);
      if (slot_cont && slot_id >= 0 && slot_id < 64) {
        const int32_t prev_k = (slot_last_k[slot_id] >= 3) ? slot_last_k[slot_id] : base_K;
        const float q_hat = strata::hypermoe::q_hat_from_truncated_ema_drafts(init_ema, prev_k);
        m_star = E.hypermoe_select_verify_width(q_hat, m_cap);
      }
      K = std::max<int32_t>(3, std::min<int32_t>(base_K, m_star - 1));
    }
    if (K < 3) return -1;
    const int32_t S = K + 1;
    const int32_t T = E.get_slot_loop_passes(slot_id);

    static const int df2_full_vocab_env = []() {
      const char* ev = getenv("STRATA_DF2_FULL_VOCAB");
      return (ev && ev[0]) ? ((atoi(ev) != 0) ? 1 : 0) : -1;
    }();
    const bool df2_full_vocab = (df2_full_vocab_env >= 0)
        ? (df2_full_vocab_env != 0)
#ifndef STRATA_HIP_AMD
        : (strata_qwen_effective_num_sms() >= 80);
#else
        : false;
#endif
    static const bool df2_no_w2      = []() { const char* ev = getenv("STRATA_DF2_NO_W2"); return (ev && atoi(ev) != 0); }();
    static const bool no_devloop_tree = []() { const char* ev = getenv("STRATA_NO_SPEC_DEVLOOP_TREE"); return (ev && atoi(ev) != 0); }();
    static const bool no_sampled_tree = []() { const char* ev = getenv("STRATA_NO_SAMPLED_TREE"); return (ev && atoi(ev) != 0); }();
    static const bool multi_depth_tree = []() { const char* ev = getenv("STRATA_TREE_MULTI_DEPTH"); return !(ev && atoi(ev) == 0); }();
    static const bool legacy_sam_bounce = []() { const char* ev = getenv("STRATA_LEGACY_SAM_BOUNCE"); return (ev && atoi(ev) != 0); }();
    static const int32_t adaptive_k_env = []() {
      const char* ev = getenv("STRATA_ADAPTIVE_DEVLOOP_K");
      if (!ev || !ev[0]) return 2;  // default: per-round dynamic n_valid 4/5-way SWITCH (S in {1,2,4,8[,16]})
      return std::max<int32_t>(0, std::min<int32_t>(2, atoi(ev)));
    }();
    static const bool ver_switch_pmin_explicit = []() {
      const char* ev = getenv("STRATA_VER_SWITCH_PMIN");
      return (ev && ev[0]);
    }();
    // [v16] Decouple ver_switch_pmin from df2_full_vocab (always 0.06f default) so shortlist A/B works cleanly!
    static const float ver_switch_pmin = []() {
      const char* ev = getenv("STRATA_VER_SWITCH_PMIN");
      if (!ev || !ev[0]) return 0.06f;
      return std::max<float>(0.0f, std::min<float>(0.85f, static_cast<float>(atof(ev))));
    }();
    static const bool ver_switch_sampled = []() {
      const char* ev = getenv("STRATA_VER_SWITCH_SAMPLED");
      return !(ev && atoi(ev) == 0);
    }();
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    int32_t adapt_mode = (K >= 6) ? adaptive_k_env : 0;
    if (adapt_mode == 2 && is_sampled && !ver_switch_sampled) adapt_mode = 1;
    const bool gpu_sfx_on =
        (gpu_suffix_enabled() && (!is_sampled || sampled_gpu_suffix_enabled()) &&
         adapt_mode == 2 && K >= 7 && T == 1 &&
         E.d_sdl_hist_toks != nullptr && E.d_sdl_hist_len != nullptr &&
         (!is_sampled || (E.df2.d_b_draft_q != nullptr && E.df2.d_b_q_ids != nullptr &&
                          E.df2.d_b_q_probs != nullptr)));
    const bool hop2_cascade_on =
        (adapt_mode == 2 && T == 1 && K >= 4 && K <= 7 && E.df2.cfg.block_size == 8 &&
         sdl_df2_hop2_cascade_enabled() &&
         E.df2.d_b_draft_q != nullptr &&
         (!is_sampled || (sampled_tb_buf.is_ready() &&
                          d_hop2_slot_params != nullptr &&
                          E.df2.d_b_q_ids != nullptr && E.df2.d_b_q_probs != nullptr &&
                          E.d_slot_spec_params != nullptr)));
    const bool hop2_selfkv_on =
        (hop2_cascade_on && sdl_df2_hop2_selfkv_enabled() &&
         E.df2.d_ovl_kc != nullptr && E.df2.d_ovl_vc != nullptr);
    const bool wide_tree_s16_pot =
        (adapt_mode == 2 && T == 1 && K >= 4 && K <= 7 && sdl_wide_tree_s16_enabled() &&
         E.cfg.tree_spec > 0 && !no_devloop_tree && (!is_sampled || !no_sampled_tree));
    const bool hd_trust_burst_on =
        (!hop2_cascade_on && adapt_mode == 2 && K >= 7 && K < kSdlMaxExtK && T == 1 &&
         E.hd_spec_rt.cfg.is_trust_burst_active() &&
         E.hd_spec_rt.cfg.trust_burst_k > K &&
         E.df2.d_b_draft_q != nullptr &&
         (!is_sampled || (E.hd_spec_rt.cfg.is_lenient_active() &&
                          sampled_hd_trust_burst_enabled() &&
                          sampled_tb_buf.is_ready() &&
                          E.df2.d_b_q_ids != nullptr && E.df2.d_b_q_probs != nullptr &&
                          E.d_slot_spec_params != nullptr)));
#else
    const int32_t adapt_mode = 0;
    const bool gpu_sfx_on = false;
    const bool hop2_cascade_on = false;
    const bool hop2_selfkv_on = false;
    const bool wide_tree_s16_pot = false;
    const bool hd_trust_burst_on = false;
#endif
    const bool any_burst_on = (hop2_cascade_on || hd_trust_burst_on);
    const bool cpu_hint_on =
        (gpu_sfx_on &&
         (is_sampled ? sampled_cpu_suffix_hints_enabled() : cpu_suffix_hints_enabled()) &&
         d_cpu_hints != nullptr);

    // 0. Check Per-Slot + Shared Cross-Turn Online Suffix Automaton BEFORE launching neural devloop!
    if (E.cfg.suffix_lookup && static_cast<size_t>(slot_id) < E.slot_suffix_caches.size()) {
      auto& sc = E.slot_suffix_caches[static_cast<size_t>(slot_id)];
      if (cur_tok >= 0 && static_cast<int32_t>(sc.cur_toks.size()) == pos0) {
        sc.push_token(cur_tok);
      }
      int32_t probe[16]{};
      const int32_t min_mlen = is_sampled ? 6 : 5;
      if (!gpu_sfx_on || legacy_sam_bounce) {
        if (!is_sampled && sc.req_sam_hits > 0) return 0;
        if (sc.propose(15, 0, false, probe, min_mlen) >= 2) {
          return 0;  // hand back to normal step for 240+ tok/s K<=15 SAM burst!
        }
        if (E.shared_sam_enabled() &&
            E.shared_suffix_cache.propose_from_query(sc.cur_toks, 15, probe, min_mlen) >= 2) {
          return 0;  // cross-turn / tool-schema SAM hit!
        }
      } else if (E.shared_sam_enabled()) {
        // [W15-C] When on-device gpu_sfx_on (+ cpu_hint_on) handles K<=15 suffix bursts inside SpecDevLoop,
        // NEVER permanently ban the request on sc.req_sam_hits > 0 or bounce on per-slot sc.propose!
        // Only bounce to host for cross-turn shared_suffix_cache when (!is_sampled && !cpu_hint_on) OR
        // when shared_suffix_cache finds a strong >= 8-token cross-turn match.
        const int32_t sh_min_mlen = (!is_sampled && !cpu_hint_on) ? min_mlen : 12;
        if (E.shared_suffix_cache.propose_from_query(sc.cur_toks, 15, probe, sh_min_mlen) >= 2) {
          return 0;  // strong cross-turn / tool-schema SAM hit!
        }
      }
    }
    // [W7-A + v16] When on-device GPU suffix extension covers the 4096-token ring, raise the pos0 >= 4096
    // max_rounds clamp from 3 to 16 so long research prompts don't drop back to 3-round host syncs!
    const int32_t sam_sync_pos = gpu_sfx_on ? kSdlHistCap : 384;
    const int32_t sam_sync_max_rounds = gpu_sfx_on ? 16 : 3;
    if (pos0 >= sam_sync_pos && E.cfg.suffix_lookup && max_rounds > sam_sync_max_rounds) {
      max_rounds = sam_sync_max_rounds;
    }
    const int32_t max_S = (gpu_sfx_on || any_burst_on || wide_tree_s16_pot) ? std::max<int32_t>(S, kSdlMaxExtK + 1) : S;
    const int32_t eff_budget = std::min<int32_t>(token_budget, kMaxBurstToks);
    const int32_t max_new_toks = std::min<int32_t>(eff_budget, max_rounds * max_S);
    if (!E.df2.ensure_feat_cap(max_S)) return -1;
    if (!E.ensure_slot_kv_mapped(slot_id, pos0 + max_new_toks + 64)) return -1;
    if (E.loop_pack.loaded && T >= 2 && S > E.loop_pack.scratch_cap_m) {
      bool lp_realloc = false;
      E.loop_pack.ensure_scratch_cap(S, E.stream, &lp_realloc);
      if (lp_realloc) { E.destroy_loop_graphs(); invalidate_graphs(); }
    }

    static const bool df2_full_vocab_explicit_on = []() {
      const char* ev = getenv("STRATA_DF2_FULL_VOCAB");
      return (ev && ev[0] && atoi(ev) != 0);
    }();
    static const bool sampled_full_vocab_explicit_on = []() {
      const char* ev = getenv("STRATA_SAMPLED_DF2_FULL_VOCAB");
      return (ev && ev[0] && atoi(ev) != 0);
    }();
    const bool explicit_full_override =
        df2_full_vocab_explicit_on || (is_sampled && sampled_full_vocab_explicit_on);
    const bool force_short = (df2_short_vocab_enabled() &&
                              (df2_short_vocab_explicit() || !explicit_full_override) &&
                              E.lm_head_mtp_short.ptr != nullptr &&
                              E.d_mtp_draft_vocab_map != nullptr);
    const bool use_sampled_full_vocab = (is_sampled && sampled_df2_full_vocab_enabled());
    const bool use_w2 = (!force_short && !df2_full_vocab && !df2_no_w2 && !use_sampled_full_vocab &&
                         E.lm_head_w2_draft.ptr != nullptr && E.lm_head_w2_draft.cols == E.cfg.hidden);
    const bool use_short = force_short ||
        (!use_w2 && !df2_full_vocab && !use_sampled_full_vocab &&
         E.lm_head_mtp_short.ptr != nullptr && E.d_mtp_draft_vocab_map != nullptr);
    if (use_short) ensure_short_vocab_dyn_bitmap();
    const RawMatrixDesc& full_df_lm = E.lm_head_mtp_nvfp4.ptr ? E.lm_head_mtp_nvfp4 : (E.df2.own_lm_nvfp4.ptr ? E.df2.own_lm_nvfp4 : E.lm_head);
    const RawMatrixDesc& df_lm = use_w2 ? E.lm_head_w2_draft : (use_short ? E.lm_head_mtp_short : full_df_lm);
    const int32_t* df_vmap = use_w2 ? E.d_lm_head_w2_vmap : (use_short ? E.d_mtp_draft_vocab_map : nullptr);
    const bool allow_tree = (!no_devloop_tree && (!is_sampled || !no_sampled_tree));
    int32_t eff_tree_mode =
        (allow_tree && E.cfg.tree_spec > 0 && E.use_batch_nvfp4_kv &&
         E.d_b_kv_k_f8 != nullptr && E.d_b_kv_v_f8 != nullptr && K >= 3)
            ? std::min<int32_t>((K >= 5) ? 2 : 1, E.cfg.tree_spec)
            : 0;
    if (eff_tree_mode == 2 && multi_depth_tree && K >= 5 && E.cfg.gdn_conv_kernel == 4 &&
        E.cfg.gdn_key_dim == 128 && E.cfg.gdn_value_dim == 128) {
      eff_tree_mode = 3;  // Multi-Depth Adaptive-Parent StairCut (tap in {0, 1, 2}, 0.00 ms extra cost!)
    }
    const int32_t eff_max_br_rb = compute_eff_max_tree_branches(is_sampled, eff_tree_mode, df2_tree_max_branches());
    if (is_sampled && eff_tree_mode > 0 && eff_max_br_rb <= 1) {
      eff_tree_mode = 0;
    }

    const int32_t fused_topk_mode_rb =
        (!async_gram_on && is_sampled && !hd_lenient_rb && strata_lm_fused_sampled_topk_enabled() &&
         sp.top_k >= 1 && sp.top_k <= 64 &&
         E.lm_head.qtype == GGML_NVFP4 && (E.lm_head.cols & 63) == 0 &&
         (E.lm_head.p6_dense_active ? ((E.lm_head.cols & 255) == 0) : ((E.lm_head.row_bytes & 15) == 0)) &&
         E.d_logits != nullptr && E.d_hc_gate != nullptr &&
         E.d_ver_p_ids != nullptr && E.d_ver_p_probs != nullptr && E.d_ver_p_nkeep != nullptr)
            ? ((sp.top_k <= 32) ? 1 : 2)
            : 0;
    const bool wide_tree_s16_on_rb = (wide_tree_s16_pot && eff_tree_mode > 0);
    // Populate h_slot_spec_params before get_or_build so any capture-time inspection sees live sp.
    E.h_slot_spec_params[0] = sp;
    const RawMatrixDesc* rescore_lm_rb = (use_w2 || use_short) ? &full_df_lm : nullptr;
    bool eff_hd_trust_burst_on = hd_trust_burst_on;
    bool eff_hop2_cascade_on = hop2_cascade_on;
    bool eff_hop2_selfkv_on  = hop2_selfkv_on;
    GraphEntry* ge = get_or_build(K, T, eff_tree_mode, is_sampled, adapt_mode, df_lm, df_vmap, rescore_lm_rb, allow_short_direct_rb, false, fused_topk_mode_rb, async_gram_on, async_gram_on ? slot_id : 0);
    if ((!ge || !entry_ready(*ge)) && any_burst_on) {
      ge = get_or_build(K, T, eff_tree_mode, is_sampled, adapt_mode, df_lm, df_vmap, rescore_lm_rb, allow_short_direct_rb, true, fused_topk_mode_rb, async_gram_on, async_gram_on ? slot_id : 0);
      if (ge && entry_ready(*ge)) {
        eff_hd_trust_burst_on = false;
        eff_hop2_cascade_on = false;
        eff_hop2_selfkv_on  = false;
      }
    }
    if (!ge || !entry_ready(*ge)) return -1;

    CUDA_CHECK(cudaMemcpyAsync(E.d_slot_spec_params, E.h_slot_spec_params, sizeof(SlotSpecParams), cudaMemcpyHostToDevice, E.stream));
    if (async_gram_on) {
      CUDA_CHECK(cudaMemsetAsync(d_gm_force_stop, 0, sizeof(int32_t), E.stream));
      CUDA_CHECK(cudaMemsetAsync(E.gm_rt.d_fail_closed, 0, sizeof(uint32_t), E.stream));
    }

    SpecDevLoopCtl c{};
    c.slot_id = slot_id;
    c.cur_tok = cur_tok;
    c.pos0 = pos0;
    c.draft_k = K;
    c.S = S;
    c.max_rounds = max_rounds;
    c.budget = eff_budget;
    c.max_context = E.cfg.max_context;
    c.ignore_eos = ignore_eos ? 1 : 0;
    c.block_premature_eos = block_premature_eos ? 1 : 0;
    c.think_mask_flags = sp.think_mask_flags;
    c.n_eos = std::min<int32_t>(n_eos, kDevLoopMaxEos);
    for (int32_t i = 0; i < c.n_eos; ++i) c.eos[i] = eos_ids[i];

    // Live slot EMA resolved above for both Hyper-MoE Bellman width selection and calibrated sampled p_min.
    const bool  sampled_turbo_on = (is_sampled && !sampled_turbo_kill_switch());
    const float sampled_pm_base  = sampled_pmin_base_from_env();
    const bool  sampled_pm_expl  = sampled_pmin_explicit_from_env();
    const bool  sampled_pm_scale = sampled_pmin_ema_scale_from_env();
    const float sampled_think_pm = sampled_think_pmin_from_env();
    const bool  in_thinking_rb   = ((sp.think_mask_flags & 16) != 0);

    // Avoid slamming greedy/Sequoia-tree draft pruning to 0.20f at pos0 >= 8192 (which degrades
    // multi-branch rescue on long Research/Agent generations); keep the calibrated 0.06f floor
    // and always honor explicit STRATA_VER_SWITCH_PMIN overrides.
    float pm = (pos0 >= 8192 && !ver_switch_pmin_explicit) ? 0.06f : 0.0f;
    if (T >= 2) pm = std::max(pm, 0.12f * static_cast<float>(T - 1));
    float greedy_pm_base = pm;
    if (adapt_mode == 2) {
      float eff_sw_pmin = ver_switch_pmin;
      if (hd_lenient_rb && !ver_switch_pmin_explicit) {
        // [Wave 11 / H1 + Wave 12 / #5a] Relax draft pruning floor proportionally to lenient KL tolerance
        // so DFlash2 proposes drafts inside the certified lenient/hi-ent acceptance band (lossless untouched = 0.06f on full-vocab DF2!).
        const auto& hcfg = E.hd_spec_rt.cfg;
        const float eps = (hcfg.lenient_hi_ent_p_top1 > 0.0f && hcfg.lenient_hi_ent_eps > hcfg.lenient_eps)
                              ? hcfg.lenient_hi_ent_eps
                              : hcfg.lenient_eps;
        const float pf  = (hcfg.lenient_hi_ent_p_top1 > 0.0f && hcfg.lenient_hi_ent_pfloor > 0.0f)
                              ? std::min<float>(hcfg.lenient_pfloor, hcfg.lenient_hi_ent_pfloor)
                              : hcfg.lenient_pfloor;
        eff_sw_pmin = std::max<float>(0.04f, std::min<float>(ver_switch_pmin, std::max<float>(pf, ver_switch_pmin * std::exp(-1.30f * eps))));
      }
      pm = std::max(pm, eff_sw_pmin);
      greedy_pm_base = pm;
      if (is_sampled) {
        if (sampled_turbo_on) {
          pm = compute_sampled_p_min(
              greedy_pm_base, sp.temp, init_ema, K,
              sampled_pm_base, sampled_pm_expl, hd_sampled_boost_rb,
              in_thinking_rb, sampled_think_pm, sampled_pm_scale);
        } else {
          pm *= 1.0f / (1.0f + 2.0f * sp.temp);
        }
      }
    } else if (is_sampled) {
      if (sampled_turbo_on) {
        pm = compute_sampled_p_min(
            greedy_pm_base, sp.temp, init_ema, K,
            sampled_pm_base, sampled_pm_expl, hd_sampled_boost_rb,
            in_thinking_rb, sampled_think_pm, sampled_pm_scale);
      } else {
        pm *= 1.0f / (1.0f + 1.5f * sp.temp);
      }
    }
    if ((eff_hd_trust_burst_on || eff_hop2_cascade_on || sdl_ovl_map_enabled()) && pm <= 0.0f) pm = 1e-6f;
    c.p_min = pm;
    c.is_sampled = is_sampled ? 1 : 0;
    c.block_verify = E.block_verify_enabled ? 1 : 0;
    c.accept_soft = sp.accept_soft;
    c.final_rng_seed = sp.rng_seed;
    c.sampled_turbo_en      = sampled_turbo_on ? 1 : 0;
    c.sampled_pmin_explicit = sampled_pm_expl ? (sampled_pm_scale ? 2 : 1) : 0;
    c.sampled_hd_lenient_en = hd_sampled_boost_rb ? 1 : 0;
    c.sampled_greedy_p_min  = greedy_pm_base;
    c.sampled_pmin_base     = sampled_pm_base;
    c.sampled_think_pmin    = sampled_think_pm;
    c.tree_spec = eff_tree_mode;
    c.max_tree_branches = compute_eff_max_tree_branches(is_sampled, eff_tree_mode, df2_tree_max_branches());
    c.k_big = K;
    c.tree_spec_big = eff_tree_mode;
    c.adaptive_k_en = adapt_mode;
    static const bool no_hd_ovl_with_tb_rb = []() {
      const char* ev = getenv("STRATA_NO_HD_OVL_WITH_TB");
      return (ev && atoi(ev) != 0);
    }();
    const bool sampled_ovl_ok_rb =
        (!is_sampled || (sampled_ovl_draft_enabled(df2_overlap_draft_enabled()) &&
                         sampled_ovl_buf.is_ready() &&
                         sampled_ovl_buf.d_ovl_slot_params != nullptr));
    c.ovl_en = (!async_gram_on && (!eff_hd_trust_burst_on || !no_hd_ovl_with_tb_rb) && df2_overlap_draft_enabled() &&
                sampled_ovl_ok_rb && adapt_mode == 2 && T == 1 && K >= 6) ? 1 : 0;
    static const bool no_w2_zcal = []() {
      const char* ev = getenv("STRATA_NO_W2_ZCAL");
      if (ev && ev[0]) return atoi(ev) != 0;
      return true;  // V15: proven +16.23 tok/s (499.98) on full-vocab DF2
    }();
    c.zcal_en = (!no_w2_zcal && is_sampled) ? 1 : 0;
    if (slot_cont) {
      c.ema_acc     = init_ema;
      c.z_ratio_ema = (slot_z_ratio_ema[slot_id] >= 1.0f) ? slot_z_ratio_ema[slot_id] : 1.0f;
      c.use_small_k = (adapt_mode == 1) ? slot_use_small[slot_id] : 0;
    } else {
      c.ema_acc     = 4.0f;
      c.z_ratio_ema = 1.0f;
      c.use_small_k = 0;
      if (dyn_pmin_state.enabled && dyn_pmin_state.d_slots != nullptr &&
          slot_id >= 0 && slot_id < dyn_pmin_state.max_slots) {
        k_galaxy_reset_pmin_slots<<<1, 1, 0, E.stream>>>(
            dyn_pmin_state.d_slots + slot_id, nullptr, 1,
            (pm > 0.0f ? pm : kGalaxyPMinDefault), 1, 6);
      }
      if (E.hd_spec_rt.d_streak != nullptr && slot_id >= 0 && slot_id < strata::hyperdrive::kHdMaxSlots) {
        CUDA_CHECK(cudaMemsetAsync(&E.hd_spec_rt.d_streak->streak[slot_id], 0, sizeof(int32_t), E.stream));
      }
    }
    c.cur_m_eff = S;
    c.gpu_suffix_en = gpu_sfx_on ? 1 : 0;  // [W7-A]
    c.hd_trust_burst_en = eff_hd_trust_burst_on ? 1 : 0;  // [Wave 11 / H1]
    c.hop2_cascade_en   = eff_hop2_cascade_on ? 1 : 0;    // [v17 A1]
    c.hop2_selfkv_en    = eff_hop2_selfkv_on ? 1 : 0;     // [v17 A1]
    c.wide_tree_s16_en  = wide_tree_s16_on_rb ? 1 : 0;    // [v17 B1]
    c.adapt2_s4_ema     = (adapt_mode == 2 && sdl_adapt2_low_ema_s4_enabled()) ? sdl_adapt2_s4_ema_thresh() : 0.0f;  // [v17.3]

    const auto& hist = E.slot_tok_hists[static_cast<size_t>(slot_id)];
    const int32_t hlen = std::min<int32_t>(static_cast<int32_t>(hist.size()), 8);
    c.ple_hist_len = hlen;
    for (int32_t s = 0; s < hlen; ++s) {
      c.ple_hist[s] = hist[hist.size() - 1 - static_cast<size_t>(s)];
    }
    *h_ctl = c;
    CUDA_CHECK(cudaMemcpyAsync(d_ctl, h_ctl, sizeof(SpecDevLoopCtl), cudaMemcpyHostToDevice, E.stream));

    const auto t0 = std::chrono::steady_clock::now();
#ifdef STRATA_HIP_AMD
    const bool dyn_on_rb = (df2_dyn_ctx_enabled() && E.d_w2_in_shortlist != nullptr &&
                            E.d_df2_dyn_ctx_ids != nullptr && E.d_df2_dyn_ctx_cnt != nullptr &&
                            E.d_df2_dyn_ctx_cursor != nullptr);
    CUDA_CHECK(ge->aql_loop->launch([&](hipStream_t st) {
      k_sdl_seed<<<1, 32, 0, st>>>(
          d_ctl, E.d_b_slot_ids, E.df2.d_b_slot_ids, E.df2.d_b_anchor_tok,
          E.df2.d_b_pos0, E.df2.d_b_p_min, E.df2.d_b_z_ratio_ema, E.df2.d_b_ema_acc,
          ge->aql_loop->d_cond,
          dyn_on_rb ? E.d_w2_in_shortlist : nullptr, E.cfg.vocab, kMaxBatchSlots + 1,
          dyn_on_rb ? E.d_df2_dyn_ctx_ids : nullptr,
          dyn_on_rb ? E.d_df2_dyn_ctx_cnt : nullptr,
          dyn_on_rb ? E.d_df2_dyn_ctx_cursor : nullptr,
          E.d_sdl_hist_toks, E.d_sdl_hist_len,
          nullptr, 0);
    }, E.stream, max_rounds));
#else
    CUDA_CHECK(cudaGraphLaunch(ge->exec, E.stream));
#endif
    uint32_t h_gm_fc = 0u;
    if (async_gram_on) {
      CUDA_CHECK(cudaMemcpyAsync(&h_gm_fc, E.gm_rt.d_fail_closed, sizeof(uint32_t), cudaMemcpyDeviceToHost, E.stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(h_ctl, d_ctl, sizeof(SpecDevLoopCtl), cudaMemcpyDeviceToHost, E.stream));
    CUDA_CHECK(cudaMemcpyAsync(h_gen_ids, d_gen_ids, static_cast<size_t>(max_new_toks) * sizeof(int32_t), cudaMemcpyDeviceToHost, E.stream));
    CUDA_CHECK(cudaStreamSynchronize(E.stream));
    const auto t1 = std::chrono::steady_clock::now();
    E.batch_async_tail_pending = false;
    if (async_gram_on && h_gm_fc != 0u) {
      if (out_eos_guard_saves) *out_eos_guard_saves = 0;
      return -13;
    }

    const int32_t n_gen = std::max<int32_t>(0, std::min<int32_t>(h_ctl->gen_cnt, eff_budget));
    if (n_gen > 0) {
      memcpy(out_toks, h_gen_ids, static_cast<size_t>(n_gen) * sizeof(int32_t));
      auto& sh = E.slot_tok_hists[static_cast<size_t>(slot_id)];
      sh.push_back(cur_tok);
      for (int32_t j = 0; j < n_gen - 1; ++j) sh.push_back(out_toks[j]);

      if (static_cast<size_t>(slot_id) < E.slot_suffix_caches.size()) {
        auto& sc = E.slot_suffix_caches[static_cast<size_t>(slot_id)];
        if (cur_tok >= 0 && static_cast<int32_t>(sc.cur_toks.size()) == pos0) {
          sc.push_token(cur_tok);
        }
        for (int32_t j = 0; j < n_gen - 1; ++j) sc.push_token(out_toks[j]);
      }
      if (cur_tok >= 0) E.shadow_observe_slot(slot_id, pos0, &cur_tok, 1);
      if (n_gen > 1) E.shadow_observe_slot(slot_id, pos0 + 1, out_toks, n_gen - 1);
      E.df2.slot_kv_len[static_cast<size_t>(slot_id)] = h_ctl->final_pos;
    }

    const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    E.stats.spec_rounds          += h_ctl->rounds_done;
    E.stats.spec_drafts_offered  += h_ctl->drafts_offered;
    E.stats.spec_drafts_accepted += h_ctl->drafts_accepted;
    const double tm_draft_ms  = static_cast<double>(h_ctl->ts_draft_ns)  * 1e-6;
    const double tm_ple_ms    = static_cast<double>(h_ctl->ts_ple_ns)    * 1e-6;
    const double tm_verify_ms = static_cast<double>(h_ctl->ts_verify_ns) * 1e-6;
    const double tm_inject_ms = static_cast<double>(h_ctl->ts_inject_ns) * 1e-6;
    const double tm_sum_ms    = tm_draft_ms + tm_ple_ms + tm_verify_ms + tm_inject_ms;
    if (devloop_timing_enabled() && tm_sum_ms > 0.0) {
      E.stats.spec_draft_ms  += tm_draft_ms;
      E.stats.spec_verify_ms += tm_verify_ms;
      if (h_ctl->rounds_done > 0) {
        const double rds_d = static_cast<double>(h_ctl->rounds_done);
        const double other_ms = std::max(0.0, wall_ms - tm_sum_ms);
        fprintf(stderr,
                "[STRATA-DEVLOOP-TIMING] rds=%d gen=%d wall=%.2fms draft=%.2fms(%.3f/r) ple=%.2fms(%.3f/r) verify=%.2fms(%.3f/r) inject=%.2fms(%.3f/r) other=%.2fms(%.3f/r)\n",
                h_ctl->rounds_done, n_gen, wall_ms,
                tm_draft_ms, tm_draft_ms / rds_d,
                tm_ple_ms, tm_ple_ms / rds_d,
                tm_verify_ms, tm_verify_ms / rds_d,
                tm_inject_ms, tm_inject_ms / rds_d,
                other_ms, other_ms / rds_d);
      }
    } else {
      E.stats.spec_verify_ms += wall_ms;
    }
    static const bool log_tree_stats = []() { const char* ev = getenv("STRATA_TREE_STATS"); return (ev && atoi(ev) != 0); }();
    if (log_tree_stats && h_ctl->rounds_done > 0) {
      fprintf(stderr, "[STRATA-TREE-STATS] sampled=%d tree=%d br=%d rds=%d gen=%d tok/rd=%.2f alt_wins=%d alt1_wins=%d alt2_wins=%d small_rds=%d s16=%d sfx=%d cpu_sfx=%d hop2=%d z_ema=%.3f l12_cmp=%d l12_saved=%d l20_cmp=%d l20_saved=%d ovl=%d/%d/%d ovl_map=%d\n",
              is_sampled ? 1 : 0, eff_tree_mode, h_ctl->max_tree_branches, h_ctl->rounds_done, n_gen,
              static_cast<double>(n_gen) / static_cast<double>(h_ctl->rounds_done),
              h_ctl->tree_alt_wins, h_ctl->tree_alt1_wins, h_ctl->tree_alt2_wins, h_ctl->small_k_rounds,
              h_ctl->s16_rounds, h_ctl->sfx_ext_rounds, h_ctl->cpu_sfx_hint_hits, h_ctl->hop2_rounds,
              static_cast<double>(h_ctl->z_ratio_ema),
              h_ctl->l12_compacted_rounds, h_ctl->l12_rows_saved,
              h_ctl->l20_compacted_rounds, h_ctl->l20_rows_saved,
              h_ctl->ovl_hits, h_ctl->ovl_misses, h_ctl->ovl_launched, h_ctl->ovl_map_hits);
    }
    if (slot_id >= 0 && slot_id < 64) {
      slot_ema_acc[slot_id]     = h_ctl->ema_acc;
      slot_z_ratio_ema[slot_id] = h_ctl->z_ratio_ema;
      if (adapt_mode == 1) slot_use_small[slot_id] = h_ctl->use_small_k;
      slot_last_pos[slot_id]    = h_ctl->final_pos;
      slot_last_k[slot_id]      = K;
    }
    if (out_eos_guard_saves) *out_eos_guard_saves = h_ctl->eos_guard_saves;
    return n_gen;
  }

  // Batched B=2..32 greedy DFlash2 burst runner (runs up to max_rounds=6 consecutive batched rounds on-device!)
  // Returns total rounds executed (>0 on success, <0 if ineligible -> caller falls back to cuda_slot_spec_step_batch).
  int32_t run_burst_batch(
      int32_t B,
      const int32_t* slot_ids, const int32_t* cur_toks, const int32_t* pos0s,
      int32_t draft_k, int32_t max_rounds, const int32_t* token_budgets,
      const SlotSpecParams* sp_arr, const int32_t* eos_ids, int32_t n_eos,
      const int32_t* ignore_eos_arr, const int32_t* block_premature_eos_arr,
      int32_t out_stride, int32_t* out_toks, int32_t* out_counts, int32_t* out_eos_guard_saves) {
    Qwen38Engine& E = *eng;
    if (!eng || B < 2 || B > BatchSpecDevLoopCtl::kMaxB) return -1;
    if (draft_k < 2 || draft_k >= kDf2MaxBlock || max_rounds < 1 || out_stride < 4) return -1;
    if (!E.d_slot_spec_params) return -1;
    if (!E.df2.loaded || !E.df2.enabled || !E.df2.d_b_kc) return -1;
    const int32_t S = draft_k + 1;
    const int32_t M_tot = B * S;
    if (M_tot < 4 || M_tot > kDf2MaxBatchM || B * draft_k > kDf2MaxDraftM) return -1;
    if (max_rounds > 6) max_rounds = 6;

    const int32_t T0 = E.get_slot_loop_passes(slot_ids[0]);
    bool any_mask_b = false;
    bool any_async_gram_b = false;
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = slot_ids[b];
      if (sid < 0 || sid >= E.batch_pool_cap) return -1;
      if (E.get_slot_loop_passes(sid) != T0) return -1;
      if (token_budgets[b] < 2) return -1;
      const auto& sp = sp_arr[b];
      if (sp.temp > 0.0f || sp.accept_top_k > 1 || sp.grammar_row_base >= 0 || sp.slot_max_k != 0) return -1;
      if ((sp.think_mask_flags & kMaskBitAsyncGrammar) != 0) any_async_gram_b = true;
      if (sp.think_mask_flags != 0 || sp.ban_tok_id >= 0) any_mask_b = true;
      if (static_cast<size_t>(sid) >= E.df2.slot_kv_len.size() || E.df2.slot_kv_len[sid] != pos0s[b]) return -1;
      const int32_t eff_bud = std::min<int32_t>(token_budgets[b], std::min<int32_t>(out_stride, BatchSpecDevLoopCtl::kMaxToksPerSlot));
      const int32_t max_new = std::min<int32_t>(eff_bud, max_rounds * S);
      if (!E.ensure_slot_kv_mapped(sid, pos0s[b] + max_new + 64)) return -1;
    }
    if (any_async_gram_b) {
      if (!E.gm_rt.initialized || !E.d_logits || !ensure_gm_devloop_bufs() ||
          B > neutr_grammar::NEUTR_GM_MAX_LANES ||
          M_tot > neutr_grammar::NEUTR_GM_DEFAULT_MAX_PACKED_ROWS ||
          M_tot > E.gm_rt.layout.max_packed_rows) {
        return -1;
      }
    } else if (!lm_head_supports_devloop_greedy(E)) {
      return -1;
    }
    const bool hd_lenient_bb =
        (!any_async_gram_b && E.hd_spec_rt.cfg.is_lenient_active() &&
         E.hd_spec_rt.d_ver_log_z != nullptr && E.hd_spec_rt.d_ver_draft_l != nullptr &&
         E.d_ver_p1_max_l != nullptr && E.d_ver_p1_argmax != nullptr &&
         M_tot <= E.hd_spec_rt.max_ver_m);
    const bool allow_short_direct_bb =
#ifdef STRATA_HIP_AMD
        false;
#else
        (!any_async_gram_b && E.target_lm_shortlist.active &&
         E.lm_head_target_short.ptr != nullptr && M_tot <= E.target_lm_shortlist.max_M &&
         E.hd_spec_rt.d_ver_log_z != nullptr && E.hd_spec_rt.d_ver_draft_l != nullptr &&
         E.d_ver_p1_max_l != nullptr && E.d_ver_p1_argmax != nullptr &&
         E.d_logits != nullptr &&
         E.grammar_bitmap_cap == 0);
#endif
    if (hd_lenient_bb && !allow_short_direct_bb && !E.d_logits) return -1;
    if (!any_async_gram_b && !hd_lenient_bb && !allow_short_direct_bb && E.target_lm_shortlist.active && any_mask_b) return -1;
    if (!E.df2.ensure_feat_cap(M_tot)) return -1;
    if (E.loop_pack.loaded && T0 >= 2 && M_tot > E.loop_pack.scratch_cap_m) {
      bool lp_realloc = false;
      E.loop_pack.ensure_scratch_cap(M_tot, E.stream, &lp_realloc);
      if (lp_realloc) { E.destroy_loop_graphs(); invalidate_graphs(); }
    }

    static const int df2_full_vocab_env = []() {
      const char* ev = getenv("STRATA_DF2_FULL_VOCAB");
      return (ev && ev[0]) ? ((atoi(ev) != 0) ? 1 : 0) : -1;
    }();
    const bool df2_full_vocab = (df2_full_vocab_env >= 0)
        ? (df2_full_vocab_env != 0)
#ifndef STRATA_HIP_AMD
        : (strata_qwen_effective_num_sms() >= 80);
#else
        : false;
#endif
    static const bool df2_full_vocab_explicit_on = []() {
      const char* ev = getenv("STRATA_DF2_FULL_VOCAB");
      return (ev && ev[0] && atoi(ev) != 0);
    }();
    static const bool df2_no_w2      = []() { const char* ev = getenv("STRATA_DF2_NO_W2"); return (ev && atoi(ev) != 0); }();
    const bool force_short = (df2_short_vocab_enabled() &&
                              (df2_short_vocab_explicit() || !df2_full_vocab_explicit_on) &&
                              E.lm_head_mtp_short.ptr != nullptr &&
                              E.d_mtp_draft_vocab_map != nullptr);
    const bool use_w2 = (!force_short && !df2_full_vocab && !df2_no_w2 &&
                         E.lm_head_w2_draft.ptr != nullptr && E.lm_head_w2_draft.cols == E.cfg.hidden);
    const bool use_short = force_short ||
        (!use_w2 && !df2_full_vocab &&
         E.lm_head_mtp_short.ptr != nullptr && E.d_mtp_draft_vocab_map != nullptr);
    if (use_short) ensure_short_vocab_dyn_bitmap();
    const RawMatrixDesc& full_df_lm = E.lm_head_mtp_nvfp4.ptr ? E.lm_head_mtp_nvfp4 : (E.df2.own_lm_nvfp4.ptr ? E.df2.own_lm_nvfp4 : E.lm_head);
    const RawMatrixDesc& df_lm = use_w2 ? E.lm_head_w2_draft : (use_short ? E.lm_head_mtp_short : full_df_lm);
    const int32_t* df_vmap = use_w2 ? E.d_lm_head_w2_vmap : (use_short ? E.d_mtp_draft_vocab_map : nullptr);

    // Populate h_slot_spec_params BEFORE get_or_build_batch so capture-time slmc_think_ok & graph key see live sp_arr!
    memcpy(E.h_slot_spec_params, sp_arr, static_cast<size_t>(B) * sizeof(SlotSpecParams));
    const RawMatrixDesc* rescore_lm_bb = (use_w2 || use_short) ? &full_df_lm : nullptr;
    GraphEntry* ge = get_or_build_batch(B, draft_k, T0, df_lm, df_vmap, rescore_lm_bb, allow_short_direct_bb, any_async_gram_b);
    if (!ge || !entry_ready(*ge)) return -1;

    CUDA_CHECK(cudaMemcpyAsync(E.d_slot_spec_params, E.h_slot_spec_params,
                               static_cast<size_t>(B) * sizeof(SlotSpecParams), cudaMemcpyHostToDevice, E.stream));
    if (any_async_gram_b) {
      CUDA_CHECK(cudaMemsetAsync(d_gm_force_stop, 0, sizeof(int32_t), E.stream));
      CUDA_CHECK(cudaMemsetAsync(E.gm_rt.d_fail_closed, 0, sizeof(uint32_t), E.stream));
    }

    BatchSpecDevLoopCtl c{};
    c.B = B;
    c.draft_k = draft_k;
    c.S = S;
    c.max_rounds = max_rounds;
    c.max_context = E.cfg.max_context;
    c.batch_gpu_suffix_en = (batch_gpu_suffix_enabled() && E.d_sdl_hist_toks != nullptr && E.d_sdl_hist_len != nullptr) ? 1 : 0;
    c.n_eos = std::min<int32_t>(n_eos, kDevLoopMaxEos);
    for (int32_t i = 0; i < c.n_eos; ++i) c.eos[i] = eos_ids[i];
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = slot_ids[b];
      c.slot_id[b] = sid;
      c.cur_tok[b] = cur_toks[b];
      c.pos0[b]    = pos0s[b];
      c.budget[b]  = std::min<int32_t>(token_budgets[b], std::min<int32_t>(out_stride, BatchSpecDevLoopCtl::kMaxToksPerSlot));
      c.ignore_eos[b] = (ignore_eos_arr && ignore_eos_arr[b]) ? 1 : 0;
      c.block_premature_eos[b] = (block_premature_eos_arr && block_premature_eos_arr[b]) ? 1 : 0;
      c.think_mask_flags[b] = sp_arr[b].think_mask_flags;
      float pm = (B <= 3 ? 0.25f : (B <= 8 ? 0.35f : 0.40f)) + ((pos0s[b] >= 8192) ? 0.08f : 0.0f) + 0.06f * static_cast<float>(T0 - 1);
      if (hd_lenient_bb) {
        const float eps = E.hd_spec_rt.cfg.lenient_eps;
        const float pf  = E.hd_spec_rt.cfg.lenient_pfloor;
        pm = std::max<float>(0.05f, std::min<float>(pm, std::max<float>(pf, pm * std::exp(-1.10f * eps))));
      }
      c.p_min[b] = std::min(0.65f, std::max(0.0f, pm));
      if (dyn_pmin_state.enabled && dyn_pmin_state.d_slots != nullptr &&
          sid >= 0 && sid < dyn_pmin_state.max_slots &&
          (sid >= 64 || slot_last_pos[sid] != pos0s[b] || pos0s[b] <= 0)) {
        k_galaxy_reset_pmin_slots<<<1, 1, 0, E.stream>>>(
            dyn_pmin_state.d_slots + sid, nullptr, 1,
            (c.p_min[b] > 0.0f ? c.p_min[b] : kGalaxyPMinDefault), 1, 6);
      }
      if (E.hd_spec_rt.d_streak != nullptr && sid >= 0 && sid < strata::hyperdrive::kHdMaxSlots &&
          (sid >= 64 || slot_last_pos[sid] != pos0s[b] || pos0s[b] <= 0)) {
        CUDA_CHECK(cudaMemsetAsync(&E.hd_spec_rt.d_streak->streak[sid], 0, sizeof(int32_t), E.stream));
      }
      const auto& hist = E.slot_tok_hists[static_cast<size_t>(sid)];
      const int32_t hlen = std::min<int32_t>(static_cast<int32_t>(hist.size()), 8);
      c.ple_hist_len[b] = hlen;
      for (int32_t s = 0; s < hlen; ++s) {
        c.ple_hist[b][s] = hist[hist.size() - 1 - static_cast<size_t>(s)];
      }
    }
    *h_b_ctl = c;
    CUDA_CHECK(cudaMemcpyAsync(d_b_ctl, h_b_ctl, sizeof(BatchSpecDevLoopCtl), cudaMemcpyHostToDevice, E.stream));

    const auto t0 = std::chrono::steady_clock::now();
#ifdef STRATA_HIP_AMD
    const bool dyn_on_bb = (df2_dyn_ctx_enabled() && E.d_w2_in_shortlist != nullptr &&
                            E.d_df2_dyn_ctx_ids != nullptr && E.d_df2_dyn_ctx_cnt != nullptr &&
                            E.d_df2_dyn_ctx_cursor != nullptr);
    CUDA_CHECK(ge->aql_loop->launch([&](hipStream_t st) {
      k_bsdl_seed<<<1, 32, 0, st>>>(
          d_b_ctl, E.d_b_slot_ids, E.df2.d_b_slot_ids, E.df2.d_b_anchor_tok,
          E.df2.d_b_pos0, E.df2.d_b_p_min, ge->aql_loop->d_cond,
          dyn_on_bb ? E.d_w2_in_shortlist : nullptr, E.cfg.vocab, kMaxBatchSlots + 1,
          dyn_on_bb ? E.d_df2_dyn_ctx_ids : nullptr,
          dyn_on_bb ? E.d_df2_dyn_ctx_cnt : nullptr,
          dyn_on_bb ? E.d_df2_dyn_ctx_cursor : nullptr,
          E.d_sdl_hist_toks, E.d_sdl_hist_len,
          nullptr, 0);
    }, E.stream, max_rounds));
#else
    CUDA_CHECK(cudaGraphLaunch(ge->exec, E.stream));
#endif
    uint32_t h_gm_fc_b = 0u;
    if (any_async_gram_b) {
      CUDA_CHECK(cudaMemcpyAsync(&h_gm_fc_b, E.gm_rt.d_fail_closed, sizeof(uint32_t), cudaMemcpyDeviceToHost, E.stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(h_b_ctl, d_b_ctl, sizeof(BatchSpecDevLoopCtl), cudaMemcpyDeviceToHost, E.stream));
    CUDA_CHECK(cudaMemcpyAsync(h_b_gen_ids, d_b_gen_ids,
                               static_cast<size_t>(B) * BatchSpecDevLoopCtl::kMaxToksPerSlot * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, E.stream));
    CUDA_CHECK(cudaStreamSynchronize(E.stream));
    const auto t1 = std::chrono::steady_clock::now();
    E.batch_async_tail_pending = false;
    if (any_async_gram_b && h_gm_fc_b != 0u) {
      for (int32_t b = 0; b < B; ++b) {
        out_counts[b] = 0;
        if (out_eos_guard_saves) out_eos_guard_saves[b] = 0;
      }
      return -13;
    }

    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = slot_ids[b];
      const int32_t ng = std::max<int32_t>(0, std::min<int32_t>(h_b_ctl->gen_cnt[b], h_b_ctl->budget[b]));
      out_counts[b] = ng;
      if (out_eos_guard_saves) out_eos_guard_saves[b] = h_b_ctl->eos_guard_saves[b];
      const int32_t* src_g = h_b_gen_ids + b * BatchSpecDevLoopCtl::kMaxToksPerSlot;
      if (ng > 0) {
        memcpy(out_toks + static_cast<size_t>(b) * out_stride, src_g, static_cast<size_t>(ng) * sizeof(int32_t));
        auto& sh = E.slot_tok_hists[static_cast<size_t>(sid)];
        sh.push_back(cur_toks[b]);
        for (int32_t j = 0; j < ng - 1; ++j) sh.push_back(src_g[j]);
        if (static_cast<size_t>(sid) < E.slot_suffix_caches.size()) {
          auto& sc = E.slot_suffix_caches[static_cast<size_t>(sid)];
          if (cur_toks[b] >= 0 && static_cast<int32_t>(sc.cur_toks.size()) == pos0s[b]) {
            sc.push_token(cur_toks[b]);
          }
          for (int32_t j = 0; j < ng - 1; ++j) sc.push_token(src_g[j]);
        }
        if (cur_toks[b] >= 0) E.shadow_observe_slot(sid, pos0s[b], &cur_toks[b], 1);
        if (ng > 1) E.shadow_observe_slot(sid, pos0s[b] + 1, src_g, ng - 1);
        E.df2.slot_kv_len[static_cast<size_t>(sid)] = h_b_ctl->final_pos[b];
        if (sid >= 0 && sid < 64) slot_last_pos[sid] = h_b_ctl->final_pos[b];
      }
    }

    E.stats.spec_rounds          += h_b_ctl->rounds_done;
    E.stats.spec_drafts_offered  += h_b_ctl->drafts_offered;
    E.stats.spec_drafts_accepted += h_b_ctl->drafts_accepted;
    E.stats.spec_verify_ms       += std::chrono::duration<double, std::milli>(t1 - t0).count();
    static const bool log_batch_sfx = []() {
      const char* ev = getenv("STRATA_TREE_STATS");
      return (ev && atoi(ev) != 0);
    }();
    if (log_batch_sfx && h_b_ctl->rounds_done > 0) {
      fprintf(stderr, "[STRATA-BATCH-STATS] B=%d K=%d rds=%d offered=%d acc=%d batch_sfx_slots=%d\n",
              B, draft_k, h_b_ctl->rounds_done, h_b_ctl->drafts_offered,
              h_b_ctl->drafts_accepted, h_b_ctl->sfx_ext_slots);
    }
    return h_b_ctl->rounds_done;
  }
};
#endif  // !STRATA_SPEC_DEVLOOP_STANDALONE

}  // namespace strata

#endif  // CUDA >= 12.4 conditional graph / AMD HIP HSA-AQL persistent devloop

// =============================================================================
// [LANE-C] 2D: Lossless Two-Stage Sparse-Expert Self-Speculation
//   Stage 1: Draft K_s = 12..15 tokens using Top-3 routed experts (37.5% MoE DRAM),
//            early-stopping when top1-top2 logit margin < tau_m (F_d-measurable!).
//   Stage 2: Restore exact pos0 GDN/PLE/QSA checkpoint and verify ALL K_s + 1
//            tokens in ONE exact Top-8 full-expert super-block pass (S <= 16)
//            with exact greedy / Leviathan rejection sampling (0.000000 KL!).
// Opt-in via STRATA_SPARSE_SELF_SPEC=1 or C-ABI strata_slot_sparse_self_spec.
// =============================================================================
#if (defined(__CUDACC__) || defined(STRATA_HIP_AMD)) && !defined(STRATA_SPEC_DEVLOOP_STANDALONE)

namespace strata {

__global__ __launch_bounds__(64)
void k_sparse_record_q_step(
    const int32_t* __restrict__ d_p_ids,      // [128]
    const float*   __restrict__ d_p_probs,    // [128]
    const int32_t* __restrict__ d_p_nkeep,    // [1]
    const int32_t* __restrict__ d_chosen_tok, // [1]
    int32_t step_d,
    float*   __restrict__ d_ver_row_draft_q,  // [16]
    int32_t* __restrict__ d_ver_row_q_ids,    // [16 * kSpecMaxQSupport]
    float*   __restrict__ d_ver_row_q_probs) {// [16 * kSpecMaxQSupport]
  const int c = threadIdx.x;
  if (c >= kSpecMaxQSupport) return;
  const int32_t nk = (d_p_nkeep != nullptr) ? d_p_nkeep[0] : 0;
  const int32_t lim = (nk > kSpecMaxQSupport) ? kSpecMaxQSupport : nk;
  const int32_t chosen = d_chosen_tok[0];
  int32_t tid_c = -1;
  float   pr_c  = 0.0f;
  if (c < lim) {
    tid_c = d_p_ids[c];
    pr_c  = d_p_probs[c];
  }
  d_ver_row_q_ids[static_cast<size_t>(step_d) * kSpecMaxQSupport + c]   = tid_c;
  d_ver_row_q_probs[static_cast<size_t>(step_d) * kSpecMaxQSupport + c] = pr_c;
  if (c == 0) {
    float q_ch = 1e-12f;
    for (int i = 0; i < lim; ++i) {
      if (d_p_ids[i] == chosen) { q_ch = fmaxf(d_p_probs[i], 1e-12f); break; }
    }
    d_ver_row_draft_q[step_d] = q_ch;
  }
}

struct SparseSelfSpecState {
  static constexpr int32_t kMaxDraftK = kMaxVerifyM - 1;  // 15 (S <= 16)
  static constexpr int32_t kMaxQsaBlkStash = 6;           // covers [pos0/4 .. (pos0 + 16)/4]

  struct HostPinned {
    int32_t slot_id = 0;
    int32_t pos = 0;
    int32_t step_toks[kMaxVerifyM]{};
    int32_t ver_row_draft_tok[kMaxVerifyM]{};
    int32_t ver_accepted[kMaxVerifyM]{};
    int32_t ver_corr_tok[kMaxVerifyM]{};
    int32_t ver_noeos_tok[kMaxVerifyM]{};
    int32_t m_acc = 1;
    int32_t buf_idx = 0;
    float   margin = 0.0f;
    SlotSpecParams sp_tmp{};
  };

  Qwen38Engine* eng = nullptr;
  __nv_bfloat16* d_gdn_S_stash = nullptr;
  float*   d_gdn_conv_stash = nullptr;
  float*   d_ple_conv_stash = nullptr;
  __half*  d_qsa_raw_stash = nullptr;
  __half*  d_qsa_blk_stash = nullptr;
  HostPinned* h_pin = nullptr;
  bool stash_ready = false;

  cudaGraph_t     draft_graph[2]{};
  cudaGraphExec_t draft_exec[2]{};
  int32_t         draft_k_exp[2]{};
  bool            draft_cap_failed[2]{};
  cudaGraph_t     ver_graph[2][kMaxVerifyM + 1]{};
  cudaGraphExec_t ver_exec[2][kMaxVerifyM + 1]{};
  bool            ver_graph_df2[2][kMaxVerifyM + 1]{};
  bool            ver_cap_failed[2][kMaxVerifyM + 1]{};

  int64_t total_steps = 0;
  int64_t total_drafted = 0;
  int64_t total_accepted = 0;
  int64_t total_early_stops = 0;

  static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
  }

  static inline bool is_eos_host(int32_t t, const int32_t* eos_ids, int32_t n_eos) {
    if (t == 248044 || t == 248046) return true;
    for (int32_t i = 0; i < n_eos; ++i) {
      if (eos_ids && eos_ids[i] == t) return true;
    }
    return false;
  }

  void invalidate_graphs() {
    for (int i = 0; i < 2; ++i) {
      if (draft_exec[i])  { cudaGraphExecDestroy(draft_exec[i]); draft_exec[i] = nullptr; }
      if (draft_graph[i]) { cudaGraphDestroy(draft_graph[i]);    draft_graph[i] = nullptr; }
      draft_k_exp[i] = 0;
      draft_cap_failed[i] = false;
      for (int s = 0; s <= kMaxVerifyM; ++s) {
        if (ver_exec[i][s])  { cudaGraphExecDestroy(ver_exec[i][s]); ver_exec[i][s] = nullptr; }
        if (ver_graph[i][s]) { cudaGraphDestroy(ver_graph[i][s]);    ver_graph[i][s] = nullptr; }
        ver_graph_df2[i][s] = false;
        ver_cap_failed[i][s] = false;
      }
    }
  }

  void cleanup() {
    invalidate_graphs();
    auto df = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    df(d_gdn_S_stash);
    df(d_gdn_conv_stash);
    df(d_ple_conv_stash);
    df(d_qsa_raw_stash);
    df(d_qsa_blk_stash);
    if (h_pin) { cudaFreeHost(h_pin); h_pin = nullptr; }
    stash_ready = false;
    eng = nullptr;
  }

  ~SparseSelfSpecState() { cleanup(); }

  bool ensure_init(Qwen38Engine* e) {
    if (!e || !e->cfg.use_cuda || !e->cfg.use_cuda_graph ||
        e->cfg.exec_mode != 0 || !e->ep_graph_safe()) {
      return false;
    }
    if (eng != nullptr && eng != e) cleanup();
    eng = e;
    if (stash_ready) return true;
    Qwen38Engine& E = *eng;
    if (E.dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(E.dist_device_id));

    const int32_t H = E.cfg.hidden;
    const int32_t hc_dim = E.cfg.hc_count * H;
    const int32_t Hk = E.cfg.gdn_key_heads, Hv = E.cfg.gdn_value_heads;
    const int32_t dk = E.cfg.gdn_key_dim, dv = E.cfg.gdn_value_dim;
    const int32_t conv_dim = 2 * Hk * dk + Hv * dv;
    const size_t gdn_S_bytes = static_cast<size_t>(std::max(1, E.cfg.n_linear)) * Hv * dk * dv * sizeof(__nv_bfloat16);
    const size_t gdn_c_bytes = static_cast<size_t>(std::max(1, E.cfg.n_linear)) * conv_dim *
                               static_cast<size_t>(std::max(1, E.cfg.gdn_conv_kernel - 1)) * sizeof(float);
    const size_t ple_c_bytes = static_cast<size_t>(hc_dim) *
                               static_cast<size_t>(std::max(1, E.cfg.ple_conv_kernel - 1)) *
                               static_cast<size_t>(std::max(1, E.cfg.ple_ngram_size)) * sizeof(float);
    const size_t qsa_r_bytes = (E.qsa_n_full > 0)
                                   ? (static_cast<size_t>(E.qsa_n_full) * kBatchQsaRawRing * 128 * sizeof(__half))
                                   : 0;
    const size_t qsa_b_bytes = (E.qsa_n_full > 0)
                                   ? (static_cast<size_t>(E.qsa_n_full) * kMaxQsaBlkStash * 128 * sizeof(__half))
                                   : 0;

    if (cudaMalloc(&d_gdn_S_stash, gdn_S_bytes) != cudaSuccess ||
        cudaMalloc(&d_gdn_conv_stash, gdn_c_bytes) != cudaSuccess ||
        (E.cfg.ple_layer_id >= 0 && cudaMalloc(&d_ple_conv_stash, ple_c_bytes) != cudaSuccess) ||
        (qsa_r_bytes > 0 && cudaMalloc(&d_qsa_raw_stash, qsa_r_bytes) != cudaSuccess) ||
        (qsa_b_bytes > 0 && cudaMalloc(&d_qsa_blk_stash, qsa_b_bytes) != cudaSuccess) ||
        cudaMallocHost(&h_pin, sizeof(HostPinned)) != cudaSuccess) {
      cleanup();
      return false;
    }
    stash_ready = true;
    fprintf(stderr, "[STRATA-SPARSE-SELF-SPEC] Initialized lossless Top-3->Top-8 self-speculator (stash=%.1f MiB, S_max=%d, 0.0KL)\n",
            static_cast<double>(gdn_S_bytes + gdn_c_bytes + ple_c_bytes + qsa_r_bytes + qsa_b_bytes) / 1048576.0,
            kMaxVerifyM);
    return true;
  }

  // Strictly lossless (0.0 KL) single super-block step:
  //   Top-k_draft (default 3) autoregressive draft K_s <= 15 tokens w/ margin early-stop ->
  //   ONE exact Top-8 full-expert super-block verify (S_ver <= 16) + exact GDN/PLE/KV rollback.
  // Returns m_acc in [1 .. min(token_budget, S_ver)], or <0 if ineligible.
  int32_t run_step(
      int32_t slot_id, int32_t cur_tok, int32_t pos0,
      int32_t draft_k_override, int32_t token_budget,
      const SlotSpecParams& sp_in,
      const int32_t* eos_ids, int32_t n_eos,
      int32_t ignore_eos, int32_t block_premature_eos,
      int32_t* out_toks, int32_t* out_eos_guard_saves,
      bool allow_premature_eos_guard = true) {
    if (!eng || !stash_ready || !h_pin || !out_toks) return -1;
    Qwen38Engine& E = *eng;
    if (slot_id < 0 || slot_id >= E.batch_pool_cap) return -1;
    if (E.get_slot_loop_passes(slot_id) != 1) return -1;  // T=1 standard path
    if (token_budget < 1 || sp_in.grammar_row_base >= 0 ||
        ((sp_in.think_mask_flags & kMaskBitAsyncGrammar) != 0)) return -1;
    if (E.batch_ver_cap < kMaxVerifyM || !E.d_logits || !E.d_flm_margin ||
        !E.d_ver_accepted || !E.d_ver_corr_tok || !E.d_ver_noeos_tok ||
        !E.d_slot_spec_params || !E.d_b_gdn_S || !E.d_b_gdn_conv) {
      return -1;
    }

    const int32_t K_exp = std::max<int32_t>(2, E.cfg.n_experts_used);
    const int32_t k_draft_exps = [&]() {
      int32_t v = 3;  // default Top-3 (37.5% MoE DRAM for Top-8 Qwen3.8/Qwen4!)
      if (const char* ev = getenv("STRATA_SPARSE_SELF_SPEC_EXPS"); ev && ev[0]) v = atoi(ev);
      return std::max<int32_t>(1, std::min<int32_t>(K_exp - 1, v));
    }();
    int32_t K_s = 15;
    if (const char* ev = getenv("STRATA_SPARSE_SELF_SPEC_K"); ev && ev[0]) K_s = atoi(ev);
    if (draft_k_override > 0) K_s = draft_k_override;
    K_s = std::max<int32_t>(1, std::min<int32_t>(kMaxDraftK, K_s));
    if (token_budget <= 1) K_s = 1;
    else K_s = std::min<int32_t>(K_s, token_budget - 1);
    if (pos0 + K_s + 3 >= E.cfg.max_context) {
      K_s = std::max<int32_t>(1, E.cfg.max_context - pos0 - 3);
    }
    if (pos0 + 2 >= E.cfg.max_context) return -1;
    if (!E.ensure_slot_kv_mapped(slot_id, pos0 + K_s + 32)) return -1;

    float tau_m = 1.20f;
    if (const char* ev = getenv("STRATA_SPARSE_SELF_SPEC_TAU"); ev && ev[0]) {
      tau_m = static_cast<float>(atof(ev));
    }

    // Enforce strict 100% lossless (0.0 KL) target verification parameters!
    SlotSpecParams sp = sp_in;
    sp.accept_top_k = 1;
    sp.accept_margin = 0.0f;
    sp.accept_soft = 0.0f;
    const bool is_sampled = (sp.temp > 0.0f);
    if (is_sampled && (!E.d_ver_row_draft_q || !E.d_ver_row_q_ids || !E.d_ver_row_q_probs ||
                       !E.d_ver_p_ids || !E.d_ver_p_probs || !E.d_ver_p_nkeep)) {
      return -1;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const int32_t H = E.cfg.hidden;
    const int32_t hc_dim = E.cfg.hc_count * H;
    const int32_t Hk = E.cfg.gdn_key_heads, Hv = E.cfg.gdn_value_heads;
    const int32_t dk = E.cfg.gdn_key_dim, dv = E.cfg.gdn_value_dim;
    const int32_t conv_dim = 2 * Hk * dk + Hv * dv;
    const int32_t ple_dim = std::max<int32_t>(1, E.cfg.ple_n_heads * E.cfg.ple_head_dim);
    const size_t gdn_S_seq_stride = static_cast<size_t>(E.cfg.n_linear) * Hv * dk * dv;
    const size_t gdn_c_seq_stride = static_cast<size_t>(E.cfg.n_linear) * conv_dim *
                                    static_cast<size_t>(std::max(1, E.cfg.gdn_conv_kernel - 1));
    const size_t ple_seq_stride   = static_cast<size_t>(hc_dim) *
                                    static_cast<size_t>(std::max(1, E.cfg.ple_conv_kernel - 1)) *
                                    static_cast<size_t>(std::max(1, E.cfg.ple_ngram_size));
    const bool do_qsa_stash = (E.batch_qsa_enabled && E.qsa_enabled && E.qsa_loaded &&
                               E.d_b_qsa_raw_k != nullptr && E.d_b_qsa_blk_k != nullptr && E.qsa_n_full > 0 &&
                               d_qsa_raw_stash != nullptr && d_qsa_blk_stash != nullptr);
    const int32_t max_qsa_blks = E.cfg.max_context >> 2;
    const int32_t qsa_b0 = pos0 >> 2;
    const int32_t qsa_nb = std::min<int32_t>(kMaxQsaBlkStash, std::max<int32_t>(0, max_qsa_blks - qsa_b0));

    // 1. Flush any deferred GDN tokens into canonical checkpoint & stash exact pos0 state!
    E.flush_pending_gdn_slot(slot_id);
    int32_t saved_buf_idx = 0;
    if (E.d_b_gdn_S_buf_idx != nullptr) {
      CUDA_CHECK(cudaMemcpyAsync(&h_pin->buf_idx, E.d_b_gdn_S_buf_idx + slot_id, sizeof(int32_t), cudaMemcpyDeviceToHost, E.stream));
      CUDA_CHECK(cudaStreamSynchronize(E.stream));
      saved_buf_idx = h_pin->buf_idx & 1;
    }
    __nv_bfloat16* gdn_S_active = ((saved_buf_idx != 0 && E.d_b_gdn_S_bak != nullptr) ? E.d_b_gdn_S_bak : E.d_b_gdn_S) +
                                  static_cast<size_t>(slot_id) * gdn_S_seq_stride;
    CUDA_CHECK(cudaMemcpyAsync(d_gdn_S_stash, gdn_S_active, gdn_S_seq_stride * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, E.stream));
    CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv_stash, E.d_b_gdn_conv + static_cast<size_t>(slot_id) * gdn_c_seq_stride,
                               gdn_c_seq_stride * sizeof(float), cudaMemcpyDeviceToDevice, E.stream));
    if (E.cfg.ple_layer_id >= 0 && E.d_b_ple_conv && d_ple_conv_stash) {
      CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_stash, E.d_b_ple_conv + static_cast<size_t>(slot_id) * ple_seq_stride,
                                 ple_seq_stride * sizeof(float), cudaMemcpyDeviceToDevice, E.stream));
    }
    if (do_qsa_stash) {
      const size_t raw_slot_el = static_cast<size_t>(E.qsa_n_full) * kBatchQsaRawRing * 128;
      CUDA_CHECK(cudaMemcpyAsync(d_qsa_raw_stash, E.d_b_qsa_raw_k + static_cast<size_t>(slot_id) * raw_slot_el,
                                 raw_slot_el * sizeof(__half), cudaMemcpyDeviceToDevice, E.stream));
      if (qsa_nb > 0) {
        const size_t blk_layer_el = static_cast<size_t>(max_qsa_blks) * 128;
        const size_t blk_slot_el  = static_cast<size_t>(E.qsa_n_full) * blk_layer_el;
        for (int32_t fi = 0; fi < E.qsa_n_full; ++fi) {
          CUDA_CHECK(cudaMemcpyAsync(
              d_qsa_blk_stash + static_cast<size_t>(fi) * kMaxQsaBlkStash * 128,
              E.d_b_qsa_blk_k + static_cast<size_t>(slot_id) * blk_slot_el + static_cast<size_t>(fi) * blk_layer_el +
                  static_cast<size_t>(qsa_b0) * 128,
              static_cast<size_t>(qsa_nb) * 128 * sizeof(__half), cudaMemcpyDeviceToDevice, E.stream));
        }
      }
    }

    // RAII guard ensures Qwen38Engine MoE & DFlash2 flags are ALWAYS restored unconditionally!
    struct EngineFlagGuard {
      Qwen38Engine& e;
      int32_t old_max_k;
      float   old_mass_t;
      int32_t old_ucap;
      bool    old_df2_en;
      EngineFlagGuard(Qwen38Engine& eng_)
          : e(eng_),
            old_max_k(eng_.moe_prune_max_k),
            old_mass_t(eng_.moe_prune_mass_thresh),
            old_ucap(eng_.moe_union_cap_per_req),
            old_df2_en(eng_.df2.enabled) {}
      ~EngineFlagGuard() {
        e.moe_prune_max_k       = old_max_k;
        e.moe_prune_mass_thresh = old_mass_t;
        e.moe_union_cap_per_req = old_ucap;
        e.df2.enabled           = old_df2_en;
      }
    } flag_guard(E);

    const bool df2_was_synced =
        (E.df2.loaded && flag_guard.old_df2_en && E.df2.d_b_kc != nullptr &&
         static_cast<size_t>(slot_id) < E.df2.slot_kv_len.size() &&
         E.df2.slot_kv_len[static_cast<size_t>(slot_id)] == pos0);

    // 2. Stage 1: Autoregressive Top-3 Sparse-Expert Drafting (M=1, 37.5% MoE DRAM, margin early-stop!)
    E.moe_prune_max_k       = k_draft_exps;
    E.moe_prune_mass_thresh = 0.0f;
    E.moe_union_cap_per_req = 0;
    E.df2.enabled           = false;

    const int s_idx = is_sampled ? 1 : 0;
    auto enqueue_sparse_draft = [&]() {
      E.enqueue_cuda_forward_batch(1, 4, false, false, true, 1);
      const bool use_sp1 = (E.d_flm_val != nullptr && E.d_ver_p1_max_l != nullptr);
      const bool use_sp2 = (use_sp1 && is_sampled && Qwen38Engine::splitv_pass2_enabled() && E.has_splitv_p2_bufs());
      if (use_sp1) {
        k_spec_verify_pass1_splitv<<<dim3(kSpecSplitV, 1u), 256, 0, E.stream>>>(
            E.d_logits, E.cfg.vocab, 1, 1, nullptr, nullptr,
            E.d_slot_spec_params, nullptr, 0, 0,
            E.d_flm_val, E.d_flm_idx, E.d_flm_ne_val, E.d_flm_ne_idx);
        k_spec_verify_pass1_reduce<<<1, 32, 0, E.stream>>>(
            E.d_flm_val, E.d_flm_idx, E.d_flm_ne_val, E.d_flm_ne_idx, 1,
            E.d_ver_p1_max_l, E.d_ver_p1_argmax, E.d_ver_p1_noeos,
            use_sp2 ? E.d_ver_p2_filt_cnt : nullptr);
        if (use_sp2) {
          k_spec_verify_pass2_splitv<<<dim3(kSpecSplitV, 1u), 256, 0, E.stream>>>(
              E.d_logits, E.cfg.vocab, 1, 1, nullptr, nullptr,
              E.d_slot_spec_params, nullptr, 0, 0,
              E.d_ver_p1_max_l,
              E.d_ver_p2_part_z, E.d_ver_p2_filt_cnt, E.d_ver_p2_filt_l, E.d_ver_p2_filt_i);
        }
      }
      k_spec_verify_logits_batch<<<1, 256, 0, E.stream>>>(
          E.d_logits, E.cfg.vocab, 1, 1, nullptr, nullptr,
          E.d_slot_spec_params, E.d_ver_row_draft_tok, nullptr,
          nullptr, nullptr, E.d_ver_accepted, E.d_ver_corr_tok,
          is_sampled ? E.d_ver_p_ids : nullptr,
          is_sampled ? E.d_ver_p_probs : nullptr,
          is_sampled ? E.d_ver_p_nkeep : nullptr,
          E.d_ver_noeos_tok, nullptr, 0, 0,
          use_sp1 ? E.d_ver_p1_max_l : nullptr,
          use_sp1 ? E.d_ver_p1_argmax : nullptr,
          use_sp1 ? E.d_ver_p1_noeos : nullptr,
          use_sp2 ? E.d_ver_p2_part_z : nullptr,
          use_sp2 ? E.d_ver_p2_filt_cnt : nullptr,
          use_sp2 ? E.d_ver_p2_filt_l : nullptr,
          use_sp2 ? E.d_ver_p2_filt_i : nullptr);
      k_hv_logits_top2_margin<<<1, 256, 0, E.stream>>>(
          E.d_logits, E.cfg.vocab, 1, E.d_flm_margin, 1,
          nullptr, nullptr, E.d_slot_spec_params, nullptr, 0, 0);
    };
    if ((!draft_exec[s_idx] && !draft_cap_failed[s_idx]) || draft_k_exp[s_idx] != k_draft_exps) {
      if (draft_exec[s_idx])  { cudaGraphExecDestroy(draft_exec[s_idx]); draft_exec[s_idx] = nullptr; }
      if (draft_graph[s_idx]) { cudaGraphDestroy(draft_graph[s_idx]);    draft_graph[s_idx] = nullptr; }
      draft_k_exp[s_idx] = k_draft_exps;
      draft_cap_failed[s_idx] = !try_capture_and_instantiate_graph(
          E.stream, &draft_graph[s_idx], &draft_exec[s_idx], "sparse_self_spec_draft",
          enqueue_sparse_draft);
    }

    h_pin->slot_id = slot_id;
    h_pin->ver_row_draft_tok[0] = -1;
    CUDA_CHECK(cudaMemcpyAsync(E.d_b_slot_ids, &h_pin->slot_id, sizeof(int32_t), cudaMemcpyHostToDevice, E.stream));
    CUDA_CHECK(cudaMemcpyAsync(E.d_ver_row_draft_tok, &h_pin->ver_row_draft_tok[0], sizeof(int32_t), cudaMemcpyHostToDevice, E.stream));

    const auto& base_hist = E.slot_tok_hists[static_cast<size_t>(slot_id)];
    const size_t keep_h = std::min<size_t>(base_hist.size(), 16);
    std::vector<int32_t> draft_hist(base_hist.end() - static_cast<ptrdiff_t>(keep_h), base_hist.end());

    const bool stop_on_think_close = ((sp.think_mask_flags & (4 | 16)) != 0);
    int32_t drafts[kMaxDraftK]{};
    int32_t n_draft = 0;
    int32_t cur_d_tok = cur_tok;

    for (int32_t d = 0; d < K_s; ++d) {
      h_pin->pos = pos0 + d;
      h_pin->step_toks[0] = cur_d_tok;
      h_pin->sp_tmp = sp;
      if (is_sampled) {
        // Clamp draft top_k <= kSpecMaxQSupport (64) so q_d is 100% exact with ZERO truncation -> 0.0 KL!
        h_pin->sp_tmp.top_k = (sp.top_k > 0 && sp.top_k <= kSpecMaxQSupport) ? sp.top_k : kSpecMaxQSupport;
        h_pin->sp_tmp.rng_seed = splitmix64(sp.rng_seed ^ (0x51A7A5E100000000ULL + static_cast<uint64_t>(d)));
      }
      CUDA_CHECK(cudaMemcpyAsync(E.d_b_pos, &h_pin->pos, sizeof(int32_t), cudaMemcpyHostToDevice, E.stream));
      CUDA_CHECK(cudaMemcpyAsync(E.d_step_toks, &h_pin->step_toks[0], sizeof(int32_t), cudaMemcpyHostToDevice, E.stream));
      CUDA_CHECK(cudaMemcpyAsync(E.d_slot_spec_params, &h_pin->sp_tmp, sizeof(SlotSpecParams), cudaMemcpyHostToDevice, E.stream));
      if (E.cfg.ple_layer_id >= 0) {
        E.lookup_ple_batch_hist(&cur_d_tok, 1, draft_hist, E.h_ple_emb_pinned);
        CUDA_CHECK(cudaMemcpyAsync(E.d_ple_emb, E.h_ple_emb_pinned,
                                   static_cast<size_t>(ple_dim) * sizeof(float), cudaMemcpyHostToDevice, E.stream));
      }
      if (draft_exec[s_idx] != nullptr) {
        CUDA_CHECK(cudaGraphLaunch(draft_exec[s_idx], E.stream));
      } else {
        enqueue_sparse_draft();
      }
      if (is_sampled) {
        k_sparse_record_q_step<<<1, 64, 0, E.stream>>>(
            E.d_ver_p_ids, E.d_ver_p_probs, E.d_ver_p_nkeep, E.d_ver_corr_tok,
            d, E.d_ver_row_draft_q, E.d_ver_row_q_ids, E.d_ver_row_q_probs);
      }
      CUDA_CHECK(cudaMemcpyAsync(&h_pin->ver_corr_tok[0], E.d_ver_corr_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, E.stream));
      CUDA_CHECK(cudaMemcpyAsync(&h_pin->margin, E.d_flm_margin, sizeof(float), cudaMemcpyDeviceToHost, E.stream));
      CUDA_CHECK(cudaStreamSynchronize(E.stream));

      const int32_t dt = h_pin->ver_corr_tok[0];
      const float mg = h_pin->margin;
      drafts[n_draft++] = dt;
      cur_d_tok = dt;

      if (is_eos_host(dt, eos_ids, n_eos) || (stop_on_think_close && dt == 248069)) break;
      if (tau_m > 0.0f && mg < tau_m) {
        total_early_stops += 1;
        break;
      }
    }

    // 3. Restore exact pos0 GDN / PLE / QSA state before ONE exact Top-8 Full-Expert Verify pass!
    CUDA_CHECK(cudaMemcpyAsync(gdn_S_active, d_gdn_S_stash, gdn_S_seq_stride * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, E.stream));
    CUDA_CHECK(cudaMemcpyAsync(E.d_b_gdn_conv + static_cast<size_t>(slot_id) * gdn_c_seq_stride,
                               d_gdn_conv_stash, gdn_c_seq_stride * sizeof(float), cudaMemcpyDeviceToDevice, E.stream));
    if (E.d_b_gdn_S_buf_idx != nullptr) {
      h_pin->buf_idx = saved_buf_idx;
      CUDA_CHECK(cudaMemcpyAsync(E.d_b_gdn_S_buf_idx + slot_id, &h_pin->buf_idx, sizeof(int32_t), cudaMemcpyHostToDevice, E.stream));
    }
    E.reset_pending_gdn_slot(slot_id);
    if (E.cfg.ple_layer_id >= 0 && E.d_b_ple_conv && d_ple_conv_stash) {
      CUDA_CHECK(cudaMemcpyAsync(E.d_b_ple_conv + static_cast<size_t>(slot_id) * ple_seq_stride,
                                 d_ple_conv_stash, ple_seq_stride * sizeof(float), cudaMemcpyDeviceToDevice, E.stream));
    }
    if (do_qsa_stash) {
      const size_t raw_slot_el = static_cast<size_t>(E.qsa_n_full) * kBatchQsaRawRing * 128;
      CUDA_CHECK(cudaMemcpyAsync(E.d_b_qsa_raw_k + static_cast<size_t>(slot_id) * raw_slot_el,
                                 d_qsa_raw_stash, raw_slot_el * sizeof(__half), cudaMemcpyDeviceToDevice, E.stream));
      if (qsa_nb > 0) {
        const size_t blk_layer_el = static_cast<size_t>(max_qsa_blks) * 128;
        const size_t blk_slot_el  = static_cast<size_t>(E.qsa_n_full) * blk_layer_el;
        for (int32_t fi = 0; fi < E.qsa_n_full; ++fi) {
          CUDA_CHECK(cudaMemcpyAsync(
              E.d_b_qsa_blk_k + static_cast<size_t>(slot_id) * blk_slot_el + static_cast<size_t>(fi) * blk_layer_el +
                  static_cast<size_t>(qsa_b0) * 128,
              d_qsa_blk_stash + static_cast<size_t>(fi) * kMaxQsaBlkStash * 128,
              static_cast<size_t>(qsa_nb) * 128 * sizeof(__half), cudaMemcpyDeviceToDevice, E.stream));
        }
      }
    }

    // 4. Stage 2: ONE Exact Top-8 Full-Expert Super-Block Verify (S_ver = n_draft + 1 <= 16!)
    const int32_t S_ver = n_draft + 1;
    E.moe_prune_max_k       = 0;     // FULL Top-8 experts!
    E.moe_prune_mass_thresh = 0.0f;  // ZERO pruning!
    E.moe_union_cap_per_req = 0;     // ZERO union cap!
    const bool want_ver_df2 = (df2_was_synced && E.df2.ensure_feat_cap(S_ver));
    E.df2.enabled = want_ver_df2;

    auto enqueue_sparse_verify = [&]() {
      const bool use_fused_greedy = (!is_sampled && StrataSpecDevLoop::lm_head_supports_fused_greedy(E));
      E.enqueue_cuda_forward_batch(S_ver, use_fused_greedy ? 5 : 4, true, false, true, S_ver);
      if (!use_fused_greedy) {
        const bool use_sp1 = (S_ver <= 64 && E.d_flm_val != nullptr && E.d_ver_p1_max_l != nullptr);
        const bool use_sp2 = (use_sp1 && is_sampled && Qwen38Engine::splitv_pass2_enabled() && E.has_splitv_p2_bufs());
        if (use_sp1) {
          k_spec_verify_pass1_splitv<<<dim3(kSpecSplitV, static_cast<unsigned>(S_ver)), 256, 0, E.stream>>>(
              E.d_logits, E.cfg.vocab, S_ver, S_ver, nullptr, nullptr,
              E.d_slot_spec_params, nullptr, 0, 0,
              E.d_flm_val, E.d_flm_idx, E.d_flm_ne_val, E.d_flm_ne_idx);
          k_spec_verify_pass1_reduce<<<static_cast<unsigned>(S_ver), 32, 0, E.stream>>>(
              E.d_flm_val, E.d_flm_idx, E.d_flm_ne_val, E.d_flm_ne_idx, S_ver,
              E.d_ver_p1_max_l, E.d_ver_p1_argmax, E.d_ver_p1_noeos,
              use_sp2 ? E.d_ver_p2_filt_cnt : nullptr);
          if (use_sp2) {
            k_spec_verify_pass2_splitv<<<dim3(kSpecSplitV, static_cast<unsigned>(S_ver)), 256, 0, E.stream>>>(
                E.d_logits, E.cfg.vocab, S_ver, S_ver, nullptr, nullptr,
                E.d_slot_spec_params, nullptr, 0, 0,
                E.d_ver_p1_max_l,
                E.d_ver_p2_part_z, E.d_ver_p2_filt_cnt, E.d_ver_p2_filt_l, E.d_ver_p2_filt_i);
          }
        }
        k_spec_verify_logits_batch<<<static_cast<unsigned>(S_ver), 256, 0, E.stream>>>(
            E.d_logits, E.cfg.vocab, S_ver, S_ver, nullptr, nullptr,
            E.d_slot_spec_params, E.d_ver_row_draft_tok,
            is_sampled ? E.d_ver_row_draft_q : nullptr,
            is_sampled ? E.d_ver_row_q_ids : nullptr,
            is_sampled ? E.d_ver_row_q_probs : nullptr,
            E.d_ver_accepted, E.d_ver_corr_tok,
            nullptr, nullptr, nullptr, E.d_ver_noeos_tok, nullptr, 0, 0,
            use_sp1 ? E.d_ver_p1_max_l : nullptr,
            use_sp1 ? E.d_ver_p1_argmax : nullptr,
            use_sp1 ? E.d_ver_p1_noeos : nullptr,
            use_sp2 ? E.d_ver_p2_part_z : nullptr,
            use_sp2 ? E.d_ver_p2_filt_cnt : nullptr,
            use_sp2 ? E.d_ver_p2_filt_l : nullptr,
            use_sp2 ? E.d_ver_p2_filt_i : nullptr);
      }
    };
    if ((!ver_exec[s_idx][S_ver] && !ver_cap_failed[s_idx][S_ver]) || ver_graph_df2[s_idx][S_ver] != want_ver_df2) {
      if (ver_exec[s_idx][S_ver])  { cudaGraphExecDestroy(ver_exec[s_idx][S_ver]); ver_exec[s_idx][S_ver] = nullptr; }
      if (ver_graph[s_idx][S_ver]) { cudaGraphDestroy(ver_graph[s_idx][S_ver]);    ver_graph[s_idx][S_ver] = nullptr; }
      ver_graph_df2[s_idx][S_ver] = want_ver_df2;
      ver_cap_failed[s_idx][S_ver] = !try_capture_and_instantiate_graph(
          E.stream, &ver_graph[s_idx][S_ver], &ver_exec[s_idx][S_ver], "sparse_self_spec_verify",
          enqueue_sparse_verify);
    }

    h_pin->pos = pos0;
    h_pin->step_toks[0] = cur_tok;
    for (int32_t j = 0; j < n_draft; ++j) {
      h_pin->step_toks[1 + j] = drafts[j];
      h_pin->ver_row_draft_tok[j] = drafts[j];
    }
    h_pin->ver_row_draft_tok[n_draft] = -1;
    h_pin->sp_tmp = sp;

    CUDA_CHECK(cudaMemcpyAsync(E.d_b_pos, &h_pin->pos, sizeof(int32_t), cudaMemcpyHostToDevice, E.stream));
    CUDA_CHECK(cudaMemcpyAsync(E.d_step_toks, h_pin->step_toks, static_cast<size_t>(S_ver) * sizeof(int32_t), cudaMemcpyHostToDevice, E.stream));
    CUDA_CHECK(cudaMemcpyAsync(E.d_ver_row_draft_tok, h_pin->ver_row_draft_tok, static_cast<size_t>(S_ver) * sizeof(int32_t), cudaMemcpyHostToDevice, E.stream));
    CUDA_CHECK(cudaMemcpyAsync(E.d_slot_spec_params, &h_pin->sp_tmp, sizeof(SlotSpecParams), cudaMemcpyHostToDevice, E.stream));
    if (E.cfg.ple_layer_id >= 0) {
      std::vector<int32_t> ver_hist(base_hist.end() - static_cast<ptrdiff_t>(keep_h), base_hist.end());
      E.lookup_ple_batch_hist(h_pin->step_toks, S_ver, ver_hist, E.h_ple_emb_pinned);
      CUDA_CHECK(cudaMemcpyAsync(E.d_ple_emb, E.h_ple_emb_pinned,
                                 static_cast<size_t>(S_ver) * ple_dim * sizeof(float), cudaMemcpyHostToDevice, E.stream));
    }

    if (ver_exec[s_idx][S_ver] != nullptr) {
      CUDA_CHECK(cudaGraphLaunch(ver_exec[s_idx][S_ver], E.stream));
    } else {
      enqueue_sparse_verify();
    }
    CUDA_CHECK(cudaMemcpyAsync(h_pin->ver_accepted, E.d_ver_accepted, static_cast<size_t>(S_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, E.stream));
    CUDA_CHECK(cudaMemcpyAsync(h_pin->ver_corr_tok, E.d_ver_corr_tok, static_cast<size_t>(S_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, E.stream));
    CUDA_CHECK(cudaMemcpyAsync(h_pin->ver_noeos_tok, E.d_ver_noeos_tok, static_cast<size_t>(S_ver) * sizeof(int32_t), cudaMemcpyDeviceToHost, E.stream));
    CUDA_CHECK(cudaStreamSynchronize(E.stream));

    // 5. Exact Greedy / Rejection Commit
    int32_t emitted[kMaxVerifyM]{};
    int32_t m_acc = 1;
    bool all_acc = true;
    for (int32_t j = 0; j < n_draft; ++j) {
      if (h_pin->ver_accepted[j] != 0) {
        emitted[j] = drafts[j];
      } else {
        emitted[j] = h_pin->ver_corr_tok[j];
        m_acc = j + 1;
        all_acc = false;
        break;
      }
    }
    if (all_acc) {
      emitted[n_draft] = h_pin->ver_corr_tok[n_draft];
      m_acc = n_draft + 1;
    }

    bool hit_eos = false;
    for (int32_t j = 0; j < m_acc; ++j) {
      const int32_t et = emitted[j];
      if (is_eos_host(et, eos_ids, n_eos)) {
        m_acc = j + 1;
        hit_eos = true;
        break;
      }
      if (stop_on_think_close && et == 248069) {
        m_acc = j + 1;
        break;
      }
    }
    int32_t eos_saves = 0;
    if (hit_eos && !ignore_eos && block_premature_eos && allow_premature_eos_guard) {
      const int32_t alt = h_pin->ver_noeos_tok[m_acc - 1];
      if (alt >= 0) {
        emitted[m_acc - 1] = alt;
        hit_eos = false;
        eos_saves = 1;
      }
    }
    if (m_acc > token_budget) m_acc = token_budget;

    // 6. Exact GDN / PLE / KV rollback for S_ver (handles both S<=8 deferred & S=9..16 ping-pong!)
    h_pin->m_acc = m_acc;
    CUDA_CHECK(cudaMemcpyAsync(E.d_b_m_acc, &h_pin->m_acc, sizeof(int32_t), cudaMemcpyHostToDevice, E.stream));
    const bool use_defer_sp = (E.gdn_defer_ready(1) && S_ver <= kGdnMaxPendS);
    E.cuda_rollback_batch_seqs(1, S_ver, false, 1, nullptr, nullptr, use_defer_sp);
    if (use_defer_sp) {
      E.cuda_commit_deferred_gdn(1, S_ver, false, 1);
    } else if (E.d_b_gdn_S_buf_idx && E.d_b_gdn_S_bak) {
      k_gdn_flip_accepted_buf_idx<<<1, 64, 0, E.stream>>>(
          E.d_b_gdn_S_buf_idx, E.d_b_slot_ids, E.d_b_m_acc, 1, S_ver, nullptr, nullptr);
    }

    // Keep DFlash2 slot KV in sync if DFlash2 was active on this slot
    if (df2_was_synced && E.df2.enabled) {
      int32_t src_i[kMaxVerifyM], sid_i[kMaxVerifyM], pos_i[kMaxVerifyM];
      for (int32_t j = 0; j < m_acc; ++j) {
        src_i[j] = j;
        sid_i[j] = slot_id;
        pos_i[j] = pos0 + j;
      }
      E.df2.run_inject_accepted_batch_ragged(
          E.cublas, m_acc, src_i, sid_i, pos_i, true,
          E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, E.stream,
          E.can_df2_preproj(S_ver, true, true, false));
      E.df2.slot_kv_len[static_cast<size_t>(slot_id)] = pos0 + m_acc;
      E.df2_dyn_ctx_append_emitted_batch(1, &slot_id, emitted, kMaxVerifyM, &m_acc);  // [W6-A]
    }
    E.sdl_hist_append_step_batch(1, &slot_id, &cur_tok, &pos0, emitted, kMaxVerifyM, &m_acc);  // [W7-A]
    CUDA_CHECK(cudaStreamSynchronize(E.stream));

    const auto t1 = std::chrono::steady_clock::now();
    memcpy(out_toks, emitted, static_cast<size_t>(m_acc) * sizeof(int32_t));
    auto& sh = E.slot_tok_hists[static_cast<size_t>(slot_id)];
    sh.push_back(cur_tok);
    for (int32_t j = 0; j < m_acc - 1; ++j) sh.push_back(emitted[j]);
    if (static_cast<size_t>(slot_id) < E.slot_suffix_caches.size()) {
      auto& sc = E.slot_suffix_caches[static_cast<size_t>(slot_id)];
      if (cur_tok >= 0 && static_cast<int32_t>(sc.cur_toks.size()) == pos0) sc.push_token(cur_tok);
      for (int32_t j = 0; j < m_acc - 1; ++j) sc.push_token(emitted[j]);
    }

    total_steps    += 1;
    total_drafted  += n_draft;
    total_accepted += (m_acc - 1);
    E.stats.spec_rounds          += 1;
    E.stats.spec_drafts_offered  += n_draft;
    E.stats.spec_drafts_accepted += (m_acc - 1);
    E.stats.spec_verify_ms       += std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (out_eos_guard_saves) *out_eos_guard_saves = eos_saves;
    return m_acc;
  }

  int32_t run_burst(
      int32_t slot_id, int32_t cur_tok, int32_t pos0,
      int32_t draft_k_override, int32_t max_rounds, int32_t token_budget,
      const SlotSpecParams& sp_in,
      const int32_t* eos_ids, int32_t n_eos,
      int32_t ignore_eos, int32_t block_premature_eos,
      int32_t* out_toks, int32_t* out_eos_guard_saves) {
    if (!eng || !stash_ready || !out_toks || max_rounds < 1 || token_budget < 1) return -1;
    const bool stop_on_think_close = ((sp_in.think_mask_flags & (4 | 16)) != 0);
    SlotSpecParams sp = sp_in;
    int32_t tot_gen = 0;
    int32_t tot_eos_saves = 0;
    int32_t tok = cur_tok;
    int32_t pos = pos0;
    for (int32_t r = 0; r < max_rounds && tot_gen < token_budget; ++r) {
      int32_t step_saves = 0;
      const int32_t m = run_step(
          slot_id, tok, pos, draft_k_override, token_budget - tot_gen, sp,
          eos_ids, n_eos, ignore_eos, block_premature_eos,
          out_toks + tot_gen, &step_saves, r == 0);
      if (m <= 0) {
        if (tot_gen > 0) break;
        return m;
      }
      tot_gen += m;
      tot_eos_saves += step_saves;
      tok = out_toks[tot_gen - 1];
      pos += m;
      if (sp.temp > 0.0f) sp.rng_seed = splitmix64(sp.rng_seed);
      if (!ignore_eos && is_eos_host(tok, eos_ids, n_eos)) break;
      if (stop_on_think_close && tok == 248069) break;
      if (pos + 4 >= eng->cfg.max_context) break;
    }
    if (out_eos_guard_saves) *out_eos_guard_saves = tot_eos_saves;
    return tot_gen;
  }
};

}  // namespace strata

#endif  // (__CUDACC__ || STRATA_HIP_AMD) && !STRATA_SPEC_DEVLOOP_STANDALONE
