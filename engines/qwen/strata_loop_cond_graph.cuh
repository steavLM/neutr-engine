#pragma once
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_loop_cond_graph.cuh — [GCPU Upgrade #1] CUDA 12.4+ Conditional
//                              IF/WHILE Graph Loop-Halting & Resident Dispatch
//
// Two zero-CPU-sync GPU control-flow primitives built on CUDA 12.4+ Conditional
// Graph Nodes (`cudaGraphNodeTypeConditional` / `cudaGraphCondTypeIf` /
// `cudaGraphCondTypeWhile`):
//
//   1. Zero-CPU-Sync Adaptive Velocity-Halting for Looped Transformers (T=1..8):
//        - `k_loop_cond_set_halt_if`: computes `max_m d_tok_vel[m]` on GPU and
//          calls `cudaGraphSetConditional(cond_handle, (max_vel >= halt_eps) ? 1u : 0u)`
//          so passes `p+1..T-1` are skipped purely on GPU with ZERO host sync,
//          ZERO `cudaMemcpyAsync`, and 100% CUDA-Graph capturability!
//        - Strictly matches `LoopPackRuntime::eval_pass_velocity_halt` semantics
//          (halts iff all `M` velocities are finite AND `max_m d_tok_vel[m] < halt_eps`).
//
//   2. Persistent GPU-Resident WHILE Loop for Multi-Step Decode / K-Way Branching:
//        - `k_strata_resident_while_seed` + `k_strata_resident_while_ctrl`:
//          drives multi-step decode or K-way speculative/search branches inside
//          one persistent CUDA Graph `WHILE` node, terminating immediately when:
//            (a) `step >= max_steps`,
//            (b) all slots finish (`active_mask == 0`), OR
//            (c) a host CPU thread (Grace-Blackwell C2C / mapped pinned memory)
//                or sibling GPU stream sets bits in `d_cancel_mask` (instant
//                GPU-side early cancellation of losing K-way branches!).
//
//   3. `StrataLoopCondGraphPool`:
//        - Encapsulates conditional handle creation, `IF` / `WHILE` node
//          construction, stream-to-graph capture, instantiation, launch, and
//          deterministic cleanup (`destroy()`).
//        - Supports CUDA 12.4–12.9 (`cudaGraphAddNode` 5-arg, `cudaStreamGetCaptureInfo_v2`)
//          AND CUDA 13.0+ (`cudaGraphAddNode` 6-arg with `edgeData`, updated capture APIs).
//        - Clean zero-overhead compile-safe stub/fallback on AMD HIP (`STRATA_HIP_AMD`),
//          CUDA < 12.4, and pure host C++ builds.
//
// Architectural Invariants:
//   - Self-contained header (compiles standalone OR inside `strata_qwen38_flash.cu`).
//   - [Wave 12 / W12-A rule] Conditional `IF`/`WHILE` bodies MUST NOT invoke cuBLAS
//     stream-ordered `cudaMallocAsync` (`cudaGraphNodeTypeMemAlloc` is rejected by
//     `cudaGraphInstantiateWithParams` with `result_out=3`); decode/verify (`M <= 32`)
//     already uses zero-alloc native BF16/NVFP4/Q8_1 kernels.
// =============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <utility>
#include <vector>

#include "strata_weitzman_halt_eps.h"

#include "strata_gpu_compat.cuh"

#ifdef STRATA_CUDA_ONLY
#include <cuda_runtime.h>
#endif

#if defined(STRATA_CUDA_ONLY) && !defined(STRATA_HIP_AMD) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
#define STRATA_HAS_LOOP_COND_GRAPH 1
#else
#define STRATA_HAS_LOOP_COND_GRAPH 0
#endif

namespace strata {

static constexpr int32_t  kLoopCondMinCudart           = 12040;
static constexpr int32_t  kLoopCondMaxT                = 8;
static constexpr int32_t  kLoopCondMaxExtraPasses      = kLoopCondMaxT - 1;  // 7
static constexpr uint32_t kLoopCondDefaultBlockThreads = 256u;

#if STRATA_HAS_LOOP_COND_GRAPH
using LoopCondHandle_t    = cudaGraphConditionalHandle;
using LoopCondStream_t    = cudaStream_t;
using LoopCondGraph_t     = cudaGraph_t;
using LoopCondGraphExec_t = cudaGraphExec_t;
using LoopCondGraphNode_t = cudaGraphNode_t;
using LoopCondError_t     = cudaError_t;

static constexpr LoopCondError_t kLoopCondOk          = cudaSuccess;
static constexpr LoopCondError_t kLoopCondUnsupported = cudaErrorNotSupported;
static constexpr LoopCondError_t kLoopCondInvalidArg  = cudaErrorInvalidValue;
static constexpr LoopCondError_t kLoopCondAllocFailed = cudaErrorMemoryAllocation;
#elif defined(STRATA_GPU)
// AMD ROCm/HIP (`STRATA_HIP_AMD`) or NVIDIA CUDA < 12.4:
// GPU runtime types exist, but CUDA 12.4+ conditional graph handles do not.
using LoopCondHandle_t    = unsigned long long;
using LoopCondStream_t    = cudaStream_t;
using LoopCondGraph_t     = cudaGraph_t;
using LoopCondGraphExec_t = cudaGraphExec_t;
using LoopCondGraphNode_t = cudaGraphNode_t;
using LoopCondError_t     = cudaError_t;

static constexpr LoopCondError_t kLoopCondOk          = cudaSuccess;
#ifdef STRATA_HIP_AMD
static constexpr LoopCondError_t kLoopCondUnsupported = hipErrorNotSupported;
static constexpr LoopCondError_t kLoopCondInvalidArg  = hipErrorInvalidValue;
static constexpr LoopCondError_t kLoopCondAllocFailed = hipErrorMemoryAllocation;
#else
static constexpr LoopCondError_t kLoopCondUnsupported = cudaErrorNotSupported;
static constexpr LoopCondError_t kLoopCondInvalidArg  = cudaErrorInvalidValue;
static constexpr LoopCondError_t kLoopCondAllocFailed = cudaErrorMemoryAllocation;
#endif
#else
// Pure CPU/host build fallback (e.g. macOS clang++ host verification):
using LoopCondHandle_t    = unsigned long long;
using LoopCondStream_t    = void*;
using LoopCondGraph_t     = void*;
using LoopCondGraphExec_t = void*;
using LoopCondGraphNode_t = void*;
using LoopCondError_t     = int32_t;

static constexpr LoopCondError_t kLoopCondOk          = 0;
static constexpr LoopCondError_t kLoopCondUnsupported = 801;  // mirrors cudaErrorNotSupported
static constexpr LoopCondError_t kLoopCondInvalidArg  = 1;    // mirrors cudaErrorInvalidValue
static constexpr LoopCondError_t kLoopCondAllocFailed = 2;    // mirrors cudaErrorMemoryAllocation
#endif

// Logical pool key categories for `StrataLoopCondGraphPool::make_key(...)`
enum LoopCondGraphKind : uint8_t {
  LOOP_COND_KIND_SINGLE_DECODE = 0,
  LOOP_COND_KIND_SINGLE_VERIFY = 1,
  LOOP_COND_KIND_BATCH_DECODE  = 2,
  LOOP_COND_KIND_BATCH_VERIFY  = 3,
  LOOP_COND_KIND_RESIDENT_DEC  = 4,
  LOOP_COND_KIND_RESIDENT_KWAY = 5,
};

// =============================================================================
// Compile-Time & Runtime Feature Probe Helper
// =============================================================================
struct CondGraphSupportInfo {
  static constexpr int32_t kMinCudartVersion = kLoopCondMinCudart;

  static constexpr bool compiled_with_cond_graphs() noexcept {
#if STRATA_HAS_LOOP_COND_GRAPH
    return true;
#else
    return false;
#endif
  }

  static constexpr int32_t min_cudart_version() noexcept {
    return kMinCudartVersion;
  }

  static constexpr bool supports_zero_sync_halt() noexcept {
    return compiled_with_cond_graphs();
  }

  static constexpr int32_t compiled_cudart_version() noexcept {
#if defined(CUDART_VERSION)
    return static_cast<int32_t>(CUDART_VERSION);
#else
    return 0;
#endif
  }

  static constexpr bool compiled_for_hip_amd() noexcept {
#if defined(STRATA_HIP_AMD)
    return true;
#else
    return false;
#endif
  }

  // Runtime availability check (respects `STRATA_NO_LOOP_COND_GRAPH=1` kill-switch
  // and verifies active CUDA runtime >= 12040).
  static inline bool runtime_enabled() {
    if (!compiled_with_cond_graphs()) return false;
    const char* ev = std::getenv("STRATA_NO_LOOP_COND_GRAPH");
    if (ev != nullptr && std::atoi(ev) != 0) return false;
#if STRATA_HAS_LOOP_COND_GRAPH
    int rt_ver = 0;
    if (cudaRuntimeGetVersion(&rt_ver) != cudaSuccess) return false;
    return rt_ver >= kMinCudartVersion;
#else
    return false;
#endif
  }
};

// =============================================================================
// Exact Host Reference Evaluators (bit-exact with GPU kernels; also used for
// CPU/fallback verification and unit tests).
// =============================================================================
namespace loop_cond_detail {

// [Lane 4 / Weitzman Pandora Box] Shared built-in certified default schedule (WZ-Hyb0.5-ExpDP, min_T=3).
static_assert(kLoopCondMaxT == kWeitzmanMaxT, "kLoopCondMaxT must match kWeitzmanMaxT");
using strata::kDefaultWeitzmanHaltEps;

// [Lane 4 / Weitzman Pandora Box] Default-ON env check (`NEUTR_WEITZMAN_HALT_EPS`, default=1; set 0/false/off/no to disable).
// Kept distinct from strata::weitzman_halt_eps_env_enabled() because this variant is noexcept and
// treats unrecognized strings (e.g. "00", "foo") as false rather than defaulting true.
static inline bool weitzman_halt_eps_env_enabled() noexcept {
  const char* ev = std::getenv("NEUTR_WEITZMAN_HALT_EPS");
  if (ev == nullptr || ev[0] == '\0') return true;
  if (ev[0] == '0' && ev[1] == '\0') return false;
  if ((ev[0] == 'f' || ev[0] == 'F') ||
      (ev[0] == 'n' || ev[0] == 'N') ||
      ((ev[0] == 'o' || ev[0] == 'O') && (ev[1] == 'f' || ev[1] == 'F'))) {
    return false;
  }
  return std::atoi(ev) != 0 || ev[0] == 't' || ev[0] == 'T' || ev[0] == 'y' || ev[0] == 'Y' ||
         ((ev[0] == 'o' || ev[0] == 'O') && (ev[1] == 'n' || ev[1] == 'N'));
}

// Resolve effective halt threshold for 0-based `pass_idx`.
// Pass-1 (`pass_idx == 0`) NEVER reads a per-pass threshold (strict Pass-1 invariance).
// When `h_halt_eps_by_pass == nullptr`, returns `scalar_halt_eps` bit-identically.
static inline float resolve_halt_eps_host(
    float        scalar_halt_eps,
    const float* h_halt_eps_by_pass,
    int32_t      pass_idx) noexcept {
  if (h_halt_eps_by_pass != nullptr && pass_idx >= 1 && pass_idx < kLoopCondMaxT) {
    return h_halt_eps_by_pass[pass_idx];
  }
  return scalar_halt_eps;
}

// Returns 1u iff subsequent passes MUST continue (not halted), 0u iff converged (halted).
// Writes `*halted_pass_out = (cond_val == 0u) ? pass_idx : -1` when non-null.
static inline uint32_t eval_halt_if_decision_host(
    const float* h_tok_vel,
    int32_t      M,
    float        halt_eps,
    int32_t*     halted_pass_out,
    int32_t      pass_idx,
    float*       out_max_vel = nullptr,
    const float* h_halt_eps_by_pass = nullptr) {
  const float eff_eps = resolve_halt_eps_host(halt_eps, h_halt_eps_by_pass, pass_idx);
  float max_vel = 0.0f;
  bool  any_bad = (h_tok_vel == nullptr || M <= 0 || !(eff_eps > 0.0f) || !std::isfinite(eff_eps));
  if (!any_bad) {
    for (int32_t m = 0; m < M; ++m) {
      const float v = h_tok_vel[m];
      if (!std::isfinite(v)) {
        any_bad = true;
      } else if (v > max_vel) {
        max_vel = v;
      }
    }
  }
  if (out_max_vel != nullptr) *out_max_vel = max_vel;
  const uint32_t cond_val = (any_bad || max_vel >= eff_eps) ? 1u : 0u;
  if (halted_pass_out != nullptr) {
    *halted_pass_out = (cond_val == 0u) ? pass_idx : -1;
  }
  return cond_val;
}

// Host equivalent of `k_strata_resident_while_seed`.
static inline uint32_t eval_resident_while_seed_host(
    const volatile int32_t* cancel_mask,
    const volatile int32_t* active_mask,
    int32_t*                step_counter,
    int32_t                 max_steps) {
  if (step_counter != nullptr) {
    *step_counter = 0;
  }
  const uint32_t active_bits = (active_mask != nullptr) ? static_cast<uint32_t>(*active_mask) : 1u;
  const uint32_t cancel_bits = (cancel_mask != nullptr) ? static_cast<uint32_t>(*cancel_mask) : 0u;
  const uint32_t live_bits   = active_bits & (~cancel_bits);
  return (max_steps > 0 && live_bits != 0u) ? 1u : 0u;
}

// Host equivalent of `k_strata_resident_while_ctrl`.
static inline uint32_t eval_resident_while_ctrl_host(
    const volatile int32_t* cancel_mask,
    const volatile int32_t* active_mask,
    int32_t*                step_counter,
    int32_t                 max_steps) {
  const uint32_t active_bits = (active_mask != nullptr) ? static_cast<uint32_t>(*active_mask) : 1u;
  const uint32_t cancel_bits = (cancel_mask != nullptr) ? static_cast<uint32_t>(*cancel_mask) : 0u;
  const uint32_t live_bits   = active_bits & (~cancel_bits);

  bool step_ok = false;
  if (step_counter != nullptr) {
    const int32_t next_step = (*step_counter) + 1;
    *step_counter = next_step;
    step_ok = (max_steps > 0) && (next_step < max_steps);
  }
  return (step_ok && live_bits != 0u) ? 1u : 0u;
}

}  // namespace loop_cond_detail

// =============================================================================
// CUDA 12.4+ Device Kernels & Version-Portable Conditional Graph API Wrappers
// =============================================================================
#if STRATA_HAS_LOOP_COND_GRAPH

namespace loop_cond_detail {

// System-scope acquire load so host CPU writes (pinned mapped host memory or
// Grace-Blackwell NVLink-C2C coherent RAM) and sibling GPU writes are immediately
// visible to the resident WHILE control kernel without stale L1/L2 lines.
__device__ __forceinline__ int32_t ld_acquire_sys_i32(const volatile int32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700) && \
    (defined(__LP64__) || defined(_WIN64) || defined(__x86_64__) || defined(__aarch64__))
  int32_t val = 0;
  asm volatile("ld.acquire.sys.global.b32 %0, [%1];"
               : "=r"(val)
               : "l"(reinterpret_cast<const void*>(const_cast<const int32_t*>(ptr)))
               : "memory");
  return val;
#else
  return *ptr;
#endif
}

static inline cudaError_t graph_add_node(
    cudaGraphNode_t*       out,
    cudaGraph_t            g,
    const cudaGraphNode_t* deps,
    size_t                 ndep,
    cudaGraphNodeParams*   np) {
#if CUDART_VERSION >= 13000
  return cudaGraphAddNode(out, g, deps, nullptr, ndep, np);
#else
  return cudaGraphAddNode(out, g, deps, ndep, np);
#endif
}

static inline cudaError_t stream_get_capture_info(
    cudaStream_t             stream,
    cudaStreamCaptureStatus* status,
    unsigned long long*      id,
    cudaGraph_t*             graph,
    const cudaGraphNode_t**  deps,
    size_t*                  num_deps) {
#if CUDART_VERSION >= 13000
  const cudaGraphEdgeData* edge_data = nullptr;
  return cudaStreamGetCaptureInfo(stream, status, id, graph, deps, &edge_data, num_deps);
#else
  return cudaStreamGetCaptureInfo_v2(stream, status, id, graph, deps, num_deps);
#endif
}

static inline cudaError_t stream_update_capture_deps(
    cudaStream_t     stream,
    cudaGraphNode_t* deps,
    size_t           num_deps,
    unsigned int     flags) {
#if CUDART_VERSION >= 13000
  return cudaStreamUpdateCaptureDependencies(stream, deps, nullptr, num_deps, flags);
#else
  return cudaStreamUpdateCaptureDependencies(stream, deps, num_deps, flags);
#endif
}

}  // namespace loop_cond_detail

// -----------------------------------------------------------------------------
// Kernel 1: Zero-CPU-Sync Velocity Early-Exit Gate (`cudaGraphCondTypeIf`)
//
// Computes `max_{0 <= m < M} d_tok_vel[m]` across a single CTA (1..256 threads)
// and sets `cond_handle = (max_vel >= halt_eps) ? 1u : 0u` (or `1u` on any
// non-finite velocity / disabled epsilon / invalid `M`, matching
// `LoopPackRuntime::eval_pass_velocity_halt` bit-for-bit).
//
// When halting (`cond_val == 0u`), writes `*d_halted_pass_out = pass_idx`;
// when continuing (`cond_val == 1u`), writes `*d_halted_pass_out = -1` so the
// telemetry slot is self-resetting across back-to-back CUDA Graph replays!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void k_loop_cond_set_halt_if(
    const float* __restrict__  d_tok_vel,
    int32_t                    M,
    float                      halt_eps,
    cudaGraphConditionalHandle cond_handle,
    int32_t* __restrict__      d_halted_pass_out,
    int32_t                    pass_idx,
    const float* __restrict__  d_halt_eps_by_pass = nullptr) {
  __shared__ float s_warp_max[8];
  __shared__ int   s_warp_bad[8];
  __shared__ float s_tail_max[32];
  __shared__ int   s_tail_bad[32];

  const int tid          = static_cast<int>(threadIdx.x);
  const int nthreads     = static_cast<int>(blockDim.x);
  const int lane         = tid & 31;
  const int wid          = tid >> 5;
  const int n_full_warps = nthreads >> 5;
  const int tail_lanes   = nthreads & 31;

  // [Lane 4 / Weitzman] Opt-in per-pass threshold lookup (0 extra kernels, 0 host sync, 0B spill).
  // Pass-1 (`pass_idx == 0`) NEVER indexes `d_halt_eps_by_pass`; null pointer is bit-identical to scalar `halt_eps`.
  const float eff_eps = (d_halt_eps_by_pass != nullptr &&
                         pass_idx >= 1 && pass_idx < kLoopCondMaxT)
      ? __ldg(d_halt_eps_by_pass + pass_idx)
      : halt_eps;

  float local_max = 0.0f;
  int   local_bad = 0;

  if (d_tok_vel == nullptr || M <= 0 || !(eff_eps > 0.0f) || !isfinite(eff_eps)) {
    local_bad = 1;
  } else {
    for (int32_t m = tid; m < M; m += nthreads) {
      const float v = __ldg(d_tok_vel + m);
      if (!isfinite(v)) {
        local_bad = 1;
      } else if (v > local_max) {
        local_max = v;
      }
    }
  }

  if (wid < n_full_warps) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float omax = __shfl_down_sync(0xFFFFFFFFu, local_max, offset);
      const int   obad = __shfl_down_sync(0xFFFFFFFFu, local_bad, offset);
      if (omax > local_max) local_max = omax;
      local_bad |= obad;
    }
    if (lane == 0 && wid < 8) {
      s_warp_max[wid] = local_max;
      s_warp_bad[wid] = local_bad;
    }
  } else if (lane < 32) {
    s_tail_max[lane] = local_max;
    s_tail_bad[lane] = local_bad;
  }
  __syncthreads();

  if (tid == 0) {
    float max_vel = 0.0f;
    int   any_bad = 0;
    const int nw = (n_full_warps < 8) ? n_full_warps : 8;
    for (int w = 0; w < nw; ++w) {
      if (s_warp_max[w] > max_vel) max_vel = s_warp_max[w];
      any_bad |= s_warp_bad[w];
    }
    for (int tl = 0; tl < tail_lanes; ++tl) {
      if (s_tail_max[tl] > max_vel) max_vel = s_tail_max[tl];
      any_bad |= s_tail_bad[tl];
    }
    const unsigned int cond_val = (any_bad != 0 || max_vel >= eff_eps) ? 1u : 0u;
    if (d_halted_pass_out != nullptr) {
      *d_halted_pass_out = (cond_val == 0u) ? pass_idx : -1;
    }
    if (cond_handle != 0) {
      cudaGraphSetConditional(cond_handle, cond_val);
    }
  }
}

// -----------------------------------------------------------------------------
// Kernel 2A: Resident WHILE Seed Kernel (runs once before `WHILE` node)
//
// Resets `*d_step_counter = 0` and checks pre-loop active/cancel masks and
// `max_steps > 0`, making the persistent `WHILE` graph 100% replayable with
// zero host `cudaMemsetAsync` between launches.
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(32)
void k_strata_resident_while_seed(
    const volatile int32_t*    d_cancel_mask,
    const volatile int32_t*    d_active_mask,
    int32_t* __restrict__      d_step_counter,
    int32_t                    max_steps,
    cudaGraphConditionalHandle while_handle) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    if (d_step_counter != nullptr) {
      *d_step_counter = 0;
      __threadfence_system();
    }
    const uint32_t active_bits = (d_active_mask != nullptr)
        ? static_cast<uint32_t>(loop_cond_detail::ld_acquire_sys_i32(d_active_mask))
        : 1u;
    const uint32_t cancel_bits = (d_cancel_mask != nullptr)
        ? static_cast<uint32_t>(loop_cond_detail::ld_acquire_sys_i32(d_cancel_mask))
        : 0u;
    const uint32_t live_bits = active_bits & (~cancel_bits);
    const unsigned int keep_going = (max_steps > 0 && live_bits != 0u) ? 1u : 0u;
    if (while_handle != 0) {
      cudaGraphSetConditional(while_handle, keep_going);
    }
  }
}

// -----------------------------------------------------------------------------
// Kernel 2B: Resident WHILE Control Kernel (runs at end of each `WHILE` step)
//
// Increments `*d_step_counter` and terminates the `WHILE` loop immediately when:
//   - `next_step >= max_steps` (or `max_steps <= 0` or `d_step_counter == nullptr`),
//   - all slots have finished (`active_bits == 0`), OR
//   - host CPU / sibling GPU stream sets bits in `d_cancel_mask` such that
//     `(active_bits & ~cancel_bits) == 0` (instant early cancellation of losing
//     K-way branches!).
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(32)
void k_strata_resident_while_ctrl(
    const volatile int32_t*    d_cancel_mask,
    const volatile int32_t*    d_active_mask,
    int32_t* __restrict__      d_step_counter,
    int32_t                    max_steps,
    cudaGraphConditionalHandle while_handle) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const uint32_t active_bits = (d_active_mask != nullptr)
        ? static_cast<uint32_t>(loop_cond_detail::ld_acquire_sys_i32(d_active_mask))
        : 1u;
    const uint32_t cancel_bits = (d_cancel_mask != nullptr)
        ? static_cast<uint32_t>(loop_cond_detail::ld_acquire_sys_i32(d_cancel_mask))
        : 0u;
    const uint32_t live_bits = active_bits & (~cancel_bits);

    bool step_ok = false;
    if (d_step_counter != nullptr) {
      const int32_t next_step = (*d_step_counter) + 1;
      *d_step_counter = next_step;
      __threadfence_system();
      step_ok = (max_steps > 0) && (next_step < max_steps);
    }

    const unsigned int keep_going = (step_ok && (live_bits != 0u)) ? 1u : 0u;
    if (while_handle != 0) {
      cudaGraphSetConditional(while_handle, keep_going);
    }
  }
}

#endif  // STRATA_HAS_LOOP_COND_GRAPH

// =============================================================================
// Zero-Copy Mapped Control Buffer for Resident WHILE & Early-Exit Telemetry
//
// Allocates pinned host-mapped memory (`cudaHostAllocMapped`) on CUDA 12.4+ so
// CPU host threads can write `cancel_mask` / inspect `step_counter` and
// `halted_pass` with zero `cudaMemcpyAsync`! Falls back cleanly to plain host
// storage on HIP / CUDA < 12.4 / pure CPU builds.
// =============================================================================
struct ResidentWhileCtrlBlock {
  volatile int32_t cancel_mask;
  volatile int32_t active_mask;
  int32_t          step_counter;
  int32_t          halted_pass;
};

struct ResidentWhileCtrlBuf {
  ResidentWhileCtrlBlock* h_blk = nullptr;
  ResidentWhileCtrlBlock* d_blk = nullptr;
  bool                    owns_cuda_host = false;

  ResidentWhileCtrlBuf() = default;
  ~ResidentWhileCtrlBuf() { destroy(); }

  ResidentWhileCtrlBuf(const ResidentWhileCtrlBuf&) = delete;
  ResidentWhileCtrlBuf& operator=(const ResidentWhileCtrlBuf&) = delete;

  ResidentWhileCtrlBuf(ResidentWhileCtrlBuf&& other) noexcept
      : h_blk(other.h_blk), d_blk(other.d_blk), owns_cuda_host(other.owns_cuda_host) {
    other.h_blk = nullptr;
    other.d_blk = nullptr;
    other.owns_cuda_host = false;
  }

  ResidentWhileCtrlBuf& operator=(ResidentWhileCtrlBuf&& other) noexcept {
    if (this != &other) {
      destroy();
      h_blk = other.h_blk;
      d_blk = other.d_blk;
      owns_cuda_host = other.owns_cuda_host;
      other.h_blk = nullptr;
      other.d_blk = nullptr;
      other.owns_cuda_host = false;
    }
    return *this;
  }

  LoopCondError_t init() {
    destroy();
#if STRATA_HAS_LOOP_COND_GRAPH
    void* hp = nullptr;
    cudaError_t ce = cudaHostAlloc(&hp, sizeof(ResidentWhileCtrlBlock), cudaHostAllocMapped);
    if (ce != cudaSuccess || hp == nullptr) return (ce != cudaSuccess) ? ce : kLoopCondAllocFailed;
    void* dp = nullptr;
    ce = cudaHostGetDevicePointer(&dp, hp, 0);
    if (ce != cudaSuccess || dp == nullptr) {
      cudaFreeHost(hp);
      return (ce != cudaSuccess) ? ce : kLoopCondAllocFailed;
    }
    h_blk = static_cast<ResidentWhileCtrlBlock*>(hp);
    d_blk = static_cast<ResidentWhileCtrlBlock*>(dp);
    owns_cuda_host = true;
    reset(1);
    return kLoopCondOk;
#else
    h_blk = new ResidentWhileCtrlBlock{0, 1, 0, -1};
    d_blk = h_blk;
    owns_cuda_host = false;
    return kLoopCondOk;
#endif
  }

  void destroy() {
    if (h_blk != nullptr) {
#if STRATA_HAS_LOOP_COND_GRAPH
      if (owns_cuda_host) {
        (void)cudaFreeHost(h_blk);
      } else {
        delete h_blk;
      }
#else
      delete h_blk;
#endif
    }
    h_blk = nullptr;
    d_blk = nullptr;
    owns_cuda_host = false;
  }

  inline bool ready() const noexcept { return h_blk != nullptr && d_blk != nullptr; }

  inline void reset(int32_t init_active_mask = 1) noexcept {
    if (h_blk == nullptr) return;
    h_blk->cancel_mask  = 0;
    h_blk->active_mask  = init_active_mask;
    h_blk->step_counter = 0;
    h_blk->halted_pass  = -1;
  }

  // Host-side instant cancellation of specific branch bit(s) (or all bits via -1).
  inline void cancel_bits(int32_t mask_bits) noexcept {
    if (h_blk == nullptr) return;
    const uint32_t prev = static_cast<uint32_t>(h_blk->cancel_mask);
    h_blk->cancel_mask = static_cast<int32_t>(prev | static_cast<uint32_t>(mask_bits));
  }

  inline void cancel_all() noexcept {
    if (h_blk == nullptr) return;
    h_blk->cancel_mask = -1;
  }

  inline void set_active_mask(int32_t mask_bits) noexcept {
    if (h_blk == nullptr) return;
    h_blk->active_mask = mask_bits;
  }

  inline int32_t current_step() const noexcept {
    return (h_blk != nullptr) ? h_blk->step_counter : 0;
  }

  inline int32_t last_halted_pass() const noexcept {
    return (h_blk != nullptr) ? h_blk->halted_pass : -1;
  }

  inline const volatile int32_t* device_cancel_mask() const noexcept {
    return (d_blk != nullptr) ? &d_blk->cancel_mask : nullptr;
  }

  inline const volatile int32_t* device_active_mask() const noexcept {
    return (d_blk != nullptr) ? &d_blk->active_mask : nullptr;
  }

  inline int32_t* device_step_counter() const noexcept {
    return (d_blk != nullptr) ? &d_blk->step_counter : nullptr;
  }

  inline int32_t* device_halted_pass() const noexcept {
    return (d_blk != nullptr) ? &d_blk->halted_pass : nullptr;
  }
};

// =============================================================================
// StrataLoopCondGraphPool — Pooled CUDA 12.4+ Conditional IF/WHILE Graph Manager
// =============================================================================
struct StrataLoopCondGraphPool {
  struct Slot {
    LoopCondGraph_t               graph        = nullptr;
    LoopCondGraphExec_t           exec         = nullptr;
    std::vector<LoopCondHandle_t> handles;
    bool                          instantiated = false;
    uint64_t                      launch_count = 0;
    int32_t                       max_passes   = 0;
    int32_t                       batch_or_m   = 0;
  };

  std::unordered_map<uint64_t, Slot> slots_;
  uint64_t                           total_launches_    = 0;
  int32_t                            last_inst_result_  = 0;

  StrataLoopCondGraphPool() = default;
  ~StrataLoopCondGraphPool() { destroy(); }

  StrataLoopCondGraphPool(const StrataLoopCondGraphPool&) = delete;
  StrataLoopCondGraphPool& operator=(const StrataLoopCondGraphPool&) = delete;

  StrataLoopCondGraphPool(StrataLoopCondGraphPool&& other) noexcept
      : slots_(std::move(other.slots_)),
        total_launches_(other.total_launches_),
        last_inst_result_(other.last_inst_result_) {
    other.slots_.clear();
    other.total_launches_ = 0;
    other.last_inst_result_ = 0;
  }

  StrataLoopCondGraphPool& operator=(StrataLoopCondGraphPool&& other) noexcept {
    if (this != &other) {
      destroy();
      slots_ = std::move(other.slots_);
      total_launches_ = other.total_launches_;
      last_inst_result_ = other.last_inst_result_;
      other.slots_.clear();
      other.total_launches_ = 0;
      other.last_inst_result_ = 0;
    }
    return *this;
  }

  // ---- Introspection & Key Packing ----

  static constexpr CondGraphSupportInfo support_info() noexcept {
    return CondGraphSupportInfo{};
  }

  static constexpr bool is_supported() noexcept {
    return CondGraphSupportInfo::compiled_with_cond_graphs();
  }

  static constexpr uint64_t make_key(
      uint8_t kind, int32_t T_or_steps, int32_t M_or_B, uint32_t flags = 0u) noexcept {
    return (static_cast<uint64_t>(kind) << 56) |
           (static_cast<uint64_t>(static_cast<uint32_t>(T_or_steps) & 0xFFu) << 48) |
           (static_cast<uint64_t>(static_cast<uint32_t>(M_or_B) & 0xFFFFu) << 32) |
           static_cast<uint64_t>(flags);
  }

  inline size_t size() const noexcept { return slots_.size(); }
  inline uint64_t total_launches() const noexcept { return total_launches_; }
  inline int32_t last_instantiate_result() const noexcept { return last_inst_result_; }

  inline bool has_slot(uint64_t key) const {
    return slots_.find(key) != slots_.end();
  }

  inline bool has_exec(uint64_t key) const {
    auto it = slots_.find(key);
    return (it != slots_.end() && it->second.instantiated && it->second.exec != nullptr);
  }

  inline uint64_t launch_count(uint64_t key) const {
    auto it = slots_.find(key);
    return (it != slots_.end()) ? it->second.launch_count : 0ULL;
  }

  inline size_t slot_handle_count(uint64_t key) const {
    auto it = slots_.find(key);
    return (it != slots_.end()) ? it->second.handles.size() : 0u;
  }

  // ---- Low-Level Conditional Graph Primitives ----

  // Creates a new empty root `cudaGraph_t` stored under `key` (replacing any prior slot).
  LoopCondError_t create_root_graph(
      uint64_t         key,
      LoopCondGraph_t* out_graph,
      int32_t          max_passes = 0,
      int32_t          batch_or_m = 0) {
    if (out_graph == nullptr) return kLoopCondInvalidArg;
    *out_graph = nullptr;
#if STRATA_HAS_LOOP_COND_GRAPH
    destroy_slot(key);
    cudaGraph_t g = nullptr;
    const cudaError_t ce = cudaGraphCreate(&g, 0);
    if (ce != cudaSuccess) return ce;
    Slot slot{};
    slot.graph      = g;
    slot.max_passes = max_passes;
    slot.batch_or_m = batch_or_m;
    slots_.emplace(key, std::move(slot));
    *out_graph = g;
    return kLoopCondOk;
#else
    (void)key; (void)max_passes; (void)batch_or_m;
    return kLoopCondUnsupported;
#endif
  }

  // Creates a `cudaGraphConditionalHandle` directly on `root_graph`.
  static LoopCondError_t create_conditional_handle_raw(
      LoopCondGraph_t   root_graph,
      LoopCondHandle_t* out_handle,
      unsigned int      default_launch_value = 0u,
      unsigned int      flags = 0u) {
    if (out_handle == nullptr) return kLoopCondInvalidArg;
    *out_handle = 0;
#if STRATA_HAS_LOOP_COND_GRAPH
    if (root_graph == nullptr) return kLoopCondInvalidArg;
    return cudaGraphConditionalHandleCreate(out_handle, root_graph, default_launch_value, flags);
#else
    (void)root_graph; (void)default_launch_value; (void)flags;
    return kLoopCondUnsupported;
#endif
  }

  // Creates a `cudaGraphConditionalHandle` on the root graph owned by pool slot `key`.
  LoopCondError_t create_conditional_handle(
      uint64_t          key,
      LoopCondHandle_t* out_handle,
      unsigned int      default_launch_value = 0u,
      unsigned int      flags = 0u) {
    if (out_handle == nullptr) return kLoopCondInvalidArg;
    *out_handle = 0;
#if STRATA_HAS_LOOP_COND_GRAPH
    auto it = slots_.find(key);
    if (it == slots_.end() || it->second.graph == nullptr) return kLoopCondInvalidArg;
    LoopCondHandle_t h = 0;
    const cudaError_t ce =
        cudaGraphConditionalHandleCreate(&h, it->second.graph, default_launch_value, flags);
    if (ce != cudaSuccess) return ce;
    it->second.handles.push_back(h);
    *out_handle = h;
    return kLoopCondOk;
#else
    (void)key; (void)default_launch_value; (void)flags;
    return kLoopCondUnsupported;
#endif
  }

  // Adds a `cudaGraphNodeTypeConditional` (`cudaGraphCondTypeIf`, `size=1`) node onto
  // `parent_graph` and returns its CUDA-owned body graph via `out_body_graph`.
  static LoopCondError_t add_if_node(
      LoopCondGraph_t            parent_graph,
      const LoopCondGraphNode_t* deps,
      size_t                     num_deps,
      LoopCondHandle_t           handle,
      LoopCondGraphNode_t*       out_node,
      LoopCondGraph_t*           out_body_graph) {
    if (out_node == nullptr || out_body_graph == nullptr) return kLoopCondInvalidArg;
    *out_node = nullptr;
    *out_body_graph = nullptr;
#if STRATA_HAS_LOOP_COND_GRAPH
    if (parent_graph == nullptr || handle == 0) return kLoopCondInvalidArg;
    cudaGraphNodeParams np{};
    np.type               = cudaGraphNodeTypeConditional;
    np.conditional.handle = handle;
    np.conditional.type   = cudaGraphCondTypeIf;
    np.conditional.size   = 1;
    cudaGraphNode_t n_if = nullptr;
    const cudaError_t ce = loop_cond_detail::graph_add_node(&n_if, parent_graph, deps, num_deps, &np);
    if (ce != cudaSuccess) return ce;
    *out_node = n_if;
    *out_body_graph = np.conditional.phGraph_out[0];
    return kLoopCondOk;
#else
    (void)parent_graph; (void)deps; (void)num_deps; (void)handle;
    return kLoopCondUnsupported;
#endif
  }

  // Adds a `cudaGraphNodeTypeConditional` (`cudaGraphCondTypeWhile`, `size=1`) node onto
  // `parent_graph` and returns its CUDA-owned loop body graph via `out_body_graph`.
  static LoopCondError_t add_while_node(
      LoopCondGraph_t            parent_graph,
      const LoopCondGraphNode_t* deps,
      size_t                     num_deps,
      LoopCondHandle_t           handle,
      LoopCondGraphNode_t*       out_node,
      LoopCondGraph_t*           out_body_graph) {
    if (out_node == nullptr || out_body_graph == nullptr) return kLoopCondInvalidArg;
    *out_node = nullptr;
    *out_body_graph = nullptr;
#if STRATA_HAS_LOOP_COND_GRAPH
    if (parent_graph == nullptr || handle == 0) return kLoopCondInvalidArg;
    cudaGraphNodeParams np{};
    np.type               = cudaGraphNodeTypeConditional;
    np.conditional.handle = handle;
    np.conditional.type   = cudaGraphCondTypeWhile;
    np.conditional.size   = 1;
    cudaGraphNode_t n_while = nullptr;
    const cudaError_t ce = loop_cond_detail::graph_add_node(&n_while, parent_graph, deps, num_deps, &np);
    if (ce != cudaSuccess) return ce;
    *out_node = n_while;
    *out_body_graph = np.conditional.phGraph_out[0];
    return kLoopCondOk;
#else
    (void)parent_graph; (void)deps; (void)num_deps; (void)handle;
    return kLoopCondUnsupported;
#endif
  }

  // Adds an explicit kernel node for `k_loop_cond_set_halt_if` onto `target_graph`.
  static LoopCondError_t add_halt_if_kernel_node(
      LoopCondGraph_t            target_graph,
      const LoopCondGraphNode_t* deps,
      size_t                     num_deps,
      const float*               d_tok_vel,
      int32_t                    M,
      float                      halt_eps,
      LoopCondHandle_t           cond_handle,
      int32_t*                   d_halted_pass_out,
      int32_t                    pass_idx,
      LoopCondGraphNode_t*       out_node,
      uint32_t                   block_threads = kLoopCondDefaultBlockThreads,
      const float*               d_halt_eps_by_pass = nullptr) {
    if (out_node == nullptr) return kLoopCondInvalidArg;
    *out_node = nullptr;
#if STRATA_HAS_LOOP_COND_GRAPH
    if (target_graph == nullptr || cond_handle == 0) return kLoopCondInvalidArg;
    const uint32_t blk = std::max<uint32_t>(1u, std::min<uint32_t>(block_threads, 256u));
    const float*               a_vel     = d_tok_vel;
    int32_t                    a_m       = M;
    float                      a_eps     = halt_eps;
    cudaGraphConditionalHandle a_h       = cond_handle;
    int32_t*                   a_halt    = d_halted_pass_out;
    int32_t                    a_pass    = pass_idx;
    const float*               a_eps_tbl = d_halt_eps_by_pass;
    void* kargs[] = {&a_vel, &a_m, &a_eps, &a_h, &a_halt, &a_pass, &a_eps_tbl};
    cudaKernelNodeParams kp{};
    kp.func           = reinterpret_cast<void*>(k_loop_cond_set_halt_if);
    kp.gridDim        = dim3(1u, 1u, 1u);
    kp.blockDim       = dim3(blk, 1u, 1u);
    kp.sharedMemBytes = 0;
    kp.kernelParams   = kargs;
    kp.extra          = nullptr;
    return cudaGraphAddKernelNode(out_node, target_graph, deps, num_deps, &kp);
#else
    (void)target_graph; (void)deps; (void)num_deps; (void)d_tok_vel;
    (void)M; (void)halt_eps; (void)cond_handle; (void)d_halted_pass_out;
    (void)pass_idx; (void)block_threads; (void)d_halt_eps_by_pass;
    return kLoopCondUnsupported;
#endif
  }

  // Adds an explicit kernel node for `k_strata_resident_while_seed` onto `target_graph`.
  static LoopCondError_t add_resident_while_seed_node(
      LoopCondGraph_t            target_graph,
      const LoopCondGraphNode_t* deps,
      size_t                     num_deps,
      const volatile int32_t*    d_cancel_mask,
      const volatile int32_t*    d_active_mask,
      int32_t*                   d_step_counter,
      int32_t                    max_steps,
      LoopCondHandle_t           while_handle,
      LoopCondGraphNode_t*       out_node) {
    if (out_node == nullptr) return kLoopCondInvalidArg;
    *out_node = nullptr;
#if STRATA_HAS_LOOP_COND_GRAPH
    if (target_graph == nullptr || while_handle == 0) return kLoopCondInvalidArg;
    const volatile int32_t*    a_cancel = d_cancel_mask;
    const volatile int32_t*    a_active = d_active_mask;
    int32_t*                   a_step   = d_step_counter;
    int32_t                    a_max    = max_steps;
    cudaGraphConditionalHandle a_h      = while_handle;
    void* kargs[] = {&a_cancel, &a_active, &a_step, &a_max, &a_h};
    cudaKernelNodeParams kp{};
    kp.func           = reinterpret_cast<void*>(k_strata_resident_while_seed);
    kp.gridDim        = dim3(1u, 1u, 1u);
    kp.blockDim       = dim3(32u, 1u, 1u);
    kp.sharedMemBytes = 0;
    kp.kernelParams   = kargs;
    kp.extra          = nullptr;
    return cudaGraphAddKernelNode(out_node, target_graph, deps, num_deps, &kp);
#else
    (void)target_graph; (void)deps; (void)num_deps; (void)d_cancel_mask;
    (void)d_active_mask; (void)d_step_counter; (void)max_steps; (void)while_handle;
    return kLoopCondUnsupported;
#endif
  }

  // Adds an explicit kernel node for `k_strata_resident_while_ctrl` onto `target_graph`.
  static LoopCondError_t add_resident_while_ctrl_node(
      LoopCondGraph_t            target_graph,
      const LoopCondGraphNode_t* deps,
      size_t                     num_deps,
      const volatile int32_t*    d_cancel_mask,
      const volatile int32_t*    d_active_mask,
      int32_t*                   d_step_counter,
      int32_t                    max_steps,
      LoopCondHandle_t           while_handle,
      LoopCondGraphNode_t*       out_node) {
    if (out_node == nullptr) return kLoopCondInvalidArg;
    *out_node = nullptr;
#if STRATA_HAS_LOOP_COND_GRAPH
    if (target_graph == nullptr || while_handle == 0) return kLoopCondInvalidArg;
    const volatile int32_t*    a_cancel = d_cancel_mask;
    const volatile int32_t*    a_active = d_active_mask;
    int32_t*                   a_step   = d_step_counter;
    int32_t                    a_max    = max_steps;
    cudaGraphConditionalHandle a_h      = while_handle;
    void* kargs[] = {&a_cancel, &a_active, &a_step, &a_max, &a_h};
    cudaKernelNodeParams kp{};
    kp.func           = reinterpret_cast<void*>(k_strata_resident_while_ctrl);
    kp.gridDim        = dim3(1u, 1u, 1u);
    kp.blockDim       = dim3(32u, 1u, 1u);
    kp.sharedMemBytes = 0;
    kp.kernelParams   = kargs;
    kp.extra          = nullptr;
    return cudaGraphAddKernelNode(out_node, target_graph, deps, num_deps, &kp);
#else
    (void)target_graph; (void)deps; (void)num_deps; (void)d_cancel_mask;
    (void)d_active_mask; (void)d_step_counter; (void)max_steps; (void)while_handle;
    return kLoopCondUnsupported;
#endif
  }

  // Captures `body_fn(stream)` directly into `target_graph` (e.g., an `IF` or `WHILE` body graph).
  template <typename BodyFn>
  static LoopCondError_t capture_into_graph(
      LoopCondStream_t           stream,
      LoopCondGraph_t            target_graph,
      BodyFn&&                   body_fn,
      const LoopCondGraphNode_t* deps = nullptr,
      size_t                     num_deps = 0) {
#if STRATA_HAS_LOOP_COND_GRAPH
    if (target_graph == nullptr) return kLoopCondInvalidArg;
    cudaError_t ce = cudaStreamBeginCaptureToGraph(
        stream, target_graph, deps, nullptr, num_deps, cudaStreamCaptureModeRelaxed);
    if (ce != cudaSuccess) return ce;
    body_fn(stream);
    cudaGraph_t captured = nullptr;
    ce = cudaStreamEndCapture(stream, &captured);
    return ce;
#else
    (void)stream; (void)target_graph; (void)body_fn; (void)deps; (void)num_deps;
    return kLoopCondUnsupported;
#endif
  }

  // Injects a `cudaGraphCondTypeIf(cond_handle)` node directly into an ALREADY-CAPTURING
  // `main_stream` and captures `body_fn(cap_stream)` into its body graph (zero child-graph wrapper).
  template <typename BodyFn>
  static LoopCondError_t inject_if_into_capturing_stream(
      LoopCondStream_t     main_stream,
      LoopCondStream_t     cap_stream,
      LoopCondHandle_t     cond_handle,
      BodyFn&&             body_fn,
      LoopCondGraphNode_t* out_if_node = nullptr) {
    if (out_if_node != nullptr) *out_if_node = nullptr;
#if STRATA_HAS_LOOP_COND_GRAPH
    if (cond_handle == 0 || cap_stream == nullptr) return kLoopCondInvalidArg;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    unsigned long long cid = 0;
    cudaGraph_t cg = nullptr;
    const cudaGraphNode_t* deps = nullptr;
    size_t nd = 0;
    cudaError_t ce = loop_cond_detail::stream_get_capture_info(main_stream, &st, &cid, &cg, &deps, &nd);
    if (ce != cudaSuccess || st != cudaStreamCaptureStatusActive || cg == nullptr) {
      return (ce != cudaSuccess) ? ce : cudaErrorStreamCaptureInvalidated;
    }
    cudaGraphNode_t n_if = nullptr;
    cudaGraph_t if_body = nullptr;
    ce = add_if_node(cg, deps, nd, cond_handle, &n_if, &if_body);
    if (ce != cudaSuccess) return ce;
    ce = capture_into_graph(cap_stream, if_body, std::forward<BodyFn>(body_fn));
    if (ce != cudaSuccess) return ce;
    ce = loop_cond_detail::stream_update_capture_deps(
        main_stream, &n_if, 1, cudaStreamSetCaptureDependencies);
    if (ce != cudaSuccess) return ce;
    if (out_if_node != nullptr) *out_if_node = n_if;
    return kLoopCondOk;
#else
    (void)main_stream; (void)cap_stream; (void)cond_handle; (void)body_fn;
    return kLoopCondUnsupported;
#endif
  }

  // ---- High-Level Builder #1: T=1..8 Zero-CPU-Sync Velocity-Halting Cascade ----
  //
  // Captures a single CUDA Graph for `T` passes (1 <= T <= 8) with nested
  // `cudaGraphCondTypeIf` early-exit gates after passes `p = first_halt_check_pass .. T-2`:
  //
  //   Root graph `g`:
  //     [prelude_and_initial_fn(stream)]     // Prelude + Core passes 0..p0 + k_loop_residual_velocity
  //     -> [k_loop_cond_set_halt_if(h[0])]   // sets h[0] = (max_vel >= halt_eps)
  //     -> [IF(h[0])]                        // body_g[0]: pass p0+1 -> vel -> gate(h[1]) -> IF(h[1]) ...
  //     -> [coda_and_head_fn(stream)]        // LoopCD + Coda layers + LM head (always runs!)
  //
  // Uses deferred single-stream capture (only `stream` is required; zero child-graph wrappers).
  template <typename PreludeInitFn, typename ExtraPassFn, typename CodaHeadFn>
  LoopCondError_t capture_loop_halt_cascade(
      uint64_t         key,
      LoopCondStream_t stream,
      int32_t          T,
      int32_t          first_halt_check_pass,
      const float*     d_tok_vel,
      int32_t          M,
      float            halt_eps,
      int32_t*         d_halted_pass_out,
      PreludeInitFn&&  prelude_and_initial_fn,
      ExtraPassFn&&    extra_pass_fn,
      CodaHeadFn&&     coda_and_head_fn,
      bool             release_template_graph = true,
      const float*     d_halt_eps_by_pass = nullptr) {
    if (T < 1 || T > kLoopCondMaxT || M <= 0 || first_halt_check_pass < 0) {
      return kLoopCondInvalidArg;
    }
#if STRATA_HAS_LOOP_COND_GRAPH
    const int32_t n_gates = (T > first_halt_check_pass + 1) ? (T - 1 - first_halt_check_pass) : 0;
    if (n_gates > kLoopCondMaxExtraPasses) return kLoopCondInvalidArg;

    cudaGraph_t root_g = nullptr;
    cudaError_t ce = create_root_graph(key, &root_g, T, M);
    if (ce != cudaSuccess) return ce;

    std::array<cudaGraphConditionalHandle, kLoopCondMaxExtraPasses> handles{};
    std::array<cudaGraph_t, kLoopCondMaxExtraPasses>                body_graphs{};
    for (int32_t gi = 0; gi < n_gates; ++gi) {
      ce = create_conditional_handle(key, &handles[static_cast<size_t>(gi)], 0u, 0u);
      if (ce != cudaSuccess) {
        destroy_slot(key);
        return ce;
      }
    }

    const uint32_t gate_blk = (M <= 32) ? 32u : ((M <= 128) ? 128u : 256u);

    auto abort_active_capture = [&](cudaError_t err) -> cudaError_t {
      cudaGraph_t tmp = nullptr;
      (void)cudaStreamEndCapture(stream, &tmp);
      if (tmp != nullptr && tmp != root_g) {
        bool is_owned_body = false;
        for (int32_t j = 0; j < n_gates; ++j) {
          if (tmp == body_graphs[static_cast<size_t>(j)]) {
            is_owned_body = true;
            break;
          }
        }
        if (!is_owned_body) (void)cudaGraphDestroy(tmp);
      }
      destroy_slot(key);
      return err;
    };

    ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
      destroy_slot(key);
      return ce;
    }

    // Stage 1: Capture Root Graph (Prelude + initial passes -> IF(h[0]) -> LoopCD + Coda + Head)
    ce = cudaStreamBeginCaptureToGraph(stream, root_g, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed);
    if (ce != cudaSuccess) {
      destroy_slot(key);
      return ce;
    }

    prelude_and_initial_fn(stream);

    if (n_gates > 0) {
      k_loop_cond_set_halt_if<<<1u, gate_blk, 0, stream>>>(
          d_tok_vel, M, halt_eps, handles[0], d_halted_pass_out, first_halt_check_pass,
          d_halt_eps_by_pass);

      cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
      unsigned long long cid = 0;
      cudaGraph_t cg = nullptr;
      const cudaGraphNode_t* deps = nullptr;
      size_t nd = 0;
      ce = loop_cond_detail::stream_get_capture_info(stream, &st, &cid, &cg, &deps, &nd);
      if (ce != cudaSuccess || st != cudaStreamCaptureStatusActive || cg == nullptr) {
        return abort_active_capture((ce != cudaSuccess) ? ce : cudaErrorStreamCaptureInvalidated);
      }
      cudaGraphNode_t n_if0 = nullptr;
      ce = add_if_node(cg, deps, nd, handles[0], &n_if0, &body_graphs[0]);
      if (ce != cudaSuccess) return abort_active_capture(ce);
      ce = loop_cond_detail::stream_update_capture_deps(
          stream, &n_if0, 1, cudaStreamSetCaptureDependencies);
      if (ce != cudaSuccess) return abort_active_capture(ce);
    }

    coda_and_head_fn(stream);

    cudaGraph_t cap_root = nullptr;
    ce = cudaStreamEndCapture(stream, &cap_root);
    if (ce != cudaSuccess) {
      destroy_slot(key);
      return ce;
    }

    // Stage 2: Populate nested IF body graphs sequentially on the same stream
    for (int32_t gi = 0; gi < n_gates; ++gi) {
      const int32_t pass_idx      = first_halt_check_pass + 1 + gi;
      const bool    has_next_gate = (gi + 1 < n_gates);
      cudaGraph_t   cur_body      = body_graphs[static_cast<size_t>(gi)];
      if (cur_body == nullptr) {
        destroy_slot(key);
        return cudaErrorUnknown;
      }

      ce = cudaStreamBeginCaptureToGraph(
          stream, cur_body, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed);
      if (ce != cudaSuccess) {
        destroy_slot(key);
        return ce;
      }

      extra_pass_fn(stream, pass_idx, has_next_gate);

      if (has_next_gate) {
        const size_t next_gi = static_cast<size_t>(gi + 1);
        k_loop_cond_set_halt_if<<<1u, gate_blk, 0, stream>>>(
            d_tok_vel, M, halt_eps, handles[next_gi], d_halted_pass_out, pass_idx,
            d_halt_eps_by_pass);

        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        unsigned long long cid = 0;
        cudaGraph_t cg = nullptr;
        const cudaGraphNode_t* deps = nullptr;
        size_t nd = 0;
        ce = loop_cond_detail::stream_get_capture_info(stream, &st, &cid, &cg, &deps, &nd);
        if (ce != cudaSuccess || st != cudaStreamCaptureStatusActive || cg == nullptr) {
          return abort_active_capture((ce != cudaSuccess) ? ce : cudaErrorStreamCaptureInvalidated);
        }
        cudaGraphNode_t n_if_next = nullptr;
        ce = add_if_node(cg, deps, nd, handles[next_gi], &n_if_next, &body_graphs[next_gi]);
        if (ce != cudaSuccess) return abort_active_capture(ce);
        ce = loop_cond_detail::stream_update_capture_deps(
            stream, &n_if_next, 1, cudaStreamSetCaptureDependencies);
        if (ce != cudaSuccess) return abort_active_capture(ce);
      }

      cudaGraph_t cap_body = nullptr;
      ce = cudaStreamEndCapture(stream, &cap_body);
      if (ce != cudaSuccess) {
        destroy_slot(key);
        return ce;
      }
    }

    // Stage 3: Instantiate (and optionally free template graph to save ~24% host RAM)
    ce = instantiate(key, release_template_graph);
    if (ce != cudaSuccess) {
      destroy_slot(key);
      return ce;
    }
    return kLoopCondOk;
#else
    (void)key; (void)stream; (void)d_tok_vel; (void)halt_eps; (void)d_halted_pass_out;
    (void)prelude_and_initial_fn; (void)extra_pass_fn; (void)coda_and_head_fn;
    (void)release_template_graph; (void)d_halt_eps_by_pass;
    return kLoopCondUnsupported;
#endif
  }

  // ---- High-Level Builder #2: Persistent GPU-Resident WHILE Graph ----
  //
  // Captures:
  //   [k_strata_resident_while_seed]
  //     -> [WHILE(while_handle) { step_body_fn(stream); k_strata_resident_while_ctrl }]
  //
  // Supports instant GPU-side early cancellation of losing K-way branches via
  // `d_cancel_mask` (device memory, pinned mapped host memory, or Grace C2C RAM).
  template <typename StepBodyFn>
  LoopCondError_t capture_resident_while(
      uint64_t                key,
      LoopCondStream_t        stream,
      const volatile int32_t* d_cancel_mask,
      const volatile int32_t* d_active_mask,
      int32_t*                d_step_counter,
      int32_t                 max_steps,
      StepBodyFn&&            step_body_fn,
      bool                    release_template_graph = true,
      int32_t                 batch_or_m = 1) {
    if (max_steps < 0 || d_step_counter == nullptr) return kLoopCondInvalidArg;
#if STRATA_HAS_LOOP_COND_GRAPH
    cudaGraph_t root_g = nullptr;
    cudaError_t ce = create_root_graph(key, &root_g, max_steps, batch_or_m);
    if (ce != cudaSuccess) return ce;

    cudaGraphConditionalHandle h_while = 0;
    ce = create_conditional_handle(key, &h_while, 0u, 0u);
    if (ce != cudaSuccess) {
      destroy_slot(key);
      return ce;
    }

    cudaGraphNode_t n_seed = nullptr;
    ce = add_resident_while_seed_node(
        root_g, nullptr, 0, d_cancel_mask, d_active_mask, d_step_counter, max_steps, h_while, &n_seed);
    if (ce != cudaSuccess) {
      destroy_slot(key);
      return ce;
    }

    cudaGraphNode_t n_while = nullptr;
    cudaGraph_t     body_g  = nullptr;
    ce = add_while_node(root_g, &n_seed, 1, h_while, &n_while, &body_g);
    if (ce != cudaSuccess) {
      destroy_slot(key);
      return ce;
    }

    ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
      destroy_slot(key);
      return ce;
    }

    ce = capture_into_graph(stream, body_g, [&](cudaStream_t cap_st) {
      step_body_fn(cap_st);
      k_strata_resident_while_ctrl<<<1u, 32u, 0, cap_st>>>(
          d_cancel_mask, d_active_mask, d_step_counter, max_steps, h_while);
    });
    if (ce != cudaSuccess) {
      destroy_slot(key);
      return ce;
    }

    ce = instantiate(key, release_template_graph);
    if (ce != cudaSuccess) {
      destroy_slot(key);
      return ce;
    }
    return kLoopCondOk;
#else
    (void)key; (void)stream; (void)d_cancel_mask; (void)d_active_mask;
    (void)step_body_fn; (void)release_template_graph; (void)batch_or_m;
    return kLoopCondUnsupported;
#endif
  }

  // ---- Instantiate, Launch, and Deterministic Cleanup ----

  LoopCondError_t instantiate(uint64_t key, bool release_template_graph = true) {
#if STRATA_HAS_LOOP_COND_GRAPH
    auto it = slots_.find(key);
    if (it == slots_.end() || it->second.graph == nullptr) return kLoopCondInvalidArg;
    Slot& slot = it->second;
    if (slot.exec != nullptr) {
      (void)cudaGraphExecDestroy(slot.exec);
      slot.exec = nullptr;
      slot.instantiated = false;
    }
    cudaGraphExec_t ex = nullptr;
    cudaGraphInstantiateParams ip{};
    const cudaError_t ce = cudaGraphInstantiateWithParams(&ex, slot.graph, &ip);
    last_inst_result_ = static_cast<int32_t>(ip.result_out);
    if (ce != cudaSuccess) {
      if (ex != nullptr) (void)cudaGraphExecDestroy(ex);
      return ce;
    }
    slot.exec = ex;
    slot.instantiated = true;
    if (release_template_graph && slot.graph != nullptr) {
      (void)cudaGraphDestroy(slot.graph);
      slot.graph = nullptr;
    }
    return kLoopCondOk;
#else
    (void)key; (void)release_template_graph;
    return kLoopCondUnsupported;
#endif
  }

  LoopCondError_t launch(uint64_t key, LoopCondStream_t stream) {
#if STRATA_HAS_LOOP_COND_GRAPH
    auto it = slots_.find(key);
    if (it == slots_.end() || !it->second.instantiated || it->second.exec == nullptr) {
      return kLoopCondInvalidArg;
    }
    const cudaError_t ce = cudaGraphLaunch(it->second.exec, stream);
    if (ce == cudaSuccess) {
      it->second.launch_count += 1ULL;
      total_launches_ += 1ULL;
    }
    return ce;
#else
    (void)key; (void)stream;
    return kLoopCondUnsupported;
#endif
  }

  void destroy_slot(uint64_t key) {
    auto it = slots_.find(key);
    if (it == slots_.end()) return;
#if STRATA_HAS_LOOP_COND_GRAPH
    if (it->second.exec != nullptr) {
      (void)cudaGraphExecDestroy(it->second.exec);
      it->second.exec = nullptr;
    }
    if (it->second.graph != nullptr) {
      (void)cudaGraphDestroy(it->second.graph);
      it->second.graph = nullptr;
    }
#endif
    slots_.erase(it);
  }

  // Deterministically destroys every instantiated executable graph and template graph
  // in ascending key order (safe to call multiple times; never syncs while capturing).
  void destroy(LoopCondStream_t sync_stream = nullptr) {
#if STRATA_HAS_LOOP_COND_GRAPH
    if (sync_stream != nullptr && !slots_.empty()) {
      cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(sync_stream, &cap_st) == cudaSuccess &&
          cap_st == cudaStreamCaptureStatusNone) {
        (void)cudaStreamSynchronize(sync_stream);
      }
    }
    if (!slots_.empty()) {
      std::vector<uint64_t> keys;
      keys.reserve(slots_.size());
      for (const auto& kv : slots_) keys.push_back(kv.first);
      std::sort(keys.begin(), keys.end());
      for (uint64_t k : keys) {
        auto it = slots_.find(k);
        if (it != slots_.end()) {
          if (it->second.exec != nullptr) {
            (void)cudaGraphExecDestroy(it->second.exec);
            it->second.exec = nullptr;
          }
          if (it->second.graph != nullptr) {
            (void)cudaGraphDestroy(it->second.graph);
            it->second.graph = nullptr;
          }
        }
      }
    }
#else
    (void)sync_stream;
#endif
    slots_.clear();
    total_launches_   = 0;
    last_inst_result_ = 0;
  }
};

}  // namespace strata
