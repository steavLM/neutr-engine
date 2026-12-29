// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// cuda_cond_graph_compat.cuh — CUDA 12.4+/13.0/13.5 Parameterized & Conditional
// Graph Capture Shims
// =============================================================================
// Unified header-only compatibility wrappers for CUDA 12.4+ / 13.0+ / 13.5+
// graph capture, conditional-node (IF/WHILE/SWITCH), dynamic executable-graph
// node enable/disable, in-place kernel-param updates, and batched 1D memcpy
// graph nodes.
//
// Zero engine-specific includes; pure host-safe and HIP-safe (defines
// STRATA_HAS_CUDA_COND_GRAPH=0, STRATA_HAS_CUDA_PARAM_GRAPH=0,
// STRATA_HAS_CUDA_135_GRAPH_APIS=0, and CondHandle_t=uint64_t when CUDA graph
// APIs are unavailable).
// =============================================================================
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "strata_arch_macros.h"

#if defined(__CUDACC__) && !STRATA_IS_HIP_AMD_ENABLED
#  include <cuda_runtime.h>
#endif

#if defined(__CUDACC__) && !STRATA_IS_HIP_AMD_ENABLED && \
    defined(CUDART_VERSION) && (CUDART_VERSION >= 11060)
#  define STRATA_HAS_CUDA_PARAM_GRAPH 1
#else
#  define STRATA_HAS_CUDA_PARAM_GRAPH 0
#endif

#if defined(__CUDACC__) && !STRATA_IS_HIP_AMD_ENABLED && \
    defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
#  define STRATA_HAS_CUDA_COND_GRAPH 1
#  include <utility>
#else
#  define STRATA_HAS_CUDA_COND_GRAPH 0
#endif

#if STRATA_HAS_CUDA_COND_GRAPH && defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
#  define STRATA_HAS_CUDA_SWITCH_GRAPH 1
#else
#  define STRATA_HAS_CUDA_SWITCH_GRAPH 0
#endif

#if defined(__CUDACC__) && !STRATA_IS_HIP_AMD_ENABLED && \
    defined(CUDART_VERSION) && (CUDART_VERSION >= 13050)
#  define STRATA_HAS_CUDA_135_GRAPH_APIS 1
#else
#  define STRATA_HAS_CUDA_135_GRAPH_APIS 0
#endif

namespace strata {
namespace cuda_cond_graph {

#if STRATA_HAS_CUDA_PARAM_GRAPH
// -----------------------------------------------------------------------------
// Dynamic Executable-Graph Node Toggle (CUDA 11.6+ / 13.0 / 13.5)
// -----------------------------------------------------------------------------
static inline cudaError_t graph_exec_set_node_enabled_compat(
    cudaGraphExec_t exec,
    cudaGraphNode_t node,
    unsigned int    is_enabled) noexcept {
  if (exec == nullptr || node == nullptr) return cudaErrorInvalidValue;
  return cudaGraphNodeSetEnabled(exec, node, is_enabled ? 1u : 0u);
}

static inline cudaError_t graph_exec_get_node_enabled_compat(
    cudaGraphExec_t exec,
    cudaGraphNode_t node,
    unsigned int*   out_enabled) noexcept {
  if (exec == nullptr || node == nullptr || out_enabled == nullptr) {
    return cudaErrorInvalidValue;
  }
  return cudaGraphNodeGetEnabled(exec, node, out_enabled);
}

// -----------------------------------------------------------------------------
// In-Place Parameterized Kernel Node Updates (CUDA 11.6+ / 13.0 / 13.5)
// -----------------------------------------------------------------------------
static inline cudaError_t graph_exec_set_kernel_params_compat(
    cudaGraphExec_t             exec,
    cudaGraphNode_t             node,
    const cudaKernelNodeParams* params) noexcept {
  if (exec == nullptr || node == nullptr || params == nullptr) {
    return cudaErrorInvalidValue;
  }
  return cudaGraphExecKernelNodeSetParams(exec, node, params);
}
#endif  // STRATA_HAS_CUDA_PARAM_GRAPH

#if STRATA_HAS_CUDA_COND_GRAPH
using CondHandle_t = cudaGraphConditionalHandle;

static inline cudaError_t graph_add_node_compat(
    cudaGraphNode_t*       out,
    cudaGraph_t            g,
    const cudaGraphNode_t* deps,
    size_t                 ndep,
    cudaGraphNodeParams*   np) noexcept {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
  return cudaGraphAddNode(out, g, deps, nullptr, ndep, np);
#else
  return cudaGraphAddNode(out, g, deps, ndep, np);
#endif
}

static inline cudaError_t stream_get_capture_info_compat(
    cudaStream_t             stream,
    cudaStreamCaptureStatus* status,
    unsigned long long*      id,
    cudaGraph_t*             graph,
    const cudaGraphNode_t**  deps,
    size_t*                  num_deps) noexcept {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
  const cudaGraphEdgeData* edge_data = nullptr;
  return cudaStreamGetCaptureInfo(stream, status, id, graph, deps, &edge_data, num_deps);
#else
  return cudaStreamGetCaptureInfo_v2(stream, status, id, graph, deps, num_deps);
#endif
}

static inline cudaError_t stream_update_capture_deps_compat(
    cudaStream_t     stream,
    cudaGraphNode_t* deps,
    size_t           num_deps,
    unsigned int     flags) noexcept {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 13000)
  return cudaStreamUpdateCaptureDependencies(stream, deps, nullptr, num_deps, flags);
#else
  return cudaStreamUpdateCaptureDependencies(stream, deps, num_deps, flags);
#endif
}

template <typename BodyFn>
static inline cudaError_t capture_into_graph(
    cudaStream_t cap_stream,
    cudaGraph_t  target_graph,
    BodyFn&&     body_fn) {
  cudaError_t ce = cudaStreamBeginCaptureToGraph(
      cap_stream, target_graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
  if (ce != cudaSuccess) return ce;
  body_fn(cap_stream);
  cudaGraph_t out_g = nullptr;
  return cudaStreamEndCapture(cap_stream, &out_g);
}

template <typename BodyFn>
static inline cudaError_t inject_if_into_capturing_stream(
    cudaStream_t     main_stream,
    cudaStream_t     cap_stream,
    CondHandle_t     cond_handle,
    BodyFn&&         body_fn,
    cudaGraphNode_t* out_if_node = nullptr) {
  if (out_if_node) *out_if_node = nullptr;
  if (cond_handle == 0 || cap_stream == nullptr || main_stream == cap_stream) {
    return cudaErrorInvalidValue;
  }
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  unsigned long long cid = 0;
  cudaGraph_t cg = nullptr;
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
  cudaError_t ce = stream_get_capture_info_compat(main_stream, &st, &cid, &cg, &deps, &nd);
  if (ce != cudaSuccess || st != cudaStreamCaptureStatusActive || cg == nullptr) {
    return (ce != cudaSuccess) ? ce : cudaErrorStreamCaptureInvalidated;
  }
  cudaGraphNodeParams np{};
  np.type               = cudaGraphNodeTypeConditional;
  np.conditional.handle = cond_handle;
  np.conditional.type   = cudaGraphCondTypeIf;
  np.conditional.size   = 1;
  cudaGraphNode_t n_if = nullptr;
  ce = graph_add_node_compat(&n_if, cg, deps, nd, &np);
  if (ce != cudaSuccess) return ce;
  cudaGraph_t if_body = np.conditional.phGraph_out[0];
  ce = capture_into_graph(cap_stream, if_body, std::forward<BodyFn>(body_fn));
  if (ce != cudaSuccess) return ce;
  ce = stream_update_capture_deps_compat(
      main_stream, &n_if, 1, cudaStreamSetCaptureDependencies);
  if (ce != cudaSuccess) return ce;
  if (out_if_node) *out_if_node = n_if;
  return cudaSuccess;
}

// -----------------------------------------------------------------------------
// Conditional WHILE Injection Helper (CUDA 12.4+ / 13.0 / 13.5)
// -----------------------------------------------------------------------------
template <typename BodyFn>
static inline cudaError_t inject_while_into_capturing_stream(
    cudaStream_t     main_stream,
    cudaStream_t     cap_stream,
    CondHandle_t     cond_handle,
    BodyFn&&         body_fn,
    cudaGraphNode_t* out_while_node = nullptr) {
  if (out_while_node) *out_while_node = nullptr;
  if (cond_handle == 0 || cap_stream == nullptr || main_stream == cap_stream) {
    return cudaErrorInvalidValue;
  }
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  unsigned long long cid = 0;
  cudaGraph_t cg = nullptr;
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
  cudaError_t ce = stream_get_capture_info_compat(main_stream, &st, &cid, &cg, &deps, &nd);
  if (ce != cudaSuccess || st != cudaStreamCaptureStatusActive || cg == nullptr) {
    return (ce != cudaSuccess) ? ce : cudaErrorStreamCaptureInvalidated;
  }
  cudaGraphNodeParams np{};
  np.type               = cudaGraphNodeTypeConditional;
  np.conditional.handle = cond_handle;
  np.conditional.type   = cudaGraphCondTypeWhile;
  np.conditional.size   = 1;
  cudaGraphNode_t n_while = nullptr;
  ce = graph_add_node_compat(&n_while, cg, deps, nd, &np);
  if (ce != cudaSuccess) return ce;
  cudaGraph_t while_body = np.conditional.phGraph_out[0];
  ce = capture_into_graph(cap_stream, while_body, std::forward<BodyFn>(body_fn));
  if (ce != cudaSuccess) return ce;
  ce = stream_update_capture_deps_compat(
      main_stream, &n_while, 1, cudaStreamSetCaptureDependencies);
  if (ce != cudaSuccess) return ce;
  if (out_while_node) *out_while_node = n_while;
  return cudaSuccess;
}

// -----------------------------------------------------------------------------
// Conditional SWITCH Injection Helper (CUDA 12.8+ / 13.0 / 13.5)
// -----------------------------------------------------------------------------
// Captures `num_cases` independent branch graphs (`case_idx in [0, num_cases)`)
// into a single SWITCH conditional node for dynamic single-graph dispatch (e.g.
// loop_passes T in {1, 2, 3, 4} without duplicating full decode graphs).
// Cleanly returns cudaErrorNotSupported on CUDA < 12.8.
template <typename CaseBodyFn>
static inline cudaError_t inject_switch_into_capturing_stream(
    cudaStream_t     main_stream,
    cudaStream_t     cap_stream,
    CondHandle_t     cond_handle,
    unsigned int     num_cases,
    CaseBodyFn&&     case_body_fn,
    cudaGraphNode_t* out_switch_node = nullptr) {
  if (out_switch_node) *out_switch_node = nullptr;
#if STRATA_HAS_CUDA_SWITCH_GRAPH
  if (cond_handle == 0 || cap_stream == nullptr || main_stream == cap_stream || num_cases == 0u) {
    return cudaErrorInvalidValue;
  }
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  unsigned long long cid = 0;
  cudaGraph_t cg = nullptr;
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
  cudaError_t ce = stream_get_capture_info_compat(main_stream, &st, &cid, &cg, &deps, &nd);
  if (ce != cudaSuccess || st != cudaStreamCaptureStatusActive || cg == nullptr) {
    return (ce != cudaSuccess) ? ce : cudaErrorStreamCaptureInvalidated;
  }
  cudaGraphNodeParams np{};
  np.type               = cudaGraphNodeTypeConditional;
  np.conditional.handle = cond_handle;
  np.conditional.type   = cudaGraphCondTypeSwitch;
  np.conditional.size   = num_cases;
  cudaGraphNode_t n_sw = nullptr;
  ce = graph_add_node_compat(&n_sw, cg, deps, nd, &np);
  if (ce != cudaSuccess) return ce;
  for (unsigned int case_idx = 0u; case_idx < num_cases; ++case_idx) {
    cudaGraph_t case_body = np.conditional.phGraph_out[case_idx];
    ce = capture_into_graph(cap_stream, case_body, [&](cudaStream_t s) {
      case_body_fn(case_idx, s);
    });
    if (ce != cudaSuccess) return ce;
  }
  ce = stream_update_capture_deps_compat(
      main_stream, &n_sw, 1, cudaStreamSetCaptureDependencies);
  if (ce != cudaSuccess) return ce;
  if (out_switch_node) *out_switch_node = n_sw;
  return cudaSuccess;
#else
  (void)main_stream;
  (void)cap_stream;
  (void)cond_handle;
  (void)num_cases;
  (void)case_body_fn;
  return cudaErrorNotSupported;
#endif
}

// -----------------------------------------------------------------------------
// Batched 1D Memcpy Graph Node Helper (CUDA 12.4-13.0 DAG / CUDA 13.5 Native)
// -----------------------------------------------------------------------------
// Adds `count` parallel 1D memcpy transfers into `graph` depending on
// `(deps, num_deps)` and outputs a single join node in `*out_join_node`:
//   - CUDA 13.5+ (`STRATA_HAS_CUDA_135_GRAPH_APIS`): single native
//     `cudaGraphNodeTypeMemcpyBatch` node via `graph_add_node_compat`.
//   - CUDA 12.4-13.0: parallel `cudaGraphAddMemcpyNode1D` nodes joined onto an
//     empty join node (identical graph DAG semantics; entries with bytes[i]==0
//     are skipped cleanly just like CUDA 13.5 batch memcpy).
static inline cudaError_t graph_add_memcpy_batch_1d_compat(
    cudaGraphNode_t*       out_join_node,
    cudaGraph_t            graph,
    const cudaGraphNode_t* deps,
    size_t                 num_deps,
    void* const*           dsts,
    const void* const*     srcs,
    const size_t*          bytes,
    size_t                 count,
    cudaMemcpyKind         kind = cudaMemcpyDefault) {
  if (out_join_node) *out_join_node = nullptr;
  if (graph == nullptr) return cudaErrorInvalidValue;
  if (num_deps > 0u && deps == nullptr) return cudaErrorInvalidValue;
  if (count == 0u) {
    cudaGraphNode_t empty_join = nullptr;
    cudaError_t ce = cudaGraphAddEmptyNode(&empty_join, graph, deps, num_deps);
    if (ce != cudaSuccess) return ce;
    if (out_join_node) *out_join_node = empty_join;
    return cudaSuccess;
  }
  if (dsts == nullptr || srcs == nullptr || bytes == nullptr) {
    return cudaErrorInvalidValue;
  }
  // Pre-validate all non-zero-byte entries before mutating `graph`.
  for (size_t i = 0u; i < count; ++i) {
    if (bytes[i] == 0u) continue;
    if (dsts[i] == nullptr || srcs[i] == nullptr) return cudaErrorInvalidValue;
  }

#if STRATA_HAS_CUDA_135_GRAPH_APIS
  if (kind == cudaMemcpyDeviceToDevice) {
    std::vector<void*>       nz_dsts;
    std::vector<const void*> nz_srcs;
    std::vector<size_t>      nz_bytes;
    nz_dsts.reserve(count);
    nz_srcs.reserve(count);
    nz_bytes.reserve(count);
    for (size_t i = 0u; i < count; ++i) {
      if (bytes[i] == 0u) continue;
      nz_dsts.push_back(dsts[i]);
      nz_srcs.push_back(srcs[i]);
      nz_bytes.push_back(bytes[i]);
    }
    if (nz_dsts.empty()) {
      cudaGraphNode_t empty_join = nullptr;
      cudaError_t ce = cudaGraphAddEmptyNode(&empty_join, graph, deps, num_deps);
      if (ce != cudaSuccess) return ce;
      if (out_join_node) *out_join_node = empty_join;
      return cudaSuccess;
    }

    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder  = cudaMemcpySrcAccessOrderStream;
    attr.srcLocHint.type = cudaMemLocationTypeNone;
    attr.dstLocHint.type = cudaMemLocationTypeNone;
    attr.flags           = 0u;
    size_t attr_idx      = 0u;

    cudaGraphNodeParams np{};
    np.type                  = cudaGraphNodeTypeMemcpyBatch;
    np.memcpyBatch.dsts      = nz_dsts.data();
    np.memcpyBatch.srcs      = const_cast<void**>(reinterpret_cast<void* const*>(nz_srcs.data()));
    np.memcpyBatch.sizes     = nz_bytes.data();
    np.memcpyBatch.count     = nz_dsts.size();
    np.memcpyBatch.attrs     = &attr;
    np.memcpyBatch.attrsIdxs = &attr_idx;
    np.memcpyBatch.numAttrs  = 1u;

    cudaGraphNode_t batch_node = nullptr;
    cudaError_t ce = graph_add_node_compat(&batch_node, graph, deps, num_deps, &np);
    if (ce != cudaSuccess) return ce;
    if (out_join_node) *out_join_node = batch_node;
    return cudaSuccess;
  }
#endif

  std::vector<cudaGraphNode_t> copy_nodes;
  copy_nodes.reserve(count);
  for (size_t i = 0u; i < count; ++i) {
    if (bytes[i] == 0u) continue;
    cudaGraphNode_t cn = nullptr;
    cudaError_t ce = cudaGraphAddMemcpyNode1D(
        &cn, graph, deps, num_deps, dsts[i], srcs[i], bytes[i], kind);
    if (ce != cudaSuccess) return ce;
    copy_nodes.push_back(cn);
  }
  cudaGraphNode_t join_node = nullptr;
  cudaError_t ce = cudaSuccess;
  if (copy_nodes.empty()) {
    ce = cudaGraphAddEmptyNode(&join_node, graph, deps, num_deps);
  } else {
    ce = cudaGraphAddEmptyNode(&join_node, graph, copy_nodes.data(), copy_nodes.size());
  }
  if (ce != cudaSuccess) return ce;
  if (out_join_node) *out_join_node = join_node;
  return cudaSuccess;
}
#else
using CondHandle_t = uint64_t;
#endif  // STRATA_HAS_CUDA_COND_GRAPH

// -----------------------------------------------------------------------------
// ParameterizedOverlayGraphController — Single-Graph Tagged Node Toggle
// -----------------------------------------------------------------------------
// Tracks tagged toggleable graph nodes (e.g. LoRA adapter overlay apply nodes
// and optional KL0 audit nodes) captured inside one single executable CUDA
// Graph. Toggling overlays ON/OFF via `set_overlay_enabled` or
// `set_tag_enabled` executes in microseconds with zero graph re-capture,
// zero re-instantiation, and zero heap allocation in the toggle path.
//
// Pure host-safe & HIP-safe: compiles cleanly without CUDA headers so unit
// tests can validate all tagging/state logic under host C++20 ASan/UBSan.
struct ParameterizedOverlayGraphController {
#if STRATA_HAS_CUDA_PARAM_GRAPH
  using GraphExec_t = cudaGraphExec_t;
  using GraphNode_t = cudaGraphNode_t;
  using Status_t    = cudaError_t;
  static constexpr Status_t kOk           = cudaSuccess;
  static constexpr Status_t kInvalidValue = cudaErrorInvalidValue;
#else
  using GraphExec_t = void*;
  using GraphNode_t = void*;
  using Status_t    = int;
  static constexpr Status_t kOk           = 0;
  static constexpr Status_t kInvalidValue = -1;
#endif

  static constexpr uint32_t kTagAll     = 0u;
  static constexpr uint32_t kTagOverlay = 1u;  // Default adapter overlay apply nodes (LoRA)
  static constexpr uint32_t kTagKlAudit = 2u;  // Optional KL0 / probe audit nodes

  struct Entry {
    GraphNode_t node            = nullptr;
    uint32_t    tag             = kTagOverlay;
    bool        initial_enabled = true;
    bool        current_enabled = true;
  };

  std::vector<Entry> entries_;

  void clear() noexcept { entries_.clear(); }
  void reserve(size_t n) { entries_.reserve(n); }
  size_t size() const noexcept { return entries_.size(); }
  bool empty() const noexcept { return entries_.empty(); }
  const std::vector<Entry>& entries() const noexcept { return entries_; }

  bool add_node(GraphNode_t node,
                uint32_t    tag               = kTagOverlay,
                bool        initially_enabled = true) {
    if (node == nullptr) return false;
    for (const Entry& e : entries_) {
      if (e.node == node) return false;
    }
    Entry e{};
    e.node            = node;
    e.tag             = tag;
    e.initial_enabled = initially_enabled;
    e.current_enabled = initially_enabled;
    entries_.push_back(e);
    return true;
  }

  size_t add_nodes(const GraphNode_t* nodes,
                   size_t             count,
                   uint32_t           tag               = kTagOverlay,
                   bool               initially_enabled = true) {
    if (nodes == nullptr || count == 0u) return 0u;
    size_t added = 0u;
    entries_.reserve(entries_.size() + count);
    for (size_t i = 0u; i < count; ++i) {
      if (add_node(nodes[i], tag, initially_enabled)) ++added;
    }
    return added;
  }

  size_t count_nodes(uint32_t tag = kTagAll) const noexcept {
    if (tag == kTagAll) return entries_.size();
    size_t n = 0u;
    for (const Entry& e : entries_) {
      if (e.tag == tag) ++n;
    }
    return n;
  }

  size_t count_enabled(uint32_t tag = kTagAll) const noexcept {
    size_t n = 0u;
    for (const Entry& e : entries_) {
      if ((tag == kTagAll || e.tag == tag) && e.current_enabled) ++n;
    }
    return n;
  }

  Status_t set_tag_enabled(GraphExec_t exec, uint32_t tag, bool enabled) noexcept {
    if (exec == nullptr) return kInvalidValue;
#if STRATA_HAS_CUDA_PARAM_GRAPH
    const unsigned int flag = enabled ? 1u : 0u;
    for (Entry& e : entries_) {
      if (tag == kTagAll || e.tag == tag) {
        cudaError_t ce = graph_exec_set_node_enabled_compat(exec, e.node, flag);
        if (ce != cudaSuccess) return ce;
        e.current_enabled = enabled;
      }
    }
    return cudaSuccess;
#else
    for (Entry& e : entries_) {
      if (tag == kTagAll || e.tag == tag) {
        e.current_enabled = enabled;
      }
    }
    return kOk;
#endif
  }

  Status_t set_overlay_enabled(GraphExec_t exec, bool enabled) noexcept {
    return set_tag_enabled(exec, kTagOverlay, enabled);
  }

  Status_t set_all_enabled(GraphExec_t exec, bool enabled) noexcept {
    return set_tag_enabled(exec, kTagAll, enabled);
  }

  Status_t apply_initial_states(GraphExec_t exec) noexcept {
    if (exec == nullptr) return kInvalidValue;
#if STRATA_HAS_CUDA_PARAM_GRAPH
    for (Entry& e : entries_) {
      cudaError_t ce = graph_exec_set_node_enabled_compat(
          exec, e.node, e.initial_enabled ? 1u : 0u);
      if (ce != cudaSuccess) return ce;
      e.current_enabled = e.initial_enabled;
    }
    return cudaSuccess;
#else
    for (Entry& e : entries_) {
      e.current_enabled = e.initial_enabled;
    }
    return kOk;
#endif
  }

#if STRATA_HAS_CUDA_COND_GRAPH
  // Convenience capture helper: runs `fn(stream)` inside an active stream
  // capture and registers every newly captured toggleable node (kernel,
  // memcpy, memset) under `tag`.
  template <typename Fn>
  cudaError_t capture_tagged_region(cudaStream_t stream,
                                    uint32_t     tag,
                                    Fn&&         fn,
                                    bool         initially_enabled = true) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    unsigned long long cid = 0;
    cudaGraph_t cg = nullptr;
    const cudaGraphNode_t* deps = nullptr;
    size_t nd = 0;
    cudaError_t ce = stream_get_capture_info_compat(stream, &st, &cid, &cg, &deps, &nd);
    if (ce != cudaSuccess || st != cudaStreamCaptureStatusActive || cg == nullptr) {
      return (ce != cudaSuccess) ? ce : cudaErrorStreamCaptureInvalidated;
    }
    size_t n_before = 0u;
    ce = cudaGraphGetNodes(cg, nullptr, &n_before);
    if (ce != cudaSuccess) return ce;
    std::vector<cudaGraphNode_t> before(n_before);
    if (n_before > 0u) {
      ce = cudaGraphGetNodes(cg, before.data(), &n_before);
      if (ce != cudaSuccess) return ce;
    }
    fn(stream);
    size_t n_after = 0u;
    ce = cudaGraphGetNodes(cg, nullptr, &n_after);
    if (ce != cudaSuccess) return ce;
    std::vector<cudaGraphNode_t> after(n_after);
    if (n_after > 0u) {
      ce = cudaGraphGetNodes(cg, after.data(), &n_after);
      if (ce != cudaSuccess) return ce;
    }
    for (cudaGraphNode_t cand : after) {
      bool existed = false;
      for (cudaGraphNode_t prev : before) {
        if (prev == cand) { existed = true; break; }
      }
      if (existed) continue;
      cudaGraphNodeType ntype = cudaGraphNodeTypeEmpty;
      if (cudaGraphNodeGetType(cand, &ntype) != cudaSuccess) continue;
      if (ntype == cudaGraphNodeTypeKernel ||
          ntype == cudaGraphNodeTypeMemcpy ||
          ntype == cudaGraphNodeTypeMemset
#if STRATA_HAS_CUDA_135_GRAPH_APIS
          || ntype == cudaGraphNodeTypeMemcpyBatch
#endif
      ) {
        add_node(cand, tag, initially_enabled);
      }
    }
    return cudaSuccess;
  }
#endif  // STRATA_HAS_CUDA_COND_GRAPH
};

}  // namespace cuda_cond_graph
}  // namespace strata
