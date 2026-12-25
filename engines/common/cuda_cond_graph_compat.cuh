// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// cuda_cond_graph_compat.cuh — CUDA 12.4+/13.0 Conditional-Graph Capture Shims
// =============================================================================
// Unified header-only compatibility wrappers for CUDA 12.4+ vs 13.0+ graph
// capture / conditional-node API signatures.
//
// Zero engine-specific includes; pure host-safe and HIP-safe (defines
// STRATA_HAS_CUDA_COND_GRAPH=0 and CondHandle_t=uint64_t when CUDA conditional
// graphs are unavailable).
// =============================================================================
#pragma once

#include <cstddef>
#include <cstdint>

#include "strata_arch_macros.h"

#if defined(__CUDACC__) && !STRATA_IS_HIP_AMD_ENABLED
#  include <cuda_runtime.h>
#endif

#if defined(__CUDACC__) && !STRATA_IS_HIP_AMD_ENABLED && \
    defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
#  define STRATA_HAS_CUDA_COND_GRAPH 1
#  include <utility>
#else
#  define STRATA_HAS_CUDA_COND_GRAPH 0
#endif

namespace strata {
namespace cuda_cond_graph {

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
  if (cond_handle == 0 || cap_stream == nullptr) return cudaErrorInvalidValue;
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
#else
using CondHandle_t = uint64_t;
#endif  // STRATA_HAS_CUDA_COND_GRAPH

}  // namespace cuda_cond_graph
}  // namespace strata
