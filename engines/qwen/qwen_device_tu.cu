// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Single device-module owner translation unit for NeuTR Strata Qwen 3.8 / Qwen 4.
//
// WHY ONE DEVICE TU RIGHT NOW:
//   engines/common/ (read-only in this lane) currently defines non-inline, non-template
//   __global__ kernels and non-extern __device__/__constant__ globals directly in headers:
//     - engines/common/ggml_quant_kernels.cuh: 56 __global__ kernels, 5 __device__ arrays
//       (d_kvalues_iq4nl, d_iq3xxs_grid, d_iq3s_grid, d_iq2s_grid, g_strata_ws_ctr),
//       plus unguarded includes of strata_w3_kernels.cuh and strata_batch32_moe_tc.cuh
//     - engines/common/neutr_splines.cuh:107: __constant__ FastSplineMeta c_spline_meta[7]
//     - engines/common/neutr_dist_comm.cuh: 6 __global__ kernels
//     - engines/common/strata_gpu_compat.cuh: 2 HIP-only __global__ kernels
//   Keeping all device kernels and those header inclusions in THIS single TU guarantees:
//     - ZERO duplicate non-inline __global__ / __device__ / __constant__ definitions
//     - ONE shared c_spline_meta, c_rope_f64_cache, d_kvalues_iq4nl, and g_strata_ws_ctr
//     - ZERO -rdc=true inlining / register-spill regressions on sm_86/sm_89/sm_120a/sm_121a
//   Meanwhile, qwen_loader_io.cu and qwen_runtime.cu compile in parallel as pure-host TUs
//   with ZERO device headers or kernel templates.

#include "qwen_flash_internal.cuh"

#include "strata_gpu_compat.cuh"

#ifdef STRATA_CUDA_ONLY
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#include "ggml_quant_kernels.cuh"
#include "neutr_splines.cuh"
#include "neutr_dist_comm.cuh"
#include "../common/strata_ir_coherence.cuh"

#ifdef STRATA_GPU
#define NEUTR_GRAMMAR_MAILBOX_DEFINE_KERNELS
#endif
#include "../common/neutr_grammar_mailbox.cuh"
#ifdef NEUTR_GRAMMAR_MAILBOX_DEFINE_KERNELS
#undef NEUTR_GRAMMAR_MAILBOX_DEFINE_KERNELS
#endif

#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
#if defined(NEUTR_Q38_CPU_MOE) || __has_include("strata_qwen38_cpu_moe.h")
#define STRATA_HAS_Q38_CPU_MOE 1
#include "strata_qwen38_cpu_moe.h"
#else
#define STRATA_HAS_Q38_CPU_MOE 0
#endif
#else
#define STRATA_HAS_Q38_CPU_MOE 0
#endif

namespace strata {

static_assert(static_cast<int32_t>(STRATA_QTYPE_NVFP4) == static_cast<int32_t>(GGML_NVFP4),
              "manifest contract GGML_NVFP4 mismatch");

// Bridge called by standalone pure-host TU qwen_loader_io.cu.
void loader_cpu_dequant_row(int32_t qtype, const uint8_t* src, float* dst, int32_t n) {
  cpu_dequant_row(qtype, src, dst, n);
}

#ifdef STRATA_GPU
// [W12-C] Destroy cudaGraph_t template immediately after cudaGraphInstantiate (-24% host RAM/graph).
static inline cudaError_t instantiate_and_release_graph(cudaGraphExec_t* out_exec, cudaGraph_t* io_graph) {
  cudaError_t e = cudaGraphInstantiate(out_exec, *io_graph, nullptr, nullptr, 0);
  if (*io_graph) { cudaGraphDestroy(*io_graph); *io_graph = nullptr; }
  return e;
}
#endif

}  // namespace strata

// --- Assemble domain sections in exact declaration/member-definition order ---
namespace strata {

#define QWEN_FLASH_SEC_LOADER_REPACK
#include "qwen_loader.cu"
#undef QWEN_FLASH_SEC_LOADER_REPACK

#define QWEN_FLASH_SEC_DENSE_HC_KERNELS
#include "qwen_dense_hc.cu"
#undef QWEN_FLASH_SEC_DENSE_HC_KERNELS

#define QWEN_FLASH_SEC_ATTN_GDN_KERNELS
#include "qwen_attn_gdn.cu"
#undef QWEN_FLASH_SEC_ATTN_GDN_KERNELS

#define QWEN_FLASH_SEC_MOE_KERNELS
#include "qwen_moe.cu"
#undef QWEN_FLASH_SEC_MOE_KERNELS

#ifdef STRATA_HIP_AMD
#include "hip/qwen_rdna35_router.cuh"
#endif

#define QWEN_FLASH_SEC_LMHEAD_KERNELS
#include "qwen_lmhead.cu"
#undef QWEN_FLASH_SEC_LMHEAD_KERNELS

#define QWEN_FLASH_SEC_DEVLOOP_KERNELS
#include "qwen_devloop.cu"
#undef QWEN_FLASH_SEC_DEVLOOP_KERNELS

// Closes `namespace strata` on both GPU and CPU paths (matching original L7790-L7839).
#define QWEN_FLASH_SEC_STATE_DOMAIN_INCLUDES
#include "qwen_engine_state.cuh"
#undef QWEN_FLASH_SEC_STATE_DOMAIN_INCLUDES

#define QWEN_FLASH_SEC_DEVLOOP_WY_SDL
#include "qwen_devloop.cu"
#undef QWEN_FLASH_SEC_DEVLOOP_WY_SDL

#define QWEN_FLASH_SEC_STATE_RESOLVED_LAYER
#include "qwen_engine_state.cuh"
#undef QWEN_FLASH_SEC_STATE_RESOLVED_LAYER

// Note: QWEN_FLASH_SEC_STATE_RESOLVED_LAYER already reopened `namespace strata {` (original L8031).

#define QWEN_FLASH_SEC_MOE_HYBRID_REDUCE
#include "qwen_moe.cu"
#undef QWEN_FLASH_SEC_MOE_HYBRID_REDUCE

#define QWEN_FLASH_SEC_STATE_ENGINE_FIELDS
#include "qwen_engine_state.cuh"
#undef QWEN_FLASH_SEC_STATE_ENGINE_FIELDS

#define QWEN_FLASH_SEC_LOADER_METHODS
#include "qwen_loader.cu"
#undef QWEN_FLASH_SEC_LOADER_METHODS

#define QWEN_FLASH_SEC_RUNTIME_CPU_REF
#include "qwen_runtime_impl.cuh"
#undef QWEN_FLASH_SEC_RUNTIME_CPU_REF

#define QWEN_FLASH_SEC_DENSE_HC_QUANT
#include "qwen_dense_hc.cu"
#undef QWEN_FLASH_SEC_DENSE_HC_QUANT

#define QWEN_FLASH_SEC_MOE_SHEXP_W3
#include "qwen_moe.cu"
#undef QWEN_FLASH_SEC_MOE_SHEXP_W3

#define QWEN_FLASH_SEC_DENSE_HC_MIX
#include "qwen_dense_hc.cu"
#undef QWEN_FLASH_SEC_DENSE_HC_MIX

#define QWEN_FLASH_SEC_MOE_TIERED
#include "qwen_moe.cu"
#undef QWEN_FLASH_SEC_MOE_TIERED

#define QWEN_FLASH_SEC_DENSE_HC_FWD_PRELUDE
#include "qwen_dense_hc.cu"
#undef QWEN_FLASH_SEC_DENSE_HC_FWD_PRELUDE

#define QWEN_FLASH_SEC_ATTN_GDN_FWD_MIXER
#include "qwen_attn_gdn.cu"
#undef QWEN_FLASH_SEC_ATTN_GDN_FWD_MIXER

#define QWEN_FLASH_SEC_MOE_FWD_ROUTED
#include "qwen_moe.cu"
#undef QWEN_FLASH_SEC_MOE_FWD_ROUTED

#define QWEN_FLASH_SEC_DENSE_HC_FWD_COMBINE
#include "qwen_dense_hc.cu"
#undef QWEN_FLASH_SEC_DENSE_HC_FWD_COMBINE

#define QWEN_FLASH_SEC_LMHEAD_FWD
#include "qwen_lmhead.cu"
#undef QWEN_FLASH_SEC_LMHEAD_FWD

#define QWEN_FLASH_SEC_DEVLOOP_COND_MTP
#include "qwen_devloop.cu"
#undef QWEN_FLASH_SEC_DEVLOOP_COND_MTP

#define QWEN_FLASH_SEC_LMHEAD_FUSED_CHECK
#include "qwen_lmhead.cu"
#undef QWEN_FLASH_SEC_LMHEAD_FUSED_CHECK

#define QWEN_FLASH_SEC_RUNTIME_CUDA_STEP
#include "qwen_runtime_impl.cuh"
#undef QWEN_FLASH_SEC_RUNTIME_CUDA_STEP

#define QWEN_FLASH_SEC_DEVLOOP_VERIFY_BATCH
#include "qwen_devloop.cu"
#undef QWEN_FLASH_SEC_DEVLOOP_VERIFY_BATCH

#define QWEN_FLASH_SEC_LOADER_INIT
#include "qwen_loader.cu"
#undef QWEN_FLASH_SEC_LOADER_INIT

// Note: QWEN_FLASH_SEC_LOADER_INIT already closes `namespace strata` (original L39030).

#define QWEN_FLASH_SEC_RUNTIME_CABI_BLOCK1
#include "qwen_runtime_impl.cuh"
#undef QWEN_FLASH_SEC_RUNTIME_CABI_BLOCK1

#define QWEN_FLASH_SEC_DEVLOOP_TAIL_INCLUDES
#include "qwen_devloop.cu"
#undef QWEN_FLASH_SEC_DEVLOOP_TAIL_INCLUDES

#define QWEN_FLASH_SEC_RUNTIME_CABI_BLOCK2
#include "qwen_runtime_impl.cuh"
#undef QWEN_FLASH_SEC_RUNTIME_CABI_BLOCK2

#define QWEN_FLASH_SEC_DEVLOOP_MAPS
#include "qwen_devloop.cu"
#undef QWEN_FLASH_SEC_DEVLOOP_MAPS

#define QWEN_FLASH_SEC_RUNTIME_CABI_BLOCK3
#include "qwen_runtime_impl.cuh"
#undef QWEN_FLASH_SEC_RUNTIME_CABI_BLOCK3

#define QWEN_FLASH_SEC_LMHEAD_W8C_KERNELS
#include "qwen_lmhead.cu"
#undef QWEN_FLASH_SEC_LMHEAD_W8C_KERNELS

#define QWEN_FLASH_SEC_RUNTIME_CABI_BLOCK4
#include "qwen_runtime_impl.cuh"
#undef QWEN_FLASH_SEC_RUNTIME_CABI_BLOCK4
