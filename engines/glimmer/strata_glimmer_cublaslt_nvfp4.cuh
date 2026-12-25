// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_cublaslt_nvfp4.cuh — Blackwell Desktop (RTX 5090 sm_120a /
//                                     DGX Spark GB10 sm_121a) cuBLASLt NVFP4
//                                     Engine for Meta Muse Glimmer 1.5 (30B NVFP4)
//
// Targets:
//   - NVIDIA GeForce RTX 5090 (sm_120a, 170 SMs, 1.79 TB/s GDDR7; opt-in NEUTR_SM120_CUBLASLT_MLP=1)
//   - Shared NVFP4 block-16 helpers used by strata_glimmer_flash.cu on sm_120a/sm_121a
//   - Optimized for M >= 128 prefill / batch MLP on desktop Blackwell.
//
// Architecture & Guarantees:
//   1. CUDA 13.0 cublasLtMatmul NVFP4 (`CUDA_R_4F_E2M1` A/B + `CUDA_R_8F_UE4M3`
//      block-16 scales via `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3` +
//      `CUDA_R_16BF` output + `CUBLAS_COMPUTE_32F` accumulation).
//   2. Zero-overhead one-time offline scale swizzle (`k_swizzle_ue4m3_scales_128x4`)
//      from linear `[N, K/16]` UE4M3 into cuBLASLt `F8_128x4` swizzled layout
//      with deterministic zero-padding (0B stack/local spills).
//   3. Direct GPU Planar-P6 / Planar-8 (`Nvfp4Matrix`) -> `CublasLtNvfp4Weight`
//      converter for 1-line integration with `strata_glimmer_flash.cu`.
//   4. Fused BF16 -> Dynamic/Static NVFP4 + `F8_128x4` activation quantize-and-
//      swizzle kernel (`k_quant_bf16_to_nvfp4_swizzle_128x4`) using hardware
//      `cvt.rn.satfinite.e2m1x2.f32` (Blackwell `sm_120a`/`sm_121a`).
//   5. Fused Gate+Up SwiGLU -> NVFP4 + `F8_128x4` epilogue kernel
//      (`k_fused_gate_up_swiglu_to_nvfp4_swizzle_128x4`) feeding `Down` directly
//      with zero `[M, 19968]` BF16 materialization and exact per-segment scale_2.
//   6. 100% CUDA Graph capture & replay safe: all `cublasLtMatmulDesc_t`,
//      `cublasLtMatrixLayout_t`, heuristic `cublasLtMatmulAlgo_t` (for exact
//      Glimmer 1.5 shapes x M-buckets), and fixed workspace are pre-cached at
//      init time with zero host allocs or heuristic queries during capture.
// =============================================================================
#pragma once
#ifndef STRATA_GLIMMER_CUBLASLT_NVFP4_CUH
#define STRATA_GLIMMER_CUBLASLT_NVFP4_CUH

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace glimmer_cublaslt_nvfp4 {

// Umbrella header preserving the single-include contract for all callers.
// Domain fragments live under engines/glimmer/cublaslt_nvfp4/.
#include "cublaslt_nvfp4/cublaslt_nvfp4_primitives.cuh"
#include "cublaslt_nvfp4/cublaslt_nvfp4_quant_kernels.cuh"
#include "cublaslt_nvfp4/cublaslt_nvfp4_engine.cuh"
#include "cublaslt_nvfp4/cublaslt_nvfp4_contexts.cuh"

}  // namespace glimmer_cublaslt_nvfp4

#endif  // STRATA_GLIMMER_CUBLASLT_NVFP4_CUH
