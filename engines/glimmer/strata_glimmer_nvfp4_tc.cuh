// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_nvfp4_tc.cuh — NVIDIA Blackwell sm_121a NVFP4 Tensor Core
//                               GEMM/GEMV & Planar-P6 Compute Engine
//                               for Meta Muse Glimmer 1.5 (30B NVFP4)
//
// Target Architecture: NVIDIA GB10 (cc 12.1 / sm_121a, CUDA 13.0, 48 SMs,
//                      24 MiB L2, 273 GB/s LPDDR5X).
//
// Features:
//   1. Blackwell Warp-Direct Planar-P6 (4.375 bpw, 0.0 bit error) & Planar-8
//      (4.500 bpw, 0.0 bit error) GPU weight repacker + fused QKVGate / GateUp
//      slab builders with exact per-segment weight_scale_2 support.
//   2. M=1..16 Ultra-Fast Decode & DFlash-2 (B=16) Speculative-Verify Kernels:
//      - W4A4 native `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4` with
//        256-bit `ld.global.nc.L1::evict_first.L2::evict_first.L2::256B.v8.b32`
//        register-direct weight streaming (ZERO weight SMEM, ZERO weight syncs).
//      - W4A16 exact BF16-activation kernels: 256-bit SIMT outer-product
//        (M=1..4) and native BF16 Tensor Core `mma.m16n8k16.f32.bf16.bf16.f32`
//        (M=5..16) with hardware `cvt.rn.f16x2.e2m1x2` + `cvt.rn.f16x2.e4m3x2`.
//      - Fused GateUp + SwiGLU -> NVFP4 activation quantization epilogue
//        (in-warp zero-SMEM block-16 quant, eliminates [M, 19968] BF16 round-trip).
//   3. High-Throughput Prefill (M > 16):
//      - W4A4 128x128x128 2-stage SOA-SMEM `m16n8k64` Tensor Core GEMM.
//      - W4A4 Fused GateUp + SwiGLU -> NVFP4 64x64x128 Tensor Core GEMM.
//      - W4A16 128x64x128 BF16 `m16n8k16` Tensor Core GEMM.
//   4. Online BF16/FP32 -> NVFP4 Activation Quantization with hardware
//      `cvt.rn.satfinite.e2m1x2.f32` and exact UE4M3 ceiling scale bump-up
//      (supports both ModelOpt static `input_scale` and QAT dynamic per-token).
//   5. Fused NVFP4 Embedding Gather -> BF16 (raw for DFlash-2 + unweighted
//      RMSNorm eps=1e-5 for target model in a single pass).
//   6. Fused LM-Head (Full V=202,048 OR W2 64K/96K Shortlist) + Softcap
//      `20 * tanh(logit * (0.19611613513818404 / 20))` + lock-free single-pass
//      IEEE754 monotonic uint64 argmax + optional top-K / full FP32 logits.
//   7. Optional Programmatic Dependent Launch (PDL) via `-DGLIMMER_ENABLE_PDL`.
// =============================================================================
#pragma once
#ifndef STRATA_GLIMMER_NVFP4_TC_CUH
#define STRATA_GLIMMER_NVFP4_TC_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif
#include <cuda_fp4.h>
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#define GLIMMER_HAS_CUDA_FP4_HDR 1
#else
#define GLIMMER_HAS_CUDA_FP4_HDR 0
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

#include "../common/strata_p6_format.h"

// Optional PDL hooks guarded cleanly by GLIMMER_ENABLE_PDL
#ifdef GLIMMER_ENABLE_PDL
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define GLIMMER_PDL_WAIT() asm volatile("griddepcontrol.wait;\n" ::: "memory")
#define GLIMMER_PDL_LAUNCH_DEPENDENTS() asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory")
#else
#define GLIMMER_PDL_WAIT() do {} while (0)
#define GLIMMER_PDL_LAUNCH_DEPENDENTS() do {} while (0)
#endif
#else
#define GLIMMER_PDL_WAIT() do {} while (0)
#define GLIMMER_PDL_LAUNCH_DEPENDENTS() do {} while (0)
#endif

namespace glimmer_tc {

// Umbrella header preserving the single-include contract for all callers.
// Domain fragments live under engines/glimmer/nvfp4_tc/.
#include "nvfp4_tc/nvfp4_tc_types.cuh"
#include "nvfp4_tc/nvfp4_tc_kernels.cuh"
#include "nvfp4_tc/nvfp4_tc_readers_lifecycle.cuh"
#include "nvfp4_tc/nvfp4_tc_dispatch_api.cuh"

}  // namespace glimmer_tc

#endif  // STRATA_GLIMMER_NVFP4_TC_CUH
