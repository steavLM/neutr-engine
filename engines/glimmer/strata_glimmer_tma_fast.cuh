// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_tma_fast.cuh — Blackwell sm_121a Byte-Floor Roofline,
//                               48-SM Persistent CTA, TMA 1D/2D & PDL Engine
//                               for Meta Muse Glimmer 1.5 (30B NVFP4)
//
// Target Architecture: NVIDIA DGX Spark GB10 (cc 12.1 / sm_121a, CUDA 13.0,
//                      48 SMs, 24 MiB L2, 100 KiB SMEM/SM, ~246 GB/s LPDDR5X).
//
// Implements & ablates 4 microarchitectural optimization families (0B spills):
//   - Variant A: 48-SM / 96-CTA persistent CTA (0 tail waves) + L2::evict_first
//                (v4.u32 & v8.b32) + In-CTA Split-K + resident / double-buffered
//                SMEM + 2-stage register prefetch + m16n8k64.kind::mxf4nvf4.
//   - Variant B: TMA 1D/2D cp.async.bulk.shared::cta.global.L2::cache_hint
//                (L2_EVICT_FIRST = 0x12F0000000000000ull) + prefetch.tensormap
//                + warp-specialized 3-stage SMEM producer/consumer +
//                mbarrier.try_wait.parity + m16n8k64.
//   - Variant C: 48-SM persistent fused GateUp [39936,6656] -> inline SwiGLU ->
//                inline NVFP4 (cvt.rn.satfinite.e2m1x2.f32) writing directly to
//                down_proj quantized input (0 [M,19968] BF16 DRAM round-trip,
//                1248/48 = 26.000 exact tiles/SM!).
//   - Variant D: PDL-chained QKVGate -> O and GateUp -> Down sequences
//                (griddepcontrol.wait + griddepcontrol.launch_dependents).
//   - Bonus:     48-SM persistent W4A16 (QKVGate/O) + 48-SM persistent LM-Head
//                (202K / 96K / 64K: 48 atomics vs 3,157, 1x pre-convert FP16).
// =============================================================================
#pragma once
#ifndef STRATA_GLIMMER_TMA_FAST_CUH
#define STRATA_GLIMMER_TMA_FAST_CUH

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <utility>

#include "glimmer_device_profile.cuh"
#include "strata_glimmer_nvfp4_tc.cuh"
#include "strata_glimmer_sm8x_peak.cuh"

namespace glimmer_tma {

// Umbrella header preserving the single-include contract for all callers.
// Domain fragments live under engines/glimmer/tma_fast/.
#include "tma_fast/tma_fast_ptx.cuh"
#include "tma_fast/tma_fast_kernels.cuh"
#include "tma_fast/tma_fast_api_portable.cuh"
#include "tma_fast/tma_fast_dispatch.cuh"

}  // namespace glimmer_tma

#endif  // STRATA_GLIMMER_TMA_FAST_CUH
