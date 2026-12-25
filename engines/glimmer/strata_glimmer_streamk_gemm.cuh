// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_streamk_gemm.cuh — Wave 8 Tier-1 Blackwell Silicon Speedup Pack
//                                   for Meta Muse Glimmer 1.5 (30B NVFP4)
//
// Standalone header implementing all 4 hardened
// silicon modules for NVIDIA Blackwell sm_121a (DGX Spark GB10, 48 SMs,
// 24 MiB L2) and sm_120a (RTX 5090, 170 SMs, 96 MiB L2):
//
//   1. [A2-1] GlimmerL2InversionPolicy:
//      - Explicit cudaStreamAttrValue accessPolicyWindow helper pinning ONLY
//        hot non-weight working sets (<= 48 MiB on 96 MiB L2 RTX 5090,
//        <= 12 MiB on 24 MiB L2 GB10): activations, FP32 Split-K partial ring
//        (1.625-3.25 MiB), compact DF2 snapshot (2.9 MiB), and slot-0 Global
//        NoPE KV when budget permits.
//      - All streaming weight/LM-Head loads use .L2::evict_first
//        (CU_TENSOR_MAP_L2_PROMOTION_NONE) with an explicit carve-out toggle
//        for optional next-shard L2 prefetch during TP AllReduce wait.
//
//   2. [A1-3] 0 ULP Cross-Silicon Balanced Pairwise Split-K (BK=128 / 12x1664):
//      - Canonical BK=128 fixed-topology FP32 partial ring & balanced pairwise
//        tree ((R0+R1)+(R2+R3)) — ZERO atomicAdd, ZERO 13x1536 TP=4 mismatch!
//      - Down [6656, 19968]: 12x1664 (TP=1) / 6x1664 (TP=2) / 3x1664=4992 (TP=4)
//      - O    [6656,  4096]:  8x512  (TP=1) / 4x512  (TP=2) / 2x512 =1024 (TP=4)
//      - QKVGate [8704,6656]: 8-way [7,6,7,6,7,6,7,6]*128 (or 4x1664)
//      - GateUp/LM-Head [*,6656]: 4x1664
//      - Guarantees 0 ULP (0 bit mismatches) across 48-SM sm_121a, 170-SM
//        sm_120a, TP=1, TP=2, and TP=4!
//
//   3. [A2-2] Dual-Mode (W4A16-HMMA & W4A4-mxf4nvf4) 3-Stage Persistent
//      Stream-K GEMM:
//      - Persistent gridDim.x = sm_count (48 on GB10, 170 on RTX 5090;
//        zero comm-SM reservation thanks to 0-SM Sharp-on-Xeon-L3).
//      - __launch_bounds__(192, 1): 6 warps (4 N-partitioned MMA consumer
//        warps + 1 .L2::evict_first TMA producer warp + 1 coalesced epilogue
//        warp), SMEM <= 99 KiB (<= 101,376 B), 0B stack / 0B spill.
//      - Mode 1 (W4A16-HMMA): Bit-exact 1-lop3.b32 + 1-mul.rn.bf16x2 E2M1->BF16
//        unpack directly feeding native mma.m16n8k16.f32.bf16.bf16.f32
//        (eliminates FP16 pre-conversion & 65504 clamping; solves O 52/170
//        and TP=4 QKVGate 18/170 SM underfill to 100% 170/170 SMs!).
//      - Mode 2 (W4A4-mxf4nvf4): Native mma.m16n8k64.kind::mxf4nvf4 for
//        GateUp [39936,6656] & Down [6656,19968] (12x1664 splits).
//
//   4. [F5-1] <1.8 s Roofline Hardware Fingerprinter (GlimmerRooflineProfile):
//      - Self-calibrating probe measuring (sm_count, l2_bytes, sustained_bw_gbs,
//        optimal_splitk_o, optimal_splitk_qkv, optimal_splitk_down,
//        optimal_m_ridge) with zero-dependency JSON serialization per GPU UUID.
// =============================================================================
#pragma once
#ifndef STRATA_GLIMMER_STREAMK_GEMM_CUH
#define STRATA_GLIMMER_STREAMK_GEMM_CUH

#include <cuda.h>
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
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "glimmer_config.h"
#include "glimmer_device_profile.cuh"
#include "strata_glimmer_nvfp4_tc.cuh"

namespace glimmer_streamk {

// Umbrella header preserving the single-include contract for all callers.
// Domain fragments live under engines/glimmer/streamk_gemm/.
#include "streamk_gemm/streamk_gemm_ptx.cuh"
#include "streamk_gemm/streamk_gemm_policy_plan.cuh"
#include "streamk_gemm/streamk_gemm_kernels.cuh"
#include "streamk_gemm/streamk_gemm_dispatch.cuh"

}  // namespace glimmer_streamk

#endif  // STRATA_GLIMMER_STREAMK_GEMM_CUH
