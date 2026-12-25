// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_pdl_attn.cuh — [A2-3] 4-Stage PDL Tail-Chained Attention Block
//                               for Meta Muse Glimmer 1.5 (30B NVFP4)
//
// Targets:
//   - NVIDIA DGX Spark GB10   (Blackwell sm_121a:  48 SMs, 24 MiB L2, 99 KiB SMEM)
//   - NVIDIA GeForce RTX 5090 (Blackwell sm_120a: 170 SMs, 96 MiB L2, 99 KiB SMEM)
//
// Replaces the killed 52L Persistent Megakernel (102.4 KiB SMEM overflow + lmem
// spills) with a 100% CUDA-Graphable 4-stage Programmatic Dependent Launch (PDL)
// attention pipeline obeying:
//   * 0B register/lmem/stack spills (`audit_ptx_spills.py --strict`) on BOTH
//     sm_121a AND sm_120a
//   * Static + dynamic SMEM strictly <= 99 KiB (101,376 B) across all kernels
//   * Strict 0.000000 KL & canonical deterministic reductions:
//       - Stage 4 vs standalone deterministic RMSNorm: exact 0 ULP
//       - Stage 3 O_proj (8x512 / 4x512 / 2x512) & Down_proj (12x1664 / 6x1664 / 3x1664):
//         exact balanced pairwise tree matching Stream-K & TP=1/2/4 at 0 ULP
//       - Stage 2 fused `* sigmoid(AttnGate)` rounds once to BF16 (cos >= 0.999999
//         vs Wave 4 unfused which rounds attention to BF16 before gating)
//
// 4-Stage PDL Architecture:
//   Stage 1: QKVGate Row-Order Emission (`k_pdl_qkvgate_roworder_w4a16_*`)
//     - Emits [Q (4096), K (256), V (256)] tiles FIRST (72 BN=64 tiles = rows
//       0..4607), fires `griddepcontrol.launch_dependents` (equivalent to
//       `cudaTriggerProgrammaticLaunchCompletion()`), then finishes AttnGate
//       (64 BN=64 tiles = rows 4608..8703).
//     - Downstream Stage 1b (`k_pdl_qknorm_rope_kvstore`) launches with <0.4 us
//       gap and precomputes FP64 NeoX RoPE cos/sin + KV block addresses BEFORE
//       `griddepcontrol.wait`, completely overlapping QKVGate's AttnGate tail!
//   Stage 2: Standalone GQA-16 SplitKV-64 TcFlashDecode
//     - 16 Q-heads / CTA = 1x KV load (exact 16:1 GQA ratio).
//     - Adaptive Blackwell grid: up to 128 CTAs (SplitKV-64 x 2 KV heads) on
//       170-SM RTX 5090; 48 CTAs (1 full wave, 0 tail wave) on 48-SM GB10;
//       configurable `n_splits_override` up to 64 for all M in {1, 16, 32, ...}.
//     - Fuses `* sigmoid(AttnGate)` ONCE in the epilogue (plus clamped FP16
//       `pre_f16` emission), killing 104x redundant `MUFU.EX2` SFU stalls in
//       O_proj and eliminating separate BF16->FP16 conversion kernels.
//   Stage 3: O_proj (W4A16) & Down_proj (W4A4/W4A16) Fused Residual + SumSq
//     - Processes BN=64 output chunks (104 chunks for H=6656 = 13 * 8 * 64).
//     - Epilogue fuses `res_out = bf16(res_in + gemm_out)` (or Glimmer
//       `sub_out` emission for post-norm mode) AND computes the exact 6-level
//       balanced binary-tree FP32 `partial_sum_sq[M, 104]` in warp registers
//       (0B extra DRAM round-trip, 0 atomics!), then triggers PDL dependents.
//   Stage 4: 1-Wave PDL RMSNorm (`<0.5 us/L` on 5090)
//     - Launches strictly <= 1 occupancy wave (`tiles_per_row * M <= 2 * sm_count`
//       at 64 threads/CTA, e.g. 13 CTAs @ M=1) consuming precomputed `partial_sum_sq[M, 104]` from L2.
//     - Reduces 13 groups of 8 chunks via canonical 3-level tree then strict
//       ascending `0..12` `__fadd_rn` (matching [A1-3] 13x512 canonical norm)
//       -> exact 0 ULP parity vs standalone deterministic RMSNorm!
//     - Also provides `k_pdl_postnorm_res_prenorm_1wave` consuming Stage-3
//       `partial_sum_sq_sub` to eliminate Pass-1 DRAM read of `sub_out` for
//       full Glimmer 1.5 `post_attn_ln + res + pre_ffn_ln` blocks.
// =============================================================================
#pragma once
#ifndef STRATA_GLIMMER_PDL_ATTN_CUH
#define STRATA_GLIMMER_PDL_ATTN_CUH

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

#include "glimmer_config.h"
#include "glimmer_device_profile.cuh"
#include "strata_glimmer_attn_kv.cuh"
#include "strata_glimmer_nvfp4_tc.cuh"
#include "strata_glimmer_tma_fast.cuh"

namespace glimmer_pdl_attn {

// Umbrella header preserving the single-include contract for all callers.
// Domain fragments live under engines/glimmer/pdl_attn/.
#include "pdl_attn/pdl_attn_stage1_ptx.cuh"
#include "pdl_attn/pdl_attn_stage2_decode.cuh"
#include "pdl_attn/pdl_attn_stage3_proj.cuh"
#include "pdl_attn/pdl_attn_stage4_pipeline.cuh"

}  // namespace glimmer_pdl_attn

#endif  // STRATA_GLIMMER_PDL_ATTN_CUH
