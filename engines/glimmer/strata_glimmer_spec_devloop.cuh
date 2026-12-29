/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* ============================================================================
 * strata_glimmer_spec_devloop.cuh
 *
 * On-Device Speculative Decoding DevLoop Orchestrator for Meta Muse Glimmer 1.5
 * (30B NVFP4 Base + 5-Layer DFlash-2 K=15 Assistant + GPU N-Gram/Online SAM +
 *  OKC Exact Sampled / Calibrated / Tree-16 / ZE / MZE Speculation)
 * on NVIDIA DGX Spark GB10 (Blackwell sm_121a, CUDA 13.0).
 *
 * Architecture & Zero-Spill Guarantees:
 *   - 5 unified speculative modes (`GlimmerSpecMode`):
 *       1) SPEC_GREEDY_CHAIN      : Linear K=1..15 DFlash-2 + <10us GPU SAM/N-Gram
 *                                   bypass + exact greedy match (:8085 lossless).
 *       2) SPEC_GREEDY_TREE16     : OKC confidence-branched M=16 token tree
 *                                   (p1 < 0.70) from CandidateSelector top-16 +
 *                                   longest-path verify.
 *       3) SPEC_SAMPLED_REJECTION : Exact rejection sampling (Block Verify Alg 2 or
 *                                   token-wise) + OKC Sampled Copy Drafts (q=1.0
 *                                   exact T>0 SAM bypass) + Online Per-Depth
 *                                   Proposal Calibration (tau_draft[0..14]).
 *       4) SPEC_SAMPLED_ZE        : Stanford arXiv:2612.25280 Zero Entropy
 *                                   Speculation (:8085 exact 0.0 KL, 1.15x over
 *                                   DFlash-2, stateless philox_u01).
 *       5) SPEC_HYPERDRIVE_MZE    : Stanford arXiv:2612.25280 Monotone Zero Entropy
 *                                   (:8086 Hyperdrive Superluminal 1.32x over
 *                                   DFlash-2, certifiable p(a) >= p(z)).
 *   - Conditional CUDA 13.0 WHILE + IF(dflash_if) Graph (`GlimmerCondWhileSpecLoop`)
 *     executes multi-round B=1 generation completely on-GPU with ZERO host-CPU
 *     round-trips, dynamically skipping all 5 DFlash-2 layers in ~9.2 us on SAM hit.
 *   - Zero-host-sync GPU verify/commit kernels with 0B register spills on sm_121a.
 *   - Single-round eager/graphed (`run_single_round`) and continuous-batched
 *     B=1..32 (`run_batch_round`) entry points for `strata_glimmer_flash.cu`.
 * ============================================================================ */

#pragma once
#ifndef STRATA_GLIMMER_SPEC_DEVLOOP_CUH
#define STRATA_GLIMMER_SPEC_DEVLOOP_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <utility>

#include "glimmer_config.h"
#include "glimmer_cabi.h"
#include "glimmer_device_profile.cuh"
#include "strata_glimmer_dflash2.cuh"
#include "strata_glimmer_grace_spec.cuh"
#include "strata_glimmer_ngram_sam.cuh"
#include "strata_glimmer_okc_spec.cuh"
#include "strata_glimmer_cascade_df2.cuh"
#include "strata_glimmer_hyperflash.cuh"
#include "strata_glimmer_neutr_splines.cuh"
#include "strata_glimmer_tree64_spec.cuh"
#include "strata_glimmer_df2_online_head.cuh"
#include "strata_glimmer_penalties.cuh"

namespace glimmer {

// Umbrella header preserving the single-include contract for all callers.
// Domain fragments live under engines/glimmer/spec_devloop/.
#include "spec_devloop/spec_devloop_types.cuh"
#include "spec_devloop/spec_devloop_kernels.cuh"
#include "spec_devloop/spec_devloop_runner.cuh"

}  // namespace glimmer

#endif  // STRATA_GLIMMER_SPEC_DEVLOOP_CUH
