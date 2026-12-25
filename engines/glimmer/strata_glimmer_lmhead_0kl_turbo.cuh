// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_lmhead_0kl_turbo.cuh
//   Strict 0.000000 KL LM-Head Fast Paths (Kernels A/B/C) for Meta Muse Glimmer 1.5
//   (V = 202,048, H = 6,656, NVFP4 E2M1 + UE4M3 block-16 scales + global scale_2)
//
// Targets (0B stack/local spills audited on Blackwell sm_120a / sm_121a):
//   - NVIDIA Blackwell (sm_120a: RTX 5090)
//   - NVIDIA Blackwell (sm_121a: DGX Spark GB10)
//
// Kernels Included (100% Standalone, Zero-Copy Planar-P6 / Planar-8 / Row-Major):
//   - Kernel A (FR-Spec DFlash-2 Vocab Shortlist, 32K + <=1,024 Dynamic Prompt Tokens):
//       Packs top-32,768 frequent token rows (122.68 MB vs 756.47 MB = 6.166x smaller!)
//       plus up to 1,024 deduplicated OOV dynamic prompt tokens into a contiguous
//       NVFP4 shortlist table + global ID remap table shortlist_to_vocab[i].
//       Runs wave-matched NVFP4 W4A16 GEMV/GEMM (M = 1..16) strictly over the
//       shortlist with inline top-1 / top-K argmax remapped to global 0..202047.
//       Strict 0.000000 KL because target verification remains full 202,048.
//
//   - Kernel B (GraphedWarpPDA Sparse Active-Row LMHead, 95%-99.99% Skip):
//       Extracts compact active_token_ids[num_active] (num_active <= 4,096) from
//       WarpPDA bitmask or class mask, then computes exact W4A16 NVFP4 dot products
//       ONLY for those active rows + inline FP32 argmax and optional compact masked
//       logits with 0-ULP / bit-exact parity (0.000000 KL) vs full 202,048 + mask.
//
//   - Kernel C (Fused Online M=1..64 OmniTrie Argmax/Verify, Zero 51.7 MB Logit Spill):
//       For T=0 greedy M=1..64 target verify, fuses W4A16 NVFP4 LMHead tile compute
//       with per-tile warp/CTA online (max_logit, argmax_id) reduction, writing ONLY
//       [M, num_n_tiles] (< 64 KB even at M=64!) and finalizing argmax_token[M] in a
//       single 1-block reduce kernel. Eliminates the [64, 202048] FP32 logit write+read
//       completely at strict 0.000000 KL.
//
//   - Kernel D (Cauchy-Schwarz Safe Pruning — OMITTED / DISABLED):
//       Empirical randomized SVD + K-means audit on Glimmer 1.5 lm_head.weight proved
//       explained variance is flat (14.84% @ r=64, 20.40% @ r=256), row norms sit on
//       a hypersphere (5.102 +/- 0.014), and Cauchy-Schwarz prunes only 0.59%-0.61%
//       mean (1.02% golden). Strictly omitted; verdict metadata retained as disabled.
// =============================================================================
#pragma once
#ifndef STRATA_GLIMMER_LMHEAD_0KL_TURBO_CUH
#define STRATA_GLIMMER_LMHEAD_0KL_TURBO_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#if defined(__has_include)
#if __has_include(<cuda_fp4.h>)
#include <cuda_fp4.h>
#define GLIMMER_LM0KL_HAS_FP4_HDR 1
#endif
#endif
#ifndef GLIMMER_LM0KL_HAS_FP4_HDR
#define GLIMMER_LM0KL_HAS_FP4_HDR 0
#endif

#if defined(__CUDACC__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
#define GLIMMER_LM0KL_HAS_COND_GRAPH 1
#else
#define GLIMMER_LM0KL_HAS_COND_GRAPH 0
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>

#include "../common/strata_p6_format.h"

namespace glimmer_lmhead_0kl {

// Umbrella header preserving the single-include contract for all callers.
// Domain fragments live under engines/glimmer/lmhead_0kl_turbo/.
#include "lmhead_0kl_turbo/lmhead_0kl_turbo_constants.cuh"
#include "lmhead_0kl_turbo/lmhead_0kl_turbo_kernels.cuh"
#include "lmhead_0kl_turbo/lmhead_0kl_turbo_api.cuh"

}  // namespace glimmer_lmhead_0kl

#endif  // STRATA_GLIMMER_LMHEAD_0KL_TURBO_CUH
