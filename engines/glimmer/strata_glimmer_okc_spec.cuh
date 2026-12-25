// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_glimmer_okc_spec.cuh
//
// Muse Open Kernel Challenge (Open Kernel Challenge tree-speculative serving)
// + Zero Entropy / Monotone Zero Entropy Speculation (arXiv:2612.25280)
// Mathematically-Exact (0.0 KL) Speculative Decoding & Lossless BF12 Boosters
// for Meta Muse Glimmer 1.5 (DFlash-2 block_size=16, K=15) on GB10 (sm_121a).
//
// Components (namespace glimmer_okc::, 0B register spills, CUDA-Graph safe):
//   1. Exact Sampled Copy Draft Verifier (`k_verify_sampled_copy_draft`)
//      - Point-mass q(x_k) = 1.0 rejection sampling at T > 0 (optional top_k/top_p)
//      - Exact residual resampling p_res(v) = p(v) / (1 - p(x_k)) for v != x_k
//      - 0.0 KL exact target distribution, single-CTA warp-parallel, zero host sync
//   2. Online Per-Depth DFlash-2 Proposal Calibrator (`GlimmerProposalCalib`,
//      `k_update_proposal_calib`, `k_sample_calibrated_dflash_proposal`,
//      `k_verify_sampled_dflash_block`)
//      - Tracks per-depth d=0..14 EMA of (expected_accept_prob, observed_accept)
//        and exact acceptance gradient dA/d(log tau_d) in device memory
//        (`d_tau_depth[15]`, init 1.0f, clamped [0.55f, 1.65f])
//      - Exact Block Verification (arXiv:2403.10444 Alg 2) & token-wise verify
//        using exact calibrated q_d -> 0.0 KL exact target distribution
//   3. M=16 DFlash-2 Token-Tree Builder & Verifiers (`GlimmerDFlashTree16`)
//      - Confidence-Branched Greedy Tree Builder (`k_build_dflash_tree16`)
//        with linear-chain fallback when all p1 >= branch_thresh
//      - Stateless Fixed-Randomness PRNG (`stateless_u01`, `stateless_u01_f64`)
//      - Zero Entropy Speculation (`ZE`, 0.0 KL exact, Phi_beta tree +
//        `k_verify_ze_tree16`)
//      - Monotone Zero Entropy Speculation (`MZE`, certifiable p(a) >= p(z),
//        untransformed q tree + `k_verify_mze_tree16`)
//      - Greedy Tree Verifier (`k_verify_greedy_tree16`)
//      - Emits d_tree_tokens[16], d_tree_parent[16], d_tree_depth[16],
//        uint16_t d_tree_mask[16] causal ancestor bitmask, and
//        d_accepted_tree_indices[16] for 1-pass KV slot compaction
//   4. Lossless BF12 (12.25-Bit Bit-Exact BF16 Weight Compression + sm_121a
//      M=16 Tensor Core GEMM)
//      - Host packer `pack_bf12_lossless`, GPU unpacker `launch_bf12_unpack_to_bf16`,
//        fast sm_121a `m16n8k16.bf16` GEMM `launch_bf12_gemm_m16`
//      - 0 bit mismatches across arbitrary BF16 matrices, ~12.25 bpw on DFlash-2
//        conv_proj weights, 0B register spills
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "glimmer_device_profile.cuh"

namespace glimmer_okc {

// Umbrella header preserving the single-include contract for all callers.
// Domain fragments live under engines/glimmer/okc_spec/.
#include "okc_spec/okc_spec_prng_types.cuh"
#include "okc_spec/okc_spec_calib_verify.cuh"
#include "okc_spec/okc_spec_tree_verifiers.cuh"
#include "okc_spec/okc_spec_bf12.cuh"

}  // namespace glimmer_okc
