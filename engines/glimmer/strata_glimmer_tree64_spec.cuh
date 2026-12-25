// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_glimmer_tree64_spec.cuh
//
// Wave 8 Strictly 0.000000 KL Speculative Tree-64 & Bayesian Trie Suite for
// Meta Muse Glimmer 1.5 (30B NVFP4: 52L = 39 SWA-2048 + 13 Global NoPE,
// H_q=32, H_kv=2, GQA=16:1, HD=128) on Blackwell sm_121a (GB10) & sm_120a (5090).
//
// Standalone, zero-spill (0B STACK/LOCAL), SMEM <= 99 KiB (<= 48.5 KiB on all
// attention CTAs -> 2 CTAs/SM co-residency!), 100% CUDA Graph capturable.
//
// Implemented Breakthroughs & Council Fixes:
//   1. [B1.4] Split-Phase Bitmask64-TcTreeVerify:
//      - Arbitrary speculative verification trees up to M = 64 nodes.
//      - uint64_t ancestor_mask[64] stored STRICTLY in 512 B SMEM (never regs!).
//      - Phase A: Mask-free Split-KV history attention over [0..ctx_len-1]
//        (num_splits >= 6, 16 Q-heads/CTA = 1x KV load, 48.03 KiB SMEM ->
//        2 CTAs/SM, deterministic non-atomic per-split FP32 partials).
//      - Phase B: Tree self-attention over SMEM K_tree[64]/V_tree[64] gated by
//        (s_ancestor_mask[q_row] >> kv_col) & 1ULL (48.50 KiB SMEM -> 2 CTAs/SM),
//        fused in ONE deterministic FP32 online-softmax epilogue + zero-copy
//        accepted-slot KV compactor.
//      - 67-Block SWA-2048 Ring Guard: Enforces 67-block SWA-2048 ring
//        (ceil((2048 + 31 + 63) / 32) = 67 blocks of 32 tokens = 2,144 slots)
//        so M=64 OmniTrie-64 writes NEVER clobber live history Blocks 0..1
//        before Phase A finishes reading them!
//   2. [B1.1] OmniTrie-64 Bayesian Tree Allocator:
//      - 1-CTA (32 threads = 1 warp, <= 8.5 KiB SMEM, < 48 regs, < 15 us).
//      - Merges 3 GPU producers (ZE-DF2, Dual-SAM, EditDiffCursor + optional
//        B6-2 shifted-suffix branch) via Bayesian Noisy-OR fusion & 1-warp
//        Sequoia DP with exact spine-anchor dependency tracking.
//      - Emits strictly lower-triangular uint64_t ancestor_mask[64] bounded by
//        hardware M* ridge (51 GB10, 32 1x5090 W4A16, 54 4x5090 PCIe5, max 64).
//   3. [B2.1] Gauge-Invariant Mean-Centering in ZE-MarginTree32:
//      - Mean-centers (z_tgt - mean(z_tgt)) - (z_dft - mean(z_dft)) before
//        updating sigma_dft^2 EMA (exact softmax gauge-shift invariance!).
//      - Computes calibrated flip probability p_edge(j, m) feeding OmniTrie-64
//        early forks (j <= 3).
//   4. [B2.4 + B6-2] 2-Stage CUDA-Conditional Pivot Re-Denoise + Zero-FLOP
//      Shifted-Suffix Recovery:
//      - 1-thread epilogue detecting earliest non-greedy flip j* in {1..3} and
//        calling cudaGraphSetConditional(handle, 0/1) with zero host sync.
//      - Zero-FLOP 1-warp shifted-suffix recovery branch extractor when target
//        rejects at j* (substitute-shift & insert-shift).
//   5. [B4-3] BCR-Knapsack (< 2 us Warp-0 Lagrangian Water-Filler):
//      - Caps pre-draft sum_b K_draft[b] <= M_bucket across B = 1..32 in 1 warp.
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "glimmer_config.h"
#include "glimmer_device_profile.cuh"
#include "strata_glimmer_attn_kv.cuh"

namespace glimmer_tree64 {

// Umbrella header preserving the single-include contract for all callers.
// Domain fragments live under engines/glimmer/tree64_spec/.
#include "tree64_spec/tree64_spec_ptx_types.cuh"
#include "tree64_spec/tree64_spec_verify.cuh"
#include "tree64_spec/tree64_spec_allocators.cuh"
#include "tree64_spec/tree64_spec_wide_shallow.cuh"

}  // namespace glimmer_tree64
