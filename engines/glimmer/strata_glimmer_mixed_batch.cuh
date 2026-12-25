// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_glimmer_mixed_batch.cuh — Meta Muse Glimmer 1.5 (30B NVFP4)
//   OKC-Inspired Mixed Prefill + DFlash-2 Spec-Verify Continuous Batching Module
//
// Eliminates decode ITL spikes when one slot runs chunked prefill (M=17..8192)
// while other slots (1..31) run M=16 DFlash-2 linear verify, ZE/MZE/OKC tree-16/32/64
// verify (custom uint64_t tree_mask[64]), or M=1 raw decode:
//   - Packs ALL ragged tokens into ONE dense forward pass (decode verification
//     rides on ~0% extra weight bandwidth on Spark GB10 sm_121a!).
//   - 100% seamless reuse of glimmer_attn::GlimmerHybridKVCache, BF16Block16KV,
//     NVFP4Block16KV, BF16TokenKV, and Blackwell sm_121a PTX Tensor Core MMA.
//   - WARPS=8 (8 query tokens sharing each K/V DRAM load -> 2x lower KV traffic
//     for prefill AND M=16 verify!), 0B register spills, 100% CUDA Graph safe.
//
// Components (namespace glimmer_mixed::):
//   1. GlimmerRaggedBatchDesc + launch_build_mixed_batch_desc (< 3 us GPU build)
//   2. launch_mixed_qknorm_rope_kvstore / _packed (1 launch across all slots)
//   3. launch_mixed_attention_gated (16:1 GQA SWA-2048 BF16 & Global NoPE NVFP4
//      / BF16-debug with per-seq causal + optional uint64_t tree_mask[64] +
//      fused sigmoid(gate) epilogue + wraparound-safe SWA staging & commit)
//   4. launch_mixed_capture_taps (DFlash-2 entering [1, 13, 25, 37, 49] gather)
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "strata_glimmer_attn_kv.cuh"

namespace glimmer_mixed {

// Umbrella header preserving the single-include contract for all callers.
// Domain fragments live under engines/glimmer/mixed_batch/.
#include "mixed_batch/mixed_batch_desc.cuh"
#include "mixed_batch/mixed_batch_qknorm_kv.cuh"
#include "mixed_batch/mixed_batch_attn_taps.cuh"

}  // namespace glimmer_mixed
