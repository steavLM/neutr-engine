// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_glimmer_dflash2.cuh
//
// Standalone Native DFlash-2 (block_size=16, K=15) + Candidate Selector
// Header for Meta Muse Glimmer 1.5 (`Muse-Glimmer-1.5-30B-NVFP4-assistant`)
// on NVIDIA DGX Spark GB10 (Blackwell sm_121a) in NeuTR-Strata.
//
// Exact Model Architecture (153 tensors in model.safetensors, 1.870 GB):
//   - architectures: ["DFlash2DraftModel"], model_type: "qwen3", is_causal: false
//   - hidden_size = 6656, intermediate_size = 19968, num_hidden_layers = 5
//   - num_attention_heads = 32, num_key_value_heads = 8 (GQA 4:1), head_dim = 128
//   - rms_norm_eps = 1e-5, rope_theta = 500000.0 (NeoX style), vocab_size = 202048
//   - sliding_window = 2048 (all 5 layers)
//   - block_size = 16 (K=15 parallel drafts + 1 anchor), mask_token_id = 201818
//   - target_layer_ids = [1, 13, 25, 37, 49] (5 * 6656 = 33280 -> fc -> hidden_norm)
//   - conv_kernel_size = 2, conv_group_size = 16 (416 groups, attention_conv & mlp_conv)
//   - selector_rank = 256, selector_top_k = 16
//   - CRITICAL EMBEDDING RULE: DFlash-2 uses RAW UN-NORMED embed_tokens[tok]!
//
// Blackwell sm_121a Performance Highlights:
//   - Native W4A4 NVFP4 Tensor Core (`mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4
//     .block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`) where B=16 matches m16!
//   - Native W4A16 FP16 Tensor Core (`mma.sync.aligned.m16n8k16`) fallback/exact mode.
//   - Native BF16 Tensor Core (`mma.sync.aligned.m16n8k16.bf16`) for unquantized
//     conv projections & candidate_selector.hidden_projection (plus optional NVFP4
//     quantization of conv projections for peak speed).
//   - Fused QKV [6144, 6656], Fused Gate+Up+SwiGLU [19968 x 2, 6656], Fused SMEM
//     Conv-Prepare+Quant & Conv-Finish+Residual+RMSNorm+Quant.
//   - Non-causal GQA-4 Split-KV FlashAttention-2 with NeuTR certified exp spline.
//   - Full 202,048 NVFP4 LM-head AND W2/Q2 frequency-sorted 64K/96K shortlist
//     (with vmap remapping + optional exact NVFP4 top-K rescore, < 0.8 ms!).
//   - Single-CTA 8-warp GPU Candidate Selector bilinear lattice walk (greedy + sampled).
//   - 100% CUDA Graph capturable (zero host syncs, zero dynamic allocs in enqueue_*),
//     supporting B_slots = 1..64 and on-GPU rollback_kv.
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "../common/dflash2_core.cuh"
#include "../common/fp_host_math.h"
#include "../common/ptx_primitives.cuh"
#include "../common/safetensors_json.h"

#include "strata_glimmer_lmhead_0kl_turbo.cuh"

#include "neutr_splines.cuh"
#include "strata_glimmer_ngram_sam.cuh"
#include "strata_glimmer_okc_spec.cuh"
#include "strata_glimmer_prefill_fast.cuh"
#include "strata_glimmer_frspec_wide.cuh"
#include "strata_glimmer_tma_fast.cuh"

namespace glimmer {

// Umbrella header preserving the single-include contract for all callers.
// Domain fragments live under engines/glimmer/dflash2/.
#include "dflash2/dflash2_core_ptx.cuh"
#include "dflash2/dflash2_gemm_kernels.cuh"
#include "dflash2/dflash2_lmhead_w2.cuh"
#include "dflash2/dflash2_ops_attn.cuh"
#include "dflash2/dflash2_selector_tree.cuh"
#include "dflash2/dflash2_engine.cuh"

}  // namespace glimmer
