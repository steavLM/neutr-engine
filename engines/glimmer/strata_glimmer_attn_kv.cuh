// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_glimmer_attn_kv.cuh — Meta Muse Glimmer 1.5 (30B NVFP4)
//   - Exact Norms (Unweighted, Centered +1, Non-Centered Final)
//   - Fused PostNorm + Residual Add + PreNorm (+ optional NVFP4 MLP Act Quant)
//   - QAT Hybrid KV Cache (Head-Grouped 16-Token Contiguous Superblocks):
//       * 39 SWA-2048 BF16 Ring-Buffer layers (78 MiB/slot for ANY ctx 1K..1M+)
//       * 13 Global NoPE NVFP4-Unit-Global-KV layers (3,744 B/tok = 3.66 GiB @ 1M)
//         plus optional BF16 debug mode for 0.0 KL parity testing
//       * CUDA VMM-KV 1M+ virtual reservation + on-demand 2 MiB physical mapping
//       * Continuous batching (up to 32 slots) + Host/GPU prefix-cache snap/restore
//   - Fused QK-Norm + NeoX RoPE/NoPE + Hybrid KV Store
//   - Ultra-Fast 16:1 GQA Blackwell Tensor Core (m16n8k16) FlashDecoding (M=1..16)
//     & FlashAttention-2 Prefill (M>16):
//       * Zero-conversion direct-FP16 MMA for NVFP4 KV (100% bit-exact e2m1*e4m3!)
//       * Zero-__syncthreads() 4-warp K-split inside M=1 decode CTAs
//       * Direct hardware PTX cvt.rn.satfinite.e2m1x2.f32 / cvt.rn.f16x2.e2m1x2 /
//         cvt.rn.f16x2.e4m3x2
//       * Fused Sigmoid Output Gate epilogue + 100% CUDA Graph Capture Safety +
//         optional Programmatic Dependent Launch (GLIMMER_ENABLE_PDL)
//
// Verified against:
//   - modeling_muse_glimmer.py, sglang_muse_glimmer.py
//   - Muse-Glimmer-1.5-30B-NVFP4/{config.json, qat_quantization_spec.json}
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#include <cuda_fp4.h>
#endif
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "glimmer_config.h"
#include "glimmer_device_profile.cuh"
#include "strata_vmm_kv.cuh"

namespace glimmer_attn {

// Umbrella header preserving the single-include contract for all callers.
// Domain fragments live under engines/glimmer/attn_kv/.
#include "attn_kv/attn_kv_ptx_cache.cuh"
#include "attn_kv/attn_kv_norms_store.cuh"
#include "attn_kv/attn_kv_flash_dispatch.cuh"

}  // namespace glimmer_attn
