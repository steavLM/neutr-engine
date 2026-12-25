// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_tp.cuh — Multi-GPU Tensor Parallelism (TP=2, TP=4)
//                         for Meta Muse Glimmer 1.5 (30B NVFP4 + DFlash-2 + ViT)
//                         on NVIDIA Blackwell (RTX 5090 sm_120a / GB10 sm_121a)
//
// Exact Architectural Sharding Geometry (0.000000 KL Lossless Parity):
//   H=6656, I=19968, H_q=32, H_kv=2, HD=128, V=202048
//   - Attention: Column-Parallel QKVGate -> Local 1-KV-Head SWA/Global FlashAttn
//                -> Row-Parallel O -> AllReduce (BEFORE post_attention_layernorm!)
//     * TP=2: H_q_local=16, H_kv_local=1 (Rank 0->KV0, Rank 1->KV1: ZERO KV replication!)
//     * TP=4: H_q_local=8,  H_kv_local=1 (Ranks 0,1->KV0; Ranks 2,3->KV1: 2x KV capacity!)
//   - Dense SwiGLU MLP: Column-Parallel GateUp -> Local SiLU*Mul
//                -> Global-amax Dynamic A4 s2 AllReduce-Max (bit-exact with TP=1!)
//                -> Row-Parallel Down -> AllReduce (BEFORE post_feedforward_layernorm!)
//   - Vocab-Parallel LM-Head: V=202048 sharded in 16-row tile multiples across ranks
//     * Greedy / DFlash-2 verify: 1-CTA AllReduce-Max-u64 (8B/tok!)
//     * Sampled / Full logits: coalesced scatter to Rank 0 [M, V]
//   - DFlash-2 Assistant: Replicated on Rank 0 (0.4 GiB, <0.2 ms draft, 0 inter-GPU sync)
//     * Residual h entering tap layers {1,13,25,37,49} is identical on Rank 0 -> 0 tap comm!
//     * M=16 linear & Tree-16 verify execute inside per-rank pre-captured CUDA Graphs!
//
// Zero-Spill & Multi-GPU Blackwell Engineering:
//   - Direct per-device opt-in SMEM prewarm (BOTH OBF=true and OBF=false!)
//   - Dynamic per-rank SM count (170 SMs on RTX 5090, clamped to n_work_tiles)
//   - 256-aligned act_i_nv.K_pad for TMA-2D scale tensormap on TP=4 (5120)
//   - 4-slot device-monotonic-counter P2P Push & Pinned Zero-Copy AllReduce
//     (100% CUDA-Graph capture & infinite replay safe, 0B register spills!)
// =============================================================================
#pragma once
#ifndef STRATA_GLIMMER_TP_CUH
#define STRATA_GLIMMER_TP_CUH

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "glimmer_config.h"
#include "glimmer_cabi.h"
#include "glimmer_wave8_cabi.h"
#include "glimmer_safetensors.h"
#include "strata_glimmer_nvfp4_tc.cuh"
#include "strata_glimmer_tma_fast.cuh"
#include "strata_glimmer_attn_kv.cuh"
#include "strata_glimmer_mixed_batch.cuh"
#include "strata_glimmer_dflash2.cuh"
#include "strata_glimmer_spec_devloop.cuh"
#include "strata_glimmer_streamk_gemm.cuh"
#include "strata_glimmer_pdl_attn.cuh"
#include "strata_glimmer_lmhead_argmax_fused.cuh"
#include "../common/neutr_orbital_tp_sync.cuh"

namespace glimmer_tp {

// Umbrella header preserving the single-include contract for all callers.
// Domain fragments live under engines/glimmer/tp/.
#include "tp/tp_collectives_comm.cuh"
#include "tp/tp_attn_kv.cuh"
#include "tp/tp_slice_workers.cuh"
#include "tp/tp_engine.cuh"

}  // namespace glimmer_tp

#endif  // STRATA_GLIMMER_TP_CUH
