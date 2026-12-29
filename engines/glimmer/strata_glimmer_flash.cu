// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_flash.cu — Muse Glimmer 1.5 Desktop CUDA Engine (sm_86..sm_121a)
//                           (`libstrata_glimmer_cuda.so`) for Meta Muse Glimmer 1.5
//                           (`Muse-Glimmer-1.5-30B-NVFP4` + DFlash-2 + 50L ViT-G/14)
//
// Assembles ALL 15 verified 0B-hot-spill Glimmer headers into one C ABI shared lib:
//   - strata_glimmer_nvfp4_tc.cuh     : Planar-P6/8 NVFP4 weights + prefill TC + Embed
//   - strata_glimmer_tma_fast.cuh     : 48-SM Persistent PersW4A16 + pre_f16_out fusion,
//                                       TMA-3stg Fused GateUp+SwiGLU + VarA-v8 Down + PDL
//   - strata_glimmer_attn_kv.cuh      : Fused Norm/Attn -> pre_f16_out, QK-Norm+NeoX/NoPE,
//                                       39 SWA-2048 BF16 + 13 Global NoPE NVFP4-unit/BF16 VMM-KV
//   - strata_glimmer_mixed_batch.cuh  : Device-built Ragged Batch & M=16 Tree-Masked Attention
//                                       with direct zero-copy `swa_stage_override`
//   - strata_glimmer_dflash2.cuh      : 5L DFlash-2 (BF16_TC + W4A16_FP16_TC + W2-202K + P6-Rescore-64)
//   - strata_glimmer_ngram_sam.cuh    : GPU N-Gram / Suffix Automaton + Shared SAM fallback
//   - strata_glimmer_okc_spec.cuh     : Unified Stateless Gumbel-Max ZE/MZE + OKC + Bilinear Tree-16
//   - strata_glimmer_spec_devloop.cuh : Conditional CUDA 13.0 WHILE+IF Zero-Host-Sync GPU DevLoop
//                                       + Overlapped s_ctx Context KV Stage/Join
//   - strata_glimmer_grace_spec.cuh   : Grace 20-Core NVLink-C2C Coherent Mailbox + 0-us Cancel Mask
//   - strata_glimmer_lm_cert_skip.cuh : :8086 DynCtx ASCII-First Shortlist + Cond-IF Fallback
//   - strata_glimmer_mix1_e8p.cuh     : :8086 Opt-in E8P / E8P+1b 2.125-3.125 bpw MLP Pack
//   - strata_glimmer_qsa.cuh          : :8086 Hierarchical VMM Query-Sparse Global Attention
//   - strata_glimmer_vit.cuh          : 50L ViT-G/14 with Eager + ScopedVitStage Batch Staging
//   - strata_glimmer_neutr_splines.cuh: Certified NeuTR splines (subnormal floor)
// =============================================================================

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "../common/strata_arch_macros.h"
#include "../common/strata_env.h"
#include "../common/strata_locality_domain_compat.cuh"
#include "../common/neutr_selective_kv_cert.h"
#include "../common/neutr_lossless_kv_codec.cuh"
#define NEUTR_GRAMMAR_MAILBOX_DEFINE_KERNELS
#include "../common/neutr_grammar_mailbox.cuh"
#include "glimmer_config.h"
#include "glimmer_hyperflash_policy.h"
#include "glimmer_cabi.h"
#include "glimmer_safetensors.h"
#include "glimmer_device_profile.cuh"
#include "strata_glimmer_nvfp4_tc.cuh"
#include "strata_glimmer_prefill_fast.cuh"
#include "strata_glimmer_tma_fast.cuh"
#include "strata_glimmer_attn_kv.cuh"
#include "strata_glimmer_hyperprefill.cuh"
#include "strata_glimmer_tc_flash_prefill.cuh"
#include "strata_glimmer_mixed_batch.cuh"
#include "strata_glimmer_cublaslt_nvfp4.cuh"       // RTX 5090 sm_120a opt-in NEUTR_SM120_CUBLASLT_MLP + shared NVFP4 helpers
#include "strata_glimmer_dflash2.cuh"
#include "strata_glimmer_ngram_sam.cuh"
#include "strata_glimmer_grace_spec.cuh"
#include "strata_glimmer_lm_cert_skip.cuh"
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
#include "strata_glimmer_mix1_e8p.cuh"
#include "strata_glimmer_qsa.cuh"
#endif
#include "strata_glimmer_vit.cuh"
#include "strata_glimmer_neutr_splines.cuh"
#include "strata_glimmer_okc_spec.cuh"
#include "strata_glimmer_cascade_df2.cuh"
#include "strata_glimmer_hyperflash.cuh"
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
#include "strata_glimmer_qsa_4m.cuh"
#include "strata_glimmer_nope_gist.cuh"
#include "strata_glimmer_narmer_orbital.cuh"
#endif
#include "strata_glimmer_spec_devloop.cuh"
#include "strata_glimmer_tp.cuh"

// Wave 8 Hardened Production Suite (6/6 Dual-Model Adversarial Verified)
#include "strata_glimmer_streamk_gemm.cuh"
#include "strata_glimmer_pdl_attn.cuh"
#include "strata_glimmer_lm_unified.cuh"
#include "strata_glimmer_warp_pda.cuh"
#include "strata_glimmer_warppda_graph.cuh"
#include "strata_glimmer_tree64_spec.cuh"
#include "strata_glimmer_df2_online_head.cuh"
#include "strata_glimmer_chunked_batch.cuh"
#include "strata_glimmer_penalties.cuh"
#include "strata_glimmer_mmap_brain.cuh"
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
#include "strata_glimmer_turboquant_kv.cuh"
#include "strata_glimmer_lexhash_qsa.cuh"
#include "strata_glimmer_thought_gate.cuh"
#endif

// Wave 9 Cold-Prose Accelerator & OmniTrie-64 Phase-2 Integration
#include "strata_glimmer_wave9_coldprose.cuh"

// Wave 10 Zero-Logit-Spill Accelerators
#include "strata_glimmer_lmhead_argmax_fused.cuh"
#include "strata_glimmer_lmhead_0kl_turbo.cuh"
#include "strata_glimmer_hyperlmhead.cuh"

#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
// Wave 11 (:8086 Superluminal ONLY) MFlashKV 4 KiB Paged KV + Lookahead + EXL3 Primitives
#include "strata_mflash_kv.cuh"

// Opt-In (:8086 Superluminal ONLY) KIVI-INT2-g64 & keepkv 20/80 L51 +v_t Runtime Pool
#include "strata_glimmer_kivi2_runtime.cuh"

// Opt-In (:8086 Superluminal ONLY) Glimmer-PHOTON Phase 1 (`GHF1`, 0 B when unloaded)
#include "strata_glimmer_photon.cuh"

// Opt-In (:8086 Superluminal ONLY) ORB2 ViT/JEPA BF16 Embedding Splice (`k_glimmer_orb2_splice_bf16`)
#include "strata_glimmer_orb2_splice.cuh"

// Opt-In (:8086 Superluminal ONLY) Certified Selective Global-KV Attention (`--selective-kv`)
#include "strata_glimmer_selective_kv.cuh"

static_assert(sizeof(GlimmerWave11MFlashConfig) == sizeof(glimmer_mflash::GlimmerWave11MFlashConfig),
              "Wave 11 MFlashConfig C-ABI size mismatch");
static_assert(sizeof(GlimmerWave11Telemetry) == sizeof(glimmer_mflash::GlimmerWave11Telemetry),
              "Wave 11 Telemetry C-ABI size mismatch");
static_assert(offsetof(GlimmerWave11MFlashConfig, tier_commit_hash) ==
                  offsetof(glimmer_mflash::GlimmerWave11MFlashConfig, tier_commit_hash),
              "Wave 11 MFlashConfig tier_commit_hash offset mismatch");
static_assert(offsetof(GlimmerWave11Telemetry, unsafe_excess_total) ==
                  offsetof(glimmer_mflash::GlimmerWave11Telemetry, unsafe_excess_total),
              "Wave 11 Telemetry unsafe_excess_total offset mismatch");
static_assert(offsetof(GlimmerWave11Telemetry, pool_resident_pages) ==
                  offsetof(glimmer_mflash::GlimmerWave11Telemetry, pool_resident_pages),
              "Wave 11 Telemetry pool_resident_pages offset mismatch");
#endif  // STRATA_ENABLE_SUPERLUMINAL_ENABLED

static_assert(sizeof(GlimmerWave8TopLogprobsResult) == sizeof(glimmer_penalties::GlimmerTopLogprobsResult),
              "Wave 8 TopLogprobsResult C-ABI size mismatch");
static_assert(sizeof(GlimmerWave8SlotPenaltyConfig) == sizeof(glimmer_penalties::GlimmerSlotPenaltyConfig),
              "Wave 8 SlotPenaltyConfig C-ABI size mismatch");
static_assert(GLIMMER_W8_WARP_PDA_TABLE_BYTES == sizeof(glimmer_warp_pda::WarpPdaTable),
              "Wave 8 WarpPdaTable C-ABI size mismatch");
static_assert(sizeof(GlimmerKvCodecStats) == sizeof(neutr_kv_codec::CodecStats),
              "GlimmerKvCodecStats C-ABI size mismatch");
static_assert(offsetof(GlimmerKvCodecStats, encode_calls) ==
                  offsetof(neutr_kv_codec::CodecStats, encode_calls),
              "GlimmerKvCodecStats.encode_calls offset mismatch");
static_assert(offsetof(GlimmerKvCodecStats, decode_ms_total) ==
                  offsetof(neutr_kv_codec::CodecStats, decode_ms_total),
              "GlimmerKvCodecStats.decode_ms_total offset mismatch");
static_assert(sizeof(GlimmerAsyncGrammarStats) == sizeof(neutr_grammar::NeutrGmStatsPod),
              "GlimmerAsyncGrammarStats C-ABI size mismatch");
static_assert(offsetof(GlimmerAsyncGrammarStats, req_epoch) ==
                  offsetof(neutr_grammar::NeutrGmStatsPod, req_epoch),
              "GlimmerAsyncGrammarStats.req_epoch offset mismatch");
static_assert(offsetof(GlimmerAsyncGrammarStats, gpu_wait_ns_total) ==
                  offsetof(neutr_grammar::NeutrGmStatsPod, gpu_wait_ns_total),
              "GlimmerAsyncGrammarStats.gpu_wait_ns_total offset mismatch");


// =============================================================================
// Modular Single-TU Subsystem Includes (strict dependency order)
// NOTE: Kept as a single CUDA device TU because 42 Glimmer `.cuh` headers
// define non-template `__global__` kernels and `engines/common/neutr_splines.cuh`
// defines non-extern `__constant__ c_spline_meta` (multi-TU split deferred).
// =============================================================================
#include "glimmer_flash_kernels.cuh"
#include "glimmer_flash_wave8_rt.cuh"
#include "glimmer_flash_internal.cuh"
#include "glimmer_flash_handle_state.cuh"
#include "glimmer_flash_forward.cuh"
#include "glimmer_flash_callbacks.cuh"
#include "glimmer_flash_cabi_lifecycle.cuh"
#include "glimmer_flash_cabi_decode.cuh"
#include "glimmer_flash_cabi_ops.cuh"
