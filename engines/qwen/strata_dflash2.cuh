// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_dflash2.cuh — Native Parallel DFlash2 Block-Diffusion Speculative Drafter
//
// Implements incoai/Qwen3.8-Flash-Next-DFlash2 (block_size=8, K=7 parallel drafts,
// 5 non-causal sliding-window attention layers + 2-tap grouped dynamic convolutions
// + rank-256 16x16 candidate path selector) natively inside NeuTR Strata!
//
// Key design properties:
//   1. Loads HuggingFace BF16 model.safetensors + config.json directly and quantizes
//      the 5-layer linear backbone + fc + selector hidden_proj on-GPU to symmetric
//      block-128 INT8 (Q8_128, cos=0.998 vs BF16, ~461 MiB vs 908 MiB BF16).
//      Runs 128-bit coalesced __dp4a kernels at ~220 GB/s (~2.05 ms backbone for K=3,
//      ~2.40 ms for K=7) with 0/0 register spills on both sm_80 and sm_121a.
//   2. 100% CUDA-Graph capturable draft (`exec_draft[k]`) and KV-inject (`exec_inject[m]`)
//      with race-free value-passing scalar setters (`k_df2_set_i32*`).
//   3. 100% NeuTR certified-spline compliant (`df2_eval_rsqrt_folded`, `eval_silu`,
//      `eval_exp_neg`) preserving `unsafe_excess == 0.000000` across all rounds.
//   4. Uses target model's exact W4A32 `kMaxVerifyM = 8` verify & rollback,
//      achieving 100% lossless greedy parity (1024/1024) for all K = 1..7.
// =============================================================================

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif
#ifdef __GLIBC__
#include <malloc.h>
#endif

#include "strata_gpu_compat.cuh"
#include "strata_token_select.cuh"
#include "../common/dflash2_core.cuh"
#include "../common/fp_host_math.h"
#include "../common/safetensors_json.h"

#ifdef STRATA_CUDA_ONLY
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#endif
#include "strata_sampled_spec_turbo.cuh"

namespace strata {

static constexpr int32_t kDf2MaxLayers     = 8;
static constexpr int32_t kDf2MaxExtract    = 8;
static constexpr int32_t kDf2MaxBlock      = 16;  // [M9-A3] native block_size <= 16 (K <= 15) DFlash2 runtime readiness
static constexpr int32_t kDf2MaxTreeBranches = 4; // [M9-A3] up to 4 branches (main + alt0 + alt1 + alt2)
static constexpr int32_t kDf2MaxBatchSlots = 36;  // [Galaxy G3.1] lazy per-slot DFlash2 SWA KV pool cap (B=32+4 headroom)
static constexpr int32_t kDf2MaxBatchB     = 32;  // [Galaxy G3.1] max concurrent batch slots per DFlash2 draft round
static constexpr int32_t kDf2MaxBatchM     = 128; // [Galaxy G3.1] max total rows per DFlash2 draft/inject round (B*(K+1) <= 128)
static constexpr int32_t kDf2MaxDraftM     = 112; // [Galaxy G3.1] max draft rows per round (B*K <= 112: B<=32 K<=3, B<=16 K<=7!)
static constexpr int32_t kDf2Stage1TopK    = 16;  // Stage-1 per-CTA top-k (256 strided CTAs x 16 = 4,096 cands)
static constexpr int32_t kDf2MaxTopK       = kSpecMaxQSupport;  // Wave 2A: 64-cand NVFP4 rescore + exact q support
static constexpr int32_t kDf2InjBuckets    = 12;  // [Galaxy G3.1] CUDA-graphed ragged KV-inject buckets {1,2,4,8,12,16,24,32,48,64,96,128}
// [W6-A] Dynamic +1,024 conversation-row exact shortlist injection (768 prompt + 256 live decode headroom)
static constexpr int32_t kDf2DynCtxMax       = 1024;
static constexpr int32_t kDf2DynCtxPromptMax = 768;
static constexpr int32_t kDf2DynSmemH        = 4096;
// [W15-A] GQA-4 SMEM-Tiled Split-KV DFlash2 Attention (0.0 KL lossless, 100% certified-spline compliant)
static constexpr int32_t kDf2AttnMaxSplits           = 8;
static constexpr int32_t kDf2AttnMaxSingleSplits     = 32;  // [v15] B=1: 128 CTAs on 170 SMs (nh=16), 64 tok/CTA at swa=2048
static constexpr int32_t kDf2AttnMaxSplitM           = (64 > (kDf2MaxBlock * 4)) ? 64 : (kDf2MaxBlock * 4);
static constexpr int32_t kDf2AttnMaxBatchSplitSlots  = kDf2AttnMaxSplitM * kDf2AttnMaxSplits;
static constexpr int32_t kDf2AttnMaxSingleSplitSlots = kDf2MaxBlock * kDf2AttnMaxSingleSplits;

// [M9-A3] 4-Branch (main + alt0 + alt1 + alt2) 32-bit tas_raw packing helpers for S <= 16!
// 100% BIT-IDENTICAL to Wave 8B `st_tree_pack_tas` for <= 2 alt branches (tas2 == 0, S <= 16):
//   bits  0.. 3: tas0 (alt0 start slot in 1..15, 0 = no tree)
//   bits  4.. 7: tas2 (alt2 start slot in 1..15, 0 = <= 2 alt branches)
//   bits  8..11: tas1 (alt1 start slot in 1..15, 0 = <= 1 alt branch)
//   bits 12..15: tap2 (alt2 parent slot on main, tap1 <= tap2 < tas0)
//   bits 16..19: tap0 (alt0 parent slot on main, 0 <= tap0 < tas0)
//   bits 20..23: reserved (0)
//   bits 24..27: tap1 (alt1 parent slot on main, tap0 <= tap1 < tas0)
//   bits 28..31: reserved (0; bit 31 always 0 -> tas_raw > 0 iff tas0 > 0)
#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
static inline
#endif
int32_t st_tree_pack_tas4(
    int32_t tas0, int32_t tap0,
    int32_t tas1 = 0, int32_t tap1 = 0,
    int32_t tas2 = 0, int32_t tap2 = 0) {
  if (tas0 <= 0 || tas0 > 15 || tap0 < 0 || tap0 >= tas0) return 0;
  int32_t v = (tas0 & 0xF) | ((tap0 & 0xF) << 16);
  if (tas1 > tas0 && tas1 <= 15 && tap1 >= tap0 && tap1 < tas0) {
    v |= ((tas1 & 0xF) << 8) | ((tap1 & 0xF) << 24);
    if (tas2 > tas1 && tas2 <= 15 && tap2 >= tap1 && tap2 < tas0) {
      v |= ((tas2 & 0xF) << 4) | ((tap2 & 0xF) << 12);
    }
  }
  return v;
}

#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
static inline
#endif
void st_tree_unpack_tas4(
    int32_t tas_raw, int32_t sb,
    int32_t* tas0_out, int32_t* tap0_out,
    int32_t* tas1_out, int32_t* tap1_out,
    int32_t* tas2_out, int32_t* tap2_out) {
  const int32_t t0 = tas_raw & 0xF;
  const int32_t p0 = (tas_raw >> 16) & 0xF;
  if (t0 > 0 && t0 < sb && p0 < t0) {
    *tas0_out = t0;
    *tap0_out = p0;
    const int32_t t1 = (tas_raw >> 8) & 0xF;
    const int32_t p1 = (tas_raw >> 24) & 0xF;
    if (t1 > t0 && t1 < sb && p1 >= p0 && p1 < t0) {
      *tas1_out = t1;
      *tap1_out = p1;
      const int32_t t2 = (tas_raw >> 4) & 0xF;
      const int32_t p2 = (tas_raw >> 12) & 0xF;
      if (t2 > t1 && t2 < sb && p2 >= p1 && p2 < t0) {
        *tas2_out = t2;
        *tap2_out = p2;
      } else {
        *tas2_out = 0;
        *tap2_out = 0;
      }
    } else {
      *tas1_out = 0;
      *tap1_out = 0;
      *tas2_out = 0;
      *tap2_out = 0;
    }
  } else {
    *tas0_out = 0;
    *tap0_out = 0;
    *tas1_out = 0;
    *tap1_out = 0;
    *tas2_out = 0;
    *tap2_out = 0;
  }
}

#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
static inline
#endif
bool st_tree_slot_branch4(
    int32_t tas_raw, int32_t s,
    int32_t* out_tas, int32_t* out_tap,
    int32_t* out_branch_id = nullptr) {
  const int32_t t0 = tas_raw & 0xF;
  const int32_t p0 = (tas_raw >> 16) & 0xF;
  if (t0 > 0 && p0 < t0 && s >= t0) {
    const int32_t t1 = (tas_raw >> 8) & 0xF;
    const int32_t p1 = (tas_raw >> 24) & 0xF;
    if (t1 > t0 && p1 >= p0 && p1 < t0 && s >= t1) {
      const int32_t t2 = (tas_raw >> 4) & 0xF;
      const int32_t p2 = (tas_raw >> 12) & 0xF;
      if (t2 > t1 && p2 >= p1 && p2 < t0 && s >= t2) {
        *out_tas = t2;
        *out_tap = p2;
        if (out_branch_id) *out_branch_id = 3;
        return true;
      }
      *out_tas = t1;
      *out_tap = p1;
      if (out_branch_id) *out_branch_id = 2;
      return true;
    }
    *out_tas = t0;
    *out_tap = p0;
    if (out_branch_id) *out_branch_id = 1;
    return true;
  }
  *out_tas = 0;
  *out_tap = 0;
  if (out_branch_id) *out_branch_id = 0;
  return false;
}

static inline int32_t df2_tree_max_branches() {
  static const int32_t max_br = []() -> int32_t {
    const char* no_mb = getenv("STRATA_NO_MULTIBRANCH_TREE");
    if (no_mb && atoi(no_mb) != 0) return 2;
    const char* no4 = getenv("STRATA_NO_TREE4");
    const bool kill4 = (no4 && atoi(no4) != 0);
    const char* ev = getenv("STRATA_TREE_BRANCHES");
    if (ev && ev[0]) {
      int32_t b = atoi(ev);
      if (b < 1) b = 1;
      if (b > kDf2MaxTreeBranches) b = kDf2MaxTreeBranches;
      if (kill4 && b > 3) b = 3;
#ifndef STRATA_HAS_TREE4_KERNEL
      if (b > 3) b = 3;  // Guard until strata_qwen38_flash.cu st_tree_* 4-branch hook is merged
#endif
      return b;
    }
#ifdef STRATA_HAS_TREE4_KERNEL
    return kill4 ? 3 : 4;
#else
    return 3;  // Wave 8B default (main + alt0 + alt1); auto-enables 4 once STRATA_HAS_TREE4_KERNEL is defined!
#endif
  }();
  return max_br;
}

static inline bool df2_sl12_enabled() {
  static const bool en = []() {
    const char* ev = getenv("STRATA_NO_L12_PROBE");
    return !(ev && atoi(ev) != 0);
  }();
  return en;
}

static inline bool df2_overlap_draft_enabled() {
  static const int env_ov = []() {
    const char* no_ovl = getenv("STRATA_NO_OVERLAP_DRAFT");
    if (no_ovl && atoi(no_ovl) != 0) return 0;
    const char* no_df2_ovl = getenv("STRATA_NO_DF2_OVERLAP");
    if (no_df2_ovl && atoi(no_df2_ovl) != 0) return 0;
    const char* ev = getenv("STRATA_OVERLAP_DRAFT");
    if (ev && ev[0]) return (atoi(ev) != 0) ? 1 : 0;
    return -1;
  }();
  if (env_ov >= 0) return env_ov != 0;
#ifndef STRATA_HIP_AMD
  return strata_qwen_effective_num_sms() >= 80;
#else
  return false;
#endif
}

static inline bool df2_lm_ef_enabled() {
  static const bool en = []() {
    const char* ev = getenv("STRATA_NO_DF2_LM_EF");
    return !(ev && atoi(ev) != 0);
  }();
  return en;
}

static inline uint8_t df2_lm_moe_ef_flag() {
  static const uint8_t f = []() -> uint8_t {
    if (strata_no_moe_evict_first()) return 0u;
    if (const char* ev = getenv("STRATA_DF2_LM_EF"); ev && ev[0]) return (atoi(ev) != 0) ? 1u : 0u;
    return 1u;  // [v15] default 256B-safe L2::evict_first (protects 96 MiB L2 for DF2 KV + Target L36-39); STRATA_DF2_LM_EF=0 restores plain
  }();
  return f;
}

static inline int df2_lm_kstep_pref() {
  static const int ks = []() -> int {
    if (const char* ev = getenv("STRATA_DF2_LM_KSTEP"); ev && ev[0]) {
      return (atoi(ev) == 2) ? 2 : 4;
    }
    return 4;
  }();
  return ks;
}

static inline int df2_lm_carveout_pref() {
  static const int c = []() -> int {
    if (const char* ev = getenv("STRATA_DF2_LM_CARVEOUT"); ev && ev[0]) {
      const int v = atoi(ev);
      if (v < 0) return -1;
      return (v > 100) ? 100 : v;
    }
    return -1;  // CUDA default (avoid forcing carveout=100, preserving L1 for __ldg s_as/x_h)
  }();
  return c;
}

static inline bool df2_lm_fuse_topk_enabled() {
  static const bool en = []() {
    if (const char* ev = getenv("STRATA_DF2_LM_FUSE_TOPK"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return en;
}

static inline int df2_lm_fuse_ctas_pref() {
  static const int c = []() -> int {
    if (const char* ev = getenv("STRATA_DF2_LM_FUSE_CTAS"); ev && ev[0]) {
      const int v = atoi(ev);
      if (v <= 0) return 0;
      return (v > 512) ? 512 : v;
    }
    return 0;  // auto: min(gx, (k_step == 4 ? 2 : 3) * num_sms), capped at 512
  }();
  return c;
}

static inline bool df2_fuse_f16_h_enabled() {
  static const bool en = []() {
    if (const char* ev = getenv("STRATA_DF2_FUSE_F16_H"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return en;
}

static inline bool df2_fast_swiglu_enabled() {
  static const bool en = []() {
    if (const char* ev = getenv("STRATA_DF2_FAST_SWIGLU"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return en;
}

static inline bool df2_fast_walk_enabled() {
  static const bool en = []() {
    if (const char* ev = getenv("STRATA_DF2_FAST_WALK"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return en;
}

static inline bool df2_lm_fuse_s2_enabled() {
  static const bool en = []() {
    if (const char* ev = getenv("STRATA_DF2_FUSE_S2"); ev && ev[0]) return atoi(ev) != 0;
    return false;  // V15.1: live 5090 A/B showed FUSE_S2=0 beats 1 by -0.515 ms/r on draft
  }();
  return en;
}

static inline bool df2_s2_hdr_enabled() {
  static const bool en = []() {
    if (const char* ev = getenv("STRATA_DF2_S2_HDR"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return en;
}

static inline bool df2_attn_r16_enabled() {
  static const bool en = []() {
    if (const char* ev = getenv("STRATA_DF2_ATTN_R16"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return en;
}

static inline bool df2_par_wcand_enabled() {
  static const bool en = []() {
    if (const char* ev = getenv("STRATA_DF2_PAR_WCAND"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return en;
}

static inline bool df2_fast_attn_red_enabled() {
  static const bool en = []() {
    if (const char* ev = getenv("STRATA_DF2_FAST_ATTN_RED"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return en;
}

static inline bool df2_fuse_conv_norm_enabled() {
  static const bool en = []() {
    if (const char* ev = getenv("STRATA_DF2_FUSE_CONV_NORM"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return en;
}

static inline bool df2_fuse_qrope_kv_enabled() {
  static const bool en = []() {
    if (const char* ev = getenv("STRATA_DF2_FUSE_QROPE_KV"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return en;
}

static inline bool df2_seq_cal_enabled() {
  static const bool en = []() {
    if (const char* ev = getenv("STRATA_DF2_SEQ_CAL"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return en;
}

// [v15.8] -1=auto (enabled iff draft_k > 7), 0=force off, 1=force on.
static inline int32_t df2_seq_s12_mode() {
  static const int32_t mode = []() -> int32_t {
    if (const char* ev = getenv("STRATA_DF2_SEQ_S12"); ev && ev[0]) return (atoi(ev) != 0) ? 1 : 0;
    return -1;
  }();
  return mode;
}

// [v17-B1] Zero-GDN-change K=7 wide tree in S=12/S=16 (STRATA_WIDE_TREE_S16=0|1, default 1 when K<=7 && tree_mode>0).
static inline bool df2_wide_tree_s16_enabled() {
  static const bool en = []() {
    if (const char* ev = getenv("STRATA_WIDE_TREE_S16"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return en;
}

// [v17-A1] Copy Hop-1 intra-layer FP16 d_b_tmp_k/v[0..K-1] into d_ovl_kc/vc for Hop-2 self-KV attention (default 0 for A/B).
static inline bool df2_hop2_selfkv_enabled() {
  static const bool en = []() {
    if (const char* ev = getenv("STRATA_DF2_HOP2_SELFKV"); ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return en;
}

static inline bool df2_dr_p6_enabled() {
  static const bool en = []() {
    if (const char* ev = getenv("STRATA_DF2_DR_P6"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return en;
}

static inline bool df2_dyn_ctx_enabled() {
  static const bool en = []() {
    if (const char* ev = getenv("STRATA_NO_DF2_DYN_CTX"); ev && ev[0] && atoi(ev) != 0) return false;
    if (const char* ev = getenv("STRATA_DF2_DYN_CTX"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return en;
}

static inline bool df2_fast_attn_enabled() {
  static const bool en = []() {
    const char* ev = getenv("STRATA_NO_DF2_FAST_ATTN");
    return !(ev && atoi(ev) != 0);
  }();
  return en;
}

// [v17.3] Tensor-Core FlashAttention-2 Split-KV GQA-4 attention for DFlash2 (sm_80+, 0 spills, 0 LDGSTS, 0.0 KL!).
static inline bool df2_tc_attn_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool en = []() {
    if (!df2_fast_attn_enabled()) return false;
    if (const char* ev = getenv("STRATA_DF2_TC_ATTN"); ev && ev[0]) {
      return (atoi(ev) != 0) && (strata_cuda_cc_major_minor() >= 80);
    }
    return strata_cuda_cc_major_minor() >= 80;
  }();
  return en;
#else
  return false;
#endif
}

// [v17.3] Programmatic Dependent Launch (PDL) chain across DFlash2 backbone/attention/lm_head/selector (Blackwell PDL hardware only).
static inline bool df2_pdl_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* no_ev = getenv("STRATA_NO_PDL"); no_ev && atoi(no_ev) != 0) return false;
    if (!strata_pdl_hw_supported()) return false;
    if (const char* ev = getenv("STRATA_DF2_PDL"); ev && ev[0]) return atoi(ev) != 0;
    return true;
  }();
  return on;
#else
  return false;
#endif
}

static inline bool df2_rescore_qtype_supported(int32_t qtype) {
  return (qtype == GGML_NVFP4 || qtype == GGML_Q8_0 || qtype == GGML_Q8_P ||
          qtype == GGML_F16 || qtype == GGML_BF16 || qtype == GGML_F32);
}

// [v16] Fused DF2 5-layer backbone gate+up+SwiGLU -> FP16 kernel (default 0 on 5090: +74 us/r slower; override =1).
static inline bool df2_fuse_gate_up_swiglu_enabled() {
  static const bool en = []() {
#ifdef STRATA_HIP_AMD
    return false;
#else
    const char* ev = getenv("STRATA_DF2_FUSE_GATE_UP_SWIGLU");
    if (!ev || !ev[0]) return false;
    return atoi(ev) != 0;
#endif
  }();
  return en;
}

struct DFlash2Config {
  int32_t n_layers = 0;
  int32_t n_extract = 0;
  int32_t extract_layers[kDf2MaxExtract]{};
  int32_t hidden = 0;
  int32_t intermediate = 0;
  int32_t heads = 0;
  int32_t kv_heads = 0;
  int32_t head_dim = 0;
  int32_t rotary_dim = 0;
  int32_t sliding_window = 2048;
  int32_t block_size = 8;
  int32_t mask_token_id = 248077;
  int32_t conv_kernel = 2;
  int32_t conv_group_size = 16;
  int32_t selector_rank = 256;
  int32_t selector_top_k = 16;
  int32_t rescore_top_k = 64;   // Wave 2A: W2 shortlist -> exact NVFP4 rescore width before top-16 selector!
  int32_t q_stage2_k = kDf2MaxTopK;  // [v15] decoupled sampled q support width (default 64; selector stays at selector_top_k=16)
  int32_t vocab = 248320;
  float eps = 1e-6f;
  float rope_theta = 10000.0f;
  bool is_causal = false;
  bool tap_attn_mix = false;  // Qwen4-35B-A3B-Dflash2 (SGLang PR #55182): tap attn_hyper_connection.mix at target_layer_id+1!
};

#ifdef STRATA_GPU

// -----------------------------------------------------------------------------
// DFlash2 GPU Kernels (100% certified-spline compliant, 220 GB/s Q8_128 __dp4a!)
// -----------------------------------------------------------------------------

// Tap completed target layer 4-stream HC residual -> mean(dim=-2) into d_feat_buf[m, slot, H]
__global__ __launch_bounds__(256)
void k_df2_tap_hc_mean(
    const float* __restrict__ res_f32,
    const __nv_bfloat16* __restrict__ res_bf16,
    float* __restrict__ dst_feat,
    int32_t M, int32_t slot, int32_t n_extract, int32_t H, int32_t hc) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int m = blockIdx.y;
  if (c >= H || m >= M) return;
  float acc = 0.0f;
  const size_t base = static_cast<size_t>(m) * (static_cast<size_t>(hc) * H);
  if (res_bf16 != nullptr) {
    #pragma unroll 4
    for (int s = 0; s < hc; ++s) {
      acc += __bfloat162float(__ldg(res_bf16 + base + static_cast<size_t>(s) * H + c));
    }
  } else {
    #pragma unroll 4
    for (int s = 0; s < hc; ++s) {
      acc += __ldg(res_f32 + base + static_cast<size_t>(s) * H + c);
    }
  }
  dst_feat[(static_cast<size_t>(m) * n_extract + slot) * H + c] = acc * (1.0f / static_cast<float>(hc));
}

// Tap single-stream [M, H] FP32 attn_hyper_connection.mix output (d_mixed) -> d_feat_buf[m, slot, H]
__global__ __launch_bounds__(256)
void k_df2_tap_f32(
    const float* __restrict__ src_f32,
    float* __restrict__ dst_feat,
    int32_t M, int32_t slot, int32_t n_extract, int32_t H) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int m = blockIdx.y;
  if (c >= H || m >= M) return;
  dst_feat[(static_cast<size_t>(m) * n_extract + slot) * H + c] =
      __ldg(src_f32 + static_cast<size_t>(m) * H + c);
}

// Tap single-stream [M, H] BF16 attn_hyper_connection.mix output (d_mixed) -> d_feat_buf[m, slot, H]
__global__ __launch_bounds__(256)
void k_df2_tap_bf16(
    const __nv_bfloat16* __restrict__ src_bf16,
    float* __restrict__ dst_feat,
    int32_t M, int32_t slot, int32_t n_extract, int32_t H) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int m = blockIdx.y;
  if (c >= H || m >= M) return;
  dst_feat[(static_cast<size_t>(m) * n_extract + slot) * H + c] =
      __bfloat162float(__ldg(src_bf16 + static_cast<size_t>(m) * H + c));
}

#ifndef STRATA_HIP_AMD
// [W8-B] Tensor-wide absmax + uniform-s2 BF16 -> NVFP4 quantizer for 100% bit-exact Planar-P6 (4.375 bpw)
__global__ __launch_bounds__(256)
void k_df2_bf16_amax(const uint16_t* __restrict__ src_bf16, size_t n_elems, unsigned int* __restrict__ d_amax_u32) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
  float amax = 0.0f;
  for (size_t i = tid; i < n_elems; i += stride) {
    const float av = fabsf(bf16_bits_to_fp32(__ldg(src_bf16 + i)));
    if (isfinite(av) && av > amax) amax = av;
  }
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
  __shared__ float s_wmax[8];
  if (lane == 0) s_wmax[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? s_wmax[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (lane == 0 && v > 0.0f) atomicMax(d_amax_u32, __float_as_uint(v));
  }
}

__global__ __launch_bounds__(256)
void k_df2_quant_bf16_to_nvfp4_uniform_s2(
    const uint16_t* __restrict__ src_bf16, uint8_t* __restrict__ dst_nvfp4,
    int32_t rows, int32_t cols, int32_t dst_row_bytes,
    const unsigned int* __restrict__ d_amax_u32) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const uint16_t* row = src_bf16 + static_cast<size_t>(r) * cols;
  uint8_t* dst_row = dst_nvfp4 + static_cast<size_t>(r) * dst_row_bytes;
  uint8_t* dst_sc = dst_row + nvfp4_scale_off(cols);
  float* dst_s2 = reinterpret_cast<float*>(dst_row + nvfp4_s2_off(cols));

  const float amax = __uint_as_float(*d_amax_u32);
  const float s2 = (amax > 0.0f) ? (amax * (1.0f / (6.0f * 448.0f))) : 0.0f;
  const float inv_s2 = (amax > 0.0f) ? ((6.0f * 448.0f) / amax) : 0.0f;
  if (tid == 0) *dst_s2 = s2;

  const int nb16 = cols >> 4;
  const int hw = tid >> 4;
  const int l16 = tid & 15;
  for (int b0 = 0; b0 < nb16; b0 += 16) {
    const int b16 = b0 + hw;
    const bool ok = (b16 < nb16);
    const float v = ok ? bf16_bits_to_fp32(__ldg(row + (b16 << 4) + l16)) : 0.0f;
    float bmax = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, off));
    uint8_t sc8 = ok ? float_to_fp8_e4m3_dev(bmax * (1.0f / 6.0f) * inv_s2) : 0u;
    const float sc_q = fp8_e4m3_to_fp32(sc8);
    const float inv_blk = (sc_q > 0.0f) ? (inv_s2 / sc_q) : 0.0f;
    if (ok && sc8 == 0u) sc8 = 0x40u;  // exact-zero block: 0 * 2.0 * s2 == 0.0, stays inside P6 6-bit scale span
    const float vs = v * inv_blk;
    const float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
    if (ok) {
      if ((l16 & 1) == 0) dst_row[(b16 << 3) + (l16 >> 1)] = float2_to_fp4x2_dev(vs, vs_hi);
      if (l16 == 0) dst_sc[b16] = sc8;
    }
  }
}
#endif

// On-load BF16 -> symmetric block-128 INT8 (Q8_128) weight quantizer (grid=(rows, cols/128), 128 thr)
__global__ __launch_bounds__(128)
void k_df2_quant_bf16_to_q8_128(
    const uint16_t* __restrict__ src_bf16,
    int8_t* __restrict__ dst_q,
    __half* __restrict__ dst_sc,
    int32_t rows, int32_t cols) {
  const int r = blockIdx.x;
  const int blk = blockIdx.y;
  if (r >= rows) return;
  const int tid = threadIdx.x;  // 0..127
  const size_t idx = static_cast<size_t>(r) * cols + static_cast<size_t>(blk) * 128 + tid;
  const float v = bf16_bits_to_fp32(__ldg(src_bf16 + idx));
  float am = fabsf(v);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
  __shared__ float sm[4];
  if ((tid & 31) == 0) sm[tid >> 5] = am;
  __syncthreads();
  const float bmax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
  const float sc_raw = (bmax > 0.0f) ? (bmax * (1.0f / 127.0f)) : 0.0f;
  const __half sc_h = __float2half_rn(sc_raw);
  const float sc_q = __half2float(sc_h);
  const float inv = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
  const int q = __float2int_rn(fminf(fmaxf(v * inv, -127.0f), 127.0f));
  dst_q[idx] = static_cast<int8_t>(q);
  if (tid == 0) dst_sc[static_cast<size_t>(r) * (cols >> 7) + blk] = sc_h;
}

// Clamped FP32 -> FP16 activation conversion for DFlash2 NVFP4 W4A16 MMA (0 Inf/NaN even on large residuals!)
__global__ __launch_bounds__(256)
void k_df2_f32_to_fp16_clamped(const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {
  const int64_t i4 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t n4 = n >> 2;
  if (i4 < n4) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(src) + i4);
    __half2* d2 = reinterpret_cast<__half2*>(dst) + (i4 << 1);
    d2[0] = __floats2half2_rn(fminf(fmaxf(v.x, -65000.0f), 65000.0f), fminf(fmaxf(v.y, -65000.0f), 65000.0f));
    d2[1] = __floats2half2_rn(fminf(fmaxf(v.z, -65000.0f), 65000.0f), fminf(fmaxf(v.w, -65000.0f), 65000.0f));
  }
}

#ifndef STRATA_HIP_AMD
// Double-buffered NVFP4 lm_head MMA reading pre-converted FP16 activations x_h.
// K_STEP=4 (NT<=2: 41.6/45.8 KiB static SMEM <= 48 KiB, 2 CTAs/SM <= 100 KiB) loads 128B full cache lines
// and halves barriers vs K_STEP=2 (NT>=3: 27.5..31.9 KiB static SMEM, 3 CTAs/SM).
// Optional 256B-safe L2::evict_first via moe_ef=1 (default 0 = plain cp.async.cg.L2::256B).
template <int NT, bool P6 = false, int K_STEP = 2>
__global__ __launch_bounds__(256, (K_STEP == 4) ? 2 : 3)
void k_df2_lm_head_nvfp4_f16in_ef(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    const __half* __restrict__ x_h, int32_t M, float* __restrict__ y, float scale,
    float us2 = 0.0f, uint8_t p6_bo = 0u, uint8_t moe_ef = 0u) {
  static_assert(K_STEP == 2 || K_STEP == 4, "K_STEP must be 2 or 4");
  static_assert(K_STEP == 2 || NT <= 2, "K_STEP=4 exceeds 48 KiB static SMEM for NT >= 3");
  constexpr int M_TILE  = NT * 8;
  constexpr int R_CTA   = 128;
  constexpr int NTHR    = 256;
  constexpr int AQ_ROW  = K_STEP * 32;       // 64 B (K_STEP=2) or 128 B (K_STEP=4)
  constexpr int SB_ROW  = K_STEP * 64 + 8;   // 136 (K_STEP=2) or 264 (K_STEP=4) halves, 16B-aligned + bank-conflict pad
  constexpr int SB_U4S  = K_STEP * 8;        // 16 (K_STEP=2) or 32 (K_STEP=4) uint4/row
  constexpr int K_SHIFT = (K_STEP == 4) ? 2 : 1;
  constexpr int L_ROWS  = (K_STEP == 4) ? 32 : 64;
  const int r_cta = static_cast<int>(blockIdx.x) * R_CTA;
  const int m0    = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M || r_cta >= rows) return;
  const int rem = min(M_TILE, M - m0);

  alignas(16) __shared__ uint8_t s_aq[2][R_CTA][AQ_ROW];
  alignas(16) __shared__ uint8_t s_as[R_CTA][32];
  alignas(16) __shared__ __half  s_b[M_TILE][SB_ROW];
  __shared__ float s_as2[R_CTA];

  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const uint32_t bo4 = P6 ? (static_cast<uint32_t>(p6_bo) * 0x01010101u) : 0u;
  const uint64_t ef_pol = moe_ef ? strata_l2_evict_first_policy() : 0ULL;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int ra0  = wid * 16 + grp;
  const int ra8  = ra0 + 8;
  const int r0   = r_cta + ra0;
  const int r8   = r_cta + ra8;

  if (tid < R_CTA) {
    if (P6 || us2 > 0.0f) {
      s_as2[tid] = us2 * scale;
    } else {
      const int rg = min(r_cta + tid, rows - 1);
      s_as2[tid] = __ldg(reinterpret_cast<const float*>(w_ptr + static_cast<size_t>(rg) * row_bytes + s2_off)) * scale;
    }
  }

  const int l_row  = (K_STEP == 4) ? (tid >> 3) : (tid >> 2);
  const int l_col  = (K_STEP == 4) ? (tid & 7)  : (tid & 3);
  const int sc_row = tid >> 1;
  const int sc_col = tid & 1;
  const int nb64   = cols >> 6;
  const int sc_rg  = min(r_cta + sc_row, rows - 1);
  const uint8_t* sc_rp = P6
      ? (w_ptr + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(sc_rg) * s6_rb)
      : (w_ptr + static_cast<size_t>(sc_rg) * row_bytes + sc_off);

  auto prefetch_stage = [&](int stage, int k0) {
    const int n_sub = (k0 + K_STEP <= nb64) ? K_STEP : (nb64 - k0);
    const int eff_rb = P6 ? q_rb : row_bytes;
    if (l_col < (n_sub << 1)) {
      // 256B-safe evict_first: keep earlier segments of each 256B row block warm, evict on final segment or tail.
      const uint64_t pol = (moe_ef && (((K_STEP == 4) ? ((k0 & 4) != 0) : ((k0 & 6) == 6)) || k0 + K_STEP >= nb64))
          ? ef_pol : 0ULL;
      if (pol != 0ULL) {
        #pragma unroll
        for (int ro = 0; ro < R_CTA; ro += L_ROWS) {
          const int r_loc = ro + l_row;
          const uint8_t* rp = w_ptr + static_cast<size_t>(min(r_cta + r_loc, rows - 1)) * eff_rb;
          const int swz = ((K_STEP == 4) ? (l_col ^ (r_loc & 7)) : (l_col ^ ((r_loc >> 1) & 3))) << 4;
          cp_async_cg_16_moe_ef(&s_aq[stage][r_loc][swz], rp + (k0 << 5) + (l_col << 4), pol);
        }
      } else {
        #pragma unroll
        for (int ro = 0; ro < R_CTA; ro += L_ROWS) {
          const int r_loc = ro + l_row;
          const uint8_t* rp = w_ptr + static_cast<size_t>(min(r_cta + r_loc, rows - 1)) * eff_rb;
          const int swz = ((K_STEP == 4) ? (l_col ^ (r_loc & 7)) : (l_col ^ ((r_loc >> 1) & 3))) << 4;
          cp_async_cg_16_l2(&s_aq[stage][r_loc][swz], rp + (k0 << 5) + (l_col << 4));
        }
      }
    }
    cp_async_commit_v9();
  };

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  if (nb64 > 0) prefetch_stage(0, 0);

  for (int k0 = 0; k0 < nb64; k0 += K_STEP) {
    const int stage = (k0 >> K_SHIFT) & 1;
    const int next  = stage ^ 1;
    const int n_sub = (k0 + K_STEP <= nb64) ? K_STEP : (nb64 - k0);
    const bool has_next = (k0 + K_STEP < nb64);
    if (has_next) prefetch_stage(next, k0 + K_STEP);

    if ((k0 & 7) == 0) {
      const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
      if (sc_col < n_sc_u4) {
        if constexpr (P6) {
          const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(sc_rp + k0 * 3 + sc_col * 12);
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), bo4);
        } else {
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              __ldg(reinterpret_cast<const uint4*>(sc_rp + (k0 << 2) + (sc_col << 4)));
        }
      }
    }

    const int b_lim = n_sub << 3;
    #pragma unroll
    for (int idx = tid; idx < M_TILE * SB_U4S; idx += NTHR) {
      const int ti   = (K_STEP == 4) ? (idx >> 5) : (idx >> 4);
      const int b_tj = idx & (SB_U4S - 1);
      uint4 hv = make_uint4(0u, 0u, 0u, 0u);
      if (ti < rem && b_tj < b_lim) {
        hv = __ldg(reinterpret_cast<const uint4*>(
            x_h + static_cast<size_t>(m0 + ti) * cols + (k0 << 6) + (b_tj << 3)));
      }
      *reinterpret_cast<uint4*>(&s_b[ti][b_tj << 3]) = hv;
    }

    if (has_next) cp_async_wait_v9<1>();
    else          cp_async_wait_v9<0>();
    __syncthreads();

    const int n_k16 = n_sub << 2;
    const int sc_a_base = (K_STEP == 4)
        ? ((((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4)
        : (((((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4) + ((k0 & 2) << 2));
    auto exec_k16 = [&](int s) {
      const __half2 hs0 = fp8_scale_to_h2_for_fp4(s_as[ra0][sc_a_base + s]);
      const __half2 hs8 = fp8_scale_to_h2_for_fp4(s_as[ra8][sc_a_base + s]);
      const int q_sw = (K_STEP == 4)
          ? ((((s >> 1) ^ (grp & 7)) << 4) + ((s & 1) << 3) + t4)
          : ((((s >> 1) ^ ((grp >> 1) & 3)) << 4) + ((s & 1) << 3) + t4);
      const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq[stage][ra0][q_sw]),     hs0);
      const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq[stage][ra8][q_sw]),     hs8);
      const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq[stage][ra0][q_sw + 4]), hs0);
      const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq[stage][ra8][q_sw + 4]), hs8);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
      const int sb_off = (s << 4) + (t4 << 1);
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok_b = (t << 3) + grp;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off + 8]);
        mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                         a0, a1, a2, a3, b0, b1);
      }
    };
    if (n_sub == K_STEP) {
      if constexpr (NT == 1) {
        #pragma unroll
        for (int s = 0; s < K_STEP * 4; ++s) exec_k16(s);
      } else {
        #pragma unroll 4
        for (int s = 0; s < K_STEP * 4; ++s) exec_k16(s);
      }
    } else {
      for (int s = 0; s < n_k16; ++s) exec_k16(s);
    }
    if (has_next) __syncthreads();
  }

  const float ws2_0 = s_as2[ra0];
  const float ws2_8 = s_as2[ra8];
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    if (r0 < rows) {
      if (tok0 < rem) y[static_cast<size_t>(m0 + tok0) * rows + r0] = acc[4 * t + 0] * ws2_0;
      if (tok1 < rem) y[static_cast<size_t>(m0 + tok1) * rows + r0] = acc[4 * t + 1] * ws2_0;
    }
    if (r8 < rows) {
      if (tok0 < rem) y[static_cast<size_t>(m0 + tok0) * rows + r8] = acc[4 * t + 2] * ws2_8;
      if (tok1 < rem) y[static_cast<size_t>(m0 + tok1) * rows + r8] = acc[4 * t + 3] * ws2_8;
    }
  }
}

__device__ __forceinline__ bool df2_topk_better(float v, int32_t id, float bv, int32_t bi) {
  return id >= 0 && (v > bv || (v == bv && (bi < 0 || id < bi)));
}

__device__ __forceinline__ void df2_warp_bitonic_merge_top16(
    float& my_v, int32_t& my_i, int lane) {
  // Precondition: lanes [0..15] sorted DESCENDING under df2_topk_better;
  //               lanes [16..31] hold unsorted incoming candidates (valid id>=0 && !isnan(v) && v>=-1e30f, or (-1e30f,-1)).
  // Step 1: Sort lanes [16..31] ASCENDING (lanes [0..15] stay untouched).
  #pragma unroll
  for (int k = 2; k <= 16; k <<= 1) {
    const bool want_desc = (k < 16) && ((lane & k) == 0);
    #pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const float pv = __shfl_xor_sync(0xFFFFFFFFu, my_v, j);
      const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, my_i, j);
      const int partner = lane ^ j;
      const bool take_partner = ((lane < partner) == want_desc)
          ? df2_topk_better(pv, pi, my_v, my_i)
          : df2_topk_better(my_v, my_i, pv, pi);
      if (lane >= 16 && take_partner) { my_v = pv; my_i = pi; }
    }
  }
  // Step 2: [0..15] desc + [16..31] asc is bitonic -> merge all 32 lanes DESCENDING.
  #pragma unroll
  for (int j = 16; j > 0; j >>= 1) {
    const float pv = __shfl_xor_sync(0xFFFFFFFFu, my_v, j);
    const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, my_i, j);
    const int partner = lane ^ j;
    const bool take_partner = (lane < partner)
        ? df2_topk_better(pv, pi, my_v, my_i)
        : df2_topk_better(my_v, my_i, pv, pi);
    if (take_partner) { my_v = pv; my_i = pi; }
  }
}

// Persistent fused NVFP4 lm_head + exact Stage-1 Top-16 kernel (v14.3).
// Eliminates the [M, V] FP32 logit write + read DRAM round-trip while producing bit-exact
// top-16 candidates under df2_topk_better (tie-break: lower token id wins; sentinel (-1e30f, -1)).
// Zero extra static SMEM vs k_df2_lm_head_nvfp4_f16in_ef: epilogue scratch (8,288 B) is unioned with s_aq (>=16 KiB).
// Running per-CTA top-16 lives in 2 registers/lane per t (lanes [0..15] of warp wid hold token t*8+wid).
// [v15] Tightened live ranges + K_STEP=2 unroll cap + minBlocks=2 for NT>=5 eliminate STACK:8 spill (STACK:0),
// and Tile-0 direct slot write removes 128-way SMEM atomic contention + 1 barrier on tile 0.
template <int NT, bool P6 = false, int K_STEP = 2>
__global__ __launch_bounds__(256, (K_STEP == 4 || NT >= 3) ? 2 : 3)
void k_df2_lm_head_nvfp4_f16in_ef_topk16(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    const __half* __restrict__ x_h, int32_t M,
    float* __restrict__ part_vals, int32_t* __restrict__ part_ids,
    float scale, float us2 = 0.0f, uint8_t p6_bo = 0u, uint8_t moe_ef = 0u,
    float* __restrict__ part_max_v = nullptr, int32_t* __restrict__ part_max_i = nullptr) {
  static_assert(K_STEP == 2 || K_STEP == 4, "K_STEP must be 2 or 4");
  static_assert(K_STEP == 2 || NT <= 2, "K_STEP=4 exceeds 48 KiB static SMEM for NT >= 3");
  constexpr int M_TILE  = NT * 8;
  constexpr int R_CTA   = 128;
  constexpr int NTHR    = 256;
  constexpr int AQ_ROW  = K_STEP * 32;
  constexpr int SB_ROW  = K_STEP * 64 + 8;
  constexpr int SB_U4S  = K_STEP * 8;
  constexpr int K_SHIFT = (K_STEP == 4) ? 2 : 1;
  constexpr int L_ROWS  = (K_STEP == 4) ? 32 : 64;
  const int blk      = static_cast<int>(blockIdx.x);
  const int n_blks   = static_cast<int>(gridDim.x);
  const int r_stride = n_blks * R_CTA;
  const int m0       = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M) return;
  const int rem = min(M_TILE, M - m0);

  alignas(16) __shared__ union {
    uint8_t s_aq[2][R_CTA][AQ_ROW];
    struct {
      float    s_cand_v[8][128];  // 4,096 B
      int32_t  s_cand_i[8][128];  // 4,096 B
      uint32_t s_cnt[8];          //    32 B
      float    s_kth_v[8];        //    32 B
      int32_t  s_kth_i[8];        //    32 B
    } ep;                         // 8,288 B <= 16,384 B (K_STEP=2) / 32,768 B (K_STEP=4)
  } u_smem;
  alignas(16) __shared__ uint8_t s_as[R_CTA][32];
  alignas(16) __shared__ __half  s_b[M_TILE][SB_ROW];
  __shared__ float s_as2[R_CTA];

  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);

  const int tid    = static_cast<int>(threadIdx.x);
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int grp    = lane >> 2;
  const int t4     = lane & 3;
  const int ra0    = wid * 16 + grp;
  const int ra8    = ra0 + 8;
  const int l_row  = (K_STEP == 4) ? (tid >> 3) : (tid >> 2);
  const int l_col  = (K_STEP == 4) ? (tid & 7)  : (tid & 3);
  const int sc_row = tid >> 1;
  const int sc_col = tid & 1;
  const int nb64   = cols >> 6;

  float tv[NT];
  int32_t ti[NT];
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    tv[t] = -1e30f;
    ti[t] = -1;
  }

  for (int r_cta = blk * R_CTA; r_cta < rows; r_cta += r_stride) {
    if (tid < R_CTA) {
      if (P6 || us2 > 0.0f) {
        s_as2[tid] = us2 * scale;
      } else {
        const int rg = min(r_cta + tid, rows - 1);
        s_as2[tid] = __ldg(reinterpret_cast<const float*>(w_ptr + static_cast<size_t>(rg) * row_bytes + s2_off)) * scale;
      }
    }

    auto prefetch_stage = [&](int stage, int k0) {
      const int n_sub = (k0 + K_STEP <= nb64) ? K_STEP : (nb64 - k0);
      const int eff_rb = P6 ? q_rb : row_bytes;
      if (l_col < (n_sub << 1)) {
        const bool use_ef = (moe_ef != 0u) &&
            ((((K_STEP == 4) ? ((k0 & 4) != 0) : ((k0 & 6) == 6)) || k0 + K_STEP >= nb64));
        if (use_ef) {
          const uint64_t pol = strata_l2_evict_first_policy();
          #pragma unroll
          for (int ro = 0; ro < R_CTA; ro += L_ROWS) {
            const int r_loc = ro + l_row;
            const uint8_t* rp = w_ptr + static_cast<size_t>(min(r_cta + r_loc, rows - 1)) * eff_rb;
            const int swz = ((K_STEP == 4) ? (l_col ^ (r_loc & 7)) : (l_col ^ ((r_loc >> 1) & 3))) << 4;
            cp_async_cg_16_moe_ef(&u_smem.s_aq[stage][r_loc][swz], rp + (k0 << 5) + (l_col << 4), pol);
          }
        } else {
          #pragma unroll
          for (int ro = 0; ro < R_CTA; ro += L_ROWS) {
            const int r_loc = ro + l_row;
            const uint8_t* rp = w_ptr + static_cast<size_t>(min(r_cta + r_loc, rows - 1)) * eff_rb;
            const int swz = ((K_STEP == 4) ? (l_col ^ (r_loc & 7)) : (l_col ^ ((r_loc >> 1) & 3))) << 4;
            cp_async_cg_16_l2(&u_smem.s_aq[stage][r_loc][swz], rp + (k0 << 5) + (l_col << 4));
          }
        }
      }
      cp_async_commit_v9();
    };

    float acc[NT * 4];
    #pragma unroll
    for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

    if (nb64 > 0) prefetch_stage(0, 0);

    #pragma unroll 1
    for (int k0 = 0; k0 < nb64; k0 += K_STEP) {
      const int stage = (k0 >> K_SHIFT) & 1;
      const int next  = stage ^ 1;
      const int n_sub = (k0 + K_STEP <= nb64) ? K_STEP : (nb64 - k0);
      const bool has_next = (k0 + K_STEP < nb64);
      if (has_next) prefetch_stage(next, k0 + K_STEP);

      if ((k0 & 7) == 0) {
        const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
        if constexpr (P6) {
          const uint32_t bo4 = static_cast<uint32_t>(p6_bo) * 0x01010101u;
          const uint8_t* const p6_sc_base = w_ptr + static_cast<size_t>(rows) * q_rb;
          const bool p6_u2_ok = (n_sc_u4 == 2) && ((s6_rb & 7) == 0) &&
                                ((cols & 511) == 0) &&
                                ((reinterpret_cast<uintptr_t>(w_ptr) & 7u) == 0u);
          if (p6_u2_ok) {
            const int r_b = tid >> 2;
            const int c_s = tid & 3;
            const int grp4 = lane & ~3;
            const int src0 = grp4 + ((c_s & 1) ? 1 : 0);
            const int src1 = grp4 + ((c_s & 1) ? 2 : 1);
            #pragma unroll 1
            for (int ro = 0; ro < R_CTA; ro += 64) {
              const int r_s = ro + r_b;
              const int sc_rg = min(r_cta + r_s, rows - 1);
              const uint2* sp2 = reinterpret_cast<const uint2*>(
                  p6_sc_base + static_cast<size_t>(sc_rg) * s6_rb + k0 * 3);
              const uint2 w = (c_s < 3) ? __ldg(sp2 + c_s) : make_uint2(0u, 0u);
              const uint32_t vx0 = __shfl_sync(0xFFFFFFFFu, w.x, src0);
              const uint32_t vy0 = __shfl_sync(0xFFFFFFFFu, w.y, src0);
              const uint32_t vx1 = __shfl_sync(0xFFFFFFFFu, w.x, src1);
              const uint32_t vy1 = __shfl_sync(0xFFFFFFFFu, w.y, src1);
              if (c_s < 2) {
                const uint32_t u0 = (c_s == 0) ? vx0 : vy0;
                const uint32_t u1 = (c_s == 0) ? vy0 : vx1;
                const uint32_t u2 = (c_s == 0) ? vx1 : vy1;
                reinterpret_cast<uint4*>(s_as[r_s])[c_s ^ ((r_s >> 2) & 1)] =
                    nvfp4_p6_unpack16(u0, u1, u2, bo4);
              }
            }
          } else if (sc_col < n_sc_u4) {
            const int sc_rg = min(r_cta + sc_row, rows - 1);
            const uint8_t* sc_rp = p6_sc_base + static_cast<size_t>(sc_rg) * s6_rb;
            const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(sc_rp + k0 * 3 + sc_col * 12);
            reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
                nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), bo4);
          }
        } else if (sc_col < n_sc_u4) {
          const int sc_rg = min(r_cta + sc_row, rows - 1);
          const uint8_t* sc_rp = w_ptr + static_cast<size_t>(sc_rg) * row_bytes + sc_off;
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              __ldg(reinterpret_cast<const uint4*>(sc_rp + (k0 << 2) + (sc_col << 4)));
        }
      }

      if (r_cta == blk * R_CTA && k0 == 0) {
        strata_pdl_wait();
      }
      const int b_lim = n_sub << 3;
      #pragma unroll
      for (int idx = tid; idx < M_TILE * SB_U4S; idx += NTHR) {
        const int ti_b = (K_STEP == 4) ? (idx >> 5) : (idx >> 4);
        const int b_tj = idx & (SB_U4S - 1);
        uint4 hv = make_uint4(0u, 0u, 0u, 0u);
        if (ti_b < rem && b_tj < b_lim) {
          hv = __ldg(reinterpret_cast<const uint4*>(
              x_h + static_cast<size_t>(m0 + ti_b) * cols + (k0 << 6) + (b_tj << 3)));
        }
        *reinterpret_cast<uint4*>(&s_b[ti_b][b_tj << 3]) = hv;
      }

      if (has_next) cp_async_wait_v9<1>();
      else          cp_async_wait_v9<0>();
      __syncthreads();

      const int n_k16 = n_sub << 2;
      const int sc_a_base = (K_STEP == 4)
          ? ((((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4)
          : (((((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4) + ((k0 & 2) << 2));
      auto exec_k16 = [&](int s) {
        const __half2 hs0 = fp8_scale_to_h2_for_fp4(s_as[ra0][sc_a_base + s]);
        const __half2 hs8 = fp8_scale_to_h2_for_fp4(s_as[ra8][sc_a_base + s]);
        const int q_sw = (K_STEP == 4)
            ? ((((s >> 1) ^ (grp & 7)) << 4) + ((s & 1) << 3) + t4)
            : ((((s >> 1) ^ ((grp >> 1) & 3)) << 4) + ((s & 1) << 3) + t4);
        const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(u_smem.s_aq[stage][ra0][q_sw]),     hs0);
        const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(u_smem.s_aq[stage][ra8][q_sw]),     hs8);
        const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(u_smem.s_aq[stage][ra0][q_sw + 4]), hs0);
        const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(u_smem.s_aq[stage][ra8][q_sw + 4]), hs8);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
        const int sb_off = (s << 4) + (t4 << 1);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok_b = (t << 3) + grp;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off + 8]);
          mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                           a0, a1, a2, a3, b0, b1);
        }
      };
      if (n_sub == K_STEP) {
        if constexpr (K_STEP == 4 && NT == 1) {
          #pragma unroll
          for (int s = 0; s < K_STEP * 4; ++s) exec_k16(s);
        } else if constexpr (NT <= 3) {
          #pragma unroll 2
          for (int s = 0; s < K_STEP * 4; ++s) exec_k16(s);
        } else {
          #pragma unroll 1
          for (int s = 0; s < K_STEP * 4; ++s) exec_k16(s);
        }
      } else {
        for (int s = 0; s < n_k16; ++s) exec_k16(s);
      }
      if (has_next) __syncthreads();
    }

    // Barrier E0: all threads finished reading u_smem.s_aq and s_b (safe to reuse u_smem.ep).
    // Also guarantees s_as2 writes from the top of the tile are visible even if nb64 == 0.
    __syncthreads();

    const int r0 = r_cta + ra0;
    const int r8 = r_cta + ra8;
    const int loc0 = t4 << 1;
    const int loc1 = loc0 + 1;
    const float ws2_0 = s_as2[ra0];
    const float ws2_8 = s_as2[ra8];
    const bool is_tile0 = (r_cta == blk * R_CTA);
    const bool more_tiles = (r_cta + r_stride < rows);

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int rem_t = min(8, rem - (t << 3));
      if (rem_t > 0) {
        if (is_tile0) {
          // Tile-0 fast path: exact (wid, grp) bijection writes all 128 rows with ZERO SMEM atomics and -1 barrier!
          const int sb0 = (wid << 3) + grp;
          const int sb1 = sb0 + 64;
          if (loc0 < rem_t) {
            const float v0 = acc[4 * t + 0] * ws2_0;
            const float v2 = acc[4 * t + 2] * ws2_8;
            const bool ok0 = (r0 < rows) && df2_topk_better(v0, r0, -1e30f, -1);
            const bool ok2 = (r8 < rows) && df2_topk_better(v2, r8, -1e30f, -1);
            u_smem.ep.s_cand_v[loc0][sb0] = ok0 ? v0 : -1e30f;
            u_smem.ep.s_cand_i[loc0][sb0] = ok0 ? r0 : -1;
            u_smem.ep.s_cand_v[loc0][sb1] = ok2 ? v2 : -1e30f;
            u_smem.ep.s_cand_i[loc0][sb1] = ok2 ? r8 : -1;
          }
          if (loc1 < rem_t) {
            const float v1 = acc[4 * t + 1] * ws2_0;
            const float v3 = acc[4 * t + 3] * ws2_8;
            const bool ok1 = (r0 < rows) && df2_topk_better(v1, r0, -1e30f, -1);
            const bool ok3 = (r8 < rows) && df2_topk_better(v3, r8, -1e30f, -1);
            u_smem.ep.s_cand_v[loc1][sb0] = ok1 ? v1 : -1e30f;
            u_smem.ep.s_cand_i[loc1][sb0] = ok1 ? r0 : -1;
            u_smem.ep.s_cand_v[loc1][sb1] = ok3 ? v3 : -1e30f;
            u_smem.ep.s_cand_i[loc1][sb1] = ok3 ? r8 : -1;
          }
          __syncthreads();
          if (wid < rem_t) {
            #pragma unroll
            for (int c0 = 0; c0 < 128; c0 += 16) {
              if (lane >= 16) {
                const int idx = c0 + (lane - 16);
                tv[t] = u_smem.ep.s_cand_v[wid][idx];
                ti[t] = u_smem.ep.s_cand_i[wid][idx];
              }
              df2_warp_bitonic_merge_top16(tv[t], ti[t], lane);
            }
          }
        } else {
          if (lane == 15 && wid < rem_t) {
            u_smem.ep.s_kth_v[wid] = tv[t];
            u_smem.ep.s_kth_i[wid] = ti[t];
          }
          if (tid < 8) u_smem.ep.s_cnt[tid] = 0u;
          __syncthreads();

          bool any_hit = false;
          auto push_cand = [&](int loc, float v, int32_t rid) {
            if (loc < rem_t && rid < rows &&
                df2_topk_better(v, rid, u_smem.ep.s_kth_v[loc], u_smem.ep.s_kth_i[loc])) {
              const uint32_t idx = atomicAdd(&u_smem.ep.s_cnt[loc], 1u);
              u_smem.ep.s_cand_v[loc][idx] = v;
              u_smem.ep.s_cand_i[loc][idx] = rid;
              any_hit = true;
            }
          };
          push_cand(loc0, acc[4 * t + 0] * ws2_0, r0);
          push_cand(loc0, acc[4 * t + 2] * ws2_8, r8);
          push_cand(loc1, acc[4 * t + 1] * ws2_0, r0);
          push_cand(loc1, acc[4 * t + 3] * ws2_8, r8);
          const bool any_hit_cta = __syncthreads_or(any_hit);
          if (any_hit_cta && wid < rem_t) {
            const int n_hit = static_cast<int>(u_smem.ep.s_cnt[wid]);
            for (int c0 = 0; c0 < n_hit; c0 += 16) {
              if (lane >= 16) {
                const int idx = c0 + (lane - 16);
                if (idx < n_hit) {
                  tv[t] = u_smem.ep.s_cand_v[wid][idx];
                  ti[t] = u_smem.ep.s_cand_i[wid][idx];
                } else {
                  tv[t] = -1e30f;
                  ti[t] = -1;
                }
              }
              df2_warp_bitonic_merge_top16(tv[t], ti[t], lane);
            }
          }
          if (any_hit_cta && (((t + 1) < NT && ((t + 1) << 3) < rem) || more_tiles)) {
            __syncthreads();
          }
        }
        if (is_tile0 && (((t + 1) < NT && ((t + 1) << 3) < rem) || more_tiles)) {
          __syncthreads();
        }
      }
    }
  }

  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok = (t << 3) + wid;
    if (tok < rem && lane < 16) {
      const size_t hdr_off = static_cast<size_t>(m0 + tok) * n_blks + blk;
      const size_t out_off = hdr_off * 16u + lane;
      part_vals[out_off] = tv[t];
      part_ids[out_off]  = ti[t];
      if (lane == 0 && part_max_v != nullptr && part_max_i != nullptr) {
        part_max_v[hdr_off] = tv[t];
        part_max_i[hdr_off] = ti[t];
      }
    }
  }
  __syncthreads();
  strata_pdl_launch_dependents();
}

// [v15] Exact 64-element descending warp merge of a sorted-descending 16-candidate block.
// Precondition: (wv0,wi0) [0..31] and (wv1,wi1) [32..63] sorted DESC under df2_topk_better;
//               lanes [0..15] of (iv,ii) hold 16 candidates sorted DESC under df2_topk_better.
// Proof: B[j] < A[63-j] => >=64 elems beat B[j]; A[63-j] < B[j] => >=64 elems beat A[63-j].
__device__ __forceinline__ void df2_warp_merge_top64_from_sorted16(
    float& wv0, int32_t& wi0, float& wv1, int32_t& wi1,
    float iv, int32_t ii, int lane) {
  const float max_iv   = __shfl_sync(0xFFFFFFFFu, iv, 0);
  const int32_t max_ii = __shfl_sync(0xFFFFFFFFu, ii, 0);
  const float kth_v    = __shfl_sync(0xFFFFFFFFu, wv1, 31);
  const int32_t kth_i  = __shfl_sync(0xFFFFFFFFu, wi1, 31);
  if (!df2_topk_better(max_iv, max_ii, kth_v, kth_i)) return;

  const int src_in = (lane >= 16) ? (31 - lane) : 0;
  const float riv   = __shfl_sync(0xFFFFFFFFu, iv, src_in);
  const int32_t rii = __shfl_sync(0xFFFFFFFFu, ii, src_in);
  if (lane >= 16 && df2_topk_better(riv, rii, wv1, wi1)) {
    wv1 = riv;
    wi1 = rii;
  }
  df2_warp_bitonic_merge_top16(wv1, wi1, lane);

  const float w1_0v   = __shfl_sync(0xFFFFFFFFu, wv1, 0);
  const int32_t w1_0i = __shfl_sync(0xFFFFFFFFu, wi1, 0);
  const float w0_31v   = __shfl_sync(0xFFFFFFFFu, wv0, 31);
  const int32_t w0_31i = __shfl_sync(0xFFFFFFFFu, wi0, 31);
  if (!df2_topk_better(w1_0v, w1_0i, w0_31v, w0_31i)) return;

  const float rv1   = __shfl_sync(0xFFFFFFFFu, wv1, 31 - lane);
  const int32_t ri1 = __shfl_sync(0xFFFFFFFFu, wi1, 31 - lane);
  if (df2_topk_better(rv1, ri1, wv0, wi0)) {
    const float tv = wv0; wv0 = rv1; wv1 = tv;
    const int32_t ti = wi0; wi0 = ri1; wi1 = ti;
  } else {
    wv1 = rv1;
    wi1 = ri1;
  }
  #pragma unroll
  for (int j = 16; j > 0; j >>= 1) {
    const float pv = __shfl_xor_sync(0xFFFFFFFFu, wv0, j);
    const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, wi0, j);
    const int partner = lane ^ j;
    const bool take_partner = (lane < partner)
        ? df2_topk_better(pv, pi, wv0, wi0)
        : df2_topk_better(wv0, wi0, pv, pi);
    if (take_partner) { wv0 = pv; wi0 = pi; }
  }
  #pragma unroll
  for (int j = 16; j > 0; j >>= 1) {
    const float pv = __shfl_xor_sync(0xFFFFFFFFu, wv1, j);
    const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, wi1, j);
    const int partner = lane ^ j;
    const bool take_partner = (lane < partner)
        ? df2_topk_better(pv, pi, wv1, wi1)
        : df2_topk_better(wv1, wi1, pv, pi);
    if (take_partner) { wv1 = pv; wi1 = pi; }
  }
}

__device__ __forceinline__ void df2_warp_bitonic_sort32_desc_blk(
    float& my_v, int32_t& my_i, int32_t& my_b, int lane) {
  #pragma unroll
  for (int k = 2; k <= 32; k <<= 1) {
    const bool want_desc = (k == 32) || ((lane & k) == 0);
    #pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const float pv = __shfl_xor_sync(0xFFFFFFFFu, my_v, j);
      const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, my_i, j);
      const int32_t pb = __shfl_xor_sync(0xFFFFFFFFu, my_b, j);
      const int partner = lane ^ j;
      const bool take_partner = ((lane < partner) == want_desc)
          ? df2_topk_better(pv, pi, my_v, my_i)
          : df2_topk_better(my_v, my_i, pv, pi);
      if (take_partner) { my_v = pv; my_i = pi; my_b = pb; }
    }
  }
}

__device__ __forceinline__ void df2_warp_bitonic_merge_top16_blk(
    float& my_v, int32_t& my_i, int32_t& my_b, int lane) {
  #pragma unroll
  for (int k = 2; k <= 16; k <<= 1) {
    const bool want_desc = (k < 16) && ((lane & k) == 0);
    #pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const float pv = __shfl_xor_sync(0xFFFFFFFFu, my_v, j);
      const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, my_i, j);
      const int32_t pb = __shfl_xor_sync(0xFFFFFFFFu, my_b, j);
      const int partner = lane ^ j;
      const bool take_partner = ((lane < partner) == want_desc)
          ? df2_topk_better(pv, pi, my_v, my_i)
          : df2_topk_better(my_v, my_i, pv, pi);
      if (lane >= 16 && take_partner) { my_v = pv; my_i = pi; my_b = pb; }
    }
  }
  #pragma unroll
  for (int j = 16; j > 0; j >>= 1) {
    const float pv = __shfl_xor_sync(0xFFFFFFFFu, my_v, j);
    const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, my_i, j);
    const int32_t pb = __shfl_xor_sync(0xFFFFFFFFu, my_b, j);
    const int partner = lane ^ j;
    const bool take_partner = (lane < partner)
        ? df2_topk_better(pv, pi, my_v, my_i)
        : df2_topk_better(my_v, my_i, pv, pi);
    if (take_partner) { my_v = pv; my_i = pi; my_b = pb; }
  }
}

// Exact 64-element descending warp merge of a sorted-descending 32-element (val, id, blk) vector.
__device__ __forceinline__ void df2_warp_merge_top64_from_sorted32_blk(
    float& wv0, int32_t& wi0, int32_t& wb0,
    float& wv1, int32_t& wi1, int32_t& wb1,
    float iv, int32_t ii, int32_t ib, int lane) {
  const float max_iv   = __shfl_sync(0xFFFFFFFFu, iv, 0);
  const int32_t max_ii = __shfl_sync(0xFFFFFFFFu, ii, 0);
  const float kth_v    = __shfl_sync(0xFFFFFFFFu, wv1, 31);
  const int32_t kth_i  = __shfl_sync(0xFFFFFFFFu, wi1, 31);
  if (!df2_topk_better(max_iv, max_ii, kth_v, kth_i)) return;

  const float riv   = __shfl_sync(0xFFFFFFFFu, iv, 31 - lane);
  const int32_t rii = __shfl_sync(0xFFFFFFFFu, ii, 31 - lane);
  const int32_t rib = __shfl_sync(0xFFFFFFFFu, ib, 31 - lane);
  if (df2_topk_better(riv, rii, wv1, wi1)) {
    wv1 = riv; wi1 = rii; wb1 = rib;
  }
  #pragma unroll
  for (int j = 16; j > 0; j >>= 1) {
    const float pv = __shfl_xor_sync(0xFFFFFFFFu, wv1, j);
    const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, wi1, j);
    const int32_t pb = __shfl_xor_sync(0xFFFFFFFFu, wb1, j);
    const int partner = lane ^ j;
    const bool take_partner = (lane < partner)
        ? df2_topk_better(pv, pi, wv1, wi1)
        : df2_topk_better(wv1, wi1, pv, pi);
    if (take_partner) { wv1 = pv; wi1 = pi; wb1 = pb; }
  }

  const float w1_0v    = __shfl_sync(0xFFFFFFFFu, wv1, 0);
  const int32_t w1_0i  = __shfl_sync(0xFFFFFFFFu, wi1, 0);
  const float w0_31v   = __shfl_sync(0xFFFFFFFFu, wv0, 31);
  const int32_t w0_31i = __shfl_sync(0xFFFFFFFFu, wi0, 31);
  if (!df2_topk_better(w1_0v, w1_0i, w0_31v, w0_31i)) return;

  const float rv1   = __shfl_sync(0xFFFFFFFFu, wv1, 31 - lane);
  const int32_t ri1 = __shfl_sync(0xFFFFFFFFu, wi1, 31 - lane);
  const int32_t rb1 = __shfl_sync(0xFFFFFFFFu, wb1, 31 - lane);
  if (df2_topk_better(rv1, ri1, wv0, wi0)) {
    const float tv = wv0; wv0 = rv1; wv1 = tv;
    const int32_t ti = wi0; wi0 = ri1; wi1 = ti;
    const int32_t tb = wb0; wb0 = rb1; wb1 = tb;
  } else {
    wv1 = rv1; wi1 = ri1; wb1 = rb1;
  }
  #pragma unroll
  for (int j = 16; j > 0; j >>= 1) {
    const float pv = __shfl_xor_sync(0xFFFFFFFFu, wv0, j);
    const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, wi0, j);
    const int32_t pb = __shfl_xor_sync(0xFFFFFFFFu, wb0, j);
    const int partner = lane ^ j;
    const bool take_partner = (lane < partner)
        ? df2_topk_better(pv, pi, wv0, wi0)
        : df2_topk_better(wv0, wi0, pv, pi);
    if (take_partner) { wv0 = pv; wi0 = pi; wb0 = pb; }
  }
  #pragma unroll
  for (int j = 16; j > 0; j >>= 1) {
    const float pv = __shfl_xor_sync(0xFFFFFFFFu, wv1, j);
    const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, wi1, j);
    const int32_t pb = __shfl_xor_sync(0xFFFFFFFFu, wb1, j);
    const int partner = lane ^ j;
    const bool take_partner = (lane < partner)
        ? df2_topk_better(pv, pi, wv1, wi1)
        : df2_topk_better(wv1, wi1, pv, pi);
    if (take_partner) { wv1 = pv; wi1 = pi; wb1 = pb; }
  }
}

// [v17.3] Exact 12-shuffle Batcher top-64 merge of two sorted-descending 64-element warp lists.
// Precondition: (av0,ai0,av1,ai1) and (bv0,bi0,bv1,bi1) are each sorted DESC under df2_topk_better.
// Proof: max(A[i], B[63-i]) is bitonic of length 64 containing the exact top-64 of A U B; one
// 6-stage bitonic merge (j=32,16,8,4,2,1) restores strict DESC order in 12 shuffles total!
__device__ __forceinline__ void df2_warp_merge_top64_from_sorted64(
    float& av0, int32_t& ai0, float& av1, int32_t& ai1,
    float bv0, int32_t bi0, float bv1, int32_t bi1, int lane) {
  const float bmax_v   = __shfl_sync(0xFFFFFFFFu, bv0, 0);
  const int32_t bmax_i = __shfl_sync(0xFFFFFFFFu, bi0, 0);
  const float amin_v   = __shfl_sync(0xFFFFFFFFu, av1, 31);
  const int32_t amin_i = __shfl_sync(0xFFFFFFFFu, ai1, 31);
  if (!df2_topk_better(bmax_v, bmax_i, amin_v, amin_i)) return;
  const float amax_v   = __shfl_sync(0xFFFFFFFFu, av0, 0);
  const int32_t amax_i = __shfl_sync(0xFFFFFFFFu, ai0, 0);
  const float bmin_v   = __shfl_sync(0xFFFFFFFFu, bv1, 31);
  const int32_t bmin_i = __shfl_sync(0xFFFFFFFFu, bi1, 31);
  if (!df2_topk_better(amax_v, amax_i, bmin_v, bmin_i)) {
    av0 = bv0; ai0 = bi0; av1 = bv1; ai1 = bi1;
    return;
  }
  const float rb1_v   = __shfl_sync(0xFFFFFFFFu, bv1, 31 - lane);
  const int32_t rb1_i = __shfl_sync(0xFFFFFFFFu, bi1, 31 - lane);
  if (df2_topk_better(rb1_v, rb1_i, av0, ai0)) { av0 = rb1_v; ai0 = rb1_i; }
  const float rb0_v   = __shfl_sync(0xFFFFFFFFu, bv0, 31 - lane);
  const int32_t rb0_i = __shfl_sync(0xFFFFFFFFu, bi0, 31 - lane);
  if (df2_topk_better(rb0_v, rb0_i, av1, ai1)) { av1 = rb0_v; ai1 = rb0_i; }

  if (df2_topk_better(av1, ai1, av0, ai0)) {
    const float tv = av0; av0 = av1; av1 = tv;
    const int32_t ti = ai0; ai0 = ai1; ai1 = ti;
  }
  #pragma unroll
  for (int j = 16; j > 0; j >>= 1) {
    const float pv = __shfl_xor_sync(0xFFFFFFFFu, av0, j);
    const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, ai0, j);
    const int partner = lane ^ j;
    const bool take_partner = (lane < partner)
        ? df2_topk_better(pv, pi, av0, ai0)
        : df2_topk_better(av0, ai0, pv, pi);
    if (take_partner) { av0 = pv; ai0 = pi; }
  }
  #pragma unroll
  for (int j = 16; j > 0; j >>= 1) {
    const float pv = __shfl_xor_sync(0xFFFFFFFFu, av1, j);
    const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, ai1, j);
    const int partner = lane ^ j;
    const bool take_partner = (lane < partner)
        ? df2_topk_better(pv, pi, av1, ai1)
        : df2_topk_better(av1, ai1, pv, pi);
    if (take_partner) { av1 = pv; ai1 = pi; }
  }
}

__device__ __forceinline__ void df2_warp_merge_top64_from_sorted64_blk(
    float& av0, int32_t& ai0, int32_t& ab0,
    float& av1, int32_t& ai1, int32_t& ab1,
    float bv0, int32_t bi0, int32_t bb0,
    float bv1, int32_t bi1, int32_t bb1, int lane) {
  const float bmax_v   = __shfl_sync(0xFFFFFFFFu, bv0, 0);
  const int32_t bmax_i = __shfl_sync(0xFFFFFFFFu, bi0, 0);
  const float amin_v   = __shfl_sync(0xFFFFFFFFu, av1, 31);
  const int32_t amin_i = __shfl_sync(0xFFFFFFFFu, ai1, 31);
  if (!df2_topk_better(bmax_v, bmax_i, amin_v, amin_i)) return;
  const float amax_v   = __shfl_sync(0xFFFFFFFFu, av0, 0);
  const int32_t amax_i = __shfl_sync(0xFFFFFFFFu, ai0, 0);
  const float bmin_v   = __shfl_sync(0xFFFFFFFFu, bv1, 31);
  const int32_t bmin_i = __shfl_sync(0xFFFFFFFFu, bi1, 31);
  if (!df2_topk_better(amax_v, amax_i, bmin_v, bmin_i)) {
    av0 = bv0; ai0 = bi0; ab0 = bb0;
    av1 = bv1; ai1 = bi1; ab1 = bb1;
    return;
  }
  const float rb1_v   = __shfl_sync(0xFFFFFFFFu, bv1, 31 - lane);
  const int32_t rb1_i = __shfl_sync(0xFFFFFFFFu, bi1, 31 - lane);
  const int32_t rb1_b = __shfl_sync(0xFFFFFFFFu, bb1, 31 - lane);
  if (df2_topk_better(rb1_v, rb1_i, av0, ai0)) { av0 = rb1_v; ai0 = rb1_i; ab0 = rb1_b; }
  const float rb0_v   = __shfl_sync(0xFFFFFFFFu, bv0, 31 - lane);
  const int32_t rb0_i = __shfl_sync(0xFFFFFFFFu, bi0, 31 - lane);
  const int32_t rb0_b = __shfl_sync(0xFFFFFFFFu, bb0, 31 - lane);
  if (df2_topk_better(rb0_v, rb0_i, av1, ai1)) { av1 = rb0_v; ai1 = rb0_i; ab1 = rb0_b; }

  if (df2_topk_better(av1, ai1, av0, ai0)) {
    const float tv = av0; av0 = av1; av1 = tv;
    const int32_t ti = ai0; ai0 = ai1; ai1 = ti;
    const int32_t tb = ab0; ab0 = ab1; ab1 = tb;
  }
  #pragma unroll
  for (int j = 16; j > 0; j >>= 1) {
    const float pv = __shfl_xor_sync(0xFFFFFFFFu, av0, j);
    const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, ai0, j);
    const int32_t pb = __shfl_xor_sync(0xFFFFFFFFu, ab0, j);
    const int partner = lane ^ j;
    const bool take_partner = (lane < partner)
        ? df2_topk_better(pv, pi, av0, ai0)
        : df2_topk_better(av0, ai0, pv, pi);
    if (take_partner) { av0 = pv; ai0 = pi; ab0 = pb; }
  }
  #pragma unroll
  for (int j = 16; j > 0; j >>= 1) {
    const float pv = __shfl_xor_sync(0xFFFFFFFFu, av1, j);
    const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, ai1, j);
    const int32_t pb = __shfl_xor_sync(0xFFFFFFFFu, ab1, j);
    const int partner = lane ^ j;
    const bool take_partner = (lane < partner)
        ? df2_topk_better(pv, pi, av1, ai1)
        : df2_topk_better(av1, ai1, pv, pi);
    if (take_partner) { av1 = pv; ai1 = pi; ab1 = pb; }
  }
}

// Cooperative 256-thread Stage-2 merge of `n_blks` per-CTA sorted-16 lists into global top-K (K <= 64).
// Uses `s_mv` (512 floats = 2,048 B) and `s_mi` (512 int32s = 2,048 B).
// [V15.3] For top_k <= 16 && n_blks > 16: exact 2-pass top-16 block-header prune (all 256 threads coalesced).
// [v15.8 + v17.3] Coalesced `pmv`/`pmi` headers + 3-stage binary-tree 12-shuffle top-64 merges + early block-max prune!
template <bool USE_LDCG>
__device__ __forceinline__ void df2_stage2_cta_merge(
    const float* __restrict__ pv, const int32_t* __restrict__ pi,
    int32_t n_blks, int32_t top_k,
    float* __restrict__ top_vals_row, int32_t* __restrict__ top_ids_row,
    float* s_mv, int32_t* s_mi, int wid, int lane,
    const float* __restrict__ pmv = nullptr, const int32_t* __restrict__ pmi = nullptr,
    int32_t* s_mb64 = nullptr, const int32_t* __restrict__ vocab_map = nullptr) {
  auto ld_f = [&](const float* p) -> float { return USE_LDCG ? __ldcg(p) : __ldg(p); };
  auto ld_i = [&](const int32_t* p) -> int32_t { return USE_LDCG ? __ldcg(p) : __ldg(p); };
  if (top_k <= 16) {
    float wv = -1e30f;
    int32_t wi = -1;
    if (n_blks > 16) {
      __shared__ int32_t s_mb[128];
      float bv = -1e30f;
      int32_t bi = -1, bb = -1;
      for (int base = 0; base < n_blks; base += 256) {
        if (base > 0 && base + (wid << 5) >= n_blks) break;
        const int b = base + (wid << 5) + lane;
        float iv = (b < n_blks) ? ld_f((pmv != nullptr) ? (pmv + b) : (pv + (static_cast<size_t>(b) << 4))) : -1e30f;
        int32_t ii = (b < n_blks) ? ld_i((pmi != nullptr) ? (pmi + b) : (pi + (static_cast<size_t>(b) << 4))) : -1;
        int32_t ib = (b < n_blks) ? b : -1;
        df2_warp_bitonic_sort32_desc_blk(iv, ii, ib, lane);
        if (base == 0) {
          if (lane < 16) { bv = iv; bi = ii; bb = ib; }
        } else {
          const float cv = __shfl_xor_sync(0xFFFFFFFFu, iv, 16);
          const int32_t ci = __shfl_xor_sync(0xFFFFFFFFu, ii, 16);
          const int32_t cb = __shfl_xor_sync(0xFFFFFFFFu, ib, 16);
          if (lane >= 16) { bv = cv; bi = ci; bb = cb; }
          df2_warp_bitonic_merge_top16_blk(bv, bi, bb, lane);
        }
      }
      if (lane < 16) {
        s_mv[(wid << 4) + lane] = bv;
        s_mi[(wid << 4) + lane] = bi;
        s_mb[(wid << 4) + lane] = bb;
      }
      __syncthreads();
      // 3-stage binary-tree reduction across 8 warps (8 -> 4 -> 2 -> 1)
      #pragma unroll
      for (int stride = 4; stride > 0; stride >>= 1) {
        if (wid < stride) {
          const int pw = wid + stride;
          const float cv = (lane >= 16) ? s_mv[(pw << 4) + (lane - 16)] : -1e30f;
          const int32_t ci = (lane >= 16) ? s_mi[(pw << 4) + (lane - 16)] : -1;
          const int32_t cb = (lane >= 16) ? s_mb[(pw << 4) + (lane - 16)] : -1;
          if (lane >= 16) { bv = cv; bi = ci; bb = cb; }
          df2_warp_bitonic_merge_top16_blk(bv, bi, bb, lane);
          if (lane < 16) {
            s_mv[(wid << 4) + lane] = bv;
            s_mi[(wid << 4) + lane] = bi;
            s_mb[(wid << 4) + lane] = bb;
          }
        }
        __syncthreads();
      }
      const int b0 = s_mb[wid << 1];
      const int b1 = s_mb[(wid << 1) | 1];
      if (b0 >= 0 && lane < 16) {
        const size_t off = (static_cast<size_t>(b0) << 4) + lane;
        wv = ld_f(pv + off);
        wi = ld_i(pi + off);
      }
      if (b1 >= 0) {
        const float iv = (lane >= 16) ? ld_f(pv + (static_cast<size_t>(b1) << 4) + (lane - 16)) : -1e30f;
        const int32_t ii = (lane >= 16) ? ld_i(pi + (static_cast<size_t>(b1) << 4) + (lane - 16)) : -1;
        if (lane >= 16) { wv = iv; wi = ii; }
        df2_warp_bitonic_merge_top16(wv, wi, lane);
      }
    } else {
      for (int b = wid; b < n_blks; b += 8) {
        const size_t off = (static_cast<size_t>(b) << 4) + (lane - 16);
        const float iv = (lane >= 16) ? ld_f(pv + off) : -1e30f;
        const int32_t ii = (lane >= 16) ? ld_i(pi + off) : -1;
        if (lane >= 16) { wv = iv; wi = ii; }
        df2_warp_bitonic_merge_top16(wv, wi, lane);
      }
    }
    if (lane < 16) {
      s_mv[(wid << 4) + lane] = wv;
      s_mi[(wid << 4) + lane] = wi;
    }
    __syncthreads();
    #pragma unroll
    for (int stride = 4; stride > 0; stride >>= 1) {
      if (wid < stride) {
        const int pw = wid + stride;
        const float iv = (lane >= 16) ? s_mv[(pw << 4) + (lane - 16)] : -1e30f;
        const int32_t ii = (lane >= 16) ? s_mi[(pw << 4) + (lane - 16)] : -1;
        const float max_iv = __shfl_sync(0xFFFFFFFFu, iv, 16);
        const int32_t max_ii = __shfl_sync(0xFFFFFFFFu, ii, 16);
        const float kth_v = __shfl_sync(0xFFFFFFFFu, wv, 15);
        const int32_t kth_i = __shfl_sync(0xFFFFFFFFu, wi, 15);
        if (df2_topk_better(max_iv, max_ii, kth_v, kth_i)) {
          if (lane >= 16) { wv = iv; wi = ii; }
          df2_warp_bitonic_merge_top16(wv, wi, lane);
          if (stride > 1 && lane < 16) {
            s_mv[(wid << 4) + lane] = wv;
            s_mi[(wid << 4) + lane] = wi;
          }
        }
      }
      if (stride > 1) __syncthreads();
    }
    if (wid == 0 && lane < top_k) {
      top_vals_row[lane] = wv;
      top_ids_row[lane]  = (wi >= 0) ? ((vocab_map != nullptr) ? __ldg(vocab_map + wi) : wi) : 0;
    }
  } else {
    float wv0 = -1e30f, wv1 = -1e30f;
    int32_t wi0 = -1, wi1 = -1;
    if (pmv != nullptr && pmi != nullptr && s_mb64 != nullptr && n_blks > 64) {
      __shared__ float   s_mbv64[64];
      __shared__ int32_t s_mbi64[64];
      float bv0 = -1e30f, bv1 = -1e30f;
      int32_t bi0 = -1, bi1 = -1, bb0 = -1, bb1 = -1;
      for (int base = 0; base < n_blks; base += 256) {
        if (base > 0 && base + (wid << 5) >= n_blks) break;
        const int b = base + (wid << 5) + lane;
        float iv = (b < n_blks) ? ld_f(pmv + b) : -1e30f;
        int32_t ii = (b < n_blks) ? ld_i(pmi + b) : -1;
        int32_t ib = (b < n_blks) ? b : -1;
        df2_warp_bitonic_sort32_desc_blk(iv, ii, ib, lane);
        if (base == 0) {
          bv0 = iv; bi0 = ii; bb0 = ib;
        } else {
          df2_warp_merge_top64_from_sorted32_blk(bv0, bi0, bb0, bv1, bi1, bb1, iv, ii, ib, lane);
        }
      }
      const int wbase = wid << 6;
      s_mv[wbase + lane]         = bv0;
      s_mi[wbase + lane]         = bi0;
      s_mb64[wbase + lane]       = bb0;
      s_mv[wbase + 32 + lane]    = bv1;
      s_mi[wbase + 32 + lane]    = bi1;
      s_mb64[wbase + 32 + lane]  = bb1;
      __syncthreads();
      // 3-stage binary-tree 12-shuffle top-64 header merge (8 -> 4 -> 2 -> 1)!
      #pragma unroll
      for (int stride = 4; stride > 0; stride >>= 1) {
        if (wid < stride) {
          const int pb = (wid + stride) << 6;
          df2_warp_merge_top64_from_sorted64_blk(
              bv0, bi0, bb0, bv1, bi1, bb1,
              s_mv[pb + lane], s_mi[pb + lane], s_mb64[pb + lane],
              s_mv[pb + 32 + lane], s_mi[pb + 32 + lane], s_mb64[pb + 32 + lane],
              lane);
          if (stride > 1) {
            s_mv[wbase + lane]        = bv0;
            s_mi[wbase + lane]        = bi0;
            s_mb64[wbase + lane]      = bb0;
            s_mv[wbase + 32 + lane]   = bv1;
            s_mi[wbase + 32 + lane]   = bi1;
            s_mb64[wbase + 32 + lane] = bb1;
          } else {
            s_mb64[lane]       = bb0;
            s_mb64[32 + lane]  = bb1;
            s_mbv64[lane]      = bv0;
            s_mbv64[32 + lane] = bv1;
            s_mbi64[lane]      = bi0;
            s_mbi64[32 + lane] = bi1;
          }
        }
        __syncthreads();
      }
      // Fast 21-shuffle bitonic load of first 4 sorted-16 blocks (k = 0..3 -> 64 sorted candidates)!
      auto load_pair_sorted32 = [&](int b0, int b1, float& ov, int32_t& oi) {
        const int blk_sel = (lane < 16) ? b0 : b1;
        const int idx_in  = (lane < 16) ? lane : (31 - lane);
        ov = (blk_sel >= 0) ? ld_f(pv + (static_cast<size_t>(blk_sel) << 4) + idx_in) : -1e30f;
        oi = (blk_sel >= 0) ? ld_i(pi + (static_cast<size_t>(blk_sel) << 4) + idx_in) : -1;
        #pragma unroll
        for (int j = 16; j > 0; j >>= 1) {
          const float pv_p = __shfl_xor_sync(0xFFFFFFFFu, ov, j);
          const int32_t pi_p = __shfl_xor_sync(0xFFFFFFFFu, oi, j);
          const int partner = lane ^ j;
          const bool take_p = (lane < partner)
              ? df2_topk_better(pv_p, pi_p, ov, oi)
              : df2_topk_better(ov, oi, pv_p, pi_p);
          if (take_p) { ov = pv_p; oi = pi_p; }
        }
      };
      load_pair_sorted32(s_mb64[wid], s_mb64[8 + wid], wv0, wi0);
      load_pair_sorted32(s_mb64[16 + wid], s_mb64[24 + wid], wv1, wi1);
      {
        const float rv1 = __shfl_sync(0xFFFFFFFFu, wv1, 31 - lane);
        const int32_t ri1 = __shfl_sync(0xFFFFFFFFu, wi1, 31 - lane);
        if (df2_topk_better(rv1, ri1, wv0, wi0)) {
          const float tv = wv0; wv0 = rv1; wv1 = tv;
          const int32_t ti = wi0; wi0 = ri1; wi1 = ti;
        } else {
          wv1 = rv1; wi1 = ri1;
        }
        #pragma unroll
        for (int j = 16; j > 0; j >>= 1) {
          const float pv_p = __shfl_xor_sync(0xFFFFFFFFu, wv0, j);
          const int32_t pi_p = __shfl_xor_sync(0xFFFFFFFFu, wi0, j);
          const int partner = lane ^ j;
          const bool take_p = (lane < partner)
              ? df2_topk_better(pv_p, pi_p, wv0, wi0)
              : df2_topk_better(wv0, wi0, pv_p, pi_p);
          if (take_p) { wv0 = pv_p; wi0 = pi_p; }
        }
        #pragma unroll
        for (int j = 16; j > 0; j >>= 1) {
          const float pv_p = __shfl_xor_sync(0xFFFFFFFFu, wv1, j);
          const int32_t pi_p = __shfl_xor_sync(0xFFFFFFFFu, wi1, j);
          const int partner = lane ^ j;
          const bool take_p = (lane < partner)
              ? df2_topk_better(pv_p, pi_p, wv1, wi1)
              : df2_topk_better(wv1, wi1, pv_p, pi_p);
          if (take_p) { wv1 = pv_p; wi1 = pi_p; }
        }
      }
      // Early block-max prune for k = 4..7 (s_mbv64 is descending -> break skips global loads!)
      #pragma unroll
      for (int k = 4; k < 8; ++k) {
        const int hidx = (k << 3) + wid;
        const int b = s_mb64[hidx];
        if (b < 0) break;
        const float kth_v = __shfl_sync(0xFFFFFFFFu, wv1, 31);
        const int32_t kth_i = __shfl_sync(0xFFFFFFFFu, wi1, 31);
        if (!df2_topk_better(s_mbv64[hidx], s_mbi64[hidx], kth_v, kth_i)) break;
        const int off = (b << 4) + lane;
        const float iv = (lane < 16) ? ld_f(pv + off) : -1e30f;
        const int32_t ii = (lane < 16) ? ld_i(pi + off) : -1;
        df2_warp_merge_top64_from_sorted16(wv0, wi0, wv1, wi1, iv, ii, lane);
      }
    } else {
      for (int b = wid; b < n_blks; b += 8) {
        const int off = (b << 4) + lane;
        const float iv = (lane < 16) ? ld_f(pv + off) : -1e30f;
        const int32_t ii = (lane < 16) ? ld_i(pi + off) : -1;
        df2_warp_merge_top64_from_sorted16(wv0, wi0, wv1, wi1, iv, ii, lane);
      }
    }
    const int wbase = wid << 6;
    s_mv[wbase + lane]      = wv0;
    s_mi[wbase + lane]      = wi0;
    s_mv[wbase + 32 + lane] = wv1;
    s_mi[wbase + 32 + lane] = wi1;
    __syncthreads();
    // 3-stage binary-tree 12-shuffle top-64 candidate merge (8 -> 4 -> 2 -> 1)!
    #pragma unroll
    for (int stride = 4; stride > 0; stride >>= 1) {
      if (wid < stride) {
        const int pb = (wid + stride) << 6;
        df2_warp_merge_top64_from_sorted64(
            wv0, wi0, wv1, wi1,
            s_mv[pb + lane], s_mi[pb + lane],
            s_mv[pb + 32 + lane], s_mi[pb + 32 + lane],
            lane);
        if (stride > 1) {
          s_mv[wbase + lane]      = wv0;
          s_mi[wbase + lane]      = wi0;
          s_mv[wbase + 32 + lane] = wv1;
          s_mi[wbase + 32 + lane] = wi1;
        }
      }
      if (stride > 1) __syncthreads();
    }
    if (wid == 0) {
      if (lane < top_k) {
        top_vals_row[lane] = wv0;
        top_ids_row[lane]  = (wi0 >= 0) ? ((vocab_map != nullptr) ? __ldg(vocab_map + wi0) : wi0) : 0;
      }
      if (lane + 32 < top_k) {
        top_vals_row[lane + 32] = wv1;
        top_ids_row[lane + 32]  = (wi1 >= 0) ? ((vocab_map != nullptr) ? __ldg(vocab_map + wi1) : wi1) : 0;
      }
    }
  }
}

// [v15] Persistent fused NVFP4 lm_head + exact Stage-1 Top-16 + Last-CTA-Out Stage-2 (top_k <= 64)
// + optional wave-6 idle-slot piggyback for raw-NVFP4 `sel_hid_w` (zero extra SMEM, -2 launches!).
// Preconditions: M <= NT * 8 (NT in {1, 2}, gridDim.y == 1), vocab_map == nullptr, pin_full_vocab == 0.
template <int NT, bool P6 = false, int K_STEP = 4>
__global__ __launch_bounds__(256, 2)
void k_df2_lm_head_nvfp4_f16in_ef_topk16_s2(
    const uint8_t* __restrict__ w_ptr, int32_t rows, int32_t cols, int32_t row_bytes,
    const __half* __restrict__ x_h, int32_t M,
    float* __restrict__ part_vals, int32_t* __restrict__ part_ids,
    uint32_t* __restrict__ g_cnt,
    float* __restrict__ top_vals, int32_t* __restrict__ top_ids, int32_t top_k,
    const uint8_t* __restrict__ sel_w_ptr, int32_t sel_rows, int32_t sel_rb, float* __restrict__ sel_y,
    float scale, float us2 = 0.0f, uint8_t p6_bo = 0u, uint8_t moe_ef = 0u) {
  static_assert(NT == 1 || NT == 2, "fused s2 supports NT in {1, 2}");
  static_assert(K_STEP == 2 || K_STEP == 4, "K_STEP must be 2 or 4");
  constexpr int M_TILE  = NT * 8;
  constexpr int R_CTA   = 128;
  constexpr int NTHR    = 256;
  constexpr int AQ_ROW  = K_STEP * 32;
  constexpr int SB_ROW  = K_STEP * 64 + 8;
  constexpr int SB_U4S  = K_STEP * 8;
  constexpr int K_SHIFT = (K_STEP == 4) ? 2 : 1;
  constexpr int L_ROWS  = (K_STEP == 4) ? 32 : 64;
  const int blk      = static_cast<int>(blockIdx.x);
  const int n_blks   = static_cast<int>(gridDim.x);
  const int r_stride = n_blks * R_CTA;
  if (M <= 0) return;
  const int rem = min(M_TILE, M);

  alignas(16) __shared__ union {
    uint8_t s_aq[2][R_CTA][AQ_ROW];
    struct {
      float    s_cand_v[8][128];  // 4,096 B
      int32_t  s_cand_i[8][128];  // 4,096 B
      uint32_t s_cnt[8];          //    32 B
      float    s_kth_v[8];        //    32 B
      int32_t  s_kth_i[8];        //    32 B
    } ep;                         // 8,288 B <= 16,384 B (K_STEP=2) / 32,768 B (K_STEP=4)
  } u_smem;
  alignas(16) __shared__ uint8_t s_as[R_CTA][32];
  alignas(16) __shared__ __half  s_b[M_TILE][SB_ROW];
  __shared__ float   s_as2[R_CTA];
  __shared__ uint8_t s_is_last[M_TILE];

  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const uint64_t ef_pol = moe_ef ? strata_l2_evict_first_policy() : 0ULL;

  const int tid    = static_cast<int>(threadIdx.x);
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int grp    = lane >> 2;
  const int t4     = lane & 3;
  const int ra0    = wid * 16 + grp;
  const int ra8    = ra0 + 8;
  const int l_row  = (K_STEP == 4) ? (tid >> 3) : (tid >> 2);
  const int l_col  = (K_STEP == 4) ? (tid & 7)  : (tid & 3);
  const int sc_row = tid >> 1;
  const int sc_col = tid & 1;
  const int nb64   = cols >> 6;

  float tv[NT];
  int32_t ti[NT];
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    tv[t] = -1e30f;
    ti[t] = -1;
  }

  for (int r_cta = blk * R_CTA; r_cta < rows; r_cta += r_stride) {
    if (tid < R_CTA) {
      if (P6 || us2 > 0.0f) {
        s_as2[tid] = us2 * scale;
      } else {
        const int rg = min(r_cta + tid, rows - 1);
        s_as2[tid] = __ldg(reinterpret_cast<const float*>(w_ptr + static_cast<size_t>(rg) * row_bytes + s2_off)) * scale;
      }
    }

    auto prefetch_stage = [&](int stage, int k0) {
      const int n_sub = (k0 + K_STEP <= nb64) ? K_STEP : (nb64 - k0);
      const int eff_rb = P6 ? q_rb : row_bytes;
      if (l_col < (n_sub << 1)) {
        const uint64_t pol = (moe_ef && (((K_STEP == 4) ? ((k0 & 4) != 0) : ((k0 & 6) == 6)) || k0 + K_STEP >= nb64))
            ? ef_pol : 0ULL;
        if (pol != 0ULL) {
          #pragma unroll
          for (int ro = 0; ro < R_CTA; ro += L_ROWS) {
            const int r_loc = ro + l_row;
            const uint8_t* rp = w_ptr + static_cast<size_t>(min(r_cta + r_loc, rows - 1)) * eff_rb;
            const int swz = ((K_STEP == 4) ? (l_col ^ (r_loc & 7)) : (l_col ^ ((r_loc >> 1) & 3))) << 4;
            cp_async_cg_16_moe_ef(&u_smem.s_aq[stage][r_loc][swz], rp + (k0 << 5) + (l_col << 4), pol);
          }
        } else {
          #pragma unroll
          for (int ro = 0; ro < R_CTA; ro += L_ROWS) {
            const int r_loc = ro + l_row;
            const uint8_t* rp = w_ptr + static_cast<size_t>(min(r_cta + r_loc, rows - 1)) * eff_rb;
            const int swz = ((K_STEP == 4) ? (l_col ^ (r_loc & 7)) : (l_col ^ ((r_loc >> 1) & 3))) << 4;
            cp_async_cg_16_l2(&u_smem.s_aq[stage][r_loc][swz], rp + (k0 << 5) + (l_col << 4));
          }
        }
      }
      cp_async_commit_v9();
    };

    float acc[NT * 4];
    #pragma unroll
    for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

    if (nb64 > 0) prefetch_stage(0, 0);

    #pragma unroll 1
    for (int k0 = 0; k0 < nb64; k0 += K_STEP) {
      const int stage = (k0 >> K_SHIFT) & 1;
      const int next  = stage ^ 1;
      const int n_sub = (k0 + K_STEP <= nb64) ? K_STEP : (nb64 - k0);
      const bool has_next = (k0 + K_STEP < nb64);
      if (has_next) prefetch_stage(next, k0 + K_STEP);

      if ((k0 & 7) == 0) {
        const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
        if constexpr (P6) {
          const uint32_t bo4 = static_cast<uint32_t>(p6_bo) * 0x01010101u;
          const bool p6_u2_ok = (n_sc_u4 == 2) && ((s6_rb & 7) == 0) &&
                                ((cols & 511) == 0) &&
                                ((reinterpret_cast<uintptr_t>(w_ptr) & 7u) == 0u);
          if (p6_u2_ok) {
            const int r_b = tid >> 2;
            const int c_s = tid & 3;
            const int grp4 = lane & ~3;
            #pragma unroll
            for (int ro = 0; ro < R_CTA; ro += 64) {
              const int r_s = ro + r_b;
              const int sc_rg = min(r_cta + r_s, rows - 1);
              const uint2* sp2 = reinterpret_cast<const uint2*>(
                  w_ptr + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(sc_rg) * s6_rb + k0 * 3);
              const uint2 w = (c_s < 3) ? __ldg(sp2 + c_s) : make_uint2(0u, 0u);
              const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 0);
              const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 0);
              const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 1);
              const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 1);
              const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 2);
              const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 2);
              if (c_s == 0) {
                reinterpret_cast<uint4*>(s_as[r_s])[0 ^ ((r_s >> 2) & 1)] =
                    nvfp4_p6_unpack16(a0, a1, a2, bo4);
              } else if (c_s == 1) {
                reinterpret_cast<uint4*>(s_as[r_s])[1 ^ ((r_s >> 2) & 1)] =
                    nvfp4_p6_unpack16(b0, b1, b2, bo4);
              }
            }
          } else if (sc_col < n_sc_u4) {
            const int sc_rg = min(r_cta + sc_row, rows - 1);
            const uint8_t* sc_rp = w_ptr + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(sc_rg) * s6_rb;
            const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(sc_rp + k0 * 3 + sc_col * 12);
            reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
                nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), bo4);
          }
        } else if (sc_col < n_sc_u4) {
          const int sc_rg = min(r_cta + sc_row, rows - 1);
          const uint8_t* sc_rp = w_ptr + static_cast<size_t>(sc_rg) * row_bytes + sc_off;
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              __ldg(reinterpret_cast<const uint4*>(sc_rp + (k0 << 2) + (sc_col << 4)));
        }
      }

      const int b_lim = n_sub << 3;
      #pragma unroll
      for (int idx = tid; idx < M_TILE * SB_U4S; idx += NTHR) {
        const int ti_b = (K_STEP == 4) ? (idx >> 5) : (idx >> 4);
        const int b_tj = idx & (SB_U4S - 1);
        uint4 hv = make_uint4(0u, 0u, 0u, 0u);
        if (ti_b < rem && b_tj < b_lim) {
          hv = __ldg(reinterpret_cast<const uint4*>(
              x_h + static_cast<size_t>(ti_b) * cols + (k0 << 6) + (b_tj << 3)));
        }
        *reinterpret_cast<uint4*>(&s_b[ti_b][b_tj << 3]) = hv;
      }

      if (has_next) cp_async_wait_v9<1>();
      else          cp_async_wait_v9<0>();
      __syncthreads();

      const int n_k16 = n_sub << 2;
      const int sc_a_base = (K_STEP == 4)
          ? ((((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4)
          : (((((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4) + ((k0 & 2) << 2));
      auto exec_k16 = [&](int s) {
        const __half2 hs0 = fp8_scale_to_h2_for_fp4(s_as[ra0][sc_a_base + s]);
        const __half2 hs8 = fp8_scale_to_h2_for_fp4(s_as[ra8][sc_a_base + s]);
        const int q_sw = (K_STEP == 4)
            ? ((((s >> 1) ^ (grp & 7)) << 4) + ((s & 1) << 3) + t4)
            : ((((s >> 1) ^ ((grp >> 1) & 3)) << 4) + ((s & 1) << 3) + t4);
        const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(u_smem.s_aq[stage][ra0][q_sw]),     hs0);
        const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(u_smem.s_aq[stage][ra8][q_sw]),     hs8);
        const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(u_smem.s_aq[stage][ra0][q_sw + 4]), hs0);
        const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(u_smem.s_aq[stage][ra8][q_sw + 4]), hs8);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
        const int sb_off = (s << 4) + (t4 << 1);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok_b = (t << 3) + grp;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off + 8]);
          mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                           a0, a1, a2, a3, b0, b1);
        }
      };
      if (n_sub == K_STEP) {
        if constexpr (K_STEP == 4 && NT == 1) {
          #pragma unroll
          for (int s = 0; s < K_STEP * 4; ++s) exec_k16(s);
        } else {
          #pragma unroll 2
          for (int s = 0; s < K_STEP * 4; ++s) exec_k16(s);
        }
      } else {
        for (int s = 0; s < n_k16; ++s) exec_k16(s);
      }
      if (has_next) __syncthreads();
    }

    __syncthreads();

    const int r0 = r_cta + ra0;
    const int r8 = r_cta + ra8;
    const int loc0 = t4 << 1;
    const int loc1 = loc0 + 1;
    const float ws2_0 = s_as2[ra0];
    const float ws2_8 = s_as2[ra8];
    const bool is_tile0 = (r_cta == blk * R_CTA);
    const bool more_tiles = (r_cta + r_stride < rows);

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int rem_t = min(8, rem - (t << 3));
      if (rem_t > 0) {
        if (is_tile0) {
          const int sb0 = (wid << 3) + grp;
          const int sb1 = sb0 + 64;
          if (loc0 < rem_t) {
            const float v0 = acc[4 * t + 0] * ws2_0;
            const float v2 = acc[4 * t + 2] * ws2_8;
            const bool ok0 = (r0 < rows) && df2_topk_better(v0, r0, -1e30f, -1);
            const bool ok2 = (r8 < rows) && df2_topk_better(v2, r8, -1e30f, -1);
            u_smem.ep.s_cand_v[loc0][sb0] = ok0 ? v0 : -1e30f;
            u_smem.ep.s_cand_i[loc0][sb0] = ok0 ? r0 : -1;
            u_smem.ep.s_cand_v[loc0][sb1] = ok2 ? v2 : -1e30f;
            u_smem.ep.s_cand_i[loc0][sb1] = ok2 ? r8 : -1;
          }
          if (loc1 < rem_t) {
            const float v1 = acc[4 * t + 1] * ws2_0;
            const float v3 = acc[4 * t + 3] * ws2_8;
            const bool ok1 = (r0 < rows) && df2_topk_better(v1, r0, -1e30f, -1);
            const bool ok3 = (r8 < rows) && df2_topk_better(v3, r8, -1e30f, -1);
            u_smem.ep.s_cand_v[loc1][sb0] = ok1 ? v1 : -1e30f;
            u_smem.ep.s_cand_i[loc1][sb0] = ok1 ? r0 : -1;
            u_smem.ep.s_cand_v[loc1][sb1] = ok3 ? v3 : -1e30f;
            u_smem.ep.s_cand_i[loc1][sb1] = ok3 ? r8 : -1;
          }
          __syncthreads();
          if (wid < rem_t) {
            #pragma unroll
            for (int c0 = 0; c0 < 128; c0 += 16) {
              if (lane >= 16) {
                const int idx = c0 + (lane - 16);
                tv[t] = u_smem.ep.s_cand_v[wid][idx];
                ti[t] = u_smem.ep.s_cand_i[wid][idx];
              }
              df2_warp_bitonic_merge_top16(tv[t], ti[t], lane);
            }
          }
        } else {
          if (lane == 15 && wid < rem_t) {
            u_smem.ep.s_kth_v[wid] = tv[t];
            u_smem.ep.s_kth_i[wid] = ti[t];
          }
          if (tid < 8) u_smem.ep.s_cnt[tid] = 0u;
          __syncthreads();

          bool any_hit = false;
          auto push_cand = [&](int loc, float v, int32_t rid) {
            if (loc < rem_t && rid < rows &&
                df2_topk_better(v, rid, u_smem.ep.s_kth_v[loc], u_smem.ep.s_kth_i[loc])) {
              const uint32_t idx = atomicAdd(&u_smem.ep.s_cnt[loc], 1u);
              u_smem.ep.s_cand_v[loc][idx] = v;
              u_smem.ep.s_cand_i[loc][idx] = rid;
              any_hit = true;
            }
          };
          push_cand(loc0, acc[4 * t + 0] * ws2_0, r0);
          push_cand(loc0, acc[4 * t + 2] * ws2_8, r8);
          push_cand(loc1, acc[4 * t + 1] * ws2_0, r0);
          push_cand(loc1, acc[4 * t + 3] * ws2_8, r8);
          const bool any_hit_cta = __syncthreads_or(any_hit);
          if (any_hit_cta && wid < rem_t) {
            const int n_hit = static_cast<int>(u_smem.ep.s_cnt[wid]);
            for (int c0 = 0; c0 < n_hit; c0 += 16) {
              if (lane >= 16) {
                const int idx = c0 + (lane - 16);
                if (idx < n_hit) {
                  tv[t] = u_smem.ep.s_cand_v[wid][idx];
                  ti[t] = u_smem.ep.s_cand_i[wid][idx];
                } else {
                  tv[t] = -1e30f;
                  ti[t] = -1;
                }
              }
              df2_warp_bitonic_merge_top16(tv[t], ti[t], lane);
            }
          }
          if (any_hit_cta && (((t + 1) < NT && ((t + 1) << 3) < rem) || more_tiles)) {
            __syncthreads();
          }
        }
        if (is_tile0 && (((t + 1) < NT && ((t + 1) << 3) < rem) || more_tiles)) {
          __syncthreads();
        }
      }
    }
  }

  // Publish per-CTA top-16 to L2, fence, and signal per-token arrival counter.
  if (tid < M_TILE) s_is_last[tid] = 0u;
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok = (t << 3) + wid;
    if (tok < rem && lane < 16) {
      const size_t out_off = (static_cast<size_t>(tok) * n_blks + blk) * 16u + lane;
      part_vals[out_off] = tv[t];
      part_ids[out_off]  = ti[t];
    }
  }
  __threadfence();
  __syncthreads();
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok = (t << 3) + wid;
    if (tok < rem && lane == 0) {
      const uint32_t prev = atomicAdd(&g_cnt[tok], 1u);
      if (prev == static_cast<uint32_t>(n_blks - 1)) s_is_last[tok] = 1u;
    }
  }
  __syncthreads();

  float* s_mv = &u_smem.ep.s_cand_v[0][0];
  int32_t* s_mi = &u_smem.ep.s_cand_i[0][0];
  for (int tok = 0; tok < rem; ++tok) {
    if (s_is_last[tok]) {
      const size_t pbase = static_cast<size_t>(tok) * static_cast<size_t>(n_blks) * 16u;
      const size_t obase = static_cast<size_t>(tok) * static_cast<size_t>(top_k);
      df2_stage2_cta_merge<true>(
          part_vals + pbase, part_ids + pbase, n_blks, top_k,
          top_vals + obase, top_ids + obase, s_mv, s_mi, wid, lane);
      __syncthreads();
      if (tid == 0) g_cnt[tok] = 0u;
    }
  }

  // Wave-6 idle-slot piggyback for raw-NVFP4 `sel_hid_w` (2 tiles of R_CTA=128).
  const int sel_gx = (sel_w_ptr != nullptr && sel_rows > 0) ? (sel_rows >> 7) : 0;
  if (sel_gx > 0 && blk >= n_blks - sel_gx) {
    __syncthreads();
    const int sel_r_cta = (blk - (n_blks - sel_gx)) * R_CTA;
    if (tid < R_CTA) {
      const int rg = min(sel_r_cta + tid, sel_rows - 1);
      s_as2[tid] = __ldg(reinterpret_cast<const float*>(sel_w_ptr + static_cast<size_t>(rg) * sel_rb + s2_off)) * scale;
    }
    auto prefetch_sel = [&](int stage, int k0) {
      const int n_sub = (k0 + K_STEP <= nb64) ? K_STEP : (nb64 - k0);
      if (l_col < (n_sub << 1)) {
        #pragma unroll
        for (int ro = 0; ro < R_CTA; ro += L_ROWS) {
          const int r_loc = ro + l_row;
          const uint8_t* rp = sel_w_ptr + static_cast<size_t>(min(sel_r_cta + r_loc, sel_rows - 1)) * sel_rb;
          const int swz = ((K_STEP == 4) ? (l_col ^ (r_loc & 7)) : (l_col ^ ((r_loc >> 1) & 3))) << 4;
          cp_async_cg_16_l2(&u_smem.s_aq[stage][r_loc][swz], rp + (k0 << 5) + (l_col << 4));
        }
      }
      cp_async_commit_v9();
    };
    float sacc[NT * 4];
    #pragma unroll
    for (int i = 0; i < NT * 4; ++i) sacc[i] = 0.0f;
    if (nb64 > 0) prefetch_sel(0, 0);
    #pragma unroll 1
    for (int k0 = 0; k0 < nb64; k0 += K_STEP) {
      const int stage = (k0 >> K_SHIFT) & 1;
      const int next  = stage ^ 1;
      const int n_sub = (k0 + K_STEP <= nb64) ? K_STEP : (nb64 - k0);
      const bool has_next = (k0 + K_STEP < nb64);
      if (has_next) prefetch_sel(next, k0 + K_STEP);
      if ((k0 & 7) == 0) {
        const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
        if (sc_col < n_sc_u4) {
          const int sc_rg = min(sel_r_cta + sc_row, sel_rows - 1);
          const uint8_t* sc_rp = sel_w_ptr + static_cast<size_t>(sc_rg) * sel_rb + sc_off;
          reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              __ldg(reinterpret_cast<const uint4*>(sc_rp + (k0 << 2) + (sc_col << 4)));
        }
      }
      const int b_lim = n_sub << 3;
      #pragma unroll
      for (int idx = tid; idx < M_TILE * SB_U4S; idx += NTHR) {
        const int ti_b = (K_STEP == 4) ? (idx >> 5) : (idx >> 4);
        const int b_tj = idx & (SB_U4S - 1);
        uint4 hv = make_uint4(0u, 0u, 0u, 0u);
        if (ti_b < rem && b_tj < b_lim) {
          hv = __ldg(reinterpret_cast<const uint4*>(
              x_h + static_cast<size_t>(ti_b) * cols + (k0 << 6) + (b_tj << 3)));
        }
        *reinterpret_cast<uint4*>(&s_b[ti_b][b_tj << 3]) = hv;
      }
      if (has_next) cp_async_wait_v9<1>();
      else          cp_async_wait_v9<0>();
      __syncthreads();
      const int n_k16 = n_sub << 2;
      const int sc_a_base = (K_STEP == 4)
          ? ((((k0 >> 2) & 1) ^ ((grp >> 2) & 1)) << 4)
          : (((((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4) + ((k0 & 2) << 2));
      auto exec_sel_k16 = [&](int s) {
        const __half2 hs0 = fp8_scale_to_h2_for_fp4(s_as[ra0][sc_a_base + s]);
        const __half2 hs8 = fp8_scale_to_h2_for_fp4(s_as[ra8][sc_a_base + s]);
        const int q_sw = (K_STEP == 4)
            ? ((((s >> 1) ^ (grp & 7)) << 4) + ((s & 1) << 3) + t4)
            : ((((s >> 1) ^ ((grp >> 1) & 3)) << 4) + ((s & 1) << 3) + t4);
        const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(u_smem.s_aq[stage][ra0][q_sw]),     hs0);
        const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(u_smem.s_aq[stage][ra8][q_sw]),     hs8);
        const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(u_smem.s_aq[stage][ra0][q_sw + 4]), hs0);
        const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(u_smem.s_aq[stage][ra8][q_sw + 4]), hs8);
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
        const int sb_off = (s << 4) + (t4 << 1);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok_b = (t << 3) + grp;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off + 8]);
          mma_m16n8k16_f16(sacc[4 * t + 0], sacc[4 * t + 1], sacc[4 * t + 2], sacc[4 * t + 3],
                           a0, a1, a2, a3, b0, b1);
        }
      };
      if (n_sub == K_STEP) {
        #pragma unroll 2
        for (int s = 0; s < K_STEP * 4; ++s) exec_sel_k16(s);
      } else {
        for (int s = 0; s < n_k16; ++s) exec_sel_k16(s);
      }
      if (has_next) __syncthreads();
    }
    const int sr0 = sel_r_cta + ra0;
    const int sr8 = sel_r_cta + ra8;
    const float sws0 = s_as2[ra0];
    const float sws8 = s_as2[ra8];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (sr0 < sel_rows) {
        if (tok0 < rem) sel_y[static_cast<size_t>(tok0) * sel_rows + sr0] = sacc[4 * t + 0] * sws0;
        if (tok1 < rem) sel_y[static_cast<size_t>(tok1) * sel_rows + sr0] = sacc[4 * t + 1] * sws0;
      }
      if (sr8 < sel_rows) {
        if (tok0 < rem) sel_y[static_cast<size_t>(tok0) * sel_rows + sr8] = sacc[4 * t + 2] * sws8;
        if (tok1 < rem) sel_y[static_cast<size_t>(tok1) * sel_rows + sr8] = sacc[4 * t + 3] * sws8;
      }
    }
  }
}
#endif  // !STRATA_HIP_AMD

// 128-bit coalesced Q8_128 x on-the-fly Q8_128 __dp4a GEMM (0 extra quant kernel, 0/0 spills!)
// 8 warps = 8 output rows/CTA; streams x[BM, 512] -> quantizes into SMEM sx_q[BM][512] + sx_sc[BM][16]!
template <int BM>
__global__ __launch_bounds__(256, (BM <= 8) ? 4 : 2)
void k_df2_gemm_q8_128_dp4a(
    const int8_t* __restrict__ wq,
    const __half* __restrict__ wsc,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t rows, int32_t cols, int32_t M) {
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int r = blockIdx.x * 8 + wid;
  if (r >= rows) return;

  alignas(16) __shared__ int8_t sx_q[BM][512];
  __shared__ float sx_sc[BM][16];  // 16 x 32-elem activation blocks per k0=512 (4x finer than 128!)

  float acc[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  const int8_t* rp = wq + static_cast<size_t>(r) * cols;
  const __half* sp = wsc + static_cast<size_t>(r) * (cols >> 7);

  const int b_loc_q = wid & 3;  // 0..3 (128-elem slice -> 4 x 32-elem blocks = 8 lanes each!)
  const int m_pair  = wid >> 2; // 0 or 1
  const int sb32_q  = (b_loc_q << 2) + (lane >> 3);  // 0..15

  for (int k0 = 0; k0 < cols; k0 += 512) {
    #pragma unroll
    for (int m0 = 0; m0 < BM; m0 += 2) {
      const int m = m0 + m_pair;
      if (m < M) {
        const float4 fv = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * cols + k0 + b_loc_q * 128) + lane);
        float am = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
        const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 0.0f;
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        if ((lane & 7) == 0) sx_sc[m][sb32_q] = sc;
        const int q0 = __float2int_rn(fv.x * inv);
        const int q1 = __float2int_rn(fv.y * inv);
        const int q2 = __float2int_rn(fv.z * inv);
        const int q3 = __float2int_rn(fv.w * inv);
        const uint32_t packed = (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
        reinterpret_cast<uint32_t*>(sx_q[m] + b_loc_q * 128)[lane] = packed;
      } else if (m < BM) {
        if ((lane & 7) == 0) sx_sc[m][sb32_q] = 0.0f;
        reinterpret_cast<uint32_t*>(sx_q[m] + b_loc_q * 128)[lane] = 0u;
      }
    }
    __syncthreads();

    const int blk128 = lane >> 3;  // 0..3 (weight scale block)
    const int blk32  = lane >> 1;  // 0..15 (activation scale block: 16 elems/lane -> 100% inside 1 blk32!)
    const float w_s = __half2float(__ldg(sp + (k0 >> 7) + blk128));
    const int4 w4 = __ldg(reinterpret_cast<const int4*>(rp + k0) + lane);

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        const int4 x4 = reinterpret_cast<const int4*>(sx_q[m])[lane];
        int isum = 0;
        isum = __dp4a(w4.x, x4.x, isum);
        isum = __dp4a(w4.y, x4.y, isum);
        isum = __dp4a(w4.z, x4.z, isum);
        isum = __dp4a(w4.w, x4.w, isum);
        acc[m] = fmaf(static_cast<float>(isum), w_s * sx_sc[m][blk32], acc[m]);
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    float v = acc[m];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    if (lane == 0 && m < M) y[static_cast<size_t>(m) * rows + r] = v;
  }
}

// Race-free value-passing scalar setters (passed by value in GPU command packet — zero host pinned race!)
__global__ __launch_bounds__(32)
void k_df2_set_i32(int32_t* __restrict__ dst, int32_t val) {
  if (threadIdx.x == 0) *dst = val;
}

__global__ __launch_bounds__(32)
void k_df2_set_i32_pair(int32_t* __restrict__ a, int32_t va, int32_t* __restrict__ b, int32_t vb) {
  if (threadIdx.x == 0) { *a = va; *b = vb; }
}

__global__ __launch_bounds__(32)
void k_df2_set_ctrl(int32_t* __restrict__ a, int32_t va, int32_t* __restrict__ b, int32_t vb,
                    float* __restrict__ c, float vc) {
  if (threadIdx.x == 0) { *a = va; *b = vb; *c = vc; }
}

// Setup draft block token IDs [anchor, mask, ..., mask] and positions [pos0 .. pos0+B-1]
__global__ __launch_bounds__(32)
void k_df2_setup_inputs(
    const int32_t* __restrict__ d_anchor_tok,
    const int32_t* __restrict__ d_pos0,
    int32_t mask_token_id, int32_t B_df,
    int32_t* __restrict__ d_df_toks,
    int32_t* __restrict__ d_df_pos) {
  const int i = threadIdx.x;
  if (i >= B_df) return;
  const int32_t anc = *d_anchor_tok;
  const int32_t p0  = *d_pos0;
  d_df_toks[i] = (i == 0) ? anc : mask_token_id;
  d_df_pos[i]  = p0 + i;
}

// Batched setup of B packed draft blocks: block b occupies [b*B_df .. b*B_df + B_df - 1]
__global__ __launch_bounds__(32)
void k_df2_setup_inputs_batch(
    const int32_t* __restrict__ d_b_anchor_tok,
    const int32_t* __restrict__ d_b_pos0,
    int32_t mask_token_id, int32_t B, int32_t B_df,
    int32_t* __restrict__ d_b_df_toks,
    int32_t* __restrict__ d_b_df_pos,
    const int32_t* __restrict__ d_seed_prefix_toks = nullptr,
    int32_t seed_prefix_k = 0) {
  const int b = blockIdx.x;
  const int i = threadIdx.x;
  if (b >= B || i >= B_df) return;
  const int32_t anc = d_b_anchor_tok[b];
  const int32_t p0  = d_b_pos0[b];
  const int32_t idx = b * B_df + i;
  if (i == 0) {
    d_b_df_toks[idx] = anc;
  } else if (d_seed_prefix_toks != nullptr && b == 0 && i <= seed_prefix_k) {
    d_b_df_toks[idx] = d_seed_prefix_toks[i - 1];
  } else {
    d_b_df_toks[idx] = mask_token_id;
  }
  d_b_df_pos[idx]  = p0 + i;
}

// Exact IEEE power-of-4 scale folding into NeuTR rsqrt27 ([1e-6, 16384]):
// DFlash2 internal residuals legitimately reach ~7.5e+5 (var ~1e+9); folding x -> x / 16^k
// is an exact exponent decrement (0 mantissa loss) and preserves unsafe_excess == 0.000000!
__device__ __forceinline__ float df2_eval_rsqrt_folded(
    int is_neutr, const FastSplineTables& tbl, float x, float* ex_acc, float* tl_acc) {
  if (!is_neutr) return rsqrtf(x);
  if (!isfinite(x) || x <= 0.0f) {
    if (ex_acc) *ex_acc += 1.0f;
    return eval_rsqrt(is_neutr, tbl, x, ex_acc, tl_acc);
  }
  float sc = 1.0f;
  for (int it = 0; it < 32 && x > 4096.0f; ++it) { x *= (1.0f / 16.0f); sc *= 0.25f; }
  for (int it = 0; it < 32 && x > 0.0f && x < 1e-4f; ++it) { x *= 16.0f; sc *= 4.0f; }
  return eval_rsqrt(is_neutr, tbl, x, ex_acc, tl_acc) * sc;
}

// Zero-stack Cody-Waite FP64 range reduction + FP32 degree-7/8 minimax sincos (<=2 ULP for all int32 pos).
// Eliminates libdevice Payne-Hanek's 32B .local stack frame in all 8 RoPE/KV-prep/attention kernels.
__device__ __forceinline__ float2 df2_sincosf(float ang) {
  static constexpr double kInvPi2 = 0.63661977236758138243;
  static constexpr double kPi2Hi  = 1.57079632679489655800;
  static constexpr double kPi2Lo  = 6.12323399573676603587e-17;
  static constexpr float  kS1     = -1.6666654611e-01f;
  static constexpr float  kS2     =  8.3321608540e-03f;
  static constexpr float  kS3     = -1.9515295891e-04f;
  static constexpr float  kC1     =  4.1666641800e-02f;
  static constexpr float  kC2     = -1.3887316300e-03f;
  static constexpr float  kC3     =  2.4433157100e-05f;

  const double ang_d = static_cast<double>(ang);
  const double q_d   = rint(ang_d * kInvPi2);
  const double r_d   = fma(-q_d, kPi2Lo, fma(-q_d, kPi2Hi, ang_d));
  const float  r     = static_cast<float>(r_d);
  const float  r2    = r * r;
  const float  s     = fmaf(r * r2, fmaf(r2, fmaf(r2, kS3, kS2), kS1), r);
  const float  c     = fmaf(r2 * r2, fmaf(r2, fmaf(r2, kC3, kC2), kC1), fmaf(-0.5f, r2, 1.0f));
  const int32_t q    = static_cast<int32_t>(q_d);
  float out_s = (q & 1) ? c : s;
  float out_c = (q & 1) ? -s : c;
  if (q & 2) {
    out_s = -out_s;
    out_c = -out_c;
  }
  return make_float2(out_s, out_c);
}

// RMSNorm (standard 1.0-centered Qwen3 norm, certified folded eval_rsqrt) -> FP32 (+ optional fused clamped FP16)
__global__ __launch_bounds__(256)
void k_df2_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    int32_t H, int32_t M, float eps,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    const float* __restrict__ bias = nullptr,
    __half* __restrict__ out_f16 = nullptr) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;
  const float* row = x + static_cast<size_t>(m) * H;
  float* dst = out_f32 + static_cast<size_t>(m) * H;
  __half* dst_h = out_f16 ? (out_f16 + static_cast<size_t>(m) * H) : nullptr;

  __shared__ float s_buf[4096];
  __shared__ float s_red[8];
  __shared__ float s_inv;

  float sq = 0.0f;
  for (int i = tid; i < H; i += 256) {
    const float v = row[i] + (bias ? __ldg(bias + i) : 0.0f);
    s_buf[i] = v;
    sq += v * v;
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) s_red[wid] = sq;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < 8) ? s_red[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
    if (lane == 0) {
      float ex = 0.0f, tl = 0.0f;
      s_inv = df2_eval_rsqrt_folded(is_neutr, tbl, tot / static_cast<float>(H) + eps, &ex, &tl);
      if (is_neutr) {
        if (ex != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex);
        if (tl != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl);
      }
    }
  }
  __syncthreads();
  const float inv = s_inv;
  for (int i = tid; i < H; i += 256) {
    const float v = (s_buf[i] * inv) * __ldg(w + i);
    dst[i] = v;
    if (dst_h) dst_h[i] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
  }
}

// RMSNorm packing ONLY draft positions t=1..draft_k from [B, B_df, H] -> contiguous [B*draft_k, H] FP32 (+ optional clamped FP16)
__global__ __launch_bounds__(256)
void k_df2_rmsnorm_draft_pos_batch_f32(
    const float* __restrict__ x_blocks,  // [B * B_df, H] where B_df = draft_k + 1
    const float* __restrict__ w,
    float* __restrict__ out_f32,         // [B * draft_k, H]
    int32_t H, int32_t B, int32_t draft_k, float eps,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    __half* __restrict__ out_f16 = nullptr) {
  const int p = blockIdx.x;
  const int M_out = B * draft_k;
  if (p >= M_out) return;
  const int b = p / draft_k;
  const int i = p % draft_k;
  const int src_m = b * (draft_k + 1) + (i + 1);
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;
  const float* row = x_blocks + static_cast<size_t>(src_m) * H;
  float* dst = out_f32 + static_cast<size_t>(p) * H;
  __half* dst_h = out_f16 ? (out_f16 + static_cast<size_t>(p) * H) : nullptr;

  __shared__ float s_buf[4096];
  __shared__ float s_red[8];
  __shared__ float s_inv;

  float sq = 0.0f;
  for (int c = tid; c < H; c += 256) {
    const float v = row[c];
    s_buf[c] = v;
    sq += v * v;
  }
  sq = warp_reduce_sum(sq);
  if (lane == 0) s_red[wid] = sq;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < 8) ? s_red[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
    if (lane == 0) {
      float ex = 0.0f, tl = 0.0f;
      s_inv = df2_eval_rsqrt_folded(is_neutr, tbl, tot / static_cast<float>(H) + eps, &ex, &tl);
      if (is_neutr) {
        if (ex != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex);
        if (tl != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl);
      }
    }
  }
  __syncthreads();
  const float inv = s_inv;
  for (int c = tid; c < H; c += 256) {
    const float v = (s_buf[c] * inv) * __ldg(w + c);
    dst[c] = v;
    if (dst_h) dst_h[c] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
  }
}

// Causal 2-tap grouped dynamic convolution for DFlash2 (kernel_size=2, group_size=16) -> FP32 (+ optional clamped FP16)
// `block_stride` isolates packed B > 1 blocks so local_t == 0 NEVER leaks from block b-1!
template <int SIDE, bool ADD_RESID>
__global__ __launch_bounds__(256)
void k_df2_dyn_conv_f32(
    const float* __restrict__ hidden,
    const float* __restrict__ dynamic,
    const float* __restrict__ base,
    const float* __restrict__ resid,
    float* __restrict__ out_f32,
    int32_t M_tot, int32_t H, int32_t group_size,
    int32_t block_stride = 0,
    __half* __restrict__ out_f16 = nullptr) {
  const int m = blockIdx.x;
  if (m >= M_tot) return;
  const int stride = (block_stride > 0) ? block_stride : M_tot;
  const int local_t = m % stride;
  const int tid = threadIdx.x;
  const int n_groups = H / group_size;
  const size_t dyn_base = (static_cast<size_t>(m) * 4 + SIDE * 2) * n_groups;
  __half* dst_h = out_f16 ? (out_f16 + static_cast<size_t>(m) * H) : nullptr;

  for (int c = tid; c < H; c += 256) {
    const int g = c / group_size;
    const float w0 = __ldg(dynamic + dyn_base + g) + __ldg(base + (SIDE * 2 + 0) * H + c);
    const float w1 = __ldg(dynamic + dyn_base + n_groups + g) + __ldg(base + (SIDE * 2 + 1) * H + c);
    float v = w0 * hidden[static_cast<size_t>(m) * H + c];
    if (local_t > 0) v = fmaf(w1, hidden[static_cast<size_t>(m - 1) * H + c], v);
    if constexpr (ADD_RESID) v += resid[static_cast<size_t>(m) * H + c];
    if (out_f32 != nullptr) out_f32[static_cast<size_t>(m) * H + c] = v;
    if (dst_h) dst_h[c] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
  }
}

// [v15 + v17.3] High-occupancy 2D-grid vectorized float4 / uint2(half2x2) dynamic conv + PDL.
// Grid: dim3((H4 + 127) / 128, M_tot), Block: 128 -> 4x more SM parallelism at M=8, 0 loop, pre-PDL weight/x prefetch!
// Precondition: (H & 3) == 0, (group_size & 3) == 0 (all 4 floats share 1 group g!).
template <int SIDE, bool ADD_RESID>
__global__ __launch_bounds__(128)
void k_df2_dyn_conv_f32_vec4(
    const float* __restrict__ hidden,
    const float* __restrict__ dynamic,
    const float* __restrict__ base,
    const float* __restrict__ resid,
    float* __restrict__ out_f32,
    int32_t M_tot, int32_t H, int32_t group_size,
    int32_t block_stride = 0,
    __half* __restrict__ out_f16 = nullptr) {
  const int m = static_cast<int>(blockIdx.y);
  const int H4 = H >> 2;
  const int c4 = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
  if (m >= M_tot || c4 >= H4) return;
  const int stride = (block_stride > 0) ? block_stride : M_tot;
  const int local_t = m % stride;
  const int n_groups = (group_size == 16) ? (H >> 4) : (H / group_size);
  const size_t dyn_base = (static_cast<size_t>(m) * 4 + SIDE * 2) * static_cast<size_t>(n_groups);
  const int g = (group_size == 16) ? (c4 >> 2) : ((c4 << 2) / group_size);

  const float4* __restrict__ hid_cur4  = reinterpret_cast<const float4*>(hidden + static_cast<size_t>(m) * H);
  const float4* __restrict__ hid_prev4 = (local_t > 0) ? reinterpret_cast<const float4*>(hidden + static_cast<size_t>(m - 1) * H) : nullptr;
  const float4* __restrict__ b0_4 = reinterpret_cast<const float4*>(base + (SIDE * 2 + 0) * H);
  const float4* __restrict__ b1_4 = reinterpret_cast<const float4*>(base + (SIDE * 2 + 1) * H);
  const float4* __restrict__ res4 = ADD_RESID ? reinterpret_cast<const float4*>(resid + static_cast<size_t>(m) * H) : nullptr;
  float4* __restrict__ dst4 = (out_f32 != nullptr) ? reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * H) : nullptr;
  uint2* __restrict__ dst_u2 = (out_f16 != nullptr) ? reinterpret_cast<uint2*>(out_f16 + static_cast<size_t>(m) * H) : nullptr;

  // Pre-load ONLY static read-only conv_base weights BEFORE strata_pdl_wait();
  // read dynamic hidden (d_x / d_conv) strictly AFTER strata_pdl_wait() for multi-hop PDL safety!
  const float4 bv0 = __ldg(b0_4 + c4);
  const float4 bv1 = (local_t > 0) ? __ldg(b1_4 + c4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  strata_pdl_wait();
  const float4 hc = __ldg(hid_cur4 + c4);
  const float4 hp = (local_t > 0) ? __ldg(hid_prev4 + c4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  const float d0 = __ldg(dynamic + dyn_base + g);
  float4 v;
  v.x = (d0 + bv0.x) * hc.x;
  v.y = (d0 + bv0.y) * hc.y;
  v.z = (d0 + bv0.z) * hc.z;
  v.w = (d0 + bv0.w) * hc.w;
  if (local_t > 0) {
    const float d1 = __ldg(dynamic + dyn_base + n_groups + g);
    v.x = fmaf(d1 + bv1.x, hp.x, v.x);
    v.y = fmaf(d1 + bv1.y, hp.y, v.y);
    v.z = fmaf(d1 + bv1.z, hp.z, v.z);
    v.w = fmaf(d1 + bv1.w, hp.w, v.w);
  }
  if constexpr (ADD_RESID) {
    const float4 rv = __ldg(res4 + c4);
    v.x += rv.x; v.y += rv.y; v.z += rv.z; v.w += rv.w;
  }
  if (dst4 != nullptr) dst4[c4] = v;
  if (dst_u2 != nullptr) {
    const __half2 h0 = __floats2half2_rn(fminf(fmaxf(v.x, -65000.0f), 65000.0f), fminf(fmaxf(v.y, -65000.0f), 65000.0f));
    const __half2 h1 = __floats2half2_rn(fminf(fmaxf(v.z, -65000.0f), 65000.0f), fminf(fmaxf(v.w, -65000.0f), 65000.0f));
    dst_u2[c4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
  }
  strata_pdl_launch_dependents();
}

template <int SIDE, bool ADD_RESID>
static inline void launch_df2_dyn_conv_f32_vec4(
    const float* hidden, const float* dynamic, const float* base, const float* resid,
    float* out_f32, int32_t M_tot, int32_t H, int32_t group_size, int32_t block_stride,
    __half* out_f16, cudaStream_t stream) {
  if (M_tot <= 0 || H <= 0) return;
  const int32_t H4 = H >> 2;
  dim3 g_dc(static_cast<unsigned>((H4 + 127) >> 7), static_cast<unsigned>(M_tot));
  strata_launch_pdl_direct(
      df2_pdl_enabled(), k_df2_dyn_conv_f32_vec4<SIDE, ADD_RESID>,
      g_dc, dim3(128), 0, stream,
      hidden, dynamic, base, resid, out_f32, M_tot, H, group_size, block_stride, out_f16);
}

// [v15 + v17.3] Fused `dyn_conv<1, true>` + next `rmsnorm` (+ clamped FP16 output), register-resident + PDL!
// Supports H == 1024, 2048, 3072, 4096 with (group_size & 3) == 0.
// When DRAFT_POS_ONLY == true: only normalizes rows with local_t >= 1 into packed [B * (block_stride-1), H]
// and skips writing out_h if out_h == nullptr (final layer MLP -> d_out_norm!).
template <int SIDE, bool ADD_RESID, bool DRAFT_POS_ONLY, int H_CHUNKS>
__global__ __launch_bounds__(256)
void k_df2_dyn_conv_norm_f32_vec4_t(
    const float* __restrict__ hidden,
    const float* __restrict__ dynamic,
    const float* __restrict__ base,
    const float* __restrict__ resid,
    float* __restrict__ out_h,
    const float* __restrict__ norm_w,
    float* __restrict__ out_f32,
    int32_t M_tot, int32_t H, int32_t group_size, int32_t block_stride,
    float eps, int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    __half* __restrict__ out_f16 = nullptr) {
  static_assert(H_CHUNKS >= 1 && H_CHUNKS <= 4, "H_CHUNKS in [1..4] (H = 1024*H_CHUNKS)");
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M_tot) return;
  const int stride = (block_stride > 0) ? block_stride : M_tot;
  const int local_t = m % stride;
  if constexpr (DRAFT_POS_ONLY) {
    if (local_t == 0 && out_h == nullptr) return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5, lane = tid & 31;
  const int n_groups = (group_size == 16) ? (H >> 4) : (H / group_size);
  const size_t dyn_base = (static_cast<size_t>(m) * 4 + SIDE * 2) * static_cast<size_t>(n_groups);

  const float4* __restrict__ hid_cur4  = reinterpret_cast<const float4*>(hidden + static_cast<size_t>(m) * H);
  const float4* __restrict__ hid_prev4 = (local_t > 0) ? reinterpret_cast<const float4*>(hidden + static_cast<size_t>(m - 1) * H) : nullptr;
  const float4* __restrict__ b0_4 = reinterpret_cast<const float4*>(base + (SIDE * 2 + 0) * H);
  const float4* __restrict__ b1_4 = reinterpret_cast<const float4*>(base + (SIDE * 2 + 1) * H);
  const float4* __restrict__ res4 = ADD_RESID ? reinterpret_cast<const float4*>(resid + static_cast<size_t>(m) * H) : nullptr;
  float4* __restrict__ h_dst4 = (out_h != nullptr) ? reinterpret_cast<float4*>(out_h + static_cast<size_t>(m) * H) : nullptr;

  strata_pdl_wait();

  float4 vr[H_CHUNKS];
  float sq = 0.0f;
  #pragma unroll
  for (int k = 0; k < H_CHUNKS; ++k) {
    const int c4 = k * 256 + tid;
    const int g = (group_size == 16) ? (c4 >> 2) : ((c4 << 2) / group_size);
    const float d0 = __ldg(dynamic + dyn_base + g);
    const float4 bv0 = __ldg(b0_4 + c4);
    const float4 hc = __ldg(hid_cur4 + c4);
    float4 v;
    v.x = (d0 + bv0.x) * hc.x;
    v.y = (d0 + bv0.y) * hc.y;
    v.z = (d0 + bv0.z) * hc.z;
    v.w = (d0 + bv0.w) * hc.w;
    if (local_t > 0) {
      const float d1 = __ldg(dynamic + dyn_base + n_groups + g);
      const float4 bv1 = __ldg(b1_4 + c4);
      const float4 hp = __ldg(hid_prev4 + c4);
      v.x = fmaf(d1 + bv1.x, hp.x, v.x);
      v.y = fmaf(d1 + bv1.y, hp.y, v.y);
      v.z = fmaf(d1 + bv1.z, hp.z, v.z);
      v.w = fmaf(d1 + bv1.w, hp.w, v.w);
    }
    if constexpr (ADD_RESID) {
      const float4 rv = __ldg(res4 + c4);
      v.x += rv.x; v.y += rv.y; v.z += rv.z; v.w += rv.w;
    }
    if (h_dst4 != nullptr) h_dst4[c4] = v;
    vr[k] = v;
    sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
  }
  if constexpr (DRAFT_POS_ONLY) {
    if (local_t == 0) {
      __syncthreads();
      strata_pdl_launch_dependents();
      return;
    }
  }

  __shared__ float s_red[8];
  __shared__ float s_inv;
  sq = warp_reduce_sum(sq);
  if (lane == 0) s_red[wid] = sq;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < 8) ? s_red[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
    if (lane == 0) {
      float ex = 0.0f, tl = 0.0f;
      s_inv = df2_eval_rsqrt_folded(is_neutr, tbl, tot / static_cast<float>(H) + eps, &ex, &tl);
      if (is_neutr) {
        if (ex != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex);
        if (tl != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl);
      }
    }
  }
  __syncthreads();
  const float inv = s_inv;
  const int out_row = DRAFT_POS_ONLY ? ((m / stride) * (stride - 1) + (local_t - 1)) : m;
  const float4* __restrict__ nw4 = reinterpret_cast<const float4*>(norm_w);
  float4* __restrict__ dst4 = (out_f32 != nullptr) ? reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(out_row) * H) : nullptr;
  uint2* __restrict__ dst_u2 = (out_f16 != nullptr) ? reinterpret_cast<uint2*>(out_f16 + static_cast<size_t>(out_row) * H) : nullptr;
  #pragma unroll
  for (int k = 0; k < H_CHUNKS; ++k) {
    const int c4 = k * 256 + tid;
    const float4 nw = __ldg(nw4 + c4);
    const float4 v = vr[k];
    const float o0 = (v.x * inv) * nw.x;
    const float o1 = (v.y * inv) * nw.y;
    const float o2 = (v.z * inv) * nw.z;
    const float o3 = (v.w * inv) * nw.w;
    if (dst4 != nullptr) dst4[c4] = make_float4(o0, o1, o2, o3);
    if (dst_u2 != nullptr) {
      const __half2 h0 = __floats2half2_rn(fminf(fmaxf(o0, -65000.0f), 65000.0f), fminf(fmaxf(o1, -65000.0f), 65000.0f));
      const __half2 h1 = __floats2half2_rn(fminf(fmaxf(o2, -65000.0f), 65000.0f), fminf(fmaxf(o3, -65000.0f), 65000.0f));
      dst_u2[c4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
  }
  __syncthreads();
  strata_pdl_launch_dependents();
}

template <int SIDE, bool ADD_RESID, bool DRAFT_POS_ONLY>
static inline bool launch_df2_dyn_conv_norm_f32(
    const float* hidden, const float* dynamic, const float* base, const float* resid,
    float* out_h, const float* norm_w, float* out_f32,
    int32_t M_tot, int32_t H, int32_t group_size, int32_t block_stride,
    float eps, int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
    __half* out_f16, cudaStream_t stream) {
  if (M_tot <= 0 || group_size <= 0 || (group_size & 3) != 0) return false;
  if (DRAFT_POS_ONLY && block_stride <= 1) return false;
  const bool use_pdl = df2_pdl_enabled();
  if (H == 2048) {
    strata_launch_pdl_direct(
        use_pdl, k_df2_dyn_conv_norm_f32_vec4_t<SIDE, ADD_RESID, DRAFT_POS_ONLY, 2>,
        dim3(static_cast<unsigned>(M_tot)), dim3(256), 0, stream,
        hidden, dynamic, base, resid, out_h, norm_w, out_f32,
        M_tot, H, group_size, block_stride, eps, is_neutr, tbl, d_ex, d_tl, out_f16);
    return true;
  } else if (H == 1024) {
    strata_launch_pdl_direct(
        use_pdl, k_df2_dyn_conv_norm_f32_vec4_t<SIDE, ADD_RESID, DRAFT_POS_ONLY, 1>,
        dim3(static_cast<unsigned>(M_tot)), dim3(256), 0, stream,
        hidden, dynamic, base, resid, out_h, norm_w, out_f32,
        M_tot, H, group_size, block_stride, eps, is_neutr, tbl, d_ex, d_tl, out_f16);
    return true;
  } else if (H == 3072) {
    strata_launch_pdl_direct(
        use_pdl, k_df2_dyn_conv_norm_f32_vec4_t<SIDE, ADD_RESID, DRAFT_POS_ONLY, 3>,
        dim3(static_cast<unsigned>(M_tot)), dim3(256), 0, stream,
        hidden, dynamic, base, resid, out_h, norm_w, out_f32,
        M_tot, H, group_size, block_stride, eps, is_neutr, tbl, d_ex, d_tl, out_f16);
    return true;
  } else if (H == 4096) {
    strata_launch_pdl_direct(
        use_pdl, k_df2_dyn_conv_norm_f32_vec4_t<SIDE, ADD_RESID, DRAFT_POS_ONLY, 4>,
        dim3(static_cast<unsigned>(M_tot)), dim3(256), 0, stream,
        hidden, dynamic, base, resid, out_h, norm_w, out_f32,
        M_tot, H, group_size, block_stride, eps, is_neutr, tbl, d_ex, d_tl, out_f16);
    return true;
  }
  return false;
}

// Fused in-place SwiGLU (certified eval_silu) -> FP32 (+ optional clamped FP16)
__global__ __launch_bounds__(256)
void k_df2_swiglu_f32(
    float* __restrict__ gate_io,
    const float* __restrict__ up,
    int32_t inter, int32_t M,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    __half* __restrict__ out_f16 = nullptr) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  float* gp = gate_io + static_cast<size_t>(m) * inter;
  const float* up_p = up + static_cast<size_t>(m) * inter;
  __half* dst_h = out_f16 ? (out_f16 + static_cast<size_t>(m) * inter) : nullptr;

  float ex = 0.0f, tl = 0.0f;
  for (int i = tid; i < inter; i += 256) {
    const float v = eval_silu(is_neutr, tbl, gp[i], &ex, &tl) * up_p[i];
    gp[i] = v;
    if (dst_h) dst_h[i] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// Bit-exact 0-ULP parallel 4-way SiLU via tbl.direct (__ldg, 0 B SMEM, exact eval_silu fallback).
__device__ __forceinline__ void df2_eval_silu_4_exact(
    int is_neutr, const FastSplineTables& tbl,
    float x0, float x1, float x2, float x3,
    float& y0, float& y1, float& y2, float& y3,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) {
    y0 = ref_silu(x0);
    y1 = ref_silu(x1);
    y2 = ref_silu(x2);
    y3 = ref_silu(x3);
    return;
  }
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  const FastSplineMeta& meta = c_spline_meta[TBL_SILU];
  if (__builtin_expect(tbl.direct != nullptr && meta.is_log == 0 && meta.pad1 != 0, 1)) {
    const float4* __restrict__ dir = reinterpret_cast<const float4*>(tbl.direct + meta.hint_off);
    const bool in0 = (x0 > meta.k_min && x0 < meta.k_max);
    const bool in1 = (x1 > meta.k_min && x1 < meta.k_max);
    const bool in2 = (x2 > meta.k_min && x2 < meta.k_max);
    const bool in3 = (x3 > meta.k_min && x3 < meta.k_max);
    float4 d0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 d1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 d2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 d3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (in0) d0 = __ldg(dir + min(max(__float2int_rz((x0 - meta.k_min) * meta.inv_bw), 0), kFastHintBuckets - 1));
    if (in1) d1 = __ldg(dir + min(max(__float2int_rz((x1 - meta.k_min) * meta.inv_bw), 0), kFastHintBuckets - 1));
    if (in2) d2 = __ldg(dir + min(max(__float2int_rz((x2 - meta.k_min) * meta.inv_bw), 0), kFastHintBuckets - 1));
    if (in3) d3 = __ldg(dir + min(max(__float2int_rz((x3 - meta.k_min) * meta.inv_bw), 0), kFastHintBuckets - 1));
    const bool hit0 = in0 && (x0 >= d0.x && x0 < d0.w);
    const bool hit1 = in1 && (x1 >= d1.x && x1 < d1.w);
    const bool hit2 = in2 && (x2 >= d2.x && x2 < d2.w);
    const bool hit3 = in3 && (x3 >= d3.x && x3 < d3.w);
    if (__builtin_expect(hit0, 1)) y0 = x0 * fmaf(x0 - d0.x, d0.z, d0.y);
    if (__builtin_expect(hit1, 1)) y1 = x1 * fmaf(x1 - d1.x, d1.z, d1.y);
    if (__builtin_expect(hit2, 1)) y2 = x2 * fmaf(x2 - d2.x, d2.z, d2.y);
    if (__builtin_expect(hit3, 1)) y3 = x3 * fmaf(x3 - d3.x, d3.z, d3.y);
    if (__builtin_expect(!(hit0 && hit1 && hit2 && hit3), 0)) {
      if (!hit0) y0 = eval_silu(1, tbl, x0, ex_acc, tl_acc);
      if (!hit1) y1 = eval_silu(1, tbl, x1, ex_acc, tl_acc);
      if (!hit2) y2 = eval_silu(1, tbl, x2, ex_acc, tl_acc);
      if (!hit3) y3 = eval_silu(1, tbl, x3, ex_acc, tl_acc);
    }
    return;
  }
#endif
  y0 = eval_silu(1, tbl, x0, ex_acc, tl_acc);
  y1 = eval_silu(1, tbl, x1, ex_acc, tl_acc);
  y2 = eval_silu(1, tbl, x2, ex_acc, tl_acc);
  y3 = eval_silu(1, tbl, x3, ex_acc, tl_acc);
}

// High-occupancy vectorized float4 / uint2(half2x2) SwiGLU (0-ULP bit-exact, fills all SMs at M=8!).
// Replaces grid=M (8 CTAs, 95% idle SMs on RTX 5090) + scalar loads + serial eval_silu + unconditional CTA barrier.
__global__ __launch_bounds__(128, 4)
void k_df2_swiglu_f32_vec4(
    float* __restrict__ gate_io,
    const float* __restrict__ up,
    int64_t total_f4,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    __half* __restrict__ out_f16 = nullptr,
    bool skip_f32_out = false) {
  float4* __restrict__ gp4 = reinterpret_cast<float4*>(gate_io);
  const float4* __restrict__ up4 = reinterpret_cast<const float4*>(up);
  uint2* __restrict__ dst_u2 = out_f16 ? reinterpret_cast<uint2*>(out_f16) : nullptr;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 128;

  strata_pdl_wait();
  float ex = 0.0f, tl = 0.0f;
  #pragma unroll 1
  for (int64_t idx = base; idx < total_f4; idx += stride) {
    const float4 g = gp4[idx];
    const float4 u = __ldg(up4 + idx);
    float s0, s1, s2, s3;
    df2_eval_silu_4_exact(is_neutr, tbl, g.x, g.y, g.z, g.w, s0, s1, s2, s3, &ex, &tl);
    const float r0 = s0 * u.x;
    const float r1 = s1 * u.y;
    const float r2 = s2 * u.z;
    const float r3 = s3 * u.w;
    if (!skip_f32_out) gp4[idx] = make_float4(r0, r1, r2, r3);
    if (dst_u2 != nullptr) {
      const __half2 h0 = __floats2half2_rn(
          fminf(fmaxf(r0, -65000.0f), 65000.0f),
          fminf(fmaxf(r1, -65000.0f), 65000.0f));
      const __half2 h1 = __floats2half2_rn(
          fminf(fmaxf(r2, -65000.0f), 65000.0f),
          fminf(fmaxf(r3, -65000.0f), 65000.0f));
      dst_u2[idx] = make_uint2(
          *reinterpret_cast<const uint32_t*>(&h0),
          *reinterpret_cast<const uint32_t*>(&h1));
    }
  }
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_MOE_MLP);
  strata_pdl_launch_dependents();
}

static inline void launch_df2_swiglu_f32(
    float* gate_io, const float* up, int32_t inter, int32_t M,
    int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
    __half* out_f16, cudaStream_t stream, bool skip_f32_out = false) {
  if (M <= 0 || inter <= 0) return;
  const bool aligned_vec4 =
      df2_fast_swiglu_enabled() &&
      ((inter & 3) == 0) &&
      (((reinterpret_cast<uintptr_t>(gate_io) | reinterpret_cast<uintptr_t>(up)) & 15u) == 0) &&
      (out_f16 == nullptr || (reinterpret_cast<uintptr_t>(out_f16) & 7u) == 0);
  if (aligned_vec4) {
    const int64_t total_f4 = (static_cast<int64_t>(M) * static_cast<int64_t>(inter)) >> 2;
    if (total_f4 > 0) {
      const int64_t n_blk = (total_f4 + 127) >> 7;
      const unsigned gx = static_cast<unsigned>(n_blk > 1024 ? 1024 : n_blk);
      strata_launch_pdl_direct(
          df2_pdl_enabled(), k_df2_swiglu_f32_vec4,
          dim3(gx), dim3(128), 0, stream,
          gate_io, up, total_f4, is_neutr, tbl, d_ex, d_tl, out_f16,
          skip_f32_out && (out_f16 != nullptr));
      return;
    }
  }
  k_df2_swiglu_f32<<<static_cast<unsigned>(M), 256, 0, stream>>>(
      gate_io, up, inter, M, is_neutr, tbl, d_ex, d_tl, out_f16);
}

#if !defined(STRATA_HIP_AMD) && defined(STRATA_ENABLE_V16_ABLATIONS)
// [v16] Fused DF2 5-Layer Backbone NVFP4/Planar-P6 `gate + up + SwiGLU -> FP16` W4A16 MMA Kernel!
// Eliminates 5x FP32 d_b_gate / d_b_up DRAM round-trips + 5x SwiGLU kernel launches per draft, AND halves
// x_h activation reads by sharing s_b[M_TILE][136] across gate & up in the same CTA.
// Static SMEM: 23.2 KiB (NT=1) / 25.4 KiB (NT=2) -> 3 CTAs/SM across sm_86, sm_89, sm_120a, sm_121a.
// Certified-spline compliant (uses df2_eval_silu_4_exact + CH_MOE_MLP telemetry; padded lanes evaluate 0.0f).
template <int NT, bool P6 = false>
__global__ __launch_bounds__(128, 3)
void k_df2_gate_up_swiglu_nvfp4_f16in(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    int32_t rows, int32_t cols, int32_t rb_gate, int32_t rb_up,
    const __half*  __restrict__ x_h,
    int32_t M,
    __half*        __restrict__ out_h,  // [M, rows] FP16 (MUST be disjoint from x_h, e.g. d_b_gate!)
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    float us2_gate = 0.0f, uint8_t p6_bo_gate = 0u,
    float us2_up   = 0.0f, uint8_t p6_bo_up   = 0u) {
  static_assert(NT == 1 || NT == 2, "k_df2_gate_up_swiglu_nvfp4_f16in supports NT in {1, 2}");
  constexpr int M_TILE = NT * 8;
  constexpr int R_CTA  = 64;
  constexpr int NTHR   = 128;
  constexpr int K_STEP = 2;
  constexpr int AQ_ROW = 64;   // K_STEP * 32
  constexpr int SB_ROW = 136;  // K_STEP * 64 + 8
  constexpr int SB_U4S = 16;   // K_STEP * 8
  constexpr int L_ROWS = 32;   // NTHR / 4

  const int r_cta = static_cast<int>(blockIdx.x) * R_CTA;
  const int m0    = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M || r_cta >= rows) return;
  const int rem = min(M_TILE, M - m0);

  alignas(16) __shared__ uint8_t s_aq_g[2][R_CTA][AQ_ROW];  // 8,192 B
  alignas(16) __shared__ uint8_t s_aq_u[2][R_CTA][AQ_ROW];  // 8,192 B
  alignas(16) __shared__ uint8_t s_as_g[R_CTA][32];         // 2,048 B
  alignas(16) __shared__ uint8_t s_as_u[R_CTA][32];         // 2,048 B
  alignas(16) __shared__ __half  s_b[M_TILE][SB_ROW];       // 2,176 / 4,352 B
  __shared__ float s_as2_g[R_CTA];                          //   256 B
  __shared__ float s_as2_u[R_CTA];                          //   256 B

  const int q_rb   = cols >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(cols);
  const int sc_off = nvfp4_scale_off(cols);
  const int s2_off = nvfp4_s2_off(cols);
  const uint32_t bo4_g = P6 ? (static_cast<uint32_t>(p6_bo_gate) * 0x01010101u) : 0u;
  const uint32_t bo4_u = P6 ? (static_cast<uint32_t>(p6_bo_up)   * 0x01010101u) : 0u;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int ra0  = wid * 16 + grp;
  const int ra8  = ra0 + 8;
  const int gr0  = r_cta + ra0;
  const int gr8  = r_cta + ra8;

  if (tid < R_CTA) {
    const int rg = min(r_cta + tid, rows - 1);
    s_as2_g[tid] = (P6 || us2_gate > 0.0f)
        ? us2_gate
        : __ldg(reinterpret_cast<const float*>(w_gate + static_cast<size_t>(rg) * rb_gate + s2_off));
    s_as2_u[tid] = (P6 || us2_up > 0.0f)
        ? us2_up
        : __ldg(reinterpret_cast<const float*>(w_up + static_cast<size_t>(rg) * rb_up + s2_off));
  }

  const int l_row  = tid >> 2;
  const int l_col  = tid & 3;
  const int sc_row = tid >> 1;
  const int sc_col = tid & 1;
  const int nb64   = cols >> 6;
  const int eff_rb_g = P6 ? q_rb : rb_gate;
  const int eff_rb_u = P6 ? q_rb : rb_up;

  auto prefetch_stage = [&](int stage, int k0) {
    const int n_sub = (k0 + K_STEP <= nb64) ? K_STEP : (nb64 - k0);
    if (l_col < (n_sub << 1)) {
      #pragma unroll
      for (int ro = 0; ro < R_CTA; ro += L_ROWS) {
        const int r_loc = ro + l_row;
        const int rg = min(r_cta + r_loc, rows - 1);
        const int swz = (l_col ^ ((r_loc >> 1) & 3)) << 4;
        const size_t k_off = static_cast<size_t>((k0 << 5) + (l_col << 4));
        cp_async_cg_16_l2(&s_aq_g[stage][r_loc][swz], w_gate + static_cast<size_t>(rg) * eff_rb_g + k_off);
        cp_async_cg_16_l2(&s_aq_u[stage][r_loc][swz], w_up   + static_cast<size_t>(rg) * eff_rb_u + k_off);
      }
    }
    cp_async_commit_v9();
  };

  float acc_g[NT * 4];
  float acc_u[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) {
    acc_g[i] = 0.0f;
    acc_u[i] = 0.0f;
  }

  if (nb64 > 0) prefetch_stage(0, 0);

  for (int k0 = 0; k0 < nb64; k0 += K_STEP) {
    const int stage = (k0 >> 1) & 1;
    const int next  = stage ^ 1;
    const int n_sub = (k0 + K_STEP <= nb64) ? K_STEP : (nb64 - k0);
    const bool has_next = (k0 + K_STEP < nb64);
    if (has_next) prefetch_stage(next, k0 + K_STEP);

    if ((k0 & 7) == 0) {
      const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
      if constexpr (P6) {
        const bool p6_u2_ok = (n_sc_u4 == 2) && ((s6_rb & 7) == 0) && ((cols & 511) == 0) &&
                              (((reinterpret_cast<uintptr_t>(w_gate) | reinterpret_cast<uintptr_t>(w_up)) & 7u) == 0u);
        if (p6_u2_ok) {
          const int r_b  = tid >> 2;
          const int c_s  = tid & 3;
          const int grp4 = lane & ~3;
          #pragma unroll
          for (int ro = 0; ro < R_CTA; ro += 32) {
            const int r_s  = ro + r_b;
            const int rg_s = min(r_cta + r_s, rows - 1);
            const size_t sc_byte_off = static_cast<size_t>(rows) * q_rb + static_cast<size_t>(rg_s) * s6_rb + k0 * 3;
            {
              const uint2* sp2 = reinterpret_cast<const uint2*>(w_gate + sc_byte_off);
              const uint2 w = (c_s < 3) ? __ldg(sp2 + c_s) : make_uint2(0u, 0u);
              const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 0);
              const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 0);
              const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 1);
              const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 1);
              const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 2);
              const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 2);
              if (c_s == 0)      reinterpret_cast<uint4*>(s_as_g[r_s])[0 ^ ((r_s >> 2) & 1)] = nvfp4_p6_unpack16(a0, a1, a2, bo4_g);
              else if (c_s == 1) reinterpret_cast<uint4*>(s_as_g[r_s])[1 ^ ((r_s >> 2) & 1)] = nvfp4_p6_unpack16(b0, b1, b2, bo4_g);
            }
            {
              const uint2* sp2 = reinterpret_cast<const uint2*>(w_up + sc_byte_off);
              const uint2 w = (c_s < 3) ? __ldg(sp2 + c_s) : make_uint2(0u, 0u);
              const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 0);
              const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 0);
              const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 1);
              const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 1);
              const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, w.x, grp4 + 2);
              const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, w.y, grp4 + 2);
              if (c_s == 0)      reinterpret_cast<uint4*>(s_as_u[r_s])[0 ^ ((r_s >> 2) & 1)] = nvfp4_p6_unpack16(a0, a1, a2, bo4_u);
              else if (c_s == 1) reinterpret_cast<uint4*>(s_as_u[r_s])[1 ^ ((r_s >> 2) & 1)] = nvfp4_p6_unpack16(b0, b1, b2, bo4_u);
            }
          }
        } else if (sc_col < n_sc_u4) {
          const int rg_s = min(r_cta + sc_row, rows - 1);
          const size_t sc_byte_off = static_cast<size_t>(rows) * q_rb + static_cast<size_t>(rg_s) * s6_rb + k0 * 3 + sc_col * 12;
          const uint32_t* gp3 = reinterpret_cast<const uint32_t*>(w_gate + sc_byte_off);
          const uint32_t* up3 = reinterpret_cast<const uint32_t*>(w_up   + sc_byte_off);
          const int sw = sc_col ^ ((sc_row >> 2) & 1);
          reinterpret_cast<uint4*>(s_as_g[sc_row])[sw] = nvfp4_p6_unpack16(__ldg(gp3), __ldg(gp3 + 1), __ldg(gp3 + 2), bo4_g);
          reinterpret_cast<uint4*>(s_as_u[sc_row])[sw] = nvfp4_p6_unpack16(__ldg(up3), __ldg(up3 + 1), __ldg(up3 + 2), bo4_u);
        }
      } else if (sc_col < n_sc_u4) {
        const int rg_s = min(r_cta + sc_row, rows - 1);
        const int sw = sc_col ^ ((sc_row >> 2) & 1);
        reinterpret_cast<uint4*>(s_as_g[sc_row])[sw] = __ldg(reinterpret_cast<const uint4*>(
            w_gate + static_cast<size_t>(rg_s) * rb_gate + sc_off + (k0 << 2) + (sc_col << 4)));
        reinterpret_cast<uint4*>(s_as_u[sc_row])[sw] = __ldg(reinterpret_cast<const uint4*>(
            w_up   + static_cast<size_t>(rg_s) * rb_up   + sc_off + (k0 << 2) + (sc_col << 4)));
      }
    }

    const int b_lim_u4 = n_sub << 3;
    #pragma unroll
    for (int idx = tid; idx < M_TILE * SB_U4S; idx += NTHR) {
      const int ti   = idx >> 4;
      const int b_tj = idx & (SB_U4S - 1);
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (ti < rem && b_tj < b_lim_u4) {
        v = __ldg(reinterpret_cast<const uint4*>(
            x_h + static_cast<size_t>(m0 + ti) * cols + (k0 << 6) + (b_tj << 3)));
      }
      *reinterpret_cast<uint4*>(&s_b[ti][b_tj << 3]) = v;
    }

    if (has_next) cp_async_wait_v9<1>();
    else          cp_async_wait_v9<0>();
    __syncthreads();

    const int n_k16 = n_sub << 2;
    const int sc_a_base = ((((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4) + ((k0 & 2) << 2);
    auto exec_k16 = [&](int s) {
      const int q_sw = ((((s >> 1) ^ ((grp >> 1) & 3)) << 4) + ((s & 1) << 3) + t4);
      const __half2 hsg0 = fp8_scale_to_h2_for_fp4(s_as_g[ra0][sc_a_base + s]);
      const __half2 hsg8 = fp8_scale_to_h2_for_fp4(s_as_g[ra8][sc_a_base + s]);
      const __half2 hag0 = __hmul2(fp4x2_to_h2_for_scale(s_aq_g[stage][ra0][q_sw]),     hsg0);
      const __half2 hag1 = __hmul2(fp4x2_to_h2_for_scale(s_aq_g[stage][ra8][q_sw]),     hsg8);
      const __half2 hag2 = __hmul2(fp4x2_to_h2_for_scale(s_aq_g[stage][ra0][q_sw + 4]), hsg0);
      const __half2 hag3 = __hmul2(fp4x2_to_h2_for_scale(s_aq_g[stage][ra8][q_sw + 4]), hsg8);
      const uint32_t ag0 = *reinterpret_cast<const uint32_t*>(&hag0);
      const uint32_t ag1 = *reinterpret_cast<const uint32_t*>(&hag1);
      const uint32_t ag2 = *reinterpret_cast<const uint32_t*>(&hag2);
      const uint32_t ag3 = *reinterpret_cast<const uint32_t*>(&hag3);

      const __half2 hsu0 = fp8_scale_to_h2_for_fp4(s_as_u[ra0][sc_a_base + s]);
      const __half2 hsu8 = fp8_scale_to_h2_for_fp4(s_as_u[ra8][sc_a_base + s]);
      const __half2 hau0 = __hmul2(fp4x2_to_h2_for_scale(s_aq_u[stage][ra0][q_sw]),     hsu0);
      const __half2 hau1 = __hmul2(fp4x2_to_h2_for_scale(s_aq_u[stage][ra8][q_sw]),     hsu8);
      const __half2 hau2 = __hmul2(fp4x2_to_h2_for_scale(s_aq_u[stage][ra0][q_sw + 4]), hsu0);
      const __half2 hau3 = __hmul2(fp4x2_to_h2_for_scale(s_aq_u[stage][ra8][q_sw + 4]), hsu8);
      const uint32_t au0 = *reinterpret_cast<const uint32_t*>(&hau0);
      const uint32_t au1 = *reinterpret_cast<const uint32_t*>(&hau1);
      const uint32_t au2 = *reinterpret_cast<const uint32_t*>(&hau2);
      const uint32_t au3 = *reinterpret_cast<const uint32_t*>(&hau3);

      const int sb_off = (s << 4) + (t4 << 1);
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok_b = (t << 3) + grp;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b[tok_b][sb_off + 8]);
        mma_m16n8k16_f16(acc_g[4 * t + 0], acc_g[4 * t + 1], acc_g[4 * t + 2], acc_g[4 * t + 3],
                         ag0, ag1, ag2, ag3, b0, b1);
        mma_m16n8k16_f16(acc_u[4 * t + 0], acc_u[4 * t + 1], acc_u[4 * t + 2], acc_u[4 * t + 3],
                         au0, au1, au2, au3, b0, b1);
      }
    };
    if (n_sub == K_STEP) {
      #pragma unroll 2
      for (int s = 0; s < K_STEP * 4; ++s) exec_k16(s);
    } else {
      for (int s = 0; s < n_k16; ++s) exec_k16(s);
    }
    if (has_next) __syncthreads();
  }

  // Register-resident SwiGLU -> clamped FP16 output (zero FP32 gate/up DRAM round-trip!)
  const float wsg0 = s_as2_g[ra0];
  const float wsg8 = s_as2_g[ra8];
  const float wsu0 = s_as2_u[ra0];
  const float wsu8 = s_as2_u[ra8];
  const bool r0_ok = (gr0 < rows);
  const bool r8_ok = (gr8 < rows);
  float ex = 0.0f, tl = 0.0f;

  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    const bool t0_ok = (tok0 < rem);
    const bool t1_ok = (tok1 < rem);
    const float g0 = (r0_ok && t0_ok) ? (acc_g[4 * t + 0] * wsg0) : 0.0f;
    const float g1 = (r0_ok && t1_ok) ? (acc_g[4 * t + 1] * wsg0) : 0.0f;
    const float g2 = (r8_ok && t0_ok) ? (acc_g[4 * t + 2] * wsg8) : 0.0f;
    const float g3 = (r8_ok && t1_ok) ? (acc_g[4 * t + 3] * wsg8) : 0.0f;
    float s0, s1, s2, s3;
    df2_eval_silu_4_exact(is_neutr, tbl, g0, g1, g2, g3, s0, s1, s2, s3, &ex, &tl);
    if (r0_ok) {
      if (t0_ok) {
        const float v = s0 * (acc_u[4 * t + 0] * wsu0);
        out_h[static_cast<size_t>(m0 + tok0) * rows + gr0] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
      }
      if (t1_ok) {
        const float v = s1 * (acc_u[4 * t + 1] * wsu0);
        out_h[static_cast<size_t>(m0 + tok1) * rows + gr0] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
      }
    }
    if (r8_ok) {
      if (t0_ok) {
        const float v = s2 * (acc_u[4 * t + 2] * wsu8);
        out_h[static_cast<size_t>(m0 + tok0) * rows + gr8] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
      }
      if (t1_ok) {
        const float v = s3 * (acc_u[4 * t + 3] * wsu8);
        out_h[static_cast<size_t>(m0 + tok1) * rows + gr8] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
      }
    }
  }
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}
#endif  // !STRATA_HIP_AMD && STRATA_ENABLE_V16_ABLATIONS

// DFlash2 encoder KV injection into sliding-window FP16 ring buffer (K RMSNorm + full rot=128 RoPE!)
__global__ __launch_bounds__(128)
void k_df2_inject_kv_fp16(
    const float* __restrict__ k_in, const float* __restrict__ v_in,
    __half* __restrict__ kc_layer, __half* __restrict__ vc_layer,
    const float* __restrict__ k_norm,
    const float* __restrict__ inv_freq,
    const int32_t* __restrict__ d_start_pos, int32_t start_pos_imm,
    int32_t M, int32_t nkv, int32_t swa, int32_t hd, int32_t rot, float eps,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int kv = blockIdx.x;
  const int mi = blockIdx.y;
  if (kv >= nkv || mi >= M) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int32_t pos = (d_start_pos ? *d_start_pos : start_pos_imm) + mi;
  const int64_t slot = static_cast<int64_t>(pos % swa);

  __shared__ float ks[128];
  __shared__ float red[4];

  const float* ki = k_in + (static_cast<size_t>(mi) * nkv + kv) * hd;
  const float* vi = v_in + (static_cast<size_t>(mi) * nkv + kv) * hd;
  __half* kd = kc_layer + (static_cast<size_t>(kv) * swa + slot) * hd;
  __half* vd = vc_layer + (static_cast<size_t>(kv) * swa + slot) * hd;

  const float kv_v = (tid < hd) ? ki[tid] : 0.0f;
  if (tid < hd) {
    ks[tid] = kv_v;
    vd[tid] = __float2half_rn(fminf(fmaxf(vi[tid], -65000.0f), 65000.0f));
  }
  float sq = warp_reduce_sum(kv_v * kv_v);
  if (lane == 0) red[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    float ex = 0.0f, tl = 0.0f;
    const float tot = red[0] + red[1] + red[2] + red[3];
    red[0] = df2_eval_rsqrt_folded(is_neutr, tbl, tot / static_cast<float>(hd) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  __syncthreads();
  if (tid < hd) ks[tid] = (ks[tid] * red[0]) * __ldg(k_norm + tid);
  __syncthreads();

  const int half_rot = rot >> 1;
  if (tid < half_rot) {
    const float ang = static_cast<float>(pos) * __ldg(inv_freq + tid);
    const float2 sc = df2_sincosf(ang);
    const float a = ks[tid], b = ks[tid + half_rot];
    ks[tid]            = a * sc.y - b * sc.x;
    ks[tid + half_rot] = b * sc.y + a * sc.x;
  }
  __syncthreads();
  if (tid < hd) kd[tid] = __float2half_rn(fminf(fmaxf(ks[tid], -65000.0f), 65000.0f));
}

// Gather accepted target feature rows [src_idx[0..M_tot-1]] -> contiguous dst_feat[M_tot, feat_w]
// Rows with d_slot_id[mi] < 0 (padded graph lanes) are zero-filled so downstream norms never see NaN.
__global__ __launch_bounds__(256)
void k_df2_gather_feats(
    const float* __restrict__ src_feat,
    const int32_t* __restrict__ d_src_idx,
    const int32_t* __restrict__ d_slot_id,
    float* __restrict__ dst_feat,
    int32_t M_tot, int32_t feat_w) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int mi = blockIdx.y;
  if (c >= feat_w || mi >= M_tot) return;
  const int32_t sid = d_slot_id[mi];
  if (sid < 0) {
    dst_feat[static_cast<size_t>(mi) * feat_w + c] = 0.0f;
    return;
  }
  const int32_t src_row = d_src_idx[mi];
  dst_feat[static_cast<size_t>(mi) * feat_w + c] =
      __ldg(src_feat + static_cast<size_t>(src_row) * feat_w + c);
}

// Ragged multi-slot DFlash2 KV injection into per-slot FP16 ring buffers d_b_kc/d_b_vc!
// Layout: [cap, n_layers, kv_heads, sliding_window, head_dim] FP16.
// Rows with d_inj_slot_id[mi] < 0 are skipped in 1 instruction (enables bucketed CUDA Graphs!).
__global__ __launch_bounds__(128)
void k_df2_inject_kv_fp16_batch_ragged(
    const float* __restrict__ k_in, const float* __restrict__ v_in,
    __half* __restrict__ d_b_kc, __half* __restrict__ d_b_vc,
    const float* __restrict__ k_norm,
    const float* __restrict__ inv_freq,
    const int32_t* __restrict__ d_inj_slot_id,
    const int32_t* __restrict__ d_inj_pos,
    int32_t layer_idx, int32_t n_layers,
    int32_t M_tot, int32_t nkv, int32_t swa, int32_t hd, int32_t rot, float eps,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int kv = blockIdx.x;
  const int mi = blockIdx.y;
  if (kv >= nkv || mi >= M_tot) return;
  const int32_t sid = d_inj_slot_id[mi];
  if (sid < 0) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int32_t pos = d_inj_pos[mi];
  const int64_t rslot = static_cast<int64_t>(pos % swa);

  __shared__ float ks[128];
  __shared__ float red[4];

  const size_t kv_layer_stride = static_cast<size_t>(nkv) * swa * hd;
  const size_t slot_layer_off  = (static_cast<size_t>(sid) * n_layers + layer_idx) * kv_layer_stride;
  const float* ki = k_in + (static_cast<size_t>(mi) * nkv + kv) * hd;
  const float* vi = v_in + (static_cast<size_t>(mi) * nkv + kv) * hd;
  __half* kd = d_b_kc + slot_layer_off + (static_cast<size_t>(kv) * swa + rslot) * hd;
  __half* vd = d_b_vc + slot_layer_off + (static_cast<size_t>(kv) * swa + rslot) * hd;

  const float kv_v = (tid < hd) ? ki[tid] : 0.0f;
  if (tid < hd) {
    ks[tid] = kv_v;
    vd[tid] = __float2half_rn(fminf(fmaxf(vi[tid], -65000.0f), 65000.0f));
  }
  float sq = warp_reduce_sum(kv_v * kv_v);
  if (lane == 0) red[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    float ex = 0.0f, tl = 0.0f;
    const float tot = red[0] + red[1] + red[2] + red[3];
    red[0] = df2_eval_rsqrt_folded(is_neutr, tbl, tot / static_cast<float>(hd) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  __syncthreads();
  if (tid < hd) ks[tid] = (ks[tid] * red[0]) * __ldg(k_norm + tid);
  __syncthreads();

  const int half_rot = rot >> 1;
  if (tid < half_rot) {
    const float ang = static_cast<float>(pos) * __ldg(inv_freq + tid);
    const float2 sc = df2_sincosf(ang);
    const float a = ks[tid], b = ks[tid + half_rot];
    ks[tid]            = a * sc.y - b * sc.x;
    ks[tid + half_rot] = b * sc.y + a * sc.x;
  }
  __syncthreads();
  if (tid < hd) kd[tid] = __float2half_rn(fminf(fmaxf(ks[tid], -65000.0f), 65000.0f));
}

struct Df2LayerKNormPtrs {
  const float* p[kDf2MaxLayers];
};

// Single-launch all-layer pre-projected KV scatter: reads pre-projected K/V[l, src_idx] computed
// asynchronously on df2_proj_stream during target Layers 36..39, applies exact K-RMSNorm + RoPE,
// and scatters ONLY accepted rows into per-slot FP16 ring buffer d_b_kc/d_b_vc (~15 us total!).
__global__ __launch_bounds__(128)
void k_df2_scatter_preproj_kv_fp16_batch_ragged(
    const float* __restrict__ pre_k,       // [n_layers, pre_stride_m, nkv, hd]
    const float* __restrict__ pre_v,       // [n_layers, pre_stride_m, nkv, hd]
    __half* __restrict__ d_b_kc,
    __half* __restrict__ d_b_vc,
    Df2LayerKNormPtrs k_norms,
    const float* __restrict__ inv_freq,
    const int32_t* __restrict__ d_inj_src_idx,  // [M_pad] -> row in pre_k/pre_v
    const int32_t* __restrict__ d_inj_slot_id,  // [M_pad] (< 0 => masked padding row)
    const int32_t* __restrict__ d_inj_pos,      // [M_pad]
    int32_t n_layers, int32_t pre_stride_m,
    int32_t M_pad, int32_t nkv, int32_t swa, int32_t hd, int32_t rot, float eps,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int kv = blockIdx.x;
  const int mi = blockIdx.y;
  const int l  = blockIdx.z;
  if (kv >= nkv || mi >= M_pad || l >= n_layers) return;
  const int32_t sid = d_inj_slot_id[mi];
  if (sid < 0) return;
  const int32_t src_m = d_inj_src_idx[mi];
  if (src_m < 0 || src_m >= pre_stride_m) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int32_t pos = d_inj_pos[mi];
  const int64_t rslot = static_cast<int64_t>(pos % swa);

  __shared__ float ks[128];
  __shared__ float red[4];

  const size_t pre_layer_elems = static_cast<size_t>(pre_stride_m) * static_cast<size_t>(nkv) * hd;
  const size_t pre_off = static_cast<size_t>(l) * pre_layer_elems + (static_cast<size_t>(src_m) * nkv + kv) * hd;
  const float* ki = pre_k + pre_off;
  const float* vi = pre_v + pre_off;

  const size_t kv_layer_stride = static_cast<size_t>(nkv) * swa * hd;
  const size_t slot_layer_off  = (static_cast<size_t>(sid) * n_layers + l) * kv_layer_stride;
  __half* kd = d_b_kc + slot_layer_off + (static_cast<size_t>(kv) * swa + rslot) * hd;
  __half* vd = d_b_vc + slot_layer_off + (static_cast<size_t>(kv) * swa + rslot) * hd;

  const float kv_v = (tid < hd) ? ki[tid] : 0.0f;
  if (tid < hd) {
    ks[tid] = kv_v;
    vd[tid] = __float2half_rn(fminf(fmaxf(vi[tid], -65000.0f), 65000.0f));
  }
  float sq = warp_reduce_sum(kv_v * kv_v);
  if (lane == 0) red[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    float ex = 0.0f, tl = 0.0f;
    const float tot = red[0] + red[1] + red[2] + red[3];
    red[0] = df2_eval_rsqrt_folded(is_neutr, tbl, tot / static_cast<float>(hd) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  __syncthreads();
  const float* k_norm = nullptr;
  #pragma unroll
  for (int32_t li = 0; li < kDf2MaxLayers; ++li) {
    if (l == li) k_norm = k_norms.p[li];
  }
  if (tid < hd) ks[tid] = (ks[tid] * red[0]) * __ldg(k_norm + tid);
  __syncthreads();

  const int half_rot = rot >> 1;
  if (tid < half_rot) {
    const float ang = static_cast<float>(pos) * __ldg(inv_freq + tid);
    const float2 sc = df2_sincosf(ang);
    const float a = ks[tid], b = ks[tid + half_rot];
    ks[tid]            = a * sc.y - b * sc.x;
    ks[tid + half_rot] = b * sc.y + a * sc.x;
  }
  __syncthreads();
  if (tid < hd) kd[tid] = __float2half_rn(fminf(fmaxf(ks[tid], -65000.0f), 65000.0f));
}

// [M9-A3] Single-launch all-layer disjoint overlay KV prep for zero-bubble overlapped speculative drafting!
// Reads pre-projected K/V[l, mi] (mi = 0..ovl_len-1), applies exact K-RMSNorm + RoPE at pos = *d_ovl_start_pos + mi,
// and writes into private FP16 overlay [n_layers, kDf2MaxBlock, nkv, hd] — NEVER mutates d_b_kc/d_b_vc ring buffer!
__global__ __launch_bounds__(128)
void k_df2_prep_ovl_kv_fp16(
    const float* __restrict__ pre_k,            // [n_layers, pre_stride_m, nkv, hd]
    const float* __restrict__ pre_v,            // [n_layers, pre_stride_m, nkv, hd]
    __half*      __restrict__ d_ovl_kc,         // [n_layers, kDf2MaxBlock, nkv, hd]
    __half*      __restrict__ d_ovl_vc,         // [n_layers, kDf2MaxBlock, nkv, hd]
    Df2LayerKNormPtrs k_norms,
    const float* __restrict__ inv_freq,
    const int32_t* __restrict__ d_ovl_start_pos,
    const int32_t* __restrict__ d_ovl_len,
    int32_t n_layers, int32_t pre_stride_m,
    int32_t nkv, int32_t hd, int32_t rot, float eps,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ d_ovl_alt_pack = nullptr) {
  const int kv = blockIdx.x;
  const int mi = blockIdx.y;
  const int l  = blockIdx.z;
  if (kv >= nkv || mi >= kDf2MaxBlock || l >= n_layers) return;
  const int32_t ovl_len = (d_ovl_len != nullptr) ? *d_ovl_len : 0;
  if (mi >= ovl_len) return;
  const int32_t alt_pk  = (d_ovl_alt_pack != nullptr) ? *d_ovl_alt_pack : 0;
  const int32_t alt_tas = alt_pk & 0xFFFF;
  const int32_t alt_tap = (alt_pk >> 16) & 0xFF;
  const int32_t src_mi  = (alt_tas > 0 && mi > alt_tap) ? (alt_tas + mi - (alt_tap + 1)) : mi;
  if (src_mi < 0 || src_mi >= pre_stride_m) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int32_t pos = ((d_ovl_start_pos != nullptr) ? *d_ovl_start_pos : 0) + mi;

  __shared__ float ks[128];
  __shared__ float red[4];

  const size_t pre_layer_elems = static_cast<size_t>(pre_stride_m) * static_cast<size_t>(nkv) * hd;
  const size_t pre_off = static_cast<size_t>(l) * pre_layer_elems + (static_cast<size_t>(src_mi) * nkv + kv) * hd;
  const float* ki = pre_k + pre_off;
  const float* vi = pre_v + pre_off;

  const size_t ovl_layer_elems = static_cast<size_t>(kDf2MaxBlock) * static_cast<size_t>(nkv) * hd;
  const size_t ovl_off = static_cast<size_t>(l) * ovl_layer_elems + (static_cast<size_t>(mi) * nkv + kv) * hd;
  __half* kd = d_ovl_kc + ovl_off;
  __half* vd = d_ovl_vc + ovl_off;

  const float kv_v = (tid < hd) ? ki[tid] : 0.0f;
  if (tid < hd) {
    ks[tid] = kv_v;
    vd[tid] = __float2half_rn(fminf(fmaxf(vi[tid], -65000.0f), 65000.0f));
  }
  float sq = warp_reduce_sum(kv_v * kv_v);
  if (lane == 0) red[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    float ex = 0.0f, tl = 0.0f;
    const float tot = red[0] + red[1] + red[2] + red[3];
    red[0] = df2_eval_rsqrt_folded(is_neutr, tbl, tot / static_cast<float>(hd) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  __syncthreads();
  const float* k_norm = nullptr;
  #pragma unroll
  for (int32_t li = 0; li < kDf2MaxLayers; ++li) {
    if (l == li) k_norm = k_norms.p[li];
  }
  if (tid < hd) ks[tid] = (ks[tid] * red[0]) * __ldg(k_norm + tid);
  __syncthreads();

  const int half_rot = rot >> 1;
  if (tid < half_rot) {
    const float ang = static_cast<float>(pos) * __ldg(inv_freq + tid);
    const float2 sc = df2_sincosf(ang);
    const float a = ks[tid], b = ks[tid + half_rot];
    ks[tid]            = a * sc.y - b * sc.x;
    ks[tid + half_rot] = b * sc.y + a * sc.x;
  }
  __syncthreads();
  if (tid < hd) kd[tid] = __float2half_rn(fminf(fmaxf(ks[tid], -65000.0f), 65000.0f));
}

// DFlash2 transient noise-block K/V prep (K RMSNorm + RoPE -> FP16 tmp_k / tmp_v [B_df, nkv, hd])
__global__ __launch_bounds__(128)
void k_df2_noise_kv_prep_fp16(
    const float* __restrict__ k_in, const float* __restrict__ v_in,
    __half* __restrict__ tmp_k, __half* __restrict__ tmp_v,
    const float* __restrict__ k_norm,
    const float* __restrict__ inv_freq,
    const int32_t* __restrict__ d_pos_arr,
    int32_t B_df, int32_t nkv, int32_t hd, int32_t rot, float eps,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ d_rope_pos0 = nullptr) {
  const int kv = blockIdx.x;
  const int t  = blockIdx.y;
  if (kv >= nkv || t >= B_df) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int32_t pos = (d_rope_pos0 != nullptr) ? (d_rope_pos0[0] + t) : d_pos_arr[t];

  __shared__ float ks[128];
  __shared__ float red[4];

  const size_t off = (static_cast<size_t>(t) * nkv + kv) * hd;
  const float kv_v = (tid < hd) ? k_in[off + tid] : 0.0f;
  if (tid < hd) {
    ks[tid] = kv_v;
    tmp_v[off + tid] = __float2half_rn(fminf(fmaxf(v_in[off + tid], -65000.0f), 65000.0f));
  }
  float sq = warp_reduce_sum(kv_v * kv_v);
  if (lane == 0) red[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    float ex = 0.0f, tl = 0.0f;
    const float tot = red[0] + red[1] + red[2] + red[3];
    red[0] = df2_eval_rsqrt_folded(is_neutr, tbl, tot / static_cast<float>(hd) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  __syncthreads();
  if (tid < hd) ks[tid] = (ks[tid] * red[0]) * __ldg(k_norm + tid);
  __syncthreads();

  const int half_rot = rot >> 1;
  if (tid < half_rot) {
    const float ang = static_cast<float>(pos) * __ldg(inv_freq + tid);
    const float2 sc = df2_sincosf(ang);
    const float a = ks[tid], b = ks[tid + half_rot];
    ks[tid]            = a * sc.y - b * sc.x;
    ks[tid + half_rot] = b * sc.y + a * sc.x;
  }
  __syncthreads();
  if (tid < hd) tmp_k[off + tid] = __float2half_rn(fminf(fmaxf(ks[tid], -65000.0f), 65000.0f));
}

// DFlash2 Online-Softmax Non-Causal Cache-Aware Attention (hd=128, FP16 KV cache, certified eval_exp_neg!) -> FP32
__global__ __launch_bounds__(128)
void k_df2_attn_noncausal_fp16(
    const float* __restrict__ q_in,
    const __half* __restrict__ kc_layer, const __half* __restrict__ vc_layer,
    const __half* __restrict__ tmp_k, const __half* __restrict__ tmp_v,
    const float* __restrict__ q_norm,
    const float* __restrict__ inv_freq,
    const int32_t* __restrict__ d_pos0,
    int32_t B_df, int32_t nh, int32_t nkv, int32_t swa, int32_t hd, int32_t rot, float eps,
    float* __restrict__ out_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t is_causal = 0) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  if (h >= nh || t >= B_df) return;
  const int tid = threadIdx.x;  // 0..127 (hd=128)
  const int wid = tid >> 5, lane = tid & 31;
  const int32_t pos0 = *d_pos0;
  const int32_t pos = pos0 + t;
  const int rep = nh / nkv;
  const int kv = h / rep;
  const float inv_sqrt_hd = rsqrtf(static_cast<float>(hd));

  __shared__ float qs[128];
  __shared__ float red[4];
  __shared__ float s_sc[4];
  __shared__ float s_alpha[4];
  __shared__ float s_pval[4];

  const float* qi = q_in + (static_cast<size_t>(t) * nh + h) * hd;
  const float qv = (tid < hd) ? qi[tid] : 0.0f;
  float sq = warp_reduce_sum(qv * qv);
  if (lane == 0) red[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    float ex_q = 0.0f, tl_q = 0.0f;
    const float tot = red[0] + red[1] + red[2] + red[3];
    red[0] = df2_eval_rsqrt_folded(is_neutr, tbl, tot / static_cast<float>(hd) + eps, &ex_q, &tl_q);
    if (is_neutr) {
      if (ex_q != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex_q);
      if (tl_q != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl_q);
    }
  }
  __syncthreads();
  if (tid < hd) qs[tid] = (qv * red[0]) * __ldg(q_norm + tid);
  __syncthreads();

  const int half_rot = rot >> 1;
  if (tid < half_rot) {
    const float ang = static_cast<float>(pos) * __ldg(inv_freq + tid);
    const float2 sc = df2_sincosf(ang);
    const float a = qs[tid], b = qs[tid + half_rot];
    qs[tid]            = a * sc.y - b * sc.x;
    qs[tid + half_rot] = b * sc.y + a * sc.x;
  }
  __syncthreads();

  const float4 q4 = *reinterpret_cast<const float4*>(qs + lane * 4);
  const __half* k_cache_kv = kc_layer + static_cast<size_t>(kv) * swa * hd;
  const __half* v_cache_kv = vc_layer + static_cast<size_t>(kv) * swa * hd;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o_acc = 0.0f;
  float ex_s = 0.0f, tl_s = 0.0f;

  // 1. Attend over cached sliding window [k_beg .. pos0 - 1] (exact query_pos - key_pos < swa)
  const int32_t k_beg = (pos + 1 > swa) ? (pos + 1 - swa) : 0;
  for (int32_t kb = k_beg; kb < pos0; kb += 4) {
    const int32_t kp = kb + wid;
    float sc = -1e30f;
    if (kp < pos0) {
      const size_t slot = static_cast<size_t>(kp % swa);
      const uint2 kh = __ldg(reinterpret_cast<const uint2*>(k_cache_kv + slot * hd + lane * 4));
      const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kh.x));
      const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kh.y));
      const float dot = q4.x * k01.x + q4.y * k01.y + q4.z * k23.x + q4.w * k23.y;
      sc = warp_reduce_sum(dot) * inv_sqrt_hd;
    }
    if (lane == 0) s_sc[wid] = sc;
    __syncthreads();

    const int cnt = min(4, pos0 - kb);
    if (tid == 0) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (j < cnt) {
          const float s_val = s_sc[j];
          const float m_new = fmaxf(m_max, s_val);
          const float alpha = (m_max > -1e29f) ? eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, m_max - m_new, &ex_s, &tl_s) : 0.0f;
          const float p_val = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, s_val - m_new, &ex_s, &tl_s);
          s_alpha[j] = alpha;
          s_pval[j]  = p_val;
          l_sum = l_sum * alpha + p_val;
          m_max = m_new;
        }
      }
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < cnt) {
        const size_t slot = static_cast<size_t>((kb + j) % swa);
        const float vv = (tid < hd) ? __half2float(__ldg(v_cache_kv + slot * hd + tid)) : 0.0f;
        o_acc = o_acc * s_alpha[j] + s_pval[j] * vv;
      }
    }
    __syncthreads();
  }

  // 2. Attend over transient noise tokens [0 .. j_lim - 1] (causal: t+1, non-causal: B_df)
  const int32_t j_lim = is_causal ? (t + 1) : B_df;
  for (int32_t jb = 0; jb < j_lim; jb += 4) {
    const int32_t jp = jb + wid;
    float sc = -1e30f;
    if (jp < j_lim) {
      const size_t off = (static_cast<size_t>(jp) * nkv + kv) * hd;
      const uint2 kh = __ldg(reinterpret_cast<const uint2*>(tmp_k + off + lane * 4));
      const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kh.x));
      const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kh.y));
      const float dot = q4.x * k01.x + q4.y * k01.y + q4.z * k23.x + q4.w * k23.y;
      sc = warp_reduce_sum(dot) * inv_sqrt_hd;
    }
    if (lane == 0) s_sc[wid] = sc;
    __syncthreads();

    const int cnt = min(4, j_lim - jb);
    if (tid == 0) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (j < cnt) {
          const float s_val = s_sc[j];
          const float m_new = fmaxf(m_max, s_val);
          const float alpha = (m_max > -1e29f) ? eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, m_max - m_new, &ex_s, &tl_s) : 0.0f;
          const float p_val = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, s_val - m_new, &ex_s, &tl_s);
          s_alpha[j] = alpha;
          s_pval[j]  = p_val;
          l_sum = l_sum * alpha + p_val;
          m_max = m_new;
        }
      }
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < cnt) {
        const size_t off = (static_cast<size_t>(jb + j) * nkv + kv) * hd;
        const float vv = (tid < hd) ? __half2float(__ldg(tmp_v + off + tid)) : 0.0f;
        o_acc = o_acc * s_alpha[j] + s_pval[j] * vv;
      }
    }
    __syncthreads();
  }

  if (tid == 0) s_sc[0] = l_sum;
  __syncthreads();
  l_sum = s_sc[0];

  if (is_neutr && tid == 0) {
    if (ex_s != 0.0f) atomicAdd(d_ex + CH_ATTN_SOFTMAX_GATE, ex_s);
    if (tl_s != 0.0f) atomicAdd(d_tl + CH_ATTN_SOFTMAX_GATE, tl_s);
  }
  if (tid < hd) {
    out_f32[(static_cast<size_t>(t) * nh + h) * hd + tid] = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
  }
}

// Batched DFlash2 Online-Softmax Non-Causal/Causal Cache-Aware Attention across B slots x B_df tokens!
// Grid: dim3(nh, B * B_df), Block: 128. Reads slot sid = d_b_slot_ids[b] from d_b_kc/d_b_vc.
// [M9-A3] Optional disjoint read-only overlay (d_ovl_kc/d_ovl_vc/d_ovl_len) covers tail [pos0 - ovl_len .. pos0 - 1]
// without ever mutating d_b_kc/d_b_vc during overlapped speculative drafting!
__global__ __launch_bounds__(128)
void k_df2_attn_noncausal_fp16_batch(
    const float* __restrict__ q_in,
    const __half* __restrict__ d_b_kc, const __half* __restrict__ d_b_vc,
    const __half* __restrict__ tmp_k, const __half* __restrict__ tmp_v,
    const float* __restrict__ q_norm,
    const float* __restrict__ inv_freq,
    const int32_t* __restrict__ d_b_slot_ids,
    const int32_t* __restrict__ d_b_pos0,
    int32_t layer_idx, int32_t n_layers,
    int32_t B, int32_t B_df, int32_t nh, int32_t nkv, int32_t swa, int32_t hd, int32_t rot, float eps,
    float* __restrict__ out_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t is_causal = 0,
    const __half* __restrict__ d_ovl_kc = nullptr,
    const __half* __restrict__ d_ovl_vc = nullptr,
    const int32_t* __restrict__ d_ovl_len = nullptr,
    const int32_t* __restrict__ d_rope_pos0 = nullptr) {
  const int h = blockIdx.x;
  const int m = blockIdx.y;
  if (h >= nh || m >= B * B_df) return;
  const int b = m / B_df;
  const int t = m % B_df;
  const int tid = threadIdx.x;  // 0..127 (hd=128)
  const int wid = tid >> 5, lane = tid & 31;
  const int32_t sid       = d_b_slot_ids[b];
  const int32_t pos0      = d_b_pos0[b];
  const int32_t rope_pos0 = (d_rope_pos0 != nullptr) ? d_rope_pos0[b] : pos0;
  const int32_t pos       = rope_pos0 + t;
  const int rep = nh / nkv;
  const int kv = h / rep;
  const float inv_sqrt_hd = rsqrtf(static_cast<float>(hd));

  __shared__ float qs[128];
  __shared__ float red[4];
  __shared__ float s_sc[4];
  __shared__ float s_alpha[4];
  __shared__ float s_pval[4];

  const float* qi = q_in + (static_cast<size_t>(m) * nh + h) * hd;
  const float qv = (tid < hd) ? qi[tid] : 0.0f;
  float sq = warp_reduce_sum(qv * qv);
  if (lane == 0) red[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    float ex_q = 0.0f, tl_q = 0.0f;
    const float tot = red[0] + red[1] + red[2] + red[3];
    red[0] = df2_eval_rsqrt_folded(is_neutr, tbl, tot / static_cast<float>(hd) + eps, &ex_q, &tl_q);
    if (is_neutr) {
      if (ex_q != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex_q);
      if (tl_q != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl_q);
    }
  }
  __syncthreads();
  if (tid < hd) qs[tid] = (qv * red[0]) * __ldg(q_norm + tid);
  __syncthreads();

  const int half_rot = rot >> 1;
  if (tid < half_rot) {
    const float ang = static_cast<float>(pos) * __ldg(inv_freq + tid);
    const float2 sc = df2_sincosf(ang);
    const float a = qs[tid], b_r = qs[tid + half_rot];
    qs[tid]            = a * sc.y - b_r * sc.x;
    qs[tid + half_rot] = b_r * sc.y + a * sc.x;
  }
  __syncthreads();

  const float4 q4 = *reinterpret_cast<const float4*>(qs + lane * 4);
  const size_t kv_layer_stride = static_cast<size_t>(nkv) * swa * hd;
  const size_t slot_layer_off  = (static_cast<size_t>(sid) * n_layers + layer_idx) * kv_layer_stride;
  const __half* k_cache_kv = d_b_kc + slot_layer_off + static_cast<size_t>(kv) * swa * hd;
  const __half* v_cache_kv = d_b_vc + slot_layer_off + static_cast<size_t>(kv) * swa * hd;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o_acc = 0.0f;
  float ex_s = 0.0f, tl_s = 0.0f;

  // 1a. Attend over slot `sid` cached sliding window [k_beg .. cache_end - 1]
  const int32_t k_beg = (pos + 1 > swa) ? (pos + 1 - swa) : 0;
  int32_t ovl_len = (d_ovl_kc != nullptr && d_ovl_vc != nullptr && d_ovl_len != nullptr && b == 0) ? *d_ovl_len : 0;
  if (ovl_len < 0) ovl_len = 0;
  if (ovl_len > kDf2MaxBlock) ovl_len = kDf2MaxBlock;
  if (ovl_len > pos0) ovl_len = pos0;
  const int32_t cache_end = pos0 - ovl_len;
  for (int32_t kb = k_beg; kb < cache_end; kb += 4) {
    const int32_t kp = kb + wid;
    float sc = -1e30f;
    if (kp < cache_end) {
      const size_t rslot = static_cast<size_t>(kp % swa);
      const uint2 kh = __ldg(reinterpret_cast<const uint2*>(k_cache_kv + rslot * hd + lane * 4));
      const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kh.x));
      const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kh.y));
      const float dot = q4.x * k01.x + q4.y * k01.y + q4.z * k23.x + q4.w * k23.y;
      sc = warp_reduce_sum(dot) * inv_sqrt_hd;
    }
    if (lane == 0) s_sc[wid] = sc;
    __syncthreads();

    const int cnt = min(4, cache_end - kb);
    if (tid == 0) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (j < cnt) {
          const float s_val = s_sc[j];
          const float m_new = fmaxf(m_max, s_val);
          const float alpha = (m_max > -1e29f) ? eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, m_max - m_new, &ex_s, &tl_s) : 0.0f;
          const float p_val = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, s_val - m_new, &ex_s, &tl_s);
          s_alpha[j] = alpha;
          s_pval[j]  = p_val;
          l_sum = l_sum * alpha + p_val;
          m_max = m_new;
        }
      }
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < cnt) {
        const size_t rslot = static_cast<size_t>((kb + j) % swa);
        const float vv = (tid < hd) ? __half2float(__ldg(v_cache_kv + rslot * hd + tid)) : 0.0f;
        o_acc = o_acc * s_alpha[j] + s_pval[j] * vv;
      }
    }
    __syncthreads();
  }

  // 1b. [M9-A3] Attend over disjoint read-only overlay [max(k_beg, cache_end) .. pos0 - 1]
  if (ovl_len > 0) {
    const int32_t ovl_beg = (k_beg > cache_end) ? k_beg : cache_end;
    const size_t ovl_layer_off = static_cast<size_t>(layer_idx) * static_cast<size_t>(kDf2MaxBlock) * static_cast<size_t>(nkv) * hd;
    const __half* ovl_k_l = d_ovl_kc + ovl_layer_off;
    const __half* ovl_v_l = d_ovl_vc + ovl_layer_off;
    for (int32_t kb = ovl_beg; kb < pos0; kb += 4) {
      const int32_t kp = kb + wid;
      float sc = -1e30f;
      if (kp < pos0) {
        const int32_t mi = kp - cache_end;
        const size_t off = (static_cast<size_t>(mi) * nkv + kv) * hd;
        const uint2 kh = __ldg(reinterpret_cast<const uint2*>(ovl_k_l + off + lane * 4));
        const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kh.x));
        const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kh.y));
        const float dot = q4.x * k01.x + q4.y * k01.y + q4.z * k23.x + q4.w * k23.y;
        sc = warp_reduce_sum(dot) * inv_sqrt_hd;
      }
      if (lane == 0) s_sc[wid] = sc;
      __syncthreads();

      const int cnt = min(4, pos0 - kb);
      if (tid == 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (j < cnt) {
            const float s_val = s_sc[j];
            const float m_new = fmaxf(m_max, s_val);
            const float alpha = (m_max > -1e29f) ? eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, m_max - m_new, &ex_s, &tl_s) : 0.0f;
            const float p_val = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, s_val - m_new, &ex_s, &tl_s);
            s_alpha[j] = alpha;
            s_pval[j]  = p_val;
            l_sum = l_sum * alpha + p_val;
            m_max = m_new;
          }
        }
      }
      __syncthreads();
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (j < cnt) {
          const int32_t mi = (kb + j) - cache_end;
          const size_t off = (static_cast<size_t>(mi) * nkv + kv) * hd;
          const float vv = (tid < hd) ? __half2float(__ldg(ovl_v_l + off + tid)) : 0.0f;
          o_acc = o_acc * s_alpha[j] + s_pval[j] * vv;
        }
      }
      __syncthreads();
    }
  }

  // 2. Attend over block `b` transient noise tokens [0 .. j_lim - 1]
  const int32_t j_lim = is_causal ? (t + 1) : B_df;
  const int32_t blk_base = b * B_df;
  for (int32_t jb = 0; jb < j_lim; jb += 4) {
    const int32_t jp = jb + wid;
    float sc = -1e30f;
    if (jp < j_lim) {
      const size_t off = (static_cast<size_t>(blk_base + jp) * nkv + kv) * hd;
      const uint2 kh = __ldg(reinterpret_cast<const uint2*>(tmp_k + off + lane * 4));
      const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kh.x));
      const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kh.y));
      const float dot = q4.x * k01.x + q4.y * k01.y + q4.z * k23.x + q4.w * k23.y;
      sc = warp_reduce_sum(dot) * inv_sqrt_hd;
    }
    if (lane == 0) s_sc[wid] = sc;
    __syncthreads();

    const int cnt = min(4, j_lim - jb);
    if (tid == 0) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (j < cnt) {
          const float s_val = s_sc[j];
          const float m_new = fmaxf(m_max, s_val);
          const float alpha = (m_max > -1e29f) ? eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, m_max - m_new, &ex_s, &tl_s) : 0.0f;
          const float p_val = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, s_val - m_new, &ex_s, &tl_s);
          s_alpha[j] = alpha;
          s_pval[j]  = p_val;
          l_sum = l_sum * alpha + p_val;
          m_max = m_new;
        }
      }
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j < cnt) {
        const size_t off = (static_cast<size_t>(blk_base + jb + j) * nkv + kv) * hd;
        const float vv = (tid < hd) ? __half2float(__ldg(tmp_v + off + tid)) : 0.0f;
        o_acc = o_acc * s_alpha[j] + s_pval[j] * vv;
      }
    }
    __syncthreads();
  }

  if (tid == 0) s_sc[0] = l_sum;
  __syncthreads();
  l_sum = s_sc[0];

  if (is_neutr && tid == 0) {
    if (ex_s != 0.0f) atomicAdd(d_ex + CH_ATTN_SOFTMAX_GATE, ex_s);
    if (tl_s != 0.0f) atomicAdd(d_tl + CH_ATTN_SOFTMAX_GATE, tl_s);
  }
  if (tid < hd) {
    out_f32[(static_cast<size_t>(m) * nh + h) * hd + tid] = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
  }
}

// =============================================================================
// [W15-A] GQA-4 Multi-Row SMEM-Tiled Split-KV DFlash2 Attention (hd=128, rep%4==0)
//
// Eliminates the 671 MB/round redundant KV re-reads & 1024 barriers/layer of the
// 1-head-1-row reference kernel by:
//   1. Pre-pass `k_df2_q_norm_rope_batch_f32` (in-place on transient Q once/layer,
//      zero duplicate Q-norm telemetry across splits, 0-ULP identical to reference).
//   2. `k_df2_attn_gqa4_split_fp16_batch` (256 threads = 8 warps x 32 lanes):
//      - Each CTA handles 4 Q heads sharing 1 KV head x up to 8 query rows (32x KV reuse!).
//      - Cooperative 128-bit coalesced load of 16 FP16 K + 16 FP16 V tokens into 8 KiB SMEM
//        (0-way bank conflicts on both STS.128 and LDS.64!).
//      - 8-token x 4-head FlashAttention-2 sub-warp softmax (all 32 lanes evaluate
//        certified `eval_exp_neg` in parallel in 1 SIMT call per 8 tokens; <=1 rescale/8 tokens!).
//      - Exact per-row SWA window [max(0, pos_t + 1 - swa), pos0) + optional disjoint overlay
//        [max(k_beg_t, cache_end), pos0) + transient noise block [0, is_causal ? t+1 : B_df).
//      - Partitioned across `num_splits` (16 for B=1, 8 for M_tot<=32, 4 for M_tot<=64, 1 for large batch).
//   3. `k_df2_attn_split_reduce_fp16` (128 threads/CTA, 1 CTA per (m, h)):
//      - Exact log-sum-exp reduction across splits using certified `eval_exp_neg`.
// 100% CUDA + AMD HIP (wave32) portable; 0 register spills; 0.0 KL lossless!
// =============================================================================

__device__ __forceinline__ float df2_warp_allreduce_sum(float v) {
  return ::strata::dflash2_core::warp_allreduce_sum(v);
}

// Pre-pass in-place Q RMSNorm + RoPE (once per layer before Split-KV -> zero duplicate CH_ATTN_RMS_QK telemetry!)
// Grid: dim3(nh, B * B_df), Block: 128.
__global__ __launch_bounds__(128)
void k_df2_q_norm_rope_batch_f32(
    float* __restrict__ q_io,
    const float* __restrict__ q_norm,
    const float* __restrict__ inv_freq,
    const int32_t* __restrict__ d_b_pos0,
    int32_t B, int32_t B_df, int32_t nh, int32_t hd, int32_t rot, float eps,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int h = blockIdx.x;
  const int m = blockIdx.y;
  if (h >= nh || m >= B * B_df) return;
  const int b = m / B_df;
  const int t = m % B_df;
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;
  const int32_t pos = d_b_pos0[b] + t;

  __shared__ float qs[128];
  __shared__ float red[4];

  float* qi = q_io + (static_cast<size_t>(m) * nh + h) * hd;
  const float qv = (tid < hd) ? qi[tid] : 0.0f;
  float sq = warp_reduce_sum(qv * qv);
  if (lane == 0) red[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    float ex_q = 0.0f, tl_q = 0.0f;
    const float tot = red[0] + red[1] + red[2] + red[3];
    red[0] = df2_eval_rsqrt_folded(is_neutr, tbl, tot / static_cast<float>(hd) + eps, &ex_q, &tl_q);
    if (is_neutr) {
      if (ex_q != 0.0f && d_ex != nullptr) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex_q);
      if (tl_q != 0.0f && d_tl != nullptr) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl_q);
    }
  }
  __syncthreads();
  if (tid < hd) qs[tid] = (qv * red[0]) * __ldg(q_norm + tid);
  __syncthreads();

  const int half_rot = rot >> 1;
  if (tid < half_rot) {
    const float ang = static_cast<float>(pos) * __ldg(inv_freq + tid);
    const float2 sc = df2_sincosf(ang);
    const float a = qs[tid], b_r = qs[tid + half_rot];
    qs[tid]            = a * sc.y - b_r * sc.x;
    qs[tid + half_rot] = b_r * sc.y + a * sc.x;
  }
  __syncthreads();
  if (tid < hd) qi[tid] = qs[tid];
}

// [v15] Fused Q RMSNorm + RoPE and transient noise-block K/V prep (eliminates 5 launches/round!).
// Grid: dim3(nh + nkv, B * B_df), Block: 128. (nh=16, nkv=4, M_tot=8 -> 160 CTAs = 94% of 170 SMs!)
__global__ __launch_bounds__(128)
void k_df2_qrope_kv_prep_fp16_batch(
    float* __restrict__ q_io,
    const float* __restrict__ k_in, const float* __restrict__ v_in,
    __half* __restrict__ tmp_k, __half* __restrict__ tmp_v,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    const float* __restrict__ inv_freq,
    const int32_t* __restrict__ d_b_pos0,
    int32_t B, int32_t B_df, int32_t nh, int32_t nkv, int32_t hd, int32_t rot, float eps,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t* __restrict__ d_rope_pos0 = nullptr) {
  const int bx = static_cast<int>(blockIdx.x);
  const int m  = static_cast<int>(blockIdx.y);
  if (bx >= nh + nkv || m >= B * B_df) return;
  const int b = m / B_df;
  const int t = m % B_df;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5, lane = tid & 31;
  const int half_rot = rot >> 1;

  __shared__ float s_vec[128];
  __shared__ float s_red[4];

  const bool is_q = (bx < nh);
  const float* nw = is_q ? q_norm : k_norm;
  const float nw_val = (tid < hd) ? __ldg(nw + tid) : 0.0f;
  const float inv_f  = (tid < half_rot) ? __ldg(inv_freq + tid) : 0.0f;

  strata_pdl_wait();
  const int32_t pos = ((d_rope_pos0 != nullptr) ? d_rope_pos0[b] : d_b_pos0[b]) + t;

  float* qi = nullptr;
  size_t kv_off = 0;
  float v_in_val = 0.0f;
  if (is_q) {
    qi = q_io + (static_cast<size_t>(m) * nh + bx) * hd;
    v_in_val = (tid < hd) ? qi[tid] : 0.0f;
  } else {
    const int kv = bx - nh;
    kv_off = (static_cast<size_t>(m) * nkv + kv) * hd;
    v_in_val = (tid < hd) ? k_in[kv_off + tid] : 0.0f;
    if (tid < hd) {
      tmp_v[kv_off + tid] = __float2half_rn(fminf(fmaxf(v_in[kv_off + tid], -65000.0f), 65000.0f));
    }
  }
  if (tid < hd) s_vec[tid] = v_in_val;
  float sq = warp_reduce_sum(v_in_val * v_in_val);
  if (lane == 0) s_red[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    float ex_r = 0.0f, tl_r = 0.0f;
    const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    s_red[0] = df2_eval_rsqrt_folded(is_neutr, tbl, tot / static_cast<float>(hd) + eps, &ex_r, &tl_r);
    if (is_neutr) {
      if (ex_r != 0.0f && d_ex != nullptr) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex_r);
      if (tl_r != 0.0f && d_tl != nullptr) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl_r);
    }
  }
  __syncthreads();
  if (tid < hd) s_vec[tid] = (s_vec[tid] * s_red[0]) * nw_val;
  __syncthreads();
  if (tid < half_rot) {
    const float ang = static_cast<float>(pos) * inv_f;
    const float2 sc = df2_sincosf(ang);
    const float a = s_vec[tid], b_r = s_vec[tid + half_rot];
    s_vec[tid]            = a * sc.y - b_r * sc.x;
    s_vec[tid + half_rot] = b_r * sc.y + a * sc.x;
  }
  __syncthreads();
  if (tid < hd) {
    if (is_q) qi[tid] = s_vec[tid];
    else      tmp_k[kv_off + tid] = __float2half_rn(fminf(fmaxf(s_vec[tid], -65000.0f), 65000.0f));
  }
  __syncthreads();
  strata_pdl_launch_dependents();
}

// [v17-A1] Copy Hop-1 intra-layer FP16 tmp_k/v[0..copy_k-1] into d_ovl_kc/vc[layer_idx, 0..copy_k-1] (0 extra projections!)
__global__ __launch_bounds__(256)
void k_df2_copy_tmp_to_ovl_kv(
    const __half* __restrict__ tmp_k,
    const __half* __restrict__ tmp_v,
    __half*       __restrict__ d_ovl_kc,
    __half*       __restrict__ d_ovl_vc,
    int32_t layer_idx, int32_t copy_k, int32_t nkv, int32_t hd) {
  const size_t n_half = static_cast<size_t>(copy_k) * static_cast<size_t>(nkv) * static_cast<size_t>(hd);
  const size_t n_u4   = n_half >> 3;  // 8 FP16 per uint4 (128-bit coalesced)
  const size_t ovl_layer_off =
      static_cast<size_t>(layer_idx) * static_cast<size_t>(kDf2MaxBlock) * static_cast<size_t>(nkv) * static_cast<size_t>(hd);
  const uint4* sk = reinterpret_cast<const uint4*>(tmp_k);
  const uint4* sv = reinterpret_cast<const uint4*>(tmp_v);
  uint4* dk = reinterpret_cast<uint4*>(d_ovl_kc + ovl_layer_off);
  uint4* dv = reinterpret_cast<uint4*>(d_ovl_vc + ovl_layer_off);
  for (size_t i = static_cast<size_t>(threadIdx.x); i < n_u4; i += 256) {
    dk[i] = sk[i];
    dv[i] = sv[i];
  }
}

// 8-token x 4-head FlashAttention-2 sub-warp online-softmax + P*V step over SMEM tile s_k/s_v[u0 .. u0+n_sub-1].
// MODE == 0: key valid iff (base_pos + k) >= bound (SWA lower bound k_beg_t).
// MODE == 1: key valid iff (base_pos + k) <  bound (transient noise upper bound j_lim_t).
// [v15] Q heads q0..q3 are register-cached once per CTA (eliminates per-k __ldg reloads!).
template <int MODE>
__device__ __forceinline__ void df2_gqa4_attend_subtile8(
    const __half (&s_k)[16][128],
    const __half (&s_v)[16][128],
    int u0, int n_sub, int32_t base_pos, int32_t bound,
    const float4& q0, const float4& q1, const float4& q2, const float4& q3,
    float inv_sqrt_hd, int lane, int hg,
    int32_t is_neutr, const FastSplineTables& tbl,
    float4& o0, float4& o1, float4& o2, float4& o3,
    float& m_h, float& l_h, bool& has_val,
    float& ex_s, float& tl_s) {
  if (n_sub <= 0) return;
  if (MODE == 0) {
    if (base_pos + n_sub - 1 < bound) return;
  } else {
    if (base_pos >= bound) return;
  }

  float my_sc = -3.402823466e+38f;
  uint32_t valid_bits = 0u;
  const int tk = lane & 7;

  // Single s_k SMEM load, single __half22float2, single tok_ok check per token; register-cached Q (0 reloads!).
  #pragma unroll 1
  for (int k = 0; k < 8; ++k) {
    if (k >= n_sub) break;
    const bool tok_ok = (MODE == 0) ? ((base_pos + k) >= bound) : ((base_pos + k) < bound);
    if (!tok_ok) continue;
    valid_bits |= (1u << k);
    const uint2 kh = reinterpret_cast<const uint2*>(s_k[u0 + k])[lane];
    const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kh.x));
    const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kh.y));
    float d0 = df2_warp_allreduce_sum(fmaf(q0.x, k01.x, fmaf(q0.y, k01.y, fmaf(q0.z, k23.x, q0.w * k23.y)))) * inv_sqrt_hd;
    float d1 = df2_warp_allreduce_sum(fmaf(q1.x, k01.x, fmaf(q1.y, k01.y, fmaf(q1.z, k23.x, q1.w * k23.y)))) * inv_sqrt_hd;
    float d2 = df2_warp_allreduce_sum(fmaf(q2.x, k01.x, fmaf(q2.y, k01.y, fmaf(q2.z, k23.x, q2.w * k23.y)))) * inv_sqrt_hd;
    float d3 = df2_warp_allreduce_sum(fmaf(q3.x, k01.x, fmaf(q3.y, k01.y, fmaf(q3.z, k23.x, q3.w * k23.y)))) * inv_sqrt_hd;
    if (tk == k) {
      my_sc = (hg == 0) ? d0 : ((hg == 1) ? d1 : ((hg == 2) ? d2 : d3));
    }
  }
  if (valid_bits == 0u) return;

  const bool my_valid = (((valid_bits >> tk) & 1u) != 0u);
  float m_blk = my_valid ? my_sc : -3.402823466e+38f;
  m_blk = fmaxf(m_blk, __shfl_xor_sync(0xFFFFFFFFu, m_blk, 4));
  m_blk = fmaxf(m_blk, __shfl_xor_sync(0xFFFFFFFFu, m_blk, 2));
  m_blk = fmaxf(m_blk, __shfl_xor_sync(0xFFFFFFFFu, m_blk, 1));

  const float m_new = has_val ? fmaxf(m_h, m_blk) : m_blk;
  float alpha_my = 1.0f;
  if (has_val) {
    const bool need_rescale = (m_new > m_h);
    if (__any_sync(0xFFFFFFFFu, need_rescale)) {
      float a_head = 1.0f;
      if (tk == 0 && need_rescale) {
        a_head = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, m_h - m_new, &ex_s, &tl_s);
      }
      const float a0 = __shfl_sync(0xFFFFFFFFu, a_head,  0);
      const float a1 = __shfl_sync(0xFFFFFFFFu, a_head,  8);
      const float a2 = __shfl_sync(0xFFFFFFFFu, a_head, 16);
      const float a3 = __shfl_sync(0xFFFFFFFFu, a_head, 24);
      if (a0 != 1.0f) { o0.x *= a0; o0.y *= a0; o0.z *= a0; o0.w *= a0; }
      if (a1 != 1.0f) { o1.x *= a1; o1.y *= a1; o1.z *= a1; o1.w *= a1; }
      if (a2 != 1.0f) { o2.x *= a2; o2.y *= a2; o2.z *= a2; o2.w *= a2; }
      if (a3 != 1.0f) { o3.x *= a3; o3.y *= a3; o3.z *= a3; o3.w *= a3; }
      alpha_my = (hg == 0) ? a0 : ((hg == 1) ? a1 : ((hg == 2) ? a2 : a3));
    }
  }

  // All 32 lanes evaluate certified eval_exp_neg in parallel (4 heads x up to 8 tokens)!
  const float p_my = my_valid
      ? ((my_sc == m_new) ? 1.0f : eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, my_sc - m_new, &ex_s, &tl_s))
      : 0.0f;

  float l_blk = p_my;
  l_blk += __shfl_xor_sync(0xFFFFFFFFu, l_blk, 4);
  l_blk += __shfl_xor_sync(0xFFFFFFFFu, l_blk, 2);
  l_blk += __shfl_xor_sync(0xFFFFFFFFu, l_blk, 1);
  l_h = has_val ? fmaf(l_h, alpha_my, l_blk) : l_blk;
  m_h = m_new;
  has_val = true;

  #pragma unroll 1
  for (int k = 0; k < 8; ++k) {
    if (k >= n_sub) break;
    if (!((valid_bits >> k) & 1u)) continue;
    const uint2 vh = reinterpret_cast<const uint2*>(s_v[u0 + k])[lane];
    const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vh.x));
    const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vh.y));
    const float p0 = __shfl_sync(0xFFFFFFFFu, p_my,  0 + k);
    const float p1 = __shfl_sync(0xFFFFFFFFu, p_my,  8 + k);
    const float p2 = __shfl_sync(0xFFFFFFFFu, p_my, 16 + k);
    const float p3 = __shfl_sync(0xFFFFFFFFu, p_my, 24 + k);
    o0.x = fmaf(p0, v01.x, o0.x); o0.y = fmaf(p0, v01.y, o0.y);
    o0.z = fmaf(p0, v23.x, o0.z); o0.w = fmaf(p0, v23.y, o0.w);
    o1.x = fmaf(p1, v01.x, o1.x); o1.y = fmaf(p1, v01.y, o1.y);
    o1.z = fmaf(p1, v23.x, o1.z); o1.w = fmaf(p1, v23.y, o1.w);
    o2.x = fmaf(p2, v01.x, o2.x); o2.y = fmaf(p2, v01.y, o2.y);
    o2.z = fmaf(p2, v23.x, o2.z); o2.w = fmaf(p2, v23.y, o2.w);
    o3.x = fmaf(p3, v01.x, o3.x); o3.y = fmaf(p3, v01.y, o3.y);
    o3.z = fmaf(p3, v23.x, o3.z); o3.w = fmaf(p3, v23.y, o3.w);
  }
}

// GQA-4 Multi-Row SMEM-Tiled Split-KV DFlash2 Attention (hd == 128, (nh/nkv) % 4 == 0).
// Precondition: `q_in` has already been Q-Norm + RoPE transformed by `k_df2_q_norm_rope_batch_f32`.
// Grid: dim3(nh / 4, num_splits, B * ((B_df + R_ROWS - 1) / R_ROWS)), Block: 256 (8 warps x 32 lanes).
// If `d_b_slot_ids == nullptr`, assumes single-seq slot sid = 0 (compatible with d_kc/d_vc directly!).
template <int32_t R_ROWS = 8>
__global__ __launch_bounds__(256, 2)
void k_df2_attn_gqa4_split_fp16_batch(
    const float* __restrict__ q_in,
    const __half* __restrict__ d_b_kc, const __half* __restrict__ d_b_vc,
    const __half* __restrict__ tmp_k, const __half* __restrict__ tmp_v,
    const int32_t* __restrict__ d_b_slot_ids,
    const int32_t* __restrict__ d_b_pos0,
    int32_t layer_idx, int32_t n_layers,
    int32_t B, int32_t B_df, int32_t nh, int32_t nkv, int32_t swa,
    int32_t num_splits,
    float* __restrict__ out_f32,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t is_causal = 0,
    const __half* __restrict__ d_ovl_kc = nullptr,
    const __half* __restrict__ d_ovl_vc = nullptr,
    const int32_t* __restrict__ d_ovl_len = nullptr,
    __half* __restrict__ out_f16 = nullptr,
    const int32_t* __restrict__ d_rope_pos0 = nullptr) {
  static_assert(R_ROWS == 8 || R_ROWS == 16, "R_ROWS must be 8 or 16");
  constexpr int NR = R_ROWS >> 3;
  if (B <= 0 || B_df <= 0 || num_splits <= 0) return;
  const int qh0 = static_cast<int>(blockIdx.x) * 4;
  const int sp  = static_cast<int>(blockIdx.y);
  const int n_rblks = (B_df + R_ROWS - 1) / R_ROWS;
  const int b = static_cast<int>(blockIdx.z) / n_rblks;
  const int r_blk = static_cast<int>(blockIdx.z) % n_rblks;
  if (qh0 + 3 >= nh || sp >= num_splits || b >= B) return;

  const int tid  = threadIdx.x;   // 0..255
  const int wid  = tid >> 5;      // 0..7 (query row offset in 8-row sub-block)
  const int lane = tid & 31;      // 0..31 (float4 dims [lane*4 .. lane*4+3])
  const int hg   = lane >> 3;     // 0..3 (which of the 4 Q heads owns this lane's softmax state)
  const int lt   = tid >> 4;      // 0..15 (cooperative load row)
  const int lw   = tid & 15;      // 0..15 (cooperative load uint4 = 8 halfs)

  const int r_base = r_blk * R_ROWS;
  const int32_t sid       = (d_b_slot_ids != nullptr) ? d_b_slot_ids[b] : 0;
  const int32_t pos0      = d_b_pos0[b];
  const int32_t rope_pos0 = (d_rope_pos0 != nullptr) ? d_rope_pos0[b] : pos0;
  const int32_t lo        = (rope_pos0 + r_base + 1 > swa) ? (rope_pos0 + r_base + 1 - swa) : 0;

  const int rep = nh / nkv;
  const int kv  = qh0 / rep;
  const float inv_sqrt_hd = rsqrtf(128.0f);

  int t_arr[NR];
  bool valid_row[NR];
  int m_arr[NR];
  int32_t k_beg_t[NR];
  float4 q0[NR], q1[NR], q2[NR], q3[NR];
  float4 o0[NR], o1[NR], o2[NR], o3[NR];
  float m_h[NR], l_h[NR];
  bool has_val[NR];

  #pragma unroll
  for (int rr = 0; rr < NR; ++rr) {
    t_arr[rr] = r_base + wid + (rr << 3);
    valid_row[rr] = (t_arr[rr] < B_df);
    m_arr[rr] = b * B_df + t_arr[rr];
    const int32_t pos_t = rope_pos0 + t_arr[rr];
    k_beg_t[rr] = (pos_t + 1 > swa) ? (pos_t + 1 - swa) : 0;
    const float* q_base = valid_row[rr]
        ? (q_in + (static_cast<size_t>(m_arr[rr]) * nh + qh0) * 128 + lane * 4)
        : nullptr;
    q0[rr] = valid_row[rr] ? __ldg(reinterpret_cast<const float4*>(q_base + 0 * 128)) : make_float4(0.f, 0.f, 0.f, 0.f);
    q1[rr] = valid_row[rr] ? __ldg(reinterpret_cast<const float4*>(q_base + 1 * 128)) : make_float4(0.f, 0.f, 0.f, 0.f);
    q2[rr] = valid_row[rr] ? __ldg(reinterpret_cast<const float4*>(q_base + 2 * 128)) : make_float4(0.f, 0.f, 0.f, 0.f);
    q3[rr] = valid_row[rr] ? __ldg(reinterpret_cast<const float4*>(q_base + 3 * 128)) : make_float4(0.f, 0.f, 0.f, 0.f);
    o0[rr] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    o1[rr] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    o2[rr] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    o3[rr] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    m_h[rr] = -1e30f;
    l_h[rr] = 0.0f;
    has_val[rr] = false;
  }
  float ex_s = 0.0f, tl_s = 0.0f;

  alignas(16) __shared__ __half s_k[16][128];
  alignas(16) __shared__ __half s_v[16][128];
  __shared__ float s_ex[8];
  __shared__ float s_tl[8];

  int32_t ovl_len = (d_ovl_kc != nullptr && d_ovl_vc != nullptr && d_ovl_len != nullptr && b == 0) ? *d_ovl_len : 0;
  if (ovl_len < 0) ovl_len = 0;
  if (ovl_len > kDf2MaxBlock) ovl_len = kDf2MaxBlock;
  if (ovl_len > pos0) ovl_len = pos0;
  const int32_t cache_end = pos0 - ovl_len;

  const size_t kv_layer_stride = static_cast<size_t>(nkv) * swa * 128;
  const size_t slot_layer_off  = (static_cast<size_t>(sid) * n_layers + layer_idx) * kv_layer_stride;
  const __half* k_cache_kv = d_b_kc + slot_layer_off + static_cast<size_t>(kv) * swa * 128;
  const __half* v_cache_kv = d_b_vc + slot_layer_off + static_cast<size_t>(kv) * swa * 128;

  // 1a. Cached sliding window [lo, cache_end) split evenly across num_splits
  const int32_t nctx = (cache_end > lo) ? (cache_end - lo) : 0;
  const int32_t per  = (nctx + num_splits - 1) / num_splits;
  const int32_t c_start = sp * per;
  const int32_t c_end   = (c_start + per < nctx) ? (c_start + per) : nctx;

  #pragma unroll 1
  for (int32_t j0 = c_start; j0 < c_end; j0 += 16) {
    const int32_t tlen = ((c_end - j0) < 16) ? (c_end - j0) : 16;
    if (lt < tlen) {
      const int32_t kp = lo + j0 + lt;
      const size_t rslot = static_cast<size_t>(kp % swa);
      reinterpret_cast<uint4*>(s_k[lt])[lw] =
          __ldg(reinterpret_cast<const uint4*>(k_cache_kv + rslot * 128 + lw * 8));
      reinterpret_cast<uint4*>(s_v[lt])[lw] =
          __ldg(reinterpret_cast<const uint4*>(v_cache_kv + rslot * 128 + lw * 8));
    }
    __syncthreads();

    #pragma unroll 1
    for (int u0 = 0; u0 < tlen; u0 += 8) {
      const int n_sub = ((tlen - u0) < 8) ? (tlen - u0) : 8;
      #pragma unroll
      for (int rr = 0; rr < NR; ++rr) {
        if (valid_row[rr]) {
          df2_gqa4_attend_subtile8<0>(
              s_k, s_v, u0, n_sub, lo + j0 + u0, k_beg_t[rr],
              q0[rr], q1[rr], q2[rr], q3[rr], inv_sqrt_hd, lane, hg, is_neutr, tbl,
              o0[rr], o1[rr], o2[rr], o3[rr], m_h[rr], l_h[rr], has_val[rr], ex_s, tl_s);
        }
      }
    }
    __syncthreads();
  }

  // 1b + 2. Disjoint overlay & transient noise block handled on final split ONLY!
  if (sp == num_splits - 1) {
    if (ovl_len > 0) {
      const int32_t ovl_lo  = (lo > cache_end) ? lo : cache_end;
      const int32_t ovl_cnt = (pos0 > ovl_lo) ? (pos0 - ovl_lo) : 0;
      const size_t ovl_layer_off =
          static_cast<size_t>(layer_idx) * static_cast<size_t>(kDf2MaxBlock) * static_cast<size_t>(nkv) * 128;
      const __half* ovl_k_l = d_ovl_kc + ovl_layer_off;
      const __half* ovl_v_l = d_ovl_vc + ovl_layer_off;
      #pragma unroll 1
      for (int32_t j0 = 0; j0 < ovl_cnt; j0 += 16) {
        const int32_t tlen = ((ovl_cnt - j0) < 16) ? (ovl_cnt - j0) : 16;
        if (lt < tlen) {
          const int32_t kp = ovl_lo + j0 + lt;
          const int32_t mi = kp - cache_end;
          const size_t off = (static_cast<size_t>(mi) * nkv + kv) * 128;
          reinterpret_cast<uint4*>(s_k[lt])[lw] =
              __ldg(reinterpret_cast<const uint4*>(ovl_k_l + off + lw * 8));
          reinterpret_cast<uint4*>(s_v[lt])[lw] =
              __ldg(reinterpret_cast<const uint4*>(ovl_v_l + off + lw * 8));
        }
        __syncthreads();

        #pragma unroll 1
        for (int u0 = 0; u0 < tlen; u0 += 8) {
          const int n_sub = ((tlen - u0) < 8) ? (tlen - u0) : 8;
          #pragma unroll
          for (int rr = 0; rr < NR; ++rr) {
            if (valid_row[rr]) {
              df2_gqa4_attend_subtile8<0>(
                  s_k, s_v, u0, n_sub, ovl_lo + j0 + u0, k_beg_t[rr],
                  q0[rr], q1[rr], q2[rr], q3[rr], inv_sqrt_hd, lane, hg, is_neutr, tbl,
                  o0[rr], o1[rr], o2[rr], o3[rr], m_h[rr], l_h[rr], has_val[rr], ex_s, tl_s);
            }
          }
        }
        __syncthreads();
      }
    }

    const int32_t blk_base = b * B_df;
    const int32_t cta_j_lim = is_causal ? (((r_base + R_ROWS) < B_df) ? (r_base + R_ROWS) : B_df) : B_df;
    #pragma unroll 1
    for (int32_t j0 = 0; j0 < cta_j_lim; j0 += 16) {
      const int32_t tlen = ((cta_j_lim - j0) < 16) ? (cta_j_lim - j0) : 16;
      if (lt < tlen) {
        const size_t off = (static_cast<size_t>(blk_base + j0 + lt) * nkv + kv) * 128;
        reinterpret_cast<uint4*>(s_k[lt])[lw] =
            __ldg(reinterpret_cast<const uint4*>(tmp_k + off + lw * 8));
        reinterpret_cast<uint4*>(s_v[lt])[lw] =
            __ldg(reinterpret_cast<const uint4*>(tmp_v + off + lw * 8));
      }
      __syncthreads();

      #pragma unroll 1
      for (int u0 = 0; u0 < tlen; u0 += 8) {
        const int n_sub = ((tlen - u0) < 8) ? (tlen - u0) : 8;
        #pragma unroll
        for (int rr = 0; rr < NR; ++rr) {
          if (valid_row[rr]) {
            const int32_t j_lim_t = is_causal ? (t_arr[rr] + 1) : B_df;
            df2_gqa4_attend_subtile8<1>(
                s_k, s_v, u0, n_sub, j0 + u0, j_lim_t,
                q0[rr], q1[rr], q2[rr], q3[rr], inv_sqrt_hd, lane, hg, is_neutr, tbl,
                o0[rr], o1[rr], o2[rr], o3[rr], m_h[rr], l_h[rr], has_val[rr], ex_s, tl_s);
          }
        }
      }
      __syncthreads();
    }
  }

  // Record certified spline telemetry once per CTA (zero duplicate counts!)
  if (is_neutr) {
    ex_s = warp_reduce_sum(ex_s);
    tl_s = warp_reduce_sum(tl_s);
    if (lane == 0) {
      s_ex[wid] = ex_s;
      s_tl[wid] = tl_s;
    }
    __syncthreads();
    if (tid == 0) {
      float tex = 0.0f, ttl = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) { tex += s_ex[w]; ttl += s_tl[w]; }
      if (tex != 0.0f && d_ex != nullptr) atomicAdd(d_ex + CH_ATTN_SOFTMAX_GATE, tex);
      if (ttl != 0.0f && d_tl != nullptr) atomicAdd(d_tl + CH_ATTN_SOFTMAX_GATE, ttl);
    }
  }

  #pragma unroll
  for (int rr = 0; rr < NR; ++rr) {
    if (!valid_row[rr]) continue;
    const size_t o_row = static_cast<size_t>(m_arr[rr]) * nh;
    if (num_splits == 1) {
      const float l0 = has_val[rr] ? __shfl_sync(0xFFFFFFFFu, l_h[rr],  0) : 0.0f;
      const float l1 = has_val[rr] ? __shfl_sync(0xFFFFFFFFu, l_h[rr],  8) : 0.0f;
      const float l2 = has_val[rr] ? __shfl_sync(0xFFFFFFFFu, l_h[rr], 16) : 0.0f;
      const float l3 = has_val[rr] ? __shfl_sync(0xFFFFFFFFu, l_h[rr], 24) : 0.0f;
      const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
      const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
      const float inv2 = (l2 > 0.0f) ? (1.0f / l2) : 0.0f;
      const float inv3 = (l3 > 0.0f) ? (1.0f / l3) : 0.0f;
      const float4 r0 = make_float4(o0[rr].x * inv0, o0[rr].y * inv0, o0[rr].z * inv0, o0[rr].w * inv0);
      const float4 r1 = make_float4(o1[rr].x * inv1, o1[rr].y * inv1, o1[rr].z * inv1, o1[rr].w * inv1);
      const float4 r2 = make_float4(o2[rr].x * inv2, o2[rr].y * inv2, o2[rr].z * inv2, o2[rr].w * inv2);
      const float4 r3 = make_float4(o3[rr].x * inv3, o3[rr].y * inv3, o3[rr].z * inv3, o3[rr].w * inv3);
      if (out_f32 != nullptr) {
        *reinterpret_cast<float4*>(out_f32 + (o_row + (qh0 + 0)) * 128 + lane * 4) = r0;
        *reinterpret_cast<float4*>(out_f32 + (o_row + (qh0 + 1)) * 128 + lane * 4) = r1;
        *reinterpret_cast<float4*>(out_f32 + (o_row + (qh0 + 2)) * 128 + lane * 4) = r2;
        *reinterpret_cast<float4*>(out_f32 + (o_row + (qh0 + 3)) * 128 + lane * 4) = r3;
      }
      if (out_f16 != nullptr) {
        auto pack_h4 = [](const float4& v) -> uint2 {
          const __half2 h01 = __floats2half2_rn(fminf(fmaxf(v.x, -65000.0f), 65000.0f), fminf(fmaxf(v.y, -65000.0f), 65000.0f));
          const __half2 h23 = __floats2half2_rn(fminf(fmaxf(v.z, -65000.0f), 65000.0f), fminf(fmaxf(v.w, -65000.0f), 65000.0f));
          return make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        };
        *reinterpret_cast<uint2*>(out_f16 + (o_row + (qh0 + 0)) * 128 + lane * 4) = pack_h4(r0);
        *reinterpret_cast<uint2*>(out_f16 + (o_row + (qh0 + 1)) * 128 + lane * 4) = pack_h4(r1);
        *reinterpret_cast<uint2*>(out_f16 + (o_row + (qh0 + 2)) * 128 + lane * 4) = pack_h4(r2);
        *reinterpret_cast<uint2*>(out_f16 + (o_row + (qh0 + 3)) * 128 + lane * 4) = pack_h4(r3);
      }
    } else {
      if ((lane & 7) == 0) {
        const size_t idx = (o_row + static_cast<size_t>(qh0 + hg)) * static_cast<size_t>(num_splits) + sp;
        part_m[idx] = has_val[rr] ? m_h[rr] : -1e30f;
        part_l[idx] = has_val[rr] ? l_h[rr] : 0.0f;
      }
      if (has_val[rr]) {
        *reinterpret_cast<float4*>(part_o + ((o_row + (qh0 + 0)) * static_cast<size_t>(num_splits) + sp) * 128 + lane * 4) = o0[rr];
        *reinterpret_cast<float4*>(part_o + ((o_row + (qh0 + 1)) * static_cast<size_t>(num_splits) + sp) * 128 + lane * 4) = o1[rr];
        *reinterpret_cast<float4*>(part_o + ((o_row + (qh0 + 2)) * static_cast<size_t>(num_splits) + sp) * 128 + lane * 4) = o2[rr];
        *reinterpret_cast<float4*>(part_o + ((o_row + (qh0 + 3)) * static_cast<size_t>(num_splits) + sp) * 128 + lane * 4) = o3[rr];
      }
    }
  }
}

#ifndef STRATA_HIP_AMD
__device__ __forceinline__ void df2_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
  (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

__device__ __forceinline__ void df2_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
  (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
#endif
}

// [v17.3] 4-Warp Tensor-Core FlashAttention-2 Split-KV GQA-4 DFlash2 Attention (hd == 128, (nh/nkv) % 4 == 0).
// Each CTA handles 8 query rows x 4 Q heads = 32 query vectors sharing 1 KV head (32x KV reuse!).
// 4 warps = 128 threads saturate ALL 4 Tensor Core sub-partitions per SM:
//   - Warps (0, 2) process Q rows 0..15 over even/odd 16-token KV halves of a 32-token tile.
//   - Warps (1, 3) process Q rows 16..31 over even/odd 16-token KV halves of a 32-token tile.
//   - Zero bank conflicts (XOR-swizzled s_q/s_k/s_v = 24.5 KiB SMEM -> 3+ CTAs/SM),
//     0 register spills (168-reg budget via launch_bounds(128, 3)), 0 LDGSTS,
//     100% NeuTR certified-spline compliant, PDL-chained!
// Grid: dim3(nh / 4, num_splits, B * ((B_df + 7) / 8)), Block: 128.
__global__ __launch_bounds__(128, 3)
void k_df2_attn_gqa4_tc_split_fp16_batch(
    const float* __restrict__ q_in,
    const __half* __restrict__ d_b_kc, const __half* __restrict__ d_b_vc,
    const __half* __restrict__ tmp_k, const __half* __restrict__ tmp_v,
    const int32_t* __restrict__ d_b_slot_ids,
    const int32_t* __restrict__ d_b_pos0,
    int32_t layer_idx, int32_t n_layers,
    int32_t B, int32_t B_df, int32_t nh, int32_t nkv, int32_t swa,
    int32_t num_splits,
    float* __restrict__ out_f32,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t is_causal,
    const __half* __restrict__ d_ovl_kc,
    const __half* __restrict__ d_ovl_vc,
    const int32_t* __restrict__ d_ovl_len,
    __half* __restrict__ out_f16,
    const int32_t* __restrict__ d_rope_pos0) {
  if (B <= 0 || B_df <= 0 || num_splits <= 0) return;
  const int qh0 = static_cast<int>(blockIdx.x) * 4;
  const int sp  = static_cast<int>(blockIdx.y);
  const int n_rblks = (B_df + 7) >> 3;
  const int b     = static_cast<int>(blockIdx.z) / n_rblks;
  const int r_blk = static_cast<int>(blockIdx.z) % n_rblks;
  if (qh0 + 3 >= nh || sp >= num_splits || b >= B) return;

  const int tid  = static_cast<int>(threadIdx.x);  // 0..127
  const int wid  = tid >> 5;                        // 0..3
  const int lane = tid & 31;                        // 0..31
  const int grp  = lane >> 2;                       // 0..7
  const int t4   = lane & 3;                        // 0..3
  const int wm   = wid & 1;                         // 0: Q rows 0..15, 1: Q rows 16..31
  const int wk   = wid >> 1;                        // 0: KV [0..15],   1: KV [16..31]
  const int r_base = r_blk * 8;
  const int r0 = (wm << 4) + grp;
  const int r8 = r0 + 8;

  alignas(16) __shared__ __half s_q[32][128];
  alignas(16) __shared__ union {
    struct {
      __half k[32][128];
      __half v[32][128];
    } kv;
    float o_wk1[32][128];
  } s_buf;
  __shared__ float s_m[2][32];
  __shared__ float s_l[2][32];
  __shared__ float s_ex[4];
  __shared__ float s_tl[4];

  strata_pdl_wait();

  const int32_t sid       = (d_b_slot_ids != nullptr) ? d_b_slot_ids[b] : 0;
  const int32_t pos0      = d_b_pos0[b];
  const int32_t rope_pos0 = (d_rope_pos0 != nullptr) ? d_rope_pos0[b] : pos0;
  const int32_t lo        = (rope_pos0 + r_base + 1 > swa) ? (rope_pos0 + r_base + 1 - swa) : 0;

  const int rep = nh / nkv;
  const int kv  = qh0 / rep;
  const float inv_sqrt_hd = rsqrtf(128.0f);

  // 1. Load 32 Q rows -> XOR-swizzled FP16 SMEM (s_q[32][128], 0 bank conflicts!)
  #pragma unroll
  for (int idx = tid; idx < 32 * 16; idx += 128) {
    const int r = idx >> 4;
    const int c = idx & 15;
    const int t = r_base + (r >> 2);
    const int hg = r & 3;
    const int c_phys = c ^ (r & 7);
    __half2* dst = reinterpret_cast<__half2*>(&s_q[r][c_phys << 3]);
    if (t < B_df) {
      const int m = b * B_df + t;
      const float* qp = q_in + (static_cast<size_t>(m) * nh + (qh0 + hg)) * 128u + (c << 3);
      const float4 f0 = __ldg(reinterpret_cast<const float4*>(qp));
      const float4 f1 = __ldg(reinterpret_cast<const float4*>(qp + 4));
      dst[0] = __floats2half2_rn(fminf(fmaxf(f0.x, -65000.0f), 65000.0f),
                                 fminf(fmaxf(f0.y, -65000.0f), 65000.0f));
      dst[1] = __floats2half2_rn(fminf(fmaxf(f0.z, -65000.0f), 65000.0f),
                                 fminf(fmaxf(f0.w, -65000.0f), 65000.0f));
      dst[2] = __floats2half2_rn(fminf(fmaxf(f1.x, -65000.0f), 65000.0f),
                                 fminf(fmaxf(f1.y, -65000.0f), 65000.0f));
      dst[3] = __floats2half2_rn(fminf(fmaxf(f1.z, -65000.0f), 65000.0f),
                                 fminf(fmaxf(f1.w, -65000.0f), 65000.0f));
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  const int t0_row = r_base + (r0 >> 2);
  const int t8_row = r_base + (r8 >> 2);
  const bool valid0 = (t0_row < B_df);
  const bool valid8 = (t8_row < B_df);
  const int32_t k_beg0 = (rope_pos0 + t0_row + 1 > swa) ? (rope_pos0 + t0_row + 1 - swa) : 0;
  const int32_t k_beg8 = (rope_pos0 + t8_row + 1 > swa) ? (rope_pos0 + t8_row + 1 - swa) : 0;
  const int32_t j_lim0 = is_causal ? (t0_row + 1) : B_df;
  const int32_t j_lim8 = is_causal ? (t8_row + 1) : B_df;

  const int q_ld_r      = (wm << 4) + (lane & 15);
  const int q_ld_c_off  = lane >> 4;
  const int k_ld_r_off  = ((lane >> 4) << 3) + (lane & 7);
  const int k_ld_c_off  = (lane >> 3) & 1;
  const int v_ld_tk_off = lane & 15;
  const int v_ld_c_off  = lane >> 4;
  const int tk_base     = wk << 4;

  float o_acc[16][4];
  #pragma unroll
  for (int dn = 0; dn < 16; ++dn) {
    o_acc[dn][0] = 0.0f; o_acc[dn][1] = 0.0f; o_acc[dn][2] = 0.0f; o_acc[dn][3] = 0.0f;
  }
  float m_i0 = -1e30f, m_i8 = -1e30f;
  float l_i0 = 0.0f,   l_i8 = 0.0f;
  bool  has0 = false,  has8 = false;
  float ex_s = 0.0f,   tl_s = 0.0f;
  auto eval_exp_t4 = [&](float x) -> float {
    float ex_t = 0.0f, tl_t = 0.0f;
    const float v = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, x, &ex_t, &tl_t);
    if (t4 == 0) { ex_s += ex_t; tl_s += tl_t; }
    return v;
  };

  auto attend_subtile16 = [&](int32_t tlen, int32_t tile_base_pos, int32_t bound0, int32_t bound8, int mode) {
    const int32_t n_my = (tlen > tk_base) ? (((tlen - tk_base) < 16) ? (tlen - tk_base) : 16) : 0;
    if (n_my <= 0) return;

    float s[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    #pragma unroll
    for (int c0 = 0; c0 < 16; c0 += 2) {
      uint32_t qa0, qa1, qa2, qa3;
      df2_ldmatrix_x4(qa0, qa1, qa2, qa3,
                      &s_q[q_ld_r][((c0 + q_ld_c_off) ^ (q_ld_r & 7)) << 3]);
      uint32_t kb00, kb01, kb10, kb11;
      const int kr = tk_base + k_ld_r_off;
      df2_ldmatrix_x4(kb00, kb01, kb10, kb11,
                      &s_buf.kv.k[kr][((c0 + k_ld_c_off) ^ (kr & 7)) << 3]);
      mma_m16n8k16_f16(s[0][0], s[0][1], s[0][2], s[0][3], qa0, qa1, qa2, qa3, kb00, kb01);
      mma_m16n8k16_f16(s[1][0], s[1][1], s[1][2], s[1][3], qa0, qa1, qa2, qa3, kb10, kb11);
    }

    const int32_t base_my = tile_base_pos + tk_base;
    const int k00 = t4 << 1;
    const int k01 = k00 + 1;
    const int k10 = 8 + k00;
    const int k11 = k10 + 1;

    auto key_ok = [&](bool vrow, int k_loc, int32_t bnd) -> bool {
      if (!vrow || k_loc >= n_my) return false;
      return (mode == 0) ? ((base_my + k_loc) >= bnd) : ((base_my + k_loc) < bnd);
    };
    const bool ok0_00 = key_ok(valid0, k00, bound0);
    const bool ok0_01 = key_ok(valid0, k01, bound0);
    const bool ok0_10 = key_ok(valid0, k10, bound0);
    const bool ok0_11 = key_ok(valid0, k11, bound0);
    const bool ok8_00 = key_ok(valid8, k00, bound8);
    const bool ok8_01 = key_ok(valid8, k01, bound8);
    const bool ok8_10 = key_ok(valid8, k10, bound8);
    const bool ok8_11 = key_ok(valid8, k11, bound8);

    const float s0_00 = ok0_00 ? (s[0][0] * inv_sqrt_hd) : -3.402823466e+38f;
    const float s0_01 = ok0_01 ? (s[0][1] * inv_sqrt_hd) : -3.402823466e+38f;
    const float s0_10 = ok0_10 ? (s[1][0] * inv_sqrt_hd) : -3.402823466e+38f;
    const float s0_11 = ok0_11 ? (s[1][1] * inv_sqrt_hd) : -3.402823466e+38f;
    const float s8_00 = ok8_00 ? (s[0][2] * inv_sqrt_hd) : -3.402823466e+38f;
    const float s8_01 = ok8_01 ? (s[0][3] * inv_sqrt_hd) : -3.402823466e+38f;
    const float s8_10 = ok8_10 ? (s[1][2] * inv_sqrt_hd) : -3.402823466e+38f;
    const float s8_11 = ok8_11 ? (s[1][3] * inv_sqrt_hd) : -3.402823466e+38f;

    float m_t0 = fmaxf(fmaxf(s0_00, s0_01), fmaxf(s0_10, s0_11));
    m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xFFFFFFFFu, m_t0, 1));
    m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xFFFFFFFFu, m_t0, 2));
    float m_t8 = fmaxf(fmaxf(s8_00, s8_01), fmaxf(s8_10, s8_11));
    m_t8 = fmaxf(m_t8, __shfl_xor_sync(0xFFFFFFFFu, m_t8, 1));
    m_t8 = fmaxf(m_t8, __shfl_xor_sync(0xFFFFFFFFu, m_t8, 2));

    const bool any_row = __any_sync(0xFFFFFFFFu, (m_t0 > -1e29f) || (m_t8 > -1e29f));
    if (!any_row) return;

    float p0_00 = 0.0f, p0_01 = 0.0f, p0_10 = 0.0f, p0_11 = 0.0f;
    const bool act0 = (m_t0 > -1e29f);
    float m_new0 = m_i0;
    if (act0) {
      m_new0 = has0 ? fmaxf(m_i0, m_t0) : m_t0;
      if (has0 && m_new0 > m_i0) {
        const float a0 = eval_exp_t4(m_i0 - m_new0);
        l_i0 *= a0;
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) { o_acc[dn][0] *= a0; o_acc[dn][1] *= a0; }
      }
      if (ok0_00) p0_00 = (s0_00 == m_new0) ? 1.0f : eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, s0_00 - m_new0, &ex_s, &tl_s);
      if (ok0_01) p0_01 = (s0_01 == m_new0) ? 1.0f : eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, s0_01 - m_new0, &ex_s, &tl_s);
      if (ok0_10) p0_10 = (s0_10 == m_new0) ? 1.0f : eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, s0_10 - m_new0, &ex_s, &tl_s);
      if (ok0_11) p0_11 = (s0_11 == m_new0) ? 1.0f : eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, s0_11 - m_new0, &ex_s, &tl_s);
    }
    // Keep full-mask __shfl_xor_sync strictly warp-uniform (never inside per-group `if (act0)` -> avoids sm_70+ ITS deadlock!).
    float l_blk0 = (p0_00 + p0_01) + (p0_10 + p0_11);
    l_blk0 += __shfl_xor_sync(0xFFFFFFFFu, l_blk0, 1);
    l_blk0 += __shfl_xor_sync(0xFFFFFFFFu, l_blk0, 2);
    if (act0) {
      l_i0 = has0 ? (l_i0 + l_blk0) : l_blk0;
      m_i0 = m_new0;
      has0 = true;
    }

    float p8_00 = 0.0f, p8_01 = 0.0f, p8_10 = 0.0f, p8_11 = 0.0f;
    const bool act8 = (m_t8 > -1e29f);
    float m_new8 = m_i8;
    if (act8) {
      m_new8 = has8 ? fmaxf(m_i8, m_t8) : m_t8;
      if (has8 && m_new8 > m_i8) {
        const float a8 = eval_exp_t4(m_i8 - m_new8);
        l_i8 *= a8;
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) { o_acc[dn][2] *= a8; o_acc[dn][3] *= a8; }
      }
      if (ok8_00) p8_00 = (s8_00 == m_new8) ? 1.0f : eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, s8_00 - m_new8, &ex_s, &tl_s);
      if (ok8_01) p8_01 = (s8_01 == m_new8) ? 1.0f : eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, s8_01 - m_new8, &ex_s, &tl_s);
      if (ok8_10) p8_10 = (s8_10 == m_new8) ? 1.0f : eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, s8_10 - m_new8, &ex_s, &tl_s);
      if (ok8_11) p8_11 = (s8_11 == m_new8) ? 1.0f : eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, s8_11 - m_new8, &ex_s, &tl_s);
    }
    float l_blk8 = (p8_00 + p8_01) + (p8_10 + p8_11);
    l_blk8 += __shfl_xor_sync(0xFFFFFFFFu, l_blk8, 1);
    l_blk8 += __shfl_xor_sync(0xFFFFFFFFu, l_blk8, 2);
    if (act8) {
      l_i8 = has8 ? (l_i8 + l_blk8) : l_blk8;
      m_i8 = m_new8;
      has8 = true;
    }

    auto pack_p2 = [](float a, float b) -> uint32_t {
      const __half2 h2 = __floats2half2_rn(a, b);
      return *reinterpret_cast<const uint32_t*>(&h2);
    };
    const uint32_t pa0 = pack_p2(p0_00, p0_01);
    const uint32_t pa1 = pack_p2(p8_00, p8_01);
    const uint32_t pa2 = pack_p2(p0_10, p0_11);
    const uint32_t pa3 = pack_p2(p8_10, p8_11);

    #pragma unroll
    for (int dn = 0; dn < 16; dn += 2) {
      uint32_t vb00, vb01, vb10, vb11;
      const int tk = tk_base + v_ld_tk_off;
      df2_ldmatrix_x4_trans(vb00, vb01, vb10, vb11,
                            &s_buf.kv.v[tk][((dn + v_ld_c_off) ^ (tk & 7)) << 3]);
      mma_m16n8k16_f16(o_acc[dn][0],     o_acc[dn][1],     o_acc[dn][2],     o_acc[dn][3],
                       pa0, pa1, pa2, pa3, vb00, vb01);
      mma_m16n8k16_f16(o_acc[dn + 1][0], o_acc[dn + 1][1], o_acc[dn + 1][2], o_acc[dn + 1][3],
                       pa0, pa1, pa2, pa3, vb10, vb11);
    }
  };

  int32_t ovl_len = (d_ovl_kc != nullptr && d_ovl_vc != nullptr && d_ovl_len != nullptr && b == 0) ? *d_ovl_len : 0;
  if (ovl_len < 0) ovl_len = 0;
  if (ovl_len > kDf2MaxBlock) ovl_len = kDf2MaxBlock;
  if (ovl_len > pos0) ovl_len = pos0;
  const int32_t cache_end = pos0 - ovl_len;

  const size_t kv_layer_stride = static_cast<size_t>(nkv) * swa * 128u;
  const size_t slot_layer_off  = (static_cast<size_t>(sid) * n_layers + layer_idx) * kv_layer_stride;
  const __half* k_cache_kv = d_b_kc + slot_layer_off + static_cast<size_t>(kv) * swa * 128u;
  const __half* v_cache_kv = d_b_vc + slot_layer_off + static_cast<size_t>(kv) * swa * 128u;

  // 2. Unified 3-stage 32-token KV loop (stage 0: cached SWA, stage 1: overlay, stage 2: transient noise)
  // Emits attend_subtile16 ONCE -> 3x smaller I-cache & tighter register allocation (0 PTX spills!).
  const int32_t nctx = (cache_end > lo) ? (cache_end - lo) : 0;
  const int32_t per  = (nctx + num_splits - 1) / num_splits;
  const int32_t c_start = sp * per;
  const int32_t c_end   = (c_start + per < nctx) ? (c_start + per) : nctx;

  const int32_t ovl_lo  = (lo > cache_end) ? lo : cache_end;
  const int32_t ovl_cnt = (ovl_len > 0 && pos0 > ovl_lo) ? (pos0 - ovl_lo) : 0;
  const size_t ovl_layer_off =
      static_cast<size_t>(layer_idx) * static_cast<size_t>(kDf2MaxBlock) * static_cast<size_t>(nkv) * 128u;
  const __half* ovl_k_l = (ovl_cnt > 0) ? (d_ovl_kc + ovl_layer_off) : nullptr;
  const __half* ovl_v_l = (ovl_cnt > 0) ? (d_ovl_vc + ovl_layer_off) : nullptr;
  const int32_t blk_base  = b * B_df;
  const int32_t cta_j_lim = is_causal ? (((r_base + 8) < B_df) ? (r_base + 8) : B_df) : B_df;

  const int n_stages = (sp == num_splits - 1) ? 3 : 1;
  #pragma unroll 1
  for (int stage = 0; stage < n_stages; ++stage) {
    const int32_t j_beg = (stage == 0) ? c_start : 0;
    const int32_t j_end = (stage == 0) ? c_end : ((stage == 1) ? ovl_cnt : cta_j_lim);
    const int32_t base0 = (stage == 0) ? lo : ((stage == 1) ? ovl_lo : 0);
    const int32_t bnd0  = (stage == 2) ? j_lim0 : k_beg0;
    const int32_t bnd8  = (stage == 2) ? j_lim8 : k_beg8;
    const int     mode  = (stage == 2) ? 1 : 0;
    #pragma unroll 1
    for (int32_t j0 = j_beg; j0 < j_end; j0 += 32) {
      const int32_t tlen = ((j_end - j0) < 32) ? (j_end - j0) : 32;
      #pragma unroll
      for (int idx = tid; idx < 32 * 16; idx += 128) {
        const int tk = idx >> 4;
        const int c  = idx & 15;
        const int c_phys = c ^ (tk & 7);
        if (tk < tlen) {
          const __half* kp_src;
          const __half* vp_src;
          if (stage == 0) {
            const size_t rslot = static_cast<size_t>((lo + j0 + tk) % swa);
            kp_src = k_cache_kv + rslot * 128u + (c << 3);
            vp_src = v_cache_kv + rslot * 128u + (c << 3);
          } else if (stage == 1) {
            const int32_t mi = (ovl_lo + j0 + tk) - cache_end;
            const size_t off = (static_cast<size_t>(mi) * nkv + kv) * 128u + (c << 3);
            kp_src = ovl_k_l + off;
            vp_src = ovl_v_l + off;
          } else {
            const size_t off = (static_cast<size_t>(blk_base + j0 + tk) * nkv + kv) * 128u + (c << 3);
            kp_src = tmp_k + off;
            vp_src = tmp_v + off;
          }
          *reinterpret_cast<uint4*>(&s_buf.kv.k[tk][c_phys << 3]) = __ldg(reinterpret_cast<const uint4*>(kp_src));
          *reinterpret_cast<uint4*>(&s_buf.kv.v[tk][c_phys << 3]) = __ldg(reinterpret_cast<const uint4*>(vp_src));
        } else {
          *reinterpret_cast<uint4*>(&s_buf.kv.k[tk][c_phys << 3]) = make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(&s_buf.kv.v[tk][c_phys << 3]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();
      attend_subtile16(tlen, base0 + j0, bnd0, bnd8, mode);
      __syncthreads();
    }
  }

  // 3. Exact intra-CTA merge of wk==0 and wk==1 halves (reuses s_buf.o_wk1 -> 0 extra SMEM!)
  if (wk == 1) {
    #pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
      const int c0 = (dn << 3) + (t4 << 1);
      s_buf.o_wk1[r0][c0 + 0] = o_acc[dn][0];
      s_buf.o_wk1[r0][c0 + 1] = o_acc[dn][1];
      s_buf.o_wk1[r8][c0 + 0] = o_acc[dn][2];
      s_buf.o_wk1[r8][c0 + 1] = o_acc[dn][3];
    }
    if (t4 == 0) {
      s_m[1][r0] = has0 ? m_i0 : -1e30f;
      s_l[1][r0] = has0 ? l_i0 : 0.0f;
      s_m[1][r8] = has8 ? m_i8 : -1e30f;
      s_l[1][r8] = has8 ? l_i8 : 0.0f;
    }
  }
  __syncthreads();

  if (wk == 0) {
    // Merge row r0
    {
      const float m1 = s_m[1][r0];
      const float l1 = s_l[1][r0];
      const bool h1 = (l1 > 0.0f);
      if (has0 && h1) {
        const float mn = fmaxf(m_i0, m1);
        const float a0 = (m_i0 == mn) ? 1.0f : eval_exp_t4(m_i0 - mn);
        const float a1 = (m1   == mn) ? 1.0f : eval_exp_t4(m1   - mn);
        m_i0 = mn;
        l_i0 = fmaf(a0, l_i0, a1 * l1);
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
          const int c0 = (dn << 3) + (t4 << 1);
          s_buf.o_wk1[r0][c0 + 0] = fmaf(a0, o_acc[dn][0], a1 * s_buf.o_wk1[r0][c0 + 0]);
          s_buf.o_wk1[r0][c0 + 1] = fmaf(a0, o_acc[dn][1], a1 * s_buf.o_wk1[r0][c0 + 1]);
        }
      } else if (has0) {
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
          const int c0 = (dn << 3) + (t4 << 1);
          s_buf.o_wk1[r0][c0 + 0] = o_acc[dn][0];
          s_buf.o_wk1[r0][c0 + 1] = o_acc[dn][1];
        }
      } else if (h1) {
        m_i0 = m1; l_i0 = l1; has0 = true;
      } else {
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
          const int c0 = (dn << 3) + (t4 << 1);
          s_buf.o_wk1[r0][c0 + 0] = 0.0f;
          s_buf.o_wk1[r0][c0 + 1] = 0.0f;
        }
      }
    }
    // Merge row r8
    {
      const float m1 = s_m[1][r8];
      const float l1 = s_l[1][r8];
      const bool h1 = (l1 > 0.0f);
      if (has8 && h1) {
        const float mn = fmaxf(m_i8, m1);
        const float a0 = (m_i8 == mn) ? 1.0f : eval_exp_t4(m_i8 - mn);
        const float a1 = (m1   == mn) ? 1.0f : eval_exp_t4(m1   - mn);
        m_i8 = mn;
        l_i8 = fmaf(a0, l_i8, a1 * l1);
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
          const int c0 = (dn << 3) + (t4 << 1);
          s_buf.o_wk1[r8][c0 + 0] = fmaf(a0, o_acc[dn][2], a1 * s_buf.o_wk1[r8][c0 + 0]);
          s_buf.o_wk1[r8][c0 + 1] = fmaf(a0, o_acc[dn][3], a1 * s_buf.o_wk1[r8][c0 + 1]);
        }
      } else if (has8) {
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
          const int c0 = (dn << 3) + (t4 << 1);
          s_buf.o_wk1[r8][c0 + 0] = o_acc[dn][2];
          s_buf.o_wk1[r8][c0 + 1] = o_acc[dn][3];
        }
      } else if (h1) {
        m_i8 = m1; l_i8 = l1; has8 = true;
      } else {
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
          const int c0 = (dn << 3) + (t4 << 1);
          s_buf.o_wk1[r8][c0 + 0] = 0.0f;
          s_buf.o_wk1[r8][c0 + 1] = 0.0f;
        }
      }
    }
    if (t4 == 0) {
      s_m[0][r0] = has0 ? m_i0 : -1e30f;
      s_l[0][r0] = has0 ? l_i0 : 0.0f;
      s_m[0][r8] = has8 ? m_i8 : -1e30f;
      s_l[0][r8] = has8 ? l_i8 : 0.0f;
    }
  }

  if (is_neutr) {
    ex_s = warp_reduce_sum(ex_s);
    tl_s = warp_reduce_sum(tl_s);
    if (lane == 0) {
      s_ex[wid] = ex_s;
      s_tl[wid] = tl_s;
    }
  }
  __syncthreads();

  if (is_neutr && tid == 0) {
    const float tex = (s_ex[0] + s_ex[1]) + (s_ex[2] + s_ex[3]);
    const float ttl = (s_tl[0] + s_tl[1]) + (s_tl[2] + s_tl[3]);
    if (tex != 0.0f && d_ex != nullptr) atomicAdd(d_ex + CH_ATTN_SOFTMAX_GATE, tex);
    if (ttl != 0.0f && d_tl != nullptr) atomicAdd(d_tl + CH_ATTN_SOFTMAX_GATE, ttl);
  }

  // 4. 100% coalesced 128-bit float4 / uint2 epilogue across ALL 4 warps!
  #pragma unroll
  for (int r = wid; r < 32; r += 4) {
    const int t = r_base + (r >> 2);
    if (t >= B_df) continue;
    const int hg = r & 3;
    const size_t o_row = static_cast<size_t>(b * B_df + t) * nh + static_cast<size_t>(qh0 + hg);
    const float mr = s_m[0][r];
    const float lr = s_l[0][r];
    const float4 v4 = reinterpret_cast<const float4*>(s_buf.o_wk1[r])[lane];
    if (num_splits == 1) {
      const float inv = (lr > 0.0f) ? (1.0f / lr) : 0.0f;
      const float4 r4 = make_float4(v4.x * inv, v4.y * inv, v4.z * inv, v4.w * inv);
      if (out_f32 != nullptr) {
        reinterpret_cast<float4*>(out_f32 + o_row * 128u)[lane] = r4;
      }
      if (out_f16 != nullptr) {
        const __half2 h01 = __floats2half2_rn(
            fminf(fmaxf(r4.x, -65000.0f), 65000.0f), fminf(fmaxf(r4.y, -65000.0f), 65000.0f));
        const __half2 h23 = __floats2half2_rn(
            fminf(fmaxf(r4.z, -65000.0f), 65000.0f), fminf(fmaxf(r4.w, -65000.0f), 65000.0f));
        reinterpret_cast<uint2*>(out_f16 + o_row * 128u)[lane] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
      }
    } else {
      const size_t idx = o_row * static_cast<size_t>(num_splits) + sp;
      if (lane == 0) {
        part_m[idx] = mr;
        part_l[idx] = lr;
      }
      if (lr > 0.0f) {
        reinterpret_cast<float4*>(part_o + idx * 128u)[lane] = v4;
      }
    }
  }
  __syncthreads();
  strata_pdl_launch_dependents();
}
#endif

// Split-KV exact online-softmax reduce kernel (Grid: dim3(nh, M_tot), Block: 128).
__global__ __launch_bounds__(128)
void k_df2_attn_split_reduce_fp16(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    float* __restrict__ out_f32,
    int32_t M_tot, int32_t nh, int32_t hd, int32_t num_splits,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    __half* __restrict__ out_f16 = nullptr) {
  const int h = blockIdx.x;
  const int m = blockIdx.y;
  if (h >= nh || m >= M_tot || num_splits <= 0 || num_splits > 16) return;
  const int tid = threadIdx.x;
  const size_t base = (static_cast<size_t>(m) * nh + h) * static_cast<size_t>(num_splits);

  __shared__ float s_w[16];
  __shared__ float s_inv_l;

  if (tid == 0) {
    float m_glob = -1e30f;
    bool any_valid = false;
    for (int sp = 0; sp < num_splits; ++sp) {
      const float ls = part_l[base + sp];
      if (ls > 0.0f) {
        const float ms = part_m[base + sp];
        if (!any_valid || ms > m_glob) {
          m_glob = ms;
          any_valid = true;
        }
      }
    }
    float l_glob = 0.0f;
    float ex_r = 0.0f, tl_r = 0.0f;
    if (any_valid) {
      for (int sp = 0; sp < num_splits; ++sp) {
        const float ls = part_l[base + sp];
        if (ls > 0.0f) {
          const float ms = part_m[base + sp];
          const float ws = (ms == m_glob)
              ? 1.0f
              : eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, ms - m_glob, &ex_r, &tl_r);
          s_w[sp] = ws;
          l_glob = fmaf(ws, ls, l_glob);
        } else {
          s_w[sp] = 0.0f;
        }
      }
    } else {
      for (int sp = 0; sp < num_splits; ++sp) s_w[sp] = 0.0f;
    }
    if (is_neutr) {
      if (ex_r != 0.0f && d_ex != nullptr) atomicAdd(d_ex + CH_ATTN_SOFTMAX_GATE, ex_r);
      if (tl_r != 0.0f && d_tl != nullptr) atomicAdd(d_tl + CH_ATTN_SOFTMAX_GATE, tl_r);
    }
    s_inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
  }
  __syncthreads();

  if (tid < hd) {
    float acc = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
      const float ws = s_w[sp];
      if (ws > 0.0f) {
        acc = fmaf(ws, __ldg(part_o + (base + sp) * hd + tid), acc);
      }
    }
    const float out_v = acc * s_inv_l;
    const size_t out_idx = (static_cast<size_t>(m) * nh + h) * hd + tid;
    if (out_f32 != nullptr) out_f32[out_idx] = out_v;
    if (out_f16 != nullptr) {
      out_f16[out_idx] = __float2half_rn(fminf(fmaxf(out_v, -65000.0f), 65000.0f));
    }
  }
}

// [v15] Warp-parallel 0-barrier Split-KV reduce (hd == 128, num_splits <= 32, float4 loads, parallel eval_exp_neg).
// Grid: dim3(nh, M_tot), Block: 32 (1 warp!). Skips dead out_f32 write when out_f32 == nullptr.
__global__ __launch_bounds__(32)
void k_df2_attn_split_reduce_fp16_fast(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    float* __restrict__ out_f32,
    int32_t M_tot, int32_t nh, int32_t num_splits,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    __half* __restrict__ out_f16 = nullptr) {
  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  if (h >= nh || m >= M_tot || num_splits <= 0 || num_splits > 32) return;
  const int lane = static_cast<int>(threadIdx.x);
  const size_t base = (static_cast<size_t>(m) * nh + h) * static_cast<size_t>(num_splits);

  strata_pdl_wait();
  const float ls = (lane < num_splits) ? __ldg(part_l + base + lane) : 0.0f;
  const bool v_ok = (lane < num_splits && ls > 0.0f);
  const float ms = v_ok ? __ldg(part_m + base + lane) : -3.402823466e+38f;
  const bool any_valid = __any_sync(0xFFFFFFFFu, v_ok);

  float m_glob = ms;
  m_glob = fmaxf(m_glob, __shfl_xor_sync(0xFFFFFFFFu, m_glob, 16));
  m_glob = fmaxf(m_glob, __shfl_xor_sync(0xFFFFFFFFu, m_glob, 8));
  m_glob = fmaxf(m_glob, __shfl_xor_sync(0xFFFFFFFFu, m_glob, 4));
  m_glob = fmaxf(m_glob, __shfl_xor_sync(0xFFFFFFFFu, m_glob, 2));
  m_glob = fmaxf(m_glob, __shfl_xor_sync(0xFFFFFFFFu, m_glob, 1));

  float ws = 0.0f;
  float ex_r = 0.0f, tl_r = 0.0f;
  if (v_ok) {
    ws = (ms == m_glob)
        ? 1.0f
        : eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, ms - m_glob, &ex_r, &tl_r);
  }
  const float l_glob = df2_warp_allreduce_sum(v_ok ? (ws * ls) : 0.0f);
  if (is_neutr && __any_sync(0xFFFFFFFFu, (ex_r != 0.0f) | (tl_r != 0.0f))) {
    const float sx = warp_reduce_sum(ex_r);
    const float st = warp_reduce_sum(tl_r);
    if (lane == 0) {
      if (sx != 0.0f && d_ex != nullptr) atomicAdd(d_ex + CH_ATTN_SOFTMAX_GATE, sx);
      if (st != 0.0f && d_tl != nullptr) atomicAdd(d_tl + CH_ATTN_SOFTMAX_GATE, st);
    }
  }
  const float inv_l = (any_valid && l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;

  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (any_valid) {
    const float4* po4 = reinterpret_cast<const float4*>(part_o + base * 128u);
    uint32_t act_mask = __ballot_sync(0xFFFFFFFFu, ws > 0.0f);
    while (act_mask != 0u) {
      const int sp0 = __ffs(act_mask) - 1;
      act_mask &= (act_mask - 1u);
      const float w0 = __shfl_sync(0xFFFFFFFFu, ws, sp0);
      if (act_mask != 0u) {
        const int sp1 = __ffs(act_mask) - 1;
        act_mask &= (act_mask - 1u);
        const float w1 = __shfl_sync(0xFFFFFFFFu, ws, sp1);
        const float4 v0 = __ldg(po4 + sp0 * 32 + lane);
        const float4 v1 = __ldg(po4 + sp1 * 32 + lane);
        acc.x = fmaf(w1, v1.x, fmaf(w0, v0.x, acc.x));
        acc.y = fmaf(w1, v1.y, fmaf(w0, v0.y, acc.y));
        acc.z = fmaf(w1, v1.z, fmaf(w0, v0.z, acc.z));
        acc.w = fmaf(w1, v1.w, fmaf(w0, v0.w, acc.w));
      } else {
        const float4 v0 = __ldg(po4 + sp0 * 32 + lane);
        acc.x = fmaf(w0, v0.x, acc.x);
        acc.y = fmaf(w0, v0.y, acc.y);
        acc.z = fmaf(w0, v0.z, acc.z);
        acc.w = fmaf(w0, v0.w, acc.w);
      }
    }
  }
  const float4 out4 = make_float4(acc.x * inv_l, acc.y * inv_l, acc.z * inv_l, acc.w * inv_l);
  const size_t out_idx4 = (static_cast<size_t>(m) * nh + h) * 32u + lane;
  if (out_f32 != nullptr) {
    reinterpret_cast<float4*>(out_f32)[out_idx4] = out4;
  }
  if (out_f16 != nullptr) {
    const __half2 h01 = __floats2half2_rn(
        fminf(fmaxf(out4.x, -65000.0f), 65000.0f),
        fminf(fmaxf(out4.y, -65000.0f), 65000.0f));
    const __half2 h23 = __floats2half2_rn(
        fminf(fmaxf(out4.z, -65000.0f), 65000.0f),
        fminf(fmaxf(out4.w, -65000.0f), 65000.0f));
    reinterpret_cast<uint2*>(out_f16)[out_idx4] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h01),
        *reinterpret_cast<const uint32_t*>(&h23));
  }
  strata_pdl_launch_dependents();
}

// Single-Pass Register-Cached 2-Stage Top-K (stage1_k <= 16, stage2 top_k <= kDf2MaxTopK=64) over draft logits!
// Uses 8-float (32-byte L2 sector) strided CTA partitioning so BPE-frequent tokens [0..2047] spread evenly across
// all 256 CTAs (exact bijection over [0, vocab), 100% coalesced L2 transactions, zero frequent-token collisions!).
template <int N_SLOTS = 8>
__global__ __launch_bounds__(256)
void k_df2_topk16_stage1(
    const float* __restrict__ logits, int32_t n_pos, int32_t vocab, int32_t stage1_k,
    float* __restrict__ part_vals, int32_t* __restrict__ part_ids) {
  const int p = blockIdx.y;
  const int blk = blockIdx.x;
  if (p >= n_pos) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int grp = tid >> 3, sub = tid & 7;  // 32 groups of 8 contiguous floats (= 32B L2 sector)
  const float* row = logits + static_cast<size_t>(p) * vocab;

  // Monotonic exact bound (equivalent to `if (idx >= vocab) break;`) with zero dynamic array indexing (0 B spill).
  // Stride per r is ((32 << 8) << 3) = 65536; N_SLOTS=4 covers vocab <= 262144, N_SLOTS=8 covers vocab <= 524288.
  const int32_t base_idx = ((blk + (grp << 8)) << 3) + sub;
  const int n_loc = (base_idx < vocab) ? min(N_SLOTS, ((vocab - 1 - base_idx) >> 16) + 1) : 0;
  float lv[N_SLOTS];
  int32_t li[N_SLOTS];
  #pragma unroll
  for (int32_t r = 0; r < N_SLOTS; ++r) {
    if (r < n_loc) {
      const int32_t idx = base_idx + (r << 16);
      lv[r] = __ldg(row + idx);
      li[r] = idx;
    } else {
      lv[r] = -1e30f;
      li[r] = -1;
    }
  }

  __shared__ float sv[16];
  __shared__ int32_t si[16];
  __shared__ float wv[8];
  __shared__ int32_t wi[8];
  __shared__ int32_t s_win_id;

  const int k_emit = (stage1_k > 16) ? 16 : stage1_k;
  for (int k = 0; k < k_emit; ++k) {
    float bv = -1e30f;
    int32_t bi = -1;
    #pragma unroll
    for (int j = 0; j < N_SLOTS; ++j) {
      if (j < n_loc) {
        const float v = lv[j];
        const int32_t id = li[j];
        if (id >= 0 && (v > bv || (v == bv && (bi < 0 || id < bi)))) { bv = v; bi = id; }
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
      const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
      if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) { bv = ov; bi = oi; }
    }
    if (lane == 0) { wv[wid] = bv; wi[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
      float fv = -1e30f; int32_t fi = -1;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (wi[w] >= 0 && (wv[w] > fv || (wv[w] == fv && (fi < 0 || wi[w] < fi)))) { fv = wv[w]; fi = wi[w]; }
      }
      sv[k] = fv;
      si[k] = fi;
      s_win_id = fi;
    }
    __syncthreads();
    if (k + 1 < k_emit) {
      const int32_t win_id = s_win_id;
      if (win_id >= 0 && n_loc > 0) {
        #pragma unroll
        for (int j = 0; j < N_SLOTS; ++j) {
          if (j < n_loc && li[j] == win_id) { lv[j] = -1e30f; li[j] = -1; }
        }
      }
    }
  }
  if (tid < k_emit) {
    const size_t out_off = (static_cast<size_t>(p) * 256 + blk) * k_emit + tid;
    part_vals[out_off] = sv[tid];
    part_ids[out_off]  = si[tid];
  }
}

// Wave 2A + [LANE-C] 2C: Register-Cached Single-Pass Stage-2 Top-K (supports top_k <= kDf2MaxTopK=64
// with ALL 6 critical Qwen3.8/Qwen4 control tokens ALWAYS pinned & deduped for both identity and custom vmap!)
__device__ __forceinline__ bool df2_is_pinned_qwen_ctrl(int32_t tok_id) {
  return (tok_id == 248044 || tok_id == 248046 ||
          tok_id == 248058 || tok_id == 248059 ||
          tok_id == 248068 || tok_id == 248069);
}

__global__ __launch_bounds__(256, 2)
void k_df2_topk16_stage2(
    const float* __restrict__ part_vals, const int32_t* __restrict__ part_ids,
    const int32_t* __restrict__ vocab_map,
    int32_t n_pos, int32_t stage1_k, int32_t top_k,
    float* __restrict__ top_vals, int32_t* __restrict__ top_ids,
    int32_t pin_full_vocab = 0) {
  const int p = blockIdx.x;
  if (p >= n_pos) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int32_t s1_k = (stage1_k > 16) ? 16 : stage1_k;
  const int32_t N = 256 * s1_k;
  const float* pv = part_vals + static_cast<size_t>(p) * N;
  const int32_t* pi = part_ids + static_cast<size_t>(p) * N;

  // [LANE-C] 2C: Always pin ALL 6 critical control/EOS tokens whenever rescoring full Qwen vocab (> 248069),
  // regardless of whether vocab_map is identity (nullptr) or frequency-sorted custom vmap, and for ALL top_k >= 8!
  const bool pin_qwen4_spec = (pin_full_vocab > 248069 && top_k >= 8);
  const int32_t n_pin = pin_qwen4_spec ? 6 : 0;
  const int32_t k_main = top_k - n_pin;

  // Load all N <= 4096 partial candidates ONCE into registers (16 per thread, fully unrolled, 0 dynamic indexing).
  // Exclude pinned control IDs from k_main selection so all `top_k` rescore slots are 100% distinct (0 wasted slots!).
  float lv[16];
  int32_t li[16];
  #pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int i = tid + (j << 8);
    if (i < N) {
      const int32_t raw_id = __ldg(pi + i);
      const int32_t mid = (vocab_map != nullptr && raw_id >= 0) ? __ldg(vocab_map + raw_id) : raw_id;
      if (pin_qwen4_spec && mid >= 0 && df2_is_pinned_qwen_ctrl(mid)) {
        lv[j] = -1e30f;
        li[j] = -1;
      } else {
        lv[j] = __ldg(pv + i);
        li[j] = mid;
      }
    } else {
      lv[j] = -1e30f;
      li[j] = -1;
    }
  }

  __shared__ float wv[8];
  __shared__ int32_t wi[8];
  __shared__ int32_t s_win_id;

  for (int k = 0; k < k_main; ++k) {
    float bv = -1e30f;
    int32_t bi = -1;
    int best_j = -1;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float v = lv[j];
      const int32_t id = li[j];
      if (id >= 0 && (v > bv || (v == bv && (bi < 0 || id < bi)))) { bv = v; bi = id; best_j = j; }
    }
    const int32_t my_bi = bi;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
      const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
      if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) { bv = ov; bi = oi; }
    }
    if (lane == 0) { wv[wid] = bv; wi[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
      float fv = -1e30f; int32_t fi = -1;
      for (int w = 0; w < 8; ++w) {
        if (wi[w] >= 0 && (wv[w] > fv || (wv[w] == fv && (fi < 0 || wi[w] < fi)))) { fv = wv[w]; fi = wi[w]; }
      }
      s_win_id = fi;
      top_vals[static_cast<size_t>(p) * top_k + k] = fv;
      top_ids[static_cast<size_t>(p) * top_k + k]  = (fi >= 0) ? fi : 0;
    }
    __syncthreads();
    if (my_bi >= 0 && my_bi == s_win_id) {
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        if (j == best_j) { lv[j] = -1e30f; li[j] = -1; }
      }
    }
  }
  if (pin_qwen4_spec && tid == 0) {
    // Always pin ALL 6 essential Qwen3.8/Qwen4 control/EOS tokens for exact NVFP4 rescore:
    //   {<|endoftext|>=248044, <|im_end|>=248046, <tool_call>=248058, </tool_call>=248059, <think>=248068, </think>=248069}
    const size_t pin_base = static_cast<size_t>(p) * top_k + static_cast<size_t>(k_main);
    top_vals[pin_base + 0] = -1e30f; top_ids[pin_base + 0] = 248044;
    top_vals[pin_base + 1] = -1e30f; top_ids[pin_base + 1] = 248046;
    top_vals[pin_base + 2] = -1e30f; top_ids[pin_base + 2] = 248058;
    top_vals[pin_base + 3] = -1e30f; top_ids[pin_base + 3] = 248059;
    top_vals[pin_base + 4] = -1e30f; top_ids[pin_base + 4] = 248068;
    top_vals[pin_base + 5] = -1e30f; top_ids[pin_base + 5] = 248069;
  }
}

template <int N_PER_THR>
__global__ __launch_bounds__(256, 2)
void k_df2_topk16_stage2_nb(
    const float* __restrict__ part_vals, const int32_t* __restrict__ part_ids,
    const int32_t* __restrict__ vocab_map,
    int32_t n_pos, int32_t n_blks, int32_t stage1_k, int32_t top_k,
    float* __restrict__ top_vals, int32_t* __restrict__ top_ids,
    int32_t pin_full_vocab = 0) {
  const int p = blockIdx.x;
  if (p >= n_pos) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int32_t s1_k = (stage1_k > 16) ? 16 : stage1_k;
  const int32_t N = n_blks * s1_k;
  const float* pv = part_vals + static_cast<size_t>(p) * N;
  const int32_t* pi = part_ids + static_cast<size_t>(p) * N;

  const bool pin_qwen4_spec = (pin_full_vocab > 248069 && top_k >= 8);
  const int32_t n_pin = pin_qwen4_spec ? 6 : 0;
  const int32_t k_main = top_k - n_pin;

  float lv[N_PER_THR];
  int32_t li[N_PER_THR];
  #pragma unroll
  for (int j = 0; j < N_PER_THR; ++j) {
    const int i = tid + (j << 8);
    if (i < N) {
      const int32_t raw_id = __ldg(pi + i);
      const int32_t mid = (vocab_map != nullptr && raw_id >= 0) ? __ldg(vocab_map + raw_id) : raw_id;
      if (pin_qwen4_spec && mid >= 0 && df2_is_pinned_qwen_ctrl(mid)) {
        lv[j] = -1e30f;
        li[j] = -1;
      } else {
        lv[j] = __ldg(pv + i);
        li[j] = mid;
      }
    } else {
      lv[j] = -1e30f;
      li[j] = -1;
    }
  }

  __shared__ float wv[8];
  __shared__ int32_t wi[8];
  __shared__ int32_t s_win_id;

  for (int k = 0; k < k_main; ++k) {
    float bv = -1e30f;
    int32_t bi = -1;
    int best_j = -1;
    #pragma unroll
    for (int j = 0; j < N_PER_THR; ++j) {
      const float v = lv[j];
      const int32_t id = li[j];
      if (id >= 0 && (v > bv || (v == bv && (bi < 0 || id < bi)))) { bv = v; bi = id; best_j = j; }
    }
    const int32_t my_bi = bi;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
      const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
      if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) { bv = ov; bi = oi; }
    }
    if (lane == 0) { wv[wid] = bv; wi[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
      float fv = -1e30f; int32_t fi = -1;
      for (int w = 0; w < 8; ++w) {
        if (wi[w] >= 0 && (wv[w] > fv || (wv[w] == fv && (fi < 0 || wi[w] < fi)))) { fv = wv[w]; fi = wi[w]; }
      }
      s_win_id = fi;
      top_vals[static_cast<size_t>(p) * top_k + k] = fv;
      top_ids[static_cast<size_t>(p) * top_k + k]  = (fi >= 0) ? fi : 0;
    }
    __syncthreads();
    if (my_bi >= 0 && my_bi == s_win_id) {
      #pragma unroll
      for (int j = 0; j < N_PER_THR; ++j) {
        if (j == best_j) { lv[j] = -1e30f; li[j] = -1; }
      }
    }
  }
  if (pin_qwen4_spec && tid == 0) {
    const size_t pin_base = static_cast<size_t>(p) * top_k + static_cast<size_t>(k_main);
    top_vals[pin_base + 0] = -1e30f; top_ids[pin_base + 0] = 248044;
    top_vals[pin_base + 1] = -1e30f; top_ids[pin_base + 1] = 248046;
    top_vals[pin_base + 2] = -1e30f; top_ids[pin_base + 2] = 248058;
    top_vals[pin_base + 3] = -1e30f; top_ids[pin_base + 3] = 248059;
    top_vals[pin_base + 4] = -1e30f; top_ids[pin_base + 4] = 248068;
    top_vals[pin_base + 5] = -1e30f; top_ids[pin_base + 5] = 248069;
  }
}

#ifndef STRATA_HIP_AMD
// [v15 + v16] Fast 8-warp sorted-16 Stage-2 merge (eliminates 128 CTA barriers at top_k=64!).
// [v16] Extended to support `vocab_map != nullptr` AND `pin_full_vocab > 248069` cleanly!
__global__ __launch_bounds__(256, 2)
void k_df2_topk16_stage2_fast(
    const float* __restrict__ part_vals, const int32_t* __restrict__ part_ids,
    int32_t n_pos, int32_t n_blks, int32_t top_k,
    float* __restrict__ top_vals, int32_t* __restrict__ top_ids,
    const float* __restrict__ part_max_v = nullptr, const int32_t* __restrict__ part_max_i = nullptr,
    const int32_t* __restrict__ vocab_map = nullptr, int32_t pin_full_vocab = 0) {
  const int p = static_cast<int>(blockIdx.x);
  if (p >= n_pos) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  __shared__ float   s_mv[512];
  __shared__ int32_t s_mi[512];
  __shared__ int32_t s_mb64[512];
  const size_t hbase = static_cast<size_t>(p) * static_cast<size_t>(n_blks);
  const size_t pbase = hbase * 16u;
  const size_t obase = static_cast<size_t>(p) * static_cast<size_t>(top_k);
  const float* pmv_row   = (part_max_v != nullptr) ? (part_max_v + hbase) : nullptr;
  const int32_t* pmi_row = (part_max_i != nullptr) ? (part_max_i + hbase) : nullptr;
  strata_pdl_wait();
  df2_stage2_cta_merge<false>(
      part_vals + pbase, part_ids + pbase, n_blks, top_k,
      top_vals + obase, top_ids + obase, s_mv, s_mi, wid, lane,
      pmv_row, pmi_row, s_mb64, vocab_map);
  if (wid == 0 && pin_full_vocab > 248069 && top_k >= 8) {
    __syncwarp();
    if (lane == 0) {
      float*   tv_row = top_vals + obase;
      int32_t* ti_row = top_ids  + obase;
      // Compact non-pinned candidates into [0..k_main-1] (at most 6 pinned tokens exist -> >= k_main survive!)
      // and append the 6 Qwen4 control/EOS tokens at [k_main..top_k-1] for exact NVFP4 rescore.
      const int32_t k_main = top_k - 6;
      int32_t w_pos = 0;
      for (int32_t i = 0; i < top_k && w_pos < k_main; ++i) {
        const int32_t mid = ti_row[i];
        if (!df2_is_pinned_qwen_ctrl(mid)) {
          if (w_pos != i) {
            tv_row[w_pos] = tv_row[i];
            ti_row[w_pos] = mid;
          }
          ++w_pos;
        }
      }
      while (w_pos < k_main) {
        tv_row[w_pos] = -1e30f;
        ti_row[w_pos] = 0;
        ++w_pos;
      }
      tv_row[k_main + 0] = -1e30f; ti_row[k_main + 0] = 248044;
      tv_row[k_main + 1] = -1e30f; ti_row[k_main + 1] = 248046;
      tv_row[k_main + 2] = -1e30f; ti_row[k_main + 2] = 248058;
      tv_row[k_main + 3] = -1e30f; ti_row[k_main + 3] = 248059;
      tv_row[k_main + 4] = -1e30f; ti_row[k_main + 4] = 248068;
      tv_row[k_main + 5] = -1e30f; ti_row[k_main + 5] = 248069;
    }
  }
  __syncthreads();
  strata_pdl_launch_dependents();
}
#endif

static inline void launch_df2_topk16_stage2(
    const float* part_vals, const int32_t* part_ids,
    const int32_t* vocab_map,
    int32_t n_pos, int32_t n_blks, int32_t stage1_k, int32_t top_k,
    float* top_vals, int32_t* top_ids, int32_t pin_full_vocab,
    cudaStream_t stream,
    const float* part_max_v = nullptr, const int32_t* part_max_i = nullptr) {
#ifndef STRATA_HIP_AMD
  if (stage1_k == 16 && top_k >= 1 && top_k <= kDf2MaxTopK) {
    strata_launch_pdl_direct(
        df2_pdl_enabled(), k_df2_topk16_stage2_fast,
        dim3(static_cast<unsigned>(n_pos)), dim3(256), 0, stream,
        part_vals, part_ids, n_pos, n_blks, top_k, top_vals, top_ids,
        part_max_v, part_max_i, vocab_map, pin_full_vocab);
    return;
  }
#endif
  if (n_blks == 256) {
    k_df2_topk16_stage2<<<static_cast<unsigned>(n_pos), 256, 0, stream>>>(
        part_vals, part_ids, vocab_map, n_pos, stage1_k, top_k, top_vals, top_ids, pin_full_vocab);
  } else if (n_blks < 256) {
    k_df2_topk16_stage2_nb<16><<<static_cast<unsigned>(n_pos), 256, 0, stream>>>(
        part_vals, part_ids, vocab_map, n_pos, n_blks, stage1_k, top_k, top_vals, top_ids, pin_full_vocab);
  } else if (n_blks <= 384) {
    k_df2_topk16_stage2_nb<24><<<static_cast<unsigned>(n_pos), 256, 0, stream>>>(
        part_vals, part_ids, vocab_map, n_pos, n_blks, stage1_k, top_k, top_vals, top_ids, pin_full_vocab);
  } else {
    k_df2_topk16_stage2_nb<32><<<static_cast<unsigned>(n_pos), 256, 0, stream>>>(
        part_vals, part_ids, vocab_map, n_pos, n_blks, stage1_k, top_k, top_vals, top_ids, pin_full_vocab);
  }
}

// Wave 2A + [LANE-C] 2C: In-place 64-thread parallel SMEM bitonic sort of exact-NVFP4-rescored W2 shortlist.
// Keeps ALL `rescore_k` sorted candidates in-place (greedy selector reads Top-16 in-distribution;
// sampled mode with Online W2 Z-Calibration reads full Top-64 exact NVFP4 support -> shatters M_12 ceiling!).
__global__ __launch_bounds__(64)
void k_df2_prune_rescored_topk(
    float* __restrict__ top_vals, int32_t* __restrict__ top_ids,
    int32_t n_pos, int32_t rescore_k, int32_t out_k) {
  (void)out_k;
  ::strata::dflash2_core::prune_rescored_topk_impl<kDf2MaxTopK, false>(
      top_vals, top_ids, n_pos, rescore_k);
}

// =============================================================================
// [W6-A] Exact Multi-Format lm_head Warp Dot Product + Dynamic +1,024 Conversation-Row
//        Shortlist Injection (0.0 KL, 0.0 unsafe_excess, 100% CUDA-Graph safe!)
// =============================================================================
// Supports: GGML_NVFP4 (Planar-P6 & raw), GGML_Q8_0, GGML_Q8_P, GGML_F16, GGML_BF16, GGML_F32.
__device__ __forceinline__ float df2_warp_dot_row(
    const uint8_t* __restrict__ w_ptr,
    int32_t qtype, int32_t rb, int32_t V, int32_t K, int32_t row_id,
    const float* __restrict__ x_row,
    uint8_t p6_active, uint8_t p6_bo, float p6_s2, int lane) {
  if (row_id < 0 || row_id >= V || w_ptr == nullptr) return -1e30f;
  float acc = 0.0f;
  if (qtype == GGML_NVFP4) {
    const int q_rb  = K >> 1;
    const int s6_rb = nvfp4_p6_s6_row_bytes(K);
    const uint8_t* rp = p6_active
        ? (w_ptr + static_cast<size_t>(row_id) * q_rb)
        : (w_ptr + static_cast<size_t>(row_id) * rb);
    const uint8_t* sc_ptr = p6_active ? nullptr : (rp + nvfp4_scale_off(K));
    const uint32_t* s32 = p6_active
        ? reinterpret_cast<const uint32_t*>(w_ptr + static_cast<size_t>(V) * q_rb + static_cast<size_t>(row_id) * s6_rb)
        : nullptr;
    const int nb16 = K >> 4;
    for (int b = lane; b < nb16; b += 32) {
      const uint2 q8 = __ldg(reinterpret_cast<const uint2*>(rp + (b << 3)));
      const uint8_t sc_b = p6_active ? nvfp4_p6_get_u8_ldg(s32, b, p6_bo) : __ldg(sc_ptr + b);
      const float bs = fp8_e4m3_to_fp32(sc_b);
      const float4* x4 = reinterpret_cast<const float4*>(x_row + (b << 4));
      const uint32_t lo = q8.x, hi = q8.y;
      float g = 0.0f;
      {
        const float4 a = x4[0];
        g = fmaf(e2m1_nibble_to_fp32(lo & 0xFu),         a.x, g);
        g = fmaf(e2m1_nibble_to_fp32((lo >> 4) & 0xFu),  a.y, g);
        g = fmaf(e2m1_nibble_to_fp32((lo >> 8) & 0xFu),  a.z, g);
        g = fmaf(e2m1_nibble_to_fp32((lo >> 12) & 0xFu), a.w, g);
      }
      {
        const float4 a = x4[1];
        g = fmaf(e2m1_nibble_to_fp32((lo >> 16) & 0xFu), a.x, g);
        g = fmaf(e2m1_nibble_to_fp32((lo >> 20) & 0xFu), a.y, g);
        g = fmaf(e2m1_nibble_to_fp32((lo >> 24) & 0xFu), a.z, g);
        g = fmaf(e2m1_nibble_to_fp32(lo >> 28),          a.w, g);
      }
      {
        const float4 a = x4[2];
        g = fmaf(e2m1_nibble_to_fp32(hi & 0xFu),         a.x, g);
        g = fmaf(e2m1_nibble_to_fp32((hi >> 4) & 0xFu),  a.y, g);
        g = fmaf(e2m1_nibble_to_fp32((hi >> 8) & 0xFu),  a.z, g);
        g = fmaf(e2m1_nibble_to_fp32((hi >> 12) & 0xFu), a.w, g);
      }
      {
        const float4 a = x4[3];
        g = fmaf(e2m1_nibble_to_fp32((hi >> 16) & 0xFu), a.x, g);
        g = fmaf(e2m1_nibble_to_fp32((hi >> 20) & 0xFu), a.y, g);
        g = fmaf(e2m1_nibble_to_fp32((hi >> 24) & 0xFu), a.z, g);
        g = fmaf(e2m1_nibble_to_fp32(hi >> 28),          a.w, g);
      }
      acc = fmaf(g, bs, acc);
    }
    const float s2 = p6_active ? p6_s2 : __ldg(reinterpret_cast<const float*>(rp + nvfp4_s2_off(K)));
    acc = warp_reduce_sum(acc) * s2;
  } else if (qtype == GGML_Q8_0) {
    const uint8_t* rp = w_ptr + static_cast<size_t>(row_id) * rb;
    const int nb32 = K >> 5;
    for (int b = lane; b < nb32; b += 32) {
      const uint8_t* bp = rp + static_cast<size_t>(b) * 34;
      const uint16_t dh = static_cast<uint16_t>(__ldg(bp)) | (static_cast<uint16_t>(__ldg(bp + 1)) << 8);
      const float d = fp16_bits_to_fp32(dh);
      const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
      const float* xb = x_row + (b << 5);
      float g = 0.0f;
      #pragma unroll 8
      for (int j = 0; j < 32; ++j) {
        g = fmaf(static_cast<float>(__ldg(qs + j)), xb[j], g);
      }
      acc = fmaf(g, d, acc);
    }
    acc = warp_reduce_sum(acc);
  } else if (qtype == GGML_Q8_P) {
    const uint8_t* rp = w_ptr + static_cast<size_t>(row_id) * rb;
    const uint8_t* qs = rp;
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(rp + q8p_scale_off(K));
    const int nb32 = K >> 5;
    for (int b = lane; b < nb32; b += 32) {
      const float d = fp16_bits_to_fp32(__ldg(sc + b));
      const uint32_t* q4 = reinterpret_cast<const uint32_t*>(qs + (b << 5));
      const float4* x4 = reinterpret_cast<const float4*>(x_row + (b << 5));
      float g = 0.0f;
      #pragma unroll 8
      for (int j = 0; j < 8; ++j) {
        const uint32_t u = __ldg(q4 + j);
        const float4 xv = x4[j];
        g = fmaf(static_cast<float>(static_cast<int8_t>(u & 0xFFu)),         xv.x, g);
        g = fmaf(static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu)),  xv.y, g);
        g = fmaf(static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)), xv.z, g);
        g = fmaf(static_cast<float>(static_cast<int8_t>(u >> 24)),           xv.w, g);
      }
      acc = fmaf(g, d, acc);
    }
    acc = warp_reduce_sum(acc);
  } else if (qtype == GGML_F16) {
    const uint32_t* hp = reinterpret_cast<const uint32_t*>(w_ptr + static_cast<size_t>(row_id) * rb);
    const int K2 = K >> 1;
    for (int c2 = lane; c2 < K2; c2 += 32) {
      const uint32_t pack = __ldg(hp + c2);
      acc = fmaf(fp16_bits_to_fp32(static_cast<uint16_t>(pack & 0xFFFFu)), x_row[c2 << 1],
                 fmaf(fp16_bits_to_fp32(static_cast<uint16_t>(pack >> 16)), x_row[(c2 << 1) + 1], acc));
    }
    acc = warp_reduce_sum(acc);
  } else if (qtype == GGML_BF16) {
    const uint32_t* bp = reinterpret_cast<const uint32_t*>(w_ptr + static_cast<size_t>(row_id) * rb);
    const int K2 = K >> 1;
    for (int c2 = lane; c2 < K2; c2 += 32) {
      const uint32_t pack = __ldg(bp + c2);
      acc = fmaf(bf16_bits_to_fp32(static_cast<uint16_t>(pack & 0xFFFFu)), x_row[c2 << 1],
                 fmaf(bf16_bits_to_fp32(static_cast<uint16_t>(pack >> 16)), x_row[(c2 << 1) + 1], acc));
    }
    acc = warp_reduce_sum(acc);
  } else if (qtype == GGML_F32) {
    const float4* fp = reinterpret_cast<const float4*>(w_ptr + static_cast<size_t>(row_id) * rb);
    const int K4 = K >> 2;
    for (int c4 = lane; c4 < K4; c4 += 32) {
      const float4 w4 = __ldg(fp + c4);
      const float4 x4 = reinterpret_cast<const float4*>(x_row)[c4];
      acc = fmaf(w4.x, x4.x, fmaf(w4.y, x4.y, fmaf(w4.z, x4.z, fmaf(w4.w, x4.w, acc))));
    }
    acc = warp_reduce_sum(acc);
  } else {
    return -1e30f;
  }
  return isfinite(acc) ? acc : -1e30f;
}

// [W6-A] Exact Top-K rescore for non-NVFP4 lm_head formats (Q8_0, Q8_P, F16, BF16, F32)
// Grid: M_draft, Block: 256 (8 warps); loads x_row once into SMEM!
__global__ __launch_bounds__(256, 2)
void k_df2_rescore_topk_generic(
    const uint8_t* __restrict__ w_ptr, int32_t qtype, int32_t rb,
    const int32_t* __restrict__ top_ids,
    const float*   __restrict__ x_f32,
    float*         __restrict__ out_logits,
    int32_t M, int32_t V, int32_t K, int32_t K_top,
    uint8_t p6_active = 0u, uint8_t p6_bo = 0u, float p6_s2 = 0.0f) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;
  alignas(16) __shared__ float s_x[kDf2DynSmemH];
  const float* xm = x_f32 + static_cast<size_t>(m) * K;
  const float* x_use = xm;
  if (K <= kDf2DynSmemH) {
    for (int c = tid; c < K; c += 256) s_x[c] = __ldg(xm + c);
    __syncthreads();
    x_use = s_x;
  }
  const size_t base = static_cast<size_t>(m) * K_top;
  for (int c = wid; c < K_top; c += 8) {
    const int32_t row_id = top_ids[base + c];
    const float sc = df2_warp_dot_row(w_ptr, qtype, rb, V, K, row_id, x_use, p6_active, p6_bo, p6_s2, lane);
    if (lane == 0) out_logits[base + c] = sc;
  }
}

// [W6-A] Strict total order for exact order-invariant Top-K merging (no device lambda needed!)
__device__ __forceinline__ bool df2_dyn_cand_better(float va, int32_t ia, float vb, int32_t ib) {
  return ::strata::dflash2_core::cand_better(va, ia, vb, ib);
}

// [W6-A] Score up to 1,024 per-slot dynamic out-of-shortlist conversation rows directly against
// exact resident lm_head and merge into Top-stage2_k BEFORE k_df2_prune_rescored_topk!
// Grid: M_draft, Block: 256 (8 warps); 1-cycle fast exit when n_dyn <= 0!
__global__ __launch_bounds__(256)
void k_df2_score_dyn_ctx_rows(
    const uint8_t* __restrict__ w_ptr, int32_t qtype, int32_t rb,
    int32_t V, int32_t K,
    uint8_t p6_active, uint8_t p6_bo, float p6_s2,
    const float*   __restrict__ x_f32,          // [M_draft, K]
    const int32_t* __restrict__ d_b_slot_ids,   // [B] or nullptr (single-seq -> fixed_slot_id)
    int32_t                     fixed_slot_id,
    int32_t                     dyn_slot_cap,
    const int32_t* __restrict__ d_dyn_ctx_ids,  // [dyn_slot_cap, kDf2DynCtxMax]
    const int32_t* __restrict__ d_dyn_ctx_cnt,  // [dyn_slot_cap]
    int32_t                     draft_k,
    int32_t                     M_draft,
    int32_t                     stage2_k,
    float*         __restrict__ top_vals,       // [M_draft, stage2_k]
    int32_t*       __restrict__ top_ids)        // [M_draft, stage2_k]
{
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M_draft || w_ptr == nullptr || d_dyn_ctx_ids == nullptr || d_dyn_ctx_cnt == nullptr) return;
  const int32_t b = (d_b_slot_ids != nullptr && draft_k > 0) ? (m / draft_k) : 0;
  const int32_t sid = (d_b_slot_ids != nullptr) ? d_b_slot_ids[b] : fixed_slot_id;
  if (sid < 0 || sid >= dyn_slot_cap) return;
  const int32_t n_dyn_raw = d_dyn_ctx_cnt[sid];
  const int32_t n_dyn = (n_dyn_raw > kDf2DynCtxMax) ? kDf2DynCtxMax : n_dyn_raw;
  if (n_dyn <= 0) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;
  const int k_top = (stage2_k > kDf2MaxTopK) ? kDf2MaxTopK : stage2_k;
  if (k_top <= 0) return;

  alignas(16) __shared__ float    s_x[kDf2DynSmemH];
  __shared__ float    s_dyn_v[kDf2DynCtxMax];
  __shared__ int32_t  s_dyn_i[kDf2DynCtxMax];
  __shared__ uint16_t s_pass_idx[kDf2DynCtxMax];
  __shared__ float    s_top_v[kDf2MaxTopK];
  __shared__ int32_t  s_top_i[kDf2MaxTopK];
  __shared__ float    s_min_v;
  __shared__ int32_t  s_min_i;
  __shared__ int32_t  s_min_idx;
  __shared__ int32_t  s_n_pass;

  const float* xm = x_f32 + static_cast<size_t>(m) * K;
  const float* x_use = xm;
  if (K <= kDf2DynSmemH) {
    for (int c = tid; c < K; c += 256) s_x[c] = __ldg(xm + c);
    x_use = s_x;
  }
  const size_t top_base = static_cast<size_t>(m) * stage2_k;
  if (tid < k_top) {
    const float tv = top_vals[top_base + tid];
    const int32_t ti = top_ids[top_base + tid];
    s_top_v[tid] = isfinite(tv) ? tv : -1e30f;
    s_top_i[tid] = (ti >= 0 && ti < V) ? ti : -1;
  } else if (tid < kDf2MaxTopK) {
    s_top_v[tid] = -1e30f;
    s_top_i[tid] = -1;
  }
  if (tid == 0) s_n_pass = 0;
  __syncthreads();

  // Dedup existing Top-K entries in parallel so worst-slot replacement never leaves duplicates
  if (tid < k_top) {
    const int32_t my_id = s_top_i[tid];
    if (my_id >= 0) {
      for (int prev = 0; prev < tid; ++prev) {
        if (s_top_i[prev] == my_id) {
          s_top_v[tid] = -1e30f;
          s_top_i[tid] = -1;
          break;
        }
      }
    }
  }
  __syncthreads();

  // Find initial unique worst entry in s_top[0..k_top-1] (strict total order: valid beats invalid; higher score or smaller ID wins)
  if (tid == 0) {
    int32_t w_idx = 0;
    float   w_v   = s_top_v[0];
    int32_t w_i   = s_top_i[0];
    for (int j = 1; j < k_top; ++j) {
      if (df2_dyn_cand_better(w_v, w_i, s_top_v[j], s_top_i[j])) {
        w_idx = j;
        w_v   = s_top_v[j];
        w_i   = s_top_i[j];
      }
    }
    s_min_idx = w_idx;
    s_min_v   = w_v;
    s_min_i   = w_i;
  }
  __syncwarp();  // [W6-A] Reconverge warp 0 before warp_reduce_sum in Phase 1 (warps 1..7 proceed immediately)

  // Phase 1: 8 warps score all n_dyn dynamic rows asynchronously (ZERO inner barriers!)
  const int32_t* dyn_ids = d_dyn_ctx_ids + static_cast<size_t>(sid) * kDf2DynCtxMax;
  for (int i = wid; i < n_dyn; i += 8) {
    const int32_t row_id = __ldg(dyn_ids + i);
    const float sc = (row_id >= 0 && row_id < V)
        ? df2_warp_dot_row(w_ptr, qtype, rb, V, K, row_id, x_use, p6_active, p6_bo, p6_s2, lane)
        : -1e30f;
    if (lane == 0) {
      s_dyn_v[i] = sc;
      s_dyn_i[i] = (row_id >= 0 && row_id < V) ? row_id : -1;
    }
  }
  __syncthreads();

  // Phase 2: Parallel threshold filter against initial 64th-best score (rejects ~99% of dyn rows!)
  const float   init_min_v = s_min_v;
  const int32_t init_min_i = s_min_i;
  for (int i = tid; i < n_dyn; i += 256) {
    const int32_t ci = s_dyn_i[i];
    const float   cv = s_dyn_v[i];
    if (ci >= 0 && df2_dyn_cand_better(cv, ci, init_min_v, init_min_i)) {
      bool dup = false;
      for (int j = 0; j < k_top; ++j) {
        if (s_top_i[j] == ci) { dup = true; break; }
      }
      if (!dup) {
        const int pos = atomicAdd(&s_n_pass, 1);
        if (pos < kDf2DynCtxMax) s_pass_idx[pos] = static_cast<uint16_t>(i);
      }
    }
  }
  __syncthreads();

  const int32_t n_pass = (s_n_pass > kDf2DynCtxMax) ? kDf2DynCtxMax : s_n_pass;
  if (n_pass <= 0) return;

  // Phase 3: Exact order-invariant Top-K merge of passing candidates into s_top[0..k_top-1]
  if (tid == 0) {
    int32_t w_idx = s_min_idx;
    float   w_v   = s_min_v;
    int32_t w_i   = s_min_i;
    for (int p = 0; p < n_pass; ++p) {
      const int idx = static_cast<int>(s_pass_idx[p]);
      const int32_t ci = s_dyn_i[idx];
      const float   cv = s_dyn_v[idx];
      if (!df2_dyn_cand_better(cv, ci, w_v, w_i)) continue;
      bool dup = false;
      for (int j = 0; j < k_top; ++j) {
        if (s_top_i[j] == ci) { dup = true; break; }
      }
      if (dup) continue;
      s_top_v[w_idx] = cv;
      s_top_i[w_idx] = ci;
      // Re-find unique worst entry
      w_idx = 0; w_v = s_top_v[0]; w_i = s_top_i[0];
      for (int j = 1; j < k_top; ++j) {
        if (df2_dyn_cand_better(w_v, w_i, s_top_v[j], s_top_i[j])) {
          w_idx = j; w_v = s_top_v[j]; w_i = s_top_i[j];
        }
      }
    }
  }
  __syncthreads();

  // [v16] Phase 4: Exact in-place SMEM bitonic sort descending over s_top[0..kDf2MaxTopK-1]
  // ONLY when n_pass > 0 -> preserves exact descending order for both greedy [0..15] and sampled [0..63]
  // with ZERO extra kernel launch on Planar-P6 shortlist!
  static_assert(kDf2MaxTopK >= 2 && (kDf2MaxTopK & (kDf2MaxTopK - 1)) == 0,
                "kDf2MaxTopK must be a power of two");
  for (int k_bit = 2; k_bit <= kDf2MaxTopK; k_bit <<= 1) {
    for (int j_bit = k_bit >> 1; j_bit > 0; j_bit >>= 1) {
      if (tid < kDf2MaxTopK) {
        const int ixj = tid ^ j_bit;
        if (ixj > tid) {
          const float   sa = s_top_v[tid], sb = s_top_v[ixj];
          const int32_t ia = s_top_i[tid], ib = s_top_i[ixj];
          const bool asc_dir = ((tid & k_bit) == 0);
          const bool swap_ab = asc_dir
              ? df2_dyn_cand_better(sb, ib, sa, ia)
              : df2_dyn_cand_better(sa, ia, sb, ib);
          if (swap_ab) {
            s_top_v[tid] = sb; s_top_i[tid] = ib;
            s_top_v[ixj] = sa; s_top_i[ixj] = ia;
          }
        }
      }
      __syncthreads();
    }
  }

  if (tid < k_top) {
    top_vals[top_base + tid] = s_top_v[tid];
    top_ids[top_base + tid]  = (s_top_i[tid] >= 0) ? s_top_i[tid] : 0;
  }
}

// [W6-A] 1-warp on-device single-token dynamic context insert (used in k_sdl_seed / k_bsdl_seed!)
// ALL 32 lanes of the warp must call this uniformly.
__device__ __forceinline__ void df2_dyn_ctx_insert_warp(
    int32_t* __restrict__ slot_ids_buf,   // [kDf2DynCtxMax]
    int32_t* __restrict__ slot_cnt,       // [1]
    int32_t* __restrict__ slot_cursor,    // [1]
    const uint8_t* __restrict__ w2_in_shortlist,
    int32_t vocab_size,
    int32_t tok,
    int32_t cap_limit = kDf2DynCtxMax) {
  if (tok < 0 || tok >= vocab_size || w2_in_shortlist == nullptr ||
      slot_ids_buf == nullptr || slot_cnt == nullptr || slot_cursor == nullptr) return;
  if (__ldg(w2_in_shortlist + tok) != 0u) return;
  const int lane = threadIdx.x & 31;
  int32_t cnt = *slot_cnt;
  if (cnt < 0) cnt = 0;
  if (cnt > kDf2DynCtxMax) cnt = kDf2DynCtxMax;
  int32_t eff_cap = (cap_limit > 0 && cap_limit <= kDf2DynCtxMax) ? cap_limit : kDf2DynCtxMax;
  if (cnt > eff_cap) eff_cap = kDf2DynCtxMax;
  int found = 0;
  for (int i = lane; i < cnt; i += 32) {
    if (slot_ids_buf[i] == tok) { found = 1; break; }
  }
  if (__any_sync(0xFFFFFFFFu, found)) return;
  if (lane == 0) {
    if (cnt < eff_cap) {
      slot_ids_buf[cnt] = tok;
      *slot_cnt = cnt + 1;
    } else {
      int32_t pos = *slot_cursor;
      if (pos < 0 || pos >= eff_cap) pos = 0;
      slot_ids_buf[pos] = tok;
      *slot_cursor = (pos + 1 < eff_cap) ? (pos + 1) : 0;
    }
  }
  __syncwarp();
}

// [W6-A] 1-block-per-slot on-device dynamic context token append kernel (256 threads, ZERO host sync!)
// Used inside CUDA-graph SpecDevLoop / BatchSpecDevLoop AND in batched/chunked prefill/decode.
__global__ __launch_bounds__(256)
void k_df2_dyn_ctx_append_toks(
    const int32_t* __restrict__ d_toks,           // [B, tok_stride]
    int32_t                     tok_stride,
    const int32_t* __restrict__ d_n_toks,         // [B] or nullptr -> use n_toks_imm
    int32_t                     n_toks_imm,
    const int32_t* __restrict__ d_gen_cnt,        // [B] optional: if non-null, read [gen_cnt[b]-n_toks .. gen_cnt[b])
    const int32_t* __restrict__ d_slot_ids,       // [B] or nullptr -> use fixed_slot_id
    int32_t                     fixed_slot_id,
    int32_t                     B,
    int32_t                     dyn_slot_cap,
    const uint8_t* __restrict__ w2_in_shortlist,
    int32_t                     vocab_size,
    int32_t                     cap_limit,
    int32_t*       __restrict__ d_dyn_ctx_ids,    // [dyn_slot_cap, kDf2DynCtxMax]
    int32_t*       __restrict__ d_dyn_ctx_cnt,    // [dyn_slot_cap]
    int32_t*       __restrict__ d_dyn_ctx_cursor) // [dyn_slot_cap]
{
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= B || w2_in_shortlist == nullptr || d_toks == nullptr ||
      d_dyn_ctx_ids == nullptr || d_dyn_ctx_cnt == nullptr || d_dyn_ctx_cursor == nullptr) return;
  const int32_t sid = (d_slot_ids != nullptr) ? d_slot_ids[b] : fixed_slot_id;
  if (sid < 0 || sid >= dyn_slot_cap) return;
  const int32_t n_new = (d_n_toks != nullptr) ? d_n_toks[b] : n_toks_imm;
  if (n_new <= 0) return;

  int32_t start_off = 0;
  if (d_gen_cnt != nullptr) {
    const int32_t gcnt = d_gen_cnt[b];
    start_off = gcnt - n_new;
    if (start_off < 0) start_off = 0;
  }
  const int32_t* row_toks = d_toks + static_cast<size_t>(b) * tok_stride + start_off;
  int32_t* slot_ids_buf = d_dyn_ctx_ids + static_cast<size_t>(sid) * kDf2DynCtxMax;
  const int tid = threadIdx.x;

  __shared__ int32_t s_found;
  __shared__ int32_t s_cnt;
  __shared__ int32_t s_cur;
  if (tid == 0) {
    int32_t c = d_dyn_ctx_cnt[sid];
    if (c < 0) c = 0;
    if (c > kDf2DynCtxMax) c = kDf2DynCtxMax;
    int32_t cur = d_dyn_ctx_cursor[sid];
    if (cur < 0 || cur >= kDf2DynCtxMax) cur = 0;
    s_cnt = c;
    s_cur = cur;
  }
  __syncthreads();

  int32_t eff_cap = (cap_limit > 0 && cap_limit <= kDf2DynCtxMax) ? cap_limit : kDf2DynCtxMax;
  if (s_cnt > eff_cap) eff_cap = kDf2DynCtxMax;

  for (int32_t j = 0; j < n_new; ++j) {
    const int32_t tok = row_toks[j];
    if (tok < 0 || tok >= vocab_size) continue;
    if (__ldg(w2_in_shortlist + tok) != 0u) continue;
    if (tid == 0) s_found = 0;
    __syncthreads();
    const int32_t cnt = s_cnt;
    for (int32_t i = tid; i < cnt; i += 256) {
      if (slot_ids_buf[i] == tok) s_found = 1;
    }
    __syncthreads();
    if (s_found == 0 && tid == 0) {
      if (cnt < eff_cap) {
        slot_ids_buf[cnt] = tok;
        s_cnt = cnt + 1;
      } else {
        int32_t pos = s_cur;
        if (pos < 0 || pos >= eff_cap) pos = 0;
        slot_ids_buf[pos] = tok;
        s_cur = (pos + 1 < eff_cap) ? (pos + 1) : 0;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    d_dyn_ctx_cnt[sid] = s_cnt;
    d_dyn_ctx_cursor[sid] = s_cur;
  }
}

// [LANE-C] 2F: Pack predicted Layer-0 top-8 expert IDs per token into a 64-bit CoactTree signature
// (1ULL << (e & 63)) so sibling overlap costs 1 single `__popcll` cycle (<0.05 us)!
__global__ __launch_bounds__(256)
void k_df2_pack_l0_router_sig64(
    const float* __restrict__ router_logits,  // [M_chunk, n_experts]
    int32_t M_chunk, int32_t n_experts, int32_t top_k_exp,
    uint64_t* __restrict__ dst_sig) {         // [M_chunk]
  const int m = blockIdx.x;
  if (m >= M_chunk) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;
  const float* row = router_logits + static_cast<size_t>(m) * n_experts;

  float lv[2] = {-1e30f, -1e30f};
  int32_t li[2] = {-1, -1};
  if (tid < n_experts) { lv[0] = __ldg(row + tid); li[0] = tid; }
  if (tid + 256 < n_experts) { lv[1] = __ldg(row + tid + 256); li[1] = tid + 256; }

  __shared__ float wv[8];
  __shared__ int32_t wi[8];
  __shared__ int32_t s_win;
  uint64_t sig = 0ULL;
  const int k_e = (top_k_exp > 8) ? 8 : ((top_k_exp < 1) ? 1 : top_k_exp);
  for (int k = 0; k < k_e; ++k) {
    float bv = lv[0];
    int32_t bi = li[0];
    int bj = 0;
    if (li[1] >= 0 && (lv[1] > bv || (lv[1] == bv && (bi < 0 || li[1] < bi)))) {
      bv = lv[1]; bi = li[1]; bj = 1;
    }
    const int32_t my_bi = bi;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
      const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
      if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) { bv = ov; bi = oi; }
    }
    if (lane == 0) { wv[wid] = bv; wi[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
      float fv = -1e30f; int32_t fi = -1;
      for (int w = 0; w < 8; ++w) {
        if (wi[w] >= 0 && (wv[w] > fv || (wv[w] == fv && (fi < 0 || wi[w] < fi)))) { fv = wv[w]; fi = wi[w]; }
      }
      s_win = fi;
      if (fi >= 0) sig |= (1ULL << (fi & 63));
    }
    __syncthreads();
    if (my_bi >= 0 && my_bi == s_win) { lv[bj] = -1e30f; li[bj] = -1; }
  }
  if (tid == 0) dst_sig[m] = sig;
}

// [LANE-C] 2F: Simple token-ID range generator + unit RMSNorm for on-load Layer-0 router sig build
__global__ __launch_bounds__(256)
void k_df2_fill_tok_range(int32_t* __restrict__ dst, int32_t v0, int32_t cnt) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < cnt) dst[i] = v0 + i;
}

__global__ __launch_bounds__(256)
void k_df2_unit_rmsnorm_inplace(float* __restrict__ x, int32_t M, int32_t H, float eps) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;
  float* row = x + static_cast<size_t>(m) * H;
  float sq = 0.0f;
  for (int i = tid; i < H; i += 256) { const float v = row[i]; sq += v * v; }
  sq = warp_reduce_sum(sq);
  __shared__ float s_red[8];
  __shared__ float s_inv;
  if (lane == 0) s_red[wid] = sq;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < 8) ? s_red[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
    if (lane == 0) s_inv = rsqrtf(tot / static_cast<float>(H) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
  for (int i = tid; i < H; i += 256) row[i] *= inv;
}

// =============================================================================
// [LANE-C] 2E + [M9-A3]: Lossless Multi-Stage Early Pruning Probes (SL12 @ Layer 12 + SL20 @ Layer 20, <2 MB FP16, <5 us!)
// =============================================================================
// Binary format "SL12" / "SL20" (32-byte header + contiguous FP16 weights + FP32 b_out):
//   W_h [rank, H] FP16 | W_e [rank, H] FP16 | b_h [rank] FP16 | b_e [rank] FP16 | w_out [rank] FP16 | b_out FP32
// Runs right after Layer 11 (SL12, saving L12..L39 = 70% of remaining layers!) and/or Layer 19 (SL20, L20..L39):
//   scores p_rej(j) = sigmoid(w_out . (SiLU(W_h h_norm[j-1] + b_h) * SiLU(W_e e_norm[j] + b_e)) + b_out)
//   for each draft position j = 1..M-1. At first j* with p_rej(j*) > tau, compacts
//   M_eff = j* + 1 for remaining layers. If j* unexpectedly accepts at L39, row j* already produced the
//   exact bonus token y_{j*+1} -> 100% mathematically 0.0 KL lossless for ANY probe weights!
static constexpr uint32_t kL12ProbeMagic   = 0x32314C53u;  // "SL12" (Stage-1 Layer-12 compaction probe)
static constexpr uint32_t kL20ProbeMagic   = 0x30324C53u;  // "SL20" (Stage-2 Layer-20 compaction probe)
static constexpr int32_t  kL20ProbeMaxRank = 128;

struct L20ProbeHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t hidden;
  uint32_t rank;
  float    tau;
  uint32_t flags;
  uint32_t reserved0;
  uint32_t reserved1;
};

// Score draft positions j = 1..M-1 in parallel (Grid: M-1, Block: 256 = 8 warps, <5 us, 0.0 unsafe_excess!)
__global__ __launch_bounds__(256)
void k_l20_score_drafts_fp16(
    const float*         __restrict__ res_hc_f32,   // [M, hc, H]
    const __nv_bfloat16* __restrict__ res_hc_bf16,  // optional
    const float*         __restrict__ emb_f32,      // [M, H] (d_emb untouched since L0!)
    const __half*        __restrict__ W_h,          // [rank, H] FP16
    const __half*        __restrict__ W_e,          // [rank, H] FP16
    const __half*        __restrict__ b_h,          // [rank] FP16
    const __half*        __restrict__ b_e,          // [rank] FP16
    const __half*        __restrict__ w_out,        // [rank] FP16
    float                             b_out,
    int32_t M, int32_t H, int32_t hc, int32_t rank,
    float*               __restrict__ out_p_rej,    // [M] (out_p_rej[j] for j = 1..M-1)
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    const int32_t*       __restrict__ d_skip_tree = nullptr,
    const int32_t*       __restrict__ d_skip_ext  = nullptr) {
  const int j = static_cast<int>(blockIdx.x) + 1;  // draft position j in 1..M-1
  if (j >= M) return;
  // [W8-B] + [M9-A3] 1-cycle zero-DRAM fast exit on tree rounds or suffix-extended rounds (clears stale out_p_rej[j])!
  if ((d_skip_tree != nullptr && *d_skip_tree != 0) ||
      (d_skip_ext  != nullptr && *d_skip_ext  != 0)) {
    if (threadIdx.x == 0) out_p_rej[j] = 0.0f;
    return;
  }
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;

  __shared__ float s_h[2560];
  __shared__ float s_e[2560];
  __shared__ float s_red_h[8];
  __shared__ float s_red_e[8];
  __shared__ float s_inv_h;
  __shared__ float s_inv_e;
  __shared__ float s_out_w[8];

  const float inv_hc = 1.0f / static_cast<float>(hc);
  const size_t h_base = static_cast<size_t>(j - 1) * static_cast<size_t>(hc) * H;
  const size_t e_base = static_cast<size_t>(j) * H;

  float sq_h = 0.0f, sq_e = 0.0f;
  for (int c = tid; c < H; c += 256) {
    float hv = 0.0f;
    if (res_hc_bf16 != nullptr) {
      #pragma unroll 4
      for (int s = 0; s < hc; ++s) hv += __bfloat162float(__ldg(res_hc_bf16 + h_base + static_cast<size_t>(s) * H + c));
    } else {
      #pragma unroll 4
      for (int s = 0; s < hc; ++s) hv += __ldg(res_hc_f32 + h_base + static_cast<size_t>(s) * H + c);
    }
    hv *= inv_hc;
    const float ev = __ldg(emb_f32 + e_base + c);
    s_h[c] = hv;
    s_e[c] = ev;
    sq_h += hv * hv;
    sq_e += ev * ev;
  }
  sq_h = warp_reduce_sum(sq_h);
  sq_e = warp_reduce_sum(sq_e);
  if (lane == 0) { s_red_h[wid] = sq_h; s_red_e[wid] = sq_e; }
  __syncthreads();

  float ex = 0.0f, tl = 0.0f;
  if (wid == 0) {
    float th = (lane < 8) ? s_red_h[lane] : 0.0f;
    float te = (lane < 8) ? s_red_e[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      th += __shfl_xor_sync(0xFFFFFFFFu, th, off);
      te += __shfl_xor_sync(0xFFFFFFFFu, te, off);
    }
    if (lane == 0) {
      s_inv_h = df2_eval_rsqrt_folded(is_neutr, tbl, th / static_cast<float>(H) + 1e-6f, &ex, &tl);
      s_inv_e = df2_eval_rsqrt_folded(is_neutr, tbl, te / static_cast<float>(H) + 1e-6f, &ex, &tl);
    }
  }
  __syncthreads();
  const float ih = s_inv_h, ie = s_inv_e;
  for (int c = tid; c < H; c += 256) {
    s_h[c] *= ih;
    s_e[c] *= ie;
  }
  __syncthreads();

  // 8 warps compute rank <= 128 bilinear hidden units in parallel (vectorized half2 loads, 0 spills!)
  const int H2 = H >> 1;
  float warp_logit = 0.0f;
  for (int r = wid; r < rank; r += 8) {
    const __half2* wh2 = reinterpret_cast<const __half2*>(W_h + static_cast<size_t>(r) * H);
    const __half2* we2 = reinterpret_cast<const __half2*>(W_e + static_cast<size_t>(r) * H);
    float ah = 0.0f, ae = 0.0f;
    for (int c2 = lane; c2 < H2; c2 += 32) {
      const float2 whf = __half22float2(__ldg(wh2 + c2));
      const float2 wef = __half22float2(__ldg(we2 + c2));
      const int c0 = c2 << 1;
      ah = fmaf(whf.x, s_h[c0], fmaf(whf.y, s_h[c0 + 1], ah));
      ae = fmaf(wef.x, s_e[c0], fmaf(wef.y, s_e[c0 + 1], ae));
    }
    ah = warp_reduce_sum(ah);
    ae = warp_reduce_sum(ae);
    if (lane == 0) {
      const float ur = ah + __half2float(__ldg(b_h + r));
      const float vr = ae + __half2float(__ldg(b_e + r));
      const float zr = eval_silu(is_neutr, tbl, ur, &ex, &tl) * eval_silu(is_neutr, tbl, vr, &ex, &tl);
      warp_logit = fmaf(__half2float(__ldg(w_out + r)), zr, warp_logit);
    }
  }
  if (lane == 0) s_out_w[wid] = warp_logit;
  __syncthreads();
  if (tid == 0) {
    float tot_l = b_out;
    for (int w = 0; w < 8; ++w) tot_l += s_out_w[w];
    out_p_rej[j] = eval_sigmoid(is_neutr, tbl, tot_l, &ex, &tl);
    if (j == 1) out_p_rej[0] = 0.0f;
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_RMS_HC);
}

// Decide compacted M_eff = j* + 1 at first j* in [1 .. k_eff - 1] with p_rej[j*] > tau.
__global__ __launch_bounds__(32)
void k_l20_decide_m_eff(
    const float* __restrict__ p_rej,
    int32_t M_full, int32_t k_eff, float tau,
    int32_t* __restrict__ out_m_eff,
    int32_t* __restrict__ ver_row_draft_tok = nullptr,
    int64_t* __restrict__ stat_total = nullptr,
    int64_t* __restrict__ stat_compacted = nullptr,
    int64_t* __restrict__ stat_rows_saved = nullptr) {
  if (threadIdx.x != 0) return;
  int32_t m_eff = M_full;
  const int32_t lim = (k_eff > 0 && k_eff < M_full) ? k_eff : (M_full - 1);
  for (int32_t j = 1; j < lim; ++j) {
    if (p_rej[j] > tau) {
      m_eff = j + 1;  // keep rows 0..j (if j unexpectedly accepts at L39, row j gives exact bonus token!)
      break;
    }
  }
  *out_m_eff = m_eff;
  if (m_eff < M_full && ver_row_draft_tok != nullptr) {
    // Treat compacted tail row (m_eff - 1) as the final bonus row (100% lossless!)
    ver_row_draft_tok[m_eff - 1] = -1;
  }
  if (stat_total) *stat_total += 1;
  if (m_eff < M_full) {
    if (stat_compacted) *stat_compacted += 1;
    if (stat_rows_saved) *stat_rows_saved += (M_full - m_eff);
  }
}

// Pack Layer-19 collapsed residual h_20[0..M-2] and draft embeddings d_emb[1..M-1] -> FP16 for trace extraction!
__global__ __launch_bounds__(256)
void k_l20_pack_trace_fp16(
    const float*         __restrict__ res_hc_f32,
    const __nv_bfloat16* __restrict__ res_hc_bf16,
    const float*         __restrict__ emb_f32,
    uint16_t*            __restrict__ out_h20_fp16,
    uint16_t*            __restrict__ out_emb_fp16,
    int32_t n_draft, int32_t H, int32_t hc) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int d = blockIdx.y;  // 0..n_draft-1 corresponds to j = d + 1
  if (c >= H || d >= n_draft) return;
  const size_t h_base = static_cast<size_t>(d) * static_cast<size_t>(hc) * H;
  float hv = 0.0f;
  if (res_hc_bf16 != nullptr) {
    #pragma unroll 4
    for (int s = 0; s < hc; ++s) hv += __bfloat162float(__ldg(res_hc_bf16 + h_base + static_cast<size_t>(s) * H + c));
  } else {
    #pragma unroll 4
    for (int s = 0; s < hc; ++s) hv += __ldg(res_hc_f32 + h_base + static_cast<size_t>(s) * H + c);
  }
  hv *= (1.0f / static_cast<float>(hc));
  const float ev = __ldg(emb_f32 + static_cast<size_t>(d + 1) * H + c);
  const __half hh = __float2half_rn(fminf(fmaxf(hv, -65000.0f), 65000.0f));
  const __half eh = __float2half_rn(fminf(fmaxf(ev, -65000.0f), 65000.0f));
  out_h20_fp16[static_cast<size_t>(d) * H + c] = *reinterpret_cast<const uint16_t*>(&hh);
  out_emb_fp16[static_cast<size_t>(d) * H + c] = *reinterpret_cast<const uint16_t*>(&eh);
}

struct L20CompactProbe {
  bool    loaded    = false;
  bool    enabled   = false;
  int32_t layer_idx = 20;      // [M9-A3] 12 for SL12 (after L11), 20 for SL20 (after L19)
  int32_t hidden    = 0;
  int32_t rank      = 0;
  float   tau       = 0.92f;
  float   b_out     = 0.0f;
  __half* d_wh    = nullptr;   // [rank, H]
  __half* d_we    = nullptr;   // [rank, H]
  __half* d_bh    = nullptr;   // [rank]
  __half* d_be    = nullptr;   // [rank]
  __half* d_wout  = nullptr;   // [rank]
  float*  d_p_rej = nullptr;   // [16]
  int32_t* d_m_eff = nullptr;  // [1]
  int32_t* h_m_eff = nullptr;  // pinned [1]
  int64_t* d_stat_total = nullptr;
  int64_t* d_stat_compacted = nullptr;
  int64_t* d_stat_rows_saved = nullptr;
  size_t   vram_bytes = 0;

  void cleanup() {
    auto df = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    df(d_wh); df(d_we); df(d_bh); df(d_be); df(d_wout);
    df(d_p_rej); df(d_m_eff);
    df(d_stat_total); df(d_stat_compacted); df(d_stat_rows_saved);
    if (h_m_eff) { cudaFreeHost(h_m_eff); h_m_eff = nullptr; }
    loaded = false;
    enabled = false;
    hidden = 0;
    rank = 0;
    vram_bytes = 0;
  }

  bool load_from_file(const char* path, int32_t expected_hidden,
                      float tau_override = -1.0f, int32_t expected_layer = 20) {
    cleanup();
    if (!path || !path[0]) return false;
    const char* tag = (expected_layer == 12) ? "L12-PROBE" : "L20-PROBE";
    FILE* fp = fopen(path, "rb");
    if (!fp) {
      fprintf(stderr, "[%s] Failed to open %s\n", tag, path);
      return false;
    }
    L20ProbeHeader hdr{};
    const bool magic_ok = (fread(&hdr, sizeof(hdr), 1, fp) == 1) && (
        (expected_layer == 12 && (hdr.magic == kL12ProbeMagic || (hdr.magic == kL20ProbeMagic && hdr.reserved0 == 12u))) ||
        (expected_layer == 20 && hdr.magic == kL20ProbeMagic) ||
        (expected_layer <= 0  && (hdr.magic == kL12ProbeMagic || hdr.magic == kL20ProbeMagic)));
    if (!magic_ok || hdr.version != 1u ||
        static_cast<int32_t>(hdr.hidden) != expected_hidden || expected_hidden <= 0 || expected_hidden > 2560 ||
        hdr.rank == 0u || hdr.rank > static_cast<uint32_t>(kL20ProbeMaxRank)) {
      fprintf(stderr, "[%s] Invalid header in %s (magic=0x%08x ver=%u H=%u expH=%d rank=%u expL=%d)\n",
              tag, path, hdr.magic, hdr.version, hdr.hidden, expected_hidden, hdr.rank, expected_layer);
      fclose(fp);
      return false;
    }
    const int32_t resolved_layer = (expected_layer > 0)
                                       ? expected_layer
                                       : ((hdr.magic == kL12ProbeMagic) ? 12 : ((hdr.reserved0 > 0u) ? static_cast<int32_t>(hdr.reserved0) : 20));
    const size_t H = static_cast<size_t>(hdr.hidden);
    const size_t R = static_cast<size_t>(hdr.rank);
    const size_t w_sz = R * H * sizeof(__half);
    const size_t v_sz = R * sizeof(__half);
    std::vector<uint8_t> h_wh(w_sz), h_we(w_sz), h_bh(v_sz), h_be(v_sz), h_wo(v_sz);
    float h_bo = 0.0f;
    if (fread(h_wh.data(), 1, w_sz, fp) != w_sz ||
        fread(h_we.data(), 1, w_sz, fp) != w_sz ||
        fread(h_bh.data(), 1, v_sz, fp) != v_sz ||
        fread(h_be.data(), 1, v_sz, fp) != v_sz ||
        fread(h_wo.data(), 1, v_sz, fp) != v_sz ||
        fread(&h_bo, sizeof(float), 1, fp) != 1) {
      fprintf(stderr, "[%s] Truncated weights in %s\n", tag, path);
      fclose(fp);
      return false;
    }
#ifdef __linux__
    (void)posix_fadvise(fileno(fp), 0, 0, POSIX_FADV_DONTNEED);
#endif
    fclose(fp);

    if (cudaMalloc(&d_wh, w_sz) != cudaSuccess ||
        cudaMalloc(&d_we, w_sz) != cudaSuccess ||
        cudaMalloc(&d_bh, v_sz) != cudaSuccess ||
        cudaMalloc(&d_be, v_sz) != cudaSuccess ||
        cudaMalloc(&d_wout, v_sz) != cudaSuccess ||
        cudaMalloc(&d_p_rej, 16 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_m_eff, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_stat_total, sizeof(int64_t)) != cudaSuccess ||
        cudaMalloc(&d_stat_compacted, sizeof(int64_t)) != cudaSuccess ||
        cudaMalloc(&d_stat_rows_saved, sizeof(int64_t)) != cudaSuccess ||
        cudaMallocHost(&h_m_eff, sizeof(int32_t)) != cudaSuccess) {
      cleanup();
      return false;
    }
    cudaMemcpy(d_wh, h_wh.data(), w_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(d_we, h_we.data(), w_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bh, h_bh.data(), v_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(d_be, h_be.data(), v_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wout, h_wo.data(), v_sz, cudaMemcpyHostToDevice);
    cudaMemset(d_p_rej, 0, 16 * sizeof(float));
    cudaMemset(d_stat_total, 0, sizeof(int64_t));
    cudaMemset(d_stat_compacted, 0, sizeof(int64_t));
    cudaMemset(d_stat_rows_saved, 0, sizeof(int64_t));

    layer_idx = resolved_layer;
    hidden    = static_cast<int32_t>(H);
    rank      = static_cast<int32_t>(R);
    b_out     = h_bo;
    tau       = (tau_override > 0.0f && tau_override < 1.0f) ? tau_override : hdr.tau;
    const char* tau_env_name = (layer_idx == 12) ? "STRATA_L12_TAU" : "STRATA_L20_TAU";
    if (const char* ev_t = getenv(tau_env_name); ev_t && ev_t[0]) {
      const float vt = static_cast<float>(atof(ev_t));
      if (vt > 0.0f && vt < 1.0f) tau = vt;
    }
    vram_bytes = 2 * w_sz + 3 * v_sz + 16 * sizeof(float) + 32;
    loaded = true;
    enabled = true;
    fprintf(stderr, "[%s] Loaded %s (layer=%d, H=%d, rank=%d, tau=%.3f, vram=%.2f MiB, lossless=0.0KL)\n",
            (layer_idx == 12) ? "L12-PROBE" : "L20-PROBE",
            path, layer_idx, hidden, rank, tau, static_cast<double>(vram_bytes) / 1048576.0);
    return true;
  }
};
using L12CompactProbe = L20CompactProbe;

// Single-CTA GPU Greedy DFlash2 Selector Lattice Walk (BF16 codebooks, rank=256, 8-warp parallel scoring!)
__global__ __launch_bounds__(256)
void k_df2_selector_walk_bf16(
    const uint16_t* __restrict__ pred_cb,
    const uint16_t* __restrict__ succ_cb,
    const float* __restrict__ sel_hid,
    const float* __restrict__ top_vals,
    const int32_t* __restrict__ top_ids,
    const int32_t* __restrict__ d_anchor_tok,
    int32_t draft_k, int32_t top_k, int32_t top_stride, const float* __restrict__ d_p_min,
    int32_t* __restrict__ d_drafts_out,
    int32_t* __restrict__ d_n_valid_out,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;
  const float p_min = (d_p_min != nullptr) ? *d_p_min : 0.0f;
  const int k_cands = (top_k > kDf2MaxTopK) ? kDf2MaxTopK : top_k;

  alignas(16) __shared__ float s_cond[256];
  __shared__ float s_scores[kDf2MaxTopK];
  __shared__ int32_t s_pred;
  __shared__ int32_t s_n_valid;

  if (tid == 0) {
    s_pred = *d_anchor_tok;
    s_n_valid = draft_k;
  }
  __syncthreads();

  float ex = 0.0f, tl = 0.0f;
  const int d0 = lane << 3;
  for (int i = 0; i < draft_k; ++i) {
    const size_t pred = static_cast<size_t>(s_pred);
    const float pv = bf16_bits_to_fp32(__ldg(pred_cb + pred * 256 + tid));
    s_cond[tid] = pv * sel_hid[static_cast<size_t>(i) * 256 + tid];
    __syncthreads();

    // 8 warps score 8 candidates in parallel (1 uint4 128-bit coalesced load/lane, ZERO inner barriers!)
    const float4 c0 = *reinterpret_cast<const float4*>(s_cond + d0);
    const float4 c1 = *reinterpret_cast<const float4*>(s_cond + d0 + 4);
    for (int c = wid; c < k_cands; c += 8) {
      const size_t cand_id = static_cast<size_t>(top_ids[static_cast<size_t>(i) * top_stride + c]);
      const uint4 pack = __ldg(reinterpret_cast<const uint4*>(succ_cb + cand_id * 256) + lane);
      float acc = c0.x * bf16_bits_to_fp32(pack.x & 0xFFFFu);
      acc = fmaf(c0.y, bf16_bits_to_fp32(pack.x >> 16),      acc);
      acc = fmaf(c0.z, bf16_bits_to_fp32(pack.y & 0xFFFFu), acc);
      acc = fmaf(c0.w, bf16_bits_to_fp32(pack.y >> 16),      acc);
      acc = fmaf(c1.x, bf16_bits_to_fp32(pack.z & 0xFFFFu), acc);
      acc = fmaf(c1.y, bf16_bits_to_fp32(pack.z >> 16),      acc);
      acc = fmaf(c1.z, bf16_bits_to_fp32(pack.w & 0xFFFFu), acc);
      acc = fmaf(c1.w, bf16_bits_to_fp32(pack.w >> 16),      acc);
      const float sum = warp_reduce_sum(acc);
      if (lane == 0) {
        s_scores[c] = sum + top_vals[static_cast<size_t>(i) * top_stride + c];
      }
    }
    __syncthreads();

    if (tid == 0) {
      int best_c = 0;
      float best_s = s_scores[0];
      for (int c = 1; c < k_cands; ++c) {
        if (s_scores[c] > best_s) { best_s = s_scores[c]; best_c = c; }
      }
      if (p_min > 0.0f && s_n_valid == draft_k) {
        float ex_sum = 0.0f;
        for (int c = 0; c < k_cands; ++c) ex_sum += eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, s_scores[c] - best_s, &ex, &tl);
        if (1.0f / ex_sum < p_min) s_n_valid = i;
      }
      const int32_t chosen = top_ids[static_cast<size_t>(i) * top_stride + best_c];
      d_drafts_out[i] = chosen;
      s_pred = chosen;
    }
    __syncthreads();
  }
  if (tid == 0) {
    if (d_n_valid_out) *d_n_valid_out = s_n_valid;
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_SOFTMAX_GATE, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_SOFTMAX_GATE, tl);
    }
  }
}

// [LANE-C] 2F: CoactTree Layer-0 router novelty score in [0, 1] (1 cycle __popcll!).
// Returns fraction of candidate's Layer-0 top-8 experts NOT already active in the main branch union.
__device__ __forceinline__ float df2_coact_novelty(
    const uint64_t* __restrict__ d_l0_sig, int32_t vocab_size,
    int32_t cand_tok, uint64_t main_union_sig) {
  if (d_l0_sig == nullptr || cand_tok < 0 || cand_tok >= vocab_size) return 0.0f;
  const uint64_t csig = __ldg(d_l0_sig + cand_tok);
  const int pop_c = __popcll(csig);
  if (pop_c <= 0) return 0.0f;
  const int novel = __popcll(csig & ~main_union_sig);
  return static_cast<float>(novel) / static_cast<float>(pop_c);
}

// [M9-A3] Exact O(n_roots * K) 4-Branch Adaptive Sequoia Tree-DP + CoactTree Solver (B_tree <= 4, S <= 16).
// Allocates 1..4 branches (main + up to 3 mutually exclusive sibling branches alt0, alt1, alt2) inside S=4/8/16:
//   - On confident code (top-1 > 0.85): stays pure linear depth K (n_alt == 0, zero wasted slots).
//   - On high-entropy prose/reasoning forks (top-1 < 0.55): allocates 3-4 branches at depth 0/1!
//   - Guarantees tap[0] <= tap[1] <= tap[2] < lm, distinct (tap, tok), and lm + sum(ak) <= eff_draft_k.
struct Df2SequoiaPlan {
  int32_t lm;
  int32_t n_alt;
  int32_t ak[3];
  int32_t tap[3];
  int32_t tok[3];
  float   expected_acc;
  float   objective;
};

static constexpr int32_t kDf2SequoiaMaxRoots = 12;

// Per-CTA __shared__ scratch for Sequoia Tree-DP & sampled pre-walk (eliminates 1,872 B local/stack spill!).
// Accessed strictly by tid == 0 of each single-slot block -> zero races, zero extra barriers.
struct Df2SequoiaScratch {
  uint64_t sig_pfx[kDf2MaxBlock + 1];
  float    p_step[kDf2MaxBlock];
  float    surv[kDf2MaxBlock + 1];
  float    main_val[kDf2MaxBlock + 1];
  union {
    struct {
      float   l_buf[16];
      int32_t i_buf[16];
      float   top3_l[3];
      int32_t top3_id[3];
    } samp;
    struct {
      uint64_t r_sig[kDf2SequoiaMaxRoots];
      int32_t  r_tap[kDf2SequoiaMaxRoots];
      int32_t  r_tok[kDf2SequoiaMaxRoots];
      float    r_prob[kDf2SequoiaMaxRoots];
      float    r_pot[kDf2SequoiaMaxRoots];
      float    r_gain[kDf2SequoiaMaxRoots][3];
      float    dp_sc[4][kDf2MaxBlock];
      uint32_t ch_pack[4][kDf2MaxBlock];  // 6 bits per chosen branch: (r & 0xF) | ((ak & 3) << 4) at bit shift q*6!
      int32_t  budgets[5];
    } greedy;
  } u;
};

static __device__ __forceinline__ float df2_sequoia_bucket_cost(
    bool adapt_s_bkt, int32_t lm, int32_t sum_ak, bool seq_s12 = true) {
  if (!adapt_s_bkt) return 1.0f;
  const int32_t need_s = 1 + lm + sum_ak;
  if (need_s <= 2 && sum_ak == 0) return 0.62f;
  if (need_s <= 4) return 0.78f;
  if (need_s <= 8) return 1.00f;
  if (seq_s12) {
    if (need_s <= 12) return 1.18f;
    return 1.32f;
  }
  return 1.38f;
}

static __device__ __forceinline__ void df2_sequoia_solve_tree4(
    int32_t eff_draft_k,
    int32_t n_lim,
    const int32_t pos_tok[kDf2MaxBlock][4],
    const float   pos_prob[kDf2MaxBlock][4],
    float         alpha_ema,
    int32_t       anchor_tok,
    const uint64_t* __restrict__ d_l0_router_sig,
    int32_t       vocab_size,
    int32_t       tree_spec_mode,
    bool          adapt_s_bkt,
    int32_t       max_tree_branches,
    float         coact_lambda,
    Df2SequoiaScratch* ws,
    Df2SequoiaPlan*    out_plan,
    bool          is_sampled_mode = false,
    bool          seq_s12 = true,
    bool          ovl_min_tap1 = false,
    bool          wide_tree_s16 = false,
    bool          wide_tree_s12 = true) {
  Df2SequoiaPlan& best = *out_plan;
  best.lm = n_lim;
  best.n_alt = 0;
  best.ak[0] = best.ak[1] = best.ak[2] = 0;
  best.tap[0] = best.tap[1] = best.tap[2] = 0;
  best.tok[0] = best.tok[1] = best.tok[2] = 0;
  best.expected_acc = 1.0f;
  best.objective = 1.0f;
  if (n_lim < 1 || eff_draft_k < 1) return;

  const bool use_coact = (d_l0_router_sig != nullptr);
  float*    p_step   = ws->p_step;
  float*    surv     = ws->surv;
  float*    main_val = ws->main_val;
  uint64_t* sig_pfx  = ws->sig_pfx;
  surv[0] = 1.0f;
  main_val[0] = 1.0f;
  sig_pfx[0] = (use_coact && anchor_tok >= 0 && anchor_tok < vocab_size) ? __ldg(d_l0_router_sig + anchor_tok) : 0ULL;

  #pragma unroll 1
  for (int i = 0; i < eff_draft_k; ++i) {
    const float ps = is_sampled_mode
                         ? fminf(fmaxf(0.55f * (pos_prob[i][0] + pos_prob[i][1]) + 0.45f * alpha_ema, 0.15f), 0.96f)
                         : fminf(fmaxf(0.80f * pos_prob[i][0] + 0.20f * alpha_ema, 0.05f), 0.99f);
    p_step[i] = ps;
    surv[i + 1] = surv[i] * ps;
    main_val[i + 1] = main_val[i] + surv[i + 1];
    const int32_t mt = pos_tok[i][0];
    const uint64_t msig = (use_coact && mt >= 0 && mt < vocab_size) ? __ldg(d_l0_router_sig + mt) : 0ULL;
    sig_pfx[i + 1] = sig_pfx[i] | msig;
  }

  const int32_t lin_lm_cost = ovl_min_tap1 ? max(1, n_lim - 1) : n_lim;
  float lin_acc = main_val[n_lim];
  float lin_obj = lin_acc / df2_sequoia_bucket_cost(adapt_s_bkt, lin_lm_cost, 0, seq_s12);
  best.expected_acc = lin_acc;
  best.objective = lin_obj;

  const int32_t max_alt_allowed = (max_tree_branches > 1) ? min(3, max_tree_branches - 1) : 0;
  if (max_alt_allowed <= 0 || tree_spec_mode <= 0 || eff_draft_k < 3) return;

  if (adapt_s_bkt && (seq_s12 || is_sampled_mode)) {
    const int32_t lin_cands[3] = {3, 7, 11};
    #pragma unroll
    for (int ci = 0; ci < 3; ++ci) {
      const int32_t lm_c = lin_cands[ci];
      if (lm_c == 11 && !seq_s12) continue;
      if (lm_c < n_lim && (!ovl_min_tap1 || lm_c >= 2)) {
        const float acc_c = main_val[lm_c];
        const int32_t lmc_cost = ovl_min_tap1 ? max(1, lm_c - 1) : lm_c;
        const float obj_c = acc_c / df2_sequoia_bucket_cost(adapt_s_bkt, lmc_cost, 0, seq_s12);
        if (obj_c > lin_obj + 1e-5f) {
          lin_obj = obj_c;
          lin_acc = acc_c;
          best.lm = lm_c;
          best.expected_acc = acc_c;
          best.objective = obj_c;
        }
      }
    }
  }

  const int32_t max_ak = (tree_spec_mode >= 3 && eff_draft_k >= 5)
                             ? 3
                             : ((tree_spec_mode >= 2 && eff_draft_k >= 4) ? 2 : 1);
  const int32_t min_tap_all = ovl_min_tap1 ? 1 : 0;
  const int32_t max_tap_all = (tree_spec_mode >= 3)
                                  ? min(n_lim - 1, eff_draft_k - 1)
                                  : (ovl_min_tap1 ? min(n_lim - 1, 1) : 0);
  const int32_t max_sib = (max_alt_allowed >= 3) ? 3 : 2;

  // 1. Collect up to kMaxRoots = 12 highest-potential candidate sibling roots
  static constexpr int32_t kMaxRoots = kDf2SequoiaMaxRoots;
  int32_t* r_tap  = ws->u.greedy.r_tap;
  int32_t* r_tok  = ws->u.greedy.r_tok;
  float*   r_prob = ws->u.greedy.r_prob;
  float*   r_pot  = ws->u.greedy.r_pot;
  int32_t n_roots = 0;

  #pragma unroll 1
  for (int32_t tap = min_tap_all; tap <= max_tap_all; ++tap) {
    // High-entropy forks: sampled tree>=3 admits rank-2/3/4 siblings down to p >= 0.06; greedy <0.55 uses 0.08, else 0.12
    const float sib_floor = is_sampled_mode
                                ? ((max_tree_branches >= 3) ? 0.06f : 0.10f)
                                : ((pos_prob[tap][0] < 0.55f) ? 0.08f : 0.12f);
    const int32_t m_tok = pos_tok[tap][0];
    #pragma unroll 1
    for (int32_t sib = 1; sib <= max_sib; ++sib) {
      const int32_t stok = pos_tok[tap][sib];
      const float sp_sib = pos_prob[tap][sib];
      if (stok < 0 || stok == m_tok || sp_sib < sib_floor) continue;
      bool dup = false;
      #pragma unroll 1
      for (int32_t prev = 1; prev < sib; ++prev) {
        if (pos_tok[tap][prev] == stok) { dup = true; break; }
      }
      if (dup) continue;
      const float pot = surv[tap] * sp_sib;
      if (n_roots < kMaxRoots) {
        r_tap[n_roots] = tap; r_tok[n_roots] = stok; r_prob[n_roots] = sp_sib; r_pot[n_roots] = pot;
        ++n_roots;
      } else {
        int32_t min_i = 0;
        #pragma unroll 1
        for (int32_t j = 1; j < kMaxRoots; ++j) {
          if (r_pot[j] < r_pot[min_i]) min_i = j;
        }
        if (pot > r_pot[min_i]) {
          r_tap[min_i] = tap; r_tok[min_i] = stok; r_prob[min_i] = sp_sib; r_pot[min_i] = pot;
        }
      }
    }
  }
  if (n_roots <= 0) return;

  // Sort candidate roots by (tap ASC, prob DESC) so every DP subset is automatically non-decreasing in tap!
  #pragma unroll 1
  for (int32_t i = 1; i < n_roots; ++i) {
    const int32_t kt = r_tap[i], kk = r_tok[i];
    const float kp = r_prob[i], kpot = r_pot[i];
    int32_t j = i - 1;
    while (j >= 0 && (r_tap[j] > kt || (r_tap[j] == kt && r_prob[j] < kp))) {
      r_tap[j + 1] = r_tap[j]; r_tok[j + 1] = r_tok[j];
      r_prob[j + 1] = r_prob[j]; r_pot[j + 1] = r_pot[j];
      --j;
    }
    r_tap[j + 1] = kt; r_tok[j + 1] = kk; r_prob[j + 1] = kp; r_pot[j + 1] = kpot;
  }

  // Precompute per-root alt continuation multipliers and L0 signatures
  auto&     r_gain = ws->u.greedy.r_gain;
  uint64_t* r_sig  = ws->u.greedy.r_sig;
  #pragma unroll 1
  for (int32_t r = 0; r < n_roots; ++r) {
    const int32_t tap = r_tap[r];
    const float a1 = (tap + 1 < eff_draft_k) ? fminf(fmaxf(0.55f * p_step[tap + 1] + 0.45f * alpha_ema, 0.15f), 0.90f) : 0.0f;
    const float a2 = (tap + 2 < eff_draft_k) ? fminf(fmaxf(0.55f * p_step[tap + 2] + 0.45f * alpha_ema, 0.15f), 0.90f) : 0.0f;
    const float base_g = surv[tap] * r_prob[r];
    r_gain[r][0] = base_g;
    r_gain[r][1] = base_g * (1.0f + a1);
    r_gain[r][2] = base_g * (1.0f + a1 + a1 * a2);
    r_sig[r] = (use_coact && r_tok[r] >= 0 && r_tok[r] < vocab_size) ? __ldg(d_l0_router_sig + r_tok[r]) : 0ULL;
  }

  // 2. Evaluate distinct bucket budgets ({S=4, S=8, S=12, full S=K+1, plus B1 wide S=12/S=16 when enabled!})
  int32_t* budgets = ws->u.greedy.budgets;
  int32_t n_bud = 0;
  if (adapt_s_bkt && n_lim <= 3 && eff_draft_k > 3) budgets[n_bud++] = 3;
  if (adapt_s_bkt && n_lim <= 7 && eff_draft_k > 7) budgets[n_bud++] = 7;
  if (adapt_s_bkt && seq_s12 && n_lim <= 11 && eff_draft_k > 11) budgets[n_bud++] = 11;
  budgets[n_bud++] = eff_draft_k;
  if (wide_tree_s16 && adapt_s_bkt && !ovl_min_tap1 && eff_draft_k <= 7) {
    if (wide_tree_s12) budgets[n_bud++] = 11;
    budgets[n_bud++] = 15;
  }
  const bool cost_s12 = (seq_s12 || (wide_tree_s16 && wide_tree_s12));

  const float tree_min_obj = lin_obj + 0.015f;
  float best_obj = lin_obj;

  auto& dp_sc   = ws->u.greedy.dp_sc;
  auto& ch_pack = ws->u.greedy.ch_pack;

  #pragma unroll 1
  for (int32_t bi = 0; bi < n_bud; ++bi) {
    const int32_t k_bud = budgets[bi];
    const int32_t lm_hi = min(n_lim, k_bud - 1);
    #pragma unroll 1
    for (int32_t lm = 1; lm <= lm_hi; ++lm) {
      const int32_t r_alt_cap = min(k_bud - lm, kDf2MaxBlock - 1);
      if (r_alt_cap < 1) continue;
      const uint64_t main_u = sig_pfx[lm];
      const float m_val = main_val[lm];

      #pragma unroll 1
      for (int32_t c = 0; c <= max_alt_allowed; ++c) {
        #pragma unroll 1
        for (int32_t u = 0; u <= r_alt_cap; ++u) {
          dp_sc[c][u] = -1e30f;
          ch_pack[c][u] = 0u;
        }
      }
      dp_sc[0][0] = 0.0f;

      #pragma unroll 1
      for (int32_t r = 0; r < n_roots; ++r) {
        if (r_tap[r] >= lm) break;  // roots are sorted by tap ASC!
        const int32_t r_max_ak = min(max_ak, eff_draft_k - r_tap[r]);
        if (r_max_ak < 1) continue;
        const float nov_r = use_coact ? df2_coact_novelty(d_l0_router_sig, vocab_size, r_tok[r], main_u) : 0.0f;
        const float nov_pen = coact_lambda * m_val * nov_r;

        #pragma unroll 1
        for (int32_t c = max_alt_allowed - 1; c >= 0; --c) {
          #pragma unroll 1
          for (int32_t u = r_alt_cap - 1; u >= 0; --u) {
            const float cur_sc = dp_sc[c][u];
            if (cur_sc < -1e20f) continue;
            const uint32_t cur_pk = ch_pack[c][u];
            const int32_t ak_lim = min(r_max_ak, r_alt_cap - u);
            #pragma unroll 1
            for (int32_t ak = 1; ak <= ak_lim; ++ak) {
              const float cand_sc = cur_sc + r_gain[r][ak - 1] - nov_pen;
              const int32_t nc = c + 1;
              const int32_t nu = u + ak;
              if (cand_sc > dp_sc[nc][nu]) {
                dp_sc[nc][nu] = cand_sc;
                ch_pack[nc][nu] = cur_pk | (static_cast<uint32_t>((r & 0xF) | ((ak & 3) << 4)) << (c * 6));
              }
            }
          }
        }
      }

      // Evaluate exact nonlinear Sequoia + CoactTree union objective across all DP terminal states (c, u)
      #pragma unroll 1
      for (int32_t c = 1; c <= max_alt_allowed; ++c) {
        #pragma unroll 1
        for (int32_t u = c; u <= r_alt_cap; ++u) {
          if (dp_sc[c][u] < -1e20f) continue;
          const uint32_t pk = ch_pack[c][u];
          float gain_sum = 0.0f;
          float nov_tot = 0.0f;
          uint64_t u_sig = main_u;
          #pragma unroll 1
          for (int32_t q = 0; q < c; ++q) {
            const uint32_t ent = (pk >> (q * 6)) & 0x3Fu;
            const int32_t rq  = static_cast<int32_t>(ent & 0xFu);
            const int32_t akq = static_cast<int32_t>((ent >> 4) & 0x3u);
            gain_sum += r_gain[rq][akq - 1];
            if (use_coact) {
              nov_tot += df2_coact_novelty(d_l0_router_sig, vocab_size, r_tok[rq], u_sig);
              u_sig |= r_sig[rq];
            }
          }
          const int32_t lm_cost = ovl_min_tap1 ? max(1, lm - 1) : lm;
          const float bcost = df2_sequoia_bucket_cost(adapt_s_bkt, lm_cost, u, cost_s12);
          const float exp_acc = m_val + gain_sum;
          const float obj = exp_acc / (bcost * (1.0f + coact_lambda * nov_tot));
          if (obj > tree_min_obj && obj > best_obj + 1e-5f) {
            best_obj = obj;
            best.lm = lm;
            best.n_alt = c;
            best.expected_acc = exp_acc;
            best.objective = obj;
            #pragma unroll 1
            for (int32_t q = 0; q < 3; ++q) {
              if (q < c) {
                const uint32_t ent = (pk >> (q * 6)) & 0x3Fu;
                const int32_t rq  = static_cast<int32_t>(ent & 0xFu);
                best.ak[q]  = static_cast<int32_t>((ent >> 4) & 0x3u);
                best.tap[q] = r_tap[rq];
                best.tok[q] = r_tok[rq];
              } else {
                best.ak[q] = 0; best.tap[q] = 0; best.tok[q] = 0;
              }
            }
          }
        }
      }
    }
  }
}

// [LANE-C] 2C+2F + [M9-A3]: Exact 4-Branch Sequoia Tree-DP (<2 us) + CoactTree sibling scoring + Online W2 Z-Calibration!
// - Strictly 100% lossless (0.0 KL) for BOTH greedy AND sampled (F_{-1}-measurable in sampled mode!).
// - Computes optimal 1..4 branch topology (main + up to 3 sibling branches alt0, alt1, alt2) inside S=4/8/16
//   conditioned on live EMA acceptance `alpha`, per-position top-4 probabilities, and Layer-0 router expert overlap!
// - Kill-switches: STRATA_NO_W2_ZCAL=1 (b2), STRATA_NO_SEQUOIA_TREE=1 (b0), STRATA_NO_COACT_TREE=1 (b1), STRATA_NO_TREE4=1.
__global__ __launch_bounds__(256, 2)
void k_df2_selector_walk_batch_bf16(
    const uint16_t*       __restrict__ pred_cb,
    const uint16_t*       __restrict__ succ_cb,
    const float*          __restrict__ sel_hid,          // [B * draft_k, 256]
    const float*          __restrict__ top_vals,         // [B * draft_k, top_stride]
    const int32_t*        __restrict__ top_ids,          // [B * draft_k, top_stride]
    const int32_t*        __restrict__ d_b_anchor_tok,   // [B]
    const float*          __restrict__ d_b_p_min,        // [B] or nullptr
    const SlotSpecParams* __restrict__ slot_params,      // [B] or nullptr
    const uint32_t*       __restrict__ grammar_bitmaps,  // [cap, words] or nullptr
    int32_t grammar_bitmap_words,
    int32_t grammar_bitmap_cap,
    int32_t vocab_size,
    int32_t B, int32_t draft_k, int32_t top_k, int32_t top_stride,
    int32_t*              __restrict__ d_b_drafts_out,   // [B, kDf2MaxBlock]
    int32_t*              __restrict__ d_b_n_valid,      // [B]
    float*                __restrict__ d_b_draft_q,      // [B, kDf2MaxBlock]
    int32_t*              __restrict__ d_b_q_ids,        // [B, kDf2MaxBlock, kDf2MaxTopK]
    float*                __restrict__ d_b_q_probs,      // [B, kDf2MaxBlock, kDf2MaxTopK]
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t tree_spec_mode = 0,
    int32_t*              __restrict__ d_b_alt_drafts = nullptr,   // [B, 4]: [tok0, tok1, tap, tok2]
    int32_t*              __restrict__ d_b_alt_k = nullptr,        // [B]: 0..3
    float*                __restrict__ d_b_alt_draft_q = nullptr,  // [B, 2]
    int32_t*              __restrict__ d_b_alt_q_ids = nullptr,    // [B, 2, kDf2MaxTopK]
    float*                __restrict__ d_b_alt_q_probs = nullptr,  // [B, 2, kDf2MaxTopK]
    const float*          __restrict__ d_b_z_ratio_ema = nullptr,  // [B] Online W2 Z-cal EMA (>= 1.0)
    const float*          __restrict__ d_b_ema_acc = nullptr,      // [B] Online EMA accepted drafts
    const uint64_t*       __restrict__ d_l0_router_sig = nullptr,  // [vocab] CoactTree L0 router sig
    int32_t sequoia_flags = 23,                                    // b0=Sequoia, b1=Coact, b2=W2-Zcal, b3=AdaptS, b4=MultiBranch
    float coact_lambda = 0.04f,
    int32_t*              __restrict__ d_b_alt1_drafts = nullptr,  // [W8-B] [B, 4]: [tok0, tok1, tap1, tok2]
    int32_t*              __restrict__ d_b_alt1_k = nullptr,       // [W8-B] [B]: 0..3
    int32_t*              __restrict__ d_b_alt2_drafts = nullptr,  // [M9-A3] [B, 4]: [tok0, tok1, tap2, tok2]
    int32_t*              __restrict__ d_b_alt2_k = nullptr,       // [M9-A3] [B]: 0..3
    int32_t max_tree_branches = 3,                                 // [M9-A3] 1..4 (4 = main+alt0+alt1+alt2)
    const int32_t*        __restrict__ d_seed_prefix_toks = nullptr,
    int32_t seed_prefix_k = 0,
    SampledTreeAltQBuf    sampled_alt_q_buf = {},
    const float*          __restrict__ d_b_wcand = nullptr,
    int32_t wcand_stride = 0) {
  const int b = blockIdx.x;
  if (b >= B) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;

  // Keep 64B SlotSpecParams in __shared__ instead of 16 live regs across all loops (0B spill, 0.0 KL).
  alignas(16) __shared__ SlotSpecParams s_sp;
  if (tid == 0) {
    if (slot_params != nullptr) {
      s_sp = slot_params[b];
    } else {
      s_sp.temp = 0.0f;
      s_sp.top_p = 1.0f;
      s_sp.top_k = 0;
      s_sp.min_p = 0.0f;
      s_sp.rng_seed = 0ULL;
      s_sp.accept_top_k = 0;
      s_sp.accept_margin = 0.0f;
      s_sp.accept_soft = 0.0f;
      s_sp.think_mask_flags = 0;
      s_sp.think_close_bias = 0.0f;
      s_sp.mtp_sample = 1;
      s_sp.ban_tok_id = -1;
      s_sp.grammar_row_base = -1;
      s_sp.slot_max_k = 0;
    }
  }
  __syncthreads();

  int32_t eff_draft_k = draft_k;
  if (s_sp.slot_max_k < 0) eff_draft_k = 0;
  else if (s_sp.slot_max_k > 0 && s_sp.slot_max_k < eff_draft_k) eff_draft_k = s_sp.slot_max_k;
  if (eff_draft_k >= kDf2MaxBlock) eff_draft_k = kDf2MaxBlock - 1;
  if (eff_draft_k <= 0) {
    if (tid == 0) {
      d_b_n_valid[b] = 0;
      if (d_b_alt_k != nullptr) d_b_alt_k[b] = 0;
      if (d_b_alt1_k != nullptr) d_b_alt1_k[b] = 0;
      if (d_b_alt2_k != nullptr) d_b_alt2_k[b] = 0;
    }
    return;
  }

  const float p_min = (d_b_p_min != nullptr) ? d_b_p_min[b] : 0.0f;
  const bool do_sample   = (s_sp.temp > 0.0f && s_sp.mtp_sample != 0);
  const bool use_sequoia = ((sequoia_flags & 1) != 0);
  const bool use_coact   = ((sequoia_flags & 2) != 0 && d_l0_router_sig != nullptr);
  const bool use_w2_zcal = ((sequoia_flags & 4) != 0);
  const bool adapt_s_bkt = ((sequoia_flags & 8) != 0);
  const bool use_multibranch = ((sequoia_flags & 16) != 0 && d_b_alt1_drafts != nullptr && d_b_alt1_k != nullptr);
  const bool seq_s12       = ((sequoia_flags & 128) != 0);
  const bool ovl_min_tap1  = ((sequoia_flags & 256) != 0);
  const bool wide_tree_s16 = ((sequoia_flags & 512) != 0);
  const bool wide_tree_s12 = ((sequoia_flags & 1024) != 0);
  int32_t eff_max_branches = 1;
  if (d_b_alt_drafts != nullptr && d_b_alt_k != nullptr) {
    eff_max_branches = 2;
    if (use_multibranch) {
      eff_max_branches = (d_b_alt2_drafts != nullptr && d_b_alt2_k != nullptr && max_tree_branches >= 4) ? 4 : 3;
      if (max_tree_branches < eff_max_branches) eff_max_branches = max_tree_branches;
    }
  }
  const float z_ratio = (do_sample && use_w2_zcal && d_b_z_ratio_ema != nullptr)
                            ? fminf(fmaxf(d_b_z_ratio_ema[b], 1.0f), 4.0f)
                            : 1.0f;
  const float ema_acc = (d_b_ema_acc != nullptr)
                            ? fminf(fmaxf(d_b_ema_acc[b], 0.25f), static_cast<float>(kDf2MaxBlock - 1))
                            : 4.0f;
  const float alpha_ema = fminf(fmaxf(ema_acc / (ema_acc + 1.0f), 0.35f), 0.94f);

  // [v15] Greedy stays strictly at top_k=16 (in-distribution); sampled unlocks full stage2_k (up to 64)
  // even when STRATA_NO_W2_ZCAL=1 disables z_ratio warping!
  const int k_cands_raw = (do_sample && top_stride > top_k) ? top_stride : top_k;
  const int k_cands = (k_cands_raw > kDf2MaxTopK) ? kDf2MaxTopK : k_cands_raw;
  const int d0 = lane << 3;

  alignas(16) __shared__ float   s_cond[256];
  __shared__ float   s_scores[kDf2MaxTopK];
  __shared__ int32_t s_ids[kDf2MaxTopK];
  __shared__ float   s_qprobs[kDf2MaxTopK];
  __shared__ int32_t s_pred;
  __shared__ int32_t s_n_valid;

  __shared__ int32_t s_alt_k;
  __shared__ int32_t s_alt_parent;
  __shared__ int32_t s_alt_toks[3];
  __shared__ int32_t s_alt1_k;        // [W8-B] 2nd independent sibling branch
  __shared__ int32_t s_alt1_parent;
  __shared__ int32_t s_alt1_toks[3];
  __shared__ int32_t s_alt2_k;        // [M9-A3] 3rd independent sibling branch (4 total branches!)
  __shared__ int32_t s_alt2_parent;
  __shared__ int32_t s_alt2_toks[3];
  __shared__ int32_t s_main_cap;

  // Per-position top-4 stats + Tree-DP scratch in __shared__ (0 local/stack spill, tid == 0 exclusive!)
  __shared__ int32_t           s_pos_tok[kDf2MaxBlock][4];
  __shared__ float             s_pos_prob[kDf2MaxBlock][4];
  __shared__ Df2SequoiaScratch s_seq_ws;
  __shared__ Df2SequoiaPlan    s_seq_plan;

  float ex = 0.0f, tl = 0.0f;

  if (tid == 0) {
    const int32_t anchor = d_b_anchor_tok[b];
    s_pred = anchor;
    s_n_valid = eff_draft_k;
    s_alt_k = 0;
    s_alt_parent = 0;
    s_alt_toks[0] = 0;
    s_alt_toks[1] = 0;
    s_alt_toks[2] = 0;
    s_alt1_k = 0;
    s_alt1_parent = 0;
    s_alt1_toks[0] = 0;
    s_alt1_toks[1] = 0;
    s_alt1_toks[2] = 0;
    s_alt2_k = 0;
    s_alt2_parent = 0;
    s_alt2_toks[0] = 0;
    s_alt2_toks[1] = 0;
    s_alt2_toks[2] = 0;
    s_main_cap = eff_draft_k;
    for (int i = 0; i < kDf2MaxBlock; ++i) {
      for (int r = 0; r < 4; ++r) { s_pos_tok[i][r] = -1; s_pos_prob[i][r] = 0.0f; }
    }

    // [LANE-C] 2F: SAMPLED F_{-1}-Measurable Exact Sequoia Tree-DP (runs BEFORE ANY draft token is drawn!)
    // Uses ONLY pre-walk rescored marginal logits top_vals/top_ids + live ema_acc + CoactTree L0 router sigs.
    // Fixing (s_main_cap, s_alt_parent, s_alt_k) in F_{-1} mathematically guarantees 0.000000 KL!
    if (do_sample && use_sequoia && tree_spec_mode > 0 && B == 1 &&
        d_b_alt_drafts != nullptr && d_b_alt_k != nullptr && eff_draft_k >= 3) {
      const float inv_t_m = 1.0f / s_sp.temp;
      const int k_scan = (k_cands < 16) ? k_cands : 16;
      float*    p_step  = s_seq_ws.p_step;
      float*    surv    = s_seq_ws.surv;
      uint64_t* sig_pfx = s_seq_ws.sig_pfx;
      surv[0] = 1.0f;
      sig_pfx[0] = (use_coact && anchor >= 0 && anchor < vocab_size) ? __ldg(d_l0_router_sig + anchor) : 0ULL;

      for (int i = 0; i < eff_draft_k; ++i) {
        const int rp = b * draft_k + i;
        float*   top3_l  = s_seq_ws.u.samp.top3_l;
        int32_t* top3_id = s_seq_ws.u.samp.top3_id;
        top3_l[0] = top3_l[1] = top3_l[2] = -1e30f;
        top3_id[0] = top3_id[1] = top3_id[2] = -1;
        float   top4_l  = -1e30f;
        int32_t top4_id = -1;
        float*   l_buf = s_seq_ws.u.samp.l_buf;
        int32_t* i_buf = s_seq_ws.u.samp.i_buf;
        for (int c = 0; c < k_scan; ++c) {
          const int32_t cid = top_ids[static_cast<size_t>(rp) * top_stride + c];
          float lv = st_apply_logit_mask(cid, top_vals[static_cast<size_t>(rp) * top_stride + c],
                                         s_sp.think_mask_flags, s_sp.think_close_bias, s_sp.ban_tok_id, nullptr, vocab_size);
          for (int p0 = 0; p0 < c; ++p0) { if (i_buf[p0] == cid) { lv = -1e30f; break; } }
          l_buf[c] = lv;
          i_buf[c] = cid;
          if (lv > top3_l[0]) {
            top4_l = top3_l[2]; top4_id = top3_id[2];
            top3_l[2] = top3_l[1]; top3_id[2] = top3_id[1];
            top3_l[1] = top3_l[0]; top3_id[1] = top3_id[0];
            top3_l[0] = lv; top3_id[0] = cid;
          } else if (lv > top3_l[1]) {
            top4_l = top3_l[2]; top4_id = top3_id[2];
            top3_l[2] = top3_l[1]; top3_id[2] = top3_id[1];
            top3_l[1] = lv; top3_id[1] = cid;
          } else if (lv > top3_l[2]) {
            top4_l = top3_l[2]; top4_id = top3_id[2];
            top3_l[2] = lv; top3_id[2] = cid;
          } else if (lv > top4_l) {
            top4_l = lv; top4_id = cid;
          }
        }
        float z_m = 0.0f;
        if (top3_l[0] > -1e29f) {
          for (int c = 0; c < k_scan; ++c) {
            if (l_buf[c] > -1e29f) {
              z_m += eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, fminf(0.0f, (l_buf[c] - top3_l[0]) * inv_t_m), &ex, &tl);
            }
          }
        }
        const float inv_zm = (z_m > 0.0f) ? (1.0f / (z_m * z_ratio)) : 0.0f;
        for (int r = 0; r < 3; ++r) {
          s_pos_tok[i][r] = top3_id[r];
          s_pos_prob[i][r] = (top3_l[r] > -1e29f)
                                 ? (eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, fminf(0.0f, (top3_l[r] - top3_l[0]) * inv_t_m), &ex, &tl) * inv_zm)
                                 : 0.0f;
        }
        s_pos_tok[i][3] = top4_id;
        s_pos_prob[i][3] = (top4_l > -1e29f)
                               ? (eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, fminf(0.0f, (top4_l - top3_l[0]) * inv_t_m), &ex, &tl) * inv_zm)
                               : 0.0f;
        // Sampled Leviathan acceptance is higher than greedy p1 (bounded by ~0.5*(1+p1) / z_ratio)
        const float p_acc_i = fminf(fmaxf(0.55f * (s_pos_prob[i][0] + s_pos_prob[i][1]) + 0.45f * alpha_ema, 0.15f), 0.96f);
        p_step[i] = p_acc_i;
        surv[i + 1] = surv[i] * p_acc_i;
        uint64_t msig = (use_coact && top3_id[0] >= 0 && top3_id[0] < vocab_size) ? __ldg(d_l0_router_sig + top3_id[0]) : 0ULL;
        sig_pfx[i + 1] = sig_pfx[i] | msig;
      }

      if (eff_max_branches >= 2) {
        // [v16] Route ALL sampled eff_max_branches >= 2 through exact F_{-1}-measurable Sequoia Tree-DP
        // so seq_s12 + bucket-cost-aware lm selection work across both K=7 and K=15 (2..4 branches)!
        df2_sequoia_solve_tree4(
            eff_draft_k, eff_draft_k, s_pos_tok, s_pos_prob, alpha_ema, anchor,
            use_coact ? d_l0_router_sig : nullptr, vocab_size,
            tree_spec_mode, adapt_s_bkt, eff_max_branches, coact_lambda,
            &s_seq_ws, &s_seq_plan, /*is_sampled_mode=*/true, /*seq_s12=*/seq_s12, /*ovl_min_tap1=*/ovl_min_tap1,
            /*wide_tree_s16=*/wide_tree_s16, /*wide_tree_s12=*/wide_tree_s12);
        const Df2SequoiaPlan& plan = s_seq_plan;
        if (plan.lm > 0 && plan.lm < s_main_cap) {
          s_main_cap = plan.lm;
          if (s_n_valid > plan.lm) s_n_valid = plan.lm;
        }
        if (plan.n_alt >= 1) {
          s_alt_k       = plan.ak[0];
          s_alt_parent  = plan.tap[0];
          s_alt1_k      = (plan.n_alt >= 2) ? plan.ak[1]  : 0;
          s_alt1_parent = (plan.n_alt >= 2) ? plan.tap[1] : 0;
          s_alt2_k      = (plan.n_alt >= 3) ? plan.ak[2]  : 0;
          s_alt2_parent = (plan.n_alt >= 3) ? plan.tap[2] : 0;
        }
      } else {
        // Evaluate baseline (L_a = 0, L_m = eff_draft_k) vs ALL (L_a in {1..max_ak}, tap in 0..max_tap)
        float* main_val = s_seq_ws.main_val;
        main_val[0] = 1.0f;
        for (int l = 1; l <= eff_draft_k; ++l) main_val[l] = main_val[l - 1] + surv[l];

        const int max_ak = (tree_spec_mode >= 3 && eff_draft_k >= 5) ? 3 : ((tree_spec_mode >= 2 && eff_draft_k >= 4) ? 2 : 1);
        int32_t best_lm = eff_draft_k;
        int32_t best_ak = 0;
        int32_t best_tap = 0;
        float best_obj = main_val[eff_draft_k];

        for (int ak = 1; ak <= max_ak; ++ak) {
          const int lm = eff_draft_k - ak;
          if (lm < 1) continue;
          const int tap_hi = (tree_spec_mode >= 3) ? min(lm - 1, eff_draft_k - ak) : 0;
          const uint64_t main_u = sig_pfx[lm];
          for (int tap = 0; tap <= tap_hi; ++tap) {
            // Probability target residual lands on best non-main sibling at `tap` (sum of top-2/3 off-mode mass)
            const float p_s1 = s_pos_prob[tap][1];
            const float p_s2 = s_pos_prob[tap][2];
            if (p_s1 < 0.10f) continue;
            // In sampled mode, either rank-0 or rank-1 can be the alt sibling depending on draw; expected alt hit ~ 2*p0*p1 / (p0+p1)
            const float p_alt_hit = fminf(1.0f - s_pos_prob[tap][0], p_s1 * (1.0f + 0.35f * s_pos_prob[tap][0]));
            const float a1 = (ak >= 2 && tap + 1 < eff_draft_k) ? fminf(fmaxf(0.55f * p_step[tap + 1] + 0.45f * alpha_ema, 0.15f), 0.90f) : 0.0f;
            const float a2 = (ak >= 3 && tap + 2 < eff_draft_k) ? fminf(fmaxf(0.55f * p_step[tap + 2] + 0.45f * alpha_ema, 0.15f), 0.90f) : 0.0f;
            const float alt_gain = surv[tap] * p_alt_hit * (1.0f + (ak >= 2 ? a1 : 0.0f) + (ak >= 3 ? (a1 * a2) : 0.0f));
            // CoactTree L0 router novelty penalty (prefer siblings sharing experts with main branch!)
            float nov = 0.0f;
            if (use_coact) {
              const float n1 = df2_coact_novelty(d_l0_router_sig, vocab_size, s_pos_tok[tap][1], main_u);
              const float n2 = (p_s2 >= 0.08f) ? df2_coact_novelty(d_l0_router_sig, vocab_size, s_pos_tok[tap][2], main_u) : n1;
              nov = fminf(n1, n2);
            }
            const float obj = (main_val[lm] + alt_gain) / (1.0f + coact_lambda * nov);
            if (obj > best_obj + 0.015f) {
              best_obj = obj;
              best_lm = lm;
              best_ak = ak;
              best_tap = tap;
            }
          }
        }
        if (best_ak > 0) {
          s_alt_k = best_ak;
          s_alt_parent = best_tap;
          s_main_cap = best_lm;
          if (s_n_valid > best_lm) s_n_valid = best_lm;
        }
      }
    }
  }
  __syncthreads();

  for (int i = 0; i < eff_draft_k; ++i) {
    if (i >= s_main_cap) break;
    const int row_p = b * draft_k + i;
    const int32_t pred_safe = (s_pred >= 0 && s_pred < vocab_size) ? s_pred : 0;
    const float pv = bf16_bits_to_fp32(__ldg(pred_cb + static_cast<size_t>(pred_safe) * 256 + tid));
    s_cond[tid] = pv * sel_hid[static_cast<size_t>(row_p) * 256 + tid];
    __syncthreads();

    const uint32_t* row_bmp = nullptr;
    if (i == 0 && grammar_bitmaps != nullptr && s_sp.grammar_row_base >= 0 && grammar_bitmap_words > 0) {
      const int32_t bmp_row = s_sp.grammar_row_base + i;
      if (bmp_row >= 0 && bmp_row < grammar_bitmap_cap) {
        row_bmp = grammar_bitmaps + static_cast<size_t>(bmp_row) * grammar_bitmap_words;
      }
    }

    // 8 warps score 8 candidates in parallel (1 uint4 128-bit coalesced load/lane, 1 barrier total!)
    const float4 c0 = *reinterpret_cast<const float4*>(s_cond + d0);
    const float4 c1 = *reinterpret_cast<const float4*>(s_cond + d0 + 4);
    for (int c = wid; c < k_cands; c += 8) {
      const int32_t cand_id = top_ids[static_cast<size_t>(row_p) * top_stride + c];
      const int32_t cand_safe = (cand_id >= 0 && cand_id < vocab_size) ? cand_id : 0;
      const uint4 pack = __ldg(reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cand_safe) * 256) + lane);
      float acc = c0.x * bf16_bits_to_fp32(pack.x & 0xFFFFu);
      acc = fmaf(c0.y, bf16_bits_to_fp32(pack.x >> 16),      acc);
      acc = fmaf(c0.z, bf16_bits_to_fp32(pack.y & 0xFFFFu), acc);
      acc = fmaf(c0.w, bf16_bits_to_fp32(pack.y >> 16),      acc);
      acc = fmaf(c1.x, bf16_bits_to_fp32(pack.z & 0xFFFFu), acc);
      acc = fmaf(c1.y, bf16_bits_to_fp32(pack.z >> 16),      acc);
      acc = fmaf(c1.z, bf16_bits_to_fp32(pack.w & 0xFFFFu), acc);
      acc = fmaf(c1.w, bf16_bits_to_fp32(pack.w >> 16),      acc);
      const float sum = warp_reduce_sum(acc);
      if (lane == 0) {
        const float raw_score = sum + top_vals[static_cast<size_t>(row_p) * top_stride + c];
        const float masked_score = st_apply_logit_mask(
            cand_id, raw_score, s_sp.think_mask_flags, s_sp.think_close_bias,
            s_sp.ban_tok_id, row_bmp, vocab_size);
        s_ids[c] = cand_id;
        s_scores[c] = masked_score;
      }
    }
    __syncthreads();

    // Parallel deduplication (handles pinned special tokens that already appeared in top-k!)
    if (tid < k_cands) {
      const int32_t my_id = s_ids[tid];
      for (int prev = 0; prev < tid; ++prev) {
        if (s_ids[prev] == my_id) { s_scores[tid] = -1e30f; break; }
      }
    } else if (tid < kDf2MaxTopK) {
      s_scores[tid] = -1e30f;
      s_ids[tid] = 0x7FFFFFFF;
    }
    __syncthreads();

    // Parallel 64-element descending SMEM bitonic sort for sampled path (block-uniform do_sample, ~0.2 us!)
    if (do_sample) {
      for (int k_bit = 2; k_bit <= kDf2MaxTopK; k_bit <<= 1) {
        for (int j_bit = k_bit >> 1; j_bit > 0; j_bit >>= 1) {
          if (tid < kDf2MaxTopK) {
            const int ixj = tid ^ j_bit;
            if (ixj > tid) {
              const float sa = s_scores[tid], sb = s_scores[ixj];
              const int32_t ia = s_ids[tid], ib = s_ids[ixj];
              const bool a_better = (sa > sb) || (sa == sb && ia < ib);
              const bool asc_dir = ((tid & k_bit) == 0);
              if (asc_dir ? !a_better : a_better) {
                s_scores[tid] = sb; s_ids[tid] = ib;
                s_scores[ixj] = sa; s_ids[ixj] = ia;
              }
            }
          }
          __syncthreads();
        }
      }
    }

    if (tid == 0) {
      const size_t out_slot = static_cast<size_t>(b) * kDf2MaxBlock + static_cast<size_t>(i);
      int32_t* q_ids_dst   = d_b_q_ids   + out_slot * kDf2MaxTopK;
      float*   q_probs_dst = d_b_q_probs + out_slot * kDf2MaxTopK;

      if (!do_sample) {
        // [M9-A3] Find top-4 candidates for greedy + 4-Branch Sequoia Tree-DP + CoactTree!
        int best_c = -1, sec_c = -1, trd_c = -1, fth_c = -1;
        float best_s = -1e30f, sec_s = -1e30f, trd_s = -1e30f, fth_s = -1e30f;
        int32_t best_id = 0, sec_id = 0, trd_id = 0, fth_id = 0;
        for (int c = 0; c < k_cands; ++c) {
          const float sc = s_scores[c];
          const int32_t id = s_ids[c];
          if (sc > best_s || (sc == best_s && (best_c < 0 || id < best_id))) {
            fth_s = trd_s; fth_c = trd_c; fth_id = trd_id;
            trd_s = sec_s; trd_c = sec_c; trd_id = sec_id;
            sec_s = best_s; sec_c = best_c; sec_id = best_id;
            best_s = sc; best_c = c; best_id = id;
          } else if (sc > sec_s || (sc == sec_s && (sec_c < 0 || id < sec_id))) {
            fth_s = trd_s; fth_c = trd_c; fth_id = trd_id;
            trd_s = sec_s; trd_c = sec_c; trd_id = sec_id;
            sec_s = sc; sec_c = c; sec_id = id;
          } else if (sc > trd_s || (sc == trd_s && (trd_c < 0 || id < trd_id))) {
            fth_s = trd_s; fth_c = trd_c; fth_id = trd_id;
            trd_s = sc; trd_c = c; trd_id = id;
          } else if (sc > fth_s || (sc == fth_s && (fth_c < 0 || id < fth_id))) {
            fth_s = sc; fth_c = c; fth_id = id;
          }
        }
        if (best_c < 0 || best_s <= -1e29f) {
          if (s_n_valid > i) s_n_valid = i;
          d_b_drafts_out[out_slot] = 0;
          d_b_draft_q[out_slot] = 1.0f;
          for (int c = 0; c < kDf2MaxTopK; ++c) {
            q_ids_dst[c] = (c == 0) ? 0 : -1;
            q_probs_dst[c] = (c == 0) ? 1.0f : 0.0f;
          }
          s_pred = 0;
        } else {
          float ex_sum = 0.0f;
          float p1_val = 1.0f;
          float p2_export = 0.0f;
          int32_t r2_export = -1;
          const bool need_probs = (p_min > 0.0f || (tree_spec_mode > 0 && B == 1 && d_b_alt_drafts != nullptr && d_b_alt_k != nullptr));
          if (need_probs) {
            for (int c = 0; c < k_cands; ++c) {
              if (s_scores[c] > -1e29f) {
                ex_sum += eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, fminf(0.0f, s_scores[c] - best_s), &ex, &tl);
              }
            }
            const float inv_ex = 1.0f / fmaxf(ex_sum, 1.0f);
            const float p1 = inv_ex;
            p1_val = p1;
            const float p2 = (sec_c >= 0 && sec_s > -1e29f)
                                 ? (eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, fminf(0.0f, sec_s - best_s), &ex, &tl) * inv_ex)
                                 : 0.0f;
            p2_export = p2;
            r2_export = (sec_c >= 0 && sec_s > -1e29f) ? sec_id : -1;
            const float p3 = (trd_c >= 0 && trd_s > -1e29f)
                                 ? (eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, fminf(0.0f, trd_s - best_s), &ex, &tl) * inv_ex)
                                 : 0.0f;
            const float p4 = (fth_c >= 0 && fth_s > -1e29f)
                                 ? (eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, fminf(0.0f, fth_s - best_s), &ex, &tl) * inv_ex)
                                 : 0.0f;
            s_pos_tok[i][0] = best_id; s_pos_prob[i][0] = p1;
            s_pos_tok[i][1] = (sec_c >= 0) ? sec_id : -1; s_pos_prob[i][1] = p2;
            s_pos_tok[i][2] = (trd_c >= 0) ? trd_id : -1; s_pos_prob[i][2] = p3;
            s_pos_tok[i][3] = (fth_c >= 0) ? fth_id : -1; s_pos_prob[i][3] = p4;

            if (p_min > 0.0f && s_n_valid == eff_draft_k && p1 < p_min &&
                !(d_seed_prefix_toks != nullptr && b == 0 && i < seed_prefix_k)) {
              s_n_valid = i;
            }
            // Legacy heuristic fallback ONLY when STRATA_NO_SEQUOIA_TREE=1 (!use_sequoia)
            if (!use_sequoia && tree_spec_mode > 0 && B == 1 && s_alt_k == 0 &&
                d_b_alt_drafts != nullptr && d_b_alt_k != nullptr && i < s_n_valid &&
                ((i == 0 && eff_draft_k >= 3) || (tree_spec_mode >= 3 && i <= 2 && (eff_draft_k - i) >= 3))) {
              if (sec_c >= 0 && sec_s > -1e29f) {
                const bool split_ok = (i == 0) ? (p1 < 0.65f && p2 >= 0.18f) : (p1 < 0.45f && p2 >= 0.28f);
                if (split_ok) {
                  const int32_t ak = (tree_spec_mode >= 2 && (eff_draft_k - i) >= 4) ? 2 : 1;
                  s_alt_k = ak;
                  s_alt_parent = i;
                  s_alt_toks[0] = sec_id;
                  s_main_cap = eff_draft_k - ak;
                  if (s_n_valid > s_main_cap) s_n_valid = s_main_cap;
                }
              }
            }
          }
          const int32_t chosen =
              (d_seed_prefix_toks != nullptr && b == 0 && i < seed_prefix_k)
                  ? d_seed_prefix_toks[i]
                  : best_id;
          d_b_drafts_out[out_slot] = chosen;
          const bool export_greedy_top2 = (s_sp.temp <= 0.0f && need_probs);
          d_b_draft_q[out_slot] = export_greedy_top2 ? p1_val : 1.0f;
          for (int c = 0; c < kDf2MaxTopK; ++c) {
            if (c == 0) {
              q_ids_dst[0] = chosen;
              q_probs_dst[0] = export_greedy_top2 ? p1_val : 1.0f;
            } else if (c == 1 && export_greedy_top2) {
              q_ids_dst[1] = r2_export;
              q_probs_dst[1] = p2_export;
            } else {
              q_ids_dst[c] = -1;
              q_probs_dst[c] = 0.0f;
            }
          }
          s_pred = chosen;
        }
      } else {
        // Sampled draft (T > 0, mtp_sample != 0): s_scores/s_ids already descending from parallel bitonic sort!
        const bool is_seeded_pfx = (d_seed_prefix_toks != nullptr && b == 0 && i < seed_prefix_k);
        if (s_scores[0] <= -1e29f) {
          if (!is_seeded_pfx && s_n_valid > i) s_n_valid = i;
          const int32_t fallback_tok = is_seeded_pfx ? d_seed_prefix_toks[i] : 0;
          d_b_drafts_out[out_slot] = fallback_tok;
          d_b_draft_q[out_slot] = 1.0f;
          for (int c = 0; c < kDf2MaxTopK; ++c) {
            q_ids_dst[c] = (c == 0) ? fallback_tok : -1;
            q_probs_dst[c] = (c == 0) ? 1.0f : 0.0f;
          }
          s_pred = fallback_tok;
        } else {
          // [LANE-C] 2C: Online W2 Z-Calibration (pure rational log approx -> 0.0 unsafe_excess, 0.0 KL!)
          // Gently damps shortlist over-concentration when verified target mass extends beyond shortlist
          // AND scales top_p CDF cutoff by z_ratio so shortlist tokens aren't prematurely truncated!
          const float zr_m1 = z_ratio - 1.0f;
          const float log_zr_approx = zr_m1 / (1.0f + 0.5f * zr_m1);
          const float inv_t = (1.0f / s_sp.temp) / (1.0f + 0.10f * log_zr_approx);
          const int k_lim = (s_sp.top_k > 0 && s_sp.top_k < k_cands) ? s_sp.top_k : k_cands;
          float sum_p = 0.0f;
          const float max_s = s_scores[0];
          for (int c = 0; c < kDf2MaxTopK; ++c) {
            if (c < k_lim && s_scores[c] > -1e29f) {
              const float diff = fminf(0.0f, (s_scores[c] - max_s) * inv_t);
              const float pv = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, diff, &ex, &tl);
              s_qprobs[c] = pv;
              sum_p += pv;
            } else {
              s_qprobs[c] = 0.0f;
            }
          }
          const float inv_s = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
          for (int c = 0; c < kDf2MaxTopK; ++c) s_qprobs[c] *= inv_s;

          if (s_sp.min_p > 0.0f) {
            const float mp_thr = s_sp.min_p * s_qprobs[0];
            int keep = 1;
            for (int c = 1; c < k_lim; ++c) {
              if (s_qprobs[c] >= mp_thr) keep = c + 1;
              else break;
            }
            for (int c = keep; c < kDf2MaxTopK; ++c) s_qprobs[c] = 0.0f;
          }
          const float top_p_eff = (s_sp.top_p > 0.0f && s_sp.top_p <= 1.0f) ? s_sp.top_p : 1.0f;
          if (top_p_eff < 1.0f) {
            const float top_p_cal = fminf(1.0f, top_p_eff * z_ratio);
            float cum = 0.0f;
            int keep = 1;
            for (int c = 0; c < k_lim; ++c) {
              if (s_qprobs[c] <= 0.0f) break;
              cum += s_qprobs[c];
              keep = c + 1;
              if (cum >= top_p_cal) break;
            }
            for (int c = keep; c < kDf2MaxTopK; ++c) s_qprobs[c] = 0.0f;
          }
          float s_norm = 0.0f;
          for (int c = 0; c < k_lim; ++c) s_norm += s_qprobs[c];
          const float inv_n = (s_norm > 0.0f) ? (1.0f / s_norm) : 0.0f;
          for (int c = 0; c < kDf2MaxTopK; ++c) s_qprobs[c] *= inv_n;

          // F_{i-1}-measurable StairCut pruning (depends ONLY on q_i's peakiness, NEVER on the sampled draw!)
          if (p_min > 0.0f && s_n_valid == s_main_cap && s_qprobs[0] < p_min && !is_seeded_pfx) {
            s_n_valid = i;
          }
          if (use_sequoia && s_alt_k > 0 && s_n_valid <= s_alt_parent) {
            s_alt_k = 0; s_alt1_k = 0; s_alt2_k = 0;
          }
          if (use_sequoia && s_alt1_k > 0 && s_n_valid <= s_alt1_parent) {
            s_alt1_k = 0; s_alt2_k = 0;
          }
          if (use_sequoia && s_alt2_k > 0 && s_n_valid <= s_alt2_parent) {
            s_alt2_k = 0;
          }

          // Legacy sampled tree fallback when STRATA_NO_SEQUOIA_TREE=1
          bool armed_tree_s = false;
          if (!use_sequoia) {
            const bool can_tree_s =
                (tree_spec_mode > 0 && B == 1 && s_alt_k == 0 && d_b_alt_drafts != nullptr && d_b_alt_k != nullptr &&
                 ((i == 0 && eff_draft_k >= 3) ||
                  (tree_spec_mode >= 3 && i <= 2 && (eff_draft_k - i) >= 3 && i < s_n_valid)));
            if (can_tree_s && i < s_n_valid && k_lim >= 2 && s_qprobs[1] >= 0.12f) {
              const bool split_ok = (i == 0) ? (s_qprobs[0] < 0.72f) : (s_qprobs[0] < 0.55f && s_qprobs[1] >= 0.22f);
              if (split_ok) {
                const int32_t ak = (tree_spec_mode >= 2 && (eff_draft_k - i) >= 4) ? 2 : 1;
                s_alt_k = ak;
                s_alt_parent = i;
                s_main_cap = eff_draft_k - ak;
                if (s_n_valid > s_main_cap) s_n_valid = s_main_cap;
                armed_tree_s = true;
              }
            }
          }

          const float u = w3_rand_u01(s_sp.rng_seed, static_cast<uint64_t>(b) * 64ULL + static_cast<uint64_t>(i) + 1024ULL);
          int chosen_c = 0;
          float cum = 0.0f;
          for (int c = 0; c < k_lim; ++c) {
            if (s_qprobs[c] <= 0.0f) break;
            chosen_c = c;
            cum += s_qprobs[c];
            if (u <= cum) break;
          }
          const int32_t chosen = is_seeded_pfx ? d_seed_prefix_toks[i] : s_ids[chosen_c];
          const bool need_alt_root =
              armed_tree_s ||
              (use_sequoia && ((s_alt_k > 0 && i == s_alt_parent) ||
                               (s_alt1_k > 0 && i == s_alt1_parent) ||
                               (s_alt2_k > 0 && i == s_alt2_parent)));
          if (need_alt_root) {
            // Pick distinct remaining siblings != chosen (and != earlier alt roots at same tap)
            // with CoactTree Layer-0 overlap bonus; preserves exact 0.000000 KL!
            uint64_t main_u = 0ULL;
            if (use_coact) {
              const int32_t anc_t = d_b_anchor_tok[b];
              if (anc_t >= 0 && anc_t < vocab_size) main_u |= __ldg(d_l0_router_sig + anc_t);
              if (chosen >= 0 && chosen < vocab_size) main_u |= __ldg(d_l0_router_sig + chosen);
              for (int p0 = 0; p0 < i; ++p0) {
                const int32_t pt = d_b_drafts_out[static_cast<size_t>(b) * kDf2MaxBlock + p0];
                if (pt >= 0 && pt < vocab_size) main_u |= __ldg(d_l0_router_sig + pt);
              }
            }
            const int alt_scan_max = (eff_max_branches >= 4) ? 5 : ((eff_max_branches >= 3) ? 4 : 3);
            const int alt_scan = (k_lim < alt_scan_max) ? k_lim : alt_scan_max;
            for (int q = 0; q < 3; ++q) {
              const bool q_active = (q == 0) ? (armed_tree_s || (use_sequoia && s_alt_k > 0 && i == s_alt_parent))
                                             : ((q == 1) ? (use_sequoia && s_alt1_k > 0 && i == s_alt1_parent)
                                                         : (use_sequoia && s_alt2_k > 0 && i == s_alt2_parent));
              if (!q_active) continue;
              int best_alt_c = -1;
              float best_alt_sc = -1.0f;
              for (int c = 0; c < alt_scan; ++c) {
                if (c == chosen_c || s_ids[c] == chosen || s_qprobs[c] <= 0.0f) continue;
                bool dup_alt = false;
                if (q >= 1 && s_alt_k > 0 && s_alt_parent == i && s_ids[c] == s_alt_toks[0]) dup_alt = true;
                if (q >= 2 && s_alt1_k > 0 && s_alt1_parent == i && s_ids[c] == s_alt1_toks[0]) dup_alt = true;
                if (dup_alt) continue;
                const float nov = use_coact ? df2_coact_novelty(d_l0_router_sig, vocab_size, s_ids[c], main_u) : 0.0f;
                const float sc = s_qprobs[c] / (1.0f + coact_lambda * nov);
                if (sc > best_alt_sc) { best_alt_sc = sc; best_alt_c = c; }
              }
              if (best_alt_c >= 0) {
                if (q == 0) s_alt_toks[0] = s_ids[best_alt_c];
                else if (q == 1) s_alt1_toks[0] = s_ids[best_alt_c];
                else s_alt2_toks[0] = s_ids[best_alt_c];
              } else {
                if (q == 0) { s_alt_k = 0; s_alt1_k = 0; s_alt2_k = 0; }
                else if (q == 1) { s_alt1_k = 0; s_alt2_k = 0; }
                else { s_alt2_k = 0; }
              }
            }
          }
          d_b_drafts_out[out_slot] = chosen;
          d_b_draft_q[out_slot] = fmaxf(s_qprobs[chosen_c], 1e-12f);
          for (int c = 0; c < kDf2MaxTopK; ++c) {
            if (c < k_lim && s_qprobs[c] > 0.0f) {
              q_ids_dst[c] = s_ids[c];
              q_probs_dst[c] = s_qprobs[c];
            } else {
              q_ids_dst[c] = -1;
              q_probs_dst[c] = 0.0f;
            }
          }
          s_pred = chosen;
        }
      }
    }
    __syncthreads();
  }

  // [LANE-C] 2F + [M9-A3]: GREEDY Exact 4-Branch Sequoia Tree-DP (<2 us) + CoactTree sibling selection!
  // Uses exact post-selector top-4 probabilities across ALL i = 0..K-1 (S=4, S=8, S=16)!
  if (!do_sample && use_sequoia && tree_spec_mode > 0 && B == 1 &&
      d_b_alt_drafts != nullptr && d_b_alt_k != nullptr && eff_draft_k >= 3) {
    if (tid == 0) {
      const int32_t n_lim = (s_n_valid > eff_draft_k) ? eff_draft_k : s_n_valid;
      if (n_lim >= 1) {
        df2_sequoia_solve_tree4(
            eff_draft_k, n_lim, s_pos_tok, s_pos_prob, alpha_ema, d_b_anchor_tok[b],
            use_coact ? d_l0_router_sig : nullptr, vocab_size,
            tree_spec_mode, adapt_s_bkt, eff_max_branches, coact_lambda,
            &s_seq_ws, &s_seq_plan, /*is_sampled_mode=*/false, /*seq_s12=*/seq_s12, /*ovl_min_tap1=*/ovl_min_tap1,
            /*wide_tree_s16=*/wide_tree_s16, /*wide_tree_s12=*/wide_tree_s12);
        const Df2SequoiaPlan& plan = s_seq_plan;
        s_n_valid     = plan.lm;
        s_alt_k       = (plan.n_alt >= 1) ? plan.ak[0]  : 0;
        s_alt_parent  = (plan.n_alt >= 1) ? plan.tap[0] : 0;
        s_alt_toks[0] = (plan.n_alt >= 1) ? plan.tok[0] : 0;
        s_alt1_k      = (plan.n_alt >= 2) ? plan.ak[1]  : 0;
        s_alt1_parent = (plan.n_alt >= 2) ? plan.tap[1] : 0;
        s_alt1_toks[0] = (plan.n_alt >= 2) ? plan.tok[1] : 0;
        s_alt2_k      = (plan.n_alt >= 3) ? plan.ak[2]  : 0;
        s_alt2_parent = (plan.n_alt >= 3) ? plan.tap[2] : 0;
        s_alt2_toks[0] = (plan.n_alt >= 3) ? plan.tok[2] : 0;
      }
    }
    __syncthreads();
  }

  // Zero-extra-pass Multi-Step Alt-Branch Child Walk (ak in {1, 2, 3}: astep = 1..s_alt_k-1, 8-warp parallel!)
  for (int astep = 1; astep < s_alt_k; ++astep) {
    if (s_alt_parent + astep >= eff_draft_k) {
      if (tid == 0) s_alt_k = astep;
      __syncthreads();
      break;
    }
    const int row_p = b * draft_k + (s_alt_parent + astep);
    const int32_t prev_alt = s_alt_toks[astep - 1];
    const int32_t pred_safe = (prev_alt >= 0 && prev_alt < vocab_size) ? prev_alt : 0;
    const float pv = bf16_bits_to_fp32(__ldg(pred_cb + static_cast<size_t>(pred_safe) * 256 + tid));
    s_cond[tid] = pv * sel_hid[static_cast<size_t>(row_p) * 256 + tid];
    __syncthreads();

    const float4 c0 = *reinterpret_cast<const float4*>(s_cond + d0);
    const float4 c1 = *reinterpret_cast<const float4*>(s_cond + d0 + 4);
    for (int c = wid; c < k_cands; c += 8) {
      const int32_t cand_id = top_ids[static_cast<size_t>(row_p) * top_stride + c];
      const int32_t cand_safe = (cand_id >= 0 && cand_id < vocab_size) ? cand_id : 0;
      const uint4 pack = __ldg(reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cand_safe) * 256) + lane);
      float acc = c0.x * bf16_bits_to_fp32(pack.x & 0xFFFFu);
      acc = fmaf(c0.y, bf16_bits_to_fp32(pack.x >> 16),      acc);
      acc = fmaf(c0.z, bf16_bits_to_fp32(pack.y & 0xFFFFu), acc);
      acc = fmaf(c0.w, bf16_bits_to_fp32(pack.y >> 16),      acc);
      acc = fmaf(c1.x, bf16_bits_to_fp32(pack.z & 0xFFFFu), acc);
      acc = fmaf(c1.y, bf16_bits_to_fp32(pack.z >> 16),      acc);
      acc = fmaf(c1.z, bf16_bits_to_fp32(pack.w & 0xFFFFu), acc);
      acc = fmaf(c1.w, bf16_bits_to_fp32(pack.w >> 16),      acc);
      const float sum = warp_reduce_sum(acc);
      if (lane == 0) {
        const float raw_score = sum + top_vals[static_cast<size_t>(row_p) * top_stride + c];
        const float masked_score = st_apply_logit_mask(
            cand_id, raw_score, s_sp.think_mask_flags, s_sp.think_close_bias,
            s_sp.ban_tok_id, nullptr, vocab_size);
        s_ids[c] = cand_id;
        s_scores[c] = masked_score;
      }
    }
    __syncthreads();
    if (tid < k_cands) {
      const int32_t my_id = s_ids[tid];
      for (int prev = 0; prev < tid; ++prev) {
        if (s_ids[prev] == my_id) { s_scores[tid] = -1e30f; break; }
      }
    } else if (tid < kDf2MaxTopK) {
      s_scores[tid] = -1e30f;
      s_ids[tid] = 0x7FFFFFFF;
    }
    __syncthreads();
    if (do_sample) {
      for (int k_bit = 2; k_bit <= kDf2MaxTopK; k_bit <<= 1) {
        for (int j_bit = k_bit >> 1; j_bit > 0; j_bit >>= 1) {
          if (tid < kDf2MaxTopK) {
            const int ixj = tid ^ j_bit;
            if (ixj > tid) {
              const float sa = s_scores[tid], sb = s_scores[ixj];
              const int32_t ia = s_ids[tid], ib = s_ids[ixj];
              const bool a_better = (sa > sb) || (sa == sb && ia < ib);
              const bool asc_dir = ((tid & k_bit) == 0);
              if (asc_dir ? !a_better : a_better) {
                s_scores[tid] = sb; s_ids[tid] = ib;
                s_scores[ixj] = sa; s_ids[ixj] = ia;
              }
            }
          }
          __syncthreads();
        }
      }
    }
    if (tid == 0) {
      if (!do_sample) {
        float best_s = s_scores[0];
        int32_t best_id = s_ids[0];
        for (int c = 1; c < k_cands; ++c) {
          if (s_scores[c] > best_s || (s_scores[c] == best_s && s_ids[c] < best_id)) {
            best_s = s_scores[c]; best_id = s_ids[c];
          }
        }
        if (best_s <= -1e29f) s_alt_k = astep;
        else s_alt_toks[astep] = best_id;
      } else if (s_scores[0] <= -1e29f || d_b_alt_draft_q == nullptr ||
                 d_b_alt_q_ids == nullptr || d_b_alt_q_probs == nullptr) {
        s_alt_k = astep;
      } else {
        const float zr_m1 = z_ratio - 1.0f;
        const float log_zr_approx = zr_m1 / (1.0f + 0.5f * zr_m1);
        const float inv_t = (1.0f / s_sp.temp) / (1.0f + 0.10f * log_zr_approx);
        const int k_lim = (s_sp.top_k > 0 && s_sp.top_k < k_cands) ? s_sp.top_k : k_cands;
        float sum_p = 0.0f;
        const float max_s = s_scores[0];
        for (int c = 0; c < kDf2MaxTopK; ++c) {
          if (c < k_lim && s_scores[c] > -1e29f) {
            const float diff = fminf(0.0f, (s_scores[c] - max_s) * inv_t);
            const float pv = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, diff, &ex, &tl);
            s_qprobs[c] = pv;
            sum_p += pv;
          } else {
            s_qprobs[c] = 0.0f;
          }
        }
        const float inv_s = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
        for (int c = 0; c < kDf2MaxTopK; ++c) s_qprobs[c] *= inv_s;
        if (s_sp.min_p > 0.0f) {
          const float mp_thr = s_sp.min_p * s_qprobs[0];
          int keep = 1;
          for (int c = 1; c < k_lim; ++c) {
            if (s_qprobs[c] >= mp_thr) keep = c + 1;
            else break;
          }
          for (int c = keep; c < kDf2MaxTopK; ++c) s_qprobs[c] = 0.0f;
        }
        const float top_p_eff = (s_sp.top_p > 0.0f && s_sp.top_p <= 1.0f) ? s_sp.top_p : 1.0f;
        if (top_p_eff < 1.0f) {
          const float top_p_cal = fminf(1.0f, top_p_eff * z_ratio);
          float cum = 0.0f;
          int keep = 1;
          for (int c = 0; c < k_lim; ++c) {
            if (s_qprobs[c] <= 0.0f) break;
            cum += s_qprobs[c];
            keep = c + 1;
            if (cum >= top_p_cal) break;
          }
          for (int c = keep; c < kDf2MaxTopK; ++c) s_qprobs[c] = 0.0f;
        }
        float s_norm = 0.0f;
        for (int c = 0; c < k_lim; ++c) s_norm += s_qprobs[c];
        const float inv_n = (s_norm > 0.0f) ? (1.0f / s_norm) : 0.0f;
        for (int c = 0; c < kDf2MaxTopK; ++c) s_qprobs[c] *= inv_n;

        const float u_alt = w3_rand_u01(s_sp.rng_seed, static_cast<uint64_t>(b) * 64ULL + 48ULL + static_cast<uint64_t>(astep - 1) + 1024ULL);
        int chosen_c = 0;
        float cum = 0.0f;
        for (int c = 0; c < k_lim; ++c) {
          if (s_qprobs[c] <= 0.0f) break;
          chosen_c = c;
          cum += s_qprobs[c];
          if (u_alt <= cum) break;
        }
        s_alt_toks[astep] = s_ids[chosen_c];
        const size_t aq_slot = static_cast<size_t>(b) * 2 + static_cast<size_t>(astep - 1);
        d_b_alt_draft_q[aq_slot] = fmaxf(s_qprobs[chosen_c], 1e-12f);
        int32_t* aq_ids = d_b_alt_q_ids + aq_slot * kDf2MaxTopK;
        float*   aq_prs = d_b_alt_q_probs + aq_slot * kDf2MaxTopK;
        for (int c = 0; c < kDf2MaxTopK; ++c) {
          if (c < k_lim && s_qprobs[c] > 0.0f) {
            aq_ids[c] = s_ids[c];
            aq_prs[c] = s_qprobs[c];
          } else {
            aq_ids[c] = -1;
            aq_prs[c] = 0.0f;
          }
        }
      }
    }
    __syncthreads();
  }

  // [W8-B] + [M9-A3] 2nd & 3rd Alt-Branch Child Walks (alt1 & alt2, ak in {1, 2, 3}, 8-warp parallel!)
  // Greedy runs when !do_sample; sampled runs when eff_max_branches >= 3 (STRATA_SAMPLED_TREE4=1) with
  // disjoint RNG streams and SampledTreeAltQBuf preserving exact 0.000000 KL child q tables.
  if (!do_sample || (eff_max_branches >= 3 && (s_alt1_k > 0 || s_alt2_k > 0))) {
    for (int alt_idx = 0; alt_idx < 2; ++alt_idx) {
      int32_t& cur_ak     = (alt_idx == 0) ? s_alt1_k      : s_alt2_k;
      const int32_t cur_p = (alt_idx == 0) ? s_alt1_parent : s_alt2_parent;
      int32_t* cur_toks   = (alt_idx == 0) ? s_alt1_toks   : s_alt2_toks;
      for (int astep = 1; astep < cur_ak; ++astep) {
        if (cur_p + astep >= eff_draft_k) {
          if (tid == 0) cur_ak = astep;
          __syncthreads();
          break;
        }
        const int row_p = b * draft_k + (cur_p + astep);
        const int32_t prev_alt = cur_toks[astep - 1];
        const int32_t pred_safe = (prev_alt >= 0 && prev_alt < vocab_size) ? prev_alt : 0;
        const float pv = bf16_bits_to_fp32(__ldg(pred_cb + static_cast<size_t>(pred_safe) * 256 + tid));
        s_cond[tid] = pv * sel_hid[static_cast<size_t>(row_p) * 256 + tid];
        __syncthreads();

        const float4 c0 = *reinterpret_cast<const float4*>(s_cond + d0);
        const float4 c1 = *reinterpret_cast<const float4*>(s_cond + d0 + 4);
        for (int c = wid; c < k_cands; c += 8) {
          const int32_t cand_id = top_ids[static_cast<size_t>(row_p) * top_stride + c];
          const int32_t cand_safe = (cand_id >= 0 && cand_id < vocab_size) ? cand_id : 0;
          const uint4 pack = __ldg(reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cand_safe) * 256) + lane);
          float acc = c0.x * bf16_bits_to_fp32(pack.x & 0xFFFFu);
          acc = fmaf(c0.y, bf16_bits_to_fp32(pack.x >> 16),      acc);
          acc = fmaf(c0.z, bf16_bits_to_fp32(pack.y & 0xFFFFu), acc);
          acc = fmaf(c0.w, bf16_bits_to_fp32(pack.y >> 16),      acc);
          acc = fmaf(c1.x, bf16_bits_to_fp32(pack.z & 0xFFFFu), acc);
          acc = fmaf(c1.y, bf16_bits_to_fp32(pack.z >> 16),      acc);
          acc = fmaf(c1.z, bf16_bits_to_fp32(pack.w & 0xFFFFu), acc);
          acc = fmaf(c1.w, bf16_bits_to_fp32(pack.w >> 16),      acc);
          const float sum = warp_reduce_sum(acc);
          if (lane == 0) {
            const float raw_score = sum + top_vals[static_cast<size_t>(row_p) * top_stride + c];
            const float masked_score = st_apply_logit_mask(
                cand_id, raw_score, s_sp.think_mask_flags, s_sp.think_close_bias,
                s_sp.ban_tok_id, nullptr, vocab_size);
            s_ids[c] = cand_id;
            s_scores[c] = masked_score;
          }
        }
        __syncthreads();
        if (tid < k_cands) {
          const int32_t my_id = s_ids[tid];
          for (int prev = 0; prev < tid; ++prev) {
            if (s_ids[prev] == my_id) { s_scores[tid] = -1e30f; break; }
          }
        } else if (tid < kDf2MaxTopK) {
          s_scores[tid] = -1e30f;
          s_ids[tid] = 0x7FFFFFFF;
        }
        __syncthreads();
        if (do_sample) {
          for (int k_bit = 2; k_bit <= kDf2MaxTopK; k_bit <<= 1) {
            for (int j_bit = k_bit >> 1; j_bit > 0; j_bit >>= 1) {
              if (tid < kDf2MaxTopK) {
                const int ixj = tid ^ j_bit;
                if (ixj > tid) {
                  const float sa = s_scores[tid], sb = s_scores[ixj];
                  const int32_t ia = s_ids[tid], ib = s_ids[ixj];
                  const bool a_better = (sa > sb) || (sa == sb && ia < ib);
                  const bool asc_dir = ((tid & k_bit) == 0);
                  if (asc_dir ? !a_better : a_better) {
                    s_scores[tid] = sb; s_ids[tid] = ib;
                    s_scores[ixj] = sa; s_ids[ixj] = ia;
                  }
                }
              }
              __syncthreads();
            }
          }
        }
        if (tid == 0) {
          if (!do_sample) {
            float best_s = s_scores[0];
            int32_t best_id = s_ids[0];
            for (int c = 1; c < k_cands; ++c) {
              if (s_scores[c] > best_s || (s_scores[c] == best_s && s_ids[c] < best_id)) {
                best_s = s_scores[c]; best_id = s_ids[c];
              }
            }
            if (best_s <= -1e29f) cur_ak = astep;
            else cur_toks[astep] = best_id;
          } else if (B != 1 || s_scores[0] <= -1e29f || !sampled_alt_q_buf.is_ready()) {
            cur_ak = astep;
          } else {
            const float zr_m1 = z_ratio - 1.0f;
            const float log_zr_approx = zr_m1 / (1.0f + 0.5f * zr_m1);
            const float inv_t = (1.0f / s_sp.temp) / (1.0f + 0.10f * log_zr_approx);
            const int k_lim = (s_sp.top_k > 0 && s_sp.top_k < k_cands) ? s_sp.top_k : k_cands;
            float sum_p = 0.0f;
            const float max_s = s_scores[0];
            for (int c = 0; c < kDf2MaxTopK; ++c) {
              if (c < k_lim && s_scores[c] > -1e29f) {
                const float diff = fminf(0.0f, (s_scores[c] - max_s) * inv_t);
                const float pv = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, diff, &ex, &tl);
                s_qprobs[c] = pv;
                sum_p += pv;
              } else {
                s_qprobs[c] = 0.0f;
              }
            }
            const float inv_s = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
            for (int c = 0; c < kDf2MaxTopK; ++c) s_qprobs[c] *= inv_s;
            if (s_sp.min_p > 0.0f) {
              const float mp_thr = s_sp.min_p * s_qprobs[0];
              int keep = 1;
              for (int c = 1; c < k_lim; ++c) {
                if (s_qprobs[c] >= mp_thr) keep = c + 1;
                else break;
              }
              for (int c = keep; c < kDf2MaxTopK; ++c) s_qprobs[c] = 0.0f;
            }
            const float top_p_eff = (s_sp.top_p > 0.0f && s_sp.top_p <= 1.0f) ? s_sp.top_p : 1.0f;
            if (top_p_eff < 1.0f) {
              const float top_p_cal = fminf(1.0f, top_p_eff * z_ratio);
              float cum = 0.0f;
              int keep = 1;
              for (int c = 0; c < k_lim; ++c) {
                if (s_qprobs[c] <= 0.0f) break;
                cum += s_qprobs[c];
                keep = c + 1;
                if (cum >= top_p_cal) break;
              }
              for (int c = keep; c < kDf2MaxTopK; ++c) s_qprobs[c] = 0.0f;
            }
            float s_norm = 0.0f;
            for (int c = 0; c < k_lim; ++c) s_norm += s_qprobs[c];
            const float inv_n = (s_norm > 0.0f) ? (1.0f / s_norm) : 0.0f;
            for (int c = 0; c < kDf2MaxTopK; ++c) s_qprobs[c] *= inv_n;

            const float u_alt = w3_rand_u01(s_sp.rng_seed, sampled_tree_alt_rng_idx(b, alt_idx + 1, astep));
            int chosen_c = 0;
            float cum = 0.0f;
            for (int c = 0; c < k_lim; ++c) {
              if (s_qprobs[c] <= 0.0f) break;
              chosen_c = c;
              cum += s_qprobs[c];
              if (u_alt <= cum) break;
            }
            cur_toks[astep] = s_ids[chosen_c];
            sampled_tree_store_alt_child_q(
                sampled_alt_q_buf, alt_idx + 1, astep - 1,
                s_qprobs[chosen_c], s_ids, s_qprobs, k_lim);
          }
        }
        __syncthreads();
      }
    }
  }

  if (tid == 0) {
    d_b_n_valid[b] = s_n_valid;
    if (d_b_alt_k != nullptr) d_b_alt_k[b] = s_alt_k;
    if (d_b_alt_drafts != nullptr) {
      d_b_alt_drafts[b * 4 + 0] = s_alt_toks[0];
      d_b_alt_drafts[b * 4 + 1] = s_alt_toks[1];
      d_b_alt_drafts[b * 4 + 2] = s_alt_parent;
      d_b_alt_drafts[b * 4 + 3] = s_alt_toks[2];
    }
    if (d_b_alt1_k != nullptr) d_b_alt1_k[b] = s_alt1_k;
    if (d_b_alt1_drafts != nullptr) {
      d_b_alt1_drafts[b * 4 + 0] = s_alt1_toks[0];
      d_b_alt1_drafts[b * 4 + 1] = s_alt1_toks[1];
      d_b_alt1_drafts[b * 4 + 2] = s_alt1_parent;
      d_b_alt1_drafts[b * 4 + 3] = s_alt1_toks[2];
    }
    if (d_b_alt2_k != nullptr) d_b_alt2_k[b] = s_alt2_k;
    if (d_b_alt2_drafts != nullptr) {
      d_b_alt2_drafts[b * 4 + 0] = s_alt2_toks[0];
      d_b_alt2_drafts[b * 4 + 1] = s_alt2_toks[1];
      d_b_alt2_drafts[b * 4 + 2] = s_alt2_parent;
      d_b_alt2_drafts[b * 4 + 3] = s_alt2_toks[2];
    }
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_SOFTMAX_GATE, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_SOFTMAX_GATE, tl);
    }
  }
}

// =============================================================================
// Fast Warp-Parallel Helpers & Kernel for `k_df2_selector_walk_batch_bf16`
// (`STRATA_DF2_FAST_WALK=0|1`, default `1`; strict 0-ULP / bit-exact order!)
//   1. Parallelizes sampled pre-walk `eff_draft_k x 16` across 8 warps x 16 lanes.
//   2. Parallelizes Sequoia Tree-DP across `lm` (8 warps) using preloaded `r_sig`/`r_pop`
//      with exact ascending `(bi, lm, c, u)` reduction preserving `1e-5f` tie-breaking.
//   3. Replaces 21 CTA `__syncthreads()` SMEM bitonic stages with 0-barrier warp-0
//      register `__shfl_xor_sync` bitonic sort64.
//   4. Parallelizes `k_cands <= 64` `eval_exp_neg`, scaling, `min_p` ballot, and
//      coalesced global `q_ids`/`q_probs` stores across warp 0 while keeping exact
//      ascending FP32 accumulation order for `sum_p`, `top_p`, `s_norm`, and CDF.
//   5. 4-way/2-way software-pipelines 8-warp `succ_cb` scoring loads to hide DRAM latency.
// =============================================================================

__device__ __forceinline__ float df2_coact_novelty_sig_pop(
    uint64_t csig, int32_t pop_c, uint64_t main_union_sig) {
  if (pop_c <= 0) return 0.0f;
  const int novel = __popcll(csig & ~main_union_sig);
  return static_cast<float>(novel) / static_cast<float>(pop_c);
}

struct Df2SequoiaDpScratch {
  float    dp_sc[8][4][kDf2MaxBlock];
  uint32_t ch_pack[8][4][kDf2MaxBlock];
  float    term_obj[8][3][kDf2MaxBlock];
  float    term_exp[8][3][kDf2MaxBlock];
  int32_t  r_pop[kDf2SequoiaMaxRoots];
  float    ex_pre[8];
  float    tl_pre[8];
  int32_t  n_roots;
  int32_t  n_bud;
  int32_t  max_alt_allowed;
  int32_t  max_ak;
  float    tree_min_obj;
  float    best_obj;
};

// Block-uniform parallel replacement for `df2_sequoia_solve_tree4`.
// ALL 256 threads in the CTA must enter together; produces bit-exact `out_plan`!
static __device__ __forceinline__ void df2_sequoia_solve_tree4_fast(
    int32_t eff_draft_k,
    int32_t n_lim,
    const int32_t pos_tok[kDf2MaxBlock][4],
    const float   pos_prob[kDf2MaxBlock][4],
    float         alpha_ema,
    int32_t       anchor_tok,
    const uint64_t* __restrict__ d_l0_router_sig,
    int32_t       vocab_size,
    int32_t       tree_spec_mode,
    bool          adapt_s_bkt,
    int32_t       max_tree_branches,
    float         coact_lambda,
    Df2SequoiaScratch*   ws,
    Df2SequoiaDpScratch* dws,
    Df2SequoiaPlan*      out_plan,
    bool          is_sampled_mode = false,
    bool          seq_cal = false,
    bool          seq_s12 = true,
    bool          ovl_min_tap1 = false,
    bool          wide_tree_s16 = false,
    bool          wide_tree_s12 = true) {
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const bool use_coact = (d_l0_router_sig != nullptr);

  if (tid == 0) {
    Df2SequoiaPlan& best = *out_plan;
    best.lm = n_lim;
    best.n_alt = 0;
    best.ak[0] = best.ak[1] = best.ak[2] = 0;
    best.tap[0] = best.tap[1] = best.tap[2] = 0;
    best.tok[0] = best.tok[1] = best.tok[2] = 0;
    best.expected_acc = 1.0f;
    best.objective = 1.0f;
    dws->n_roots = 0;
    dws->n_bud = 0;
    dws->max_alt_allowed = 0;
    dws->max_ak = 0;

    if (n_lim >= 1 && eff_draft_k >= 1) {
      float*    p_step   = ws->p_step;
      float*    surv     = ws->surv;
      float*    main_val = ws->main_val;
      uint64_t* sig_pfx  = ws->sig_pfx;
      surv[0] = 1.0f;
      main_val[0] = 1.0f;
      sig_pfx[0] = (use_coact && anchor_tok >= 0 && anchor_tok < vocab_size) ? __ldg(d_l0_router_sig + anchor_tok) : 0ULL;

      #pragma unroll 1
      for (int i = 0; i < eff_draft_k; ++i) {
        const float ps = is_sampled_mode
                             ? (seq_cal
                                    ? fminf(fmaxf(pos_prob[i][0] + pos_prob[i][1], 0.08f), 0.96f)
                                    : fminf(fmaxf(0.55f * (pos_prob[i][0] + pos_prob[i][1]) + 0.45f * alpha_ema, 0.15f), 0.96f))
                             : fminf(fmaxf(0.80f * pos_prob[i][0] + 0.20f * alpha_ema, 0.05f), 0.99f);
        p_step[i] = ps;
        surv[i + 1] = surv[i] * ps;
        main_val[i + 1] = main_val[i] + surv[i + 1];
        const int32_t mt = pos_tok[i][0];
        const uint64_t msig = (use_coact && mt >= 0 && mt < vocab_size) ? __ldg(d_l0_router_sig + mt) : 0ULL;
        sig_pfx[i + 1] = sig_pfx[i] | msig;
      }

      const int32_t lin_lm_cost = ovl_min_tap1 ? max(1, n_lim - 1) : n_lim;
      float lin_acc = main_val[n_lim];
      float lin_obj = lin_acc / df2_sequoia_bucket_cost(adapt_s_bkt, lin_lm_cost, 0, seq_s12);
      best.expected_acc = lin_acc;
      best.objective = lin_obj;

      const int32_t max_alt_allowed = (max_tree_branches > 1) ? min(3, max_tree_branches - 1) : 0;
      if (max_alt_allowed > 0 && tree_spec_mode > 0 && eff_draft_k >= 3) {
        if (adapt_s_bkt && (seq_s12 || is_sampled_mode)) {
          const int32_t lin_cands[3] = {3, 7, 11};
          #pragma unroll
          for (int ci = 0; ci < 3; ++ci) {
            const int32_t lm_c = lin_cands[ci];
            if (lm_c == 11 && !seq_s12) continue;
            if (lm_c < n_lim && (!ovl_min_tap1 || lm_c >= 2)) {
              const float acc_c = main_val[lm_c];
              const int32_t lmc_cost = ovl_min_tap1 ? max(1, lm_c - 1) : lm_c;
              const float obj_c = acc_c / df2_sequoia_bucket_cost(adapt_s_bkt, lmc_cost, 0, seq_s12);
              if (obj_c > lin_obj + 1e-5f) {
                lin_obj = obj_c;
                lin_acc = acc_c;
                best.lm = lm_c;
                best.expected_acc = acc_c;
                best.objective = obj_c;
              }
            }
          }
        }
        const int32_t max_ak = (tree_spec_mode >= 3 && eff_draft_k >= 5)
                                   ? 3
                                   : ((tree_spec_mode >= 2 && eff_draft_k >= 4) ? 2 : 1);
        const int32_t min_tap_all = ovl_min_tap1 ? 1 : 0;
        const int32_t max_tap_all = (tree_spec_mode >= 3)
                                        ? min(n_lim - 1, eff_draft_k - 1)
                                        : (ovl_min_tap1 ? min(n_lim - 1, 1) : 0);
        const int32_t max_sib = (max_alt_allowed >= 3) ? 3 : 2;

        static constexpr int32_t kMaxRoots = kDf2SequoiaMaxRoots;
        int32_t* r_tap  = ws->u.greedy.r_tap;
        int32_t* r_tok  = ws->u.greedy.r_tok;
        float*   r_prob = ws->u.greedy.r_prob;
        float*   r_pot  = ws->u.greedy.r_pot;
        int32_t n_roots = 0;

        #pragma unroll 1
        for (int32_t tap = min_tap_all; tap <= max_tap_all; ++tap) {
          const float sib_floor = is_sampled_mode
                                      ? ((max_tree_branches >= 3) ? 0.06f : 0.10f)
                                      : ((pos_prob[tap][0] < 0.55f) ? 0.08f : 0.12f);
          const int32_t m_tok = pos_tok[tap][0];
          #pragma unroll 1
          for (int32_t sib = 1; sib <= max_sib; ++sib) {
            const int32_t stok = pos_tok[tap][sib];
            const float sp_sib = pos_prob[tap][sib];
            if (stok < 0 || stok == m_tok || sp_sib < sib_floor) continue;
            bool dup = false;
            #pragma unroll 1
            for (int32_t prev = 1; prev < sib; ++prev) {
              if (pos_tok[tap][prev] == stok) { dup = true; break; }
            }
            if (dup) continue;
            const float pot = surv[tap] * sp_sib;
            if (n_roots < kMaxRoots) {
              r_tap[n_roots] = tap; r_tok[n_roots] = stok; r_prob[n_roots] = sp_sib; r_pot[n_roots] = pot;
              ++n_roots;
            } else {
              int32_t min_i = 0;
              #pragma unroll 1
              for (int32_t j = 1; j < kMaxRoots; ++j) {
                if (r_pot[j] < r_pot[min_i]) min_i = j;
              }
              if (pot > r_pot[min_i]) {
                r_tap[min_i] = tap; r_tok[min_i] = stok; r_prob[min_i] = sp_sib; r_pot[min_i] = pot;
              }
            }
          }
        }
        if (n_roots > 0) {
          #pragma unroll 1
          for (int32_t i = 1; i < n_roots; ++i) {
            const int32_t kt = r_tap[i], kk = r_tok[i];
            const float kp = r_prob[i], kpot = r_pot[i];
            int32_t j = i - 1;
            while (j >= 0 && (r_tap[j] > kt || (r_tap[j] == kt && r_prob[j] < kp))) {
              r_tap[j + 1] = r_tap[j]; r_tok[j + 1] = r_tok[j];
              r_prob[j + 1] = r_prob[j]; r_pot[j + 1] = r_pot[j];
              --j;
            }
            r_tap[j + 1] = kt; r_tok[j + 1] = kk; r_prob[j + 1] = kp; r_pot[j + 1] = kpot;
          }

          auto& r_gain = ws->u.greedy.r_gain;
          #pragma unroll 1
          for (int32_t r = 0; r < n_roots; ++r) {
            const int32_t tap = r_tap[r];
            const float a1 = (tap + 1 < eff_draft_k)
                ? ((is_sampled_mode && seq_cal)
                       ? fminf(fmaxf(p_step[tap + 1], 0.08f), 0.90f)
                       : fminf(fmaxf(0.55f * p_step[tap + 1] + 0.45f * alpha_ema, 0.15f), 0.90f))
                : 0.0f;
            const float a2 = (tap + 2 < eff_draft_k)
                ? ((is_sampled_mode && seq_cal)
                       ? fminf(fmaxf(p_step[tap + 2], 0.08f), 0.90f)
                       : fminf(fmaxf(0.55f * p_step[tap + 2] + 0.45f * alpha_ema, 0.15f), 0.90f))
                : 0.0f;
            const float base_g = surv[tap] * r_prob[r];
            r_gain[r][0] = base_g;
            r_gain[r][1] = base_g * (1.0f + a1);
            r_gain[r][2] = base_g * (1.0f + a1 + a1 * a2);
          }

          int32_t* budgets = ws->u.greedy.budgets;
          int32_t n_bud = 0;
          if (adapt_s_bkt && n_lim <= 3 && eff_draft_k > 3) budgets[n_bud++] = 3;
          if (adapt_s_bkt && n_lim <= 7 && eff_draft_k > 7) budgets[n_bud++] = 7;
          if (adapt_s_bkt && seq_s12 && n_lim <= 11 && eff_draft_k > 11) budgets[n_bud++] = 11;
          budgets[n_bud++] = eff_draft_k;
          if (wide_tree_s16 && adapt_s_bkt && !ovl_min_tap1 && eff_draft_k <= 7) {
            if (wide_tree_s12) budgets[n_bud++] = 11;
            budgets[n_bud++] = 15;
          }

          dws->n_roots = n_roots;
          dws->n_bud = n_bud;
          dws->max_alt_allowed = max_alt_allowed;
          dws->max_ak = max_ak;
          dws->tree_min_obj = lin_obj + 0.015f;
          dws->best_obj = lin_obj;
        }
      }
    }
  }
  __syncthreads();

  const int32_t n_roots = dws->n_roots;
  if (n_roots <= 0) return;

  // Load all candidate root router signatures in parallel (zero redundant __ldg in DP loops!).
  if (tid < n_roots) {
    const int32_t rtk = ws->u.greedy.r_tok[tid];
    const uint64_t sg = (use_coact && rtk >= 0 && rtk < vocab_size) ? __ldg(d_l0_router_sig + rtk) : 0ULL;
    ws->u.greedy.r_sig[tid] = sg;
    dws->r_pop[tid] = __popcll(sg);
  }
  __syncthreads();

  const int32_t n_bud = dws->n_bud;
  const int32_t max_alt_allowed = dws->max_alt_allowed;
  const int32_t max_ak = dws->max_ak;
  const int32_t*  r_tap  = ws->u.greedy.r_tap;
  const int32_t*  r_tok  = ws->u.greedy.r_tok;
  const auto&     r_gain = ws->u.greedy.r_gain;
  const uint64_t* r_sig  = ws->u.greedy.r_sig;
  const int32_t*  r_pop  = dws->r_pop;
  const float*    main_val = ws->main_val;
  const uint64_t* sig_pfx  = ws->sig_pfx;
  const int32_t*  budgets  = ws->u.greedy.budgets;

  const int32_t k_bud_max = budgets[n_bud - 1];
  const int32_t lm_hi_max = min(n_lim, k_bud_max - 1);
  const int32_t max_u_all = min(kDf2MaxBlock - 1, max_alt_allowed * max_ak);

  // [v17.3] Single-pass DP over k_bud_max (replaces 3 redundant budget waves when wide_tree_s16={7,11,15})
  // + exact reachable bounds u in [c .. min(r_alt_cap-1, c*max_ak)] (~14x fewer DP ops, bit-exact tie-break!).
  for (int32_t lm_base = 1; lm_base <= lm_hi_max; lm_base += 8) {
    const int32_t lm = lm_base + wid;
    const int32_t r_alt_cap = (lm <= lm_hi_max) ? min(k_bud_max - lm, max_u_all) : 0;
    if (lane == 0 && lm <= lm_hi_max && r_alt_cap >= 1) {
      const uint64_t main_u = sig_pfx[lm];
      const float m_val = main_val[lm];
      auto& dp_sc   = dws->dp_sc[wid];
      auto& ch_pack = dws->ch_pack[wid];

      #pragma unroll 1
      for (int32_t c = 0; c <= max_alt_allowed; ++c) {
        const int32_t u_lim_c = min(r_alt_cap, c * max_ak);
        #pragma unroll 1
        for (int32_t u = c; u <= u_lim_c; ++u) {
          dp_sc[c][u] = -1e30f;
          ch_pack[c][u] = 0u;
        }
      }
      dp_sc[0][0] = 0.0f;

      #pragma unroll 1
      for (int32_t r = 0; r < n_roots; ++r) {
        if (r_tap[r] >= lm) break;
        const int32_t r_max_ak = min(max_ak, eff_draft_k - r_tap[r]);
        if (r_max_ak < 1) continue;
        const float nov_r = use_coact ? df2_coact_novelty_sig_pop(r_sig[r], r_pop[r], main_u) : 0.0f;
        const float nov_pen = coact_lambda * m_val * nov_r;

        #pragma unroll 1
        for (int32_t c = max_alt_allowed - 1; c >= 0; --c) {
          const int32_t u_hi = min(r_alt_cap - 1, c * max_ak);
          #pragma unroll 1
          for (int32_t u = u_hi; u >= c; --u) {
            const float cur_sc = dp_sc[c][u];
            if (cur_sc < -1e20f) continue;
            const uint32_t cur_pk = ch_pack[c][u];
            const int32_t ak_lim = min(r_max_ak, r_alt_cap - u);
            #pragma unroll 1
            for (int32_t ak = 1; ak <= ak_lim; ++ak) {
              const float cand_sc = cur_sc + r_gain[r][ak - 1] - nov_pen;
              const int32_t nc = c + 1;
              const int32_t nu = u + ak;
              if (cand_sc > dp_sc[nc][nu]) {
                dp_sc[nc][nu] = cand_sc;
                ch_pack[nc][nu] = cur_pk | (static_cast<uint32_t>((r & 0xF) | ((ak & 3) << 4)) << (c * 6));
              }
            }
          }
        }
      }

      // Precompute exact union objective once for every reachable terminal (c, u).
      #pragma unroll 1
      for (int32_t c = 1; c <= max_alt_allowed; ++c) {
        const int32_t u_lim_c = min(r_alt_cap, c * max_ak);
        #pragma unroll 1
        for (int32_t u = c; u <= u_lim_c; ++u) {
          if (dp_sc[c][u] < -1e20f) {
            dws->term_obj[wid][c - 1][u] = -1e30f;
            continue;
          }
          const uint32_t pk = ch_pack[c][u];
          float gain_sum = 0.0f;
          float nov_tot = 0.0f;
          uint64_t u_sig = main_u;
          #pragma unroll 1
          for (int32_t q = 0; q < c; ++q) {
            const uint32_t ent = (pk >> (q * 6)) & 0x3Fu;
            const int32_t rq  = static_cast<int32_t>(ent & 0xFu);
            const int32_t akq = static_cast<int32_t>((ent >> 4) & 0x3u);
            gain_sum += r_gain[rq][akq - 1];
            if (use_coact) {
              nov_tot += df2_coact_novelty_sig_pop(r_sig[rq], r_pop[rq], u_sig);
              u_sig |= r_sig[rq];
            }
          }
          const int32_t lm_cost = ovl_min_tap1 ? max(1, lm - 1) : lm;
          const bool cost_s12 = (seq_s12 || (wide_tree_s16 && wide_tree_s12));
          const float bcost = df2_sequoia_bucket_cost(adapt_s_bkt, lm_cost, u, cost_s12);
          const float exp_acc = m_val + gain_sum;
          dws->term_exp[wid][c - 1][u] = exp_acc;
          dws->term_obj[wid][c - 1][u] = exp_acc / (bcost * (1.0f + coact_lambda * nov_tot));
        }
      }
    }
    __syncthreads();

    // Exact ascending (bi, lm, c, u) reduction preserving original `1e-5f` tie-breaking!
    if (tid == 0) {
      const float tree_min_obj = dws->tree_min_obj;
      float best_obj = dws->best_obj;
      Df2SequoiaPlan& best = *out_plan;
      for (int32_t bi = 0; bi < n_bud; ++bi) {
        const int32_t k_bud = budgets[bi];
        const int32_t lm_hi = min(n_lim, k_bud - 1);
        if (lm_base > lm_hi) continue;
        const int32_t n_w = min(8, lm_hi - lm_base + 1);
        for (int32_t w = 0; w < n_w; ++w) {
          const int32_t lm_w = lm_base + w;
          const int32_t cap_w = min(k_bud - lm_w, max_u_all);
          if (cap_w < 1) continue;
          for (int32_t c = 1; c <= max_alt_allowed; ++c) {
            const int32_t u_lim_c = min(cap_w, c * max_ak);
            for (int32_t u = c; u <= u_lim_c; ++u) {
              const float obj = dws->term_obj[w][c - 1][u];
              if (obj > tree_min_obj && obj > best_obj + 1e-5f) {
                best_obj = obj;
                const uint32_t pk = dws->ch_pack[w][c][u];
                best.lm = lm_w;
                best.n_alt = c;
                best.expected_acc = dws->term_exp[w][c - 1][u];
                best.objective = obj;
                for (int32_t q = 0; q < 3; ++q) {
                  if (q < c) {
                    const uint32_t ent = (pk >> (q * 6)) & 0x3Fu;
                    const int32_t rq  = static_cast<int32_t>(ent & 0xFu);
                    best.ak[q]  = static_cast<int32_t>((ent >> 4) & 0x3u);
                    best.tap[q] = r_tap[rq];
                    best.tok[q] = r_tok[rq];
                  } else {
                    best.ak[q] = 0; best.tap[q] = 0; best.tok[q] = 0;
                  }
                }
              }
            }
          }
        }
      }
      dws->best_obj = best_obj;
    }
    if (lm_base + 8 <= lm_hi_max) __syncthreads();
  }
}

// 0-barrier warp-0 register 64-element descending bitonic sort (score DESC, id ASC).
// Lane holds index `lane` in (s0, i0) and index `lane + 32` in (s1, i1).
// Bit-exact match to the 21-barrier 64-thread SMEM bitonic network!
__device__ __forceinline__ void df2_warp0_bitonic_sort64(
    float& s0, int32_t& i0, float& s1, int32_t& i1, int lane) {
  #pragma unroll
  for (int k_bit = 2; k_bit <= kDf2MaxTopK; k_bit <<= 1) {
    const bool asc0 = ((lane & k_bit) == 0);
    const bool asc1 = (((lane + 32) & k_bit) == 0);
    #pragma unroll
    for (int j_bit = k_bit >> 1; j_bit > 0; j_bit >>= 1) {
      if (j_bit == 32) {
        const bool a_better = (s0 > s1) || (s0 == s1 && i0 < i1);
        if (asc0 ? !a_better : a_better) {
          const float ts = s0; s0 = s1; s1 = ts;
          const int32_t ti = i0; i0 = i1; i1 = ti;
        }
      } else {
        const bool lo_pair = ((lane ^ j_bit) > lane);
        {
          const float p0s = __shfl_xor_sync(0xFFFFFFFFu, s0, j_bit);
          const int32_t p0i = __shfl_xor_sync(0xFFFFFFFFu, i0, j_bit);
          const bool a_better = (s0 > p0s) || (s0 == p0s && i0 < p0i);
          if ((asc0 == lo_pair) ? !a_better : a_better) { s0 = p0s; i0 = p0i; }
        }
        {
          const float p1s = __shfl_xor_sync(0xFFFFFFFFu, s1, j_bit);
          const int32_t p1i = __shfl_xor_sync(0xFFFFFFFFu, i1, j_bit);
          const bool a_better = (s1 > p1s) || (s1 == p1s && i1 < p1i);
          if ((asc1 == lo_pair) ? !a_better : a_better) { s1 = p1s; i1 = p1i; }
        }
      }
    }
  }
}

// 0-barrier warp-0 register 16-element descending bitonic sort (used when k_cands <= 16).
__device__ __forceinline__ void df2_warp0_bitonic_sort16(
    float& s0, int32_t& i0, int lane) {
  #pragma unroll
  for (int k_bit = 2; k_bit <= 16; k_bit <<= 1) {
    const bool asc0 = ((lane & k_bit) == 0);
    #pragma unroll
    for (int j_bit = k_bit >> 1; j_bit > 0; j_bit >>= 1) {
      const bool lo_pair = ((lane ^ j_bit) > lane);
      const float p0s = __shfl_xor_sync(0xFFFFFFFFu, s0, j_bit);
      const int32_t p0i = __shfl_xor_sync(0xFFFFFFFFu, i0, j_bit);
      const bool a_better = (s0 > p0s) || (s0 == p0s && i0 < p0i);
      if (lane < 16 && ((asc0 == lo_pair) ? !a_better : a_better)) { s0 = p0s; i0 = p0i; }
    }
  }
}

// [v15] Parallel W_cand[row_p, c, d] = sel_hid[row_p, d] * succ_cb[top_ids[row_p, c], d] prefetch.
// Eliminates 7 serialized BF16 codebook DRAM latency waves inside `selector_walk_fast` (38 us -> ~12-16 us!).
// Grid: dim3((k_prep + 3) / 4, M_draft), Block: 128 (4 warps/CTA, 1 warp per candidate).
__global__ __launch_bounds__(128)
void k_df2_wcand_prep_bf16(
    const uint16_t*       __restrict__ succ_cb,
    const float*          __restrict__ sel_hid,
    const int32_t*        __restrict__ top_ids,
    const SlotSpecParams* __restrict__ slot_params,
    int32_t vocab_size, int32_t draft_k, int32_t M_draft,
    int32_t top_k, int32_t top_stride,
    float* __restrict__ wcand_out, int32_t wcand_stride) {
  const int row_p = static_cast<int>(blockIdx.y);
  const int c_base = static_cast<int>(blockIdx.x) << 2;
  if (row_p >= M_draft) return;
  strata_pdl_wait();
  const int b = row_p / draft_k;
  int eff_k = top_k;
  if (slot_params != nullptr) {
    const float sp_t = slot_params[b].temp;
    const int32_t sp_s = slot_params[b].mtp_sample;
    if (sp_t > 0.0f && sp_s != 0 && top_stride > top_k) eff_k = top_stride;
  }
  if (eff_k > wcand_stride) eff_k = wcand_stride;
  if (c_base >= eff_k) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  alignas(16) __shared__ float s_sh[256];
  reinterpret_cast<float2*>(s_sh)[tid] = __ldg(reinterpret_cast<const float2*>(sel_hid + static_cast<size_t>(row_p) * 256u) + tid);
  __syncthreads();

  const int c = c_base + wid;
  if (c < eff_k) {
    const int32_t cid = __ldg(top_ids + static_cast<size_t>(row_p) * top_stride + c);
    const int32_t cs = (cid >= 0 && cid < vocab_size) ? cid : 0;
    const uint4 p = __ldg(reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cs) * 256u) + lane);
    const int d0 = lane << 3;
    const float4 h0 = *reinterpret_cast<const float4*>(s_sh + d0);
    const float4 h1 = *reinterpret_cast<const float4*>(s_sh + d0 + 4);
    float4* dst = reinterpret_cast<float4*>(wcand_out + (static_cast<size_t>(row_p) * wcand_stride + c) * 256u + d0);
    dst[0] = make_float4(
        h0.x * bf16_bits_to_fp32(p.x & 0xFFFFu),
        h0.y * bf16_bits_to_fp32(p.x >> 16),
        h0.z * bf16_bits_to_fp32(p.y & 0xFFFFu),
        h0.w * bf16_bits_to_fp32(p.y >> 16));
    dst[1] = make_float4(
        h1.x * bf16_bits_to_fp32(p.z & 0xFFFFu),
        h1.y * bf16_bits_to_fp32(p.z >> 16),
        h1.z * bf16_bits_to_fp32(p.w & 0xFFFFu),
        h1.w * bf16_bits_to_fp32(p.w >> 16));
  }
  __syncthreads();
  strata_pdl_launch_dependents();
}

// [v15 + v17.3] Software-pipelined 4-way/2-way L2-resident pre-multiplied W_cand dot scoring (c0/c1 hold pred_cb[s_pred]!).
static __device__ __forceinline__ void df2_score_cands_8warp_wcand(
    const float*    __restrict__ wcand,
    int32_t wcand_stride,
    const int32_t*  __restrict__ top_ids,
    const float*    __restrict__ top_vals,
    int32_t row_p, int32_t top_stride, int32_t vocab_size, int32_t k_cands,
    const SlotSpecParams& sp, const uint32_t* row_bmp,
    const float4& c0, const float4& c1,
    int wid, int lane,
    int32_t* s_ids, float* s_scores) {
  auto dot_pair = [&](const float4& w0, const float4& w1) -> float {
    float acc = c0.x * w0.x;
    acc = fmaf(c0.y, w0.y, acc);
    acc = fmaf(c0.z, w0.z, acc);
    acc = fmaf(c0.w, w0.w, acc);
    acc = fmaf(c1.x, w1.x, acc);
    acc = fmaf(c1.y, w1.y, acc);
    acc = fmaf(c1.z, w1.z, acc);
    acc = fmaf(c1.w, w1.w, acc);
    return warp_reduce_sum(acc);
  };
  const size_t base = static_cast<size_t>(row_p) * top_stride;
  const float* row_wc = wcand + static_cast<size_t>(row_p) * wcand_stride * 256u + (lane << 3);
  int c = wid;
  for (; c + 24 < k_cands; c += 32) {
    const int32_t id0 = top_ids[base + c];
    const int32_t id1 = top_ids[base + c + 8];
    const int32_t id2 = top_ids[base + c + 16];
    const int32_t id3 = top_ids[base + c + 24];
    const float tv0 = top_vals[base + c];
    const float tv1 = top_vals[base + c + 8];
    const float tv2 = top_vals[base + c + 16];
    const float tv3 = top_vals[base + c + 24];
    const float4* p0 = reinterpret_cast<const float4*>(row_wc + static_cast<size_t>(c) * 256u);
    const float4* p1 = reinterpret_cast<const float4*>(row_wc + static_cast<size_t>(c + 8) * 256u);
    const float4* p2 = reinterpret_cast<const float4*>(row_wc + static_cast<size_t>(c + 16) * 256u);
    const float4* p3 = reinterpret_cast<const float4*>(row_wc + static_cast<size_t>(c + 24) * 256u);
    const float4 w0a = __ldg(p0),     w0b = __ldg(p0 + 1);
    const float4 w1a = __ldg(p1),     w1b = __ldg(p1 + 1);
    const float4 w2a = __ldg(p2),     w2b = __ldg(p2 + 1);
    const float4 w3a = __ldg(p3),     w3b = __ldg(p3 + 1);
    const float s0 = dot_pair(w0a, w0b);
    const float s1 = dot_pair(w1a, w1b);
    const float s2 = dot_pair(w2a, w2b);
    const float s3 = dot_pair(w3a, w3b);
    if (lane == 0) {
      s_ids[c]      = id0; s_scores[c]      = st_apply_logit_mask(id0, s0 + tv0, sp.think_mask_flags, sp.think_close_bias, sp.ban_tok_id, row_bmp, vocab_size);
      s_ids[c + 8]  = id1; s_scores[c + 8]  = st_apply_logit_mask(id1, s1 + tv1, sp.think_mask_flags, sp.think_close_bias, sp.ban_tok_id, row_bmp, vocab_size);
      s_ids[c + 16] = id2; s_scores[c + 16] = st_apply_logit_mask(id2, s2 + tv2, sp.think_mask_flags, sp.think_close_bias, sp.ban_tok_id, row_bmp, vocab_size);
      s_ids[c + 24] = id3; s_scores[c + 24] = st_apply_logit_mask(id3, s3 + tv3, sp.think_mask_flags, sp.think_close_bias, sp.ban_tok_id, row_bmp, vocab_size);
    }
  }
  for (; c + 8 < k_cands; c += 16) {
    const int32_t id0 = top_ids[base + c];
    const int32_t id1 = top_ids[base + c + 8];
    const float tv0 = top_vals[base + c];
    const float tv1 = top_vals[base + c + 8];
    const float4* p0 = reinterpret_cast<const float4*>(row_wc + static_cast<size_t>(c) * 256u);
    const float4* p1 = reinterpret_cast<const float4*>(row_wc + static_cast<size_t>(c + 8) * 256u);
    const float4 w0a = __ldg(p0), w0b = __ldg(p0 + 1);
    const float4 w1a = __ldg(p1), w1b = __ldg(p1 + 1);
    const float s0 = dot_pair(w0a, w0b);
    const float s1 = dot_pair(w1a, w1b);
    if (lane == 0) {
      s_ids[c]     = id0; s_scores[c]     = st_apply_logit_mask(id0, s0 + tv0, sp.think_mask_flags, sp.think_close_bias, sp.ban_tok_id, row_bmp, vocab_size);
      s_ids[c + 8] = id1; s_scores[c + 8] = st_apply_logit_mask(id1, s1 + tv1, sp.think_mask_flags, sp.think_close_bias, sp.ban_tok_id, row_bmp, vocab_size);
    }
  }
  if (c < k_cands) {
    const int32_t id0 = top_ids[base + c];
    const float tv0 = top_vals[base + c];
    const float4* p0 = reinterpret_cast<const float4*>(row_wc + static_cast<size_t>(c) * 256u);
    const float s0 = dot_pair(__ldg(p0), __ldg(p0 + 1));
    if (lane == 0) {
      s_ids[c] = id0;
      s_scores[c] = st_apply_logit_mask(id0, s0 + tv0, sp.think_mask_flags, sp.think_close_bias, sp.ban_tok_id, row_bmp, vocab_size);
    }
  }
}

// 4-way/2-way software-pipelined 8-warp codebook scoring helper (exact same math & order per candidate).
static __device__ __forceinline__ void df2_score_cands_8warp(
    const uint16_t* __restrict__ succ_cb,
    const int32_t*  __restrict__ top_ids,
    const float*    __restrict__ top_vals,
    int32_t row_p, int32_t top_stride, int32_t vocab_size, int32_t k_cands,
    const SlotSpecParams& sp, const uint32_t* row_bmp,
    const float4& c0, const float4& c1,
    int wid, int lane,
    int32_t* s_ids, float* s_scores) {
  auto dot_pack = [&](const uint4& pack) -> float {
    float acc = c0.x * bf16_bits_to_fp32(pack.x & 0xFFFFu);
    acc = fmaf(c0.y, bf16_bits_to_fp32(pack.x >> 16),      acc);
    acc = fmaf(c0.z, bf16_bits_to_fp32(pack.y & 0xFFFFu), acc);
    acc = fmaf(c0.w, bf16_bits_to_fp32(pack.y >> 16),      acc);
    acc = fmaf(c1.x, bf16_bits_to_fp32(pack.z & 0xFFFFu), acc);
    acc = fmaf(c1.y, bf16_bits_to_fp32(pack.z >> 16),      acc);
    acc = fmaf(c1.z, bf16_bits_to_fp32(pack.w & 0xFFFFu), acc);
    acc = fmaf(c1.w, bf16_bits_to_fp32(pack.w >> 16),      acc);
    return warp_reduce_sum(acc);
  };
  const size_t base = static_cast<size_t>(row_p) * top_stride;
  int c = wid;
  for (; c + 24 < k_cands; c += 32) {
    const int32_t id0 = top_ids[base + c];
    const int32_t id1 = top_ids[base + c + 8];
    const int32_t id2 = top_ids[base + c + 16];
    const int32_t id3 = top_ids[base + c + 24];
    const float tv0 = top_vals[base + c];
    const float tv1 = top_vals[base + c + 8];
    const float tv2 = top_vals[base + c + 16];
    const float tv3 = top_vals[base + c + 24];
    const int32_t cs0 = (id0 >= 0 && id0 < vocab_size) ? id0 : 0;
    const int32_t cs1 = (id1 >= 0 && id1 < vocab_size) ? id1 : 0;
    const int32_t cs2 = (id2 >= 0 && id2 < vocab_size) ? id2 : 0;
    const int32_t cs3 = (id3 >= 0 && id3 < vocab_size) ? id3 : 0;
    const uint4 p0 = __ldg(reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cs0) * 256) + lane);
    const uint4 p1 = __ldg(reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cs1) * 256) + lane);
    const uint4 p2 = __ldg(reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cs2) * 256) + lane);
    const uint4 p3 = __ldg(reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cs3) * 256) + lane);
    const float s0 = dot_pack(p0);
    const float s1 = dot_pack(p1);
    const float s2 = dot_pack(p2);
    const float s3 = dot_pack(p3);
    if (lane == 0) {
      s_ids[c]      = id0; s_scores[c]      = st_apply_logit_mask(id0, s0 + tv0, sp.think_mask_flags, sp.think_close_bias, sp.ban_tok_id, row_bmp, vocab_size);
      s_ids[c + 8]  = id1; s_scores[c + 8]  = st_apply_logit_mask(id1, s1 + tv1, sp.think_mask_flags, sp.think_close_bias, sp.ban_tok_id, row_bmp, vocab_size);
      s_ids[c + 16] = id2; s_scores[c + 16] = st_apply_logit_mask(id2, s2 + tv2, sp.think_mask_flags, sp.think_close_bias, sp.ban_tok_id, row_bmp, vocab_size);
      s_ids[c + 24] = id3; s_scores[c + 24] = st_apply_logit_mask(id3, s3 + tv3, sp.think_mask_flags, sp.think_close_bias, sp.ban_tok_id, row_bmp, vocab_size);
    }
  }
  for (; c + 8 < k_cands; c += 16) {
    const int32_t id0 = top_ids[base + c];
    const int32_t id1 = top_ids[base + c + 8];
    const float tv0 = top_vals[base + c];
    const float tv1 = top_vals[base + c + 8];
    const int32_t cs0 = (id0 >= 0 && id0 < vocab_size) ? id0 : 0;
    const int32_t cs1 = (id1 >= 0 && id1 < vocab_size) ? id1 : 0;
    const uint4 p0 = __ldg(reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cs0) * 256) + lane);
    const uint4 p1 = __ldg(reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cs1) * 256) + lane);
    const float s0 = dot_pack(p0);
    const float s1 = dot_pack(p1);
    if (lane == 0) {
      s_ids[c]     = id0; s_scores[c]     = st_apply_logit_mask(id0, s0 + tv0, sp.think_mask_flags, sp.think_close_bias, sp.ban_tok_id, row_bmp, vocab_size);
      s_ids[c + 8] = id1; s_scores[c + 8] = st_apply_logit_mask(id1, s1 + tv1, sp.think_mask_flags, sp.think_close_bias, sp.ban_tok_id, row_bmp, vocab_size);
    }
  }
  if (c < k_cands) {
    const int32_t id0 = top_ids[base + c];
    const float tv0 = top_vals[base + c];
    const int32_t cs0 = (id0 >= 0 && id0 < vocab_size) ? id0 : 0;
    const uint4 p0 = __ldg(reinterpret_cast<const uint4*>(succ_cb + static_cast<size_t>(cs0) * 256) + lane);
    const float s0 = dot_pack(p0);
    if (lane == 0) {
      s_ids[c] = id0;
      s_scores[c] = st_apply_logit_mask(id0, s0 + tv0, sp.think_mask_flags, sp.think_close_bias, sp.ban_tok_id, row_bmp, vocab_size);
    }
  }
}

// [v16] Fully warp-parallel 64-element inclusive Hillis-Steele prefix scan (5 shuffles/half, 0 serial loops!).
static __device__ __forceinline__ void df2_warp_prefix_sum64(
    float v0, float v1, int lane, float& p0, float& p1) {
  p0 = v0;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const float up = __shfl_up_sync(0xFFFFFFFFu, p0, off);
    if (lane >= off) p0 += up;
  }
  const float tot0 = __shfl_sync(0xFFFFFFFFu, p0, 31);
  p1 = v1;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const float up = __shfl_up_sync(0xFFFFFFFFu, p1, off);
    if (lane >= off) p1 += up;
  }
  p1 += tot0;
}

// [v16] Warp-0 fully parallel softmax, min_p/top_p truncation, renormalization, and CDF draw!
// Replaces all 4 serial 64-step lane-0 loops with warp allreduce + 5-step warp prefix scans + __ballot_sync!
// Caller MUST be warp 0 (wid == 0, all 32 lanes converged). DF2 is pure proposal q -> strict 0.000000 KL!
static __device__ __forceinline__ void df2_warp0_softmax_sample64(
    float s0, int32_t i0, float s1, int32_t i1, float max_s,
    const SlotSpecParams& sp, float z_ratio, int k_lim,
    int32_t is_neutr, const FastSplineTables& tbl, float& ex, float& tl,
    uint64_t rng_idx, int lane,
    float& pv0, float& pv1, int32_t& chosen_c, float& chosen_p) {
  const float zr_m1 = z_ratio - 1.0f;
  const float log_zr_approx = zr_m1 / (1.0f + 0.5f * zr_m1);
  const float inv_t = (1.0f / sp.temp) / (1.0f + 0.10f * log_zr_approx);

  // All 32 lanes evaluate certified eval_exp_neg in parallel (2 elements/lane instead of 64 serial!).
  pv0 = 0.0f;
  pv1 = 0.0f;
  float ex_w = 0.0f, tl_w = 0.0f;
  if (lane < k_lim && s0 > -1e29f) {
    pv0 = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, fminf(0.0f, (s0 - max_s) * inv_t), &ex_w, &tl_w);
  }
  if (lane + 32 < k_lim && s1 > -1e29f) {
    pv1 = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, fminf(0.0f, (s1 - max_s) * inv_t), &ex_w, &tl_w);
  }
  if (is_neutr && __any_sync(0xFFFFFFFFu, (ex_w != 0.0f) | (tl_w != 0.0f))) {
    const float sx = warp_reduce_sum(ex_w);
    const float st = warp_reduce_sum(tl_w);
    if (lane == 0) { ex += sx; tl += st; }
  }

  // 1. Warp-parallel sum_p (5 shuffles instead of 64 serial iterations)
  const float sum_p = df2_warp_allreduce_sum(pv0 + pv1);
  const float inv_s = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
  pv0 *= inv_s;
  pv1 *= inv_s;

  if (sp.min_p > 0.0f) {
    const float q0 = __shfl_sync(0xFFFFFFFFu, pv0, 0);
    const float mp_thr = sp.min_p * q0;
    const uint32_t fail0 = __ballot_sync(0xFFFFFFFFu, lane >= 1 && lane < k_lim && !(pv0 >= mp_thr));
    const uint32_t fail1 = __ballot_sync(0xFFFFFFFFu, lane + 32 < k_lim && !(pv1 >= mp_thr));
    int keep = k_lim;
    if (fail0) keep = __ffs(fail0) - 1;
    else if (fail1) keep = 32 + __ffs(fail1) - 1;
    if (keep < 1) keep = 1;
    if (lane >= keep) pv0 = 0.0f;
    if (lane + 32 >= keep) pv1 = 0.0f;
  }

  // 2. Warp-parallel top_p prefix scan (zero serial loop!)
  const float top_p_eff = (sp.top_p > 0.0f && sp.top_p <= 1.0f) ? sp.top_p : 1.0f;
  if (top_p_eff < 1.0f) {
    const float top_p_cal = fminf(1.0f, top_p_eff * z_ratio);
    const uint32_t z0 = __ballot_sync(0xFFFFFFFFu, lane < k_lim && pv0 <= 0.0f);
    const uint32_t z1 = __ballot_sync(0xFFFFFFFFu, lane + 32 < k_lim && pv1 <= 0.0f);
    int first_zero = k_lim;
    if (z0) first_zero = __ffs(z0) - 1;
    else if (z1) first_zero = 32 + __ffs(z1) - 1;
    float pref0 = 0.0f, pref1 = 0.0f;
    df2_warp_prefix_sum64((lane < first_zero) ? pv0 : 0.0f, (lane + 32 < first_zero) ? pv1 : 0.0f, lane, pref0, pref1);
    const uint32_t hit0 = __ballot_sync(0xFFFFFFFFu, lane < first_zero && pref0 >= top_p_cal);
    const uint32_t hit1 = __ballot_sync(0xFFFFFFFFu, lane + 32 < first_zero && pref1 >= top_p_cal);
    int keep = first_zero;
    if (hit0) keep = __ffs(hit0);
    else if (hit1) keep = 32 + __ffs(hit1);
    if (keep < 1) keep = 1;
    if (lane >= keep) pv0 = 0.0f;
    if (lane + 32 >= keep) pv1 = 0.0f;
  }

  // 3. Warp-parallel renormalization sum (5 shuffles instead of 64 serial iterations)
  const float s_norm = df2_warp_allreduce_sum(pv0 + pv1);
  const float inv_n = (s_norm > 0.0f) ? (1.0f / s_norm) : 0.0f;
  pv0 *= inv_n;
  pv1 *= inv_n;

  // 4. Warp-parallel CDF draw via inclusive prefix scan + __ballot_sync
  float u = 0.0f;
  if (lane == 0) u = w3_rand_u01(sp.rng_seed, rng_idx);
  u = __shfl_sync(0xFFFFFFFFu, u, 0);
  const uint32_t nz0 = __ballot_sync(0xFFFFFFFFu, lane < k_lim && pv0 <= 0.0f);
  const uint32_t nz1 = __ballot_sync(0xFFFFFFFFu, lane + 32 < k_lim && pv1 <= 0.0f);
  int active_lim = k_lim;
  if (nz0) active_lim = __ffs(nz0) - 1;
  else if (nz1) active_lim = 32 + __ffs(nz1) - 1;
  float cdf0 = 0.0f, cdf1 = 0.0f;
  df2_warp_prefix_sum64((lane < active_lim) ? pv0 : 0.0f, (lane + 32 < active_lim) ? pv1 : 0.0f, lane, cdf0, cdf1);
  const uint32_t h0 = __ballot_sync(0xFFFFFFFFu, lane < active_lim && u <= cdf0);
  const uint32_t h1 = __ballot_sync(0xFFFFFFFFu, lane + 32 < active_lim && u <= cdf1);
  int cc = (active_lim > 0) ? (active_lim - 1) : 0;
  if (h0) cc = __ffs(h0) - 1;
  else if (h1) cc = 32 + __ffs(h1) - 1;
  chosen_c = cc;
  chosen_p = __shfl_sync(0xFFFFFFFFu, (chosen_c < 32) ? pv0 : pv1, chosen_c & 31);
}

__global__ __launch_bounds__(256, 2)
void k_df2_selector_walk_batch_bf16_fast(
    const uint16_t*       __restrict__ pred_cb,
    const uint16_t*       __restrict__ succ_cb,
    const float*          __restrict__ sel_hid,
    const float*          __restrict__ top_vals,
    const int32_t*        __restrict__ top_ids,
    const int32_t*        __restrict__ d_b_anchor_tok,
    const float*          __restrict__ d_b_p_min,
    const SlotSpecParams* __restrict__ slot_params,
    const uint32_t*       __restrict__ grammar_bitmaps,
    int32_t grammar_bitmap_words,
    int32_t grammar_bitmap_cap,
    int32_t vocab_size,
    int32_t B, int32_t draft_k, int32_t top_k, int32_t top_stride,
    int32_t*              __restrict__ d_b_drafts_out,
    int32_t*              __restrict__ d_b_n_valid,
    float*                __restrict__ d_b_draft_q,
    int32_t*              __restrict__ d_b_q_ids,
    float*                __restrict__ d_b_q_probs,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t tree_spec_mode = 0,
    int32_t*              __restrict__ d_b_alt_drafts = nullptr,
    int32_t*              __restrict__ d_b_alt_k = nullptr,
    float*                __restrict__ d_b_alt_draft_q = nullptr,
    int32_t*              __restrict__ d_b_alt_q_ids = nullptr,
    float*                __restrict__ d_b_alt_q_probs = nullptr,
    const float*          __restrict__ d_b_z_ratio_ema = nullptr,
    const float*          __restrict__ d_b_ema_acc = nullptr,
    const uint64_t*       __restrict__ d_l0_router_sig = nullptr,
    int32_t sequoia_flags = 23,
    float coact_lambda = 0.04f,
    int32_t*              __restrict__ d_b_alt1_drafts = nullptr,
    int32_t*              __restrict__ d_b_alt1_k = nullptr,
    int32_t*              __restrict__ d_b_alt2_drafts = nullptr,
    int32_t*              __restrict__ d_b_alt2_k = nullptr,
    int32_t max_tree_branches = 3,
    const int32_t*        __restrict__ d_seed_prefix_toks = nullptr,
    int32_t seed_prefix_k = 0,
    SampledTreeAltQBuf    sampled_alt_q_buf = {},
    const float*          __restrict__ d_b_wcand = nullptr,
    int32_t wcand_stride = 0) {
  const int b = blockIdx.x;
  if (b >= B) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;

  strata_pdl_wait();
  alignas(16) __shared__ SlotSpecParams s_sp;
  if (tid == 0) {
    if (slot_params != nullptr) {
      s_sp = slot_params[b];
    } else {
      s_sp.temp = 0.0f;
      s_sp.top_p = 1.0f;
      s_sp.top_k = 0;
      s_sp.min_p = 0.0f;
      s_sp.rng_seed = 0ULL;
      s_sp.accept_top_k = 0;
      s_sp.accept_margin = 0.0f;
      s_sp.accept_soft = 0.0f;
      s_sp.think_mask_flags = 0;
      s_sp.think_close_bias = 0.0f;
      s_sp.mtp_sample = 1;
      s_sp.ban_tok_id = -1;
      s_sp.grammar_row_base = -1;
      s_sp.slot_max_k = 0;
    }
  }
  __syncthreads();

  int32_t eff_draft_k = draft_k;
  if (s_sp.slot_max_k < 0) eff_draft_k = 0;
  else if (s_sp.slot_max_k > 0 && s_sp.slot_max_k < eff_draft_k) eff_draft_k = s_sp.slot_max_k;
  if (eff_draft_k >= kDf2MaxBlock) eff_draft_k = kDf2MaxBlock - 1;
  if (eff_draft_k <= 0) {
    if (tid == 0) {
      d_b_n_valid[b] = 0;
      if (d_b_alt_k != nullptr) d_b_alt_k[b] = 0;
      if (d_b_alt1_k != nullptr) d_b_alt1_k[b] = 0;
      if (d_b_alt2_k != nullptr) d_b_alt2_k[b] = 0;
    }
    return;
  }

  const float p_min = (d_b_p_min != nullptr) ? d_b_p_min[b] : 0.0f;
  const bool do_sample   = (s_sp.temp > 0.0f && s_sp.mtp_sample != 0);
  const bool use_sequoia = ((sequoia_flags & 1) != 0);
  const bool use_coact   = ((sequoia_flags & 2) != 0 && d_l0_router_sig != nullptr);
  const bool use_w2_zcal = ((sequoia_flags & 4) != 0);
  const bool adapt_s_bkt = ((sequoia_flags & 8) != 0);
  const bool use_multibranch = ((sequoia_flags & 16) != 0 && d_b_alt1_drafts != nullptr && d_b_alt1_k != nullptr);
  const bool seq_cal         = ((sequoia_flags & 32) != 0);
  const bool skip_dedup      = ((sequoia_flags & 64) != 0);
  const bool seq_s12         = ((sequoia_flags & 128) != 0);
  const bool ovl_min_tap1    = ((sequoia_flags & 256) != 0);
  const bool wide_tree_s16   = ((sequoia_flags & 512) != 0);
  const bool wide_tree_s12   = ((sequoia_flags & 1024) != 0);
  const bool use_wcand       = (d_b_wcand != nullptr && wcand_stride > 0);
  int32_t eff_max_branches = 1;
  if (d_b_alt_drafts != nullptr && d_b_alt_k != nullptr) {
    eff_max_branches = 2;
    if (use_multibranch) {
      eff_max_branches = (d_b_alt2_drafts != nullptr && d_b_alt2_k != nullptr && max_tree_branches >= 4) ? 4 : 3;
      if (max_tree_branches < eff_max_branches) eff_max_branches = max_tree_branches;
    }
  }
  const float z_ratio = (do_sample && use_w2_zcal && d_b_z_ratio_ema != nullptr)
                            ? fminf(fmaxf(d_b_z_ratio_ema[b], 1.0f), 4.0f)
                            : 1.0f;
  const float ema_acc = (d_b_ema_acc != nullptr)
                            ? fminf(fmaxf(d_b_ema_acc[b], 0.25f), static_cast<float>(kDf2MaxBlock - 1))
                            : 4.0f;
  const float alpha_ema = fminf(fmaxf(ema_acc / (ema_acc + 1.0f), 0.35f), 0.94f);

  // [v15] Greedy stays strictly at top_k=16 (in-distribution); sampled unlocks full stage2_k (up to 64)
  // even when STRATA_NO_W2_ZCAL=1 disables z_ratio warping!
  const int k_cands_raw = (do_sample && top_stride > top_k) ? top_stride : top_k;
  const int k_cands = (k_cands_raw > kDf2MaxTopK) ? kDf2MaxTopK : k_cands_raw;
  const int d0 = lane << 3;

  alignas(16) __shared__ float   s_cond[256];
  __shared__ float   s_scores[kDf2MaxTopK];
  __shared__ int32_t s_ids[kDf2MaxTopK];
  __shared__ float   s_qprobs[kDf2MaxTopK];
  __shared__ int32_t s_pred;
  __shared__ int32_t s_n_valid;

  __shared__ int32_t s_alt_k;
  __shared__ int32_t s_alt_parent;
  __shared__ int32_t s_alt_toks[3];
  __shared__ int32_t s_alt1_k;
  __shared__ int32_t s_alt1_parent;
  __shared__ int32_t s_alt1_toks[3];
  __shared__ int32_t s_alt2_k;
  __shared__ int32_t s_alt2_parent;
  __shared__ int32_t s_alt2_toks[3];
  __shared__ int32_t s_main_cap;

  __shared__ int32_t             s_pos_tok[kDf2MaxBlock][4];
  __shared__ float               s_pos_prob[kDf2MaxBlock][4];
  __shared__ Df2SequoiaScratch   s_seq_ws;
  __shared__ Df2SequoiaDpScratch s_seq_dws;
  __shared__ Df2SequoiaPlan      s_seq_plan;

  float ex = 0.0f, tl = 0.0f;

  if (tid == 0) {
    const int32_t anchor = d_b_anchor_tok[b];
    s_pred = anchor;
    s_n_valid = eff_draft_k;
    s_alt_k = 0; s_alt_parent = 0; s_alt_toks[0] = 0; s_alt_toks[1] = 0; s_alt_toks[2] = 0;
    s_alt1_k = 0; s_alt1_parent = 0; s_alt1_toks[0] = 0; s_alt1_toks[1] = 0; s_alt1_toks[2] = 0;
    s_alt2_k = 0; s_alt2_parent = 0; s_alt2_toks[0] = 0; s_alt2_toks[1] = 0; s_alt2_toks[2] = 0;
    s_main_cap = eff_draft_k;
  }
  if (tid < kDf2MaxBlock * 4) {
    s_pos_tok[tid >> 2][tid & 3] = -1;
    s_pos_prob[tid >> 2][tid & 3] = 0.0f;
  }
  if (tid < 8) {
    s_seq_dws.ex_pre[tid] = 0.0f;
    s_seq_dws.tl_pre[tid] = 0.0f;
  }
  if (tid >= k_cands && tid < kDf2MaxTopK) {
    s_scores[tid] = -1e30f;
    s_ids[tid] = 0x7FFFFFFF;
  }
  __syncthreads();

  // Parallel sampled F_{-1}-measurable Sequoia pre-walk (8 warps in 1 wave!).
  // [v15] When seq_cal==true: scans full k_cands (up to 64), applies real top_k/min_p/top_p truncation,
  // drops z_ratio dampening, and drops the 0.45*alpha_ema linear-survival bias!
  if (do_sample && use_sequoia && tree_spec_mode > 0 && B == 1 &&
      d_b_alt_drafts != nullptr && d_b_alt_k != nullptr && eff_draft_k >= 3) {
    const float inv_t_m = 1.0f / s_sp.temp;
    const int k_scan = seq_cal ? k_cands : ((k_cands < 16) ? k_cands : 16);

    for (int i = wid; i < eff_draft_k; i += 8) {
      const int rp = b * draft_k + i;
      const size_t base = static_cast<size_t>(rp) * top_stride;
      float top_p[4] = {0.f, 0.f, 0.f, 0.f};
      int32_t top_id[4] = {-1, -1, -1, -1};

      if (seq_cal) {
        int32_t i0 = (lane < k_scan) ? top_ids[base + lane] : 0x7FFFFFFF;
        float   s0 = (lane < k_scan)
            ? st_apply_logit_mask(i0, top_vals[base + lane], s_sp.think_mask_flags, s_sp.think_close_bias, s_sp.ban_tok_id, nullptr, vocab_size)
            : -1e30f;
        int32_t i1 = (lane + 32 < k_scan) ? top_ids[base + lane + 32] : 0x7FFFFFFF;
        float   s1 = (lane + 32 < k_scan)
            ? st_apply_logit_mask(i1, top_vals[base + lane + 32], s_sp.think_mask_flags, s_sp.think_close_bias, s_sp.ban_tok_id, nullptr, vocab_size)
            : -1e30f;
        if (!skip_dedup) {
          for (int p0 = 0; p0 < k_scan; ++p0) {
            const int32_t peer_id = __shfl_sync(0xFFFFFFFFu, (p0 < 32) ? i0 : i1, p0 & 31);
            if (lane < k_scan && p0 < lane && peer_id == i0) s0 = -1e30f;
            if (lane + 32 < k_scan && p0 < (lane + 32) && peer_id == i1) s1 = -1e30f;
          }
        }
        if (k_scan <= 16) df2_warp0_bitonic_sort16(s0, i0, lane);
        else              df2_warp0_bitonic_sort64(s0, i0, s1, i1, lane);

        const int k_lim = (s_sp.top_k > 0 && s_sp.top_k < k_scan) ? s_sp.top_k : k_scan;
        const float max_l0 = __shfl_sync(0xFFFFFFFFu, s0, 0);
        float pv0 = 0.0f, pv1 = 0.0f;
        if (max_l0 > -1e29f) {
          float ex_c = 0.0f, tl_c = 0.0f;
          if (lane < k_lim && s0 > -1e29f) {
            pv0 = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, fminf(0.0f, (s0 - max_l0) * inv_t_m), &ex_c, &tl_c);
          }
          if (k_scan > 16 && lane + 32 < k_lim && s1 > -1e29f) {
            pv1 = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, fminf(0.0f, (s1 - max_l0) * inv_t_m), &ex_c, &tl_c);
          }
          if (is_neutr && __any_sync(0xFFFFFFFFu, (ex_c != 0.0f) | (tl_c != 0.0f))) {
            const float sx = warp_reduce_sum(ex_c);
            const float st = warp_reduce_sum(tl_c);
            if (lane == 0) { s_seq_dws.ex_pre[wid] += sx; s_seq_dws.tl_pre[wid] += st; }
          }
          const float sum_p = df2_warp_allreduce_sum(pv0 + pv1);
          const float inv_s = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
          pv0 *= inv_s;
          pv1 *= inv_s;

          if (s_sp.min_p > 0.0f) {
            const float q0_m = __shfl_sync(0xFFFFFFFFu, pv0, 0);
            const float mp_thr = s_sp.min_p * q0_m;
            const uint32_t fail0 = __ballot_sync(0xFFFFFFFFu, lane >= 1 && lane < k_lim && !(pv0 >= mp_thr));
            const uint32_t fail1 = (k_scan > 16) ? __ballot_sync(0xFFFFFFFFu, lane + 32 < k_lim && !(pv1 >= mp_thr)) : 0u;
            int keep = k_lim;
            if (fail0) keep = __ffs(fail0) - 1;
            else if (fail1) keep = 32 + __ffs(fail1) - 1;
            if (keep < 1) keep = 1;
            if (lane >= keep) pv0 = 0.0f;
            if (lane + 32 >= keep) pv1 = 0.0f;
          }
          const float top_p_eff = (s_sp.top_p > 0.0f && s_sp.top_p <= 1.0f) ? s_sp.top_p : 1.0f;
          if (top_p_eff < 1.0f) {
            const uint32_t z0 = __ballot_sync(0xFFFFFFFFu, lane < k_lim && pv0 <= 0.0f);
            const uint32_t z1 = (k_scan > 16) ? __ballot_sync(0xFFFFFFFFu, lane + 32 < k_lim && pv1 <= 0.0f) : 0u;
            int first_zero = k_lim;
            if (z0) first_zero = __ffs(z0) - 1;
            else if (z1) first_zero = 32 + __ffs(z1) - 1;
            float pref0 = 0.0f, pref1 = 0.0f;
            df2_warp_prefix_sum64((lane < first_zero) ? pv0 : 0.0f,
                                  (k_scan > 16 && lane + 32 < first_zero) ? pv1 : 0.0f, lane, pref0, pref1);
            const uint32_t hit0 = __ballot_sync(0xFFFFFFFFu, lane < first_zero && pref0 >= top_p_eff);
            const uint32_t hit1 = (k_scan > 16) ? __ballot_sync(0xFFFFFFFFu, lane + 32 < first_zero && pref1 >= top_p_eff) : 0u;
            int keep = first_zero;
            if (hit0) keep = __ffs(hit0);
            else if (hit1) keep = 32 + __ffs(hit1);
            if (keep < 1) keep = 1;
            if (lane >= keep) pv0 = 0.0f;
            if (lane + 32 >= keep) pv1 = 0.0f;
          }
          const float s_norm = df2_warp_allreduce_sum(pv0 + pv1);
          const float inv_n = (s_norm > 0.0f) ? (1.0f / s_norm) : 0.0f;
          pv0 *= inv_n;
          pv1 *= inv_n;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          const float sr = __shfl_sync(0xFFFFFFFFu, s0, r);
          const int32_t ir = __shfl_sync(0xFFFFFFFFu, i0, r);
          const float pr = __shfl_sync(0xFFFFFFFFu, pv0, r);
          top_id[r] = (sr > -1e29f && pr > 0.0f) ? ir : -1;
          top_p[r]  = (sr > -1e29f) ? pr : 0.0f;
        }
      } else {
        int32_t cid = -1;
        float lv = -1e30f;
        if (lane < k_scan) {
          cid = top_ids[base + lane];
          lv = st_apply_logit_mask(cid, top_vals[base + lane],
                                   s_sp.think_mask_flags, s_sp.think_close_bias, s_sp.ban_tok_id, nullptr, vocab_size);
        }
        if (!skip_dedup) {
          for (int p0 = 0; p0 < k_scan; ++p0) {
            const int32_t peer_id = __shfl_sync(0xFFFFFFFFu, cid, p0);
            if (lane < k_scan && p0 < lane && peer_id == cid) lv = -1e30f;
          }
        }

        float rem_lv = (lane < k_scan) ? lv : -1e30f;
        float   top_l[4];
        int32_t top_lane[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          float bv = rem_lv;
          int32_t bi_lane = (lane < k_scan) ? lane : 999;
          int32_t bid = (lane < k_scan) ? cid : -1;
          #pragma unroll
          for (int off = 8; off > 0; off >>= 1) {
            const float pv = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t pl = __shfl_xor_sync(0xFFFFFFFFu, bi_lane, off);
            const int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
            if (pv > bv || (pv == bv && pl < bi_lane)) { bv = pv; bi_lane = pl; bid = pi; }
          }
          if (bv > -1e30f && bi_lane < k_scan) {
            top_l[r] = bv;
            top_id[r] = bid;
            top_lane[r] = bi_lane;
            if (lane == bi_lane) rem_lv = -1e30f;
          } else {
            top_l[r] = -1e30f;
            top_id[r] = -1;
            top_lane[r] = -1;
          }
        }

        float pv_c = 0.0f;
        float ex_c = 0.0f, tl_c = 0.0f;
        if (top_l[0] > -1e29f && lane < k_scan && lv > -1e29f) {
          pv_c = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, fminf(0.0f, (lv - top_l[0]) * inv_t_m), &ex_c, &tl_c);
        }
        float ex_t = ex_c, tl_t = tl_c;
        if (lane == top_lane[0] || lane == top_lane[1] || lane == top_lane[2] || lane == top_lane[3]) {
          if (lv > -1e29f) { ex_t += ex_c; tl_t += tl_c; }
        }
        if (is_neutr && __any_sync(0xFFFFFFFFu, (ex_t != 0.0f) | (tl_t != 0.0f))) {
          const float sx = warp_reduce_sum(ex_t);
          const float st = warp_reduce_sum(tl_t);
          if (lane == 0) { s_seq_dws.ex_pre[wid] += sx; s_seq_dws.tl_pre[wid] += st; }
        }

        float z_m = 0.0f;
        const float max_l0 = __shfl_sync(0xFFFFFFFFu, top_l[0], 0);
        if (max_l0 > -1e29f) {
          for (int c = 0; c < k_scan; ++c) {
            const float pc = __shfl_sync(0xFFFFFFFFu, pv_c, c);
            if (lane == 0) z_m += pc;
          }
        }
        const float inv_zm = (z_m > 0.0f) ? (1.0f / (z_m * z_ratio)) : 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int tl_idx = (top_lane[r] >= 0) ? top_lane[r] : 0;
          const float pr = __shfl_sync(0xFFFFFFFFu, pv_c, tl_idx);
          top_p[r] = (top_l[r] > -1e29f) ? (pr * inv_zm) : 0.0f;
        }
      }
      if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          s_pos_tok[i][r] = top_id[r];
          s_pos_prob[i][r] = top_p[r];
        }
        const float p_acc_i = seq_cal
            ? fminf(fmaxf(top_p[0] + top_p[1], 0.08f), 0.96f)
            : fminf(fmaxf(0.55f * (top_p[0] + top_p[1]) + 0.45f * alpha_ema, 0.15f), 0.96f);
        s_seq_ws.p_step[i] = p_acc_i;
        s_seq_ws.sig_pfx[i + 1] =
            (use_coact && top_id[0] >= 0 && top_id[0] < vocab_size) ? __ldg(d_l0_router_sig + top_id[0]) : 0ULL;
      }
    }
    __syncthreads();

    if (tid == 0 && is_neutr) {
      for (int w = 0; w < 8; ++w) {
        ex += s_seq_dws.ex_pre[w];
        tl += s_seq_dws.tl_pre[w];
      }
    }

    if (eff_max_branches >= 2) {
      // [v16] Route ALL sampled eff_max_branches >= 2 through df2_sequoia_solve_tree4_fast
      // so seq_s12 + bucket-cost-aware lm selection work on BOTH K=7 and K=15 (2..4 branches)!
      df2_sequoia_solve_tree4_fast(
          eff_draft_k, eff_draft_k, s_pos_tok, s_pos_prob, alpha_ema, d_b_anchor_tok[b],
          use_coact ? d_l0_router_sig : nullptr, vocab_size,
          tree_spec_mode, adapt_s_bkt, eff_max_branches, coact_lambda,
          &s_seq_ws, &s_seq_dws, &s_seq_plan, /*is_sampled_mode=*/true, /*seq_cal=*/seq_cal,
          /*seq_s12=*/seq_s12, /*ovl_min_tap1=*/ovl_min_tap1,
          /*wide_tree_s16=*/wide_tree_s16, /*wide_tree_s12=*/wide_tree_s12);
      if (tid == 0) {
        const Df2SequoiaPlan& plan = s_seq_plan;
        if (plan.lm > 0 && plan.lm < s_main_cap) {
          s_main_cap = plan.lm;
          if (s_n_valid > plan.lm) s_n_valid = plan.lm;
        }
        if (plan.n_alt >= 1) {
          s_alt_k       = plan.ak[0];
          s_alt_parent  = plan.tap[0];
          s_alt1_k      = (plan.n_alt >= 2) ? plan.ak[1]  : 0;
          s_alt1_parent = (plan.n_alt >= 2) ? plan.tap[1] : 0;
          s_alt2_k      = (plan.n_alt >= 3) ? plan.ak[2]  : 0;
          s_alt2_parent = (plan.n_alt >= 3) ? plan.tap[2] : 0;
        }
      }
    } else if (tid == 0) {
      const int32_t anchor = d_b_anchor_tok[b];
      float*    p_step   = s_seq_ws.p_step;
      float*    surv     = s_seq_ws.surv;
      uint64_t* sig_pfx  = s_seq_ws.sig_pfx;
      float*    main_val = s_seq_ws.main_val;
      surv[0] = 1.0f;
      sig_pfx[0] = (use_coact && anchor >= 0 && anchor < vocab_size) ? __ldg(d_l0_router_sig + anchor) : 0ULL;
      for (int i = 0; i < eff_draft_k; ++i) {
        surv[i + 1] = surv[i] * p_step[i];
        sig_pfx[i + 1] = sig_pfx[i] | sig_pfx[i + 1];
      }
      main_val[0] = 1.0f;
      for (int l = 1; l <= eff_draft_k; ++l) main_val[l] = main_val[l - 1] + surv[l];

      const int max_ak = (tree_spec_mode >= 3 && eff_draft_k >= 5) ? 3 : ((tree_spec_mode >= 2 && eff_draft_k >= 4) ? 2 : 1);
      int32_t best_lm = eff_draft_k;
      int32_t best_ak = 0;
      int32_t best_tap = 0;
      float best_obj = main_val[eff_draft_k];

      for (int ak = 1; ak <= max_ak; ++ak) {
        const int lm = eff_draft_k - ak;
        if (lm < 1) continue;
        const int tap_hi = (tree_spec_mode >= 3) ? min(lm - 1, eff_draft_k - ak) : 0;
        const uint64_t main_u = sig_pfx[lm];
        for (int tap = 0; tap <= tap_hi; ++tap) {
          const float p_s1 = s_pos_prob[tap][1];
          const float p_s2 = s_pos_prob[tap][2];
          if (p_s1 < 0.10f) continue;
          const float p_alt_hit = fminf(1.0f - s_pos_prob[tap][0], p_s1 * (1.0f + 0.35f * s_pos_prob[tap][0]));
          const float a1 = (ak >= 2 && tap + 1 < eff_draft_k)
              ? (seq_cal ? fminf(fmaxf(p_step[tap + 1], 0.08f), 0.90f)
                         : fminf(fmaxf(0.55f * p_step[tap + 1] + 0.45f * alpha_ema, 0.15f), 0.90f))
              : 0.0f;
          const float a2 = (ak >= 3 && tap + 2 < eff_draft_k)
              ? (seq_cal ? fminf(fmaxf(p_step[tap + 2], 0.08f), 0.90f)
                         : fminf(fmaxf(0.55f * p_step[tap + 2] + 0.45f * alpha_ema, 0.15f), 0.90f))
              : 0.0f;
          const float alt_gain = surv[tap] * p_alt_hit * (1.0f + (ak >= 2 ? a1 : 0.0f) + (ak >= 3 ? (a1 * a2) : 0.0f));
          float nov = 0.0f;
          if (use_coact) {
            const float n1 = df2_coact_novelty(d_l0_router_sig, vocab_size, s_pos_tok[tap][1], main_u);
            const float n2 = (p_s2 >= 0.08f) ? df2_coact_novelty(d_l0_router_sig, vocab_size, s_pos_tok[tap][2], main_u) : n1;
            nov = fminf(n1, n2);
          }
          const float obj = (main_val[lm] + alt_gain) / (1.0f + coact_lambda * nov);
          if (obj > best_obj + 0.015f) {
            best_obj = obj;
            best_lm = lm;
            best_ak = ak;
            best_tap = tap;
          }
        }
      }
      if (best_ak > 0) {
        s_alt_k = best_ak;
        s_alt_parent = best_tap;
        s_main_cap = best_lm;
        if (s_n_valid > best_lm) s_n_valid = best_lm;
      }
    }
    __syncthreads();
  }

  for (int i = 0; i < eff_draft_k; ++i) {
    if (i >= s_main_cap) break;
    const int row_p = b * draft_k + i;
    const int32_t pred_safe = (s_pred >= 0 && s_pred < vocab_size) ? s_pred : 0;
    float4 c0, c1;
    if (use_wcand) {
      // [v17.3] Direct 128-bit uint4 load of pred_cb[pred_safe] into registers (0 s_cond, -1 CTA barrier/step!)
      const uint4 pp = __ldg(reinterpret_cast<const uint4*>(pred_cb + static_cast<size_t>(pred_safe) * 256u) + lane);
      c0 = make_float4(bf16_bits_to_fp32(pp.x & 0xFFFFu), bf16_bits_to_fp32(pp.x >> 16),
                       bf16_bits_to_fp32(pp.y & 0xFFFFu), bf16_bits_to_fp32(pp.y >> 16));
      c1 = make_float4(bf16_bits_to_fp32(pp.z & 0xFFFFu), bf16_bits_to_fp32(pp.z >> 16),
                       bf16_bits_to_fp32(pp.w & 0xFFFFu), bf16_bits_to_fp32(pp.w >> 16));
#if defined(__CUDA_ARCH__) && !defined(STRATA_HIP_AMD)
      if (wid < 2 && lane < 4 && (i + 1 < s_main_cap) && (wid < k_cands)) {
        const int32_t pf_tok = __ldg(top_ids + static_cast<size_t>(row_p) * top_stride + wid);
        if (pf_tok >= 0 && pf_tok < vocab_size) {
          const uint16_t* pf_ptr = pred_cb + static_cast<size_t>(pf_tok) * 256 + (lane << 6);
          asm volatile("prefetch.global.L1 [%0];" :: "l"(pf_ptr));
        }
      }
#endif
    } else {
      const float pv = bf16_bits_to_fp32(__ldg(pred_cb + static_cast<size_t>(pred_safe) * 256 + tid));
      s_cond[tid] = pv * sel_hid[static_cast<size_t>(row_p) * 256 + tid];
#if defined(__CUDA_ARCH__) && !defined(STRATA_HIP_AMD)
      // [v16] Prefetch pred_cb[top_ids[row_p, 0..1]] into L1 while scoring position i so next step hits L1!
      if (wid < 2 && lane < 4 && (i + 1 < s_main_cap) && (wid < k_cands)) {
        const int32_t pf_tok = __ldg(top_ids + static_cast<size_t>(row_p) * top_stride + wid);
        if (pf_tok >= 0 && pf_tok < vocab_size) {
          const uint16_t* pf_ptr = pred_cb + static_cast<size_t>(pf_tok) * 256 + (lane << 6);
          asm volatile("prefetch.global.L1 [%0];" :: "l"(pf_ptr));
        }
      }
#endif
      __syncthreads();
      c0 = *reinterpret_cast<const float4*>(s_cond + d0);
      c1 = *reinterpret_cast<const float4*>(s_cond + d0 + 4);
    }

    const uint32_t* row_bmp = nullptr;
    if (i == 0 && grammar_bitmaps != nullptr && s_sp.grammar_row_base >= 0 && grammar_bitmap_words > 0) {
      const int32_t bmp_row = s_sp.grammar_row_base + i;
      if (bmp_row >= 0 && bmp_row < grammar_bitmap_cap) {
        row_bmp = grammar_bitmaps + static_cast<size_t>(bmp_row) * grammar_bitmap_words;
      }
    }

    if (use_wcand) {
      df2_score_cands_8warp_wcand(d_b_wcand, wcand_stride, top_ids, top_vals, row_p, top_stride, vocab_size, k_cands,
                                  s_sp, row_bmp, c0, c1, wid, lane, s_ids, s_scores);
    } else {
      df2_score_cands_8warp(succ_cb, top_ids, top_vals, row_p, top_stride, vocab_size, k_cands,
                            s_sp, row_bmp, c0, c1, wid, lane, s_ids, s_scores);
    }
    __syncthreads();

    if (!skip_dedup) {
      if (tid < k_cands) {
        const int32_t my_id = s_ids[tid];
        for (int prev = 0; prev < tid; ++prev) {
          if (s_ids[prev] == my_id) { s_scores[tid] = -1e30f; break; }
        }
      } else if (tid < kDf2MaxTopK) {
        s_scores[tid] = -1e30f;
        s_ids[tid] = 0x7FFFFFFF;
      }
      __syncthreads();
    }

    // Warp-0 handles entire sort (0 barriers!) + parallel eval_exp_neg + coalesced q writes!
    if (wid == 0) {
      const size_t out_slot = static_cast<size_t>(b) * kDf2MaxBlock + static_cast<size_t>(i);
      int32_t* q_ids_dst   = d_b_q_ids   + out_slot * kDf2MaxTopK;
      float*   q_probs_dst = d_b_q_probs + out_slot * kDf2MaxTopK;

      if (!do_sample) {
        // [v17.3] 0-barrier warp-0 bitonic sort16/64 + parallel warp_allreduce_sum (eliminates lane-0 serial sort & 16-step shuffle loop!)
        float s0 = (lane < k_cands) ? s_scores[lane] : -1e30f;
        int32_t i0 = (lane < k_cands) ? s_ids[lane] : 0x7FFFFFFF;
        float s1 = (k_cands > 16 && lane + 32 < k_cands) ? s_scores[lane + 32] : -1e30f;
        int32_t i1 = (k_cands > 16 && lane + 32 < k_cands) ? s_ids[lane + 32] : 0x7FFFFFFF;
        if (k_cands <= 16) df2_warp0_bitonic_sort16(s0, i0, lane);
        else               df2_warp0_bitonic_sort64(s0, i0, s1, i1, lane);

        const float best_s   = __shfl_sync(0xFFFFFFFFu, s0, 0);
        const int32_t best_id = __shfl_sync(0xFFFFFFFFu, i0, 0);
        const float sec_s    = __shfl_sync(0xFFFFFFFFu, s0, 1);
        const int32_t sec_id = __shfl_sync(0xFFFFFFFFu, i0, 1);
        const float trd_s    = __shfl_sync(0xFFFFFFFFu, s0, 2);
        const int32_t trd_id = __shfl_sync(0xFFFFFFFFu, i0, 2);
        const float fth_s    = __shfl_sync(0xFFFFFFFFu, s0, 3);
        const int32_t fth_id = __shfl_sync(0xFFFFFFFFu, i0, 3);
        const bool sec_ok = (k_cands >= 2 && sec_s > -1e29f);
        const bool trd_ok = (k_cands >= 3 && trd_s > -1e29f);
        const bool fth_ok = (k_cands >= 4 && fth_s > -1e29f);

        if (best_s <= -1e29f) {
          if (lane == 0) {
            if (s_n_valid > i) s_n_valid = i;
            d_b_drafts_out[out_slot] = 0;
            d_b_draft_q[out_slot] = 1.0f;
            s_pred = 0;
          }
          q_ids_dst[lane]       = (lane == 0) ? 0 : -1;
          q_probs_dst[lane]     = (lane == 0) ? 1.0f : 0.0f;
          q_ids_dst[lane + 32]  = -1;
          q_probs_dst[lane + 32] = 0.0f;
        } else {
          float p1_val = 1.0f, p2_val = 0.0f, p3_val = 0.0f, p4_val = 0.0f;
          const bool need_probs = (p_min > 0.0f || (tree_spec_mode > 0 && B == 1 && d_b_alt_drafts != nullptr && d_b_alt_k != nullptr));
          if (need_probs) {
            float ev0 = 0.0f, ev1 = 0.0f;
            float ex_w = 0.0f, tl_w = 0.0f;
            if (lane < k_cands && s0 > -1e29f) {
              float ex0 = 0.0f, tl0 = 0.0f;
              ev0 = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, fminf(0.0f, s0 - best_s), &ex0, &tl0);
              ex_w += ex0; tl_w += tl0;
            }
            if (k_cands > 16 && lane + 32 < k_cands && s1 > -1e29f) {
              float ex1 = 0.0f, tl1 = 0.0f;
              ev1 = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, fminf(0.0f, s1 - best_s), &ex1, &tl1);
              ex_w += ex1; tl_w += tl1;
            }
            if (is_neutr && __any_sync(0xFFFFFFFFu, (ex_w != 0.0f) | (tl_w != 0.0f))) {
              const float sx = warp_reduce_sum(ex_w);
              const float st = warp_reduce_sum(tl_w);
              if (lane == 0) { ex += sx; tl += st; }
            }
            const float ex_sum = df2_warp_allreduce_sum(ev0 + ev1);
            const float inv_ex = 1.0f / fmaxf(ex_sum, 1.0f);
            const float e2 = __shfl_sync(0xFFFFFFFFu, ev0, 1);
            const float e3 = __shfl_sync(0xFFFFFFFFu, ev0, 2);
            const float e4 = __shfl_sync(0xFFFFFFFFu, ev0, 3);
            if (lane == 0) {
              p1_val = inv_ex;
              p2_val = sec_ok ? (e2 * inv_ex) : 0.0f;
              p3_val = trd_ok ? (e3 * inv_ex) : 0.0f;
              p4_val = fth_ok ? (e4 * inv_ex) : 0.0f;
            }
          }
          int32_t chosen_bc = 0;
          int32_t r2_bc = -1;
          float p1_bc = 1.0f;
          float p2_bc = 0.0f;
          const bool export_greedy_top2 = (s_sp.temp <= 0.0f && need_probs);
          if (lane == 0) {
            if (need_probs) {
              s_pos_tok[i][0] = best_id; s_pos_prob[i][0] = p1_val;
              s_pos_tok[i][1] = sec_ok ? sec_id : -1; s_pos_prob[i][1] = p2_val;
              s_pos_tok[i][2] = trd_ok ? trd_id : -1; s_pos_prob[i][2] = p3_val;
              s_pos_tok[i][3] = fth_ok ? fth_id : -1; s_pos_prob[i][3] = p4_val;

              if (p_min > 0.0f && s_n_valid == eff_draft_k && p1_val < p_min &&
                  !(d_seed_prefix_toks != nullptr && b == 0 && i < seed_prefix_k)) {
                s_n_valid = i;
              }
              if (!use_sequoia && tree_spec_mode > 0 && B == 1 && s_alt_k == 0 &&
                  d_b_alt_drafts != nullptr && d_b_alt_k != nullptr && i < s_n_valid &&
                  ((i == 0 && eff_draft_k >= 3) || (tree_spec_mode >= 3 && i <= 2 && (eff_draft_k - i) >= 3))) {
                if (sec_ok) {
                  const bool split_ok = (i == 0) ? (p1_val < 0.65f && p2_val >= 0.18f) : (p1_val < 0.45f && p2_val >= 0.28f);
                  if (split_ok) {
                    const int32_t ak = (tree_spec_mode >= 2 && (eff_draft_k - i) >= 4) ? 2 : 1;
                    s_alt_k = ak;
                    s_alt_parent = i;
                    s_alt_toks[0] = sec_id;
                    s_main_cap = eff_draft_k - ak;
                    if (s_n_valid > s_main_cap) s_n_valid = s_main_cap;
                  }
                }
              }
            }
            const int32_t chosen =
                (d_seed_prefix_toks != nullptr && b == 0 && i < seed_prefix_k)
                    ? d_seed_prefix_toks[i]
                    : best_id;
            chosen_bc = chosen;
            r2_bc = sec_ok ? sec_id : -1;
            p1_bc = p1_val;
            p2_bc = sec_ok ? p2_val : 0.0f;
            d_b_drafts_out[out_slot] = chosen;
            d_b_draft_q[out_slot] = export_greedy_top2 ? p1_val : 1.0f;
            s_pred = chosen;
          }
          chosen_bc = __shfl_sync(0xFFFFFFFFu, chosen_bc, 0);
          r2_bc     = __shfl_sync(0xFFFFFFFFu, r2_bc,     0);
          p1_bc     = __shfl_sync(0xFFFFFFFFu, p1_bc,     0);
          p2_bc     = __shfl_sync(0xFFFFFFFFu, p2_bc,     0);
          q_ids_dst[lane]        = (lane == 0) ? chosen_bc : ((lane == 1 && export_greedy_top2) ? r2_bc : -1);
          q_probs_dst[lane]      = (lane == 0) ? (export_greedy_top2 ? p1_bc : 1.0f) : ((lane == 1 && export_greedy_top2) ? p2_bc : 0.0f);
          q_ids_dst[lane + 32]   = -1;
          q_probs_dst[lane + 32] = 0.0f;
        }
      } else {
        // Sampled draft: 0-barrier warp-0 register bitonic sort + parallel eval_exp_neg + coalesced stores!
        float s0 = (lane < k_cands) ? s_scores[lane] : -1e30f;
        int32_t i0 = (lane < k_cands) ? s_ids[lane] : 0x7FFFFFFF;
        float s1 = (k_cands > 16 && lane + 32 < k_cands) ? s_scores[lane + 32] : -1e30f;
        int32_t i1 = (k_cands > 16 && lane + 32 < k_cands) ? s_ids[lane + 32] : 0x7FFFFFFF;
        if (k_cands <= 16) df2_warp0_bitonic_sort16(s0, i0, lane);
        else               df2_warp0_bitonic_sort64(s0, i0, s1, i1, lane);
        const float max_s = __shfl_sync(0xFFFFFFFFu, s0, 0);
        const bool is_seeded_pfx = (d_seed_prefix_toks != nullptr && b == 0 && i < seed_prefix_k);

        if (max_s <= -1e29f) {
          int32_t fb_tok = 0;
          if (lane == 0) {
            if (!is_seeded_pfx && s_n_valid > i) s_n_valid = i;
            fb_tok = is_seeded_pfx ? d_seed_prefix_toks[i] : 0;
            d_b_drafts_out[out_slot] = fb_tok;
            d_b_draft_q[out_slot] = 1.0f;
            s_pred = fb_tok;
          }
          fb_tok = __shfl_sync(0xFFFFFFFFu, fb_tok, 0);
          q_ids_dst[lane]        = (lane == 0) ? fb_tok : -1;
          q_probs_dst[lane]      = (lane == 0) ? 1.0f : 0.0f;
          q_ids_dst[lane + 32]   = -1;
          q_probs_dst[lane + 32] = 0.0f;
        } else {
          const int k_lim = (s_sp.top_k > 0 && s_sp.top_k < k_cands) ? s_sp.top_k : k_cands;
          float pv0 = 0.0f, pv1 = 0.0f, chosen_p = 0.0f;
          int32_t chosen_c = 0;
          const uint64_t rng_idx = static_cast<uint64_t>(b) * 64ULL + static_cast<uint64_t>(i) + 1024ULL;
          df2_warp0_softmax_sample64(
              s0, i0, s1, i1, max_s, s_sp, z_ratio, k_lim,
              is_neutr, tbl, ex, tl, rng_idx, lane, pv0, pv1, chosen_c, chosen_p);

          s_ids[lane] = i0;
          s_ids[lane + 32] = i1;
          s_qprobs[lane] = pv0;
          s_qprobs[lane + 32] = pv1;
          __syncwarp();

          if (lane == 0) {
            const float q0 = s_qprobs[0];
            if (p_min > 0.0f && s_n_valid == s_main_cap && q0 < p_min && !is_seeded_pfx) {
              s_n_valid = i;
            }
            if (use_sequoia && s_alt_k > 0 && s_n_valid <= s_alt_parent) {
              s_alt_k = 0; s_alt1_k = 0; s_alt2_k = 0;
            }
            if (use_sequoia && s_alt1_k > 0 && s_n_valid <= s_alt1_parent) {
              s_alt1_k = 0; s_alt2_k = 0;
            }
            if (use_sequoia && s_alt2_k > 0 && s_n_valid <= s_alt2_parent) {
              s_alt2_k = 0;
            }

            bool armed_tree_s = false;
            if (!use_sequoia) {
              const bool can_tree_s =
                  (tree_spec_mode > 0 && B == 1 && s_alt_k == 0 && d_b_alt_drafts != nullptr && d_b_alt_k != nullptr &&
                   ((!ovl_min_tap1 && i == 0 && eff_draft_k >= 3) ||
                    (tree_spec_mode >= 3 && i >= (ovl_min_tap1 ? 1 : 0) && i <= 2 && (eff_draft_k - i) >= 3 && i < s_n_valid)));
              if (can_tree_s && i < s_n_valid && k_lim >= 2 && s_qprobs[1] >= 0.12f) {
                const bool split_ok = (i == 0) ? (q0 < 0.72f) : (q0 < 0.55f && s_qprobs[1] >= 0.22f);
                if (split_ok) {
                  const int32_t ak = (tree_spec_mode >= 2 && (eff_draft_k - i) >= 4) ? 2 : 1;
                  s_alt_k = ak;
                  s_alt_parent = i;
                  s_main_cap = eff_draft_k - ak;
                  if (s_n_valid > s_main_cap) s_n_valid = s_main_cap;
                  armed_tree_s = true;
                }
              }
            }

            const int32_t chosen = is_seeded_pfx ? d_seed_prefix_toks[i] : s_ids[chosen_c];
            const bool need_alt_root =
                armed_tree_s ||
                (use_sequoia && ((s_alt_k > 0 && i == s_alt_parent) ||
                                 (s_alt1_k > 0 && i == s_alt1_parent) ||
                                 (s_alt2_k > 0 && i == s_alt2_parent)));
            if (need_alt_root) {
              uint64_t main_u = 0ULL;
              if (use_coact) {
                const int32_t anc_t = d_b_anchor_tok[b];
                if (anc_t >= 0 && anc_t < vocab_size) main_u |= __ldg(d_l0_router_sig + anc_t);
                if (chosen >= 0 && chosen < vocab_size) main_u |= __ldg(d_l0_router_sig + chosen);
                for (int p0 = 0; p0 < i; ++p0) {
                  const int32_t pt = d_b_drafts_out[static_cast<size_t>(b) * kDf2MaxBlock + p0];
                  if (pt >= 0 && pt < vocab_size) main_u |= __ldg(d_l0_router_sig + pt);
                }
              }
              const int alt_scan_max = (eff_max_branches >= 4) ? 5 : ((eff_max_branches >= 3) ? 4 : 3);
              const int alt_scan = (k_lim < alt_scan_max) ? k_lim : alt_scan_max;
              for (int q = 0; q < 3; ++q) {
                const bool q_active = (q == 0) ? (armed_tree_s || (use_sequoia && s_alt_k > 0 && i == s_alt_parent))
                                               : ((q == 1) ? (use_sequoia && s_alt1_k > 0 && i == s_alt1_parent)
                                                           : (use_sequoia && s_alt2_k > 0 && i == s_alt2_parent));
                if (!q_active) continue;
                int best_alt_c = -1;
                float best_alt_sc = -1.0f;
                for (int c = 0; c < alt_scan; ++c) {
                  if (c == chosen_c || s_ids[c] == chosen || s_qprobs[c] <= 0.0f) continue;
                  bool dup_alt = false;
                  if (q >= 1 && s_alt_k > 0 && s_alt_parent == i && s_ids[c] == s_alt_toks[0]) dup_alt = true;
                  if (q >= 2 && s_alt1_k > 0 && s_alt1_parent == i && s_ids[c] == s_alt1_toks[0]) dup_alt = true;
                  if (dup_alt) continue;
                  const float nov = use_coact ? df2_coact_novelty(d_l0_router_sig, vocab_size, s_ids[c], main_u) : 0.0f;
                  const float sc = s_qprobs[c] / (1.0f + coact_lambda * nov);
                  if (sc > best_alt_sc) { best_alt_sc = sc; best_alt_c = c; }
                }
                if (best_alt_c >= 0) {
                  if (q == 0) s_alt_toks[0] = s_ids[best_alt_c];
                  else if (q == 1) s_alt1_toks[0] = s_ids[best_alt_c];
                  else s_alt2_toks[0] = s_ids[best_alt_c];
                } else {
                  if (q == 0) { s_alt_k = 0; s_alt1_k = 0; s_alt2_k = 0; }
                  else if (q == 1) { s_alt1_k = 0; s_alt2_k = 0; }
                  else { s_alt2_k = 0; }
                }
              }
            }
            d_b_drafts_out[out_slot] = chosen;
            d_b_draft_q[out_slot] = fmaxf(chosen_p, 1e-12f);
            s_pred = chosen;
          }

          if (lane < k_lim && pv0 > 0.0f) { q_ids_dst[lane] = i0; q_probs_dst[lane] = pv0; }
          else                            { q_ids_dst[lane] = -1; q_probs_dst[lane] = 0.0f; }
          if (lane + 32 < k_lim && pv1 > 0.0f) { q_ids_dst[lane + 32] = i1; q_probs_dst[lane + 32] = pv1; }
          else                                 { q_ids_dst[lane + 32] = -1; q_probs_dst[lane + 32] = 0.0f; }
        }
      }
    }
    __syncthreads();
  }

  // Parallel GREEDY 4-Branch Sequoia Tree-DP (all 256 threads cooperate, 0-ULP exact!).
  if (!do_sample && use_sequoia && tree_spec_mode > 0 && B == 1 &&
      d_b_alt_drafts != nullptr && d_b_alt_k != nullptr && eff_draft_k >= 3) {
    const int32_t n_lim = (s_n_valid > eff_draft_k) ? eff_draft_k : s_n_valid;
    if (n_lim >= 1) {
      df2_sequoia_solve_tree4_fast(
          eff_draft_k, n_lim, s_pos_tok, s_pos_prob, alpha_ema, d_b_anchor_tok[b],
          use_coact ? d_l0_router_sig : nullptr, vocab_size,
          tree_spec_mode, adapt_s_bkt, eff_max_branches, coact_lambda,
          &s_seq_ws, &s_seq_dws, &s_seq_plan, /*is_sampled_mode=*/false, /*seq_cal=*/false,
          /*seq_s12=*/seq_s12, /*ovl_min_tap1=*/ovl_min_tap1,
          /*wide_tree_s16=*/wide_tree_s16, /*wide_tree_s12=*/wide_tree_s12);
      if (tid == 0) {
        const Df2SequoiaPlan& plan = s_seq_plan;
        s_n_valid     = plan.lm;
        s_alt_k       = (plan.n_alt >= 1) ? plan.ak[0]  : 0;
        s_alt_parent  = (plan.n_alt >= 1) ? plan.tap[0] : 0;
        s_alt_toks[0] = (plan.n_alt >= 1) ? plan.tok[0] : 0;
        s_alt1_k      = (plan.n_alt >= 2) ? plan.ak[1]  : 0;
        s_alt1_parent = (plan.n_alt >= 2) ? plan.tap[1] : 0;
        s_alt1_toks[0] = (plan.n_alt >= 2) ? plan.tok[1] : 0;
        s_alt2_k      = (plan.n_alt >= 3) ? plan.ak[2]  : 0;
        s_alt2_parent = (plan.n_alt >= 3) ? plan.tap[2] : 0;
        s_alt2_toks[0] = (plan.n_alt >= 3) ? plan.tok[2] : 0;
      }
      __syncthreads();
    }
  }

  // Alt-0 child walk (4-way overlapped scoring + 0-barrier warp-0 bitonic sort64 + parallel softmax!)
  for (int astep = 1; astep < s_alt_k; ++astep) {
    if (s_alt_parent + astep >= eff_draft_k) {
      if (tid == 0) s_alt_k = astep;
      __syncthreads();
      break;
    }
    const int row_p = b * draft_k + (s_alt_parent + astep);
    const int32_t prev_alt = s_alt_toks[astep - 1];
    const int32_t pred_safe = (prev_alt >= 0 && prev_alt < vocab_size) ? prev_alt : 0;
    float4 c0, c1;
    if (use_wcand) {
      const uint4 pp = __ldg(reinterpret_cast<const uint4*>(pred_cb + static_cast<size_t>(pred_safe) * 256u) + lane);
      c0 = make_float4(bf16_bits_to_fp32(pp.x & 0xFFFFu), bf16_bits_to_fp32(pp.x >> 16),
                       bf16_bits_to_fp32(pp.y & 0xFFFFu), bf16_bits_to_fp32(pp.y >> 16));
      c1 = make_float4(bf16_bits_to_fp32(pp.z & 0xFFFFu), bf16_bits_to_fp32(pp.z >> 16),
                       bf16_bits_to_fp32(pp.w & 0xFFFFu), bf16_bits_to_fp32(pp.w >> 16));
    } else {
      const float pv = bf16_bits_to_fp32(__ldg(pred_cb + static_cast<size_t>(pred_safe) * 256 + tid));
      s_cond[tid] = pv * sel_hid[static_cast<size_t>(row_p) * 256 + tid];
      __syncthreads();
      c0 = *reinterpret_cast<const float4*>(s_cond + d0);
      c1 = *reinterpret_cast<const float4*>(s_cond + d0 + 4);
    }

    if (use_wcand) {
      df2_score_cands_8warp_wcand(d_b_wcand, wcand_stride, top_ids, top_vals, row_p, top_stride, vocab_size, k_cands,
                                  s_sp, nullptr, c0, c1, wid, lane, s_ids, s_scores);
    } else {
      df2_score_cands_8warp(succ_cb, top_ids, top_vals, row_p, top_stride, vocab_size, k_cands,
                            s_sp, nullptr, c0, c1, wid, lane, s_ids, s_scores);
    }
    __syncthreads();

    if (!skip_dedup) {
      if (tid < k_cands) {
        const int32_t my_id = s_ids[tid];
        for (int prev = 0; prev < tid; ++prev) {
          if (s_ids[prev] == my_id) { s_scores[tid] = -1e30f; break; }
        }
      } else if (tid < kDf2MaxTopK) {
        s_scores[tid] = -1e30f;
        s_ids[tid] = 0x7FFFFFFF;
      }
      __syncthreads();
    }

    if (wid == 0) {
      if (!do_sample) {
        float bv = (lane < k_cands) ? s_scores[lane] : -1e30f;
        int32_t bi = (lane < k_cands) ? s_ids[lane] : 0x7FFFFFFF;
        if (k_cands > 32 && lane + 32 < k_cands) {
          const float bv1 = s_scores[lane + 32];
          const int32_t bi1 = s_ids[lane + 32];
          if (bv1 > bv || (bv1 == bv && bi1 < bi)) { bv = bv1; bi = bi1; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
          const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
          if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
          if (bv <= -1e29f) s_alt_k = astep;
          else s_alt_toks[astep] = bi;
        }
      } else {
        float s0 = (lane < k_cands) ? s_scores[lane] : -1e30f;
        int32_t i0 = (lane < k_cands) ? s_ids[lane] : 0x7FFFFFFF;
        float s1 = (k_cands > 16 && lane + 32 < k_cands) ? s_scores[lane + 32] : -1e30f;
        int32_t i1 = (k_cands > 16 && lane + 32 < k_cands) ? s_ids[lane + 32] : 0x7FFFFFFF;
        if (k_cands <= 16) df2_warp0_bitonic_sort16(s0, i0, lane);
        else               df2_warp0_bitonic_sort64(s0, i0, s1, i1, lane);
        const float max_s = __shfl_sync(0xFFFFFFFFu, s0, 0);
        if (max_s <= -1e29f || d_b_alt_draft_q == nullptr ||
            d_b_alt_q_ids == nullptr || d_b_alt_q_probs == nullptr) {
          if (lane == 0) s_alt_k = astep;
        } else {
          const int k_lim = (s_sp.top_k > 0 && s_sp.top_k < k_cands) ? s_sp.top_k : k_cands;
          float pv0 = 0.0f, pv1 = 0.0f, chosen_p = 0.0f;
          int32_t chosen_c = 0;
          const uint64_t rng_idx = static_cast<uint64_t>(b) * 64ULL + 48ULL + static_cast<uint64_t>(astep - 1) + 1024ULL;
          df2_warp0_softmax_sample64(
              s0, i0, s1, i1, max_s, s_sp, z_ratio, k_lim,
              is_neutr, tbl, ex, tl, rng_idx, lane, pv0, pv1, chosen_c, chosen_p);
          const int32_t chosen_id = __shfl_sync(0xFFFFFFFFu, (chosen_c < 32) ? i0 : i1, chosen_c & 31);
          const size_t aq_slot = static_cast<size_t>(b) * 2 + static_cast<size_t>(astep - 1);
          if (lane == 0) {
            s_alt_toks[astep] = chosen_id;
            d_b_alt_draft_q[aq_slot] = fmaxf(chosen_p, 1e-12f);
          }
          int32_t* aq_ids = d_b_alt_q_ids + aq_slot * kDf2MaxTopK;
          float*   aq_prs = d_b_alt_q_probs + aq_slot * kDf2MaxTopK;
          if (lane < k_lim && pv0 > 0.0f) { aq_ids[lane] = i0; aq_prs[lane] = pv0; }
          else                            { aq_ids[lane] = -1; aq_prs[lane] = 0.0f; }
          if (lane + 32 < k_lim && pv1 > 0.0f) { aq_ids[lane + 32] = i1; aq_prs[lane + 32] = pv1; }
          else                                 { aq_ids[lane + 32] = -1; aq_prs[lane + 32] = 0.0f; }
        }
      }
    }
    __syncthreads();
  }

  // Alt-1 & Alt-2 child walks (4-way overlapped scoring + 0-barrier warp-0 bitonic sort64 + parallel softmax!)
  if (!do_sample || (eff_max_branches >= 3 && (s_alt1_k > 0 || s_alt2_k > 0))) {
    for (int alt_idx = 0; alt_idx < 2; ++alt_idx) {
      int32_t& cur_ak     = (alt_idx == 0) ? s_alt1_k      : s_alt2_k;
      const int32_t cur_p = (alt_idx == 0) ? s_alt1_parent : s_alt2_parent;
      int32_t* cur_toks   = (alt_idx == 0) ? s_alt1_toks   : s_alt2_toks;
      for (int astep = 1; astep < cur_ak; ++astep) {
        if (cur_p + astep >= eff_draft_k) {
          if (tid == 0) cur_ak = astep;
          __syncthreads();
          break;
        }
        const int row_p = b * draft_k + (cur_p + astep);
        const int32_t prev_alt = cur_toks[astep - 1];
        const int32_t pred_safe = (prev_alt >= 0 && prev_alt < vocab_size) ? prev_alt : 0;
        float4 c0, c1;
        if (use_wcand) {
          const uint4 pp = __ldg(reinterpret_cast<const uint4*>(pred_cb + static_cast<size_t>(pred_safe) * 256u) + lane);
          c0 = make_float4(bf16_bits_to_fp32(pp.x & 0xFFFFu), bf16_bits_to_fp32(pp.x >> 16),
                           bf16_bits_to_fp32(pp.y & 0xFFFFu), bf16_bits_to_fp32(pp.y >> 16));
          c1 = make_float4(bf16_bits_to_fp32(pp.z & 0xFFFFu), bf16_bits_to_fp32(pp.z >> 16),
                           bf16_bits_to_fp32(pp.w & 0xFFFFu), bf16_bits_to_fp32(pp.w >> 16));
        } else {
          const float pv = bf16_bits_to_fp32(__ldg(pred_cb + static_cast<size_t>(pred_safe) * 256 + tid));
          s_cond[tid] = pv * sel_hid[static_cast<size_t>(row_p) * 256 + tid];
          __syncthreads();
          c0 = *reinterpret_cast<const float4*>(s_cond + d0);
          c1 = *reinterpret_cast<const float4*>(s_cond + d0 + 4);
        }

        if (use_wcand) {
          df2_score_cands_8warp_wcand(d_b_wcand, wcand_stride, top_ids, top_vals, row_p, top_stride, vocab_size, k_cands,
                                      s_sp, nullptr, c0, c1, wid, lane, s_ids, s_scores);
        } else {
          df2_score_cands_8warp(succ_cb, top_ids, top_vals, row_p, top_stride, vocab_size, k_cands,
                                s_sp, nullptr, c0, c1, wid, lane, s_ids, s_scores);
        }
        __syncthreads();

        if (!skip_dedup) {
          if (tid < k_cands) {
            const int32_t my_id = s_ids[tid];
            for (int prev = 0; prev < tid; ++prev) {
              if (s_ids[prev] == my_id) { s_scores[tid] = -1e30f; break; }
            }
          } else if (tid < kDf2MaxTopK) {
            s_scores[tid] = -1e30f;
            s_ids[tid] = 0x7FFFFFFF;
          }
          __syncthreads();
        }

        if (wid == 0) {
          if (!do_sample) {
            float bv = (lane < k_cands) ? s_scores[lane] : -1e30f;
            int32_t bi = (lane < k_cands) ? s_ids[lane] : 0x7FFFFFFF;
            if (k_cands > 32 && lane + 32 < k_cands) {
              const float bv1 = s_scores[lane + 32];
              const int32_t bi1 = s_ids[lane + 32];
              if (bv1 > bv || (bv1 == bv && bi1 < bi)) { bv = bv1; bi = bi1; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
              const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
              const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
              if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
              if (bv <= -1e29f) cur_ak = astep;
              else cur_toks[astep] = bi;
            }
          } else {
            float s0 = (lane < k_cands) ? s_scores[lane] : -1e30f;
            int32_t i0 = (lane < k_cands) ? s_ids[lane] : 0x7FFFFFFF;
            float s1 = (k_cands > 16 && lane + 32 < k_cands) ? s_scores[lane + 32] : -1e30f;
            int32_t i1 = (k_cands > 16 && lane + 32 < k_cands) ? s_ids[lane + 32] : 0x7FFFFFFF;
            if (k_cands <= 16) df2_warp0_bitonic_sort16(s0, i0, lane);
            else               df2_warp0_bitonic_sort64(s0, i0, s1, i1, lane);
            const float max_s = __shfl_sync(0xFFFFFFFFu, s0, 0);
            if (B != 1 || max_s <= -1e29f || !sampled_alt_q_buf.is_ready()) {
              if (lane == 0) cur_ak = astep;
            } else {
              const int k_lim = (s_sp.top_k > 0 && s_sp.top_k < k_cands) ? s_sp.top_k : k_cands;
              float pv0 = 0.0f, pv1 = 0.0f, chosen_p = 0.0f;
              int32_t chosen_c = 0;
              const uint64_t rng_idx = sampled_tree_alt_rng_idx(b, alt_idx + 1, astep);
              df2_warp0_softmax_sample64(
                  s0, i0, s1, i1, max_s, s_sp, z_ratio, k_lim,
                  is_neutr, tbl, ex, tl, rng_idx, lane, pv0, pv1, chosen_c, chosen_p);
              const int32_t chosen_id = __shfl_sync(0xFFFFFFFFu, (chosen_c < 32) ? i0 : i1, chosen_c & 31);
              if (lane == 0) cur_toks[astep] = chosen_id;
              const int32_t ab = alt_idx + 1;
              const int32_t ci = astep - 1;
              if (ab >= 0 && ab < sampled_alt_q_buf.max_alt_branches &&
                  ci >= 0 && ci < sampled_alt_q_buf.max_child_slots &&
                  sampled_alt_q_buf.q_support == kDf2MaxTopK) {
                const int32_t slot = sampled_alt_q_buf.slot_index(ab, ci);
                if (lane == 0) sampled_alt_q_buf.d_alt_draft_q[slot] = (chosen_p > 1e-12f) ? chosen_p : 1e-12f;
                const size_t qbase = static_cast<size_t>(slot) * static_cast<size_t>(kDf2MaxTopK);
                if (lane < k_lim && pv0 > 0.0f) { sampled_alt_q_buf.d_alt_q_ids[qbase + lane] = i0; sampled_alt_q_buf.d_alt_q_probs[qbase + lane] = pv0; }
                else                            { sampled_alt_q_buf.d_alt_q_ids[qbase + lane] = -1; sampled_alt_q_buf.d_alt_q_probs[qbase + lane] = 0.0f; }
                if (lane + 32 < k_lim && pv1 > 0.0f) { sampled_alt_q_buf.d_alt_q_ids[qbase + lane + 32] = i1; sampled_alt_q_buf.d_alt_q_probs[qbase + lane + 32] = pv1; }
                else                                 { sampled_alt_q_buf.d_alt_q_ids[qbase + lane + 32] = -1; sampled_alt_q_buf.d_alt_q_probs[qbase + lane + 32] = 0.0f; }
              } else {
                s_ids[lane] = i0; s_ids[lane + 32] = i1;
                s_qprobs[lane] = pv0; s_qprobs[lane + 32] = pv1;
                __syncwarp();
                if (lane == 0) {
                  sampled_tree_store_alt_child_q(
                      sampled_alt_q_buf, ab, ci, chosen_p, s_ids, s_qprobs, k_lim);
                }
              }
            }
          }
        }
        __syncthreads();
      }
    }
  }

  if (tid == 0) {
    d_b_n_valid[b] = s_n_valid;
    if (d_b_alt_k != nullptr) d_b_alt_k[b] = s_alt_k;
    if (d_b_alt_drafts != nullptr) {
      d_b_alt_drafts[b * 4 + 0] = s_alt_toks[0];
      d_b_alt_drafts[b * 4 + 1] = s_alt_toks[1];
      d_b_alt_drafts[b * 4 + 2] = s_alt_parent;
      d_b_alt_drafts[b * 4 + 3] = s_alt_toks[2];
    }
    if (d_b_alt1_k != nullptr) d_b_alt1_k[b] = s_alt1_k;
    if (d_b_alt1_drafts != nullptr) {
      d_b_alt1_drafts[b * 4 + 0] = s_alt1_toks[0];
      d_b_alt1_drafts[b * 4 + 1] = s_alt1_toks[1];
      d_b_alt1_drafts[b * 4 + 2] = s_alt1_parent;
      d_b_alt1_drafts[b * 4 + 3] = s_alt1_toks[2];
    }
    if (d_b_alt2_k != nullptr) d_b_alt2_k[b] = s_alt2_k;
    if (d_b_alt2_drafts != nullptr) {
      d_b_alt2_drafts[b * 4 + 0] = s_alt2_toks[0];
      d_b_alt2_drafts[b * 4 + 1] = s_alt2_toks[1];
      d_b_alt2_drafts[b * 4 + 2] = s_alt2_parent;
      d_b_alt2_drafts[b * 4 + 3] = s_alt2_toks[2];
    }
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_SOFTMAX_GATE, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_SOFTMAX_GATE, tl);
    }
  }
  __syncthreads();
  strata_pdl_launch_dependents();
}

// [W8-B] Per-Slot Batched On-Device GPU Ring-Buffer Suffix Extension for B=2..16 default ragged path
// Strictly per-slot: CTA b reads ONLY slot d_b_slot_ids[b]'s own 4,096-token ring (ZERO cross-slot leakage, 0.0 KL!).
// Skips sampled/grammar slots; respects per-slot sp.slot_max_k & ban_tok_id; kill-switch STRATA_NO_BATCH_GPU_SUFFIX=1.
static constexpr int32_t kDf2SdlHistCap  = 4096;
static constexpr int32_t kDf2SdlHistMask = kDf2SdlHistCap - 1;
static constexpr int32_t kDf2SdlMaxQ     = 8;

static inline bool df2_batch_gpu_suffix_enabled() {
  static const bool en = []() {
    const char* e0 = getenv("STRATA_NO_GPU_SUFFIX");
    if (e0 && atoi(e0) != 0) return false;
    const char* e1 = getenv("STRATA_NO_BATCH_GPU_SUFFIX");
    return !(e1 && atoi(e1) != 0);
  }();
  return en;
}

__global__ __launch_bounds__(256)
void k_df2_batch_gpu_suffix_extend(
    const int32_t*        __restrict__ d_b_slot_ids,
    const int32_t*        __restrict__ d_b_anchor_tok,
    const int32_t*        __restrict__ d_b_pos0,
    const SlotSpecParams* __restrict__ slot_params,
    int32_t               B,
    int32_t               draft_k,
    int32_t*              __restrict__ d_b_drafts_out,
    int32_t*              __restrict__ d_b_n_valid,
    const int32_t*        __restrict__ d_sdl_hist_toks,
    const int32_t*        __restrict__ d_sdl_hist_len,
    int32_t               slot_cap) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= B || d_b_slot_ids == nullptr || d_b_anchor_tok == nullptr || d_b_pos0 == nullptr ||
      d_b_drafts_out == nullptr || d_b_n_valid == nullptr ||
      d_sdl_hist_toks == nullptr || d_sdl_hist_len == nullptr) return;

  __shared__ int32_t s_hist[kDf2SdlHistCap];
  __shared__ int32_t s_drafts[kDf2MaxBlock];
  __shared__ int32_t s_aq[kDf2SdlMaxQ];
  __shared__ int32_t s_tq[kDf2SdlMaxQ];
  __shared__ int32_t s_can_run;
  __shared__ int32_t s_win_len;
  __shared__ int32_t s_copy_len;
  __shared__ int32_t s_base;
  __shared__ int32_t s_append_anchor;
  __shared__ int32_t s_nv;
  __shared__ int32_t s_cap_k;
  __shared__ int32_t s_anchor;
  __shared__ int32_t s_ban_tok;
  __shared__ int32_t s_aq_len;
  __shared__ int32_t s_tq_len;
  __shared__ unsigned long long s_warp_t[8];
  __shared__ unsigned long long s_warp_a[8];

  const int tid = static_cast<int>(threadIdx.x);
  const int32_t sid = d_b_slot_ids[b];
  if (tid == 0) {
    int32_t can = 1;
    int32_t cap_k = (draft_k < kDf2MaxBlock) ? draft_k : (kDf2MaxBlock - 1);
    int32_t ban_tok = -1;
    if (slot_params != nullptr) {
      const SlotSpecParams sp = slot_params[b];
      if (sp.temp > 0.0f || sp.grammar_row_base >= 0 || sp.accept_top_k > 1 || sp.slot_max_k < 0) {
        can = 0;
      } else if (sp.slot_max_k > 0 && sp.slot_max_k < cap_k) {
        cap_k = sp.slot_max_k;
      }
      ban_tok = sp.ban_tok_id;
    }
    if (cap_k <= 0 || sid < 0 || sid >= slot_cap) can = 0;
    int32_t nv = d_b_n_valid[b];
    if (nv < 0) nv = 0;
    if (nv > cap_k) nv = cap_k;
    if (nv >= cap_k) can = 0;

    const int32_t anchor = d_b_anchor_tok[b];
    const int32_t pos0   = d_b_pos0[b];
    const int32_t d0 = b * kDf2MaxBlock;
    for (int32_t j = 0; j < nv; ++j) s_drafts[j] = d_b_drafts_out[d0 + j];

    int32_t hlen = (can != 0) ? d_sdl_hist_len[sid] : 0;
    if (hlen < 0) hlen = 0;
    int32_t append_anc = 0;
    int32_t copy_len = 0;
    int32_t win_len  = 0;
    int32_t base     = 0;
    if (can != 0) {
      if (hlen == pos0 && anchor >= 0) {
        // First decode step right after prefill: anchor not yet in ring; append into SMEM only!
        append_anc = 1;
        copy_len = (hlen > (kDf2SdlHistCap - 1)) ? (kDf2SdlHistCap - 1) : hlen;
        base     = hlen - copy_len;
        win_len  = copy_len + 1;
      } else {
        copy_len = (hlen > kDf2SdlHistCap) ? kDf2SdlHistCap : hlen;
        base     = hlen - copy_len;
        win_len  = copy_len;
      }
      if (win_len < 8) can = 0;
    }
    s_can_run       = can;
    s_win_len       = win_len;
    s_copy_len      = copy_len;
    s_base          = base;
    s_append_anchor = append_anc;
    s_nv            = nv;
    s_cap_k         = cap_k;
    s_anchor        = anchor;
    s_ban_tok       = ban_tok;
  }
  __syncthreads();
  if (s_can_run == 0) return;

  const int32_t win_len  = s_win_len;
  const int32_t copy_len = s_copy_len;
  const int32_t base     = s_base;
  const int32_t* ring = d_sdl_hist_toks + static_cast<size_t>(sid) * kDf2SdlHistCap;
  for (int32_t i = tid; i < copy_len; i += 256) {
    s_hist[i] = ring[(base + i) & kDf2SdlHistMask];
  }
  if (tid == 0 && s_append_anchor != 0) {
    s_hist[copy_len] = s_anchor;
  }
  __syncthreads();

  if (tid == 0) {
    if (s_hist[win_len - 1] != s_anchor) {
      s_can_run = 0;
    } else {
      const int32_t aq_len = (win_len < kDf2SdlMaxQ) ? win_len : kDf2SdlMaxQ;
      s_aq_len = aq_len;
      for (int32_t j = 0; j < aq_len; ++j) s_aq[j] = s_hist[win_len - aq_len + j];
      const int32_t nv = s_nv;
      if (nv >= 1 && nv < s_cap_k) {
        const int32_t tot_q = win_len + nv;
        const int32_t tq_len = (tot_q < kDf2SdlMaxQ) ? tot_q : kDf2SdlMaxQ;
        s_tq_len = tq_len;
        const int32_t n_from_hist = (tq_len > nv) ? (tq_len - nv) : 0;
        for (int32_t j = 0; j < n_from_hist; ++j) s_tq[j] = s_hist[win_len - n_from_hist + j];
        const int32_t d_off = nv - (tq_len - n_from_hist);
        for (int32_t j = 0; j < tq_len - n_from_hist; ++j) s_tq[n_from_hist + j] = s_drafts[d_off + j];
      } else {
        s_tq_len = 0;
      }
    }
  }
  __syncthreads();
  if (s_can_run == 0) return;

  const int32_t nv       = s_nv;
  const int32_t cap_k    = s_cap_k;
  const int32_t aq_len   = s_aq_len;
  const int32_t tq_len   = s_tq_len;
  const int32_t aq_last  = s_aq[aq_len - 1];
  const int32_t tq_last  = (tq_len > 0) ? s_tq[tq_len - 1] : -1;
  const bool do_tail     = (nv >= 1 && nv < cap_k && tq_len >= 5);
  const bool do_anchor   = (nv <= 3 && aq_len >= 5);
  const int32_t d0_guard = (nv > 0) ? s_drafts[0] : -1;

  unsigned long long best_t_sc = 0ULL;
  unsigned long long best_a_sc = 0ULL;
  const int32_t scan_lim = win_len - 1;
  for (int32_t e = tid; e < scan_lim; e += 256) {
    const int32_t tok_e = s_hist[e];
    const int32_t avail = scan_lim - e;
    if (do_tail && tok_e == tq_last) {
      int32_t ml = 1;
      const int32_t ml_lim = (tq_len < (e + 1)) ? tq_len : (e + 1);
      while (ml < ml_lim && s_hist[e - ml] == s_tq[tq_len - 1 - ml]) ++ml;
      if (ml >= 5) {
        const int32_t max_add = cap_k - nv;
        const int32_t add = (avail < max_add) ? avail : max_add;
        if (add > 0) {
          const unsigned long long sc =
              (static_cast<unsigned long long>(ml) << 24) |
              (static_cast<unsigned long long>(add) << 16) |
              static_cast<unsigned long long>(e);
          if (sc > best_t_sc) best_t_sc = sc;
        }
      }
    }
    if (do_anchor && avail > nv && tok_e == aq_last) {
      int32_t aml = 1;
      const int32_t aml_lim = (aq_len < (e + 1)) ? aq_len : (e + 1);
      while (aml < aml_lim && s_hist[e - aml] == s_aq[aq_len - 1 - aml]) ++aml;
      if (aml >= 5) {
        const int32_t a_new_nv = (avail < cap_k) ? avail : cap_k;
        if (a_new_nv > nv && (nv == 0 || s_hist[e + 1] == d0_guard)) {
          const unsigned long long asc =
              (static_cast<unsigned long long>(aml) << 24) |
              (static_cast<unsigned long long>(a_new_nv) << 16) |
              static_cast<unsigned long long>(e);
          if (asc > best_a_sc) best_a_sc = asc;
        }
      }
    }
  }

  for (int off = 16; off > 0; off >>= 1) {
    const unsigned long long ot = __shfl_down_sync(0xFFFFFFFFu, best_t_sc, off);
    const unsigned long long oa = __shfl_down_sync(0xFFFFFFFFu, best_a_sc, off);
    if (ot > best_t_sc) best_t_sc = ot;
    if (oa > best_a_sc) best_a_sc = oa;
  }
  const int wid = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
    s_warp_t[wid] = best_t_sc;
    s_warp_a[wid] = best_a_sc;
  }
  __syncthreads();

  if (tid == 0) {
    unsigned long long g_t = 0ULL;
    unsigned long long g_a = 0ULL;
    for (int w = 0; w < 8; ++w) {
      if (s_warp_t[w] > g_t) g_t = s_warp_t[w];
      if (s_warp_a[w] > g_a) g_a = s_warp_a[w];
    }
    const bool t_valid     = (g_t != 0ULL);
    const int32_t t_e      = static_cast<int32_t>(g_t & 0xFFFFULL);
    const int32_t t_add    = static_cast<int32_t>((g_t >> 16) & 0xFFULL);
    const int32_t t_new_nv = t_valid ? (nv + t_add) : nv;

    const bool a_valid     = (g_a != 0ULL);
    const int32_t a_e      = static_cast<int32_t>(g_a & 0xFFFFULL);
    const int32_t a_new_nv = a_valid ? static_cast<int32_t>((g_a >> 16) & 0xFFULL) : nv;

    const int32_t d0 = b * kDf2MaxBlock;
    const int32_t ban = s_ban_tok;
    if (t_valid && (!a_valid || t_new_nv >= a_new_nv)) {
      int32_t added = 0;
      for (int32_t j = 0; j < t_add; ++j) {
        const int32_t nt = s_hist[t_e + 1 + j];
        if (ban >= 0 && nt == ban) break;
        d_b_drafts_out[d0 + nv + j] = nt;
        ++added;
      }
      if (added > 0) d_b_n_valid[b] = nv + added;
    } else if (a_valid) {
      int32_t kept = 0;
      for (int32_t j = 0; j < a_new_nv; ++j) {
        const int32_t nt = s_hist[a_e + 1 + j];
        if (ban >= 0 && nt == ban) break;
        ++kept;
      }
      if (kept > nv) {
        for (int32_t j = 0; j < kept; ++j) d_b_drafts_out[d0 + j] = s_hist[a_e + 1 + j];
        d_b_n_valid[b] = kept;
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Minimal JSON / Safetensors Header Parser (thin wrappers over engines/common)
// -----------------------------------------------------------------------------
namespace df2_parse {

static inline bool find_key_pos(const std::string& s, const std::string& key, size_t start, size_t end, size_t& val_pos) {
  size_t vb = 0u, ve = 0u;
  if (!::strata::safetensors_json::detail::find_object_value_span(s, start, end, key.c_str(), vb, ve)) {
    return false;
  }
  val_pos = vb;
  return true;
}

static inline bool read_int(const std::string& s, const std::string& key, int32_t& out, size_t start = 0, size_t end = std::string::npos) {
  if (end == std::string::npos) end = s.size();
  return ::strata::safetensors_json::read_json_int(s, start, end, key.c_str(), out);
}

static inline bool read_float(const std::string& s, const std::string& key, float& out, size_t start = 0, size_t end = std::string::npos) {
  if (end == std::string::npos) end = s.size();
  return ::strata::safetensors_json::read_json_float(s, start, end, key.c_str(), out);
}

static inline bool read_int_array(const std::string& s, const std::string& key, std::vector<int32_t>& out, size_t start = 0, size_t end = std::string::npos) {
  if (end == std::string::npos) end = s.size();
  size_t p = 0;
  if (!find_key_pos(s, key, start, end, p) || p >= end || s[p] != '[') return false;
  std::vector<int64_t> vals;
  if (!::strata::safetensors_json::read_json_int_array(s, p, end, vals) || vals.empty()) return false;
  out.clear();
  out.reserve(vals.size());
  for (int64_t v : vals) out.push_back(static_cast<int32_t>(v));
  return true;
}

struct STTensorInfo {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t off_beg = 0;
  uint64_t off_end = 0;
};

static inline bool parse_safetensors_header(
    const std::string& hdr, std::unordered_map<std::string, STTensorInfo>& out) {
  out.clear();
  std::unordered_map<std::string, ::strata::safetensors_json::SafeTensorMeta> parsed;
  if (!::strata::safetensors_json::parse_safetensors_header(hdr, parsed) || parsed.empty()) {
    return false;
  }
  out.reserve(parsed.size());
  for (auto& kv : parsed) {
    STTensorInfo info{};
    info.dtype   = std::move(kv.second.dtype);
    info.shape   = std::move(kv.second.shape);
    info.off_beg = kv.second.off_begin;
    info.off_end = kv.second.off_end;
    out.emplace(kv.first, std::move(info));
  }
  return true;
}

static inline float bf16_u16_to_f32_host(uint16_t b) {
  return ::strata::fp_host::bf16_u16_to_f32_host(b);
}

// [W12-E] Host IEEE-754 FP16 -> FP32 -> round-to-nearest-even BF16 (CUDA/HIP/CPU portable)
static inline float fp16_u16_to_f32_host(uint16_t h) {
  return ::strata::fp_host::f16_u16_to_f32_host(h);
}

static inline uint16_t f32_to_bf16_u16_host(float f) {
  return ::strata::fp_host::f32_to_bf16_u16_host(f);
}

static inline uint16_t fp16_u16_to_bf16_u16_host(uint16_t h) {
  return ::strata::fp_host::f32_to_bf16_u16_host(::strata::fp_host::f16_u16_to_f32_host(h));
}

}  // namespace df2_parse

struct Q8Mat {
  const int8_t* q = nullptr;
  const __half* sc = nullptr;
  const uint8_t* nv = nullptr;
  int32_t nv_rb = 0;
  int32_t rows = 0;
  int32_t cols = 0;
  float   uniform_s2 = 0.0f;   // [W8-B] Planar-P6 tensor-uniform s2
  uint8_t p6_active = 0u;      // [W8-B] 1 => in-place Planar-P6 (4.375 bpw)
  uint8_t p6_base_off = 0u;    // [W8-B] Planar-P6 E4M3 scale offset
};

struct DFlash2LayerWeights {
  Q8Mat attn_conv_proj{};
  Q8Mat mlp_conv_proj{};
  Q8Mat wq{};
  Q8Mat wk{};
  Q8Mat wv{};
  Q8Mat wo{};
  Q8Mat gate{};
  Q8Mat up{};
  Q8Mat down{};
  float* d_attn_norm = nullptr;
  float* d_mlp_norm = nullptr;
  float* d_q_norm = nullptr;
  float* d_k_norm = nullptr;
  float* d_attn_conv_base = nullptr;
  float* d_mlp_conv_base = nullptr;
};

struct DFlash2State {
  DFlash2State() = default;
  ~DFlash2State() { l12_probe.cleanup(); }

  bool loaded = false;
  bool enabled = false;
  DFlash2Config cfg{};
  std::vector<int32_t> extract_slot;
  int32_t max_tap_layer = -1;

  // [M9-A3] Stage-1 Layer-12 Early Compaction Probe (alongside Engine::l20_probe; NOT freed by cleanup() since
  // probes may be auto-loaded before strata_load_dflash2() calls df2.cleanup(); freed in ~DFlash2State()).
  L20CompactProbe l12_probe{};
#ifdef STRATA_HAS_SL12_SPLIT
  bool l12_split_supported = true;
#else
  bool l12_split_supported = false;
#endif

  // [M9-A3] Optional post-preproject hook invoked by caller on df2_proj_stream immediately after
  // ev_df2_preproj_done is recorded (and before ev_df2_ovl_done), overlapping next-round draft with L36..L39+lm_head+verify.
  using OvlDraftHookFn = void (*)(void* ctx, int32_t M, cudaStream_t proj_stream);
  mutable OvlDraftHookFn ovl_draft_hook = nullptr;
  mutable void*          ovl_draft_ctx  = nullptr;

  // Device weight arenas (symmetric block-128 INT8 Q8_128: cos=0.998 vs BF16 at 220 GB/s!)
  uint8_t* d_q8_arena = nullptr;
  size_t q8_arena_bytes = 0;
  float* d_f32_arena = nullptr;
  size_t f32_arena_bytes = 0;
  uint16_t* d_pred_cb = nullptr;   // [vocab, 256] BF16
  uint16_t* d_succ_cb = nullptr;   // [vocab, 256] BF16
  Q8Mat fc{};
  float* d_fc_bias = nullptr;      // [W12-E] optional [H] F32 bias when .df2fc has_bias==1 (nullptr when 0)
  bool fc_override_active = false; // [W12-E] true iff STRATA_DF2_FC_OVERRIDE replaced stock fc.weight
  Q8Mat sel_hid_w{};               // [256, H] Q8_128
  float* d_hidden_norm = nullptr;  // [H] F32
  float* d_out_norm = nullptr;     // [H] F32
  float* d_inv_freq = nullptr;     // [rot/2] F32
  DFlash2LayerWeights layers[kDf2MaxLayers]{};

  // Optional private NVFP4 copy of target lm_head (if target didn't build lm_head_mtp_nvfp4)
  uint8_t* d_own_lm_nvfp4 = nullptr;
  RawMatrixDesc own_lm_nvfp4{};

  // Persistent sliding-window FP16 KV cache + tapped target features buffer
  __half* d_kc = nullptr;
  __half* d_vc = nullptr;
  int32_t kv_len = 0;
  float* d_feat_buf = nullptr;
  int32_t feat_cap = 0;

  // Scratch buffers (100% FP32 activations — zero BF16 round-trips!)
  static constexpr int32_t kInjectChunk = 128;
  float* d_h = nullptr;
  float* d_x = nullptr;            // max(C * H, B * q_w) F32
  float* d_dyn = nullptr;
  float* d_conv = nullptr;
  float* d_q = nullptr;
  float* d_k = nullptr;
  float* d_v = nullptr;
  __half* d_tmp_k = nullptr;
  __half* d_tmp_v = nullptr;
  float* d_att_part_o = nullptr;   // [W15-A] [kDf2AttnMaxSingleSplitSlots, nh, hd]
  float* d_att_part_m = nullptr;   // [W15-A] [kDf2AttnMaxSingleSplitSlots, nh]
  float* d_att_part_l = nullptr;   // [W15-A] [kDf2AttnMaxSingleSplitSlots, nh]
  float* d_gate = nullptr;
  float* d_up = nullptr;
  float* d_sel_hid = nullptr;
  float* d_logits = nullptr;
  uint32_t* d_lm_s2_cnt = nullptr;   // [v15] [kDf2MaxBlock] last-CTA-out arrival counter for fused stage2
  uint8_t* d_w2_xq_scratch = nullptr;
  size_t w2_xq_bytes = 0;
#ifdef STRATA_HIP_AMD
  __half* d_lm_x_h = nullptr;
  uint8_t* d_hip_xq = nullptr;
  size_t hip_xq_bytes = 0;
  bool hip_use_nvfp4 = false;
#else
  __half* d_cuda_x_h = nullptr;
  size_t cuda_x_h_bytes = 0;
  bool cuda_use_nvfp4 = false;
#endif
  float* d_part_vals = nullptr;
  int32_t* d_part_ids = nullptr;
  float* d_top_vals = nullptr;
  int32_t* d_top_ids = nullptr;

  // Device + pinned host control scalars
  int32_t* d_anchor_tok = nullptr;
  int32_t* d_pos0 = nullptr;
  float*   d_p_min = nullptr;
  int32_t* d_inj_pos0 = nullptr;
  int32_t* d_df_toks = nullptr;
  int32_t* d_df_pos = nullptr;
  int32_t* d_drafts_out = nullptr;
  int32_t* d_n_valid = nullptr;
  int32_t* h_ctrl_pinned = nullptr;

  // CUDA Graphs (single-seq)
  cudaGraph_t graph_draft[kDf2MaxBlock]{};
  cudaGraphExec_t exec_draft[kDf2MaxBlock]{};
  float graph_draft_pmin[kDf2MaxBlock]{};
  const uint8_t* graph_draft_lm_ptr[kDf2MaxBlock]{};
  const int32_t* graph_draft_dyn_ptr[kDf2MaxBlock]{};  // [W6-A]
  cudaGraph_t graph_inject[kDf2MaxBlock + 1]{};
  cudaGraphExec_t exec_inject[kDf2MaxBlock + 1]{};

  // [W6-A] Non-owning fixed-address pointers to Qwen38Engine's per-slot dynamic conversation-row buffers (CUDA-graph safe!)
  const int32_t* d_dyn_ctx_ids = nullptr;   // [dyn_ctx_slot_cap, kDf2DynCtxMax]
  const int32_t* d_dyn_ctx_cnt = nullptr;   // [dyn_ctx_slot_cap]
  int32_t dyn_ctx_slot_cap = 0;
  int32_t dyn_ctx_single_slot = 0;

  void set_dyn_ctx_ptrs(const int32_t* ids, const int32_t* cnt, int32_t slot_cap, int32_t single_slot) {
    d_dyn_ctx_ids = ids;
    d_dyn_ctx_cnt = cnt;
    dyn_ctx_slot_cap = slot_cap;
    dyn_ctx_single_slot = single_slot;
  }

  // [W8-B] Non-owning fixed-address pointers to per-slot GPU suffix history rings (for B>=2 ragged batch suffix)
  const int32_t* d_sdl_hist_toks = nullptr;
  const int32_t* d_sdl_hist_len = nullptr;
  int32_t sdl_hist_slot_cap = 0;

  void set_sdl_hist_ptrs(const int32_t* toks, const int32_t* len, int32_t slot_cap) {
    d_sdl_hist_toks = toks;
    d_sdl_hist_len = len;
    sdl_hist_slot_cap = slot_cap;
  }

  // Lazy Batched Per-Slot DFlash2 KV Pool + Scratch + Real Draft Distribution Export (0 B until ensure_batch_pool!)
  int32_t batch_cap = 0;
  __half* d_b_kc = nullptr;             // [batch_cap, n_layers, kv_heads, sliding_window, head_dim] FP16 (~10 MiB/slot)
  __half* d_b_vc = nullptr;             // [batch_cap, n_layers, kv_heads, sliding_window, head_dim] FP16 (~10 MiB/slot)
  std::vector<int32_t> slot_kv_len;     // [batch_cap] (-1 = invalid/desynced, >=0 = valid KV len)

  // Batched scratch buffers (max_B=8, max_B_df=8 -> max_M=64, max_M_draft=56)
  float*   d_b_h = nullptr;             // [kDf2MaxBatchM, H]
  float*   d_b_x = nullptr;             // max(kDf2MaxBatchM * H, kDf2MaxBatchM * q_w)
  float*   d_b_dyn = nullptr;           // [kDf2MaxBatchM, dyn_w]
  float*   d_b_conv = nullptr;          // [kDf2MaxBatchM, H]
  float*   d_b_q = nullptr;             // [kDf2MaxBatchM, q_w]
  float*   d_b_k = nullptr;             // [kDf2MaxBatchM, kv_w]
  float*   d_b_v = nullptr;             // [kDf2MaxBatchM, kv_w]
  __half*  d_b_tmp_k = nullptr;         // [kDf2MaxBatchM, kv_w]
  __half*  d_b_tmp_v = nullptr;         // [kDf2MaxBatchM, kv_w]
  float*   d_b_att_part_o = nullptr;    // [W15-A] [kDf2AttnMaxBatchSplitSlots, q_w] (~4.0 MiB for nh=16)
  float*   d_b_att_part_m = nullptr;    // [W15-A] [kDf2AttnMaxBatchSplitSlots, nh]
  float*   d_b_att_part_l = nullptr;    // [W15-A] [kDf2AttnMaxBatchSplitSlots, nh]
  float*   d_b_gate = nullptr;          // [kDf2MaxBatchM, intermediate]
  float*   d_b_up = nullptr;            // [kDf2MaxBatchM, intermediate]
  float*   d_b_sel_hid = nullptr;       // [kDf2MaxBatchM, selector_rank]
  float*   d_b_logits = nullptr;        // [kDf2MaxDraftM, vocab] (56 rows: B<=8 K<=7 & B<=16 K<=3)
  uint32_t* d_b_lm_s2_cnt = nullptr;    // [v15] [kDf2MaxDraftM] last-CTA-out arrival counter for fused stage2
  float*   d_b_wcand = nullptr;         // [v15] [kDf2MaxDraftM, kDf2MaxTopK, 256] FP32 pre-multiplied sel_hid * succ_cb (7.0 MiB)
#ifdef STRATA_HIP_AMD
  __half*  d_b_lm_x_h = nullptr;        // [kDf2MaxBatchM, H]
#endif
  float*   d_b_part_vals = nullptr;     // [kDf2MaxBatchM, 256, selector_top_k]
  int32_t* d_b_part_ids = nullptr;      // [kDf2MaxBatchM, 256, selector_top_k]
  float*   d_b_top_vals = nullptr;      // [kDf2MaxBatchM, selector_top_k]
  int32_t* d_b_top_ids = nullptr;       // [kDf2MaxBatchM, selector_top_k]
  float*   d_b_feat_packed = nullptr;   // [kDf2MaxBatchM, n_extract * H]
  // Disjoint async stream overlap pre-projection buffers (fc + hidden_norm + 5x wk/wv during target L36..39!)
  float*   d_b_pre_h = nullptr;         // [kDf2MaxBatchM, H]
  float*   d_b_pre_x = nullptr;         // [kDf2MaxBatchM, H]
  __half*  d_b_pre_x_h = nullptr;       // [kDf2MaxBatchM, n_extract * H]
  float*   d_b_pre_k = nullptr;         // [n_layers, kDf2MaxBatchM, kv_w]
  float*   d_b_pre_v = nullptr;         // [n_layers, kDf2MaxBatchM, kv_w]

  // Batched device control + real draft distribution export arrays
  int32_t* d_b_slot_ids = nullptr;      // [kDf2MaxBatchB]
  int32_t* d_b_anchor_tok = nullptr;    // [kDf2MaxBatchB]
  int32_t* d_b_pos0 = nullptr;          // [kDf2MaxBatchB]
  float*   d_b_p_min = nullptr;         // [kDf2MaxBatchB]
  int32_t* d_b_df_toks = nullptr;       // [kDf2MaxBatchM]
  int32_t* d_b_df_pos = nullptr;        // [kDf2MaxBatchM]
  int32_t* d_b_drafts_out = nullptr;    // [kDf2MaxBatchB * kDf2MaxBlock]
  int32_t* d_b_n_valid = nullptr;       // [kDf2MaxBatchB]
  float*   d_b_draft_q = nullptr;       // [kDf2MaxBatchB * kDf2MaxBlock]
  int32_t* d_b_q_ids = nullptr;         // [kDf2MaxBatchB * kDf2MaxBlock * 16]
  float*   d_b_q_probs = nullptr;       // [kDf2MaxBatchB * kDf2MaxBlock * 16]
  int32_t* d_b_inj_src_idx = nullptr;   // [kDf2MaxBatchM]
  int32_t* d_b_inj_slot_id = nullptr;   // [kDf2MaxBatchM]
  int32_t* d_b_inj_pos = nullptr;       // [kDf2MaxBatchM]
  int32_t* d_b_alt_drafts = nullptr;    // [kDf2MaxBatchB * 4]: [tok0, tok1, tap, tok2]
  int32_t* d_b_alt_k = nullptr;         // [kDf2MaxBatchB] (0..3)
  int32_t* d_b_alt1_drafts = nullptr;   // [W8-B] [kDf2MaxBatchB * 4]: [tok0, tok1, tap1, tok2]
  int32_t* d_b_alt1_k = nullptr;        // [W8-B] [kDf2MaxBatchB] (0..3)
  int32_t* d_b_alt2_drafts = nullptr;   // [M9-A3] [kDf2MaxBatchB * 4]: [tok0, tok1, tap2, tok2] (4th branch!)
  int32_t* d_b_alt2_k = nullptr;        // [M9-A3] [kDf2MaxBatchB] (0..3)
  // [M9-A3] Disjoint Overlapped Speculative Next-Round Draft Buffers (~320 KiB total; NEVER touches d_b_kc/d_b_vc!)
  __half*  d_ovl_kc = nullptr;          // [n_layers, kDf2MaxBlock, kv_heads, head_dim] FP16
  __half*  d_ovl_vc = nullptr;          // [n_layers, kDf2MaxBlock, kv_heads, head_dim] FP16
  int32_t* d_ovl_anchor_tok = nullptr;  // [1] speculative anchor (= eng_step_toks[k_eff])
  int32_t* d_ovl_pos0 = nullptr;        // [1] speculative pos0 (= cur_pos + k_eff)
  int32_t* d_ovl_start_pos = nullptr;   // [1] overlay start pos (= cur_pos)
  int32_t* d_ovl_len = nullptr;         // [1] overlay len (= k_eff)
  int32_t* d_ovl_spec_k_eff = nullptr;  // [1] speculated cur_k_eff (hit requires m_acc == spec_k_eff + 1)
  int32_t* d_ovl_active = nullptr;      // [1] 1 iff overlapped draft actually launched this round
  int32_t* d_ovl_drafts_out = nullptr;  // [kDf2MaxBlock] ovl_d[0] predicts bonus_tok, [1..nv-1] = next round drafts
  int32_t* d_ovl_n_valid = nullptr;     // [1] valid count in d_ovl_drafts_out
  int32_t* d_ovl_alt_drafts = nullptr;  // [4] [v16] disjoint OVL alt0 branch tokens (tap >= 1 -> shifted to tap-1 on HIT!)
  int32_t* d_ovl_alt_k = nullptr;       // [1] [v16] packed (tap_ovl << 8) | ak_ovl
  float*   d_ovl_p_min = nullptr;       // [1] p_min for overlapped speculative draft
  float*   d_b_alt_draft_q = nullptr;   // [kDf2MaxBatchB * 2] (sampled alt-child q(a1), q(a2))
  int32_t* d_b_alt_q_ids = nullptr;     // [kDf2MaxBatchB * 2 * kDf2MaxTopK]
  float*   d_b_alt_q_probs = nullptr;   // [kDf2MaxBatchB * 2 * kDf2MaxTopK]
  // [LANE-C] 2C+2F: Online W2 Z-Calibration + Live EMA Acceptance + CoactTree L0 Router Signatures
  float*    d_b_z_ratio_ema = nullptr;  // [kDf2MaxBatchB] (>= 1.0f)
  float*    d_b_ema_acc = nullptr;      // [kDf2MaxBatchB] (EMA accepted draft tokens)
  uint64_t* d_l0_router_sig = nullptr;  // [vocab] Layer-0 top-8 expert 64-bit bitmask (~1.98 MiB)
  int32_t* h_b_alt_drafts_p = nullptr;  // [kDf2MaxBatchB * 4]
  int32_t* h_b_alt_k_p = nullptr;       // [kDf2MaxBatchB]
  int32_t  graph_draft_batch_tree[kDf2MaxBatchB + 1][kDf2MaxBlock]{};
  const uint64_t* graph_draft_batch_l0sig_ptr[kDf2MaxBatchB + 1][kDf2MaxBlock]{};
  const int32_t*  graph_draft_batch_dyn_ptr[kDf2MaxBatchB + 1][kDf2MaxBlock]{};  // [W6-A]
  const int32_t*  graph_draft_batch_hist_ptr[kDf2MaxBatchB + 1][kDf2MaxBlock]{}; // [W8-B]

  // Disjoint pinned host staging buffers (Step-1 draft & Step-4 async inject NEVER alias!)
  int32_t* h_b_slot_ids_p = nullptr;    // [kDf2MaxBatchB]
  int32_t* h_b_anchor_tok_p = nullptr;  // [kDf2MaxBatchB]
  int32_t* h_b_pos0_p = nullptr;        // [kDf2MaxBatchB]
  float*   h_b_p_min_p = nullptr;       // [kDf2MaxBatchB]
  int32_t* h_b_drafts_p = nullptr;      // [kDf2MaxBatchB * kDf2MaxBlock]
  int32_t* h_b_n_valid_p = nullptr;     // [kDf2MaxBatchB]
  float*   h_b_draft_q_p = nullptr;     // [kDf2MaxBatchB * kDf2MaxBlock]
  int32_t* h_b_q_ids_p = nullptr;       // [kDf2MaxBatchB * kDf2MaxBlock * 16]
  float*   h_b_q_probs_p = nullptr;     // [kDf2MaxBatchB * kDf2MaxBlock * 16]
  int32_t* h_b_inj_src_idx_p = nullptr; // [kDf2MaxBatchM]
  int32_t* h_b_inj_slot_id_p = nullptr; // [kDf2MaxBatchM]
  int32_t* h_b_inj_pos_p = nullptr;     // [kDf2MaxBatchM]

  // Batched CUDA Graphs (B = 1..8, draft_k = 1..7 + 10 ragged KV-inject buckets)
  cudaGraph_t           graph_draft_batch[kDf2MaxBatchB + 1][kDf2MaxBlock]{};
  cudaGraphExec_t       exec_draft_batch[kDf2MaxBatchB + 1][kDf2MaxBlock]{};
  const uint8_t*        graph_draft_batch_lm_ptr[kDf2MaxBatchB + 1][kDf2MaxBlock]{};
  const SlotSpecParams* graph_draft_batch_params_ptr[kDf2MaxBatchB + 1][kDf2MaxBlock]{};
  const uint32_t*       graph_draft_batch_bmp_ptr[kDf2MaxBatchB + 1][kDf2MaxBlock]{};
  int32_t               graph_draft_batch_bmp_cap[kDf2MaxBatchB + 1][kDf2MaxBlock]{};
  cudaGraph_t           graph_inject_batch[kDf2InjBuckets]{};
  cudaGraphExec_t       exec_inject_batch[kDf2InjBuckets]{};

  size_t total_vram_bytes = 0;
  size_t batch_vram_bytes = 0;

  void destroy_batch_graphs() {
    for (int b = 0; b <= kDf2MaxBatchB; ++b) {
      for (int k = 0; k < kDf2MaxBlock; ++k) {
        if (exec_draft_batch[b][k]) { cudaGraphExecDestroy(exec_draft_batch[b][k]); exec_draft_batch[b][k] = nullptr; }
        if (graph_draft_batch[b][k]) { cudaGraphDestroy(graph_draft_batch[b][k]); graph_draft_batch[b][k] = nullptr; }
        graph_draft_batch_lm_ptr[b][k] = nullptr;
        graph_draft_batch_params_ptr[b][k] = nullptr;
        graph_draft_batch_bmp_ptr[b][k] = nullptr;
        graph_draft_batch_bmp_cap[b][k] = 0;
        graph_draft_batch_tree[b][k] = 0;
        graph_draft_batch_l0sig_ptr[b][k] = nullptr;
        graph_draft_batch_dyn_ptr[b][k] = nullptr;
        graph_draft_batch_hist_ptr[b][k] = nullptr;
      }
    }
    for (int i = 0; i < kDf2InjBuckets; ++i) {
      if (exec_inject_batch[i]) { cudaGraphExecDestroy(exec_inject_batch[i]); exec_inject_batch[i] = nullptr; }
      if (graph_inject_batch[i]) { cudaGraphDestroy(graph_inject_batch[i]); graph_inject_batch[i] = nullptr; }
    }
  }

  void destroy_graphs() {
    for (int i = 0; i < kDf2MaxBlock; ++i) {
      if (exec_draft[i]) { cudaGraphExecDestroy(exec_draft[i]); exec_draft[i] = nullptr; }
      if (graph_draft[i]) { cudaGraphDestroy(graph_draft[i]); graph_draft[i] = nullptr; }
      graph_draft_lm_ptr[i] = nullptr;
      graph_draft_dyn_ptr[i] = nullptr;
    }
    for (int i = 0; i <= kDf2MaxBlock; ++i) {
      if (exec_inject[i]) { cudaGraphExecDestroy(exec_inject[i]); exec_inject[i] = nullptr; }
      if (graph_inject[i]) { cudaGraphDestroy(graph_inject[i]); graph_inject[i] = nullptr; }
    }
    destroy_batch_graphs();
  }

  void cleanup_batch_pool() {
    destroy_batch_graphs();
    auto df = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto hf = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    df(d_b_kc); df(d_b_vc);
    df(d_b_h); df(d_b_x); df(d_b_dyn); df(d_b_conv);
    df(d_b_q); df(d_b_k); df(d_b_v); df(d_b_tmp_k); df(d_b_tmp_v);
    df(d_b_att_part_o); df(d_b_att_part_m); df(d_b_att_part_l);
    df(d_b_gate); df(d_b_up); df(d_b_sel_hid); df(d_b_logits);
#ifdef STRATA_HIP_AMD
    df(d_b_lm_x_h);
#endif
    df(d_b_part_vals); df(d_b_part_ids); df(d_b_top_vals); df(d_b_top_ids);
    df(d_b_feat_packed);
    df(d_b_pre_h); df(d_b_pre_x); df(d_b_pre_x_h); df(d_b_pre_k); df(d_b_pre_v);
    df(d_b_slot_ids); df(d_b_anchor_tok); df(d_b_pos0); df(d_b_p_min);
    df(d_b_df_toks); df(d_b_df_pos); df(d_b_drafts_out); df(d_b_n_valid);
    df(d_b_draft_q); df(d_b_q_ids); df(d_b_q_probs);
    df(d_b_inj_src_idx); df(d_b_inj_slot_id); df(d_b_inj_pos);
    df(d_b_alt_drafts); df(d_b_alt_k);
    df(d_b_alt1_drafts); df(d_b_alt1_k);
    df(d_b_alt2_drafts); df(d_b_alt2_k);
    df(d_ovl_kc); df(d_ovl_vc);
    df(d_ovl_anchor_tok); df(d_ovl_pos0); df(d_ovl_start_pos); df(d_ovl_len);
    df(d_ovl_spec_k_eff); df(d_ovl_active); df(d_ovl_drafts_out); df(d_ovl_n_valid);
    df(d_ovl_alt_drafts); df(d_ovl_alt_k);
    df(d_ovl_p_min);
    df(d_b_alt_draft_q); df(d_b_alt_q_ids); df(d_b_alt_q_probs);
    df(d_b_z_ratio_ema); df(d_b_ema_acc);
    df(d_b_lm_s2_cnt); df(d_b_wcand);
    hf(h_b_alt_drafts_p); hf(h_b_alt_k_p);
    hf(h_b_slot_ids_p); hf(h_b_anchor_tok_p); hf(h_b_pos0_p); hf(h_b_p_min_p);
    hf(h_b_drafts_p); hf(h_b_n_valid_p); hf(h_b_draft_q_p); hf(h_b_q_ids_p); hf(h_b_q_probs_p);
    hf(h_b_inj_src_idx_p); hf(h_b_inj_slot_id_p); hf(h_b_inj_pos_p);
    slot_kv_len.clear();
    batch_cap = 0;
    batch_vram_bytes = 0;
  }

  void cleanup() {
    cleanup_batch_pool();
    destroy_graphs();
    auto df = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    df(d_q8_arena); df(d_f32_arena); df(d_pred_cb); df(d_succ_cb);
    df(d_fc_bias);
    fc_override_active = false;
    df(d_own_lm_nvfp4);
    df(d_kc); df(d_vc); df(d_feat_buf);
    df(d_h); df(d_x); df(d_dyn); df(d_conv);
    df(d_q); df(d_k); df(d_v); df(d_tmp_k); df(d_tmp_v);
    df(d_att_part_o); df(d_att_part_m); df(d_att_part_l);
    df(d_gate); df(d_up); df(d_sel_hid); df(d_logits);
    df(d_w2_xq_scratch);
    w2_xq_bytes = 0;
#ifdef STRATA_HIP_AMD
    df(d_lm_x_h);
    df(d_hip_xq);
    hip_xq_bytes = 0;
    hip_use_nvfp4 = false;
#else
    df(d_cuda_x_h);
    cuda_x_h_bytes = 0;
    cuda_use_nvfp4 = false;
#endif
    df(d_part_vals); df(d_part_ids); df(d_top_vals); df(d_top_ids);
    df(d_lm_s2_cnt);
    df(d_l0_router_sig);
    df(d_anchor_tok); df(d_pos0); df(d_p_min); df(d_inj_pos0); df(d_df_toks); df(d_df_pos); df(d_drafts_out); df(d_n_valid);
    if (h_ctrl_pinned) { cudaFreeHost(h_ctrl_pinned); h_ctrl_pinned = nullptr; }
    loaded = false;
    enabled = false;
    kv_len = 0;
    feat_cap = 0;
    total_vram_bytes = 0;
  }

  // Lazy per-slot DFlash2 KV pool + batched scratch allocator (cap <= 12 slots, ~20 MiB/slot + ~67 MiB scratch)
  bool ensure_batch_pool(int32_t req_cap) {
    if (!loaded || req_cap <= 0) return false;
    int32_t max_cap = kDf2MaxBatchSlots;
    if (const char* ev = getenv("STRATA_DF2_BATCH_SLOTS"); ev && ev[0]) {
      max_cap = std::max<int32_t>(1, std::min<int32_t>(kDf2MaxBatchSlots, atoi(ev)));
    }
    const int32_t cap = std::min<int32_t>(max_cap, req_cap);
    if (cap <= batch_cap && d_b_kc != nullptr) return true;
    cleanup_batch_pool();

    const size_t kv_tot_slot = static_cast<size_t>(cfg.n_layers) * cfg.kv_heads * cfg.sliding_window * cfg.head_dim;
    const size_t kv_pool_elems = static_cast<size_t>(cap) * kv_tot_slot;
    const size_t H = static_cast<size_t>(cfg.hidden);
    const size_t MB = static_cast<size_t>(kDf2MaxBatchM);
    const size_t MD = static_cast<size_t>(kDf2MaxDraftM);
    const size_t q_w = static_cast<size_t>(cfg.heads) * cfg.head_dim;
    const size_t kv_w = static_cast<size_t>(cfg.kv_heads) * cfg.head_dim;
    const size_t dyn_w = 2ULL * cfg.conv_kernel * (H / cfg.conv_group_size);
    const size_t x_elems = std::max<size_t>(MB * H, MB * q_w);
    const size_t feat_w = static_cast<size_t>(cfg.n_extract) * H;
    const size_t out_slots = static_cast<size_t>(kDf2MaxBatchB) * static_cast<size_t>(kDf2MaxBlock);
    const size_t split_slots = static_cast<size_t>(kDf2AttnMaxBatchSplitSlots);

    if (cudaMalloc(&d_b_kc, kv_pool_elems * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_b_vc, kv_pool_elems * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_b_h, MB * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_x, x_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_dyn, MB * dyn_w * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_conv, MB * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_q, MB * q_w * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_k, MB * kv_w * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_v, MB * kv_w * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_tmp_k, MB * kv_w * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_b_tmp_v, MB * kv_w * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_b_att_part_o, split_slots * q_w * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_att_part_m, split_slots * static_cast<size_t>(cfg.heads) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_att_part_l, split_slots * static_cast<size_t>(cfg.heads) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_gate, MB * cfg.intermediate * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_up, MB * cfg.intermediate * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_sel_hid, MB * cfg.selector_rank * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_logits, MD * cfg.vocab * sizeof(float)) != cudaSuccess ||
#ifdef STRATA_HIP_AMD
        cudaMalloc(&d_b_lm_x_h, MB * H * sizeof(__half)) != cudaSuccess ||
#endif
        cudaMalloc(&d_b_part_vals, MB * 256ULL * kDf2Stage1TopK * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_part_ids,  MB * 256ULL * kDf2Stage1TopK * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_b_top_vals,  MB * kDf2MaxTopK * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_top_ids,   MB * kDf2MaxTopK * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_b_feat_packed, MB * feat_w * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_pre_h,       MB * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_pre_x,       MB * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_pre_x_h,     MB * feat_w * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_b_pre_k,       static_cast<size_t>(cfg.n_layers) * MB * kv_w * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_pre_v,       static_cast<size_t>(cfg.n_layers) * MB * kv_w * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_slot_ids,   static_cast<size_t>(kDf2MaxBatchB) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_b_anchor_tok, static_cast<size_t>(kDf2MaxBatchB) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_b_pos0,       static_cast<size_t>(kDf2MaxBatchB) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_b_p_min,      static_cast<size_t>(kDf2MaxBatchB) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_df_toks,    MB * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_b_df_pos,     MB * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_b_drafts_out, out_slots * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_b_n_valid,    static_cast<size_t>(kDf2MaxBatchB) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_b_draft_q,    out_slots * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_q_ids,      out_slots * kDf2MaxTopK * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_b_q_probs,    out_slots * kDf2MaxTopK * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_inj_src_idx, MB * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_b_inj_slot_id, MB * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_b_inj_pos,     MB * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_b_alt_drafts,  static_cast<size_t>(kDf2MaxBatchB) * 4 * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_b_alt_k,       static_cast<size_t>(kDf2MaxBatchB) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_b_alt1_drafts, static_cast<size_t>(kDf2MaxBatchB) * 4 * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_b_alt1_k,      static_cast<size_t>(kDf2MaxBatchB) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_b_alt2_drafts, static_cast<size_t>(kDf2MaxBatchB) * 4 * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_b_alt2_k,      static_cast<size_t>(kDf2MaxBatchB) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_ovl_kc,        static_cast<size_t>(cfg.n_layers) * kDf2MaxBlock * kv_w * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_ovl_vc,        static_cast<size_t>(cfg.n_layers) * kDf2MaxBlock * kv_w * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_ovl_anchor_tok, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_ovl_pos0,       sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_ovl_start_pos,  sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_ovl_len,        sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_ovl_spec_k_eff, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_ovl_active,     sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_ovl_drafts_out, static_cast<size_t>(kDf2MaxBlock) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_ovl_n_valid,    sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_ovl_alt_drafts, static_cast<size_t>(4) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_ovl_alt_k,      sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_ovl_p_min,      sizeof(float))   != cudaSuccess ||
        cudaMalloc(&d_b_alt_draft_q, static_cast<size_t>(kDf2MaxBatchB) * 2 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_alt_q_ids,   static_cast<size_t>(kDf2MaxBatchB) * 2 * kDf2MaxTopK * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_b_alt_q_probs, static_cast<size_t>(kDf2MaxBatchB) * 2 * kDf2MaxTopK * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_z_ratio_ema, static_cast<size_t>(kDf2MaxBatchB) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_ema_acc,     static_cast<size_t>(kDf2MaxBatchB) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b_lm_s2_cnt,   static_cast<size_t>(kDf2MaxDraftM) * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_b_wcand,       static_cast<size_t>(kDf2MaxDraftM) * kDf2MaxTopK * 256ULL * sizeof(float)) != cudaSuccess ||
        cudaMallocHost(&h_b_alt_drafts_p, static_cast<size_t>(kDf2MaxBatchB) * 4 * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_b_alt_k_p,      static_cast<size_t>(kDf2MaxBatchB) * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_b_slot_ids_p,    static_cast<size_t>(kDf2MaxBatchB) * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_b_anchor_tok_p,  static_cast<size_t>(kDf2MaxBatchB) * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_b_pos0_p,        static_cast<size_t>(kDf2MaxBatchB) * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_b_p_min_p,       static_cast<size_t>(kDf2MaxBatchB) * sizeof(float)) != cudaSuccess ||
        cudaMallocHost(&h_b_drafts_p,      out_slots * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_b_n_valid_p,     static_cast<size_t>(kDf2MaxBatchB) * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_b_draft_q_p,     out_slots * sizeof(float)) != cudaSuccess ||
        cudaMallocHost(&h_b_q_ids_p,       out_slots * kDf2MaxTopK * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_b_q_probs_p,     out_slots * kDf2MaxTopK * sizeof(float)) != cudaSuccess ||
        cudaMallocHost(&h_b_inj_src_idx_p, MB * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_b_inj_slot_id_p, MB * sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_b_inj_pos_p,     MB * sizeof(int32_t)) != cudaSuccess) {
      cleanup_batch_pool();
      return false;
    }

#ifdef STRATA_HIP_AMD
    const size_t need_xq = (std::max<size_t>(static_cast<size_t>(kInjectChunk) * feat_w, MB * static_cast<size_t>(cfg.intermediate)) + 256u) +
                           (std::max<size_t>(static_cast<size_t>(kInjectChunk) * feat_w, MB * static_cast<size_t>(cfg.intermediate)) >> 4) * sizeof(_Float16) + 512u;
    if (need_xq > hip_xq_bytes) {
      if (d_hip_xq) { cudaFree(d_hip_xq); d_hip_xq = nullptr; }
      if (cudaMalloc(&d_hip_xq, need_xq) != cudaSuccess) {
        hip_xq_bytes = 0;
        cleanup_batch_pool();
        return false;
      }
      hip_xq_bytes = need_xq;
    }
#endif

    // [LANE-C] 2C+2F: Seed safe default Online W2 Z-cal (1.0) & EMA acceptance (4.0) for all batch slots
    {
      float h_z_init[kDf2MaxBatchB];
      float h_a_init[kDf2MaxBatchB];
      for (int i = 0; i < kDf2MaxBatchB; ++i) { h_z_init[i] = 1.0f; h_a_init[i] = 4.0f; }
      cudaMemcpy(d_b_z_ratio_ema, h_z_init, sizeof(h_z_init), cudaMemcpyHostToDevice);
      cudaMemcpy(d_b_ema_acc,     h_a_init, sizeof(h_a_init), cudaMemcpyHostToDevice);
      cudaMemset(d_b_lm_s2_cnt, 0, static_cast<size_t>(kDf2MaxDraftM) * sizeof(uint32_t));
      cudaMemset(d_ovl_active, 0, sizeof(int32_t));
      cudaMemset(d_ovl_n_valid, 0, sizeof(int32_t));
    }

    batch_cap = cap;
    slot_kv_len.assign(static_cast<size_t>(cap), -1);
    const size_t kv_bytes = 2ULL * kv_pool_elems * sizeof(__half);
    const size_t scratch_bytes =
        (MB * H + x_elems + MB * dyn_w + MB * H + MB * q_w + 2ULL * MB * kv_w +
         split_slots * q_w + 2ULL * split_slots * static_cast<size_t>(cfg.heads) +
         2ULL * MB * cfg.intermediate + MB * cfg.selector_rank + MD * cfg.vocab +
         MB * 256ULL * cfg.selector_top_k * 2ULL + MB * feat_w) * sizeof(float) +
        2ULL * MB * kv_w * sizeof(__half);
    batch_vram_bytes = kv_bytes + scratch_bytes;
    fprintf(stderr, "[DFLASH2] Batched pool ready: slots=%d (max_B=%d) kv=%.1f MiB scratch=%.1f MiB total=%.1f MiB\n",
            batch_cap, kDf2MaxBatchB, kv_bytes / 1048576.0, scratch_bytes / 1048576.0, batch_vram_bytes / 1048576.0);
    return true;
  }

  bool ensure_feat_cap(int32_t need_M) {
    if (need_M <= feat_cap && d_feat_buf != nullptr) return true;
    destroy_graphs();
    if (d_feat_buf) { cudaFree(d_feat_buf); d_feat_buf = nullptr; }
    const int32_t cap = std::max<int32_t>(need_M, 512);
    const size_t bytes = static_cast<size_t>(cap) * static_cast<size_t>(cfg.n_extract) * cfg.hidden * sizeof(float);
    if (cudaMalloc(&d_feat_buf, bytes) != cudaSuccess) return false;
    feat_cap = cap;
    return true;
  }

  // [W8-B] Convert DFlash2 Q8Mat (NVFP4 or Planar-P6) -> RawMatrixDesc for Blackwell W4A16 MMA kernels
  static inline RawMatrixDesc q8mat_to_nvfp4_desc(const Q8Mat& W) {
    RawMatrixDesc md{};
    md.qtype             = GGML_NVFP4;
    md.rows              = W.rows;
    md.cols              = W.cols;
    md.row_bytes         = W.nv_rb;
    md.ptr               = W.nv;
    md.uniform_s2        = W.uniform_s2;
    md.p6_dense_active   = W.p6_active;
    md.p6_dense_base_off = W.p6_base_off;
    return md;
  }

  inline void run_q8_gemm(
      const Q8Mat& W, const float* x_f32, int32_t M, float* y_f32, cudaStream_t stream,
      bool skip_quant = false) const {
#ifdef STRATA_HIP_AMD
    if (hip_use_nvfp4 && W.nv != nullptr && d_hip_xq != nullptr) {
      const size_t xq_b = (static_cast<size_t>(M) * static_cast<size_t>(W.cols) + 255u) & ~size_t(255u);
      int8_t*   x_q = reinterpret_cast<int8_t*>(d_hip_xq);
      _Float16* x_s = reinterpret_cast<_Float16*>(d_hip_xq + xq_b);
      if (M <= 8) {
        if (!skip_quant) {
          const uint32_t gq = static_cast<uint32_t>((static_cast<int64_t>(M) * (W.cols >> 4) + 15) >> 4);
          k_rdna35_quant_to_q8_b16<false, false><<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, W.cols);
        }
        auto run_v18 = [&](auto bm_tag) {
          constexpr int BM = decltype(bm_tag)::value;
          if (W.rows <= 1024) {
            k_rdna35_gemm_nvfp4_sudot4_v18<BM, 4><<<(W.rows + 3) >> 2, 128, 0, stream>>>(
                W.nv, W.rows, W.cols, W.nv_rb, x_q, x_s, 0, M, y_f32, 1.0f);
          } else {
            k_rdna35_gemm_nvfp4_sudot4_v18<BM, 8><<<(W.rows + 7) >> 3, 256, 0, stream>>>(
                W.nv, W.rows, W.cols, W.nv_rb, x_q, x_s, 0, M, y_f32, 1.0f);
          }
        };
        if      (M == 1) run_v18(std::integral_constant<int, 1>{});
        else if (M == 2) run_v18(std::integral_constant<int, 2>{});
        else if (M == 3) run_v18(std::integral_constant<int, 3>{});
        else if (M == 4) run_v18(std::integral_constant<int, 4>{});
        else if (M == 5) run_v18(std::integral_constant<int, 5>{});
        else if (M == 6) run_v18(std::integral_constant<int, 6>{});
        else if (M == 7) run_v18(std::integral_constant<int, 7>{});
        else             run_v18(std::integral_constant<int, 8>{});
      } else {
        if (!skip_quant) {
          const uint32_t gq = static_cast<uint32_t>((static_cast<int64_t>(M) * (W.cols >> 5) + 7) >> 3);
          k_rdna35_quant_to_q8_b32<false, false><<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, W.cols);
        }
        if (M <= 16) {
          k_rdna35_gemm_nvfp4_iu8_wmma_v17<16, 64, 1><<<dim3((W.rows + 63) >> 6, 1), 128, 0, stream>>>(
              W.nv, W.rows, W.cols, W.nv_rb, x_q, x_s, M, y_f32, 1.0f);
        } else {
          k_rdna35_gemm_nvfp4_iu8_wmma_v17<32, 64, 1><<<dim3((W.rows + 63) >> 6, (M + 31) >> 5), 128, 0, stream>>>(
              W.nv, W.rows, W.cols, W.nv_rb, x_q, x_s, M, y_f32, 1.0f);
        }
      }
      return;
    }
#else
    if (cuda_use_nvfp4 && W.nv != nullptr && d_cuda_x_h != nullptr &&
        (W.cols & 63) == 0 && (W.nv_rb & 15) == 0 && M >= 1) {
      if (!skip_quant) {
        const int64_t n = static_cast<int64_t>(M) * W.cols;
        k_df2_f32_to_fp16_clamped<<<static_cast<unsigned>(((n >> 2) + 255) / 256), 256, 0, stream>>>(
            x_f32, d_cuda_x_h, n);
      }
      RawMatrixDesc md = q8mat_to_nvfp4_desc(W);
#ifdef STRATA_HAS_DF2_DR_P6
      if (df2_dr_p6_enabled()) {
        dispatch_multi_nvfp4_f16in_df2_dr_p6_cuda(&md, y_f32, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                  d_cuda_x_h, M, 1.0f, stream);
        return;
      }
#endif
      dispatch_multi_nvfp4_f16in_cuda(&md, y_f32, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                      d_cuda_x_h, M, 1.0f, stream);
      return;
    }
#endif
    (void)skip_quant;
    const unsigned gx = static_cast<unsigned>((W.rows + 7) / 8);
    if (M == 1) {
      k_df2_gemm_q8_128_dp4a<1><<<gx, 256, 0, stream>>>(W.q, W.sc, x_f32, y_f32, W.rows, W.cols, 1);
    } else if (M == 2) {
      k_df2_gemm_q8_128_dp4a<2><<<gx, 256, 0, stream>>>(W.q, W.sc, x_f32, y_f32, W.rows, W.cols, 2);
    } else if (M <= 4) {
      k_df2_gemm_q8_128_dp4a<4><<<gx, 256, 0, stream>>>(W.q, W.sc, x_f32, y_f32, W.rows, W.cols, M);
    } else if (M == 5) {
      k_df2_gemm_q8_128_dp4a<5><<<gx, 256, 0, stream>>>(W.q, W.sc, x_f32, y_f32, W.rows, W.cols, 5);
    } else if (M <= 8) {
      k_df2_gemm_q8_128_dp4a<8><<<gx, 256, 0, stream>>>(W.q, W.sc, x_f32, y_f32, W.rows, W.cols, M);
    } else {
      for (int32_t off = 0; off < M; off += 16) {
        const int32_t cnt = std::min<int32_t>(16, M - off);
        if (cnt <= 8) {
          k_df2_gemm_q8_128_dp4a<8><<<gx, 256, 0, stream>>>(
              W.q, W.sc,
              x_f32 + static_cast<size_t>(off) * W.cols,
              y_f32 + static_cast<size_t>(off) * W.rows,
              W.rows, W.cols, cnt);
        } else {
          k_df2_gemm_q8_128_dp4a<16><<<gx, 256, 0, stream>>>(
              W.q, W.sc,
              x_f32 + static_cast<size_t>(off) * W.cols,
              y_f32 + static_cast<size_t>(off) * W.rows,
              W.rows, W.cols, cnt);
        }
      }
    }
  }

  inline void run_dual_q8_gemm(
      const Q8Mat& W0, float* y0, const Q8Mat& W1, float* y1,
      const float* x_f32, int32_t M, cudaStream_t stream, bool skip_quant = false) const {
#ifdef STRATA_HIP_AMD
    if (hip_use_nvfp4 && W0.nv != nullptr && W1.nv != nullptr && W0.cols == W1.cols && d_hip_xq != nullptr && M <= 8) {
      const size_t xq_b = (static_cast<size_t>(M) * static_cast<size_t>(W0.cols) + 255u) & ~size_t(255u);
      int8_t*   x_q = reinterpret_cast<int8_t*>(d_hip_xq);
      _Float16* x_s = reinterpret_cast<_Float16*>(d_hip_xq + xq_b);
      if (!skip_quant) {
        const uint32_t gq = static_cast<uint32_t>((static_cast<int64_t>(M) * (W0.cols >> 4) + 15) >> 4);
        k_rdna35_quant_to_q8_b16<false, false><<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, W0.cols);
      }
      const int32_t tot = W0.rows + W1.rows;
      auto run_dv18 = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        if (tot <= 1024) {
          k_rdna35_gemm_dual_nvfp4_sudot4_v18<BM, 4><<<(tot + 3) >> 2, 128, 0, stream>>>(
              W0.nv, W0.rows, W0.nv_rb, y0, W1.nv, W1.rows, W1.nv_rb, y1, W0.cols, x_q, x_s, 0, M, 1.0f);
        } else {
          k_rdna35_gemm_dual_nvfp4_sudot4_v18<BM, 8><<<(tot + 7) >> 3, 256, 0, stream>>>(
              W0.nv, W0.rows, W0.nv_rb, y0, W1.nv, W1.rows, W1.nv_rb, y1, W0.cols, x_q, x_s, 0, M, 1.0f);
        }
      };
      if      (M == 1) run_dv18(std::integral_constant<int, 1>{});
      else if (M == 2) run_dv18(std::integral_constant<int, 2>{});
      else if (M == 3) run_dv18(std::integral_constant<int, 3>{});
      else if (M == 4) run_dv18(std::integral_constant<int, 4>{});
      else if (M == 5) run_dv18(std::integral_constant<int, 5>{});
      else if (M == 6) run_dv18(std::integral_constant<int, 6>{});
      else if (M == 7) run_dv18(std::integral_constant<int, 7>{});
      else             run_dv18(std::integral_constant<int, 8>{});
      return;
    }
#else
    if (cuda_use_nvfp4 && W0.nv != nullptr && W1.nv != nullptr && W0.cols == W1.cols &&
        d_cuda_x_h != nullptr && (W0.cols & 63) == 0 && (W0.nv_rb & 15) == 0 && (W1.nv_rb & 15) == 0 && M >= 1) {
      if (!skip_quant) {
        const int64_t n = static_cast<int64_t>(M) * W0.cols;
        k_df2_f32_to_fp16_clamped<<<static_cast<unsigned>(((n >> 2) + 255) / 256), 256, 0, stream>>>(
            x_f32, d_cuda_x_h, n);
      }
      RawMatrixDesc m0 = q8mat_to_nvfp4_desc(W0);
      RawMatrixDesc m1 = q8mat_to_nvfp4_desc(W1);
#ifdef STRATA_HAS_DF2_DR_P6
      if (df2_dr_p6_enabled()) {
        dispatch_multi_nvfp4_f16in_df2_dr_p6_cuda(&m0, y0, &m1, y1, nullptr, nullptr, nullptr, nullptr,
                                                  d_cuda_x_h, M, 1.0f, stream);
        return;
      }
#endif
      dispatch_multi_nvfp4_f16in_cuda(&m0, y0, &m1, y1, nullptr, nullptr, nullptr, nullptr,
                                      d_cuda_x_h, M, 1.0f, stream);
      return;
    }
#endif
    run_q8_gemm(W0, x_f32, M, y0, stream, skip_quant);
    run_q8_gemm(W1, x_f32, M, y1, stream, true);
  }

  // [v16] Helper launching NVFP4/Planar-P6 GEMM directly from an arbitrary disjoint FP16 input buffer `x_h_in`.
  inline void run_q8_gemm_f16in(
      const Q8Mat& W, const __half* x_h_in, int32_t M, float* y_f32, cudaStream_t stream) const {
#ifndef STRATA_HIP_AMD
    RawMatrixDesc md = q8mat_to_nvfp4_desc(W);
#ifdef STRATA_HAS_DF2_DR_P6
    if (df2_dr_p6_enabled()) {
      dispatch_multi_nvfp4_f16in_df2_dr_p6_cuda(&md, y_f32, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                x_h_in, M, 1.0f, stream);
      return;
    }
#endif
    dispatch_multi_nvfp4_f16in_cuda(&md, y_f32, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                    x_h_in, M, 1.0f, stream);
#else
    (void)W; (void)x_h_in; (void)M; (void)y_f32; (void)stream;
#endif
  }

  // [v16] Fused DF2 MLP block: `gate + up + SwiGLU -> FP16(gate_scratch)` + `down(FP16(gate_scratch))`!
  // Eliminates 5x FP32 gate/up DRAM round-trips + 5x SwiGLU kernel launches per draft while keeping
  // `d_cuda_x_h` (read) and `gate_scratch` (written as FP16) 100% disjoint and race-free.
  inline void run_fused_gate_up_swiglu_down(
      const Q8Mat& W_gate, const Q8Mat& W_up, const Q8Mat& W_down,
      float* gate_scratch, float* up_scratch,
      const float* x_f32, int32_t M, float* y_out,
      bool fuse_f16_h, bool fuse_f16_i, bool skip_f32_swiglu,
      int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
      cudaStream_t stream) const {
#if !defined(STRATA_HIP_AMD) && defined(STRATA_ENABLE_V16_ABLATIONS)
    const bool can_fuse =
        (df2_fuse_gate_up_swiglu_enabled() && cuda_use_nvfp4 && fuse_f16_h &&
         d_cuda_x_h != nullptr && gate_scratch != nullptr && M >= 1 &&
         W_gate.nv != nullptr && W_up.nv != nullptr && W_down.nv != nullptr &&
         W_gate.rows == W_up.rows && W_gate.cols == W_up.cols && W_down.cols == W_gate.rows &&
         W_gate.p6_active == W_up.p6_active &&
         (W_gate.cols & 63) == 0 && (W_gate.nv_rb & 15) == 0 && (W_up.nv_rb & 15) == 0 &&
         (W_down.cols & 63) == 0 && (W_down.nv_rb & 15) == 0 &&
         (!W_gate.p6_active || (W_gate.cols & 255) == 0) &&
         (!W_down.p6_active || (W_down.cols & 255) == 0));
    if (can_fuse) {
      __half* swi_h = reinterpret_cast<__half*>(gate_scratch);
      const unsigned gx = static_cast<unsigned>((W_gate.rows + 63) / 64);
      auto launch_gu = [&](auto p6_tag) {
        constexpr bool P6 = decltype(p6_tag)::value;
        if (M <= 8) {
          k_df2_gate_up_swiglu_nvfp4_f16in<1, P6><<<dim3(gx, 1u), 128, 0, stream>>>(
              W_gate.nv, W_up.nv, W_gate.rows, W_gate.cols, W_gate.nv_rb, W_up.nv_rb,
              d_cuda_x_h, M, swi_h, is_neutr, tbl, d_ex, d_tl,
              W_gate.uniform_s2, W_gate.p6_base_off, W_up.uniform_s2, W_up.p6_base_off);
        } else {
          const unsigned gy = static_cast<unsigned>((M + 15) / 16);
          k_df2_gate_up_swiglu_nvfp4_f16in<2, P6><<<dim3(gx, gy), 128, 0, stream>>>(
              W_gate.nv, W_up.nv, W_gate.rows, W_gate.cols, W_gate.nv_rb, W_up.nv_rb,
              d_cuda_x_h, M, swi_h, is_neutr, tbl, d_ex, d_tl,
              W_gate.uniform_s2, W_gate.p6_base_off, W_up.uniform_s2, W_up.p6_base_off);
        }
      };
      if (W_gate.p6_active != 0u) launch_gu(std::true_type{});
      else                        launch_gu(std::false_type{});
      run_q8_gemm_f16in(W_down, swi_h, M, y_out, stream);
      return;
    }
#endif
    run_dual_q8_gemm(W_gate, gate_scratch, W_up, up_scratch, x_f32, M, stream, fuse_f16_h);
#ifdef STRATA_HIP_AMD
    __half* swi_f16_dst = nullptr;
#else
    __half* swi_f16_dst = fuse_f16_i ? d_cuda_x_h : nullptr;
#endif
    launch_df2_swiglu_f32(
        gate_scratch, up_scratch, W_gate.rows, M, is_neutr, tbl, d_ex, d_tl,
        swi_f16_dst, stream, skip_f32_swiglu);
    run_q8_gemm(W_down, gate_scratch, M, y_out, stream, fuse_f16_i);
  }

  inline void run_tri_q8_gemm(
      const Q8Mat& W0, float* y0, const Q8Mat& W1, float* y1, const Q8Mat& W2, float* y2,
      const float* x_f32, int32_t M, cudaStream_t stream, bool skip_quant = false) const {
#ifndef STRATA_HIP_AMD
    if (cuda_use_nvfp4 && W0.nv != nullptr && W1.nv != nullptr && W2.nv != nullptr &&
        W0.cols == W1.cols && W0.cols == W2.cols && d_cuda_x_h != nullptr &&
        (W0.cols & 63) == 0 && (W0.nv_rb & 15) == 0 && (W1.nv_rb & 15) == 0 && (W2.nv_rb & 15) == 0 && M >= 1) {
      if (!skip_quant) {
        const int64_t n = static_cast<int64_t>(M) * W0.cols;
        k_df2_f32_to_fp16_clamped<<<static_cast<unsigned>(((n >> 2) + 255) / 256), 256, 0, stream>>>(
            x_f32, d_cuda_x_h, n);
      }
      RawMatrixDesc m0 = q8mat_to_nvfp4_desc(W0);
      RawMatrixDesc m1 = q8mat_to_nvfp4_desc(W1);
      RawMatrixDesc m2 = q8mat_to_nvfp4_desc(W2);
#ifdef STRATA_HAS_DF2_DR_P6
      if (df2_dr_p6_enabled()) {
        dispatch_multi_nvfp4_f16in_df2_dr_p6_cuda(&m0, y0, &m1, y1, &m2, y2, nullptr, nullptr,
                                                  d_cuda_x_h, M, 1.0f, stream);
        return;
      }
#endif
      dispatch_multi_nvfp4_f16in_cuda(&m0, y0, &m1, y1, &m2, y2, nullptr, nullptr,
                                      d_cuda_x_h, M, 1.0f, stream);
      return;
    }
#endif
    run_q8_gemm(W0, x_f32, M, y0, stream, skip_quant);
    run_dual_q8_gemm(W1, y1, W2, y2, x_f32, M, stream, true);
  }

  inline void run_lm_head(
      cublasHandle_t cublas, const RawMatrixDesc& W,
      const float* x_f32, int32_t M, float* y, cudaStream_t stream,
      bool* out_hip_b16_ready = nullptr,
      bool x_h_ready = false,
      float* fuse_part_vals = nullptr,
      int32_t* fuse_part_ids = nullptr,
      int32_t fuse_stage2_k = 0,
      int32_t fuse_logits_row_cap = 0,
      bool* out_stage1_fused = nullptr,
      int32_t* out_fuse_n_blks = nullptr,
      const float** out_fuse_pv = nullptr,
      const int32_t** out_fuse_pi = nullptr,
      uint32_t* fuse_s2_cnt = nullptr,
      float* fuse_top_vals = nullptr,
      int32_t* fuse_top_ids = nullptr,
      const Q8Mat* fuse_sel_w = nullptr,
      float* fuse_sel_y = nullptr,
      bool* out_stage2_fused = nullptr,
      bool* out_sel_fused = nullptr,
      const float** out_fuse_pmv = nullptr,
      const int32_t** out_fuse_pmi = nullptr) const {
    if (out_stage1_fused) *out_stage1_fused = false;
    if (out_stage2_fused) *out_stage2_fused = false;
    if (out_sel_fused)    *out_sel_fused    = false;
    if (out_fuse_n_blks)  *out_fuse_n_blks  = 256;
    if (out_fuse_pv)      *out_fuse_pv      = fuse_part_vals;
    if (out_fuse_pi)      *out_fuse_pi      = fuse_part_ids;
    if (out_fuse_pmv)     *out_fuse_pmv     = nullptr;
    if (out_fuse_pmi)     *out_fuse_pmi     = nullptr;
    if (W.qtype == GGML_W2 && x_f32 != nullptr && d_w2_xq_scratch != nullptr &&
        (W.cols & 127) == 0 && (W.rows & 31) == 0 && M >= 1) {
#ifdef STRATA_HIP_AMD
      if (out_hip_b16_ready) *out_hip_b16_ready = false;
#else
      if (out_hip_b16_ready) *out_hip_b16_ready = x_h_ready;
#endif
      dispatch_gemm_q8_1_cuda(W, Q8_1Mat{}, x_f32, M, y, 1.0f, stream, cublas, nullptr,
                              reinterpret_cast<__half*>(d_w2_xq_scratch));
      return;
    }
#ifdef STRATA_HIP_AMD
    if (W.qtype == GGML_NVFP4 && x_f32 != nullptr && d_hip_xq != nullptr &&
        (W.cols & 31) == 0 && (W.row_bytes & 15) == 0 && M >= 1) {
      const size_t xq_b = (static_cast<size_t>(M) * static_cast<size_t>(W.cols) + 255u) & ~size_t(255u);
      int8_t*   x_q = reinterpret_cast<int8_t*>(d_hip_xq);
      _Float16* x_s = reinterpret_cast<_Float16*>(d_hip_xq + xq_b);
      if (M <= 8) {
        const uint32_t gq = static_cast<uint32_t>((static_cast<int64_t>(M) * (W.cols >> 4) + 15) >> 4);
        k_rdna35_quant_to_q8_b16<false, false><<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, W.cols);
        auto run_v18 = [&](auto bm_tag) {
          constexpr int BM = decltype(bm_tag)::value;
          k_rdna35_gemm_nvfp4_sudot4_v18<BM, 8><<<(W.rows + 7) >> 3, 256, 0, stream>>>(
              W.ptr, W.rows, W.cols, W.row_bytes, x_q, x_s, 0, M, y, 1.0f);
        };
        if      (M == 1) run_v18(std::integral_constant<int, 1>{});
        else if (M == 2) run_v18(std::integral_constant<int, 2>{});
        else if (M == 3) run_v18(std::integral_constant<int, 3>{});
        else if (M == 4) run_v18(std::integral_constant<int, 4>{});
        else if (M == 5) run_v18(std::integral_constant<int, 5>{});
        else if (M == 6) run_v18(std::integral_constant<int, 6>{});
        else if (M == 7) run_v18(std::integral_constant<int, 7>{});
        else             run_v18(std::integral_constant<int, 8>{});
        if (out_hip_b16_ready) *out_hip_b16_ready = true;
      } else {
        const uint32_t gq = static_cast<uint32_t>((static_cast<int64_t>(M) * (W.cols >> 5) + 7) >> 3);
        k_rdna35_quant_to_q8_b32<false, false><<<gq, 256, 0, stream>>>(x_f32, x_q, x_s, M, W.cols);
        if (M <= 16) {
          k_rdna35_gemm_nvfp4_iu8_wmma_v17<16, 64, 1><<<dim3((W.rows + 63) >> 6, 1), 128, 0, stream>>>(
              W.ptr, W.rows, W.cols, W.row_bytes, x_q, x_s, M, y, 1.0f);
        } else {
          k_rdna35_gemm_nvfp4_iu8_wmma_v17<32, 64, 1><<<dim3((W.rows + 63) >> 6, (M + 31) >> 5), 128, 0, stream>>>(
              W.ptr, W.rows, W.cols, W.row_bytes, x_q, x_s, M, y, 1.0f);
        }
        if (out_hip_b16_ready) *out_hip_b16_ready = true;  // b32 quant matches run_q8_gemm's M>8 b32 path!
      }
      return;
    }
    if (W.qtype == GGML_I4_H && x_f32 != nullptr) {
      __half* lm_xh = (M > cfg.block_size && d_b_lm_x_h != nullptr) ? d_b_lm_x_h : d_lm_x_h;
      if (lm_xh != nullptr) {
        dispatch_gemm_q8_1_cuda(W, Q8_1Mat{}, x_f32, M, y, 1.0f, stream, cublas, nullptr, lm_xh);
        return;
      }
    }
#else
    // Exact FP16-activation W4A16 MMA across ALL M >= 1 (1 weight pass up to M=40, 2 passes for M=41..64!)
    // [W8-C] Support both Planar-P6 (p6_dense_active != 0) and raw NVFP4 lm_head cleanly!
    if (W.qtype == GGML_NVFP4 && x_f32 != nullptr && (W.cols & 63) == 0 && (W.row_bytes & 15) == 0 && M >= 1 &&
        (!W.p6_dense_active || (W.cols & 255) == 0)) {
      const unsigned gx = static_cast<unsigned>((W.rows + 127) / 128);
      const bool use_lm_ef =
          (cuda_use_nvfp4 && df2_lm_ef_enabled() && d_cuda_x_h != nullptr &&
           static_cast<size_t>(M) * static_cast<size_t>(W.cols) * sizeof(__half) <= cuda_x_h_bytes);
      if (use_lm_ef) {
        if (!x_h_ready) {
          const int64_t n = static_cast<int64_t>(M) * W.cols;
          k_df2_f32_to_fp16_clamped<<<static_cast<unsigned>(((n >> 2) + 255) / 256), 256, 0, stream>>>(
              x_f32, d_cuda_x_h, n);
        }
        static bool df2_lm_ef_carveout_set = false;
        if (!df2_lm_ef_carveout_set) {
          cudaStreamCaptureStatus cs_df2 = cudaStreamCaptureStatusNone;
          if (cudaStreamIsCapturing(stream, &cs_df2) == cudaSuccess && cs_df2 == cudaStreamCaptureStatusNone) {
            const int c = df2_lm_carveout_pref();
            if (c >= 0) {
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef<1, false, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef<2, false, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef<3, false, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef<4, false, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef<5, false, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef<1, true,  2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef<2, true,  2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef<3, true,  2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef<4, true,  2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef<5, true,  2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef<1, false, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef<2, false, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef<1, true,  4>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef<2, true,  4>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16<1, false, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16<2, false, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16<3, false, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16<4, false, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16<5, false, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16<1, true,  2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16<2, true,  2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16<3, true,  2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16<4, true,  2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16<5, true,  2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16<1, false, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16<2, false, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16<1, true,  4>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16<2, true,  4>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16_s2<1, false, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16_s2<2, false, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16_s2<1, true,  2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16_s2<2, true,  2>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16_s2<1, false, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16_s2<2, false, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16_s2<1, true,  4>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
              (void)cudaFuncSetAttribute(k_df2_lm_head_nvfp4_f16in_ef_topk16_s2<2, true,  4>, cudaFuncAttributePreferredSharedMemoryCarveout, c);
            }
            df2_lm_ef_carveout_set = true;
          }
        }
        const uint8_t df2_lm_moe_ef = df2_lm_moe_ef_flag();
        const bool lm_k4 = (df2_lm_kstep_pref() == 4);
        // [v15] Decoupled check: Stage-1 always emits kDf2Stage1TopK=16/CTA regardless of stage2_k (<= kDf2MaxTopK=64)!
        const bool use_fuse_topk =
            (df2_lm_fuse_topk_enabled() &&
             fuse_part_vals != nullptr && fuse_part_ids != nullptr &&
             fuse_stage2_k >= 1 && fuse_stage2_k <= kDf2MaxTopK &&
             out_stage1_fused != nullptr);
        if (use_fuse_topk) {
          const int32_t eff_kstep = (M <= 16 && lm_k4) ? 4 : 2;
          const int32_t ctas_pref = df2_lm_fuse_ctas_pref();
          const int32_t n_sms = strata_qwen_effective_num_sms();
          int32_t n_blks = (ctas_pref > 0)
              ? ctas_pref
              : ((n_sms > 0) ? ((eff_kstep == 4 ? 2 : 3) * n_sms) : 256);
          if (n_blks > static_cast<int32_t>(gx)) n_blks = static_cast<int32_t>(gx);
          if (n_blks > 512) n_blks = 512;
          if (n_blks < 1) n_blks = 1;
          float* eff_pv = fuse_part_vals;
          int32_t* eff_pi = fuse_part_ids;
          float* eff_pmv = nullptr;
          int32_t* eff_pmi = nullptr;
          const bool use_fuse_s2 =
              (df2_lm_fuse_s2_enabled() && M <= 16 &&
               fuse_s2_cnt != nullptr && fuse_top_vals != nullptr && fuse_top_ids != nullptr &&
               out_stage2_fused != nullptr);
          const bool want_hdr = df2_s2_hdr_enabled() && !use_fuse_s2;
          const size_t y_cap = (M > 0 && fuse_logits_row_cap > 0)
              ? static_cast<size_t>(M) * static_cast<size_t>(fuse_logits_row_cap)
              : 0u;
          if (n_blks > 256) {
            const size_t hdr_stride = (static_cast<size_t>(M) * static_cast<size_t>(n_blks) + 3u) & ~size_t(3u);
            const size_t need_floats = static_cast<size_t>(M) * static_cast<size_t>(n_blks) * 32u +
                                       (want_hdr ? (2u * hdr_stride) : 0u);
            if (y != nullptr && M > 0 && need_floats <= y_cap) {
              eff_pv = y;
              eff_pi = reinterpret_cast<int32_t*>(y + static_cast<size_t>(M) * static_cast<size_t>(n_blks) * 16u);
              if (want_hdr) {
                eff_pmv = y + static_cast<size_t>(M) * static_cast<size_t>(n_blks) * 32u;
                eff_pmi = reinterpret_cast<int32_t*>(eff_pmv + hdr_stride);
              }
            } else {
              n_blks = 256;
            }
          }
          if (want_hdr && eff_pmv == nullptr && y != nullptr && M > 0) {
            const size_t hdr_stride = (static_cast<size_t>(M) * static_cast<size_t>(n_blks) + 3u) & ~size_t(3u);
            if (2u * hdr_stride <= y_cap) {
              eff_pmv = y;
              eff_pmi = reinterpret_cast<int32_t*>(eff_pmv + hdr_stride);
            }
          }
          const unsigned gx_f = static_cast<unsigned>(n_blks);
          if (use_fuse_s2) {
            const int32_t sel_gx =
                (fuse_sel_w != nullptr && fuse_sel_w->nv != nullptr && fuse_sel_y != nullptr &&
                 fuse_sel_w->p6_active == 0u && fuse_sel_w->cols == W.cols &&
                 fuse_sel_w->rows > 0 && (fuse_sel_w->rows & 127) == 0 && (fuse_sel_w->nv_rb & 15) == 0)
                    ? (fuse_sel_w->rows >> 7)
                    : 0;
            const int32_t tail_wave = static_cast<int32_t>(gx) % n_blks;
            const bool can_fuse_sel =
                (sel_gx > 0 && sel_gx <= n_blks && tail_wave > 0 && (n_blks - tail_wave) >= sel_gx);
            const uint8_t* sel_wp = can_fuse_sel ? fuse_sel_w->nv : nullptr;
            const int32_t sel_r   = can_fuse_sel ? fuse_sel_w->rows : 0;
            const int32_t sel_rb  = can_fuse_sel ? fuse_sel_w->nv_rb : 0;
            float* sel_yp         = can_fuse_sel ? fuse_sel_y : nullptr;
            auto run_lm_ef_s2 = [&](auto p6_tag) {
              constexpr bool P6 = decltype(p6_tag)::value;
              if (M <= 8) {
                if (lm_k4) {
                  k_df2_lm_head_nvfp4_f16in_ef_topk16_s2<1, P6, 4><<<dim3(gx_f, 1), 256, 0, stream>>>(
                      W.ptr, W.rows, W.cols, W.row_bytes, d_cuda_x_h, M, eff_pv, eff_pi,
                      fuse_s2_cnt, fuse_top_vals, fuse_top_ids, fuse_stage2_k,
                      sel_wp, sel_r, sel_rb, sel_yp, 1.0f, W.uniform_s2, W.p6_dense_base_off, df2_lm_moe_ef);
                } else {
                  k_df2_lm_head_nvfp4_f16in_ef_topk16_s2<1, P6, 2><<<dim3(gx_f, 1), 256, 0, stream>>>(
                      W.ptr, W.rows, W.cols, W.row_bytes, d_cuda_x_h, M, eff_pv, eff_pi,
                      fuse_s2_cnt, fuse_top_vals, fuse_top_ids, fuse_stage2_k,
                      sel_wp, sel_r, sel_rb, sel_yp, 1.0f, W.uniform_s2, W.p6_dense_base_off, df2_lm_moe_ef);
                }
              } else {
                if (lm_k4) {
                  k_df2_lm_head_nvfp4_f16in_ef_topk16_s2<2, P6, 4><<<dim3(gx_f, 1), 256, 0, stream>>>(
                      W.ptr, W.rows, W.cols, W.row_bytes, d_cuda_x_h, M, eff_pv, eff_pi,
                      fuse_s2_cnt, fuse_top_vals, fuse_top_ids, fuse_stage2_k,
                      sel_wp, sel_r, sel_rb, sel_yp, 1.0f, W.uniform_s2, W.p6_dense_base_off, df2_lm_moe_ef);
                } else {
                  k_df2_lm_head_nvfp4_f16in_ef_topk16_s2<2, P6, 2><<<dim3(gx_f, 1), 256, 0, stream>>>(
                      W.ptr, W.rows, W.cols, W.row_bytes, d_cuda_x_h, M, eff_pv, eff_pi,
                      fuse_s2_cnt, fuse_top_vals, fuse_top_ids, fuse_stage2_k,
                      sel_wp, sel_r, sel_rb, sel_yp, 1.0f, W.uniform_s2, W.p6_dense_base_off, df2_lm_moe_ef);
                }
              }
            };
            if (W.p6_dense_active != 0u) run_lm_ef_s2(std::true_type{});
            else                         run_lm_ef_s2(std::false_type{});
            *out_stage1_fused = true;
            *out_stage2_fused = true;
            if (out_sel_fused) *out_sel_fused = can_fuse_sel;
            if (out_fuse_n_blks) *out_fuse_n_blks = n_blks;
            if (out_fuse_pv)     *out_fuse_pv     = eff_pv;
            if (out_fuse_pi)     *out_fuse_pi     = eff_pi;
            if (out_hip_b16_ready) *out_hip_b16_ready = true;
            return;
          }
          auto run_lm_ef_topk = [&](auto p6_tag) {
            constexpr bool P6 = decltype(p6_tag)::value;
            const bool use_pdl = df2_pdl_enabled();
            if (M <= 8) {
              if (lm_k4) {
                strata_launch_pdl_direct(
                    use_pdl, k_df2_lm_head_nvfp4_f16in_ef_topk16<1, P6, 4>, dim3(gx_f, 1), dim3(256), 0, stream,
                    W.ptr, W.rows, W.cols, W.row_bytes, d_cuda_x_h, M, eff_pv, eff_pi, 1.0f, W.uniform_s2, W.p6_dense_base_off, df2_lm_moe_ef, eff_pmv, eff_pmi);
              } else {
                strata_launch_pdl_direct(
                    use_pdl, k_df2_lm_head_nvfp4_f16in_ef_topk16<1, P6, 2>, dim3(gx_f, 1), dim3(256), 0, stream,
                    W.ptr, W.rows, W.cols, W.row_bytes, d_cuda_x_h, M, eff_pv, eff_pi, 1.0f, W.uniform_s2, W.p6_dense_base_off, df2_lm_moe_ef, eff_pmv, eff_pmi);
              }
            } else if (M <= 16) {
              if (lm_k4) {
                strata_launch_pdl_direct(
                    use_pdl, k_df2_lm_head_nvfp4_f16in_ef_topk16<2, P6, 4>, dim3(gx_f, 1), dim3(256), 0, stream,
                    W.ptr, W.rows, W.cols, W.row_bytes, d_cuda_x_h, M, eff_pv, eff_pi, 1.0f, W.uniform_s2, W.p6_dense_base_off, df2_lm_moe_ef, eff_pmv, eff_pmi);
              } else {
                strata_launch_pdl_direct(
                    use_pdl, k_df2_lm_head_nvfp4_f16in_ef_topk16<2, P6, 2>, dim3(gx_f, 1), dim3(256), 0, stream,
                    W.ptr, W.rows, W.cols, W.row_bytes, d_cuda_x_h, M, eff_pv, eff_pi, 1.0f, W.uniform_s2, W.p6_dense_base_off, df2_lm_moe_ef, eff_pmv, eff_pmi);
              }
            } else if (M <= 24) {
              strata_launch_pdl_direct(
                  use_pdl, k_df2_lm_head_nvfp4_f16in_ef_topk16<3, P6, 2>, dim3(gx_f, 1), dim3(256), 0, stream,
                  W.ptr, W.rows, W.cols, W.row_bytes, d_cuda_x_h, M, eff_pv, eff_pi, 1.0f, W.uniform_s2, W.p6_dense_base_off, df2_lm_moe_ef, eff_pmv, eff_pmi);
            } else if (M <= 32) {
              strata_launch_pdl_direct(
                  use_pdl, k_df2_lm_head_nvfp4_f16in_ef_topk16<4, P6, 2>, dim3(gx_f, 1), dim3(256), 0, stream,
                  W.ptr, W.rows, W.cols, W.row_bytes, d_cuda_x_h, M, eff_pv, eff_pi, 1.0f, W.uniform_s2, W.p6_dense_base_off, df2_lm_moe_ef, eff_pmv, eff_pmi);
            } else if (M <= 40) {
              strata_launch_pdl_direct(
                  use_pdl, k_df2_lm_head_nvfp4_f16in_ef_topk16<5, P6, 2>, dim3(gx_f, 1), dim3(256), 0, stream,
                  W.ptr, W.rows, W.cols, W.row_bytes, d_cuda_x_h, M, eff_pv, eff_pi, 1.0f, W.uniform_s2, W.p6_dense_base_off, df2_lm_moe_ef, eff_pmv, eff_pmi);
            } else {
              strata_launch_pdl_direct(
                  use_pdl, k_df2_lm_head_nvfp4_f16in_ef_topk16<4, P6, 2>, dim3(gx_f, static_cast<unsigned>((M + 31) / 32)), dim3(256), 0, stream,
                  W.ptr, W.rows, W.cols, W.row_bytes, d_cuda_x_h, M, eff_pv, eff_pi, 1.0f, W.uniform_s2, W.p6_dense_base_off, df2_lm_moe_ef, eff_pmv, eff_pmi);
            }
          };
          if (W.p6_dense_active != 0u) run_lm_ef_topk(std::true_type{});
          else                         run_lm_ef_topk(std::false_type{});
          *out_stage1_fused = true;
          if (out_fuse_n_blks) *out_fuse_n_blks = n_blks;
          if (out_fuse_pv)     *out_fuse_pv     = eff_pv;
          if (out_fuse_pi)     *out_fuse_pi     = eff_pi;
          if (out_fuse_pmv)    *out_fuse_pmv    = eff_pmv;
          if (out_fuse_pmi)    *out_fuse_pmi    = eff_pmi;
          if (out_hip_b16_ready) *out_hip_b16_ready = true;
          return;
        }
        auto run_lm_ef = [&](auto p6_tag) {
          constexpr bool P6 = decltype(p6_tag)::value;
          if (M <= 8) {
            if (lm_k4) {
              k_df2_lm_head_nvfp4_f16in_ef<1, P6, 4><<<dim3(gx, 1), 256, 0, stream>>>(
                  W.ptr, W.rows, W.cols, W.row_bytes, d_cuda_x_h, M, y, 1.0f, W.uniform_s2, W.p6_dense_base_off, df2_lm_moe_ef);
            } else {
              k_df2_lm_head_nvfp4_f16in_ef<1, P6, 2><<<dim3(gx, 1), 256, 0, stream>>>(
                  W.ptr, W.rows, W.cols, W.row_bytes, d_cuda_x_h, M, y, 1.0f, W.uniform_s2, W.p6_dense_base_off, df2_lm_moe_ef);
            }
          } else if (M <= 16) {
            if (lm_k4) {
              k_df2_lm_head_nvfp4_f16in_ef<2, P6, 4><<<dim3(gx, 1), 256, 0, stream>>>(
                  W.ptr, W.rows, W.cols, W.row_bytes, d_cuda_x_h, M, y, 1.0f, W.uniform_s2, W.p6_dense_base_off, df2_lm_moe_ef);
            } else {
              k_df2_lm_head_nvfp4_f16in_ef<2, P6, 2><<<dim3(gx, 1), 256, 0, stream>>>(
                  W.ptr, W.rows, W.cols, W.row_bytes, d_cuda_x_h, M, y, 1.0f, W.uniform_s2, W.p6_dense_base_off, df2_lm_moe_ef);
            }
          } else if (M <= 24) {
            k_df2_lm_head_nvfp4_f16in_ef<3, P6, 2><<<dim3(gx, 1), 256, 0, stream>>>(
                W.ptr, W.rows, W.cols, W.row_bytes, d_cuda_x_h, M, y, 1.0f, W.uniform_s2, W.p6_dense_base_off, df2_lm_moe_ef);
          } else if (M <= 32) {
            k_df2_lm_head_nvfp4_f16in_ef<4, P6, 2><<<dim3(gx, 1), 256, 0, stream>>>(
                W.ptr, W.rows, W.cols, W.row_bytes, d_cuda_x_h, M, y, 1.0f, W.uniform_s2, W.p6_dense_base_off, df2_lm_moe_ef);
          } else if (M <= 40) {
            k_df2_lm_head_nvfp4_f16in_ef<5, P6, 2><<<dim3(gx, 1), 256, 0, stream>>>(
                W.ptr, W.rows, W.cols, W.row_bytes, d_cuda_x_h, M, y, 1.0f, W.uniform_s2, W.p6_dense_base_off, df2_lm_moe_ef);
          } else {
            k_df2_lm_head_nvfp4_f16in_ef<4, P6, 2><<<dim3(gx, static_cast<unsigned>((M + 31) / 32)), 256, 0, stream>>>(
                W.ptr, W.rows, W.cols, W.row_bytes, d_cuda_x_h, M, y, 1.0f, W.uniform_s2, W.p6_dense_base_off, df2_lm_moe_ef);
          }
        };
        if (W.p6_dense_active != 0u) run_lm_ef(std::true_type{});
        else                         run_lm_ef(std::false_type{});
        if (out_hip_b16_ready) *out_hip_b16_ready = true;
        return;
      }
      auto run_lm_mma = [&](auto p6_tag) {
        constexpr bool P6 = decltype(p6_tag)::value;
        if (M <= 8) {
          k_gemm_nvfp4_bf16_mma_t<1, 8, P6><<<dim3(gx, 1), 256, 0, stream>>>(
              W.ptr, W.rows, W.cols, W.row_bytes, x_f32, M, y, 1.0f, W.uniform_s2, W.p6_dense_base_off);
        } else if (M <= 16) {
          k_gemm_nvfp4_bf16_mma_t<2, 8, P6><<<dim3(gx, 1), 256, 0, stream>>>(
              W.ptr, W.rows, W.cols, W.row_bytes, x_f32, M, y, 1.0f, W.uniform_s2, W.p6_dense_base_off);
        } else if (M <= 24) {
          k_gemm_nvfp4_bf16_mma_t<3, 8, P6><<<dim3(gx, 1), 256, 0, stream>>>(
              W.ptr, W.rows, W.cols, W.row_bytes, x_f32, M, y, 1.0f, W.uniform_s2, W.p6_dense_base_off);
        } else if (M <= 32) {
          k_gemm_nvfp4_bf16_mma_t<4, 8, P6><<<dim3(gx, 1), 256, 0, stream>>>(
              W.ptr, W.rows, W.cols, W.row_bytes, x_f32, M, y, 1.0f, W.uniform_s2, W.p6_dense_base_off);
        } else if (M <= 40) {
          k_gemm_nvfp4_bf16_mma_t<5, 8, P6><<<dim3(gx, 1), 256, 0, stream>>>(
              W.ptr, W.rows, W.cols, W.row_bytes, x_f32, M, y, 1.0f, W.uniform_s2, W.p6_dense_base_off);
        } else {
          k_gemm_nvfp4_bf16_mma_t<4, 8, P6><<<dim3(gx, static_cast<unsigned>((M + 31) / 32)), 256, 0, stream>>>(
              W.ptr, W.rows, W.cols, W.row_bytes, x_f32, M, y, 1.0f, W.uniform_s2, W.p6_dense_base_off);
        }
      };
      if (W.p6_dense_active != 0u) run_lm_mma(std::true_type{});
      else                         run_lm_mma(std::false_type{});
      if (out_hip_b16_ready) *out_hip_b16_ready = x_h_ready;
      return;
    }
#endif
#ifdef STRATA_HIP_AMD
    if (out_hip_b16_ready) *out_hip_b16_ready = false;
#else
    if (out_hip_b16_ready) *out_hip_b16_ready = x_h_ready;
#endif
    if (W.qtype == GGML_F32 || W.qtype == GGML_F16 || W.qtype == GGML_BF16) {
      dispatch_gemm_q8_1_cuda(W, Q8_1Mat{}, x_f32, M, y, 1.0f, stream, cublas);
      return;
    }
    if (x_f32 != nullptr && d_w2_xq_scratch != nullptr && (W.cols & 31) == 0 && M >= 1) {
      const size_t per_row_q = static_cast<size_t>(W.cols);
      const size_t per_row_ds = static_cast<size_t>(W.cols >> 5) * sizeof(float2);
      const size_t avail = (w2_xq_bytes > 512u) ? (w2_xq_bytes - 512u) : 0u;
      const int32_t max_chunk_m = (per_row_q + per_row_ds > 0u)
          ? static_cast<int32_t>(avail / (per_row_q + per_row_ds))
          : 0;
      if (max_chunk_m > 0) {
        const unsigned q_bx = static_cast<unsigned>((W.cols + 255) / 256);
        for (int32_t off = 0; off < M; off += max_chunk_m) {
          const int32_t cnt = std::min<int32_t>(max_chunk_m, M - off);
          const size_t q_bytes = (static_cast<size_t>(cnt) * per_row_q + 255u) & ~size_t(255u);
          Q8_1Mat xq{};
          xq.q = reinterpret_cast<int8_t*>(d_w2_xq_scratch);
          xq.q_lo = nullptr;
          xq.ds32 = reinterpret_cast<float2*>(d_w2_xq_scratch + q_bytes);
          xq.cols = W.cols;
          const float* x_chunk = x_f32 + static_cast<size_t>(off) * per_row_q;
          float* y_chunk = y + static_cast<size_t>(off) * static_cast<size_t>(W.rows);
          k_quant_q8_1_mat<<<dim3(q_bx, static_cast<unsigned>(cnt)), 256, 0, stream>>>(
              x_chunk, xq, W.cols, cnt);
          dispatch_gemm_q8_1_cuda(W, xq, x_chunk, cnt, y_chunk, 1.0f, stream, cublas);
        }
        return;
      }
    }
    fprintf(stderr, "[DFLASH2] FATAL: run_lm_head cannot dispatch qtype=%d rows=%d cols=%d M=%d (scratch=%zu)\n",
            W.qtype, W.rows, W.cols, M, w2_xq_bytes);
  }

  void enqueue_inject_chunk(
      cublasHandle_t cublas,
      const float* feat_src, int32_t n_tok,
      const int32_t* d_start_pos, int32_t start_pos_imm,
      int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
      cudaStream_t stream) {
    (void)cublas;
    if (n_tok <= 0) return;
    const int32_t H = cfg.hidden;

    run_q8_gemm(fc, feat_src, n_tok, d_h, stream);
    k_df2_rmsnorm_f32<<<n_tok, 256, 0, stream>>>(
        d_h, d_hidden_norm, d_x, H, n_tok, cfg.eps, is_neutr, tbl, d_ex, d_tl, d_fc_bias);

    const size_t kv_layer_stride = static_cast<size_t>(cfg.kv_heads) * cfg.sliding_window * cfg.head_dim;
    dim3 g_kv(static_cast<unsigned>(cfg.kv_heads), static_cast<unsigned>(n_tok));
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
      const DFlash2LayerWeights& L = layers[l];
      run_dual_q8_gemm(L.wk, d_k, L.wv, d_v, d_x, n_tok, stream, l > 0);
      k_df2_inject_kv_fp16<<<g_kv, 128, 0, stream>>>(
          d_k, d_v, d_kc + l * kv_layer_stride, d_vc + l * kv_layer_stride,
          L.d_k_norm, d_inv_freq, d_start_pos, start_pos_imm,
          n_tok, cfg.kv_heads, cfg.sliding_window, cfg.head_dim, cfg.rotary_dim, cfg.eps,
          is_neutr, tbl, d_ex, d_tl);
    }
  }

  void inject_prefill_range(
      cublasHandle_t cublas,
      int32_t m_beg, int32_t n_tok, int32_t pos_beg,
      int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
      cudaStream_t stream) {
    if (!loaded || n_tok <= 0) return;
    const size_t feat_w = static_cast<size_t>(cfg.n_extract) * cfg.hidden;
    for (int32_t off = 0; off < n_tok; off += kInjectChunk) {
      const int32_t chunk = std::min<int32_t>(kInjectChunk, n_tok - off);
      enqueue_inject_chunk(
          cublas, d_feat_buf + static_cast<size_t>(m_beg + off) * feat_w,
          chunk, nullptr, pos_beg + off, is_neutr, tbl, d_ex, d_tl, stream);
    }
    kv_len = pos_beg + n_tok;
  }

  // [W15-A] Unified DFlash2 attention dispatch:
  // Routes GQA-4 (hd==128, (nh/nkv)%4==0) to SMEM-tiled Split-KV fast attention unless
  // STRATA_NO_DF2_FAST_ATTN=1, falling back cleanly to the reference kernel otherwise.
  void enqueue_attn_layer(
      float* q_buf,
      const __half* kc_base, const __half* vc_base,
      const __half* tmp_k, const __half* tmp_v,
      const float* q_norm,
      const int32_t* slot_ids,   // nullptr => single-seq d_kc/d_vc (sid = 0)
      const int32_t* pos0_ptr,   // [B]
      int32_t layer_idx, int32_t B, int32_t B_df,
      float* out_buf,
      float* part_o, float* part_m, float* part_l, int32_t part_cap_slots,
      int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
      cudaStream_t stream,
      const __half* ovl_kc = nullptr,
      const __half* ovl_vc = nullptr,
      const int32_t* ovl_len = nullptr,
      __half* out_f16 = nullptr,
      bool* out_f16_ready = nullptr,
      bool q_norm_rope_done = false,
      const int32_t* rope_pos0_ptr = nullptr) const {
    if (out_f16_ready) *out_f16_ready = false;
    const int32_t M_tot = B * B_df;
    const int32_t rep = (cfg.kv_heads > 0) ? (cfg.heads / cfg.kv_heads) : 0;
    const bool fast_ok =
        df2_fast_attn_enabled() &&
        cfg.head_dim == 128 &&
        cfg.kv_heads > 0 &&
        (cfg.heads % cfg.kv_heads) == 0 &&
        rep >= 4 && ((rep & 3) == 0);
    if (fast_ok) {
      const bool fast_red = df2_fast_attn_red_enabled();
      int32_t num_splits = 1;
      if (B == 1) {
        num_splits = fast_red ? kDf2AttnMaxSingleSplits : 16;
      } else if (M_tot <= 32) {
        num_splits = kDf2AttnMaxSplits;
      } else if (M_tot <= kDf2AttnMaxSplitM) {
        num_splits = 4;
      } else {
        num_splits = 1;
      }
      if (num_splits > 1 && (part_o == nullptr || part_m == nullptr || part_l == nullptr)) {
        num_splits = 1;
      } else if (num_splits > 1 && M_tot * num_splits > part_cap_slots) {
        if (num_splits > 16 && M_tot * 16 <= part_cap_slots) num_splits = 16;
        else if (num_splits > 8 && M_tot * 8 <= part_cap_slots) num_splits = 8;
        else num_splits = 1;
      }
      if (!q_norm_rope_done) {
        dim3 g_q(static_cast<unsigned>(cfg.heads), static_cast<unsigned>(M_tot));
        k_df2_q_norm_rope_batch_f32<<<g_q, 128, 0, stream>>>(
            q_buf, q_norm, d_inv_freq, (rope_pos0_ptr != nullptr) ? rope_pos0_ptr : pos0_ptr,
            B, B_df, cfg.heads, cfg.head_dim, cfg.rotary_dim, cfg.eps,
            is_neutr, tbl, d_ex, d_tl);
      }
      float* eff_out_f32 = (fast_red && out_f16 != nullptr) ? nullptr : out_buf;
#ifndef STRATA_HIP_AMD
      if (df2_tc_attn_enabled()) {
        const int32_t n_rblks = (B_df + 7) >> 3;
        dim3 g_sp(static_cast<unsigned>(cfg.heads >> 2),
                  static_cast<unsigned>(num_splits),
                  static_cast<unsigned>(B * n_rblks));
        strata_launch_pdl_direct(
            df2_pdl_enabled(), k_df2_attn_gqa4_tc_split_fp16_batch,
            g_sp, dim3(128), 0, stream,
            q_buf, kc_base, vc_base, tmp_k, tmp_v,
            slot_ids, pos0_ptr, layer_idx, cfg.n_layers,
            B, B_df, cfg.heads, cfg.kv_heads, cfg.sliding_window,
            num_splits, eff_out_f32, part_o, part_m, part_l,
            is_neutr, tbl, d_ex, d_tl, cfg.is_causal ? 1 : 0,
            ovl_kc, ovl_vc, ovl_len, (num_splits == 1) ? out_f16 : nullptr, rope_pos0_ptr);
      } else
#endif
      if (df2_attn_r16_enabled() && B_df > 8 && B_df <= 16) {
        const int32_t n_rblks = (B_df + 15) >> 4;
        dim3 g_sp(static_cast<unsigned>(cfg.heads >> 2),
                  static_cast<unsigned>(num_splits),
                  static_cast<unsigned>(B * n_rblks));
        k_df2_attn_gqa4_split_fp16_batch<16><<<g_sp, 256, 0, stream>>>(
            q_buf, kc_base, vc_base, tmp_k, tmp_v,
            slot_ids, pos0_ptr, layer_idx, cfg.n_layers,
            B, B_df, cfg.heads, cfg.kv_heads, cfg.sliding_window,
            num_splits, eff_out_f32, part_o, part_m, part_l,
            is_neutr, tbl, d_ex, d_tl, cfg.is_causal ? 1 : 0,
            ovl_kc, ovl_vc, ovl_len, (num_splits == 1) ? out_f16 : nullptr, rope_pos0_ptr);
      } else {
        const int32_t n_rblks = (B_df + 7) >> 3;
        dim3 g_sp(static_cast<unsigned>(cfg.heads >> 2),
                  static_cast<unsigned>(num_splits),
                  static_cast<unsigned>(B * n_rblks));
        k_df2_attn_gqa4_split_fp16_batch<8><<<g_sp, 256, 0, stream>>>(
            q_buf, kc_base, vc_base, tmp_k, tmp_v,
            slot_ids, pos0_ptr, layer_idx, cfg.n_layers,
            B, B_df, cfg.heads, cfg.kv_heads, cfg.sliding_window,
            num_splits, eff_out_f32, part_o, part_m, part_l,
            is_neutr, tbl, d_ex, d_tl, cfg.is_causal ? 1 : 0,
            ovl_kc, ovl_vc, ovl_len, (num_splits == 1) ? out_f16 : nullptr, rope_pos0_ptr);
      }
      if (num_splits > 1) {
        dim3 g_red(static_cast<unsigned>(cfg.heads), static_cast<unsigned>(M_tot));
        if (fast_red) {
          strata_launch_pdl_direct(
              df2_pdl_enabled(), k_df2_attn_split_reduce_fp16_fast,
              g_red, dim3(32), 0, stream,
              part_o, part_m, part_l, eff_out_f32,
              M_tot, cfg.heads, num_splits,
              is_neutr, tbl, d_ex, d_tl, out_f16);
        } else {
          k_df2_attn_split_reduce_fp16<<<g_red, 128, 0, stream>>>(
              part_o, part_m, part_l, out_buf,
              M_tot, cfg.heads, cfg.head_dim, num_splits,
              is_neutr, tbl, d_ex, d_tl, out_f16);
        }
      }
      if (out_f16_ready && out_f16 != nullptr) *out_f16_ready = true;
      return;
    }

    dim3 g_att(static_cast<unsigned>(cfg.heads), static_cast<unsigned>(M_tot));
    if (slot_ids == nullptr && B == 1 && ovl_kc == nullptr && rope_pos0_ptr == nullptr) {
      const size_t kv_layer_stride =
          static_cast<size_t>(cfg.kv_heads) * cfg.sliding_window * cfg.head_dim;
      k_df2_attn_noncausal_fp16<<<g_att, 128, 0, stream>>>(
          q_buf, kc_base + static_cast<size_t>(layer_idx) * kv_layer_stride,
          vc_base + static_cast<size_t>(layer_idx) * kv_layer_stride,
          tmp_k, tmp_v, q_norm, d_inv_freq, pos0_ptr,
          B_df, cfg.heads, cfg.kv_heads, cfg.sliding_window, cfg.head_dim, cfg.rotary_dim, cfg.eps,
          out_buf, is_neutr, tbl, d_ex, d_tl, cfg.is_causal ? 1 : 0);
    } else {
      k_df2_attn_noncausal_fp16_batch<<<g_att, 128, 0, stream>>>(
          q_buf, kc_base, vc_base, tmp_k, tmp_v, q_norm, d_inv_freq,
          slot_ids, pos0_ptr, layer_idx, cfg.n_layers,
          B, B_df, cfg.heads, cfg.kv_heads, cfg.sliding_window, cfg.head_dim, cfg.rotary_dim, cfg.eps,
          out_buf, is_neutr, tbl, d_ex, d_tl, cfg.is_causal ? 1 : 0,
          ovl_kc, ovl_vc, ovl_len, rope_pos0_ptr);
    }
  }

  void enqueue_draft(
      cublasHandle_t cublas,
      int32_t draft_k, float p_min,
      const RawMatrixDesc& tok_embd,
      const RawMatrixDesc& draft_lm_head,
      const int32_t* draft_vocab_map,
      int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
      cudaStream_t stream,
      const RawMatrixDesc* rescore_lm_head = nullptr,
      int32_t tree_spec_mode = 0,
      const int32_t* d_dyn_ctx_ids_in = nullptr,
      const int32_t* d_dyn_ctx_cnt_in = nullptr) {
    (void)p_min;  // read dynamically from device scalar `d_p_min` inside graph!
    const int32_t B_df = draft_k + 1;
    const int32_t H = cfg.hidden;

    k_df2_setup_inputs<<<1, 32, 0, stream>>>(d_anchor_tok, d_pos0, cfg.mask_token_id, B_df, d_df_toks, d_df_pos);
    k_embed_lookup_batch<<<dim3((H + 255) / 256, B_df), 256, 0, stream>>>(
        tok_embd.ptr, tok_embd.qtype, H, tok_embd.row_bytes, d_df_toks, B_df, d_h, nullptr, 0);

    dim3 g_nkv(static_cast<unsigned>(cfg.kv_heads), static_cast<unsigned>(B_df));
#ifdef STRATA_HIP_AMD
    const bool fuse_f16_h = false;
    const bool fuse_f16_q = false;
    const bool fuse_f16_i = false;
    __half* f16_x = nullptr;
#else
    const bool en_fuse_f16 = df2_fuse_f16_h_enabled();
    const bool fuse_f16_h = (en_fuse_f16 && cuda_use_nvfp4 && d_cuda_x_h != nullptr &&
                             static_cast<size_t>(B_df) * static_cast<size_t>(H) * sizeof(__half) <= cuda_x_h_bytes &&
                             (H & 3) == 0);
    const size_t q_w_elems = static_cast<size_t>(cfg.heads) * static_cast<size_t>(cfg.head_dim);
    const bool fuse_f16_q = (en_fuse_f16 && cuda_use_nvfp4 && d_cuda_x_h != nullptr &&
                             static_cast<size_t>(B_df) * q_w_elems * sizeof(__half) <= cuda_x_h_bytes);
    const bool fuse_f16_i = (en_fuse_f16 && cuda_use_nvfp4 && d_cuda_x_h != nullptr &&
                             static_cast<size_t>(B_df) * static_cast<size_t>(cfg.intermediate) * sizeof(__half) <= cuda_x_h_bytes);
    __half* f16_x = d_cuda_x_h;
#endif

    const bool do_w2_rescore = (draft_lm_head.qtype == GGML_W2 && rescore_lm_head != nullptr &&
                                rescore_lm_head->ptr != nullptr && df2_rescore_qtype_supported(rescore_lm_head->qtype));
    const bool fuse_conv_norm = df2_fuse_conv_norm_enabled() && (cfg.conv_group_size > 0) &&
                                ((cfg.conv_group_size & 3) == 0) && ((H & 3) == 0);
    const bool fast_attn_ok = df2_fast_attn_enabled() && cfg.head_dim == 128 && cfg.kv_heads > 0 &&
                              (cfg.heads % cfg.kv_heads) == 0 && (cfg.heads / cfg.kv_heads) >= 4 &&
                              (((cfg.heads / cfg.kv_heads) & 3) == 0);
    const bool fuse_qrope_kv = df2_fuse_qrope_kv_enabled() && fast_attn_ok;
#ifdef STRATA_HIP_AMD
    const bool will_use_lm_ef = false;
#else
    const bool will_use_lm_ef =
        (df2_lm_ef_enabled() && d_cuda_x_h != nullptr && !do_w2_rescore &&
         cuda_use_nvfp4 && sel_hid_w.nv != nullptr &&
         draft_lm_head.qtype == GGML_NVFP4 &&
         (draft_lm_head.cols & 63) == 0 && (draft_lm_head.row_bytes & 15) == 0 &&
         (!draft_lm_head.p6_dense_active || (draft_lm_head.cols & 255) == 0) &&
         static_cast<size_t>(draft_k) * static_cast<size_t>(draft_lm_head.cols) * sizeof(__half) <= cuda_x_h_bytes &&
         fuse_f16_h);
#endif
    bool final_norm_done = false;
    bool prev_attn_norm_done = false;
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
      const DFlash2LayerWeights& L = layers[l];

      // --- Attention sub-block (220 GB/s Q8_128 __dp4a!) ---
      if (!prev_attn_norm_done) {
        k_df2_rmsnorm_f32<<<B_df, 256, 0, stream>>>(
            d_h, L.d_attn_norm, d_x, H, B_df, cfg.eps, is_neutr, tbl, d_ex, d_tl, nullptr,
            fuse_f16_h ? f16_x : nullptr);
      }
      prev_attn_norm_done = false;
      run_q8_gemm(L.attn_conv_proj, d_x, B_df, d_dyn, stream, fuse_f16_h);
      if (fuse_conv_norm) {
        launch_df2_dyn_conv_f32_vec4<0, false>(
            d_x, d_dyn, L.d_attn_conv_base, nullptr, fuse_f16_h ? nullptr : d_conv, B_df, H, cfg.conv_group_size, B_df,
            fuse_f16_h ? f16_x : nullptr, stream);
      } else {
        k_df2_dyn_conv_f32<0, false><<<B_df, 256, 0, stream>>>(
            d_x, d_dyn, L.d_attn_conv_base, nullptr, d_conv, B_df, H, cfg.conv_group_size, 0,
            fuse_f16_h ? f16_x : nullptr);
      }

      run_tri_q8_gemm(L.wq, d_q, L.wk, d_k, L.wv, d_v, d_conv, B_df, stream, fuse_f16_h);

      if (fuse_qrope_kv) {
        dim3 g_qk(static_cast<unsigned>(cfg.heads + cfg.kv_heads), static_cast<unsigned>(B_df));
        strata_launch_pdl_direct(
            df2_pdl_enabled(), k_df2_qrope_kv_prep_fp16_batch, g_qk, dim3(128), 0, stream,
            d_q, d_k, d_v, d_tmp_k, d_tmp_v, L.d_q_norm, L.d_k_norm, d_inv_freq, d_pos0,
            1, B_df, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.rotary_dim, cfg.eps,
            is_neutr, tbl, d_ex, d_tl, static_cast<const int32_t*>(nullptr));
      } else {
        k_df2_noise_kv_prep_fp16<<<g_nkv, 128, 0, stream>>>(
            d_k, d_v, d_tmp_k, d_tmp_v, L.d_k_norm, d_inv_freq, d_df_pos,
            B_df, cfg.kv_heads, cfg.head_dim, cfg.rotary_dim, cfg.eps, is_neutr, tbl, d_ex, d_tl);
      }
      bool attn_f16_ready = false;
      enqueue_attn_layer(
          d_q, d_kc, d_vc, d_tmp_k, d_tmp_v, L.d_q_norm,
          nullptr, d_pos0, l, 1, B_df, d_x,
          d_att_part_o, d_att_part_m, d_att_part_l, kDf2AttnMaxSingleSplitSlots,
          is_neutr, tbl, d_ex, d_tl, stream, nullptr, nullptr, nullptr,
          fuse_f16_q ? f16_x : nullptr, &attn_f16_ready, fuse_qrope_kv);

      run_q8_gemm(L.wo, d_x, B_df, d_conv, stream, attn_f16_ready);
      const bool fused_mlp_norm =
          fuse_conv_norm &&
          launch_df2_dyn_conv_norm_f32<1, true, false>(
              d_conv, d_dyn, L.d_attn_conv_base, d_h, d_h, L.d_mlp_norm, d_x,
              B_df, H, cfg.conv_group_size, B_df, cfg.eps, is_neutr, tbl, d_ex, d_tl,
              fuse_f16_h ? f16_x : nullptr, stream);
      if (!fused_mlp_norm) {
        k_df2_dyn_conv_f32<1, true><<<B_df, 256, 0, stream>>>(
            d_conv, d_dyn, L.d_attn_conv_base, d_h, d_h, B_df, H, cfg.conv_group_size);
        k_df2_rmsnorm_f32<<<B_df, 256, 0, stream>>>(
            d_h, L.d_mlp_norm, d_x, H, B_df, cfg.eps, is_neutr, tbl, d_ex, d_tl, nullptr,
            fuse_f16_h ? f16_x : nullptr);
      }

      // --- MLP sub-block (220 GB/s Q8_128 __dp4a!) ---
      run_q8_gemm(L.mlp_conv_proj, d_x, B_df, d_dyn, stream, fuse_f16_h);
      if (fuse_conv_norm) {
        launch_df2_dyn_conv_f32_vec4<0, false>(
            d_x, d_dyn, L.d_mlp_conv_base, nullptr, fuse_f16_h ? nullptr : d_conv, B_df, H, cfg.conv_group_size, B_df,
            fuse_f16_h ? f16_x : nullptr, stream);
      } else {
        k_df2_dyn_conv_f32<0, false><<<B_df, 256, 0, stream>>>(
            d_x, d_dyn, L.d_mlp_conv_base, nullptr, d_conv, B_df, H, cfg.conv_group_size, 0,
            fuse_f16_h ? f16_x : nullptr);
      }

      run_fused_gate_up_swiglu_down(
          L.gate, L.up, L.down, d_gate, d_up, d_conv, B_df, d_conv,
          fuse_f16_h, fuse_f16_i, fuse_conv_norm && fuse_f16_i,
          is_neutr, tbl, d_ex, d_tl, stream);
      if (l + 1 < cfg.n_layers) {
        prev_attn_norm_done =
            fuse_conv_norm &&
            launch_df2_dyn_conv_norm_f32<1, true, false>(
                d_conv, d_dyn, L.d_mlp_conv_base, d_h, d_h, layers[l + 1].d_attn_norm, d_x,
                B_df, H, cfg.conv_group_size, B_df, cfg.eps, is_neutr, tbl, d_ex, d_tl,
                fuse_f16_h ? f16_x : nullptr, stream);
        if (!prev_attn_norm_done) {
          k_df2_dyn_conv_f32<1, true><<<B_df, 256, 0, stream>>>(
              d_conv, d_dyn, L.d_mlp_conv_base, d_h, d_h, B_df, H, cfg.conv_group_size);
        }
      } else {
        const int32_t* eff_dyn_ids_chk = (d_dyn_ctx_ids_in != nullptr) ? d_dyn_ctx_ids_in : d_dyn_ctx_ids;
        const int32_t* eff_dyn_cnt_chk = (d_dyn_ctx_cnt_in != nullptr) ? d_dyn_ctx_cnt_in : d_dyn_ctx_cnt;
        const bool need_f32_dyn = (!do_w2_rescore && draft_vocab_map != nullptr &&
                                   rescore_lm_head != nullptr && rescore_lm_head->ptr != nullptr &&
                                   df2_rescore_qtype_supported(rescore_lm_head->qtype) &&
                                   eff_dyn_ids_chk != nullptr && eff_dyn_cnt_chk != nullptr &&
                                   dyn_ctx_slot_cap > 0 && df2_dyn_ctx_enabled());
        final_norm_done =
            fuse_conv_norm &&
            launch_df2_dyn_conv_norm_f32<1, true, true>(
                d_conv, d_dyn, L.d_mlp_conv_base, d_h, nullptr, d_out_norm,
                (will_use_lm_ef && !need_f32_dyn) ? nullptr : d_x,
                B_df, H, cfg.conv_group_size, B_df, cfg.eps, is_neutr, tbl, d_ex, d_tl,
                fuse_f16_h ? f16_x : nullptr, stream);
        if (!final_norm_done) {
          k_df2_dyn_conv_f32<1, true><<<B_df, 256, 0, stream>>>(
              d_conv, d_dyn, L.d_mlp_conv_base, d_h, d_h, B_df, H, cfg.conv_group_size);
        }
      }
    }

    // Final norm on draft positions [1 .. draft_k] ONLY -> shared lm_head + selector hidden proj!
    if (!final_norm_done) {
      k_df2_rmsnorm_f32<<<draft_k, 256, 0, stream>>>(
          d_h + H, d_out_norm, d_x, H, draft_k, cfg.eps, is_neutr, tbl, d_ex, d_tl, nullptr,
          fuse_f16_h ? f16_x : nullptr);
    }
    // [LANE-C] 2C: ALWAYS pin all 6 critical control tokens (incl. <think>, </think>, <tool_call>, </tool_call>, EOS)
    // for BOTH identity and custom frequency-sorted vmap!
    const int32_t pin_v = do_w2_rescore ? rescore_lm_head->rows : 0;
    const int32_t stage2_k = do_w2_rescore ? std::max<int32_t>(cfg.selector_top_k, cfg.rescore_top_k) : cfg.selector_top_k;
    bool lm_b16_ready = false;
    bool lm_s1_fused = false;
    bool lm_s2_fused = false;
    bool lm_sel_fused = false;
    int32_t lm_fuse_n_blks = 256;
    const float* lm_pv = d_part_vals;
    const int32_t* lm_pi = d_part_ids;
    const float* lm_pmv = nullptr;
    const int32_t* lm_pmi = nullptr;
    const bool can_s2_s = (!do_w2_rescore && draft_vocab_map == nullptr && pin_v == 0);
    run_lm_head(cublas, draft_lm_head, d_x, draft_k, d_logits, stream, &lm_b16_ready, fuse_f16_h,
                do_w2_rescore ? nullptr : d_part_vals,
                do_w2_rescore ? nullptr : d_part_ids,
                stage2_k, cfg.vocab,
                &lm_s1_fused, &lm_fuse_n_blks, &lm_pv, &lm_pi,
                can_s2_s ? d_lm_s2_cnt : nullptr,
                can_s2_s ? d_top_vals  : nullptr,
                can_s2_s ? d_top_ids   : nullptr,
                can_s2_s ? &sel_hid_w  : nullptr,
                can_s2_s ? d_sel_hid   : nullptr,
                &lm_s2_fused, &lm_sel_fused,
                &lm_pmv, &lm_pmi);
    if (!lm_sel_fused) {
      run_q8_gemm(sel_hid_w, d_x, draft_k, d_sel_hid, stream, lm_b16_ready);
    }

    if (!lm_s1_fused) {
      dim3 g_tk1(256u, static_cast<unsigned>(draft_k));
      if (draft_lm_head.rows <= 262144) {
        k_df2_topk16_stage1<4><<<g_tk1, 256, 0, stream>>>(
            d_logits, draft_k, draft_lm_head.rows, kDf2Stage1TopK, d_part_vals, d_part_ids);
      } else {
        k_df2_topk16_stage1<8><<<g_tk1, 256, 0, stream>>>(
            d_logits, draft_k, draft_lm_head.rows, kDf2Stage1TopK, d_part_vals, d_part_ids);
      }
      lm_fuse_n_blks = 256;
      lm_pv = d_part_vals;
      lm_pi = d_part_ids;
      lm_pmv = nullptr;
      lm_pmi = nullptr;
    }
    if (!lm_s2_fused) {
      launch_df2_topk16_stage2(
          lm_pv, lm_pi, draft_vocab_map, draft_k, lm_fuse_n_blks, kDf2Stage1TopK, stage2_k,
          d_top_vals, d_top_ids, pin_v, stream, lm_pmv, lm_pmi);
    }
    if (do_w2_rescore) {
      if (rescore_lm_head->qtype == GGML_NVFP4) {
        k_mtp_top16_rescore_nvfp4<<<dim3(static_cast<unsigned>(stage2_k), static_cast<unsigned>(draft_k)), 128, 0, stream>>>(
            rescore_lm_head->ptr, rescore_lm_head->row_bytes,
            d_top_ids, d_x, d_top_vals, draft_k, rescore_lm_head->rows, H, stage2_k,
            rescore_lm_head->p6_dense_active, rescore_lm_head->p6_dense_base_off, rescore_lm_head->uniform_s2);
      } else {
        k_df2_rescore_topk_generic<<<static_cast<unsigned>(draft_k), 256, 0, stream>>>(
            rescore_lm_head->ptr, rescore_lm_head->qtype, rescore_lm_head->row_bytes,
            d_top_ids, d_x, d_top_vals, draft_k, rescore_lm_head->rows, H, stage2_k,
            rescore_lm_head->p6_dense_active, rescore_lm_head->p6_dense_base_off, rescore_lm_head->uniform_s2);
      }
      // [W6-A] Score <= 1,024 dynamic conversation rows directly against exact lm_head & merge into Top-stage2_k!
      const int32_t* eff_dyn_ids = (d_dyn_ctx_ids_in != nullptr) ? d_dyn_ctx_ids_in : d_dyn_ctx_ids;
      const int32_t* eff_dyn_cnt = (d_dyn_ctx_cnt_in != nullptr) ? d_dyn_ctx_cnt_in : d_dyn_ctx_cnt;
      if (eff_dyn_ids != nullptr && eff_dyn_cnt != nullptr && dyn_ctx_slot_cap > 0 && df2_dyn_ctx_enabled()) {
        k_df2_score_dyn_ctx_rows<<<static_cast<unsigned>(draft_k), 256, 0, stream>>>(
            rescore_lm_head->ptr, rescore_lm_head->qtype, rescore_lm_head->row_bytes,
            rescore_lm_head->rows, H,
            rescore_lm_head->p6_dense_active, rescore_lm_head->p6_dense_base_off, rescore_lm_head->uniform_s2,
            d_x, nullptr, dyn_ctx_single_slot, dyn_ctx_slot_cap,
            eff_dyn_ids, eff_dyn_cnt,
            draft_k, draft_k, stage2_k, d_top_vals, d_top_ids);
      }
      k_df2_prune_rescored_topk<<<static_cast<unsigned>(draft_k), 64, 0, stream>>>(
          d_top_vals, d_top_ids, draft_k, stage2_k, cfg.selector_top_k);
    } else if (draft_vocab_map != nullptr && rescore_lm_head != nullptr && rescore_lm_head->ptr != nullptr &&
               df2_rescore_qtype_supported(rescore_lm_head->qtype)) {
      const int32_t* eff_dyn_ids = (d_dyn_ctx_ids_in != nullptr) ? d_dyn_ctx_ids_in : d_dyn_ctx_ids;
      const int32_t* eff_dyn_cnt = (d_dyn_ctx_cnt_in != nullptr) ? d_dyn_ctx_cnt_in : d_dyn_ctx_cnt;
      if (eff_dyn_ids != nullptr && eff_dyn_cnt != nullptr && dyn_ctx_slot_cap > 0 && df2_dyn_ctx_enabled()) {
        k_df2_score_dyn_ctx_rows<<<static_cast<unsigned>(draft_k), 256, 0, stream>>>(
            rescore_lm_head->ptr, rescore_lm_head->qtype, rescore_lm_head->row_bytes,
            rescore_lm_head->rows, H,
            rescore_lm_head->p6_dense_active, rescore_lm_head->p6_dense_base_off, rescore_lm_head->uniform_s2,
            d_x, nullptr, dyn_ctx_single_slot, dyn_ctx_slot_cap,
            eff_dyn_ids, eff_dyn_cnt,
            draft_k, draft_k, stage2_k, d_top_vals, d_top_ids);
      }
    }
    k_df2_selector_walk_bf16<<<1, 256, 0, stream>>>(
        d_pred_cb, d_succ_cb, d_sel_hid, d_top_vals, d_top_ids, d_anchor_tok,
        draft_k, cfg.selector_top_k, stage2_k, d_p_min, d_drafts_out, d_n_valid,
        is_neutr, tbl, d_ex, d_tl);
  }

  void run_draft_round(
      cublasHandle_t cublas,
      int32_t anchor_tok, int32_t pos0, int32_t draft_k, float p_min,
      const RawMatrixDesc& tok_embd,
      const RawMatrixDesc& draft_lm_head,
      const int32_t* draft_vocab_map,
      bool use_cuda_graph,
      int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
      cudaStream_t stream,
      int32_t* out_drafts, int32_t* out_n_valid,
      const RawMatrixDesc* rescore_lm_head = nullptr,
      const int32_t* d_dyn_ctx_ids_in = nullptr,
      const int32_t* d_dyn_ctx_cnt_in = nullptr) {
    k_df2_set_ctrl<<<1, 32, 0, stream>>>(d_anchor_tok, anchor_tok, d_pos0, pos0, d_p_min, p_min);
    const int32_t* eff_dyn_ids = (d_dyn_ctx_ids_in != nullptr) ? d_dyn_ctx_ids_in : d_dyn_ctx_ids;

    if (use_cuda_graph && draft_k >= 1 && draft_k < kDf2MaxBlock) {
      if (!exec_draft[draft_k] || graph_draft_lm_ptr[draft_k] != draft_lm_head.ptr ||
          graph_draft_dyn_ptr[draft_k] != eff_dyn_ids) {
        if (exec_draft[draft_k]) { cudaGraphExecDestroy(exec_draft[draft_k]); exec_draft[draft_k] = nullptr; }
        if (graph_draft[draft_k]) { cudaGraphDestroy(graph_draft[draft_k]); graph_draft[draft_k] = nullptr; }
        cudaError_t ce = cudaStreamSynchronize(stream);
        if (ce == cudaSuccess) {
          ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
          if (ce == cudaSuccess) {
            enqueue_draft(cublas, draft_k, p_min, tok_embd, draft_lm_head, draft_vocab_map, is_neutr, tbl, d_ex, d_tl, stream, rescore_lm_head, 0, d_dyn_ctx_ids_in, d_dyn_ctx_cnt_in);
            ce = cudaStreamEndCapture(stream, &graph_draft[draft_k]);
          }
        }
        if (ce == cudaSuccess && graph_draft[draft_k] != nullptr) {
          ce = cudaGraphInstantiate(&exec_draft[draft_k], graph_draft[draft_k], nullptr, nullptr, 0);
        }
        if (ce == cudaSuccess && exec_draft[draft_k] != nullptr) {
          graph_draft_pmin[draft_k] = p_min;
          graph_draft_lm_ptr[draft_k] = draft_lm_head.ptr;
          graph_draft_dyn_ptr[draft_k] = eff_dyn_ids;
        } else {
          fprintf(stderr, "[DFLASH2] WARNING: draft graph capture/instantiate failed (K=%d): %s (falling back to eager)\n",
                  draft_k, cudaGetErrorString(ce));
          if (exec_draft[draft_k]) { cudaGraphExecDestroy(exec_draft[draft_k]); exec_draft[draft_k] = nullptr; }
          if (graph_draft[draft_k]) { cudaGraphDestroy(graph_draft[draft_k]); graph_draft[draft_k] = nullptr; }
          (void)cudaGetLastError();
        }
      }
      bool launched = false;
      if (exec_draft[draft_k] != nullptr) {
        const cudaError_t le = cudaGraphLaunch(exec_draft[draft_k], stream);
        if (le == cudaSuccess) {
          launched = true;
        } else {
          fprintf(stderr, "[DFLASH2] WARNING: draft graph launch failed (K=%d): %s (falling back to eager)\n",
                  draft_k, cudaGetErrorString(le));
          cudaGraphExecDestroy(exec_draft[draft_k]); exec_draft[draft_k] = nullptr;
          if (graph_draft[draft_k]) { cudaGraphDestroy(graph_draft[draft_k]); graph_draft[draft_k] = nullptr; }
          (void)cudaGetLastError();
        }
      }
      if (!launched) {
        enqueue_draft(cublas, draft_k, p_min, tok_embd, draft_lm_head, draft_vocab_map, is_neutr, tbl, d_ex, d_tl, stream, rescore_lm_head, 0, d_dyn_ctx_ids_in, d_dyn_ctx_cnt_in);
      }
    } else {
      enqueue_draft(cublas, draft_k, p_min, tok_embd, draft_lm_head, draft_vocab_map, is_neutr, tbl, d_ex, d_tl, stream, rescore_lm_head, 0, d_dyn_ctx_ids_in, d_dyn_ctx_cnt_in);
    }

    cudaMemcpyAsync(h_ctrl_pinned + 2, d_drafts_out, static_cast<size_t>(draft_k) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_ctrl_pinned + 2 + kDf2MaxBlock, d_n_valid, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    for (int32_t i = 0; i < draft_k; ++i) out_drafts[i] = h_ctrl_pinned[2 + i];
    if (out_n_valid) *out_n_valid = h_ctrl_pinned[2 + kDf2MaxBlock];
  }

  void run_inject_accepted(
      cublasHandle_t cublas,
      int32_t pos0, int32_t m_acc, bool use_cuda_graph,
      int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
      cudaStream_t stream) {
    if (!loaded || m_acc <= 0) return;
    if (m_acc > kDf2MaxBlock) {
      // Adaptive long suffix burst (m_acc in 9..16): inject full range via chunked prefill path!
      inject_prefill_range(cublas, 0, m_acc, pos0, is_neutr, tbl, d_ex, d_tl, stream);
      return;
    }
    k_df2_set_i32<<<1, 32, 0, stream>>>(d_inj_pos0, pos0);
    if (use_cuda_graph && m_acc >= 1 && m_acc <= kDf2MaxBlock) {
      if (!exec_inject[m_acc]) {
        if (graph_inject[m_acc]) { cudaGraphDestroy(graph_inject[m_acc]); graph_inject[m_acc] = nullptr; }
        cudaError_t ce = cudaStreamSynchronize(stream);
        if (ce == cudaSuccess) {
          ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
          if (ce == cudaSuccess) {
            enqueue_inject_chunk(cublas, d_feat_buf, m_acc, d_inj_pos0, 0, is_neutr, tbl, d_ex, d_tl, stream);
            ce = cudaStreamEndCapture(stream, &graph_inject[m_acc]);
          }
        }
        if (ce == cudaSuccess && graph_inject[m_acc] != nullptr) {
          ce = cudaGraphInstantiate(&exec_inject[m_acc], graph_inject[m_acc], nullptr, nullptr, 0);
        }
        if (ce != cudaSuccess || exec_inject[m_acc] == nullptr) {
          fprintf(stderr, "[DFLASH2] WARNING: inject graph capture/instantiate failed (m_acc=%d): %s (falling back to eager)\n",
                  m_acc, cudaGetErrorString(ce));
          if (exec_inject[m_acc]) { cudaGraphExecDestroy(exec_inject[m_acc]); exec_inject[m_acc] = nullptr; }
          if (graph_inject[m_acc]) { cudaGraphDestroy(graph_inject[m_acc]); graph_inject[m_acc] = nullptr; }
          (void)cudaGetLastError();
        }
      }
      bool launched = false;
      if (exec_inject[m_acc] != nullptr) {
        const cudaError_t le = cudaGraphLaunch(exec_inject[m_acc], stream);
        if (le == cudaSuccess) {
          launched = true;
        } else {
          fprintf(stderr, "[DFLASH2] WARNING: inject graph launch failed (m_acc=%d): %s (falling back to eager)\n",
                  m_acc, cudaGetErrorString(le));
          cudaGraphExecDestroy(exec_inject[m_acc]); exec_inject[m_acc] = nullptr;
          if (graph_inject[m_acc]) { cudaGraphDestroy(graph_inject[m_acc]); graph_inject[m_acc] = nullptr; }
          (void)cudaGetLastError();
        }
      }
      if (!launched) {
        enqueue_inject_chunk(cublas, d_feat_buf, m_acc, d_inj_pos0, 0, is_neutr, tbl, d_ex, d_tl, stream);
      }
    } else {
      enqueue_inject_chunk(cublas, d_feat_buf, m_acc, d_inj_pos0, 0, is_neutr, tbl, d_ex, d_tl, stream);
    }
    kv_len = pos0 + m_acc;
  }

  // ===========================================================================
  // Batched Per-Slot DFlash2 Draft, Ragged KV Injection, Migration & Snapshots
  // ===========================================================================

  // Prefill range injection directly into batch pool slot `slot_id` (uses chunked 128-row encoder)
  void inject_slot_prefill_range(
      cublasHandle_t cublas, int32_t slot_id,
      int32_t m_beg, int32_t n_tok, int32_t pos_beg,
      int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
      cudaStream_t stream) {
    (void)cublas;
    if (!loaded || n_tok <= 0 || slot_id < 0 || slot_id >= batch_cap || !d_b_kc || !d_b_vc) return;
    const int32_t H = cfg.hidden;
    const size_t feat_w = static_cast<size_t>(cfg.n_extract) * H;
    const size_t kv_layer_stride = static_cast<size_t>(cfg.kv_heads) * cfg.sliding_window * cfg.head_dim;
    const size_t kv_slot_stride  = static_cast<size_t>(cfg.n_layers) * kv_layer_stride;
    __half* kc_slot = d_b_kc + static_cast<size_t>(slot_id) * kv_slot_stride;
    __half* vc_slot = d_b_vc + static_cast<size_t>(slot_id) * kv_slot_stride;

    for (int32_t off = 0; off < n_tok; off += kInjectChunk) {
      const int32_t chunk = std::min<int32_t>(kInjectChunk, n_tok - off);
      const float* feat_src = d_feat_buf + static_cast<size_t>(m_beg + off) * feat_w;
      run_q8_gemm(fc, feat_src, chunk, d_h, stream);
      k_df2_rmsnorm_f32<<<chunk, 256, 0, stream>>>(
          d_h, d_hidden_norm, d_x, H, chunk, cfg.eps, is_neutr, tbl, d_ex, d_tl, d_fc_bias);
      dim3 g_kv(static_cast<unsigned>(cfg.kv_heads), static_cast<unsigned>(chunk));
      for (int32_t l = 0; l < cfg.n_layers; ++l) {
        const DFlash2LayerWeights& L = layers[l];
        run_dual_q8_gemm(L.wk, d_k, L.wv, d_v, d_x, chunk, stream, l > 0);
        k_df2_inject_kv_fp16<<<g_kv, 128, 0, stream>>>(
            d_k, d_v, kc_slot + l * kv_layer_stride, vc_slot + l * kv_layer_stride,
            L.d_k_norm, d_inv_freq, nullptr, pos_beg + off,
            chunk, cfg.kv_heads, cfg.sliding_window, cfg.head_dim, cfg.rotary_dim, cfg.eps,
            is_neutr, tbl, d_ex, d_tl);
      }
    }
    if (static_cast<size_t>(slot_id) < slot_kv_len.size()) {
      slot_kv_len[static_cast<size_t>(slot_id)] = pos_beg + n_tok;
    }
  }

  // Phase 3: Async stream overlap pre-projection of fc + hidden_norm + all 5x(wk, wv) from d_feat_buf[0..M-1]!
  // Uses 100% disjoint scratch (d_b_pre_h, d_b_pre_x, d_b_pre_x_h, d_b_pre_k, d_b_pre_v) -> zero race with target stream!
  // Returns true iff pre-projection work was enqueued (caller records ev_df2_preproj_done before invoking ovl_draft_hook).
  bool enqueue_preproject_kv(
      int32_t M,
      int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
      cudaStream_t proj_stream) const {
    if (M <= 0 || M > kDf2MaxBatchM || !d_b_pre_k || !d_b_pre_v || !d_b_pre_h || !d_b_pre_x) return false;
    const int32_t H = cfg.hidden;
    const size_t kv_w = static_cast<size_t>(cfg.kv_heads) * cfg.head_dim;
    const size_t pre_layer_elems = static_cast<size_t>(kDf2MaxBatchM) * kv_w;

#ifndef STRATA_HIP_AMD
    if (cuda_use_nvfp4 && fc.nv != nullptr && d_b_pre_x_h != nullptr &&
        (fc.cols & 63) == 0 && (fc.nv_rb & 15) == 0) {
      const int64_t n_fc = static_cast<int64_t>(M) * fc.cols;
      k_df2_f32_to_fp16_clamped<<<static_cast<unsigned>(((n_fc >> 2) + 255) / 256), 256, 0, proj_stream>>>(
          d_feat_buf, d_b_pre_x_h, n_fc);
      RawMatrixDesc md_fc = q8mat_to_nvfp4_desc(fc);
      dispatch_multi_nvfp4_f16in_cuda(&md_fc, d_b_pre_h, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                      d_b_pre_x_h, M, 1.0f, proj_stream);
    } else
#endif
    {
      run_q8_gemm(fc, d_feat_buf, M, d_b_pre_h, proj_stream, false);
    }

    k_df2_rmsnorm_f32<<<static_cast<unsigned>(M), 256, 0, proj_stream>>>(
        d_b_pre_h, d_hidden_norm, d_b_pre_x, H, M, cfg.eps, is_neutr, tbl, d_ex, d_tl, d_fc_bias);

#ifndef STRATA_HIP_AMD
    bool all_kv_nv = (cuda_use_nvfp4 && d_b_pre_x_h != nullptr);
    for (int32_t l = 0; l < cfg.n_layers && all_kv_nv; ++l) {
      if (layers[l].wk.nv == nullptr || layers[l].wv.nv == nullptr ||
          (layers[l].wk.cols & 63) != 0 || (layers[l].wk.nv_rb & 15) != 0 || (layers[l].wv.nv_rb & 15) != 0) {
        all_kv_nv = false;
      }
    }
    if (all_kv_nv) {
      const int64_t n_x = static_cast<int64_t>(M) * H;
      k_df2_f32_to_fp16_clamped<<<static_cast<unsigned>(((n_x >> 2) + 255) / 256), 256, 0, proj_stream>>>(
          d_b_pre_x, d_b_pre_x_h, n_x);
      // Fuse 2 layers (4 matrices: wk0, wv0, wk1, wv1) per Blackwell W4A16 MMA launch -> only 3 launches for 5 layers!
      for (int32_t l = 0; l < cfg.n_layers; l += 2) {
        const auto& L0 = layers[l];
        RawMatrixDesc mk0 = q8mat_to_nvfp4_desc(L0.wk);
        RawMatrixDesc mv0 = q8mat_to_nvfp4_desc(L0.wv);
        float* pk0 = d_b_pre_k + static_cast<size_t>(l) * pre_layer_elems;
        float* pv0 = d_b_pre_v + static_cast<size_t>(l) * pre_layer_elems;
        if (l + 1 < cfg.n_layers) {
          const auto& L1 = layers[l + 1];
          RawMatrixDesc mk1 = q8mat_to_nvfp4_desc(L1.wk);
          RawMatrixDesc mv1 = q8mat_to_nvfp4_desc(L1.wv);
          float* pk1 = d_b_pre_k + static_cast<size_t>(l + 1) * pre_layer_elems;
          float* pv1 = d_b_pre_v + static_cast<size_t>(l + 1) * pre_layer_elems;
          dispatch_multi_nvfp4_f16in_cuda(&mk0, pk0, &mv0, pv0, &mk1, pk1, &mv1, pv1, d_b_pre_x_h, M, 1.0f, proj_stream);
        } else {
          dispatch_multi_nvfp4_f16in_cuda(&mk0, pk0, &mv0, pv0, nullptr, nullptr, nullptr, nullptr, d_b_pre_x_h, M, 1.0f, proj_stream);
        }
      }
    } else
#endif
    {
      for (int32_t l = 0; l < cfg.n_layers; ++l) {
        const DFlash2LayerWeights& L = layers[l];
        float* pkl = d_b_pre_k + static_cast<size_t>(l) * pre_layer_elems;
        float* pvl = d_b_pre_v + static_cast<size_t>(l) * pre_layer_elems;
        run_dual_q8_gemm(L.wk, pkl, L.wv, pvl, d_b_pre_x, M, proj_stream, l > 0);
      }
    }
    return true;
  }

  // [M9-A3] Zero-Bubble Overlapped Speculative Next-Round Draft (Draft || Target L36..L39 + lm_head + verify)!
  // Runs on df2_proj_stream strictly AFTER ev_df2_preproj_done and BEFORE ev_df2_ovl_done.
  // Reads d_b_kc/d_b_vc read-only + private FP16 overlay d_ovl_kc/d_ovl_vc -> NEVER mutates live ring buffer or cuBLAS!
  void enqueue_overlapped_draft_single(
      int32_t draft_k,
      const RawMatrixDesc& tok_embd,
      const RawMatrixDesc& draft_lm_head,
      const int32_t* draft_vocab_map,
      const SlotSpecParams* d_slot_params,
      int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
      cudaStream_t proj_stream,
      const RawMatrixDesc* rescore_lm_head = nullptr,
      const int32_t* d_dyn_ctx_ids_in = nullptr,
      const int32_t* d_dyn_ctx_cnt_in = nullptr,
      const SlotSpecParams* ovl_sp_dev = nullptr,
      float* ovl_draft_q = nullptr,
      int32_t* ovl_q_ids = nullptr,
      float* ovl_q_probs = nullptr,
      int32_t ovl_tree_mode = 0,
      float* ovl_alt_draft_q = nullptr,
      int32_t* ovl_alt_q_ids = nullptr,
      float* ovl_alt_q_probs = nullptr,
      const int32_t* d_ovl_alt_pack = nullptr) const {
    if (draft_k < 1 || draft_k >= kDf2MaxBlock ||
        !d_ovl_kc || !d_ovl_vc || !d_b_pre_k || !d_b_pre_v ||
        !d_ovl_anchor_tok || !d_ovl_pos0 || !d_ovl_start_pos || !d_ovl_len ||
        !d_ovl_drafts_out || !d_ovl_n_valid) {
      return;
    }
    const int32_t B_df = draft_k + 1;
    const int32_t H = cfg.hidden;

    Df2LayerKNormPtrs kn{};
    for (int32_t l = 0; l < cfg.n_layers; ++l) kn.p[l] = layers[l].d_k_norm;
    dim3 g_ovl(static_cast<unsigned>(cfg.kv_heads), static_cast<unsigned>(kDf2MaxBlock), static_cast<unsigned>(cfg.n_layers));
    k_df2_prep_ovl_kv_fp16<<<g_ovl, 128, 0, proj_stream>>>(
        d_b_pre_k, d_b_pre_v, d_ovl_kc, d_ovl_vc, kn, d_inv_freq,
        d_ovl_start_pos, d_ovl_len,
        cfg.n_layers, kDf2MaxBatchM, cfg.kv_heads, cfg.head_dim, cfg.rotary_dim, cfg.eps,
        is_neutr, tbl, d_ex, d_tl, d_ovl_alt_pack);

    k_df2_setup_inputs_batch<<<1u, 32, 0, proj_stream>>>(
        d_ovl_anchor_tok, d_ovl_pos0, cfg.mask_token_id, 1, B_df, d_b_df_toks, d_b_df_pos);
    k_embed_lookup_batch<<<dim3(static_cast<unsigned>((H + 255) / 256), static_cast<unsigned>(B_df)), 256, 0, proj_stream>>>(
        tok_embd.ptr, tok_embd.qtype, H, tok_embd.row_bytes, d_b_df_toks, B_df, d_b_h, nullptr, 0);

    dim3 g_nkv(static_cast<unsigned>(cfg.kv_heads), static_cast<unsigned>(B_df));
#ifdef STRATA_HIP_AMD
    const bool fuse_f16_h = false;
    const bool fuse_f16_q = false;
    const bool fuse_f16_i = false;
    __half* f16_x = nullptr;
#else
    const bool en_fuse_f16 = df2_fuse_f16_h_enabled();
    const bool fuse_f16_h = (en_fuse_f16 && cuda_use_nvfp4 && d_cuda_x_h != nullptr &&
                             static_cast<size_t>(B_df) * static_cast<size_t>(H) * sizeof(__half) <= cuda_x_h_bytes &&
                             (H & 3) == 0);
    const size_t q_w_elems = static_cast<size_t>(cfg.heads) * static_cast<size_t>(cfg.head_dim);
    const bool fuse_f16_q = (en_fuse_f16 && cuda_use_nvfp4 && d_cuda_x_h != nullptr &&
                             static_cast<size_t>(B_df) * q_w_elems * sizeof(__half) <= cuda_x_h_bytes);
    const bool fuse_f16_i = (en_fuse_f16 && cuda_use_nvfp4 && d_cuda_x_h != nullptr &&
                             static_cast<size_t>(B_df) * static_cast<size_t>(cfg.intermediate) * sizeof(__half) <= cuda_x_h_bytes);
    __half* f16_x = d_cuda_x_h;
#endif

    const bool do_w2_rescore = (draft_lm_head.qtype == GGML_W2 && rescore_lm_head != nullptr &&
                                rescore_lm_head->ptr != nullptr && df2_rescore_qtype_supported(rescore_lm_head->qtype));
    const bool fuse_conv_norm = df2_fuse_conv_norm_enabled() && (cfg.conv_group_size > 0) &&
                                ((cfg.conv_group_size & 3) == 0) && ((H & 3) == 0);
    const bool fast_attn_ok = df2_fast_attn_enabled() && cfg.head_dim == 128 && cfg.kv_heads > 0 &&
                              (cfg.heads % cfg.kv_heads) == 0 && (cfg.heads / cfg.kv_heads) >= 4 &&
                              (((cfg.heads / cfg.kv_heads) & 3) == 0);
    const bool fuse_qrope_kv = df2_fuse_qrope_kv_enabled() && fast_attn_ok;
#ifdef STRATA_HIP_AMD
    const bool will_use_lm_ef = false;
#else
    const bool will_use_lm_ef =
        (df2_lm_ef_enabled() && d_cuda_x_h != nullptr && !do_w2_rescore &&
         cuda_use_nvfp4 && sel_hid_w.nv != nullptr &&
         draft_lm_head.qtype == GGML_NVFP4 &&
         (draft_lm_head.cols & 63) == 0 && (draft_lm_head.row_bytes & 15) == 0 &&
         (!draft_lm_head.p6_dense_active || (draft_lm_head.cols & 255) == 0) &&
         static_cast<size_t>(draft_k) * static_cast<size_t>(draft_lm_head.cols) * sizeof(__half) <= cuda_x_h_bytes &&
         fuse_f16_h);
#endif
    bool final_norm_done = false;
    bool prev_attn_norm_done = false;
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
      const DFlash2LayerWeights& L = layers[l];

      if (!prev_attn_norm_done) {
        k_df2_rmsnorm_f32<<<B_df, 256, 0, proj_stream>>>(
            d_b_h, L.d_attn_norm, d_b_x, H, B_df, cfg.eps, is_neutr, tbl, d_ex, d_tl, nullptr,
            fuse_f16_h ? f16_x : nullptr);
      }
      prev_attn_norm_done = false;
      run_q8_gemm(L.attn_conv_proj, d_b_x, B_df, d_b_dyn, proj_stream, fuse_f16_h);
      if (fuse_conv_norm) {
        launch_df2_dyn_conv_f32_vec4<0, false>(
            d_b_x, d_b_dyn, L.d_attn_conv_base, nullptr, fuse_f16_h ? nullptr : d_b_conv, B_df, H, cfg.conv_group_size, B_df,
            fuse_f16_h ? f16_x : nullptr, proj_stream);
      } else {
        k_df2_dyn_conv_f32<0, false><<<B_df, 256, 0, proj_stream>>>(
            d_b_x, d_b_dyn, L.d_attn_conv_base, nullptr, d_b_conv, B_df, H, cfg.conv_group_size, B_df,
            fuse_f16_h ? f16_x : nullptr);
      }

      run_tri_q8_gemm(L.wq, d_b_q, L.wk, d_b_k, L.wv, d_b_v, d_b_conv, B_df, proj_stream, fuse_f16_h);

      if (fuse_qrope_kv) {
        dim3 g_qk(static_cast<unsigned>(cfg.heads + cfg.kv_heads), static_cast<unsigned>(B_df));
        strata_launch_pdl_direct(
            df2_pdl_enabled(), k_df2_qrope_kv_prep_fp16_batch, g_qk, dim3(128), 0, proj_stream,
            d_b_q, d_b_k, d_b_v, d_b_tmp_k, d_b_tmp_v, L.d_q_norm, L.d_k_norm, d_inv_freq, d_ovl_pos0,
            1, B_df, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.rotary_dim, cfg.eps,
            is_neutr, tbl, d_ex, d_tl, static_cast<const int32_t*>(nullptr));
      } else {
        k_df2_noise_kv_prep_fp16<<<g_nkv, 128, 0, proj_stream>>>(
            d_b_k, d_b_v, d_b_tmp_k, d_b_tmp_v, L.d_k_norm, d_inv_freq, d_b_df_pos,
            B_df, cfg.kv_heads, cfg.head_dim, cfg.rotary_dim, cfg.eps, is_neutr, tbl, d_ex, d_tl);
      }
      bool attn_f16_ready = false;
      enqueue_attn_layer(
          d_b_q, d_b_kc, d_b_vc, d_b_tmp_k, d_b_tmp_v, L.d_q_norm,
          d_b_slot_ids, d_ovl_pos0, l, 1, B_df, d_b_x,
          d_b_att_part_o, d_b_att_part_m, d_b_att_part_l, kDf2AttnMaxBatchSplitSlots,
          is_neutr, tbl, d_ex, d_tl, proj_stream,
          d_ovl_kc, d_ovl_vc, d_ovl_len,
          fuse_f16_q ? f16_x : nullptr, &attn_f16_ready, fuse_qrope_kv);

      run_q8_gemm(L.wo, d_b_x, B_df, d_b_conv, proj_stream, attn_f16_ready);
      const bool fused_mlp_norm =
          fuse_conv_norm &&
          launch_df2_dyn_conv_norm_f32<1, true, false>(
              d_b_conv, d_b_dyn, L.d_attn_conv_base, d_b_h, d_b_h, L.d_mlp_norm, d_b_x,
              B_df, H, cfg.conv_group_size, B_df, cfg.eps, is_neutr, tbl, d_ex, d_tl,
              fuse_f16_h ? f16_x : nullptr, proj_stream);
      if (!fused_mlp_norm) {
        k_df2_dyn_conv_f32<1, true><<<B_df, 256, 0, proj_stream>>>(
            d_b_conv, d_b_dyn, L.d_attn_conv_base, d_b_h, d_b_h, B_df, H, cfg.conv_group_size, B_df);
        k_df2_rmsnorm_f32<<<B_df, 256, 0, proj_stream>>>(
            d_b_h, L.d_mlp_norm, d_b_x, H, B_df, cfg.eps, is_neutr, tbl, d_ex, d_tl, nullptr,
            fuse_f16_h ? f16_x : nullptr);
      }

      run_q8_gemm(L.mlp_conv_proj, d_b_x, B_df, d_b_dyn, proj_stream, fuse_f16_h);
      if (fuse_conv_norm) {
        launch_df2_dyn_conv_f32_vec4<0, false>(
            d_b_x, d_b_dyn, L.d_mlp_conv_base, nullptr, fuse_f16_h ? nullptr : d_b_conv, B_df, H, cfg.conv_group_size, B_df,
            fuse_f16_h ? f16_x : nullptr, proj_stream);
      } else {
        k_df2_dyn_conv_f32<0, false><<<B_df, 256, 0, proj_stream>>>(
            d_b_x, d_b_dyn, L.d_mlp_conv_base, nullptr, d_b_conv, B_df, H, cfg.conv_group_size, B_df,
            fuse_f16_h ? f16_x : nullptr);
      }

      run_fused_gate_up_swiglu_down(
          L.gate, L.up, L.down, d_b_gate, d_b_up, d_b_conv, B_df, d_b_conv,
          fuse_f16_h, fuse_f16_i, fuse_conv_norm && fuse_f16_i,
          is_neutr, tbl, d_ex, d_tl, proj_stream);
      if (l + 1 < cfg.n_layers) {
        prev_attn_norm_done =
            fuse_conv_norm &&
            launch_df2_dyn_conv_norm_f32<1, true, false>(
                d_b_conv, d_b_dyn, L.d_mlp_conv_base, d_b_h, d_b_h, layers[l + 1].d_attn_norm, d_b_x,
                B_df, H, cfg.conv_group_size, B_df, cfg.eps, is_neutr, tbl, d_ex, d_tl,
                fuse_f16_h ? f16_x : nullptr, proj_stream);
        if (!prev_attn_norm_done) {
          k_df2_dyn_conv_f32<1, true><<<B_df, 256, 0, proj_stream>>>(
              d_b_conv, d_b_dyn, L.d_mlp_conv_base, d_b_h, d_b_h, B_df, H, cfg.conv_group_size, B_df);
        }
      } else {
        const int32_t* eff_dyn_ids_chk = (d_dyn_ctx_ids_in != nullptr) ? d_dyn_ctx_ids_in : d_dyn_ctx_ids;
        const int32_t* eff_dyn_cnt_chk = (d_dyn_ctx_cnt_in != nullptr) ? d_dyn_ctx_cnt_in : d_dyn_ctx_cnt;
        const bool need_f32_dyn = (!do_w2_rescore && draft_vocab_map != nullptr &&
                                   rescore_lm_head != nullptr && rescore_lm_head->ptr != nullptr &&
                                   df2_rescore_qtype_supported(rescore_lm_head->qtype) &&
                                   eff_dyn_ids_chk != nullptr && eff_dyn_cnt_chk != nullptr &&
                                   dyn_ctx_slot_cap > 0 && df2_dyn_ctx_enabled());
        final_norm_done =
            fuse_conv_norm &&
            launch_df2_dyn_conv_norm_f32<1, true, true>(
                d_b_conv, d_b_dyn, L.d_mlp_conv_base, d_b_h, nullptr, d_out_norm,
                (will_use_lm_ef && !need_f32_dyn) ? nullptr : d_b_x,
                B_df, H, cfg.conv_group_size, B_df, cfg.eps, is_neutr, tbl, d_ex, d_tl,
                fuse_f16_h ? f16_x : nullptr, proj_stream);
        if (!final_norm_done) {
          k_df2_dyn_conv_f32<1, true><<<B_df, 256, 0, proj_stream>>>(
              d_b_conv, d_b_dyn, L.d_mlp_conv_base, d_b_h, d_b_h, B_df, H, cfg.conv_group_size, B_df);
        }
      }
    }

    if (!final_norm_done) {
      k_df2_rmsnorm_draft_pos_batch_f32<<<static_cast<unsigned>(draft_k), 256, 0, proj_stream>>>(
          d_b_h, d_out_norm, d_b_x, H, 1, draft_k, cfg.eps, is_neutr, tbl, d_ex, d_tl,
          fuse_f16_h ? f16_x : nullptr);
    }
    const int32_t pin_v = do_w2_rescore ? rescore_lm_head->rows : 0;
    const int32_t stage2_k = do_w2_rescore
        ? std::max<int32_t>(cfg.selector_top_k, cfg.rescore_top_k)
        : std::max<int32_t>(cfg.selector_top_k, cfg.q_stage2_k);
    bool lm_quant_ready = false;
    bool lm_s1_fused = false;
    bool lm_s2_fused = false;
    bool lm_sel_fused = false;
    int32_t lm_fuse_n_blks = 256;
    const float* lm_pv = d_b_part_vals;
    const int32_t* lm_pi = d_b_part_ids;
    const float* lm_pmv = nullptr;
    const int32_t* lm_pmi = nullptr;
    const bool can_s2_b = (!do_w2_rescore && draft_vocab_map == nullptr && pin_v == 0);
    run_lm_head(nullptr, draft_lm_head, d_b_x, draft_k, d_b_logits, proj_stream, &lm_quant_ready, fuse_f16_h,
                do_w2_rescore ? nullptr : d_b_part_vals,
                do_w2_rescore ? nullptr : d_b_part_ids,
                stage2_k, cfg.vocab,
                &lm_s1_fused, &lm_fuse_n_blks, &lm_pv, &lm_pi,
                can_s2_b ? d_b_lm_s2_cnt : nullptr,
                can_s2_b ? d_b_top_vals  : nullptr,
                can_s2_b ? d_b_top_ids   : nullptr,
                can_s2_b ? &sel_hid_w    : nullptr,
                can_s2_b ? d_b_sel_hid   : nullptr,
                &lm_s2_fused, &lm_sel_fused,
                &lm_pmv, &lm_pmi);
    if (!lm_sel_fused) {
      run_q8_gemm(sel_hid_w, d_b_x, draft_k, d_b_sel_hid, proj_stream, lm_quant_ready);
    }

    if (!lm_s1_fused) {
      dim3 g_tk1(256u, static_cast<unsigned>(draft_k));
      if (draft_lm_head.rows <= 262144) {
        k_df2_topk16_stage1<4><<<g_tk1, 256, 0, proj_stream>>>(
            d_b_logits, draft_k, draft_lm_head.rows, kDf2Stage1TopK, d_b_part_vals, d_b_part_ids);
      } else {
        k_df2_topk16_stage1<8><<<g_tk1, 256, 0, proj_stream>>>(
            d_b_logits, draft_k, draft_lm_head.rows, kDf2Stage1TopK, d_b_part_vals, d_b_part_ids);
      }
      lm_fuse_n_blks = 256;
      lm_pv = d_b_part_vals;
      lm_pi = d_b_part_ids;
      lm_pmv = nullptr;
      lm_pmi = nullptr;
    }
    if (!lm_s2_fused) {
      launch_df2_topk16_stage2(
          lm_pv, lm_pi, draft_vocab_map, draft_k, lm_fuse_n_blks, kDf2Stage1TopK, stage2_k,
          d_b_top_vals, d_b_top_ids, pin_v, proj_stream, lm_pmv, lm_pmi);
    }
    if (do_w2_rescore) {
      if (rescore_lm_head->qtype == GGML_NVFP4) {
        k_mtp_top16_rescore_nvfp4<<<dim3(static_cast<unsigned>(stage2_k), static_cast<unsigned>(draft_k)), 128, 0, proj_stream>>>(
            rescore_lm_head->ptr, rescore_lm_head->row_bytes,
            d_b_top_ids, d_b_x, d_b_top_vals, draft_k, rescore_lm_head->rows, H, stage2_k,
            rescore_lm_head->p6_dense_active, rescore_lm_head->p6_dense_base_off, rescore_lm_head->uniform_s2);
      } else {
        k_df2_rescore_topk_generic<<<static_cast<unsigned>(draft_k), 256, 0, proj_stream>>>(
            rescore_lm_head->ptr, rescore_lm_head->qtype, rescore_lm_head->row_bytes,
            d_b_top_ids, d_b_x, d_b_top_vals, draft_k, rescore_lm_head->rows, H, stage2_k,
            rescore_lm_head->p6_dense_active, rescore_lm_head->p6_dense_base_off, rescore_lm_head->uniform_s2);
      }
      const int32_t* eff_dyn_ids = (d_dyn_ctx_ids_in != nullptr) ? d_dyn_ctx_ids_in : d_dyn_ctx_ids;
      const int32_t* eff_dyn_cnt = (d_dyn_ctx_cnt_in != nullptr) ? d_dyn_ctx_cnt_in : d_dyn_ctx_cnt;
      if (eff_dyn_ids != nullptr && eff_dyn_cnt != nullptr && dyn_ctx_slot_cap > 0 && df2_dyn_ctx_enabled()) {
        k_df2_score_dyn_ctx_rows<<<static_cast<unsigned>(draft_k), 256, 0, proj_stream>>>(
            rescore_lm_head->ptr, rescore_lm_head->qtype, rescore_lm_head->row_bytes,
            rescore_lm_head->rows, H,
            rescore_lm_head->p6_dense_active, rescore_lm_head->p6_dense_base_off, rescore_lm_head->uniform_s2,
            d_b_x, d_b_slot_ids, 0, dyn_ctx_slot_cap,
            eff_dyn_ids, eff_dyn_cnt,
            draft_k, draft_k, stage2_k, d_b_top_vals, d_b_top_ids);
      }
      k_df2_prune_rescored_topk<<<static_cast<unsigned>(draft_k), 64, 0, proj_stream>>>(
          d_b_top_vals, d_b_top_ids, draft_k, stage2_k, cfg.selector_top_k);
    } else if (draft_vocab_map != nullptr && rescore_lm_head != nullptr && rescore_lm_head->ptr != nullptr &&
               df2_rescore_qtype_supported(rescore_lm_head->qtype)) {
      const int32_t* eff_dyn_ids = (d_dyn_ctx_ids_in != nullptr) ? d_dyn_ctx_ids_in : d_dyn_ctx_ids;
      const int32_t* eff_dyn_cnt = (d_dyn_ctx_cnt_in != nullptr) ? d_dyn_ctx_cnt_in : d_dyn_ctx_cnt;
      if (eff_dyn_ids != nullptr && eff_dyn_cnt != nullptr && dyn_ctx_slot_cap > 0 && df2_dyn_ctx_enabled()) {
        k_df2_score_dyn_ctx_rows<<<static_cast<unsigned>(draft_k), 256, 0, proj_stream>>>(
            rescore_lm_head->ptr, rescore_lm_head->qtype, rescore_lm_head->row_bytes,
            rescore_lm_head->rows, H,
            rescore_lm_head->p6_dense_active, rescore_lm_head->p6_dense_base_off, rescore_lm_head->uniform_s2,
            d_b_x, d_b_slot_ids, 0, dyn_ctx_slot_cap,
            eff_dyn_ids, eff_dyn_cnt,
            draft_k, draft_k, stage2_k, d_b_top_vals, d_b_top_ids);
      }
    }
    const SlotSpecParams* eff_sp = (ovl_sp_dev != nullptr) ? ovl_sp_dev : d_slot_params;
    float*   eff_draft_q = (ovl_draft_q != nullptr) ? ovl_draft_q : d_b_draft_q;
    int32_t* eff_q_ids   = (ovl_q_ids   != nullptr) ? ovl_q_ids   : d_b_q_ids;
    float*   eff_q_probs = (ovl_q_probs != nullptr) ? ovl_q_probs : d_b_q_probs;
    // [v16] Optional disjoint alt0 emission during OVL draft (tap >= 1 -> shifted to tap-1 on OVL HIT!).
    const bool ovl_emit_alt0 =
        (ovl_tree_mode > 0 && d_ovl_alt_drafts != nullptr && d_ovl_alt_k != nullptr && draft_k >= 3 &&
         (ovl_sp_dev == nullptr || (ovl_alt_draft_q != nullptr && ovl_alt_q_ids != nullptr && ovl_alt_q_probs != nullptr)));
    const int32_t ovl_skip_dedup = (!do_w2_rescore && draft_vocab_map == nullptr) ? 64 : 0;
    const int32_t ovl_seq_flags = ovl_emit_alt0
        ? ((default_sequoia_flags(true, false, draft_k) & ~16) | 256 | ovl_skip_dedup)
        : (((ovl_sp_dev != nullptr) ? (default_sequoia_flags(false, false) & 4) : 0) | ovl_skip_dedup);
    const float ovl_coact_lam = ovl_emit_alt0 ? default_coact_lambda() : 0.0f;
    const bool ovl_use_wcand = df2_par_wcand_enabled() && df2_fast_walk_enabled() && d_b_wcand != nullptr;
    if (ovl_use_wcand) {
      const int32_t k_prep = std::min<int32_t>(kDf2MaxTopK, stage2_k);
      dim3 g_wc(static_cast<unsigned>((k_prep + 3) >> 2), static_cast<unsigned>(draft_k));
      strata_launch_pdl_direct(
          df2_pdl_enabled(), k_df2_wcand_prep_bf16, g_wc, dim3(128), 0, proj_stream,
          d_succ_cb, d_b_sel_hid, d_b_top_ids, eff_sp,
          cfg.vocab, draft_k, draft_k, cfg.selector_top_k, stage2_k,
          d_b_wcand, kDf2MaxTopK);
    }
    if (df2_fast_walk_enabled()) {
      strata_launch_pdl_direct(
          df2_pdl_enabled(), k_df2_selector_walk_batch_bf16_fast, dim3(1u), dim3(256), 0, proj_stream,
          d_pred_cb, d_succ_cb, d_b_sel_hid, d_b_top_vals, d_b_top_ids,
          d_ovl_anchor_tok, d_ovl_p_min, eff_sp,
          static_cast<const uint32_t*>(nullptr), 0, 0, cfg.vocab,
          1, draft_k, cfg.selector_top_k, stage2_k,
          d_ovl_drafts_out, d_ovl_n_valid, eff_draft_q, eff_q_ids, eff_q_probs,
          is_neutr, tbl, d_ex, d_tl,
          ovl_emit_alt0 ? ovl_tree_mode : 0,
          ovl_emit_alt0 ? d_ovl_alt_drafts : nullptr,
          ovl_emit_alt0 ? d_ovl_alt_k : nullptr,
          ovl_emit_alt0 ? ovl_alt_draft_q : nullptr,
          ovl_emit_alt0 ? ovl_alt_q_ids : nullptr,
          ovl_emit_alt0 ? ovl_alt_q_probs : nullptr,
          d_b_z_ratio_ema, d_b_ema_acc, ovl_emit_alt0 ? d_l0_router_sig : nullptr, ovl_seq_flags, ovl_coact_lam,
          static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr),
          static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr),
          ovl_emit_alt0 ? 2 : 1, static_cast<const int32_t*>(nullptr), 0, SampledTreeAltQBuf{},
          ovl_use_wcand ? d_b_wcand : nullptr, ovl_use_wcand ? kDf2MaxTopK : 0);
    } else {
      k_df2_selector_walk_batch_bf16<<<1u, 256, 0, proj_stream>>>(
          d_pred_cb, d_succ_cb, d_b_sel_hid, d_b_top_vals, d_b_top_ids,
          d_ovl_anchor_tok, d_ovl_p_min, eff_sp,
          nullptr, 0, 0, cfg.vocab,
          1, draft_k, cfg.selector_top_k, stage2_k,
          d_ovl_drafts_out, d_ovl_n_valid, eff_draft_q, eff_q_ids, eff_q_probs,
          is_neutr, tbl, d_ex, d_tl,
          ovl_emit_alt0 ? ovl_tree_mode : 0,
          ovl_emit_alt0 ? d_ovl_alt_drafts : nullptr,
          ovl_emit_alt0 ? d_ovl_alt_k : nullptr,
          ovl_emit_alt0 ? ovl_alt_draft_q : nullptr,
          ovl_emit_alt0 ? ovl_alt_q_ids : nullptr,
          ovl_emit_alt0 ? ovl_alt_q_probs : nullptr,
          d_b_z_ratio_ema, d_b_ema_acc, ovl_emit_alt0 ? d_l0_router_sig : nullptr, ovl_seq_flags, ovl_coact_lam,
          nullptr, nullptr, nullptr, nullptr, ovl_emit_alt0 ? 2 : 1);
    }
  }

  // Single-launch (~15 us) post-verify scatter of pre-projected K/V into per-slot FP16 ring buffer!
  void enqueue_scatter_preproj_kv_batch_ragged(
      int32_t M_pad,
      int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
      cudaStream_t stream) const {
    if (M_pad <= 0 || !d_b_pre_k || !d_b_pre_v || !d_b_kc || !d_b_vc) return;
    Df2LayerKNormPtrs kn{};
    for (int32_t l = 0; l < cfg.n_layers; ++l) kn.p[l] = layers[l].d_k_norm;
    dim3 g(static_cast<unsigned>(cfg.kv_heads), static_cast<unsigned>(M_pad), static_cast<unsigned>(cfg.n_layers));
    k_df2_scatter_preproj_kv_fp16_batch_ragged<<<g, 128, 0, stream>>>(
        d_b_pre_k, d_b_pre_v, d_b_kc, d_b_vc, kn, d_inv_freq,
        d_b_inj_src_idx, d_b_inj_slot_id, d_b_inj_pos,
        cfg.n_layers, kDf2MaxBatchM, M_pad,
        cfg.kv_heads, cfg.sliding_window, cfg.head_dim, cfg.rotary_dim, cfg.eps,
        is_neutr, tbl, d_ex, d_tl);
  }

  void enqueue_inject_batch_ragged(
      cublasHandle_t cublas, int32_t M_pad,
      int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
      cudaStream_t stream) {
    (void)cublas;
    if (M_pad <= 0) return;
    const int32_t H = cfg.hidden;
    const int32_t feat_w = cfg.n_extract * H;

    k_df2_gather_feats<<<dim3(static_cast<unsigned>((feat_w + 255) / 256), static_cast<unsigned>(M_pad)), 256, 0, stream>>>(
        d_feat_buf, d_b_inj_src_idx, d_b_inj_slot_id, d_b_feat_packed, M_pad, feat_w);
    run_q8_gemm(fc, d_b_feat_packed, M_pad, d_b_h, stream);
    k_df2_rmsnorm_f32<<<M_pad, 256, 0, stream>>>(
        d_b_h, d_hidden_norm, d_b_x, H, M_pad, cfg.eps, is_neutr, tbl, d_ex, d_tl, d_fc_bias);

    dim3 g_kv(static_cast<unsigned>(cfg.kv_heads), static_cast<unsigned>(M_pad));
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
      const DFlash2LayerWeights& L = layers[l];
      run_dual_q8_gemm(L.wk, d_b_k, L.wv, d_b_v, d_b_x, M_pad, stream, l > 0);
      k_df2_inject_kv_fp16_batch_ragged<<<g_kv, 128, 0, stream>>>(
          d_b_k, d_b_v, d_b_kc, d_b_vc, L.d_k_norm, d_inv_freq,
          d_b_inj_slot_id, d_b_inj_pos, l, cfg.n_layers,
          M_pad, cfg.kv_heads, cfg.sliding_window, cfg.head_dim, cfg.rotary_dim, cfg.eps,
          is_neutr, tbl, d_ex, d_tl);
    }
  }

  // Async CUDA-Graphed ragged multi-slot KV injection (bucketed M_pad in {1,2,4,8,12,16,24,32,48,64,96,128})
  void run_inject_accepted_batch_ragged(
      cublasHandle_t cublas,
      int32_t m_tot,
      const int32_t* h_src_idx,
      const int32_t* h_slot_id,
      const int32_t* h_pos,
      bool use_cuda_graph,
      int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
      cudaStream_t stream,
      bool use_preproj = false) {
    if (!loaded || m_tot <= 0 || batch_cap <= 0 || !d_b_kc) return;
    static constexpr int32_t kBuckets[kDf2InjBuckets] = {1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128};

    for (int32_t off = 0; off < m_tot; off += kDf2MaxBatchM) {
      if (off > 0) cudaStreamSynchronize(stream);
      const int32_t cnt = std::min<int32_t>(kDf2MaxBatchM, m_tot - off);
      if (use_preproj && d_b_pre_k != nullptr && d_b_pre_v != nullptr) {
        for (int32_t i = 0; i < cnt; ++i) {
          h_b_inj_src_idx_p[i] = h_src_idx[off + i];
          h_b_inj_slot_id_p[i] = h_slot_id[off + i];
          h_b_inj_pos_p[i]     = h_pos[off + i];
        }
        cudaMemcpyAsync(d_b_inj_src_idx, h_b_inj_src_idx_p, static_cast<size_t>(cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_b_inj_slot_id, h_b_inj_slot_id_p, static_cast<size_t>(cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_b_inj_pos,     h_b_inj_pos_p,     static_cast<size_t>(cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        enqueue_scatter_preproj_kv_batch_ragged(cnt, is_neutr, tbl, d_ex, d_tl, stream);
        continue;
      }
      int bi = kDf2InjBuckets - 1;
      for (int i = 0; i < kDf2InjBuckets; ++i) {
        if (cnt <= kBuckets[i]) { bi = i; break; }
      }
      const int32_t m_pad = use_cuda_graph ? kBuckets[bi] : cnt;
      for (int32_t i = 0; i < cnt; ++i) {
        h_b_inj_src_idx_p[i] = h_src_idx[off + i];
        h_b_inj_slot_id_p[i] = h_slot_id[off + i];
        h_b_inj_pos_p[i]     = h_pos[off + i];
      }
      for (int32_t i = cnt; i < m_pad; ++i) {
        h_b_inj_src_idx_p[i] = 0;
        h_b_inj_slot_id_p[i] = -1;
        h_b_inj_pos_p[i]     = 0;
      }
      cudaMemcpyAsync(d_b_inj_src_idx, h_b_inj_src_idx_p, static_cast<size_t>(m_pad) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(d_b_inj_slot_id, h_b_inj_slot_id_p, static_cast<size_t>(m_pad) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(d_b_inj_pos,     h_b_inj_pos_p,     static_cast<size_t>(m_pad) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

      if (use_cuda_graph) {
        if (!exec_inject_batch[bi]) {
          if (graph_inject_batch[bi]) { cudaGraphDestroy(graph_inject_batch[bi]); graph_inject_batch[bi] = nullptr; }
          cudaError_t ce = cudaStreamSynchronize(stream);
          if (ce == cudaSuccess) {
            ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
            if (ce == cudaSuccess) {
              enqueue_inject_batch_ragged(cublas, m_pad, is_neutr, tbl, d_ex, d_tl, stream);
              ce = cudaStreamEndCapture(stream, &graph_inject_batch[bi]);
            }
          }
          if (ce == cudaSuccess && graph_inject_batch[bi] != nullptr) {
            ce = cudaGraphInstantiate(&exec_inject_batch[bi], graph_inject_batch[bi], nullptr, nullptr, 0);
          }
          if (ce != cudaSuccess || exec_inject_batch[bi] == nullptr) {
            fprintf(stderr, "[DFLASH2] WARNING: batch inject graph capture/instantiate failed (bi=%d, m_pad=%d): %s (falling back to eager)\n",
                    bi, m_pad, cudaGetErrorString(ce));
            if (exec_inject_batch[bi]) { cudaGraphExecDestroy(exec_inject_batch[bi]); exec_inject_batch[bi] = nullptr; }
            if (graph_inject_batch[bi]) { cudaGraphDestroy(graph_inject_batch[bi]); graph_inject_batch[bi] = nullptr; }
            (void)cudaGetLastError();
          }
        }
        bool launched = false;
        if (exec_inject_batch[bi] != nullptr) {
          const cudaError_t le = cudaGraphLaunch(exec_inject_batch[bi], stream);
          if (le == cudaSuccess) {
            launched = true;
          } else {
            fprintf(stderr, "[DFLASH2] WARNING: batch inject graph launch failed (bi=%d, m_pad=%d): %s (falling back to eager)\n",
                    bi, m_pad, cudaGetErrorString(le));
            cudaGraphExecDestroy(exec_inject_batch[bi]); exec_inject_batch[bi] = nullptr;
            if (graph_inject_batch[bi]) { cudaGraphDestroy(graph_inject_batch[bi]); graph_inject_batch[bi] = nullptr; }
            (void)cudaGetLastError();
          }
        }
        if (!launched) {
          enqueue_inject_batch_ragged(cublas, m_pad, is_neutr, tbl, d_ex, d_tl, stream);
        }
      } else {
        enqueue_inject_batch_ragged(cublas, m_pad, is_neutr, tbl, d_ex, d_tl, stream);
      }
    }
  }

  // Runtime feature flags and overrides for Sequoia speculative tree drafting
  static inline int32_t default_sequoia_flags(
      bool adapt_s_bkt = false, bool allow_multibranch = false, int32_t draft_k = 0,
      bool allow_wide_tree_s16 = false, bool allow_wide_tree_s12 = true) {
    int32_t f = 7;  // b0=Sequoia Tree-DP, b1=CoactTree, b2=Online W2 Z-Cal
    if (const char* e = getenv("STRATA_NO_SEQUOIA_TREE");    e && atoi(e) != 0) f &= ~1;
    if (const char* e = getenv("STRATA_NO_COACT_TREE");      e && atoi(e) != 0) f &= ~2;
    if (const char* e = getenv("STRATA_NO_W2_ZCAL");         e && atoi(e) != 0) f &= ~4;
    if (adapt_s_bkt) f |= 8;
    if (allow_multibranch) {
      const char* e = getenv("STRATA_NO_MULTIBRANCH_TREE");
      if (!(e && atoi(e) != 0)) f |= 16;
    }
    if (df2_seq_cal_enabled()) f |= 32;  // [v15] b5=calibrated sampled Sequoia pre-walk (STRATA_DF2_SEQ_CAL=1)
    const int32_t s12_mode = df2_seq_s12_mode();
    if (s12_mode > 0 || (s12_mode < 0 && draft_k > 7)) {
      f |= 128; // [v15.8] b7=S=12 Sequoia tier + shorter-linear baseline (auto: K>7; STRATA_DF2_SEQ_S12=0|1 overrides)
    }
    if (allow_wide_tree_s16 && adapt_s_bkt && draft_k > 0 && draft_k <= 7 && df2_wide_tree_s16_enabled()) {
      f |= 512;  // b9=Wide Tree in S=12/S=16 for K<=7
      if (allow_wide_tree_s12) f |= 1024;  // b10=include S=12 budget=11 alongside S=16 budget=15
    }
    return f;
  }

  static inline float default_coact_lambda() {
    if (const char* e = getenv("STRATA_COACT_LAMBDA"); e && e[0]) {
      const float v = static_cast<float>(atof(e));
      if (v >= 0.0f && v <= 1.0f) return v;
    }
    return 0.04f;
  }

  void enqueue_draft_batch(
      cublasHandle_t cublas,
      int32_t B, int32_t draft_k,
      const RawMatrixDesc& tok_embd,
      const RawMatrixDesc& draft_lm_head,
      const int32_t* draft_vocab_map,
      const SlotSpecParams* d_slot_params,
      const uint32_t* d_grammar_bitmaps,
      int32_t grammar_bitmap_words,
      int32_t grammar_bitmap_cap,
      int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
      cudaStream_t stream,
      const RawMatrixDesc* rescore_lm_head = nullptr,
      int32_t tree_spec_mode = 0,
      bool adapt_s_bkt = false,
      const int32_t* d_dyn_ctx_ids_in = nullptr,
      const int32_t* d_dyn_ctx_cnt_in = nullptr,
      bool allow_multibranch = false,
      bool run_batch_suffix = false,
      int32_t max_tree_branches = 0,
      const int32_t* d_seed_prefix_toks = nullptr,
      int32_t seed_prefix_k = 0,
      const SampledTreeAltQBuf* sampled_alt_q_buf = nullptr,
      const int32_t* d_rope_pos0 = nullptr,
      bool save_hop1_to_ovl_kv = false,
      const int32_t* d_anchor_override = nullptr,
      const int32_t* d_pos0_override = nullptr,
      const int32_t* d_ovl_len_override = nullptr,
      bool allow_wide_tree_s16 = false,
      bool allow_wide_tree_s12 = true) {
    const int32_t B_df = draft_k + 1;
    const int32_t M_tot = B * B_df;
    const int32_t M_draft = B * draft_k;
    const int32_t H = cfg.hidden;
    const int32_t* eff_anchor    = (d_anchor_override != nullptr) ? d_anchor_override : d_b_anchor_tok;
    const int32_t* eff_kv_pos0   = (d_pos0_override   != nullptr) ? d_pos0_override   : d_b_pos0;
    const int32_t* eff_rope_pos0 = (d_rope_pos0       != nullptr) ? d_rope_pos0       : eff_kv_pos0;
    const bool use_ovl_kv = (d_ovl_len_override != nullptr && B == 1 && d_ovl_kc != nullptr && d_ovl_vc != nullptr);
    const bool do_save_hop1_kv = (save_hop1_to_ovl_kv && B == 1 && d_ovl_kc != nullptr && d_ovl_vc != nullptr && draft_k > 0 && draft_k < kDf2MaxBlock);

    k_df2_setup_inputs_batch<<<static_cast<unsigned>(B), 32, 0, stream>>>(
        eff_anchor, eff_rope_pos0, cfg.mask_token_id, B, B_df, d_b_df_toks, d_b_df_pos,
        d_seed_prefix_toks, seed_prefix_k);
    k_embed_lookup_batch<<<dim3(static_cast<unsigned>((H + 255) / 256), static_cast<unsigned>(M_tot)), 256, 0, stream>>>(
        tok_embd.ptr, tok_embd.qtype, H, tok_embd.row_bytes, d_b_df_toks, M_tot, d_b_h, nullptr, 0);

    dim3 g_nkv(static_cast<unsigned>(cfg.kv_heads), static_cast<unsigned>(M_tot));
#ifdef STRATA_HIP_AMD
    const bool fuse_f16_h = false;
    const bool fuse_f16_q = false;
    const bool fuse_f16_i = false;
    __half* f16_x = nullptr;
#else
    const bool en_fuse_f16 = df2_fuse_f16_h_enabled();
    const bool fuse_f16_h = (en_fuse_f16 && cuda_use_nvfp4 && d_cuda_x_h != nullptr &&
                             static_cast<size_t>(M_tot) * static_cast<size_t>(H) * sizeof(__half) <= cuda_x_h_bytes &&
                             (H & 3) == 0);
    const size_t q_w_elems = static_cast<size_t>(cfg.heads) * static_cast<size_t>(cfg.head_dim);
    const bool fuse_f16_q = (en_fuse_f16 && cuda_use_nvfp4 && d_cuda_x_h != nullptr &&
                             static_cast<size_t>(M_tot) * q_w_elems * sizeof(__half) <= cuda_x_h_bytes);
    const bool fuse_f16_i = (en_fuse_f16 && cuda_use_nvfp4 && d_cuda_x_h != nullptr &&
                             static_cast<size_t>(M_tot) * static_cast<size_t>(cfg.intermediate) * sizeof(__half) <= cuda_x_h_bytes);
    __half* f16_x = d_cuda_x_h;
#endif

    const bool do_w2_rescore = (draft_lm_head.qtype == GGML_W2 && rescore_lm_head != nullptr &&
                                rescore_lm_head->ptr != nullptr && df2_rescore_qtype_supported(rescore_lm_head->qtype));
    const bool fuse_conv_norm = df2_fuse_conv_norm_enabled() && (cfg.conv_group_size > 0) &&
                                ((cfg.conv_group_size & 3) == 0) && ((H & 3) == 0);
    const bool fast_attn_ok = df2_fast_attn_enabled() && cfg.head_dim == 128 && cfg.kv_heads > 0 &&
                              (cfg.heads % cfg.kv_heads) == 0 && (cfg.heads / cfg.kv_heads) >= 4 &&
                              (((cfg.heads / cfg.kv_heads) & 3) == 0);
    const bool fuse_qrope_kv = df2_fuse_qrope_kv_enabled() && fast_attn_ok;
#ifdef STRATA_HIP_AMD
    const bool will_use_lm_ef = false;
#else
    const bool will_use_lm_ef =
        (df2_lm_ef_enabled() && d_cuda_x_h != nullptr && !do_w2_rescore &&
         cuda_use_nvfp4 && sel_hid_w.nv != nullptr &&
         draft_lm_head.qtype == GGML_NVFP4 &&
         (draft_lm_head.cols & 63) == 0 && (draft_lm_head.row_bytes & 15) == 0 &&
         (!draft_lm_head.p6_dense_active || (draft_lm_head.cols & 255) == 0) &&
         static_cast<size_t>(M_draft) * static_cast<size_t>(draft_lm_head.cols) * sizeof(__half) <= cuda_x_h_bytes &&
         fuse_f16_h);
#endif
    bool final_norm_done = false;
    bool prev_attn_norm_done = false;
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
      const DFlash2LayerWeights& L = layers[l];

      // --- Attention sub-block (strict per-block block_stride = B_df conv isolation!) ---
      if (!prev_attn_norm_done) {
        k_df2_rmsnorm_f32<<<M_tot, 256, 0, stream>>>(
            d_b_h, L.d_attn_norm, d_b_x, H, M_tot, cfg.eps, is_neutr, tbl, d_ex, d_tl, nullptr,
            fuse_f16_h ? f16_x : nullptr);
      }
      prev_attn_norm_done = false;
      run_q8_gemm(L.attn_conv_proj, d_b_x, M_tot, d_b_dyn, stream, fuse_f16_h);
      if (fuse_conv_norm) {
        launch_df2_dyn_conv_f32_vec4<0, false>(
            d_b_x, d_b_dyn, L.d_attn_conv_base, nullptr, fuse_f16_h ? nullptr : d_b_conv, M_tot, H, cfg.conv_group_size, B_df,
            fuse_f16_h ? f16_x : nullptr, stream);
      } else {
        k_df2_dyn_conv_f32<0, false><<<M_tot, 256, 0, stream>>>(
            d_b_x, d_b_dyn, L.d_attn_conv_base, nullptr, d_b_conv, M_tot, H, cfg.conv_group_size, B_df,
            fuse_f16_h ? f16_x : nullptr);
      }

      run_tri_q8_gemm(L.wq, d_b_q, L.wk, d_b_k, L.wv, d_b_v, d_b_conv, M_tot, stream, fuse_f16_h);

      if (fuse_qrope_kv) {
        dim3 g_qk(static_cast<unsigned>(cfg.heads + cfg.kv_heads), static_cast<unsigned>(M_tot));
        strata_launch_pdl_direct(
            df2_pdl_enabled(), k_df2_qrope_kv_prep_fp16_batch, g_qk, dim3(128), 0, stream,
            d_b_q, d_b_k, d_b_v, d_b_tmp_k, d_b_tmp_v, L.d_q_norm, L.d_k_norm, d_inv_freq, eff_kv_pos0,
            B, B_df, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.rotary_dim, cfg.eps,
            is_neutr, tbl, d_ex, d_tl, d_rope_pos0);
      } else {
        k_df2_noise_kv_prep_fp16<<<g_nkv, 128, 0, stream>>>(
            d_b_k, d_b_v, d_b_tmp_k, d_b_tmp_v, L.d_k_norm, d_inv_freq, d_b_df_pos,
            M_tot, cfg.kv_heads, cfg.head_dim, cfg.rotary_dim, cfg.eps, is_neutr, tbl, d_ex, d_tl, d_rope_pos0);
      }
      if (do_save_hop1_kv) {
        k_df2_copy_tmp_to_ovl_kv<<<1u, 256, 0, stream>>>(
            d_b_tmp_k, d_b_tmp_v, d_ovl_kc, d_ovl_vc, l, draft_k, cfg.kv_heads, cfg.head_dim);
      }
      bool attn_f16_ready = false;
      enqueue_attn_layer(
          d_b_q, d_b_kc, d_b_vc, d_b_tmp_k, d_b_tmp_v, L.d_q_norm,
          d_b_slot_ids, eff_kv_pos0, l, B, B_df, d_b_x,
          d_b_att_part_o, d_b_att_part_m, d_b_att_part_l, kDf2AttnMaxBatchSplitSlots,
          is_neutr, tbl, d_ex, d_tl, stream,
          use_ovl_kv ? d_ovl_kc : nullptr,
          use_ovl_kv ? d_ovl_vc : nullptr,
          use_ovl_kv ? d_ovl_len_override : nullptr,
          fuse_f16_q ? f16_x : nullptr, &attn_f16_ready, fuse_qrope_kv, d_rope_pos0);

      run_q8_gemm(L.wo, d_b_x, M_tot, d_b_conv, stream, attn_f16_ready);
      const bool fused_mlp_norm =
          fuse_conv_norm &&
          launch_df2_dyn_conv_norm_f32<1, true, false>(
              d_b_conv, d_b_dyn, L.d_attn_conv_base, d_b_h, d_b_h, L.d_mlp_norm, d_b_x,
              M_tot, H, cfg.conv_group_size, B_df, cfg.eps, is_neutr, tbl, d_ex, d_tl,
              fuse_f16_h ? f16_x : nullptr, stream);
      if (!fused_mlp_norm) {
        k_df2_dyn_conv_f32<1, true><<<M_tot, 256, 0, stream>>>(
            d_b_conv, d_b_dyn, L.d_attn_conv_base, d_b_h, d_b_h, M_tot, H, cfg.conv_group_size, B_df);
        k_df2_rmsnorm_f32<<<M_tot, 256, 0, stream>>>(
            d_b_h, L.d_mlp_norm, d_b_x, H, M_tot, cfg.eps, is_neutr, tbl, d_ex, d_tl, nullptr,
            fuse_f16_h ? f16_x : nullptr);
      }

      // --- MLP sub-block ---
      run_q8_gemm(L.mlp_conv_proj, d_b_x, M_tot, d_b_dyn, stream, fuse_f16_h);
      if (fuse_conv_norm) {
        launch_df2_dyn_conv_f32_vec4<0, false>(
            d_b_x, d_b_dyn, L.d_mlp_conv_base, nullptr, fuse_f16_h ? nullptr : d_b_conv, M_tot, H, cfg.conv_group_size, B_df,
            fuse_f16_h ? f16_x : nullptr, stream);
      } else {
        k_df2_dyn_conv_f32<0, false><<<M_tot, 256, 0, stream>>>(
            d_b_x, d_b_dyn, L.d_mlp_conv_base, nullptr, d_b_conv, M_tot, H, cfg.conv_group_size, B_df,
            fuse_f16_h ? f16_x : nullptr);
      }

      run_fused_gate_up_swiglu_down(
          L.gate, L.up, L.down, d_b_gate, d_b_up, d_b_conv, M_tot, d_b_conv,
          fuse_f16_h, fuse_f16_i, fuse_conv_norm && fuse_f16_i,
          is_neutr, tbl, d_ex, d_tl, stream);
      if (l + 1 < cfg.n_layers) {
        prev_attn_norm_done =
            fuse_conv_norm &&
            launch_df2_dyn_conv_norm_f32<1, true, false>(
                d_b_conv, d_b_dyn, L.d_mlp_conv_base, d_b_h, d_b_h, layers[l + 1].d_attn_norm, d_b_x,
                M_tot, H, cfg.conv_group_size, B_df, cfg.eps, is_neutr, tbl, d_ex, d_tl,
                fuse_f16_h ? f16_x : nullptr, stream);
        if (!prev_attn_norm_done) {
          k_df2_dyn_conv_f32<1, true><<<M_tot, 256, 0, stream>>>(
              d_b_conv, d_b_dyn, L.d_mlp_conv_base, d_b_h, d_b_h, M_tot, H, cfg.conv_group_size, B_df);
        }
      } else {
        const int32_t* eff_dyn_ids_chk = (d_dyn_ctx_ids_in != nullptr) ? d_dyn_ctx_ids_in : d_dyn_ctx_ids;
        const int32_t* eff_dyn_cnt_chk = (d_dyn_ctx_cnt_in != nullptr) ? d_dyn_ctx_cnt_in : d_dyn_ctx_cnt;
        const bool need_f32_dyn = (!do_w2_rescore && draft_vocab_map != nullptr &&
                                   rescore_lm_head != nullptr && rescore_lm_head->ptr != nullptr &&
                                   df2_rescore_qtype_supported(rescore_lm_head->qtype) &&
                                   eff_dyn_ids_chk != nullptr && eff_dyn_cnt_chk != nullptr &&
                                   dyn_ctx_slot_cap > 0 && df2_dyn_ctx_enabled());
        final_norm_done =
            fuse_conv_norm &&
            launch_df2_dyn_conv_norm_f32<1, true, true>(
                d_b_conv, d_b_dyn, L.d_mlp_conv_base, d_b_h, nullptr, d_out_norm,
                (will_use_lm_ef && !need_f32_dyn) ? nullptr : d_b_x,
                M_tot, H, cfg.conv_group_size, B_df, cfg.eps, is_neutr, tbl, d_ex, d_tl,
                fuse_f16_h ? f16_x : nullptr, stream);
        if (!final_norm_done) {
          k_df2_dyn_conv_f32<1, true><<<M_tot, 256, 0, stream>>>(
              d_b_conv, d_b_dyn, L.d_mlp_conv_base, d_b_h, d_b_h, M_tot, H, cfg.conv_group_size, B_df);
        }
      }
    }

    // Pack & RMSNorm ONLY draft positions t=1..draft_k -> [B * draft_k, H] -> full-BW NVFP4 lm_head + selector!
    if (!final_norm_done) {
      k_df2_rmsnorm_draft_pos_batch_f32<<<static_cast<unsigned>(M_draft), 256, 0, stream>>>(
          d_b_h, d_out_norm, d_b_x, H, B, draft_k, cfg.eps, is_neutr, tbl, d_ex, d_tl,
          fuse_f16_h ? f16_x : nullptr);
    }
    // [LANE-C] 2C: ALWAYS pin all 6 critical control tokens (incl. <think>, </think>, <tool_call>, </tool_call>, EOS)
    // for BOTH identity and custom frequency-sorted vmap!
    const int32_t pin_v = do_w2_rescore ? rescore_lm_head->rows : 0;
    const int32_t stage2_k = do_w2_rescore
        ? std::max<int32_t>(cfg.selector_top_k, cfg.rescore_top_k)
        : std::max<int32_t>(cfg.selector_top_k, cfg.q_stage2_k);
    bool lm_quant_ready = false;
    bool lm_s1_fused = false;
    bool lm_s2_fused = false;
    bool lm_sel_fused = false;
    int32_t lm_fuse_n_blks = 256;
    const float* lm_pv = d_b_part_vals;
    const int32_t* lm_pi = d_b_part_ids;
    const float* lm_pmv = nullptr;
    const int32_t* lm_pmi = nullptr;
    const bool can_s2_b = (!do_w2_rescore && draft_vocab_map == nullptr && pin_v == 0);
    run_lm_head(cublas, draft_lm_head, d_b_x, M_draft, d_b_logits, stream, &lm_quant_ready, fuse_f16_h,
                do_w2_rescore ? nullptr : d_b_part_vals,
                do_w2_rescore ? nullptr : d_b_part_ids,
                stage2_k, cfg.vocab,
                &lm_s1_fused, &lm_fuse_n_blks, &lm_pv, &lm_pi,
                can_s2_b ? d_b_lm_s2_cnt : nullptr,
                can_s2_b ? d_b_top_vals  : nullptr,
                can_s2_b ? d_b_top_ids   : nullptr,
                can_s2_b ? &sel_hid_w    : nullptr,
                can_s2_b ? d_b_sel_hid   : nullptr,
                &lm_s2_fused, &lm_sel_fused,
                &lm_pmv, &lm_pmi);
    if (!lm_sel_fused) {
      run_q8_gemm(sel_hid_w, d_b_x, M_draft, d_b_sel_hid, stream, lm_quant_ready);
    }

    if (!lm_s1_fused) {
      dim3 g_tk1(256u, static_cast<unsigned>(M_draft));
      if (draft_lm_head.rows <= 262144) {
        k_df2_topk16_stage1<4><<<g_tk1, 256, 0, stream>>>(
            d_b_logits, M_draft, draft_lm_head.rows, kDf2Stage1TopK, d_b_part_vals, d_b_part_ids);
      } else {
        k_df2_topk16_stage1<8><<<g_tk1, 256, 0, stream>>>(
            d_b_logits, M_draft, draft_lm_head.rows, kDf2Stage1TopK, d_b_part_vals, d_b_part_ids);
      }
      lm_fuse_n_blks = 256;
      lm_pv = d_b_part_vals;
      lm_pi = d_b_part_ids;
      lm_pmv = nullptr;
      lm_pmi = nullptr;
    }
    if (!lm_s2_fused) {
      launch_df2_topk16_stage2(
          lm_pv, lm_pi, draft_vocab_map, M_draft, lm_fuse_n_blks, kDf2Stage1TopK, stage2_k,
          d_b_top_vals, d_b_top_ids, pin_v, stream, lm_pmv, lm_pmi);
    }
    if (do_w2_rescore) {
      if (rescore_lm_head->qtype == GGML_NVFP4) {
        k_mtp_top16_rescore_nvfp4<<<dim3(static_cast<unsigned>(stage2_k), static_cast<unsigned>(M_draft)), 128, 0, stream>>>(
            rescore_lm_head->ptr, rescore_lm_head->row_bytes,
            d_b_top_ids, d_b_x, d_b_top_vals, M_draft, rescore_lm_head->rows, H, stage2_k,
            rescore_lm_head->p6_dense_active, rescore_lm_head->p6_dense_base_off, rescore_lm_head->uniform_s2);
      } else {
        k_df2_rescore_topk_generic<<<static_cast<unsigned>(M_draft), 256, 0, stream>>>(
            rescore_lm_head->ptr, rescore_lm_head->qtype, rescore_lm_head->row_bytes,
            d_b_top_ids, d_b_x, d_b_top_vals, M_draft, rescore_lm_head->rows, H, stage2_k,
            rescore_lm_head->p6_dense_active, rescore_lm_head->p6_dense_base_off, rescore_lm_head->uniform_s2);
      }
      // [W6-A] Score <= 1,024 per-slot dynamic conversation rows directly against exact lm_head & merge into Top-stage2_k!
      const int32_t* eff_dyn_ids = (d_dyn_ctx_ids_in != nullptr) ? d_dyn_ctx_ids_in : d_dyn_ctx_ids;
      const int32_t* eff_dyn_cnt = (d_dyn_ctx_cnt_in != nullptr) ? d_dyn_ctx_cnt_in : d_dyn_ctx_cnt;
      if (eff_dyn_ids != nullptr && eff_dyn_cnt != nullptr && dyn_ctx_slot_cap > 0 && df2_dyn_ctx_enabled()) {
        k_df2_score_dyn_ctx_rows<<<static_cast<unsigned>(M_draft), 256, 0, stream>>>(
            rescore_lm_head->ptr, rescore_lm_head->qtype, rescore_lm_head->row_bytes,
            rescore_lm_head->rows, H,
            rescore_lm_head->p6_dense_active, rescore_lm_head->p6_dense_base_off, rescore_lm_head->uniform_s2,
            d_b_x, d_b_slot_ids, 0, dyn_ctx_slot_cap,
            eff_dyn_ids, eff_dyn_cnt,
            draft_k, M_draft, stage2_k, d_b_top_vals, d_b_top_ids);
      }
      k_df2_prune_rescored_topk<<<static_cast<unsigned>(M_draft), 64, 0, stream>>>(
          d_b_top_vals, d_b_top_ids, M_draft, stage2_k, cfg.selector_top_k);
    } else if (draft_vocab_map != nullptr && rescore_lm_head != nullptr && rescore_lm_head->ptr != nullptr &&
               df2_rescore_qtype_supported(rescore_lm_head->qtype)) {
      const int32_t* eff_dyn_ids = (d_dyn_ctx_ids_in != nullptr) ? d_dyn_ctx_ids_in : d_dyn_ctx_ids;
      const int32_t* eff_dyn_cnt = (d_dyn_ctx_cnt_in != nullptr) ? d_dyn_ctx_cnt_in : d_dyn_ctx_cnt;
      if (eff_dyn_ids != nullptr && eff_dyn_cnt != nullptr && dyn_ctx_slot_cap > 0 && df2_dyn_ctx_enabled()) {
        k_df2_score_dyn_ctx_rows<<<static_cast<unsigned>(M_draft), 256, 0, stream>>>(
            rescore_lm_head->ptr, rescore_lm_head->qtype, rescore_lm_head->row_bytes,
            rescore_lm_head->rows, H,
            rescore_lm_head->p6_dense_active, rescore_lm_head->p6_dense_base_off, rescore_lm_head->uniform_s2,
            d_b_x, d_b_slot_ids, 0, dyn_ctx_slot_cap,
            eff_dyn_ids, eff_dyn_cnt,
            draft_k, M_draft, stage2_k, d_b_top_vals, d_b_top_ids);
      }
    }
    const int32_t batch_skip_dedup = (!do_w2_rescore && draft_vocab_map == nullptr) ? 64 : 0;
    const int32_t seq_flags = default_sequoia_flags(adapt_s_bkt, allow_multibranch, draft_k,
                                                    allow_wide_tree_s16, allow_wide_tree_s12) | batch_skip_dedup;
    const float coact_lam = default_coact_lambda();
    const int32_t req_max_br = (max_tree_branches > 0) ? max_tree_branches : df2_tree_max_branches();
    const int32_t eff_max_br = allow_multibranch ? std::max<int32_t>(2, std::min<int32_t>(kDf2MaxTreeBranches, req_max_br)) : 2;
    const bool batch_use_wcand = df2_par_wcand_enabled() && df2_fast_walk_enabled() && d_b_wcand != nullptr;
    if (batch_use_wcand) {
      const int32_t k_prep = std::min<int32_t>(kDf2MaxTopK, stage2_k);
      dim3 g_wc(static_cast<unsigned>((k_prep + 3) >> 2), static_cast<unsigned>(M_draft));
      strata_launch_pdl_direct(
          df2_pdl_enabled(), k_df2_wcand_prep_bf16, g_wc, dim3(128), 0, stream,
          d_succ_cb, d_b_sel_hid, d_b_top_ids, d_slot_params,
          cfg.vocab, draft_k, M_draft, cfg.selector_top_k, stage2_k,
          d_b_wcand, kDf2MaxTopK);
    }
    if (df2_fast_walk_enabled()) {
      strata_launch_pdl_direct(
          df2_pdl_enabled(), k_df2_selector_walk_batch_bf16_fast, dim3(static_cast<unsigned>(B)), dim3(256), 0, stream,
          d_pred_cb, d_succ_cb, d_b_sel_hid, d_b_top_vals, d_b_top_ids,
          eff_anchor, d_b_p_min, d_slot_params,
          d_grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap, cfg.vocab,
          B, draft_k, cfg.selector_top_k, stage2_k,
          d_b_drafts_out, d_b_n_valid, d_b_draft_q, d_b_q_ids, d_b_q_probs,
          is_neutr, tbl, d_ex, d_tl,
          tree_spec_mode, d_b_alt_drafts, d_b_alt_k,
          d_b_alt_draft_q, d_b_alt_q_ids, d_b_alt_q_probs,
          d_b_z_ratio_ema, d_b_ema_acc, d_l0_router_sig, seq_flags, coact_lam,
          (allow_multibranch && eff_max_br >= 3) ? d_b_alt1_drafts : nullptr,
          (allow_multibranch && eff_max_br >= 3) ? d_b_alt1_k : nullptr,
          (allow_multibranch && eff_max_br >= 4) ? d_b_alt2_drafts : nullptr,
          (allow_multibranch && eff_max_br >= 4) ? d_b_alt2_k : nullptr,
          eff_max_br, d_seed_prefix_toks, seed_prefix_k,
          (sampled_alt_q_buf != nullptr) ? *sampled_alt_q_buf : SampledTreeAltQBuf{},
          batch_use_wcand ? d_b_wcand : nullptr, batch_use_wcand ? kDf2MaxTopK : 0);
    } else {
      k_df2_selector_walk_batch_bf16<<<static_cast<unsigned>(B), 256, 0, stream>>>(
          d_pred_cb, d_succ_cb, d_b_sel_hid, d_b_top_vals, d_b_top_ids,
          eff_anchor, d_b_p_min, d_slot_params,
          d_grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap, cfg.vocab,
          B, draft_k, cfg.selector_top_k, stage2_k,
          d_b_drafts_out, d_b_n_valid, d_b_draft_q, d_b_q_ids, d_b_q_probs,
          is_neutr, tbl, d_ex, d_tl,
          tree_spec_mode, d_b_alt_drafts, d_b_alt_k,
          d_b_alt_draft_q, d_b_alt_q_ids, d_b_alt_q_probs,
          d_b_z_ratio_ema, d_b_ema_acc, d_l0_router_sig, seq_flags, coact_lam,
          (allow_multibranch && eff_max_br >= 3) ? d_b_alt1_drafts : nullptr,
          (allow_multibranch && eff_max_br >= 3) ? d_b_alt1_k : nullptr,
          (allow_multibranch && eff_max_br >= 4) ? d_b_alt2_drafts : nullptr,
          (allow_multibranch && eff_max_br >= 4) ? d_b_alt2_k : nullptr,
          eff_max_br, d_seed_prefix_toks, seed_prefix_k,
          (sampled_alt_q_buf != nullptr) ? *sampled_alt_q_buf : SampledTreeAltQBuf{});
    }
    if (run_batch_suffix && B >= 2 && df2_batch_gpu_suffix_enabled() &&
        d_sdl_hist_toks != nullptr && d_sdl_hist_len != nullptr && sdl_hist_slot_cap > 0) {
      k_df2_batch_gpu_suffix_extend<<<static_cast<unsigned>(B), 256, 0, stream>>>(
          d_b_slot_ids, d_b_anchor_tok, d_b_pos0, d_slot_params, B, draft_k,
          d_b_drafts_out, d_b_n_valid, d_sdl_hist_toks, d_sdl_hist_len, sdl_hist_slot_cap);
    }
  }

  // Batched + Sampled + Masked + Dynamic-Depth DFlash2 Draft Round (B = 1..8, draft_k = 1..7)
  // 0 CUDA-Graph recaptures across dynamic slot_ids, anchor_toks, pos0, p_min, and SlotSpecParams!
  void run_draft_round_batch(
      cublasHandle_t cublas,
      int32_t B,
      const int32_t* h_slot_ids,
      const int32_t* h_anchor_toks,
      const int32_t* h_pos0,
      int32_t draft_k,
      const float* h_p_min,
      const RawMatrixDesc& tok_embd,
      const RawMatrixDesc& draft_lm_head,
      const int32_t* draft_vocab_map,
      const SlotSpecParams* d_slot_params,
      const uint32_t* d_grammar_bitmaps,
      int32_t grammar_bitmap_words,
      int32_t grammar_bitmap_cap,
      bool use_cuda_graph,
      int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
      cudaStream_t stream,
      bool copy_q_dist,
      int32_t* out_drafts,       // [B * kDf2MaxBlock]
      int32_t* out_n_valid,      // [B]
      float*   out_draft_q,      // [B * kDf2MaxBlock] or nullptr
      int32_t* out_q_ids,        // [B * kDf2MaxBlock * 16] or nullptr
      float*   out_q_probs,      // [B * kDf2MaxBlock * 16] or nullptr
      void (*on_gpu_launched)(void*) = nullptr,
      void* on_gpu_launched_ctx = nullptr,
      const RawMatrixDesc* rescore_lm_head = nullptr,
      int32_t tree_spec_mode = 0,
      int32_t* out_alt_drafts = nullptr,
      int32_t* out_alt_k = nullptr,
      const int32_t* d_dyn_ctx_ids_in = nullptr,
      const int32_t* d_dyn_ctx_cnt_in = nullptr) {
    if (!loaded || B <= 0 || B > kDf2MaxBatchB || draft_k < 1 || draft_k >= kDf2MaxBlock ||
        B * draft_k > kDf2MaxDraftM || B * (draft_k + 1) > kDf2MaxBatchM || !d_b_kc) return;
    for (int32_t b = 0; b < B; ++b) {
      h_b_slot_ids_p[b]   = h_slot_ids[b];
      h_b_anchor_tok_p[b] = h_anchor_toks[b];
      h_b_pos0_p[b]       = h_pos0[b];
      h_b_p_min_p[b]      = (h_p_min != nullptr) ? h_p_min[b] : 0.0f;
    }
    auto df2_chk = [](cudaError_t err, int line, const char* expr) {
      if (err != cudaSuccess) {
        fprintf(stderr, "[DFLASH2] CUDA error %s:%d (%s): %s\n",
                __FILE__, line, expr, cudaGetErrorString(err));
      }
    };
    df2_chk(cudaMemcpyAsync(d_b_slot_ids,   h_b_slot_ids_p,   static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), __LINE__, "h2d slot_ids");
    df2_chk(cudaMemcpyAsync(d_b_anchor_tok, h_b_anchor_tok_p, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), __LINE__, "h2d anchor_tok");
    df2_chk(cudaMemcpyAsync(d_b_pos0,       h_b_pos0_p,       static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), __LINE__, "h2d pos0");
    df2_chk(cudaMemcpyAsync(d_b_p_min,      h_b_p_min_p,      static_cast<size_t>(B) * sizeof(float),   cudaMemcpyHostToDevice, stream), __LINE__, "h2d p_min");

    const int32_t* eff_dyn_ids = (d_dyn_ctx_ids_in != nullptr) ? d_dyn_ctx_ids_in : d_dyn_ctx_ids;
    const bool do_batch_sfx = (B >= 2 && df2_batch_gpu_suffix_enabled() &&
                               d_sdl_hist_toks != nullptr && d_sdl_hist_len != nullptr && sdl_hist_slot_cap > 0);
    const int32_t* eff_hist_ptr = do_batch_sfx ? d_sdl_hist_toks : nullptr;
    if (use_cuda_graph) {
      const bool need_cap =
          (!exec_draft_batch[B][draft_k]) ||
          (graph_draft_batch_lm_ptr[B][draft_k] != draft_lm_head.ptr) ||
          (graph_draft_batch_params_ptr[B][draft_k] != d_slot_params) ||
          (graph_draft_batch_bmp_ptr[B][draft_k] != d_grammar_bitmaps) ||
          (graph_draft_batch_bmp_cap[B][draft_k] != grammar_bitmap_cap) ||
          (graph_draft_batch_tree[B][draft_k] != tree_spec_mode) ||
          (graph_draft_batch_l0sig_ptr[B][draft_k] != d_l0_router_sig) ||
          (graph_draft_batch_dyn_ptr[B][draft_k] != eff_dyn_ids) ||
          (graph_draft_batch_hist_ptr[B][draft_k] != eff_hist_ptr);
      if (need_cap) {
        if (exec_draft_batch[B][draft_k]) { cudaGraphExecDestroy(exec_draft_batch[B][draft_k]); exec_draft_batch[B][draft_k] = nullptr; }
        if (graph_draft_batch[B][draft_k]) { cudaGraphDestroy(graph_draft_batch[B][draft_k]); graph_draft_batch[B][draft_k] = nullptr; }
        cudaError_t ce = cudaStreamSynchronize(stream);
        if (ce == cudaSuccess) {
          ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
          if (ce == cudaSuccess) {
            enqueue_draft_batch(cublas, B, draft_k, tok_embd, draft_lm_head, draft_vocab_map,
                                d_slot_params, d_grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap,
                                is_neutr, tbl, d_ex, d_tl, stream, rescore_lm_head, tree_spec_mode,
                                false, d_dyn_ctx_ids_in, d_dyn_ctx_cnt_in, false, do_batch_sfx);
            ce = cudaStreamEndCapture(stream, &graph_draft_batch[B][draft_k]);
          }
        }
        if (ce == cudaSuccess && graph_draft_batch[B][draft_k] != nullptr) {
          ce = cudaGraphInstantiate(&exec_draft_batch[B][draft_k], graph_draft_batch[B][draft_k], nullptr, nullptr, 0);
        }
        if (ce == cudaSuccess && exec_draft_batch[B][draft_k] != nullptr) {
          graph_draft_batch_lm_ptr[B][draft_k]     = draft_lm_head.ptr;
          graph_draft_batch_params_ptr[B][draft_k] = d_slot_params;
          graph_draft_batch_bmp_ptr[B][draft_k]    = d_grammar_bitmaps;
          graph_draft_batch_bmp_cap[B][draft_k]    = grammar_bitmap_cap;
          graph_draft_batch_tree[B][draft_k]       = tree_spec_mode;
          graph_draft_batch_l0sig_ptr[B][draft_k]  = d_l0_router_sig;
          graph_draft_batch_dyn_ptr[B][draft_k]    = eff_dyn_ids;
          graph_draft_batch_hist_ptr[B][draft_k]   = eff_hist_ptr;
        } else {
          fprintf(stderr, "[DFLASH2] WARNING: batch draft graph capture/instantiate failed (B=%d, K=%d): %s (falling back to eager)\n",
                  B, draft_k, cudaGetErrorString(ce));
          if (exec_draft_batch[B][draft_k]) { cudaGraphExecDestroy(exec_draft_batch[B][draft_k]); exec_draft_batch[B][draft_k] = nullptr; }
          if (graph_draft_batch[B][draft_k]) { cudaGraphDestroy(graph_draft_batch[B][draft_k]); graph_draft_batch[B][draft_k] = nullptr; }
          (void)cudaGetLastError();
        }
      }
      bool launched = false;
      if (exec_draft_batch[B][draft_k] != nullptr) {
        const cudaError_t le = cudaGraphLaunch(exec_draft_batch[B][draft_k], stream);
        if (le == cudaSuccess) {
          launched = true;
        } else {
          fprintf(stderr, "[DFLASH2] WARNING: batch draft graph launch failed (B=%d, K=%d): %s (falling back to eager)\n",
                  B, draft_k, cudaGetErrorString(le));
          cudaGraphExecDestroy(exec_draft_batch[B][draft_k]); exec_draft_batch[B][draft_k] = nullptr;
          if (graph_draft_batch[B][draft_k]) { cudaGraphDestroy(graph_draft_batch[B][draft_k]); graph_draft_batch[B][draft_k] = nullptr; }
          (void)cudaGetLastError();
        }
      }
      if (!launched) {
        enqueue_draft_batch(cublas, B, draft_k, tok_embd, draft_lm_head, draft_vocab_map,
                            d_slot_params, d_grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap,
                            is_neutr, tbl, d_ex, d_tl, stream, rescore_lm_head, tree_spec_mode,
                            false, d_dyn_ctx_ids_in, d_dyn_ctx_cnt_in, false, do_batch_sfx);
      }
    } else {
      enqueue_draft_batch(cublas, B, draft_k, tok_embd, draft_lm_head, draft_vocab_map,
                          d_slot_params, d_grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap,
                          is_neutr, tbl, d_ex, d_tl, stream, rescore_lm_head, tree_spec_mode,
                          false, d_dyn_ctx_ids_in, d_dyn_ctx_cnt_in, false, do_batch_sfx);
    }

    const size_t n_slots = static_cast<size_t>(B) * kDf2MaxBlock;
    df2_chk(cudaMemcpyAsync(h_b_drafts_p,  d_b_drafts_out, n_slots * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), __LINE__, "d2h drafts");
    df2_chk(cudaMemcpyAsync(h_b_n_valid_p, d_b_n_valid,    static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), __LINE__, "d2h n_valid");
    if (tree_spec_mode > 0 && d_b_alt_drafts && d_b_alt_k) {
      df2_chk(cudaMemcpyAsync(h_b_alt_drafts_p, d_b_alt_drafts, static_cast<size_t>(B) * 4 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), __LINE__, "d2h alt_drafts");
      df2_chk(cudaMemcpyAsync(h_b_alt_k_p,      d_b_alt_k,      static_cast<size_t>(B) * sizeof(int32_t),     cudaMemcpyDeviceToHost, stream), __LINE__, "d2h alt_k");
    }
    if (copy_q_dist) {
      df2_chk(cudaMemcpyAsync(h_b_draft_q_p, d_b_draft_q, n_slots * sizeof(float), cudaMemcpyDeviceToHost, stream), __LINE__, "d2h draft_q");
      df2_chk(cudaMemcpyAsync(h_b_q_ids_p,   d_b_q_ids,   n_slots * kDf2MaxTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), __LINE__, "d2h q_ids");
      df2_chk(cudaMemcpyAsync(h_b_q_probs_p, d_b_q_probs, n_slots * kDf2MaxTopK * sizeof(float),   cudaMemcpyDeviceToHost, stream), __LINE__, "d2h q_probs");
    }
    if (on_gpu_launched) on_gpu_launched(on_gpu_launched_ctx);
    const cudaError_t sync_err = cudaStreamSynchronize(stream);
    if (sync_err != cudaSuccess) {
      fprintf(stderr, "[DFLASH2] CUDA error %s:%d (run_draft_round_batch sync B=%d K=%d tree=%d graph=%d): %s\n",
              __FILE__, __LINE__, B, draft_k, tree_spec_mode, use_cuda_graph ? 1 : 0,
              cudaGetErrorString(sync_err));
      exit(1);
    }

    if (out_drafts)  memcpy(out_drafts,  h_b_drafts_p,  n_slots * sizeof(int32_t));
    if (out_n_valid) memcpy(out_n_valid, h_b_n_valid_p, static_cast<size_t>(B) * sizeof(int32_t));
    if (tree_spec_mode > 0 && d_b_alt_drafts && d_b_alt_k) {
      if (out_alt_drafts) memcpy(out_alt_drafts, h_b_alt_drafts_p, static_cast<size_t>(B) * 4 * sizeof(int32_t));
      if (out_alt_k)      memcpy(out_alt_k,      h_b_alt_k_p,      static_cast<size_t>(B) * sizeof(int32_t));
    } else if (out_alt_k) {
      memset(out_alt_k, 0, static_cast<size_t>(B) * sizeof(int32_t));
    }
    if (copy_q_dist) {
      if (out_draft_q) memcpy(out_draft_q, h_b_draft_q_p, n_slots * sizeof(float));
      if (out_q_ids)   memcpy(out_q_ids,   h_b_q_ids_p,   n_slots * kDf2MaxTopK * sizeof(int32_t));
      if (out_q_probs) memcpy(out_q_probs, h_b_q_probs_p, n_slots * kDf2MaxTopK * sizeof(float));
    }
  }

  // KV Migration: Single-seq <-> Batch slot (70 us D2D for 20 MiB FP16 ring buffer!)
  void copy_single_to_slot(int32_t slot_id, cudaStream_t stream) {
    if (!loaded || slot_id < 0 || slot_id >= batch_cap || !d_kc || !d_b_kc) return;
    const size_t kv_tot = static_cast<size_t>(cfg.n_layers) * cfg.kv_heads * cfg.sliding_window * cfg.head_dim;
    const size_t bytes  = kv_tot * sizeof(__half);
    cudaMemcpyAsync(d_b_kc + static_cast<size_t>(slot_id) * kv_tot, d_kc, bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(d_b_vc + static_cast<size_t>(slot_id) * kv_tot, d_vc, bytes, cudaMemcpyDeviceToDevice, stream);
    if (static_cast<size_t>(slot_id) < slot_kv_len.size()) {
      slot_kv_len[static_cast<size_t>(slot_id)] = kv_len;
    }
  }

  void copy_slot_to_single(int32_t slot_id, cudaStream_t stream) {
    if (!loaded || slot_id < 0 || slot_id >= batch_cap || !d_kc || !d_b_kc) return;
    const size_t kv_tot = static_cast<size_t>(cfg.n_layers) * cfg.kv_heads * cfg.sliding_window * cfg.head_dim;
    const size_t bytes  = kv_tot * sizeof(__half);
    cudaMemcpyAsync(d_kc, d_b_kc + static_cast<size_t>(slot_id) * kv_tot, bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(d_vc, d_b_vc + static_cast<size_t>(slot_id) * kv_tot, bytes, cudaMemcpyDeviceToDevice, stream);
    kv_len = (static_cast<size_t>(slot_id) < slot_kv_len.size()) ? std::max<int32_t>(0, slot_kv_len[static_cast<size_t>(slot_id)]) : 0;
  }

  // Compact PrefixSnapshot helpers: copy ONLY min(kv_len, sliding_window) rows per (layer, kv_head)!
  size_t snapshot_kv_elems(int32_t klen) const {
    if (!loaded || klen <= 0) return 0;
    const int32_t rows = std::min<int32_t>(klen, cfg.sliding_window);
    return static_cast<size_t>(cfg.n_layers) * cfg.kv_heads * static_cast<size_t>(rows) * cfg.head_dim;
  }

  void snapshot_kv_buf_d2h(
      const __half* d_src_kc, const __half* d_src_vc, int32_t src_kv_len,
      uint16_t* h_dst_kc, uint16_t* h_dst_vc, int32_t& out_kv_len, int32_t& out_rows,
      cudaStream_t stream) const {
    out_kv_len = 0;
    out_rows = 0;
    if (!loaded || !d_src_kc || !d_src_vc || !h_dst_kc || !h_dst_vc || src_kv_len <= 0) return;
    const int32_t rows = std::min<int32_t>(src_kv_len, cfg.sliding_window);
    const size_t width_b  = static_cast<size_t>(rows) * cfg.head_dim * sizeof(__half);
    const size_t spitch_b = static_cast<size_t>(cfg.sliding_window) * cfg.head_dim * sizeof(__half);
    const size_t height   = static_cast<size_t>(cfg.n_layers) * cfg.kv_heads;
    cudaMemcpy2DAsync(h_dst_kc, width_b, d_src_kc, spitch_b, width_b, height, cudaMemcpyDeviceToHost, stream);
    cudaMemcpy2DAsync(h_dst_vc, width_b, d_src_vc, spitch_b, width_b, height, cudaMemcpyDeviceToHost, stream);
    out_kv_len = src_kv_len;
    out_rows = rows;
  }

  void restore_kv_buf_h2d(
      __half* d_dst_kc, __half* d_dst_vc,
      const uint16_t* h_src_kc, const uint16_t* h_src_vc, int32_t snap_rows,
      cudaStream_t stream) const {
    if (!loaded || !d_dst_kc || !d_dst_vc || !h_src_kc || !h_src_vc || snap_rows <= 0) return;
    const int32_t rows = std::min<int32_t>(snap_rows, cfg.sliding_window);
    const size_t width_b  = static_cast<size_t>(rows) * cfg.head_dim * sizeof(__half);
    const size_t dpitch_b = static_cast<size_t>(cfg.sliding_window) * cfg.head_dim * sizeof(__half);
    const size_t height   = static_cast<size_t>(cfg.n_layers) * cfg.kv_heads;
    cudaMemcpy2DAsync(d_dst_kc, dpitch_b, h_src_kc, width_b, width_b, height, cudaMemcpyHostToDevice, stream);
    cudaMemcpy2DAsync(d_dst_vc, dpitch_b, h_src_vc, width_b, width_b, height, cudaMemcpyHostToDevice, stream);
  }

  void snapshot_single_kv_d2h(uint16_t* h_dst_kc, uint16_t* h_dst_vc, int32_t& out_kv_len, int32_t& out_rows, cudaStream_t stream) const {
    snapshot_kv_buf_d2h(d_kc, d_vc, kv_len, h_dst_kc, h_dst_vc, out_kv_len, out_rows, stream);
  }

  void restore_single_kv_h2d(const uint16_t* h_src_kc, const uint16_t* h_src_vc, int32_t snap_kv_len, int32_t snap_rows, cudaStream_t stream) {
    restore_kv_buf_h2d(d_kc, d_vc, h_src_kc, h_src_vc, snap_rows, stream);
    kv_len = snap_kv_len;
  }

  void snapshot_slot_kv_d2h(int32_t slot_id, uint16_t* h_dst_kc, uint16_t* h_dst_vc, int32_t& out_kv_len, int32_t& out_rows, cudaStream_t stream) const {
    if (slot_id < 0 || slot_id >= batch_cap || !d_b_kc || !d_b_vc) { out_kv_len = 0; out_rows = 0; return; }
    const int32_t sl_len = (static_cast<size_t>(slot_id) < slot_kv_len.size()) ? slot_kv_len[static_cast<size_t>(slot_id)] : 0;
    const size_t kv_tot = static_cast<size_t>(cfg.n_layers) * cfg.kv_heads * cfg.sliding_window * cfg.head_dim;
    snapshot_kv_buf_d2h(d_b_kc + static_cast<size_t>(slot_id) * kv_tot,
                        d_b_vc + static_cast<size_t>(slot_id) * kv_tot,
                        sl_len, h_dst_kc, h_dst_vc, out_kv_len, out_rows, stream);
  }

  void restore_slot_kv_h2d(int32_t slot_id, const uint16_t* h_src_kc, const uint16_t* h_src_vc, int32_t snap_kv_len, int32_t snap_rows, cudaStream_t stream) {
    if (slot_id < 0 || slot_id >= batch_cap || !d_b_kc || !d_b_vc) return;
    const size_t kv_tot = static_cast<size_t>(cfg.n_layers) * cfg.kv_heads * cfg.sliding_window * cfg.head_dim;
    restore_kv_buf_h2d(d_b_kc + static_cast<size_t>(slot_id) * kv_tot,
                       d_b_vc + static_cast<size_t>(slot_id) * kv_tot,
                       h_src_kc, h_src_vc, snap_rows, stream);
    if (static_cast<size_t>(slot_id) < slot_kv_len.size()) {
      slot_kv_len[static_cast<size_t>(slot_id)] = snap_kv_len;
    }
  }

  bool load_from_dir(
      const char* dir_path,
      int32_t target_hidden, int32_t target_vocab, int32_t target_n_layers,
      const RawMatrixDesc& target_lm_head,
      const RawMatrixDesc& existing_lm_nvfp4,
      cudaStream_t stream) {
    cleanup();
    if (!dir_path || !dir_path[0]) return false;

    const std::string dir(dir_path);
    const std::string cfg_path = dir + "/config.json";
    const std::string st_path  = dir + "/model.safetensors";

    FILE* fc_fp = fopen(cfg_path.c_str(), "rb");
    if (!fc_fp) { fprintf(stderr, "[DFLASH2] failed to open %s\n", cfg_path.c_str()); return false; }
    fseek(fc_fp, 0, SEEK_END);
    const long cfg_len = ftell(fc_fp);
    fseek(fc_fp, 0, SEEK_SET);
    std::string cfg_str(static_cast<size_t>(cfg_len), '\0');
    if (fread(&cfg_str[0], 1, cfg_str.size(), fc_fp) != cfg_str.size()) { fclose(fc_fp); return false; }
    fclose(fc_fp);

    cfg = DFlash2Config{};
    size_t dc_b = 0u, dc_e = 0u;
    const bool has_dc = ::strata::safetensors_json::extract_json_object(
        cfg_str, 0u, cfg_str.size(), "dflash_config", dc_b, dc_e);
    size_t rp_b = 0u, rp_e = 0u;
    const bool has_rp = ::strata::safetensors_json::extract_json_object(
        cfg_str, 0u, cfg_str.size(), "rope_parameters", rp_b, rp_e);
    auto read_dc_int = [&](const char* key, int32_t& dst) {
      if (has_dc && df2_parse::read_int(cfg_str, key, dst, dc_b, dc_e)) return true;
      return df2_parse::read_int(cfg_str, key, dst);
    };
    auto read_dc_int_array = [&](const char* key, std::vector<int32_t>& dst) {
      if (has_dc && df2_parse::read_int_array(cfg_str, key, dst, dc_b, dc_e)) return true;
      return df2_parse::read_int_array(cfg_str, key, dst);
    };
    df2_parse::read_int(cfg_str, "num_hidden_layers", cfg.n_layers);
    df2_parse::read_int(cfg_str, "hidden_size", cfg.hidden);
    df2_parse::read_int(cfg_str, "intermediate_size", cfg.intermediate);
    df2_parse::read_int(cfg_str, "num_attention_heads", cfg.heads);
    df2_parse::read_int(cfg_str, "num_key_value_heads", cfg.kv_heads);
    df2_parse::read_int(cfg_str, "head_dim", cfg.head_dim);
    df2_parse::read_int(cfg_str, "sliding_window", cfg.sliding_window);
    read_dc_int("block_size", cfg.block_size);
    read_dc_int("mask_token_id", cfg.mask_token_id);
    read_dc_int("conv_kernel_size", cfg.conv_kernel);
    read_dc_int("conv_group_size", cfg.conv_group_size);
    read_dc_int("selector_rank", cfg.selector_rank);
    read_dc_int("selector_top_k", cfg.selector_top_k);
    df2_parse::read_int(cfg_str, "vocab_size", cfg.vocab);
    df2_parse::read_float(cfg_str, "rms_norm_eps", cfg.eps);
    if (!df2_parse::read_float(cfg_str, "rope_theta", cfg.rope_theta) && has_rp) {
      df2_parse::read_float(cfg_str, "rope_theta", cfg.rope_theta, rp_b, rp_e);
    }
    cfg.rotary_dim = cfg.head_dim;

    std::vector<int32_t> tap_ids;
    read_dc_int_array("target_layer_ids", tap_ids);
    cfg.n_extract = static_cast<int32_t>(tap_ids.size());

    if (cfg.n_layers <= 0 || cfg.n_layers > kDf2MaxLayers ||
        cfg.n_extract <= 0 || cfg.n_extract > kDf2MaxExtract ||
        cfg.hidden != target_hidden || cfg.vocab != target_vocab ||
        (cfg.hidden % 512) != 0 || (cfg.intermediate % 512) != 0 ||
        cfg.head_dim != 128 || cfg.selector_rank != 256 || cfg.selector_top_k > kDf2MaxTopK ||
        cfg.block_size < 2 || cfg.block_size > kDf2MaxBlock) {
      fprintf(stderr, "[DFLASH2] incompatible config: layers=%d extract=%d H=%d(tgt=%d) V=%d(tgt=%d) hd=%d blk=%d\n",
              cfg.n_layers, cfg.n_extract, cfg.hidden, target_hidden, cfg.vocab, target_vocab, cfg.head_dim, cfg.block_size);
      return false;
    }
    // Wave 2A: keep DFlash2 selector in-distribution at config.json selector_top_k (16),
    // while widening W2 96K shortlist -> exact NVFP4 rescore to 64 (58 W2 + 6 pinned control tokens)
    // and pruning to the exact NVFP4 Top-16 before the selector walk (0 W2 top-12 misses, ~2 us rescore!).
    if (const char* ev = getenv("STRATA_DF2_TOPK"); ev && ev[0]) {
      cfg.q_stage2_k = std::max<int32_t>(cfg.selector_top_k, std::min<int32_t>(kDf2MaxTopK, atoi(ev)));
    } else {
      cfg.q_stage2_k = cfg.selector_top_k;  // V15.1: default 16 (509.88 vs 500.05; override STRATA_DF2_TOPK=64)
    }
    if (cfg.q_stage2_k < 16) cfg.q_stage2_k = 16;
    cfg.rescore_top_k = kDf2MaxTopK;
    if (const char* ev = getenv("STRATA_DF2_RESCORE_K"); ev && ev[0]) {
      cfg.rescore_top_k = std::max<int32_t>(cfg.selector_top_k, std::min<int32_t>(kDf2MaxTopK, atoi(ev)));
    }
    {
      size_t vp = 0;
      if (df2_parse::find_key_pos(cfg_str, "is_causal", 0, cfg_str.size(), vp)) {
        cfg.is_causal = (cfg_str.compare(vp, 4, "true") == 0);
      }
      if (const char* ev = getenv("STRATA_DFLASH2_CAUSAL")) {
        cfg.is_causal = (atoi(ev) != 0);
      }
      // SGLang PR #55182: causal Qwen4-35B-A3B-Dflash2 captures attn_hyper_connection.mix at target_layer_id + 1;
      // non-causal incoai Qwen3.8-Flash-Next-DFlash2 captures stream mean at target_layer_id!
      cfg.tap_attn_mix = cfg.is_causal;
      if (const char* ev = getenv("STRATA_DFLASH2_TAP_MODE")) {
        if (strcmp(ev, "attn_mix") == 0 || strcmp(ev, "mix") == 0 || strcmp(ev, "1") == 0) cfg.tap_attn_mix = true;
        else if (strcmp(ev, "mean") == 0 || strcmp(ev, "hc_mean") == 0 || strcmp(ev, "0") == 0) cfg.tap_attn_mix = false;
      }
    }
    extract_slot.assign(static_cast<size_t>(target_n_layers), -1);
    max_tap_layer = -1;
    for (int32_t k = 0; k < cfg.n_extract; ++k) {
      cfg.extract_layers[k] = tap_ids[static_cast<size_t>(k)];
      const int32_t cap_layer = cfg.tap_attn_mix ? (cfg.extract_layers[k] + 1) : cfg.extract_layers[k];
      if (cap_layer < 0 || cap_layer >= target_n_layers) return false;
      extract_slot[static_cast<size_t>(cap_layer)] = k;
      if (cap_layer > max_tap_layer) max_tap_layer = cap_layer;
    }

    FILE* sf = fopen(st_path.c_str(), "rb");
    if (!sf) { fprintf(stderr, "[DFLASH2] failed to open %s\n", st_path.c_str()); return false; }
    uint64_t hdr_len = 0;
    if (fread(&hdr_len, 8, 1, sf) != 1 || hdr_len > (64ULL << 20)) { fclose(sf); return false; }
    std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
    if (fread(&hdr_str[0], 1, hdr_str.size(), sf) != hdr_str.size()) { fclose(sf); return false; }
    const uint64_t data_base = 8ULL + hdr_len;

    std::unordered_map<std::string, df2_parse::STTensorInfo> tensors;
    if (!df2_parse::parse_safetensors_header(hdr_str, tensors)) { fclose(sf); return false; }

#ifdef STRATA_HIP_AMD
    hip_use_nvfp4 = !(getenv("STRATA_HIP_DF2_NVFP4") && atoi(getenv("STRATA_HIP_DF2_NVFP4")) == 0);
    const bool use_nvfp4_wt = hip_use_nvfp4;
    const bool nvfp4_keep_fc = false;
#else
    int df2_dev = 0;
    (void)cudaGetDevice(&df2_dev);
    int df2_cc_major = 0;
    (void)cudaDeviceGetAttribute(&df2_cc_major, cudaDevAttrComputeCapabilityMajor, df2_dev);
    const char* df2_no_nv_env = getenv("STRATA_DF2_NO_NVFP4");
    if (df2_no_nv_env && df2_no_nv_env[0] != '\0') {
      cuda_use_nvfp4 = (atoi(df2_no_nv_env) == 0);
    } else {
      // On sm_8x (RTX 3090/4090), Q8_128 __dp4a beats software NVFP4 DF2 (+8.78 tok/s, -31.9% draft ms/rd on 3090).
      // Blackwell sm_120a/sm_121a keep native FP4 hardware enabled by default.
      cuda_use_nvfp4 = (df2_cc_major != 8);
    }
    const bool use_nvfp4_wt = cuda_use_nvfp4;
    const bool nvfp4_keep_fc = (getenv("STRATA_DF2_NVFP4_KEEP_FC") && atoi(getenv("STRATA_DF2_NVFP4_KEEP_FC")) != 0);
#endif
    struct Q8Plan { std::string name; Q8Mat* dst; size_t q_off; size_t sc_off; size_t bf_bytes; int32_t nv_rb; bool use_nv; };
    std::vector<Q8Plan> q8_mats;
    size_t q8_tot = 0, max_bf_bytes = 0;
    auto add_q8 = [&](const std::string& name, Q8Mat* dst, bool force_q8 = false) -> bool {
      auto it = tensors.find(name);
      if (it == tensors.end() || it->second.shape.size() != 2 || it->second.dtype != "BF16") {
        fprintf(stderr, "[DFLASH2] missing/invalid BF16 GEMM tensor: %s\n", name.c_str());
        return false;
      }
      const int32_t r = static_cast<int32_t>(it->second.shape[0]);
      const int32_t c = static_cast<int32_t>(it->second.shape[1]);
      if ((c % 512) != 0) {
        fprintf(stderr, "[DFLASH2] tensor %s cols=%d not multiple of 512\n", name.c_str(), c);
        return false;
      }
      const size_t bf_sz = it->second.off_end - it->second.off_beg;
      max_bf_bytes = std::max(max_bf_bytes, bf_sz);
      if (use_nvfp4_wt && !force_q8) {
        const int32_t rb_nv = nvfp4_row_bytes(c);
        const size_t nv_sz = static_cast<size_t>(r) * static_cast<size_t>(rb_nv);
        q8_tot = (q8_tot + 255ULL) & ~255ULL;
        const size_t qo = q8_tot;
        q8_tot += nv_sz;
        q8_mats.push_back({name, dst, qo, 0, bf_sz, rb_nv, true});
        dst->rows = r;
        dst->cols = c;
        dst->nv_rb = rb_nv;
        return true;
      }
      const size_t q_sz  = static_cast<size_t>(r) * c;
      const size_t sc_sz = static_cast<size_t>(r) * (c >> 7) * sizeof(__half);
      q8_tot = (q8_tot + 255ULL) & ~255ULL;
      const size_t qo = q8_tot;
      q8_tot += q_sz;
      q8_tot = (q8_tot + 255ULL) & ~255ULL;
      const size_t so = q8_tot;
      q8_tot += sc_sz;
      q8_mats.push_back({name, dst, qo, so, bf_sz, 0, false});
      dst->rows = r;
      dst->cols = c;
      return true;
    };

    if (!add_q8("fc.weight", &fc, nvfp4_keep_fc) ||
        !add_q8("candidate_selector.hidden_projection.weight", &sel_hid_w, nvfp4_keep_fc)) {
      fclose(sf); return false;
    }
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
      const std::string pfx = "layers." + std::to_string(l) + ".";
      auto& L = layers[l];
      if (!add_q8(pfx + "attention_conv.kernel_projection.weight", &L.attn_conv_proj) ||
          !add_q8(pfx + "mlp_conv.kernel_projection.weight",       &L.mlp_conv_proj) ||
          !add_q8(pfx + "self_attn.q_proj.weight",                 &L.wq) ||
          !add_q8(pfx + "self_attn.k_proj.weight",                 &L.wk) ||
          !add_q8(pfx + "self_attn.v_proj.weight",                 &L.wv) ||
          !add_q8(pfx + "self_attn.o_proj.weight",                 &L.wo) ||
          !add_q8(pfx + "mlp.gate_proj.weight",                    &L.gate) ||
          !add_q8(pfx + "mlp.up_proj.weight",                      &L.up) ||
          !add_q8(pfx + "mlp.down_proj.weight",                    &L.down)) {
        fclose(sf); return false;
      }
    }

    struct F32Plan { std::string name; float** dst; size_t elems; size_t off; };
    std::vector<F32Plan> f32s;
    size_t f32_elems_tot = 0;
    auto add_f32 = [&](const std::string& name, float** dst) -> bool {
      auto it = tensors.find(name);
      if (it == tensors.end()) { fprintf(stderr, "[DFLASH2] missing tensor: %s\n", name.c_str()); return false; }
      size_t el = 1;
      for (int64_t d : it->second.shape) el *= static_cast<size_t>(d);
      f32_elems_tot = (f32_elems_tot + 63ULL) & ~63ULL;
      f32s.push_back({name, dst, el, f32_elems_tot});
      f32_elems_tot += el;
      return true;
    };
    if (!add_f32("hidden_norm.weight", &d_hidden_norm) ||
        !add_f32("norm.weight", &d_out_norm)) {
      fclose(sf); return false;
    }
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
      const std::string pfx = "layers." + std::to_string(l) + ".";
      auto& L = layers[l];
      if (!add_f32(pfx + "input_layernorm.weight",          &L.d_attn_norm) ||
          !add_f32(pfx + "post_attention_layernorm.weight", &L.d_mlp_norm) ||
          !add_f32(pfx + "self_attn.q_norm.weight",         &L.d_q_norm) ||
          !add_f32(pfx + "self_attn.k_norm.weight",         &L.d_k_norm) ||
          !add_f32(pfx + "attention_conv.base_kernel",      &L.d_attn_conv_base) ||
          !add_f32(pfx + "mlp_conv.base_kernel",            &L.d_mlp_conv_base)) {
        fclose(sf); return false;
      }
    }
    const size_t inv_freq_off = (f32_elems_tot + 63ULL) & ~63ULL;
    f32_elems_tot = inv_freq_off + static_cast<size_t>(cfg.rotary_dim / 2);

    q8_arena_bytes = q8_tot;
    f32_arena_bytes = f32_elems_tot * sizeof(float);
    uint16_t* d_tmp_bf16 = nullptr;
    if (cudaMalloc(&d_q8_arena, q8_arena_bytes) != cudaSuccess ||
        cudaMalloc(&d_f32_arena, f32_arena_bytes) != cudaSuccess ||
        cudaMalloc(&d_tmp_bf16, max_bf_bytes) != cudaSuccess) {
      if (d_tmp_bf16) cudaFree(d_tmp_bf16);
      fclose(sf); cleanup(); return false;
    }
    std::vector<uint8_t> h_buf(max_bf_bytes);
#ifndef STRATA_HIP_AMD
    // [W8-B] Opt-in Planar-P6 (4.375 bpw) for DFlash2 NVFP4 linear matrices (STRATA_DF2_P6=1).
    // Default OFF: global uniform_s2 hurts draft acceptance on outlier rows (conv 2.46 -> 2.12 tok/r) for only 5.5 MiB/r.
    const bool en_df2_p6 = (getenv("STRATA_DF2_P6") && atoi(getenv("STRATA_DF2_P6")) != 0) &&
                           !(getenv("STRATA_NO_DF2_P6") && atoi(getenv("STRATA_NO_DF2_P6")) != 0);
    const bool try_df2_p6 = (use_nvfp4_wt && en_df2_p6);
    size_t max_p6_bytes = 0;
    if (try_df2_p6) {
      for (const auto& g : q8_mats) {
        if (g.use_nv && (g.dst->cols & 255) == 0 && (g.dst->cols >> 8) <= 128) {
          const size_t pb = static_cast<size_t>(g.dst->rows) * static_cast<size_t>(nvfp4_p6_row_bytes(g.dst->cols));
          if (pb > max_p6_bytes) max_p6_bytes = pb;
        }
      }
    }
    unsigned int* d_amax_u32 = nullptr;
    float*        d_chk_s2   = nullptr;
    uint8_t*      d_chk_bo   = nullptr;
    int32_t*      d_chk_fail = nullptr;
    uint8_t*      d_tmp_p6   = nullptr;
    bool p6_bufs_ok = false;
    if (try_df2_p6 && max_p6_bytes > 0) {
      if (cudaMalloc(&d_amax_u32, sizeof(unsigned int)) == cudaSuccess &&
          cudaMalloc(&d_chk_s2,   sizeof(float))        == cudaSuccess &&
          cudaMalloc(&d_chk_bo,   sizeof(uint8_t))      == cudaSuccess &&
          cudaMalloc(&d_chk_fail, sizeof(int32_t))      == cudaSuccess &&
          cudaMalloc(&d_tmp_p6,   max_p6_bytes)         == cudaSuccess) {
        p6_bufs_ok = true;
      } else {
        if (d_amax_u32) { cudaFree(d_amax_u32); d_amax_u32 = nullptr; }
        if (d_chk_s2)   { cudaFree(d_chk_s2);   d_chk_s2   = nullptr; }
        if (d_chk_bo)   { cudaFree(d_chk_bo);   d_chk_bo   = nullptr; }
        if (d_chk_fail) { cudaFree(d_chk_fail); d_chk_fail = nullptr; }
        if (d_tmp_p6)   { cudaFree(d_tmp_p6);   d_tmp_p6   = nullptr; }
      }
    }
    int32_t p6_total_nv = 0, p6_packed_cnt = 0;
    size_t  p6_old_bytes = 0, p6_new_bytes = 0;
#endif
    // [W12-E] Optional zero-overhead fc.weight tap-alignment override (STRATA_DF2_FC_OVERRIDE=<path.df2fc>)
    // Kill-switch: STRATA_NO_DF2_FC_OVERRIDE=1 restores stock safetensors fc.weight cleanly.
    std::vector<uint16_t> h_fc_override_bf16;
    std::vector<float>    h_fc_override_bias;
    const char* fc_ovr_env = getenv("STRATA_DF2_FC_OVERRIDE");
    const bool fc_ovr_kill = (getenv("STRATA_NO_DF2_FC_OVERRIDE") && atoi(getenv("STRATA_NO_DF2_FC_OVERRIDE")) != 0);
    if (!fc_ovr_kill && fc_ovr_env && fc_ovr_env[0]) {
      FILE* ovf = fopen(fc_ovr_env, "rb");
      if (!ovf) {
        fprintf(stderr, "[dflash2:fc-align] Warning: failed to open %s (keeping stock fc.weight)\n", fc_ovr_env);
      } else {
        struct Df2FcHdr { char magic[4]; uint32_t ver, out_dim, in_dim, has_bias; } hdr{};
        bool hdr_ok = (fread(&hdr, sizeof(hdr), 1, ovf) == 1 &&
                       memcmp(hdr.magic, "DF2F", 4) == 0 &&
                       hdr.ver == 1u &&
                       static_cast<int32_t>(hdr.out_dim) == fc.rows &&
                       static_cast<int32_t>(hdr.in_dim)  == fc.cols &&
                       (hdr.has_bias == 0u || hdr.has_bias == 1u));
        if (hdr_ok) {
          const size_t n_w = static_cast<size_t>(hdr.out_dim) * static_cast<size_t>(hdr.in_dim);
          std::vector<uint16_t> tmp_f16(n_w);
          bool data_ok = (fread(tmp_f16.data(), sizeof(uint16_t), n_w, ovf) == n_w);
          if (data_ok && hdr.has_bias == 1u) {
            h_fc_override_bias.resize(hdr.out_dim);
            data_ok = (fread(h_fc_override_bias.data(), sizeof(float), hdr.out_dim, ovf) == hdr.out_dim);
          }
          if (data_ok) {
            h_fc_override_bf16.resize(n_w);
            for (size_t i = 0; i < n_w; ++i) {
              h_fc_override_bf16[i] = df2_parse::fp16_u16_to_bf16_u16_host(tmp_f16[i]);
            }
            if (hdr.has_bias == 1u) {
              if (cudaMalloc(&d_fc_bias, static_cast<size_t>(hdr.out_dim) * sizeof(float)) == cudaSuccess) {
                cudaMemcpyAsync(d_fc_bias, h_fc_override_bias.data(),
                                static_cast<size_t>(hdr.out_dim) * sizeof(float),
                                cudaMemcpyHostToDevice, stream);
              } else {
                h_fc_override_bf16.clear();
                fprintf(stderr, "[dflash2:fc-align] Warning: cudaMalloc d_fc_bias failed; falling back\n");
              }
            }
            if (!h_fc_override_bf16.empty()) {
              fc_override_active = true;
              fprintf(stderr, "[dflash2:fc-align] Loaded %s ([%u, %u] FP16->BF16, has_bias=%u, 0 extra kernels!)\n",
                      fc_ovr_env, hdr.out_dim, hdr.in_dim, hdr.has_bias);
            }
          } else {
            fprintf(stderr, "[dflash2:fc-align] Warning: truncated payload in %s (keeping stock fc.weight)\n", fc_ovr_env);
          }
        } else {
          fprintf(stderr, "[dflash2:fc-align] Warning: invalid header/shape in %s (expected [%d, %d]; keeping stock fc.weight)\n",
                  fc_ovr_env, fc.rows, fc.cols);
        }
#ifdef __linux__
        (void)posix_fadvise(fileno(ovf), 0, 0, POSIX_FADV_DONTNEED);
#endif
        fclose(ovf);
      }
    }

    for (auto& g : q8_mats) {
      if (g.name == "fc.weight" && !h_fc_override_bf16.empty() &&
          h_fc_override_bf16.size() * sizeof(uint16_t) == g.bf_bytes) {
        memcpy(h_buf.data(), h_fc_override_bf16.data(), g.bf_bytes);
      } else {
        const auto& info = tensors[g.name];
        fseek(sf, static_cast<long>(data_base + info.off_beg), SEEK_SET);
        if (fread(h_buf.data(), 1, g.bf_bytes, sf) != g.bf_bytes) {
#ifndef STRATA_HIP_AMD
          if (d_amax_u32) cudaFree(d_amax_u32);
          if (d_chk_s2)   cudaFree(d_chk_s2);
          if (d_chk_bo)   cudaFree(d_chk_bo);
          if (d_chk_fail) cudaFree(d_chk_fail);
          if (d_tmp_p6)   cudaFree(d_tmp_p6);
#endif
          cudaFree(d_tmp_bf16); fclose(sf); cleanup(); return false;
        }
      }
      cudaMemcpyAsync(d_tmp_bf16, h_buf.data(), g.bf_bytes, cudaMemcpyHostToDevice, stream);
      if (g.use_nv) {
        uint8_t* dnv = d_q8_arena + g.q_off;
        g.dst->nv = dnv;
        g.dst->nv_rb = g.nv_rb;
        g.dst->q = nullptr;
        g.dst->sc = nullptr;
        g.dst->uniform_s2 = 0.0f;
        g.dst->p6_active = 0u;
        g.dst->p6_base_off = 0u;
#ifndef STRATA_HIP_AMD
        ++p6_total_nv;
        const size_t old_b = static_cast<size_t>(g.dst->rows) * static_cast<size_t>(g.nv_rb);
        const size_t p6_b  = static_cast<size_t>(g.dst->rows) * static_cast<size_t>(nvfp4_p6_row_bytes(g.dst->cols));
        bool packed_p6 = false;
        if (p6_bufs_ok && (g.dst->cols & 255) == 0 && (g.dst->cols >> 8) <= 128 &&
            (g.nv_rb & 15) == 0 && (reinterpret_cast<uintptr_t>(dnv) & 15) == 0 && p6_b <= old_b) {
          const size_t n_el = static_cast<size_t>(g.dst->rows) * static_cast<size_t>(g.dst->cols);
          cudaMemsetAsync(d_amax_u32, 0, sizeof(unsigned int), stream);
          k_df2_bf16_amax<<<256, 256, 0, stream>>>(d_tmp_bf16, n_el, d_amax_u32);
          k_df2_quant_bf16_to_nvfp4_uniform_s2<<<static_cast<unsigned>(g.dst->rows), 256, 0, stream>>>(
              d_tmp_bf16, dnv, g.dst->rows, g.dst->cols, g.nv_rb, d_amax_u32);
          cudaMemsetAsync(d_chk_fail, 0, sizeof(int32_t), stream);
          k_check_nvfp4_slab_p6<<<1, 256, 0, stream>>>(
              dnv, 1, g.dst->rows, g.dst->cols, g.nv_rb, d_chk_s2, d_chk_bo, d_chk_fail);
          int32_t h_fail = 1;
          uint8_t h_bo = 0u;
          float   h_s2 = 0.0f;
          cudaMemcpyAsync(&h_fail, d_chk_fail, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
          cudaMemcpyAsync(&h_bo,   d_chk_bo,   sizeof(uint8_t), cudaMemcpyDeviceToHost, stream);
          cudaMemcpyAsync(&h_s2,   d_chk_s2,   sizeof(float),   cudaMemcpyDeviceToHost, stream);
          cudaStreamSynchronize(stream);
          if (h_fail == 0 && h_s2 > 0.0f) {
            k_pack_nvfp4_to_planar_p6<<<dim3(static_cast<unsigned>(g.dst->rows), 1u), 128, 0, stream>>>(
                dnv, d_tmp_p6, d_chk_bo, 1, g.dst->rows, g.dst->cols, g.nv_rb);
            cudaMemcpyAsync(dnv, d_tmp_p6, p6_b, cudaMemcpyDeviceToDevice, stream);
            cudaStreamSynchronize(stream);
            g.dst->uniform_s2  = h_s2;
            g.dst->p6_base_off = h_bo;
            g.dst->p6_active   = 1u;
            packed_p6 = true;
            ++p6_packed_cnt;
            p6_old_bytes += old_b;
            p6_new_bytes += p6_b;
          }
        }
        if (!packed_p6)
#endif
        {
          k_quant_bf16_to_nvfp4_rows<<<g.dst->rows, 256, 0, stream>>>(
              d_tmp_bf16, dnv, g.dst->rows, g.dst->cols, g.nv_rb);
          cudaStreamSynchronize(stream);
        }
      } else {
        int8_t* dq = reinterpret_cast<int8_t*>(d_q8_arena + g.q_off);
        __half* dsc = reinterpret_cast<__half*>(d_q8_arena + g.sc_off);
        dim3 qg(static_cast<unsigned>(g.dst->rows), static_cast<unsigned>(g.dst->cols >> 7));
        k_df2_quant_bf16_to_q8_128<<<qg, 128, 0, stream>>>(d_tmp_bf16, dq, dsc, g.dst->rows, g.dst->cols);
        cudaStreamSynchronize(stream);
        g.dst->q = dq;
        g.dst->sc = dsc;
        g.dst->nv = nullptr;
        g.dst->nv_rb = 0;
        g.dst->uniform_s2 = 0.0f;
        g.dst->p6_active = 0u;
        g.dst->p6_base_off = 0u;
      }
    }
#ifndef STRATA_HIP_AMD
    if (d_amax_u32) cudaFree(d_amax_u32);
    if (d_chk_s2)   cudaFree(d_chk_s2);
    if (d_chk_bo)   cudaFree(d_chk_bo);
    if (d_chk_fail) cudaFree(d_chk_fail);
    if (d_tmp_p6)   cudaFree(d_tmp_p6);
    if (try_df2_p6 && p6_total_nv > 0) {
      fprintf(stderr,
              "[dflash2:p6] Repacked %d/%d NVFP4 matrices -> 100%% bit-exact Planar-P6 (4.375 bpw, %.2f -> %.2f MiB, saved %.2f MiB/round)\n",
              p6_packed_cnt, p6_total_nv,
              static_cast<double>(p6_old_bytes) / (1024.0 * 1024.0),
              static_cast<double>(p6_new_bytes) / (1024.0 * 1024.0),
              static_cast<double>(p6_old_bytes - p6_new_bytes) / (1024.0 * 1024.0));
    }
#endif
    cudaFree(d_tmp_bf16);

    std::vector<float> h_f32_arena(f32_elems_tot, 0.0f);
    for (auto& f : f32s) {
      const auto& info = tensors[f.name];
      const size_t sz = info.off_end - info.off_beg;
      std::vector<uint16_t> raw(f.elems);
      fseek(sf, static_cast<long>(data_base + info.off_beg), SEEK_SET);
      if (info.dtype == "BF16") {
        if (fread(raw.data(), 1, sz, sf) != sz) { fclose(sf); cleanup(); return false; }
        for (size_t i = 0; i < f.elems; ++i) h_f32_arena[f.off + i] = df2_parse::bf16_u16_to_f32_host(raw[i]);
      } else {
        if (fread(&h_f32_arena[f.off], 1, sz, sf) != sz) { fclose(sf); cleanup(); return false; }
      }
      *(f.dst) = d_f32_arena + f.off;
    }
    const int half_rot = cfg.rotary_dim / 2;
    for (int i = 0; i < half_rot; ++i) {
      h_f32_arena[inv_freq_off + i] = 1.0f / powf(cfg.rope_theta, static_cast<float>(2 * i) / static_cast<float>(cfg.rotary_dim));
    }
    d_inv_freq = d_f32_arena + inv_freq_off;
    cudaMemcpy(d_f32_arena, h_f32_arena.data(), f32_arena_bytes, cudaMemcpyHostToDevice);

    auto upload_cb = [&](const std::string& name, uint16_t*& dst) -> bool {
      auto it = tensors.find(name);
      if (it == tensors.end() || it->second.dtype != "BF16") return false;
      const size_t sz = it->second.off_end - it->second.off_beg;
      if (cudaMalloc(&dst, sz) != cudaSuccess) return false;
      std::vector<uint8_t> tmp(sz);
      fseek(sf, static_cast<long>(data_base + it->second.off_beg), SEEK_SET);
      if (fread(tmp.data(), 1, sz, sf) != sz) return false;
      return cudaMemcpy(dst, tmp.data(), sz, cudaMemcpyHostToDevice) == cudaSuccess;
    };
    if (!upload_cb("candidate_selector.predecessor_codebook", d_pred_cb) ||
        !upload_cb("candidate_selector.successor_codebook", d_succ_cb)) {
      fclose(sf); cleanup(); return false;
    }
#ifdef __linux__
    (void)posix_fadvise(fileno(sf), 0, 0, POSIX_FADV_DONTNEED);
#endif
    fclose(sf);

    size_t own_lm_bytes = 0;
    if (existing_lm_nvfp4.ptr == nullptr && target_lm_head.qtype == GGML_BF16 && target_lm_head.ptr != nullptr) {
      const int32_t rb_nv = nvfp4_row_bytes(target_lm_head.cols);
      own_lm_bytes = static_cast<size_t>(target_lm_head.rows) * rb_nv;
      if (cudaMalloc(&d_own_lm_nvfp4, own_lm_bytes) != cudaSuccess) { cleanup(); return false; }
      k_quant_bf16_to_nvfp4_rows<<<target_lm_head.rows, 256, 0, stream>>>(
          reinterpret_cast<const uint16_t*>(target_lm_head.ptr), d_own_lm_nvfp4,
          target_lm_head.rows, target_lm_head.cols, rb_nv);
      cudaStreamSynchronize(stream);
      own_lm_nvfp4 = target_lm_head;
      own_lm_nvfp4.ptr = d_own_lm_nvfp4;
      own_lm_nvfp4.qtype = GGML_NVFP4;
      own_lm_nvfp4.row_bytes = rb_nv;
    }

    const size_t kv_tot = static_cast<size_t>(cfg.n_layers) * cfg.kv_heads * cfg.sliding_window * cfg.head_dim;
    const size_t H = static_cast<size_t>(cfg.hidden);
    const size_t B = static_cast<size_t>(cfg.block_size);
    const size_t C = static_cast<size_t>(kInjectChunk);
    const size_t q_w = static_cast<size_t>(cfg.heads) * cfg.head_dim;
    const size_t kv_w = static_cast<size_t>(cfg.kv_heads) * cfg.head_dim;
    const size_t dyn_w = 2ULL * cfg.conv_kernel * (H / cfg.conv_group_size);
    const size_t x_elems = std::max<size_t>(C * H, B * q_w);
    const size_t single_split_slots = static_cast<size_t>(kDf2AttnMaxSingleSplitSlots);
    if (cudaMalloc(&d_kc, kv_tot * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_vc, kv_tot * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_h, C * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_x, x_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_dyn, B * dyn_w * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_conv, B * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_q, B * q_w * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_k, C * kv_w * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_v, C * kv_w * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_tmp_k, B * kv_w * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_tmp_v, B * kv_w * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_att_part_o, single_split_slots * q_w * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_att_part_m, single_split_slots * static_cast<size_t>(cfg.heads) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_att_part_l, single_split_slots * static_cast<size_t>(cfg.heads) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_gate, B * cfg.intermediate * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_up, B * cfg.intermediate * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_sel_hid, B * cfg.selector_rank * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_logits, B * cfg.vocab * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_w2_xq_scratch, (w2_xq_bytes = (((static_cast<size_t>(kDf2MaxBatchM) * H + 255u) & ~size_t(255u)) +
                                                      ((static_cast<size_t>(kDf2MaxBatchM) * (H >> 5) * sizeof(float2) + 255u) & ~size_t(255u)) + 1024u))) != cudaSuccess ||
#ifdef STRATA_HIP_AMD
        cudaMalloc(&d_lm_x_h, B * H * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_hip_xq, (hip_xq_bytes = (std::max<size_t>(C * static_cast<size_t>(cfg.n_extract) * H, B * static_cast<size_t>(cfg.intermediate)) + 256u) + (std::max<size_t>(C * static_cast<size_t>(cfg.n_extract) * H, B * static_cast<size_t>(cfg.intermediate)) >> 4) * sizeof(_Float16) + 512u)) != cudaSuccess ||
#else
        cudaMalloc(&d_cuda_x_h, (cuda_x_h_bytes = std::max<size_t>(C * static_cast<size_t>(cfg.n_extract) * H, static_cast<size_t>(kDf2MaxBatchM) * static_cast<size_t>(cfg.intermediate)) * sizeof(__half))) != cudaSuccess ||
#endif
        cudaMalloc(&d_part_vals, B * 256ULL * kDf2Stage1TopK * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_part_ids,  B * 256ULL * kDf2Stage1TopK * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_top_vals,  B * kDf2MaxTopK * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_top_ids,   B * kDf2MaxTopK * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_lm_s2_cnt, static_cast<size_t>(kDf2MaxBlock) * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_anchor_tok, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_pos0, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_p_min, sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_inj_pos0, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_df_toks, B * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_df_pos,  B * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_drafts_out, B * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_n_valid, sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_ctrl_pinned, (kDf2MaxBlock + 8) * sizeof(int32_t)) != cudaSuccess ||
        !ensure_feat_cap(8192)) {
      cleanup();
      return false;
    }

    const size_t cb_bytes = 2ULL * cfg.vocab * cfg.selector_rank * sizeof(uint16_t);
    const size_t single_split_bytes =
        (single_split_slots * q_w + 2ULL * single_split_slots * static_cast<size_t>(cfg.heads)) * sizeof(float);
    total_vram_bytes = q8_arena_bytes + f32_arena_bytes + cb_bytes + own_lm_bytes +
                       2ULL * kv_tot * sizeof(__half) + single_split_bytes +
                       static_cast<size_t>(feat_cap) * cfg.n_extract * H * sizeof(float);
    loaded = true;
    enabled = true;
    kv_len = 0;
    cudaMemset(d_lm_s2_cnt, 0, static_cast<size_t>(kDf2MaxBlock) * sizeof(uint32_t));
    const char* df2_fmt_tag =
#ifdef STRATA_HIP_AMD
        hip_use_nvfp4 ? "NVFP4 V18 SUDOT4" : "Q8_128 __dp4a";
#else
        cuda_use_nvfp4 ? (nvfp4_keep_fc ? "NVFP4 W4A16 MMA (Q8 fc)" : "NVFP4 W4A16 MMA") : "Q8_128 __dp4a";
#endif
    fprintf(stderr,
            "[DFLASH2] Loaded %s (%s): layers=%d block_size=%d (K=%d) swa=%d causal=%d tap=%s taps=[%d,%d,%d,%d,%d] "
            "wt=%.1f MiB codebooks=%.1f MiB kv=%.1f MiB total=%.1f MiB\n",
            dir_path, df2_fmt_tag, cfg.n_layers, cfg.block_size, cfg.block_size - 1, cfg.sliding_window,
            cfg.is_causal ? 1 : 0, cfg.tap_attn_mix ? "attn_mix(+1)" : "hc_mean",
            cfg.extract_layers[0], cfg.extract_layers[1], cfg.extract_layers[2],
            cfg.extract_layers[3], cfg.extract_layers[4],
            q8_arena_bytes / 1048576.0, cb_bytes / 1048576.0,
            (2.0 * kv_tot * sizeof(__half)) / 1048576.0, total_vram_bytes / 1048576.0);
    // [W12-C] Release temporary load buffers and return freed host heap pages to OS
    std::vector<uint8_t>().swap(h_buf);
    std::vector<uint16_t>().swap(h_fc_override_bf16);
    std::vector<float>().swap(h_fc_override_bias);
    std::vector<float>().swap(h_f32_arena);
#ifdef __GLIBC__
    (void)malloc_trim(0);
#endif
    return true;
  }
};

#else  // CPU-only build stub

// [LANE-C] 2E + [M9-A3]: CPU-only build stub for L20CompactProbe / L12CompactProbe
struct L20CompactProbe {
  bool loaded = false;
  bool enabled = false;
  int32_t hidden = 0;
  int32_t rank = 0;
  int32_t layer_idx = 20;
  float tau = 0.92f;
  void cleanup() { loaded = false; enabled = false; hidden = 0; rank = 0; }
  bool load_from_file(const char*, int32_t, float = -1.0f, int32_t = 20) { return false; }
};
using L12CompactProbe = L20CompactProbe;

struct DFlash2State {
  DFlash2State() = default;
  ~DFlash2State() { l12_probe.cleanup(); }
  bool loaded = false;
  bool enabled = false;
  DFlash2Config cfg{};
  std::vector<int32_t> extract_slot;
  int32_t max_tap_layer = -1;
  L20CompactProbe l12_probe{};
  bool l12_split_supported = false;
  int32_t kv_len = 0;
  int32_t batch_cap = 0;
  std::vector<int32_t> slot_kv_len;
  size_t total_vram_bytes = 0;
  size_t batch_vram_bytes = 0;
  void set_dyn_ctx_ptrs(const int32_t*, const int32_t*, int32_t, int32_t) {}
  void cleanup() { loaded = false; enabled = false; kv_len = 0; batch_cap = 0; slot_kv_len.clear(); }
};

#endif  // __CUDACC__

}  // namespace strata
