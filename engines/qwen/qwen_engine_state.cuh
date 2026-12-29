// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Single-TU-only engine state & domain kernel header aggregation.
// Included ONLY by qwen_device_tu.cu so non-inline __global__, __device__, and
// __constant__ symbols (e.g. c_rope_f64_cache) exist in EXACTLY ONE device module.
// Original strata_qwen38_flash.cu ranges: L7790-L7839, L8025-L8104, L8139-L10483.
// (No #pragma once: intentionally included across 3 section passes by qwen_device_tu.cu.)

#ifdef QWEN_FLASH_SEC_STATE_DOMAIN_INCLUDES
#ifdef STRATA_GPU
// [P1-7] Green Context SM quota effective SM count override for Qwen grid sizers.
// Defaults to 0 (uses full hardware strata_cuda_num_sms()); set via ProcessSmQuotaPartitioner::effective_sms().
#define STRATA_QWEN_EFFECTIVE_NUM_SMS_DEFINED 1
static inline std::atomic<int32_t>& strata_qwen_sm_quota_override_ref() noexcept {
  static std::atomic<int32_t> g_override{0};
  return g_override;
}
static inline void strata_qwen_set_sm_quota_override(int32_t sms) noexcept {
  strata_qwen_sm_quota_override_ref().store(sms > 0 ? sms : 0, std::memory_order_relaxed);
}
static inline int32_t strata_qwen_effective_num_sms() noexcept {
  const int32_t ov = strata_qwen_sm_quota_override_ref().load(std::memory_order_relaxed);
  const int32_t hw = strata_cuda_num_sms();
  return (ov > 0 && ov < hw) ? ov : hw;
}
#include "strata_scale_kernels.cuh"

#ifdef STRATA_GPU
// [Wave 15 / Lane W15-E] Kill-switch & SM-filling Split-K policy for GQA-8 NVFP4 attention.
static inline bool strata_gqa8_nvfp4_attn_enabled() {
  static const bool no_gqa8_nvfp4 =
      (getenv("STRATA_NO_GQA8_NVFP4_ATTN") && atoi(getenv("STRATA_NO_GQA8_NVFP4_ATTN")) != 0);
  return !no_gqa8_nvfp4;
}

// [V17.1/V17.4] M-shared (BM=4, G=8) Tensor-Core NVFP4 Split-K attention gate:
// Default ON on Ampere/Ada (sm_86/sm_89: +5.2% on RTX 3090) and OFF on Blackwell
// (sm_120a+: standard GQA-8 NVFP4 attention is +16.4% faster on 1x RTX 5090).
static inline bool strata_gqa8_mshared_tc_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    const char* ev = getenv("STRATA_GQA8_MSHARED_TC");
    if (ev && ev[0]) return (atoi(ev) != 0) && (strata_cuda_cc_major_minor() >= 80);
    const int cc = strata_cuda_cc_major_minor();
    return (cc >= 86 && cc < 100);
  }();
  return on;
#else
  return false;
#endif
}

static inline int32_t strata_gqa8_nvfp4_splitk(int32_t M, int32_t Hkv = 0, bool mshared_tc = false) {
  static const int32_t env_sk = []() {
    const char* ev = getenv("STRATA_GQA8_SPLITK");
    if (!ev || !ev[0]) return 0;
    const int32_t v = atoi(ev);
    return (v >= 1 && v <= kStrataSplitK) ? v : 0;
  }();
  if (env_sk > 0) return env_sk;
  const int32_t m_eff = mshared_tc ? ((M + 3) >> 2) : M;
  const int32_t max_ns = (mshared_tc || M <= 2) ? kStrataSplitK : std::min<int32_t>(kStrataSplitK, 16);
#ifndef STRATA_HIP_AMD
  const int32_t sms = strata_qwen_effective_num_sms();
  if (sms >= 80 && (Hkv > 0 ? (Hkv * m_eff * 4 < sms) : (m_eff <= 8))) {
    return max_ns;
  }
#else
  (void)Hkv;
#endif
  if (m_eff >= 12) return std::min<int32_t>(max_ns, 2);
  if (m_eff >= 5)  return std::min<int32_t>(max_ns, 4);
  if (m_eff >= 2)  return std::min<int32_t>(max_ns, 8);
  return max_ns;
}
#endif
}  // namespace strata
#define STRATA_HAS_SL12_SPLIT 1
#define STRATA_HAS_TREE4_KERNEL 1
#if STRATA_ENABLE_PHOTON_ENABLED
#include "strata_photon_kernels.cuh"
#else
#include "strata_photon_stub.cuh"
#endif
#include "strata_dflash2.cuh"
#include "strata_lossless_kernels.cuh"
#include "strata_blackwell_moonshot.cuh"  // [M9-1A]
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
#include "../common/strata_locality_domain_compat.cuh"
#if STRATA_ENABLE_GREEN_CTX_ENABLED
#include "strata_green_ctx.cuh"           // [Galaxy G1.3] CUDA 13.0 Green Contexts Hardware SM Partitioner
#endif
#if STRATA_ENABLE_C2C_ZEROCOPY_ENABLED
#include "strata_c2c_zerocopy.cuh"        // [Galaxy G1.4] GB10 NVLink-C2C Coherent Zero-Copy Helpers
#endif
#endif
#ifdef STRATA_GPU
#include "strata_mix1_e8p_kernels.cuh"    // [M9-B1] Opt-in 2.125-3.125 bpw FWHT128+E8P MoE (CUDA + HIP)
#include "strata_mix1_tc_prefill.cuh"     // [Galaxy G4.1a] MIX1 Tensor-Core / RDNA 3.5 WMMA Grouped Prefill (CUDA + HIP)
#include "strata_shared_basis_moe.cuh"    // [M9-B2] Opt-in Shared-Basis + Rank-r Residual MoE (CUDA + HIP)
#include "strata_gdn_tc_wy.cuh"           // [Galaxy G5.1] 0.0 KL Tensor-Core / RDNA 3.5 WMMA Chunked-GDN WY64 Prefill
#include "strata_lm_cert_skip.cuh"        // [Galaxy G1.2] Certified 0.0 KL Exact Cauchy-Schwarz lm_head Skip
#include "strata_hyperdrive_sparsity.cuh" // [Wave 11 / H2] Dynamic MoE Sparsity, Parseval Union-Cap & MoE Skip
#include "strata_hyperdrive_lmhead.cuh"   // [Wave 11 / H3] Adaptive Target lm_head Shortlist (32K/48K/64K/96K)
#include "strata_hyperdrive_spec.cuh"     // [Wave 11 / H1] SpecDec++ KL-Budget Lenient Verify & K=15 Trust-Burst
#endif
#include "strata_sampled_spec_turbo.cuh"  // [Wave 13-15] 0.0 KL Sampled Speculative Turbo Primitives (CUDA + HIP)
#include "strata_vmm_kv.cuh"
#include "strata_loop_sidecar.cuh"
#include "strata_loop_cond_graph.cuh"  // [GCPU Upgrade #1] CUDA 12.4+ Conditional-IF Zero-Sync Loop-Halt Graphs
#if !defined(STRATA_HIP_AMD) && STRATA_ENABLE_LOOPD_ENABLED
#include "strata_loopd_pipeline.cuh"  // [LANE-F]
#endif
#else
}  // namespace strata
#endif  // STRATA_GPU
#endif  // QWEN_FLASH_SEC_STATE_DOMAIN_INCLUDES

#ifdef QWEN_FLASH_SEC_STATE_RESOLVED_LAYER
#ifndef STRATA_GPU
#include "strata_lossless_kernels.cuh"
#endif
#include "qwen_config.h"
#include "strata_qwen_hypermoe.cuh"
#include "strata_qwen_hyperloop.cuh"
#include "strata_qwen_hyperlmhead.cuh"
#include "../common/neutr_shadow_suffix.h"
#include "../common/neutr_lossless_kv_codec.cuh"
#include "../common/neutr_grammar_mailbox.cuh"
#include "strata_vision_vit.cuh"
#include "strata_qwen_orbital_c2c.cuh"
#if STRATA_ENABLE_DENSE_INT8_ENABLED
#include "strata_dense_int8.cuh"  // [W6-C]
#endif
static void strata_sdl_invalidate_or_destroy(void* handle, bool destroy_entry);
namespace strata {
#ifndef STRATA_GPU
static constexpr int32_t kDf2DynCtxMax = 1024;
#endif

// -----------------------------------------------------------------------------
// Engine State & Execution Context (CUDA + CPU fallback)
// -----------------------------------------------------------------------------

struct ResolvedLayer {
  int32_t is_full = 0;
  int32_t is_ple = 0;
  int32_t state_index = 0;

  const float* hc_attn_norm = nullptr;
  RawMatrixDesc hc_attn_down{};
  RawMatrixDesc hc_attn_up{};
  RawMatrixDesc hc_attn_inject{};
  const uint8_t* hc_attn_up_soa_ptr = nullptr;
  const uint8_t* hc_attn_down_mma_ptr = nullptr;
  const uint8_t* hc_attn_up_mma_ptr = nullptr;

  const float* hc_ffn_norm = nullptr;
  RawMatrixDesc hc_ffn_down{};
  RawMatrixDesc hc_ffn_up{};
  RawMatrixDesc hc_ffn_inject{};
  const uint8_t* hc_ffn_up_soa_ptr = nullptr;
  const uint8_t* hc_ffn_down_mma_ptr = nullptr;
  const uint8_t* hc_ffn_up_mma_ptr = nullptr;
#ifdef STRATA_HIP_AMD
  RawMatrixDesc hc_attn_down_i4h{};
  RawMatrixDesc hc_attn_up_i4h{};
  RawMatrixDesc hc_attn_inject_i4h{};
  RawMatrixDesc hc_ffn_down_i4h{};
  RawMatrixDesc hc_ffn_up_i4h{};
  RawMatrixDesc hc_ffn_inject_i4h{};
#endif

  RawMatrixDesc ple_key{};
  RawMatrixDesc ple_value{};
  const float* ple_norm_key = nullptr;
  const float* ple_norm_query = nullptr;
  const float* ple_norm_conv = nullptr;
  const float* ple_conv1d = nullptr;

  RawMatrixDesc ssm_qkv{};
  RawMatrixDesc ssm_gate{};
  RawMatrixDesc ssm_beta{};
  RawMatrixDesc ssm_alpha{};
  const float* ssm_conv1d = nullptr;
  const float* ssm_dt = nullptr;
  const float* ssm_a = nullptr;
  const float* ssm_norm = nullptr;
  RawMatrixDesc ssm_out{};

  RawMatrixDesc attn_q{};
  RawMatrixDesc attn_k{};
  RawMatrixDesc attn_v{};
  RawMatrixDesc attn_o{};
  const float* attn_q_norm = nullptr;
  const float* attn_k_norm = nullptr;

  RawMatrixDesc ffn_gate_inp{};
  const uint8_t* ffn_gate_inp_raw_bf16 = nullptr;
  const int8_t* ffn_gate_inp_q8 = nullptr;
  const uint16_t* ffn_gate_inp_q8s = nullptr;
  bool ffn_gate_inp_q8_h256 = false;
  RawMatrixDesc ffn_gate_inp_i4h{};
  RawMatrixDesc ffn_gate_exps{};   // GPU base in mode 0, host base in mode 1
  RawMatrixDesc ffn_up_exps{};
  RawMatrixDesc ffn_down_exps{};
  int64_t gate_exp_bytes = 0;
  int64_t up_exp_bytes = 0;
  int64_t down_exp_bytes = 0;
  const int64_t* gate_exp_off_dev = nullptr;
  const int64_t* up_exp_off_dev = nullptr;
  const int64_t* down_exp_off_dev = nullptr;
  const float* moe_down_input_scale_dev = nullptr;
  float moe_gu_input_scale = 0.0f;

  const float* ffn_gate_inp_shexp = nullptr;
  RawMatrixDesc ffn_gate_shexp{};
  RawMatrixDesc ffn_up_shexp{};
  RawMatrixDesc ffn_down_shexp{};
};

#endif  // QWEN_FLASH_SEC_STATE_RESOLVED_LAYER

#ifdef QWEN_FLASH_SEC_STATE_ENGINE_FIELDS
struct Qwen38Engine;
static inline int64_t strata_slot_prefix_state_bytes_impl(
    const Qwen38Engine* eng, int32_t slot_id, int32_t kv_len);
static inline int64_t strata_slot_export_prefix_state_impl(
    Qwen38Engine* eng, int32_t slot_id, int32_t kv_len, uint8_t* out_buf, int64_t buf_cap);
static inline int32_t strata_slot_import_prefix_state_impl(
    Qwen38Engine* eng, int32_t slot_id, const uint8_t* in_buf, int64_t in_bytes);

struct Qwen38Engine {
  Qwen38Config cfg{};
  QwenEngineConfig engine_cfg{};
  // Per-slot sampled acceptance EMA for calibrated compute_sampled_p_min (0.0 KL)
  float   slot_spec_ema_acc[kMaxBatchSlots]{};
  int32_t slot_spec_last_pos[kMaxBatchSlots]{};
  // Immutable per-request seed for exact T>0 Exponential-Race speculative verification
  uint64_t slot_exp_race_seed[kMaxBatchSlots]{};
  // Zero-Recapture VMM GPU Sleep state (0 = awake, 1 = L1 host-backed, 2 = L2 discard)
  int32_t sleep_level = 0;
  // Full-Prompt-Hit Zero-Layer Resume state (valid after single-seq/slot-0 prefill or prefix_restore)
  bool    single_last_res_hc_valid = false;
  int32_t single_last_argmax_tok = -1;
  std::vector<LayerSpec> layer_specs;
  std::vector<ResolvedLayer> layers;
  std::vector<MappedShard> shards;
  RuntimeStats stats{};

  // Scale-Frontier state (Ultra-Long Context FP16 KV / Split-K + Multi-GPU Expert Parallelism EP=2/4/8)
  int32_t ep_rank = 0;
  int32_t ep_size = 1;
  int32_t ep_e_beg = 0;
  int32_t ep_e_local = 0;
  int32_t dist_device_id = -1;
  int32_t dist_group_id = 0;
  std::shared_ptr<neutr_dist::DistGroup> dist_group;
  bool ep_graph_safe() const {
    return (ep_size <= 1) || (dist_group && dist_group->gpu_graph_safe());
  }
  int64_t total_experts_bytes_logical = 0;
  bool use_fp16_kv = false;
  bool use_fp8_kv = false;
  bool use_nvfp4_kv = false;
  bool use_batch_fp16_kv = false;
  bool use_batch_fp8_kv = false;
  bool use_batch_nvfp4_kv = false;
  bool use_splitk_attn = false;
  float yarn_factor = 1.0f;
  float orig_max_pos = 262144.0f;
  bool  dynamic_yarn_enabled = false;
  float cur_single_yarn_factor = 1.0f;
  std::vector<float> slot_yarn_factors;
  float batch_spec_min_p = 0.0f;
  int32_t batch_spec_min_k = 0;
  // V11 QSA & V13.1 Spark 100+ tok/s controls (visible to both CUDA & CPU builds; default = 100% lossless NVFP4!)
  bool qsa_enabled = false;
  bool qsa_loaded = false;
  bool mtp_qsa_share_enabled = true;      // Wave V13.3: DFly2 MTP QSA Index Share (STRATA_MTP_QSA_SHARE=0|1, default 1)
  int32_t mtp_qsa_guide_layer = -1;       // Wave V14: Layer-43 QSA guide for long-ctx MTP (STRATA_MTP_QSA_GUIDE_LAYER)
  int32_t mtp_qsa_min_ctx = 65536;        // Wave V14: Only activate MTP QSA above 65536 ctx (eliminates 4K-64K cliff!)
  int32_t mtp_qsa_local_win = 14336;      // Wave V14: Contiguous recent local window for MTP long-ctx attention
  bool batch_qsa_enabled = true;          // Wave V13.3: Batched multi-slot QSA (STRATA_BATCH_QSA=0|1, default 1)
  int32_t suffix_max_k = kMaxVerifyM - 1;
  // Wave V14: Verify Routed-Expert Union Capping + Parseval Shrinkage (STRATA_MOE_UNION_BUDGET=18:64)
  static constexpr int32_t kUnionCandC = 20;
  int32_t moe_union_cap_per_req = 0;      // 0 = OFF; default 18 when W3-QAD loaded
  int32_t moe_union_cap_max = 64;         // Global union cap across batch (default 64)
  int32_t moe_union_keep = 3;             // Minimum per-token protected top experts (V14.4 sweep winner: 18:64 keep=3)
  float   moe_union_beta = -0.25f;        // Parseval/James-Stein renorm shrinkage beta
  bool    block_verify_enabled = true;    // V14.5: Exact Full-K Block Verification (Sun et al., ICLR 2025 Alg. 2, L1<1e-15!)
  bool    v14_mtp_sample_enabled = true;  // STRATA_MTP_SAMPLE=1 (sampled MTP drafting for T>0)
  int32_t v14_default_accept_top_k = 1;   // 1 = exact; 3 = fast relaxed greedy
  float   v14_default_accept_margin = 0.0f; // 0.0 = exact; 2.0 = fast relaxed greedy
  float   v14_default_accept_soft = 0.0f;   // 0.0 = exact; 0.35 = fast relaxed sampled
  float   moe_prune_mass_thresh = 0.0f;   // STRATA_MOE_MASS_THRESH (0.0 = OFF, e.g. 0.90..0.95)
  int32_t moe_prune_min_k = 5;            // STRATA_MOE_MIN_K (default 5)
  int32_t moe_prune_max_k = 0;            // STRATA_MOE_MAX_K (0 = K_exp, e.g. 6..8)
  bool    moe_prune_all_m = false;        // STRATA_MOE_PRUNE_ALL=1 (default: only M <= kMaxVerifyM)
  int32_t moe_sub4_qtype = 0;             // STRATA_MOE_QUANT=i4|q3|q2|nvfp4 (0 = NVFP4)
  bool    hc_nvfp4_enabled = false;       // STRATA_HC_NVFP4=1 (default: Q8_P)
  bool    hip_iu4_enabled = false;        // RDNA 3.5 QuaRot Block-Hadamard INT4 (100.9 TOPS iu4 WMMA; STRATA_HIP_IU4=0 disables)
  static constexpr int32_t kMtpRinRing = 2048;  // Fixed 80 MiB Rin ring buffer (supports 1M+ ctx, replaces 40 GiB linear array!)
  bool    vmm_kv_enabled = false;         // Wave V13.2 vAttention Hardware-MMU Paged KV Pool (auto on >=262K FP8 KV)

  // Resolved global weights
  RawMatrixDesc tok_embd{};
  RawMatrixDesc lm_head{};
  RawMatrixDesc lm_head_w2_draft{};   // Wave V14: Pre-packed W2 98K draft shortlist (280 us + 4.1 us top-16 W3 rescore!)
  uint8_t* d_lm_head_w2_draft = nullptr;
  int32_t* d_lm_head_w2_vmap = nullptr;
  RawMatrixDesc lm_head_mtp_nvfp4{};  // Optional NVFP4 copy of BF16 lm_head used ONLY for MTP drafting (target verify stays exact BF16!)
  uint8_t* d_lm_head_mtp_nvfp4 = nullptr;
  RawMatrixDesc lm_head_mtp_short{};  // V8 Level 1: Optional pruned shortlist draft lm_head (target verify ALWAYS stays exact full lm_head!)
  uint8_t* d_lm_head_mtp_short = nullptr;
  int32_t* d_mtp_draft_vocab_map = nullptr;
  const float* hc_head_norm = nullptr;
  RawMatrixDesc hc_head_down{};
  RawMatrixDesc hc_head_up{};
  const uint8_t* hc_head_up_soa_ptr = nullptr;
#ifdef STRATA_HIP_AMD
  RawMatrixDesc hc_head_down_i4h{};
  RawMatrixDesc hc_head_up_i4h{};
  uint8_t* d_hip_q8_prefill = nullptr;
  size_t   d_hip_q8_prefill_bytes = 0;
  uint8_t* d_hip_q8_prefill_qsa = nullptr;
  size_t   d_hip_q8_prefill_qsa_bytes = 0;
  uint8_t* d_hip_shexp_xq = nullptr;
#endif

  // MTP drafter weights (when cfg.has_mtp == 1)
  bool has_mtp = false;
  const float* mtp_enorm = nullptr;
  const float* mtp_hnorm = nullptr;
  RawMatrixDesc mtp_fc_emb{};   // [H, H] left half of eh_proj
  RawMatrixDesc mtp_fc_hid{};   // [H, H] right half of eh_proj
  const float* mtp_hc_head_norm = nullptr;
  RawMatrixDesc mtp_hc_head_down{};
  RawMatrixDesc mtp_hc_head_up{};
  const uint8_t* mtp_hc_head_up_soa_ptr = nullptr;
#ifdef STRATA_HIP_AMD
  RawMatrixDesc mtp_hc_head_down_i4h{};
  RawMatrixDesc mtp_hc_head_up_i4h{};
#endif
  ResolvedLayer mtp_layer{};
  std::vector<uint8_t> mtp_fc_emb_host;
  std::vector<uint8_t> mtp_fc_hid_host;
  std::vector<uint8_t> mtp_exps_q4_host;  // CPU mode Q4 storage if mtp_quant_q4 == 1

  // Host-RAM OR Zero-Page-Cache NVMe io_uring N-gram / Engram table (0 bytes VRAM!)
  const uint8_t* ple_host_ptr = nullptr;
  int32_t ple_qtype = GGML_IQ4_NL;
  int32_t ple_row_bytes = 0;
  bool ple_io_nvme = false;
  PleNvmeReader ple_nvme;
  std::vector<int32_t> tok_hist;

  // Splines
  FastSplineMeta h_spline_meta[TBL_COUNT];
  std::vector<FastSeg> h_spline_segs;
  std::vector<uint32_t> h_spline_hints;
  std::vector<FastSeg> h_spline_direct;
  FastSplineTables h_tbl{};

  // Strata W-TinyLFU / LRU Hot-Expert Cache (mode 1)
  std::vector<LayerExpertCache> expert_caches;
  std::vector<uint8_t> cpu_cache_pool;
  std::vector<uint8_t> cpu_bypass_pool;
  size_t max_slot_stride = 0;

  // Telemetry accumulators
  float excess[CH_COUNT]{};
  float tail[CH_COUNT]{};

  // CPU state buffers
  std::vector<float> cpu_res_hc;
  std::vector<float> cpu_last_res_hc;  // saved layer-47 output [hc, H] for MTP
  std::vector<std::vector<float>> cpu_mtp_rin_hist;  // [max_context][hc * H] for lazy MTP KV catchup
  std::vector<float> cpu_ple_conv_state;
  std::vector<std::vector<float>> cpu_gdn_conv;
  std::vector<std::vector<float>> cpu_gdn_S;
  std::vector<std::vector<float>> cpu_kv_k;
  std::vector<std::vector<float>> cpu_kv_v;
  std::vector<float> cpu_mtp_kv_k;
  std::vector<float> cpu_mtp_kv_v;
  std::vector<float> cpu_logits;
  int32_t cur_pos = 0;
  int32_t mtp_kv_len = 0;  // number of clean committed KV positions populated in MTP cache
  std::vector<int32_t> mtp_tok_hist;  // committed token sequence [0..pos] for lazy MTP KV catchup
  SuffixAutomatonCache suffix_cache;      // zero-VRAM Host-RAM suffix/n-gram speculative drafter
#if STRATA_ENABLE_DENSE_INT8_ENABLED
  StrataDenseInt8State dense_int8{};      // [W6-C] Opt-in SI8D v1 BF16-matched INT8 dense + lm_head state (default OFF, 0 B)
#endif
  // Portable Hyper-* & Track D Coherence Suite configs/state (CPU + GPU builds; ALL default OFF!)
  strata::hypermoe::HyperMoeConfig        hypermoe_cfg{};              // Hyper-MoE Mode A/B config (default OFF)
  strata::hyperloop::HyperLoopConfig      hyperloop_cfg{};             // Hyper-Loop Bellman/U-Loop/LatentLoop (default OFF)
  strata::hyperlmhead::HyperLmHeadConfig  hyperlmhead_cfg{};           // Hyper-LMHead Tier B config (default OFF)
  strata::coherence::IrBandConfig         qsa_ir_band_cfg{};           // STRATA_QSA_IR_BAND (default OFF)
  strata::coherence::IrSubspaceMask       qsa_ir_mask{};               // Pre-computed QSA partial-RoPE M_IR mask
  strata::coherence::PrTopKConfig         qsa_pr_cfg{};                // STRATA_QSA_PR_TOPK (default OFF)
  strata::coherence::IrBoundaryConfig     qsa_ir_cut_cfg{};            // STRATA_QSA_IR_CUT (default OFF)
  strata::coherence::AttnLockMirrorConfig hyperloop_attn_mon_cfg{};    // STRATA_HYPERLOOP_ATTN_MONITOR (default OFF)
  std::vector<uint8_t>                    slot_attn_escalate;          // Per-slot Mirror/diffuse depth escalation flag
  bool                                    single_attn_escalate = false;
  uint64_t                                attn_lock_hits = 0;
  uint64_t                                attn_mirror_escalations = 0;
  int32_t                                 effective_num_sms = 0;       // [P1-7] Provisioned Green Context SM quota (0 = full device)
  float                                   single_last_top1_prob = 0.5f;// [P1-1] Rolling single-decode confidence for Hyper-Loop Bellman
  float                                   single_last_margin    = 1.0f;
  std::vector<float>                      slot_last_top1_prob;
  std::vector<float>                      slot_last_margin;

  inline void update_slot_confidence(int32_t slot_id, float top1_prob, float margin) {
    if (slot_id < 0 || slot_id >= kMaxBatchSlots) return;
    const size_t si = static_cast<size_t>(slot_id);
    if (si >= slot_last_top1_prob.size()) {
      slot_last_top1_prob.resize(si + 1u, 0.5f);
    }
    if (si >= slot_last_margin.size()) {
      slot_last_margin.resize(si + 1u, 1.0f);
    }
    if (std::isfinite(top1_prob)) {
      slot_last_top1_prob[si] = std::max<float>(0.01f, std::min<float>(0.9999f, top1_prob));
    }
    if (std::isfinite(margin) && margin >= 0.0f) {
      slot_last_margin[si] = margin;
    }
  }

  inline void set_slot_attn_escalate(int32_t slot_id, bool escalate) {
    if (slot_id < 0 || slot_id >= kMaxBatchSlots) return;
    const size_t si = static_cast<size_t>(slot_id);
    if (si >= slot_attn_escalate.size()) {
      slot_attn_escalate.resize(si + 1u, 0u);
    }
    slot_attn_escalate[si] = escalate ? 1u : 0u;
  }

  inline bool slot_needs_attn_escalation(int32_t slot_id) const {
    if (!hyperloop_attn_mon_cfg.enabled || slot_id < 0) return false;
    const size_t si = static_cast<size_t>(slot_id);
    return (si < slot_attn_escalate.size()) && (slot_attn_escalate[si] != 0u);
  }

  inline strata::coherence::AttnLockMirrorVerdict update_slot_attn_monitor(
      int32_t slot_id, const float* block_scores, int32_t n_scores,
      const float* rev_scores = nullptr) {
    strata::coherence::AttnLockMirrorVerdict v{};
    if (!hyperloop_attn_mon_cfg.enabled || !block_scores || n_scores < 2) {
      set_slot_attn_escalate(slot_id, false);
      return v;
    }
    v = strata::coherence::evaluate_attn_lock_mirror(block_scores, n_scores, hyperloop_attn_mon_cfg, rev_scores);
    set_slot_attn_escalate(slot_id, v.should_escalate_depth);
    if (v.is_lock) ++attn_lock_hits;
    if (v.should_escalate_depth) ++attn_mirror_escalations;
    return v;
  }

  inline strata::coherence::AttnLockMirrorVerdict update_single_attn_monitor(
      const float* block_scores, int32_t n_scores, const float* rev_scores = nullptr) {
    strata::coherence::AttnLockMirrorVerdict v{};
    if (!hyperloop_attn_mon_cfg.enabled || !block_scores || n_scores < 2) {
      single_attn_escalate = false;
      return v;
    }
    v = strata::coherence::evaluate_attn_lock_mirror(block_scores, n_scores, hyperloop_attn_mon_cfg, rev_scores);
    single_attn_escalate = v.should_escalate_depth;
    if (v.is_lock) ++attn_lock_hits;
    if (v.should_escalate_depth) ++attn_mirror_escalations;
    return v;
  }

  static inline float qsa_u16_to_f32_host(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f_bits = 0u;
    if (exp == 0u) {
      if (mant == 0u) {
        f_bits = sign;
      } else {
        uint32_t m = mant;
        int32_t e = -14;
        while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
        m &= 0x03FFu;
        f_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
      }
    } else if (exp == 31u) {
      f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
      f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(out));
    return out;
  }

  // [Track D Item #3] Zero-embedder pre-RoPE IR-key semantic boundary detector (opt-in STRATA_QSA_IR_CUT=1).
  inline int32_t detect_ir_boundaries_host(const float* k_pre_rope, int32_t n_toks, int32_t head_dim,
                                           int32_t* out_cut_positions, int32_t max_cuts) const {
    if (!qsa_ir_cut_cfg.enabled || !k_pre_rope || n_toks <= 0 || head_dim <= 0) return 0;
    const int32_t hd = std::min<int32_t>(head_dim, strata::coherence::kMaxIrHeadDim);
#ifdef STRATA_GPU
    const int32_t eff_rd  = std::min<int32_t>(qsa_rotary_dim, hd);
    const int32_t eff_blk = std::max<int32_t>(1, qsa_compress);
#else
    const int32_t eff_rd  = std::min<int32_t>(cfg.rotary_dim, hd);
    const int32_t eff_blk = 4;
#endif
    const strata::coherence::IrSubspaceMask mask = (qsa_ir_mask.head_dim == hd && qsa_ir_mask.n_ir > 0)
        ? qsa_ir_mask
        : strata::coherence::build_ir_rope_mask(hd, eff_rd, eff_blk, cfg.rope_theta);
    const int32_t ir_dim = (mask.n_ir > 0) ? mask.n_ir : hd;
    strata::coherence::IrBoundaryDetector det{};
    det.init(qsa_ir_cut_cfg, ir_dim);
    float k_ir[strata::coherence::kMaxIrHeadDim]{};
    int32_t n_cuts = 0;
    for (int32_t t = 0; t < n_toks; ++t) {
      const float* row = k_pre_rope + static_cast<size_t>(t) * static_cast<size_t>(head_dim);
      int32_t idx = 0;
      for (int32_t d = 0; d < hd; ++d) {
        if (mask.n_ir == 0 || mask.contains(d)) k_ir[idx++] = row[d];
      }
      const auto dec = det.push(k_ir);
      if (dec.cut) {
        if (out_cut_positions != nullptr && n_cuts < max_cuts) out_cut_positions[n_cuts] = t;
        ++n_cuts;
      }
    }
    return n_cuts;
  }

#ifdef STRATA_GPU
  // [LANE-B] Optional SM-partitioned CUDA Green Context helper (STRATA_GREEN_CTX=1)
  StrataGreenCtxHelper green_ctx{};
  cudaStream_t stream = nullptr;       // compute_stream
  cudaStream_t copy_stream = nullptr;  // async PCIe DMA stream for Strata overlap!
  cudaStream_t df2_proj_stream = nullptr;     // Phase 3: dedicated overlap stream for DFlash2 fc+5x(wk,wv)
  cudaEvent_t  ev_df2_tap_ready = nullptr;
  cudaEvent_t  ev_df2_preproj_done = nullptr;
  cudaEvent_t  ev_df2_ovl_done = nullptr;
  bool         defer_df2_ovl_wait = false;
  bool         df2_preproj_wait_pending = false;
  bool         df2_ovl_wait_pending = false;
  cublasHandle_t cublas = nullptr;     // FP16 Tensor Core prefill handle (M >= 8)
  cublasLtHandle_t cublas_lt = nullptr;// Wave V13.4 FP8 E4M3 Tensor Core prefill handle (M >= 256)
  void* d_cublas_ws = nullptr;         // 32 MiB pre-allocated cuBLAS/cuBLASLt workspace
  static constexpr int kMaxOverlapEvents = 64;
  cudaEvent_t ev_router_done = nullptr;
  cudaEvent_t ev_sel_d2h_done = nullptr;
  cudaEvent_t ev_miss_dma_done = nullptr;
  cudaEvent_t ev_router_done_l[kMaxOverlapEvents]{};
  cudaEvent_t ev_miss_dma_done_l[kMaxOverlapEvents]{};
  cudaEvent_t ev_gdn_fork_l[kMaxOverlapEvents]{};
  cudaEvent_t ev_gdn_ba_l[kMaxOverlapEvents]{};
  cudaEvent_t ev_gdn_z_l[kMaxOverlapEvents]{};
  cudaEvent_t ev_miss_dma_k[16]{};
#ifndef STRATA_HIP_AMD
  // Hybrid GPU-hot + CPU-cold MoE overlap (NEUTR_CPU_MOE=1 default when exec_mode==1 && pinned cold arena)
  cudaStream_t promo_stream = nullptr;
  cudaEvent_t ev_promo_done_l[kMaxOverlapEvents]{};
  static constexpr int kMaxCpuPromoPerLayer = 4;
  struct PendingCpuPromo {
    int32_t count = 0;
    int32_t slots[kMaxCpuPromoPerLayer]{};
    int32_t eids[kMaxCpuPromoPerLayer]{};
  };
  PendingCpuPromo cpu_promo_pending[kMaxOverlapEvents]{};
  bool cpu_moe_enabled = false;
  int32_t cpu_moe_max_m = 32;
  int32_t cpu_moe_cap_m = 0;
  int32_t cpu_moe_promo_cap = 1;
  float* h_sel_weights_pinned = nullptr;    // [cpu_moe_cap_m * 16]
  float* h_cpu_moe_x_pinned = nullptr;      // [cpu_moe_cap_m * H]
  float* h_cpu_moe_out_pinned = nullptr;    // [cpu_moe_cap_m * H]
  uint8_t* h_cpu_miss_mask_pinned = nullptr;// [cpu_moe_cap_m * 16]
  float* d_cpu_moe_out = nullptr;           // [cpu_moe_cap_m * H]
  uint8_t* d_cpu_miss_mask = nullptr;       // [cpu_moe_cap_m * 16]
#if STRATA_HAS_Q38_CPU_MOE
  neutr_cpu_moe::CpuMoePool cpu_moe_pool{};
  std::vector<neutr_cpu_moe::CpuMoeJob> cpu_moe_jobs;
#endif
#endif

  uint8_t* d_backbone = nullptr;
  std::unique_ptr<StrataVmmSlab> vmm_backbone_slab;
  uint8_t* d_hc_up_soa = nullptr;
  uint8_t* d_hc_down_mma = nullptr;
  uint8_t* d_hc_up_mma = nullptr;
  uint8_t* d_router_bf16_pool = nullptr;
  int64_t* d_experts_p6_off = nullptr;
  float* d_moe_down_input_scales = nullptr;
#ifdef STRATA_HIP_AMD
  uint8_t* d_hip_hc_i4h = nullptr;
  size_t d_hip_hc_i4h_bytes = 0;
  uint8_t* d_hip_router_q8 = nullptr;
  size_t d_hip_router_q8_bytes = 0;
  uint8_t* d_hip_router_i4h = nullptr;
  size_t d_hip_router_i4h_bytes = 0;
#endif
  uint8_t* d_experts = nullptr;        // full experts in mode 0, OR Strata cache pool in mode 1
  std::unique_ptr<StrataVmmSlab> vmm_experts_slab;
  uint8_t* d_experts_p6_meta = nullptr; // Wave 2E: per-expert Planar-P6 (s2, base_off) metadata (~160 KiB)
  uint8_t* d_bypass_pool = nullptr;    // mode 1 cold-bypass scratch pool [kMaxBypassSlots * max_slot_stride]
  uint8_t* d_mtp_weights = nullptr;    // MTP layer 48 weights (when has_mtp == 1)
  std::unique_ptr<StrataVmmSlab> vmm_mtp_weights_slab;
  float*   d_single_last_res_hc = nullptr;  // [hc_dim] (~64 KiB) cached final hidden state for zero-layer resume
  size_t d_backbone_bytes = 0;
  size_t d_experts_bytes = 0;
  size_t d_bypass_bytes = 0;
  size_t d_mtp_bytes = 0;

  bool alloc_vmm_weight_slab(std::unique_ptr<StrataVmmSlab>& slab, uint8_t*& ptr, size_t bytes, cudaStream_t s = nullptr) {
    free_vmm_weight_slab(slab, ptr);
    if (bytes == 0) return true;
    int dev = (dist_device_id >= 0) ? dist_device_id : 0;
    if (dist_device_id < 0) (void)cudaGetDevice(&dev);
    auto cand = std::make_unique<StrataVmmSlab>();
    if (cand->init(dev, bytes, s)) {
      ptr = cand->ptr<uint8_t>();
      slab = std::move(cand);
      return true;
    }
    return (cudaMalloc(&ptr, bytes) == cudaSuccess && ptr != nullptr);
  }

  static void free_vmm_weight_slab(std::unique_ptr<StrataVmmSlab>& slab, uint8_t*& ptr) {
    if (slab && slab->active()) {
      slab->destroy();
      slab.reset();
      ptr = nullptr;
    } else {
      slab.reset();
      if (ptr) {
        cudaFree(ptr);
        ptr = nullptr;
      }
    }
  }

  FastSplineMeta* d_spline_meta = nullptr;
  uint8_t* d_spline_buf = nullptr;
  size_t d_spline_bytes = 0;
  size_t persisting_l2_max = 0;
  StrataL2PinManager l2_pin{};
  __nv_bfloat16* d_gdn_S_slab = nullptr;
  size_t d_gdn_S_slab_bytes = 0;
  FastSeg* d_spline_direct = nullptr;
  FastSeg* d_spline_segs = nullptr;
  uint32_t* d_spline_hints = nullptr;
  void* d_spline_bl_l1 = nullptr;
  void* d_spline_flat_l1 = nullptr;
  FastSplineTables d_tbl{};

  // Contiguous device activation + state arena
  uint8_t* d_state_buf = nullptr;
  size_t d_state_bytes = 0;

  // Multi-token activation buffers [kMaxPrefillChunk, ...]
  float* d_emb = nullptr;
  float* d_res_hc = nullptr;
  float* d_xn = nullptr;
  float* d_hc_lo = nullptr;
  float* d_hc_gate = nullptr;
  float* d_mixed = nullptr;
  float* d_inject = nullptr;
  float* d_inject_alt = nullptr;
  __nv_bfloat16* d_res_hc_bf16 = nullptr;
  float* d_ple_emb = nullptr;
  float* d_ple_k = nullptr;
  float* d_ple_v = nullptr;
  float* d_ple_kn = nullptr;
  float* d_ple_qn = nullptr;
  float* d_ple_gated = nullptr;
  float* d_ple_normc = nullptr;
  float* d_ple_conv_state = nullptr;

  float* d_qkv = nullptr;
  float* d_qkv_act = nullptr;
  float* d_z = nullptr;
  float* d_beta = nullptr;
  float* d_alpha = nullptr;
  float* d_gdn_raw = nullptr;
  float* d_gdn_out = nullptr;
  float* d_block_out = nullptr;

  float* d_attn_qfull = nullptr;
  float* d_attn_qrot = nullptr;
  float* d_attn_k = nullptr;
  float* d_attn_v = nullptr;
  float* d_attn_scores = nullptr;
  float* d_attn_ctx = nullptr;

  float* d_router_logits = nullptr;
  int32_t* d_sel_ids = nullptr;          // [kMaxPrefillChunk * K_exp]
  float* d_sel_weights = nullptr;        // [kMaxPrefillChunk * K_exp]
  float* d_moe_act_f32 = nullptr;        // [kMaxPrefillChunk * K_exp * moe_inter] (3.28 MiB!)
  float* d_moe_down_tmp = nullptr;       // [kMaxPrefillChunk * K_exp * H]
  size_t moe_down_tmp_bytes = 0;
  float* d_shexp_out = nullptr;          // [kMaxPrefillChunk * H]
  float* d_shexp_g = nullptr;            // [kMaxPrefillChunk * shexp_inter] (for M >= 8 cuBLAS prefill)
  float* d_shexp_u = nullptr;            // [kMaxPrefillChunk * shexp_inter] (for M >= 8 cuBLAS prefill)
  float* d_shexp_gate_s = nullptr;       // [kMaxPrefillChunk]
  float* d_logits = nullptr;             // [kMaxVerifyM * vocab]
  __half* d_fp16_w = nullptr;            // [kMaxFp16WeightElems] (72 MiB Tensor Core prefill scratch)
  __half* d_fp16_x = nullptr;            // [512 * 1024] (1 MiB Tensor Core prefill activation scratch)
  uint32_t* d_coop_cnt = nullptr;        // [256] zero-init cooperative last-CTA counters (160..191 = Split-K16 HC down)
  float* d_hc_comb_sq = nullptr;         // [4 * 16] deterministic partial sq scratch for widened M=1 HC combine (P4c)
  float* d_hc_down_tmp = nullptr;        // [16*256*16 + 16*8*16] non-atomic KS=16 HC down + inj scratch
  uint32_t* d_hc_down_cnt = nullptr;     // [33 * 32] 128B-padded zero-init self-resetting Split-K16 HC down counters
  uint32_t* d_gdn_ng_cnt = nullptr;      // [kMaxBatchSlots * Hv] zero-init self-resetting counters for fused w16c norm+gate
  uint32_t* d_b32_gu_done = nullptr;     // [2 * 2 * b32_gu_done_stride] ping-pong (gu_done, dn_ack) self-resetting
  int32_t b32_gu_done_stride = 0;
  uint8_t* d_b32_all_raw_bo = nullptr;   // [>=512] 0xFFu sentinel array for raw GU layers on r32<MIXED_P6=true>

  // Q8_1 activation buffers (1-byte single-dp4a integer-accumulated!)
  Q8_1Mat q_xn{};        // [kMaxPrefillChunk, hc * H]
  Q8_1Mat q_hc_lo{};     // [kMaxPrefillChunk, hc_lr]
  Q8_1Mat q_mixed{};     // [kMaxPrefillChunk, H]
  Q8_1Mat q_ple_emb{};   // [kMaxPrefillChunk, ple_dim]
  Q8_1Mat q_gdn_out{};   // [kMaxPrefillChunk, Hv * dv]
  Q8_1Mat q_attn_ctx{};  // [kMaxPrefillChunk, Hq * hd]
  Q8_1Mat q_moe_act{};   // [kMaxPrefillChunk * K_exp, moe_inter]
  Q8_1Mat q_shexp_act{}; // [kMaxPrefillChunk, shexp_inter]

  // Native Blackwell NVFP4 / W3 activation buffers
  bool has_nvfp4 = false;
  bool has_actual_nvfp4 = false;        // True iff >= 1 matrix is literally GGML_NVFP4
  bool has_trunk_nvfp4 = false;         // True iff >= 1 trunk/MoE/LM matrix (excl. PLE & MTP) is GGML_NVFP4
  bool has_w3 = false;                  // Wave V14: True iff >= 1 matrix is GGML_W3 / GGML_W2 / GGML_W3_MTP
  bool has_blackwell_fp4_tc = false;    // Phase-0 non-Blackwell guard: false on non-sm_12x GPUs
  bool all_mixed_nvfp4 = false;
  bool all_trunk_mixed_nvfp4 = false;   // [W7-A] True iff 40-layer dense trunk is NVFP4 (independent of lm_head qtype!)
  int32_t nvfp4_mma_min_m = 160;        // MoE NVFP4 MMA threshold (M>=160 prefill; M<=159 stays on W4A16 cp2_direct+f16_mma!)
  int32_t dense_nvfp4_mma_min_m = 160;  // Dense NVFP4 native sm_121a FP4 MMA threshold for verify/non-prefill
  int32_t prefill_dense_nv_min_m = 64;  // V12.8 Short-prompt prefill dense NVFP4 MMA & prefill HC threshold (M>=64 prefill ONLY; keeps MoE at >=160!)
  bool v128_moe_atomic_m1 = false;      // V12.8.1 Deterministic mode==1 MoE Down via L2-resident d_moe_down_tmp by default (STRATA_MOE_ATOMIC_M1=1 enables atomicAdd)
  bool v128_cond_mtp_early_exit = true; // V12.8 On-device CUDA Conditional Graph (cudaGraphCondTypeWhile) early exit in batched MTP chain (STRATA_BATCH_MTP_COND=0 disables)
  int32_t moe_f16_min_cnt = 5;          // Hot-expert threshold for W4A16 FP16-MMA in moe_prefill_mode == 1 (BM=1..5 single-pass cp2_direct!)
  bool moe_hybrid_fp4 = false;          // Optional Blackwell hybrid hot-expert (cnt>=5) native FP4xFP4 MMA for M=12..95
  NVFP4Mat nv_mixed{};
  NVFP4Mat nv_ple_emb{};
  NVFP4Mat nv_gdn_out{};
  NVFP4Mat nv_attn_ctx{};
  NVFP4Mat nv_moe_act{};
  NVFP4Mat nv_shexp_act{};
  NVFP4Mat nv_mtp_en{};
  NVFP4Mat nv_mtp_hn{};

  // Double-buffered Grouped MoE GPU metadata (slot 0 = hits, slot 1 = miss wave -> ZERO race!)
  int32_t* d_n_unique[2]{};
  int32_t* d_grp_eid[2]{};
  int32_t* d_grp_off[2]{};
  int32_t* d_grp_cnt[2]{};
  int32_t* d_sorted_entry[2]{};
  size_t grp_meta_stride = 0;

  // Step params / argmax / telemetry
  int32_t* d_step_toks = nullptr;        // [kMaxPrefillChunk]
  int32_t* d_step_pos = nullptr;         // [1]
  float* d_yarn_factor = nullptr;        // [1] single-seq dynamic YaRN factor (CUDA-graph safe!)
  float* h_yarn_pinned = nullptr;        // [1] pinned host scalar
  float* d_b_yarn_factor = nullptr;      // [cap] per-slot dynamic YaRN factors (mixed-tier batching!)
  float* h_b_yarn_pinned = nullptr;      // [cap] pinned host array
  float* d_single_loop_cd_omega = nullptr;        // [1] single-seq LoopCD-Hidden omega (CUDA-graph safe!)
  float* h_single_loop_cd_omega_pinned = nullptr; // [1] pinned host scalar
  float* d_b_loop_cd_omega = nullptr;             // [cap] per-slot LoopCD-Hidden omega
  float* h_b_loop_cd_omega_pinned = nullptr;      // [cap] pinned host array
  int32_t* d_next_toks = nullptr;        // [kMaxVerifyM]
  float* d_argmax_val = nullptr;         // [kMaxBatchVerM * kArgmaxBlocks]
  int32_t* d_argmax_idx = nullptr;       // [kMaxBatchVerM * kArgmaxBlocks]
  float* d_argmax_val2 = nullptr;        // [kMaxVerifyM * kArgmaxBlocks] (top-2 for V8 Level-4 tree)
  int32_t* d_argmax_idx2 = nullptr;      // [kMaxVerifyM * kArgmaxBlocks]
  float* d_top1_prob = nullptr;          // [1]
  float* d_excess = nullptr;
  float* d_tail = nullptr;

  // Device arrays for Strata slot pointers (double-buffered: 2 * 3 * 512) & hit/miss subsets
  const uint8_t** d_slot_gate_ptrs = nullptr;
  int32_t* d_sub_k = nullptr;            // [32]: hit_k followed by miss_k

  // Per-layer persistent state pointers (GDN S stored in BF16 -> 2x bandwidth, exact FP32 compute!)
  std::vector<float*> d_gdn_conv;
  std::vector<__nv_bfloat16*> d_gdn_S;
  std::vector<float*> d_kv_k;
  std::vector<float*> d_kv_v;
  std::vector<__half*> d_kv_k_h;
  std::vector<__half*> d_kv_v_h;
  std::vector<uint8_t*> d_kv_k_f8;
  std::vector<uint8_t*> d_kv_v_f8;
  std::vector<uint8_t*> d_kv_ksc_f4;
  std::vector<uint8_t*> d_kv_vsc_f4;
  std::vector<float*> d_kv_ks_f8;
  std::vector<float*> d_kv_vs_f8;
  float* d_splitk_ml = nullptr;          // [kMaxBatchVerM * Hq * kStrataSplitK * 2]
  float* d_splitk_o = nullptr;           // [kMaxBatchVerM * Hq * kStrataSplitK * hd]

  // MTP persistent state + exact rollback buffers (allocated only when has_mtp == 1)
  float* d_mtp_kv_k = nullptr;           // [max_ctx, Hkv, hd] (FP32 when !use_fp16_kv && !use_fp8_kv && !use_nvfp4_kv)
  float* d_mtp_kv_v = nullptr;           // [max_ctx, Hkv, hd]
  __half* d_mtp_kv_k_h = nullptr;        // [max_ctx, Hkv, hd] (FP16 when use_fp16_kv)
  __half* d_mtp_kv_v_h = nullptr;
  uint8_t* d_mtp_kv_k_f8 = nullptr;      // [max_ctx, Hkv, hd] (FP8) or [max_ctx, Hkv, hd/2] (NVFP4)
  uint8_t* d_mtp_kv_v_f8 = nullptr;
  uint8_t* d_mtp_kv_ksc_f4 = nullptr;    // [max_ctx, Hkv, hd/16] (NVFP4 E4M3 block scales)
  uint8_t* d_mtp_kv_vsc_f4 = nullptr;
  float* d_mtp_kv_ks_f8 = nullptr;       // [max_ctx, Hkv]
  float* d_mtp_kv_vs_f8 = nullptr;
  float* d_mtp_rin = nullptr;            // [kMaxPrefillChunk, hc, H] (saved target layer-47 output!)
  float* d_mtp_rin_hist = nullptr;       // [max_ctx, hc, H] (~20 MB: enables 0-cost suffix rounds + lazy MTP KV catchup!)
  float* d_mtp_en = nullptr;             // [kMaxPrefillChunk, H]
  float* d_mtp_e2 = nullptr;             // [kMaxPrefillChunk, H]
  float* d_mtp_hn = nullptr;             // [kMaxPrefillChunk, hc, H]
  float* d_mtp_h2 = nullptr;             // [kMaxPrefillChunk, hc, H]
  float* d_mtp_r = nullptr;              // [kMaxPrefillChunk, hc, H]
  Q8_1Mat q_mtp_en{};                    // [kMaxPrefillChunk, H]
  Q8_1Mat q_mtp_hn{};                    // [kMaxPrefillChunk * hc, H]
  int32_t* d_mtp_toks = nullptr;         // [kMaxPrefillChunk]
  int32_t* d_mtp_pos = nullptr;          // [1]
  int32_t* d_mtp_draft_tok = nullptr;    // [kMaxVerifyM]
  int32_t* d_mtp_draft_tok2 = nullptr;   // [kMaxVerifyM] (top-2 alt draft for V8 Level-4 tree)
  int32_t* d_mtp_draft_buf = nullptr;    // [kMaxBatchVerM] (fused K-step chain output buffer)
  float* d_mtp_draft_prob = nullptr;     // [kMaxBatchVerM] (V12 per-step top-1 prob buffer for ragged batched MTP)
  float* d_mtp_r0_bak = nullptr;         // [hc * H] (saved post-step-0 MTP hidden state for Level-4 K_alt=2)

  // Exact speculative rollback snapshots (allocated when has_mtp == 1, or verify_custom used)
  __nv_bfloat16* d_gdn_S_bak = nullptr;  // [n_linear * Hv * dk * dv] BF16 (~115 MB)
  float* d_gdn_conv_bak = nullptr;       // [n_linear * conv_dim * (K-1)] (~3.5 MB)
  float* d_ple_conv_bak = nullptr;       // [hc * H * hist] (~0.37 MB)
  float* d_ver_ple_normc = nullptr;      // [kMaxVerifyM * hc * H]
  float* d_ver_qkv = nullptr;            // [n_linear * kMaxVerifyM * conv_dim]
  float* d_ver_qkv_act = nullptr;        // [n_linear * kMaxVerifyM * conv_dim]
  float* d_ver_beta = nullptr;           // [n_linear * kMaxVerifyM * Hv]
  float* d_ver_alpha = nullptr;          // [n_linear * kMaxVerifyM * Hv]

  // Pinned host staging buffers
  float* h_ple_emb_pinned = nullptr;     // [kMaxPrefillChunk * ple_dim]
  float* h_ple_emb_pinned_next = nullptr; // [kMaxPrefillChunk * ple_dim] double-buffer for async prefill PLE overlap!

  // V11 Chunked WY64 Tensor-Core GDN scratch (lazy-allocated on first M>=64 prefill, ~114 MB)
  bool gdn_wy64_enabled = true;
  bool v123_gdn_tc_enabled = true;
  bool v124_prefill_enabled = true;     // V12.4 prefill wins (dual GDN, Q64 attn, BF16 FFN mixed, fused shexp, contig MoE+slab2)
  bool v124_verify_m8_mode1 = false;    // Opt-in via STRATA_VERIFY_M8_MODE1=1 (FP16 MoE at M=8; default false = 100% FP32 exact parity!)
  bool v125_fused_moe_nv = true;        // V12.5 direct NVFP4 epilogue in MoE & shexp gate+up (eliminates 4 GB act_h round-trip!)
  bool v125_fused_hc_up = true;         // V12.5c SMEM-weight-resident 2-CTA/SM zero-d_gate_h fused INT8 TC Q8_P HC_UP + SMEM sigmoid + collapse + NVFP4!
  bool v125_hc_s8_mma = false;          // Opt-in INT8 TC Q8_P HC for M=12..128 (default false: W8A16 FP16 HC gives ~92% parity & higher tok/s!)
  int32_t v125_moe_grp_tile = 64;       // V12.5 tunable MoE prefill group tile (STRATA_MOE_GRP_TILE; 0 = no split)
  bool moe_grp_tile_explicit = false;   // true when STRATA_MOE_GRP_TILE explicitly set
  bool v134_fp8_prefill = true;         // Wave V13.4 native FP8 HC + FP8 FlashPrefill (STRATA_V134_FP8_PREFILL=0 disables)
  bool v134_qsa_grp10 = true;           // Wave V13.4-B Group-10 Shared-Top512 FP8 QSA Prefill (STRATA_V134_QSA_GRP10=0 disables)
  int32_t v135_lt_mask = 0x1F;          // Wave V13.5 Native Blackwell cublasLt NVFP4 dense prefill bitmask (bit0=GDN_QKVZ,1=GDN_OUT,2=ATT_QKV_BF16,3=ATT_O_DEVS2,4=SHEXP_BF16)
  DFlash2State df2{};
  // [LANE-C] 2C+2E: Optional Layer-20 compaction probe (<2 MB, default OFF) + W2 env override
  L20CompactProbe l20_probe{};
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
  strata::mix1::StrataMix1MoePack mix1_moe_pack{};       // [M9-B1] Opt-in STRATA_MOE_MIX1
  strata::mix1::Mix1TcPrefillWorkspace mix1_tc_ws{};     // [Galaxy G4.1a] MIX1 TC Prefill scratch
  strata::locality_domain::ProcessSmQuotaPartitioner sm_quota_partitioner{};
#if STRATA_ENABLE_GREEN_CTX_ENABLED
  strata::green_ctx::GreenCtxPartitioner galaxy_green_ctx{}; // [Galaxy G1.3] CUDA 13.0 SM partitioner
#endif
#if STRATA_ENABLE_C2C_ZEROCOPY_ENABLED
  strata::c2c::C2CCaps c2c_caps{};                       // [Galaxy G1.4] NVLink-C2C coherent memory caps
  bool c2c_zc_on = false;                                // [Galaxy G1.4] Opt-in STRATA_C2C_ZEROCOPY=1
#endif
  strata::sbm::StrataSharedBasisMoePack sbm_pack{};      // [M9-B2] Opt-in STRATA_SBM_MOE
  strata::sbm::SbmWorkspace sbm_ws{};                    // [M9-B2]
  float* moe_hess_d_gu = nullptr;                        // [Wave 11 / H4] transient [L, H, H]
  float* moe_hess_d_dn = nullptr;                        // [Wave 11 / H4] transient [L, I, I]
#endif
#ifdef STRATA_GPU
  strata::lm_cert::LmHeadCertSketch lm_cert_sketch{};    // [Galaxy G1.2] Opt-in STRATA_LM_CERT_SKIP=1
  uint64_t lm_cert_calls = 0;                            // [Galaxy G1.2] Live certified lm_head skip telemetry
  uint64_t lm_cert_skips = 0;
  strata::hyperdrive::HyperdriveSparsityConfig hd_sparsity{};          // [Wave 11 / H2]
  strata::hyperdrive::HyperdriveSparsityTelemetry* d_hd_sparsity_tel = nullptr;
  strata::hyperdrive::TargetLmHeadShortlist target_lm_shortlist{};     // [Wave 11 / H3 + Wave 12 / W12-A]
  RawMatrixDesc lm_head_target_short{};                                // [Wave 11 / H3]
  cudaGraph_t  hd_short_fb_root_g     = nullptr;                       // [Wave 12 / W12-A] transient root graph during capture
  cudaStream_t hd_short_fb_cap_stream = nullptr;                       // [Wave 12 / W12-A] dedicated idle stream for IF-body capture
  bool         sdl_aql_capturing      = false;                         // [Wave 16] guard against D2H sync while HIP AQL ring paused
  struct HdShortFbGraphGuard {
    Qwen38Engine& E;
    cudaGraph_t prev;
    HdShortFbGraphGuard(Qwen38Engine& eng, cudaGraph_t root_g)
        : E(eng), prev(eng.hd_short_fb_root_g) {
      E.hd_short_fb_root_g = root_g;
    }
    ~HdShortFbGraphGuard() { E.hd_short_fb_root_g = prev; }
  };
  strata::hyperdrive::HyperdriveSpecRuntime hd_spec_rt{};              // [Wave 11 / H1]
  strata::hyperlmhead::HyperLmHeadRuntime hyperlmhead_rt{};            // Hyper-LMHead Tier B ancestral guard
  uint16_t*                               h_qsa_mon_u16 = nullptr;     // Pinned host slice [kMaxBatchSlots * kMaxMonitorBlocks], 0 B when OFF!
  static_assert(kGdnMaxPendS == strata::hypermoe::kHyperMoeGdnMaxPendS,
                "kGdnMaxPendS must match Hyper-MoE kHyperMoeGdnMaxPendS (32)");
  static_assert(GGML_NVFP4 == strata::hypermoe::kHmQtypeNvfp4 &&
                GGML_Q3_32 == strata::hypermoe::kHmQtypeQ3_32 &&
                GGML_Q2_16 == strata::hypermoe::kHmQtypeQ2_16 &&
                GGML_I4_H  == strata::hypermoe::kHmQtypeI4_H  &&
                GGML_Q3_H  == strata::hypermoe::kHmQtypeQ3_H  &&
                GGML_Q2_H  == strata::hypermoe::kHmQtypeQ2_H,
                "Hyper-MoE qtype table must match GGML enum values");

  inline bool compute_ir_boundary_rho_gpu(const __half* d_k_pre_rope, int32_t n_toks,
                                          int32_t head_dim, float* d_out_rho) const {
    if (!qsa_ir_cut_cfg.enabled || !d_k_pre_rope || !d_out_rho || n_toks <= 0 || head_dim <= 0) return false;
    const int32_t hd = std::min<int32_t>(head_dim, strata::coherence::kMaxIrHeadDim);
    const strata::coherence::IrSubspaceMask mask = (qsa_ir_mask.head_dim == hd && qsa_ir_mask.n_ir > 0)
        ? qsa_ir_mask
        : strata::coherence::build_ir_rope_mask(hd, std::min<int32_t>(qsa_rotary_dim, hd),
                                                std::max<int32_t>(1, qsa_compress), cfg.rope_theta);
    strata::coherence::k_ir_key_window_cosine_fp16<<<static_cast<unsigned>(n_toks), 128, 0, stream>>>(
        d_k_pre_rope, n_toks, hd, qsa_ir_cut_cfg.window_w, mask, d_out_rho);
    return true;
  }
#endif

  inline int32_t single_active_loop_banks() const {
#ifdef STRATA_GPU
    if (!loop_pack.loaded) return 0;
    const int32_t T = (cur_single_loop_passes > 1) ? loop_pack.clamp_passes(cur_single_loop_passes) : 1;
    return std::min<int32_t>(std::max<int32_t>(0, T - 1), loop_pack.num_state_slots());
#else
    return 0;
#endif
  }

  inline int32_t slot_active_loop_banks(int32_t slot_id) const {
#ifdef STRATA_GPU
    if (!loop_pack.loaded) return 0;
    const int32_t T = get_slot_loop_passes(slot_id);
    return std::min<int32_t>(std::max<int32_t>(0, T - 1), loop_pack.num_state_slots());
#else
    (void)slot_id;
    return 0;
#endif
  }

  inline int32_t select_hyperloop_slot_passes(int32_t slot_id, float top1_prob, float margin,
                                              int32_t base_T_override = 0) const {
#ifdef STRATA_GPU
    const int32_t base_T = (base_T_override > 0)
        ? loop_pack.clamp_passes(base_T_override)
        : get_slot_loop_passes(slot_id);
    if (!hyperloop_cfg.enabled || !loop_pack.loaded || base_T <= 1) return base_T;
    // [P0-1] Never down-shift horizon when base_T exceeds trained_max_passes or hyperloop_cfg.max_T:
    // return base_T unchanged so decode stays 100% horizon-consistent with prefill!
    if (base_T > loop_pack.trained_max_passes || base_T > hyperloop_cfg.max_T) return base_T;
    // [Track D Item #4] Attention Lock vs. Mirror monitor overrides complacent high p1 -> full base_T!
    const bool attn_esc = hyperloop_attn_mon_cfg.enabled &&
        ((slot_id < 0) ? single_attn_escalate : slot_needs_attn_escalation(slot_id));
    if (attn_esc) return base_T;
    const int32_t n_slots = loop_pack.num_state_slots();
    const strata::hyperloop::ULoopSafetyCaps u_caps{
        /*kv_gdn_hole_free_bank=*/(n_slots == 0),
        /*anchor_manifold_aligned=*/(hyperloop_cfg.uloop_enabled && loop_pack.loaded)};
    const int32_t chosen = strata::hyperloop::select_bellman_in_horizon_depth(
        base_T, top1_prob, margin, hyperloop_cfg, loop_pack.trained_max_passes,
        loop_pack.core_start, loop_pack.core_end, cfg.n_experts_used,
        nullptr, n_slots, u_caps, false);
    return loop_pack.clamp_passes(chosen);
#else
    (void)slot_id; (void)top1_prob; (void)margin; (void)base_T_override;
    return 1;
#endif
  }

  // [NEW-P0-2] Explicit single-sequence loop pass resolver used by cuda_step and cuda_verify_custom
  // (NOT prefill, which always runs full base_T) so callers allocate scratch_cap_m and snapshot/rollback
  // for the EXACT eff_loop_T passed to enqueue_cuda_forward_batch(..., loop_T_override).
  inline int32_t resolve_single_loop_passes() const {
#ifdef STRATA_GPU
    if (!loop_pack.loaded) return 1;
    if (hyperloop_cfg.enabled && cur_single_loop_passes > 1) {
      return select_hyperloop_slot_passes(-1, single_last_top1_prob, single_last_margin, cur_single_loop_passes);
    }
    return (cur_single_loop_passes > 1) ? loop_pack.clamp_passes(cur_single_loop_passes) : 1;
#else
    return 1;
#endif
  }
  inline int32_t select_hyperloop_batch_passes(int32_t slot_id, const float* top1_probs,
                                               const float* margins, int32_t M,
                                               const int32_t* slot_ids = nullptr) const {
#ifdef STRATA_GPU
    const int32_t base_T = get_slot_loop_passes(slot_id);
    if (!hyperloop_cfg.enabled || !loop_pack.loaded || base_T <= 1) return base_T;
    // [P0-1] Never down-shift horizon when base_T exceeds trained_max_passes or hyperloop_cfg.max_T!
    if (base_T > loop_pack.trained_max_passes || base_T > hyperloop_cfg.max_T) return base_T;
    // [Track D Item #4] Lockstep Mirror escalation: if ANY active slot flags Mirror/diffuse drift -> full base_T!
    if (hyperloop_attn_mon_cfg.enabled) {
      if (slot_ids != nullptr && M > 0) {
        for (int32_t b = 0; b < M; ++b) {
          if (slot_needs_attn_escalation(slot_ids[b])) return base_T;
        }
      } else if (slot_needs_attn_escalation(slot_id)) {
        return base_T;
      }
    }
    const int32_t n_slots = loop_pack.num_state_slots();
    const strata::hyperloop::ULoopSafetyCaps u_caps{
        /*kv_gdn_hole_free_bank=*/(n_slots == 0),
        /*anchor_manifold_aligned=*/(hyperloop_cfg.uloop_enabled && loop_pack.loaded)};
    const int32_t chosen = strata::hyperloop::select_bellman_in_horizon_depth_batch(
        base_T, top1_probs, margins, M, hyperloop_cfg, loop_pack.trained_max_passes,
        loop_pack.core_start, loop_pack.core_end, cfg.n_experts_used,
        n_slots, u_caps, false);
    return loop_pack.clamp_passes(chosen);
#else
    (void)slot_id; (void)top1_probs; (void)margins; (void)M; (void)slot_ids;
    return 1;
#endif
  }
  // [Q1/Q2] Cached Hyperdrive & Orbital telemetry snapshots refreshed ONLY on the GPU scheduler thread
  // outside CUDA Graph capture so HTTP /health never calls cudaStreamSynchronize(stream) on worker threads.
  mutable std::mutex hd_stats_mu;
  StrataHyperdriveCStats cached_hd_stats{};
  bool cached_hd_stats_valid = false;

  void refresh_hyperdrive_stats_on_gpu_thread() {
    StrataHyperdriveCStats snap{};
    snap.avg_k_eff = static_cast<double>(std::max<int32_t>(1, cfg.n_experts_used));
#ifdef STRATA_GPU
    if (cfg.use_cuda && stream != nullptr) {
      if (is_stream_capturing(stream)) {
        return;
      }
      const bool spec_active =
          (hd_spec_rt.cfg.is_lenient_active() || hd_spec_rt.cfg.is_trust_burst_active());
      if (spec_active && hd_spec_rt.d_tel != nullptr) {
        strata::hyperdrive::HyperdriveSpecTelemetry spec_tel{};
        if (hd_spec_rt.fetch_telemetry(&spec_tel, stream) == cudaSuccess) {
          snap.lenient_accepts  = spec_tel.lenient_accepts;
          snap.exact_accepts    = spec_tel.exact_accepts;
          snap.mean_lenient_nll = spec_tel.mean_lenient_nll();
        }
      }
      snap.lenient_eps = hd_spec_rt.cfg.is_lenient_active() ? hd_spec_rt.cfg.lenient_eps : 0.0f;

      if (hd_sparsity.any_active() && d_hd_sparsity_tel != nullptr) {
        strata::hyperdrive::HyperdriveSparsityTelemetry sp_tel{};
        if (cudaMemcpyAsync(&sp_tel, d_hd_sparsity_tel, sizeof(sp_tel), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
            cudaStreamSynchronize(stream) == cudaSuccess && sp_tel.total_tokens > 0ULL) {
          snap.avg_k_eff = sp_tel.avg_k_eff();
        }
      }
      snap.skipped_moe_layers = strata::hyperdrive::popcount_u64(hd_sparsity.moe_skip_mask);
      snap.shortlist_vocab    = target_lm_shortlist.active ? target_lm_shortlist.v_short : 0;
      if (target_lm_shortlist.active) {
        const auto sl_tel = target_lm_shortlist.fetch_telemetry(stream);
        snap.shortlist_fallbacks = sl_tel.full_fallback_rounds;
      }
    }
#endif
    snap.pad0 = 0u;
    std::lock_guard<std::mutex> lk(hd_stats_mu);
    cached_hd_stats = snap;
    cached_hd_stats_valid = true;
  }

  void refresh_orbital_stats_on_gpu_thread() {
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
    if (!cfg.use_cuda || stream == nullptr) return;
    if (!orbital_c2c.armed.load(std::memory_order_acquire)) return;
    if (is_stream_capturing(stream)) return;
    std::lock_guard<std::mutex> lk(orbital_c2c.mu);
    if (!orbital_c2c.armed.load(std::memory_order_acquire) || orbital_c2c.d_tel == nullptr) return;
    strata::orbital_c2c::QwenOrbitalDeviceTelemetry dt{};
    if (cudaMemcpyAsync(&dt, orbital_c2c.d_tel, sizeof(dt), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
        cudaStreamSynchronize(stream) == cudaSuccess) {
      orbital_c2c.cached_tel = dt;
    }
#endif
  }
  bool w2_draft_env_override = false;
  bool w2_draft_sw2v_autoloaded = false;  // [W6-A] true when <cache_dir>/lm_head_w2_96k_freq.sw2v was auto-preferred
  bool v123_moe_swap_enabled = true;
  bool v123_hc_fused_inj_enabled = true;
  bool hc_res_bf16_enabled = true;
  bool moe_bf16_acc_enabled = true;
  __half* d_wy_W_f16 = nullptr;
  __half* d_wy_U_f16 = nullptr;
  __half* d_wy_QK_f16 = nullptr;
  __half* d_wy_S_hist_f16 = nullptr;
  float*  d_wy_ginit = nullptr;
  float*  d_wy_gtail = nullptr;

  // Opt-in Post-L2 PHOTON v3 (HFP4/HFP5) Long-Context Prefill Adapter (0 bytes VRAM when unloaded)
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
  PhotonAdapter photon;
#if STRATA_ENABLE_LOOPD_ENABLED
  LoopDLoraAdapter loopd_lora;  // [LANE-F]
#endif
#endif
  // V11 Native QSA Sparse-Attention Sidecar (11.2 MB weights + compact key caches; opt-in via NEUTR_QSA=1)
  int32_t qsa_n_full = 0;
  int32_t qsa_budget = 2048;
  int32_t qsa_compress = 4;
  int32_t qsa_rotary_dim = 64;
  int32_t qsa_score_tile_m = kMaxPrefillChunk;
  int32_t scratch_max_m = kMaxPrefillChunk;
  int32_t prefill_chunk_m = 8192;
  bool prefill_profile_enabled = false;
  int32_t b8_profile_mode = 0;
  int32_t b8_prof_cnt = 0;
  bool b8_prof_force_step = false;
  int32_t* d_prof_stats = nullptr;       // [n_layers * (1 + 512)] lazy async profiler snapshot buffer (nu + hcnt)
  int32_t  prof_stats_layers = 0;
  int32_t decode_profile_mode = 0;
  int32_t decode_prof_b1_cnt = 0;
  int32_t decode_prof_batch_cnt[kMaxBatchSlots + 1]{};
  int32_t decode_prof_spec_cnt[kMaxBatchSlots + 1]{};
  bool shexp_late_join = true;
  uint8_t* d_qsa_weights = nullptr;
  std::vector<RawMatrixDesc> qsa_qk_proj;
  std::vector<const float*> qsa_q_norm;
  std::vector<const float*> qsa_k_norm;
  __half* d_qsa_raw_k = nullptr;     // [qsa_n_full * kQsaRawRing * 128]
  __half* d_qsa_blk_k = nullptr;     // [qsa_n_full * (max_ctx / 4) * 128]
  __half* d_b_qsa_blk_k = nullptr;   // [batch_pool_cap * qsa_n_full * (max_ctx / 4) * 128]
  __half* d_b_qsa_raw_k = nullptr;   // [batch_pool_cap * qsa_n_full * kBatchQsaRawRing * 128] (16-tok rollback-safe ring)
  // [LANE-D] 2-Level Bit-Exact De-RoPE Hierarchical QSA Index (SB=8, 144 B/SB) + Optional FP8 blk_k
  bool qsa_hier_enabled = true;            // STRATA_NO_QSA_HIER=1 disables 2-level hierarchical QSA
  bool qsa_fp8_blkk = false;               // STRATA_QSA_FP8_BLKK=1 opt-in FP8 E4M3 blk_k (default FP16 bit-exact!)
  size_t qsa_l2_layer_bytes = 0;           // VMM-aligned per-layer byte stride for QsaL2Sb[max_sbs]
  size_t qsa_fp8_layer_bytes = 0;          // VMM-aligned per-layer byte stride for QsaFp8BlkGroup[max_sbs]
  int32_t qsa_l2_mask_stride_u32 = 0;      // ceil(max_sbs / 32)
  uint8_t* d_qsa_blk_k_l2 = nullptr;       // [qsa_n_full, qsa_l2_layer_bytes] (VMM-backed, 0 B idle!)
  uint8_t* d_b_qsa_blk_k_l2 = nullptr;     // [batch_pool_cap, qsa_n_full, qsa_l2_layer_bytes] (VMM-backed, 0 B idle!)
  uint8_t* d_b_qsa_blk_k_f8 = nullptr;     // [batch_pool_cap, qsa_n_full, qsa_fp8_layer_bytes] (opt-in FP8 blk_k!)
  uint32_t* d_qsa_l2_keep_mask = nullptr;  // [kMaxBatchSlots, qsa_l2_mask_stride_u32] (<= 1 MiB @ 4M!)
  float*  d_qsa_qk = nullptr;        // [kMaxPrefillChunk * 640]
  __half* d_qsa_qrot = nullptr;      // [kMaxPrefillChunk * 4 * 128]
  uint16_t* d_qsa_scores_u = nullptr;// [qsa_score_tile_m * (max_ctx / 4)]
  int32_t* d_qsa_sel_blks = nullptr; // [kMaxPrefillChunk * kQsaTopkBlks]
  int32_t* d_qsa_n_sel = nullptr;    // [kMaxPrefillChunk]
  // Wave V13.3 / V14: DFly2 MTP QSA Index Share snapshots (Layer-43 guide, single-seq + per-slot batch)
  int32_t* d_qsa_guide_sel_blks = nullptr; // [kMaxBatchVerM * kQsaTopkBlks]
  int32_t* d_qsa_guide_n_sel = nullptr;    // [kMaxBatchVerM]
  int32_t* d_mtp_qsa_sel_blks = nullptr;   // [kQsaTopkBlks]
  int32_t* d_mtp_qsa_n_sel = nullptr;      // [1] (-1 => dense fallback)
  int32_t* d_mtp_qsa_tail0 = nullptr;      // [1]
  int32_t* d_b_mtp_qsa_sel_blks = nullptr; // [batch_pool_cap * kQsaTopkBlks]
  int32_t* d_b_mtp_qsa_n_sel = nullptr;    // [batch_pool_cap] (-1 => dense fallback)
  int32_t* d_b_mtp_qsa_tail0 = nullptr;    // [batch_pool_cap]
  // Wave V14: W3 MoE isolated scratch + Union-Cap + W2 Top-16 Rescore + Sampled/Fast Spec Verify buffers
  uint8_t* d_w3_moe_scratch = nullptr;
  uint8_t* d_w3_scratch_s2 = nullptr;      // 8 MiB side-stream scratch for copy_stream overlaps (GDN + fused W3 shexp)
  uint8_t* d_w3_xq = nullptr;
  float*   d_w3_xs = nullptr;
  uint8_t* d_w3_hq = nullptr;
  float*   d_w3_hs = nullptr;
  int32_t* d_union_cand_ids = nullptr;     // [kMaxBatchVerM * kUnionCandC]
  float*   d_union_cand_p = nullptr;       // [kMaxBatchVerM * kUnionCandC]
  float*   d_union_top10_sum = nullptr;    // [kMaxBatchVerM]
  float*   d_w2_s1_val = nullptr;          // [kMaxBatchSlots * 256]
  int32_t* d_w2_s1_idx = nullptr;          // [kMaxBatchSlots * 256]
  int32_t* d_w2_top16_ids = nullptr;       // [kMaxBatchSlots * 16]
  float*   d_w2_top16_logits = nullptr;    // [kMaxBatchSlots * 16]
  int32_t* d_mtp_q_ids_chain = nullptr;    // [kMaxBatchDraftK * kMaxBatchSlots * 16]
  float*   d_mtp_q_probs_chain = nullptr;  // [kMaxBatchDraftK * kMaxBatchSlots * 16]
  float*   d_mtp_draft_q_chain = nullptr;  // [kMaxBatchDraftK * kMaxBatchSlots]
  // [W6-A] Dynamic +1,024 conversation-row shortlist injection (fixed-address, 100% CUDA-graph safe, 0.0 KL)
  static constexpr int32_t kDf2DynSlots = kMaxBatchSlots + 1;
  static constexpr int32_t kDf2SingleDynSlot = kMaxBatchSlots;
  std::vector<uint8_t> h_w2_in_shortlist;
  uint8_t* d_w2_in_shortlist = nullptr;                // [cfg.vocab] static W2 shortlist membership bitmap
  int32_t* d_df2_dyn_ctx_ids = nullptr;                // [kDf2DynSlots, kDf2DynCtxMax]
  int32_t* d_df2_dyn_ctx_cnt = nullptr;                // [kDf2DynSlots]
  int32_t* d_df2_dyn_ctx_cursor = nullptr;             // [kDf2DynSlots]
  int32_t* d_df2_dyn_ctx_stage = nullptr;              // [kDf2DynSlots, kDf2DynCtxMax]
  int32_t* d_df2_dyn_ctx_stage_cnt = nullptr;          // [kMaxBatchSlots]
  int32_t* d_df2_dyn_ctx_stage_sid = nullptr;          // [kMaxBatchSlots]
  int32_t* h_df2_dyn_ctx_ids_pinned = nullptr;         // [kDf2DynSlots, kDf2DynCtxMax]
  int32_t* h_df2_dyn_ctx_meta_pinned = nullptr;        // [kDf2DynSlots * 2]
  int32_t* h_df2_dyn_ctx_append_pinned = nullptr;      // [kMaxBatchSlots * kMaxVerifyM]
  int32_t* h_df2_dyn_ctx_append_cnt_pinned = nullptr;  // [kMaxBatchSlots]
  int32_t* h_df2_dyn_ctx_append_sid_pinned = nullptr;  // [kMaxBatchSlots]
  int32_t* h_df2_dyn_ctx_anc_pinned = nullptr;         // [kMaxBatchSlots]
  int32_t* h_df2_dyn_ctx_anc_sid_pinned = nullptr;     // [kMaxBatchSlots]
  std::vector<uint32_t> df2_dyn_ctx_stamp;
  uint32_t df2_dyn_ctx_stamp_gen = 0;

  void rebuild_w2_shortlist_bitmap(const int32_t* h_vmap, int32_t w2_rows) {
    const int32_t V = cfg.vocab;
    if (V <= 0) return;
    h_w2_in_shortlist.assign(static_cast<size_t>(V), 0u);
    if (h_vmap != nullptr) {
      for (int32_t r = 0; r < w2_rows; ++r) {
        const int32_t tid = h_vmap[r];
        if (tid >= 0 && tid < V) h_w2_in_shortlist[static_cast<size_t>(tid)] = 1u;
      }
    } else {
      const int32_t n_id = std::min<int32_t>(w2_rows, V);
      for (int32_t r = 0; r < n_id; ++r) h_w2_in_shortlist[static_cast<size_t>(r)] = 1u;
    }
    if (V > 248069) {
      static constexpr int32_t kSpec6[6] = {248044, 248046, 248058, 248059, 248068, 248069};
      for (int32_t id : kSpec6) h_w2_in_shortlist[static_cast<size_t>(id)] = 1u;
    }
#ifdef STRATA_GPU
    // [Wave 12 / W12-A] If target_lm_shortlist is narrower than W2 shortlist (e.g. 48K/64K vs 96K),
    // mask out tokens absent from target_lm_shortlist so they auto-ingest into d_df2_dyn_ctx_ids!
    if (target_lm_shortlist.active &&
        static_cast<int32_t>(target_lm_shortlist.h_full_to_short.size()) >= V) {
      for (int32_t t = 0; t < V; ++t) {
        if (target_lm_shortlist.h_full_to_short[static_cast<size_t>(t)] < 0) {
          h_w2_in_shortlist[static_cast<size_t>(t)] = 0u;
        }
      }
    }
#endif
    if (!d_w2_in_shortlist) {
      CUDA_CHECK(cudaMalloc(&d_w2_in_shortlist, static_cast<size_t>(V) * sizeof(uint8_t)));
    }
    CUDA_CHECK(cudaMemcpy(d_w2_in_shortlist, h_w2_in_shortlist.data(),
                          static_cast<size_t>(V) * sizeof(uint8_t), cudaMemcpyHostToDevice));
    if (d_df2_dyn_ctx_cnt) {
      CUDA_CHECK(cudaMemset(d_df2_dyn_ctx_cnt, 0, static_cast<size_t>(kDf2DynSlots) * sizeof(int32_t)));
    }
    if (d_df2_dyn_ctx_cursor) {
      CUDA_CHECK(cudaMemset(d_df2_dyn_ctx_cursor, 0, static_cast<size_t>(kDf2DynSlots) * sizeof(int32_t)));
    }
  }

  // [Wave 12 / W12-A] Align d_w2_in_shortlist / h_w2_in_shortlist with target_lm_shortlist so tokens
  // in [v_short..96K) (outside static target shortlist) are ingested into d_df2_dyn_ctx_ids!
  void align_w2_shortlist_with_target() {
#ifdef STRATA_GPU
    const int32_t V = cfg.vocab;
    if (V <= 0 || !target_lm_shortlist.active ||
        static_cast<int32_t>(target_lm_shortlist.h_full_to_short.size()) < V) return;
    if (static_cast<int32_t>(h_w2_in_shortlist.size()) != V) {
      h_w2_in_shortlist.assign(static_cast<size_t>(V), 0u);
      for (int32_t t = 0; t < V; ++t) {
        if (target_lm_shortlist.h_full_to_short[static_cast<size_t>(t)] >= 0) {
          h_w2_in_shortlist[static_cast<size_t>(t)] = 1u;
        }
      }
    } else {
      for (int32_t t = 0; t < V; ++t) {
        if (target_lm_shortlist.h_full_to_short[static_cast<size_t>(t)] < 0) {
          h_w2_in_shortlist[static_cast<size_t>(t)] = 0u;
        }
      }
    }
    if (!d_w2_in_shortlist) {
      CUDA_CHECK(cudaMalloc(&d_w2_in_shortlist, static_cast<size_t>(V) * sizeof(uint8_t)));
    }
    CUDA_CHECK(cudaMemcpy(d_w2_in_shortlist, h_w2_in_shortlist.data(),
                          static_cast<size_t>(V) * sizeof(uint8_t), cudaMemcpyHostToDevice));
#endif
  }

  inline void df2_dyn_ctx_reset_slot(int32_t sid) {
    if (sid < 0 || sid >= kDf2DynSlots || !stream) return;
    if (d_df2_dyn_ctx_cnt) CUDA_CHECK(cudaMemsetAsync(d_df2_dyn_ctx_cnt + sid, 0, sizeof(int32_t), stream));
    if (d_df2_dyn_ctx_cursor) CUDA_CHECK(cudaMemsetAsync(d_df2_dyn_ctx_cursor + sid, 0, sizeof(int32_t), stream));
  }

  inline void df2_dyn_ctx_copy_slot(int32_t dst_sid, int32_t src_sid) {
    if (dst_sid < 0 || dst_sid >= kDf2DynSlots || src_sid < 0 || src_sid >= kDf2DynSlots ||
        dst_sid == src_sid || !stream || !d_df2_dyn_ctx_ids || !d_df2_dyn_ctx_cnt || !d_df2_dyn_ctx_cursor) return;
    CUDA_CHECK(cudaMemcpyAsync(
        d_df2_dyn_ctx_ids + static_cast<size_t>(dst_sid) * kDf2DynCtxMax,
        d_df2_dyn_ctx_ids + static_cast<size_t>(src_sid) * kDf2DynCtxMax,
        static_cast<size_t>(kDf2DynCtxMax) * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_df2_dyn_ctx_cnt + dst_sid, d_df2_dyn_ctx_cnt + src_sid,
                               sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_df2_dyn_ctx_cursor + dst_sid, d_df2_dyn_ctx_cursor + src_sid,
                               sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
  }

  void df2_dyn_ctx_ingest_prefill(int32_t sid, const int32_t* toks, int32_t n_toks, int32_t start_pos) {
    if (!df2_dyn_ctx_enabled() || sid < 0 || sid >= kDf2DynSlots || !stream ||
        !d_df2_dyn_ctx_ids || !d_df2_dyn_ctx_cnt || !d_df2_dyn_ctx_cursor ||
        !h_df2_dyn_ctx_ids_pinned || !h_df2_dyn_ctx_meta_pinned) return;
    if (h_w2_in_shortlist.empty() || !d_w2_in_shortlist) {
      if (start_pos == 0) df2_dyn_ctx_reset_slot(sid);
      return;
    }
    const int32_t V = static_cast<int32_t>(h_w2_in_shortlist.size());
    if (static_cast<int32_t>(df2_dyn_ctx_stamp.size()) < V) {
      df2_dyn_ctx_stamp.assign(static_cast<size_t>(V), 0u);
      df2_dyn_ctx_stamp_gen = 0u;
    }
    if (++df2_dyn_ctx_stamp_gen == 0u) {
      std::fill(df2_dyn_ctx_stamp.begin(), df2_dyn_ctx_stamp.end(), 0u);
      df2_dyn_ctx_stamp_gen = 1u;
    }
    const uint32_t gen = df2_dyn_ctx_stamp_gen;
    int32_t* h_row = h_df2_dyn_ctx_ids_pinned + static_cast<size_t>(sid) * kDf2DynCtxMax;
    int32_t n = 0;
    if (toks && n_toks > 0) {
      for (int32_t i = n_toks - 1; i >= 0 && n < kDf2DynCtxPromptMax; --i) {
        const int32_t t = toks[i];
        if (t < 0 || t >= V) continue;
        if (h_w2_in_shortlist[static_cast<size_t>(t)] != 0u) continue;
        if (df2_dyn_ctx_stamp[static_cast<size_t>(t)] == gen) continue;
        df2_dyn_ctx_stamp[static_cast<size_t>(t)] = gen;
        h_row[n++] = t;
      }
      for (int32_t a = 0, b = n - 1; a < b; ++a, --b) std::swap(h_row[a], h_row[b]);
    }
    if (start_pos == 0) {
      if (n > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            d_df2_dyn_ctx_ids + static_cast<size_t>(sid) * kDf2DynCtxMax,
            h_row, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      }
      int32_t* h_meta = h_df2_dyn_ctx_meta_pinned + static_cast<size_t>(sid) * 2;
      h_meta[0] = n;
      h_meta[1] = 0;
      CUDA_CHECK(cudaMemcpyAsync(d_df2_dyn_ctx_cnt + sid, h_meta + 0, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_df2_dyn_ctx_cursor + sid, h_meta + 1, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    } else if (n > 0 && d_df2_dyn_ctx_stage) {
      int32_t* d_st = d_df2_dyn_ctx_stage + static_cast<size_t>(sid) * kDf2DynCtxMax;
      CUDA_CHECK(cudaMemcpyAsync(d_st, h_row, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      k_df2_dyn_ctx_append_toks<<<1, 256, 0, stream>>>(
          d_st, kDf2DynCtxMax, nullptr, n, nullptr, nullptr, sid, 1, kDf2DynSlots,
          d_w2_in_shortlist, cfg.vocab, kDf2DynCtxPromptMax,
          d_df2_dyn_ctx_ids, d_df2_dyn_ctx_cnt, d_df2_dyn_ctx_cursor);
    }
  }

  inline void df2_dyn_ctx_append_anchors_batch(int32_t B, const int32_t* slot_ids, const int32_t* anchor_toks) {
    if (!df2_dyn_ctx_enabled() || B <= 0 || !slot_ids || !anchor_toks || !stream ||
        h_w2_in_shortlist.empty() || !d_w2_in_shortlist ||
        !d_df2_dyn_ctx_ids || !d_df2_dyn_ctx_cnt || !d_df2_dyn_ctx_cursor ||
        !d_df2_dyn_ctx_stage || !d_df2_dyn_ctx_stage_sid ||
        !h_df2_dyn_ctx_anc_pinned || !h_df2_dyn_ctx_anc_sid_pinned) return;
    const int32_t V = static_cast<int32_t>(h_w2_in_shortlist.size());
    int32_t n_upd = 0;
    for (int32_t b = 0; b < B && n_upd < kMaxBatchSlots; ++b) {
      const int32_t sid = slot_ids[b];
      const int32_t tk = anchor_toks[b];
      if (sid < 0 || sid >= kDf2DynSlots || tk < 0 || tk >= V) continue;
      if (h_w2_in_shortlist[static_cast<size_t>(tk)] != 0u) continue;
      h_df2_dyn_ctx_anc_pinned[n_upd] = tk;
      h_df2_dyn_ctx_anc_sid_pinned[n_upd] = sid;
      ++n_upd;
    }
    if (n_upd <= 0) return;
    CUDA_CHECK(cudaMemcpyAsync(d_df2_dyn_ctx_stage, h_df2_dyn_ctx_anc_pinned,
                               static_cast<size_t>(n_upd) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_df2_dyn_ctx_stage_sid, h_df2_dyn_ctx_anc_sid_pinned,
                               static_cast<size_t>(n_upd) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    k_df2_dyn_ctx_append_toks<<<static_cast<uint32_t>(n_upd), 256, 0, stream>>>(
        d_df2_dyn_ctx_stage, 1, nullptr, 1, nullptr, d_df2_dyn_ctx_stage_sid, -1,
        n_upd, kDf2DynSlots, d_w2_in_shortlist, cfg.vocab, kDf2DynCtxMax,
        d_df2_dyn_ctx_ids, d_df2_dyn_ctx_cnt, d_df2_dyn_ctx_cursor);
  }

  inline void df2_dyn_ctx_append_emitted_batch(int32_t B, const int32_t* slot_ids,
                                               const int32_t* out_emitted, int32_t out_stride,
                                               const int32_t* m_accs) {
    if (!df2_dyn_ctx_enabled() || B <= 0 || !slot_ids || !out_emitted || !m_accs || !stream ||
        h_w2_in_shortlist.empty() || !d_w2_in_shortlist ||
        !d_df2_dyn_ctx_ids || !d_df2_dyn_ctx_cnt || !d_df2_dyn_ctx_cursor ||
        !d_df2_dyn_ctx_stage || !d_df2_dyn_ctx_stage_cnt || !d_df2_dyn_ctx_stage_sid ||
        !h_df2_dyn_ctx_append_pinned || !h_df2_dyn_ctx_append_cnt_pinned || !h_df2_dyn_ctx_append_sid_pinned) return;
    const int32_t V = static_cast<int32_t>(h_w2_in_shortlist.size());
    int32_t n_slots = 0;
    for (int32_t b = 0; b < B && n_slots < kMaxBatchSlots; ++b) {
      const int32_t sid = slot_ids[b];
      if (sid < 0 || sid >= kDf2DynSlots) continue;
      const int32_t m_acc = std::min<int32_t>(m_accs[b], kMaxVerifyM);
      int32_t* dst = h_df2_dyn_ctx_append_pinned + static_cast<size_t>(n_slots) * kMaxVerifyM;
      int32_t cnt = 0;
      for (int32_t s = 0; s < m_acc; ++s) {
        const int32_t tk = out_emitted[b * out_stride + s];
        if (tk < 0 || tk >= V) continue;
        if (h_w2_in_shortlist[static_cast<size_t>(tk)] != 0u) continue;
        dst[cnt++] = tk;
      }
      if (cnt > 0) {
        h_df2_dyn_ctx_append_cnt_pinned[n_slots] = cnt;
        h_df2_dyn_ctx_append_sid_pinned[n_slots] = sid;
        ++n_slots;
      }
    }
    if (n_slots <= 0) return;
    CUDA_CHECK(cudaMemcpyAsync(d_df2_dyn_ctx_stage, h_df2_dyn_ctx_append_pinned,
                               static_cast<size_t>(n_slots) * kMaxVerifyM * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_df2_dyn_ctx_stage_cnt, h_df2_dyn_ctx_append_cnt_pinned,
                               static_cast<size_t>(n_slots) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_df2_dyn_ctx_stage_sid, h_df2_dyn_ctx_append_sid_pinned,
                               static_cast<size_t>(n_slots) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    k_df2_dyn_ctx_append_toks<<<static_cast<uint32_t>(n_slots), 256, 0, stream>>>(
        d_df2_dyn_ctx_stage, kMaxVerifyM, d_df2_dyn_ctx_stage_cnt, 0, nullptr,
        d_df2_dyn_ctx_stage_sid, -1, n_slots, kDf2DynSlots,
        d_w2_in_shortlist, cfg.vocab, kDf2DynCtxMax,
        d_df2_dyn_ctx_ids, d_df2_dyn_ctx_cnt, d_df2_dyn_ctx_cursor);
  }
  // [W7-A] Fixed-address per-slot GPU suffix history ring (100% CUDA-graph safe, strictly per-request isolated!)
  static constexpr int32_t kSdlHistStepStride = kMaxVerifyM + 4;  // [sid, cur_tok, pos0, m_acc, emitted[0..15]]
  int32_t* d_sdl_hist_toks = nullptr;           // [kDf2DynSlots, kSdlHistCap] (~1.0 MiB VRAM)
  int32_t* d_sdl_hist_len = nullptr;            // [kDf2DynSlots]
  int32_t* d_sdl_hist_stage = nullptr;          // [kSdlHistCap] (16 KiB staging for append/step)
  int32_t* h_sdl_hist_toks_pinned = nullptr;    // [kDf2DynSlots, kSdlHistCap]
  int32_t* h_sdl_hist_len_pinned = nullptr;     // [kDf2DynSlots]
  int32_t* h_sdl_hist_step_pinned = nullptr;    // [kMaxBatchSlots * kSdlHistStepStride]

  inline void sdl_hist_reset_slot(int32_t sid) {
    if (sid < 0 || sid >= kDf2DynSlots || !stream || !d_sdl_hist_len) return;
    CUDA_CHECK(cudaMemsetAsync(d_sdl_hist_len + sid, 0, sizeof(int32_t), stream));
  }

  inline void sdl_hist_copy_slot(int32_t dst_sid, int32_t src_sid) {
    if (dst_sid < 0 || dst_sid >= kDf2DynSlots || src_sid < 0 || src_sid >= kDf2DynSlots ||
        dst_sid == src_sid || !stream || !d_sdl_hist_toks || !d_sdl_hist_len) return;
    CUDA_CHECK(cudaMemcpyAsync(
        d_sdl_hist_toks + static_cast<size_t>(dst_sid) * kSdlHistCap,
        d_sdl_hist_toks + static_cast<size_t>(src_sid) * kSdlHistCap,
        static_cast<size_t>(kSdlHistCap) * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(
        d_sdl_hist_len + dst_sid, d_sdl_hist_len + src_sid,
        sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
  }

  void sdl_hist_ingest_prefill(int32_t sid, const int32_t* toks, int32_t n_toks, int32_t start_pos) {
    if (sid < 0 || sid >= kDf2DynSlots || !stream || !d_sdl_hist_toks || !d_sdl_hist_len ||
        !h_sdl_hist_toks_pinned || !h_sdl_hist_len_pinned) return;
    if (!toks || n_toks <= 0) {
      if (start_pos <= 0) sdl_hist_reset_slot(sid);
      return;
    }
    const int32_t cnt = std::min<int32_t>(n_toks, kSdlHistCap);
    const int32_t* src = toks + (n_toks - cnt);
    int32_t* h_row = h_sdl_hist_toks_pinned + static_cast<size_t>(sid) * kSdlHistCap;
    if (start_pos <= 0 || n_toks >= kSdlHistCap) {
      const int32_t total_len = std::max<int32_t>(0, start_pos) + n_toks;
      const int32_t win_start = total_len - cnt;
      if (total_len < kSdlHistCap) {
        memcpy(h_row, src, static_cast<size_t>(cnt) * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(
            d_sdl_hist_toks + static_cast<size_t>(sid) * kSdlHistCap,
            h_row, static_cast<size_t>(cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      } else {
        for (int32_t i = 0; i < cnt; ++i) {
          h_row[(win_start + i) & kSdlHistMask] = src[i];
        }
        CUDA_CHECK(cudaMemcpyAsync(
            d_sdl_hist_toks + static_cast<size_t>(sid) * kSdlHistCap,
            h_row, static_cast<size_t>(kSdlHistCap) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      }
      h_sdl_hist_len_pinned[sid] = total_len;
      CUDA_CHECK(cudaMemcpyAsync(
          d_sdl_hist_len + sid, h_sdl_hist_len_pinned + sid,
          sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    } else if (d_sdl_hist_stage) {
      memcpy(h_row, src, static_cast<size_t>(cnt) * sizeof(int32_t));
      CUDA_CHECK(cudaMemcpyAsync(
          d_sdl_hist_stage, h_row, static_cast<size_t>(cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      k_sdl_hist_append_span<<<1, 256, 0, stream>>>(
          d_sdl_hist_stage, cnt, start_pos, sid, kDf2DynSlots, d_sdl_hist_toks, d_sdl_hist_len);
    }
  }

  inline void sdl_hist_append_step_batch(int32_t B, const int32_t* slot_ids,
                                         const int32_t* cur_toks, const int32_t* positions,
                                         const int32_t* emitted, int32_t emit_stride,
                                         const int32_t* m_accs) {
    if (B <= 0 || !slot_ids || !cur_toks || !positions || !emitted || !m_accs || !stream ||
        !d_sdl_hist_toks || !d_sdl_hist_len || !d_sdl_hist_stage || !h_sdl_hist_step_pinned) return;
    int32_t n_slots = 0;
    for (int32_t b = 0; b < B && n_slots < kMaxBatchSlots; ++b) {
      const int32_t sid = slot_ids[b];
      const int32_t m_acc = std::min<int32_t>(m_accs[b], kMaxVerifyM);
      if (sid < 0 || sid >= kDf2DynSlots || m_acc <= 0) continue;
      int32_t* rec = h_sdl_hist_step_pinned + static_cast<size_t>(n_slots) * kSdlHistStepStride;
      rec[0] = sid;
      rec[1] = cur_toks[b];
      rec[2] = positions[b];
      rec[3] = m_acc;
      for (int32_t j = 0; j < m_acc; ++j) rec[4 + j] = emitted[b * emit_stride + j];
      ++n_slots;
    }
    if (n_slots <= 0) return;
    CUDA_CHECK(cudaMemcpyAsync(
        d_sdl_hist_stage, h_sdl_hist_step_pinned,
        static_cast<size_t>(n_slots) * kSdlHistStepStride * sizeof(int32_t),
        cudaMemcpyHostToDevice, stream));
    k_sdl_hist_append_step_batch<<<static_cast<uint32_t>(n_slots), 32, 0, stream>>>(
        d_sdl_hist_stage, kSdlHistStepStride, n_slots, kDf2DynSlots, d_sdl_hist_toks, d_sdl_hist_len);
  }
  SlotSpecParams* d_slot_spec_params = nullptr;  // [kMaxBatchSlots]
  int32_t* d_ver_row_draft_tok = nullptr;  // [kMaxBatchVerM]
  float*   d_ver_row_draft_q = nullptr;    // [kMaxBatchVerM]
  int32_t* d_ver_row_q_ids = nullptr;      // [kMaxBatchVerM * kSpecMaxQSupport]
  float*   d_ver_row_q_probs = nullptr;    // [kMaxBatchVerM * kSpecMaxQSupport]
  int32_t  df2_q_ids_host[kDf2MaxBatchB * kDf2MaxBlock * kDf2MaxTopK]{};
  float    df2_q_probs_host[kDf2MaxBatchB * kDf2MaxBlock * kDf2MaxTopK]{};
  int32_t* d_ver_accepted = nullptr;       // [kMaxBatchVerM]
  int32_t* d_ver_corr_tok = nullptr;       // [kMaxBatchVerM]
  int32_t* d_ver_noeos_tok = nullptr;      // [kMaxBatchVerM]
  int32_t* d_ver_p_ids = nullptr;          // [kMaxBatchVerM * 128] exact target top-K IDs (Block Verification)
  float*   d_ver_p_probs = nullptr;        // [kMaxBatchVerM * 128] exact target top-K probs
  int32_t* d_ver_p_nkeep = nullptr;        // [kMaxBatchVerM] exact target top-K count
  float*   d_flm_val = nullptr;            // [kMaxBatchVerM * kFusedLmCtas] Wave 3 fused lm_head partials
  float*   d_flm_val2 = nullptr;           // [kMaxBatchVerM * kFusedLmCtas] Wave 1 exact CTA runner-up for out_margin
  int32_t* d_flm_idx = nullptr;
  float*   d_flm_ne_val = nullptr;
  int32_t* d_flm_ne_idx = nullptr;
  float*   d_flm_margin = nullptr;         // [kMaxBatchVerM] top1-top2 logit margin (Half-Verify confidence gate)
  // Half-Verify Looped Self-Spec T=1 capture hooks (used by strata_loop_self_spec.cuh)
  bool     hv_capture_t1_active = false;
  float*   hv_cap_anchor_dst = nullptr;
  float*   hv_cap_s0_dst = nullptr;
  float*   hv_cap_ver_qkv_dst = nullptr;
  float*   hv_cap_ver_qkv_act_dst = nullptr;
  float*   hv_cap_ver_beta_dst = nullptr;
  float*   hv_cap_ver_alpha_dst = nullptr;
  float*   hv_cap_ver_ple_dst = nullptr;
  int32_t  hv_cap_lin_n = 0;
  int32_t  hv_cap_row_off = 0;
  int32_t  hv_cap_n_margins = 0;
  float    hv_cap_margins[32]{};
  float    hv_pf_tau_stop = -1.0f;
  bool     hv_pf_stop_think_close = false;
  bool     hv_pf_ignore_eos = false;
  const int32_t* hv_pf_eos_ids = nullptr;
  int32_t  hv_pf_n_eos = 0;
  int32_t  hv_pf_max_emit = 0;
  float*   d_ver_p1_max_l = nullptr;       // [kMaxBatchVerM] Split-V Pass-1 outputs
  int32_t* d_ver_p1_argmax = nullptr;
  int32_t* d_ver_p1_noeos = nullptr;
  float*    d_ver_p2_part_z   = nullptr;   // [kMaxBatchVerM, kSpecSplitV] Split-V Pass-2 partial Z sums
  uint32_t* d_ver_p2_filt_cnt = nullptr;   // [kMaxBatchVerM] Split-V Pass-2 filtered candidate count
  float*    d_ver_p2_filt_l   = nullptr;   // [kMaxBatchVerM, kSpecFiltCap] Split-V Pass-2 filtered logits
  int32_t*  d_ver_p2_filt_i   = nullptr;   // [kMaxBatchVerM, kSpecFiltCap] Split-V Pass-2 filtered token IDs
  static inline bool splitv_pass2_enabled() {
    static const bool en = []() {
      const char* ev = getenv("STRATA_NO_SPLITV_PASS2");
      return !(ev && atoi(ev) != 0);
    }();
    return en;
  }
  inline bool has_splitv_p2_bufs() const {
    return (d_ver_p2_part_z != nullptr && d_ver_p2_filt_cnt != nullptr &&
            d_ver_p2_filt_l != nullptr && d_ver_p2_filt_i != nullptr);
  }
  int32_t* d_tree_alt_ctrl = nullptr;      // [2] {tas_raw, alt_cnt} for host multi-depth StairCut rollback
  int32_t* h_tree_alt_ctrl_pinned = nullptr;
  // Wave 0 Shared Seams (Grammar Bitmaps + Multimodal Vision / 3D M-RoPE; 0 B unless active)
  uint32_t* d_grammar_bitmaps = nullptr;   // [grammar_bitmap_cap, grammar_bitmap_words]
  int32_t   grammar_bitmap_words = 0;      // (cfg.vocab + 31) / 32
  int32_t   grammar_bitmap_cap = 0;        // number of allocated bitmap rows
  std::mutex grammar_draft_cb_mu;
  ::StrataGrammarDraftCb grammar_draft_cb = nullptr;
  void*     grammar_draft_cb_ctx = nullptr;
  int32_t*  d_mrope_pos = nullptr;             // [mrope_pos_cap, 3] GPU staging buffer for 3D M-RoPE positions
  int32_t*  d_mrope_pos_cur = nullptr;         // active chunk [M, 3] pointer during vision prefill; nullptr otherwise
  int32_t   mrope_pos_cap = 0;
  int32_t   single_rope_delta = 0;             // host mirror of single-seq scalar RoPE offset (0 for text-only)
  int32_t*  d_single_rope_delta = nullptr;     // [1] GPU scalar for CUDA-Graph-safe dynamic single-seq RoPE delta
  int32_t*  h_single_rope_delta_pinned = nullptr;
  int32_t*  d_b_rope_delta = nullptr;          // [batch_pool_cap] per-slot GPU scalar RoPE offset
  int32_t*  h_b_rope_delta_pinned = nullptr;
  std::vector<int32_t> slot_rope_deltas;
  float*    d_vis_embeds = nullptr;            // [vis_buf_cap, H] staged vision embeddings for prefill chunk
  int32_t*  d_vis_tok_idx = nullptr;           // [vis_buf_cap] chunk-local token indices to scatter
  float*    d_vis_embeds_mtp = nullptr;        // [vis_buf_cap, H] shifted MTP vision embeddings for chunk
  int32_t*  d_vis_tok_idx_mtp = nullptr;       // [vis_buf_cap] MTP chunk-local token indices
  int32_t   vis_buf_cap = 0;
  int32_t   n_vis_in_chunk = 0;
  int32_t   n_vis_in_mtp_chunk = 0;
  VisionVitRuntime vision_vit{};
  SlotSpecParams* h_slot_spec_params = nullptr;
  int32_t* h_ver_row_draft_tok = nullptr;
  float*   h_ver_row_draft_q = nullptr;
  int32_t* h_ver_row_q_ids = nullptr;
  float*   h_ver_row_q_probs = nullptr;
  int32_t* h_ver_accepted = nullptr;
  int32_t* h_ver_corr_tok = nullptr;
  int32_t* h_ver_noeos_tok = nullptr;
  int32_t  h_last_spec_noeos[kMaxBatchSlots]{};
  int32_t* h_ver_p_ids = nullptr;
  float*   h_ver_p_probs = nullptr;
  int32_t* h_ver_p_nkeep = nullptr;
  float*   h_mtp_draft_q_pinned = nullptr;
  int32_t* h_mtp_q_ids_pinned = nullptr;
  float*   h_mtp_q_probs_pinned = nullptr;
  cudaGraph_t     batch_mtp_chain_spec_graphs[kMaxBatchSlots + 1][kMaxBatchDraftK + 1]{};
  cudaGraphExec_t batch_mtp_chain_spec_graph_execs[kMaxBatchSlots + 1][kMaxBatchDraftK + 1]{};
  bool            batch_mtp_chain_spec_captured[kMaxBatchSlots + 1][kMaxBatchDraftK + 1]{};
  inline void invalidate_single_mtp_qsa() {
    if (d_mtp_qsa_n_sel && d_mtp_qsa_tail0 && stream) {
      k_mtp_qsa_snapshot_single<<<1, 256, 0, stream>>>(
          nullptr, nullptr, nullptr, -1,
          d_mtp_qsa_sel_blks, d_mtp_qsa_n_sel, d_mtp_qsa_tail0);
    }
    // [P2-10] Also reset d_qsa_guide_n_sel to -1 (0xFF) so stale guide counts never leak across requests/chunks!
    if (d_qsa_guide_n_sel && stream) {
      CUDA_CHECK(cudaMemsetAsync(d_qsa_guide_n_sel, 0xFF,
                                 static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t), stream));
    }
  }
  int32_t* h_step_toks_pinned = nullptr; // [kMaxPrefillChunk]
  int32_t* h_step_pos_pinned = nullptr;  // [2]
  int32_t* h_next_toks_pinned = nullptr; // [kMaxVerifyM]
  float* h_top1_prob_pinned = nullptr;   // [1]
  int32_t* h_sel_ids_pinned = nullptr;   // [kMaxPrefillChunk * 16]
  const uint8_t** h_slot_ptrs_pinned = nullptr; // [3 * 512]
  int32_t* h_sub_k_pinned = nullptr;     // [32]
  int32_t* h_grp_meta_pinned = nullptr;  // [1 + 4 * kMaxPrefillChunk * 16]
  uint8_t* h_miss_stage_pinned = nullptr;
  size_t h_miss_stage_bytes = 0;

  // Single-launch CUDA Graphs: M=1..kMaxVerifyM (mode 0) + rollback + MTP draft & KV-catchup graphs!
  cudaGraph_t decode_graphs[kMaxVerifyM + 1]{};
  cudaGraphExec_t decode_graph_execs[kMaxVerifyM + 1]{};
  bool graph_captured[kMaxVerifyM + 1]{};
  // Dedicated M=1 greedy lm_mode=6 graph so out_logits!=nullptr callers keep fresh d_logits via decode_graph_execs[1].
  cudaGraph_t decode_graph_b1_lm6 = nullptr;
  cudaGraphExec_t decode_graph_b1_lm6_exec = nullptr;
  bool graph_b1_lm6_captured = false;
  cudaGraph_t rollback_graphs[kMaxVerifyM + 1]{};
  cudaGraphExec_t rollback_graph_execs[kMaxVerifyM + 1]{};
  bool rollback_captured[kMaxVerifyM + 1]{};
  cudaGraph_t mtp_kv_graphs[kMaxVerifyM + 1]{};
  cudaGraphExec_t mtp_kv_graph_execs[kMaxVerifyM + 1]{};
  bool mtp_kv_captured[kMaxVerifyM + 1]{};
  cudaGraph_t mtp_step_graph = nullptr;
  cudaGraphExec_t mtp_step_graph_exec = nullptr;
  bool mtp_graph_captured = false;
  // V8 Level 2 & Level 4: fused K-step MTP chain graphs (unconditional & prob-gated), tree draft/verify/rollback graphs!
  cudaGraph_t mtp_chain_graphs[kMaxVerifyM]{};
  cudaGraphExec_t mtp_chain_graph_execs[kMaxVerifyM]{};
  bool mtp_chain_captured[kMaxVerifyM]{};
  cudaGraph_t mtp_chain_prob_graphs[kMaxVerifyM]{};
  cudaGraphExec_t mtp_chain_prob_graph_execs[kMaxVerifyM]{};
  bool mtp_chain_prob_captured[kMaxVerifyM]{};
  cudaGraph_t mtp_tree_graphs[kMaxVerifyM][3]{};
  cudaGraphExec_t mtp_tree_graph_execs[kMaxVerifyM][3]{};
  bool mtp_tree_captured[kMaxVerifyM][3]{};
  cudaGraph_t tree_decode_graphs[kMaxVerifyM + 1][kMaxVerifyM + 1]{};
  cudaGraphExec_t tree_decode_graph_execs[kMaxVerifyM + 1][kMaxVerifyM + 1]{};
  bool tree_decode_captured[kMaxVerifyM + 1][kMaxVerifyM + 1]{};
  cudaGraph_t tree_rb_graphs[kMaxVerifyM + 1][3]{};
  cudaGraphExec_t tree_rb_graph_execs[kMaxVerifyM + 1][3]{};
  bool tree_rb_captured[kMaxVerifyM + 1][3]{};

  // Wave-11/12/V10+Scale Lazy Batched B=1..64 Decode + Batched MTP Pool (0 VRAM unless generate_batch/slot_pool_init called!)
  int32_t batch_pool_cap = 0;
  int32_t batch_ver_cap = 0;
  float* d_b_ple_conv = nullptr;
  float* d_b_gdn_conv = nullptr;
  __nv_bfloat16* d_b_gdn_S = nullptr;
  float* d_b_kv_k = nullptr;
  float* d_b_kv_v = nullptr;
  __half* d_b_kv_k_h = nullptr;
  __half* d_b_kv_v_h = nullptr;
  uint8_t* d_b_kv_k_f8 = nullptr;
  uint8_t* d_b_kv_v_f8 = nullptr;
  uint8_t* d_b_kv_ksc_f4 = nullptr;
  uint8_t* d_b_kv_vsc_f4 = nullptr;
  float* d_b_kv_ks_f8 = nullptr;
  float* d_b_kv_vs_f8 = nullptr;
  float* d_b_mtp_kv_k = nullptr;
  float* d_b_mtp_kv_v = nullptr;
  __half* d_b_mtp_kv_k_h = nullptr;
  __half* d_b_mtp_kv_v_h = nullptr;
  uint8_t* d_b_mtp_kv_k_f8 = nullptr;
  uint8_t* d_b_mtp_kv_v_f8 = nullptr;
  uint8_t* d_b_mtp_kv_ksc_f4 = nullptr;
  uint8_t* d_b_mtp_kv_vsc_f4 = nullptr;
  float* d_b_mtp_kv_ks_f8 = nullptr;
  float* d_b_mtp_kv_vs_f8 = nullptr;
  float* d_b_mtp_rin_last = nullptr;
  float* d_b_ple_conv_bak = nullptr;
  float* d_b_gdn_conv_bak = nullptr;
  __nv_bfloat16* d_b_gdn_S_bak = nullptr;
  int32_t* d_b_gdn_S_buf_idx = nullptr;  // V12.7 per-slot double-buffer ping-pong index (0=d_b_gdn_S, 1=d_b_gdn_S_bak)
  // Wave 2B: Checkpoint-Only Deferred GDN Recurrence (2-bank FP32 K/V/decay/beta per slot, 0 speculative S writes, 0 rollback launches!)
  bool     gdn_defer_enabled = true;
  float*   d_b_gdn_pend_k = nullptr;     // [2, cap, n_linear, kGdnMaxPendS, Hk*128]
  float*   d_b_gdn_pend_v = nullptr;     // [2, cap, n_linear, kGdnMaxPendS, Hv*128]
  float2*  d_b_gdn_pend_gb = nullptr;    // [2, cap, n_linear, kGdnMaxPendS, Hv]
  int32_t* d_b_gdn_pend_cnt = nullptr;   // [cap]
  int32_t* d_b_gdn_pend_bank = nullptr;  // [cap]
  int32_t* d_b_gdn_pend_alt = nullptr;   // [cap]
  float* d_b_ver_ple_normc = nullptr;
  float* d_b_ver_qkv = nullptr;
  float* d_b_ver_qkv_act = nullptr;
  float* d_b_ver_beta = nullptr;
  float* d_b_ver_alpha = nullptr;
  int32_t* d_b_pos = nullptr;
  int32_t* d_b_slot_ids = nullptr;

  // Wave V13.2 vAttention Hardware-MMU Paged KV Pool (0 B physical at idle, 2 MiB on-demand pages)
  StrataVmmChunkPool vmm_pool{};
  StrataVmmSlotSet vmm_kv_k{}, vmm_kv_v{}, vmm_kv_ksc{}, vmm_kv_vsc{}, vmm_kv_ks{}, vmm_kv_vs{};
  StrataVmmSlotSet vmm_mtp_kv_k{}, vmm_mtp_kv_v{}, vmm_mtp_kv_ksc{}, vmm_mtp_kv_vsc{}, vmm_mtp_kv_ks{}, vmm_mtp_kv_vs{};
  StrataVmmSlotSet vmm_qsa_blk_k{};
  StrataVmmSlotSet vmm_qsa_blk_k_l2{};  // [LANE-D]
  StrataVmmSlotSet vmm_b_kv_k{}, vmm_b_kv_v{}, vmm_b_kv_ksc{}, vmm_b_kv_vsc{}, vmm_b_kv_ks{}, vmm_b_kv_vs{};
  StrataVmmSlotSet vmm_b_mtp_kv_k{}, vmm_b_mtp_kv_v{}, vmm_b_mtp_kv_ksc{}, vmm_b_mtp_kv_vsc{}, vmm_b_mtp_kv_ks{}, vmm_b_mtp_kv_vs{};
  StrataVmmSlotSet vmm_b_qsa_blk_k{};
  StrataVmmSlotSet vmm_b_qsa_blk_k_l2{}, vmm_b_qsa_blk_k_f8{};  // [LANE-D]

  // Generic NTLP v1 Looped-Transformer Sidecar Runtime & Isolated Per-Pass State (0 B VRAM unless --loop-pack loaded!)
  LoopPackRuntime loop_pack{};
  int32_t cur_single_loop_passes = 1;
  std::vector<int32_t> slot_loop_passes;
  float default_loop_cd_omega = 0.0f;
  float cur_single_loop_cd_omega = 0.0f;
  std::vector<float> slot_loop_cd_omegas;
  int32_t loop_core_lin_first = 0;
  int32_t loop_n_core_lin = 0;
  int32_t loop_core_full_first = 0;
  int32_t loop_n_core_full = 0;

  struct LoopPassSingleState {
    bool ready = false;
    float* d_gdn_conv_raw = nullptr;
    __nv_bfloat16* d_gdn_S_raw = nullptr;
    std::vector<float*> d_gdn_conv;
    std::vector<__nv_bfloat16*> d_gdn_S;
    // Verify/rollback GDN buffers (enables 100% bit-exact DFlash2 spec decode at T=2, T=3!)
    float* d_gdn_conv_bak = nullptr;
    __nv_bfloat16* d_gdn_S_bak = nullptr;
    float* d_ver_qkv = nullptr;
    float* d_ver_qkv_act = nullptr;
    float* d_ver_beta = nullptr;
    float* d_ver_alpha = nullptr;
    // Isolated VMM KV + QSA state for the n_core_full layers (0.0 MiB physical for T=1 or idle!)
    StrataVmmSlotSet vmm_kv_k{}, vmm_kv_v{}, vmm_kv_ksc{}, vmm_kv_vsc{}, vmm_kv_ks{}, vmm_kv_vs{}, vmm_qsa_blk_k{};
    StrataVmmSlotSet vmm_qsa_blk_k_l2{};  // [LANE-D]
    uint8_t* d_kv_nonvmm_buf = nullptr;
    std::vector<uint8_t*> d_kv_k_f8, d_kv_v_f8, d_kv_ksc_f4, d_kv_vsc_f4;
    std::vector<float*> d_kv_ks_f8, d_kv_vs_f8, d_kv_k, d_kv_v;
    std::vector<__half*> d_kv_k_h, d_kv_v_h;
    __half* d_qsa_raw_k = nullptr;
    __half* d_qsa_blk_k = nullptr;
    uint8_t* d_qsa_blk_k_l2 = nullptr;    // [LANE-D]
  };
  LoopPassSingleState loop_single_state[kMaxLoopExtraPasses]{};

  struct LoopPassBatchState {
    bool ready = false;
    int32_t cap = 0;
    int32_t ver_bak_cap = 0;
    float* d_b_gdn_conv = nullptr;
    __nv_bfloat16* d_b_gdn_S = nullptr;
    // Verify/rollback GDN buffers (enables 100% bit-exact Batched DFlash2 spec decode at T=2, T=3!)
    float* d_b_gdn_conv_bak = nullptr;
    __nv_bfloat16* d_b_gdn_S_bak = nullptr;
    float*   d_b_gdn_pend_k = nullptr;
    float*   d_b_gdn_pend_v = nullptr;
    float2*  d_b_gdn_pend_gb = nullptr;
    int32_t* d_b_gdn_pend_cnt = nullptr;
    int32_t* d_b_gdn_pend_bank = nullptr;
    int32_t* d_b_gdn_pend_alt = nullptr;
    float* d_b_ver_qkv = nullptr;
    float* d_b_ver_qkv_act = nullptr;
    float* d_b_ver_beta = nullptr;
    float* d_b_ver_alpha = nullptr;
    StrataVmmSlotSet vmm_b_kv_k{}, vmm_b_kv_v{}, vmm_b_kv_ksc{}, vmm_b_kv_vsc{}, vmm_b_kv_ks{}, vmm_b_kv_vs{}, vmm_b_qsa_blk_k{};
    StrataVmmSlotSet vmm_b_qsa_blk_k_l2{}, vmm_b_qsa_blk_k_f8{};  // [LANE-D]
    uint8_t* d_b_kv_k_f8 = nullptr;
    uint8_t* d_b_kv_v_f8 = nullptr;
    uint8_t* d_b_kv_ksc_f4 = nullptr;
    uint8_t* d_b_kv_vsc_f4 = nullptr;
    float* d_b_kv_ks_f8 = nullptr;
    float* d_b_kv_vs_f8 = nullptr;
    __half* d_b_kv_k_h = nullptr;
    __half* d_b_kv_v_h = nullptr;
    float* d_b_kv_k = nullptr;
    float* d_b_kv_v = nullptr;
    __half* d_b_qsa_blk_k = nullptr;
    __half* d_b_qsa_raw_k = nullptr;
    uint8_t* d_b_qsa_blk_k_l2 = nullptr;  // [LANE-D]
    uint8_t* d_b_qsa_blk_k_f8 = nullptr;  // [LANE-D]
  };
  LoopPassBatchState loop_batch_state[kMaxLoopExtraPasses]{};

  cudaGraph_t     loop_decode_graphs[kMaxLoopExtraPasses][kMaxVerifyM + 1]{};
  cudaGraphExec_t loop_decode_graph_execs[kMaxLoopExtraPasses][kMaxVerifyM + 1]{};
  bool            loop_graph_captured[kMaxLoopExtraPasses][kMaxVerifyM + 1]{};
  cudaGraph_t     loop_rollback_graphs[kMaxLoopExtraPasses][kMaxVerifyM + 1]{};
  cudaGraphExec_t loop_rollback_graph_execs[kMaxLoopExtraPasses][kMaxVerifyM + 1]{};
  bool            loop_rollback_captured[kMaxLoopExtraPasses][kMaxVerifyM + 1]{};
  cudaGraph_t     loop_batch_graphs[kMaxLoopExtraPasses][kMaxBatchSlots + 1]{};
  cudaGraphExec_t loop_batch_graph_execs[kMaxLoopExtraPasses][kMaxBatchSlots + 1]{};
  bool            loop_batch_graph_captured[kMaxLoopExtraPasses][kMaxBatchSlots + 1]{};
  cudaGraph_t     loop_batch_ver_graphs[kMaxLoopExtraPasses][kMaxBatchSlots + 1][kMaxBatchDraftK + 2]{};
  cudaGraphExec_t loop_batch_ver_graph_execs[kMaxLoopExtraPasses][kMaxBatchSlots + 1][kMaxBatchDraftK + 2]{};
  bool            loop_batch_ver_captured[kMaxLoopExtraPasses][kMaxBatchSlots + 1][kMaxBatchDraftK + 2]{};
  cudaGraph_t     loop_batch_rb_graphs[kMaxLoopExtraPasses][kMaxBatchSlots + 1][kMaxBatchDraftK + 2]{};
  cudaGraphExec_t loop_batch_rb_graph_execs[kMaxLoopExtraPasses][kMaxBatchSlots + 1][kMaxBatchDraftK + 2]{};
  bool            loop_batch_rb_captured[kMaxLoopExtraPasses][kMaxBatchSlots + 1][kMaxBatchDraftK + 2]{};
  cudaGraph_t     loop_batch_rb_ragged_graphs[kMaxLoopExtraPasses][kMaxBatchSlots + 1]{};
  cudaGraphExec_t loop_batch_rb_ragged_graph_execs[kMaxLoopExtraPasses][kMaxBatchSlots + 1]{};
  bool            loop_batch_rb_ragged_captured[kMaxLoopExtraPasses][kMaxBatchSlots + 1]{};

  // [GCPU Upgrade #1] CUDA 12.4+ Conditional-IF Zero-CPU-Sync Loop-Halt Graph Pool & Control Block
  strata::StrataLoopCondGraphPool       loop_cond_pool;
  strata::ResidentWhileCtrlBuf          loop_cond_ctrl;
  std::unordered_map<uint64_t, uint8_t> loop_cond_failed_keys;

  struct LoopCondStageSpec {
    int32_t mode           = 0;     // 0=disabled, 1=Prelude+Core[0..p0]+vel, 2=save_sprev+Core[p]+opt_vel, 3=LoopCD+Coda+Head
    int32_t pass_idx       = 0;     // mode 1: first_halt_check_pass (2); mode 2: extra pass p in [3..T-1]
    bool    emit_vel_after = false; // compute k_loop_residual_velocity(d_res_hc, d_s_prev) into d_tok_vel at end of stage
  };

  inline bool loop_cond_halt_runtime_ready() const {
#if STRATA_HAS_LOOP_COND_GRAPH
    return strata::CondGraphSupportInfo::runtime_enabled();
#else
    return false;
#endif
  }

  inline bool loop_cond_halt_graph_eligible(int32_t eff_loop_T, int32_t M) const {
#if STRATA_HAS_LOOP_COND_GRAPH
    if (!loop_pack.adaptive_halt_active(eff_loop_T)) return false;
    return loop_cond_halt_runtime_ready() &&
           eff_loop_T >= 4 && eff_loop_T <= strata::kLoopCondMaxT &&
           M >= 1 && M <= strata::kLoopSmallMMax &&
           M <= loop_pack.scratch_cap_m &&
           loop_pack.d_s_prev != nullptr &&
           loop_pack.d_tok_vel != nullptr;
#else
    (void)eff_loop_T; (void)M;
    return false;
#endif
  }

  inline float* mtp_rin_ring_ptr(int32_t pos_idx) const {
    if (!d_mtp_rin_hist || pos_idx < 0) return nullptr;
    const size_t hc_dim = static_cast<size_t>(cfg.hc_count) * cfg.hidden;
    const size_t slot = static_cast<size_t>(pos_idx % kMtpRinRing);
    return d_mtp_rin_hist + slot * hc_dim;
  }

  inline void mtp_rin_ring_write_d2d(int32_t start_pos, const float* d_src, int32_t count) {
    if (!d_mtp_rin_hist || !d_src || count <= 0 || start_pos < 0) return;
    const size_t hc_dim = static_cast<size_t>(cfg.hc_count) * cfg.hidden;
    int32_t skip = 0;
    if (count > kMtpRinRing) {
      skip = count - kMtpRinRing;
      start_pos += skip;
      d_src += static_cast<size_t>(skip) * hc_dim;
      count = kMtpRinRing;
    }
    const int32_t idx0 = start_pos % kMtpRinRing;
    const int32_t first = std::min<int32_t>(count, kMtpRinRing - idx0);
    CUDA_CHECK(cudaMemcpyAsync(d_mtp_rin_hist + static_cast<size_t>(idx0) * hc_dim,
                               d_src, static_cast<size_t>(first) * hc_dim * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));
    if (count > first) {
      CUDA_CHECK(cudaMemcpyAsync(d_mtp_rin_hist,
                                 d_src + static_cast<size_t>(first) * hc_dim,
                                 static_cast<size_t>(count - first) * hc_dim * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream));
    }
  }

  inline void mtp_rin_ring_read_d2d(float* d_dst, int32_t start_pos, int32_t count) {
    if (!d_mtp_rin_hist || !d_dst || count <= 0 || start_pos < 0) return;
    const size_t hc_dim = static_cast<size_t>(cfg.hc_count) * cfg.hidden;
    if (count > kMtpRinRing) count = kMtpRinRing;
    const int32_t idx0 = start_pos % kMtpRinRing;
    const int32_t first = std::min<int32_t>(count, kMtpRinRing - idx0);
    CUDA_CHECK(cudaMemcpyAsync(d_dst,
                               d_mtp_rin_hist + static_cast<size_t>(idx0) * hc_dim,
                               static_cast<size_t>(first) * hc_dim * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));
    if (count > first) {
      CUDA_CHECK(cudaMemcpyAsync(d_dst + static_cast<size_t>(first) * hc_dim,
                                 d_mtp_rin_hist,
                                 static_cast<size_t>(count - first) * hc_dim * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream));
    }
  }

  inline void mtp_rin_ring_read_d2h(float* h_dst, int32_t start_pos, int32_t count) {
    if (!d_mtp_rin_hist || !h_dst || count <= 0 || start_pos < 0) return;
    const size_t hc_dim = static_cast<size_t>(cfg.hc_count) * cfg.hidden;
    if (count > kMtpRinRing) count = kMtpRinRing;
    const int32_t idx0 = start_pos % kMtpRinRing;
    const int32_t first = std::min<int32_t>(count, kMtpRinRing - idx0);
    CUDA_CHECK(cudaMemcpyAsync(h_dst,
                               d_mtp_rin_hist + static_cast<size_t>(idx0) * hc_dim,
                               static_cast<size_t>(first) * hc_dim * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    if (count > first) {
      CUDA_CHECK(cudaMemcpyAsync(h_dst + static_cast<size_t>(first) * hc_dim,
                                 d_mtp_rin_hist,
                                 static_cast<size_t>(count - first) * hc_dim * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream));
    }
  }

  inline void mtp_rin_ring_write_h2d(int32_t start_pos, const float* h_src, int32_t count) {
    if (!d_mtp_rin_hist || !h_src || count <= 0 || start_pos < 0) return;
    const size_t hc_dim = static_cast<size_t>(cfg.hc_count) * cfg.hidden;
    if (count > kMtpRinRing) {
      const int32_t skip = count - kMtpRinRing;
      start_pos += skip;
      h_src += static_cast<size_t>(skip) * hc_dim;
      count = kMtpRinRing;
    }
    const int32_t idx0 = start_pos % kMtpRinRing;
    const int32_t first = std::min<int32_t>(count, kMtpRinRing - idx0);
    CUDA_CHECK(cudaMemcpyAsync(d_mtp_rin_hist + static_cast<size_t>(idx0) * hc_dim,
                               h_src, static_cast<size_t>(first) * hc_dim * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    if (count > first) {
      CUDA_CHECK(cudaMemcpyAsync(d_mtp_rin_hist,
                                 h_src + static_cast<size_t>(first) * hc_dim,
                                 static_cast<size_t>(count - first) * hc_dim * sizeof(float),
                                 cudaMemcpyHostToDevice, stream));
    }
  }

  bool ensure_single_kv_mapped(int32_t need_toks) {
    if (!vmm_kv_enabled) return true;
    const int32_t n = std::max<int32_t>(1, std::min<int32_t>(need_toks, cfg.max_context));
    const size_t hd_data = use_nvfp4_kv ? static_cast<size_t>(cfg.head_dim >> 1) : static_cast<size_t>(cfg.head_dim);
    const size_t kv_bytes = static_cast<size_t>(n) * cfg.n_kv_heads * hd_data;
    const size_t bsc_bytes = static_cast<size_t>(n) * cfg.n_kv_heads * static_cast<size_t>(cfg.head_dim >> 4);
    const size_t sc_bytes = static_cast<size_t>(n) * cfg.n_kv_heads * sizeof(float);
    const size_t qsa_bytes = static_cast<size_t>((n + 3) >> 2) * 128 * sizeof(__half);
    const size_t qsa_l2_bytes = std::min<size_t>(
        qsa_l2_layer_bytes, (static_cast<size_t>((((n + 3) >> 2) + 7) >> 3) + 1u) * kQsaL2SbBytes);  // [LANE-D]
    bool ok = true;
    if (vmm_kv_k.active())       ok = ok && vmm_kv_k.ensure_slot_bytes(0, kv_bytes, stream);
    if (vmm_kv_v.active())       ok = ok && vmm_kv_v.ensure_slot_bytes(0, kv_bytes, stream);
    if (vmm_kv_ksc.active())     ok = ok && vmm_kv_ksc.ensure_slot_bytes(0, bsc_bytes, stream);
    if (vmm_kv_vsc.active())     ok = ok && vmm_kv_vsc.ensure_slot_bytes(0, bsc_bytes, stream);
    if (vmm_kv_ks.active())      ok = ok && vmm_kv_ks.ensure_slot_bytes(0, sc_bytes, stream);
    if (vmm_kv_vs.active())      ok = ok && vmm_kv_vs.ensure_slot_bytes(0, sc_bytes, stream);
    if (vmm_mtp_kv_k.active())   ok = ok && vmm_mtp_kv_k.ensure_slot_bytes(0, kv_bytes, stream);
    if (vmm_mtp_kv_v.active())   ok = ok && vmm_mtp_kv_v.ensure_slot_bytes(0, kv_bytes, stream);
    if (vmm_mtp_kv_ksc.active()) ok = ok && vmm_mtp_kv_ksc.ensure_slot_bytes(0, bsc_bytes, stream);
    if (vmm_mtp_kv_vsc.active()) ok = ok && vmm_mtp_kv_vsc.ensure_slot_bytes(0, bsc_bytes, stream);
    if (vmm_mtp_kv_ks.active())  ok = ok && vmm_mtp_kv_ks.ensure_slot_bytes(0, sc_bytes, stream);
    if (vmm_mtp_kv_vs.active())  ok = ok && vmm_mtp_kv_vs.ensure_slot_bytes(0, sc_bytes, stream);
    if (vmm_qsa_blk_k.active())    ok = ok && vmm_qsa_blk_k.ensure_slot_bytes(0, qsa_bytes, stream);
    if (vmm_qsa_blk_k_l2.active()) ok = ok && vmm_qsa_blk_k_l2.ensure_slot_bytes(0, qsa_l2_bytes, stream);  // [LANE-D]
    if (loop_pack.loaded && cur_single_loop_passes >= 2) {
      const int32_t n_ep = single_active_loop_banks();
      for (int32_t ep = 0; ep < n_ep; ++ep) {
        auto& ls = loop_single_state[ep];
        if (!ls.ready) continue;
        if (ls.vmm_kv_k.active())      ok = ok && ls.vmm_kv_k.ensure_slot_bytes(0, kv_bytes, stream);
        if (ls.vmm_kv_v.active())      ok = ok && ls.vmm_kv_v.ensure_slot_bytes(0, kv_bytes, stream);
        if (ls.vmm_kv_ksc.active())    ok = ok && ls.vmm_kv_ksc.ensure_slot_bytes(0, bsc_bytes, stream);
        if (ls.vmm_kv_vsc.active())    ok = ok && ls.vmm_kv_vsc.ensure_slot_bytes(0, bsc_bytes, stream);
        if (ls.vmm_kv_ks.active())     ok = ok && ls.vmm_kv_ks.ensure_slot_bytes(0, sc_bytes, stream);
        if (ls.vmm_kv_vs.active())     ok = ok && ls.vmm_kv_vs.ensure_slot_bytes(0, sc_bytes, stream);
        if (ls.vmm_qsa_blk_k.active())    ok = ok && ls.vmm_qsa_blk_k.ensure_slot_bytes(0, qsa_bytes, stream);
        if (ls.vmm_qsa_blk_k_l2.active()) ok = ok && ls.vmm_qsa_blk_k_l2.ensure_slot_bytes(0, qsa_l2_bytes, stream);  // [LANE-D]
      }
    }
    if (!ok) {
      fprintf(stderr, "[STRATA-VMM-KV] ERROR: Pool exhausted growing single-seq to %d tokens (mapped=%.1f/%.1f MiB)\n",
              n, vmm_pool.mapped_bytes() / (1024.0 * 1024.0), vmm_pool.cap_bytes() / (1024.0 * 1024.0));
    }
    return ok;
  }

  // Caller must have synchronized `stream` before releasing single-seq pages!
  static inline size_t hip_vmm_keep_pages() {
#ifdef STRATA_HIP_AMD
    static const size_t k = []() -> size_t {
      const char* ev = getenv("STRATA_HIP_VMM_KEEP_PAGES");
      return (ev && ev[0]) ? static_cast<size_t>(std::max(0, atoi(ev))) : 2u;
    }();
    return k;
#else
    return 0u;
#endif
  }

  void release_single_kv() {
    if (!vmm_kv_enabled) return;
    const size_t kp = hip_vmm_keep_pages();
    if (vmm_kv_k.active())       vmm_kv_k.release_slot(0, kp);
    if (vmm_kv_v.active())       vmm_kv_v.release_slot(0, kp);
    if (vmm_kv_ksc.active())     vmm_kv_ksc.release_slot(0, kp);
    if (vmm_kv_vsc.active())     vmm_kv_vsc.release_slot(0, kp);
    if (vmm_kv_ks.active())      vmm_kv_ks.release_slot(0, kp);
    if (vmm_kv_vs.active())      vmm_kv_vs.release_slot(0, kp);
    if (vmm_mtp_kv_k.active())   vmm_mtp_kv_k.release_slot(0);
    if (vmm_mtp_kv_v.active())   vmm_mtp_kv_v.release_slot(0);
    if (vmm_mtp_kv_ksc.active()) vmm_mtp_kv_ksc.release_slot(0);
    if (vmm_mtp_kv_vsc.active()) vmm_mtp_kv_vsc.release_slot(0);
    if (vmm_mtp_kv_ks.active())  vmm_mtp_kv_ks.release_slot(0);
    if (vmm_mtp_kv_vs.active())  vmm_mtp_kv_vs.release_slot(0);
    if (vmm_qsa_blk_k.active())    vmm_qsa_blk_k.release_slot(0);
    if (vmm_qsa_blk_k_l2.active()) vmm_qsa_blk_k_l2.release_slot(0);  // [LANE-D]
    for (int32_t ep = 0; ep < kMaxLoopExtraPasses; ++ep) {
      auto& ls = loop_single_state[ep];
      if (!ls.ready) continue;
      if (ls.vmm_kv_k.active())      ls.vmm_kv_k.release_slot(0);
      if (ls.vmm_kv_v.active())      ls.vmm_kv_v.release_slot(0);
      if (ls.vmm_kv_ksc.active())    ls.vmm_kv_ksc.release_slot(0);
      if (ls.vmm_kv_vsc.active())    ls.vmm_kv_vsc.release_slot(0);
      if (ls.vmm_kv_ks.active())     ls.vmm_kv_ks.release_slot(0);
      if (ls.vmm_kv_vs.active())     ls.vmm_kv_vs.release_slot(0);
      if (ls.vmm_qsa_blk_k.active())    ls.vmm_qsa_blk_k.release_slot(0);
      if (ls.vmm_qsa_blk_k_l2.active()) ls.vmm_qsa_blk_k_l2.release_slot(0);  // [LANE-D]
    }
  }

  bool ensure_slot_kv_mapped(int32_t slot_id, int32_t need_toks) {
    if (!vmm_kv_enabled) return true;
    const int32_t n = std::max<int32_t>(1, std::min<int32_t>(need_toks, cfg.max_context));
    const size_t hd_data = use_batch_nvfp4_kv ? static_cast<size_t>(cfg.head_dim >> 1) : static_cast<size_t>(cfg.head_dim);
    const size_t kv_bytes = static_cast<size_t>(n) * cfg.n_kv_heads * hd_data;
    const size_t bsc_bytes = static_cast<size_t>(n) * cfg.n_kv_heads * static_cast<size_t>(cfg.head_dim >> 4);
    const size_t sc_bytes = static_cast<size_t>(n) * cfg.n_kv_heads * sizeof(float);
    const size_t qsa_bytes = static_cast<size_t>((n + 3) >> 2) * 128 * sizeof(__half);
    const size_t qsa_sbs   = static_cast<size_t>((((n + 3) >> 2) + 7) >> 3);  // [LANE-D]
    const size_t qsa_l2_bytes = std::min<size_t>(qsa_l2_layer_bytes, (qsa_sbs + 1u) * kQsaL2SbBytes);  // [LANE-D]
    const size_t qsa_f8_bytes = std::min<size_t>(qsa_fp8_layer_bytes, qsa_sbs * sizeof(QsaFp8BlkGroup));  // [LANE-D]
    bool ok = true;
    if (vmm_b_kv_k.active())       ok = ok && vmm_b_kv_k.ensure_slot_bytes(slot_id, kv_bytes, stream);
    if (vmm_b_kv_v.active())       ok = ok && vmm_b_kv_v.ensure_slot_bytes(slot_id, kv_bytes, stream);
    if (vmm_b_kv_ksc.active())     ok = ok && vmm_b_kv_ksc.ensure_slot_bytes(slot_id, bsc_bytes, stream);
    if (vmm_b_kv_vsc.active())     ok = ok && vmm_b_kv_vsc.ensure_slot_bytes(slot_id, bsc_bytes, stream);
    if (vmm_b_kv_ks.active())      ok = ok && vmm_b_kv_ks.ensure_slot_bytes(slot_id, sc_bytes, stream);
    if (vmm_b_kv_vs.active())      ok = ok && vmm_b_kv_vs.ensure_slot_bytes(slot_id, sc_bytes, stream);
    if (vmm_b_mtp_kv_k.active())   ok = ok && vmm_b_mtp_kv_k.ensure_slot_bytes(slot_id, kv_bytes, stream);
    if (vmm_b_mtp_kv_v.active())   ok = ok && vmm_b_mtp_kv_v.ensure_slot_bytes(slot_id, kv_bytes, stream);
    if (vmm_b_mtp_kv_ksc.active()) ok = ok && vmm_b_mtp_kv_ksc.ensure_slot_bytes(slot_id, bsc_bytes, stream);
    if (vmm_b_mtp_kv_vsc.active()) ok = ok && vmm_b_mtp_kv_vsc.ensure_slot_bytes(slot_id, bsc_bytes, stream);
    if (vmm_b_mtp_kv_ks.active())  ok = ok && vmm_b_mtp_kv_ks.ensure_slot_bytes(slot_id, sc_bytes, stream);
    if (vmm_b_mtp_kv_vs.active())  ok = ok && vmm_b_mtp_kv_vs.ensure_slot_bytes(slot_id, sc_bytes, stream);
    if (vmm_b_qsa_blk_k.active())    ok = ok && vmm_b_qsa_blk_k.ensure_slot_bytes(slot_id, qsa_bytes, stream);
    if (vmm_b_qsa_blk_k_l2.active()) ok = ok && vmm_b_qsa_blk_k_l2.ensure_slot_bytes(slot_id, qsa_l2_bytes, stream);  // [LANE-D]
    if (vmm_b_qsa_blk_k_f8.active()) ok = ok && vmm_b_qsa_blk_k_f8.ensure_slot_bytes(slot_id, qsa_f8_bytes, stream);  // [LANE-D]
    if (loop_pack.loaded) {
      const int32_t n_ep = slot_active_loop_banks(slot_id);
      for (int32_t ep = 0; ep < n_ep; ++ep) {
        auto& lb = loop_batch_state[ep];
        if (!lb.ready) continue;
        if (lb.vmm_b_kv_k.active())      ok = ok && lb.vmm_b_kv_k.ensure_slot_bytes(slot_id, kv_bytes, stream);
        if (lb.vmm_b_kv_v.active())      ok = ok && lb.vmm_b_kv_v.ensure_slot_bytes(slot_id, kv_bytes, stream);
        if (lb.vmm_b_kv_ksc.active())    ok = ok && lb.vmm_b_kv_ksc.ensure_slot_bytes(slot_id, bsc_bytes, stream);
        if (lb.vmm_b_kv_vsc.active())    ok = ok && lb.vmm_b_kv_vsc.ensure_slot_bytes(slot_id, bsc_bytes, stream);
        if (lb.vmm_b_kv_ks.active())     ok = ok && lb.vmm_b_kv_ks.ensure_slot_bytes(slot_id, sc_bytes, stream);
        if (lb.vmm_b_kv_vs.active())     ok = ok && lb.vmm_b_kv_vs.ensure_slot_bytes(slot_id, sc_bytes, stream);
        if (lb.vmm_b_qsa_blk_k.active())    ok = ok && lb.vmm_b_qsa_blk_k.ensure_slot_bytes(slot_id, qsa_bytes, stream);
        if (lb.vmm_b_qsa_blk_k_l2.active()) ok = ok && lb.vmm_b_qsa_blk_k_l2.ensure_slot_bytes(slot_id, qsa_l2_bytes, stream);  // [LANE-D]
        if (lb.vmm_b_qsa_blk_k_f8.active()) ok = ok && lb.vmm_b_qsa_blk_k_f8.ensure_slot_bytes(slot_id, qsa_f8_bytes, stream);  // [LANE-D]
      }
    }
    if (!ok) {
      fprintf(stderr, "[STRATA-VMM-KV] ERROR: Pool exhausted growing slot %d to %d tokens (mapped=%.1f/%.1f MiB)\n",
              slot_id, n, vmm_pool.mapped_bytes() / (1024.0 * 1024.0), vmm_pool.cap_bytes() / (1024.0 * 1024.0));
    }
    return ok;
  }

  void release_batch_slot(int32_t slot_id) {
    if (slot_id < 0) return;
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
    if (photon.loaded && slot_id < kPhotonLazyMaxSlots) {
      if (photon.lazy_slots[slot_id].active) {
        photon.lazy_slots[slot_id].clear();
        if (stream && photon.d_exact_blk_mask && photon.blk_excess_cap > 0) {
          CUDA_CHECK(cudaMemsetAsync(
              photon.d_exact_blk_mask + static_cast<size_t>(slot_id) * static_cast<size_t>(photon.blk_excess_cap),
              1, static_cast<size_t>(photon.blk_excess_cap), stream));
        }
      }
      if (photon.anchor_owner_slot == slot_id) photon.anchor_owner_slot = -1;
    }
#endif
    if (static_cast<size_t>(slot_id) < slot_mtp_kv_len.size()) slot_mtp_kv_len[static_cast<size_t>(slot_id)] = -1;
    if (static_cast<size_t>(slot_id) < df2.slot_kv_len.size()) df2.slot_kv_len[static_cast<size_t>(slot_id)] = -1;
    df2_dyn_ctx_reset_slot(slot_id);  // [W6-A]
    sdl_hist_reset_slot(slot_id);     // [W7-A]
    {
      std::lock_guard<std::mutex> orb_lk(orbital_c2c.mu);
      orbital_c2c.clear_slot(slot_id);
    }
    if (slot_id >= 0 && slot_id < kMaxBatchSlots) {
      std::lock_guard<std::mutex> gm_lk(gm_mu);
      if (slot_async_gram_active[slot_id] != 0u) {
        slot_async_gram_active[slot_id] = 0u;
        if (async_gram_active_count > 0) --async_gram_active_count;
      }
      slot_async_gram_gen[slot_id] = 0ULL;
#ifdef STRATA_GPU
      if (gm_rt.initialized && stream != nullptr) {
        (void)gm_rt.set_slot_state(slot_id, 0ULL, false, stream);
        (void)gm_rt.clear_slot_carryover(slot_id, stream);
      }
#endif
    }
#ifdef STRATA_GPU
    if (hd_spec_rt.d_streak != nullptr && stream != nullptr &&
        slot_id >= 0 && slot_id < strata::hyperdrive::kHdMaxSlots) {
      CUDA_CHECK(cudaMemsetAsync(&hd_spec_rt.d_streak->streak[slot_id], 0, sizeof(int32_t), stream));
    }
#endif
    if (static_cast<size_t>(slot_id) < slot_tok_hists.size()) slot_tok_hists[static_cast<size_t>(slot_id)].clear();
    if (static_cast<size_t>(slot_id) < slot_suffix_caches.size()) {
      auto& sc_rel = slot_suffix_caches[static_cast<size_t>(slot_id)];
      if (cfg.suffix_lookup && shared_sam_enabled() && sc_rel.cur_toks.size() >= 4) {
        shared_suffix_cache.ingest_span(sc_rel.cur_toks.data(), static_cast<int32_t>(sc_rel.cur_toks.size()));
      }
      sc_rel.clear_all();
    }
    shadow_reset_slot(slot_id);
    if (slot_id >= 0 && slot_id < kMaxBatchSlots) {
      slot_exp_race_seed[slot_id] = 0ULL;
    }
    const float def_yf = dynamic_yarn_enabled ? 1.0f : yarn_factor;
    if (static_cast<size_t>(slot_id) < slot_yarn_factors.size()) slot_yarn_factors[static_cast<size_t>(slot_id)] = def_yf;
    if (static_cast<size_t>(slot_id) < slot_loop_passes.size()) {
      slot_loop_passes[static_cast<size_t>(slot_id)] = loop_pack.loaded ? loop_pack.default_passes : 1;
    }
    if (static_cast<size_t>(slot_id) < slot_last_top1_prob.size()) {
      slot_last_top1_prob[static_cast<size_t>(slot_id)] = 0.5f;
    }
    if (static_cast<size_t>(slot_id) < slot_last_margin.size()) {
      slot_last_margin[static_cast<size_t>(slot_id)] = 1.0f;
    }
    if (static_cast<size_t>(slot_id) < slot_attn_escalate.size()) {
      slot_attn_escalate[static_cast<size_t>(slot_id)] = 0u;
    }
    if (static_cast<size_t>(slot_id) < slot_loop_cd_omegas.size()) {
      slot_loop_cd_omegas[static_cast<size_t>(slot_id)] = default_loop_cd_omega;
    }
    if (stream && slot_id < batch_pool_cap) {
      if (static_cast<size_t>(slot_id) < slot_rope_deltas.size()) slot_rope_deltas[static_cast<size_t>(slot_id)] = 0;
      if (d_b_yarn_factor && h_b_yarn_pinned) {
        h_b_yarn_pinned[slot_id] = def_yf;
        CUDA_CHECK(cudaMemcpyAsync(d_b_yarn_factor + slot_id, h_b_yarn_pinned + slot_id, sizeof(float), cudaMemcpyHostToDevice, stream));
      }
      if (d_b_loop_cd_omega && h_b_loop_cd_omega_pinned) {
        h_b_loop_cd_omega_pinned[slot_id] = default_loop_cd_omega;
        CUDA_CHECK(cudaMemcpyAsync(d_b_loop_cd_omega + slot_id, h_b_loop_cd_omega_pinned + slot_id, sizeof(float), cudaMemcpyHostToDevice, stream));
      }
      if (d_b_rope_delta && h_b_rope_delta_pinned) {
        h_b_rope_delta_pinned[slot_id] = 0;
        CUDA_CHECK(cudaMemcpyAsync(d_b_rope_delta + slot_id, h_b_rope_delta_pinned + slot_id, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      }
      if (d_b_mtp_qsa_n_sel) CUDA_CHECK(cudaMemsetAsync(d_b_mtp_qsa_n_sel + slot_id, 0xFF, sizeof(int32_t), stream));
      if (d_b_mtp_qsa_tail0) CUDA_CHECK(cudaMemsetAsync(d_b_mtp_qsa_tail0 + slot_id, 0xFF, sizeof(int32_t), stream));
    }
    if (!vmm_kv_enabled) return;
    bool any_mapped =
        vmm_b_kv_k.has_mapped_pages(slot_id) || vmm_b_kv_v.has_mapped_pages(slot_id) ||
        vmm_b_kv_ksc.has_mapped_pages(slot_id) || vmm_b_kv_vsc.has_mapped_pages(slot_id) ||
        vmm_b_kv_ks.has_mapped_pages(slot_id) || vmm_b_kv_vs.has_mapped_pages(slot_id) ||
        vmm_b_mtp_kv_k.has_mapped_pages(slot_id) || vmm_b_mtp_kv_v.has_mapped_pages(slot_id) ||
        vmm_b_mtp_kv_ksc.has_mapped_pages(slot_id) || vmm_b_mtp_kv_vsc.has_mapped_pages(slot_id) ||
        vmm_b_mtp_kv_ks.has_mapped_pages(slot_id) || vmm_b_mtp_kv_vs.has_mapped_pages(slot_id) ||
        vmm_b_qsa_blk_k.has_mapped_pages(slot_id) ||
        vmm_b_qsa_blk_k_l2.has_mapped_pages(slot_id) || vmm_b_qsa_blk_k_f8.has_mapped_pages(slot_id);  // [LANE-D]
    for (int32_t ep = 0; ep < kMaxLoopExtraPasses && !any_mapped; ++ep) {
      const auto& lb = loop_batch_state[ep];
      if (!lb.ready) continue;
      any_mapped = lb.vmm_b_kv_k.has_mapped_pages(slot_id) || lb.vmm_b_kv_v.has_mapped_pages(slot_id) ||
                   lb.vmm_b_kv_ksc.has_mapped_pages(slot_id) || lb.vmm_b_kv_vsc.has_mapped_pages(slot_id) ||
                   lb.vmm_b_kv_ks.has_mapped_pages(slot_id) || lb.vmm_b_kv_vs.has_mapped_pages(slot_id) ||
                   lb.vmm_b_qsa_blk_k.has_mapped_pages(slot_id) ||
                   lb.vmm_b_qsa_blk_k_l2.has_mapped_pages(slot_id) || lb.vmm_b_qsa_blk_k_f8.has_mapped_pages(slot_id);  // [LANE-D]
    }
    if (!any_mapped) return;
    if (stream) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      batch_async_tail_pending = false;
    }
    const size_t kp = (slot_id == 0) ? hip_vmm_keep_pages() : 0u;
    vmm_b_kv_k.release_slot(slot_id, kp);
    vmm_b_kv_v.release_slot(slot_id, kp);
    vmm_b_kv_ksc.release_slot(slot_id, kp);
    vmm_b_kv_vsc.release_slot(slot_id, kp);
    vmm_b_kv_ks.release_slot(slot_id, kp);
    vmm_b_kv_vs.release_slot(slot_id, kp);
    vmm_b_mtp_kv_k.release_slot(slot_id);
    vmm_b_mtp_kv_v.release_slot(slot_id);
    vmm_b_mtp_kv_ksc.release_slot(slot_id);
    vmm_b_mtp_kv_vsc.release_slot(slot_id);
    vmm_b_mtp_kv_ks.release_slot(slot_id);
    vmm_b_mtp_kv_vs.release_slot(slot_id);
    vmm_b_qsa_blk_k.release_slot(slot_id);
    vmm_b_qsa_blk_k_l2.release_slot(slot_id);  // [LANE-D]
    vmm_b_qsa_blk_k_f8.release_slot(slot_id);  // [LANE-D]
    for (int32_t ep = 0; ep < kMaxLoopExtraPasses; ++ep) {
      auto& lb = loop_batch_state[ep];
      if (!lb.ready) continue;
      if (lb.vmm_b_kv_k.active())      lb.vmm_b_kv_k.release_slot(slot_id);
      if (lb.vmm_b_kv_v.active())      lb.vmm_b_kv_v.release_slot(slot_id);
      if (lb.vmm_b_kv_ksc.active())    lb.vmm_b_kv_ksc.release_slot(slot_id);
      if (lb.vmm_b_kv_vsc.active())    lb.vmm_b_kv_vsc.release_slot(slot_id);
      if (lb.vmm_b_kv_ks.active())     lb.vmm_b_kv_ks.release_slot(slot_id);
      if (lb.vmm_b_kv_vs.active())     lb.vmm_b_kv_vs.release_slot(slot_id);
      if (lb.vmm_b_qsa_blk_k.active())    lb.vmm_b_qsa_blk_k.release_slot(slot_id);
      if (lb.vmm_b_qsa_blk_k_l2.active()) lb.vmm_b_qsa_blk_k_l2.release_slot(slot_id);  // [LANE-D]
      if (lb.vmm_b_qsa_blk_k_f8.active()) lb.vmm_b_qsa_blk_k_f8.release_slot(slot_id);  // [LANE-D]
    }
    reset_pending_gdn_slot(slot_id);
  }

  // Release ALL VMM KV physical pages across single-seq, batch slots, and extra loop passes (keep_pages = 0)
  // while keeping every reserved va_base & captured CUDA/HIP Graph intact! Caller must have synced GPU.
  void release_all_vmm_kv_for_sleep() {
    if (!vmm_kv_enabled) return;
    if (vmm_kv_k.active())         vmm_kv_k.release_slot(0, 0);
    if (vmm_kv_v.active())         vmm_kv_v.release_slot(0, 0);
    if (vmm_kv_ksc.active())       vmm_kv_ksc.release_slot(0, 0);
    if (vmm_kv_vsc.active())       vmm_kv_vsc.release_slot(0, 0);
    if (vmm_kv_ks.active())        vmm_kv_ks.release_slot(0, 0);
    if (vmm_kv_vs.active())        vmm_kv_vs.release_slot(0, 0);
    if (vmm_mtp_kv_k.active())     vmm_mtp_kv_k.release_slot(0, 0);
    if (vmm_mtp_kv_v.active())     vmm_mtp_kv_v.release_slot(0, 0);
    if (vmm_mtp_kv_ksc.active())   vmm_mtp_kv_ksc.release_slot(0, 0);
    if (vmm_mtp_kv_vsc.active())   vmm_mtp_kv_vsc.release_slot(0, 0);
    if (vmm_mtp_kv_ks.active())    vmm_mtp_kv_ks.release_slot(0, 0);
    if (vmm_mtp_kv_vs.active())    vmm_mtp_kv_vs.release_slot(0, 0);
    if (vmm_qsa_blk_k.active())    vmm_qsa_blk_k.release_slot(0, 0);
    if (vmm_qsa_blk_k_l2.active()) vmm_qsa_blk_k_l2.release_slot(0, 0);
    for (int32_t ep = 0; ep < kMaxLoopExtraPasses; ++ep) {
      auto& ls = loop_single_state[ep];
      if (!ls.ready) continue;
      if (ls.vmm_kv_k.active())         ls.vmm_kv_k.release_slot(0, 0);
      if (ls.vmm_kv_v.active())         ls.vmm_kv_v.release_slot(0, 0);
      if (ls.vmm_kv_ksc.active())       ls.vmm_kv_ksc.release_slot(0, 0);
      if (ls.vmm_kv_vsc.active())       ls.vmm_kv_vsc.release_slot(0, 0);
      if (ls.vmm_kv_ks.active())        ls.vmm_kv_ks.release_slot(0, 0);
      if (ls.vmm_kv_vs.active())        ls.vmm_kv_vs.release_slot(0, 0);
      if (ls.vmm_qsa_blk_k.active())    ls.vmm_qsa_blk_k.release_slot(0, 0);
      if (ls.vmm_qsa_blk_k_l2.active()) ls.vmm_qsa_blk_k_l2.release_slot(0, 0);
    }
    for (int32_t s = 0; s < batch_pool_cap; ++s) {
      if (vmm_b_kv_k.active())         vmm_b_kv_k.release_slot(s, 0);
      if (vmm_b_kv_v.active())         vmm_b_kv_v.release_slot(s, 0);
      if (vmm_b_kv_ksc.active())       vmm_b_kv_ksc.release_slot(s, 0);
      if (vmm_b_kv_vsc.active())       vmm_b_kv_vsc.release_slot(s, 0);
      if (vmm_b_kv_ks.active())        vmm_b_kv_ks.release_slot(s, 0);
      if (vmm_b_kv_vs.active())        vmm_b_kv_vs.release_slot(s, 0);
      if (vmm_b_mtp_kv_k.active())     vmm_b_mtp_kv_k.release_slot(s, 0);
      if (vmm_b_mtp_kv_v.active())     vmm_b_mtp_kv_v.release_slot(s, 0);
      if (vmm_b_mtp_kv_ksc.active())   vmm_b_mtp_kv_ksc.release_slot(s, 0);
      if (vmm_b_mtp_kv_vsc.active())   vmm_b_mtp_kv_vsc.release_slot(s, 0);
      if (vmm_b_mtp_kv_ks.active())    vmm_b_mtp_kv_ks.release_slot(s, 0);
      if (vmm_b_mtp_kv_vs.active())    vmm_b_mtp_kv_vs.release_slot(s, 0);
      if (vmm_b_qsa_blk_k.active())    vmm_b_qsa_blk_k.release_slot(s, 0);
      if (vmm_b_qsa_blk_k_l2.active()) vmm_b_qsa_blk_k_l2.release_slot(s, 0);
      if (vmm_b_qsa_blk_k_f8.active()) vmm_b_qsa_blk_k_f8.release_slot(s, 0);
      for (int32_t ep = 0; ep < kMaxLoopExtraPasses; ++ep) {
        auto& lb = loop_batch_state[ep];
        if (!lb.ready || s >= lb.cap) continue;
        if (lb.vmm_b_kv_k.active())         lb.vmm_b_kv_k.release_slot(s, 0);
        if (lb.vmm_b_kv_v.active())         lb.vmm_b_kv_v.release_slot(s, 0);
        if (lb.vmm_b_kv_ksc.active())       lb.vmm_b_kv_ksc.release_slot(s, 0);
        if (lb.vmm_b_kv_vsc.active())       lb.vmm_b_kv_vsc.release_slot(s, 0);
        if (lb.vmm_b_kv_ks.active())        lb.vmm_b_kv_ks.release_slot(s, 0);
        if (lb.vmm_b_kv_vs.active())        lb.vmm_b_kv_vs.release_slot(s, 0);
        if (lb.vmm_b_qsa_blk_k.active())    lb.vmm_b_qsa_blk_k.release_slot(s, 0);
        if (lb.vmm_b_qsa_blk_k_l2.active()) lb.vmm_b_qsa_blk_k_l2.release_slot(s, 0);
        if (lb.vmm_b_qsa_blk_k_f8.active()) lb.vmm_b_qsa_blk_k_f8.release_slot(s, 0);
      }
    }
    vmm_pool.trim_free_cache();
  }

  void destroy_vmm_batch_sets() {
    if (vmm_b_kv_k.active())       { d_b_kv_k_f8 = nullptr; vmm_b_kv_k.destroy(); }
    if (vmm_b_kv_v.active())       { d_b_kv_v_f8 = nullptr; vmm_b_kv_v.destroy(); }
    if (vmm_b_kv_ksc.active())     { d_b_kv_ksc_f4 = nullptr; vmm_b_kv_ksc.destroy(); }
    if (vmm_b_kv_vsc.active())     { d_b_kv_vsc_f4 = nullptr; vmm_b_kv_vsc.destroy(); }
    if (vmm_b_kv_ks.active())      { d_b_kv_ks_f8 = nullptr; vmm_b_kv_ks.destroy(); }
    if (vmm_b_kv_vs.active())      { d_b_kv_vs_f8 = nullptr; vmm_b_kv_vs.destroy(); }
    if (vmm_b_mtp_kv_k.active())   { d_b_mtp_kv_k_f8 = nullptr; vmm_b_mtp_kv_k.destroy(); }
    if (vmm_b_mtp_kv_v.active())   { d_b_mtp_kv_v_f8 = nullptr; vmm_b_mtp_kv_v.destroy(); }
    if (vmm_b_mtp_kv_ksc.active()) { d_b_mtp_kv_ksc_f4 = nullptr; vmm_b_mtp_kv_ksc.destroy(); }
    if (vmm_b_mtp_kv_vsc.active()) { d_b_mtp_kv_vsc_f4 = nullptr; vmm_b_mtp_kv_vsc.destroy(); }
    if (vmm_b_mtp_kv_ks.active())  { d_b_mtp_kv_ks_f8 = nullptr; vmm_b_mtp_kv_ks.destroy(); }
    if (vmm_b_mtp_kv_vs.active())  { d_b_mtp_kv_vs_f8 = nullptr; vmm_b_mtp_kv_vs.destroy(); }
    if (vmm_b_qsa_blk_k.active())    { d_b_qsa_blk_k = nullptr;    vmm_b_qsa_blk_k.destroy(); }
    if (vmm_b_qsa_blk_k_l2.active()) { d_b_qsa_blk_k_l2 = nullptr; vmm_b_qsa_blk_k_l2.destroy(); }  // [LANE-D]
    if (vmm_b_qsa_blk_k_f8.active()) { d_b_qsa_blk_k_f8 = nullptr; vmm_b_qsa_blk_k_f8.destroy(); }  // [LANE-D]
    destroy_loop_batch_state();
  }

  void destroy_vmm_single_sets() {
    if (vmm_kv_k.active())       { std::fill(d_kv_k_f8.begin(), d_kv_k_f8.end(), nullptr); vmm_kv_k.destroy(); }
    if (vmm_kv_v.active())       { std::fill(d_kv_v_f8.begin(), d_kv_v_f8.end(), nullptr); vmm_kv_v.destroy(); }
    if (vmm_kv_ksc.active())     { std::fill(d_kv_ksc_f4.begin(), d_kv_ksc_f4.end(), nullptr); vmm_kv_ksc.destroy(); }
    if (vmm_kv_vsc.active())     { std::fill(d_kv_vsc_f4.begin(), d_kv_vsc_f4.end(), nullptr); vmm_kv_vsc.destroy(); }
    if (vmm_kv_ks.active())      { std::fill(d_kv_ks_f8.begin(), d_kv_ks_f8.end(), nullptr); vmm_kv_ks.destroy(); }
    if (vmm_kv_vs.active())      { std::fill(d_kv_vs_f8.begin(), d_kv_vs_f8.end(), nullptr); vmm_kv_vs.destroy(); }
    if (vmm_mtp_kv_k.active())   { d_mtp_kv_k_f8 = nullptr; vmm_mtp_kv_k.destroy(); }
    if (vmm_mtp_kv_v.active())   { d_mtp_kv_v_f8 = nullptr; vmm_mtp_kv_v.destroy(); }
    if (vmm_mtp_kv_ksc.active()) { d_mtp_kv_ksc_f4 = nullptr; vmm_mtp_kv_ksc.destroy(); }
    if (vmm_mtp_kv_vsc.active()) { d_mtp_kv_vsc_f4 = nullptr; vmm_mtp_kv_vsc.destroy(); }
    if (vmm_mtp_kv_ks.active())  { d_mtp_kv_ks_f8 = nullptr; vmm_mtp_kv_ks.destroy(); }
    if (vmm_mtp_kv_vs.active())  { d_mtp_kv_vs_f8 = nullptr; vmm_mtp_kv_vs.destroy(); }
    if (vmm_qsa_blk_k.active())    { d_qsa_blk_k = nullptr;    vmm_qsa_blk_k.destroy(); }
    if (vmm_qsa_blk_k_l2.active()) { d_qsa_blk_k_l2 = nullptr; vmm_qsa_blk_k_l2.destroy(); }  // [LANE-D]
    destroy_loop_single_state();
  }

  void destroy_loop_graphs() {
    if (stream != nullptr) {
      cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
        cudaStreamSynchronize(stream);
      }
    }
    for (int ep = 0; ep < kMaxLoopExtraPasses; ++ep) {
      for (int m = 0; m <= kMaxVerifyM; ++m) {
        if (loop_decode_graph_execs[ep][m]) { cudaGraphExecDestroy(loop_decode_graph_execs[ep][m]); loop_decode_graph_execs[ep][m] = nullptr; }
        if (loop_decode_graphs[ep][m])      { cudaGraphDestroy(loop_decode_graphs[ep][m]);          loop_decode_graphs[ep][m] = nullptr; }
        loop_graph_captured[ep][m] = false;
        if (loop_rollback_graph_execs[ep][m]) { cudaGraphExecDestroy(loop_rollback_graph_execs[ep][m]); loop_rollback_graph_execs[ep][m] = nullptr; }
        if (loop_rollback_graphs[ep][m])      { cudaGraphDestroy(loop_rollback_graphs[ep][m]);          loop_rollback_graphs[ep][m] = nullptr; }
        loop_rollback_captured[ep][m] = false;
      }
      for (int b = 0; b <= kMaxBatchSlots; ++b) {
        if (loop_batch_graph_execs[ep][b]) { cudaGraphExecDestroy(loop_batch_graph_execs[ep][b]); loop_batch_graph_execs[ep][b] = nullptr; }
        if (loop_batch_graphs[ep][b])      { cudaGraphDestroy(loop_batch_graphs[ep][b]);          loop_batch_graphs[ep][b] = nullptr; }
        loop_batch_graph_captured[ep][b] = false;
        if (loop_batch_rb_ragged_graph_execs[ep][b]) { cudaGraphExecDestroy(loop_batch_rb_ragged_graph_execs[ep][b]); loop_batch_rb_ragged_graph_execs[ep][b] = nullptr; }
        if (loop_batch_rb_ragged_graphs[ep][b])      { cudaGraphDestroy(loop_batch_rb_ragged_graphs[ep][b]);          loop_batch_rb_ragged_graphs[ep][b] = nullptr; }
        loop_batch_rb_ragged_captured[ep][b] = false;
        for (int s = 0; s <= kMaxBatchDraftK + 1; ++s) {
          if (loop_batch_ver_graph_execs[ep][b][s]) { cudaGraphExecDestroy(loop_batch_ver_graph_execs[ep][b][s]); loop_batch_ver_graph_execs[ep][b][s] = nullptr; }
          if (loop_batch_ver_graphs[ep][b][s])      { cudaGraphDestroy(loop_batch_ver_graphs[ep][b][s]);          loop_batch_ver_graphs[ep][b][s] = nullptr; }
          loop_batch_ver_captured[ep][b][s] = false;
          if (loop_batch_rb_graph_execs[ep][b][s])  { cudaGraphExecDestroy(loop_batch_rb_graph_execs[ep][b][s]);  loop_batch_rb_graph_execs[ep][b][s] = nullptr; }
          if (loop_batch_rb_graphs[ep][b][s])       { cudaGraphDestroy(loop_batch_rb_graphs[ep][b][s]);           loop_batch_rb_graphs[ep][b][s] = nullptr; }
          loop_batch_rb_captured[ep][b][s] = false;
        }
      }
    }
    // Ragged batch verify graphs with batch_T >= 2 (((rkey >> 24) & 0x7) != 0)
    // OR ver_half_mode == 1 (((rkey >> 27) & 0x1) != 0) capture loop_pack scratch pointers!
    for (auto it = batch_ver_ragged_graphs.begin(); it != batch_ver_ragged_graphs.end(); ) {
      if ((((it->first >> 24) & 0x7ULL) != 0ULL) || (((it->first >> 27) & 0x1ULL) != 0ULL)) {
        if (it->second.second) cudaGraphExecDestroy(it->second.second);
        if (it->second.first)  cudaGraphDestroy(it->second.first);
        it = batch_ver_ragged_graphs.erase(it);
      } else {
        ++it;
      }
    }
    // Single-sequence prefill graphs with eff_loop_T >= 2 (((gkey >> 28) & 0xF) >= 2) capture loop_pack scratch pointers!
    for (auto it = prefill_graphs.begin(); it != prefill_graphs.end(); ) {
      if (((it->first >> 28) & 0xFULL) >= 2ULL) {
        if (it->second.second) cudaGraphExecDestroy(it->second.second);
        if (it->second.first)  cudaGraphDestroy(it->second.first);
        it = prefill_graphs.erase(it);
      } else {
        ++it;
      }
    }
    // [GCPU Upgrade #1] Destroy pooled CUDA 12.4+ Conditional-IF loop-halt graphs
    loop_cond_pool.destroy(stream);
    loop_cond_failed_keys.clear();
    ::strata_sdl_invalidate_or_destroy(this, false);
  }

  void destroy_loop_single_state() {
    for (int ep = 0; ep < kMaxLoopExtraPasses; ++ep) {
      auto& ls = loop_single_state[ep];
      if (ls.vmm_kv_k.active())      ls.vmm_kv_k.destroy();
      if (ls.vmm_kv_v.active())      ls.vmm_kv_v.destroy();
      if (ls.vmm_kv_ksc.active())    ls.vmm_kv_ksc.destroy();
      if (ls.vmm_kv_vsc.active())    ls.vmm_kv_vsc.destroy();
      if (ls.vmm_kv_ks.active())     ls.vmm_kv_ks.destroy();
      if (ls.vmm_kv_vs.active())     ls.vmm_kv_vs.destroy();
      const bool qsa_was_vmm = ls.vmm_qsa_blk_k.active();
      if (qsa_was_vmm)                  { ls.d_qsa_blk_k = nullptr; ls.vmm_qsa_blk_k.destroy(); }
      if (ls.vmm_qsa_blk_k_l2.active()) { ls.d_qsa_blk_k_l2 = nullptr; ls.vmm_qsa_blk_k_l2.destroy(); }  // [LANE-D]
      if (ls.d_qsa_blk_k)               { cudaFree(ls.d_qsa_blk_k); ls.d_qsa_blk_k = nullptr; }
      if (ls.d_qsa_blk_k_l2)            { cudaFree(ls.d_qsa_blk_k_l2); ls.d_qsa_blk_k_l2 = nullptr; }    // [LANE-D]
      if (ls.d_qsa_raw_k)               { cudaFree(ls.d_qsa_raw_k); ls.d_qsa_raw_k = nullptr; }
      if (ls.d_kv_nonvmm_buf)        { cudaFree(ls.d_kv_nonvmm_buf); ls.d_kv_nonvmm_buf = nullptr; }
      if (ls.d_gdn_conv_raw)         { cudaFree(ls.d_gdn_conv_raw); ls.d_gdn_conv_raw = nullptr; }
      if (ls.d_gdn_S_raw)            { cudaFree(ls.d_gdn_S_raw); ls.d_gdn_S_raw = nullptr; }
      if (ls.d_gdn_conv_bak)         { cudaFree(ls.d_gdn_conv_bak); ls.d_gdn_conv_bak = nullptr; }
      if (ls.d_gdn_S_bak)            { cudaFree(ls.d_gdn_S_bak); ls.d_gdn_S_bak = nullptr; }
      if (ls.d_ver_qkv)              { cudaFree(ls.d_ver_qkv); ls.d_ver_qkv = nullptr; }
      if (ls.d_ver_qkv_act)          { cudaFree(ls.d_ver_qkv_act); ls.d_ver_qkv_act = nullptr; }
      if (ls.d_ver_beta)             { cudaFree(ls.d_ver_beta); ls.d_ver_beta = nullptr; }
      if (ls.d_ver_alpha)            { cudaFree(ls.d_ver_alpha); ls.d_ver_alpha = nullptr; }
      ls.d_gdn_conv.clear(); ls.d_gdn_S.clear();
      ls.d_kv_k_f8.clear(); ls.d_kv_v_f8.clear();
      ls.d_kv_ksc_f4.clear(); ls.d_kv_vsc_f4.clear();
      ls.d_kv_ks_f8.clear(); ls.d_kv_vs_f8.clear();
      ls.d_kv_k_h.clear(); ls.d_kv_v_h.clear();
      ls.d_kv_k.clear(); ls.d_kv_v.clear();
      ls.ready = false;
    }
  }

  void destroy_loop_batch_state() {
    for (int ep = 0; ep < kMaxLoopExtraPasses; ++ep) {
      auto& lb = loop_batch_state[ep];
      if (lb.vmm_b_kv_k.active())      { lb.d_b_kv_k_f8 = nullptr; lb.vmm_b_kv_k.destroy(); }
      if (lb.vmm_b_kv_v.active())      { lb.d_b_kv_v_f8 = nullptr; lb.vmm_b_kv_v.destroy(); }
      if (lb.vmm_b_kv_ksc.active())    { lb.d_b_kv_ksc_f4 = nullptr; lb.vmm_b_kv_ksc.destroy(); }
      if (lb.vmm_b_kv_vsc.active())    { lb.d_b_kv_vsc_f4 = nullptr; lb.vmm_b_kv_vsc.destroy(); }
      if (lb.vmm_b_kv_ks.active())     { lb.d_b_kv_ks_f8 = nullptr; lb.vmm_b_kv_ks.destroy(); }
      if (lb.vmm_b_kv_vs.active())     { lb.d_b_kv_vs_f8 = nullptr; lb.vmm_b_kv_vs.destroy(); }
      if (lb.vmm_b_qsa_blk_k.active())    { lb.d_b_qsa_blk_k = nullptr;    lb.vmm_b_qsa_blk_k.destroy(); }
      if (lb.vmm_b_qsa_blk_k_l2.active()) { lb.d_b_qsa_blk_k_l2 = nullptr; lb.vmm_b_qsa_blk_k_l2.destroy(); }  // [LANE-D]
      if (lb.vmm_b_qsa_blk_k_f8.active()) { lb.d_b_qsa_blk_k_f8 = nullptr; lb.vmm_b_qsa_blk_k_f8.destroy(); }  // [LANE-D]
      auto df = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
      df(lb.d_b_gdn_conv); df(lb.d_b_gdn_S);
      df(lb.d_b_gdn_conv_bak); df(lb.d_b_gdn_S_bak);
      df(lb.d_b_gdn_pend_k); df(lb.d_b_gdn_pend_v); df(lb.d_b_gdn_pend_gb);
      df(lb.d_b_gdn_pend_cnt); df(lb.d_b_gdn_pend_bank); df(lb.d_b_gdn_pend_alt);
      df(lb.d_b_ver_qkv); df(lb.d_b_ver_qkv_act);
      df(lb.d_b_ver_beta); df(lb.d_b_ver_alpha);
      df(lb.d_b_kv_k_f8); df(lb.d_b_kv_v_f8);
      df(lb.d_b_kv_ksc_f4); df(lb.d_b_kv_vsc_f4);
      df(lb.d_b_kv_ks_f8); df(lb.d_b_kv_vs_f8);
      df(lb.d_b_kv_k_h); df(lb.d_b_kv_v_h);
      df(lb.d_b_kv_k); df(lb.d_b_kv_v);
      df(lb.d_b_qsa_blk_k); df(lb.d_b_qsa_raw_k);
      df(lb.d_b_qsa_blk_k_l2); df(lb.d_b_qsa_blk_k_f8);  // [LANE-D]
      lb.cap = 0;
      lb.ver_bak_cap = 0;
      lb.ready = false;
    }
  }

  bool init_loop_single_state() {
    destroy_loop_single_state();
    if (!loop_pack.loaded || loop_pack.max_passes < 2) return false;
    int32_t lin_first = -1, lin_cnt = 0;
    int32_t full_first = -1, full_cnt = 0;
    for (int32_t il = loop_pack.core_start; il < loop_pack.core_end; ++il) {
      const auto& L = layers[static_cast<size_t>(il)];
      if (L.is_full) {
        if (full_first < 0) full_first = L.state_index;
        else if (L.state_index != full_first + full_cnt) {
          fprintf(stderr, "[STRATA-LOOP] ERROR: non-contiguous core full state_index at L%d\n", il);
          return false;
        }
        ++full_cnt;
      } else {
        if (lin_first < 0) lin_first = L.state_index;
        else if (L.state_index != lin_first + lin_cnt) {
          fprintf(stderr, "[STRATA-LOOP] ERROR: non-contiguous core linear state_index at L%d\n", il);
          return false;
        }
        ++lin_cnt;
      }
    }
    loop_core_lin_first  = (lin_first >= 0) ? lin_first : 0;
    loop_n_core_lin      = lin_cnt;
    loop_core_full_first = (full_first >= 0) ? full_first : 0;
    loop_n_core_full     = full_cnt;

    const int32_t Hk = cfg.gdn_key_heads, Hv = cfg.gdn_value_heads;
    const int32_t dk = cfg.gdn_key_dim, dv = cfg.gdn_value_dim;
    const int32_t conv_dim = 2 * Hk * dk + Hv * dv;
    const int32_t Hkv = cfg.n_kv_heads, hd = cfg.head_dim;
    const size_t gdn_c_layer = static_cast<size_t>(conv_dim) * (cfg.gdn_conv_kernel - 1);
    const size_t gdn_s_layer = static_cast<size_t>(Hv) * dk * dv;
    const size_t kv_hd_data = use_nvfp4_kv ? static_cast<size_t>(hd >> 1) : static_cast<size_t>(hd);
    const size_t kv_layer_elems = static_cast<size_t>(cfg.max_context) * Hkv * kv_hd_data;
    const size_t kv_layer_bytes = use_nvfp4_kv
        ? kv_layer_elems
        : (kv_layer_elems * (use_fp8_kv ? sizeof(uint8_t) : (use_fp16_kv ? sizeof(__half) : sizeof(float))));
    const size_t kv_bsc_layer_bytes = static_cast<size_t>(cfg.max_context) * Hkv * static_cast<size_t>(hd >> 4);
    const size_t kv_sc_layer_bytes  = static_cast<size_t>(cfg.max_context) * Hkv * sizeof(float);
    const size_t max_blks = std::max<size_t>(1, static_cast<size_t>(cfg.max_context >> 2));

    const int32_t n_ep = loop_pack.num_state_slots();
    for (int32_t ep = 0; ep < n_ep; ++ep) {
      auto& ls = loop_single_state[ep];
      ls.d_gdn_conv.assign(static_cast<size_t>(cfg.n_linear), nullptr);
      ls.d_gdn_S.assign(static_cast<size_t>(cfg.n_linear), nullptr);
      if (loop_n_core_lin > 0) {
        const size_t c_bytes = static_cast<size_t>(loop_n_core_lin) * gdn_c_layer * sizeof(float);
        const size_t s_bytes = static_cast<size_t>(loop_n_core_lin) * gdn_s_layer * sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMalloc(&ls.d_gdn_conv_raw, c_bytes));
        CUDA_CHECK(cudaMalloc(&ls.d_gdn_S_raw, s_bytes));
        CUDA_CHECK(cudaMemset(ls.d_gdn_conv_raw, 0, c_bytes));
        CUDA_CHECK(cudaMemset(ls.d_gdn_S_raw, 0, s_bytes));
        CUDA_CHECK(cudaMalloc(&ls.d_gdn_conv_bak, c_bytes));
        CUDA_CHECK(cudaMalloc(&ls.d_gdn_S_bak, s_bytes));
        CUDA_CHECK(cudaMalloc(&ls.d_ver_qkv,     static_cast<size_t>(loop_n_core_lin) * kMaxVerifyM * conv_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ls.d_ver_qkv_act, static_cast<size_t>(loop_n_core_lin) * kMaxVerifyM * conv_dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ls.d_ver_beta,    static_cast<size_t>(loop_n_core_lin) * kMaxVerifyM * Hv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ls.d_ver_alpha,   static_cast<size_t>(loop_n_core_lin) * kMaxVerifyM * Hv * sizeof(float)));
        for (int32_t i = 0; i < loop_n_core_lin; ++i) {
          ls.d_gdn_conv[static_cast<size_t>(loop_core_lin_first + i)] = ls.d_gdn_conv_raw + static_cast<size_t>(i) * gdn_c_layer;
          ls.d_gdn_S[static_cast<size_t>(loop_core_lin_first + i)]    = ls.d_gdn_S_raw    + static_cast<size_t>(i) * gdn_s_layer;
        }
      }

      ls.d_kv_k_f8.assign(static_cast<size_t>(cfg.n_full), nullptr);
      ls.d_kv_v_f8.assign(static_cast<size_t>(cfg.n_full), nullptr);
      ls.d_kv_ksc_f4.assign(static_cast<size_t>(cfg.n_full), nullptr);
      ls.d_kv_vsc_f4.assign(static_cast<size_t>(cfg.n_full), nullptr);
      ls.d_kv_ks_f8.assign(static_cast<size_t>(cfg.n_full), nullptr);
      ls.d_kv_vs_f8.assign(static_cast<size_t>(cfg.n_full), nullptr);
      ls.d_kv_k_h.assign(static_cast<size_t>(cfg.n_full), nullptr);
      ls.d_kv_v_h.assign(static_cast<size_t>(cfg.n_full), nullptr);
      ls.d_kv_k.assign(static_cast<size_t>(cfg.n_full), nullptr);
      ls.d_kv_v.assign(static_cast<size_t>(cfg.n_full), nullptr);

      if (loop_n_core_full > 0) {
        bool vmm_ok = false, vmm_bsc_ok = false, vmm_sc_ok = false;
        if (vmm_kv_enabled && (use_nvfp4_kv || use_fp8_kv) &&
            ls.vmm_kv_k.init(&vmm_pool, 1, loop_n_core_full, kv_layer_bytes) &&
            ls.vmm_kv_v.init(&vmm_pool, 1, loop_n_core_full, kv_layer_bytes)) {
          vmm_ok = true;
          if (use_nvfp4_kv &&
              ls.vmm_kv_ksc.init(&vmm_pool, 1, loop_n_core_full, kv_bsc_layer_bytes) &&
              ls.vmm_kv_vsc.init(&vmm_pool, 1, loop_n_core_full, kv_bsc_layer_bytes)) {
            vmm_bsc_ok = true;
          } else {
            ls.vmm_kv_ksc.destroy(); ls.vmm_kv_vsc.destroy();
          }
          if (ls.vmm_kv_ks.init(&vmm_pool, 1, loop_n_core_full, kv_sc_layer_bytes) &&
              ls.vmm_kv_vs.init(&vmm_pool, 1, loop_n_core_full, kv_sc_layer_bytes)) {
            vmm_sc_ok = true;
          } else {
            ls.vmm_kv_ks.destroy(); ls.vmm_kv_vs.destroy();
          }
        } else {
          ls.vmm_kv_k.destroy(); ls.vmm_kv_v.destroy();
        }

        size_t nonvmm_tot = 0;
        auto a256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
        size_t o_k = 0, o_v = 0, o_ksc = 0, o_vsc = 0, o_ks = 0, o_vs = 0;
        if (!vmm_ok) {
          o_k = nonvmm_tot; nonvmm_tot += a256(static_cast<size_t>(loop_n_core_full) * kv_layer_bytes);
          o_v = nonvmm_tot; nonvmm_tot += a256(static_cast<size_t>(loop_n_core_full) * kv_layer_bytes);
        }
        if (use_nvfp4_kv && !vmm_bsc_ok) {
          o_ksc = nonvmm_tot; nonvmm_tot += a256(static_cast<size_t>(loop_n_core_full) * kv_bsc_layer_bytes);
          o_vsc = nonvmm_tot; nonvmm_tot += a256(static_cast<size_t>(loop_n_core_full) * kv_bsc_layer_bytes);
        }
        if ((use_nvfp4_kv || use_fp8_kv) && !vmm_sc_ok) {
          o_ks = nonvmm_tot; nonvmm_tot += a256(static_cast<size_t>(loop_n_core_full) * kv_sc_layer_bytes);
          o_vs = nonvmm_tot; nonvmm_tot += a256(static_cast<size_t>(loop_n_core_full) * kv_sc_layer_bytes);
        }
        if (nonvmm_tot > 0) {
          CUDA_CHECK(cudaMalloc(&ls.d_kv_nonvmm_buf, nonvmm_tot));
          CUDA_CHECK(cudaMemset(ls.d_kv_nonvmm_buf, 0, nonvmm_tot));
        }

        const size_t bsc_elems = static_cast<size_t>(cfg.max_context) * Hkv * static_cast<size_t>(hd >> 4);
        const size_t sc_elems  = static_cast<size_t>(cfg.max_context) * Hkv;
        for (int32_t i = 0; i < loop_n_core_full; ++i) {
          const size_t fi = static_cast<size_t>(loop_core_full_first + i);
          if (use_nvfp4_kv) {
            ls.d_kv_k_f8[fi]   = vmm_ok     ? (ls.vmm_kv_k.ptr<uint8_t>()   + static_cast<size_t>(i) * kv_layer_elems) : (ls.d_kv_nonvmm_buf + o_k   + static_cast<size_t>(i) * kv_layer_bytes);
            ls.d_kv_v_f8[fi]   = vmm_ok     ? (ls.vmm_kv_v.ptr<uint8_t>()   + static_cast<size_t>(i) * kv_layer_elems) : (ls.d_kv_nonvmm_buf + o_v   + static_cast<size_t>(i) * kv_layer_bytes);
            ls.d_kv_ksc_f4[fi] = vmm_bsc_ok ? (ls.vmm_kv_ksc.ptr<uint8_t>() + static_cast<size_t>(i) * bsc_elems)      : (ls.d_kv_nonvmm_buf + o_ksc + static_cast<size_t>(i) * kv_bsc_layer_bytes);
            ls.d_kv_vsc_f4[fi] = vmm_bsc_ok ? (ls.vmm_kv_vsc.ptr<uint8_t>() + static_cast<size_t>(i) * bsc_elems)      : (ls.d_kv_nonvmm_buf + o_vsc + static_cast<size_t>(i) * kv_bsc_layer_bytes);
            ls.d_kv_ks_f8[fi]  = vmm_sc_ok  ? (ls.vmm_kv_ks.ptr<float>()    + static_cast<size_t>(i) * sc_elems)       : reinterpret_cast<float*>(ls.d_kv_nonvmm_buf + o_ks + static_cast<size_t>(i) * kv_sc_layer_bytes);
            ls.d_kv_vs_f8[fi]  = vmm_sc_ok  ? (ls.vmm_kv_vs.ptr<float>()    + static_cast<size_t>(i) * sc_elems)       : reinterpret_cast<float*>(ls.d_kv_nonvmm_buf + o_vs + static_cast<size_t>(i) * kv_sc_layer_bytes);
          } else if (use_fp8_kv) {
            ls.d_kv_k_f8[fi]  = vmm_ok    ? (ls.vmm_kv_k.ptr<uint8_t>() + static_cast<size_t>(i) * kv_layer_elems) : (ls.d_kv_nonvmm_buf + o_k + static_cast<size_t>(i) * kv_layer_bytes);
            ls.d_kv_v_f8[fi]  = vmm_ok    ? (ls.vmm_kv_v.ptr<uint8_t>() + static_cast<size_t>(i) * kv_layer_elems) : (ls.d_kv_nonvmm_buf + o_v + static_cast<size_t>(i) * kv_layer_bytes);
            ls.d_kv_ks_f8[fi] = vmm_sc_ok ? (ls.vmm_kv_ks.ptr<float>()  + static_cast<size_t>(i) * sc_elems)       : reinterpret_cast<float*>(ls.d_kv_nonvmm_buf + o_ks + static_cast<size_t>(i) * kv_sc_layer_bytes);
            ls.d_kv_vs_f8[fi] = vmm_sc_ok ? (ls.vmm_kv_vs.ptr<float>()  + static_cast<size_t>(i) * sc_elems)       : reinterpret_cast<float*>(ls.d_kv_nonvmm_buf + o_vs + static_cast<size_t>(i) * kv_sc_layer_bytes);
          } else if (use_fp16_kv) {
            ls.d_kv_k_h[fi] = reinterpret_cast<__half*>(ls.d_kv_nonvmm_buf + o_k + static_cast<size_t>(i) * kv_layer_bytes);
            ls.d_kv_v_h[fi] = reinterpret_cast<__half*>(ls.d_kv_nonvmm_buf + o_v + static_cast<size_t>(i) * kv_layer_bytes);
          } else {
            ls.d_kv_k[fi] = reinterpret_cast<float*>(ls.d_kv_nonvmm_buf + o_k + static_cast<size_t>(i) * kv_layer_bytes);
            ls.d_kv_v[fi] = reinterpret_cast<float*>(ls.d_kv_nonvmm_buf + o_v + static_cast<size_t>(i) * kv_layer_bytes);
          }
        }

        if (qsa_loaded && qsa_n_full > 0) {
          const size_t raw_bytes = static_cast<size_t>(loop_n_core_full) * kQsaRawRing * 128 * sizeof(__half);
          CUDA_CHECK(cudaMalloc(&ls.d_qsa_raw_k, raw_bytes));
          CUDA_CHECK(cudaMemset(ls.d_qsa_raw_k, 0, raw_bytes));
          if (vmm_kv_enabled && ls.vmm_qsa_blk_k.init(&vmm_pool, 1, loop_n_core_full, max_blks * 128 * sizeof(__half))) {
            ls.d_qsa_blk_k = ls.vmm_qsa_blk_k.ptr<__half>();
          } else {
            ls.vmm_qsa_blk_k.destroy();
            CUDA_CHECK(cudaMalloc(&ls.d_qsa_blk_k, static_cast<size_t>(loop_n_core_full) * max_blks * 128 * sizeof(__half)));
          }
          // [LANE-D] Loop single-seq QSA L2 index (VMM-backed, 0 B idle; static fallback capped <= 128 MiB)
          if (qsa_hier_enabled && qsa_l2_layer_bytes > 0) {
            if (vmm_kv_enabled && ls.vmm_qsa_blk_k_l2.init(&vmm_pool, 1, loop_n_core_full, qsa_l2_layer_bytes)) {
              ls.d_qsa_blk_k_l2 = ls.vmm_qsa_blk_k_l2.ptr<uint8_t>();
            } else {
              ls.vmm_qsa_blk_k_l2.destroy();
              const size_t l2_tot = static_cast<size_t>(loop_n_core_full) * qsa_l2_layer_bytes;
              if (l2_tot <= (128ULL << 20)) {
                CUDA_CHECK(cudaMalloc(&ls.d_qsa_blk_k_l2, l2_tot));
                CUDA_CHECK(cudaMemset(ls.d_qsa_blk_k_l2, 0, l2_tot));
              }
            }
          }
        }
      }
      ls.ready = true;
    }
    return true;
  }

  void init_loop_batch_state(int32_t cap) {
    destroy_loop_batch_state();
    if (!loop_pack.loaded || loop_pack.max_passes < 2 || cap <= 0) return;
    const int32_t Hk = cfg.gdn_key_heads, Hv = cfg.gdn_value_heads;
    const int32_t dk = cfg.gdn_key_dim, dv = cfg.gdn_value_dim;
    const int32_t conv_dim = 2 * Hk * dk + Hv * dv;
    const size_t gdn_c_seq = std::max<size_t>(1, static_cast<size_t>(loop_n_core_lin) * conv_dim * (cfg.gdn_conv_kernel - 1));
    const size_t gdn_s_seq = std::max<size_t>(1, static_cast<size_t>(loop_n_core_lin) * Hv * dk * dv);
    const size_t kv_hd_data = use_batch_nvfp4_kv ? static_cast<size_t>(cfg.head_dim >> 1) : static_cast<size_t>(cfg.head_dim);
    const size_t kv_layer = static_cast<size_t>(cfg.max_context) * cfg.n_kv_heads * kv_hd_data;
    const size_t kv_seq = std::max<size_t>(1, static_cast<size_t>(loop_n_core_full) * kv_layer);
    const size_t kv_bsc_layer = static_cast<size_t>(cfg.max_context) * cfg.n_kv_heads * static_cast<size_t>(cfg.head_dim >> 4);
    const size_t kv_bsc_seq = std::max<size_t>(1, static_cast<size_t>(loop_n_core_full) * kv_bsc_layer);
    const size_t kv_sc_layer = static_cast<size_t>(cfg.max_context) * cfg.n_kv_heads;
    const size_t kv_sc_seq = std::max<size_t>(1, static_cast<size_t>(loop_n_core_full) * kv_sc_layer);
    const size_t max_blks = std::max<size_t>(1, static_cast<size_t>(cfg.max_context >> 2));

    const int32_t ver_cap = (batch_ver_cap > 0)
        ? batch_ver_cap
        : std::min<int32_t>(kMaxBatchVerM, std::max<int32_t>(128, cap * 4));
    const int32_t bak_cap = std::min<int32_t>(cap, kDf2MaxBatchB);
    const int32_t n_ep = loop_pack.num_state_slots();
    for (int32_t ep = 0; ep < n_ep; ++ep) {
      auto& lb = loop_batch_state[ep];
      if (loop_n_core_lin > 0) {
        CUDA_CHECK(cudaMalloc(&lb.d_b_gdn_conv, static_cast<size_t>(cap) * gdn_c_seq * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&lb.d_b_gdn_S,    static_cast<size_t>(cap) * gdn_s_seq * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(lb.d_b_gdn_conv, 0, static_cast<size_t>(cap) * gdn_c_seq * sizeof(float)));
        CUDA_CHECK(cudaMemset(lb.d_b_gdn_S,    0, static_cast<size_t>(cap) * gdn_s_seq * sizeof(__nv_bfloat16)));
        if (has_mtp || df2.loaded) {
          CUDA_CHECK(cudaMalloc(&lb.d_b_gdn_conv_bak, static_cast<size_t>(bak_cap) * gdn_c_seq * sizeof(float)));
          CUDA_CHECK(cudaMalloc(&lb.d_b_gdn_S_bak,    static_cast<size_t>(bak_cap) * gdn_s_seq * sizeof(__nv_bfloat16)));
          CUDA_CHECK(cudaMalloc(&lb.d_b_ver_qkv,      static_cast<size_t>(loop_n_core_lin) * ver_cap * conv_dim * sizeof(float)));
          CUDA_CHECK(cudaMalloc(&lb.d_b_ver_qkv_act,  static_cast<size_t>(loop_n_core_lin) * ver_cap * conv_dim * sizeof(float)));
          CUDA_CHECK(cudaMalloc(&lb.d_b_ver_beta,     static_cast<size_t>(loop_n_core_lin) * ver_cap * Hv * sizeof(float)));
          CUDA_CHECK(cudaMalloc(&lb.d_b_ver_alpha,    static_cast<size_t>(loop_n_core_lin) * ver_cap * Hv * sizeof(float)));
          if (gdn_defer_enabled && cfg.gdn_key_dim == 128 && cfg.gdn_value_dim == 128) {
            const size_t pk_el  = 2ULL * cap * loop_n_core_lin * kGdnMaxPendS * cfg.gdn_key_heads * 128;
            const size_t pv_el  = 2ULL * cap * loop_n_core_lin * kGdnMaxPendS * Hv * 128;
            const size_t pgb_el = 2ULL * cap * loop_n_core_lin * kGdnMaxPendS * Hv;
            CUDA_CHECK(cudaMalloc(&lb.d_b_gdn_pend_k,    pk_el * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&lb.d_b_gdn_pend_v,    pv_el * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&lb.d_b_gdn_pend_gb,   pgb_el * sizeof(float2)));
            CUDA_CHECK(cudaMalloc(&lb.d_b_gdn_pend_cnt,  static_cast<size_t>(cap) * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&lb.d_b_gdn_pend_bank, static_cast<size_t>(cap) * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&lb.d_b_gdn_pend_alt,  static_cast<size_t>(cap) * sizeof(int32_t)));
            CUDA_CHECK(cudaMemset(lb.d_b_gdn_pend_cnt,  0, static_cast<size_t>(cap) * sizeof(int32_t)));
            CUDA_CHECK(cudaMemset(lb.d_b_gdn_pend_bank, 0, static_cast<size_t>(cap) * sizeof(int32_t)));
            CUDA_CHECK(cudaMemset(lb.d_b_gdn_pend_alt,  0, static_cast<size_t>(cap) * sizeof(int32_t)));
          }
          lb.ver_bak_cap = bak_cap;
        }
      }
      if (loop_n_core_full > 0) {
        if (use_batch_nvfp4_kv || use_batch_fp8_kv) {
          if (vmm_kv_enabled &&
              lb.vmm_b_kv_k.init(&vmm_pool, cap, loop_n_core_full, kv_layer * sizeof(uint8_t)) &&
              lb.vmm_b_kv_v.init(&vmm_pool, cap, loop_n_core_full, kv_layer * sizeof(uint8_t))) {
            lb.d_b_kv_k_f8 = lb.vmm_b_kv_k.ptr<uint8_t>();
            lb.d_b_kv_v_f8 = lb.vmm_b_kv_v.ptr<uint8_t>();
            if (use_batch_nvfp4_kv) {
              if (lb.vmm_b_kv_ksc.init(&vmm_pool, cap, loop_n_core_full, kv_bsc_layer * sizeof(uint8_t)) &&
                  lb.vmm_b_kv_vsc.init(&vmm_pool, cap, loop_n_core_full, kv_bsc_layer * sizeof(uint8_t))) {
                lb.d_b_kv_ksc_f4 = lb.vmm_b_kv_ksc.ptr<uint8_t>();
                lb.d_b_kv_vsc_f4 = lb.vmm_b_kv_vsc.ptr<uint8_t>();
              } else {
                lb.vmm_b_kv_ksc.destroy(); lb.vmm_b_kv_vsc.destroy();
                CUDA_CHECK(cudaMalloc(&lb.d_b_kv_ksc_f4, static_cast<size_t>(cap) * kv_bsc_seq * sizeof(uint8_t)));
                CUDA_CHECK(cudaMalloc(&lb.d_b_kv_vsc_f4, static_cast<size_t>(cap) * kv_bsc_seq * sizeof(uint8_t)));
              }
            }
            if (lb.vmm_b_kv_ks.init(&vmm_pool, cap, loop_n_core_full, kv_sc_layer * sizeof(float)) &&
                lb.vmm_b_kv_vs.init(&vmm_pool, cap, loop_n_core_full, kv_sc_layer * sizeof(float))) {
              lb.d_b_kv_ks_f8 = lb.vmm_b_kv_ks.ptr<float>();
              lb.d_b_kv_vs_f8 = lb.vmm_b_kv_vs.ptr<float>();
            } else {
              lb.vmm_b_kv_ks.destroy(); lb.vmm_b_kv_vs.destroy();
              CUDA_CHECK(cudaMalloc(&lb.d_b_kv_ks_f8, static_cast<size_t>(cap) * kv_sc_seq * sizeof(float)));
              CUDA_CHECK(cudaMalloc(&lb.d_b_kv_vs_f8, static_cast<size_t>(cap) * kv_sc_seq * sizeof(float)));
            }
          } else {
            lb.vmm_b_kv_k.destroy(); lb.vmm_b_kv_v.destroy();
            CUDA_CHECK(cudaMalloc(&lb.d_b_kv_k_f8, static_cast<size_t>(cap) * kv_seq * sizeof(uint8_t)));
            CUDA_CHECK(cudaMalloc(&lb.d_b_kv_v_f8, static_cast<size_t>(cap) * kv_seq * sizeof(uint8_t)));
            if (use_batch_nvfp4_kv) {
              CUDA_CHECK(cudaMalloc(&lb.d_b_kv_ksc_f4, static_cast<size_t>(cap) * kv_bsc_seq * sizeof(uint8_t)));
              CUDA_CHECK(cudaMalloc(&lb.d_b_kv_vsc_f4, static_cast<size_t>(cap) * kv_bsc_seq * sizeof(uint8_t)));
            }
            CUDA_CHECK(cudaMalloc(&lb.d_b_kv_ks_f8, static_cast<size_t>(cap) * kv_sc_seq * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&lb.d_b_kv_vs_f8, static_cast<size_t>(cap) * kv_sc_seq * sizeof(float)));
          }
        } else if (use_batch_fp16_kv) {
          CUDA_CHECK(cudaMalloc(&lb.d_b_kv_k_h, static_cast<size_t>(cap) * kv_seq * sizeof(__half)));
          CUDA_CHECK(cudaMalloc(&lb.d_b_kv_v_h, static_cast<size_t>(cap) * kv_seq * sizeof(__half)));
        } else {
          CUDA_CHECK(cudaMalloc(&lb.d_b_kv_k, static_cast<size_t>(cap) * kv_seq * sizeof(float)));
          CUDA_CHECK(cudaMalloc(&lb.d_b_kv_v, static_cast<size_t>(cap) * kv_seq * sizeof(float)));
        }
        if (qsa_loaded && qsa_n_full > 0) {
          // [LANE-D] Loop batch QSA blk_k (FP16 default or opt-in FP8) + VMM-backed L2 index
          if (qsa_fp8_blkk && qsa_fp8_layer_bytes > 0) {
            if (vmm_kv_enabled && lb.vmm_b_qsa_blk_k_f8.init(&vmm_pool, cap, loop_n_core_full, qsa_fp8_layer_bytes)) {
              lb.d_b_qsa_blk_k_f8 = lb.vmm_b_qsa_blk_k_f8.ptr<uint8_t>();
            } else {
              lb.vmm_b_qsa_blk_k_f8.destroy();
              CUDA_CHECK(cudaMalloc(&lb.d_b_qsa_blk_k_f8, static_cast<size_t>(cap) * loop_n_core_full * qsa_fp8_layer_bytes));
            }
          } else {
            if (vmm_kv_enabled && lb.vmm_b_qsa_blk_k.init(&vmm_pool, cap, loop_n_core_full, max_blks * 128 * sizeof(__half))) {
              lb.d_b_qsa_blk_k = lb.vmm_b_qsa_blk_k.ptr<__half>();
            } else {
              lb.vmm_b_qsa_blk_k.destroy();
              CUDA_CHECK(cudaMalloc(&lb.d_b_qsa_blk_k, static_cast<size_t>(cap) * loop_n_core_full * max_blks * 128 * sizeof(__half)));
            }
          }
          if (qsa_hier_enabled && qsa_l2_layer_bytes > 0) {
            if (vmm_kv_enabled && lb.vmm_b_qsa_blk_k_l2.init(&vmm_pool, cap, loop_n_core_full, qsa_l2_layer_bytes)) {
              lb.d_b_qsa_blk_k_l2 = lb.vmm_b_qsa_blk_k_l2.ptr<uint8_t>();
            } else {
              lb.vmm_b_qsa_blk_k_l2.destroy();
              const size_t l2_tot = static_cast<size_t>(cap) * loop_n_core_full * qsa_l2_layer_bytes;
              if (l2_tot <= (128ULL << 20)) {
                CUDA_CHECK(cudaMalloc(&lb.d_b_qsa_blk_k_l2, l2_tot));
                CUDA_CHECK(cudaMemset(lb.d_b_qsa_blk_k_l2, 0, l2_tot));
              }
            }
          }
          const size_t b_raw_bytes = static_cast<size_t>(cap) * loop_n_core_full * kBatchQsaRawRing * 128 * sizeof(__half);
          CUDA_CHECK(cudaMalloc(&lb.d_b_qsa_raw_k, b_raw_bytes));
          CUDA_CHECK(cudaMemset(lb.d_b_qsa_raw_k, 0, b_raw_bytes));
        }
      }
      lb.cap = cap;
      lb.ready = true;
    }
  }

  inline int32_t get_slot_loop_passes(int32_t slot_id) const {
    if (!loop_pack.loaded) return 1;
    if (slot_id >= 0 && static_cast<size_t>(slot_id) < slot_loop_passes.size()) {
      return loop_pack.clamp_passes(slot_loop_passes[static_cast<size_t>(slot_id)]);
    }
    return loop_pack.clamp_passes(loop_pack.default_passes);
  }

  inline int32_t set_single_loop_passes(int32_t num_passes) {
    cur_single_loop_passes = loop_pack.loaded ? loop_pack.clamp_passes(num_passes) : 1;
    return cur_single_loop_passes;
  }

  inline int32_t set_slot_loop_passes(int32_t slot_id, int32_t num_passes) {
    const int32_t eff = loop_pack.loaded ? loop_pack.clamp_passes(num_passes) : 1;
    if (slot_id < 0 || slot_id >= kMaxBatchSlots) return eff;
    if (static_cast<size_t>(slot_id) >= slot_loop_passes.size()) {
      slot_loop_passes.resize(static_cast<size_t>(slot_id + 1), loop_pack.loaded ? loop_pack.default_passes : 1);
    }
    slot_loop_passes[static_cast<size_t>(slot_id)] = eff;
    return eff;
  }

  inline float clamp_loop_cd_omega(float w) const {
    if (!loop_pack.loaded || !(w > 0.0f)) return 0.0f;
    return std::min(1.0f, w);
  }

  inline float get_slot_loop_cd_omega(int32_t slot_id) const {
    if (!loop_pack.loaded) return 0.0f;
    if (slot_id >= 0 && static_cast<size_t>(slot_id) < slot_loop_cd_omegas.size()) {
      return clamp_loop_cd_omega(slot_loop_cd_omegas[static_cast<size_t>(slot_id)]);
    }
    return clamp_loop_cd_omega(default_loop_cd_omega);
  }

  inline float set_single_loop_cd_omega(float w) {
    const float eff = clamp_loop_cd_omega(w);
    cur_single_loop_cd_omega = eff;
#ifdef STRATA_GPU
    if (cfg.use_cuda && d_single_loop_cd_omega && h_single_loop_cd_omega_pinned && stream) {
      if (dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(dist_device_id));
      *h_single_loop_cd_omega_pinned = eff;
      CUDA_CHECK(cudaMemcpyAsync(d_single_loop_cd_omega, h_single_loop_cd_omega_pinned, sizeof(float), cudaMemcpyHostToDevice, stream));
    }
#endif
    return eff;
  }

  inline float set_slot_loop_cd_omega(int32_t slot_id, float w) {
    const float eff = clamp_loop_cd_omega(w);
    if (slot_id < 0 || slot_id >= kMaxBatchSlots) return eff;
#ifdef STRATA_GPU
    if (cfg.use_cuda) {
      if (dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(dist_device_id));
      ensure_cuda_batch_pool(slot_id + 1);
      if (static_cast<size_t>(slot_id) < slot_loop_cd_omegas.size()) {
        slot_loop_cd_omegas[static_cast<size_t>(slot_id)] = eff;
      }
      if (d_b_loop_cd_omega && h_b_loop_cd_omega_pinned && stream && slot_id < batch_pool_cap) {
        h_b_loop_cd_omega_pinned[slot_id] = eff;
        CUDA_CHECK(cudaMemcpyAsync(d_b_loop_cd_omega + slot_id, h_b_loop_cd_omega_pinned + slot_id, sizeof(float), cudaMemcpyHostToDevice, stream));
      }
      return eff;
    }
#endif
    if (static_cast<size_t>(slot_id) >= slot_loop_cd_omegas.size()) {
      slot_loop_cd_omegas.resize(static_cast<size_t>(slot_id + 1), default_loop_cd_omega);
    }
    slot_loop_cd_omegas[static_cast<size_t>(slot_id)] = eff;
    return eff;
  }

  inline float set_default_loop_cd_omega(float w) {
    const float eff = clamp_loop_cd_omega(w);
    default_loop_cd_omega = eff;
    set_single_loop_cd_omega(eff);
    for (int32_t s = 0; s < batch_pool_cap; ++s) {
      set_slot_loop_cd_omega(s, eff);
    }
    return eff;
  }

  bool load_loop_pack(const char* dir_path) {
    if (!cfg.use_cuda) return false;
    destroy_loop_graphs();
    destroy_loop_batch_state();
    destroy_loop_single_state();
    if (!loop_pack.load_from_dir(dir_path, cfg.n_layers, cfg.hc_count, cfg.hidden, scratch_max_m)) {
      return false;
    }
    if (copy_stream != nullptr) {
      loop_pack.init_s2_stream(copy_stream);
    }
    {
      std::vector<const RawMatrixDesc*> base_beta(static_cast<size_t>(cfg.n_layers), nullptr);
      std::vector<const RawMatrixDesc*> base_alpha(static_cast<size_t>(cfg.n_layers), nullptr);
      std::vector<const RawMatrixDesc*> base_router(static_cast<size_t>(cfg.n_layers), nullptr);
      for (int32_t il = 0; il < cfg.n_layers && static_cast<size_t>(il) < layers.size(); ++il) {
        const auto& L = layers[static_cast<size_t>(il)];
        if (!L.is_full) {
          base_beta[static_cast<size_t>(il)]  = &L.ssm_beta;
          base_alpha[static_cast<size_t>(il)] = &L.ssm_alpha;
        }
        base_router[static_cast<size_t>(il)] = &L.ffn_gate_inp;
      }
      loop_pack.build_merged_tiny_weights(base_beta, base_alpha, base_router, stream);
    }
    if (!init_loop_single_state()) {
      loop_cond_pool.destroy(stream);
    loop_cond_failed_keys.clear();
    loop_cond_ctrl.destroy();
    loop_pack.cleanup();
      return false;
    }
    if (batch_pool_cap > 0) {
      init_loop_batch_state(batch_pool_cap);
      slot_loop_passes.assign(static_cast<size_t>(batch_pool_cap), loop_pack.default_passes);
      if (slot_last_top1_prob.size() < static_cast<size_t>(batch_pool_cap)) {
        slot_last_top1_prob.resize(static_cast<size_t>(batch_pool_cap), 0.5f);
      }
      if (slot_last_margin.size() < static_cast<size_t>(batch_pool_cap)) {
        slot_last_margin.resize(static_cast<size_t>(batch_pool_cap), 1.0f);
      }
      if (slot_attn_escalate.size() < static_cast<size_t>(batch_pool_cap)) {
        slot_attn_escalate.resize(static_cast<size_t>(batch_pool_cap), 0u);
      }
    }
    cur_single_loop_passes = loop_pack.default_passes;
    return true;
  }
  int32_t* d_b_m_acc = nullptr;
  int32_t* d_b_src_idx = nullptr;
  int32_t* d_b_tok_off = nullptr;
  int32_t* d_b_tok_bi = nullptr;
  int32_t* d_b_tok_s = nullptr;
  int32_t* h_b_pos_pinned = nullptr;
  int32_t* h_b_slot_ids_pinned = nullptr;
  int32_t* h_b_m_acc_pinned = nullptr;
  int32_t* h_b_src_idx_pinned = nullptr;
  int32_t* h_b_drafts_pinned = nullptr;
  float* h_b_draft_probs_pinned = nullptr;
  int32_t* h_b_tok_off_pinned = nullptr;
  int32_t* h_b_tok_bi_pinned = nullptr;
  int32_t* h_b_tok_s_pinned = nullptr;
  int32_t* h_b_cu_toks_pinned = nullptr;
  int32_t* h_b_cu_pos_pinned = nullptr;
  int32_t* h_b_cu_slots_pinned = nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
  BatchMtpCondCtl* d_b_mtp_cond_ctl = nullptr;
  BatchMtpCondCtl* h_b_mtp_cond_ctl = nullptr;
  bool batch_mtp_chain_prob_is_cond[kMaxBatchSlots + 1][kMaxBatchDraftK + 1]{};
#endif
  bool batch_async_tail_pending = false;
  cudaGraph_t batch_graphs[kMaxBatchSlots + 1]{};
  cudaGraphExec_t batch_graph_execs[kMaxBatchSlots + 1]{};
  bool batch_graph_captured[kMaxBatchSlots + 1]{};
  // Dedicated batch lm_mode=6 graphs (out_logits==nullptr) so out_logits!=nullptr callers keep fresh d_logits.
  cudaGraph_t batch_graph_lm6[kMaxBatchSlots + 1]{};
  cudaGraphExec_t batch_graph_lm6_execs[kMaxBatchSlots + 1]{};
  bool batch_graph_lm6_captured[kMaxBatchSlots + 1]{};
  cudaGraph_t batch_mtp_graphs[kMaxBatchSlots + 1]{};
  cudaGraphExec_t batch_mtp_graph_execs[kMaxBatchSlots + 1]{};
  bool batch_mtp_graph_captured[kMaxBatchSlots + 1]{};
  cudaGraph_t batch_mtp_chain_graphs[kMaxBatchSlots + 1][kMaxBatchDraftK + 1]{};
  cudaGraphExec_t batch_mtp_chain_graph_execs[kMaxBatchSlots + 1][kMaxBatchDraftK + 1]{};
  bool batch_mtp_chain_captured[kMaxBatchSlots + 1][kMaxBatchDraftK + 1]{};
  cudaGraph_t batch_mtp_chain_prob_graphs[kMaxBatchSlots + 1][kMaxBatchDraftK + 1]{};
  cudaGraphExec_t batch_mtp_chain_prob_graph_execs[kMaxBatchSlots + 1][kMaxBatchDraftK + 1]{};
  bool batch_mtp_chain_prob_captured[kMaxBatchSlots + 1][kMaxBatchDraftK + 1]{};
#ifdef STRATA_HIP_AMD
  cudaGraph_t batch_mtp_hip_step_prob_graphs[kMaxBatchSlots + 1][2]{};
  cudaGraphExec_t batch_mtp_hip_step_prob_execs[kMaxBatchSlots + 1][2]{};
  bool batch_mtp_hip_step_prob_captured[kMaxBatchSlots + 1][2]{};
  cudaGraph_t batch_mtp_hip_step_spec_graphs[kMaxBatchSlots + 1][kMaxBatchDraftK]{};
  cudaGraphExec_t batch_mtp_hip_step_spec_execs[kMaxBatchSlots + 1][kMaxBatchDraftK]{};
  bool batch_mtp_hip_step_spec_captured[kMaxBatchSlots + 1][kMaxBatchDraftK]{};
#endif
  cudaGraph_t batch_mtp_suf_kv_graphs[kMaxBatchSlots + 1]{};
  cudaGraphExec_t batch_mtp_suf_kv_graph_execs[kMaxBatchSlots + 1]{};
  bool batch_mtp_suf_kv_captured[kMaxBatchSlots + 1]{};
  cudaGraph_t batch_ver_graphs[kMaxBatchSlots + 1][kMaxBatchDraftK + 2]{};
  cudaGraphExec_t batch_ver_graph_execs[kMaxBatchSlots + 1][kMaxBatchDraftK + 2]{};
  bool batch_ver_graph_captured[kMaxBatchSlots + 1][kMaxBatchDraftK + 2]{};
  cudaGraph_t batch_rb_graphs[kMaxBatchSlots + 1][kMaxBatchDraftK + 2]{};
  cudaGraphExec_t batch_rb_graph_execs[kMaxBatchSlots + 1][kMaxBatchDraftK + 2]{};
  bool batch_rb_graph_captured[kMaxBatchSlots + 1][kMaxBatchDraftK + 2]{};
  std::unordered_map<uint64_t, std::pair<cudaGraph_t, cudaGraphExec_t>> batch_ver_ragged_graphs;
  cudaGraph_t batch_rb_ragged_graphs[kMaxBatchSlots + 1]{};
  cudaGraphExec_t batch_rb_ragged_graph_execs[kMaxBatchSlots + 1]{};
  bool batch_rb_ragged_captured[kMaxBatchSlots + 1]{};
  cudaGraph_t batch_mtp_kv_graphs[kMaxBatchVerM + 1]{};
  cudaGraphExec_t batch_mtp_kv_graph_execs[kMaxBatchVerM + 1]{};
  bool batch_mtp_kv_graph_captured[kMaxBatchVerM + 1]{};
  std::unordered_map<uint64_t, std::pair<cudaGraph_t, cudaGraphExec_t>> prefill_graphs;
#else
  int32_t single_rope_delta = 0;
  std::vector<int32_t> slot_rope_deltas;
  int32_t cur_single_loop_passes = 1;
  float cur_single_loop_cd_omega = 0.0f;
  inline int32_t set_single_loop_passes(int32_t p) {
    cur_single_loop_passes = std::max<int32_t>(1, p);
    return cur_single_loop_passes;
  }
  inline int32_t set_slot_loop_passes(int32_t, int32_t p) { return std::max<int32_t>(1, p); }
  inline float set_single_loop_cd_omega(float w) { cur_single_loop_cd_omega = w; return w; }
  inline float set_slot_loop_cd_omega(int32_t, float w) { return w; }
  inline float get_slot_loop_cd_omega(int32_t) const { return 0.0f; }
#endif

  strata::orbital_c2c::QwenOrbitalC2CState orbital_c2c{};              // [Tier 2 Orbital C2C, 0 B VRAM when unused]

  // Lossless KV + GDN codec workspace (0 B VRAM when mode == OFF)
  neutr_kv_codec::GpuCodecWorkspace kv_codec{};
#ifdef STRATA_GPU
  uint8_t* d_ckpt_zero64 = nullptr;  // Lazy 64-byte zero pad for GPU-gathered checkpoint export
#endif

  // Async mid-graph MappedHost grammar mailbox (0 B idle memory until lazily initialized)
  std::mutex gm_mu;
  uint64_t slot_async_gram_gen[kMaxBatchSlots]{};
  uint8_t  slot_async_gram_active[kMaxBatchSlots]{};
  int32_t  async_gram_active_count = 0;
#ifdef STRATA_GPU
  neutr_grammar::MailboxRuntime gm_rt{};
  int32_t* h_gm_slot_ids        = nullptr;
  int32_t* h_gm_row_offsets     = nullptr;
  int32_t* h_gm_row_counts      = nullptr;
  int32_t* h_gm_ar_toks         = nullptr;
  int32_t* h_gm_emitted_counts  = nullptr;
  int32_t* h_gm_emitted_toks    = nullptr;
  int32_t* d_gm_slot_ids        = nullptr;
  int32_t* d_gm_row_offsets     = nullptr;
  int32_t* d_gm_row_counts      = nullptr;
  int32_t* d_gm_ar_toks         = nullptr;
  int32_t* d_gm_emitted_counts  = nullptr;
  int32_t* d_gm_emitted_toks    = nullptr;
  int32_t* d_gm_step_force_stop = nullptr;

  inline void destroy_gm_step_bufs_locked() {
    auto hfree_p = [](int32_t*& p) {
      if (p) { (void)cudaFreeHost(p); p = nullptr; }
    };
    auto dfree_p = [](int32_t*& p) {
      if (p) { (void)cudaFree(p); p = nullptr; }
    };
    hfree_p(h_gm_slot_ids);
    hfree_p(h_gm_row_offsets);
    hfree_p(h_gm_row_counts);
    hfree_p(h_gm_ar_toks);
    hfree_p(h_gm_emitted_counts);
    hfree_p(h_gm_emitted_toks);
    dfree_p(d_gm_slot_ids);
    dfree_p(d_gm_row_offsets);
    dfree_p(d_gm_row_counts);
    dfree_p(d_gm_ar_toks);
    dfree_p(d_gm_emitted_counts);
    dfree_p(d_gm_emitted_toks);
    dfree_p(d_gm_step_force_stop);
  }

  inline bool ensure_gm_initialized() {
    std::lock_guard<std::mutex> lk(gm_mu);
    if (gm_rt.initialized) return true;
    if (!cfg.use_cuda || cfg.vocab <= 0) return false;
    if (dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(dist_device_id));
    const int32_t max_compact = std::max<int32_t>(16, std::min<int32_t>(512, engine_cfg.grammar_max_compact_rows));
    const uint64_t timeout_ms = static_cast<uint64_t>(
        std::max<int32_t>(10, std::min<int32_t>(30000, engine_cfg.grammar_timeout_ms)));
    if (!gm_rt.init(cfg.vocab, kMaxBatchSlots,
                    neutr_grammar::NEUTR_GM_DEFAULT_MAX_PACKED_ROWS,
                    max_compact, timeout_ms)) {
      return false;
    }
    const size_t lanes_b = static_cast<size_t>(neutr_grammar::NEUTR_GM_MAX_LANES) * sizeof(int32_t);
    const size_t emit_b  = static_cast<size_t>(neutr_grammar::NEUTR_GM_MAX_LANES) *
                           static_cast<size_t>(neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS) * sizeof(int32_t);
    bool ok =
        (cudaMallocHost(&h_gm_slot_ids,       lanes_b) == cudaSuccess) &&
        (cudaMallocHost(&h_gm_row_offsets,    lanes_b) == cudaSuccess) &&
        (cudaMallocHost(&h_gm_row_counts,     lanes_b) == cudaSuccess) &&
        (cudaMallocHost(&h_gm_ar_toks,        lanes_b) == cudaSuccess) &&
        (cudaMallocHost(&h_gm_emitted_counts, lanes_b) == cudaSuccess) &&
        (cudaMallocHost(&h_gm_emitted_toks,   emit_b)  == cudaSuccess) &&
        (cudaMalloc(&d_gm_slot_ids,           lanes_b) == cudaSuccess) &&
        (cudaMalloc(&d_gm_row_offsets,        lanes_b) == cudaSuccess) &&
        (cudaMalloc(&d_gm_row_counts,         lanes_b) == cudaSuccess) &&
        (cudaMalloc(&d_gm_ar_toks,            lanes_b) == cudaSuccess) &&
        (cudaMalloc(&d_gm_emitted_counts,     lanes_b) == cudaSuccess) &&
        (cudaMalloc(&d_gm_emitted_toks,       emit_b)  == cudaSuccess) &&
        (cudaMalloc(&d_gm_step_force_stop,    sizeof(int32_t)) == cudaSuccess);
    if (!ok) {
      (void)cudaGetLastError();
      destroy_gm_step_bufs_locked();
      gm_rt.destroy();
      return false;
    }
    (void)cudaMemset(d_gm_step_force_stop, 0, sizeof(int32_t));
    for (int32_t s = 0; s < kMaxBatchSlots; ++s) {
      if (slot_async_gram_active[s] != 0u || slot_async_gram_gen[s] != 0ULL) {
        (void)gm_rt.set_slot_state(s, slot_async_gram_gen[s], slot_async_gram_active[s] != 0u, stream);
      }
    }
    return true;
  }

  inline void destroy_gm_runtime() {
    std::lock_guard<std::mutex> lk(gm_mu);
    gm_rt.destroy();
    destroy_gm_step_bufs_locked();
    memset(slot_async_gram_gen, 0, sizeof(slot_async_gram_gen));
    memset(slot_async_gram_active, 0, sizeof(slot_async_gram_active));
    async_gram_active_count = 0;
  }
#endif

  bool is_orbital_superluminal_allowed() const noexcept {
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
    return cfg.use_cuda &&
           (ep_size <= 1) &&
           (hd_spec_rt.cfg.kill_switched == 0) &&
           (hd_spec_rt.cfg.preset_id != strata::hyperdrive::kPresetLossless);
#else
    return false;
#endif
  }

  // Zero-init-free RAII buffer for PrefixSnapshot (avoids 275 MB CPU memset before D2H cudaMemcpyAsync!)
  template <typename T>
  struct UninitBuf {
    T* ptr = nullptr;
    size_t len = 0;
    UninitBuf() = default;
    ~UninitBuf() { free(ptr); }
    UninitBuf(const UninitBuf&) = delete;
    UninitBuf& operator=(const UninitBuf&) = delete;
    UninitBuf(UninitBuf&& o) noexcept : ptr(o.ptr), len(o.len) { o.ptr = nullptr; o.len = 0; }
    UninitBuf& operator=(UninitBuf&& o) noexcept {
      if (this != &o) { free(ptr); ptr = o.ptr; len = o.len; o.ptr = nullptr; o.len = 0; }
      return *this;
    }
    void resize(size_t n) {
      if (n == len) return;
      free(ptr);
      ptr = (n > 0) ? static_cast<T*>(malloc(n * sizeof(T))) : nullptr;
      len = ptr ? n : 0;
    }
    T* data() { return ptr; }
    const T* data() const { return ptr; }
    size_t size() const { return len; }
  };

  // Persistent per-slot host metadata (PLE N-gram histories + MTP KV lengths + CPU slot snapshots) & Prefix Cache Snapshots
  struct PrefixSnapshot {
    int32_t kv_len = 0;
    int32_t mtp_kv_len = 0;
    int32_t mtp_rin_start = 0;
    float yarn_factor = 1.0f;
    int32_t rope_delta = 0;
    float loop_cd_omega = 0.0f;
    std::vector<int32_t> tok_hist;
    std::vector<int32_t> mtp_tok_hist;
    UninitBuf<float> ple_conv;
    UninitBuf<float> gdn_conv;
    UninitBuf<float> gdn_S;
    UninitBuf<uint16_t> gdn_S_bf16;
    UninitBuf<float> kv_k;
    UninitBuf<float> kv_v;
    UninitBuf<float> mtp_kv_k;
    UninitBuf<float> mtp_kv_v;
    bool kv_is_fp16 = false;
    bool kv_is_fp8 = false;
    bool kv_is_nvfp4 = false;
    UninitBuf<uint16_t> kv_k_f16;
    UninitBuf<uint16_t> kv_v_f16;
    UninitBuf<uint16_t> mtp_kv_k_f16;
    UninitBuf<uint16_t> mtp_kv_v_f16;
    UninitBuf<uint8_t> kv_k_f8;
    UninitBuf<uint8_t> kv_v_f8;
    UninitBuf<uint8_t> kv_ksc_f4;
    UninitBuf<uint8_t> kv_vsc_f4;
    UninitBuf<float> kv_ks_f8;
    UninitBuf<float> kv_vs_f8;
    UninitBuf<uint8_t> mtp_kv_k_f8;
    UninitBuf<uint8_t> mtp_kv_v_f8;
    UninitBuf<uint8_t> mtp_kv_ksc_f4;
    UninitBuf<uint8_t> mtp_kv_vsc_f4;
    UninitBuf<float> mtp_kv_ks_f8;
    UninitBuf<float> mtp_kv_vs_f8;
    UninitBuf<float> mtp_rin_tail;
    // Full-Prompt-Hit Zero-Layer Resume snapshot (64 KiB final hidden state + greedy argmax)
    UninitBuf<float> last_res_hc;
    int32_t last_argmax_tok = -1;
    bool has_qsa = false;
    int32_t qsa_blks = 0;
    UninitBuf<uint16_t> qsa_blk_k;
    UninitBuf<uint16_t> qsa_raw_k;
    int32_t df2_kv_len = 0;
    int32_t df2_rows = 0;
    UninitBuf<uint16_t> df2_kc;
    UninitBuf<uint16_t> df2_vc;
    // [W6-A] DynCtx prefix snapshot (4 KiB + 8 B)
    std::vector<int32_t> df2_dyn_ctx_ids;
    int32_t df2_dyn_ctx_cnt = -1;
    int32_t df2_dyn_ctx_cursor = 0;
    int32_t loop_passes = 1;
    struct ExtraPassSnap {
      UninitBuf<float> gdn_conv;
      UninitBuf<uint16_t> gdn_S_bf16;
      UninitBuf<uint8_t> kv_k_f8, kv_v_f8, kv_ksc_f4, kv_vsc_f4;
      UninitBuf<float> kv_ks_f8, kv_vs_f8, kv_k, kv_v;
      UninitBuf<uint16_t> kv_k_f16, kv_v_f16;
      UninitBuf<uint16_t> qsa_blk_k, qsa_raw_k;
    };
    std::vector<ExtraPassSnap> loop_extra;
    // Optional bit-exact lossless NTLK compressed payload (used when kv_codec != OFF)
    std::vector<uint8_t> compressed_ntlk;
  };
  std::vector<std::vector<int32_t>> slot_tok_hists;
  std::vector<int32_t> slot_mtp_kv_len;
  std::vector<SuffixAutomatonCache> slot_suffix_caches;
  std::vector<neutr_spec::ShadowSuffixDrafter> slot_shadow_drafters;
  std::vector<int32_t> slot_shadow_pos;
  SuffixAutomatonCache shared_suffix_cache;  // Cross-turn / tool-schema shared SAM (0 B GPU VRAM!)
  static inline bool shared_sam_enabled() {
    static const bool en = []() {
      const char* ev = getenv("STRATA_SHARED_SAM");
      return !(ev && atoi(ev) == 0);
    }();
    return en;
  }
  static inline bool exp_race_spec_enabled() {
    static const bool en = strata_env_bool("STRATA_EXP_RACE_SPEC", true);
    return en;
  }
  static inline bool wide_verify_enabled() {
    static const bool en = strata_env_bool("STRATA_WIDE_VERIFY", true);
    return en;
  }
  inline void shadow_ensure_slots(int32_t cap) {
    if (cap <= 0) return;
    const size_t need = static_cast<size_t>(cap);
    if (slot_shadow_drafters.size() < need) slot_shadow_drafters.resize(need);
    if (slot_shadow_pos.size() < need) slot_shadow_pos.resize(need, 0);
  }
  inline void shadow_reset_slot(int32_t sid) {
    if (sid < 0) return;
    const size_t u = static_cast<size_t>(sid);
    if (u < slot_shadow_drafters.size()) slot_shadow_drafters[u].reset();
    if (u < slot_shadow_pos.size()) slot_shadow_pos[u] = 0;
  }
  inline void shadow_seed_slot(int32_t sid, const int32_t* ids, int32_t len) {
    if (sid < 0) return;
    const size_t u = static_cast<size_t>(sid);
    if (u >= slot_shadow_drafters.size()) return;
    if (!ids || len <= 0) {
      slot_shadow_drafters[u].reset();
      if (u < slot_shadow_pos.size()) slot_shadow_pos[u] = 0;
      return;
    }
    slot_shadow_drafters[u].seed_prompt(ids, static_cast<size_t>(len));
    if (u < slot_shadow_pos.size()) slot_shadow_pos[u] = len;
  }
  inline void shadow_observe_slot(int32_t sid, int32_t pos, const int32_t* ids, int32_t len) {
    if (sid < 0 || !ids || len <= 0) return;
    const size_t u = static_cast<size_t>(sid);
    if (u >= slot_shadow_drafters.size() || u >= slot_shadow_pos.size()) return;
    if (pos == slot_shadow_pos[u]) {
      slot_shadow_drafters[u].observe_reply_tokens(ids, static_cast<size_t>(len));
      slot_shadow_pos[u] += len;
    } else if (pos < slot_shadow_pos[u] && pos + len > slot_shadow_pos[u]) {
      const int32_t skip = slot_shadow_pos[u] - pos;
      slot_shadow_drafters[u].observe_reply_tokens(ids + skip, static_cast<size_t>(len - skip));
      slot_shadow_pos[u] = pos + len;
    }
  }
  int32_t cpu_slot_cap = 0;
  struct CpuSlotState {
    std::vector<int32_t> tok_hist;
    std::vector<float> ple_conv;
    std::vector<std::vector<float>> gdn_conv;
    std::vector<std::vector<float>> gdn_S;
    std::vector<std::vector<float>> kv_k;
    std::vector<std::vector<float>> kv_v;
    int32_t mtp_kv_len = -1;
    std::vector<float> mtp_kv_k;
    std::vector<float> mtp_kv_v;
    std::vector<float> mtp_rin_last;
  };
  std::vector<CpuSlotState> cpu_slots;
  std::unordered_map<int32_t, PrefixSnapshot> prefix_snapshots;
  int32_t next_snap_id = 1;

#endif  // QWEN_FLASH_SEC_STATE_ENGINE_FIELDS
